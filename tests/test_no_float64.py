"""Devices without float64 (MPS): nothing on the device turns float64 (#58).

CI has no MPS. `no_float64` stands in for it on the CPU: the device rule treats the CPU as
having no float64, and every torch function that returns a float64 tensor raises.

The guard has blind spots:

- It sees only torch functions called from Python. The ops autograd runs in C++ during
  backward pass unseen, and backward is where a float64 leaf fails on MPS. The tuning
  tests check the dtypes the objective receives instead.
- It checks a tensor, tuple or list output, not tensors nested deeper (a dict, a pytree).
- It can't tell a CPU tensor from a device one, so it suits paths that need no float64
  at all. Paths that use float64 on the CPU on purpose (the eigh retry) are tested
  without it.
"""

from collections.abc import Iterator

import pytest
import torch
from torch import Tensor, nn
from torch.overrides import TorchFunctionMode

import laplacekit as lk
from laplacekit.core import curvature as core_curvature

NO_FLOAT64 = frozenset({"cpu", "mps"})


class _RaiseOnFloat64(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))

        for t in out if isinstance(out, tuple | list) else (out,):
            if isinstance(t, Tensor) and t.dtype == torch.float64:
                raise TypeError(f"{func} made a float64 tensor on a device without float64")

        return out


@pytest.fixture
def no_float64(monkeypatch) -> Iterator[None]:
    monkeypatch.setattr(core_curvature, "_NO_FLOAT64", NO_FLOAT64)

    assert lk.core.wide_dtype(torch.device("cpu")) == torch.float32

    with _RaiseOnFloat64():
        yield


@pytest.mark.parametrize(
    ("device", "want"),
    [
        ("cpu", torch.float64),
        ("cuda", torch.float64),
        ("meta", torch.float64),
        ("mps", torch.float32),
    ],
)
def test_wide_dtype_follows_the_device(device, want) -> None:
    assert lk.core.wide_dtype(torch.device(device)) == want


def test_tuning_dtype_follows_the_rule(monkeypatch) -> None:
    from laplacekit.core.tuning import _tuning_dtype

    post = {"w": torch.ones(3), "lam": torch.ones(())}

    assert _tuning_dtype(post) == torch.float64

    monkeypatch.setattr(core_curvature, "_NO_FLOAT64", NO_FLOAT64)

    assert _tuning_dtype(post) == torch.float32


def test_mode_catches_float64() -> None:
    with pytest.raises(TypeError, match="float64"), _RaiseOnFloat64():
        torch.ones(2).double()


def _mlp(k: int) -> nn.Module:
    torch.manual_seed(0)

    return nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, k))


def _xy_binary() -> tuple[Tensor, Tensor]:
    g = torch.Generator().manual_seed(0)
    x = torch.randn(32, 4, generator=g)
    y = torch.randint(0, 2, (32, 1), generator=g).float()

    return x, y


def test_bernoulli_fit_tune_predict(no_float64) -> None:
    x, y = _xy_binary()
    post = lk.laplace(_mlp(1), [(x, y)], lk.Bernoulli())
    probs = lk.predict(post, x).probs

    assert float(post.prior.prior_precision) != 1.0
    assert probs.dtype == torch.float32


@pytest.mark.parametrize("objective", ["brier", "ece"])
def test_bernoulli_objectives(objective) -> None:
    x, y = _xy_binary()
    post = lk.laplace(_mlp(1), [(x, y)], lk.Bernoulli(), hyper_tuner=None)
    fn = getattr(lk.objectives, objective)([(x, y)])
    want = fn(post)

    with _RaiseOnFloat64():
        got = fn(post)

    assert torch.equal(got, want)


@pytest.mark.parametrize("bad", [-0.5, 1.5])
def test_bernoulli_target_checks_still_refuse(bad) -> None:
    x, y = _xy_binary()
    post = lk.laplace(_mlp(1), [(x, y)], lk.Bernoulli(), hyper_tuner=None)
    y = y.clone()
    y[3] = bad

    with pytest.raises(ValueError, match=r"\[0, 1\]"), _RaiseOnFloat64():
        lk.objectives.brier([(x, y)])(post)

    with pytest.raises(ValueError, match=r"\[0, 1\]"), _RaiseOnFloat64():
        lk.Bernoulli().check_targets(y)


@pytest.mark.parametrize("dtype", [torch.bool, torch.int64, torch.float16])
def test_bernoulli_check_targets_any_dtype(dtype) -> None:
    y = torch.tensor([0, 1, 1, 0]).to(dtype)

    with _RaiseOnFloat64():
        lk.Bernoulli().check_targets(y)

    if dtype != torch.bool:
        with pytest.raises(ValueError, match=r"got values in \[0.0, 2.0\]"):
            lk.Bernoulli().check_targets(torch.tensor([0, 2]).to(dtype))


def test_bridge(no_float64) -> None:
    g = torch.Generator().manual_seed(0)
    x, y = torch.randn(32, 4, generator=g), torch.randint(0, 3, (32,), generator=g)

    post = lk.laplace(_mlp(3), [(x, y)], lk.Categorical(), hyper_tuner=None)
    probs = lk.predict(post, x, lk.Linearized(link=lk.Bridge())).probs

    assert probs.dtype == torch.float32
    torch.testing.assert_close(probs.sum(-1), torch.ones(32))


def test_subset_of_data(no_float64) -> None:
    g = torch.Generator().manual_seed(0)
    x, y = torch.randn(32, 4, generator=g), torch.randint(0, 3, (32,), generator=g)
    fs = lk.function_space

    gp = fs.laplace(
        _mlp(3), [(x, y)], lk.Categorical(), method=fs.SubsetOfData(n_subset=8), generator=g
    )
    probs = lk.predict(gp, x).probs

    assert probs.dtype == torch.float32
    torch.testing.assert_close(probs.sum(-1), torch.ones(32))


def test_probe_double_vjp(no_float64) -> None:
    """The double-VJP check runs without float64, so the probe still finds it."""

    g = torch.Generator().manual_seed(0)
    x, y = torch.randn(32, 4, generator=g), torch.randint(0, 3, (32,), generator=g)
    post = lk.laplace(_mlp(3), [(x, y)], lk.Categorical(), hyper_tuner=None)

    assert post.caps.vjp_twice


def test_categorical_fit_tune_predict(no_float64) -> None:
    g = torch.Generator().manual_seed(0)
    x, y = torch.randn(32, 4, generator=g), torch.randint(0, 3, (32,), generator=g)
    post = lk.laplace(_mlp(3), [(x, y)], lk.Categorical())
    f = lk.sample_outputs(post, x, 4)

    assert float(post.prior.prior_precision) != 1.0
    assert lk.predict(post, x).probs.dtype == torch.float32
    assert lk.predictive.entropies(post.likelihood, f).epistemic.dtype == torch.float32

    for name in ("brier", "ece", "predictive_nll"):
        assert getattr(lk.objectives, name)([(x, y)])(post).dtype == torch.float32


def test_kfac_eigh_retry_without_float64(monkeypatch) -> None:
    """The float64 retry of a failed `eigh` runs on the CPU and matches float64 `eigh`.

    No guard here: the retry is float64 on the CPU on purpose.
    """

    monkeypatch.setattr(core_curvature, "_NO_FLOAT64", NO_FLOAT64)
    monkeypatch.setattr(lk.kfac, "_eigh_or_none", lambda m: None)
    calls: list[tuple[str, torch.dtype]] = []
    eigh = torch.linalg.eigh

    def spy(t: Tensor) -> tuple[Tensor, Tensor]:
        calls.append((t.device.type, t.dtype))
        return eigh(t)

    monkeypatch.setattr(torch.linalg, "eigh", spy)
    g = torch.Generator().manual_seed(0)
    a = torch.randn(5, 5, generator=g)
    m = a @ a.T
    evals, evecs = lk.kfac._eigh(m)
    want_evals, want_evecs = eigh(m.double())

    assert calls == [("cpu", torch.float64)]
    assert evals.dtype == evecs.dtype == torch.float32
    assert torch.equal(evals, want_evals.clamp(min=0).float())
    assert torch.equal(evecs, want_evecs.float())


def test_low_rank_test_matrix_is_a_fresh_copy() -> None:
    """`_omega` returns a copy in the asked dtype; writing to it leaves the cache alone."""

    method = lk.LowRankGGN(rank=2)
    first = method._omega(0, 6, 3, torch.float64, torch.device("cpu"))
    want = first.clone()
    first.zero_()
    again = method._omega(0, 6, 3, torch.float64, torch.device("cpu"))
    single = method._omega(0, 6, 3, torch.float32, torch.device("cpu"))

    assert torch.equal(again, want)
    assert single.dtype == torch.float32
    assert torch.equal(single, want.float())


@pytest.mark.parametrize(
    ("draw", "out", "dtype"),
    [
        ("cpu", "cpu", torch.float64),
        ("cpu", "mps", torch.float32),
        ("mps", "cpu", torch.float32),
        ("mps", "mps", torch.float32),
    ],
)
def test_subset_of_data_priorities_fit_both_devices(draw: str, out: str, dtype) -> None:
    """The priorities are drawn on the generator's device and moved to the outputs' one."""

    from laplacekit.function_space import _priority_dtype

    assert _priority_dtype(torch.device(draw), torch.device(out)) == dtype
