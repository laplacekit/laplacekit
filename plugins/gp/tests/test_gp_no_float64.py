"""Devices without float64 (MPS): the GP methods make no float64 tensor there (#60).

CI has no MPS. `no_float64` stands in for it on the CPU, as in the core tests: the device
rule treats the CPU as having no float64, and every torch function that returns a float64
tensor raises. The guard sees only torch functions called from Python, so the tests also
check the dtypes of what the fits return.
"""

from collections.abc import Iterator

import pytest
import torch
from laplacekit_gp._lanczos import lanczos
from laplacekit_gp.points import _draw_dtype, _draws
from torch import Tensor, nn
from torch.overrides import TorchFunctionMode

import laplacekit as lk
from laplacekit import function_space as fs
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


def _blobs(n: int = 24) -> tuple[Tensor, Tensor]:
    g = torch.Generator().manual_seed(0)
    centers = torch.tensor([[-2.0, 0.0], [2.0, 0.0], [0.0, 3.0]])
    y = torch.arange(n) % 3
    x = centers[y] + 0.7 * torch.randn(n, 2, generator=g)

    return x, y


def _net(out: int = 3) -> nn.Module:
    torch.manual_seed(0)

    return nn.Sequential(nn.Linear(2, 5), nn.Tanh(), nn.Linear(5, out))


def _loader(x: Tensor, y: Tensor) -> list[tuple[Tensor, Tensor]]:
    return [(x[:12], y[:12]), (x[12:], y[12:])]


# --- the draws ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("draw", "out", "dtype"),
    [
        ("cpu", "cpu", torch.float64),
        ("cpu", "cuda", torch.float64),
        ("cpu", "mps", torch.float32),
        ("mps", "cpu", torch.float32),
        ("mps", "mps", torch.float32),
    ],
)
def test_draw_dtype_fits_both_devices(draw: str, out: str, dtype: torch.dtype) -> None:
    """The priorities and `u` are drawn on the generator's device and moved to the outputs'."""

    assert _draw_dtype(torch.device(draw), torch.device(out)) == dtype


def test_draws_follow_the_device_rule(monkeypatch) -> None:
    cpu = torch.device("cpu")
    priority, u = _draws(torch.Generator().manual_seed(0), 5, cpu)

    assert priority.dtype == u.dtype == torch.float64

    monkeypatch.setattr(core_curvature, "_NO_FLOAT64", NO_FLOAT64)

    with _RaiseOnFloat64():
        priority, u = _draws(torch.Generator().manual_seed(0), 5, cpu)

    assert priority.dtype == u.dtype == torch.float32


def test_lanczos_runs_in_the_device_wide_dtype(monkeypatch) -> None:
    g = torch.Generator().manual_seed(0)
    a = torch.randn(6, 6, generator=g)
    k = a @ a.T + torch.eye(6)
    v0 = torch.ones(6)

    q, t = lanczos(lambda v: k.to(v.dtype) @ v, v0, 3)

    assert q.dtype == t.dtype == torch.float64

    monkeypatch.setattr(core_curvature, "_NO_FLOAT64", NO_FLOAT64)

    with _RaiseOnFloat64():
        q, t = lanczos(lambda v: k.to(v.dtype) @ v, v0, 3)

    assert q.dtype == t.dtype == torch.float32
    torch.testing.assert_close(q.T @ q, torch.eye(3), atol=1e-5, rtol=0)


# --- the fits -----------------------------------------------------------------------------


@pytest.mark.parametrize("points", ["fixed", "from_data", "kmeans"])
def test_ella_fit_and_predict(points: str, no_float64) -> None:
    x, y = _blobs()
    pick = {
        "fixed": lk.gp.fixed(x[:8], generator=torch.Generator().manual_seed(1)),
        "from_data": lk.gp.from_data(8),
        "kmeans": lk.gp.kmeans(8),
    }[points]

    gp = fs.laplace(
        _net(),
        _loader(x, y),
        lk.Categorical(),
        method=lk.gp.ELLA(pick, 4),
        subset=lk.subsets.all,
        generator=torch.Generator().manual_seed(0),
    )
    probs = lk.predict(gp, x).probs

    assert gp.basis.dtype == torch.float32
    assert probs.dtype == torch.float32
    torch.testing.assert_close(probs.sum(-1), torch.ones(24))


@pytest.mark.parametrize("points", ["fixed", "from_data"])
def test_valla_fit_and_predict(points: str, no_float64) -> None:
    x, y = _blobs()
    pick = lk.gp.fixed(x[:6]) if points == "fixed" else lk.gp.from_data(6)

    gp = fs.laplace(
        _net(),
        _loader(x, y),
        lk.Categorical(),
        method=lk.gp.VaLLA(pick),
        subset=lk.subsets.all,
        generator=torch.Generator().manual_seed(0),
    )
    gp = lk.gp.fit_variational(gp, _loader(x, y), n_steps=3, lr=1e-2)
    out = lk.predict_outputs(gp, x)

    assert out.cov.diagonal().dtype == torch.float32
    assert lk.gp.variational_loss(gp, lk.Batch(x, y)).dtype == torch.float32
    assert lk.predict(gp, x).probs.dtype == torch.float32


@pytest.mark.parametrize("context", ["grid", "uniform"])
def test_fsp_fit_and_predict(context: str, monkeypatch) -> None:
    g = torch.Generator().manual_seed(0)
    x = torch.linspace(-2, 2, 24).unsqueeze(-1)
    y = torch.sin(x) + 0.1 * torch.randn(24, 1, generator=g)
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(1, 8), nn.Tanh(), nn.Linear(8, 1))
    points = lk.gp.grid(-2.0, 2.0, 8) if context == "grid" else lk.gp.uniform(-2.0, 2.0, 8)
    prior = lk.gp.FunctionPrior(lk.gp.RBF(torch.tensor(0.8), torch.tensor(1.0)))

    # Before the guard: `lk.Gaussian()` makes its default sigma in float64.
    likelihood = lk.replace(lk.Gaussian(), sigma=torch.tensor(0.1))
    monkeypatch.setattr(core_curvature, "_NO_FLOAT64", NO_FLOAT64)

    with _RaiseOnFloat64():
        post = lk.gp.fsp_laplace(
            model,
            _loader(x, y),
            likelihood,
            prior=prior,
            context=points,
            rank=6,
            subset=lk.subsets.all,
        )
        out = lk.predict_outputs(post, x)

    assert post.basis.dtype == torch.float32
    assert out.cov.diagonal().dtype == torch.float32
    assert bool((out.cov.diagonal() > 0).all())
