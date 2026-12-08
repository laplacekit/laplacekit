"""Devices without float64 (MPS): `train` makes no float64 tensor there (#60).

CI has no MPS. The device rule is patched to treat the CPU as having no float64, as in the
core tests, and every torch function that returns a float64 tensor raises. The guard sees
only torch functions called from Python, not the backward pass, so the tests also check
the dtypes of the hyperparameters.
"""

import pytest
import torch
from laplacekit_marglik.hypers import _init
from torch import Tensor, nn
from torch.overrides import TorchFunctionMode

import laplacekit as lk
from laplacekit.core import curvature as core_curvature

NO_FLOAT64 = frozenset({"cpu", "mps"})

PRIORS = [lk.priors.Isotropic, lk.priors.Layerwise, lk.priors.Diagonal]
STRUCTURES = ["scalar", "layerwise", "diagonal"]


class _RaiseOnFloat64(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))

        for t in out if isinstance(out, tuple | list) else (out,):
            if isinstance(t, Tensor) and t.dtype == torch.float64:
                raise TypeError(f"{func} made a float64 tensor on a device without float64")

        return out


def _mlp() -> nn.Module:
    torch.manual_seed(0)

    return nn.Sequential(nn.Linear(2, 4), nn.Tanh(), nn.Linear(4, 1))


def _data() -> list[tuple[Tensor, Tensor]]:
    g = torch.Generator().manual_seed(3)
    x = torch.randn(20, 2, generator=g)
    y = torch.sin(x[:, :1]) + 0.1 * torch.randn(20, 1, generator=g)

    return [(x[:10], y[:10]), (x[10:], y[10:])]


@pytest.mark.parametrize("structure", STRUCTURES)
def test_init_logs_follow_the_device_rule(structure, monkeypatch) -> None:
    params = dict(_mlp().named_parameters())
    sigma = torch.ones(1)
    hypers = _init(structure, params, 2.0, sigma)

    assert all(t.dtype == torch.float64 for t in hypers.logs)

    monkeypatch.setattr(core_curvature, "_NO_FLOAT64", NO_FLOAT64)

    with _RaiseOnFloat64():
        hypers = _init(structure, params, 2.0, sigma)

    assert all(t.dtype == torch.float32 for t in hypers.logs)
    assert all(t.requires_grad for t in hypers.logs)


@pytest.mark.parametrize("structure", STRUCTURES)
def test_init_precisions_on_the_parameters_device(structure) -> None:
    """The precision logs live with the parameters (here on `meta`), not on the CPU."""

    params = {k: v.to("meta") for k, v in _mlp().named_parameters()}
    hypers = _init(structure, params, 2.0, None)

    assert all(t.device.type == "meta" for t in hypers.prior)


@pytest.mark.parametrize("prior", PRIORS)
@pytest.mark.parametrize("sigma_init", [None, torch.ones(1)], ids=["scalar", "per-output"])
def test_train_without_float64(prior, sigma_init, monkeypatch) -> None:
    model = _mlp()

    # Before the guard: `lk.Gaussian()` makes its default sigma in float64.
    likelihood = lk.Gaussian()
    monkeypatch.setattr(core_curvature, "_NO_FLOAT64", NO_FLOAT64)

    with _RaiseOnFloat64():
        trained = lk.marglik.train(
            model,
            _data(),
            n_data=20,
            likelihood=likelihood,
            optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
            epochs=2,
            prior=prior,
            n_hypersteps=3,
            sigma_init=sigma_init,
        )

    prec = trained.posterior.prior.prior_precision
    leaves = list(prec.values()) if isinstance(prec, dict) else [prec]

    assert trained.best_epoch is not None
    assert all(torch.isfinite(torch.tensor(trained.margliks)))
    assert all(t.dtype == torch.float32 for t in leaves)
    assert len(set(trained.margliks)) > 1
