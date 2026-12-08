"""KFAC against numbers frozen from Curvlinops 3.0.1.

`fixtures/make_kfac_fixture.py` wrote `fixtures/kfac_curvlinops.pt` with the Curvlinops
adapter. `run_case` fits with whatever `lk.KFAC` is, so these tests check that a new
backend keeps the old numbers.
"""

from pathlib import Path

import pytest
import torch
from torch import Tensor, nn

import laplacekit as lk
from laplacekit.core import Batch, FitContext, Layout, Likelihood, ModelFn, probe

FIXTURES = Path(__file__).parent / "fixtures"
NUMBERS = FIXTURES / "kfac_curvlinops.pt"
POSTERIOR = FIXTURES / "kfac_posterior_1_4.lk"

BATCH = 6
N_BATCHES = 2
F64 = torch.float64


class _ClassFirst(nn.Module):
    """`[N, T, C]` to `[N, C, T]`."""

    def forward(self, f: Tensor) -> Tensor:
        return f.transpose(1, 2)


def _mlp(out: int) -> nn.Module:
    return nn.Sequential(nn.Linear(3, 5), nn.Tanh(), nn.Linear(5, 4), nn.Tanh(), nn.Linear(4, out))


def _cnn() -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(2, 4, 3, stride=2, padding=1, groups=2),
        nn.Tanh(),
        nn.Flatten(),
        nn.Linear(4 * 3 * 3, 3),
    )


def _seq(class_first: bool) -> nn.Module:
    layers = [nn.Linear(3, 5), nn.Tanh(), nn.Linear(5, 4)]

    if class_first:
        layers.append(_ClassFirst())

    return nn.Sequential(*layers)


def _setup(model_id: str) -> tuple[nn.Module, Likelihood, Tensor, Tensor]:
    """The model, likelihood, inputs and targets of one model id, all seeded.

    The global RNG is left as it was.
    """

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)

        return _draw(model_id)


def _draw(model_id: str) -> tuple[nn.Module, Likelihood, Tensor, Tensor]:
    n = BATCH * N_BATCHES

    if model_id == "cnn_cat":
        model = _cnn()
        x = torch.randn(n, 2, 6, 6)
        y = torch.randint(0, 3, (n,))
        lik: Likelihood = lk.Categorical()
    elif model_id in ("seq_cat", "seq_cat_class_first"):
        model = _seq(model_id == "seq_cat_class_first")
        x = torch.randn(n, 7, 3)
        y = torch.randint(0, 4, (n, 7))
        lik = lk.Categorical(class_dim=1) if model_id == "seq_cat_class_first" else lk.Categorical()
    elif model_id == "mlp_cat":
        model = _mlp(3)
        x = torch.randn(n, 3)
        y = torch.randint(0, 3, (n,))
        lik = lk.Categorical()
    elif model_id == "mlp_bernoulli":
        model = _mlp(2)
        x = torch.randn(n, 3)
        y = torch.randint(0, 2, (n, 2)).to(F64)
        lik = lk.Bernoulli()
    else:
        model = _mlp(2)
        x = torch.randn(n, 3)
        y = torch.randn(n, 2)
        lik = {
            "mlp_gauss": lk.Gaussian(sigma=0.3),
            "mlp_gauss_per_output": lk.Gaussian(sigma=torch.tensor([0.2, 0.5], dtype=F64)),
            "mlp_gauss_late": lk.Gaussian(),
        }[model_id]

    x = x.to(F64)
    y = y if not y.is_floating_point() else y.to(F64)

    return model.to(F64).eval(), lik, x, y


MODELS = (
    "mlp_cat",
    "mlp_bernoulli",
    "mlp_gauss",
    "mlp_gauss_per_output",
    "mlp_gauss_late",
    "cnn_cat",
    "seq_cat",
    "seq_cat_class_first",
)

FISHERS = {
    "exact": lk.KFAC(),
    "empirical": lk.KFAC(fisher="empirical"),
    "mc1": lk.KFAC(fisher="mc", mc_samples=1),
    "mc3": lk.KFAC(fisher="mc", mc_samples=3),
}

# The empirical Fisher can't apply a late sigma, so KFAC refuses `Gaussian()` with it.
CASES = [f"{m}-{f}" for m in MODELS for f in FISHERS if (m, f) != ("mlp_gauss_late", "empirical")]


def run_case(case_id: str, method: lk.KFAC | None = None) -> dict[str, Tensor]:
    """Fit one case by hand with `lk.KFAC` (or `method`): its statistic's sums and the
    eigenvalues.

    Keys: `a.<block>` and `g.<block>` (the factor sums), `weight` (the example count) and
    `eig.<block>` (the finalized eigenvalues).
    """

    model_id, fisher = case_id.split("-")
    model, lik, x, y = _setup(model_id)
    method = FISHERS[fisher] if method is None else method

    params = {k: v.detach() for k, v in model.named_parameters()}
    fn = ModelFn.from_module(model)
    caps = probe(fn, lik, Batch(x[:BATCH], y[:BATCH]))
    ctx = FitContext(fn, lik, Layout.by_module(params), caps)

    stat = method.init(params, ctx)

    for i in range(N_BATCHES):
        batch = Batch(x[i * BATCH : (i + 1) * BATCH], y[i * BATCH : (i + 1) * BATCH])
        stat = method.update(stat, params, batch, torch.Generator().manual_seed(i), ctx)

    op = method.finalize(stat)

    out = {f"a.{b}": v for b, v in stat.a.items()}
    out |= {f"g.{b}": v for b, v in stat.g.items()}
    out["weight"] = stat.weight
    out |= {f"eig.{b}": block.evals for b, block in op.blocks.items()}

    return {k: v.detach().clone() for k, v in out.items()}


def posterior_setup() -> tuple[nn.Module, list[tuple[Tensor, Tensor]], Tensor]:
    """The model and data of the saved posterior, and the 8 inputs its probabilities are on.

    The global RNG is left as it was.
    """

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1)
        model = _mlp(3).to(F64).eval()
        x = torch.randn(24, 3, dtype=F64)
        y = torch.randint(0, 3, (24,))
        data = [(x[i : i + 8], y[i : i + 8]) for i in range(0, 24, 8)]

        return model, data, torch.randn(8, 3, dtype=F64)


@pytest.fixture(scope="module")
def frozen() -> dict[str, dict[str, Tensor]]:
    return torch.load(NUMBERS)["cases"]


def test_every_case_is_frozen(frozen):
    assert sorted(frozen) == sorted(CASES)


@pytest.mark.parametrize("case", CASES)
def test_matches_frozen_curvlinops(case, frozen):
    got = run_case(case)
    want = frozen[case]

    assert sorted(got) == sorted(want)

    for k in want:
        torch.testing.assert_close(got[k], want[k], rtol=1e-6, atol=1e-9, msg=f"{case}: {k}")


def test_posterior_1_4_caps_load_with_the_newer_fields_empty():
    model, _, _ = posterior_setup()
    post = lk.load(POSTERIOR, model)

    assert post.caps.module_order == ("0", "2", "4")
    assert post.caps.hooked_calls == {} and post.caps.hooked_ndim == {}
    assert post.caps.hooked_positions == {} and post.caps.output_positions is None
    assert post.caps.hooked_rows == {}


def test_posterior_1_4_predicts_the_saved_probabilities():
    model, _, x = posterior_setup()
    post = lk.load(POSTERIOR, model)
    want = torch.load(NUMBERS)["posterior_probs"]

    pred = lk.predict(post, x)

    assert isinstance(pred, torch.distributions.Categorical)
    torch.testing.assert_close(pred.probs, want, rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("fisher", ["exact", "mc1", "empirical"])
def test_grouped_conv_matches_fixture(fisher, frozen):
    """A Conv2d with 2 groups gets one full G and one A over a group's inputs."""

    model, _, _, _ = _setup("cnn_cat")

    assert model[0].groups == 2

    case = f"cnn_cat-{fisher}"
    got = run_case(case)

    assert got["a.0"].shape == (10, 10) and got["g.0"].shape == (4, 4)

    for k, want in frozen[case].items():
        torch.testing.assert_close(got[k], want, rtol=1e-6, atol=1e-9, msg=f"{case}: {k}")


def test_setup_leaves_the_global_rng_alone():
    state = torch.random.get_rng_state()
    _setup("mlp_cat")
    posterior_setup()

    assert torch.equal(torch.random.get_rng_state(), state)


@pytest.mark.parametrize("case", ["seq_cat-exact", "cnn_cat-mc1", "mlp_cat-empirical"])
def test_defaults_equal_fixture(case, frozen):
    """The defaults `form="expand"` and `input_positions="all"`, given explicitly, keep the
    frozen numbers, on layers with several positions too."""

    fisher = case.split("-")[1]
    base = FISHERS[fisher]
    method = lk.KFAC(base.fisher, base.mc_samples, form="expand", input_positions="all")

    assert method == base

    got = run_case(case, method)

    for k, want in frozen[case].items():
        torch.testing.assert_close(got[k], want, rtol=1e-6, atol=1e-9, msg=f"{case}: {k}")
