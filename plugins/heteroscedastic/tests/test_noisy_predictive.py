"""`NoisyMC`, the default predictive of `NoisyCategorical`.

The references are brute-force draws from the total logit Gaussian, built by hand from
the dense output covariance, and core's `MC` link on a plain `lk.Categorical` fit.
"""

import pytest
import torch
from laplacekit_heteroscedastic import NoisyCategorical, NoisyHead, NoisyMC
from laplacekit_heteroscedastic.predictive import _factor_draws
from torch import nn
from torch.distributions import Categorical as TorchCategorical
from torch.utils._python_dispatch import TorchDispatchMode

import laplacekit as lk
from laplacekit.core import (
    CapabilityError,
    FactorCov,
    LinkApprox,
    OutputGaussian,
    SampleCov,
)

DT = torch.float64
C, HW, N, VOID = 3, 4, 5, 255


class TwoHead(nn.Module):
    """A conv body and a `NoisyHead` on the class axis 1: outputs `[N, 2C, 4, 4]`."""

    def __init__(self) -> None:
        super().__init__()

        self.body = nn.Conv2d(2, 4, 1)
        self.head = NoisyHead(nn.Conv2d(4, C, 1), nn.Conv2d(4, C, 1), dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(torch.tanh(self.body(x)))


class MeanOnly(nn.Module):
    """`TwoHead` without its noise head: outputs `[N, C, 4, 4]`."""

    def __init__(self, two: TwoHead) -> None:
        super().__init__()

        self.body = two.body
        self.mean = two.head.mean

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mean(torch.tanh(self.body(x)))


class Flat(nn.Module):
    """An MLP with a `NoisyHead` on the last axis: outputs `[N, 2C]`."""

    def __init__(self) -> None:
        super().__init__()

        self.body = nn.Linear(2, 4)
        self.head = NoisyHead(nn.Linear(4, C), nn.Linear(4, C))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(torch.tanh(self.body(x)))


def _model(kind: str = "conv", seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)

    return (TwoHead() if kind == "conv" else Flat()).to(DT)


def _data(kind: str = "conv", seed: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)

    if kind == "flat":
        return torch.randn(N, 2, generator=g, dtype=DT), torch.randint(0, C, (N,), generator=g)

    x = torch.randn(N, 2, HW, HW, generator=g, dtype=DT)
    y = torch.randint(0, C, (N, HW, HW), generator=g)
    y[0, 0, 0] = VOID

    return x, y


def _lik(kind: str = "conv") -> NoisyCategorical:
    if kind == "flat":
        return NoisyCategorical()

    return NoisyCategorical(class_dim=1, ignore_index=VOID)


def _fit(model, data, lik, **kw) -> lk.LaplacePosterior:
    kw = {"subset": lk.subsets.named("head.mean.*"), "hessian_approx": lk.DenseGGN(), **kw}

    return lk.laplace(model, data, lik, hyper_tuner=None, **kw)


def _post(kind: str = "conv", **kw) -> tuple[lk.LaplacePosterior, torch.Tensor]:
    model = _model(kind)
    x, y = _data(kind)

    return _fit(model, [(x, y)], _lik(kind), **kw), x


def _gen(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def test_default_predictive_is_noisy_mc():
    lik = NoisyCategorical(class_dim=1)

    assert lik.default_link("exact") == NoisyMC()
    assert lik.default_link(32) == NoisyMC(n_samples=32)
    assert isinstance(NoisyMC(), LinkApprox)

    post, x = _post()
    d = lk.predict(post, x, generator=_gen())

    assert type(d) is TorchCategorical
    assert d.probs.shape == (N, HW, HW, C)
    torch.testing.assert_close(d.probs.sum(-1), torch.ones(N, HW, HW, dtype=DT))


def test_testing_laws():
    post, x = _post()
    lik = post.likelihood
    out = lk.predict_outputs(post, x)

    lk.testing.check_link(NoisyMC(), lik, out)
    lk.testing.check_predictive(lk.Linearized(), post, x)


def _brute_force(out: OutputGaussian, class_dim: int, n: int = 80_000) -> torch.Tensor:
    """The mean softmax over draws of N(mean half, mean block + diag σ²), class axis last."""

    f = out.mean
    e = f[0].numel()

    # The flat indices of the mean channels in one input's outputs.
    idx = torch.arange(e).reshape(f.shape[1:]).movedim(class_dim - 1, 0)[:C].flatten()

    mean = f.movedim(class_dim, 1)[:, :C].flatten(1)
    var = f.movedim(class_dim, 1)[:, C:].flatten(1).exp()
    cov = out.cov.per_input()[:, idx][:, :, idx] + torch.diag_embed(var)
    chol = torch.linalg.cholesky(cov)

    g = _gen(99)
    total = torch.zeros_like(mean)
    shape = f.movedim(class_dim, 1)[:, :C].shape

    for _ in range(n // 20_000):
        z = torch.randn(20_000, *mean.shape, generator=g, dtype=DT)
        logits = mean + torch.einsum("nij,snj->sni", chol, z)
        total = total + torch.softmax(logits.reshape(20_000, *shape), 2).sum(0).flatten(1)

    return (total / n).reshape(shape).movedim(1, -1)


@pytest.mark.parametrize("kind", ["conv", "flat"])
def test_noisy_mc_matches_brute_force(kind):
    post, x = _post(kind)
    lik = post.likelihood
    out = lk.predict_outputs(post, x)

    # The test means something only if both variances are of order one.
    mean_var = out.cov.diagonal().movedim(lik.class_dim, 1)[:, :C]
    assert mean_var.max() > 0.1

    want = _brute_force(out, lik.class_dim % out.mean.ndim)
    method = lk.Linearized(link=NoisyMC(20_000))
    got = lk.predict(post, x, method, generator=_gen()).probs

    # A mean of n probabilities has an SD of at most 0.5 / sqrt(n): 0.0018 for the reference's
    # 80000 draws and 0.0035 for NoisyMC(20000), 0.004 together. So 0.02 is 5 SD over every
    # entry.
    torch.testing.assert_close(got, want, atol=0.02, rtol=0)


def _quiet(model: nn.Module) -> nn.Module:
    """The model with its log-variance head fixed at -40, practically no noise."""

    with torch.no_grad():
        model.head.noise.weight.zero_()
        model.head.noise.bias.fill_(-40.0)

    return model


def test_noisy_mc_zero_noise_matches_core_mc():
    model = _quiet(_model())
    x, y = _data()

    noisy = _fit(model, [(x, y)], _lik())
    plain = _fit(
        MeanOnly(model),
        [(x, y)],
        lk.Categorical(class_dim=1, ignore_index=VOID),
        subset=lk.subsets.named("mean.*"),
    )

    got = lk.predict(noisy, x, lk.Linearized(link=NoisyMC(20_000)), generator=_gen(1)).probs
    want = lk.predict(
        plain, x, lk.Linearized(link=lk.predictive.MC(20_000)), generator=_gen(2)
    ).probs

    assert got.shape == want.shape == (N, HW, HW, C)

    # Both sides are 20000-draw estimates with an SD of about 0.0035 each, so 0.02 is
    # about 4 SD of their difference over every entry.
    torch.testing.assert_close(got, want, atol=0.02, rtol=0)


def _factor(blocks: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    """A factor F with F Fᵀ = blocks, shaped `[N, *event, E]` for `FactorCov`."""

    evals, evecs = torch.linalg.eigh(blocks)
    root = evecs * evals.clamp_min(0).sqrt().unsqueeze(-2)

    return root.reshape(*shape, root.shape[-1])


def test_noisy_mc_reads_noise_from_output_mean():
    post, x = _post(subset=lk.subsets.all, prior=lk.priors.Isotropic(1e-2))
    lik = post.likelihood
    out = lk.predict_outputs(post, x)

    # The weak prior on the noise head perturbs the log-variances in the draws.
    assert out.cov.diagonal()[:, C:].max() > 1.0

    fac = _factor(out.cov.per_input(), out.mean.shape)
    quiet = fac.clone()
    quiet[:, C:] = 0

    link = NoisyMC(40)
    got = link(lik, OutputGaussian(out.mean, FactorCov(fac)), generator=_gen(3)).probs
    want = link(lik, OutputGaussian(out.mean, FactorCov(quiet)), generator=_gen(3)).probs

    torch.testing.assert_close(got, want, atol=1e-6, rtol=0)


@pytest.mark.parametrize("kind", ["conv", "flat"])
@pytest.mark.parametrize("n_samples", [None, 20])
def test_noisy_mc_warns_when_mean_head_is_not_fitted(kind, n_samples):
    """A noise-head-only fit warns, naming the mean head and `subset=`, and still predicts."""

    # conv's exact outputs are a FactorCov, flat's a PerInputCov.
    post, x = _post(kind, subset=lk.subsets.named("head.noise.*"))
    method = lk.Linearized() if n_samples is None else lk.Linearized(n_samples=n_samples)

    with pytest.warns(UserWarning, match="subset=") as rec:
        d = lk.predict(post, x, method, generator=_gen())

    assert any("mean" in str(w.message) for w in rec)

    probs = d.probs
    assert torch.isfinite(probs).all()
    torch.testing.assert_close(probs.sum(-1), torch.ones(probs.shape[:-1], dtype=DT))


class ZeroFeatures(nn.Module):
    """A bias-free body and mean head, and a noise head with a bias: outputs `[N, 2C]`."""

    def __init__(self) -> None:
        super().__init__()

        self.body = nn.Linear(2, 4, bias=False)
        self.head = NoisyHead(nn.Linear(4, C, bias=False), nn.Linear(4, C))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(torch.tanh(self.body(x)))


def test_noisy_mc_both_heads_fitted_on_zero_features_predicts():
    """Both heads fitted, all-zero features: only the noise bias moves the draws.

    The link sees the same draws as a noise-head-only fit and cannot know the subset, so
    it warns here too. The warning is a known false alarm in this case; the prediction
    must still come back.
    """

    torch.manual_seed(0)
    model = ZeroFeatures().to(DT)
    x = torch.zeros(N, 2, dtype=DT)
    y = torch.randint(0, C, (N,), generator=_gen(1))
    post = _fit(model, [(x, y)], NoisyCategorical(), subset=lk.subsets.named("head.*"))

    with pytest.warns(UserWarning, match="subset="):
        probs = lk.predict(post, x, generator=_gen()).probs

    assert torch.isfinite(probs).all()
    torch.testing.assert_close(probs.sum(-1), torch.ones(N, dtype=DT))


def test_noisy_mc_allows_draws_that_never_move():
    """No output draw moves any logit: no epistemic part, which is not a missed mean head.

    A fitted, bias-free mean head on all-zero features gives such draws, so `NoisyMC`
    must predict (the noise alone), not refuse.
    """

    mu = torch.zeros(3, 8, dtype=DT)
    mu[:, 4:] = -2.0
    out = OutputGaussian(mu, SampleCov(torch.zeros(20, 3, 8, dtype=DT)))

    probs = NoisyMC(20)(NoisyCategorical(), out, generator=_gen(5)).probs

    assert torch.isfinite(probs).all()
    torch.testing.assert_close(probs.sum(-1), torch.ones(3, dtype=DT))


def test_noisy_mc_warns_on_draws_that_move_only_the_noise_logits():
    """Draws that move the log-variances but never the mean logits warn, then predict."""

    g = torch.Generator().manual_seed(6)
    draws = torch.zeros(20, 3, 8, dtype=DT)
    draws[..., 4:] = torch.randn(20, 3, 4, generator=g, dtype=DT)
    out = OutputGaussian(torch.zeros(3, 8, dtype=DT), SampleCov(draws))

    with pytest.warns(UserWarning, match="subset="):
        probs = NoisyMC(20)(NoisyCategorical(), out, generator=_gen(5)).probs

    # The mean logits are all zero and never move, so the noise is symmetric over classes.
    assert torch.isfinite(probs).all()
    torch.testing.assert_close(probs.sum(-1), torch.ones(3, dtype=DT))


def test_noisy_mc_keeps_tiny_probabilities_in_log_space():
    """float32 logits [0, -120] with no noise: log p_1 is -120, not -inf."""

    mu = torch.tensor([[0.0, -120.0, -torch.inf, -torch.inf]])
    out = OutputGaussian(mu, SampleCov(torch.zeros(20, 1, 4)))

    d = NoisyMC(20)(NoisyCategorical(), out, generator=_gen())
    want = torch.log_softmax(mu[:, :2], -1)

    torch.testing.assert_close(d.log_prob(torch.tensor([1])), want[:, 1])
    torch.testing.assert_close(d.logits, want)


def test_noisy_mc_sample_cov_and_chunks():
    post, x = _post()
    method = lk.Linearized(n_samples=20)

    a = lk.predict(post, x, method, generator=_gen(4)).probs
    b = lk.predict(post, x, method, generator=_gen(4)).probs
    c = lk.predict(post, x, method, generator=_gen(5)).probs

    assert torch.equal(a, b)
    assert not torch.allclose(a, c)
    assert torch.isfinite(lk.predict(post, x, method).probs).all()

    with pytest.raises(ValueError, match="n_samples=40") as e:
        lk.predict(post, x, lk.Linearized(link=NoisyMC(n_samples=40), n_samples=20))

    assert "lk.Linearized" in str(e.value)


def test_noisy_mc_draws_of_sample_cov_by_hand():
    """4 of 10 stored draws: those at the first 4 positions of a permutation."""

    lik = NoisyCategorical()
    g = _gen(6)
    mu = torch.randn(N, 2 * C, generator=g, dtype=DT)
    mu[:, C:] = -torch.inf  # no logit noise
    draws = torch.randn(10, N, 2 * C, generator=g, dtype=DT)

    got = NoisyMC(4)(lik, OutputGaussian(mu, SampleCov(draws)), generator=_gen(7)).probs

    # The link spawns the generator for the draws first.
    idx = torch.randperm(10, generator=lk.core.spawn_generator(_gen(7)))[:4]
    assert set(idx.tolist()) != {0, 1, 2, 3}

    want = torch.softmax(mu[:, :C] + draws[idx, :, :C], -1).mean(0)

    torch.testing.assert_close(got, want)


class _Largest(TorchDispatchMode):
    """The largest tensor any op makes, in entries."""

    def __init__(self) -> None:
        super().__init__()

        self.numel = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))

        for t in out if isinstance(out, tuple | list) else (out,):
            if isinstance(t, torch.Tensor):
                self.numel = max(self.numel, t.numel())

        return out


@pytest.mark.parametrize("kind", ["sample", "factor"])
def test_noisy_mc_memory_flat_in_draws(kind):
    g = _gen(8)
    shape = (N, 2 * C, 10, 10)  # many outputs per draw, so one draw outweighs the rest
    mu = torch.randn(shape, generator=g, dtype=DT)

    if kind == "sample":
        cov = SampleCov(torch.randn(40, *shape, generator=g, dtype=DT))
    else:
        cov = FactorCov(torch.randn(*shape, 4, generator=g, dtype=DT))

    with _Largest() as largest:
        NoisyMC(40)(NoisyCategorical(class_dim=1), OutputGaussian(mu, cov), generator=_gen(9))

    assert largest.numel <= 8 * mu.numel()


def _quiet_factor(
    mu_shape: tuple[int, ...], rank: int, g: torch.Generator
) -> tuple[torch.Tensor, FactorCov]:
    """A mean with no logit noise to speak of, and a `FactorCov` of the given rank."""

    mu = torch.randn(mu_shape, generator=g, dtype=DT)
    mu[:, C:] = -40.0  # sigma = exp(-20)
    fac = torch.randn(*mu_shape, rank, generator=g, dtype=DT) / rank**0.5

    return mu, FactorCov(fac)


def test_noisy_mc_factor_normals_flat_in_draws():
    """A wide factor: at most 8 rows of normals exist at once."""

    rank = 4096
    mu, cov = _quiet_factor((1, 2 * C), rank, _gen(30))

    with _Largest() as largest:
        NoisyMC(37)(NoisyCategorical(), OutputGaussian(mu, cov), generator=_gen(31))

    assert largest.numel <= 8 * rank


def test_noisy_mc_factor_draws_normals_in_chunks_of_eight():
    """The normals come from the first spawned generator, 8 rows per call of `randn`."""

    mu, cov = _quiet_factor((N, 2 * C), 3, _gen(32))

    got = NoisyMC(13)(NoisyCategorical(), OutputGaussian(mu, cov), generator=_gen(33)).probs

    gen = lk.core.spawn_generator(_gen(33))
    z = [torch.randn(k, 3, generator=gen, dtype=DT) for k in (8, 5)]
    f = mu + torch.einsum("...r,sr->s...", cov.factor, torch.cat(z))
    want = torch.softmax(f[..., :C], -1).mean(0)

    torch.testing.assert_close(got, want)


def test_noisy_mc_factor_draws_match_cov_sample():
    """The output draws are `cov.sample`'s under the same generator."""

    mu, cov = _quiet_factor((N, 2 * C), 3, _gen(34))

    got = NoisyMC(13)(NoisyCategorical(), OutputGaussian(mu, cov), generator=_gen(35)).probs

    f = mu + cov.sample(13, generator=lk.core.spawn_generator(_gen(35)))
    want = torch.softmax(f[..., :C], -1).mean(0)

    torch.testing.assert_close(got, want)


def test_noisy_mc_extreme_log_variance():
    g = _gen(10)
    mu = torch.randn(N, 2 * C, generator=g)
    mu[:, C:] = 200.0
    cov = FactorCov(torch.randn(N, 2 * C, 3, generator=g))

    probs = NoisyMC(20)(NoisyCategorical(), OutputGaussian(mu, cov), generator=_gen()).probs

    assert probs.dtype == torch.float32
    assert torch.isfinite(probs).all()
    torch.testing.assert_close(probs.sum(-1), torch.ones(N), atol=1e-5, rtol=0)


def test_noisy_mc_draws_fresh_noise_per_draw():
    """Each draw has its own ε, so the variance over rows falls as 1/S."""

    rows, s = 4000, 16
    mu = torch.zeros(rows, 2 * C, dtype=DT)
    mu[:, C:] = torch.log(torch.tensor(4.0))

    # 16 identical draws that barely move the mean logits: all the spread is the noise.
    draws = torch.zeros(s, rows, 2 * C, dtype=DT)
    draws[:, :, :C] = 1e-3

    out = OutputGaussian(mu, SampleCov(draws))
    probs = NoisyMC(s)(NoisyCategorical(), out, generator=_gen()).probs
    eps = torch.randn(200_000, C, generator=_gen(12), dtype=DT)
    single = torch.softmax(1e-3 + 2.0 * eps, -1)[:, 0].var()

    # The ratio's relative SD is about 0.02. ε shared within a chunk of 8 gives about 8,
    # and ε shared between rows gives about 0.
    ratio = probs[:, 0].var() / (single / s)

    assert 0.8 <= ratio <= 1.25


def test_noisy_mc_needs_a_draw():
    with pytest.raises(ValueError, match="n_samples >= 1"):
        NoisyMC(0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_noisy_mc_half_precision_computes_in_float32(dtype):
    g = _gen(13)
    mu = torch.randn(N, 2 * C, generator=g).to(dtype)
    cov = FactorCov(torch.randn(N, 2 * C, 3, generator=g).to(dtype))

    probs = NoisyMC(20)(NoisyCategorical(), OutputGaussian(mu, cov), generator=_gen()).probs

    assert probs.dtype == torch.float32
    torch.testing.assert_close(probs.sum(-1), torch.ones(N), atol=1e-5, rtol=0)


def test_noisy_mc_projects_a_half_precision_factor_in_float32():
    """Factor entries near the float16 max: the projection overflows in float16."""

    rank = 4
    g = _gen(14)
    mu = torch.zeros(N, 2 * C)
    mu[:, C:] = -40.0  # sigma = exp(-20)
    fac = torch.zeros(N, 2 * C, rank)
    fac[:, :C] = 6e4 * torch.randn(N, C, rank, generator=g).sign()
    mu, fac = mu.half(), fac.half()

    out = OutputGaussian(mu, FactorCov(fac))
    probs = NoisyMC(13)(NoisyCategorical(), out, generator=_gen(15)).probs

    assert torch.isfinite(probs).all()

    # The same float16 normals, projected in float32.
    gen = lk.core.spawn_generator(_gen(15))
    z = torch.cat([torch.randn(k, rank, generator=gen, dtype=torch.float16) for k in (8, 5)])
    f = mu.float() + torch.einsum("...r,sr->s...", fac.float(), z.float())
    want = torch.softmax(f[..., :C], -1).mean(0)

    torch.testing.assert_close(probs, want)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_factor_draws_ignore_autocast(dtype):
    """Under autocast the projection still runs in the compute dtype, not bfloat16."""

    fac = torch.randn(N, 2 * C, 3, generator=_gen(16)).to(dtype)
    want = list(_factor_draws(fac, 13, _gen(17)))

    with torch.autocast("cpu", dtype=torch.bfloat16):
        got = list(_factor_draws(fac, 13, _gen(17)))

    assert [d.dtype for d in got] == [torch.float32] * 2

    for a, b in zip(got, want, strict=True):
        assert torch.equal(a, b)


def test_noisy_mc_refuses_other_likelihoods():
    g = _gen(11)
    out = OutputGaussian(torch.randn(N, 2 * C, generator=g), FactorCov(torch.randn(N, 2 * C, 2)))

    assert not NoisyMC().supports(lk.Categorical(), out.mean)

    with pytest.raises(CapabilityError, match="NoisyCategorical"):
        NoisyMC()(lk.Categorical(), out)

    assert NoisyMC().supports(NoisyCategorical(), out.mean)

    # The core links that read the logits directly refuse the joined halves.
    post, x = _post()
    assert not lk.predictive.Probit().supports(post.likelihood, out.mean)

    with pytest.raises(CapabilityError):
        lk.predict(post, x, lk.Linearized(link=lk.predictive.Probit()))


def test_weight_samples_and_core_mc_work():
    post, x = _post()
    methods = [lk.WeightSamples(4), lk.Linearized(link=lk.predictive.MC(8), n_samples=8)]

    for method in methods:
        probs = lk.predict(post, x, method, generator=_gen()).probs

        assert probs.shape == (N, HW, HW, C)
        torch.testing.assert_close(probs.sum(-1), torch.ones(N, HW, HW, dtype=DT))


def test_entropies_from_a_posterior():
    post, x = _post()
    f = lk.sample_outputs(post, x, 8, generator=_gen())

    h = lk.predictive.entropies(post.likelihood, f)

    for part in (h.total, h.aleatoric, h.epistemic):
        assert part.shape == (N, HW, HW)
        assert torch.isfinite(part).all()

    assert h.epistemic.max() > 1e-4


def test_objectives_with_void():
    post, x = _post()
    _, y = _data()

    assert (y == VOID).any()

    nll = lk.objectives.predictive_nll([(x, y)], generator=_gen())(post)
    ece = lk.objectives.ece([(x, y)], generator=_gen())(post)

    assert torch.isfinite(torch.as_tensor(nll))
    assert torch.isfinite(torch.as_tensor(ece))
