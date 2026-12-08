import copy
import dataclasses
import importlib
import io
import json
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor, nn

import laplacekit as lk
import laplacekit.core as core
from laplacekit.core import Batch, FitContext, Layout, ModelFn, probe
from laplacekit.kfac import KFAC, KronStat

N_BATCHES = 4
BATCH = 8
EIGH_NAN_FACTOR = Path(__file__).parent / "fixtures" / "kfac_factor_eigh_nan.json"


def make(kind: str, bias: bool = True, dtype: torch.dtype = torch.float64):
    torch.manual_seed(0)
    out = 3 if kind == "cat" else 2
    model = nn.Sequential(
        nn.Linear(3, 6, bias=bias),
        nn.Tanh(),
        nn.Linear(6, 5, bias=bias),
        nn.Tanh(),
        nn.Linear(5, out, bias=bias),
    ).to(dtype)
    model.eval()
    lik = (
        lk.Categorical()
        if kind == "cat"
        else lk.replace(lk.Gaussian(), sigma=torch.as_tensor(torch.tensor(0.3, dtype=dtype)))
    )
    x = torch.randn(N_BATCHES * BATCH, 3, dtype=dtype)
    y = (
        torch.randint(0, 3, (x.shape[0],))
        if kind == "cat"
        else torch.randn(x.shape[0], out).to(dtype)
    )
    params = {k: v.detach() for k, v in model.named_parameters()}
    batch = Batch(x[:BATCH], y[:BATCH])
    caps = probe(ModelFn.from_module(model), lik, batch)
    ctx = FitContext(ModelFn.from_module(model), lik, Layout.by_module(params), caps)

    return model, ctx, params, x, y


def batches(x: Tensor, y: Tensor) -> list[Batch]:
    return [
        Batch(x[i * BATCH : (i + 1) * BATCH], y[i * BATCH : (i + 1) * BATCH])
        for i in range(N_BATCHES)
    ]


def _gen(i: int) -> torch.Generator:
    """The generator of batch `i` in these hand folds."""

    return torch.Generator().manual_seed(i)


def fold(method: KFAC, params, ctx, bs) -> KronStat:
    stat = method.init(params, ctx)

    for i, b in enumerate(bs):
        stat = method.update(stat, params, b, _gen(i), ctx)

    return stat


def blockdiag_dense(op: core.BlockDiag, ctx: FitContext) -> Tensor:
    mats = []

    for b in ctx.layout.blocks:
        n = ctx.layout.size(b)
        eye = torch.eye(n, dtype=next(iter(ctx.model.module.parameters())).dtype)
        mats.append(torch.stack([op.blocks[b].mv(eye[i]) for i in range(n)], dim=1))

    return torch.block_diag(*mats)


def test_monoid_law():
    _, ctx, params, x, y = make("cat")
    method = KFAC()
    bs = batches(x, y)
    left = fold(method, params, ctx, bs[:2])
    right = method.init(params, ctx)

    for i, b in enumerate(bs[2:]):
        right = method.update(right, params, b, _gen(i + 2), ctx)

    joint = fold(method, params, ctx, bs)
    comb = left + right

    for k in joint.a:
        torch.testing.assert_close(comb.a[k], joint.a[k], rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(comb.g[k], joint.g[k], rtol=1e-12, atol=1e-12)

    assert comb.weight == joint.weight == N_BATCHES * BATCH


def test_monoid_law_with_a_masked_example():
    """Folding two halves and adding them gives the joint fold, kept weight included,
    when one half holds a fully masked example."""

    _, ctx, params, x, y = make("cat")
    ctx = dataclasses.replace(ctx, likelihood=lk.Categorical(ignore_index=-100))
    y = y.clone()
    y[3] = -100
    method = KFAC()
    bs = batches(x, y)

    left = fold(method, params, ctx, bs[:2])
    right = method.init(params, ctx)

    for i, b in enumerate(bs[2:]):
        right = method.update(right, params, b, _gen(i + 2), ctx)

    joint = fold(method, params, ctx, bs)
    comb = left + right

    assert float(joint.kept_weight) == N_BATCHES * BATCH - 1
    torch.testing.assert_close(comb.kept_weight, joint.kept_weight, rtol=0, atol=0)
    torch.testing.assert_close(comb.weight, joint.weight, rtol=0, atol=0)

    got, want = method.finalize(comb), method.finalize(joint)

    torch.testing.assert_close(
        blockdiag_dense(got, ctx), blockdiag_dense(want, ctx), rtol=1e-10, atol=1e-12
    )


def test_half_precision_weights_sum_in_the_statistic_dtype():
    """Two float16 weights of 40000 sum to inf in float16; the statistic counts 80000."""

    _, ctx, params, x, y = make("cat")
    w = torch.full((2,), 40000.0, dtype=torch.float16)
    stat = KFAC().update(KFAC().init(params, ctx), params, Batch(x[:2], y[:2], w), _gen(0), ctx)

    assert float(stat.weight) == 80000.0


@pytest.mark.parametrize("fisher", ["exact", "mc"])
def test_negative_weights_raise_value_error(fisher):
    """As in the other methods: a negative weight is a bad value, not a bad shape."""

    _, ctx, params, x, y = make("cat")
    w = torch.ones(BATCH, dtype=torch.float64)
    w[3] = -1

    with pytest.raises(ValueError, match="non-negative") as err:
        fold(KFAC(fisher=fisher), params, ctx, [Batch(x[:BATCH], y[:BATCH], w)])

    assert not isinstance(err.value, core.StructureError)


def test_mc_follows_the_generator():
    _, ctx, params, x, y = make("cat")
    method = KFAC(fisher="mc")
    b = batches(x, y)[0]

    def one(seed: int) -> KronStat:
        gen = torch.Generator().manual_seed(seed)
        return method.update(method.init(params, ctx), params, b, gen, ctx)

    s1, s2, s3 = one(1), one(1), one(2)
    k = next(iter(s1.g))

    torch.testing.assert_close(s1.g[k], s2.g[k])
    assert not torch.allclose(s1.g[k], s3.g[k])


def test_unsupported_likelihood_refused_at_init():
    _, ctx, params, _, _ = make("cat")

    class Other:
        pass

    bad = FitContext(ctx.model, Other(), ctx.layout, ctx.caps)  # ty: ignore[invalid-argument-type]

    with pytest.raises(lk.CapabilityError, match="Other"):
        KFAC().init(params, bad)


def test_unhooked_block_refused_at_init():
    _, ctx, params, _, _ = make("cat")
    caps = ctx.caps
    caps = lk.replace(caps, hooked_types={k: v for k, v in caps.hooked_types.items() if k != "2"})
    bad = FitContext(ctx.model, ctx.likelihood, ctx.layout, caps)

    with pytest.raises(lk.CapabilityError, match=r"hooks.*: 2$"):
        KFAC().init(params, bad)


def test_front_door():
    model, _, _, x, y = make("cat", dtype=torch.float32)
    data = [
        (x[i * BATCH : (i + 1) * BATCH], y[i * BATCH : (i + 1) * BATCH]) for i in range(N_BATCHES)
    ]
    post = lk.laplace(
        model, data, likelihood=lk.Categorical(), subset=lk.subsets.all, hessian_approx=lk.KFAC()
    )

    assert "KFAC" in repr(post)
    assert lk.predict(post, x[:4]) is not None
    assert all(p.grad is None for p in model.parameters())


def test_empty_params_refused():
    _, ctx, _, _, _ = make("cat")

    with pytest.raises(lk.CapabilityError, match="at least one parameter"):
        KFAC().init({}, ctx)


def test_weight_only_subset_drops_the_bias_column():
    """Weights without their biases: `A` is the inputs' second moment with no ones column,
    and `G` is that of the whole layer."""

    model, ctx, full, x, y = make("cat")
    params = {k: v for k, v in full.items() if k.endswith("weight")}
    lik = lk.Categorical()
    weights_only = FitContext(ctx.model, lik, Layout.by_module(params), ctx.caps)
    method = KFAC()
    stat = fold(method, params, weights_only, batches(x, y))
    whole = fold(method, full, ctx, batches(x, y))

    assert all(not k.has_bias for k in method.finalize(stat).blocks.values())

    torch.testing.assert_close(stat.a["0"], x.T @ x, rtol=1e-12, atol=1e-12)

    for b in whole.a:
        torch.testing.assert_close(stat.a[b], whole.a[b][:-1, :-1], rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(stat.g[b], whole.g[b], rtol=1e-12, atol=1e-12)


def test_class_axis_per_position_matches_kfac_expand():
    """Logits [N, T, C], as a language model's: KFAC-expand over the positions.

    For one Linear layer with a folded bias, x~ = [x, 1]:
    A = sum_{n,t} x~ x~^T / (N T) and G = sum_{n,t} H_{nt}, and the full-data
    matrix is G kron A in the order (out, in + 1).
    """

    torch.manual_seed(0)
    n, t, d, c = 6, 3, 2, 4
    model = nn.Sequential(nn.Linear(d, c)).double().eval()
    x = torch.randn(n, t, d, dtype=torch.float64)
    y = torch.randint(0, c, (n, t))
    params = {k: v.detach() for k, v in model.named_parameters()}
    lik = lk.Categorical()
    caps = probe(ModelFn.from_module(model), lik, Batch(x[:2], y[:2]))
    ctx = FitContext(ModelFn.from_module(model), lik, Layout.by_module(params), caps)
    method = KFAC()
    bs = [Batch(x[:3], y[:3]), Batch(x[3:], y[3:])]
    ours = blockdiag_dense(method.finalize(fold(method, params, ctx, bs)), ctx) * n

    xt = torch.cat([x, torch.ones(n, t, 1, dtype=x.dtype)], dim=-1).reshape(n * t, d + 1)
    a = xt.T @ xt / (n * t)
    p = torch.softmax(model(x), dim=-1).detach().reshape(n * t, c)
    g = (torch.diag_embed(p) - p.unsqueeze(-1) * p.unsqueeze(-2)).sum(0)
    full = torch.kron(g, a)  # order (out, in + 1)

    # Ours: weight row-major, then bias.
    aug = torch.arange(c * (d + 1)).reshape(c, d + 1)
    order = torch.cat([aug[:, :d].reshape(-1), aug[:, d]])
    want = full[order][:, order]

    torch.testing.assert_close(ours, want, rtol=1e-10, atol=1e-12)


def _flat(post, params) -> Tensor:
    """Params-shaped tensors, with any leading sample axes, as [..., P] in layout order."""

    parts = []

    for n in post.mean:
        lead = params[n].shape[: params[n].ndim - len(post.layout.shapes[n])]
        parts.append(params[n].reshape(*lead, -1))

    return torch.cat(parts, dim=-1)


def test_marginal_variance_and_weight_samples_on_kfac_posterior():
    model, _, _, x, y = make("cat")
    post = lk.laplace(
        model, batches(x, y), likelihood=lk.Categorical(), subset=lk.subsets.all,
        hessian_approx=lk.KFAC(), hyper_tuner=None,
    )  # fmt: skip
    cov = torch.linalg.inv(blockdiag_dense(post.precision(), post))

    torch.testing.assert_close(_flat(post, post.variance), cov.diagonal())

    draws = post.sample(20000, generator=torch.Generator().manual_seed(1))
    centred = _flat(post, draws) - _flat(post, post.mean)

    emp = centred.T @ centred / 20000

    torch.testing.assert_close(emp, cov, rtol=0, atol=0.05 * float(cov.abs().max()))

    d = lk.predict(post, x[:4], lk.WeightSamples(n_samples=8))

    assert d.probs.shape == (4, 3) and torch.isfinite(d.probs).all()


def test_kfac_operator_keeps_factors():
    """`evals == count * outer(lg, la)`; the factors rebuild the operator's block, and `A` is
    the per-example average of the first layer's inputs (with a ones column for the bias)."""

    model, ctx, params, x, y = make("cat")
    method = KFAC()
    op = method.finalize(fold(method, params, ctx, batches(x, y)))
    want = blockdiag_dense(op, ctx)
    start = 0

    for b in ctx.layout.blocks:
        blk = op.blocks[b]
        la, lg, count = blk.factors

        assert float(count) == 1.0
        torch.testing.assert_close(blk.evals, count * torch.outer(lg, la))

        # [W | b] in folded order, then to layout order (weight row-major, then bias).
        a = blk.evecs_a @ torch.diag(la) @ blk.evecs_a.T
        g = blk.evecs_g @ torch.diag(lg) @ blk.evecs_g.T
        out, n_in = g.shape[0], a.shape[0]
        idx = [i * n_in + j for i in range(out) for j in range(n_in - 1)]
        idx = torch.tensor(idx + [i * n_in + n_in - 1 for i in range(out)])
        n = ctx.layout.size(b)

        torch.testing.assert_close(
            torch.kron(g, a)[idx][:, idx], want[start : start + n, start : start + n]
        )

        start += n

    xb = torch.cat([x, torch.ones(x.shape[0], 1, dtype=x.dtype)], dim=1)
    la, _, _ = op.blocks["0"].factors
    qa = op.blocks["0"].evecs_a

    torch.testing.assert_close(qa @ torch.diag(la) @ qa.T, xb.T @ xb / x.shape[0])

    three = op.blocks["2"].scaled(torch.tensor(3.0, dtype=torch.float64))
    la, lg, count = three.factors

    assert float(count) == 3.0
    torch.testing.assert_close(three.evals, count * torch.outer(lg, la))
    assert op.blocks["2"].add_isotropic(torch.tensor(1.0, dtype=torch.float64)).factors == ()


# --- the empirical Fisher ------------------------------------------------------------------


def _score(lik, f: Tensor, y: Tensor, param: Tensor) -> Tensor:
    """grad of log p(y | f) with respect to `param`, flattened row-major."""

    (g,) = torch.autograd.grad(lik.log_prob(f, y).sum(), param)

    return g.reshape(-1)


@pytest.mark.parametrize("kind", ["cat", "gauss"])
def test_kfac_empirical_single_example_is_exact(kind):
    """One example: A = x x^T and G = d d^T with d = grad_f log p, so G kron A = g g^T."""

    torch.manual_seed(0)
    out = 3 if kind == "cat" else 2
    model = nn.Sequential(nn.Linear(4, out, bias=False)).double().eval()
    lik = lk.Categorical() if kind == "cat" else lk.Gaussian(1.0)
    x = torch.randn(1, 4, dtype=torch.float64)
    y = torch.tensor([2]) if kind == "cat" else torch.randn(1, out, dtype=torch.float64)
    params = {k: v.detach() for k, v in model.named_parameters()}
    caps = probe(ModelFn.from_module(model), lik, Batch(x, y))
    ctx = FitContext(ModelFn.from_module(model), lik, Layout.by_module(params), caps)

    method = KFAC(fisher="empirical")
    op = method.finalize(fold(method, params, ctx, [Batch(x, y)]))
    ours = blockdiag_dense(op, ctx)

    g = _score(lik, model(x), y, model[0].weight)

    torch.testing.assert_close(ours, torch.outer(g, g), rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("kind", ["cat", "gauss"])
def test_kfac_empirical_matches_explicit_kron(kind):
    """Two layers with biases over a batch: per layer, A = sum_n x~ x~^T / N and
    G = sum_n d_n d_n^T with d_n the score's gradient at the layer's output."""

    torch.manual_seed(0)
    n, d_in, hidden = 7, 3, 4
    out = 3 if kind == "cat" else 2
    model = (
        nn.Sequential(nn.Linear(d_in, hidden), nn.Tanh(), nn.Linear(hidden, out)).double().eval()
    )
    lik = lk.Categorical() if kind == "cat" else lk.Gaussian(1.0)
    x = torch.randn(n, d_in, dtype=torch.float64)
    y = torch.randint(0, out, (n,)) if kind == "cat" else torch.randn(n, out, dtype=torch.float64)
    params = {k: v.detach() for k, v in model.named_parameters()}
    caps = probe(ModelFn.from_module(model), lik, Batch(x, y))
    ctx = FitContext(ModelFn.from_module(model), lik, Layout.by_module(params), caps)

    method = KFAC(fisher="empirical")
    bs = [Batch(x[:3], y[:3]), Batch(x[3:], y[3:])]
    op = method.finalize(fold(method, params, ctx, bs))
    ours = blockdiag_dense(op, ctx) * n

    assert all(len(blk.factors) == 3 for blk in op.blocks.values())  # kept for KronSum

    # The layers by hand, to reach each layer's input and output.
    z1 = model[0](x)
    h = torch.tanh(z1)
    z2 = model[2](h)
    d1, d2 = torch.autograd.grad(lik.log_prob(z2, y).sum(), (z1, z2))

    blocks = []

    for inp, d in [(x, d1), (h.detach(), d2)]:
        xt = torch.cat([inp, torch.ones(n, 1, dtype=inp.dtype)], dim=1)
        a = xt.T @ xt / n
        g = d.T @ d
        full = torch.kron(g, a)  # order (out, in + 1)
        o, i = d.shape[1], inp.shape[1]
        aug = torch.arange(o * (i + 1)).reshape(o, i + 1)
        order = torch.cat([aug[:, :i].reshape(-1), aug[:, i]])  # weight row-major, then bias
        blocks.append(full[order][:, order])

    torch.testing.assert_close(ours, torch.block_diag(*blocks), rtol=1e-10, atol=1e-12)


def test_kfac_empirical_class_axis_per_position():
    """Logits [N, T, C] with targets [N, T]: KFAC-expand over the positions, with
    G = sum_{n,t} d_nt d_nt^T and d_nt the score's gradient at position t."""

    torch.manual_seed(0)
    n, t, d, c = 6, 3, 2, 4
    model = nn.Sequential(nn.Linear(d, c)).double().eval()
    x = torch.randn(n, t, d, dtype=torch.float64)
    y = torch.randint(0, c, (n, t))
    params = {k: v.detach() for k, v in model.named_parameters()}
    lik = lk.Categorical()
    caps = probe(ModelFn.from_module(model), lik, Batch(x[:2], y[:2]))
    ctx = FitContext(ModelFn.from_module(model), lik, Layout.by_module(params), caps)

    method = KFAC(fisher="empirical")
    bs = [Batch(x[:3], y[:3]), Batch(x[3:], y[3:])]
    ours = blockdiag_dense(method.finalize(fold(method, params, ctx, bs)), ctx) * n

    f = model(x)
    (score,) = torch.autograd.grad(lik.log_prob(f, y).sum(), f)
    xt = torch.cat([x, torch.ones(n, t, 1, dtype=x.dtype)], dim=-1).reshape(n * t, d + 1)
    a = xt.T @ xt / (n * t)
    g = score.reshape(n * t, c).T @ score.reshape(n * t, c)
    full = torch.kron(g, a)  # order (out, in + 1)
    aug = torch.arange(c * (d + 1)).reshape(c, d + 1)
    order = torch.cat([aug[:, :d].reshape(-1), aug[:, d]])

    torch.testing.assert_close(ours, full[order][:, order], rtol=1e-10, atol=1e-12)


class _Segmenter(nn.Module):
    """A conv net with logits [N, C, H, W], or [N, H, W, C] when `last`."""

    def __init__(self, net: nn.Module, last: bool) -> None:
        super().__init__()
        self.net = net
        self.last = last

    def forward(self, x: Tensor) -> Tensor:
        f = self.net(x)

        return f.permute(0, 2, 3, 1) if self.last else f


@pytest.mark.parametrize("fisher", ["exact", "mc", "empirical"])
def test_class_dim_1_matches_class_last(fisher):
    """Logits [N, C, H, W] with `Categorical(class_dim=1)` give the factors of the same
    weights with the logits permuted to [N, H, W, C] and `Categorical()`."""

    torch.manual_seed(0)
    n, c, h, w = 6, 3, 4, 4
    net = (
        nn.Sequential(nn.Conv2d(2, 4, 3, padding=1), nn.Tanh(), nn.Conv2d(4, c, 1)).double().eval()
    )
    x = torch.randn(n, 2, h, w, dtype=torch.float64)
    y = torch.randint(0, c, (n, h, w))
    bs = [Batch(x[:3], y[:3]), Batch(x[3:], y[3:])]

    def dense(lik: lk.Categorical, last: bool) -> Tensor:
        model = _Segmenter(net, last).eval()
        params = {k: v.detach() for k, v in model.named_parameters()}
        caps = probe(ModelFn.from_module(model), lik, bs[0])
        ctx = FitContext(ModelFn.from_module(model), lik, Layout.by_module(params), caps)
        method = KFAC(fisher=fisher)

        return blockdiag_dense(method.finalize(fold(method, params, ctx, bs)), ctx)

    ours = dense(lk.Categorical(class_dim=1), last=False)
    want = dense(lk.Categorical(), last=True)

    torch.testing.assert_close(ours, want, rtol=1e-10, atol=1e-12)


def test_kfac_empirical_requires():
    hooks = (nn.Linear, nn.Conv1d, nn.Conv2d)
    want = core.Requirements(hooks=hooks, needs_targets=True, late_scale=False)

    assert KFAC(fisher="empirical").requires == want
    assert KFAC().requires == core.Requirements(hooks=hooks)
    assert KFAC().requires.weights


def test_kfac_empirical_needs_targets_before_data():
    model, ctx, params, x, _ = make("cat")
    method = KFAC(fisher="empirical")

    with pytest.raises(lk.CapabilityError, match="needs targets"):
        method.update(
            method.init(params, ctx),
            params,
            Batch(x[:BATCH]),
            torch.Generator().manual_seed(0),
            ctx,
        )

    class Counting:
        def __init__(self, items):
            self.items, self.pulled = items, 0

        def __iter__(self):
            for it in self.items:
                self.pulled += 1
                yield it

    ld = Counting([Batch(x[:BATCH]), Batch(x[BATCH : 2 * BATCH])])

    with pytest.raises(lk.CapabilityError, match="needs targets"):
        lk.laplace(model, ld, likelihood=lk.Categorical(), hessian_approx=method, hyper_tuner=None)

    assert ld.pulled == 1  # the probe's batch only


def test_kfac_empirical_refuses_late_sigma():
    req = KFAC(fisher="empirical").requires

    with pytest.raises(lk.CapabilityError, match="late hyperparameter"):
        core.check_likelihood(req, lk.Gaussian(), "KFAC")

    core.check_likelihood(req, lk.Gaussian(1.0), "KFAC")
    core.check_likelihood(KFAC().requires, lk.Gaussian(), "KFAC")

    model, ctx, params, x, y = make("gauss")  # a context built by hand, with sigma = 0.3

    with pytest.raises(lk.CapabilityError, match="late hyperparameter"):
        KFAC(fisher="empirical").init(params, ctx)

    with pytest.raises(lk.CapabilityError, match="late hyperparameter"):
        lk.laplace(
            model,
            batches(x, y),
            likelihood=lk.Gaussian(),
            hessian_approx=KFAC(fisher="empirical"),
            hyper_tuner=None,
        )


@pytest.mark.parametrize("fisher", ["exact", "empirical"])
def test_kfac_per_output_sigma_matches_explicit_kron(fisher):
    """A per-output sigma is fixed at fit time, so the empirical Fisher takes it too. Per
    layer, A = sum_n x x^T / N and G = sum_n J_n^T Λ J_n (exact) or sum_n d_n d_n^T with
    d_n = J_n^T (y_n - f_n) / sigma² (empirical), by hand on a bias-free two-layer net."""

    torch.manual_seed(0)
    n, d_in, hidden = 7, 3, 4
    sigma = torch.tensor([0.4, 1.7], dtype=torch.float64)
    model = (
        nn.Sequential(
            nn.Linear(d_in, hidden, bias=False), nn.Tanh(), nn.Linear(hidden, 2, bias=False)
        )
        .double()
        .eval()
    )
    lik = lk.replace(lk.Gaussian(), sigma=torch.as_tensor(sigma))
    x = torch.randn(n, d_in, dtype=torch.float64)
    y = torch.randn(n, 2, dtype=torch.float64)
    params = {k: v.detach() for k, v in model.named_parameters()}
    caps = probe(ModelFn.from_module(model), lik, Batch(x, y))
    ctx = FitContext(ModelFn.from_module(model), lik, Layout.by_module(params), caps)

    method = KFAC(fisher=fisher)
    op = method.finalize(fold(method, params, ctx, [Batch(x[:3], y[:3]), Batch(x[3:], y[3:])]))
    ours = blockdiag_dense(op, ctx) * n

    z1 = model[0](x)
    h = torch.tanh(z1)
    z2 = model[2](h)
    blocks = []

    for inp, z in [(x, z1), (h.detach(), z2)]:
        if fisher == "empirical":
            (d,) = torch.autograd.grad(z2, z, ((y - z2) / sigma**2).detach(), retain_graph=True)
            g = d.T @ d
        else:
            # J_n^T Λ J_n at the layer's output: rows of the output Jacobian, whitened.
            g = torch.zeros(z.shape[1], z.shape[1], dtype=torch.float64)

            for k in range(2):
                e = torch.zeros_like(z2)
                e[:, k] = 1 / sigma[k]
                (r,) = torch.autograd.grad(z2, z, e, retain_graph=True)
                g = g + r.T @ r

        blocks.append(torch.kron(g, inp.T @ inp / n))

    torch.testing.assert_close(ours, torch.block_diag(*blocks), rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("kind", ["cat", "gauss"])
def test_kfac_empirical_passes_check_curvature(kind):
    model, _, params, x, y = make(kind)
    lik = lk.Categorical() if kind == "cat" else lk.Gaussian(1.0)

    lk.testing.check_curvature(KFAC(fisher="empirical"), model, lik, params, batches(x, y))


# --- Bernoulli -----------------------------------------------------------------------------


def _bernoulli(event_dims: int = 0, soft: bool = False):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(3, 6), nn.Tanh(), nn.Linear(6, 4)).double().eval()
    lik = lk.Bernoulli(event_dims=event_dims)
    x = torch.randn(N_BATCHES * BATCH, 3, dtype=torch.float64)
    y = torch.rand(x.shape[0], 4, dtype=torch.float64)
    y = y if soft else (y > 0.5).double()
    params = {k: v.detach() for k, v in model.named_parameters()}
    caps = probe(ModelFn.from_module(model), lik, Batch(x[:BATCH], y[:BATCH]))
    ctx = FitContext(ModelFn.from_module(model), lik, Layout.by_module(params), caps)

    return model, ctx, params, x, y


def test_bernoulli_event_dims_kfac():
    _, ctx0, params, x, y = _bernoulli(event_dims=0)
    _, ctx1, _, _, _ = _bernoulli(event_dims=1)

    for fisher in ("exact", "mc", "empirical"):
        method = KFAC(fisher=fisher)
        s0 = fold(method, params, ctx0, batches(x, y))
        s1 = fold(method, params, ctx1, batches(x, y))

        for b in s0.a:
            torch.testing.assert_close(s1.a[b], s0.a[b], rtol=0, atol=0)
            torch.testing.assert_close(s1.g[b], s0.g[b], rtol=0, atol=0)


def test_default_picks_kfac_for_bernoulli_layers():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(3, 8), nn.Tanh(), nn.Linear(8, 600))
    lik = lk.Bernoulli()
    x, y = torch.randn(4, 3), torch.randint(0, 2, (4, 600)).float()
    caps = probe(ModelFn.from_module(model), lik, Batch(x, y))
    params = {k: v.detach() for k, v in model.named_parameters()}
    got = lk.curvature.default(params, caps, likelihood=lik)

    assert KFAC.supports(lik) and KFAC.supports(lk.Bernoulli(event_dims=1))
    assert got.by_block(["0", "2"]) == {"0": lk.DenseGGN(), "2": KFAC()}


def test_kfac_refusal_names_diag():
    @core.pytree
    class Poisson:
        def log_prob(self, f: Tensor, y: Tensor, /) -> Tensor:
            return torch.distributions.Poisson(f.exp()).log_prob(y)

    _, ctx, params, _, _ = make("cat")
    bad = FitContext(ctx.model, Poisson(), ctx.layout, ctx.caps)
    want = (
        "KFAC supports Categorical, Gaussian and Bernoulli likelihoods, got Poisson; "
        "use DiagGGN or DenseGGN"
    )

    assert not KFAC.supports(Poisson())

    with pytest.raises(lk.CapabilityError) as e:
        KFAC().init(params, bad)

    assert str(e.value) == want


def test_bernoulli_kfac_mc_approaches_exact():
    """Many sampled targets per example: the MC gradient factor averages to the exact one
    within 5% in Frobenius norm."""

    model, ctx, params, x, y = _bernoulli()
    repeats = 100
    bs = batches(x, y) * repeats
    method = KFAC(fisher="mc")
    stat = method.init(params, ctx)

    for i, b in enumerate(bs):
        stat = method.update(stat, params, b, _gen(i), ctx)

    exact = KFAC().finalize(fold(KFAC(), params, ctx, batches(x, y)))
    mc = method.finalize(stat)
    want = blockdiag_dense(exact, ctx)
    got = blockdiag_dense(mc, ctx)

    assert float((got - want).norm() / want.norm()) < 0.05


def test_bernoulli_kfac_empirical_refuses_targets_outside_zero_one():
    _, ctx, params, x, y = _bernoulli()
    y = y.clone()
    y[0, 0] = 2.0
    method = KFAC(fisher="empirical")

    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        method.update(
            method.init(params, ctx),
            params,
            Batch(x[:BATCH], y[:BATCH]),
            torch.Generator().manual_seed(0),
            ctx,
        )


@pytest.mark.parametrize("fisher", ["exact", "mc", "empirical"])
def test_fixed_sigma_enters_the_kfac_factors(fisher):
    """A fixed sigma is applied at fit time: on a one-output last layer KFAC is exact, so
    its predictive matches the dense GGN's with the same sigma (one example for the
    empirical Fisher, where KFAC is exact only then; many draws for the MC Fisher)."""

    torch.manual_seed(0)
    n = 1 if fisher == "empirical" else 40
    x = torch.rand(n, 1, dtype=torch.float64) * 8
    y = torch.sin(x) + 0.3 * torch.randn(n, 1, dtype=torch.float64)
    model = nn.Sequential(nn.Linear(1, 8), nn.Tanh(), nn.Linear(8, 1)).double().eval()
    x_test = torch.linspace(-2, 10, 25, dtype=torch.float64).reshape(-1, 1)
    mc = {"mc_samples": 2000} if fisher == "mc" else {}
    common = dict(likelihood=lk.Gaussian(sigma=0.3), hyper_tuner=None, generator=_gen(0))

    kfac = lk.laplace(model, [(x, y)], hessian_approx=KFAC(fisher=fisher, **mc), **common)
    dense_fisher = "exact" if fisher == "mc" else fisher
    dense = lk.laplace(model, [(x, y)], hessian_approx=lk.DenseGGN(fisher=dense_fisher), **common)

    tol = 3e-2 if fisher == "mc" else 1e-8
    torch.testing.assert_close(
        lk.predict(kfac, x_test).stddev, lk.predict(dense, x_test).stddev, rtol=tol, atol=0
    )


def _factor_from_fixture() -> Tensor:
    """A float32 factor `G` [100, 100] from a GPT-2 LoRA fit with an MLP head, n=4.

    It has 57 zero rows (dead ReLUs) and rank 43. On torch 2.15 with MKL, float32
    `torch.linalg.eigh` returns NaN on it; float64 doesn't.
    """

    data = json.loads(EIGH_NAN_FACTOR.read_text())
    k = len(data["rows"])
    upper = torch.triu_indices(k, k)
    block = torch.zeros(k, k)
    block[upper[0], upper[1]] = torch.tensor(data["upper"])
    block = block + block.triu(1).T
    rows = torch.tensor(data["rows"])
    full = torch.zeros(data["size"], data["size"])
    full[rows[:, None], rows] = block

    return full


def test_finalize_eigendecomposes_a_factor_that_float32_eigh_fails_on():
    g = _factor_from_fixture()
    stat = KronStat({"0": torch.eye(3)}, {"0": g}, torch.ones(()), (("0", False, (100, 3)),))

    block = KFAC().finalize(stat).blocks["0"]
    lg = block.factors[1]

    expected = torch.linalg.eigvalsh(g.double()).clamp(min=0)

    assert lg.dtype == block.evecs_g.dtype == torch.float32
    assert torch.isfinite(lg).all() and torch.isfinite(block.evecs_g).all()
    torch.testing.assert_close(lg.double(), expected, atol=1e-5, rtol=0)
    torch.testing.assert_close((block.evecs_g * lg) @ block.evecs_g.T, g, atol=1e-5, rtol=0)


@pytest.mark.parametrize("failure", ["nan", "error"])
def test_finalize_redoes_a_failed_float32_eigh_in_float64(monkeypatch, failure):
    """Where LAPACK's float32 `eigh` doesn't fail, a stand-in for it does."""

    _, ctx, params, x, y = make("gauss", dtype=torch.float32)
    stat = fold(KFAC(), params, ctx, batches(x, y))
    expected = blockdiag_dense(KFAC().finalize(stat), ctx)
    eigh = torch.linalg.eigh

    def failing(m: Tensor) -> tuple[Tensor, Tensor]:
        if m.dtype == torch.float64:
            return eigh(m)

        if failure == "error":
            raise torch.linalg.LinAlgError("linalg.eigh: The algorithm failed to converge")

        evals, evecs = eigh(m)

        return torch.full_like(evals, torch.nan), torch.full_like(evecs, torch.nan)

    monkeypatch.setattr(torch.linalg, "eigh", failing)

    op = KFAC().finalize(stat)

    assert next(iter(op.blocks.values())).evecs_g.dtype == torch.float32
    torch.testing.assert_close(blockdiag_dense(op, ctx), expected, atol=1e-5, rtol=1e-4)


# --- masks, weights, and the model as a function ---------------------------------------------


def _pixels() -> tuple[nn.Module, Tensor, Tensor, Tensor]:
    """A per-pixel classifier (1x1 convolutions), images, labels and the kept pixels.

    Example 3 has no kept pixel.
    """

    torch.manual_seed(0)
    net = nn.Sequential(nn.Conv2d(2, 4, 1), nn.Tanh(), nn.Conv2d(4, 3, 1)).double().eval()
    x = torch.randn(4, 2, 3, 3, dtype=torch.float64)
    y = torch.randint(0, 3, (4, 3, 3))
    keep = torch.rand(4, 3, 3) > 0.3
    keep[3] = False

    return net, x, y, keep


def _fold_stat(net, lik, bs, fisher: str) -> KronStat:
    fn = ModelFn.from_module(net)
    params = {k: v.detach() for k, v in net.named_parameters()}
    caps = probe(fn, lik, bs[0])
    ctx = FitContext(fn, lik, Layout.by_module(params), caps)

    return fold(KFAC(fisher=fisher), params, ctx, bs)


def _void_removed(net, x, y, keep, fisher: str) -> KronStat:
    """KFAC on the kept pixels only: one batch per example, its kept pixels in a row."""

    bs = []

    for n in range(x.shape[0]):
        if keep[n].any():
            xs = x[n][:, keep[n]].reshape(1, x.shape[1], 1, -1)
            bs.append(Batch(xs, y[n][keep[n]].reshape(1, 1, -1)))

    return _fold_stat(net, lk.Categorical(class_dim=1), bs, fisher)


@pytest.mark.parametrize("fisher", ["exact", "mc", "empirical"])
def test_masked_equals_unmasked_positions(fisher):
    """Void pixels leave A, G, the per-example position count and the kept examples' count
    as if they weren't there; the all-void example still counts in the weight. MC draws
    differ in order, so only A and the counts compare for it."""

    net, x, y, keep = _pixels()
    void = torch.where(keep, y, -1)
    lik = lk.Categorical(class_dim=1, ignore_index=-1)
    got = _fold_stat(net, lik, [Batch(x[:2], void[:2]), Batch(x[2:], void[2:])], fisher)
    want = _void_removed(net, x, y, keep, fisher)

    assert float(got.kept) == float(want.weight) == 3.0
    assert float(got.weight) == 4.0

    for b in want.a:
        torch.testing.assert_close(got.a[b], want.a[b], rtol=1e-10, atol=1e-12)

        if fisher != "mc":
            torch.testing.assert_close(got.g[b], want.g[b], rtol=1e-10, atol=1e-12)

    # Without the mask, the void pixels count: the numbers differ.
    plain = _fold_stat(net, lk.Categorical(class_dim=1), [Batch(x, y)], fisher)

    assert not torch.allclose(plain.a["0"], want.a["0"])


@pytest.mark.parametrize("fisher", ["exact", "empirical"])
def test_void_targets_do_not_reach_factor_check(fisher):
    """A void label outside the class range (255) gives what any other void label gives."""

    net, x, y, keep = _pixels()
    bs = [Batch(x, torch.where(keep, y, 255))]
    got = _fold_stat(net, lk.Categorical(class_dim=1, ignore_index=255), bs, fisher)
    want = _fold_stat(
        net,
        lk.Categorical(class_dim=1, ignore_index=-1),
        [Batch(x, torch.where(keep, y, -1))],
        fisher,
    )

    for b in want.a:
        torch.testing.assert_close(got.a[b], want.a[b], rtol=0, atol=0)
        torch.testing.assert_close(got.g[b], want.g[b], rtol=0, atol=0)


@pytest.mark.parametrize("fisher", ["exact", "empirical"])
def test_weights_equal_repetition(fisher):
    model, ctx, params, x, y = make("cat")
    method = KFAC(fisher=fisher)
    weighted = Batch(x[:3], y[:3], torch.tensor([2.0, 0.0, 1.0], dtype=torch.float64))
    repeated = Batch(x[[0, 0, 2]], y[[0, 0, 2]])
    got = fold(method, params, ctx, [weighted])
    want = fold(method, params, ctx, [repeated])

    assert float(got.weight) == float(want.weight) == 3.0

    for b in want.a:
        torch.testing.assert_close(got.a[b], want.a[b], rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(got.g[b], want.g[b], rtol=1e-12, atol=1e-12)

    post = lk.laplace(
        model, [weighted], likelihood=lk.Categorical(), hessian_approx=method, hyper_tuner=None
    )

    assert "KFAC" in repr(post)


def _strided() -> tuple[nn.Module, Tensor, Tensor]:
    """A 3x3 convolution on 4x4 images, then a stride-2 1x1 head: logits [N, 3, 2, 2]."""

    torch.manual_seed(0)
    net = (
        nn.Sequential(nn.Conv2d(2, 4, 3, padding=1), nn.Tanh(), nn.Conv2d(4, 3, 1, stride=2))
        .double()
        .eval()
    )
    x = torch.randn(4, 2, 4, 4, dtype=torch.float64)
    y = torch.randint(0, 3, (4, 2, 2))
    y[0, 0, 0] = -1

    return net, x, y


def test_mask_positions_mismatch_raises():
    """A mask over the output's 4 positions can't say which of the first layer's 16 to drop."""

    net, x, y = _strided()
    fn = ModelFn.from_module(net)
    params = {k: v.detach() for k, v in net.named_parameters()}
    lik = lk.Categorical(class_dim=1, ignore_index=-1)
    caps = probe(fn, lik, Batch(x, y))

    assert caps.hooked_positions == {"0": 16, "2": 4} and caps.output_positions == 4
    assert not KFAC.supports(lik, caps, params)
    assert KFAC.supports(lik, caps, ["2.weight", "2.bias"])
    assert KFAC.supports(lk.Categorical(class_dim=1), caps, params)

    with pytest.raises(lk.CapabilityError, match=r"'0'.*16 positions.*4"):
        KFAC().init(params, FitContext(fn, lik, Layout.by_module(params), caps))

    # A 1.4 file's capabilities don't record positions: the batch raises instead.
    unknown = lk.replace(caps, hooked_positions={}, output_positions=None)
    ctx = FitContext(fn, lik, Layout.by_module(params), unknown)

    assert KFAC.supports(lik, unknown, params)

    with pytest.raises(lk.StructureError, match=r"^KFAC: .*0") as info:
        fold(KFAC(), params, ctx, [Batch(x, y)])

    assert type(info.value) is lk.StructureError


def test_modelfn_transform_included():
    """A forward that doubles the module's outputs: the last layer's G is 4 times that of
    a module whose last layer is doubled instead, every other factor the same."""

    model, ctx, params, x, y = make("cat")
    base = ModelFn.from_module(model)
    twice = ModelFn(lambda p, inputs: 2 * base(p, inputs), model)
    got = fold(
        KFAC(), params, FitContext(twice, ctx.likelihood, ctx.layout, ctx.caps), batches(x, y)
    )

    doubled = copy.deepcopy(model)

    with torch.no_grad():
        doubled[4].weight.mul_(2)
        doubled[4].bias.mul_(2)

    params2 = {k: v.detach() for k, v in doubled.named_parameters()}
    fn2 = ModelFn.from_module(doubled)
    ctx2 = FitContext(fn2, ctx.likelihood, ctx.layout, ctx.caps)
    want = fold(KFAC(), params2, ctx2, batches(x, y))

    for b in want.a:
        scale = 4.0 if b == "4" else 1.0

        torch.testing.assert_close(got.a[b], want.a[b], rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(got.g[b], scale * want.g[b], rtol=1e-10, atol=1e-12)


def test_by_hand_fit_is_differentiable():
    """A weighted sum of the factor sums: its gradient in the params matches central
    differences along a random direction."""

    _, ctx, params, x, y = make("cat")
    bs = batches(x, y)[:1]
    g = torch.Generator().manual_seed(0)
    stat0 = fold(KFAC(), params, ctx, bs)
    ra = {b: torch.randn(v.shape, generator=g, dtype=v.dtype) for b, v in stat0.a.items()}
    rg = {b: torch.randn(v.shape, generator=g, dtype=v.dtype) for b, v in stat0.g.items()}

    def loss(p) -> Tensor:
        s = fold(KFAC(), p, ctx, bs)

        return sum((s.a[b] * ra[b]).sum() + (s.g[b] * rg[b]).sum() for b in s.a)

    live = {k: v.clone().requires_grad_(True) for k, v in params.items()}
    grads = torch.autograd.grad(loss(live), list(live.values()))
    v = {k: torch.randn(t.shape, generator=g, dtype=t.dtype) for k, t in params.items()}
    eps = 1e-6

    with torch.no_grad():
        up = loss({k: t + eps * v[k] for k, t in params.items()})
        down = loss({k: t - eps * v[k] for k, t in params.items()})

    directional = sum((gr * v[k]).sum() for gr, k in zip(grads, live, strict=True))

    assert all(gr.abs().sum() > 0 for gr in grads[2:])
    torch.testing.assert_close(directional, (up - down) / (2 * eps), rtol=1e-6, atol=1e-8)


def test_front_door_stat_has_no_graph():
    model, _, _, x, y = make("cat")
    post = lk.laplace(
        model, batches(x, y), likelihood=lk.Categorical(), subset=lk.subsets.all,
        hessian_approx=KFAC(), hyper_tuner=None,
    )  # fmt: skip
    leaves = [t for t in core.tree_leaves(post) if isinstance(t, Tensor)]

    assert leaves and not any(t.requires_grad for t in leaves)
    assert all(p.grad is None for p in model.parameters())


class _Reuse(nn.Module):
    """A Linear whose weight is used again outside its own call."""

    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(3, 3)

    def forward(self, x: Tensor) -> Tensor:
        return self.lin(x) + x @ self.lin.weight.T


def test_functional_reuse_is_capability_error():
    torch.manual_seed(0)
    model = _Reuse().double().eval()
    x, y = torch.randn(4, 3, dtype=torch.float64), torch.randint(0, 3, (4,))
    fn = ModelFn.from_module(model)
    params = {k: v.detach() for k, v in model.named_parameters()}
    caps = probe(fn, lk.Categorical(), Batch(x, y))
    ctx = FitContext(fn, lk.Categorical(), Layout.by_module(params), caps)

    with pytest.raises(lk.CapabilityError, match=r"^KFAC: .*lin"):
        fold(KFAC(), params, ctx, [Batch(x, y)])


def test_stale_params_now_allowed():
    """Params other than the module's own: KFAC at the passed params."""

    model, ctx, params, x, y = make("cat")
    g = torch.Generator().manual_seed(1)
    moved = {
        k: v + 0.1 * torch.randn(v.shape, generator=g, dtype=v.dtype) for k, v in params.items()
    }
    got = fold(KFAC(), moved, ctx, batches(x, y))

    other = copy.deepcopy(model)
    other.load_state_dict(moved)
    fn = ModelFn.from_module(other)
    want = fold(KFAC(), moved, FitContext(fn, ctx.likelihood, ctx.layout, ctx.caps), batches(x, y))
    before = fold(KFAC(), params, ctx, batches(x, y))

    for b in want.a:
        torch.testing.assert_close(got.a[b], want.a[b], rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(got.g[b], want.g[b], rtol=1e-12, atol=1e-12)

    assert not torch.allclose(got.g["4"], before.g["4"])


def test_training_mode_warning_reaches_the_user():
    model, ctx, params, x, y = make("cat")
    model.train()

    with pytest.warns(UserWarning, match="training mode"):
        fold(KFAC(), params, ctx, batches(x, y)[:1])


def test_curvlinops_module_reexports_kfac():
    from laplacekit import curvlinops

    assert curvlinops.KFAC is lk.KFAC and curvlinops.KronStat is KronStat
    assert curvlinops.Fisher is lk.curvature.Fisher


def _with_class(spec, old: str, new: str):
    """`spec` with every class key `old` written as `new`."""

    if isinstance(spec, dict):
        out = {k: _with_class(v, old, new) for k, v in spec.items()}

        if out.get("class") == old:
            out["class"] = new

        return out

    if isinstance(spec, (list, tuple)):
        return type(spec)(_with_class(v, old, new) for v in spec)

    return spec


def _as_1_4(obj, name: str) -> io.BytesIO:
    """`obj` saved as laplacekit 1.4 did: its class under `laplacekit.curvlinops`."""

    buf = io.BytesIO()
    lk.save(obj, buf)
    buf.seek(0)
    blob = torch.load(buf, weights_only=True)
    blob["spec"] = _with_class(
        blob["spec"], f"laplacekit.kfac:{name}", f"laplacekit.curvlinops:{name}"
    )

    out = io.BytesIO()
    torch.save(blob, out)
    out.seek(0)

    return out


@pytest.fixture
def without_curvlinops_module(monkeypatch):
    """Hides `laplacekit.curvlinops`, as 2.0 will: importing it raises `ImportError`."""

    import laplacekit

    monkeypatch.setitem(sys.modules, "laplacekit.curvlinops", None)
    monkeypatch.delattr(laplacekit, "curvlinops", raising=False)

    with pytest.raises(ImportError):
        importlib.import_module("laplacekit.curvlinops")


def test_1_4_kfac_class_key_loads(without_curvlinops_module):
    model = nn.Linear(2, 1)
    est = lk.KFAC(fisher="mc", mc_samples=3)

    got = lk.load(_as_1_4(est, "KFAC"), model)

    assert type(got) is lk.KFAC and got == est


def test_1_4_kronstat_class_key_loads(without_curvlinops_module):
    model = nn.Linear(2, 1)
    stat = KronStat(
        a={"0": torch.eye(3, dtype=torch.float64)},
        g={"0": 2 * torch.eye(1, dtype=torch.float64)},
        weight=torch.tensor(4.0, dtype=torch.float64),
        shapes=(("0", True, (1, 2)),),
    )

    got = lk.load(_as_1_4(stat, "KronStat"), model)

    assert type(got) is KronStat and got.shapes == stat.shapes
    torch.testing.assert_close(got.a["0"], stat.a["0"])
    torch.testing.assert_close(got.g["0"], stat.g["0"])
    torch.testing.assert_close(got.weight, stat.weight)


def _without_kept(spec):
    """`spec` with the `kept` field of every `KronStat` removed, as files saved before it."""

    if isinstance(spec, dict):
        out = {k: _without_kept(v) for k, v in spec.items()}

        if str(out.get("class", "")).endswith(":KronStat"):
            out["fields"] = {k: v for k, v in out["fields"].items() if k != "kept"}

        return out

    if isinstance(spec, (list, tuple)):
        return type(spec)(_without_kept(v) for v in spec)

    return spec


def test_kronstat_without_kept_loads_and_finalizes_as_before():
    """A statistic saved before `kept` existed has no masks: its kept weight is its weight."""

    model, ctx, params, x, y = make("cat")
    stat = fold(KFAC(), params, ctx, batches(x, y))

    buf = io.BytesIO()
    lk.save(stat, buf)
    buf.seek(0)
    blob = torch.load(buf, weights_only=True)
    blob["spec"] = _without_kept(blob["spec"])
    old = io.BytesIO()
    torch.save(blob, old)
    old.seek(0)

    loaded = lk.load(old, model)

    assert type(loaded) is KronStat and loaded.kept is None
    torch.testing.assert_close(stat.kept, stat.weight)

    want, got = KFAC().finalize(stat), KFAC().finalize(loaded)
    both = KFAC().finalize(loaded + stat)

    for b in want.blocks:
        torch.testing.assert_close(got.blocks[b].evals, want.blocks[b].evals, rtol=0, atol=0)
        torch.testing.assert_close(both.blocks[b].evals, want.blocks[b].evals)

        for f, w in zip(got.blocks[b].factors, want.blocks[b].factors, strict=True):
            torch.testing.assert_close(f, w, rtol=0, atol=0)


def _dense_of(op, n: int) -> Tensor:
    eye = torch.eye(n, dtype=torch.float64)

    return torch.stack([op.mv(e) for e in eye], dim=1)


def test_masked_kfac_counts_every_example():
    """One Linear, two examples, the second fully masked. KFAC of the one kept example is
    exact, so KFAC equals the dense GGN averaged over both examples, and the fit's n_data
    is 2, as DenseGGN's."""

    torch.manual_seed(0)
    lin = nn.Sequential(nn.Linear(4, 3)).double().eval()
    lik = lk.Categorical(ignore_index=-100)
    x, y = torch.randn(2, 4, dtype=torch.float64), torch.tensor([1, -100])
    fn = ModelFn.from_module(lin)
    params = {k: v.detach() for k, v in lin.named_parameters()}
    ctx = FitContext(fn, lik, Layout.by_module(params), probe(fn, lik, Batch(x, y)))
    stat = fold(KFAC(), params, ctx, [Batch(x, y)])

    assert float(stat.weight) == 2.0 and float(stat.kept) == 1.0

    dense = lk.DenseGGN()
    want = dense.finalize(fold(dense, params, ctx, [Batch(x, y)])).blocks["0"].mat
    got = _dense_of(KFAC().finalize(stat).blocks["0"], 15)

    torch.testing.assert_close(got, want, rtol=1e-10, atol=1e-12)

    common = dict(subset=lk.subsets.all, hyper_tuner=None)
    posts = [lk.laplace(lin, [(x, y)], lik, hessian_approx=m, **common) for m in (KFAC(), dense)]

    assert float(posts[0].n_data) == float(posts[1].n_data) == 2.0


class _TokenTagger(nn.Module):
    """Tokens `[N, T, 3]` through a per-token Linear `enc` and a per-token head."""

    def __init__(self) -> None:
        super().__init__()
        self.enc = nn.Linear(3, 5)
        self.head = nn.Linear(5, 4)

    def forward(self, x: Tensor) -> Tensor:
        return self.head(torch.tanh(self.enc(x)))


@pytest.mark.parametrize("kfac_first", [True, False], ids=["kfac-first", "diag-first"])
def test_mixed_fit_with_a_fully_masked_example_matches_each_method_alone(kfac_first):
    """DiagGGN on one block and masked KFAC on the other, with one sequence fully masked:
    each block gets what its method gives alone, both normalised by all three examples."""

    torch.manual_seed(0)
    model = _TokenTagger().double().eval()
    lik = lk.Categorical(ignore_index=-100)
    x = torch.randn(3, 5, 3, dtype=torch.float64)
    y = torch.randint(0, 4, (3, 5))
    y[2] = -100
    y[0, 3:] = -100
    rules = {("head",): KFAC(), ("enc",): lk.DiagGGN()}

    if not kfac_first:
        rules = dict(reversed(rules.items()))

    common = dict(subset=lk.subsets.all, hyper_tuner=None)
    mixed = lk.laplace(model, [(x, y)], lik, hessian_approx=core.per_block(rules), **common)
    alone = {
        "enc": lk.laplace(model, [(x, y)], lik, hessian_approx=lk.DiagGGN(), **common),
        "head": lk.laplace(model, [(x, y)], lik, hessian_approx=KFAC(), **common),
    }

    assert float(mixed.n_data) == 3.0
    assert all(float(p.n_data) == 3.0 for p in alone.values())

    for b, n in (("enc", 20), ("head", 24)):
        got = mixed.n_data * _dense_of(mixed.curvature.blocks[b], n)
        want = alone[b].n_data * _dense_of(alone[b].curvature.blocks[b], n)

        torch.testing.assert_close(got, want, rtol=1e-10, atol=1e-12)


class _PairScorer(nn.Module):
    """Scores both sides of a pair, `[N, 2, D]`, with one MLP: logits `[N, 2]`.

    With `stacked`, the sides go through it as one `[2N, D]` batch (as
    `lk.reward.pairwise` runs them); otherwise as positions, `[N, 2, D]`.
    """

    def __init__(self, stacked: bool) -> None:
        super().__init__()
        self.stacked = stacked
        self.net = nn.Sequential(nn.Linear(3, 4), nn.Tanh(), nn.Linear(4, 1))

    def forward(self, x: Tensor) -> Tensor:
        if not self.stacked:
            return self.net(x).squeeze(-1)

        n = x.shape[0]
        r = self.net(torch.cat([x[:, 0], x[:, 1]])).squeeze(-1)

        return torch.stack([r[:n], r[n:]], -1)


def _pairs(stacked: bool) -> tuple[nn.Module, FitContext, dict[str, Tensor], Tensor, Tensor]:
    torch.manual_seed(0)
    model = _PairScorer(stacked).double().eval()
    x = torch.randn(6, 2, 3, dtype=torch.float64)
    y = torch.randint(0, 2, (6,))
    fn = ModelFn.from_module(model)
    params = {k: v.detach() for k, v in model.named_parameters()}
    caps = probe(fn, lk.Categorical(), Batch(x, y))

    return model, FitContext(fn, lk.Categorical(), Layout.by_module(params), caps), params, x, y


@pytest.mark.parametrize("fisher", ["exact", "mc", "empirical"])
def test_rows_per_example_count_as_examples_in_a(fisher):
    """A layer that sees both sides of each pair as rows of one batch: each row adds its
    inputs to A as an example would (as Curvlinops 3.0.1 counts them), and G is that of the
    same layer seeing the sides as two positions per example."""

    _, ctx, params, x, y = _pairs(stacked=True)
    _, ref_ctx, ref_params, _, _ = _pairs(stacked=False)
    bs = [Batch(x[:4], y[:4]), Batch(x[4:], y[4:])]
    got = fold(KFAC(fisher=fisher), params, ctx, bs)
    want = fold(KFAC(fisher=fisher), ref_params, ref_ctx, bs)

    rows = torch.cat([x[:, 0], x[:, 1]])
    rows = torch.cat([rows, torch.ones(12, 1, dtype=rows.dtype)], dim=1)

    assert float(got.weight) == float(want.weight) == 6.0
    torch.testing.assert_close(got.a["net.0"], rows.T @ rows, rtol=1e-12, atol=1e-12)

    for b in want.a:
        torch.testing.assert_close(got.a[b], 2 * want.a[b], rtol=1e-12, atol=1e-12)

        if fisher != "mc":  # the draws follow the outputs' order, which differs
            torch.testing.assert_close(got.g[b], want.g[b], rtol=1e-10, atol=1e-12)


def test_rows_per_example_refuse_weights():
    _, ctx, params, x, y = _pairs(stacked=True)
    weighted = Batch(x, y, torch.ones(6, dtype=torch.float64))

    with pytest.raises(lk.CapabilityError, match=r"'net.0' sees 2 rows per example"):
        fold(KFAC(), params, ctx, [weighted])


def test_default_skips_kfac_for_weighted_rows_per_example():
    """A layer that sees several rows per example can't weigh them, so a weighted fit's
    default gives it what KFAC's refusal leaves, from the probe alone."""

    from laplacekit.curvature import DiagGGN, default

    _, ctx, params, _, _ = _pairs(stacked=True)
    caps = lk.replace(ctx.caps, vmap=False)  # no DenseGGN, so KFAC is next
    blocks = ["net.0", "net.2"]

    plain = default(params, caps, likelihood=lk.Categorical()).by_block(blocks)
    weighted = default(params, caps, likelihood=lk.Categorical(), weighted=True).by_block(blocks)

    assert plain == {"net.0": KFAC(), "net.2": KFAC()}
    assert weighted == {"net.0": DiagGGN(fisher="mc"), "net.2": DiagGGN(fisher="mc")}

    # One row per example: weights keep KFAC.
    _, ctx, params, _, _ = _pairs(stacked=False)
    caps = lk.replace(ctx.caps, vmap=False)
    weighted = default(params, caps, likelihood=lk.Categorical(), weighted=True).by_block(blocks)

    assert weighted == {"net.0": KFAC(), "net.2": KFAC()}


def test_weighted_front_door_fit_with_rows_per_example_avoids_kfac():
    """The front door decides before data: a weighted fit of a model that runs both sides
    of a pair through one layer never reaches KFAC's refusal at the first batch."""

    model, _, _, x, y = _pairs(stacked=True)
    model.net = (
        nn.Sequential(nn.Linear(3, 70), nn.Tanh(), nn.Linear(70, 70), nn.Tanh(), nn.Linear(70, 1))
        .double()
        .eval()
    )
    w = torch.linspace(0.5, 1.5, 6, dtype=torch.float64)
    kwargs = dict(likelihood=lk.Categorical(), subset=lk.subsets.all, hyper_tuner=None)

    plain = lk.laplace(model, [Batch(x, y)], **kwargs)
    post = lk.laplace(model, [Batch(x, y, w)], **kwargs)

    assert "('net.2',): KFAC()" in repr(plain)
    assert "KFAC" not in repr(post)
    assert float(post.n_data) == float(w.sum())


def test_reduce_rows_per_example_refused():
    """The reduce form can't group rows into examples, so a layer that sees both sides of
    a pair as rows of one batch is refused, by name."""

    _, ctx, params, x, y = _pairs(stacked=True)

    with pytest.raises(lk.CapabilityError, match=r"KFAC: .*net\.0"):
        fold(KFAC(form="reduce"), params, ctx, [Batch(x, y)])


def test_rows_per_example_are_the_probes():
    """The probe fixes the rows per example; a batch on which a layer sees another number
    is refused by name, never regrouped."""

    _, ctx, params, x, y = _pairs(stacked=True)
    caps = lk.replace(ctx.caps, hooked_rows={"net.0": 3, "net.2": 3})
    three = dataclasses.replace(ctx, caps=caps)

    with pytest.raises(lk.CapabilityError, match=r"net\.0.*12 rows.*6.*= 3"):
        fold(KFAC(), params, three, [Batch(x, y)])


def test_rows_per_example_refuse_reduce_and_masks_at_init():
    """`form="reduce"` and a likelihood that can mask need one row per example; init
    refuses a layer with two, before any data."""

    _, ctx, params, _, _ = _pairs(stacked=True)

    with pytest.raises(lk.CapabilityError, match=r"'net.0' sees 2 rows per example"):
        KFAC(form="reduce").init(params, ctx)

    masked = dataclasses.replace(ctx, likelihood=lk.Categorical(ignore_index=-100))

    with pytest.raises(lk.CapabilityError, match=r"'net.0' sees 2 rows per example"):
        KFAC().init(params, masked)

    assert not KFAC.supports(lk.Categorical(ignore_index=-100), ctx.caps, params)
    assert KFAC.supports(lk.Categorical(), ctx.caps, params)


def test_rows_per_example_refuse_support_positions():
    """`input_positions="support"` keeps the positions each example's gradient reaches, so
    it needs to know which rows belong to which example; init refuses a layer with two,
    before any data, and so does the fit."""

    _, ctx, params, x, y = _pairs(stacked=True)

    with pytest.raises(lk.CapabilityError, match=r"'net.0' sees 2 rows per example.*support"):
        KFAC(input_positions="support").init(params, ctx)

    stat = KFAC().init(params, ctx)

    with pytest.raises(lk.CapabilityError, match=r"'net.0' sees 2 rows per example"):
        KFAC(input_positions="support").update(stat, params, Batch(x, y), _gen(0), ctx)

    # One row per example: "support" fits.
    _, ctx, params, x, y = _pairs(stacked=False)
    fold(KFAC(input_positions="support"), params, ctx, [Batch(x, y)])


class _Shared(nn.Module):
    """One encoder on both halves of the input, summed: `enc` runs twice per forward."""

    def __init__(self) -> None:
        super().__init__()
        self.enc = nn.Linear(4, 5)
        self.head = nn.Linear(5, 3)

    def forward(self, x: Tensor) -> Tensor:
        return self.head(torch.tanh(self.enc(x[:, :4])) + torch.tanh(self.enc(x[:, 4:])))


class _SeqFirst(nn.Module):
    """Tokens `[N, T, 4]` through a Linear on `[T, N, 4]`, then a head on the token mean."""

    def __init__(self) -> None:
        super().__init__()
        self.enc = nn.Linear(4, 5)
        self.head = nn.Linear(5, 3)

    def forward(self, x: Tensor) -> Tensor:
        return self.head(torch.tanh(self.enc(x.transpose(0, 1))).mean(0))


class _Siamese(nn.Module):
    """Both sides of `[N, 2, D]` through one `enc` call stacked on a new dim 0, `[2, N, D]`;
    logits `[N, 2]`. `enc`'s dim 0 is 2 for any number of examples."""

    def __init__(self, d: int = 4) -> None:
        super().__init__()
        self.enc = nn.Linear(d, d)
        self.head = nn.Linear(d, 1)

    def forward(self, x: Tensor) -> Tensor:
        r = self.head(torch.tanh(self.enc(torch.stack([x[:, 0], x[:, 1]])))).squeeze(-1)

        return torch.stack([r[0], r[1]], -1)


def _ctx_of(model: nn.Module, x: Tensor, y: Tensor) -> tuple[FitContext, dict[str, Tensor]]:
    fn = ModelFn.from_module(model)
    params = {k: v.detach() for k, v in model.named_parameters()}
    caps = probe(fn, lk.Categorical(), Batch(x, y))

    return FitContext(fn, lk.Categorical(), Layout.by_module(params), caps), params


@pytest.mark.parametrize(
    "model, x, match",
    [
        (_Shared, (12, 8), r"'enc' runs 2 times"),
        # T = 8 is a multiple of N = 4: the layer must not be taken as 2 rows per example.
        (_SeqFirst, (4, 8, 4), r"'enc' doesn't see"),
        (_SeqFirst, (5, 8, 4), r"'enc' doesn't see"),
        # T = 2: on the probe's two examples, one row each.
        (_SeqFirst, (4, 2, 4), r"'enc' doesn't see"),
        (_SeqFirst, (4, 3, 4), r"'enc' doesn't see"),
        (_Siamese, (4, 2, 4), r"'enc' doesn't see"),
    ],
    ids=["shared", "seq-first-multiple", "seq-first", "seq-first-2", "seq-first-3", "siamese"],
)
def test_layers_hessiankit_refuses_are_refused_at_init(model, x, match):
    torch.manual_seed(0)
    m = model().double().eval()
    xs = torch.randn(*x, dtype=torch.float64)
    ys = torch.randint(0, 2, (x[0],))  # labels every model here can take
    ctx, params = _ctx_of(m, xs, ys)

    head = {"head.weight": params["head.weight"]}

    assert not KFAC.supports(lk.Categorical(), ctx.caps, params)
    # The siamese head sees `[2, N, D]` too.
    assert KFAC.supports(lk.Categorical(), ctx.caps, head) is (model is not _Siamese)

    with pytest.raises(lk.CapabilityError, match=match):
        KFAC().init(params, ctx)

    with pytest.raises(lk.CapabilityError, match=match):
        lk.laplace(m, [(xs, ys)], lk.Categorical(), subset=lk.subsets.all, hessian_approx=KFAC())


class _Encoder(nn.Module):
    """A `TransformerEncoderLayer` on `[T, N, D]` (`batch_first=False`), a head on the mean."""

    def __init__(self) -> None:
        super().__init__()
        self.enc = nn.TransformerEncoderLayer(64, 2, 128, dropout=0.0)
        self.head = nn.Linear(64, 50)

    def forward(self, x: Tensor) -> Tensor:
        return self.head(self.enc(x.transpose(0, 1)).mean(0))


@pytest.mark.parametrize("n", [4, 5])
def test_default_fits_a_sequence_first_encoder_without_kfac_on_it(n):
    """The default fits where 1.4 did: no KFAC on a layer hessiankit refuses."""

    torch.manual_seed(0)
    m = _Encoder().eval()
    x, y = torch.randn(n, 8, 64), torch.randint(0, 50, (n,))
    post = lk.laplace(m, [(x, y)], lk.Categorical(), subset=lk.subsets.all, hyper_tuner=None)
    kinds = {b: type(o) for b, o in post.curvature.blocks.items()}

    assert kinds["enc.linear1"] is kinds["enc.linear2"] is core.Diag

    linears = lk.subsets.named("enc.linear1.*", "enc.linear2.*")

    with pytest.raises(lk.CapabilityError, match=r"'enc.linear1' doesn't see"):
        lk.laplace(m, [(x, y)], lk.Categorical(), subset=linears, hessian_approx=KFAC())


def test_a_failed_rows_check_is_named_in_the_refusal():
    """The probe's forward on one example fails before `enc`: KFAC says so."""

    class Fails(_SeqFirst):
        def forward(self, x: Tensor) -> Tensor:
            if x.shape[0] == 1 and not torch.is_grad_enabled():
                raise RuntimeError("needs two examples")

            return super().forward(x)

    torch.manual_seed(0)
    m = Fails().double().eval()
    xs, ys = torch.randn(4, 2, 4, dtype=torch.float64), torch.randint(0, 3, (4,))
    ctx, params = _ctx_of(m, xs, ys)

    assert ctx.caps.failures["hooked_rows"] == "RuntimeError: needs two examples"

    with pytest.raises(lk.CapabilityError, match=r"'enc' has no rows .*needs two examples"):
        KFAC().init(params, ctx)


class _BigSeqFirst(nn.Module):
    """A 70 x 70 Linear (above `DENSE_MAX_PARAMS`) on `[T, N, 70]`, a head on the mean."""

    def __init__(self) -> None:
        super().__init__()
        self.enc = nn.Linear(70, 70)
        self.head = nn.Linear(70, 3)

    def forward(self, x: Tensor) -> Tensor:
        return self.head(torch.tanh(self.enc(x.transpose(0, 1))).mean(0))


@pytest.mark.parametrize(
    "model, t, sizes",
    [(lambda: _Siamese(70), 2, (4, 6)), (_BigSeqFirst, 2, (3, 3)), (_BigSeqFirst, 3, (2, 4))],
    ids=["siamese", "seq-first-2", "seq-first-3"],
)
def test_default_fits_a_layer_with_dim_0_fixed_without_kfac_on_it(model, t, sizes):
    """`enc` sees a dim 0 of 2 (or 3) for any number of examples. On the probe's two
    examples a dim 0 of 2 looks like one row per example; the default must not pick KFAC
    for it, which would fail at the first batch of another size. Its block is the exact
    GGN diagonal, checked against one built from the Jacobian."""

    torch.manual_seed(0)
    m = model().double().eval()
    x = torch.randn(sum(sizes), t, 70, dtype=torch.float64)
    c = 2 if isinstance(m, _Siamese) else 3
    y = torch.randint(0, c, (sum(sizes),))
    data = [(x[: sizes[0]], y[: sizes[0]]), (x[sizes[0] :], y[sizes[0] :])]
    post = lk.laplace(m, data, lk.Categorical(), subset=lk.subsets.all, hyper_tuner=None)

    assert isinstance(post.curvature.blocks["enc"], core.Diag)

    params = {k: v.detach() for k, v in m.named_parameters()}
    names = ("enc.weight", "enc.bias")

    def f(*enc: Tensor) -> Tensor:
        return torch.func.functional_call(m, {**params, **dict(zip(names, enc, strict=True))}, (x,))

    jac = torch.func.jacrev(f, argnums=(0, 1))(*(params[n] for n in names))
    j = torch.cat([g.flatten(2) for g in jac], dim=2)  # [N, C, P]
    p = torch.softmax(f(*(params[n] for n in names)), -1)
    h = torch.diag_embed(p) - p[:, :, None] * p[:, None, :]
    want = torch.einsum("ncp,ncd,ndp->p", j, h, j) / x.shape[0]

    torch.testing.assert_close(post.curvature.blocks["enc"].diag, want, rtol=1e-9, atol=1e-12)

    enc = lk.subsets.named("enc.*")

    with pytest.raises(lk.CapabilityError, match=r"'enc' doesn't see"):
        lk.laplace(m, data, lk.Categorical(), subset=enc, hessian_approx=KFAC())


def test_default_fits_a_shared_layer_without_kfac_on_it():
    torch.manual_seed(0)
    m = _BigShared().eval()
    x, y = torch.randn(8, 100), torch.randint(0, 50, (8,))
    post = lk.laplace(m, [(x, y)], lk.Categorical(), subset=lk.subsets.all, hyper_tuner=None)

    assert isinstance(post.curvature.blocks["head"], core.KronEigenbasis)
    assert not isinstance(post.curvature.blocks["enc"], core.KronEigenbasis)


class _BigShared(nn.Module):
    """One 100 x 100 Linear applied twice (above `DENSE_MAX_PARAMS`), then a head."""

    def __init__(self) -> None:
        super().__init__()
        self.enc = nn.Linear(100, 100)
        self.head = nn.Linear(100, 50)

    def forward(self, x: Tensor) -> Tensor:
        return self.head(torch.tanh(self.enc(torch.tanh(self.enc(x)))))


def test_unrecorded_rows_ask_for_the_probe():
    """Capabilities without the row counts (a 1.4 file, or a fit without a probe): a layer
    that sees both sides of a pair as rows is refused by name, and the error says to probe.
    One row per example needs no count."""

    _, ctx, params, x, y = _pairs(stacked=True)
    old = dataclasses.replace(ctx, caps=lk.replace(ctx.caps, hooked_calls={}, hooked_rows={}))

    with pytest.raises(lk.CapabilityError, match=r"(?s)net\.0.*probe"):
        fold(KFAC(), params, old, [Batch(x, y)])

    _, ctx, params, x, y = _pairs(stacked=False)
    old = dataclasses.replace(ctx, caps=lk.replace(ctx.caps, hooked_calls={}, hooked_rows={}))
    got = fold(KFAC(), params, old, [Batch(x, y)])
    want = fold(KFAC(), params, ctx, [Batch(x, y)])

    for b in want.a:
        torch.testing.assert_close(got.a[b], want.a[b], rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["circular", "reflect", "replicate"])
def test_conv_a_uses_the_layers_own_padding(mode):
    """A Conv2d with `padding_mode` other than zeros: A holds the patches of the input
    padded as the layer pads it. Curvlinops 3.0.1 (laplacekit 1.4) padded with zeros."""

    torch.manual_seed(0)
    conv = nn.Conv2d(3, 2, 3, stride=2, padding=1, padding_mode=mode, bias=False)
    net = nn.Sequential(conv, nn.Flatten(), nn.Linear(2 * 3 * 3, 3)).double().eval()
    x, y = torch.randn(5, 3, 6, 6, dtype=torch.float64), torch.randint(0, 3, (5,))
    ctx, params = _ctx_of(net, x, y)
    got = fold(KFAC(), params, ctx, [Batch(x, y)]).a["0"]

    def a_of(patches: Tensor) -> Tensor:
        return torch.einsum("nit,njt->ij", patches, patches) / patches.shape[-1]

    padded = F.unfold(F.pad(x, (1, 1, 1, 1), mode=mode), 3, stride=2)
    zeros = F.unfold(x, 3, stride=2, padding=1)

    torch.testing.assert_close(got, a_of(padded), rtol=1e-12, atol=1e-12)
    assert not torch.allclose(got, a_of(zeros))


def _conv1d_net(conv: nn.Module) -> nn.Module:
    return nn.Sequential(conv, nn.Tanh(), nn.Flatten(), nn.Linear(3 * 4, 3)).double().eval()


def test_conv1d_kfac_empirical_matches_explicit_kron():
    """A Conv1d's A averages its input patches over the output's length, and G sums the
    score's gradients at its output over it (KFAC-expand)."""

    torch.manual_seed(0)
    n = 5
    conv = nn.Conv1d(2, 3, 3, stride=2, padding=1)
    model = _conv1d_net(conv)
    x, y = torch.randn(n, 2, 7, dtype=torch.float64), torch.randint(0, 3, (n,))
    ctx, params = _ctx_of(model, x, y)
    method = KFAC(fisher="empirical")
    op = method.finalize(fold(method, params, ctx, [Batch(x[:3], y[:3]), Batch(x[3:], y[3:])]))

    z = conv(x)
    (d,) = torch.autograd.grad(lk.Categorical().log_prob(model[1:](z), y).sum(), z)
    patches = F.unfold(F.pad(x, (1, 1)).unsqueeze(2), (1, 3), stride=(1, 2))
    t = patches.shape[-1]
    xt = torch.cat([patches, torch.ones(n, 1, t, dtype=x.dtype)], dim=1)
    a = torch.einsum("nit,njt->ij", xt, xt) / (n * t)
    g = torch.einsum("not,npt->op", d, d) / n

    full = torch.kron(g, a)  # order (out, in * k + 1)
    o, i = g.shape[0], a.shape[0] - 1
    aug = torch.arange(o * (i + 1)).reshape(o, i + 1)
    order = torch.cat([aug[:, :i].reshape(-1), aug[:, i]])  # weight row-major, then bias

    assert t == 4 and ctx.caps.hooked_positions["0"] == t
    torch.testing.assert_close(
        _dense_of(op.blocks["0"], o * (i + 1)), full[order][:, order], rtol=1e-10, atol=1e-12
    )


@pytest.mark.parametrize("fisher", ["exact", "empirical"])
def test_conv1d_kfac_equals_a_conv2d_of_height_one(fisher):
    """A Conv1d on `[N, C, L]` gets the factors of the same Conv2d with a `1 x k` kernel on
    `[N, C, 1, L]`."""

    torch.manual_seed(0)
    one = nn.Conv1d(2, 3, 3, stride=2, padding=1)
    two = nn.Conv2d(2, 3, (1, 3), stride=(1, 2), padding=(0, 1))
    m1 = _conv1d_net(one)
    m2 = _conv1d_net(two)

    with torch.no_grad():
        two.weight.copy_(one.weight.unsqueeze(2))
        two.bias.copy_(one.bias)
        m2[3].load_state_dict(m1[3].state_dict())

    x, y = torch.randn(6, 2, 7, dtype=torch.float64), torch.randint(0, 3, (6,))
    method = KFAC(fisher=fisher)
    ctx1, p1 = _ctx_of(m1, x, y)
    ctx2, p2 = _ctx_of(m2, x.unsqueeze(2), y)
    s1 = fold(method, p1, ctx1, [Batch(x[:3], y[:3]), Batch(x[3:], y[3:])])
    s2 = fold(method, p2, ctx2, [Batch(x[:3, :, None], y[:3]), Batch(x[3:, :, None], y[3:])])

    for b in ("0", "3"):
        torch.testing.assert_close(s1.a[b], s2.a[b], rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(s1.g[b], s2.g[b], rtol=1e-12, atol=1e-12)


def test_kfac_refuses_norm_layers_and_default_skips_them():
    """Norm layers are hooked (for DiagGGN), but have no Kronecker factors."""

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(3, 4), nn.LayerNorm(4), nn.Tanh(), nn.Linear(4, 3))
    model = model.double().eval()
    x, y = torch.randn(6, 3, dtype=torch.float64), torch.randint(0, 3, (6,))
    ctx, params = _ctx_of(model, x, y)
    lik = lk.Categorical()

    assert "1" in ctx.caps.hooked
    assert KFAC.supports(lik, ctx.caps, ["0.weight", "0.bias"])
    assert not KFAC.supports(lik, ctx.caps, ["1.weight", "1.bias"])

    with pytest.raises(lk.CapabilityError, match=r"KFAC has no Kronecker factors for .*'1'"):
        KFAC().init(params, ctx)

    # Without vjp, the dense GGN is out, and KFAC is the default where it fits.
    caps = lk.replace(ctx.caps, vjp=False)
    got = lk.curvature.default(params, caps, likelihood=lik).by_block(["0", "1", "3"])

    assert got["0"] == got["3"] == KFAC()
    assert not isinstance(got["1"], KFAC)


# --- form and input_positions -----------------------------------------------------------


class _Tokens(nn.Module):
    """Tokens `[N, T, 3]` through a per-token Linear `enc`, then a Linear `head`.

    `"mean"`: the head on the mean over tokens, logits `[N, 3]`. `"last"`: the head on
    every token, the last token's logits read, `[N, 3]`. `"diff"`: the head on the first
    token minus the second, so `enc`'s output gradients cancel over the two.
    """

    def __init__(self, pool: str) -> None:
        super().__init__()
        self.pool = pool
        self.enc = nn.Linear(3, 5)
        self.head = nn.Linear(5, 3)

    def forward(self, x: Tensor, shift: Tensor | None = None) -> Tensor:
        z = self.enc(x)

        if shift is not None:
            z = z + shift

        h = torch.tanh(z)

        if self.pool == "mean":
            return self.head(h.mean(1))

        if self.pool == "last":
            return self.head(h)[:, -1]

        return self.head(z[:, 0] - z[:, 1])


def _tokens(pool: str, n: int = 6, t: int = 4):
    torch.manual_seed(0)
    model = _Tokens(pool).double().eval()
    x = torch.randn(n, t, 3, dtype=torch.float64)
    y = torch.randint(0, 3, (n,))
    fn = ModelFn.from_module(model)
    params = {k: v.detach() for k, v in model.named_parameters()}
    caps = probe(fn, lk.Categorical(), Batch(x[:2], y[:2]))
    ctx = FitContext(fn, lk.Categorical(), Layout.by_module(params), caps)

    return model, ctx, params, x, y


def _with_one(x: Tensor) -> Tensor:
    return torch.cat([x, torch.ones(*x.shape[:-1], 1, dtype=x.dtype)], dim=-1)


def test_reduce_matches_dense_reference():
    """Mean-pooled tokens: reduce sums `enc`'s output gradients over the tokens and takes
    the mean input. Then, with `K_n` the Jacobian of example n's logits in a shift added
    to `enc`'s output at every token, `G = sum_n K_n^T H_n K_n`, and `A = sum_n xbar xbar^T`.
    """

    model, ctx, params, x, y = _tokens("mean")
    bs = [Batch(x[:3], y[:3]), Batch(x[3:], y[3:])]
    stat = fold(KFAC(form="reduce"), params, ctx, bs)

    xbar = _with_one(x).mean(1)
    a = xbar.T @ xbar

    g = torch.zeros(5, 5, dtype=torch.float64)
    shift = torch.zeros(5, dtype=torch.float64)

    for n in range(x.shape[0]):
        xn = x[n : n + 1]
        k = torch.func.jacrev(lambda s, xn=xn: model(xn, s)[0])(shift)
        p = torch.softmax(model(xn)[0], -1).detach()
        g = g + k.T @ (torch.diag(p) - torch.outer(p, p)) @ k

    assert float(stat.weight) == 6.0
    torch.testing.assert_close(stat.a["enc"], a, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(stat.g["enc"], g, rtol=1e-10, atol=1e-12)

    # The head sees one position per example, where both forms agree.
    expand = fold(KFAC(), params, ctx, bs)
    torch.testing.assert_close(stat.a["head"], expand.a["head"], rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(stat.g["head"], expand.g["head"], rtol=1e-10, atol=1e-12)

    assert not torch.allclose(stat.g["enc"], expand.g["enc"])


def test_support_positions_last_token_head():
    """A head run on every token, of which only the last is read: with
    `input_positions="support"`, its `A` (and `enc`'s) is that of the last token alone."""

    model, ctx, params, x, y = _tokens("last")
    bs = [Batch(x[:3], y[:3]), Batch(x[3:], y[3:])]
    got = fold(KFAC(input_positions="support"), params, ctx, bs)
    every = fold(KFAC(), params, ctx, bs)

    last = _with_one(x[:, -1])
    h = _with_one(torch.tanh(model.enc(x[:, -1])).detach())
    h_all = _with_one(torch.tanh(model.enc(x)).detach())

    torch.testing.assert_close(got.a["enc"], last.T @ last, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(got.a["head"], h.T @ h, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(
        every.a["head"], torch.einsum("nti,ntj->ij", h_all, h_all) / 4, rtol=1e-10, atol=1e-12
    )

    for b in got.g:
        torch.testing.assert_close(got.g[b], every.g[b], rtol=1e-10, atol=1e-12)


def test_reduce_cancel_warning_passes_through():
    """`enc`'s output gradients at the two tokens are opposite, so reduce's G is zero."""

    _, ctx, params, x, y = _tokens("diff", t=2)

    with pytest.warns(UserWarning, match="enc.*cancel") as caught:
        stat = fold(KFAC(form="reduce"), params, ctx, [Batch(x, y)])

    assert [type(w.message).__name__ for w in caught] == ["HessiankitWarning"]  # once
    assert float(stat.g["enc"].abs().max()) < 1e-12


def test_no_cancel_warning_with_expand_or_coherent_gradients(recwarn):
    _, ctx, params, x, y = _tokens("diff", t=2)
    fold(KFAC(), params, ctx, [Batch(x, y)])

    _, ctx, params, x, y = _tokens("mean")
    fold(KFAC(form="reduce"), params, ctx, [Batch(x, y)])

    assert not [w for w in recwarn if "cancel" in str(w.message)]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"form": "auto"}, "form"),
        ({"form": True}, "form"),
        ({"input_positions": "some"}, "input_positions"),
    ],
)
def test_invalid_form_or_positions_raise_at_construction(kwargs, match):
    with pytest.raises(ValueError, match=match):
        KFAC(**kwargs)


def test_1_4_kfac_without_the_new_fields_loads_with_defaults():
    model = nn.Linear(2, 1)
    buf = io.BytesIO()
    lk.save(KFAC(form="reduce", input_positions="support"), buf)
    buf.seek(0)
    blob = torch.load(buf, weights_only=True)
    blob["spec"]["fields"] = {"fisher": "exact", "mc_samples": None}
    old = io.BytesIO()
    torch.save(blob, old)
    old.seek(0)

    assert lk.load(old, model) == KFAC()
