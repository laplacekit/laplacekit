"""EKFAC: KFAC's eigenbasis, then the GGN's diagonal in it.

The references are dense GGNs from `torch.func`, in the folded coordinates of
`KronEigenbasis` (the matrix `[W | b]`, row-major).
"""

import dataclasses
from typing import Any

import pytest
import torch
from torch import Tensor, nn
from torch.func import functional_call, jacrev

import laplacekit as lk
import laplacekit.core as core
from laplacekit.core import Batch, FitContext, Layout, ModelFn, probe
from laplacekit.kfac import EKFAC, KFAC

N = 12
BATCH = 4
T = 3


class _Pairs(nn.Module):
    """Both sides of a pair `[N, 2, D]` through one MLP as a `[2N, D]` batch: two rows per
    example in each layer."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3, 4), nn.Tanh(), nn.Linear(4, 1))

    def forward(self, x: Tensor) -> Tensor:
        n = x.shape[0]
        r = self.net(torch.cat([x[:, 0], x[:, 1]])).squeeze(-1)

        return torch.stack([r[:n], r[n:]], -1)


def _model(kind: str) -> tuple[nn.Module, Tensor]:
    torch.manual_seed(0)

    if kind == "mlp":
        model = nn.Sequential(
            nn.Linear(3, 5), nn.Tanh(), nn.Linear(5, 4), nn.Tanh(), nn.Linear(4, 3)
        )
        x = torch.randn(N, 3)
    elif kind == "cnn":
        # A grouped convolution, a plain one, then a Linear head.
        model = nn.Sequential(
            nn.Conv2d(2, 4, 3, padding=1, groups=2),
            nn.Tanh(),
            nn.Conv2d(4, 3, 3),
            nn.Tanh(),
            nn.Flatten(),
            nn.Linear(12, 3),
        )
        x = torch.randn(N, 2, 4, 4)
    elif kind == "tokens":
        # Outputs `[N, T, 3]`: a prediction per token.
        model = nn.Sequential(nn.Linear(3, 4), nn.Tanh(), nn.Linear(4, 3))
        x = torch.randn(N, T, 3)
    elif kind == "seg":
        # Logits `[N, 3, H, W]`: a prediction per pixel, classes on dim 1.
        model = nn.Sequential(nn.Conv2d(2, 3, 3, padding=1), nn.Tanh(), nn.Conv2d(3, 3, 1))
        x = torch.randn(N, 2, 3, 3)
    else:
        model = _Pairs()
        x = torch.randn(N, 2, 3)

    return model.double().eval(), x.double()


def _setup(kind: str, lik: lk.core.Likelihood | None = None, weights_only: bool = False):
    model, x = _model(kind)
    lik = lk.Categorical() if lik is None else lik
    n_out = 2 if kind == "pairs" else 3
    g = torch.Generator().manual_seed(1)

    positions = {"tokens": (T,), "seg": (3, 3)}.get(kind, ())

    if isinstance(lik, lk.Gaussian):
        y = torch.randn(N, *positions, n_out, generator=g, dtype=torch.float64)
    else:
        y = torch.randint(0, n_out, (N, *positions), generator=g)

    fn = ModelFn.from_module(model)
    params = {k: v.detach() for k, v in model.named_parameters()}

    if weights_only:
        params = {k: v for k, v in params.items() if k.endswith("weight")}

    caps = probe(fn, lik, Batch(x[:BATCH], y[:BATCH]))
    ctx = FitContext(fn, lik, Layout.by_module(params), caps)

    return model, ctx, params, x, y


def _batches(x: Tensor, y: Tensor) -> list[Batch]:
    return [Batch(x[i : i + BATCH], y[i : i + BATCH]) for i in range(0, N, BATCH)]


def _fit(method, params, ctx, bs):
    """Every pass of `method` by hand, batch `i` of pass `p` drawing from seed `100 p + i`."""

    step = method.plan(params, ctx) if isinstance(method, core.Staged) else None
    step = core.chain(method, then=core.Done) if step is None else step
    p = 0

    while True:
        curv = step.curvature
        stat = curv.init(params, ctx)

        for i, b in enumerate(bs):
            stat = curv.update(stat, params, b, torch.Generator().manual_seed(100 * p + i), ctx)

        out = step.then(curv.finalize(stat))

        if isinstance(out, core.Done):
            return out.result

        step, p = out, p + 1


def _class_last(lik, f: Tensor) -> Tensor:
    """Outputs as `[N, P, C]`: positions, then classes (or a Gaussian's outputs)."""

    if isinstance(lik, lk.Categorical):
        f = f.movedim(lik.class_dim, -1)

    return f.reshape(f.shape[0], -1, f.shape[-1])


def _output_hessian(lik, f: Tensor) -> Tensor:
    """`[N, P C, P C]` for outputs `[N, P, C]`: softmax's `diag(p) - p p^T` per position,
    or `I / sigma^2`. Positions don't interact."""

    n, positions, c = f.shape

    if isinstance(lik, lk.Gaussian):
        eye = torch.eye(positions * c, dtype=f.dtype)

        return (eye / lik.sigma**2).expand(n, -1, -1)

    p = f.softmax(-1)
    per = torch.diag_embed(p) - p[..., :, None] * p[..., None, :]  # [N, P, C, C]

    return torch.stack([torch.block_diag(*per[i]) for i in range(n)])


def _dense_ggn(model, lik, params, x, block: str, has_bias: bool, keep=None) -> Tensor:
    """The per-example average GGN of `block` over `x`, in the coordinates of `[W | b]`.

    `keep` leaves examples out of the sum but not out of the count.
    """

    w = params[f"{block}.weight"]
    out = w.shape[0]
    fixed = dict(model.named_parameters())

    def f(m: Tensor) -> Tensor:
        p = {k: v.detach() for k, v in fixed.items()}
        p[f"{block}.weight"] = (m[:, :-1] if has_bias else m).reshape(w.shape)

        if has_bias:
            p[f"{block}.bias"] = m[:, -1]

        return _class_last(lik, functional_call(model, p, (x,)))

    m = w.reshape(out, -1)

    if has_bias:
        m = torch.cat([m, fixed[f"{block}.bias"].detach()[:, None]], 1)

    jac = jacrev(f)(m).flatten(3).flatten(1, 2)  # [N, P C, out * K]
    h = _output_hessian(lik, f(m).detach())

    if keep is not None:
        jac = jac * keep[:, None, None]

    return torch.einsum("ncd,nce,nef->df", jac, h, jac) / x.shape[0]


def _basis(op: core.KronEigenbasis) -> Tensor:
    return torch.kron(op.evecs_g, op.evecs_a)


@pytest.mark.parametrize(
    "kind, lik",
    [
        ("mlp", lk.Categorical()),
        ("mlp", lk.Gaussian(sigma=0.3)),
        ("cnn", lk.Categorical()),
        ("pairs", lk.Categorical()),
        ("tokens", lk.Categorical()),
        ("tokens", lk.Gaussian(sigma=0.5)),
        ("seg", lk.Categorical(class_dim=1)),
    ],
    ids=["mlp-cat", "mlp-gauss", "cnn", "rows-per-example", "tokens-cat", "tokens-gauss", "seg"],
)
def test_evals_are_the_dense_ggn_diagonal_in_kfac_basis(kind, lik):
    model, ctx, params, x, y = _setup(kind, lik)
    post = _fit(EKFAC(), params, ctx, _batches(x, y))
    kfac = _fit(KFAC(), params, ctx, _batches(x, y))
    better = []

    for b, op in post.blocks.items():
        ggn = _dense_ggn(model, lik, params, x, b, op.has_bias)
        q = _basis(op)
        want = torch.diagonal(q.T @ ggn @ q).reshape(op.evals.shape)

        assert op.factors == ()
        torch.testing.assert_close(op.evals, want, rtol=1e-9, atol=1e-12)

        # The same basis as KFAC's.
        torch.testing.assert_close(op.evecs_a, kfac.blocks[b].evecs_a, rtol=0, atol=0)
        torch.testing.assert_close(op.evecs_g, kfac.blocks[b].evecs_g, rtol=0, atol=0)

        # Of the matrices diagonal in that basis, EKFAC's is the closest to the GGN.
        err = torch.linalg.matrix_norm(q @ torch.diag(op.evals.flatten()) @ q.T - ggn)
        kq = kfac.blocks[b]
        kerr = torch.linalg.matrix_norm(q @ torch.diag(kq.evals.flatten()) @ q.T - ggn)

        # KFAC is exact on a Gaussian's last layer: both errors are round-off there.
        assert err <= kerr + 1e-10 * torch.linalg.matrix_norm(ggn)
        better.append(bool(err < 0.99 * kerr))

    assert any(better)


def test_weight_only_subset():
    """A subset without the biases: the layer keeps its bias, the block doesn't."""

    model, ctx, params, x, y = _setup("mlp", weights_only=True)
    post = _fit(EKFAC(), params, ctx, _batches(x, y))

    for b, op in post.blocks.items():
        assert not op.has_bias

        ggn = _dense_ggn(model, ctx.likelihood, params, x, b, False)
        q = _basis(op)
        want = torch.diagonal(q.T @ ggn @ q).reshape(op.evals.shape)

        torch.testing.assert_close(op.evals, want, rtol=1e-9, atol=1e-12)


def test_masked_examples_count_with_zero_curvature():
    lik = lk.Categorical(ignore_index=-100)
    model, ctx, params, x, y = _setup("mlp", lik)
    y = y.clone()
    y[[1, 6, 7]] = -100
    post = _fit(EKFAC(), params, ctx, _batches(x, y))
    keep = (y != -100).double()

    for b, op in post.blocks.items():
        ggn = _dense_ggn(model, lik, params, x, b, op.has_bias, keep)
        q = _basis(op)
        want = torch.diagonal(q.T @ ggn @ q).reshape(op.evals.shape)

        torch.testing.assert_close(op.evals, want, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize(
    "method",
    [EKFAC(), EKFAC(fisher="mc", mc_samples=2), EKFAC(fisher="empirical")],
    ids=repr,
)
def test_passes_check_curvature(method):
    """Monoid law on both passes, template, weight scaling and dense checks."""

    model, ctx, params, x, y = _setup("mlp")
    lk.testing.check_curvature(
        method,
        model,
        ctx.likelihood,
        params,
        _batches(x, y),
        generator=torch.Generator().manual_seed(0),
    )


def test_second_pass_monoid_law():
    _, ctx, params, x, y = _setup("cnn")
    bs = _batches(x, y)
    first = EKFAC(fisher="mc").plan(params, ctx)
    kfac = first.curvature
    stat = kfac.init(params, ctx)

    for i, b in enumerate(bs):
        stat = kfac.update(stat, params, b, torch.Generator().manual_seed(i), ctx)

    nxt = first.then(kfac.finalize(stat))
    assert isinstance(nxt, core.Pass)
    second = nxt.curvature

    def fold(part, offset):
        s = second.init(params, ctx)

        for i, b in enumerate(part):
            s = second.update(s, params, b, torch.Generator().manual_seed(offset + i), ctx)

        return s

    joint = fold(bs, 0)
    halves = fold(bs[:1], 0) + fold(bs[1:], 1)

    assert float(joint.total_weight) == float(halves.total_weight) == N

    for k in joint.sum:
        torch.testing.assert_close(halves.sum[k], joint.sum[k], rtol=1e-12, atol=1e-14)


def test_mc_is_reproducible():
    model, ctx, params, x, y = _setup("mlp")
    data = _batches(x, y)

    def fit(seed: int):
        return lk.laplace(
            model,
            data,
            likelihood=lk.Categorical(),
            subset=lk.subsets.all,
            hessian_approx=EKFAC(fisher="mc"),
            generator=torch.Generator().manual_seed(seed),
        ).curvature.blocks

    a, b, c = fit(0), fit(0), fit(1)

    for k in a:
        torch.testing.assert_close(a[k].evals, b[k].evals, rtol=0, atol=0)

    assert any(not torch.allclose(a[k].evals, c[k].evals) for k in a)


def test_options_refused_as_kfac_refuses_them():
    cases: list[tuple[dict[str, Any], str]] = [
        ({"fisher": "bad"}, "EKFAC takes fisher="),
        ({"mc_samples": 2}, "EKFAC: mc_samples only applies"),
        ({"fisher": "mc", "mc_samples": 0}, "EKFAC needs mc_samples >= 1"),
        ({"form": "bad"}, "EKFAC takes form="),
        ({"input_positions": "bad"}, "EKFAC takes input_positions="),
    ]

    for kwargs, match in cases:
        with pytest.raises(ValueError, match=match):
            EKFAC(**kwargs)


def test_first_pass_is_kfac_with_the_same_options():
    _, ctx, params, _, _ = _setup("mlp")
    method = EKFAC(fisher="mc", mc_samples=3, form="reduce", input_positions="support")

    assert method.plan(params, ctx).curvature == KFAC("mc", 3, "reduce", "support")
    assert method.requires == KFAC("mc", 3).requires
    assert EKFAC(fisher="empirical").requires == KFAC(fisher="empirical").requires


class _Tied(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Linear(3, 3)
        self.b = nn.Linear(3, 3)
        self.b.weight = self.a.weight

    def forward(self, x: Tensor) -> Tensor:
        return self.b(torch.tanh(self.a(x)))


class _Other:
    """A likelihood KFAC doesn't take."""


def _refused_contexts():
    _, ctx, params, _, _ = _setup("mlp")
    caps = ctx.caps
    unhooked = lk.replace(
        caps, hooked_types={k: v for k, v in caps.hooked_types.items() if k != "2"}
    )

    torch.manual_seed(0)
    tied = _Tied().double().eval()
    x = torch.randn(4, 3, dtype=torch.float64)
    tied_fn = ModelFn.from_module(tied)
    tied_params = dict(tied.named_parameters(remove_duplicate=False))
    tied_params = {k: v.detach() for k, v in tied_params.items()}
    tied_caps = probe(tied_fn, lk.Categorical(), Batch(x, torch.zeros(4, dtype=torch.long)))

    # A norm layer is hooked (for DiagGGN) but has no Kronecker factors.
    normed = nn.Sequential(nn.Linear(3, 4), nn.LayerNorm(4), nn.Tanh(), nn.Linear(4, 3))
    normed = normed.double().eval()
    normed_fn = ModelFn.from_module(normed)
    normed_params = {k: v.detach() for k, v in normed.named_parameters()}
    normed_caps = probe(normed_fn, lk.Categorical(), Batch(x, torch.zeros(4, dtype=torch.long)))

    return [
        (params, dataclasses.replace(ctx, likelihood=_Other())),
        (params, dataclasses.replace(ctx, caps=unhooked)),
        ({}, ctx),
        (
            tied_params,
            FitContext(tied_fn, lk.Categorical(), Layout.by_module(tied_params), tied_caps),
        ),
        (
            normed_params,
            FitContext(normed_fn, lk.Categorical(), Layout.by_module(normed_params), normed_caps),
        ),
    ]


@pytest.mark.parametrize("case", range(5), ids=["likelihood", "unhooked", "empty", "tied", "norm"])
def test_refusals_mirror_kfac(case):
    params, ctx = _refused_contexts()[case]

    with pytest.raises(lk.CapabilityError) as kfac_err:
        KFAC().init(params, ctx)

    with pytest.raises(lk.CapabilityError) as ekfac_err:
        first = EKFAC().plan(params, ctx).curvature
        first.init(params, ctx)

    assert str(ekfac_err.value) == str(kfac_err.value)

    names = list(params)
    lik = ctx.likelihood

    assert EKFAC.supports(lik, ctx.caps, names) == KFAC.supports(lik, ctx.caps, names)


def test_by_hand_fit_is_differentiable():
    """The corrected eigenvalues carry a graph in the params, with the basis held fixed."""

    _, ctx, params, x, y = _setup("mlp")
    live = {k: v.clone().requires_grad_(True) for k, v in params.items()}
    post = _fit(EKFAC(), live, ctx, _batches(x, y))
    total = sum(op.evals.sum() for op in post.blocks.values())
    grads = torch.autograd.grad(total, list(live.values()))

    assert all(torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)


def test_by_hand_fit_holds_the_basis_fixed():
    """The result's basis is the detached one the second pass used: products and solves
    differentiate through the corrected eigenvalues only."""

    _, ctx, params, x, y = _setup("mlp")
    live = {k: v.clone().requires_grad_(True) for k, v in params.items()}
    post = _fit(EKFAC(), live, ctx, _batches(x, y))
    g = torch.Generator().manual_seed(3)

    for op in post.blocks.values():
        assert not op.evecs_a.requires_grad and not op.evecs_g.requires_grad
        assert op.evals.requires_grad

        fixed = core.KronEigenbasis(
            op.evecs_a.detach(), op.evecs_g.detach(), op.evals, op.has_bias, op.weight_shape
        )
        v = torch.randn(op.evals.numel(), generator=g, dtype=torch.float64)

        for f in (
            lambda o, v=v: o.mv(v).sum(),
            lambda o, v=v: o.add_isotropic(torch.tensor(1.0, dtype=torch.float64)).solve(v).sum(),
        ):
            got = torch.autograd.grad(
                f(op), list(live.values()), retain_graph=True, allow_unused=True
            )
            want = torch.autograd.grad(
                f(fixed), list(live.values()), retain_graph=True, allow_unused=True
            )

            for a, b in zip(got, want, strict=True):
                if b is None:
                    assert a is None
                    continue

                assert torch.isfinite(a).all()
                torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-14)


def _scores(model, params, x, y, block: str, per_position: bool) -> Tensor:
    """Gradients of the log-likelihood at the targets on `block`'s `[W | b]`: one per
    example (summed over its positions), `[N, out, K]`, or one per position, `[N, T, out, K]`.
    """

    w = params[f"{block}.weight"]
    fixed = {k: v.detach() for k, v in model.named_parameters()}

    def loglik(m: Tensor) -> Tensor:
        p = dict(fixed)
        p[f"{block}.weight"] = m[:, :-1].reshape(w.shape)
        p[f"{block}.bias"] = m[:, -1]
        logp = functional_call(model, p, (x,)).log_softmax(-1)
        per = logp.gather(-1, y[..., None]).squeeze(-1)  # [N, T]

        return per if per_position else per.sum(-1)

    m = torch.cat([w.reshape(w.shape[0], -1), fixed[f"{block}.bias"][:, None]], 1)

    return jacrev(loglik)(m)


def test_empirical_is_the_whole_example_score_diagonal():
    """With `"empirical"` on outputs `[N, T, C]`, the eigenvalues are the weighted mean of
    the squared whole-example scores in KFAC's basis. That differs from the GGN's diagonal
    and from summing squared per-position scores, so the check tells them apart."""

    model, ctx, params, x, y = _setup("tokens")
    w = torch.rand(N, generator=torch.Generator().manual_seed(2), dtype=torch.float64) + 0.5
    bs = [Batch(x[i : i + BATCH], y[i : i + BATCH], w[i : i + BATCH]) for i in range(0, N, BATCH)]
    post = _fit(EKFAC(fisher="empirical"), params, ctx, bs)

    for b, op in post.blocks.items():
        qa, qg = op.evecs_a, op.evecs_g

        def rotated(g: Tensor, qa: Tensor = qa, qg: Tensor = qg) -> Tensor:
            return (qg.T @ g @ qa) ** 2

        whole = rotated(_scores(model, params, x, y, b, per_position=False))
        want = torch.einsum("n,nij->ij", w, whole) / w.sum()

        torch.testing.assert_close(op.evals, want, rtol=1e-9, atol=1e-12)

        per = rotated(_scores(model, params, x, y, b, per_position=True)).sum(1)
        positions = torch.einsum("n,nij->ij", w, per) / w.sum()
        q = _basis(op)
        ggn = torch.diagonal(q.T @ _dense_ggn(model, ctx.likelihood, params, x, b, True) @ q)
        scale = want.norm()

        assert (positions - want).norm() > 0.05 * scale
        assert (ggn.reshape(want.shape) - want).norm() > 0.05 * scale


def test_front_door():
    model, _, _, x, y = _setup("mlp")
    model = model.float()
    data = [(x[i : i + BATCH].float(), y[i : i + BATCH]) for i in range(0, N, BATCH)]
    post = lk.laplace(
        model, data, likelihood=lk.Categorical(), subset=lk.subsets.all, hessian_approx=lk.EKFAC()
    )

    assert "EKFAC" in repr(post)
    assert all(isinstance(op, core.KronEigenbasis) for op in post.curvature.blocks.values())
    assert all(op.factors == () for op in post.curvature.blocks.values())

    pred = lk.predict(post, x[:4].float())

    assert torch.isfinite(pred.entropy()).all()
    assert all(p.grad is None for p in model.parameters())


def test_exported():
    assert lk.EKFAC is EKFAC
    assert "EKFAC" in lk.__all__
    assert lk.curvature.EKFAC is EKFAC
