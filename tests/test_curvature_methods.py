import dataclasses
import glob

import pytest
import torch
from torch import Tensor, nn
from torch.func import jacrev, vmap

import laplacekit as lk
import laplacekit.core as core
import laplacekit.curvature as curvature
import laplacekit.testing as lk_testing
from laplacekit.core import Batch, Capabilities, FitContext, Layout, ModelFn, Requirements, pytree
from laplacekit.curvature import (
    DENSE_MAX_PARAMS,
    DenseGGN,
    DenseHessian,
    DiagGGN,
    default,
)
from laplacekit.likelihoods import Categorical, Gaussian
from laplacekit.priors import Isotropic

DTYPES = [(torch.float32, 1e-5), (torch.float64, 1e-10)]


def make(kind: str, dtype: torch.dtype):
    torch.manual_seed(0)
    out = 3 if kind == "cat" else 1
    model = nn.Sequential(nn.Linear(3, 8), nn.Tanh(), nn.Linear(8, out)).to(dtype)
    lik = (
        Categorical()
        if kind == "cat"
        else lk.replace(Gaussian(), sigma=torch.as_tensor(torch.tensor(0.3, dtype=dtype)))
    )
    x = torch.randn(32, 3, dtype=dtype)
    params = {k: v.detach() for k, v in model.named_parameters()}
    caps = Capabilities(vjp=True, vmap=True)
    ctx = FitContext(ModelFn.from_module(model), lik, Layout.by_module(params), caps)

    return ctx, params, x


def batches(x: Tensor, k: int = 4, weights: Tensor | None = None):
    n = x.shape[0] // k
    return [
        Batch(
            x[i * n : (i + 1) * n], None, None if weights is None else weights[i * n : (i + 1) * n]
        )
        for i in range(k)
    ]


def _gen(i):
    """The generator of batch `i` in these hand folds."""

    return torch.Generator().manual_seed(i)


def fold(method, params, ctx, bs):
    stat = method.init(params, ctx)

    for i, b in enumerate(bs):
        stat = method.update(stat, params, b, _gen(i), ctx)

    return stat


def exact_ggn(ctx, params, x):
    """Full (1/N) sum_i J_i^T H_i J_i over all blocks, flat in layout order."""

    names = [n for ns in ctx.layout.blocks.values() for n in ns]
    f = ctx.model(params, x)
    h = (
        core.output_hessian(ctx.likelihood, f, generator=torch.Generator().manual_seed(0))
        .dense()
        .reshape(x.shape[0], -1, f[0].numel())
    )

    def fi(p, xi):
        return ctx.model(p, xi.unsqueeze(0)).reshape(-1)

    jac = vmap(jacrev(fi), in_dims=(None, 0))(params, x)
    j = torch.cat([jac[n].reshape(x.shape[0], f[0].numel(), -1) for n in names], dim=2)

    return torch.einsum("nep,nef,nfq->pq", j, h, j) / x.shape[0], names


def block_slices(ctx, names):
    out, off = {}, 0

    for b in ctx.layout.blocks:
        size = ctx.layout.size(b)
        out[b] = slice(off, off + size)
        off += size

    return out


@pytest.mark.parametrize("kind", ["cat", "gauss"])
@pytest.mark.parametrize(("dtype", "tol"), DTYPES)
def test_diag_and_dense_match_exact(kind, dtype, tol):
    ctx, params, x = make(kind, dtype)
    full, names = exact_ggn(ctx, params, x)
    slices = block_slices(ctx, names)
    d = DiagGGN()
    op = d.finalize(fold(d, params, ctx, batches(x)))
    g = DenseGGN()
    dop = g.finalize(fold(g, params, ctx, batches(x)))

    assert isinstance(op, core.BlockDiag) and isinstance(dop, core.BlockDiag)

    for b, s in slices.items():
        torch.testing.assert_close(
            op.blocks[b].diagonal(), full.diagonal()[s], rtol=tol, atol=tol * 1e-2
        )
        torch.testing.assert_close(dop.blocks[b].mat, full[s, s], rtol=tol, atol=tol * 1e-2)


def test_dense_and_diag_with_a_class_axis_per_position():
    """Outputs [N, T, C], as a language model's logits: the GGN sums over positions."""

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(3, 4), nn.Tanh(), nn.Linear(4, 5)).double()
    x = torch.randn(6, 2, 3, dtype=torch.float64)  # [N, T, D]
    params = {k: v.detach() for k, v in model.named_parameters()}
    ctx = FitContext(
        ModelFn.from_module(model),
        Categorical(),
        Layout.by_module(params),
        Capabilities(vjp=True, vmap=True),
    )
    names = list(params)

    def fi(p, xi):
        return ctx.model(p, xi.unsqueeze(0))[0]  # [T, C]

    jac = vmap(jacrev(fi), in_dims=(None, 0))(params, x)
    j = torch.cat([jac[n].reshape(6, 2, 5, -1) for n in names], dim=3)  # [N, T, C, P]
    pr = torch.softmax(ctx.model(params, x), dim=-1)
    h = torch.diag_embed(pr) - pr.unsqueeze(-1) * pr.unsqueeze(-2)  # [N, T, C, C]
    full = torch.einsum("ntcp,ntcd,ntdq->pq", j, h, j) / 6

    dense = DenseGGN().finalize(fold(DenseGGN(), params, ctx, batches(x, k=2)))
    diag = DiagGGN().finalize(fold(DiagGGN(), params, ctx, batches(x, k=2)))

    for b, s in block_slices(ctx, names).items():
        torch.testing.assert_close(dense.blocks[b].mat, full[s, s])
        torch.testing.assert_close(diag.blocks[b].diagonal(), full.diagonal()[s])


def test_sampled_fisher_converges_and_reproducible():
    ctx, params, x = make("cat", torch.float64)
    full, names = exact_ggn(ctx, params, x)
    slices = block_slices(ctx, names)
    method = DiagGGN(fisher="mc")
    batch = Batch(x)
    stat = method.init(params, ctx)

    for i in range(2000):
        stat = method.update(stat, params, batch, torch.Generator().manual_seed(1000 + i), ctx)

    op = method.finalize(stat)

    for b, s in slices.items():
        got = op.blocks[b].diagonal()
        want = full.diagonal()[s]
        m = want > 1e-3

        assert ((got[m] - want[m]).abs() / want[m]).max() < 0.1

    a = method.update(
        method.init(params, ctx), params, batch, torch.Generator().manual_seed(5), ctx
    )
    c = method.update(
        method.init(params, ctx), params, batch, torch.Generator().manual_seed(5), ctx
    )

    for k in a.sum:
        torch.testing.assert_close(a.sum[k], c.sum[k])


def test_total_weight_is_the_sum_of_the_weights():
    ctx, params, x = make("gauss", torch.float64)
    w = torch.rand(32, dtype=torch.float64) + 0.5
    methods = [DiagGGN(), DenseGGN(), DiagGGN(fisher="mc"), DenseGGN(fisher="mc")]

    for method in methods:
        weighted = fold(method, params, ctx, batches(x, weights=w)).total_weight
        plain = fold(method, params, ctx, batches(x)).total_weight

        torch.testing.assert_close(weighted, w.sum(), msg=f"{method!r}")

        assert plain == 32, method


def test_weighted_diag_matches_repeated_examples():
    ctx, params, x = make("cat", torch.float64)
    w = torch.randint(1, 4, (32,)).to(torch.float64)
    method = DiagGGN()
    weighted = method.finalize(fold(method, params, ctx, [Batch(x, None, w)]))
    rep = method.finalize(fold(method, params, ctx, [Batch(x.repeat_interleave(w.long(), 0))]))

    for b in weighted.blocks:
        torch.testing.assert_close(weighted.blocks[b].diagonal(), rep.blocks[b].diagonal())


def test_weighted_fisher_matches_weighted_ggn_in_expectation():
    ctx, params, x = make("gauss", torch.float64)
    w = torch.rand(32, dtype=torch.float64) + 0.5
    method = DiagGGN(fisher="mc")
    stat = method.init(params, ctx)

    for i in range(3000):
        stat = method.update(
            stat, params, Batch(x, None, w), torch.Generator().manual_seed(2000 + i), ctx
        )

    ref = DiagGGN()
    want = ref.finalize(fold(ref, params, ctx, [Batch(x, None, w)]))
    got = method.finalize(stat)

    for b in got.blocks:
        a, c = got.blocks[b].diagonal(), want.blocks[b].diagonal()
        m = c > 1e-3

        assert ((a[m] - c[m]).abs() / c[m]).max() < 0.1


@pytest.mark.parametrize(
    "method",
    [
        DiagGGN(),
        DenseGGN(),
        DiagGGN(fisher="mc"),
        DenseGGN(fisher="mc"),
        DenseGGN(fisher="mc", joint=True),
    ],
)
def test_bad_weights(method):
    ctx, params, x = make("cat", torch.float64)
    w = torch.ones(32, dtype=torch.float64)
    w[3] = -1

    with pytest.raises(ValueError, match="non-negative"):
        method.update(
            method.init(params, ctx),
            params,
            Batch(x, None, w),
            torch.Generator().manual_seed(0),
            ctx,
        )

    with pytest.raises(ValueError, match="zero"):
        method.finalize(method.init(params, ctx))


@pytest.mark.parametrize(
    "approx",
    [DiagGGN(), DenseGGN(), DenseGGN(fisher="mc"), DenseGGN(fisher="mc", joint=True)],
)
def test_fit_is_differentiable_in_params(approx):
    """D8: grad of the finalized curvature's logdet matches central finite differences."""

    _, _, x = make("cat", torch.float64)

    _check_d8(approx, batches(x))


# --- per_block and the probe-driven default ----------------------------------------


def _blocks_alone(method, params, ctx, bs, blocks):
    """Run `method` on only `blocks` (their params alone), as a user would by hand."""

    names = {n for b in blocks for n in ctx.layout.blocks[b]}
    sub = {n: p for n, p in params.items() if n in names}
    sub_ctx = FitContext(ctx.model, ctx.likelihood, Layout.by_module(sub), ctx.caps)

    return method.finalize(fold(method, sub, sub_ctx, bs))


def test_per_block_equals_each_method_alone():
    ctx, params, x = make("cat", torch.float64)
    bs = batches(x)
    pb = core.per_block({"0": DenseGGN(), "*": DiagGGN()})

    assert isinstance(pb, core.PerBlockCurvature)
    op = pb.finalize(fold(pb, params, ctx, bs))
    dense = _blocks_alone(DenseGGN(), params, ctx, bs, ["0"])
    diag = _blocks_alone(DiagGGN(), params, ctx, bs, ["2"])

    assert list(op.blocks) == ["0", "2"]
    assert isinstance(op.blocks["0"], core.Dense) and isinstance(op.blocks["2"], core.Diag)
    torch.testing.assert_close(op.blocks["0"].mat, dense.blocks["0"].mat, rtol=0, atol=0)
    torch.testing.assert_close(op.blocks["2"].diag, diag.blocks["2"].diag, rtol=0, atol=0)


def test_per_block_members_see_the_other_blocks_params():
    """Params that differ from the module's: each member still evaluates the model at all
    passed params, so its block matches the exact GGN at those params."""

    ctx, params, x = make("cat", torch.float64)
    moved = {k: v + 0.3 for k, v in params.items()}
    full, names = exact_ggn(ctx, moved, x)
    slices = block_slices(ctx, names)
    pb = core.per_block({"0": DenseGGN(), "2": DiagGGN()})
    op = pb.finalize(fold(pb, moved, ctx, batches(x)))

    torch.testing.assert_close(op.blocks["0"].mat, full[slices["0"], slices["0"]])
    torch.testing.assert_close(op.blocks["2"].diag, full.diagonal()[slices["2"]])


def test_per_block_first_match_wins_and_unmatched_raises():
    ctx, params, x = make("cat", torch.float64)
    pb = core.per_block({"2": DiagGGN(), "*": DenseGGN()})
    op = pb.finalize(fold(pb, params, ctx, batches(x)))

    assert isinstance(op.blocks["2"], core.Diag) and isinstance(op.blocks["0"], core.Dense)

    with pytest.raises(core.StructureError, match=r"no rule matches.*'0'"):
        core.per_block({"2": DiagGGN()}).init(params, ctx)


def test_per_block_tuple_rule_names_exact_blocks():
    ctx, params, x = make("cat", torch.float64)
    pb = core.per_block({("0", "2"): DiagGGN()})
    op = pb.finalize(fold(pb, params, ctx, batches(x)))
    ref = core.per_block({"*": DiagGGN()})

    assert pb.by_block(["0", "2"]) == {"0": DiagGGN(), "2": DiagGGN()}

    for b in ("0", "2"):
        torch.testing.assert_close(
            op.blocks[b].diag, ref.finalize(fold(ref, params, ctx, batches(x))).blocks[b].diag
        )

    with pytest.raises(core.StructureError, match=r"don't exist: \['9'\]"):
        core.per_block({("0", "9"): DiagGGN(), "*": DenseGGN()}).init(params, ctx)

    with pytest.raises(core.StructureError, match="no rule matches block '4'"):
        pb.by_block(["4"])


def test_per_block_rule_matching_no_block_raises():
    ctx, params, _ = make("cat", torch.float64)

    with pytest.raises(core.StructureError, match=r"'fc\*'"):
        core.per_block({"fc*": DiagGGN(), "*": DenseGGN()}).init(params, ctx)


def test_per_block_shadowed_rule_raises_naming_the_earlier_rule():
    ctx, params, _ = make("cat", torch.float64)

    with pytest.raises(core.StructureError, match=r"'2'.*taken by earlier rule.*'\*'"):
        core.per_block({"*": DiagGGN(), "2": DenseGGN()}).init(params, ctx)

    with pytest.raises(core.StructureError, match=r"'2'.*taken by earlier rule"):
        core.per_block({"*": DiagGGN(), "2": _TwoPass()}).plan(params, ctx)


def test_per_block_monoid_law_and_scaled():
    ctx, params, x = make("cat", torch.float64)
    bs = batches(x)
    pb = core.per_block({"0": DenseGGN(), "*": DiagGGN()})
    right = pb.init(params, ctx)

    for i, b in enumerate(bs[2:]):
        right = pb.update(right, params, b, _gen(i + 2), ctx)

    comb = fold(pb, params, ctx, bs[:2]) + right
    joint = fold(pb, params, ctx, bs)
    s = torch.tensor(3.0, dtype=torch.float64)

    for got, want in [(comb, joint), (joint.scaled(s), joint + joint + joint)]:
        for r in want.stats:
            for k in want.stats[r].sum:
                torch.testing.assert_close(got.stats[r].sum[k], want.stats[r].sum[k])

        torch.testing.assert_close(got.total_weight, want.total_weight)


def test_per_block_is_differentiable_in_params():
    """D8 holds across members: block "0" depends on block "2"'s params through the model."""

    from torch.func import grad

    ctx, params, x = make("cat", torch.float64)
    bs = batches(x)

    def logdet(p, method):
        op = method.finalize(fold(method, p, ctx, bs))
        return op.blocks["0"].add_isotropic(torch.tensor(1.0, dtype=torch.float64)).logdet()

    got = grad(logdet)(dict(params), core.per_block({"0": DenseGGN(), "*": DiagGGN()}))
    want = grad(logdet)(dict(params), DenseGGN())

    assert float(want["2.weight"].abs().max()) > 0

    for n in params:
        torch.testing.assert_close(got[n], want[n])


def test_per_block_requires_merges_members():
    from laplacekit.kfac import KFAC

    req = core.per_block({"0": KFAC(), "*": DiagGGN()}).requires

    assert req.vjp and req.vmap and req.hooks == (nn.Linear, nn.Conv1d, nn.Conv2d)
    assert req.weights


class _TwoPass:
    """A minimal staged method, to check `StagedPerBlock` assigns blocks the same way."""

    @property
    def requires(self):
        return core.Requirements()

    def plan(self, params, ctx):
        return core.chain(DiagGGN(), then=core.Done)


class _Whole:
    """A member that returns a single (non-BlockDiag) operator for its one block."""

    @property
    def requires(self):
        return core.Requirements()

    def init(self, params, ctx):
        return DiagGGN().init(params, ctx)

    def update(self, stat, params, batch, generator, ctx):
        return DiagGGN().update(stat, params, batch, generator, ctx)

    def finalize(self, stat):
        return core.Diag(torch.cat(list(stat.sum.values())) / stat.weight)


def test_per_block_member_returning_one_operator():
    ctx, params, x = make("cat", torch.float64)
    bs = batches(x)
    op = core.per_block({"0": _Whole(), "*": DiagGGN()})
    out = op.finalize(fold(op, params, ctx, bs))
    want = _blocks_alone(DiagGGN(), params, ctx, bs, ["0"]).blocks["0"]

    torch.testing.assert_close(out.blocks["0"].diag, want.diag)

    with pytest.raises(core.StructureError, match="one operator for 2 blocks"):
        two = core.per_block({"*": _Whole()})
        two.finalize(fold(two, params, ctx, bs))


def test_default_choice():
    from laplacekit.kfac import KFAC

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(3, 8), nn.Tanh(), nn.Linear(8, 600), nn.Tanh())
    fn = ModelFn.from_module(model)
    caps = core.probe(fn, Gaussian(sigma=1.0), Batch(torch.randn(4, 3), torch.randn(4, 600)))
    params = {k: v.detach() for k, v in model.named_parameters()}

    assert DENSE_MAX_PARAMS == 4096
    assert caps.vjp and caps.vmap and caps.hooked == {"0", "2"}
    assert Layout.by_module(params).size("2") > DENSE_MAX_PARAMS
    got = default(params, caps)

    assert isinstance(got, core.PerBlockCurvature)
    assert got.by_block(["0", "2"]) == {"0": DenseGGN(), "2": KFAC()}
    assert repr(got) == ("PerBlockCurvature({('0',): DenseGGN(), ('2',): KFAC()})")

    # Not reached by hooks: the exact diagonal when vmap works, else the sampled Fisher.
    no_hooks = Capabilities(vjp=True, vmap=True)

    assert _chosen(params, no_hooks) == {"0": DenseGGN(), "2": DiagGGN()}
    assert default(params, Capabilities()).rules == {"*": DiagGGN(fisher="mc")}


def _chosen(params, caps, **kwargs):
    """The method `default` gives each block."""

    return default(params, caps, **kwargs).by_block(Layout.by_module(params).blocks)


def _deep(n_layers: int, width: int = 3) -> tuple[nn.Module, dict[str, Tensor]]:
    torch.manual_seed(0)
    model = nn.Sequential(*[nn.Linear(width, width) for _ in range(n_layers)]).double()

    return model, {k: v.detach() for k, v in model.named_parameters()}


def _model_calls(model: nn.Module, params, caps, lik) -> int:
    """Model calls in one `update` of `default` on one batch."""

    calls = []
    fn = ModelFn.from_module(model)

    def counted(p, x):
        calls.append(1)
        return fn(p, x)

    width = next(iter(params.values())).shape[-1]
    x = torch.randn(4, width, dtype=torch.float64)
    fit = core.fit_curvature(ModelFn(counted, model), lik, params, default(params, caps))
    fit.update(fit.init(), Batch(x, torch.randn(4, width, dtype=torch.float64)))

    return len(calls)


@pytest.mark.parametrize(
    "caps", [Capabilities(), Capabilities(vjp=True, vmap=True)], ids=["sampled", "dense-ggn"]
)
def test_default_runs_each_method_once_per_batch(caps):
    """One member per chosen method: the model calls per batch don't grow with the blocks."""

    lik = Gaussian(sigma=1.0)
    few, many = _deep(2), _deep(8)

    assert len(default(many[1], caps).rules) == 1
    assert _model_calls(*few, caps, lik) == _model_calls(*many, caps, lik)


def test_default_groups_give_the_per_block_precision():
    """Two methods (DenseGGN on small blocks, DiagGGN on large ones), each run once over its
    blocks, equal the same methods run block by block."""

    torch.manual_seed(0)
    widths = [3, 70, 70, 3, 70, 70, 3]  # 70 x 70 blocks are above DENSE_MAX_PARAMS
    layers = [nn.Linear(a, b) for a, b in zip(widths, widths[1:], strict=False)]
    model = nn.Sequential(*layers).double()
    params = {k: v.detach() for k, v in model.named_parameters()}
    caps = Capabilities(vjp=True, vmap=True)
    grouped = default(params, caps)
    blocks = Layout.by_module(params).blocks
    chosen = grouped.by_block(blocks)

    assert {type(c) for c in chosen.values()} == {DenseGGN, DiagGGN}
    assert len(grouped.rules) == 2

    one_each = core.per_block({glob.escape(b): chosen[b] for b in blocks})
    lik = Gaussian(sigma=1.0)
    fn = ModelFn.from_module(model)
    x = torch.randn(6, 3, dtype=torch.float64)
    ctx = FitContext(fn, lik, Layout.by_module(params), caps)
    a = grouped.finalize(fold(grouped, params, ctx, batches(x, 2)))
    b = one_each.finalize(fold(one_each, params, ctx, batches(x, 2)))

    for name in blocks:
        v = torch.randn(Layout.by_module(params).size(name), dtype=torch.float64)

        assert type(a.blocks[name]) is type(b.blocks[name])
        torch.testing.assert_close(a.blocks[name].mv(v), b.blocks[name].mv(v))


def test_default_skips_kfac_for_a_bias_only_block():
    hooked = Capabilities(
        vjp=True,
        vmap=True,
        hooked_types={"fc": nn.Linear},
        hooked_calls={"fc": 1},
        hooked_rows={"fc": 1},
    )
    no_vmap = Capabilities(
        hooked_types={"fc": nn.Linear},
        hooked_calls={"fc": 1},
        hooked_rows={"fc": 1},
    )
    bias = {"fc.bias": torch.zeros(DENSE_MAX_PARAMS + 1)}

    assert _chosen(bias, hooked) == {"fc": DiagGGN()}
    assert _chosen(bias, no_vmap) == {"fc": DiagGGN(fisher="mc")}


def test_default_escapes_glob_characters():
    params = {"a[0].weight": torch.zeros(2, 2), "a0.weight": torch.zeros(2, 2)}
    caps = Capabilities(vjp=True, vmap=True)
    ctx = FitContext(ModelFn(lambda p, x: x), Gaussian(sigma=1.0), Layout.by_module(params), caps)
    big = {"a[0].weight": torch.zeros(65, 65), "a0.weight": torch.zeros(2, 2)}
    ctx = FitContext(ModelFn(lambda p, x: x), Gaussian(sigma=1.0), Layout.by_module(big), caps)
    stat = default(big, caps).init(big, ctx)

    # Names are matched exactly, never as globs: "a[0]" is not the class "[0]".
    assert sorted(blocks for _, blocks, _ in stat.members) == [("a0",), ("a[0]",)]


@pytree
class _Custom:
    """A likelihood KFAC knows nothing about."""

    def distribution(self, f):
        return torch.distributions.Normal(f, 1.0)


def _hooked_mlp():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(3, 8), nn.Tanh(), nn.Linear(8, 600), nn.Tanh())
    fn = ModelFn.from_module(model)
    caps = core.probe(fn, Gaussian(sigma=1.0), Batch(torch.randn(4, 3), torch.randn(4, 600)))
    params = {k: v.detach() for k, v in model.named_parameters()}

    return params, caps


def test_default_skips_kfac_when_kfac_cannot_fit():
    from laplacekit.kfac import KFAC

    params, caps = _hooked_mlp()
    got = default(params, caps, likelihood=_Custom())

    assert got.by_block(["0", "2"]) == {"0": DenseGGN(fisher="mc"), "2": DiagGGN(fisher="mc")}
    assert _chosen(params, caps, likelihood=Gaussian(sigma=1.0))["2"] == KFAC()
    assert _chosen(params, caps)["2"] == KFAC()  # no likelihood: as before


def test_default_picks_kfac_for_weighted_batches_as_without():
    """KFAC weighs the examples, so weights don't change the default on layers that see
    one row per example."""

    from laplacekit.kfac import KFAC

    params, caps = _hooked_mlp()
    lik = Gaussian(sigma=1.0)

    assert _chosen(params, caps, likelihood=lik, weighted=True) == {
        "0": DenseGGN(),
        "2": KFAC(),
    }
    assert _chosen(params, caps, likelihood=lik, weighted=True) == _chosen(
        params, caps, likelihood=lik
    )


def test_default_skips_kfac_where_calls_or_rows_are_unknown():
    """Capabilities without the call or row counts (a 1.4 file): KFAC could only find out
    at the first batch whether hessiankit takes the layer, so the default skips it."""

    from laplacekit.kfac import KFAC

    params, caps = _hooked_mlp()

    assert _chosen(params, caps)["2"] == KFAC()

    for missing in ({"hooked_calls": {}}, {"hooked_rows": {}}, {"hooked_rows": {"0": 1}}):
        assert _chosen(params, lk.replace(caps, **missing))["2"] == DiagGGN()


def _masked_choice(model: nn.Module, x: Tensor, y: Tensor, **replace):
    """The default's method per block for `Categorical(class_dim=1, ignore_index=255)` with
    vjp but no vmap (so no `DenseGGN`), on capabilities probed from `model`."""

    lik = Categorical(class_dim=1, ignore_index=255)
    model = model.double().eval()
    caps = core.probe(ModelFn.from_module(model), lik, Batch(x, y))
    caps = lk.replace(caps, vmap=False, **replace)
    params = {k: v.detach() for k, v in model.named_parameters()}

    return caps, _chosen(params, caps, likelihood=lik)


def _segmenter() -> tuple[nn.Module, Tensor, Tensor]:
    """A 3x3 convolution on 4x4 images, then a stride-2 1x1 head: logits [N, 3, 2, 2]."""

    torch.manual_seed(0)
    net = nn.Sequential(nn.Conv2d(2, 4, 3, padding=1), nn.Tanh(), nn.Conv2d(4, 3, 1, stride=2))
    x = torch.randn(4, 2, 4, 4, dtype=torch.float64)
    y = torch.randint(0, 3, (4, 2, 2))
    y[0, 1, 1] = 255

    return net, x, y


def test_default_picks_kfac_for_a_masked_likelihood_where_positions_match():
    from laplacekit.kfac import KFAC

    # One position per layer and per output: a mask leaves examples out.
    torch.manual_seed(0)
    mlp = nn.Sequential(nn.Linear(3, 8), nn.Tanh(), nn.Linear(8, 3))
    x, y = torch.randn(4, 3, dtype=torch.float64), torch.tensor([0, 255, 2, 1])
    caps, got = _masked_choice(mlp, x, y)

    assert caps.output_positions == 1 and dict(caps.hooked_positions) == {"0": 1, "2": 1}
    assert got == {"0": KFAC(), "2": KFAC()}

    # The output's positions on every layer: a mask leaves positions out.
    net = nn.Sequential(nn.Conv2d(2, 4, 3, padding=1), nn.Tanh(), nn.Conv2d(4, 3, 1))
    x, y = torch.randn(4, 2, 3, 3, dtype=torch.float64), torch.randint(0, 3, (4, 3, 3))
    caps, got = _masked_choice(net, x, y)

    assert caps.output_positions == 9 and dict(caps.hooked_positions) == {"0": 9, "2": 9}
    assert got == {"0": KFAC(), "2": KFAC()}

    # Above MAX_DENSE_EVENT: the sampled KFAC.
    _, got = _masked_choice(net, x, y, event_size=core.MAX_DENSE_EVENT + 1)

    assert got == {"0": KFAC(fisher="mc"), "2": KFAC(fisher="mc")}


def test_default_skips_kfac_for_a_masked_layer_whose_positions_differ():
    """The layer before a stride-2 head has more positions than the output: it gets today's
    method, and the head, with the output's positions, gets KFAC."""

    from laplacekit.kfac import KFAC

    caps, got = _masked_choice(*_segmenter())

    assert caps.output_positions == 4 and dict(caps.hooked_positions) == {"0": 16, "2": 4}
    assert got == {"0": DiagGGN(fisher="mc"), "2": KFAC()}


def test_default_skips_kfac_for_a_masked_likelihood_with_unknown_positions():
    """Capabilities without positions (a 1.4 file): today's choice, since KFAC would only
    find out at the batch whether the mask reaches each layer."""

    _, got = _masked_choice(*_segmenter(), hooked_positions={}, output_positions=None)

    assert got == {"0": DiagGGN(fisher="mc"), "2": DiagGGN(fisher="mc")}

    # Either one missing is enough.
    _, got = _masked_choice(*_segmenter(), output_positions=None)

    assert got == {"0": DiagGGN(fisher="mc"), "2": DiagGGN(fisher="mc")}

    _, got = _masked_choice(*_segmenter(), hooked_positions={"0": 16})

    assert got["2"] == DiagGGN(fisher="mc")


def test_default_picks_kfac_for_a_weighted_masked_fit_as_without():
    """Weights don't change the choice for a likelihood that can mask: KFAC where the
    positions match."""

    from laplacekit.kfac import KFAC

    net, x, y = _segmenter()
    lik = Categorical(class_dim=1, ignore_index=255)
    net = net.double().eval()
    caps = lk.replace(core.probe(ModelFn.from_module(net), lik, Batch(x, y)), vmap=False)
    params = {k: v.detach() for k, v in net.named_parameters()}

    for likelihood in (lik, Categorical(class_dim=1)):
        weighted = _chosen(params, caps, likelihood=likelihood, weighted=True)

        assert weighted == _chosen(params, caps, likelihood=likelihood)
        assert weighted["2"] == KFAC()


def test_kfac_supports_is_what_init_checks():
    from laplacekit.kfac import KFAC

    assert KFAC.supports(Categorical()) and KFAC.supports(Gaussian(sigma=1.0))
    assert KFAC.supports(Categorical(class_dim=1))
    assert KFAC.supports(lk.replace(Gaussian(), sigma=torch.as_tensor(torch.tensor(0.3))))

    params, caps = _hooked_mlp()
    fn = ModelFn.from_module(nn.Sequential(nn.Linear(3, 8), nn.Tanh(), nn.Linear(8, 600)))

    def init(lik):
        ctx = FitContext(fn, lik, Layout.by_module(params), caps)
        return KFAC().init(params, ctx)

    for lik in (
        Categorical(),
        Categorical(class_dim=1),
        Gaussian(sigma=1.0),
        lk.replace(Gaussian(), sigma=torch.as_tensor(torch.tensor(0.3))),
        Categorical(ignore_index=255),
    ):
        assert KFAC.supports(lik, caps, params)
        init(lik)

    for lik in (_Custom(),):
        assert not KFAC.supports(lik)

        with pytest.raises(core.CapabilityError):
            init(lik)


class _Spy:
    """DiagGGN(fisher="mc") that records the seeds of the generators it gets."""

    def __init__(self, seen):
        self.seen = seen

    @property
    def requires(self):
        return DiagGGN(fisher="mc").requires

    def init(self, params, ctx):
        return DiagGGN(fisher="mc").init(params, ctx)

    def update(self, stat, params, batch, generator, ctx):
        self.seen.append(generator.initial_seed())
        return DiagGGN(fisher="mc").update(stat, params, batch, generator, ctx)

    def finalize(self, stat):
        return DiagGGN(fisher="mc").finalize(stat)


def test_per_block_members_get_independent_generators():
    ctx, params, x = make("cat", torch.float64)
    bs = batches(x)
    a, b = [], []
    pb = core.per_block({"0": _Spy(a), "2": _Spy(b)})
    op = pb.finalize(fold(pb, params, ctx, bs))

    assert len(a) == len(b) == len(bs) and not set(a) & set(b)

    # One sampler over both blocks shares its draws; the members' draws differ from it.
    shared = DiagGGN(fisher="mc").finalize(fold(DiagGGN(fisher="mc"), params, ctx, bs))

    assert not torch.allclose(op.blocks["2"].diag, shared.blocks["2"].diag)

    # Deterministic: the same fold twice agrees.
    again = pb.finalize(fold(pb, params, ctx, bs))
    torch.testing.assert_close(op.blocks["0"].diag, again.blocks["0"].diag, rtol=0, atol=0)


# --- large outputs ---------------------------------------------------------------------


def test_probe_records_the_event_size():
    model = nn.Sequential(nn.Linear(3, 5))
    caps = core.probe(ModelFn.from_module(model), Categorical(), Batch(torch.randn(4, 3)))

    assert caps.event_size == 5

    seq = nn.Sequential(nn.Linear(3, 7))
    caps = core.probe(
        ModelFn.from_module(seq), Categorical(), Batch(torch.randn(4, 6, 3))
    )  # [N, T, C] logits

    assert caps.event_size == 6 * 7


def _big_event(event: int) -> Capabilities:
    return Capabilities(
        vjp=True,
        vmap=True,
        hooked_types={"fc": nn.Linear},
        hooked_calls={"fc": 1},
        hooked_rows={"fc": 1},
        event_size=event,
    )


def test_default_uses_sampled_methods_above_max_dense_event():
    from laplacekit.kfac import KFAC

    params = {
        "fc.weight": torch.zeros(3, 2),
        "fc.bias": torch.zeros(3),
        "emb.weight": torch.zeros(2, 2),
    }
    big = core.MAX_DENSE_EVENT + 1

    # The exact methods build an [N, E, E] output Hessian: KFAC with the MC Fisher, else
    # the dense MC Fisher from per-example gradients for a small block.
    assert _chosen(params, _big_event(big)) == {
        "fc": KFAC(fisher="mc"),
        "emb": DenseGGN(fisher="mc"),
    }
    assert _chosen(params, _big_event(core.MAX_DENSE_EVENT)) == {
        "fc": DenseGGN(),
        "emb": DenseGGN(),
    }

    # vjp without vmap: neither exact method.
    vjp_only = Capabilities(
        vjp=True,
        hooked_types={"fc": nn.Linear},
        hooked_calls={"fc": 1},
        hooked_rows={"fc": 1},
    )

    assert _chosen(params, vjp_only) == {"fc": KFAC(), "emb": DiagGGN(fisher="mc")}

    # KFAC weighs the examples: weights change nothing.
    assert _chosen(params, _big_event(big), weighted=True) == {
        "fc": KFAC(fisher="mc"),
        "emb": DenseGGN(fisher="mc"),
    }

    # Without vjp or vmap the dense MC Fisher still applies: it falls back to a loop.
    no_vmap = Capabilities(event_size=big)

    assert _chosen(params, no_vmap) == {"fc": DenseGGN(fisher="mc"), "emb": DenseGGN(fisher="mc")}

    # Above DENSE_MAX_PARAMS, a block KFAC refuses gets the sampled diagonal.
    large = {**params, "emb.weight": torch.zeros(DENSE_MAX_PARAMS + 1, 1)}

    assert _chosen(large, _big_event(big)) == {
        "fc": KFAC(fisher="mc"),
        "emb": DiagGGN(fisher="mc", mc_samples=32),
    }
    assert _chosen(large, no_vmap) == {
        "fc": DenseGGN(fisher="mc"),
        "emb": DiagGGN(fisher="mc", mc_samples=32),
    }


def test_default_large_event_diag_uses_32_draws():
    """Above MAX_DENSE_EVENT, a block KFAC refuses and too big for DenseGGN gets 32 draws."""

    big = core.MAX_DENSE_EVENT + 1
    no_kfac = Capabilities(vjp=True, vmap=True, event_size=big)
    params = {
        "a.weight": torch.zeros(DENSE_MAX_PARAMS + 1, 1),
        "b.weight": torch.zeros(DENSE_MAX_PARAMS + 2, 1),
    }

    # Both blocks share the method, so `default` makes one rule for them.
    assert default(params, no_kfac) == lk.per_block({"*": DiagGGN(fisher="mc", mc_samples=32)})

    # One draw squares one batch-summed gradient: the default takes 32.
    assert DiagGGN(fisher="mc", mc_samples=32) != DiagGGN(fisher="mc")

    # At or below MAX_DENSE_EVENT the sampled diagonal keeps one draw.
    assert _chosen(params, Capabilities(vjp=True, event_size=4)) == {
        "a": DiagGGN(fisher="mc"),
        "b": DiagGGN(fisher="mc"),
    }


class _Repeat(nn.Module):
    """Three logits, tiled to many classes: a large output from a tiny layer."""

    def __init__(self, times: int) -> None:
        super().__init__()
        self.fc = nn.Linear(2, 3)
        self.times = times

    def forward(self, x: Tensor) -> Tensor:
        return self.fc(x).repeat(1, self.times)


def test_front_door_picks_sampled_kfac_for_a_large_output():
    import laplacekit as lk

    torch.manual_seed(0)
    model = _Repeat(1500).eval()
    x = torch.randn(8, 2)
    y = torch.randint(0, 4500, (8,))
    post = lk.laplace(
        model, [(x[:4], y[:4]), (x[4:], y[4:])], likelihood=Categorical(), hyper_tuner=None
    )

    assert "PerBlockCurvature({'*': KFAC(fisher='mc')})" in repr(post)


class _HeteroGaussian:
    """Only `log_prob` and `distribution`: f = [mu, log_sigma] per example."""

    def log_prob(self, f, y, /):
        return self.distribution(f).log_prob(y)

    def distribution(self, f, /):
        return torch.distributions.Normal(f[:, 0], f[:, 1].exp())


class _LogProbOnly:
    def log_prob(self, f, y, /):
        return -((f - y) ** 2).sum(-1)


def _hetero(n: int = 6):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(3, 4), nn.Tanh(), nn.Linear(4, 2)).double()
    params = {k: v.detach() for k, v in model.named_parameters()}
    caps = Capabilities(vjp=True, vmap=True)
    ctx = FitContext(ModelFn.from_module(model), _HeteroGaussian(), Layout.by_module(params), caps)
    x = torch.randn(n, 3, dtype=torch.float64)
    y = torch.randn(n, dtype=torch.float64)

    return ctx, params, x, y


def test_output_hessian_options_declare_their_needs():
    assert DiagGGN() == DiagGGN(fisher="exact")
    exact = DiagGGN().requires

    assert exact.needs_closed_form_hessian and not exact.needs_targets
    assert DenseGGN().requires.needs_closed_form_hessian

    for method in (DiagGGN(observed=True), DenseGGN(observed=True)):
        assert method.requires.needs_targets and not method.requires.needs_closed_form_hessian

    for method in (DiagGGN(fisher="mc"), DenseGGN(fisher="mc"), lk.LowRankGGN(2, fisher="mc")):
        assert method.requires.needs_sample and not method.requires.needs_closed_form_hessian

    assert DiagGGN(fisher="empirical").requires.needs_targets
    assert "mc_samples=4" in repr(DenseGGN(fisher="mc", mc_samples=4))


@pytest.mark.parametrize(
    "make",
    [
        lambda: DiagGGN(mc_samples=2),
        lambda: DenseGGN(fisher="empirical", mc_samples=2),
        lambda: lk.LowRankGGN(2, mc_samples=2),
        lambda: lk.KFAC(mc_samples=2),
        lambda: DiagGGN(fisher="mc", observed=True),
        lambda: DiagGGN(fisher="fisher"),  # ty: ignore[invalid-argument-type]
        lambda: lk.LowRankGGN(2, fisher="empirical"),  # ty: ignore[invalid-argument-type]
    ],
)
def test_unused_or_unknown_fisher_options_are_refused(make):
    with pytest.raises(ValueError, match="fisher"):
        make()


def test_exact_without_a_closed_form_names_the_mc_fisher():
    """No silent switch from the exact output Hessian to sampling."""

    with pytest.raises(core.CapabilityError, match='fisher="mc"'):
        core.check_likelihood(DiagGGN().requires, _Custom(), "DiagGGN()")


def test_check_likelihood():
    ctx, params, _, _ = _hetero()
    method = DiagGGN(fisher="mc")

    with pytest.raises(core.CapabilityError, match=r"DiagGGN\(fisher='mc'\).*HasSample"):
        core.fit_curvature(ctx.model, _LogProbOnly(), params, method)

    with pytest.raises(core.CapabilityError, match=r"DenseGGN\(.*HasOutputHessian"):
        core.fit_curvature(
            ctx.model, _LogProbOnly(), params, core.per_block({"0": DenseGGN(), "*": DiagGGN()})
        )

    core.fit_curvature(ctx.model, _LogProbOnly(), params, DiagGGN(observed=True))
    core.fit_curvature(ctx.model, _HeteroGaussian(), params, method)


def _observed_ggn(ctx, params, x, y):
    """(1/N) sum_i J_i^T H_i J_i with H_i the Hessian of -log p(y_i | f) at f_i, by torch.func."""

    def nll(fi, yi):
        return fi[1] + 0.5 * ((yi - fi[0]) / fi[1].exp()) ** 2

    names = [n for ns in ctx.layout.blocks.values() for n in ns]
    f = ctx.model(params, x)
    h = torch.stack([torch.func.hessian(nll)(fi, yi) for fi, yi in zip(f, y, strict=True)])

    def fi(p, xi):
        return ctx.model(p, xi.unsqueeze(0)).reshape(-1)

    jac = vmap(jacrev(fi), in_dims=(None, 0))(params, x)
    j = torch.cat([jac[n].reshape(x.shape[0], 2, -1) for n in names], dim=2)

    return torch.einsum("nep,nef,nfq->pq", j, h, j) / x.shape[0], names


def test_observed_ggn_matches_reference():
    ctx, params, x, y = _hetero()
    full, names = _observed_ggn(ctx, params, x, y)
    slices = block_slices(ctx, names)
    bs = [Batch(x[:3], y[:3]), Batch(x[3:], y[3:])]

    dense = DenseGGN(observed=True)
    diag = DiagGGN(observed=True)
    got_dense = dense.finalize(fold(dense, params, ctx, bs))
    got_diag = diag.finalize(fold(diag, params, ctx, bs))

    # The observed Hessian of this likelihood is indefinite, so the GGN can be too.
    assert float(torch.linalg.eigvalsh(full)[0]) < -1e-6

    for b, s in slices.items():
        torch.testing.assert_close(got_dense.blocks[b].mat, full[s, s])
        torch.testing.assert_close(got_diag.blocks[b].diagonal(), full.diagonal()[s])


def test_observed_needs_targets_even_without_caps():
    ctx, params, x, _ = _hetero()
    method = DiagGGN(observed=True)

    with pytest.raises(core.CapabilityError, match="targets"):
        method.update(
            method.init(params, ctx), params, Batch(x), torch.Generator().manual_seed(0), ctx
        )


def test_mc_fisher_diag_and_dense_agree_and_use_the_generator():
    ctx, params, x, _ = _hetero()
    bs = batches(x, k=6)
    # The MC Fisher diagonal on one example per batch, against the dense one with the same draws.
    diag = DiagGGN(fisher="mc", mc_samples=3)
    dense = DenseGGN(fisher="mc", mc_samples=3)
    a = diag.finalize(fold(diag, params, ctx, bs))
    b = dense.finalize(fold(dense, params, ctx, bs))

    for k in a.blocks:
        torch.testing.assert_close(a.blocks[k].diagonal(), b.blocks[k].diagonal())

    other = diag.update(
        diag.init(params, ctx), params, bs[0], torch.Generator().manual_seed(9), ctx
    )
    same = diag.update(diag.init(params, ctx), params, bs[0], _gen(0), ctx)
    first = fold(diag, params, ctx, bs[:1])

    assert not torch.allclose(other.sum["2"], first.sum["2"])
    torch.testing.assert_close(same.sum["2"], first.sum["2"])


def _big_ctx(lik, caps=None):
    params = {"fc.weight": torch.zeros(3, 2)}
    caps = caps or Capabilities(vjp=True, vmap=True, event_size=core.MAX_DENSE_EVENT + 1)

    return params, FitContext(ModelFn(lambda p, x: x), lik, Layout.by_module(params), caps)


@pytest.mark.parametrize("method", [DiagGGN, DenseGGN])
def test_observed_on_a_large_event_fails_at_init(method):
    """The observed Hessian is a dense [E, E] block per example: refused before any data."""

    params, ctx = _big_ctx(Categorical())

    with pytest.raises(core.StructureError) as info:
        method(observed=True).init(params, ctx)

    message = str(info.value)

    assert "observed=True" in message and f"MAX_DENSE_EVENT={core.MAX_DENSE_EVENT}" in message
    assert 'DenseGGN(fisher="mc")' in message and 'DiagGGN(fisher="mc")' in message
    assert "HasOutputHessian" not in message  # Categorical has one

    # The closed form, the MC Fisher, or a small event, is fine.
    method().init(params, ctx)
    method(fisher="mc").init(*_big_ctx(_Custom()))
    method().init(*_big_ctx(_Custom(), Capabilities(vjp=True, vmap=True, event_size=4)))


def test_dense_event_errors_suggest_an_output_hessian_only_without_one():
    big = core.MAX_DENSE_EVENT + 1

    # LowRankGGN's MC Fisher is a dense output Hessian.
    with pytest.raises(core.StructureError) as info:
        lk.LowRankGGN(2, fisher="mc").init(*_big_ctx(_Custom()))

    message = str(info.value)

    assert f"MAX_DENSE_EVENT={core.MAX_DENSE_EVENT}" in message
    assert 'DenseGGN(fisher="mc")' in message and 'DiagGGN(fisher="mc")' in message
    assert "_Custom" in message and "HasOutputHessian" in message

    # Core: the MC Fisher of a likelihood without a closed form, and the observed Hessian.
    with pytest.raises(core.StructureError) as info:
        core.output_hessian(_Custom(), torch.zeros(1, big), generator=_gen(0))

    message = str(info.value)

    assert f"MAX_DENSE_EVENT={core.MAX_DENSE_EVENT}" in message and str(big) in message
    assert 'DenseGGN(fisher="mc")' in message and "HasOutputHessian" in message

    with pytest.raises(core.StructureError) as info:
        core.observed_output_hessian(
            Categorical(), torch.zeros(1, big), torch.zeros(1, dtype=torch.long)
        )

    message = str(info.value)

    assert f"MAX_DENSE_EVENT={core.MAX_DENSE_EVENT}" in message
    assert 'DenseGGN(fisher="mc")' in message and "HasOutputHessian" not in message


def _mc_reference(ctx, params, x, w, generator, mc_samples, mask=None):
    """(1/W) sum_n w_n (1/S) sum_s g_ns g_ns^T over all params in layout order.

    g_ns = J_n^T grad_f log p(y_ns | f_n), with J_n from `jacrev` and the y_ns drawn from
    `generator` on the whole batch, one draw after another. `mask` zeroes positions.
    """

    names = [n for ns in ctx.layout.blocks.values() for n in ns]
    n = x.shape[0]
    f = ctx.model(params, x)

    def fi(p, xi):
        return ctx.model(p, xi.unsqueeze(0)).reshape(-1)

    jac = vmap(jacrev(fi), in_dims=(None, 0))(params, x)
    j = torch.cat([jac[name].reshape(n, f[0].numel(), -1) for name in names], dim=2)
    total = torch.zeros(j.shape[-1], j.shape[-1], dtype=torch.float64)

    for _ in range(mc_samples):
        y = core.sample(ctx.likelihood, f, generator=generator)
        fr = f.detach().requires_grad_()
        lp = ctx.likelihood.log_prob(fr, y)

        if mask is not None:
            lp = torch.where(mask, lp, 0)

        gf = torch.autograd.grad(lp.sum(), fr)[0].reshape(n, -1)
        g = torch.einsum("ne,nep->np", gf, j)
        total = total + torch.einsum("n,np,nq->pq", w, g, g) / mc_samples

    return total / w.sum()


@pytest.mark.parametrize("kind", ["cat", "gauss"])
@pytest.mark.parametrize("vmapped", [True, False], ids=["vmap", "loop"])
def test_dense_mc_matches_the_draws_by_hand(kind, vmapped):
    """Exact for the same draws: zero weights and the joint matrix included."""

    ctx, params, x = make(kind, torch.float64)
    ctx = FitContext(ctx.model, ctx.likelihood, ctx.layout, Capabilities(vmap=vmapped))
    w = torch.rand(x.shape[0], generator=torch.Generator().manual_seed(4), dtype=x.dtype) + 0.5
    w[:5] = 0
    want = _mc_reference(ctx, params, x, w, _gen(0), 3)
    batch = [Batch(x, None, w)]

    joint = DenseGGN(fisher="mc", mc_samples=3, joint=True)
    op = joint.finalize(fold(joint, params, ctx, batch))

    assert isinstance(op, core.Joint)

    torch.testing.assert_close(op.op.mat, want, rtol=1e-10, atol=1e-12)

    per = DenseGGN(fisher="mc", mc_samples=3)
    blocks = per.finalize(fold(per, params, ctx, batch))

    assert isinstance(blocks, core.BlockDiag)

    for b, s in block_slices(ctx, None).items():
        torch.testing.assert_close(blocks.blocks[b].mat, want[s, s], rtol=1e-10, atol=1e-12)

    # Doubling every weight changes nothing (a per-example average), with the same draws.
    twice = per.finalize(fold(per, params, ctx, [Batch(x, None, 2 * w)]))

    for b in blocks.blocks:
        torch.testing.assert_close(twice.blocks[b].mat, blocks.blocks[b].mat)


def _per_position(n: int = 8, t: int = 3):
    """A [N, T, C] model with labels, 255 at some positions."""

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(3, 4), nn.Tanh(), nn.Linear(4, 3)).double()
    params = {k: v.detach() for k, v in model.named_parameters()}
    g = torch.Generator().manual_seed(5)
    x = torch.randn(n, t, 3, generator=g, dtype=torch.float64)
    counts = torch.rand(n, t, generator=g) < 0.6
    y = torch.where(counts, torch.randint(0, 3, (n, t), generator=g), 255)
    lik = Categorical(ignore_index=255)
    ctx = FitContext(
        ModelFn.from_module(model), lik, Layout.by_module(params), Capabilities(vmap=True)
    )

    assert 0 < int(counts.sum()) < counts.numel()

    return ctx, params, x, y, counts


@pytest.mark.parametrize("vmapped", [True, False], ids=["vmap", "loop"])
def test_dense_mc_masks_ignored_labels(vmapped):
    ctx, params, x, y, counts = _per_position()
    ctx = FitContext(ctx.model, ctx.likelihood, ctx.layout, Capabilities(vmap=vmapped))
    w = torch.ones(x.shape[0], dtype=torch.float64)
    want = _mc_reference(ctx, params, x, w, _gen(0), 2, mask=counts)
    method = DenseGGN(fisher="mc", mc_samples=2, joint=True)
    got = method.finalize(fold(method, params, ctx, [Batch(x, y)]))

    torch.testing.assert_close(got.op.mat, want, rtol=1e-10, atol=1e-12)

    # Unmasked, the ignored positions would count.
    unmasked = _mc_reference(ctx, params, x, w, _gen(0), 2)

    assert not torch.allclose(got.op.mat, unmasked)


def _assert_mean_close(got, want):
    """Within 5% of the largest entry: the MC error of a few thousand draws."""

    torch.testing.assert_close(got, want, rtol=0.05, atol=0.05 * float(want.abs().max()))


@pytest.mark.parametrize("case", ["plain", "weighted", "ignore_index"])
def test_dense_mc_mean_matches_exact(case):
    """The mean over 4000 draws per example against the closed-form `DenseGGN()`.

    The batch repeats each example 500 times, with 8 draws each: the per-example average
    is the same, and the draws are independent.
    """

    r = 500

    if case == "ignore_index":
        ctx, params, x, y, _ = _per_position()
        x, y = x[:4], y[:4]
        mc, exact = [Batch(x.repeat(r, 1, 1), y.repeat(r, 1))], [Batch(x, y)]
    else:
        ctx, params, x = make("cat", torch.float64)
        x = x[:8]
        mc, exact = [Batch(x.repeat(r, 1))], [Batch(x)]

    if case == "weighted":
        # Weight 2 equals the example twice, in expectation.
        w = torch.tensor([2.0, 1, 3, 1, 1, 2, 1, 1], dtype=torch.float64)
        mc = [Batch(x.repeat(r, 1), None, w.repeat(r))]
        exact = [Batch(x.repeat_interleave(w.long(), 0))]

    method = DenseGGN(fisher="mc", mc_samples=8, joint=True)
    got = method.finalize(fold(method, params, ctx, mc))
    ref = DenseGGN(joint=True)
    want = ref.finalize(fold(ref, params, ctx, exact))

    _assert_mean_close(got.op.mat, want.op.mat)


@pytest.mark.parametrize("vmapped", [True, False], ids=["vmap", "loop"])
def test_dense_mc_on_a_large_event_fits(vmapped, monkeypatch):
    """Above MAX_DENSE_EVENT: no dense output Hessian, a finite symmetric PSD result."""

    torch.manual_seed(0)
    model = _Repeat(1366).double()
    params = {k: v.detach() for k, v in model.named_parameters()}
    x = torch.randn(6, 2, dtype=torch.float64)
    event = 3 * 1366
    caps = Capabilities(vjp=True, vmap=vmapped, event_size=event)
    ctx = FitContext(ModelFn.from_module(model), Categorical(), Layout.by_module(params), caps)

    assert event == core.MAX_DENSE_EVENT + 2

    def refuse(*args, **kwargs):
        raise AssertionError("formed an output Hessian")

    monkeypatch.setattr(curvature, "output_hessian", refuse)

    method = DenseGGN(fisher="mc", mc_samples=2)
    op = method.finalize(fold(method, params, ctx, batches(x, k=2)))
    mat = op.blocks["fc"].mat

    assert mat.shape == (9, 9)
    assert torch.isfinite(mat).all()
    torch.testing.assert_close(mat, mat.T)

    assert float(torch.linalg.eigvalsh(mat)[0]) > -1e-10
    assert float(mat.abs().max()) > 0


def test_dense_mc_on_a_large_event_through_the_front_door():
    torch.manual_seed(0)
    model = _Repeat(1500).eval()
    x = torch.randn(8, 2)
    y = torch.randint(0, 4500, (8,))
    post = lk.laplace(
        model,
        [(x[:4], y[:4]), (x[4:], y[4:])],
        likelihood=Categorical(),
        hessian_approx=DenseGGN(fisher="mc"),
        hyper_tuner=None,
    )

    assert torch.isfinite(post.curvature.blocks["fc"].mat).all()


def test_dense_mc_needs_only_sampling():
    req = DenseGGN(fisher="mc").requires

    assert req == Requirements(needs_sample=True)
    assert DenseGGN(fisher="mc", mc_samples=2, joint=True)._impl() == curvature._DenseSampled(
        mc_samples=2, joint=True
    )


@pytest.mark.parametrize("method", [DiagGGN, DenseGGN])
def test_mc_samples_must_be_positive(method):
    with pytest.raises(ValueError, match="mc_samples"):
        method(mc_samples=0)


def test_default_skips_kfac_on_selection():
    from laplacekit.kfac import KFAC

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(3, 8), nn.Tanh(), nn.Linear(8, 600), nn.Tanh())
    batch = Batch(torch.randn(4, 3), torch.randn(4, 600))
    lik = Gaussian(sigma=1.0)

    # The whole weight of block "2" with some of its bias: the block holds a selection.
    params = dict(model.named_parameters())
    sel = core.Selection.from_masks(params, {"2.bias": torch.arange(600) % 2 == 0})
    fn = sel.apply(ModelFn.from_module(model))
    chosen = {"2.weight": params["2.weight"].detach(), **sel.params}
    caps = core.probe(fn, lik, batch, params=chosen)

    assert caps.hooked == {"0", "2"} and caps.selected_blocks == {"2"}
    assert Layout.by_module(chosen).size("2") > DENSE_MAX_PARAMS
    assert _chosen(chosen, caps) == {"2": DiagGGN()}

    # The same block of whole tensors gets KFAC.
    whole = {"2.weight": params["2.weight"].detach(), "2.bias": params["2.bias"].detach()}
    caps = core.probe(ModelFn.from_module(model), lik, batch, params=whole)

    assert _chosen(whole, caps) == {"2": KFAC()}


def test_default_picks_no_hook_method_next_to_a_selection():
    """Whole blocks beside a selection get the non-hook choice for their size: the hook
    methods are refused for every block once anything is selected."""

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(100, 50), nn.Tanh(), nn.Linear(50, 3))
    x, y = torch.randn(8, 100), torch.randint(0, 3, (8,))
    lik = Categorical()

    params = dict(model.named_parameters())
    mask = torch.zeros(3, 50, dtype=torch.bool)
    mask[0] = True
    sel = core.Selection.from_masks(params, {"2.weight": mask})
    fn = sel.apply(ModelFn.from_module(model))
    chosen = {"0.weight": params["0.weight"].detach(), "0.bias": params["0.bias"].detach()}
    chosen = {**chosen, **sel.params}
    caps = core.probe(fn, lik, Batch(x, y), params=chosen)

    assert caps.selected_blocks == {"2"} and Layout.by_module(chosen).size("0") > DENSE_MAX_PARAMS
    approx = default(chosen, caps, likelihood=lik)

    assert approx.requires.hooks == ()
    assert _chosen(chosen, caps, likelihood=lik) == {"0": DiagGGN(), "2": DenseGGN()}

    fit = core.fit_curvature(
        fn, lik, chosen, approx, generator=torch.Generator().manual_seed(0), capabilities=caps
    )
    step = fit.start()
    stat = step.update(step.init(), Batch(x, y))

    assert isinstance(step.finish(stat), core.Finished)


# --- the joint dense GGN and the dense empirical Fisher ----------------------------


def _targets(ctx, x: Tensor) -> Tensor:
    g = torch.Generator().manual_seed(3)

    if isinstance(ctx.likelihood, Categorical):
        return torch.randint(0, 3, (x.shape[0],), generator=g)

    return torch.randn(x.shape[0], 1, generator=g, dtype=x.dtype)


def _labelled(x: Tensor, y: Tensor, w: Tensor | None = None, k: int = 4) -> list[Batch]:
    n = x.shape[0] // k
    parts = [slice(i * n, (i + 1) * n) for i in range(k)]

    return [Batch(x[s], y[s], None if w is None else w[s]) for s in parts]


@pytest.mark.parametrize("kind", ["cat", "gauss"])
def test_dense_ggn_joint_matches_jacrev(kind):
    ctx, params, x = make(kind, torch.float64)
    full, _ = exact_ggn(ctx, params, x)
    method = DenseGGN(joint=True)
    op = method.finalize(fold(method, params, ctx, batches(x)))
    sizes = tuple((b, ctx.layout.size(b)) for b in ctx.layout.blocks)

    assert isinstance(op, core.Joint) and isinstance(op.op, core.Dense)
    assert op.sizes == sizes

    torch.testing.assert_close(op.op.mat, full, rtol=1e-10, atol=1e-12)

    # The cross-block entries are not zero.
    s = block_slices(ctx, None)

    assert float(full[s["0"], s["2"]].abs().max()) > 1e-3


def _ef_reference(ctx, params, x, y, w):
    """(1/W) sum_i w_i g_i g_i^T over all params in layout order, from a loop of
    `torch.autograd.grad`."""

    names = [n for ns in ctx.layout.blocks.values() for n in ns]
    p = {k: v.clone().requires_grad_() for k, v in params.items()}
    rows = []

    for i in range(x.shape[0]):
        f = ctx.model(p, x[i : i + 1])
        lp = core.log_prob(ctx.likelihood, f, y[i : i + 1]).sum()
        g = torch.autograd.grad(lp, [p[n] for n in names])
        rows.append(torch.cat([t.reshape(-1) for t in g]))

    g = torch.stack(rows)

    return torch.einsum("n,np,nq->pq", w, g, g) / w.sum()


@pytest.mark.parametrize("kind", ["cat", "gauss"])
@pytest.mark.parametrize("vmapped", [True, False], ids=["vmap", "loop"])
def test_dense_ef_matches_per_example_grads(kind, vmapped):
    ctx, params, x = make(kind, torch.float64)
    ctx = FitContext(ctx.model, ctx.likelihood, ctx.layout, Capabilities(vmap=vmapped))
    y = _targets(ctx, x)
    w = torch.rand(x.shape[0], generator=torch.Generator().manual_seed(4), dtype=x.dtype) + 0.5
    want = _ef_reference(ctx, params, x, y, w)
    bs = _labelled(x, y, w)

    joint = DenseGGN(fisher="empirical", joint=True)
    op = joint.finalize(fold(joint, params, ctx, bs))

    assert isinstance(op, core.Joint)

    torch.testing.assert_close(op.op.mat, want, rtol=1e-10, atol=1e-12)

    per = DenseGGN(fisher="empirical")
    blocks = per.finalize(fold(per, params, ctx, bs))

    assert isinstance(blocks, core.BlockDiag)

    for b, s in block_slices(ctx, None).items():
        torch.testing.assert_close(blocks.blocks[b].mat, want[s, s], rtol=1e-10, atol=1e-12)


def _check_d8(approx, bs):
    """Grad of the finalized curvature's logdet matches central finite differences."""

    from torch.func import grad

    from laplacekit.core import fit_curvature

    ctx, params, _ = make("cat", torch.float64)
    names = list(params)

    def logdet(flat):
        p = {n: flat[n] for n in names}
        # One seed for every call, so a sketch draws the same test matrix each time.
        gen = torch.Generator().manual_seed(0)
        fit = fit_curvature(ctx.model, ctx.likelihood, p, approx, generator=gen)
        stat = fit.init()

        for b in bs:
            stat = fit.update(stat, b)

        return fit.finalize(stat).add_isotropic(torch.tensor(1.0, dtype=torch.float64)).logdet()

    g = grad(logdet)(dict(params))

    assert any(float(v.abs().max()) > 0 for v in g.values())
    eps = 1e-6

    for n in names:
        flat = params[n].reshape(-1)

        for i in range(min(3, flat.numel())):

            def shifted(d, n=n, i=i):
                q = {k: v.clone() for k, v in params.items()}
                q[n].view(-1)[i] += d

                return logdet(q)

            fd = (shifted(eps) - shifted(-eps)) / (2 * eps)

            assert torch.allclose(g[n].reshape(-1)[i], fd, rtol=1e-5, atol=1e-8)


def test_joint_dense_ggn_d8():
    _, _, x = make("cat", torch.float64)

    _check_d8(DenseGGN(joint=True), batches(x))


@pytest.mark.parametrize(
    "method", [DenseGGN(fisher="empirical"), DenseGGN(fisher="empirical", joint=True)], ids=repr
)
def test_dense_ef_d8(method):
    ctx, _, x = make("cat", torch.float64)

    _check_d8(method, _labelled(x, _targets(ctx, x)))


@pytest.mark.parametrize(
    "method", [DenseGGN(joint=True), DenseGGN(fisher="empirical", joint=True)], ids=repr
)
def test_joint_method_as_a_per_block_member_raises(method):
    ctx, params, x = make("cat", torch.float64)
    pb = core.per_block({"0": method, "*": DiagGGN()})
    bs = _labelled(x, _targets(ctx, x))

    with pytest.raises(core.StructureError, match="hessian_approx= directly"):
        pb.finalize(fold(pb, params, ctx, bs))


def test_dense_ef_requires_and_exports():

    assert DenseGGN(fisher="empirical").requires == core.Requirements(
        needs_targets=True, late_scale=False
    )
    assert (
        DenseGGN(fisher="empirical", joint=True).requires == DenseGGN(fisher="empirical").requires
    )
    assert repr(DenseGGN(joint=True)) == ("DenseGGN(joint=True)")
    assert repr(DenseGGN(fisher="empirical")) == "DenseGGN(fisher='empirical')"


def test_dense_ef_needs_targets():
    ctx, params, x = make("cat", torch.float64)
    method = DenseGGN(fisher="empirical")

    with pytest.raises(
        core.CapabilityError, match=r"DenseGGN\(fisher=\"empirical\"\) needs targets"
    ):
        method.update(
            method.init(params, ctx), params, Batch(x), torch.Generator().manual_seed(0), ctx
        )


def test_joint_stats_over_different_blocks_do_not_add():
    ctx, params, x = make("cat", torch.float64)
    method = DenseGGN(joint=True)
    whole = method.init(params, ctx)
    last = {k: v for k, v in params.items() if k.startswith("2.")}
    part = method.init(
        last, FitContext(ctx.model, ctx.likelihood, Layout.by_module(last), ctx.caps)
    )

    with pytest.raises(core.StructureError, match="different blocks"):
        _ = whole + part


# --- the exact Hessian ----------------------------------------------------------------


def _hessian_reference(ctx, params, x, y, w, sigma):
    """(1/W) Hess_theta sum_i w_i (-log p(y_i | f(x_i; theta))) over all params in layout
    order, from `torch.func.hessian` of an explicit loss over one flat vector."""

    names = [n for ns in ctx.layout.blocks.values() for n in ns]
    sizes = [params[n].numel() for n in names]
    theta = torch.cat([params[n].reshape(-1) for n in names])

    def loss(t):
        p = {
            n: part.reshape(params[n].shape) for n, part in zip(names, t.split(sizes), strict=True)
        }
        f = ctx.model(p, x)

        if isinstance(ctx.likelihood, Categorical):
            nll = nn.functional.cross_entropy(f, y, reduction="none")
        else:
            nll = 0.5 * ((f - y) ** 2).sum(1) / sigma**2

        return (w * nll).sum()

    return torch.func.hessian(loss)(theta) / w.sum()


@pytest.mark.parametrize("kind", ["cat", "gauss"])
def test_dense_hessian_matches_torch_func_hessian(kind):
    ctx, params, x = make(kind, torch.float64)
    y = _targets(ctx, x)
    w = torch.rand(x.shape[0], generator=torch.Generator().manual_seed(4), dtype=x.dtype) + 0.5
    want = _hessian_reference(ctx, params, x, y, w, 0.3)
    bs = _labelled(x, y, w)

    joint = DenseHessian(joint=True)
    op = joint.finalize(fold(joint, params, ctx, bs))

    assert isinstance(op, core.Joint) and isinstance(op.op, core.Dense)
    assert op.sizes == tuple((b, ctx.layout.size(b)) for b in ctx.layout.blocks)

    torch.testing.assert_close(op.op.mat, want, rtol=1e-10, atol=1e-12)

    per = DenseHessian()
    blocks = per.finalize(fold(per, params, ctx, bs))

    assert isinstance(blocks, core.BlockDiag)

    for b, s in block_slices(ctx, None).items():
        torch.testing.assert_close(blocks.blocks[b].mat, want[s, s], rtol=1e-10, atol=1e-12)

    # Away from a minimum the Hessian is not the GGN (both unweighted here).
    ggn, _ = exact_ggn(ctx, params, x)
    unweighted = _hessian_reference(ctx, params, x, y, torch.ones_like(w), 0.3)

    assert float((unweighted - ggn).abs().max()) > 1e-3


def test_dense_hessian_late_sigma_is_linear():
    ctx, params, x = make("gauss", torch.float64)
    y = _targets(ctx, x)
    ones = torch.ones(x.shape[0], dtype=x.dtype)
    lam = torch.tensor(50.0, dtype=x.dtype)
    unit = _hessian_reference(ctx, params, x, y, ones, 1.0) * x.shape[0]
    want = unit / 0.09 + lam * torch.eye(unit.shape[0], dtype=x.dtype)

    fit = core.fit_curvature(
        ctx.model,
        lk.replace(Gaussian(), sigma=torch.as_tensor(torch.tensor(0.3, dtype=x.dtype))),
        params,
        DenseHessian(joint=True),
    )
    stat = fit.update(fit.init(), Batch(x, y))
    post = fit.posterior(fit.finalize(stat), prior=Isotropic(lam), n_data=stat.count)
    prec = post.precision()

    assert isinstance(prec, core.Joint)

    torch.testing.assert_close(prec.op.mat, want, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("method", [DenseHessian(), DenseHessian(joint=True)], ids=repr)
def test_dense_hessian_d8(method):
    ctx, _, x = make("cat", torch.float64)

    _check_d8(method, _labelled(x, _targets(ctx, x)))


def test_dense_hessian_requires_and_exports():
    assert DenseHessian().requires == core.Requirements(
        vjp=True, vjp_twice=True, vmap=True, needs_targets=True
    )
    assert DenseHessian().requires.late_scale
    assert DenseHessian(joint=True).requires == DenseHessian().requires
    assert lk.DenseHessian is DenseHessian
    assert repr(DenseHessian()) == "DenseHessian()"


def test_dense_hessian_needs_targets():
    ctx, params, x = make("cat", torch.float64)
    method = DenseHessian()

    with pytest.raises(core.CapabilityError, match="DenseHessian needs targets"):
        method.update(
            method.init(params, ctx), params, Batch(x), torch.Generator().manual_seed(0), ctx
        )


def test_dense_hessian_indefinite_precision_raises_structure_error():
    """Far from a minimum the Hessian has negative eigenvalues; with a small prior
    precision the posterior precision is indefinite, and the error names the remedy."""

    ctx, params, x = make("gauss", torch.float64)
    y = 10 * _targets(ctx, x)
    want = _hessian_reference(ctx, params, x, y, torch.ones(x.shape[0], dtype=x.dtype), 0.3)
    lam = torch.tensor(1e-3, dtype=x.dtype)

    assert float(torch.linalg.eigvalsh(want).min()) * x.shape[0] < -1

    fit = core.fit_curvature(ctx.model, ctx.likelihood, params, DenseHessian(joint=True))
    stat = fit.update(fit.init(), Batch(x, y))
    post = fit.posterior(fit.finalize(stat), prior=Isotropic(lam), n_data=stat.count)

    with pytest.raises(core.StructureError, match="not positive definite.*GGN"):
        post.precision().logdet()


class _DetachedBackward(torch.autograd.Function):
    """sin, with a correct VJP and JVP, but a backward that is not differentiable."""

    generate_vmap_rule = True

    @staticmethod
    def forward(x):
        return torch.sin(x)

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(inputs[0])
        ctx.save_for_forward(inputs[0])

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors

        return g.detach() * torch.cos(x)

    @staticmethod
    def jvp(ctx, t):
        (x,) = ctx.saved_tensors

        return t * torch.cos(x)


class _ItemBackward(torch.autograd.Function):
    """sin, with a differentiable backward that calls `.item()`, so it fails under vmap."""

    generate_vmap_rule = True

    @staticmethod
    def forward(x):
        return torch.sin(x)

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(inputs[0])

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        _ = g.detach().sum().item()

        return g * torch.cos(x)


class _WithFunction(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn
        self.a = nn.Linear(2, 3)
        self.b = nn.Linear(3, 1)

    def forward(self, x):
        return self.b(self.fn.apply(self.a(x)))


class _ProbeBatchOnly:
    """The probe's batch, then a batch that fails if it is read."""

    def __init__(self, batch):
        self.batch = batch

    def __iter__(self):
        yield self.batch

        raise AssertionError("a batch after the probe's was read")


@pytest.mark.parametrize(
    ("fn", "missing"),
    [(_DetachedBackward, "vjp_twice"), (_ItemBackward, "vmap")],
    ids=["no-double-backward", "no-vmap"],
)
@pytest.mark.parametrize("joint", [False, True], ids=["per-block", "joint"])
def test_dense_hessian_refuses_before_data(fn, missing, joint):
    torch.manual_seed(0)
    model = _WithFunction(fn).double()
    g = torch.Generator().manual_seed(1)
    x = torch.randn(8, 2, generator=g, dtype=torch.float64)
    y = torch.randn(8, 1, generator=g, dtype=torch.float64)
    batch = Batch(x, y)
    caps = core.probe(ModelFn.from_module(model), Gaussian(), batch)

    assert not getattr(caps, missing)
    assert caps.vjp and (caps.jvp or missing == "vmap")

    with pytest.raises(core.CapabilityError, match=missing):
        lk.laplace(
            model,
            _ProbeBatchOnly(batch),
            likelihood=Gaussian(),
            hessian_approx=DenseHessian(joint=joint),
            subset=lk.subsets.all,
            hyper_tuner=None,
        )


# --- the low-rank GGN (Nystrom sketch) ----------------------------------------------------


def _regression(n: int, dtype: torch.dtype = torch.float64, hidden: int = 30):
    """A 3 -> hidden -> 1 regression net (P = 5 hidden + 1, so 151 by default) on n
    inputs: the GGN has rank at most n."""

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(3, hidden), nn.Tanh(), nn.Linear(hidden, 1)).to(dtype)
    lik = lk.replace(Gaussian(), sigma=torch.as_tensor(torch.tensor(0.3, dtype=dtype)))
    x = torch.randn(n, 3, generator=torch.Generator().manual_seed(1), dtype=dtype)
    params = {k: v.detach() for k, v in model.named_parameters()}
    caps = Capabilities(vjp=True, jvp=True, vmap=True)
    ctx = FitContext(ModelFn.from_module(model), lik, Layout.by_module(params), caps)

    return model, ctx, params, x


def _ggn_reference(ctx, params, x, w=None):
    """(1/W) sum_i w_i J_i^T H_i J_i over all params in layout order, J_i from `jacrev`."""

    n = x.shape[0]
    w = torch.ones(n, dtype=x.dtype) if w is None else w
    names = [m for ns in ctx.layout.blocks.values() for m in ns]
    f = ctx.model(params, x)
    e = f[0].numel()
    h = (
        core.output_hessian(ctx.likelihood, f, generator=torch.Generator().manual_seed(0))
        .dense()
        .reshape(n, e, e)
    )

    def fi(p, xi):
        return ctx.model(p, xi.unsqueeze(0)).reshape(-1)

    jac = vmap(jacrev(fi), in_dims=(None, 0))(params, x)
    j = torch.cat([jac[m].reshape(n, e, -1) for m in names], dim=2)

    return torch.einsum("n,nep,nef,nfq->pq", w, j, h, j) / w.sum()


def _low_rank(method, params, ctx, bs):
    op = method.finalize(fold(method, params, ctx, bs))

    assert isinstance(op, core.Joint) and isinstance(op.op, core.LowRankPlusDiag)
    assert op.sizes == tuple((b, ctx.layout.size(b)) for b in ctx.layout.blocks)

    return op.op


def _dense_of(op: core.LowRankPlusDiag) -> Tensor:
    return op.mv(torch.eye(op.factor.shape[0], dtype=op.factor.dtype))


def test_low_rank_exact_on_rank_deficient_ggn():
    _, ctx, params, x = _regression(5)
    w = torch.rand(5, generator=torch.Generator().manual_seed(2), dtype=x.dtype) + 0.5
    want = _ggn_reference(ctx, params, x, w)

    assert ctx.layout.n_params == 151
    assert int(torch.linalg.matrix_rank(want)) == 5

    bs = batches(x, k=5, weights=w)
    op = _low_rank(lk.LowRankGGN(rank=5, oversample=5), params, ctx, bs)

    assert op.factor.shape == (151, 5)
    assert bool((op.diag == 0).all())

    torch.testing.assert_close(_dense_of(op), want, rtol=0, atol=1e-8)


def test_low_rank_top_eigenpairs_match_eigh():
    _, ctx, params, x = _regression(20)
    g = _ggn_reference(ctx, params, x)
    evals, evecs = torch.linalg.eigh(g)
    top, vecs = evals.flip(0)[:4], evecs.flip(1)[:, :4]

    assert int(torch.linalg.matrix_rank(g)) == 20

    op = _low_rank(lk.LowRankGGN(rank=4, oversample=16), params, ctx, batches(x))

    torch.testing.assert_close(op.evals, top, rtol=0, atol=1e-6)
    torch.testing.assert_close(op.factor @ op.factor.T, vecs @ vecs.T, rtol=0, atol=1e-6)


def test_low_rank_sketch_below_rank():
    _, ctx, params, x = _regression(40)
    g = _ggn_reference(ctx, params, x)
    top = torch.linalg.eigvalsh(g).flip(0)[:4]

    assert int(torch.linalg.matrix_rank(g)) == 40

    op = _low_rank(lk.LowRankGGN(rank=4, oversample=8), params, ctx, batches(x))

    # A Nystrom approximation is below G (in the Loewner order), so is each eigenvalue.
    assert bool((op.evals <= top + 1e-10).all())
    assert float(((top - op.evals) / top).abs().max()) < 0.05


def test_low_rank_same_on_every_batch_and_both_paths():
    """The test matrix depends on the seed only; the VJP of a VJP gives the JVP's result."""

    _, ctx, params, x = _regression(12)
    method = lk.LowRankGGN(rank=4, oversample=4)
    whole = _low_rank(method, params, ctx, [Batch(x)])
    split = _low_rank(method, params, ctx, batches(x, k=3))
    double = FitContext(
        ctx.model, ctx.likelihood, ctx.layout, Capabilities(vjp=True, vjp_twice=True)
    )
    reverse = _low_rank(method, params, double, batches(x, k=3))

    torch.testing.assert_close(_dense_of(split), _dense_of(whole), rtol=0, atol=1e-10)
    torch.testing.assert_close(_dense_of(reverse), _dense_of(whole), rtol=0, atol=1e-10)

    # Another fit draws another test matrix from its own seed.
    other_ctx = dataclasses.replace(ctx, seed=ctx.seed + 1)
    other = _low_rank(lk.LowRankGGN(rank=4, oversample=4), params, other_ctx, [Batch(x)])

    assert not torch.allclose(_dense_of(other), _dense_of(whole), rtol=0, atol=1e-6)


@pytest.mark.parametrize("weighted", [False, True], ids=["plain", "weighted"])
def test_low_rank_passes_check_curvature(weighted):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(3, 5), nn.Tanh(), nn.Linear(5, 3)).double()
    params = {k: v.detach() for k, v in model.named_parameters()}
    g = torch.Generator().manual_seed(1)
    x = torch.randn(24, 3, generator=g, dtype=torch.float64)
    y = torch.randint(0, 3, (24,), generator=g)
    w = torch.rand(24, generator=g, dtype=torch.float64) + 0.5 if weighted else None

    lk_testing.check_curvature(
        lk.LowRankGGN(rank=6), model, Categorical(), params, _labelled(x, y, w)
    )


def test_low_rank_stat_is_a_sum_of_sketches_for_all_reduce(tmp_path):
    """The statistic is one [P, k] sum and a weight; it survives the pickling
    `all_gather_object` does, and adds."""

    _, ctx, params, x = _regression(12)
    method = lk.LowRankGGN(rank=4, oversample=3)
    first = fold(method, params, ctx, batches(x[:6], k=2))
    second = fold(method, params, ctx, batches(x[6:], k=2))

    assert [tuple(v.shape) for v in first.sum.values()] == [(151, 7)]

    torch.save(second, tmp_path / "stat.pt")
    gathered = torch.load(tmp_path / "stat.pt", weights_only=False)
    total = first + gathered
    want = fold(method, params, ctx, batches(x, k=4))

    for k, v in want.sum.items():
        torch.testing.assert_close(total.sum[k], v, rtol=1e-12, atol=1e-12)

    torch.testing.assert_close(total.weight, want.weight)
    assert core.all_reduce(first) is first


def test_omega_drawn_once(monkeypatch):
    """The QR of the sketch's test matrix runs once per (seed, P, k), not once per call."""

    _, ctx, params, x = _regression(12)
    method = lk.LowRankGGN(rank=4, oversample=3)
    calls = []
    draw = curvature._draw_test_matrix

    def counting(seed: int, p: int, k: int) -> Tensor:
        calls.append((seed, p, k))
        return draw(seed, p, k)

    monkeypatch.setattr(curvature, "_draw_test_matrix", counting)
    curvature._test_matrix.cache_clear()
    method.finalize(fold(method, params, ctx, batches(x, k=3)))

    assert calls == [(ctx.seed, 151, 7)]


def test_omega_cache_same_result(monkeypatch):
    _, ctx, params, x = _regression(12)
    method = lk.LowRankGGN(rank=4, oversample=3)
    curvature._test_matrix.cache_clear()
    stat = fold(method, params, ctx, batches(x, k=3))
    op = method.finalize(stat)
    cached = curvature._test_matrix

    def uncached(seed: int, p: int, k: int) -> Tensor:
        cached.cache_clear()
        return cached(seed, p, k)

    monkeypatch.setattr(curvature, "_test_matrix", uncached)
    want_stat = fold(method, params, ctx, batches(x, k=3))
    want = method.finalize(want_stat)

    torch.testing.assert_close(stat.sum, want_stat.sum, rtol=0, atol=0)
    torch.testing.assert_close(op.op.factor, want.op.factor, rtol=0, atol=0)
    torch.testing.assert_close(op.op.evals, want.op.evals, rtol=0, atol=0)


def test_omega_by_seed_and_never_shared():
    """Omega is the QR of a seeded Gaussian draw; each call returns a fresh tensor, so
    a caller writing into it leaves the cache alone."""

    method = lk.LowRankGGN(rank=2)
    cpu = torch.device("cpu")
    draw = torch.randn(20, 5, generator=torch.Generator().manual_seed(3))
    want, _ = torch.linalg.qr(draw.double(), mode="reduced")

    for dtype in (torch.float64, torch.float32):
        torch.testing.assert_close(method._omega(3, 20, 5, dtype, cpu), want.to(dtype))

    first = method._omega(3, 20, 5, torch.float64, cpu)
    first.zero_()
    again = method._omega(3, 20, 5, torch.float64, cpu)

    torch.testing.assert_close(again, want, rtol=0, atol=0)
    assert not again.requires_grad
    assert not torch.allclose(method._omega(4, 20, 5, torch.float64, cpu), want)


def test_low_rank_too_large_raises():
    _, ctx, params, _ = _regression(5)

    with pytest.raises(ValueError, match=r"P = 151"):
        lk.LowRankGGN(rank=142).init(params, ctx)

    lk.LowRankGGN(rank=141).init(params, ctx)

    with pytest.raises(ValueError, match="rank >= 1"):
        lk.LowRankGGN(rank=0)

    with pytest.raises(ValueError, match="oversample >= 0"):
        lk.LowRankGGN(rank=2, oversample=-1)


def test_low_rank_has_no_output_hessian_option():
    """The observed output Hessian can be indefinite (a heteroscedastic Gaussian), which a
    Nystrom sketch can't represent, so LowRankGGN always uses the Fisher and has no option."""

    with pytest.raises(TypeError, match="observed"):
        # The removed option is the misuse under test.
        lk.LowRankGGN(rank=4, observed=True)  # ty: ignore[unknown-argument]


def _rank_deficient_post(dtype, rank: int = 8):
    model, _, _, x = _regression(5, dtype)
    y = torch.randn(5, 1, generator=torch.Generator().manual_seed(3), dtype=dtype)
    post = lk.laplace(
        model,
        [(x, y)],
        likelihood=lk.replace(Gaussian(), sigma=torch.as_tensor(torch.tensor(0.3, dtype=dtype))),
        subset=lk.subsets.all,
        hessian_approx=lk.LowRankGGN(rank=rank),
    )

    return post, x


def _classifier_post(dtype, **kwargs):
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(1)
    x = torch.randn(60, 2, generator=g).to(dtype)
    y = torch.randint(0, 3, (60,), generator=g)
    model = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 3)).to(dtype)
    post = lk.laplace(
        model,
        [(x[:30], y[:30]), (x[30:], y[30:])],
        likelihood=Categorical(),
        subset=lk.subsets.all,
        hessian_approx=lk.LowRankGGN(rank=8),
        **kwargs,
    )

    return post, x


def _assert_finite(post, x):
    out = lk.predict_outputs(post, x[:4])
    draws = post.sample(5, generator=torch.Generator().manual_seed(0))

    assert bool(torch.isfinite(post.log_marglik()))
    assert bool(torch.isfinite(out.mean).all())
    assert bool(torch.isfinite(out.cov.diagonal()).all())
    assert all(bool(torch.isfinite(v).all()) for v in draws.values())


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32], ids=str)
def test_low_rank_posterior_finite(dtype):
    post, x = _classifier_post(dtype)

    assert isinstance(post.precision(), core.Joint)

    _assert_finite(post, x)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32], ids=str)
def test_low_rank_rank_deficient_posterior_finite(dtype):
    """G has rank 5 and the sketch 18 columns: the Nystrom shift keeps the core matrix
    positive definite, and the null directions get (near) zero eigenvalues."""

    post, x = _rank_deficient_post(dtype)
    op = post.precision().op

    assert isinstance(op, core.LowRankPlusDiag)
    assert bool((op.evals[5:] <= 1e-3 * op.evals[0]).all())

    _assert_finite(post, x)

    v = torch.randn(151, generator=torch.Generator().manual_seed(4), dtype=dtype)

    assert bool(torch.isfinite(op.solve(v)).all())
    assert bool(torch.isfinite(op.logdet()))


def test_low_rank_continual_is_exact():
    """`prior=post` adds the second fit's low-rank term to the first posterior's
    precision: the factors are concatenated, and the sum is exact."""

    prior = Isotropic(torch.tensor(1.0, dtype=torch.float64))
    first, _ = _classifier_post(torch.float64, prior=prior, hyper_tuner=None)
    alone, _ = _classifier_post(torch.float64, prior=prior, hyper_tuner=None)
    second, _ = _classifier_post(torch.float64, prior=first, hyper_tuner=None)

    p1, p2 = first.precision().op, alone.precision().op
    both = second.precision().op

    assert isinstance(both, core.LowRankPlusDiag) and both.factor.shape[1] == 16

    want = _dense_of(p1) + _dense_of(p2) - torch.eye(p1.factor.shape[0], dtype=torch.float64)

    torch.testing.assert_close(_dense_of(both), want, rtol=1e-10, atol=1e-10)


def test_low_rank_selection():
    """On some entries of the last layer: the sketch is over the selected entries only, and
    with k = P_sel it is the dense GGN of those entries."""

    ctx, params, x = make("cat", torch.float64)
    mask = torch.rand(3, 8, generator=torch.Generator().manual_seed(5)) < 0.5
    sel = core.Selection.from_masks(params, {"2.weight": mask})
    sub_fn, sub_params = core.select(ctx.model, sel)
    n_sel = int(mask.sum())
    caps = core.probe(sub_fn, ctx.likelihood, Batch(x[:4]), params=sub_params)
    fit = core.fit_curvature(
        sub_fn,
        ctx.likelihood,
        sub_params,
        lk.LowRankGGN(rank=n_sel, oversample=0),
        capabilities=caps,
    )
    stat = fit.init()

    for b in batches(x):
        stat = fit.update(stat, b)

    op = fit.finalize(stat)

    assert isinstance(op, core.Joint) and isinstance(op.op, core.LowRankPlusDiag)
    assert op.op.factor.shape == (n_sel, n_sel)

    def f(w):
        return ctx.model({**params, "2.weight": w}, x)

    jac = jacrev(f)(params["2.weight"]).reshape(x.shape[0], 3, -1)[:, :, sel.index["2.weight"]]
    p = torch.softmax(f(params["2.weight"]), dim=-1)
    h = torch.diag_embed(p) - p.unsqueeze(-1) * p.unsqueeze(-2)
    want = torch.einsum("nkp,nkl,nlq->pq", jac, h, jac) / x.shape[0]

    torch.testing.assert_close(_dense_of(op.op), want, rtol=0, atol=1e-10)


def test_low_rank_d8():
    _, _, x = make("cat", torch.float64)

    _check_d8(lk.LowRankGGN(rank=8), batches(x))


class _NoForwardNoDouble(torch.autograd.Function):
    """sin, with a VJP that is not differentiable and no JVP."""

    @staticmethod
    def forward(x):
        return torch.sin(x)

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(inputs[0])

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors

        return g.detach() * torch.cos(x)


def test_low_rank_requires_and_refuses_before_data():
    assert lk.LowRankGGN(rank=3).requires == core.Requirements(
        vjp=True,
        needs_closed_form_hessian=True,
        one_of=(core.Requirements(jvp=True), core.Requirements(vjp_twice=True)),
    )
    assert repr(lk.LowRankGGN(rank=3)) == ("LowRankGGN(rank=3)")

    torch.manual_seed(0)
    model = _WithFunction(_NoForwardNoDouble).double()
    g = torch.Generator().manual_seed(1)
    batch = Batch(
        torch.randn(8, 2, generator=g, dtype=torch.float64),
        torch.randn(8, 1, generator=g, dtype=torch.float64),
    )
    caps = core.probe(ModelFn.from_module(model), Gaussian(), batch)

    assert caps.vjp and not caps.jvp and not caps.vjp_twice

    with pytest.raises(core.CapabilityError, match=r"one of \(jvp \| vjp_twice\)"):
        lk.laplace(
            model,
            _ProbeBatchOnly(batch),
            likelihood=Gaussian(),
            hessian_approx=lk.LowRankGGN(rank=2, oversample=2),
            subset=lk.subsets.all,
            hyper_tuner=None,
        )


def test_low_rank_of_a_zero_ggn_is_zero():
    """The first layer behind a zero last layer has J = 0, so G = 0 and every eigenvalue
    is zero (no Cholesky of a zero core matrix)."""

    model, _, _, x = _regression(8, hidden=6)

    with torch.no_grad():
        model[2].weight.zero_()

    first = {k: v.detach() for k, v in model.named_parameters() if k.startswith("0.")}
    caps = Capabilities(vjp=True, jvp=True)
    fit = core.fit_curvature(
        ModelFn.from_module(model), Gaussian(), first, lk.LowRankGGN(rank=3), capabilities=caps
    )
    stat = fit.init()

    for b in batches(x):
        stat = fit.update(stat, b)

    op = fit.finalize(stat)

    assert isinstance(op, core.Joint) and isinstance(op.op, core.LowRankPlusDiag)
    assert bool((op.op.evals == 0).all()) and op.op.factor.shape == (24, 3)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32], ids=str)
def test_low_rank_many_examples_rank_deficient(dtype):
    """N = 6000 examples on 3 distinct inputs: G has rank 3 and the sketch k = 10 columns.
    Round-off in the sum Y pushes some eigenvalues of the shifted core below the shift;
    they are clamped (Tropp et al. 2017), and the result is G up to that round-off.

    The tolerance is N eps ||G||_2, the worst-case relative error of a sum of N terms."""

    _, ctx, params, _ = _regression(3, dtype, hidden=4)
    pts = torch.randn(3, 3, generator=torch.Generator().manual_seed(1), dtype=dtype)
    x = pts.repeat(2000, 1)
    want = _ggn_reference(ctx, params, pts)

    assert ctx.layout.n_params == 21
    assert int(torch.linalg.matrix_rank(want)) == 3

    method = lk.LowRankGGN(5, oversample=5)
    op = _low_rank(method, params, ctx, [Batch(xb) for xb in x.chunk(3)])
    tol = 6000 * torch.finfo(dtype).eps * float(torch.linalg.matrix_norm(want, 2))

    assert bool((op.evals[3:] <= tol).all())

    torch.testing.assert_close(_dense_of(op), want, rtol=0, atol=tol)

    # With a prior: the posterior precision N G + I, and draws L z with L L^T = its inverse.
    prec = op.scaled(torch.tensor(6000.0, dtype=dtype)).add_isotropic(
        torch.tensor(1.0, dtype=dtype)
    )
    z = torch.randn(5, 21, generator=torch.Generator().manual_seed(2), dtype=dtype)

    assert bool(torch.isfinite(prec.logdet()))
    assert bool(torch.isfinite(prec.solve(z)).all())
    assert bool(torch.isfinite(prec.cov_sqrt_mv(z)).all())


# --- templates ------------------------------------------------------------------------


def _template_toy(dtype: torch.dtype):
    """A two-layer net with a bias-less last layer, a Gaussian likelihood and targets."""

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(3, 4), nn.Tanh(), nn.Linear(4, 2, bias=False)).to(dtype).eval()
    lik = lk.replace(Gaussian(), sigma=torch.as_tensor(torch.tensor(0.5, dtype=dtype)))
    x = torch.randn(12, 3, dtype=dtype)
    y = torch.randn(12, 2, dtype=dtype)
    params = {k: v.detach() for k, v in model.named_parameters()}
    fn = ModelFn.from_module(model)
    caps = core.probe(fn, lik, Batch(x[:4], y[:4]))
    ctx = FitContext(fn, lik, Layout.by_module(params), caps)

    return ctx, params, [Batch(x[:6], y[:6]), Batch(x[6:], y[6:])]


def _kfac():
    from laplacekit.kfac import KFAC

    return KFAC()


TEMPLATED = {
    "DiagGGN": DiagGGN,
    "DiagGGN-mc": lambda: DiagGGN(fisher="mc"),
    "DiagGGN-empirical": lambda: DiagGGN(fisher="empirical"),
    "DenseGGN": DenseGGN,
    "DenseGGN-joint": lambda: DenseGGN(joint=True),
    "DenseGGN-empirical": lambda: DenseGGN(fisher="empirical"),
    "DenseGGN-empirical-joint": lambda: DenseGGN(fisher="empirical", joint=True),
    "DenseHessian": DenseHessian,
    "DenseHessian-joint": lambda: DenseHessian(joint=True),
    "LowRankGGN": lambda: lk.LowRankGGN(3, oversample=2),
    "KFAC": _kfac,
}


def _signature(op):
    """Type and static fields of every node, and the shape and dtype of every leaf."""

    def leaf(t: Tensor):
        return (tuple(t.shape), t.dtype)

    return core.tree_map(leaf, op)


# Every method in float32; the other dtypes on representatives. The Nystrom sketch
# (LowRankGGN) runs in float32 or float64 only.
TEMPLATE_CASES = [(name, torch.float32) for name in TEMPLATED]
TEMPLATE_CASES += [("DiagGGN", torch.float64), ("KFAC", torch.float64)]
TEMPLATE_CASES += [
    ("DiagGGN", torch.bfloat16),
    ("DenseGGN-joint", torch.bfloat16),
    ("KFAC", torch.bfloat16),
]


@pytest.mark.parametrize(("name", "dtype"), TEMPLATE_CASES, ids=str)
def test_template_matches_finalize(name, dtype):
    """The template has finalize's structure (node types, blocks, static fields, leaf
    shapes and dtypes) and is the zero operator, without reading data."""

    ctx, params, bs = _template_toy(dtype)
    method = TEMPLATED[name]()

    assert isinstance(method, core.HasTemplate)

    template = method.template(params, ctx)
    result = method.finalize(fold(method, params, ctx, bs))

    assert type(template) is type(result)
    # tree_map raises on a different node type, static field, block key or arity.
    core.tree_map(lambda a, b: None, template, result)
    assert core.tree_leaves(_signature(template)) == core.tree_leaves(_signature(result))

    # The zero operator: every product is zero.
    sizes = {b: ctx.layout.size(b) for b in ctx.layout.blocks}
    stat = torch.promote_types(dtype, torch.float32)  # statistics accumulate in at least f32
    v = {b: torch.randn(n, dtype=stat) for b, n in sizes.items()}
    out = template.mv(v)

    for t in core.tree_leaves(out):
        assert bool((t == 0).all())


def test_kfac_template_on_no_params_raises_like_init():
    ctx, _, _ = _template_toy(torch.float64)
    empty = lk.replace(ctx, layout=Layout.by_module({}))

    with pytest.raises(core.CapabilityError, match="KFAC needs at least one parameter"):
        _kfac().init({}, empty)

    with pytest.raises(core.CapabilityError, match="KFAC needs at least one parameter"):
        _kfac().template({}, empty)


def test_kfac_template_keeps_the_kronecker_factors():
    ctx, params, _ = _template_toy(torch.float64)
    template = _kfac().template(params, ctx)

    for b, blk in template.blocks.items():
        assert isinstance(blk, core.KronEigenbasis)
        assert len(blk.factors) == 3
        assert all(bool((f == 0).all()) for f in blk.factors), b
        assert bool((blk.evals == 0).all())


def test_default_skips_kfac_for_a_block_the_outputs_do_not_reach():
    from laplacekit.kfac import KFAC

    params = {"fc.weight": torch.zeros(3, 2), "aux.weight": torch.zeros(1, 2)}
    hooked = {"fc": nn.Linear, "aux": nn.Linear}
    big = core.MAX_DENSE_EVENT + 1
    ones = dict.fromkeys(hooked, 1)
    caps = Capabilities(
        vjp=True,
        hooked_types=hooked,
        hooked_calls=ones,
        hooked_rows=ones,
        connected=frozenset({"fc.weight"}),
    )

    assert _chosen(params, caps) == {"fc": KFAC(), "aux": DiagGGN(fisher="mc")}

    caps = lk.replace(caps, vmap=True, event_size=big)

    assert _chosen(params, caps) == {"fc": KFAC(fisher="mc"), "aux": DenseGGN(fisher="mc")}

    # Not recorded: no refusal.
    unknown = lk.replace(caps, connected=None)

    assert _chosen(params, unknown)["aux"] == KFAC(fisher="mc")
    assert not KFAC.supports(None, caps, ["aux.weight"])
    assert KFAC.supports(None, caps, ["fc.weight"]) and KFAC.supports(None, unknown, ["aux.weight"])


def test_kfac_init_refuses_parameters_the_outputs_do_not_reach():
    from laplacekit.kfac import KFAC

    model = nn.Sequential(nn.Linear(3, 2))
    params = {k: v.detach() for k, v in model.named_parameters()}
    caps = Capabilities(vjp=True, hooked_types={"0": nn.Linear}, connected=frozenset())
    ctx = FitContext(
        ModelFn.from_module(model), Gaussian(sigma=1.0), Layout.by_module(params), caps
    )

    with pytest.raises(core.CapabilityError, match=r"(?s)'0\.weight'.*DiagGGN\(fisher='mc'\)"):
        KFAC().init(params, ctx)


# --- DiagGGN through hessiankit ------------------------------------------------------------


class _Mixed(nn.Module):
    """A root parameter and a Linear: the root block takes the autograd path."""

    def __init__(self) -> None:
        super().__init__()

        self.lin = nn.Linear(4, 3)
        self.shift = nn.Parameter(torch.randn(3))

    def forward(self, x: Tensor) -> Tensor:
        return self.lin(x) + self.shift


class _Norms(nn.Module):
    """Conv1d, GroupNorm and BatchNorm1d on `[N, C, L]`, LayerNorm and RMSNorm on `[N, L, C]`,
    with random affine weights and running statistics."""

    def __init__(self) -> None:
        super().__init__()

        self.conv = nn.Conv1d(2, 4, 3, padding=1)
        self.group = nn.GroupNorm(2, 4)
        self.batch = nn.BatchNorm1d(4)
        self.layer = nn.LayerNorm(4)
        self.rms = nn.RMSNorm(4)
        self.head = nn.Linear(20, 3)

        with torch.no_grad():
            for m in (self.group, self.batch, self.layer, self.rms):
                m.weight.normal_(1, 0.3)

                if getattr(m, "bias", None) is not None:
                    m.bias.normal_(0, 0.3)

            self.batch.running_mean.normal_()
            self.batch.running_var.uniform_(0.5, 2)

    def forward(self, x: Tensor) -> Tensor:
        h = torch.tanh(self.batch(self.group(self.conv(x))))
        h = self.rms(torch.tanh(self.layer(h.transpose(1, 2))))

        return self.head(h.flatten(1))


def _hooked_net(net: str):
    """A float64 model in eval mode, a Categorical, inputs and labels."""

    torch.manual_seed(0)

    if net == "mlp":
        model = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 3))
        x, y = torch.randn(12, 4), torch.randint(0, 3, (12,))
    elif net == "cnn":
        model = nn.Sequential(
            nn.Conv2d(2, 4, 3, padding=1),
            nn.Tanh(),
            nn.Conv2d(4, 4, 3, stride=2, groups=2),
            nn.Flatten(),
            nn.Linear(16, 3),
        )
        x, y = torch.randn(12, 2, 6, 6), torch.randint(0, 3, (12,))
    elif net == "norms":
        model = _Norms()
        x, y = torch.randn(12, 2, 5), torch.randint(0, 3, (12,))
    elif net == "seq":
        model = nn.Sequential(nn.Linear(4, 6), nn.Tanh(), nn.Linear(6, 3))
        x, y = torch.randn(12, 5, 4), torch.randint(0, 3, (12, 5))
    else:
        model = _Mixed()
        x, y = torch.randn(12, 4), torch.randint(0, 3, (12,))

    return model.double().eval(), Categorical(), x.double(), y


def _probed(model, lik, x, y, fn=None):
    """A fit context with the probe's capabilities, and the params."""

    params = {k: v.detach() for k, v in model.named_parameters()}
    fn = ModelFn.from_module(model) if fn is None else fn
    caps = core.probe(fn, lik, Batch(x, y), params=params)

    return FitContext(fn, lik, Layout.by_module(params), caps), params


def _split(x, y, k: int = 3, weights=None):
    n = x.shape[0] // k
    w = (lambda i: None) if weights is None else (lambda i: weights[i * n : (i + 1) * n])

    return [Batch(x[i * n : (i + 1) * n], y[i * n : (i + 1) * n], w(i)) for i in range(k)]


def _autograd(opts):
    """Today's implementation, which runs on every block."""

    if opts.get("fisher") == "empirical":
        return curvature._DiagEmpirical()

    return curvature._DiagJacobian(output_hessian="observed" if opts.get("observed") else "exact")


def _assert_same_diag(got, want):
    assert list(got.blocks) == list(want.blocks)

    for b in want.blocks:
        torch.testing.assert_close(
            got.blocks[b].diagonal(), want.blocks[b].diagonal(), rtol=1e-10, atol=1e-13
        )


@pytest.fixture
def hk_blocks(monkeypatch):
    """The blocks each hessiankit call computes, in call order."""

    import laplacekit._hessiankit as hk_adapter

    calls: list[tuple[str, ...]] = []
    run = hk_adapter.run

    def spy(*args, **kwargs):
        calls.append(tuple(kwargs["blocks"]))
        return run(*args, **kwargs)

    monkeypatch.setattr(hk_adapter, "run", spy)

    return calls


_HOOKED = {
    "mlp": ("0", "2"),
    "cnn": ("0", "2", "4"),
    "norms": ("conv", "group", "batch", "layer", "rms", "head"),
    "seq": ("0", "2"),
    "mixed": ("lin",),
}


@pytest.mark.parametrize("opts", [{}, {"observed": True}, {"fisher": "empirical"}])
@pytest.mark.parametrize("net", ["mlp", "cnn", "norms", "seq", "mixed"])
def test_hooked_diag_equals_autograd(opts, net, hk_blocks):
    model, lik, x, y = _hooked_net(net)
    ctx, params = _probed(model, lik, x, y)
    bs = _split(x, y)
    method = DiagGGN(**opts)

    got = method.finalize(fold(method, params, ctx, bs))
    want = _autograd(opts).finalize(fold(_autograd(opts), params, ctx, bs))

    assert set(hk_blocks) == {_HOOKED[net]}
    _assert_same_diag(got, want)


@pytest.mark.parametrize("net", ["mlp", "cnn", "norms", "seq"])
def test_hooked_diag_equals_the_dense_ggn(net, hk_blocks):
    model, lik, x, y = _hooked_net(net)
    ctx, params = _probed(model, lik, x, y)
    full, names = exact_ggn(ctx, params, x)
    op = DiagGGN().finalize(fold(DiagGGN(), params, ctx, _split(x, y)))

    assert set(hk_blocks) == {_HOOKED[net]}

    for b, s in block_slices(ctx, names).items():
        torch.testing.assert_close(op.blocks[b].diagonal(), full.diagonal()[s], rtol=1e-10, atol=0)


class _Twice(nn.Module):
    def __init__(self) -> None:
        super().__init__()

        self.lin = nn.Linear(4, 4)
        self.out = nn.Linear(4, 3)

    def forward(self, x: Tensor) -> Tensor:
        return self.out(torch.tanh(self.lin(torch.tanh(self.lin(x)))))


def test_hooked_diag_routes_by_probe(hk_blocks):
    """A Linear called twice, rows that aren't one per example, capabilities without the
    hooked fields (a 1.4 file) or no probe: those blocks take the autograd path."""

    torch.manual_seed(0)
    model = _Twice().double().eval()
    lik, x, y = Categorical(), torch.randn(12, 4, dtype=torch.float64), torch.randint(0, 3, (12,))
    ctx, params = _probed(model, lik, x, y)
    bs = _split(x, y)
    want = _autograd({}).finalize(fold(_autograd({}), params, ctx, bs))

    assert curvature._hooked_blocks(ctx) == ("out",)
    _assert_same_diag(DiagGGN().finalize(fold(DiagGGN(), params, ctx, bs)), want)
    assert set(hk_blocks) == {("out",)}

    old = lk.replace(ctx.caps, hooked_calls={}, hooked_ndim={}, hooked_positions={}, hooked_rows={})
    pairs = lk.replace(ctx.caps, hooked_rows={"lin": 2, "out": 2})
    unknown = lk.replace(ctx.caps, connected=None)

    for caps in (old, pairs, unknown, Capabilities(vjp=True, vmap=True)):
        c = dataclasses.replace(ctx, caps=caps)
        hk_blocks.clear()

        assert curvature._hooked_blocks(c) == ()
        _assert_same_diag(DiagGGN().finalize(fold(DiagGGN(), params, c, bs)), want)
        assert hk_blocks == []


class _LayerNorm2d(nn.LayerNorm):
    """A LayerNorm over the channels of `[N, C, H, W]`, as torchvision's ConvNeXt has."""

    def forward(self, x: Tensor) -> Tensor:
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


def test_hooked_diag_sends_a_norm_subclass_to_autograd(hk_blocks):
    """Only the exact new layer types are hooked; a subclass takes the autograd path."""

    torch.manual_seed(0)
    model = nn.Sequential(nn.Conv2d(2, 4, 3), _LayerNorm2d(4), nn.Flatten(), nn.Linear(16, 3))
    model = model.double().eval()
    lik, x = Categorical(), torch.randn(12, 2, 4, 4, dtype=torch.float64)
    y = torch.randint(0, 3, (12,))
    ctx, params = _probed(model, lik, x, y)
    bs = _split(x, y)

    assert ctx.caps.hooked == {"0", "3"}

    got = DiagGGN().finalize(fold(DiagGGN(), params, ctx, bs))
    want = _autograd({}).finalize(fold(_autograd({}), params, ctx, bs))

    assert set(hk_blocks) == {("0", "3")}
    _assert_same_diag(got, want)


class _Tokens(nn.Module):
    """Token ids `[N, T]` through an embedding, a per-token Linear, then a mean over tokens."""

    def __init__(self) -> None:
        super().__init__()

        self.emb = nn.Embedding(7, 4)
        self.lin = nn.Linear(4, 3)

    def forward(self, x: Tensor) -> Tensor:
        return self.lin(torch.tanh(self.emb(x))).mean(1)


def test_hooked_diag_sends_an_embedding_to_autograd(hk_blocks):
    """hessiankit has a rule for `nn.Embedding`, but it takes token ids, which the hooked
    diagonal's reduction doesn't: the embedding takes the autograd path, and KFAC skips it."""

    torch.manual_seed(0)
    model = _Tokens().double().eval()
    lik, x, y = Categorical(), torch.randint(0, 7, (12, 5)), torch.randint(0, 3, (12,))
    ctx, params = _probed(model, lik, x, y)
    bs = _split(x, y)

    assert ctx.caps.hooked == {"lin"}

    op = DiagGGN().finalize(fold(DiagGGN(), params, ctx, bs))
    full, names = exact_ggn(ctx, params, x)

    assert set(hk_blocks) == {("lin",)}

    for b, s in block_slices(ctx, names).items():
        torch.testing.assert_close(op.blocks[b].diagonal(), full.diagonal()[s], rtol=1e-10, atol=0)

    caps = lk.replace(ctx.caps, vjp=False)
    picked = lk.curvature.default(params, caps, likelihood=lik).by_block(["emb", "lin"])

    assert picked["lin"] == lk.KFAC()
    assert not isinstance(picked["emb"], lk.KFAC)

    with pytest.raises(lk.CapabilityError):
        lk.KFAC().init(params, ctx)


def test_hooked_diag_skips_tied_and_partial_blocks():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 4), nn.Tanh(), nn.Linear(4, 4), nn.Tanh(), nn.Linear(4, 3))
    model[2].weight = model[0].weight
    model = model.double().eval()
    x, y = torch.randn(12, 4, dtype=torch.float64), torch.randint(0, 3, (12,))
    fn = ModelFn.from_module(model)
    params = {k: v.detach() for k, v in model.named_parameters()}
    caps = core.probe(fn, Categorical(), Batch(x, y), params=params)
    ctx = FitContext(fn, Categorical(), Layout.by_module(params), caps)

    # "0.weight" is tied to "2.weight"; block "2" holds only its bias.
    assert "0.weight" in caps.tied and list(ctx.layout.blocks["2"]) == ["2.bias"]
    assert curvature._hooked_blocks(ctx) == ("4",)
    _assert_same_diag(
        DiagGGN().finalize(fold(DiagGGN(), params, ctx, _split(x, y))),
        _autograd({}).finalize(fold(_autograd({}), params, ctx, _split(x, y))),
    )

    # A block without its weight in the subset.
    bias_only = {"4.bias": params["4.bias"], "0.weight": params["0.weight"]}
    c = FitContext(fn, Categorical(), Layout.by_module(bias_only), caps)

    assert curvature._hooked_blocks(c) == ()


def test_hooked_diag_weights_and_masks(hk_blocks):
    """Weighted batches with void labels, on sequence logits and on a segmentation head
    behind a strided convolution, equal the autograd path."""

    torch.manual_seed(0)
    seq = nn.Sequential(nn.Linear(4, 6), nn.Tanh(), nn.Linear(6, 3)).double().eval()
    xs, ys = torch.randn(12, 5, 4, dtype=torch.float64), torch.randint(0, 3, (12, 5))
    ys[0, 1] = ys[3, :] = ys[7, 4] = -100

    seg = nn.Sequential(nn.Conv2d(2, 4, 3, stride=2, padding=1), nn.Tanh(), nn.Conv2d(4, 3, 1))
    seg = seg.double().eval()
    xg, yg = torch.randn(12, 2, 6, 6, dtype=torch.float64), torch.randint(0, 3, (12, 3, 3))
    yg[1, 0, 2] = yg[4] = yg[9, 1, :] = 255

    cases = [
        (seq, Categorical(ignore_index=-100), xs, ys),
        (seg, Categorical(class_dim=1, ignore_index=255), xg, yg),
    ]
    weights = torch.rand(12, dtype=torch.float64) + 0.5

    for model, lik, x, y in cases:
        ctx, params = _probed(model, lik, x, y)
        bs = _split(x, y, weights=weights)

        for opts in ({}, {"observed": True}, {"fisher": "empirical"}):
            hk_blocks.clear()
            method = DiagGGN(**opts)
            got = fold(method, params, ctx, bs)
            want = fold(_autograd(opts), params, ctx, bs)

            assert hk_blocks and torch.equal(got.weight, want.weight)
            _assert_same_diag(method.finalize(got), _autograd(opts).finalize(want))


def test_hooked_functional_reuse_raises():
    """A weight also used outside its layer's call: hessiankit's check names the layer."""

    class Reuse(nn.Module):
        def __init__(self) -> None:
            super().__init__()

            self.lin = nn.Linear(4, 3)

        def forward(self, x: Tensor) -> Tensor:
            return self.lin(x) + x @ self.lin.weight.T

    torch.manual_seed(0)
    model = Reuse().double().eval()
    x, y = torch.randn(12, 4, dtype=torch.float64), torch.randint(0, 3, (12,))
    ctx, params = _probed(model, Categorical(), x, y)

    with pytest.raises(lk.CapabilityError, match=r"DiagGGN: lin\.weight: .*outside lin's call"):
        fold(DiagGGN(), params, ctx, _split(x, y))


def test_modelfn_transform_included_diag(hk_blocks):
    """A transform in the `ModelFn`'s forward is part of the model hessiankit sees."""

    model, lik, x, y = _hooked_net("mlp")

    def scaled(p, xb):
        return 2.0 * torch.func.functional_call(model, p, (xb,)) - 1.0

    ctx, params = _probed(model, lik, x, y, fn=ModelFn(scaled, model))
    full, names = exact_ggn(ctx, params, x)
    op = DiagGGN().finalize(fold(DiagGGN(), params, ctx, _split(x, y)))

    assert set(hk_blocks) == {("0", "2")}

    for b, s in block_slices(ctx, names).items():
        torch.testing.assert_close(op.blocks[b].diagonal(), full.diagonal()[s], rtol=1e-10, atol=0)


def test_hooked_diag_at_params_other_than_the_module_s():
    """The fit's params, not the module's own, for hooked and autograd blocks alike."""

    model, lik, x, y = _hooked_net("mixed")
    ctx, params = _probed(model, lik, x, y)
    moved = {k: v + 0.3 for k, v in params.items()}
    bs = _split(x, y)

    got = DiagGGN().finalize(fold(DiagGGN(), moved, ctx, bs))
    want = _autograd({}).finalize(fold(_autograd({}), moved, ctx, bs))

    _assert_same_diag(got, want)


def test_hooked_diag_is_differentiable_by_hand():
    """D8: a by-hand fit is differentiable in the params, as the autograd path is."""

    model, lik, x, y = _hooked_net("mlp")
    ctx, params = _probed(model, lik, x, y)
    bs = _split(x, y)

    def grads(method):
        p = {k: v.clone().requires_grad_() for k, v in params.items()}
        stat = fold(method, p, ctx, bs)
        total = sum((v * torch.arange(v.numel(), dtype=v.dtype)).sum() for v in stat.sum.values())

        return torch.autograd.grad(total, list(p.values()))

    for g, w in zip(grads(DiagGGN()), grads(_autograd({})), strict=True):
        torch.testing.assert_close(g, w, rtol=1e-9, atol=1e-12)


class _RoutedPair(nn.Module):
    """Two experts: an example with a positive first input goes to `a`, the others to `b`."""

    def __init__(self) -> None:
        super().__init__()

        self.a = nn.Linear(4, 3)
        self.b = nn.Linear(4, 3)

    def forward(self, x: Tensor) -> Tensor:
        out = x.new_zeros(x.shape[0], 3)
        to_a = x[:, 0] > 0

        if to_a.any():
            out = out.index_put((to_a.nonzero().squeeze(-1),), self.a(x[to_a]))

        if (~to_a).any():
            out = out.index_put(((~to_a).nonzero().squeeze(-1),), self.b(x[~to_a]))

        return out


def test_hooked_diag_hooks_nothing_when_a_fitted_layer_never_ran(hk_blocks):
    """`b` never ran on the probe's examples: the model routes, so every block takes the
    autograd path, with the same numbers."""

    torch.manual_seed(0)
    model = _RoutedPair().double().eval()
    x, y = torch.randn(12, 4, dtype=torch.float64), torch.randint(0, 3, (12,))
    x[:2, 0] = 1.0
    ctx, params = _probed(model, Categorical(), x[:2], y[:2])
    bs = _split(x, y)
    opts = {"fisher": "empirical"}

    assert "b" not in ctx.caps.module_order

    got = DiagGGN(**opts).finalize(fold(DiagGGN(**opts), params, ctx, bs))
    want = _autograd(opts).finalize(fold(_autograd(opts), params, ctx, bs))

    assert not hk_blocks
    _assert_same_diag(got, want)


class _Scaled(nn.Module):
    """`s * lin(x)`: the Linear's diagonal depends on the scalar `s`."""

    def __init__(self) -> None:
        super().__init__()

        self.lin = nn.Linear(4, 3)
        self.s = nn.Parameter(torch.tensor(1.5))

    def forward(self, x: Tensor) -> Tensor:
        return self.s * self.lin(x)


def test_hooked_diag_is_differentiable_in_a_param_of_another_block(hk_blocks):
    """D8: the hooked block's diagonal keeps its graph to a fitted param outside the
    block, even when the block's own params don't require grad."""

    torch.manual_seed(0)
    model = _Scaled().double().eval()
    lik = Categorical()
    x, y = torch.randn(12, 4, dtype=torch.float64), torch.randint(0, 3, (12,))
    ctx, params = _probed(model, lik, x, y)
    bs = _split(x, y)

    def grad_in_s(method):
        p = dict(params)
        p["s"] = params["s"].clone().requires_grad_()
        stat = fold(method, p, ctx, bs)

        return torch.autograd.grad(stat.sum["lin"].sum(), p["s"])[0]

    got = grad_in_s(DiagGGN())

    assert ("lin",) in hk_blocks
    torch.testing.assert_close(got, grad_in_s(_autograd({})), rtol=1e-9, atol=1e-12)


class _Squeezed(nn.Module):
    """A Linear to one output, squeezed: the outputs are `[N]`."""

    def __init__(self) -> None:
        super().__init__()

        self.lin = nn.Linear(4, 1)

    def forward(self, x: Tensor) -> Tensor:
        return self.lin(x).squeeze(-1)


@pytest.mark.parametrize("opts", [{}, {"observed": True}, {"fisher": "empirical"}])
def test_hooked_diag_on_outputs_of_one_entry_per_example(opts, hk_blocks):
    torch.manual_seed(0)
    model = _Squeezed().double().eval()
    lik = lk.replace(Gaussian(), sigma=torch.tensor(0.5, dtype=torch.float64))
    x, y = torch.randn(12, 4, dtype=torch.float64), torch.randn(12, dtype=torch.float64)
    ctx, params = _probed(model, lik, x, y)
    bs = _split(x, y)
    method = DiagGGN(**opts)

    got = method.finalize(fold(method, params, ctx, bs))
    want = _autograd(opts).finalize(fold(_autograd(opts), params, ctx, bs))

    assert ("lin",) in hk_blocks
    _assert_same_diag(got, want)


def test_hooked_empirical_diag_of_a_batch_whose_log_prob_skips_the_outputs(hk_blocks):
    """A `from_log_prob` callback that skips the outputs on a batch has a zero score
    there, as on the autograd path."""

    from laplacekit.likelihoods import from_log_prob

    def lp(f: Tensor, y: Tensor) -> Tensor:
        return (f * y).sum(-1) if bool(y.any()) else y.sum(-1)

    lik = from_log_prob(lp)
    model, _, x, _ = _hooked_net("mlp")
    y = torch.randn(12, 3, dtype=torch.float64)
    y[8:] = 0
    ctx, params = _probed(model, lik, x, y)
    bs = _split(x, y)
    method = DiagGGN(fisher="empirical")

    got = method.finalize(fold(method, params, ctx, bs))
    want = _autograd({"fisher": "empirical"}).finalize(
        fold(_autograd({"fisher": "empirical"}), params, ctx, bs)
    )

    assert hk_blocks
    _assert_same_diag(got, want)


class _Unsqueezed(nn.Module):
    """A Linear on `[1, N, D]`: its dim 0 is fixed at 1, whatever the batch."""

    def __init__(self) -> None:
        super().__init__()

        self.lin = nn.Linear(4, 3)

    def forward(self, x: Tensor) -> Tensor:
        return self.lin(x.unsqueeze(0)).squeeze(0)


def test_hooked_diag_probed_on_one_example_refuses_a_fixed_dim_0():
    """A one-example probe can't tell `[1, N, D]` from `[N, 1, D]`. On a larger batch,
    hessiankit sees 1 row for N examples and the fit raises, naming the layer."""

    torch.manual_seed(0)
    model = _Unsqueezed().double().eval()
    lik = Categorical()
    x, y = torch.randn(12, 4, dtype=torch.float64), torch.randint(0, 3, (12,))
    ctx, params = _probed(model, lik, x[:1], y[:1])

    with pytest.raises(lk.CapabilityError, match=r"DiagGGN: lin"):
        fold(DiagGGN(), params, ctx, _split(x, y))


def _masked_seq():
    model, _, x, y = _hooked_net("seq")
    y = y.clone()
    y[0, 1] = y[3, :] = y[7, 4] = -100

    return model, Categorical(ignore_index=-100), x, y


@pytest.mark.parametrize("opts", [{}, {"observed": True}, {"fisher": "empirical"}])
@pytest.mark.parametrize("case", ["seq", "masked"])
def test_hooked_diag_is_differentiable_on_positions(opts, case):
    """D8 on sequence logits, masked or not: finite gradients equal to the autograd path's.

    The observed Hessian of several positions has repeated (zero) eigenvalues, so its
    factors must not come from an eigendecomposition."""

    model, lik, x, y = _hooked_net("seq") if case == "seq" else _masked_seq()
    ctx, params = _probed(model, lik, x, y)
    bs = _split(x, y)

    def grads(method):
        p = {k: v.clone().requires_grad_() for k, v in params.items()}
        stat = fold(method, p, ctx, bs)
        total = sum((v * torch.arange(v.numel(), dtype=v.dtype)).sum() for v in stat.sum.values())

        return torch.autograd.grad(total, list(p.values()))

    for g, w in zip(grads(DiagGGN(**opts)), grads(_autograd(opts)), strict=True):
        assert torch.isfinite(g).all()
        torch.testing.assert_close(g, w, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("observed", [False, True])
def test_hooked_diag_float32_matches_autograd(observed):
    model, lik, x, y = _masked_seq()
    model = model.float()
    x = x.float()
    ctx, params = _probed(model, lik, x, y)
    bs = _split(x, y)
    opts = {"observed": observed}

    got = DiagGGN(**opts).finalize(fold(DiagGGN(**opts), params, ctx, bs))
    want = _autograd(opts).finalize(fold(_autograd(opts), params, ctx, bs))

    for b in want.blocks:
        torch.testing.assert_close(
            got.blocks[b].diagonal(), want.blocks[b].diagonal(), rtol=1e-5, atol=1e-7
        )


@pytest.mark.parametrize("opts", [{}, {"observed": True}])
def test_hooked_diag_chunks_the_output_factors(opts, hk_blocks):
    """The factors are bounded in bytes: `chunk_bytes` sets how many output entries go
    into each hessiankit run, and the chunks add up to the unchunked diagonal."""

    model, lik, x, y = _masked_seq()
    ctx, params = _probed(model, lik, x, y)
    batch = _split(x, y, k=1)
    fisher = "empirical" if opts.get("fisher") else "exact"
    observed = bool(opts.get("observed"))
    whole = curvature._DiagSplit(fisher=fisher, observed=observed)

    want = whole.finalize(fold(whole, params, ctx, batch))
    assert len(hk_blocks) == 1

    # One output entry (5 positions x 3 classes = 15 per example) is 12 x 15 float64
    # numbers per factor; exact has one factor per entry, observed two.
    per_entry = (2 if observed else 1) * 12 * 15 * 8

    for entries, runs in ((1, 15), (4, 4), (15, 1), (100, 1)):
        hk_blocks.clear()
        method = curvature._DiagSplit(
            fisher=fisher, observed=observed, chunk_bytes=entries * per_entry
        )
        _assert_same_diag(method.finalize(fold(method, params, ctx, batch)), want)

        assert len(hk_blocks) == runs

    # Below one entry's bytes, each run still takes one entry.
    hk_blocks.clear()
    tiny = curvature._DiagSplit(fisher=fisher, observed=observed, chunk_bytes=1)
    _assert_same_diag(tiny.finalize(fold(tiny, params, ctx, batch)), want)
    assert len(hk_blocks) == 15


@pytest.mark.parametrize("sigma", [1e-12, 1e12])
def test_hooked_observed_diag_at_extreme_scales_in_float32(sigma, hk_blocks):
    """The signed factors are scaled without squaring H e_c, which would overflow or
    underflow in float32 here; they match the float64 autograd path."""

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 6), nn.Tanh(), nn.Linear(6, 3)).double().eval()
    x, y = torch.randn(12, 4, dtype=torch.float64), torch.randn(12, 3, dtype=torch.float64)
    lik = Gaussian(sigma=sigma)

    ctx, params = _probed(model, lik, x, y)
    ref = _autograd({"observed": True})
    want = torch.cat(list(fold(ref, params, ctx, _split(x, y, k=1)).sum.values()))

    model = model.float()
    ctx, params = _probed(model, lik, x.float(), y.float())
    method = DiagGGN(observed=True)
    got = torch.cat(list(fold(method, params, ctx, _split(x.float(), y.float(), k=1)).sum.values()))

    assert hk_blocks and torch.isfinite(got).all()
    assert float((got.double() - want).abs().max() / want.abs().max()) < 1e-5


# --- DiagGGN(fisher="mc") through hessiankit ------------------------------------------------


def _mc_by_hand(model, x, y, weights, generator, mc_samples, ignore_index=None):
    r"""$\sum_n w_n \frac{1}{S} \sum_s g_{ns}^2$ per parameter, for a Categorical on the last
    axis, with `torch.func`.

    The draws follow `_DiagSplit`'s documented order: a generator spawned from the batch's,
    then one `sample` call per draw on the batch's outputs. Masked positions (labels equal
    to `ignore_index`) drop out of the log-likelihood by hand.
    """

    params = {k: v.detach() for k, v in model.named_parameters()}
    f = torch.func.functional_call(model, params, (x,))
    draws = core.spawn_generator(generator, device=x.device)
    ys = [core.sample(Categorical(), f, generator=draws) for _ in range(mc_samples)]
    keep = torch.ones(y.shape, dtype=x.dtype) if ignore_index is None else (y != ignore_index)
    keep = keep.to(x.dtype)

    def lp(p, xi, yi, ki):
        logits = torch.func.functional_call(model, p, (xi.unsqueeze(0),)).squeeze(0)
        picked = torch.log_softmax(logits, -1).gather(-1, yi.unsqueeze(-1)).squeeze(-1)

        return (picked * ki).sum()

    w = torch.ones(x.shape[0], dtype=x.dtype) if weights is None else weights
    out = {k: torch.zeros_like(v) for k, v in params.items()}

    for yd in ys:
        g = vmap(torch.func.grad(lp), in_dims=(None, 0, 0, 0))(params, x, yd, keep)

        for k in out:
            wk = w.reshape(-1, *[1] * (g[k].ndim - 1))
            out[k] = out[k] + (wk * g[k] ** 2).sum(0) / mc_samples

    return out


def _flat_sums(ctx, per_param):
    return {b: ctx.layout.flatten(per_param, b) for b in ctx.layout.blocks}


@pytest.mark.parametrize("mc_samples", [1, 3])
@pytest.mark.parametrize("net", ["mlp", "seq", "masked"])
def test_hooked_mc_diag_is_per_example_squares(net, mc_samples, hk_blocks):
    """For a given generator, the hooked MC diagonal is the weighted sum of the squared
    per-example score gradients at the drawn targets, to round-off. One example weighs 0,
    and with "masked" some positions and a whole example are void."""

    model, lik, x, y = _masked_seq() if net == "masked" else _hooked_net(net)
    ignore = -100 if net == "masked" else None
    ctx, params = _probed(model, lik, x, y)
    weights = torch.rand(12, dtype=torch.float64) + 0.5
    weights[5] = 0
    bs = _split(x, y, weights=weights)
    method = DiagGGN(fisher="mc", mc_samples=mc_samples)

    got = fold(method, params, ctx, bs)

    assert set(hk_blocks) == {("0", "2")}

    want = {b: torch.zeros_like(s) for b, s in got.sum.items()}

    for i, b in enumerate(bs):
        ref = _mc_by_hand(model, b.inputs, b.targets, b.weights, _gen(i), mc_samples, ignore)

        for k, v in _flat_sums(ctx, ref).items():
            want[k] = want[k] + v

    for b in want:
        torch.testing.assert_close(got.sum[b], want[b], rtol=1e-10, atol=1e-14)

    torch.testing.assert_close(got.weight, weights.sum())


def test_hooked_mc_diag_converges_to_the_exact_diagonal(hk_blocks):
    """The MC Fisher's expectation is the GGN. With N S = 12 * 4000 draws of per-example
    squares, the relative error of each entry is a few percent at most."""

    model, lik, x, y = _hooked_net("mlp")
    ctx, params = _probed(model, lik, x, y)
    full, names = exact_ggn(ctx, params, x)
    method = DiagGGN(fisher="mc", mc_samples=4000)

    op = method.finalize(fold(method, params, ctx, [Batch(x, y)]))

    assert set(hk_blocks) == {("0", "2")}

    for b, s in block_slices(ctx, names).items():
        got, want = op.blocks[b].diagonal(), full.diagonal()[s]
        m = want > 1e-3

        assert ((got[m] - want[m]).abs() / want[m]).max() < 0.1


def test_hooked_mc_diag_is_less_noisy_than_summed_squares():
    """At S = 1, per-example squares are much closer to the exact diagonal than the square
    of the batch-summed gradient, averaged over seeds."""

    model, lik, x, y = _hooked_net("mlp")
    ctx, params = _probed(model, lik, x, y)
    full, names = exact_ggn(ctx, params, x)
    want = full.diagonal()

    def error(method):
        errs = []

        for seed in range(20):
            stat = method.update(method.init(params, ctx), params, Batch(x, y), _gen(seed), ctx)
            got = torch.cat([stat.sum[b] for b in ctx.layout.blocks]) / 12
            errs.append((got - want).norm() / want.norm())

        return torch.stack(errs).mean()

    assert error(DiagGGN(fisher="mc")) < 0.6 * error(curvature._DiagSampled())


def test_hooked_mc_diag_routes_other_blocks_to_the_sampled_path(hk_blocks):
    """On a root parameter, the numbers are `_DiagSampled`'s, seed for seed."""

    model, lik, x, y = _hooked_net("mixed")
    ctx, params = _probed(model, lik, x, y)
    bs = _split(x, y)
    method = DiagGGN(fisher="mc", mc_samples=2)
    old = curvature._DiagSampled(mc_samples=2)

    got = fold(method, params, ctx, bs)
    want = fold(old, params, ctx, bs)

    assert set(hk_blocks) == {("lin",)}
    torch.testing.assert_close(got.sum["<root>"], want.sum["<root>"], rtol=0, atol=0)
    assert torch.isfinite(got.sum["lin"]).all() and (got.sum["lin"] > 0).any()
    assert not torch.equal(got.sum["lin"], want.sum["lin"])


def test_hooked_mc_diag_is_deterministic_given_the_generator():
    model, lik, x, y = _hooked_net("seq")
    ctx, params = _probed(model, lik, x, y)
    method = DiagGGN(fisher="mc", mc_samples=2)

    def run(seed):
        return method.update(method.init(params, ctx), params, Batch(x, y), _gen(seed), ctx)

    a, b, c = run(7), run(7), run(8)

    for k in a.sum:
        assert torch.equal(a.sum[k], b.sum[k])

    assert any(not torch.equal(a.sum[k], c.sum[k]) for k in a.sum)


def test_hooked_mc_diag_chunks_the_draws(hk_blocks):
    """`chunk_bytes` bounds the draws per hessiankit run; the chunks add up to the whole."""

    model, lik, x, y = _masked_seq()
    ctx, params = _probed(model, lik, x, y)
    batch = _split(x, y, k=1)
    whole = curvature._DiagSplit(fisher="mc", mc_samples=5)

    want = whole.finalize(fold(whole, params, ctx, batch))
    assert len(hk_blocks) == 1

    # One draw's factor is 12 x 5 x 3 float64 numbers.
    per_draw = 12 * 15 * 8

    for draws, runs in ((1, 5), (2, 3), (5, 1)):
        hk_blocks.clear()
        method = curvature._DiagSplit(fisher="mc", mc_samples=5, chunk_bytes=draws * per_draw)
        _assert_same_diag(method.finalize(fold(method, params, ctx, batch)), want)

        assert len(hk_blocks) == runs


@pytest.mark.parametrize("net", ["mlp", "mixed"])
def test_hooked_mc_diag_detaches_the_params(net):
    """As the sampled path promises, no gradient flows back to the params."""

    model, lik, x, y = _hooked_net(net)
    ctx, params = _probed(model, lik, x, y)
    p = {k: v.clone().requires_grad_() for k, v in params.items()}

    stat = fold(DiagGGN(fisher="mc"), p, ctx, _split(x, y))

    assert all(not s.requires_grad for s in stat.sum.values())
    assert not stat.weight.requires_grad
