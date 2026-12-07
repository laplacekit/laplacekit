"""Masked likelihoods: padded positions change neither the curvature nor the data fit."""

import pytest
import torch
from torch import Tensor, nn
from torch.func import hessian, jacrev, vmap

import laplacekit.core as core
from laplacekit.core import (
    Batch,
    Capabilities,
    CapabilityError,
    FitContext,
    Layout,
    MaskedOutputHessian,
    ModelFn,
    StructureError,
    fit_curvature,
)
from laplacekit.core.likelihoods import DenseOutputHessian
from laplacekit.curvature import DenseGGN, DenseHessian, DiagGGN, LowRankGGN, default
from laplacekit.likelihoods import Categorical, Gaussian

N, C, D = 6, 3, 3


class PerPosition(nn.Module):
    """An MLP applied to each position: x [N, T, D] -> logits [N, T, C]. The mask is data."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(D, 8), nn.Tanh(), nn.Linear(8, C))

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        del mask
        return self.net(x)


def _mask_fn(f, inputs):
    return inputs["mask"]


MASKED = Categorical(mask_fn=_mask_fn)


def _model() -> tuple[ModelFn, dict[str, Tensor]]:
    torch.manual_seed(0)
    module = PerPosition().double()
    params = {k: v.detach() for k, v in module.named_parameters()}

    return ModelFn.from_module(module), params


def _data(t: int, seed: int = 1) -> tuple[Tensor, Tensor, Tensor]:
    """Inputs, targets and a right-padding mask with lengths between 1 and t."""

    g = torch.Generator().manual_seed(seed)
    x = torch.randn(N, t, D, generator=g, dtype=torch.float64)
    y = torch.randint(0, C, (N, t), generator=g)
    lengths = torch.randint(1, t + 1, (N,), generator=g)
    mask = torch.arange(t).unsqueeze(0) < lengths.unsqueeze(1)

    return x, y, mask


def _batch(x: Tensor, y: Tensor, mask: Tensor) -> Batch:
    return Batch({"x": x, "mask": mask}, y)


def _run(method, batch: Batch, lik=MASKED):
    fn, params = _model()
    fit = fit_curvature(fn, lik, params, method, generator=torch.Generator().manual_seed(3))
    stat = fit.update(fit.init(), batch)

    return stat.curvature.sum, stat.data_fit


def _garbage_at_padding(x: Tensor, y: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
    g = torch.Generator().manual_seed(7)
    x2 = torch.where(mask.unsqueeze(-1), x, 5 * torch.randn(x.shape, generator=g, dtype=x.dtype))
    y2 = torch.where(mask, y, torch.randint(0, C, y.shape, generator=g))

    return x2, y2


METHODS = [
    DiagGGN(),
    DenseGGN(),
    DiagGGN(fisher="mc"),
    DiagGGN(observed=True),
    DenseGGN(observed=True),
]


@pytest.mark.parametrize("method", METHODS, ids=repr)
def test_padding_changes_nothing(method):
    x, y, mask = _data(5)
    x2, y2 = _garbage_at_padding(x, y, mask)

    assert not torch.equal(x, x2) and not torch.equal(y, y2)

    s1, ll1 = _run(method, _batch(x, y, mask))
    s2, ll2 = _run(method, _batch(x2, y2, mask))

    for b in s1:
        assert torch.equal(s1[b], s2[b]), b

    assert torch.equal(ll1, ll2)

    # Without the mask, the garbage shows.
    u1, _ = _run(method, _batch(x, y, mask), Categorical())
    u2, _ = _run(method, _batch(x2, y2, mask), Categorical())

    assert not all(torch.equal(u1[b], u2[b]) for b in u1)


@pytest.mark.parametrize("method", [DiagGGN(), DenseGGN()], ids=repr)
def test_padding_from_3_to_5_matches_unpadded(method):
    x, y, mask = _data(3)
    g = torch.Generator().manual_seed(9)
    x5 = torch.cat([x, torch.randn(N, 2, D, generator=g, dtype=x.dtype)], dim=1)
    y5 = torch.cat([y, torch.randint(0, C, (N, 2), generator=g)], dim=1)
    mask5 = torch.cat([mask, torch.zeros(N, 2, dtype=torch.bool)], dim=1)

    s3, ll3 = _run(method, _batch(x, y, mask))
    s5, ll5 = _run(method, _batch(x5, y5, mask5))

    for b in s3:
        torch.testing.assert_close(s3[b], s5[b], atol=1e-6, rtol=1e-6)

    torch.testing.assert_close(ll3, ll5, atol=1e-6, rtol=1e-6)


def _reference_ggn(fn: ModelFn, params, x: Tensor, mask: Tensor) -> tuple[Tensor, list[str]]:
    """sum over unmasked (n, t) of J_ntᵀ (diag p - p pᵀ) J_nt, flat over all params."""

    names = list(params)
    total = torch.zeros(())

    for n in range(x.shape[0]):
        for t in range(x.shape[1]):
            if not bool(mask[n, t]):
                continue

            xi = {"x": x[n, t].reshape(1, 1, D), "mask": mask[n, t].reshape(1, 1)}

            def f(p, xi=xi):
                return fn(p, xi).reshape(-1)

            jac = jacrev(f)(params)
            j = torch.cat([jac[k].reshape(C, -1) for k in names], dim=1)
            p = torch.softmax(f(params), -1)
            h = torch.diag(p) - torch.outer(p, p)
            total = total + j.T @ h @ j

    return total, names


def test_masked_ggn_matches_reference():
    fn, params = _model()
    x, y, mask = _data(4)
    ref, names = _reference_ggn(fn, params, x, mask)
    dense, _ = _run(DenseGGN(), _batch(x, y, mask))
    diag, _ = _run(DiagGGN(), _batch(x, y, mask))
    layout = Layout.by_module(params)
    off = 0

    for b in layout.blocks:
        size = layout.size(b)
        block = ref[off : off + size, off : off + size]
        torch.testing.assert_close(dense[b], block)
        torch.testing.assert_close(diag[b], block.diagonal())
        off += size


def test_masked_hessian_sqrt():
    torch.manual_seed(0)
    t = 4
    f = torch.randn(N, t, C, dtype=torch.float64)
    mask = torch.rand(N, t) < 0.6
    hess = core.output_hessian(
        MASKED, f, generator=torch.Generator().manual_seed(0), inputs={"mask": mask}
    )

    assert isinstance(hess, MaskedOutputHessian)

    # Independent reference: autograd Hessian of -log softmax, masked by hand.
    y = torch.randint(0, C, (N, t))

    def nll(fi, yi):
        return -torch.log_softmax(fi, -1).gather(-1, yi.unsqueeze(-1)).sum()

    e = t * C
    h = vmap(lambda fi, yi: hessian(nll)(fi, yi).reshape(e, e))(f, y)
    m = mask.unsqueeze(-1).expand(N, t, C).reshape(N, e).to(f.dtype)
    mhm = m.unsqueeze(2) * h * m.unsqueeze(1)

    basis = torch.eye(e, dtype=f.dtype).reshape(e, 1, t, C).expand(e, N, t, C)
    a = torch.stack([hess.sqrt_mv(basis[i]).reshape(N, e) for i in range(e)], dim=2)
    hv = torch.stack([hess.mv(basis[i]).reshape(N, e) for i in range(e)], dim=2)

    torch.testing.assert_close(a @ a.mT, mhm)
    torch.testing.assert_close(hv, mhm)
    torch.testing.assert_close(hess.dense(), mhm)
    torch.testing.assert_close(hess.diagonal().reshape(N, e), mhm.diagonal(dim1=1, dim2=2))


def test_masked_mc_and_observed_hessians():
    torch.manual_seed(0)
    f = torch.randn(N, 2, C, dtype=torch.float64)
    mask = torch.tensor([[True, False]] * N)
    inputs = {"mask": mask}
    y = torch.randint(0, C, (N, 2))
    e = 2 * C
    m = mask.unsqueeze(-1).expand(N, 2, C).reshape(N, e).to(f.dtype)

    class Plain:
        """Categorical without a closed form, so the MC Fisher is used."""

        def log_prob(self, f, y):
            return MASKED.log_prob(f, y)

        def distribution(self, f):
            return MASKED.distribution(f)

        def mask(self, f, inputs):
            return inputs["mask"]

    mc = core.output_hessian(
        Plain(), f, generator=torch.Generator().manual_seed(0), inputs=inputs, mc_samples=4
    )
    inner = core.output_hessian(
        Plain(), f, generator=torch.Generator().manual_seed(0), mc_samples=4
    ).dense()
    torch.testing.assert_close(mc.dense(), m.unsqueeze(2) * inner * m.unsqueeze(1))

    obs = core.observed_output_hessian(MASKED, f, y, inputs=inputs)
    inner = core.observed_output_hessian(MASKED, f, y).dense()
    torch.testing.assert_close(obs.dense(), m.unsqueeze(2) * inner * m.unsqueeze(1))


def test_log_prob_zeroes_masked_positions():
    torch.manual_seed(0)
    f = torch.randn(N, 4, C)
    y = torch.randint(0, C, (N, 4))
    mask = torch.rand(N, 4) < 0.5
    ref = (torch.log_softmax(f, -1).gather(-1, y.unsqueeze(-1)).squeeze(-1) * mask).sum(1)

    torch.testing.assert_close(core.log_prob(MASKED, f, y, inputs={"mask": mask}), ref)
    # Without inputs there is no mask.
    torch.testing.assert_close(core.log_prob(MASKED, f, y), core.log_prob(Categorical(), f, y))


def test_mask_none_means_every_position():
    lik = Categorical(mask_fn=lambda f, inputs: None)
    f = torch.randn(N, 4, C)
    y = torch.randint(0, C, (N, 4))
    hess = core.output_hessian(lik, f, generator=torch.Generator().manual_seed(0), inputs={})

    assert not isinstance(hess, MaskedOutputHessian)
    torch.testing.assert_close(
        core.log_prob(lik, f, y, inputs={}), core.log_prob(Categorical(), f, y)
    )


def test_mask_shape_mismatch_raises():
    f = torch.randn(N, 4, C)
    y = torch.randint(0, C, (N, 4))

    with pytest.raises(StructureError, match="mask"):
        core.log_prob(MASKED, f, y, inputs={"mask": torch.ones(N, 3, dtype=torch.bool)})

    with pytest.raises(StructureError, match="mask"):
        core.output_hessian(
            MASKED,
            f,
            generator=torch.Generator().manual_seed(0),
            inputs={"mask": torch.ones(N, 3).bool()},
        )

    # Classes on axis 1: the mask must be f's shape [N, C, T] without the class axis.
    lik = Categorical(class_dim=1, mask_fn=_mask_fn)
    ft = torch.randn(N, C, 4)

    with pytest.raises(StructureError, match=r"shaped \(6, 4\)"):
        core.output_hessian(
            lik,
            ft,
            generator=torch.Generator().manual_seed(0),
            inputs={"mask": torch.ones(N, C).bool()},
        )

    with pytest.raises(StructureError, match="bool"):
        core.log_prob(MASKED, f, y, inputs={"mask": torch.ones(N, 4)})


class ClassFirst(nn.Module):
    """`PerPosition` with the classes on axis 1: x [N, T, D] -> logits [N, C, T]."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(D, 8), nn.Tanh(), nn.Linear(8, C))

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        del mask
        return self.net(x).movedim(-1, 1)


CLASS_FIRST = Categorical(class_dim=1, mask_fn=_mask_fn)


@pytest.mark.parametrize(
    "method",
    [
        DiagGGN(),
        DenseGGN(),
        DiagGGN(fisher="mc"),
        DiagGGN(fisher="empirical"),
        DenseGGN(fisher="empirical"),
        DiagGGN(observed=True),
        DenseGGN(observed=True),
    ],
    ids=repr,
)
def test_class_dim_1_mask_matches_class_last(method):
    x, y, mask = _data(5)
    batch = _batch(x, y, mask)
    last, ll_last = _run(method, batch)

    # The same weights with the classes on axis 1.
    torch.manual_seed(0)
    module = ClassFirst().double()
    params = {k: v.detach() for k, v in module.named_parameters()}
    fit = fit_curvature(
        ModelFn.from_module(module),
        CLASS_FIRST,
        params,
        method,
        generator=torch.Generator().manual_seed(3),
    )
    stat = fit.update(fit.init(), batch)
    first, ll_first = stat.curvature.sum, stat.data_fit

    assert set(first) == set(last)

    for b in last:
        assert torch.allclose(first[b], last[b]), b

    assert torch.allclose(ll_first, ll_last)


def test_masked_output_hessian_event_axes():
    torch.manual_seed(0)
    t = 4
    f = torch.randn(N, C, t, dtype=torch.float64)
    mask = torch.rand(N, t) < 0.6
    e = C * t

    # A dense H over f's flattened [C, T] entries, so mask and event interleave.
    a = torch.randn(N, e, e, dtype=torch.float64)
    h = a @ a.mT
    inner = DenseOutputHessian.from_dense(h, f.shape)

    # M by hand: entry (c, s) of an example counts when position s does.
    m = torch.zeros(N, e, dtype=torch.float64)

    for n in range(N):
        for c in range(C):
            for s in range(t):
                m[n, c * t + s] = float(mask[n, s])

    mhm = m.unsqueeze(2) * h * m.unsqueeze(1)
    hess = MaskedOutputHessian(inner, mask, event_axes=(1,))

    basis = torch.eye(e, dtype=f.dtype).reshape(e, 1, C, t).expand(e, N, C, t)
    hv = torch.stack([hess.mv(basis[i]).reshape(N, e) for i in range(e)], dim=2)
    root = torch.stack([hess.sqrt_mv(basis[i]).reshape(N, e) for i in range(e)], dim=2)

    torch.testing.assert_close(hess.dense(), mhm)
    torch.testing.assert_close(hv, mhm)
    torch.testing.assert_close(root @ root.mT, mhm)
    torch.testing.assert_close(hess.diagonal().reshape(N, e), mhm.diagonal(dim1=1, dim2=2))

    # Without event_axes the event axes are trailing, as before.
    fl = f.movedim(1, -1)
    inner_last = DenseOutputHessian.from_dense(h, fl.shape)
    plain = MaskedOutputHessian(inner_last, mask)
    m_last = mask.unsqueeze(-1).expand(N, t, C).reshape(N, e).to(f.dtype)

    assert plain.event_axes is None
    torch.testing.assert_close(plain.dense(), m_last.unsqueeze(2) * h * m_last.unsqueeze(1))


def test_categorical_event_axes():
    f = torch.randn(N, C, 4)

    assert isinstance(CLASS_FIRST, core.HasEventAxes)
    assert CLASS_FIRST.event_axes(f) == (1,)
    assert Categorical().event_axes(f) == (2,)
    assert Categorical(class_dim=-2).event_axes(f) == (1,)


def _kfac_setup():
    torch.manual_seed(0)
    module = nn.Sequential(nn.Linear(3, 8), nn.Tanh(), nn.Linear(8, C)).eval()
    fn = ModelFn.from_module(module)
    caps = core.probe(fn, Categorical(), Batch(torch.randn(4, 3), torch.randint(0, C, (4,))))
    params = {k: v.detach() for k, v in module.named_parameters()}

    return fn, params, caps


def test_default_skips_kfac_for_a_masked_likelihood():
    from laplacekit.kfac import KFAC

    params = {"fc.weight": torch.zeros(3, 2), "fc.bias": torch.zeros(3)}
    vjp_only = Capabilities(
        vjp=True,
        hooked_types={"fc": nn.Linear},
        hooked_calls={"fc": 1},
        hooked_rows={"fc": 1},
    )
    big = Capabilities(
        vjp=True,
        vmap=True,
        hooked_types={"fc": nn.Linear},
        hooked_calls={"fc": 1},
        hooked_rows={"fc": 1},
        event_size=core.MAX_DENSE_EVENT + 1,
    )

    assert default(params, vjp_only, likelihood=Categorical()).by_block(["fc"])["fc"] == KFAC()
    assert default(params, vjp_only, likelihood=MASKED).by_block(["fc"])["fc"] == DiagGGN(
        fisher="mc"
    )
    assert default(params, big, likelihood=Categorical()).by_block(["fc"])["fc"] == KFAC(
        fisher="mc"
    )
    assert default(params, big, likelihood=MASKED).by_block(["fc"])["fc"] == DenseGGN(fisher="mc")


def test_output_mask_puts_each_flag_on_its_event():
    mask = torch.rand(N, 4) < 0.5
    inputs = {"mask": mask}
    ft = torch.randn(N, C, 4)
    fl = torch.randn(N, 4, C)

    # Entry (n, c, s) counts when position (n, s) does, built by hand.
    want = torch.zeros(N, C, 4, dtype=torch.bool)

    for n in range(N):
        for c in range(C):
            for s in range(4):
                want[n, c, s] = bool(mask[n, s])

    assert torch.equal(core.output_mask(CLASS_FIRST, ft, inputs), want)
    assert torch.equal(core.output_mask(MASKED, fl, inputs), want.movedim(1, -1))
    assert core.output_mask(MASKED, fl) is None
    assert core.output_mask(Categorical(), fl, inputs) is None

    with pytest.raises(StructureError, match=r"shaped \(6, 4\)"):
        core.output_mask(CLASS_FIRST, ft, {"mask": torch.ones(N, C).bool()})


# --- target masks (HasTargetMask) --------------------------------------------------------


@core.pytree
class _IgnoreTwo(Categorical):
    """A Categorical that leaves out the positions labelled 2."""

    def target_mask(self, y, /):
        if y is None:
            raise CapabilityError("_IgnoreTwo needs targets")

        return y != 2

    def valid_targets(self, y, /):
        return torch.where(y == 2, 0, y)


@core.pytree
class _IgnoreZero(Categorical):
    """A Categorical that leaves out the positions labelled 0, a real class."""

    def target_mask(self, y, /):
        if y is None:
            raise CapabilityError("_IgnoreZero needs targets")

        return y != 0

    def valid_targets(self, y, /):
        return torch.where(y == 0, 0, y)


@core.pytree
class _NoMaskWithoutTargets(Categorical):
    """Masks nothing when the batch has no targets."""

    def target_mask(self, y, /):
        return None if y is None else y != 2

    def valid_targets(self, y, /):
        return torch.where(y == 2, 0, y)


def _void_data(t: int = 5) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Inputs, targets with void (2) positions, the counted positions, and targets with
    random labels at the void positions instead."""

    g = torch.Generator().manual_seed(11)
    x = torch.randn(N, t, D, generator=g, dtype=torch.float64)
    counts = torch.rand(N, t, generator=g) < 0.6
    y = torch.where(counts, torch.randint(0, 2, (N, t), generator=g), 2)
    garbage = torch.where(counts, y, torch.randint(0, C, (N, t), generator=g))

    assert 0 < int(counts.sum()) < counts.numel()
    assert not torch.equal(y, garbage)

    return x, y, counts, garbage


TARGET_METHODS = [
    *METHODS,
    DiagGGN(fisher="empirical"),
    DenseGGN(fisher="empirical"),
    DenseGGN(fisher="mc"),
    DenseHessian(),
    LowRankGGN(rank=4),
]


@pytest.mark.parametrize("method", TARGET_METHODS, ids=repr)
def test_target_mask_changes_nothing(method):
    x, y, counts, garbage = _void_data()
    inputs = {"x": x, "mask": counts}

    s, ll = _run(method, Batch(inputs, y), _IgnoreTwo())

    # Today's path: the mask from an input entry, any labels at the void positions.
    for targets in (y, garbage):
        r, rl = _run(method, Batch(inputs, targets), MASKED)

        for b in r:
            assert torch.equal(s[b], r[b]), b

        assert torch.equal(ll, rl)

    # Without a mask the void positions count.
    u, _ = _run(method, Batch(inputs, y), Categorical())

    assert not all(torch.equal(s[b], u[b]) for b in u)


@pytest.mark.parametrize(
    "method", [DiagGGN(fisher="mc", mc_samples=4), DenseGGN(fisher="mc", mc_samples=4)], ids=repr
)
def test_mc_masks_by_batch_targets(method):
    """With 0 ignored, draws of class 0 at counted positions still count."""

    g = torch.Generator().manual_seed(12)
    x = torch.randn(N, 5, D, generator=g, dtype=torch.float64)
    y = torch.randint(0, C, (N, 5), generator=g)
    counts = y != 0
    inputs = {"x": x, "mask": counts}

    assert 0 < int(counts.sum()) < counts.numel()

    s, ll = _run(method, Batch(inputs, y), _IgnoreZero())
    r, rl = _run(method, Batch(inputs, y), MASKED)

    for b in r:
        assert torch.equal(s[b], r[b]), b

    assert torch.equal(ll, rl)


def test_target_mask_needs_targets():
    import laplacekit as lk

    torch.manual_seed(0)
    module = PerPosition().double()
    x = torch.randn(N, 4, D, dtype=torch.float64)
    data = [Batch({"x": x, "mask": torch.ones(N, 4, dtype=torch.bool)})]

    with pytest.raises(CapabilityError, match="needs targets"):
        lk.laplace(module, data, _IgnoreTwo(), hessian_approx=DiagGGN(), hyper_tuner=None)

    post = lk.laplace(
        module, data, _NoMaskWithoutTargets(), hessian_approx=DiagGGN(), hyper_tuner=None
    )
    ref = lk.laplace(module, data, Categorical(), hessian_approx=DiagGGN(), hyper_tuner=None)

    for a, b in zip(core.tree_leaves(post.curvature), core.tree_leaves(ref.curvature), strict=True):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize(
    ("method", "same_draws"),
    [
        (DiagGGN(), True),
        (DiagGGN(fisher="mc"), False),  # the draws change with the batch size
        (DiagGGN(fisher="empirical"), True),
        (DenseGGN(observed=True), True),
    ],
    ids=repr,
)
def test_all_void_example(method, same_draws):
    x, y, counts, _ = _void_data()
    y = y.clone()
    y[0] = 2

    s, ll = _run(method, Batch({"x": x, "mask": counts}, y), _IgnoreTwo())
    rest = {"x": x[1:], "mask": counts[1:]}
    r, rl = _run(method, Batch(rest, y[1:]), _IgnoreTwo())

    for b in s:
        assert torch.isfinite(s[b]).all(), b

    assert torch.isfinite(ll)

    if same_draws:
        for b in s:
            torch.testing.assert_close(s[b], r[b])

        torch.testing.assert_close(ll, rl)


def test_log_prob_masks_by_the_batch_targets():
    torch.manual_seed(0)
    f = torch.randn(N, 4, C)
    y = torch.randint(0, C, (N, 4))
    drawn = torch.randint(0, C, (N, 4))
    keep = torch.rand(N, 4) < 0.5
    lp = torch.log_softmax(f, -1)

    def by_hand(at: Tensor, mask: Tensor) -> Tensor:
        return (lp.gather(-1, at.unsqueeze(-1)).squeeze(-1) * mask).sum(1)

    # At the batch's targets: evaluated at valid_targets(y), masked where y == 2.
    want = by_hand(torch.where(y == 2, 0, y), y != 2)
    torch.testing.assert_close(core.log_prob(_IgnoreTwo(), f, y), want)

    # At drawn targets: evaluated at the draws as they are, masked by the batch's targets.
    want = by_hand(drawn, y != 2)
    torch.testing.assert_close(core.log_prob(_IgnoreTwo(), f, drawn, targets=y), want)

    # With an input mask too: both masks apply.
    lik = _IgnoreTwo(mask_fn=_mask_fn)
    want = by_hand(torch.where(y == 2, 0, y), (y != 2) & keep)
    torch.testing.assert_close(core.log_prob(lik, f, y, inputs={"mask": keep}), want)

    # A batch without targets.
    with pytest.raises(CapabilityError, match="needs targets"):
        core.log_prob(_IgnoreTwo(), f, drawn, targets=None)

    torch.testing.assert_close(
        core.log_prob(_NoMaskWithoutTargets(), f, drawn, targets=None),
        core.log_prob(Categorical(), f, drawn),
    )


def test_output_hessians_mask_by_the_batch_targets():
    torch.manual_seed(0)
    f = torch.randn(N, 4, C, dtype=torch.float64)
    y = torch.randint(0, C, (N, 4))
    keep = (y != 2).unsqueeze(-1).expand(N, 4, C).reshape(N, 4 * C).to(f.dtype)

    def masked(h: Tensor) -> Tensor:
        return keep.unsqueeze(2) * h * keep.unsqueeze(1)

    exact = core.output_hessian(_IgnoreTwo(), f, targets=y)
    inner = core.output_hessian(Categorical(), f).dense()
    torch.testing.assert_close(exact.dense(), masked(inner))

    obs = core.observed_output_hessian(_IgnoreTwo(), f, y)
    inner = core.observed_output_hessian(Categorical(), f, y).dense()
    torch.testing.assert_close(obs.dense(), masked(inner))

    want = (y != 2).unsqueeze(-1).expand(N, 4, C)
    assert torch.equal(core.output_mask(_IgnoreTwo(), f, targets=y), want)

    with pytest.raises(CapabilityError, match="needs targets"):
        core.output_hessian(_IgnoreTwo(), f)

    assert core.output_mask(_NoMaskWithoutTargets(), f) is None


def test_target_mask_is_checked():
    f = torch.randn(N, 4, C)
    y = torch.randint(0, C, (N, 4))

    @core.pytree
    class FloatMask(_IgnoreTwo):
        def target_mask(self, y, /):
            return (y != 2).float()

    @core.pytree
    class WrongShape(_IgnoreTwo):
        def target_mask(self, y, /):
            return (y != 2)[:, :3]

    with pytest.raises(StructureError, match="target_mask.*bool"):
        core.log_prob(FloatMask(), f, y)

    with pytest.raises(StructureError, match=r"target_mask.*\(6, 3\)"):
        core.log_prob(WrongShape(), f, y)

    with pytest.raises(StructureError, match=r"target_mask.*\(6, 3\)"):
        core.output_hessian(WrongShape(), f, targets=y)

    # The input mask and the target mask must have the same shape.
    lik = _IgnoreTwo(mask_fn=_mask_fn)

    with pytest.raises(StructureError, match="mask.*target_mask"):
        core.log_prob(lik, f, y, inputs={"mask": torch.ones(N, 3, dtype=torch.bool)})


def test_has_target_mask_is_public():
    assert isinstance(_IgnoreTwo(), core.HasTargetMask)
    assert isinstance(Categorical(), core.HasTargetMask)  # masks nothing without ignore_index
    assert not isinstance(Gaussian(), core.HasTargetMask)
    assert "HasTargetMask" in core.__all__


@core.pytree
class _TargetMaskedLate:
    """A late likelihood whose target mask is on or off."""

    active: bool = core.static(default=True)

    def log_prob(self, f, y, /):
        return Categorical().log_prob(f, y)

    def distribution(self, f, /):
        return Categorical().distribution(f)

    def target_mask(self, y, /):
        return torch.ones(y.shape, dtype=torch.bool) if self.active else None

    def valid_targets(self, y, /):
        return y

    def unit(self):
        return Categorical()

    def curvature_scale(self):
        return torch.tensor(1.0)

    def fit_stat(self, f, y, weights):
        return core.log_prob(Categorical(), f, y).sum()

    def log_lik(self, stat):
        return stat


@pytest.mark.parametrize("active", [True, False])
def test_late_likelihood_with_an_active_target_mask_raises(active):
    fn, params = _model()
    x, y, counts, _ = _void_data()
    lik = _TargetMaskedLate(active)
    fit = fit_curvature(fn, lik, params, DiagGGN(fisher="mc"))
    batch = Batch({"x": x, "mask": counts}, y)

    if active:
        with pytest.raises(StructureError, match="mask"):
            fit.update(fit.init(), batch)
    else:
        assert fit.update(fit.init(), batch).data_fit is not None


# --- Categorical(ignore_index=...) --------------------------------------------------------


class PerPixel(nn.Module):
    """A 1x1-conv net: x [N, D, H, W] -> logits [N, C, H, W]. The mask is data."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(D, 4, 1), nn.Tanh(), nn.Conv2d(4, C, 1))

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        del mask
        return self.net(x)


def _pixel_run(method, batch: Batch, lik):
    torch.manual_seed(0)
    module = PerPixel().double()
    params = {k: v.detach() for k, v in module.named_parameters()}
    fn = ModelFn.from_module(module)
    fit = fit_curvature(fn, lik, params, method, generator=torch.Generator().manual_seed(3))
    stat = fit.update(fit.init(), batch)

    return stat.curvature.sum, stat.data_fit


def _void_pixels(dtype: torch.dtype) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Inputs [N, D, 3, 4], targets with 255 at void pixels, the counted pixels, and the
    targets with random classes at the void pixels instead."""

    g = torch.Generator().manual_seed(21)
    x = torch.randn(N, D, 3, 4, generator=g, dtype=torch.float64)
    counts = torch.rand(N, 3, 4, generator=g) < 0.6
    labels = torch.randint(0, C, (N, 3, 4), generator=g)
    y = torch.where(counts, labels, 255).to(dtype)
    garbage = torch.where(counts, labels, torch.randint(0, C, (N, 3, 4), generator=g))

    assert 0 < int(counts.sum()) < counts.numel()

    return x, y, counts, garbage


def _pixel_mask(f, inputs):
    return inputs["mask"]


def _same(s, r, ll, rl):
    for b in r:
        assert torch.equal(s[b], r[b]), b

    assert torch.equal(ll, rl)


@pytest.mark.parametrize("dtype", [torch.uint8, torch.long], ids=str)
@pytest.mark.parametrize(
    "method", [DiagGGN(), DiagGGN(fisher="mc"), DenseGGN(fisher="empirical")], ids=repr
)
def test_ignore_index_on_void_pixels_matches_mask_fn(method, dtype):
    x, y, counts, garbage = _void_pixels(dtype)
    inputs = {"x": x, "mask": counts}

    s, ll = _pixel_run(method, Batch(inputs, y), Categorical(class_dim=1, ignore_index=255))
    r, rl = _pixel_run(
        method, Batch(inputs, garbage), Categorical(class_dim=1, mask_fn=_pixel_mask)
    )

    _same(s, r, ll, rl)


@pytest.mark.parametrize("method", [DiagGGN(), DenseGGN(fisher="empirical")], ids=repr)
def test_ignore_index_on_tokens_matches_mask_fn(method):
    x, y, counts, garbage = _void_data()
    y = torch.where(counts, y, -100)
    inputs = {"x": x, "mask": counts}

    s, ll = _run(method, Batch(inputs, y), Categorical(ignore_index=-100))
    r, rl = _run(method, Batch(inputs, garbage), MASKED)

    _same(s, r, ll, rl)


@pytest.mark.parametrize("method", [DiagGGN(), DiagGGN(fisher="mc")], ids=repr)
def test_ignore_index_and_mask_fn_both_apply(method):
    x, y, counts, garbage = _void_data()
    y = torch.where(counts, y, -100)
    _, _, padding = _data(5, seed=4)
    both = counts & padding

    assert 0 < int(both.sum()) < int(counts.sum())

    lik = Categorical(mask_fn=_mask_fn, ignore_index=-100)
    s, ll = _run(method, Batch({"x": x, "mask": padding}, y), lik)
    r, rl = _run(method, Batch({"x": x, "mask": both}, garbage), MASKED)

    _same(s, r, ll, rl)


@pytest.mark.parametrize("ignore", [0, 1])
@pytest.mark.parametrize(
    "method", [DiagGGN(fisher="mc", mc_samples=4), DenseGGN(fisher="mc", mc_samples=4)], ids=repr
)
def test_ignore_index_of_a_real_class_with_mc(method, ignore):
    """Drawn targets of the ignored class still count at the counted positions."""

    g = torch.Generator().manual_seed(12)
    x = torch.randn(N, 5, D, generator=g, dtype=torch.float64)
    y = torch.randint(0, C, (N, 5), generator=g)
    counts = y != ignore
    inputs = {"x": x, "mask": counts}

    assert 0 < int(counts.sum()) < counts.numel()

    s, ll = _run(method, Batch(inputs, y), Categorical(ignore_index=ignore))
    r, rl = _run(method, Batch(inputs, y), MASKED)

    _same(s, r, ll, rl)


@core.pytree
class _OwnMask(Categorical):
    """A Categorical with its own input mask, no mask_fn."""

    def mask(self, f, inputs, /):
        return inputs["mask"]


@pytest.mark.parametrize(
    "lik",
    [Categorical(ignore_index=255), Categorical(mask_fn=_mask_fn), _IgnoreTwo(), _OwnMask()],
    ids=["ignore_index", "mask_fn", "target_mask", "mask"],
)
def test_kfac_accepts_masks(lik):
    from laplacekit.kfac import KFAC

    fn, params, caps = _kfac_setup()

    assert KFAC.supports(lik) and KFAC.supports(lik, caps, params)
    KFAC().init(params, FitContext(fn, lik, Layout.by_module(params), caps))

    # The default picks KFAC where the probe recorded each layer's positions: one each here.
    no_vmap = core.replace(caps, vmap=False)

    assert caps.output_positions == 1 and dict(caps.hooked_positions) == {"0": 1, "2": 1}
    assert default(params, no_vmap, likelihood=lik).rules == {"*": KFAC()}

    # Without recorded positions it keeps the sampled diagonal.
    vjp_only = Capabilities(
        vjp=True,
        hooked_types={"fc": nn.Linear},
        hooked_calls={"fc": 1},
        hooked_rows={"fc": 1},
    )
    fc = {"fc.weight": torch.zeros(3, 2), "fc.bias": torch.zeros(3)}

    assert default(fc, vjp_only, likelihood=lik).by_block(["fc"])["fc"] == DiagGGN(fisher="mc")


@pytest.mark.parametrize(
    ("lik", "void"), [(Categorical(ignore_index=255), 255), (_IgnoreTwo(), 2)], ids=["255", "2"]
)
@pytest.mark.parametrize("fisher", ["exact", "empirical"])
def test_kfac_leaves_out_the_masked_examples_of_a_classifier(lik, void, fisher):
    """One position per example: a masked example adds nothing to the factors, as if it
    weren't there, but still counts in the weight."""

    from laplacekit.kfac import KFAC

    fn, params, caps = _kfac_setup()
    g = torch.Generator().manual_seed(1)
    x = torch.randn(6, 3, generator=g)
    y = torch.randint(0, 2, (6,), generator=g)
    drop = torch.tensor([True, False, False, True, False, False])
    method = KFAC(fisher=fisher)

    def stat(lik, batch):
        ctx = FitContext(fn, lik, Layout.by_module(params), caps)

        return method.update(method.init(params, ctx), params, batch, g, ctx)

    got = stat(lik, Batch(x, torch.where(drop, void, y)))
    want = stat(Categorical(), Batch(x[~drop], y[~drop]))

    assert float(got.kept) == float(want.weight) == float(want.kept) == 4.0
    assert float(got.weight) == 6.0

    for b in want.a:
        torch.testing.assert_close(got.a[b], want.a[b], rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(got.g[b], want.g[b], rtol=1e-6, atol=1e-6)


def test_kfac_accepts_a_plain_categorical_with_any_class_axis():
    from laplacekit.kfac import KFAC

    fn, params, caps = _kfac_setup()

    assert KFAC.supports(Categorical(class_dim=1))
    KFAC().init(params, FitContext(fn, Categorical(class_dim=1), Layout.by_module(params), caps))


def test_default_skips_kfac_with_ignore_index():
    params = {"fc.weight": torch.zeros(3, 2), "fc.bias": torch.zeros(3)}
    vjp_only = Capabilities(
        vjp=True,
        hooked_types={"fc": nn.Linear},
        hooked_calls={"fc": 1},
        hooked_rows={"fc": 1},
    )
    lik = Categorical(ignore_index=255)

    assert default(params, vjp_only, likelihood=lik).by_block(["fc"])["fc"] == DiagGGN(fisher="mc")


def test_predict_with_ignore_index_on_inputs_only():
    import laplacekit as lk

    x, y, counts, _ = _void_pixels(torch.uint8)
    torch.manual_seed(0)
    module = PerPixel().double()
    lik = Categorical(class_dim=1, ignore_index=255)
    data = [Batch({"x": x, "mask": counts}, y)]
    post = lk.laplace(module, data, lik, hessian_approx=DiagGGN(), hyper_tuner=None)

    inputs = {"x": x, "mask": counts}
    d = lk.predict(post, inputs)

    assert d.batch_shape == (N, 3, 4)
    assert torch.isfinite(d.probs).all()

    draws = lk.sample_outputs(post, inputs, 3, generator=torch.Generator().manual_seed(0))

    assert draws.shape == (3, N, C, 3, 4)


def test_position_mask_is_shaped_like_log_prob():
    f = torch.randn(N, C, 3, 4)
    y = torch.randint(0, C, (N, 3, 4))
    y[0, 0, 0] = 255
    keep = torch.rand(N, 3, 4) < 0.5
    lik = Categorical(class_dim=1, mask_fn=_mask_fn, ignore_index=255)

    got = core.position_mask(lik, f, {"mask": keep}, targets=y)

    assert got is not None
    assert torch.equal(got, keep & (y != 255))
    assert torch.equal(core.position_mask(lik, f, targets=y), y != 255)
    assert core.position_mask(Categorical(class_dim=1), f, targets=y) is None

    with pytest.raises(CapabilityError, match="needs targets"):
        core.position_mask(lik, f, {"mask": keep})

    with pytest.raises(StructureError, match=r"shaped \(6, 3, 4\)"):
        core.position_mask(lik, f, {"mask": keep[:, :2]}, targets=y[:, :2])


# --- likelihoods whose position terms couple outputs ------------------------------------


@core.pytree
class _Coupled:
    """Position t is N(y_t | f_0 + ... + f_t, 1): its term depends on earlier outputs."""

    def log_prob(self, f, y, /):
        loc = f.squeeze(-1).cumsum(1)

        return -0.5 * (y - loc) ** 2

    def distribution(self, f, /):
        return torch.distributions.Normal(f.squeeze(-1).cumsum(1), 1.0)


@core.pytree
class _CoupledMask(_Coupled):
    def mask(self, f, inputs, /):
        return inputs["mask"]


@core.pytree
class _CoupledTargetMask(_Coupled):
    """Leaves out the positions whose target is NaN."""

    def target_mask(self, y, /):
        return ~y.isnan()

    def valid_targets(self, y, /):
        return torch.nan_to_num(y)


def _coupled_case(kind: str):
    torch.manual_seed(0)
    f = torch.randn(N, 2, 1, dtype=torch.float64)
    y = torch.randn(N, 2, dtype=torch.float64)
    mask = torch.tensor([[True, False]] * N)

    if kind == "mask":
        return _CoupledMask(), f, y, mask, {"mask": mask}, y

    return _CoupledTargetMask(), f, y, mask, None, torch.where(mask, y, torch.nan)


@pytest.mark.parametrize("kind", ["mask", "target_mask"])
def test_coupled_observed_hessian_differentiates_the_masked_nll(kind):
    lik, f, y, mask, inputs, targets = _coupled_case(kind)

    def nll(fi, yi, mi):
        loc = fi.squeeze(-1).cumsum(0)

        return torch.where(mi, 0.5 * (yi - loc) ** 2, 0).sum()

    ref = vmap(lambda fi, yi, mi: hessian(nll)(fi, yi, mi).reshape(2, 2))(f, y, mask)

    # Only position 0 counts, and its term depends on f_0 alone: curvature 1 there.
    torch.testing.assert_close(ref, torch.tensor([[1.0, 0.0], [0.0, 0.0]]).expand(N, 2, 2).double())

    obs = core.observed_output_hessian(lik, f, targets, inputs=inputs)

    torch.testing.assert_close(obs.dense(), ref)


@pytest.mark.parametrize("kind", ["mask", "target_mask"])
def test_coupled_mc_fisher_takes_the_masked_gradient(kind):
    lik, f, _, _, inputs, targets = _coupled_case(kind)
    s = 4000

    mc = core.output_hessian(
        lik,
        f,
        generator=torch.Generator().manual_seed(0),
        inputs=inputs,
        targets=targets,
        mc_samples=s,
        fisher="mc",
    ).dense()

    # The masked gradient is (y_0 - f_0, 0) with y_0 - f_0 ~ N(0, 1): Fisher diag(1, 0).
    # Masking the unmasked Fisher afterwards gives 2 at f_0.
    want = torch.tensor([[1.0, 0.0], [0.0, 0.0]], dtype=f.dtype).expand(N, 2, 2)

    torch.testing.assert_close(mc, want, atol=0.1, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_observed_hessian_without_a_mask_stays_on_the_outputs_device():
    f = torch.randn(4, 3, device="cuda", dtype=torch.float64)
    y = torch.randint(0, 3, (4,), device="cuda")

    h = core.observed_output_hessian(Categorical(), f, y).dense()
    reference = core.observed_output_hessian(Categorical(), f.cpu(), y.cpu()).dense()

    assert h.device == f.device
    assert torch.allclose(h.cpu(), reference)
