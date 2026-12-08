"""`NoisyCategorical` and `NoisyHead`.

The fit treats the mean half as a plain softmax classifier, so the references are a
plain `lk.Categorical` fit of the mean head and dense `torch.func` Jacobians. The
predictions average the softmax over logit noise; their references are Gauss-Hermite
quadrature (two classes) and brute-force sampling.
"""

import io
import math
import weakref

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from laplacekit_heteroscedastic import NoisyCategorical, NoisyHead
from torch import Tensor, nn
from torch.func import functional_call, hessian, jacrev
from torch.utils._python_dispatch import TorchDispatchMode

import laplacekit as lk
from laplacekit.core import (
    CapabilityError,
    HasDistribution,
    HasEventAxes,
    HasOutputCheck,
    HasOutputHessian,
    HasSample,
    HasSampleAverage,
    HasTargetCheck,
    HasTargetMask,
    StructureError,
)

DT = torch.float64
C, HW, N, VOID = 3, 4, 5, 255


class TwoHead(nn.Module):
    """A conv body and a `NoisyHead` on the class axis 1: outputs `[N, 2C, 4, 4]`."""

    def __init__(self, c_in: int = 2, width: int = 4, c: int = C) -> None:
        super().__init__()

        self.body = nn.Conv2d(c_in, width, 1)
        self.head = NoisyHead(nn.Conv2d(width, c, 1), nn.Conv2d(width, c, 1), dim=1)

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


class NoiseLast(nn.Module):
    """Two heads written by hand, the noise head (on detached features) running last."""

    def __init__(self) -> None:
        super().__init__()

        self.body = nn.Conv2d(2, 4, 1)
        self.mean = nn.Conv2d(4, C, 1)
        self.noise = nn.Conv2d(4, C, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.body(x))
        mean = self.mean(h)

        return torch.cat([mean, self.noise(h.detach())], 1)


class Bumped(nn.Module):
    """`TwoHead` plus the input's third channel on the first mean logit.

    The third channel is nonzero only at void pixels, so it changes the softmax there. A
    bump on every logit would cancel in the softmax.
    """

    def __init__(self, two: TwoHead) -> None:
        super().__init__()

        self.two = two

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.two(x[:, :2])
        bump = torch.cat([x[:, 2:], torch.zeros_like(f[:, 1:])], 1)

        return f + bump


def _two_head(seed: int = 0) -> TwoHead:
    torch.manual_seed(seed)

    return TwoHead().to(DT)


def _data(seed: int = 1, void: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(N, 2, HW, HW, generator=g, dtype=DT)
    y = torch.randint(0, C, (N, HW, HW), generator=g)

    if void:
        y[0, 0, 0] = VOID
        y[2, 1:3, :] = VOID

    return x, y


def _outputs(class_dim: int, seed: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
    """Outputs `[N, 2C, 2]` (class axis 1) or `[N, 2, 2C]` (class axis -1), and targets."""

    g = torch.Generator().manual_seed(seed)
    f = torch.randn(N, 2, 2 * C, generator=g, dtype=DT)
    y = torch.randint(0, C, (N, 2), generator=g)

    return (f.movedim(-1, 1) if class_dim == 1 else f), y


def _fit(model, data, lik, **kw) -> lk.LaplacePosterior:
    kw = {"subset": lk.subsets.all, "hessian_approx": lk.DenseGGN(), **kw}

    return lk.laplace(model, data, lik, hyper_tuner=None, **kw)


def _dense_blocks(post: lk.LaplacePosterior) -> dict[str, torch.Tensor]:
    return {k: b.mat for k, b in post.curvature.blocks.items()}


def _reference(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, list]:
    """The masked GGN `Σ_n J_nᵀ M H M J_n / N` over all parameters, in name order."""

    params = {k: v.detach() for k, v in model.named_parameters()}
    jac = jacrev(lambda p: functional_call(model, p, (x,)))(params)
    jac = torch.cat([jac[k].reshape(N, 2 * C * HW * HW, -1) for k in params], -1)

    # H per position: diag(q) - q qᵀ on the mean channels, zero on the noise channels.
    with torch.no_grad():
        mean = model(x)[:, :C]

    q = torch.softmax(mean, 1).movedim(1, -1)  # [N, 4, 4, C]
    block = torch.diag_embed(q) - q.unsqueeze(-1) * q.unsqueeze(-2)
    h = torch.zeros(N, 2 * C, HW * HW, 2 * C, HW * HW, dtype=DT)

    for pos in range(HW * HW):
        h[:, :C, pos, :C, pos] = block.reshape(N, HW * HW, C, C)[:, pos]

    h = h.reshape(N, 2 * C * HW * HW, 2 * C * HW * HW)

    m = (y != VOID).unsqueeze(1).expand(N, 2 * C, HW, HW).reshape(N, -1).to(DT)
    h = h * m[:, :, None] * m[:, None, :]

    ref = torch.einsum("nep,nef,nfq->pq", jac, h, jac) / N

    return ref, [(k, v.numel()) for k, v in params.items()]


def _split_reference(ref: torch.Tensor, sizes: list) -> dict[str, torch.Tensor]:
    """The reference's diagonal blocks per module (`body`, `head.mean`, `head.noise`)."""

    out, start = {}, 0
    modules: dict[str, int] = {}

    for name, n in sizes:
        modules[name.rsplit(".", 1)[0]] = modules.get(name.rsplit(".", 1)[0], 0) + n

    for module, n in modules.items():
        out[module] = ref[start : start + n, start : start + n]
        start += n

    return out


def test_protocols():
    lik = NoisyCategorical()

    for proto in (
        HasOutputHessian,
        HasSample,
        HasTargetMask,
        HasEventAxes,
        HasOutputCheck,
        HasTargetCheck,
    ):
        assert isinstance(lik, proto), proto

    assert not isinstance(lik, lk.Categorical)

    # The mask drops the class axis, made non-negative.
    assert lik.event_axes(torch.zeros(N, 2, 2 * C)) == (2,)
    assert NoisyCategorical(class_dim=1).event_axes(torch.zeros(N, 2 * C, 2)) == (1,)


@pytest.mark.parametrize("class_dim", [1, -1])
def test_log_prob_is_plain_categorical(class_dim):
    f, y = _outputs(class_dim)
    lik = NoisyCategorical(class_dim=class_dim)
    mean, noise = f.chunk(2, class_dim)

    want = -F.cross_entropy(mean.movedim(class_dim, 1), y, reduction="none")
    torch.testing.assert_close(lik.log_prob(f, y), want)

    # The noise half is never read.
    other = torch.cat([mean, noise + torch.randn_like(noise) * 3], class_dim)
    torch.testing.assert_close(lik.log_prob(other, y), want)

    g = torch.func.grad(lambda f: lik.log_prob(f, y).sum())(f)
    _, g_noise = g.chunk(2, class_dim)
    assert torch.equal(g_noise, torch.zeros_like(g_noise))


@pytest.mark.parametrize("class_dim", [1, -1])
def test_output_hessian_matches_autograd(class_dim):
    f, y = _outputs(class_dim)
    lik = NoisyCategorical(class_dim=class_dim)
    op = lik.output_hessian(f)
    dense = op.dense()
    event = f[0].numel()

    assert dense.shape == (N, event, event)

    for n in range(N):

        def nll(flat, n=n):
            return -lik.log_prob(flat.reshape(1, *f.shape[1:]), y[n : n + 1]).sum()

        want = hessian(nll)(f[n].reshape(-1))
        torch.testing.assert_close(dense[n], want)

    # mv and diagonal agree with the dense matrix.
    v = torch.randn_like(f)
    mv = torch.einsum("nef,nf->ne", dense, v.reshape(N, -1)).reshape(f.shape)
    torch.testing.assert_close(op.mv(v), mv)
    torch.testing.assert_close(op.diagonal().reshape(N, -1), dense.diagonal(dim1=1, dim2=2))

    # A from sqrt_mv on a basis: column i is A e_i, and A Aᵀ = H.
    basis = torch.eye(event, dtype=DT).reshape(event, 1, *f.shape[1:]).expand(-1, N, *f.shape[1:])
    cols = torch.stack([op.sqrt_mv(e).reshape(N, event) for e in basis], -1)
    torch.testing.assert_close(cols @ cols.mT, dense, atol=1e-6, rtol=0)


def test_dense_ggn_matches_reference():
    model = _two_head()
    x, y = _data()
    post = _fit(model, [(x, y)], NoisyCategorical(class_dim=1, ignore_index=VOID))

    ref, sizes = _reference(model, x, y)
    want = _split_reference(ref, sizes)
    got = _dense_blocks(post)

    assert set(got) == set(want)

    for k in got:
        torch.testing.assert_close(got[k], want[k], atol=1e-5, rtol=0)

    assert torch.equal(got["head.noise"], torch.zeros_like(got["head.noise"]))
    assert got["head.mean"].abs().max() > 1e-3


def test_diag_ggn_matches_reference():
    model = _two_head()
    x, y = _data()
    lik = NoisyCategorical(class_dim=1, ignore_index=VOID)
    post = _fit(model, [(x, y)], lik, hessian_approx=lk.DiagGGN())

    ref, sizes = _reference(model, x, y)
    want = _split_reference(ref, sizes)

    assert set(post.curvature.blocks) == set(want)

    for k, b in post.curvature.blocks.items():
        torch.testing.assert_close(b.diag, want[k].diagonal(), atol=1e-5, rtol=0)


def test_matches_plain_categorical_fit():
    model = _two_head()
    x, y = _data()

    noisy = _fit(
        model,
        [(x, y)],
        NoisyCategorical(class_dim=1, ignore_index=VOID),
        subset=lk.subsets.named("head.mean.*"),
    )
    plain = _fit(
        MeanOnly(model),
        [(x, y)],
        lk.Categorical(class_dim=1, ignore_index=VOID),
        subset=lk.subsets.named("mean.*"),
    )

    (got,) = _dense_blocks(noisy).values()
    (want,) = _dense_blocks(plain).values()

    torch.testing.assert_close(got, want, atol=1e-5, rtol=0)
    torch.testing.assert_close(noisy.log_marglik(), plain.log_marglik(), atol=1e-5, rtol=0)


def test_mc_fisher_is_consistent():
    lik = NoisyCategorical()
    mean = torch.tensor([[0.5, -1.0, 1.5]])
    f = torch.cat([mean, torch.zeros(1, C)], -1).expand(20_000, -1)

    draws = lik.sample(f, generator=torch.Generator().manual_seed(0))
    freq = torch.bincount(draws, minlength=C) / draws.numel()

    # 20k draws: the standard error of each frequency is below 0.004.
    torch.testing.assert_close(freq, torch.softmax(mean, -1)[0], atol=0.02, rtol=0)

    noisy = torch.cat([mean, torch.full((1, C), 4.0)], -1).expand(20_000, -1)
    again = lik.sample(noisy, generator=torch.Generator().manual_seed(0))

    assert torch.equal(draws, again)


def test_ignore_index_drops_void():
    two = _two_head()
    x, y = _data()
    lik = NoisyCategorical(class_dim=1, ignore_index=VOID)
    model = Bumped(two)

    g = torch.Generator().manual_seed(3)
    bump = torch.randn(N, 1, HW, HW, generator=g, dtype=DT) * 5 * (y == VOID).unsqueeze(1)
    plain = _fit(model, [(torch.cat([x, torch.zeros_like(bump)], 1), y)], lik)
    bumped = _fit(model, [(torch.cat([x, bump], 1), y)], lik)

    for k, mat in _dense_blocks(plain).items():
        torch.testing.assert_close(_dense_blocks(bumped)[k], mat)

    torch.testing.assert_close(bumped.log_marglik(), plain.log_marglik())

    # The bump shows once the void pixels count: here they hold class 0.
    filled = y.masked_fill(y == VOID, 0)
    plain_all = _fit(model, [(torch.cat([x, torch.zeros_like(bump)], 1), filled)], lik)
    bumped_all = _fit(model, [(torch.cat([x, bump], 1), filled)], lik)

    # The noise head's blocks are zero either way; the others move.
    blocks = _dense_blocks(bumped_all)
    assert any(not torch.allclose(blocks[k], m) for k, m in _dense_blocks(plain_all).items())

    assert not torch.allclose(bumped_all.log_marglik(), plain_all.log_marglik())

    # An all-void batch: zero curvature, no NaN.
    void = _fit(two, [(x, torch.full_like(y, VOID))], lik)

    for mat in _dense_blocks(void).values():
        assert torch.equal(mat, torch.zeros_like(mat))

    assert torch.isfinite(void.log_marglik())

    # uint8 targets give the same fit as int64 ones.
    small = _fit(two, [(x, y.to(torch.uint8))], lik)
    full = _fit(two, [(x, y)], lik)

    for k, mat in _dense_blocks(full).items():
        torch.testing.assert_close(_dense_blocks(small)[k], mat)


class _Counted:
    """An iterable of batches that counts how many it handed out."""

    def __init__(self, batches: list) -> None:
        self.batches = batches
        self.seen = 0

    def __iter__(self):
        for b in self.batches:
            self.seen += 1
            yield b


@pytest.mark.parametrize("n_out", [2 * C - 1, 2])
def test_check_outputs_refuses(n_out):
    torch.manual_seed(0)
    model = nn.Conv2d(2, n_out, 1).to(DT)
    x, y = _data()
    data = _Counted([(x, y), (x, y), (x, y)])

    with pytest.raises(StructureError, match="NoisyCategorical"):
        lk.laplace(model, data, NoisyCategorical(class_dim=1, ignore_index=VOID))

    # Only the probe's first batch was read.
    assert data.seen <= 1


def test_check_outputs_refuses_batch_axis_and_bad_fields():
    with pytest.raises(StructureError, match="class_dim=0"):
        NoisyCategorical(class_dim=0)

    with pytest.raises(ValueError, match="n_noise"):
        NoisyCategorical(n_noise=0)

    # A class axis outside the outputs, or one that lands on the batch axis.
    for class_dim in (3, -3):
        with pytest.raises(StructureError, match="NoisyCategorical"):
            NoisyCategorical(class_dim=class_dim).check_outputs(torch.zeros(N, 2 * C))

    NoisyCategorical().check_outputs(torch.zeros(N, 2 * C))


def test_check_targets_refuses_floats():
    lik = NoisyCategorical()

    for dtype in (DT, torch.bool):
        with pytest.raises(ValueError, match="NoisyCategorical needs class indices"):
            lik.check_targets(torch.zeros(N, dtype=dtype))

    lik.check_targets(torch.zeros(N, dtype=torch.uint8))


def test_targets_shape_mismatch_raises():
    f, y = _outputs(-1)

    with pytest.raises(StructureError, match="NoisyCategorical"):
        NoisyCategorical().log_prob(f, y[:, :1])


def test_noisy_head():
    torch.manual_seed(0)
    order: list[str] = []
    head = NoisyHead(nn.Linear(4, C), nn.Linear(4, C))
    head.mean.register_forward_hook(lambda *_: order.append("mean"))
    head.noise.register_forward_hook(lambda *_: order.append("noise"))

    h = torch.randn(N, 4, requires_grad=True)
    out = head(h)

    torch.testing.assert_close(out, torch.cat([head.mean(h), head.noise(h)], -1))
    assert order[:2] == ["noise", "mean"]

    (g,) = torch.autograd.grad(out[:, C:].sum(), h, allow_unused=True, materialize_grads=True)
    assert torch.equal(g, torch.zeros_like(g))

    # On the class axis 1 of a conv head.
    conv = NoisyHead(nn.Conv2d(4, C, 1), nn.Conv2d(4, C, 1), dim=1)
    z = torch.randn(N, 4, HW, HW)
    torch.testing.assert_close(conv(z), torch.cat([conv.mean(z), conv.noise(z)], 1))


def _leaves(post: lk.LaplacePosterior) -> list[torch.Tensor]:
    return [
        b.mat if isinstance(b, lk.core.Dense) else b.diag for b in post.curvature.blocks.values()
    ]


@pytest.mark.parametrize("kind", ["conv", "flat"])
def test_default_subset_with_noisy_head(kind):
    torch.manual_seed(0)

    if kind == "conv":
        model = TwoHead().to(DT)
        x, y = _data()
        lik = NoisyCategorical(class_dim=1, ignore_index=VOID)
    else:
        model = Flat().to(DT)
        x = torch.randn(N, 2, dtype=DT)
        y = torch.randint(0, C, (N,))
        lik = NoisyCategorical()

    post = lk.laplace(model, [(x, y)], lik, hyper_tuner=None)
    subset = dict(post.provenance)["subset"]

    assert "head.mean." in subset
    assert "noise" not in subset and "body" not in subset

    assert any(leaf.abs().max() > 0 for leaf in _leaves(post))


def test_default_subset_is_mean_head():
    torch.manual_seed(0)
    model = NoiseLast().to(DT)
    x, y = _data()

    post = lk.laplace(
        model, [(x, y)], NoisyCategorical(class_dim=1, ignore_index=VOID), hyper_tuner=None
    )
    subset = dict(post.provenance)["subset"]

    assert "mean." in subset
    assert "noise" not in subset and "body" not in subset

    assert any(leaf.abs().max() > 0 for leaf in _leaves(post))


class _Large(nn.Module):
    """Outputs `[N, 130, 6, 6]`, event 4680, from a mean head with `width` input channels."""

    def __init__(self, width: int) -> None:
        super().__init__()

        self.body = nn.Conv2d(2, width, 1)
        self.head = NoisyHead(nn.Conv2d(width, 65, 1), nn.Conv2d(width, 65, 1), dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(torch.tanh(self.body(x)))


@pytest.mark.parametrize("class_dim", [1, -1])
def test_dense_hessian_of_an_empty_batch(class_dim):
    f, _ = _outputs(class_dim)
    want = (0, 2 * C * 2, 2 * C * 2)

    dense = NoisyCategorical(class_dim=class_dim).output_hessian(f[:0]).dense()

    assert dense.shape == want
    assert dense.dtype == f.dtype


def test_dense_hessian_of_an_empty_batch_keeps_the_limit():
    f = torch.zeros(0, 2 * 65, 6, 6)

    with pytest.raises(StructureError, match="MAX_DENSE_EVENT"):
        NoisyCategorical(class_dim=1).output_hessian(f).dense()


@pytest.mark.parametrize(
    ("width", "method"), [(64, "DiagGGN(fisher='mc'"), (4, "DenseGGN(fisher='mc'")]
)
def test_large_event_default_curvature(width, method):
    torch.manual_seed(0)
    model = _Large(width)
    x = torch.randn(2, 2, 6, 6)
    y = torch.randint(0, 65, (2, 6, 6))
    y[0, 0] = VOID
    lik = NoisyCategorical(class_dim=1, ignore_index=VOID)
    subset = lk.subsets.named("head.mean.*")

    assert 130 * 36 > lk.core.MAX_DENSE_EVENT

    post = lk.laplace(model, [(x, y)], lik, subset=subset, hyper_tuner=None)
    assert method in dict(post.provenance)["hessian_approx"]

    with pytest.raises(StructureError, match="MAX_DENSE_EVENT"):
        lik.output_hessian(model(x)).dense()

    with pytest.raises(CapabilityError):
        lk.laplace(model, [(x, y)], lik, subset=subset, hessian_approx=lk.KFAC(), hyper_tuner=None)


def test_save_load_roundtrip():
    model = _two_head()
    x, y = _data()
    lik = NoisyCategorical(class_dim=1, ignore_index=VOID, n_noise=7, seed=3)
    post = _fit(model, [(x, y)], lik, subset=lk.subsets.named("head.mean.*"))

    buf = io.BytesIO()
    lk.save(post, buf)
    buf.seek(0)

    assert lk.load(buf, model).likelihood == lik


# Fixes from the fit side's review.


_DTYPES = [torch.int64, torch.uint8, torch.bool, torch.float32]


@pytest.mark.parametrize("dtype", _DTYPES)
def test_check_targets_agrees_with_categorical(dtype):
    y = torch.zeros(N, dtype=dtype)

    try:
        lk.Categorical().check_targets(y)
    except ValueError:
        with pytest.raises(ValueError, match="NoisyCategorical"):
            NoisyCategorical().check_targets(y)
    else:
        NoisyCategorical().check_targets(y)


def test_target_mask_without_targets_names_noisy_categorical():
    lik = NoisyCategorical(class_dim=1, ignore_index=VOID)

    with pytest.raises(CapabilityError, match=r"NoisyCategorical\(ignore_index=255\)"):
        lik.target_mask(None)

    assert NoisyCategorical().target_mask(None) is None


@pytest.mark.parametrize("class_dim", [1, -1])
def test_dense_hessian_skips_the_padded_diagonal(monkeypatch, class_dim):
    f, _ = _outputs(class_dim)
    op = NoisyCategorical(class_dim=class_dim).output_hessian(f)
    want = op.dense()

    def padded(self):
        raise AssertionError("dense() called the padded diagonal")

    monkeypatch.setattr(type(op), "diagonal", padded)

    torch.testing.assert_close(op.dense(), want)


# The noisy predictive: `distribution`, `average`, `noisy_log_prob` and entropies.


def _noisy(mean: torch.Tensor, log_var: torch.Tensor, class_dim: int = -1) -> torch.Tensor:
    """Outputs from class-last halves, with the class axis moved to `class_dim`."""

    f = torch.cat([mean, log_var], -1)

    return f.movedim(-1, class_dim) if class_dim != -1 else f


def _hermite_sigmoid(gap: torch.Tensor, var: torch.Tensor) -> torch.Tensor:
    """`E[sigmoid(d)]` for `d ~ N(gap, var)`, by 64-point Gauss-Hermite quadrature."""

    x, w = np.polynomial.hermite.hermgauss(64)
    x = torch.as_tensor(x, dtype=gap.dtype)
    w = torch.as_tensor(w, dtype=gap.dtype)

    d = gap.unsqueeze(-1) + torch.sqrt(2 * var).unsqueeze(-1) * x

    return (w * torch.sigmoid(d)).sum(-1) / math.sqrt(math.pi)


def _two_class(seed: int = 4, positions: int = 3) -> tuple[torch.Tensor, torch.Tensor]:
    """Two-class halves `[N, positions, 2]` (class last): mean logits and log-variances."""

    g = torch.Generator().manual_seed(seed)
    mean = torch.randn(N, positions, 2, generator=g, dtype=DT) * 1.5
    log_var = torch.randn(N, positions, 2, generator=g, dtype=DT)

    return mean, log_var


def _quadrature_p1(mean: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
    """`p(y = 1)` of two classes: `E[sigmoid(d)]`, `d ~ N(m1 - m0, s0² + s1²)`."""

    gap = mean[..., 1] - mean[..., 0]
    var = log_var.exp().sum(-1)

    return _hermite_sigmoid(gap, var)


def _entropy(p: torch.Tensor) -> torch.Tensor:
    """The entropy of class-last probabilities, by hand."""

    return -torch.where(p > 0, p * p.log(), torch.zeros_like(p)).sum(-1)


def test_predictive_protocols():
    lik = NoisyCategorical()

    assert isinstance(lik, HasDistribution)
    assert isinstance(lik, HasSampleAverage)


@pytest.mark.parametrize("log_var", [-math.inf, -40.0])
def test_zero_noise_is_plain_softmax(log_var):
    g = torch.Generator().manual_seed(5)
    mean = torch.randn(N, C, HW, HW, generator=g, dtype=DT)
    f = torch.cat([mean, torch.full_like(mean, log_var)], 1)
    lik = NoisyCategorical(class_dim=1)

    want = torch.softmax(mean, 1).movedim(1, -1)
    torch.testing.assert_close(lik.distribution(f).probs, want, atol=1e-6, rtol=0)

    means = torch.randn(4, N, C, HW, HW, generator=g, dtype=DT)
    fs = torch.cat([means, torch.full_like(means, log_var)], 2)

    want = torch.softmax(means, 2).movedim(2, -1).mean(0)
    torch.testing.assert_close(lik.average(fs).probs, want, atol=1e-6, rtol=0)


def test_zero_noise_keeps_tiny_probabilities_in_log_space():
    """float32 logits [0, -120] with no noise: log p_1 is -120, not -inf."""

    mean = torch.tensor([[0.0, -120.0]])
    f = torch.cat([mean, torch.full_like(mean, -math.inf)], -1)
    want = torch.log_softmax(mean, -1)
    lik = NoisyCategorical()

    for d in (lik.distribution(f), lik.average(torch.stack([f, f, f]))):
        torch.testing.assert_close(d.log_prob(torch.tensor([1])), want[:, 1])
        torch.testing.assert_close(d.logits, want)


def test_distribution_draws_noise_on_the_cpu_whatever_the_default_device():
    """The fixed noise comes from a CPU generator, so it is drawn on the CPU.

    A default device of `meta` stands in for CUDA: an unpinned draw lands there.
    """

    g = torch.Generator().manual_seed(7)
    f = torch.randn(N, 2 * C, generator=g, dtype=DT)
    lik = NoisyCategorical()
    want = lik.distribution(f).logits

    with torch.device("meta"):
        got = lik.distribution(f).logits
        avg = lik.average(torch.stack([f, f])).logits

    assert got.device.type == "cpu"
    torch.testing.assert_close(got, want)
    torch.testing.assert_close(avg, want)


@pytest.mark.parametrize("log_var", [-math.inf, -80.0])
def test_check_likelihood_at_zero_noise(log_var):
    g = torch.Generator().manual_seed(6)
    mean = torch.randn(N, C, HW, HW, generator=g, dtype=DT)
    f = torch.cat([mean, torch.full_like(mean, log_var)], 1)
    _, y = _data()

    lk.testing.check_likelihood(NoisyCategorical(class_dim=1, ignore_index=VOID), f, y)


@pytest.mark.parametrize("class_dim", [1, -1])
def test_two_class_quadrature(class_dim):
    mean, log_var = _two_class()
    lik = NoisyCategorical(class_dim=class_dim, n_noise=20_000)

    got = lik.distribution(_noisy(mean, log_var, class_dim)).probs

    # 20k antithetic draws: the MC error is about 0.003 at most.
    assert got.shape == (N, 3, 2)
    torch.testing.assert_close(got[..., 1], _quadrature_p1(mean, log_var), atol=0.01, rtol=0)


@pytest.mark.parametrize("gap", [0.5, 2.0])
@pytest.mark.parametrize("sigma", [1.0, 3.0])
def test_default_n_noise_accuracy(gap, sigma):
    mean = torch.tensor([[0.0, gap]], dtype=DT)
    log_var = torch.full((1, 2), 2 * math.log(sigma), dtype=DT)

    got = NoisyCategorical().distribution(_noisy(mean, log_var)).probs

    torch.testing.assert_close(got[:, 1], _quadrature_p1(mean, log_var), atol=0.05, rtol=0)


def test_three_class_brute_force():
    mean = torch.tensor([[0.3, -0.5, 1.0]], dtype=DT)
    sigma = torch.tensor([[0.5, 1.5, 2.5]], dtype=DT)
    lik = NoisyCategorical(n_noise=8_000)

    got = lik.distribution(_noisy(mean, 2 * sigma.log())).probs

    g = torch.Generator().manual_seed(7)
    eps = torch.randn(400_000, 3, generator=g, dtype=DT)
    want = torch.softmax(mean + sigma * eps, -1).mean(0, keepdim=True)

    # 400k draws for the reference, 20k antithetic ones for `distribution`: errors ~0.003.
    torch.testing.assert_close(got, want, atol=0.01, rtol=0)


def test_antithetic_pairs():
    mean = torch.full((N, 2), 0.7, dtype=DT)
    log_var = torch.full((N, 2), 1.0, dtype=DT)
    f = _noisy(mean, log_var)

    even = NoisyCategorical(n_noise=16).distribution(f).probs
    torch.testing.assert_close(even, torch.full_like(even, 0.5), atol=1e-6, rtol=0)

    odd = NoisyCategorical(n_noise=7).distribution(f).probs
    assert torch.isfinite(odd).all()
    assert ((odd - 0.5).abs() <= 1 / 7).all()


def test_distribution_is_deterministic():
    f = torch.randn(N, 2 * C, HW, HW, generator=torch.Generator().manual_seed(8), dtype=DT)
    lik = NoisyCategorical(class_dim=1)

    d = lik.distribution(f)

    assert type(d) is torch.distributions.Categorical
    assert d.probs.shape == (N, HW, HW, C)
    assert torch.equal(d.probs, lik.distribution(f).probs)

    other = lk.replace(lik, seed=1).distribution(f).probs
    assert not torch.allclose(d.probs, other)


def test_noise_is_shared_over_the_batch():
    f = torch.randn(N, 2 * C, 2, generator=torch.Generator().manual_seed(9), dtype=DT)
    f[1] = f[0]
    f[:, :, 1] = f[:, :, 0]
    lik = NoisyCategorical(class_dim=1)

    probs = lik.distribution(f).probs

    for i in range(N):
        torch.testing.assert_close(probs[i], lik.distribution(f[i : i + 1]).probs[0])

    torch.testing.assert_close(probs[1], probs[0])

    # The noise differs between positions, so equal outputs at two positions differ.
    assert not torch.allclose(probs[:, 0], probs[:, 1])


def test_average_is_mixture():
    g = torch.Generator().manual_seed(10)
    fs = torch.randn(20, N, 2 * C, 2, generator=g, dtype=DT)
    lik = NoisyCategorical(class_dim=1)

    want = torch.stack([lik.distribution(f).probs for f in fs]).mean(0)

    torch.testing.assert_close(lik.average(fs).probs, want, atol=1e-6, rtol=0)


def test_distribution_checks_outputs():
    lik = NoisyCategorical()
    odd = torch.zeros(4, 5)

    with pytest.raises(StructureError, match="NoisyCategorical"):
        lik.distribution(odd)

    with pytest.raises(StructureError, match="NoisyCategorical"):
        lik.average(odd.expand(2, 4, 5))

    with pytest.raises(StructureError, match="NoisyCategorical"):
        lik.noisy_log_prob(odd, torch.zeros(4, dtype=torch.long))


def test_entropies_checks_outputs():
    # Draws [S, N] with no class axis: the batch must not be read as the classes.
    with pytest.raises(StructureError, match="NoisyCategorical"):
        lk.predictive.entropies(NoisyCategorical(), torch.zeros(4, 2))


def test_noisy_log_prob():
    g = torch.Generator().manual_seed(11)
    mean = torch.randn(N, 2, 2, generator=g, dtype=DT) * 0.3
    log_var = torch.randn(N, 2, 2, generator=g, dtype=DT) * 0.5
    f = _noisy(mean, log_var).requires_grad_()
    y = torch.randint(0, 2, (N, 2), generator=g)
    lik = NoisyCategorical(n_noise=8_000)

    lp = lik.noisy_log_prob(f, y, generator=torch.Generator().manual_seed(0))

    p1 = _quadrature_p1(mean, log_var)
    want = torch.where(y == 1, p1, 1 - p1)

    # The draws come in antithetic pairs. Here a pair's mean has a standard deviation of at
    # most 0.15 p, so 4000 pairs give log p a standard deviation of at most
    # 0.15 / sqrt(4000) < 0.0024: the tolerance is four of them.
    assert lp.shape == (N, 2)
    assert (want > 0.25).all()
    torch.testing.assert_close(lp.detach(), want.log(), atol=0.01, rtol=0)

    (grad,) = torch.autograd.grad(lp.sum(), f)
    assert grad[..., 2:].abs().max() > 1e-3

    # Fresh noise per call, repeatable with a seeded generator, from a CPU generator.
    small = NoisyCategorical()
    f = f.detach()

    assert not torch.equal(small.noisy_log_prob(f, y), small.noisy_log_prob(f, y))

    a = small.noisy_log_prob(f, y, generator=torch.Generator().manual_seed(1))
    b = small.noisy_log_prob(f, y, generator=torch.Generator().manual_seed(1))
    assert torch.equal(a, b)


@pytest.mark.parametrize("class_dim", [-1, 1])
def test_noisy_log_prob_values_and_gradients_by_hand(class_dim):
    """The same draws by hand, every logit kept for backward: equal values and gradients."""

    g = torch.Generator().manual_seed(21)
    shape = (N, 2 * C) if class_dim == -1 else (N, 2 * C, HW, HW)
    f = (torch.randn(shape, generator=g, dtype=DT) * 0.5).requires_grad_()
    y = torch.randint(0, C, (N,) if class_dim == -1 else (N, HW, HW), generator=g)
    lik = NoisyCategorical(class_dim=class_dim, n_noise=5)

    lp = lik.noisy_log_prob(f, y, generator=torch.Generator().manual_seed(3))
    (grad,) = torch.autograd.grad(lp.sum(), f)

    # By hand: the noise draws in order from the spawned generator, pairs then one more.
    mean, log_var = f.chunk(2, class_dim)
    mean, sigma = mean.movedim(class_dim, -1), (0.5 * log_var).exp().movedim(class_dim, -1)
    gen = lk.core.spawn_generator(torch.Generator().manual_seed(3))
    eps = [torch.randn(mean.shape, generator=gen, dtype=DT) for _ in range(3)]
    logits = [mean + sigma * eps[0], mean - sigma * eps[0]]
    logits += [mean + sigma * eps[1], mean - sigma * eps[1], mean + sigma * eps[2]]
    at = torch.stack([torch.log_softmax(z, -1).gather(-1, y.unsqueeze(-1))[..., 0] for z in logits])
    want = torch.logsumexp(at, 0) - math.log(5)
    (want_grad,) = torch.autograd.grad(want.sum(), f)

    torch.testing.assert_close(lp, want)
    torch.testing.assert_close(grad, want_grad)

    with torch.no_grad():
        again = lik.noisy_log_prob(f, y, generator=torch.Generator().manual_seed(3))

    assert torch.equal(again, lp.detach())


def _saved_for_backward(n_noise: int, f: torch.Tensor, y: torch.Tensor) -> int:
    """Bytes autograd keeps for the backward of `noisy_log_prob`, each storage once."""

    saved: dict[int, int] = {}

    def pack(t: torch.Tensor) -> torch.Tensor:
        storage = t.untyped_storage()
        saved[storage.data_ptr()] = storage.nbytes()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        lp = NoisyCategorical(class_dim=1, n_noise=n_noise).noisy_log_prob(
            f, y, generator=torch.Generator().manual_seed(0)
        )

    lp.sum().backward()

    return sum(saved.values())


def test_noisy_log_prob_with_gradients_keeps_no_logits_per_draw():
    """With gradients on, each extra draw keeps one value per position, not its logits."""

    classes, hw = 50, 16
    g = torch.Generator().manual_seed(22)
    f = torch.randn(N, 2 * classes, hw, hw, generator=g).requires_grad_()
    y = torch.randint(0, classes, (N, hw, hw), generator=g)
    per_position = N * hw * hw * f.element_size()

    grow = _saved_for_backward(16, f, y) - _saved_for_backward(2, f, y)

    # 7 more pairs of draws: each keeps the running sum and the generator's state (5 KB
    # on the CPU), far below one draw's logits, `classes * per_position` bytes.
    assert grow <= 7 * (per_position + 8192)
    assert grow < classes * per_position


class _PeakLive(TorchDispatchMode):
    """The most bytes alive at once in new storages that ops make, freed or not."""

    def __init__(self) -> None:
        super().__init__()
        self.live: dict[int, int] = {}
        self.peak = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))

        for t in out if isinstance(out, tuple | list) else (out,):
            ptr = t.untyped_storage().data_ptr() if isinstance(t, Tensor) else 0

            if ptr and ptr not in self.live:
                self.live[ptr] = t.untyped_storage().nbytes()
                weakref.finalize(t.untyped_storage(), self.live.pop, ptr, None)
                self.peak = max(self.peak, sum(self.live.values()))

        return out


def _peak_forward_backward(n_noise: int, f: Tensor, y: Tensor) -> int:
    lik = NoisyCategorical(class_dim=1, n_noise=n_noise)

    with _PeakLive() as mem:
        loss = -lik.noisy_log_prob(f, y, generator=torch.Generator().manual_seed(3)).mean()
        loss.backward()

    f.grad = None

    return mem.peak


def test_noisy_log_prob_peak_memory_with_gradients_does_not_hold_logits_per_draw():
    """Forward and backward together: the peak grows by per-pair sums, not by logits."""

    classes, hw = 50, 16
    g = torch.Generator().manual_seed(23)
    f = torch.randn(N, 2 * classes, hw, hw, generator=g).requires_grad_()
    y = torch.randint(0, classes, (N, hw, hw), generator=g)
    per_position = N * hw * hw * f.element_size()

    # From two pairs on, the backward's recompute of one pair is a fixed transient.
    grow = _peak_forward_backward(16, f, y) - _peak_forward_backward(4, f, y)

    # 6 more pairs: running sums, their gradients and generator states, never a draw's
    # logits, which alone take `classes * per_position` bytes.
    assert grow <= 6 * (2 * per_position + 8192)
    assert grow < classes * per_position


def test_noisy_log_prob_void():
    f = torch.randn(N, 2 * C, HW, HW, generator=torch.Generator().manual_seed(12), dtype=DT)
    _, y = _data()
    lik = NoisyCategorical(class_dim=1, ignore_index=VOID)

    lp = lik.noisy_log_prob(f, y, generator=torch.Generator().manual_seed(2))
    at_zero = lik.noisy_log_prob(
        f, torch.where(y == VOID, 0, y), generator=torch.Generator().manual_seed(2)
    )

    assert torch.isfinite(lp).all()
    torch.testing.assert_close(lp[y == VOID], at_zero[y == VOID])
    torch.testing.assert_close(lp, at_zero)

    assert torch.isfinite(-lp[y != VOID].mean())


def test_noisy_log_prob_docstring_training_loop():
    """The noise-head loop of the `noisy_log_prob` docstring, an all-void batch included.

    The body holds a BatchNorm: its parameters and running statistics stay as they were.
    """

    model = _two_head()
    model.body = nn.Sequential(nn.Conv2d(2, 4, 1), nn.BatchNorm2d(4)).to(DT)
    head = model.head
    nn.init.constant_(head.noise.bias, -5.0)
    x, y = _data()
    batches = [(x, y), (x, torch.full_like(y, VOID))]
    before = {k: v.clone() for k, v in model.state_dict().items()}

    lik = NoisyCategorical(class_dim=1, ignore_index=VOID)
    model.requires_grad_(False)
    head.noise.requires_grad_(True)
    model.eval()
    head.noise.train()
    opt = torch.optim.Adam(head.noise.parameters())
    steps = 0

    for xb, yb in batches:
        mask = lik.target_mask(yb)

        if not mask.any():
            continue  # only void pixels: nothing to learn from

        loss = -lik.noisy_log_prob(model(xb), yb)[mask].mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        steps += 1

    assert steps == 1

    after = model.state_dict()
    assert {"body.1.running_mean", "body.1.running_var", "body.1.num_batches_tracked"} <= set(after)

    for k, v in after.items():
        assert torch.equal(v, before[k]) != k.startswith("head.noise."), k


@pytest.mark.parametrize("log_var", [-math.inf, math.log(torch.finfo(torch.float32).max), math.inf])
def test_extreme_log_variance_is_finite(log_var):
    mean = torch.randn(N, C, generator=torch.Generator().manual_seed(13))
    lik = NoisyCategorical()

    probs = lik.distribution(_noisy(mean, torch.full_like(mean, log_var))).probs

    assert probs.dtype == torch.float32
    assert torch.isfinite(probs).all()
    torch.testing.assert_close(probs.sum(-1), torch.ones(N), atol=1e-5, rtol=0)

    bound = math.log(torch.finfo(torch.float32).max)
    at_bound = lik.distribution(_noisy(mean, torch.full_like(mean, bound))).probs

    if log_var >= bound:
        assert torch.equal(probs, at_bound)


def test_nan_log_variance_raises():
    mean = torch.randn(N, C, generator=torch.Generator().manual_seed(13))
    log_var = torch.zeros(N, C)
    log_var[0, 0] = math.nan

    with pytest.raises(ValueError):
        NoisyCategorical().distribution(_noisy(mean, log_var))


class _Recorded(TorchDispatchMode):
    """The dtypes and the largest size, in entries, of the tensors any op makes."""

    def __init__(self) -> None:
        super().__init__()

        self.dtypes: set[torch.dtype] = set()
        self.numel = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))

        for t in out if isinstance(out, tuple | list) else (out,):
            if isinstance(t, torch.Tensor):
                self.dtypes.add(t.dtype)
                self.numel = max(self.numel, t.numel())

        return out


def test_dtypes():
    g = torch.Generator().manual_seed(14)
    mean = torch.randn(N, C, HW, generator=g)
    log_var = torch.rand(N, C, HW, generator=g) * 30
    lik = NoisyCategorical(class_dim=1)

    f = torch.cat([mean, log_var], 1)

    assert lik.distribution(f.double()).probs.dtype == torch.float64

    half = lik.distribution(f.bfloat16()).probs
    assert half.dtype == torch.float32
    assert torch.isfinite(half).all()

    with _Recorded() as rec:
        probs = lik.distribution(f).probs
        lik.noisy_log_prob(f, torch.zeros(N, HW, dtype=torch.long))

    assert probs.dtype == torch.float32
    assert torch.float64 not in rec.dtypes


def test_noisy_log_prob_checks_targets():
    f, y = _outputs(-1)

    with pytest.raises(ValueError, match="NoisyCategorical"):
        NoisyCategorical().noisy_log_prob(f, y + 0.7)


@pytest.mark.parametrize("label", [VOID, C, -1])
def test_noisy_log_prob_refuses_labels_out_of_range(label):
    f = torch.randn(N, 2 * C, HW, HW, generator=torch.Generator().manual_seed(16), dtype=DT)
    _, y = _data()
    y = torch.where(y == VOID, 0, y)
    y[1, 2, 3] = label

    # Without ignore_index, a void label is out of range, and the error names the fix.
    with pytest.raises(ValueError, match="ignore_index="):
        NoisyCategorical(class_dim=1).noisy_log_prob(f, y)


def test_noisy_log_prob_memory_flat_in_noise():
    f = torch.randn(N, 2 * C, HW, HW, generator=torch.Generator().manual_seed(15))
    y = torch.zeros(N, HW, HW, dtype=torch.long)
    largest = []

    for n_noise in (4, 64):
        with _Recorded() as rec:
            lp = NoisyCategorical(class_dim=1, n_noise=n_noise).noisy_log_prob(f, y)

        assert lp.shape == (N, HW, HW)
        largest.append(rec.numel)

    assert largest[0] == largest[1]


def test_distribution_memory_flat_in_noise():
    f = torch.randn(N, 2 * C, HW, HW, generator=torch.Generator().manual_seed(15))
    largest = []

    for n_noise in (4, 64):
        with _Recorded() as rec:
            probs = NoisyCategorical(class_dim=1, n_noise=n_noise).distribution(f).probs

        assert probs.shape == (N, HW, HW, C)
        largest.append(rec.numel)

    assert largest[0] == largest[1]


def _draws(log_var: float | None = None, s: int = 6) -> torch.Tensor:
    """Output draws `[S, N, 2C, H, W]`."""

    g = torch.Generator().manual_seed(16)
    mean = torch.randn(s, N, C, HW, HW, generator=g, dtype=DT) * 2
    noise = torch.randn(s, N, C, HW, HW, generator=g, dtype=DT) * 0.5

    if log_var is not None:
        noise = torch.full_like(noise, log_var)

    return torch.cat([mean, noise], 2)


def test_entropies_identities():
    lik = NoisyCategorical(class_dim=1)
    h = lk.predictive.entropies(lik, _draws())

    for v in (h.total, h.aleatoric, h.epistemic):
        assert v.shape == (N, HW, HW)
        assert (v >= 0).all()

    assert (h.total <= math.log(C) + 1e-6).all()

    # The epistemic part is clamped at 0, which needs aleatoric <= total.
    assert (h.aleatoric <= h.total + 1e-6).all()
    torch.testing.assert_close(h.total, h.aleatoric + h.epistemic, atol=1e-6, rtol=0)

    # Identical draws: no epistemic part, and the aleatoric part is the noisy entropy.
    f = _draws()[0]

    for s in (6, 1):
        h = lk.predictive.entropies(lik, f.expand(s, *f.shape))
        want = _entropy(lik.distribution(f).probs)

        torch.testing.assert_close(h.epistemic, torch.zeros_like(want), atol=1e-6, rtol=0)
        torch.testing.assert_close(h.aleatoric, want, atol=1e-6, rtol=0)


def test_entropies_zero_noise_matches_plain():
    f = _draws(log_var=-40.0)

    got = lk.predictive.entropies(NoisyCategorical(class_dim=1), f)
    want = lk.predictive.entropies(lk.Categorical(class_dim=1), f[:, :, :C])

    for field in ("total", "aleatoric", "epistemic"):
        torch.testing.assert_close(getattr(got, field), getattr(want, field), atol=1e-5, rtol=0)


def test_entropies_noise_goes_to_aleatoric():
    lik = NoisyCategorical(class_dim=1)

    quiet = lk.predictive.entropies(lik, _draws(log_var=-40.0))
    noisy = lk.predictive.entropies(lik, _draws(log_var=2.0))

    assert (noisy.aleatoric > quiet.aleatoric).all()
    assert noisy.epistemic.mean() <= quiet.epistemic.mean()
