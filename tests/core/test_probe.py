import re
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.autograd.function import once_differentiable
from torch.distributions import Distribution, Normal

from laplacekit.core import (
    Batch,
    Capabilities,
    CapabilityError,
    HasOutputCheck,
    ModelFn,
    Requirements,
    Selection,
    StructureError,
    fit_curvature,
    is_transformed,
    probe,
    replace,
    select,
)
from laplacekit.curvature import DenseGGN
from laplacekit.likelihoods import Categorical, Gaussian


class Gauss:
    def log_prob(self, f: Tensor, y: Tensor, /) -> Tensor:
        return self.distribution(f).log_prob(y)

    def distribution(self, f: Tensor, /) -> Distribution:
        return Normal(f, 1.0)


def _batch(shape: tuple[int, ...] = (4, 3)) -> Batch:
    return Batch(inputs=torch.randn(*shape), targets=torch.randn(shape[0], 2))


def test_mlp_supports_everything() -> None:
    m = nn.Sequential(nn.Linear(3, 5), nn.Tanh(), nn.Linear(5, 2))
    caps = probe(ModelFn.from_module(m), Gauss(), _batch())

    assert caps.vjp and caps.vjp_twice and caps.jvp and caps.vmap
    assert caps.module_order == ("0", "2")
    assert caps.hooked == frozenset({"0", "2"})
    assert not caps.failures


def test_inplace_breaks_vmap() -> None:
    class InPlace(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(3, 2)

        def forward(self, x: Tensor) -> Tensor:
            h = self.lin.bias * 1.0  # not batched under vmap
            h.add_(self.lin(x).sum(0))  # in-place write of a per-example value

            return h.expand(x.shape[0], 2)

    caps = probe(ModelFn.from_module(InPlace()), Gauss(), _batch())

    assert caps.vjp
    assert not caps.vmap
    assert caps.failures["vmap"].startswith("RuntimeError")
    assert "broadcast shape" in caps.failures["vmap"]
    unlabeled = probe(ModelFn.from_module(InPlace()), Gauss(), Batch(inputs=torch.randn(4, 3)))

    assert not unlabeled.vmap


class Attn(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(3, 2)

    def forward(self, x: Tensor) -> Tensor:
        h = self.lin(x).reshape(x.shape[0], 1, 2)
        return F.scaled_dot_product_attention(h, h, h).reshape(x.shape[0], 2)


@pytest.mark.filterwarnings("ignore:There is a performance drop")
def test_sdpa_has_no_jvp() -> None:
    caps = probe(ModelFn.from_module(Attn()), Gauss(), _batch())

    assert not caps.jvp
    assert "jvp" in caps.failures

    with pytest.raises(CapabilityError, match=r"(?s)Linearized.*jvp"):
        caps.check(Requirements(jvp=True), "Linearized(strategy='forward-mode')")


@pytest.mark.filterwarnings("ignore:There is a performance drop")
def test_sdpa_has_no_double_vjp() -> None:
    """SDPA's backward has no derivative, so J t from two VJPs fails while one VJP works."""

    caps = probe(ModelFn.from_module(Attn()), Gauss(), _batch())

    assert caps.vjp
    assert not caps.vjp_twice
    assert "not implemented" in caps.failures["vjp_twice"]

    with pytest.raises(CapabilityError, match="vjp_twice"):
        caps.check(Requirements(vjp_twice=True), "sampled outputs")


class _Square(torch.autograd.Function):
    """x^2 with a backward that is not differentiable itself."""

    @staticmethod
    def forward(x: Tensor) -> Tensor:
        return x * x

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Tensor], output: Tensor) -> None:
        ctx.save_for_backward(inputs[0])

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, g: Tensor) -> Tensor:
        (x,) = ctx.saved_tensors

        return 2 * x * g


class _OnceDifferentiable(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(3, 2)

    def forward(self, x: Tensor) -> Tensor:
        return _Square.apply(self.lin(x))


def test_once_differentiable_function_has_no_double_vjp() -> None:
    """Its double VJP silently returns zeros; the probe compares it with the plain VJP."""

    caps = probe(ModelFn.from_module(_OnceDifferentiable()), Gauss(), _batch())

    assert caps.vjp
    assert not caps.vjp_twice
    assert "vjp_twice" in caps.failures


def test_mlp_has_double_vjp() -> None:
    m = nn.Sequential(nn.Linear(3, 5), nn.Tanh(), nn.Linear(5, 2))

    assert probe(ModelFn.from_module(m), Gauss(), _batch()).vjp_twice
    assert not probe(ModelFn.from_module(m), Gauss(), _batch(), params={}).vjp_twice


@pytest.mark.filterwarnings("ignore:There is a performance drop")
def test_one_of_satisfied_by_vjp() -> None:
    caps = probe(ModelFn.from_module(Attn()), Gauss(), _batch())
    req = Requirements(one_of=(Requirements(jvp=True), Requirements(vjp=True)))

    assert req.satisfies(caps)
    caps.check(req, "x")


def test_probe_leaves_module_untouched() -> None:
    m = nn.Sequential(nn.Linear(3, 5), nn.Linear(5, 2))
    m[1].weight.requires_grad_(False)
    before = {k: (v.detach().clone(), v.requires_grad) for k, v in m.named_parameters()}
    probe(ModelFn.from_module(m), Gauss(), _batch())

    for k, v in m.named_parameters():
        assert torch.equal(v, before[k][0])
        assert v.requires_grad == before[k][1]

    assert not any(h for mod in m.modules() for h in mod._forward_hooks)


def test_unlabeled_batch_still_probes_vmap() -> None:
    m = nn.Sequential(nn.Linear(3, 5), nn.Tanh(), nn.Linear(5, 2))
    caps = probe(ModelFn.from_module(m), Gauss(), Batch(inputs=torch.randn(4, 3)))

    assert caps.vmap
    assert "vmap" not in caps.failures


def test_hooks_removed_when_order_pass_raises() -> None:
    class Flaky(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(3, 2)
            self.calls = 0

        def forward(self, x: Tensor) -> Tensor:
            out = self.lin(x)

            if not torch.is_grad_enabled() and not torch._C._functorch.is_functorch_wrapped_tensor(
                x
            ):
                raise RuntimeError("boom")

            return out

    m = Flaky()
    caps = probe(ModelFn.from_module(m), Gauss(), _batch())

    assert caps.failures["module_order"].startswith("RuntimeError: boom")
    assert not any(mod._forward_hooks for mod in m.modules())


def test_probe_emits_no_jit_future_warning() -> None:
    import warnings

    m = nn.Sequential(nn.Linear(3, 5), nn.Tanh(), nn.Linear(5, 2))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        probe(ModelFn.from_module(m), Gauss(), _batch())

    assert not [w for w in caught if issubclass(w.category, FutureWarning)]


class _FunctionalProj(nn.Module):
    """Uses `proj.weight` through `F.linear`, so no hook on `proj` fires."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(3, 4)
        self.proj = nn.Linear(4, 2)

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(torch.tanh(self.fc(x)), self.proj.weight, self.proj.bias)


def test_hooked_skips_layer_used_without_call() -> None:
    caps = probe(ModelFn.from_module(_FunctionalProj()), Gauss(), _batch())

    assert caps.hooked == frozenset({"fc"})
    assert "proj" not in caps.hooked

    req = Requirements(hooks=(nn.Linear,))
    caps.check(req, "KFAC", blocks=["fc"])

    with pytest.raises(CapabilityError, match="KFAC") as e:
        caps.check(req, "KFAC", blocks=["fc", "proj"])

    assert "proj" in str(e.value) and "fc" not in str(e.value).replace("KFAC", "")


def test_hooked_layers_with_custom_param() -> None:
    class Mixed(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(3, 2)
            self.scale = nn.Parameter(torch.ones(2))
            self.norm = nn.LayerNorm(2)

        def forward(self, x: Tensor) -> Tensor:
            return self.norm(self.lin(x)) * self.scale

    caps = probe(ModelFn.from_module(Mixed()), Gauss(), _batch())

    assert caps.hooked == frozenset({"lin", "norm"})

    with pytest.raises(CapabilityError) as e:
        caps.check(Requirements(hooks=(nn.Linear,)), "KFAC", blocks=["lin", "scale", "norm"])

    assert "scale" in str(e.value) and "norm" in str(e.value)


def test_hooked_conv2d_and_type_filter() -> None:
    m = nn.Sequential(nn.Conv2d(1, 2, 3), nn.Flatten(), nn.Linear(2 * 2 * 2, 2))
    caps = probe(ModelFn.from_module(m), Gauss(), _batch((4, 1, 4, 4)))

    assert caps.hooked == frozenset({"0", "2"})

    caps.check(Requirements(hooks=(nn.Linear, nn.Conv2d)), "KFAC", blocks=["0", "2"])

    with pytest.raises(CapabilityError, match="0"):
        caps.check(Requirements(hooks=(nn.Linear,)), "KFAC", blocks=["0", "2"])


class _Norms(nn.Module):
    """Conv1d, GroupNorm and BatchNorm1d on `[N, C, L]`, LayerNorm and RMSNorm on `[N, L, C]`."""

    def __init__(self) -> None:
        super().__init__()

        self.conv = nn.Conv1d(2, 4, 3, stride=2, padding=1)
        self.group = nn.GroupNorm(2, 4)
        self.batch = nn.BatchNorm1d(4)
        self.layer = nn.LayerNorm(4)
        self.rms = nn.RMSNorm(4)
        self.head = nn.Linear(12, 3)

    def forward(self, x: Tensor) -> Tensor:
        h = torch.tanh(self.batch(self.group(self.conv(x))))
        h = self.rms(torch.tanh(self.layer(h.transpose(1, 2))))

        return self.head(h.flatten(1))


def test_hooked_types_are_those_hessiankit_has_rules_for() -> None:
    """A guard: when hessiankit adds a layer rule, the probe must learn to record it.

    `nn.Embedding` is left out: its rule takes token ids, which KFAC, EKFAC and the hooked
    diagonal's reductions don't, so embeddings stay on the autograd path.
    """

    from laplacekit._hessiankit import hk
    from laplacekit.core.probe import _HOOKED

    assert set(_HOOKED) == set(hk.DEFAULT_RULES) - {nn.Embedding}


def test_hooked_norms_and_conv1d_positions_are_hessiankit_s() -> None:
    """Each layer's positions per example are the `T` of hessiankit's rule for it."""

    from laplacekit._hessiankit import hk

    m = _Norms().eval()
    x = torch.randn(4, 2, 6)
    caps = probe(ModelFn.from_module(m), Categorical(), Batch(x, torch.randint(0, 3, (4,))))

    seen: dict[str, Tensor] = {}
    handles = [
        mod.register_forward_pre_hook(lambda _, a, n=n: seen.setdefault(n, a[0][:2]))
        for n, mod in m.named_children()
    ]

    with torch.no_grad():
        m(x)

    for h in handles:
        h.remove()

    assert caps.hooked_types == {n: type(mod) for n, mod in m.named_children()}
    assert caps.hooked_calls == dict.fromkeys(caps.hooked_types, 1)
    assert caps.hooked_rows == dict.fromkeys(caps.hooked_types, 1)

    for n, mod in m.named_children():
        t = hk.DEFAULT_RULES[type(mod)].inputs(mod, seen[n]).shape[1]

        assert caps.hooked_positions[n] == t, n

    assert caps.hooked_positions == {
        "conv": 3,
        "group": 3,
        "batch": 3,
        "layer": 3,
        "rms": 3,
        "head": 1,
    }


def test_hooked_skips_batch_norm_on_batch_statistics() -> None:
    """A BatchNorm in training mode, or without running statistics, couples the examples."""

    m = nn.Sequential(nn.Linear(3, 4), nn.BatchNorm1d(4), nn.Linear(4, 2))
    batch = _batch()

    assert probe(ModelFn.from_module(m.train()), Gauss(), batch).hooked == {"0", "2"}
    assert probe(ModelFn.from_module(m.eval()), Gauss(), batch).hooked == {"0", "1", "2"}

    m[1] = nn.BatchNorm1d(4, track_running_stats=False)

    assert probe(ModelFn.from_module(m.eval()), Gauss(), batch).hooked == {"0", "2"}


def test_hooked_positions_only_for_inputs_the_layer_s_rule_takes() -> None:
    """A LayerNorm on one example's `[D]`, with no batch axis, gets no positions."""

    class Whole(nn.Module):
        def __init__(self) -> None:
            super().__init__()

            self.lin = nn.Linear(3, 2)
            self.norm = nn.LayerNorm(2)

        def forward(self, x: Tensor) -> Tensor:
            h = self.lin(x)

            return h + self.norm(h[0])

    batch = Batch(inputs=torch.randn(4, 3), targets=torch.randn(4, 2))
    caps = probe(ModelFn.from_module(Whole()), Gauss(), batch)

    assert caps.hooked == {"lin", "norm"}
    assert "norm" not in caps.hooked_positions and caps.hooked_positions["lin"] == 1


def test_hooked_calls_count_each_forward() -> None:
    class Twice(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(3, 3)
            self.out = nn.Linear(3, 2)

        def forward(self, x: Tensor) -> Tensor:
            return self.out(self.lin(self.lin(x)))

    caps = probe(ModelFn.from_module(Twice()), Gauss(), _batch())

    assert caps.hooked_calls == {"lin": 2, "out": 1}


def test_hooked_ndim_and_positions_of_a_sequence_linear() -> None:
    m = nn.Sequential(nn.Linear(3, 5), nn.Tanh(), nn.Linear(5, 4))
    batch = Batch(inputs=torch.randn(4, 7, 3), targets=torch.randint(0, 4, (4, 7)))
    caps = probe(ModelFn.from_module(m), Categorical(), batch)

    assert caps.hooked_ndim == {"0": 3, "2": 3}
    assert caps.hooked_positions == {"0": 7, "2": 7}
    assert caps.output_positions == 7


def test_hooked_positions_of_a_strided_conv() -> None:
    m = nn.Sequential(nn.Conv2d(1, 2, 3, stride=2, padding=1), nn.Flatten(), nn.Linear(32, 3))
    batch = Batch(inputs=torch.randn(4, 1, 8, 8), targets=torch.randint(0, 3, (4,)))
    caps = probe(ModelFn.from_module(m), Categorical(), batch)

    assert caps.hooked_ndim == {"0": 4, "2": 2}
    assert caps.hooked_positions == {"0": 16, "2": 1}
    assert caps.output_positions == 1


def test_output_positions_without_the_class_axis() -> None:
    m = nn.Sequential(nn.Conv2d(2, 3, 1))
    batch = Batch(inputs=torch.randn(4, 2, 5, 5), targets=torch.randint(0, 3, (4, 5, 5)))
    caps = probe(ModelFn.from_module(m), Categorical(class_dim=1), batch)

    assert caps.hooked_positions == {"0": 25}
    assert caps.output_positions == 25


def test_output_positions_of_an_mlp_classifier() -> None:
    m = nn.Sequential(nn.Linear(3, 5), nn.Tanh(), nn.Linear(5, 4))
    batch = Batch(inputs=torch.randn(4, 3), targets=torch.randint(0, 4, (4,)))
    caps = probe(ModelFn.from_module(m), Categorical(), batch)

    assert caps.hooked_positions == {"0": 1, "2": 1}
    assert caps.output_positions == 1


def test_output_positions_unknown_without_event_axes_or_one_tensor() -> None:
    m = nn.Sequential(nn.Linear(3, 5), nn.Tanh(), nn.Linear(5, 2))

    assert probe(ModelFn.from_module(m), Gauss(), _batch()).output_positions is None

    class Dict(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(3, 4)

        def forward(self, x: Tensor) -> dict[str, Tensor]:
            return {"a": self.lin(x)}

    batch = Batch(inputs=torch.randn(4, 3), targets={"a": torch.randint(0, 4, (4,))})
    caps = probe(ModelFn.from_module(Dict()), {"a": Categorical()}, batch)

    assert caps.output_positions is None


def test_hooked_rows_per_example() -> None:
    m = nn.Sequential(nn.Linear(3, 5), nn.Tanh(), nn.Linear(5, 2))

    assert probe(ModelFn.from_module(m), Gauss(), _batch()).hooked_rows == {"0": 1, "2": 1}

    # Both sides of a pair through one call: the layers see 2 rows per example.
    def pairs(p: Any, x: Tensor) -> Tensor:
        r = torch.func.functional_call(m, p, (torch.cat([x, -x]),))

        return r[: x.shape[0]] - r[x.shape[0] :]

    caps = probe(ModelFn(pairs, m), Gauss(), _batch())

    assert caps.hooked_rows == {"0": 2, "2": 2}


def test_hooked_rows_hold_for_one_example() -> None:
    """Rows per example must not depend on the batch size. A sequence-first layer sees `T`
    rows for any number of examples: `T / 2` on the probe's two examples, `T` on one. It
    gets no entry. A layer on flattened tokens sees `T` rows per example on both."""

    class SeqFirst(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.seq = nn.Linear(3, 4)
            self.flat = nn.Linear(3, 4)
            self.head = nn.Linear(4, 2)

        def forward(self, x: Tensor) -> Tensor:
            n, t, d = x.shape
            seq = self.seq(x.transpose(0, 1)).mean(0)
            flat = self.flat(x.reshape(n * t, d)).reshape(n, t, -1).mean(1)

            return self.head(seq + flat)

    caps = probe(ModelFn.from_module(SeqFirst()), Gauss(), _batch((4, 8, 3)))

    assert caps.hooked == frozenset({"seq", "flat", "head"})
    assert caps.hooked_rows == {"flat": 8, "head": 1}

    # One example: rows per example and a fixed dim 0 look the same, so only the layers
    # with one row keep an entry.
    one = probe(ModelFn.from_module(SeqFirst()), Gauss(), _batch((1, 8, 3)))

    assert one.hooked_rows == {"head": 1}


class _FixedDim0(nn.Module):
    """Layers whose dim 0 is 2 for any number of examples: `[2, N, 3]` and `[T=2, N, 3]`."""

    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(3)
        self.sides = nn.Linear(3, 4)
        self.seq = nn.Linear(3, 4)
        self.head = nn.Linear(4, 2)

    def forward(self, x: Tensor) -> Tensor:
        sides = self.sides(self.norm(torch.stack([x[:, 0], x[:, 1]]))).sum(0)
        seq = self.seq(x.transpose(0, 1)).mean(0)

        return self.head(torch.tanh(sides + seq))


def test_hooked_rows_skip_a_dim_0_fixed_at_the_probes_examples() -> None:
    """On the probe's two examples, a dim 0 fixed at 2 looks like one row per example. The
    forward on one example shows it doesn't scale with the examples: no entry."""

    caps = probe(ModelFn.from_module(_FixedDim0()), Gauss(), _batch((4, 2, 3)))

    assert caps.hooked == frozenset({"norm", "sides", "seq", "head"})
    assert caps.hooked_rows == {"head": 1}
    assert "hooked_rows" not in caps.failures


class _Shapes(nn.Module):
    """Wraps a model and records the shape of each plain (not functorch-wrapped) input."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner
        self.shapes: list[tuple[int, ...]] = []

    def forward(self, x: Tensor) -> Tensor:
        if not torch._C._functorch.is_functorch_wrapped_tensor(x):
            self.shapes.append(tuple(x.shape))

        return self.inner(x)


@pytest.mark.parametrize(
    "inner, shape",
    [
        (lambda: nn.Sequential(nn.Linear(3, 5), nn.Tanh(), nn.Linear(5, 2)), (4, 3)),
        (
            lambda: nn.Sequential(
                nn.Conv2d(3, 2, 3), nn.Tanh(), nn.Flatten(), nn.Linear(2 * 4 * 4, 2)
            ),
            (4, 3, 6, 6),
        ),
    ],
    ids=["mlp", "cnn"],
)
def test_plain_models_get_no_forward_on_one_example(inner: Any, shape: tuple[int, ...]) -> None:
    m = _Shapes(inner())
    caps = probe(ModelFn.from_module(m), Gauss(), _batch(shape))

    assert set(caps.hooked_rows.values()) == {1}
    assert m.shapes and all(s[0] == 2 for s in m.shapes)

    # The check itself does run where it matters.
    fixed = _Shapes(_FixedDim0())
    probe(ModelFn.from_module(fixed), Gauss(), _batch((4, 2, 3)))

    assert (1, 2, 3) in fixed.shapes


def test_hooked_rows_keep_what_a_failing_check_saw() -> None:
    """The forward on one example fails after `sides` ran: `sides` is checked (no entry,
    its dim 0 is fixed), `seq` was not reached (no entry), and the failure is recorded."""

    class Fails(_FixedDim0):
        def forward(self, x: Tensor) -> Tensor:
            sides = self.sides(torch.stack([x[:, 0], x[:, 1]])).sum(0)

            if x.shape[0] == 1:
                raise RuntimeError("one example")

            seq = self.seq(x.transpose(0, 1)).mean(0)

            return self.head(torch.tanh(sides + seq))

    class Pairs(nn.Module):
        """`first` sees both sides as `[2N, 3]` (2 rows per example), then `[N, T=1, 4]`."""

        def __init__(self) -> None:
            super().__init__()
            self.first = nn.Linear(3, 4)
            self.late = nn.Linear(4, 2)

        def forward(self, x: Tensor) -> Tensor:
            n = x.shape[0]
            h = self.first(torch.cat([x[:, 0], x[:, 1]]))
            h = (h[:n] - h[n:])[:, None]

            if n == 1:
                raise RuntimeError("one example")

            return self.late(h)[:, 0]

    caps = probe(ModelFn.from_module(Fails()), Gauss(), _batch((4, 2, 3)))

    assert caps.hooked_rows == {"head": 1}
    assert caps.failures["hooked_rows"] == "RuntimeError: one example"

    # What the check saw before the failure stands: `first` keeps its 2 rows per example.
    caps = probe(ModelFn.from_module(Pairs()), Gauss(), _batch((4, 2, 3)))

    assert caps.hooked_rows == {"first": 2}
    assert caps.failures["hooked_rows"] == "RuntimeError: one example"


def test_hooked_rows_unknown_without_one_tensor() -> None:
    class Dict(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(3, 4)

        def forward(self, x: Tensor) -> dict[str, Tensor]:
            return {"a": self.lin(x)}

    batch = Batch(inputs=torch.randn(4, 3), targets={"a": torch.randint(0, 4, (4,))})
    caps = probe(ModelFn.from_module(Dict()), {"a": Categorical()}, batch)

    assert caps.hooked == frozenset({"lin"}) and caps.hooked_rows == {}


def test_new_capability_fields_default_empty() -> None:
    caps = Capabilities()

    assert caps.hooked_calls == {} and caps.hooked_ndim == {} and caps.hooked_positions == {}
    assert caps.hooked_rows == {}
    assert caps.output_positions is None


def test_check_without_blocks_ignores_hooks() -> None:
    caps = probe(ModelFn.from_module(_FunctionalProj()), Gauss(), _batch())

    caps.check(Requirements(hooks=(nn.Linear,)), "KFAC")


class _NoDerivatives(torch.autograd.Function):
    """Identity whose backward and forward-mode derivatives raise."""

    generate_vmap_rule = True

    @staticmethod
    def forward(x: Tensor) -> Tensor:
        return x.clone()

    @staticmethod
    def setup_context(ctx: object, inputs: object, output: object) -> None:
        pass

    @staticmethod
    def backward(ctx: object, g: Tensor) -> Tensor:
        raise RuntimeError("frozen body: no backward")

    @staticmethod
    def jvp(ctx: object, t: Tensor) -> Tensor:
        raise RuntimeError("frozen body: no forward mode")


class _FrozenBody(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.body = nn.Linear(3, 4)
        self.head = nn.Linear(4, 2)

    def forward(self, x: Tensor) -> Tensor:
        h = _NoDerivatives.apply(self.body(x))

        return self.head(h)


def test_probe_subset_skips_frozen() -> None:
    m = _FrozenBody()
    fn = ModelFn.from_module(m)
    head = {k: v for k, v in m.named_parameters() if k.startswith("head.")}

    sub = probe(fn, Gauss(), _batch(), params=head)

    assert sub.vjp and sub.jvp
    assert sub.probed == frozenset({"head.weight", "head.bias"})

    every = probe(fn, Gauss(), _batch())

    assert not every.vjp and not every.jvp
    assert "frozen body" in every.failures["vjp"]
    assert "frozen body" in every.failures["jvp"]
    assert every.probed is None


def test_probe_empty_params_order_only() -> None:
    m = nn.Sequential(nn.Linear(3, 5), nn.Tanh(), nn.Linear(5, 2))
    full = probe(ModelFn.from_module(m), Gauss(), _batch())
    caps = probe(ModelFn.from_module(m), Gauss(), _batch(), params={})

    assert caps.module_order == full.module_order == ("0", "2")
    assert caps.event_size == full.event_size == 2
    assert caps.hooked_types == full.hooked_types
    assert not caps.vjp and not caps.jvp and not caps.vmap

    for name in ("vjp", "jvp", "vmap"):
        assert caps.failures[name] == "not probed"

    assert caps.probed == frozenset()


def test_fit_curvature_rejects_caps_for_other_params() -> None:
    m = nn.Sequential(nn.Linear(3, 5), nn.Tanh(), nn.Linear(5, 2))
    fn = ModelFn.from_module(m)
    params = {k: v.detach() for k, v in m.named_parameters()}
    head = {k: v for k, v in params.items() if k.startswith("2.")}
    caps = probe(fn, Gauss(), _batch(), params=head)

    fit_curvature(fn, Gauss(), head, DenseGGN(fisher="mc"), capabilities=caps)

    with pytest.raises(CapabilityError, match="probed for other parameters"):
        fit_curvature(fn, Gauss(), params, DenseGGN(fisher="mc"), capabilities=caps)

    with pytest.raises(CapabilityError, match="probed for other parameters"):
        fit_curvature(
            fn,
            Gauss(),
            head,
            DenseGGN(fisher="mc"),
            capabilities=probe(fn, Gauss(), _batch(), params={}),
        )


def test_probe_records_root_parameters_as_root_block() -> None:
    caps = probe(ModelFn.from_module(nn.Linear(3, 2)), Gauss(), _batch())

    assert caps.module_order == ("<root>",)


class _RootParam(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.pos = nn.Parameter(torch.zeros(3))
        self.head = nn.Linear(3, 2)

    def forward(self, x: Tensor) -> Tensor:
        return self.head(x + self.pos)


def test_root_parameters_come_first_in_the_order() -> None:
    caps = probe(ModelFn.from_module(_RootParam()), Gauss(), _batch())

    assert caps.module_order == ("<root>", "head")
    assert caps.hooked == frozenset({"head"})


def test_probe_records_selected_and_transforms() -> None:
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(3, 5), nn.Tanh(), nn.Linear(5, 2))
    params = dict(m.named_parameters())
    masks = {"2.weight": torch.rand(2, 5) < 0.5, "0.bias": torch.rand(5) < 0.5}
    masks["2.weight"][0, 0] = masks["0.bias"][0] = True
    sel = Selection.from_masks(params, masks)

    caps = probe(sel.apply(ModelFn.from_module(m)), Gauss(), _batch(), params=sel.params)

    assert caps.vjp and caps.jvp and caps.vmap
    assert caps.selected == frozenset({"0.bias[idx]", "2.weight[idx]"})
    assert caps.selected_blocks == frozenset({"0", "2"})

    # The module's own parameters, or no module, select nothing.
    own = probe(ModelFn.from_module(m), Gauss(), _batch(), params={"2.weight": params["2.weight"]})

    assert own.selected == frozenset()

    def forward(p, x):
        return x @ p["w"]

    bare = probe(ModelFn(forward), Gauss(), _batch(), params={"w": torch.randn(3, 2)})

    assert bare.selected == frozenset()


def test_probe_does_not_count_by_hand_extra_parameters_as_selected() -> None:
    """A by-hand `ModelFn` with a parameter the module doesn't own (a temperature) selects
    nothing, so a hook method is not told about index selections."""

    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(3, 5), nn.Tanh(), nn.Linear(5, 2))

    def forward(p, x):
        return torch.func.functional_call(m, {k: v for k, v in p.items() if k != "T"}, x) / p["T"]

    params = {**dict(m.named_parameters()), "T": torch.tensor(2.0)}
    caps = probe(ModelFn(forward, m), Gauss(), _batch(), params=params)

    assert caps.selected == frozenset()

    with pytest.raises(CapabilityError) as info:
        caps.check(Requirements(hooks=(nn.Linear,)), "KFAC", blocks={"<root>": ["T"]})

    assert "Selection" not in str(info.value)


def test_check_refuses_hooks_on_selected_blocks() -> None:
    caps = Capabilities(vjp=True, vmap=True, selected=frozenset({"2.weight[idx]", "w[idx]"}))
    hooks = Requirements(hooks=(nn.Linear,))

    for blocks in (None, {"2": ["2.weight[idx]"]}):
        with pytest.raises(
            CapabilityError,
            match=r"KFAC needs module hooks.*\['2', '<root>'\] hold index selections",
        ):
            caps.check(hooks, "KFAC", blocks=blocks)

    # Hook-free methods, and hooks without selections, pass.
    caps.check(Requirements(vjp=True, vmap=True), "Diag", blocks={"2": ["2.weight[idx]"]})
    Capabilities().check(hooks, "KFAC")


class _Counted(nn.Module):
    """A small MLP that counts its forwards, plain or under a transform."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3, 5), nn.Tanh(), nn.Linear(5, 2))
        self.calls = 0

    def forward(self, x: Tensor) -> Tensor:
        self.calls += 1

        return self.net(x)


class Checked(Gauss):
    """A plugin-style likelihood with an output check: public API only."""

    def __init__(self, width: int = 2) -> None:
        self.width = width
        self.seen: list[tuple[tuple[int, ...], bool, bool]] = []

    def check_outputs(self, f: Tensor, /) -> None:
        wrapped = torch._C._functorch.is_functorch_wrapped_tensor(f)
        self.seen.append((tuple(f.shape), wrapped, torch.is_grad_enabled()))

        if f.shape[-1] != self.width:
            raise StructureError(f"Checked needs {self.width} outputs, got {f.shape[-1]}")


def test_output_check_is_a_core_protocol() -> None:
    assert isinstance(Checked(), HasOutputCheck)
    assert not isinstance(Gauss(), HasOutputCheck)


@pytest.mark.parametrize("targets", [True, False], ids=["targets", "no-targets"])
@pytest.mark.parametrize("params", ["all", "head", "none"])
def test_probe_checks_the_plain_forward_output(targets: bool, params: str) -> None:
    """Once per probe, on the order pass's output: two examples, no transform, no grad."""

    m = _Counted()
    fn = ModelFn.from_module(m)
    batch = _batch() if targets else Batch(inputs=torch.randn(4, 3))
    chosen = {
        "all": None,
        "head": {k: v.detach() for k, v in m.named_parameters() if k.startswith("net.2.")},
        "none": {},
    }[params]
    lik = Checked()

    caps = probe(fn, lik, batch, params=chosen)

    assert lik.seen == [((2, 2), False, False)]
    assert params == "none" or caps.vmap


@pytest.mark.parametrize("targets", [True, False], ids=["targets", "no-targets"])
@pytest.mark.parametrize("error", [StructureError, ValueError])
def test_probe_raises_the_output_check_before_any_transform(targets: bool, error: type) -> None:
    """The check's error propagates, whatever its type, after the order pass's one forward."""

    class Refusing(Gauss):
        def check_outputs(self, f: Tensor, /) -> None:
            raise error("bad outputs")

    m = _Counted()
    batch = _batch() if targets else Batch(inputs=torch.randn(4, 3))

    with pytest.raises(error, match="bad outputs"):
        probe(ModelFn.from_module(m), Refusing(), batch)

    assert m.calls == 1


def test_output_check_adds_no_forward_to_the_probe() -> None:
    plain, checked = _Counted(), _Counted()
    checked.load_state_dict(plain.state_dict())

    for targets in (True, False):
        batch = _batch() if targets else Batch(inputs=torch.randn(4, 3))
        plain.calls = checked.calls = 0

        probe(ModelFn.from_module(plain), Gauss(), batch)
        probe(ModelFn.from_module(checked), Checked(), batch)

        assert checked.calls == plain.calls > 0


def test_probe_checks_each_leaf_of_a_likelihood_tree() -> None:
    class Two(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a, self.b = nn.Linear(3, 2), nn.Linear(3, 4)

        def forward(self, x: Tensor) -> dict[str, Tensor]:
            return {"a": self.a(x), "b": self.b(x)}

    a, b = Checked(2), Checked(3)
    batch = Batch(inputs=torch.randn(4, 3))

    with pytest.raises(StructureError, match="Checked needs 3 outputs, got 4"):
        probe(ModelFn.from_module(Two()), {"a": a, "b": b}, batch)

    assert a.seen == [((2, 2), False, False)]
    assert b.seen == [((2, 4), False, False)]


def test_probe_skips_the_check_when_the_forward_fails() -> None:
    """A failed order pass is a recorded failure; there is no output to check."""

    class Broken(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(3, 2)

        def forward(self, x: Tensor) -> Tensor:
            raise RuntimeError("boom")

    lik = Checked()
    caps = probe(ModelFn.from_module(Broken()), lik, _batch())

    assert caps.failures["event_size"].startswith("RuntimeError: boom")
    assert lik.seen == []


@pytest.mark.parametrize("targets", [True, False], ids=["targets", "no-targets"])
def test_probe_refuses_a_likelihood_tree_over_plain_outputs(targets: bool) -> None:
    m = _Counted()
    batch = _batch() if targets else Batch(inputs=torch.randn(4, 3))

    with pytest.raises(StructureError, match=r"keys \['a'\].*got Tensor"):
        probe(ModelFn.from_module(m), {"a": Gauss()}, batch)

    assert m.calls == 1


def test_probe_refuses_a_likelihood_tree_with_a_missing_output_key() -> None:
    class One(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = nn.Linear(3, 2)

        def forward(self, x: Tensor) -> dict[str, Tensor]:
            return {"a": self.a(x), "extra": x}

    with pytest.raises(StructureError, match=r"'b'.*outputs have keys \['a', 'extra'\]"):
        probe(ModelFn.from_module(One()), {"a": Gauss(), "b": Gauss()}, Batch(torch.randn(4, 3)))

    # Extra output keys without a likelihood are fine.
    probe(ModelFn.from_module(One()), {"a": Checked()}, Batch(torch.randn(4, 3)))


class _DictOut(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Linear(3, 2)

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        return {"a": self.a(x)}


@pytest.mark.parametrize("lik_kind", ["Gaussian", "Categorical", "Bernoulli", "plugin"])
def test_probe_dict_outputs_message(lik_kind: str) -> None:
    """A dict reaching a tensor likelihood is the caller's mistake, named as such, not a
    model that can't be vmapped."""

    from laplacekit.likelihoods import Bernoulli, Categorical, Gaussian

    lik: Any = {
        "Gaussian": Gaussian(),
        "Categorical": Categorical(),
        "Bernoulli": Bernoulli(),
        "plugin": Gauss(),
    }[lik_kind]
    y = torch.zeros(4, dtype=torch.long) if lik_kind == "Categorical" else torch.zeros(4, 2)
    name = "Gauss" if lik_kind == "plugin" else lik_kind

    # torch's Normal refuses a dict with a ValueError; it keeps its type, with a note.
    error = ValueError if lik_kind == "plugin" else StructureError

    with pytest.raises(error) as info:
        probe(ModelFn.from_module(_DictOut()), lik, Batch(torch.randn(4, 3), y))

    text = "\n".join([str(info.value), *getattr(info.value, "__notes__", [])])

    assert re.search(rf"{name}.*outputs of type dict", text)


def test_probe_dict_outputs_message_from_the_output_check() -> None:
    """An output check that trips over a dict's missing tensor attributes says so too."""

    from laplacekit.likelihoods import Gaussian

    lik = replace(Gaussian(), sigma=torch.as_tensor(torch.ones(2)))

    with pytest.raises(StructureError, match=r"Gaussian.*outputs of type dict"):
        probe(ModelFn.from_module(_DictOut()), lik, Batch(torch.randn(4, 3)))


def test_probe_mapping_likelihood_missing_key() -> None:
    """Targets of a likelihood mapping need its keys, as the outputs do."""

    class Two(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a, self.b = nn.Linear(3, 2), nn.Linear(3, 2)

        def forward(self, x: Tensor) -> dict[str, Tensor]:
            return {"a": self.a(x), "b": self.b(x)}

    lik = {"a": Gauss(), "b": Gauss()}
    fn = ModelFn.from_module(Two())

    with pytest.raises(StructureError, match=r"'b'.*targets have keys \['a'\]"):
        probe(fn, lik, Batch(torch.randn(4, 3), {"a": torch.randn(4, 2)}))

    with pytest.raises(StructureError, match=r"keys \['a', 'b'\].*targets.*got Tensor"):
        probe(fn, lik, Batch(torch.randn(4, 3), torch.randn(4, 2)))

    # Complete targets probe every transform.
    full = {"a": torch.randn(4, 2), "b": torch.randn(4, 2)}
    caps = probe(fn, lik, Batch(torch.randn(4, 3), full))

    assert caps.vmap and not caps.failures


class _DictGauss:
    """A plugin likelihood over dict outputs `{"a": f}`; refuses targets above `limit`."""

    def __init__(self, limit: float = float("inf")) -> None:
        self.limit = limit

    def log_prob(self, f: dict[str, Tensor], y: Tensor, /) -> Tensor:
        if not is_transformed(y) and bool((y.abs() > self.limit).any()):
            raise ValueError(f"_DictGauss targets must lie within {self.limit}")

        return Normal(f["a"], 1.0).log_prob(y).sum(-1)


def test_probe_accepts_a_likelihood_over_dict_outputs() -> None:
    caps = probe(ModelFn.from_module(_DictOut()), _DictGauss(), _batch())

    assert caps.vjp and caps.vmap and not caps.failures


def test_probe_surfaces_a_value_error_from_a_dict_output_likelihood() -> None:
    """A failure that isn't about the output type is not reworded as one."""

    batch = Batch(torch.randn(4, 3), 100 * torch.ones(4, 2))

    with pytest.raises(ValueError, match="within 10") as info:
        probe(ModelFn.from_module(_DictOut()), _DictGauss(limit=10.0), batch)

    assert "output type" not in str(info.value)
    assert info.value.__notes__ == [
        "raised by _DictGauss.log_prob in the probe, on the model's outputs of type dict"
    ]


def _names(m: nn.Module, *prefixes: str) -> frozenset[str]:
    """Every parameter name of `m` under one of `prefixes`, tied names included."""

    return frozenset(
        k for k, _ in m.named_parameters(remove_duplicate=False) if k.startswith(prefixes)
    )


class _AuxHead(nn.Module):
    """`aux` runs on `body`'s output, but the forward returns `head`'s alone."""

    def __init__(self) -> None:
        super().__init__()
        self.body = nn.Linear(3, 4)
        self.head = nn.Linear(4, 2)
        self.aux = nn.Linear(4, 1)
        self.last_aux: Tensor | None = None

    def forward(self, x: Tensor) -> Tensor:
        h = self.body(x)
        out = self.head(h)
        self.last_aux = self.aux(h)

        return out


def test_probe_records_connected_parameters() -> None:
    m = _AuxHead()
    caps = probe(ModelFn.from_module(m), Gauss(), _batch())

    assert caps.connected == _names(m, "body.", "head.")
    assert caps.module_order[-1] == "aux"
    assert "connected" not in caps.failures


def test_connected_ignores_no_grad_branch() -> None:
    class Side(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head = nn.Linear(3, 2)
            self.side = nn.Linear(3, 2)

        def forward(self, x: Tensor) -> Tensor:
            with torch.no_grad():
                s = self.side(x)

            return self.head(x) + s

    m = Side()
    caps = probe(ModelFn.from_module(m), Gauss(), _batch())

    assert caps.connected == _names(m, "head.")


def test_connected_counts_dead_relu() -> None:
    m = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2))

    with torch.no_grad():
        m[0].weight.zero_()
        m[0].bias.fill_(-1.0)

    caps = probe(ModelFn.from_module(m), Gauss(), _batch())

    assert caps.connected == _names(m, "0.", "2.")


class _Tied(nn.Module):
    """A frozen body, then a head whose weight is the embedding's."""

    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Linear(2, 3, bias=False)
        self.body = nn.Linear(3, 3)
        self.head = nn.Linear(3, 2, bias=False)
        self.head.weight = nn.Parameter(torch.randn(2, 3))
        self.emb.weight = self.head.weight
        self.body.requires_grad_(False)

    def forward(self, x: Tensor) -> Tensor:
        return self.head(self.body(x))


def test_connected_frozen_and_tied() -> None:
    m = _Tied()
    caps = probe(ModelFn.from_module(m), Gauss(), _batch())

    assert caps.connected == {"body.weight", "body.bias", "head.weight", "emb.weight"}


def test_connected_leaves_parameters_untouched() -> None:
    m = _Tied()
    before = {
        k: (v.detach().clone(), v.requires_grad)
        for k, v in m.named_parameters(remove_duplicate=False)
    }

    probe(ModelFn.from_module(m), Gauss(), _batch())

    for k, v in m.named_parameters(remove_duplicate=False):
        assert torch.equal(v, before[k][0])
        assert v.requires_grad == before[k][1]
        assert v.grad is None


def test_connected_sees_a_forward_that_reads_the_module() -> None:
    """A forward that ignores `params` and calls the module still shows its graph."""

    m = _AuxHead()
    caps = probe(ModelFn(lambda _p, x: m(x), m), Gauss(), _batch(), params={})

    assert caps.connected == _names(m, "body.", "head.")
    assert all(p.grad is None for p in m.parameters())


def test_connected_none_when_grad_mode_fails() -> None:
    class NoGradOnly(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(3, 2)

        def forward(self, x: Tensor) -> Tensor:
            if torch.is_grad_enabled():
                raise RuntimeError("this model runs under no_grad only")

            return self.lin(x)

    caps = probe(ModelFn.from_module(NoGradOnly()), Gauss(), _batch())

    assert caps.connected is None
    assert caps.failures["connected"] == "RuntimeError: this model runs under no_grad only"
    assert caps.module_order == ("lin",)


def test_connected_none_without_a_module() -> None:
    lin = nn.Linear(3, 2)
    fn = ModelFn(lambda p, x: torch.func.functional_call(lin, p, (x,)))
    caps = probe(fn, Gauss(), _batch(), params=dict(lin.named_parameters()))

    assert caps.connected is None
    assert "connected" not in caps.failures


class _MeanNoise(nn.Module):
    """Two heads on one body: the mean and the log noise scale, as separate outputs."""

    def __init__(self) -> None:
        super().__init__()
        self.body = nn.Linear(3, 4)
        self.mean = nn.Linear(4, 1)
        self.noise = nn.Linear(4, 1)

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        h = torch.tanh(self.body(x))

        return {"mean": self.mean(h), "noise": self.noise(h)}


class _MeanOnly:
    """A Gaussian over the mean output whose scale, from the noise output, is detached."""

    def log_prob(self, f: dict[str, Tensor], y: Tensor, /) -> Tensor:
        return self.distribution(f).log_prob(y).sum(-1)

    def distribution(self, f: dict[str, Tensor], /) -> Distribution:
        return Normal(f["mean"], f["noise"].detach().exp())


class _MeanOnlyNoSample:
    def log_prob(self, f: dict[str, Tensor], y: Tensor, /) -> Tensor:
        return Normal(f["mean"], f["noise"].detach().exp()).log_prob(y).sum(-1)


@pytest.mark.parametrize("targets", [True, False], ids=["targets", "no-targets"])
def test_connected_follows_the_likelihood(targets: bool) -> None:
    m = _MeanNoise()
    x = torch.randn(4, 3)
    batch = Batch(x, torch.randn(4, 1)) if targets else Batch(x)
    caps = probe(ModelFn.from_module(m), _MeanOnly(), batch)

    assert caps.connected == _names(m, "body.", "mean.")


def test_connected_without_targets_or_sampling_uses_the_outputs() -> None:
    m = _MeanNoise()
    caps = probe(ModelFn.from_module(m), _MeanOnlyNoSample(), Batch(torch.randn(4, 3)))

    assert caps.connected == _names(m, "body.", "mean.", "noise.")


def test_connected_is_graph_reachability_through_a_concatenation() -> None:
    """Heads concatenated into one output all reach a slice of it, as autograd sees them.

    The detached half gets a zero gradient, not none, like a dead ReLU's.
    """

    class Cat(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mean = nn.Linear(3, 1)
            self.noise = nn.Linear(3, 1)

        def forward(self, x: Tensor) -> Tensor:
            return torch.cat([self.mean(x), self.noise(x)], dim=-1)

    class SliceMean:
        def log_prob(self, f: Tensor, y: Tensor, /) -> Tensor:
            return Normal(f[..., :1], f[..., 1:].detach().exp()).log_prob(y).sum(-1)

    m = Cat()
    caps = probe(ModelFn.from_module(m), SliceMean(), Batch(torch.randn(4, 3), torch.randn(4, 1)))

    assert caps.connected == _names(m, "mean.", "noise.")


def test_connected_draws_targets_with_a_fixed_generator() -> None:
    """The draw doesn't touch torch's global RNG."""

    fn = ModelFn.from_module(_MeanNoise())
    batch = Batch(torch.randn(4, 3))
    state = torch.random.get_rng_state()

    probe(fn, _MeanOnly(), batch)

    assert torch.equal(torch.random.get_rng_state(), state)


@pytest.mark.parametrize("targets", [True, False], ids=["targets", "no-targets"])
def test_connected_through_a_likelihood_tree(targets: bool) -> None:
    """Each key's likelihood sees its own outputs; `b`'s detaches its noise column."""

    class TwoOut(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = nn.Linear(3, 2)
            self.b = _MeanNoise()

        def forward(self, x: Tensor) -> dict[str, Tensor]:
            return {"a": self.a(x), "b": self.b(x)}

    m = TwoOut()
    x = torch.randn(4, 3)
    batch = Batch(x, {"a": torch.randn(4, 2), "b": torch.randn(4, 1)}) if targets else Batch(x)
    caps = probe(ModelFn.from_module(m), {"a": Gauss(), "b": _MeanOnly()}, batch)

    assert caps.connected == _names(m, "a.", "b.body.", "b.mean.")


def test_root_parameters_checked() -> None:
    class RootUnused(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.no_memory_embedding = nn.Parameter(torch.zeros(3))
            self.head = nn.Linear(3, 2)

        def forward(self, x: Tensor) -> Tensor:
            return self.head(x)

    m = RootUnused()
    caps = probe(ModelFn.from_module(m), Gauss(), _batch())

    assert caps.module_order == ("<root>", "head")
    assert caps.connected == _names(m, "head.")

    used = probe(ModelFn.from_module(_RootParam()), Gauss(), _batch())

    assert used.connected == {"pos", "head.weight", "head.bias"}


def test_capabilities_connected_defaults_to_none() -> None:
    assert Capabilities().connected is None


class _CatMeanVar(nn.Module):
    """Mean and variance heads concatenated into one `[m, v]` output."""

    def __init__(self) -> None:
        super().__init__()
        self.body = nn.Linear(3, 4)
        self.mean = nn.Linear(4, 1)
        self.var = nn.Linear(4, 1)

    def forward(self, x: Tensor) -> Tensor:
        h = torch.tanh(self.body(x))

        return torch.cat([self.mean(h), self.var(h)], dim=-1)


class _SliceMean:
    """A Gaussian on the first half of `[m, v]`, with the variance half detached."""

    def log_prob(self, f: Tensor, y: Tensor, /) -> Tensor:
        return self.distribution(f).log_prob(y).sum(-1)

    def distribution(self, f: Tensor, /) -> Distribution:
        return Normal(f[..., :1], F.softplus(f[..., 1:].detach()) + 0.1)


@pytest.mark.parametrize("targets", [True, False], ids=["targets", "no-targets"])
def test_informed_skips_a_detached_slice_of_concatenated_heads(targets: bool) -> None:
    m = _CatMeanVar()
    x = torch.randn(4, 3)
    batch = Batch(x, torch.randn(4, 1)) if targets else Batch(x)
    caps = probe(ModelFn.from_module(m), _SliceMean(), batch)

    assert caps.connected == _names(m, "body.", "mean.", "var.")
    assert caps.informed == _names(m, "body.", "mean.")
    assert "informed" not in caps.failures


def test_informed_skips_a_whole_dead_relu_layer() -> None:
    """The dead layer's gradient is all zero, and so is the next weight's (its input is 0)."""

    m = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2))

    with torch.no_grad():
        m[0].weight.zero_()
        m[0].bias.fill_(-1.0)

    caps = probe(ModelFn.from_module(m), Gauss(), _batch())

    assert caps.connected == _names(m, "0.", "2.")
    assert caps.informed == {"2.bias"}


def test_informed_keeps_a_layer_with_a_few_dead_units() -> None:
    m = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2))

    with torch.no_grad():
        m[0].weight[:2].zero_()
        m[0].bias[:2].fill_(-1.0)
        m[0].bias[2:].fill_(10.0)

    caps = probe(ModelFn.from_module(m), Gauss(), _batch())

    assert caps.informed == _names(m, "0.", "2.")


def test_informed_frozen_and_tied() -> None:
    m = _Tied()
    caps = probe(ModelFn.from_module(m), Gauss(), _batch())

    assert caps.informed == {"body.weight", "body.bias", "head.weight", "emb.weight"}


def test_informed_keeps_existing_gradients_and_sets_none() -> None:
    m = nn.Sequential(nn.Linear(3, 4), nn.Tanh(), nn.Linear(4, 2))
    m[0].weight.grad = torch.full_like(m[0].weight, 7.0)

    probe(ModelFn.from_module(m), Gauss(), _batch())

    assert torch.equal(m[0].weight.grad, torch.full_like(m[0].weight, 7.0))
    assert all(p.grad is None for k, p in m.named_parameters() if k != "0.weight")

    direct = probe(ModelFn(lambda _p, x: m(x), m), Gauss(), _batch(), params={})

    assert direct.informed == _names(m, "0.", "2.")
    assert torch.equal(m[0].weight.grad, torch.full_like(m[0].weight, 7.0))
    assert all(p.grad is None for k, p in m.named_parameters() if k != "0.weight")


def test_informed_none_when_the_backward_fails() -> None:
    def fail(g: Tensor) -> Tensor:
        raise RuntimeError("no backward here")

    class M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(3, 2)

        def forward(self, x: Tensor) -> Tensor:
            out = self.lin(x)

            if out.requires_grad:
                out.register_hook(fail)

            return out

    m = M()
    caps = probe(ModelFn.from_module(m), Gauss(), _batch())

    assert caps.connected == _names(m, "lin.")
    assert caps.informed is None
    assert caps.failures["informed"] == "RuntimeError: no backward here"
    assert all(p.grad is None for p in m.parameters())


def test_connectivity_unknown_behind_a_custom_function() -> None:
    class Identity(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: Tensor) -> Tensor:
            return x.clone()

        @staticmethod
        def backward(ctx: Any, g: Tensor) -> Tensor:
            return g

    class M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(3, 2)

        def forward(self, x: Tensor) -> Tensor:
            out = Identity.apply(self.lin(x))
            assert isinstance(out, Tensor)

            return out

    caps = probe(ModelFn.from_module(M()), Gauss(), _batch())

    assert caps.connected is None and caps.informed is None
    assert "custom autograd Function" in caps.failures["connected"]
    assert caps.failures["informed"] == caps.failures["connected"]


class _FrozenDirect(nn.Module):
    """A frozen head whose forward reads its weight directly."""

    def __init__(self, fail: bool = False) -> None:
        super().__init__()
        self.body = nn.Linear(3, 4)
        self.head = nn.Linear(4, 2)
        self.head.requires_grad_(False)
        self.fail = fail

    def forward(self, x: Tensor) -> Tensor:
        if self.fail and torch.is_grad_enabled():
            raise RuntimeError("fails with gradients")

        return F.linear(torch.tanh(self.body(x)), self.head.weight, self.head.bias)


def test_frozen_parameters_read_directly_are_connected_and_informed() -> None:
    m = _FrozenDirect()
    flags = {k: p.requires_grad for k, p in m.named_parameters()}
    caps = probe(ModelFn(lambda _p, x: m(x), m), Gauss(), _batch(), params={})

    assert caps.connected == _names(m, "body.", "head.")
    assert caps.informed == _names(m, "body.", "head.")
    assert {k: p.requires_grad for k, p in m.named_parameters()} == flags
    assert all(p.grad is None for p in m.parameters())


def test_frozen_flags_restored_when_the_forward_raises() -> None:
    m = _FrozenDirect(fail=True)
    flags = {k: p.requires_grad for k, p in m.named_parameters()}
    caps = probe(ModelFn(lambda _p, x: m(x), m), Gauss(), _batch(), params={})

    assert caps.connected is None and caps.informed is None
    assert "connected" in caps.failures and "informed" in caps.failures
    assert {k: p.requires_grad for k, p in m.named_parameters()} == flags


def test_capabilities_informed_defaults_to_none() -> None:
    assert Capabilities().informed is None


def test_connected_skips_integer_parameters() -> None:
    class WithIndex(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head = nn.Linear(3, 2)
            self.index = nn.Parameter(torch.arange(2), requires_grad=False)

        def forward(self, x: Tensor) -> Tensor:
            return self.head(x)[:, self.index]

    m = WithIndex()
    caps = probe(ModelFn.from_module(m), Gauss(), _batch())

    assert caps.connected == _names(m, "head.")
    assert caps.informed == _names(m, "head.")


# The order pass and the torch.func transforms run the reentrant checkpoint on inputs
# that don't require gradients, and torch warns about it.
@pytest.mark.filterwarnings("ignore:None of the inputs have requires_grad=True:UserWarning")
@pytest.mark.parametrize("reentrant", [True, False], ids=["reentrant", "non-reentrant"])
def test_connected_through_a_checkpointed_layer(reentrant: bool) -> None:
    """A reentrant checkpoint hides its segment from the graph: connectivity is unknown."""

    class Ckpt(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = nn.Linear(3, 4)
            self.b = nn.Linear(4, 4)
            self.c = nn.Linear(4, 2)

        def forward(self, x: Tensor) -> Tensor:
            h = torch.utils.checkpoint.checkpoint(self.b, self.a(x), use_reentrant=reentrant)
            assert isinstance(h, Tensor)

            return self.c(h)

    m = Ckpt()
    caps = probe(ModelFn.from_module(m), Gauss(), _batch())

    if reentrant:
        assert caps.connected is None and caps.informed is None
        assert "reentrant checkpoint" in caps.failures["connected"]
        assert "reentrant checkpoint" in caps.failures["informed"]
        assert all(p.grad is None for p in m.parameters())
    else:
        assert caps.connected == _names(m, "a.", "b.", "c.")
        assert caps.informed == _names(m, "a.", "b.", "c.")


def test_connected_none_under_inference_mode() -> None:
    m = nn.Sequential(nn.Linear(3, 4), nn.Tanh(), nn.Linear(4, 2))

    with torch.inference_mode():
        caps = probe(ModelFn.from_module(m), Gauss(), _batch())

    assert caps.connected is None and caps.informed is None
    assert "inference_mode" in caps.failures["connected"]
    assert "inference_mode" in caps.failures["informed"]
    assert all(p.grad is None for p in m.parameters())


def test_connected_none_when_the_outputs_need_no_gradient() -> None:
    class Detached(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(3, 2)

        def forward(self, x: Tensor) -> Tensor:
            return self.lin(x).detach()

    caps = probe(ModelFn.from_module(Detached()), Gauss(), _batch())

    assert caps.connected is None and caps.informed is None
    assert "don't require gradients" in caps.failures["connected"]


def test_connected_falls_back_to_the_outputs_when_sampling_refuses() -> None:
    """A likelihood whose `sample` raises `StructureError` doesn't fail a no-target probe."""

    class NoDraw(_MeanOnly):
        def sample(self, f: dict[str, Tensor], /, *, generator: Any = None) -> Tensor:
            raise StructureError("NoDraw can't draw these outputs")

    m = _MeanNoise()
    caps = probe(ModelFn.from_module(m), NoDraw(), Batch(torch.randn(4, 3)))

    assert caps.connected == _names(m, "body.", "mean.", "noise.")
    assert caps.informed == _names(m, "body.", "mean.", "noise.")


def test_probe_reuses_given_connectivity() -> None:
    m = _Counted()
    fn = ModelFn.from_module(m)
    batch = _batch()
    first = probe(fn, Gauss(), batch, params={})
    calls = m.calls
    again = probe(fn, Gauss(), batch, params={}, connectivity=first)

    # One forward (the order pass) instead of two: the connectivity pass is skipped.
    assert calls == 2
    assert m.calls - calls == 1
    assert again.connected == first.connected == _names(m, "net.")
    assert again.informed == first.informed


def test_probe_reuses_connectivity_failures() -> None:
    m = _Counted()
    fn = ModelFn.from_module(m)
    given = Capabilities(failures={"connected": "boom", "informed": "boom", "vjp": "other"})
    caps = probe(fn, Gauss(), _batch(), connectivity=given)

    assert caps.connected is None
    assert caps.informed is None
    assert caps.failures["connected"] == caps.failures["informed"] == "boom"
    assert caps.vjp


class _LearnedSigma(Gauss):
    """A Gaussian with a learnable noise scale: a leaf outside the module."""

    def __init__(self, sigma: Tensor) -> None:
        self.sigma = sigma

    def distribution(self, f: Tensor, /) -> Distribution:
        return Normal(f, self.sigma)


def test_probe_leaves_no_gradient_on_leaves_outside_the_module() -> None:
    m = nn.Sequential(nn.Linear(3, 4), nn.Tanh(), nn.Linear(4, 2))
    sigma = torch.tensor(0.5, requires_grad=True)
    caps = probe(ModelFn.from_module(m), _LearnedSigma(sigma), _batch())

    assert sigma.grad is None
    assert caps.informed == _names(m, "0.", "2.")
    assert all(p.grad is None for p in m.parameters())

    sigma.grad = torch.tensor(3.0)
    probe(ModelFn.from_module(m), _LearnedSigma(sigma), _batch())

    assert torch.equal(sigma.grad, torch.tensor(3.0))

    learned = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
    probe(ModelFn.from_module(m), Gaussian(sigma=learned), _batch())

    assert learned.grad is None


class _CkptHead(nn.Module):
    """A body, then a head inside a reentrant checkpoint."""

    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Linear(3, 4)
        self.b = nn.Linear(4, 2)

    def forward(self, x: Tensor) -> Tensor:
        h = torch.utils.checkpoint.checkpoint(self.b, self.a(x), use_reentrant=True)
        assert isinstance(h, Tensor)

        return h


# The order pass and the torch.func transforms run the reentrant checkpoint on inputs
# that don't require gradients, and torch warns about it.
@pytest.mark.filterwarnings("ignore:None of the inputs have requires_grad=True:UserWarning")
def test_reentrant_checkpoint_leaves_connectivity_unknown_for_its_consumers() -> None:
    from laplacekit.kfac import KFAC
    from laplacekit.subsets import last_layer

    m = _CkptHead()
    fn = ModelFn.from_module(m)
    caps = probe(fn, Gauss(), _batch())

    assert caps.connected is None and caps.informed is None

    # `last_layer` takes the last module the probe found, and KFAC refuses nothing unreached.
    assert set(last_layer(fn, caps)) == {"b.weight", "b.bias"}
    assert KFAC.supports(Gaussian(), caps, ["a.weight", "b.weight"])


@pytest.mark.filterwarnings("ignore:None of the inputs have requires_grad=True:UserWarning")
@pytest.mark.parametrize("model", ["plain", "reentrant"])
@pytest.mark.parametrize("scoped", [False, True], ids=["all", "scoped"])
def test_probe_leaves_likelihood_gradients_alone(model: str, scoped: bool) -> None:
    """A likelihood's tensor keeps its `.grad`, the same object with the same value."""

    m = _CkptHead() if model == "reentrant" else nn.Sequential(nn.Linear(3, 4), nn.Linear(4, 2))
    head = "b.weight" if model == "reentrant" else "1.weight"
    params = {head: m.get_parameter(head)}
    sigma = torch.tensor(0.5, requires_grad=True)
    grad = torch.tensor(3.0)
    sigma.grad = grad
    caps = probe(
        ModelFn.from_module(m),
        Gaussian(sigma=sigma),
        _batch(),
        params=params if scoped else None,
        connectivity="params" if scoped else None,
    )

    assert sigma.grad is grad
    assert torch.equal(grad, torch.tensor(3.0))
    assert (caps.informed is None) == (model == "reentrant")

    sigma.grad = None
    probe(ModelFn.from_module(m), Gaussian(sigma=sigma), _batch())

    assert sigma.grad is None


def test_probe_skips_the_connectivity_pass_with_an_empty_record() -> None:
    m = _Counted()
    fn = ModelFn.from_module(m)
    caps = probe(fn, Gauss(), _batch(), params={}, connectivity=Capabilities())

    # The order pass alone.
    assert m.calls == 1
    assert caps.connected is None and caps.informed is None
    assert "connected" not in caps.failures and "informed" not in caps.failures


# vmap(grad) in the transforms has no batching rule for sparse gradients, and warns.
@pytest.mark.filterwarnings("ignore:There is a performance drop:UserWarning")
def test_informed_reads_sparse_gradients() -> None:
    class Bag(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(10, 4, sparse=True)
            self.unused = nn.Embedding(10, 4, sparse=True)
            self.head = nn.Linear(4, 2)

        def forward(self, x: Tensor) -> Tensor:
            return self.head(self.emb(x).mean(1) + 0.0 * self.unused(x).mean(1))

    m = Bag()
    batch = Batch(inputs=torch.randint(0, 10, (4, 3)), targets=torch.randn(4, 2))
    caps = probe(ModelFn.from_module(m), Gauss(), batch)

    assert caps.connected == _names(m, "emb.", "unused.", "head.")
    assert caps.informed == _names(m, "emb.", "head.")


class _TwoPositions(nn.Module):
    """Two heads, one per position of a `[N, 2, C]` output; `late` runs last."""

    def __init__(self) -> None:
        super().__init__()
        self.early = nn.Linear(3, 4)
        self.late = nn.Linear(3, 4)

    def forward(self, x: Tensor) -> Tensor:
        return torch.stack([self.early(x), self.late(x)], dim=1)


def _first_position(f: Tensor, x: Tensor) -> Tensor:
    """Only the first position counts."""

    return torch.tensor([True, False]).expand(x.shape[0], 2)


def _all_positions(f: Tensor, x: Tensor) -> Tensor:
    return torch.ones(x.shape[0], 2, dtype=torch.bool)


@pytest.mark.parametrize("targets", [True, False], ids=["targets", "no-targets"])
def test_informed_applies_the_input_mask(targets: bool) -> None:
    """A head that feeds only masked positions gets no gradient, so `last_layer` skips it."""

    from laplacekit.likelihoods import Categorical
    from laplacekit.subsets import last_layer

    m = _TwoPositions()
    fn = ModelFn.from_module(m)
    x = torch.randn(4, 3)
    batch = Batch(x, torch.randint(0, 4, (4, 2))) if targets else Batch(x)

    caps = probe(fn, Categorical(mask_fn=_first_position), batch)

    assert caps.informed == _names(m, "early.")
    assert set(last_layer(fn, caps)) == {"early.weight", "early.bias"}

    # With every position valid, the last head is informed and picked.
    caps = probe(fn, Categorical(mask_fn=_all_positions), batch)

    assert caps.informed == _names(m, "early.", "late.")
    assert set(last_layer(fn, caps)) == {"late.weight", "late.bias"}


def test_informed_applies_the_input_mask_in_a_likelihood_tree() -> None:
    from laplacekit.likelihoods import Categorical

    class Keyed(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.inner = _TwoPositions()

        def forward(self, x: Tensor) -> dict[str, Tensor]:
            return {"tokens": self.inner(x)}

    m = Keyed()
    batch = Batch(torch.randn(4, 3), {"tokens": torch.randint(0, 4, (4, 2))})
    caps = probe(ModelFn.from_module(m), {"tokens": Categorical(mask_fn=_first_position)}, batch)

    assert caps.informed == _names(m, "inner.early.")


def test_connectivity_pass_scoped_to_the_probed_params() -> None:
    m = _AuxHead()
    params = {"head.weight": m.head.weight, "aux.weight": m.aux.weight}
    caps = probe(ModelFn.from_module(m), Gauss(), _batch(), params=params, connectivity="params")

    assert caps.connected == {"head.weight"}
    assert caps.informed == {"head.weight"}
    assert all(p.grad is None for p in m.parameters())


def test_scoped_connectivity_pass_names_a_selection_by_its_source() -> None:
    m = _AuxHead()
    picked = Selection.from_masks(
        dict(m.named_parameters()), {"body.bias": torch.ones(4, dtype=torch.bool)}
    )
    fn, chosen = select(ModelFn.from_module(m), picked)
    caps = probe(fn, Gauss(), _batch(), params=chosen, connectivity="params")

    assert caps.connected == caps.informed == {"body.bias"}


def test_scoped_connectivity_pass_with_frozen_rest_and_an_unreached_subset() -> None:
    """Nothing in scope reaches the outputs: empty sets, not a failure."""

    m = _AuxHead()
    m.requires_grad_(False)
    caps = probe(
        ModelFn.from_module(m),
        Gauss(),
        _batch(),
        params={"aux.weight": m.aux.weight},
        connectivity="params",
    )

    assert caps.connected == caps.informed == frozenset()
    assert "connected" not in caps.failures
    assert not any(p.requires_grad for p in m.parameters())


@pytest.mark.filterwarnings("ignore:None of the inputs have requires_grad=True:UserWarning")
def test_scoped_connectivity_pass_behind_a_reentrant_checkpoint_is_unknown() -> None:
    """Frozen parameters outside the scope still let the graph show the checkpoint."""

    m = _CkptHead()
    m.a.requires_grad_(False)
    grad = torch.full_like(m.b.bias, 3.0)
    m.b.bias.grad = grad
    params = {"b.weight": m.b.weight}
    caps = probe(ModelFn.from_module(m), Gauss(), _batch(), params=params, connectivity="params")

    assert caps.connected is None and caps.informed is None
    assert "reentrant checkpoint" in caps.failures["connected"]
    assert m.b.bias.grad is grad and torch.equal(grad, torch.full_like(m.b.bias, 3.0))
    assert m.b.weight.grad is None and m.a.weight.grad is None
    assert not m.a.weight.requires_grad


def test_scoped_connectivity_pass_without_a_graph_is_unknown() -> None:
    """A forward under `no_grad` gives no evidence: `None`, not empty sets."""

    from laplacekit.kfac import KFAC

    class NoGrad(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(3, 2)

        def forward(self, x: Tensor) -> Tensor:
            with torch.no_grad():
                return self.lin(x)

    m = NoGrad()
    params = {"lin.weight": m.lin.weight}
    caps = probe(ModelFn.from_module(m), Gauss(), _batch(), params=params, connectivity="params")

    assert caps.connected is None and caps.informed is None
    assert "don't require gradients" in caps.failures["connected"]
    assert "don't require gradients" in caps.failures["informed"]
    assert KFAC.supports(Gaussian(), caps, ["lin.weight"])


@pytest.mark.parametrize("scoped", [False, True], ids=["all", "scoped"])
def test_connectivity_unknown_when_only_the_likelihood_has_a_graph(scoped: bool) -> None:
    """A learnable sigma gives the log-likelihood a graph; the outputs still have none."""

    from laplacekit.kfac import KFAC

    class NoGrad(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(3, 2)

        def forward(self, x: Tensor) -> Tensor:
            with torch.no_grad():
                return self.lin(x)

    m = NoGrad()
    sigma = torch.tensor(0.5, requires_grad=True)
    grad = torch.tensor(3.0)
    sigma.grad = grad
    params = {"lin.weight": m.lin.weight}
    caps = probe(
        ModelFn.from_module(m),
        Gaussian(sigma=sigma),
        _batch(),
        params=params if scoped else None,
        connectivity="params" if scoped else None,
    )

    assert caps.connected is None and caps.informed is None
    assert "don't require gradients" in caps.failures["connected"]
    assert "don't require gradients" in caps.failures["informed"]
    assert KFAC.supports(Gaussian(), caps, ["lin.weight"])
    assert sigma.grad is grad and torch.equal(grad, torch.tensor(3.0))
