r"""KFAC and EKFAC on hessiankit.

hessiankit computes the Kronecker factors of each Linear, Conv1d and Conv2d layer per
batch, with hooks on the layers and the gradients from autograd. They are per-batch sums,
which add across batches. `finalize` returns a `KronEigenbasis` per block.

By default the factors are those of Curvlinops 3.0.1 (KFAC-expand, every position in the
input factor, one gradient factor for a grouped convolution), so the numbers are those of
laplacekit 1.4, except for a Conv2d with a `padding_mode` other than zeros, whose patches
are now padded as the layer pads them. `form` and `input_positions` choose otherwise.

EKFAC runs KFAC, then a second pass that takes the curvature's diagonal in KFAC's
eigenbasis.
"""

import math
from collections.abc import Iterable, Mapping
from typing import Literal, Self, cast

import torch
from torch import Tensor, nn
from typing_extensions import TypeAliasType

from laplacekit._hessiankit import Factors, hk_output_mask, kfac_factors, layer_refusal, run
from laplacekit.core import (
    Batch,
    BlockDiag,
    Capabilities,
    CapabilityError,
    Done,
    FitContext,
    KronEigenbasis,
    Likelihood,
    Params,
    Pass,
    Requirements,
    StructureError,
    SumStat,
    added_leaf,
    added_static,
    chain,
    check_likelihood,
    position_mask,
    pytree,
    replace,
    spawn_generator,
    stat_dtype,
    static,
    tied_names,
    wide_dtype,
)
from laplacekit.likelihoods import Bernoulli, Categorical, Gaussian, _can_mask

__all__ = ["EKFAC", "KFAC", "Fisher", "KronStat"]

_FORMS = ("expand", "reduce")
_POSITIONS = ("all", "support")

Fisher = TypeAliasType("Fisher", Literal["exact", "mc", "empirical"])
r"""Which output Hessian $H_n$ a GGN method uses. `"exact"`: the likelihood's closed form
(`HasOutputHessian`); a likelihood without one raises `CapabilityError`. `"mc"`: the
Monte Carlo Fisher, from targets drawn from the model (`mc_samples` draws). `"empirical"`:
the empirical Fisher, from the batch's own targets."""


def _check_fisher(method: object, fisher: str, observed: bool = False) -> None:
    name = type(method).__name__

    if fisher not in ("exact", "mc", "empirical"):
        raise ValueError(f'{name} takes fisher="exact", "mc" or "empirical", got {fisher!r}')

    if observed and fisher != "exact":
        raise ValueError(f'{name}: observed=True replaces the Fisher, so it needs fisher="exact"')


def _check_mc(method: object, fisher: str, mc_samples: int | None) -> None:
    name = type(method).__name__

    if mc_samples is not None and fisher != "mc":
        raise ValueError(f'{name}: mc_samples only applies to fisher="mc", got fisher={fisher!r}')

    if mc_samples is not None and mc_samples < 1:
        raise ValueError(f"{name} needs mc_samples >= 1, got {mc_samples}")


def _check_form(method: object, form: str, positions: str) -> None:
    name = type(method).__name__

    if isinstance(form, bool) or form not in _FORMS:
        raise ValueError(f'{name} takes form="expand" or "reduce", got {form!r}')

    if isinstance(positions, bool) or positions not in _POSITIONS:
        raise ValueError(f'{name} takes input_positions="all" or "support", got {positions!r}')


@pytree
class KronStat:
    r"""Per-block sums of the input factor `a` and gradient factor `g`, and the weights.

    `weight` is the weight of every example, as in the other methods, so a fit's `n_data`
    counts every example. `kept` is the weight of the examples with a position the
    likelihood's mask keeps; the others add nothing to `a` and `g`. After examples of
    weight $W$, $W'$ of them kept, `a` holds $W' A$ and `g` holds $W' G$ per block, for the
    factors $A$ and $G$ of `KFAC`.

    Args:
        a: The input factor's sum per block, `[in (+1), in (+1)]`.
        g: The gradient factor's sum per block, `[out, out]`.
        weight: The weight of every example $W$, 0-dim.
        shapes: Per block, `(name, has_bias, weight_shape)`, for `finalize`.
        kept: The weight of the kept examples $W'$, 0-dim. `None` in a file saved before
            it existed, when KFAC had no masks: then it is `weight`.
    """

    a: Mapping[str, Tensor]
    g: Mapping[str, Tensor]
    weight: Tensor
    shapes: tuple[tuple[str, bool, tuple[int, ...]], ...] = static()
    # Added after 1.4: files saved before load None (no masks, so kept is the weight).
    kept: Tensor | None = added_leaf(default=None)

    @property
    def total_weight(self) -> Tensor:
        """The weight of every example."""

        return self.weight

    @property
    def kept_weight(self) -> Tensor:
        """The weight of the kept examples: `kept`, or `weight` for an old file."""

        return self.weight if self.kept is None else self.kept

    def __add__(self, other: Self, /) -> Self:
        return type(self)(
            {k: v + other.a[k] for k, v in self.a.items()},
            {k: v + other.g[k] for k, v in self.g.items()},
            self.weight + other.weight,
            self.shapes,
            self.kept_weight + other.kept_weight,
        )

    def scaled(self, s: Tensor, /) -> Self:
        """Both sums and both weights, times `s`."""

        return type(self)(
            {k: s * v for k, v in self.a.items()},
            {k: s * v for k, v in self.g.items()},
            s * self.weight,
            self.shapes,
            s * self.kept_weight,
        )


def _unsupported(lik: Likelihood) -> str | None:
    """Why KFAC can't fit `lik`, or None when it can."""

    # BCE is elementwise, so the factors don't depend on how many axes form the event.
    if isinstance(lik, Categorical | Gaussian | Bernoulli):
        return None

    return (
        f"KFAC supports Categorical, Gaussian and Bernoulli likelihoods, got "
        f"{type(lik).__name__}; use DiagGGN or DenseGGN"
    )


def _block(name: str) -> str:
    """The module path of a parameter, its block in `Layout.by_module`."""

    return name.rpartition(".")[0]


def _mismatched(lik: Likelihood | None, blocks: Iterable[str], caps: Capabilities) -> str | None:
    """Why a mask can't reach the layers `blocks`, or None.

    A mask over the output's positions leaves positions out of a layer with as many
    positions, and examples out of a layer with one. Any other layer is refused. A layer
    or output whose positions the probe didn't record (a 1.4 file) refuses nothing.
    """

    if lik is None or not _can_mask(lik) or caps.output_positions is None:
        return None

    out = caps.output_positions

    for b in blocks:
        t = caps.hooked_positions.get(b)

        if t is not None and t not in (1, out):
            return (
                f"KFAC can't mask layer {b!r}: it has {t} positions per example and the "
                f"output has {out}, so the likelihood's mask can't say which of its positions "
                f"to leave out; a mask reaches layers with the output's positions or one "
                'position. Use DenseGGN(fisher="mc") or DiagGGN(fisher="mc"), or leave the '
                "layer out of the subset"
            )

    return None


def _unhookable(
    lik: Likelihood | None,
    blocks: Iterable[str],
    caps: Capabilities,
    form: Literal["expand", "reduce"] = "expand",
    positions: Literal["all", "support"] = "all",
) -> str | None:
    """Why hessiankit can't take one of the layers `blocks`, from the probe, or None.

    A layer must run once per forward, on a fixed number of rows per example on dim 0.
    Several rows per example need `form="expand"`, `input_positions="all"` and a likelihood
    that can't mask. A layer the probe didn't count (a 1.4 file) refuses nothing.
    """

    masks = lik is not None and _can_mask(lik)
    rows = form == "expand" and positions == "all" and not masks

    for b in blocks:
        why = layer_refusal(b, caps, rows=rows)

        if why is None:
            continue

        if caps.hooked_rows.get(b, 1) != 1 and caps.hooked_calls.get(b) == 1:
            if form == "reduce":
                which = 'form="reduce" sums over each example\'s positions'
            elif positions == "support":
                which = 'input_positions="support" keeps the positions each example reaches'
            else:
                which = "the likelihood's mask applies per example"

            return (
                f"KFAC: {why}, and {which}, which needs to know the rows of each example. "
                'Use form="expand" and input_positions="all" without a mask, DiagGGN or '
                "DenseGGN, or leave the layer out of the subset"
            )

        return f"KFAC: {why}. Use DiagGGN or DenseGGN, or leave the layer out of the subset"

    return None


_LAYERS = (nn.Linear, nn.Conv1d, nn.Conv2d)


def _unfactored(blocks: Iterable[str], caps: Capabilities) -> str | None:
    """Why KFAC can't cover one of the hooked layers `blocks`, by its type, or None.

    The probe also hooks norm layers, for `DiagGGN`; KFAC has no factors for them.
    """

    for b in blocks:
        kind = caps.hooked_types.get(b)

        if kind is not None and not issubclass(kind, _LAYERS):
            return (
                f"KFAC has no Kronecker factors for {kind.__name__} layer {b!r}, only for "
                "Linear, Conv1d and Conv2d. Use DiagGGN or DenseGGN on it (a per-block "
                "hessian_approx), or leave it out of the subset"
            )

    return None


def _aliased(names: Iterable[str], tied: Mapping[str, tuple[str, ...]]) -> str | None:
    """Why KFAC can't cover `names` because one is a tied tensor, or None."""

    for n in names:
        if n in tied:
            return (
                f"KFAC sees only the hooked layer's use of a tensor, but {n!r} is tied: it is "
                f"also {', '.join(repr(o) for o in tied[n] if o != n)}; use a method that "
                "differentiates every use (DenseGGN, DiagGGN, DiagGGN(fisher='mc'))"
            )

    return None


def _unreached(names: Iterable[str], connected: frozenset[str] | None) -> str | None:
    """Why KFAC can't cover `names` because the outputs don't reach one, or None.

    `connected` is the probe's record; `None` (not recorded) refuses nothing.
    """

    if connected is None:
        return None

    missing = [n for n in names if n not in connected]

    if not missing:
        return None

    return (
        f"KFAC backpropagates from the outputs through each hooked layer, but the outputs "
        f"don't depend on {', '.join(repr(n) for n in missing)} on the probe's examples (a "
        "head the outputs don't use, say); use DiagGGN(fisher='mc'), or leave those "
        "parameters out of the subset"
    )


def _eigh(m: Tensor) -> tuple[Tensor, Tensor]:
    """Eigenvalues (clamped at zero) and eigenvectors of a Kronecker factor.

    On some finite, rank-deficient factors, such as those with many zero rows from dead
    ReLUs, LAPACK's float32 `eigh` returns NaN or fails to converge. Then it runs again in
    float64, and the result is cast back. On a device without float64 (MPS) that run is on
    the CPU.
    """

    found = _eigh_or_none(m)

    if found is None:
        device = m.device if wide_dtype(m.device) == torch.float64 else torch.device("cpu")
        # Move, then cast (and back the other way): MPS can't hold a float64 tensor.
        evals, evecs = torch.linalg.eigh(m.to(device).to(torch.float64))
        evals, evecs = (t.to(m.dtype).to(m.device) for t in (evals, evecs))
    else:
        evals, evecs = found

    return evals.clamp(min=0), evecs


def _eigh_or_none(m: Tensor) -> tuple[Tensor, Tensor] | None:
    """`eigh` of `m`, or None if LAPACK fails or returns a non-finite result."""

    try:
        evals, evecs = torch.linalg.eigh(m)
    except torch.linalg.LinAlgError:
        return None

    if not bool(torch.isfinite(evals).all() & torch.isfinite(evecs).all()):
        return None

    return evals, evecs


def _shapes(ctx: FitContext) -> tuple[tuple[str, bool, tuple[int, ...]], ...]:
    """Per block: its name, whether it has a bias, and its weight's shape."""

    shapes: list[tuple[str, bool, tuple[int, ...]]] = []

    for b, names in ctx.layout.blocks.items():
        if f"{b}.weight" not in names:
            raise CapabilityError(f"KFAC needs the weight of block {b!r} in the subset")

        shapes.append((b, f"{b}.bias" in names, tuple(ctx.layout.shapes[f"{b}.weight"])))

    return tuple(shapes)


def _first(params: Params) -> Tensor:
    if not params:
        raise CapabilityError("KFAC needs at least one parameter in the subset")

    return next(iter(params.values()))


def _d_in(bias: bool, w_shape: tuple[int, ...]) -> int:
    return math.prod(w_shape[1:]) + int(bias)


def _output_factors(
    method: "KFAC",
    params: Params,
    batch: Batch,
    generator: torch.Generator,
    ctx: FitContext,
    grouping: Literal["columns", "full"] = "columns",
) -> tuple[Factors, tuple[Tensor, tuple[int, ...]] | None]:
    """The output factors of a batch for `method`'s Fisher, and the likelihood's mask.

    With `"mc"`, the draws come from a generator seeded by one draw from `generator`.
    `grouping` groups the exact factors of several output positions (`kfac_factors`).
    """

    empirical = method.fisher == "empirical"

    if batch.weights is not None and bool((batch.weights < 0).any()):
        raise ValueError("Batch.weights must be non-negative")

    if empirical and batch.targets is None:
        raise CapabilityError(
            f"{type(method).__name__}(fisher='empirical') needs targets, but the batch has none"
        )

    lik = ctx.likelihood
    targets = cast(Tensor | None, batch.targets)
    keep = mask = None

    if _can_mask(lik):
        with torch.no_grad():
            f = ctx.model(params, batch.inputs)

        keep = position_mask(lik, f, batch.inputs, targets=targets)
        mask = None if keep is None else hk_output_mask(lik, f, keep)

    if empirical:
        y = cast(Tensor, targets)

        if isinstance(lik, Bernoulli):
            lik.check_targets(y)  # `update` may be called outside the fit's check
        elif isinstance(lik, Categorical) and keep is not None:
            # Masked positions may hold any label (255, -100); hessiankit range-checks
            # every target, so they become class 0, which the mask leaves out.
            y = torch.where(keep, y, 0)

        targets = y

    p = _first(params)
    draws = spawn_generator(generator, device=p.device) if method.fisher == "mc" else None

    def factors(f: Tensor):
        return kfac_factors(lik, f, method.fisher, method.mc_samples or 1, draws, targets, grouping)

    return factors, mask


def _batch_weight(batch: Batch, like: Tensor) -> Tensor:
    """The batch's total weight, in `like`'s dtype and on its device."""

    if batch.weights is None:
        return torch.tensor(float(batch.size), dtype=like.dtype, device=like.device)

    # Summed where the weights are, in the statistic's dtype: a float16 sum can overflow,
    # and a float64 tensor can't go to MPS.
    return batch.weights.detach().sum(dtype=like.dtype).to(like.device)


@pytree
class KFAC:
    r"""Kronecker-factored GGN per Linear, Conv1d or Conv2d layer, computed by hessiankit.

    Per layer, the per-example average curvature is approximated by $G \otimes A$, on the
    weight and bias folded into one matrix (row-major, as in `KronEigenbasis`):

    $$A = \frac{1}{W} \sum_n w_n \frac{1}{T_n} \sum_t x_{n,t} x_{n,t}^\top, \qquad
    G = \frac{1}{W} \sum_n w_n \sum_t \sum_c d_{n,t,c} \, d_{n,t,c}^\top.$$

    Here $x_{n,t}$ is the layer's input at position $t$ of example $n$ (with a 1 appended
    when the layer has a bias), over $T_n$ positions (spatial, or along a sequence), and
    the $d_{n,t,c}$ are vectors backpropagated to the layer's output at that position.
    With `"exact"` they come from the columns $c$ of a square root of the output Hessian.
    With `"mc"` and `"empirical"` there is one per position, from the score
    $\nabla_f \log p(y \mid f)$ at a target $y$ drawn from the model or at the batch's own
    target. $w_n$ is the example's weight (`Batch.weights`, 1 without them) and
    $W = \sum_n w_n$. A grouped convolution gets one $G$ and an $A$ averaged over its
    groups. A convolution's patches are padded as the layer pads them (`padding_mode`).
    Norm layers have no Kronecker factors: KFAC refuses them, and `DiagGGN` or `DenseGGN`
    takes them.

    The class axis can be anywhere (`Categorical(class_dim=1)` for logits
    `[N, C, H, W]`). A weight of $k$ counts the example $k$ times.

    A likelihood's mask (`Categorical(ignore_index=...)`, `mask_fn`, or a subclass's own)
    leaves masked positions out of the layers with as many positions as the output, in
    $A$, in $T_n$ and in $G$'s output factors: a segmentation head fits as if the void
    pixels weren't there. Layers with one position per example (a classifier's
    `Linear`) leave out the examples with no position left. Masks don't reach other layers,
    such as a strided convolution before the head, so KFAC refuses them
    (`supports`, from the probe's `hooked_positions`). An example with no position left
    still counts, with zero curvature, as in the other methods: $A$ and $G$ average over
    the kept examples of weight $W'$, and the block is $\frac{W'}{W} \, G \otimes A$.

    hessiankit takes row $n$ of a layer's input to be example $n$ of the output and, for
    a layer with as many positions as the output, its position $t$ to be the output's
    position $t$. Nothing checks either. A model that reorders the examples or positions
    between a layer and the output, as in `lin(x.flip(0)).flip(0)` or `lin(x).flip(1)`,
    gets the right factors without weights or a mask, and wrong ones with them.

    The empirical Fisher needs targets and can't apply a late $\sigma$, so it takes
    a fixed $\sigma$ such as `Gaussian(sigma=0.1)`, but not `Gaussian()`, which learns it.
    On sequence outputs `[N, T, C]` it sums the per-position $d d^\top$ (KFAC-expand), so
    it does not factor the same matrix as `DenseGGN(fisher="empirical")`, whose gradient
    is per sequence.

    Tied tensors are refused, since the hooks see only the layer's own use. So are
    parameters the probe found the outputs don't depend on (`Capabilities.connected`), such
    as an auxiliary head that runs but isn't returned, a parameter also used outside its
    layer's call, and a layer that runs more than once per forward (a shared encoder) or
    doesn't see the examples on dim 0 of its input (sequence first, `[T, N, D]`). The probe
    finds the last two before any data (`Capabilities.hooked_calls`, `hooked_rows`). A layer
    that sees several rows per example on dim 0 (both sides of a pair in one call, say)
    needs the probe's count: a fit without the probe, or with capabilities saved by 1.4,
    refuses it.

    `form` decides what KFAC does with a layer that sees several positions per example
    (tokens, pixels). `"expand"`, the default, treats each position like an example, as
    above. Keep it when the output has a prediction per position (a language model, a
    segmentation network), or for layers whose positions mix, such as attention. Pick
    `"reduce"` when the positions are pooled into one prediction per example (a CNN
    classifier with global average pooling, a transformer classifier on its mean token):
    it sums the $d_{n,t,c}$ over the positions before taking outer products and takes the
    mean input $\bar{x}_n = \frac{1}{T_n} \sum_t x_{n,t}$,

    $$A = \frac{1}{W} \sum_n w_n \bar{x}_n \bar{x}_n^\top, \qquad
    G = \frac{1}{W} \sum_n w_n \sum_c \Big(\sum_t d_{n,t,c}\Big)
    \Big(\sum_t d_{n,t,c}\Big)^\top.$$

    A layer whose output gradients cancel over its positions gets a $G$ close to zero with
    `"reduce"`, and a `HessiankitWarning` says so. Layers with one position per example get
    the same factors with either form. `"reduce"` refuses a layer that sees several rows
    per example on dim 0 (both sides of a pair in one call, say), since it can't tell
    which rows to sum.

    `input_positions` decides which positions go into $A$ and $T_n$. `"all"`, the
    default, takes every one. Pick `"support"` when a layer runs on every position but the
    output reads only some of them, such as a head run on every token of which only the
    last is read: then $A$ holds only the positions the output's gradients reach, the last
    token's. An example none of whose positions they reach keeps all of them. $G$ is the
    same either way. `"support"` refuses a layer that sees several rows per example on
    dim 0, since it can't tell which rows belong to which example.

    Each batch costs one forward and one backward pass per output factor: the number of
    classes (or outputs) with `"exact"`, `mc_samples` with `"mc"`, one with
    `"empirical"`. A masked likelihood adds a forward without gradients. Put the model in
    eval mode first: hessiankit warns about a module in training mode, with a
    `UserWarning` (`hessiankit.HessiankitWarning`). To silence it, use
    `warnings.filterwarnings("ignore", message="the model is in training mode")`, or
    `warnings.simplefilter("ignore", hessiankit.HessiankitWarning)` after
    `import hessiankit`.

    Args:
        fisher: `"exact"` uses the exact output Hessian, `"mc"` sampled targets,
            seeded from the batch's generator, and `"empirical"` the batch's own targets.
        mc_samples: Sampled targets per example for `fisher="mc"`, at least 1 (1 when
            `None`). Refused with another `fisher`.
        form: `"expand"` treats each position of a layer like an example; `"reduce"` sums
            over the positions first, for outputs pooled over them.
        input_positions: `"all"` puts every position in $A$; `"support"` only those the
            output's gradients reach.

    Raises:
        ValueError: `fisher` is not `"exact"`, `"mc"` or `"empirical"`, `mc_samples`
            comes without `fisher="mc"` or is below 1, `form` is not `"expand"` or
            `"reduce"`, or `input_positions` is not `"all"` or `"support"`.
    """

    fisher: Fisher = static(default="exact")
    mc_samples: int | None = static(default=None)
    form: Literal["expand", "reduce"] = added_static(default="expand")
    input_positions: Literal["all", "support"] = added_static(default="all")

    def __post_init__(self) -> None:
        _check_fisher(self, self.fisher)
        _check_mc(self, self.fisher, self.mc_samples)

        _check_form(self, self.form, self.input_positions)

    @staticmethod
    def supports(
        likelihood: Likelihood | None,
        /,
        caps: Capabilities | None = None,
        names: Iterable[str] = (),
    ) -> bool:
        """Whether KFAC can fit `likelihood` on the parameters `names`.

        `init` raises for everything refused here.

        Args:
            likelihood: The likelihood, or None to skip its check. KFAC takes `Gaussian`,
                `Bernoulli` and `Categorical` (any `class_dim`, masked or not).
            caps: The probe's capabilities, read for the tied tensors `caps.tied`, the
                parameters the outputs depend on, `caps.connected`, each layer's calls and
                rows per example (`caps.hooked_calls`, `caps.hooked_rows`), and for a
                likelihood that can mask, the positions of each layer and of the output.
                None skips these checks.
            names: Parameter names. A name of a tied tensor is refused, since the hooks see
                only one of its uses. So is a name missing from `caps.connected` when the
                probe recorded it: KFAC can't backpropagate to a layer the outputs don't
                reach. So is a name of a layer that runs more than once per forward, or
                doesn't see a fixed number of rows per example on dim 0, when the probe
                counted its calls. With a likelihood that can mask, so is a name of a layer
                whose positions are neither the output's nor one, or that sees several
                rows per example.

        Returns:
            True unless the likelihood, a hooked layer of another type than Linear, Conv1d
            or Conv2d (a norm layer), a tied tensor, an unreached parameter, a layer
            hessiankit can't hook or a layer a mask can't reach rules KFAC out. `init`
            also refuses several rows per example with `form="reduce"`.
        """

        if likelihood is not None and _unsupported(likelihood) is not None:
            return False

        if caps is None:
            return True

        names = list(names)

        blocks = {_block(n) for n in names}

        return (
            _unfactored(blocks, caps) is None
            and _aliased(names, caps.tied) is None
            and _unreached(names, caps.connected) is None
            and _mismatched(likelihood, blocks, caps) is None
            and _unhookable(likelihood, blocks, caps) is None
        )

    @property
    def requires(self) -> Requirements:
        """Needs hooks on `nn.Linear`, `nn.Conv1d` and `nn.Conv2d`.

        With `"empirical"`, also targets and a likelihood without late hyperparameters.
        """

        if self.fisher == "empirical":
            return Requirements(hooks=_LAYERS, needs_targets=True, late_scale=False)

        return Requirements(hooks=_LAYERS)

    def init(self, params: Params, ctx: FitContext, /) -> KronStat:
        """Zero factor sums per block, `[in (+1), in (+1)]` and `[out, out]`.

        Args:
            params: The params the curvature is taken at.
            ctx: The fit's context.

        Returns:
            A statistic $e$ with $e + s = s$ for every statistic $s$ of this fit.

        Raises:
            CapabilityError: The likelihood is not one KFAC takes (see `supports`), the
                model was not built from an `nn.Module`, a block is a hooked layer of
                another type than Linear, Conv1d or Conv2d (a norm layer), the capabilities
                miss `requires` (`Capabilities.check`, which also refuses blocks not reached
                by hooks or of another type, and parameters that were `selected`, since
                hooks see whole tensors), the likelihood has a late hyperparameter with
                `"empirical"`, a parameter is a tied tensor or one the outputs don't depend
                on (`caps.connected`), a layer runs more than once per forward or doesn't
                see a fixed number of rows per example on dim 0 (when the probe counted
                its calls), a layer sees several rows per example with `form="reduce"`,
                `input_positions="support"` or a likelihood that can mask, the likelihood
                can mask and a layer's positions are neither the output's nor one, there are
                no parameters, or a block has no weight in the subset.
        """

        unsupported = _unsupported(ctx.likelihood)

        if unsupported is not None:
            raise CapabilityError(unsupported)

        if ctx.model.module is None:
            raise CapabilityError("KFAC needs a model built from an nn.Module")

        blocks = ctx.layout.blocks
        unfactored = _unfactored(blocks, ctx.caps)

        if unfactored is not None:
            raise CapabilityError(unfactored)

        ctx.caps.check(self.requires, "KFAC", blocks=blocks)
        check_likelihood(self.requires, ctx.likelihood, "KFAC")

        aliased = _aliased((n for ns in blocks.values() for n in ns), tied_names(ctx.model.module))

        if aliased is not None:
            raise CapabilityError(aliased)

        unreached = _unreached((n for ns in blocks.values() for n in ns), ctx.caps.connected)

        if unreached is not None:
            raise CapabilityError(unreached)

        mismatched = _mismatched(ctx.likelihood, blocks, ctx.caps)

        if mismatched is not None:
            raise CapabilityError(mismatched)

        unhookable = _unhookable(ctx.likelihood, blocks, ctx.caps, self.form, self.input_positions)

        if unhookable is not None:
            raise CapabilityError(unhookable)

        p = _first(params)
        dtype = stat_dtype(p.dtype)
        a: dict[str, Tensor] = {}
        g: dict[str, Tensor] = {}
        shapes = _shapes(ctx)

        for b, bias, w_shape in shapes:
            d_in = _d_in(bias, w_shape)
            a[b] = torch.zeros(d_in, d_in, dtype=dtype, device=p.device)
            g[b] = torch.zeros(w_shape[0], w_shape[0], dtype=dtype, device=p.device)

        zero = torch.zeros((), dtype=dtype, device=p.device)

        return KronStat(a, g, zero, shapes, zero)

    def update(
        self,
        stat: KronStat,
        params: Params,
        batch: Batch,
        generator: torch.Generator,
        ctx: FitContext,
        /,
    ) -> KronStat:
        r"""Add the batch's factor sums, computed by hessiankit at `params`.

        With grad enabled and `params` requiring grad, the sums are differentiable in
        `params`.

        Args:
            stat: The statistic so far.
            params: The params the curvature is taken at.
            batch: The batch to add. Its weights weigh the examples.
            generator: The batch's generator. With `fisher="mc"`, the targets are drawn
                from a generator seeded by one draw from it (`lk.core.spawn_generator`).
            ctx: The fit's context.

        Returns:
            `stat` with the batch added. Updating with batches $a$, then $b$, equals adding
            the statistics of $a$ and of $b$.

        Raises:
            CapabilityError: The batch has no targets with `"empirical"` or with a
                likelihood that masks by its targets, or hessiankit can't handle a layer
                (a parameter used outside its layer's call, say), or a layer sees another
                number of rows per example than the probe found (one when it found none),
                or several with weights.
            ValueError: A weight is negative, or a `Bernoulli` target lies outside
                $[0, 1]$ with `"empirical"`.
            StructureError: A per-output $\sigma$ doesn't fit the outputs' event shape, the
                weights don't fit the batch, or a mask doesn't fit a layer's positions.
        """

        factors, mask = _output_factors(self, params, batch, generator, ctx)

        blocks = list(stat.a)
        res = run(
            ctx,
            params,
            batch,
            factors,
            blocks=blocks,
            what="KFAC",
            kfac=self.form,
            output_mask=mask,
            a_positions=self.input_positions,
        )

        dtype = stat.weight.dtype
        total = res.kron[blocks[0]].total_weight
        a: dict[str, Tensor] = {}
        g: dict[str, Tensor] = {}

        for b, bias, w_shape in stat.shapes:
            layer = res.kron[b]

            if not torch.equal(layer.total_weight, total):
                raise StructureError(
                    f"KFAC: layers {blocks[0]!r} and {b!r} count different examples "
                    f"({float(total)} and {float(layer.total_weight)}); a mask must drop "
                    "the same examples from every layer"
                )

            # A layer with a bias gets the ones column even when the subset leaves the bias out.
            la = layer.a if layer.a.shape[0] == _d_in(bias, w_shape) else layer.a[:-1, :-1]
            a[b] = stat.a[b] + la.to(dtype)
            g[b] = stat.g[b] + layer.g.to(dtype)

        every = _batch_weight(batch, stat.weight)

        return KronStat(a, g, stat.weight + every, stat.shapes, stat.kept_weight + total.to(dtype))

    def finalize(self, stat: KronStat, /) -> BlockDiag[KronEigenbasis]:
        r"""$G \otimes A$ per block, as a `KronEigenbasis`.

        It holds the eigenvectors of $A$ and $G$ and the eigenvalues
        $c \, \lambda_G \lambda_A^\top$, with each factor's negative eigenvalues (round-off)
        clamped to zero. $A$ and $G$ are averages over the kept examples, and
        $c = W' / W$ is the kept examples' share of the weight (1 without a mask), so
        masked examples count as examples with zero curvature, as in the other methods.
        The Kronecker factors are kept in `factors`, with count $c$.

        Args:
            stat: The statistic over all the data, after `all_reduce`.

        Returns:
            The per-example average $\bar{C} = \sum_n w_n C_n / \sum_n w_n$. The posterior
            multiplies it by `scale`.
        """

        if bool(stat.weight == 0):
            raise ValueError("cannot finalize: total weight is zero")

        blocks: dict[str, KronEigenbasis] = {}
        # With every example masked, the sums are zero: so are the factors and the count.
        kept = stat.kept_weight
        per = torch.where(kept == 0, torch.ones_like(kept), kept)
        count = kept / stat.weight

        for b, has_bias, w_shape in stat.shapes:
            la, qa = _eigh(stat.a[b] / per)
            lg, qg = _eigh(stat.g[b] / per)
            c = count.to(la.dtype)
            blocks[b] = KronEigenbasis(
                qa, qg, c * torch.outer(lg, la), has_bias, w_shape, (la, lg, c)
            )

        return BlockDiag(blocks)

    def template(self, params: Params, ctx: FitContext, /) -> BlockDiag[KronEigenbasis]:
        """Identity eigenbases with zero eigenvalues and zero Kronecker factors.

        Args:
            params: The params the curvature is taken at.
            ctx: The fit's context.

        Returns:
            A zero operator with the operator types, blocks, static fields, leaf shapes
            and dtypes that `finalize` returns.

        Raises:
            CapabilityError: There are no parameters, or a block has no weight in the
                subset.
        """

        p = _first(params)
        dtype = stat_dtype(p.dtype)
        blocks: dict[str, KronEigenbasis] = {}

        for b, bias, w_shape in _shapes(ctx):
            d_in, out = _d_in(bias, w_shape), w_shape[0]
            zeros = torch.zeros(out, d_in, dtype=dtype, device=p.device)
            blocks[b] = KronEigenbasis(
                torch.eye(d_in, dtype=dtype, device=p.device),
                torch.eye(out, dtype=dtype, device=p.device),
                zeros,
                bias,
                w_shape,
                (zeros[0], zeros[:, 0], zeros.new_zeros(())),
            )

        return BlockDiag(blocks)


@pytree
class EKFAC:
    r"""Eigenvalue-corrected KFAC (George et al., 2018): KFAC's eigenbasis, refitted eigenvalues.

    ```python
    post = lk.laplace(model, loader, lk.Categorical(), hessian_approx=lk.EKFAC())
    ```

    It takes two passes over the data. The first is `KFAC` with the same options, and its
    factors give the eigenbasis $Q = Q_G \otimes Q_A$ per layer. The second keeps $Q$ and
    replaces KFAC's eigenvalues $\lambda_G \lambda_A^\top$ by the diagonal of the curvature
    in that basis,

    $$S = \frac{1}{W} \sum_n w_n \sum_c \big(Q_G^\top D_{n,c} Q_A\big)^{\odot 2}, \qquad
    D_{n,c} = \sum_t d_{n,t,c} \, x_{n,t}^\top,$$

    with $D_{n,c}$ the gradient of example $n$ along output factor $c$, on the weight and
    bias folded into one matrix, and the rest as in `KFAC`. The gradient sums over the
    example's positions before it is squared, so `form` and `input_positions` shape the
    first pass only.

    What $S$ is the diagonal of depends on `fisher`:

    - `"exact"`: the GGN, $Q^\top \bar{C} Q$ for the layer's block $\bar{C}$. Of the
      matrices with eigenvectors $Q$, EKFAC's is then the closest to $\bar{C}$ in Frobenius
      norm, and KFAC's is one of those matrices. The output factors are the columns of a
      square root of the output Hessian, one set per output position, so each batch takes
      positions times classes backward passes in the second pass: a sequence of $T$
      tokens over $C$ classes takes $T C$. Use `fisher="mc"` for large outputs.
    - `"mc"`: a Monte Carlo estimate of the same matrix, from `mc_samples` drawn targets
      per example.
    - `"empirical"`: the empirical Fisher of whole examples,
      $\frac{1}{W} \sum_n w_n g_n g_n^\top$ with $g_n$ the gradient of example $n$'s
      log-likelihood, summed over its positions. On outputs with several positions it
      is not the matrix `KFAC(fisher="empirical")` factors, which sums the outer products
      position by position.

    EKFAC fits what KFAC fits and refuses what KFAC refuses, in the first pass, before any
    data. With `"mc"`, each pass draws its own targets from the fit's generator, so a fit
    with the same generator gives the same result. The default `hessian_approx` never
    picks EKFAC.

    The result holds a `KronEigenbasis` per layer with no Kronecker factors
    (`factors=()`), so `lk.priors.KronSum` can't take an EKFAC posterior. In a fit by
    hand, the eigenvalues are differentiable in the params and the basis is detached, so
    products and solves with the result differentiate through the eigenvalues only.

    Args:
        fisher: As in `KFAC`, for both passes.
        mc_samples: As in `KFAC`, for both passes.
        form: As in `KFAC`, for the first pass.
        input_positions: As in `KFAC`, for the first pass.

    Raises:
        ValueError: An option `KFAC` refuses.
    """

    fisher: Fisher = static(default="exact")
    mc_samples: int | None = static(default=None)
    form: Literal["expand", "reduce"] = static(default="expand")
    input_positions: Literal["all", "support"] = static(default="all")

    def __post_init__(self) -> None:
        _check_fisher(self, self.fisher)
        _check_mc(self, self.fisher, self.mc_samples)
        _check_form(self, self.form, self.input_positions)

    @staticmethod
    def supports(
        likelihood: Likelihood | None,
        /,
        caps: Capabilities | None = None,
        names: Iterable[str] = (),
    ) -> bool:
        """Whether EKFAC can fit `likelihood` on the parameters `names`: as `KFAC.supports`.

        Args:
            likelihood: The likelihood, or None to skip its check.
            caps: The probe's capabilities, or None to skip the checks that read them.
            names: Parameter names.

        Returns:
            What `KFAC.supports` returns.
        """

        return KFAC.supports(likelihood, caps, names)

    @property
    def _kfac(self) -> KFAC:
        return KFAC(self.fisher, self.mc_samples, self.form, self.input_positions)

    @property
    def requires(self) -> Requirements:
        """What `KFAC` with the same `fisher` requires."""

        return self._kfac.requires

    def plan(self, params: Params, ctx: FitContext, /) -> Pass[BlockDiag[KronEigenbasis]]:
        """`KFAC`, then the curvature's diagonal in its eigenbasis.

        Args:
            params: The params the curvature is taken at.
            ctx: The fit's context.

        Returns:
            The first pass. Its `init` raises what `KFAC.init` raises.
        """

        kfac = self._kfac

        def then(basis: BlockDiag[KronEigenbasis]) -> Pass[BlockDiag[KronEigenbasis]]:
            return chain(_Corrected(kfac, basis), then=Done)

        return chain(kfac, then=then)

    def template(self, params: Params, ctx: FitContext, /) -> BlockDiag[KronEigenbasis]:
        """Identity eigenbases with zero eigenvalues and no Kronecker factors.

        Args:
            params: The params the curvature is taken at.
            ctx: The fit's context.

        Returns:
            A zero operator with the structure the second pass returns.

        Raises:
            CapabilityError: There are no parameters, or a block has no weight in the
                subset.
        """

        blocks = self._kfac.template(params, ctx).blocks

        return BlockDiag({b: replace(op, factors=()) for b, op in blocks.items()})


@pytree
class _Corrected:
    """EKFAC's second pass: the curvature's diagonal in the eigenbases of `basis`.

    Its statistic holds, per block, the sum of the squared gradients in the basis,
    `[out, in (+1)]`, and the weight of every example.
    """

    kfac: KFAC = static()
    basis: BlockDiag[KronEigenbasis]

    @property
    def requires(self) -> Requirements:
        return self.kfac.requires

    def init(self, params: Params, ctx: FitContext, /) -> SumStat:
        p = _first(params)
        dtype = stat_dtype(p.dtype)
        sums = {b: torch.zeros_like(op.evals, dtype=dtype) for b, op in self.basis.blocks.items()}

        return SumStat(sums, torch.zeros((), dtype=dtype, device=p.device))

    def update(
        self,
        stat: SumStat,
        params: Params,
        batch: Batch,
        generator: torch.Generator,
        ctx: FitContext,
        /,
    ) -> SumStat:
        # Each example's gradient is summed over its positions before it is squared, so the
        # exact factors give each position its own: grouped by column, cross terms between
        # positions would enter.
        factors, mask = _output_factors(self.kfac, params, batch, generator, ctx, "full")

        # The basis is held fixed: an eigenvector's gradient is unbounded where eigenvalues
        # repeat, as the zero ones of a rank-deficient factor do.
        blocks = self.basis.blocks
        qa = {b: op.evecs_a.detach() for b, op in blocks.items()}
        qg = {b: op.evecs_g.detach() for b, op in blocks.items()}

        res = run(
            ctx,
            params,
            batch,
            factors,
            blocks=list(blocks),
            what="EKFAC",
            output_mask=mask,
            ekfac=(qa, qg),
        )

        sums: dict[str, Tensor] = {}

        for b, op in blocks.items():
            s = res.ekfac[b].scale

            # A layer with a bias gets its column even when the subset leaves the bias out.
            if s.shape[-1] != op.evals.shape[-1]:
                s = s[:, :-1]

            sums[b] = stat.sum[b] + s.to(stat.weight.dtype)

        return SumStat(sums, stat.weight + _batch_weight(batch, stat.weight))

    def finalize(self, stat: SumStat, /) -> BlockDiag[KronEigenbasis]:
        if bool(stat.weight == 0):
            raise ValueError("cannot finalize: total weight is zero")

        blocks: dict[str, KronEigenbasis] = {}

        # The detached basis the sums were taken in, so the result differentiates through
        # the corrected eigenvalues only.
        for b, op in self.basis.blocks.items():
            evals = (stat.sum[b] / stat.weight).to(op.evals.dtype)
            qa, qg = op.evecs_a.detach(), op.evecs_g.detach()
            blocks[b] = KronEigenbasis(qa, qg, evals, op.has_bias, op.weight_shape)

        return BlockDiag(blocks)
