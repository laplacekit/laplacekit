"""The one place that calls hessiankit.

`run` computes per-batch curvature sums for hooked layers with `hk.compute`.
`kfac_factors` builds the output factors of a built-in likelihood for KFAC, and
`diag_factors` those of any likelihood for the GGN diagonal, exact or sampled. hessiankit's errors
become laplacekit's: a model it can't handle is a `CapabilityError`, factors or masks
that don't fit the outputs are a `StructureError`.
"""

import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from types import EllipsisType
from typing import ClassVar, Literal, cast

import hessiankit as hk
import torch
from torch import Tensor, nn

from laplacekit.core import (
    Batch,
    Capabilities,
    CapabilityError,
    FitContext,
    HasEventAxes,
    Inputs,
    Likelihood,
    Outputs,
    Params,
    StructureError,
    Targets,
    log_prob,
    observed_output_hessian,
    output_hessian,
    sample,
    stat_dtype,
)
from laplacekit.likelihoods import Bernoulli, Categorical, Gaussian

Kind = Literal["exact", "mc", "empirical"]


def layer_refusal(block: str, caps: Capabilities, *, rows: bool) -> str | None:
    """Why the probe says hessiankit can't take the layer `block`, or None.

    hessiankit takes a layer called once per forward, on one row per example on dim 0 of
    its input, or with `rows`, on a fixed number of rows per example (see `_Rows`). A layer
    the probe didn't count (`caps.hooked_calls`, empty in capabilities saved by 1.4)
    refuses nothing here; `counted` tells it apart.
    """

    calls = caps.hooked_calls.get(block)

    if calls is None:
        return None

    if calls != 1:
        return (
            f"layer {block!r} runs {calls} times in the forward pass (a shared layer, say), "
            "and the hooks need one call per forward"
        )

    k = caps.hooked_rows.get(block)

    if k is None and "hooked_rows" in caps.failures:
        return (
            f"layer {block!r} has no rows per example from the probe: either it doesn't see "
            "the examples on dim 0 of its input, or the probe's forward on one example "
            f"failed before reaching it ({caps.failures['hooked_rows']})"
        )

    if k is None:
        return (
            f"layer {block!r} doesn't see the examples on dim 0 of its input, a fixed number "
            "of rows each (a layer on [T, N, D], sequence first, or on [2, N, D], the sides "
            "of a pair stacked on a new dim 0, say)"
        )

    if k != 1 and not rows:
        return f"layer {block!r} sees {k} rows per example on dim 0 of its input"

    return None


def counted(block: str, caps: Capabilities) -> bool:
    """Whether the probe counted the calls of the layer `block`, so `layer_refusal` knows.

    Capabilities saved by 1.4 don't, and hessiankit may still refuse such a layer at the
    first batch.
    """

    return block in caps.hooked_calls


@dataclass(frozen=True)
class _Rows:
    """A built-in layer rule that also takes several rows per example on dim 0.

    A model can run a layer on k rows per example, stacked on dim 0: both sides of a pair
    in one call, say. Then the rows count as Curvlinops 3.0.1 counts them: each adds its
    inputs to `A` in full, as an example would (`rows` records k, and `run` scales `A` by
    it), and its output gradients to `G`. These sums don't depend on which row belongs to
    which example when every example weighs the same, so the rows are grouped in order.
    Per-example weights and masks do depend on it, so a layer with several rows per
    example refuses them.

    k is the probe's (`expected`, from `Capabilities.hooked_rows`); a batch on which the
    layer sees another number is refused. A layer the probe didn't record takes k from
    each batch.
    """

    inner: hk.LayerRule
    what: str
    plain: bool
    batch: dict[str, int]
    rows: dict[str, int]
    expected: Mapping[str, int]

    def check(self, module: nn.Module, x: Tensor, name: str, /) -> None:
        self.inner.check(module, x, name)
        n = self.batch["n"]
        k = self.expected.get(name)

        if k is None:
            if x.shape[0] == n or x.shape[0] % n != 0:
                return

            k = x.shape[0] // n
        elif x.shape[0] != k * n:
            raise CapabilityError(
                f"{self.what}: layer {name!r} sees {x.shape[0]} rows for {n} examples, but "
                f"the probe found {k} per example; a layer must see the same number of rows "
                "per example on every batch"
            )

        if k == 1:
            return

        self.rows[name] = k

        if not self.plain:
            raise CapabilityError(
                f"{self.what}: layer {name!r} sees {k} rows per example "
                f"({x.shape[0]} rows for {n} examples), and per-example weights or masks "
                "need to know which rows belong to which example; fit without them"
            )

    def inputs(self, module: nn.Module, x: Tensor, /) -> Tensor:
        return self._grouped(self.inner.inputs(module, x))

    def grads(self, module: nn.Module, g: Tensor, /) -> Tensor:
        return self._grouped(self.inner.grads(module, g))

    def _grouped(self, t: Tensor) -> Tensor:
        """`[k N, T, ...]` as `[N, k T, ...]`; hessiankit refuses other row counts."""

        n = self.batch["n"]

        if t.shape[0] == n or t.shape[0] % n != 0:
            return t

        return t.reshape(n, -1, *t.shape[2:])


@dataclass(frozen=True)
class _Coherence:
    """How much each layer's output gradients agree across an example's positions.

    The state is `(summed, squares)`: `sum_n w_n sum_e ||sum_t d_nte||^2` and
    `sum_n w_n sum_e sum_t ||d_nte||^2`, the traces of the reduce and expand forms' `G`.
    Their ratio is near 0 when the gradients cancel over the positions.
    """

    requires: ClassVar[hk.Requirements] = hk.Requirements()

    def init(self, layer: hk.Layer, /) -> tuple[Tensor, Tensor]:
        zero = torch.zeros((), dtype=layer.dtype, device=layer.device)

        return zero, zero

    def update(self, state: tuple[Tensor, Tensor], c: hk.Capture, /) -> tuple[Tensor, Tensor]:
        d = c.d.detach()
        summed = (c.weight * d.sum(1).square().sum(-1)).sum()
        squares = (c.weight * d.square().sum((1, 2))).sum()

        return state[0] + summed, state[1] + squares

    def merge(self, a: tuple[Tensor, Tensor], b: tuple[Tensor, Tensor], /) -> tuple[Tensor, Tensor]:
        return a[0] + b[0], a[1] + b[1]


def _warn_cancelled(what: str, coherence: Mapping[str, tuple[Tensor, Tensor]]) -> None:
    """Warn, as `hk.kfac(form="reduce")` does, for each layer whose gradients cancel."""

    for name, (summed, squares) in coherence.items():
        if squares <= 0 or summed / squares >= hk.REDUCE_CANCEL_RATIO:
            continue

        warnings.warn(
            f"{what}: the output gradients of layer {name!r} cancel over its positions, so "
            f"the reduce form's G is close to zero (their coherence is below "
            f'{hk.REDUCE_CANCEL_RATIO}). Use form="expand" for this model',
            hk.HessiankitWarning,
            stacklevel=4,
        )


def run(
    ctx: FitContext,
    params: Params,
    batch: Batch,
    factors: Callable[[Tensor], hk.OutputFactors],
    *,
    blocks: Sequence[str],
    what: str,
    diagonal: bool = False,
    create_graph: bool | None = None,
    kfac: Literal["expand", "reduce"] | None = None,
    output_mask: tuple[Tensor, tuple[int, ...]] | None = None,
    a_positions: Literal["all", "support"] = "all",
) -> hk.Result:
    """Run `hk.compute` on one batch for the layers `blocks`, at `params`.

    The model runs through `ctx.model`, so a transform in its forward is included. The
    results carry a graph in `params` when grad is enabled and a parameter requires it.

    Args:
        ctx: The fit's context; its model must hold a module.
        params: The parameters of the blocks, by full name.
        batch: The batch. Its weights weigh the examples.
        factors: The output factors, given the outputs.
        blocks: Module paths of the layers.
        what: The method's name, put first in error messages.
        diagonal: Compute the exact GGN diagonal.
        create_graph: Keep the results' graph. `None` keeps it when grad is enabled and
            a parameter in `params` requires grad. A caller that closes over other
            parameters in its model passes whether any of those requires grad too.
        kfac: Compute the Kronecker factors in this form, with one `G` for a grouped
            convolution, as Curvlinops 3.0.1 does. With `"expand"` (and no diagonal), a
            Linear or Conv2d layer may see k rows per example on dim 0, k as the probe
            found (`Capabilities.hooked_rows`). With `"reduce"`,
            a layer whose output gradients cancel over its positions gets a
            `HessiankitWarning`, as from `hk.kfac(form="reduce")`.
        output_mask: The output mask with size 1 on each event axis, and the event axes.
        a_positions: The positions in `A` and `T_n`: every one (`"all"`, as Curvlinops
            3.0.1), or those the output gradients reach (`"support"`). For `kfac` only.

    Returns:
        hessiankit's result: per layer, sums over the batch and the total weight.

    Raises:
        CapabilityError: hessiankit can't handle a layer: it has no rule, runs other than
            once, isn't reached by the outputs, or its parameter is used outside its call;
            or a layer sees several rows per example, and the batch has weights or a mask
            or `kfac` is `"reduce"`.
        StructureError: The factors, weights or mask don't fit the outputs or the layers.
    """

    module = ctx.model.module

    if module is None:
        raise CapabilityError(f"{what} needs a model built from an nn.Module")

    names = [n for b in blocks for n in ctx.layout.blocks[b]]
    own = {n: params[n] for n in names}
    layers = set(blocks)

    batch_size: dict[str, int] = {}

    # Every tensor of the layers goes through the model, a bias outside the subset too:
    # hessiankit differentiates each, and checks its gradient against the layer's.
    def call(p: Mapping[str, Tensor], x: Inputs) -> Tensor:
        mine = {n: t for n, t in p.items() if n.rpartition(".")[0] in layers}
        out = cast(Tensor, ctx.model(mine, x))
        batch_size["n"] = out.shape[0]

        return out

    rules: Mapping[type[nn.Module], hk.LayerRule] = hk.DEFAULT_RULES
    rows: dict[str, int] = {}

    if kfac == "expand" and not diagonal:
        plain = batch.weights is None and output_mask is None
        own_rules = {
            t: _Rows(rule, what, plain, batch_size, rows, ctx.caps.hooked_rows)
            for t, rule in ((nn.Linear, hk.LinearRule()), (nn.Conv2d, hk.Conv2dRule()))
        }
        rules = {**hk.DEFAULT_RULES, **own_rules}

    extra: dict[str, hk.Reduction] = {}

    if kfac == "reduce":
        extra["coherence"] = _Coherence()

    first = next(iter(own.values()))
    if create_graph is None:
        create_graph = any(p.requires_grad for p in own.values())

    graph = torch.is_grad_enabled() and create_graph
    mask, axes = (None, None) if output_mask is None else output_mask

    try:
        res = hk.compute(
            module,
            own,
            batch.inputs,
            factors,
            layers=list(blocks),
            call=call,
            diagonal=diagonal,
            kfac=kfac,
            a_positions=a_positions if kfac is not None else None,
            conv_groups="average" if kfac is not None else None,
            weights=batch.weights,
            output_mask=mask,
            event_axes=axes,
            dtype=stat_dtype(first.dtype),
            rules=rules,
            create_graph=graph,
            reductions=extra,
        )
    except (hk.UnsupportedLayerError, hk.CaptureError) as e:
        raise CapabilityError(f"{what}: {e}") from e
    except hk.FactorError as e:
        raise StructureError(f"{what}: {e}") from e

    if "coherence" in res.extra:
        _warn_cancelled(what, res.extra["coherence"])

    if not rows:
        return res

    kron = {b: replace(k, a=k.a * rows.get(b, 1)) for b, k in res.kron.items()}

    return replace(res, kron=kron)


def hk_output_mask(lik: Likelihood, f: Outputs, keep: Tensor) -> tuple[Tensor, tuple[int, ...]]:
    """A position mask in hessiankit's layout, with the output's event axes.

    `keep` is shaped like f without its event axes (`position_mask`). hessiankit takes one
    axis per output axis, size 1 on the event axes. The event axes come from
    `HasEventAxes`, else they are the trailing axes of f.
    """

    ft = cast(Tensor, f)

    if isinstance(lik, HasEventAxes):
        axes = tuple(sorted({a % ft.ndim for a in lik.event_axes(f)}))
    else:
        axes = tuple(range(keep.ndim, ft.ndim))

    for a in axes:
        keep = keep.unsqueeze(a)

    return keep, axes


def kfac_factors(
    lik: Likelihood,
    f: Tensor,
    fisher: Kind,
    mc_samples: int,
    generator: torch.Generator | None,
    targets: Tensor | None,
) -> hk.OutputFactors:
    r"""The output factors of a `Categorical`, `Bernoulli` or `Gaussian`, a column each.

    For a Gaussian, the factors carry $\sigma$: a fixed one, per output or a scalar, or
    1 for the unit Gaussian of a late fit.

    Args:
        lik: The likelihood.
        f: The outputs.
        fisher: Which output Hessian: the exact one, MC draws or the targets' scores.
        mc_samples: Draws per example for `"mc"`.
        generator: The generator of the draws for `"mc"`.
        targets: The targets for `"empirical"`, valid at every position (masked ones
            replaced). Not read otherwise.

    Returns:
        The factors, `[E, *f.shape]`.

    Raises:
        StructureError: A per-output $\sigma$ doesn't fit the outputs, or the factors
            don't fit them.
        CapabilityError: The likelihood is not one of the three.
    """

    y = targets if fisher == "empirical" else None

    try:
        if isinstance(lik, Categorical):
            return hk.categorical(
                f,
                kind=fisher,
                targets=y,
                generator=generator,
                mc_samples=mc_samples,
                class_dim=lik.class_dim,
                grouping="columns",
            )

        if isinstance(lik, Bernoulli):
            return hk.bernoulli(
                f,
                kind=fisher,
                targets=y,
                generator=generator,
                mc_samples=mc_samples,
                grouping="columns",
            )

        if isinstance(lik, Gaussian):
            sigma = 1.0 if lik.sigma is None else _sigma_like(lik, f)

            return hk.gaussian(
                f,
                kind=fisher,
                sigma=sigma,
                targets=y,
                generator=generator,
                mc_samples=mc_samples,
                grouping="columns",
            )
    except hk.FactorError as e:
        raise StructureError(str(e)) from e

    raise CapabilityError(
        f"KFAC supports Categorical, Gaussian and Bernoulli likelihoods, got {type(lik).__name__}"
    )


def _sigma_like(lik: Gaussian, f: Tensor) -> Tensor:
    """The fixed sigma, checked against f and broadcast to its shape, detached."""

    lik.check_outputs(f)

    return torch.broadcast_to(lik.sigma.detach().to(f.device), f.shape)


def diag_factors(
    lik: Likelihood,
    f: Tensor,
    *,
    fisher: Literal["exact", "mc", "empirical"],
    observed: bool,
    generator: torch.Generator | None,
    inputs: Inputs,
    targets: Targets | None,
    entries: range,
    mc_samples: int = 1,
) -> hk.OutputFactors:
    r"""Output factors for the diagonal GGN, for some entries of an example's output.

    An entry is one position and class of an example's output, in row-major order. With
    `"exact"`, entry $c$ gets the factor $A e_c$, with $A A^\top = H$ the likelihood's
    square root (`output_hessian`). With `observed`, $H$ is the observed Hessian at the
    targets, which can be indefinite, and entry $c$ gets two factors with opposite signs,

    $$v_\pm = \tfrac{1}{2} (a e_c \pm H e_c / a), \qquad
    (J^\top v_+)^2 - (J^\top v_-)^2 = (J^\top e_c) (J^\top H e_c),$$

    with $a = \lVert H e_c \rVert_\infty^{1/2}$ per example, which keeps both halves of the same
    size. No eigendecomposition is needed, so the factors stay differentiable when $H$ has
    repeated eigenvalues. With `"empirical"` there is one factor, the score
    $\nabla_f \log p(y \mid f)$, and `entries` is not read. With `"mc"`, `entries` are
    draws: each calls `sample` once with `generator`, in order, and its factor is the score
    at the drawn targets over $\sqrt{S}$, so the squares average over the $S$ draws. Each
    applies the likelihood's masks, as `output_hessian` and `log_prob` do, so masked
    positions get zero factors.

    Args:
        lik: The likelihood.
        f: The outputs.
        fisher: The closed-form Fisher, MC draws, or the score at the targets.
        observed: Use the observed Hessian at the targets. Needs `fisher="exact"`.
        generator: The draws' generator for `"mc"`; passed to `output_hessian` otherwise,
            where the closed form draws nothing.
        inputs: The batch's inputs, for the likelihood's mask.
        targets: The batch's targets. Needed by `observed` and `"empirical"`; with
            `"mc"`, only for the likelihood's target mask.
        entries: The entries to give factors for, within `range(f[0].numel())`, or the
            draws, within `range(mc_samples)`.
        mc_samples: The draws $S$ in all, for `"mc"`.

    Returns:
        The factors, `[K, *f.shape]`: one per entry with `"exact"`, two with `observed`,
        one per draw with `"mc"`, and one in all with `"empirical"`.

    Raises:
        CapabilityError: `observed` or `"empirical"` without targets.
    """

    if fisher == "empirical" or observed:
        if targets is None:
            what = 'DiagGGN(fisher="empirical")' if fisher == "empirical" else "observed=True"
            raise CapabilityError(f"{what} needs targets, but the batch has none")

    if fisher == "empirical":
        score = _score(lik, f, cast(Targets, targets), inputs)

        return hk.OutputFactors(score.unsqueeze(0))

    if fisher == "mc":
        scores = []

        for _ in entries:
            drawn = sample(lik, f.detach(), generator=generator)
            scores.append(_score(lik, f, drawn, inputs, targets=targets))

        return hk.OutputFactors(torch.stack(scores) / mc_samples**0.5)

    if observed:
        hess = observed_output_hessian(lik, f, cast(Targets, targets), inputs=inputs)
    else:
        hess = output_hessian(
            lik, f, generator=generator, inputs=inputs, targets=targets, fisher="exact"
        )

    event = f[0].numel()
    vectors: list[Tensor] = []

    for c in entries:
        e = torch.zeros(f.shape[0], event, dtype=f.dtype, device=f.device)
        e[:, c] = 1
        e = e.reshape(f.shape)

        if not observed:
            vectors.append(hess.sqrt_mv(e))
            continue

        h = hess.mv(e)
        # Any a > 0 gives the same product; this one balances the two halves. The largest
        # entry, unlike a norm, can't overflow or underflow when squared.
        size = h.detach().abs().reshape(f.shape[0], -1).amax(1)
        size = size.clamp_min(torch.finfo(f.dtype).tiny)
        a = size.sqrt().reshape(-1, *[1] * (f.ndim - 1))
        vectors += [(a * e + h / a) / 2, (a * e - h / a) / 2]

    v = torch.stack(vectors)

    if not observed:
        return hk.OutputFactors(v)

    signs = torch.ones(v.shape[:2], dtype=f.dtype, device=f.device)
    signs[1::2] = -1

    return hk.OutputFactors(v, signs)


def _score(
    lik: Likelihood,
    f: Tensor,
    y: Targets,
    inputs: Inputs,
    targets: Targets | None | EllipsisType = ...,
) -> Tensor:
    r"""$\nabla_f \log p(y \mid f)$ by autograd, with a graph when f has one.

    `targets` is `log_prob`'s: the batch's targets when `y` was drawn.
    """

    with torch.enable_grad():
        x = f if f.requires_grad else f.detach().requires_grad_()
        per = log_prob(lik, x, y, inputs, targets=targets)

        # A log-probability that doesn't read the outputs has a zero score.
        if not per.requires_grad:
            return torch.zeros_like(x)

        (score,) = torch.autograd.grad(
            per.sum(), x, create_graph=f.requires_grad, materialize_grads=True
        )

    return score
