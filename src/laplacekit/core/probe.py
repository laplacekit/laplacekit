"""Capability probe: run the model once and record what works."""

import dataclasses
import math
import warnings
from collections.abc import Callable, Mapping
from functools import partial
from typing import Final, Literal, cast

import torch
from torch import Tensor, nn
from torch.autograd.function import BackwardCFunction
from torch.autograd.graph import Node, get_gradient_edge
from torch.func import grad, jvp, vjp, vmap
from torch.utils.hooks import RemovableHandle

from laplacekit.core._pytree import tree_leaves, tree_map
from laplacekit.core.curvature import wide_dtype
from laplacekit.core.layout import ROOT_BLOCK
from laplacekit.core.likelihoods import (
    HasEventAxes,
    HasOutputCheck,
    LikelihoodTree,
    _leaf_likelihoods,
    can_sample,
    log_prob,
    sample,
)
from laplacekit.core.model import ModelFn, tied_names
from laplacekit.core.random import spawn_generator
from laplacekit.core.subsets import _SELECTED_SUFFIX
from laplacekit.core.types import (
    NOT_PROBED,
    TRANSFORMS,
    Batch,
    Capabilities,
    Params,
    PyTree,
    StructureError,
)

_N_EXAMPLES = 2


def _total_log_prob(
    lik: LikelihoodTree, f: PyTree, y: PyTree, inputs: PyTree | None = None
) -> Tensor:
    """The summed `log_prob` of every leaf; with `inputs`, `HasMask` masks apply too."""

    if isinstance(lik, Mapping):
        fm, ym = cast(Mapping[str, PyTree], f), cast(Mapping[str, PyTree], y)
        terms = (_total_log_prob(lik[k], fm[k], ym[k], inputs) for k in lik)

        return sum(terms, torch.zeros(()))

    return log_prob(lik, f, y, inputs).sum()


def _check_outputs(lik: LikelihoodTree, f: PyTree) -> None:
    """Run each `HasOutputCheck` leaf of `lik` on its outputs.

    A likelihood mapping needs a mapping of outputs holding each of its keys, or
    `StructureError`.
    """

    if isinstance(lik, Mapping):
        fm = _keyed_like(
            lik,
            f,
            "the model must return a mapping of outputs with those keys",
            "the model's outputs",
            "the outputs",
        )

        for k, sub in lik.items():
            _check_outputs(sub, fm[k])

        return

    if isinstance(lik, HasOutputCheck):
        try:
            lik.check_outputs(f)
        except (AttributeError, TypeError) as e:
            if isinstance(f, Tensor):
                raise

            raise _wrong_outputs(lik, f, "check_outputs", e) from e


def _keyed_like(
    lik: Mapping[str, LikelihoodTree], tree: PyTree, must: str, owner: str, short: str
) -> Mapping[str, PyTree]:
    """`tree` as a mapping holding each key of the likelihood mapping `lik`.

    Else `StructureError`: `must` says what `tree` must be, `owner` lacks the keys and
    `short` names it again.
    """

    keys = sorted(lik)

    if not isinstance(tree, Mapping):
        raise StructureError(
            f"the likelihood is a mapping with keys {keys}, so {must}; got {type(tree).__name__}"
        )

    tm = cast(Mapping[str, PyTree], tree)
    missing = [k for k in keys if k not in tm]

    if missing:
        raise StructureError(
            f"the likelihood has keys {missing} that {owner} lack; {short} have keys {sorted(tm)}"
        )

    return tm


def _check_log_prob(lik: LikelihoodTree, f: PyTree, y: PyTree) -> None:
    """Run each leaf's `log_prob` on its outputs and targets.

    A likelihood mapping needs a mapping of targets holding each of its keys. A leaf's
    failure on outputs that are not a tensor (a dict reaching a tensor likelihood) with an
    `AttributeError` or `TypeError` raises `StructureError` naming both. A `StructureError`
    or `ValueError` propagates, the latter with a note naming the likelihood and the output
    type; any other failure is left to the transforms, which record it.
    """

    if isinstance(lik, Mapping):
        ym = _keyed_like(
            lik, y, "the targets must be a mapping with those keys", "the targets", "the targets"
        )
        fm = cast(Mapping[str, PyTree], f)

        for k, sub in lik.items():
            _check_log_prob(sub, fm[k], ym[k])

        return

    try:
        log_prob(lik, f, y)
    except StructureError:
        raise
    except ValueError as e:
        # A value mistake of the caller (targets out of the support), or a torch
        # distribution refusing a non-tensor argument: kept as is, with what was probed.
        e.add_note(
            f"raised by {type(lik).__name__}.log_prob in the probe, on the model's outputs "
            f"of type {type(f).__name__}"
        )
        raise
    except (AttributeError, TypeError) as e:
        if not isinstance(f, Tensor):
            raise _wrong_outputs(lik, f, "log_prob", e) from e
    except Exception:  # noqa: BLE001
        pass  # not about the outputs' type: the transforms record it


def _wrong_outputs(lik: object, f: PyTree, where: str, e: Exception) -> StructureError:
    name = type(lik).__name__
    hint = (
        " A model returning a mapping needs a likelihood mapping with the same keys."
        if isinstance(f, Mapping)
        else ""
    )

    return StructureError(
        f"{name}.{where} failed on the model's outputs of type {type(f).__name__} "
        f"({_failure(e)}); does {name} take this output type?{hint}"
    )


def _total_output(f: PyTree) -> Tensor:
    """Sum of every output entry: a scalar to differentiate when there are no targets."""

    return sum((t.sum() for t in tree_leaves(f)), torch.zeros(()))


def _dot(a: PyTree, b: PyTree) -> Tensor:
    """Sum of the elementwise products of two matching trees, in float64 (float32 on MPS)."""

    pairs = list(zip(tree_leaves(a), tree_leaves(b), strict=True))
    wide = wide_dtype(pairs[0][0].device) if pairs else torch.float64

    return sum(
        ((x.to(wide) * y.to(wide)).sum() for x, y in pairs),
        torch.zeros((), dtype=wide),
    )


def _first(t: Tensor, n: int) -> Tensor:
    return t[:n].detach()


def _unsqueeze(t: Tensor) -> Tensor:
    return t.unsqueeze(0)


def _failure(e: Exception) -> str:
    return f"{type(e).__name__}: {e}".splitlines()[0]


def _event_size(out: PyTree, n: int) -> int:
    """Output entries per example, over all leaves."""

    return sum(t.numel() // n for t in tree_leaves(out))


@dataclasses.dataclass
class _Forward:
    """What the order pass records: see the fields of the same names on `Capabilities`."""

    order: tuple[str, ...] = ()
    fired: dict[str, type[nn.Module]] = dataclasses.field(default_factory=dict)
    calls: dict[str, int] = dataclasses.field(default_factory=dict)
    ndim: dict[str, int] = dataclasses.field(default_factory=dict)
    positions: dict[str, int] = dataclasses.field(default_factory=dict)
    inputs: dict[str, int] = dataclasses.field(default_factory=dict)  # first dim of the input
    rows: dict[str, int] = dataclasses.field(default_factory=dict)
    event_size: int | None = None
    output_positions: int | None = None


def _first_input(args: tuple[object, ...], kwargs: Mapping[str, object]) -> Tensor | None:
    """The first tensor a module was called with, positional or by keyword."""

    for x in (*args, *kwargs.values()):
        if isinstance(x, Tensor):
            return x

    return None


_BATCH_NORMS: Final = nn.BatchNorm1d | nn.BatchNorm2d | nn.BatchNorm3d

# The layer types the probe hooks: those hessiankit has a rule for (a test checks).
_HOOKED: Final = (
    nn.Linear,
    nn.Conv1d,
    nn.Conv2d,
    nn.LayerNorm,
    nn.RMSNorm,
    nn.GroupNorm,
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
)


def _hookable(m: nn.Module) -> bool:
    """Whether the probe hooks `m`.

    A Linear or Conv2d, subclasses included. Of the other `_HOOKED` types, only the exact
    type: a subclass may reshape its input before the layer's own forward (a LayerNorm
    over the channels of `[N, C, H, W]`), and outside `torch.nn` it couldn't be saved. A
    BatchNorm only in eval mode with running statistics: otherwise it normalizes with the
    batch's statistics, which couple the examples.
    """

    if isinstance(m, nn.Linear | nn.Conv2d):
        return True

    if type(m) not in _HOOKED:
        return False

    if isinstance(m, _BATCH_NORMS):
        return not m.training and m.running_mean is not None

    return True


def _layer_positions(m: nn.Module, x: Tensor, out: object) -> int | None:
    """Positions per example, as the hook backend counts them; None for an input it can't take.

    A Linear on `[N, ..., D]`, a LayerNorm or RMSNorm on `[N, ..., *normalized_shape]`:
    the middle dims. A Conv1d on `[N, C, L]` and a Conv2d on `[N, C, H, W]`: the output's
    length, or height times width. A GroupNorm or BatchNorm on `[N, C, ...]`: the dims
    after the channels.
    """

    if isinstance(m, nn.Linear):
        return math.prod(x.shape[1:-1]) if x.ndim >= 2 else None

    if isinstance(m, nn.LayerNorm | nn.RMSNorm):
        k = len(m.normalized_shape)

        return math.prod(x.shape[1:-k]) if x.ndim > k else None

    if isinstance(m, nn.GroupNorm | _BATCH_NORMS):
        return math.prod(x.shape[2:]) if x.ndim >= 2 else None

    if not isinstance(out, Tensor):
        return None

    if isinstance(m, nn.Conv1d) and x.ndim == 3:
        return out.shape[-1]

    if isinstance(m, nn.Conv2d) and x.ndim == 4:
        return out.shape[-2] * out.shape[-1]

    return None


def _module_order(module: nn.Module, run: Callable[[], object], found: _Forward) -> None:
    """Forward order of parameterized modules, and what each hooked layer's call saw.

    The root module, when it owns parameters, comes first as `ROOT_BLOCK`: its own
    parameters may be used anywhere in its forward, so it is the last layer only when no
    other module has parameters. It is never in the fired types, since hook backends need a
    module path. Each call of a hooked layer (`_hookable`) counts; its input dims and
    positions are those of its first call.
    """

    order: list[str] = []
    handles: list[RemovableHandle] = []
    named = cast(list[tuple[str, nn.Module]], list(module.named_modules()))

    if len(module._parameters) > 0:
        order.append(ROOT_BLOCK)

    for name, mod in named:
        if name and len(mod._parameters) > 0:

            def hook(
                m: nn.Module,
                args: tuple[object, ...],
                kwargs: dict[str, object],
                out: object,
                name: str = name,
            ) -> None:
                if name not in order:
                    order.append(name)

                if not _hookable(m):
                    return

                found.fired[name] = type(m)
                found.calls[name] = found.calls.get(name, 0) + 1
                x = _first_input(args, kwargs)

                if found.calls[name] > 1 or x is None:
                    return

                found.ndim[name] = x.ndim
                found.inputs[name] = x.shape[0] if x.ndim > 0 else 0
                positions = _layer_positions(m, x, out)

                if positions is not None:
                    found.positions[name] = positions

            handles.append(mod.register_forward_hook(hook, with_kwargs=True))

    try:
        run()
    finally:
        for h in handles:
            h.remove()

    found.order = tuple(order)


def probe(
    model: ModelFn,
    lik: LikelihoodTree,
    batch: Batch,
    /,
    params: Params | None = None,
    *,
    connectivity: Capabilities | Literal["params"] | None = None,
) -> Capabilities:
    """Run the model on the first two examples and record what works.

    The probe records the forward order and the output size per example, then tries vjp,
    the VJP of a VJP, jvp and vmap(grad) on the first two examples. vmap(grad) goes
    through the likelihood's `log_prob` when the batch has targets, else through the sum
    of the outputs. The double VJP must also agree with the plain one, which catches a
    backward that silently returns zeros when differentiated. The order pass runs once
    under `no_grad`. When a layer sees several rows per example there, or a Linear,
    LayerNorm or RMSNorm sees 3 or more dims, one more forward under `no_grad` on the first
    example checks that its rows scale with the examples. A plain MLP or CNN skips it.

    With a module, a connectivity pass records which parameters the outputs depend on
    (`connected`). It runs one forward with gradients on detached views of every module
    parameter, frozen ones included; the views share the parameters' storage. It follows
    the likelihood's `log_prob` at the targets, masked as in the fit, or at targets drawn
    with a fixed generator when the batch has none and the likelihood can sample, else the
    sum of the floating outputs. A walk of the autograd graph gives `connected`, and one
    backward from the same scalar gives `informed`, the parameters whose gradient is not
    all zero. That backward runs through every parameter, so on a large frozen base it
    costs about one training step on two examples; each gradient exists only until it is
    checked. No `.grad` is left changed. The pass is not safe to run while the same module
    trains in another thread: it clears and restores `.grad`, and sets `requires_grad` on
    frozen parameters. Probes of one module must not overlap either. A custom autograd
    `Function` in the graph (a reentrant checkpoint, say) hides which parameters its
    backward reaches, so both are then unknown (`None`). Failures are recorded under
    `"connected"` and `"informed"`. Passing `connectivity=lk.core.Capabilities()`, which
    records nothing, skips the pass, and `connectivity="params"` bounds it by `params`.

    A `HasOutputCheck` likelihood (each such leaf of a tree) checks the order pass's
    outputs, with or without targets, before any transform is tried; what it raises
    propagates, except an `AttributeError` or `TypeError` on outputs that are not a
    tensor, which becomes a `StructureError` (see Raises). With targets, the likelihood's
    `log_prob` runs on those outputs too. Any other failure is recorded as a missing
    capability, except the errors under Raises, which propagate.

    Args:
        model: The model as a function of the params.
        lik: The likelihood, or a mapping of them. A likelihood mapping needs outputs and
            targets that are mappings with its keys.
        batch: The batch whose first two examples are probed.
        params: The params the transforms are taken with respect to. The transforms
            never clone or differentiate any other parameter; the connectivity pass
            differentiates every one, once, unless `connectivity="params"`. `None` means
            every module parameter. An empty
            mapping skips the transforms (all False, "not probed"). The probed names are
            literal: a tied tensor probed under one name and fitted under another is
            refused. Names that are not the module's own parameters (a `Selection`'s
            `"fc.weight[idx]"`) are recorded as `selected`.
        connectivity: An earlier probe of the same model, likelihood and batch. Its
            `connected` and `informed`, with their failures, are copied, and the
            connectivity pass is skipped. `params` doesn't change that pass, so a probe
            with `params={}` can give them to a later probe of the fitted parameters.
            `"params"` runs the pass on the module parameters in `params` alone (a
            `Selection`'s entries by their source tensor): the backward goes into those
            only, and `connected` and `informed` name only those.

    Returns:
        The `Capabilities`: which transforms work, with the failure messages of those that
        don't, the module order, the hooked layer types with their call counts, input
        dims, positions and rows per example, the event size, the output positions, the
        tied names, the probed and selected names, and the connected and informed names.

    Raises:
        StructureError: The likelihood is a mapping and the outputs or targets are not
            mappings with its keys; a leaf's check or `log_prob` fails with an
            `AttributeError` or `TypeError` on outputs that are not a tensor (a dict
            reaching a tensor likelihood), and the error names the likelihood and the
            output type; or the model, the likelihood or a transform raises a
            `StructureError` (a likelihood whose shapes don't fit the outputs, say).
        ValueError: The likelihood's `log_prob` raises it on the order pass's outputs
            (targets outside the support, say). It propagates with a note naming the
            likelihood and the output type.
    """

    n = min(_N_EXAMPLES, batch.size)
    inputs = tree_map(partial(_first, n=n), batch.inputs)
    targets = None if batch.targets is None else tree_map(partial(_first, n=n), batch.targets)
    module = model.module
    failures: dict[str, str] = {}
    caps: dict[str, bool] = {}

    if params is None:
        chosen: Params = dict(module.named_parameters()) if module is not None else {}
    else:
        chosen = params

    found = _order_pass(model, lik, chosen, inputs, targets, n, failures, batch)

    if connectivity is None or connectivity == "params":
        scope = None if connectivity is None or params is None else _sources(params)
        connected, informed = _connected(model, lik, inputs, targets, failures, scope)
    else:
        connected, informed = connectivity.connected, connectivity.informed
        failures.update(
            {k: v for k, v in connectivity.failures.items() if k in ("connected", "informed")}
        )

    if params is not None and not params:
        for name in TRANSFORMS:
            caps[name] = False
            failures[name] = NOT_PROBED
    else:
        _try_transforms(model, lik, chosen, inputs, targets, caps, failures)

    return Capabilities(
        vjp=caps["vjp"],
        vjp_twice=caps["vjp_twice"],
        jvp=caps["jvp"],
        vmap=caps["vmap"],
        hooked_types=found.fired,
        hooked_calls=found.calls,
        hooked_ndim=found.ndim,
        hooked_positions=found.positions,
        hooked_rows=found.rows,
        output_positions=found.output_positions,
        module_order=found.order,
        event_size=found.event_size,
        tied=tied_names(module) if module is not None else {},
        failures=failures,
        probed=frozenset(params) if params is not None else None,
        selected=_selected(params),
        connected=connected,
        informed=informed,
    )


def _selected(params: Params | None) -> frozenset[str]:
    """Probed names of a `Selection`'s parameters, those ending in `_SELECTED_SUFFIX`."""

    if params is None:
        return frozenset()

    return frozenset(n for n in params if n.endswith(_SELECTED_SUFFIX))


def _sources(params: Params) -> frozenset[str]:
    """The probed names, a `Selection`'s by the name of their source tensor."""

    return frozenset(n.removesuffix(_SELECTED_SUFFIX) for n in params)


def _order_pass(
    model: ModelFn,
    lik: LikelihoodTree,
    params: Params,
    inputs: PyTree,
    targets: PyTree | None,
    n: int,
    failures: dict[str, str],
    batch: Batch,
) -> _Forward:
    """One forward under `no_grad`: module order, hooked layers, event size and positions.

    The likelihood's output check runs on that forward's output, and with targets its
    `log_prob` too (`_check_log_prob`); a `StructureError` from either propagates. The
    probe sees the first `n` examples only, so when the targets don't fit, their check runs
    again on the whole `batch`, and its error, with the batch's own shapes, replaces it.
    """

    module = model.module
    found = _Forward()
    out: list[PyTree] = []

    def run() -> None:
        out.append(model(params, inputs))

    try:
        with torch.no_grad():
            if module is not None:
                _module_order(module, run, found)
            else:
                run()
    except StructureError:
        raise
    except Exception as e:  # noqa: BLE001
        failures["event_size"] = _failure(e)

        if module is not None:
            failures["module_order"] = _failure(e)

        return _Forward()

    with torch.no_grad():
        _check_outputs(lik, out[0])

        if targets is not None:
            try:
                _check_log_prob(lik, out[0], targets)
            except StructureError:
                if batch.size > n:
                    _check_targets_on(model, lik, params, batch)

                raise

    try:
        found.event_size = _event_size(out[0], n)
        found.output_positions = _output_positions(lik, out[0])
        found.rows = _rows(found.inputs, out[0])
    except StructureError:
        raise
    except Exception as e:  # noqa: BLE001
        failures["event_size"] = _failure(e)
        found.event_size = found.output_positions = None

    if n == 1:
        found.rows = {name: k for name, k in found.rows.items() if k == 1}

    unsure = _unsure_rows(found)

    if module is not None and n > 1 and unsure:
        found.rows = _rows_on_one(model, module, params, inputs, found.rows, unsure, failures)

    return found


def _rows(inputs: Mapping[str, int], f: PyTree) -> dict[str, int]:
    """Rows per example of each layer: its input's first dim over the outputs' batch size.

    Empty unless the outputs are one tensor. A layer whose rows are not a multiple of the
    examples is left out.
    """

    if not isinstance(f, Tensor) or f.ndim == 0 or f.shape[0] == 0:
        return {}

    n = f.shape[0]

    return {name: r // n for name, r in inputs.items() if r > 0 and r % n == 0}


def _unsure_rows(found: _Forward) -> set[str]:
    """Layers whose rows per example may not scale with the examples.

    A layer with several rows per example, and a Linear, LayerNorm or RMSNorm on 3 or more
    dims: on the probe's two examples, a dim 0 fixed at 2 (`[2, N, D]`, both sides of a pair
    stacked on a new dim) looks like one row per example. The same layers on `[N, D]`, and
    the layers that take channels on dim 1 (convolutions, GroupNorm, BatchNorm), are taken
    as they are.
    """

    trailing = nn.Linear | nn.LayerNorm | nn.RMSNorm

    return {
        name
        for name, k in found.rows.items()
        if k > 1 or (issubclass(found.fired[name], trailing) and found.ndim.get(name, 0) >= 3)
    }


def _rows_on_one(
    model: ModelFn,
    module: nn.Module,
    params: Params,
    inputs: PyTree,
    rows: Mapping[str, int],
    unsure: set[str],
    failures: dict[str, str],
) -> dict[str, int]:
    """`rows` without the `unsure` layers that see another number of rows for one example.

    A layer on `[T, N, D]` (sequence first) sees `T / N` rows per example when `N`
    divides `T`, and a layer on `[2, N, D]` sees one; both change with `N`. One forward
    under `no_grad` on the first example keeps only the layers whose rows don't. When
    that forward fails, the layers it reached before the failure are still checked, the
    others are dropped, and the failure goes into `failures["hooked_rows"]`.
    """

    seen: dict[str, int] = {}
    handles: list[RemovableHandle] = []

    for name, mod in module.named_modules():
        if name not in unsure:
            continue

        def hook(
            m: nn.Module,
            args: tuple[object, ...],
            kwargs: dict[str, object],
            name: str = name,
        ) -> None:
            x = _first_input(args, kwargs)

            if name not in seen and x is not None and x.ndim > 0:
                seen[name] = x.shape[0]

        handles.append(mod.register_forward_pre_hook(hook, with_kwargs=True))

    try:
        with torch.no_grad():
            model(params, tree_map(partial(_first, n=1), inputs))
    except Exception as e:  # noqa: BLE001
        failures["hooked_rows"] = _failure(e)
    finally:
        for h in handles:
            h.remove()

    return {name: k for name, k in rows.items() if name not in unsure or seen.get(name) == k}


def _output_positions(lik: LikelihoodTree, f: PyTree) -> int | None:
    """Positions per example of `f` without its event axes; `None` when not known.

    Known for one tensor and a likelihood with `event_axes`. Axis 0 is the batch.
    """

    if not isinstance(f, Tensor) or not isinstance(lik, HasEventAxes):
        return None

    axes = {a % f.ndim for a in lik.event_axes(f)}

    return math.prod(s for i, s in enumerate(f.shape) if i > 0 and i not in axes)


def _connected(
    model: ModelFn,
    lik: LikelihoodTree,
    inputs: PyTree,
    targets: PyTree | None,
    failures: dict[str, str],
    scope: frozenset[str] | None,
) -> tuple[frozenset[str] | None, frozenset[str] | None]:
    """Names of the module parameters the outputs depend on, and those with a gradient.

    With a `scope`, only the parameters with a name in it are checked. Each is `None`
    without a module, or when its part of the pass fails; the failure goes to
    `failures["connected"]` or `failures["informed"]` (both when the forward fails). A
    `StructureError` propagates.
    """

    module = model.module

    if module is None:
        return None, None

    try:
        return _reachable_names(model, module, lik, inputs, targets, failures, scope)
    except StructureError:
        raise
    except Exception as e:  # noqa: BLE001
        failures["connected"] = failures["informed"] = _failure(e)

        return None, None


def _reachable_names(
    model: ModelFn,
    module: nn.Module,
    lik: LikelihoodTree,
    inputs: PyTree,
    targets: PyTree | None,
    failures: dict[str, str],
    scope: frozenset[str] | None,
) -> tuple[frozenset[str], frozenset[str] | None]:
    """One forward with gradients on leaf copies of the parameters, a graph walk, a backward.

    The copies share storage with the parameters, so nothing is cloned or changed. A
    forward that reads the module's own parameters instead is seen too: frozen ones
    require gradients during the pass, and every flag and `.grad` is restored after. With
    a `scope`, only the parameters with a name in it get copies and the backward; frozen
    ones outside it still require gradients, so the graph shows what it would without a
    scope.

    A custom autograd `Function` in the graph (a reentrant checkpoint, say) hides which
    parameters its backward reaches, so the pass fails rather than guess.
    """

    names: dict[int, list[str]] = {}

    for name, p in module.named_parameters(remove_duplicate=False):
        names.setdefault(id(p), []).append(name)

    if torch.is_inference_mode_enabled():
        raise RuntimeError("torch.inference_mode is on, so the forward records no graph")

    # Integer parameters can't require gradients: passed as they are, never connected.
    params = dict(module.named_parameters())
    floating = {k: p for k, p in params.items() if p.is_floating_point() or p.is_complex()}
    originals = {
        k: p for k, p in floating.items() if scope is None or any(n in scope for n in names[id(p)])
    }
    frozen = [p for p in floating.values() if not p.requires_grad]
    saved = [(p, p.grad) for p in originals.values()]

    try:
        for p in frozen:
            p.requires_grad_(True)

        for p in originals.values():
            p.grad = None

        leaves = {k: v.detach().requires_grad_() for k, v in originals.items()}
        passed = {**params, **leaves}
        tensors = [(leaf, names[id(originals[k])]) for k, leaf in leaves.items()]
        tensors += [(p, names[id(p)]) for p in originals.values()]
        nodes = {get_gradient_edge(t).node: found for t, found in tensors}

        with torch.enable_grad():
            f = model(passed, inputs)

        # Judged on the outputs: a likelihood's own learnable tensor (a sigma) can give
        # the log-likelihood a graph that no parameter is in.
        outs = [t for t in tree_leaves(f) if isinstance(t, Tensor) and t.is_floating_point()]

        if originals and not any(t.requires_grad for t in outs):
            raise RuntimeError(
                "the outputs don't require gradients with respect to any parameter (a "
                "forward under no_grad, or detached outputs)"
            )

        with torch.enable_grad():
            root = _connectivity_root(lik, f, inputs, targets)

        reached = _graph_nodes(root)

        if any(isinstance(node, BackwardCFunction) for node in reached):
            raise RuntimeError(_HIDDEN)

        connected = frozenset(n for node, found in nodes.items() if node in reached for n in found)

        try:
            informed: frozenset[str] | None = _informed(root, tensors)
        except Exception as e:  # noqa: BLE001
            if _REENTRANT_REFUSAL in str(e):
                raise RuntimeError(_HIDDEN) from e

            failures["informed"] = _failure(e)
            informed = None

        return connected, informed
    finally:
        for p in frozen:
            p.requires_grad_(False)

        for p, g in saved:
            p.grad = g


def _informed(root: Tensor, tensors: list[tuple[Tensor, list[str]]]) -> frozenset[str]:
    """Names of the `tensors` whose gradient of `root` is not all zero.

    One backward, into the `tensors` only: no other leaf (a likelihood's learnable scale, a
    parameter outside the scope) gets a `.grad`. Each leaf's hook records whether its
    gradient has a nonzero entry and then drops the gradient, so at most about one
    parameter's gradient is held at a time, never the full set. A sparse gradient
    (`nn.Embedding(sparse=True)`) is read through its coalesced values.
    """

    found: set[str] = set()
    handles: list[RemovableHandle] = []

    def hook(t: Tensor, names: list[str]) -> None:
        g = t.grad

        if g is not None and g.is_sparse:
            g = g.coalesce().values()

        if g is not None and bool(g.ne(0).any()):
            found.update(names)

        t.grad = None

    try:
        for t, names in tensors:
            handles.append(t.register_post_accumulate_grad_hook(partial(hook, names=names)))

        if root.requires_grad:
            _backward_into(root, [t for t, _ in tensors])
    finally:
        for h in handles:
            h.remove()

    return frozenset(found)


_HIDDEN = (
    "a custom autograd Function (e.g. a reentrant checkpoint) hides which parameters the "
    "log-likelihood reaches"
)

_REENTRANT_REFUSAL = "torch.utils.checkpoint is incompatible"
"""Part of the error a reentrant checkpoint raises on `backward(inputs=...)`."""


def _backward_into(root: Tensor, inputs: list[Tensor]) -> None:
    """`root.backward(inputs=inputs)`: the gradients reach those tensors only."""

    root.backward(inputs=inputs)


def _connectivity_root(
    lik: LikelihoodTree, f: PyTree, inputs: PyTree, targets: PyTree | None
) -> Tensor:
    """The scalar whose graph shows what the outputs depend on.

    The summed `log_prob` at the targets, with the `HasMask` masks of the `inputs`; without
    targets, at targets drawn from a fixed generator when every likelihood can sample; else
    the sum of the floating outputs. A likelihood that raises `StructureError` drawing or
    scoring the drawn targets gets the sum of the outputs too: the probe succeeded on such a
    batch before this check existed.
    """

    if targets is not None:
        return _total_log_prob(lik, f, targets, inputs)

    if _can_sample_tree(lik):
        floating = [t for t in tree_leaves(f) if t.is_floating_point()]
        device = floating[0].device if floating else None
        g = spawn_generator(torch.Generator().manual_seed(0), device=device)

        try:
            with torch.no_grad():
                drawn = _sample_tree(lik, f, g)

            return _total_log_prob(lik, f, drawn, inputs)
        except StructureError:
            pass

    return sum((t.sum() for t in tree_leaves(f) if t.is_floating_point()), torch.zeros(()))


def _can_sample_tree(lik: LikelihoodTree) -> bool:
    return all(can_sample(leaf) for _, leaf in _leaf_likelihoods(lik))


def _sample_tree(lik: LikelihoodTree, f: PyTree, g: torch.Generator) -> PyTree:
    if isinstance(lik, Mapping):
        fm = cast(Mapping[str, PyTree], f)

        return {k: _sample_tree(sub, fm[k], g) for k, sub in lik.items()}

    return sample(lik, f, generator=g)


def _graph_nodes(root: Tensor) -> set[Node]:
    """Every autograd node reachable from `root`, its leaves' `AccumulateGrad` included."""

    seen: set[Node] = set()
    stack = [] if root.grad_fn is None else [root.grad_fn]

    while stack:
        node = stack.pop()

        if node in seen:
            continue

        seen.add(node)
        stack.extend(nxt for nxt, _ in node.next_functions if nxt is not None)

    return seen


def _check_targets_on(model: ModelFn, lik: LikelihoodTree, params: Params, batch: Batch) -> None:
    """`_check_log_prob` on the whole batch, whose error shows the batch's own shapes."""

    if batch.targets is None:
        return

    try:
        f = model(params, batch.inputs)
    except Exception:  # noqa: BLE001
        return  # the whole batch doesn't run: the probe's error stands

    try:
        _check_log_prob(lik, f, batch.targets)
    except StructureError as whole:
        raise whole from None


def _try_transforms(
    model: ModelFn,
    lik: LikelihoodTree,
    params: Params,
    inputs: PyTree,
    targets: PyTree | None,
    caps: dict[str, bool],
    failures: dict[str, str],
) -> None:
    """Try vjp, the double VJP, jvp and vmap(grad) with respect to copies of `params`."""

    params = {k: v.detach().clone() for k, v in params.items()}

    def fwd(p: Params) -> PyTree:
        return model(p, inputs)

    def attempt(name: str, fn: Callable[[], object]) -> None:
        try:
            # torch lazily imports a decomposition module on first use of its transforms, and
            # that module calls `torch.jit.script`, which warns on Python 3.14+. Not our code.
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", message=".*torch.jit.script. is not supported", category=FutureWarning
                )
                fn()

            caps[name] = True
        except StructureError:
            raise  # a shape or structure mistake of the caller, not a missing transform
        except Exception as e:  # noqa: BLE001
            caps[name] = False
            failures[name] = _failure(e)

    def try_vjp() -> None:
        out, pull = vjp(fwd, params)[:2]
        pull(tree_map(torch.ones_like, out))

    def try_vjp_twice() -> None:
        # J t as the VJP of u -> J^T u, as `outputs` computes it. With t = J^T 1, the dot
        # 1 . J t must equal |J^T 1|^2; a backward that is not differentiable gives 0.
        out, pull = vjp(fwd, params)[:2]
        ones = tree_map(torch.ones_like, out)
        t = pull(ones)[0]
        pull_t = vjp(lambda u: pull(u)[0], tree_map(torch.zeros_like, out))[1]
        jt = pull_t(t)[0]

        got = _dot(ones, jt)
        want = _dot(t, t)
        tol = torch.finfo(next(iter(params.values())).dtype).eps ** 0.5

        if not bool(torch.isclose(got, want, rtol=tol, atol=0.0)):
            raise ValueError(
                f"the double VJP disagrees with the VJP (1.Jt = {got.item():.4g}, "
                f"|J^T 1|^2 = {want.item():.4g}); the backward is not differentiable"
            )

    def try_jvp() -> None:
        tangent = {k: torch.ones_like(v) for k, v in params.items()}

        jvp(fwd, (params,), (tangent,))

    def try_vmap() -> None:
        # With targets, through the likelihood; without, through the outputs alone, so a
        # likelihood that can't sample still gets the model probed.
        if targets is None:

            def per_output(p: Params, x: PyTree) -> Tensor:
                return _total_output(model(p, tree_map(_unsqueeze, x)))

            vmap(grad(per_output), in_dims=(None, 0))(params, inputs)

            return

        def per_example(p: Params, x: PyTree, y: PyTree) -> Tensor:
            x1 = tree_map(_unsqueeze, x)
            y1 = tree_map(_unsqueeze, y)

            return _total_log_prob(lik, model(p, x1), y1)

        vmap(grad(per_example), in_dims=(None, 0, 0))(params, inputs, targets)

    attempt("vjp", try_vjp)
    attempt("vjp_twice", try_vjp_twice)
    attempt("jvp", try_jvp)
    attempt("vmap", try_vmap)
