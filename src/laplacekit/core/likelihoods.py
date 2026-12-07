"""Likelihood contract: one required method, `log_prob(f, y)`.

Optional hooks are separate small protocols, checked with `isinstance`:
`HasDistribution`, `HasSample`, `HasOutputHessian`, `HasMask`, `HasTargetMask` and
`HasEventAxes`. The helpers in this module call a hook when present and derive what they
can from the others.

`LateLikelihood` is the protocol of a likelihood whose hyperparameters are applied after
the fit (the Gaussian's `sigma`), so tuning them never refits.
"""

from abc import abstractmethod
from collections.abc import Iterator, Mapping
from types import EllipsisType
from typing import Literal, Protocol, cast, runtime_checkable

import torch
from torch import Tensor
from torch.distributions import Distribution
from torch.func import grad, hessian, vmap
from typing_extensions import TypeAliasType

from laplacekit.core._pytree import pytree, static, tree_leaves
from laplacekit.core._seed import _Seed
from laplacekit.core.types import (
    CapabilityError,
    Inputs,
    Outputs,
    Requirements,
    StructureError,
    Targets,
)

MAX_DENSE_EVENT = 4096


@runtime_checkable
class Likelihood(Protocol):
    r"""A likelihood $p(y \mid f)$ over targets given model outputs.

    The core sums positions and weights examples.
    """

    @abstractmethod
    def log_prob(self, f: Outputs, y: Targets, /) -> Tensor:
        r"""Log-likelihood $\log p(y \mid f)$ summed over the event.

        Args:
            f: Model outputs for a batch.
            y: Targets for the same batch.

        Returns:
            A tensor shaped `[N]`, or `[N, *positions]` (per token, say).
        """
        ...


@runtime_checkable
class HasDistribution(Protocol):
    """The distribution over targets. `default_log_prob` and `default_sample` derive from it.

    `lk.predictive.entropies` reads it too, to split the predictive entropy.
    """

    @abstractmethod
    def distribution(self, f: Outputs, /) -> Distribution:
        r"""The distribution $p(y \mid f)$.

        Args:
            f: Model outputs for a batch.

        Returns:
            A torch distribution over the batch's targets.
        """
        ...


@runtime_checkable
class HasMask(Protocol):
    """Which output positions count, e.g. non-padding tokens.

    False positions change neither the data fit nor the curvature.
    """

    @abstractmethod
    def mask(self, f: Outputs, inputs: Inputs, /) -> Tensor | None:
        """The positions that count.

        Args:
            f: Model outputs for a batch.
            inputs: The batch's inputs.

        Returns:
            A bool tensor shaped like `log_prob`'s output, `[N, *positions]`, True where a
            position counts. `None` when every position counts.
        """
        ...


@runtime_checkable
class HasTargetMask(Protocol):
    """Which positions count, read from the batch's targets, e.g. void pixels labelled 255.

    A position counts when both this mask and the `HasMask` mask say so. The mask always
    comes from the batch's targets, also where `log_prob` is evaluated at drawn targets
    (the MC Fisher). `check_targets` (`HasTargetCheck`) sees the raw targets, so it must
    accept the ignored value. `target_mask` may run under `torch.func.vmap` (the empirical
    and sampled paths), so it should avoid Python control flow that depends on the data.
    """

    @abstractmethod
    def target_mask(self, y: Targets | None, /) -> Tensor | None:
        """The positions that count.

        Args:
            y: The batch's targets, or `None` when the batch has none.

        Returns:
            A bool tensor shaped like `log_prob`'s output, `[N]` or `[N, *positions]`,
            True where a position counts. `None` when every position counts.

        Raises:
            CapabilityError: The likelihood needs targets to mask, and `y` is `None`.
        """
        ...

    @abstractmethod
    def valid_targets(self, y: Targets, /) -> Targets:
        """The targets with the ignored positions set to a value inside the support.

        The core evaluates `log_prob` at these targets and then masks, so the value put at
        an ignored position is never used.

        Args:
            y: The batch's targets.

        Returns:
            Targets shaped like `y`, equal to `y` where a position counts.
        """
        ...


@runtime_checkable
class HasEventAxes(Protocol):
    """Which axes of f make up one position's event, e.g. a class axis that is not last.

    A mask covers the other axes. Without this hook the event axes are the trailing ones.
    """

    @abstractmethod
    def event_axes(self, f: Outputs, /) -> tuple[int, ...]:
        """The axes of f that form one position's event.

        Args:
            f: Model outputs for a batch.

        Returns:
            Non-negative axes of `f`. The mask is shaped like `f` with these axes removed.
        """
        ...


@runtime_checkable
class HasTargetCheck(Protocol):
    """Checks a batch's targets before the fit uses them, e.g. values outside the support.

    The fit calls it eagerly on each batch with targets, before the curvature's `update`.
    It runs under a `torch.func` transform over the parameters (`grad`), where the targets
    are plain tensors, and is skipped when a target leaf is transformed (`vmap` over
    batches).
    """

    @abstractmethod
    def check_targets(self, y: Targets, /) -> None:
        """Check the targets of one batch.

        It reads only `y`: under a transform over the likelihood's own fields those fields
        are wrapped.

        Args:
            y: The batch's targets.

        Raises:
            ValueError: A target value is invalid, e.g. outside the support.
            StructureError: The targets are badly shaped.
        """
        ...


@runtime_checkable
class HasOutputCheck(Protocol):
    """Checks the model's outputs before any data is fitted.

    For example, a shaped parameter that must fit the event shape. The probe calls it once
    on the outputs of its plain forward (the first two examples of the first batch, under
    `no_grad`, outside any `torch.func` transform), with or without targets, before it
    tries any transform. Whatever it raises propagates from the probe, never recorded as a
    missing capability.
    """

    @abstractmethod
    def check_outputs(self, f: Outputs, /) -> None:
        """Check the model's outputs.

        Args:
            f: Outputs of the probe's plain forward.

        Raises:
            StructureError: The likelihood can't take outputs like `f`.
        """
        ...


@runtime_checkable
class HasSample(Protocol):
    """Sampling of targets, used by the sampled and MC Fishers."""

    @abstractmethod
    def sample(self, f: Outputs, /, *, generator: torch.Generator | None = None) -> Targets:
        r"""Draw targets $y \sim p(y \mid f)$.

        Args:
            f: Model outputs for a batch.
            generator: The generator to draw with, on $f$'s device. `None` means torch's
                global RNG.

        Returns:
            One draw of targets for the batch, shaped like real targets.
        """
        ...


class OutputHessian(Protocol):
    r"""Hessian $H = -\nabla_f^2 \log p(y \mid f)$ with respect to $f$, per example.

    Vectors are shaped like $f$.
    """

    @abstractmethod
    def mv(self, v: Tensor, /) -> Tensor:
        """Product $H v$, per example.

        Args:
            v: A tensor shaped like $f$.

        Returns:
            $H v$, shaped like $f$.
        """
        ...

    @abstractmethod
    def sqrt_mv(self, v: Tensor, /) -> Tensor:
        r"""Product $A v$ with a square root $A$, $A A^\top = H$, per example.

        Args:
            v: A tensor shaped like $f$.

        Returns:
            $A v$, shaped like $f$.
        """
        ...

    @abstractmethod
    def diagonal(self) -> Tensor:
        """The diagonal of $H$, per example.

        Returns:
            A tensor shaped like $f$.
        """
        ...

    @abstractmethod
    def dense(self) -> Tensor:
        """$H$ as a dense matrix per example.

        Returns:
            A tensor shaped `[N, E, E]`, for $E$ entries per example.

        Raises:
            StructureError: The event size $E$ is too large.
        """
        ...


@runtime_checkable
class HasOutputHessian(Protocol):
    """Closed-form output Hessian. Without it, `output_hessian` uses the MC Fisher."""

    @abstractmethod
    def output_hessian(self, f: Outputs, /) -> OutputHessian:
        """The output Hessian (the Fisher) at `f`, in closed form.

        Args:
            f: Model outputs for a batch.

        Returns:
            The per-example output Hessian.
        """
        ...


@runtime_checkable
class LateLikelihood(Protocol):
    """A likelihood whose hyperparameters are applied after the fit.

    The fit uses `unit()` for curvature and sampling, and keeps the additive statistic
    `fit_stat` in place of the log-likelihood. The posterior multiplies the unit curvature by
    `curvature_scale()` and turns the summed statistic into the log-likelihood with
    `log_lik`. So both read the hyperparameters at the time they are called.

    `unit()` returns the likelihood itself (`unit() is lik`) exactly when there is no late
    hyperparameter, as for a `Gaussian` with a fixed sigma. Methods that can't apply hyperparameters
    late (`Requirements.late_scale=False`) accept those and refuse the rest. A likelihood
    whose hyperparameter shapes the curvature, such as a per-output sigma, returns itself
    from `unit()`.

    A leaf that `unit()` shares (by identity) is applied at fit time; the hyper tuners
    refuse to change it. A likelihood that is not a `LateLikelihood` is its own
    `unit()`, so all its leaves are refused. A leaf left out of `unit()` is late and tunable,
    so it must be read only by `curvature_scale` and `log_lik`.

    The hyper tuners change the leaves a likelihood lists in `tunable()`
    (`TunableLikelihood`), such as the learned `sigma` of the built-in `Gaussian`.
    """

    @abstractmethod
    def unit(self) -> Likelihood:
        """The likelihood the fit uses for curvature and sampling.

        Returns:
            The likelihood without its late hyperparameters, or `self` (by identity) when
            there are none.
        """
        ...

    @abstractmethod
    def curvature_scale(self) -> Tensor:
        """The factor the posterior multiplies the unit curvature by.

        Returns:
            A tensor computed from the current hyperparameters.
        """
        ...

    @abstractmethod
    def fit_stat(self, f: Outputs, y: Targets, weights: Tensor | None, /) -> Tensor:
        """The additive statistic the fit keeps in place of the log-likelihood.

        The fit sums it over batches.

        Args:
            f: Model outputs for a batch.
            y: Targets for the same batch.
            weights: Per-example weights, or `None` for all ones.

        Returns:
            The batch's statistic.
        """
        ...

    @abstractmethod
    def log_lik(self, stat: Tensor, /) -> Tensor:
        """The log-likelihood from the summed statistic.

        Args:
            stat: `fit_stat` summed over all batches.

        Returns:
            The summed log-likelihood at the current hyperparameters.
        """
        ...


def unit(lik: Likelihood, /) -> Likelihood:
    """The likelihood the fit uses.

    Args:
        lik: Any likelihood.

    Returns:
        `lik.unit()` for a `LateLikelihood`, else `lik`.
    """

    return lik.unit() if isinstance(lik, LateLikelihood) else lik


def _has_late_hyperparameters(lik: Likelihood, /) -> bool:
    """Whether `lik` is a `LateLikelihood` whose `unit()` is a different object."""

    return isinstance(lik, LateLikelihood) and lik.unit() is not lik


def curvature_scale(lik: Likelihood, /) -> Tensor | None:
    """The factor on the unit curvature.

    Args:
        lik: Any likelihood.

    Returns:
        `lik.curvature_scale()` for a `LateLikelihood`, else `None` (no factor).
    """

    return lik.curvature_scale() if isinstance(lik, LateLikelihood) else None


def log_lik(lik: Likelihood, data_fit: Tensor, /) -> Tensor:
    """The summed log-likelihood from the fit's data-fit term.

    Args:
        lik: The likelihood of the fit (not its `unit()`).
        data_fit: `FitStat.data_fit`.

    Returns:
        `lik.log_lik(data_fit)` for a `LateLikelihood`. Otherwise `data_fit` itself, which
        already is the summed log-likelihood.
    """

    return lik.log_lik(data_fit) if isinstance(lik, LateLikelihood) else data_fit


LikelihoodTree = TypeAliasType("LikelihoodTree", Likelihood | Mapping[str, "LikelihoodTree"])
"""A model returning a dict of outputs gets a dict of likelihoods."""


def _leaf_likelihoods(
    lik: LikelihoodTree, path: tuple[str, ...] = ()
) -> Iterator[tuple[tuple[str, ...], Likelihood]]:
    """Each leaf likelihood of `lik` with its key path, in the mapping's order."""

    if isinstance(lik, Mapping):
        for k, sub in lik.items():
            yield from _leaf_likelihoods(sub, (*path, k))
    else:
        yield path, lik


@pytree
class DenseOutputHessian:
    """Per-example dense output Hessian.

    Build it with `from_dense`.

    Args:
        h: The Hessian, shaped `[N, E, E]`.
        root: The symmetric square root of `h`, computed once by `from_dense`. Negative
            eigenvalues are clamped to zero there, so `sqrt_mv` holds only for a PSD `h`.
        shape: The shape of the outputs, `[N, ...]`.
    """

    h: Tensor
    root: Tensor
    shape: torch.Size = static()

    @staticmethod
    def from_dense(h: Tensor, shape: torch.Size) -> "DenseOutputHessian":
        """Wrap a dense Hessian and compute its symmetric square root.

        Args:
            h: The Hessian, shaped `[N, E, E]`.
            shape: The shape of the outputs, `[N, ...]`, with $E$ entries per example.

        Returns:
            The output Hessian, with negative eigenvalues of `h` clamped to zero in `root`.
        """

        eigvals, eigvecs = cast(tuple[Tensor, Tensor], torch.linalg.eigh(h))
        root = eigvecs @ (eigvals.clamp_min(0).sqrt().unsqueeze(-1) * eigvecs.mT)

        return DenseOutputHessian(h, root, shape)

    def mv(self, v: Tensor, /) -> Tensor:
        """Product $H v$, per example."""

        return (self.h @ v.reshape(v.shape[0], -1, 1)).reshape(self.shape)

    def sqrt_mv(self, v: Tensor, /) -> Tensor:
        """Product of the symmetric square root `root` with `v`, per example."""

        return (self.root @ v.reshape(v.shape[0], -1, 1)).reshape(self.shape)

    def diagonal(self) -> Tensor:
        """The diagonal of $H$, per example."""

        return self.h.diagonal(dim1=-2, dim2=-1).reshape(self.shape)

    def dense(self) -> Tensor:
        """`h` itself."""

        return self.h


def _expand_mask(mask: Tensor, event_axes: tuple[int, ...] | None, like: Tensor) -> Tensor:
    """The position mask as a bool view shaped like `like` (shaped like f), without a copy.

    The mask is unsqueezed at the event axes, or at the trailing axes for None, and expanded.
    """

    if event_axes is None:
        m = mask.reshape(*mask.shape, *([1] * (like.ndim - mask.ndim)))
        return m.expand_as(like)

    m = mask

    for axis in event_axes:
        m = m.unsqueeze(axis)

    return m.expand_as(like)


@pytree
class MaskedOutputHessian:
    r"""The output Hessian $M H M$ for the 0/1 diagonal $M$ of `mask`.

    Masked entries of $f$ carry no curvature.

    Args:
        inner: The unmasked output Hessian $H$.
        mask: Bool, shaped like $f$ without its event axes (the positions). It is
            broadcast over the event axes.
        event_axes: The event axes of $f$, non-negative and sorted. `None` (the default)
            means the trailing axes after the mask's.
    """

    inner: OutputHessian
    mask: Tensor
    event_axes: tuple[int, ...] | None = static(default=None)

    def _m(self, like: Tensor) -> Tensor:
        return _expand_mask(self.mask, self.event_axes, like)

    def mv(self, v: Tensor, /) -> Tensor:
        """Product $M H M v$, per example.

        Args:
            v: A tensor shaped like $f$.

        Returns:
            $H v$, shaped like $f$.
        """

        m = self._m(v)
        return torch.where(m, self.inner.mv(torch.where(m, v, 0)), 0)

    def sqrt_mv(self, v: Tensor, /) -> Tensor:
        r"""Product $M A v$, per example, with $A A^\top = H$ from `inner.sqrt_mv`.

        Args:
            v: A tensor shaped like $f$.

        Returns:
            $A v$, shaped like $f$.
        """

        out = self.inner.sqrt_mv(v)
        return torch.where(self._m(out), out, 0)

    def diagonal(self) -> Tensor:
        """The diagonal of $H$, zero at masked entries.

        Returns:
            A tensor shaped like $f$.
        """

        d = self.inner.diagonal()
        return torch.where(self._m(d), d, 0)

    def dense(self) -> Tensor:
        """$M H M$ as a dense matrix per example, from `inner.dense()`.

        Returns:
            A tensor shaped `[N, E, E]`, for $E$ entries per example.
        """

        h = self.inner.dense()
        n, event = h.shape[0], h.shape[1]

        if self.event_axes is None:
            # f flattens position-major, so each position's flag repeats over its event.
            m = self.mask.reshape(n, -1, 1)
            m = m.expand(n, m.shape[1], event // m.shape[1]).reshape(n, event)

        else:
            # The event axes sit anywhere in f; the diagonal gives f's shape to flatten by.
            m = self._m(self.inner.diagonal()).reshape(n, event)

        keep = m.unsqueeze(2) & m.unsqueeze(1)

        return torch.where(keep, h, 0)


def _input_mask(lik: Likelihood, f: Outputs, inputs: Inputs | None) -> Tensor | None:
    """The `HasMask` mask, checked to be bool. None without `HasMask` or inputs."""

    if inputs is None or not isinstance(lik, HasMask):
        return None

    return _checked_bool(lik.mask(f, inputs), f"{type(lik).__name__}.mask", "attention_mask.bool()")


def _target_mask(lik: Likelihood, targets: Targets | None) -> Tensor | None:
    """The `HasTargetMask` mask of the batch's targets, checked to be bool."""

    if not isinstance(lik, HasTargetMask):
        return None

    name = f"{type(lik).__name__}.target_mask"

    return _checked_bool(lik.target_mask(targets), name, "y != ignore_index")


def _checked_bool(mask: Tensor | None, source: str, example: str) -> Tensor | None:
    """`mask` itself, or `StructureError` when it is not bool; `source` returned it."""

    if mask is not None and mask.dtype != torch.bool:
        raise StructureError(
            f"{source} returned a {mask.dtype} tensor; the mask must be bool (True where a "
            f"position counts), e.g. `{example}`"
        )

    return mask


def _mask(
    lik: Likelihood, f: Outputs, inputs: Inputs | None, targets: Targets | None
) -> tuple[Tensor, str] | None:
    """The `HasMask` mask AND the `HasTargetMask` mask, with the name of its source.

    `targets` are the batch's targets (None: the batch has none), never drawn ones. The
    name ("Lik.mask", "Lik.target_mask") goes into the shape errors of the callers.
    """

    name = type(lik).__name__
    mask = _input_mask(lik, f, inputs)
    tmask = _target_mask(lik, targets)

    if tmask is None:
        return None if mask is None else (mask, f"{name}.mask")

    if mask is None:
        return tmask, f"{name}.target_mask"

    if mask.shape != tmask.shape:
        raise StructureError(
            f"{name}.mask is shaped {tuple(mask.shape)}, but {name}.target_mask is shaped "
            f"{tuple(tmask.shape)}; they must match (log_prob's output)"
        )

    return mask & tmask, f"{name}.mask and target_mask"


def _position_mask(
    lik: Likelihood, f: Outputs, inputs: Inputs | None, targets: Targets | None
) -> tuple[Tensor, tuple[int, ...] | None] | None:
    """The checked position mask and the event axes (None: trailing). None without a mask."""

    found = _mask(lik, f, inputs, targets)

    if found is None:
        return None

    mask, source = found
    shape = cast(Tensor, f).shape

    if not isinstance(lik, HasEventAxes):
        if mask.ndim > len(shape) or mask.shape != shape[: mask.ndim]:
            raise StructureError(
                f"{source} is shaped {tuple(mask.shape)}, but it must be the leading axes "
                f"of f, shaped {tuple(shape)}: without `event_axes` the event axes are "
                "trailing"
            )

        return mask, None

    axes = tuple(sorted({a % len(shape) for a in lik.event_axes(f)}))
    want = tuple(s for i, s in enumerate(shape) if i not in axes)

    if tuple(mask.shape) != want:
        raise StructureError(
            f"{source} is shaped {tuple(mask.shape)}, but it must be shaped {want}: f, "
            f"shaped {tuple(shape)}, without its event axes {axes}"
        )

    return mask, axes


def _masked(
    hess: OutputHessian,
    lik: Likelihood,
    f: Outputs,
    inputs: Inputs | None,
    targets: Targets | None,
) -> OutputHessian:
    found = _position_mask(lik, f, inputs, targets)

    if found is None:
        return hess

    mask, axes = found

    return MaskedOutputHessian(hess, mask, event_axes=axes)


def position_mask(
    lik: Likelihood,
    f: Outputs,
    /,
    inputs: Inputs | None = None,
    *,
    targets: Targets | None = None,
) -> Tensor | None:
    """The likelihood's mask over positions, shaped like the output of `lik.log_prob`.

    The mask is the `HasMask` mask AND the `HasTargetMask` mask, checked as in
    `output_mask`. Use it where log-probabilities are per position, such as a predictive
    distribution's; `output_mask` spreads it over the entries of f.

    Args:
        lik: The likelihood.
        f: Model outputs for a batch, a single tensor.
        inputs: The batch's inputs. Without `inputs` the `HasMask` mask is not applied.
        targets: The batch's targets, for `HasTargetMask`. `None` means the batch has none.

    Returns:
        A bool tensor shaped like f without its event axes, True where a position counts.
        `None` when no mask applies or every position counts.

    Raises:
        CapabilityError: The likelihood needs targets to mask, and `targets` is `None`.
        StructureError: A mask is not bool, the two masks differ in shape, or the mask is
            not shaped like `f` without its event axes.
    """

    found = _position_mask(lik, f, inputs, targets)

    return None if found is None else found[0]


def output_mask(
    lik: Likelihood,
    f: Outputs,
    /,
    inputs: Inputs | None = None,
    *,
    targets: Targets | None = None,
) -> Tensor | None:
    """The likelihood's mask over the entries of f: each position's flag on its whole event.

    The mask is the `HasMask` mask AND the `HasTargetMask` mask. The event axes come from
    `HasEventAxes`, else they are the trailing axes of f. Output Hessians mask with the same
    layout.

    Args:
        lik: The likelihood.
        f: Model outputs for a batch, a single tensor.
        inputs: The batch's inputs. Without `inputs` the `HasMask` mask is not applied.
        targets: The batch's targets, for `HasTargetMask`. `None` means the batch has none.

    Returns:
        A bool tensor shaped like `f`, a broadcast view of the mask. `None` when no mask
        applies or every position counts.

    Raises:
        CapabilityError: The likelihood needs targets to mask, and `targets` is `None`.
        StructureError: A mask is not bool, the two masks differ in shape, or the mask is
            not shaped like `f` without its event axes.
    """

    found = _position_mask(lik, f, inputs, targets)

    if found is None:
        return None

    mask, axes = found

    return _expand_mask(mask, axes, cast(Tensor, f))


def _positions(lik: Likelihood, f: Outputs, y: Targets) -> Tensor:
    """`lik.log_prob(f, y)` with no mask, checked not to be a scalar."""

    lp = lik.log_prob(f, y)

    if lp.ndim == 0:
        raise StructureError(
            f"{type(lik).__name__}.log_prob returned a scalar; it must be shaped [N] or "
            "[N, *positions], one value per example"
        )

    return lp


def _sum_positions(lp: Tensor) -> Tensor:
    return lp.reshape(lp.shape[0], -1).sum(1)


def _valid(lik: Likelihood, y: Targets) -> Targets:
    """The batch's targets to evaluate at: `valid_targets(y)` with `HasTargetMask`."""

    return lik.valid_targets(y) if isinstance(lik, HasTargetMask) else y


def log_prob(
    lik: Likelihood,
    f: Outputs,
    y: Targets,
    /,
    inputs: Inputs | None = None,
    *,
    targets: Targets | None | EllipsisType = ...,
) -> Tensor:
    r"""Log-likelihood $\log p(y \mid f)$ per example: `lik.log_prob` summed over positions.

    Masked positions are zeroed before the sum. The mask is the `HasMask` mask AND the
    `HasTargetMask` mask, and the target mask always comes from the batch's targets.

    ```python
    core.log_prob(lik, f, batch.targets, batch.inputs)  # the data fit
    core.log_prob(lik, f, drawn, batch.inputs, targets=batch.targets)  # drawn targets
    ```

    Args:
        lik: The likelihood.
        f: Model outputs for a batch.
        y: Targets for the same batch: the batch's own, or drawn ones (see `targets`).
        inputs: The batch's inputs. Without `inputs` the `HasMask` mask is not applied.
        targets: The batch's targets, when `y` is not them (targets drawn from the
            model). `y` is then evaluated as it is, and `None` means the batch has none.
            Left out, `y` is the batch's targets: with `HasTargetMask`, `log_prob` is
            evaluated at `valid_targets(y)` and masked by `target_mask(y)`.

    Returns:
        A tensor shaped `[N]`.

    Raises:
        CapabilityError: The likelihood needs targets to mask, and `targets` is `None`.
        StructureError: `lik.log_prob` returns a scalar, a mask is not bool, the two masks
            differ in shape, or the mask is not shaped like `lik.log_prob`'s output.
    """

    if isinstance(targets, EllipsisType):
        targets = y
        y = _valid(lik, y)

    lp = _positions(lik, f, y)
    found = _mask(lik, f, inputs, targets)

    if found is not None:
        mask, source = found

        if mask.shape != lp.shape:
            raise StructureError(
                f"{source} is shaped {tuple(mask.shape)}, but log_prob is shaped "
                f"{tuple(lp.shape)}; they must match"
            )

        lp = torch.where(mask, lp, 0)

    return _sum_positions(lp)


def default_log_prob(lik: HasDistribution, f: Outputs, y: Targets, /) -> Tensor:
    r"""Log-likelihood from the distribution: `distribution(f).log_prob(y)`.

    Args:
        lik: A likelihood with `HasDistribution`.
        f: Model outputs for a batch.
        y: Targets, shaped like the distribution's batch and event shapes together.

    Returns:
        $\log p(y \mid f)$ per example and position, summed over the distribution's
        event.

    Raises:
        StructureError: `y` has another shape. It is not broadcast.
    """

    d = lik.distribution(f)
    yt = cast(Tensor, y)
    want = d.batch_shape + d.event_shape

    if yt.shape != want:
        raise StructureError(
            f"{type(lik).__name__} needs targets shaped {tuple(want)} (the distribution's "
            f"batch and event shapes), got {tuple(yt.shape)}"
        )

    return d.log_prob(yt)


def default_sample(
    lik: HasDistribution, f: Outputs, /, *, generator: torch.Generator | None = None
) -> Targets:
    """Targets drawn from `distribution(f).sample()`.

    `Distribution.sample()` takes no generator. With one, a seed drawn from it seeds
    torch's global RNG on $f$'s device for the draw, and the old state comes back after.

    Args:
        lik: A likelihood with `HasDistribution`.
        f: Model outputs for a batch.
        generator: The generator to draw with. `None` means torch's global RNG.

    Returns:
        One draw of targets.
    """

    if generator is None:
        return lik.distribution(f).sample()

    device = tree_leaves(f)[0].device

    with _Seed.draw(generator).torch_rng(device):
        return lik.distribution(f).sample()


def can_sample(lik: Likelihood, /) -> bool:
    """Whether `sample` works.

    Args:
        lik: Any likelihood.

    Returns:
        True when `lik` has `HasSample` or `HasDistribution`.
    """

    return isinstance(lik, HasSample | HasDistribution)


def distribution(lik: Likelihood, f: Outputs, /) -> Distribution:
    r"""The distribution $p(y \mid f)$ of a likelihood.

    Args:
        lik: A likelihood with `HasDistribution`.
        f: Model outputs for a batch.

    Returns:
        `lik.distribution(f)`.

    Raises:
        CapabilityError: `lik` has no `HasDistribution`.
    """

    if not isinstance(lik, HasDistribution):
        raise CapabilityError(f"{type(lik).__name__} has no distribution method (HasDistribution)")

    return lik.distribution(f)


def sample(lik: Likelihood, f: Outputs, /, *, generator: torch.Generator | None = None) -> Targets:
    r"""Targets drawn from $p(y \mid f)$.

    The `HasSample` hook when `lik` has one, else a draw from its distribution
    (`default_sample`).

    Args:
        lik: A likelihood with `HasSample` or `HasDistribution`.
        f: Model outputs for a batch.
        generator: The generator to draw with. `None` means torch's global RNG.

    Returns:
        One draw of targets.

    Raises:
        CapabilityError: `lik` has neither `HasSample` nor `HasDistribution`.
    """

    if isinstance(lik, HasSample):
        return lik.sample(f, generator=generator)

    if isinstance(lik, HasDistribution):
        return default_sample(lik, f, generator=generator)

    raise CapabilityError(
        f"{type(lik).__name__} can't sample targets: it needs HasSample or HasDistribution"
    )


def _dense_event_hint(lik: Likelihood) -> str:
    """The way out of a dense output Hessian above `MAX_DENSE_EVENT`, for error messages."""

    hint = (
        'DenseGGN(fisher="mc") and DiagGGN(fisher="mc") take per-example gradients of '
        "drawn targets instead and work at any output size"
    )

    if isinstance(lik, HasOutputHessian):
        return hint

    return (
        f"{hint}; or give {type(lik).__name__} an output_hessian method (HasOutputHessian) "
        "for the closed form"
    )


def _dense_event(lik: Likelihood, f: Tensor, what: str) -> int:
    event = f[0].numel()

    if event > MAX_DENSE_EVENT:
        raise StructureError(
            f"{what} forms a dense {event}x{event} output Hessian per example, above "
            f"MAX_DENSE_EVENT={MAX_DENSE_EVENT}; {_dense_event_hint(lik)}"
        )

    return event


def output_hessian(
    lik: Likelihood,
    f: Outputs,
    /,
    *,
    generator: torch.Generator | None = None,
    inputs: Inputs | None = None,
    targets: Targets | None = None,
    mc_samples: int = 1,
    fisher: Literal["exact", "mc"] | None = None,
) -> OutputHessian:
    r"""The Fisher of the likelihood with respect to $f$.

    It is the closed form when `lik` has `HasOutputHessian`. Otherwise it is the MC Fisher

    $$\frac{1}{S} \sum_{s=1}^S g_s g_s^\top, \qquad
    g_s = \nabla_f \log p(y_s \mid f),$$

    with the $y_s$ drawn one after another from `generator`. The MC Fisher is dense per
    example, so the event size is capped at `MAX_DENSE_EVENT`.

    Args:
        lik: The likelihood.
        f: Model outputs for a batch.
        generator: The generator of the MC Fisher's draws. `None` means torch's global
            RNG. The closed form draws nothing.
        inputs: The batch's inputs. With `inputs` and a `HasMask` likelihood, the result
            is a `MaskedOutputHessian`.
        targets: The batch's targets. With a `HasTargetMask` likelihood the result is
            masked by them, never by the draws. `None` means the batch has none.
        mc_samples: Number of draws $S$ for the MC Fisher.
        fisher: `"exact"` takes the closed form and raises without one, `"mc"` always
            draws. `None` takes the closed form when there is one, else draws (as the
            function-space methods do).

    Returns:
        The per-example output Hessian.

    Raises:
        CapabilityError: `lik` has none of `HasOutputHessian`, `HasSample` and
            `HasDistribution`, or it needs targets to mask and `targets` is `None`.
        StructureError: The MC Fisher's event size exceeds `MAX_DENSE_EVENT`, or the mask
            is not bool or not shaped like $f$ without its event axes.
    """

    if fisher == "exact" and not isinstance(lik, HasOutputHessian):
        raise CapabilityError(
            f'{type(lik).__name__} has no closed-form output Hessian; pass fisher="mc" for the '
            "Monte Carlo Fisher"
        )

    if fisher != "mc" and isinstance(lik, HasOutputHessian):
        return _masked(lik.output_hessian(f), lik, f, inputs, targets)

    if not can_sample(lik):
        raise CapabilityError(
            f"{type(lik).__name__} has no output Hessian: it needs HasOutputHessian, or "
            "HasSample or HasDistribution for the MC Fisher"
        )

    ft = cast(Tensor, f)
    n = ft.shape[0]
    event = _dense_event(lik, ft, "the MC Fisher")

    # The S draws stacked along the batch axis: one gradient gives every g_s.
    with torch.no_grad():
        ys = [
            cast(Tensor, sample(lik, ft.detach(), generator=generator)) for _ in range(mc_samples)
        ]

    y = torch.cat(ys)

    # Drawn targets lie in the support: evaluated as they are, masked by `targets`. The
    # mask goes in before differentiating, as a position's term may couple outputs.
    found = _position_mask(lik, ft, inputs, targets)
    keep = None if found is None else found[0].repeat(mc_samples, *([1] * (found[0].ndim - 1)))

    def total(fr: Tensor) -> Tensor:
        lp = _positions(lik, fr, y)

        return (lp if keep is None else torch.where(keep, lp, 0)).sum()

    g = grad(total)(ft.repeat(mc_samples, *([1] * (ft.ndim - 1))))
    g = g.reshape(mc_samples, n, event)
    h = torch.einsum("sne,snf->nef", g, g) / mc_samples

    return _masked(DenseOutputHessian.from_dense(h, ft.shape), lik, f, inputs, targets)


def observed_output_hessian(
    lik: Likelihood, f: Outputs, y: Targets, /, inputs: Inputs | None = None
) -> OutputHessian:
    r"""Hessian of $-\log p(y \mid f)$ with respect to $f$ at the given targets, per example.

    Computed by autograd. It may be indefinite (a heteroscedastic Gaussian, a Student-t),
    so a curvature built from it may be too. It equals the Fisher for exponential families
    in their natural parameters.

    Args:
        lik: The likelihood.
        f: Model outputs for a batch.
        y: The batch's targets. With `HasTargetMask` the Hessian is taken at
            `valid_targets(y)` and masked by `target_mask(y)`.
        inputs: The batch's inputs. With `inputs` and a `HasMask` likelihood, the result
            is a `MaskedOutputHessian`.

    Returns:
        The per-example observed output Hessian, dense.

    Raises:
        StructureError: The event size exceeds `MAX_DENSE_EVENT`, the mask is not bool or
            not shaped like $f$ without its event axes, or `lik.log_prob` returns a scalar.
    """

    ft = cast(Tensor, f)
    event = _dense_event(lik, ft, "observed_output_hessian")

    # The mask goes in before differentiating, as a position's term may couple outputs.
    found = _position_mask(lik, ft, inputs, y)
    every = torch.ones(ft.shape[0], dtype=torch.bool, device=ft.device)
    keep = every if found is None else found[0]

    def nll(fi: Tensor, yi: Tensor, ki: Tensor) -> Tensor:
        lp = _positions(lik, fi.unsqueeze(0), yi.unsqueeze(0))

        return -torch.where(ki.unsqueeze(0), lp, 0).sum()

    def hess_i(fi: Tensor, yi: Tensor, ki: Tensor) -> Tensor:
        return hessian(nll)(fi, yi, ki).reshape(event, event)

    h = vmap(hess_i)(ft, cast(Tensor, _valid(lik, y)), keep)

    return _masked(DenseOutputHessian.from_dense(h, ft.shape), lik, f, inputs, y)


def check_likelihood(req: Requirements, lik: LikelihoodTree, what: str, /) -> None:
    """Check that a likelihood has what a method needs.

    Not `lk.testing.check_likelihood`, which checks a likelihood's own laws for plugin
    tests.

    Args:
        req: The method's requirements.
        lik: The likelihood, or a tree of them; each leaf is checked.
        what: The method's name, for the error message.

    Raises:
        CapabilityError: `lik` (or a leaf) lacks a protocol `req` needs:
            `needs_distribution`, `needs_sample` or `needs_output_hessian`. Or `lik` has
            late hyperparameters (its `unit()` is another object) and `req.late_scale` is
            False.
    """

    if isinstance(lik, Mapping):
        for k, sub in lik.items():
            check_likelihood(req, sub, f"{what} (likelihood {k!r})")

        return

    if not req.late_scale and _has_late_hyperparameters(lik):
        name = type(lik).__name__

        raise CapabilityError(
            f"{what} can't fit {name}: {name} has a late hyperparameter (such as sigma), and "
            "the empirical Fisher is quadratic in it, so it can't be applied after the fit. "
            "Either fix the noise (lk.Gaussian(sigma=0.1), say: the default Gaussian() learns "
            "sigma; or from_log_prob with a fixed-sigma log-prob), or use a curvature that "
            "applies sigma after the fit: DiagGGN, DenseGGN or DiagGGN(fisher='mc')"
        )

    missing: list[str] = []

    if req.needs_distribution and not isinstance(lik, HasDistribution):
        missing.append("a distribution (HasDistribution)")

    if req.needs_sample and not can_sample(lik):
        missing.append("sampling (HasSample or HasDistribution)")

    hint = ""

    if req.needs_closed_form_hessian and not isinstance(lik, HasOutputHessian):
        missing.append("a closed-form output Hessian (HasOutputHessian)")
        hint = (
            '; pass fisher="mc" for the Monte Carlo Fisher'
            if can_sample(lik)
            else '; it can\'t sample either, so pass fisher="empirical" or observed=True'
        )

    if req.needs_output_hessian and not (isinstance(lik, HasOutputHessian) or can_sample(lik)):
        missing.append("an output Hessian (HasOutputHessian, or HasSample or HasDistribution)")

    if missing:
        raise CapabilityError(
            f"{what} needs a likelihood with {' and '.join(missing)}; "
            f"{type(lik).__name__} has none{hint}"
        )
