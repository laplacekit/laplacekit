"""The predictives of the heteroscedastic likelihoods.

`moments` takes the linearized outputs of a Gaussian fit and returns the predictive mean,
the epistemic variance from the weight posterior and the aleatoric variance from the
likelihood's noise. `NoisyMean`, the default predictive of both Gaussian likelihoods, is a
Normal with that mean and the sum of the two variances. `NoisyMC`, the default predictive
of `NoisyCategorical`, draws both the output noise and the logit noise.
"""

import math
import warnings
from collections.abc import Iterator
from typing import cast

import torch
from torch import Tensor
from torch.distributions import Categorical as TorchCategorical
from torch.distributions import Distribution, Normal

from laplacekit.core import (
    CapabilityError,
    FactorCov,
    Likelihood,
    OutputCov,
    OutputGaussian,
    SampleCov,
    pytree,
    spawn_generator,
    stat_dtype,
    static,
)
from laplacekit_heteroscedastic.categorical import NoisyCategorical
from laplacekit_heteroscedastic.mean_variance import MeanVarianceGaussian
from laplacekit_heteroscedastic.natural import NaturalGaussian, _moments

__all__ = ["Moments", "NoisyMC", "NoisyMean", "moments"]

# `NoisyMC` holds at most this many draws of the outputs at a time, as core's `MC` does,
# and draws a `FactorCov`'s normals in chunks of this many rows, as its `sample` does.
_DRAW_CHUNK = 8


@pytree
class Moments:
    """The predictive mean and its epistemic and aleatoric variances, each `[N, ..., K]`.

    `moments` returns it. The total predictive variance is `epistemic + aleatoric`.

    Args:
        mean: The predictive mean.
        epistemic: The variance from the weight posterior.
        aleatoric: The noise variance of the likelihood.
    """

    mean: Tensor
    epistemic: Tensor
    aleatoric: Tensor


def _pair_blocks(out: OutputGaussian) -> Tensor:
    """The 2×2 covariance blocks on (k, K + k) at each position, `[N, ..., K, 2, 2]`."""

    f = cast(Tensor, out.mean)
    n, k = f.shape[0], f.shape[-1] // 2
    p = math.prod(f.shape[1:-1])

    # Per-input blocks [N, E, E] in f's row-major order: E = P · 2 · K.
    blocks = out.cov.per_input().reshape(n, p, 2, k, p, 2, k)
    blocks = blocks.diagonal(dim1=1, dim2=4)  # [N, 2, K, 2, K, P]
    blocks = blocks.diagonal(dim1=2, dim2=4)  # [N, 2, 2, P, K]

    return blocks.permute(0, 3, 4, 1, 2).reshape(*f.shape[:-1], k, 2, 2)


def moments(lik: Likelihood, out: OutputGaussian, /) -> Moments:
    r"""Split the predictive into its mean, epistemic variance and aleatoric variance.

    For `NaturalGaussian`, the mean is $\mu(\hat\eta)$ and the aleatoric variance is
    $\sigma^2(\hat\eta)$, both at the output mean $\hat\eta$. The epistemic variance is

    $$g^\top \Sigma_k \, g, \qquad g = \frac{\partial \mu}{\partial \eta}
    = (\sigma^2, 2 \mu \sigma^2),$$

    where $\Sigma_k$ is the $2 \times 2$ output covariance on $(\eta_{1k}, \eta_{2k})$,
    read from `out.cov.per_input()`. This is the same as linearizing $\mu(x; \theta)$ in
    $\theta$.

    For `MeanVarianceGaussian`, the mean and the clamped variance come from the output mean, and
    the epistemic variance is the output variance of the mean.

    Args:
        lik: The fit's likelihood, a `NaturalGaussian` or a `MeanVarianceGaussian`.
        out: The linearized outputs, `lk.predict_outputs(post, x)`. `NaturalGaussian` allows at
            most `MAX_DENSE_EVENT` output entries per input. `MeanVarianceGaussian` reads only
            `out.cov.diagonal()`.

    Returns:
        The `Moments`.

    Raises:
        CapabilityError: `lik` is neither a `NaturalGaussian` nor a `MeanVarianceGaussian`.
        StructureError: The output mean has fewer than 2 dims or an odd last axis, or
            `out.cov.per_input()` refuses an input with too many output entries (as
            `SampleCov` does above `MAX_DENSE_EVENT`).
        ValueError: With `NaturalGaussian`, an entry of $\eta_2$ at the output mean is
            not negative.
    """

    f = cast(Tensor, out.mean)

    if isinstance(lik, NaturalGaussian):
        mu, var = _moments(f)
        g = torch.stack([var, 2 * mu * var], -1)
        epistemic = torch.einsum("...i,...ij,...j->...", g, _pair_blocks(out), g)

        return Moments(mu, epistemic, var)

    if isinstance(lik, MeanVarianceGaussian):
        mean, var = lik._split(f)
        epistemic, _ = out.cov.diagonal().reshape(f.shape).chunk(2, -1)

        return Moments(mean, epistemic, var)

    raise CapabilityError(
        "moments needs a NaturalGaussian or MeanVarianceGaussian likelihood, "
        f"got {type(lik).__name__}"
    )


@pytree
class NoisyMean:
    """The default predictive of `NaturalGaussian` and `MeanVarianceGaussian`.

    `lk.predict(post, x)` uses it for both likelihoods. It returns a Normal over the
    targets, with the mean from `moments` and the sum of its epistemic and aleatoric
    variances.
    """

    def supports(self, lik: Likelihood, f_mu: Tensor, /) -> bool:
        """True for a `NaturalGaussian` or a `MeanVarianceGaussian`.

        Args:
            lik: The fit's likelihood.
            f_mu: The output mean. It is not used.

        Returns:
            Whether `lik` is a `NaturalGaussian` or a `MeanVarianceGaussian`.
        """

        return isinstance(lik, NaturalGaussian | MeanVarianceGaussian)

    def __call__(
        self,
        lik: Likelihood,
        out: OutputGaussian,
        /,
        *,
        generator: torch.Generator | None = None,
    ) -> Distribution:
        """The Normal from `moments(lik, out)`.

        Args:
            lik: A likelihood the link `supports`.
            out: Gaussian posterior over the outputs.
            generator: Ignored: the link draws nothing.

        Returns:
            A distribution over targets.

        Raises:
            CapabilityError: `lik` is neither a `NaturalGaussian` nor a `MeanVarianceGaussian`.
            StructureError: As in `moments`.
            ValueError: As in `moments`.
        """

        if not isinstance(lik, NaturalGaussian | MeanVarianceGaussian):
            raise CapabilityError(
                "NoisyMean needs a NaturalGaussian or MeanVarianceGaussian likelihood, got "
                f"{type(lik).__name__}"
            )

        m = moments(lik, out)

        return Normal(m.mean, (m.epistemic + m.aleatoric).sqrt())


def _output_draws(cov: OutputCov, n_samples: int, gen: torch.Generator) -> Iterator[Tensor]:
    """Draws of `cov`, at most `_DRAW_CHUNK` at a time, each `[k, N, ...]`.

    A `SampleCov` gathers a random choice of its stored draws chunk by chunk, and a
    `FactorCov` multiplies its factor into one chunk of normals at a time. Any other
    covariance draws all at once through its `sample`, and the draws are split. `gen`
    feeds nothing else between chunks, so the draws are those of
    `cov.sample(n_samples, generator=gen)`, since core's `sample` draws its normals in the
    same chunks of `_DRAW_CHUNK` rows.
    """

    # Exact types: a subclass may override `sample`, so it draws through its own.
    if type(cov) is SampleCov:
        draws = cov.draws
        idx = torch.randperm(draws.shape[0], generator=gen, device=gen.device)[:n_samples]

        return (draws[i] for i in idx.to(draws.device).split(_DRAW_CHUNK))

    if type(cov) is FactorCov:
        return _factor_draws(cov.factor, n_samples, gen)

    return iter(cov.sample(n_samples, generator=gen).split(_DRAW_CHUNK))


def _factor_draws(fac: Tensor, n_samples: int, gen: torch.Generator) -> Iterator[Tensor]:
    """Draws $F z$, one chunk of `_DRAW_CHUNK` rows of normals at a time: the rank can be large.

    The normals come in the factor's dtype, and the product runs in at least float32, even
    under autocast, so a half-precision factor near its dtype's maximum doesn't overflow.
    """

    dtype = fac.dtype
    compute = stat_dtype(dtype)
    fac = fac.to(compute)

    for a in range(0, n_samples, _DRAW_CHUNK):
        k = min(_DRAW_CHUNK, n_samples - a)
        z = torch.randn(k, fac.shape[-1], generator=gen, dtype=dtype, device=gen.device)

        # Autocast would run the product in half precision again, so it is off here.
        with torch.autocast(fac.device.type, enabled=False):
            draw = torch.einsum("...r,sr->s...", fac, z.to(fac.device, compute))

        # Free the normals before yielding, so they don't live into the next chunk.
        del z

        yield draw


@pytree
class NoisyMC:
    r"""The default predictive of `NoisyCategorical`: output draws plus logit noise.

    `lk.predict(post, x)` uses it for a `NoisyCategorical` fit. Pass it to `lk.Linearized`
    to set the number of draws:

    ```python
    method = lk.Linearized(link=lk.heteroscedastic.NoisyMC(500), n_samples=500)
    probs = lk.predict(post, x, method).probs
    ```

    Draw $s$ takes the mean logits from the output Gaussian, $\mu_s = \bar\mu + \delta_s$,
    and one fresh $\varepsilon_s \sim \mathcal{N}(0, I)$, independent between examples and
    positions:

    $$\hat p = \frac1S \sum_{s=1}^S \operatorname{softmax}(\mu_s + \sigma \odot \varepsilon_s).$$

    This is an unbiased estimate of the softmax averaged over
    $\mathcal{N}(\bar\mu, \Sigma_\mu + \operatorname{diag} \sigma^2)$, where $\Sigma_\mu$ is
    the output covariance of the mean logits. $\sigma$ comes from the log-variances of the
    output mean, never from the draws, so the posterior of a noise head left in the fitted
    subset does not reach it. $\log \sigma^2$ is clamped from above as in
    `NoisyCategorical.distribution`.

    Sampled outputs (`lk.core.SampleCov`) and factored ones (`lk.core.FactorCov`) are
    drawn at most 8 at a time. Without gradients, memory does not grow with `n_samples`;
    with gradients, autograd keeps each chunk's results until backward. Any other output
    covariance is drawn all at once, as in core's `MC` link. The computation runs in the
    outputs' dtype, float32 for half precision, and averages the probabilities in log
    space, so tiny ones stay finite.

    Sampled outputs with fewer than `n_samples` draws raise `ValueError`: pass as many to
    `lk.Linearized`, as in `lk.Linearized(link=NoisyMC(100), n_samples=100)`, or lower
    `n_samples` on the link. Draws that move the log-variances but never the mean logits
    give a `UserWarning`, and the prediction has no epistemic part. A fit whose subset
    holds the noise head but misses the mean head does this, such as a subset that names the
    noise head. Name the mean head instead, as in `subset=lk.subsets.named("head.mean.*")`. The link
    can't see the subset, so a fit of both heads whose mean logits don't move (a bias-free
    mean head on all-zero features, say) warns too.

    Args:
        n_samples: The number of draws $S$. When the outputs are sampled, they must hold
            at least that many: `lk.Linearized(n_samples=...)` sets how many.
    """

    n_samples: int = static(default=100)

    def __post_init__(self) -> None:
        if self.n_samples < 1:
            raise ValueError(f"NoisyMC needs n_samples >= 1, got {self.n_samples}")

    def supports(self, lik: Likelihood, f_mu: Tensor, /) -> bool:
        """True for a `NoisyCategorical`.

        Args:
            lik: The fit's likelihood.
            f_mu: The output mean. It is not used.

        Returns:
            Whether `lik` is a `NoisyCategorical`.
        """

        return isinstance(lik, NoisyCategorical)

    def __call__(
        self,
        lik: Likelihood,
        out: OutputGaussian,
        /,
        *,
        generator: torch.Generator | None = None,
    ) -> Distribution:
        r"""The softmax averaged over output draws and logit noise.

        Args:
            lik: A `NoisyCategorical`.
            out: The Gaussian over the outputs $[\mu, \log \sigma^2]$.
            generator: The source of the draws, on any device. `None` means torch's global
                RNG.

        Returns:
            A torch `Categorical` with the classes on the last axis, batch shape
            `[N, *positions]`.

        Raises:
            CapabilityError: `lik` is not a `NoisyCategorical`.
            StructureError: The output mean is not shaped as `check_outputs` needs.
            ValueError: The outputs are a `SampleCov` with fewer than `n_samples` draws.

        Warns:
            UserWarning: The draws move the log-variances but never the mean logits, as
                when the fitted subset holds the noise head and misses the mean head.
        """

        if not isinstance(lik, NoisyCategorical):
            raise CapabilityError(
                f"NoisyMC needs a NoisyCategorical likelihood, got {type(lik).__name__}"
            )

        f = cast(Tensor, out.mean)
        mean, sigma = lik._halves(f)
        self._check_draws(out.cov)

        # The class axis of a chunk of draws [k, N, ...].
        axis = lik.class_dim % f.ndim + 1
        # The output draws and the logit noise come from separate generators, so the
        # output draws are those of `out.cov.sample` with the first.
        gen = spawn_generator(generator, device=f.device)
        noise_gen = spawn_generator(generator, device=f.device)

        # Log-probabilities combined in log space, so tiny ones don't underflow to zero.
        total = torch.full_like(mean, -math.inf)
        count = 0
        moved = torch.zeros((), dtype=torch.bool, device=f.device)
        noise_moved = torch.zeros((), dtype=torch.bool, device=f.device)

        for chunk in _output_draws(out.cov, self.n_samples, gen):
            halves = chunk.chunk(2, axis)
            delta = halves[0].to(mean.dtype).movedim(axis, -1)
            moved = moved | (delta != 0).any()
            noise_moved = noise_moved | (halves[1] != 0).any()

            eps = torch.randn(
                delta.shape, generator=noise_gen, dtype=mean.dtype, device=noise_gen.device
            )
            logits = mean + delta + sigma * eps.to(f.device)
            chunk_total = torch.log_softmax(logits, -1).logsumexp(0)
            total = torch.logaddexp(total, chunk_total)
            count += delta.shape[0]

        # Draws that move the log-variances but never the mean logits usually come from a
        # fit of the noise head alone. The link can't see the subset: a fit of both heads
        # whose mean logits don't move (a bias-free mean head on all-zero features, say)
        # looks the same, so this warns rather than refuses.
        if not moved and noise_moved:
            warnings.warn(
                "NoisyMC: the posterior moves the log-variances but never the mean logits, "
                "so the prediction has no epistemic part. Most likely the fitted subset holds "
                "the noise head and misses the mean head. Fit with the mean head named, "
                'subset=lk.subsets.named("<head>.mean.*")',
                UserWarning,
                stacklevel=2,
            )

        return TorchCategorical(logits=total - math.log(count))

    def _check_draws(self, cov: OutputCov) -> None:
        """Refuse a `SampleCov` with fewer than `n_samples` draws, naming the fix."""

        if type(cov) is not SampleCov or cov.draws.shape[0] >= self.n_samples:
            return

        n, s = self.n_samples, cov.draws.shape[0]

        raise ValueError(
            f"NoisyMC(n_samples={n}) needs at least {n} output draws, but the sampled outputs "
            f"hold {s}; pass lk.Linearized(link=NoisyMC(n_samples={n}), n_samples={n}), or "
            f"a lower n_samples on NoisyMC"
        )
