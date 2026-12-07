r"""The `NoisyCategorical` likelihood and `NoisyHead`, for classification with noisy logits.

The outputs hold two halves of $C$ entries on the class axis: the mean logits $\mu$ and
the log-variances $\log \sigma^2$. The fit treats the mean half as a plain softmax
classifier, so the Laplace approximation covers the mean head only.
"""

import math
from typing import Literal, cast

import torch
from torch import Tensor, nn
from torch.distributions import Categorical as TorchCategorical
from torch.func import vmap
from torch.utils.checkpoint import checkpoint

import laplacekit as lk
from laplacekit.core import (
    MAX_DENSE_EVENT,
    CapabilityError,
    LinkApprox,
    OutputHessian,
    Outputs,
    StructureError,
    Targets,
    pytree,
    sample,
    spawn_generator,
    stat_dtype,
    static,
)

__all__ = ["NoisyCategorical", "NoisyHead"]


def _sigma(log_var: Tensor) -> Tensor:
    r"""$\sigma = \exp(\tfrac12 \log \sigma^2)$, with $\log \sigma^2$ clamped from above.

    The bound is `log(finfo(dtype).max)`, so $\sigma \le \sqrt{\texttt{max}}$ and
    $\mu + \sigma \varepsilon$ stays finite for any normal draw. `-inf` gives $\sigma = 0$,
    and NaN stays NaN.
    """

    bound = math.log(torch.finfo(log_var.dtype).max)

    return torch.exp(0.5 * log_var.clamp(max=bound))


class NoisyHead(nn.Module):
    r"""A last layer that joins a mean head and a noise head into $[\mu, \log \sigma^2]$.

    Use it to end a classifier for `NoisyCategorical`:

    ```python
    head = lk.heteroscedastic.NoisyHead(nn.Linear(32, 3), nn.Linear(32, 3))
    nn.init.constant_(head.noise.bias, -5.0)  # start near the plain classifier
    ```

    The noise head reads detached features, so its gradients never reach the body or the
    mean head. It runs first and the mean head last. `lk.subsets.last_layer` picks the mean
    head either way, since the log-likelihood doesn't depend on the noise head. The noise
    head is not initialised here.

    Args:
        mean: The head that outputs the mean logits $\mu$, `C` entries on `dim`.
        noise: The head that outputs the log-variances $\log \sigma^2$, shaped like the
            mean logits.
        dim: The class axis of both heads' outputs. Use 1 for a segmentation map
            `[N, C, H, W]`.
    """

    def __init__(self, mean: nn.Module, noise: nn.Module, dim: int = -1) -> None:
        super().__init__()

        self.mean = mean
        self.noise = noise
        self.dim = dim

    def forward(self, h: Tensor) -> Tensor:
        r"""The joined outputs $[\mu, \log \sigma^2]$.

        Args:
            h: The features both heads read.

        Returns:
            `cat([mean(h), noise(h.detach())], dim)`.
        """

        noise = self.noise(h.detach())
        mean = self.mean(h)

        return torch.cat([mean, noise], self.dim)


@pytree
class _MeanHessian:
    """The output Hessian of the mean half on the class axis `dim`, zero on the noise half.

    Its square root is A = diag(A_mean, 0), so A Aᵀ = H.
    """

    inner: OutputHessian
    dim: int = static()

    def _pad(self, mean: Tensor) -> Tensor:
        return torch.cat([mean, torch.zeros_like(mean)], self.dim)

    def _mean(self, v: Tensor) -> Tensor:
        return v.chunk(2, self.dim)[0]

    def mv(self, v: Tensor, /) -> Tensor:
        return self._pad(self.inner.mv(self._mean(v)))

    def sqrt_mv(self, v: Tensor, /) -> Tensor:
        return self._pad(self.inner.sqrt_mv(self._mean(v)))

    def diagonal(self) -> Tensor:
        return self._pad(self.inner.diagonal())

    def dense(self) -> Tensor:
        """[N, E, E] over each example's flattened outputs, both halves."""

        # The mean half's diagonal gives the shape; the noise half doubles the class axis.
        diag = self.inner.diagonal()
        shape = list(diag.shape[1:])
        shape[self.dim - 1 if self.dim > 0 else self.dim] *= 2
        n, event = diag.shape[0], math.prod(shape)

        if event > MAX_DENSE_EVENT:
            raise StructureError(
                f"dense NoisyCategorical Hessian with event size {event} (both halves) is "
                f'above MAX_DENSE_EVENT={MAX_DENSE_EVENT}; DenseGGN(fisher="mc") and '
                f'DiagGGN(fisher="mc") draw targets instead and work at any output size'
            )

        if n == 0:
            return diag.new_zeros(0, event, event)

        # Column i of H is H e_i. vmap over the basis axis keeps the outputs' shape in `mv`.
        basis = torch.eye(event, dtype=diag.dtype, device=diag.device)
        basis = basis.reshape(1, event, *shape).expand(n, event, *shape)
        cols = vmap(self.mv, in_dims=1, out_dims=1)(basis)

        return cols.reshape(n, event, event)  # symmetric, so rows and columns agree


@pytree
class NoisyCategorical:
    r"""A softmax likelihood over noisy logits, with the Laplace approximation on the mean.

    End the model with `NoisyHead`, train its noise head with `noisy_log_prob`, then fit:

    ```python
    lik = lk.heteroscedastic.NoisyCategorical()  # the model ends with NoisyHead
    post = lk.laplace(model, data, likelihood=lik)  # last_layer: the mean head
    probs = lk.predict(post, x_test).probs  # NoisyMC
    ```

    The outputs hold two halves of $C$ entries each on the class axis, the mean logits
    $\mu$ and the log-variances $\log \sigma^2$. The fit is the plain softmax on the mean
    half. With $q = \operatorname{softmax}(\mu)$ at each position,

    $$\log p(y \mid f) = \log q_y, \qquad H = \operatorname{diag}(q, 0) - (q, 0)(q, 0)^\top,$$

    so the noise half is never read, and the output Hessian $H$ is zero on it. The
    posterior is that of `lk.Categorical` on the mean head, and the noise enters only in
    predictions.

    Keep the noise head out of the fitted subset. The data gives it no curvature, so its
    weights would be drawn from the prior. That prior noise then reaches
    $\log \sigma^2$ in `lk.sample_outputs`, `lk.predictive.entropies` and
    `lk.WeightSamples`, and inflates the epistemic part. `NoisyMC` reads $\sigma$ from
    the output mean, so it is not affected. The default subset, `last_layer`, takes the
    mean head alone. To fit more, list the parts without the noise head: for a model
    with `body` and `head` attributes, `subset=lk.subsets.named("body.*", "head.mean.*")`.

    Give the noise head a low initial bias, such as
    `nn.init.constant_(head.noise.bias, -5.0)`, so that before training it adds almost no
    noise. Its gradient is then small: Adam copes, plain SGD moves it slowly.

    `lk.predictive.entropies(lik, f)` splits the predictive entropy of output draws `f`
    into an aleatoric part, which holds the logit noise, and an epistemic part:

    ```python
    h = lk.predictive.entropies(lik, lk.sample_outputs(post, x_test, 32))
    ```

    `entropies` splits a plain `lk.Categorical` fit too. The noise head adds only the noise
    that the mean head can't represent, which happens with a simple mean head, such as a
    linear layer on the inputs. The noise head is a point estimate, so off the data it can
    predict a large $\sigma$, which moves entropy from the epistemic part to the aleatoric
    one.

    Targets are class indices shaped like the outputs without the class axis.
    `ignore_index` leaves out the positions with that label, such as the void pixels
    (255) of a segmentation map, from the fit and every curvature.

    Each example's event has $2C$ entries per position. Exact `DenseGGN` builds a dense
    output Hessian, so it stops once $C$ times the number of positions exceeds 2048. Exact
    `DiagGGN` works beyond that, at one pass per output entry, and spends half of them on
    the noise half, where the Hessian is zero. Larger outputs get a sampled GGN by default.
    The likelihood always counts as one that can mask positions, so `lk.objectives` runs
    an extra forward pass per batch, and KFAC refuses it. Use `DiagGGN` or `DenseGGN`.

    Args:
        class_dim: The class axis of the outputs. Use 1 for a segmentation map
            `[N, 2C, H, W]`. The default is the last axis.
        ignore_index: The label of the positions that don't count. Each batch then needs
            targets.
        n_noise: The number of noise draws in `distribution`, `average` and
            `noisy_log_prob`. `NoisyMC` draws its own.
        seed: Seeds the fixed noise draws of `distribution`.

    Raises:
        StructureError: `class_dim` is 0, the batch axis.
        ValueError: `n_noise` is below 1.
    """

    class_dim: int = static(default=-1)
    ignore_index: int | None = static(default=None)
    n_noise: int = static(default=16)
    seed: int = static(default=0)

    def __post_init__(self) -> None:
        if self.class_dim == 0:
            raise StructureError(
                "NoisyCategorical(class_dim=0) puts the classes on the batch axis; outputs are "
                "[N, ...], so use a class axis of 1 or more, or a negative one"
            )

        if self.n_noise < 1:
            raise ValueError(f"NoisyCategorical needs n_noise >= 1, got {self.n_noise}")

    def _categorical(self) -> lk.Categorical:
        """The plain softmax likelihood of the mean half."""

        return lk.Categorical(class_dim=self.class_dim, ignore_index=self.ignore_index)

    def _split(self, f: Outputs) -> tuple[Tensor, Tensor]:
        r"""The mean logits $\mu$ and the log-variances $\log \sigma^2$, each with $C$ classes."""

        self.check_outputs(f)
        mean, log_var = cast(Tensor, f).chunk(2, self.class_dim)

        return mean, log_var

    def check_outputs(self, f: Outputs, /) -> None:
        r"""Raise `StructureError` unless the class axis holds two halves of at least 2 classes.

        Args:
            f: The outputs $[\mu, \log \sigma^2]$, `[N, ..., 2C]` or `[N, 2C, ...]`.
        """

        ft = cast(Tensor, f)
        dim = self.class_dim
        on_axis = ft.ndim >= 2 and -ft.ndim <= dim < ft.ndim and dim % ft.ndim != 0

        if on_axis and ft.shape[dim] % 2 == 0 and ft.shape[dim] >= 4:
            return

        raise StructureError(
            f"NoisyCategorical(class_dim={dim}) needs outputs with 2C entries on the class "
            f"axis, the mean logits and the log-variances of C >= 2 classes joined, and the "
            f"batch axis first; got {tuple(ft.shape)}. End the model with "
            f"lk.heteroscedastic.NoisyHead(mean, noise, dim={dim})"
        )

    def check_targets(self, y: Targets, /) -> None:
        """Raise `ValueError` unless the targets are integer class indices.

        Any integer dtype passes, `uint8` included, and so does `ignore_index`.

        Args:
            y: The batch's targets.
        """

        t = cast(Tensor, y)

        if t.is_floating_point() or t.is_complex() or t.dtype == torch.bool:
            raise ValueError(
                f"NoisyCategorical needs class indices as targets (an integer tensor), got "
                f"{t.dtype}; pass y.long()"
            )

    def log_prob(self, f: Outputs, y: Targets, /) -> Tensor:
        r"""$\log \operatorname{softmax}(\mu)_y$ at each position, with no mask applied.

        The log-variances are not read. A label `ignore_index` outside the class range is
        evaluated as class 0; `lk.core.log_prob` applies the mask.

        Args:
            f: The outputs $[\mu, \log \sigma^2]$.
            y: The class indices, shaped like $f$ without the class axis.

        Returns:
            The log-likelihood per example and position, shaped like `y`.

        Raises:
            StructureError: $f$ is not shaped as `check_outputs` needs, or `y` is not
                shaped like $f$ without the class axis.
        """

        mean, _ = self._split(f)
        self._check_target_shape(mean.movedim(self.class_dim, -1), f, y)

        return self._categorical().log_prob(mean, y)

    def _check_target_shape(self, mean: Tensor, f: Outputs, y: Targets) -> None:
        """Raise `StructureError` unless `y` is shaped like `mean` (class last) without classes."""

        yt = cast(Tensor, y)
        want = mean.shape[:-1]

        if yt.shape != want:
            raise StructureError(
                f"NoisyCategorical needs targets shaped like the outputs without the class "
                f"axis, {tuple(want)} for outputs {tuple(cast(Tensor, f).shape)}; got "
                f"{tuple(yt.shape)}"
            )

    def sample(self, f: Outputs, /, *, generator: torch.Generator | None = None) -> Targets:
        r"""Class indices drawn from $\operatorname{softmax}(\mu)$, ignoring the noise.

        This is the draw the MC Fisher takes, so it matches `log_prob`.

        Args:
            f: The outputs $[\mu, \log \sigma^2]$.
            generator: The generator to draw with. `None` means torch's global RNG.

        Returns:
            Class indices shaped like $f$ without the class axis.
        """

        mean, _ = self._split(f)

        return sample(self._categorical(), mean, generator=generator)

    def output_hessian(self, f: Outputs, /) -> OutputHessian:
        r"""$\operatorname{diag}(q) - q q^\top$ on the mean half, zero on the noise half.

        Args:
            f: The outputs $[\mu, \log \sigma^2]$.

        Returns:
            The output Hessian as an operator over vectors shaped like $f$.
        """

        mean, _ = self._split(f)

        return _MeanHessian(self._categorical().output_hessian(mean), self.class_dim)

    def target_mask(self, y: Targets | None, /) -> Tensor | None:
        """`y != ignore_index`, or None without `ignore_index`.

        Args:
            y: The batch's targets, or `None` when the batch has none.

        Returns:
            A bool tensor shaped like the targets, True where a position counts, or `None`
            without `ignore_index`.

        Raises:
            CapabilityError: `ignore_index` is set and `y` is `None`.
        """

        if self.ignore_index is not None and y is None:
            raise CapabilityError(
                f"NoisyCategorical(ignore_index={self.ignore_index}) needs targets in every "
                f"batch to leave the ignored positions out; pass batches (x, y)"
            )

        return self._categorical().target_mask(y)

    def valid_targets(self, y: Targets, /) -> Targets:
        """The targets with class 0 at the ignored positions, in their own dtype.

        Args:
            y: The batch's targets.

        Returns:
            `y` without `ignore_index`, or `y` itself without `ignore_index` set.
        """

        return self._categorical().valid_targets(y)

    def event_axes(self, f: Outputs, /) -> tuple[int, ...]:
        """The class axis, the event of each position.

        Args:
            f: The outputs.

        Returns:
            `(class_dim,)`, made non-negative.
        """

        return (self.class_dim % cast(Tensor, f).ndim,)

    def _halves(self, f: Outputs) -> tuple[Tensor, Tensor]:
        r"""$\mu$ and $\sigma$ in the compute dtype, each with the class axis last."""

        mean, log_var = self._split(f)
        dtype = stat_dtype(mean.dtype)
        mean = mean.to(dtype).movedim(self.class_dim, -1)
        log_var = log_var.to(dtype).movedim(self.class_dim, -1)

        return mean, _sigma(log_var)

    def distribution(self, f: Outputs, /) -> TorchCategorical:
        r"""The predictive distribution, the softmax averaged over the logit noise.

        ```python
        probs = lik.distribution(model(x)).probs  # [N, *positions, C]
        ```

        With $M$ = `n_noise` draws $\varepsilon_m \sim \mathcal{N}(0, I)$,

        $$\hat p = \frac1M \sum_{m=1}^M \operatorname{softmax}(\mu + \sigma \odot \varepsilon_m),
        \qquad \sigma = \exp(\tfrac12 \log \sigma^2).$$

        This is the predictive distribution, noise included. `log_prob` is the mean
        head's fit likelihood and ignores the noise, so the law of
        `lk.testing.check_likelihood`, `distribution(f).log_prob(y) == log_prob(f, y)`,
        holds only at zero noise.

        The draws are fixed: a CPU generator seeded with `seed` makes them, in antithetic
        pairs $(\varepsilon, -\varepsilon)$. Each position gets its own draws, and every
        example of the batch shares them, so the result depends on $f$ alone, not on the
        batch or the device. `average` and `lk.predictive.entropies` use the same draws,
        so their Monte Carlo error is the same for every example. Raise `n_noise` for
        sharper maps.

        The computation runs in the outputs' dtype, float32 for half precision.
        $\log \sigma^2$ is clamped from above at `log(finfo(dtype).max)`, so very large
        variances give the softmax of the largest draw. A NaN in $f$ gives NaN logits,
        which torch's argument validation of `Categorical` refuses with a `ValueError`
        unless that validation is turned off.

        Args:
            f: The outputs $[\mu, \log \sigma^2]$.

        Returns:
            A torch `Categorical` with the classes on the last axis, batch shape
            `[N, *positions]`.

        Raises:
            StructureError: $f$ is not shaped as `check_outputs` needs.
        """

        mean, sigma = self._halves(f)
        g = torch.Generator(device="cpu").manual_seed(self.seed)
        row = (1, *mean.shape[1:])

        def draw() -> Tensor:
            # Pinned to the CPU, the generator's device, whatever the default device is.
            eps = torch.randn(row, generator=g, dtype=mean.dtype, device="cpu")

            return eps.to(mean.device)

        # Log-probabilities combined in log space, so tiny ones don't underflow to zero.
        # One draw at a time: without gradients, memory stays at a few tensors the size
        # of f. With gradients, autograd keeps each draw's results until backward.
        total = torch.full_like(mean, -math.inf)

        for _ in range(self.n_noise // 2):
            noise = sigma * draw()
            total = torch.logaddexp(total, torch.log_softmax(mean + noise, -1))
            total = torch.logaddexp(total, torch.log_softmax(mean - noise, -1))

        if self.n_noise % 2:
            total = torch.logaddexp(total, torch.log_softmax(mean + sigma * draw(), -1))

        return TorchCategorical(logits=total - math.log(self.n_noise))

    def default_link(self, n_samples: int | Literal["exact"], /) -> LinkApprox:
        """`NoisyMC`, the link `lk.predict` uses for this likelihood.

        Args:
            n_samples: The number of output draws that `lk.Linearized` holds, or `"exact"`
                for an exact output covariance.

        Returns:
            `NoisyMC(n_samples=n_samples)` for sampled outputs, so it never asks for more
            draws than they hold, and `NoisyMC()` for exact ones.
        """

        # Imported here: `NoisyMC` checks for this likelihood, so the modules import each other.
        from laplacekit_heteroscedastic.predictive import NoisyMC

        return NoisyMC() if n_samples == "exact" else NoisyMC(n_samples=n_samples)

    def average(self, f: Tensor, /) -> TorchCategorical:
        r"""The predictive of output draws: the mean of each draw's `distribution`.

        `lk.WeightSamples` and the `MC` link call it with draws `[S, N, ...]`. The draws
        go one at a time, so without gradients memory stays at one draw; with gradients,
        autograd keeps each draw's results until backward. All draws share the noise of
        `distribution`.

        Args:
            f: Output draws $[\mu, \log \sigma^2]$ shaped `[S, N, ...]`.

        Returns:
            A torch `Categorical` with the classes on the last axis, batch shape
            `[N, *positions]`.

        Raises:
            StructureError: `f` has no draw axis, or a draw is not shaped as
                `check_outputs` needs.
        """

        if f.ndim < 3 or f.shape[0] < 1:
            raise StructureError(
                f"NoisyCategorical.average needs at least one draw of outputs, "
                f"[S, N, ...]; got {tuple(f.shape)}"
            )

        # The normalized logits are log-probabilities: combine them in log space.
        # torch types `logits` as a lazy property; read on an instance it is a tensor.
        total = cast(Tensor, self.distribution(f[0]).logits)

        for fs in f[1:]:
            total = torch.logaddexp(total, cast(Tensor, self.distribution(fs).logits))

        return TorchCategorical(logits=total - math.log(f.shape[0]))

    def _check_label_range(self, index: Tensor, n_classes: int) -> None:
        """Raise `ValueError` for a label outside `[0, C)`, naming `ignore_index=`."""

        bad = (index < 0) | (index >= n_classes)

        if not bad.any():
            return

        label = int(index[bad][0])

        raise ValueError(
            f"NoisyCategorical.noisy_log_prob got label {label}, outside the {n_classes} "
            f"classes [0, {n_classes}); if {label} marks positions to leave out, such as "
            f"void pixels, pass NoisyCategorical(ignore_index={label})"
        )

    def noisy_log_prob(
        self, f: Outputs, y: Targets, /, *, generator: torch.Generator | None = None
    ) -> Tensor:
        r"""$\log \hat p_y$ at each position, with fresh noise: the noise head's loss.

        Train the noise head with it, the mean head and body fixed:

        ```python
        lik = lk.heteroscedastic.NoisyCategorical(class_dim=1, ignore_index=255)
        model.requires_grad_(False)
        head.noise.requires_grad_(True)
        model.eval()  # frozen parameters alone still let BatchNorm update its statistics
        head.noise.train()
        opt = torch.optim.Adam(head.noise.parameters())  # the noise head only

        for x, y in data:
            mask = lik.target_mask(y)  # void pixels left out

            if not mask.any():
                continue  # only void pixels in this batch

            loss = -lik.noisy_log_prob(model(x), y)[mask].mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        ```

        Without `ignore_index`, take the plain `.mean()`. Hand the optimizer
        `head.noise.parameters()` only: training anything more moves the mean away from
        the mode the fit assumes. Freezing the rest spares the backward pass through the
        body, and the later `lk.laplace` fit still takes the mean head.

        $\hat p$ is the softmax averaged over `n_noise` draws, as in `distribution`, but
        the draws are new on every call and independent between examples and positions.
        They still come in antithetic pairs. The average runs in log space, so tiny
        probabilities stay finite. With gradients on, backward recomputes each pair's
        logits, so a pair keeps one value per example and position plus the generator's
        state, never its logits. No mask is applied: an `ignore_index` position holds
        the log-probability of class 0, a finite value for the caller to drop.

        Args:
            f: The outputs $[\mu, \log \sigma^2]$.
            y: The class indices, shaped like $f$ without the class axis.
            generator: The source of the noise. It may live on any device. `None` means
                torch's global RNG.

        Returns:
            The log-probability per example and position, shaped like `y`, in the outputs'
            dtype (float32 for half precision).

        Raises:
            ValueError: `y` is not integer class indices, or holds a label outside the
                $C$ classes that is not `ignore_index`.
            StructureError: $f$ is not shaped as `check_outputs` needs, or `y` is not
                shaped like $f$ without the class axis.
        """

        self.check_targets(y)
        mean, sigma = self._halves(f)
        self._check_target_shape(mean, f, y)

        index = cast(Tensor, self.valid_targets(y)).long().unsqueeze(-1)
        self._check_label_range(index, mean.shape[-1])
        g = spawn_generator(generator, device=mean.device)

        def at_targets(logits: Tensor) -> Tensor:
            return torch.log_softmax(logits, -1).gather(-1, index).squeeze(-1)

        def step(total: Tensor, mean: Tensor, sigma: Tensor, state: Tensor, pair: bool) -> Tensor:
            # Restoring the state makes backward's recomputation draw the same noise; by
            # then `g` serves nothing else.
            g.set_state(state)
            eps = torch.randn(mean.shape, generator=g, dtype=mean.dtype, device=mean.device)
            noise = sigma * eps
            total = torch.logaddexp(total, at_targets(mean + noise))

            if pair:
                total = torch.logaddexp(total, at_targets(mean - noise))

            return total

        # With gradients, backward recomputes each draw's logits instead of keeping them.
        track = torch.is_grad_enabled() and (mean.requires_grad or sigma.requires_grad)

        def run(total: Tensor, pair: bool) -> Tensor:
            state = g.get_state()

            if not track:
                return step(total, mean, sigma, state, pair)

            # The step draws from `g` only, so torch's global RNG needs no saving.
            return checkpoint(
                step, total, mean, sigma, state, pair, use_reentrant=False, preserve_rng_state=False
            )

        # A running log-sum-exp, one pair of draws at a time. Without gradients, memory is
        # flat in `n_noise`; with them, each pair keeps its running sum (one value per
        # position) and the generator's state, never its logits.
        total = torch.full(index.shape[:-1], -math.inf, dtype=mean.dtype, device=mean.device)

        for _ in range(self.n_noise // 2):
            total = run(total, pair=True)

        if self.n_noise % 2:
            total = run(total, pair=False)

        return total - math.log(self.n_noise)
