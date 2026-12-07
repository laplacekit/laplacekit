"""Laplace-LoRA (Yang et al., 2024) on a causal LM, a sequence classifier or a regressor.

`laplace_lora` runs `lk.laplace` over the trainable parameters, which are the LoRA
adapters and any head in `modules_to_save`. For a causal LM, the default curvature is one
`DiagGGN(fisher="mc")`. For a sequence classifier or regressor, it is one `KFAC()` when
the probe's module hooks reach every trainable block, and one `DiagGGN(fisher="mc")`
otherwise.
"""

from collections.abc import Iterable, Mapping
from typing import Any, cast

import torch
from torch import Tensor, nn

import laplacekit as lk
from laplacekit_transformers.tasks import (
    CausalLM,
    SequenceClassification,
    SequenceRegression,
    causal_lm,
    padding_mask,
    prepare_causal_lm,
    prepare_sequence_classification,
    prepare_sequence_regression,
    sequence_classification,
    sequence_regression,
)

__all__ = ["laplace_lora"]


def laplace_lora(
    model: nn.Module,
    data: Iterable[Mapping[str, Tensor]],
    *,
    task: CausalLM | SequenceClassification | SequenceRegression = CausalLM(),
    n_data: int | None = None,
    hessian_approx: lk.core.HessianApprox[Any] | None = None,
    prior: lk.core.Prior = lk.priors.Isotropic(),  # noqa: B008  # immutable
    hyper_tuner: lk.core.HyperTuner | None = lk.MarginalLikelihood(),  # noqa: B008  # immutable
    generator: torch.Generator | None = None,
) -> lk.LaplacePosterior[Any, Any]:
    r"""Fit a Laplace approximation over the trainable parameters of a Hugging Face model.

    This is Laplace-LoRA (Yang et al., 2024, https://arxiv.org/abs/2308.13111) on a causal
    LM, a sequence classifier or a sequence regressor, where the trainable parameters are
    the LoRA adapters. It runs `lk.laplace` with `subset=lk.subsets.trainable`.

    With `task=CausalLM()`, it fits `causal_lm(model)` with `prepare_causal_lm` and
    `Categorical(mask_fn=padding_mask)`. The default `hessian_approx` is then one
    `DiagGGN(fisher="mc")` over all LoRA blocks. It takes one backward pass per batch, at
    next tokens drawn from the model, so it needs no Jacobian over the vocabulary, no
    per-example gradients and no `vmap`, and SDPA attention works.

    With `task=SequenceClassification()`, it fits `sequence_classification(model)` with
    `prepare_sequence_classification` and `Categorical()`, and the batches carry
    `"labels"`, `[N]`. With `task=SequenceRegression()`, it fits
    `sequence_regression(model)` with `prepare_sequence_regression` and the task's
    `lk.Gaussian`, and the batches carry float `"labels"`, `[N]` or `[N, m]`, in the
    model's dtype. The default `lk.Gaussian()` learns $\sigma$, and the default
    `hyper_tuner` tunes it together with the prior.

    A sequence model's task names how it attends: `attention="causal"` (the default) for
    GPT-2 or Llama, `"bidirectional"` for BERT, and `None` for a module of your own that
    builds its mask with `attention_mask_4d` and returns the logits `[N, K]` or `[N, m]` as
    a tensor. T5 or BART go in such a module, which also pools the decoder's state at the
    last `<eos>`, as `SequenceClassification` describes. `"bidirectional"` builds the 4-D
    mask of `attention_mask_4d`, so that the methods that need `vmap` (`DiagGGN()`,
    `DenseGGN()`, the exact linearized predictive) work. For those methods, load the model
    with `attn_implementation="eager"`: under `vmap`, SDPA attention runs one example at a
    time, and it has no forward-mode AD.

    A peft model trains its new head when the head is listed in `modules_to_save`
    (`["score"]` for GPT-2 and Llama, `["classifier"]` for BERT, `["classification_head"]`
    for T5 and BART). The default `hessian_approx` of both sequence tasks is one `KFAC()`
    over all trainable blocks, as in Laplace-LoRA, when three conditions hold: the probe's
    module hooks reach each block's layer, each block holds its layer's weight, and no
    tensor is tied. Otherwise it is one `DiagGGN(fisher="mc")`. The per-block default of
    `lk.laplace` would give each small LoRA block the dense GGN, which is much slower on a
    large model. KFAC's input factors sum over every token position, padding included, so
    with KFAC the amount of padding changes the posterior a little.

    Before the fit, `laplace_lora` reads one batch of a sequence task. It checks that the
    outputs are `[N, K]` with $K \ge 2$, or `[N, m]` like the labels for regression. For
    the default `hessian_approx` it runs a forward pass on two of the batch's examples to
    find the hooked layers, and for a `hessian_approx` that needs `vmap` it checks that
    the model supports it. `data` is therefore iterated once more than by `lk.laplace`.

    To load a saved posterior, pass the model the way the fit wrapped it, with the same
    `attention`: `lk.load(f, causal_lm(model))` or
    `lk.load(f, sequence_classification(model, attention=...))`. `lk.load` refuses another
    wrapper or another `attention`, and it checks every weight of the model. With
    `modules_to_save`, that includes the head peft keeps as `original_module`. Its forward
    never uses that head, but `from_pretrained` draws a new random one in every process.
    So call `torch.manual_seed(...)` with the same seed before `from_pretrained` in the
    process that saves and in the one that loads.

    Args:
        model: The model. The fit covers its trainable parameters (`requires_grad`), so
            load a saved adapter with `PeftModel.from_pretrained(..., is_trainable=True)`.
        data: Tokenizer batches, iterated once per pass.
        task: `CausalLM()`, `SequenceClassification()` or `SequenceRegression()`.
        n_data: The number of examples, which is the size of the training set when `data`
            is a subset of it, as in `lk.data.from_loader`.
        hessian_approx: As in `lk.laplace`, with the defaults above.
        prior: As in `lk.laplace`.
        hyper_tuner: As in `lk.laplace`.
        generator: As in `lk.laplace`.

    Returns:
        The posterior over the trainable parameters, as from `lk.laplace`.

    Raises:
        StructureError: Before any data is read, when `task` is none of the three tasks or
            the model has no trainable parameter. Later, when a batch lacks the keys its
            `prepare_*` function needs or the model's output is not a `ModelOutput` (or,
            for a sequence task, a tensor). With
            a sequence task, also when the outputs of the first batch are not 2-D with a
            row per sequence; for classification, when $K < 2$; for regression, when the
            labels are not floating-point, or differ from the outputs in shape or dtype.
            Otherwise as in `lk.laplace`.
        CapabilityError: With a sequence task, when `hessian_approx` needs `vmap` and the
            model does not support it. The message names `attention` and eager attention.
            Otherwise as in `lk.laplace`.
        ValueError: The data has no batches, or as in `lk.laplace`.
        TypeError: `data` is a one-shot iterator, or as in `lk.laplace`.
    """

    likelihood: lk.core.Likelihood

    if isinstance(task, CausalLM):
        fn = causal_lm(model)
        prepare, likelihood = prepare_causal_lm, lk.Categorical(mask_fn=padding_mask)
    elif isinstance(task, SequenceClassification):
        fn = sequence_classification(model, attention=task.attention)
        prepare, likelihood = prepare_sequence_classification, lk.Categorical()
    elif isinstance(task, SequenceRegression):
        fn = sequence_regression(model, attention=task.attention)
        prepare, likelihood = prepare_sequence_regression, task.likelihood
    else:
        raise lk.StructureError(
            f"laplace_lora needs task=CausalLM(), SequenceClassification() or "
            f"SequenceRegression(), got {type(task).__name__}"
        )

    # `trainable` reads only the module, so it needs no probe.
    if not lk.subsets.trainable(fn, lk.core.Capabilities()):
        raise lk.StructureError(
            "laplace_lora found no trainable parameters; add LoRA adapters (peft), load a "
            "saved adapter with PeftModel.from_pretrained(..., is_trainable=True), or set "
            "requires_grad on the parameters to fit"
        )

    src = lk.data.from_loader(data, prepare=prepare, n_data=n_data)

    if isinstance(task, CausalLM):
        # One method over all blocks: one backward per batch, not one per block.
        chosen = lk.DiagGGN(fisher="mc") if hessian_approx is None else hessian_approx
    else:
        check = _check_classifier if isinstance(task, SequenceClassification) else _check_regressor
        first = check(fn, src)
        chosen = (
            _sequence_default(fn, likelihood, first) if hessian_approx is None else hessian_approx
        )
        _check_vmap(fn, likelihood, first, chosen, task)

    return lk.laplace(
        fn,
        src,
        likelihood,
        subset=lk.subsets.trainable,
        hessian_approx=chosen,
        prior=prior,
        hyper_tuner=hyper_tuner,
        generator=generator,
    )


def _first(src: lk.data.Data) -> lk.Batch:
    """The first batch. Its `prepare` draws nothing, so a fixed generator reads it."""

    first = next(iter(src(torch.Generator())), None)

    if first is None:
        raise ValueError("laplace_lora: the data yielded no batches")

    return first


def _check_regressor(fn: lk.core.ModelFn, src: lk.data.Data) -> lk.Batch:
    """Run one batch through `fn` before the fit and check the outputs against the labels.

    Returns the batch.
    """

    first = _first(src)

    with torch.no_grad():
        f = cast(Tensor, fn({}, first.inputs))

    y = cast(Tensor, first.targets)

    if f.ndim != 2 or f.shape[0] != first.size:
        raise lk.StructureError(
            f"sequence_regression needs outputs [N, m] for N = {first.size} sequences, got "
            f"{tuple(f.shape)}"
        )

    if y.shape != f.shape:
        raise lk.StructureError(
            f"sequence_regression needs labels shaped like the outputs {tuple(f.shape)}, got "
            f"{tuple(y.shape)}; set num_labels to the number of targets"
        )

    if y.dtype != f.dtype:
        raise lk.StructureError(
            f"sequence_regression needs labels in the model's dtype {f.dtype}, got {y.dtype}; "
            f"cast the labels or the model"
        )

    return first


def _check_classifier(fn: lk.core.ModelFn, src: lk.data.Data) -> lk.Batch:
    """Run one batch through `fn` before the fit and check for logits `[N, K]`.

    Returns the batch. Its `prepare` draws nothing, so a fixed generator reads it.
    """

    first = _first(src)

    with torch.no_grad():
        logits = cast(Tensor, fn({}, first.inputs))

    if logits.ndim != 2 or logits.shape[0] != first.size:
        raise lk.StructureError(
            f"sequence_classification needs logits [N, K] for N = {first.size} sequences, got "
            f"{tuple(logits.shape)}"
        )

    # One class has no curvature: the posterior would be the prior.
    if logits.shape[1] < 2:
        raise lk.StructureError(
            f"sequence_classification needs K >= 2 classes, got K = {logits.shape[1]}; set "
            f"num_labels >= 2 in the model config"
        )

    return first


def _sequence_default(
    fn: lk.core.ModelFn, likelihood: lk.core.Likelihood, first: lk.Batch
) -> lk.core.HessianApprox[Any]:
    """`KFAC()` if the capabilities allow it on every trainable block, else `DiagGGN(fisher="mc")`.

    The probe's order pass, one forward pass on two examples without transforms, records
    which layers the module hooks reach. KFAC needs those hooks on each block's layer,
    each block to hold its layer's weight, and no tied tensor.
    """

    caps = lk.core.probe(fn, likelihood, first, params={})
    params = lk.subsets.trainable(fn, caps)
    blocks = lk.core.Layout.by_module(params).blocks
    kfac = lk.KFAC()
    req = kfac.requires

    hooked = all(b in caps.hooked and issubclass(caps.hooked_types[b], req.hooks) for b in blocks)
    weights = all(f"{b}.weight" in names for b, names in blocks.items())
    fits = req.satisfies(caps) and hooked and weights and lk.KFAC.supports(likelihood, caps, params)

    return kfac if fits else lk.DiagGGN(fisher="mc")


def _check_vmap(
    fn: lk.core.ModelFn,
    likelihood: lk.core.Likelihood,
    first: lk.Batch,
    chosen: lk.core.HessianApprox[Any],
    task: SequenceClassification | SequenceRegression,
) -> None:
    """Refuse a method that needs `vmap` on a model without it, and say how to get it.

    `lk.laplace` would refuse it as well. This message names the usual causes: an encoder
    fitted with `attention="causal"`, an encoder-decoder's own `<eos>` selection
    (`attention="bidirectional"`), a model of your own whose mask fails under `vmap`
    (`attention=None`), and SDPA attention with a 2-D mask.
    """

    if not chosen.requires.vmap:
        return

    # `trainable` reads only the module, so it needs no probe.
    trained = lk.subsets.trainable(fn, lk.core.Capabilities())
    caps = lk.core.probe(fn, likelihood, first, params=trained)

    if caps.vmap:
        return

    name = type(task).__name__
    failure = caps.failures.get("vmap", "unknown")
    hint = ""

    if task.attention == "causal":
        hint = (
            f"An encoder such as BERT needs {name}(attention='bidirectional'). An "
            f"encoder-decoder such as T5 or BART needs a module of your own that pools the "
            f"decoder's state at the last <eos> and builds its mask with "
            f"lk.transformers.attention_mask_4d, fitted with {name}(attention=None). "
        )
    elif task.attention == "bidirectional":
        hint = (
            f"If the model is an encoder-decoder such as T5 or BART, it selects its <eos> "
            f"states in a way vmap can't follow, even with this mask: put it in a module of "
            f"your own that pools the decoder's state at the last <eos>, and pass "
            f"{name}(attention=None). "
        )
    elif task.attention is None:
        hint = (
            "With attention=None, the model builds its own mask: build it with "
            "lk.transformers.attention_mask_4d, which works under vmap. "
        )

    raise lk.CapabilityError(
        f"{chosen!r} needs vmap, which this model does not support ({failure}). {hint}With "
        f"SDPA attention, load the model with attn_implementation='eager'"
    )
