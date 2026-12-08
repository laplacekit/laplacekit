"""Causal LMs, sequence classifiers and sequence regressors as `ModelFn`s, with their batches.

`CausalLM`, `SequenceClassification` and `SequenceRegression` name the three tasks.
`causal_lm`, `sequence_classification` and `sequence_regression` wrap a model so that it
returns its logits, and the `prepare_*` functions turn tokenizer batches into a `Batch`.
`padding_mask` removes from a causal LM's loss the positions where the token or the next
token is padding. `last_token` selects the logits at each sequence's last real token.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, cast

import torch
from torch import Tensor, nn
from transformers.utils import ModelOutput

import laplacekit as lk
from laplacekit.core import (
    Inputs,
    Outputs,
    Params,
)
from laplacekit_transformers.masks import attention_mask_4d, check_real_rows

__all__ = [
    "CausalLM",
    "SequenceClassification",
    "SequenceRegression",
    "causal_lm",
    "last_token",
    "padding_mask",
    "prepare_causal_lm",
    "prepare_sequence_classification",
    "prepare_sequence_regression",
    "sequence_classification",
    "sequence_regression",
]


_INPUTS = ("input_ids", "attention_mask")

# How a sequence model attends, which decides the attention mask it gets; `None` for a model
# that builds its own. Public signatures spell it out, so that the reference shows the values.
Attention = Literal["causal", "bidirectional"] | None


@dataclass(frozen=True)
class CausalLM:
    """The task of `laplace_lora` for a causal LM (`AutoModelForCausalLM`).

    The model predicts each next token, with logits `[N, T, V]` over the vocabulary.
    `laplace_lora` then uses `causal_lm`, `prepare_causal_lm` and `padding_mask`.
    """


@dataclass(frozen=True)
class SequenceClassification:
    """The task of `laplace_lora` for a sequence classifier (`AutoModelForSequenceClassification`).

    The model predicts one of $K$ labels per sequence, with logits `[N, K]`: a
    `ModelOutput` with `logits`, or a tensor. The batches carry `"labels"`, and
    `laplace_lora` uses `sequence_classification` and `prepare_sequence_classification`.

    `attention` names how the model attends, which decides the mask it gets:

    - `"causal"`: a decoder (GPT-2, Llama). The model gets the tokenizer's 2-D
      `attention_mask` and builds its mask itself.
    - `"bidirectional"`: an encoder (BERT, RoBERTa). The model gets the 4-D mask of
      `attention_mask_4d`, which works under `vmap`.
    - `None`: a model that builds its own mask, such as a module of your own that calls
      `attention_mask_4d`. The model gets the 2-D `attention_mask` unchanged.

    An encoder-decoder classifier (T5, BART) fits as it is with `attention=None` for the
    methods that don't need `vmap`: the default `KFAC()`, `DiagGGN(fisher="mc")`,
    `WeightSamples()` and `Linearized(n_samples=...)`. Its own forward selects the `<eos>`
    states in a way that `vmap` can't follow. For the methods that need `vmap` (the exact
    `DiagGGN()` and `DenseGGN()`, the exact linearized predictive), write a module that
    runs the model's encoder-decoder with the mask of `attention_mask_4d`, takes the
    decoder's state at each row's last `<eos>` token with a gather, applies the model's
    `classification_head` and returns the logits. Then pass `attention=None`. The
    "Encoders and regression" quickstart shows such a module.

    Args:
        attention: `"causal"`, `"bidirectional"` or `None`.

    Raises:
        ValueError: `attention` is not one of these.
    """

    attention: Literal["causal", "bidirectional"] | None = "causal"

    def __post_init__(self) -> None:
        _check_attention(self.attention, "SequenceClassification")


@dataclass(frozen=True)
class SequenceRegression:
    r"""The task of `laplace_lora` for a sequence regressor.

    The model is a `*ForSequenceClassification` with `num_labels=m` and
    `problem_type="regression"`, which predicts $m$ real values per sequence, the logits
    `[N, m]`. A module of your own may return them as a tensor instead. The batches carry
    float `"labels"`, `[N]` or `[N, m]`, and `laplace_lora` uses `sequence_regression`,
    `prepare_sequence_regression` and `likelihood`.

    ```python
    task = lk.transformers.SequenceRegression(attention="bidirectional")
    post = lk.transformers.laplace_lora(model, batches, task=task)
    ```

    Args:
        attention: How the model attends, as in `SequenceClassification`.
        likelihood: The Gaussian noise. `lk.Gaussian()` (the default) learns one $\sigma$,
            which the marginal likelihood tunes together with the prior. Pass
            `lk.Gaussian(sigma=...)` to fix it.

    Raises:
        ValueError: `attention` is not one of the values `SequenceClassification` takes.
    """

    attention: Literal["causal", "bidirectional"] | None = "causal"
    likelihood: lk.Gaussian = field(default_factory=lk.Gaussian)

    def __post_init__(self) -> None:
        _check_attention(self.attention, "SequenceRegression")


def causal_lm(model: nn.Module, /) -> lk.core.ModelFn:
    """Wrap a Hugging Face causal LM as a `ModelFn` that returns the logits.

    Args:
        model: The causal LM, plain or peft-wrapped.

    Returns:
        A `ModelFn` whose `forward(params, inputs)` calls
        `model(**inputs, use_cache=False)` and returns its `.logits`, `[N, T, V]`. The
        inputs are `{"input_ids", "attention_mask"}`. A call raises `StructureError` when
        the inputs are not a mapping or the model does not return a `ModelOutput`.
    """

    call = lk.core.ModelFn.from_module(model)

    def forward(params: Params, inputs: Inputs) -> Outputs:
        # from_module passes a mapping's entries as keyword arguments, so the flag rides
        # along with the tensors; this inner call is never vmapped.
        kwargs = cast(Inputs, {**_mapping(inputs, "causal_lm"), "use_cache": False})
        out = call(params, kwargs)

        if not isinstance(out, ModelOutput):
            raise lk.StructureError(
                f"causal_lm needs a model that returns a transformers ModelOutput, got "
                f"{type(out).__name__}"
            )

        return out["logits"]

    return lk.core.ModelFn(forward, model)


def prepare_causal_lm(raw: Mapping[str, Tensor], generator: torch.Generator, /) -> lk.Batch:
    """Turn a tokenizer batch into a `Batch` for next-token prediction.

    Args:
        raw: The tokenizer's output. Keys other than `input_ids` and `attention_mask` are
            dropped.
        generator: Unused: nothing is drawn.

    Returns:
        A `Batch` with the inputs `input_ids` and `attention_mask`, and with `input_ids`
        shifted left by one as targets. The last column has no next token, so it holds a
        placeholder 0, which `padding_mask` removes.

    Raises:
        StructureError: `raw` lacks `input_ids` or `attention_mask`.
    """

    del generator
    missing = [k for k in _INPUTS if k not in raw]

    if missing:
        raise lk.StructureError(f"prepare_causal_lm needs {', '.join(missing)} in the batch")

    ids = raw["input_ids"]
    targets = torch.cat([ids[:, 1:], torch.zeros_like(ids[:, :1])], dim=1)
    inputs = {"input_ids": ids, "attention_mask": raw["attention_mask"]}

    return lk.Batch(inputs, targets)


def sequence_classification(
    model: nn.Module,
    /,
    *,
    attention: Literal["causal", "bidirectional"] | None = "causal",
) -> lk.core.ModelFn:
    """Wrap a Hugging Face sequence classifier as a `ModelFn` that returns the logits.

    Args:
        model: The sequence classifier, plain or peft-wrapped.
        attention: How the model attends, as in `SequenceClassification`. With
            `"bidirectional"`, the model gets the 4-D mask of `attention_mask_4d`. With
            `None`, the model gets the 2-D mask and builds its own.

    Returns:
        A `ModelFn` whose `forward(params, inputs)` calls `model(**inputs)` and returns
        its `.logits`, `[N, K]`, or the output itself when it is a tensor. The inputs are
        a tokenizer's output. A call raises `StructureError` when the inputs are not a
        mapping, or the output is neither a 2-D tensor nor a `ModelOutput` with 2-D
        logits `[N, K]`.

    Raises:
        ValueError: `attention` is not one of the values `SequenceClassification` takes.
    """

    return _sequence(model, attention, "sequence_classification")


def sequence_regression(
    model: nn.Module,
    /,
    *,
    attention: Literal["causal", "bidirectional"] | None = "causal",
) -> lk.core.ModelFn:
    """Wrap a Hugging Face sequence regressor as a `ModelFn` that returns its outputs.

    The regressor is a `*ForSequenceClassification` with `num_labels=m` and
    `problem_type="regression"`. Its logits are the $m$ predicted values.

    Args:
        model: The sequence regressor, plain or peft-wrapped.
        attention: How the model attends, as in `sequence_classification`.

    Returns:
        A `ModelFn` whose `forward(params, inputs)` returns the logits `[N, m]`, and
        raises `StructureError` as `sequence_classification` does.

    Raises:
        ValueError: `attention` is not one of the values `SequenceClassification` takes.
    """

    return _sequence(model, attention, "sequence_regression")


def _labelled(raw: Mapping[str, Tensor], what: str, /) -> tuple[dict[str, Tensor], Tensor]:
    """The inputs (every entry but `"labels"`) and the labels, after checking the keys."""

    missing = [k for k in (*_INPUTS, "labels") if k not in raw]

    if missing:
        raise lk.StructureError(f"{what} needs {', '.join(missing)} in the batch")

    return {k: v for k, v in raw.items() if k != "labels"}, raw["labels"]


def prepare_sequence_classification(
    raw: Mapping[str, Tensor], generator: torch.Generator, /
) -> lk.Batch:
    """Turn a tokenizer batch with `"labels"` into a `Batch` for sequence classification.

    Args:
        raw: The tokenizer's output plus `"labels"` `[N]`.
        generator: Unused: nothing is drawn.

    Returns:
        A `Batch` with the labels as targets. Every other entry (`input_ids`,
        `attention_mask`, `token_type_ids`, ...) becomes an input that the model receives
        as a keyword argument.

    Raises:
        StructureError: `raw` lacks `input_ids`, `attention_mask` or `labels`.
    """

    del generator
    inputs, labels = _labelled(raw, "prepare_sequence_classification")

    return lk.Batch(inputs, labels)


def prepare_sequence_regression(
    raw: Mapping[str, Tensor], generator: torch.Generator, /
) -> lk.Batch:
    """Turn a tokenizer batch with float `"labels"` into a `Batch` for sequence regression.

    Args:
        raw: The tokenizer's output plus `"labels"`, float, `[N]` for one output or
            `[N, m]` for $m$.
        generator: Unused: nothing is drawn.

    Returns:
        A `Batch` with the labels as targets `[N, m]`; labels `[N]` become `[N, 1]`. Every
        other entry becomes an input that the model receives as a keyword argument.

    Raises:
        StructureError: `raw` lacks `input_ids`, `attention_mask` or `labels`, or the
            labels are not floating-point or not `[N]` or `[N, m]`.
    """

    del generator
    inputs, labels = _labelled(raw, "prepare_sequence_regression")

    if not labels.is_floating_point():
        raise lk.StructureError(
            f"prepare_sequence_regression needs float labels, got {labels.dtype}; integer "
            f"labels are classes, for SequenceClassification()"
        )

    if labels.ndim not in (1, 2):
        raise lk.StructureError(
            f"prepare_sequence_regression needs labels [N] or [N, m], got {tuple(labels.shape)}"
        )

    targets = labels[:, None] if labels.ndim == 1 else labels

    return lk.Batch(inputs, targets)


@lk.core.serializable
def padding_mask(f: Outputs, inputs: Inputs, /) -> Tensor:
    """Mark the positions that count in a causal LM's loss, as a `mask_fn` for `lk.Categorical`.

    Args:
        f: The logits (unused).
        inputs: The inputs, a mapping with `attention_mask` `[N, T]`.

    Returns:
        A bool tensor `[N, T]`, true at position `t` when tokens `t` and `t + 1` are both
        real. The last position is always false.

    Raises:
        StructureError: `inputs` is not a mapping.
    """

    del f
    real = _mapping(inputs, "padding_mask")["attention_mask"].bool()
    both = real[:, :-1] & real[:, 1:]

    return torch.cat([both, torch.zeros_like(real[:, :1])], dim=1)


def last_token(f: Outputs, inputs: Inputs, /) -> Tensor:
    """The logits at each sequence's last real token, with left or right padding.

    Pass it as the `select` of `lk.predict` to predict the next token after each prompt.

    Args:
        f: The logits `[N, T, V]`.
        inputs: The inputs, a mapping with `attention_mask` `[N, T]`.

    Returns:
        The logits `[N, V]`.

    Raises:
        StructureError: `f` is not a tensor, `inputs` is not a mapping, or a row has no
            real token. The last check is skipped under `vmap`, because `lk.predict` has
            already run it on the whole batch.
    """

    if not isinstance(f, Tensor):
        raise lk.StructureError(f"last_token needs logits [N, T, V], got {type(f).__name__}")

    real = _mapping(inputs, "last_token")["attention_mask"].bool()

    # Skipped under vmap. `lk.predict` calls `select` on the whole batch first, so the
    # check has run by then.
    check_real_rows(real, "last_token")

    positions = torch.arange(real.shape[1], device=real.device)
    last = torch.where(real, positions, 0).amax(dim=1)
    index = last[:, None, None].expand(-1, 1, f.shape[-1])

    return f.gather(1, index).squeeze(1)


def _check_attention(attention: object, what: str) -> None:
    if attention in ("causal", "bidirectional", None):
        return

    hint = ""

    if attention == "encoder-decoder":
        hint = (
            "; for an encoder-decoder such as T5 or BART, wrap the model in a module of your "
            'own and pass attention=None (see the "Encoders and regression" quickstart)'
        )

    raise ValueError(
        f"{what} needs attention='causal', 'bidirectional' or None, got {attention!r}{hint}"
    )


def _sequence(model: nn.Module, attention: Attention, what: str) -> lk.core.ModelFn:
    """The `ModelFn` of `sequence_classification` and `sequence_regression`."""

    _check_attention(attention, what)
    call = lk.core.ModelFn.from_module(model)

    def forward(params: Params, inputs: Inputs) -> Outputs:
        x = _mapping(inputs, what)

        if attention == "bidirectional":
            mask = attention_mask_4d(x["attention_mask"], _dtype(model), attention="bidirectional")
            x = {**x, "attention_mask": mask}

        out = call(params, cast(Inputs, x))

        if isinstance(out, Tensor):
            return _logits(out, what)

        if not isinstance(out, ModelOutput) or "logits" not in out:
            raise lk.StructureError(
                f"{what} needs a model that returns a tensor or a transformers ModelOutput "
                f"with logits, got {type(out).__name__}"
            )

        return _logits(out["logits"], what)

    forward.__qualname__ = _qualname(what, attention)

    return lk.core.ModelFn(forward, model)


def _qualname(what: str, attention: Attention) -> str:
    """The forward's name, after the public wrapper and its `attention`.

    `lk.save` records the part before `.<locals>`, and `lk.load` refuses a model wrapped
    another way, naming the wrapper the fit used with this part followed by `(module)`.
    So a non-default `attention` reads as a `functools.partial`, which is valid code there.
    The default keeps the bare name, which files saved before `attention` existed hold.
    """

    if attention == "causal":
        return f"{what}.<locals>.forward"

    return f"partial({what}, attention={attention!r}).<locals>.forward"


def _logits(logits: object, what: str) -> Tensor:
    if not isinstance(logits, Tensor) or logits.ndim != 2:
        shape = tuple(logits.shape) if isinstance(logits, Tensor) else type(logits).__name__
        kind = "[N, K]" if what == "sequence_classification" else "[N, m]"

        raise lk.StructureError(
            f"{what} needs logits {kind}, got {shape}; a causal LM goes with CausalLM() and "
            f"answer_logits"
        )

    return logits


def _dtype(model: nn.Module) -> torch.dtype:
    """The dtype of the model's first floating-point parameter: that of its activations."""

    for p in model.parameters():
        if p.is_floating_point():
            return p.dtype

    return torch.get_default_dtype()


def _mapping(inputs: Inputs, what: str) -> Mapping[str, Any]:
    if not isinstance(inputs, Mapping):
        raise lk.StructureError(
            f"{what} needs inputs {{'input_ids', 'attention_mask'}}, got {type(inputs).__name__}"
        )

    return inputs
