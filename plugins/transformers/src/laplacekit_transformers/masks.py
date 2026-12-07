r"""Attention masks that work under `vmap`, for encoder and encoder-decoder models.

Given a 2-D padding mask `[N, L]`, `transformers` 5 builds the 4-D mask itself, and for
bidirectional attention it first checks whether every token is real, to skip the mask.
That check reads the data, so `torch.func.vmap` over the examples fails on it, and with it
every method that needs `vmap` (`DiagGGN()`, `DenseGGN()`, the exact linearized
predictive). A 4-D mask goes to the attention layers unchanged, so building it beforehand
avoids the check. `attention_mask_4d` builds it.
"""

from typing import Literal

import torch
from torch import Tensor

import laplacekit as lk
from laplacekit.core import is_transformed

__all__ = ["attention_mask_4d"]


def attention_mask_4d(
    attention_mask: Tensor,
    dtype: torch.dtype,
    /,
    *,
    attention: Literal["causal", "bidirectional"],
    queries: int | None = None,
) -> Tensor:
    r"""Turn a padding mask `[N, L]` into the additive mask `[N, 1, Q, L]` that attention adds.

    Pass the result as a model's `attention_mask`; `transformers` uses a 4-D mask as it is.
    For an encoder such as BERT or the encoder of T5:

    ```python
    mask = lk.transformers.attention_mask_4d(
        batch["attention_mask"], torch.float32, attention="bidirectional"
    )
    out = encoder(input_ids=batch["input_ids"], attention_mask=mask)
    ```

    Query $q$ may attend to key $k$ when key $k$ is a real token and, with
    `attention="causal"`, when $k \le q$. The entry is then 0, and otherwise the smallest
    number of `dtype`, so that the softmax gives it no weight. A query that may attend to no
    key has every entry at that minimum, and its weights then depend on the scores and the
    attention backend. With `attention="causal"` and left padding, the padding tokens before
    the first real one are such queries, so discard the outputs at padding positions.

    For a decoder's cross-attention over an encoder's `L` tokens, pass the decoder's
    length as `queries`, with `attention="bidirectional"`.

    `sequence_classification` and `sequence_regression` build this mask themselves when
    their `attention` is `"bidirectional"`. An encoder-decoder classifier such as T5 or BART
    goes in a module of your own that builds it, fitted with `attention=None`.

    Args:
        attention_mask: 1 (or true) at real tokens and 0 at padding, `[N, L]`.
        dtype: The dtype of the model's activations, usually that of its parameters.
        attention: `"causal"` for a decoder, where a token sees itself and the tokens
            before it, or `"bidirectional"` for an encoder, where it sees every real
            token.
        queries: The number of queries `Q`. `None` means `L`, as in self-attention.

    Returns:
        The mask `[N, 1, Q, L]` in `dtype`.

    Raises:
        StructureError: `attention_mask` is not 2-D, `queries` differs from `L` with
            `attention="causal"`, or a row has no real token. The last check is skipped
            under `vmap`; run the builder on the whole batch once to get it.
        ValueError: `attention` is neither `"causal"` nor `"bidirectional"`, or `dtype` is
            not a floating-point dtype.
    """

    if attention not in ("causal", "bidirectional"):
        raise ValueError(
            f"attention_mask_4d needs attention='causal' or 'bidirectional', got {attention!r}"
        )

    if not dtype.is_floating_point:
        raise ValueError(f"attention_mask_4d needs a floating-point dtype, got {dtype}")

    if attention_mask.ndim != 2:
        raise lk.StructureError(
            f"attention_mask_4d needs a padding mask [N, L], got {tuple(attention_mask.shape)}"
        )

    keys = attention_mask.shape[1]
    q = keys if queries is None else queries

    if attention == "causal" and q != keys:
        raise lk.StructureError(
            f"attention_mask_4d with attention='causal' needs as many queries as keys, got "
            f"queries={q} for {keys} keys"
        )

    real = attention_mask.bool()

    # A row without real tokens would attend to nothing.
    check_real_rows(real, "attention_mask_4d")

    keep = real[:, None, None, :].expand(-1, 1, q, keys)

    if attention == "causal":
        keep = keep & torch.ones(q, keys, dtype=torch.bool, device=real.device).tril()

    # `where`, not a product: it never reads the mask's values, so it works under vmap.
    zero = torch.zeros((), dtype=dtype, device=real.device)

    return torch.where(keep, zero, torch.finfo(dtype).min)


def check_real_rows(real: Tensor, what: str, /) -> None:
    """Raise `StructureError` when a row of the mask `[N, L]` has no real token.

    Under `vmap` the mask can't be read, and the check is skipped.
    """

    if is_transformed(real):
        return

    empty = (~real.any(dim=1)).nonzero().flatten().tolist()

    if empty:
        rows = ", ".join(str(i) for i in empty)
        noun = "row" if len(empty) == 1 else "rows"

        raise lk.StructureError(f"{what} needs a real token in every row; none in {noun} {rows}")
