"""Encoders (BERT), encoder-decoders (T5, BART) and sequence regression, on tiny random
models with LoRA adapters (no downloads).

The references are the models' own forwards with the 2-D mask, `jacrev` Jacobians and dense
matrices, never the plugin's helpers.
"""

import io
import re
import warnings
from collections.abc import Callable

import pytest
import torch
from laplacekit_transformers import (
    SequenceClassification,
    SequenceRegression,
    attention_mask_4d,
    laplace_lora,
    prepare_sequence_regression,
    sequence_classification,
    sequence_regression,
)
from peft import LoraConfig, get_peft_model
from torch import Tensor, nn
from torch.func import functional_call, jacrev, vmap
from transformers import (
    BartConfig,
    BartForSequenceClassification,
    BertConfig,
    BertForSequenceClassification,
    GPT2Config,
    GPT2ForSequenceClassification,
    T5Config,
    T5EncoderModel,
    T5ForSequenceClassification,
)
from transformers.modeling_outputs import SequenceClassifierOutput
from transformers.models.bart.modeling_bart import shift_tokens_right

import laplacekit as lk

VOCAB = 32
PAD = VOCAB - 1
EOS = VOCAB - 2
CLASSES = 3


def _peft(model: nn.Module, targets: list[str], head: list[str], **kwargs) -> nn.Module:
    lora = LoraConfig(
        r=2, target_modules=targets, modules_to_save=head, init_lora_weights=False, **kwargs
    )

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "`is_gradient_checkpointing`", FutureWarning)
        return get_peft_model(model, lora).to(torch.float64).eval()


def bert(labels: int = CLASSES, regression: bool = False) -> nn.Module:
    """BERT, hidden 8, 2 layers, 2 heads, eager attention; LoRA on query and value."""

    torch.manual_seed(0)
    config = BertConfig(
        vocab_size=VOCAB,
        hidden_size=8,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=16,
        max_position_embeddings=16,
        num_labels=labels,
        problem_type="regression" if regression else None,
        pad_token_id=PAD,
        attn_implementation="eager",
    )

    return _peft(BertForSequenceClassification(config), ["query", "value"], ["classifier"])


def t5(labels: int = CLASSES) -> nn.Module:
    """T5 encoder-decoder classifier, d_model 8, 1 layer each side, 2 heads, eager."""

    torch.manual_seed(0)
    config = T5Config(
        vocab_size=VOCAB,
        d_model=8,
        d_kv=4,
        d_ff=16,
        num_layers=1,
        num_decoder_layers=1,
        num_heads=2,
        dropout_rate=0.0,
        num_labels=labels,
        pad_token_id=PAD,
        eos_token_id=EOS,
        decoder_start_token_id=PAD,
        attn_implementation="eager",
    )

    return _peft(T5ForSequenceClassification(config), ["q", "v"], ["classification_head"])


def bart(labels: int = CLASSES) -> nn.Module:
    """BART encoder-decoder classifier, d_model 8, 1 layer each side, 2 heads, eager."""

    torch.manual_seed(0)
    config = BartConfig(
        vocab_size=VOCAB,
        d_model=8,
        encoder_layers=1,
        decoder_layers=1,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=16,
        decoder_ffn_dim=16,
        max_position_embeddings=16,
        dropout=0.0,
        num_labels=labels,
        pad_token_id=PAD,
        bos_token_id=0,
        eos_token_id=EOS,
        decoder_start_token_id=EOS,
        attn_implementation="eager",
    )

    return _peft(
        BartForSequenceClassification(config), ["q_proj", "v_proj"], ["classification_head"]
    )


def gpt2(labels: int = CLASSES, regression: bool = False) -> nn.Module:
    torch.manual_seed(0)
    config = GPT2Config(
        vocab_size=VOCAB,
        n_embd=8,
        n_layer=2,
        n_head=2,
        n_positions=16,
        num_labels=labels,
        problem_type="regression" if regression else None,
        pad_token_id=PAD,
        eos_token_id=PAD,
        bos_token_id=PAD,
        attn_implementation="eager",
    )

    return _peft(GPT2ForSequenceClassification(config), ["c_attn"], ["score"], fan_in_fan_out=True)


def _t5_shift(hf: nn.Module, input_ids: Tensor) -> Tensor:
    return hf._shift_right(input_ids)


def _bart_shift(hf: nn.Module, input_ids: Tensor) -> Tensor:
    return shift_tokens_right(input_ids, hf.config.pad_token_id, hf.config.decoder_start_token_id)


class EosPooled(nn.Module):
    """An encoder-decoder classifier as a user wraps it for `attention=None`: run the model's
    encoder-decoder with the 4-D mask, take the decoder's state at each row's last `<eos>`
    with a gather, and apply the model's `classification_head`. The model's own forward
    selects the `<eos>` states with a boolean index, which fails under vmap."""

    def __init__(self, model: nn.Module, shift: Callable[[nn.Module, Tensor], Tensor]) -> None:
        super().__init__()

        self.model = model
        self.shift = shift

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        hf = self.model.get_base_model()
        mask = attention_mask_4d(attention_mask, torch.float64, attention="bidirectional")
        hidden = hf.base_model(
            input_ids=input_ids,
            attention_mask=mask,
            decoder_input_ids=self.shift(hf, input_ids),
            use_cache=False,
        ).last_hidden_state

        positions = torch.arange(input_ids.shape[1])
        last = torch.where(input_ids == hf.config.eos_token_id, positions, -1).amax(dim=1)
        index = last[:, None, None].expand(-1, 1, hidden.shape[-1])

        return hf.classification_head(hidden.gather(1, index).squeeze(1))


def t5_pooled() -> nn.Module:
    return EosPooled(t5(), _t5_shift).eval()


def bart_pooled() -> nn.Module:
    return EosPooled(bart(), _bart_shift).eval()


def tokens(lengths: list[int], seed: int, targets: int | None = None) -> dict[str, Tensor]:
    """A right-padded batch; each sequence ends in one `<eos>`. `targets=m` gives float
    labels `[N, m]` (`[N]` for 0), otherwise class labels."""

    g = torch.Generator().manual_seed(seed)
    width = max(lengths)
    ids = torch.full((len(lengths), width), PAD)
    mask = torch.zeros(len(lengths), width, dtype=torch.long)

    for i, n in enumerate(lengths):
        ids[i, : n - 1] = torch.randint(1, EOS, (n - 1,), generator=g)
        ids[i, n - 1] = EOS
        mask[i, :n] = 1

    if targets is None:
        labels = torch.randint(0, CLASSES, (len(lengths),), generator=g)
    else:
        shape = (len(lengths),) if targets == 0 else (len(lengths), targets)
        labels = torch.randn(shape, generator=g, dtype=torch.float64)

    return {"input_ids": ids, "attention_mask": mask, "labels": labels}


def loader(targets: int | None = None) -> list[dict[str, Tensor]]:
    """Two batches, 9 sequences of 2 to 6 tokens."""

    return [tokens([5, 3, 6, 4, 2], 1, targets), tokens([4, 6, 2, 5], 2, targets)]


def inputs_of(raw: dict[str, Tensor]) -> dict[str, Tensor]:
    return {k: raw[k] for k in ("input_ids", "attention_mask")}


def trainable(model: nn.Module) -> dict[str, Tensor]:
    return {n: p.detach() for n, p in model.named_parameters() if p.requires_grad}


def jacobian(model: nn.Module, params: dict[str, Tensor], x: dict[str, Tensor]) -> Tensor:
    """J `[N, C, P]` of the model's own forward (2-D mask) over the trainable params."""

    def f(p: dict[str, Tensor]) -> Tensor:
        out = functional_call(model, p, args=(), kwargs=x)

        return out if isinstance(out, Tensor) else out.logits

    jac = jacrev(f)(params)
    n, c = f(params).shape

    return torch.cat([jac[k].reshape(n, c, -1) for k in params], dim=-1)


def flat_cov(post: lk.LaplacePosterior) -> Tensor:
    """The posterior covariance as a dense matrix, column by column."""

    names = list(post.mean)
    sizes = [post.mean[n].numel() for n in names]
    eye = torch.eye(sum(sizes), dtype=torch.float64)

    def unflat(v: Tensor) -> dict[str, Tensor]:
        parts = torch.split(v, sizes)
        return {n: t.reshape(post.mean[n].shape) for n, t in zip(names, parts, strict=True)}

    def flat(p: dict[str, Tensor]) -> Tensor:
        return torch.cat([p[n].reshape(-1) for n in names])

    return torch.stack([flat(post.cov_mv(unflat(e))) for e in eye])


def precision_diagonal(post: lk.LaplacePosterior) -> Tensor:
    """The precision's diagonal, flat in the order of `post.mean`.

    A block-diagonal precision gives one vector per module, its parameters in order.
    """

    diag = post.precision().diagonal()

    if isinstance(diag, Tensor):
        return diag

    offsets: dict[str, int] = {}
    parts = []

    for name, p in post.mean.items():
        block = name.rpartition(".")[0]
        start = offsets.get(block, 0)
        parts.append(diag[block].reshape(-1)[start : start + p.numel()])
        offsets[block] = start + p.numel()

    return torch.cat(parts)


def row(post: lk.LaplacePosterior, key: str) -> str:
    for line in str(post).splitlines():
        name, _, value = line.strip().partition(" = ")

        if name.strip() == key:
            return value

    raise KeyError(key)


# --- attention_mask_4d ----------------------------------------------------------------------


def _reference_mask(real: Tensor, causal: bool, queries: int, dtype: torch.dtype) -> Tensor:
    n, keys = real.shape
    out = torch.full((n, 1, queries, keys), torch.finfo(dtype).min, dtype=dtype)

    for i in range(n):
        for q in range(queries):
            for k in range(keys):
                if real[i, k] and (not causal or k <= q):
                    out[i, 0, q, k] = 0.0

    return out


@pytest.mark.parametrize("attention", ["bidirectional", "causal"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_mask_matches_the_loop(attention, dtype):
    real = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1], [1, 0, 0, 0]])

    mask = attention_mask_4d(real, dtype, attention=attention)
    ref = _reference_mask(real.bool(), attention == "causal", 4, dtype)

    assert mask.dtype == dtype
    assert torch.equal(mask, ref)


def test_mask_for_cross_attention_has_the_decoders_queries():
    real = torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.bool)

    mask = attention_mask_4d(real, torch.float64, attention="bidirectional", queries=5)

    assert torch.equal(mask, _reference_mask(real, False, 5, torch.float64))


def test_mask_works_under_vmap():
    real = torch.tensor([[1, 1, 0], [1, 1, 1], [1, 0, 0]])

    def one(m: Tensor) -> Tensor:
        return attention_mask_4d(m[None], torch.float64, attention="bidirectional")[0]

    assert torch.equal(
        vmap(one)(real), attention_mask_4d(real, torch.float64, attention="bidirectional")
    )


@pytest.mark.parametrize(
    ("mask", "kwargs", "error", "match"),
    [
        (torch.ones(2, 3, 3), {}, lk.StructureError, r"\[N, L\]"),
        (torch.tensor([[1, 1], [0, 0]]), {}, lk.StructureError, "none in row 1"),
        (torch.ones(2, 3), {"queries": 4, "attention": "causal"}, lk.StructureError, "queries=4"),
        (torch.ones(2, 3), {"attention": "encoder-decoder"}, ValueError, "attention="),
    ],
)
def test_mask_refuses(mask, kwargs, error, match):
    kwargs = {"attention": "bidirectional", **kwargs}

    with pytest.raises(error, match=match):
        attention_mask_4d(mask, torch.float64, **kwargs)


def test_mask_refuses_an_integer_dtype():
    with pytest.raises(ValueError, match="floating-point"):
        attention_mask_4d(torch.ones(2, 3), torch.long, attention="bidirectional")


@pytest.mark.parametrize("make", [bert, t5], ids=["bert", "t5"])
def test_the_4d_mask_gives_the_models_own_outputs(make):
    model = make()
    x = inputs_of(tokens([5, 3, 6], 3))
    mask = attention_mask_4d(x["attention_mask"], torch.float64, attention="bidirectional")

    torch.testing.assert_close(
        model(input_ids=x["input_ids"], attention_mask=mask).logits, model(**x).logits
    )


# --- the tasks -----------------------------------------------------------------------------


@pytest.mark.parametrize("task", [SequenceClassification, SequenceRegression])
def test_tasks_take_none_for_a_model_that_builds_its_own_mask(task):
    assert task(attention=None).attention is None


@pytest.mark.parametrize("attention", ["encoder", "encoder-decoder"])
@pytest.mark.parametrize("task", [SequenceClassification, SequenceRegression])
def test_tasks_refuse_an_unknown_attention(task, attention):
    expected = re.escape("needs attention='causal', 'bidirectional' or None")

    with pytest.raises(ValueError, match=expected):
        task(attention=attention)

    with pytest.raises(ValueError, match=expected):
        sequence_classification(bert(), attention=attention)

    with pytest.raises(ValueError, match=expected):
        sequence_regression(bert(), attention=attention)


@pytest.mark.parametrize("task", [SequenceClassification, SequenceRegression])
def test_encoder_decoder_attention_says_how_to_fit_an_encoder_decoder(task):
    """The refusal lists the values and points to a module of your own with attention=None."""

    with pytest.raises(ValueError) as info:
        task(attention="encoder-decoder")

    message = str(info.value)

    assert "attention='causal', 'bidirectional' or None" in message
    assert "module of your own" in message
    assert "attention=None" in message
    assert "Encoders and regression" in message
    assert "deprecat" not in message and "removed" not in message

    with pytest.raises(ValueError, match="module of your own"):
        sequence_classification(bert(), attention="encoder-decoder")


def test_an_unknown_attention_gets_no_encoder_decoder_clause():
    with pytest.raises(ValueError) as info:
        SequenceClassification(attention="encoder")

    assert "module of your own" not in str(info.value)


def test_regression_task_defaults():
    task = SequenceRegression()

    assert task.attention == "causal"
    assert isinstance(task.likelihood, lk.Gaussian) and task.likelihood.learned


# --- encoders --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("make", "attention"),
    [(bert, "bidirectional"), (gpt2, "causal")],
    ids=["bert", "gpt2"],
)
def test_wrapper_returns_the_models_own_logits(make, attention):
    model = make()
    x = inputs_of(tokens([5, 3, 6, 2], 4))
    fn = sequence_classification(model, attention=attention)

    assert fn.module is model
    torch.testing.assert_close(fn(trainable(model), x), model(**x).logits)


@pytest.mark.parametrize(
    ("make", "attention"),
    [(bert, "bidirectional"), (t5_pooled, None), (bart_pooled, None), (gpt2, "causal")],
    ids=["bert", "t5", "bart", "gpt2"],
)
def test_exact_linearized_predictive_equals_j_sigma_jt(make, attention):
    """DiagGGN() and the exact predictive both need vmap. The covariance of the outputs is
    J Sigma J^T, with J from jacrev on the model's own forward."""

    model = make()
    task = SequenceClassification(attention=attention)
    post = laplace_lora(model, loader(), task=task, hessian_approx=lk.DiagGGN(), hyper_tuner=None)
    x = inputs_of(tokens([5, 2, 6, 4], 5))

    assert post.caps.vmap
    assert row(post, "hessian_approx") == "DiagGGN()"

    j = jacobian(model, dict(post.mean), x)
    cov = j @ flat_cov(post) @ j.transpose(1, 2)
    out = lk.predict_outputs(post, x)

    assert lk.Linearized().resolve(post).n_samples == "exact"
    assert isinstance(out.cov, lk.core.PerInputCov)
    torch.testing.assert_close(out.cov.per_input(), cov)


@pytest.mark.parametrize(
    ("make", "attention"),
    [(bert, "bidirectional"), (t5_pooled, None)],
    ids=["bert", "t5"],
)
def test_diag_ggn_equals_the_dense_ggn_diagonal(make, attention):
    """The precision's diagonal is sum_n diag(J_n^T H_n J_n) plus the prior precision."""

    model = make()
    task = SequenceClassification(attention=attention)
    post = laplace_lora(model, loader(), task=task, hessian_approx=lk.DiagGGN(), hyper_tuner=None)
    params = dict(post.mean)
    ggn = torch.zeros(sum(p.numel() for p in params.values()), dtype=torch.float64)

    for raw in loader():
        x = inputs_of(raw)
        j = jacobian(model, params, x)
        out = model(**x)
        p = (out if isinstance(out, Tensor) else out.logits).softmax(-1)
        h = torch.diag_embed(p) - p[:, :, None] * p[:, None, :]
        ggn += torch.einsum("nca,ncd,nda->a", j, h, j)

    prior = post.prior.prior_precision

    torch.testing.assert_close(precision_diagonal(post), ggn + prior)


def test_bert_with_the_default_kfac_fits():
    post = laplace_lora(bert(), loader(), task=SequenceClassification(attention="bidirectional"))

    assert row(post, "hessian_approx") == "KFAC()"
    assert torch.isfinite(post.log_marglik())


@pytest.mark.parametrize("make", [bert, t5], ids=["bert", "t5"])
def test_causal_attention_on_a_bidirectional_model_names_the_option(make):
    with pytest.raises(lk.CapabilityError, match=r"attention='bidirectional'.*eager") as info:
        laplace_lora(make(), loader(), task=SequenceClassification(), hessian_approx=lk.DiagGGN())

    # An encoder-decoder goes in a module of your own.
    assert "attention_mask_4d" in str(info.value)
    assert "attention=None" in str(info.value)


@pytest.mark.parametrize("make", [t5, bart], ids=["t5", "bart"])
def test_bidirectional_attention_on_an_encoder_decoder_names_the_module(make):
    """T5's own forward selects the <eos> states in a way vmap can't follow, even with the
    4-D mask; the message points to a module of your own."""

    task = SequenceClassification(attention="bidirectional")

    with pytest.raises(lk.CapabilityError, match=r"module of your own.*attention=None"):
        laplace_lora(make(), loader(), task=task, hessian_approx=lk.DiagGGN())


def test_sdpa_names_eager_attention():
    """GPT-2 with SDPA and the 2-D mask has no vmap; the message names eager attention, not
    the attention option, which is right for GPT-2."""

    model = gpt2()
    model.get_base_model().set_attn_implementation("sdpa")
    task = SequenceClassification(attention="causal")

    with pytest.raises(lk.CapabilityError, match="attn_implementation='eager'"):
        laplace_lora(model, loader(), task=task, hessian_approx=lk.DiagGGN())


def test_a_model_that_vmaps_passes_the_check():
    """With the option set, the same request fits; nothing else is refused."""

    task = SequenceClassification(attention="bidirectional")
    post = laplace_lora(bert(), loader(), task=task, hessian_approx=lk.DiagGGN())

    assert post.caps.vmap


@pytest.mark.parametrize("make", [t5_pooled, bart_pooled], ids=["t5", "bart"])
def test_an_encoder_decoder_in_a_module_of_your_own_fits(make):
    """With `attention=None`, the module gives the model's own logits, and a method that
    needs vmap fits."""

    module = make()
    model = module.model
    x = inputs_of(tokens([5, 3, 6, 2], 4))
    fn = sequence_classification(module, attention=None)
    params = {f"model.{k}": v for k, v in trainable(model).items()}

    torch.testing.assert_close(fn(params, x), model(**x).logits)

    task = SequenceClassification(attention=None)
    post = laplace_lora(module, loader(), task=task, hessian_approx=lk.DiagGGN())

    assert post.caps.vmap
    assert any("classification_head" in n for n in post.mean)
    assert torch.isfinite(post.log_marglik())


@pytest.mark.parametrize("make", [t5_pooled, bart_pooled], ids=["t5", "bart"])
def test_an_encoder_decoder_in_a_module_of_your_own_fits_the_default_kfac(make):
    """The default hessian_approx finds the hooked layers under the module's `model.` prefix."""

    post = laplace_lora(make(), loader(), task=SequenceClassification(attention=None))

    assert row(post, "hessian_approx") == "KFAC()"
    assert any("classification_head" in n for n in post.mean)
    assert torch.isfinite(post.log_marglik())


def test_load_takes_the_wrapper_with_its_attention():
    model = bert()
    task = SequenceClassification(attention="bidirectional")
    post = laplace_lora(model, loader(), task=task, hyper_tuner=None)
    buf = io.BytesIO()
    lk.save(post, buf)

    loaded = lk.load(
        io.BytesIO(buf.getvalue()), sequence_classification(model, attention="bidirectional")
    )
    x = inputs_of(tokens([5, 2], 7))

    torch.testing.assert_close(lk.predict(loaded, x).probs, lk.predict(post, x).probs)

    fitted = re.escape("lk.load(f, partial(sequence_classification, attention='bidirectional')")

    with pytest.raises(lk.StructureError, match=fitted):
        lk.load(io.BytesIO(buf.getvalue()), sequence_classification(model))


def test_load_refuses_another_attention_than_the_default_fit():
    model = bert()
    post = laplace_lora(model, loader(), task=SequenceClassification(), hyper_tuner=None)
    buf = io.BytesIO()
    lk.save(post, buf)

    with pytest.raises(lk.StructureError, match=re.escape("lk.load(f, sequence_classification(")):
        lk.load(
            io.BytesIO(buf.getvalue()), sequence_classification(model, attention="bidirectional")
        )


class PooledEncoder(nn.Module):
    """A T5 encoder, averaged over the real tokens, then an MLP head: a custom module that
    builds its mask with `attention_mask_4d`.

    `plain=True` returns the outputs as a tensor rather than a `ModelOutput`, and
    `own_mask=False` passes the 2-D mask to the encoder instead, which fails under vmap.
    """

    def __init__(self, plain: bool = False, own_mask: bool = True) -> None:
        super().__init__()

        self.plain = plain
        self.own_mask = own_mask

        torch.manual_seed(0)
        config = T5Config(
            vocab_size=VOCAB,
            d_model=8,
            d_kv=4,
            d_ff=16,
            num_layers=1,
            num_heads=2,
            dropout_rate=0.0,
            pad_token_id=PAD,
            attn_implementation="eager",
        )
        self.encoder = T5EncoderModel(config)
        self.head = nn.Sequential(nn.Linear(8, 4), nn.ReLU(), nn.Linear(4, 1))

    def forward(
        self, input_ids: Tensor, attention_mask: Tensor
    ) -> Tensor | SequenceClassifierOutput:
        dtype = self.head[0].weight.dtype
        mask = (
            attention_mask_4d(attention_mask, dtype, attention="bidirectional")
            if self.own_mask
            else attention_mask
        )
        h = self.encoder(input_ids=input_ids, attention_mask=mask).last_hidden_state
        real = attention_mask[..., None].to(dtype)
        f = self.head((h * real).sum(1) / real.sum(1))

        return f if self.plain else SequenceClassifierOutput(logits=f)


def pooled(plain: bool = False, own_mask: bool = True) -> nn.Module:
    """A `PooledEncoder` in float64, with LoRA on the encoder and a trainable head."""

    model = PooledEncoder(plain, own_mask).to(torch.float64).eval()
    lora = LoraConfig(r=2, target_modules=["q", "v"], init_lora_weights=False)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "`is_gradient_checkpointing`", FutureWarning)
        model.encoder = get_peft_model(model.encoder, lora)

    for p in model.head.parameters():
        p.requires_grad_(True)

    return model.eval()


@pytest.mark.parametrize("plain", [False, True], ids=["model-output", "tensor"])
def test_a_custom_pooled_encoder_matches_the_exact_gp(plain):
    """The paper's surrogate in small: with the joint dense GGN, a fixed sigma and an
    isotropic prior, the predictive covariance is the GP's,
    J (J^T J / sigma^2 + lambda I)^{-1} J^T. The module builds its own mask
    (`attention=None`) and returns a `ModelOutput` or a plain tensor."""

    model = pooled(plain)
    sigma = 0.5
    task = SequenceRegression(attention=None, likelihood=lk.Gaussian(sigma=sigma))
    post = laplace_lora(
        model,
        loader(targets=1),
        task=task,
        hessian_approx=lk.DenseGGN(joint=True),
        prior=lk.priors.Isotropic(),
        hyper_tuner=None,
    )

    params = dict(post.mean)
    j_train = torch.cat([jacobian(model, params, inputs_of(raw))[:, 0] for raw in loader(1)])
    lam = post.prior.prior_precision
    precision = j_train.T @ j_train / sigma**2 + lam * torch.eye(j_train.shape[1])

    x = inputs_of(tokens([5, 2, 6], 8))
    j = jacobian(model, params, x)[:, 0]
    out = lk.predict_outputs(post, x)

    torch.testing.assert_close(flat_cov(post), torch.linalg.inv(precision))
    torch.testing.assert_close(
        out.cov.per_input()[:, 0, 0], torch.diagonal(j @ torch.linalg.solve(precision, j.T))
    )


# --- regression --------------------------------------------------------------------------------


def test_prepare_sequence_regression_makes_targets_2d():
    one = prepare_sequence_regression(tokens([3, 2], 1, targets=0), torch.Generator())
    two = prepare_sequence_regression(tokens([3, 2], 1, targets=2), torch.Generator())

    assert one.targets.shape == (2, 1)
    assert two.targets.shape == (2, 2)
    assert set(one.inputs) == {"input_ids", "attention_mask"}


@pytest.mark.parametrize(
    ("labels", "match"),
    [(torch.tensor([0, 1]), "float labels"), (torch.zeros(2, 1, 1), r"\[N\] or \[N, m\]")],
)
def test_prepare_sequence_regression_refuses(labels, match):
    raw = {**tokens([3, 2], 1), "labels": labels}

    with pytest.raises(lk.StructureError, match=match):
        prepare_sequence_regression(raw, torch.Generator())

    del raw["labels"]

    with pytest.raises(lk.StructureError, match="labels"):
        prepare_sequence_regression(raw, torch.Generator())


@pytest.mark.parametrize(
    ("make", "attention"),
    [(bert, "bidirectional"), (gpt2, "causal")],
    ids=["bert", "gpt2"],
)
def test_regression_fits_and_tunes_sigma(make, attention):
    model = make(labels=2, regression=True)
    task = SequenceRegression(attention=attention)
    post = laplace_lora(model, loader(targets=2), task=task)

    assert row(post, "hessian_approx") == "KFAC()"
    assert isinstance(post.likelihood, lk.Gaussian)
    assert post.likelihood.sigma.numel() == 1
    assert not torch.isclose(post.likelihood.sigma, torch.tensor(1.0, dtype=torch.float64))

    x = inputs_of(tokens([5, 2], 9))
    fn = sequence_regression(model, attention=attention)

    torch.testing.assert_close(fn(trainable(model), x), model(**x).logits)
    assert lk.predict_outputs(post, x).mean.shape == (2, 2)


@pytest.mark.parametrize(
    ("make", "attention"),
    [(bert, "bidirectional"), (gpt2, "causal")],
    ids=["bert", "gpt2"],
)
def test_regression_diag_ggn_equals_the_dense_one(make, attention):
    """Gaussian noise: H = I / sigma^2, so the precision's diagonal is
    sum_n diag(J_n^T J_n) / sigma^2 plus the prior precision."""

    model = make(labels=2, regression=True)
    sigma = 0.5
    task = SequenceRegression(attention=attention, likelihood=lk.Gaussian(sigma=sigma))
    post = laplace_lora(
        model, loader(targets=2), task=task, hessian_approx=lk.DiagGGN(), hyper_tuner=None
    )
    params = dict(post.mean)
    j = torch.cat([jacobian(model, params, inputs_of(raw)) for raw in loader(2)])
    ggn = torch.einsum("nca,nca->a", j, j) / sigma**2

    assert float(post.likelihood.sigma) == sigma
    torch.testing.assert_close(precision_diagonal(post), ggn + post.prior.prior_precision)


def test_regression_with_a_fixed_sigma_tunes_only_the_prior():
    task = SequenceRegression(attention="bidirectional", likelihood=lk.Gaussian(sigma=0.3))
    post = laplace_lora(bert(labels=1, regression=True), loader(targets=0), task=task)

    assert float(post.likelihood.sigma) == pytest.approx(0.3)


@pytest.mark.parametrize(
    ("targets", "labels", "match"),
    [(1, 2, r"labels shaped like the outputs \(5, 2\), got \(5, 1\)"), (2, 1, r"\(5, 2\)")],
)
def test_regression_refuses_labels_unlike_the_outputs(targets, labels, match):
    model = bert(labels=labels, regression=True)
    task = SequenceRegression(attention="bidirectional")

    with pytest.raises(lk.StructureError, match=match):
        laplace_lora(model, loader(targets=targets), task=task)


def test_regression_refuses_labels_in_another_dtype():
    model = bert(labels=1, regression=True).to(torch.float32)
    task = SequenceRegression(attention="bidirectional")

    with pytest.raises(lk.StructureError, match="float32.*float64"):
        laplace_lora(model, loader(targets=1), task=task)


# --- attention=None: a model that builds its own mask ------------------------------------------


def test_none_passes_the_2d_mask_and_takes_a_tensor_output():
    model = pooled(plain=True)
    x = inputs_of(tokens([5, 3, 6, 2], 4))
    fn = sequence_regression(model, attention=None)

    torch.testing.assert_close(fn(trainable(model), x), model(**x))


def test_none_refuses_an_output_that_is_neither_a_tensor_nor_logits():
    class Pair(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(()))

        def forward(self, input_ids: Tensor, attention_mask: Tensor) -> tuple[Tensor, Tensor]:
            f = self.w * input_ids.double()[:, :1]
            return f, f

    with pytest.raises(lk.StructureError, match="tensor or a transformers ModelOutput"):
        sequence_regression(Pair(), attention=None)({}, inputs_of(tokens([3, 2], 1)))


def test_none_with_its_own_4d_mask_fits_diag_ggn():
    post = laplace_lora(
        pooled(plain=True),
        loader(targets=1),
        task=SequenceRegression(attention=None),
        hessian_approx=lk.DiagGGN(),
        hyper_tuner=None,
    )

    assert torch.isfinite(precision_diagonal(post)).all()


def test_none_without_a_4d_mask_names_the_builder():
    task = SequenceRegression(attention=None)

    with pytest.raises(lk.CapabilityError, match=r"attention=None.*attention_mask_4d"):
        laplace_lora(
            pooled(plain=True, own_mask=False),
            loader(targets=1),
            task=task,
            hessian_approx=lk.DiagGGN(),
        )


def test_load_refuses_the_default_attention_for_a_none_fit():
    model = pooled(plain=True)
    task = SequenceRegression(attention=None)
    post = laplace_lora(model, loader(targets=1), task=task, hyper_tuner=None)
    buf = io.BytesIO()
    lk.save(post, buf)

    loaded = lk.load(io.BytesIO(buf.getvalue()), sequence_regression(model, attention=None))
    x = inputs_of(tokens([5, 2], 7))
    torch.testing.assert_close(lk.predict(loaded, x).mean, lk.predict(post, x).mean)

    with pytest.raises(lk.StructureError, match=re.escape("attention=None)(module)")):
        lk.load(io.BytesIO(buf.getvalue()), sequence_regression(model))
