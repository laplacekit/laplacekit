# %% [markdown]
# ---
# title: Encoders and regression
# jupyter: python3
# ---
#
# [Language models](llm.py) puts a Laplace approximation on a decoder that classifies.
# Here we do the same for an encoder (BERT) that regresses and an encoder-decoder (T5) that classifies.
# Both models are tiny and random, and we train their LoRA adapters on this page in a few seconds, so nothing is downloaded.
#
# ::: {.callout-note title="Plugin"}
# This page uses the [`laplacekit-transformers`](https://github.com/laplacekit/laplacekit/tree/main/plugins/transformers) plugin.
# Install it with:
#
# ```bash
# pip install "laplacekit[transformers]" peft
# ```
# :::
#
# ::: {.callout-tip title="Import error with `torchvision::nms` or `BloomPreTrainedModel`?" collapse="true"}
# ```bash
# pip install --force-reinstall --no-deps $(python -c 'import importlib.metadata as m, torch; print("torchvision==" + m.version("torchvision").split("+")[0], "--index-url https://download.pytorch.org/whl/" + (torch.__version__.partition("+")[2] or "cpu"))')
# ```
# :::
#
# Each sequence is 3 to 10 digits.
# The regression target is their mean, and the class is whether the mean is above 5.
# Token 10 is BERT's `[CLS]`, which goes first, and T5's `<eos>`, which goes last.
# After training, we predict on digits or lengths that the training data never had.

# %%
import warnings

import torch
import transformers
from peft import LoraConfig, get_peft_model
from transformers import (
    BertConfig,
    BertForSequenceClassification,
    T5Config,
    T5ForSequenceClassification,
)

import laplacekit as lk

transformers.logging.set_verbosity_error()
warnings.filterwarnings("ignore", category=FutureWarning)

torch.set_default_dtype(torch.float64)
PAD, SPECIAL = 0, 10


def digits(n, lengths, special_first, seed, values=range(1, 10)):
    """`n` padded sequences of digits from `values`, lengths from `lengths`."""

    g = torch.Generator().manual_seed(seed)
    width = max(lengths) + 1
    ids = torch.full((n, width), PAD)
    mask = torch.zeros(n, width, dtype=torch.long)
    means = torch.empty(n)

    for i in range(n):
        k = lengths[torch.randint(len(lengths), (1,), generator=g)]
        d = torch.tensor(values)[torch.randint(len(values), (k,), generator=g)]
        ids[i, : k + 1] = torch.cat([d, torch.tensor([SPECIAL])]).roll(
            int(special_first)
        )
        mask[i, : k + 1] = 1
        means[i] = d.double().mean()

    return {"input_ids": ids, "attention_mask": mask}, means


def train(model, x, labels, steps=600):
    """Adam on the adapters and the head, in batches of 64."""

    g = torch.Generator().manual_seed(0)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(trainable, lr=3e-3)
    model.train()

    for _ in range(steps):
        i = torch.randint(len(labels), (64,), generator=g)
        batch = {k: v[i] for k, v in x.items()}
        loss = model(**batch, labels=labels[i]).loss
        opt.zero_grad()
        loss.backward()
        opt.step()

    return model.eval()


def batches(x, labels):
    return [
        {
            **{k: v[i : i + 64] for k, v in x.items()},
            "labels": labels[i : i + 64],
        }
        for i in range(0, len(labels), 64)
    ]


TRAIN = list(range(3, 11))

# %% [markdown]
# ## Regression with BERT
#
# A regressor in `transformers` is a sequence classifier with `num_labels=1` and `problem_type="regression"`.
# We put LoRA adapters on its attention and feed-forward layers, and train them with the head.
# The training digits are 1 to 6 only.

# %%
SEEN = range(1, 7)
x, means = digits(512, TRAIN, special_first=True, seed=0, values=SEEN)
y = (means - 3.5) / 1.5

torch.manual_seed(0)
config = BertConfig(
    vocab_size=11,
    hidden_size=32,
    num_hidden_layers=2,
    num_attention_heads=2,
    intermediate_size=64,
    max_position_embeddings=32,
    num_labels=1,
    problem_type="regression",
    pad_token_id=PAD,
    attn_implementation="eager",
)
lora = LoraConfig(
    r=8,
    target_modules=["query", "value", "dense"],
    modules_to_save=["classifier"],
)
bert = train(get_peft_model(BertForSequenceClassification(config), lora), x, y)

# %% [markdown]
# `SequenceRegression` fits a Gaussian likelihood and learns its $\sigma$ together with the prior.
# `attention="bidirectional"` says that every token sees every other one, as in BERT.

# %%
task = lk.transformers.SequenceRegression(attention="bidirectional")
post = lk.transformers.laplace_lora(bert, batches(x, y), task=task)
print("sigma:", round(float(post.likelihood.sigma), 3))

# %% [markdown]
# We predict on 200 sequences of the digits 1 to 6, and on 200 of the digits 7 to 9, which the model has never seen.

# %%
for name, values in [("digits 1 to 6", SEEN), ("digits 7 to 9", range(7, 10))]:
    x_test, m = digits(200, TRAIN, special_first=True, seed=1, values=values)
    pred = lk.predict(post, x_test)
    error = (pred.mean.squeeze(-1) - (m - 3.5) / 1.5).abs().mean()
    std = pred.stddev.mean()
    print(f"{name}: mean error {error:.3f}  predictive std {std:.3f}")

# %% [markdown]
# On the digits it was trained on, the predictive standard deviation is a little above $\sigma$.
# On 7 to 9, the predictions are far off, and the predictive standard deviation is several times larger.
# It still falls short of the error: the posterior is on the adapters and the head, and the embeddings of 7, 8 and 9 were never trained.
#
# The `attention` option doesn't change the model's outputs.
# With `"bidirectional"`, the plugin builds BERT's 4-D attention mask itself, because the one `transformers` builds from the 2-D padding mask fails under `torch.func.vmap`.
# The default `KFAC()` doesn't need `vmap`, but methods such as `DiagGGN()` and `DenseGGN()` do.
# Without the option, `laplace_lora` refuses them before the fit and says what to pass:

# %%
try:
    lk.transformers.laplace_lora(
        bert,
        batches(x, y),
        task=lk.transformers.SequenceRegression(),
        hessian_approx=lk.DiagGGN(),
    )
except lk.CapabilityError as e:
    print(e)

# %% [markdown]
# ## Classification with T5
#
# T5 classifies from its decoder's state at the last `<eos>`.
# Its own forward finds that state with a boolean index and builds its mask from the 2-D one, and `vmap` can follow neither.
# The default `KFAC()` fit doesn't need `vmap`, but the exact linearized predictive of `lk.predict` does.
# So after training, we wrap T5 in a small module that builds the 4-D mask and takes the state with a gather instead.
# We train it on the digits 1 to 9, with the class whether the mean is above 5.

# %%
x, means = digits(512, TRAIN, special_first=False, seed=0)
labels = (means > 5).long()

torch.manual_seed(0)
config = T5Config(
    vocab_size=11,
    d_model=32,
    d_kv=16,
    d_ff=64,
    num_layers=2,
    num_decoder_layers=1,
    num_heads=2,
    dropout_rate=0.0,
    num_labels=2,
    pad_token_id=PAD,
    eos_token_id=SPECIAL,
    decoder_start_token_id=PAD,
    attn_implementation="eager",
)
lora = LoraConfig(
    r=8,
    target_modules=["q", "v", "o", "wi", "wo"],
    modules_to_save=["classification_head"],
)
t5 = train(get_peft_model(T5ForSequenceClassification(config), lora), x, labels)

# %% [markdown]
# The module runs T5's encoder-decoder on the 4-D mask of `attention_mask_4d`, with the decoder reading the inputs shifted right, as in T5's own forward.
# It then gathers the decoder's state at each sequence's last `<eos>` and applies T5's classification head.
# The logits are the same as T5's own.


# %%
class EosPooled(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        hf = self.model.get_base_model()
        dtype = next(hf.parameters()).dtype
        mask = lk.transformers.attention_mask_4d(
            attention_mask, dtype, attention="bidirectional"
        )
        h = hf.transformer(
            input_ids=input_ids,
            attention_mask=mask,
            decoder_input_ids=hf._shift_right(input_ids),
            use_cache=False,
        ).last_hidden_state

        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        eos = input_ids == hf.config.eos_token_id
        last = torch.where(eos, positions, -1).amax(dim=1)
        index = last[:, None, None].expand(-1, 1, h.shape[-1])

        return hf.classification_head(h.gather(1, index).squeeze(1))


# %% [markdown]
# Our module builds its own mask, so we pass `attention=None`, and the plugin hands it the 2-D one unchanged.

# %%
task = lk.transformers.SequenceClassification(attention=None)
post = lk.transformers.laplace_lora(
    EosPooled(t5).eval(), batches(x, labels), task=task
)

# %% [markdown]
# We compare the MAP and the Laplace predictive on 300 sequences of the training lengths, and on 300 of 20 to 28 digits.

# %%
for name, lens in [
    ("3 to 10 digits", TRAIN),
    ("20 to 28 digits", list(range(20, 29))),
]:
    x_test, m = digits(300, lens, special_first=False, seed=1)
    y_test = (m > 5).long()

    with torch.no_grad():
        p_map = t5(**x_test).logits.softmax(-1)

    p_lap = lk.predict(post, x_test).probs
    print(name)

    for method, p in [("MAP", p_map), ("Laplace", p_lap)]:
        acc = (p.argmax(-1) == y_test).double().mean()
        conf = p.max(-1).values.mean()
        nll = -p[torch.arange(300), y_test].log().mean()
        print(
            f"  {method:<8} accuracy {acc:.3f}",
            f"confidence {conf:.3f}  NLL {nll:.3f}",
            sep="  ",
        )

# %% [markdown]
# Both predict the same classes.
# The MAP's average confidence is well above its accuracy.
# The Laplace predictive is less confident, more so on the long sequences, and its NLL is lower on both sets.
#
# The default, `attention="causal"`, is for decoders such as GPT-2 or Llama.
#
# ::: {.callout-tip title="Your own model"}
# Any model of your own works the same way as `EosPooled`, say a T5 encoder with a pooling head.
# It builds its mask with [`lk.transformers.attention_mask_4d`](../reference/laplacekit_transformers.qmd) in its `forward`, returns the outputs as a tensor, `[N, K]` or `[N, m]`, and goes with `attention=None`, as in `SequenceRegression(attention=None)`.
# :::
#
# ::: {.callout-note collapse="true" title="The math"}
# Let $\theta$ be the LoRA adapters and the head, and $\theta_*$ their trained values.
# The Laplace approximation is $\mathcal{N}(\theta \mid \theta_*, \Sigma)$ with $\Sigma^{-1} = \lambda I + N G$, where $G$ is a KFAC approximation of the GGN, averaged over the $N = 512$ sequences.
# Linearizing the model around $\theta_*$, the regressor's predictive is
#
# $$
#   p(y \mid x, \mathcal{D}) \approx \mathcal{N}\big(y \mid f_{\theta_*}(x), \; J(x) \Sigma J(x)^\top + \sigma^2\big) ,
# $$
#
# with $J(x)$ the Jacobian of the output with respect to $\theta$.
# For the classifier, $f(x)$ are the two logits, and the probit approximation turns their Gaussian into class probabilities.
# $\lambda$ and $\sigma$ maximize the marginal likelihood.
# :::
