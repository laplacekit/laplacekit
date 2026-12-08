# %% [markdown]
# ---
# title: Semantic segmentation
# jupyter: python3
# ---
#
# ::: {.callout-tip title="In short"}
# ```{.python}
# # Fit
# prepare = lk.transformers.prepare_semantic_segmentation(model)
# data = lk.data.from_loader([raw], prepare=prepare, n_data=n_train)
# lik = lk.Categorical(class_dim=1, ignore_index=255)
# posterior = lk.laplace(lk.transformers.semantic_segmentation(model), data, lik)
#
# # Per-pixel uncertainty maps
# x = processor(images, return_tensors="pt")
# h = lk.predictive.entropies(lik, lk.sample_outputs(posterior, x, 32))
# ```
# :::
#
# On this page, we put a Laplace approximation on the last layer of a published segmentation model, and look at its epistemic uncertainty, pixel by pixel.
# The model is SegFormer-B0 (Xie et al., 2021)[^xie2021], fine-tuned on the 150 classes of ADE20K (Zhou et al., 2017)[^zhou2017].
# We blur one region of an image, and check that the uncertainty rises in that region and nowhere else.
# At the end, we do the same for SlimSAM, a model the plugin has no wrapper for.
# Nothing on this page is trained.
#
# For an image $x$, SegFormer returns logits $f_\theta(x)_i \in \mathbb{R}^{C}$ at every position $i$ of a $128 \times 128$ grid, with $C = 150$.
# We take $\theta$ to be the weights of the last layer, a $1 \times 1$ convolution, and keep the rest of the network fixed.
# The Laplace approximation is
#
# $$
#   p(\theta \mid \mathcal{D}) \approx \mathcal{N}(\theta \mid \theta_*, \Sigma) , \qquad \Sigma^{-1} = \lambda I + N G ,
# $$
#
# with $\theta_*$ the published weights, $\lambda$ the prior precision, $N$ the number of training images, and $G$ the Fisher of that layer in Kronecker-factored form (KFAC), averaged over the images.
# The logits are linear in $\theta$, so we can draw them from the posterior: $f^{(1)}, \dots, f^{(S)}$.
# At pixel $i$, each draw gives class probabilities $p_s = \mathrm{softmax}(f^{(s)}_i)$.
# The epistemic uncertainty at the pixel is how much the draws disagree, which we measure by the mutual information between the label and $\theta$:
#
# $$
#   \mathbb{I}_i = \mathbb{H}\Big[\frac{1}{S} \sum_{s=1}^S p_s\Big] - \frac{1}{S} \sum_{s=1}^S \mathbb{H}[p_s] .
# $$
#
# It is zero when all draws give the same probabilities, and grows as they differ.
# We expect it to grow where an image moves away from the data the model was trained on.

# %%
import warnings

import huggingface_hub
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import transformers
from huggingface_hub import hf_hub_download
from matplotlib.patches import Rectangle
from PIL import Image, ImageFilter
from transformers import (
    AutoImageProcessor,
    SamModel,
    SamProcessor,
    SegformerForSemanticSegmentation,
)

import laplacekit as lk

transformers.logging.set_verbosity_error()
transformers.utils.logging.disable_progress_bar()
huggingface_hub.logging.set_verbosity_error()
# The deprecation notices of transformers
warnings.filterwarnings("ignore", category=FutureWarning)
_ = torch.manual_seed(0)
plt.rcParams["figure.dpi"] = 64  # photos make large PNGs at the default

# %% [markdown]
# ## Model and data
#
# The model is `nvidia/segformer-b0-finetuned-ade-512-512` on the Hugging Face Hub, pinned to one revision.
# Its image processor resizes every image to $512 \times 512$ and normalizes it.
#
# ::: {.callout-note}
# ADE20K's label maps count the classes from 1, and use 0 for the pixels outside the 150 classes.
# With `do_reduce_labels=True`, the processor subtracts one from every label and sends the 0s to 255, which the likelihood then leaves out.
# We also put the model in evaluation mode, since SegFormer's decode head has batch norm.
# :::

# %%
NAME = "nvidia/segformer-b0-finetuned-ade-512-512"
REV = "489d5cd81a0b59fab9b7ea758d3548ebe99677da"

processor = AutoImageProcessor.from_pretrained(
    NAME, revision=REV, do_reduce_labels=True
)
model = SegformerForSemanticSegmentation.from_pretrained(NAME, revision=REV)
_ = model.eval()

# %% [markdown]
# The images are the two ADE20K validation images in `hf-internal-testing/fixtures_ade20k`, a house and a castle, with their label maps.

# %%
DATA = "hf-internal-testing/fixtures_ade20k"
DATA_REV = "850d349e5038f291284e7999fcacbedc0922534b"


def ade(name):
    return hf_hub_download(DATA, name, repo_type="dataset", revision=DATA_REV)


images = [
    Image.open(ade(f"ADE_val_0000000{i}.jpg")).convert("RGB") for i in (1, 2)
]
label_maps = [Image.open(ade(f"ADE_val_0000000{i}.png")) for i in (1, 2)]

# %% [markdown]
# ## Fitting the last layer
#
# `lk.transformers.semantic_segmentation` wraps the model so that it returns its logits, `[N, C, h, w]`.
# `lk.transformers.prepare_semantic_segmentation` turns a processor batch into inputs and targets, and resizes the labels to the logits' $128 \times 128$.
# The likelihood is categorical over axis 1 of the logits, and ignores the label 255.
#
# We fit on the castle alone.
# Since $G$ is an average over images, one image gives an estimate of it, and `n_data=20210`, the size of ADE20K's training set, sets $N$ so that the marginal likelihood sees the right amount of data.
# By default, `lk.laplace` fits the last layer and tunes $\lambda$ by the marginal likelihood.

# %%
fn = lk.transformers.semantic_segmentation(model)
prepare = lk.transformers.prepare_semantic_segmentation(model)
lik = lk.Categorical(class_dim=1, ignore_index=255)

raw = processor(images[1], segmentation_maps=label_maps[1], return_tensors="pt")
data = lk.data.from_loader([raw], prepare=prepare, n_data=20210)
generator = torch.Generator().manual_seed(0)
posterior = lk.laplace(fn, data, lik, generator=generator)
print(posterior)

# %% [markdown]
# The subset is `decode_head.classifier`, and the curvature is KFAC with the Monte Carlo Fisher.
# One image has about 2.5 million logits, too many for the exact GGN, so the Fisher draws labels from the model.
#
# ::: {.callout-note}
# The void pixels, labelled 255, are left out of both Kronecker factors.
# KFAC can do this because the classifier runs on the same $128 \times 128$ grid as the logits, so each void logit marks the classifier input it came from.
# :::
#
# ## Uncertainty maps
#
# ### Epistemic uncertainty
#
# To move part of an image away from the training data, we blur one box of it with a Gaussian of radius 12 pixels, in the spirit of ImageNet-C (Hendrycks & Dietterich, 2019)[^hendrycks2019].
# The rest of the image stays as it is.
# For each image, `lk.sample_outputs` draws 32 sets of logits, `[S, N, C, h, w]`, and `lk.predictive.entropies` computes $\mathbb{I}_i$ from them as `.epistemic`, `[N, h, w]`.
# `F.interpolate` brings the maps to the image's size for the plot.


# %%
# The blurred box of each image, as fractions of its width and height
BOXES = [(0.35, 0.35, 0.65, 0.70), (0.08, 0.30, 0.38, 0.75)]


def pixels(image, box):
    """A box in fractions as pixels: left, top, right, bottom."""

    w, h = image.size

    return tuple(int(f * s) for f, s in zip(box, (w, h, w, h), strict=True))


def blur(image, box):
    """The image with one box blurred."""

    out = image.copy()
    out.paste(image.crop(box).filter(ImageFilter.GaussianBlur(12)), box[:2])

    return out


def upsample(t, image):
    """Bilinear upsampling of a `[1, h, w]` map to the image's size."""

    return F.interpolate(t[None], size=image.size[::-1], mode="bilinear")[0, 0]


def uncertainty(image):
    """The total, aleatoric and epistemic maps, at the image's size."""

    # 32 draws of the logits, [S, 1, C, h, w]
    x = processor(image, return_tensors="pt")
    generator = torch.Generator().manual_seed(0)
    f = lk.sample_outputs(posterior, x, 32, generator=generator)

    h = lk.predictive.entropies(lik, f)
    maps = (h.total, h.aleatoric, h.epistemic)

    return [upsample(m, image).detach().numpy() for m in maps]


rows = []

for image, box in zip(images, BOXES, strict=True):
    box = pixels(image, box)
    blurred = blur(image, box)
    rows.append((image, blurred, box, uncertainty(image), uncertainty(blurred)))

# %% [markdown]
# Each row of the figure is one image, the house and the castle.
# The columns are the clean image, its epistemic map, the image with the white box blurred, and its epistemic map.
# All four maps share one colour scale.


# %%
def clean_axes(axes):
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])

        for side in ax.spines.values():
            side.set_visible(False)


def outline(ax, box):
    """Draw a box, left, top, right, bottom in pixels, in white."""

    left, top, right, bottom = box
    ax.add_patch(
        Rectangle(
            (left, top),
            right - left,
            bottom - top,
            fill=False,
            edgecolor="white",
            linewidth=2,
        )
    )


top = max(float(maps[2].max()) for row in rows for maps in row[3:])
fig, axes = plt.subplots(2, 4, figsize=(12, 4.8), layout="constrained")

for ax, label, (image, blurred, box, before, after) in zip(
    axes, ["house", "castle"], rows, strict=True
):
    ax[0].imshow(image)
    ax[0].set_ylabel(label)
    ax[1].imshow(before[2], cmap="viridis", vmin=0, vmax=top)

    ax[2].imshow(blurred)
    outline(ax[2], box)
    im = ax[3].imshow(after[2], cmap="viridis", vmin=0, vmax=top)

fig.colorbar(
    im, ax=axes, location="bottom", shrink=0.4, label="epistemic (nats)"
)

titles = ["clean", "epistemic", "box blurred", "epistemic"]

for ax, title in zip(axes[0], titles, strict=True):
    ax.set_title(title)

clean_axes(axes)
plt.show()

# %% [markdown]
# On the clean images, the epistemic map is brightest on small details, such as the chimneys, and on the ground in front of the buildings.
# With the castle's box blurred, the map brightens inside the box and stays as it was outside it, so the box holds the brightest pixels of the map.
# The house's box doesn't stand out like this: it stays about as bright as the wall around it.
#
# ### Aleatoric and epistemic
#
# **laplacekit** can also split the uncertainty into two kinds (Kendall & Gal, 2017)[^kendall2017].
# The entropy of the mean prediction, the total uncertainty, is the epistemic part plus the mean entropy of the draws, the aleatoric part (Depeweg et al., 2018)[^depeweg2018]:
#
# $$
#   \underbrace{\mathbb{H}\Big[\frac{1}{S} \sum_{s=1}^S p_s\Big]}_{\text{total}} = \underbrace{\frac{1}{S} \sum_{s=1}^S \mathbb{H}[p_s]}_{\text{aleatoric}} + \underbrace{\mathbb{I}_i}_{\text{epistemic}} .
# $$
#
# The aleatoric part is what the pixel itself leaves open, e.g., on the border between two classes, and more data would not remove it.
# `lk.predictive.entropies` returns all three, as `.total`, `.aleatoric` and `.epistemic`.
# Here they are for the castle with its box blurred.
# The total and aleatoric maps share a colour scale; the epistemic map has its own.

# %%
_, blurred, box, _, (total, aleatoric, epistemic) = rows[1]
fig, axes = plt.subplots(1, 4, figsize=(12, 2.9), layout="constrained")

axes[0].imshow(blurred)
outline(axes[0], box)

for ax, m in zip(axes[1:3], (total, aleatoric), strict=True):
    im = ax.imshow(m, cmap="viridis", vmin=0, vmax=float(total.max()))

im_epi = axes[3].imshow(epistemic, cmap="viridis", vmin=0)

fig.colorbar(
    im, ax=axes[1:3].tolist(), location="bottom", shrink=0.8, label="nats"
)
fig.colorbar(im_epi, ax=axes[3], location="bottom", label="nats")

titles = ["input", "total", "aleatoric", "epistemic"]

for ax, title in zip(axes, titles, strict=True):
    ax.set_title(title)

clean_axes(axes)
plt.show()

# %% [markdown]
# The aleatoric map is bright along the borders between classes and in the dark foreground, and the blurred box barely shows in it.
# The epistemic map is brightest in the box, and the total map is bright there because of it.
#
# ### A noise head
#
# The aleatoric part above comes from the softmax of each draw.
# Kendall & Gal (2017)[^kendall2017] model it directly instead: a second head predicts a variance $\sigma^2$ for every pixel and class, and the logits become $\mu + \sigma \varepsilon$, with Gaussian noise $\varepsilon$.
# `lk.heteroscedastic` has this as `NoisyHead` and `NoisyCategorical`.
# We don't run it on this page: the noise head needs training on a real training set, and we have two images.
# Here is how it would go.
#
# `NoisyHead` keeps SegFormer's published classifier as the mean head, and adds a new $1 \times 1$ convolution for the log-variances:
#
# ```{.python}
# classifier = model.decode_head.classifier
# noise = nn.Conv2d(classifier.in_channels, classifier.out_channels, 1)
# nn.init.constant_(noise.bias, -5.0)  # start with almost no noise
# model.decode_head.classifier = lk.heteroscedastic.NoisyHead(classifier, noise, dim=1)
# ```
#
# The model now returns $[\mu, \log \sigma^2]$, $2C$ channels.
# We train the noise head alone, with the rest of the model fixed, on `noisy_log_prob`, the log-likelihood averaged over noise draws:
#
# ```{.python}
# lik = lk.heteroscedastic.NoisyCategorical(class_dim=1, ignore_index=255)
# model.requires_grad_(False)
# noise.requires_grad_(True)
# opt = torch.optim.Adam(noise.parameters())
#
# for batch in train_batches:  # prepared like `data` above
#     logits = model(**batch.inputs).logits
#     mask = lik.target_mask(batch.targets)  # void pixels left out
#     loss = -lik.noisy_log_prob(logits, batch.targets)[mask].mean()
#
#     opt.zero_grad()
#     loss.backward()
#     opt.step()
# ```
#
# The fit and the maps are as before, with `lik` in place of `lk.Categorical`:
#
# ```{.python}
# fn = lk.transformers.semantic_segmentation(model)
# posterior = lk.laplace(fn, data, lik)  # last layer: the mean head
# h = lk.predictive.entropies(lik, lk.sample_outputs(posterior, x, 32))
# ```
#
# Following Stirn et al. (2023)[^stirn2023], the fit treats the mean head as a plain classifier, so the Laplace approximation covers the mean head alone.
# The noise head adds to the aleatoric part of `entropies`, and the epistemic part still comes from the posterior.
#
# ## A recipe for SAM
#
# SegFormer has a wrapper in the plugin, and many models don't.
# For those, we write the two building blocks ourselves: a `ModelFn` that returns the outputs the likelihood is on, and a `prepare` that turns a batch into inputs and targets.
# We do this for SAM (Kirillov et al., 2023)[^kirillov2023], in its pruned version SlimSAM (Chen et al., 2024)[^chen2024], which is small enough for a CPU.
#
# SAM predicts one mask per prompt, here a box around an object.
# Its mask decoder returns the logits $f_i$ of that mask on a $256 \times 256$ frame, so the likelihood is a Bernoulli per pixel:
#
# $$
#   p(y \mid x, \theta) = \prod_i \sigma(f_i)^{y_i} \big(1 - \sigma(f_i)\big)^{1 - y_i} .
# $$
#
# `forward` asks for one mask per box and returns `pred_masks`.
# `prepare_mask` runs SAM's image encoder once per batch, without gradients, so the fit only sees the prompt encoder and the mask decoder.

# %%
SAM = "Zigeng/SlimSAM-uniform-77"
SAM_REV = "79c09c1ce6b4ae51f00634ed171d9b8e888f6911"

sam = SamModel.from_pretrained(SAM, revision=SAM_REV).eval()
sam_processor = SamProcessor.from_pretrained(SAM, revision=SAM_REV)
call = lk.core.ModelFn.from_module(sam)


def forward(params, x):
    out = call(params, {**x, "multimask_output": False})

    return out.pred_masks  # [N, 1, 1, 256, 256]


mask_fn = lk.core.ModelFn(forward, sam)


def prepare_mask(raw, generator):
    with torch.no_grad():
        embeddings = sam.get_image_embeddings(raw["pixel_values"])

    inputs = {"image_embeddings": embeddings, "input_boxes": raw["input_boxes"]}
    targets = raw["labels"][:, None, None].float() if "labels" in raw else None

    return lk.Batch(inputs, targets)


# %% [markdown]
# The prompt is the box around the building in an image, and the target is the building's mask.
# We fit on the castle, and leave the subset and the curvature to `lk.laplace`.
# We fix $\lambda$ by hand: the marginal likelihood of a single mask picks a $\lambda$ so small that $p(\text{mask})$ is close to one half everywhere.


# %%
def building(i):
    """The box around image i's building pixels, and their mask."""

    mask = np.array(label_maps[i]) == 2  # "building" in the raw label map
    rows, cols = np.nonzero(mask)
    box = [cols.min(), rows.min(), cols.max(), rows.max()]

    return [float(v) for v in box], Image.fromarray(mask.astype(np.uint8))


def sam_batch(image, i):
    box, mask = building(i)

    return sam_processor(
        image, segmentation_maps=mask, input_boxes=[[box]], return_tensors="pt"
    )


data_sam = lk.data.from_loader([sam_batch(images[1], 1)], prepare=prepare_mask)
posterior_sam = lk.laplace(
    mask_fn,
    data_sam,
    lk.Bernoulli(),
    prior=lk.priors.Isotropic(1000.0),
    hyper_tuner=None,
    generator=torch.Generator().manual_seed(0),
)
print(posterior_sam)

# %% [markdown]
# The subset is the last layer of the mask path, `proj_out` of the first output hypernetwork MLP.
# The curvature is KFAC, as for SegFormer.
#
# The figure shows the house, clean and with the same box as above blurred, and the prompt box in white.
# The columns are the MAP mask, the Laplace predictive's $p(\text{mask})$, and the epistemic entropy.
# For the plot, we crop the $256 \times 256$ maps to the part that holds the image, since SAM pads it below, and resize them to the image's size.


# %%
def crop(t, raw, image):
    """Crop a 256x256 map to the resized image, then resize to the image."""

    h, w = (int(s) // 4 for s in raw["reshaped_input_sizes"][0])
    t = t[None, None, :h, :w].float()

    return F.interpolate(t, size=image.size[::-1], mode="bilinear")[0, 0]


prompt = building(0)[0]
sam_rows = []

for image in (images[0], blur(images[0], pixels(images[0], BOXES[0]))):
    raw = sam_batch(image, 0)
    batch = prepare_mask(raw, None)

    with torch.no_grad():
        p_map = sam(**batch.inputs, multimask_output=False).pred_masks.sigmoid()

    p_lap = lk.predict(posterior_sam, batch.inputs).probs
    generator = torch.Generator().manual_seed(0)
    f = lk.sample_outputs(posterior_sam, batch.inputs, 32, generator=generator)
    epi = lk.predictive.entropies(lk.Bernoulli(), f).epistemic
    maps = [crop(t[0, 0, 0], raw, image) for t in (p_map > 0.5, p_lap, epi)]
    sam_rows.append((image, *[m.detach().numpy() for m in maps]))

top = max(float(row[-1].max()) for row in sam_rows)
fig, grid = plt.subplots(
    3, 4, figsize=(11, 5), height_ratios=[1, 1, 0.05], layout="constrained"
)
axes, bars = grid[:2], grid[2]

for ax, label, (image, mask, p_lap, epi) in zip(
    axes, ["clean", "blurred"], sam_rows, strict=True
):
    ax[0].imshow(image)
    outline(ax[0], prompt)
    ax[0].set_ylabel(label)
    ax[1].imshow(mask, cmap="Blues", vmin=0, vmax=1)
    im_p = ax[2].imshow(p_lap, cmap="Blues", vmin=0, vmax=1)
    im_e = ax[3].imshow(epi, cmap="viridis", vmin=0, vmax=top)

fig.colorbar(im_p, cax=bars[2], orientation="horizontal")
fig.colorbar(im_e, cax=bars[3], orientation="horizontal")

for ax in bars[:2]:
    ax.set_axis_off()

titles = ["input and box", "MAP mask", "p(mask)", "epistemic"]

for ax, title in zip(axes[0], titles, strict=True):
    ax.set_title(title)

clean_axes(axes)
plt.show()

# %% [markdown]
# On the clean image, the epistemic map sits on the windows and on edges inside the building.
# With the box blurred, SAM leaves the box out of the mask, and is sure of it: $p(\text{mask})$ is near zero there, and the epistemic map lights up only along the box's edges.
# A last-layer Laplace approximation doesn't flag every mistake.
#
# ## Wrap-up
#
# For a segmentation model in `transformers`, the last-layer Laplace approximation is one call: `lk.laplace` on `lk.transformers.semantic_segmentation(model)`, with a `prepare_semantic_segmentation` loader and `lk.Categorical(class_dim=1, ignore_index=255)`.
# Then `lk.predictive.entropies` turns `lk.sample_outputs` into per-pixel maps, and the epistemic one grows where the input moves away from the data.
# For a model without a wrapper, such as SAM, a short `ModelFn` and a `prepare` are all it takes.
#
# [^xie2021]: Xie, E., Wang, W., Yu, Z., Anandkumar, A., Alvarez, J. M., & Luo, P. (2021). SegFormer: Simple and efficient design for semantic segmentation with transformers. *NeurIPS*. <https://arxiv.org/abs/2105.15203>. The weights come under NVIDIA's SegFormer licence, which allows non-commercial use only; these docs are non-commercial.
#
# [^zhou2017]: Zhou, B., Zhao, H., Puig, X., Fidler, S., Barriuso, A., & Torralba, A. (2017). Scene parsing through ADE20K dataset. *CVPR*. <https://doi.org/10.1109/CVPR.2017.544>. The ADE20K images are for non-commercial research and education.
#
# [^depeweg2018]: Depeweg, S., Hernández-Lobato, J. M., Doshi-Velez, F., & Udluft, S. (2018). Decomposition of uncertainty in Bayesian deep learning for efficient and risk-sensitive learning. *ICML*. <https://arxiv.org/abs/1710.07283>
#
# [^kendall2017]: Kendall, A., & Gal, Y. (2017). What uncertainties do we need in Bayesian deep learning for computer vision? *NeurIPS*. <https://arxiv.org/abs/1703.04977>
#
# [^stirn2023]: Stirn, A., Wessels, H.-H., Schertzer, M., Pereira, L., Sanjana, N. E., & Knowles, D. A. (2023). Faithful heteroscedastic regression with neural networks. *AISTATS*. <https://arxiv.org/abs/2212.09184>
#
# [^hendrycks2019]: Hendrycks, D., & Dietterich, T. (2019). Benchmarking neural network robustness to common corruptions and perturbations. *ICLR*. <https://arxiv.org/abs/1903.12261>
#
# [^kirillov2023]: Kirillov, A., Mintun, E., Ravi, N., Mao, H., Rolland, C., Gustafson, L., Xiao, T., Whitehead, S., Berg, A. C., Lo, W.-Y., Dollár, P., & Girshick, R. (2023). Segment anything. *ICCV*. <https://arxiv.org/abs/2304.02643>
#
# [^chen2024]: Chen, Z., Fang, G., Ma, X., & Wang, X. (2024). SlimSAM: 0.1% data makes Segment Anything slim. *NeurIPS*. <https://arxiv.org/abs/2312.05284>. The weights are under the Apache 2.0 licence.
