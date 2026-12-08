"""Semantic segmentation on tiny random SegFormer and BEiT models (no downloads)."""

from functools import partial

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from laplacekit_transformers import prepare_semantic_segmentation, semantic_segmentation
from laplacekit_transformers.segmentation import _indices
from torch import Tensor, nn
from transformers import (
    BeitConfig,
    BeitForSemanticSegmentation,
    SegformerConfig,
    SegformerForSemanticSegmentation,
    SegformerImageProcessor,
)
from transformers.modeling_outputs import SemanticSegmenterOutput, SequenceClassifierOutput

import laplacekit as lk

CLASSES = 3
VOID = 255


def tiny_segformer() -> nn.Module:
    """SegFormer with two stages (strides 4 and 2), hidden 8 and 16, 3 classes.

    Its logits are a quarter of the input's size, rounded up.
    """

    torch.manual_seed(0)
    config = SegformerConfig(
        num_encoder_blocks=2,
        depths=[1, 1],
        sr_ratios=[2, 1],
        hidden_sizes=[8, 16],
        patch_sizes=[7, 3],
        strides=[4, 2],
        num_attention_heads=[1, 1],
        mlp_ratios=[2, 2],
        decoder_hidden_size=16,
        num_labels=CLASSES,
        attn_implementation="eager",
    )

    return SegformerForSemanticSegmentation(config).eval()


def tiny_beit() -> nn.Module:
    """BEiT on 32x32 images with patches of 8, 4 layers, and the auxiliary head on.

    The auxiliary head runs after the decode head but only feeds the training loss.
    """

    torch.manual_seed(0)
    config = BeitConfig(
        image_size=32,
        patch_size=8,
        hidden_size=16,
        num_hidden_layers=4,
        num_attention_heads=2,
        intermediate_size=32,
        out_indices=[1, 2, 3, 4],
        pool_scales=[1, 2],
        use_auxiliary_head=True,
        auxiliary_channels=8,
        auxiliary_num_convs=1,
        num_labels=CLASSES,
        attn_implementation="eager",
    )

    return BeitForSemanticSegmentation(config).eval()


def block_labels(n: int, size: int, block: int, seed: int) -> tuple[Tensor, Tensor]:
    """A label map of `block` x `block` blocks, `[n, size, size]`, and the block labels.

    The first block of the first map is void.
    """

    g = torch.Generator().manual_seed(seed)
    blocks = torch.randint(0, CLASSES, (n, size // block, size // block), generator=g)
    blocks[0, 0, 0] = VOID
    labels = blocks.repeat_interleave(block, dim=1).repeat_interleave(block, dim=2)

    return labels, blocks


def raw_batch(n: int, size: int, seed: int) -> dict[str, Tensor]:
    """A processor-style batch: `pixel_values` `[n, 3, size, size]` and int64 `labels`."""

    g = torch.Generator().manual_seed(seed)
    labels, _ = block_labels(n, size, 4, seed)

    return {"pixel_values": torch.randn(n, 3, size, size, generator=g), "labels": labels}


class _PerQuery(nn.Module):
    """A model that predicts per query, `[N, Q, C]`, as Mask2Former does."""

    def __init__(self) -> None:
        super().__init__()

        self.head = nn.Linear(3, CLASSES)

    def forward(self, pixel_values: Tensor) -> SequenceClassifierOutput:
        queries = pixel_values.flatten(2).transpose(1, 2)[:, :5]

        return SequenceClassifierOutput(logits=self.head(queries))


class _Plain(nn.Module):
    """A model that returns its logits as a bare tensor."""

    def __init__(self) -> None:
        super().__init__()

        self.head = nn.Conv2d(3, CLASSES, 1)

    def forward(self, pixel_values: Tensor) -> Tensor:
        return self.head(pixel_values)


class _FullSize(nn.Module):
    """A model whose logits are at the image's size."""

    def __init__(self) -> None:
        super().__init__()

        self.head = nn.Conv2d(3, CLASSES, 1)

    def forward(self, pixel_values: Tensor) -> SemanticSegmenterOutput:
        return SemanticSegmenterOutput(logits=self.head(pixel_values))


def calls(model: nn.Module) -> list[tuple[int, bool]]:
    """Record each forward's batch size and whether grad was on."""

    seen: list[tuple[int, bool]] = []

    def hook(module: nn.Module, args: tuple, kwargs: dict) -> None:
        seen.append((kwargs["pixel_values"].shape[0], torch.is_grad_enabled()))

    model.register_forward_pre_hook(hook, with_kwargs=True)

    return seen


# --- the wrapper -------------------------------------------------------------------------


def test_semantic_segmentation_returns_logits():
    model = tiny_segformer()
    x = torch.randn(2, 3, 32, 32)
    params = dict(model.named_parameters())

    f = semantic_segmentation(model)(params, {"pixel_values": x})

    torch.testing.assert_close(f, model(pixel_values=x).logits)
    assert f.shape == (2, CLASSES, 8, 8)


def test_semantic_segmentation_passes_only_the_pixels():
    """A processor batch with labels must not make the model compute its loss."""

    model = tiny_segformer()
    keys: list[set[str]] = []
    model.register_forward_pre_hook(lambda m, a, kw: keys.append(set(kw)), with_kwargs=True)
    batch = raw_batch(2, 32, seed=0)
    params = dict(model.named_parameters())

    f = semantic_segmentation(model)(params, batch)

    assert keys == [{"pixel_values"}]
    torch.testing.assert_close(f, model(pixel_values=batch["pixel_values"]).logits)


@pytest.mark.parametrize("model", [_PerQuery(), _Plain()], ids=["per-query", "tensor"])
def test_semantic_segmentation_refuses_non_pixel_outputs(model):
    params = dict(model.named_parameters())

    with pytest.raises(lk.StructureError, match="semantic_segmentation needs"):
        semantic_segmentation(model)(params, {"pixel_values": torch.randn(2, 3, 4, 4)})


def test_semantic_segmentation_refuses_inputs_without_pixels():
    model = tiny_segformer()
    params = dict(model.named_parameters())

    with pytest.raises(lk.StructureError, match="pixel_values"):
        semantic_segmentation(model)(params, torch.randn(2, 3, 32, 32))

    with pytest.raises(lk.StructureError, match="pixel_values"):
        semantic_segmentation(model)(params, {"input_ids": torch.zeros(2, 3)})


# --- prepare -----------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.int64, torch.uint8])
def test_prepare_resizes_labels_nearest(dtype):
    model = tiny_segformer()
    labels, blocks = block_labels(2, 32, 4, seed=1)
    raw = {"pixel_values": torch.randn(2, 3, 32, 32), "labels": labels.to(dtype)}

    batch = prepare_semantic_segmentation(model)(raw, None)

    assert set(batch.inputs) == {"pixel_values"}
    assert torch.equal(batch.inputs["pixel_values"], raw["pixel_values"])
    assert batch.targets.dtype == dtype
    assert torch.equal(batch.targets, blocks.to(dtype))
    assert batch.targets[0, 0, 0] == VOID


@pytest.mark.parametrize(
    ("n", "m", "expected"),
    [
        (5, 3, [0, 1, 3]),
        (3, 5, [0, 0, 1, 1, 2]),
        (30, 8, [0, 3, 7, 11, 15, 18, 22, 26]),
        (4, 4, [0, 1, 2, 3]),
    ],
)
def test_indices_by_hand(n, m, expected):
    idx = _indices(n, m, torch.device("cpu"))

    assert idx.dtype == torch.int64
    assert idx.tolist() == expected


def test_indices_floor_rule():
    """Position i of m takes source floor(i * n / m), for every size pair up to 40."""

    for n in range(1, 41):
        for m in range(1, 41):
            assert _indices(n, m, torch.device("cpu")).tolist() == [i * n // m for i in range(m)]


def test_prepare_keeps_labels_at_the_logits_size():
    """A model whose logits are at full size gets the labels unchanged."""

    model = _FullSize()
    labels, _ = block_labels(2, 8, 2, seed=2)
    raw = {"pixel_values": torch.randn(2, 3, 8, 8), "labels": labels}

    batch = prepare_semantic_segmentation(model)(raw, None)

    assert torch.equal(batch.targets, labels)


def test_prepare_handles_odd_sizes_and_two_sizes():
    model = tiny_segformer()
    seen = calls(model)
    prepare = prepare_semantic_segmentation(model)
    g = torch.Generator().manual_seed(3)

    for _ in range(2):
        for h, w in [(30, 26), (17, 23)]:
            x = torch.randn(3, 3, h, w, generator=g)
            labels = torch.randint(0, CLASSES, (3, h, w), generator=g)
            batch = prepare({"pixel_values": x, "labels": labels}, None)

            size = model(pixel_values=x).logits.shape[-2:]
            expected = F.interpolate(labels[:, None].double(), size=size, mode="nearest")

            assert torch.equal(batch.targets, expected[:, 0].long())

    # One forward of one example per input size, without grad; the rest are the checks.
    probes = [s for s in seen if s == (1, False)]
    assert len(probes) == 2
    assert len(seen) == 2 + 4


def test_prepare_refuses_float_labels_and_missing_keys():
    model = tiny_segformer()
    prepare = prepare_semantic_segmentation(model)
    x = torch.randn(2, 3, 32, 32)
    labels = torch.zeros(2, 32, 32, dtype=torch.long)

    with pytest.raises(lk.StructureError, match="integer labels.*float32"):
        prepare({"pixel_values": x, "labels": labels.float()}, None)

    with pytest.raises(lk.StructureError, match=r"labels \[N, H, W\]"):
        prepare({"pixel_values": x, "labels": labels[:, None]}, None)

    with pytest.raises(lk.StructureError, match='return_tensors="pt".*labels'):
        prepare({"pixel_values": x, "labels": labels.numpy()}, None)

    with pytest.raises(lk.StructureError, match='return_tensors="pt".*pixel_values'):
        prepare({"pixel_values": x.numpy(), "labels": labels}, None)

    with pytest.raises(lk.StructureError, match='return_tensors="pt"'):
        prepare({"pixel_values": list(x.numpy()), "labels": list(labels.numpy())}, None)

    with pytest.raises(lk.StructureError, match="needs labels in the batch"):
        prepare({"pixel_values": x}, None)

    with pytest.raises(lk.StructureError, match="needs pixel_values, labels"):
        prepare({"input_ids": x}, None)


def test_prepare_takes_an_image_processor_batch():
    """A real SegFormer processor's output: int64 labels, void kept, its pixel values used."""

    model = tiny_segformer()
    processor = SegformerImageProcessor(size={"height": 32, "width": 32})
    rng = np.random.default_rng(8)
    images = [rng.integers(0, 256, (h, w, 3), dtype=np.uint8) for h, w in [(40, 52), (36, 28)]]
    maps = [rng.integers(0, CLASSES, (h, w), dtype=np.uint8) for h, w in [(40, 52), (36, 28)]]
    maps[0][:12, :12] = VOID

    raw = processor(images, segmentation_maps=maps, return_tensors="pt")
    batch = prepare_semantic_segmentation(model)(raw, None)

    labels = raw["labels"]
    rows = torch.tensor([i * 32 // 8 for i in range(8)])
    expected = labels[:, rows][:, :, rows]

    assert labels.dtype == torch.int64
    assert batch.targets.dtype == torch.int64
    assert torch.equal(batch.targets, expected)
    assert (batch.targets == VOID).any()
    assert torch.equal(batch.inputs["pixel_values"], raw["pixel_values"])

    lik = lk.Categorical(class_dim=1, ignore_index=VOID)
    post = lk.laplace(semantic_segmentation(model), [batch], lik)
    f = lk.sample_outputs(post, raw, 2, generator=torch.Generator().manual_seed(0))

    assert f.shape == (2, 2, CLASSES, 8, 8)


def test_prepare_refuses_a_per_query_model():
    with pytest.raises(lk.StructureError, match="semantic_segmentation needs"):
        prepare_semantic_segmentation(_PerQuery())(
            {"pixel_values": torch.randn(2, 3, 4, 4), "labels": torch.zeros(2, 4, 4).long()},
            None,
        )


# --- end to end --------------------------------------------------------------------------


def test_segformer_end_to_end():
    model = tiny_segformer()
    raw = [raw_batch(2, 32, seed=4), raw_batch(3, 32, seed=5)]
    lik = lk.Categorical(class_dim=1, ignore_index=VOID)
    fn = semantic_segmentation(model)
    data = lk.data.from_loader(raw, prepare=prepare_semantic_segmentation(model))

    post = lk.laplace(fn, data, lik)
    by_hand = lk.laplace(fn, data, lik, subset=lk.subsets.named("decode_head.classifier.*"))

    assert set(post.mean) == {"decode_head.classifier.weight", "decode_head.classifier.bias"}
    torch.testing.assert_close(post.log_marglik(), by_hand.log_marglik())

    x = {"pixel_values": torch.randn(2, 3, 32, 32)}
    f = lk.sample_outputs(post, x, 4, generator=torch.Generator().manual_seed(0))
    u = lk.predictive.entropies(lik, f)

    assert f.shape == (4, 2, CLASSES, 8, 8)
    assert u.total.shape == u.aleatoric.shape == u.epistemic.shape == (2, 8, 8)


def test_segformer_kfac_on_the_classifier():
    """KFAC fits the default last layer, the 1x1-conv classifier, when no pixel is void."""

    model = tiny_segformer()
    raw = [raw_batch(2, 32, seed=4), raw_batch(3, 32, seed=5)]

    for r in raw:
        r["labels"] = r["labels"].masked_fill(r["labels"] == VOID, 0)

    lik = lk.Categorical(class_dim=1)
    fn = semantic_segmentation(model)
    data = lk.data.from_loader(raw, prepare=prepare_semantic_segmentation(model))

    post = lk.laplace(fn, data, lik, hessian_approx=lk.KFAC(), hyper_tuner=None)

    assert set(post.mean) == {"decode_head.classifier.weight", "decode_head.classifier.bias"}

    x = {"pixel_values": torch.randn(2, 3, 32, 32)}
    f = lk.sample_outputs(post, x, 8, generator=torch.Generator().manual_seed(0))

    assert f.shape == (8, 2, CLASSES, 8, 8)
    assert (f.var(dim=0) > 0).all()


def test_segformer_kfac_with_void_pixels():
    """A core whose KFAC masks fits with void pixels as if they weren't there; an older one
    names the GGNs that can."""

    model = tiny_segformer()
    lik = lk.Categorical(class_dim=1, ignore_index=VOID)
    raw = [raw_batch(2, 32, seed=4), raw_batch(3, 32, seed=5)]
    prepare = prepare_semantic_segmentation(model)
    data = lk.data.from_loader(raw, prepare=prepare)
    fn = semantic_segmentation(model)
    fit = partial(lk.laplace, fn, data, lik, hessian_approx=lk.KFAC(), hyper_tuner=None)

    if not lk.KFAC.supports(lik):
        with pytest.raises(lk.CapabilityError, match=r'(Dense|Diag)GGN\(fisher="mc"\)'):
            fit()

        return

    post = fit()
    head = model.decode_head.classifier

    assert set(post.mean) == {"decode_head.classifier.weight", "decode_head.classifier.bias"}

    # The reference: the 1x1-conv classifier alone, fed each example's kept pixels in a row.
    features = []
    handle = head.register_forward_pre_hook(lambda _, args: features.append(args[0]))
    kept = []

    with torch.no_grad():
        for r in raw:
            batch = prepare(r, None)
            features.clear()
            fn(dict(model.named_parameters()), batch.inputs)

            for phi, y in zip(features[0], batch.targets, strict=True):
                keep = y != VOID
                kept.append(lk.Batch(phi[:, keep][None, :, None], y[keep][None, None]))

    handle.remove()

    # Each batch has one 4x4 void block on a 32x32 map: one void pixel of the 8x8 logits.
    assert sum(b.targets.numel() for b in kept) == 5 * 8 * 8 - 2

    want = lk.laplace(
        nn.Sequential(head),
        kept,
        lk.Categorical(class_dim=1),
        hessian_approx=lk.KFAC(),
        hyper_tuner=None,
    )
    got_var, want_var = post.variance, want.variance

    for name in ("weight", "bias"):
        torch.testing.assert_close(
            got_var[f"decode_head.classifier.{name}"], want_var[f"0.{name}"], rtol=1e-4, atol=1e-6
        )

    torch.testing.assert_close(post.log_marglik(), want.log_marglik(), rtol=1e-4, atol=1e-4)

    # Counting the void pixels as class 0 changes the fit.
    for r in raw:
        r["labels"] = r["labels"].masked_fill(r["labels"] == VOID, 0)

    counted = lk.laplace(
        fn,
        lk.data.from_loader(raw, prepare=prepare),
        lk.Categorical(class_dim=1),
        hessian_approx=lk.KFAC(),
        hyper_tuner=None,
    )

    assert not torch.allclose(
        counted.variance["decode_head.classifier.weight"], got_var["decode_head.classifier.weight"]
    )


def test_void_pixels_change_nothing():
    """Void labels fit as a mask over those pixels would, whatever their classes."""

    model = tiny_segformer()
    raw = [raw_batch(2, 32, seed=4), raw_batch(3, 32, seed=5)]
    fn = semantic_segmentation(model)
    prepare = prepare_semantic_segmentation(model)

    # The void pixels relabelled at random, and a mask that leaves them out instead.
    g = torch.Generator().manual_seed(6)
    relabelled = []

    for r in raw:
        batch = prepare(r, None)
        void = batch.targets == VOID
        noise = torch.randint(0, CLASSES, void.shape, generator=g)
        inputs = {**batch.inputs, "valid": ~void}
        relabelled.append(lk.Batch(inputs, torch.where(void, noise, batch.targets)))

    void_lik = lk.Categorical(class_dim=1, ignore_index=VOID)
    masked_lik = lk.Categorical(class_dim=1, mask_fn=lambda f, inputs: inputs["valid"])
    plain_lik = lk.Categorical(class_dim=1)

    with_void = lk.laplace(fn, lk.data.from_loader(raw, prepare=prepare), void_lik)
    masked = lk.laplace(fn, relabelled, masked_lik)
    counted = lk.laplace(fn, relabelled, plain_lik)

    torch.testing.assert_close(with_void.log_marglik(), masked.log_marglik())
    assert not torch.allclose(with_void.log_marglik(), counted.log_marglik())


def test_beit_end_to_end_skips_auxiliary_head():
    model = tiny_beit()
    raw = [raw_batch(2, 32, seed=7)]
    lik = lk.Categorical(class_dim=1, ignore_index=VOID)
    data = lk.data.from_loader(raw, prepare=prepare_semantic_segmentation(model))

    post = lk.laplace(semantic_segmentation(model), data, lik)

    assert set(post.mean) == {"decode_head.classifier.weight", "decode_head.classifier.bias"}

    x = {"pixel_values": torch.randn(2, 3, 32, 32)}
    f = lk.sample_outputs(post, x, 8, generator=torch.Generator().manual_seed(0))

    assert f.shape == (8, 2, CLASSES, 16, 16)
    assert (f.var(dim=0) > 0).all()
