"""Training views vs. what the harness feeds the model, as pixel tensors (feat-013; Env A, CPU is enough).

For one stored (JPEG, storage-geometry) image S:
  H (organizer HF path):  S -> pad_to_512 -> qwen-vl-utils fetch_image (factor 28) -> HF processor (factor 32)
  V (vLLM path):          S -> pad_to_512 -> HF processor (factor 32)
  training:               our written view file -> ms-swift Qwen3.5 template encode (fetch_image factor 32 +
                          processor), i.e. exactly what SFT sees.
The view we write for the H branch is resize28(pad(S)) and for the V branch pad(S), saved as near-lossless JPEG.
Bitwise equality is impossible (PIL vs. processor resampling, q97 re-encode); we bound the error and require
the grid (token count) to match exactly.
"""
from __future__ import annotations

import io
import os
import random

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("swift")
qvu = pytest.importorskip("qwen_vl_utils")

MODEL = os.environ.get("MMBU_VIEW_TEST_MODEL", "Qwen/Qwen3.5-2B-Base")
LEVEL = 2.0 / 255                    # one 8-bit level in normalized units (Qwen mean/std 0.5)


def _stored_raw(seed=0, size=(512, 384)):
    from PIL import Image, ImageDraw, ImageFilter
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (size[1] // 8, size[0] // 8, 3), dtype=np.uint8)
    im = Image.fromarray(base).resize(size, Image.BICUBIC).filter(ImageFilter.GaussianBlur(2))
    d = ImageDraw.Draw(im)
    d.ellipse([100, 80, 300, 260], outline=(255, 0, 0), width=3)      # sharp overlay-like edge
    d.rectangle([320, 40, 480, 200], outline=(0, 255, 0), width=2)
    return im


def _proc_pixels(processor, img):
    out = processor.image_processor(images=[img], return_tensors="pt")
    return out["pixel_values"].float(), out["image_grid_thw"]


def _swift_pixels(template, path):
    enc = template.encode({"messages": [{"role": "user", "content": "<image>Describe."},
                                        {"role": "assistant", "content": "ok"}], "images": [path]})
    return enc["pixel_values"].float(), enc["image_grid_thw"]


@pytest.fixture(scope="module")
def stack():
    from data_engine.guard import assert_allowed_hf_repo
    from swift import get_processor, get_template
    assert_allowed_hf_repo(MODEL, purpose="eval")
    processor = get_processor(MODEL, use_hf=True)
    template = get_template(processor)
    template.set_mode("train")
    return processor, template


@pytest.mark.parametrize("pre_resize", [True, False], ids=["H-double-resize", "V-single-resize"])
def test_training_view_matches_harness_tensor(stack, tmp_path, pre_resize):
    from PIL import Image

    from data_engine.harness_view import ViewConfig, harness_steps, new_steps, write_view
    from eval.harness_replica.images import pad_to_512

    processor, template = stack
    raw = _stored_raw()
    cfg = ViewConfig(native_prob=0.0, pad_prob=1.0, pre_resize_prob=1.0 if pre_resize else 0.0,
                     jpeg_prob=1.0, jpeg_quality=(80, 80))
    steps = new_steps(raw.size)
    view = harness_steps(raw, cfg, random.Random(0), steps)
    stored = Image.open(io.BytesIO(steps["stored_jpeg"])).convert("RGB")       # what MMBU would store
    path = write_view(view, steps, tmp_path / "view")

    harness_img = pad_to_512(stored)
    if pre_resize:
        harness_img = qvu.fetch_image({"image": harness_img})                  # organizer default: factor 28
    want, want_grid = _proc_pixels(processor, harness_img)
    got, got_grid = _swift_pixels(template, path)

    assert torch.equal(want_grid, got_grid), (want_grid, got_grid)
    diff = (want - got).abs()
    mean_lv, p99_lv = diff.mean().item() / LEVEL, diff.flatten().quantile(0.99).item() / LEVEL
    print(f"pre_resize={pre_resize}: mean |diff| = {mean_lv:.2f} levels, p99 = {p99_lv:.2f} levels")
    assert mean_lv < 1.5 and p99_lv < 8.0
