"""harness_view(): make every training/MSV image look like what the organizer harness feeds the model.

Pipeline (MMBU_PLAN.md WS3; probabilities are defaults, tuned once dev-set design statistics are available):
  1. storage_resize: MMBU stores images mostly at <=512 px (longest side); keep a small native-size slice.
  2. pad_to_512 (black, right/bottom; RGBA -> white like qwen-vl-utils) for ~70% of samples of EVERY task.
  3. qwen-vl-utils pre-resize (factor 28, organizer HF path) for ~50%; the trainer's processor then applies
     its own factor-32 resize, reproducing the double resize. The other ~50% see a single resize (vLLM path).
  4. JPEG (quality 60-95) at storage geometry for most samples (dev images are mostly JPEG); applied before
     2-3 because MMBU stores JPEGs and the harness pads/resizes after loading.
Box targets are always kept in the STORED-image frame (after step 1, before 2-4): padding is right/bottom so
coordinates are unchanged, and the pre-resize only perturbs what the model sees, not the answer frame.
Dihedral augmentation (2026-11-26, default off; render.py decides per sample): MMBU shows 90-degree-rotated CT and
transposed MRI slices (docs/research/volumetric_slicing_2026-11-26.md, proposal C4), so eligible CT / MRI / PET samples
get, with probability dihedral_prob, one of the 7 non-identity dihedral transforms right after step 1: the stored image,
its boxes (dihedral_box) and masks (dihedral_mask) are transformed together BEFORE overlays, padding, the size line and
the answer coordinates are produced, so all of them describe the transformed stored frame.
"""
from __future__ import annotations

import io
import math
import random
from dataclasses import dataclass

from PIL import Image

from eval.harness_replica.images import pad_to_512, to_rgb_like_qwen_vl_utils

Box = tuple[float, float, float, float]


@dataclass
class ViewConfig:
    # Defaults follow the aggregate dev design statistics (logs/dev_design_stats.json, 2026-10-04; docs/compliance.md
    # section 2 use (a)): every stored image has its longest side <= 512 px, 85% are JPEG, and the JPEG quantization
    # tables correspond to quality 75 throughout. A minority of samples keeps wider quality jitter for robustness.
    max_side: int = 512
    native_prob: float = 0.0
    native_max_side: int = 1280
    pad_prob: float = 0.7
    pre_resize_prob: float = 0.5
    jpeg_prob: float = 0.85
    jpeg_quality: tuple[int, int] = (60, 95)       # jitter range
    jpeg_main_quality: int = 75
    jpeg_main_prob: float = 0.8
    # Share of samples whose user turn starts with prompts.size_line(stored W, H) (organizer reply 2026-10-27: our chat
    # processor may add the original image size). 0 keeps the pre-2026-11 renders byte-identical.
    size_line_prob: float = 0.0
    # Dihedral augmentation of eligible samples (render.dihedral_choice): probability per sample and the registry-card
    # modalities it applies to. 0 keeps the renders byte-identical.
    dihedral_prob: float = 0.0
    dihedral_modalities: tuple[str, ...] = ("ct", "mri", "pet")
    # Multi-scale storage of eligible samples (render.multiscale_choice; 2026-11-27): with probability multiscale_prob
    # per sample (its own generator), a sample of these registry-card modalities whose source image has a longest side
    # >= multiscale_min_source is stored at a longest side drawn uniformly from multiscale_px (inclusive) instead of
    # max_side; boxes and masks follow, and overlays are drawn at that stored size. A sample the smaller size cannot
    # render (e.g. a box under 1 px) is stored at the standard size (render._render_sized). 0 keeps the renders
    # byte-identical.
    multiscale_prob: float = 0.0
    multiscale_px: tuple[int, int] = (224, 480)
    multiscale_modalities: tuple[str, ...] = ("x-ray", "ct", "mri")
    multiscale_min_source: int = 512


# The 7 non-identity elements of the dihedral group, PIL semantics (ROTATE_90/270 counter-clockwise; TRANSPOSE maps
# (x, y) -> (y, x); TRANSVERSE (x, y) -> (h - y, w - x)). Order fixed: the per-sample choice indexes it.
DIHEDRAL_OPS = ("r90", "r180", "r270", "fliplr", "fliptb", "transpose", "transverse")
_PIL_OPS = {"r90": Image.Transpose.ROTATE_90, "r180": Image.Transpose.ROTATE_180, "r270": Image.Transpose.ROTATE_270,
            "fliplr": Image.Transpose.FLIP_LEFT_RIGHT, "fliptb": Image.Transpose.FLIP_TOP_BOTTOM,
            "transpose": Image.Transpose.TRANSPOSE, "transverse": Image.Transpose.TRANSVERSE}
SWAPS_AXES = {"r90", "r270", "transpose", "transverse"}


def dihedral_image(img: Image.Image, op: str) -> Image.Image:
    return img.transpose(_PIL_OPS[op])


def dihedral_size(size: tuple[int, int], op: str) -> tuple[int, int]:
    return (size[1], size[0]) if op in SWAPS_AXES else tuple(size)


def dihedral_box(box: Box, op: str, w: int, h: int) -> Box:
    """[x, y, bw, bh] (continuous pixel coordinates; the box covers [x, x + bw) x [y, y + bh)) in an image of size
    (w, h) -> the same region after `op` (the image becomes (h, w) for the axis-swapping ops)."""
    x, y, bw, bh = box
    return {"r90": (y, w - x - bw, bh, bw),
            "r180": (w - x - bw, h - y - bh, bw, bh),
            "r270": (h - y - bh, x, bh, bw),
            "fliplr": (w - x - bw, y, bw, bh),
            "fliptb": (x, h - y - bh, bw, bh),
            "transpose": (y, x, bh, bw),
            "transverse": (h - y - bh, w - x - bw, bh, bw)}[op]


def dihedral_mask(mask, op: str):
    """bool [H, W] -> the mask after `op` (the same PIL transpose as the image, so pixels stay registered)."""
    import numpy as np
    return np.asarray(Image.fromarray(np.asarray(mask, dtype=np.uint8) * 255).transpose(_PIL_OPS[op])) > 127


def smart_resize_qwen_vl_utils(h: int, w: int, factor: int = 28, min_pixels: int = 4 * 28 * 28,
                               max_pixels: int = 16384 * 28 * 28) -> tuple[int, int]:
    """Re-implementation of qwen-vl-utils 0.0.14 smart_resize with its defaults (patch 14 -> factor 28)."""
    h_bar = max(factor, round(h / factor) * factor)
    w_bar = max(factor, round(w / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((h * w) / max_pixels)
        h_bar = max(factor, math.floor(h / beta / factor) * factor)
        w_bar = max(factor, math.floor(w / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        h_bar = math.ceil(h * beta / factor) * factor
        w_bar = math.ceil(w * beta / factor) * factor
    return h_bar, w_bar


def storage_resize(img: Image.Image, boxes: list[Box], cfg: ViewConfig, rng: random.Random,
                   max_side: int | None = None):
    """Downscale to MMBU-like storage geometry; scale boxes into the stored frame. max_side (multi-scale storage)
    replaces the longest-side limit; the generator makes the same draw with or without it."""
    w, h = img.size
    limit = cfg.native_max_side if rng.random() < cfg.native_prob else cfg.max_side
    if max_side is not None:
        limit = max_side
    s = min(1.0, limit / max(w, h))
    if s < 1.0:
        nw, nh = max(1, round(w * s)), max(1, round(h * s))
        img = img.resize((nw, nh), Image.BICUBIC)
        sx, sy = nw / w, nh / h
        boxes = [(x * sx, y * sy, bw * sx, bh * sy) for x, y, bw, bh in boxes]
    return img, boxes


def harness_steps(img: Image.Image, cfg: ViewConfig, rng: random.Random, steps: dict) -> Image.Image:
    """Steps on an image already at storage geometry (overlays, if any, are drawn before this), in the order
    the data actually goes through: MMBU stores a JPEG at storage geometry (step 4 happens at storage), then
    the harness loads it, pads (2) and pre-resizes (3)."""
    if rng.random() < cfg.jpeg_prob:
        q = cfg.jpeg_main_quality if rng.random() < cfg.jpeg_main_prob else rng.randint(*cfg.jpeg_quality)
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=q)
        steps["stored_jpeg"] = buf.getvalue()      # exact stored bytes; writers reuse them when nothing follows
        buf.seek(0)
        img = Image.open(buf).convert("RGB")
        steps["jpeg_q"] = q
    if rng.random() < cfg.pad_prob:
        img = pad_to_512(img)
        steps["pad"] = True
    img = to_rgb_like_qwen_vl_utils(img)
    if rng.random() < cfg.pre_resize_prob:
        h, w = smart_resize_qwen_vl_utils(img.height, img.width)
        if (w, h) != img.size:
            img = img.resize((w, h), Image.BICUBIC)
        steps["pre_resize"] = True
    return img


def write_view(img: Image.Image, steps: dict, path_stem) -> str:
    """Persist a model-input image. Exact stored JPEG bytes when no later step changed pixels; otherwise a
    near-lossless JPEG (q97, 4:4:4) for JPEG-sourced views and PNG for lossless-sourced views."""
    from pathlib import Path
    stem = Path(path_stem)
    stored = steps.pop("stored_jpeg", None)
    unchanged = stored is not None and img.size == tuple(steps["stored_size"]) and not steps.get("pad")
    if unchanged:
        out = stem.with_suffix(".jpg")
        out.write_bytes(stored)
    elif stored is not None:
        out = stem.with_suffix(".jpg")
        img.save(out, format="JPEG", quality=97, subsampling=0)
    else:
        out = stem.with_suffix(".png")
        img.save(out)
    return str(out)


def new_steps(stored_size: tuple[int, int]) -> dict:
    return {"stored_size": stored_size, "pad": False, "pre_resize": False, "jpeg_q": None}


def harness_view(img: Image.Image, boxes: list[Box] | None = None, cfg: ViewConfig | None = None,
                 rng: random.Random | None = None) -> tuple[Image.Image, list[Box], dict]:
    """Returns (model-input image, boxes in the stored-image frame, record of applied steps)."""
    cfg = cfg or ViewConfig()
    rng = rng or random.Random()
    img, boxes = storage_resize(img, list(boxes or []), cfg, rng)
    steps = new_steps(img.size)
    img = harness_steps(img, cfg, rng, steps)
    steps.pop("stored_jpeg", None)
    return img, [tuple(round(v) for v in b) for b in boxes], steps
