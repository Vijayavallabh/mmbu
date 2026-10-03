"""Draw region prompts onto images for grounded tasks (MMBU shows the region as a drawn box or mask).

Styles are randomized around what the MMBU examples show (thin green/red box outlines; red mask contours or
translucent fills). Refine colour/thickness/alpha distributions with the aggregate dev design statistics
(docs/compliance.md section 2 allows aggregate style statistics only).
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

PALETTE = {"red": (255, 0, 0), "green": (0, 255, 0), "yellow": (255, 255, 0), "blue": (0, 128, 255), "cyan": (0, 255, 255)}
BOX_COLOR_WEIGHTS = {"green": 0.45, "red": 0.35, "yellow": 0.1, "blue": 0.05, "cyan": 0.05}
MASK_COLOR_WEIGHTS = {"red": 0.6, "green": 0.2, "yellow": 0.1, "blue": 0.05, "cyan": 0.05}


@dataclass
class OverlayStyle:
    color: tuple[int, int, int]
    thickness: int
    mode: str          # box: "outline"; mask: "contour" | "fill" | "contour+fill"
    alpha: float


def _pick(weights: dict, rng: random.Random) -> str:
    keys = list(weights)
    return rng.choices(keys, weights=[weights[k] for k in keys])[0]


def sample_box_style(rng: random.Random) -> OverlayStyle:
    return OverlayStyle(PALETTE[_pick(BOX_COLOR_WEIGHTS, rng)], rng.choice([1, 2, 2, 3, 4]), "outline", 1.0)


def sample_mask_style(rng: random.Random) -> OverlayStyle:
    mode = rng.choices(["contour", "fill", "contour+fill"], weights=[0.55, 0.25, 0.2])[0]
    return OverlayStyle(PALETTE[_pick(MASK_COLOR_WEIGHTS, rng)], rng.choice([1, 2, 2, 3]), mode, rng.uniform(0.3, 0.6))


def draw_boxes(img: Image.Image, boxes: list[tuple[float, float, float, float]], style: OverlayStyle) -> Image.Image:
    out = img.convert("RGB").copy()
    d = ImageDraw.Draw(out)
    for x, y, w, h in boxes:
        d.rectangle([x, y, x + w - 1, y + h - 1], outline=style.color, width=style.thickness)
    return out


def _contour(mask: np.ndarray, thickness: int) -> np.ndarray:
    m = mask.astype(bool)
    edge = np.zeros_like(m)
    for _ in range(thickness):
        inner = m.copy()
        inner[1:, :] &= m[:-1, :]
        inner[:-1, :] &= m[1:, :]
        inner[:, 1:] &= m[:, :-1]
        inner[:, :-1] &= m[:, 1:]
        edge |= m & ~inner
        m = inner
    return edge


def draw_mask(img: Image.Image, mask: np.ndarray, style: OverlayStyle) -> Image.Image:
    """mask: HxW bool/uint8 aligned with img."""
    arr = np.asarray(img.convert("RGB")).astype(np.float32)
    m = mask.astype(bool)
    color = np.array(style.color, dtype=np.float32)
    if "fill" in style.mode:
        arr[m] = (1 - style.alpha) * arr[m] + style.alpha * color
    if "contour" in style.mode:
        arr[_contour(m, style.thickness)] = color
    return Image.fromarray(arr.clip(0, 255).astype(np.uint8))


def mask_to_box(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    return int(x0), int(y0), int(x1 - x0 + 1), int(y1 - y0 + 1)
