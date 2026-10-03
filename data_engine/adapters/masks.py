"""Mask helpers shared by adapters and the renderer: label maps, connected components, COCO polygons/RLE."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

EIGHT = np.ones((3, 3), dtype=bool)


def pack_rgb(r: int, g: int, b: int) -> int:
    return (int(r) << 16) | (int(g) << 8) | int(b)


def parse_color(key: str) -> int:
    r, g, b = (int(v) for v in str(key).replace(" ", "").split(","))
    return pack_rgb(r, g, b)


def load_label_map(path, binarize: int | None = None, palette: list[int] | None = None, color_tol: int = 0) -> np.ndarray:
    """HxW int32 label map.

    Grayscale masks keep their pixel values; `binarize=t` maps value >= t to 1 and the rest to 0 (JPEG masks).
    Colour masks (palette given as packed RGB ints) are snapped to the nearest palette colour within
    `color_tol` (per-channel max abs difference); pixels matching no palette colour become 0.
    """
    im = Image.open(path)
    if palette is None:
        if im.mode in ("I;16", "I;16B", "I", "F"):
            arr = np.asarray(im).astype(np.int64)
        else:
            arr = np.asarray(im.convert("L")).astype(np.int64)
        if binarize is not None:
            arr = (arr >= binarize).astype(np.int64)
        return arr.astype(np.int32)
    rgb = np.asarray(im.convert("RGB")).astype(np.int32)
    out = np.zeros(rgb.shape[:2], dtype=np.int32)
    best = np.full(rgb.shape[:2], color_tol + 1, dtype=np.int32)
    for packed in palette:
        c = np.array([(packed >> 16) & 255, (packed >> 8) & 255, packed & 255], dtype=np.int32)
        d = np.abs(rgb - c).max(axis=2)
        hit = d < best
        out[hit] = packed
        best[hit] = d[hit]
    return out


def components(label_map: np.ndarray, value: int, min_area: int = 1) -> list[tuple[int, int, int, int]]:
    """8-connected components of `label_map == value` as pixel (x, y, w, h), largest first."""
    lab, _ = ndimage.label(label_map == value, structure=EIGHT)
    found = []
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None:
            continue
        area = int((lab[sl] == i).sum())
        if area < min_area:
            continue
        ys, xs = sl
        found.append((area, (xs.start, ys.start, xs.stop - xs.start, ys.stop - ys.start)))
    found.sort(key=lambda t: (-t[0], t[1][1], t[1][0]))
    return [b for _, b in found]


def polygons_to_mask(polygons: list[list[float]], width: int, height: int) -> np.ndarray:
    im = Image.new("L", (width, height), 0)
    d = ImageDraw.Draw(im)
    for poly in polygons:
        if len(poly) >= 6:
            d.polygon([(poly[i], poly[i + 1]) for i in range(0, len(poly) - 1, 2)], fill=1, outline=1)
    return np.asarray(im).astype(bool)


def decode_rle_counts(s: str) -> list[int]:
    """COCO compressed RLE string -> run counts (port of pycocotools rleFrString)."""
    counts: list[int] = []
    p = 0
    while p < len(s):
        x, k, more = 0, 0, True
        while more:
            c = ord(s[p]) - 48
            x |= (c & 0x1F) << (5 * k)
            more = bool(c & 0x20)
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if len(counts) > 2:
            x += counts[-2]
        counts.append(x)
    return counts


def rle_to_mask(rle: dict) -> np.ndarray:
    h, w = rle["size"]
    counts = rle["counts"]
    if isinstance(counts, (str, bytes)):
        counts = decode_rle_counts(counts.decode() if isinstance(counts, bytes) else counts)
    flat = np.zeros(h * w, dtype=bool)
    pos, val = 0, False
    for c in counts:
        if val:
            flat[pos:pos + c] = True
        pos += c
        val = not val
    return flat.reshape((w, h)).T          # COCO RLE is column-major


def segmentation_to_mask(seg, width: int, height: int) -> np.ndarray:
    """COCO segmentation (polygon list, RLE dict, or YOLO-seg polygon list) -> HxW bool."""
    if isinstance(seg, dict):
        return rle_to_mask(seg)
    return polygons_to_mask(seg, width, height)
