"""Perceptual hashes for decontamination (feat-012; docs/compliance.md section 4).

- 64-bit pHash (DCT) and dHash (gradient): near-exact signal only. In homogeneous medical data (same scanner,
  same anatomy) they collide for different images (measured: 0.6-5% of hard-negative pairs within 10/12 bits),
  so they cannot decide matches on their own against ~1e5 references.
- 1023-bit long DCT hash (32x32 low-frequency coefficients of a 128x128 downsample, median-thresholded):
  the deciding signal (measured on synthetic same-family scans: positives <= 0.24 normalized Hamming, hard
  negatives >= 0.33). Brute force via +/-1 matrix products is cheap (index.py).
Reference-side variants undo what benchmark builders do to source images: right/bottom black padding
(pad_to_512), drawn region overlays (boxes / mask contours in saturated primaries) and, since 2026-11-26 (user
approval; docs/research/volumetric_slicing_2026-11-26.md: MMBU shows 90-degree-rotated CT and transposed MRI slices),
any rotation / flip: the 7 non-identity dihedral transforms (DIHEDRAL) of each distinct de-overlaid base image
(dihedral_bases: raw, depad when it crops something, depad_nooverlay when overlays were found), so a copy that was
rotated / flipped / transposed before or after padding and overlay drawing still meets its source. Candidates
(training / MSV / calibration / RL images) are hashed as they are. Only hashes are stored, never pixels.
"""
from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.fft import dctn

REFERENCE_VARIANTS = ("raw", "depad", "nooverlay", "depad_nooverlay")
# The dihedral group D4 minus the identity (PIL transposes are lossless pixel permutations).
DIHEDRAL = {"r90": Image.Transpose.ROTATE_90, "r180": Image.Transpose.ROTATE_180, "r270": Image.Transpose.ROTATE_270,
            "fliplr": Image.Transpose.FLIP_LEFT_RIGHT, "fliptb": Image.Transpose.FLIP_TOP_BOTTOM,
            "transpose": Image.Transpose.TRANSPOSE, "transverse": Image.Transpose.TRANSVERSE}
DIHEDRAL_BASES = ("raw", "depad", "depad_nooverlay")      # default reference bases that get the 7 transforms


def _gray(img: Image.Image, size: tuple[int, int]) -> np.ndarray:
    return np.asarray(img.convert("L").resize(size, Image.LANCZOS), dtype=np.float32)


def _bits_to_int(bits: np.ndarray) -> int:
    out = 0
    for b in bits.ravel():
        out = (out << 1) | int(bool(b))
    return out


def dhash(img: Image.Image) -> int:
    g = _gray(img, (9, 8))
    return _bits_to_int(g[:, 1:] > g[:, :-1])


def phash(img: Image.Image) -> int:
    g = _gray(img, (32, 32))
    c = dctn(g, norm="ortho")[:8, :8]
    med = np.median(c.ravel()[1:])                 # exclude the DC term from the threshold
    return _bits_to_int(c > med)


def depad(img: Image.Image, thresh: int = 8) -> Image.Image:
    """Crop right/bottom near-black padding (pad_to_512 leaves the original at the top-left)."""
    a = np.asarray(img.convert("L"))
    rows = np.nonzero(a.max(axis=1) > thresh)[0]
    cols = np.nonzero(a.max(axis=0) > thresh)[0]
    if len(rows) == 0 or len(cols) == 0:
        return img
    return img.crop((0, 0, int(cols[-1]) + 1, int(rows[-1]) + 1))


def overlay_mask(img: Image.Image) -> np.ndarray:
    """Pixels that look like drawn annotation strokes: saturated red / green / blue / yellow / cyan / magenta."""
    a = np.asarray(img.convert("RGB")).astype(np.int16)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    hi, lo = 190, 70
    m = ((r >= hi) & (g <= lo) & (b <= lo)) | ((g >= hi) & (r <= lo) & (b <= lo)) | ((b >= hi) & (r <= lo) & (g <= lo))
    m |= ((r >= hi) & (g >= hi) & (b <= lo)) | ((g >= hi) & (b >= hi) & (r <= lo)) | ((r >= hi) & (b >= hi) & (g <= lo))
    return m


def suppress_overlay(img: Image.Image) -> Image.Image:
    """Inpaint overlay-coloured strokes (dilated by 1 px for anti-aliased edges) with the nearest non-overlay
    pixel (Euclidean distance transform indices); thin box/contour strokes vanish, image content stays."""
    m = overlay_mask(img)
    a = np.asarray(img.convert("RGB"))
    if not m.any():
        return Image.fromarray(a)
    m = ndimage.binary_dilation(m, iterations=1)
    if m.all():
        return Image.fromarray(a)
    _, (iy, ix) = ndimage.distance_transform_edt(m, return_indices=True)
    return Image.fromarray(a[iy, ix])


def variants(img: Image.Image, reference: bool, dihedral_bases: tuple[str, ...] | None = DIHEDRAL_BASES
             ) -> list[tuple[str, Image.Image]]:
    """[(name, image)]. Candidates: the image itself. References: raw, depad, (nooverlay, depad_nooverlay), plus the 7
    non-identity dihedral transforms '<base>@<op>' of each base in dihedral_bases that exists and differs from the bases
    before it (depad only when it cropped something; depad_nooverlay only when overlay strokes were found). None or ()
    switches the dihedral variants off."""
    img = img.convert("RGB")
    if not reference:
        return [("raw", img)]
    dp = depad(img)
    out = [("raw", img), ("depad", dp)]
    if overlay_mask(img).mean() > 0.0005:
        out += [("nooverlay", suppress_overlay(img)), ("depad_nooverlay", suppress_overlay(dp))]
    have = dict(out)
    bases = []
    for b in dihedral_bases or ():
        if b not in have or (b == "depad" and dp.size == img.size):
            continue
        bases.append(b)
    for b in bases:
        out += [(f"{b}@{op}", have[b].transpose(t)) for op, t in DIHEDRAL.items()]
    return out


LONG_N, LONG_SIDE = 32, 128
LONG_BITS = LONG_N * LONG_N - 1


def long_hash(img: Image.Image) -> np.ndarray:
    """1023-bit DCT hash as a bool vector (DC term dropped)."""
    g = np.asarray(img.convert("L").resize((LONG_SIDE, LONG_SIDE), Image.LANCZOS), dtype=np.float32)
    c = dctn(g, norm="ortho")[:LONG_N, :LONG_N].ravel()[1:]
    return c > np.median(c)


def hash_image(img: Image.Image, reference: bool = False, dihedral_bases: tuple[str, ...] | None = DIHEDRAL_BASES
               ) -> list[tuple[str, int, int, np.ndarray]]:
    """[(variant, phash, dhash, packed long hash uint8[128])]."""
    return [(name, phash(v), dhash(v), np.packbits(long_hash(v))) for name, v in variants(img, reference, dihedral_bases)]


# Candidate-side de-padded hash (2026-11-26): a benchmark copy padded right/bottom with black (pad_to_512) is undone on
# the reference side by depad(), but depad also crops the image's OWN black right/bottom border (MRI/CT background,
# endoscopy and fundus masks), so the reference crop no longer frames what the training image frames. Cropping the
# candidate the same way restores the match: depad(candidate) ~ depad(benchmark copy). Added only when depad crops
# something and leaves at least CANDIDATE_DEPAD_MIN px per side.
CANDIDATE_DEPAD_MIN = 16


def candidate_hashes(img: Image.Image) -> list[tuple[str, int, int, np.ndarray]]:
    """Candidate (training / MSV / calibration / RL image) hashes: the image as it is ('raw', first) plus its de-padded
    crop ('depad') when that differs."""
    img = img.convert("RGB")
    out = [("raw", img)]
    dp = depad(img)
    if dp.size != img.size and min(dp.size) >= CANDIDATE_DEPAD_MIN:
        out.append(("depad", dp))
    return [(name, phash(v), dhash(v), np.packbits(long_hash(v))) for name, v in out]


def hamming(a: np.ndarray, b: int | np.ndarray) -> np.ndarray:
    return np.bitwise_count(np.bitwise_xor(np.asarray(a, dtype=np.uint64), np.asarray(b, dtype=np.uint64)))
