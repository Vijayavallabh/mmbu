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
(training / MSV / calibration / RL images) are hashed as they are, plus their de-padded crop (candidate_hashes) and,
only for registry entries that opt in (`dedup.candidate_variants`), their re-crop and centre-crop variants
(candidate_variant_images). Only hashes are stored, never pixels.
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


# Candidate-side re-crop variants (opt-in per registry entry: `dedup.candidate_variants`; coordinator decision
# 2026-11-28, option a, for the mhsma_* entries). The long hash compares images position by position, so a benchmark
# copy cut from the same source image a few pixels away from the training crop (a re-crop), or its centre crop (MHSMA's
# x_64 files are centre 64 px crops of the 128 px crops), is missed: measured on the MHSMA training crops, a 2 px
# diagonal or any 3 px re-crop and every centre 64 px crop fall outside the standard rule (mhsma_acrosome notes). These
# variants move the candidate instead: the crop re-cut 1-3 px away (every offset of the grid), its centre crop, and the
# centre crop re-cut the same way. They are matched under the entry's calibrated cap (index.CandidateVariants), and
# only for entries that opt in.
def shift_offsets(shifts_px) -> list[tuple[int, int]]:
    """(dx, dy) of the re-crop variants: for each s in shifts_px every integer offset on the square ring
    max(|dx|, |dy|) == s (8 s offsets: axes, diagonals and the mixed offsets between them), row by row; [1, 2, 3] gives
    the 48 offsets of the 7 x 7 grid around (0, 0). The mixed offsets are needed: on the MHSMA crops a re-crop 1 px
    away from the nearest axis / diagonal variant still costs about 0.05-0.1 of long-hash distance (calibration
    2026-11-28)."""
    return [(dx, dy) for s in shifts_px for dy in range(-s, s + 1) for dx in range(-s, s + 1)
            if max(abs(dx), abs(dy)) == s]


def recrop(img: Image.Image, dx: int, dy: int) -> Image.Image:
    """The crop re-cut (dx, dy) px away, same size: out[y, x] = img[y + dy, x + dx], the uncovered 1-3 px border
    edge-replicated (MHSMA's backgrounds are plain grey, so the replicated border is close to the real one)."""
    a = np.asarray(img)
    h, w = a.shape[:2]
    rows, cols = np.clip(np.arange(h) + dy, 0, h - 1), np.clip(np.arange(w) + dx, 0, w - 1)
    return Image.fromarray(np.ascontiguousarray(a[rows][:, cols]))


def centre_crop(img: Image.Image, size: int, dx: int = 0, dy: int = 0) -> Image.Image | None:
    """The size x size window at the centre of img moved by (dx, dy) (MHSMA x_64 = x_128[32:96, 32:96]); None when the
    image is not larger than size along both sides or the window leaves the image."""
    w, h = img.size
    x0, y0 = (w - size) // 2 + dx, (h - size) // 2 + dy
    if w <= size or h <= size or x0 < 0 or y0 < 0 or x0 + size > w or y0 + size > h:
        return None
    return img.crop((x0, y0, x0 + size, y0 + size))


def candidate_variant_images(img: Image.Image, shifts_px, centre_crop_px: int | None) -> list[tuple[str, Image.Image]]:
    """[(name, image)] of the candidate-side variants, the image itself excluded: the re-crops at
    shift_offsets(shifts_px) ('recrop<dx><dy>'), then, when centre_crop_px is set, the centre crop ('centre<size>') and
    the centre crop re-cut at the same offsets ('centre<size><dx><dy>', real pixels: no border is replicated)."""
    img = img.convert("RGB")
    offsets = shift_offsets(shifts_px)
    out = [(f"recrop{dx:+d}{dy:+d}", recrop(img, dx, dy)) for dx, dy in offsets]
    if centre_crop_px:
        for dx, dy in [(0, 0)] + offsets:
            c = centre_crop(img, int(centre_crop_px), dx, dy)
            if c is not None:
                out.append((f"centre{int(centre_crop_px)}" + (f"{dx:+d}{dy:+d}" if (dx, dy) != (0, 0) else ""), c))
    return out


def candidate_variant_hashes(img: Image.Image, shifts_px, centre_crop_px: int | None
                             ) -> list[tuple[str, int, int, np.ndarray]]:
    """[(variant, phash, dhash, packed long hash uint8[128])] of candidate_variant_images."""
    return [(name, phash(v), dhash(v), np.packbits(long_hash(v)))
            for name, v in candidate_variant_images(img, shifts_px, centre_crop_px)]


def hamming(a: np.ndarray, b: int | np.ndarray) -> np.ndarray:
    return np.bitwise_count(np.bitwise_xor(np.asarray(a, dtype=np.uint64), np.asarray(b, dtype=np.uint64)))
