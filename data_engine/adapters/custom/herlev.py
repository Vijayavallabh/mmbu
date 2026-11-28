"""Herlev / DTU Pap smear database adapter (registry herlev_pap_smear; download_group herlev).

Layout (verified 2026-11-28 on smear2005.zip from the MDE-Lab downloads page; member review recorded in fetch_config
herlev.extract), below <raw>/smear2005/'New database pictures'/ (adapter_args.root):
  <class folder>/<A>-<B>-<NNN>.BMP     917 RGB cell images, 40-768 x 32-439 px, one cell per image
  <class folder>/<A>-<B>-<NNN>-d.bmp   917 palette segmentation masks (CHAMP software output; not used)
with the seven class folders carcinoma_in_situ 150, light_dysplastic 182, moderate_dysplastic 146, normal_columnar 98,
normal_intermediate 70, normal_superficiel [sic] 74 and severe_dysplastic 197 (= NiSIS 2005/2006 Table 1). The release has
no split (the benchmark papers use k-fold cross-validation), so every image is official 'train'. A folder set other than
adapter_args.label_values, a file that is neither a cell image nor its mask, an image without its mask, or a per-class count
other than expected_counts raises before any image is opened.

Labels: the class folder through adapter_args.label_values (the archive's verbatim folder names = natives).

File names: <A>-<B>-<NNN> are three numbers that no source documents (A and B nine digits, B > A by 5-830; NNN a cell
counter). A is shared by up to 14 cells, A-B by up to 9 cells, and no A-B holds two classes. Cells re-saved from one capture
share A: of the 21 same-cell pairs the exhaustive search below links, 20 share A (B or NNN differ); A therefore joins
groups. Different cells under one A may carry different classes (39 of the 323 A values hold two adjacent grades, e.g.
severe dysplasia and carcinoma in situ): those are different cells of one smear, not a label conflict.

Near-duplicate links (same cell imaged twice; adapter_args.near_dup): every pair of images whose areas differ by at most
max_area_ratio is compared at one scale (all images come from one camera and microscope, so a re-crop keeps its pixel
scale): grey images at `scale` of full size; the central `template` box of the smaller image is searched over the larger
one by normalised cross-correlation (Lewis; FFT numerator, integral-image window norms), and at the best offset the mean
absolute RGB difference between template and window (the aligned residual) is measured. A pair is linked when NCC >=
min_ncc and residual <= max_residual. Calibration (2026-11-28, all 917 images, exhaustive): same-cell pairs (viewed) reach
NCC 0.88-0.997 with residuals 2.2-4.3; the closest different-cell pairs either have NCC < 0.85 (residual 4.15-4.73) or
residual >= 5.15 (NCC up to 0.97: grey nucleus templates of different cells look alike, their colours do not). Links are
cached in <raw>/_derived/near_dup_pairs.json (keyed by every image's relpath and md5 and by the settings).
Groups (split.group_key near_duplicate_cluster): union-find over the near-duplicate links, the shared A prefix and
byte-identical copies (md5; the smallest relpath is kept, skip:duplicate_image); a group is named by its smallest A.
Conflicting labels: a near-duplicate cluster (links and byte copies only, not the A prefix) whose images carry more than
one label is dropped whole and counted (conflicting_label_clusters, skip:conflicting_label_cluster).
The holdout is core's group hash (holdout_frac, keyed by the download group).
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image
from scipy.signal import fftconvolve

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.near_dup_tiers import _atomic_write, union_groups
from data_engine.guard import assert_not_quarantined

IMAGE = re.compile(r"^(?P<a>\d{9})-(?P<b>\d{9})-(?P<n>\d{3})\.BMP$")
MASK = re.compile(r"^\d{9}-\d{9}-\d{3}-d\.bmp$")
DEFAULT_NEAR_DUP = {"scale": 0.5, "template": 0.6, "max_area_ratio": 4.0, "min_ncc": 0.85, "max_residual": 4.5}


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def prefix_of(name: str) -> str:
    """'149143370' for 149143370-149143378-001.BMP (the first of the three file-name numbers)."""
    m = IMAGE.match(name)
    if not m:
        raise AdapterError(f"herlev: unexpected image name {name!r}")
    return m["a"]


def frame_of(name: str) -> str:
    """'149143370-149143378' for 149143370-149143378-001.BMP."""
    m = IMAGE.match(name)
    if not m:
        raise AdapterError(f"herlev: unexpected image name {name!r}")
    return f"{m['a']}-{m['b']}"


def list_images(root: Path, label_values: dict, expected: dict) -> list[tuple[str, Path]]:
    """[(native, image path)] of <root>/<class folder>/<A>-<B>-<NNN>.BMP, sorted. Raises on a folder set other than
    label_values, on any entry that is neither a cell image nor its '-d.bmp' mask, on an image without its mask (or a mask
    without its image), and on a per-class image count other than expected."""
    if not root.is_dir():
        raise AdapterError(f"herlev: {root} does not exist")
    folders = sorted(p.name for p in root.iterdir())
    if folders != sorted(label_values):
        raise AdapterError(f"herlev: {root} holds {folders}; expected exactly the class folders {sorted(label_values)}")
    out = []
    for folder in folders:
        native = label_values[folder]
        entries = sorted((root / folder).iterdir())
        bad = [p.name for p in entries if not p.is_file() or not (IMAGE.match(p.name) or MASK.match(p.name))]
        if bad:
            raise AdapterError(f"herlev: unexpected entries in {folder}/: {bad[:5]}")
        images = [p for p in entries if IMAGE.match(p.name)]
        stems = {p.name[:-4] for p in images}
        masks = {p.name[:-6] for p in entries if MASK.match(p.name)}
        if stems != masks:
            raise AdapterError(f"herlev: {folder}/ images without masks {sorted(stems - masks)[:3]} or masks without "
                               f"images {sorted(masks - stems)[:3]}")
        if len(images) != int(expected[native]):
            raise AdapterError(f"herlev: {folder} holds {len(images)} images, expected {expected[native]}")
        out += [(native, p) for p in images]
    return out


def _settings(cfg: dict | None) -> dict:
    s = {**DEFAULT_NEAR_DUP, **(cfg or {})}
    s = {k: float(s[k]) for k in DEFAULT_NEAR_DUP}
    if not (0 < s["scale"] <= 1 and 0 < s["template"] < 1 and s["max_area_ratio"] >= 1 and -1 <= s["min_ncc"] <= 1
            and s["max_residual"] > 0):
        raise ValueError(f"herlev near_dup settings out of range: {s}")
    return s


def _load(path: Path, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """(grey, rgb) float64 arrays of the image resized to `scale` (bilinear, at least 8 px a side)."""
    with Image.open(path) as im:
        rgb = im.convert("RGB")
    w, h = rgb.size
    small = rgb.resize((max(8, int(w * scale)), max(8, int(h * scale))), Image.BILINEAR) if scale < 1 else rgb
    return np.asarray(small.convert("L"), dtype=np.float64), np.asarray(small, dtype=np.float64)


def _integral(a: np.ndarray) -> np.ndarray:
    out = np.zeros((a.shape[0] + 1, a.shape[1] + 1), dtype=np.float64)
    out[1:, 1:] = a.cumsum(0).cumsum(1)
    return out


def _window_sums(ii: np.ndarray, th: int, tw: int) -> np.ndarray:
    """Sum over every th x tw window (valid positions) from an integral image."""
    return ii[th:, tw:] - ii[:-th, tw:] - ii[th:, :-tw] + ii[:-th, :-tw]


def match_pair(small: tuple, large: tuple, template: float) -> tuple[float, float] | None:
    """(NCC, aligned RGB residual) of the central `template` box of `small` searched over `large`, both (grey, rgb,
    integral grey, integral grey^2) at one scale; None when the template does not fit or is flat."""
    gs, cs = small[0], small[1]
    gl, cl, ii1, ii2 = large
    h, w = gs.shape
    th, tw = max(6, int(h * template)), max(6, int(w * template))
    if gl.shape[0] < th or gl.shape[1] < tw:
        return None
    y0, x0 = (h - th) // 2, (w - tw) // 2
    t = gs[y0:y0 + th, x0:x0 + tw]
    tz = t - t.mean()
    tn = float(np.sqrt((tz * tz).sum()))
    if tn < 1e-6:
        return None
    num = fftconvolve(gl, tz[::-1, ::-1], mode="valid")
    s1, s2 = _window_sums(ii1, th, tw), _window_sums(ii2, th, tw)
    ncc = num / (tn * np.sqrt(np.maximum(s2 - s1 * s1 / tz.size, 1e-6)))
    k = int(np.argmax(ncc))
    yy, xx = np.unravel_index(k, ncc.shape)
    resid = float(np.abs(cs[y0:y0 + th, x0:x0 + tw] - cl[yy:yy + th, xx:xx + tw]).mean())
    return float(ncc.flat[k]), resid


def crop_links(paths: dict[str, Path], md5s: dict[str, str], cfg: dict | None, cache: Path) -> list[list]:
    """[[relpath a, relpath b, NCC, residual], ...] (a < b) for every linked pair (module docstring), cached in `cache`,
    keyed by (relpath, md5) of every image and by the settings. Scores are rounded to 4 / 2 decimals before the test."""
    s = _settings(cfg)
    rels = sorted(paths)
    settings = {"method": "same-scale central-template NCC + aligned RGB residual", **s}
    images = [[r, md5s[r]] for r in rels]
    if cache.exists():
        c = json.loads(cache.read_text())
        if c.get("images") == images and c.get("settings") == settings:
            return c["pairs"]
    data = []
    for r in rels:
        g, c = _load(paths[r], s["scale"])
        data.append((g, c, _integral(g), _integral(g * g)))
    area = [d[0].size for d in data]
    pairs = []
    for i in range(len(rels)):
        for j in range(i + 1, len(rels)):
            if max(area[i], area[j]) / min(area[i], area[j]) > s["max_area_ratio"]:
                continue
            a, b = (i, j) if area[i] <= area[j] else (j, i)
            res = match_pair(data[a], data[b], s["template"])
            if res is None:
                continue
            ncc, resid = round(res[0], 4), round(res[1], 2)
            if ncc >= s["min_ncc"] and resid <= s["max_residual"]:
                pairs.append([rels[i], rels[j], ncc, resid])
    _atomic_write(cache, json.dumps({"settings": settings, "images": images, "pairs": pairs}, indent=0))
    return pairs


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if not ctx.usable("train"):              # every image is official train (no split in the release)
        return
    images = list_images(ctx.raw / a["root"], dict(a["label_values"]), a["expected_counts"])
    path_of = {p.relative_to(ctx.raw).as_posix(): p for _, p in images}
    native_of = {p.relative_to(ctx.raw).as_posix(): nat for nat, p in images}
    md5s = {rel: _md5(p) for rel, p in path_of.items()}

    first: dict[str, str] = {}
    copies = {}
    for rel in sorted(native_of):            # byte-identical copies: keep the smallest relpath
        if md5s[rel] in first:
            copies[rel] = first[md5s[rel]]
        else:
            first[md5s[rel]] = rel

    pairs = crop_links(path_of, md5s, a.get("near_dup"), ctx.raw / "_derived" / "near_dup_pairs.json")
    dup_links = [(x, y) for x, y, _, _ in pairs] + list(copies.items())
    cluster_of = union_groups(sorted(native_of), dup_links)          # same-cell clusters (conflict check)
    labels_of = defaultdict(set)
    for rel, c in cluster_of.items():
        labels_of[c].add(native_of[rel])
    conflicted = {c for c, labs in labels_of.items() if len(labs) > 1}

    by_prefix = defaultdict(list)
    for rel in sorted(native_of):
        by_prefix[prefix_of(Path(rel).name)].append(rel)
    prefix_links = [(rels[0], r) for rels in by_prefix.values() for r in rels[1:]]
    root_of = union_groups(sorted(native_of), dup_links + prefix_links)
    name_of = {}
    for rel, r in root_of.items():           # a group is named by its smallest file-name prefix A
        p = prefix_of(Path(rel).name)
        name_of[r] = min(name_of.get(r, p), p)

    kept = [rel for rel in native_of if cluster_of[rel] not in conflicted and rel not in copies]
    size = Counter(root_of[rel] for rel in kept)                                   # records per group
    ctx.stats["near_dup_pairs"] += len(pairs)
    ctx.stats["near_dup_cross_prefix_pairs"] += sum(prefix_of(Path(x).name) != prefix_of(Path(y).name) for x, y, _, _ in pairs)
    ctx.stats["conflicting_label_clusters"] += len(conflicted)
    ctx.stats["groups"] += len(size)
    ctx.stats["records_in_multi_record_groups"] += sum(k for k in size.values() if k > 1)
    ctx.stats["largest_group"] = max(ctx.stats["largest_group"], max(size.values(), default=0))
    for nat, p in images:
        rel = p.relative_to(ctx.raw).as_posix()
        if cluster_of[rel] in conflicted:
            ctx.stats["skip:conflicting_label_cluster"] += 1
            continue
        if rel in copies:
            ctx.stats["skip:duplicate_image"] += 1
            continue
        with Image.open(p) as im:
            w, h = im.size
        g = root_of[rel]
        yield ctx.record(p, rel, "train", labels=[nat], size=[w, h], group_override=name_of[g], cluster_size=size[g],
                         frame=frame_of(p.name))
