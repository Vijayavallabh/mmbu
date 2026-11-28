"""Near-duplicate groups and class-folder records for object-crop datasets (download groups mhsma, hushem, smids).

Why not the long hash: the 1023-bit long DCT hash (data_engine.decontam.hashing.long_hash, used by arcade and kvasir_seg)
compares whole images position by position, so it is translation sensitive. Crops centred on one object differ mostly by
a few pixels of crop offset, and measured 2026-11-27 on MHSMA's 1,000 training crops a pure re-crop of one sperm (exact
pixel copy shifted by 1-2 px: x_128_train.npy #0835 and #0991, normalised cross-correlation 1.000 after the shift) sits
at long-hash distance 0.239, and visually identical pairs at 0.28-0.48, inside the bulk of unrelated pairs (0.25-0.40).

Shift-tolerant similarity (xcorr_pairs): every image is converted to grey, padded to a square with its mean grey value
(aspect kept), resized to res x res (bilinear), made zero-mean and unit-norm; the score of a pair is the maximum over
shifts |dy|, |dx| <= max_shift (in res pixels) of their cross-correlation (zero padding, FFT). It equals 1 for exact
shifted copies and stays high for the same object photographed twice. It also rises for different objects photographed
in the same orientation on a plain background, so the threshold (min_score) is set per dataset on the data, as for
arcade, by looking at the linked pairs and at the cluster sizes union-find produces (adapter_args.near_dup and the
module docstring of each dataset). Over-merging look-alikes is safe for the holdout (it only enlarges groups);
the threshold is kept below the point where chains grow large.

Groups (near_dup_groups): union-find over the linked pairs; a cluster's group is its smallest key. Pairs and settings are
cached in <raw>/_derived/<cache name>.json and recomputed when the image list or a setting changes, so every entry of one
download group (e.g. the four mhsma_* label spaces) reads the same clusters and core's holdout hash, keyed by the download
group, puts a cluster on the same side in all of them.
"""
from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path
from typing import Callable, Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import IMG_EXTS, AdapterError, Context
from data_engine.guard import assert_not_quarantined

NEAR_DUP_KEYS = {"res", "max_shift", "min_score"}


def _atomic_write(dst: Path, write) -> None:
    tmp = dst.with_name(f"{dst.stem}.{os.getpid()}.tmp{dst.suffix}")
    write(tmp)
    tmp.replace(dst)


def prepare(grey: np.ndarray, res: int) -> np.ndarray:
    """res x res float32 version of a 2-D grey array: padded to a square with its mean (centred), bilinear resize."""
    g = np.asarray(grey, dtype=np.float32)
    h, w = g.shape
    m = max(h, w)
    if h != w:
        sq = np.full((m, m), float(g.mean()), dtype=np.float32)
        sq[(m - h) // 2:(m - h) // 2 + h, (m - w) // 2:(m - w) // 2 + w] = g
        g = sq
    if m != res:
        g = np.asarray(Image.fromarray(g).resize((res, res), Image.BILINEAR), dtype=np.float32)   # float32 -> mode F
    return g


def xcorr_pairs(images: list[np.ndarray], res: int, max_shift: int, min_score: float,
                workers: int = 4) -> list[tuple[int, int, float]]:
    """[(i, j, score)] with i < j and score >= min_score (rounded to 4 decimals before the comparison, so the result
    does not hinge on the last float bits): the maximum normalised cross-correlation over shifts up to max_shift of the
    prepared (see prepare) zero-mean unit-norm images."""
    import scipy.fft as sfft
    if not 0 <= max_shift < res:
        raise AdapterError(f"near_dup max_shift must be in 0..{res - 1}, not {max_shift}")
    n = len(images)
    if n < 2:
        return []
    a = np.stack([prepare(g, res) for g in images]).astype(np.float32)
    a -= a.mean(axis=(1, 2), keepdims=True)
    norm = np.sqrt((a.astype(np.float64) ** 2).sum(axis=(1, 2), keepdims=True)).astype(np.float32)
    a /= np.where(norm > 0, norm, 1.0)
    size = 2 * res
    spec = sfft.rfft2(a, s=(size, size), workers=workers)
    rows = np.r_[np.arange(0, max_shift + 1), np.arange(size - max_shift, size)]     # shifts 0..S and -S..-1
    out = []
    block = max(1, int(2 ** 22 // (size * size)))                                   # ~16 MB of float32 per block
    for i in range(n - 1):
        for j0 in range(i + 1, n, block):
            j1 = min(n, j0 + block)
            corr = sfft.irfft2(spec[i][None] * np.conj(spec[j0:j1]), s=(size, size), workers=workers)
            best = corr[:, rows][:, :, rows].reshape(j1 - j0, -1).max(axis=1)
            for k in np.nonzero(np.round(best, 4) >= min_score)[0]:
                out.append((i, j0 + int(k), round(float(best[k]), 4)))
    return out


def union_groups(keys: list[str], pairs) -> dict[str, str]:
    """{key: group}: union-find over (key a, key b, ...) links; a cluster's group is its smallest key."""
    parent = {k: k for k in keys}

    def find(k: str) -> str:
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for a, b, *_ in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return {k: find(k) for k in keys}


def check_near_dup(cfg) -> dict:
    """adapter_args.near_dup as {res: int, max_shift: int, min_score: float}; raises on anything else."""
    if not isinstance(cfg, dict) or set(cfg) != NEAR_DUP_KEYS:
        raise AdapterError(f"adapter_args.near_dup needs exactly {sorted(NEAR_DUP_KEYS)}; got {cfg!r}")
    res, shift, score = cfg["res"], cfg["max_shift"], cfg["min_score"]
    if not (isinstance(res, int) and res >= 8 and isinstance(shift, int) and 0 <= shift < res
            and isinstance(score, (int, float)) and 0 < float(score) <= 1):
        raise AdapterError(f"adapter_args.near_dup out of range: {cfg!r}")
    return {"res": res, "max_shift": shift, "min_score": float(score)}


def near_dup_groups(keys: list[str], load: Callable[[str], np.ndarray], cfg: dict, cache: Path,
                    stats: Counter | None = None) -> tuple[dict[str, str], list]:
    """({key: group}, [[a, b, score], ...]) for the images `keys` (load(key) -> 2-D grey array), linked when their
    shift-tolerant similarity (xcorr_pairs) reaches cfg min_score. The pairs are cached in `cache` with the settings and
    the key list; a cache that differs in either is recomputed."""
    keys = sorted(keys)
    settings = {"method": "xcorr", **check_near_dup(cfg)}
    pairs = None
    if cache.exists():
        c = json.loads(cache.read_text())
        if c.get("settings") == settings and c.get("images") == keys:
            pairs = c["pairs"]
    if pairs is None:
        found = xcorr_pairs([load(k) for k in keys], settings["res"], settings["max_shift"], settings["min_score"])
        pairs = [[keys[i], keys[j], s] for i, j, s in found]
        groups = union_groups(keys, pairs)
        size = Counter(groups.values())
        payload = {"settings": settings, "images": keys, "pairs": pairs,
                   "clusters": {g: sorted(k for k in keys if groups[k] == g) for g, n in sorted(size.items()) if n > 1}}
        cache.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write(cache, lambda p: p.write_text(json.dumps(payload, indent=0)))
    groups = union_groups(keys, pairs)
    if stats is not None:
        size = Counter(groups.values())
        stats["near_dup_pairs"] += len(pairs)
        stats["near_dup_clusters"] += sum(1 for n in size.values() if n > 1)
        stats["near_dup_clustered_images"] += sum(n for n in size.values() if n > 1)
        stats["near_dup_largest_cluster"] = max(stats["near_dup_largest_cluster"], max(size.values(), default=0))
    return groups, pairs


def grey(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("L"), dtype=np.float32)


def class_folder_records(ctx: Context, tag: str) -> Iterator[dict]:
    """Records of a dataset without official splits whose images sit in one folder per class below adapter_args.root:
    every folder must be a key of label_values (a value null drops the folder), every file an image, and the per-native
    counts must equal expected_counts (any difference raises: layout drift or a partial extraction). Every image is
    official 'train' (split.official none), decided before any file is opened; groups are near-duplicate clusters
    (near_dup_groups, cached in <raw>/_derived/near_dup_xcorr.json)."""
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    root = ctx.raw / a["root"]
    label_values = {str(k): v for k, v in (a.get("label_values") or {}).items()}
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    bad = sorted(str(v) for v in label_values.values() if v is not None and v not in natives)
    if not label_values or bad:
        raise AdapterError(f"{tag}: label_values empty or mapping to non-natives {bad}")
    if not ctx.usable("train"):                  # no official split: every image is official train
        return
    folders = sorted(p for p in root.iterdir())
    unknown = [p.name for p in folders if p.name not in label_values]
    if unknown:
        raise AdapterError(f"{tag}: folders not in label_values (stop and review): {unknown}")
    items = []                                   # (relpath, path, native)
    for d in folders:
        if not d.is_dir():
            raise AdapterError(f"{tag}: unexpected file {d}")
        native = label_values[d.name]
        files = sorted(d.iterdir())
        for p in files:
            if not p.is_file() or p.suffix.lower() not in IMG_EXTS:
                raise AdapterError(f"{tag}: unexpected member {p}")
        if native is None:
            ctx.stats[f"skip:dropped_folder:{d.name}"] += len(files)
            continue
        items += [(p.relative_to(ctx.raw).as_posix(), p, native) for p in files]
    counts = Counter(n for _, _, n in items)
    expected = {str(k): int(v) for k, v in (a.get("expected_counts") or {}).items()}
    if dict(counts) != expected:
        raise AdapterError(f"{tag}: per-class counts {dict(sorted(counts.items()))} differ from expected_counts "
                           f"{dict(sorted(expected.items()))}")
    paths = {rel: p for rel, p, _ in items}
    groups, _ = near_dup_groups(list(paths), lambda r: grey(paths[r]), a["near_dup"],
                                ctx.raw / "_derived" / "near_dup_xcorr.json", ctx.stats)
    labels_of_group: dict[str, set] = {}
    for rel, _, native in items:
        labels_of_group.setdefault(groups[rel], set()).add(native)
    # one object filed under two classes (a cluster whose members carry different labels): no label is trusted, the
    # whole cluster is dropped (no supervision is better than wrong supervision)
    conflict = {g for g, labs in labels_of_group.items() if len(labs) > 1}
    ctx.stats["near_dup_clusters_label_conflict"] += len(conflict)
    for rel, p, native in items:
        if groups[rel] in conflict:
            ctx.stats["skip:near_dup_label_conflict"] += 1
            continue
        with Image.open(p) as im:
            size, mode = list(im.size), im.mode
        ctx.stats[f"mode:{mode}"] += 1
        yield ctx.record(p, rel, "train", labels=[native], size=size, group_override=groups[rel])
