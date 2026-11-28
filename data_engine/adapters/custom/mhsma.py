"""MHSMA adapter (registry entries mhsma_acrosome, mhsma_head, mhsma_vacuole and mhsma_tail; download_group mhsma).

Layout (verified 2026-11-27 on the files fetched from GitHub soroushj/mhsma-dataset at commit 7b1a965; only the five
training refs exist on disk):
  _downloads/x_128_train.npy        uint8 (1000, 128, 128), one grey crop per sperm (values 45-194, mean 127.7); git blob
                                    sha1 7a6732aa... equal to the registered blob id
  _downloads/y_<part>_train.npy     uint8 (1000,), values 0 (normal) and 1 (abnormal) only, aligned by index; blob ids equal
                                    to the registered ones. Training counts equal the README distribution table:
                                    acrosome 699 / 301, head 727 / 273, vacuole 830 / 170, tail 954 / 46 (normal / abnormal)
  No *_valid.npy, *_test.npy or x_64_* file was fetched; if a file matching adapter_args.never_open is ever found below the
  raw dir, the adapter raises before anything is read (name check only).

Splits: every record is official 'train' (only the official training arrays are refs), decided before any array is read.

Records: one per crop and entry (adapter_args.mode names the y_<mode>_train.npy that labels it): the crop written once for
the group as a lossless 8-bit grey PNG <raw>/_derived/crops/<index:04d>.png (existing files are checked pixel for pixel
against the array and rewritten when they differ), relpath '_downloads/x_128_train.npy#<index:04d>', labels [y value as a
string], size [128, 128], index. The adapter checks both files' git blob sha1 (adapter_args.git_blob_sha1), the shapes,
dtypes and value sets, and the per-label counts against adapter_args.expected_counts; any difference raises.

Groups (split.group_key image): the release has no patient or sample ids, so the group is a near-duplicate cluster
(crop_groups.near_dup_groups: shift-tolerant normalised cross-correlation at the native 128 x 128, integer shifts up to 16
px; union-find; group = smallest relpath). Measured 2026-11-27 on the 1,000 crops: no byte-identical crops; two pairs are
exact pixel copies shifted by 1-2 px (#0422 / #0844 at 0.998, #0835 / #0991 at 0.997; at 64 x 64 the half-pixel shift
pulls the second down to 0.954, hence the native resolution), others are the same sperm in the same pose (e.g. #0757 /
#0840 at 0.982). Crops of different sperm in the same orientation also correlate highly on this plain grey background,
and union-find chains them as the threshold drops: largest cluster 2 at 0.97, 3 at 0.96, 9 at 0.95, 34 at 0.94, 145 at
0.93. min_score 0.95 is used: 69 linked pairs, 932 groups (888 single crops, 34 pairs, 7 triples, clusters of 6, 8 and 9
crops of same-orientation heads, i.e. look-alikes merged on the safe side). The pairs are cached in
<raw>/_derived/near_dup_xcorr.json. Core's holdout hash is keyed by the download group 'mhsma', and the four entries share
the crops, near_dup settings and holdout_frac (tests/test_mhsma_adapter.py checks the registry), so a crop is on the same
side in all four label spaces.
"""
from __future__ import annotations

import fnmatch
import hashlib
import os
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.crop_groups import near_dup_groups
from data_engine.guard import assert_not_quarantined

MODES = ("acrosome", "head", "vacuole", "tail")
IMAGES = "_downloads/x_128_train.npy"
SHAPE = (1000, 128, 128)                 # default of adapter_args.shape (the README: 1,000 training crops of 128 x 128)


def git_blob_sha1(path: Path) -> str:
    """`git hash-object` of a file: sha1 of 'blob <size>\\0' + content."""
    h = hashlib.sha1(b"blob %d\0" % path.stat().st_size)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def forbidden_files(raw: Path, never_open) -> list[str]:
    """Relative paths below raw (except _derived/) whose name or path matches a never_open glob; names only."""
    hits = []
    for dirpath, dirnames, filenames in os.walk(raw):
        if Path(dirpath) == raw and "_derived" in dirnames:
            dirnames.remove("_derived")
        for fn in filenames:
            rel = Path(dirpath, fn).relative_to(raw).as_posix()
            if any(fnmatch.fnmatch(fn, g) or fnmatch.fnmatch(rel, g) for g in never_open):
                hits.append(rel)
    return sorted(hits)


def load_arrays(raw: Path, mode: str, blobs: dict, shape: tuple = SHAPE) -> tuple[np.ndarray, np.ndarray]:
    """(x uint8 `shape`, y uint8 (shape[0],)) after the blob, shape, dtype and value checks."""
    files = {"x": raw / IMAGES, "y": raw / f"_downloads/y_{mode}_train.npy"}
    for p in files.values():
        want = blobs.get(p.name)
        if not want:
            raise AdapterError(f"mhsma: adapter_args.git_blob_sha1 has no entry for {p.name}")
        got = git_blob_sha1(p)
        if got != want:
            raise AdapterError(f"mhsma: {p.name} has git blob sha1 {got}, registered {want}")
    x = np.load(files["x"], allow_pickle=False)
    y = np.load(files["y"], allow_pickle=False)
    if x.shape != shape or x.dtype != np.uint8:
        raise AdapterError(f"mhsma: x_128_train.npy is {x.dtype} {x.shape}, expected uint8 {shape}")
    if y.shape != shape[:1] or y.dtype != np.uint8:
        raise AdapterError(f"mhsma: {files['y'].name} is {y.dtype} {y.shape}, expected uint8 {shape[:1]}")
    odd = sorted(set(np.unique(y).tolist()) - {0, 1})
    if odd:
        raise AdapterError(f"mhsma: {files['y'].name} holds values other than 0 / 1: {odd}")
    return x, y


def write_crop(crop: np.ndarray, dst: Path) -> None:
    """Lossless 8-bit grey PNG of one crop; an existing file is kept only when its pixels equal the crop."""
    if dst.exists():
        with Image.open(dst) as im:
            if im.mode == "L" and np.array_equal(np.asarray(im), crop):
                return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(np.ascontiguousarray(crop)).save(tmp, format="PNG")         # uint8 2-D -> mode L
    tmp.replace(dst)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    mode = a.get("mode")
    if mode not in MODES:
        raise AdapterError(f"mhsma: adapter_args.mode must be one of {MODES}, not {mode!r}")
    hits = forbidden_files(ctx.raw, a.get("never_open") or [])
    if hits:
        raise AdapterError(f"mhsma: official validation / test files are on disk (never refs): {hits[:5]}")
    if not ctx.usable("train"):                  # every crop is official train, decided before any array is read
        return
    shape = tuple(int(v) for v in a.get("shape") or SHAPE)
    if len(shape) != 3:
        raise AdapterError(f"mhsma: adapter_args.shape must be [n, height, width], not {a.get('shape')!r}")
    x, y = load_arrays(ctx.raw, mode, {str(k): str(v) for k, v in (a.get("git_blob_sha1") or {}).items()}, shape)
    lv = {str(k): v for k, v in (a.get("label_values") or {}).items()}
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    if set(lv) != {"0", "1"} or any(v not in natives for v in lv.values()):
        raise AdapterError(f"mhsma: label_values must map '0' and '1' to registry natives, got {lv}")
    labels = [lv[str(int(v))] for v in y]
    counts = Counter(labels)
    expected = {str(k): int(v) for k, v in ((a.get("expected_counts") or {}).get("train") or {}).items()}
    if dict(counts) != expected:
        raise AdapterError(f"mhsma: {mode} training counts {dict(sorted(counts.items()))} differ from expected_counts "
                           f"{dict(sorted(expected.items()))}")
    crops = ctx.raw / "_derived" / "crops"
    rel = [f"{IMAGES}#{i:04d}" for i in range(len(x))]
    groups, _ = near_dup_groups(rel, lambda r: x[int(r.rsplit("#", 1)[1])], a["near_dup"],
                                ctx.raw / "_derived" / "near_dup_xcorr.json", ctx.stats)
    for i in range(len(x)):
        dst = crops / f"{i:04d}.png"
        write_crop(x[i], dst)
        ctx.stats[f"label:{labels[i]}"] += 1
        yield ctx.record(dst, rel[i], "train", labels=[labels[i]], size=[shape[2], shape[1]],
                         group_override=groups[rel[i]], index=i)
