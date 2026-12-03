"""KEH adapter: Kim's Eye Hospital glaucoma fundus crops ('Machine learn for glaucoma', Harvard Dataverse
doi:10.7910/DVN/1YRRAC, CC0 1.0); registry entry keh_glaucoma, download_group keh.

Layout (central directory of processed_data.zip, the record's only file, read 2026-12-02 by HTTP range requests on the
Dataverse download; no member data, only data_description.txt was read): data_description.txt and three class folders
at the archive root, written by `data_engine.download` into <raw>/keh/:
  normal_control/<n>.png      788
  early_glaucoma/<n>.png      289
  advanced_glaucoma/<n>.png   467
data_description.txt: 'Fundus photographs in this folder are pre-processed version of raw_data', '1) Scaled to have fixed
size of 800 pixels. 2) Cropped at the region of Optic nerve with size of 240 pixels.', 'collected from Kim's Eye Hospital'.

Checks before any record is yielded (scan): only the registered class folders (adapter_args.label_values) hold files,
apart from data_description.txt and macOS / Windows metadata; every file is '<n>.png'; per-class counts equal
adapter_args.expected_counts (the files per folder, copies included); a folder named like a test or validation split
anywhere below <raw> raises. The release has no split: every record is 'train'. Each kept image is opened once to check
its size against adapter_args.expected_size, or against its own size in adapter_args.size_exceptions ({'<class
folder>/<n>.png': [width, height]}: the release's two narrower crops, normal_control/584.png 237 x 240 and 732.png
227 x 240, measured 2026-12-03, are optic nerve head crops like the others, only narrower: viewed as tier-A QA); an
exception naming a crop that is not used raises.

Identical files (keep_distinct, after the split check; rule in identical_files.py): every crop is hashed (sha256) and
the groups of byte-identical crops must equal adapter_args.identical_groups (keys '<class folder>/<n>.png'). The central
directory shows 4 pairs, each filed under two classes (early_glaucoma/193, 194, 271 and 272.png = normal_control/706,
707, 781 and 782.png: equal size, compressed size and CRC-32). The release gives two answers for each of these crops, so
both copies of every pair are dropped; a group inside one class would keep its first crop. Pixel copies
(adapter_args.near_copies, identical_files.near_copies): the near-duplicate check of the build (2026-12-03) found one
crop saved twice with a few pixel values changed by 1, early_glaucoma/123.png and 289.png (one class), so 289.png is
dropped as well; each recorded group is decoded and checked at build time. The kept counts must equal
adapter_args.expected_kept_counts (normal_control 784, early_glaucoma 284, advanced_glaucoma 467: 1,535 crops).

Group: the image (no patient id is released; the paper counts one photograph per glaucoma patient but not for the
controls; the build's crop-tolerant check found a few eyes photographed twice, always under one class); holdout_frac 0
(registry split.notes).
"""
from __future__ import annotations

import os
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.identical_files import apply_rule, near_copies, sha256_file

NAME = re.compile(r"^(?P<n>\d+)\.png$")
SPLIT_DIR = re.compile(r"^(test|testing|val|valid|validation)$", re.I)
IGNORED = {"data_description.txt", ".DS_Store", "Thumbs.db"}


def _guard_no_split_dirs(raw: Path) -> None:
    for dirpath, dirnames, _ in os.walk(raw):
        for d in dirnames:
            if SPLIT_DIR.match(d):
                raise AdapterError(f"keh: {Path(dirpath, d)} is named like a test / validation split; the release has "
                                   "none, so this is not the registered layout")


def scan(ctx: Context) -> list[tuple[str, str]]:
    """[(relpath, native)] of every image, after the layout checks in the module docstring."""
    a = ctx.args
    root = ctx.raw / a.get("root", ".")
    values = {str(k): v for k, v in (a.get("label_values") or {}).items()}
    if not values:
        raise AdapterError("keh: adapter_args.label_values (folder -> native) is required")
    if not root.is_dir():
        raise AdapterError(f"keh: {root} is missing (extract processed_data.zip first)")
    _guard_no_split_dirs(ctx.raw)
    out = []
    for p in sorted(root.iterdir()):
        if p.name in IGNORED or p.name.startswith("._") or p.name in ("_derived", "_downloads", "download_log.jsonl"):
            continue
        if p.is_file():
            raise AdapterError(f"keh: unexpected file {p.name!r} at the archive root")
        if p.name not in values:
            raise AdapterError(f"keh: unexpected folder {p.name!r} (registered: {sorted(values)})")
        for f in sorted(p.iterdir(), key=lambda q: q.name):
            if f.name in IGNORED or f.name.startswith("._"):
                continue
            if not f.is_file() or not NAME.match(f.name):
                raise AdapterError(f"keh: unexpected member {p.name}/{f.name} (expected <n>.png)")
            out.append((f.relative_to(ctx.raw).as_posix(), values[p.name]))
    expected = a.get("expected_counts")
    if expected:
        got = Counter(native for _, native in out)
        if dict(got) != {k: int(v) for k, v in expected.items()}:
            raise AdapterError(f"keh: per-class counts {dict(got)} differ from expected_counts {expected}")
    return out


def keep_distinct(ctx: Context, items: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """The items that the identical-file rule and the recorded pixel copies keep (module docstring); every crop is
    hashed."""
    base = ctx.raw / ctx.args.get("root", ".")
    keys = {rel: (ctx.raw / rel).relative_to(base).as_posix() for rel, _ in items}
    digests = {keys[rel]: sha256_file(ctx.raw / rel) for rel, _ in items}
    labels = {keys[rel]: (native,) for rel, native in items}
    near = near_copies(ctx, "keh", {keys[rel]: ctx.raw / rel for rel, _ in items}, labels)
    kept, _ = apply_rule(ctx, "keh", digests, labels, near_drop=near)
    return [(rel, native) for rel, native in items if keys[rel] in kept]


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    items = scan(ctx)
    split = "train"                                       # no official split (registry split.official)
    if not ctx.usable(split):                             # before keep_distinct, which reads every crop
        return
    want = tuple(a["expected_size"]) if a.get("expected_size") else None
    base = ctx.raw / a.get("root", ".")
    exceptions = {str(k): tuple(int(x) for x in v) for k, v in (a.get("size_exceptions") or {}).items()}
    kept = keep_distinct(ctx, items)
    unknown = sorted(set(exceptions) - {(ctx.raw / rel).relative_to(base).as_posix() for rel, _ in kept})
    if unknown:
        raise AdapterError(f"keh: adapter_args.size_exceptions names crops that are not used: {unknown[:5]}")
    for rel, native in kept:
        path = ctx.raw / rel
        with Image.open(path) as im:
            size = im.size
        expect = exceptions.get((ctx.raw / rel).relative_to(base).as_posix(), want)
        if want and tuple(size) != expect:
            raise AdapterError(f"keh: {rel} is {size[0]} x {size[1]}, expected {expect[0]} x {expect[1]} "
                               "(data_description.txt: 240-pixel crops; adapter_args.size_exceptions)")
        if want and tuple(size) != want:
            ctx.stats["size_exception"] += 1
        ctx.stats[f"class:{native}"] += 1
        yield ctx.record(path, rel, split, labels=[native], size=list(size))
