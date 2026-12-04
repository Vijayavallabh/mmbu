"""BBBC005 adapter (Broad Bioimage Benchmark Collection, 'Synthetic cells', BBBC005v1, CC0 1.0); registry entries
bbbc005_stain, bbbc005_focus and bbbc005_cells, download_group bbbc005.

Layout (central directories of BBBC005_v1_images.zip and BBBC005_v1_ground_truth.zip, read 2026-12-03 by HTTP range
requests; no member data), written by `data_engine.download` into <raw>/bbbc005/:
  BBBC005_v1_images/SIMCEPImages_<row><col>_C<cells>_F<blur>_s<sample>_w<stain>.TIF        19,200 images, 696 x 520
  BBBC005_v1_ground_truth/<the same names, F1 only>                                         1,200 foreground masks
The ground-truth zip holds the same 1,200 masks twice (synthetic_2_ground_truth/ = BBBC005_v1_ground_truth/: equal names,
sizes and CRC-32); fetch_config bbbc005.extract never writes the copy or the archives' .htaccess files.
Name fields (BBBC005 page): the 384-well plate row A-P is the blur level F (1, 4, 7, ... 48: adapter_args.rows_to_blur),
the column 1-24 the simulated cell count C (1, 5, 10, ... 100: adapter_args.cols_to_count), sample s 1-25, stain w.
'The images with F1 in the filename are classified as fully in-focus'; ground truth for foreground/background
segmentation exists for them (white = foreground).

Stain w: the page's legend reads '1 = cell body stain, 2 = nuclei stain', but the files show the reverse (member review
of 2026-12-04, numbers and tier-A sheets): in each of the 600 in-focus simulated fields the w1 objects are small round
blobs (one-cell fields: 519-848 px) at the positions of the w2 objects, which are large irregular shapes (1,953-3,887 px)
that touch and merge as the count grows; the w1 foreground is 21-36 % of the w2 foreground and lies inside it (>= 99.07 %
of its pixels). Nuclei sit inside their cell bodies, so w1 is the nuclei stain and w2 the cell body stain (as in BBBC006,
whose nuclei and cell areas the page says the simulation matched: w1 Hoechst, w2 phalloidin). adapter_args.stains records
the mapping ({"1": nuclei, "2": cell body}); in the modes that use it (stain, cells) stain_check verifies every field
against it before any record is yielded, so a swapped mapping or a release with the stains the other way round stops the
adapter.

Checks before any record is yielded (scan): the images folder holds exactly the full grid of names (rows x columns x
samples x stains, row <-> blur and column <-> count as registered), the ground-truth folder exactly the F1 names, and no
other file (OS metadata and the downloader's own files aside); a folder named like a test or validation split raises (the
release has no split: every record is 'train'). Then, for the files this mode reads, the sorted lines
'<member>\t<bytes>\t<crc32>' of the extracted files must hash (sha256) to adapter_args.members_digest, the digest of the
same lines in the central directories read at registration: the Broad publishes no checksum, so this pins the release.

Group (holdout and dedup): the simulated field C<cells>_s<sample>, which holds both stains and all 16 blur levels of
sample s at count C, identical across the three entries (shared download group). If the blurred images are filtered
copies of one simulated population per count and sample (the page: blur 'simulated by applying Gaussian filters to the
images'), no blurred copy of a held-out field trains; if they are independent simulations, the group is only coarser.

Modes (adapter_args.mode):
  stain  the F1 images; label 'nuclei stain' (w1) or 'cell body stain' (w2) (adapter_args.stains)
  focus  all images; label 'in focus' (F1) or 'out of focus' (F > 1)
  cells  the F1 images with their foreground mask (binarized at 128, written as a 0/1 PNG to <work>/masks/) and the
         simulated count; label 'nucleus' (w1: the nuclei are the foreground) or 'cells' (w2: the cell bodies are)
"""
from __future__ import annotations

import hashlib
import os
import re
import zlib
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context

NAME = re.compile(r"^SIMCEPImages_(?P<row>[A-P])(?P<col>\d\d)_C(?P<c>\d+)_F(?P<f>\d+)_s(?P<s>\d\d)_w(?P<w>[12])\.TIF$")
SPLIT_DIR = re.compile(r"^(test|testing|val|valid|validation)$", re.I)
IGNORED = {".DS_Store", "Thumbs.db", ".htaccess"}
OWN = {"_derived", "_downloads", "download_log.jsonl"}
MODES = ("stain", "focus", "cells")
KINDS = {"nuclei": ("nuclei stain", "nucleus"), "cell body": ("cell body stain", "cells")}   # -> (stain native, object native)
STAIN_MAX_AREA_RATIO = 0.6    # nuclei / cell body foreground per field (release: 0.21-0.36 in 600 / 600 fields)
STAIN_MIN_INSIDE = 0.95       # share of the nuclei foreground inside the cell body foreground (release: >= 0.9907)


def stain_kinds(a: dict) -> dict[str, str]:
    """{'1': 'nuclei' | 'cell body', '2': the other} from adapter_args.stains (the w field -> what the image shows)."""
    s = {str(k): str(v) for k, v in (a.get("stains") or {}).items()}
    if set(s) != {"1", "2"} or sorted(s.values()) != sorted(KINDS):
        raise AdapterError(f"bbbc005: adapter_args.stains must map the w fields 1 and 2 to {sorted(KINDS)}, not {s}")
    return s


def grid_names(a: dict) -> set[str]:
    rows = {str(k): int(v) for k, v in (a.get("rows_to_blur") or {}).items()}
    cols = {int(k): int(v) for k, v in (a.get("cols_to_count") or {}).items()}
    n = int(a.get("samples") or 0)
    if not rows or not cols or n < 1:
        raise AdapterError("bbbc005: adapter_args.rows_to_blur, cols_to_count and samples are required")
    return {f"SIMCEPImages_{r}{c:02d}_C{cols[c]}_F{rows[r]}_s{s:02d}_w{w}.TIF"
            for r in rows for c in cols for s in range(1, n + 1) for w in (1, 2)}


def _files(folder: Path) -> set[str]:
    if not folder.is_dir():
        raise AdapterError(f"bbbc005: {folder} is missing (extract the archives first)")
    out = set()
    for p in folder.iterdir():
        if p.name in IGNORED or p.name.startswith("."):
            continue                                      # .htaccess, OS metadata and other hidden files
        if not p.is_file():
            raise AdapterError(f"bbbc005: unexpected folder {p.relative_to(folder.parent)}")
        out.add(p.name)
    return out


def _guard(raw: Path, allowed: set[str]) -> None:
    for p in raw.iterdir():
        if p.name in OWN or p.name in allowed or p.name in IGNORED or p.name.startswith(".") or p.name == "__MACOSX":
            continue
        raise AdapterError(f"bbbc005: unexpected {p.name!r} below {raw} (synthetic_2_ground_truth is never extracted)")
    for dirpath, dirnames, _ in os.walk(raw):
        if Path(dirpath) == raw:
            dirnames[:] = [d for d in dirnames if d not in OWN]
        for d in dirnames:
            if SPLIT_DIR.match(d):
                raise AdapterError(f"bbbc005: {Path(dirpath, d)} is named like a test / validation split; the release "
                                   "has none")


def scan(ctx: Context) -> tuple[list[str], set[str]]:
    """(the image names, the ground-truth names), after the layout checks of the module docstring."""
    a = ctx.args
    images_dir, gt_dir = a.get("images_dir", "BBBC005_v1_images"), a.get("ground_truth_dir", "BBBC005_v1_ground_truth")
    _guard(ctx.raw, {images_dir, gt_dir})
    want = grid_names(a)
    have = _files(ctx.raw / images_dir)
    if have != want:
        raise AdapterError(f"bbbc005: images differ from the registered grid: {len(have - want)} unexpected (e.g. "
                           f"{sorted(have - want)[:3]}), {len(want - have)} missing (e.g. {sorted(want - have)[:3]})")
    f1 = {n for n in want if NAME.match(n)["f"] == "1"}
    gt = _files(ctx.raw / gt_dir)
    if gt != f1:
        raise AdapterError(f"bbbc005: ground-truth names differ from the F1 images: {len(gt - f1)} unexpected, "
                           f"{len(f1 - gt)} missing")
    return sorted(want), gt


def _crc32(path: Path) -> str:
    crc = 0
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            crc = zlib.crc32(block, crc)
    return f"{crc & 0xFFFFFFFF:08x}"


def members_digest(raw: Path, rels: list[str]) -> str:
    """sha256 of the sorted '<member>\t<bytes>\t<crc32>' lines of the given extracted files (paths relative to raw)."""
    lines = sorted(f"{r}\t{(raw / r).stat().st_size}\t{_crc32(raw / r)}" for r in rels)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def verify(ctx: Context, key: str, rels: list[str]) -> None:
    want = (ctx.args.get("members_digest") or {}).get(key)
    if not want:
        raise AdapterError(f"bbbc005: adapter_args.members_digest.{key} is required")
    got = members_digest(ctx.raw, rels)
    if got != want:
        raise AdapterError(f"bbbc005: the extracted {key} files do not match the central directory read at registration "
                           f"(digest {got[:12]} != {want[:12]}): a changed release or a damaged extraction")
    ctx.stats[f"verified:{key}"] += len(rels)


def _fg(path: Path) -> np.ndarray:
    with Image.open(path) as g:
        return np.asarray(g.convert("L")) >= 128


def stain_check(ctx: Context, gt_dir: str, gt: set[str], kinds: dict[str, str]) -> None:
    """Every in-focus simulated field: the foreground of its nuclei-stain image's ground truth must be smaller than
    (<= STAIN_MAX_AREA_RATIO of) and lie inside (>= STAIN_MIN_INSIDE of its pixels) the foreground of its cell-body-stain
    image's ground truth, as nuclei sit inside their cells (module docstring). A field whose nuclei mask is empty gives
    no evidence and is counted, not judged (none in the release); any other field outside the bounds stops the adapter."""
    nuc = next(w for w, k in kinds.items() if k == "nuclei")
    body = next(w for w, k in kinds.items() if k == "cell body")
    for n in sorted(x for x in gt if x.endswith(f"_w{nuc}.TIF")):
        other = n[: -len(f"w{nuc}.TIF")] + f"w{body}.TIF"
        if other not in gt:
            raise AdapterError(f"bbbc005: {n} has no ground truth of the other stain ({other})")
        fn, fb = _fg(ctx.raw / gt_dir / n), _fg(ctx.raw / gt_dir / other)
        an, ab = int(fn.sum()), int(fb.sum())
        if an == 0:
            ctx.stats["stain_check:empty_nuclei_mask"] += 1
            continue
        ratio, inside = an / max(ab, 1), float((fn & fb).sum()) / an
        if ab == 0 or ratio > STAIN_MAX_AREA_RATIO or inside < STAIN_MIN_INSIDE:
            raise AdapterError(f"bbbc005: {n} / {other}: the w{nuc} foreground is {ratio:.2f} of the w{body} foreground "
                               f"and {inside:.3f} inside it (needs <= {STAIN_MAX_AREA_RATIO} and >= {STAIN_MIN_INSIDE}): "
                               "adapter_args.stains does not match the release (stains swapped?)")
        ctx.stats["stain_check:fields"] += 1


def _atomic_save(arr: np.ndarray, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(arr).save(tmp, format="PNG")
    os.replace(tmp, dst)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    mode = a.get("mode")
    if mode not in MODES:
        raise AdapterError(f"bbbc005: adapter_args.mode must be one of {MODES}, not {mode!r}")
    kinds = stain_kinds(a) if mode in ("stain", "cells") else None     # before anything is read
    names, gt = scan(ctx)
    images_dir, gt_dir = a.get("images_dir", "BBBC005_v1_images"), a.get("ground_truth_dir", "BBBC005_v1_ground_truth")
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    expected = {"stain": {s for s, _ in KINDS.values()}, "focus": {"in focus", "out of focus"},
                "cells": {o for _, o in KINDS.values()}}[mode]
    if natives != expected:
        raise AdapterError(f"bbbc005: mode {mode} needs the natives {sorted(expected)}, the entry has {sorted(natives)}")
    split = "train"                                       # no official split (registry split.official)
    if not ctx.usable(split):                             # before any file is read
        return
    use = names if mode == "focus" else [n for n in names if NAME.match(n)["f"] == "1"]
    verify(ctx, "images_all" if mode == "focus" else "images_f1", [f"{images_dir}/{n}" for n in use])
    if kinds is not None:                                 # the stain mapping is checked on the ground truth
        verify(ctx, "ground_truth", [f"{gt_dir}/{n}" for n in sorted(gt)])
        stain_check(ctx, gt_dir, gt, kinds)
    want = tuple(a["expected_size"]) if a.get("expected_size") else None
    for n in use:
        m = NAME.match(n)
        path = ctx.raw / images_dir / n
        with Image.open(path) as im:
            size = im.size
        if want and size != want:
            raise AdapterError(f"bbbc005: {n} is {size[0]} x {size[1]}, expected {want[0]} x {want[1]}")
        group = f"C{int(m['c'])}_s{m['s']}"
        rel = f"{images_dir}/{n}"
        if mode == "stain":
            native = KINDS[kinds[m["w"]]][0]
            fields = {"labels": [native]}
        elif mode == "focus":
            native = "in focus" if m["f"] == "1" else "out of focus"
            fields = {"labels": [native]}
        else:
            native = KINDS[kinds[m["w"]]][1]
            with Image.open(ctx.raw / gt_dir / n) as g:
                if g.size != size:
                    raise AdapterError(f"bbbc005: mask {n} is {g.size}, its image {size}")
                fg = np.asarray(g.convert("L")) >= 128
            if not fg.any():
                ctx.stats["skip:empty_mask"] += 1
                continue
            mpath = ctx.work / "masks" / f"{Path(n).stem}.png"
            _atomic_save(fg.astype(np.uint8), mpath)
            fields = {"labels": [native], "mask": str(mpath), "mask_values": {"1": native}, "mask_labels": [native],
                      "count": int(m["c"])}
        ctx.stats[f"class:{native}"] += 1
        yield ctx.record(path, rel, split, group_override=group, size=[int(size[0]), int(size[1])], **fields)
