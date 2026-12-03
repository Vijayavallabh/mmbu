"""Caco-2 VirtualStaining adapter (Trizna et al., 'Brightfield vs Fluorescent Staining Dataset', Sci Data 10, 160 (2023);
figshare doi:10.6084/m9.figshare.21971558, CC BY 4.0); registry entries caco2_vs_treatment and caco2_vs_staining,
download_group caco2_vs.

Layout (central directory of '2022-09-06 Dataset Update.zip', the record's only file, read 2026-12-03 by HTTP range
requests; no member data): eight series folders at the archive root, written by `data_engine.download` into
<raw>/caco2_vs/, each holding the fields of view <k> of one series as three JPEGs (descriptor, Data Records):
  <k>.0.jpg   the optical channel (phase contrast; 'we provide and use 3-channel color images for optical channel')
  <k>.1.jpg   the red fluorescence channel: propidium iodide, dead (non-viable) cells in both staining schemes
  <k>.2.jpg   the green fluorescence channel: acridine orange (all cells; AO/PI) or DiOC6 (viable cells; Dio/PI)
Series folders (descriptor Table 2) Set_<1-4>_<Cam|Ctrl>_<AO_PI|Dio_PI|DIO_PI>_<19_02_16|19_11_15>: Cam = camptothecin
6 uM for 24 h, Ctrl = no treatment (Table 1). Fields per folder = adapter_args.folders (central directory = Table 1:
252 fields, 756 JPEGs); field numbers have gaps where the authors removed low-quality fields.

Checks before any record is yielded (scan): only the registered folders exist (adapter_args.folders, apart from the
downloader's own files and OS metadata), every member is '<k>.<0|1|2>.jpg', every field has all three channels, the
per-folder field counts equal adapter_args.folders, and a folder named like a test or validation split anywhere below
<raw> raises. The release has no split (the paper's 8:2 split of its baseline was not published): every record is
'train', and the group-hash holdout (MSV-ID) is by field of view, the same fields for both entries.

Image (one record per field of view): the two fluorescence channels merged into one RGB image, red = <k>.1.jpg,
green = <k>.2.jpg, blue = 0, as the authors merged them for their baseline ('the green and the red channels for each field
of view have been merged into single color image, and the blue channel has been filled with zeros'). A channel's
intensity is the per-pixel maximum over its RGB bands, which is the channel itself whether the JPEG is stored grey or
tinted. Written once per field to <work>/composites/ (atomic replace; both entries write the same bytes).

Labels (adapter_args.mode): treatment -> the folder's Cam / Ctrl token; staining -> AO_PI or Dio_PI (the folder token,
'DIO_PI' in the Set_4 folders written as 'Dio_PI', the descriptor's own spelling in Table 1).
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context

FOLDER = re.compile(r"^Set_(?P<set>[1-4])_(?P<treatment>Cam|Ctrl)_(?P<staining>AO_PI|Dio_PI|DIO_PI)_(?P<date>\d\d_\d\d_\d\d)$")
MEMBER = re.compile(r"^(?P<k>\d+)\.(?P<c>[012])\.jpg$")
SPLIT_DIR = re.compile(r"^(test|testing|val|valid|validation)$", re.I)
IGNORED = {".DS_Store", "Thumbs.db"}
OWN = {"_derived", "_downloads", "download_log.jsonl"}
MODES = ("treatment", "staining")


def native_of(folder: str, mode: str) -> str:
    m = FOLDER.match(folder)
    if not m:
        raise AdapterError(f"caco2_vs: folder {folder!r} is not a registered series name")
    if mode == "treatment":
        return m["treatment"]
    return "AO_PI" if m["staining"] == "AO_PI" else "Dio_PI"


def _guard_no_split_dirs(raw: Path) -> None:
    for dirpath, dirnames, _ in os.walk(raw):
        if Path(dirpath) == raw:
            dirnames[:] = [d for d in dirnames if d not in OWN]
        for d in dirnames:
            if SPLIT_DIR.match(d):
                raise AdapterError(f"caco2_vs: {Path(dirpath, d)} is named like a test / validation split; the release "
                                   "has none, so this is not the registered layout")


def scan(ctx: Context) -> list[tuple[str, int]]:
    """[(folder, k)] of every field of view, in natural order, after the layout checks in the module docstring."""
    a = ctx.args
    folders = {str(k): int(v) for k, v in (a.get("folders") or {}).items()}
    if not folders:
        raise AdapterError("caco2_vs: adapter_args.folders (series folder -> fields) is required")
    bad = [f for f in folders if not FOLDER.match(f)]
    if bad:
        raise AdapterError(f"caco2_vs: adapter_args.folders holds names that are not series folders: {bad}")
    if not ctx.raw.is_dir():
        raise AdapterError(f"caco2_vs: {ctx.raw} is missing (extract the archive first)")
    _guard_no_split_dirs(ctx.raw)
    found = {}
    for p in sorted(ctx.raw.iterdir()):
        if p.name in OWN or p.name in IGNORED or p.name.startswith(".") or p.name == "__MACOSX":
            continue                     # the downloader's own files, OS metadata and other hidden files
        if p.is_file():
            raise AdapterError(f"caco2_vs: unexpected file {p.name!r} at the archive root")
        if p.name not in folders:
            raise AdapterError(f"caco2_vs: unexpected folder {p.name!r} (registered: {sorted(folders)})")
        channels: dict[int, set[str]] = {}
        for f in sorted(p.iterdir()):
            if f.name in IGNORED or f.name.startswith("."):
                continue
            m = MEMBER.match(f.name)
            if not f.is_file() or not m:
                raise AdapterError(f"caco2_vs: unexpected member {p.name}/{f.name} (expected <k>.<0|1|2>.jpg)")
            channels.setdefault(int(m["k"]), set()).add(m["c"])
        incomplete = sorted(k for k, cs in channels.items() if cs != {"0", "1", "2"})
        if incomplete:
            raise AdapterError(f"caco2_vs: {p.name}: fields without all three channels: {incomplete[:10]}")
        found[p.name] = sorted(channels)
    missing = sorted(set(folders) - set(found))
    if missing:
        raise AdapterError(f"caco2_vs: registered folders missing: {missing}")
    counts = {f: len(ks) for f, ks in found.items()}
    if counts != folders:
        raise AdapterError(f"caco2_vs: fields per folder {counts} differ from adapter_args.folders {folders}")
    return [(f, k) for f in sorted(found) for k in found[f]]


def channel(path: Path) -> np.ndarray:
    """A fluorescence channel's intensity (H x W, uint8): the per-pixel maximum over the RGB bands."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB")).max(axis=2)


def _atomic_save(img: Image.Image, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.stem}.{os.getpid()}.tmp.png")
    img.save(tmp, format="PNG")
    os.replace(tmp, dst)


def composite(ctx: Context, folder: str, k: int) -> tuple[Path, list[int]]:
    """<work>/composites/<folder>/<k>.png: red = <k>.1.jpg, green = <k>.2.jpg, blue = 0; returns (path, [w, h])."""
    want = tuple(ctx.args["expected_size"]) if ctx.args.get("expected_size") else None
    sizes = []
    for c in "012":
        with Image.open(ctx.raw / folder / f"{k}.{c}.jpg") as im:
            sizes.append(im.size)
    if len(set(sizes)) != 1 or (want and sizes[0] != want):
        raise AdapterError(f"caco2_vs: {folder}/{k}: channel sizes {sizes} (expected {want or 'equal sizes'})")
    red, green = channel(ctx.raw / folder / f"{k}.1.jpg"), channel(ctx.raw / folder / f"{k}.2.jpg")
    rgb = np.stack([red, green, np.zeros_like(red)], axis=2)
    out = ctx.work / "composites" / folder / f"{k}.png"
    _atomic_save(Image.fromarray(rgb, "RGB"), out)
    return out, [int(sizes[0][0]), int(sizes[0][1])]


def iter_records(ctx: Context) -> Iterator[dict]:
    mode = ctx.args.get("mode")
    if mode not in MODES:
        raise AdapterError(f"caco2_vs: adapter_args.mode must be one of {MODES}, not {mode!r}")
    fields = scan(ctx)
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    unknown = sorted({native_of(f, mode) for f, _ in fields} - natives)
    if unknown:
        raise AdapterError(f"caco2_vs: folder tokens {unknown} are not registered natives ({sorted(natives)})")
    split = "train"                                       # no official split (registry split.official)
    if not ctx.usable(split):                             # before any image is opened
        return
    ctx.stats["fields"] += len(fields)
    for folder, k in fields:
        native = native_of(folder, mode)
        path, size = composite(ctx, folder, k)
        ctx.stats[f"class:{native}"] += 1
        yield ctx.record(path, f"{folder}/{k}", split, labels=[native], size=size)
