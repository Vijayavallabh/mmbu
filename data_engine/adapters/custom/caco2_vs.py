"""Caco-2 VirtualStaining adapter (Trizna et al., 'Brightfield vs Fluorescent Staining Dataset', Sci Data 10, 160 (2023);
figshare doi:10.6084/m9.figshare.21971558, CC BY 4.0); registry entries caco2_vs_treatment and caco2_vs_staining,
download_group caco2_vs.

Layout (central directory of '2022-09-06 Dataset Update.zip', the record's only file, read 2026-12-03 by HTTP range
requests; no member data): eight series folders at the archive root, written by `data_engine.download` into
<raw>/caco2_vs/, each holding the fields of view <k> of one series as three JPEGs:
  <k>.0.jpg   the optical channel (phase contrast; 'we provide and use 3-channel color images for optical channel')
  <k>.1.jpg   the GREEN fluorescence channel: acridine orange (all cells; AO/PI) or DiOC6 (viable cells; Dio/PI)
  <k>.2.jpg   the RED fluorescence channel: propidium iodide, dead (non-viable) cells in both staining schemes
The descriptor's Data Records name them the other way round ('the red fluorescence channel image (file name:
"<Set>/<k>0.1.jpg")', 'the green ... "<Set>/<k>0.2.jpg"'), but the files themselves do not (member review of 2026-12-03,
numbers and tier-A sheets): every .1 file is pseudo-coloured green (252 / 252 green-dominant, green minus red band mean
>= 9.25) and shows nearly every cell of the phase image, every .2 file is pseudo-coloured red (245 red-dominant; the 7
others are grey with a uniform background, red minus green band mean >= -0.42) and shows a few cells, the propidium
iodide-positive dead cells (about 2 % of cells untreated, 8-10 % after camptothecin; Table 1). The descriptor's Fig. 2
and 3 also show '(b) green and (c) red fluorescent channels' in that order. adapter_args.channels records the mapping
({red: 2, green: 1}) and every field is checked against it (pseudo_colour_check).
Series folders (descriptor Table 2) Set_<1-4>_<Cam|Ctrl>_<AO_PI|Dio_PI|DIO_PI>_<19_02_16|19_11_15>: Cam = camptothecin
6 uM for 24 h, Ctrl = no treatment (Table 1). Fields per folder = adapter_args.folders (central directory = Table 1:
252 fields, 756 JPEGs); field numbers have gaps where the authors removed low-quality fields.

Checks before any record is yielded (scan): only the registered folders exist (adapter_args.folders, apart from the
downloader's own files and OS metadata), every member is '<k>.<0|1|2>.jpg', every field has all three channels, the
per-folder field counts equal adapter_args.folders, and a folder named like a test or validation split anywhere below
<raw> raises. The release has no split (the paper's 8:2 split of its baseline was not published): every record is
'train', and the group-hash holdout (MSV-ID) is by field of view, the same fields for both entries.

Image (one record per field of view): the two fluorescence channels merged into one RGB image, red = the red channel
(<k>.2.jpg), green = the green channel (<k>.1.jpg), blue = 0 (adapter_args.channels), as the authors merged them for
their baseline ('the green and the red channels for each field of view have been merged into single color image, and the
blue channel has been filled with zeros'). A channel's intensity is the per-pixel maximum over its RGB bands, which is
the channel itself whether the JPEG is stored grey or tinted (and removes the cyan tint of the DiOC6 files, so the stain is
not given away by the pseudo-colour). Before the merge, pseudo_colour_check requires the green-channel file to be
green-dominant (green minus red band mean >= GREEN_MIN_LEAD) and the red-channel file not to be green-dominant (red minus
green band mean >= -RED_MAX_LAG): a release or a mapping with the channels swapped stops the adapter. Written once per
field to <work>/composites/ (atomic replace; both entries write the same bytes).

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
GREEN_MIN_LEAD = 3.0      # green-channel file: green band mean - red band mean (release: >= 9.25 in 252 / 252)
RED_MAX_LAG = 2.0         # red-channel file: red band mean - green band mean >= -2 (release: >= -0.42; grey files ~0)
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


def rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def channel(path: Path) -> np.ndarray:
    """A fluorescence channel's intensity (H x W, uint8): the per-pixel maximum over the RGB bands."""
    return rgb(path).max(axis=2)


def channel_files(args: dict) -> tuple[str, str]:
    """('<red file kind>', '<green file kind>') from adapter_args.channels {red: 1|2, green: 1|2}."""
    ch = {str(k): str(v) for k, v in (args.get("channels") or {}).items()}
    if set(ch) != {"red", "green"} or {ch["red"], ch["green"]} != {"1", "2"}:
        raise AdapterError(f"caco2_vs: adapter_args.channels must map red and green to the file kinds 1 and 2, not {ch}")
    return ch["red"], ch["green"]


def pseudo_colour_check(red: np.ndarray, green: np.ndarray, where: str, stats=None) -> None:
    """The red-channel file must not be pseudo-coloured green, the green-channel file must be (module docstring)."""
    r_means, g_means = red.reshape(-1, 3).mean(axis=0), green.reshape(-1, 3).mean(axis=0)
    lead, lag = float(g_means[1] - g_means[0]), float(r_means[0] - r_means[1])
    if lead < GREEN_MIN_LEAD or lag < -RED_MAX_LAG:
        raise AdapterError(f"caco2_vs: {where}: the channel files do not carry the pseudo-colours of adapter_args.channels "
                           f"(green file: green - red band mean {lead:.2f}, needs >= {GREEN_MIN_LEAD}; red file: red - "
                           f"green {lag:.2f}, needs >= {-RED_MAX_LAG}): swapped channels?")
    if stats is not None and r_means[0] <= max(r_means[1], r_means[2]):
        stats["red_channel_not_red_dominant"] += 1      # stored grey with a uniform background, or nearly dark (7 in the release)


def _atomic_save(img: Image.Image, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.stem}.{os.getpid()}.tmp.png")
    img.save(tmp, format="PNG")
    os.replace(tmp, dst)


def composite(ctx: Context, folder: str, k: int) -> tuple[Path, list[int]]:
    """<work>/composites/<folder>/<k>.png: red = the red-channel file, green = the green-channel file (adapter_args.
    channels), blue = 0, after the size and pseudo-colour checks; returns (path, [w, h])."""
    want = tuple(ctx.args["expected_size"]) if ctx.args.get("expected_size") else None
    red_kind, green_kind = channel_files(ctx.args)
    sizes = []
    for c in "012":
        with Image.open(ctx.raw / folder / f"{k}.{c}.jpg") as im:
            sizes.append(im.size)
    if len(set(sizes)) != 1 or (want and sizes[0] != want):
        raise AdapterError(f"caco2_vs: {folder}/{k}: channel sizes {sizes} (expected {want or 'equal sizes'})")
    red_rgb, green_rgb = rgb(ctx.raw / folder / f"{k}.{red_kind}.jpg"), rgb(ctx.raw / folder / f"{k}.{green_kind}.jpg")
    pseudo_colour_check(red_rgb, green_rgb, f"{folder}/{k}", ctx.stats)
    red, green = red_rgb.max(axis=2), green_rgb.max(axis=2)
    out = ctx.work / "composites" / folder / f"{k}.png"
    _atomic_save(Image.fromarray(np.stack([red, green, np.zeros_like(red)], axis=2), "RGB"), out)
    return out, [int(sizes[0][0]), int(sizes[0][1])]


def iter_records(ctx: Context) -> Iterator[dict]:
    mode = ctx.args.get("mode")
    if mode not in MODES:
        raise AdapterError(f"caco2_vs: adapter_args.mode must be one of {MODES}, not {mode!r}")
    channel_files(ctx.args)                               # the red / green file mapping, before anything is read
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
