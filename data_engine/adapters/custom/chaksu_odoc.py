"""Chákṣu IMAGE optic disc / optic cup adapter (figshare 20123135, CC BY 4.0): registry entries chaksu_optic_disc and
chaksu_optic_cup (download_group chaksu, adapter_args.module data_engine.adapters.custom.chaksu_odoc), the same release
as chaksu_glaucoma (data_engine/adapters/custom/chaksu.py, whose photograph checks, text black-out and identical-file rule
this module reuses; that module and its entry are unchanged).

User ruling R15 (2026-12-03, docs/manual_downloads_round5_2026-12-01.md; registration approved with decision D4 of
2026-12-04): the optic disc and the optic cup masks are separate targets, one entry each, because the cup lies inside the
disc and one label map cannot hold both whole.

Only the official TRAINING archive is read (Train.zip; Test.zip is never fetched), member by member: after the ledger
stamp of an entry, fetch_lists/chaksu_members.py adds that entry's fused masks to the member list,
  Train/5.0_OD_OC_Mean_Median_Majority_STAPLE/<device>/<Disc|Cup>/STAPLE/<stem>.png
the STAPLE fusion of the five experts' outlines (the descriptor's best agreement with the experts, Tables 3 and 4), one
per training photograph: Bosch 104, Forus 95, Remidio 810, the photographs' stems exactly (central directory of Train.zip,
2026-12-02). PNG headers (range reads of 10 masks, 2026-12-04): RGBA, 8 bits, the photograph's size (Bosch 1920 x 1440,
Forus 2048 x 1536, Remidio 2448 x 3264). The Majority (TIF), Mean, Median and Overlay folders are never listed.

Mask encoding: the masks are first opened at the member review after the stamp, which sets adapter_args.mask_encoding
{structure: [[r, g, b, a], ...], background: [[r, g, b, a], ...]} from the RGBA values found; until it is set the adapter
refuses to run, and a pixel value outside it raises.

Checks before any record is yielded: the photographs as in chaksu.scan's folder checks (adapter_args.devices counts,
unique case-insensitive stems, no split-named folder below <raw>); each device's mask folder holds exactly one
'<stem>.png' per photograph and nothing else (OS metadata aside); a mask whose size differs from its photograph raises.

Records: one per kept photograph whose structure covers at least min_mask_area_frac x (longer side)^2 pixels (smaller:
stat small_mask, empty: empty_mask). label = the entry's one native; the mask is written as a 0 / 1 label map to
<raw>/_derived/odoc_<structure>_<settings hash>/<device>/<stem>.png (1 = the structure); boxes: one per 8-connected
component with at least box_min_area pixels and a shorter side of at least min_box_side_frac x the longer image side
(stat small_box), largest first. The image is the text-blacked-out copy of chaksu_glaucoma (same adapter_args.text_blackout,
so the same derived copies).

Identical photographs: the 6 byte-identical Bosch pairs of chaksu_glaucoma (adapter_args.identical_groups). Every
photograph carries the same label here, so the rule keeps the first copy of each pair (the copy chaksu_glaucoma keeps)
with its own mask and drops the second (the experts outlined the two copies separately, so their masks differ).

Group: the photograph (relpath), holdout_frac 0, as chaksu_glaucoma: every record is train.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.chaksu import IGNORED, IMG_EXT, TextBlackout, _guard_no_split_dirs, _key, keep_distinct
from data_engine.adapters.masks import components
from data_engine.guard import assert_not_quarantined

STRUCTURES = ("Disc", "Cup")
VERSION = 1                      # bump when the derived label maps change for the same settings


def scan_photos(ctx: Context) -> list[tuple[str, str, str]]:
    """[(relpath, device, stem)] of every training photograph (folder checks of chaksu.scan; no table is read)."""
    a = ctx.args
    root = ctx.raw / a.get("root", "Train")
    images = root / a.get("images_dir", "1.0_Original_Fundus_Images")
    devices = a.get("devices") or {}
    if not devices:
        raise AdapterError("chaksu_odoc: adapter_args.devices is required")
    if not images.is_dir():
        raise AdapterError(f"chaksu_odoc: {images} is missing (fetch the listed training members first)")
    _guard_no_split_dirs(ctx.raw)
    out = []
    for device in sorted(devices):
        folder = images / device
        if not folder.is_dir():
            raise AdapterError(f"chaksu_odoc: {folder} is missing")
        names = {}
        for p in sorted(folder.iterdir()):
            if p.name in IGNORED or p.name.startswith("._"):
                continue
            if not p.is_file() or p.suffix.lower() not in IMG_EXT:
                raise AdapterError(f"chaksu_odoc: unexpected member {device}/{p.name}")
            if _key(p.name) in names:
                raise AdapterError(f"chaksu_odoc: {device}: {p.name} and {names[_key(p.name)]} share a stem")
            names[_key(p.name)] = p.name
        if len(names) != int(devices[device]):
            raise AdapterError(f"chaksu_odoc: {device}: {len(names)} photographs, expected {devices[device]}")
        for _, name in sorted(names.items()):
            out.append(((folder / name).relative_to(ctx.raw).as_posix(), device, Path(name).stem))
    return out


def mask_files(ctx: Context, photos: list[tuple[str, str, str]]) -> dict[str, Path]:
    """{photograph relpath: its fused mask}; each device's mask folder must hold exactly one '<stem>.png' per photograph."""
    a = ctx.args
    root = ctx.raw / a.get("root", "Train")
    masks = root / a.get("masks_dir", "5.0_OD_OC_Mean_Median_Majority_STAPLE")
    structure, fusion = a.get("structure"), a.get("fusion", "STAPLE")
    out: dict[str, Path] = {}
    by_device: dict[str, dict[str, str]] = {}
    for rel, device, stem in photos:
        by_device.setdefault(device, {})[stem] = rel
    for device, stems in sorted(by_device.items()):
        folder = masks / device / structure / fusion
        if not folder.is_dir():
            raise AdapterError(f"chaksu_odoc: {folder} is missing (the entry's masks are listed after its stamp)")
        found = {}
        for p in sorted(folder.iterdir()):
            if p.name in IGNORED or p.name.startswith("._"):
                continue
            if not p.is_file() or p.suffix != ".png" or p.stem not in stems:
                raise AdapterError(f"chaksu_odoc: unexpected file {device}/{structure}/{fusion}/{p.name}")
            found[p.stem] = p
        missing = sorted(set(stems) - set(found))
        if missing:
            raise AdapterError(f"chaksu_odoc: {device}: {len(missing)} photographs without a {structure} mask, e.g. "
                               f"{missing[:3]}")
        out.update({stems[s]: found[s] for s in stems})
    return out


def parse_encoding(enc) -> tuple[set[int], set[int]]:
    """mask_encoding {structure: [[r, g, b, a], ...], background: [...]} -> (structure codes, background codes) as
    little-endian uint32 RGBA codes; both lists must be non-empty and disjoint."""
    if not isinstance(enc, dict) or not enc.get("structure") or not enc.get("background"):
        raise AdapterError("chaksu_odoc: adapter_args.mask_encoding is set at the member review after the ledger stamp "
                           "(the masks were never opened before it); until then the adapter does not run")
    def codes(vals):
        out = set()
        for v in vals:
            r, g, b, al = (int(x) for x in v)
            if not all(0 <= x <= 255 for x in (r, g, b, al)):
                raise AdapterError(f"chaksu_odoc: bad RGBA value {v!r} in mask_encoding")
            out.add(r | g << 8 | b << 16 | al << 24)
        return out
    s, bg = codes(enc["structure"]), codes(enc["background"])
    if s & bg:
        raise AdapterError("chaksu_odoc: mask_encoding lists a value as both structure and background")
    return s, bg


def read_mask(path: Path, size: tuple[int, int], structure: set[int], background: set[int]) -> np.ndarray:
    """bool HxW structure map of one fused mask; any value outside the encoding, or another size, raises."""
    with Image.open(path) as im:
        if im.size != size:
            raise AdapterError(f"chaksu_odoc: {path.name} is {im.size}, its photograph {size}")
        a = np.ascontiguousarray(np.asarray(im.convert("RGBA")))
    codes = a.view("<u4").reshape(a.shape[:2])
    found = set(np.unique(codes).tolist())
    unknown = found - structure - background
    if unknown:
        vals = [[c & 255, c >> 8 & 255, c >> 16 & 255, c >> 24 & 255] for c in sorted(unknown)[:5]]
        raise AdapterError(f"chaksu_odoc: {path.name} holds RGBA values outside mask_encoding: {vals}")
    return np.isin(codes, list(structure))


def settings_tag(a: dict) -> str:
    payload = {"v": VERSION, "structure": a.get("structure"), "fusion": a.get("fusion", "STAPLE"),
               "encoding": a.get("mask_encoding"), "min": a.get("min_mask_area_frac", 0.0)}
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:10]


def write_label_map(dst: Path, m: np.ndarray) -> None:
    lm = m.astype(np.uint8)
    if dst.exists():
        with Image.open(dst) as old:
            if np.array_equal(np.asarray(old), lm):
                return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(lm).save(tmp, format="PNG")
    tmp.replace(dst)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    split = "train"                                       # only the official training archive is ever placed
    if not ctx.usable(split):                             # before anything is listed, hashed or opened
        return
    structure = a.get("structure")
    if structure not in STRUCTURES:
        raise AdapterError(f"chaksu_odoc: adapter_args.structure must be one of {STRUCTURES}, not {structure!r}")
    natives = [lab["native"] for lab in ctx.entry["labels"]]
    if natives != [structure]:
        raise AdapterError(f"chaksu_odoc: the entry's one native must be {structure!r}, not {natives}")
    struct_codes, bg_codes = parse_encoding(a.get("mask_encoding"))
    if not a.get("text_blackout"):
        raise AdapterError("chaksu_odoc: adapter_args.text_blackout is required (chaksu_glaucoma's burned-in text)")
    blackout = TextBlackout(ctx, a["text_blackout"])
    photos = scan_photos(ctx)
    masks = mask_files(ctx, photos)
    native = structure
    kept = keep_distinct(ctx, [(rel, device, native) for rel, device, _ in photos])
    min_frac = float(a.get("min_mask_area_frac", 0.0))
    side_frac = float(a.get("min_box_side_frac", 0.0))
    box_min_area = int(a.get("box_min_area", 1))
    derived = ctx.raw / "_derived" / f"odoc_{structure.lower()}_{settings_tag(a)}"
    for rel, device, _ in kept:
        image, (w, h) = blackout.apply(ctx.raw / rel, rel, device)
        m = read_mask(masks[rel], (w, h), struct_codes, bg_codes)
        area = int(np.count_nonzero(m))
        if area == 0:
            ctx.stats["skip:empty_mask"] += 1
            continue
        if area < min_frac * max(w, h) ** 2:
            ctx.stats["skip:small_mask"] += 1
            continue
        boxes = []
        for b in components(m.view(np.uint8), 1, box_min_area):
            if min(b[2], b[3]) < side_frac * max(w, h):
                ctx.stats["small_box"] += 1
                continue
            boxes.append([float(t) for t in b])
        dst = derived / device / f"{Path(rel).stem}.png"
        write_label_map(dst, m)
        ctx.stats[f"class:{native}"] += 1
        ctx.stats[f"device:{device}"] += 1
        ctx.stats["boxes"] += len(boxes)
        yield ctx.record(image, rel, split, labels=[native], mask=str(dst), mask_values={"1": native},
                         mask_labels=[native], boxes=boxes, box_labels=[native] * len(boxes), count=len(boxes),
                         size=[w, h])
