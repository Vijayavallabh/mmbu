"""EBHI-Seg adapter (registry entry ebhiseg, download_group ebhiseg).

Layout (EBHI-SEG.rar, extracted by data_engine.download and inspected 2026-10-19): EBHI-SEG/readme.md plus six class
folders EBHI-SEG/<class>/image/<name>.png (2,228 RGB 224 x 224 PNGs) with the ground truth under the same name in
EBHI-SEG/<class>/label/ (2,226 single-channel 'L' 224 x 224 PNGs). The class folder names are the registry natives
verbatim; any other folder, or a missing one, raises. There is no official split, so every image is official 'train'.

Masks (white = glandular structures, paper Fig. 1) are soft-edged. Most hold 250-256 grey levels: 34% of all pixels
are 0, 55% are 255, and about 3% lie in 21-234 along gland borders. They are binarized at `binarize` (>= 128 -> 1) and
written once as 0/1 label maps to <raw>/_derived/masks_t<binarize>/<class>/<name>.png with mask_values {"1": <class>}:
the masked glands take the image's class, as the registry tasks say.

Classification-only records (class label, no mask): a mask whose foreground covers at least `whole_frame_min_fg` of
the image (default 1.0, i.e. no background pixel) outlines the frame, not the glands. 35 Adenocarcinoma masks qualify:
the 33 single-valued PNGs (19 at 255 and 14 at 253; 13 distinct contents over 18 cases), plus GT2016893-1-400-002
(values 164-255) and GTXC2102280-1-400-003 (196-255). Contact-sheet review 2026-10-19: they mark the whole field as
tumour, while several of those fields show lumina, stroma or crypts that every other mask leaves out. A grounded item
would only outline the frame, so these images serve ungrounded classification only. The next highest coverage is
0.992. The masks at 0.95-0.99 leave out a real stroma or lumen region at an edge, so they stay grounded.

Skipped: the two Low-grade IN images without a label file (GT2012149-2-400-001.png and GTGT2012149-2-400-001.png,
pixel-identical copies of one field; skip:no_mask), by rule any empty mask (none in this release), and the images
listed in `exclude_images` ({"<class>/<file name>": reason}, counted as skip:<reason> before any file of theirs is
read; an entry that names no image raises). The list holds the two Normal photographs of immunohistochemistry (brown
DAB, blue counterstain, no eosin) that the release files among its H&E images, GT2100256-1-400-004/005 (audit
2026-10-19, registry adapter_args.stain_review): the entry's context and metadata say H&E. No boxes or counts are
derived, because mask components are glands that touch and merge, not labelled instances (registry notes).
Groups: the digits-only hospital case number (adapter_args.group_from; registry split.notes).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.masks import load_label_map


def mask_kind(fg: np.ndarray, whole_frame_min_fg: float = 1.0) -> str:
    """'empty', 'whole_frame' (foreground fraction >= whole_frame_min_fg) or 'grounded' for a boolean gland map."""
    if not fg.any():
        return "empty"
    return "whole_frame" if float(fg.mean()) >= whole_frame_min_fg else "grounded"


def write_mask(fg: np.ndarray, dst: Path) -> None:
    """0/1 uint8 PNG, written once (atomically: compaction and checks may run the adapter concurrently)."""
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(fg.astype(np.uint8)).save(tmp)
    tmp.replace(dst)


def excluded_images(args: dict, root: Path) -> dict[str, str]:
    """adapter_args.exclude_images {"<class>/<file name>": reason} -> the same map; raises if an entry names no image
    under root/<class>/image/ (a mistyped name would otherwise exclude nothing, silently)."""
    out = {}
    for key, reason in (args.get("exclude_images") or {}).items():
        cls, _, name = str(key).partition("/")
        if not (root / cls / "image" / name).is_file():
            raise AdapterError(f"exclude_images entry {key!r} names no image in {root}")
        out[f"{cls}/{name}"] = str(reason)
    return out


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    top = a.get("root", "EBHI-SEG")
    root = ctx.raw / top
    natives = sorted(lab["native"] for lab in ctx.entry["labels"])
    found = sorted(p.name for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
    if found != natives:
        raise AdapterError(f"class folders {found} in {root} differ from the registry natives {natives}")
    exclude = excluded_images(a, root)
    threshold = int(a.get("binarize", 128))
    min_fg = float(a.get("whole_frame_min_fg", 1.0))
    derived = ctx.raw / "_derived" / f"masks_t{threshold}"
    for cls in natives:
        for name in sorted(os.listdir(root / cls / "image")):
            if not name.lower().endswith(".png"):
                ctx.stats["skip:not_png"] += 1
                continue
            rel = f"{top}/{cls}/image/{name}"
            split = ctx.official_split(rel)
            if not ctx.usable(split):
                continue
            if f"{cls}/{name}" in exclude:
                ctx.stats[f"skip:{exclude[f'{cls}/{name}']}"] += 1
                continue
            img, mpath = root / cls / "image" / name, root / cls / "label" / name
            if not mpath.exists():
                ctx.stats["skip:no_mask"] += 1
                continue
            with Image.open(img) as im:
                size = list(im.size)
            fg = load_label_map(mpath, binarize=threshold) == 1
            if [fg.shape[1], fg.shape[0]] != size:
                ctx.stats["skip:mask_size_mismatch"] += 1
                continue
            kind = mask_kind(fg, min_fg)
            if kind == "empty":
                ctx.stats["skip:empty_mask"] += 1
                continue
            if kind == "whole_frame":
                ctx.stats["classification_only:whole_frame_mask"] += 1
                yield ctx.record(img, rel, split, labels=[cls], size=size)
                continue
            dst = derived / cls / name
            write_mask(fg, dst)
            yield ctx.record(img, rel, split, labels=[cls], mask=str(dst), mask_values={"1": cls}, mask_labels=[cls],
                             size=size)
