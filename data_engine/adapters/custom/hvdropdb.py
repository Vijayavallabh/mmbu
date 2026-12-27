"""HVDROPDB adapter: registry entries hvdropdb_rop (mode classification) and hvdropdb_structures (mode segmentation),
download_group hvdropdb (Mendeley Data xw5xc7xrmp v3, CC BY 4.0). Both entries are test only.

Layout (verified 2026-12-27 on the two archives):
  <Camera>_<Class>/<n>.png                                        185 photographs: Neo_Normal 50, Neo_ROP 35,
                                                                  RetCam_Normal 50, RetCam_ROP 50
  HVDROPDB_RetCam_Neo_Segmentation/<Set>/<Camera>_<Structure>_images/<n>.png   300 photographs, 50 per folder
  HVDROPDB_RetCam_Neo_Segmentation/<Set>/<Camera>_<Structure>_masks/<n>.png    the mask of the same number
Neo images are 2040 x 2040, RetCam images 640 x 480, all RGB. Masks are RGB with equal channels, white on black, of the
image's size; the Neo masks have soft edges, so foreground = value >= adapter_args.binarize. A folder with another number
of images than adapter_args.expected_counts, or a missing mask, raises.

The same photographs recur in several folders: 485 files are 329 distinct files. Both modes therefore build the groups
over ALL photographs of both archives: byte copies, re-encoded copies (adapter_args.near_dup_tiers) and pairs of
different photographs of one eye (adapter_args.extra_links). Classification keeps one copy per label and drops every
cluster of copies that holds a Normal and an ROP file, or a Normal file and a photograph of a ridge folder (the ridge
sets hold ROP stages 1-3 only). Segmentation gives one record per image and structure folder, mask only (no boxes).
"""
from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, image_size
from data_engine.adapters.custom.near_dup_tiers import tiered_pairs, union_groups
from data_engine.adapters.masks import load_label_map
from data_engine.guard import assert_not_quarantined

CLS = re.compile(r"^(?P<camera>Neo|RetCam)_(?P<label>Normal|ROP)$")
SEG = re.compile(r"^(?P<camera>Neo|Ret[Cc]am)_(?P<label>OpticDisc|Vessels|Ridge)_images$")


def list_images(raw: Path, seg_root: str, expected: dict) -> dict[str, tuple[Path, str, str]]:
    """{relpath: (path, 'cls' or 'seg', native label)} of every photograph of both archives."""
    out, counts = {}, {}
    dirs = [(d, "cls", CLS.match(d.name)) for d in raw.iterdir() if d.is_dir()]
    dirs += [(d, "seg", SEG.match(d.name)) for d in (raw / seg_root).glob("*/*") if d.is_dir()]
    for d, kind, m in sorted(dirs):
        if m is None:
            continue
        files = sorted(d.glob("*.png"))
        counts[d.name] = len(files)
        out.update({p.relative_to(raw).as_posix(): (p, kind, m["label"]) for p in files})
    if counts != dict(expected):
        raise AdapterError(f"hvdropdb: images per folder {counts}, expected {dict(expected)}")
    return out


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if a["mode"] not in ("classification", "segmentation"):
        raise AdapterError(f"hvdropdb: unknown mode {a['mode']!r}")
    if not ctx.usable("train"):                                  # no official split: every image is official train
        return
    images = list_images(ctx.raw, a["seg_root"], a["expected_counts"])
    md5 = {rel: hashlib.md5(v[0].read_bytes()).hexdigest() for rel, v in images.items()}
    first: dict[str, str] = {}
    for rel in sorted(images):
        first.setdefault(md5[rel], rel)
    copies = [(first[md5[rel]], rel) for rel in images]
    pairs = tiered_pairs({r: images[r][0] for r in first.values()}, a["near_dup_tiers"], 64,
                         ctx.raw / "_derived" / "near_dup_pairs.json")
    copies += [(x, y) for x, y, *_ in pairs]
    photo = union_groups(images, copies)                         # the same photograph
    links = [tuple(x) for x in a.get("extra_links") or []]
    unknown = {r for x in links for r in x} - set(images)
    if unknown:
        raise AdapterError(f"hvdropdb: extra_links names files that do not exist: {sorted(unknown)}")
    group = union_groups(images, copies + links)                 # the same eye, as far as it can be seen
    if a["mode"] == "segmentation":
        for rel, (p, kind, label) in images.items():
            if kind != "seg":
                continue
            mask = p.parent.with_name(p.parent.name.replace("_images", "_masks")) / p.name
            if not mask.is_file():
                raise AdapterError(f"hvdropdb: no mask for {rel}")
            m = load_label_map(mask, binarize=int(a["binarize"])).astype(np.uint8)
            if m.shape[::-1] != image_size(p):
                raise AdapterError(f"hvdropdb: mask and image size differ for {rel}")
            if not m.any():
                ctx.stats["skip:empty_mask"] += 1
                continue
            dst = ctx.work / "masks" / f"{p.parent.name}_{p.stem}.png"
            dst.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(m).save(dst)
            yield ctx.record(p, rel, "train", group_override=group[rel], size=list(m.shape[::-1]), mask=str(dst),
                             mask_values={"1": label}, mask_labels=[label])
        return
    labels = defaultdict(set)
    for rel, (_, kind, label) in images.items():
        if kind == "cls" or label == "Ridge":
            labels[photo[rel]].add(label)
    seen = set()
    for rel, (p, kind, label) in images.items():
        if kind != "cls":
            continue
        g = photo[rel]
        if "Normal" in labels[g] and len(labels[g]) > 1:
            ctx.stats["skip:label_conflict"] += 1
            continue
        if g in seen:
            ctx.stats["skip:duplicate_image"] += 1
            continue
        seen.add(g)
        yield ctx.record(p, rel, "train", group_override=group[rel], labels=[label], size=list(image_size(p)))
