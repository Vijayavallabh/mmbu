"""CORN-Pro adapter (registry entry corn_pro_ccm_cells, download_group corn_pro).

Layout (verified 2026-11-30 on CORN-Pro.zip, 111,926,325 bytes, sha256 38171be5...0499: the file of the access-restricted
Zenodo record 14263883, placed from the user's HF mirror and extracted by data_engine.download --local) below <raw>/:
  subsets_for_CNs_and_LCs_seg/train/images_CNsLCs/CORN_Pro(CNs+LCs)_<nnnn>.png
                         448 in vivo corneal confocal images, 384 x 384 8-bit grey; JPEG-encoded despite the .png name
                         (PIL opens them by content)
  subsets_for_CNs_and_LCs_seg/train/labels_CNs/<same name>   corneal-nerve masks, 8-bit grey PNG, values {0, 255}
  subsets_for_CNs_and_LCs_seg/train/labels_LCs/<same name>   Langerhans-cell masks, 8-bit grey PNG, values {0, 255}
  subsets_for_SCs_seg/train/images_SCs/CORN_Pro(SCs)_<nnnn>.png   448 images, 384 x 384 8-bit grey PNG
  subsets_for_SCs_seg/train/labels_SCs/<same name>           stromal-cell masks, 8-bit grey PNG, values {0, 255}
nnnn = 0001..0448 in both subsets. Every mask is non-empty and the size of its image. The release's official test folders
(subsets_*/test/, names _0449.._0560, 112 images per subset) were never extracted (fetch_config corn_pro.extract.exclude).
If a test folder is ever found on disk, the adapter raises before it reads anything; it never lists or opens it.

Duplicates (adapter_args.duplicates). Byte-identical training images (same sha256) form one group: 1 pair in CNsLCs, 98
pairs and 32 triples in SCs (286 distinct SC images among 448 files). A group whose masks agree pixel for pixel yields one
record, from its lowest-numbered file (stat dup_copies_collapsed counts the copies left out). A group whose masks differ
holds two annotations of one image and yields nothing (stat skip:dup_mask_conflict_groups; measured: 1 CNsLCs pair, 10 SCs
pairs).
Test copies (adapter_args.training_exclude): training files that are byte copies of official TEST images. They were found
from the zip's central directory only (equal CRC-32 and size; no test member was extracted, decompressed or opened): 4 SC
training images. Their whole duplicate group is skipped before any mask is read (stat skip:test_copy_groups).

Label maps. CNsLCs: a derived 8-bit map, 0 background, 1 = corneal nerves (labels_CNs), 2 = Langerhans cells (labels_LCs).
The two masks overlap (measured: 44,997 px in 423 of 448 images, 5.2% of the LC pixels), and one label map holds one class
per pixel, so LC pixels win (painted after the nerves): a small cell lying on a nerve keeps its pixels and the nerve mask
loses the few pixels under it (adapter_args.mask_priority). The map is written once, by atomic rename, to
<raw>/_derived/labelmaps_v<MAP_VERSION>/<name> and rewritten only when its content changes. SCs: the release mask is the
label map as it is, mask_values {255: stromal cells}. labels = [] (masks only: an SC image may show nerves that its
mask does not mark, so no image-level label set is claimed). No boxes: the registry lists grounded_mask only.

Splits and groups: every record is official 'train'. Group = the relpath of the record's file (one record per distinct
image; no subject ids are published). adapter_args.holdout_frac is 0 (overlap-prone: no subject ids, heavy duplication),
so every record trains and no MSV-ID item comes from this entry.
Guards: counts per subset (adapter_args.expected_counts), the image/mask pairing, names, sizes and mask values; any
difference raises.
"""
from __future__ import annotations

import hashlib
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.guard import assert_not_quarantined

MAP_VERSION = 1
SUBSETS = {   # tag: (top folder, image folder, name prefix, {mask folder: native key})
    "CNsLCs": ("subsets_for_CNs_and_LCs_seg", "images_CNsLCs", "CORN_Pro(CNs+LCs)_", ("labels_CNs", "labels_LCs")),
    "SCs": ("subsets_for_SCs_seg", "images_SCs", "CORN_Pro(SCs)_", ("labels_SCs",)),
}
TEST_DIR = re.compile(r"^test$", re.I)


# ---- pure helpers (unit-tested) -------------------------------------------------------------------------------------
def name_ok(name: str, prefix: str) -> bool:
    return re.fullmatch(re.escape(prefix) + r"\d{4}\.png", name) is not None


def dup_groups(digests: dict[str, str]) -> list[list[str]]:
    """{file name: sha256} -> groups of names with equal digests, each sorted, ordered by their first name."""
    by = defaultdict(list)
    for n, d in digests.items():
        by[d].append(n)
    return sorted((sorted(v) for v in by.values()), key=lambda g: g[0])


def label_map(masks: list[np.ndarray]) -> np.ndarray:
    """0/255 masks in priority order (later wins) -> uint8 map with value i + 1 for masks[i]."""
    out = np.zeros(masks[0].shape, np.uint8)
    for i, m in enumerate(masks):
        out[m > 0] = i + 1
    return out


def _read_mask(path: Path, size: list[int]) -> np.ndarray:
    with Image.open(path) as m:
        a = np.asarray(m)
    if a.ndim != 2 or [a.shape[1], a.shape[0]] != size:
        raise AdapterError(f"corn_pro: mask {path.name} is {a.shape}, image {size}")
    vals = set(np.unique(a).tolist())
    if not vals <= {0, 255} or 255 not in vals:
        raise AdapterError(f"corn_pro: mask {path} values {sorted(vals)[:6]} (expected 0/255, non-empty)")
    return a


def _write_if_changed(path: Path, arr: np.ndarray) -> None:
    if path.exists():
        with Image.open(path) as im:
            old = np.asarray(im)
        if old.shape == arr.shape and np.array_equal(old, arr):
            return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.part")
    Image.fromarray(arr).save(tmp, format="PNG")
    os.replace(tmp, path)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    natives = dict(a.get("natives") or {})
    want = {"labels_CNs", "labels_LCs", "labels_SCs"}
    if set(natives) != want:
        raise AdapterError(f"adapter_args.natives must map exactly {sorted(want)}: {natives}")
    priority = list(a.get("mask_priority") or [])
    if priority != ["labels_CNs", "labels_LCs"]:
        raise AdapterError(f"adapter_args.mask_priority must be ['labels_CNs', 'labels_LCs'] (later wins): {priority}")
    exclude = set(a.get("training_exclude") or [])
    stray = sorted(n for n in exclude if not any(name_ok(n, s[2]) for s in SUBSETS.values()))
    if stray:
        raise AdapterError(f"corn_pro: training_exclude names outside both subsets' naming: {stray}")
    expected = a.get("expected_counts") or {}
    for top, *_ in SUBSETS.values():
        base = ctx.raw / top
        if not base.is_dir():
            raise AdapterError(f"{base} missing; run `uv run python -m data_engine.download --local {ctx.entry['id']}`")
        found = [p.name for p in base.iterdir() if TEST_DIR.match(p.name)]
        if found:
            raise AdapterError(f"corn_pro: official test folder {base / found[0]} is on disk; delete it (never read)")
    map_dir = ctx.raw / "_derived" / f"labelmaps_v{MAP_VERSION}"
    for tag, (top, imgdir, prefix, maskdirs) in SUBSETS.items():
        root = ctx.raw / top / "train"
        images = sorted(p.name for p in (root / imgdir).iterdir())
        bad = [n for n in images if not name_ok(n, prefix)]
        if bad:
            raise AdapterError(f"corn_pro: unexpected image names in {tag}: {bad[:3]}")
        for md in maskdirs:
            names = sorted(p.name for p in (root / md).iterdir())
            if names != images:
                raise AdapterError(f"corn_pro: {tag}/{md} does not pair with the images "
                                   f"({sorted(set(images) ^ set(names))[:3]})")
        missing = sorted(n for n in exclude if name_ok(n, prefix) and n not in images)
        if missing:
            raise AdapterError(f"corn_pro: training_exclude names not found in {tag}: {missing}")
        digests = {n: hashlib.sha256((root / imgdir / n).read_bytes()).hexdigest() for n in images}
        groups = dup_groups(digests)
        exp = {str(k): int(v) for k, v in (expected.get(tag) or {}).items()}
        counts = {"images": len(images), "distinct": len(groups)}
        test_copy = conflict = 0
        out = []
        for g in groups:
            if exclude & set(g):
                test_copy += 1
                continue
            first = root / imgdir / g[0]
            with Image.open(first) as im:
                size = [int(im.size[0]), int(im.size[1])]
            masks = {md: [_read_mask(root / md / n, size) for n in g] for md in maskdirs}
            if any(not np.array_equal(ms[0], m) for ms in masks.values() for m in ms[1:]):
                conflict += 1
                continue
            ctx.stats["dup_copies_collapsed"] += len(g) - 1
            out.append((g[0], size, {md: ms[0] for md, ms in masks.items()}))
        counts.update(test_copy_groups=test_copy, conflict_groups=conflict, records=len(out))
        for k, v in exp.items():
            if counts.get(k) != v:
                raise AdapterError(f"corn_pro: {tag} {k} = {counts.get(k)}, expected {v} (counts {counts})")
        ctx.stats[f"images:{tag}"] += len(images)
        ctx.stats["skip:test_copy_groups"] += test_copy
        ctx.stats["skip:dup_mask_conflict_groups"] += conflict
        for name, size, masks in out:
            rel = (Path(top) / "train" / imgdir / name).as_posix()
            split = ctx.official_split(rel)
            if not ctx.usable(split):
                continue
            if tag == "CNsLCs":
                lm = label_map([masks[md] for md in priority])
                mpath = map_dir / name
                _write_if_changed(mpath, lm)
                present = sorted(int(v) for v in np.unique(lm) if v)
                values = {str(v): natives[priority[v - 1]] for v in present}
                ctx.stats["lc_over_nerve_px"] += int(((masks["labels_CNs"] > 0) & (masks["labels_LCs"] > 0)).sum())
            else:
                mpath = root / "labels_SCs" / name
                values = {"255": natives["labels_SCs"]}
            yield ctx.record(root / imgdir / name, rel, split, labels=[], mask=str(mpath), mask_values=values,
                             mask_labels=sorted(set(values.values())), size=size, count=None)
