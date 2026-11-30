"""BUSI adapter (registry busi; download_group busi).

Layout (verified 2026-11-30 on Dataset_BUSI.zip: 1,578 file members, all extracted after the member review recorded in
fetch_config busi.extract), below <raw>/Dataset_BUSI_with_GT/ (adapter_args.root):
  {benign,malignant,normal}/'<class> (<n>).png'        the ultrasound image (RGB, grey apart from 14 images with colour
                                                        Doppler or overlay marks; 639 distinct sizes from 190 to 1,048 px
                                                        wide and 310 to 719 px high, most about 560 x 470), n = 1..437 /
                                                        1..210 / 1..133 without gaps
  {benign,malignant,normal}/'<class> (<n>)_mask.png'   its lesion mask, the image's size: mode '1' (663 files) or RGBA
                                                        0 / 255 (2) for lesions, RGB all black for the 133 normal images;
                                                        '_mask_1' / '_mask_2' add further lesions (16 benign images with
                                                        _mask_1, one of them with _mask_2; malignant 53 with _mask_1)
Anything else raises before a mask is read: another entry next to the root, a file outside the name pattern, a class word
that differs from its folder, an image without its '_mask' file or a mask without its image, image counts other than
adapter_args.expected_counts; then a mask whose size differs from its image, a normal mask with foreground or a lesion mask
without it.

Labels: the class folder (benign / malignant / normal), one per image. Lesion images also get one label map
<raw>/_derived/masks/<class>/<stem>.png (0 / 255, mask_values {255: class}): the union of the image's mask files after
dropping 8-connected components under adapter_args.min_area (23 mask files carry 1-8 px specks besides the lesion;
stats skip:mask_speck_px), one box per mask file (the bounding box of its kept pixels; '_mask_<k>' marks a further
lesion), count = number of boxes. Normal images carry the label only.

Duplicates (split.group_key image; no patient id is published, and copies of one scan sit under several numbers and even
classes, Pawlowska et al. 2023): groups = union-find over near-duplicate links between all 780 images
(near_dup_tiers.tiered_pairs: whole-image 1023-bit long DCT hash distance + 64 x 64 grey thumbnail MAD, tiers
adapter_args.near_dup_tiers, cached in <raw>/_derived/near_dup_pairs.json). Calibration 2026-11-30 (every pair up to
distance 0.30 and the low-MAD pairs up to 0.48 viewed): every pair at distance <= 0.25 shows one scan (copies with other
crops, scales, calipers or text, and neighbouring frames); between 0.25 and 0.42 the same scans (with colour Doppler or
caliper overlays) sit at MAD <= 17.4 while different patients sit at MAD >= 28; between 0.42 and 0.47 pairs at MAD <= 16
are frames of one lesion, while different patients start at MAD 18.5. A group whose images carry more than one class is
dropped whole (skip:conflicting_class_group; e.g. benign 433 = malignant 145 byte for byte, benign 399 / malignant 93,
benign 269 / normal 1). Byte-identical copies inside a kept group are kept once (skip:byte_copy). Group name = the stem of
the group's first image in (class, number) order. Holdout: none (holdout_frac 0: small and overlap-prone, holdout policy
2026-11-29), so every kept image trains.
"""
from __future__ import annotations

import hashlib
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.near_dup_tiers import tiered_pairs, union_groups
from data_engine.guard import assert_not_quarantined

CLASSES = ("benign", "malignant", "normal")
NAME = re.compile(r"^(benign|malignant|normal) \((\d+)\)(_mask(?:_(\d+))?)?\.png$")
ALLOWED_TOP_LEVEL = {"_downloads", "_derived", "download_log.jsonl"}
EIGHT = np.ones((3, 3), bool)


def scan_layout(raw: Path, root: str, expected: dict[str, int]) -> dict[tuple[str, int], dict]:
    """{(class, n): {'image': path, 'masks': [paths, '_mask' first]}} after the name and count checks (no pixel read)."""
    top = {p.name for p in raw.iterdir()}
    if root not in top or top - ALLOWED_TOP_LEVEL - {root}:
        raise AdapterError(f"busi: {raw} holds {sorted(top)}; expected {root!r} (and _downloads, _derived)")
    base = raw / root
    folders = {p.name for p in base.iterdir()}
    if folders != set(CLASSES):
        raise AdapterError(f"busi: {base} holds {sorted(folders)}; expected the class folders {list(CLASSES)}")
    items: dict[tuple[str, int], dict] = {}
    masks: dict[tuple[str, int], list[tuple[int, Path]]] = defaultdict(list)
    for cls in CLASSES:
        for p in sorted((base / cls).iterdir()):
            m = NAME.match(p.name)
            if not p.is_file() or not m or m.group(1) != cls:
                raise AdapterError(f"busi: unexpected entry {cls}/{p.name}")
            key = (cls, int(m.group(2)))
            if m.group(3):
                masks[key].append((int(m.group(4) or 0), p))
            else:
                items[key] = {"image": p}
    for key, ms in masks.items():
        if key not in items:
            raise AdapterError(f"busi: mask without image: {key}")
    for key, it in items.items():
        ks = sorted(masks.get(key, []))
        if not ks or ks[0][0] != 0:
            raise AdapterError(f"busi: image without its '_mask' file: {key}")
        if [k for k, _ in ks] != list(range(len(ks))):
            raise AdapterError(f"busi: mask numbering of {key} is {[k for k, _ in ks]}")
        it["masks"] = [p for _, p in ks]
    counts = Counter(cls for cls, _ in items)
    if dict(counts) != {k: int(v) for k, v in expected.items()}:
        raise AdapterError(f"busi: images per class {dict(counts)}, expected {expected}")
    for cls in CLASSES:
        nums = sorted(n for c, n in items if c == cls)
        if nums != list(range(1, len(nums) + 1)):
            raise AdapterError(f"busi: {cls} numbers are not 1..{len(nums)}")
    return items


def read_lesions(mask_paths: list[Path], size: tuple[int, int], min_area: int) -> tuple[np.ndarray, list[list[float]], int]:
    """(union label map 0 / 255 without specks, one box per mask file, speck pixels dropped). Raises on a size mismatch or
    a mask file without a component of min_area or more."""
    union = np.zeros((size[1], size[0]), bool)
    boxes, specks = [], 0
    for p in mask_paths:
        with Image.open(p) as im:
            if im.size != size:
                raise AdapterError(f"busi: {p.name} is {im.size}, its image is {size}")
            a = np.asarray(im.convert("L")) > 127
        lab, n = ndimage.label(a, structure=EIGHT)
        areas = np.bincount(lab.ravel(), minlength=n + 1)
        keep_ids = [i for i in range(1, n + 1) if areas[i] >= min_area]
        if not keep_ids:
            raise AdapterError(f"busi: lesion mask {p.name} has no component of {min_area} px or more")
        kept = np.isin(lab, keep_ids)
        specks += int(a.sum() - kept.sum())
        ys, xs = np.nonzero(kept)
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        boxes.append([float(x0), float(y0), float(x1 - x0), float(y1 - y0)])
        union |= kept
    return (union.astype(np.uint8) * 255), boxes, specks


def write_map(arr: np.ndarray, dst: Path) -> None:
    """Write the label map unless an identical one is there (atomic replace)."""
    if dst.exists():
        with Image.open(dst) as old:
            if old.size == (arr.shape[1], arr.shape[0]) and np.array_equal(np.asarray(old), arr):
                return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(arr, mode="L").save(tmp)
    tmp.replace(dst)


def group_images(rels: list[str], pairs: list[list]) -> dict[str, str]:
    """{relpath: group name}: union-find over the linked pairs, named after the stem of the group's first image in
    (class, number) order."""
    comp = union_groups(rels, [(a, b) for a, b, *_ in pairs])
    members = defaultdict(list)
    for r, c in comp.items():
        members[c].append(r)

    def order(r: str):
        m = NAME.match(Path(r).name)
        return CLASSES.index(m.group(1)), int(m.group(2))
    name = {c: Path(min(rs, key=order)).stem for c, rs in members.items()}
    return {r: name[c] for r, c in comp.items()}


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if not ctx.usable("train"):                    # no official split: every image is training material
        return
    root = a["root"]
    min_area = int(a.get("min_area", 16))
    items = scan_layout(ctx.raw, root, a["expected_counts"])
    order = sorted(items, key=lambda k: (CLASSES.index(k[0]), k[1]))
    rel = {k: f"{root}/{k[0]}/{items[k]['image'].name}" for k in order}
    paths = {rel[k]: items[k]["image"] for k in order}
    pairs = tiered_pairs(paths, a["near_dup_tiers"], int(a.get("near_dup_thumb", 64)),
                         ctx.raw / "_derived" / "near_dup_pairs.json")
    group_of = group_images(sorted(paths), pairs)
    classes_in = defaultdict(set)
    for k in order:
        classes_in[group_of[rel[k]]].add(k[0])
    conflicted = {g for g, cs in classes_in.items() if len(cs) > 1}
    ctx.stats["images"] += len(order)
    ctx.stats["near_dup_pairs"] += len(pairs)
    ctx.stats["near_dup_pairs_cross_class"] += sum(1 for x, y, *_ in pairs if x.split("/")[1] != y.split("/")[1])
    ctx.stats["groups"] += len(classes_in)
    ctx.stats["conflicting_class_groups"] += len(conflicted)
    seen_bytes: dict[tuple[str, str], str] = {}
    for k in order:
        cls, n = k
        r, g = rel[k], group_of[rel[k]]
        if g in conflicted:
            ctx.stats["skip:conflicting_class_group"] += 1
            continue
        img = items[k]["image"]
        digest = hashlib.md5(img.read_bytes()).hexdigest()
        if (g, digest) in seen_bytes:
            ctx.stats["skip:byte_copy"] += 1
            continue
        seen_bytes[(g, digest)] = r
        with Image.open(img) as im:
            size = im.size
        fields = {"labels": [cls], "size": [size[0], size[1]], "busi_number": n, "group_override": g}
        if cls == "normal":
            for p in items[k]["masks"]:
                with Image.open(p) as m:
                    if m.size != size:
                        raise AdapterError(f"busi: {p.name} is {m.size}, its image is {size}")
                    if np.asarray(m.convert("L")).max() > 0:
                        raise AdapterError(f"busi: normal image mask {p.name} has foreground")
            ctx.stats["records_normal"] += 1
        else:
            lm, boxes, specks = read_lesions(items[k]["masks"], size, min_area)
            dst = ctx.raw / "_derived" / "masks" / cls / f"{img.stem}.png"
            write_map(lm, dst)
            ctx.stats["skip:mask_speck_px"] += specks
            ctx.stats["boxes"] += len(boxes)
            ctx.stats[f"records_{cls}"] += 1
            fields.update(mask=str(dst), mask_values={"255": cls}, mask_labels=[cls], boxes=boxes,
                          box_labels=[cls] * len(boxes), count=len(boxes), mask_files=len(items[k]["masks"]))
        yield ctx.record(img, r, "train", **fields)
