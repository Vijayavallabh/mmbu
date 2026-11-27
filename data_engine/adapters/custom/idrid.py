"""IDRiD adapter (registry entries idrid_dr_grading, idrid_dme_grading and idrid_segmentation; download_group idrid).

Layout (verified 2026-11-27 on the members extracted from the team's manual drop: 'A. Segmentation.zip', 297 of 446
file members, and 'B. Disease Grading.zip', 416 of 520; fetch_config idrid.extract), below <raw>/:
  A. Segmentation/1. Original Images/a. Training Set/IDRiD_<nn>.jpg       54 RGB JPEGs, 4288 x 2848, nn = 01..54
  A. Segmentation/2. All Segmentation Groundtruths/a. Training Set/<folder>/IDRiD_<nn>_<suffix>.tif
      one binary mask per class and image: 4288 x 2848 palette TIFFs (mode P, index 0 = black, 1 = red), indices 0/1 only,
      none empty. 1. Microaneurysms (_MA, all 54 images), 2. Haemorrhages (_HE, 53: none for IDRiD_43), 3. Hard Exudates
      (_EX, 54), 4. Soft Exudates (_SE, 26), 5. Optic Disc (_OD, 54)
  B. Disease Grading/1. Original Images/a. Training Set/IDRiD_<nnn>.jpg   413 RGB JPEGs, 4288 x 2848, nnn = 001..413
  B. Disease Grading/2. Groundtruths/a. IDRiD_Disease Grading_Training Labels.csv
      CRLF; header 'Image name,Retinopathy grade,Risk of macular edema ' (trailing space) plus 9 empty columns; 413 rows
      IDRiD_001..413, one per image file (no image without a row, no row without an image); DR 0-4: 134 / 20 / 136 / 74
      / 49 and DME 0-2: 177 / 41 / 195, the challenge paper's Table 4
  <part>/LICENSE.txt and <part>/CC-BY-4.0.txt (CC BY 4.0)
The testing sets ('b. Testing Set' folders and the testing-labels CSV) were never extracted. LAYOUT names the only
entries allowed in each folder above the files; any other name (a testing folder above all) raises before any image,
mask or label file is opened (names are compared; nothing below an unexpected name is listed). Every file on disk is
therefore official 'train', decided from those folder names, and ctx.usable('train') is checked before anything is read.

Groups (split.group_key image): no patient id is published, and both parts hold the same photographs under different
numbers, so the group is a near-duplicate cluster over the training images of BOTH parts (467): long-hash
(data_engine.decontam.hashing.long_hash) distance <= near_dup_max_dist (0.18), union-find, group = the cluster's smallest
relpath (kvasir_seg.near_dup_groups, cached in <raw>/_derived/near_dup_groups.json). All three entries compute the same
clusters and core's group hash is keyed by the download group 'idrid', so a photograph takes the same holdout side in
every entry. Measured 2026-11-27 on the 467 images: 42 segmentation images are copies of grading images (3 byte-identical:
seg 01 = grading 102, 02 = 366, 03 = 369; 39 re-encoded, distance 0.002-0.022, 64-px thumbnail MAD <= 0.44), 2 are other
photographs of the same eye (seg 26 ~ grading 299 at 0.121, seg 39 ~ grading 271 at 0.151: slightly shifted framing,
brightness-normalised correlation 0.95 / 0.97), and 10 have no counterpart among the grading training images (nearest
0.248-0.446). The grading set holds 5 byte-identical pairs (021 = 391, 028 = 327, 045 = 333, 073 = 375, 079 = 279) and
one same-eye pair (013 ~ 397 at 0.139: correlation 0.98, darker exposure). No pair lies between 0.151 and 0.221; the
closest pairs above (0.221-0.235; 012/070, 012/400, 363/395, 217/293 inspected) are different eyes. The 467 images form
417 groups (50 pairs, no larger cluster).

Grading (mode dr_grading | dme_grading): label = label_codes[value of label_column] in the image's CSV row (header cells
are stripped, so the header 'Risk of macular edema ' matches label_column 'Risk of macular edema'). expected_counts pins
the CSV's per-code counts and any difference raises, as does a code outside label_codes or a row without its image; an
image without a row is skipped (skip:no_label_row; none on disk). The grading images of one cluster must agree on the
entry's grade: then byte-identical copies yield one record (the lowest image number; skip:duplicate_image) and distinct
photographs one record each; otherwise none of the cluster's grading images yields a record (skip:cluster_label_conflict).
Measured: DR conflicts in 021/391 (grades 1 / 2), 028/327 (4 / 3) and 013/397 (3 / 2); DME conflicts in 045/333 (0 / 1).
Records: DR 404 (grades 0-4: 134 / 18 / 132 / 72 / 48), DME 407 (0-2: 174 / 39 / 194).

Segmentation (mode segmentation): one record per image with at least one kept class (54). A class is kept when its mask
exists, is non-empty and has at least min_mask_area_frac x (longer image side)^2 foreground pixels (6e-5: 1,103 px at
4288 x 2848, about 16 px once stored at 512 px; the ddr_lesions rule); a missing mask means 'not annotated as present'
(registry missing_masks). Measured: Microaneurysms is left out for IDRiD_04 (804 px) and IDRiD_43 (914 px). The label map
(uint8, value = position in mask_classes + 1) goes to <raw>/_derived/labelmaps_<tag>/IDRiD_<nn>.png (<tag> = a hash of
the classes, the priority and the visibility setting; rewritten only when its content changes). Pixels in several masks
keep the first class of mask_priority (lesions before the optic disc, so a haemorrhage on the disc stays a haemorrhage).
Measured overlaps are small: Haemorrhages / Optic Disc 3,646 px in 3 images, Haemorrhages / Soft Exudates 1,349 px in 5,
Haemorrhages / Hard Exudates 503 px in 13, Microaneurysms / Soft Exudates 178 px in 1, Microaneurysms / Hard Exudates
175 px in 9, Microaneurysms / Haemorrhages 19 px in 3, Hard / Soft Exudates 8 px in 2. Boxes are the 8-connected
components of each kept class's own mask (not the priority-cut label map), largest first per class, that have at least
box_min_area px and a shorter side of at least min_box_side_frac x longer image side (0.004: 17 px, about 2 px at 512).
labels = mask_labels = the kept classes (sorted); size [w, h]; count = number of boxes.

Cross-part test rule (registry split.notes; PENDING a user decision, so every IDRiD entry carries training_hold): the
registry drops segmentation training images that are grading TEST images and grading training images that are
segmentation TEST images. Either needs the other part's testing images hashed as a reference set (docs/compliance.md
section 4). That has not been approved, and no testing member was extracted or read. Since the 81 segmentation images are
drawn from the 516 graded images, the 10 unmatched segmentation images and the 2 same-eye photographs are probably
grading test images, and some segmentation test images are probably grading training images (42 of the 54 segmentation
training images are); neither set can be identified without the testing images.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.kvasir_seg import near_dup_groups
from data_engine.adapters.masks import components
from data_engine.guard import assert_not_quarantined

SEG, GRAD = "A. Segmentation", "B. Disease Grading"
TRAIN_FOLDER = "a. Training Set"
SEG_IMAGES = f"{SEG}/1. Original Images/{TRAIN_FOLDER}"
SEG_MASKS = f"{SEG}/2. All Segmentation Groundtruths/{TRAIN_FOLDER}"
GRAD_IMAGES = f"{GRAD}/1. Original Images/{TRAIN_FOLDER}"
GRAD_LABELS = f"{GRAD}/2. Groundtruths/a. IDRiD_Disease Grading_Training Labels.csv"
LICENCE_FILES = {"LICENSE.txt", "CC-BY-4.0.txt"}
# folder -> the only entries allowed in it: the official TRAINING members. Anything else (a 'b. Testing Set' folder or
# the testing-labels CSV above all) raises before any file is opened; names are compared, never opened or listed below.
LAYOUT = {
    SEG: {"1. Original Images", "2. All Segmentation Groundtruths"} | LICENCE_FILES,
    GRAD: {"1. Original Images", "2. Groundtruths"} | LICENCE_FILES,
    f"{SEG}/1. Original Images": {TRAIN_FOLDER},
    f"{SEG}/2. All Segmentation Groundtruths": {TRAIN_FOLDER},
    f"{GRAD}/1. Original Images": {TRAIN_FOLDER},
    f"{GRAD}/2. Groundtruths": {GRAD_LABELS.rsplit("/", 1)[1]},
}
SEG_NAME = re.compile(r"^IDRiD_(?P<n>\d{2})\.jpg$")
GRAD_NAME = re.compile(r"^IDRiD_(?P<n>\d{3})\.jpg$")
MODES = ("dr_grading", "dme_grading", "segmentation")
TEST_WORD = re.compile(r"test", re.IGNORECASE)


def check_layout(raw: Path) -> None:
    """Raise unless every folder of LAYOUT holds only its allowed entries (a missing part folder is allowed: the other
    part may still be used). Testing material is named in the error and never opened."""
    for folder, allowed in LAYOUT.items():
        d = raw / folder
        if not d.is_dir():
            continue
        extra = sorted(p.name for p in d.iterdir() if p.name not in allowed)
        if extra:
            kind = "official testing material" if any(TEST_WORD.search(n) for n in extra) else "unexpected entries"
            raise AdapterError(f"idrid: {kind} in {folder}: {extra} (only the training members may be on disk)")


def list_images(raw: Path, folder: str, pattern: re.Pattern) -> dict[str, Path]:
    """{stem: path} of one training-image folder; a name outside `pattern` raises (layout drift, e.g. a .part file)."""
    d = raw / folder
    if not d.is_dir():
        raise AdapterError(f"idrid: {folder} is not on disk")
    out = {}
    for p in sorted(d.iterdir()):
        if not pattern.match(p.name):
            raise AdapterError(f"idrid: unexpected file {folder}/{p.name}")
        out[p.stem] = p
    return out


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_grades(path: Path, id_column: str, label_column: str) -> dict[str, str]:
    """{image id: raw grade} from the training-labels CSV. Header cells are stripped; empty rows and empty trailing
    columns are ignored; a duplicate image id raises."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]] if rows else []
    missing = [c for c in (id_column, label_column) if c not in header]
    if missing:
        raise AdapterError(f"idrid: {path.name} has no column {missing} (header {header})")
    i, j = header.index(id_column), header.index(label_column)
    out: dict[str, str] = {}
    for r in rows[1:]:
        if not any(c.strip() for c in r):
            continue
        key = r[i].strip()
        if key in out:
            raise AdapterError(f"idrid: {path.name} lists {key} twice")
        out[key] = r[j].strip()
    return out


def check_expected(counts: Counter, expected: dict | None) -> None:
    if expected is None:
        return
    want = {str(k): int(v) for k, v in expected.items()}
    got = {k: int(v) for k, v in counts.items()}
    if got != want:
        raise AdapterError(f"idrid: label CSV counts per code {dict(sorted(got.items()))} differ from "
                           f"adapter_args.expected_counts {dict(sorted(want.items()))}")


def select_grading(stems: list[str], grade: dict[str, str], group: dict[str, str], md5: dict[str, str],
                   stats: Counter) -> list[str]:
    """The stems that yield a record (module docstring): per group, all grading images must carry the same grade; then
    byte-identical copies collapse to the lowest stem; otherwise the group's images are all dropped."""
    by_group: dict[str, list[str]] = defaultdict(list)
    for s in sorted(stems):
        by_group[group[s]].append(s)
    keep = set()
    for members in by_group.values():
        if len({grade[s] for s in members}) > 1:
            stats["skip:cluster_label_conflict"] += len(members)
            continue
        seen = set()
        for s in members:
            if md5[s] in seen:
                stats["skip:duplicate_image"] += 1
                continue
            seen.add(md5[s])
            keep.add(s)
    return [s for s in stems if s in keep]


def list_masks(raw: Path, images: dict[str, Path], where: dict[str, tuple[str, str]]) -> dict[str, int]:
    """{class: mask files on disk}. The training ground-truth folder may hold only the class folders, and a class folder
    only 'IDRiD_<nn>_<suffix>.tif' files of images on disk; anything else raises (layout drift)."""
    root = raw / SEG_MASKS
    folders = {folder for folder, _ in where.values()}
    extra = sorted(p.name for p in root.iterdir() if p.name not in folders) if root.is_dir() else []
    if extra:
        raise AdapterError(f"idrid: unexpected entries in {SEG_MASKS}: {extra}")
    out = {}
    for c, (folder, suffix) in where.items():
        d = root / folder
        names = sorted(p.name for p in d.iterdir()) if d.is_dir() else []
        pat = re.compile(rf"^(?P<stem>IDRiD_\d{{2}})_{re.escape(suffix)}\.tif$")
        bad = [n for n in names if not pat.match(n) or pat.match(n)["stem"] not in images]
        if bad:
            raise AdapterError(f"idrid: unexpected files in {SEG_MASKS}/{folder}: {bad[:5]}")
        out[c] = len(names)
    return out


def read_mask(path: Path) -> np.ndarray:
    """bool HxW foreground of one class mask: palette index (mode P, indices 0/1) or grey value (L, 1) above 0."""
    with Image.open(path) as im:
        mode = im.mode
        if mode not in ("P", "L", "1"):
            raise AdapterError(f"idrid: {path.name} has mode {mode}, expected a palette or grey mask")
        a = np.asarray(im)
    if mode == "P" and a.size and int(a.max()) > 1:
        raise AdapterError(f"idrid: {path.name} uses palette indices above 1")
    return a > 0


def settings_tag(classes: list[str], priority: list[str], min_frac: float) -> str:
    payload = json.dumps({"classes": classes, "priority": priority, "min_mask_area_frac": min_frac})
    return hashlib.sha1(payload.encode()).hexdigest()[:10]


def _write_png_if_changed(dst: Path, lm: np.ndarray) -> None:
    if dst.exists():
        with Image.open(dst) as old:
            if np.array_equal(np.asarray(old), lm):
                return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(lm).save(tmp, format="PNG")
    tmp.replace(dst)


def _grading_records(ctx: Context, images: dict[str, Path], groups: dict[str, str]) -> Iterator[dict]:
    a = ctx.args
    codes = {str(k): v for k, v in a["label_codes"].items()}
    grades = read_grades(ctx.raw / GRAD_LABELS, a["id_column"], a["label_column"])
    check_expected(Counter(grades.values()), (a.get("expected_counts") or {}).get("train"))
    unknown = sorted({g for g in grades.values() if g not in codes})
    if unknown:
        raise AdapterError(f"idrid: grades {unknown} in {a['label_column']!r} are not in adapter_args.label_codes")
    orphans = sorted(set(grades) - set(images))
    if orphans:
        raise AdapterError(f"idrid: {len(orphans)} CSV rows without an image (e.g. {orphans[:3]}): incomplete extraction?")
    stems = []
    for s in images:
        if s in grades:
            stems.append(s)
        else:
            ctx.stats["skip:no_label_row"] += 1
    rel = {s: images[s].relative_to(ctx.raw).as_posix() for s in stems}
    keep = select_grading(stems, grades, {s: groups[rel[s]] for s in stems}, {s: _md5(images[s]) for s in stems},
                          ctx.stats)
    for s in keep:
        with Image.open(images[s]) as im:
            w, h = im.size
        native = codes[grades[s]]
        ctx.stats[f"grade:{grades[s]}"] += 1
        yield ctx.record(images[s], rel[s], "train", labels=[native], size=[w, h], group_override=groups[rel[s]],
                         image_id=s)


def _segmentation_records(ctx: Context, images: dict[str, Path], groups: dict[str, str]) -> Iterator[dict]:
    a = ctx.args
    spec = [dict(c) for c in a["mask_classes"]]
    classes = [c["native"] for c in spec]
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    if set(classes) - natives:
        raise AdapterError(f"idrid: mask_classes {sorted(set(classes) - natives)} are not registry natives")
    where = {c["native"]: (c["folder"], c["suffix"]) for c in spec}
    priority = list(a.get("mask_priority") or classes)
    if sorted(priority) != sorted(classes):
        raise AdapterError("idrid: mask_priority must list every mask class once")
    files = list_masks(ctx.raw, images, where)
    expected = a.get("expected_mask_files")
    if expected is not None and {str(k): int(v) for k, v in expected.items()} != files:
        raise AdapterError(f"idrid: mask files per class {files} differ from adapter_args.expected_mask_files {expected}")
    min_frac = float(a.get("min_mask_area_frac", 0.0))
    side_frac = float(a.get("min_box_side_frac", 0.0))
    box_min_area = int(a.get("box_min_area", 1))
    value = {c: i + 1 for i, c in enumerate(classes)}
    derived = ctx.raw / "_derived" / f"labelmaps_{settings_tag(classes, priority, min_frac)}"
    for stem, path in images.items():
        rel = path.relative_to(ctx.raw).as_posix()
        with Image.open(path) as im:
            w, h = im.size
        min_visible = min_frac * max(w, h) ** 2
        masks: dict[str, np.ndarray] = {}
        for c in classes:
            folder, suffix = where[c]
            mp = ctx.raw / SEG_MASKS / folder / f"{stem}_{suffix}.tif"
            if not mp.is_file():
                ctx.stats[f"missing_mask:{c}"] += 1
                continue
            m = read_mask(mp)
            if m.shape != (h, w):
                raise AdapterError(f"idrid: {mp.name} is {m.shape[1]} x {m.shape[0]}, its image {w} x {h}")
            area = int(np.count_nonzero(m))
            if area == 0:
                ctx.stats[f"empty_mask:{c}"] += 1
                continue
            if area < min_visible:
                ctx.stats[f"small_mask:{c}"] += 1
                continue
            masks[c] = m
        lm = np.zeros((h, w), np.uint8)
        for c in priority:
            if c in masks:
                lm[masks[c] & (lm == 0)] = value[c]
        kept = sorted(c for c in masks if (lm == value[c]).any())
        for c in set(masks) - set(kept):
            ctx.stats[f"covered_by_priority:{c}"] += 1
        if not kept:
            ctx.stats["skip:no_kept_class"] += 1
            continue
        boxes, box_labels = [], []
        min_side = side_frac * max(w, h)
        for c in classes:
            if c not in kept:
                continue
            for b in components(masks[c].view(np.uint8), 1, box_min_area):
                if min(b[2], b[3]) < min_side:
                    ctx.stats[f"small_box:{c}"] += 1
                    continue
                boxes.append([float(t) for t in b])
                box_labels.append(c)
        dst = derived / f"{stem}.png"
        _write_png_if_changed(dst, lm)
        for c in kept:
            ctx.stats[f"class:{c}"] += 1
        yield ctx.record(path, rel, "train", labels=kept, mask=str(dst), mask_values={str(value[c]): c for c in kept},
                         mask_labels=kept, boxes=boxes, box_labels=box_labels, count=len(boxes), size=[w, h],
                         group_override=groups[rel], image_id=stem)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    mode = a.get("mode")
    if mode not in MODES:
        raise AdapterError(f"idrid: adapter_args.mode must be one of {MODES}, not {mode!r}")
    check_layout(ctx.raw)                        # before anything else is listed or opened
    if not ctx.usable("train"):                  # every file on disk is official train (folder names checked above)
        return
    seg = list_images(ctx.raw, SEG_IMAGES, SEG_NAME)
    grad = list_images(ctx.raw, GRAD_IMAGES, GRAD_NAME)
    paths = {p.relative_to(ctx.raw).as_posix(): p for p in (*seg.values(), *grad.values())}
    groups = near_dup_groups(paths, float(a.get("near_dup_max_dist", 0.18)), ctx.raw / "_derived" / "near_dup_groups.json")
    sizes = Counter(groups.values())
    ctx.stats["groups_both_parts"] += len(sizes)
    ctx.stats["images_in_shared_groups"] += sum(k for k in sizes.values() if k > 1)
    if mode == "segmentation":
        yield from _segmentation_records(ctx, seg, groups)
    else:
        yield from _grading_records(ctx, grad, groups)
