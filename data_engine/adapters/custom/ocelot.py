"""OCELOT adapters (Lunit OCELOT 2023 v1.0.1, Zenodo record 8417503, CC BY-NC 4.0 under Lunit's terms; registry
ocelot_cell_<organ> (adapter_args.mode 'cell') and ocelot_tissue_<organ> (mode 'tissue'), download_group ocelot).

Layout (downloaded 2026-11-26 by data_engine.download with fetch_config ocelot: only the members on
fetch_lists/ocelot_members.json were requested, by HTTP range requests, so no val or test byte is on disk):
  /home/prachh/work/mmbu/raw/ocelot/ocelot2023_v1.0.1/
    metadata.json                          per-sample metadata of every split (train, val and test ids)
    images/train/cell/NNN.jpg              1024 x 1024 px cell patch at about 0.2 um/px
    images/train/tissue/NNN.jpg            1024 x 1024 px tissue patch at about 0.8 um/px (holds the cell patch)
    annotations/train/cell/NNN.csv         'x,y,label' per line, no header (label 1 = Background Cell, 2 = Tumor Cell)
    annotations/train/tissue/NNN.png       label map: 1 = Background, 2 = Cancer Area, 255 = Unknown
  NNN = 001-400 (official train). Val ids 401-537 and test ids 538-667 are never fetched; the adapter refuses any
  file under images/test or annotations/test and any listed test id on disk.

Splits and groups (decided from the id and metadata.json before any image or annotation is opened):
  - official split = the id range of adapter_args.split_ids (the folder holding the file); metadata.json 'subset' must
    agree, else AdapterError. Only split.use (train) is read;
  - organ: metadata.json 'organ' must equal adapter_args.organ (the sibling entries take the other organs);
  - group = TCGA participant barcode (first 12 characters of slide_name, must match TCGA-XX-XXXX); the train/holdout
    side is core's group hash under holdout_namespace 'tcga' (tcga_common.holdout), shared with bcss, nucls, tcga_ut
    and monusac2020_*;
  - skipped before reading: patients on the shared TCGA test-patient list (tcga_common.excluded_patients, pinned by
    adapter_args.test_patients_sha256); train samples of a patient who also has a val or test sample in metadata.json
    (the official split is per slide; only slide_name / organ / subset of val and test entries are read); samples
    whose TCGA sample type (barcode characters 14-15) is not '01' (primary tumour). Non-'-DX' (frozen) slides are
    counted (stat slide:non_dx).

Mode 'cell' (ungrounded_classification + counting): each CSV point must carry a label_values key, else AdapterError.
  Classification crops (adapter_args.crops): per class, points in sha1('<id>:<class>:<row>') order; skipped when the
  crops.side crop centred on the point crosses the patch border, when a point of the other class lies closer than
  min_other_class_dist px, beyond max_per_class_per_patch, or closer than min_spacing px to a kept point of that
  class. The crop is upscaled x crops.upscale (bicubic) and written once to
  _derived/cell_crops/NNN_<class index>_x<X>_y<Y>.jpg (JPEG q95 4:4:4, X/Y = top-left in patch pixels).
  Counting windows (adapter_args.count_windows): per class, squares of `sizes` px on a `stride` grid inside the patch;
  a window qualifies when no point of that class lies within border_margin px of its edge (inside or outside: a cell
  cut by the edge) and min_count <= count <= max_count; per class at most max_per_patch_per_class windows with IoU <=
  max_iou, chosen in a random order seeded by the download group, the id and the class. The window is upscaled so its
  side is upscale_to_max_side px and written once to _derived/count_windows/NNN_<class index>_x<X>_y<Y>_s<S>.jpg.
  Record: labels [class] + the other class when one of its points lies inside the window (so a mixed window is never
  a classification item), count, count_label, no boxes. adapter_args.exclude_count_ids (patches whose cells are not
  exhaustively labelled, from the contact-sheet review) yield no counting windows, and adapter_args.counting false
  turns counting off (the 2026-11-26 review of point-annotated windows found many visible nuclei without a point).
  label_check: before any record, every cell point of the organ's train samples is mapped into its tissue patch (the
  cell patch is the 256 x 256 px window of the tissue patch centred at patch_x_offset / patch_y_offset x 1024) and the
  share of Tumor Cell points on Cancer Area pixels must exceed the share of Background Cell points there (else the
  label indices are swapped: AdapterError); the shares are stats.

Mode 'tissue' (grounded_mask + grounded_box + ungrounded_classification): every mask must be 1024 x 1024 mode L/P with
  values in mask_values (255 = Unknown, never a region), else AdapterError.
  - one record per patch: the image and the raw label map (mask_values lists the classes with >= min_area px; 255
    and smaller classes are ignore pixels), mask_labels = those classes, boxes = the 8-connected components of each
    class with >= min_area px whose box covers at most max_box_frac of the patch, largest first, at most
    max_boxes_per_class per class; labels [] (a whole patch is never a classification item);
  - the four quadrants (tiles.side px): a quadrant whose labelled pixels are >= tiles.min_class_frac one class and
    whose Unknown pixels are <= tiles.max_unknown_frac becomes a classification record, written once to
    _derived/tissue_quadrants/NNN_q<k>.jpg (JPEG q95 4:4:4).
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.tcga_common import excluded_patients, holdout
from data_engine.guard import assert_not_quarantined

MODES = ("cell", "tissue")
BARCODE = re.compile(r"^TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}$")
EIGHT = np.ones((3, 3), dtype=bool)
PATCH = 1024


# ---- metadata, splits, groups -----------------------------------------------------------------------------------------
@lru_cache(maxsize=4)
def _load_meta(path: str) -> dict[int, dict]:
    """{id: sample dict} from metadata.json: a dict keyed by id (possibly under 'sample_pairs') or a list of samples."""
    data = json.loads(Path(path).read_text())
    if isinstance(data, dict) and isinstance(data.get("sample_pairs"), dict):
        data = data["sample_pairs"]
    if isinstance(data, dict):
        items = data.items()
    elif isinstance(data, list):
        items = [(s.get("id", i + 1), s) for i, s in enumerate(data)]
    else:
        raise AdapterError(f"{path}: unexpected top-level type {type(data).__name__}")
    out = {}
    for k, s in items:
        if not isinstance(s, dict) or "slide_name" not in s or "organ" not in s or "subset" not in s:
            raise AdapterError(f"{path}: sample {k!r} lacks slide_name / organ / subset")
        out[int(k)] = s
    return out


def split_of(sid: int, split_ids: dict) -> str | None:
    for name, (lo, hi) in split_ids.items():
        if int(lo) <= sid <= int(hi):
            return name
    return None


def patient_of(slide_name: str) -> str:
    p = str(slide_name)[:12]
    if not BARCODE.match(p):
        raise AdapterError(f"slide_name {slide_name!r} does not start with a TCGA participant barcode")
    return p


def _refuse_test_files(ctx: Context, root: Path, split_ids: dict) -> None:
    for sub in ("images/test", "annotations/test"):
        if (root / sub).exists() and any((root / sub).rglob("*")):
            raise AdapterError(f"official test files on disk under {root / sub}: they must never be fetched")
    lo, hi = (int(v) for v in split_ids["test"])
    for p in root.glob("*/*/*/*"):
        if p.stem.isdigit() and lo <= int(p.stem) <= hi:
            raise AdapterError(f"{p}: an official test id is on disk")


def _samples(ctx: Context) -> list[tuple[int, str, dict, str]]:
    """(id, official split, metadata sample, patient) of this entry's organ in the usable splits, after the TCGA
    test-patient list, the patient-leak rule and the sample-type rule; decided before any image or annotation."""
    a = ctx.args
    root = ctx.raw / a["root"]
    split_ids = {k: tuple(v) for k, v in a["split_ids"].items()}
    _refuse_test_files(ctx, root, split_ids)
    meta = _load_meta(str(ctx.raw / a["metadata_file"]))
    organs = sorted({s["organ"] for s in meta.values()})
    if a.get("expected_organs") and organs != sorted(a["expected_organs"]):
        raise AdapterError(f"metadata.json organs {organs} != adapter_args.expected_organs")
    if a["organ"] not in organs:
        raise AdapterError(f"organ {a['organ']!r} not in metadata.json organs {organs}")
    leak = set()
    for sid, s in meta.items():
        sp = split_of(sid, split_ids)
        if sp is None:
            raise AdapterError(f"metadata id {sid} is outside every split_ids range")
        if s["subset"] != sp:
            raise AdapterError(f"metadata id {sid}: subset {s['subset']!r} but id range {sp!r}")
        if sp != "train":
            leak.add(patient_of(s["slide_name"]))
    excluded = excluded_patients(a)
    out = []
    for sid in sorted(meta):
        s = meta[sid]
        sp = split_of(sid, split_ids)
        if s["organ"] != a["organ"]:
            continue
        if not ctx.usable(sp):
            continue
        ctx.stats["organ_samples_in_usable_splits"] += 1
        pat = patient_of(s["slide_name"])
        if "-DX" not in s["slide_name"]:
            ctx.stats["slide:non_dx"] += 1
        if pat in excluded:
            ctx.stats["skip:tcga_test_patient"] += 1
            continue
        if pat in leak:
            ctx.stats["skip:patient_in_val_or_test"] += 1
            continue
        if str(s["slide_name"])[13:15] != "01":
            ctx.stats["skip:sample_type_not_01"] += 1
            continue
        out.append((sid, sp, s, pat))
    ctx.stats["samples_used"] = len(out)
    ctx.stats["slides_used"] = len({s["slide_name"] for _, _, s, _ in out})
    ctx.stats["patients_used"] = len({p for *_, p in out})
    return out


def _record(ctx: Context, image: Path, rel: str, split: str, patient: str, **fields) -> dict:
    rec = ctx.record(image, rel, split, group_override=patient, **fields)
    rec["split"] = holdout(ctx, patient)
    return rec


def save_once(img: Image.Image, path: Path) -> bool:
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.jpg")
    img.save(tmp, format="JPEG", quality=95, subsampling=0)
    os.replace(tmp, path)
    return True


def iter_records(ctx: Context) -> Iterator[dict]:
    assert_not_quarantined(ctx.raw)
    mode = ctx.args.get("mode")
    if mode not in MODES:
        raise AdapterError(f"unknown mode {mode!r} (one of {MODES})")
    yield from (_iter_cell if mode == "cell" else _iter_tissue)(ctx)


# ---- mode 'cell' ------------------------------------------------------------------------------------------------------
def read_points(path: Path, label_values: dict[str, str]) -> list[tuple[int, int, str]]:
    pts = []
    with open(path, newline="") as f:
        for row in csv.reader(f):
            if not row or not "".join(row).strip():
                continue
            if len(row) != 3:
                raise AdapterError(f"{path.name}: line {row!r} is not 'x,y,label'")
            x, y, c = (v.strip() for v in row)
            if c not in label_values:
                raise AdapterError(f"{path.name}: unknown cell label {c!r}")
            pts.append((int(float(x)), int(float(y)), label_values[c]))
    return pts


def label_check(ctx: Context, root: Path, samples, label_values) -> None:
    on_ca, total = Counter(), Counter()
    tc, bc = label_values["2"], label_values["1"]
    for sid, sp, s, _ in samples:
        pts = read_points(root / f"annotations/{sp}/cell/{sid:03d}.csv", label_values)
        with Image.open(root / f"annotations/{sp}/tissue/{sid:03d}.png") as im:
            tm = np.asarray(im)
        cx, cy = float(s["patch_x_offset"]) * PATCH, float(s["patch_y_offset"]) * PATCH
        for x, y, lab in pts:
            tx, ty = int(cx - 128 + x / 4.0), int(cy - 128 + y / 4.0)
            if 0 <= tx < tm.shape[1] and 0 <= ty < tm.shape[0]:
                total[lab] += 1
                on_ca[lab] += int(tm[ty, tx] == 2)
    share = {lab: on_ca[lab] / total[lab] for lab in total if total[lab]}
    ctx.stats["label_check:tc_on_cancer_area_pct"] = round(100 * share.get(tc, 0.0), 1)
    ctx.stats["label_check:bc_on_cancer_area_pct"] = round(100 * share.get(bc, 0.0), 1)
    ctx.stats["label_check:tc_points"], ctx.stats["label_check:bc_points"] = total[tc], total[bc]
    if total[tc] and total[bc] and share[tc] <= share[bc]:
        raise AdapterError(f"label_check: Tumor Cell points on Cancer Area {share[tc]:.2f} <= Background Cell "
                           f"{share[bc]:.2f}: label indices look swapped")


def crop_points(sid: int, pts, p: dict) -> list[tuple[int, int, int, str]]:
    """[(row, x, y, class)] of the points kept for classification crops (module docstring)."""
    side, half = int(p["side"]), int(p["side"]) // 2
    arr = np.array([(x, y) for x, y, _ in pts], dtype=float).reshape(-1, 2)
    labs = [lab for *_, lab in pts]
    kept: list[tuple[int, int, int, str]] = []
    for cls in sorted(set(labs)):
        order = sorted((i for i, lab in enumerate(labs) if lab == cls),
                       key=lambda i: hashlib.sha1(f"{sid}:{cls}:{i}".encode()).hexdigest())
        mine: list[tuple[int, int]] = []
        for i in order:
            if len(mine) >= int(p["max_per_class_per_patch"]):
                break
            x, y = pts[i][0], pts[i][1]
            if x - half < 0 or y - half < 0 or x - half + side > PATCH or y - half + side > PATCH:
                continue
            other = [j for j, lab in enumerate(labs) if lab != cls]
            if other and np.hypot(*(arr[other] - [x, y]).T).min() < float(p["min_other_class_dist"]):
                continue
            if any(np.hypot(x - mx, y - my) < float(p["min_spacing"]) for mx, my in mine):
                continue
            mine.append((x, y))
            kept.append((i, x, y, cls))
    return kept


def count_windows(sid: int, pts, cls: str, p: dict, key: str) -> list[tuple[int, int, int, int]]:
    """[(x, y, size, count)] of the counting windows of one class (module docstring)."""
    xy = np.array([(x, y) for x, y, lab in pts if lab == cls], dtype=float).reshape(-1, 2)
    if not len(xy):
        return []
    m, st = int(p["border_margin"]), int(p["stride"])
    cands = []
    for s in p["sizes"]:
        s = int(s)
        for y0 in range(0, PATCH - s + 1, st):
            for x0 in range(0, PATCH - s + 1, st):
                inside = (xy[:, 0] >= x0) & (xy[:, 0] < x0 + s) & (xy[:, 1] >= y0) & (xy[:, 1] < y0 + s)
                n = int(inside.sum())
                if not int(p["min_count"]) <= n <= int(p["max_count"]):
                    continue
                outer = (xy[:, 0] >= x0 - m) & (xy[:, 0] < x0 + s + m) & (xy[:, 1] >= y0 - m) & (xy[:, 1] < y0 + s + m)
                core = (xy[:, 0] >= x0 + m) & (xy[:, 0] < x0 + s - m) & (xy[:, 1] >= y0 + m) & (xy[:, 1] < y0 + s - m)
                if (outer & ~core).any():
                    continue
                cands.append((x0, y0, s, n))
    random.Random(f"{key}:{sid}:{cls}").shuffle(cands)
    taken: list[tuple[int, int, int, int]] = []
    for c in cands:
        if len(taken) >= int(p["max_per_patch_per_class"]):
            break
        if all(_iou(c, t) <= float(p["max_iou"]) for t in taken):
            taken.append(c)
    return taken


def _iou(a, b) -> float:
    ax, ay, asz = a[:3]
    bx, by, bsz = b[:3]
    iw = max(0, min(ax + asz, bx + bsz) - max(ax, bx))
    ih = max(0, min(ay + asz, by + bsz) - max(ay, by))
    inter = iw * ih
    return inter / float(asz * asz + bsz * bsz - inter)


def _iter_cell(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    root = ctx.raw / a["root"]
    label_values = {str(k): v for k, v in a["label_values"].items()}
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    if set(label_values.values()) != natives or set(label_values) != {"1", "2"}:
        raise AdapterError(f"label_values {label_values} must map '1' and '2' to the registry natives {sorted(natives)}")
    cls_index = {v: k for k, v in label_values.items()}
    samples = _samples(ctx)
    label_check(ctx, root, samples, label_values)
    p, cw = a["crops"], a["count_windows"]
    up, side = int(p["upscale"]), int(p["side"])
    key = (ctx.entry.get("source") or {}).get("download_group") or ctx.entry["id"]
    no_count = {int(i) for i in a.get("exclude_count_ids") or []}
    for sid, sp, s, pat in samples:
        rel_img = f"images/{sp}/cell/{sid:03d}.jpg"
        pts = read_points(root / f"annotations/{sp}/cell/{sid:03d}.csv", label_values)
        ctx.stats["points"] += len(pts)
        if not pts:
            ctx.stats["patches_without_points"] += 1
            continue
        img = None
        for i, x, y, cls in crop_points(sid, pts, p):
            x0, y0 = x - side // 2, y - side // 2
            out = ctx.raw / "_derived" / "cell_crops" / f"{sid:03d}_{cls_index[cls]}_x{x0}_y{y0}.jpg"
            if not out.exists():
                if img is None:
                    with Image.open(root / rel_img) as im:
                        img = im.convert("RGB")
                    if img.size != (PATCH, PATCH):
                        raise AdapterError(f"{rel_img}: size {img.size}, expected {PATCH} x {PATCH}")
                save_once(img.crop((x0, y0, x0 + side, y0 + side)).resize((side * up, side * up), Image.BICUBIC), out)
            ctx.stats[f"records:crop:{cls}"] += 1
            yield _record(ctx, out, f"{rel_img}#pt{i}", sp, pat, labels=[cls], size=[side * up, side * up],
                          point=[x, y], crop_box=[x0, y0, side, side], record_kind="crop", organ=s["organ"])
        if not a.get("counting", True):
            continue
        if sid in no_count:
            ctx.stats["count_skipped_incomplete_patch"] += 1
            continue
        for cls in sorted(set(lab for *_, lab in pts)):
            other = [(x, y) for x, y, lab in pts if lab != cls]
            for x0, y0, sz, n in count_windows(sid, pts, cls, cw, key):
                big = int(cw["upscale_to_max_side"])
                out = ctx.raw / "_derived" / "count_windows" / f"{sid:03d}_{cls_index[cls]}_x{x0}_y{y0}_s{sz}.jpg"
                if not out.exists():
                    if img is None:
                        with Image.open(root / rel_img) as im:
                            img = im.convert("RGB")
                    save_once(img.crop((x0, y0, x0 + sz, y0 + sz)).resize((big, big), Image.BICUBIC), out)
                mixed = any(x0 <= ox < x0 + sz and y0 <= oy < y0 + sz for ox, oy in other)
                labels = [cls] + ([lab for lab in sorted(natives) if lab != cls] if mixed else [])
                ctx.stats[f"records:count:{cls}"] += 1
                yield _record(ctx, out, f"{rel_img}#count:{cls_index[cls]}@{x0},{y0},{sz}", sp, pat, labels=labels,
                              count=n, count_label=cls, size=[big, big], window=[x0, y0, sz], record_kind="count",
                              organ=s["organ"])


# ---- mode 'tissue' ----------------------------------------------------------------------------------------------------
def tissue_fields(lm: np.ndarray, values: dict[int, str], a: dict) -> dict:
    min_area = int(a["min_area"])
    h, w = lm.shape
    present = {v: lab for v, lab in values.items() if int((lm == v).sum()) >= min_area}
    boxes, box_labels = [], []
    for v, lab in sorted(present.items()):
        comp, n = ndimage.label(lm == v, structure=EIGHT)
        areas = np.bincount(comp.ravel())
        areas[0] = 0
        slices = ndimage.find_objects(comp)
        got = 0
        for i in sorted(range(1, n + 1), key=lambda j: (-areas[j], j)):
            if areas[i] < min_area or got >= int(a.get("max_boxes_per_class", 5)):
                break
            ys, xs = slices[i - 1]
            bw, bh = xs.stop - xs.start, ys.stop - ys.start
            if bw * bh > float(a.get("max_box_frac", 0.9)) * w * h:
                continue
            boxes.append([float(xs.start), float(ys.start), float(bw), float(bh)])
            box_labels.append(lab)
            got += 1
    return {"mask_values": {str(v): lab for v, lab in sorted(present.items())} or None,
            "mask_labels": [present[v] for v in sorted(present)], "boxes": boxes, "box_labels": box_labels}


def _iter_tissue(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    root = ctx.raw / a["root"]
    mv = {int(k): v for k, v in a["mask_values"].items()}
    values = {k: v for k, v in mv.items() if v is not None}
    ignore = int(a.get("ignore_value", 255))
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    if set(values.values()) != natives:
        raise AdapterError(f"mask_values {a['mask_values']} must map to exactly the registry natives {sorted(natives)}")
    t = a["tiles"]
    side = int(t["side"])
    for sid, sp, s, pat in _samples(ctx):
        rel_img, rel_mask = f"images/{sp}/tissue/{sid:03d}.jpg", f"annotations/{sp}/tissue/{sid:03d}.png"
        with Image.open(root / rel_mask) as im:
            if im.size != (PATCH, PATCH) or im.mode not in ("L", "P"):
                raise AdapterError(f"{rel_mask}: size {im.size} mode {im.mode}, expected {PATCH} x {PATCH} L/P")
            lm = np.asarray(im)
        bad = set(np.unique(lm).tolist()) - set(mv)
        if bad:
            raise AdapterError(f"{rel_mask}: values {sorted(bad)} not in mask_values")
        for v, lab in values.items():
            ctx.stats[f"pixels:{lab}"] += int((lm == v).sum())
        ctx.stats["pixels:Unknown"] += int((lm == ignore).sum())
        f = tissue_fields(lm, values, a)
        if f["mask_labels"]:
            ctx.stats["records:mask"] += 1
            ctx.stats["boxes"] += len(f["boxes"])
            yield _record(ctx, root / rel_img, rel_img, sp, pat, mask=str(root / rel_mask), size=[PATCH, PATCH],
                          record_kind="patch", organ=s["organ"], **f)
        else:
            ctx.stats["patch_without_region"] += 1
        img = None
        for k, (y0, x0) in enumerate((y, x) for y in range(0, PATCH, side) for x in range(0, PATCH, side)):
            q = lm[y0:y0 + side, x0:x0 + side]
            unknown = float((q == ignore).mean())
            labelled = {lab: int((q == v).sum()) for v, lab in values.items()}
            tot = sum(labelled.values())
            if not tot or unknown > float(t["max_unknown_frac"]):
                ctx.stats["quadrant_rejected:unknown"] += 1
                continue
            lab, n = max(labelled.items(), key=lambda kv: (kv[1], kv[0]))
            if n < float(t["min_class_frac"]) * tot:
                ctx.stats["quadrant_rejected:mixed"] += 1
                continue
            out = ctx.raw / "_derived" / "tissue_quadrants" / f"{sid:03d}_q{k}.jpg"
            if not out.exists():
                if img is None:
                    with Image.open(root / rel_img) as im:
                        img = im.convert("RGB")
                    if img.size != (PATCH, PATCH):
                        raise AdapterError(f"{rel_img}: size {img.size}, expected {PATCH} x {PATCH}")
                save_once(img.crop((x0, y0, x0 + side, y0 + side)), out)
            ctx.stats[f"records:quadrant:{lab}"] += 1
            yield _record(ctx, out, f"{rel_img}#q{k}", sp, pat, labels=[lab], size=[side, side], record_kind="quadrant",
                          quadrant=[x0, y0, side], organ=s["organ"])
