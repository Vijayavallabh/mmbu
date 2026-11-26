"""ISIC 2017 Parts 1 and 3 adapter (registry entry isic2017_task1_3, download_group isic2017).

Layout (verified 2026-11-01; only the three training refs are downloaded, never the validation or Test_v2 packages):
  - ISIC-2017_Training_Data/ holds ISIC_<7 digits>.jpg (2,000 RGB JPEGs, ISIC_0000000-ISIC_0015295) and
    ISIC-2017_Training_Data_metadata.csv (not used). The zip's 2,000 Part 2 superpixel maps (ISIC_<id>_superpixels.png)
    are never extracted (fetch_config.yaml isic2017.extract.exclude), and the image glob ISIC_???????.jpg would not
    match them anyway.
  - ISIC-2017_Training_Part1_GroundTruth/ISIC_<id>_segmentation.png: one expert lesion mask per image.
  - _downloads/ISIC-2017_Training_Part3_GroundTruth.csv (a non-archive file, kept there by the fetcher): the header
    'image_id,melanoma,seborrheic_keratosis', CRLF, then one row per image with one-hot cells '0.0' / '1.0'. A row with
    0 in both columns is a nevus (task page /landing/2017/44/). The CSV, the masks and the JPEGs name the same 2,000 ids.
The csv adapter cannot attach masks or derive a class from all-zero one-hot cells, hence this module.

Labels: onehot_cols maps a column position to a registry native (the header must equal table_header, so a reordered
table stops the run), and zero_label is the native of a row whose cells are all 0. A row with several 1 cells or a
cell that is neither 0 nor 1 has no label; an id whose rows disagree is skipped. The table's label counts must equal
expected_counts (the task page and paper counts), else the run stops before any record is produced.

Records: labels = [diagnosis] feeds ungrounded classification. When the image's lesion mask is usable, the record also
carries it with mask_values {255: diagnosis} (one primary lesion per image, labelled with the image's diagnosis) and
one box around the largest lesion component (box_min_area) for the grounded mask and box tasks. The mask is read
through convert('L') and thresholded at mask_threshold. The renderer reads mask files without conversion, so any mask
that is not already an 'L' file with values {0, 255} is rewritten as one under <raw>/_derived/isic2017_masks/. A mask
that is missing, wrongly sized, empty or covers max_mask_frac or more of the image adds no mask or box (counted), and
the image keeps its classification label.

Splits: the image folder decides (split_from dir, split_map). Only ISIC-2017_Training_Data is on disk; a validation or
Test_v2 folder, or any unknown folder, would be skipped by ctx.usable before any of its files is opened.

Groups and holdout: the group is the ISIC id (split.group_key image; the package has no patient or lesion ids), except
for the images listed in lesion_groups ({lesion_id: [ISIC ids]}), which take the lesion id that isic2019 and
isic2018_task1_2 already use for them. The train/holdout slice is hashed under holdout_namespace (holdout_split from
isic2016_task2b), so an image shared with another ISIC entry lands on the same side in both.
exclude_id_files: as in isic2018_task1_2 (listed ISIC ids are skipped before any of their files is opened).
"""
from __future__ import annotations

import csv
import os
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, image_size
from data_engine.adapters.custom.isic2016_task2b import holdout_split     # one holdout definition for all ISIC entries
from data_engine.adapters.custom.isic2018_task1_2 import excluded_ids, isic_id
from data_engine.adapters.masks import components

TRUE_CELLS = {"1", "1.0"}
FALSE_CELLS = {"0", "0.0"}
DERIVED_MASKS = "_derived/isic2017_masks"


def onehot_columns(onehot_cols: dict, zero_label: str, natives: set[str]) -> dict[int, str]:
    """{"1": native, ...} from the registry -> {1: native, ...}. Every native, zero_label included, must be a registry
    native, and no native may name two columns."""
    cols = {int(k): str(v) for k, v in (onehot_cols or {}).items()}
    names = list(cols.values()) + [zero_label]
    bad = sorted(set(names) - natives)
    if not cols or bad or len(set(names)) != len(names):
        raise AdapterError(f"isic2017: onehot_cols {onehot_cols!r} / zero_label {zero_label!r} must name distinct registry "
                           f"natives (not natives: {bad})")
    return cols


def row_label(row: list[str], cols: dict[int, str], zero_label: str) -> str | None:
    """One-hot cells -> native: the column whose cell is 1, or zero_label when every cell is 0. None when a cell is
    neither 0 nor 1 or several cells are 1."""
    cells = {c: (row[c].strip() if c < len(row) else "") for c in cols}
    if any(v not in TRUE_CELLS | FALSE_CELLS for v in cells.values()):
        return None
    hot = [cols[c] for c in sorted(cols) if cells[c] in TRUE_CELLS]
    if len(hot) > 1:
        return None
    return hot[0] if hot else zero_label


def read_diagnoses(path: Path, id_col: int, cols: dict[int, str], zero_label: str,
                   header: list[str] | None) -> dict[str, list[str | None]]:
    """{ISIC id: [row label, ...]} (one entry per table row, None for a row without a label). The first row is the
    header and must equal `header` when that is given."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.reader(f) if any(c.strip() for c in r)]
    if not rows:
        raise AdapterError(f"isic2017: {path.name} is empty")
    if header is not None and [c.strip() for c in rows[0]] != [str(h) for h in header]:
        raise AdapterError(f"isic2017: {path.name} header {rows[0]!r} != table_header {header!r}")
    out: dict[str, list[str | None]] = {}
    for r in rows[1:]:
        out.setdefault(isic_id(r[id_col]), []).append(row_label(r, cols, zero_label))
    return out


def table_label(found: list[str | None]) -> tuple[str | None, str | None]:
    """(label, None) for an id whose rows all carry the same label, else (None, skip reason)."""
    if any(v is None for v in found):
        return None, "skip:bad_csv_row"
    if len(set(found)) != 1:
        return None, "skip:conflicting_csv_rows"
    return found[0], None


def check_counts(diagnoses: dict[str, list[str | None]], expected: dict | None) -> Counter:
    """Label counts over the table's ids (one per id); raise if they differ from `expected` (when given)."""
    counts = Counter(lab for lab, _ in map(table_label, diagnoses.values()) if lab is not None)
    if expected and dict(counts) != {str(k): int(v) for k, v in expected.items()}:
        raise AdapterError(f"isic2017: table label counts {dict(counts)} != expected_counts {dict(expected)}")
    return counts


def lesion_map(lesion_groups: dict | None) -> dict[str, str]:
    """{lesion_id: [ISIC ids]} -> {ISIC id: lesion_id}; an id listed under two lesions is an error."""
    out: dict[str, str] = {}
    for les, ids in (lesion_groups or {}).items():
        for i in ids or []:
            i = isic_id(str(i))
            if out.get(i, str(les)) != str(les):
                raise AdapterError(f"isic2017: {i} is listed under lesion_groups {out[i]} and {les}")
            out[i] = str(les)
    return out


def lesion_mask(ctx: Context, mpath: Path, size: tuple[int, int], thr: int) -> tuple[Path | None, np.ndarray | None]:
    """(path of an 'L' {0, 255} mask that reads correctly without conversion, HxW bool lesion), or (None, None) if the
    mask does not match the image size. Other masks are rewritten once under DERIVED_MASKS."""
    with Image.open(mpath) as im:
        if im.size != tuple(size):                    # from the header: a wrongly sized mask is never decoded
            return None, None
        mode, arr = im.mode, np.asarray(im)
        lesion = arr >= thr if mode == "L" else np.asarray(im.convert("L")) >= thr
    if mode == "L" and not np.any((arr != 0) & (arr != 255)):
        return mpath, lesion
    out = ctx.raw / DERIVED_MASKS / mpath.name
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.stem + ".tmp.png")
        Image.fromarray(lesion.astype(np.uint8) * 255).save(tmp)
        os.replace(tmp, out)
    ctx.stats["mask:normalized_to_L"] += 1
    return out, lesion


def mask_fields(ctx: Context, mpath: Path, size: tuple[int, int], label: str) -> dict:
    """Mask, mask_values, mask_labels and the largest-component box for one image, or {} (counted) when the mask is
    missing, wrongly sized, empty or covers max_mask_frac or more of the image."""
    a = ctx.args
    if not mpath.exists():
        ctx.stats["mask:missing"] += 1
        return {}
    path, lesion = lesion_mask(ctx, mpath, size, int(a.get("mask_threshold", 128)))
    if lesion is None:
        ctx.stats["mask:size_mismatch"] += 1
        return {}
    if not lesion.any():
        ctx.stats["mask:empty"] += 1
        return {}
    if lesion.mean() >= float(a.get("max_mask_frac", 1.01)):
        ctx.stats["mask:covers_image"] += 1
        return {}
    comps = components(lesion.astype(np.uint8), 1, int(a.get("box_min_area", 16)))
    if len(comps) > 1:
        ctx.stats["mask:several_components"] += 1          # all stay in the mask; only the largest gets a box
    if not comps:
        ctx.stats["mask:no_box_component"] += 1
    box = comps[:1]                                       # largest component first: the primary lesion
    return {"mask": str(path), "mask_values": {"255": label}, "mask_labels": [label],
            "boxes": [[float(v) for v in b] for b in box], "box_labels": [label] * len(box)}


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    zero_label = str(a["zero_label"])
    cols = onehot_columns(a.get("onehot_cols"), zero_label, natives)
    diagnoses = read_diagnoses(ctx.raw / a["table"], int(a.get("id_col", 0)), cols, zero_label, a.get("table_header"))
    check_counts(diagnoses, a.get("expected_counts"))
    lesion_of = lesion_map(a.get("lesion_groups"))
    exclude = excluded_ids(ctx)
    mroot = ctx.raw / a["masks_root"]
    template = a.get("mask_name", "{stem}_segmentation.png")
    seen: set[str] = set()
    for img in ctx.glob(a["images"]):
        rel = img.relative_to(ctx.raw).as_posix()
        split = ctx.official_split(rel)
        if not ctx.usable(split):                      # decided from the folder before any file is opened
            continue
        iid = isic_id(img.stem)
        seen.add(iid)
        if iid in exclude:
            ctx.stats["skip:excluded_id"] += 1
            continue
        if iid not in diagnoses:
            ctx.stats["skip:no_csv_row"] += 1
            continue
        found, reason = table_label(diagnoses[iid])
        if reason:
            ctx.stats[reason] += 1
            continue
        label = ctx.map_value(found)
        if label is None:
            continue
        size = image_size(img)
        fields = {"labels": [label], "size": list(size),
                  **mask_fields(ctx, mroot / template.format(stem=img.stem), size, label)}
        own = ctx.group(rel)
        group = lesion_of.get(iid, own)
        if group != own:
            ctx.stats["group:lesion_id"] += 1
        rec = ctx.record(img, rel, split, group_override=group, **fields)
        rec["split"] = holdout_split(ctx, group)
        yield rec
    if set(diagnoses) - seen:
        ctx.stats["table:rows_without_image"] += len(set(diagnoses) - seen)
    if set(lesion_of) - seen:
        ctx.stats["lesion_groups:ids_without_image"] += len(set(lesion_of) - seen)
