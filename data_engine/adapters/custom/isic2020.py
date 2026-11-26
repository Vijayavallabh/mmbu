"""ISIC 2020 Challenge (SIIM-ISIC Melanoma Classification) adapter: one module for the registry entries
isic2020_malignancy (label_col benign_malignant) and isic2020_diagnosis (label_col diagnosis); download_group isic2020.
adapter_args.label_col selects the label space, and each entry emits only its own labels. Every other rule (table
checks, row checks, the duplicate rule, groups and holdout) is the same for both entries, so they use the same images
under the same groups and holdout sides; the shared args must stay identical across the two YAMLs.

Layout (verified on the download of 2026-11-01, the four training refs only), under
<raw> = /home/prachh/work/mmbu/raw/isic2020:
  train/ISIC_<7 digits>.jpg     33,126 baseline RGB JPEGs (no EXIF orientation tag, no ICC profile), 640 x 480 to
                                6000 x 4000 in 88 sizes (6000 x 4000: 14,703; 1872 x 1053: 7,534; 640 x 480: 4,147;
                                41 portrait), 15,796 to 3,488,673 bytes. They are the members of
                                ISIC_2020_Training_JPEG.zip besides its folder entry, with the names, sizes and CRC-32s
                                of its central directory; data_engine.download extracted the zip and deleted it.
  _downloads/ISIC_2020_Training_GroundTruth.csv
                                header image_name,patient_id,sex,age_approx,anatom_site_general_challenge,diagnosis,
                                benign_malignant,target (LF, no BOM); one row per image file (33,126 rows, in name order
                                except the first row), 2,056 patients with 2 to 115 images each
  _downloads/ISIC_2020_Training_GroundTruth_v2.csv
                                the same rows (CRLF) with lesion_id after patient_id: 32,700 IL_<7 digits> lesions
                                (32,275 of one image, 425 of two) and one '0' (ISIC_3746471); read only for the lesion
                                ids of the duplicate check
  _downloads/ISIC_2020_Training_Duplicates.csv
                                header image_name_1,image_name_2 (CRLF): 425 disjoint pairs, the first id always the
                                lower one
The official test packages (ISIC_2020_Test_JPEG.zip, the test DICOM zips, ISIC_2020_Test_Metadata.csv) and the training
DICOM zips are not download refs; they were never fetched, listed or read.

Split: only the official training split is on disk (the challenge has no validation split), so every item is official
'train' (no split_from) and ctx.usable is called before any file of an item is used. Items come only from rows of the
ground-truth table whose image is a file under image_root.

Table checks (AdapterError, raised before any record is yielded, so a partial or changed copy never becomes a record
set): the header equals expected_header; every image name is ISIC_<7 digits> and occurs once, every patient id is
IP_<7 digits>; the lesion table names the same images with the same patient_id, diagnosis, benign_malignant and target
(a lesion id that is not IL_<7 digits> is counted as lesion_table:malformed_lesion_id: one row, ISIC_3746471, has '0',
so its lesion is unknown); per raw value of label_col the table has exactly expected_counts rows (counted before any
skip and keyed by the table's raw values, so an unregistered value also stops the run); the duplicate list has
expected_duplicate_pairs pairs; image_root holds exactly expected_images non-empty ISIC_<7 digits>.jpg files (listed by
name and size, no file is opened). Other files under image_root (skip:unexpected_file), empty files (skip:empty_file),
rows without a file (skip:missing_image) and files without a row (skip:file_without_row) are counted; with
expected_images set, a missing or empty file also stops the run through the file count.

Row checks (both entries): target must be '1' exactly when benign_malignant is 'malignant' and '0' when it is 'benign'
(skip:target_mismatch), and diagnosis must be 'melanoma' exactly when benign_malignant is 'malignant'
(skip:diagnosis_malignancy_mismatch). The release has no such row.

Duplicates: the publisher's list (duplicates_table; the descriptor: '425 pixelwise identical duplicate images were
ingested' through 'a clerical error', and 'lesion identifiers were made available' to mark them) plus
adapter_args.extra_duplicates ([kept, dropped] pairs that only the lesion ids mark) must be disjoint pairs, else
AdapterError. For each pair whose rows agree on diagnosis, benign_malignant and target, the first id is kept and the
second is skipped before any file of it is used (skip:duplicate_copy). When the labels disagree both ids are skipped
(skip:duplicate_label_conflict); when one id of a listed pair is not a row of the table, the other is skipped too
(skip:duplicate_partner_not_in_table; every extra_duplicates id must be a row). Pairs of two patients
(duplicate_pairs:two_patients), of two lesion ids (duplicate_pairs:two_lesions) or with an unknown lesion
(duplicate_pairs:lesion_unknown) are counted; the kept image stays in its own patient's group. On disk, all 425
listed pairs and all 425 two-image lesions are byte-identical files, and no other two files are: 417 listed pairs are
two-image lesions, 8 listed pairs join two one-image lesions of one patient, and the 8 unlisted two-image lesions (one
patient each, diagnosis 'unknown') are the extra_duplicates. So 433 copies are skipped and the 32,693 remaining files
are all distinct.

Labels: label_values[row[label_col]], verbatim natives; a null mapping drops the row (diagnosis 'unknown', a benign
lesion without a specific diagnosis: skip:label_value:unknown), and a value missing from label_values is skipped and
counted (skip:unmapped_value:<value>). No class is merged or split.
Groups and holdout: the group is patient_id. The train/holdout side is core's group hash of 'isic::<patient_id>'
(holdout_split of isic2016_task2b, holdout_namespace isic, the namespace of the other ISIC entries), so both entries
hold out the same patients. No other ISIC entry has IP_ keys or any ISIC 2020 image.
exclude_id_files (optional, as in isic2019): text files (absolute, or relative to the raw dir) of ISIC ids, one per
line; listed ids are skipped before their files are used.
"""
from __future__ import annotations

import csv
import os
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.isic2016_task2b import holdout_split     # one holdout definition for all ISIC entries
from data_engine.guard import assert_not_quarantined

IMAGE_ID = re.compile(r"^ISIC_\d{7}$")
PATIENT_ID = re.compile(r"^IP_\d{7}$")
LESION_ID = re.compile(r"^IL_\d{7}$")
LABEL_COLS = ("diagnosis", "benign_malignant", "target")      # compared across tables and within duplicate pairs
TARGET = {"benign": "0", "malignant": "1"}


def read_table(path: Path) -> tuple[list[str], list[dict]]:
    """(header, rows) of a CSV; a BOM and spaces around cells are stripped."""
    assert_not_quarantined(path)
    if not path.is_file():
        raise AdapterError(f"isic2020: table {path} does not exist")
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.reader(fh)
        header = [c.strip() for c in next(reader, [])]
        rows = []
        for n, cells in enumerate(reader, 2):
            if not any(c.strip() for c in cells):
                continue
            if len(cells) != len(header):
                raise AdapterError(f"isic2020: {path.name} line {n} has {len(cells)} cells, the header {len(header)}")
            rows.append({k: c.strip() for k, c in zip(header, cells)})
    return header, rows


def index_rows(rows: list[dict], image_col: str, group_col: str, name: str) -> dict[str, dict]:
    """{image name: row}; every image name must be ISIC_<7 digits> and occur once, every patient id IP_<7 digits>."""
    out: dict[str, dict] = {}
    for r in rows:
        img, pid = r.get(image_col, ""), r.get(group_col, "")
        if not IMAGE_ID.match(img):
            raise AdapterError(f"isic2020: {name}: image name {img!r} is not ISIC_<7 digits>")
        if not PATIENT_ID.match(pid):
            raise AdapterError(f"isic2020: {name}: patient id {pid!r} of {img} is not IP_<7 digits>")
        if img in out:
            raise AdapterError(f"isic2020: {name}: image {img} has two rows")
        out[img] = r
    return out


def lesion_ids(rows: dict[str, dict], lesion_rows: dict[str, dict], group_col: str, lesion_col: str,
               stats: Counter) -> dict[str, str]:
    """{image name: lesion id} from the lesion table, which must name the same images with the same patient and
    labels. A lesion id that is not IL_<7 digits> (the release has one, '0') is counted and left out: that image's
    lesion is unknown."""
    if set(lesion_rows) != set(rows):
        diff = sorted(set(rows) ^ set(lesion_rows))
        raise AdapterError(f"isic2020: the lesion table names other images than the ground truth ({len(diff)}, e.g. "
                           f"{diff[:3]})")
    out = {}
    for img, r in rows.items():
        s = lesion_rows[img]
        bad = [c for c in (group_col,) + LABEL_COLS if r.get(c) != s.get(c)]
        if bad:
            raise AdapterError(f"isic2020: the lesion table disagrees with the ground truth on {bad} for {img}")
        if LESION_ID.match(s.get(lesion_col, "")):
            out[img] = s[lesion_col]
        else:
            stats["lesion_table:malformed_lesion_id"] += 1
    return out


def read_pairs(path: Path, cols: list[str]) -> list[tuple[str, str]]:
    header, rows = read_table(path)
    if header != list(cols):
        raise AdapterError(f"isic2020: {path.name} header {header} is not {list(cols)}")
    return [(r[cols[0]], r[cols[1]]) for r in rows]


def duplicate_drops(pairs: list[tuple[str, str]], rows: dict[str, dict], lesions: dict[str, str], group_col: str,
                    stats: Counter) -> dict[str, str]:
    """{image name: skip reason} under the duplicate rule (module docstring). Raises when an id is in two pairs."""
    uses = Counter(x for p in pairs for x in p)
    again = sorted(x for x, n in uses.items() if n > 1)
    if again:
        raise AdapterError(f"isic2020: duplicate pairs must be disjoint; {again[:5]} occur in several pairs or twice "
                           "in one")
    bad = sorted(x for p in pairs for x in p if not IMAGE_ID.match(x))
    if bad:
        raise AdapterError(f"isic2020: duplicate list entries {bad[:5]} are not ISIC_<7 digits>")
    drop: dict[str, str] = {}
    for a, b in pairs:
        ra, rb = rows.get(a), rows.get(b)
        if ra is None or rb is None:
            stats["duplicate_pairs:not_in_table"] += 1
            for x, r in ((a, ra), (b, rb)):
                if r is not None:
                    drop[x] = "skip:duplicate_partner_not_in_table"
            continue
        if any(ra[c] != rb[c] for c in LABEL_COLS):
            stats["duplicate_pairs:label_conflict"] += 1
            drop[a] = drop[b] = "skip:duplicate_label_conflict"
            continue
        stats["duplicate_pairs:copy_dropped"] += 1
        drop[b] = "skip:duplicate_copy"
        if ra[group_col] != rb[group_col]:
            stats["duplicate_pairs:two_patients"] += 1
        if a not in lesions or b not in lesions:
            stats["duplicate_pairs:lesion_unknown"] += 1
        elif lesions[a] != lesions[b]:
            stats["duplicate_pairs:two_lesions"] += 1
    return drop


def excluded_ids(ctx: Context) -> set[str]:
    out: set[str] = set()
    for f in ctx.args.get("exclude_id_files") or []:
        p = Path(f) if Path(f).is_absolute() else ctx.raw / f
        if not p.exists():
            raise AdapterError(f"isic2020: exclude_id_files entry {p} does not exist")
        assert_not_quarantined(p)
        out |= {t.strip() for t in p.read_text().split() if t.strip()}
    return out


def list_images(folder: Path, suffix: str, stats: Counter) -> set[str]:
    """Image names (without suffix) of the non-empty ISIC_<7 digits><suffix> files directly in `folder`, from names and
    sizes only; anything else there is counted and ignored."""
    out: set[str] = set()
    if not folder.is_dir():
        return out
    with os.scandir(folder) as it:
        for e in it:
            stem = e.name[: -len(suffix)] if e.name.endswith(suffix) else None
            if not e.is_file() or stem is None or not IMAGE_ID.match(stem):
                stats["skip:unexpected_file"] += 1
            elif e.stat().st_size == 0:
                stats["skip:empty_file"] += 1
            else:
                out.add(stem)
    return out


def check_counts(rows: list[dict], label_col: str, expected) -> None:
    if expected is None:
        return
    if not isinstance(expected, dict):
        raise AdapterError("isic2020: expected_counts must map raw label_col values to row counts")
    got = Counter(r[label_col] for r in rows)
    want = {str(k): int(v) for k, v in expected.items()}
    if dict(got) != want:
        diff = {k: f"{got.get(k, 0)} (expected {want.get(k, 0)})" for k in sorted(set(got) | set(want))
                if got.get(k, 0) != want.get(k, 0)}
        raise AdapterError(f"isic2020: {label_col} counts of the table differ from expected_counts: {diff}")


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    image_col, group_col = a.get("image_col", "image_name"), a.get("group_col", "patient_id")
    label_col, lesion_col = a["label_col"], a.get("lesion_col", "lesion_id")
    prefix, suffix = a.get("image_root", "train"), a.get("image_suffix", ".jpg")
    values = {str(k): v for k, v in (a.get("label_values") or {}).items()}

    header, table = read_table(ctx.raw / a["table"])
    expected_header = a.get("expected_header")
    if expected_header is not None and header != list(expected_header):
        raise AdapterError(f"isic2020: ground-truth header {header} is not {list(expected_header)}")
    missing_cols = [c for c in (image_col, group_col, label_col) + LABEL_COLS if c not in header]
    if missing_cols:
        raise AdapterError(f"isic2020: ground-truth table lacks the columns {missing_cols}")
    rows = index_rows(table, image_col, group_col, "ground truth")
    check_counts(table, label_col, a.get("expected_counts"))
    lesions: dict[str, str] = {}
    if a.get("lesion_table"):
        lheader, ltable = read_table(ctx.raw / a["lesion_table"])
        if lesion_col not in lheader:
            raise AdapterError(f"isic2020: lesion table lacks the column {lesion_col!r}")
        lesions = lesion_ids(rows, index_rows(ltable, image_col, group_col, "lesion table"), group_col, lesion_col,
                             ctx.stats)
    pairs = read_pairs(ctx.raw / a["duplicates_table"], a.get("duplicate_cols") or ["image_name_1", "image_name_2"]) \
        if a.get("duplicates_table") else []
    extra = [tuple(str(x) for x in p) for p in a.get("extra_duplicates") or []]
    if any(len(p) != 2 for p in extra):
        raise AdapterError("isic2020: extra_duplicates entries must be [kept, dropped] pairs")
    if any(x not in rows for p in extra for x in p):
        raise AdapterError(f"isic2020: extra_duplicates names ids that are not rows of the table: "
                           f"{sorted(x for p in extra for x in p if x not in rows)}")
    expected_pairs = a.get("expected_duplicate_pairs")
    if expected_pairs is not None and len(pairs) != int(expected_pairs):
        raise AdapterError(f"isic2020: the duplicate list has {len(pairs)} pairs, expected {expected_pairs}")
    drop = duplicate_drops(pairs + extra, rows, lesions, group_col, ctx.stats)

    present = list_images(ctx.raw / prefix, suffix, ctx.stats)
    expected_images = a.get("expected_images")
    if expected_images is not None and len(present) != int(expected_images):
        raise AdapterError(f"isic2020: {prefix}/ holds {len(present)} usable image files, expected {expected_images} "
                           "(partial or changed raw copy?)")
    orphans = len(present - set(rows))
    if orphans:
        ctx.stats["skip:file_without_row"] += orphans
    exclude = excluded_ids(ctx)

    for img, row in rows.items():
        rel = f"{prefix}/{img}{suffix}"
        split = ctx.official_split(rel, row)
        if not ctx.usable(split):                       # decided before any file of the item is used
            continue
        if img in exclude:
            ctx.stats["skip:excluded_id"] += 1
            continue
        if img in drop:
            ctx.stats[drop[img]] += 1
            continue
        bm = row["benign_malignant"]
        if TARGET.get(bm) != row["target"]:
            ctx.stats["skip:target_mismatch"] += 1
            continue
        if (row["diagnosis"] == "melanoma") != (bm == "malignant"):
            ctx.stats["skip:diagnosis_malignancy_mismatch"] += 1
            continue
        raw_value = row[label_col]
        if raw_value not in values:
            ctx.stats[f"skip:unmapped_value:{raw_value}"] += 1
            continue
        label = values[raw_value]
        if label is None:
            ctx.stats[f"skip:label_value:{raw_value}"] += 1
            continue
        if img not in present:
            ctx.stats["skip:missing_image"] += 1
            continue
        rec = ctx.record(ctx.raw / rel, rel, split, row=row, labels=[label], group_override=row[group_col])
        rec["split"] = holdout_split(ctx, rec["group"])
        yield rec
