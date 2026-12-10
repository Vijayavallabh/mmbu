"""Wong et al. 2022 amyloid-beta consensus labels (Acta Neuropathol Commun 10:66; images OSF xh2jd, labels GitHub
keiserlab/consensus-learning-paper); registry entry wong2022_amyloid_consensus, download_group wong2022_amyloid.

Layout (OSF Google Drive file tile_seg.zip, central directory read by HTTP range requests on 2026-12-04; the GitHub tree
at commit 2d204362569489b9ab4c861b6cb6c5b819659ada):
  _downloads/val_fold_<k>_thresholding_2.csv      k = 0..3: the validation parts of the authors' four cross-validation
                                                  splits of the phase-one TRAINING data (consensus-of-two
                                                  floating-point labels). Read after the stamp (2026-12-07): each holds
                                                  the images of 5 training WSIs, the splits share WSIs, and together
                                                  they name 8,880 images of 14 of the 20 training WSIs (the other 6
                                                  appear only in the authors' train_duplicate_* files, not refs)
  tile_seg/blobs/<WSI>/<WSI>_<row>_<col>_<k>.jpg  the 256 x 256 px candidate images; only those named by the fold CSVs
                                                  are fetched (fetch_lists/wong2022_members.json, built after the stamp)
The phase-one hold-out test set (csvs/phase1/test_set/, 9 WSIs) and the phase-two evaluation images are never fetched.

Labels: a class (CSV columns cored, diffuse, CAA) is present when its consensus-of-two floating-point score exceeds
adapter_args.threshold (0.99, the paper: 'the final binary label ... if the floating point representation of class c was
greater than 0.99'). One record per image with exactly one present class (labels [column name]); images with none or with
two or more are counted and skipped (one label per ungrounded row, docs/compliance.md section 7). Group = WSI.

Checks before any record: each fold CSV's git blob SHA-1 equals adapter_args.label_files; an image named more than once
(inside one fold, or by the validation parts of two or three splits: 4,442 of the 8,880 images, 2026-12-07) is recorded
once (stats dup_row_in_fold / dup_row_across_folds) only when the repeated row equals the first one in every column but
the CSV's unnamed row-index column (pandas' index of each file); any other difference raises. Checked on the release
2026-12-10: all 5,363 repeated rows (14,243 rows, 8,880 images) equal their first row in id, username, imagename, the six
score columns and source, and differ only in the index; the repeats are the images of the 5 WSIs that two or three files
share (val_fold_2 row 1151 is the first: an NA49 image also at val_fold_1 row 1999). The WSIs number
adapter_args.expected_wsis and the images fall in adapter_args.expected_images; every named image is on disk and no
other image is; each image's size equals adapter_args.expected_size.

Tang 2019 case overlap (user ruling 2026-12-04, 'Exclude 2 slides + hash'; adapter_args.tang_overlap): the UC Davis
slides holdout_slides (NA6, NA21) are Tang 2019 hold-out cases and never train. When a training fold names one, the
entry's registry training_exclude must drop it at shard build (its ids file lists the slide id and its pattern finds the
id in the record group); otherwise the build stops here. training_case_slides (NA42) are Tang TRAINING cases: whether
the folds name them is counted (stats tang_case_slide:<id>:in_training_folds / :not_in_training_folds), which decides
the training_hold of tang2019_amyloid_plaques.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.tang2019_plaques import present, read_csv

IGNORED = {".DS_Store", "Thumbs.db"}
INDEX_COLUMN = ""                    # the fold CSVs' unnamed first column: each file's pandas row index (header ',id,...')
FETCH_LISTS = Path(__file__).resolve().parents[2] / "fetch_lists"     # build_shards.FETCH_LISTS (training_exclude ids)
SLIDE_ID = re.compile(r"(?<![A-Za-z0-9])NA\d+(?=UCD)")      # 'NA6' in the WSI folder 'NA6UCDtemporalgyri _4G8'


def git_blob_sha1(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def row_differences(first: dict, again: dict) -> list[str]:
    """The columns, other than the row-index column, in which a repeated fold CSV row differs from the first row of the
    same image (empty: the same labelled image again, recorded once)."""
    def cell(row: dict, k) -> str:
        v = row.get(k)
        return ",".join(map(str, v)) if isinstance(v, list) else str("" if v is None else v).strip()
    return sorted(str(k) for k in (set(first) | set(again)) - {INDEX_COLUMN} if cell(first, k) != cell(again, k))


def fold_rows(ctx: Context) -> dict[str, dict]:
    """imagename ('<WSI>/<tile>.jpg') -> its fold CSV row, over the registered folds, after the file and fold checks."""
    a = ctx.args
    files = {str(k): str(v) for k, v in (a.get("label_files") or {}).items()}
    if len(files) != 4:
        raise AdapterError(f"wong2022: adapter_args.label_files must name the four training folds, not {sorted(files)}")
    col = str(a.get("name_column") or "imagename")
    classes = [str(c) for c in a.get("classes") or []]
    out, fold_of = {}, {}
    for name, sha in sorted(files.items()):
        if "test" in name.lower():
            raise AdapterError(f"wong2022: {name} is test material; it is never a label file")
        p = ctx.raw / str(a.get("labels_dir") or "_downloads") / name
        if not p.is_file():
            raise AdapterError(f"wong2022: label file {p} is missing (a registry ref)")
        if git_blob_sha1(p) != sha:
            raise AdapterError(f"wong2022: {name} differs from the pinned git blob {sha}")
        for i, row in enumerate(read_csv(p, [col] + classes)):
            img = (row[col] or "").strip()
            if img.count("/") != 1 or not img.endswith(".jpg"):
                raise AdapterError(f"wong2022: {name} row {i + 2}: imagename {img!r} is not '<WSI>/<tile>.jpg'")
            if img in out:
                diff = row_differences(out[img], row)
                if diff:
                    raise AdapterError(f"wong2022: {img} occurs twice in the folds with different values in {diff} "
                                       f"({fold_of[img]} and {name} row {i + 2})")
                # the same labelled image again, equal in every column but the row index: a copy inside one fold, or
                # the validation part of another cross-validation split (the splits share WSIs); recorded once
                ctx.stats["dup_row_in_fold" if fold_of[img] == name else "dup_row_across_folds"] += 1
                continue
            out[img], fold_of[img] = row, name
    return out


def excluded_slides(entry: dict, wsi: str) -> set[str]:
    """Slide ids that the entry's registry training_exclude drops for the records of `wsi`: build_shards.apply_exclusions
    reads the same ids file (data_engine/fetch_lists/) and finds its pattern in the record group 'wsi_<WSI>'."""
    te = entry.get("training_exclude") or {}
    name = str(te.get("ids_file") or "")
    if not name or Path(name).name != name or not (FETCH_LISTS / name).is_file() or not te.get("pattern"):
        return set()
    ids = {str(i) for i in json.loads((FETCH_LISTS / name).read_text())["ids"]}
    return set(re.findall(str(te["pattern"]), f"wsi_{wsi}")) & ids


def check_tang_overlap(ctx: Context, wsis) -> None:
    """User ruling 2026-12-04 (module docstring): stop when a training fold names a Tang hold-out slide that the
    registry training_exclude does not drop; count whether the folds name each Tang training-case slide."""
    cfg = ctx.args.get("tang_overlap") or {}
    named: dict[str, str] = {}
    for w in sorted(wsis):
        for s in SLIDE_ID.findall(w):
            named.setdefault(s, w)
    for s in sorted({str(x) for x in cfg.get("holdout_slides") or []} & set(named)):
        if s not in excluded_slides(ctx.entry, named[s]):
            raise AdapterError(f"wong2022: a training fold names {named[s]!r}, Tang 2019 hold-out case slide {s}, and the "
                               "registry training_exclude does not drop it (user ruling 2026-12-04)")
        ctx.stats[f"tang_holdout_slide:{s}:in_training_folds_excluded"] += 1
    for s in sorted(str(x) for x in cfg.get("training_case_slides") or {}):
        ctx.stats[f"tang_case_slide:{s}:{'in' if s in named else 'not_in'}_training_folds"] += 1


def iter_records(ctx: Context) -> Iterator[dict]:
    split = "train"                                  # the phase-one training folds only (registry split.official)
    if not ctx.usable(split):                        # before any file is read
        return
    a = ctx.args
    classes = [str(c) for c in a.get("classes") or []]
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    if not classes or set(classes) != natives:
        raise AdapterError(f"wong2022: adapter_args.classes {classes} must equal the registered natives {sorted(natives)}")
    rows = fold_rows(ctx)
    wsis = Counter(img.split("/")[0] for img in rows)
    if len(wsis) != int(a.get("expected_wsis") or 0):
        raise AdapterError(f"wong2022: the folds span {len(wsis)} WSIs, registered {a.get('expected_wsis')}")
    lo, hi = (int(x) for x in a.get("expected_images") or (0, 0))
    if not lo <= len(rows) <= hi:
        raise AdapterError(f"wong2022: the folds name {len(rows)} images, registered range [{lo}, {hi}]")
    check_tang_overlap(ctx, wsis)
    root = ctx.raw / str(a.get("images_root") or "tile_seg/blobs")
    if not root.is_dir():
        raise AdapterError(f"wong2022: {root} is missing (fetch the include_from members first)")
    on_disk = set()
    for d in root.iterdir():
        if d.name in IGNORED or d.name.startswith("."):
            continue
        if not d.is_dir():
            raise AdapterError(f"wong2022: unexpected file {d.name} in {root}")
        on_disk.update(f"{d.name}/{f.name}" for f in d.iterdir() if f.name not in IGNORED and not f.name.startswith("."))
    if on_disk != set(rows):
        extra, missing = sorted(on_disk - set(rows)), sorted(set(rows) - on_disk)
        raise AdapterError(f"wong2022: images on disk differ from the folds (extra {extra[:5]}, missing {missing[:5]})")
    threshold = float(a.get("threshold", 0.99))
    size = tuple(a["expected_size"]) if a.get("expected_size") else None
    for img in sorted(rows):
        cls = present(rows[img], classes, threshold, f"wong2022 {img}")
        if len(cls) != 1:
            ctx.stats["skip:no_class" if not cls else "skip:multi_class"] += 1
            continue
        path = root / img
        with Image.open(path) as im:
            got = im.size
        if size and got != size:
            raise AdapterError(f"wong2022: {img} is {got[0]}x{got[1]}, registered {size[0]}x{size[1]}")
        ctx.stats[f"class:{cls[0]}"] += 1
        yield ctx.record(path, img, split, labels=[cls[0]], size=[int(got[0]), int(got[1])],
                         group_override=f"wsi_{img.split('/')[0]}")
