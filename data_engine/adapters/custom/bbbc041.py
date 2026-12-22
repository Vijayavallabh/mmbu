"""BBBC041 adapter (registry bbbc041_malaria, download_group bbbc041; CC BY-NC-SA 3.0, tier B: no image is ever viewed).

Source: the Broad Bioimage Benchmark Collection's BBBC041 (https://bbbc.broadinstitute.org/BBBC041) and its release paper,
Hung J et al., 'Keras R-CNN: library for cell detection in biological images using deep neural networks', BMC
Bioinformatics 21:300 (2020). 1,364 Giemsa-stained brightfield fields of three image sets; every cell is boxed and classed
as RBC, leukocyte, gametocyte, ring, trophozoite or schizont, or marked 'difficult' (Supplementary Material). The paper
trains on the Brazil and Southeast Asia sets and holds out the time-course set.

Only what data_engine/fetch_lists/bbbc041_members.py put on fetch_lists/bbbc041_members.json after the ledger stamp is
read: the annotation file(s) it read (the release's training file, or the combined file), the kept images (the paper's
training part) and the release's documents. data_engine.download range-fetches exactly those members into <raw>/bbbc041/.

Before any record is yielded:
  - adapter_args.member_review must record the member review (set after the stamp); until then the adapter refuses;
  - the member list must exist, and its members must be exactly its annotation files, its kept images and its documents;
  - every file below <raw> other than download and review state (_downloads/, _derived/, _review_docs/,
    download_log.jsonl) must be a listed member: an evaluation file or an unlisted image on disk stops the adapter, unread;
  - adapter_args.label_values must map only to the entry's native labels (null = the paper's 'difficult' marker).
Per annotation row (Keras R-CNN schema, Supplementary Material: image {checksum (md5), pathname, shape {r, c, channels}},
objects [{bounding_box {minimum {r, c}, maximum {r, c}}, category}]):
  - a row on the member list's skip_pathnames (a time-course row, split.post_stamp) is skipped before its objects are
    looked at; a row that is neither kept nor skipped stops the adapter (layout drift);
  - the image must have the row's shape (c = width, r = height) and, with check_md5, the row's md5 checksum; otherwise
    the row is skipped and counted;
  - box = [x, y, w, h] = [min.c, min.r, max.c - min.c, max.r - min.r], clipped to the image; a box under 1 px per side
    is dropped and counted;
  - a category mapped to null (the paper's 'difficult': 'such cells were ignored in training') drops its box and makes the
    field uncertain; an unknown category raises;
  - RBC boxes are kept only in a field without a non-RBC box (the sources state expert boxes only for non-RBC objects,
    'All non-RBC objects were annotated'): there they serve box-grounded classification of red blood cells, and an RBC box
    whose IoU with a difficult box is at least rbc_overlap_iou is dropped; in a field with a non-RBC box every RBC box is
    dropped and counted, so a record that build_shards can ask a detection or a grounded question about for a non-RBC
    class never offers RBC as its class (its rarest class is a non-RBC class by construction, not by frequency).
Record: boxes and box labels in the raw-image frame; labels = the box classes present; count = the number of infected-cell
boxes (adapter_args.infected), None when the field is uncertain (a difficult box, or a dropped degenerate non-RBC box);
detection_ok only for a field with at least one non-RBC box and no uncertainty, so detection never asks for RBCs.
official split 'train' for every kept row.
Group (MSV-ID holdout): near-duplicate clusters of the kept images (1023-bit long hash within near_dup_max_dist; cached
in the work dir), merged with the groups of adapter_args.group_token when the member review sets one.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

from data_engine.adapters.core import AdapterError, Context, clip_box, image_size

FETCH_LISTS = Path(__file__).resolve().parents[2] / "fetch_lists"
STATE_DIRS = ("_downloads", "_derived", "_review_docs")
STATE_FILES = ("download_log.jsonl",)
MEMBER_KEYS = ("annotation_files", "images", "skip_pathnames", "documents", "members", "case", "basis")


def load_member_list(args: dict) -> dict:
    name = args.get("member_list") or ""
    if not name or Path(name).name != name:
        raise AdapterError(f"adapter_args.member_list must name a file in {FETCH_LISTS}")
    path = FETCH_LISTS / name
    if not path.is_file():
        raise AdapterError(f"{path.name} is not built yet: run data_engine.fetch_lists.bbbc041_members after the ledger "
                           "stamp")
    data = json.loads(path.read_text())
    for k in MEMBER_KEYS:
        if k not in data:
            raise AdapterError(f"{path.name}: missing {k!r}")
    if set(data["members"]) != {*data["annotation_files"], *data["images"].values(), *data["documents"]}:
        raise AdapterError(f"{path.name}: members are not exactly the annotation files, the kept images and the documents")
    if set(data["images"]) & set(data["skip_pathnames"]):
        raise AdapterError(f"{path.name}: a pathname is both kept and skipped")
    return data


def check_disk(raw: Path, members: set[str]) -> int:
    """Every file below raw, download and review state aside, is a listed member; returns the listed files present."""
    present = 0
    for dirpath, dirnames, filenames in os.walk(raw):
        rel_dir = Path(dirpath).relative_to(raw)
        if rel_dir.parts and rel_dir.parts[0] in STATE_DIRS:
            dirnames[:] = []
            continue
        for fn in filenames:
            rel = (rel_dir / fn).as_posix()
            if rel in STATE_FILES:
                continue
            if rel not in members:
                raise AdapterError(f"{rel} is on disk but not on the member list (only the read annotation files, the "
                                   "kept training images and the documents may be placed)")
            present += 1
    return present


def to_box(obj: dict) -> list[float]:
    """Keras R-CNN bounding_box {minimum {r, c}, maximum {r, c}} -> [x, y, w, h] (x = column, y = row)."""
    bb = obj["bounding_box"]
    r0, c0 = float(bb["minimum"]["r"]), float(bb["minimum"]["c"])
    r1, c1 = float(bb["maximum"]["r"]), float(bb["maximum"]["c"])
    return [c0, r0, c1 - c0, r1 - r0]


def iou(a, b) -> float:
    ax1, ay1, bx1, by1 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw, ih = min(ax1, bx1) - max(a[0], b[0]), min(ay1, by1) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def field_record(row: dict, size: tuple[int, int], label_values: dict, rbc: str, infected: set[str],
                 overlap_iou: float, stats: Counter) -> dict | None:
    """Record fields of one annotation row (no image read here), or None when no box is left."""
    w, h = size
    kept, uncertain_boxes, uncertain = [], [], False
    for obj in row["objects"]:
        cat = str(obj["category"])
        if cat not in label_values:
            raise AdapterError(f"unknown category {cat!r} in {row['image']['pathname']!r}: map it in "
                               "adapter_args.label_values at the member review")
        native = label_values[cat]
        box = clip_box(to_box(obj), w, h)
        if native is None:                     # the paper's 'difficult' marker: dropped, the field is uncertain
            stats["drop:difficult"] += 1
            uncertain = True
            uncertain_boxes.append(box)
            continue
        if box[2] < 1 or box[3] < 1:
            stats["drop:degenerate_box"] += 1
            if native != rbc:
                uncertain = True
            continue
        kept.append((box, native))
    mixed = any(n != rbc for _, n in kept)     # a non-RBC box: the field's RBC boxes are not used at all
    boxes, labels = [], []
    for box, native in kept:
        if native == rbc and mixed:
            stats["drop:rbc_in_mixed_field"] += 1
            continue
        if native == rbc and any(iou(box, o) >= overlap_iou for o in uncertain_boxes):
            stats["drop:rbc_overlap"] += 1
            continue
        boxes.append([round(v, 2) for v in box])
        labels.append(native)
    if not boxes:
        stats["skip:no_boxes"] += 1
        return None
    n_inf = sum(lab in infected for lab in labels)
    has_non_rbc = any(lab != rbc for lab in labels)
    if uncertain:
        stats["field_uncertain"] += 1
    return {"boxes": boxes, "box_labels": labels, "labels": sorted(set(labels)), "size": [w, h],
            "count": None if uncertain else n_inf, "detection_ok": has_non_rbc and not uncertain,
            "counts": dict(sorted(Counter(labels).items()))}


def near_dup_groups(paths: dict[str, Path], max_dist: float | None, cache: Path, token_groups: dict[str, str]) -> dict:
    """{relpath: group}: union of long-hash links within max_dist and of shared group tokens; a group is named by its
    smallest member (longhash_groups.union_groups)."""
    from data_engine.adapters.custom.longhash_groups import link_pairs, long_hashes, union_groups
    pairs = []
    if max_dist is not None:
        workers = 1 if len(paths) < 64 else 6                 # the node is shared (longhash_groups.MAX_WORKERS)
        pairs += link_pairs(long_hashes(paths, cache, workers=workers), float(max_dist))
    first = {}
    for rel in sorted(token_groups):
        g = token_groups[rel]
        if g in first:
            pairs.append((first[g], rel))
        else:
            first[g] = rel
    return union_groups(list(paths), pairs)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    if not a.get("member_review"):
        raise AdapterError("adapter_args.member_review is not recorded: the member list must be reviewed after the stamp "
                           "(registry adapter_args.status)")
    ml = load_member_list(a)
    check_disk(ctx.raw, set(ml["members"]))
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    label_values = {str(k): v for k, v in (a.get("label_values") or {}).items()}
    if not label_values or not {v for v in label_values.values() if v is not None} <= natives:
        raise AdapterError(f"adapter_args.label_values must map category strings to {sorted(natives)} or null")
    rbc, infected = a["rbc_native"], set(a["infected"])
    if rbc not in natives or not infected <= natives or rbc in infected:
        raise AdapterError("adapter_args.rbc_native / infected must be native labels, RBC not infected")
    if not ctx.usable("train"):
        return
    images, skip = ml["images"], set(ml["skip_pathnames"])
    pending, seen = [], set()
    for ann in ml["annotation_files"]:
        rows = json.loads((ctx.raw / ann).read_text(encoding="utf-8-sig"))
        want = (ml.get("annotation_rows") or {}).get(ann)
        if want is not None and len(rows) != want:
            raise AdapterError(f"{ann}: {len(rows)} rows, the member list read {want}")
        for row in rows:
            p = row["image"]["pathname"]
            if p in skip:                      # a time-course row (the paper's holdout): never looked at
                ctx.stats["skip:holdout_set_row"] += 1
                continue
            if p not in images:
                raise AdapterError(f"{ann}: row {p!r} is neither kept nor skipped by the member list")
            if p in seen:
                raise AdapterError(f"{ann}: row {p!r} occurs twice")
            seen.add(p)
            rel = images[p]
            path = ctx.raw / rel
            if not path.is_file():
                raise AdapterError(f"{rel} is on the member list but not on disk (download incomplete?)")
            w, h = image_size(path)
            shape = row["image"].get("shape") or {}
            if shape.get("r") is None or shape.get("c") is None:
                ctx.stats["shape_missing"] += 1
            elif (int(shape["c"]), int(shape["r"])) != (w, h):
                ctx.stats["skip:shape_mismatch"] += 1
                continue
            if a.get("check_md5", True) and row["image"].get("checksum") and md5_of(path) != row["image"]["checksum"]:
                ctx.stats["skip:md5_mismatch"] += 1
                continue
            fields = field_record(row, (w, h), label_values, rbc, infected, float(a["rbc_overlap_iou"]), ctx.stats)
            if fields is not None:
                pending.append((rel, path, fields))
    missing = set(images) - seen
    if missing:
        raise AdapterError(f"{len(missing)} kept pathnames have no annotation row, e.g. {sorted(missing)[:3]}")
    paths = {rel: path for rel, path, _ in pending}
    tokens = {}
    if a.get("group_token"):
        rx = re.compile(a["group_token"])
        for rel in paths:
            m = rx.search(rel)
            if not m:
                raise AdapterError(f"group_token {a['group_token']!r} does not match {rel!r}")
            tokens[rel] = m.group("g")
    groups = near_dup_groups(paths, a.get("near_dup_max_dist"), ctx.work / "longhash_cache.json", tokens)
    ctx.stats["groups"] = len(set(groups.values()))
    for rel, path, fields in pending:
        yield ctx.record(path, rel, "train", group_override=groups[rel], **fields)
