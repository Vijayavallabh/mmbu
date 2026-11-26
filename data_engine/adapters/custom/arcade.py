"""ARCADE adapter (registry entries arcade_syntax and arcade_stenosis; download_group arcade).

Layout (verified 2026-11-26 on the fetched members of Zenodo 10390295 arcade.zip; fetch_config arcade.extract), below
<raw>/<root>/<objective>/ with root 'arcade' and objective 'syntax' | 'stenosis' (adapter_args.mode):
  {train,val}/images/<n>.png            1,000 / 200 frames per objective, n = 1..N without gaps, 512 x 512, 8-bit grey
                                        (syntax train: 451 L + 549 RGB files; stenosis train: 699 L + 301 RGB; every RGB
                                        file has three equal channels; all val files are L)
  {train,val}/annotations/<split>.json  COCO: images (id, file_name '<n>.png', width 512, height 512), annotations (one
                                        polygon per instance in 'segmentation', 'bbox' XYWH equal to the polygon's extent,
                                        'area', iscrowd 0), and the same 26 categories in every JSON: ids 1-25 = the
                                        SYNTAX segments in the order 1-9, 9a, 10, 10a, 11, 12, 12a, 13, 14, 14a, 15, 16,
                                        16a, 16b, 16c, 12b, 14b; id 26 = 'stenosis'. Train JSONs use the frame number as
                                        image id, val JSONs do not (id 2 = '10.png'), so frames are matched by file_name.
  Every frame file has exactly one JSON image entry and vice versa (an unlisted file or a missing file raises).
  The official test folders (<objective>/test/: 300 frames + test.json each) were never fetched: the range fetch
  requested only the train and val members (data_engine/fetch_lists/arcade_members.json). If a test folder is ever
  found on disk, the adapter raises before any JSON is opened; it checks the folder name only and never lists it.

Splits: the official split is the folder name (train | val), decided before the folder's JSON is opened. ctx.usable()
skips val while split.use is [train] (official validation = evaluation only, organizer clarification 2026-10-19); when
split.use names val, its records carry official_split 'val', which build_shards never trains on.

Labels (category names, mapped by NAME, never by id). syntax: the 25 segment names; all 25 occur in train.json (4,976
instances; '10a' only once); a 'stenosis' annotation in a syntax JSON raises. stenosis: only 'stenosis' (1,625 train
instances); an annotation of any other category raises. A name that is not a registry native of the entry raises.

Records: one per frame with at least one kept instance: boxes + box_labels (per instance, the polygon's extent clipped to
the frame; a JSON bbox more than 1 px off that extent is counted as bbox_differs_from_polygon, 0 measured), segments
[{label, segmentation: [polygon]}] and mask_labels; size [w, h]; frame (n) and objective. Frames without annotations
are skipped (skip:no_annotations: stenosis train 218, 738 and 888). Double annotations: two instances of one label
whose masks overlap with IoU >= double_iou (0.5) are one object annotated twice, and the first in file order is kept
(skip_instance:double_annotation; measured: syntax train 149 segment 11 and 215 segment 13 at IoU 1.0, 234 segment 16
at IoU 0.67, where one outline extends the other). Other same-label instances do not overlap (segments interrupted by a
crossing vessel, IoU 0; neighbouring stenoses touch at IoU <= 0.043) and stay separate.

Duplicate frames: byte-identical frames (md5) within the objective's usable splits yield one record, the first copy
with annotations in (train, val) and frame-number order (skip:duplicate_frame). Measured: syntax train 20 = 214,
168 = 793, 337 = 972, 478 = 887, 501 = 612; stenosis train 86 = 916, 148 = 799, 545 = 864, and stenosis train 218
(no annotation) = val 58.
The copies carry independent annotations (different polygons). Where their per-label instance counts differ (syntax 168
vs 793: segments 7 and 8 vs 14; stenosis 86 vs 916: 5 vs 3 stenoses), the kept record gets detection_ok false: its
instance set is not reliable as a detection target, so it stays box- and mask-grounded only (stat
duplicate_frame_annotations_differ).

Groups (split.group_key image: ARCADE releases no patient ids; one patient gives up to 12 frames): near-duplicate
clusters. Two frames are linked when their 1023-bit long DCT hashes (data_engine.decontam.hashing.long_hash) differ in
at most near_dup_max_dist of the bits; union-find joins the links and a cluster's group is its smallest relpath
(kvasir_seg.near_dup_groups). The clusters span the usable frames of BOTH objectives, because the objectives share
frames although the paper says otherwise. Measured 2026-11-26 on the 2,400 train and val frames: the nearest-neighbour
distances are bimodal. 687 frames have a neighbour closer than 0.025: 339 cross-objective pairs are the same frame,
exported twice (pixel differences of 1.5-2.8 grey levels on average, never byte-identical), and 9 pairs are
byte-identical. The cross-objective pairs are stenosis train / syntax train 249, stenosis train / syntax val 71,
stenosis val / syntax train 18 and stenosis val / syntax val 1. No neighbour falls in 0.025-0.075, 33 frames have one
in 0.075-0.25, and the bulk of unrelated frames lies at 0.35-0.45. Every pair inspected up to 0.330 (37 pairs) shows
one patient and one projection: frames of one run at another cardiac phase. The first different-patient pairs appear at
0.332-0.334, and most pairs at 0.34-0.36 are different patients seen in the same standard projection. With
near_dup_max_dist 0.33 the 2,400 frames form 2,011 groups (356 pairs, 15 triples, 1 quadruple; no chaining). The
clusters are cached in <raw>/_derived/near_dup_groups.json and recomputed when the frame list or the threshold changes.
The holdout is core's group hash keyed by the download group 'arcade', so a cluster takes the same side in both
entries. Both entries must have the same split.use, so that they cluster the same frame set
(tests/test_arcade_adapter.py checks the registry).
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, clip_box
from data_engine.adapters.custom.kvasir_seg import near_dup_groups
from data_engine.adapters.masks import segmentation_to_mask
from data_engine.guard import assert_not_quarantined

OBJECTIVES = ("syntax", "stenosis")
SPLIT_DIRS = ("train", "val")            # official split = folder name; the test folders are never fetched or listed
FRAME = re.compile(r"^(?P<n>[1-9]\d*)\.png$")


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def polygon_box(poly) -> list[float]:
    """[x, y, w, h] extent of a flat [x0, y0, x1, y1, ...] polygon."""
    xs, ys = [float(v) for v in poly[0::2]], [float(v) for v in poly[1::2]]
    return [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    union = int(np.count_nonzero(a | b))
    return int(np.count_nonzero(a & b)) / union if union else 0.0


def drop_double_annotations(instances: list[tuple[str, list]], width: int, height: int, min_iou: float,
                            stats: Counter) -> list[tuple[str, list]]:
    """[(label, polygon)] without later copies of an object: an instance whose mask overlaps an earlier kept instance
    of the same label with IoU >= min_iou is dropped. Masks are only drawn for labels that occur more than once."""
    repeated = {lab for lab, k in Counter(lab for lab, _ in instances).items() if k > 1}
    kept: list[tuple[str, list, np.ndarray | None]] = []
    for lab, poly in instances:
        m = segmentation_to_mask([poly], width, height) if lab in repeated else None
        if m is not None and any(kl == lab and mask_iou(m, km) >= min_iou for kl, _, km in kept):
            stats["skip_instance:double_annotation"] += 1
            continue
        kept.append((lab, poly, m))
    return [(lab, poly) for lab, poly, _ in kept]


def usable_frames(root: Path, splits: list[str]) -> list[tuple[str, int, Path]]:
    """[(official split, frame number, path)] below one objective's folders of the usable `splits` (each folder name
    is its official split), in split and frame order. A test folder on disk raises before anything is listed."""
    if (root / "test").exists():
        raise AdapterError(f"arcade: official test folder {root / 'test'} is on disk (it must never be fetched)")
    out = []
    for split in splits:
        frames = []
        for p in (root / split / "images").iterdir():
            m = FRAME.match(p.name)
            if not m:
                raise AdapterError(f"arcade: unexpected file {p}")
            frames.append((int(m["n"]), p))
        out += [(split, n, p) for n, p in sorted(frames)]
    return out


def load_instances(ctx: Context, root: Path, split: str, natives: set[str], other_ok: set[str]
                   ) -> dict[str, tuple[int, int, list[tuple[str, list]]]]:
    """{file_name: (width, height, [(label, polygon), ...])} from <split>/annotations/<split>.json (call only for usable
    splits). Labels outside `natives` raise, except category names in `other_ok` that carry no annotation."""
    data = json.loads((root / split / "annotations" / f"{split}.json").read_text())
    names = {int(c["id"]): str(c["name"]) for c in data["categories"]}
    images = {int(i["id"]): i for i in data["images"]}
    out = {str(i["file_name"]): (int(i["width"]), int(i["height"]), []) for i in images.values()}
    if len(out) != len(images):
        raise AdapterError(f"arcade: duplicate file names in {root.name}/{split}.json")
    for a in data["annotations"]:
        lab = names[int(a["category_id"])]
        if lab not in natives:
            raise AdapterError(f"arcade: {root.name}/{split}.json annotates category {lab!r} "
                               f"({'the other objective' if lab in other_ok else 'not a registry native'})")
        polys = a["segmentation"]
        if not isinstance(polys, list) or len(polys) != 1 or len(polys[0]) < 6 or len(polys[0]) % 2:
            raise AdapterError(f"arcade: annotation {a['id']} of {root.name}/{split}.json is not one polygon")
        w, h, inst = out[str(images[int(a["image_id"])]["file_name"])]
        ext = polygon_box(polys[0])
        if max(abs(e - float(b)) for e, b in zip(ext, a["bbox"])) > 1.0:
            ctx.stats["bbox_differs_from_polygon"] += 1
        inst.append((lab, [float(v) for v in polys[0]]))
    return out


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    mode = a["mode"]
    if mode not in OBJECTIVES:
        raise AdapterError(f"arcade: adapter_args.mode must be one of {OBJECTIVES}, not {mode!r}")
    base = ctx.raw / a.get("root", "arcade")
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    other_ok = {"stenosis"} if mode == "syntax" else set()       # syntax JSONs list category 26 with no annotation
    splits = [s for s in SPLIT_DIRS if ctx.usable(s)]          # decided before any folder below a split is opened
    # near-duplicate groups over the usable frames of both objectives (shared frames, see the module docstring)
    frames = {obj: usable_frames(base / obj, splits) for obj in OBJECTIVES}
    paths = {p.relative_to(ctx.raw).as_posix(): p for obj in OBJECTIVES for _, _, p in frames[obj]}
    groups = near_dup_groups(paths, float(a.get("near_dup_max_dist", 0.33)), ctx.raw / "_derived" / "near_dup_groups.json")
    cluster = Counter(groups.values())
    root = base / mode
    tables = {split: load_instances(ctx, root, split, natives, other_ok) for split in {s for s, _, _ in frames[mode]}}
    for split, table in tables.items():
        on_disk = {p.name for s, _, p in frames[mode] if s == split}
        if set(table) != on_disk:
            raise AdapterError(f"arcade: {mode}/{split}: {len(set(table) - on_disk)} JSON frames missing on disk, "
                               f"{len(on_disk - set(table))} files without a JSON entry")
    min_iou = float(a.get("double_iou", 0.5))
    first_copy: dict[str, tuple[dict, Counter]] = {}            # md5 -> (kept record, its label counts)
    records = []                                 # yielded at the end: a later copy may still clear detection_ok
    for split, n, path in frames[mode]:
        rel = path.relative_to(ctx.raw).as_posix()
        w, h, inst = tables[split][path.name]
        with Image.open(path) as im:
            size = im.size
        if size != (w, h):
            raise AdapterError(f"arcade: {rel} is {size[0]} x {size[1]}, its JSON says {w} x {h}")
        inst = drop_double_annotations(inst, w, h, min_iou, ctx.stats)
        counts = Counter(lab for lab, _ in inst)
        digest = _md5(path)
        if digest in first_copy:                 # a later copy of a frame already yielded (a copy without
            ctx.stats["skip:duplicate_frame"] += 1      # annotations is never kept, so the next copy can be)
            kept, kept_counts = first_copy[digest]
            if inst and kept_counts != counts and kept.get("detection_ok", True):
                kept["detection_ok"] = False
                ctx.stats["duplicate_frame_annotations_differ"] += 1
            continue
        if not inst:
            ctx.stats["skip:no_annotations"] += 1
            continue
        labs = [lab for lab, _ in inst]
        if cluster[groups[rel]] > 1:
            ctx.stats["near_dup_clustered_frames"] += 1
        rec = ctx.record(path, rel, split, boxes=[clip_box(polygon_box(poly), w, h) for _, poly in inst],
                         box_labels=labs, segments=[{"label": lab, "segmentation": [poly]} for lab, poly in inst],
                         mask_labels=sorted(set(labs)), size=[w, h], group_override=groups[rel], frame=n,
                         objective=mode)
        first_copy[digest] = (rec, counts)
        ctx.stats[f"instances:{split}"] += len(inst)
        records.append(rec)
    yield from records
