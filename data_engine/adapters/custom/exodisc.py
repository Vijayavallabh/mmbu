"""ExoDisc adapter (download_group exodisc): one module for exodisc_instruments (adapter_args.mode 'instruments') and
exodisc_anatomy (mode 'anatomy'). Both entries are role msv_ood (evaluation only, never trained on). label_values maps
every COCO category name to the entry's native or to null, so each entry yields only its own label space.

Layout (Zenodo record 21621053 v1.0; ExoDisc.zip fetched by data_engine.download with its md5 verified, extracted to
<raw> = /home/prachh/work/mmbu/raw/exodisc; every fact below was checked on all files on 2026-10-24 and again on
2026-10-25):
  ExoDisc/classes_semantic.txt   the semantic-mask legend, 13 lines '<value>: <name>' (0 background, 1-8 instruments,
                                 9-12 anatomy; lamina has no value). Read on every run and compared with
                                 adapter_args.semantic_legend; any difference raises.
  ExoDisc/<op>/images/<op>_NNNN.png   1920 x 1080 RGB frames, op = op1 ... op4 (one procedure = one patient each):
                                 1,338 / 942 / 3,045 (op3_0001 ... op3_3046, one number unused) / 3,459 = 8,784
  ExoDisc/<op>/annotations/instances_default.json   one CVAT COCO export per procedure. Its 13 categories (ids 1-13)
                                 equal adapter_args.coco_categories in all four files; it lists every frame (8,784) and
                                 annotates 8,496 (1,205 / 931 / 2,990 / 3,370) with 25,557 annotations, each ONE polygon
                                 ring, iscrowd 0, attributes {'occluded': false}, bbox = the ring's extent.
  ExoDisc/<op>/masks_semantic/<stem>.png   8-bit 'L' label maps, one per frame (values 0-12 only; each value occurs in
                                 exactly as many maps as its category annotates frames, and every map holds exactly the
                                 values of its frame's polygons). They are the polygons painted in annotation-id order,
                                 lamina never painted: of the 679 overlaps of two polygons with different values whose
                                 intersection survives a 2-px erosion, the map shows the later polygon in 677 and, in
                                 op4_2795 and op4_3244, a later same-category duplicate of the earlier one. Their edges
                                 differ from PIL's raster by about 1 px: 0.43% of the map's labelled pixels lie outside
                                 every polygon and 0.18% of the polygons' pixels are 0 in the map, all on 1-px edges or on
                                 1-px seams between adjacent polygons that the map fills; where both label a pixel they
                                 differ on 0.006% (edges only, none after a 3-px erosion). Used only as a cross-check (see
                                 Semantic cross-check).
Mapping is by category NAME: the category table of every COCO file must equal adapter_args.coco_categories ({id: name}).

Splits: the dataset defines no held-out test set. Its protocol is a patient-wise four-fold leave-one-operation-out
cross-validation in which every procedure is the validation fold once (README 'Evaluation protocol'; FOLDS in the
authors' scripts), so all four procedures are usable and every record is official 'train' (core split_default; no
split_from). Each record carries cv_val_fold = 'fold<k>', the authors' fold whose validation procedure is op<k>. Only the
procedure folders listed in adapter_args.procedures are opened; anything else under ExoDisc/ is counted and ignored.

Groups and holdout: group = the procedure folder 'op<k>' (group_from regex on the relpath ExoDisc/<op>/images/...). The
holdout side is core's group hash keyed by the download group; holdout_namespace (when set) names the hash key
explicitly, as in cholec80_cvs. For msv_ood entries the side does not matter: the MSV builder uses every record.

Records: one per annotated frame that keeps at least one class of the entry. Per frame, over its annotations in id order:
  1. invalid polygons (fewer than 3 points, a non-finite coordinate, crowd) are dropped (skip_instance:*) and their class
     is marked incomplete for detection; none occur in v1.0.
  2. the same region annotated twice: two polygons with IoU >= dup_iou. Same category: the earlier copy is dropped
     (dedup:<c>; the later copy is the one masks_semantic shows). Different categories with at least one in the entry's
     label space: the label is ambiguous and the frame gives no record (skip:label_conflict). In v1.0, 23 same-category
     pairs (all op4, IoU 0.929-1.0) and 2 cross-category pairs (op4_2111 scalpel/forceps, op4_2436 forceps/
     electrocautery, IoU 0.97); every other overlapping pair has IoU < 0.2.
  3. temporal label check (flip_iou; null disables it): the frame gives no record (skip:temporal_flip) when one of its
     polygons covers the same region (IoU >= flip_iou) as a polygon of another category in an adjacent frame (frame
     number +-1, annotated) that has no polygon of the first category on that region, and at least one of the two
     categories is in the entry's label space. Consecutive frames show nearly the same scene (13,546 matches at IoU >=
     0.5 between consecutive frames, 13,528 of them same-category), so such a change is mostly one instrument under two
     labels (op2_0753 'forceps' between 'electrocautery' frames, op4_3262 'forceps' between 'scalpel' frames, op1_0200
     'spatula' on the aspirator of op1_0199, op2_0362 'lamina' on the forceps of op2_0361/0363, op3_1191 'retractor' on
     the bipolar of op3_1192, op4_2237/2238 retractor/aspirator, op2_0171 'disc' inside a 'lamina' run). Which frame is
     wrong cannot be told, so every frame of the pair is dropped; the few genuine instrument changes lost this way cost
     nothing. Chaining the IoU >= 0.5 matches through each procedure gives 14 chains with more than one label, every
     minority run 1 or 2 frames long, so this boundary test removes all of them (no longer mislabelled run exists).
     The 20 cross-category matches at IoU 0.4-0.5 were inspected: adjacent instruments trading places (op3_1175-1183
     aspirator and retractor side by side) or another instrument entering, not label changes.
  4. semantic cross-check (below): a class contradicted by masks_semantic is dropped from the frame (drop_class:semantic).
  5. small classes: a class whose pixels in the record's instance map (its polygons painted in id order, as
     data_engine.compact rasterises them) number fewer than min_area is dropped (drop_class:small:<c>): it would be a
     speck at harness resolution (frames are stored at <= 512 px on the long side, area factor 0.071 for 1920 x 1080).
  6. segments: every remaining polygon of the entry's classes, in id order.
  7. boxes: one per remaining polygon whose own raster area is >= box_min_area and in whose box its class holds >=
     box_min_purity of the pixels labelled with any class of the record (box_skip:small:<c>, box_skip:impure:<c>
     otherwise). The box is the COCO bbox, clipped to the image. Counting the unregistered lamina pixels as labelled
     too would change no anatomy box's purity decision (measured on all 6,237 anatomy boxes; lowest purity 0.51).
  8. detection_labels: the classes of the record whose box list is complete, i.e. not in detection_exclude, exactly
     one polygon left after step 2, that polygon kept its box and the class lost no polygon in step 1. detection_ok is
     True only when every class of the record is in detection_labels (build_shards / build_msv read only this
     record-level flag; detection_labels lets a per-class consumer ask about the complete classes of the other frames).
     The release annotates visible parts as separate polygons (the two tines of a bipolar electrocautery, a dura exposed
     in two windows), so several polygons of a class are not an object count. detection_exclude (instruments:
     retractor): 'retractor' marks the hand-held (nerve-root) blade retractor, while the blades of the self-retaining
     retractor at the edge of the field, in view in most frames, are never outlined (checked on contact sheets of all
     four procedures), so the box list of 'all retractors' would be incomplete. With the record-level flag a frame
     holding a retractor polygon serves no detection item at all (330 of the 333 scalpel records hold one).
count stays None (no counting task; polygons are not object counts).

Semantic cross-check (adapter_args.semantic_check): masks_semantic/<stem>.png must exist, match the frame size and hold
only legend values. Every polygon of the frame whose category has a legend value is painted in id order; for each
polygon of the entry's classes, the pixels it owns in that painting, eroded by erode_px (the raster edges differ), are
compared with its class's value (adapter_args.mask_values). With at least min_checked_px such pixels and fewer than
min_agreement of them carrying the value, the class is contradicted (semantic_conflict:<c>, its class dropped); with fewer
pixels the polygon is counted as semantic_unchecked:<c>. The agreement histogram is reported in the stats.

Frames are read from the extracted PNGs; no derived files are written. Frames are processed by a process pool
(adapter_args.workers, capped at 12: the node is shared); records come out in procedure and frame order.
"""
from __future__ import annotations

import itertools
import json
import math
import multiprocessing
import re
import threading
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context, clip_box
from data_engine.adapters.masks import polygons_to_mask
from data_engine.guard import assert_not_quarantined

MODES = ("instruments", "anatomy")
PROCEDURE = re.compile(r"^op(?P<k>[1-9]\d*)$")
LEGEND_LINE = re.compile(r"^(?P<v>\d+):\s*(?P<name>\S(?:.*\S)?)\s*$")
MAX_WORKERS = 12
FRAMES_PER_JOB = 32


# ---- legend, categories, frame names ----------------------------------------------------------------------------------
def read_legend(path: Path) -> dict[int, str]:
    """{value: name} from classes_semantic.txt ('<value>: <name>' per line); a malformed or repeated line raises."""
    out: dict[int, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        m = LEGEND_LINE.match(line.strip())
        if not m:
            raise AdapterError(f"exodisc: {path.name}: malformed legend line {line!r}")
        v = int(m.group("v"))
        if v in out:
            raise AdapterError(f"exodisc: {path.name}: value {v} listed twice")
        out[v] = m.group("name")
    return out


def check_legend(found: dict[int, str], expected: dict) -> None:
    exp = {int(k): str(v) for k, v in (expected or {}).items()}
    if found != exp:
        diff = sorted(set(found.items()) ^ set(exp.items()))
        raise AdapterError(f"exodisc: semantic legend differs from adapter_args.semantic_legend: {diff}")


def check_categories(categories: list[dict], expected: dict, source: str) -> dict[int, str]:
    """{id: name} of a COCO file's categories; must equal adapter_args.coco_categories exactly."""
    cats: dict[int, str] = {}
    for c in categories:
        cid = int(c["id"])
        if cid in cats:
            raise AdapterError(f"exodisc: {source}: category id {cid} listed twice")
        cats[cid] = str(c["name"])
    exp = {int(k): str(v) for k, v in (expected or {}).items()}
    if cats != exp:
        diff = sorted(set(cats.items()) ^ set(exp.items()))
        raise AdapterError(f"exodisc: {source}: categories differ from adapter_args.coco_categories: {diff}")
    if len(set(cats.values())) != len(cats):
        raise AdapterError(f"exodisc: {source}: category names are not unique")
    return cats


def frame_number(file_name: str, op: str) -> int:
    """'op2_0017.png' in procedure 'op2' -> 17; a frame named for another procedure, or any other name, raises."""
    m = re.fullmatch(rf"{re.escape(op)}_(?P<n>\d+)\.png", Path(file_name).name)
    if not m:
        raise AdapterError(f"exodisc: frame {file_name!r} is not named {op}_<number>.png")
    return int(m.group("n"))


def resolve_label_values(values: dict, category_names: set[str], natives: set[str]) -> dict[str, str | None]:
    """{category name: native | None}; it must name every category and map onto exactly the entry's natives."""
    vals = {str(k): (None if v is None else str(v)) for k, v in (values or {}).items()}
    missing, unknown = sorted(category_names - set(vals)), sorted(set(vals) - category_names)
    mapped = {v for v in vals.values() if v is not None}
    if missing or unknown or mapped != natives:
        raise AdapterError(f"exodisc: label_values must map every COCO category name onto exactly the entry's natives; "
                           f"categories without a value {missing}, unknown keys {unknown}, mapped {sorted(mapped)}, "
                           f"natives {sorted(natives)}")
    return vals


def semantic_values(mask_values: dict, natives: set[str]) -> dict[str, int]:
    """{native: semantic pixel value} from adapter_args.mask_values ({"<value>": native}); one value per native."""
    out: dict[str, int] = {}
    for k, v in (mask_values or {}).items():
        if v is None:
            continue
        if v in out:
            raise AdapterError(f"exodisc: mask_values gives {v!r} two values")
        out[str(v)] = int(k)
    if set(out) != natives:
        raise AdapterError(f"exodisc: mask_values must give every native one value: {sorted(out)} vs {sorted(natives)}")
    return out


# ---- polygons ----------------------------------------------------------------------------------------------------------
def polygon_parts(segmentation) -> list[list[float]] | None:
    """The polygon rings of a COCO segmentation; None unless it is a list of rings with >= 3 finite points each."""
    if not isinstance(segmentation, list) or not segmentation:
        return None
    parts = []
    for ring in segmentation:
        if not isinstance(ring, list) or len(ring) < 6 or len(ring) % 2:
            return None
        try:
            pts = [float(v) for v in ring]
        except (TypeError, ValueError):
            return None
        if not all(math.isfinite(v) for v in pts):
            return None
        parts.append(pts)
    return parts


@dataclass
class Instance:
    """One COCO annotation of a frame: category name, native (None: another label space), polygon rings, COCO bbox,
    annotation id, and the category's value in the semantic legend (None: never painted in masks_semantic, i.e. lamina)."""
    category: str
    native: str | None
    parts: list[list[float]]
    bbox: list[float] | None
    ann_id: int
    value: int | None = None


def _window(parts: list[list[float]], width: int, height: int, margin: int = 3) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1): pixel window holding the polygon's raster, with a margin (PIL also fills the outline)."""
    xs = [v for p in parts for v in p[0::2]]
    ys = [v for p in parts for v in p[1::2]]
    x0, y0 = max(0, int(math.floor(min(xs))) - margin), max(0, int(math.floor(min(ys))) - margin)
    x1, y1 = min(width, int(math.ceil(max(xs))) + margin + 1), min(height, int(math.ceil(max(ys))) + margin + 1)
    return x0, y0, max(x0, x1), max(y0, y1)


def _raster(parts: list[list[float]], win: tuple[int, int, int, int]) -> np.ndarray:
    """The polygon's raster (as masks.polygons_to_mask draws it) inside the window (x0, y0, x1, y1)."""
    x0, y0, x1, y1 = win
    return polygons_to_mask([[v - (x0 if i % 2 == 0 else y0) for i, v in enumerate(ring)] for ring in parts],
                            x1 - x0, y1 - y0)


def polygon_iou(a: list[list[float]], b: list[list[float]], width: int, height: int) -> float:
    """IoU of two polygons' rasters (0.0 when their windows are disjoint)."""
    wa, wb = _window(a, width, height), _window(b, width, height)
    if max(wa[0], wb[0]) >= min(wa[2], wb[2]) or max(wa[1], wb[1]) >= min(wa[3], wb[3]):
        return 0.0
    win = (min(wa[0], wb[0]), min(wa[1], wb[1]), max(wa[2], wb[2]), max(wa[3], wb[3]))
    ma, mb = _raster(a, win), _raster(b, win)
    inter = int(np.count_nonzero(ma & mb))
    return inter / int(np.count_nonzero(ma | mb)) if inter else 0.0


def temporal_flips(instances: list[Instance], neighbors: list[list[Instance]], width: int, height: int,
                   flip_iou: float | None) -> list[tuple[str, str]]:
    """[(category, other category)] for every polygon of the frame that covers the same region (IoU >= flip_iou) as a
    polygon of another category in an adjacent frame which has no polygon of the first category on that region. Only
    pairs with at least one category in the entry's label space count. Empty when flip_iou is None or 0."""
    if not flip_iou:
        return []
    out = []
    for p in instances:
        for nb in neighbors:
            if not (p.native or any(q.native for q in nb)):
                continue
            hits = [q for q in nb if polygon_iou(p.parts, q.parts, width, height) >= flip_iou]
            if any(q.category == p.category for q in hits):
                continue
            out += [(p.category, q.category) for q in hits if p.native or q.native]
    return out


def frame_fields(instances: list[Instance], width: int, height: int, cfg: dict, stats: Counter,
                 sem: np.ndarray | None = None, sem_value: dict[str, int] | None = None,
                 incomplete: frozenset = frozenset(), neighbors: list[list[Instance]] = ()) -> dict | None:
    """Record fields of one frame (steps 2-8 of the module docstring), or None when no class of the entry remains.
    `instances` holds every valid polygon of the frame (all categories, annotation-id order; native None = another label
    space); `incomplete` the natives that lost an invalid polygon (step 1); `neighbors` the valid polygons of each
    annotated adjacent frame (step 3; cfg flip_iou, absent or None = no check)."""
    n = len(instances)
    masks = [polygons_to_mask(inst.parts, width, height) for inst in instances]
    wins = [_window(inst.parts, width, height) for inst in instances]
    areas = [int(np.count_nonzero(m)) for m in masks]
    # 2. the same region annotated twice
    dup: set[int] = set()
    for a in range(n):
        for b in range(a + 1, n):
            x0, y0 = max(wins[a][0], wins[b][0]), max(wins[a][1], wins[b][1])
            x1, y1 = min(wins[a][2], wins[b][2]), min(wins[a][3], wins[b][3])
            if x0 >= x1 or y0 >= y1:
                continue
            inter = int(np.count_nonzero(masks[a][y0:y1, x0:x1] & masks[b][y0:y1, x0:x1]))
            if not inter or inter < cfg["dup_iou"] * (areas[a] + areas[b] - inter):
                continue
            first, second = instances[a], instances[b]
            if first.category == second.category:
                dup.add(a)                         # keep the later copy (the one painted on top in masks_semantic)
                if first.native:
                    stats[f"dedup:{first.native}"] += 1
            elif first.native or second.native:
                stats["skip:label_conflict"] += 1
                stats[f"label_conflict:{'|'.join(sorted((first.category, second.category)))}"] += 1
                return None
    # 3. the same region under another label in an adjacent frame
    flips = temporal_flips(instances, list(neighbors), width, height, cfg.get("flip_iou"))
    if flips:
        stats["skip:temporal_flip"] += 1
        for a, b in sorted(set(flips)):
            stats[f"temporal_flip:{a}>{b}"] += 1
        return None
    # 4. semantic cross-check
    rejected: set[str] = set()
    if sem is not None:
        owner = np.full((height, width), -1, np.int32)
        for k, (inst, m) in enumerate(zip(instances, masks)):
            if inst.value is not None:
                owner[m] = k
        for k, inst in enumerate(instances):
            if inst.native is None or k in dup:
                continue
            x0, y0, x1, y1 = wins[k]
            core = owner[y0:y1, x0:x1] == k
            if cfg["erode_px"]:
                core = ndimage.binary_erosion(core, iterations=int(cfg["erode_px"]))
            n_px = int(np.count_nonzero(core))
            if n_px < int(cfg["min_checked_px"]):
                stats[f"semantic_unchecked:{inst.native}"] += 1
                continue
            agree = np.count_nonzero(sem[y0:y1, x0:x1][core] == sem_value[inst.native]) / n_px
            stats["semantic_checked"] += 1
            for t in (0.99, 0.95):
                if agree < t:
                    stats[f"semantic_agreement_lt_{t}"] += 1
            if agree < float(cfg["min_agreement"]):
                stats[f"semantic_conflict:{inst.native}"] += 1
                rejected.add(inst.native)
        for c in sorted(rejected):
            stats[f"drop_class:semantic:{c}"] += 1
    # 5. small classes, measured in the record's instance map
    keep = [k for k, inst in enumerate(instances) if inst.native and k not in dup and inst.native not in rejected]
    if not keep:
        return None
    paint = np.full((height, width), -1, np.int32)
    for k in keep:
        paint[masks[k]] = k
    shown = np.bincount((paint + 1).ravel(), minlength=n + 1)[1:]
    painted = Counter()
    for k in keep:
        painted[instances[k].native] += int(shown[k])
    small = {c for c, px in painted.items() if px < int(cfg["min_area"])}
    for c in sorted(small):
        stats[f"drop_class:small:{c}"] += 1
    keep = [k for k in keep if instances[k].native not in small]
    if not keep:
        return None
    classes = sorted({instances[k].native for k in keep})
    cls_mask = {c: np.zeros((height, width), bool) for c in classes}
    for k in keep:
        cls_mask[instances[k].native] |= masks[k]
    labelled = np.zeros((height, width), bool)
    for c in classes:
        labelled |= cls_mask[c]
    # 6-7. segments and boxes
    per_class = Counter(instances[k].native for k in keep)
    boxes, box_labels, segments, boxed = [], [], [], Counter()
    for k in keep:
        inst = instances[k]
        segments.append({"label": inst.native, "segmentation": inst.parts})
        if areas[k] < int(cfg["box_min_area"]):
            stats[f"box_skip:small:{inst.native}"] += 1
            continue
        if inst.bbox is not None:
            box = clip_box(inst.bbox, width, height)
        else:                                     # polygon extent (never needed in v1.0)
            ys, xs = np.nonzero(masks[k])
            box = [float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)]
        if box[2] < 1 or box[3] < 1:
            stats[f"box_skip:degenerate:{inst.native}"] += 1
            continue
        x0, y0 = int(math.floor(box[0])), int(math.floor(box[1]))
        x1, y1 = int(math.ceil(box[0] + box[2])), int(math.ceil(box[1] + box[3]))
        n_lab = int(np.count_nonzero(labelled[y0:y1, x0:x1]))
        purity = np.count_nonzero(cls_mask[inst.native][y0:y1, x0:x1]) / n_lab if n_lab else 0.0
        if purity < float(cfg["box_min_purity"]):
            stats[f"box_skip:impure:{inst.native}"] += 1
            continue
        boxes.append(box)
        box_labels.append(inst.native)
        boxed[inst.native] += 1
    # 8. detection
    for c in classes:
        if per_class[c] > 1:
            stats[f"frames_with_several_polygons:{c}"] += 1
    excluded = set(classes) & set(cfg["detection_exclude"])
    if excluded:
        stats["detection_excluded_class"] += 1
    detection_labels = [c for c in classes if c not in excluded and per_class[c] == 1 and boxed[c] == 1
                        and c not in incomplete]
    return {"labels": classes, "boxes": boxes, "box_labels": box_labels, "segments": segments, "mask_labels": classes,
            "detection_ok": len(detection_labels) == len(classes), "detection_labels": detection_labels,
            "count": None, "instances": [instances[k].ann_id for k in keep]}


# ---- frames (run in worker processes) ----------------------------------------------------------------------------------
def load_semantic(path: Path, size: tuple[int, int], legend_values: set[int]) -> np.ndarray:
    if not path.exists():
        raise AdapterError(f"exodisc: semantic mask {path} is missing")
    with Image.open(path) as mi:
        if mi.mode != "L" or mi.size != size:
            raise AdapterError(f"exodisc: {path.name}: mode {mi.mode} size {mi.size}, expected L {size}")
        sem = np.asarray(mi)
    bad = sorted(set(np.unique(sem).tolist()) - legend_values)
    if bad:
        raise AdapterError(f"exodisc: {path.name} holds values {bad} outside the legend")
    return sem


def process_frames(job: dict) -> list[tuple[dict | None, Counter]]:
    """[(record fields | None, stats)] for the frames of one job, in job order."""
    out = []
    for fr in job["frames"]:
        stats = Counter()
        w, h = fr["size"]
        with Image.open(fr["image"]) as probe:
            if probe.size != (w, h):
                raise AdapterError(f"exodisc: {fr['image']} is {probe.size}, COCO says {(w, h)}")
        sem = load_semantic(Path(fr["mask"]), (w, h), job["legend_values"]) if job["cfg"]["semantic"] else None
        fields = frame_fields(fr["instances"], w, h, job["cfg"], stats, sem, job["sem_value"], fr["incomplete"],
                              fr["neighbors"])
        out.append((fields, stats))
    return out


def mp_context():
    """'fork' while this process runs a single Python thread; 'forkserver' when other threads run (data_engine.compact
    feeds these records to its own process pool), because a child forked from a multi-threaded process can deadlock."""
    return multiprocessing.get_context("fork" if threading.active_count() == 1 else "forkserver")


def _run(jobs: list[dict], workers: int):
    """(job, process_frames(job)) in job order; at most 2 x workers jobs in flight, the rest cancelled on early exit."""
    if workers <= 1:
        for job in jobs:
            yield job, process_frames(job)
        return
    ex = ProcessPoolExecutor(max_workers=workers, mp_context=mp_context())
    try:
        it = iter(jobs)
        pending = deque((job, ex.submit(process_frames, job)) for job in itertools.islice(it, 2 * workers))
        while pending:
            job, fut = pending.popleft()
            res = fut.result()
            nxt = next(it, None)
            if nxt is not None:
                pending.append((nxt, ex.submit(process_frames, nxt)))
            yield job, res
    finally:
        ex.shutdown(wait=True, cancel_futures=True)


# ---- COCO files -------------------------------------------------------------------------------------------------------
def load_coco(path: Path, expected_categories: dict) -> tuple[dict[int, str], list[dict], dict[int, list[dict]]]:
    """(categories {id: name}, images, annotations by image id) of one instances_default.json."""
    data = json.loads(path.read_text())
    cats = check_categories(data.get("categories") or [], expected_categories, path.as_posix())
    images = data.get("images") or []
    ids = [int(im["id"]) for im in images]
    names = [Path(str(im["file_name"])).name for im in images]
    if len(set(ids)) != len(ids) or len(set(names)) != len(names):
        raise AdapterError(f"exodisc: {path}: repeated image ids or file names")
    by_img: dict[int, list[dict]] = {}
    known = set(ids)
    for an in data.get("annotations") or []:
        iid = int(an["image_id"])
        if iid not in known:
            raise AdapterError(f"exodisc: {path}: annotation {an.get('id')} names unknown image {iid}")
        by_img.setdefault(iid, []).append(an)
    return cats, images, by_img


def _settings(a: dict) -> dict:
    sc = a.get("semantic_check") or {}
    cfg = {"min_area": int(a.get("min_area", 2000)), "box_min_area": int(a.get("box_min_area", 2000)),
           "box_min_purity": float(a.get("box_min_purity", 0.5)), "dup_iou": float(a.get("dup_iou", 0.5)),
           "detection_exclude": frozenset(str(c) for c in (a.get("detection_exclude") or [])),
           "semantic": bool(sc.get("enabled", True)), "min_agreement": float(sc.get("min_agreement", 0.9)),
           "min_checked_px": int(sc.get("min_checked_px", 200)), "erode_px": int(sc.get("erode_px", 2)),
           "flip_iou": None if a.get("flip_iou", 0.5) is None else float(a.get("flip_iou", 0.5))}
    for k in ("box_min_purity", "min_agreement"):
        if not 0 <= cfg[k] <= 1:
            raise AdapterError(f"exodisc: {k} is a fraction in [0, 1]")
    for k in ("dup_iou", "flip_iou"):
        if cfg[k] is not None and not 0 < cfg[k] <= 1:
            raise AdapterError(f"exodisc: {k} is a fraction in (0, 1]" + (" or null (no check)" if k == "flip_iou" else ""))
    return cfg


# ---- entry point -------------------------------------------------------------------------------------------------------
def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    mode = a.get("mode")
    if mode not in MODES:
        raise AdapterError(f"exodisc: adapter_args.mode must be one of {MODES}, not {mode!r}")
    assert_not_quarantined(ctx.raw)
    root_name = a.get("root", "ExoDisc")
    root = ctx.raw / root_name
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    expected = {int(k): str(v) for k, v in (a.get("coco_categories") or {}).items()}
    if not expected:
        raise AdapterError("exodisc: adapter_args.coco_categories is required")
    values = resolve_label_values(a.get("label_values"), set(expected.values()), natives)
    cfg = _settings(a)
    unknown_excl = sorted(cfg["detection_exclude"] - natives)
    if unknown_excl:
        raise AdapterError(f"exodisc: detection_exclude names classes outside the entry: {unknown_excl}")
    sem_value = semantic_values(a.get("mask_values"), natives)
    legend = read_legend(root / a.get("legend", "classes_semantic.txt"))
    check_legend(legend, a.get("semantic_legend"))
    for nat, v in sem_value.items():                             # the legend names the natives verbatim
        if legend.get(v) != nat:
            raise AdapterError(f"exodisc: legend value {v} is {legend.get(v)!r}, expected {nat!r}")
    paint_value = {name: v for v, name in legend.items() if v != 0}    # category name -> painted value (lamina: none)
    procedures = [str(p) for p in a.get("procedures") or []]
    if not procedures or any(not PROCEDURE.match(p) for p in procedures):
        raise AdapterError(f"exodisc: adapter_args.procedures must list folders op<k>, got {procedures}")
    for d in sorted(p.name for p in root.iterdir() if p.is_dir()):
        if d not in procedures:
            ctx.stats[f"skip:unlisted_folder:{d}"] += 1           # never opened
    masks_dir = a.get("masks_dir", "masks_semantic")
    workers = max(1, min(MAX_WORKERS, int(a.get("workers", 1))))
    ns = a.get("holdout_namespace")
    for op in procedures:
        k = int(PROCEDURE.match(op).group("k"))
        coco_rel = f"{root_name}/{op}/annotations/instances_default.json"
        split = ctx.official_split(coco_rel)                     # no official test split: 'train' (split_default)
        if not ctx.usable(split):
            continue
        coco = ctx.raw / coco_rel
        assert_not_quarantined(coco)
        if not coco.is_file():                                   # an incomplete extraction must not shrink the entry
            raise AdapterError(f"exodisc: {coco_rel} is missing")
        cats, images, by_img = load_coco(coco, expected)
        on_disk = {p.name for p in (root / op / "images").glob("*.png")}
        listed = {Path(str(im["file_name"])).name for im in images}
        ctx.stats["images_not_in_coco"] += len(on_disk - listed)
        ctx.stats[f"frames:{op}"] += len(images)
        candidates, polygons_of = [], {}        # polygons_of: frame number -> valid polygons (all categories)
        for im in sorted(images, key=lambda m: frame_number(str(m["file_name"]), op)):
            name = Path(str(im["file_name"])).name
            n = frame_number(name, op)
            rel = f"{root_name}/{op}/images/{name}"
            split = ctx.official_split(rel)
            if not ctx.usable(split):
                continue
            anns = by_img.get(int(im["id"]), [])
            if not anns:
                ctx.stats["skip:unannotated_frame"] += 1
                continue
            insts, incomplete = [], set()
            for an in sorted(anns, key=lambda t: int(t["id"])):
                cat = cats[int(an["category_id"])]
                native = values[cat]
                if an.get("iscrowd"):
                    ctx.stats[f"skip_instance:crowd:{cat}"] += 1
                    incomplete.add(native)
                    continue
                parts = polygon_parts(an.get("segmentation"))
                if parts is None:
                    ctx.stats[f"skip_instance:bad_polygon:{cat}"] += 1
                    incomplete.add(native)
                    continue
                ctx.stats[f"instances:{native}" if native else f"other_space_instances:{cat}"] += 1
                insts.append(Instance(cat, native, parts, an.get("bbox"), int(an["id"]), paint_value.get(cat)))
            polygons_of[n] = insts               # a neighbour for step 3 even when it holds no class of the entry
            if not any(i.native for i in insts):
                ctx.stats["skip:no_instance_of_entry"] += 1
                continue
            if name not in on_disk:
                ctx.stats["skip:image_missing"] += 1
                continue
            path = ctx.raw / rel
            assert_not_quarantined(path)
            candidates.append({"rel": rel, "image": str(path),
                               "mask": str(root / op / masks_dir / f"{Path(name).stem}.png"),
                               "size": (int(im["width"]), int(im["height"])), "frame": n,
                               "coco_image_id": int(im["id"]), "split": split, "instances": insts,
                               "incomplete": frozenset(incomplete - {None})})
        frames = [{**fr, "neighbors": [polygons_of[m] for m in (fr["frame"] - 1, fr["frame"] + 1) if polygons_of.get(m)]}
                  for fr in candidates]
        jobs = [{"frames": frames[i:i + FRAMES_PER_JOB], "cfg": cfg, "sem_value": sem_value,
                 "legend_values": set(legend)} for i in range(0, len(frames), FRAMES_PER_JOB)]
        for job, results in _run(jobs, workers):
            for fr, (fields, st) in zip(job["frames"], results):
                ctx.stats.update(st)
                if fields is None:
                    if not (st["skip:label_conflict"] or st["skip:temporal_flip"]):
                        ctx.stats["skip:no_class_left"] += 1
                    continue
                rec = ctx.record(Path(fr["image"]), fr["rel"], fr["split"], size=list(fr["size"]), procedure=op,
                                 frame=fr["frame"], cv_val_fold=f"fold{k}", coco_image_id=fr["coco_image_id"], **fields)
                if rec["group"] != op:
                    raise AdapterError(f"exodisc: group_from gave {rec['group']!r} for {fr['rel']!r}, expected {op!r}")
                if ns:      # explicit hash key (the download group itself for ExoDisc, so the side is unchanged)
                    rec["split"] = Context({"id": ns}, ctx.raw, ctx.work, a).assign(rec["group"])
                ctx.stats[f"records:{op}"] += 1
                yield rec
