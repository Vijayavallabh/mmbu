"""Cataract-1K adapter (download_group cataract1k): cataract1k_seg (adapter_args.mode 'seg', anatomy and instrument masks
and boxes) and cataract1k_phase (mode 'phase', surgical phase of frames decoded from the phase videos).

Layout (Synapse project syn52540135, read anonymously 2026-12-01; placed 2026-12-01 from the user's Synapse-client download in
jvv7/mmbu-user @ b5e5e930, every file's md5 found in Synapse's md5 index at the entity the primary tree has at that path;
raw/cataract1k/download_log.jsonl). adapter_args.manifest (fetch_lists/cataract1k_files.json) lists every placed file with its
bytes, md5 and Synapse id; a file the adapter reads must be listed with its size, and every listed file of the mode must exist.
  <raw>/_downloads/Segmentation_Annotations/      = Segmentation_dataset/Annotations (syn53395491)
     Coco-Annotations/case_<id>/annotations/instances.json      one COCO file per video (Supervisely export, 30 files)
     Images-and-Supervisely-Annotations/case_<id>/img/case<id>_<nn>.png    2,256 frames, 1024 x 768 (<nn> 2 or 3 digits;
                                                                   case_5315's frames are case_53153_<nn>.png in the release:
                                                                   adapter_args.frame_prefix_exceptions)
     (not placed: the Supervisely ann/*.png.json twins of the COCO polygons, meta.json, .DS_Store files)
  <raw>/_downloads/Phase_recognition_dataset/      = Phase_recognition_dataset (syn53395146)
     videos/case_<id>.mp4                                          56 videos
     annotations/case_<id>/case_<id>_annotations_phases.csv        caseId,comment,frame,endFrame,sec,endSec: one row per phase
                                                                   occurrence (first and last frame; sec = frame / fps)
     annotations/case_<id>/case_<id>_video.csv                     caseId,physician,done,date,fps: one row

Splits and groups: the release has no official split (the paper's five folds put every video in a test fold once; the phase
models were 'trained on 32 videos and tested on ... the remaining videos', no list), so every file is official 'train'. The
group is the case id ('case_<id>', one surgery video); the train / holdout side is core's group hash of the case id under
adapter_args.holdout_namespace (cataract1k, the download group) with adapter_args.holdout_frac. Both entries use the same key
and fraction, so a case is held out in both or in neither (27 of the 30 segmentation videos are also phase videos).
data_engine.adapters.custom.cataract1k_overlap checks the records of both entries together for near-duplicates between
different cases and against the other cataract and ophthalmic-microscope caches (adapter_args.overlap_check).

seg: every COCO category name maps through adapter_args.label_values to a registry native or to null (dropped; the
annotation-tool classes 'cornea1' and 'pupil1', which the authors' mask scripts never draw). Category ids differ between the
COCO files, so each file's ids are mapped by name; a name outside label_values raises. Each COCO file must list exactly the
PNG files of its case's img/ folder (names checked against the case's prefix), at the size the PNG header gives. Masks
follow the authors' own mask code (GitHub Negin-Ghamsarian/Cataract-1K, json_to_network_mask_anatomy_instrument.py): the
'Cornea' polygon is drawn first, then 'Pupil', then 'Lens', then the instruments (adapter_args.paint_order, then COCO
annotation order), each over the earlier ones. Each object's segment is its VISIBLE region after that painting (an
uncompressed COCO RLE), so the regions are disjoint and the raw records and the compact label maps agree; the 'Cornea'
region is then the visible iris ring (the paper's 'Iris' class, Tables 4-5). An object with fewer than adapter_args.min_area
visible pixels is dropped (box and mask). Boxes are the COCO bboxes (the polygon's full extent), clipped to the image.
Frames have no image-level label task.

phase: every 'comment' string must be a key of adapter_args.label_values (checked over all usable files before any frame is
decoded; anything else raises). Each row is the interval [sec, endSec] of the video's own timeline (frame / fps of its
_video.csv, checked within adapter_args.max_time_diff_s for both ends). Whole seconds s < the video duration are sampled when
some interval of one native contains [s - margin, s + margin] (adapter_args.boundary_margin_s), no interval of another native
comes within margin of s, and s % phase_stride_s[native] == 0. Time outside every interval (the paper's idle phases) is never
sampled; a zero-length row (one in the release) yields no second but still blocks its neighbours' boundary seconds, as do the
rows of a registry label with use: false. A video whose intervals run past its end by more than max_time_diff_s is skipped
(stats). The frame nearest to time s is written once as JPEG q95 4:4:4 to <raw>/_derived/frames/<case>/<case>_sSSSSS.jpg
(data_engine.adapters.custom.sics155 extract_frames) and the label-independent content filter (sics155.uninformative_frames)
drops dark or blank frames.
Videos are processed by a process pool (adapter_args.workers, at most 6) and records are yielded in case order.
"""
from __future__ import annotations

import csv
import hashlib
import io
import itertools
import json
import math
import re
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, clip_box
from data_engine.adapters.custom.sics155 import extract_frames, mp_context, probe_video, uninformative_frames
from data_engine.adapters.masks import polygons_to_mask
from data_engine.guard import assert_not_quarantined

MODES = ("seg", "phase")
MAX_WORKERS = 6
DATA_ENGINE = Path(__file__).resolve().parents[2]
SEG_ROOT = "_downloads/Segmentation_Annotations"
PHASE_ROOT = "_downloads/Phase_recognition_dataset"
CASE = re.compile(r"^case_(\d{4})$")
PHASE_HEADER = ["caseId", "comment", "frame", "endFrame", "sec", "endSec"]
VIDEO_HEADER = ["caseId", "physician", "done", "date", "fps"]


# ---- shared -----------------------------------------------------------------------------------------------------------
def load_manifest(a: dict) -> dict[str, dict]:
    """{path below <raw>: {bytes, md5, synapse_id, ...}} from adapter_args.manifest, whose sha256 must equal
    adapter_args.manifest_sha256 (so a changed list changes the entry's configuration)."""
    p = DATA_ENGINE / a["manifest"]
    data = p.read_bytes()
    got = hashlib.sha256(data).hexdigest()
    if got != a.get("manifest_sha256"):
        raise AdapterError(f"{p.name}: sha256 {got} is not adapter_args.manifest_sha256 {a.get('manifest_sha256')}")
    return json.loads(data)["files"]


def check_file(ctx: Context, path: Path, manifest: dict[str, dict]) -> None:
    """A file the adapter reads must be a listed file of the expected size."""
    rel = path.relative_to(ctx.raw).as_posix()
    want = manifest.get(rel)
    if want is None:
        raise AdapterError(f"{rel} is not in the manifest (unexpected file)")
    assert_not_quarantined(path)
    size = path.stat().st_size
    if size != want["bytes"]:
        raise AdapterError(f"{rel}: {size} bytes, manifest {want['bytes']}")


def check_complete(ctx: Context, manifest: dict[str, dict], prefix: str) -> None:
    """Every listed file below <raw>/<prefix> exists (an incomplete placement stops the run)."""
    missing = sorted(r for r in manifest if r.startswith(prefix + "/") and not (ctx.raw / r).is_file())
    if missing:
        raise AdapterError(f"{len(missing)} manifest file(s) missing below {prefix}: {missing[:3]}")


def case_list(a: dict, key: str) -> list[str]:
    cases = [str(c) for c in a.get(key) or []]
    bad = [c for c in cases if not CASE.match(c)]
    if bad or not cases or len(set(cases)) != len(cases):
        raise AdapterError(f"{key} must be a non-empty list of distinct 'case_<4 digits>' ids (bad: {bad[:3]})")
    return sorted(cases)


def side(ctx: Context, case: str) -> str:
    """'train' | 'holdout': core's group hash of the case id under holdout_namespace (shared by both entries)."""
    ns = ctx.args.get("holdout_namespace")
    if not ns:
        raise AdapterError("holdout_namespace is not set (both Cataract-1K entries must hash cases under one key)")
    return Context({"id": ns}, ctx.raw, ctx.work, ctx.args).assign(case)


def check_label_values(label_values: dict, natives: set[str]) -> dict[str, str | None]:
    lv = {str(k): v for k, v in (label_values or {}).items()}
    if not lv:
        raise AdapterError("label_values is empty")
    bad = sorted(v for v in lv.values() if v is not None and v not in natives)
    if bad:
        raise AdapterError(f"label_values map to non-natives {bad}")
    return lv


# ---- seg --------------------------------------------------------------------------------------------------------------
def mask_to_rle(m: np.ndarray) -> dict:
    """HxW bool -> uncompressed COCO RLE {'size': [h, w], 'counts': [...]} (column-major runs, starting with zeros)."""
    h, w = m.shape
    flat = np.asarray(m, bool).T.reshape(-1)
    change = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    bounds = np.concatenate([[0], change, [flat.size]])
    runs = np.diff(bounds).astype(int).tolist()
    if flat.size and flat[0]:
        runs = [0] + runs
    return {"size": [int(h), int(w)], "counts": runs}


def paint(objects: list[dict], width: int, height: int, min_area: int) -> tuple[list[dict], list[dict]]:
    """objects (already in painting order, each {'native', 'polygons', 'bbox', ...}) -> (kept, hidden): each kept object
    gains 'visible' (HxW bool), the part of its polygon no later object covers; hidden = fewer than min_area visible px."""
    covered = np.zeros((height, width), bool)
    kept, hidden = [], []
    for ob in reversed(objects):
        full = polygons_to_mask(ob["polygons"], width, height)
        vis = full & ~covered
        covered |= full
        if int(vis.sum()) < min_area:
            hidden.append(ob)
        else:
            kept.append({**ob, "visible": vis})
    kept.reverse()
    hidden.reverse()
    return kept, hidden


def paint_rank(native: str, order: list[str]) -> int:
    return order.index(native) if native in order else len(order)


def frame_prefix(case: str, exceptions: dict | None = None) -> str:
    """File-name prefix of a case's frames: 'case<id>_' (case_5013 -> case5013_), or the listed exception
    (adapter_args.frame_prefix_exceptions; the release names case_5315's frames case_53153_<nn>.png)."""
    return str((exceptions or {}).get(case) or f"case{case[5:]}_")


def read_coco(path: Path, case: str, label_values: dict[str, str | None], stats: Counter,
              prefix: str | None = None) -> list[dict]:
    """[{file_name, width, height, objects: [{native, polygons, bbox, ann_id}]}] of one case's COCO file, sorted by file
    name. Raises on an unknown category, a frame of another case (name not '<prefix><2-3 digits>.png'), a duplicate file
    name or an annotation of an unknown image."""
    data = json.loads(path.read_text())
    cats = {c["id"]: str(c["name"]) for c in data["categories"]}
    unknown = sorted(set(cats.values()) - set(label_values))
    if unknown:
        raise AdapterError(f"{path.parent.parent.name}: COCO categories outside label_values: {unknown}")
    name_re = re.compile(re.escape(prefix or frame_prefix(case)) + r"\d{2,3}\.png$")
    images, names = {}, set()
    for im in data["images"]:
        if not name_re.fullmatch(str(im["file_name"])):
            raise AdapterError(f"{case}: COCO image {im['file_name']!r} is not a frame of this case")
        if im["file_name"] in names or im["id"] in images:
            raise AdapterError(f"{case}: COCO image {im['file_name']!r} listed twice")
        names.add(im["file_name"])
        images[im["id"]] = {"file_name": im["file_name"], "width": int(im["width"]), "height": int(im["height"]),
                            "objects": []}
    for an in sorted(data["annotations"], key=lambda an: an["id"]):
        if an["image_id"] not in images:
            raise AdapterError(f"{case}: annotation {an['id']} of an unknown image {an['image_id']}")
        name = cats[an["category_id"]]
        native = label_values[name]
        if native is None:
            stats[f"skip:category:{name}"] += 1
            continue
        if an.get("iscrowd"):
            stats["skip:crowd_annotation"] += 1
            continue
        seg = an.get("segmentation")
        if not isinstance(seg, list) or not seg or not all(isinstance(p, list) and len(p) >= 6 for p in seg):
            raise AdapterError(f"{case}: annotation {an['id']} is not a polygon list")
        images[an["image_id"]]["objects"].append({"native": native, "polygons": seg, "bbox": [float(v) for v in an["bbox"]],
                                                  "ann_id": an["id"]})
    return sorted(images.values(), key=lambda im: im["file_name"])


def polygon_extent(polygons: list[list[float]]) -> list[float]:
    xs = [v for p in polygons for v in p[0::2]]
    ys = [v for p in polygons for v in p[1::2]]
    return [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]


def seg_records(ctx: Context, manifest: dict[str, dict], natives: set[str]) -> Iterator[dict]:
    a = ctx.args
    root = ctx.raw / a.get("seg_root", SEG_ROOT)
    rel_root = root.relative_to(ctx.raw).as_posix()
    check_complete(ctx, manifest, rel_root)
    cases = case_list(a, "seg_cases")
    lv = check_label_values(a.get("label_values"), natives)
    order = list(a.get("paint_order") or [])
    if not set(order) <= natives:
        raise AdapterError(f"paint_order names non-natives {sorted(set(order) - natives)}")
    min_area = int(a.get("min_area", 16))
    tol = float(a.get("bbox_tol_px", 3.0))
    coco_dir, img_dir = root / "Coco-Annotations", root / "Images-and-Supervisely-Annotations"
    found = sorted(p.name for p in coco_dir.iterdir() if p.is_dir()) if coco_dir.is_dir() else []
    found_img = sorted(p.name for p in img_dir.iterdir() if p.is_dir()) if img_dir.is_dir() else []
    if found != cases or found_img != cases:
        raise AdapterError(f"seg case folders differ from seg_cases: COCO {found[:3]}..., frames {found_img[:3]}...")
    exceptions = dict(a.get("frame_prefix_exceptions") or {})
    if not set(exceptions) <= set(cases):
        raise AdapterError(f"frame_prefix_exceptions name unknown cases {sorted(set(exceptions) - set(cases))}")
    for case in cases:
        ann = coco_dir / case / "annotations" / "instances.json"
        check_file(ctx, ann, manifest)
        frames = read_coco(ann, case, lv, ctx.stats, frame_prefix(case, exceptions))
        on_disk = sorted(p.name for p in (img_dir / case / "img").iterdir())
        if on_disk != [f["file_name"] for f in frames]:
            raise AdapterError(f"{case}: frames on disk differ from the COCO images "
                               f"({len(on_disk)} files, {len(frames)} COCO images)")
        split = side(ctx, case)
        for fr in frames:
            path = img_dir / case / "img" / fr["file_name"]
            check_file(ctx, path, manifest)
            w, h = fr["width"], fr["height"]
            with Image.open(path) as im:
                if im.size != (w, h):
                    raise AdapterError(f"{case}/{fr['file_name']}: image {im.size}, COCO {(w, h)}")
            objs = sorted(fr["objects"], key=lambda ob: (paint_rank(ob["native"], order), ob["ann_id"]))
            for ob in objs:
                ext = polygon_extent(ob["polygons"])
                if max(abs(p - q) for p, q in zip(ext, ob["bbox"])) > tol:
                    ctx.stats[f"bbox_polygon_mismatch:{ob['native']}"] += 1
            kept, hidden = paint(objs, w, h, min_area)
            for ob in hidden:
                ctx.stats[f"skip:hidden_object:{ob['native']}"] += 1
            if not kept:
                ctx.stats["skip:no_visible_object"] += 1
                continue
            boxes = [clip_box(ob["bbox"], w, h) for ob in kept]
            labels = [ob["native"] for ob in kept]
            segments = [{"label": ob["native"], "segmentation": mask_to_rle(ob["visible"])} for ob in kept]
            rel = path.relative_to(ctx.raw).as_posix()
            rec = ctx.record(path, rel, "train", labels=sorted(set(labels)), boxes=boxes, box_labels=labels,
                             segments=segments, count=len(boxes), size=[w, h], group_override=case)
            rec["split"] = split
            ctx.stats["frames"] += 1
            yield rec


# ---- phase ------------------------------------------------------------------------------------------------------------
def read_csv_rows(path: Path, header: list[str]) -> list[dict]:
    text = path.read_text(encoding="utf-8-sig")
    rows = list(csv.reader(io.StringIO(text)))
    rows = [r for r in rows if any(c.strip() for c in r)]
    if not rows or [c.strip() for c in rows[0]] != header:
        raise AdapterError(f"{path.name}: header {rows[0] if rows else None} is not {header}")
    out = []
    for r in rows[1:]:
        if len(r) != len(header):
            raise AdapterError(f"{path.name}: row {r} has {len(r)} fields")
        out.append(dict(zip(header, (c.strip() for c in r))))
    return out


def read_video_csv(path: Path, case: str) -> dict:
    rows = read_csv_rows(path, VIDEO_HEADER)
    if len(rows) != 1 or f"case_{rows[0]['caseId']}" != case:
        raise AdapterError(f"{path.name}: expected one row for {case}, got {[r['caseId'] for r in rows]}")
    fps = float(rows[0]["fps"])
    if not 1.0 <= fps <= 240.0:
        raise AdapterError(f"{path.name}: fps {fps}")
    return {**rows[0], "fps": fps}


def read_phases(path: Path, case: str, fps: float, max_diff: float) -> list[dict]:
    """[{comment, frame, endFrame, sec, endSec}] of one case; sec and endSec must equal frame / fps within max_diff s.
    A zero-length row (frame == endFrame; one in the release) is kept: it is never sampled but blocks its neighbours'
    boundary seconds like any other row."""
    out = []
    for r in read_csv_rows(path, PHASE_HEADER):
        if f"case_{r['caseId']}" != case:
            raise AdapterError(f"{path.name}: row of case {r['caseId']} in {case}")
        f0, f1, s0, s1 = int(r["frame"]), int(r["endFrame"]), float(r["sec"]), float(r["endSec"])
        if not (0 <= f0 <= f1 and 0 <= s0 <= s1):
            raise AdapterError(f"{path.name}: negative or reversed interval {r}")
        if abs(f0 / fps - s0) > max_diff or abs(f1 / fps - s1) > max_diff:
            raise AdapterError(f"{path.name}: sec / endSec differ from frame / fps ({fps}) by more than {max_diff} s: {r}")
        out.append({"comment": r["comment"], "frame": f0, "endFrame": f1, "sec": s0, "endSec": s1})
    if not out:
        raise AdapterError(f"{path.name}: no phase rows")
    return out


def check_strings(counts: Counter, label_values: dict) -> None:
    """Every phase string must be a label_values key; anything else stops the run before any frame is decoded."""
    unknown = sorted(set(counts) - set(label_values))
    if unknown:
        raise AdapterError("phase strings outside label_values (review before use): "
                           + ", ".join(f"{u!r} x{counts[u]}" for u in unknown))


def whole_second_strides(strides: dict, sampled: list[str]) -> dict[str, int]:
    strides = dict(strides or {})
    unknown = sorted(set(strides) - set(sampled))
    missing = [n for n in sampled if n not in strides]
    if unknown or missing:
        raise AdapterError(f"phase_stride_s: unknown classes {unknown}, classes without a stride {missing}")
    for k, v in strides.items():
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise AdapterError(f"phase_stride_s[{k!r}] = {v!r}: strides are whole seconds >= 1")
    return strides


def pick_seconds(intervals: list[tuple[float, float, str | None]], duration: float, strides: dict[str, int],
                 margin: float, stats: Counter) -> list[tuple[int, str]]:
    """[(second, native)] for whole seconds s < duration inside an interval of one native with at least `margin` s to its
    ends, no interval of another native within margin of s, and s % strides[native] == 0. An interval whose native is None
    (a registry label with use: false) is never sampled but still blocks its neighbours' boundary seconds."""
    out = []
    for s in range(int(math.ceil(duration)) if duration > 0 else 0):
        near = [(a, b, n) for a, b, n in intervals if a - margin <= s <= b + margin]
        if not near:
            continue                                         # outside every phase (idle): never sampled
        natives = {n for _, _, n in near}
        if len(natives) > 1:
            for n in sorted(natives, key=str):
                if n is not None:
                    stats[f"skip:near_phase_boundary:{n}"] += 1
            continue
        native = natives.pop()
        if native is None:
            continue
        if not any(a + margin <= s <= b - margin for a, b, _ in near):
            stats[f"skip:near_phase_boundary:{native}"] += 1
            continue
        if s % strides[native]:
            continue
        out.append((s, native))
    return out


def process_job(job: dict) -> tuple[list[dict], dict]:
    """One video -> ([{second, image, labels, size}], stats). Pure function of the job."""
    stats: Counter = Counter()
    video = Path(job["video"])
    info = probe_video(video)
    stats[f"video:{info['width']}x{info['height']}:{float(info['rate'] or 0):g}fps"] += 1
    dur = float(info["duration"])
    end = max(b for _, b, _ in job["intervals"])
    if end > dur + float(job["max_time_diff_s"]):
        stats["skip:phases_past_video_end"] += 1
        return [], dict(stats)
    picks = pick_seconds([tuple(iv) for iv in job["intervals"]], dur, job["strides"], float(job["margin_s"]), stats)
    out_dir = Path(job["frames_dir"]) / job["id"]
    frames = {s: out_dir / f"{job['id']}_s{s:05d}.jpg" for s, _ in picks}
    extract_frames(video, frames, 0, int(job["quality"]), int(job["threads"]), stats)
    dropped = uninformative_frames(frames, job["content_filter"])
    out, size = [], None
    for s, lab in picks:
        path = frames[s]
        if not path.exists():
            stats["skip:frame_not_decoded"] += 1
            continue
        if s in dropped:
            stats[f"skip:out_of_view_or_blank:{lab}"] += 1
            continue
        if size is None:
            with Image.open(path) as im:
                size = list(im.size)
        out.append({"second": s, "image": str(path), "labels": [lab], "size": size})
    stats["frames_sampled"] += len(picks)
    return out, dict(stats)


def _run(jobs: list[dict], workers: int):
    """(job, process_job(job)) in job order; at most 2 x workers jobs in flight, the rest cancelled on early exit."""
    if workers <= 1:
        for job in jobs:
            yield job, process_job(job)
        return
    ex = ProcessPoolExecutor(max_workers=workers, mp_context=mp_context())
    try:
        it = iter(jobs)
        pending = deque((job, ex.submit(process_job, job)) for job in itertools.islice(it, 2 * workers))
        while pending:
            job, fut = pending.popleft()
            res = fut.result()
            nxt = next(it, None)
            if nxt is not None:
                pending.append((nxt, ex.submit(process_job, nxt)))
            yield job, res
    finally:
        ex.shutdown(wait=True, cancel_futures=True)


def phase_records(ctx: Context, manifest: dict[str, dict], natives: set[str]) -> Iterator[dict]:
    a = ctx.args
    root = ctx.raw / a.get("phase_root", PHASE_ROOT)
    check_complete(ctx, manifest, root.relative_to(ctx.raw).as_posix())
    cases = case_list(a, "phase_cases")
    unused = {lab["native"] for lab in ctx.entry["labels"] if lab.get("use") is False}
    lv = check_label_values(a.get("label_values"), natives)
    lv = {k: (None if v in unused else v) for k, v in lv.items()}
    sampled = sorted({v for v in lv.values() if v is not None})
    strides = whole_second_strides(a.get("phase_stride_s"), sampled)
    cfg = a.get("content_filter") or {}
    if cfg and set(cfg) != {"min_lit", "min_edge"}:
        raise AdapterError(f"content_filter needs min_lit and min_edge; got {sorted(cfg)}")
    max_diff = float(a.get("max_time_diff_s", 0.05))
    found = sorted(p.name for p in (root / "videos").iterdir()) if (root / "videos").is_dir() else []
    if found != [f"{c}.mp4" for c in cases]:
        raise AdapterError(f"phase videos differ from phase_cases: {found[:3]}... ({len(found)} files)")
    tables, counts = {}, Counter()
    for case in cases:                       # every table is read and checked before any frame is decoded
        d = root / "annotations" / case
        vcsv, pcsv = d / f"{case}_video.csv", d / f"{case}_annotations_phases.csv"
        for p in (vcsv, pcsv, root / "videos" / f"{case}.mp4"):
            check_file(ctx, p, manifest)
        fps = read_video_csv(vcsv, case)["fps"]
        rows = read_phases(pcsv, case, fps, max_diff)
        counts.update(r["comment"] for r in rows)
        tables[case] = rows
    check_strings(counts, lv)
    base = {"strides": strides, "margin_s": float(a.get("boundary_margin_s", 0.5)), "max_time_diff_s": max_diff,
            "quality": int(a.get("jpeg_quality", 95)), "threads": int(a.get("decode_threads", 2)),
            "content_filter": cfg, "frames_dir": str(ctx.raw / "_derived" / "frames")}
    jobs = []
    for case in cases:
        ivs = [[r["sec"], r["endSec"], lv[r["comment"]]] for r in tables[case]]
        ctx.stats["phase_rows_not_sampled"] += sum(iv[2] is None for iv in ivs)
        jobs.append({**base, "id": case, "video": str(root / "videos" / f"{case}.mp4"), "intervals": ivs})
    workers = max(1, min(MAX_WORKERS, int(a.get("workers", 4))))
    for job, (results, st) in _run(jobs, workers):
        ctx.stats.update(st)
        ctx.stats["videos"] += 1
        split = side(ctx, job["id"])
        rel_video = Path(job["video"]).relative_to(ctx.raw).as_posix()
        for r in results:
            rec = ctx.record(Path(r["image"]), f"{rel_video}#s{r['second']:05d}", "train", labels=r["labels"],
                             size=r["size"], group_override=job["id"])
            rec["split"] = split
            yield rec


# ---- entry point ------------------------------------------------------------------------------------------------------
def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    mode = a.get("mode")
    if mode not in MODES:
        raise AdapterError(f"unknown mode {mode!r} ({' or '.join(MODES)})")
    assert_not_quarantined(ctx.raw)
    if not ctx.usable("train"):                 # no official split: every file is 'train' (registry split.use)
        return
    manifest = load_manifest(a)
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    if mode == "seg":
        yield from seg_records(ctx, manifest, natives)
    else:
        yield from phase_records(ctx, manifest, natives)
