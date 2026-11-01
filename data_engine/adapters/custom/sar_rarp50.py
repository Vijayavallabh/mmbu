"""SAR-RARP50 adapter (download_group sar_rarp50): one module for sar_rarp50_actions (adapter_args.mode 'actions':
frame-level surgical action classification) and sar_rarp50_instrumentation (mode 'instrumentation': instrument and
object class maps -> grounded_mask and grounded_box). Both modes share the folder guard, the operation groups, the frame
cache and the worker pool.

Layout (verified 2026-10-18) under <raw> = /home/prachh/work/mmbu/raw/sar_rarp50: the 44 train-set zips, each extracted
into its own folder video_01 ... video_40, with operations 11, 15, 17 and 29 split into video_NN_1 and video_NN_2
(_downloads/README.md holds the record's README). Every folder holds exactly:
  video_left.avi         MPEG-4 Part 2, 1920 x 1080 yuv420p, constant 60 fps, time base 1/60 (pts = frame index, checked
                         by a full decode of video_04: I-frame every 12 frames, no B-frames; all 44 streams start at pts
                         0 with consecutive pts); 6,047-42,356 frames. The masks match the frame of the same index: the
                         correlation of each instrument mask with the greyness of frames f-6 ... f+6 peaks at f on all 8
                         videos tested (2026-10-19).
  action_discrete.txt    no header; '<9-digit frame>,<action id>' for frames 0, 6, 12, ... (10 Hz); ids 0-7 only in all
                         44 files (130,232 rows). 0-based like the Synapse table and paper Table 1 (G0-G7); the README's
                         1-8 numbering is off by one: the files run 0 -> 1 -> 2 -> 3 -> 4 -> 2 -> 3 -> 4 ..., i.e.
                         other, picking-up, then positioning / pushing / pulling cycles, mostly followed by 5-7, and
                         ids 0-4 and 7 occur in every file while 5 (tying a knot) occurs in 6.
  action_continuous.txt  '<start>,<end>,<id>' segments, contiguous from frame 0 to the last frame. A discrete row takes
                         the next segment's id when that segment starts 1-5 frames after the row (1,443 rows); otherwise
                         both files agree.
  segmentation/          <9-digit frame>.png for frames 0, 60, 120, ... (1 Hz) up to the last discrete row: 13,043
                         masks, 1920 x 1080 RGB PNGs with R = G = B = class value 0-9 (checked on all of them; value 0 =
                         background). 184 masks are all background. Class coverage on disk (shaft 12.6%, wrist 3.5%,
                         clasper 2.1%, thread 1.1%, suction tool 0.51%, needle 0.46%, catheter 0.23%, needle holder and
                         clamps 0.18%) has the same order as paper Table 2, which confirms the README value table.

Splits and guard: every folder is official train (the test set, operations 41-50, is a separate record that was never
downloaded). A folder whose operation number exceeds max_operation is 'test': ctx.usable() rejects it before any of its
files is opened. Folders that do not match video_NN[_1|_2] are counted and ignored.

Groups and holdout: group = 'video_NN', the operation (group_from on the relpath 'video_NN[_k]/video_left.avi#fFFFFFF'),
so both parts of a split operation share one group, as the README asks ('treated as one'). One operation = one patient.
core's group hash is keyed by the download group, so both entries hold out the same operations.

Frames are sampled at whole seconds s (frame 60*s), so every sampled frame also has a mask. Each video is decoded once
with PyAV, sequentially up to its last needed frame, and the needed frames are written as JPEG q95 (4:4:4) to
<raw>/_derived/frames/<folder>/<folder>_fFFFFFF.jpg by atomic rename; both entries share these files.

Mode 'actions': labels come from action_discrete.txt (label_values maps the ids to the registry natives). A run is a
maximal block of consecutive rows with one id; a row frame f is sampled when
  - f % (60 * action_stride_s[label]) == 0 (per-class strides in whole seconds bound near-identical frames), and
  - f lies at least boundary_margin_s from both ends of its run, where they are action changes (the video's first and
    last rows are not boundaries), because labels are least precise next to a transition;
and kept only when the action_continuous.txt segment containing f carries the same id (skip:discrete_continuous_disagree
otherwise; never seen with the margin). Content filter (content_filter): a frame whose instrument mask labels any value
with >= annotated_min_px pixels shows the surgical field by construction and is kept. A frame without one (all-background
mask, or only tiny regions) must pass an image test, measured at 1/4 resolution on the cached JPEG:
  - lit pixels: max channel > 30 (excludes the black optics border and dark frames);
  - red / blue: fraction of lit pixels with R - B > 20 / B - R > 10;
  - edge: mean absolute horizontal plus vertical difference of the grey central crop (middle half of each axis).
It is dropped (skip:out_of_body_or_blank:<label>) when red < min_red, blue > max_blue or edge < min_edge. Of the 184
all-background 1 Hz frames (all decoded and reviewed, 2026-10-18 and 2026-10-19) the test drops 104, all out-of-body or
blank (drapes, port seals, the trocar interior, a fogged, dark or blood-covered lens): 103 inside 'Other' segments and
one inside a Positioning segment (video_07 90 s, a blood-blurred view). The 80 it keeps are in-body views of tissue
without instruments, except a few trocar-interior views (video_18 133/479/483/484 s, video_38 33 s), labelled 'Other'
like their segment. Annotated frames reach red 0.25 and edge 2.1 (an instrument shaft filling the view, a blood-filled
field), which is why the image test only runs on frames without annotation. On disk, the frames without a region
>= annotated_min_px are exactly the 184 all-background ones (no mask holds only tiny regions). A few of them show
instruments the annotators skipped (video_02 63-65 s, video_06 45 s, video_11_1 21 s, video_18 485 s); they pass the
image test and keep their action label.

Mode 'instrumentation': one record per mask frame chosen as follows. A class is present when it has >= min_area pixels
(mask_values maps the pixel values to natives; a value outside mask_values and 0 counts as unknown_label and skips the
frame). Frames without a present class are skipped (skip:empty_mask, skip:no_class_above_min_area). Second s is kept
when s % class_stride_s[c] == 0 for at least one present class c, so rare classes keep more of their frames. The record's
label map, written once to <raw>/_derived/masks_a<min_area>/<folder>/<folder>_fFFFFFF.png (8-bit, original class values,
pixels of classes below min_area set to 0; a cached map that no longer matches is rewritten), has mask_values /
mask_labels = the present classes. Boxes: per present
class, the box of its largest 8-connected component (thread and occluded parts fragment; two instruments give two
comparable components, of which one box is enough for grounded_box), kept when the component has >= box_min_area pixels
and the class holds >= box_min_purity of the labelled pixels inside the box (a thin thread or needle box is otherwise
dominated by the shaft, wrist or clasper it crosses, which makes 'what is in the box' ambiguous). count is None:
connected components of a semantic map are not instance counts. No content filter is needed: every record has a present
class, which the actions filter above already treats as an in-body view.
Area thresholds (min_area = box_min_area = 2,000 px, about 0.1% of the frame, the relative size cholecseg8k uses for
derived boxes): the harness stores frames at <= 512 px on the long side (512 x 288, area factor 0.071), where a 2,000 px
region keeps about 140 px2 (12 x 12 px). Regions of 400-1,000 px (clamp, needle and catheter fragments) shrink to 5-8 px
boxes there, too small to show what they contain (contact-sheet review 2026-10-18).

Folders are processed by a process pool (adapter_args.workers, capped at 12: the node is shared; decode_threads PyAV
threads each; forked, or started from a forkserver when the caller runs other threads) and records are yielded in
folder and frame order.
"""
from __future__ import annotations

import bisect
import itertools
import multiprocessing
import os
import re
import threading
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context, image_size
from data_engine.guard import assert_not_quarantined

FPS = 60
DISCRETE_STEP = 6                  # action_discrete.txt rows: every 6th frame (10 Hz)
MASK_STEP = 60                     # segmentation/: every 60th frame (1 Hz)
MAX_WORKERS = 12
MODES = ("actions", "instrumentation")
FOLDER = re.compile(r"^video_(?P<op>\d{2})(?:_(?P<part>[12]))?$")
EIGHT = np.ones((3, 3), dtype=bool)


# ---- folders, splits, groups ------------------------------------------------------------------------------------------
def parse_folder(name: str) -> tuple[int, int | None] | None:
    """'video_11_2' -> (11, 2); 'video_04' -> (4, None); anything else -> None."""
    m = FOLDER.match(name)
    if not m:
        return None
    return int(m.group("op")), (int(m.group("part")) if m.group("part") else None)


def operation_id(op: int) -> str:
    return f"video_{op:02d}"


def folder_split(op: int, max_operation: int) -> str:
    """Every downloaded folder is official train; an operation above max_operation would be official test."""
    return "train" if 1 <= op <= max_operation else "test"


def whole_second_strides(strides: dict, natives: list[str], what: str) -> dict[str, int]:
    """{native: stride in whole seconds >= 1} covering every native (frames are sampled at whole seconds only)."""
    strides = strides or {}
    unknown = sorted(set(strides) - set(natives))
    missing = [n for n in natives if n not in strides]
    if unknown or missing:
        raise AdapterError(f"{what}: unknown classes {unknown}, classes without a stride {missing}")
    out = {}
    for k, v in strides.items():
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise AdapterError(f"{what}[{k!r}] = {v!r}: strides are whole seconds >= 1")
        out[k] = v
    return out


# ---- action files -----------------------------------------------------------------------------------------------------
def read_discrete(path: Path) -> list[tuple[int, int]]:
    """[(frame, action id)] from action_discrete.txt; frames must be 0, 6, 12, ... without gaps."""
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        f, a = line.split(",")
        rows.append((int(f), int(a)))
    for i, (f, _) in enumerate(rows):
        if f != i * DISCRETE_STEP:
            raise AdapterError(f"{path.parent.name}/{path.name}: row {i} is frame {f}, expected {i * DISCRETE_STEP}")
    return rows


def read_continuous(path: Path) -> list[tuple[int, int, int]]:
    """[(start, end, action id)] from action_continuous.txt; segments must be contiguous from frame 0."""
    segs = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        s, e, a = (int(x) for x in line.split(","))
        expected = segs[-1][1] + 1 if segs else 0
        if s != expected or e < s:
            raise AdapterError(f"{path.parent.name}/{path.name}: segment {s}-{e} does not continue at frame {expected}")
        segs.append((s, e, a))
    return segs


def segment_id(segs: list[tuple[int, int, int]], frame: int) -> int | None:
    """Action id of the continuous segment containing `frame` (None past the last segment)."""
    i = bisect.bisect_right([s for s, _, _ in segs], frame) - 1
    if i < 0 or frame > segs[i][1]:
        return None
    return segs[i][2]


def action_runs(rows: list[tuple[int, int]]) -> list[tuple[int, int, int, list[int]]]:
    """Maximal blocks of consecutive rows with one id: [(first frame, last frame, id, frames)]."""
    runs = []
    for aid, grp in itertools.groupby(rows, key=lambda r: r[1]):
        frames = [f for f, _ in grp]
        runs.append((frames[0], frames[-1], aid, frames))
    return runs


def pick_action_frames(rows: list[tuple[int, int]], labels: dict[int, str], strides: dict[str, int], margin: int,
                       stats: Counter) -> list[tuple[int, int, str]]:
    """[(frame, id, native)]: row frames f with f % (FPS * stride[native]) == 0 that lie >= margin frames from both ends
    of their run, where an end is an action change (the first and last rows of the video are not)."""
    runs = action_runs(rows)
    out = []
    for i, (first, last, aid, frames) in enumerate(runs):
        native = labels.get(aid)
        if native is None:
            stats[f"unknown_label:{aid}"] += len(frames)
            continue
        step = FPS * strides[native]
        for f in frames:
            if f % step:
                continue
            if (i > 0 and f - first < margin) or (i < len(runs) - 1 and last - f < margin):
                stats["skip:near_action_boundary"] += 1
                continue
            out.append((f, aid, native))
    return out


# ---- masks ------------------------------------------------------------------------------------------------------------
def read_label_map(path: Path) -> np.ndarray | None:
    """HxW uint8 class map of a segmentation PNG (L, or RGB with R = G = B); None when the channels differ."""
    with Image.open(path) as im:
        a = np.asarray(im)
    if a.ndim == 2:
        return a.astype(np.uint8)
    if not (np.array_equal(a[..., 0], a[..., 1]) and np.array_equal(a[..., 0], a[..., 2])):
        return None
    return np.ascontiguousarray(a[..., 0]).astype(np.uint8)


def present_classes(counts: np.ndarray, values: dict[int, str], min_area: int) -> list[int]:
    """Pixel values of `values` with >= min_area pixels, ascending."""
    return [v for v in sorted(values) if v < len(counts) and counts[v] >= min_area]


def stride_keeps(second: int, natives: list[str], strides: dict[str, int]) -> bool:
    """True when some present class wants this second (second % its stride == 0)."""
    return any(second % strides[n] == 0 for n in natives)


def largest_component(lm: np.ndarray, value: int) -> tuple[int, tuple[int, int, int, int]]:
    """(area, (x, y, w, h)) of the largest 8-connected component of lm == value; (0, (0, 0, 0, 0)) when absent."""
    m = lm == value
    rows, cols = np.flatnonzero(m.any(axis=1)), np.flatnonzero(m.any(axis=0))
    if not len(rows):
        return 0, (0, 0, 0, 0)
    y0, x0 = int(rows[0]), int(cols[0])
    crop = m[y0:int(rows[-1]) + 1, x0:int(cols[-1]) + 1]
    lab, n = ndimage.label(crop, structure=EIGHT)
    areas = np.bincount(lab.ravel())
    areas[0] = 0
    i = int(areas.argmax())
    ys, xs = ndimage.find_objects(lab)[i - 1]
    return int(areas[i]), (x0 + xs.start, y0 + ys.start, xs.stop - xs.start, ys.stop - ys.start)


def same_label_map(path: Path, lm: np.ndarray) -> bool:
    """True when `path` holds exactly the label map `lm` (a cached derived mask that is still valid)."""
    if not path.exists():
        return False
    with Image.open(path) as im:
        a = np.asarray(im)
    return a.shape == lm.shape and np.array_equal(a, lm)


def box_purity(lm: np.ndarray, value: int, box: tuple[int, int, int, int]) -> float:
    """Share of `value` among the labelled (non-zero) pixels inside box."""
    x, y, w, h = box
    sub = lm[y:y + h, x:x + w]
    labelled = int(np.count_nonzero(sub))
    return float(np.count_nonzero(sub == value) / labelled) if labelled else 0.0


# ---- frames and content filter ----------------------------------------------------------------------------------------
def _atomic_save(img: Image.Image, path: Path, **kw) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp{path.suffix}")
    img.save(tmp, **kw)
    os.replace(tmp, path)


def extract_frames(video: Path, wanted: dict[int, Path], quality: int, threads: int, stats: Counter) -> None:
    """Decode `video` from frame 0 and write each wanted frame index that has no JPEG yet (atomic rename)."""
    todo = {f: p for f, p in wanted.items() if not p.exists()}
    if not todo:
        return
    import av
    last = max(todo)
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        if stream.average_rate != FPS:
            raise AdapterError(f"{video.parent.name}/{video.name}: {stream.average_rate} fps, expected {FPS}")
        stream.codec_context.thread_type = "AUTO"
        stream.codec_context.thread_count = max(1, int(threads))
        for frame in container.decode(stream):
            if frame.pts is None:
                raise AdapterError(f"{video.parent.name}/{video.name}: frame without pts")
            idx = round(float(frame.pts * stream.time_base) * FPS)
            path = todo.pop(idx, None)
            if path is not None:
                _atomic_save(frame.to_image(), path, format="JPEG", quality=quality, subsampling=0)
                stats["frames_written"] += 1
            if idx >= last:
                break
    stats["frames_not_decoded"] += len(todo)


def frame_content(path: Path) -> dict[str, float]:
    """Image-test measures of one frame at 1/4 resolution (see the module docstring)."""
    with Image.open(path) as im:
        rgb = im.convert("RGB")
    a = np.asarray(rgb.reduce(4), dtype=np.float32)
    grey = np.asarray(rgb.convert("L").reduce(4), dtype=np.float32)
    lit = a.max(axis=2) > 30
    n = max(int(lit.sum()), 1)
    red = float(((a[..., 0] - a[..., 2] > 20) & lit).sum() / n)
    blue = float(((a[..., 2] - a[..., 0] > 10) & lit).sum() / n)
    h, w = grey.shape
    c = grey[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
    edge = float(np.abs(np.diff(c, axis=1)).mean() + np.abs(np.diff(c, axis=0)).mean())
    return {"red": red, "blue": blue, "edge": edge}


def fails_image_test(m: dict[str, float], cfg: dict) -> bool:
    return m["red"] < cfg["min_red"] or m["blue"] > cfg["max_blue"] or m["edge"] < cfg["min_edge"]


def annotated(mask: Path, min_px: int) -> bool:
    """True when the frame's instrument mask has a non-zero value with >= min_px pixels."""
    if not mask.exists():
        return False
    lm = read_label_map(mask)
    if lm is None:
        return False
    counts = np.bincount(lm.ravel(), minlength=256)
    return bool((counts[1:] >= min_px).any())


# ---- per-folder worker ------------------------------------------------------------------------------------------------
def _frame_path(job: dict, f: int) -> Path:
    return Path(job["frames_dir"]) / job["name"] / f"{job['name']}_f{f:06d}.jpg"


def _mask_path(job: dict, f: int) -> Path:
    return Path(job["folder"]) / "segmentation" / f"{f:09d}.png"


def process_folder(job: dict) -> tuple[list[dict], dict]:
    """One video folder -> ([per-frame result], stats). Pure function of the job (runs in a worker process)."""
    stats: Counter = Counter()
    if job["mode"] == "actions":
        res = _actions(job, stats)
    else:
        res = _instrumentation(job, stats)
    return res, dict(stats)


def _actions(job: dict, stats: Counter) -> list[dict]:
    folder = Path(job["folder"])
    labels = {int(k): v for k, v in job["labels"].items()}
    rows = read_discrete(folder / "action_discrete.txt")
    segs = read_continuous(folder / "action_continuous.txt")
    stats["discrete_rows"] += len(rows)
    picks = []
    for f, aid, native in pick_action_frames(rows, labels, job["strides"], job["margin"], stats):
        if segment_id(segs, f) != aid:
            stats["skip:discrete_continuous_disagree"] += 1
            continue
        picks.append((f, native))
    frames = {f: _frame_path(job, f) for f, _ in picks}
    extract_frames(folder / "video_left.avi", frames, job["quality"], job["threads"], stats)
    cfg = job["content_filter"]
    out = []
    for f, native in picks:
        path = frames[f]
        if not path.exists():
            stats["skip:frame_not_decoded"] += 1
            continue
        if cfg and not annotated(_mask_path(job, f), int(cfg["annotated_min_px"])):
            stats["image_test_frames"] += 1
            if fails_image_test(frame_content(path), cfg):
                stats[f"skip:out_of_body_or_blank:{native}"] += 1
                continue
        out.append({"frame": f, "image": str(path), "labels": [native]})
    return out


def _instrumentation(job: dict, stats: Counter) -> list[dict]:
    folder = Path(job["folder"])
    values = {int(k): v for k, v in job["labels"].items()}
    strides, min_area = job["strides"], int(job["min_area"])
    masks_dir = Path(job["masks_dir"]) / job["name"]
    out = []
    for mpath in sorted((folder / "segmentation").glob("*.png")):
        if not re.fullmatch(r"\d{9}", mpath.stem):
            stats["skip:unparsed_mask_name"] += 1
            continue
        f = int(mpath.stem)
        if f % MASK_STEP:
            stats["skip:mask_off_second"] += 1
            continue
        stats["masks_read"] += 1
        lm = read_label_map(mpath)
        if lm is None:
            stats["skip:mask_channels_differ"] += 1
            continue
        counts = np.bincount(lm.ravel(), minlength=256)
        unknown = [v for v in np.flatnonzero(counts) if v and int(v) not in values]
        if unknown:
            for v in unknown:
                stats[f"unknown_label:mask_value_{int(v)}"] += 1
            continue
        present = present_classes(counts, values, min_area)
        for v in values:
            if 0 < counts[v] < min_area:
                stats[f"below_min_area:{values[v]}"] += 1
        if not present:
            stats["skip:empty_mask" if not counts[1:].any() else "skip:no_class_above_min_area"] += 1
            continue
        natives = [values[v] for v in present]
        if not stride_keeps(f // FPS, natives, strides):
            stats["skip:stride"] += 1
            continue
        keep = np.isin(lm, present)
        if not keep.all():
            lm = np.where(keep, lm, 0).astype(np.uint8)
        dpath = masks_dir / f"{job['name']}_f{f:06d}.png"
        if not same_label_map(dpath, lm):       # written once; rewritten if a cached map no longer matches
            _atomic_save(Image.fromarray(lm), dpath, format="PNG")
            stats["masks_written"] += 1
        boxes, box_labels = [], []
        for v in present:
            area, box = largest_component(lm, v)
            if area < int(job["box_min_area"]):
                stats[f"box_skip:small:{values[v]}"] += 1
                continue
            if box_purity(lm, v, box) < float(job["box_min_purity"]):
                stats[f"box_skip:impure:{values[v]}"] += 1
                continue
            boxes.append([float(t) for t in box])
            box_labels.append(values[v])
        out.append({"frame": f, "mask": str(dpath), "mask_values": {str(v): values[v] for v in present},
                    "labels": sorted(set(natives)), "boxes": boxes, "box_labels": box_labels,
                    "mask_size": [int(lm.shape[1]), int(lm.shape[0])],
                    "mask_source": mpath.relative_to(folder.parent).as_posix()})
    frames = {r["frame"]: _frame_path(job, r["frame"]) for r in out}
    extract_frames(folder / "video_left.avi", frames, job["quality"], job["threads"], stats)
    kept = []
    for r in out:
        path = frames[r["frame"]]
        if not path.exists():
            stats["skip:frame_not_decoded"] += 1
            continue
        if list(image_size(path)) != r["mask_size"]:
            stats["skip:mask_size_mismatch"] += 1
            continue
        r["image"] = str(path)
        kept.append(r)
    return kept


def mp_context():
    """'fork' while this process runs a single Python thread (cheap, and it works whatever __main__ is, e.g. a script
    piped to stdin, which forkserver children cannot re-import); 'forkserver' when other threads run (compact feeds these
    records to its own process pool), because a child forked from a multi-threaded process can deadlock on a lock that
    another thread held at fork time."""
    return multiprocessing.get_context("fork" if threading.active_count() == 1 else "forkserver")


def _run(jobs: list[dict], workers: int):
    """(job, process_folder(job)) in job order; at most 2 x workers folders in flight, the rest cancelled on early exit."""
    if workers <= 1:
        for job in jobs:
            yield job, process_folder(job)
        return
    ex = ProcessPoolExecutor(max_workers=workers, mp_context=mp_context())
    try:
        it = iter(jobs)
        pending = deque((job, ex.submit(process_folder, job)) for job in itertools.islice(it, 2 * workers))
        while pending:
            job, fut = pending.popleft()
            res = fut.result()
            nxt = next(it, None)
            if nxt is not None:
                pending.append((nxt, ex.submit(process_folder, nxt)))
            yield job, res
    finally:
        ex.shutdown(wait=True, cancel_futures=True)


# ---- entry point ------------------------------------------------------------------------------------------------------
def _job_args(ctx: Context, mode: str) -> dict:
    a = ctx.args
    natives = [lab["native"] for lab in ctx.entry["labels"]]
    key = "label_values" if mode == "actions" else "mask_values"
    labels = {str(k): v for k, v in (a.get(key) or {}).items() if v is not None}
    if not labels or set(labels.values()) - set(natives):
        raise AdapterError(f"{key} must map ids to registry natives; not natives: {sorted(set(labels.values()) - set(natives))}")
    for k in labels:
        if not k.isdigit() or not 0 <= int(k) <= 255:
            raise AdapterError(f"{key}: key {k!r} is not a pixel value / action id")
    if mode == "instrumentation" and "0" in labels:
        raise AdapterError("mask_values: value 0 is background and cannot be a class")
    common = {"mode": mode, "labels": labels, "quality": int(a.get("jpeg_quality", 95)),
              "threads": int(a.get("decode_threads", 2)), "frames_dir": str(ctx.raw / "_derived" / "frames")}
    if mode == "actions":
        cfg = a.get("content_filter") or {}
        if cfg and set(cfg) != {"annotated_min_px", "min_red", "max_blue", "min_edge"}:
            raise AdapterError(f"content_filter needs annotated_min_px, min_red, max_blue, min_edge; got {sorted(cfg)}")
        margin = float(a.get("boundary_margin_s", 0.5))
        return {**common, "strides": whole_second_strides(a.get("action_stride_s"), sorted(set(labels.values())),
                                                          "action_stride_s"),
                "margin": int(round(margin * FPS)), "content_filter": cfg}
    min_area = int(a.get("min_area", 2000))
    return {**common, "strides": whole_second_strides(a.get("class_stride_s"), sorted(set(labels.values())),
                                                      "class_stride_s"),
            "min_area": min_area, "box_min_area": int(a.get("box_min_area", 2000)),
            "box_min_purity": float(a.get("box_min_purity", 0.5)),
            "masks_dir": str(ctx.raw / "_derived" / f"masks_a{min_area}")}


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    mode = a.get("mode")
    if mode not in MODES:
        raise AdapterError(f"unknown mode {mode!r} ({' or '.join(MODES)})")
    assert_not_quarantined(ctx.raw)
    max_op = int(a.get("max_operation", 40))
    base = _job_args(ctx, mode)
    need = ["video_left.avi"] + (["action_discrete.txt", "action_continuous.txt"] if mode == "actions" else []) + \
        ["segmentation"]
    jobs = []
    for d in sorted(p for p in ctx.raw.iterdir() if p.name.startswith("video_")):
        parsed = parse_folder(d.name) if d.is_dir() else None
        if parsed is None:
            ctx.stats[f"skip:unexpected_folder:{d.name}"] += 1
            continue
        op, _part = parsed
        split = folder_split(op, max_op)        # from the folder name alone
        if not ctx.usable(split):               # an official test operation: none of its files is opened
            continue
        assert_not_quarantined(d)
        if d.resolve().parent != ctx.raw.resolve():
            raise AdapterError(f"{d} resolves outside {ctx.raw}")
        if not all((d / n).exists() for n in need):
            ctx.stats["skip:folder_missing_files"] += 1
            continue
        jobs.append({**base, "folder": str(d), "name": d.name, "operation": operation_id(op), "split": split})
    workers = max(1, min(MAX_WORKERS, int(a.get("workers", MAX_WORKERS))))
    for job, (results, st) in _run(jobs, workers):
        ctx.stats.update(st)
        ctx.stats["folders"] += 1
        for r in results:
            rel = f"{job['name']}/video_left.avi#f{r['frame']:06d}"
            path = Path(r["image"])
            if mode == "actions":
                rec = ctx.record(path, rel, job["split"], labels=r["labels"], size=list(image_size(path)))
            else:
                rec = ctx.record(path, rel, job["split"], labels=r["labels"], boxes=r["boxes"],
                                 box_labels=r["box_labels"], mask=r["mask"], mask_values=r["mask_values"],
                                 mask_labels=r["labels"], count=None, size=r["mask_size"])
                rec["mask_source"] = r["mask_source"]
            if rec["group"] != job["operation"]:
                raise AdapterError(f"group_from gave {rec['group']!r} for {rel!r}, expected {job['operation']!r}")
            yield rec
