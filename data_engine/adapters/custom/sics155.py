"""SICS-155 adapter (download_group sics155): sics155_phase (adapter_args.mode 'phase', the only mode). The per-frame
phase strings of train/groundTruth/<ID>.txt label frames decoded from train/videos/<ID>.mp4 (one label per frame,
ungrounded classification).

Layout (verified 2026-11-01) under <raw> = /home/prachh/work/mmbu/raw/sics155. SICS_155_train.zip (9,154,563,280 bytes,
md5 as in the registry, checked by data_engine.download) was extracted whole and deleted; it held only train/:
  _downloads/mapping.txt       19 '<index> <name>' lines, '0 background' to '18 tunnel_suture' (md5
                               8d337f55763c77d054dd90e7e1d18524 = adapter_args.mapping_md5, checked on every run).
  train/videos/<ID>.mp4        exactly the 100 IDs of adapter_args.train_videos (27 BL_, 44 BN_, 29 SD_). H.264 960 x 540,
                               constant 15 fps: time base 1/15360, pts step 1,024 (one frame), first pts 0 (full decodes of
                               BN_0065, BL_0172 and SD_0321); sample aspect ratio 1:1 (30 videos) or unset (70), i.e. square
                               pixels. 4,517-26,988 frames (301-1,799 s, mean 808 s; 1,211,389 frames, 22.4 h in all).
  train/groundTruth/<ID>.txt   one phase string per line, one line per frame: 58 files have as many lines as their video has
                               frames, 42 one line fewer (1,211,347 lines). Line i is frame i, at time i / 15 s (gt_fps 15;
                               lines / stream duration = 0.9998-1.0000 x 15). None of read_phase_file's special cases
                               (header line, single-line file, trailing empty line) occurs. All strings are mapping.txt
                               strings; 'background' is 12.6% of the lines. Phase changes fall on whole seconds (the
                               annotation tables have mm:ss resolution).
  train/train_annotations.csv  per-video interval table (mm:ss start/stop columns per phase, including SR_bridle_suture and
                               conjunctival_cautery, which mapping.txt lacks, plus Date_recording, Annotator, Hospital,
                               Remarks, Duration_category). Never read here: the organizers recommend the per-frame txt.
Burned-in overlay: rows 4-43 hold the hospital logo box (x ~20-105), a horizontal scale and the theatre name and date/time
(rows ~4-26). The text is box-filtered in 99 videos but legible in BN_0065. crop_top_px (44) removes the whole band
from every frame. Nothing static at the bottom; a faint vertical scale on the left border stays.

Splits and guards: the archive held only the official training split (the validation and test zips are not download refs).
A file's split comes from its path alone, before it is opened: <folder>/videos/<ID>.mp4 is 'train' only when <folder> is
train and <ID> is in adapter_args.train_videos; a listed validation (val_videos) or test (test_videos_known) ID, or a
val/ or test/ folder, gives that split, and anything else is 'unknown'. split.use is [train], so ctx.usable() rejects
everything else and those files are never opened. IDs must match (BL|BN|SD)_dddd and sit in one list only.

Labels: label_values maps every mapping.txt string to a registry native, or to null ('background', never sampled). It
must cover exactly the 19 strings. A registry label with use: false is never sampled either. label_values_check: before
any frame is sampled, every line of every usable groundTruth file must be a mapping.txt string; anything else (e.g. the
protocol's 'conjunctival_cautery') raises for review.

Sampling: whole seconds s < min(stream duration, lines / gt_fps). Second s takes the string of line floor(s * gt_fps)
and is sampled when s % phase_stride_s[native] == 0 and every line within boundary_margin_s of s carries the same string
(the file's first and last lines are no transitions). With whole-second phase changes and a 1 s margin, this drops the
first and the last second of every phase segment. A video whose lines / stream duration is more than max_rate_diff away
from gt_fps is skipped (none is). The frame nearest to time s, minus its top crop_top_px rows, is written once as JPEG
q95 4:4:4 to <raw>/_derived/frames_crop<N>/<ID>/<ID>_sSSSSS.jpg (atomic rename; a new crop never reuses old frames).
Content filter (content_filter, label-independent, measured at half resolution): a frame is dropped
(skip:out_of_view_or_blank:<native>) when its lit fraction (max channel > 40) is below min_lit or its central-crop edge
strength is below min_edge. See the registry adapter_args.content_review for the calibration.

Groups and holdout: group = the video ID, one surgery on one eye of one patient (group_from regex on the relpath
'train/videos/<ID>.mp4#sSSSSS'). The train/holdout side is core's group hash under holdout_namespace (sics155, the
download group), the key a future SICS-105 or Sankara-MSICS entry must share.

Videos are processed by a process pool (adapter_args.workers, at most 6 on the shared node; decode_threads PyAV threads
each), and records are yielded in sorted video order.
"""
from __future__ import annotations

import bisect
import hashlib
import itertools
import math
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

from data_engine.adapters.core import AdapterError, Context
from data_engine.guard import assert_not_quarantined

MODES = ("phase",)
MAX_WORKERS = 6
MAPPING = "_downloads/mapping.txt"
VIDEO_ID = re.compile(r"^(?:BL|BN|SD)_\d{4}$")
SPLIT_DIRS = {"train": "train", "val": "val", "test": "test"}
HEADER = "Frame level recognition"


# ---- official split (archive folder + ID lists) -----------------------------------------------------------------------
def listed_splits(a: dict) -> dict[str, str]:
    """{video ID: 'train' | 'val' | 'test'} from adapter_args train_videos / val_videos / test_videos_known. Raises on a
    malformed ID, an ID in two lists or an empty train list."""
    out: dict[str, str] = {}
    for split, key in (("train", "train_videos"), ("val", "val_videos"), ("test", "test_videos_known")):
        for v in a.get(key) or []:
            v = str(v)
            if not VIDEO_ID.match(v):
                raise AdapterError(f"{key}: {v!r} is not a SICS-155 video ID")
            if v in out:
                raise AdapterError(f"video {v} is listed as {out[v]} and as {split}")
            out[v] = split
    if not any(s == "train" for s in out.values()):
        raise AdapterError("train_videos is empty")
    return out


def member_split(folder: str, vid: str, splits: dict[str, str]) -> str:
    """Split of <folder>/videos/<vid>.mp4 from the path alone: 'train' only when the archive folder is train/ AND the ID
    is a listed training video; a listed validation / test ID or a val/ / test/ folder gives that split; anything else
    is 'unknown'."""
    listed, by_dir = splits.get(vid), SPLIT_DIRS.get(folder)
    if listed == "train" and by_dir == "train":
        return "train"
    if "test" in (listed, by_dir):
        return "test"
    if "val" in (listed, by_dir):
        return "val"
    return "unknown"


# ---- labels -----------------------------------------------------------------------------------------------------------
def read_mapping(path: Path, md5: str | None = None) -> list[str]:
    """Class strings of mapping.txt ('<index> <name>' lines, indices 0, 1, 2, ...); raises on another md5 or layout."""
    data = path.read_bytes()
    if md5 and hashlib.md5(data).hexdigest() != md5:
        raise AdapterError(f"{path.name}: md5 {hashlib.md5(data).hexdigest()} is not the approved {md5}")
    names: list[str] = []
    for line in data.decode("utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 2 or not parts[0].isdigit() or int(parts[0]) != len(names):
            raise AdapterError(f"{path.name}: unexpected line {line!r}")
        names.append(parts[1])
    if len(set(names)) != len(names):
        raise AdapterError(f"{path.name}: repeated class string")
    return names


def read_phase_file(path: Path, stats: Counter | None = None) -> list[str]:
    """Phase string per frame line of one groundTruth txt, parsed as the organizers' read_phase_file (MedVisBonn/
    SICS155_challenge utils.py; reimplemented from its description, never run): readlines(); a first line containing
    'Frame level recognition' is dropped; a file of one line is split on whitespace; every line is stripped; one
    trailing empty line is dropped. Each case is counted in stats (gt:...)."""
    stats = stats if stats is not None else Counter()
    with open(path, encoding="utf-8") as f:
        lines = f.readlines()
    if lines and HEADER in lines[0]:
        lines = lines[1:]
        stats["gt:header_line_dropped"] += 1
    if len(lines) == 1:
        lines = lines[0].split()
        stats["gt:single_line_split"] += 1
    lines = [ln.strip() for ln in lines]
    if lines and lines[-1] == "":
        lines = lines[:-1]
        stats["gt:trailing_empty_line_dropped"] += 1
    return lines


def check_label_values(label_values: dict, mapping: list[str], natives: set[str]) -> dict[str, str | None]:
    """label_values must map exactly the mapping.txt strings, each to a registry native or to null (dropped)."""
    lv = {str(k): v for k, v in (label_values or {}).items()}
    missing, extra = sorted(set(mapping) - set(lv)), sorted(set(lv) - set(mapping))
    if missing or extra:
        raise AdapterError(f"label_values must cover exactly the mapping.txt strings: missing {missing}, not in it {extra}")
    bad = sorted(v for v in lv.values() if v is not None and v not in natives)
    if bad:
        raise AdapterError(f"label_values map to non-natives {bad}")
    return lv


def check_strings(counts: Counter, mapping: list[str]) -> None:
    """label_values_check: every ground-truth string must be a mapping.txt string; anything else (e.g. the protocol's
    'conjunctival_cautery') stops the run for review before any frame is sampled."""
    unknown = sorted(set(counts) - set(mapping))
    if unknown:
        raise AdapterError("ground-truth strings outside mapping.txt (review before use): "
                           + ", ".join(f"{u!r} x{counts[u]}" for u in unknown))


def whole_second_strides(strides: dict, sampled: list[str], mapped: list[str] | None = None) -> dict[str, int]:
    """{native: stride in whole seconds >= 1}: every sampled native needs one; a key outside `mapped` (default: the
    sampled natives) is an error."""
    strides = dict(strides or {})
    unknown = sorted(set(strides) - set(mapped if mapped is not None else sampled))
    missing = [n for n in sampled if n not in strides]
    if unknown or missing:
        raise AdapterError(f"phase_stride_s: unknown classes {unknown}, classes without a stride {missing}")
    for k, v in strides.items():
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise AdapterError(f"phase_stride_s[{k!r}] = {v!r}: strides are whole seconds >= 1")
    return strides


def change_points(phases: list[str]) -> list[int]:
    """Line indices i > 0 with phases[i] != phases[i - 1]."""
    return [i for i in range(1, len(phases)) if phases[i] != phases[i - 1]]


def pick_seconds(phases: list[str], fps: float, duration: float, label_values: dict, strides: dict[str, int],
                 margin_s: float, stats: Counter) -> list[tuple[int, str]]:
    """[(second, native)] for whole seconds s < min(duration, lines / fps) whose line floor(s * fps) maps to a native
    (null-mapped strings such as 'background' are never sampled), with s % strides[native] == 0 and the same string on
    every line within margin_s of s (the file's first and last lines are no transitions)."""
    n = len(phases)
    changes = change_points(phases)
    margin = max(0, int(round(margin_s * fps)))
    horizon = min(float(duration), n / fps) if fps > 0 else 0.0
    out = []
    for s in range(int(math.ceil(horizon)) if horizon > 0 else 0):
        i = int(math.floor(s * fps + 1e-6))
        if i >= n:
            break
        native = label_values[phases[i]]
        if native is None:
            continue
        if s % strides[native]:
            continue
        k = bisect.bisect_right(changes, i - margin)
        if k < len(changes) and changes[k] <= i + margin:
            stats[f"skip:near_phase_boundary:{native}"] += 1
            continue
        out.append((s, native))
    return out


# ---- frames -----------------------------------------------------------------------------------------------------------
def _atomic_save(img: Image.Image, path: Path, **kw) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp{path.suffix}")
    img.save(tmp, **kw)
    os.replace(tmp, path)


def due_targets(targets: list[float], j: int, t: float, half: float) -> int:
    """Index past the sorted targets that a frame at time t satisfies, starting at j: a target takes the first frame
    whose time is >= target - half (half a frame interval), i.e. the frame nearest to it in a regular stream."""
    while j < len(targets) and t >= targets[j] - half:
        j += 1
    return j


def probe_video(path: Path) -> dict:
    import av
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        cc = s.codec_context
        dur = float(s.duration * s.time_base) if s.duration else float(c.duration or 0) / 1e6
        return {"width": cc.width, "height": cc.height, "sar": cc.sample_aspect_ratio, "duration": dur,
                "rate": float(s.average_rate) if s.average_rate else None, "frames": int(s.frames or 0)}


def extract_frames(video: Path, wanted: dict[int, Path], crop_top: int, quality: int, threads: int,
                   stats: Counter) -> None:
    """Decode `video` from the start and write, for each wanted whole second s without a JPEG yet, the frame nearest to
    time s (stream time from its first pts), minus its top crop_top rows, as JPEG q`quality` 4:4:4 (atomic rename)."""
    todo = {s: p for s, p in wanted.items() if not p.exists()}
    if not todo:
        return
    import av
    secs = sorted(todo)
    targets = [float(s) for s in secs]
    j = 0
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        stream.codec_context.thread_count = max(1, int(threads))
        half = 0.5 / float(stream.average_rate or 30)
        start = stream.start_time or 0
        for frame in container.decode(stream):
            if frame.pts is None:
                raise AdapterError(f"{video.name}: frame without pts")
            k = due_targets(targets, j, float((frame.pts - start) * stream.time_base), half)
            if k > j:
                img = frame.to_image()
                if crop_top:
                    img = img.crop((0, crop_top, img.width, img.height))
                for i in range(j, k):
                    _atomic_save(img, todo.pop(secs[i]), format="JPEG", quality=quality, subsampling=0)
                    stats["frames_written"] += 1
                j = k
            if j >= len(targets):
                break
    stats["frames_not_decoded"] += len(todo)


def frame_measures(path: Path) -> dict[str, float]:
    """{lit, edge} of one frame at half resolution: lit = fraction of pixels whose max channel > 40; edge = mean absolute
    horizontal + vertical grey difference in the central crop (middle half of each axis)."""
    with Image.open(path) as im:
        f = np.asarray(im.convert("RGB").reduce(2)).astype(np.float32)
    grey = f.mean(axis=2)
    h, w = grey.shape
    c = grey[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
    return {"lit": float((f.max(axis=2) > 40).mean()),
            "edge": float(np.abs(np.diff(c, axis=1)).mean() + np.abs(np.diff(c, axis=0)).mean())}


def uninformative_frames(paths: dict[int, Path], cfg: dict) -> set[int]:
    """Seconds whose frame fails the label-independent content filter: lit < min_lit (dark or black) or edge < min_edge
    (blank, washed out or defocused)."""
    if not cfg:
        return set()
    out = set()
    for s, p in sorted(paths.items()):
        if p.exists():
            m = frame_measures(p)
            if m["lit"] < cfg["min_lit"] or m["edge"] < cfg["min_edge"]:
                out.add(s)
    return out


# ---- workers ----------------------------------------------------------------------------------------------------------
def process_job(job: dict) -> tuple[list[dict], dict]:
    """One video -> ([{second, image, labels, size}], stats). Pure function of the job."""
    stats: Counter = Counter()
    return _phase_video(job, stats), dict(stats)


def _phase_video(job: dict, stats: Counter) -> list[dict]:
    video = Path(job["video"])
    phases = read_phase_file(Path(job["gt"]), stats)
    info = probe_video(video)
    stats[f"video:{info['width']}x{info['height']}:{float(info['rate'] or 0):g}fps"] += 1
    fps = float(job["gt_fps"])
    rate = len(phases) / info["duration"] if info["duration"] > 0 else 0.0
    if abs(rate / fps - 1.0) > float(job["max_rate_diff"]):
        stats["skip:gt_rate_mismatch"] += 1
        return []
    picks = pick_seconds(phases, fps, info["duration"], job["label_values"], job["strides"], float(job["margin_s"]),
                         stats)
    out_dir = Path(job["frames_dir"]) / job["id"]
    frames = {s: out_dir / f"{job['id']}_s{s:05d}.jpg" for s, _ in picks}
    extract_frames(video, frames, int(job["crop_top"]), int(job["quality"]), int(job["threads"]), stats)
    dropped = uninformative_frames(frames, job["content_filter"])
    out = []
    size = None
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
    return out


def mp_context():
    """'fork' while this process runs one Python thread; 'forkserver' when other threads run (compact feeds records to
    its own pool), because a child forked from a multi-threaded process can deadlock on a lock held at fork time."""
    return multiprocessing.get_context("fork" if threading.active_count() == 1 else "forkserver")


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


# ---- entry point ------------------------------------------------------------------------------------------------------
def usable_videos(ctx: Context, splits: dict[str, str]) -> list[tuple[str, Path, Path]]:
    """[(ID, mp4, groundTruth txt)] of the usable videos; the split is decided from the path before any file is opened."""
    out = []
    for p in sorted(ctx.raw.glob("*/videos/*")):
        folder, vid = p.parts[-3], p.stem
        if p.suffix != ".mp4" or not VIDEO_ID.match(vid):
            ctx.stats[f"skip:unexpected_file:{folder}/videos/{p.name}"] += 1
            continue
        if not ctx.usable(member_split(folder, vid, splits)):        # val / test / unknown: never opened
            continue
        gt = ctx.raw / folder / "groundTruth" / f"{vid}.txt"
        if not gt.is_file():
            ctx.stats["skip:no_ground_truth"] += 1
            continue
        assert_not_quarantined(p)
        assert_not_quarantined(gt)
        out.append((vid, p, gt))
    return out


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    if a.get("mode") not in MODES:
        raise AdapterError(f"unknown mode {a.get('mode')!r} ({' or '.join(MODES)})")
    assert_not_quarantined(ctx.raw)
    splits = listed_splits(a)
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    unused = {lab["native"] for lab in ctx.entry["labels"] if lab.get("use") is False}
    mapping = read_mapping(ctx.raw / a.get("mapping", MAPPING), a.get("mapping_md5"))
    label_values = check_label_values(a.get("label_values"), mapping, natives)
    mapped = sorted({v for v in label_values.values() if v is not None})
    label_values = {k: (None if v in unused else v) for k, v in label_values.items()}    # use: false -> never sampled
    sampled = sorted({v for v in label_values.values() if v is not None})
    strides = whole_second_strides(a.get("phase_stride_s"), sampled, mapped)
    if not a.get("gt_fps"):
        raise AdapterError("gt_fps is not set")
    cfg = a.get("content_filter") or {}
    if cfg and set(cfg) != {"min_lit", "min_edge"}:
        raise AdapterError(f"content_filter needs min_lit and min_edge; got {sorted(cfg)}")
    videos = usable_videos(ctx, splits)
    counts: Counter = Counter()
    for _, _, gt in videos:                       # label_values_check over every usable file before any frame is sampled
        counts.update(read_phase_file(gt))
    check_strings(counts, mapping)
    crop = int(a.get("crop_top_px") or 0)
    base = {"label_values": label_values, "strides": strides, "margin_s": float(a.get("boundary_margin_s", 1.0)),
            "gt_fps": float(a["gt_fps"]), "max_rate_diff": float(a.get("max_rate_diff", 0.01)), "crop_top": crop,
            "quality": int(a.get("jpeg_quality", 95)), "threads": int(a.get("decode_threads", 2)),
            "content_filter": cfg, "frames_dir": str(ctx.raw / "_derived" / f"frames_crop{crop}")}
    jobs = [{**base, "id": vid, "video": str(p), "gt": str(gt)} for vid, p, gt in videos]
    ns = a.get("holdout_namespace")
    workers = max(1, min(MAX_WORKERS, int(a.get("workers", MAX_WORKERS))))
    for job, (results, st) in _run(jobs, workers):
        ctx.stats.update(st)
        ctx.stats["videos"] += 1
        rel_video = Path(job["video"]).relative_to(ctx.raw).as_posix()
        for r in results:
            rec = ctx.record(Path(r["image"]), f"{rel_video}#s{r['second']:05d}", "train", labels=r["labels"],
                             size=r["size"])
            if rec["group"] != job["id"]:
                raise AdapterError(f"group_from gave {rec['group']!r} for {rec['relpath']!r}, expected {job['id']!r}")
            if ns:          # hash under the namespace key (the download group here)
                rec["split"] = Context({"id": ns}, ctx.raw, ctx.work, a).assign(rec["group"])
            yield rec
