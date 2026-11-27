"""CATARACTS adapter (download_group cataracts): cataracts_tool (adapter_args.mode 'tool', 21 tools in use) and
cataracts_step (mode 'step', CATARACTS2020 surgical steps). Both entries label frames decoded from the same official
training microscope videos and share one frame cache.

Layout (verified 2026-11-27) under <raw> = /home/prachh/work/mmbu/raw/cataracts (only training members were ever written,
fetch_config cataracts.extract; the two archives stay in _downloads/ and are never opened here):
  videos/micro/trainNN.mp4   the 21 usable official training microscope videos (train01, 03-11, 13-18, 20, 21, 23-25).
                             H.264 1920 x 1080 yuvj420p, square pixels, one video stream, no audio, time base 1/90000,
                             first pts 0. Full decodes of all 21: decoded frames = container frame count, pts strictly
                             increasing, one constant pts step per video (3,082, 3,083 or 3,084 ticks: 29.18-29.20 fps)
                             except train16 (3,084 and 3,085 ticks and one double step). 11,182-40,820 frames per video,
                             369,727 in all (3.5 h).
  ground_truth/CATARACTS_2017/train_gt/trainNN.csv   tool mode. Header 'Frame' + 21 tool columns (three spelled 'canula');
                             one row per video frame, Frame = 1..N with N = the video's frame count in all 21 files. Values
                             0, 0.5 or 1: 1 = both experts saw the tool in contact with the eye, 0.5 = they disagreed.
  ground_truth/CATARACTS_2020/train_gt/trainNN.csv   step mode. Header 'Frame,Steps'; one row per video frame (same N);
                             integer step ids 0-18 (0 = the idle phase; 9 and 12 never occur in these 21 videos).
  ground_truth/CATARACTS_2018/{images,videos}/micro_train_gt/trainNN.csv   never read: the same tool labels re-indexed to
                             the synchronised microscope/tray timeline of the 2018 edition ('Index' + microscope 'Frame' in
                             videos/; a 'to_be_evaluated' flag in images/ that is 1 on exactly the 369,727 microscope rows).
Frame base: CSV row Frame = k labels the k-th decoded frame, i.e. 0-based decode index k - 1. Frame caches and relpaths
use that 0-based index (relpath 'videos/micro/trainNN.mp4#fFFFFFF'), which is also CaDIS's frame numbering: CaDIS
'Video<n>_frame<F>' images equal decoded frame F of trainNN.mp4 (pixel match, mean absolute difference about 0.8 at
960 x 540) in 20 of the 21 videos, and decoded frame F + 520 in Video25 (CaDIS's copy of that video starts 520 frames
in).

Splits and guards: only videos/micro/ is listed, and a file's split comes from its name alone, before it is opened.
'trainNN.mp4' is 'train' when NN is in adapter_args.train_videos; NN in excluded_videos (the CaDIS test videos 2, 12, 19
and 22, user ruling 4f) or a 'testNN' name gives 'test'; anything else is 'unknown'. split.use is [train], so ctx.usable()
rejects everything else and those files are never opened. Ground-truth files are opened only for usable videos, by
constructed path (adapter_args.ground_truth); test, dev, tray and CaDIS-test files are never listed or read.

Labels: adapter_args.label_values maps the ground-truth vocabulary to registry natives (null = never sampled), and
registry labels with use: false are never sampled either. Before any frame is decoded, every usable ground-truth file is
checked (header, Frame column, value set); anything unexpected stops the run for review.
  tool: label_values keys must be exactly the 21 CSV tool columns. A frame is a tool candidate only when every value is
    0 or 1 and exactly one is 1 (both experts agree that exactly this tool is in use); frames with no tool, two or more
    tools, or any 0.5 are counted and skipped.
  step: label_values maps step ids ('0'-'18') to natives; an id outside it stops the run.
Sampling (both modes, one grid, so the two entries share frames): whole seconds s with frame index i = round(s * rate)
< N (rate = the stream's average frame rate). Second s is a candidate when its frame's label maps to a sampled native and
the frame state (tool mode: the agreed single tool or the skip reason; step mode: the step id) is the same on every frame
within boundary_margin_s of frame i (the file's first and last frames are no transitions). max_per_video then keeps at
most that many candidates per class and video, evenly spaced over the class's candidates in that video, which balances
the classes and limits near-duplicates.
Frames: each picked frame is decoded once (sequential decode from frame 0, counting frames), resized to frame_size
(LANCZOS) and written as JPEG q`jpeg_quality` 4:4:4 to <raw>/_derived/frames_<W>x<H>/trainNN/trainNN_fFFFFFF.jpg by
atomic rename; either entry reuses frames the other wrote. content_filter (label-independent, optional; measured at half
the stored resolution) drops frames whose lit fraction (max channel > 40) is below min_lit or whose central-crop edge
strength is below min_edge (skip:out_of_view_or_blank:<native>).

Groups and holdout: group = adapter_args.group_format ('Video{n}'), CaDIS's group string for the same surgery, so that a
video takes the same side in insegcat_2_cadis and in both CATARACTS entries (user ruling 4f). The side is 'holdout' for
the listed holdout_videos (the CaDIS validation videos 5, 7 and 16, which insegcat_2_cadis never trains on) and otherwise
core's group hash under holdout_namespace (insegcat_2_cadis, the key CaDIS's own records hash under) with holdout_frac
equal to that entry's, which holds out Video25 exactly as CaDIS does.

Videos are processed by a process pool (adapter_args.workers, at most 6 on the shared node; decode_threads PyAV threads
each), and records are yielded in sorted video order.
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

from data_engine.adapters.core import AdapterError, Context
from data_engine.guard import assert_not_quarantined

MODES = ("tool", "step")
MAX_WORKERS = 6
VIDEO_DIR = "videos/micro"
TRAIN_NAME = re.compile(r"^train(?P<n>\d{2})$")
TEST_NAME = re.compile(r"^test\d{2}$")
TOOL_VALUES = {"0", "0.5", "1"}
NO_TOOL, DISPUTED, SEVERAL = "<no tool>", "<disputed>", "<several tools>"
SKIP_REASON = {NO_TOOL: "skip:no_tool", DISPUTED: "skip:disputed", SEVERAL: "skip:several_tools"}


# ---- official split (video names and lists) ---------------------------------------------------------------------------
def video_splits(a: dict) -> dict[int, str]:
    """{video number: 'train' | 'test'} from adapter_args train_videos / excluded_videos. Raises on a number outside
    1..max_video, a number in both lists or an empty train list."""
    max_video = int(a.get("max_video", 25))
    out: dict[int, str] = {}
    for split, key in (("train", "train_videos"), ("test", "excluded_videos")):
        for v in a.get(key) or []:
            if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= max_video:
                raise AdapterError(f"{key}: {v!r} is not a CATARACTS training video number 1..{max_video}")
            if v in out:
                raise AdapterError(f"video {v} is listed as {out[v]} and as {split}")
            out[v] = split
    if "train" not in out.values():
        raise AdapterError("train_videos is empty")
    return out


def member_split(name: str, splits: dict[int, str]) -> str:
    """Split of videos/micro/<name>.mp4 from its name alone: a listed 'trainNN' gives its list's split (train, or test for
    an excluded CaDIS test video), 'testNN' is test, anything else (an unlisted trainNN, a tray or other name) unknown."""
    m = TRAIN_NAME.match(name)
    if m:
        return splits.get(int(m.group("n")), "unknown")
    return "test" if TEST_NAME.match(name) else "unknown"


# ---- ground truth -----------------------------------------------------------------------------------------------------
def _rows(path: Path) -> tuple[list[str], list[list[str]]]:
    with open(path, encoding="utf-8") as f:
        lines = [ln.rstrip("\r\n") for ln in f]
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        raise AdapterError(f"{path.name}: empty file")
    header = [h.strip() for h in lines[0].split(",")]
    if header[0] != "Frame":
        raise AdapterError(f"{path.name}: first column {header[0]!r}, expected 'Frame'")
    rows = [[c.strip() for c in ln.split(",")] for ln in lines[1:]]
    for k, row in enumerate(rows):
        if len(row) != len(header):
            raise AdapterError(f"{path.name}: row {k + 2} has {len(row)} fields, header {len(header)}")
        if row[0] != str(k + 1):
            raise AdapterError(f"{path.name}: Frame {row[0]!r} on row {k + 2}, expected {k + 1}")
    return header, rows


def read_tool_csv(path: Path, columns: set[str]) -> tuple[list[str], list[list[str]]]:
    """(tool columns in file order, value rows) of one CATARACTS_2017 train_gt file. Raises unless the header is 'Frame'
    plus exactly `columns`, Frame runs 1..N and every value is 0, 0.5 or 1."""
    header, rows = _rows(path)
    tools = header[1:]
    if len(set(tools)) != len(tools) or set(tools) != set(columns):
        raise AdapterError(f"{path.name}: tool columns differ from label_values: missing {sorted(set(columns) - set(tools))},"
                           f" not in label_values {sorted(set(tools) - set(columns))}")
    bad = Counter(v for row in rows for v in row[1:] if v not in TOOL_VALUES)
    if bad:
        raise AdapterError(f"{path.name}: tool values outside 0 / 0.5 / 1: {dict(bad)}")
    return tools, [row[1:] for row in rows]


def read_step_csv(path: Path) -> list[str]:
    """Step id per frame (list index = 0-based frame) of one CATARACTS_2020 train_gt file ('Frame,Steps')."""
    header, rows = _rows(path)
    if header != ["Frame", "Steps"]:
        raise AdapterError(f"{path.name}: header {header}, expected ['Frame', 'Steps']")
    return [row[1] for row in rows]


def tool_states(tools: list[str], rows: list[list[str]]) -> list[str]:
    """Per frame: the column of the single agreed tool (exactly one 1, every other value 0), or NO_TOOL (all 0),
    DISPUTED (any 0.5) or SEVERAL (two or more 1, no 0.5)."""
    out = []
    for vals in rows:
        if "0.5" in vals:
            out.append(DISPUTED)
            continue
        ones = [t for t, v in zip(tools, vals) if v == "1"]
        out.append(ones[0] if len(ones) == 1 else (NO_TOOL if not ones else SEVERAL))
    return out


def check_label_values(label_values: dict, natives: set[str]) -> dict[str, str | None]:
    """label_values as {str: native | None}; raises when a value is not a registry native."""
    lv = {str(k): v for k, v in (label_values or {}).items()}
    if not lv:
        raise AdapterError("label_values is empty")
    bad = sorted(str(v) for v in lv.values() if v is not None and v not in natives)
    if bad:
        raise AdapterError(f"label_values map to non-natives {bad}")
    return lv


# ---- sampling -----------------------------------------------------------------------------------------------------------
def pick_frames(states: list[str], rate: float, margin_s: float, native_of: dict[str, str | None],
                stats: Counter, reasons: dict[str, str] | None = None) -> list[tuple[int, int, str]]:
    """[(second, frame index, native)] for whole seconds s with frame i = round(s * rate) < len(states) whose state maps to
    a native (native_of; a missing or None value is never sampled and counted under reasons[state], SKIP_REASON[state]
    or skip:unsampled_value:<state>) and is the same on every frame within margin_s of i (the first and last frames are
    no transitions)."""
    reasons = {**SKIP_REASON, **(reasons or {})}
    n = len(states)
    changes = [i for i in range(1, n) if states[i] != states[i - 1]]
    margin = max(0, int(round(margin_s * rate)))
    out = []
    s = 0
    while rate > 0:
        i = int(round(s * rate))
        if i >= n:
            break
        st = states[i]
        native = native_of.get(st)
        if native is None:
            stats[reasons.get(st, f"skip:unsampled_value:{st}")] += 1
        elif margin and (k := bisect.bisect_right(changes, i - margin)) < len(changes) and changes[k] <= i + margin:
            stats[f"skip:near_boundary:{native}"] += 1
        else:
            out.append((s, i, native))
        s += 1
    return out


def cap_per_class(picks: list[tuple[int, int, str]], cap, stats: Counter) -> list[tuple[int, int, str]]:
    """At most cap (an int, or {native: int}; a native without a cap keeps all) picks per native, evenly spaced over that
    native's picks in time order: of K > C picks, those at positions floor((j + 0.5) * K / C), j = 0..C-1."""
    if not cap:
        return list(picks)
    by: dict[str, list] = {}
    for p in picks:
        by.setdefault(p[2], []).append(p)
    keep = []
    for native, ps in by.items():
        c = cap.get(native) if isinstance(cap, dict) else cap
        if c is None or len(ps) <= int(c):
            keep += ps
            continue
        c = int(c)
        keep += [ps[int((j + 0.5) * len(ps) / c)] for j in range(c)]
        stats[f"skip:per_video_cap:{native}"] += len(ps) - c
    return sorted(keep)


def check_cap(cap, natives: set[str]):
    if cap is None or (isinstance(cap, int) and not isinstance(cap, bool) and cap >= 1):
        return cap
    if isinstance(cap, dict) and all(k in natives and isinstance(v, int) and not isinstance(v, bool) and v >= 1
                                     for k, v in cap.items()):
        return cap
    raise AdapterError(f"max_per_video must be an int >= 1 or {{native: int >= 1}}; got {cap!r}")


# ---- frames -----------------------------------------------------------------------------------------------------------
def _atomic_save(img: Image.Image, path: Path, **kw) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp{path.suffix}")
    img.save(tmp, **kw)
    os.replace(tmp, path)


def probe_video(path: Path) -> dict:
    import av
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        return {"width": s.codec_context.width, "height": s.codec_context.height, "frames": int(s.frames or 0),
                "rate": float(s.average_rate) if s.average_rate else 0.0}


def extract_frames(video: Path, wanted: dict[int, Path], size, quality: int, threads: int, stats: Counter) -> None:
    """Decode `video` from its first frame, counting frames in decode order, and write each wanted 0-based frame index
    that has no JPEG yet, resized to `size` (LANCZOS; None keeps the native size), as JPEG q`quality` 4:4:4."""
    todo = {i: p for i, p in wanted.items() if not p.exists()}
    if not todo:
        return
    import av
    last = max(todo)
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        stream.codec_context.thread_count = max(1, int(threads))
        for i, frame in enumerate(container.decode(stream)):
            path = todo.pop(i, None)
            if path is not None:
                img = frame.to_image()
                if size and tuple(img.size) != tuple(size):
                    img = img.resize(tuple(size), Image.LANCZOS)
                _atomic_save(img, path, format="JPEG", quality=quality, subsampling=0)
                stats["frames_written"] += 1
            if i >= last:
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
    """Frame indices whose frame fails the label-independent content filter (lit < min_lit or edge < min_edge)."""
    if not cfg:
        return set()
    out = set()
    for i, p in sorted(paths.items()):
        if p.exists():
            m = frame_measures(p)
            if m["lit"] < cfg["min_lit"] or m["edge"] < cfg["min_edge"]:
                out.add(i)
    return out


# ---- workers ----------------------------------------------------------------------------------------------------------
def process_job(job: dict) -> tuple[list[dict], dict]:
    """One video -> ([{frame, second, image, labels, size}], stats). Pure function of the job."""
    stats: Counter = Counter()
    return _video(job, stats), dict(stats)


def _video(job: dict, stats: Counter) -> list[dict]:
    video, gt = Path(job["video"]), Path(job["gt"])
    if job["mode"] == "tool":
        tools, rows = read_tool_csv(gt, set(job["label_values"]))
        states = tool_states(tools, rows)
    else:
        states = read_step_csv(gt)
    info = probe_video(video)
    stats[f"video:{info['width']}x{info['height']}:{info['rate']:.2f}fps"] += 1
    if info["frames"] != len(states):
        stats[f"skip:gt_rows_vs_frames:{job['name']}"] += 1         # labels would not align with the decoded frames
        return []
    unused = set(job["unused"])
    native_of = {k: (None if v in unused else v) for k, v in job["label_values"].items()}
    reasons = {k: (f"skip:unused_label:{v}" if v is not None else f"skip:null_label:{k}")
               for k, v in job["label_values"].items() if native_of[k] is None}
    picks = pick_frames(states, info["rate"], float(job["margin_s"]), native_of, stats, reasons)
    stats["candidates"] += len(picks)
    picks = cap_per_class(picks, job["cap"], stats)
    size = job["size"]
    out_dir = Path(job["frames_dir"]) / job["name"]
    frames = {i: out_dir / f"{job['name']}_f{i:06d}.jpg" for _, i, _ in picks}
    extract_frames(video, frames, size, int(job["quality"]), int(job["threads"]), stats)
    dropped = uninformative_frames(frames, job["content_filter"])
    out = []
    shape = None
    for s, i, lab in picks:
        path = frames[i]
        if not path.exists():
            stats["skip:frame_not_decoded"] += 1
            continue
        if i in dropped:
            stats[f"skip:out_of_view_or_blank:{lab}"] += 1
            continue
        if shape is None:
            with Image.open(path) as im:
                shape = list(im.size)
        out.append({"frame": i, "second": s, "image": str(path), "labels": [lab], "size": shape})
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


# ---- groups and holdout -----------------------------------------------------------------------------------------------
def holdout_side(ctx: Context, n: int, group: str) -> str:
    """'holdout' for a listed holdout video, else core's group hash under holdout_namespace with this entry's
    holdout_frac (both set to insegcat_2_cadis's key and fraction, so a video takes CaDIS's side)."""
    a = ctx.args
    if n in {int(v) for v in a.get("holdout_videos") or []}:
        return "holdout"
    return Context({"id": a["holdout_namespace"]}, ctx.raw, ctx.work, a).assign(group)


# ---- entry point ------------------------------------------------------------------------------------------------------
def usable_videos(ctx: Context, splits: dict[int, str], gt_pattern: str) -> list[tuple[int, str, Path, Path]]:
    """[(number, name, mp4, ground-truth csv)] of the usable videos; the split is decided from the file name before any
    file is opened, and only usable videos' ground-truth files are touched."""
    out = []
    for p in sorted((ctx.raw / VIDEO_DIR).glob("*")):
        if p.suffix != ".mp4" or not p.is_file():
            ctx.stats[f"skip:unexpected_file:{VIDEO_DIR}/{p.name}"] += 1
            continue
        if not ctx.usable(member_split(p.stem, splits)):              # test / CaDIS test / unknown: never opened
            continue
        gt = ctx.raw / gt_pattern.format(name=p.stem)
        if not gt.is_file():
            ctx.stats["skip:no_ground_truth"] += 1
            continue
        assert_not_quarantined(p)
        assert_not_quarantined(gt)
        out.append((int(TRAIN_NAME.match(p.stem).group("n")), p.stem, p, gt))
    return out


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    mode = a.get("mode")
    if mode not in MODES:
        raise AdapterError(f"unknown mode {mode!r} ({' or '.join(MODES)})")
    for key in ("ground_truth", "holdout_namespace", "group_format"):
        if not a.get(key):
            raise AdapterError(f"adapter_args.{key} is not set")
    if "holdout_videos" not in a:
        raise AdapterError("adapter_args.holdout_videos is not set (use [] for none)")
    assert_not_quarantined(ctx.raw)
    splits = video_splits(a)
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    unused = sorted(lab["native"] for lab in ctx.entry["labels"] if lab.get("use") is False)
    label_values = check_label_values(a.get("label_values"), natives)
    cap = check_cap(a.get("max_per_video"), natives)
    cfg = a.get("content_filter") or {}
    if cfg and set(cfg) != {"min_lit", "min_edge"}:
        raise AdapterError(f"content_filter needs min_lit and min_edge; got {sorted(cfg)}")
    size = a.get("frame_size")
    if size is not None and (len(size) != 2 or not all(isinstance(v, int) and v > 0 for v in size)):
        raise AdapterError(f"frame_size must be [width, height]; got {size!r}")
    videos = usable_videos(ctx, splits, a["ground_truth"])
    for _, name, _, gt in videos:                 # value check over every usable file before any frame is decoded
        if mode == "tool":
            read_tool_csv(gt, set(label_values))
        else:
            unknown = Counter(v for v in read_step_csv(gt) if v not in label_values)
            if unknown:
                raise AdapterError(f"{gt.name}: step ids outside label_values (review before use): {dict(unknown)}")
    tag = f"{size[0]}x{size[1]}" if size else "native"
    base = {"mode": mode, "label_values": label_values, "unused": unused,
            "margin_s": float(a.get("boundary_margin_s", 0.0)), "cap": cap, "size": size,
            "quality": int(a.get("jpeg_quality", 95)), "threads": int(a.get("decode_threads", 2)),
            "content_filter": cfg, "frames_dir": str(ctx.raw / "_derived" / f"frames_{tag}")}
    jobs = [{**base, "n": n, "name": name, "video": str(p), "gt": str(gt)} for n, name, p, gt in videos]
    workers = max(1, min(MAX_WORKERS, int(a.get("workers", MAX_WORKERS))))
    for job, (results, st) in _run(jobs, workers):
        ctx.stats.update(st)
        ctx.stats["videos"] += 1
        group = str(a["group_format"]).format(n=job["n"])
        side = holdout_side(ctx, job["n"], group)
        for r in results:
            rec = ctx.record(Path(r["image"]), f"{VIDEO_DIR}/{job['name']}.mp4#f{r['frame']:06d}", "train",
                             labels=r["labels"], size=r["size"], group_override=group)
            rec["split"] = side
            yield rec
