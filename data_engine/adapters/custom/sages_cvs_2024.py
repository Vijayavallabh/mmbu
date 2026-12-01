"""SAGES CVS Challenge 2024 adapter (download_group sages_cvs_2024): one module for the three registry entries
sages_cvs_2024_two_structures / sages_cvs_2024_hepatocystic_triangle / sages_cvs_2024_cystic_plate, selected by
adapter_args.criterion (1, 2 or 3).

Layout (Hugging Face snapshot of CAMMA-public/SAGES_CVS_Challenge_2024 at revision 60c3362d, fetched only through the
fetch_config allow list; headers of all 700 clips probed 2026-11-30): <raw>/<root>/train/videos/<clip>.mp4 (one 90-second
clip per procedure: constant 30 fps, 2,700 frames, time base 1/15360, pts from 0, mpeg4 (610) or h264 (90), square pixels
(sample aspect 1:1); frame size varies with the donor's recorder: 1280 x 720 (531 clips), 720 x 480 (68), 854 x 480 (33),
640 x 360 (32), 720 x 576 (23) and 13 clips at six smaller or rarer sizes down to 320 x 240), <raw>/<root>/train/labels/<clip>/
frame.csv (header 'frame_id,c1_rater1,c1_rater2,c1_rater3,c2_rater1,...,c3_rater3', 18 rows: frames 0, 150, ..., 2550, one
every 5 s) and video.csv (clip-level votes and confidences, not read), and train/labels/metadata.csv (video_name, icg, ioc,
robotic, country, device). <clip> is a UUID. test/ is never fetched; if a test/ folder exists under <root>, the adapter
raises before reading anything.

Splits: every clip under train/ is official 'train' (README; paper 4.2: 700 training and 300 test clips, no validation
split); ctx.usable('train') is asked once before any file is opened.

Labels: frame.csv columns c<k>_rater1..3 (k = adapter_args.criterion) are binary votes of three surgeons. The consensus is
the mode of the three votes (paper, Subchallenge A, eq. 1): votes >= 2 -> label_values['1'] ('achieved'), else
label_values['0'] ('not achieved'). The vote count is kept as record field cvs_votes (0-3); unanimous_only keeps only frames
with 0 or 3 votes. A vote other than 0 or 1, a malformed header or a duplicate frame_id raises (no silent skip).

Frames: each clip's annotated frames are decoded once with PyAV, sequentially from frame 0 up to the last annotated frame;
the frame index is round(pts x time_base x fps) with fps = adapter_args.fps (30, README: 'Frame numbering is 0-indexed and
based on the clip FPS (30)'); a clip whose stream rate differs raises. Frames are written as JPEG q95 (4:4:4) to
<raw>/_derived/frames/<clip>/<clip>_fNNNNNN.jpg by atomic rename, and the three entries share them (the first entry run
decodes, the others find the files). A process pool (adapter_args.workers, at most MAX_WORKERS on the shared node; fork, or a
forkserver when the caller runs other threads) decodes clips in parallel; records are yielded in clip and frame order.
blank_filter (optional {max_mean, max_std}): a frame whose grey mean and standard deviation (at 1/4 resolution) are both at
or below the bounds is skipped as skip:blank_frame (de-identification redactions; none expected inside the 90-second window).
A clip is read when its frame.csv exists and either its video is on disk or EVERY annotated frame of its frame.csv is already
in _derived/frames (written by an earlier run of this adapter from that video; stats clips_from_extracted_frames). The raw
videos can so be fetched and extracted in parts that fit the raw staging budget and deleted after extraction; a clip with
neither its video nor all of its frames is skipped (skip:clip_missing_video_or_labels).

Reviewed drops (registry adapter_args, each reason '<kind>: <evidence>'): drop_clips {clip id: reason} skips whole clips
before any decoding (skip:drop_clip:<kind>; used for the second and third copies of a procedure released under several clip
ids), and drop_frames {'<clip id>#f<frame_id>': reason} skips single annotated frames (skip:drop_frame:<kind>; title cards
of edited videos, solid-colour and black frames). Every listed clip (a label folder with frame.csv), and every listed frame
in its clip's frame.csv, must exist, or the adapter raises before reading any video.

Groups and holdout: group = clip id (group_from regex on the relpath 'train/videos/<clip>.mp4#fNNNNNN'), except that clips of
one procedure released under several ids with time-shifted windows share one group: same_procedure {group clip id: {clips:
[clip id, ...], reason: '<kind>: <evidence>'}} names the group after the procedure's lowest clip id (record field group;
stats group_merged:<kind> per merged clip). A clip in same_procedure must exist and must not be a dropped clip. Core's group
hash under download_group sages_cvs_2024, so all three entries hold out the same groups. Record fields icg, ioc, robotic (0/1,
None when metadata.csv has no value) carry the clip metadata.
"""
from __future__ import annotations

import csv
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

from data_engine.adapters.core import AdapterError, Context, image_size
from data_engine.guard import assert_not_quarantined

MAX_WORKERS = 6
CLIP = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
DROP_FRAME = re.compile(rf"(?P<clip>{CLIP.pattern})#f(?P<frame>\d+)")
REASON = re.compile(r"(?P<kind>[a-z_]+): \S")
HEADER = ["frame_id"] + [f"c{k}_rater{r}" for k in (1, 2, 3) for r in (1, 2, 3)]
META_FLAGS = ("icg", "ioc", "robotic")


def parse_drops(a: dict) -> tuple[dict[str, str], dict[tuple[str, int], str]]:
    """adapter_args drop_clips / drop_frames -> ({clip: kind}, {(clip, frame_id): kind}); raises on a malformed id or
    reason (a reason is '<kind>: <evidence>', kind in lowercase letters and underscores)."""
    clips, frames = {}, {}
    for k, v in (a.get("drop_clips") or {}).items():
        m = REASON.match(str(v))
        if not CLIP.fullmatch(str(k)) or not m:
            raise AdapterError(f"drop_clips entry {k!r}: {v!r} (want a clip id and a '<kind>: <evidence>' reason)")
        clips[str(k)] = m["kind"]
    for k, v in (a.get("drop_frames") or {}).items():
        km, m = DROP_FRAME.fullmatch(str(k)), REASON.match(str(v))
        if not km or not m:
            raise AdapterError(f"drop_frames entry {k!r}: {v!r} (want '<clip id>#f<frame_id>' and a '<kind>: <evidence>' "
                               "reason)")
        frames[(km["clip"], int(km["frame"]))] = m["kind"]
    return clips, frames


def parse_same_procedure(a: dict) -> tuple[dict[str, str], dict[str, str]]:
    """adapter_args same_procedure {group clip id: {clips: [clip id, ...], reason: '<kind>: <evidence>'}} ->
    ({clip: group clip id} for every listed clip and its group clip, {merged clip: kind}); raises on a malformed id or reason,
    a group not named after the lowest clip id of its procedure, or a clip listed twice."""
    group, kinds = {}, {}
    for g, v in (a.get("same_procedure") or {}).items():
        g, v = str(g), v if isinstance(v, dict) else {}
        members = [str(c) for c in v.get("clips") or []]
        m = REASON.match(str(v.get("reason") or ""))
        if not CLIP.fullmatch(g) or not members or not all(CLIP.fullmatch(c) for c in members) or not m:
            raise AdapterError(f"same_procedure entry {g!r}: {v!r} (want a clip id with clips: [clip ids] and a "
                               "'<kind>: <evidence>' reason)")
        if min(members) < g:
            raise AdapterError(f"same_procedure group {g} must be the lowest clip id of its procedure (lower: {min(members)})")
        for c in [g] + members:
            if c in group:
                raise AdapterError(f"same_procedure lists clip {c} twice")
            group[c] = g
        kinds.update({c: m["kind"] for c in members})
    return group, kinds


def read_frame_csv(path: Path) -> list[tuple[int, dict[int, tuple[int, int, int]]]]:
    """[(frame_id, {criterion: (vote1, vote2, vote3)})] in file order; raises on a bad header, vote or frame id."""
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    if not rows or [h.strip() for h in rows[0]] != HEADER:
        raise AdapterError(f"{path}: header {rows[0] if rows else None}, expected {HEADER}")
    out, seen = [], set()
    for row in rows[1:]:
        if not any(x.strip() for x in row):
            continue
        if len(row) != len(HEADER):
            raise AdapterError(f"{path}: row {row} has {len(row)} fields, expected {len(HEADER)}")
        vals = [x.strip() for x in row]
        if not vals[0].isdigit():
            raise AdapterError(f"{path}: frame_id {vals[0]!r} is not a non-negative integer")
        fid = int(vals[0])
        if fid in seen:
            raise AdapterError(f"{path}: frame_id {fid} occurs twice")
        seen.add(fid)
        if any(v not in ("0", "1") for v in vals[1:]):
            raise AdapterError(f"{path}: frame {fid} has a vote other than 0 or 1: {vals[1:]}")
        votes = [int(v) for v in vals[1:]]
        out.append((fid, {k: tuple(votes[3 * (k - 1): 3 * k]) for k in (1, 2, 3)}))
    return out


def read_metadata(path: Path) -> dict[str, dict[str, int | None]]:
    """video_name -> {icg, ioc, robotic} (int 0/1, None when empty); {} when the file is missing."""
    if not path.exists():
        return {}
    out = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            name = (row.get("video_name") or "").strip()
            if not name:
                continue
            flags = {}
            for k in META_FLAGS:
                v = (row.get(k) or "").strip()
                flags[k] = int(float(v)) if v not in ("", "nan", "NaN") else None
            out[name] = flags
    return out


def consensus(votes: tuple[int, int, int]) -> tuple[str, int]:
    """('1' | '0', vote count): the mode of three binary votes."""
    n = int(sum(votes))
    return ("1" if n >= 2 else "0"), n


def _atomic_save(img: Image.Image, path: Path, **kw) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp{path.suffix}")
    img.save(tmp, **kw)
    os.replace(tmp, path)


def extract_frames(video: Path, wanted: dict[int, Path], fps: int, quality: int, threads: int, stats: Counter) -> None:
    """Decode `video` from frame 0 and write each wanted frame index that has no JPEG yet (atomic rename)."""
    todo = {f: p for f, p in wanted.items() if not p.exists()}
    if not todo:
        return
    import av
    last = max(todo)
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        if stream.average_rate != fps:
            raise AdapterError(f"{video.name}: {stream.average_rate} fps, expected {fps}")
        stream.codec_context.thread_type = "AUTO"
        stream.codec_context.thread_count = max(1, int(threads))
        start = stream.start_time or 0
        for frame in container.decode(stream):
            if frame.pts is None:
                raise AdapterError(f"{video.name}: frame without pts")
            idx = round(float((frame.pts - start) * stream.time_base) * fps)
            path = todo.pop(idx, None)
            if path is not None:
                _atomic_save(frame.to_image(), path, format="JPEG", quality=quality, subsampling=0)
                stats["frames_written"] += 1
            if idx >= last:
                break
    stats["frames_not_decoded"] += len(todo)


def is_blank(path: Path, cfg: dict) -> bool:
    """True when the frame's grey mean and standard deviation (1/4 resolution) are both within the blank bounds."""
    if not cfg:
        return False
    with Image.open(path) as im:
        g = np.asarray(im.convert("L").reduce(4), dtype=np.float32)
    return float(g.mean()) <= float(cfg["max_mean"]) and float(g.std()) <= float(cfg["max_std"])


def process_clip(job: dict) -> tuple[list[dict], dict]:
    """One clip -> ([{frame, image, votes}], stats). Pure function of the job (runs in a worker process)."""
    stats: Counter = Counter()
    clip = job["clip"]
    rows = read_frame_csv(Path(job["frame_csv"]))
    stats["frame_rows"] += len(rows)
    frames_dir = Path(job["frames_dir"]) / clip
    wanted = {fid: frames_dir / f"{clip}_f{fid:06d}.jpg" for fid, _ in rows}
    extract_frames(Path(job["video"]), wanted, int(job["fps"]), int(job["quality"]), int(job["threads"]), stats)
    out = []
    for fid, votes in rows:
        path = wanted[fid]
        if not path.exists():
            stats["skip:frame_not_decoded"] += 1
            continue
        if is_blank(path, job["blank_filter"]):
            stats["skip:blank_frame"] += 1
            continue
        out.append({"frame": fid, "image": str(path), "votes": list(votes[int(job["criterion"])])})
    return out, dict(stats)


def mp_context():
    """'fork' while this process runs a single Python thread; 'forkserver' when other threads run (compact feeds records to
    its own pool), because a child forked from a multi-threaded process can deadlock on a lock held at fork time."""
    return multiprocessing.get_context("fork" if threading.active_count() == 1 else "forkserver")


def _run(jobs: list[dict], workers: int):
    """(job, process_clip(job)) in job order; at most 2 x workers clips in flight, the rest cancelled on early exit."""
    if workers <= 1:
        for job in jobs:
            yield job, process_clip(job)
        return
    ex = ProcessPoolExecutor(max_workers=workers, mp_context=mp_context())
    try:
        it = iter(jobs)
        pending = deque((job, ex.submit(process_clip, job)) for job in itertools.islice(it, 2 * workers))
        while pending:
            job, fut = pending.popleft()
            res = fut.result()
            nxt = next(it, None)
            if nxt is not None:
                pending.append((nxt, ex.submit(process_clip, nxt)))
            yield job, res
    finally:
        ex.shutdown(wait=True, cancel_futures=True)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    criterion = a.get("criterion")
    if criterion not in (1, 2, 3):
        raise AdapterError("adapter_args.criterion must be 1 (C1), 2 (C2) or 3 (C3)")
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    values = {str(k): v for k, v in (a.get("label_values") or {}).items()}
    if set(values) != {"0", "1"} or set(values.values()) - natives:
        raise AdapterError(f"label_values must map '0' and '1' to registry natives; got {values}")
    blank = a.get("blank_filter") or {}
    if blank and set(blank) != {"max_mean", "max_std"}:
        raise AdapterError(f"blank_filter needs max_mean and max_std; got {sorted(blank)}")
    drop_clips, drop_frames = parse_drops(a)
    same, merged_kind = parse_same_procedure(a)
    root = ctx.raw / a.get("root", "_hf/CAMMA-public__SAGES_CVS_Challenge_2024")
    assert_not_quarantined(root)
    if (root / "test").exists():
        raise AdapterError(f"{root / 'test'} exists: the official test clips must never be on disk (never fetched)")
    if not ctx.usable("train"):
        return
    labels_dir, videos_dir = root / "train" / "labels", root / "train" / "videos"
    frames_dir = ctx.raw / "_derived" / "frames"
    meta = read_metadata(labels_dir / "metadata.csv")
    clips = {}                                          # clip id -> frame.csv, for every clip label folder of the release
    for d in sorted(p for p in labels_dir.iterdir() if p.is_dir()):
        if not CLIP.fullmatch(d.name):
            ctx.stats[f"skip:unexpected_folder:{d.name}"] += 1
            continue
        if not (d / "frame.csv").exists():
            ctx.stats["skip:clip_missing_video_or_labels"] += 1
            continue
        clips[d.name] = d / "frame.csv"
    missing = sorted(set(drop_clips) - set(clips))
    missing += sorted(f"{c}#f{f:06d}" for c, f in drop_frames if c not in clips or c in drop_clips)
    for c in sorted({c for c, _ in drop_frames} & set(clips) - set(drop_clips)):
        ids = {fid for fid, _ in read_frame_csv(clips[c])}
        missing += sorted(f"{c}#f{f:06d}" for cc, f in drop_frames if cc == c and f not in ids)
    missing += sorted(f"same_procedure:{c}" for c in same if c not in clips)
    if missing:
        raise AdapterError(f"reviewed drops name clips or frames that do not exist (or frames of a dropped clip): {missing}")
    if set(same) & set(drop_clips):
        raise AdapterError(f"same_procedure names dropped clips: {sorted(set(same) & set(drop_clips))}")
    for kind in drop_clips.values():
        ctx.stats[f"skip:drop_clip:{kind}"] += 1
    jobs = []
    for clip, frame_csv in clips.items():
        if clip in drop_clips:
            continue
        video = videos_dir / f"{clip}.mp4"
        if not video.exists():                        # usable only when every annotated frame was extracted before
            fids = [fid for fid, _ in read_frame_csv(frame_csv)]
            if not fids or not all((frames_dir / clip / f"{clip}_f{f:06d}.jpg").exists() for f in fids):
                ctx.stats["skip:clip_missing_video_or_labels"] += 1
                continue
            ctx.stats["clips_from_extracted_frames"] += 1
        if clip in merged_kind:
            ctx.stats[f"group_merged:{merged_kind[clip]}"] += 1
        jobs.append({"clip": clip, "video": str(video), "frame_csv": str(frame_csv), "criterion": int(criterion),
                     "fps": int(a.get("fps", 30)), "quality": int(a.get("jpeg_quality", 95)),
                     "threads": int(a.get("decode_threads", 1)), "blank_filter": blank, "frames_dir": str(frames_dir)})
    workers = max(1, min(MAX_WORKERS, int(a.get("workers", MAX_WORKERS))))
    unanimous = bool(a.get("unanimous_only"))
    for job, (results, st) in _run(jobs, workers):
        ctx.stats.update(st)
        ctx.stats["clips"] += 1
        flags = meta.get(job["clip"])
        if flags is None:
            ctx.stats["clips_without_metadata"] += 1
            flags = {k: None for k in META_FLAGS}
        for r in results:
            kind = drop_frames.get((job["clip"], r["frame"]))
            if kind:
                ctx.stats[f"skip:drop_frame:{kind}"] += 1
                continue
            key, n = consensus(tuple(r["votes"]))
            if unanimous and n not in (0, 3):
                ctx.stats["skip:split_vote"] += 1
                continue
            label = values[key]
            path = Path(r["image"])
            rel = f"train/videos/{job['clip']}.mp4#f{r['frame']:06d}"
            group = same.get(job["clip"], job["clip"])
            rec = ctx.record(path, rel, "train", labels=[label], size=list(image_size(path)), cvs_votes=n,
                             group_override=same.get(job["clip"]), **flags)
            if rec["group"] != group:
                raise AdapterError(f"group {rec['group']!r} for {rel!r}, expected {group!r}")
            yield rec
