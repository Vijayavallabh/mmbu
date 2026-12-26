"""Cataract-101 adapter (registry cataract101_phase; download_group cataract101): surgical phase of still frames decoded
from the 101 surgery videos.

Layout (cataract-101.zip, ITEC, read 2026-12-26), below <raw>/cataract-101/:
  videos/case_<id>.mp4     101 files, 720 x 540, 25 fps
  videos.csv               VideoID;Frames;FPS;Surgeon;Experience      one row per video
  phases.csv               Phase;Meaning                              ten phase ids and their names (= natives)
  annotations.csv          VideoID;FrameNo;Phase                      1,266 STARTING points of phases, zero-based frames
The README: a phase 'extends to the next annotation or to the end of the same video'; the part before the first annotation
is not annotated (never sampled); starting points are 'not better than +/- 1 second'; after the last phase the video runs
on for 'only a few seconds'; the same phase may be annotated several times in a row (sub-phases, joined here).

Sampling: cataract1k.pick_seconds on the intervals [start, next start of another phase]: whole seconds at least
adapter_args.boundary_margin_s from both ends, with s % phase_stride_s[native] == 0. The last interval ends
adapter_args.end_trim_s before the end of the video. Frames are written once as JPEG to <raw>/_derived/frames/
(cataract1k.process_job). Two label-independent filters: its content filter (adapter_args.content_filter) drops dark frames,
and a frame whose mean green exceeds its mean red by more than adapter_args.max_green_minus_red is dropped as out of view
(no eye: a view of the eye is always redder than green, a view of the surgical drape is not; set from numbers only, as the
entry is tier B and no frame was viewed).

Groups: 'case<id>', one surgery video, the group string insegcat_1 gives to its frames of the same videos. The side is core's
group hash under adapter_args.holdout_namespace (insegcat_1), so a case is held out in both entries or in neither.
"""
from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.cataract1k import MAX_WORKERS, _run, whole_second_strides
from data_engine.guard import assert_not_quarantined

HEADERS = {"videos.csv": ["VideoID", "Frames", "FPS", "Surgeon", "Experience"], "phases.csv": ["Phase", "Meaning"],
           "annotations.csv": ["VideoID", "FrameNo", "Phase"]}
VIDEO = re.compile(r"^case_(\d+)\.mp4$")


def read_table(path: Path) -> list[dict]:
    """Rows of one semicolon-separated table; raises on another header or a row of another length."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = [[c.strip() for c in r] for r in csv.reader(f, delimiter=";") if any(c.strip() for c in r)]
    head = HEADERS[path.name]
    if not rows or rows[0] != head:
        raise AdapterError(f"{path.name}: header {rows[0] if rows else None} is not {head}")
    bad = [r for r in rows[1:] if len(r) != len(head)]
    if bad:
        raise AdapterError(f"{path.name}: row {bad[0]} has {len(bad[0])} fields")
    return [dict(zip(head, r)) for r in rows[1:]]


def intervals(starts: list[tuple[int, str]], frames: int, fps: float, end_trim: float) -> list[tuple[float, float, str]]:
    """[(start s, end s, native)] from the starting points of one video: consecutive points of one phase are joined, each
    phase ends where the next one starts and the last one end_trim seconds before the end of the video."""
    starts = sorted(starts)
    if len({f for f, _ in starts}) != len(starts) or not starts or starts[0][0] < 0 or starts[-1][0] >= frames:
        raise AdapterError(f"starting points not distinct frames of the video ({frames} frames): {starts[:3]}...")
    joined = [p for i, p in enumerate(starts) if i == 0 or p[1] != starts[i - 1][1]]
    end = max(joined[-1][0] / fps, frames / fps - end_trim)
    ends = [f / fps for f, _ in joined[1:]] + [end]
    return [(f / fps, e, n) for (f, n), e in zip(joined, ends)]


def green_minus_red(path: Path) -> float:
    """Mean green minus mean red of a frame, read at a quarter of its size."""
    with Image.open(path) as im:
        im.draft("RGB", (im.width // 4, im.height // 4))
        m = np.asarray(im.convert("RGB"), dtype=np.float64).mean(axis=(0, 1))
    return float(m[1] - m[0])


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if not ctx.usable("train"):                 # no official split: every video is 'train'
        return
    root = ctx.raw / a["root"]
    ns = a.get("holdout_namespace")
    if not ns:
        raise AdapterError("holdout_namespace is not set (the cases shared with insegcat_1 must hash under one key)")
    key = Context({"id": ns}, ctx.raw, ctx.work, a)
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    names = {r["Phase"]: r["Meaning"] for r in read_table(root / "phases.csv")}
    if set(names.values()) != natives:
        raise AdapterError(f"phases.csv names differ from the registry natives: {sorted(set(names.values()) ^ natives)}")
    videos = {r["VideoID"]: r for r in read_table(root / "videos.csv")}
    files = {}
    for p in sorted((root / "videos").iterdir()):
        m = VIDEO.match(p.name)
        if not m:
            raise AdapterError(f"unexpected file videos/{p.name}")
        files[m[1]] = p
    points: dict[str, list] = {}
    for r in read_table(root / "annotations.csv"):
        if r["Phase"] not in names:
            raise AdapterError(f"annotations.csv: unknown phase id {r}")
        points.setdefault(r["VideoID"], []).append((int(r["FrameNo"]), names[r["Phase"]]))
    if not set(files) == set(videos) == set(points) or len(files) != int(a["expected_videos"]):
        raise AdapterError(f"videos on disk {len(files)}, in videos.csv {len(videos)}, annotated {len(points)}, "
                           f"expected {a['expected_videos']}")
    base = {"strides": whole_second_strides(a.get("phase_stride_s"), sorted(natives)),
            "margin_s": float(a["boundary_margin_s"]), "max_time_diff_s": 0.05, "quality": int(a.get("jpeg_quality", 95)),
            "threads": int(a.get("decode_threads", 1)), "content_filter": a.get("content_filter") or {},
            "frames_dir": str(ctx.raw / "_derived" / "frames")}
    jobs = []
    for vid in sorted(files, key=int):
        v = videos[vid]
        ivs = intervals(points[vid], int(v["Frames"]), float(v["FPS"]), float(a["end_trim_s"]))
        jobs.append({**base, "id": f"case_{vid}", "group": f"case{vid}", "video": str(files[vid]), "intervals": ivs})
    for job, (results, st) in _run(jobs, max(1, min(MAX_WORKERS, int(a.get("workers", 6))))):
        ctx.stats.update(Counter(st))
        ctx.stats["videos"] += 1
        split = key.assign(job["group"])
        rel = Path(job["video"]).relative_to(ctx.raw).as_posix()
        for r in results:
            if green_minus_red(Path(r["image"])) > float(a["max_green_minus_red"]):
                ctx.stats[f"skip:out_of_view:{r['labels'][0]}"] += 1
                continue
            rec = ctx.record(Path(r["image"]), f"{rel}#s{r['second']:05d}", "train", labels=r["labels"], size=r["size"],
                             group_override=job["group"])
            rec["split"] = split
            yield rec
