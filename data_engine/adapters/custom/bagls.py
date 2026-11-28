"""BAGLS adapter (registry bagls_glottis; download_group bagls).

Layout (verified 2026-11-28 on training.zip, Zenodo 3762320 v1.1a: 167,250 file members, all extracted after the member
review recorded in fetch_config bagls.extract), below <raw>/training/ (adapter_args.root):
  <n>.png, <n>_seg.png, <n>.meta for n = 0..55,749: the high-speed videoendoscopy frame (RGB PNG, 11 sizes from 120 x 256
  to 512 x 512 px, mostly 256 x 512; 14 videos in colour, the rest grey stored as RGB), its expert segmentation map (8-bit
  grey PNG of the same size, values 0 / 255; 3,521 maps hold no glottis) and a JSON with
  'Video Id' and the recording's metadata (camera, sampling rate, resolution, colour, endoscope, age range, sex, disorder
  status, segmenter, post-processing), constant within a video. The frames of a video are scattered over the numbering, and
  no frame time is given.
570 videos, 545 with 100 frames and 25 with 50 (the official training split); the 70 ids of 0..639 that are absent are the
official test videos. Anything else raises before a map is read: another entry below <raw> (test/, raw/, videos/ or their
zips: adapter_args.never_open), a missing or extra file in training/, a video count, frame count or map value other than
expected.

Label: the glottis, the foreground (255) of each map (mask_values {255: glottis}); boxes = 8-connected components of at least
adapter_args.min_area px, largest first; count = number of boxes. A frame is usable when its map has such a component
(3,521 maps are empty, closed glottis; 1,213 more hold only specks under min_area): skip:empty_map,
skip:glottis_below_min_area.

Frames per video (adapter_args.max_per_video, 20): the 50 or 100 random frames of one recording at 2,000-10,000 frames per
second repeat the same few glottal shapes, so at most 20 usable frames per video are kept, spread over the video's range
of glottal area: the usable frames sorted by (glottal area, frame number) and the ones at evenly spaced ranks taken (the
smallest and largest opening included). Every video has at least 31 usable frames, so each gives 20 records
(skip:not_sampled for the rest).

Groups (split.group_key video_id): the video, merged by union-find with every video that shares a near-duplicate frame
(group_links.cross_group_pairs over all 55,750 frames: whole-frame long hash + 64 x 64 grey thumbnail MAD, tiers
adapter_args.near_dup_tiers; cached in <raw>/_derived/near_dup_pairs.json). Calibration (2026-11-28, every cross-video pair
up to long-hash 0.30, closest viewed): videos 86 and 399 show the same recording (frames 50464 / 53425 at 0.065, MAD 1.0;
9849 / 28539 at 0.115, MAD 1.9) although their metadata differ (age 40-50 / 20-30, sex w / m); every other video pair has
its smallest MAD at 9.7 or more (different larynges). Group = 'video<smallest id>'. One label space (glottis), so no
conflicting-label cluster can occur. No subject id is published, so two recordings of one subject stay separate groups.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.group_links import cross_group_pairs, union
from data_engine.adapters.masks import components
from data_engine.guard import assert_not_quarantined

SUFFIXES = (".png", "_seg.png", ".meta")
ALLOWED_TOP_LEVEL = {"_downloads", "_derived", "download_log.jsonl"}


def check_layout(raw: Path, root: str, n_frames: int, never_open: list[str]) -> Path:
    """<raw>/<root> after the guards: no never_open entry anywhere below <raw>'s top level or _downloads, nothing beside
    <root>, and exactly the n_frames triples in <root>."""
    for name in never_open:
        name = name.rstrip("/")
        if (raw / name).exists() or (raw / "_downloads" / name).exists():
            raise AdapterError(f"bagls: {name} is under {raw}: official test or never-used material, never read")
    top = {p.name for p in raw.iterdir()}
    if root not in top or top - ALLOWED_TOP_LEVEL - {root}:
        raise AdapterError(f"bagls: {raw} holds {sorted(top)}; expected {root!r} (and _downloads)")
    base = raw / root
    names = {p.name for p in base.iterdir()}
    want = {f"{n}{s}" for n in range(n_frames) for s in SUFFIXES}
    if names != want:
        raise AdapterError(f"bagls: {base} differs from {n_frames} frame triples: extra {sorted(names - want)[:5]}, "
                           f"missing {sorted(want - names)[:5]}")
    return base


def scan_frame(base: Path, n: int, min_area: int) -> dict:
    """Video id, image size, glottal area and the boxes (components >= min_area) of one frame. Raises on a map whose size
    differs from its frame or with a value other than 0 / 255."""
    meta = json.loads((base / f"{n}.meta").read_text())
    with Image.open(base / f"{n}.png") as im:
        size = im.size
    with Image.open(base / f"{n}_seg.png") as m:
        msize, a = m.size, np.asarray(m.convert("L"))
    if msize != size:
        raise AdapterError(f"bagls: map {n}_seg.png is {msize}, frame {n}.png is {size}")
    vals = set(np.unique(a).tolist())
    if not vals <= {0, 255}:
        raise AdapterError(f"bagls: map {n}_seg.png holds values {sorted(vals)} (expected 0 / 255)")
    area = int((a == 255).sum())
    boxes = [[float(t) for t in b] for b in components(a, 255, min_area)] if area else []
    return {"n": n, "video": int(meta["Video Id"]), "size": list(size), "area": area, "boxes": boxes}


def pick_frames(frames: list[dict], k: int) -> list[dict]:
    """At most k frames spread over the glottal-area range: sorted by (area, n), the ones at evenly spaced ranks."""
    order = sorted(frames, key=lambda f: (f["area"], f["n"]))
    m = len(order)
    if m <= k:
        return order
    if k == 1:
        return [order[m // 2]]
    return [order[round(i * (m - 1) / (k - 1))] for i in range(k)]


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if not ctx.usable("train"):              # training.zip holds the official training split only
        return
    n_frames, min_area = int(a["expected_frames"]), int(a.get("min_area", 16))
    base = check_layout(ctx.raw, a["root"], n_frames, list(a.get("never_open") or []))
    workers = int(a.get("workers", 8))
    with ThreadPoolExecutor(workers) as ex:
        frames = list(ex.map(lambda n: scan_frame(base, n, min_area), range(n_frames)))
    by_video = defaultdict(list)
    for f in frames:
        by_video[f["video"]].append(f)
    per_video = Counter(len(v) for v in by_video.values())
    allowed = {int(x) for x in a.get("frames_per_video") or [50, 100]}
    if len(by_video) != int(a["expected_videos"]) or set(per_video) - allowed:
        raise AdapterError(f"bagls: {len(by_video)} videos with frame counts {dict(per_video)}; expected "
                           f"{a['expected_videos']} videos of {sorted(allowed)} frames")

    rel = {f["n"]: f"{a['root']}/{f['n']}.png" for f in frames}
    paths = {rel[f["n"]]: base / f"{f['n']}.png" for f in frames}
    video_of = {rel[f["n"]]: f"video{f['video']}" for f in frames}
    sizes = {r: str(p.stat().st_size) for r, p in paths.items()}
    pairs = cross_group_pairs(paths, video_of, sizes, a["near_dup_tiers"], int(a.get("near_dup_thumb", 64)),
                              ctx.raw / "_derived" / "near_dup_pairs.json", workers)
    links = sorted({tuple(sorted((video_of[x], video_of[y]), key=lambda v: int(v[5:]))) for x, y, _, _ in pairs})
    videos = sorted({f"video{v}" for v in by_video}, key=lambda v: int(v[5:]))
    group_of = union(videos, links)
    # union names a component after its smallest string; rename it after its smallest video id
    members = defaultdict(list)
    for v, g in group_of.items():
        members[g].append(v)
    name = {g: min(vs, key=lambda v: int(v[5:])) for g, vs in members.items()}
    group_of = {v: name[g] for v, g in group_of.items()}

    k = int(a["max_per_video"])
    picked = []
    for vid in sorted(by_video):
        usable = [f for f in by_video[vid] if f["boxes"]]
        ctx.stats["skip:empty_map"] += sum(1 for f in by_video[vid] if not f["area"])
        ctx.stats["skip:glottis_below_min_area"] += sum(1 for f in by_video[vid] if f["area"] and not f["boxes"])
        chosen = pick_frames(usable, k)
        ctx.stats["skip:not_sampled"] += len(usable) - len(chosen)
        ctx.stats["videos_under_max_per_video"] += int(len(chosen) < k)
        picked += chosen
    ctx.stats["videos"] += len(by_video)
    ctx.stats["frames"] += len(frames)
    ctx.stats["near_dup_pairs_cross_video"] += len(pairs)
    ctx.stats["cross_video_links"] += len(links)
    ctx.stats["groups"] += len(set(group_of.values()))
    ctx.stats["boxes"] += sum(len(f["boxes"]) for f in picked)
    for f in sorted(picked, key=lambda f: f["n"]):
        n = f["n"]
        yield ctx.record(base / f"{n}.png", rel[n], "train", mask=str(base / f"{n}_seg.png"), mask_values={"255": "glottis"},
                         mask_labels=["glottis"], labels=["glottis"], boxes=f["boxes"], box_labels=["glottis"] * len(f["boxes"]),
                         count=len(f["boxes"]), size=f["size"], group_override=group_of[f"video{f['video']}"],
                         video_id=f["video"], frame=n, glottal_area_px=f["area"])
