"""BAGLS-RT adapter (registry bagls_rt; download_group bagls_rt).

Layout (central directory of training.zip, Zenodo 7113473, read 2026-12-01 by HTTP range requests and identical in the user's
upload; confirmed on the extracted files only after the ledger stamp), below <raw>/training/ (adapter_args.root):
  <n>.png, <n>_seg.png, <n>.meta for n = 0..18,249: the high-speed videoendoscopy frame, its segmentation map and a JSON with
  'Video Id' (the BAGLS layout; readme: 'Files are indexed by numbers starting at 0 (e.g. 0.png) ... metadata is provided as
  JSON files (e.g. 0.meta)').
211 training videos (paper Table A2) of adapter_args.frames_per_video frames each. Anything else raises before a map is read:
test material below <raw> or <raw>/_downloads (adapter_args.never_open), anything beside <root>, a missing or extra file, a
.meta without 'Video Id', a video count or a frame count other than expected.

Cross-entry check first (adapter_args.cross_entry_check; registry split.notes): until the hash check of the training frames
against all BAGLS and Fehling training frames is recorded, the adapter raises before it reads anything. Status 'clear' (no
shared recording): group_merge and drop_videos must be empty. Status 'linked' needs the user's decision (user_decision),
applied through group_merge ('rt_video<id>' -> 'video<BAGLS id>': the RT video, with every RT video of its near-duplicate
component, joins that BAGLS group and takes its side) and drop_videos (Video Ids whose frames are never used: only their
.meta is read).

Maps (adapter_args.mask_threshold): grey levels, not only 0 / 255 (round-4 check: many frames are stored below their source
resolution, so mask edges are interpolated). A pixel is glottis when its value is at least the threshold. A map of another
size than its frame, a colour map, a map with values above 255 or one whose maximum is 1 (a 0 / 1 encoding the threshold
would erase) raises. The binary map (0 / 255) of each kept frame is written to <work>/masks/<n>_seg.png and the record points
to it. Stats: maps_with_grey_levels, grey_px, grey_px_at_or_above_threshold.

Label, boxes and frames per video as bagls_glottis: the glottis (255 of the binary map); boxes = 8-connected components of at
least min_area px, largest first; count = number of boxes; a frame is usable when its map has such a component
(skip:empty_map, skip:glottis_below_min_area); at most max_per_video usable frames per video, spread over the video's range of
glottal area (bagls.pick_frames).

Groups: '<group_prefix><Video Id>' ('rt_video12'), merged by union-find with every RT video that shares a near-duplicate frame
(group_links.cross_group_pairs over all frames of the videos used, tiers adapter_args.near_dup_tiers, cached in
<raw>/_derived/near_dup_pairs.json; a component is named after its smallest video id), then group_merge. The side is core's
group hash under adapter_args.holdout_namespace ('bagls', the key bagls_glottis and bagls_vf hash under) with holdout_frac:
the 'rt_' groups never collide with BAGLS's 'video<id>' groups, and a merged video takes its BAGLS video's side.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.bagls import pick_frames
from data_engine.adapters.custom.group_links import cross_group_pairs, union
from data_engine.adapters.masks import components
from data_engine.guard import assert_not_quarantined

SUFFIXES = (".png", "_seg.png", ".meta")
ALLOWED_TOP_LEVEL = {"_downloads", "_derived", "download_log.jsonl"}
STATES = ("pending", "clear", "linked")
BAGLS_GROUP = re.compile(r"^video\d+$")


def cross_entry_decision(a: dict) -> tuple[dict[str, str], set[int]]:
    """(group_merge, drop_videos) once the cross-entry hash check is recorded; raises while it is pending or incomplete."""
    chk = a.get("cross_entry_check") or {}
    status = chk.get("status")
    merge = {str(k): str(v) for k, v in (a.get("group_merge") or {}).items()}
    drop = {int(v) for v in (a.get("drop_videos") or [])}
    if status not in STATES:
        raise AdapterError(f"bagls_rt: cross_entry_check.status must be one of {STATES}, not {status!r}")
    if status == "pending":
        raise AdapterError("bagls_rt: the hash check against the BAGLS and Fehling training frames is not recorded "
                           "(adapter_args.cross_entry_check.status pending); run it first (registry notes, step 3)")
    if not chk.get("result"):
        raise AdapterError(f"bagls_rt: cross_entry_check.status {status} needs its result")
    if status == "clear" and (merge or drop):
        raise AdapterError("bagls_rt: cross_entry_check is clear, but group_merge / drop_videos are set")
    if status == "linked":
        if not chk.get("user_decision"):
            raise AdapterError("bagls_rt: shared recordings (cross_entry_check linked) wait for the user's decision")
        if not (merge or drop):
            raise AdapterError("bagls_rt: cross_entry_check linked needs group_merge or drop_videos")
    prefix = str(a.get("group_prefix", "rt_video"))
    bad = [(k, v) for k, v in merge.items() if not re.fullmatch(re.escape(prefix) + r"\d+", k) or not BAGLS_GROUP.match(v)]
    if bad:
        raise AdapterError(f"bagls_rt: group_merge maps '{prefix}<id>' to a BAGLS group 'video<id>': {bad[:3]}")
    return merge, drop


def check_layout(raw: Path, root: str, n_frames: int, never_open: list[str]) -> Path:
    """<raw>/<root> after the guards: no never_open entry below <raw>'s top level or _downloads, nothing beside <root>, and
    exactly the n_frames triples in <root>."""
    for name in never_open:
        name = name.rstrip("/")
        if (raw / name).exists() or (raw / "_downloads" / name).exists():
            raise AdapterError(f"bagls_rt: {name} is under {raw}: official test material, never read")
    top = {p.name for p in raw.iterdir()}
    if root not in top or top - ALLOWED_TOP_LEVEL - {root}:
        raise AdapterError(f"bagls_rt: {raw} holds {sorted(top)}; expected {root!r} (and _downloads)")
    base = raw / root
    names = {p.name for p in base.iterdir()}
    want = {f"{n}{s}" for n in range(n_frames) for s in SUFFIXES}
    if names != want:
        raise AdapterError(f"bagls_rt: {base} differs from {n_frames} frame triples: extra {sorted(names - want)[:5]}, "
                           f"missing {sorted(want - names)[:5]}")
    return base


def read_video(base: Path, n: int) -> int:
    """'Video Id' of frame n (its .meta JSON)."""
    meta = json.loads((base / f"{n}.meta").read_text())
    if "Video Id" not in meta:
        raise AdapterError(f"bagls_rt: {n}.meta has no 'Video Id' (fields {sorted(meta)[:8]})")
    return int(meta["Video Id"])


def read_map(path: Path) -> tuple[np.ndarray, tuple[int, int]]:
    """(grey values as int64, size) of a segmentation map; colour maps and values above 255 raise."""
    with Image.open(path) as m:
        size = m.size
        if m.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
            a = np.asarray(m).astype(np.int64)
        elif m.mode in ("RGB", "RGBA", "P", "PA", "LA"):
            rgb = np.asarray(m.convert("RGB")).astype(np.int64)
            if not (np.array_equal(rgb[..., 0], rgb[..., 1]) and np.array_equal(rgb[..., 1], rgb[..., 2])):
                raise AdapterError(f"bagls_rt: map {path.name} is a colour image ({m.mode}); expected grey levels")
            a = rgb[..., 0]
        else:
            a = np.asarray(m.convert("L")).astype(np.int64)
    if a.size and int(a.max()) > 255:
        raise AdapterError(f"bagls_rt: map {path.name} holds values up to {int(a.max())} ({path.suffix} of another bit depth)")
    return a, size


def scan_frame(base: Path, n: int, video: int, min_area: int, threshold: int) -> dict:
    """Video, size, glottal area (pixels >= threshold), boxes and grey-level counts of one frame."""
    with Image.open(base / f"{n}.png") as im:
        size = im.size
    a, msize = read_map(base / f"{n}_seg.png")
    if msize != size:
        raise AdapterError(f"bagls_rt: map {n}_seg.png is {msize}, frame {n}.png is {size}")
    top = int(a.max()) if a.size else 0
    if top == 1:
        raise AdapterError(f"bagls_rt: map {n}_seg.png holds only 0 / 1 (another encoding); expected grey levels up to 255")
    binary = a >= threshold
    grey = (a > 0) & (a < 255)
    area = int(binary.sum())
    boxes = [[float(t) for t in b] for b in components(binary.astype(np.uint8), 1, min_area)] if area else []
    return {"n": n, "video": video, "size": list(size), "area": area, "boxes": boxes, "grey_px": int(grey.sum()),
            "grey_px_glottis": int((grey & binary).sum())}


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if not ctx.usable("train"):              # training.zip holds the official training split only
        return
    merge, drop = cross_entry_decision(a)    # before anything is read
    n_frames, min_area, threshold = int(a["expected_frames"]), int(a.get("min_area", 16)), int(a["mask_threshold"])
    if not 1 < threshold <= 255:
        raise AdapterError(f"bagls_rt: mask_threshold {threshold} must be in 2..255")
    if {str(k): v for k, v in a["mask_values"].items()} != {"255": "glottis"}:
        raise AdapterError(f"bagls_rt: mask_values must be {{'255': 'glottis'}} (the written binary maps): {a['mask_values']}")
    prefix = str(a.get("group_prefix", "rt_video"))
    base = check_layout(ctx.raw, a["root"], n_frames, list(a.get("never_open") or []))
    workers = int(a.get("workers", 8))
    with ThreadPoolExecutor(workers) as ex:
        video_of = dict(zip(range(n_frames), ex.map(lambda n: read_video(base, n), range(n_frames))))
    frames_of = defaultdict(list)
    for n, v in video_of.items():
        frames_of[v].append(n)
    per_video = Counter(len(v) for v in frames_of.values())
    allowed = {int(x) for x in a.get("frames_per_video") or [50, 100]}
    if len(frames_of) != int(a["expected_videos"]) or set(per_video) - allowed:
        raise AdapterError(f"bagls_rt: {len(frames_of)} videos with frame counts {dict(per_video)}; expected "
                           f"{a['expected_videos']} videos of {sorted(allowed)} frames")
    unknown = sorted(v for v in drop | {int(k[len(prefix):]) for k in merge} if v not in frames_of)
    if unknown:
        raise AdapterError(f"bagls_rt: group_merge / drop_videos name videos not in the release: {unknown[:5]}")
    kept = [n for n in range(n_frames) if video_of[n] not in drop]
    ctx.stats["skip:dropped_video_frames"] += n_frames - len(kept)
    with ThreadPoolExecutor(workers) as ex:
        frames = list(ex.map(lambda n: scan_frame(base, n, video_of[n], min_area, threshold), kept))
    by_video = defaultdict(list)
    for f in frames:
        by_video[f["video"]].append(f)

    def key(g: str) -> int:
        return int(g[len(prefix):])

    rel = {f["n"]: f"{a['root']}/{f['n']}.png" for f in frames}
    paths = {rel[f["n"]]: base / f"{f['n']}.png" for f in frames}
    vid_of_rel = {rel[f["n"]]: f"{prefix}{f['video']}" for f in frames}
    sizes = {r: str(p.stat().st_size) for r, p in paths.items()}
    pairs = cross_group_pairs(paths, vid_of_rel, sizes, a["near_dup_tiers"], int(a.get("near_dup_thumb", 64)),
                              ctx.raw / "_derived" / "near_dup_pairs.json", workers)
    links = sorted({tuple(sorted((vid_of_rel[x], vid_of_rel[y]), key=key)) for x, y, _, _ in pairs})
    videos = sorted({f"{prefix}{v}" for v in by_video}, key=key)
    comp = union(videos, links)
    members = defaultdict(list)
    for v, g in comp.items():
        members[g].append(v)
    name = {g: min(vs, key=key) for g, vs in members.items()}
    group_of = {v: name[comp[v]] for v in videos}
    target = defaultdict(set)                # an RT component joins at most one BAGLS group
    for v in videos:
        if v in merge:
            target[group_of[v]].add(merge[v])
    conflict = {g: sorted(t) for g, t in target.items() if len(t) > 1}
    if conflict:
        raise AdapterError("bagls_rt: group_merge conflict, one near-duplicate component into several BAGLS groups: "
                           f"{conflict}")
    group_of = {v: next(iter(target[g])) if g in target else g for v, g in group_of.items()}
    side_ctx = Context({"id": a["holdout_namespace"]}, ctx.raw, ctx.work, {"holdout_frac": float(a["holdout_frac"])})
    side_of = {g: side_ctx.assign(g) for g in set(group_of.values())}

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
    ctx.stats["videos"] += len(frames_of)
    ctx.stats["videos_used"] += len(by_video)
    ctx.stats["frames"] += n_frames
    ctx.stats["maps_with_grey_levels"] += sum(1 for f in frames if f["grey_px"])
    ctx.stats["grey_px"] += sum(f["grey_px"] for f in frames)
    ctx.stats["grey_px_at_or_above_threshold"] += sum(f["grey_px_glottis"] for f in frames)
    ctx.stats["near_dup_pairs_cross_video"] += len(pairs)
    ctx.stats["cross_video_links"] += len(links)
    ctx.stats["groups"] += len(set(group_of.values()))
    ctx.stats["groups_merged_into_bagls"] += len({g for g in group_of.values() if BAGLS_GROUP.match(g)})
    ctx.stats["boxes"] += sum(len(f["boxes"]) for f in picked)
    ctx.stats.update(Counter(f"frame_size:{f['size'][0]}x{f['size'][1]}" for f in frames))
    out = ctx.work / "masks"
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted(picked, key=lambda f: f["n"]):
        n = f["n"]
        values, _ = read_map(base / f"{n}_seg.png")
        mpath = out / f"{n}_seg.png"
        Image.fromarray(np.where(values >= threshold, 255, 0).astype(np.uint8)).save(mpath)
        g = group_of[f"{prefix}{f['video']}"]
        rec = ctx.record(base / f"{n}.png", rel[n], "train", mask=str(mpath), mask_values={"255": "glottis"},
                         mask_labels=["glottis"], labels=["glottis"], boxes=f["boxes"],
                         box_labels=["glottis"] * len(f["boxes"]), count=len(f["boxes"]), size=f["size"],
                         group_override=g, video_id=f["video"], frame=n, glottal_area_px=f["area"], grey_px=f["grey_px"])
        rec["split"] = side_of[g]
        yield rec
