"""BAGLS-VF adapter (registry bagls_vf; download_group bagls_vf).

Layout (verified 2026-11-30 on BAGLS-VF_train.zip of Zenodo 19593658, the training zip only; member review in fetch_config
bagls_vf.extract), below <raw>/BAGLS-VF_train/ (adapter_args.root):
  BAGLS_image/ID<v>_<k>_img_old_<n>.png        the frame, RGB, 256 x 256 (one frame, ID622_48_img_old_27778, 256 x 512)
  BAGLS_mask/mask_ID<v>_<k>_img_old_<n>.png    its mask, RGB (a few RGBA), same size: red = glottal area (the BAGLS glottis),
                                               green = right vocal fold, blue = left vocal fold, black = background
<n> is the BAGLS training frame number (0..55,749) and <v> its BAGLS video ('Video Id' of the BAGLS .meta). The image is a
256 x 256 view of BAGLS frame <n>: an exact window for frames at least 256 px both ways (553 of 556 sampled), a resize or a
zoom on the glottis for the others (checked at the review; the data note: training images 'cropped to 256 x 256 px'). A
mask of another size than its image raises.

BAGLS link (registry split.notes): BAGLS-VF re-annotates the BAGLS frames, so it keeps the BAGLS split. Every frame must be
a BAGLS TRAINING frame: <n> within the committed map adapter_args.video_map (fetch_lists/bagls_training_videos.json, built
from the BAGLS .meta files) and <v> equal to the map's video of <n>, with every <n> used once and every video holding as many
frames as in BAGLS; anything else raises before a mask is read, as does any other entry below <raw> (adapter_args.never_open:
the test zip and test folders, never fetched) or a missing / extra mask. Group = 'video<v>', merged as bagls_glottis merges
its videos (adapter_args.group_merge: videos 86 and 399 are one recording); the train / holdout side is core's group hash
under adapter_args.holdout_namespace (bagls) with bagls_glottis's holdout_frac, so a video is held out here exactly when it
is held out there. When the bagls_glottis compact cache is present, its group and side of every video are compared with
this adapter's and a difference raises (stats bagls_glottis_videos_checked).

Labels: the mask colours snap to the nearest of black / red / green / blue when every channel is within
adapter_args.color_tol of it, else to background (stats odd_mask_px: a few anti-aliased pixels in a few masks), giving a label
map 0 background, 1 glottis, 2 right vocal fold, 3 left vocal fold, written for the kept frames to <work>/masks/. The right
vocal fold lies left of the left vocal fold in the image (599 of 600 sampled masks; the remaining one lacks a fold). A frame
is usable when both vocal folds have a component of at least adapter_args.min_area px and the glottis is closed (no red) or
has such a component. Boxes: 8-connected components of at least min_area px per structure present; count = number of boxes.
Frames per video (adapter_args.max_per_video): at most k usable frames, spread over the video's range of glottal area (sorted
by (glottal area, n), evenly spaced ranks), as for bagls_glottis.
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

from data_engine.adapters.core import AdapterError, Context, compact_root
from data_engine.adapters.masks import components
from data_engine.guard import assert_not_quarantined

ALLOWED_TOP_LEVEL = {"_downloads", "_derived", "download_log.jsonl"}
NAME = re.compile(r"^ID(\d+)_(\d+)_img_old_(\d+)\.png$")
PALETTE = {0: (0, 0, 0), 1: (255, 0, 0), 2: (0, 255, 0), 3: (0, 0, 255)}
DATA_ENGINE = Path(__file__).resolve().parents[2]


def check_layout(raw: Path, root: str, never_open: list[str]) -> tuple[Path, Path, list[str]]:
    """Image and mask folders after the guards, and the sorted image names (each with its mask)."""
    for name in never_open:
        name = name.rstrip("/")
        if (raw / name).exists() or (raw / "_downloads" / name).exists():
            raise AdapterError(f"bagls_vf: {name} is under {raw}: BAGLS test material, never read")
    top = {p.name for p in raw.iterdir()}
    if root not in top or top - ALLOWED_TOP_LEVEL - {root}:
        raise AdapterError(f"bagls_vf: {raw} holds {sorted(top)}; expected {root!r} (and _downloads)")
    base = raw / root
    if {p.name for p in base.iterdir()} != {"BAGLS_image", "BAGLS_mask"}:
        raise AdapterError(f"bagls_vf: {base} must hold exactly BAGLS_image/ and BAGLS_mask/")
    images = sorted(p.name for p in (base / "BAGLS_image").iterdir())
    masks = {p.name for p in (base / "BAGLS_mask").iterdir()}
    bad = [n for n in images if not NAME.match(n)]
    if bad:
        raise AdapterError(f"bagls_vf: unexpected image names {bad[:5]}")
    want = {f"mask_{n}" for n in images}
    if masks != want:
        raise AdapterError(f"bagls_vf: masks differ from the images: extra {sorted(masks - want)[:5]}, "
                           f"missing {sorted(want - masks)[:5]}")
    return base / "BAGLS_image", base / "BAGLS_mask", images


def check_bagls_link(images: list[str], video_of_frame: list[int]) -> dict[str, tuple[int, int, int]]:
    """{image name: (video, k, n)} once every frame is a BAGLS training frame of the video its name gives, every BAGLS frame
    number is used at most once and every video holds as many frames as in BAGLS."""
    parsed, seen = {}, set()
    for name in images:
        v, k, n = (int(t) for t in NAME.match(name).groups())
        if not 0 <= n < len(video_of_frame):
            raise AdapterError(f"bagls_vf: {name}: frame {n} is not a BAGLS training frame (0..{len(video_of_frame) - 1})")
        if video_of_frame[n] != v:
            raise AdapterError(f"bagls_vf: {name}: BAGLS training frame {n} belongs to video {video_of_frame[n]}, not {v}")
        if n in seen:
            raise AdapterError(f"bagls_vf: BAGLS training frame {n} appears twice")
        seen.add(n)
        parsed[name] = (v, k, n)
    ours, theirs = Counter(v for v, _, _ in parsed.values()), Counter(video_of_frame)
    diff = sorted(v for v in set(ours) | set(theirs) if ours[v] != theirs[v])
    if diff:
        raise AdapterError(f"bagls_vf: frame counts differ from BAGLS for videos {diff[:5]} (e.g. {ours[diff[0]]} vs "
                           f"{theirs[diff[0]]})")
    return parsed


def label_map(path: Path, tol: int) -> tuple[np.ndarray, int, int]:
    """(label map uint8 0-3, pixels snapped to background as off-palette, pixels with alpha < 255)."""
    with Image.open(path) as m:
        alpha_low = int((np.asarray(m.getchannel("A")) < 255).sum()) if m.mode == "RGBA" else 0
        rgb = np.asarray(m.convert("RGB")).astype(np.int16)
    dist = np.stack([np.abs(rgb - np.array(c, np.int16)).max(axis=2) for c in PALETTE.values()])
    lab = np.array(list(PALETTE), np.uint8)[dist.argmin(axis=0)]
    off = dist.min(axis=0) > tol
    lab[off] = 0
    return lab, int(off.sum()), alpha_low


def scan_frame(images: Path, masks: Path, name: str, tol: int, min_area: int) -> dict:
    with Image.open(images / name) as im:
        isz = im.size
    with Image.open(masks / f"mask_{name}") as m:
        msz = m.size
    if isz != msz:
        raise AdapterError(f"bagls_vf: {name} is {isz}, its mask {msz}")
    lab, off, alpha_low = label_map(masks / f"mask_{name}", tol)
    areas = {v: int((lab == v).sum()) for v in (1, 2, 3)}
    boxes = {v: [[float(t) for t in b] for b in components(lab, v, min_area)] if areas[v] else [] for v in (1, 2, 3)}
    return {"name": name, "size": list(isz), "areas": areas, "boxes": boxes, "off": off, "alpha_low": alpha_low}


def pick_frames(frames: list[dict], k: int) -> list[dict]:
    """At most k frames spread over the glottal-area range: sorted by (glottal area, n), the ones at evenly spaced ranks."""
    order = sorted(frames, key=lambda f: (f["areas"][1], f["n"]))
    m = len(order)
    if m <= k:
        return order
    if k == 1:
        return [order[m // 2]]
    return [order[round(i * (m - 1) / (k - 1))] for i in range(k)]


def bagls_glottis_sides() -> dict[int, tuple[str, str]] | None:
    """{BAGLS video id: (group, side)} from the bagls_glottis compact cache, or None when there is none."""
    recs = compact_root() / "bagls_glottis" / "records.jsonl"
    if not recs.exists():
        return None
    out = {}
    with open(recs) as f:
        for line in f:
            r = json.loads(line)
            out[int(r["video_id"])] = (r["group"], r["split"])
    return out


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if not ctx.usable("train"):              # the training zip holds the BAGLS training frames only
        return
    images, masks, names = check_layout(ctx.raw, a["root"], list(a.get("never_open") or []))
    if len(names) != int(a["expected_frames"]):
        raise AdapterError(f"bagls_vf: {len(names)} frames; expected {a['expected_frames']}")
    video_of_frame = json.loads((DATA_ENGINE / a["video_map"]).read_text())["video_of_frame"]
    parsed = check_bagls_link(names, video_of_frame)
    tol, min_area = int(a.get("color_tol", 128)), int(a.get("min_area", 16))
    values = {int(k): v for k, v in a["mask_values"].items()}
    if set(values) != {1, 2, 3}:
        raise AdapterError(f"bagls_vf: mask_values must name 1 (glottis), 2 and 3 (vocal folds): {values}")
    with ThreadPoolExecutor(int(a.get("workers", 8))) as ex:
        frames = list(ex.map(lambda nm: scan_frame(images, masks, nm, tol, min_area), names))
    ctx.stats.update(Counter(f"frame_size:{f['size'][0]}x{f['size'][1]}" for f in frames))
    by_video = defaultdict(list)
    for f in frames:
        f["v"], f["k"], f["n"] = parsed[f["name"]]
        by_video[f["v"]].append(f)
    merge = {str(k): str(v) for k, v in (a.get("group_merge") or {}).items()}
    group_of = {v: merge.get(f"video{v}", f"video{v}") for v in by_video}
    ns, frac = a["holdout_namespace"], float(a["holdout_frac"])
    side_ctx = Context({"id": ns}, ctx.raw, ctx.work, {"holdout_frac": frac})
    side_of = {v: side_ctx.assign(g) for v, g in group_of.items()}
    ref = bagls_glottis_sides()
    if ref is None:
        ctx.stats["bagls_glottis_cache_missing"] += 1
    else:
        diff = sorted(v for v in by_video if ref.get(v) != (group_of[v], side_of[v]))
        if diff:
            raise AdapterError(f"bagls_vf: group / side differ from bagls_glottis for videos {diff[:5]}: "
                               f"{[(ref.get(v), (group_of[v], side_of[v])) for v in diff[:3]]}")
        ctx.stats["bagls_glottis_videos_checked"] += len(by_video)
    k = int(a["max_per_video"])
    picked = []
    for v in sorted(by_video):
        usable = []
        for f in by_video[v]:
            if not (f["boxes"][2] and f["boxes"][3]):
                ctx.stats["skip:vocal_fold_below_min_area"] += 1
            elif f["areas"][1] and not f["boxes"][1]:
                ctx.stats["skip:glottis_below_min_area"] += 1
            else:
                usable.append(f)
        chosen = pick_frames(usable, k)
        ctx.stats["skip:not_sampled"] += len(usable) - len(chosen)
        ctx.stats["videos_under_max_per_video"] += int(len(chosen) < k)
        picked += chosen
    ctx.stats["videos"] += len(by_video)
    ctx.stats["groups"] += len(set(group_of.values()))
    ctx.stats["frames"] += len(frames)
    ctx.stats["frames_glottis_closed"] += sum(1 for f in frames if not f["areas"][1])
    ctx.stats["odd_mask_px"] += sum(f["off"] for f in frames)
    ctx.stats["masks_with_odd_px"] += sum(1 for f in frames if f["off"])
    ctx.stats["masks_with_alpha_below_255"] += sum(1 for f in frames if f["alpha_low"])
    out = ctx.work / "masks"
    out.mkdir(parents=True, exist_ok=True)
    root = a["root"].rstrip("/")
    for f in sorted(picked, key=lambda f: f["n"]):
        lab, _, _ = label_map(masks / f"mask_{f['name']}", tol)
        mpath = out / f["name"]
        Image.fromarray(lab).save(mpath)
        present = [v for v in (1, 2, 3) if f["areas"][v]]
        boxes, box_labels = [], []
        for v in present:
            boxes += f["boxes"][v]
            box_labels += [values[v]] * len(f["boxes"][v])
        labels = sorted({values[v] for v in present})
        ctx.stats["boxes"] += len(boxes)
        ctx.stats.update(Counter(f"label:{lab_}" for lab_ in labels))
        rec = ctx.record(images / f["name"], f"{root}/BAGLS_image/{f['name']}", "train", mask=str(mpath),
                         mask_values={str(v): values[v] for v in present}, mask_labels=labels, labels=labels, boxes=boxes,
                         box_labels=box_labels, count=len(boxes), size=f["size"], group_override=group_of[f["v"]],
                         video_id=f["v"], frame=f["n"], bagls_frame=f["n"], glottal_area_px=f["areas"][1])
        rec["split"] = side_of[f["v"]]
        yield rec
