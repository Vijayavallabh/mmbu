"""Tryp adapter (registry tryp_trypanosome_dic and tryp_trypanosome_phase; download_group tryp).

Release: figshare 22825787 v1, Tryp.zip (4,649,777,630 bytes, md5 c8aec0e8...; Anzaku ET et al., 'Tryp: a dataset of
microscopy images of unstained thick blood smears for trypanosome detection', Sci Data 10:716, 2023): frames of videos of
unstained thick blood smears of Trypanosoma brucei brucei-infected mice, partitioned train / validation / test (plus 93
negative frames and the source videos), with YOLO label files (class 0, named 'tryp' in the authors' YOLOv7 data config)
and MS COCO json per partition. Only the official training partition is fetched (fetch_lists/tryp_members.json, by HTTP
range requests): Tryp/positive_images/train/{images/<video>_<frame>.jpg, labels/<video>_<frame>.txt, train.json}.

Two entries, one per microscope, so that each metadata card is right (paper Table 1): the IX83 inverted microscope (40x,
DIC, built-in capture, 1,360 x 1,024 frames) and the CKX53 microscope (20x, phase contrast, phone at the eyepiece,
1,920 x 1,080 or 720 x 404 frames). adapter_args.microscope selects the entry's frames by frame size; any other size raises,
and every video's frames must share one size.

Excluded frames (adapter_args.exclude_frames, frame stem -> reason; both entries list the same frames): a listed frame
yields no record in either entry and is left out of its video's size check. The release has one (build of 2026-12-07):
positive_video_028_0000, a 1,360 x 1,024 frame whose content is the phase-contrast field of video 028 (whose 29 other
frames are CKX53 720 x 404 frames), so its size would wrongly put it in the IX83 DIC entry. A listed frame that is not in
the training partition raises.

Checks before any image is read (all raise AdapterError): official validation / test / negative / video material or the
archive below <raw> or <raw>/_downloads (adapter_args.never_open); the training folder's files are exactly the member list's;
every label line is '0 cx cy w h' with normalized values in [0, 1] and w, h > 0. After the pass: the entry's frame count must
equal adapter_args.expected_frames (paper Table 2 by resolution; frames are counted by size, excluded frames included, as
the paper counts them).

Records: one per frame of the entry's microscope with at least one box: labels ['tryp'], boxes in pixels, count = number of
boxes (the label files hold every parasite of the frame, paper: 'bounding box annotations for tightly enclosed regions
containing the parasite'). Groups: the video (positive_video_<NNN>); the holdout hash is keyed by the download group, so
both entries hold out the same videos.
Tiny boxes (adapter_args.min_box_px, default 0): a box whose longer side is under min_box_px pixels is dropped (stats
drop:tiny_box) and the frame keeps its other boxes; the count is the number of kept boxes. Build of 2026-12-07: 29 of the
27,489 training boxes have both sides under 5.2 px (single clicks on background, tier-A view), while every other box is at
least 11.9 px long; 21 of the 29 are under 1 px on a side and would otherwise invalidate their whole frame.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

from data_engine.adapters.core import AdapterError, Context, image_size
from data_engine.guard import assert_not_quarantined

TRAIN = "Tryp/positive_images/train"
MEMBERS = Path(__file__).resolve().parents[2] / "fetch_lists" / "tryp_members.json"      # data_engine/fetch_lists
FRAME = re.compile(r"^(?P<video>positive_video_\d{3})_\d{4,8}$")
MICROSCOPES = {"IX83": {(1360, 1024)}, "CKX53": {(1920, 1080), (720, 404)}}
NATIVE = "tryp"


def expected_names(path: Path = MEMBERS) -> set[str]:
    data = json.loads(path.read_text())
    return {n for n in data["members"] if not n.endswith("/")}


def check_layout(raw: Path, never_open: list[str], members: set[str]) -> Path:
    for name in never_open:
        for base in (raw, raw / "_downloads"):
            if (base / name).exists():
                raise AdapterError(f"tryp: {base / name} is outside the official training partition, never read")
    base = raw / TRAIN
    on_disk = {p.relative_to(raw).as_posix() for d in ("images", "labels") for p in (base / d).iterdir()}
    on_disk |= {f"{TRAIN}/train.json"} if (base / "train.json").is_file() else set()
    others = {p.name for p in base.iterdir()} - {"images", "labels", "train.json"}
    if on_disk != members or others:
        raise AdapterError(f"tryp: {base} differs from the member list: extra {sorted((on_disk - members) | others)[:3]}, "
                           f"missing {sorted(members - on_disk)[:3]}")
    return base


def read_boxes(path: Path, w: int, h: int) -> list[list[float]]:
    boxes = []
    for line in path.read_text().splitlines():
        vals = line.split()
        if not vals:
            continue
        if len(vals) != 5 or vals[0] != "0":
            raise AdapterError(f"tryp: {path.name}: label line {line!r} is not '0 cx cy w h'")
        cx, cy, bw, bh = (float(v) for v in vals[1:])
        if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
            raise AdapterError(f"tryp: {path.name}: label line {line!r} is not normalized")
        x0, y0 = max(0.0, (cx - bw / 2) * w), max(0.0, (cy - bh / 2) * h)
        x1, y1 = min(float(w), (cx + bw / 2) * w), min(float(h), (cy + bh / 2) * h)
        boxes.append([x0, y0, x1 - x0, y1 - y0])
    return boxes


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    if [lab["native"] for lab in ctx.entry["labels"]] != [NATIVE]:
        raise AdapterError(f"tryp: the registry's natives must be [{NATIVE!r}] (the authors' YOLO class name)")
    scope = str(a["microscope"])
    if scope not in MICROSCOPES:
        raise AdapterError(f"tryp: adapter_args.microscope {scope!r} not in {sorted(MICROSCOPES)}")
    if not ctx.usable("train"):                        # only the official training partition is on disk
        return
    base = check_layout(ctx.raw, list(a.get("never_open") or []), expected_names())
    excluded = {str(k): str(v) for k, v in (a.get("exclude_frames") or {}).items()}
    absent = sorted(set(excluded) - {p.stem for p in (base / "images").iterdir()})
    if absent:
        raise AdapterError(f"tryp: adapter_args.exclude_frames names frames outside the training partition: {absent[:3]}")
    min_box = float(a.get("min_box_px") or 0)
    sizes_by_video: dict[str, set] = defaultdict(set)
    n = 0
    for img in sorted((base / "images").iterdir()):
        stem = img.stem
        m = FRAME.match(stem)
        if not m or img.suffix != ".jpg":
            raise AdapterError(f"tryp: unexpected frame name {img.name!r}")
        assert_not_quarantined(img)
        w, h = image_size(img)
        scopes = [k for k, v in MICROSCOPES.items() if (w, h) in v]
        if not scopes:
            raise AdapterError(f"tryp: {img.name} is {w} x {h}, a size of neither microscope (paper Table 1)")
        if stem in excluded:                           # counted by its size, as Table 2 counts it; no record in any entry
            n += scopes[0] == scope
            ctx.stats["skip:excluded_frame"] += 1
            continue
        sizes_by_video[m["video"]].add((w, h))
        if len(sizes_by_video[m["video"]]) > 1:
            raise AdapterError(f"tryp: video {m['video']} has frames of sizes {sorted(sizes_by_video[m['video']])}")
        if scopes[0] != scope:
            ctx.stats[f"other_microscope:{scopes[0]}"] += 1
            continue
        boxes = read_boxes(base / "labels" / f"{stem}.txt", w, h)
        n += 1
        ctx.stats[f"size:{w}x{h}"] += 1
        kept = [b for b in boxes if max(b[2], b[3]) >= min_box]
        if len(kept) < len(boxes):
            ctx.stats["drop:tiny_box"] += len(boxes) - len(kept)
            ctx.stats["frames_with_tiny_box"] += 1
            if not kept:
                ctx.stats["skip:only_tiny_boxes"] += 1
                continue
        boxes = kept
        if not boxes:
            ctx.stats["skip:no_boxes"] += 1
            continue
        ctx.stats["boxes"] += len(boxes)
        yield ctx.record(img, f"{TRAIN}/images/{img.name}", "train", labels=[NATIVE], boxes=boxes,
                         box_labels=[NATIVE] * len(boxes), count=len(boxes), size=[w, h], group_override=m["video"])
    if n != int(a["expected_frames"]):
        raise AdapterError(f"tryp: {n} {scope} training frames; the paper's Table 2 gives {a['expected_frames']}")
