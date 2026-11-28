"""VISEM-Tracking adapter (registry entry visem_tracking, download_group visem_tracking).

Layout (verified 2026-11-27): the authors' HF zip VISEM_tracking.zip is never stored. data_engine.download (fetch_config
visem_tracking.hf.range_members) streamed only the members on fetch_lists/visem_tracking_members.json, CRC-checked, to their
member paths below <raw>:
  VISEM_Tracking_Train_v4/Train/<id>/images/<id>_frame_<N>.jpg   475 frames, 640 x 480 RGB JPEG
  VISEM_Tracking_Train_v4/Train/<id>/labels/<id>_frame_<N>.txt   their YOLO label files
for the 16 training ids of adapter_args.train_videos and N % frame_step == 0 (frame_step 50, one frame per second of the
1,440-1,500-frame videos; 30 frames per video, 29 for video 35 (1,440 frames), 26 for video 23, whose frames 823-972 and
1084-1107 (174 frames, the grid frames 850, 900, 950 and 1100 among them) have no label file). No member of the validation
videos 52, 54, 60 and 82, no unlabelled clip and no CSV was transferred (member review:
<raw>/_downloads/VISEM_tracking.zip.members.txt).

Guards, decided before any image or label is opened: a file below the raw dir that matches adapter_args.never_open (the
validation ids as path components, the clip folders, the per-frame count CSV) raises; Train/ may hold only folders of
train_videos (any other folder raises, a validation folder included); each folder holds only images/ and labels/ with
<id>_frame_<N>.jpg / .txt names on the frame_step grid, and every frame has its label file (otherwise it raises).

Labels: YOLO lines '<class> <x_center> <y_center> <width> <height>' normalised to the frame; class ids mapped by
adapter_args.label_values ('0' sperm, '1' sperm cluster, '2' small or pinhead sperm; any other id raises); boxes in pixels
[(xc - w / 2) W, (yc - h / 2) H, w W, h H], clipped to the frame. Measured on the 475 frames: 10,826 boxes (0: 10,183, 1:
365, 2: 278), 1-70 per frame (median 21), class 0 in 471 frames (more than 10 in 319), classes 1 and 2 in 158 and 185
frames with at most 4 per frame.
detection_ok: a record is a detection item only when the class it is balanced on (build_shards.class_key: its rarest
label; '1' or '2' wherever present, since '0' is in nearly every frame) has at most detection_k (10) boxes, i.e. every
frame with a cluster or a pinhead box, and sperm-only frames with at most 10 sperm.

Groups: the video id (one video = one participant), so a video takes one side of core's group-hash holdout (keyed by
'visem_tracking'). With 16 training videos the hash could hold out none: the adapter raises unless at least one training
video is held out and at least one trains. adapter_args.holdout_frac 0.15 (registry split.notes, 2026-11-28) holds out
videos 29 and 47 (60 frames, all three classes present); the default 0.08 held out video 29 alone, without any small or
pinhead sperm box.
"""
from __future__ import annotations

import fnmatch
import os
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

from PIL import Image

from data_engine.adapters.core import AdapterError, Context, clip_box
from data_engine.guard import assert_not_quarantined

TRAIN_DIR = "VISEM_Tracking_Train_v4/Train"
FRAME = re.compile(r"^(?P<v>\d+)_frame_(?P<n>\d+)\.(?P<ext>jpg|txt)$")


def forbidden_files(raw: Path, never_open) -> list[str]:
    """Relative paths below raw (except _derived/) that match a never_open glob, by name or path; names only."""
    hits = []
    for dirpath, dirnames, filenames in os.walk(raw):
        if Path(dirpath) == raw and "_derived" in dirnames:
            dirnames.remove("_derived")
        for fn in filenames:
            rel = Path(dirpath, fn).relative_to(raw).as_posix()
            if any(fnmatch.fnmatch(rel, g) or fnmatch.fnmatch(rel, g.rstrip("/") + "/*") for g in never_open):
                hits.append(rel)
    return sorted(hits)


def list_frames(root: Path, train: set[int], step: int) -> list[tuple[int, int, Path, Path]]:
    """[(video, frame, jpg, txt)] below root (= <raw>/VISEM_Tracking_Train_v4/Train) in video and frame order; raises on
    layout drift (see the module docstring)."""
    out = []
    for d in sorted(root.iterdir(), key=lambda p: (len(p.name), p.name)):
        if not d.is_dir() or not d.name.isdigit() or int(d.name) not in train:
            raise AdapterError(f"visem_tracking: {d.relative_to(root.parent.parent)} is not a training video folder "
                               "(only adapter_args.train_videos may be on disk)")
        v = int(d.name)
        subs = sorted(p.name for p in d.iterdir())
        if subs != ["images", "labels"]:
            raise AdapterError(f"visem_tracking: {d.name}/ holds {subs}, expected exactly images/ and labels/")
        names = {}
        for sub, ext in (("images", "jpg"), ("labels", "txt")):
            found = {}
            for p in (d / sub).iterdir():
                m = FRAME.match(p.name)
                if not m or int(m["v"]) != v or m["ext"] != ext or int(m["n"]) % step:
                    raise AdapterError(f"visem_tracking: unexpected member {p.relative_to(root)}")
                found[int(m["n"])] = p
            names[sub] = found
        if set(names["images"]) != set(names["labels"]):
            raise AdapterError(f"visem_tracking: video {v}: frames and label files differ "
                               f"({sorted(set(names['images']) ^ set(names['labels']))[:5]})")
        out += [(v, n, names["images"][n], names["labels"][n]) for n in sorted(names["images"])]
    return out


def parse_yolo(path: Path, lv: dict, width: int, height: int) -> tuple[list[list[float]], list[str]]:
    boxes, labels = [], []
    for k, line in enumerate(path.read_text().splitlines()):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            raise AdapterError(f"visem_tracking: {path.name} line {k + 1} has {len(parts)} fields, expected 5")
        if parts[0] not in lv:
            raise AdapterError(f"visem_tracking: {path.name} line {k + 1}: class id {parts[0]!r} not in label_values")
        xc, yc, w, h = (float(v) for v in parts[1:])
        boxes.append(clip_box([(xc - w / 2) * width, (yc - h / 2) * height, w * width, h * height], width, height))
        labels.append(lv[parts[0]])
    return boxes, labels


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    hits = forbidden_files(ctx.raw, a.get("never_open") or [])
    if hits:
        raise AdapterError(f"visem_tracking: validation / unlabelled material on disk (never fetched): {hits[:5]}")
    if not ctx.usable("train"):              # the training videos are official train, decided before anything is listed
        return
    train = {int(v) for v in a["train_videos"]}
    lv = {str(k): v for k, v in (a.get("label_values") or {}).items()}
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    if not lv or any(v not in natives for v in lv.values()):
        raise AdapterError(f"visem_tracking: label_values must map class ids to registry natives, got {lv}")
    step, k_max = int(a.get("frame_step", 50)), int(a.get("detection_k", 10))
    frames = list_frames(ctx.raw / TRAIN_DIR, train, step)
    records = []
    for v, n, jpg, txt in frames:
        with Image.open(jpg) as im:
            size = im.size
        boxes, labels = parse_yolo(txt, lv, *size)
        drop = [k for k, b in enumerate(boxes) if b[2] < 1 or b[3] < 1]
        if drop:
            ctx.stats["skip_object:degenerate_box"] += len(drop)
            boxes = [b for k, b in enumerate(boxes) if k not in drop]
            labels = [lab for k, lab in enumerate(labels) if k not in drop]
        if not boxes:
            ctx.stats["skip:no_annotations"] += 1
            continue
        counts = Counter(labels)
        rare = [lv[c] for c in ("1", "2") if c in lv and lv[c] in counts]     # cluster / pinhead: the rarer classes
        balanced_on = rare[0] if rare else sorted(counts)[0]
        detection_ok = counts[balanced_on] <= k_max
        ctx.stats[f"detection_ok:{detection_ok}"] += 1
        for lab, c in counts.items():
            ctx.stats[f"boxes:{lab}"] += c
        ctx.stats[f"frames:video_{v}"] += 1
        records.append(ctx.record(jpg, jpg.relative_to(ctx.raw).as_posix(), "train", labels=sorted(counts), boxes=boxes,
                                  box_labels=labels, size=list(size), group_override=str(v), video=v, frame=n,
                                  detection_ok=detection_ok))
    sides = {r["group"]: r["split"] for r in records}
    if records and set(sides.values()) != {"train", "holdout"}:
        raise AdapterError(f"visem_tracking: the group-hash holdout puts every training video on one side ({sides}); "
                           "raise adapter_args.holdout_frac")
    ctx.stats["videos_holdout"] = sum(s == "holdout" for s in sides.values())
    ctx.stats["videos_train"] = sum(s == "train" for s in sides.values())
    yield from records
