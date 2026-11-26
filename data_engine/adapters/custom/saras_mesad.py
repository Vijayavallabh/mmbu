"""SARAS-MESAD MESAD-Real adapter (registry entry saras_mesad_real, download_group saras_mesad).

Layout (verified 2026-11-26): <raw>/_fetch/gdrive/mesad-real.zip (2,100,814,949 bytes, sha256 bafbb317..., the official
Drive file 1XJcHoLDqy6Ck70e8PADVfuN5SedJ9AIZ fetched by data_engine.download -> fetchers.gdrive_fetch). The gdrive
fetcher does not extract archives, so members are read in place. The central directory has 76,177 entries: 7 folders,
mesad-real/{train,val}/images/<realS_frame_F>.jpg and, per frame, mesad-real/{train,val}/annotations/<stem>.bboxes.tsv
and <stem>.bboxes.labels.tsv. train/ holds 23,366 frames of the sessions real1 (4,573), real2 (4,603) and real4
(14,190); val/ holds 2,024 frames of real3. check_listing() verifies all this from the member NAMES before any member is
opened: any other member (e.g. a test folder), a frame without its three files, a session in both folders, or folder
frame counts other than adapter_args.expected_frames raise. The official test images and labels are separate Drive
files and were never fetched.

Splits: the folder (train/ = official train, val/ = official validation), decided from the member name before the
member is opened. split.use [train, val]: the validation frames are yielded with official_split 'val' and are never
trained on (build_shards keeps official train only); they serve evaluation.

Annotations: '<stem>.bboxes.tsv' rows 'x1<TAB>y1<TAB>x2<TAB>y2' in integer pixels of the 720 x 576 frame (x2 and y2
reach 720 and 576, so they are exclusive) and '<stem>.bboxes.labels.tsv' with one action label per row in the same
order: the 21 registry natives verbatim (e.g. 'CuttingTissue'). Different row counts, a label outside the registry, a
box outside the frame or a degenerate box raise. Boxes are [x1, y1, x2 - x1, y2 - y1]; 1-4 per training frame (1-5 in
val), so max_boxes (10) never truncates.
Overlap (adapter_args.overlap_iou 0.5, registry rule): a box whose IoU with any other box of its frame is >= 0.5 shows
two actions in one place and is dropped (stat dropped_box:overlap); such a frame's box list is incomplete
(detection_ok false), and a frame left without a box is skipped (skip:all_boxes_overlap). Measured 2026-11-26: 44 boxes
in 22 training frames and 2 boxes in 1 validation frame, always two different actions, each frame losing all its boxes.

Groups and holdout (user ruling 2026-11-26, registry batch 4 item 4e): group = '<session>_b<frame // block_frames>'
(block_frames 300, i.e. 5 minutes at 1 fps). core's group hash (holdout_frac) holds out whole blocks; with
neighbour_buffer k, the k blocks before and after each held-out block of the same session are skipped in TRAIN (stat
skip:neighbour_buffer), so no training frame is within one block of a held-out frame. Validation frames are never
trained on and keep all their blocks.

Frames: the JPEG member of each yielded frame is copied byte for byte (CRC-checked by zipfile) to
<raw>/_derived/frames/<split>/<stem>.jpg once (atomic rename; an existing copy of the member's size is reused).
Records: image = that copy, relpath = the member name, labels = the sorted set of box labels, boxes, box_labels,
count None (actions are not object counts), size from the JPEG header, session, frame.
"""
from __future__ import annotations

import os
import re
import zipfile
from collections import Counter
from pathlib import Path
from typing import Iterator

from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.guard import assert_not_quarantined

ARCHIVE = "_fetch/gdrive/mesad-real.zip"
ROOT = "mesad-real"
MEMBER = re.compile(r"^mesad-real/(?P<split>train|val)/(?:images/(?P<img>real\d+_frame_\d+)\.jpg|"
                    r"annotations/(?P<ann>real\d+_frame_\d+)\.bboxes(?P<lab>\.labels)?\.tsv)$")
FOLDERS = {f"{ROOT}/", *(f"{ROOT}/{s}/{p}" for s in ("train", "val") for p in ("", "images/", "annotations/"))}
STEM = re.compile(r"^(?P<session>real\d+)_frame_(?P<frame>\d+)$")


# ---- pure helpers (unit-tested) ---------------------------------------------------------------------------------
def check_listing(names: list[str], expected: dict | None = None) -> dict[str, list[str]]:
    """{split: sorted frame stems} from the archive's member names alone. Raises on any member outside the layout, a
    frame missing one of its three files, a session in both splits, or frame counts other than `expected`."""
    parts: dict[tuple[str, str], set[str]] = {}
    for n in names:
        if n in FOLDERS:
            continue
        m = MEMBER.match(n)
        if not m:
            raise AdapterError(f"saras_mesad: unexpected archive member {n!r}")
        stem = m["img"] or m["ann"]
        kind = "jpg" if m["img"] else ("labels" if m["lab"] else "boxes")
        parts.setdefault((m["split"], stem), set()).add(kind)
    bad = sorted(k for k, v in parts.items() if v != {"jpg", "boxes", "labels"})
    if bad:
        raise AdapterError(f"saras_mesad: {len(bad)} frame(s) without image + boxes + labels, e.g. {bad[:3]}")
    out: dict[str, list[str]] = {}
    for split, stem in sorted(parts):
        out.setdefault(split, []).append(stem)
    sessions = {s: {STEM.match(x)["session"] for x in v} for s, v in out.items()}
    if len(sessions) > 1 and set.intersection(*sessions.values()):
        raise AdapterError(f"saras_mesad: sessions in both splits: {sorted(set.intersection(*sessions.values()))}")
    for split, n in (expected or {}).items():
        if len(out.get(split, [])) != int(n):
            raise AdapterError(f"saras_mesad: {split}/ holds {len(out.get(split, []))} frames, expected {n}")
    return out


def parse_boxes(box_text: str, label_text: str, size: tuple[int, int]) -> list[tuple[list[float], str]]:
    """[(box [x, y, w, h], label)] from the two TSV texts; raises on a row-count mismatch, a malformed row, a
    degenerate box or a box outside the frame."""
    rows = [r for r in box_text.splitlines() if r.strip()]
    labels = [lab.strip() for lab in label_text.splitlines() if lab.strip()]
    if len(rows) != len(labels):
        raise AdapterError(f"{len(rows)} box rows but {len(labels)} labels")
    w, h = size
    out = []
    for r, lab in zip(rows, labels):
        f = r.split("\t")
        if len(f) != 4:
            raise AdapterError(f"malformed box row {r!r}")
        x1, y1, x2, y2 = (float(v) for v in f)
        if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
            raise AdapterError(f"box {r!r} degenerate or outside the {w} x {h} frame")
        out.append(([x1, y1, x2 - x1, y2 - y1], lab))
    return out


def iou(a, b) -> float:
    """IoU of two [x, y, w, h] boxes."""
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def drop_overlaps(items: list[tuple[list[float], str]], max_iou: float) -> tuple[list[tuple[list[float], str]], int]:
    """(boxes whose IoU with every other box of the frame is < max_iou, number dropped)."""
    keep = [it for i, it in enumerate(items)
            if all(iou(it[0], other[0]) < max_iou for j, other in enumerate(items) if j != i)]
    return keep, len(items) - len(keep)


def block_group(stem: str, block_frames: int) -> tuple[str, str, int, int]:
    """(group, session, frame, block) of a frame stem 'real4_frame_1956' -> ('real4_b6', 'real4', 1956, 6)."""
    m = STEM.match(stem)
    if not m:
        raise AdapterError(f"unparsed frame stem {stem!r}")
    frame = int(m["frame"])
    block = frame // block_frames
    return f"{m['session']}_b{block}", m["session"], frame, block


# ---- adapter ----------------------------------------------------------------------------------------------------
def _copy_member(z: zipfile.ZipFile, name: str, dst: Path) -> None:
    info = z.getinfo(name)
    if dst.exists() and dst.stat().st_size == info.file_size:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.stem}.{os.getpid()}.tmp{dst.suffix}")
    try:
        with z.open(info) as src, open(tmp, "wb") as out:      # zipfile checks the CRC-32 at the end of the member
            while True:
                chunk = src.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
        if tmp.stat().st_size != info.file_size:
            raise AdapterError(f"{name}: {tmp.stat().st_size} bytes written, expected {info.file_size}")
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    archive = ctx.raw / a.get("archive", ARCHIVE)
    if not archive.is_file():
        raise AdapterError(f"{archive} is missing; run `uv run python -m data_engine.download {ctx.entry['id']}`")
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    block_frames = int(a.get("block_frames", 300))
    buffer = int(a.get("neighbour_buffer", 1))
    max_iou = float(a.get("overlap_iou", 0.5))
    max_boxes = int(a.get("max_boxes", 10))
    derived = ctx.raw / "_derived" / "frames"
    with zipfile.ZipFile(archive) as z:
        frames = check_listing(z.namelist(), a.get("expected_frames"))
        for split, stems in sorted(frames.items()):
            if not ctx.usable(split):                    # decided from the folder name; no member of it is opened
                continue
            blocks = {}
            for stem in stems:
                g, session, frame, block = block_group(stem, block_frames)
                blocks[(session, block)] = g
            held = {k for k, g in blocks.items() if ctx.assign(g) == "holdout"}
            buffered = set()
            if split == "train" and buffer:
                for session, block in held:
                    buffered |= {(session, block + d) for d in range(-buffer, buffer + 1) if d} - held
            ctx.stats[f"blocks:{split}"] += len(blocks)
            ctx.stats[f"blocks_holdout:{split}"] += len(held)
            for stem in stems:
                g, session, frame, block = block_group(stem, block_frames)
                if (session, block) in buffered:
                    ctx.stats["skip:neighbour_buffer"] += 1
                    continue
                base = f"{ROOT}/{split}"
                member = f"{base}/images/{stem}.jpg"
                dst = derived / split / f"{stem}.jpg"
                _copy_member(z, member, dst)
                with Image.open(dst) as im:
                    size = (int(im.size[0]), int(im.size[1]))
                items = parse_boxes(z.read(f"{base}/annotations/{stem}.bboxes.tsv").decode("utf-8"),
                                    z.read(f"{base}/annotations/{stem}.bboxes.labels.tsv").decode("utf-8"), size)
                unknown = sorted({lab for _, lab in items} - natives)
                if unknown:
                    raise AdapterError(f"{stem}: labels outside the registry {unknown}")
                keep, dropped = drop_overlaps(items, max_iou)
                ctx.stats["dropped_box:overlap"] += dropped
                if not keep:
                    ctx.stats["skip:all_boxes_overlap"] += 1
                    continue
                if len(keep) > max_boxes:
                    raise AdapterError(f"{stem}: {len(keep)} boxes > max_boxes {max_boxes}")
                box_labels = [lab for _, lab in keep]
                yield ctx.record(dst, member, split, labels=sorted(set(box_labels)), boxes=[b for b, _ in keep],
                                 box_labels=box_labels, count=None, size=list(size), detection_ok=dropped == 0,
                                 group_override=g, session=session, frame=frame)
