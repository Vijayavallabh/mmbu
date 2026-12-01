"""EVISAN adapter (registry evisan_sperm; download_group evisan): the audited, completely annotated frames only.

Release layout (verified 2026-11-30; member review in fetch_config evisan.extract): images/<n>.jpg and xml_file/<n>.xml for
n = 1..6000 (1200 x 936 frames; readme: the first 3,000 at 200x, the last 3,000 at 600x, an Olympus CX31; 'a continuous
video can be generated for every 1000 pictures', so six 1,000-frame sequences n = 1000(s-1)+1 .. 1000s), Pascal VOC boxes
on sperm heads named 'black' (82,349) or 'white' (5,113), 2-45 boxes per frame; readme.txt. The two test videos
(video/test_*.wmv) were never extracted.
The release is 'partially annotated' and marks no frame as complete, so the user decided (2026-12-01) on a completeness
audit with detection only on the frames found completely annotated. The audit (registry adapter_args.audit) kept
sequences 1 and 2 (200x) and rejected 3-6; within 1-2 it keeps every frame_step-th frame except the frames listed in
exclude_frames (a tracked sperm's box missing there or next to it), and crops a border band of `border` px from every
frame, where sperm cut by the frame edge are boxed in some frames and not in others.
Records: one per kept frame: the frame cropped to [border, W - border) x [border, H - border), written as PNG to
<raw>/_derived/frames/<n>.png (atomic rename); every box whose centre lies inside the crop, clipped to it, in crop
coordinates ([x, y, w, h] from the VOC corners), labelled by adapter_args.name_map (both XML names -> the one native
'sperm'); detection_ok true (the audited frames carry every sperm). A frame left without a box is skipped. Group = the
sequence ('sequence <s>'); no official split, so every frame is official train (split_default).
Anything unexpected (frame size, file name, an object name outside name_map, a box without corners, a listed frame outside
the kept sequences or off the step grid) raises.
"""
from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Iterator

from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.guard import assert_not_quarantined

SIZE = (1200, 936)                                        # every frame and every XML <size> (checked)


def read_xml(path: Path, n: int, name_map: dict) -> list[tuple[str, list[float]]]:
    """[(XML name, [xmin, ymin, xmax, ymax])] of one frame's VOC file; a name outside name_map or anything else
    unexpected raises."""
    root = ET.parse(path).getroot()
    if (root.findtext("filename") or "").strip() != f"{n}.jpg":
        raise AdapterError(f"evisan: {path.name} names {root.findtext('filename')!r}, expected '{n}.jpg'")
    size = (int(root.findtext("size/width") or 0), int(root.findtext("size/height") or 0))
    if size != SIZE:
        raise AdapterError(f"evisan: {path.name} size {size}, expected {SIZE}")
    out = []
    for o in root.iter("object"):
        name, bb = (o.findtext("name") or "").strip(), o.find("bndbox")
        if name not in name_map or bb is None:
            raise AdapterError(f"evisan: {path.name}: object {name!r} (names must be {sorted(name_map)} with a bndbox)")
        x0, y0, x1, y1 = (float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        if not (x1 > x0 and y1 > y0):
            raise AdapterError(f"evisan: {path.name}: degenerate box {[x0, y0, x1, y1]}")
        out.append((name, [x0, y0, x1, y1]))
    return out


def crop_boxes(objs: list, border: int, name_map: dict) -> tuple[list[list[float]], list[str], int]:
    """([x, y, w, h] in crop coordinates, native labels, boxes dropped) for the boxes whose centre lies inside the crop
    [border, W - border) x [border, H - border); kept boxes are clipped to it."""
    cx0, cy0, cx1, cy1 = border, border, SIZE[0] - border, SIZE[1] - border
    boxes, labels, dropped = [], [], 0
    for name, (x0, y0, x1, y1) in objs:
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        if not (cx0 <= mx < cx1 and cy0 <= my < cy1):
            dropped += 1
            continue
        ix0, iy0, ix1, iy1 = max(x0, cx0), max(y0, cy0), min(x1, cx1), min(y1, cy1)
        boxes.append([ix0 - cx0, iy0 - cy0, ix1 - ix0, iy1 - iy0])
        labels.append(name_map[name])
    return boxes, labels, dropped


def kept_frames(a: dict) -> list[tuple[int, int]]:
    """[(sequence, frame)] the audit keeps: every frame_step-th frame of each kept sequence minus exclude_frames."""
    step = int(a["frame_step"])
    seqs = {int(s): (int(r[0]), int(r[1])) for s, r in (a.get("sequences") or {}).items()}
    if not seqs or step < 1:
        raise AdapterError("evisan: adapter_args.sequences and frame_step are required")
    for s, (first, last) in seqs.items():
        if not (1 <= s <= 6 and first == 1000 * (s - 1) + 1 and first <= last <= 1000 * s):
            raise AdapterError(f"evisan: sequence {s} range {first}-{last} is not inside its 1,000 frames")
    grid = {(s, n) for s, (first, last) in seqs.items() for n in range(first, last + 1, step)}
    excl = {int(n) for n in a.get("exclude_frames") or []}
    stray = sorted(n for n in excl if not any(f == n for _, f in grid))
    if stray:
        raise AdapterError(f"evisan: exclude_frames {stray} are not frames the step grid would keep")
    return sorted((s, n) for s, n in grid if n not in excl)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    name_map = {str(k): str(v) for k, v in (a.get("name_map") or {}).items()}
    if not name_map or set(name_map.values()) - natives:
        raise AdapterError(f"evisan: adapter_args.name_map {name_map} must map onto the registry natives {sorted(natives)}")
    border = int(a.get("border", 0))
    if not 0 <= border < min(SIZE) // 4:
        raise AdapterError(f"evisan: border {border}")
    frames = kept_frames(a)
    ctx.stats["frames:excluded"] += len({int(n) for n in a.get("exclude_frames") or []})
    out_dir = ctx.raw / "_derived" / "frames"
    for s, n in frames:
        rel = f"images/{n}.jpg"
        split = ctx.official_split(rel)                   # no official split: split_default train
        if not ctx.usable(split):
            continue
        objs = read_xml(ctx.raw / "xml_file" / f"{n}.xml", n, name_map)
        boxes, labels, dropped = crop_boxes(objs, border, name_map)
        ctx.stats["boxes:border_dropped"] += dropped
        if not boxes:
            ctx.stats["skip:no_box"] += 1
            continue
        with Image.open(ctx.raw / rel) as im:
            if im.size != SIZE:
                raise AdapterError(f"evisan: {rel} is {im.size}, expected {SIZE}")
            crop = im.convert("RGB").crop((border, border, SIZE[0] - border, SIZE[1] - border))
        dst = out_dir / f"{n}.png"
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f".{n}.{os.getpid()}.tmp.png")
        crop.save(tmp)
        os.replace(tmp, dst)
        ctx.stats["boxes"] += len(boxes)
        ctx.stats[f"frames:sequence {s}"] += 1
        yield ctx.record(dst, rel, split, group_override=f"sequence {s}", labels=sorted(set(labels)), boxes=boxes,
                         box_labels=labels, size=list(crop.size), detection_ok=True, frame=n, sequence=s,
                         crop=[border, border, crop.size[0], crop.size[1]],
                         xml_names=dict(Counter(k for k, _ in objs)))
