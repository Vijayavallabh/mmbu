"""EndoVis 2017 Kidney Boundary Detection adapter (registry entry endovis2017_kbd, download_group endovis2017_kbd).

Release (verified 2026-11-30; member review in fetch_config endovis2017_kbd.extract): the organizers' training archives
kidney_1_4_training.zip and kidney_5_15_training.zip, extracted by data_engine.download --local into
<raw> = /home/prachh/work/mmbu/raw/endovis2017_kbd:
  mappings.json                  {"Instrument_Occlusion": 10, "Other_Occlusion": 20, "Kidney": 255}
  kidney_dataset_<N>/  (N = 1-15, the official training sequences)
    camera_calibration.txt
    left_frames/frame000.png ... frame099.png    1920 x 1080 RGB; camera image = the 1280 x 1024 window at (320, 28)
    ground_truth/frame000.png ... frame099.png   one label image per left frame, 1920 x 1080, 8-bit L (sequence 15: RGB
                                                 with R = G = B): 255 = the visible kidney boundary, 10 / 20 = the
                                                 boundary interpolated under an instrument / under other tissue
    right_frames/ (right eye) were never extracted.
The boundary is drawn about 3 px wide in the camera window (ridge width median 3, p90 7 on a sample of 60 frames). Over
all 1,500 label images (2026-11-30): median 3,413 boundary pixels per frame in the camera window, at most 32,345; 46
frames have none (kidney edge hidden or out of view) and 8 more have 70-198; 1,410 boundary pixels in all lie outside the
camera window and are lost to the crop; no label image holds a value other than 0, 10, 20 and 255.

Splits: training material only (Data page: '15x 100-frames sequences'; the test material, frames 100-149 of each
sequence and the sequences 16-20, was never fetched). A sequence above max_sequence (15) or a frame above max_frame (99)
would be test material: ctx.usable() rejects it from its name before any of its files is opened.

Labels: the label image is cropped to the camera window. Value 255 is the kidney boundary; 10 and 20 mark the boundary
where it is hidden (Data page: 'instrument occlusion where we provide a separate labelling and interpolate over the
occlusion'), which is not visible in the frame, so they are 0 here (registry adapter_args.occlusion_label); any other
value is counted (stats odd_value_px) and set to 0. A frame with fewer than min_boundary_px boundary pixels is skipped
(skip:no_visible_boundary: 54 frames, the 46 without a boundary pixel and 8 with a 70-198 px fragment). The thin
reference line is dilated by
dilate_px pixels on each side (9 px wide for the median line) so that it stays a solid, visible region at the 512-px
storage size, where masks are resized with nearest-neighbour sampling (0.4 x). Record: mask (1 = kidney boundary, the
dilated line), one box (the tight box of that mask), no count.

Groups: the recording session (endovis2017_common.session_group: one stereo calibration, shared with endovis2017_ris):
KBD 1-2 with RIS 1-2; KBD 5, 14 and 15 with RIS 4; KBD 3/4/10/11/13; KBD 6/7/8/9/12. No KBD frame is a copy or
near-copy of an RIS frame or of a frame of another KBD sequence (endovis2017_ris docstring). The EndoVis 2018 release
(registry endovis2018_rss, also holdout 0) repeats KBD 3, 4 and 11 frames 000-099 pixel for pixel and KBD 2 nearly, under
the same calibrations. adapter_args.holdout_frac is 0 (four sessions; holdout policy for small and overlap-prone sets):
every record is train.

Derived files: the camera window as JPEG q<jpeg_quality> 4:4:4 under <raw>/_derived/frames_q<jpeg_quality>/ and the
dilated boundary map under <raw>/_derived/boundary_<settings hash>/ (8-bit PNG), written by atomic rename; frames run in a
process pool of adapter_args.workers (at most 6).
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.endovis2017_common import (CROP_SIZE, MAX_WORKERS, crop_box, frame_number,
                                                            load_frame_window, read_gray_window, run_pool,
                                                            session_group, write_frame_jpeg, write_map)
from data_engine.guard import assert_not_quarantined

SEQ_RE = re.compile(r"^kidney_dataset_(?P<n>\d+)$")
BOUNDARY, OCCLUDED = 255, (10, 20)
CODE_VERSION = 1


def parse_sequence(name: str) -> int | None:
    m = SEQ_RE.match(name)
    return int(m.group("n")) if m else None


def item_split(seq: int, frame: int | None, max_sequence: int, max_frame: int) -> str:
    if 1 <= seq <= max_sequence and (frame is None or 0 <= frame <= max_frame):
        return "train"
    return "test"


def boundary_mask(g: np.ndarray, dilate_px: int) -> tuple[np.ndarray, int, int, int]:
    """(dilated boundary bool map, boundary px, occluded px, odd px) of one cropped label image."""
    line = g == BOUNDARY
    occluded = int(np.isin(g, OCCLUDED).sum())
    odd = int(((g != 0) & ~line & ~np.isin(g, OCCLUDED)).sum())
    n = int(line.sum())
    if dilate_px > 0 and n:
        line = ndimage.binary_dilation(line, structure=np.ones((3, 3), bool), iterations=int(dilate_px))
    return line, n, occluded, odd


def process_frame(job: dict) -> dict:
    st = Counter()
    rgb, md5 = load_frame_window(Path(job["frame_path"]))
    write_frame_jpeg(rgb, Path(job["frame_dst"]), job["jpeg_quality"])
    g, nongrey = read_gray_window(Path(job["label_path"]))
    st["non_grey_px"] += nongrey
    m, n, occ, odd = boundary_mask(g, job["dilate_px"])
    st["occluded_px_dropped"] += occ
    st["odd_value_px"] += odd
    out = {"seq": job["seq"], "frame": job["frame"], "md5": md5, "frame_dst": job["frame_dst"], "boundary_px": n,
           "stats": dict(st)}
    if n >= job["min_boundary_px"]:
        lm = m.astype(np.uint8)
        write_map(lm, Path(job["map_dst"]))
        ys, xs = np.nonzero(m.any(axis=1))[0], np.nonzero(m.any(axis=0))[0]
        out.update(map=job["map_dst"], box=[float(xs[0]), float(ys[0]), float(xs[-1] - xs[0] + 1), float(ys[-1] - ys[0] + 1)],
                   mask_px=int(m.sum()))
    return out


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    crop_box(a)
    max_seq, max_frame = int(a.get("max_sequence", 15)), int(a.get("max_frame", 99))
    label = a["boundary_label"]
    if label not in {lab["native"] for lab in ctx.entry["labels"]}:
        raise AdapterError(f"boundary_label {label!r} is not a registry native")
    if int(a.get("boundary_value", BOUNDARY)) != BOUNDARY:
        raise AdapterError(f"boundary_value {a.get('boundary_value')!r} differs from the release's {BOUNDARY}")
    mp = json.loads((ctx.raw / "mappings.json").read_text())
    if mp != {"Instrument_Occlusion": 10, "Other_Occlusion": 20, "Kidney": BOUNDARY}:
        raise AdapterError(f"mappings.json {mp} differs from the verified label values")
    s = {"dilate_px": int(a.get("dilate_px", 3)), "min_boundary_px": int(a.get("min_boundary_px", 200))}
    quality = int(a.get("jpeg_quality", 95))
    derived = ctx.raw / a.get("derived_dir", "_derived")
    key = hashlib.sha1(json.dumps({"code": CODE_VERSION, **s}, sort_keys=True).encode()).hexdigest()[:8]
    frames_dir, maps_dir = derived / f"frames_q{quality}", derived / f"boundary_{key}"
    jobs, groups = [], {}
    for d in sorted((p for p in ctx.raw.iterdir() if p.is_dir() and p.name.startswith("kidney_dataset")),
                    key=lambda p: (parse_sequence(p.name) is None, parse_sequence(p.name) or 0, p.name)):
        seq = parse_sequence(d.name)
        if seq is None:
            ctx.stats[f"skip:unexpected_folder:{d.name}"] += 1
            continue
        if not ctx.usable(item_split(seq, None, max_seq, max_frame)):
            continue
        assert_not_quarantined(d)
        if d.resolve().parent != ctx.raw.resolve():
            raise AdapterError(f"{d} resolves outside {ctx.raw}")
        groups[seq] = session_group(a.get("sessions"), "kbd", seq, d)
        for fp in sorted((d / "left_frames").glob("*.png")):
            f = frame_number(fp.name)
            if f is None:
                ctx.stats["skip:unexpected_frame_name"] += 1
                continue
            if not ctx.usable(item_split(seq, f, max_seq, max_frame)):
                continue
            lp = d / "ground_truth" / fp.name
            if not lp.is_file():
                raise AdapterError(f"{lp} is missing (layout drift)")
            jobs.append({**s, "seq": seq, "frame": f, "frame_path": str(fp), "label_path": str(lp),
                         "frame_dst": str(frames_dir / d.name / f"frame{f:03d}.jpg"),
                         "map_dst": str(maps_dir / d.name / f"frame{f:03d}.png"), "jpeg_quality": quality})
    seen: set[str] = set()
    for r in run_pool(process_frame, jobs, int(a.get("workers", MAX_WORKERS))):
        ctx.stats.update(r["stats"])
        ctx.stats["frames"] += 1
        rel = f"kidney_dataset_{r['seq']}/left_frames/frame{r['frame']:03d}.png"
        if r["md5"] in seen:
            ctx.stats["skip:duplicate_frame"] += 1
            continue
        seen.add(r["md5"])
        if "map" not in r:
            ctx.stats["skip:no_visible_boundary"] += 1
            continue
        yield ctx.record(Path(r["frame_dst"]), rel, "train", group_override=groups[r["seq"]], labels=[],
                         boxes=[r["box"]], box_labels=[label], mask=r["map"], mask_values={"1": label},
                         mask_labels=[label], count=None, size=list(CROP_SIZE), sequence=r["seq"], frame=r["frame"])
