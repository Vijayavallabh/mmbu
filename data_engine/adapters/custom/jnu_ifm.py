"""JNU-IFM adapter (registry entries jnu_ifm_structures and jnu_ifm_frame_category; download_group jnu_ifm).

Layout (verified 2026-11-27 on figshare 14371652 v2 us_data.zip, md5 as registered, extracted by data_engine.download;
its central directory, read by range requests before the download, lists exactly these 18,750 files), below <raw>/:
  us_data/<video>/                    78 folders, video = <yyyymmdd>T<hhmmss>; each holds exactly frame_label.csv,
                                      image/, mask/ and mask_enhance/
  us_data/<video>/image/<video>_<frame>.png        6,224 frames, 1295 x 1026, 8-bit L
  us_data/<video>/mask/<video>_<frame>_mask.png    one per frame, same size, 8-bit L, values 0 / 7 (SP) / 8 (Head)
  us_data/<video>/mask_enhance/                    RGB renderings of the masks: never listed or opened (name check only)
  us_data/<video>/frame_label.csv     CRLF; header ',frame_id,frame_label' (an unnamed pandas index column, not 0..n-1 in
                                      20190909T161601, ignored); one row per frame: frame_id = <frame>, frame_label 3-6
  _downloads/readme.txt               the record's README (layout, mask values, label codes)
The release names the label file framelabel.csv in its readme; the files are frame_label.csv (the data article's name).
Frames are every 10th video frame, except video 20200103T102623 (patient 50), which holds every frame (0, 1, 2, ...).
The release has no official split and no test material: every frame is official 'train', decided before any file is
opened. Every video folder must be a key of adapter_args.patient_videos (corrigendum Table 1) and every listed video must
be on disk; any other entry in us_data/ or in a video folder, a frame without its CSV row or mask (or the reverse), a
duplicate frame id, a label code outside label_values or a mask value outside {0, 7, 8} raises.

Masks (measured on all 6,224): every present structure is one 8-connected component (at least 8,201 px for SP and
65,331 px for Head) plus, in 109 frames, 138 specks of 1-2 px (31 SP, 107 Head). Components under min_area (64) px are
erased; a frame whose mask changes is written once to <raw>/_derived/masks_a<min_area>/<video>_<frame>_mask.png (atomic
rename; a new setting gets a new folder), the others keep the raw mask. Three raw masks disagree with their frame label
only through such specks (20190909T161601 frames 69 and 79: label None with one SP pixel; 20191115T112747 frame 169:
OnlySP with one Head pixel); after cleaning, the structures present equal the frame label in every frame (consistency
check: code 3 = neither, 4 = SP only, 5 = Head only, 6 = both). A frame whose cleaned mask still disagrees with its label
yields no record in either entry (skip:label_mask_conflict; 0 measured): mask and label are both native, so neither
overrides the other.

Duplicates: byte-identical frames (md5) yield one record, the first in (video, frame) order, when their labels agree and
every structure's cleaned masks overlap with IoU >= dup_min_iou (0.5); otherwise none of the copies does
(skip:duplicate_conflict). Copies in two patients would contradict the corrigendum table and raise. Measured: only
20200103T102623 frames 317 = 320, 318 = 321, 319 = 322 (SP+Head, IoU >= 0.998), so frames 320-322 are skipped
(skip:duplicate_frame, 3) in both entries; no cross-patient copy or near-copy (the closest cross-patient frames, long
hash 0.139, are blank probe-lifted None frames).

Overlay frames (adapter_args.skip_frames; audit 2026-11-28): 18 frames carry a burned-in Android toast across the centre of
the scan, a light-grey box with the file path '/storage/emulated/0/SonoiQ/Video/<timestamp>__B_产科.mp4' of the
previous recording over the anatomy: all 9 frames of 20190904T101559 (patient 02, frames 0-79; the toast names
20190904T101526, which is not in the release) and the first 9 of the 76 frames of 20190918T123437 (patient 14, frames
0-79; the toast names the patient's other video 20190918T123342). They yield no record in either entry
(skip:listed_overlay), decided from (video, frame) before the frame or its mask is read, and they take no part in the
duplicate check. Every listed frame must be on disk (else the list is stale and raises). Measured 2026-11-28 by a
normalized cross-correlation search of every whole frame (quarter resolution) for the toast box of 20190904T101559 frame
0 (rows 466-556, columns 208-688): the 18 frames score 0.94-1.00 (frame 79 of each video, fading but legible, 0.98 and
0.94), every other frame at most 0.64 (bright anatomy edges; frame 89 of 20190918T123437, the next one, 0.40: the toast
is gone; inspected). Patient 02 has no other video, so it gives no record.

Groups: the patient, f'patient{NN}' with NN from patient_videos (51 patients, 1-3 videos each). Core's holdout hash is
keyed by the download group 'jnu_ifm', so both entries hold out the same patients: 04, 07, 19, 29 and 31 (419 frames:
None 40, OnlySP 74, OnlyHead 66, SP+Head 239, equal to corrigendum Table 1).

Records. frame_category: one per frame, labels [label_values[code]]: None 1,022, OnlySP 323, OnlyHead 1,136, SP+Head
3,740 (6,221 records). structures: one per frame showing at least one structure (5,199): mask + mask_values {'7': 'SP',
'8': 'Head'} (present values only) + mask_labels; one box per kept component (largest first; one per structure as
measured) + box_labels; labels = mask_labels; size [w, h]; count = number of boxes. Both modes carry video, frame and
frame_label (the code).
"""
from __future__ import annotations

import csv
import hashlib
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.masks import EIGHT, components
from data_engine.guard import assert_not_quarantined

MODES = ("structures", "frame_category")
VIDEO = re.compile(r"^\d{8}T\d{6}$")
VIDEO_ENTRIES = {"frame_label.csv", "image", "mask", "mask_enhance"}   # mask_enhance/: name check only, never opened
LABEL_FILE = "frame_label.csv"
HEADER = ["", "frame_id", "frame_label"]
STRUCTURE_OF_CODE = {"3": (), "4": (7,), "5": (8,), "6": (7, 8)}    # frame label -> mask values it implies (readme)


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write(dst: Path, write) -> None:
    tmp = dst.with_name(f"{dst.stem}.{os.getpid()}.tmp{dst.suffix}")
    write(tmp)
    tmp.replace(dst)


def patient_of_video(patient_videos: dict) -> dict[str, str]:
    """{video: patient NN} from adapter_args.patient_videos; a video listed under two patients raises."""
    out: dict[str, str] = {}
    for p, vids in patient_videos.items():
        for v in vids:
            if v in out:
                raise AdapterError(f"jnu_ifm: video {v} is listed under patients {out[v]} and {p}")
            out[str(v)] = f"{int(p):02d}"
    return out


def read_labels(path: Path) -> dict[str, str]:
    """{frame id: code} from one frame_label.csv (header ',frame_id,frame_label'; the index column is ignored)."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    if not rows or [c.strip() for c in rows[0]] != HEADER:
        raise AdapterError(f"jnu_ifm: {path} header is {rows[:1]}, expected {HEADER}")
    out: dict[str, str] = {}
    for r in rows[1:]:
        if not r:
            continue
        if len(r) != 3 or not r[1].strip().isdigit():
            raise AdapterError(f"jnu_ifm: malformed row {r} in {path}")
        fid, code = r[1].strip(), r[2].strip()
        if fid in out:
            raise AdapterError(f"jnu_ifm: frame {fid} appears twice in {path}")
        out[fid] = code
    return out


def list_video(vdir: Path) -> dict[str, tuple[Path, Path]]:
    """{frame id: (image, mask)} of one video folder. Entries other than VIDEO_ENTRIES, file names outside the
    <video>_<frame>.png / <video>_<frame>_mask.png patterns, or an image without its mask (or the reverse) raise.
    mask_enhance/ is never listed."""
    v = vdir.name
    entries = {p.name for p in vdir.iterdir()}
    if entries != VIDEO_ENTRIES:
        raise AdapterError(f"jnu_ifm: {vdir} holds {sorted(entries)}, expected {sorted(VIDEO_ENTRIES)}")
    img_name = re.compile(rf"^{v}_(0|[1-9]\d*)\.png$")             # frame numbers without leading zeros, as in the CSV
    mask_name = re.compile(rf"^{v}_(0|[1-9]\d*)_mask\.png$")
    images, masks = {}, {}
    for sub, pat, out in (("image", img_name, images), ("mask", mask_name, masks)):
        for p in (vdir / sub).iterdir():
            m = pat.match(p.name)
            if not m:
                raise AdapterError(f"jnu_ifm: unexpected file {p}")
            out[m[1]] = p
    if set(images) != set(masks):
        raise AdapterError(f"jnu_ifm: {v}: frames without a mask {sorted(set(images) - set(masks))[:5]} or masks "
                           f"without a frame {sorted(set(masks) - set(images))[:5]}")
    return {f: (images[f], masks[f]) for f in images}


def clean_mask(raw: np.ndarray, values: set[int], min_area: int) -> tuple[np.ndarray, int]:
    """The label map without 8-connected components smaller than min_area (per value), and the number of components
    erased. A value outside {0} | values raises."""
    bad = set(np.unique(raw).tolist()) - {0} - values
    if bad:
        raise AdapterError(f"jnu_ifm: mask values {sorted(bad)} outside {sorted(values)}")
    out = raw.copy()
    erased = 0
    for v in values:
        lab, k = ndimage.label(raw == v, structure=EIGHT)
        if not k:
            continue
        areas = np.bincount(lab.ravel())
        small = np.nonzero(areas < min_area)[0]
        small = small[small > 0]
        if len(small):
            out[np.isin(lab, small)] = 0
            erased += len(small)
    return out, erased


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    union = int(np.count_nonzero(a | b))
    return int(np.count_nonzero(a & b)) / union if union else 1.0


def skip_list(spec: dict | None) -> set[tuple[str, int]]:
    """{(video, frame)} from adapter_args.skip_frames {video: [frame numbers]}; a frame listed twice raises."""
    out: set[tuple[str, int]] = set()
    for v, nums in (spec or {}).items():
        for f in nums:
            if (str(v), int(f)) in out:
                raise AdapterError(f"jnu_ifm: skip_frames lists {v} frame {f} twice")
            out.add((str(v), int(f)))
    return out


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    mode = a["mode"]
    if mode not in MODES:
        raise AdapterError(f"jnu_ifm: adapter_args.mode must be one of {MODES}, not {mode!r}")
    skip = skip_list(a.get("skip_frames"))
    if not ctx.usable("train"):              # no official split: every frame is official train, decided before any read
        return
    codes = {str(k): v for k, v in a["label_values"].items()}
    if set(codes) != set(STRUCTURE_OF_CODE):
        raise AdapterError(f"jnu_ifm: label_values must map the codes {sorted(STRUCTURE_OF_CODE)}")
    mask_values = {int(k): v for k, v in a["mask_values"].items()}
    if set(mask_values) != {7, 8}:
        raise AdapterError("jnu_ifm: mask_values must map 7 (SP) and 8 (Head)")
    min_area = int(a.get("min_area", 64))
    dup_iou = float(a.get("dup_min_iou", 0.5))
    patient = patient_of_video(a["patient_videos"])
    root = ctx.raw / a.get("root", "us_data")
    on_disk = sorted(p.name for p in root.iterdir())
    bad = [n for n in on_disk if not VIDEO.match(n) or not (root / n).is_dir()]
    if bad:
        raise AdapterError(f"jnu_ifm: unexpected entries in {root}: {bad[:5]}")
    if set(on_disk) != set(patient):
        raise AdapterError(f"jnu_ifm: video folders not in patient_videos {sorted(set(on_disk) - set(patient))}, listed "
                           f"but missing {sorted(set(patient) - set(on_disk))}")
    derived = ctx.raw / "_derived" / f"masks_a{min_area}"

    frames = []                              # (video, frame number, image, mask, code)
    for v in on_disk:
        files = list_video(root / v)
        labels = read_labels(root / v / LABEL_FILE)
        if set(files) != set(labels):
            no_row = sorted(set(files) - set(labels), key=int)[:5]
            no_frame = sorted(set(labels) - set(files), key=int)[:5]
            raise AdapterError(f"jnu_ifm: {v}: frames without a CSV row {no_row}, rows without a frame {no_frame}")
        for f in sorted(files, key=int):
            code = labels[f]
            if code not in codes:
                raise AdapterError(f"jnu_ifm: {v} frame {f}: label code {code!r} outside {sorted(codes)}")
            frames.append((v, int(f), files[f][0], files[f][1], code))
    found = {**Counter(codes[c] for *_, c in frames), "videos": len(on_disk), "frames": len(frames),
             "patients": len({patient[v] for v in on_disk})}
    for key, n in (a.get("expected_counts") or {}).items():
        if key not in found and key not in codes.values():
            raise AdapterError(f"jnu_ifm: unknown expected_counts key {key!r}")
        if found.get(key, 0) != int(n):
            raise AdapterError(f"jnu_ifm: {found.get(key, 0)} {key}, expected_counts says {n}")
    stale = skip - {(v, f) for v, f, *_ in frames}
    if stale:
        raise AdapterError(f"jnu_ifm: skip_frames lists frames that are not on disk: {sorted(stale)[:5]}")
    ctx.stats["skip:listed_overlay"] += sum((v, f) in skip for v, f, *_ in frames)
    frames = [fr for fr in frames if (fr[0], fr[1]) not in skip]   # never read: no record, no part in the duplicate check

    def cleaned(mask_path: Path) -> tuple[np.ndarray, int]:
        with Image.open(mask_path) as m:
            if m.mode != "L":
                raise AdapterError(f"jnu_ifm: {mask_path} is mode {m.mode}, expected L")
            raw_map = np.asarray(m)
        return clean_mask(raw_map, set(mask_values), min_area)

    # byte-identical frames: the first copy (video, frame order) is kept when the copies agree; copies in two patients
    # would contradict the corrigendum table and raise (none: the 3 measured sets lie within one video)
    by_md5: dict[str, list[int]] = defaultdict(list)
    for i, (_, _, img, _, _) in enumerate(frames):
        by_md5[_md5(img)].append(i)
    drop: set[int] = set()
    for idx in by_md5.values():
        if len(idx) < 2:
            continue
        if len({patient[frames[i][0]] for i in idx}) > 1:
            raise AdapterError(f"jnu_ifm: byte-identical frames in different patients: "
                               f"{[(frames[i][0], frames[i][1]) for i in idx]}")
        ctx.stats["duplicate_frame_sets"] += 1
        maps = [cleaned(frames[i][3])[0] for i in idx]
        agree = len({frames[i][4] for i in idx}) == 1 and all(
            _iou(maps[0] == val, mp == val) >= dup_iou for mp in maps[1:] for val in mask_values)
        if agree:
            drop.update(idx[1:])
            ctx.stats["skip:duplicate_frame"] += len(idx) - 1
        else:
            drop.update(idx)
            ctx.stats["skip:duplicate_conflict"] += len(idx)

    for i, (v, f, img, mask_path, code) in enumerate(frames):
        if i in drop:
            continue
        lm, erased = cleaned(mask_path)
        present = tuple(val for val in sorted(mask_values) if (lm == val).any())
        if present != STRUCTURE_OF_CODE[code]:
            ctx.stats["skip:label_mask_conflict"] += 1
            continue
        if erased:
            ctx.stats["mask_specks_erased"] += erased
            ctx.stats["frames_with_specks"] += 1
        rel = img.relative_to(ctx.raw).as_posix()
        group = f"patient{patient[v]}"
        base = {"group_override": group, "video": v, "frame": f, "frame_label": int(code)}
        with Image.open(img) as im:
            w, h = im.size
        if lm.shape != (h, w):
            raise AdapterError(f"jnu_ifm: {rel} is {w} x {h}, its mask {lm.shape[1]} x {lm.shape[0]}")
        if mode == "frame_category":
            ctx.stats[f"frames:{codes[code]}"] += 1
            yield ctx.record(img, rel, "train", labels=[codes[code]], size=[w, h], **base)
            continue
        if not present:
            ctx.stats["skip:no_structure"] += 1
            continue
        mpath = mask_path
        if erased:
            derived.mkdir(parents=True, exist_ok=True)
            mpath = derived / mask_path.name
            if not mpath.exists():
                _atomic_write(mpath, lambda p: Image.fromarray(lm.astype(np.uint8)).save(p, format="PNG"))
        boxes, box_labels = [], []
        for val in present:
            for b in components(lm, val, min_area):
                boxes.append([float(t) for t in b])
                box_labels.append(mask_values[val])
        labs = sorted({mask_values[val] for val in present})
        ctx.stats["boxes"] += len(boxes)
        yield ctx.record(img, rel, "train", labels=labs, mask=str(mpath),
                         mask_values={str(val): mask_values[val] for val in present}, mask_labels=labs, boxes=boxes,
                         box_labels=box_labels, count=len(boxes), size=[w, h], **base)
