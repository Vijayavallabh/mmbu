"""EndoVis 2018 Robotic Scene Segmentation adapter (registry endovis2018_rss, download_group endovis2018_rss): semantic
scene maps of left-camera frames of porcine robotic nephrectomies -> grounded_mask and grounded_box records.

Layout (verified 2026-11-30 on the organizers' five MEGA files, extracted by data_engine.download --local after the member
review in fetch_config endovis2018_rss; right-eye frames, __MACOSX and .DS_Store were never written). Under
<raw> = /home/prachh/work/mmbu/raw/endovis2018_rss:
  miccai_challenge_2018_release_1/   seq_1 .. seq_4  + labels.json (11 entries: background-tissue + 10 classes)
  miccai_challenge_release_2/        seq_5 .. seq_7  + labels.json (12 entries: the same + ultrasound-probe, class id 11)
  miccai_challenge_release_3/        seq_9 .. seq_12 + labels.json (byte-identical to release 2's)
  miccai_challenge_release_4/        seq_13 .. seq_16 (no labels.json)
  repairs/                           seq_1_frame042/043/044/073.png and seq_4_frame135/137/138.png (corrected label images)
Every seq_N holds left_frames/frame000..frame148.png (1280 x 1024 RGB), labels/frame000..frame148.png (1280 x 1024 RGBA,
alpha 255 everywhere, every pixel exactly one labels.json colour: checked on all 2,235 maps and the 7 repairs) and
camera_calibration.txt. There is no seq_8: 15 training sequences, as the challenge report counts.

Classes: the union of the labels.json files (class id, name, colour; a colour or id that two files map differently stops
the run). Natives are the labels.json names; adapter_args.class_names (class id -> native) must equal that union without
background-tissue (id 0, colour 0,0,0), which is never a label. A label pixel of any other colour counts as
unknown_label and skips its frame.

Repairs: repairs/seq_<S>_frame<NNN>.png replaces seq_<S>/labels/frame<NNN>.png (adapter_args.repairs_dir). The seven
repairs relabel the same frames (74-98% of their pixels equal the original): seq_1 frames 042-044 add the instrument
parts that the original labelled kidney parenchyma, frame 073 adds the suction instrument, and seq_4 frames 135, 137 and
138 turn 22-26% of the frame from background tissue into small intestine (and drop two needle regions).

Guards (before any file of an item is opened): only the release folders of adapter_args.releases and the sequences of
adapter_args.sequences are read; a frame numbered above max_frame (148) could only belong to a 250-frame TEST sequence
(the test release reuses the names seq_1..seq_4) and is 'test' for ctx.usable(); right_frames/ is never listed.
exclude_frames {sequence: [first, last]}: frames presumed to be official TEST frames of another training entry (EndoVis
2017 Kidney Boundary Detection, see the registry split.notes) are skipped as skip:presumed_kbd2017_test_frame.
hold_sequences [sequence, ...]: whole sequences held out of training until the user rules on them (registry split.notes
item 4: clips in the 2017 framing that may be 2017 TEST-only clips, which are not on disk to hash); their frames are
counted by name as skip:held_possible_2017_test_clip and never opened. Both lists only name training sequences.

Records: a class is present when it has >= min_area pixels; pixels of classes below min_area are set to 0 in the record's
label map, written once to <raw>/_derived/masks_a<min_area>/seq_<S>/frame<NNN>.png (8-bit, class ids; a cached map that
no longer matches is rewritten), with mask_values / mask_labels = the present classes. A frame without a present class
is skipped. Boxes (derived, not released): per present class the box of its largest 8-connected component, kept when the
component has >= box_min_area pixels and the class holds >= box_min_purity of the labelled pixels inside the box (else the
box would be about the tissue under a thin instrument or thread). count is None and detection_ok is False: connected
components of a semantic map are not instances.

Groups and holdout: group = adapter_args.groups (sequences shown to come from one procedure share a group named by its
first sequence) or 'seq_<S>'. holdout_frac is 0 (registry split.notes: 15 sequences in 10 procedures, and four sequences
repeat EndoVis 2017 KBD frames), so every record trains.

Sequences are processed by a process pool (adapter_args.workers, capped at 6: the node is shared; forked, or started from
a forkserver when the caller runs other threads) and records are yielded in sequence and frame order.
"""
from __future__ import annotations

import itertools
import json
import multiprocessing
import os
import re
import threading
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context, image_size
from data_engine.guard import assert_not_quarantined

MAX_WORKERS = 6
SEQ_DIR = re.compile(r"^seq_(?P<s>\d+)$")
FRAME = re.compile(r"^frame(?P<f>\d{3})\.png$")
REPAIR = re.compile(r"^seq_(?P<s>\d+)_frame(?P<f>\d{3})\.png$")
EIGHT = np.ones((3, 3), dtype=bool)
BACKGROUND_ID = 0


# ---- classes ----------------------------------------------------------------------------------------------------------
def pack(rgb) -> int:
    r, g, b = (int(v) for v in rgb)
    return (r << 16) | (g << 8) | b


def read_palette(paths: list[Path]) -> dict[int, tuple[int, str]]:
    """{packed RGB: (class id, name)} over the labels.json files; a colour, id or name mapped two ways stops the run."""
    pal: dict[int, tuple[int, str]] = {}
    by_id: dict[int, tuple[int, str]] = {}
    for p in paths:
        for c in json.loads(p.read_text()):
            key, val = pack(c["color"]), (int(c["classid"]), str(c["name"]))
            if pal.get(key, val) != val or by_id.get(val[0], (key, val[1])) != (key, val[1]):
                raise AdapterError(f"{p}: class {c} conflicts with an earlier labels.json entry")
            pal[key], by_id[val[0]] = val, (key, val[1])
    names = [n for _, n in pal.values()]
    if len(set(names)) != len(names):
        raise AdapterError(f"labels.json names map to two colours: {sorted(names)}")
    return pal


def check_classes(pal: dict[int, tuple[int, str]], class_names: dict, natives: set[str]) -> dict[int, str]:
    """{class id: native}: adapter_args.class_names must equal the labels.json classes without background-tissue, and
    every name must be a registry native (one-to-one)."""
    want = {int(k): str(v) for k, v in (class_names or {}).items()}
    got = {cid: name for cid, name in pal.values() if cid != BACKGROUND_ID}
    if pal.get(0) != (BACKGROUND_ID, "background-tissue"):
        raise AdapterError(f"labels.json: colour 0,0,0 is {pal.get(0)}, expected (0, 'background-tissue')")
    if want != got:
        raise AdapterError(f"adapter_args.class_names {want} differ from the labels.json classes {got}")
    if set(want.values()) != natives:
        raise AdapterError(f"class names {sorted(want.values())} are not the registry natives {sorted(natives)}")
    return want


def label_map(path: Path, pal: dict[int, tuple[int, str]]) -> tuple[np.ndarray, dict[int, int]]:
    """(HxW uint8 class-id map, {packed colour: pixels} of colours outside the palette) of an RGB/RGBA label image."""
    with Image.open(path) as im:
        a = np.asarray(im.convert("RGB"), dtype=np.int32)
    packed = (a[..., 0] << 16) | (a[..., 1] << 8) | a[..., 2]
    vals, inv, counts = np.unique(packed, return_inverse=True, return_counts=True)
    ids = np.zeros(len(vals), dtype=np.uint8)
    unknown = {}
    for i, v in enumerate(vals.tolist()):
        if v in pal:
            ids[i] = pal[v][0]
        else:
            unknown[v] = int(counts[i])
    return ids[inv.reshape(packed.shape)], unknown


def colour_name(packed: int) -> str:
    return f"{(packed >> 16) & 255}_{(packed >> 8) & 255}_{packed & 255}"


def largest_component(lm: np.ndarray, value: int) -> tuple[int, tuple[int, int, int, int]]:
    """(area, (x, y, w, h)) of the largest 8-connected component of lm == value; (0, (0, 0, 0, 0)) when absent."""
    m = lm == value
    rows, cols = np.flatnonzero(m.any(axis=1)), np.flatnonzero(m.any(axis=0))
    if not len(rows):
        return 0, (0, 0, 0, 0)
    y0, x0 = int(rows[0]), int(cols[0])
    crop = m[y0:int(rows[-1]) + 1, x0:int(cols[-1]) + 1]
    lab, _ = ndimage.label(crop, structure=EIGHT)
    areas = np.bincount(lab.ravel())
    areas[0] = 0
    i = int(areas.argmax())
    ys, xs = ndimage.find_objects(lab)[i - 1]
    return int(areas[i]), (x0 + xs.start, y0 + ys.start, xs.stop - xs.start, ys.stop - ys.start)


def box_purity(lm: np.ndarray, value: int, box: tuple[int, int, int, int]) -> float:
    """Share of `value` among the labelled (non-zero) pixels inside box."""
    x, y, w, h = box
    sub = lm[y:y + h, x:x + w]
    labelled = int(np.count_nonzero(sub))
    return float(np.count_nonzero(sub == value) / labelled) if labelled else 0.0


def same_label_map(path: Path, lm: np.ndarray) -> bool:
    if not path.exists():
        return False
    with Image.open(path) as im:
        a = np.asarray(im)
    return a.shape == lm.shape and np.array_equal(a, lm)


def _atomic_save(img: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp{path.suffix}")
    img.save(tmp, format="PNG")
    os.replace(tmp, path)


# ---- frame ranges and groups --------------------------------------------------------------------------------------------
def frame_ranges(spec) -> dict[int, tuple[int, int]]:
    """exclude_frames {sequence: [first, last]} -> {sequence: (first, last)} (inclusive)."""
    out = {}
    for k, v in (spec or {}).items():
        lo, hi = (int(x) for x in v)
        if lo > hi:
            raise AdapterError(f"exclude_frames[{k}] = {v}: first > last")
        out[int(k)] = (lo, hi)
    return out


def group_map(spec, sequences: list[int]) -> dict[int, str]:
    """{sequence: group}: adapter_args.groups {name: [sequences]} (each sequence at most once, the name being
    'seq_<first sequence>'), every other sequence its own 'seq_<S>'."""
    out = {s: f"seq_{s}" for s in sequences}
    seen = set()
    for name, seqs in (spec or {}).items():
        seqs = [int(s) for s in seqs]
        if name != f"seq_{min(seqs)}":
            raise AdapterError(f"groups: {name!r} must be named after its first sequence (seq_{min(seqs)})")
        for s in seqs:
            if s in seen or s not in out:
                raise AdapterError(f"groups: sequence {s} is listed twice or is not a training sequence")
            seen.add(s)
            out[s] = name
    return out


# ---- per-sequence worker --------------------------------------------------------------------------------------------------
def process_sequence(job: dict) -> tuple[list[dict], dict]:
    """One sequence folder -> ([per-frame result], stats). Pure function of the job (runs in a worker process)."""
    stats: Counter = Counter()
    pal = {int(k): tuple(v) for k, v in job["palette"].items()}
    names = {int(k): v for k, v in job["class_names"].items()}
    seq_dir, s = Path(job["folder"]), int(job["sequence"])
    min_area, box_min_area, purity = int(job["min_area"]), int(job["box_min_area"]), float(job["box_min_purity"])
    masks_dir = Path(job["masks_dir"]) / f"seq_{s}"
    repairs = {int(f): Path(p) for f, p in job["repairs"].items()}
    out = []
    for f, lpath in job["frames"]:
        img = seq_dir / "left_frames" / f"frame{f:03d}.png"
        if not img.exists():
            stats["skip:missing_left_frame"] += 1
            continue
        src = repairs.get(f, Path(lpath))
        if f in repairs:
            stats["label_repaired"] += 1
        lm, unknown = label_map(src, pal)
        if unknown:
            for v in unknown:
                stats[f"unknown_label:colour_{colour_name(v)}"] += 1
            continue
        counts = np.bincount(lm.ravel(), minlength=256)
        present = [cid for cid in sorted(names) if counts[cid] >= min_area]
        for cid in names:
            if 0 < counts[cid] < min_area:
                stats[f"below_min_area:{names[cid]}"] += 1
        if not present:
            stats["skip:empty_mask" if not counts[1:].any() else "skip:no_class_above_min_area"] += 1
            continue
        if list(image_size(img)) != [int(lm.shape[1]), int(lm.shape[0])]:
            stats["skip:mask_size_mismatch"] += 1
            continue
        keep = np.isin(lm, present)
        if not keep.all():
            lm = np.where(keep, lm, 0).astype(np.uint8)
        dpath = masks_dir / f"frame{f:03d}.png"
        if not same_label_map(dpath, lm):          # written once; rewritten if a cached map no longer matches
            _atomic_save(Image.fromarray(lm), dpath)
            stats["masks_written"] += 1
        boxes, box_labels = [], []
        for cid in present:
            area, box = largest_component(lm, cid)
            if area < box_min_area:
                stats[f"box_skip:small:{names[cid]}"] += 1
                continue
            if box_purity(lm, cid, box) < purity:
                stats[f"box_skip:impure:{names[cid]}"] += 1
                continue
            boxes.append([float(t) for t in box])
            box_labels.append(names[cid])
        natives = sorted(names[cid] for cid in present)
        out.append({"frame": f, "image": str(img), "mask": str(dpath),
                    "mask_values": {str(cid): names[cid] for cid in present}, "labels": natives, "boxes": boxes,
                    "box_labels": box_labels, "size": [int(lm.shape[1]), int(lm.shape[0])],
                    "mask_source": src.relative_to(Path(job["raw"])).as_posix()})
    return out, dict(stats)


def mp_context():
    """'fork' while this process runs a single Python thread; 'forkserver' when other threads run (compact feeds these
    records to its own process pool), because a child forked from a multi-threaded process can deadlock."""
    return multiprocessing.get_context("fork" if threading.active_count() == 1 else "forkserver")


def _run(jobs: list[dict], workers: int):
    """(job, process_sequence(job)) in job order; at most 2 x workers sequences in flight."""
    if workers <= 1:
        for job in jobs:
            yield job, process_sequence(job)
        return
    ex = ProcessPoolExecutor(max_workers=workers, mp_context=mp_context())
    try:
        it = iter(jobs)
        pending = deque((job, ex.submit(process_sequence, job)) for job in itertools.islice(it, 2 * workers))
        while pending:
            job, fut = pending.popleft()
            res = fut.result()
            nxt = next(it, None)
            if nxt is not None:
                pending.append((nxt, ex.submit(process_sequence, nxt)))
            yield job, res
    finally:
        ex.shutdown(wait=True, cancel_futures=True)


# ---- entry point ----------------------------------------------------------------------------------------------------------
def _repairs(ctx: Context, sequences: set[int]) -> dict[int, dict[int, str]]:
    """{sequence: {frame: repair path}} from adapter_args.repairs_dir (absent folder: no repairs)."""
    rdir = ctx.args.get("repairs_dir")
    out: dict[int, dict[int, str]] = {}
    if not rdir or not (ctx.raw / rdir).is_dir():
        return out
    for p in sorted((ctx.raw / rdir).iterdir()):
        m = REPAIR.match(p.name)
        if not m or int(m.group("s")) not in sequences:
            ctx.stats[f"skip:unexpected_repair:{p.name}"] += 1
            continue
        out.setdefault(int(m.group("s")), {})[int(m.group("f"))] = str(p)
    return out


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    sequences = [int(s) for s in a["sequences"]]
    max_frame = int(a.get("max_frame", 148))
    pal = read_palette([ctx.raw / p for p in a["label_files"]])
    names = check_classes(pal, a.get("class_names"), natives)
    groups = group_map(a.get("groups"), sequences)
    excluded = frame_ranges(a.get("exclude_frames"))
    held = {int(s) for s in a.get("hold_sequences") or []}
    if not (set(excluded) | held) <= set(sequences):
        raise AdapterError("exclude_frames / hold_sequences name sequences outside adapter_args.sequences: "
                           f"{sorted((set(excluded) | held) - set(sequences))}")
    repairs = _repairs(ctx, set(sequences))
    min_area = int(a.get("min_area", 1500))
    base = {"palette": {str(k): list(v) for k, v in pal.items()}, "class_names": {str(k): v for k, v in names.items()},
            "min_area": min_area, "box_min_area": int(a.get("box_min_area", min_area)),
            "box_min_purity": float(a.get("box_min_purity", 0.5)), "raw": str(ctx.raw),
            "masks_dir": str(ctx.raw / "_derived" / f"masks_a{min_area}")}
    jobs, seen = [], set()
    for rel_name in a["releases"]:
        rel = ctx.raw / rel_name
        if not rel.is_dir():
            ctx.stats[f"skip:missing_release:{rel_name}"] += 1
            continue
        for d in sorted(rel.iterdir(), key=lambda p: (len(p.name), p.name)):
            m = SEQ_DIR.match(d.name) if d.is_dir() else None
            if m is None:
                if d.is_dir():
                    ctx.stats[f"skip:unexpected_folder:{rel_name}/{d.name}"] += 1
                continue
            s = int(m.group("s"))
            if s not in sequences or s in seen:
                ctx.stats[f"skip:unexpected_sequence:{rel_name}/{d.name}"] += 1
                continue
            seen.add(s)
            assert_not_quarantined(d)
            if d.resolve().parent != rel.resolve():
                raise AdapterError(f"{d} resolves outside {rel}")
            frames = []
            for lp in sorted((d / "labels").glob("frame*.png")):
                fm = FRAME.match(lp.name)
                if not fm:
                    ctx.stats["skip:unparsed_frame_name"] += 1
                    continue
                f = int(fm.group("f"))
                if not ctx.usable("test" if f > max_frame else "train"):   # a test-sequence frame number: never read
                    continue
                if s in held:                                               # counted by name, never opened
                    ctx.stats["skip:held_possible_2017_test_clip"] += 1
                    continue
                lo, hi = excluded.get(s, (1, 0))
                if lo <= f <= hi:
                    ctx.stats["skip:presumed_kbd2017_test_frame"] += 1
                    continue
                frames.append((f, str(lp)))
            if s in held:
                continue
            jobs.append({**base, "folder": str(d), "sequence": s, "release": rel_name, "frames": frames,
                         "repairs": {str(f): p for f, p in repairs.get(s, {}).items()}})
    for s in sorted(set(sequences) - seen):
        ctx.stats[f"skip:sequence_not_on_disk:seq_{s}"] += 1
    workers = max(1, min(MAX_WORKERS, int(a.get("workers", MAX_WORKERS))))
    for job, (results, st) in _run(jobs, workers):
        ctx.stats.update(st)
        ctx.stats["sequences"] += 1
        s = job["sequence"]
        for r in results:
            rel = f"{job['release']}/seq_{s}/left_frames/frame{r['frame']:03d}.png"
            rec = ctx.record(Path(r["image"]), rel, "train", group_override=groups[s], labels=r["labels"],
                             boxes=r["boxes"], box_labels=r["box_labels"], mask=r["mask"], mask_values=r["mask_values"],
                             mask_labels=r["labels"], count=None, size=r["size"])
            rec.update(sequence=f"seq_{s}", frame=r["frame"], mask_source=r["mask_source"], detection_ok=False)
            yield rec
