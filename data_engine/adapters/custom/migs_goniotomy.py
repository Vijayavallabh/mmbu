"""MIGS surgical navigation dataset adapter (download_group migs_goniotomy): one module for migs_goniotomy_phase
(adapter_args.mode 'phase': Task I phase intervals -> frames decoded from the mp4s) and for migs_goniotomy_instrument /
migs_goniotomy_anatomy (mode 'masks': Task II grayscale class maps -> grounded_mask and grounded_box; each entry maps
only its own pixel values, so one mask file serves both label spaces).

Layout (verified 2026-10-19) under <raw> = /home/prachh/work/mmbu/raw/migs_goniotomy:
  _downloads/Task I annotation.json   185 videos keyed '<case>' or '<case>_<part>' ('284_1'); per video 'video_id' (the
      case number), 'subset' (training 110 / validation 37 / testing 38), 'fps', 'frame_count', 'duration' and
      'annotations' [{'segment(frames)': [first, last], 'segment': [s0, s1], 'label', 'label_id'}]. Eight label strings
      (ids 0-7): 'Carbachol injection', 'OVDs injection', 'Gonioscopy', 'Goniotomy', 'OVDs irrigation/aspiration',
      'Would closure' (sic), 'Corneal incision by 3.2 mm keratome', 'Corneal incision by 15 degree keratome'. Frames
      inside no interval are the descriptor's 'Other' phase: the 37 validation videos hold exactly Table 1's 1,081,067
      frames, and counting the frames of the nested 'Goniotomy' intervals under 'Gonioscopy' too (as Table 1 does, whose
      'Other' is the total minus the other phases), every phase is within 10% of Table 1.
  <case>.mp4, '<case> 1.mp4', '<case> 2.mp4'   Task I videos at the root (21 'MIGS video dataset N.zip'): HandBrake
      H.264 720 x 480, sample aspect ratio 32:27 (16:9 display), 25 fps or about 30 fps. The JSON frame indices are
      times x the JSON fps: for the ~30 fps recordings the JSON says 30.303 fps and counts more frames than the stream
      holds, while the JSON duration equals the stream duration, so labels are looked up by time, never by frame count.
  '<F|S|T> frame <N>/<case>_<F|S|T>_<O|C>/<stem>.jpg'                     Task II frames, 1920 x 1080 JPEG
  'Grayscale Images/<F|S|T> frame <N>/<case>_<F|S|T>_<O|C>/<stem>.png'    Task II masks, 8-bit L, same size
      Value 1 is background (every mask; no 0). Class values established 2026-10-19 on contact sheets of the 2,953
      masks of the 19 usable cases and the JSON 'knife' field: 2 toothed forceps, 3 keratome, 4 irrigation cannula,
      9 I/A handpiece, 10 gonioscope, 11 iris, 12 trabecular meshwork, 15 KDB (only in the four 'knife: KDB' cases),
      16 TMH (only in 'knife: TMH' cases); 5 (a cotton-tipped swab), 17 (a bent needle, one case), 18 (a hook-like
      incision instrument that never co-occurs with 15 or 16) and 20 (blood reflux at the angle, the descriptor's
      'hemorrhage') are not registry classes. No value marks the corneal limbus. Registry adapter_args.mask_values.
Only the cases listed for use were ever extracted (fetch_config.yaml migs_goniotomy.extract.exclude, built with
extract_exclude() below), so test videos and test Task II folders never reached the disk.

Splits and guards (both modes): the split of a file is decided from its case number before the file is opened.
adapter_args.train_cases -> 'train', val_cases -> 'val', test_cases -> 'test'; any other case is 'unknown'. ctx.usable()
rejects 'test' and 'unknown', so their files are never read. Lists come from the JSON 'subset' of every video of a case:
a case with any 'testing' video is test (four two-part cases are split across training and testing), and a
byte-identical copy of a test video is test as well (adapter_args.test_duplicates: 373 = 308). check_splits() re-derives
the split from the JSON on every run and raises if a listed train/val case disagrees with it or if a JSON test case is
missing from test_cases. Task II has no released split: a Task II case takes the Task I split of the same case number
(the descriptor's Task II videos are a subset of the Task I videos), so a Task I validation case is validation in all
three entries. adapter_args.duplicates {copy: original} names byte-identical videos of usable cases (273 = 112): the copy
is never decoded.

Groups and holdout: group = the case number (one eye of one patient; both parts of a two-part video share it). core's
group hash is keyed by the download group, so all three entries hold out the same cases (holdout_namespace, when set,
re-hashes under that key; it is the download group here).

Mode 'phase': per video, the label at JSON frame f is the native (adapter_args.label_values maps the JSON strings) of
the interval containing f; frames in no interval are adapter_args.other_native; for a frame inside two intervals, the
inner label of an adapter_args.nested pair [outer, inner] wins ('Goniotomy' inside 'Gonioscopy', descriptor Methods),
any other overlap is skipped (skip:conflicting_phases). Whole seconds s are sampled when s % phase_stride_s[label] == 0
and the label is constant within boundary_margin_s of s (labels are least precise next to a transition; the video's
start and end are not transitions). The decoded frame nearest to time s is resized to square pixels (853 x 480) and
written as JPEG q95 4:4:4 to <raw>/_derived/frames/<key>/<key>_sSSSSS.jpg (atomic rename). A video whose stream
duration differs from the JSON duration by more than max_duration_diff_s is skipped. Content filter (content_filter,
label-independent, measured on the written frames at half resolution; uninformative_frames()): a frame is dropped
(skip:out_of_view_or_blank:<label>) when its lit fraction (max channel > 40) is below min_lit (black or dark), its
central-crop edge strength is below min_edge (blank, overexposed or defocused), or, after the video's colour cast is
removed with per-channel gains ref_rgb / (median mean colour of the video's lit, sharp sampled frames), its fraction of
reddish pixels (R - B > 15) is below min_tissue or of bluish pixels (B - R > 10) above max_blue (drapes, instrument
trays). Calibrated 2026-10-19 on the 5,642 frames of 83 videos (contact sheets of the lowest-scoring frames): the rule
drops 99 frames (67 'Other', 16 'OVDs injection', 10 'Gonioscopy', 6 other phases), all blank, overexposed, defocused,
drape, skin or tray views except two dim but readable eye views (376 s112, 115 s0). Reviewed again on all 140 videos
(contact sheets of every drop): it drops 199 of 9,729 sampled frames (133 'Other', 38 'OVDs injection', 18 'Gonioscopy',
5 'Goniotomy', 4 'Wound closure', 1 incision), all blank, black, overexposed, defocused, drape, skin, swab or tray views
except about six dim, vignetted or slightly defocused but readable eye views (e.g. 248 s30, 378 s1440); among the 40
kept frames closest to a threshold about six are blurred skin, swab, drape or tray views.
'Other' is every time outside the eight annotated phases: transitions, scope and instrument changes, out-of-field views
and, in the videos combined with phacoemulsification (JSON 'operation type' PEI_GT120, PEI_GSL_GT120, ..., PEI+GT), the
unannotated cataract stages (phaco, cortex irrigation/aspiration, lens implantation). The 'Other' samples of a video are
skipped, and its annotated phases kept, in two cases (other_skip_reason()): its 'operation type' matches a glob of
adapter_args.other_skip_operation_types (skip:other_combined_cataract_surgery; coordinator decision 2026-10-24: 'Other'
only from videos without combined cataract surgery), or its case is in adapter_args.other_skip_cases, whose annotation
demonstrably misses goniotomy phases (skip:other_unannotated_phases). Both skips act after the content filter, so the
video's colour gains, and with them its other records, are unchanged.

Mode 'masks': one record per mask that has a same-stem frame of the same size. A mask value outside background_value
and mask_values counts as unknown_label:mask_value_<v> and skips the frame (all 13 values are listed, mapped or null).
A class is present when its value has >= min_area pixels; frames without a present class are skipped. The record keeps
the original mask file; mask_values / mask_labels list the present classes only (the renderer draws nothing else).
Boxes: per present class, the box of its largest 8-connected component, kept when it has >= box_min_area pixels, fills
>= box_min_fill of its box (a curved trabecular-meshwork line otherwise gets a box that mostly shows the iris below it,
which is often not masked) and the class holds >= box_min_purity of the pixels of this entry's classes inside the box.
count is None: components of a semantic map are not instances.

Videos (phase) and case folders (masks) are processed by a process pool (adapter_args.workers, capped at 6: the node is
shared; decode_threads PyAV threads each) and records are yielded in sorted job order.
"""
from __future__ import annotations

import bisect
import fnmatch
import itertools
import json
import math
import multiprocessing
import os
import re
import threading
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context
from data_engine.guard import assert_not_quarantined

MODES = ("phase", "masks")
MAX_WORKERS = 6
ANNOTATION = "_downloads/Task I annotation.json"
MASKS_ROOT = "Grayscale Images"
SUBSETS = {"training": "train", "validation": "val", "testing": "test"}
KEY = re.compile(r"^(?P<case>[1-9]\d*)(?:_(?P<part>[12]))?$")
VIDEO = re.compile(r"^(?P<case>[1-9]\d*)(?: (?P<part>[12]))?\.mp4$")
STAGE_DIR = re.compile(r"^[FST] frame \d+$")
CASE_DIR = re.compile(r"^(?P<case>[1-9]\d*)_[FST]_[OC]$")
EIGHT = np.ones((3, 3), dtype=bool)
CONFLICT = "\0conflict"


# ---- official split (Task I annotation.json 'subset') -----------------------------------------------------------------
def key_case(key: str) -> str:
    """JSON video key -> case number: '284_1' -> '284', '16' -> '16'."""
    m = KEY.match(str(key))
    if not m:
        raise AdapterError(f"unexpected video key {key!r} in Task I annotation.json")
    return m.group("case")


def video_key(name: str) -> tuple[str, str] | None:
    """mp4 file name -> (case, JSON key): '284 1.mp4' -> ('284', '284_1'), '16.mp4' -> ('16', '16'); None for any other
    name ('313 Full Version.mp4', '330-306 Concise.mp4')."""
    m = VIDEO.match(name)
    if not m:
        return None
    return m.group("case"), m.group("case") + (f"_{m.group('part')}" if m.group("part") else "")


def load_annotation(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def case_splits(ann: dict, test_duplicates: dict | None = None) -> tuple[dict[str, str], set[str]]:
    """({case: 'train' | 'val'}, test cases) from the per-video 'subset' of Task I annotation.json.

    A case is test when any of its videos is 'testing' (the release splits four two-part cases across training and
    testing), or when it is a copy of a test case (test_duplicates {copy case: test case}, e.g. 373.mp4 = 308.mp4)."""
    subsets: dict[str, set[str]] = {}
    for key, v in ann.items():
        case = key_case(key)
        if str(v.get("video_id")) != case:
            raise AdapterError(f"video {key!r}: video_id {v.get('video_id')!r} is not its case number")
        if v.get("subset") not in SUBSETS:
            raise AdapterError(f"video {key!r}: unknown subset {v.get('subset')!r}")
        subsets.setdefault(case, set()).add(SUBSETS[v["subset"]])
    test = {c for c, s in subsets.items() if "test" in s}
    for copy, original in (test_duplicates or {}).items():
        if str(original) not in test:
            raise AdapterError(f"test_duplicates: {original} is not a test case")
        test.add(str(copy))
    usable = {}
    for c, s in subsets.items():
        if c in test:
            continue
        if len(s) != 1:
            raise AdapterError(f"case {c} is in several usable subsets {sorted(s)}")
        usable[c] = next(iter(s))
    return usable, test


def listed_splits(a: dict) -> dict[str, str]:
    """{case: 'train' | 'val' | 'test'} from adapter_args train_cases / val_cases / test_cases. Raises on a case in two
    lists, a duplicate copy listed as train/val, or a duplicate whose original is not a train/val case."""
    out: dict[str, str] = {}
    for split, key in (("train", "train_cases"), ("val", "val_cases"), ("test", "test_cases")):
        for c in a.get(key) or []:
            c = str(c)
            if not KEY.match(c) or "_" in c:
                raise AdapterError(f"{key}: {c!r} is not a case number")
            if c in out:
                raise AdapterError(f"case {c} is listed as {out[c]} and as {split}")
            out[c] = split
    for copy, original in (a.get("duplicates") or {}).items():
        if out.get(str(copy)) in ("train", "val"):
            raise AdapterError(f"duplicates: copy {copy} must not be listed as {out[str(copy)]}")
        if out.get(str(original)) not in ("train", "val"):
            raise AdapterError(f"duplicates: original {original} of {copy} is not a train/val case")
    return out


def check_splits(splits: dict[str, str], ann: dict, test_duplicates: dict | None) -> None:
    """Raise unless every listed train/val case has exactly that split in the JSON and every JSON test case (and test
    duplicate) is listed as test."""
    usable, test = case_splits(ann, test_duplicates)
    for c, s in splits.items():
        if s in ("train", "val") and usable.get(c) != s:
            raise AdapterError(f"case {c} is listed as {s} but the annotation gives "
                               f"{'test' if c in test else usable.get(c, 'nothing')}")
    missing = sorted((c for c in test if splits.get(c) != "test"), key=int)
    if missing:
        raise AdapterError(f"test cases missing from test_cases: {missing}")


# ---- extract exclude (fetch_config migs_goniotomy.extract.exclude) ----------------------------------------------------
def digit_class(digits) -> str:
    """Glob for one digit out of `digits`: '7', '[0-35-9]', '[0-9]'."""
    ds = sorted({int(d) for d in digits})
    if not ds or ds[0] < 0 or ds[-1] > 9:
        raise ValueError(f"not a non-empty set of digits: {digits!r}")
    if len(ds) == 1:
        return str(ds[0])
    parts, i = [], 0
    while i < len(ds):
        j = i
        while j + 1 < len(ds) and ds[j + 1] == ds[j] + 1:
            j += 1
        parts.append(f"{ds[i]}-{ds[j]}" if j - i >= 2 else "".join(str(x) for x in ds[i:j + 1]))
        i = j + 1
    return "[" + "".join(parts) + "]"


def _complement(prefix: str, length: int, keep: set[str]) -> list[str]:
    kept = [k for k in keep if len(k) == length and k.startswith(prefix)]
    rest = length - len(prefix)
    if not kept:
        return [prefix + "[0-9]" * rest]
    if rest == 0:
        return []
    nxt = {int(k[len(prefix)]) for k in kept}
    out = []
    free = set(range(10)) - nxt
    if free:
        out.append(prefix + digit_class(free) + "[0-9]" * (rest - 1))
    for d in sorted(nxt):
        out += _complement(prefix + str(d), length, keep)
    return out


def number_complement(keep, max_len: int = 3) -> list[str]:
    """Glob fragments that between them match exactly the digit strings that are not a kept case number: every string
    of 1..max_len digits outside `keep` (leading zeros included) and every string of more than max_len digits."""
    keep_s = {str(int(k)) for k in keep}
    if any(len(k) > max_len for k in keep_s):
        raise ValueError(f"case numbers above {max_len} digits: {sorted(k for k in keep_s if len(k) > max_len)}")
    out = []
    for length in range(1, max_len + 1):
        out += _complement("", length, keep_s)
    return out + ["[0-9]" * (max_len + 1) + "*"]


def extract_exclude(keep_cases, extra=()) -> list[str]:
    """fnmatch globs (data_engine.download.extract) that keep only the files of `keep_cases`: per complement fragment F,
    '*/F_[FST]_[OC]/' drops the Task II case folders '<stage> frame <N>/<case>_<stage>_<O|C>/' (frames and masks) and
    'F[ .-]*' drops the root-level video files '<case>.mp4', '<case> 1.mp4', '<case>-<case> Concise.mp4'; `extra` adds
    exact names (unannotated parts of kept cases)."""
    frags = number_complement(keep_cases)
    return [f"*/{f}_[FST]_[OC]/" for f in frags] + [f"{f}[ .-]*" for f in frags] + list(extra)


# ---- phase labels and sampling ----------------------------------------------------------------------------------------
def phase_intervals(video: dict, label_values: dict, stats: Counter) -> list[tuple[int, int, str]]:
    """[(first JSON frame, last JSON frame, native)] of one JSON video; an unmapped label string becomes CONFLICT (its
    frames are never sampled) and is counted as unknown_label:<string>."""
    out = []
    for an in video.get("annotations") or []:
        f0, f1 = (int(x) for x in an["segment(frames)"])
        if f1 < f0:
            stats["skip:inverted_interval"] += 1
            continue
        native = label_values.get(an["label"])
        if native is None:
            stats[f"unknown_label:{an['label']}"] += 1
            native = CONFLICT
        out.append((f0, f1, native))
    return out


def label_at(f: int, intervals: list[tuple[int, int, str]], other: str, nested: set[tuple[str, str]]) -> str:
    """Native at JSON frame f: the covering interval's label, `other` when none covers it, the inner label of a nested
    (outer, inner) pair when exactly that pair covers it, CONFLICT otherwise."""
    cover = {lab for f0, f1, lab in intervals if f0 <= f <= f1}
    if not cover:
        return other
    if len(cover) == 1:
        return next(iter(cover))
    if len(cover) == 2:
        for outer, inner in nested:
            if cover == {outer, inner}:
                return inner
    return CONFLICT


def pick_seconds(intervals: list[tuple[int, int, str]], fps: float, duration: float, other: str,
                 nested: set[tuple[str, str]], strides: dict[str, int], margin_s: float,
                 stats: Counter) -> list[tuple[int, str]]:
    """[(second, native)] for whole seconds s < duration with s % strides[label] == 0, where label = label_at(JSON frame
    floor(s * fps)) and the label is the same at every JSON frame within margin_s of s (checked at the interval edges
    inside the window; the video's first and last frames are no transitions)."""
    last = int(math.floor(duration * fps + 1e-6)) - 1
    edges = sorted({e for f0, f1, _ in intervals for e in (f0, f1 + 1) if 0 < e <= last})
    margin = max(0, int(round(margin_s * fps)))
    out = []
    for s in range(int(math.ceil(duration)) if duration > 0 else 0):
        f = int(math.floor(s * fps + 1e-6))
        lab = label_at(f, intervals, other, nested)
        if lab == CONFLICT:
            stats["skip:conflicting_phases"] += 1
            continue
        if lab not in strides:
            raise AdapterError(f"phase_stride_s has no stride for {lab!r}")
        if s % strides[lab]:
            continue
        near = False
        for e in edges[bisect.bisect_left(edges, f - margin + 1): bisect.bisect_right(edges, f + margin)]:
            # an edge e may change the label between frames e - 1 and e: both must carry lab
            if label_at(e, intervals, other, nested) != lab or label_at(e - 1, intervals, other, nested) != lab:
                near = True
                break
        if near:
            stats[f"skip:near_phase_boundary:{lab}"] += 1
            continue
        out.append((s, lab))
    return out


def whole_second_strides(strides: dict, natives: list[str]) -> dict[str, int]:
    """{native: stride in whole seconds >= 1} covering exactly the given natives."""
    strides = strides or {}
    unknown = sorted(set(strides) - set(natives))
    missing = [n for n in natives if n not in strides]
    if unknown or missing:
        raise AdapterError(f"phase_stride_s: unknown classes {unknown}, classes without a stride {missing}")
    for k, v in strides.items():
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise AdapterError(f"phase_stride_s[{k!r}] = {v!r}: strides are whole seconds >= 1")
    return dict(strides)


def other_skip_reason(key: str, case: str, meta: dict, skip_cases: set[str], skip_op_types: list[str]) -> str | None:
    """Why the 'Other' samples of JSON video `key` are skipped, or None when they are kept: 'unannotated_phases' when
    its case is in skip_cases (adapter_args.other_skip_cases), else 'combined_cataract_surgery' when its JSON
    'operation type' matches a glob of skip_op_types (case-sensitive: 'PEI_*' matches 'PEI_GSL_GT120', not 'GT120' or
    'SPI_GSL_GT120'). Raises when globs are given and the video has no 'operation type'."""
    if case in skip_cases:
        return "unannotated_phases"
    if not skip_op_types:
        return None
    op = meta.get("operation type")
    if not isinstance(op, str) or not op.strip():
        raise AdapterError(f"video {key!r}: no 'operation type' in the annotation for other_skip_operation_types")
    return "combined_cataract_surgery" if any(fnmatch.fnmatchcase(op, p) for p in skip_op_types) else None


# ---- frames -----------------------------------------------------------------------------------------------------------
def _atomic_save(img: Image.Image, path: Path, **kw) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp{path.suffix}")
    img.save(tmp, **kw)
    os.replace(tmp, path)


def display_size(width: int, height: int, sar: Fraction | None) -> tuple[int, int]:
    """Square-pixel size of a frame with sample aspect ratio `sar` (widen when sar > 1, heighten when sar < 1)."""
    if not sar or sar == 1:
        return width, height
    if sar > 1:
        return int(round(width * sar)), height
    return width, int(round(height / sar))


def due_targets(targets: list[float], j: int, t: float, half: float) -> int:
    """Index past the sorted targets that a frame at time t satisfies, starting at j: a target takes the first frame
    whose time is >= target - half (half a frame interval), i.e. the frame nearest to it in a regular stream."""
    while j < len(targets) and t >= targets[j] - half:
        j += 1
    return j


def probe_video(path: Path) -> dict:
    import av
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        cc = s.codec_context
        dur = float(s.duration * s.time_base) if s.duration else float(c.duration or 0) / 1e6
        return {"width": cc.width, "height": cc.height, "sar": cc.sample_aspect_ratio, "duration": dur,
                "rate": float(s.average_rate) if s.average_rate else None}


def extract_frames(video: Path, wanted: dict[int, Path], size: tuple[int, int], quality: int, threads: int,
                   stats: Counter) -> None:
    """Decode `video` from the start and write, for each wanted whole second s that has no JPEG yet, the frame nearest
    to time s, resized to `size` (square pixels), as JPEG q`quality` 4:4:4 (atomic rename)."""
    todo = {s: p for s, p in wanted.items() if not p.exists()}
    if not todo:
        return
    import av
    secs = sorted(todo)
    targets = [float(s) for s in secs]
    j = 0
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        stream.codec_context.thread_count = max(1, int(threads))
        half = 0.5 / float(stream.average_rate or 25)
        for frame in container.decode(stream):
            if frame.pts is None:
                raise AdapterError(f"{video.name}: frame without pts")
            k = due_targets(targets, j, float(frame.pts * stream.time_base), half)
            if k > j:
                img = frame.to_image()
                if img.size != tuple(size):
                    img = img.resize(tuple(size), Image.LANCZOS)
                for i in range(j, k):
                    _atomic_save(img, todo.pop(secs[i]), format="JPEG", quality=quality, subsampling=0)
                    stats["frames_written"] += 1
                j = k
            if j >= len(targets):
                break
    stats["frames_not_decoded"] += len(todo)


def frame_measures(path: Path) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """(half-resolution RGB uint8, lit mask, {lit, edge, mean_r, mean_g, mean_b}) of one frame: lit = fraction of pixels
    whose max channel > 40; edge = mean absolute horizontal + vertical grey difference in the central crop (middle
    half of each axis); mean_* = mean colour of the lit pixels."""
    with Image.open(path) as im:
        a = np.asarray(im.convert("RGB").reduce(2))
    f = a.astype(np.float32)
    grey = f.mean(axis=2)
    lit = f.max(axis=2) > 40
    h, w = grey.shape
    c = grey[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
    edge = float(np.abs(np.diff(c, axis=1)).mean() + np.abs(np.diff(c, axis=0)).mean())
    mean = f[lit].mean(axis=0) if lit.any() else np.full(3, np.nan, dtype=np.float32)
    return a, lit, {"lit": float(lit.mean()), "edge": edge, "mean_r": float(mean[0]), "mean_g": float(mean[1]),
                    "mean_b": float(mean[2])}


def colour_fractions(a: np.ndarray, lit: np.ndarray, gain) -> tuple[float, float]:
    """(tissue, blue): fractions of the lit pixels with R - B > 15 / B - R > 10 after the per-channel gains."""
    b = a.astype(np.float32) * np.asarray(gain, dtype=np.float32)
    n = max(int(lit.sum()), 1)
    tissue = float((((b[..., 0] - b[..., 2]) > 15) & lit).sum() / n)
    blue = float((((b[..., 2] - b[..., 0]) > 10) & lit).sum() / n)
    return tissue, blue


def video_gain(measures: list[dict], ref_rgb, min_lit: float, min_edge: float) -> np.ndarray:
    """Per-channel gains ref_rgb / (median over the video's lit, sharp frames of their mean lit colour): removes the
    colour cast of a recording (the ~30 fps videos are green-cyan, others pink); ones when no frame qualifies."""
    ok = [(m["mean_r"], m["mean_g"], m["mean_b"]) for m in measures
          if m["lit"] >= min_lit and m["edge"] >= min_edge and not math.isnan(m["mean_r"])]
    if not ok:
        return np.ones(3, dtype=np.float32)
    med = np.median(np.asarray(ok, dtype=np.float32), axis=0)
    return np.asarray(ref_rgb, dtype=np.float32) / np.maximum(med, 1.0)


def uninformative_frames(paths: dict[int, Path], cfg: dict) -> set[int]:
    """Seconds of one video whose frame fails the content filter: lit < min_lit (dark or black), edge < min_edge (blank,
    overexposed or defocused), and, after the video's colour cast is removed (video_gain), tissue < min_tissue or
    blue > max_blue (drapes, trays and other views without the reddish operating field)."""
    if not cfg:
        return set()
    items = [(s, *frame_measures(p)) for s, p in sorted(paths.items()) if p.exists()]
    gain = video_gain([m for *_, m in items], cfg["ref_rgb"], cfg["min_lit"], cfg["min_edge"])
    out = set()
    for s, a, lit, m in items:
        if m["lit"] < cfg["min_lit"] or m["edge"] < cfg["min_edge"]:
            out.add(s)
            continue
        tissue, blue = colour_fractions(a, lit, gain)
        if tissue < cfg["min_tissue"] or blue > cfg["max_blue"]:
            out.add(s)
    return out


# ---- masks ------------------------------------------------------------------------------------------------------------
def read_mask(path: Path) -> np.ndarray:
    """HxW uint8 class map of a Task II mask (8-bit L)."""
    with Image.open(path) as im:
        if im.mode != "L":
            raise AdapterError(f"{path.name}: mask mode {im.mode}, expected L")
        return np.asarray(im).astype(np.uint8)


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


def box_purity(lm: np.ndarray, value: int, box: tuple[int, int, int, int], entry_values: list[int]) -> float:
    """Share of `value` among the pixels of this entry's class values inside box."""
    x, y, w, h = box
    sub = lm[y:y + h, x:x + w]
    own = int(np.isin(sub, entry_values).sum())
    return float(np.count_nonzero(sub == value) / own) if own else 0.0


def mask_fields(lm: np.ndarray, values: dict[int, str], known: set[int], min_area: int, box_min_area: int,
                box_min_purity: float, stats: Counter, box_min_fill: float = 0.0) -> dict | None:
    """Record fields of one class map for one entry (`values` = this entry's {pixel: native}; `known` = every listed
    value incl. background and null ones), or None when the frame is skipped (reason counted in stats)."""
    counts = np.bincount(lm.ravel(), minlength=256)
    unknown = [int(v) for v in np.flatnonzero(counts) if int(v) not in known]
    if unknown:
        for v in unknown:
            stats[f"unknown_label:mask_value_{v}"] += 1
        return None
    present = [v for v in sorted(values) if counts[v] >= min_area]
    for v in sorted(values):
        if 0 < counts[v] < min_area:
            stats[f"below_min_area:{values[v]}"] += 1
    if not present:
        stats["skip:no_class_above_min_area" if any(counts[v] for v in values) else "skip:no_entry_class"] += 1
        return None
    own = sorted(values)
    boxes, box_labels = [], []
    for v in present:
        area, box = largest_component(lm, v)
        if area < box_min_area:
            stats[f"box_skip:small:{values[v]}"] += 1
            continue
        if area < box_min_fill * box[2] * box[3]:
            stats[f"box_skip:sparse:{values[v]}"] += 1
            continue
        if box_purity(lm, v, box, own) < box_min_purity:
            stats[f"box_skip:impure:{values[v]}"] += 1
            continue
        boxes.append([float(t) for t in box])
        box_labels.append(values[v])
    natives = sorted({values[v] for v in present})
    return {"mask_values": {str(v): values[v] for v in present}, "labels": natives, "mask_labels": natives,
            "boxes": boxes, "box_labels": box_labels, "count": None,
            "size": [int(lm.shape[1]), int(lm.shape[0])]}


# ---- workers ----------------------------------------------------------------------------------------------------------
def process_job(job: dict) -> tuple[list[dict], dict]:
    """One video (phase) or one case folder (masks) -> ([per-item result], stats). Pure function of the job."""
    stats: Counter = Counter()
    res = _phase_video(job, stats) if job["mode"] == "phase" else _mask_folder(job, stats)
    return res, dict(stats)


def _phase_video(job: dict, stats: Counter) -> list[dict]:
    video = Path(job["video"])
    meta = job["meta"]
    info = probe_video(video)
    if abs(info["duration"] - float(meta["duration"])) > float(job["max_duration_diff_s"]):
        stats["skip:duration_mismatch"] += 1
        return []
    stats[f"video:{info['width']}x{info['height']}:sar{info['sar']}"] += 1
    nested = {tuple(p) for p in job["nested"]}
    intervals = phase_intervals(meta, job["label_values"], stats)
    picks = pick_seconds(intervals, float(meta["fps"]), min(float(meta["duration"]), info["duration"]),
                         job["other"], nested, job["strides"], float(job["margin_s"]), stats)
    size = display_size(info["width"], info["height"], info["sar"])
    out_dir = Path(job["frames_dir"]) / job["key"]
    frames = {s: out_dir / f"{job['key']}_s{s:05d}.jpg" for s, _ in picks}
    extract_frames(video, frames, size, job["quality"], job["threads"], stats)
    dropped = uninformative_frames(frames, job["content_filter"])
    out = []
    for s, lab in picks:
        path = frames[s]
        if not path.exists():
            stats["skip:frame_not_decoded"] += 1
            continue
        if s in dropped:
            stats[f"skip:out_of_view_or_blank:{lab}"] += 1
            continue
        if job.get("skip_other") and lab == job["other"]:    # other_skip_reason(): after the content filter
            stats[f"skip:other_{job['skip_other']}"] += 1
            continue
        out.append({"second": s, "image": str(path), "labels": [lab], "size": list(size)})
    stats["frames_sampled"] += len(picks)
    return out


def _mask_folder(job: dict, stats: Counter) -> list[dict]:
    raw = Path(job["raw"])
    values = {int(k): v for k, v in job["values"].items()}
    known = set(job["known"])
    out = []
    for mpath in sorted((raw / MASKS_ROOT / job["stage"] / job["folder"]).glob("*.png")):
        stats["masks_read"] += 1
        jpg = raw / job["stage"] / job["folder"] / f"{mpath.stem}.jpg"
        if not jpg.exists():
            stats["skip:no_frame"] += 1
            continue
        fields = mask_fields(read_mask(mpath), values, known, job["min_area"], job["box_min_area"],
                             job["box_min_purity"], stats, job["box_min_fill"])
        if fields is None:
            continue
        with Image.open(jpg) as im:
            if list(im.size) != fields["size"]:
                stats["skip:mask_size_mismatch"] += 1
                continue
        out.append({**fields, "image": str(jpg), "mask": str(mpath), "relpath": jpg.relative_to(raw).as_posix()})
    return out


def mp_context():
    """'fork' while this process runs one Python thread; 'forkserver' when other threads run (compact feeds records to
    its own pool), because a child forked from a multi-threaded process can deadlock on a lock held at fork time."""
    return multiprocessing.get_context("fork" if threading.active_count() == 1 else "forkserver")


def _run(jobs: list[dict], workers: int):
    """(job, process_job(job)) in job order; at most 2 x workers jobs in flight, the rest cancelled on early exit."""
    if workers <= 1:
        for job in jobs:
            yield job, process_job(job)
        return
    ex = ProcessPoolExecutor(max_workers=workers, mp_context=mp_context())
    try:
        it = iter(jobs)
        pending = deque((job, ex.submit(process_job, job)) for job in itertools.islice(it, 2 * workers))
        while pending:
            job, fut = pending.popleft()
            res = fut.result()
            nxt = next(it, None)
            if nxt is not None:
                pending.append((nxt, ex.submit(process_job, nxt)))
            yield job, res
    finally:
        ex.shutdown(wait=True, cancel_futures=True)


# ---- entry point ------------------------------------------------------------------------------------------------------
def _phase_jobs(ctx: Context, splits: dict[str, str], ann: dict) -> list[dict]:
    a = ctx.args
    natives = [lab["native"] for lab in ctx.entry["labels"]]
    label_values = {str(k): v for k, v in (a.get("label_values") or {}).items()}
    other = a.get("other_native")
    mapped = {v for v in label_values.values() if v is not None}
    bad = sorted(mapped - set(natives)) + ([other] if other is not None and other not in natives else [])
    if bad:
        raise AdapterError(f"label_values / other_native map to non-natives {bad}")
    nested = [list(p) for p in a.get("nested") or []]
    for p in nested:
        if len(p) != 2 or set(p) - set(natives):
            raise AdapterError(f"nested: {p!r} is not an [outer, inner] pair of natives")
    cfg = a.get("content_filter") or {}
    if cfg and set(cfg) != {"ref_rgb", "min_lit", "min_edge", "min_tissue", "max_blue"}:
        raise AdapterError(f"content_filter needs ref_rgb, min_lit, min_edge, min_tissue, max_blue; got {sorted(cfg)}")
    base = {"mode": "phase", "label_values": label_values, "other": other, "nested": nested,
            "strides": whole_second_strides(a.get("phase_stride_s"), sorted(mapped | ({other} if other else set()))),
            "margin_s": float(a.get("boundary_margin_s", 1.0)), "content_filter": cfg,
            "quality": int(a.get("jpeg_quality", 95)), "threads": int(a.get("decode_threads", 2)),
            "max_duration_diff_s": float(a.get("max_duration_diff_s", 1.0)),
            "frames_dir": str(ctx.raw / "_derived" / "frames")}
    dups = {str(k): str(v) for k, v in (a.get("duplicates") or {}).items()}
    skip_other = {str(k) for k in (a.get("other_skip_cases") or {})}
    bad = sorted(c for c in skip_other if splits.get(c) not in ("train", "val"))
    if bad:
        raise AdapterError(f"other_skip_cases: {bad} are not train/val cases")
    skip_ops = a.get("other_skip_operation_types") or []
    if not isinstance(skip_ops, list) or not all(isinstance(p, str) and p.strip() for p in skip_ops):
        raise AdapterError(f"other_skip_operation_types: {skip_ops!r} is not a list of globs")
    jobs = []
    for p in sorted(ctx.raw.glob("*.mp4"), key=lambda q: q.name):
        parsed = video_key(p.name)
        if parsed is None:
            ctx.stats[f"skip:unexpected_video:{p.name}"] += 1
            continue
        case, key = parsed
        if case in dups:                                  # byte-identical copy of a usable video: never decoded
            ctx.stats[f"skip:duplicate_of:{dups[case]}"] += 1
            continue
        split = splits.get(case, "unknown")               # from the file name alone
        if not ctx.usable(split):                         # test / unknown cases: the mp4 is never opened
            continue
        meta = ann.get(key)
        if meta is None:
            ctx.stats["skip:unannotated_video"] += 1
            continue
        if SUBSETS.get(meta.get("subset")) != split:
            raise AdapterError(f"{p.name}: listed as {split}, annotation subset {meta.get('subset')!r}")
        assert_not_quarantined(p)
        reason = other_skip_reason(key, case, meta, skip_other, skip_ops)
        if reason:
            ctx.stats[f"videos_other_skipped:{reason}"] += 1
        jobs.append({**base, "video": str(p), "key": key, "case": case, "split": split, "meta": meta,
                     "skip_other": reason})
    return jobs


def _mask_jobs(ctx: Context, splits: dict[str, str]) -> list[dict]:
    a = ctx.args
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    background = int(a.get("background_value", 1))
    known = {background}
    values: dict[str, str] = {}
    for k, v in (a.get("mask_values") or {}).items():
        if not str(k).isdigit() or not 0 <= int(k) <= 255 or int(k) == background:
            raise AdapterError(f"mask_values: key {k!r} is not a class pixel value")
        known.add(int(k))
        if v is not None:
            if v not in natives:
                raise AdapterError(f"mask_values: {v!r} is not a registry native")
            values[str(int(k))] = v
    if not values:
        raise AdapterError("mask_values maps no value to a native")
    base = {"mode": "masks", "raw": str(ctx.raw), "values": values, "known": sorted(known),
            "min_area": int(a.get("min_area", 1000)), "box_min_area": int(a.get("box_min_area", 2000)),
            "box_min_purity": float(a.get("box_min_purity", 0.5)), "box_min_fill": float(a.get("box_min_fill", 0.0))}
    jobs = []
    for stage in sorted(p for p in ctx.raw.iterdir() if p.is_dir() and STAGE_DIR.match(p.name)):
        for d in sorted(q for q in stage.iterdir() if q.is_dir()):
            m = CASE_DIR.match(d.name)
            if not m:
                ctx.stats[f"skip:unexpected_folder:{d.name}"] += 1
                continue
            split = splits.get(m.group("case"), "unknown")   # from the folder name alone
            if not ctx.usable(split):                         # test / unknown cases: no frame or mask is opened
                continue
            assert_not_quarantined(d)
            if not (ctx.raw / MASKS_ROOT / stage.name / d.name).is_dir():
                ctx.stats["skip:folder_without_masks"] += 1
                continue
            jobs.append({**base, "stage": stage.name, "folder": d.name, "case": m.group("case"), "split": split})
    return jobs


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    mode = a.get("mode")
    if mode not in MODES:
        raise AdapterError(f"unknown mode {mode!r} ({' or '.join(MODES)})")
    assert_not_quarantined(ctx.raw)
    splits = listed_splits(a)
    ann = load_annotation(ctx.raw / a.get("annotation", ANNOTATION))
    check_splits(splits, ann, a.get("test_duplicates"))
    jobs = _phase_jobs(ctx, splits, ann) if mode == "phase" else _mask_jobs(ctx, splits)
    ns = a.get("holdout_namespace")
    workers = max(1, min(MAX_WORKERS, int(a.get("workers", MAX_WORKERS))))
    for job, (results, st) in _run(jobs, workers):
        ctx.stats.update(st)
        ctx.stats["videos" if mode == "phase" else "folders"] += 1
        for r in results:
            path = Path(r["image"])
            if mode == "phase":
                rel = f"{Path(job['video']).name}#s{r['second']:05d}"
                rec = ctx.record(path, rel, job["split"], group_override=job["case"], labels=r["labels"],
                                 size=r["size"])
            else:
                rec = ctx.record(path, r["relpath"], job["split"], group_override=job["case"], labels=r["labels"],
                                 boxes=r["boxes"], box_labels=r["box_labels"], mask=r["mask"],
                                 mask_values=r["mask_values"], mask_labels=r["mask_labels"], count=None,
                                 size=r["size"])
            if ns:          # hash under the namespace key (the download group here), as cholec80_cvs does
                rec["split"] = Context({"id": ns}, ctx.raw, ctx.work, a).assign(rec["group"])
            yield rec
