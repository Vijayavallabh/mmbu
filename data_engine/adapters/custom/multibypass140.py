"""MultiBypass140 adapter (download_group multibypass140): one module for multibypass140_phase (adapter_args.mode
'phase'), multibypass140_step ('step') and multibypass140_adverse_event ('adverse_event'), plus the frame extraction
step that turns the streamed fold-0 training videos into the frame cache the three entries share:

  uv run python -m data_engine.adapters.custom.multibypass140 extract [--delete-videos] [--workers N]
  uv run python -m data_engine.adapters.custom.multibypass140 plan        # frames per video, nothing decoded

Layout (verified 2026-11-01) under <raw> = /home/prachh/work/mmbu/raw/multibypass140:
  _downloads/strasbourg_train_1fps_100_0.pickle, bern_train_1fps_100_0.pickle   the fold-0 TRAIN label pickles (GitHub,
      pinned commit; git blob ids as registered). A dict {video id: [row, ...]} with one row per second of the labelled
      range: {'Frame_id': '<video>_<n + 1:08d>', 'Original_frame_id': n, 'Phase_gt', 'Step_gt', 'unique_id'}, all int
      except Frame_id; n runs consecutively from the first labelled second, which is > 0 where out-of-body time was cut
      at the start (up to 706 s), and the range can also end before the stream (out-of-body time at the end). 40 keys per
      centre (SBPnn / BBPnn), disjoint; no training row has Phase_gt 12 (out_of_body) or 13.
  _downloads/phase.csv, step.csv          class tables (adapter_args.label_values copy them)
  multibypass06_corrected/labels/<centre>/labels/train/1fps_100_0_with_iae.pickle   the fold-0 TRAIN IAE pickles (the
      only two members of multibypass06_corrected.zip ever requested). Same row layout with a plain Frame_id
      '<n + 1:08d>', plus the presence flags 'Bleeding', 'Mechanical injury', 'Thermal injury', 'Ischemic injury',
      'Insufficient closure of anastomosis' (0/1 in every row), one-hot grade columns '<field> - <grade>' (exactly one set
      per positive field), 'Overall', 'Event_ID' (list) and 'Bleeding - rectified' (always 0).
  <member path of each training video>, e.g. StrasBypass70/videos/SBP01.mp4 (adapter video_member): present only between
      a download run and the extraction pass that deletes it.
  _derived/frames/<video>/<video>_tSSSSS.jpg   the shared frame cache (JPEG q95 4:4:4, native size); frames.json per video
      (stream facts, planned / missing seconds, timing probes, deletion); extract_log.jsonl
  _derived/probes/<video>/                      timing probes outside the plan (never records)
All label pickles hold only dicts, lists, str and int (pickletools: no GLOBAL / STACK_GLOBAL / REDUCE opcode); they are
read with an Unpickler that refuses every global, so loading cannot run code.

Training videos and guards: a video is official train iff it is a key of its centre's fold-0 train pickle and not in
adapter_args.exclude_videos. The IAE release's fold-0 train keys equal the GitHub ones except that Bern has BBP04 instead
of BBP38 (adapter_args.iae_key_mismatch pins exactly this): BBP38 is excluded from all three entries (it is IAE
validation or test), BBP04 is never fetched and its IAE rows are dropped unread. 79 videos remain (40 SBP + 39 BBP).
Only their mp4s are ever requested: fetch_config multibypass140.extract.range_members streams the listed members of the
four zips by HTTP range requests (data_engine.fetchers.remote_zip_members), so no validation or test video is downloaded.
Any video file or frame folder of another id on disk stops the run before anything is read (assert_only_train_on_disk).

Videos (frames.json): MPEG-4 Part 2, constant 25 fps, first pts 0; Bern 720 x 576 (time base 1/12800; BBP53 declares
24.999 fps, time base 1/24999), Strasbourg 854 x 480. Out-of-body time is anonymised with flat frames of one brown
colour (luma about 65, zero gradient), not black.

Frame timing (FRAME_RULE): row n (Original_frame_id n, Frame_id number n + 1) labels the image `ffmpeg -vf fps=1` writes
as number n + 1 (util/extract_frames.py of the release), i.e. the last frame whose time is < n + 0.5 s: frame 25 n + 12.
The fps filter (round=near) maps input frame k to output tick round(k / 25) and outputs, per tick, the last input frame
mapped to it (checked with libavfilter 12 through PyAV: ticks 0-4 -> frames 12, 37, 62, 87, 112; the tests compare
decode_seconds with the filter itself). decode_seconds applies the rule on frame times, so a 24.999 fps stream gets the
frames ffmpeg would pick. Alignment check (frames.json probes at the first and last labelled seconds and the two seconds
outside them): the flat out-of-body frames end and start at the edges of the labelled range.

Sampling (plan_mode), at whole seconds s of the labelled range: s % stride[label of s] == 0, and the label is constant on
[s - boundary_margin_s, s + boundary_margin_s]; every end of a run of one label counts, including the first and last
labelled seconds. A null-mapped or unmapped id is never sampled (an unmapped id is counted as unknown_label:<id>), and
registry labels with use: false are counted (skip:unused_label:<native>) and never sampled.
  phase: Phase_gt via label_values; a Phase_gt outside 0-12 stops the run.
  step: Step_gt via label_values (0 null step -> null); rows with Phase_gt in skip_phase_values are skipped; rows of a
    step outside the phases of adapter_args.hierarchy are counted (hierarchy_outside_rows:<native>), never relabelled.
  adverse_event: the IAE rows of the training videos (iae_rows: keys and a join with the GitHub rows; a Phase_gt/Step_gt
    difference is allowed only one second from a GitHub label change, which is what the 13 differences are); all flags 0
    -> 'no IAE', exactly one flag -> that field (record field iae_severity = its grade; 0 for 'no IAE'), two or more ->
    skip:multi_iae. 'no IAE' seconds also lie >= no_iae_min_distance_s from any second with a flag set.

Frames: `extract` computes the union of the seconds that the group's registry entries sample (frame_plan), decodes each
training video once with PyAV up to its last needed frame, writes the frames by atomic rename, and with --delete-videos
deletes the mp4 once every planned second has a frame and the labelled range lies inside the stream. iter_records never
decodes: it reads the cache, so it runs after the videos are gone (a planned frame that is missing is counted as
skip:frame_not_extracted). Changing strides after a video was deleted needs that video again: remove its entry from
_downloads/<archive>.members.json and the archive's .done marker, then rerun data_engine.download.

Content filter (adapter_args.content_filter; label-independent, so the three entries drop the same frames), measured on
the cached JPEG at 1/4 scale (JPEG draft decoding): luma = mean grey; lit = fraction of pixels with max channel > 30;
edge = mean absolute horizontal plus vertical grey difference of the central crop (middle half of each axis). A frame
is dropped when luma < min_luma (near_black), lit < min_lit (mostly_dark) or edge < min_edge (featureless: the flat
anonymised out-of-body frames, edge 0, which also occur inside labelled ranges, and defocused close-ups).

Records: relpath '<video member>#tSSSSS' (S = second), group = the video id (group_from), split = core's group hash keyed
by the download group (all three entries hold out the same videos), official_split 'train', labels [native].
Videos are processed by a process pool (adapter_args.workers, capped at 12) and records yielded in video order.
"""
from __future__ import annotations

import bisect
import hashlib
import itertools
import json
import multiprocessing
import os
import pickle
import re
import threading
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.guard import assert_not_quarantined

FPS = 25
MODES = ("phase", "step", "adverse_event")
CENTRES = {"strasbourg": "SBP", "bern": "BBP"}
VIDEO_ID = re.compile(r"^(?P<c>BBP|SBP)(?P<n>\d{2})$")
TRAIN_LABELS = {"strasbourg": "_downloads/strasbourg_train_1fps_100_0.pickle",
                "bern": "_downloads/bern_train_1fps_100_0.pickle"}
IAE_FIELDS = ("Bleeding", "Mechanical injury", "Thermal injury", "Ischemic injury", "Insufficient closure of anastomosis")
NO_IAE = "no IAE"
MAX_PHASE = 12                           # Phase_gt 0-11 = phases, 12 = out_of_body; 13 (severe_index) is no phase
VIDEOS_PER_CENTRE = 40
MAX_WORKERS = 12
FRAME_RULE = "last frame with t < s + 0.5 s (ffmpeg -vf fps=1, round=near): frame 25 s + 12 of a 25 fps stream"


# ---- label files -------------------------------------------------------------------------------------------------------
class _NoGlobals(pickle.Unpickler):
    """The label pickles hold only dicts, lists, str and int (pickletools, 2026-11-01: no GLOBAL, STACK_GLOBAL or REDUCE
    opcode). Every global (class, function, numpy type) is refused, so loading a pickle cannot run code."""

    def find_class(self, module, name):
        raise AdapterError(f"label pickle references {module}.{name}: refused (only builtin dicts, lists, str and int)")


def load_pickle(path: Path):
    assert_not_quarantined(path)
    with open(path, "rb") as f:
        return _NoGlobals(f).load()


def video_member(video: str) -> str:
    """Archive member path (= path under <raw>) of a video: BBP01-39 in multibypass01_corrected.zip, BBP40-70 in
    multibypass02.zip, SBP01-29 in multibypass04.zip and SBP30-70 in multibypass05.zip (central directories, registry)."""
    m = VIDEO_ID.match(video)
    if not m or not 1 <= int(m["n"]) <= 70:
        raise AdapterError(f"not a MultiBypass140 video id: {video!r}")
    if m["c"] == "BBP":
        return (f"multibypass01_corrected/BernBypass70/videos/{video}.mp4" if int(m["n"]) <= 39
                else f"BernBypass70/videos/{video}.mp4")
    return f"StrasBypass70/videos/{video}.mp4"


def video_archive(video: str) -> str:
    n = int(VIDEO_ID.match(video)["n"])
    if video.startswith("BBP"):
        return "multibypass01_corrected.zip" if n <= 39 else "multibypass02.zip"
    return "multibypass04.zip" if n <= 29 else "multibypass05.zip"


def check_rows(video: str, rows, prefixed: bool = True) -> None:
    """One video's rows: dicts with int Original_frame_id running consecutively from its first value and Frame_id
    '<video>_<Original_frame_id + 1:08d>' (GitHub pickles; the 1-based number of the release's ffmpeg fps=1 frame
    files) or '<Original_frame_id + 1:08d>' (IAE pickles, prefixed=False)."""
    if not isinstance(rows, list) or not rows or not all(isinstance(r, dict) for r in rows):
        raise AdapterError(f"{video}: rows are not a non-empty list of dicts")
    first = rows[0].get("Original_frame_id")
    if type(first) is not int or first < 0:
        raise AdapterError(f"{video}: first Original_frame_id {first!r}")
    for i, r in enumerate(rows):
        n = r.get("Original_frame_id")
        if type(n) is not int or n != first + i:
            raise AdapterError(f"{video}: row {i} has Original_frame_id {n!r}, expected {first + i}")
        want = f"{video}_{n + 1:08d}" if prefixed else f"{n + 1:08d}"
        if r.get("Frame_id") != want:
            raise AdapterError(f"{video}: row {i} has Frame_id {r.get('Frame_id')!r}, expected {want}")


def read_train_labels(raw: Path, files: dict | None = None, per_centre: int = VIDEOS_PER_CENTRE,
                      exclude=()) -> dict[str, list]:
    """{video: rows} of the two fold-0 TRAIN pickles (adapter_args.label_files / reference_files): `per_centre` keys per
    centre, all with the centre's prefix, no key in both, rows checked by check_rows. Anything else stops the run.
    `exclude` (adapter_args.exclude_videos) drops listed keys after these checks; each must be a key."""
    files = files or TRAIN_LABELS
    out: dict[str, list] = {}
    for centre, prefix in CENTRES.items():
        d = load_pickle(raw / files[centre])
        if not isinstance(d, dict):
            raise AdapterError(f"{files[centre]}: not a dict")
        bad = sorted(str(k) for k in d if not (isinstance(k, str) and VIDEO_ID.match(k) and k.startswith(prefix)))
        if bad or len(d) != per_centre:
            raise AdapterError(f"{files[centre]}: {len(d)} keys (expected {per_centre}), not {prefix}NN: {bad[:5]}")
        for k in sorted(d):
            if k in out:
                raise AdapterError(f"{k} is a key of both train pickles")
            check_rows(k, d[k])
            out[k] = d[k]
    missing = sorted(set(exclude) - set(out))
    if missing:
        raise AdapterError(f"exclude_videos {missing} are not keys of the fold-0 train pickles")
    return {k: v for k, v in out.items() if k not in set(exclude)}


# ---- per-second labels and sampling ------------------------------------------------------------------------------------
def whole_second_strides(strides, natives, what: str) -> dict[str, int]:
    """{native: stride in whole seconds >= 1} covering exactly the sampled natives."""
    strides = strides or {}
    unknown, missing = sorted(set(strides) - set(natives)), sorted(set(natives) - set(strides))
    if unknown or missing:
        raise AdapterError(f"{what}: unknown classes {unknown}, classes without a stride {missing}")
    for k, v in strides.items():
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise AdapterError(f"{what}[{k!r}] = {v!r}: strides are whole seconds >= 1")
    return dict(strides)


def mapped(value, values: dict[str, str | None], stats: Counter):
    """Native string of a class id, None for a null mapping (never sampled), ('unknown', id) for an unmapped id
    (counted as unknown_label:<id>, never sampled)."""
    key = str(value)
    if key in values:
        return values[key]
    stats[f"unknown_label:{key}"] += 1
    return ("unknown", key)


def pick_seconds(first: int, labels: list, strides: dict[str, int], margin: int, stats: Counter,
                 keep=None) -> list[tuple[int, str]]:
    """[(second, native)] over the labelled seconds first, first + 1, ...: seconds s whose label L (labels[s - first])
    is a native with a stride, s % strides[L] == 0, and L constant on [s - margin, s + margin]. Every end of a run of
    one label is a boundary, the first and last labelled seconds included (out-of-body time before and after). A None
    or ('unknown', id) label is never sampled and ends runs. keep(s, L) can veto a second."""
    out = []
    pos = 0
    for value, grp in itertools.groupby(labels):
        n = sum(1 for _ in grp)
        a, b = first + pos, first + pos + n - 1
        pos += n
        if not isinstance(value, str) or value not in strides:
            continue
        step = strides[value]
        for s in range(a + (-a) % step, b + 1, step):
            if s - a < margin or b - s < margin:
                stats["skip:near_label_change"] += 1
                continue
            if keep is not None and not keep(s, value):
                continue
            out.append((s, value))
    return out


def sampled_natives(entry: dict, natives) -> list[str]:
    """The natives an entry samples: those it maps to, minus registry labels with use: false."""
    unused = {lab["native"] for lab in entry["labels"] if lab.get("use") is False}
    known = {lab["native"] for lab in entry["labels"]}
    bad = sorted(set(natives) - known)
    if bad:
        raise AdapterError(f"{entry['id']}: label map gives {bad}, which are not registry natives")
    return sorted(set(natives) - unused)


def _phase_check(video: str, phase) -> None:
    if type(phase) is not int or not 0 <= phase <= MAX_PHASE:
        raise AdapterError(f"{video}: Phase_gt {phase!r} outside 0-{MAX_PHASE}; stop for review (registry adapter_args)")


def phase_labels(video: str, rows: list, values: dict, stats: Counter) -> list:
    """Per-second phase natives (mode 'phase')."""
    out = []
    for r in rows:
        _phase_check(video, r["Phase_gt"])
        out.append(mapped(r["Phase_gt"], values, stats))
    return out


def step_labels(video: str, rows: list, values: dict, skip_phases: set[int], hierarchy: dict, stats: Counter) -> list:
    """Per-second step natives (mode 'step'): rows whose Phase_gt is in skip_phases are None. Rows of a step outside the
    phases that the README hierarchy allows for it are counted (hierarchy_outside_rows:<native>), never relabelled."""
    allowed = defaultdict(set)
    for p, steps in (hierarchy or {}).items():
        for s in steps:
            allowed[int(s)].add(int(p))
    out = []
    for r in rows:
        p, s = r["Phase_gt"], r["Step_gt"]
        _phase_check(video, p)
        if type(s) is not int:
            raise AdapterError(f"{video}: Step_gt {s!r} is not an int")
        if p in skip_phases:
            stats["skip:phase_value"] += 1
            out.append(None)
            continue
        native = mapped(s, values, stats)
        if hierarchy and isinstance(native, str) and p not in allowed[s]:
            stats[f"hierarchy_outside_rows:{native}"] += 1
        out.append(native)
    return out


# ---- adverse events ----------------------------------------------------------------------------------------------------
def iae_rows(raw: Path, a: dict, train: dict[str, list], stats: Counter) -> dict[str, list]:
    """{video: IAE rows} of the two fold-0 train IAE pickles (adapter_args.label_files) for the training videos
    `train` (GitHub fold-0 train keys minus exclude_videos). The key sets must differ from the GitHub train keys exactly
    as adapter_args.iae_key_mismatch pins (only_iae: IAE-train keys that are not GitHub-train, dropped before any of their
    rows is examined; only_train: GitHub-train keys without IAE-train rows, which must be in exclude_videos); any other
    difference stops the run. Rows are checked as check_rows (plain Frame_id). At every second both pickles hold,
    Phase_gt and Step_gt must agree, except one second next to a label change of the GitHub labels (a one-second shift
    of the change, counted as iae_label_shift_rows); a video whose shared seconds fall short of (1 - max_unmatched_frac)
    of either row count stops the run (adapter_args.join_check)."""
    files = a.get("label_files") or {}
    pinned = a.get("iae_key_mismatch") or {}
    only_iae, only_train = set(pinned.get("only_iae") or []), set(pinned.get("only_train") or [])
    excluded = set(a.get("exclude_videos") or [])
    if only_train - excluded:
        raise AdapterError(f"iae_key_mismatch.only_train {sorted(only_train - excluded)} must be in exclude_videos")
    max_unmatched = float(a.get("max_unmatched_frac", 0.01))
    out = {}
    for centre, prefix in CENTRES.items():
        d = load_pickle(raw / files[centre])
        if not isinstance(d, dict):
            raise AdapterError(f"{files[centre]}: not a dict")
        keys = {k for k in d if isinstance(k, str)}
        ref = {k for k in train if k.startswith(prefix)} | {k for k in excluded if k.startswith(prefix)}
        extra, lacking = keys - ref, ref - keys
        if extra != {k for k in only_iae if k.startswith(prefix)} or \
                lacking != {k for k in only_train if k.startswith(prefix)} or len(keys) != len(d):
            raise AdapterError(f"{files[centre]}: keys differ from the fold-0 train pickle beyond iae_key_mismatch "
                               f"(only IAE: {sorted(extra)}, only train: {sorted(lacking)})")
        stats["iae_keys_dropped_unread"] += len(extra)
        for k in sorted(keys & set(train)):
            rows = d[k]
            check_rows(k, rows, prefixed=False)
            ref_rows = train[k]
            first = ref_rows[0]["Original_frame_id"]
            lab = [(r["Phase_gt"], r["Step_gt"]) for r in ref_rows]
            shared = 0
            for r in rows:
                n = r["Original_frame_id"]
                if not 0 <= n - first < len(lab):
                    continue
                shared += 1
                if (r.get("Phase_gt"), r.get("Step_gt")) == lab[n - first]:
                    continue
                i = n - first
                near_change = (i > 0 and lab[i - 1] != lab[i]) or (i + 1 < len(lab) and lab[i + 1] != lab[i])
                if not near_change:
                    raise AdapterError(f"{k}: second {n}: IAE pickle Phase_gt/Step_gt {(r.get('Phase_gt'), r.get('Step_gt'))}"
                                       f" != train pickle {lab[i]} away from a label change")
                stats["iae_label_shift_rows"] += 1
            stats["iae_rows_unmatched"] += len(rows) - shared
            stats["train_rows_without_iae_row"] += len(ref_rows) - shared
            if shared < (1 - max_unmatched) * max(len(rows), len(ref_rows)):
                raise AdapterError(f"{k}: only {shared} of {len(rows)} IAE rows / {len(ref_rows)} train rows share a second")
            out[k] = rows
    if set(out) != set(train):
        raise AdapterError(f"training videos without IAE rows: {sorted(set(train) - set(out))}")
    return out


def iae_class(video: str, row: dict, fields, stats: Counter) -> tuple[str | None, int]:
    """(native, severity) of one IAE row. The category fields are presence flags (0/1, verified 2026-11-01) and the
    grade is the one-hot column '<field> - <grade>'. All fields 0 -> ('no IAE', 0); exactly one field 1 -> (field, its
    grade); two or more -> (None, 0), counted as skip:multi_iae. A missing field, a value other than 0/1, or a positive
    field without exactly one grade column set stops the run."""
    hits = []
    for f in fields:
        if f not in row:
            raise AdapterError(f"{video}: IAE row without field {f!r} (keys {sorted(row)[:8]})")
        v = row[f]
        if type(v) is not int or v not in (0, 1):
            raise AdapterError(f"{video}: second {row.get('Original_frame_id')}: {f} = {v!r}, expected 0 or 1")
        if v:
            grades = [int(c.rsplit(" - ", 1)[1]) for c, x in row.items()
                      if c.startswith(f + " - ") and c.rsplit(" - ", 1)[1].isdigit() and x]
            if len(grades) != 1:
                raise AdapterError(f"{video}: second {row.get('Original_frame_id')}: {f} set with grade columns {grades}")
            hits.append((f, grades[0]))
    if not hits:
        return NO_IAE, 0
    if len(hits) > 1:
        stats["skip:multi_iae"] += 1
        return None, 0
    return hits[0]


def iae_labels(video: str, rows: list, fields, skip_phases: set[int], stats: Counter) -> tuple[list, list, list[int]]:
    """(per-second natives, per-second severities, seconds with any non-zero field) for mode 'adverse_event'."""
    labels, sev, events = [], [], []
    for r in rows:
        _phase_check(video, r["Phase_gt"])
        native, v = iae_class(video, r, fields, stats)
        if native != NO_IAE:
            events.append(r["Original_frame_id"])
        if r["Phase_gt"] in skip_phases:
            stats["skip:phase_value"] += 1
            native = None
        labels.append(native)
        sev.append(v)
    return labels, sev, events


def far_from(events: list[int], s: int, dist: int) -> bool:
    """True when no event second lies within `dist` seconds of s (events sorted)."""
    i = bisect.bisect_left(events, s - dist + 1)
    return i >= len(events) or events[i] > s + dist - 1


# ---- sampling plan per mode --------------------------------------------------------------------------------------------
def plan_mode(entry: dict, a: dict, raw: Path, train: dict[str, list], stats: Counter) -> dict[str, list]:
    """{video: [(second, native, extra fields)]} that the entry samples (before the content filter)."""
    mode = a.get("mode")
    skip_phases = {int(p) for p in a.get("skip_phase_values") or []}
    margin = int(a.get("boundary_margin_s", 0))
    out = {}
    if mode in ("phase", "step"):
        values = {str(k): v for k, v in (a.get("label_values") or {}).items()}
        natives = sampled_natives(entry, {v for v in values.values() if v is not None})
        key = "phase_stride_s" if mode == "phase" else "step_stride_s"
        strides = whole_second_strides(a.get(key), natives, key)
        for v in sorted(train):
            rows = train[v]
            if mode == "phase":
                labs = phase_labels(v, rows, values, stats)
            else:
                labs = step_labels(v, rows, values, skip_phases, a.get("hierarchy") or {}, stats)
            for lab in natives_unused(entry, labs):
                stats[f"skip:unused_label:{lab}"] += 1
            out[v] = [(s, n, {}) for s, n in pick_seconds(rows[0]["Original_frame_id"], labs, strides, margin, stats)]
        return out
    if mode != "adverse_event":
        raise AdapterError(f"unknown mode {mode!r} ({' or '.join(MODES)})")
    fields = list(a.get("iae_fields") or IAE_FIELDS)
    natives = sampled_natives(entry, [NO_IAE, *fields])
    strides = whole_second_strides(a.get("class_stride_s"), natives, "class_stride_s")
    dist = int(a.get("no_iae_min_distance_s", 0))
    for v, rows in sorted(iae_rows(raw, a, train, stats).items()):
        labs, sev, events = iae_labels(v, rows, fields, skip_phases, stats)
        for lab in natives_unused(entry, labs):
            stats[f"skip:unused_label:{lab}"] += 1
        first = rows[0]["Original_frame_id"]

        def keep(s, native, events=events):
            if native == NO_IAE and not far_from(events, s, dist):
                stats["skip:no_iae_near_event"] += 1
                return False
            return True
        out[v] = [(s, n, {"iae_severity": sev[s - first]})
                  for s, n in pick_seconds(first, labs, strides, margin, stats, keep)]
    return out


def natives_unused(entry: dict, labs: list) -> Iterator[str]:
    """Per-second labels that are registry labels with use: false (counted, never sampled)."""
    unused = {lab["native"] for lab in entry["labels"] if lab.get("use") is False}
    return (lab for lab in labs if isinstance(lab, str) and lab in unused)


# ---- frames ------------------------------------------------------------------------------------------------------------
def frame_path(frames_dir: Path, video: str, second: int) -> Path:
    return Path(frames_dir) / video / f"{video}_t{second:05d}.jpg"


def _atomic_save(img: Image.Image, path: Path, **kw) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp{path.suffix}")
    img.save(tmp, **kw)
    os.replace(tmp, path)


def decode_seconds(video: Path, wanted: dict[int, Path], quality: int = 95, threads: int = 2,
                   stats: Counter | None = None) -> dict:
    """Decode `video` from its first frame and write, for each wanted second s without a JPEG yet, the frame that
    `ffmpeg -vf fps=1` outputs for s: the last frame whose time t (pts x time base) is < s + 0.5 (FRAME_RULE). The
    stream must be 25 fps (+- 0.05; one Bern stream declares 24.999) and start at t = 0. Returns the stream facts and
    the written seconds whose frame index round(25 t) is not 25 s + 12 (count odd_frames_n, first 20 in odd_frames)."""
    import av
    stats = stats if stats is not None else Counter()
    todo = sorted(s for s, p in wanted.items() if not p.exists())
    info: dict = {"odd_frames": {}}
    with av.open(str(video)) as c:
        st = c.streams.video[0]
        cc = st.codec_context
        info.update(codec=cc.name, width=cc.width, height=cc.height, fps=str(st.average_rate),
                    time_base=str(st.time_base), frames_header=int(st.frames or 0),
                    duration_s=float(st.duration * st.time_base) if st.duration else None)
        if st.average_rate is None or abs(float(st.average_rate) - FPS) > 0.05:
            raise AdapterError(f"{video.name}: {st.average_rate} fps, expected {FPS}")
        if not todo:
            return info
        cc.thread_type = "AUTO"
        cc.thread_count = max(1, int(threads))
        tb = Fraction(st.time_base)
        prev = prev_t = None
        k, n = 0, 0
        for frame in c.decode(st):
            if frame.pts is None:
                raise AdapterError(f"{video.name}: frame without pts")
            t = frame.pts * tb
            if prev is None and t != 0:
                raise AdapterError(f"{video.name}: first frame at t = {float(t)} s, expected 0")
            if prev_t is not None and t <= prev_t:
                raise AdapterError(f"{video.name}: pts not increasing at t = {float(t)} s")
            while k < len(todo) and t >= todo[k] + Fraction(1, 2):
                if prev is not None:
                    _write(prev, prev_t, todo[k], wanted, quality, info, stats)
                k += 1
            prev, prev_t = frame, t
            n += 1
            if k == len(todo):
                break
        else:                                         # end of stream: ffmpeg also writes the tick of the last frame
            while k < len(todo) and prev is not None and round(prev_t) >= todo[k]:
                _write(prev, prev_t, todo[k], wanted, quality, info, stats)
                k += 1
        info["decoded_frames"] = n
        info["beyond_end"] = todo[k:]
        stats["frames_not_decoded"] += len(todo) - k
    return info


def _write(frame, t: Fraction, second: int, wanted: dict, quality: int, info: dict, stats: Counter) -> None:
    _atomic_save(frame.to_image(), wanted[second], format="JPEG", quality=quality, subsampling=0)
    idx = round(t * FPS)
    if idx != FPS * second + 12:
        info["odd_frames_n"] = info.get("odd_frames_n", 0) + 1
        if len(info["odd_frames"]) < 20:
            info["odd_frames"][str(second)] = idx
    stats["frames_written"] += 1


def frame_content(path: Path) -> dict[str, float]:
    """Content measures of a cached frame at 1/4 resolution (JPEG draft decoding): mean luma (0-255), lit = fraction
    of pixels with max channel > 30, red / blue = fraction of lit pixels with R - B > 20 / B - R > 10, edge = mean
    absolute horizontal plus vertical difference of the grey central crop (middle half of each axis)."""
    with Image.open(path) as im:
        size = im.size
        im.draft("RGB", (im.width // 4, im.height // 4))
        rgb = im.convert("RGB")
    a = np.asarray(rgb, dtype=np.float32)
    grey = a @ np.array([0.299, 0.587, 0.114], np.float32)
    lit = a.max(axis=2) > 30
    n = max(int(lit.sum()), 1)
    h, w = grey.shape
    c = grey[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
    return {"luma": float(grey.mean()), "lit": float(lit.mean()),
            "red": float(((a[..., 0] - a[..., 2] > 20) & lit).sum() / n),
            "blue": float(((a[..., 2] - a[..., 0] > 10) & lit).sum() / n),
            "edge": float(np.abs(np.diff(c, axis=1)).mean() + np.abs(np.diff(c, axis=0)).mean()),
            "width": size[0], "height": size[1]}


def content_reject(m: dict, cfg: dict) -> str | None:
    """Reason a frame fails the label-independent content filter (adapter_args.content_filter), or None."""
    if not cfg:
        return None
    if m["luma"] < cfg["min_luma"]:
        return "near_black"
    if m["lit"] < cfg["min_lit"]:
        return "mostly_dark"
    if m["edge"] < cfg["min_edge"]:
        return "featureless"
    return None


CONTENT_KEYS = {"min_luma", "min_lit", "min_edge"}


# ---- per-video worker --------------------------------------------------------------------------------------------------
def process_video(job: dict) -> tuple[list[dict], dict]:
    """One video's picks -> ([kept frame], stats): frames come from the cache only (never decoded here)."""
    stats: Counter = Counter()
    out = []
    for s, native, extra in job["picks"]:
        p = frame_path(job["frames_dir"], job["video"], s)
        if not p.exists():
            stats["skip:frame_not_extracted"] += 1
            continue
        m = frame_content(p)
        why = content_reject(m, job["content_filter"])
        if why:
            stats[f"skip:{why}:{native}"] += 1
            continue
        out.append({"second": s, "image": str(p), "label": native, "size": [m["width"], m["height"]], **extra})
    return out, dict(stats)


def mp_context():
    """'fork' while this process runs one Python thread, else 'forkserver' (as in sar_rarp50.mp_context)."""
    return multiprocessing.get_context("fork" if threading.active_count() == 1 else "forkserver")


def _run(fn, jobs: list[dict], workers: int):
    """(job, fn(job)) in job order; at most 2 x workers jobs in flight, the rest cancelled on early exit."""
    if workers <= 1:
        for job in jobs:
            yield job, fn(job)
        return
    ex = ProcessPoolExecutor(max_workers=workers, mp_context=mp_context())
    try:
        it = iter(jobs)
        pending = deque((job, ex.submit(fn, job)) for job in itertools.islice(it, 2 * workers))
        while pending:
            job, fut = pending.popleft()
            res = fut.result()
            nxt = next(it, None)
            if nxt is not None:
                pending.append((nxt, ex.submit(fn, nxt)))
            yield job, res
    finally:
        ex.shutdown(wait=True, cancel_futures=True)


# ---- guards ------------------------------------------------------------------------------------------------------------
VIDEO_DIRS = ("multibypass01_corrected/BernBypass70/videos", "BernBypass70/videos", "StrasBypass70/videos")


def assert_only_train_on_disk(raw: Path, train) -> None:
    """Every video file or frame folder on disk belongs to a fold-0 training video (names only; nothing is opened)."""
    found = []
    for d in VIDEO_DIRS:
        if (raw / d).is_dir():
            found += [p.name.split(".")[0] for p in (raw / d).iterdir()]
    for sub in ("frames", "probes"):
        if (raw / "_derived" / sub).is_dir():
            found += [p.name for p in (raw / "_derived" / sub).iterdir() if p.is_dir()]
    bad = sorted(set(found) - set(train))
    if bad:
        raise AdapterError(f"not fold-0 training videos on disk: {bad[:10]} (they must never be written)")


# ---- entry point -------------------------------------------------------------------------------------------------------
def train_files(a: dict) -> dict:
    return (a.get("reference_files") if a.get("mode") == "adverse_event" else a.get("label_files")) or TRAIN_LABELS


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    mode = a.get("mode")
    if mode not in MODES:
        raise AdapterError(f"unknown mode {mode!r} ({' or '.join(MODES)})")
    assert_not_quarantined(ctx.raw)
    if not ctx.usable("train"):
        return
    train = read_train_labels(ctx.raw, train_files(a), int(a.get("videos_per_centre", VIDEOS_PER_CENTRE)),
                              a.get("exclude_videos") or ())
    assert_only_train_on_disk(ctx.raw, train)
    picks = plan_mode(ctx.entry, a, ctx.raw, train, ctx.stats)
    cfg = a.get("content_filter") or {}
    if cfg and set(cfg) != CONTENT_KEYS:
        raise AdapterError(f"content_filter needs {sorted(CONTENT_KEYS)}; got {sorted(cfg)}")
    frames_dir = str(ctx.raw / "_derived" / "frames")
    jobs = [{"video": v, "picks": picks[v], "frames_dir": frames_dir, "content_filter": cfg} for v in sorted(picks)]
    ctx.stats["frames_planned"] += sum(len(j["picks"]) for j in jobs)
    ns = a.get("holdout_namespace")
    workers = max(1, min(MAX_WORKERS, int(a.get("workers", MAX_WORKERS))))
    for job, (results, st) in _run(process_video, jobs, workers):
        ctx.stats.update(st)
        ctx.stats["videos"] += 1
        if not results:
            ctx.stats["videos_without_records"] += 1
        for r in results:
            rel = f"{video_member(job['video'])}#t{r['second']:05d}"
            rec = ctx.record(Path(r["image"]), rel, "train", labels=[r["label"]], size=r["size"])
            if mode == "adverse_event":
                rec["iae_severity"] = r["iae_severity"]
            if rec["group"] != job["video"]:
                raise AdapterError(f"group_from gave {rec['group']!r} for {rel!r}, expected {job['video']!r}")
            if ns:
                rec["split"] = Context({"id": ns}, ctx.raw, ctx.work, a).assign(rec["group"])
            yield rec


# ---- frame extraction (CLI) --------------------------------------------------------------------------------------------
def group_entries(entries: dict, group: str = "multibypass140") -> list[dict]:
    return [e for _, e in sorted(entries.items()) if (e.get("source") or {}).get("download_group") == group]


def frame_plan(entries: list[dict], raw: Path, stats: Counter) -> dict[str, set[int]]:
    """{video: seconds} = union of the seconds every entry of the group samples (each entry's own picks)."""
    plan: dict[str, set[int]] = defaultdict(set)
    for e in entries:
        a = e["adapter_args"]
        train = read_train_labels(raw, train_files(a), int(a.get("videos_per_centre", VIDEOS_PER_CENTRE)),
                                  a.get("exclude_videos") or ())
        for v, ps in plan_mode(e, a, raw, train, stats).items():
            plan[v].update(s for s, _, _ in ps)
    return plan


PROBE_OFFSETS = (-2, -1, 0, 1)              # probe seconds first + o and last - o: the timing check of frames.json


def extract_video(job: dict) -> dict:
    """Decode one training video's planned seconds, write <frames>/<video>/frames.json and, with delete, remove the
    mp4 once every planned second has a frame (at most max_beyond_end planned seconds may lie past the stream end) and
    the labelled seconds lie inside the stream (last labelled second < stream seconds + 1). Probe frames at the first and
    last labelled seconds and two seconds outside them (_derived/probes/<video>/) record the anonymisation boundary:
    flat out-of-body frames should lie outside the labelled range (timing check, measures in frames.json)."""
    stats: Counter = Counter()
    v, mp4 = job["video"], Path(job["mp4"])
    frames_dir = Path(job["frames_dir"])
    probes_dir = frames_dir.parent / "probes"
    a, b = job["label_first"], job["label_last"]
    wanted = {s: frame_path(frames_dir, v, s) for s in job["seconds"]}
    probe = {s: frame_path(probes_dir, v, s) for s in sorted({a + o for o in PROBE_OFFSETS} | {b - o for o in PROBE_OFFSETS})
             if s >= 0 and s not in wanted}
    t0 = time.time()
    info = decode_seconds(mp4, {**wanted, **probe}, job["quality"], job["threads"], stats)
    missing = sorted(s for s, p in wanted.items() if not p.exists())
    stream_s = info["frames_header"] / FPS if info.get("frames_header") else info.get("duration_s")
    rows_ok = stream_s is not None and b + 1 <= stream_s + 1
    complete = len(missing) <= job["max_beyond_end"] and set(missing) <= set(info.get("beyond_end") or []) and rows_ok
    measures = {}
    for s in sorted({a + o for o in PROBE_OFFSETS} | {b - o for o in PROBE_OFFSETS}):
        pth = wanted.get(s) or probe.get(s)
        if pth is not None and pth.exists():
            m = frame_content(pth)
            measures[str(s)] = {"in_labels": a <= s <= b, **{k: round(m[k], 3) for k in ("luma", "lit", "edge")}}
    meta = {"video": v, "member": video_member(v), "archive": video_archive(v), "frame_rule": FRAME_RULE,
            "stream": {k: info.get(k) for k in ("codec", "width", "height", "fps", "time_base", "frames_header",
                                                "duration_s", "decoded_frames")},
            "label_first": a, "label_last": b, "stream_seconds": stream_s, "labels_inside_stream": rows_ok,
            "planned": len(wanted), "missing": missing, "probes": measures,
            "odd_frames": info.get("odd_frames") or {}, "odd_frames_n": info.get("odd_frames_n", 0),
            "frames_written_now": stats["frames_written"],
            "plan_sha1": hashlib.sha1(json.dumps(sorted(wanted)).encode()).hexdigest(), "complete": complete,
            "seconds": round(time.time() - t0, 1), "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    old = frames_dir / v / "frames.json"
    if old.exists():
        prev = json.loads(old.read_text())
        meta["history"] = (prev.get("history") or []) + [{k: prev.get(k) for k in ("plan_sha1", "planned", "time")}]
    meta["video_deleted"] = False
    if job["delete"] and complete:
        mp4.unlink()
        meta["video_deleted"] = True
    (frames_dir / v).mkdir(parents=True, exist_ok=True)
    tmp = frames_dir / v / ".frames.json.tmp"
    tmp.write_text(json.dumps(meta, indent=1))
    os.replace(tmp, frames_dir / v / "frames.json")
    return meta


def _extract_or_error(job: dict) -> dict:
    """extract_video, with a failure reported instead of raised (the video is kept for review, the pass goes on)."""
    try:
        return extract_video(job)
    except Exception as e:                             # noqa: BLE001 - reported per video, never swallowed silently
        return {"video": job["video"], "error": f"{type(e).__name__}: {str(e)[:300]}"}


def extract(raw: Path, entries: list[dict], workers: int = 6, delete: bool = False, quality: int = 95,
            threads: int = 2, max_beyond_end: int = 2) -> dict:
    """Frame extraction for every fold-0 training video whose mp4 is on disk (see the module docstring)."""
    assert_not_quarantined(raw)
    stats: Counter = Counter()
    plan = frame_plan(entries, raw, stats)
    a0 = next(e["adapter_args"] for e in entries if e["adapter_args"].get("mode") in ("phase", "step"))
    excluded = {v for e in entries for v in e["adapter_args"].get("exclude_videos") or []}
    train = read_train_labels(raw, train_files(a0), int(a0.get("videos_per_centre", VIDEOS_PER_CENTRE)), excluded)
    assert_only_train_on_disk(raw, train)
    jobs = []
    for v in sorted(plan):
        mp4 = raw / video_member(v)
        if not mp4.exists():
            continue
        assert_not_quarantined(mp4)
        rows = train[v]
        jobs.append({"video": v, "mp4": str(mp4), "seconds": sorted(plan[v]), "frames_dir": str(raw / "_derived" / "frames"),
                     "quality": quality, "threads": threads, "delete": delete, "max_beyond_end": max_beyond_end,
                     "label_first": rows[0]["Original_frame_id"], "label_last": rows[-1]["Original_frame_id"]})
    log = raw / "_derived" / "frames" / "extract_log.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    done, failed = [], {}
    for job, meta in _run(_extract_or_error, jobs, max(1, min(MAX_WORKERS, workers))):
        if "error" in meta:
            failed[job["video"]] = meta["error"]
            print(json.dumps({"video": job["video"], "error": meta["error"]}), flush=True)
            continue
        with open(log, "a") as f:
            f.write(json.dumps({k: meta[k] for k in ("video", "planned", "missing", "frames_written_now", "complete",
                                                     "labels_inside_stream", "video_deleted", "seconds", "time")}) + "\n")
        done.append(meta)
        print(json.dumps({k: meta[k] for k in ("video", "planned", "frames_written_now", "missing", "complete",
                                               "video_deleted", "seconds")}), flush=True)
    return {"videos_planned": len(plan), "videos_on_disk": len(jobs), "frames_planned": sum(len(s) for s in plan.values()),
            "complete": sum(m["complete"] for m in done), "deleted": sum(m["video_deleted"] for m in done),
            "incomplete": [m["video"] for m in done if not m["complete"]], "failed": failed, "plan_stats": dict(stats)}


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m data_engine.adapters.custom.multibypass140",
                                 description="Frame extraction for the multibypass140 entries (module docstring)")
    ap.add_argument("action", choices=("extract", "plan"))
    ap.add_argument("--delete-videos", action="store_true", help="delete each mp4 once its planned frames are written")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--threads", type=int, default=2, help="PyAV decoder threads per worker")
    a = ap.parse_args(argv)
    from data_engine.download import raw_dir
    from data_engine.registry.ledger import load_entries
    entries = group_entries(load_entries())
    raw = raw_dir(entries[0])
    if a.action == "plan":
        stats: Counter = Counter()
        plan = frame_plan(entries, raw, stats)
        print(json.dumps({"videos": len(plan), "frames": sum(len(s) for s in plan.values()),
                          "per_video": {v: len(s) for v, s in sorted(plan.items())}, "stats": dict(stats)}, indent=1))
        return 0
    quality = {int(e["adapter_args"].get("jpeg_quality", 95)) for e in entries}
    if len(quality) != 1:
        raise AdapterError(f"the group's entries disagree on jpeg_quality: {sorted(quality)}")
    print(json.dumps(extract(raw, entries, a.workers, a.delete_videos, quality.pop(), a.threads), indent=1))
    return 0


if __name__ == "__main__":
    from data_engine.adapters.custom import multibypass140 as _module     # the importable copy, so workers can pickle jobs
    raise SystemExit(_module.main())
