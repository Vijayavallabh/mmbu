"""EndoVis 2017 Robotic Instrument Segmentation adapter (download_group endovis2017_ris): one module for the registry entries
endovis2017_ris_binary (adapter_args.mode 'binary'), endovis2017_ris_parts ('parts') and endovis2017_ris_types ('types').

Release (verified 2026-11-30; member review in fetch_config endovis2017_ris.extract): the organizers' training archives
instrument_1_4_training.zip and instrument_5_8_training.zip, extracted by data_engine.download --local into
<raw> = /home/prachh/work/mmbu/raw/endovis2017_ris. instrument_dataset_1.zip (the file behind the organizers' link
'instrument_1_training_FIXED.zip') holds sequence 1 with the same 1,351 file names, sizes and CRC-32 values as
instrument_1_4_training.zip, so the 1-4 archive already carries the organizers' correction of 2017-08-23 (the Maryland
Bipolar Forceps labels of frames 096-224 and the Left Prograsp Forceps labels of frames 000-095 rewritten as empty
images) and extracting the FIXED zip rewrote identical bytes. Layout:
  mappings.json                            {"Background": 0, "Shaft": 10, "Wrist": 20, "Claspers": 30, "Probe": 40}
  _downloads/instrument_type_mapping.json  {"Bipolar Forceps": 1, "Prograsp Forceps": 2, "Large Needle Driver": 3,
                                           "Vessel Sealer": 4, "Grasping Retractor": 5, "Monopolar Curved Scissors": 6,
                                           "Other": 7} (the Data page's type_mapping.json; a plain file, not extracted)
  instrument_dataset_<N>/  (N = 1-8, the official training sequences)
    camera_calibration.txt
    left_frames/frame000.png ... frame224.png      1920 x 1080 RGB; the camera image is the 1280 x 1024 window at
                                                   (320, 28), black outside it (grey <= 32 on all 1,800 frames)
    ground_truth/<instance folder>/frame000.png ... frame224.png
                                                   one label image per labelled object and frame, 1920 x 1080: 8-bit L,
                                                   except 449 of the 450 of sequence 7 (RGB, R = G = B but for 13 images
                                                   with 1-615 stray pixels). Robotic instruments hold the part values
                                                   10 shaft, 20 wrist, 30 claspers (Monopolar Curved Scissors: 10 and 30
                                                   only); the 'Other' folders hold 40. Sequence 7 also has anti-aliasing-
                                                   like values (1-15, 17-19, 21, 29, 31-123) on a few hundred pixels.
    right_frames/ (unlabelled right eye) were never extracted.
adapter_args.expected_folders lists every sequence's instance folders and folder_types maps the 18 folder names to the
type natives (the two bipolar models, folder 'Maryland_Bipolar_Forceps_labels' included, are 'Bipolar Forceps' as the
organizers merged them); an unknown or missing folder raises (layout drift). The two mapping files are checked against
adapter_args.part_values and type_values. The 187 label images with polygon pixels outside the camera window lose them to
the crop, as in the official evaluation.

Splits: the release holds only training material (report: 'We provided the first 225 frames of 8 sequences as training
data and kept the last 75 frames of those 8 sequences as test data. 2 of the full 300 frame sequences were kept as test
sequences'). A sequence above max_sequence (8) or a frame above max_frame (224) would be test material: ctx.usable()
rejects it from its name before any of its files is opened (fetch_config never extracts such names either).

Labels: each instance label image is cropped to the camera window; a pixel within value_tolerance (1) of a labelled value
takes that value, every other non-zero pixel becomes 0 (stats odd_value_px, non_grey_px), and 8-connected fragments under
speck_px pixels are removed (stats speck_px_removed; this clears the stray-pixel images of sequence 7, e.g. frame 177 of
Left_Bipolar_Forceps and frame 223 of Right_Vessel_Sealer with no instrument in view). An instance is present when it has
pixels left; its area and tight box are measured on its own mask.
  binary   map 1 = union of the robotic instances ('Other' is background in the binary task: Submission page). Boxes:
           one per robotic instance with >= min_area pixels. count = robotic instances present, None when any present
           instance has fewer than min_area pixels (a sliver whose count is ambiguous); detection_ok is False then too,
           because its box is missing (build_shards keeps such frames for grounded_box only).
  parts    map 10 / 20 / 30 = shaft / wrist / claspers of the robotic instances; a pixel where two instances give
           different parts is set to 0 (stats conflict_px: instruments crossing; the report documents no depth order).
           Boxes: 8-connected components of one part value with >= min_area pixels that make up >= box_min_purity of the
           labelled pixels inside their box (a wrist box is otherwise dominated by the shaft and claspers around it).
  types    map = type id (type_values) of every kept instance, 'Other' (7) included; a pixel where kept instances of
           different types overlap is set to 0. 'Other' is kept only on frames whose number is a multiple of
           other_stride (registry note: the miscellaneous category is a weak answer, weight it low); on the other frames
           it is background: its pixels are 0, it has no box and it does not void the instrument pixels it overlaps.
           Boxes: one per kept instance with >= min_area pixels; detection_ok as in binary.
  In parts and types a class with fewer than min_area pixels in the frame is set to 0 in the map and not listed.
Frames without a listed class and without a box are skipped (skip:no_instrument). A frame whose file bytes repeat an
earlier frame of the release is skipped (skip:duplicate_frame): sequence 6 frame 001 is a byte copy of frame 000 (labels
identical too).

Annotation gaps (2026-12-01; numeric checks only, tier C images are never viewed): some instance label images are empty,
or hold a small part of the object, on frames between frames that label it. Sequence 8's static retractor
(Right_Grasping_Retractor_labels) is empty on 18 frames (035, 069, 072, 077, 080, 083, 086, 089, 091, 094, 097, 107, 112,
116, 119, 124, 127, 131) while both neighbours hold a 90,631- or 91,532-px label of the same area (identical masks on
both sides for 17 of the 18), and sequence 5's Vessel_Sealer_labels is empty on frame 213 between 202,312- and
118,985-px labels. Such a frame gets a count one too low, a detection box set without the object (detection_ok True)
and maps without it, so gap_flags() / annotation_gaps() check every robotic instance of every sequence ('Other' is
background in binary and parts, and its absence removes no robotic label in types) and the frame is skipped in all
three modes:
  gap      (skip:annotation_gap) the instance has no label pixel on a run of <= gap_max_run (3) frames and label pixels
           on the frames on both sides of the run (bracketed absences of robotic instances over the release: 49 runs of 1
           frame, 8 of 2, 6 of 3, 1 of 4, 6 of 5, 10 of 7-110);
  partial  (skip:annotation_partial) its area on frame f is below partial_max_ratio (0.5) x the smaller of its areas on
           f - 1 and f + 1, while its boxes on f - 1 and f + 1 overlap (IoU >= partial_min_box_iou, 0.5).
The frames found are listed in adapter_args annotation_gaps / annotation_partial and compared on every run (a difference
raises). Independent colour check (first run: scratch build_endovis2017_r/scripts/colour_final.py): per sequence,
P(robotic instrument | RGB colour bin) from the sequence's own labelled pixels; a frame's unlabelled instrument-like mass
(sum of P over the pixels no label covers) above the median of its kept neighbours (+-6 frames), divided by the mass the
missing instance carries on its labelled neighbours, is 0.93-1.07 on all 18 sequence 8 frames and 0.96 on sequence 5
frame 213 (the object is there, unlabelled) and 1.13 / 0.87 on the partial labels of sequence 8 frames 145
(Monopolar_Curved_Scissors_labels 4,824 px between 139,040 and 127,669) and 185 (Bipolar_Forceps_labels 21,133 px between
two identical 84,956-px labels); 31 of the 76 frames the two rules remove score >= 0.5, the others look like instruments
that really left the view (skipping them costs little: consecutive frames are near duplicates).
adapter_args.skip_frames (skip:listed_frame; a listed frame that is not on disk raises) is the list of
data_engine/adapters/custom/endovis2017_colour.py (second rule, 2026-12-01, its window shifted at the sequence edges since
the re-verification that day; '--check' recomputes it from the release and compares): on the 1,701 frames the rules
above leave, the unlabelled instrument-like mass minus the median of the 40 frames nearest the frame, divided by the
sequence's typical instrument mass, has median -0.01, p95 0.58 and p99 1.43, and the 54 frames at >= 0.9 are listed.
The first list (24 frames, all kept in the second) compared each frame with its +-6 kept neighbours, so a run of frames
carrying the same unlabelled object raised its own baseline: sequence 4 frames 009-014 stayed while frame 015 was
listed. As merged, the second rule cut its 40-frame window at the sequence edges, where a run near an edge could still
raise its own baseline; the shifted window adds sequence 7 frames 000-003 and 006 to the 49 frames listed before. The 19
frames where the labels show an unlabelled instrument (sequence 8's retractor gaps, sequence 5 frame 213) score
0.96-2.27 under the second rule, so 0.9 lists every one of them. Listed frames may hold non-robotic objects, glare or
diffuse instrument-like colour rather than an unlabelled robotic instrument (sequence 4 frames 009-015: the region is
more saturated than any labelled instrument of the sequence; sequence 7 frames 000-011: no unlabelled instrument-coloured
component above 82 blocks; registry notes of endovis2017_ris_binary); the rule does not try to tell them apart, the same
rule holds for every sequence, and skipping a near-duplicate frame costs little.

Sequence 1 (the 'FIXED' question, checked 2026-11-30; the overlays and crops named here were viewed by earlier
sessions, before the 2026-12-01 rule that tier-C images are checked numerically only): overlays of its binary, part and
type labels on frames spread over all 225 frames line up with the instruments as well as those of sequences 2-8; the
labels peak at the frame they belong to (greyness contrast inside versus around each mask, measured on frames
f-3 ... f+3: peak at f for 74-87% of its
instances, 26-96% for the instances of sequences 2-8, lower for instruments that hardly move); the left instrument is a
Maryland bipolar forceps (amber insulation ring, thin curved jaws) in frames 000-075 and a Prograsp forceps (long
fenestrated jaws) in 096-224, as labelled, with no left instrument in view in 076-095 (the report likewise describes test
frame 278 of dataset 1 as holding '2 Prograsp Forceps instruments and a drop in ultrasound probe'); and no object is
labelled twice: the 225 label images dated 2017-08-23 are all zero (Left_Prograsp_Forceps_labels 000-095,
Maryland_Bipolar_Forceps_labels 096-224) and no frame has both left-instrument folders non-empty. The corrected labels are
therefore already in both archives, and sequence 1 is used (adapter_args.exclude_sequences stays empty; listing 1 there
would drop it). Re-checked 2026-12-01 by a second method: the Sobel gradient of each frame (half resolution) sampled on
the inner contour of its robotic-instrument union mask peaks at zero shift (mean map over the 225 frames, +-12 px
searched; sequences 2-8 peak within 2 px), and sampled on frames f-3 ... f+3 it peaks at f for 192 of the 210 frames whose
instruments move (66-93% in sequences 2-8; the neighbours score 0.61 of frame f on average, symmetric, so no time offset);
instrument_dataset_1.zip repeats all 1,351 member names, sizes, CRC-32 values and dates of sequence 1 in
instrument_1_4_training.zip, whose only members dated 2017-08-23 are those 225 all-zero 2,090-byte images; zoomed crops
show the amber-insulated wrist and curved jaws of the Maryland bipolar forceps in 000-075 and the bare-metal fenestrated
jaws of the Prograsp forceps in 096-224 (as the bipolar instruments of sequences 5, 7 and 8 and the Prograsp of sequence 2
look); and the 24 frames with neither left folder labelled (056, 076-095, 123, 124, 127) show no left instrument.

Groups: the recording session of the sequence (endovis2017_common.session_group: one stereo calibration), shared with
endovis2017_kbd: RIS 1-2 with KBD 1-2; RIS 3, 5 and 8; RIS 4 with KBD 5, 14 and 15; RIS 6 and RIS 7 alone. No frame of
the RIS release is a copy or near-copy of a frame of the KBD release or of another RIS sequence (1023-bit long DCT hash
of data_engine.decontam.hashing on the camera window of all 1,800 + 1,500 left frames: no cross-sequence pair within
0.25 normalized Hamming distance, the closest at 0.40, while copies score <= 0.24 and consecutive frames of one sequence
are 0.35 apart at the median; the only exact pixel copy is sequence 6 frame 001 = frame 000). adapter_args.holdout_frac
is 0 (five sessions; holdout policy for small and overlap-prone sets), so every record is train and no holdout exists
to straddle.

Derived files (shared by the three entries): the camera window of each used frame as JPEG q<jpeg_quality> 4:4:4 under
<raw>/_derived/frames_q<jpeg_quality>/instrument_dataset_<N>/frameNNN.jpg, and each mode's label map (8-bit PNG) under
<raw>/_derived/<mode>_<settings hash>/instrument_dataset_<N>/frameNNN.png, written by atomic rename. Frames run in a
process pool of adapter_args.workers (at most 6: the node is shared); records come in sequence and frame order.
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

MODES = ("binary", "parts", "types")
SEQ_RE = re.compile(r"^instrument_dataset_(?P<n>\d+)$")
EIGHT = np.ones((3, 3), dtype=bool)
PART_VALUES = (10, 20, 30)               # robotic instrument parts in the label images (mappings.json)
OTHER_VALUE = 40                         # 'Probe' in mappings.json: the value of the 'Other' label images
CODE_VERSION = 2                         # bump when the label logic changes (derived map folders are keyed by it); 2: a
                                         # dropped 'Other' no longer voids instrument pixels it overlaps (types)


# ---- small helpers -----------------------------------------------------------------------------------------------------
def parse_sequence(name: str) -> int | None:
    m = SEQ_RE.match(name)
    return int(m.group("n")) if m else None


def item_split(seq: int, frame: int | None, max_sequence: int, max_frame: int) -> str:
    """Official split from the names alone: training = frames 000-max_frame of sequences 1-max_sequence."""
    if 1 <= seq <= max_sequence and (frame is None or 0 <= frame <= max_frame):
        return "train"
    return "test"


def snap(g: np.ndarray, values, tol: int) -> np.ndarray:
    """uint8 map: pixels within tol of a value in `values` take it, all others 0."""
    out = np.zeros(g.shape, np.uint8)
    for v in values:
        out[np.abs(g - int(v)) <= tol] = int(v)
    return out


def remove_specks(m: np.ndarray, speck_px: int) -> tuple[np.ndarray, int]:
    """Zero the 8-connected non-zero fragments of m with fewer than speck_px pixels; (map, pixels removed)."""
    if speck_px <= 1 or not m.any():
        return m, 0
    lab, n = ndimage.label(m > 0, structure=EIGHT)
    sizes = np.bincount(lab.ravel())
    small = np.nonzero(sizes[1:] < speck_px)[0] + 1
    if len(small) == 0:
        return m, 0
    drop = np.isin(lab, small)
    out = m.copy()
    out[drop] = 0
    return out, int(drop.sum())


def tight_box(m: np.ndarray) -> list[float] | None:
    ys = np.nonzero(m.any(axis=1))[0]
    xs = np.nonzero(m.any(axis=0))[0]
    if len(ys) == 0:
        return None
    return [float(xs[0]), float(ys[0]), float(xs[-1] - xs[0] + 1), float(ys[-1] - ys[0] + 1)]


def merge_instances(maps: list[np.ndarray]) -> tuple[np.ndarray, int]:
    """Overlay instance maps (0 = none); a pixel that two instances give different non-zero values becomes 0.
    Returns (merged map, conflicting pixels)."""
    if not maps:
        return np.zeros((CROP_SIZE[1], CROP_SIZE[0]), np.uint8), 0
    acc = np.zeros(maps[0].shape, np.uint8)
    conflict = np.zeros(maps[0].shape, bool)
    for m in maps:
        on = m > 0
        conflict |= on & (acc > 0) & (acc != m)
        free = on & (acc == 0)
        acc[free] = m[free]
    acc[conflict] = 0
    return acc, int(conflict.sum())


def part_boxes(pm: np.ndarray, value: int, min_area: int, min_purity: float) -> tuple[list[list[float]], Counter]:
    """Boxes of the 8-connected components of pm == value with >= min_area pixels whose value holds >= min_purity of the
    labelled (non-zero) pixels inside the box, largest first."""
    st = Counter()
    lab, n = ndimage.label(pm == value, structure=EIGHT)
    found = []
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None:
            continue
        area = int((lab[sl] == i).sum())
        if area < min_area:
            st["part_component_below_min_area"] += 1
            continue
        window = pm[sl]
        labelled = int((window > 0).sum())
        if labelled and int((window == value).sum()) / labelled < min_purity:
            st["part_box_impure"] += 1
            continue
        ys, xs = sl
        found.append((area, [float(xs.start), float(ys.start), float(xs.stop - xs.start), float(ys.stop - ys.start)]))
    found.sort(key=lambda t: (-t[0], t[1][1], t[1][0]))
    return [b for _, b in found], st


def settings_hash(mode: str, s: dict) -> str:
    return hashlib.sha1(json.dumps({"mode": mode, "code": CODE_VERSION, **s}, sort_keys=True).encode()).hexdigest()[:8]


def box_iou(a: list[float], b: list[float]) -> float:
    """IoU of two [x, y, w, h] boxes."""
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def annotation_gaps(inst: dict[str, dict[int, tuple[int, list[float] | None]]], max_run: int, partial_ratio: float,
                    partial_iou: float) -> dict[str, dict[str, list[int]]]:
    """Frames of one sequence whose label set misses an object the neighbouring frames label (source annotation gaps).
    inst: {folder: {frame: (area, box)}} of the robotic instances, area and tight box after the label cleaning (box None
    when the area is 0). Two rules, per instance:
      gap      the instance has no label pixel on frames s..e (e - s + 1 <= max_run) and has label pixels on s - 1 and
               e + 1 (an object labelled on both sides of a short run is taken to be in view, unlabelled, on the run);
      partial  the instance is labelled on f - 1, f and f + 1, its area on f is below partial_ratio x the smaller
               neighbour area, and the neighbour boxes overlap (IoU >= partial_iou: the object stays in place).
    A frame number missing from inst (not on disk) ends a run and brackets nothing. max_run 0 / partial_ratio 0 switch a
    rule off. Returns {"gap": {folder: [frames]}, "partial": {folder: [frames]}} (folders without a flag left out)."""
    out: dict[str, dict[str, list[int]]] = {"gap": {}, "partial": {}}
    for folder in sorted(inst):
        fr = inst[folder]
        if not fr:
            continue
        lo, hi = min(fr), max(fr)
        on = {f: fr[f][0] > 0 for f in fr}
        f = lo
        while f <= hi:
            if f not in fr or on[f]:
                f += 1
                continue
            s = f
            while f <= hi and f in fr and not on[f]:
                f += 1
            e = f - 1
            if e - s + 1 <= max_run and on.get(s - 1) and on.get(e + 1):
                out["gap"].setdefault(folder, []).extend(range(s, e + 1))
        if partial_ratio > 0:
            for f in sorted(fr):
                if not (on[f] and on.get(f - 1) and on.get(f + 1)):
                    continue
                a0, a1, a2 = fr[f - 1][0], fr[f][0], fr[f + 1][0]
                if a1 < partial_ratio * min(a0, a2) and box_iou(fr[f - 1][1], fr[f + 1][1]) >= partial_iou:
                    out["partial"].setdefault(folder, []).append(f)
    return out


def _gap_map(m) -> dict[int, dict[str, list[int]]]:
    """adapter_args.annotation_gaps / annotation_partial ({seq: {folder: [frames]}}) in a comparable form."""
    return {int(s): {str(k): sorted(int(f) for f in v) for k, v in (d or {}).items() if v}
            for s, d in (m or {}).items() if d and any(d.values())}


# ---- per-frame worker --------------------------------------------------------------------------------------------------
def process_frame(job: dict) -> dict:
    """Read one frame and its instance label images, write the derived frame and the mode's label map, and return the
    record fields and stats."""
    st = Counter()
    rgb, md5 = load_frame_window(Path(job["frame_path"]))
    write_frame_jpeg(rgb, Path(job["frame_dst"]), job["jpeg_quality"])
    tol, speck, min_area, mode = job["tol"], job["speck_px"], job["min_area"], job["mode"]
    insts = []
    for folder, tname, tid, path in job["instances"]:
        g, nongrey = read_gray_window(Path(path))
        st["non_grey_px"] += nongrey
        is_other = tname == "Other"
        vals = (OTHER_VALUE,) if is_other else PART_VALUES
        m = snap(g, vals, tol)
        odd = int(((g != 0) & (m == 0)).sum())
        st["odd_value_px"] += odd
        m, removed = remove_specks(m, speck)
        st["speck_px_removed"] += removed
        area = int((m > 0).sum())
        insts.append({"folder": folder, "type": tname, "tid": tid, "other": is_other, "map": m, "area": area})
    present = [i for i in insts if i["area"] > 0]
    out = {"seq": job["seq"], "frame": job["frame"], "md5": md5, "frame_dst": job["frame_dst"]}
    boxes, box_labels, classes = [], [], {}
    detection_ok, count = True, None
    if mode == "binary":
        robots = [i for i in present if not i["other"]]
        lm = np.zeros((CROP_SIZE[1], CROP_SIZE[0]), np.uint8)
        for i in robots:
            lm[i["map"] > 0] = 1
        area = int(lm.sum())
        if area >= min_area:
            classes[1] = area
        slivers = [i for i in robots if i["area"] < min_area]
        for i in robots:
            if i["area"] >= min_area:
                boxes.append(tight_box(i["map"] > 0))
                box_labels.append(job["label_binary"])
        detection_ok = not slivers
        count = len(robots) if robots and not slivers else None
        st["sliver_instances"] += len(slivers)
    elif mode == "parts":
        lm, conflict = merge_instances([i["map"] for i in present if not i["other"]])
        st["conflict_px"] += conflict
        for v in PART_VALUES:
            a = int((lm == v).sum())
            if a >= min_area:
                classes[v] = a
            elif a:
                lm[lm == v] = 0
                st["part_class_below_min_area"] += 1
        for v in sorted(classes):
            bs, s2 = part_boxes(lm, v, min_area, job["box_min_purity"])
            st.update(s2)
            boxes += bs
            box_labels += [job["part_labels"][v]] * len(bs)
        detection_ok = False                  # parts have no detection task (components are not instances)
    else:                                     # types
        keep_other = job["frame"] % job["other_stride"] == 0
        kept = [i for i in present if keep_other or not i["other"]]
        st["other_dropped_by_stride"] += len(present) - len(kept)
        tmaps = []
        for i in kept:                        # a dropped 'Other' is background: it takes no pixel from an instrument
            tm = np.zeros(i["map"].shape, np.uint8)
            tm[i["map"] > 0] = i["tid"]
            tmaps.append(tm)
        lm, conflict = merge_instances(tmaps)
        st["conflict_px"] += conflict
        for tid in sorted(set(int(v) for v in np.unique(lm)) - {0}):
            a = int((lm == tid).sum())
            if a >= min_area:
                classes[tid] = a
            else:
                lm[lm == tid] = 0
                st["type_class_below_min_area"] += 1
        slivers = [i for i in kept if i["area"] < min_area]
        for i in kept:
            if i["area"] >= min_area:
                boxes.append(tight_box(i["map"] > 0))
                box_labels.append(i["type"])
        detection_ok = not slivers
        st["sliver_instances"] += len(slivers)
    out.update(classes=classes, boxes=boxes, box_labels=box_labels, count=count, detection_ok=detection_ok,
               instances=[(i["folder"], i["area"]) for i in present], stats=dict(st),
               robotic=[(i["folder"], i["area"], tight_box(i["map"] > 0)) for i in insts if not i["other"]])
    if classes or boxes:
        write_map(lm, Path(job["map_dst"]))
        out["map"] = job["map_dst"]
    return out


# ---- release checks --------------------------------------------------------------------------------------------------
def check_mappings(raw: Path, a: dict, mode: str) -> tuple[dict[int, str], dict[int, str]]:
    """(part value -> native, type id -> native) from adapter_args, checked against the release's two mapping files
    (part_values is needed in mode 'parts' only; type_values in every mode, because folder_types names the types)."""
    parts = {int(k): v for k, v in (a.get("part_values") or {}).items()}
    types = {int(k): v for k, v in (a.get("type_values") or {}).items()}
    pm = json.loads((raw / "mappings.json").read_text())
    if pm != {"Background": 0, "Shaft": 10, "Wrist": 20, "Claspers": 30, "Probe": OTHER_VALUE}:
        raise AdapterError(f"mappings.json {pm} differs from the verified part values")
    if mode == "parts" and sorted(parts) != list(PART_VALUES):
        raise AdapterError(f"part_values must map {PART_VALUES}, got {sorted(parts)}")
    tm_path = raw / a.get("type_mapping", "_downloads/instrument_type_mapping.json")
    tm = {int(v): k for k, v in json.loads(tm_path.read_text()).items()}
    if tm != types:
        raise AdapterError(f"{tm_path.name} {tm} differs from adapter_args.type_values {types}")
    return parts, types


def sequence_instances(seq_dir: Path, seq: int, a: dict, types: dict[int, str]) -> list[tuple[str, str, int]]:
    """[(folder, type native, type id)] of one sequence, checked against expected_folders and folder_types."""
    ftypes = a.get("folder_types") or {}
    expected = sorted((a.get("expected_folders") or {}).get(seq) or (a.get("expected_folders") or {}).get(str(seq)) or [])
    gt = seq_dir / "ground_truth"
    found = sorted(p.name for p in gt.iterdir() if p.is_dir()) if gt.is_dir() else []
    if found != expected:
        raise AdapterError(f"{seq_dir.name}: instance folders {found} differ from expected_folders {expected}")
    tid = {v: k for k, v in types.items()}
    out = []
    for f in found:
        if f not in ftypes or ftypes[f] not in tid:
            raise AdapterError(f"{seq_dir.name}/ground_truth/{f}: no folder_types entry naming a type_values native")
        out.append((f, ftypes[f], tid[ftypes[f]]))
    return out


GAP_KEYS = (("gap", "annotation_gaps"), ("partial", "annotation_partial"))


def gap_flags(results: list[dict], a: dict, seqs: set[int]) -> dict[tuple[int, int], str]:
    """{(sequence, frame): 'gap' | 'partial'} by annotation_gaps() over the robotic instances of every processed frame
    (adapter_args gap_max_run, partial_max_ratio, partial_min_box_iou). When adapter_args lists the expected frames
    (annotation_gaps, annotation_partial: {seq: {folder: [frames]}}), the frames found must equal them for the processed
    sequences: a difference raises (release or rule changed). A frame flagged by both rules counts as 'gap'."""
    max_run = int(a.get("gap_max_run", 3))
    ratio, iou = float(a.get("partial_max_ratio", 0.5)), float(a.get("partial_min_box_iou", 0.5))
    if max_run < 0 or not 0 <= ratio < 1 or not 0 < iou <= 1:
        raise AdapterError(f"gap_max_run {max_run} / partial_max_ratio {ratio} / partial_min_box_iou {iou} out of range")
    per: dict[int, dict[str, dict[int, tuple]]] = {}
    for r in results:
        for folder, area, box in r["robotic"]:
            per.setdefault(r["seq"], {}).setdefault(folder, {})[r["frame"]] = (area, box)
    found: dict[str, dict[int, dict[str, list[int]]]] = {"gap": {}, "partial": {}}
    for seq in sorted(per):
        g = annotation_gaps(per[seq], max_run, ratio, iou)
        for kind in found:
            if g[kind]:
                found[kind][seq] = g[kind]
    for kind, key in GAP_KEYS:
        if a.get(key) is None:
            continue
        want = {s: v for s, v in _gap_map(a[key]).items() if s in seqs}
        got = _gap_map(found[kind])
        if got != want:
            diff = {s: (got.get(s), want.get(s)) for s in sorted(set(got) | set(want)) if got.get(s) != want.get(s)}
            raise AdapterError(f"{key}: frames found differ from adapter_args (seq: (found, listed)) {diff}")
    flags: dict[tuple[int, int], str] = {}
    for kind in ("partial", "gap"):
        for seq, d in found[kind].items():
            for frames in d.values():
                for f in frames:
                    flags[(seq, f)] = kind
    return flags


# ---- adapter --------------------------------------------------------------------------------------------------------------
def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    mode = a.get("mode")
    if mode not in MODES:
        raise AdapterError(f"unknown mode {mode!r} ({' / '.join(MODES)})")
    assert_not_quarantined(ctx.raw)
    crop_box(a)
    max_seq, max_frame = int(a.get("max_sequence", 8)), int(a.get("max_frame", 224))
    exclude = {int(s) for s in a.get("exclude_sequences") or []}
    parts, types = check_mappings(ctx.raw, a, mode)
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    if mode == "binary":
        mask_values = {"1": a["binary_label"]}
    elif mode == "parts":
        mask_values = {str(k): v for k, v in parts.items()}
    else:
        mask_values = {str(k): v for k, v in types.items()}
    unknown = set(mask_values.values()) - natives
    if unknown:
        raise AdapterError(f"labels {sorted(unknown)} are not registry natives of {ctx.entry['id']}")
    s = {"tol": int(a.get("value_tolerance", 1)), "speck_px": int(a.get("speck_px", 64)),
         "min_area": int(a.get("min_area", 1000))}
    if mode == "parts":
        s["box_min_purity"] = float(a.get("box_min_purity", 0.5))
    if mode == "types":
        s["other_stride"] = int(a.get("other_stride", 1))
        if s["other_stride"] < 1:
            raise AdapterError("other_stride must be >= 1")
    quality = int(a.get("jpeg_quality", 95))
    derived = ctx.raw / a.get("derived_dir", "_derived")
    frames_dir = derived / f"frames_q{quality}"
    maps_dir = derived / f"{mode}_{settings_hash(mode, s)}"
    jobs, groups = [], {}
    for d in sorted((p for p in ctx.raw.iterdir() if p.is_dir() and p.name.startswith("instrument_dataset")),
                    key=lambda p: (parse_sequence(p.name) is None, parse_sequence(p.name) or 0, p.name)):
        seq = parse_sequence(d.name)
        if seq is None:
            ctx.stats[f"skip:unexpected_folder:{d.name}"] += 1
            continue
        if not ctx.usable(item_split(seq, None, max_seq, max_frame)):   # a test sequence: nothing in it is opened
            continue
        if seq in exclude:
            ctx.stats[f"skip:excluded_sequence:{seq}"] += 1
            continue
        assert_not_quarantined(d)
        if d.resolve().parent != ctx.raw.resolve():
            raise AdapterError(f"{d} resolves outside {ctx.raw}")
        groups[seq] = session_group(a.get("sessions"), "ris", seq, d)
        insts = sequence_instances(d, seq, a, types)
        if mode in ("binary", "parts"):
            insts = [t for t in insts if t[1] != "Other"]      # 'Other' is background in these tasks: never read
        for fp in sorted((d / "left_frames").glob("*.png")):
            f = frame_number(fp.name)
            if f is None:
                ctx.stats["skip:unexpected_frame_name"] += 1
                continue
            if not ctx.usable(item_split(seq, f, max_seq, max_frame)):  # a test-portion frame: never opened
                continue
            paths = []
            for folder, tname, tid in insts:
                lp = d / "ground_truth" / folder / fp.name
                if not lp.is_file():
                    raise AdapterError(f"{lp} is missing (layout drift)")
                paths.append((folder, tname, tid, str(lp)))
            jobs.append({**s, "mode": mode, "seq": seq, "frame": f, "frame_path": str(fp), "instances": paths,
                         "frame_dst": str(frames_dir / d.name / f"frame{f:03d}.jpg"),
                         "map_dst": str(maps_dir / d.name / f"frame{f:03d}.png"), "jpeg_quality": quality,
                         "label_binary": a.get("binary_label"), "part_labels": parts})
    results = list(run_pool(process_frame, jobs, int(a.get("workers", MAX_WORKERS))))
    flags = gap_flags(results, a, set(groups))
    listed = {(int(s), int(f)) for s, fs in (a.get("skip_frames") or {}).items() for f in fs or []}
    done = {(r["seq"], r["frame"]) for r in results}
    missing = sorted(k for k in listed if k[0] in groups and k not in done)
    if missing:
        raise AdapterError(f"skip_frames {missing} are not frames of the release on disk (layout drift)")
    seen: dict[str, str] = {}
    for r in results:
        ctx.stats.update(r["stats"])
        ctx.stats["frames"] += 1
        rel = f"instrument_dataset_{r['seq']}/left_frames/frame{r['frame']:03d}.png"
        if r["md5"] in seen:
            ctx.stats["skip:duplicate_frame"] += 1
            continue
        seen[r["md5"]] = rel
        if not r["classes"] and not r["boxes"]:
            ctx.stats["skip:no_instrument"] += 1
            continue
        kind = flags.get((r["seq"], r["frame"]))
        if kind:                                  # an instrument the neighbouring frames label is missing here
            ctx.stats[f"skip:annotation_{kind}"] += 1
            continue
        if (r["seq"], r["frame"]) in listed:      # adapter_args.skip_frames (colour check of 2026-12-01)
            ctx.stats["skip:listed_frame"] += 1
            continue
        labels_present = sorted(mask_values[str(k)] for k in r["classes"])     # sorted names (compact --verify compares so)
        rec = ctx.record(Path(r["frame_dst"]), rel, "train", group_override=groups[r["seq"]],
                         labels=[], boxes=r["boxes"], box_labels=r["box_labels"],
                         mask=r.get("map") if labels_present else None,
                         mask_values={str(k): mask_values[str(k)] for k in sorted(r["classes"])} if labels_present else None,
                         mask_labels=labels_present, count=r["count"], size=list(CROP_SIZE),
                         detection_ok=bool(r["detection_ok"]) and bool(r["boxes"]),
                         sequence=r["seq"], frame=r["frame"])
        yield rec
