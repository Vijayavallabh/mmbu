"""M&Ms adapter (registry entries mnms_structures and mnms_pathology; download_group mnms). One module serves both, and
adapter_args.mode selects the label space: 'structures' (LV / MYO / RV label maps on short-axis slices of the ED and ES
frames) or 'pathology' (the study-level diagnosis of the information CSV on mid-ventricular slices, for ungrounded
classification).

Layout (verified 2026-11-28; placed by the coordinator's guarded MEGA fetch with per-file MAC checks, download_log.jsonl):
  <raw>/OpenDataset/211230_M&Ms_Dataset_information_diagnosis_opendataset.csv
        columns '' (row number), External code, VendorName, Vendor, Centre, ED, ES, Age, Pathology, Sex, Height, Weight.
        The file also covers subjects outside Training/Labeled (validation and test): a row is kept only when its
        External code names a Training/Labeled folder, decided on that field alone, and the row of any other subject is
        dropped before any other field is looked at (never parsed further, stored or written).
  <raw>/OpenDataset/Training/Labeled/<code>/<code>_sa.nii.gz      4D short-axis cine (x, y, z, t), float32, 18-30 frames
  <raw>/OpenDataset/Training/Labeled/<code>/<code>_sa_gt.nii.gz   4D label map on the same grid (shape, zooms, affine)
  150 subject folders named by their 6-character External code (75 vendor A Siemens centre 1, 50 + 25 vendor B Philips
  centres 2 + 3). Training/Unlabeled, Validation and Testing were never fetched (organizer ruling 2026-10-19: official
  validation and testing are evaluation only). The adapter accepts exactly this layout: any other entry of OpenDataset/,
  Training/ or Labeled/ (e.g. a Validation/ or Testing/ folder), a subject folder holding other files, or a subject count
  other than adapter_args.expected_subjects raises before an image is opened. Every subject is official 'train',
  decided (ctx.usable) before anything is listed.

Frames: the CSV ED and ES columns are 0-based indices into the t axis. On all 150 label maps the frames holding labels are
exactly {ED, ES} (any other set raises) and the LV cavity is larger at ED than at ES (150/150; RV 149/150).
Labels: 144 maps are float32 {0, 1, 2, 3}; 6 are uint8 0/85/170/255 with scl_slope 1/85, which nibabel decodes to values
within 1e-7 of {0, 1, 2, 3}: values are rounded, and a deviation over 1e-3 or a value outside mask_values raises. The value
meaning of the data page (1 LV, 2 MYO, 3 RV) holds on the maps: at ED, 196,334 of 197,048 in-plane neighbour pairs of
label 1 with another value are label 2 (the cavity sits inside the myocardium), label 3 borders background and label 2,
and labels 1 and 3 (blood pools) are brighter than label 2 on the cine image in 150/150 subjects.

Geometry and display: slice z of frame t is shown as data[:, :, z, t].T (rows = array axis 1), the display of the ACDC
and EMIDEC adapters. The headers carry real oblique orientations (aff2axcodes LIP 70, PIR 53, PIL 15, LPS 12); the slice
axis is the acquisition axis and is never resampled (5-10 mm slices). For all 150 subjects the cross product of the
in-plane axis directions points toward the heart base (taking the base-to-apex direction as patient left, anterior and
inferior), so every slice is seen from the apex and none is mirrored: the RV centroid lies left of the LV centroid on
every mid-ventricular ED slice of 149 of 150 subjects (B0I2Z0: RV above the LV). The in-plane rotation follows the scan
planning (the projected anterior-superior direction lies at 60-150 degrees, median 139, counter-clockwise from the
image x axis) and is not changed. In-plane pixels are square in all 150 (0.98-1.63 mm; non-square pixels raise).
Window: one percentile window per frame volume, the MRI convention of organ_slices / hvsmr2: lo and hi are the
percentiles uniform(*mri_percentiles[0]) and uniform(*mri_percentiles[1]) of the frame's voxels above its minimum, drawn
once from random.Random('<download_group>::<code>::t<t>') (vendor B volumes are about 35% zero background). Each slice
is then upscaled by the integer factor that brings its longer side to display_min_side without passing
display_max_side (bicubic image, nearest labels; 196 x 240 -> 392 x 480, 320 x 320 stays). Slice PNGs go to
<raw>/_derived/slices/ (name: code, frame, slice, factor and a tag of the window percentiles, so both entries share one
PNG per slice), label maps to <raw>/_derived/masks/<entry id>/ (atomic writes, rewritten on every run). Areas in
adapter_args are native pixels.

structures: per frame (ED, ES), components of a class smaller than box_min_area are erased (406 of 2,876 myocardium
    components across all labelled slices are specks, 375 of them under 4 px; 4 LV and no RV components fall under
    16 px), then the slices with >= min_area labelled pixels are candidates and at most max_slices of them are kept,
    evenly spaced with the first and last included, so the basal-most and apical-most labelled slices stay in.
    Unlabelled slices (beyond the contoured run at the base and apex, 0-8 per frame, plus 6 gaps inside a run: D1M1S6 ED/ES
    z5 and z8, H1I3W0 ED/ES z5) are never used: they can still show
    the heart (atria above the base, the apical tip), so they are not negatives. A slice lists only the structures left
    on it: basal slices without the RV and apical slices with myocardium only (or myocardium and RV) are kept as they
    are. Every remaining component gets a box (one per structure on nearly every slice); detection_ok when each listed
    structure has 1-10 boxes. Records carry frame, t, slice, sax_from_base (0 = basal-most labelled slice of the
    frame), vendor, centre and mri_window.
pathology: labels = [the Pathology column mapped by label_values]. Codes in exclude_pathologies (Other: a catch-all, not
    a diagnosis) are skipped; then subjects of a centre in exclude_centres are skipped (stat skip:centre_excluded:<c>;
    centre 3 since 2026-11-29: the CSV codes all 25 of its training subjects DCM, against the paper's Table II and the
    preserved LVEF of their label maps); any other code that is neither a native nor mapped raises. Per frame in slices_per_frame,
    the mid-ventricular slices are those where LV, MYO and RV each keep >= min_area px after the speck erasure and the
    LV cavity is enclosed by myocardium (no LV pixel 4-adjacent to background or RV); the slices_per_frame[frame] of them
    closest to the middle of the frame's labelled run (base to apex) are kept. No mask is emitted.

Groups and holdout: the group is the subject code (one study per subject). Holdout is core's group hash
(Context.assign, keyed by the download group 'mnms'), so both entries hold out the same subjects and every slice and
frame of a subject lands on one side. count is None (no counting task).
"""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
import math
import os
import random
import re
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterator

import nibabel as nib
import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.masks import EIGHT, components
from data_engine.guard import assert_not_quarantined

ROOT = "OpenDataset"
INFO_CSV = "211230_M&Ms_Dataset_information_diagnosis_opendataset.csv"
CODE = re.compile(r"^[A-Z0-9]{6}$")
COLUMNS = ["", "External code", "VendorName", "Vendor", "Centre", "ED", "ES", "Age", "Pathology", "Sex", "Height",
           "Weight"]
KEEP = ("VendorName", "Vendor", "Centre", "ED", "ES", "Pathology")       # the only fields kept from a training row
K_MAX_BOXES = 10
MAX_WORKERS = 8                                                            # the node is shared
APEX = np.array([-1.0, 1.0, -1.0]) / math.sqrt(3.0)                       # RAS: patient left, anterior, inferior


def _write_png(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(arr).save(tmp)
    tmp.replace(path)


def list_subjects(root: Path, expected: int, info_csv: str = INFO_CSV) -> list[str]:
    """Subject codes of <root>/Training/Labeled, sorted (name checks only, nothing is opened). OpenDataset/ may hold only
    the information CSV and Training/, Training/ only Labeled/, Labeled/ only <code>/ folders with exactly
    <code>_sa.nii.gz and <code>_sa_gt.nii.gz; the number of subjects must equal `expected`."""
    if not root.is_dir():
        raise AdapterError(f"mnms: release folder {root} is missing")
    extra = sorted({p.name for p in root.iterdir()} - {info_csv, "Training"})
    if extra or not (root / "Training").is_dir() or not (root / info_csv).is_file():
        raise AdapterError(f"mnms: unexpected entries in {root}: {extra} (only {info_csv} and Training/ are allowed)")
    extra = sorted({p.name for p in (root / "Training").iterdir()} - {"Labeled"})
    if extra or not (root / "Training" / "Labeled").is_dir():
        raise AdapterError(f"mnms: unexpected entries in {root / 'Training'}: {extra} (only Labeled/ is allowed)")
    codes = []
    for p in sorted((root / "Training" / "Labeled").iterdir()):
        if not (p.is_dir() and CODE.match(p.name)):
            raise AdapterError(f"mnms: unexpected entry {p} in Training/Labeled")
        files = sorted(q.name for q in p.iterdir())
        if files != [f"{p.name}_sa.nii.gz", f"{p.name}_sa_gt.nii.gz"]:
            raise AdapterError(f"mnms: {p} holds {files}, expected the cine and its ground truth only")
        codes.append(p.name)
    if len(codes) != expected:
        raise AdapterError(f"mnms: {len(codes)} subjects in Training/Labeled, expected {expected}")
    return codes


def read_training_rows(path: Path, codes) -> dict[str, dict[str, str]]:
    """{code: the KEEP fields} for exactly `codes`. Each row's External code is compared with `codes` first; the row of any
    other subject (validation, test, unlabelled) is dropped on that field alone, before any other field is looked at.
    The header must equal COLUMNS, and every code must have exactly one row."""
    wanted = set(codes)
    out: dict[str, dict[str, str]] = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        if header != COLUMNS:
            raise AdapterError(f"mnms: information CSV header {header} != {COLUMNS}")
        ci = header.index("External code")
        idx = {k: header.index(k) for k in KEEP}
        for row in reader:
            if len(row) <= ci:
                continue
            code = row[ci].strip()
            if code not in wanted:              # not a training subject: nothing else of the row is read
                continue
            if code in out:
                raise AdapterError(f"mnms: subject {code} has several rows in the information CSV")
            if len(row) != len(header):
                raise AdapterError(f"mnms: malformed information CSV row for {code}")
            out[code] = {k: row[i].strip() for k, i in idx.items()}
    missing = sorted(wanted - set(out))
    if missing:
        raise AdapterError(f"mnms: training subjects without an information CSV row: {missing[:5]}")
    return out


def frames_of(row: dict[str, str], names) -> dict[str, int]:
    """{frame name: 0-based t index} from the CSV ED / ES fields."""
    try:
        frames = {name: int(row[name]) for name in names}
    except (KeyError, ValueError) as e:
        raise AdapterError(f"mnms: bad frame field in information CSV row: {e}") from None
    if len(set(frames.values())) != len(frames) or min(frames.values()) < 0:
        raise AdapterError(f"mnms: frames {frames} are not distinct non-negative indices")
    return frames


def display_factor(h: int, w: int, lo: int, hi: int) -> int:
    """Integer upscale bringing the longer side to `lo` px without passing `hi` (1 when `lo` is 0)."""
    f = max(1, math.ceil(lo / max(h, w))) if lo else 1
    while f > 1 and max(h, w) * f > hi:
        f -= 1
    return f


def erase_small(lm: np.ndarray, values, min_px: int) -> tuple[np.ndarray, Counter]:
    """Label map without the 8-connected components of each value smaller than min_px; (map, {value: erased})."""
    out, removed = lm.copy(), Counter()
    for v in values:
        lab, n = ndimage.label(lm == v, structure=EIGHT)
        if n:
            small = np.nonzero(np.bincount(lab.ravel())[1:] < min_px)[0] + 1
            if len(small):
                out[np.isin(lab, small)] = 0
                removed[v] += int(len(small))
    return out, removed


def evenly(idx: list[int], k: int) -> list[int]:
    """At most k of the sorted indices, evenly spaced, first and last included."""
    if len(idx) > k:
        idx = [idx[round(j * (len(idx) - 1) / (k - 1))] for j in range(k)] if k > 1 else [idx[len(idx) // 2]]
    return idx


def central(idx: list[int], k: int, mid: float) -> list[int]:
    """The k indices closest to `mid` (ties: the lower index), in slice order."""
    return sorted(sorted(idx, key=lambda i: (abs(i - mid), i))[:k])


def lv_enclosed(lm: np.ndarray, lv: int, myo: int) -> bool:
    """True when every 4-neighbour of the LV cavity outside it is myocardium (False without LV pixels)."""
    m = lm == lv
    if not m.any():
        return False
    nb = np.zeros_like(m)
    nb[1:, :] |= m[:-1, :]
    nb[:-1, :] |= m[1:, :]
    nb[:, 1:] |= m[:, :-1]
    nb[:, :-1] |= m[:, 1:]
    ring = nb & ~m
    edge = m[0, :].any() or m[-1, :].any() or m[:, 0].any() or m[:, -1].any()
    return not edge and bool((lm[ring] == myo).all())


def base_is_high_z(affine: np.ndarray) -> bool:
    """True when the slice index grows toward the heart base (the slice axis points away from the apex)."""
    n = affine[:3, 2] / np.linalg.norm(affine[:3, 2])
    return float(n @ APEX) < 0


def window(data: np.ndarray, rng: random.Random, percentiles) -> tuple[float, float]:
    """Percentile window over the voxels above the volume minimum (all voxels for a constant volume)."""
    vmin = float(data.min())
    sample = data[data > vmin]
    if sample.size == 0:
        sample = data.ravel()
    lo = float(np.percentile(sample, rng.uniform(*percentiles[0])))
    hi = float(np.percentile(sample, rng.uniform(*percentiles[1])))
    return lo, (hi if hi > lo else lo + 1.0)


def load_subject(img_path: Path, gt_path: Path, values):
    """(cine image proxy, labels int16 x,y,z,t, affine) after the header and label checks of the module docstring."""
    img, seg = nib.load(str(img_path)), nib.load(str(gt_path))
    zooms = [float(z) for z in img.header.get_zooms()[:3]]
    if len(img.shape) != 4 or img.shape != seg.shape:
        raise AdapterError(f"mnms: {img_path.name} {img.shape} and its ground truth {seg.shape} disagree")
    if not np.allclose(zooms, [float(z) for z in seg.header.get_zooms()[:3]], atol=1e-3) or \
            not np.allclose(img.affine, seg.affine, atol=1e-3):
        raise AdapterError(f"mnms: {img_path.name} and its ground truth have different geometry")
    if abs(zooms[0] - zooms[1]) > 1e-3:
        raise AdapterError(f"mnms: {img_path.name} has non-square pixels {zooms[:2]}")
    g = np.asanyarray(seg.dataobj)
    lab = np.empty(g.shape, dtype=np.int16)
    for t in range(g.shape[3]):                    # frame by frame: no 4D float64 temporaries
        fr = np.asarray(g[..., t], dtype=np.float64)
        r = np.rint(fr)
        if fr.size and float(np.abs(fr - r).max()) > 1e-3:
            raise AdapterError(f"mnms: {gt_path.name} holds non-integer label values")
        lab[..., t] = r
    stray = set(np.unique(lab).tolist()) - set(values) - {0}
    if stray:
        raise AdapterError(f"mnms: {gt_path.name} holds values {sorted(stray)} outside mask_values")
    return img, lab, img.affine


def slice_subject(job: dict) -> tuple[list[dict], dict]:
    """Worker: one subject -> ([record fields], stats). See the module docstring for the rules."""
    p = job["params"]
    stats: Counter = Counter()
    values = {int(k): v for k, v in p["values"].items()}
    vals = sorted(values)
    img, lab4, affine = load_subject(Path(job["image"]), Path(job["label"]), vals)
    frames = job["frames"]                         # both CSV frames {ED: t, ES: t}, whichever are sliced
    held = sorted(t for t in range(lab4.shape[3]) if lab4[..., t].any())
    if held != sorted(frames.values()):
        raise AdapterError(f"mnms: {job['code']} has labels at frames {held}, the information CSV gives {frames}")
    high_base = base_is_high_z(affine)
    box_min, min_area = int(p["box_min_area"]), int(p["min_area"])
    lv, myo = p["lv_value"], p["myo_value"]
    out = []
    for name in p["frames"]:
        t = frames[name]
        k = p["slices_per_frame"].get(name, 0) if p["mode"] == "pathology" else p["max_slices"]
        if not k:
            continue
        data = np.asarray(img.dataobj[..., t], dtype=np.float32)     # only this frame is decoded and kept
        lab = lab4[..., t]
        nz = lab.shape[2]
        maps = {}
        for z in range(nz):
            maps[z], removed = erase_small(np.ascontiguousarray(lab[:, :, z].T), vals, box_min)
            for v, n in removed.items():
                stats[f"components_erased:{values[v]}"] += n
        labelled = [z for z in range(nz) if lab[:, :, z].any()]
        stats["slices_unlabelled"] += nz - len(labelled)
        if not labelled:
            raise AdapterError(f"mnms: {job['code']} frame {name} (t={t}) holds no labels")
        base_z, apex_z = (labelled[-1], labelled[0]) if high_base else (labelled[0], labelled[-1])
        run = abs(apex_z - base_z)
        if p["mode"] == "structures":
            cands = [z for z in labelled if int((maps[z] > 0).sum()) >= min_area]
            stats["slices_small"] += len(labelled) - len(cands)
            picks = evenly(cands, int(k))
            stats["slices_capped"] += len(cands) - len(picks)
        else:
            cands = [z for z in labelled if all(int((maps[z] == v).sum()) >= min_area for v in vals)
                     and lv_enclosed(maps[z], lv, myo)]
            picks = central(cands, int(k), (labelled[0] + labelled[-1]) / 2.0)
            if not picks:
                stats["skip:frame_without_mid_ventricular_slice"] += 1
        if not picks:
            continue
        lo, hi = window(data, random.Random(f"{job['seed']}::t{t}"), p["mri_percentiles"])
        for z in picks:
            img2d = np.ascontiguousarray(data[:, :, z].T)
            img8 = (np.clip((img2d - lo) / (hi - lo), 0, 1) * 255).round().astype(np.uint8)
            lm = maps[z]
            f = display_factor(*img8.shape, p["display_min_side"], p["display_max_side"])
            if f > 1:
                img8 = np.asarray(Image.fromarray(img8).resize((img8.shape[1] * f, img8.shape[0] * f), Image.BICUBIC))
                lm = np.repeat(np.repeat(lm, f, axis=0), f, axis=1)
            stem = f"{job['code']}_t{t:02d}_sax{z:02d}_x{f}_w{p['window_tag']}"
            ipath = Path(job["slices_dir"]) / f"{stem}.png"
            _write_png(np.ascontiguousarray(img8), ipath)
            rec = {"image": str(ipath), "z": int(z), "t": int(t), "frame": name,
                   "size": [int(img8.shape[1]), int(img8.shape[0])], "mri_window": [round(lo, 3), round(hi, 3)],
                   "sax_from_base": round(abs(z - base_z) / run, 3) if run else 0.0}
            if p["mode"] == "structures":
                present = [v for v in vals if (lm == v).any()]
                boxes, box_labels = [], []
                for v in present:
                    bs = components(lm, v, box_min * f * f)
                    boxes += [[float(c) for c in b] for b in bs]
                    box_labels += [values[v]] * len(bs)
                labels = sorted(values[v] for v in present)
                mpath = Path(job["masks_dir"]) / f"{stem}.png"
                _write_png(lm.astype(np.uint8), mpath)
                per_class = Counter(box_labels)
                rec.update(labels=labels, boxes=boxes, box_labels=box_labels, mask=str(mpath),
                           mask_values={str(v): values[v] for v in present}, mask_labels=labels,
                           detection_ok=bool(boxes) and all(1 <= per_class[values[v]] <= K_MAX_BOXES for v in present))
                stats["records_with:" + "+".join(labels)] += 1
            out.append(rec)
    return out, dict(stats)


def _run(jobs: list[dict], workers: int):
    """(job, slice_subject(job)) in job order, at most 2 x workers jobs in flight, pending ones cancelled on early exit;
    a worker's exception is raised here."""
    workers = max(1, min(int(workers), MAX_WORKERS))
    if workers <= 1:
        for job in jobs:
            yield job, slice_subject(job)
        return
    ex = ProcessPoolExecutor(max_workers=workers)
    try:
        it = iter(jobs)
        pending = deque((job, ex.submit(slice_subject, job)) for job in itertools.islice(it, 2 * workers))
        while pending:
            job, fut = pending.popleft()
            res = fut.result()
            nxt = next(it, None)
            if nxt is not None:
                pending.append((nxt, ex.submit(slice_subject, nxt)))
            yield job, res
    finally:
        ex.shutdown(wait=True, cancel_futures=True)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    mode = a.get("mode")
    if mode not in ("structures", "pathology"):
        raise AdapterError(f"mnms: adapter_args.mode must be structures or pathology, not {mode!r}")
    assert_not_quarantined(ctx.raw)
    values = {int(k): v for k, v in a["mask_values"].items()}
    names = {v: k for k, v in values.items()}
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    if mode == "structures" and set(values.values()) != natives:
        raise AdapterError(f"mnms: mask_values {sorted(values.values())} must name exactly the natives {sorted(natives)}")
    if not {"LV", "MYO"} <= set(names):
        raise AdapterError("mnms: mask_values must name LV and MYO (mid-ventricular slice rule)")
    label_values = {str(k): v for k, v in (a.get("label_values") or {}).items()}
    exclude = {str(x) for x in a.get("exclude_pathologies") or []}
    exclude_centres = {int(x) for x in a.get("exclude_centres") or []}
    if not ctx.usable("train"):                    # every subject is official train; decided before anything is listed
        return
    root = ctx.raw / a.get("root", ROOT)
    info_csv = a.get("info_csv", INFO_CSV)
    codes = list_subjects(root, int(a["expected_subjects"]), info_csv)
    rows = read_training_rows(root / info_csv, codes)
    key = (ctx.entry.get("source") or {}).get("download_group") or ctx.entry["id"]
    frame_names = list(a.get("frames", ["ED", "ES"]))
    per_frame = a.get("slices_per_frame", 1)
    per_frame = {n: int(per_frame) for n in frame_names} if not isinstance(per_frame, dict) else \
        {str(n): int(v) for n, v in per_frame.items()}
    if mode == "pathology" and not set(per_frame) <= set(frame_names):
        raise AdapterError(f"mnms: slices_per_frame names frames outside {frame_names}")
    percentiles = [list(map(float, x)) for x in a.get("mri_percentiles", [[0.0, 1.0], [99.0, 99.9]])]
    params = {"mode": mode, "values": {str(k): v for k, v in values.items()}, "max_slices": int(a.get("max_slices", 8)),
              "frames": frame_names, "slices_per_frame": per_frame, "min_area": int(a.get("min_area", 30)),
              "box_min_area": int(a.get("box_min_area", 16)), "lv_value": names["LV"], "myo_value": names["MYO"],
              "display_min_side": int(a.get("display_min_side", 0)), "display_max_side": int(a.get("display_max_side", 512)),
              "mri_percentiles": percentiles,
              "window_tag": hashlib.sha1(json.dumps(percentiles).encode()).hexdigest()[:6]}
    labeled = root / "Training" / "Labeled"
    jobs, labels = [], {}
    for code in codes:
        row = rows[code]
        if mode == "pathology":
            raw_label = row["Pathology"]
            if raw_label in exclude:
                ctx.stats[f"skip:pathology_excluded:{raw_label}"] += 1
                continue
            if int(row["Centre"]) in exclude_centres:
                ctx.stats[f"skip:centre_excluded:{int(row['Centre'])}"] += 1
                continue
            label = label_values.get(raw_label, raw_label)
            if label not in natives:
                raise AdapterError(f"mnms: pathology {raw_label!r} of {code} is neither a native nor mapped by label_values")
            labels[code] = label
        jobs.append({"code": code, "image": str(labeled / code / f"{code}_sa.nii.gz"),
                     "label": str(labeled / code / f"{code}_sa_gt.nii.gz"),
                     "frames": frames_of(row, ["ED", "ES"]), "seed": f"{key}::{code}", "params": params,
                     "slices_dir": str(ctx.raw / "_derived" / "slices"),
                     "masks_dir": str(ctx.raw / "_derived" / "masks" / ctx.entry["id"])})
    for job, (slices, stats) in _run(jobs, int(a.get("workers", 4))):
        ctx.stats.update(stats)
        code, row = job["code"], rows[job["code"]]
        side = ctx.assign(code)
        ctx.stats[f"subjects:{side}"] += 1
        vrel = Path(job["image"]).relative_to(ctx.raw).as_posix()
        for s in slices:
            s = dict(s)
            image, z, t = Path(s.pop("image")), s.pop("z"), s.pop("t")
            extra = {"labels": [labels[code]]} if mode == "pathology" else {}
            ctx.stats[f"slices:{side}"] += 1
            yield ctx.record(image, f"{vrel}#t{t:02d}_sax{z:02d}", "train", group_override=code, count=None,
                             slice=z, t=t, vendor=row["VendorName"], centre=int(row["Centre"]), **extra, **s)
