"""Duke-Breast-Cancer-MRI '2D Breast and FGT MRI Segmentations' adapter (registry entry duke_breast_mri_breast_fgt_2d;
download_group duke_breast_cancer_mri). Only the 'Mammary Fibroglandular Tissue' segment is used: the 'Fatty tissue of
breast' segment outlines the whole breast region (inspection 2026-11-26) and is dropped by user decision of 2026-11-26.

Layout (verified 2026-11-27) under <raw> = /home/prachh/work/mmbu/raw/duke_breast_cancer_mri:
  _downloads/train_ids.csv, test_ids.csv   the official 2D split (100 / 27 subjects; first line '0' is a header artifact)
  _fetch/tcia/<PatientID>/<SeriesInstanceUID>/NNNNNNNN.dcm (+ .done, LICENSE)   per train subject one SEG series (one
      multi-frame dcmqi SEG, fetched in the inspect-only step) and the MR series its frames cite (the fat-saturated
      pre-contrast series), fetched by data_engine.fetch_lists.duke_breast_fgt_2d_seg_series with the series allowlist
      fetch_lists/duke_breast_fgt_2d_series.json. _fetch/tcia/_manifests/ is not read.
  SEGs (dcmqi, BINARY): one segment per annotated slice (segment label 'Fatty tissue of breast' or 'Mammary
      Fibroglandular Tissue', SegmentLabel = SegmentedPropertyType CodeMeaning), one frame per segment, each frame citing
      exactly one source MR instance; empty segments are omitted by dcmqi.

Splits: each subject's split comes from the ID lists by its folder name BEFORE any file in the folder is opened; test
subjects and subjects on neither list are counted and never read. Train subjects give official_split 'train'. There is
no official validation list: the holdout side is core's group hash of the patient ID under adapter_args.holdout_namespace
('duke_breast_mri', the download group of duke_breast_mri_tumor / duke_breast_mri_molecular_subtype, so a patient takes
the same side in every Duke entry; default holdout_frac as there). Group = PatientID.
Labels: segment_map maps a segment label to a registry native, or to null for a segment dropped on purpose ('Fatty
tissue of breast'); a non-empty frame of an unmapped segment skips the patient (counted).
Frames -> MR slices: the instance a frame cites (DerivationImageSequence -> SourceImageSequence) is looked up by
SOPInstanceUID in the MR series on disk (no matching by file order). The frame's plane must lie within z_tol_mm of the
instance along the slice normal, the matrix must agree, and the SEG pixel grid must map onto the instance's grid by flips
alone within xy_tol_mm (hcc_tace_seg.grid_map; no translation is allowed). Frames of one native citing the same instance
are merged (union). A slice whose native mask has fewer than mask_min_px pixels is skipped (counted).
Rendering: radiological display (anterior up, patient right on the viewer's left) from ImageOrientationPatient
(duke_breast_mri.display_flips: GE [-1,0,0,0,-1,0] rotated 180 degrees, Siemens [1,0,0,0,1,0] kept); masks follow the
image. Square pixels are required (counted otherwise). One window per series: window_slices slices spread evenly over
the series (by position along the normal) are read, and lo / hi are percentiles of their voxels above the minimum drawn
once per patient from mri_percentiles (seed: download group + patient + series; duke_breast_mri.volume_window). Slices
are written once by atomic rename to <raw>/_derived/slices/<PatientID>/<series UID>/i<InstanceNumber>_<sop hash>
[_fx|_fy|_rot180]_<render hash>.png; label maps (value 1 + index of the native in the registry label list) are rewritten
atomically on every run under <raw>/_derived/masks/<entry id>/<PatientID>/.
Records: one per cited slice with a mapped native: labels = mask_labels = the natives on it, mask_values, no boxes (the
fibroglandular tissue is fragmented), count None. Patients are processed by a process pool (adapter_args.workers,
capped at 4: the node is shared) and yielded in patient order. adapter_args.exclude_patients are skipped by folder name.
"""
from __future__ import annotations

import csv
import hashlib
import io
import itertools
import json
import random
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.duke_breast_mri import (_write_atomic, display_flips, display_tag, flip_image, spread,
                                                         volume_window)
from data_engine.adapters.custom.hcc_tace_seg import grid_map, place, read_seg
from data_engine.guard import assert_not_quarantined

MAX_WORKERS = 4
RENDER_VERSION = 1
PATIENT = "Breast_MRI_"
MR_TAGS = ["SOPInstanceUID", "SeriesInstanceUID", "Modality", "ImagePositionPatient", "ImageOrientationPatient",
           "PixelSpacing", "Rows", "Columns", "InstanceNumber", "SamplesPerPixel", "PhotometricInterpretation"]
DROPPED = None


def read_ids(path: Path) -> list[str]:
    """Subject IDs of a TCIA 2D ID list: one per line, the first line '0' is a header artifact."""
    rows = [r[0].strip() for r in csv.reader(io.StringIO(path.read_text())) if r and r[0].strip()]
    if rows and rows[0] == "0":
        rows = rows[1:]
    if not rows or any(not r.startswith(PATIENT) for r in rows) or len(set(rows)) != len(rows):
        raise AdapterError(f"{path.name}: unexpected ID list {rows[:3]}")
    return rows


def subject_split(pid: str, train: set[str], test: set[str]) -> str:
    """'train' | 'test' | 'unknown' from the ID lists (decided before any file of the subject is opened)."""
    if pid in test:
        return "test"
    return "train" if pid in train else "unknown"


def normal(iop) -> np.ndarray:
    r, c = np.asarray(iop[:3], float), np.asarray(iop[3:6], float)
    return np.cross(r, c)


def render_hash(p: dict) -> str:
    keys = ("window_slices", "mri_percentiles", "seed_key")
    return hashlib.sha1(json.dumps({"v": RENDER_VERSION, **{k: p[k] for k in keys}}, sort_keys=True).encode()).hexdigest()[:10]


def _index_series(sdir: Path) -> tuple[str | None, dict]:
    """(modality, {SOPInstanceUID: header facts}) of one fetched MR series folder (header-only reads); for any other
    modality (the SEG folder) only its first file's header is read and {'_files': [paths]} is returned."""
    import pydicom
    files = sorted(sdir.glob("*.dcm"))
    if not files:
        return None, {}
    first = pydicom.dcmread(files[0], stop_before_pixels=True, specific_tags=["Modality"])
    mod = str(first.get("Modality", ""))
    if mod != "MR":
        return mod, {"_files": [str(f) for f in files]}
    inst = {}
    for f in files:
        d = pydicom.dcmread(f, stop_before_pixels=True, specific_tags=MR_TAGS)
        inst[str(d.SOPInstanceUID)] = {
            "file": str(f), "series": str(d.get("SeriesInstanceUID", "")), "modality": str(d.get("Modality", "")),
            "ipp": [float(v) for v in d.ImagePositionPatient], "iop": [float(v) for v in d.ImageOrientationPatient],
            "spacing": [float(v) for v in d.PixelSpacing], "rows": int(d.Rows), "cols": int(d.Columns),
            "number": int(d.get("InstanceNumber") or 0),
            "mono": int(d.get("SamplesPerPixel", 1) or 1) == 1 and str(d.get("PhotometricInterpretation", "")) ==
            "MONOCHROME2"}
    return mod, inst


def _pixels(path: str) -> np.ndarray:
    import pydicom
    ds = pydicom.dcmread(path)
    return ds.pixel_array.astype(np.float32) * float(ds.get("RescaleSlope", 1) or 1) + \
        float(ds.get("RescaleIntercept", 0) or 0)


# ---- per-patient worker ---------------------------------------------------------------------------------------------
def process_patient(job: dict) -> tuple[list[dict], dict]:
    """SEG frames -> cited MR slices, rendered slice and label map per slice (runs in a worker process)."""
    p, stats, pid = job["params"], Counter(), job["patient"]
    pdir = Path(job["dir"])
    segs, mr = [], {}
    for sdir in sorted(d for d in pdir.iterdir() if d.is_dir()):
        if not (sdir / ".done").exists():
            stats["skip:series_download_incomplete"] += 1
            continue
        mod, inst = _index_series(sdir)
        if mod == "SEG":
            segs += inst["_files"]
        elif mod == "MR":
            bad = sum(i["series"] != sdir.name for i in inst.values())
            if bad:
                stats["skip:mr_series_uid_differs_from_folder"] += 1
                continue
            mr.update(inst)
        elif mod is not None:
            stats[f"series_other_modality:{mod}"] += 1
    if len(segs) != 1:
        stats["skip:not_one_seg_file"] += 1
        return [], dict(stats)
    ds, names, labels, frames = read_seg(Path(segs[0]), p["segment_label_attr"])
    if str(ds.get("PatientID", "")) != pid:
        stats["skip:seg_patient_differs_from_folder"] += 1
        return [], dict(stats)
    for n, name in names.items():
        if labels.get(n) != name:
            stats["segment_label_differs_from_attr"] += 1
    rows, cols = int(ds.Rows), int(ds.Columns)
    px = ds.pixel_array
    if px.ndim == 2:                                # a single-frame SEG decodes to rows x cols
        px = px[None]
    # frames -> (native, cited instance)
    by_slice: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for f in frames:
        name = names.get(f["segment"], "")
        if name not in p["segment_map"]:
            if px[f["index"]].any():
                stats["skip:unmapped_segment"] += 1
                return [], dict(stats)
            continue
        native = p["segment_map"][name]
        if native is DROPPED:
            stats[f"frames_dropped:{name}"] += 1
            continue
        stats[f"frames:{native}"] += 1
        if len(f["sources"]) != 1:
            stats["frames_skipped:not_one_source_instance"] += 1
            continue
        uid = f["sources"][0]
        if uid not in mr:
            stats["frames_skipped:cited_instance_not_fetched"] += 1
            continue
        by_slice[uid][native].append(f)
    if not by_slice:
        stats["patients_without_records"] += 1
        return [], dict(stats)
    # one window per series (all cited instances of a patient lie in one series: the SEG references one)
    series = {mr[u]["series"] for u in by_slice}
    if len(series) != 1:
        stats["skip:frames_cite_several_series"] += 1
        return [], dict(stats)
    ser = series.pop()
    members = [i for i in mr.values() if i["series"] == ser]
    nrm = normal(members[0]["iop"])
    members.sort(key=lambda i: float(np.dot(i["ipp"], nrm)))
    out_dir = Path(job["out_dir"]) / pid / ser
    rh = render_hash(p)
    wpath = out_dir / f"window_{rh}.json"
    window = None
    if wpath.exists():
        try:
            window = json.loads(wpath.read_text())["window"]
        except (OSError, ValueError, KeyError):
            window = None
    if window is None:
        sample = np.stack([_pixels(members[k - 1]["file"]) for k in spread(len(members), p["window_slices"])])
        rng = random.Random(f"{p['seed_key']}::{pid}::{ser}")
        try:
            window = list(volume_window(sample, "pre", p["mri_percentiles"], rng))
        except ValueError:
            stats["skip:constant_volume"] += 1
            return [], dict(stats)
        _write_atomic(wpath, lambda t: t.write_text(json.dumps({"window": window, "render_hash": rh})))
        stats["windows_computed"] += 1
    lo, hi = window
    out = []
    for uid in sorted(by_slice, key=lambda u: mr[u]["number"]):
        inst = mr[uid]
        if not inst["mono"] or inst["modality"] != "MR":
            stats["slices_skipped:not_monochrome2_mr"] += 1
            continue
        if (inst["rows"], inst["cols"]) != (rows, cols):
            stats["slices_skipped:matrix_differs"] += 1
            continue
        if abs(inst["spacing"][0] - inst["spacing"][1]) > 1e-4:
            stats["slices_skipped:non_square_pixels"] += 1
            continue
        flips = display_flips(inst["iop"])
        if flips is None:
            stats["slices_skipped:not_axial"] += 1
            continue
        lm = np.zeros((rows, cols), np.uint8)
        ok, present = True, []
        for native, fs in sorted(by_slice[uid].items()):
            for f in fs:
                off = abs(float(np.dot(np.asarray(f["ipp"]) - np.asarray(inst["ipp"]), normal(inst["iop"]))))
                if off > p["z_tol_mm"]:
                    stats["slices_skipped:frame_off_cited_plane"] += 1
                    ok = False
                    break
                fl = grid_map((f["ipp"], f["iop"], f["spacing"]), (inst["ipp"], inst["iop"], inst["spacing"]),
                              rows, cols, p["xy_tol_mm"], 0.0)
                if fl is None:
                    stats["slices_skipped:seg_grid_does_not_map"] += 1
                    ok = False
                    break
                stats[f"seg_grid:{'flipped' if fl[0] or fl[1] else 'identity'}"] += 1
                m, lost = place(px[f["index"]] > 0, fl)
                if lost:
                    stats["slices_skipped:labels_outside_grid"] += 1
                    ok = False
                    break
                if ((lm[m] != 0) & (lm[m] != p["value_of"][native])).any():
                    stats["slices_skipped:overlapping_natives"] += 1
                    ok = False
                    break
                lm[m] = p["value_of"][native]
            if not ok:
                break
            n_px = int((lm == p["value_of"][native]).sum())
            if n_px < p["mask_min_px"]:
                lm[lm == p["value_of"][native]] = 0
                stats[f"slices_without:{native}:below_mask_min_px"] += 1
                continue
            present.append(native)
        if not ok:
            continue
        if not present:
            stats["slices_skipped:empty"] += 1
            continue
        tag = display_tag(*flips)
        stats[f"display:{tag.strip('_') or 'as_stored'}"] += 1
        key = hashlib.sha1(uid.encode()).hexdigest()[:8]
        ipath = out_dir / f"i{inst['number']:03d}_{key}{tag}_{rh}.png"
        if not ipath.exists():
            img = (np.clip((_pixels(inst["file"]) - lo) / (hi - lo), 0, 1) * 255).round().astype(np.uint8)
            if img.shape != (rows, cols):
                stats["slices_skipped:pixel_shape_differs"] += 1
                continue
            arr = flip_image(img, *flips)
            _write_atomic(ipath, lambda t: Image.fromarray(arr).save(t))
            stats["slice_pngs_written"] += 1
        lm_disp = flip_image(lm, *flips)
        mpath = Path(job["mask_dir"]) / pid / f"i{inst['number']:03d}_{key}{tag}.png"
        _write_atomic(mpath, lambda t: Image.fromarray(lm_disp).save(t))
        rel = Path(inst["file"]).relative_to(Path(job["raw"])).as_posix()
        out.append({"image": str(ipath), "mask": str(mpath), "relpath": rel, "labels": sorted(present),
                    "mask_labels": sorted(present), "mask_values": {str(p["value_of"][n]): n for n in sorted(present)},
                    "size": [cols, rows], "series_uid": ser, "sop_uid": uid, "instance_number": inst["number"],
                    "z_mm": round(float(np.dot(inst["ipp"], normal(inst["iop"]))), 3),
                    "display": tag.strip("_") or "as_stored", "window": [lo, hi],
                    "mask_px": {n: int((lm == p["value_of"][n]).sum()) for n in sorted(present)},
                    "seg_series_uid": str(ds.get("SeriesInstanceUID", ""))})
        for n in present:
            stats[f"slices_with:{n}"] += 1
    stats["patients_with_records" if out else "patients_without_records"] += 1
    return out, dict(stats)


def _run(jobs: list[dict], workers: int):
    """(job, process_patient(job)) in job order; at most 2 x workers patients in flight, the rest cancelled on exit."""
    if workers <= 1:
        for job in jobs:
            yield job, process_patient(job)
        return
    ex = ProcessPoolExecutor(max_workers=workers)
    try:
        it = iter(jobs)
        pending = deque((job, ex.submit(process_patient, job)) for job in itertools.islice(it, 2 * workers))
        while pending:
            job, fut = pending.popleft()
            res = fut.result()
            nxt = next(it, None)
            if nxt is not None:
                pending.append((nxt, ex.submit(process_patient, nxt)))
            yield job, res
    finally:
        ex.shutdown(wait=True, cancel_futures=True)


# ---- entry point ----------------------------------------------------------------------------------------------------
def _params(ctx: Context) -> dict:
    a = ctx.args
    natives = [lab["native"] for lab in ctx.entry["labels"]]
    smap = dict(a.get("segment_map") or {})
    bad = {v for v in smap.values() if v is not None and v not in natives}
    if not smap or bad:
        raise AdapterError(f"duke_breast_cancer_mri: segment_map must map segment labels to registry natives or null; "
                           f"unknown {sorted(bad)}")
    pct = [[float(x) for x in r] for r in a.get("mri_percentiles", [[0.0, 1.0], [99.0, 99.9]])]
    if len(pct) != 2 or any(len(r) != 2 or not 0 <= r[0] <= r[1] <= 100 for r in pct) or pct[0][1] >= pct[1][0]:
        raise AdapterError("duke_breast_cancer_mri: mri_percentiles must be [[lo_min, lo_max], [hi_min, hi_max]] in 0-100")
    p = {"segment_label_attr": a.get("segment_label_attr", "SegmentLabel"), "segment_map": smap,
         "value_of": {n: i + 1 for i, n in enumerate(natives)}, "z_tol_mm": float(a.get("z_tol_mm", 0.05)),
         "xy_tol_mm": float(a.get("xy_tol_mm", 0.05)), "mask_min_px": int(a.get("mask_min_px", 16)),
         "window_slices": int(a.get("window_slices", 24)), "mri_percentiles": pct,
         "seed_key": (ctx.entry.get("source") or {}).get("download_group") or ctx.entry["id"]}
    if p["window_slices"] < 2 or p["z_tol_mm"] < 0 or p["xy_tol_mm"] < 0:
        raise AdapterError("duke_breast_cancer_mri: need window_slices >= 2 and non-negative tolerances")
    return p


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    params = _params(ctx)
    train = read_ids(ctx.raw / a.get("train_ids", "_downloads/train_ids.csv"))
    test = read_ids(ctx.raw / a.get("test_ids", "_downloads/test_ids.csv"))
    if set(train) & set(test):
        raise AdapterError("duke_breast_cancer_mri: the train and test ID lists overlap")
    root = ctx.raw / a.get("root", "_fetch/tcia")
    assert_not_quarantined(root)
    if not root.is_dir():
        raise AdapterError(f"duke_breast_cancer_mri: missing {root}")
    excluded = set(a.get("exclude_patients") or [])
    tr, te = set(train), set(test)
    jobs = []
    for pdir in sorted(root.glob(f"{PATIENT}*")):
        pid = pdir.name
        if not pdir.is_dir():
            continue
        split = subject_split(pid, tr, te)          # from the folder name, before any file in it is opened
        if not ctx.usable(split):
            continue
        if pid in excluded:
            ctx.stats["skip:excluded_patient"] += 1
            continue
        jobs.append({"patient": pid, "dir": str(pdir), "raw": str(ctx.raw), "params": params,
                     "out_dir": str(ctx.raw / "_derived" / "slices"),
                     "mask_dir": str(ctx.raw / "_derived" / "masks" / ctx.entry["id"])})
    ctx.stats["patients:jobs"] = len(jobs)
    ctx.stats["patients:train_list_not_on_disk"] = len(tr - {Path(j["dir"]).name for j in jobs} - excluded)
    workers = max(1, min(MAX_WORKERS, int(a.get("workers", MAX_WORKERS))))
    ns = a.get("holdout_namespace")
    for job, (slices, st) in _run(jobs, workers):
        ctx.stats.update(st)
        pid = job["patient"]
        side = Context({"id": ns}, ctx.raw, ctx.work, a).assign(pid) if ns else ctx.assign(pid)
        for s in slices:
            image, rel = Path(s.pop("image")), s.pop("relpath")
            rec = ctx.record(image, rel, "train", group_override=pid, count=None, **s)
            rec["split"] = side
            yield rec
