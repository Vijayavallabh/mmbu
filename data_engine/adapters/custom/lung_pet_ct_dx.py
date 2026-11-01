"""Lung-PET-CT-Dx adapter (registry entry lung_pet_ct_dx_histology; download_group lung_pet_ct_dx).

Layout (verified 2026-10-19) under <raw> = /home/prachh/work/mmbu/raw/lung_pet_ct_dx:
  _fetch/tcia/<PatientID>/<SeriesInstanceUID>/NNNNNNNN.dcm   the 1,162 series the NBIA digest lists as Modality CT, of
      all 355 patients (Lung_Dx-<A|B|E|G><4 digits>), each with a .done marker; the 133 PT series were not fetched.
      205,459 uncompressed files; PatientID and SeriesInstanceUID equal the folder names, SOPInstanceUIDs are unique.
      Two kinds of 'CT' series:
        881 plain CT series: MONOCHROME2, 1 sample per pixel, ImageOrientationPatient [1,0,0,0,1,0] (HFS or FFS, both
            in radiological display as stored), 512 x 512, RescaleSlope/Intercept to HU (one localizer is the exception);
        281 series of 133 patients (exactly the PET/CT patients) that are Siemens fused PET/CT renders: Modality CT but
            RGB, ImageType DERIVED\\SECONDARY\\OTHER\\CSA FUSED MPR, no geometry and no rescale, i.e. a colour PET
            overlay on the CT (viewed 2026-10-19). This entry is CT (metadata modality ct, a CT context sentence), so
            boxes on fused renders are counted (skip:xml_on_fused_pet_ct) and never used.
  Annotation/<subject>/<SOPInstanceUID>.xml   31,562 PASCAL VOC files (LabelImg) in 358 folders (A0058 is empty): <size>
      512 x 512 (depth 1 or 3), one <object> (98 files: two) with <name> and <bndbox> xmin/ymin/xmax/ymax in pixels.
      One file (A0024/...148117780944430339778694852523.xml) is a macOS AppleDouble resource fork, not XML (counted as
      skip:xml_unreadable). Only <size> and <object> are read: <folder>, <filename>, <path> and <source> hold
      submitter-side paths, some apparently with personal names, and are never accessed, stored or emitted.
  _downloads/statistics-clinical-20201221.xlsx (NewPatientID A0001..., 'Histopathological grading' = differentiation
      grade G1-G3, not the histologic type) and the NBIA digest are not read: the class is the subject letter.
  Submitters' helpers (get_data_from_XML.py, get_gt.py, visualization.py; read, never run): the XML file stem is the
      SOPInstanceUID of the annotated slice (visualization.py: dict[xml_name[:-4]]); names 'A','B','E','G' -> classes
      0-3 (category.txt lists 'D' instead of 'E', a typo: every E-subject XML says 'E').

Join and subjects: an XML joins the slice whose SOPInstanceUID equals its file stem, and the slice's PatientID decides
the subject (group) and the class letter; the annotation folder's letter must agree (it does for every joined XML).
Folders in adapter_args.skip_subjects (A0060, A0067, A0076: subjects removed in Version 5, no images; their XMLs copy
or re-annotate slices of A0016, A0019 and A0036) are skipped before parsing, and so are their image folders should
they ever appear. XMLs filed in another subject's folder are joined by UID (counted xml_cross_filed): A0004 -> 5
slices of A0003, A0056 -> 12 of A0057, A0057 -> 30 of A0058 (A0058 has no folder of its own), A0212 -> 72 of A0213,
A0266 -> 312 of A0251 (the clinical sheet and the folder say A0266, the images Lung_Dx-A0251). Boxes on cross-filed
slices were checked visually (2026-10-19): they lie on a tumour. When several folders hold an XML for one slice, the
one in the slice's own subject folder is kept (else the first folder in sorted order) and the others are counted
(xml_duplicates_dropped; A0004's copies of A0003 slices are slightly different boxes of the same tumour, A0212's
copies of A0213 slices are identical). XMLs whose UID is in no fetched file are counted (skip:xml_unmatched): PT
images are 200 x 200 (digest: about 84 kB per image) while every XML says 512 x 512, so they cite CT images absent
from Version 5.
Labels: class = the subject letter of the slice's PatientID through adapter_args.label_values (also used to check the
XML <name>: A/a, B/b, E, G/g). Names that disagree are counted (label_name_mismatch:<subject letter>:<name>,
label_name_unknown:...) and the box keeps the subject's class, as the registry prescribes. The disagreeing names on
joined plain-CT slices (A0264 'B' x2, B0033 'a' x23) lie on the same tumour as the subject's correctly named boxes on
adjacent slices (naming slips); 'Q' (A0118), 'A0192' (A0192) and 'g' (A0212) occur only on unmatched XMLs.
Boxes: VOC (xmin, ymin, xmax, ymax) -> [xmin, ymin, xmax - xmin, ymax - ymin] clipped to the slice; boxes with < 1 px
width or height after clipping are dropped (A0188: one point box xmin == xmax next to a valid box), and a slice left
without a box is skipped. A slice keeps every valid box of its XML (two on 98 files; never identical, IoU < 0.5).
The XML <size> must equal the slice's Columns x Rows.
Sampling: per subject, the usable annotated plain-CT slices are grouped by series (series ordered by number of such
slices, descending, then UID; slices by z, InstanceNumber, file). Up to max_slices_per_subject slices are shared
round-robin over the series, and series i of m takes its share at indices (j + (i + 0.5) / m) x n / k of its n
slices (all when n <= k), so sibling reconstructions of one scan contribute interleaved, not identical, z positions.
Windows: HU = pixel x RescaleSlope + RescaleIntercept, rendered to 8 bit with the collection page's settings
(mediastinum W 350 / L 40, lung W 1,400 / L -700). Per slice, seeded by download group + series + SOP UID, the lung
window is drawn with lung_window_prob, else the mediastinal one; but the mediastinal window is used only when, in
every box, >= mediastinal_min_solid of the pixels in the central half of the box (both axes) have HU >= solid_hu.
Otherwise the slice is rendered in the lung window (stats window:lung_subsolid): a ground-glass or part-solid tumour
is black in [40, 350] (reviewed visually 2026-10-19). Slice PNGs are cached under
<raw>/_derived/slices/<PatientID>/<SeriesUID>/<file stem>_c<center>_w<width>.png (written once by atomic rename; the
window is part of the name).
Records: one per sampled slice; labels [letter], all valid boxes with box_labels [letter] * n (grounded_box,
detection, ungrounded_classification), size [512, 512], plus series_uid, ct_window, ct_window_kind and annotation
(the XML's relpath). Splits and groups: no official split, so every slice is train/val and the holdout is core's
group hash over the PatientID, keyed by download_group. Headers are indexed and slices rendered by a process pool
over patients (adapter_args.workers, capped at 12: the node is shared); records are yielded in sorted order.
"""
from __future__ import annotations

import itertools
import os
import random
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, clip_box
from data_engine.guard import assert_not_quarantined

MAX_WORKERS = 12
PATIENT = re.compile(r"^Lung_Dx-(?P<s>(?P<l>[A-Z])\d{4})$")
SUBJECT = re.compile(r"^(?P<l>[A-Z])\d{4}$")
AXIAL = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
HEADER_TAGS = ["PatientID", "SeriesInstanceUID", "SOPInstanceUID", "Modality", "ImageType", "PhotometricInterpretation",
               "SamplesPerPixel", "Rows", "Columns", "ImageOrientationPatient", "ImagePositionPatient", "InstanceNumber"]


# ---- XML (PASCAL VOC from LabelImg) ---------------------------------------------------------------------------------
def parse_voc(source) -> dict:
    """A LabelImg PASCAL VOC file -> {"width", "height", "objects": [{"name", "box": (xmin, ymin, xmax, ymax)}]}.
    Only <size> and <object> are read; <folder>, <filename>, <path> and <source> are never accessed. Raises
    AdapterError for anything that is not such a file (non-XML bytes, no numeric <size>, an incomplete <bndbox>)."""
    try:
        root = ET.parse(source).getroot()
    except ET.ParseError as e:
        raise AdapterError(f"lung_pet_ct_dx: not an XML file ({e})") from e
    if root.tag != "annotation":
        raise AdapterError(f"lung_pet_ct_dx: root <{root.tag}> is not <annotation>")
    size = root.find("size")
    try:
        width, height = int(float(size.findtext("width"))), int(float(size.findtext("height")))
    except (AttributeError, TypeError, ValueError) as e:
        raise AdapterError("lung_pet_ct_dx: no numeric <size> width/height") from e
    objects = []
    for o in root.findall("object"):
        bb = o.find("bndbox")
        try:
            box = tuple(float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        except (AttributeError, TypeError, ValueError) as e:
            raise AdapterError("lung_pet_ct_dx: <object> without a numeric <bndbox>") from e
        objects.append({"name": (o.findtext("name") or "").strip(), "box": box})
    return {"width": width, "height": height, "objects": objects}


def voc_to_xywh(box, width: int, height: int) -> list[float] | None:
    """VOC (xmin, ymin, xmax, ymax) pixels -> [xmin, ymin, xmax - xmin, ymax - ymin] clipped to a width x height slice;
    None when less than 1 px remains in either direction (e.g. a point box with xmin == xmax)."""
    x0, y0, x1, y1 = (float(v) for v in box)
    b = clip_box([x0, y0, x1 - x0, y1 - y0], width, height)
    return b if b[2] >= 1 and b[3] >= 1 else None


def patient_subject(patient_id: str) -> str | None:
    """'Lung_Dx-A0001' -> 'A0001' (the annotation folder / clinical sheet id); None for anything else."""
    m = PATIENT.match(patient_id or "")
    return m.group("s") if m else None


def name_check(name: str, letter: str, label_values: dict[str, str]) -> str:
    """'ok' when the XML <name> maps (label_values) to the subject letter's native, 'mismatch' when it maps to another
    native, 'unknown' when it maps to none (e.g. 'Q', 'A0192')."""
    got, want = label_values.get(name), label_values.get(letter)
    return "unknown" if got is None else ("ok" if got == want else "mismatch")


def select_annotations(entries: list[dict], sop_index: dict, stats: Counter) -> dict[str, dict]:
    """{SOPInstanceUID: entry + {"slice": slice}}, one XML per slice. entries: {"folder", "stem", "relpath", "doc"};
    sop_index: SOPInstanceUID -> slice dict with "patient" (None for a UID held by two files). An XML joins the slice
    whose UID equals its file stem; the slice's patient is the subject, and the folder's letter must agree. Of several
    XMLs for one slice, the one in the slice's own subject folder is kept, else the first folder in sorted order."""
    by_sop: dict[str, list[dict]] = defaultdict(list)
    for e in entries:
        if e["stem"] not in sop_index:
            stats["skip:xml_unmatched"] += 1
            continue
        sl = sop_index[e["stem"]]
        if sl is None:
            stats["skip:xml_sop_uid_ambiguous"] += 1
            continue
        subject = patient_subject(sl["patient"])
        if subject is None or subject[0] != e["folder"][0]:
            stats["skip:xml_folder_letter_differs_from_image_patient"] += 1
            continue
        if subject != e["folder"]:
            stats["xml_cross_filed"] += 1
        by_sop[e["stem"]].append(e)
    out = {}
    for sop, es in sorted(by_sop.items()):
        subject = patient_subject(sop_index[sop]["patient"])
        es = sorted(es, key=lambda e: (e["folder"] != subject, e["folder"]))
        if len(es) > 1:
            stats["xml_duplicates_dropped"] += len(es) - 1
            first = [o["box"] for o in es[0]["doc"]["objects"]]
            differ = sum([o["box"] for o in e["doc"]["objects"]] != first for e in es[1:])
            if differ:
                stats["xml_duplicates_dropped:boxes_differ"] += differ
        out[sop] = {**es[0], "slice": sop_index[sop]}
    return out


# ---- DICOM ----------------------------------------------------------------------------------------------------------
def slice_kind(modality, photometric, samples, image_type, iop) -> str:
    """'ct' (plain axial CT slice), 'fused_pet_ct' (fused PET/CT colour render tagged CT) or 'other:<why>'."""
    itype = " ".join(str(t) for t in (image_type or []))
    if str(modality or "") != "CT":
        return "other:modality"
    if str(photometric or "") != "MONOCHROME2" or int(samples or 1) != 1:
        return "fused_pet_ct" if "FUSED" in itype else "other:colour"
    if iop is None or len(iop) != 6:
        return "other:no_orientation"
    if np.abs(np.array([float(v) for v in iop]) - AXIAL).max() >= 1e-3:
        return "other:not_axial"
    return "ct"


def index_patient(job: dict) -> tuple[list[dict], dict]:
    """Header-only read of one patient's series: [{"uid", "files": [(sop, file, z, instance, kind, rows, cols)]}]."""
    import pydicom
    from pydicom.errors import InvalidDicomError
    stats, out = Counter(), []
    pdir = Path(job["dir"])
    for sdir in sorted(d for d in pdir.iterdir() if d.is_dir()):
        if not (sdir / ".done").exists():
            stats["skip:series_download_incomplete"] += 1
            continue
        files = []
        for f in sorted(sdir.glob("*.dcm")):
            try:
                ds = pydicom.dcmread(f, stop_before_pixels=True, specific_tags=HEADER_TAGS)
            except (InvalidDicomError, OSError, ValueError):
                stats["skip:dicom_unreadable"] += 1
                continue
            sop = str(ds.get("SOPInstanceUID") or "")
            if not sop or str(ds.get("PatientID", "")) != pdir.name or str(ds.get("SeriesInstanceUID", "")) != sdir.name:
                stats["skip:dicom_ids_differ_from_folders"] += 1
                continue
            ipp = ds.get("ImagePositionPatient")
            kind = slice_kind(ds.get("Modality"), ds.get("PhotometricInterpretation"), ds.get("SamplesPerPixel"),
                              ds.get("ImageType"), ds.get("ImageOrientationPatient"))
            files.append((sop, f.name, float(ipp[2]) if ipp and len(ipp) == 3 else None,
                          int(ds.get("InstanceNumber") or 0), kind, int(ds.get("Rows") or 0), int(ds.get("Columns") or 0)))
        out.append({"uid": sdir.name, "files": files})
    return out, dict(stats)


# ---- sampling and windows -------------------------------------------------------------------------------------------
def allocate(sizes: list[int], k: int) -> list[int]:
    """Round-robin share of k picks over series of sizes[i] slices (never more than a series has)."""
    alloc, left = [0] * len(sizes), min(max(0, k), sum(sizes))
    while left:
        for i, n in enumerate(sizes):
            if left and alloc[i] < n:
                alloc[i] += 1
                left -= 1
    return alloc


def spread(n: int, k: int, phase: float = 0.5) -> list[int]:
    """k of the indices 0..n-1 at int((j + phase) x n / k), j = 0..k-1 (all of them when n <= k); 0 <= phase < 1."""
    if n <= k:
        return list(range(n))
    return [int((j + phase) * n / k) for j in range(k)]


def sample_subject(series_sizes: list[int], k: int) -> list[list[int]]:
    """Per series (in the given order), the slice indices to take: a round-robin share of k, series i of m at phase
    (i + 0.5) / m, so sibling series of one scan contribute interleaved positions."""
    m = len(series_sizes)
    return [spread(n, a, (i + 0.5) / m) if a else [] for i, (n, a) in enumerate(zip(series_sizes, allocate(series_sizes, k)))]


def core_solid_fraction(hu: np.ndarray, box, solid_hu: float) -> float:
    """Fraction of the pixels in the central half (both axes) of an [x, y, w, h] box with HU >= solid_hu."""
    x, y, w, h = (float(v) for v in box)
    x0, y0 = int(round(x + w / 4)), int(round(y + h / 4))
    x1, y1 = max(int(round(x + 3 * w / 4)), x0 + 1), max(int(round(y + 3 * h / 4)), y0 + 1)
    core = hu[max(0, y0):y1, max(0, x0):x1]
    return float((core >= solid_hu).mean()) if core.size else 0.0


def choose_window(seed: str, solid: list[float], p: dict) -> tuple[str, list[float]]:
    """(kind, [center, width]) for one slice: lung with lung_window_prob, else mediastinal, but the lung window
    whenever some box is too little solid for [40, 350] (kind 'lung_subsolid'). Deterministic in seed."""
    rng = random.Random(seed)
    u, lung, med = rng.random(), rng.choice(p["ct_windows_lung"]), rng.choice(p["ct_windows_mediastinal"])
    if solid and min(solid) < p["mediastinal_min_solid"]:
        return "lung_subsolid", lung
    return ("lung", lung) if u < p["lung_window_prob"] else ("mediastinal", med)


def window_u8(hu: np.ndarray, center: float, width: float) -> np.ndarray:
    return (np.clip((hu - (center - width / 2)) / width, 0, 1) * 255).round().astype(np.uint8)


def _write_png(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(arr).save(tmp)
    os.replace(tmp, path)


def render_patient(job: dict) -> tuple[list[dict | None], dict]:
    """Window choice and cached PNG for each sampled slice of one patient (runs in a worker process)."""
    import pydicom
    from pydicom.errors import InvalidDicomError
    p, stats, out = job["params"], Counter(), []
    for sl in job["slices"]:
        path = Path(job["series_root"]) / job["patient"] / sl["series"] / sl["file"]
        try:
            ds = pydicom.dcmread(path)
            arr = ds.pixel_array
        except (InvalidDicomError, OSError, ValueError, AttributeError, NotImplementedError, RuntimeError):
            stats["skip:slice_unreadable"] += 1
            out.append(None)
            continue
        if arr.ndim != 2 or arr.shape != (sl["rows"], sl["cols"]):
            stats["skip:slice_pixel_shape"] += 1
            out.append(None)
            continue
        hu = arr.astype(np.float32) * float(ds.get("RescaleSlope", 1) or 1) + float(ds.get("RescaleIntercept", 0) or 0)
        solid = [core_solid_fraction(hu, b, p["solid_hu"]) for b in sl["boxes"]]
        kind, (c, w) = choose_window(f"{p['seed_key']}::{sl['series']}::{sl['sop']}", solid, p)
        stats[f"window:{kind}"] += 1
        ipath = Path(job["out_dir"]) / job["patient"] / sl["series"] / f"{Path(sl['file']).stem}_c{c:g}_w{w:g}.png"
        if not ipath.exists():
            _write_png(window_u8(hu, c, w), ipath)
            stats["slice_pngs_written"] += 1
        out.append({"image": str(ipath), "window": [c, w], "kind": kind})
    return out, dict(stats)


def _run(fn, jobs: list[dict], workers: int):
    """(job, fn(job)) in job order; at most 2 x workers jobs in flight, the rest cancelled on early exit."""
    if workers <= 1:
        for job in jobs:
            yield job, fn(job)
        return
    ex = ProcessPoolExecutor(max_workers=workers)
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


# ---- entry point ----------------------------------------------------------------------------------------------------
def _windows(v, name: str) -> list[list[float]]:
    out = [[float(c), float(w)] for c, w in (v or [])]
    if not out or any(w <= 0 for _, w in out):
        raise AdapterError(f"lung_pet_ct_dx: adapter_args.{name} must list [center, width > 0] pairs")
    return out


def _params(ctx: Context) -> dict:
    a = ctx.args
    p = {"max_slices_per_subject": int(a.get("max_slices_per_subject", 12)),
         "ct_windows_mediastinal": _windows(a.get("ct_windows_mediastinal", [[40, 350]]), "ct_windows_mediastinal"),
         "ct_windows_lung": _windows(a.get("ct_windows_lung", [[-700, 1400]]), "ct_windows_lung"),
         "lung_window_prob": float(a.get("lung_window_prob", 0.35)), "solid_hu": float(a.get("solid_hu", -100)),
         "mediastinal_min_solid": float(a.get("mediastinal_min_solid", 0.4)),
         "seed_key": (ctx.entry.get("source") or {}).get("download_group") or ctx.entry["id"]}
    if p["max_slices_per_subject"] < 1 or not 0 <= p["lung_window_prob"] <= 1 or not 0 <= p["mediastinal_min_solid"] <= 1:
        raise AdapterError("lung_pet_ct_dx: max_slices_per_subject >= 1 and lung_window_prob / mediastinal_min_solid "
                           "in [0, 1] are required")
    return p


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if not ctx.usable("train"):                    # no official split: every slice is train/val
        return
    p = _params(ctx)
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    label_values = {str(k): str(v) for k, v in (a.get("label_values") or {}).items()}
    if not label_values or not set(label_values.values()) <= natives:
        raise AdapterError("lung_pet_ct_dx: adapter_args.label_values must map subject letters / XML names to the "
                           "entry's natives")
    series_root = ctx.raw / a.get("series_root", "_fetch/tcia")
    ann_root = ctx.raw / a.get("annotation_root", "Annotation")
    skip = {str(s) for s in a.get("skip_subjects") or []}
    workers = max(1, min(MAX_WORKERS, int(a.get("workers", 8))))

    patients = []
    for d in sorted(x for x in series_root.iterdir() if x.is_dir()):
        subject = patient_subject(d.name)
        if subject is None:
            if not d.name.startswith("_"):
                ctx.stats["skip:image_folder_unrecognised"] += 1
            continue
        if subject in skip:
            ctx.stats["skip:image_folder_in_skip_subjects"] += 1
            continue
        if subject[0] not in label_values:
            ctx.stats[f"skip:subject_letter_not_a_label:{subject[0]}"] += 1
            continue
        patients.append(d)
    sop_index: dict[str, dict | None] = {}
    for job, (series, st) in _run(index_patient, [{"dir": str(d), "patient": d.name} for d in patients], workers):
        ctx.stats.update(st)
        for s in series:
            for sop, file, z, inst, kind, rows, cols in s["files"]:
                ctx.stats[f"dicom_files:{kind}"] += 1
                if sop in sop_index:
                    sop_index[sop] = None
                    ctx.stats["sop_uids_duplicated"] += 1
                    continue
                sop_index[sop] = {"patient": job["patient"], "series": s["uid"], "file": file, "z": z, "instance": inst,
                                  "kind": kind, "rows": rows, "cols": cols}

    entries = []
    for folder in sorted(x for x in ann_root.iterdir() if x.is_dir()):
        xmls = sorted(folder.glob("*.xml"))
        if folder.name in skip:
            ctx.stats["xml_skipped:skip_subjects"] += len(xmls)
            continue
        if not SUBJECT.match(folder.name):
            ctx.stats["xml_skipped:folder_unrecognised"] += len(xmls)
            continue
        for x in xmls:
            ctx.stats["xml_files_read"] += 1
            try:
                doc = parse_voc(x)
            except AdapterError:
                ctx.stats["skip:xml_unreadable"] += 1
                continue
            for o in doc["objects"]:
                verdict = name_check(o["name"], folder.name[0], label_values)
                if verdict != "ok":
                    ctx.stats[f"label_name_{verdict}:{folder.name[0]}:{o['name']}"] += 1
            entries.append({"folder": folder.name, "stem": x.stem, "relpath": x.relative_to(ctx.raw).as_posix(),
                            "doc": doc})
    chosen = select_annotations(entries, sop_index, ctx.stats)

    usable: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for sop, e in chosen.items():
        sl, doc = e["slice"], e["doc"]
        if sl["kind"] != "ct":
            ctx.stats[f"skip:xml_on_{sl['kind']}"] += 1
            continue
        if (doc["width"], doc["height"]) != (sl["cols"], sl["rows"]):
            ctx.stats["skip:xml_size_differs_from_slice"] += 1
            continue
        boxes = []
        for o in doc["objects"]:
            b = voc_to_xywh(o["box"], sl["cols"], sl["rows"])
            if b is None:
                ctx.stats["boxes_dropped:degenerate"] += 1
            else:
                boxes.append(b)
        if not boxes:
            ctx.stats["skip:xml_without_valid_box"] += 1
            continue
        ctx.stats["slices_usable"] += 1
        usable[sl["patient"]][sl["series"]].append({"sop": sop, "series": sl["series"], "file": sl["file"], "z": sl["z"],
                                                    "instance": sl["instance"], "rows": sl["rows"], "cols": sl["cols"],
                                                    "boxes": boxes, "annotation": e["relpath"]})
    jobs = []
    out_dir = ctx.raw / "_derived" / "slices"
    for pid in sorted(usable):
        groups = sorted(usable[pid].items(), key=lambda kv: (-len(kv[1]), kv[0]))
        ordered = [sorted(v, key=lambda s: (s["z"] is None, s["z"] or 0.0, s["instance"], s["file"])) for _, v in groups]
        picks = sample_subject([len(v) for v in ordered], p["max_slices_per_subject"])
        slices = [v[i] for v, idx in zip(ordered, picks) for i in idx]
        letter = label_values[patient_subject(pid)[0]]
        ctx.stats[f"subjects:{letter}"] += 1
        jobs.append({"patient": pid, "label": letter, "slices": slices, "params": p, "series_root": str(series_root),
                     "out_dir": str(out_dir)})
    rel_root = series_root.relative_to(ctx.raw).as_posix()
    for job, (res, st) in _run(render_patient, jobs, workers):
        ctx.stats.update(st)
        letter = job["label"]
        for sl, r in zip(job["slices"], res):
            if r is None:
                continue
            rec = ctx.record(Path(r["image"]), f"{rel_root}/{job['patient']}/{sl['series']}/{sl['file']}", "train",
                             group_override=job["patient"], labels=[letter], boxes=sl["boxes"],
                             box_labels=[letter] * len(sl["boxes"]), count=None, size=[sl["cols"], sl["rows"]])
            rec.update(series_uid=sl["series"], ct_window=r["window"], ct_window_kind=r["kind"],
                       annotation=sl["annotation"])
            yield rec
