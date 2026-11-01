"""LIDC-IDRI adapter (registry entries lidc_idri_nodule and lidc_idri_diagnosis, and the DRAFT lidc_idri_malignancy;
download_group lidc_idri). One module serves the three entries: adapter_args.mode (nodule | diagnosis | malignancy)
selects the label space, and each entry emits only its own labels. All modes share the XML selection, the reader
consensus, the slice sampling and the rendered slice PNGs, so a slice looks identical and carries the same nodule boxes
in every entry. The consensus/sampling/window args must therefore be kept identical across the lidc_idri_* YAMLs.

Layout (verified 2026-10-18) under <raw> = /home/prachh/work/mmbu/raw/lidc_idri:
  _fetch/tcia_manifest/<PatientID>/<SeriesInstanceUID>/NNNNNNNN.dcm   1,018 CT series of 1,010 patients (8 patients have
      two scans), each with a .done marker ({"PatientID", "Modality": "CT", "ImageCount"}); 512 x 512, uncompressed,
      square pixels, one Modality/PixelSpacing/RescaleSlope per series. 1,004 series are head-first/feet-first supine
      with ImageOrientationPatient [1,0,0,0,1,0] (stored array = radiological display); 14 are head-first prone (HFP)
      with [-1,0,0,0,-1,0] and are rotated by 180 degrees (image and labels alike) into radiological display.
  tcia-lidc-xml/{157,185,...,189}/NNN.xml   1,036 CT reads (root <LidcReadMessage>, 'Second unblinded read') and 283
      radiograph reads (<IdriReadMessage>, 'CXR read'; never used). 161-resubmitted-correction-3-9-12.xml (root) is the
      corrected read of LIDC-IDRI-0101 and supersedes tcia-lidc-xml/157/161.xml (adapter_args.xml_corrections: the
      original holds an extra 23-slice outline that the correction removes). The other duplicates (6 series in 188/ and
      189/, 2-6 files each) hold identical reading sessions; differing duplicates without a listed correction would
      drop the series. Every one of the 1,018 series has exactly one selected XML.
  _downloads/tcia-diagnosis-data-2012-04-20.xls   BIFF8 workbook (read by the minimal reader below, no xls library),
      sheet 'Diagnosis Truth': 157 patients, patient-level and Nodule 1-5 diagnosis codes with the legend in the header.

XML marks (LIDC XML documentation): per reading session (one radiologist; 4 per scan, 3 for LIDC-IDRI-0700),
<unblindedReadNodule> with roi (imageSOP_UID, imageZposition, inclusion, edgeMap xCoord/yCoord = pixel column/row)
and <nonNodule> with one locus. An unblindedReadNodule whose rois hold more than one edgeMap point is a 'nodule > or
=3 mm' (outlined); one with a single point is a 'nodule <3 mm'; a nonNodule is a 'non-nodule > or =3 mm'. The two
point-only categories have no outline, so they never become boxes or masks: they are only counted (stats
'unused:...'), and the nodule entry has no records for them.
Slices: a mark is placed on the slice whose SOPInstanceUID equals its imageSOP_UID; failing that, on the one slice
within adapter_args.z_tol_mm of imageZposition (counted). A reading session none of whose SOP UIDs belongs to the
series is placed by z only when every one of its marks matches exactly one slice: 9 sessions (LIDC-IDRI-0017 x2, 0365
x4, 0659 x3) cite SOP UIDs found nowhere in the collection, yet all 137 of their marks match a slice of their series
exactly. Otherwise the session reads another scan and is dropped whole (LIDC-IDRI-0566: sessions 5-8 of 188/011.xml
cite a scan that is not in the collection and match no slice by z).
Outline pixels (adapter_args.contour_pixels: exclude): LIDC readers drew the outline just outside the nodule. Measured
on 300 solid-nodule outlines in 118 series (2026-10-18): median HU core 21, first interior ring -242, edgeMap pixels
-567, first exterior ring -750, second ring -802, i.e. the edgeMap pixels sit at 28% of the lung-to-core step, outside
the half-maximum edge. So a contour's area is its polygon interior without the chain pixels; inclusion=FALSE contours
(holes; 1,011 of 1,013 lie inside an inclusion contour of the same slice) subtract their own interior.

Consensus (registry: 'nodule > or =3 mm' marked by >= 2 of the 4 readers): the outlined marks of different readers
are linked when their outlined voxel sets have IoU >= link_min_iou or their centroids are closer than link_dist_factor
x the sum of their equivalent-sphere radii; links are merged by complete linkage in order of IoU (then distance), and
never put two marks of one reader into one cluster. A cluster with >= min_readers readers is a consensus nodule. Its
mask on a slice holds the pixels included by >= max(mask_min_readers, ceil(mask_agreement x readers)) of its readers
(for 2-4 readers: >= 2 readers, i.e. the intersection for 2, the majority for 3, half for 4).
Sampling: per consensus nodule, the slices whose consensus area is >= min_area_px form its extent; up to
max_slices_per_nodule of them are taken at the centres of equal parts of the extent (all of them for short extents).
Records are slices (nodule mode) or nodule-slices (diagnosis, malignancy). On a slice, every consensus nodule with
>= min_area_px consensus pixels is labelled (label map value 1, one box around its consensus pixels). A slice is
'complete' when no consensus nodule is present below min_area_px and every reader outline of any 'nodule > or =3 mm'
on it (consensus or not) touches the labelled pixels; only complete slices carry boxes and a count (detection,
counting). Other slices keep the mask only (grounded_mask), because they show an outlined finding without a box.
Windows: CT -> HU (RescaleSlope/Intercept) -> 8 bit with a window drawn per slice (seeded by download group, series
and SOP UID, so every entry renders a slice identically): one of ct_windows (lung, [center, width]) or, with
mediastinal_prob, one of ct_windows_mediastinal, but only when every labelled nodule on the slice has median HU >=
mediastinal_min_hu (a ground-glass nodule would turn black). Slice PNGs are cached under
<raw>/_derived/slices/<PatientID>/<SeriesUID>/<file>_c<center>_w<width>[_rot180].png (written once by atomic rename,
the window is part of the name); nodule-mode label maps are rewritten (atomically) on every run under
<raw>/_derived/masks/<entry id>/.

Modes:
  nodule      one record per sampled slice: label 'nodule > or =3 mm' (mask, and boxes + count when complete).
  diagnosis   nodule-level codes of the 'Diagnosis Truth' sheet (label_values; drop_values = 0 'Unknown'). The sheet has
              no nodule coordinates, so a patient is used only when it lists exactly one nodule diagnosis, has exactly
              one CT series, and that series has exactly one consensus nodule; records are that nodule's sampled slices
              with its box. The header legend is checked against label_values at run time.
  malignancy  (draft entry) per consensus nodule, the median of its readers' <malignancy> ratings (1-5), kept only when
              it is unambiguous: >= min_readers ratings, and for an even count the two middle ratings agree.
Splits and groups: LIDC has no official split, so every series is train/val (split.use) and the holdout comes from
core's group hash over the patient ID (group = LIDC-IDRI-NNNN, both scans of a two-scan patient together). The hash
is keyed by download_group, so all lidc_idri_* entries hold out the same patients. Series are processed by a process
pool over patients (adapter_args.workers, capped at 12: the node is shared) and yielded in sorted order.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import random
import re
import struct
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image, ImageDraw

from data_engine.adapters.core import AdapterError, Context
from data_engine.guard import assert_not_quarantined

MODES = ("nodule", "diagnosis", "malignancy")
MAX_WORKERS = 12
PATIENT = re.compile(r"^LIDC-IDRI-\d{4}$")
BIG = "nodule > or =3 mm"
SMALL = "nodule <3 mm"
NON_NODULE = "non-nodule > or =3 mm"
AXIAL = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
AXIAL_ROT180 = (-1.0, 0.0, 0.0, 0.0, -1.0, 0.0)
EMPTY = np.zeros(0, np.int64)


# ---- XML ------------------------------------------------------------------------------------------------------------
def _tag(e: ET.Element) -> str:
    return e.tag.rsplit("}", 1)[-1]


def _kids(e: ET.Element, name: str) -> list[ET.Element]:
    return [c for c in e if _tag(c) == name]


def _text(e: ET.Element | None, name: str) -> str | None:
    for c in (e if e is not None else []):
        if _tag(c) == name:
            return (c.text or "").strip()
    return None


def _num(s: str | None) -> float | None:
    try:
        return float(s) if s not in (None, "") else None
    except ValueError:
        return None


def _point(e: ET.Element) -> tuple[int, int] | None:
    x, y = _num(_text(e, "xCoord")), _num(_text(e, "yCoord"))
    return None if x is None or y is None else (int(round(x)), int(round(y)))


def xml_header(path: Path) -> tuple[str, str | None]:
    """(root element name, CT SeriesInstanceUid or None), read incrementally up to the end of the ResponseHeader."""
    root, uid = "", None
    try:
        for event, el in ET.iterparse(path, events=("start", "end")):
            if event == "start":
                root = root or _tag(el)
                continue
            if _tag(el) == "SeriesInstanceUid":
                uid = (el.text or "").strip() or None
                break
            if _tag(el) == "ResponseHeader":
                break
    except ET.ParseError:
        return "", None
    return root, uid


def parse_read_message(source) -> dict:
    """A CT read (<LidcReadMessage>) -> {"series": uid, "sessions": [{"radiologist", "nodules", "non_nodules"}]} with
    nodule = {"id", "characteristics": {name: int}, "rois": [{"sop", "z", "inclusion", "points": [(x, y), ...]}]} and
    non_nodule = {"id", "sop", "z", "point": (x, y) | None}; x = pixel column, y = pixel row."""
    root = ET.parse(source).getroot()
    if _tag(root) != "LidcReadMessage":
        raise AdapterError(f"lidc_idri: not a CT read message (root <{_tag(root)}>)")
    hdr = next(iter(_kids(root, "ResponseHeader")), None)
    out = {"series": _text(hdr, "SeriesInstanceUid"), "sessions": []}
    for s in _kids(root, "readingSession"):
        sess = {"radiologist": _text(s, "servicingRadiologistID"), "nodules": [], "non_nodules": []}
        for n in _kids(s, "unblindedReadNodule"):
            chars = {}
            for block in _kids(n, "characteristics"):
                for c in block:
                    v = _num((c.text or "").strip())
                    if v is not None:
                        chars[_tag(c)] = int(v)
            rois = []
            for roi in _kids(n, "roi"):
                pts = [p for p in (_point(em) for em in _kids(roi, "edgeMap")) if p is not None]
                rois.append({"sop": _text(roi, "imageSOP_UID"), "z": _num(_text(roi, "imageZposition")),
                             "inclusion": (_text(roi, "inclusion") or "TRUE").upper() != "FALSE", "points": pts})
            sess["nodules"].append({"id": _text(n, "noduleID"), "characteristics": chars, "rois": rois})
        for nn in _kids(s, "nonNodule"):
            loci = _kids(nn, "locus")
            sess["non_nodules"].append({"id": _text(nn, "nonNoduleID"), "sop": _text(nn, "imageSOP_UID"),
                                        "z": _num(_text(nn, "imageZposition")),
                                        "point": _point(loci[0]) if loci else None})
        out["sessions"].append(sess)
    return out


def is_outlined(nodule: dict) -> bool:
    """'nodule > or =3 mm': some roi has more than one edgeMap point; a single point marks a 'nodule <3 mm'."""
    return any(len(r["points"]) > 1 for r in nodule["rois"])


def session_signature(parsed: dict) -> str:
    return hashlib.sha1(json.dumps(parsed["sessions"], sort_keys=True).encode()).hexdigest()


def select_xml(raw: Path, paths: list[Path], corrections: dict, stats: Counter) -> dict[str, Path]:
    """SeriesInstanceUid -> the CT read to use. Radiograph reads are skipped. A file listed in `corrections` ({correcting
    file: superseded file}, relative to raw) replaces the file it corrects; other duplicates must be identical reads."""
    fixes = {raw / k: raw / v for k, v in (corrections or {}).items()}
    if set(fixes) - set(paths):
        stats["xml_correction_files_missing"] += len(set(fixes) - set(paths))
    by_series: dict[str, list[Path]] = defaultdict(list)
    for p in paths:
        root, uid = xml_header(p)
        if root != "LidcReadMessage":
            stats[f"xml_skipped:{root or 'unparsed'}"] += 1
        elif not uid:
            stats["xml_skipped:no_series_uid"] += 1
        else:
            by_series[uid].append(p)
    chosen: dict[str, Path] = {}
    for uid, ps in sorted(by_series.items()):
        ps = sorted(set(ps))
        fix = [p for p in ps if p in fixes]
        if fix:
            if len(fix) > 1 or fixes[fix[0]] not in ps:
                raise AdapterError(f"lidc_idri: correction {[str(p) for p in fix]} does not pair with the file it "
                                   f"supersedes for series {uid}")
            chosen[uid] = fix[0]
            stats["xml_corrections_applied"] += 1
        elif len(ps) == 1:
            chosen[uid] = ps[0]
        elif len({session_signature(parse_read_message(p)) for p in ps}) == 1:
            chosen[uid] = ps[0]
            stats["xml_identical_duplicates_ignored"] += len(ps) - 1
        else:
            stats["skip:series_with_conflicting_xml"] += 1
    return chosen


# ---- DICOM ----------------------------------------------------------------------------------------------------------
def orientation(iop) -> str:
    v = np.array([float(x) for x in iop])
    if v.shape == (6,) and np.abs(v - AXIAL).max() < 1e-3:
        return "axial"
    if v.shape == (6,) and np.abs(v - AXIAL_ROT180).max() < 1e-3:
        return "rot180"
    return "other"


def series_index(series_dir: Path) -> dict:
    """Header-only read of a series: slices sorted by z (then InstanceNumber), geometry, or {"error": reason}."""
    import pydicom
    slices, geo = [], None
    for p in sorted(series_dir.glob("*.dcm")):
        ds = pydicom.dcmread(p, stop_before_pixels=True)
        if str(ds.get("Modality", "")) != "CT":
            return {"error": "non_ct_slice"}
        ipp, iop, ps = ds.get("ImagePositionPatient"), ds.get("ImageOrientationPatient"), ds.get("PixelSpacing")
        if not (ipp and iop and ps):
            return {"error": "slice_without_geometry"}
        g = (orientation(iop), round(float(ps[0]), 5), round(float(ps[1]), 5), int(ds.Rows), int(ds.Columns))
        if geo is None:
            geo = g
        elif g != geo:
            return {"error": "mixed_geometry"}
        slices.append({"sop": str(ds.SOPInstanceUID), "z": float(ipp[2]), "file": p.name,
                       "instance": int(ds.get("InstanceNumber") or 0)})
    if not slices:
        return {"error": "no_slices"}
    slices.sort(key=lambda s: (s["z"], s["instance"], s["file"]))
    return {"slices": slices, "orientation": geo[0], "spacing": (geo[1], geo[2]), "shape": (geo[3], geo[4])}


def locate_sessions(sessions: list[dict], slices: list[dict], z_tol: float, stats: Counter) -> list[dict | None]:
    """Per session, {id(mark): slice index} for its rois and non-nodule loci, or None for a read of another scan.
    Marks are placed by SOP UID, else by the unique slice within z_tol of imageZposition (counted). A session none of
    whose SOP UIDs is in the series is placed by z only when EVERY mark matches exactly one slice (a read of this scan
    with stale UIDs: LIDC-IDRI-0017, 0365, 0659); otherwise it reads another scan and is dropped (LIDC-IDRI-0566)."""
    sop_pos = {s["sop"]: i for i, s in enumerate(slices)}
    zs = np.array([s["z"] for s in slices])

    def by_z(m: dict) -> np.ndarray:
        return np.flatnonzero(np.abs(zs - m["z"]) <= z_tol) if m["z"] is not None else EMPTY

    out: list[dict | None] = []
    for sess in sessions:
        marks = [r for n in sess["nodules"] for r in n["rois"]] + list(sess["non_nodules"])
        if marks and not any(m["sop"] in sop_pos for m in marks):
            hits = [by_z(m) for m in marks]
            if all(len(h) == 1 for h in hits):
                stats["sessions_placed_by_z:no_sop_uid_in_series"] += 1
                stats["marks_placed_by_z"] += len(marks)
                out.append({id(m): int(h[0]) for m, h in zip(marks, hits)})
            else:
                stats["sessions_dropped:read_of_another_scan"] += 1
                out.append(None)
            continue
        where = {}
        for m in marks:
            if m["sop"] in sop_pos:
                where[id(m)] = sop_pos[m["sop"]]
                continue
            hits = by_z(m)
            if len(hits) == 1:
                where[id(m)] = int(hits[0])
                stats["marks_placed_by_z"] += 1
            else:
                stats["marks_unplaced:" + ("ambiguous_z" if len(hits) else "no_slice")] += 1
        out.append(where)
    return out


# ---- outlines, marks and consensus ------------------------------------------------------------------------------------
def contour_pixels(points: list[tuple[int, int]], shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """(area enclosed by one closed edgeMap chain, chain included; the chain pixels) as sorted flat ids row*width+col."""
    h, w = shape
    xs = np.array([p[0] for p in points], np.int64)
    ys = np.array([p[1] for p in points], np.int64)
    x0, y0 = max(0, int(xs.min()) - 1), max(0, int(ys.min()) - 1)
    x1, y1 = min(w, int(xs.max()) + 2), min(h, int(ys.max()) + 2)
    if x1 <= x0 or y1 <= y0:
        return EMPTY, EMPTY
    im = Image.new("L", (x1 - x0, y1 - y0), 0)
    rel = [(int(x) - x0, int(y) - y0) for x, y in zip(xs, ys)]
    draw = ImageDraw.Draw(im)
    if len(rel) >= 2:
        draw.polygon(rel, fill=1, outline=1)
    else:
        draw.point(rel, fill=1)
    yy, xx = np.nonzero(np.asarray(im))
    area = np.unique((yy + y0) * w + (xx + x0))
    ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    return area, np.unique(ys[ok] * w + xs[ok])


@dataclass
class Mark:
    """One reader's outline of one 'nodule > or =3 mm' over all its rois, on the series' slice indices."""
    reader: int
    nid: str
    malignancy: int | None
    mask: dict[int, np.ndarray]          # slice -> flat pixel ids of the nodule area (contour convention, holes removed)
    outline: dict[int, np.ndarray]       # slice -> flat pixel ids enclosed by its inclusion chains, chains included


def build_mark(reader: int, nodule: dict, where: dict, shape: tuple[int, int], include_chain: bool,
               stats: Counter) -> Mark:
    inc_area, inc_mask, exc_mask = defaultdict(list), defaultdict(list), defaultdict(list)
    for roi in nodule["rois"]:
        z = where.get(id(roi))
        if z is None:
            continue
        if len(roi["points"]) < 2:
            stats["single_point_rois_of_outlined_nodules_ignored"] += 1
            continue
        area, chain = contour_pixels(roi["points"], shape)
        region = area if include_chain else np.setdiff1d(area, chain, assume_unique=True)
        if roi["inclusion"]:
            inc_area[z].append(area)
            inc_mask[z].append(region)
        else:
            exc_mask[z].append(region)
    mask, outline = {}, {}
    for z in sorted(set(exc_mask) - set(inc_area)):
        stats["exclusion_rois_without_inclusion_ignored"] += len(exc_mask[z])
    for z in sorted(inc_area):
        outline[z] = np.unique(np.concatenate(inc_area[z]))
        m = np.unique(np.concatenate(inc_mask[z]))
        if exc_mask.get(z):
            m = np.setdiff1d(m, np.unique(np.concatenate(exc_mask[z])), assume_unique=True)
        if m.size:
            mask[z] = m
    rating = nodule["characteristics"].get("malignancy")
    return Mark(reader, nodule.get("id") or "", rating, mask, outline)


def _geometry(m: Mark, shape: tuple[int, int], spacing: tuple[float, float], z_mm: np.ndarray, dz: float):
    """(3D voxel ids of the outline, centroid in mm, equivalent-sphere radius in mm)."""
    h, w = shape
    zs = sorted(m.outline)
    if not zs:
        return EMPTY, np.zeros(3), 0.0
    vox = np.concatenate([z * h * w + m.outline[z] for z in zs])
    ids = np.concatenate([m.outline[z] for z in zs])
    zz = np.concatenate([np.full(len(m.outline[z]), z_mm[z]) for z in zs])
    c = np.array([float(np.mean(ids % w)) * spacing[1], float(np.mean(ids // w)) * spacing[0], float(np.mean(zz))])
    r = (3.0 * len(vox) * spacing[0] * spacing[1] * dz / (4.0 * math.pi)) ** (1.0 / 3.0)
    return vox, c, r


def cluster_marks(marks: list[Mark], shape: tuple[int, int], spacing: tuple[float, float], z_mm: np.ndarray,
                  link_min_iou: float, link_dist_factor: float) -> list[list[int]]:
    """Group marks of different readers that outline the same nodule: candidate links (IoU of the outlined voxels >=
    link_min_iou, or centroid distance <= link_dist_factor x (r_a + r_b)) are merged in order of IoU, then distance, by
    complete linkage (every cross pair linked) and never with two marks of one reader in a cluster."""
    zsorted = np.sort(z_mm)
    dz = float(np.median(np.diff(zsorted))) if len(zsorted) > 1 else 1.0
    dz = dz if dz > 0 else 1.0
    geo = [_geometry(m, shape, spacing, z_mm, dz) for m in marks]
    cand = []
    for i, j in itertools.combinations(range(len(marks)), 2):
        if marks[i].reader == marks[j].reader:
            continue
        (vi, ci, ri), (vj, cj, rj) = geo[i], geo[j]
        d = float(np.linalg.norm(ci - cj))
        inter = np.intersect1d(vi, vj, assume_unique=True).size if vi.size and vj.size else 0
        iou = inter / (vi.size + vj.size - inter) if inter else 0.0
        if (iou > 0 and iou >= link_min_iou) or d <= link_dist_factor * (ri + rj):
            cand.append((-iou, d, i, j))
    cand.sort()
    linked = {(i, j) for _, _, i, j in cand} | {(j, i) for _, _, i, j in cand}
    member = {i: frozenset([i]) for i in range(len(marks))}
    for _, _, i, j in cand:
        a, b = member[i], member[j]
        if a == b or {marks[k].reader for k in a} & {marks[k].reader for k in b}:
            continue
        if all((x, y) in linked for x in a for y in b):
            for k in a | b:
                member[k] = a | b
    clusters = {c for c in member.values()}
    return sorted((sorted(c) for c in clusters), key=lambda c: (min(min(marks[k].outline, default=0) for k in c), c))


def consensus_mask(marks: list[Mark], min_readers: int, agreement: float) -> dict[int, np.ndarray]:
    """slice -> flat ids included by >= max(min_readers, ceil(agreement x len(marks))) of the marks."""
    need = max(int(min_readers), math.ceil(agreement * len(marks) - 1e-9), 1)
    out = {}
    for z in sorted(set().union(*[m.mask.keys() for m in marks])):
        parts = [m.mask[z] for m in marks if z in m.mask]
        if len(parts) < need:
            continue
        u, n = np.unique(np.concatenate(parts), return_counts=True)
        keep = u[n >= need]
        if keep.size:
            out[z] = keep
    return out


def sample_slices(extent: list[int], k: int) -> list[int]:
    """Up to k slices of a sorted extent, at the centres of k equal parts (the whole extent when it is short)."""
    n = len(extent)
    if n <= k:
        return list(extent)
    return [extent[int((j + 0.5) * n / k)] for j in range(k)]


def median_rating(ratings: list[int | None], min_ratings: int) -> tuple[int | None, str]:
    """(median, reason): the median of the valid 1-5 ratings when unambiguous (>= min_ratings ratings; for an even count
    the two middle ratings must agree), else (None, why)."""
    r = sorted(x for x in ratings if isinstance(x, int) and 1 <= x <= 5)
    if len(r) < max(1, min_ratings):
        return None, "too_few_ratings"
    mid = len(r) // 2
    if len(r) % 2 == 0 and r[mid - 1] != r[mid]:
        return None, "ambiguous_median"
    return r[mid], "ok"


def _box(ids: np.ndarray, shape: tuple[int, int], rot180: bool) -> list[float]:
    h, w = shape
    ys, xs = ids // w, ids % w
    if rot180:
        ys, xs = h - 1 - ys, w - 1 - xs
    return [float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)]


def _write_png(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(arr).save(tmp)
    os.replace(tmp, path)


# ---- per-series worker ------------------------------------------------------------------------------------------------
def process_series(job: dict) -> tuple[dict | None, dict]:
    """Consensus nodules, sampled slices and rendered PNGs of one series (runs in a worker process)."""
    import pydicom
    p, stats = job["params"], Counter()
    try:
        parsed = parse_read_message(job["xml"])
    except (ET.ParseError, AdapterError):
        stats["skip:xml_unreadable"] += 1
        return None, dict(stats)
    if parsed["series"] != job["series"]:
        stats["skip:xml_series_mismatch"] += 1
        return None, dict(stats)
    index = series_index(Path(job["series_dir"]))
    if "error" in index:
        stats[f"skip:series_{index['error']}"] += 1
        return None, dict(stats)
    if index["orientation"] == "other":
        stats["skip:series_not_axial"] += 1
        return None, dict(stats)
    rot = index["orientation"] == "rot180"
    if rot:
        stats["series_rotated_180_prone"] += 1
    slices, shape, spacing = index["slices"], index["shape"], index["spacing"]
    z_mm = np.array([s["z"] for s in slices])
    where = locate_sessions(parsed["sessions"], slices, p["z_tol_mm"], stats)
    kept = [(k, s, w) for k, (s, w) in enumerate(zip(parsed["sessions"], where)) if w is not None]
    stats[f"series_readers:{len(kept)}"] += 1
    marks: list[Mark] = []
    for k, sess, wh in kept:
        for n in sess["nodules"]:
            if not is_outlined(n):
                stats[f"unused:{SMALL} (point-only marks)"] += 1
                continue
            stats[f"marks:{BIG}"] += 1
            m = build_mark(k, n, wh, shape, p["contour_pixels"] == "include", stats)
            if not m.outline:
                stats["marks_without_placed_outline"] += 1
                continue
            marks.append(m)
        stats[f"unused:{NON_NODULE} (point-only marks)"] += len(sess["non_nodules"])
    clusters = cluster_marks(marks, shape, spacing, z_mm, p["link_min_iou"], p["link_dist_factor"])
    nodules = []
    for c in clusters:
        stats[f"clusters_with_readers:{len(c)}"] += 1
        if len(c) < p["min_readers"]:
            continue
        cons = consensus_mask([marks[k] for k in c], p["mask_min_readers"], p["mask_agreement"])
        extent = [z for z in sorted(cons) if cons[z].size >= p["min_area_px"]]
        if not extent:
            stats["consensus_nodules_without_mask"] += 1
        nodules.append({"key": f"n{len(nodules) + 1:02d}", "readers": len(c), "cons": cons,
                        "ratings": [marks[k].malignancy for k in c],
                        "picks": sample_slices(extent, p["max_slices_per_nodule"])})
    stats["consensus_nodules"] += len(nodules)
    chosen = sorted({z for n in nodules for z in n["picks"]})
    h, w = shape
    out_slices = {}
    for z in chosen:
        present = [(n["key"], n["cons"][z]) for n in nodules if z in n["cons"]]
        visible = [(key, ids) for key, ids in present if ids.size >= p["min_area_px"]]
        label = np.unique(np.concatenate([ids for _, ids in visible]))
        complete = len(visible) == len(present) and all(
            np.intersect1d(m.outline[z], label, assume_unique=True).size for m in marks if z in m.outline)
        s = slices[z]
        ds = pydicom.dcmread(Path(job["series_dir"]) / s["file"])
        hu = ds.pixel_array.astype(np.float32).ravel() * float(ds.get("RescaleSlope", 1) or 1) \
            + float(ds.get("RescaleIntercept", 0) or 0)
        rng = random.Random(f"{p['seed_key']}::{job['series']}::{s['sop']}")
        u, lung, med = rng.random(), rng.choice(p["ct_windows"]), rng.choice(p["ct_windows_mediastinal"] or [None])
        med_hu = {key: float(np.median(hu[ids])) for key, ids in visible}
        solid = all(v >= p["mediastinal_min_hu"] for v in med_hu.values())
        use_med = med is not None and solid and u < p["mediastinal_prob"]
        c, wd = med if use_med else lung
        stats["window:" + ("mediastinal" if use_med else "lung")] += 1
        stem = f"{Path(s['file']).stem}_c{c:g}_w{wd:g}{'_rot180' if rot else ''}"
        ipath = Path(job["out_dir"]) / job["patient"] / job["series"] / f"{stem}.png"
        if not ipath.exists():
            img = (np.clip((hu.reshape(h, w) - (c - wd / 2)) / wd, 0, 1) * 255).round().astype(np.uint8)
            _write_png(np.ascontiguousarray(img[::-1, ::-1] if rot else img), ipath)
            stats["slice_pngs_written"] += 1
        mpath = None
        if job.get("mask_dir"):
            lm = np.zeros(h * w, np.uint8)
            lm[label] = 1
            lm = lm.reshape(h, w)
            mpath = Path(job["mask_dir"]) / job["patient"] / job["series"] / f"{Path(s['file']).stem}.png"
            _write_png(np.ascontiguousarray(lm[::-1, ::-1] if rot else lm), mpath)
        stats["slices_complete" if complete else "slices_mask_only"] += 1
        out_slices[z] = {"image": str(ipath), "mask": str(mpath) if mpath else None, "file": s["file"],
                         "complete": complete, "window": [c, wd], "median_hu": med_hu,
                         "boxes": {key: _box(ids, shape, rot) for key, ids in visible}}
    res = {"size": [w, h], "slices": out_slices, "cluster_sizes": [len(c) for c in clusters],
           "nodules": [{k: n[k] for k in ("key", "readers", "ratings", "picks")} for n in nodules]}
    return res, dict(stats)


def _run(jobs: list[dict], workers: int):
    """(job, process_series(job)) in job order; at most 2 x workers series in flight, the rest cancelled on early exit."""
    if workers <= 1:
        for job in jobs:
            yield job, process_series(job)
        return
    ex = ProcessPoolExecutor(max_workers=workers)
    try:
        it = iter(jobs)
        pending = deque((job, ex.submit(process_series, job)) for job in itertools.islice(it, 2 * workers))
        while pending:
            job, fut = pending.popleft()
            res = fut.result()
            nxt = next(it, None)
            if nxt is not None:
                pending.append((nxt, ex.submit(process_series, nxt)))
            yield job, res
    finally:
        ex.shutdown(wait=True, cancel_futures=True)


# ---- legacy .xls (BIFF8 in an OLE2 compound file) ---------------------------------------------------------------------
def _cfb_stream(data: bytes, names: tuple[str, ...]) -> bytes:
    """The first stream named in `names` from an OLE2 compound file (FAT and mini-FAT chains)."""
    if data[:8] != b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1":
        raise AdapterError("lidc_idri: not an OLE2 compound file")
    ssz = 1 << struct.unpack_from("<H", data, 30)[0]
    mssz = 1 << struct.unpack_from("<H", data, 32)[0]
    n_fat, dir_start = struct.unpack_from("<I", data, 44)[0], struct.unpack_from("<I", data, 48)[0]
    cutoff, minifat_start, _, difat_start, n_difat = struct.unpack_from("<IIIII", data, 56)
    per = ssz // 4

    def sector(i: int) -> bytes:
        return data[(i + 1) * ssz:(i + 2) * ssz]

    def chain(start: int, table: list[int]) -> list[int]:
        out, s = [], start
        while s < 0xFFFFFFFA:
            if len(out) > len(table) or s >= len(table):
                raise AdapterError("lidc_idri: broken sector chain in compound file")
            out.append(s)
            s = table[s]
        return out

    difat = list(struct.unpack_from("<109I", data, 76))
    s = difat_start
    for _ in range(n_difat):
        vals = struct.unpack(f"<{per}I", sector(s))
        difat += vals[:-1]
        s = vals[-1]
    fat: list[int] = []
    for s in difat[:n_fat]:
        fat += struct.unpack(f"<{per}I", sector(s))
    dirdata = b"".join(sector(s) for s in chain(dir_start, fat))
    entries = []
    for off in range(0, len(dirdata) - 127, 128):
        e = dirdata[off:off + 128]
        nlen = struct.unpack_from("<H", e, 64)[0]
        entries.append((e[:max(0, nlen - 2)].decode("utf-16-le", "replace"), e[66], *struct.unpack_from("<II", e, 116)))
    for name in names:
        for ename, etype, start, size in entries:
            if etype != 2 or ename != name:
                continue
            if size >= cutoff:
                return b"".join(sector(s) for s in chain(start, fat))[:size]
            mini = b"".join(sector(s) for s in chain(entries[0][2], fat))
            mfat: list[int] = []
            for s in chain(minifat_start, fat):
                mfat += struct.unpack(f"<{per}I", sector(s))
            return b"".join(mini[s * mssz:(s + 1) * mssz] for s in chain(start, mfat))[:size]
    raise AdapterError(f"lidc_idri: no stream {names} in compound file")


class _Segments:
    """Byte reader over a record and its CONTINUE records (BIFF8 SST): a string's characters may continue in the next
    record, which then starts with a fresh compression flag byte."""

    def __init__(self, segs: list[bytes]):
        self.segs, self.i, self.p = segs, 0, 0

    def _left(self) -> int:
        return len(self.segs[self.i]) - self.p

    def read(self, n: int) -> bytes:
        out = bytearray()
        while n:
            if self._left() == 0:
                self.i, self.p = self.i + 1, 0
                continue
            k = min(n, self._left())
            out += self.segs[self.i][self.p:self.p + k]
            self.p, n = self.p + k, n - k
        return bytes(out)

    def chars(self, n: int, wide: int) -> str:
        out = []
        while n:
            if self._left() == 0:
                self.i += 1
                wide, self.p = self.segs[self.i][0] & 1, 1
            size = 2 if wide else 1
            k = min(n, self._left() // size)
            if k == 0:
                raise AdapterError("lidc_idri: character split across BIFF records")
            out.append(self.segs[self.i][self.p:self.p + k * size].decode("utf-16-le" if wide else "latin-1"))
            self.p, n = self.p + k * size, n - k
        return "".join(out)


def rk_value(v: int) -> float:
    """BIFF RK number: bit 0 = divided by 100, bit 1 = 30-bit signed integer, else the top 30 bits of a double."""
    if v & 2:
        x = float(struct.unpack("<i", struct.pack("<I", v))[0] >> 2)
    else:
        x = struct.unpack("<d", struct.pack("<Q", (v & 0xFFFFFFFC) << 32))[0]
    return x / 100 if v & 1 else x


def read_xls(path: Path, sheet: str) -> dict[tuple[int, int], str | float]:
    """Cells {(row, col): text | number} of one worksheet of a BIFF8 workbook (strings, numbers, RK, formula results)."""
    wb = _cfb_stream(Path(path).read_bytes(), ("Workbook", "Book"))
    recs, pos = [], 0
    while pos + 4 <= len(wb):
        t, n = struct.unpack_from("<HH", wb, pos)
        recs.append((t, pos, wb[pos + 4:pos + 4 + n]))
        pos += 4 + n
    sheets, sst = {}, []
    for k, (t, _, d) in enumerate(recs):
        if t == 0x0085:                                    # BOUNDSHEET
            cch, flags = d[6], d[7]
            nm = d[8:8 + cch * (2 if flags & 1 else 1)].decode("utf-16-le" if flags & 1 else "latin-1")
            sheets[nm] = struct.unpack_from("<I", d, 0)[0]
        elif t == 0x00FC:                                  # SST (+ CONTINUE)
            segs = [d] + [c for _, _, c in itertools.takewhile(lambda r: r[0] == 0x003C, recs[k + 1:])]
            r = _Segments(segs)
            _, unique = struct.unpack("<II", r.read(8))
            for _ in range(unique):
                cch, flags = struct.unpack("<HB", r.read(3))
                runs = struct.unpack("<H", r.read(2))[0] if flags & 8 else 0
                ext = struct.unpack("<I", r.read(4))[0] if flags & 4 else 0
                sst.append(r.chars(cch, flags & 1))
                r.read(4 * runs + ext)
    if sheet not in sheets:
        raise AdapterError(f"lidc_idri: no worksheet {sheet!r} in {path.name} (has {sorted(sheets)})")
    start = next(k for k, (_, pos, _) in enumerate(recs) if pos == sheets[sheet])
    cells: dict[tuple[int, int], str | float] = {}
    pending = None
    for t, _, d in recs[start + 1:]:
        if t == 0x000A:                                    # EOF of the sheet substream
            break
        if t == 0x00FD:                                    # LABELSST
            r_, c_, _, i = struct.unpack_from("<HHHI", d)
            cells[(r_, c_)] = sst[i]
        elif t == 0x0203:                                  # NUMBER
            r_, c_, _, v = struct.unpack_from("<HHHd", d)
            cells[(r_, c_)] = v
        elif t == 0x027E:                                  # RK
            r_, c_, _, v = struct.unpack_from("<HHHI", d)
            cells[(r_, c_)] = rk_value(v)
        elif t == 0x00BD:                                  # MULRK
            r_, c0 = struct.unpack_from("<HH", d)
            for j in range((len(d) - 6) // 6):
                cells[(r_, c0 + j)] = rk_value(struct.unpack_from("<I", d, 4 + 6 * j + 2)[0])
        elif t == 0x0204:                                  # LABEL
            r_, c_, _, cch, flags = struct.unpack_from("<HHHHB", d)
            cells[(r_, c_)] = d[9:9 + cch * (2 if flags & 1 else 1)].decode("utf-16-le" if flags & 1 else "latin-1")
        elif t == 0x0006:                                  # FORMULA: cached result
            r_, c_, _ = struct.unpack_from("<HHH", d)
            res = d[6:14]
            if res[6:8] != b"\xff\xff":
                cells[(r_, c_)] = struct.unpack("<d", res)[0]
            elif res[0] == 0:
                pending = (r_, c_)                         # string result follows in a STRING record
        elif t == 0x0207 and pending is not None:          # STRING
            cch, flags = struct.unpack_from("<HB", d)
            cells[pending] = d[3:3 + cch * (2 if flags & 1 else 1)].decode("utf-16-le" if flags & 1 else "latin-1")
            pending = None
    return cells


def legend(header: str) -> dict[str, str]:
    """'0=Unknown\\n1=benign ...\\n3 = malignant metastatic)' -> {'0': 'Unknown', '1': 'benign ...', ...}."""
    out = {}
    for line in str(header).splitlines():
        m = re.match(r"^\s*(\d+)\s*=\s*(.*?)\s*\)?\s*$", line)
        if m:
            out[m.group(1)] = re.sub(r"\s+", " ", m.group(2)).strip()
    return out


def read_diagnosis(path: Path, sheet: str, label_values: dict[str, str], drop_values: list[str]) -> dict[str, list]:
    """Patient -> [(nodule number, code), ...] for the non-empty nodule-level diagnosis cells of the sheet. The header
    legend of every 'Nodule k Diagnosis at the Nodule Level' column must list each label_values code with its native."""
    cells = read_xls(path, sheet)
    header = {c: str(v) for (r, c), v in cells.items() if r == 0}
    pid_col = [c for c, v in header.items() if v.strip() == "TCIA Patient ID"]
    nod_cols = {int(m.group(1)): c for c, v in header.items()
                if (m := re.match(r"^\s*Nodule\s+(\d+)\s*\n\s*Diagnosis at the Nodule Level", v))}
    if len(pid_col) != 1 or not nod_cols:
        raise AdapterError(f"lidc_idri: unexpected header in {path.name}/{sheet}")
    for k, c in nod_cols.items():
        leg = legend(header[c])
        for code, native in label_values.items():
            if leg.get(str(code)) != native:
                raise AdapterError(f"lidc_idri: Nodule {k} legend has {leg.get(str(code))!r} for code {code}, "
                                   f"adapter_args.label_values says {native!r}")
        for code in drop_values:
            if str(code) not in leg:
                raise AdapterError(f"lidc_idri: drop value {code} is not in the Nodule {k} legend")
    out: dict[str, list] = {}
    for r in range(1, max(r for r, _ in cells) + 1):
        pid = str(cells.get((r, pid_col[0]), "")).strip()
        if not pid:
            continue
        if not PATIENT.match(pid) or pid in out:
            raise AdapterError(f"lidc_idri: bad or repeated patient id {pid!r} in {path.name}")
        vals = []
        for k, c in sorted(nod_cols.items()):
            v = cells.get((r, c))
            if v is not None and str(v).strip() != "":
                vals.append((k, str(int(float(v))) if isinstance(v, float) else str(v).strip()))
        out[pid] = vals
    return out


# ---- entry point ------------------------------------------------------------------------------------------------------
def _params(ctx: Context) -> dict:
    a = ctx.args
    p = {"min_readers": int(a.get("min_readers", 2)), "link_min_iou": float(a.get("link_min_iou", 0.1)),
         "link_dist_factor": float(a.get("link_dist_factor", 1.0)),
         "mask_min_readers": int(a.get("mask_min_readers", 2)), "mask_agreement": float(a.get("mask_agreement", 0.5)),
         "contour_pixels": a.get("contour_pixels", "exclude"), "z_tol_mm": float(a.get("z_tol_mm", 0.05)),
         "min_area_px": int(a.get("min_area_px", 9)), "max_slices_per_nodule": int(a.get("max_slices_per_nodule", 5)),
         "ct_windows": [list(map(float, x)) for x in a.get("ct_windows", [[-600, 1500]])],
         "ct_windows_mediastinal": [list(map(float, x)) for x in a.get("ct_windows_mediastinal", [[40, 400], [50, 350]])],
         "mediastinal_prob": float(a.get("mediastinal_prob", 0.4)),
         "mediastinal_min_hu": float(a.get("mediastinal_min_hu", -50)),
         "seed_key": (ctx.entry.get("source") or {}).get("download_group") or ctx.entry["id"]}
    if p["contour_pixels"] not in ("exclude", "include"):
        raise AdapterError("lidc_idri: adapter_args.contour_pixels must be exclude or include")
    if p["min_readers"] < 2 or p["mask_min_readers"] < 1 or not p["ct_windows"]:
        raise AdapterError("lidc_idri: min_readers must be >= 2, mask_min_readers >= 1 and ct_windows non-empty")
    return p


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    mode = a.get("mode")
    if mode not in MODES:
        raise AdapterError(f"lidc_idri: adapter_args.mode must be one of {MODES}, not {mode!r}")
    assert_not_quarantined(ctx.raw)
    if not ctx.usable("train"):                    # no official split: every series is train/val
        return
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    label_values = {str(k): v for k, v in (a.get("label_values") or {}).items()}
    if mode == "nodule" and BIG not in natives:
        raise AdapterError(f"lidc_idri: {BIG!r} is not a label of {ctx.entry['id']}")
    if mode == "diagnosis" and (not label_values or not set(label_values.values()) <= natives):
        raise AdapterError("lidc_idri: diagnosis mode needs label_values naming the entry's labels")
    if mode == "malignancy" and not {str(k) for k in range(1, 6)} <= natives:
        raise AdapterError("lidc_idri: malignancy mode needs the natives '1'..'5'")
    params = _params(ctx)
    xml_paths = sorted(ctx.raw.glob(a.get("xml_glob", "tcia-lidc-xml/*/*.xml")))
    xml_paths += [ctx.raw / x for x in a.get("xml_extra") or [] if (ctx.raw / x).exists()]
    chosen = select_xml(ctx.raw, xml_paths, a.get("xml_corrections") or {}, ctx.stats)
    series: dict[str, tuple[str, Path]] = {}
    for d in sorted((ctx.raw / a.get("series_root", "_fetch/tcia_manifest")).glob("LIDC-IDRI-*/*")):
        if not d.is_dir() or not PATIENT.match(d.parent.name):
            continue
        if not (d / ".done").exists():
            ctx.stats["skip:series_download_incomplete"] += 1
            continue
        series[d.name] = (d.parent.name, d)
    for key, n in (("skip:series_without_xml", len(set(series) - set(chosen))),
                   ("xml_without_series", len(set(chosen) - set(series)))):
        if n:
            ctx.stats[key] += n
    usable = sorted(set(series) & set(chosen), key=lambda u: (series[u][0], u))
    ct_per_patient = Counter(series[u][0] for u in usable)
    diagnosis: dict[str, str] = {}
    if mode == "diagnosis":
        drop = [str(v) for v in a.get("drop_values") or []]
        table = read_diagnosis(ctx.raw / a["diagnosis_table"], a.get("diagnosis_sheet", "Diagnosis Truth"),
                               label_values, drop)
        for pid, vals in sorted(table.items()):
            why = None
            if not vals:
                why = "no_nodule_level_diagnosis"
            elif len(vals) > 1:
                why = "several_diagnosed_nodules"
            elif vals[0][1] in drop:
                why = f"code_{vals[0][1]}_dropped"
            elif vals[0][1] not in label_values:
                why = f"unknown_code_{vals[0][1]}"
            elif ct_per_patient[pid] != 1:
                why = f"ct_series_{ct_per_patient[pid]}"
            if why:
                ctx.stats[f"diagnosis_skip:{why}"] += 1
            else:
                diagnosis[pid] = label_values[vals[0][1]]
    out_dir = ctx.raw / "_derived" / "slices"
    mask_dir = ctx.raw / "_derived" / "masks" / ctx.entry["id"] if mode == "nodule" else None
    jobs = [{"patient": series[u][0], "series": u, "series_dir": str(series[u][1]), "xml": str(chosen[u]),
             "params": params, "out_dir": str(out_dir), "mask_dir": str(mask_dir) if mask_dir else None}
            for u in usable if mode != "diagnosis" or series[u][0] in diagnosis]
    workers = max(1, min(MAX_WORKERS, int(a.get("workers", 8))))
    for job, (res, st) in _run(jobs, workers):
        ctx.stats.update(st)
        if res is None:
            continue
        pid = job["patient"]
        rel = Path(job["series_dir"]).relative_to(ctx.raw).as_posix()
        if mode == "nodule":
            for z, sl in sorted(res["slices"].items()):
                boxes = [b for _, b in sorted(sl["boxes"].items())] if sl["complete"] else []
                rec = ctx.record(Path(sl["image"]), f"{rel}/{sl['file']}", "train", group_override=pid,
                                 labels=[BIG], boxes=boxes, box_labels=[BIG] * len(boxes), mask=sl["mask"],
                                 mask_values={"1": BIG}, mask_labels=[BIG],
                                 count=len(boxes) if sl["complete"] else None, size=res["size"])
                rec.update(series_uid=job["series"], ct_window=sl["window"], nodules=sorted(sl["boxes"]))
                yield rec
            continue
        targets = []
        if mode == "diagnosis":
            if len(res["nodules"]) != 1:
                ctx.stats[f"diagnosis_skip:consensus_nodules_{len(res['nodules'])}"] += 1
                continue
            targets = [(res["nodules"][0], diagnosis[pid])]
        else:
            for n in res["nodules"]:
                m, why = median_rating(n["ratings"], params["min_readers"])
                ctx.stats[f"malignancy:{why}"] += 1
                if m is not None:
                    targets.append((n, str(m)))
        for n, label in targets:
            if not n["picks"]:
                ctx.stats[f"{mode}_skip:nodule_without_slice"] += 1
                continue
            ctx.stats[f"{mode}_nodules:{label}"] += 1
            for z in n["picks"]:
                sl = res["slices"][z]
                box = sl["boxes"][n["key"]]
                rec = ctx.record(Path(sl["image"]), f"{rel}/{sl['file']}#{n['key']}", "train", group_override=pid,
                                 labels=[label], boxes=[box], box_labels=[label], count=None, size=res["size"])
                rec.update(series_uid=job["series"], ct_window=sl["window"], nodule=n["key"], readers=n["readers"])
                yield rec
