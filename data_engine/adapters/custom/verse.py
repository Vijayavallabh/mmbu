"""VerSe adapter (registry entries verse_vertebrae and verse_fracture_grade; download_group verse). One module serves both
entries: adapter_args.mode (vertebrae | fracture) selects the label space. Both modes share the series checks, the volume
loading, the label-map clean-up and the display geometry; the rendering helpers come from spine_mets_ct_seg.

Layout (verified 2026-11-27; fetch_config verse.extract: only the listed members of the two official TRAINING zips were
range-fetched, fetch_lists/verse_members.py), below <raw> = /home/prachh/work/mmbu/raw/verse:
  dataset-verse19training/dataset-verse19training/{rawdata,derivatives}/sub-verseNNN/   67 subjects, 80 series
  dataset-verse20training/dataset-01training/{rawdata,derivatives}/sub-verseNNN/        51 subjects, 51 series
  rawdata/sub-<s>/sub-<s>[_split-verseNNN][_dir-<ax|iso|sag>]_ct.nii.gz (+ _ct.json); derivatives/sub-<s>/<same
  prefix>_seg-vert_msk.nii.gz (+ _seg-subreg_ctd.json). 12 VerSe 2019 subjects (sub-verse401 ... 415) hold 2-3 series each
  (entity split-verseNNN). The Glocker scans (sub-gl*) were never transferred; the validation and test zips were never refs.
Checks before any volume is opened: every subject folder must be on adapter_args.train_subjects of its edition, no subject
may sit in both editions, and a path below the raw dir matching adapter_args.never_open (validation, test, sub-gl*) raises
(names only). A series needs both files; the CT and mask must share shape and affine.

Volumes (nibabel, as_closest_canonical) become arrays (z, y, x): z inferior -> superior, y anterior -> posterior, x patient
right -> left (spine_mets_ct_seg's display convention); the CT is kept as int16 HU, cropped to the mask's bounding box plus
volume_margin_mm (the crop never decides what counts as beyond the scan: that uses the whole volume). Mask values must be
keys of adapter_args.level_names (1-25 and 28; README); anything else raises. Each series' levels get dense indices in
cranial -> caudal order C1 ... T12, T13, L1 ... L6, where T13 and L6 exist only when present, so a missing T13 or L6 is no gap.
Clean-up: (1) levels cut by the field of view are erased, staying visible but unlabelled (fov_cuts): VerSe labels partially
visible end vertebrae (19 of the 80 VerSe 2019 series have a level on the top or bottom slice), so a level on the scan's
first or last axial slice is erased when spine_mets_ct_seg.edge_truncation finds its body cut or the level small against its
neighbour (kept when only processes reach the slice); a level on an anterior, posterior or lateral face is erased only when
more than fov_face_max_frac of its voxels lie there (the narrow 40-66-slice sagittal series of VerSe 2019 clip
transverse-process tips: 0.03-0.9% of a level's voxels); (2) per level, the largest 26-connected component plus components
inside its bounding box grown by fragment_near_mm (spine_mets_ct_seg.clean_fragments).

Mode vertebrae (natives = mask values). A level name is answerable only where it can be counted from the image (registry
adapter_args.level_rule): from C1 at the skull base (top anchor: C1 labelled and >= anchor_view_mm of scan above it) or from
the sacrum (bottom anchor: the caudal-most labelled level is L5, or L6 when present, with >= anchor_view_mm of scan below it;
a series ending at L4 or L3 has no bottom anchor). In a series with T13, T13 and the levels above it are countable only from
C1 and L1-L5 only from the sacrum, so its runs are split between T13 and L1; a window holding L6 must also hold T12 (the
thoracolumbar junction), else it is skipped. Windows per contiguous run (spine_mets_ct_seg.choose_windows): the whole run
when its crop is at most max_aspect times taller than deep, else up to window_max levels from each usable anchor (plus the
whole run when the anchored windows leave levels uncovered and it is at most max_column_aspect). Each window is rendered on
sagittal planes through the median left-right centroid of its levels (plus sagittal_offsets_mm) and on the coronal plane
that cuts the most anchored vertebral bodies; on each plane, only contiguous parts that still start (end) at the window's
anchor with >= min_part_levels levels give a record. Records: label map (value = dense index + 1, mask_values -> natives),
labels = mask_labels = the levels shown, one box per level (sagittal: its body; coronal: its largest component), count None,
plus plane, levels, anchors. PNGs under <raw>/_derived/vertebrae/<series>/ (series = the split-verseNNN id of a
multi-series subject, else the subject id).

Mode fracture: see FRACTURE below (grading table adapter_args.grades_file; only training subjects' rows are read).

Groups: subject (sub-verseNNN; a multi-series subject is one group), merged across subjects whose mid-sagittal renders are
near-duplicates (long hash of mid_sagittal_thumb <= the vertebrae entry's near_dup_max_dist, union-find), in case a patient
returns under a second id. Both modes compute this over ALL training series (hashes cached in
<raw>/_derived/mid_sagittal_hashes.json), so a subject has the same group in both entries. Holdout: core's group hash keyed
by the download group 'verse', so a subject takes the same side in both entries. Series are processed by a process pool
(adapter_args.workers, capped at MAX_WORKERS = 6: the node is shared) and yielded in series order.
"""
from __future__ import annotations

import csv
import fnmatch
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

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.longhash_groups import link_pairs, union_groups
from data_engine.adapters.custom.spine_mets_ct_seg import (_posterior_limit, anchored_run, body_box, body_ranges,
                                                          choose_windows, clean_fragments, crop_box, cuts_body,
                                                          edge_truncation, erase_specks, extents, level_gaps,
                                                          level_profiles, plane, plane_spacing, runs, to_square,
                                                          vertebra_fields, window_u8)
from data_engine.guard import assert_not_quarantined

MODES = ("vertebrae", "fracture")
EDITIONS = ("verse19", "verse20")
MAX_WORKERS = 6
ORDER = list(range(1, 20)) + [28] + list(range(20, 26))       # mask values, cranial -> caudal (T13 = 28 after T12 = 19)
C1, T12, T13, L1, L5, L6 = 1, 19, 28, 20, 24, 25
OPTIONAL = (T13, L6)                                          # supernumerary levels: present or not, never a gap
VIEW_AXIS = {"axial": 0, "coronal": 1, "sagittal": 2}
SUBJECT = re.compile(r"^sub-(?P<s>verse\d{3})$")
MASK = re.compile(r"^sub-(?P<s>verse\d{3})(?:_split-(?P<series>verse\d{3}))?(?:_dir-(?P<dir>[a-z]+))?_seg-vert_msk\.nii\.gz$")


# ---- series discovery ---------------------------------------------------------------------------------------------
def check_never_open(raw: Path, patterns) -> None:
    """Raise when a file or folder name below the raw dir matches a never_open glob (names only: nothing is opened)."""
    for dirpath, dirnames, filenames in os.walk(raw):
        rel = Path(dirpath).relative_to(raw)
        if rel.parts and rel.parts[0] == "_derived":
            dirnames[:] = []
            continue
        for name in dirnames + filenames:
            r = (rel / name).as_posix()
            if any(fnmatch.fnmatch(r, p) or fnmatch.fnmatch(name, p) for p in patterns):
                raise AdapterError(f"verse: {r} matches adapter_args.never_open (validation/test/Glocker material must "
                                   "never be on disk)")


def list_series(raw: Path, roots: dict[str, str], train: dict[str, set[str]], excluded: set[str]) -> list[dict]:
    """[{edition, subject, series, ct, mask, rel}] of every training series, in edition and file order. Raises when a
    subject folder is not on its edition's training list, is a Glocker subject, or occurs in both editions."""
    out, seen = [], {}
    for ed in EDITIONS:
        root = raw / roots[ed]
        if not root.is_dir():
            raise AdapterError(f"verse: missing {root}")
        subs = sorted(p.name for p in (root / "derivatives").iterdir()) + sorted(p.name for p in (root / "rawdata").iterdir())
        for name in sorted(set(subs)):
            m = SUBJECT.match(name)
            sid = m["s"] if m else name.removeprefix("sub-")
            if sid in excluded or not m or sid not in train[ed]:
                raise AdapterError(f"verse: {ed} folder {name} is not a registry training subject")
            if sid in seen and seen[sid] != ed:
                raise AdapterError(f"verse: subject {sid} occurs in both editions")
            seen[sid] = ed
        for msk in sorted((root / "derivatives").glob("sub-*/*_seg-vert_msk.nii.gz")):
            m = MASK.match(msk.name)
            if not m or m["s"] != msk.parent.name.removeprefix("sub-"):
                raise AdapterError(f"verse: unexpected mask file {msk}")
            ct = root / "rawdata" / msk.parent.name / msk.name.replace("_seg-vert_msk.nii.gz", "_ct.nii.gz")
            out.append({"edition": ed, "subject": m["s"], "series": m["series"] or m["s"], "ct": str(ct),
                        "mask": str(msk), "rel": msk.relative_to(raw).as_posix()})
    missing = {ed: sorted(train[ed] - {s["subject"] for s in out if s["edition"] == ed}) for ed in EDITIONS}
    if any(missing.values()):
        raise AdapterError(f"verse: training subjects without a mask: {missing}")
    return out


# ---- volumes ------------------------------------------------------------------------------------------------------
def subject_order(present: set[int]) -> list[int]:
    """Mask values of a series in cranial -> caudal order; T13 and L6 only when present."""
    return [v for v in ORDER if v not in OPTIONAL or v in present]


def to_display(a: np.ndarray) -> np.ndarray:
    """RAS-canonical array (i -> R, j -> A, k -> S) to (z, y, x) = (inferior -> superior, anterior -> posterior,
    patient right -> left)."""
    return np.ascontiguousarray(a.transpose(2, 1, 0)[:, ::-1, ::-1])


def fov_cuts(lab: np.ndarray, order: list[int], p: dict, stats: Counter) -> dict[int, str]:
    """Erase (in place) the levels that the field of view cuts; returns {mask value: reason}. First or last axial slice
    (the scan's cranial / caudal end): spine_mets_ct_seg.edge_truncation decides, i.e. the level is cut when that slice
    holds >= edge_body_frac of its body's largest axial cross-section ('body_cut'), when no body is found ('no_body'), or
    when its volume is < edge_min_volume_ratio of its inner neighbour's ('small'); a level that touches the slice with
    processes only is kept. Anterior, posterior, left or right face (narrow in-plane coverage, e.g. the 40-slice sagittal
    VerSe 2019 series, clips transverse-process tips: 0.03-0.9% of a level's voxels on the face): cut when more than
    fov_face_max_frac of the level's voxels lie on the face."""
    names = {d + 1: p["level_names"][v] for d, v in enumerate(order)}
    cut: dict[int, str] = {}
    for k, toward in ((0, +1), (lab.shape[0] - 1, -1)):         # z ascends inferior -> superior
        for d in sorted({int(u) for u in np.unique(lab[k]) if u}):
            inner = d - toward if 1 <= d - toward <= len(order) else None
            why = edge_truncation(lab, d, k, inner, p["box_min_area"], p["edge_body_frac"], p["edge_min_volume_ratio"])
            if why is None:
                stats[f"vertebra_at_scan_end_kept:{names[d]}"] += 1
            else:
                cut[d] = f"scan_end_{why}"
    for ax in (1, 2):
        for k in (0, lab.shape[ax] - 1):
            face = np.take(lab, k, axis=ax)
            for d in sorted({int(u) for u in np.unique(face) if u} - set(cut)):
                if int((face == d).sum()) > p["fov_face_max_frac"] * int((lab == d).sum()):
                    cut[d] = "fov_face"
                else:
                    stats[f"vertebra_at_fov_face_kept:{names[d]}"] += 1
    out = {}
    for d, why in sorted(cut.items()):
        lab[lab == d] = 0
        out[order[d - 1]] = why
        stats[f"vertebra_cut:{why}:{names[d]}"] += 1
    return out


def load_series(ct_path: str, msk_path: str, p: dict, stats: Counter) -> dict | None:
    """CT (int16 HU) and dense level label map on one display grid, cropped to the mask plus volume_margin_mm, after the
    clean-up of the module docstring. None (with a skip stat) when the series cannot be used."""
    import nibabel as nib
    if not Path(ct_path).exists():
        stats["skip:ct_missing"] += 1
        return None
    ct, mk = nib.load(ct_path), nib.load(msk_path)
    if ct.shape != mk.shape or not np.allclose(ct.affine, mk.affine, atol=1e-3):
        stats["skip:ct_mask_geometry_differs"] += 1
        return None
    ctc, mkc = nib.as_closest_canonical(ct), nib.as_closest_canonical(mk)
    raw_lab = to_display(np.asanyarray(mkc.dataobj).astype(np.int16))
    values = {int(v) for v in np.unique(raw_lab) if v}
    unknown = sorted(values - set(p["level_names"]))
    if unknown:
        raise AdapterError(f"verse: {Path(msk_path).name}: mask values {unknown} are not in adapter_args.level_names")
    if not values:
        stats["skip:empty_mask"] += 1
        return None
    zooms = [float(z) for z in ctc.header.get_zooms()[:3]]
    spacing = (zooms[2], zooms[1], zooms[0])                    # (dz, dy, dx) of the display axes
    order = subject_order(values)
    dense = np.zeros(max(ORDER) + 1, np.uint8)
    for i, v in enumerate(order):
        dense[v] = i + 1
    lab = dense[raw_lab]
    del raw_lab
    full = lab.shape
    erased = fov_cuts(lab, order, p, stats)
    if not lab.any():
        stats["skip:no_complete_vertebra"] += 1
        return None
    # crop to the mask plus margin
    nz = np.nonzero(lab)
    lo = [max(0, int(a.min()) - math.ceil(p["volume_margin_mm"] / s)) for a, s in zip(nz, spacing)]
    hi = [min(n, int(a.max()) + 1 + math.ceil(p["volume_margin_mm"] / s)) for a, s, n in zip(nz, spacing, full)]
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    lab = np.ascontiguousarray(lab[sl])
    hu = to_display(np.asanyarray(ctc.dataobj, dtype=np.float32))[sl]
    hu = np.clip(np.round(hu), -32768, 32767).astype(np.int16)
    del ctc
    # (1) stray fragments
    lab, dropped = clean_fragments(lab, spacing, p["fragment_near_mm"])
    for v, n in dropped:
        stats["fragments_dropped"] += 1
        stats["fragment_voxels_dropped"] += n
    if not lab.any():
        stats["skip:no_complete_vertebra"] += 1
        return None
    return {"hu": hu, "lab": lab, "spacing": spacing, "order": order, "crop_lo": lo, "full": full, "erased": erased}


def beyond_mm(P: dict, prof: dict) -> dict[int, tuple[float, float]]:
    """Per dense level: (mm of scan above its top voxel, mm of scan below its bottom voxel), against the whole volume."""
    dz = P["spacing"][0]
    z0, nzf = P["crop_lo"][0], P["full"][0]
    return {v: ((nzf - 1 - (z0 + pr["z_range"][1])) * dz, (z0 + pr["z_range"][0]) * dz) for v, pr in prof.items()}


# ---- shared rendering ---------------------------------------------------------------------------------------------
def _write_png(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(np.ascontiguousarray(arr)).save(tmp)
    os.replace(tmp, path)


def _emit(p: dict, sid: str, key: str, img: np.ndarray, lm: np.ndarray | None, rel: str, fields: dict) -> dict:
    c, w = random.Random(f"{p['seed_key']}::{sid}::{key}").choice(p["ct_windows"])
    ipath = Path(p["out_dir"]) / sid / f"{key}.png"
    _write_png(window_u8(img, c, w), ipath)
    out = dict(fields, ct_window=[c, w])
    if lm is not None:
        mpath = ipath.with_name(f"{key}_mask.png")
        _write_png(lm.astype(np.uint8), mpath)
        out["mask"] = str(mpath)
    out.setdefault("size", [int(img.shape[1]), int(img.shape[0])])
    return {"image": str(ipath), "relpath": f"{rel}#{key}", "fields": out}


def _margins(a: int, b: int, top_anchor: bool, bottom_anchor: bool, gaps: set, p: dict) -> tuple[float, ...]:
    top = p["anchor_margin_mm"] if top_anchor else p["gap_margin_mm"] if a - 1 in gaps else p["margin_mm"]
    bottom = p["anchor_margin_mm"] if bottom_anchor else p["gap_margin_mm"] if b + 1 in gaps else p["margin_mm"]
    return top, bottom, p["margin_mm"], p["margin_mm"]


def level_runs(present: list[int], order: list[int]) -> list[list[int]]:
    """Contiguous runs of dense indices; in a series with T13, a run is split between T13 and L1 (T13 and above are
    countable only from C1, L1-L6 only from the sacrum)."""
    out = []
    for r in runs(present):
        if T13 in order and L1 in order:
            t13, l1 = order.index(T13), order.index(L1)
            if t13 in r and l1 in r:
                k = r.index(l1)
                out += [r[:k], r[k:]]
                continue
        out.append(r)
    return [r for r in out if r]


# ---- mode vertebrae -----------------------------------------------------------------------------------------------
def render_vertebrae(P: dict, sid: str, rel: str, p: dict, stats: Counter) -> list[dict]:
    lab, prof, order = P["lab"], P["profiles"], P["order"]
    names = {d: p["level_names"][v] for d, v in enumerate(order)}
    natives = {d: str(v) for d, v in enumerate(order)}
    present = sorted(prof)
    gaps = set(level_gaps(present))
    dz, dy, dx = P["spacing"]
    c1 = order.index(C1)
    last = order.index(L6) if L6 in order else order.index(L5)
    t12 = order.index(T12)
    l6 = order.index(L6) if L6 in order else None
    top_ok = c1 in prof and P["beyond_mm"][c1][0] >= p["anchor_view_mm"]
    bot_ok = last in prof and present[-1] == last and P["beyond_mm"][last][1] >= p["anchor_view_mm"]
    stats["series_anchor:" + ("+".join(n for n, ok in (("C1", top_ok), ("sacrum", bot_ok)) if ok) or "none")] += 1
    if not (top_ok or bot_ok):
        return []
    out, seen = [], set()
    for run3 in level_runs(present, order):
        top, bot = top_ok and run3[0] == c1, bot_ok and run3[-1] == last
        if not (top or bot):
            stats["runs_without_anchor"] += 1
            continue
        mt, mb, ml, mr = _margins(run3[0], run3[-1], top, bot, gaps, p)
        height = (max(prof[v]["z_range"][1] for v in run3) - min(prof[v]["z_range"][0] for v in run3) + 1) * dz + mt + mb
        depth = (max(prof[v]["y_range"][1] for v in run3) - min(prof[v]["y_range"][0] for v in run3) + 1) * dy + ml + mr
        for a, b in choose_windows(run3, top, bot, height / depth, p["window_max"], p["max_aspect"], p["max_column_aspect"]):
            levels = [v for v in run3 if a <= v <= b]
            if l6 is not None and l6 in levels and t12 not in levels:
                stats["windows_skipped:L6_without_T12"] += 1
                continue
            anchor_top, anchor_bot = top and a == c1, bot and b == last
            x_mid = float(np.median([prof[v]["centroid"][2] for v in levels]))
            planes = [("sagittal", int(round(x_mid + off / dx))) for off in p["sagittal_offsets_mm"]]
            first, last_ = (a if anchor_top else None), (b if anchor_bot else None)
            area = np.sum([prof[v]["coronal"] for v in levels], axis=0)
            scored = [(len(anchored_run(levels, {v for v in levels if cuts_body(P["body_y"][v], y, p["body_inset"])},
                                        first, last_)), int(area[y]), -y) for y in range(lab.shape[1])]
            best = max(scored)
            if best[0]:
                planes.append(("coronal", -best[2]))
            else:
                stats["coronal_skip:no_plane_through_anchor_body"] += 1
            for view, idx in planes:
                if not 0 <= idx < lab.shape[VIEW_AXIS[view]]:
                    continue
                lm_full = erase_specks(plane(lab, view, idx), p["speck_px"])
                ext = extents(lm_full)
                on = [v for v in levels if v + 1 in ext and prof[v][view][idx] >= p["min_fraction"] * prof[v][view].max()
                      and (view != "coronal" or cuts_body(P["body_y"][v], idx, p["body_inset"]))]
                for part in runs(on):
                    t_ok, b_ok = anchor_top and part[0] == a, anchor_bot and part[-1] == b
                    if not (t_ok or b_ok):
                        stats[f"{view}_parts_without_anchor"] += 1
                        continue
                    if len(part) < p["min_part_levels"]:
                        stats[f"{view}_parts_below_min_levels"] += 1
                        continue
                    if l6 is not None and l6 in part and t12 not in part:
                        stats[f"{view}_parts_skipped:L6_without_T12"] += 1
                        continue
                    key = f"{view[:3]}{idx:04d}_{names[part[0]]}-{names[part[-1]]}"
                    if key in seen:
                        continue
                    seen.add(key)
                    sp = plane_spacing(P["spacing"], view)
                    r0, r1, c0, c1_ = crop_box([ext[v + 1] for v in part], sp, lm_full.shape,
                                               _margins(part[0], part[-1], t_ok, b_ok, gaps, p))
                    lm = lm_full[r0:r1, c0:c1_]
                    lm = np.where(np.isin(lm, [v + 1 for v in part]), lm, 0).astype(np.uint8)
                    img, lm, mmpx = to_square(plane(P["hu"], view, idx)[r0:r1, c0:c1_].astype(np.float32), lm, sp)
                    lm = erase_specks(lm, p["speck_px"])
                    values = {v + 1: natives[v] for v in part}
                    max_cols = None
                    if view == "sagittal":
                        max_cols = {v + 1: _posterior_limit(P["body_y"].get(v), c0, sp[1], mmpx, p["body_tol_mm"])
                                    for v in part}
                    fields = vertebra_fields(lm, values, p["box_min_area"], p["body_min_frac"] if view == "sagittal"
                                             else None, max_cols, p["union_frac"])
                    if len(fields["mask_labels"]) != len(part):
                        stats["skip:window_level_lost_in_resampling"] += 1
                        continue
                    stats[f"records:{view}"] += 1
                    stats["levels_without_box"] += len(part) - len(fields["boxes"])
                    fields.update(plane=view, plane_index=idx, levels=[names[v] for v in part],
                                  anchors=[n for n, ok in (("C1", t_ok), ("sacrum", b_ok)) if ok])
                    out.append(_emit(p, sid, key, img, lm, rel, fields))
    return out


# ---- mode fracture ------------------------------------------------------------------------------------------------
FRACTURE = """Mode fracture: one record per graded thoracolumbar vertebra of a training subject: the sagittal plane through its
centroid (when it holds >= min_fraction of its largest sagittal cross-section), cropped to the levels within
fracture_window_half of it plus margin_mm; mask = that vertebra (value 1), box = its body (spine_mets_ct_seg.body_box),
label = its grade (grade_values). A graded level that the clean-up erased, or whose body gives no box, is counted and
skipped."""


def render_fracture(P: dict, sid: str, rel: str, grades: dict[str, str], p: dict, stats: Counter) -> list[dict]:
    lab, prof, order = P["lab"], P["profiles"], P["order"]
    names = {d: p["level_names"][v] for d, v in enumerate(order)}
    by_name = {n: d for d, n in names.items()}
    out = []
    sp = plane_spacing(P["spacing"], "sagittal")
    for level, native in sorted(grades.items(), key=lambda kv: ORDER.index(p["value_of"][kv[0]])):
        d = by_name.get(level)
        if d is None or d not in prof:
            why = "erased_at_scan_edge" if p["value_of"][level] in P["erased"] else "no_mask_in_series"
            stats[f"graded_level_skipped:{why}"] += 1
            continue
        pr = prof[d]
        i = int(round(pr["centroid"][2]))
        if pr["sagittal"][i] < p["min_fraction"] * pr["sagittal"].max():
            stats["skip:centroid_plane_below_min_fraction"] += 1
            continue
        lm_full = erase_specks(plane(lab, "sagittal", i), p["speck_px"])
        ext = extents(lm_full)
        if d + 1 not in ext:
            stats["skip:only_specks"] += 1
            continue
        near = [u for u in sorted(prof) if abs(u - d) <= p["fracture_window_half"] and u + 1 in ext]
        r0, r1, c0, c1 = crop_box([ext[u + 1] for u in near], sp, lm_full.shape, (p["margin_mm"],) * 4)
        tgt = (lm_full[r0:r1, c0:c1] == d + 1).astype(np.uint8)
        img, lm, mmpx = to_square(plane(P["hu"], "sagittal", i)[r0:r1, c0:c1].astype(np.float32), tgt, sp)
        lm = erase_specks(lm, p["speck_px"])
        box = body_box(lm == 1, p["box_min_area"], p["body_min_frac"],
                       _posterior_limit(P["body_y"].get(d), c0, sp[1], mmpx, p["body_tol_mm"]), p["union_frac"])
        if box is None:
            stats["skip:no_body_box"] += 1
            continue
        fields = {"labels": [], "boxes": [box], "box_labels": [native], "mask_values": {"1": native},
                  "mask_labels": [native], "count": None, "vertebra": level, "plane": "sagittal", "plane_index": i,
                  "levels_in_view": [names[u] for u in near]}
        out.append(_emit(p, sid, f"{level}_sag{i:04d}", img, lm, rel, fields))
        stats[f"records:{native}"] += 1
    return out


def read_grades(path: Path, a: dict, train: set[str], level_values: dict[str, int], stats: Counter) -> dict[str, dict]:
    """{subject or series id: {level name: native}} from the grading table. Only rows whose id is a training subject or
    one of its series (`train`) become entries; other rows are counted and never used. grades_format 'wide' (the VerSe
    table): one row per id (grades_id_column, prefixed with grades_id_prefix), one column per level name, a cell = grade
    code or empty (not graded); 'long': columns grades_columns {subject, level, grade}. A code mapped to null in
    grade_values is counted and skipped; an unknown code or level raises."""
    gv = {str(k): v for k, v in a["grade_values"].items()}
    out: dict[str, dict] = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f, delimiter=a.get("grades_delimiter", ",")))
    if a.get("grades_format", "long") == "wide":
        idc, prefix = a["grades_id_column"], a.get("grades_id_prefix", "")
        levels = [c for c in (rows[0] if rows else {}) if c != idc]
        bad = [c for c in levels if c not in level_values]
        if bad:
            raise AdapterError(f"verse: grading table columns {bad} are not level names")
        for row in rows:
            sid = prefix + str(row[idc]).strip()
            if sid in out:
                raise AdapterError(f"verse: grading table id {sid} repeated")
            if sid not in train:
                stats["grade_rows_not_training_subject"] += 1
                continue
            stats["grade_rows_training"] += 1
            out[sid] = {}
            for lv in levels:
                g = str(row[lv] or "").strip()
                if not g:
                    continue
                if g not in gv:
                    raise AdapterError(f"verse: grading table value {g!r} ({sid} {lv}) has no grade_values entry")
                if gv[g] is None:
                    stats[f"grade_cells_unmapped_code:{g}"] += 1
                    continue
                out[sid][lv] = gv[g]
        return out
    cols = a["grades_columns"]
    for row in rows:
        sid = str(row[cols["subject"]]).strip()
        sid = sid.removeprefix("sub-")
        if sid not in train:
            stats["grade_rows_not_training_subject"] += 1
            continue
        level = str(row[cols["level"]]).strip()
        if level not in level_values:
            raise AdapterError(f"verse: grading table level {level!r} is not a level name")
        g = str(row[cols["grade"]]).strip()
        if g not in gv:
            raise AdapterError(f"verse: grading table value {g!r} has no grade_values entry")
        if gv[g] is None:
            stats[f"grade_rows_unmapped:{g}"] += 1
            continue
        key = sid
        out.setdefault(key, {})
        if level in out[key] and out[key][level] != gv[g]:
            raise AdapterError(f"verse: {sid} {level} graded twice differently")
        out[key][level] = gv[g]
    return out


# ---- per series ---------------------------------------------------------------------------------------------------
THUMB_MARGIN_MM = 20


def mid_sagittal_thumb(ct_path: str, msk_path: str) -> np.ndarray:
    """Bone-window (400 / 1800 HU) sagittal plane through the median left-right position of the mask, cropped to the
    mask's craniocaudal and anteroposterior extent plus THUMB_MARGIN_MM, at square pixels: the series fingerprint of the
    cross-subject near-duplicate check (independent of the mode and of the clean-up parameters)."""
    import nibabel as nib
    ctc, mkc = nib.as_closest_canonical(nib.load(ct_path)), nib.as_closest_canonical(nib.load(msk_path))
    lab = to_display(np.asanyarray(mkc.dataobj).astype(np.int16))
    zooms = [float(z) for z in ctc.header.get_zooms()[:3]]
    spacing = (zooms[2], zooms[1], zooms[0])
    zz, yy, xx = np.nonzero(lab)
    x = int(round(float(np.median(xx))))
    hu = to_display(np.asanyarray(ctc.dataobj, dtype=np.float32))
    z0, z1 = (max(0, int(zz.min()) - round(THUMB_MARGIN_MM / spacing[0])),
              min(lab.shape[0], int(zz.max()) + 1 + round(THUMB_MARGIN_MM / spacing[0])))
    y0, y1 = (max(0, int(yy.min()) - round(THUMB_MARGIN_MM / spacing[1])),
              min(lab.shape[1], int(yy.max()) + 1 + round(THUMB_MARGIN_MM / spacing[1])))
    img = plane(hu[z0:z1, y0:y1], "sagittal", x)
    img, _, _ = to_square(img, np.zeros(img.shape, np.uint8), plane_spacing(spacing, "sagittal"))
    return window_u8(img, 400, 1800)


def _thumb_hash(job: dict) -> str:
    from data_engine.decontam.hashing import long_hash
    th = mid_sagittal_thumb(job["ct"], job["mask"])
    return np.packbits(long_hash(Image.fromarray(th).convert("RGB"))).tobytes().hex()


def series_hashes(series: list[dict], cache: Path, workers: int) -> dict[str, np.ndarray]:
    """{mask relpath: long hash of mid_sagittal_thumb} for every series with its CT on disk; cached per relpath with the
    CT and mask sizes and mtimes."""
    old = json.loads(cache.read_text()) if cache.exists() else {}
    have = [s for s in series if Path(s["ct"]).exists()]
    key = {}
    for s in have:
        a, b = os.stat(s["ct"]), os.stat(s["mask"])
        key[s["rel"]] = [a.st_size, a.st_mtime_ns, b.st_size, b.st_mtime_ns]
    todo = [s for s in have if (old.get(s["rel"]) or [None] * 4)[:4] != key[s["rel"]]]
    new = {s["rel"]: old[s["rel"]] for s in have if s not in todo}
    if todo:
        n = max(1, min(MAX_WORKERS, workers))
        if n == 1:
            got = [_thumb_hash(s) for s in todo]
        else:
            with ProcessPoolExecutor(n) as ex:
                got = list(ex.map(_thumb_hash, todo))
        for s, h in zip(todo, got):
            new[s["rel"]] = key[s["rel"]] + [h]
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_name(f".{cache.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(dict(sorted(new.items())), indent=0))
        os.replace(tmp, cache)
    return {r: np.unpackbits(np.frombuffer(bytes.fromhex(v[4]), np.uint8))[:1023].astype(bool) for r, v in new.items()}


def process_series(job: dict) -> tuple[list[dict], dict]:
    """Load, check and render one series (runs in a worker process)."""
    p, stats = job["params"], Counter()
    P = load_series(job["ct"], job["mask"], p, stats)
    if P is None:
        return [], dict(stats)
    prof = level_profiles(P["lab"])
    P["profiles"] = prof
    P["body_y"] = body_ranges(P["lab"], prof, p["box_min_area"])
    P["beyond_mm"] = beyond_mm(P, prof)
    stats["series_loaded"] += 1
    stats["vertebra_masks"] += len(prof)
    sid = job["series"]                          # output folder and window seed: unique per series (multi-series subjects)
    if p["mode"] == "vertebrae":
        return render_vertebrae(P, sid, job["rel"], p, stats), dict(stats)
    return render_fracture(P, sid, job["rel"], job["grades"], p, stats), dict(stats)


def _run(jobs: list[dict], workers: int):
    """(job, process_series(job)) in job order; at most 2 x workers series in flight."""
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


def _params(ctx: Context, natives: set[str], src: dict) -> dict:
    a = ctx.args
    level_names = {int(k): str(v) for k, v in (a.get("level_names") or src["level_names"]).items()}
    if set(level_names) != set(ORDER):
        raise AdapterError("verse: adapter_args.level_names must name the mask values 1-25 and 28")
    p = {"mode": a["mode"], "level_names": level_names, "value_of": {n: v for v, n in level_names.items()},
         "volume_margin_mm": float(a.get("volume_margin_mm", 40)), "fragment_near_mm": float(a.get("fragment_near_mm", 10)),
         "edge_body_frac": float(a.get("edge_body_frac", 0.2)),
         "edge_min_volume_ratio": float(a.get("edge_min_volume_ratio", 0.6)),
         "fov_face_max_frac": float(a.get("fov_face_max_frac", 0.02)),
         "body_tol_mm": float(a.get("body_tol_mm", 5)), "union_frac": float(a.get("union_frac", 0.25)),
         "min_fraction": float(a.get("min_fraction", 0.3)), "box_min_area": int(a.get("box_min_area", 64)),
         "speck_px": int(a.get("speck_px", 20)),
         "ct_windows": [[float(c), float(w)] for c, w in a.get("ct_windows", [[400, 1800]])],
         "margin_mm": float(a.get("margin_mm", 20)), "anchor_margin_mm": float(a.get("anchor_margin_mm", 30)),
         "anchor_view_mm": float(a.get("anchor_view_mm", 25)), "gap_margin_mm": float(a.get("gap_margin_mm", 3)),
         "window_max": int(a.get("window_max", 12)), "max_aspect": float(a.get("max_aspect", 2.5)),
         "body_min_frac": float(a.get("body_min_frac", 0.5)), "body_inset": float(a.get("body_inset", 0.2)),
         "min_part_levels": int(a.get("min_part_levels", 3)),
         "max_column_aspect": float(a.get("max_column_aspect", 6.0)),
         "sagittal_offsets_mm": [float(x) for x in a.get("sagittal_offsets_mm", [-5, 0, 5])],
         "fracture_window_half": int(a.get("fracture_window_half", 2)),
         "seed_key": (ctx.entry.get("source") or {}).get("download_group") or ctx.entry["id"],
         "out_dir": str(ctx.raw / "_derived" / a["mode"])}
    if p["volume_margin_mm"] < max(p["margin_mm"], p["anchor_margin_mm"]):
        raise AdapterError("verse: volume_margin_mm must cover every crop margin")
    if p["mode"] == "vertebrae" and {str(v) for v in level_names} != natives:
        raise AdapterError("verse: mode vertebrae natives must be the mask values of level_names")
    return p


def train_lists(ctx: Context) -> tuple[dict[str, set[str]], set[str], dict]:
    """Training subject lists of the vertebrae entry (verse_fracture_grade reads them from verse_vertebrae)."""
    a = ctx.args
    src = a
    if not isinstance(a.get("train_subjects"), dict):
        from data_engine.registry.ledger import load_entries
        src = load_entries()[a.get("subjects_from", "verse_vertebrae")]["adapter_args"]
    train = {ed: set(src["train_subjects"][ed]) for ed in EDITIONS}
    return train, set(src["excluded_subjects"]), src


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    if a.get("mode") not in MODES:
        raise AdapterError(f"verse: adapter_args.mode must be one of {MODES}, not {a.get('mode')!r}")
    assert_not_quarantined(ctx.raw)
    train, excluded, src = train_lists(ctx)
    check_never_open(ctx.raw, src.get("never_open") or [])
    if not ctx.usable("train"):                  # every series is official training material
        return
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    p = _params(ctx, natives, src)
    series = list_series(ctx.raw, src["roots"], train, excluded)
    grades = {}
    if p["mode"] == "fracture":
        gv = {str(k): v for k, v in a["grade_values"].items()}
        if {v for v in gv.values() if v is not None} != natives:
            raise AdapterError("verse: fracture grade_values must map onto the registry natives")
        keys = {s["subject"] for s in series} | {s["series"] for s in series}      # training subjects and their series ids
        grades = read_grades(ctx.raw / a["grades_file"], a, keys, p["value_of"], ctx.stats)
    jobs = []
    for s in series:
        job = dict(s, params=p)
        if p["mode"] == "fracture":
            g = grades.get(s["series"]) or grades.get(s["subject"])      # a subject's grades apply to each of its series
            if not g:
                ctx.stats["series_without_grades"] += 1
                continue
            job["grades"] = {lv: n for lv, n in g.items() if lv in set(a["levels"])}
        jobs.append(job)
    workers = max(1, min(MAX_WORKERS, int(a.get("workers", MAX_WORKERS))))
    results = []
    for job, (recs, st) in _run(jobs, workers):
        ctx.stats.update(st)
        results.append((job, recs))
    # groups: subjects, merged over near-duplicate mid-sagittal renders of different subjects. Computed over ALL training
    # series in both modes (cached hashes), so a subject gets the same group, hence the same holdout side, in both entries.
    hashes = series_hashes(series, ctx.raw / "_derived" / "mid_sagittal_hashes.json", workers)
    subj_of = {s["rel"]: s["subject"] for s in series}
    pairs = [(x, y, d) for x, y, d in link_pairs(hashes, float(src["near_dup_max_dist"])) if subj_of[x] != subj_of[y]]
    ctx.stats["near_dup_series_pairs_across_subjects"] += len(pairs)
    sg = union_groups(set(subj_of.values()), [(subj_of[x], subj_of[y]) for x, y, _ in pairs])
    for job, recs in results:
        g = sg[job["subject"]]
        if g != job["subject"]:
            ctx.stats["series_in_merged_subject_groups"] += 1
        for r in recs:
            yield ctx.record(Path(r["image"]), r["relpath"], "train", group_override=g, edition=job["edition"],
                             subject=job["subject"], series=job["series"], **r["fields"])
