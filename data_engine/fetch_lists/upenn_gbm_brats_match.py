"""Pixel check of the UPENN-GBM scans against the BraTS 2021 training volumes and the cached MSD Task01 training cases
(upenn_gbm_brats_match.json beside this file), the evidence the upenn_gbm_* adapters pin next to the brain-tumour
crosswalk.

  uv run python -m data_engine.fetch_lists.upenn_gbm_brats_match [--workers 12]
  (reads raw/upenn_gbm, raw/brats2021 and compact/msd_task01_braintumour; never writes outside this folder)

Why: every patient must be on one train/holdout side in every brain-tumour entry (brats2021*, msd_task01_braintumour,
ucsf_pdgm_*, upenn_gbm_*). The pinned crosswalk (brain_tumour_crosswalk.json) gives that side for the 447 UPENN-GBM
baseline scans that TCIA's BraTS2021_MappingToTCIA.xlsx maps to a BraTS2021 ID (its upenn_id). But BraTS 2021 also holds
115 UPenn cases labelled 'UPENN-GBM_Additional' without any TCIA PatientID (two of them are msd_task01_braintumour
scans), and 164 UPENN-GBM baseline scans have no mapping. A UPENN-GBM patient that is also a BraTS 2021 or MSD Task01
case under an unmapped ID would take a hash side in upenn_gbm_* and possibly the other side there. So every UPENN-GBM
scan on disk (the baseline scans some upenn_gbm_* entry uses) is compared with every BraTS 2021 Task 1 training volume
on disk (1,251 cases; the validation cohort's images were never fetched) and with every kept MSD Task01 training case
of the msd_task01_braintumour compact cache (read-only; MSD's raw is released and its imagesTs were never extracted).

Method. BraTS: both releases are skull-stripped and on the SRI24 grid at 1 mm (240 x 240 x 155, axis codes LPS, one
affine), so per scan and sequence (T1, T1Gd, T2, T2-FLAIR) the RAS volume becomes the unit vector of its 3 x 3 x 3 block
means over the brain voxels, z-scored within the brain (brain_tumour_crosswalk.block_vector); per sequence r = dot
product, and a pair's r is the mean over the four sequences. MSD Task01: per MSD case and sequence (FLAIR, T1w, t1gd,
T2w = FLAIR, T1, T1GD, T2) its cached 8-bit slices against the same axial slices of the UPENN-GBM volume in the adapters'
display orientation, as 3 x 3 block means z-scored within the brain (brain_tumour_crosswalk.slice_vector), r over the
stacked slices (the crosswalk's --check-msd-followups comparison), and again the mean over the four sequences.
Why the mean and not the crosswalk's minimum: BraTS 2021 (and so MSD Task01, whose UPenn cases are the BraTS 2017
renders that BraTS 2021 re-includes) re-processed and re-annotated the UPenn cases: different skull-strip masks, voxel r
below 1 within the shared brain and different label maps (the 'agreement' fields), except where the BraTS case is the
UPENN-GBM file itself (r 1.0); and in a few xlsx pairs one sequence is another series altogether (e.g. T1 of
UPENN-GBM-00280_11 against BraTS2021_01093: r 0.29, while T2 and FLAIR reach 0.89-0.91). UPenn scans of different
patients also correlate more than the crosswalk's same-patient rule assumes (one site, one pipeline). So a link is
calibrated on the xlsx pairs (`calibration`): a mutual best match with r >= LINK_R and r above the runner-up of both
the scan and the case by >= LINK_MARGIN. An unlinked scan whose best r reaches REVIEW_R, or tops its runner-up by
>= REVIEW_MARGIN, stops the build for review.
Checks (any failure stops the build for review):
  - every scan whose xlsx BraTS2021 ID is a Task 1 training case (volume on disk) links to exactly that case;
  - no other scan links to a BraTS case that the xlsx maps to another UPENN-GBM patient, and no scan of the xlsx's
    validation cohort (no BraTS volume on disk) links to any training case (that would be one patient under two IDs);
  - a scan links to an MSD case exactly when its BraTS case (xlsx or pixel link) is that MSD case's match
    (brain_tumour_msd01_match.json), and then the MSD case's cached side is the crosswalk side;
  - no unlinked scan falls in the review band against BraTS or MSD, and no two UPENN-GBM scans of different patients
    pass the crosswalk's same-patient rule (minimum over T1, T2, FLAIR >= SAME_R with SAME_MARGIN) as mutual best
    matches (one patient under two UPENN-GBM IDs).
A scan without an xlsx mapping that links to a BraTS case is recorded in `links`; the upenn_gbm_* adapters then take that
case's crosswalk side. The others ('no_match') take the group hash of 'brats::UPENN-GBM-<patient>' there.
The file also records, per confirmed xlsx pair, the voxel agreement of the two releases (brain-mask Dice of T1, FLAIR r
over the shared brain, whole-tumour Dice of the UPENN expert-corrected or automated label map against the BraTS label
map), which documents how far upenn_gbm_tumor_subregion re-annotates scans that brats2021 also holds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from data_engine.adapters.core import compact_root
from data_engine.adapters.custom.brats2021 import ROOT as BRATS_ROOT, discover, display, sha256_file
from data_engine.fetch_lists.brain_tumour_crosswalk import (MSD_ID, SAME_MARGIN, SAME_R, block_vector, msd01_cases,
                                                            ras_volume, slice_vector)
from data_engine.guard import assert_not_quarantined

OUT = Path(__file__).with_name("upenn_gbm_brats_match.json")
CROSSWALK = Path(__file__).with_name("brain_tumour_crosswalk.json")
MSD_MATCH = Path(__file__).with_name("brain_tumour_msd01_match.json")
UPENN_RAW = Path("/home/prachh/work/mmbu/raw/upenn_gbm")
BRATS_RAW = Path("/home/prachh/work/mmbu/raw/brats2021")
UPENN_ROOT = "_fetch/aspera/UPENN-GBM/NIfTI-files"
CLINICAL = "_downloads/UPENN-GBM_clinical_info_v2.1.csv"
SEQ = {"t1": "T1", "flair": "FLAIR", "t2": "T2", "t1ce": "T1GD"}   # BraTS file suffix -> UPENN-GBM file suffix
SAME_SEQ = ("t1", "flair", "t2")                              # the crosswalk's same-patient sequences
MSD_SEQ_UPENN = {"FLAIR": "FLAIR", "T1w": "T1", "t1gd": "T1GD", "T2w": "T2"}   # MSD cache sequence -> UPENN-GBM suffix
SCAN = re.compile(r"^(UPENN-GBM-\d{5})_(11|21)$")
LINK_R = 0.50          # link rule on the mean r over the four sequences, calibrated on the xlsx-mapped pairs
LINK_MARGIN = 0.15     # (see `calibration` in the output and the module docstring)
REVIEW_R = 0.60        # an unlinked scan whose best mean r reaches this, or whose margin over its runner-up reaches
REVIEW_MARGIN = 0.14   # REVIEW_MARGIN, stops the build for review
_MSDV: dict = {}       # MSD case -> {sequence: (slice indices, unit vector)}, filled before the worker pool forks


class MatchError(RuntimeError):
    pass


def upenn_scans(root: Path) -> dict[str, dict[str, Path]]:
    """scan -> {sequence: path} for the images_structural scan folders on disk (fetcher markers and the two 'old'
    folders of superseded copies are not read)."""
    out = {}
    for d in sorted((root / "images_structural").iterdir()):
        if not d.is_dir():
            continue
        if not SCAN.match(d.name):
            raise MatchError(f"unexpected folder {d.name!r} in images_structural")
        files = {q: d / f"{d.name}_{q}.nii.gz" for q in ("T1", "T1GD", "T2", "FLAIR")}
        if not all(f.is_file() for f in files.values()):
            raise MatchError(f"{d.name}: a structural sequence is missing")
        out[d.name] = files
    return out


def _map(fn, items: list, workers: int, chunksize: int = 2) -> list:
    """fn over items: in this process when workers <= 1, else in a forked pool (the MSD vectors are inherited)."""
    if workers <= 1:
        return [fn(x) for x in items]
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork")) as ex:
        return list(ex.map(fn, items, chunksize=chunksize))


def _vectors(job) -> tuple[str, dict]:
    key, files = job
    return key, {q: block_vector(ras_volume(str(f)))[0] for q, f in files.items()}


def _msd_vectors(msd: dict) -> dict:
    out = {}
    for case, c in msd.items():
        out[case] = {}
        for q, zmap in c["slices"].items():
            zs = sorted(zmap)
            a = np.stack([slice_vector(np.asarray(Image.open(zmap[z]).convert("L"))) for z in zs]).ravel()
            out[case][q] = (zs, a / (np.linalg.norm(a) + 1e-12))
    return out


def _msd_scan(job) -> tuple[str, dict]:
    """One UPENN-GBM scan against every cached MSD case: per MSD sequence, r over the case's cached slices."""
    scan, files = job
    cases = sorted(_MSDV)
    out = {}
    for q, uq in MSD_SEQ_UPENN.items():
        v = ras_volume(str(files[uq]))
        stack = np.stack([slice_vector(display(v[:, :, z])) for z in range(v.shape[2])])
        vals = []
        for c in cases:
            zs, a = _MSDV[c][q]
            b = stack[zs].ravel()
            vals.append(float(a @ b / (np.linalg.norm(b) + 1e-12)))
        out[q] = vals
    return scan, out


def best_two(r: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per row: best column, its value and the runner-up value (r is rows x cols, cols >= 2)."""
    best = r.argmax(axis=1)
    top = r[np.arange(r.shape[0]), best]
    rest = r.copy()
    rest[np.arange(r.shape[0]), best] = -np.inf
    return best, top, rest.max(axis=1)


def links_between(rmin: np.ndarray, link_r: float = LINK_R, margin: float = LINK_MARGIN
                  ) -> list[tuple[int, int, float, float, float]]:
    """(row, col, rmin, row runner-up, col runner-up) of the mutual best matches with rmin >= link_r and a margin
    >= margin over the runner-up of both the row and the column."""
    rb, rt, rr = best_two(rmin)
    cb, ct, cr = best_two(rmin.T)
    out = []
    for i, j in enumerate(rb):
        if cb[j] == i and rt[i] >= link_r and rt[i] - rr[i] >= margin and ct[j] - cr[j] >= margin:
            out.append((i, int(j), float(rt[i]), float(rr[i]), float(cr[j])))
    return out


def _pair_stats(job) -> tuple[str, dict]:
    """Voxel agreement of one confirmed pair: T1 brain-mask Dice, FLAIR r over the shared brain, whole-tumour Dice."""
    import nibabel as nib
    scan, up, bf, ulab, kind = job
    t1u, t1b = ras_volume(str(up["T1"])), ras_volume(str(bf["t1"]))
    mu, mb = t1u != 0, t1b != 0
    fu, fb = ras_volume(str(up["FLAIR"])), ras_volume(str(bf["flair"]))
    both = (fu != 0) & (fb != 0)
    r = float(np.corrcoef(fu[both], fb[both])[0, 1]) if both.sum() > 1 else float("nan")
    lu = np.asanyarray(nib.load(str(ulab)).dataobj) > 0
    lb = np.asanyarray(nib.load(str(bf["seg"])).dataobj) > 0
    wt = 2 * float((lu & lb).sum()) / max(float(lu.sum() + lb.sum()), 1.0)
    return scan, {"brain_dice_t1": round(2 * float((mu & mb).sum()) / max(float(mu.sum() + mb.sum()), 1.0), 4),
                  "flair_r": round(r, 4), "label": kind, "wt_dice": round(wt, 4)}


def _agreement_jobs(root: Path, scans: dict, cases: dict) -> list:
    """_pair_stats jobs for every scan whose xlsx BraTS case (crosswalk upenn_id) is a training volume on disk."""
    cw = json.loads(CROSSWALK.read_text())
    jobs = []
    for r in cw["patients"]:
        s = f"{r['upenn_id']}_11" if r.get("upenn_id") else None
        if s in scans and r["brats21_id"] in cases:
            lab = root / "images_segm" / f"{s}_segm.nii.gz"
            kind = "corrected" if lab.is_file() else "automated"
            jobs.append((s, scans[s], cases[r["brats21_id"]], lab if kind == "corrected" else
                         root / "automated_segm" / f"{s}_automated_approx_segm.nii.gz", kind))
    return sorted(jobs, key=lambda j: j[0])


def compute(upenn_raw: Path = UPENN_RAW, brats_raw: Path = BRATS_RAW, msd_cache: Path | None = None,
            workers: int = 12) -> dict:
    """The correlation matrices 'ub' / 'ub_seq' (scans x BraTS cases: mean over the four sequences / per sequence),
    'uu' (scans x scans: min over the crosswalk's three same-patient sequences) and 'um' / 'um_seq' (scans x MSD cases:
    mean / per sequence), and the voxel agreement of every xlsx pair whose BraTS volume is on disk ('agree')."""
    msd_cache = msd_cache or compact_root() / MSD_ID
    for p in (upenn_raw, brats_raw, msd_cache):
        assert_not_quarantined(p)
    scans = upenn_scans(upenn_raw / UPENN_ROOT)
    cases = discover(brats_raw / BRATS_ROOT)
    uids, bids = sorted(scans), sorted(cases)
    msd = msd01_cases(msd_cache)
    _MSDV.clear()
    _MSDV.update(_msd_vectors(msd))
    mids = sorted(_MSDV)
    # every worker pool runs before the matrix products below start BLAS threads in this process
    uvec = dict(_map(_vectors, [(s, {q: scans[s][SEQ[q]] for q in SEQ}) for s in uids], workers, 4))
    bvec = dict(_map(_vectors, [(b, {q: cases[b][q] for q in SEQ}) for b in bids], workers, 4))
    mres = dict(_map(_msd_scan, [(s, scans[s]) for s in uids], workers, 2))
    um_seq = {q: np.array([mres[s][q] for s in uids], np.float64) for q in MSD_SEQ_UPENN}
    agree = dict(_map(_pair_stats, _agreement_jobs(upenn_raw / UPENN_ROOT, scans, cases), workers, 2))
    ub_seq, uu_seq = {}, {}
    for q in SEQ:
        u = np.stack([uvec[s][q] for s in uids])
        b = np.stack([bvec[x][q] for x in bids])
        ub_seq[q], uu_seq[q] = (u @ b.T).astype(np.float64), (u @ u.T).astype(np.float64)
    return {"uids": uids, "bids": bids, "mids": mids, "scans": scans, "cases": cases, "msd": msd, "agree": agree,
            "ub_seq": ub_seq, "ub": np.mean([ub_seq[q] for q in SEQ], axis=0),
            "uu": np.minimum.reduce([uu_seq[q] for q in SAME_SEQ]),
            "um_seq": um_seq, "um": np.mean([um_seq[q] for q in MSD_SEQ_UPENN], axis=0),
            "msd_cache": msd_cache}


def _review(value: float, margin: float) -> bool:
    """An unlinked best match close enough to a link to need a human look."""
    return value >= REVIEW_R or margin >= REVIEW_MARGIN


def decide(c: dict, upenn_raw: Path = UPENN_RAW) -> dict:
    """The evidence file from compute()'s matrices (see the module docstring for the rule and the checks)."""
    uids, bids, mids, scans, cases = c["uids"], c["bids"], c["mids"], c["scans"], c["cases"]
    cw = json.loads(CROSSWALK.read_text())
    by_upenn = {r["upenn_id"]: r for r in cw["patients"] if r.get("upenn_id")}
    side_of = {r["brats21_id"]: r["side"] for r in cw["patients"]}
    upenn_of = {r["brats21_id"]: r["upenn_id"] for r in cw["patients"] if r.get("upenn_id")}
    msd_match = json.loads(MSD_MATCH.read_text())
    msd_of = {mt["brats21_id"]: mt for mt in msd_match["matches"]}
    ub, um = c["ub"], c["um"]
    best, top, runner = best_two(ub)
    mbest, mtop, mrunner = best_two(um)
    linked = {uids[i]: bids[j] for i, j, *_ in links_between(ub)}
    mlinked = {uids[i]: mids[j] for i, j, *_ in links_between(um)}
    rows, problems, confirmed = [], [], []
    for i, s in enumerate(uids):
        x = by_upenn.get(SCAN.match(s).group(1)) if s.endswith("_11") else None
        lk, ml = linked.get(s), mlinked.get(s)
        row = {"scan": s, "xlsx_brats21_id": x["brats21_id"] if x else None,
               "xlsx_task1_cohort": x["task1_cohort"] if x else None, "best_brats21_id": bids[best[i]],
               "best_r": round(float(top[i]), 4), "runner_up_r": round(float(runner[i]), 4),
               "best_r_by_sequence": {q: round(float(c["ub_seq"][q][i, best[i]]), 4) for q in SEQ},
               "msd_best": mids[mbest[i]], "msd_best_r": round(float(mtop[i]), 4),
               "msd_runner_up_r": round(float(mrunner[i]), 4)}
        twin = None
        if x and x["brats21_id"] in cases:
            if lk != x["brats21_id"]:
                problems.append(f"{s}: xlsx maps it to {x['brats21_id']}, pixels link it to {lk}")
            row["status"] = "xlsx_confirmed"
            confirmed.append((s, x["brats21_id"]))
            twin = x["brats21_id"]
        elif lk:
            if x:
                problems.append(f"{s}: xlsx validation-cohort scan {x['brats21_id']} links to training case {lk}")
            elif upenn_of.get(lk):
                problems.append(f"{s}: links to {lk}, which the xlsx maps to {upenn_of[lk]}")
            row["status"] = "pixel_link"
            row["linked_brats21_id"] = twin = lk
        else:
            row["status"] = "xlsx_no_volume" if x else "no_match"
            if _review(top[i], top[i] - runner[i]):
                problems.append(f"{s}: unlinked, but its best BraTS case {bids[best[i]]} reaches r {top[i]:.3f} "
                                f"(runner-up {runner[i]:.3f})")
        want = msd_of.get(twin) if twin else None
        if want:
            if ml != want["msd01_case"]:
                problems.append(f"{s}: its BraTS case {twin} is MSD {want['msd01_case']}, pixels link it to {ml}")
            elif want["msd01_split"] != side_of[twin]:
                problems.append(f"{s}: MSD side {want['msd01_split']} != crosswalk side {side_of[twin]} of {twin}")
            row["msd01_case"] = want["msd01_case"]
        elif ml:
            problems.append(f"{s}: links to MSD case {ml} without a BraTS case matched to it")
        elif _review(mtop[i], mtop[i] - mrunner[i]):
            problems.append(f"{s}: unlinked, but its best MSD case {mids[mbest[i]]} reaches r {mtop[i]:.3f} "
                            f"(runner-up {mrunner[i]:.3f})")
        rows.append(row)
    uu = c["uu"].copy()
    np.fill_diagonal(uu, -1.0)
    uu_links = []
    for i, j, rv, ru, rc in links_between(uu, SAME_R, SAME_MARGIN):
        if i < j:
            a, b = uids[i], uids[j]
            uu_links.append({"scans": [a, b], "rmin": round(rv, 4), "runner_up_rmin": [round(ru, 4), round(rc, 4)]})
            if SCAN.match(a).group(1) != SCAN.match(b).group(1):
                problems.append(f"UPENN-GBM scans {a} and {b} look like one patient")
    if problems:
        raise MatchError("review needed:\n  " + "\n  ".join(problems[:30]))
    agree = {s: c["agree"][s] for s, _ in confirmed}
    for row in rows:
        if row["scan"] in agree:
            row["agreement"] = agree[row["scan"]]

    def q(vals, p):
        return round(float(np.quantile(vals, p)), 4) if len(vals) else None
    linked_rows = [r for r in rows if r["status"] in ("xlsx_confirmed", "pixel_link")]
    unl = [r for r in rows if r["status"] in ("no_match", "xlsx_no_volume")]
    msd_conf = [r for r in rows if r.get("msd01_case")]
    msd_unl = [r for r in rows if not r.get("msd01_case")]
    cb, ct, cr = best_two(ub.T)
    col_margin = {bids[j]: float(ct[j] - cr[j]) for j in range(len(bids))}
    by_kind = {k: [a["wt_dice"] for a in agree.values() if a["label"] == k] for k in ("corrected", "automated")}
    clinical = upenn_raw / CLINICAL
    off = uu[np.triu_indices(len(uids), 1)]
    return {
        "description": "UPENN-GBM scans (the baseline scans on disk that the upenn_gbm_* entries use) against the "
                       "BraTS 2021 Task 1 training volumes and the cached MSD Task01 training cases by pixels; evidence "
                       "pinned by the upenn_gbm_* adapters next to brain_tumour_crosswalk.json (see "
                       "upenn_gbm_brats_match.py)",
        "method": {"link_r": LINK_R, "link_margin": LINK_MARGIN, "review_r": REVIEW_R, "review_margin": REVIEW_MARGIN,
                   "upenn_internal": {"sequences": list(SAME_SEQ), "same_r": SAME_R, "margin": SAME_MARGIN},
                   "brats": "per sequence (t1, t1ce, t2, flair) the unit vector of 3x3x3 block means of the brain "
                            "voxels (RAS, z-scored within the brain); r = dot product; the pair's r = the mean over the "
                            "four sequences",
                   "msd01": "per MSD sequence (FLAIR, T1w, t1gd, T2w) the cached slices against the same axial slices "
                            "of the UPENN-GBM volume (display orientation), 3x3 block means z-scored within the brain, "
                            "r over the stacked slices; the pair's r = the mean over the four sequences",
                   "link": "mutual best match with r >= link_r and r above the runner-up of both the scan and the case "
                           "by >= link_margin; an unlinked scan whose best r reaches review_r or tops its runner-up by "
                           ">= review_margin stops the build"},
        "sources": {"crosswalk_sha256": hashlib.sha256(CROSSWALK.read_bytes()).hexdigest(),
                    "msd01_match_sha256": hashlib.sha256(MSD_MATCH.read_bytes()).hexdigest(),
                    "msd01_records_sha256": sha256_file(c["msd_cache"] / "records.jsonl"),
                    "clinical_csv_sha256": sha256_file(clinical) if clinical.is_file() else None,
                    "upenn_scans": len(uids), "brats2021_training_cases": len(bids), "msd01_cases": len(mids)},
        "calibration": {
            "brats_linked_r_min": q([r["best_r"] for r in linked_rows], 0.0),
            "brats_linked_margin_min": q([r["best_r"] - r["runner_up_r"] for r in linked_rows], 0.0),
            "brats_linked_case_margin_min": q([col_margin[r["best_brats21_id"]] for r in linked_rows], 0.0),
            "brats_unlinked_best_r_max": q([r["best_r"] for r in unl], 1.0),
            "brats_unlinked_margin_max": q([r["best_r"] - r["runner_up_r"] for r in unl], 1.0),
            "msd_linked_r_min": q([r["msd_best_r"] for r in msd_conf], 0.0),
            "msd_linked_margin_min": q([r["msd_best_r"] - r["msd_runner_up_r"] for r in msd_conf], 0.0),
            "msd_unlinked_best_r_max": q([r["msd_best_r"] for r in msd_unl], 1.0),
            "msd_unlinked_margin_max": q([r["msd_best_r"] - r["msd_runner_up_r"] for r in msd_unl], 1.0),
            "upenn_internal_rmin_max": q(off, 1.0)},
        "counts": {"scans": len(rows), "by_status": dict(sorted(Counter(r["status"] for r in rows).items())),
                   "links": sum(1 for r in rows if r["status"] == "pixel_link"),
                   "msd01_links": len(msd_conf),
                   "msd01_links_by_side": dict(sorted(Counter(side_of[r["xlsx_brats21_id"] or r["linked_brats21_id"]]
                                                              for r in msd_conf).items())),
                   "brats_confirmed_identical": sum(1 for r in rows if r["status"] == "xlsx_confirmed"
                                                    and min(r["best_r_by_sequence"].values()) >= 0.9999),
                   "upenn_internal_links": len(uu_links),
                   "agreement_wt_dice_median": {k: q(v, 0.5) for k, v in by_kind.items()},
                   "agreement_brain_dice_t1_median": q([a["brain_dice_t1"] for a in agree.values()], 0.5),
                   "agreement_flair_r_median": q([a["flair_r"] for a in agree.values()], 0.5)},
        "links": {r["scan"]: r["linked_brats21_id"] for r in rows if r["status"] == "pixel_link"},
        "upenn_internal_links": uu_links,
        "scans": rows,
    }


def build(upenn_raw: Path = UPENN_RAW, brats_raw: Path = BRATS_RAW, msd_cache: Path | None = None,
          workers: int = 12) -> dict:
    return decide(compute(upenn_raw, brats_raw, msd_cache, workers), upenn_raw)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args(argv)
    data = build(workers=a.workers)
    OUT.write_text(json.dumps(data, indent=1) + "\n")
    print(json.dumps({"calibration": data["calibration"], "counts": data["counts"]}, indent=1))
    print(f"wrote {OUT} sha256 {hashlib.sha256(OUT.read_bytes()).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
