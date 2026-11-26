"""Build the brain-tumour family patient crosswalk (brain_tumour_crosswalk.json) and its evidence files, the MSD Task01
match (brain_tumour_msd01_match.json) and the BraTS 2021 same-patient evidence (brain_tumour_same_patient.json), all beside
this file, from the hand-kept review verdicts of the same-patient candidates (brain_tumour_same_patient_review.json).

  uv run python -m data_engine.fetch_lists.brain_tumour_crosswalk --match [--workers 12]         # needs raw/brats2021
  uv run python -m data_engine.fetch_lists.brain_tumour_crosswalk --same-patient [--workers 12]  # + UCSF-PDGM metadata
  uv run python -m data_engine.fetch_lists.brain_tumour_crosswalk                                # from the evidence
  uv run python -m data_engine.fetch_lists.brain_tumour_crosswalk --check-msd-followups          # read-only check

Why: the same patients occur in several registry entries of the brain-tumour family. BraTS 2021 (brats2021,
brats2021_mgmt) includes UCSF-PDGM and UPENN-GBM cases (ucsf_pdgm_*, upenn_gbm_*) and re-includes the BraTS 2015/2017
cases that msd_task01_braintumour re-packages under other names. For a clean MSV every patient must be on the same
train/holdout side in every entry (coordinator rule of 2026-10-25). msd_task01_braintumour is cached (and its raw
released), so its sides are fixed and the other entries follow it.

Sources (all read-only):
  - raw/brats2021/_downloads/BraTS2021_MappingToTCIA.xlsx: TCIA's official crosswalk (approved http ref of brats2021):
    one row per BraTS2021 ID with its collection, TCIA PatientID (UCSF-PDGM rows give the bare patient number,
    UPENN-GBM rows the scan ID UPENN-GBM-NNNNN_11) and the Task 1 / Task 2 cohorts. Every patient of the file gets a
    record, also the Task 1 validation and Task 2-only cases (they have no images here, but ucsf_pdgm_* / upenn_gbm_*
    may hold them).
  - compact/msd_task01_braintumour/records.jsonl: the cached MSD Task01 records (368 training cases kept, 4 sequences,
    up to 12 axial slices each, rendered 8-bit with a per-slice percentile window) with their group and split.
  - raw/brats2021/_fetch/aspera/.../BraTS2021_TrainingSet: the 1,251 Task 1 training volumes (--match, --same-patient).
  - raw/ucsf_pdgm/_downloads/UCSF-PDGM-metadata_v5.csv: TCIA's UCSF-PDGM metadata (approved http ref of ucsf_pdgm_*;
    columns 'ID' and 'BraTS21 ID'; --same-patient only).
MSD Task01 renamed its cases and publishes no ID map, so MSD cases are matched to BraTS 2021 training cases by pixels
(--match), on the cached slices only (MSD's imagesTs test volumes were never extracted and are never read):
  1. candidates: per MSD case, the TOP_K BraTS cases whose per-slice brain areas (non-zero voxels of the RAS-reoriented
     FLAIR and T1 volumes) at the MSD case's cached slice indices are closest (mean relative difference; the area does
     not depend on intensity scaling or in-plane rotation);
  2. match: Pearson r between each cached MSD slice and the same axial slice of the BraTS volume in nifti_seg's display
     orientation, over the pixels the MSD window did not clip (0 < value < 255) and the BraTS brain covers; a pair is the
     same scan when r >= ACCEPT_R on every comparable cached slice (>= MIN_PIXELS such pixels; at least MIN_VALID and
     half of the slices of each sequence) of all four sequences (FLAIR/T1w/t1gd/T2w = flair/t1/t1ce/t2). A case may
     match one BraTS case and a BraTS case one MSD case;
  3. sweep (every BraTS case): each unmatched MSD case's best FLAIR r over 3 slices in any of 4 in-plane orientations
     must stay below NO_MATCH_R, and every (BraTS case, MSD case) pair whose T1 brain masks on the cached slices reach
     Dice >= SAME_SUBJECT_DICE (a shared skull-strip mask: another time point of the same subject, msd_task01's own
     subject rule) must be explained by MSD's subject groups (the BraTS case's match shares the MSD case's group).
     Anything else stops the build for review.
Same patient under two or more BraTS2021 IDs (--same-patient; needs the volumes and the UCSF-PDGM metadata CSV, which
the ucsf_pdgm group downloads): BraTS 2021 states one pre-operative scan per patient, and no TCIA PatientID of the xlsx
maps to two IDs, but the 351 cases without a TCIA PatientID ('new-not-previously-in-TCIA', e.g. UCSF-PDGM_Additional,
UPENN-GBM_Additional) and the UCSF-PDGM rows (UCSF-PDGM later found that six of its IDs are follow-up scans of other
IDs, e.g. 'UCSF-PDGM-0433_FU007d') cannot be checked by ID. Three kinds of evidence, all in brain_tumour_same_patient.json:
  1. pixel-identical (links): all 1,251 training volumes are in SRI24 space at 1 mm, so every pair of cases is compared:
     per case and sequence (SAME_SEQ), 3 x 3 x 3 block means of the brain (non-zero) voxels, z-scored within the brain
     and zero outside, as one unit vector; r = the dot product (one matrix product per sequence), rmin = the minimum
     over the sequences. Two cases are one patient when rmin >= SAME_R, each is the other's best match, and rmin tops
     each case's runner-up by >= SAME_MARGIN.
  2. documented (documented_links): a UCSF-PDGM follow-up scan whose metadata 'BraTS21 ID' names the BraTS case of its
     old ID while its patient's own scan names another BraTS case (ucsf_followup_links). Rows the metadata does not
     link are listed (ucsf_unlinked) but never paired by elimination.
  3. shift-tolerant, reviewed (shift_candidates + brain_tumour_same_patient_review.json): the same patient registered
     at another time point can sit some 20 slices away in SRI24 space (BraTS2021_00557 / 00639), which the whole-volume
     screen misses. Per case and sequence (SHIFT_SEQ), the 80 x 80 x 60 voxel crop around the centroid of its label map
     as 2 x 2 x 2 block means z-scored over the crop's non-zero blocks; r and rmin as above, per case its best match and
     margin over its runner-up. Candidates (shift_candidates): pairs from one contributing site (xlsx 'Site ID') where one
     is the other's best match by >= SHIFT_MARGIN and at least one has no TCIA PatientID, plus pairs of two documented
     PatientIDs that are each other's best match by >= SHIFT_ID_MARGIN. Every candidate needs a verdict in the review
     file (the build stops otherwise); same / probable / plausible link the pair, different and ambiguous do not (an
     ambiguous pair must train anyway, which the build checks).
The IDs of one patient share the patient key (their lowest ID). The validation and Task 2-only cases have no images
here and are linked only by documents.
Sides: a patient one of whose BraTS cases matches an MSD case takes that case's cached split (its group's side in
msd_task01_braintumour, keyed 'msd_task01_braintumour::<group>'); a patient with two or more IDs then trains
('same_patient'; the conservative rule of the coordinator decision of 2026-11-01: every plausible pair gets one patient
key and both members go to the train side; an MSD side of such a patient must be 'train', else the build stops); every
other patient takes core's group hash of 'brats::<patient key>' with holdout_frac DEFAULT_HOLDOUT_FRAC (0.08, the default
of every family entry). The build checks that the MSD cache still holds the splits recorded in the match file and that
the evidence files are the ones recorded in the crosswalk's sources.
Consumers pin the crosswalk by sha256 and read it through data_engine.adapters.custom.brain_tumour_lists.

Result (MSD match 2026-10-25, match file sha256 7ccdfbae...): 262 of the 368 kept MSD cases are BraTS 2021 training
scans: all 210 BraTS 2017 HGG cases (BRATS_275-484) and 52 BraTS 2015 cases (BRATS_001-274), i.e. TCGA-GBM 102,
UPENN-GBM 86 (+2 UPENN-GBM_Additional), TCGA-LGG 42 and 'Collection 4' 30 (the BraTS 2013 cases). Worst per-slice r of
a match 0.99987 (median 0.99994; BRATS_259 has one top-of-brain slice of 175 px left out); the best rejected candidate
of a matched case reaches r 0.226. The other 106 kept MSD cases (all BRATS_001-274: BraTS 2015 longitudinal follow-ups
and cases not carried into BraTS 2021 training) reach at most r 0.713 against any BraTS case. 307 same-subject links
(T1 mask Dice 0.995-0.999): 261 exact pairs and 46 follow-up scans of 12 BraTS patients, all inside MSD subject groups.
Follow-up coverage re-checked 2026-10-31 (--check-msd-followups, sequence-wise correlation of the cached slices with the
same slices of every BraTS volume): each matched MSD case's best BraTS case is its match, every strong best match of an
unmatched MSD case (margin >= 0.15 over its runner-up) is one of the Dice-linked follow-ups, and the unmatched MSD cases
(all train) whose best BraTS case is a holdout patient are weak, ambiguous matches (rmin <= 0.33, margin <= 0.03).
Same patient (2026-11-01, same-patient file sha256 a288366f..., review file sha256 17904ab9..., all 781,875 pairs of
the 1,251 training cases):
  - pixel-identical: one link, BraTS2021_00626 (UCSF-PDGM 433) = BraTS2021_00758 (UCSF-PDGM 315): rmin 0.70 (T1 0.70,
    FLAIR 0.73, T2 0.80), runner-ups 0.27 / 0.31, while 99.99% of all pairs stay below 0.47 (reviewed visually 2026-10-31:
    identical ventricles and the same left temporal enhancing lesion);
  - documented: 00626 = 00758 (UCSF-PDGM-0433 / -0433_FU007d) and 00639 = 00557 (UCSF-PDGM-0429 / -0429_FU003d; tumour-crop
    rmin 0.28, mutual best; 00557 sits about 22 slices higher). UCSF-PDGM-0391_FU016d has no 'BraTS21 ID'; the one
    'UCSF-PDGM' xlsx row naming no metadata scan (number 6, BraTS2021_00051) is NOT its BraTS case: 00051 shows a left-
    hemisphere tumour, 0391 / 0391_FU016d the same right basal ganglia tumour as BraTS2021_00716 (reviewed: different);
  - shift-tolerant: 100 candidates (98 pairs without two documented PatientIDs: UCSF-PDGM / UCSF-PDGM_Additional 80,
    UCSF-PDGM_Additional / UCSF-PDGM_Additional 3, UPENN-GBM / UPENN-GBM_Additional 14, UPENN-GBM_Additional /
    UPENN-GBM_Additional 1; 2 pairs of documented PatientIDs). Margins over the runner-up reach 0.43 for UCSF cases (90th
    percentile 0.25) but stay below 0.18 elsewhere (99th percentiles 0.12): UCSF-PDGM_Additional holds other time
    points of UCSF-PDGM patients. Reviewed 2026-11-01: same 53, probable 16, plausible 28 (linked), ambiguous 1 and
    different 2 (00003 / 00687: UCSF-PDGM 17, M 54 y, vs 362, F 75 y; 00221 / 00839: two documented UPENN-GBM patients).
    The BraTS audit of 2026-10-31 had marked 12 of them (6 same, 3 probably same, 3 plausible), all linked.
  - second pass (2026-11-01): 10 more pairs of a case and its best tumour-crop match (either direction, below the
    candidate margins) whose cases still lay on different sides: the 4 such pairs among the BraTS audit's candidates
    (its file lists each UCSF-PDGM_Additional case's best match) and 6 same-site best matches of UCSF-PDGM cases (3
    with a UCSF-PDGM_Additional case, 3 between two UCSF-PDGM numbers). 00544 / 01600 probable and 00018 / 01596,
    00098 / 01546 plausible (linked); 3 pairs from other contributing institutions (xlsx Site ID) and 4 pairs that the
    UCSF-PDGM metadata separates (sex, age, IDH, MGMT index, survival) different.
    Still unreviewed although on different sides: 17 same-site pairs below the screen's margins (16 UPENN-GBM /
    UPENN-GBM_Additional, margins <= 0.043, where the margins show no time-point signal; 1 'Collection 4' pair, margin
    0.026), pairs of two documented PatientIDs outside the documented-ID rule (18 UPENN-GBM; 2 UCSF-PDGM that the
    metadata separates: 00035 / 00520 F 67 / 59 y, 00613 / 00744 F 76 / M 60 y) and pairs from two contributing sites.
Sides (crosswalk sha256 19e36457...): 1,479 IDs = 1,377 patient keys; 200 IDs in 98 linked patients (94 pairs and 4
triples: 00210 + 01220 + 01392, where 00210 and 01220 are documented as two UPENN-GBM patients and 01392 resembles both,
kept together under the conservative rule; 00018 + 01596 + 01646; 00682 + 01542 + 01609; 00767 + 01614 + 01635); 1,362
train / 117 holdout IDs (262 + 1 from MSD, the linked BraTS2021_01388 following its MSD-matched partner 01216; 198
same_patient; 1,018 by hash). The 1,251 Task 1 training cases split 1,153 / 98 (1,051 / 98 patients): 19 linked cases
moved from holdout to train (00018, 00087, 00495, 00544, 00611, 00655, 00676, 00742, 00777, 01220, 01344, 01409, 01542,
01546, 01558, 01572, 01579, 01596, 01632); no other side changed from the 2026-10-31 crosswalk (c5363805...).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import multiprocessing
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from data_engine.adapters.core import DEFAULT_HOLDOUT_FRAC, compact_root
from data_engine.adapters.custom.brain_tumour_lists import hash_side
from data_engine.adapters.custom.brats2021 import (COLS, MAPPING, ROOT, TCIA_FOLDERS, discover, display, read_mapping,
                                                   sha256_file)
from data_engine.guard import assert_not_quarantined

OUT = Path(__file__).with_name("brain_tumour_crosswalk.json")
MATCH = Path(__file__).with_name("brain_tumour_msd01_match.json")
SAME = Path(__file__).with_name("brain_tumour_same_patient.json")
RAW = Path("/home/prachh/work/mmbu/raw/brats2021")
MAPPING_URL = "https://www.cancerimagingarchive.net/wp-content/uploads/BraTS2021_MappingToTCIA.xlsx"
MSD_ID = "msd_task01_braintumour"
NAMESPACE = "brats"
FRAC = DEFAULT_HOLDOUT_FRAC
MSD_SEQ = {"FLAIR": "flair", "T1w": "t1", "t1gd": "t1ce", "T2w": "t2"}
REL = re.compile(r"^Task01_BrainTumour/imagesTr/(BRATS_\d{3})\.nii\.gz#(FLAIR|T1w|t1gd|T2w):axial(\d+)$")
TOP_K = 10
ACCEPT_R = 0.999
NO_MATCH_R = 0.9
SAME_SUBJECT_DICE = 0.99
MIN_PIXELS = 200
MIN_VALID = 3
SAME_SEQ = ("t1", "flair", "t2")
SAME_BLOCK = 3                      # 240 x 240 x 153 (the top 2 of 155 slices dropped) -> 80 x 80 x 51 blocks
SAME_R = 0.65
SAME_MARGIN = 0.25
SHIFT_SEQ = ("flair", "t1ce", "t2")
SHIFT_HALF = (40, 40, 30)           # tumour-centred crop of 80 x 80 x 60 voxels (1 mm), as 2 x 2 x 2 block means
SHIFT_MARGIN = 0.05                 # review candidate: best match by this margin (pairs not documented as two patients)
SHIFT_ID_MARGIN = 0.08              # review candidate: mutual best by these margins (two documented TCIA PatientIDs)
REVIEW = Path(__file__).with_name("brain_tumour_same_patient_review.json")
PLAUSIBLE = ("same", "probable", "plausible")       # review verdicts that link a pair (coordinator rule 2026-11-01)
VERDICTS = PLAUSIBLE + ("ambiguous", "different")   # ambiguous: not linked, both IDs must train anyway
UCSF_META = Path("/home/prachh/work/mmbu/raw/ucsf_pdgm/_downloads/UCSF-PDGM-metadata_v5.csv")
UCSF_META_URL = "https://www.cancerimagingarchive.net/wp-content/uploads/UCSF-PDGM-metadata_v5.csv"
UCSF_SCAN = re.compile(r"^UCSF-PDGM-(\d{3,4})(_FU\d{3}d)?$")
_MSD: dict = {}                     # case -> {seq: {z: uint8 slice}}, filled before the worker pool forks


class CrosswalkError(RuntimeError):
    pass


# ---- MSD Task01 cache --------------------------------------------------------------------------------------------
def msd01_cases(cache: Path) -> dict[str, dict]:
    """case -> {'group', 'split', 'slices': {seq: {z: image path}}} from the msd_task01_braintumour compact cache. Every
    record of a case shares one group and split, every group one split, and that split is core's group hash."""
    out: dict[str, dict] = {}
    with open(cache / "records.jsonl") as f:
        for line in f:
            r = json.loads(line)
            m = REL.match(r["relpath"])
            if not m:
                raise CrosswalkError(f"unexpected msd_task01 relpath {r['relpath']!r}")
            case, seq, z = m.group(1), m.group(2), int(m.group(3))
            c = out.setdefault(case, {"group": r["group"], "split": r["split"], "slices": defaultdict(dict)})
            if (c["group"], c["split"]) != (r["group"], r["split"]):
                raise CrosswalkError(f"{case}: records disagree on group/split")
            c["slices"][seq][z] = str(cache / r["image"])
    sides: dict[str, set] = defaultdict(set)
    for c in out.values():
        sides[c["group"]].add(c["split"])
    for g, s in sides.items():
        if len(s) != 1 or s != {hash_side(MSD_ID, g, FRAC)}:
            raise CrosswalkError(f"msd_task01 group {g}: splits {sorted(s)} are not its group hash")
    for case, c in out.items():
        c["slices"] = {q: dict(sorted(c["slices"][q].items())) for q in MSD_SEQ}
        if any(not c["slices"][q] for q in MSD_SEQ):
            raise CrosswalkError(f"{case}: a sequence has no cached slices")
    return out


def _load_msd(cases: dict) -> dict:
    return {case: {q: {z: np.asarray(Image.open(p).convert("L")) for z, p in c["slices"][q].items()} for q in MSD_SEQ}
            for case, c in cases.items()}


# ---- pixel comparisons ---------------------------------------------------------------------------------------------
def ras_volume(path: str) -> np.ndarray:
    import nibabel as nib
    img = nib.load(path)
    return np.asarray(nib.orientations.apply_orientation(np.asanyarray(img.dataobj),
                                                         nib.orientations.io_orientation(img.affine)), np.float32)


def pearson(a8: np.ndarray, b: np.ndarray) -> float:
    """r between a cached 8-bit slice and a raw slice over the pixels the 8-bit window did not clip (0 < a8 < 255) and
    the raw brain covers (b != 0); nan with fewer than MIN_PIXELS such pixels."""
    m = (a8 > 0) & (a8 < 255) & (b != 0)
    if m.sum() < MIN_PIXELS:
        return float("nan")
    x, y = a8[m].astype(np.float64), b[m].astype(np.float64)
    x -= x.mean()
    y -= y.mean()
    d = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / d) if d > 0 else float("nan")


def area_score(msd_areas: dict[int, int], brats_areas: np.ndarray) -> float:
    """Mean relative difference between the MSD case's per-slice brain areas and a BraTS volume's at the same slices."""
    ks = sorted(msd_areas)
    a = np.array([msd_areas[k] for k in ks], float)
    b = np.asarray(brats_areas, float)[ks]
    return float(np.mean(np.abs(b - a) / np.maximum(b, 1.0)))


def orientations(s: np.ndarray):
    return (s, s[::-1, ::-1], s[:, ::-1], s[::-1, :])


def _profile(job) -> tuple[str, dict]:
    case, files = job
    return case, {q: (ras_volume(files[q]) != 0).sum(axis=(0, 1)).tolist() for q in ("flair", "t1")}


def _compare(job) -> list[dict]:
    """One BraTS case against its candidate MSD cases: per sequence, the per-slice r."""
    case, files, cands = job
    vols = {q: ras_volume(files[MSD_SEQ[q]]) for q in MSD_SEQ}
    out = []
    for m in cands:
        r = {q: [pearson(a, display(vols[q][:, :, z])) for z, a in _MSD[m][q].items()] for q in MSD_SEQ}
        out.append({"msd01_case": m, "brats21_id": case, "r": r})
    return out


def _sweep(job) -> tuple[str, dict, list]:
    """One BraTS case: best FLAIR r (any of 4 orientations, min over 3 slices) against each unmatched MSD case, and the
    MSD cases whose T1 brain masks on their cached slices reach SAME_SUBJECT_DICE with this case's."""
    case, files, unmatched = job
    flair, t1 = ras_volume(files["flair"]), ras_volume(files["t1"])
    best = {}
    for m in unmatched:
        zs = sorted(_MSD[m]["FLAIR"])
        rs = []
        for z in (zs[len(zs) // 4], zs[len(zs) // 2], zs[(3 * len(zs)) // 4]):
            d = display(flair[:, :, z])
            rs.append(max(np.nan_to_num(pearson(_MSD[m]["FLAIR"][z], o), nan=-1.0) for o in orientations(d)))
        best[m] = min(rs)
    links = []
    for m, sl in _MSD.items():
        inter = tot = 0
        for z, a in sl["T1w"].items():
            am, bm = a > 0, display(t1[:, :, z]) != 0
            inter += int((am & bm).sum())
            tot += int(am.sum() + bm.sum())
        dice = 2 * inter / max(tot, 1)
        if dice >= SAME_SUBJECT_DICE:
            links.append((m, round(dice, 5)))
    return case, best, links


def _pool(workers: int) -> ProcessPoolExecutor:
    return ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork"))


def worst_r(r: dict[str, list[float]]) -> float:
    """The lowest per-slice r of a pair over all sequences, ignoring slices with too few comparable pixels (nan: e.g.
    a cached slice at the top of the brain with 175 brain pixels); nan unless every sequence has >= MIN_VALID slices
    and at least half of its slices comparable, so a pair is never confirmed on a handful of pixels."""
    vals = []
    for q in MSD_SEQ:
        ok = [x for x in r[q] if x == x]
        if len(ok) < MIN_VALID or 2 * len(ok) < len(r[q]):
            return float("nan")
        vals += ok
    return min(vals)


def decide(pairs: list[dict]) -> tuple[dict, dict]:
    """Accepted matches {msd case: pair} (worst_r >= ACCEPT_R) and, per MSD case, the best rejected candidate's
    worst_r. Raises when a case matches two BraTS cases or a BraTS case two MSD cases."""
    worst = lambda p: worst_r(p["r"])                                                      # noqa: E731
    acc, runner = {}, defaultdict(lambda: -1.0)
    for p in pairs:
        w = worst(p)
        if w == w and w >= ACCEPT_R:
            if p["msd01_case"] in acc:
                first = acc[p["msd01_case"]]["brats21_id"]
                raise CrosswalkError(f"{p['msd01_case']} matches {first} and {p['brats21_id']}")
            acc[p["msd01_case"]] = p
        else:
            runner[p["msd01_case"]] = max(runner[p["msd01_case"]], w if w == w else -1.0)
    seen = Counter(p["brats21_id"] for p in acc.values())
    dup = [b for b, n in seen.items() if n > 1]
    if dup:
        raise CrosswalkError(f"BraTS cases matched by two MSD cases: {dup[:5]}")
    return acc, dict(runner)


def match(raw: Path = RAW, cache: Path | None = None, workers: int = 12) -> dict:
    """The MSD Task01 <-> BraTS 2021 match evidence (see the module docstring)."""
    cache = cache or compact_root() / MSD_ID
    assert_not_quarantined(raw)
    assert_not_quarantined(cache)
    msd = msd01_cases(cache)
    cases = discover(raw / ROOT)
    _MSD.clear()
    _MSD.update(_load_msd(msd))
    with _pool(workers) as ex:
        prof = dict(ex.map(_profile, sorted(cases.items()), chunksize=4))
    bids = sorted(prof)
    cand = defaultdict(list)
    for m in sorted(msd):
        score = np.zeros(len(bids))
        for q, s in (("FLAIR", "flair"), ("T1w", "t1")):
            areas = {z: int((a > 0).sum()) for z, a in _MSD[m][q].items()}
            score += np.array([area_score(areas, prof[b][s]) for b in bids])
        for i in np.argsort(score / 2, kind="stable")[:TOP_K]:
            cand[bids[i]].append(m)
    with _pool(workers) as ex:
        pairs = [p for ps in ex.map(_compare, [(b, cases[b], cand[b]) for b in sorted(cand)], chunksize=2) for p in ps]
    acc, runner = decide(pairs)
    unmatched = sorted(set(msd) - set(acc))
    with _pool(workers) as ex:
        sweep = list(ex.map(_sweep, [(b, cases[b], unmatched) for b in bids], chunksize=8))
    best = {m: (-2.0, None) for m in unmatched}
    links = []
    b2m = {p["brats21_id"]: m for m, p in acc.items()}
    for b, rs, ls in sweep:
        for m, r in rs.items():
            if r > best[m][0]:
                best[m] = (r, b)
        for m, d in ls:
            x = b2m.get(b)
            links.append({"brats21_id": b, "msd01_case": m, "dice": d, "brats_match": x,
                          "explained": x is not None and msd[x]["group"] == msd[m]["group"]})
    near = {m: v for m, v in best.items() if v[0] >= NO_MATCH_R}
    if near:
        raise CrosswalkError(f"unmatched MSD cases with a near match (review): {near}")
    bad = [lk for lk in links if not lk["explained"]]
    if bad:
        raise CrosswalkError(f"same-subject links not explained by MSD subject groups (review): {bad[:5]}")
    matches = []
    for m in sorted(acc):
        r = acc[m]["r"]
        matches.append({"msd01_case": m, "brats21_id": acc[m]["brats21_id"], "msd01_group": msd[m]["group"],
                        "msd01_split": msd[m]["split"], "slices": len(r["FLAIR"]),
                        "slices_compared": min(sum(1 for x in r[q] if x == x) for q in MSD_SEQ),
                        "r_min": {q: round(min(x for x in r[q] if x == x), 6) for q in MSD_SEQ},
                        "runner_up_r_min": round(runner.get(m, -1.0), 4)})
    return {
        "description": "MSD Task01 (msd_task01_braintumour) training cases matched to BraTS 2021 Task 1 training cases "
                       "by pixels; evidence for brain_tumour_crosswalk.json (see brain_tumour_crosswalk.py)",
        "method": {"top_k": TOP_K, "accept_r": ACCEPT_R, "no_match_r": NO_MATCH_R,
                   "same_subject_dice": SAME_SUBJECT_DICE, "min_pixels": MIN_PIXELS, "min_valid_slices": MIN_VALID,
                   "display": "RAS (nibabel io_orientation), axial slice shown transposed and flipped (nifti_seg)"},
        "sources": {"msd01_records_sha256": sha256_file(cache / "records.jsonl"),
                    "msd01_config_hash": json.loads((cache / "manifest.json").read_text())["config_hash"],
                    "brats2021_cases": len(cases)},
        "counts": {"msd01_cases": len(msd), "matched": len(matches), "unmatched": len(unmatched),
                   "candidate_pairs": len(pairs), "same_subject_links": len(links),
                   "matched_by_msd_range": dict(Counter(_range(m) for m in acc)),
                   "unmatched_by_msd_range": dict(Counter(_range(m) for m in unmatched))},
        "matches": matches,
        "unmatched": [{"msd01_case": m, "msd01_group": msd[m]["group"], "msd01_split": msd[m]["split"],
                       "best_flair_r": round(best[m][0], 4), "best_brats21_id": best[m][1]} for m in unmatched],
        "same_subject_links": sorted(links, key=lambda x: (x["brats21_id"], x["msd01_case"])),
    }


def _range(case: str) -> str:
    n = int(case.split("_")[1])
    return "001-274" if n <= 274 else "275-484"


# ---- same patient under two BraTS2021 IDs ---------------------------------------------------------------------------
def block_vector(vol: np.ndarray, f: int = SAME_BLOCK) -> tuple[np.ndarray, np.ndarray]:
    """A RAS volume (>= 240 x 240 x 153) -> (unit vector of its f x f x f block means over the brain voxels, z-scored
    within the brain and zero outside; the brain-block mask). A block is brain when most of its voxels are non-zero."""
    a = np.asarray(vol, np.float32)[:240, :240, :153]
    nx, ny, nz = (s // f for s in a.shape)
    a = a[:nx * f, :ny * f, :nz * f]
    tot = a.reshape(nx, f, ny, f, nz, f).sum(axis=(1, 3, 5))
    n = (a != 0).reshape(nx, f, ny, f, nz, f).sum(axis=(1, 3, 5))
    brain = n > (f ** 3) // 2
    v = np.zeros(brain.shape, np.float32)
    if brain.sum() > 1:
        x = tot[brain] / n[brain]
        v[brain] = (x - x.mean()) / (x.std() + 1e-6)
    v = v.ravel()
    return v / (np.linalg.norm(v) + 1e-12), brain.ravel()


def _self_vectors(job) -> tuple[str, dict]:
    case, files = job
    out = {q: block_vector(ras_volume(str(files[q]))) for q in SAME_SEQ}
    return case, {"vec": {q: out[q][0] for q in SAME_SEQ}, "brain": out[SAME_SEQ[0]][1]}


def same_patient_links(ids: list[str], r: dict[str, np.ndarray]) -> tuple[list[dict], np.ndarray]:
    """Pairs of cases that are one patient (see the module docstring) from the per-sequence correlation matrices (ids
    order, symmetric); also returns rmin with the diagonal set to -1."""
    rmin = np.minimum.reduce([np.asarray(r[q], np.float64) for q in SAME_SEQ])
    np.fill_diagonal(rmin, -1.0)
    best = rmin.argmax(axis=1)
    top = rmin[np.arange(len(ids)), best]
    rest = rmin.copy()
    rest[np.arange(len(ids)), best] = -1.0
    runner = rest.max(axis=1)
    links = []
    for i, j in enumerate(best):
        if i < j and best[j] == i and top[i] >= SAME_R and top[i] - runner[i] >= SAME_MARGIN \
                and top[j] - runner[j] >= SAME_MARGIN:
            links.append({"ids": [ids[i], ids[j]], "rmin": round(float(top[i]), 4),
                          "r": {q: round(float(r[q][i, j]), 4) for q in SAME_SEQ},
                          "runner_up_rmin": [round(float(runner[i]), 4), round(float(runner[j]), 4)]})
    return links, rmin


def tumour_crop_vector(vol: np.ndarray, centre, half=SHIFT_HALF) -> np.ndarray:
    """A RAS volume -> unit vector of its crop of 2 x half voxels centred on `centre` (zero beyond the volume), as
    2 x 2 x 2 block means z-scored over the crop's non-zero (brain) blocks and zero elsewhere. Centred on the tumour,
    the crop does not depend on where a registration put the head (shift-tolerant)."""
    out = np.zeros(tuple(2 * h for h in half), np.float32)
    src, dst = [], []
    for ax, h in enumerate(half):
        lo, hi = int(centre[ax]) - h, int(centre[ax]) + h
        s0, s1 = max(lo, 0), min(hi, vol.shape[ax])
        src.append(slice(s0, max(s0, s1)))
        dst.append(slice(s0 - lo, s0 - lo + max(0, s1 - s0)))
    out[tuple(dst)] = np.asarray(vol, np.float32)[tuple(src)]
    b = out.reshape(half[0], 2, half[1], 2, half[2], 2).mean(axis=(1, 3, 5))
    m = b != 0
    x = np.zeros_like(b)
    if m.sum() > 10:
        x[m] = (b[m] - b[m].mean()) / (b[m].std() + 1e-6)
    x = x.ravel()
    return x / (np.linalg.norm(x) + 1e-12)


def _crop_vectors(job) -> tuple[str, dict, list[int]]:
    case, files = job
    seg = ras_volume(str(files["seg"])) > 0
    centre = [int(round(float(c))) for c in np.argwhere(seg).mean(axis=0)] if seg.any() else [s // 2 for s in seg.shape]
    return case, {q: tumour_crop_vector(ras_volume(str(files[q])), centre) for q in SHIFT_SEQ}, centre


def read_ucsf_meta(path: Path) -> dict[str, dict]:
    """UCSF-PDGM metadata rows by scan ID ('UCSF-PDGM-004' -> 'UCSF-PDGM-0004'; follow-ups keep '_FU<days>d')."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for row in rows:
        m = UCSF_SCAN.match((row.get("ID") or "").strip())
        if not m:
            raise CrosswalkError(f"{path.name}: not a UCSF-PDGM scan ID: {row.get('ID')!r}")
        sid = f"UCSF-PDGM-{int(m.group(1)):04d}{m.group(2) or ''}"
        if sid in out:
            raise CrosswalkError(f"{path.name}: {sid} occurs twice")
        out[sid] = {k: (v or "").strip() for k, v in row.items()}
    return out


def ucsf_followup_links(mapping: dict[str, dict], meta: dict[str, dict]) -> tuple[list[dict], dict]:
    """Same-patient links documented by TCIA's UCSF-PDGM metadata: TCIA found that some initial IDs are follow-up scans
    of other patients and renamed them '<patient>_FU<days>d'. A follow-up whose 'BraTS21 ID' names a BraTS 2021 case
    (the case of its old ID) while its patient's own scan names another one links the two BraTS2021 IDs. Every named
    ID must be an xlsx 'UCSF-PDGM' row, named once. Also returns, for review only, the follow-ups without a 'BraTS21 ID'
    and the xlsx 'UCSF-PDGM' rows whose patient number names no metadata scan and whose ID no row names: nothing links
    them (pairing them by elimination is not evidence; e.g. UCSF-PDGM-0391_FU016d looks like its own patient's scan,
    while the left-over row 6, BraTS2021_00051, shows a tumour in the other hemisphere)."""
    named = {}
    for sid, row in meta.items():
        b = row.get("BraTS21 ID") or ""
        if b:
            rec = mapping.get(b)
            if rec is None or rec[COLS["collection"]] != "UCSF-PDGM":
                raise CrosswalkError(f"UCSF-PDGM metadata {sid} names {b!r}, not a 'UCSF-PDGM' row of the xlsx")
            if b in named.values():
                raise CrosswalkError(f"UCSF-PDGM metadata names {b} twice")
            named[sid] = b
    followups = sorted(s for s in meta if "_FU" in s)
    links = []
    for fu in followups:
        base = fu.split("_FU")[0]
        if base not in meta:
            raise CrosswalkError(f"UCSF-PDGM follow-up {fu} has no row of its patient {base}")
        b_fu, b_base = named.get(fu), named.get(base)
        if b_fu and b_base:
            links.append({"ids": sorted([b_fu, b_base]), "scans": dict(sorted({b_base: base, b_fu: fu}.items())),
                          "xlsx_patient_numbers": {b: mapping[b][COLS["patient"]] for b in sorted((b_base, b_fu))}})
    unlinked = {"followups_without_brats21_id": [s for s in followups if s not in named],
                "followups_whose_patient_has_no_brats21_id": [s for s in followups if s in named
                                                              and s.split("_FU")[0] not in named],
                "xlsx_rows_naming_no_metadata_scan": sorted(
                    b for b, rec in mapping.items() if rec[COLS["collection"]] == "UCSF-PDGM"
                    and b not in named.values() and f"UCSF-PDGM-{int(rec[COLS['patient']]):04d}" not in meta)}
    return sorted(links, key=lambda lk: lk["ids"]), unlinked


def _site_group(collection: str) -> str:
    return "UCSF" if collection.startswith("UCSF") else "UPENN" if collection.startswith("UPENN") else "other"


def shift_candidates(ids: list[str], r: dict[str, np.ndarray], mapping: dict[str, dict],
                     documented: set = frozenset()) -> tuple[list[dict], dict]:
    """Same-patient candidates of the shift-tolerant screen (see the module docstring), every one to be reviewed:
    rmin = minimum over SHIFT_SEQ of the tumour-crop correlations (ids order, symmetric); per case its best match and
    its margin over its runner-up. A pair is a candidate when the two cases come from one contributing site (xlsx
    'Site ID') and either (a) one is the other's best match by a margin >= SHIFT_MARGIN and at least one of them has no
    TCIA PatientID ('new-not-previously-in-TCIA', e.g. UCSF-PDGM_Additional), so that nothing documents them as two
    patients, or (b) both have TCIA PatientIDs and are each other's best match by margins >= SHIFT_ID_MARGIN (a possible
    undocumented re-use, as UCSF-PDGM found six) and are not a documented link. Also returns summary statistics."""
    rmin = np.minimum.reduce([np.asarray(r[q], np.float64) for q in SHIFT_SEQ])
    np.fill_diagonal(rmin, -1.0)
    n = len(ids)
    best = rmin.argmax(axis=1)
    top = rmin[np.arange(n), best]
    rest = rmin.copy()
    rest[np.arange(n), best] = -1.0
    margin = top - rest.max(axis=1)
    row = [mapping[b] for b in ids]
    site = [x[COLS["site"]] for x in row]
    has_id = [bool(x[COLS["patient"]]) and x[COLS["patient"]] != "new-not-previously-in-TCIA" for x in row]
    pairs = {}
    for i in range(n):
        j = int(best[i])
        if site[i] != site[j]:
            continue
        mutual = int(best[j]) == i
        if not (has_id[i] and has_id[j]):
            if margin[i] >= SHIFT_MARGIN:
                pairs.setdefault(tuple(sorted((i, j))), "undocumented")
        elif mutual and min(margin[i], margin[j]) >= SHIFT_ID_MARGIN \
                and tuple(sorted((ids[i], ids[j]))) not in documented:
            pairs.setdefault(tuple(sorted((i, j))), "documented_ids")
    cands = []
    for (i, j), kind in sorted(pairs.items(), key=lambda kv: (ids[kv[0][0]], ids[kv[0][1]])):
        cands.append({"ids": [ids[i], ids[j]], "kind": kind, "rmin": round(float(rmin[i, j]), 4),
                      "r": {q: round(float(r[q][i, j]), 4) for q in SHIFT_SEQ},
                      "best": {ids[i]: ids[int(best[i])], ids[j]: ids[int(best[j])]},
                      "margin": {ids[i]: round(float(margin[i]), 4), ids[j]: round(float(margin[j]), 4)},
                      "collections": [row[i][COLS["collection"]], row[j][COLS["collection"]]],
                      "site_id": site[i]})
    iu = np.triu_indices(n, 1)
    groups = np.array([_site_group(x[COLS["collection"]]) for x in row])
    stats = {"pairs": int(iu[0].size),
             "rmin_quantiles": {str(p): round(float(np.quantile(rmin[iu], p)), 4) for p in (0.5, 0.99, 0.999, 0.9999)},
             "margin_quantiles_by_site_group": {
                 g: {str(p): round(float(np.quantile(margin[groups == g], p)), 4) for p in (0.5, 0.9, 0.99, 1.0)}
                 for g in ("UCSF", "UPENN", "other") if (groups == g).any()},
             "candidates": len(cands), "candidates_by_kind": dict(Counter(c["kind"] for c in cands)),
             "candidates_by_collections": {" / ".join(k): v for k, v in
                                           sorted(Counter(tuple(sorted(c["collections"])) for c in cands).items())}}
    return cands, stats


def same_patient(raw: Path = RAW, workers: int = 12, ucsf_meta: Path = UCSF_META) -> dict:
    """The within-BraTS 2021 same-patient evidence (see the module docstring): the strict whole-volume screen, the
    shift-tolerant screen's review candidates and the links documented by the UCSF-PDGM metadata."""
    assert_not_quarantined(raw)
    assert_not_quarantined(ucsf_meta)
    cases = discover(raw / ROOT)
    ids = sorted(cases)
    with _pool(workers) as ex:
        res = dict(ex.map(_self_vectors, [(b, cases[b]) for b in ids], chunksize=4))
    with _pool(workers) as ex:
        crops = {b: v for b, v, _ in ex.map(_crop_vectors, [(b, cases[b]) for b in ids], chunksize=4)}
    r = {}
    for q in SAME_SEQ:
        v = np.stack([res[b]["vec"][q] for b in ids])
        r[q] = v @ v.T
    rs = {}
    for q in SHIFT_SEQ:
        v = np.stack([crops[b][q] for b in ids])
        rs[q] = v @ v.T
    masks = np.stack([res[b]["brain"] for b in ids]).astype(np.float32)
    inter = masks @ masks.T
    size = masks.sum(axis=1)
    dice = 2 * inter / np.maximum(size[:, None] + size[None, :], 1.0)
    links, rmin = same_patient_links(ids, r)
    iu = np.triu_indices(len(ids), 1)
    flat = rmin[iu]
    order = np.argsort(-flat, kind="stable")[:20]
    mapping = read_mapping(raw / MAPPING)
    for lk in links:
        i, j = (ids.index(b) for b in lk["ids"])
        lk["brain_dice"] = round(float(dice[i, j]), 4)
        lk["xlsx"] = [{"collection": mapping[b][COLS["collection"]], "patient_id": mapping[b][COLS["patient"]],
                       "task1_cohort": mapping[b][COLS["task1"]]} for b in lk["ids"]]
    documented, unlinked = ucsf_followup_links(mapping, read_ucsf_meta(ucsf_meta))
    pos = {b: k for k, b in enumerate(ids)}
    for lk in documented:
        if all(b in pos for b in lk["ids"]):
            i, j = (pos[b] for b in lk["ids"])
            lk["shift_rmin"] = round(float(np.minimum.reduce([rs[q][i, j] for q in SHIFT_SEQ])), 4)
    cands, shift_stats = shift_candidates(ids, rs, mapping, {tuple(lk["ids"]) for lk in documented})
    return {
        "description": "BraTS 2021 cases that are scans of one patient under two BraTS2021 IDs: pixel-identical links "
                       "(links), links documented by TCIA's UCSF-PDGM metadata (documented_links) and the shift-tolerant "
                       "screen's candidates for review (shift_candidates; verdicts in "
                       f"{REVIEW.name}); evidence for brain_tumour_crosswalk.json (see brain_tumour_crosswalk.py)",
        "method": {"sequences": list(SAME_SEQ), "block": SAME_BLOCK, "same_r": SAME_R, "margin": SAME_MARGIN,
                   "volume": "RAS (nibabel io_orientation), 240 x 240 x 153 voxels, block means over the brain "
                             "(non-zero) voxels, z-scored within the brain, unit vectors; r = dot product; rmin = "
                             "minimum over the sequences; one patient = mutual best match with rmin >= same_r and a "
                             "margin >= margin over each case's runner-up",
                   "shift": {"sequences": list(SHIFT_SEQ), "crop_voxels": [2 * h for h in SHIFT_HALF], "block": 2,
                             "candidate_margin": SHIFT_MARGIN, "documented_id_margin": SHIFT_ID_MARGIN,
                             "volume": "RAS volumes cropped around the centroid of the case's label map (all sub-"
                                       "regions), 2 x 2 x 2 block means z-scored over the crop's non-zero blocks, unit "
                                       "vectors; r = dot product; rmin = minimum over the sequences; candidates: see "
                                       "shift_candidates()"}},
        "sources": {"brats2021_cases": len(ids),
                    "ucsf_pdgm_metadata": {"url": UCSF_META_URL, "file": "ucsf_pdgm/_downloads/" + ucsf_meta.name,
                                           "sha256": sha256_file(ucsf_meta)}},
        "counts": {"pairs": int(flat.size), "links": len(links),
                   "rmin_quantiles": {str(p): round(float(np.quantile(flat, p)), 4)
                                      for p in (0.5, 0.99, 0.999, 0.9999)},
                   "best_rmin_quantiles": {str(p): round(float(np.quantile(rmin.max(axis=1), p)), 4)
                                           for p in (0.5, 0.9, 0.99)},
                   "brain_dice_max": round(float(dice[iu].max()), 4),
                   "documented_links": len(documented), "shift": shift_stats},
        "links": links,
        "top_pairs": [{"ids": [ids[iu[0][k]], ids[iu[1][k]]], "rmin": round(float(flat[k]), 4),
                       "r": {q: round(float(r[q][iu[0][k], iu[1][k]]), 4) for q in SAME_SEQ},
                       "brain_dice": round(float(dice[iu[0][k], iu[1][k]]), 4)} for k in order],
        "documented_links": documented,
        "ucsf_unlinked": unlinked,
        "shift_candidates": cands,
    }


def slice_vector(s: np.ndarray, f: int = SAME_BLOCK) -> np.ndarray:
    """A 240 x 240 display slice -> f x f block means over its brain (non-zero) pixels, z-scored within the brain
    and zero outside (80 x 80)."""
    a = np.asarray(s, np.float32)
    nx, ny = a.shape[0] // f, a.shape[1] // f
    a = a[:nx * f, :ny * f]
    tot = a.reshape(nx, f, ny, f).sum(axis=(1, 3))
    n = (a != 0).reshape(nx, f, ny, f).sum(axis=(1, 3))
    brain = n > (f * f) // 2
    out = np.zeros((nx, ny), np.float32)
    if brain.sum() > 1:
        x = tot[brain] / n[brain]
        out[brain] = (x - x.mean()) / (x.std() + 1e-6)
    return out


def _slice_stack(job) -> tuple[str, dict]:
    case, files = job
    return case, {q: np.stack([slice_vector(display(v[:, :, z])) for z in range(v.shape[2])])
                  for q, v in ((s, ras_volume(str(files[s]))) for s in MSD_SEQ.values())}


def check_msd_followups(raw: Path = RAW, cache: Path | None = None, match_path: Path = MATCH,
                        workers: int = 12) -> dict:
    """Read-only check that the MSD subject groups cover every other time point of a BraTS patient: per kept MSD case
    and sequence, its cached slices (slice_vector) against the same slices of every BraTS training volume, r over the
    stack, rmin over the 4 sequences. Reports, per MSD case, the best BraTS case and the runner-up; a strong best
    match (margin >= 0.15) must be the case's own match or a Dice-linked same-subject scan of the match file, and an
    unmatched MSD case whose best BraTS case is on another side is listed for review. Prints a summary only."""
    cache = cache or compact_root() / MSD_ID
    assert_not_quarantined(raw)
    assert_not_quarantined(cache)
    ev = json.loads(match_path.read_text())
    msd = msd01_cases(cache)
    matched = {mt["msd01_case"]: mt["brats21_id"] for mt in ev["matches"]}
    linked = {(lk["msd01_case"], lk["brats21_id"]) for lk in ev["same_subject_links"]}
    cases = discover(raw / ROOT)
    ids = sorted(cases)
    side = {p["brats21_id"]: p["side"] for p in json.loads(OUT.read_text())["patients"]}     # the built crosswalk
    with _pool(workers) as ex:
        vols = dict(ex.map(_slice_stack, [(b, cases[b]) for b in ids], chunksize=4))
    rows = []
    for mc in sorted(msd):
        rs = []
        for q, s in MSD_SEQ.items():
            zs = sorted(msd[mc]["slices"][q])
            a = np.stack([slice_vector(np.asarray(Image.open(msd[mc]["slices"][q][z]).convert("L")))
                          for z in zs]).ravel()
            stack = np.stack([vols[b][s][zs].ravel() for b in ids])
            rs.append(stack @ a / (np.linalg.norm(stack, axis=1) * np.linalg.norm(a) + 1e-12))
        rmin = np.minimum.reduce(rs)
        o = np.argsort(-rmin, kind="stable")
        rows.append({"msd01_case": mc, "split": msd[mc]["split"], "matched": matched.get(mc), "best": ids[o[0]],
                     "best_rmin": round(float(rmin[o[0]]), 4), "runner_up_rmin": round(float(rmin[o[1]]), 4)})
    strong = [r for r in rows if r["best_rmin"] - r["runner_up_rmin"] >= 0.15 and r["best"] != r["matched"]]
    out = {"matched_best_is_match": sum(1 for r in rows if r["matched"] and r["best"] == r["matched"]),
           "matched": sum(1 for r in rows if r["matched"]),
           "unmatched_strong_best": len(strong),
           "unmatched_strong_best_not_linked": [r for r in strong if (r["msd01_case"], r["best"]) not in linked],
           "unmatched_best_on_other_side": [r for r in rows if not r["matched"] and side[r["best"]] != r["split"]]}
    return out


def patient_keys(ids, links: list[dict]) -> dict[str, str]:
    """BraTS2021 ID -> patient key (the lowest ID of its patient; union of the same-patient links)."""
    parent = {b: b for b in ids}

    def root(b):
        while parent[b] != b:
            parent[b] = parent[parent[b]]
            b = parent[b]
        return b

    for lk in links:
        for b in lk["ids"]:
            if b not in parent:
                raise CrosswalkError(f"same-patient link {lk['ids']}: {b} is not in the xlsx")
        a, b = sorted(root(x) for x in lk["ids"])
        parent[b] = a
    return {b: root(b) for b in ids}


# ---- crosswalk -----------------------------------------------------------------------------------------------------
def patient_ids(row: dict) -> dict:
    """tcia_patient_id / ucsf_id / upenn_id of one crosswalk row."""
    coll, pid = row[COLS["collection"]], row[COLS["patient"]]
    out = {"tcia_patient_id": pid if pid and pid != "new-not-previously-in-TCIA" else None, "ucsf_id": None,
           "upenn_id": None}
    if coll == "UCSF-PDGM":
        if not re.fullmatch(r"\d{1,4}", pid):
            raise CrosswalkError(f"{row['brats21_id']}: UCSF-PDGM PatientID {pid!r} is not a patient number")
        out["ucsf_id"] = f"UCSF-PDGM-{int(pid):04d}"
    elif coll == "UPENN-GBM":
        m = re.fullmatch(r"(UPENN-GBM-\d{5})_\d{2}", pid)
        if not m:
            raise CrosswalkError(f"{row['brats21_id']}: UPENN-GBM PatientID {pid!r} is not a scan ID")
        out["upenn_id"] = m.group(1)
    return out


def assemble(mapping: dict[str, dict], matches: list[dict], links: list[dict] = ()) -> list[dict]:
    """One record per BraTS2021 ID of the xlsx (sorted); see brain_tumour_lists for the fields. `links` are the
    same-patient links (linked_pairs): their IDs share the patient key, and a patient with two or more IDs trains
    (side_source same_patient; the conservative rule of 2026-11-01), unless one of its IDs is an MSD Task01 scan, whose
    cached side then holds for all of them and must be 'train' (anything else stops the build for review)."""
    by_brats = {}
    for mt in matches:
        if mt["brats21_id"] in by_brats:
            raise CrosswalkError(f"{mt['brats21_id']} matched twice")
        row = mapping.get(mt["brats21_id"])
        if row is None or row[COLS["task1"]] != "Training":
            raise CrosswalkError(f"{mt['brats21_id']} (MSD {mt['msd01_case']}) is not a Task 1 Training case")
        by_brats[mt["brats21_id"]] = mt
    key = patient_keys(sorted(mapping), list(links))
    size = Counter(key.values())
    msd_side: dict[str, set] = defaultdict(set)
    for b, mt in by_brats.items():
        msd_side[key[b]].add(mt["msd01_split"])
    for p, s in msd_side.items():
        if len(s) != 1:
            raise CrosswalkError(f"patient {p}: its MSD Task01 cases have different sides {sorted(s)}")
        if size[p] > 1 and s != {"train"}:
            raise CrosswalkError(f"patient {p}: its {size[p]} linked IDs must train, but its MSD Task01 scan keeps the "
                                 f"cached side {sorted(s)} (review)")
    out, seen = [], {}
    for b in sorted(mapping):
        row, mt, p = mapping[b], by_brats.get(b), key[b]
        ids = patient_ids(row)
        for k in ("ucsf_id", "upenn_id"):
            if ids[k] and ids[k] in seen:
                raise CrosswalkError(f"{ids[k]} maps to {seen[ids[k]]} and {b}")
            if ids[k]:
                seen[ids[k]] = b
        rec = {"brats21_id": b, "patient": p, "collection": row[COLS["collection"]], "site_id": row[COLS["site"]],
               **ids, "msd01_case": mt["msd01_case"] if mt else None,
               "msd01_group": mt["msd01_group"] if mt else None,
               "task1_cohort": row[COLS["task1"]], "task2_cohort": row[COLS["task2"]]}
        if p in msd_side:
            rec.update(side=next(iter(msd_side[p])), side_source="msd01")
        elif size[p] > 1:
            rec.update(side="train", side_source="same_patient")
        else:
            rec.update(side=hash_side(NAMESPACE, p, FRAC), side_source="hash")
        out.append(rec)
    return out


def linked_pairs(same: dict, review: dict, mapping: dict[str, dict]) -> tuple[list[dict], dict]:
    """The same-patient links the crosswalk applies, from brain_tumour_same_patient.json (the pixel-identical links,
    which must be Task 1 Training cases, and the links documented by the UCSF-PDGM metadata) and from the review file
    (pairs whose verdict is same / probable / plausible). Every shift-tolerant candidate needs a verdict, every verdict
    must be known, a pair is reviewed once and names xlsx IDs. Also returns the verdict of every reviewed pair."""
    verdicts = {}
    for p in review["pairs"]:
        k = tuple(sorted(p.get("ids") or []))
        if len(k) != 2 or k[0] == k[1] or p.get("verdict") not in VERDICTS or not p.get("note"):
            raise CrosswalkError(f"{REVIEW.name}: malformed review entry {p}")
        if k in verdicts:
            raise CrosswalkError(f"{REVIEW.name}: {list(k)} is reviewed twice")
        if any(b not in mapping for b in k):
            raise CrosswalkError(f"{REVIEW.name}: {list(k)} is not a pair of xlsx IDs")
        verdicts[k] = p
    missing = [c["ids"] for c in same.get("shift_candidates", []) if tuple(sorted(c["ids"])) not in verdicts]
    if missing:
        raise CrosswalkError(f"{len(missing)} shift-tolerant candidates have no verdict in {REVIEW.name}, e.g. "
                             f"{missing[:3]} (review them)")
    links = []
    for lk in same["links"]:
        if any(mapping.get(b, {}).get(COLS["task1"]) != "Training" for b in lk["ids"]):
            raise CrosswalkError(f"same-patient link {lk['ids']}: not Task 1 Training cases")
        links.append({"ids": sorted(lk["ids"]), "kind": "pixel"})
    for lk in same.get("documented_links", []):
        if any(b not in mapping for b in lk["ids"]):
            raise CrosswalkError(f"documented link {lk['ids']}: not xlsx IDs")
        links.append({"ids": sorted(lk["ids"]), "kind": "documented"})
    links += [{"ids": list(k), "kind": "reviewed", "verdict": p["verdict"]} for k, p in sorted(verdicts.items())
              if p["verdict"] in PLAUSIBLE]
    return links, {k: p["verdict"] for k, p in verdicts.items()}


def ambiguous_off_train(verdicts: dict, side: dict[str, str]) -> list[list[str]]:
    """Reviewed pairs left unlinked as 'ambiguous' whose IDs do not both train (the build stops on any): an ambiguous
    pair is unlinked only because a link would join two documented-different patients, never to keep a holdout."""
    return [list(k) for k, v in sorted(verdicts.items()) if v == "ambiguous" and {side[b] for b in k} != {"train"}]


def _joined_documented_patients(patients: list[dict], links: list[dict]) -> list[list[str]]:
    """Linked groups (without the documented links) that hold two or more distinct TCIA PatientIDs: groups the
    conservative rule keeps together although their source documents them as different patients (listed for review)."""
    tcia = {p["brats21_id"]: p["tcia_patient_id"] for p in patients}
    documented = {tuple(lk["ids"]) for lk in links if lk["kind"] == "documented"}
    key = patient_keys(sorted(tcia), [lk for lk in links if tuple(lk["ids"]) not in documented])
    groups: dict[str, list[str]] = defaultdict(list)
    for b, k in key.items():
        groups[k].append(b)
    return [sorted(g) for g in groups.values() if len({tcia[b] for b in g if tcia[b]}) > 1]


def build(raw: Path = RAW, match_path: Path = MATCH, cache: Path | None = None, same_path: Path = SAME,
          review_path: Path = REVIEW) -> dict:
    cache = cache or compact_root() / MSD_ID
    xlsx = raw / MAPPING
    assert_not_quarantined(xlsx)
    ev = json.loads(match_path.read_text())
    if ev["sources"]["msd01_records_sha256"] != sha256_file(cache / "records.jsonl"):
        raise CrosswalkError("the msd_task01_braintumour cache changed since the match; re-run --match")
    msd = msd01_cases(cache)
    for mt in ev["matches"]:
        if (msd[mt["msd01_case"]]["group"], msd[mt["msd01_case"]]["split"]) != (mt["msd01_group"], mt["msd01_split"]):
            raise CrosswalkError(f"{mt['msd01_case']}: cached group/split differ from the match file")
    same = json.loads(same_path.read_text())
    review = json.loads(review_path.read_text())
    mapping = read_mapping(xlsx)
    training = sorted(b for b, row in mapping.items() if row[COLS["task1"]] == "Training")
    if same["sources"]["brats2021_cases"] != len(training) or ev["sources"]["brats2021_cases"] != len(training):
        raise CrosswalkError("an evidence file was computed on another set of BraTS 2021 training cases")
    links, verdicts = linked_pairs(same, review, mapping)
    patients = assemble(mapping, ev["matches"], links)
    side = {p["brats21_id"]: p["side"] for p in patients}
    loose = ambiguous_off_train(verdicts, side)
    if loose:
        raise CrosswalkError(f"pairs left unlinked as ambiguous must both train: {loose[:3]} (review)")
    c = Counter
    groups = c(p["patient"] for p in patients)
    linked = {p["brats21_id"] for p in patients if groups[p["patient"]] > 1}
    moved = sorted(b for b in linked if side[b] == "train" and hash_side(NAMESPACE, b, FRAC) == "holdout")
    counts = {
        "patients": len(patients),
        "patient_keys": len(groups),
        "patients_with_two_or_more_ids": sorted(k for k, n in groups.items() if n > 1),
        "same_patient_links": dict(c(lk["kind"] for lk in links)),
        "review_verdicts": dict(sorted(c(verdicts.values()).items())),
        "linked_ids": len(linked),
        "linked_ids_by_collection": dict(sorted(c(p["collection"] for p in patients if p["brats21_id"] in linked).items())),
        "linked_ids_moved_from_holdout": moved,
        "linked_groups_joining_documented_patients": _joined_documented_patients(patients, links),
        "by_task1_cohort": dict(c(p["task1_cohort"] or "blank" for p in patients)),
        "by_side": dict(c(p["side"] for p in patients)),
        "by_side_source": dict(c(p["side_source"] for p in patients)),
        "ucsf_ids": sum(1 for p in patients if p["ucsf_id"]), "upenn_ids": sum(1 for p in patients if p["upenn_id"]),
        "tcia_patient_ids": sum(1 for p in patients if p["tcia_patient_id"]),
        "msd01_matched": sum(1 for p in patients if p["msd01_case"]),
        "msd01_matched_by_collection": dict(c(p["collection"] for p in patients if p["msd01_case"])),
        "msd01_side_differs_from_hash": sum(1 for p in patients if p["msd01_case"]
                                            and p["side"] != hash_side(NAMESPACE, p["patient"], FRAC)),
        "holdout_by_collection": dict(c(p["collection"] for p in patients if p["side"] == "holdout")),
        "task1_training_by_side": dict(c(p["side"] for p in patients if p["task1_cohort"] == "Training")),
        # sorted: a set's iteration order follows the per-run string hash seed, so the bytes would vary by run
        "task1_training_patients_by_side": dict(sorted(c(s for _, s in {(p["patient"], p["side"]) for p in patients
                                                                       if p["task1_cohort"] == "Training"}).items())),
    }
    return {
        "description": "Brain-tumour family patient crosswalk: one record per BraTS2021 ID of TCIA's "
                       "BraTS2021_MappingToTCIA.xlsx with its patient key, its source-collection IDs, its "
                       "msd_task01_braintumour training case when it is the same scan, and the train/holdout side "
                       "every entry holding the patient must use (see data_engine/fetch_lists/brain_tumour_crosswalk.py "
                       "and data_engine/adapters/custom/brain_tumour_lists.py)",
        "rule": "patient = the lowest BraTS2021 ID of the IDs that are one patient (brain_tumour_same_patient.json: "
                "pixel-identical links and links documented by the UCSF-PDGM metadata; "
                f"{review_path.name}: shift-tolerant candidates reviewed same / probable / plausible); otherwise the "
                "ID itself. side = the msd_task01_braintumour compact-cache split of the MSD Task01 training case "
                "that is the same scan as one of the patient's IDs (pixel match, brain_tumour_msd01_match.json) when "
                "there is one (it must be 'train' for a patient with several IDs); else 'train' for a patient with "
                "several IDs (conservative same-patient rule, coordinator decision 2026-11-01); else core's group hash "
                f"of '{NAMESPACE}::<patient>' with holdout_frac {FRAC} (Context.assign under holdout_namespace "
                f"'{NAMESPACE}'). ucsf_pdgm_* / upenn_gbm_* entries look patients up by ucsf_id / upenn_id or by the "
                "BraTS21 ID of their own metadata, take this side, and group a patient's scans together",
        "holdout": {"namespace": NAMESPACE, "frac": FRAC},
        "sources": {
            "brats2021_mapping": {"url": MAPPING_URL, "file": f"brats2021/{MAPPING}", "sha256": sha256_file(xlsx),
                                  "sheet": "TCIA", "patients": len(mapping)},
            "msd01_match": {"file": match_path.name, "sha256": sha256_file(match_path)},
            "msd01_cache": {"dir": f"compact/{MSD_ID}", "records_sha256": ev["sources"]["msd01_records_sha256"],
                            "config_hash": ev["sources"]["msd01_config_hash"]},
            "same_patient": {"file": same_path.name, "sha256": sha256_file(same_path)},
            "same_patient_review": {"file": review_path.name, "sha256": sha256_file(review_path)},
            "package_folders": {**TCIA_FOLDERS, "*": "new-not-previously-in-TCIA"},
        },
        "counts": counts,
        "patients": patients,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--match", action="store_true", help="re-match MSD Task01 cases (needs raw/brats2021 volumes)")
    ap.add_argument("--same-patient", action="store_true",
                    help="re-run the within-BraTS 2021 same-patient screens (needs raw/brats2021 volumes and the "
                         "UCSF-PDGM metadata CSV)")
    ap.add_argument("--check-msd-followups", action="store_true",
                    help="print the read-only MSD follow-up coverage check (needs raw/brats2021 volumes) and stop")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args(argv)
    if a.check_msd_followups:
        print(json.dumps(check_msd_followups(workers=a.workers), indent=1))
        return 0
    if a.match:
        ev = match(workers=a.workers)
        MATCH.write_text(json.dumps(ev, indent=1) + "\n")
        print("match", json.dumps(ev["counts"]), "sha256", sha256_file(MATCH))
    if a.same_patient:
        sp = same_patient(workers=a.workers)
        SAME.write_text(json.dumps(sp, indent=1) + "\n")
        print("same-patient", json.dumps(sp["counts"]), json.dumps(sp["links"]), json.dumps(sp["documented_links"]),
              "sha256", sha256_file(SAME))
    data = build()
    OUT.write_text(json.dumps(data, indent=1) + "\n")
    print("crosswalk", json.dumps(data["counts"]), "sha256", hashlib.sha256(OUT.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
