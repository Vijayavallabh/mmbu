"""Crop-tolerant and whole-image checks of the source images of DMID-ESD's crops (registry dmid_esd_object_class:
training_hold, license.needs_human (4) and (7); docs/compliance.md section 4, the DMID-ESD line of 2026-12-06, user
approval). Runs only after the ledger stamp of dmid_esd_object_class: every step that reads data refuses before reading
anything while the row is not approved. Training side only: this module never fetches, opens or names a benchmark image.
The crop-match against the benchmark reference sets gmai_val and gmai_test runs in the reference-hash builder's crop-match
mode (build_reference_hashes.crop_match_hf, the only module allowed to fetch them), which this module calls; the
whole-image check reads only the hashed reference sets in reference_hashes/ (the dev set's hashes included; never the dev
quarantine itself).

  uv run python -m data_engine.decontam.dmid_esd_crop_check plan          # dry run: gate, inputs, outputs, next step
  uv run python -m data_engine.decontam.dmid_esd_crop_check trace         # (a) every crop -> its original image(s)
  uv run python -m data_engine.decontam.dmid_esd_crop_check query         # (b) the 366 originals -> crop_match features
  uv run python -m data_engine.decontam.dmid_esd_crop_check query-dihedral   # (b') ... in their 8 dihedral variants
  uv run python -m data_engine.decontam.dmid_esd_crop_check twins         # (a') originals that share content (pixel test)
  uv run python -m data_engine.decontam.dmid_esd_crop_check twin-scan     # (a'') every pair of originals at scale 1
  uv run python -m data_engine.decontam.dmid_esd_crop_check calibrate     # (b) the cutoff, on DMID-ESD training images
  uv run python -m data_engine.decontam.dmid_esd_crop_check twin-fits     # (a'''') the calibrations' fits, pixel test
  uv run python -m data_engine.decontam.dmid_esd_crop_check twin-scan-ms  # (a''') every pair at ratios 0.25 to 4
  uv run python -m data_engine.decontam.dmid_esd_crop_check rotation-probe   # other angles: reported, never gated
  uv run python -m data_engine.decontam.dmid_esd_crop_check approval-template   # the decision record the user fills in
  uv run python -m data_engine.decontam.dmid_esd_crop_check crop-match    # (c) gmai_val and gmai_test, counts only
  uv run python -m data_engine.decontam.dmid_esd_crop_check whole-image   # (e) the originals vs every reference set
  uv run python -m data_engine.decontam.dmid_esd_crop_check apply         # (d) + (e): training_exclude list and report
  (--workers: processes, default 5, at most MAX_WORKERS; run with OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 so that BLAS
  threads do not multiply them: calibrate on 2026-12-11 used about 15 cores with 5 workers)

Before it: `uv run python -m data_engine.download dmid_esd_object_class` (bytes and md5 checked; the RAR extracted under
fetch_config dmid_esd) and readme.docx read (what the masks and label files hold). Tier B: numbers only, no image is
viewed or sent anywhere.

Why: the entry's 11,062 single-object crops ('sub-images') are cut from DMID-ESD's 366 original darkfield images, which
are the images of a benchmark source (registry needs_human (4)). A benchmark item shows a whole source image (resized,
the annotated area possibly marked), so whole-image hashes of a crop cannot meet it: the originals are matched instead,
and every crop of a matching original is dropped.

CHECK_VERSION 2 (redesign of 2026-12-11; user decision of 2026-12-10 'Redesign the check (moonshot)'). The first run
(2026-12-10, version 1) did not hold: 4,535 crops untraced (all 4,532 spirochaete crops of 256 x 256 px are resized
copies, not cuts), 938 of 960 high negatives came from pairs of originals that share content (overlapping fields, the
same field at another magnification or time), and the misses were sparse fields. Version 2 adds three rules, each with
its own test, and leaves crop_match, query, crop-match and whole-image unchanged:
  - trace layer C: a crop no exact cut explains is traced to a placed crop it was resized from: nearest-neighbour
    resizing (any of the 8 dihedral variants) reproduced up to a brightness / contrast change (NN_NCC, NN_RMSE), or a
    rotation about the centre by any angle, with or without a flip (ROT_NCC inside the inscribed disk). It is linked to
    the originals of every source that passes (conservative); an untraced crop is still dropped.
  - twins: pairs of originals that share content are found by a PIXEL test, independent of the matcher's score: the
    matcher's Hough voting (all top cells, TWIN_PROPOSAL_MIN inliers) only proposes a transform; the decision is the
    band-pass NCC of the two training images over their overlap at the refined transform (global, or in enough
    TWIN_TILE tiles), which must exceed every one of TWIN_NULL_TRIALS random placements of originals with no proposal
    between them by a margin. Twin groups (pixel-identical originals included) are one unit everywhere: never two
    members in one calibration mosaic, never a negative pair, and dropped together (a twin of a matching original is
    dropped with it).
  - sparse originals: an original with fewer than SPARSE_MIN_ROBUST keypoints that can survive the smallest gated scale
    (sigma * PASS_MIN_SCALE >= ROBUST_SIGMA) cannot be verified by the matcher: it is not calibrated as found, its twin
    group is dropped from training (conservative), and the recall bar is computed over the other originals.
The fix round of 2026-12-11 (after the review of e8b329a) adds, without changing trace, query, twins or calibrate:
  - twin-scan: an exhaustive pixel scan of every pair of originals, an apply-only supplement of the twin groups (below);
  - the user's approval: crop-match, whole-image and apply refuse without the decision record (below);
  - layer C's id-group cross-check as an assertion, and apply checks the trace's constants.
CHECK_VERSION 3 (round 3, 2026-12-11; after the review of 12e457f; trace, query, twins and the scale-1 scan stay version
2's and their files are reused as they are):
  - turned or mirrored benchmark items: crop_match has no rotation or mirroring, so every original is matched in its 8
    dihedral variants (query-dihedral, QUERY_D; crop-match scores an original by its best variant), and the version-3
    calibration (SEED_V3) adds a dihedral copy of every gated setting (the whole reference quarter-turned and / or
    mirrored) judged by the same bar; its negatives take each original's best variant. Rotations by other angles are a
    residual, measured by the rotation probe (reported, never gated).
  - twins at every magnification, two more apply-only supplements: twin-fits (every fit of the matcher between two
    originals in the version-2 and version-3 calibrations, decided by the twins step's own pixel test, with decoys for
    its false-twin rate) and twin-scan-ms (every pair at a grid of ratios 0.25 to 4 in every dihedral variant, coarse to
    fine; 2-D agreeing tiles; its bar from its own chance tail).
  - the user's approval pins every module that decides a run (APPROVAL_MODULES), and the builder's crop-match mode asks
    for it on any DMID-ESD query (build_reference_hashes.crop_match_hf: is_dmid_query), so no path fetches or matches the
    benchmark for this entry without it.

trace (a): each crop is located in its original by exact pixel comparison (numbers only). First through the label
files' boxes (any XML element with xmin / ymin / xmax / ymax children, e.g. Pascal VOC): the box and its neighbours under
the 0- / 1-based and exclusive / inclusive conventions, padded by 0..MAX_PAD px and clipped to the image, are compared
byte for byte with every crop of that size (RGB). A crop no box explains is searched in every original: its most varied
grey row is found with bytes.find and each hit is confirmed over the whole crop (RGB, exact). A crop found in several
originals (byte-identical originals) is linked to all of them, so it drops if any of them matches. Layer C (above) then
traces resized copies of placed crops. A crop that is too small or too uniform to pin down (MIN_SIDE, MIN_DISTINCT), that
is found nowhere, or whose search row is too common (MAX_ROW_HITS) and that layer C does not trace is untraced, and an
untraced crop is dropped (section 4 line). TRACE in STATE_DIR keeps the placement of every crop (training side only; it
can also give the crops a source-image group later). Layer C's cross-check (an assertion, resized_group_check): the
release's resized crops come in id-groups of RESIZED_GROUP consecutive ids from RESIZED_FIRST, each group made from one
cut, so every crop layer C traces must lie in such a group, each group must have a nearest-neighbour member (an exact
reproduction) and all of its layer-C members must share a source. trace stops on a violation (the trace file keeps the
check's result) and apply refuses such a trace, or one traced with other constants than trace_constants().

query (b): the 366 originals at their own size (no cap, no doubling, no overlay suppression: as Lizard's regions) are
reduced to crop_match.features (keypoint hashes and geometry; no pixel is written) in QUERY, with the entry, the
crop_match constants and the inputs digest; the builder's crop-match mode reads it.

twins (a'): TWINS in STATE_DIR: the proposals, every proposal pair's pixel scores, the null distribution, the thresholds
it gives and the twin groups (training side only, numbers only).

twin-scan (a''): SCAN in STATE_DIR, an apply-only supplement of the twin groups (rule registered 2026-12-11 before its
run; the review of e8b329a found pairs that share content but that the matcher never proposed). Every pair of originals
is scanned at scale 1 in each of the SCAN_VARIANTS dihedral variants of the second one: the masked NCC of the two images,
band-passed at 1 / SCAN_FACTOR resolution, over every translation whose overlap holds at least SCAN_MIN_OVERLAP_FRAC of
the smaller image and SCAN_MIN_OVERLAP full-resolution px gives two candidate translations (the best NCC, and the best
NCC x sqrt(overlap)); each is refined at full resolution within SCAN_OFFSET_PX px (band-pass NCC on every
SCAN_OFFSET_STRIDE-th row and column; steps of 2 px, then the best one's neighbours), and the twins step's tile test
(tile_count: TWIN_TILE px tiles of the band-passed images, both sides with structure, NCC >= TWIN_TILE_NCC) counts the
agreeing tiles at the refined offset. Pairs with at least SCAN_PIXEL_MIN tiles also get pixel_evidence (scale and
translation refined: the twins step's own measure). A pair not yet in one twin group is a supplement twin pair when
either count reaches SCAN_TILE_BAR, which sits above the chance tail of such a scan: the reviewer's same-magnification
scan of 2026-12-11 (one variant) counted the non-twin pairs by agreeing tiles as 0: 57,610, 1: 7,407, 2: 1,344, 3: 285,
4: 60, 5: 9, 6: 7, 7: 2 and none from 8 to 17; at the decay from 2 to 5 tiles (each tile about 0.2 times as many pairs
at or above it) that extrapolates to about 0.02 pairs at 10 or more per variant, 0.2 over 8 variants. SCAN keeps the
tail as this scan measures it (per variant), the official twin pairs' scores (positive controls) and every pair added,
with its numbers.
The supplement only adds drops, so the calibration stands as it is; apply drops the twin groups of the official pairs and
the supplements' together. This scan is exhaustive over pairs, translations and dihedral variants at scale 1 only;
twin-fits and twin-scan-ms (below) cover the other magnifications.

query-dihedral (b'): QUERY_D, the builder's crop-match format with the 366 x 8 names '<original>~v<k>' (variant k of
dihedral()): each variant's features computed on the transformed original exactly as query computes the original's own
(variant 0 must reproduce QUERY, checked).

twin-fits (a''''): FITS in STATE_DIR, an apply-only supplement (rule registered in round 3 before its run). Every fit of
the matcher with >= TWIN_PROPOSAL_MIN inliers (each of the top TWIN_TOP_CELLS Hough cells) of an original (any variant)
on a calibration reference it is not part of, in the version-3 calibration (its fits file, CAL_FITS) and in version 2's
(recomputed: its references follow from SEED_V2 and the official twin groups), is mapped onto every mosaic member whose
rectangle the original's footprint overlaps (>= FIT_MIN_OVERLAP reference px) and decided by the twins step's pixel test
there (pixel_evidence refined, is_twin at twins.json's cutoffs), between the original's variant and the member's variant
in that reference. Pairs already in one twin group are skipped. Decoys (each proposal again with the member in another,
seeded dihedral variant) measure the pixel test's false-twin rate on such proposals.

twin-scan-ms (a'''): SCAN_MS in STATE_DIR, an apply-only supplement (rule registered in round 3 before its run). Every
pair of originals, every dihedral variant of the second, at every ratio r = 2^(k / SCAN_MS_STEPS) of SCAN_MS_RATIOS (0.25
to 4: the second's variant = r x the first + t; the smaller-shown image is resampled), coarse to fine: level 1 masked NCC
over every translation of band-passed SCAN_MS_FACTOR1-px block means (it tolerates the half grid step of scale error);
for each ratio the best variant by NCC and by NCC x sqrt(overlap) goes to level 2: sub-scales within the half grid step
(SCAN_MS_SUB steps, the anchor at the overlap's centre kept, then moved by +- SCAN_MS_SHIFT2 px at SCAN_FACTOR px) and a
parabolic peak, so the refinement reaches every ratio between two grid ratios; level 3 refines the offset at full
resolution and counts agreeing tiles with 2-D content on both sides (tile_counts_2d: no straight-edge tiles such as field
borders); counts >= SCAN_MS_PIXEL_MIN also get pixel_evidence. A pair's score at a ratio is its candidates' best; its
score is its best ratio's. The bar (ms_bar) comes from the scan's own chance tail (pairs not in one group): the larger of
SCAN_MS_BAR_FLOOR and the smallest count at which the tail's geometric decay leaves <= SCAN_MS_ALPHA chance pairs.
SCAN_MS keeps the tail per ratio and pooled, the bar's derivation, the known twin pairs' scores (positive controls) and
every pair added with its numbers.

rotation-probe: PROBE_ORIGINALS non-sparse originals (PROBE_SEED) each shown alone at full scale, rotated by PROBE_ANGLES
(and the 0 / 90 degree controls), scored by their best dihedral variant: recall per angle, reported in PROBE_LOG.

Approval: crop-match, whole-image and apply refuse unless APPROVAL_RECORD, a decision record the user writes
(approval-template prints one to fill in; agents never write it), approves CHECK_VERSION at a commit whose copies of
every APPROVAL_MODULES file are the ones running (sha256 against the files and against git), with each of
APPROVAL_RULINGS set to true (item_model_premise among them: the user accepts the benchmark's item model this check
assumes); the builder's crop-match mode refuses any DMID-ESD query (its entry, or any name of a DMID-ESD original or of
one of its dihedral variants, whatever entry it claims) unless the same record holds. Round 3, fix 2 (2026-12-12, gate
and completeness only; no rule of any run changed): APPROVAL_MODULES also pins hashing.py (crop_match.grey's overlay
suppression) and index.py (the whole-image check), is_dmid_query takes any DMID-ESD name, and apply requires each
crop-match result to have read EXPECTED_SET_IMAGES images.

calibrate (b): the matcher's cutoff (crop_match.MIN_INLIERS) is checked on DMID-ESD's own originals only (no benchmark
image). Positives: mosaics of MOSAIC_SIZE originals on a black canvas (darkfield fields; at most one member of a twin
group per mosaic), resized by each CAL_SCALES factor, with and without a drawn outline in a saturated colour,
JPEG-compressed, and a set of degradations (CAL_DEGRADE); each original in a mosaic must score at or above the cutoff and
be localised (scale within 10 %, centre within 5 % of its size). Negatives: every (original, mosaic) pair whose twin group
has no member in the mosaic, i.e. other fields of the same microscope and preparation. The cutoff holds when every
setting with scale >= PASS_MIN_SCALE reaches PASS_RECALL over the originals that are not sparse and at most PASS_NEG_FRAC
of the negative pairs reach the cutoff. The log also gives the version-1 accounting (pixel-identical originals the only
twins; every original a positive) and version 2's identity-only matching for comparison. Version 3: every original is
scored by the dihedral query (a positive by its variant in the reference, which the truth is stated for; a negative by
its best variant), and every gated setting has a dihedral copy (variant 1 + (mosaic + setting) % 7), each copy its own
gated setting. The seed is fixed (SEED_V3, registered with the rules before the run). If the cutoff does not hold,
crop-match and apply refuse: the training_hold stays and the user is asked. The log (CALIBRATION_LOG) holds numbers only;
CAL_FITS keeps the matcher's fits of originals on references they are not part of (twin-fits' proposals).

crop-match (c): build_reference_hashes.crop_match_hf on gmai_val and gmai_test with QUERY_D, under the section 4 line
(APPROVAL, checked by the builder before any download) and the user's approval record (checked by both): every image of
each set is read and processed, raw files are deleted, and only the training-side result is kept (per original variant
its best score; the variants at or above the cutoff; an original matches when any of its variants does).
No benchmark hash, id, name or metadata is kept and no reference set is added.

whole-image (e): the 366 originals are hashed exactly as build_shards hashes a training image (Deduper: raw and
de-padded candidate hashes) and matched against every reference .npz in reference_hashes/ (every set of
build_shards.required_reference_sets(), the dev set and its revisions included, must be present; each row under its
set's rule, dihedral rows included; files in sorted order, so MMBU_REF_SIGNS_CACHE shares the data build's sign matrix).
WHOLE keeps the training-side originals hit and counts only (no reference id, set name per hit or distance). An
unreadable original cannot be shown clean: its crops are dropped too.

apply (d) + (e): refuses unless the user's approval holds and the trace (version 2, these constants, its id-group
cross-check passing), the query and dihedral query files, the twins, the scale-1 scan, the passing calibration, the
matcher-fit supplement, the multi-scale scan, exactly one complete crop-match result per REQUIRED_SETS set (this entry,
the dihedral query file, this cutoff, unreadable 0, unprocessable 0, and the set's EXPECTED_SET_IMAGES images read) and
the whole-image result all belong to the inputs on disk. It writes DROP_LIST
(data_engine/fetch_lists/dmid_esd_crop_drop.json: the crop ids to drop, the pattern for the registry's training_exclude,
counts) and REPORT (counts only), and prints the registry training_exclude block (apply --write-registry inserts it into
the entry's YAML as text, refusing when anything but that key would change). The dropped originals are the twin groups
(the official pairs and the three supplements together) of every original that matched in (c) or (e), was unreadable in
(e) or is sparse; the crop ids are every crop linked to a dropped original, and every untraced crop;
build_shards.apply_exclusions drops them (each crop is its own group). The training_hold is lifted by a person only
after the block is in the registry, and the standard dedup of the crops still runs as usual. Counts never steer data
weighting (docs/compliance.md section 4).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw
from scipy import fft as sfft
from scipy import ndimage

from data_engine.decontam import crop_match as cm
from data_engine.guard import ComplianceError, assert_not_quarantined

REPO = Path(__file__).resolve().parents[2]
ENTRY_ID = "dmid_esd_object_class"
ENTRY_YAML = REPO / "data_engine" / "registry" / "datasets" / f"{ENTRY_ID}.yaml"
RAW = Path("/home/prachh/work/mmbu/raw/dmid_esd")              # data_engine.download.raw_dir (download_group dmid_esd)
ORIGINALS_DIR, LABELS_DIR, SUB_DIR = "original images", "label files", "sub-images"
ORIGINAL = re.compile(r"^(\d+)\.png$")                           # DMID-ESD/original images/<N>.png (RAR5 file headers)
LABEL_FILE = re.compile(r"^(\d+)\.xml$")                         # DMID-ESD/label files/<N>.xml
EXPECTED_ORIGINALS = 366
CHECK_VERSION = 3                            # 2026-12-11 round 3: dihedral matching and calibration, twin supplements
TRACE_VERSION = TWINS_VERSION = SCAN_VERSION = 2   # trace, twins and the scale-1 scan are version 2's, unchanged
STATE_DIR = Path("/home/prachh/work/mmbu/dedup_only/dmid_esd_object_class")   # outside raw/: the adapter refuses extras
# version-2 file names: the version-1 run's trace.json and calibration log stay as its record
TRACE, QUERY, WHOLE, TWINS = "trace_v2.json", "query_features.npz", "whole_image.json", "twins.json"
SCAN = "twin_scan.json"                      # the exhaustive twin scan (an apply-only supplement of TWINS)
# version-3 files (round 3): the dihedral query, the calibration's matcher fits between originals, the twin supplement
# from those fits and the multi-scale dihedral scan
QUERY_D, CAL_FITS, FITS, SCAN_MS = ("query_dihedral.npz", "calibration_fits_v3.json", "twin_fits.json",
                                    "twin_scan_ms.json")
VARIANT_SEP = "~v"                           # a dihedral query's names: '<original>~v<variant>' (dihedral())
RESULT = "crop_match_{}.json"
CALIBRATION_LOG_V2 = Path("/home/prachh/work/mmbu/logs/dmid_esd_crop_calibration_v2.json")   # version 2's record
CALIBRATION_LOG = Path("/home/prachh/work/mmbu/logs/dmid_esd_crop_calibration_v3.json")
PROBE_LOG = Path("/home/prachh/work/mmbu/logs/dmid_esd_crop_rotation_probe.json")             # reported, not gated
REPORT = Path("/home/prachh/work/mmbu/logs/dmid_esd_crop_check.json")
DROP_LIST = REPO / "data_engine" / "fetch_lists" / "dmid_esd_crop_drop.json"
TRAINING_EXCLUDE_PATTERN = r"(?<![0-9A-Za-z_])((?:ero|spi)_\d+)(?![0-9A-Za-z_])"
REQUIRED_SETS = ("gmai_val", "gmai_test")    # reference-set ids of the approved check (docs/compliance.md section 4)
# images every crop-match result must have read (apply refuses others): the counts of the benchmark's repository at
# revision a8c7450a, as the whole-image rebuild of 2026-12-02 hashed them (build_reference_hashes.REFERENCE_SETS
# comment) and as Lizard's crop-match run of 2026-12-01 read them (data_engine/fetch_lists/lizard_crop_drop.json
# per_set); another count means a partial fetch or another revision of the benchmark, which a person looks at first
EXPECTED_SET_IMAGES = {"gmai_val": 4550, "gmai_test": 21281}
APPROVAL = ("Added 2026-12-06 (user approval): a crop-tolerant check of the source images of "
            "`dmid_esd_object_class`")       # the opening of the section 4 line (the builder checks it is there)
STAMP_BATCH = "docs/ledger_decisions/2026-12-07a.json"
MODULE_PATH = "data_engine/decontam/dmid_esd_crop_check.py"
# the modules whose code decides what a crop-match, whole-image or apply run does: the approval pins each one at its
# commit (hashing.py: crop_match.grey's overlay suppression and the whole-image hashes; index.py: the whole-image check)
APPROVAL_MODULES = (MODULE_PATH, "data_engine/decontam/crop_match.py", "data_engine/decontam/build_reference_hashes.py",
                    "data_engine/decontam/hashing.py", "data_engine/decontam/index.py")
# the user's approval of this version (a decision record a person writes; approval-template prints one to fill in)
APPROVAL_RECORD = REPO / "docs" / "ledger_decisions" / "dmid_esd_crop_check_v3.json"
APPROVAL_RULINGS = {                         # each must be true in the record
    "twins_count_as_neither": "The approved bar of 2026-12-10 (recall >= 0.95 in each gated setting at scale >= 0.25; "
                              "at most 0.1 % false matches) is measured with twin groups as one unit: an original that "
                              "is not in a calibration mosaic but whose twin is counts as neither a positive nor a "
                              "negative for that mosaic.",
    "sparse_outside_the_recall_bar": "Sparse originals (fewer than 30 keypoints usable at scale 0.25) are left out of "
                                     "the recall bar and are dropped from training with their twin groups.",
    "sparse_threshold_set_after_the_misses": "Noted: the sparse threshold of 30 was set after seeing the 25 misses of "
                                             "2026-12-10 (all had at most 26 such keypoints at the registered sigma), "
                                             "then registered before the version-2 and version-3 runs with fresh "
                                             "seeds.",
    "twin_supplements": "apply also drops the twin groups of three supplements that only add drops: the scale-1 scan "
                        "(>= 10 agreeing tiles, any dihedral variant), the matcher-fit proposals (every fit with >= 3 "
                        "inliers between two originals in the version-2 and version-3 calibrations, decided by the "
                        "twins step's pixel test) and the multi-scale dihedral scan (ratios 0.25 to 4, its bar above "
                        "its measured chance tail). Weak twins below these bars remain a residual risk (numbers in "
                        "the proposal).",
    "dihedral_calibration_and_matching": "crop-match scores each original in its 8 quarter-turned and mirrored "
                                         "variants (best variant counts), and the version-3 calibration has a "
                                         "turned or mirrored copy of every gated setting, judged by the same bar. "
                                         "Rotations by other angles are not covered (a reported probe gives their "
                                         "recall).",
    "item_model_premise": "Accepted as the premise of this check: the benchmark's items of this source (gmai_val, "
                          "gmai_test) show the whole original image, as the benchmark's paper describes (arXiv "
                          "2408.03361v7, section 3 and Tables 4 and 7): images standardised by the SA-Med2D-20M "
                          "protocol (per-image min-max scaling), shown unmarked or with a region marked by a box, mask "
                          "or contour (the paper's four granularities; this is a segmentation source of 120 cases). "
                          "Items showing a crop around single objects, opaque fills over the erythrocytes, histogram "
                          "equalisation or rotations by angles other than quarter turns are not reliably caught "
                          "(numbers in the proposal).",
}
WORKERS = 5                                  # default processes (shared node)
MAX_WORKERS = 15                             # --workers at most this (with BLAS threads at 1: at most 16 processes)
CROP_MATCH_WORKERS = 4                       # build_reference_hashes.CROP_MATCH_WORKERS
# tracing
MAX_PAD = 4                                  # px of padding around a label box tried on each side
START_SHIFTS, END_SHIFTS = (0, -1), (0, 1)   # 0- / 1-based starts, exclusive / inclusive ends
MIN_SIDE = 4                                 # a crop with a shorter side is not traced
MIN_DISTINCT = 4                             # grey levels a crop (and its search row) needs to be traced
MAX_ROW_HITS = 20000                         # search-row hits in one original before the crop counts as unpinnable
MAX_UNTRACED_FRAC = 0.02                     # apply refuses above it (the tracing failed systematically: ask the user)
# trace layer C: resized copies of placed crops (CHECK_VERSION 2)
NN_NCC = 0.99                                # nearest-neighbour path: NCC (per-channel centred) of crop and source ...
NN_RMSE = 1.0                                # ... and RMSE in grey levels after one brightness / contrast fit for all
                                             # channels (rounding alone gives about 0.3; the decisive test)
NN_MERGE_SLACK = 2                           # source rows / columns beyond the crop's distinct runs (identical neighbours)
ROT_NCC = 0.98                               # rotation path: NCC inside the disk at the best angle
ROT_DISK = 0.94                              # disk radius / half the shorter side (inside the image at every angle)
ROT_TOPK = 10                                # sources verified per crop, ranked by a rotation-invariant descriptor
ROT_RINGS, ROT_QUANTILES = 32, 32            # the descriptor: ring means and grey-level quantiles inside the disk
ROT_COARSE_SIDE = 64                         # coarse angle search on images reduced to this shorter side
ROT_COARSE_STEP, ROT_FINE_STEP = 2.0, 0.25   # degrees
LAYER_C_MAX_SHAPES = 16                      # crop shapes that get the rotation path (most frequent first)
# layer C's cross-check (an assertion; not a trace constant): the release's resized crops spi_1133 .. spi_5664 come in
# id-groups of 4 consecutive ids, each group made from one cut (2026-12-11: 1,133 groups, 2 nearest-neighbour copies and
# 2 rotated ones each)
RESIZED_PREFIX, RESIZED_FIRST, RESIZED_GROUP, RESIZED_GROUPS = "spi", 1133, 4, 1133
# twins: originals that share content (CHECK_VERSION 2)
TWIN_PROPOSAL_MIN = 3                        # inliers of a Hough cell for a proposal (the pixel test decides)
TWIN_TOP_CELLS = 12                          # Hough cells per pair turned into proposals
TWIN_HP_SIGMA = 8.0                          # band-pass: x - gauss(x, 8 frame px), then gauss 0.7 (no illumination)
TWIN_MIN_OVERLAP = 10_000                    # overlap px (coarser image's frame) for the global test
TWIN_REFINE_SIDE = 256                       # refinement grid (longer side of the overlap)
TWIN_TILE = 48                               # local test: tiles of this side (frame px) ...
TWIN_TILE_NCC = 0.9                          # ... agree at this band-pass NCC, both sides with structure ...
TWIN_STRUCT_STD = 0.01                       # ... (band-pass std of a tile side, grey in [0, 1])
TWIN_NULL_TRIALS = 2000                      # random placements of originals with no proposal between them
TWIN_NULL_SEED = 20261211
TWIN_NULL_MARGIN = 0.05                      # global cutoff: the null's maximum + this, at least ...
TWIN_NCC_FLOOR = 0.35                        # ... this
TWIN_TILE_MARGIN = 2                         # tile cutoff: the null's maximum count + this, at least ...
TWIN_TILE_FLOOR = 3                          # ... this
# exhaustive twin scan: an apply-only supplement of the twin groups (fix round of 2026-12-11; this rule was registered
# in a commit before its run; module docstring)
SCAN_FACTOR = 4                              # coarse search on block means of SCAN_FACTOR x SCAN_FACTOR px, band-passed
SCAN_COARSE_LP = 0.35                        # (x - gauss(x, TWIN_HP_SIGMA / SCAN_FACTOR), then gauss of this sigma)
SCAN_TILE_BAR = 10                           # a supplement twin pair: >= this many agreeing tiles (scan or refined)
SCAN_MIN_OVERLAP_FRAC = 0.05                 # translations searched: overlap >= this share of the smaller image and ...
SCAN_MIN_OVERLAP = SCAN_TILE_BAR * TWIN_TILE * TWIN_TILE   # ... >= this many full-resolution px (room for the bar)
SCAN_OFFSET_PX = 4                           # full resolution: offsets within +- this of a coarse translation, ranked
SCAN_OFFSET_STRIDE = 2                       # by band-pass NCC on every SCAN_OFFSET_STRIDE-th row and column
SCAN_VARIANTS = 8                            # dihedral variants of the second original (dihedral(): turns, flip)
SCAN_PIXEL_MIN = 3                           # pairs with >= this many agreeing tiles also get pixel_evidence
# matcher-fit twin proposals (round 3; an apply-only supplement): every fit with >= TWIN_PROPOSAL_MIN inliers (top
# TWIN_TOP_CELLS Hough cells) of an original on a calibration reference that it is not part of, in the version-2 and the
# version-3 calibrations, becomes a proposal between that original and every mosaic member its footprint overlaps; the
# twins step's pixel test (pixel_evidence, is_twin at twins.json's cutoffs) decides
FIT_MIN_OVERLAP = 64                         # footprint x member overlap in reference px (tiny ones say nothing)
FIT_DEDUP_LOG2, FIT_DEDUP_PX = 0.05, 12.0    # proposals of one (original, variant, member, variant) closer than this are
                                             # one (log2 scale, translation px): the highest-scoring is kept
FIT_DECOY_SEED = 20261214                    # decoys: each proposal again with the member in another dihedral variant
# the multi-scale dihedral twin scan (round 3; an apply-only supplement): every pair, every dihedral variant of the
# second original, every ratio of SCAN_MS_RATIOS (r: second = r x first), coarse-to-fine (module docstring)
SCAN_MS_STEPS, SCAN_MS_OCTAVES = 8, 2        # grid: 2^(k / 8) for k = -16 .. 16 (0.25 .. 4), 33 ratios
SCAN_MS_SCALES = tuple(2.0 ** (-k / SCAN_MS_STEPS) for k in range(SCAN_MS_STEPS * SCAN_MS_OCTAVES + 1))  # 1 .. 0.25
SCAN_MS_FACTOR1, SCAN_MS_LP1 = 8, 0.7        # level 1: block means of 8 px, band-passed (hp TWIN_HP_SIGMA / 8, lp 0.7)
SCAN_MS_SUB = 1.0 / 32                       # level 2 (SCAN_FACTOR px): sub-scales in steps of 1/32 octave ...
SCAN_MS_SUB_STEPS = 2                        # ... within +- 2 steps (+- 1/16 octave: the half grid step; every grid
                                             # ratio is refined, so a ratio between two is reached from the nearer)
SCAN_MS_SHIFT2 = 4                           # level 2: the anchor within +- 4 coarse px (16 px) of level 1's
SCAN_MS_PIXEL_MIN = 5                        # level 3 counts >= this: pixel_evidence too (scale and offset refined)
SCAN_MS_EDGE = 0.8                           # a tile counts only with 2-D content on both sides: row means and column
                                             # means each explain < this share of its variance (no straight edges)
SCAN_MS_BAR_FLOOR = 10                       # the bar: at least the scale-1 scan's, and ...
SCAN_MS_ALPHA = 0.1                          # ... above the chance tail: <= this many chance pairs expected at or above
SCAN_MS_FIT_MIN = 20                         # tail points with >= this many pairs fit the tail's geometric decay
SCAN_MS_RHO_FALLBACK = 0.35                  # decay per tile when fewer than two points fit (the scale-1 scan's)
# rotations by other angles (reported, never gated): a pre-registered probe
PROBE_ANGLES, PROBE_CONTROLS = (15.0, 30.0, 45.0), (0.0, 90.0)
PROBE_ORIGINALS, PROBE_SEED = 40, 20261215
# sparse originals (CHECK_VERSION 2)
ROBUST_SIGMA = cm.SIGMA0 * 2.0 ** (0.5 / cm.INTERVALS) / 2.0   # smallest keypoint sigma of a doubled reference (0.898 px)
SPARSE_MIN_ROBUST = 5 * cm.MIN_INLIERS       # keypoints usable at PASS_MIN_SCALE an original needs (30)
# calibration (training images only)
SEED = 20261207                              # version 1 (2026-12-10)
SEED_V2 = 20261211                           # version 2: registered with the rules before the run
SEED_V3 = 20261212                           # version 3 (round 3): registered with the rules before the run
# version 3: every gated setting also as a dihedral copy (a quarter turn and / or a mirror of the whole reference):
# mosaic gi's copy of gated setting si is variant 1 + (gi + si) % 7, so every variant 1..7 appears in every setting
MOSAIC_SIZE = 4
MOSAIC_GAP = 64
MOSAIC_BG = (0, 0, 0)                        # darkfield fields sit on black
CAL_SCALES = (1.0, 0.5, 0.35, 0.25, 0.18, 0.13, 0.1)
CAL_DEGRADE = tuple((0.25, d) for d in ("nearest", "bilinear", "jpeg50", "grey", "gamma"))
JPEG_QUALITY = 85
OUTLINE_COLOURS = ((255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0))
OUTLINE_WIDTH = 3
PASS_MIN_SCALE = 0.25
PASS_RECALL = 0.95
PASS_NEG_FRAC = 0.001
MIN_CAL_ORIGINALS = 100                      # a calibration on fewer originals (calibrate --sample) does not count


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _shown(path: Path) -> str:
    """path relative to the repository when it is inside it, else as it is."""
    p = Path(path)
    return p.relative_to(REPO).as_posix() if p.is_relative_to(REPO) else str(p)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def name_key(name: str) -> tuple:
    """Sort key of 'orig_12' / 'ero_7' ids: (prefix, number)."""
    prefix, _, num = name.rpartition("_")
    return prefix, int(num) if num.isdigit() else -1, num


def load_entry() -> dict:
    return yaml.safe_load(ENTRY_YAML.read_text())


def gate(ledger: dict | None = None, entries: dict | None = None) -> None:
    """The ledger gate of dmid_esd_object_class (approval, unchanged terms, tier): ComplianceError while it is not
    approved, raised before anything is read."""
    from data_engine.registry import ledger as L
    entries = {ENTRY_ID: load_entry()} if entries is None else entries
    try:
        L.assert_dataset_approved(ENTRY_ID, ledger, entries)
    except ComplianceError as e:
        raise ComplianceError(
            f"{ENTRY_ID}: refused before reading anything: {e}. Ledger stamps are human-only (a person runs "
            f"tools/stamp_ledger_rows.py --batch {STAMP_BATCH} --write); until then DMID-ESD is not downloaded and "
            "this check has nothing to read") from e


def _write_json(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(doc, indent=1) + "\n")
    os.replace(tmp, path)


def _hist(values, width: float, digits: int = 3) -> dict[str, int]:
    """Counts of values in bins of `width` (bin lower edges as keys)."""
    c = Counter(round(float(np.floor(float(v) / width + 1e-9) * width), digits) for v in values)
    return {str(k): int(v) for k, v in sorted(c.items())}


# ---- inputs ---------------------------------------------------------------------------------------------------------
@dataclass
class Inputs:
    root: Path
    originals: dict[str, Path]               # 'orig_<N>' -> original image
    labels: dict[str, Path]                  # 'orig_<N>' -> its label file (those present)
    crops: dict[str, tuple[str, Path]]       # '<prefix>_<n>' -> (folder, crop file)
    labels_without_original: int = 0

    def digest(self) -> str:
        """sha256 over (id, path, size) of every original, label file and crop: the inputs every step's output names."""
        rows = [f"o {k} {p.relative_to(self.root).as_posix()} {p.stat().st_size}" for k, p in self.originals.items()]
        rows += [f"l {k} {p.relative_to(self.root).as_posix()} {p.stat().st_size}" for k, p in self.labels.items()]
        rows += [f"c {k} {p.relative_to(self.root).as_posix()} {p.stat().st_size}" for k, (_, p) in self.crops.items()]
        return hashlib.sha256("\n".join(sorted(rows)).encode()).hexdigest()


def read_inputs(raw: Path = RAW, entry: dict | None = None) -> Inputs:
    """The release's originals, label files and crops (names and sizes only; no image is opened). Layout drift raises:
    EXPECTED_ORIGINALS originals named <N>.png, label files named <N>.xml, and per crop folder exactly the registry's
    adapter_args.expected files named <prefix>_<n>.png (the adapter's own rule)."""
    entry = load_entry() if entry is None else entry
    a = entry["adapter_args"]
    root = Path(raw) / str(a["root"])
    assert_not_quarantined(root)
    odir = root / ORIGINALS_DIR
    if not odir.is_dir():
        raise SystemExit(f"{odir}: missing; after the stamp: uv run python -m data_engine.download {ENTRY_ID}")
    originals = {}
    for p in sorted(odir.iterdir()):
        m = ORIGINAL.match(p.name)
        if not m or not p.is_file():
            raise SystemExit(f"{odir}: unexpected entry {p.name!r} (originals are <N>.png)")
        originals[f"orig_{m[1]}"] = p
    if len(originals) != EXPECTED_ORIGINALS:
        raise SystemExit(f"{odir}: {len(originals)} originals, expected {EXPECTED_ORIGINALS}")
    labels, unmatched = {}, 0
    ldir = root / LABELS_DIR
    for p in sorted(ldir.iterdir()) if ldir.is_dir() else []:
        m = LABEL_FILE.match(p.name)
        if not m or not p.is_file():
            raise SystemExit(f"{ldir}: unexpected entry {p.name!r} (label files are <N>.xml)")
        if f"orig_{m[1]}" in originals:
            labels[f"orig_{m[1]}"] = p
        else:
            unmatched += 1
    crops = {}
    for folder in sorted(a["expected"]):
        prefix, want = str(a["prefixes"][folder]), int(a["expected"][folder])
        d = root / SUB_DIR / folder
        files = sorted(d.iterdir()) if d.is_dir() else []
        pat = re.compile(rf"^{re.escape(prefix)}_\d+\.png$")
        odd = [p.name for p in files if not p.is_file() or not pat.match(p.name)]
        if odd or len(files) != want:
            raise SystemExit(f"{d}: {len(files)} files (expected {want}); unexpected names {odd[:3]}")
        crops.update({p.stem: (folder, p) for p in files})
    return Inputs(root, originals, labels, crops, unmatched)


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        im.load()
        return np.ascontiguousarray(np.asarray(im.convert("RGB")))


def grey_of(a: np.ndarray) -> np.ndarray:
    """A fixed per-pixel grey level of an RGB array (the same function for crops and originals, so a crop's grey rows
    occur verbatim in its original's)."""
    a = a.astype(np.uint32)
    return ((a[..., 0] * 299 + a[..., 1] * 587 + a[..., 2] * 114 + 500) // 1000).astype(np.uint8)


def grey01(a: np.ndarray) -> np.ndarray:
    """float32 grey level in [0, 1] of an RGB array (the weights of grey_of, unrounded): the pixel tests' input."""
    return (a.astype(np.float32) @ np.asarray([0.299, 0.587, 0.114], np.float32)) / np.float32(255.0)


def pixel_key(a: np.ndarray) -> tuple[int, int, str]:
    return int(a.shape[0]), int(a.shape[1]), hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()


# ---- (a) trace ------------------------------------------------------------------------------------------------------
def xml_boxes(path: Path) -> tuple[list[tuple[float, float, float, float]], Counter]:
    """(boxes, object names) of a label file: every element with xmin / ymin / xmax / ymax children (Pascal VOC
    <bndbox>, or any other element shaped so); names from a sibling <name> of the box element. Raises on unparsable
    XML (the caller counts it)."""
    import xml.etree.ElementTree as ET
    root = ET.parse(path).getroot()
    boxes, names = [], Counter()
    parents = {c: p for p in root.iter() for c in p}
    for el in root.iter():
        kids = {c.tag.split("}")[-1].lower(): c for c in el}
        if not {"xmin", "ymin", "xmax", "ymax"} <= set(kids):
            continue
        try:
            boxes.append(tuple(float((kids[k].text or "").strip()) for k in ("xmin", "ymin", "xmax", "ymax")))
        except ValueError:
            continue
        nm = next((c.text for h in (el, parents.get(el, el)) for c in h if c.tag.split("}")[-1].lower() == "name"),
                  None)
        names[(nm or "").strip() or "<none>"] += 1
    return boxes, names


def box_windows(box: tuple[float, float, float, float], width: int, height: int, max_pad: int = MAX_PAD
                ) -> set[tuple[int, int, int, int]]:
    """(x0, y0, x1, y1) windows (exclusive ends, clipped to the image) a crop cut at this box can occupy: floor and
    rounded coordinates, 0- / 1-based starts, exclusive / inclusive ends, each padded by 0..max_pad px."""
    xmin, ymin, xmax, ymax = box
    out = set()
    for x0b in {int(np.floor(xmin)), int(round(xmin))}:
        for y0b in {int(np.floor(ymin)), int(round(ymin))}:
            for x1b in {int(np.floor(xmax)), int(round(xmax))}:
                for y1b in {int(np.floor(ymax)), int(round(ymax))}:
                    for sx0 in START_SHIFTS:
                        for sy0 in START_SHIFTS:
                            for sx1 in END_SHIFTS:
                                for sy1 in END_SHIFTS:
                                    for p in range(max_pad + 1):
                                        x0, y0 = max(0, x0b + sx0 - p), max(0, y0b + sy0 - p)
                                        x1, y1 = min(width, x1b + sx1 + p), min(height, y1b + sy1 + p)
                                        if x1 - x0 >= 1 and y1 - y0 >= 1:
                                            out.add((x0, y0, x1, y1))
    return out


def traceable(a: np.ndarray) -> bool:
    return min(a.shape[:2]) >= MIN_SIDE and len(np.unique(grey_of(a))) >= MIN_DISTINCT


def search_row(a: np.ndarray) -> tuple[int, bytes] | None:
    """(row index, grey bytes) of the crop row with the most distinct grey levels (then the largest spread, then the
    one nearest the middle); None when even that row has fewer than MIN_DISTINCT levels."""
    g = grey_of(a)
    h = g.shape[0]
    r = max(range(h), key=lambda k: (len(np.unique(g[k])), float(g[k].std()), -abs(k - h // 2)))
    if len(np.unique(g[r])) < MIN_DISTINCT:
        return None
    return r, g[r].tobytes()


_T: dict = {}


def _trace_init(payload: dict) -> None:
    _T.clear()
    _T.update(payload)


def _xml_one(job: tuple[str, str, str]) -> tuple[str, list, dict]:
    """Layer A for one original: [(crop id, x, y, w, h)] of every crop equal, byte for byte, to a window of a label
    box, and the label file's counts."""
    oid, path, label = job
    arr = load_rgb(Path(path))
    hgt, wid = arr.shape[:2]
    found, st = [], {"boxes": 0, "unparsable": 0, "names": Counter()}
    try:
        boxes, names = xml_boxes(Path(label))
    except Exception:                                  # an unparsable label file: the search layer covers its crops
        st["unparsable"] = 1
        return oid, found, st
    st["boxes"], st["names"] = len(boxes), names
    sizes, keys = _T["sizes"], _T["keys"]
    for box in boxes:
        for x0, y0, x1, y1 in box_windows(box, wid, hgt):
            if (y1 - y0, x1 - x0) not in sizes:
                continue
            for cid in keys.get(pixel_key(arr[y0:y1, x0:x1]), ()):
                found.append((cid, x0, y0, x1 - x0, y1 - y0))
    return oid, sorted(set(found)), st


def _search_one(job: tuple[str, str]) -> tuple[str, list, list]:
    """Layer B for one original: [(crop id, x, y, w, h)] of every exact occurrence of every crop still unplaced, and
    the crops whose search row hit more than MAX_ROW_HITS candidate positions here."""
    oid, path = job
    arr = load_rgb(Path(path))
    hgt, wid = arr.shape[:2]
    buf = grey_of(arr).tobytes()
    found, capped = [], []
    for cid, (r, pat, crop) in _T["crops"].items():
        h, w = crop.shape[:2]
        if h > hgt or w > wid:
            continue
        pos, hits = 0, 0
        while True:
            k = buf.find(pat, pos)
            if k < 0:
                break
            pos = k + 1
            y, x = divmod(k, wid)
            y0 = y - r
            if x + w > wid or y0 < 0 or y0 + h > hgt:
                continue
            hits += 1
            if hits > MAX_ROW_HITS:
                capped.append(cid)
                break
            if np.array_equal(arr[y0:y0 + h, x:x + w], crop):
                found.append((cid, x, y0, w, h))
    return oid, found, capped


def _run(fn, jobs: list, workers: int, payload: dict) -> list:
    if workers <= 1 or len(jobs) <= 1:
        _trace_init(payload)
        return [fn(j) for j in jobs]
    from data_engine.adapters.custom.brats2021 import mp_context      # fork, or forkserver beside other threads
    with ProcessPoolExecutor(workers, mp_context=mp_context(), initializer=_trace_init, initargs=(payload,)) as ex:
        return list(ex.map(fn, jobs, chunksize=1))


# ---- (a) trace layer C: resized copies of placed crops -----------------------------------------------------------------
def nn_index(n_src: int, n_dst: int) -> np.ndarray:
    """Source index of every destination index under PIL's NEAREST resize (pixel centres: floor((i + 0.5) n_src / n_dst))."""
    return np.minimum(((np.arange(n_dst) + 0.5) * n_src / n_dst).astype(np.int64), n_src - 1)


def nn_resize(a: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """a resized to shape (rows, columns) by nearest neighbour, as PIL's NEAREST does."""
    return a[nn_index(a.shape[0], shape[0])][:, nn_index(a.shape[1], shape[1])]


def distinct_runs(a: np.ndarray) -> tuple[int, int]:
    """(rows, columns) of a once runs of identical consecutive rows / columns are merged: what nearest-neighbour
    upscaling repeats (a smaller count than the size means a repeated row or column)."""
    if a.shape[0] < 2 or a.shape[1] < 2:
        return int(a.shape[0]), int(a.shape[1])
    other = tuple(range(2, a.ndim))
    rows = 1 + int(np.any(a[1:] != a[:-1], axis=(1,) + other).sum())
    cols = 1 + int(np.any(a[:, 1:] != a[:, :-1], axis=(0,) + other).sum())
    return rows, cols


def dihedral(a: np.ndarray) -> list[tuple[int, np.ndarray]]:
    """The 8 variants of a by quarter turns (np.rot90) with and without a left-right flip: (2 * turns + flip, view)."""
    out = []
    for q in range(4):
        r = np.rot90(a, q)
        out.append((2 * q, r))
        out.append((2 * q + 1, r[:, ::-1]))
    return out


def dihedral_one(a: np.ndarray, v: int) -> np.ndarray:
    """dihedral(a)'s variant v (a view)."""
    q, flip = divmod(int(v), 2)
    r = np.rot90(a, q)
    return r[:, ::-1] if flip else r


def dihedral_point(v: int, x: float, y: float, w: float, h: float) -> tuple[float, float, float, float]:
    """(x, y, width, height) after dihedral variant v of a point (x, y) of a w x h image, in continuous coordinates
    (pixel edges: the image spans [0, w] x [0, h]): np.rot90 maps (x, y) to (y, w - x) and the size to (h, w); the
    left-right flip maps x to w - x."""
    q, flip = divmod(int(v), 2)
    for _ in range(q):
        x, y, w, h = y, w - x, h, w
    if flip:
        x = w - x
    return x, y, w, h


def dihedral_rect(v: int, x0: float, y0: float, x1: float, y1: float, w: float, h: float
                  ) -> tuple[float, float, float, float]:
    """The rectangle [x0, x1] x [y0, y1] of a w x h image (continuous coordinates) after dihedral variant v."""
    xs, ys = [], []
    for x, y in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):
        px, py, _, _ = dihedral_point(v, x, y, w, h)
        xs.append(px)
        ys.append(py)
    return min(xs), min(ys), max(xs), max(ys)


def gain_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """(NCC, RMSE of y after the least-squares fit y ~ alpha * x + beta, one gain and one offset for every channel: a
    brightness / contrast change): y is x so changed when the NCC is about 1 and the RMSE a rounding error. The NCC is
    taken on per-channel-centred values (an RGB image's channel offsets say nothing about its content). A constant x or
    y gives NCC 0."""
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    xf, yf = x.ravel(), y.ravel()
    xc, yc = xf - xf.mean(), yf - yf.mean()
    sxx, syy, sxy = float((xc * xc).sum()), float((yc * yc).sum()), float((xc * yc).sum())
    if sxx <= 0 or syy <= 0:
        return 0.0, float(np.sqrt(syy / max(len(yf), 1)))
    resid = yc - (sxy / sxx) * xc
    rmse = float(np.sqrt((resid * resid).mean()))
    axes = tuple(range(x.ndim - 1)) if x.ndim == 3 else None
    xk, yk = x - x.mean(axis=axes), y - y.mean(axis=axes)
    d = float(np.sqrt((xk * xk).sum() * (yk * yk).sum()))
    return (float((xk * yk).sum()) / d if d > 0 else 0.0), rmse


def _disk_geometry(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, float]:
    """(radius of every pixel from the centre, disk mask, disk radius) of an image of this shape."""
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w]
    rr = np.hypot(yy - (h - 1) / 2, xx - (w - 1) / 2)
    rad = ROT_DISK * min(h, w) / 2
    return rr, rr <= rad, rad


@lru_cache(maxsize=8)
def _disk_cached(shape: tuple[int, int]):
    rr, disk, rad = _disk_geometry(shape)
    rings = np.minimum((rr / rad * ROT_RINGS).astype(np.int64), ROT_RINGS)
    return disk, rings[disk]


def rot_descriptor(g: np.ndarray) -> np.ndarray:
    """Rotation-, flip- and brightness / contrast-invariant descriptor of a grey image (candidate ranking only; the
    pixel test decides): mean grey level on ROT_RINGS rings around the centre and ROT_QUANTILES grey-level quantiles
    inside the disk, each centred and normalised, then joined and normalised."""
    disk, rings = _disk_cached(tuple(g.shape))
    v = g[disk].astype(np.float64)
    ring = np.bincount(rings, weights=v, minlength=ROT_RINGS + 1)[:ROT_RINGS] / np.maximum(
        np.bincount(rings, minlength=ROT_RINGS + 1)[:ROT_RINGS], 1)
    q = np.quantile(v, np.linspace(0.02, 0.98, ROT_QUANTILES))
    parts = []
    for p in (ring, q):
        p = p - p.mean()
        n = np.linalg.norm(p)
        parts.append(p / n if n > 0 else p)
    d = np.concatenate(parts)
    n = np.linalg.norm(d)
    return d / n if n > 0 else d


@lru_cache(maxsize=8)
def _centred_grid(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w]
    return (xx - (w - 1) / 2).astype(np.float64), (yy - (h - 1) / 2).astype(np.float64)


def rot_warp(g: np.ndarray, angle: float, flip: bool, order: int = 1) -> np.ndarray:
    """g flipped left-right (when flip) and then rotated by angle degrees about its centre, sampled on g's own grid
    (bilinear; edge values outside)."""
    h, w = g.shape
    c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    x, y = _centred_grid((h, w))
    u = c * x + s * y + (w - 1) / 2
    v = -s * x + c * y + (h - 1) / 2
    if flip:
        u = (w - 1) - u
    return ndimage.map_coordinates(g, [v, u], order=order, mode="nearest")


def _ncc_masked(p: np.ndarray, q: np.ndarray, m: np.ndarray) -> float:
    p = p[m].astype(np.float64)
    q = q[m].astype(np.float64)
    p -= p.mean()
    q -= q.mean()
    d = np.sqrt((p * p).sum() * (q * q).sum())
    return float((p * q).sum() / d) if d > 0 else 0.0


def rot_verify(cg: np.ndarray, sg: np.ndarray) -> tuple[float, float, bool]:
    """Best (NCC inside the disk, angle, flip) of the source sg (a grey image already resized to the crop's shape)
    flipped or not and rotated about the centre by any angle, against the crop cg: a coarse search in ROT_COARSE_STEP
    steps on images reduced to ROT_COARSE_SIDE, then ROT_FINE_STEP steps at full size around the best angle."""
    h, w = cg.shape
    f = min(1.0, ROT_COARSE_SIDE / min(h, w))
    cs = (max(8, round(w * f)), max(8, round(h * f)))

    def small(z):
        z = np.asarray(z, np.float32)
        return np.asarray(Image.fromarray(z).resize(cs, Image.BOX), np.float32) if f < 1 else z
    c0, s0 = small(cg), small(sg)
    _, d0, _ = _disk_geometry(c0.shape)
    best = (-2.0, 0.0, False)
    for flip in (False, True):
        for ang in np.arange(0.0, 360.0, ROT_COARSE_STEP):
            v = _ncc_masked(rot_warp(s0, float(ang), flip), c0, d0)
            if v > best[0]:
                best = (v, float(ang), flip)
    _, a0, flip = best
    _, disk, _ = _disk_geometry(cg.shape)
    fine = (-2.0, a0)
    for ang in np.arange(a0 - ROT_COARSE_STEP, a0 + ROT_COARSE_STEP + 1e-9, ROT_FINE_STEP):
        v = _ncc_masked(rot_warp(np.asarray(sg, np.float32), float(ang), flip), cg, disk)
        if v > fine[0]:
            fine = (v, float(ang) % 360.0)
    return fine[0], fine[1], flip


@lru_cache(maxsize=256)
def _src_rgb(sid: str) -> np.ndarray:
    return load_rgb(Path(_T["src_paths"][sid]))


def _nn_fits(n: int, runs: int, size: int) -> bool:
    """A source side of n can give a crop side of `size` with `runs` distinct rows / columns by nearest neighbour."""
    if runs < size:                                    # repeats: an upscale from runs (identical neighbours merged)
        return runs <= n <= runs + NN_MERGE_SLACK
    return n >= size                                   # no repeats: the same size or a downscale


def _layer_c_one(cid: str) -> dict:
    """Layer C for one crop: the placed crops it is a resized copy of (nearest-neighbour path first, then the rotation
    path), with the pixel scores; numbers only."""
    a = load_rgb(Path(_T["crop_paths"][cid]))
    H, W = a.shape[:2]
    out = {"cid": cid, "nn": [], "rot": [], "rot_best_rejected": None, "rot_candidates": 0}
    if not traceable(a):
        return out
    rr, cc = distinct_runs(a)
    for (h, w), sids in _T["shapes"].items():
        for q in range(4):
            vh, vw = (h, w) if q % 2 == 0 else (w, h)
            if not (_nn_fits(vh, rr, H) and _nn_fits(vw, cc, W)):
                continue
            for sid in sids:
                r = np.rot90(_src_rgb(sid), q)
                for flip in (0, 1):
                    v = r[:, ::-1] if flip else r
                    ncc, rmse = gain_fit(nn_resize(v, (H, W)), a)
                    if ncc >= NN_NCC and rmse <= NN_RMSE:
                        out["nn"].append([sid, 2 * q + flip, round(ncc, 6), round(rmse, 3)])
    if out["nn"]:
        return out
    ids, mat = _T["desc"].get((H, W), (None, None))
    if ids is None:
        return out
    cg = grey01(a)
    order = np.argsort(-(mat @ rot_descriptor(cg)), kind="stable")[:ROT_TOPK]
    rejected = -2.0
    for rank, k in enumerate(order):
        sid = ids[int(k)]
        ncc, ang, flip = rot_verify(cg, grey01(nn_resize(_src_rgb(sid), (H, W))))
        out["rot_candidates"] += 1
        if ncc >= ROT_NCC:
            out["rot"].append([sid, rank, round(ncc, 5), round(ang, 2), bool(flip)])
        else:
            rejected = max(rejected, ncc)
    out["rot_best_rejected"] = round(rejected, 5) if rejected > -2 else None
    return out


def layer_c(inp: Inputs, placed: dict[str, set], left: list[str], workers: int) -> tuple[dict, dict]:
    """({crop id: trace entry} of the crops in `left` that layer C traces, statistics). Sources: every crop placed by
    layers A and B (their originals and windows are exact)."""
    sources = sorted((s for s in placed if placed[s]), key=name_key)
    src_paths = {s: str(inp.crops[s][1]) for s in sources}
    shapes: dict[tuple[int, int], list[str]] = defaultdict(list)
    for s in sources:
        _, _, _, w, h = sorted(placed[s])[0]
        shapes[(int(h), int(w))].append(s)
    want = Counter()
    for c in left:
        with Image.open(inp.crops[c][1]) as im:
            want[(im.height, im.width)] += 1
    desc = {}
    for shape, _ in want.most_common(LAYER_C_MAX_SHAPES):
        if min(shape) < 2 * MIN_SIDE or not sources:
            continue
        mat = np.stack([rot_descriptor(grey01(nn_resize(load_rgb(Path(src_paths[s])), shape))) for s in sources])
        desc[shape] = (sources, mat)
    payload = {"src_paths": src_paths, "shapes": dict(shapes), "desc": desc,
               "crop_paths": {c: str(inp.crops[c][1]) for c in left}}
    _src_rgb.cache_clear()
    results = _run(_layer_c_one, sorted(left, key=name_key), workers, payload)
    traced, st = {}, Counter()
    rot_ncc, rot_rank, rejected, nn_rmse = [], [], [], []
    for r in results:
        if r["rot_best_rejected"] is not None:
            rejected.append(r["rot_best_rejected"])
        links = r["nn"] or r["rot"]
        if not links:
            continue
        method = "resized_nn" if r["nn"] else "resized_rot"
        st[method] += 1
        srcs = sorted({x[0] for x in links}, key=name_key)
        st["several_sources"] += len(srcs) > 1
        if r["nn"]:
            nn_rmse.extend(x[3] for x in r["nn"])
        else:
            rot_ncc.append(max(x[2] for x in r["rot"]))
            rot_rank.extend(x[1] for x in r["rot"])
        at = sorted({tuple(t) for s in srcs for t in placed[s]}, key=lambda t: (name_key(t[0]), t[1:]))
        traced[r["cid"]] = {"folder": inp.crops[r["cid"]][0], "originals": sorted({t[0] for t in at}, key=name_key),
                            "at": [list(t) for t in at], "method": method, "sources": srcs,
                            "fit": r["nn"] if r["nn"] else r["rot"]}
    stats = {"crops": len(left), "sources": len(sources), "source_shapes": len(shapes),
             "rotation_shapes": [list(s) for s in desc], "traced_nn": st["resized_nn"],
             "traced_rot": st["resized_rot"], "untraced": len(left) - len(traced),
             "linked_to_several_sources": st["several_sources"], "nn_rmse_max": max(nn_rmse, default=None),
             "rot_ncc_accepted_hist": _hist(rot_ncc, 0.002), "rot_rank_accepted": {
                 str(k): v for k, v in sorted(Counter(rot_rank).items())},
             "rot_best_rejected_hist": _hist(rejected, 0.02, 2)}
    return traced, stats


def resized_group_check(crops: dict) -> dict:
    """Layer C's id-group cross-check (an assertion: trace stops and apply refuses on a violation). Every crop traced by
    layer C must be one of the release's resized crops (RESIZED_PREFIX ids RESIZED_FIRST .. in RESIZED_GROUPS id-groups of
    RESIZED_GROUP), each id-group with a layer-C member must have a nearest-neighbour member (an exact reproduction) and
    all of its layer-C members must share at least one source (a rotation-path link agrees with the exact ones)."""
    lo, hi = RESIZED_FIRST, RESIZED_FIRST + RESIZED_GROUP * RESIZED_GROUPS
    groups: dict[int, list[tuple[str, dict]]] = defaultdict(list)
    violations = []
    for cid in sorted(crops, key=name_key):
        v = crops[cid]
        if v.get("method") not in ("resized_nn", "resized_rot"):
            continue
        prefix, _, num = cid.rpartition("_")
        if prefix != RESIZED_PREFIX or not num.isdigit() or not lo <= int(num) < hi:
            violations.append(f"{cid}: traced by layer C but not one of the release's resized crops")
            continue
        groups[(int(num) - lo) // RESIZED_GROUP].append((cid, v))
    rot = 0
    for g, mem in sorted(groups.items()):
        first = f"{RESIZED_PREFIX}_{lo + RESIZED_GROUP * g}"
        rot += sum(v["method"] == "resized_rot" for _, v in mem)
        if not any(v["method"] == "resized_nn" for _, v in mem):
            violations.append(f"id-group from {first}: no nearest-neighbour member")
        if not set.intersection(*(set(v.get("sources") or ()) for _, v in mem)):
            violations.append(f"id-group from {first}: its layer-C members share no source")
    return {"id_groups": RESIZED_GROUPS, "id_groups_with_layer_c": len(groups),
            "layer_c_crops": sum(len(m) for m in groups.values()), "rotation_members": rot,
            "violations": len(violations), "first_violations": violations[:20]}


def trace(raw: Path = RAW, state_dir: Path = STATE_DIR, workers: int = WORKERS, entry: dict | None = None) -> dict:
    """(a) Every crop located in its original(s) by exact pixel comparison, then layer C (module docstring); writes
    TRACE, and stops (SystemExit, after writing) when layer C's id-group cross-check fails."""
    gate()
    t0 = time.time()
    inp = read_inputs(raw, entry)
    keys: dict[tuple, list[str]] = defaultdict(list)
    degenerate = []
    for cid, (_, p) in inp.crops.items():
        a = load_rgb(p)
        if not traceable(a):
            degenerate.append(cid)
            continue
        keys[pixel_key(a)].append(cid)
    placed: dict[str, set] = defaultdict(set)
    method: dict[str, str] = {}
    xml_st = {"label_files": len(inp.labels), "label_files_without_original": inp.labels_without_original,
              "boxes": 0, "unparsable": 0}
    names = Counter()
    jobs = [(oid, str(inp.originals[oid]), str(lab))
            for oid, lab in sorted(inp.labels.items(), key=lambda x: name_key(x[0]))]
    for oid, found, st in _run(_xml_one, jobs, workers, {"keys": dict(keys), "sizes": {k[:2] for k in keys}}):
        xml_st["boxes"] += st["boxes"]
        xml_st["unparsable"] += st["unparsable"]
        names.update(st["names"])
        for cid, x, y, w, h in found:
            placed[cid].add((oid, x, y, w, h))
            method[cid] = "xml_box"
    rest, rowless = {}, []
    for cid, (_, p) in inp.crops.items():
        if cid in placed or cid in degenerate:
            continue
        a = load_rgb(p)
        row = search_row(a)
        if row is None:
            rowless.append(cid)
            continue
        rest[cid] = (row[0], row[1], a)
    capped: set[str] = set()
    if rest:
        jobs = [(oid, str(p)) for oid, p in sorted(inp.originals.items(), key=lambda x: name_key(x[0]))]
        for oid, found, cap in _run(_search_one, jobs, workers, {"crops": rest}):
            capped |= set(cap)
            for cid, x, y, w, h in found:
                placed[cid].add((oid, x, y, w, h))
                method.setdefault(cid, "search")
    left = [cid for cid in rest if not placed.get(cid)]
    resized, c_stats = layer_c(inp, placed, left, workers) if left else ({}, {"crops": 0})
    crops, untraced, why = {}, [], Counter()
    for cid in sorted(inp.crops, key=name_key):
        if placed.get(cid):
            at = sorted(placed[cid], key=lambda t: (name_key(t[0]), t[1:]))
            crops[cid] = {"folder": inp.crops[cid][0], "originals": sorted({t[0] for t in at}, key=name_key),
                          "at": [list(t) for t in at], "method": method[cid]}
            continue
        if cid in resized:
            crops[cid] = resized[cid]
            continue
        untraced.append(cid)
        why["degenerate" if cid in degenerate or cid in rowless else "search_capped" if cid in capped else
            "not_found"] += 1
    per_orig = Counter(o for c in crops.values() for o in c["originals"])
    group_check = resized_group_check(crops)
    counts = {"crops": len(inp.crops), "originals": len(inp.originals), **xml_st,
              "traced_xml_box": sum(c["method"] == "xml_box" for c in crops.values()),
              "traced_search": sum(c["method"] == "search" for c in crops.values()),
              "traced_resized_nn": sum(c["method"] == "resized_nn" for c in crops.values()),
              "traced_resized_rot": sum(c["method"] == "resized_rot" for c in crops.values()),
              "untraced": len(untraced), **{f"untraced_{k}": v for k, v in sorted(why.items())},
              "linked_to_several_originals": sum(len(c["originals"]) > 1 for c in crops.values()),
              "originals_with_crops": len(per_orig), "crops_per_original_max": max(per_orig.values(), default=0)}
    doc = {"entry": ENTRY_ID, "version": TRACE_VERSION, "date": dt.date.today().isoformat(),
           "inputs_sha256": inp.digest(), "originals": sorted(inp.originals, key=name_key), "crops": crops,
           "untraced": untraced, "counts": counts, "layer_c": c_stats, "resized_group_check": group_check,
           "label_object_names": dict(sorted(names.items())), "constants": trace_constants(),
           "seconds": round(time.time() - t0, 1)}
    _write_json(state_dir / TRACE, doc)
    if group_check["violations"]:
        raise SystemExit(f"{state_dir / TRACE}: layer C's id-group cross-check failed ({group_check['violations']} "
                         f"violation(s), e.g. {group_check['first_violations'][:3]}): a person looks before any step "
                         "uses this trace (apply refuses it)")
    return doc


def trace_constants() -> dict:
    return {"max_pad": MAX_PAD, "start_shifts": list(START_SHIFTS), "end_shifts": list(END_SHIFTS),
            "min_side": MIN_SIDE, "min_distinct": MIN_DISTINCT, "max_row_hits": MAX_ROW_HITS, "nn_ncc": NN_NCC,
            "nn_rmse": NN_RMSE, "nn_merge_slack": NN_MERGE_SLACK, "rot_ncc": ROT_NCC, "rot_disk": ROT_DISK,
            "rot_topk": ROT_TOPK, "rot_rings": ROT_RINGS, "rot_quantiles": ROT_QUANTILES,
            "rot_coarse_side": ROT_COARSE_SIDE, "rot_coarse_step": ROT_COARSE_STEP, "rot_fine_step": ROT_FINE_STEP}


# ---- (b) query features ---------------------------------------------------------------------------------------------
def _features_one(path: str) -> tuple:
    with Image.open(path) as im:
        im.load()
        f = cm.features(im.convert("RGB"), max_side=None, suppress=False, upsample_below=None)
    return f.xy, f.sigma, f.hash, f.size


def constants() -> dict:
    """The crop_match constants a query file was computed with (the builder's crop-match mode refuses others)."""
    from data_engine.decontam.lizard_crop_check import CONSTANTS
    return {k: getattr(cm, k) for k in CONSTANTS}


def save_query(feats: dict[str, cm.Features], path: Path, inputs_sha256: str, key=name_key) -> dict:
    """QUERY in the builder's crop-match format (names, owner, xy, sigma, hash, sizes, entry, constants) plus the inputs
    digest: per original its features (hashes and keypoint geometry only)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    names = sorted(feats, key=key)
    owner = np.concatenate([np.full(len(feats[n]), k, np.int32) for k, n in enumerate(names)])
    arrays = {"entry": np.asarray(ENTRY_ID), "names": np.asarray(names), "owner": owner,
              "xy": np.concatenate([feats[n].xy for n in names]).astype(np.float32),
              "sigma": np.concatenate([feats[n].sigma for n in names]).astype(np.float32),
              "hash": np.concatenate([feats[n].hash for n in names]).astype(np.uint64),
              "sizes": np.asarray([feats[n].size for n in names], np.int64),
              "constants": np.asarray(json.dumps(constants(), sort_keys=True)),
              "inputs_sha256": np.asarray(inputs_sha256)}
    tmp = path.with_name(path.stem + f".{os.getpid()}.tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)
    return {"originals": len(names), "keypoints": int(len(owner)), "path": str(path), "sha256": sha256_file(path)}


def load_query(path: Path) -> tuple[dict[str, cm.Features], dict]:
    """({name: Features}, {entry, inputs_sha256, constants}) of a query file."""
    z = np.load(path, allow_pickle=False)
    names, owner = [str(n) for n in z["names"]], z["owner"]
    feats = {}
    for k, n in enumerate(names):
        m = owner == k
        feats[n] = cm.Features(z["xy"][m], z["sigma"][m], z["hash"][m], tuple(int(v) for v in z["sizes"][k]))
    meta = {"entry": str(z["entry"]) if "entry" in z.files else "",
            "inputs_sha256": str(z["inputs_sha256"]) if "inputs_sha256" in z.files else "",
            "constants": json.loads(str(z["constants"])) if "constants" in z.files else {}}
    return feats, meta


def query(raw: Path = RAW, state_dir: Path = STATE_DIR, workers: int = WORKERS, entry: dict | None = None) -> dict:
    """(b) The originals reduced to crop_match features in state_dir/QUERY."""
    gate()
    inp = read_inputs(raw, entry)
    names = sorted(inp.originals, key=name_key)
    paths = [str(inp.originals[n]) for n in names]
    if workers > 1 and len(paths) > 1:
        from data_engine.adapters.custom.brats2021 import mp_context
        with ProcessPoolExecutor(workers, mp_context=mp_context()) as ex:
            got = list(ex.map(_features_one, paths, chunksize=1))
    else:
        got = [_features_one(p) for p in paths]
    feats = {n: cm.Features(xy, sg, hs, tuple(int(v) for v in size)) for n, (xy, sg, hs, size) in zip(names, got)}
    res = save_query(feats, state_dir / QUERY, inp.digest())
    return {**res, "inputs_sha256": inp.digest()}


def _query_for(inp: Inputs, state_dir: Path) -> tuple[dict[str, cm.Features], Path]:
    """The query features of these inputs ({name: Features}, path); SystemExit when missing or stale."""
    qpath = state_dir / QUERY
    if not qpath.exists():
        raise SystemExit(f"{qpath}: no query file; run query first")
    feats, meta = load_query(qpath)
    if meta["entry"] != ENTRY_ID or meta["inputs_sha256"] != inp.digest() or sorted(feats) != sorted(inp.originals):
        raise SystemExit(f"{qpath}: computed for other inputs; run query again")
    return feats, qpath


# ---- (b') the dihedral query: every original in its 8 quarter-turned and mirrored variants (version 3) ---------------
def variant_name(name: str, v: int) -> str:
    return f"{name}{VARIANT_SEP}{int(v)}"


def variant_of(vname: str) -> tuple[str, int]:
    """(original, variant) of a dihedral query name; ValueError for anything else."""
    base, sep, v = str(vname).rpartition(VARIANT_SEP)
    if not sep or not base or not v.isdigit() or not 0 <= int(v) < 8:
        raise ValueError(f"{vname!r} is not a dihedral query name ('<original>{VARIANT_SEP}<0..7>')")
    return base, int(v)


def _features_dihedral(path: str) -> list[tuple]:
    """crop_match features of every dihedral variant of an original, each computed on the transformed image exactly as
    query computes the original's own (variant 0 equals it)."""
    rgb = load_rgb(Path(path))
    out = []
    for _, arr in dihedral(rgb):
        f = cm.features(Image.fromarray(np.ascontiguousarray(arr)), max_side=None, suppress=False, upsample_below=None)
        out.append((f.xy, f.sigma, f.hash, f.size))
    return out


def query_dihedral(raw: Path = RAW, state_dir: Path = STATE_DIR, workers: int = WORKERS, entry: dict | None = None
                   ) -> dict:
    """(b') QUERY_D: the 366 originals x 8 dihedral variants (names '<original>~v<k>') in the builder's crop-match format;
    crop-match and calibrate score an original by its best variant. Refuses unless variant 0 reproduces QUERY."""
    gate()
    inp = read_inputs(raw, entry)
    feats0, qpath = _query_for(inp, state_dir)
    names = sorted(inp.originals, key=name_key)
    paths = [str(inp.originals[n]) for n in names]
    if workers > 1 and len(paths) > 1:
        from data_engine.adapters.custom.brats2021 import mp_context
        with ProcessPoolExecutor(workers, mp_context=mp_context()) as ex:
            got = list(ex.map(_features_dihedral, paths, chunksize=1))
    else:
        got = [_features_dihedral(p) for p in paths]
    feats = {}
    for n, rows in zip(names, got):
        for v, (xy, sg, hs, size) in enumerate(rows):
            feats[variant_name(n, v)] = cm.Features(xy, sg, hs, tuple(int(x) for x in size))
    bad = [n for n in names if not (np.array_equal(feats[variant_name(n, 0)].hash, feats0[n].hash)
                                    and np.array_equal(feats[variant_name(n, 0)].xy, feats0[n].xy))]
    if bad:
        raise SystemExit(f"variant 0 differs from {qpath} for {bad[:5]}: the dihedral query would not be the query's")
    order = {variant_name(n, v): (name_key(n), v) for n in names for v in range(8)}
    path = state_dir / QUERY_D
    res = save_query(feats, path, inp.digest(), key=lambda k: order[k])
    return {**res, "variants": 8, "inputs_sha256": inp.digest()}


def _query_d_for(inp: Inputs, state_dir: Path) -> tuple[dict[str, cm.Features], Path]:
    """The dihedral query of these inputs ({'<original>~v<k>': Features}, path); SystemExit when missing or stale."""
    path = state_dir / QUERY_D
    if not path.exists():
        raise SystemExit(f"{path}: no dihedral query file; run query-dihedral first")
    feats, meta = load_query(path)
    want = sorted(variant_name(n, v) for n in inp.originals for v in range(8))
    if meta["entry"] != ENTRY_ID or meta["inputs_sha256"] != inp.digest() or sorted(feats) != want:
        raise SystemExit(f"{path}: computed for other inputs; run query-dihedral again")
    return feats, path


# ---- (a') twins: originals that share content, by a pixel test -----------------------------------------------------------
def proposal_fits(q: cm.Features, r: cm.Features, pairs: tuple[np.ndarray, np.ndarray] | None = None,
                  min_score: int = TWIN_PROPOSAL_MIN, top_cells: int = TWIN_TOP_CELLS) -> list[tuple]:
    """[(score, scale, tx, ty)] of every top Hough cell of crop_match's voting (r = scale * q + t) whose refit has at
    least min_score one-to-one inliers: transforms PROPOSED to the pixel test (crop_match.match keeps only the best
    cell; a twin decision never reads these scores)."""
    i, j = cm.candidate_pairs(q.hash, r.hash) if pairs is None else pairs
    if len(i) < 3:
        return []
    s = r.sigma[j] / q.sigma[i]
    u = np.log2(s)
    ok = (u >= cm.LOG2_MIN) & (u <= cm.LOG2_MAX)
    i, j, s, u = i[ok], j[ok], s[ok], u[ok]
    if len(i) < 3:
        return []
    tx = r.xy[j, 0] - s * q.xy[i, 0]
    ty = r.xy[j, 1] - s * q.xy[i, 1]
    keys, votes = cm._cells(u, tx, ty)
    _, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    out = []
    for cell in np.argsort(-cnt, kind="stable")[:top_cells]:
        if cnt[cell] < 3:
            break
        m = votes[inv == cell]
        sc, sx, sy = 2.0 ** float(np.median(u[m])), float(np.median(tx[m])), float(np.median(ty[m]))
        inl = np.zeros(len(i), bool)
        for _ in range(2):
            px, py = sc * q.xy[i, 0] + sx, sc * q.xy[i, 1] + sy
            tol = np.maximum(cm.POS_TOL_MIN, cm.POS_TOL_SIGMAS * r.sigma[j])
            inl = (np.abs(u - np.log2(sc)) <= cm.SCALE_TOL) & (np.hypot(r.xy[j, 0] - px, r.xy[j, 1] - py) <= tol)
            if inl.sum() < 3:
                break
            sc = 2.0 ** float(np.median(u[inl]))
            sx = float(np.median(r.xy[j[inl], 0] - sc * q.xy[i[inl], 0]))
            sy = float(np.median(r.xy[j[inl], 1] - sc * q.xy[i[inl], 1]))
        score = min(len(np.unique(i[inl])), len(np.unique(j[inl]))) if inl.any() else 0
        if score >= min_score:
            out.append((int(score), float(sc), float(sx), float(sy)))
    return out


def _bandpass(z: np.ndarray, step: float = 1.0) -> np.ndarray:
    h = max(1.0, TWIN_HP_SIGMA / step)
    return ndimage.gaussian_filter(z - ndimage.gaussian_filter(z, h, mode="reflect"), 0.7, mode="reflect")


def overlap_arrays(ga: np.ndarray, gb: np.ndarray, s: float, tx: float, ty: float, cap: int | None = None):
    """(band-passed samples of the frame image, of the other image, overlap px, overlap fraction of the smaller
    image) over the overlap of two grey images under b = s * a + (tx, ty) (pixel-index coordinates, as crop_match's
    keypoints), or None when they barely overlap. The comparison is in the frame of the coarser image (the finer one
    Gaussian-prefiltered, then sampled bilinearly); the band-pass (x - gauss(x, TWIN_HP_SIGMA), then gauss 0.7) removes
    the illumination that fields of one microscope share. cap: a grid of at most cap px per side (refinement)."""
    if s <= 1:
        frame, mov, f = gb, ga, 1.0 / s
        x0, x1 = max(0.0, tx), min(gb.shape[1] - 1.0, s * (ga.shape[1] - 1) + tx)
        y0, y1 = max(0.0, ty), min(gb.shape[0] - 1.0, s * (ga.shape[0] - 1) + ty)

        def inv(X, Y):
            return (X - tx) / s, (Y - ty) / s
    else:
        frame, mov, f = ga, gb, s
        x0, x1 = max(0.0, -tx / s), min(ga.shape[1] - 1.0, (gb.shape[1] - 1 - tx) / s)
        y0, y1 = max(0.0, -ty / s), min(ga.shape[0] - 1.0, (gb.shape[0] - 1 - ty) / s)

        def inv(X, Y):
            return s * X + tx, s * Y + ty
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    step = max(1.0, max(x1 - x0, y1 - y0) / cap) if cap else 1.0
    X, Y = np.meshgrid(np.arange(np.ceil(x0), np.floor(x1) + 1e-9, step),
                       np.arange(np.ceil(y0), np.floor(y1) + 1e-9, step))
    xm, ym = inv(X, Y)
    msig = 0.5 * np.sqrt(max((f * step) ** 2 - 1.0, 0.0))
    fsig = 0.5 * np.sqrt(max(step * step - 1.0, 0.0))
    mv = ndimage.gaussian_filter(mov, msig) if msig > 0.05 else mov
    fr = ndimage.gaussian_filter(frame, fsig) if fsig > 0.05 else frame
    p = _bandpass(ndimage.map_coordinates(fr, [Y.ravel(), X.ravel()], order=1).reshape(X.shape), step)
    q = _bandpass(ndimage.map_coordinates(mv, [ym.ravel(), xm.ravel()], order=1).reshape(X.shape), step)
    n = int(round(p.size * step * step))
    return p, q, n, n / min(frame.size, mov.size / (f * f))


def _ncc_flat(p: np.ndarray, q: np.ndarray) -> float:
    p, q = p - p.mean(), q - q.mean()
    sp, sq = float(np.sqrt((p * p).mean())), float(np.sqrt((q * q).mean()))
    if sp < 1e-3 or sq < 1e-3:                         # no structure on one side: no evidence
        return 0.0
    return float((p * q).mean() / (sp * sq))


def overlap_ncc(ga: np.ndarray, gb: np.ndarray, s: float, tx: float, ty: float, cap: int | None = None
                ) -> tuple[float, int, float]:
    """(band-pass NCC, overlap px, overlap fraction) of overlap_arrays; (0, 0, 0) without an overlap."""
    r = overlap_arrays(ga, gb, s, tx, ty, cap)
    if r is None:
        return 0.0, 0, 0.0
    p, q, n, frac = r
    return _ncc_flat(p, q), n, frac


def tile_agreement(p: np.ndarray, q: np.ndarray, tile: int = TWIN_TILE) -> int:
    """Tiles of the overlap (band-passed, full resolution) whose two sides both have structure (std >=
    TWIN_STRUCT_STD) and agree at NCC >= TWIN_TILE_NCC: local evidence of shared content where most of the field
    changed (e.g. moving cells) or the overlap is a small part of it."""
    h, w = p.shape
    if h < tile or w < tile:
        return 0
    k = 0
    for y in range(0, h - tile + 1, tile):
        for x in range(0, w - tile + 1, tile):
            a, b = p[y:y + tile, x:x + tile], q[y:y + tile, x:x + tile]
            a, b = a - a.mean(), b - b.mean()
            sa, sb = float(np.sqrt((a * a).mean())), float(np.sqrt((b * b).mean()))
            if sa >= TWIN_STRUCT_STD and sb >= TWIN_STRUCT_STD and float((a * b).mean() / (sa * sb)) >= TWIN_TILE_NCC:
                k += 1
    return k


def tile_counts_2d(p: np.ndarray, q: np.ndarray, edge: float = SCAN_MS_EDGE, tile: int = TWIN_TILE
                   ) -> tuple[int, int]:
    """(agreeing tiles as tile_count counts them, those of them with 2-D content on both sides): a tile whose row means
    or column means explain >= edge of its variance on either side (straight horizontal or vertical structure, e.g. a
    field border) does not count in the second number."""
    th, tw = p.shape[0] // tile, p.shape[1] // tile
    if th == 0 or tw == 0:
        return 0, 0

    def tiles(z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, np.float64)[:th * tile, :tw * tile].reshape(th, tile, tw, tile).transpose(0, 2, 1, 3)
        return z - z.mean((2, 3), keepdims=True)
    pt, qt = tiles(p), tiles(q)
    vp, vq = (pt * pt).mean((2, 3)), (qt * qt).mean((2, 3))
    sp, sq = np.sqrt(vp), np.sqrt(vq)
    ok = (sp >= TWIN_STRUCT_STD) & (sq >= TWIN_STRUCT_STD)
    ncc = (pt * qt).mean((2, 3)) / np.where(ok, sp * sq, 1.0)
    agree = ok & (ncc >= TWIN_TILE_NCC)

    def straight(z: np.ndarray, v: np.ndarray) -> np.ndarray:
        rows = (z.mean(3) ** 2).mean(2)                    # variance of the row means (z is centred per tile)
        cols = (z.mean(2) ** 2).mean(2)
        return np.maximum(rows, cols) / np.where(v > 0, v, 1.0) >= edge
    flat = straight(pt, vp) | straight(qt, vq)
    return int(agree.sum()), int((agree & ~flat).sum())


def pixel_evidence(ga: np.ndarray, gb: np.ndarray, s: float, tx: float, ty: float, edge: float | None = None) -> dict:
    """The transform refined by coordinate descent on (log2 s, tx, ty) maximising the band-pass NCC on a
    TWIN_REFINE_SIDE grid, then at full resolution there: {ncc, overlap_px, overlap_frac, tiles, scale, tx, ty}; with
    edge (the multi-scale scan), also tiles_2d (tile_counts_2d)."""
    cur = [float(np.log2(s)), float(tx), float(ty)]
    best = overlap_ncc(ga, gb, s, tx, ty, TWIN_REFINE_SIDE)[0]
    fpx = 1.0 if s <= 1 else s                         # one frame pixel in b's pixels
    steps = [0.02, 2.0 * fpx, 2.0 * fpx]
    for _ in range(80):
        improved = False
        for k in range(3):
            for d in (-steps[k], steps[k]):
                c = list(cur)
                c[k] += d
                v = overlap_ncc(ga, gb, 2.0 ** c[0], c[1], c[2], TWIN_REFINE_SIDE)[0]
                if v > best + 1e-6:
                    best, cur, improved = v, c, True
        if not improved:
            steps = [x / 2 for x in steps]
            if steps[1] < 0.2 * fpx:
                break
    sc = 2.0 ** cur[0]
    r = overlap_arrays(ga, gb, sc, cur[1], cur[2])
    tiles_2d = 0
    if r is None:
        ncc, n, frac, tiles = 0.0, 0, 0.0, 0
    else:
        p, q, n, frac = r
        ncc, tiles = _ncc_flat(p, q), tile_agreement(p, q)
        if edge is not None:
            tiles_2d = tile_counts_2d(p, q, edge)[1]
    out = {"ncc": round(ncc, 4), "overlap_px": int(n), "overlap_frac": round(float(frac), 4), "tiles": int(tiles),
           "scale": round(sc, 5), "tx": round(cur[1], 2), "ty": round(cur[2], 2)}
    if edge is not None:
        out["tiles_2d"] = int(tiles_2d)
    return out


@lru_cache(maxsize=48)
def _orig_grey(name: str) -> np.ndarray:
    return grey01(load_rgb(Path(_T["paths"][name])))


def _twin_row(ka: int) -> list[tuple]:
    """Proposals of original ka (query) against every other original (reference)."""
    names, feats = _T["names"], _T["feats"]
    a = names[ka]
    i, j = cm.candidate_pairs(feats[a].hash, _T["allh"])
    own = _T["owner"][j]
    out = []
    for kb in np.unique(own):
        if kb == ka:
            continue
        m = own == kb
        for fit in proposal_fits(feats[a], feats[names[kb]], (i[m], j[m] - _T["starts"][kb])):
            out.append((a, names[kb]) + fit)
    return out


def _twin_verify(p: tuple) -> dict:
    a, b, score, s, tx, ty = p
    return {"a": a, "b": b, "score": int(score), "scale0": round(float(s), 4),
            **pixel_evidence(_orig_grey(a), _orig_grey(b), s, tx, ty)}


def _twin_null(trial: int) -> tuple[float, int, int]:
    """One random placement of two originals with no proposal between them, refined and measured as a proposal is:
    (NCC, overlap px, agreeing tiles)."""
    rng = np.random.default_rng([TWIN_NULL_SEED, trial])
    allowed = _T["allowed"]
    a, b = allowed[int(rng.integers(len(allowed)))]
    if rng.integers(2):
        a, b = b, a
    ga, gb = _orig_grey(a), _orig_grey(b)
    s = float(2.0 ** rng.uniform(-1.6, 1.6))
    tx = gb.shape[1] * (0.5 + rng.uniform(-0.45, 0.45)) - s * ga.shape[1] / 2
    ty = gb.shape[0] * (0.5 + rng.uniform(-0.45, 0.45)) - s * ga.shape[0] / 2
    e = pixel_evidence(ga, gb, s, tx, ty)
    return e["ncc"], e["overlap_px"], e["tiles"]


def twin_thresholds(null: list[tuple[float, int, int]]) -> tuple[float, int]:
    """(global NCC cutoff, agreeing-tile cutoff): above every null placement by the margins, and at least the floors
    (the global test counts placements with at least TWIN_MIN_OVERLAP px)."""
    vals = [v for v, px, _ in null if px >= TWIN_MIN_OVERLAP]
    ncc_cut = round(max(TWIN_NCC_FLOOR, max(vals, default=0.0) + TWIN_NULL_MARGIN), 4)
    tile_cut = int(max(TWIN_TILE_FLOOR, max((t for _, _, t in null), default=0) + TWIN_TILE_MARGIN))
    return ncc_cut, tile_cut


def is_twin(e: dict, ncc_cut: float, tile_cut: int) -> bool:
    return (e["ncc"] >= ncc_cut and e["overlap_px"] >= TWIN_MIN_OVERLAP) or e["tiles"] >= tile_cut


def twin_groups(names: list[str], pairs: list[tuple[str, str]]) -> dict[str, str]:
    """Union-find over the pairs: {original: its group id (the group's first member)}."""
    parent = {n: n for n in names}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            if name_key(rb) < name_key(ra):
                ra, rb = rb, ra
            parent[rb] = ra
    return {n: find(n) for n in names}


def twin_constants() -> dict:
    return {"proposal_min": TWIN_PROPOSAL_MIN, "top_cells": TWIN_TOP_CELLS, "hp_sigma": TWIN_HP_SIGMA,
            "min_overlap": TWIN_MIN_OVERLAP, "refine_side": TWIN_REFINE_SIDE, "tile": TWIN_TILE,
            "tile_ncc": TWIN_TILE_NCC, "struct_std": TWIN_STRUCT_STD, "null_trials": TWIN_NULL_TRIALS,
            "null_seed": TWIN_NULL_SEED, "null_margin": TWIN_NULL_MARGIN, "ncc_floor": TWIN_NCC_FLOOR,
            "tile_margin": TWIN_TILE_MARGIN, "tile_floor": TWIN_TILE_FLOOR}


def _pair_key(a: str, b: str) -> tuple[str, str]:
    return tuple(sorted((a, b), key=name_key))


def twins(raw: Path = RAW, state_dir: Path = STATE_DIR, workers: int = WORKERS, entry: dict | None = None,
          null_trials: int = TWIN_NULL_TRIALS) -> dict:
    """(a') Twin groups of the originals (module docstring); writes state_dir/TWINS (numbers and training-side ids
    only)."""
    gate()
    t0 = time.time()
    inp = read_inputs(raw, entry)
    feats, qpath = _query_for(inp, state_dir)
    names = sorted(feats, key=name_key)
    ident = {n: pixel_key(load_rgb(inp.originals[n]))[2] for n in names}
    payload = {"names": names, "feats": feats, "paths": {n: str(inp.originals[n]) for n in names},
               "allh": np.concatenate([feats[n].hash for n in names]),
               "owner": np.concatenate([np.full(len(feats[n]), k, np.int32) for k, n in enumerate(names)]),
               "starts": np.cumsum([0] + [len(feats[n]) for n in names])}
    _orig_grey.cache_clear()
    props = [p for rows in _run(_twin_row, list(range(len(names))), workers, payload) for p in rows]
    checked = _run(_twin_verify, props, workers, payload)
    banned = {_pair_key(p[0], p[1]) for p in props}
    allowed = [(a, b) for i, a in enumerate(names) for b in names[i + 1:] if (a, b) not in banned]
    null = _run(_twin_null, list(range(null_trials)), workers, {**payload, "allowed": allowed}) if allowed else []
    ncc_cut, tile_cut = twin_thresholds(null)
    by_pair: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in checked:
        by_pair[_pair_key(r["a"], r["b"])].append(r)
    pairs = []
    for k in sorted(by_pair, key=lambda t: (name_key(t[0]), name_key(t[1]))):
        rs = by_pair[k]
        ok = [r for r in rs if is_twin(r, ncc_cut, tile_cut)]
        best = max(ok or rs, key=lambda r: (r["ncc"], r["tiles"]))
        pairs.append({"a": k[0], "b": k[1], "transform_from": best["a"], "transform_to": best["b"],
                      **{x: v for x, v in best.items() if x not in ("a", "b")}, "proposals": len(rs),
                      "twin": bool(ok)})
    identical = sorted({_pair_key(a, b) for a in names for b in names if a != b and ident[a] == ident[b]},
                       key=lambda t: (name_key(t[0]), name_key(t[1])))
    verified = [(p["a"], p["b"]) for p in pairs if p["twin"]]
    group_of = twin_groups(names, identical + verified)
    members = defaultdict(list)
    for n, g in group_of.items():
        members[g].append(n)
    groups = sorted((sorted(v, key=name_key) for v in members.values() if len(v) > 1), key=lambda v: name_key(v[0]))
    nv = [v for v, px, _ in null if px >= TWIN_MIN_OVERLAP]
    nt = [t for _, _, t in null]
    doc = {"entry": ENTRY_ID, "version": TWINS_VERSION, "date": dt.date.today().isoformat(),
           "inputs_sha256": inp.digest(), "query_sha256": sha256_file(qpath), "constants": twin_constants(),
           "rule": "twin pair: pixel-identical originals, or a matcher proposal at whose refined transform the two "
                   "training images agree by band-pass NCC over the overlap (>= ncc_cutoff with >= min_overlap px) or "
                   "in >= tile_cutoff tiles (tile NCC >= tile_ncc); the cutoffs exceed every null placement (random "
                   "placements of originals with no proposal, refined the same way) by the margins",
           "ncc_cutoff": ncc_cut, "tile_cutoff": tile_cut,
           "null": {"trials": len(null), "with_min_overlap": len(nv), "ncc_max": round(max(nv, default=0.0), 4),
                    "ncc_p99": round(float(np.quantile(nv, 0.99)), 4) if nv else None,
                    "ncc_median": round(float(np.median(nv)), 4) if nv else None, "ncc_hist": _hist(nv, 0.05, 2),
                    "tiles_max": int(max(nt, default=0)),
                    "tiles_hist": {str(k): v for k, v in sorted(Counter(nt).items())}},
           "proposals": len(props), "proposal_pairs": len(pairs),
           "proposal_pair_ncc_hist": _hist([p["ncc"] for p in pairs], 0.05, 2),
           "identical_pairs": [list(p) for p in identical], "verified_pairs": [list(p) for p in verified],
           "pairs": pairs, "groups": groups,
           "counts": {"originals": len(names), "identical_pairs": len(identical), "verified_pairs": len(verified),
                      "verified_by_tiles_only": sum(p["twin"] and not (p["ncc"] >= ncc_cut and p["overlap_px"]
                                                                        >= TWIN_MIN_OVERLAP) for p in pairs),
                      "twin_pairs": len(set(identical) | set(verified)), "groups": len(groups),
                      "originals_in_groups": sum(len(g) for g in groups),
                      "group_size_hist": {str(k): v for k, v in sorted(Counter(len(g) for g in groups).items())},
                      "proposal_pairs_rejected": sum(not p["twin"] for p in pairs)},
           "seconds": round(time.time() - t0, 1)}
    _write_json(state_dir / TWINS, doc)
    return doc


def load_twins(path: Path, inputs_sha256: str, query_sha256: str, names: list[str]) -> tuple[dict[str, str], dict]:
    """({original: twin group id}, the twins doc) of a TWINS file computed for these inputs and this query file, with
    this version's constants; SystemExit otherwise."""
    if not Path(path).exists():
        raise SystemExit(f"{path}: no twins file; run twins first")
    doc = json.loads(Path(path).read_text())
    if (doc.get("entry") != ENTRY_ID or doc.get("version") != TWINS_VERSION or doc.get("inputs_sha256") != inputs_sha256
            or doc.get("query_sha256") != query_sha256 or doc.get("constants") != twin_constants()):
        raise SystemExit(f"{path}: twins of other inputs, another query file or other constants; run twins again")
    pairs = [tuple(p) for p in doc["identical_pairs"] + doc["verified_pairs"]]
    if not all(a in names and b in names for a, b in pairs):
        raise SystemExit(f"{path}: twins name originals that are not in the query file")
    return twin_groups(sorted(names, key=name_key), pairs), doc


# ---- (a'') exhaustive twin scan: an apply-only supplement of the twin groups ------------------------------------------
def coarse_bandpass(g: np.ndarray, factor: int = SCAN_FACTOR) -> np.ndarray:
    """g (grey in [0, 1]) as block means of factor x factor px (from the top-left), band-passed as the twins step does
    at that resolution: z - gauss(z, TWIN_HP_SIGMA / factor), then gauss SCAN_COARSE_LP (float64)."""
    h, w = (g.shape[0] // factor) * factor, (g.shape[1] // factor) * factor
    z = np.asarray(g, np.float64)[:h, :w].reshape(h // factor, factor, w // factor, factor).mean((1, 3))
    return ndimage.gaussian_filter(z - ndimage.gaussian_filter(z, TWIN_HP_SIGMA / factor, mode="reflect"),
                                   SCAN_COARSE_LP, mode="reflect")


def _integral(z: np.ndarray) -> np.ndarray:
    out = np.zeros((z.shape[0] + 1, z.shape[1] + 1), np.float64)
    out[1:, 1:] = z.cumsum(0).cumsum(1)
    return out


def _box_sums(integral: np.ndarray, r0: np.ndarray, r1: np.ndarray, c0: np.ndarray, c1: np.ndarray) -> np.ndarray:
    """[i, j]: the sum over rows r0[i]:r1[i] and columns c0[j]:c1[j] of the image whose integral image is given."""
    return integral[r1][:, c1] - integral[r0][:, c1] - integral[r1][:, c0] + integral[r0][:, c0]


def masked_ncc_map(a: np.ndarray, b: np.ndarray, min_overlap: float) -> tuple[np.ndarray, np.ndarray]:
    """(NCC, overlap px) of b against a at every translation, as maps whose entry [i, j] puts b's top-left at row
    i - (hb - 1) and column j - (wb - 1) of a: the normalised cross-correlation over the overlap only (the cross term by
    FFT, the overlap's sums by integral images). The NCC is -2 where the overlap has fewer than min_overlap px or one
    side is flat there."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    ha, wa = a.shape
    hb, wb = b.shape
    dy, dx = np.arange(-(hb - 1), ha), np.arange(-(wb - 1), wa)
    ar0, ar1, ac0, ac1 = np.clip(dy, 0, ha), np.clip(dy + hb, 0, ha), np.clip(dx, 0, wa), np.clip(dx + wb, 0, wa)
    n = np.outer(ar1 - ar0, ac1 - ac0).astype(np.float64)
    sa, saa = _box_sums(_integral(a), ar0, ar1, ac0, ac1), _box_sums(_integral(a * a), ar0, ar1, ac0, ac1)
    sb = _box_sums(_integral(b), ar0 - dy, ar1 - dy, ac0 - dx, ac1 - dx)
    sbb = _box_sums(_integral(b * b), ar0 - dy, ar1 - dy, ac0 - dx, ac1 - dx)
    shape = (sfft.next_fast_len(ha + hb - 1, True), sfft.next_fast_len(wa + wb - 1, True))
    sab = sfft.irfft2(sfft.rfft2(a, shape) * sfft.rfft2(b[::-1, ::-1], shape), shape)[:ha + hb - 1, :wa + wb - 1]
    nn = np.maximum(n, 1.0)
    va, vb = saa - sa * sa / nn, sbb - sb * sb / nn
    ok = (n >= min_overlap) & (va > 1e-8 * nn) & (vb > 1e-8 * nn)
    r = np.full(n.shape, -2.0)
    r[ok] = (sab[ok] - sa[ok] * sb[ok] / n[ok]) / np.sqrt(va[ok] * vb[ok])
    return r, n


def tile_count(p: np.ndarray, q: np.ndarray, tile: int = TWIN_TILE) -> int:
    """tile_agreement vectorised: the same tiles (from the top-left), structure floor and NCC bar, in float64."""
    th, tw = p.shape[0] // tile, p.shape[1] // tile
    if th == 0 or tw == 0:
        return 0

    def tiles(z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, np.float64)[:th * tile, :tw * tile].reshape(th, tile, tw, tile).transpose(0, 2, 1, 3)
        z = z.reshape(th * tw, tile * tile)
        return z - z.mean(1, keepdims=True)
    pt, qt = tiles(p), tiles(q)
    sp, sq = np.sqrt((pt * pt).mean(1)), np.sqrt((qt * qt).mean(1))
    ok = (sp >= TWIN_STRUCT_STD) & (sq >= TWIN_STRUCT_STD)
    ncc = (pt * qt).mean(1) / np.where(ok, sp * sq, 1.0)
    return int((ok & (ncc >= TWIN_TILE_NCC)).sum())


def scan_tiles(pa: np.ndarray, pb: np.ndarray, oy: int, ox: int) -> int:
    """tile_count over the overlap of two full-resolution band-passed images, b's top-left at (oy, ox) in a's frame."""
    ha, wa = pa.shape
    hb, wb = pb.shape
    y0, y1, x0, x1 = max(0, oy), min(ha, oy + hb), max(0, ox), min(wa, ox + wb)
    if y1 - y0 < TWIN_TILE or x1 - x0 < TWIN_TILE:
        return 0
    return tile_count(pa[y0:y1, x0:x1], pb[y0 - oy:y1 - oy, x0 - ox:x1 - ox])


def scan_offset(pa: np.ndarray, pb: np.ndarray, oy: int, ox: int, r: int = SCAN_OFFSET_PX,
                stride: int = SCAN_OFFSET_STRIDE) -> tuple[int, int]:
    """The offset (b's top-left in a's frame) within +- r px of (oy, ox) with the highest band-pass NCC over the
    overlap, on every stride-th row and column of the full-resolution band-passed images: offsets in steps of 2 px,
    then the 8 neighbours of the best one; (oy, ox) when the overlap is too small to rank offsets."""
    ha, wa = pa.shape
    hb, wb = pb.shape
    y0, y1 = max(0, oy) + r, min(ha, oy + hb) - r
    x0, x1 = max(0, ox) + r, min(wa, ox + wb) - r
    if y1 - y0 < 4 * stride or x1 - x0 < 4 * stride:
        return oy, ox
    q = pb[y0 - oy:y1 - oy:stride, x0 - ox:x1 - ox:stride].astype(np.float32)
    q = q - q.mean()
    qq = float((q * q).sum())
    if qq <= 0:
        return oy, ox

    def ncc(ey: int, ex: int) -> float:
        p = pa[y0 + ey:y1 + ey:stride, x0 + ex:x1 + ex:stride]
        m = float(p.mean())
        pp = float((p * p).sum()) - p.size * m * m
        return float((p * q).sum()) / float(np.sqrt(pp * qq)) if pp > 0 else -2.0   # q is centred
    best = max((ncc(ey, ex), ey, ex) for ey in range(-r, r + 1, 2) for ex in range(-r, r + 1, 2))
    _, by, bx = best
    for ey in (by - 1, by, by + 1):
        for ex in (bx - 1, bx, bx + 1):
            if (ey, ex) != (by, bx) and abs(ey) <= r and abs(ex) <= r:
                v = ncc(ey, ex)
                if v > best[0]:
                    best = (v, ey, ex)
    return oy + best[1], ox + best[2]


def scan_pair(ca: np.ndarray, pa: np.ndarray, cb: np.ndarray, pb: np.ndarray) -> dict | None:
    """One pair at scale 1, b in one dihedral variant (ca, cb: coarse band-passed; pa, pb: full-resolution band-passed):
    {ncc: the coarse NCC, oy, ox: b's top-left in a's frame at full resolution, tiles: agreeing tiles} at the better of
    the coarse search's two candidate translations (best NCC; best NCC x sqrt(overlap)), each refined by scan_offset and
    counted there; None when no translation overlaps enough."""
    f = SCAN_FACTOR
    r, n = masked_ncc_map(ca, cb, max(SCAN_MIN_OVERLAP / (f * f), SCAN_MIN_OVERLAP_FRAC * min(ca.size, cb.size)))
    ok = r > -2
    if not ok.any():
        return None
    hb, wb = cb.shape
    best = None
    for k in sorted({int(np.argmax(r)), int(np.argmax(np.where(ok, r * np.sqrt(n), -np.inf)))}):
        ky, kx = divmod(k, r.shape[1])
        oy, ox = scan_offset(pa, pb, f * (ky - hb + 1), f * (kx - wb + 1))
        rec = {"ncc": round(float(r.flat[k]), 4), "oy": int(oy), "ox": int(ox), "tiles": scan_tiles(pa, pb, oy, ox)}
        if best is None or (rec["tiles"], rec["ncc"]) > (best["tiles"], best["ncc"]):
            best = rec
    return best


_SC: dict = {}


def _scan_arrays(name: str) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """(grey, full-resolution band-pass, the coarse band-pass of each dihedral variant) of an original, per process."""
    path = _T["paths"][name]
    if path not in _SC:
        g = grey01(load_rgb(Path(path)))
        _SC[path] = (g, _bandpass(g), [coarse_bandpass(v) for _, v in dihedral(g)[:SCAN_VARIANTS]])
    return _SC[path]


def _scan_row(i: int) -> tuple[int, list]:
    """Original i against every later original, in each dihedral variant of the later one: [(j, every variant's score,
    the best variant's record when its score reaches SCAN_PIXEL_MIN, else None)]. A variant's score is its agreeing
    tiles, or pixel_evidence's tiles when it is computed (tiles >= SCAN_PIXEL_MIN) and higher."""
    names = _T["names"]
    ga, pa, ca = _scan_arrays(names[i])
    out = []
    for j in range(i + 1, len(names)):
        gb, pb, cb = _scan_arrays(names[j])
        pvar = dihedral(pb)
        scores, best = [], None
        for v in range(SCAN_VARIANTS):
            rec = scan_pair(ca[0], pa, cb[v], pvar[v][1])
            if rec is None:
                scores.append(0)
                continue
            rec["variant"], rec["score"] = v, rec["tiles"]
            if rec["tiles"] >= SCAN_PIXEL_MIN:
                gv = np.ascontiguousarray(dihedral(gb)[v][1])
                rec["refined"] = pixel_evidence(ga, gv, 1.0, -float(rec["ox"]), -float(rec["oy"]))
                rec["score"] = max(rec["tiles"], rec["refined"]["tiles"])
            scores.append(rec["score"])
            if best is None or (rec["score"], rec["tiles"]) > (best["score"], best["tiles"]):
                best = rec
        out.append((j, scores, best if best is not None and best["score"] >= SCAN_PIXEL_MIN else None))
    return i, out


def _run_iter(fn, jobs: list, workers: int, payload: dict):
    """_run's results in job order as they complete (for progress lines)."""
    if workers <= 1 or len(jobs) <= 1:
        _trace_init(payload)
        for j in jobs:
            yield fn(j)
        return
    from data_engine.adapters.custom.brats2021 import mp_context
    with ProcessPoolExecutor(workers, mp_context=mp_context(), initializer=_trace_init, initargs=(payload,)) as ex:
        yield from ex.map(fn, jobs, chunksize=1)


def scan_constants() -> dict:
    return {"factor": SCAN_FACTOR, "coarse_lp": SCAN_COARSE_LP, "hp_sigma": TWIN_HP_SIGMA, "tile_bar": SCAN_TILE_BAR,
            "min_overlap_frac": SCAN_MIN_OVERLAP_FRAC, "min_overlap": SCAN_MIN_OVERLAP, "offset_px": SCAN_OFFSET_PX,
            "offset_stride": SCAN_OFFSET_STRIDE, "variants": SCAN_VARIANTS, "pixel_min": SCAN_PIXEL_MIN,
            "tile": TWIN_TILE, "tile_ncc": TWIN_TILE_NCC, "struct_std": TWIN_STRUCT_STD,
            "refine_side": TWIN_REFINE_SIDE}


SCAN_RULE = ("supplement twin pair: two originals not yet in one twin group whose images, at scale 1 in some dihedral "
             "variant of the second, agree in >= tile_bar band-passed tiles of tile px (NCC >= tile_ncc, both sides "
             "with structure), counted at the refined best translations of an exhaustive coarse search or by "
             "pixel_evidence from there; the bar sits above the chance tail of a same-magnification scan; the pairs "
             "only add drops (apply), the calibration is unchanged")


def twin_scan(raw: Path = RAW, state_dir: Path = STATE_DIR, workers: int = WORKERS, entry: dict | None = None,
              progress=None) -> dict:
    """(a'') The exhaustive twin scan (module docstring); writes state_dir/SCAN (numbers and training-side ids only)."""
    gate()
    t0 = time.time()
    inp = read_inputs(raw, entry)
    feats, qpath = _query_for(inp, state_dir)
    names = sorted(feats, key=name_key)
    query_sha, twpath = sha256_file(qpath), state_dir / TWINS
    group_of, tw = load_twins(twpath, inp.digest(), query_sha, names)
    official = {tuple(p): {"scale": 1.0, "tiles": None, "identical": True} for p in tw["identical_pairs"]}
    for p in tw["pairs"]:
        if p["twin"]:
            official.setdefault((p["a"], p["b"]), {"scale": p["scale"], "tiles": p["tiles"], "identical": False})
    payload = {"names": names, "paths": {n: str(inp.originals[n]) for n in names}}
    _SC.clear()
    rows, jobs = {}, list(range(len(names) - 1))
    for k, (i, out) in enumerate(_run_iter(_scan_row, jobs, workers, payload), 1):
        rows[i] = out
        if progress is not None and (k % 20 == 0 or k == len(jobs)):
            progress(f"{now()} twin-scan: {k} of {len(jobs)} rows, {round(time.time() - t0)} s")
    _SC.clear()
    tail, by_variant = Counter(), [Counter() for _ in range(SCAN_VARIANTS)]
    controls, candidates = [], []
    for i in sorted(rows):
        for j, scores, best in rows[i]:
            a, b = names[i], names[j]
            score = max(scores, default=0)
            if group_of[a] == group_of[b]:
                off = official.get((a, b))
                controls.append({"a": a, "b": b, "score": score, "variant": best["variant"] if best else None,
                                 "official_pair": off is not None, "official_scale": off["scale"] if off else None,
                                 "official_tiles": off["tiles"] if off else None})
                continue
            tail[score] += 1
            for v, sv in enumerate(scores):
                by_variant[v][sv] += 1
            if best is not None:
                candidates.append({"a": a, "b": b, **best})
    candidates.sort(key=lambda c: (-c["score"], name_key(c["a"]), name_key(c["b"])))
    added = sorted((c for c in candidates if c["score"] >= SCAN_TILE_BAR),
                   key=lambda c: (name_key(c["a"]), name_key(c["b"])))
    official_pairs = [tuple(p) for p in tw["identical_pairs"] + tw["verified_pairs"]]
    members = defaultdict(list)
    for n, g in group_of.items():
        members[g].append(n)
    for c in added:
        c["joins"] = [sorted(members[group_of[c["a"]]], key=name_key), sorted(members[group_of[c["b"]]], key=name_key)]
    merged = twin_groups(names, official_pairs + [(c["a"], c["b"]) for c in added])
    mm = defaultdict(list)
    for n, g in merged.items():
        mm[g].append(n)
    groups = sorted((sorted(v, key=name_key) for v in mm.values() if len(v) > 1), key=lambda v: name_key(v[0]))
    direct = [c for c in controls if c["official_pair"]]
    unit = [c for c in direct if abs(c["official_scale"] - 1.0) <= 0.01]
    strong = [c for c in unit if c["official_tiles"] is None or c["official_tiles"] >= SCAN_TILE_BAR]

    def hist(c: Counter) -> dict:
        return {str(k): v for k, v in sorted(c.items())}
    below = [s for s in tail if s < SCAN_TILE_BAR]
    doc = {"entry": ENTRY_ID, "version": SCAN_VERSION, "date": dt.date.today().isoformat(),
           "inputs_sha256": inp.digest(), "query_sha256": query_sha, "twins_sha256": sha256_file(twpath),
           "constants": scan_constants(), "rule": SCAN_RULE, "originals": len(names),
           "pairs_scanned": sum(len(v) for v in rows.values()), "variants": SCAN_VARIANTS,
           "tail": {"pairs_not_in_one_group": sum(tail.values()), "score_hist": hist(tail),
                    "score_hist_by_variant": [hist(c) for c in by_variant],
                    "max_score_below_bar": max(below, default=0),
                    "pairs_at_or_above_bar": sum(v for s, v in tail.items() if s >= SCAN_TILE_BAR)},
           "positive_controls": {"pairs_in_one_group": len(controls), "official_pairs": len(direct),
                                 "official_pairs_at_scale_1": len(unit),
                                 "official_pairs_at_scale_1_reaching_bar": sum(c["score"] >= SCAN_TILE_BAR
                                                                               for c in unit),
                                 "official_pairs_at_scale_1_with_bar_tiles": len(strong),
                                 "of_those_reaching_bar": sum(c["score"] >= SCAN_TILE_BAR for c in strong),
                                 "official_pairs_at_other_scales": len(direct) - len(unit),
                                 "of_those_reaching_bar_at_scale_1": sum(c["score"] >= SCAN_TILE_BAR
                                                                         for c in direct if c not in unit),
                                 "pairs": controls},
           "added_pairs": [[c["a"], c["b"]] for c in added], "added": added, "groups": groups,
           "counts": {"pairs_added": len(added), "candidates": len(candidates),
                      "groups_before": len([v for v in members.values() if len(v) > 1]), "groups": len(groups),
                      "originals_in_groups_before": sum(len(v) for v in members.values() if len(v) > 1),
                      "originals_in_groups": sum(len(g) for g in groups),
                      "group_size_hist": hist(Counter(len(g) for g in groups))},
           "candidates": candidates, "seconds": round(time.time() - t0, 1)}
    _write_json(state_dir / SCAN, doc)
    return doc


def load_scan(path: Path, inputs_sha256: str, query_sha256: str, twins_sha256: str, names: list[str]
              ) -> tuple[list[tuple[str, str]], dict]:
    """(the supplement's pairs, the scan doc) of a SCAN file of these inputs, query and twins files and this rule, over
    every pair, its decision recomputed from its numbers; SystemExit otherwise."""
    if not Path(path).exists():
        raise SystemExit(f"{path}: no twin scan; run twin-scan first")
    doc = json.loads(Path(path).read_text())
    if (doc.get("entry") != ENTRY_ID or doc.get("version") != SCAN_VERSION or doc.get("inputs_sha256") != inputs_sha256
            or doc.get("query_sha256") != query_sha256 or doc.get("twins_sha256") != twins_sha256
            or doc.get("constants") != scan_constants()):
        raise SystemExit(f"{path}: a twin scan of other inputs, another query or twins file or other constants; run "
                         "twin-scan again")
    n = len(names)
    if doc.get("pairs_scanned") != n * (n - 1) // 2:
        raise SystemExit(f"{path}: {doc.get('pairs_scanned')} pairs scanned, not all {n * (n - 1) // 2}")
    pairs = [tuple(p) for p in doc.get("added_pairs") or []]
    for c in doc.get("candidates") or []:
        if c["score"] != max(c["tiles"], (c.get("refined") or {}).get("tiles", 0)):
            raise SystemExit(f"{path}: candidate {c['a']}/{c['b']}: its score is not its tile counts' maximum")
    want = sorted((c["a"], c["b"]) for c in doc.get("candidates") or [] if c["score"] >= SCAN_TILE_BAR)
    if sorted(pairs) != want or sorted((c["a"], c["b"]) for c in doc.get("added") or []) != want:
        raise SystemExit(f"{path}: the added pairs are not the candidates at or above the bar ({SCAN_TILE_BAR})")
    if not all(a in names and b in names for a, b in pairs):
        raise SystemExit(f"{path}: the scan names originals that are not in the query file")
    return pairs, doc


# ---- (a''') the multi-scale dihedral twin scan: an apply-only supplement of the twin groups ----------------------------
def _interp_axis(a: np.ndarray, coords: np.ndarray, axis: int) -> np.ndarray:
    """Linear interpolation of a along one axis at fractional indices coords (inside [0, n - 1])."""
    n = a.shape[axis]
    i0 = np.clip(np.floor(coords).astype(np.int64), 0, max(n - 2, 0))
    f = (coords - i0).astype(np.float32)
    if n == 1:
        return np.take(a, np.zeros(len(coords), np.int64), axis)
    shape = [1] * a.ndim
    shape[axis] = len(coords)
    f = f.reshape(shape)
    return np.take(a, i0, axis) * (1 - f) + np.take(a, i0 + 1, axis) * f


def resample(g: np.ndarray, s: float) -> np.ndarray:
    """g (grey) shown at scale s on its own grid origin, index-aligned as overlap_arrays samples (out[u] = g[u / s],
    bilinear), Gaussian-prefiltered when it shrinks (sigma 0.5 sqrt(1 / s^2 - 1)): the second image of a pair at ratio
    s is compared with this by translation only."""
    g = np.asarray(g, np.float32)
    if abs(s - 1.0) < 1e-12:
        return g
    sig = 0.5 * np.sqrt(max(1.0 / (s * s) - 1.0, 0.0))
    gp = ndimage.gaussian_filter(g, sig) if sig > 0.05 else g
    h, w = int(np.floor((g.shape[0] - 1) * s + 1e-9)) + 1, int(np.floor((g.shape[1] - 1) * s + 1e-9)) + 1
    out = _interp_axis(gp, np.arange(h) / s, 0)
    return np.ascontiguousarray(_interp_axis(out, np.arange(w) / s, 1), np.float32)


def block_mean(g: np.ndarray, factor: int) -> np.ndarray:
    h, w = (g.shape[0] // factor) * factor, (g.shape[1] // factor) * factor
    return np.asarray(g, np.float64)[:h, :w].reshape(h // factor, factor, w // factor, factor).mean((1, 3))


def coarse_ms(g: np.ndarray, factor: int, lp: float) -> np.ndarray:
    """Block means of factor px band-passed at that resolution (high-pass TWIN_HP_SIGMA / factor, then low-pass lp)."""
    z = block_mean(g, factor) if factor > 1 else np.asarray(g, np.float64)
    if min(z.shape) < 1:
        return z
    return ndimage.gaussian_filter(z - ndimage.gaussian_filter(z, TWIN_HP_SIGMA / factor, mode="reflect"), lp,
                                   mode="reflect")


def ms_ratios() -> list[tuple[float, float, bool]]:
    """The grid as (ratio r, scale s <= 1, moving original): r = s with the first original shown smaller in the second's
    variant (moving = the first), r = 1 / s with the second's variant shown smaller in the first (moving = the second);
    r = 1 once (moving = the second, as the scale-1 scan)."""
    out = [(1.0 / s, s, False) for s in reversed(SCAN_MS_SCALES[1:])]
    out.append((1.0, 1.0, False))
    out += [(s, s, True) for s in SCAN_MS_SCALES[1:]]
    return sorted(out, key=lambda t: t[0])


def _ms_min_overlap(factor: int, moving_px: int, frame_px: int) -> float:
    """Translations searched at a coarse level: overlap >= SCAN_MIN_OVERLAP full px and >= SCAN_MIN_OVERLAP_FRAC of the
    smaller image (in coarse px)."""
    return max(SCAN_MIN_OVERLAP / (factor * factor), SCAN_MIN_OVERLAP_FRAC * min(moving_px, frame_px))


def ms_level1(cf: np.ndarray, cx: np.ndarray, factor: int = SCAN_MS_FACTOR1) -> list[tuple[float, int, int, int]]:
    """Level 1: [(coarse NCC, overlap px (coarse), top-left y, x in the frame, full px)] at the best NCC and the best
    NCC x sqrt(overlap) over every translation with enough overlap; [] when none qualifies."""
    if min(cx.shape) < 2 or min(cf.shape) < 2:
        return []
    r, n = masked_ncc_map(cf, cx, _ms_min_overlap(factor, cx.size, cf.size))
    ok = r > -2
    if not ok.any():
        return []
    hb, wb = cx.shape
    out = []
    for k in sorted({int(np.argmax(r)), int(np.argmax(np.where(ok, r * np.sqrt(n), -np.inf)))}):
        ky, kx = divmod(k, r.shape[1])
        out.append((float(r.flat[k]), int(n.flat[k]), factor * (ky - hb + 1), factor * (kx - wb + 1)))
    return out


def ms_level2(b4m: np.ndarray, mshape: tuple[int, int], c4f: np.ndarray, fshape: tuple[int, int], s: float, oy: int,
              ox: int) -> tuple[float, float, int, int] | None:
    """Level 2 (SCAN_FACTOR px): the moving image's block means b4m resampled to sub-scales s * 2^(j SCAN_MS_SUB),
    |j| <= SCAN_MS_SUB_STEPS, each placed so that the centre of level 1's overlap (the anchor) stays put, the anchor then
    moved within +- SCAN_MS_SHIFT2 coarse px: the best coarse NCC, the scale interpolated between the best sub-scale's
    neighbours (parabola). Returns (NCC, scale, top-left y, x in full px) or None."""
    F = SCAN_FACTOR
    hm, wm = mshape
    H, W = fshape
    y0, y1 = max(0.0, oy), min(H - 1.0, oy + (hm - 1) * s)
    x0, x1 = max(0.0, ox), min(W - 1.0, ox + (wm - 1) * s)
    if y1 - y0 < 8 or x1 - x0 < 8:
        return None
    cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
    my, mx = (cy - oy) / s, (cx - ox) / s                      # the anchor in the moving image
    per_j = {}
    D = SCAN_MS_SHIFT2
    for j in range(-SCAN_MS_SUB_STEPS, SCAN_MS_SUB_STEPS + 1):
        s2 = s * 2.0 ** (j * SCAN_MS_SUB)
        x4 = resample(b4m, s2)
        if min(x4.shape) < 2:
            continue
        lp = ndimage.gaussian_filter(x4 - ndimage.gaussian_filter(x4, TWIN_HP_SIGMA / F, mode="reflect"),
                                     SCAN_COARSE_LP, mode="reflect")
        ty, tx = int(round((cy - s2 * my) / F)), int(round((cx - s2 * mx) / F))   # top-left, coarse px
        # the frame only where the moving image can lie within +- D coarse px of there (same NCC, smaller FFT)
        fy0, fy1 = max(0, ty - D), min(c4f.shape[0], ty + lp.shape[0] + D)
        fx0, fx1 = max(0, tx - D), min(c4f.shape[1], tx + lp.shape[1] + D)
        if fy1 - fy0 < 2 or fx1 - fx0 < 2:
            continue
        r, n = masked_ncc_map(c4f[fy0:fy1, fx0:fx1], lp, _ms_min_overlap(F, lp.size, c4f.size))
        # map entry [i, k]: the moving image's top-left at (fy0 + i - (h - 1), fx0 + k - (w - 1)); keep |shift| <= D
        h, w = lp.shape
        ii = np.arange(r.shape[0])[:, None] + fy0 - (h - 1) - ty
        kk = np.arange(r.shape[1])[None, :] + fx0 - (w - 1) - tx
        r = np.where((np.abs(ii) <= D) & (np.abs(kk) <= D), r, -2.0)
        k = int(np.argmax(r))
        if r.flat[k] <= -2:
            continue
        ky, kx = divmod(k, r.shape[1])
        per_j[j] = (float(r.flat[k]), s2, F * (fy0 + ky - (h - 1)), F * (fx0 + kx - (w - 1)))
    if not per_j:
        return None
    jb = max(per_j, key=lambda j: per_j[j][0])
    ncc, s2, by, bx = per_j[jb]
    if jb - 1 in per_j and jb + 1 in per_j:                    # parabolic peak of the NCC over log2 scale
        lo, mid, hi = per_j[jb - 1][0], ncc, per_j[jb + 1][0]
        den = lo - 2 * mid + hi
        if den < 0:
            d = float(np.clip(0.5 * (lo - hi) / den, -0.5, 0.5))
            s3 = s * 2.0 ** ((jb + d) * SCAN_MS_SUB)
            ay, ax = by + s2 * my, bx + s2 * mx                # the anchor where level 2 put it (full px) stays
            by, bx, s2 = int(round(ay - s3 * my)), int(round(ax - s3 * mx)), s3
    return ncc, s2, int(by), int(bx)


def resample_window(g: np.ndarray, s: float, u0: int, u1: int, v0: int, v1: int) -> np.ndarray:
    """resample(g, s)[u0:u1, v0:v1], computed from the part of g it needs (the prefilter's support included)."""
    g = np.asarray(g, np.float32)
    sig = 0.5 * np.sqrt(max(1.0 / (s * s) - 1.0, 0.0))
    m = int(np.ceil(4 * sig)) + 2
    r0, r1 = max(0, int(np.floor(u0 / s)) - m), min(g.shape[0], int(np.ceil((u1 - 1) / s)) + m + 2)
    c0, c1 = max(0, int(np.floor(v0 / s)) - m), min(g.shape[1], int(np.ceil((v1 - 1) / s)) + m + 2)
    part = g[r0:r1, c0:c1]
    gp = ndimage.gaussian_filter(part, sig) if sig > 0.05 else part
    rows = np.clip(np.arange(u0, u1) / s - r0, 0, part.shape[0] - 1)
    cols = np.clip(np.arange(v0, v1) / s - c0, 0, part.shape[1] - 1)
    return np.ascontiguousarray(_interp_axis(_interp_axis(gp, rows, 0), cols, 1), np.float32)


def ms_level3(gm: np.ndarray, bpf: np.ndarray, s2: float, oy: int, ox: int) -> dict:
    """Level 3 (full resolution): the moving grey image resampled to s2 (the part that can meet the frame within
    +- SCAN_OFFSET_PX, with a margin for the band-pass), band-passed, its offset refined within +- SCAN_OFFSET_PX
    (scan_offset) and the agreeing tiles counted there (tile_counts_2d). oy, ox: the resampled image's top-left."""
    H, W = bpf.shape
    hx = int(np.floor((gm.shape[0] - 1) * s2 + 1e-9)) + 1
    wx = int(np.floor((gm.shape[1] - 1) * s2 + 1e-9)) + 1
    R, M = SCAN_OFFSET_PX, int(3 * TWIN_HP_SIGMA)
    u0, u1 = max(0, -oy - R), min(hx, H - oy + R)
    v0, v1 = max(0, -ox - R), min(wx, W - ox + R)
    none = {"oy": int(oy), "ox": int(ox), "tiles": 0, "tiles_2d": 0, "overlap_px": 0}
    if u1 - u0 < TWIN_TILE or v1 - v0 < TWIN_TILE:
        return none
    U0, U1, V0, V1 = max(0, u0 - M), min(hx, u1 + M), max(0, v0 - M), min(wx, v1 + M)
    px = _bandpass(resample_window(gm, s2, U0, U1, V0, V1))
    oy3, ox3 = scan_offset(bpf, px, int(oy) + U0, int(ox) + V0)          # the window's top-left in the frame
    hb, wb = px.shape
    y0, y1, x0, x1 = max(0, oy3), min(H, oy3 + hb), max(0, ox3), min(W, ox3 + wb)
    out = {"oy": int(oy3 - U0), "ox": int(ox3 - V0), "tiles": 0, "tiles_2d": 0,
           "overlap_px": max(0, (y1 - y0)) * max(0, (x1 - x0))}
    if y1 - y0 < TWIN_TILE or x1 - x0 < TWIN_TILE:
        return out
    t, t2 = tile_counts_2d(bpf[y0:y1, x0:x1], px[y0 - oy3:y1 - oy3, x0 - ox3:x1 - ox3])
    return {**out, "tiles": t, "tiles_2d": t2}


_MS: dict = {}


def _ms_arrays(name: str) -> dict:
    """Per process: an original's grey image, full-resolution band-pass, level-1 coarse images at every grid scale
    (identity orientation; the variants are their dihedral views) and level-2 block means per dihedral variant."""
    path = _T["paths"][name]
    if path not in _MS:
        g = grey01(load_rgb(Path(path)))
        c1 = {s: coarse_ms(resample(g, s), SCAN_MS_FACTOR1, SCAN_MS_LP1) for s in SCAN_MS_SCALES}
        b4 = [block_mean(np.ascontiguousarray(dihedral_one(g, v)), SCAN_FACTOR).astype(np.float32) for v in range(8)]
        c4 = [coarse_ms(np.ascontiguousarray(dihedral_one(g, v)), SCAN_FACTOR, SCAN_COARSE_LP) for v in range(8)]
        _MS[path] = {"g": g, "bp": _bandpass(g), "c1": c1, "b4": b4, "c4": c4}
    return _MS[path]


def ms_pair(A: dict, B: dict, keep: int = SCAN_MS_PIXEL_MIN) -> tuple[list[int], dict | None]:
    """One pair (A, B: _ms_arrays of the first and the second original): for every grid ratio (ms_ratios), level 1 over
    the 8 dihedral variants of the second, then levels 2 and 3 for the best variant by NCC and by NCC x sqrt(overlap);
    a level-3 count >= SCAN_MS_PIXEL_MIN also gets pixel_evidence (2-D tiles). Returns (the score per ratio: the most
    2-D agreeing tiles of its candidates, -1 where no translation overlaps enough; the best candidate's record when its
    score reaches `keep`, else None)."""
    scores, best = [], None
    for ri, (r, s, a_moves) in enumerate(ms_ratios()):
        cands = {}
        for v in range(8):
            if a_moves:                                   # second(v) = s * first + t: the first shrinks into it
                cf, cx = dihedral_one(B["c1"][1.0], v), A["c1"][s]
            else:                                         # first = s * second(v) + t
                cf, cx = A["c1"][1.0], dihedral_one(B["c1"][s], v)
            for k, (ncc, n, oy, ox) in enumerate(ms_level1(np.ascontiguousarray(cf), np.ascontiguousarray(cx))):
                for crit, val in (("ncc", ncc), ("ncc_sqrt_n", ncc * np.sqrt(n))):
                    if crit not in cands or val > cands[crit][0]:
                        cands[crit] = (val, v, ncc, oy, ox)
        if not cands:
            scores.append(-1)
            continue
        sc_r = 0
        for v, ncc1, oy, ox in sorted({(c[1], c[2], c[3], c[4]) for c in cands.values()}):
            if a_moves:
                gm, mshape, b4m = A["g"], A["g"].shape, A["b4"][0]
                gf = np.ascontiguousarray(dihedral_one(B["g"], v))
                bpf, c4f = np.ascontiguousarray(dihedral_one(B["bp"], v)), B["c4"][v]
            else:
                gm = np.ascontiguousarray(dihedral_one(B["g"], v))
                mshape, b4m = gm.shape, B["b4"][v]
                gf, bpf, c4f = A["g"], A["bp"], A["c4"][0]
            l2 = ms_level2(b4m, mshape, c4f, gf.shape, s, oy, ox)
            if l2 is None:
                continue
            ncc2, s2, oy2, ox2 = l2
            l3 = ms_level3(gm, bpf, s2, oy2, ox2)
            rec = {"ratio_index": ri, "ratio": round(r, 5), "variant": v, "moving": "first" if a_moves else "second",
                   "ncc1": round(ncc1, 4), "ncc2": round(ncc2, 4), "scale": round(s2, 5), **l3, "score": l3["tiles_2d"]}
            if l3["tiles_2d"] >= SCAN_MS_PIXEL_MIN:
                rec["refined"] = pixel_evidence(gm, gf, s2, float(l3["ox"]), float(l3["oy"]), edge=SCAN_MS_EDGE)
                rec["score"] = max(rec["score"], rec["refined"]["tiles_2d"])
            sc_r = max(sc_r, rec["score"])
            if best is None or (rec["score"], rec["tiles_2d"]) > (best["score"], best["tiles_2d"]):
                best = rec
        scores.append(sc_r)
    return scores, (best if best is not None and best["score"] >= keep else None)


def _ms_row(i: int) -> tuple[int, list]:
    names = _T["names"]
    A = _ms_arrays(names[i])
    return i, [(j,) + ms_pair(A, _ms_arrays(names[j])) for j in range(i + 1, len(names))]


def ms_bar(pooled: Counter) -> dict:
    """The multi-scale scan's bar from its chance tail (pairs not in one twin group, each scored by its best ratio):
    S(k) = pairs scoring >= k; k0 = the largest k >= 1 with S(k) >= SCAN_MS_FIT_MIN (1 when there is none); the decay
    per tile rho = (S(k0) / S(1))^(1 / (k0 - 1)) when k0 >= 2, else SCAN_MS_RHO_FALLBACK; chance pairs expected at
    k > k0: max(S(k0), 1) rho^(k - k0); the bar is the smallest k > k0 with at most SCAN_MS_ALPHA expected, and at
    least SCAN_MS_BAR_FLOOR."""
    top = max(pooled, default=0)

    def S(k: int) -> int:
        return sum(v for s, v in pooled.items() if s >= k)
    k0 = max((k for k in range(1, top + 1) if S(k) >= SCAN_MS_FIT_MIN), default=1)
    rho = (S(k0) / S(1)) ** (1.0 / (k0 - 1)) if k0 >= 2 else SCAN_MS_RHO_FALLBACK
    rho = float(min(max(rho, 1e-6), 0.999))
    base = max(S(k0), 1)
    k = k0 + 1
    while base * rho ** (k - k0) > SCAN_MS_ALPHA:
        k += 1
    bar = max(k, SCAN_MS_BAR_FLOOR)
    return {"k0": k0, "S_k0": S(k0), "S_1": S(1), "rho": round(rho, 4), "bar_from_tail": k,
            "expected_chance_at_bar": round(base * rho ** (bar - k0), 6), "bar": bar}


def scan_ms_constants() -> dict:
    return {"ratios": [round(r, 6) for r, _, _ in ms_ratios()], "steps_per_octave": SCAN_MS_STEPS,
            "octaves": SCAN_MS_OCTAVES, "factor1": SCAN_MS_FACTOR1,
            "lp1": SCAN_MS_LP1, "factor2": SCAN_FACTOR, "lp2": SCAN_COARSE_LP, "sub": SCAN_MS_SUB,
            "sub_steps": SCAN_MS_SUB_STEPS, "shift2": SCAN_MS_SHIFT2, "offset_px": SCAN_OFFSET_PX,
            "offset_stride": SCAN_OFFSET_STRIDE, "pixel_min": SCAN_MS_PIXEL_MIN, "edge": SCAN_MS_EDGE,
            "bar_floor": SCAN_MS_BAR_FLOOR, "alpha": SCAN_MS_ALPHA, "fit_min": SCAN_MS_FIT_MIN,
            "rho_fallback": SCAN_MS_RHO_FALLBACK, "min_overlap_frac": SCAN_MIN_OVERLAP_FRAC,
            "min_overlap": SCAN_MIN_OVERLAP, "hp_sigma": TWIN_HP_SIGMA, "tile": TWIN_TILE, "tile_ncc": TWIN_TILE_NCC,
            "struct_std": TWIN_STRUCT_STD, "refine_side": TWIN_REFINE_SIDE}


SCAN_MS_RULE = ("multi-scale supplement twin pair: two originals not yet in one twin group (twins step and scale-1 scan) "
                "whose images agree, at some ratio of the grid 2^(k/8), k = -16..16 (0.25 to 4), in some dihedral "
                "variant of the second, in >= bar band-passed tiles of tile px with 2-D content on both sides (tile "
                "NCC >= tile_ncc, structure on both sides, row and column means each explaining < edge of a tile's "
                "variance), counted at the coarse-to-fine refined transform (level 1: every translation at 1/8 "
                "resolution; level 2: sub-scales and anchor at 1/4; level 3: full-resolution offset) or by "
                "pixel_evidence from there; the bar is the larger of bar_floor and the bar from the scan's own chance "
                "tail (ms_bar: <= alpha chance pairs expected at or above it); the pairs only add drops (apply)")


def twin_scan_ms(raw: Path = RAW, state_dir: Path = STATE_DIR, workers: int = WORKERS, entry: dict | None = None,
                 progress=None) -> dict:
    """(a''') The multi-scale dihedral scan (module docstring); writes state_dir/SCAN_MS (numbers and training-side ids
    only)."""
    gate()
    t0 = time.time()
    inp = read_inputs(raw, entry)
    feats, qpath = _query_for(inp, state_dir)
    names = sorted(feats, key=name_key)
    digest, query_sha, twpath = inp.digest(), sha256_file(qpath), state_dir / TWINS
    official_of, tw = load_twins(twpath, digest, query_sha, names)
    scan_pairs, _ = load_scan(state_dir / SCAN, digest, query_sha, sha256_file(twpath), names)
    known_pairs = [tuple(p) for p in tw["identical_pairs"] + tw["verified_pairs"]] + scan_pairs
    group_of = twin_groups(names, known_pairs)
    payload = {"names": names, "paths": {n: str(inp.originals[n]) for n in names}}
    _MS.clear()
    rows, jobs = {}, list(range(len(names) - 1))
    for k, (i, out) in enumerate(_run_iter(_ms_row, jobs, workers, payload), 1):
        rows[i] = out
        if progress is not None and (k % 10 == 0 or k == len(jobs)):
            progress(f"{now()} twin-scan-ms: {k} of {len(jobs)} rows, {round(time.time() - t0)} s")
    _MS.clear()
    ratios = ms_ratios()
    per_ratio = [Counter() for _ in ratios]
    pooled, scanned = Counter(), [0] * len(ratios)
    candidates, controls = [], []
    official = {(p["a"], p["b"]): p for p in tw["pairs"] if p["twin"]}
    identical = {tuple(p) for p in tw["identical_pairs"]}
    scale1 = {tuple(p) for p in scan_pairs}
    for i in sorted(rows):
        for j, scores, best in rows[i]:
            a, b = names[i], names[j]
            top = max(scores, default=-1)
            if group_of[a] == group_of[b]:                # a positive control (a known twin pair or a group's pair)
                off = official.get((a, b))
                if (a, b) in identical:
                    src, r_known = "identical", 1.0
                elif off is not None:
                    src = "twins_step"
                    r_known = off["scale"] if off["transform_from"] == a else 1.0 / off["scale"]
                elif (a, b) in scale1:
                    src, r_known = "scale1_scan", 1.0
                else:
                    src, r_known = "same_group", None
                controls.append({"a": a, "b": b, "score": top, "source": src,
                                 "known_ratio": round(r_known, 4) if r_known else None,
                                 "best_ratio": best["ratio"] if best else None,
                                 "best_variant": best["variant"] if best else None})
                continue
            for ri, sc in enumerate(scores):
                if sc >= 0:
                    per_ratio[ri][sc] += 1
                    scanned[ri] += 1
            pooled[max(top, 0)] += 1
            if best is not None:
                candidates.append({"a": a, "b": b, **best})
    bar = ms_bar(pooled)
    candidates.sort(key=lambda c: (-c["score"], name_key(c["a"]), name_key(c["b"])))
    added = sorted((c for c in candidates if c["score"] >= bar["bar"]), key=lambda c: (name_key(c["a"]),
                                                                                         name_key(c["b"])))
    members = defaultdict(list)
    for n, g in group_of.items():
        members[g].append(n)
    for c in added:
        c["joins"] = [sorted(members[group_of[c["a"]]], key=name_key), sorted(members[group_of[c["b"]]], key=name_key)]
    merged = twin_groups(names, known_pairs + [(c["a"], c["b"]) for c in added])
    mm = defaultdict(list)
    for n, g in merged.items():
        mm[g].append(n)
    groups = sorted((sorted(v, key=name_key) for v in mm.values() if len(v) > 1), key=lambda v: name_key(v[0]))

    def hist(c: Counter) -> dict:
        return {str(k): v for k, v in sorted(c.items())}
    tails = []
    for ri, (r, s, a_moves) in enumerate(ratios):
        below = [k for k in per_ratio[ri] if k < bar["bar"]]
        own = ms_bar(per_ratio[ri])                       # this ratio's tail alone (reported; the bar is pooled)
        tails.append({"ratio": round(r, 5), "pairs_scanned": scanned[ri], "score_hist": hist(per_ratio[ri]),
                      "max_score_below_bar": max(below, default=0),
                      "pairs_at_or_above_bar": sum(v for k, v in per_ratio[ri].items() if k >= bar["bar"]),
                      "own_tail": {"k0": own["k0"], "rho": own["rho"], "bar_from_tail": own["bar_from_tail"]}})
    off_ctrl = [c for c in controls if c["source"] in ("twins_step", "identical", "scale1_scan")]
    doc = {"entry": ENTRY_ID, "version": CHECK_VERSION, "date": dt.date.today().isoformat(), "inputs_sha256": digest,
           "query_sha256": query_sha, "twins_sha256": sha256_file(twpath),
           "scan_sha256": sha256_file(state_dir / SCAN), "constants": scan_ms_constants(), "rule": SCAN_MS_RULE,
           "ratios": [round(r, 5) for r, _, _ in ratios], "originals": len(names),
           "pairs_scanned": sum(len(v) for v in rows.values()), "variants": 8,
           "tail": {"pairs_not_in_one_group": sum(pooled.values()), "pooled_score_hist": hist(pooled),
                    "per_ratio": tails, "bar": bar,
                    "max_pooled_score_below_bar": max((k for k in pooled if k < bar["bar"]), default=0),
                    "pairs_at_or_above_bar": sum(v for k, v in pooled.items() if k >= bar["bar"])},
           "positive_controls": {"pairs_in_one_group": len(controls), "known_pairs": len(off_ctrl),
                                 "known_pairs_reaching_bar": sum(c["score"] >= bar["bar"] for c in off_ctrl),
                                 "pairs_reaching_bar": sum(c["score"] >= bar["bar"] for c in controls),
                                 "pairs": controls},
           "added_pairs": [[c["a"], c["b"]] for c in added], "added": added, "groups": groups,
           "counts": {"pairs_added": len(added), "candidates": len(candidates),
                      "groups_before": len([v for v in members.values() if len(v) > 1]), "groups": len(groups),
                      "originals_in_groups_before": sum(len(v) for v in members.values() if len(v) > 1),
                      "originals_in_groups": sum(len(g) for g in groups)},
           "candidates": candidates, "seconds": round(time.time() - t0, 1)}
    _write_json(state_dir / SCAN_MS, doc)
    return doc


def load_scan_ms(path: Path, inputs_sha256: str, query_sha256: str, twins_sha256: str, scan_sha256: str,
                 names: list[str]) -> tuple[list[tuple[str, str]], dict]:
    """(the multi-scale supplement's pairs, the doc) of a SCAN_MS file of these inputs, query, twins and scale-1 scan
    files and this rule, over every pair; the bar recomputed from its tail and the added pairs from its candidates;
    SystemExit otherwise."""
    if not Path(path).exists():
        raise SystemExit(f"{path}: no multi-scale twin scan; run twin-scan-ms first")
    doc = json.loads(Path(path).read_text())
    if (doc.get("entry") != ENTRY_ID or doc.get("version") != CHECK_VERSION or doc.get("inputs_sha256") != inputs_sha256
            or doc.get("query_sha256") != query_sha256 or doc.get("twins_sha256") != twins_sha256
            or doc.get("scan_sha256") != scan_sha256 or doc.get("constants") != scan_ms_constants()):
        raise SystemExit(f"{path}: a multi-scale scan of other inputs, another query, twins or scale-1 scan file or "
                         "other constants; run twin-scan-ms again")
    n = len(names)
    if doc.get("pairs_scanned") != n * (n - 1) // 2:
        raise SystemExit(f"{path}: {doc.get('pairs_scanned')} pairs scanned, not all {n * (n - 1) // 2}")
    pooled = Counter({int(k): v for k, v in doc["tail"]["pooled_score_hist"].items()})
    bar = ms_bar(pooled)
    if bar != doc["tail"]["bar"]:
        raise SystemExit(f"{path}: the bar does not follow from the tail")
    for c in doc.get("candidates") or []:
        if c["score"] != max(c["tiles_2d"], (c.get("refined") or {}).get("tiles_2d", 0)):
            raise SystemExit(f"{path}: candidate {c['a']}/{c['b']}: its score is not its 2-D tile counts' maximum")
    want = sorted((c["a"], c["b"]) for c in doc.get("candidates") or [] if c["score"] >= bar["bar"])
    pairs = [tuple(p) for p in doc.get("added_pairs") or []]
    if sorted(pairs) != want or sorted((c["a"], c["b"]) for c in doc.get("added") or []) != want:
        raise SystemExit(f"{path}: the added pairs are not the candidates at or above the bar ({bar['bar']})")
    if not all(a in names and b in names for a, b in pairs):
        raise SystemExit(f"{path}: the scan names originals that are not in the query file")
    return pairs, doc


# ---- sparse originals -----------------------------------------------------------------------------------------------
def robust_keypoints(f: cm.Features, scale: float = PASS_MIN_SCALE) -> int:
    """Query keypoints whose scale a reference showing the original at `scale` can still hold (a crop_match reference
    under UPSAMPLE_BELOW px is doubled, so its smallest keypoint sigma is ROBUST_SIGMA of its pixels)."""
    return int((np.asarray(f.sigma, np.float64) * scale >= ROBUST_SIGMA - 1e-9).sum())


def sparse_rule() -> dict:
    return {"min_robust_keypoints": SPARSE_MIN_ROBUST, "robust_sigma": round(ROBUST_SIGMA, 6),
            "scale": PASS_MIN_SCALE}


def sparse_originals(feats: dict[str, cm.Features]) -> list[str]:
    """The originals the matcher cannot verify at the gated scales: fewer than SPARSE_MIN_ROBUST robust keypoints."""
    return sorted((n for n, f in feats.items() if robust_keypoints(f) < SPARSE_MIN_ROBUST), key=name_key)


# ---- (b) calibration (training images only) -------------------------------------------------------------------------
_W: dict = {}


def gated_settings(scales=None, degrade=None) -> list[tuple[float, bool, str | None]]:
    """The settings the pass bar gates, in spec order: (scale, outline, degradation) (default: CAL_SCALES and
    CAL_DEGRADE)."""
    scales = CAL_SCALES if scales is None else scales
    degrade = CAL_DEGRADE if degrade is None else degrade
    out = [(float(g), o, None) for g in scales if g >= PASS_MIN_SCALE for o in (False, True)]
    return out + [(float(g), False, d) for g, d in degrade if g >= PASS_MIN_SCALE]


def dihedral_design() -> dict:
    return {"copies_of": "every gated setting", "variant": "1 + (mosaic index + gated setting index) % 7",
            "applied": "to the whole reference after the resize and the grey / gamma change, before the outline and "
                       "the JPEG"}


def calibration_specs(names: list[str], sample: int | None = None, scales=CAL_SCALES, degrade=CAL_DEGRADE,
                      mosaic_size: int = MOSAIC_SIZE, group_of: dict[str, str] | None = None, seed: int = SEED,
                      dihedral_copies: bool = False) -> tuple[list[dict], list[str]]:
    """(specs, the originals used): deterministic mosaics of mosaic_size originals, each at every scale with and without
    an outline, plus the degradations without one. Without group_of (version 1) the shuffled originals are cut in
    chunks (the last one absorbs a remainder); with it, each original joins the first mosaic that has room and no member
    of its twin group, so a mosaic never holds two members of one group. dihedral_copies (version 3): every gated
    setting again with the whole reference in dihedral variant 1 + (mosaic index + gated setting index) % 7."""
    rng = np.random.default_rng(seed)
    names = sorted(names, key=name_key)
    if sample and sample < len(names):
        names = sorted((names[i] for i in rng.choice(len(names), sample, replace=False)), key=name_key)
    order = [names[i] for i in rng.permutation(len(names))]
    if group_of is None:
        groups = [order[i:i + mosaic_size] for i in range(0, len(order), mosaic_size)]
        if len(groups) > 1 and len(groups[-1]) < mosaic_size:
            last = groups.pop()
            groups[-1] = groups[-1] + last
    else:
        groups = []
        for n in order:
            for grp in groups:
                if len(grp) < mosaic_size and all(group_of[m] != group_of[n] for m in grp):
                    grp.append(n)
                    break
            else:
                groups.append([n])
        if len(groups) > 1 and len(groups[-1]) < mosaic_size:
            last = groups[-1]
            for grp in reversed(groups[:-1]):
                if all(group_of[m] != group_of[x] for m in grp for x in last):
                    groups.pop()
                    grp.extend(last)
                    break
    specs = []
    for gi, grp in enumerate(groups):
        for g in scales:
            for outline in (False, True):
                specs.append({"group": grp, "group_id": gi, "scale": float(g), "outline": outline,
                              "quality": JPEG_QUALITY, "seed": seed})
        for g, d in degrade:
            specs.append({"group": grp, "group_id": gi, "scale": float(g), "outline": False, "quality": JPEG_QUALITY,
                          "degrade": d, "seed": seed})
        if dihedral_copies:
            for si, (g, outline, d) in enumerate(gated_settings(scales, degrade)):
                sp = {"group": grp, "group_id": gi, "scale": g, "outline": outline, "quality": JPEG_QUALITY,
                      "seed": seed, "dihedral": 1 + (gi + si) % 7}
                if d:
                    sp["degrade"] = d
                specs.append(sp)
    for k, s in enumerate(specs):
        s["k"] = k
    return specs, names


def mosaic(images: dict[str, np.ndarray], group: list[str], bg=MOSAIC_BG, gap: int = MOSAIC_GAP
           ) -> tuple[Image.Image, dict[str, tuple[int, int]]]:
    """Originals side by side in two rows on a canvas of colour bg, gap px apart; the image and each top-left corner."""
    rows = [group[:(len(group) + 1) // 2], group[(len(group) + 1) // 2:]]
    widths = [sum(images[s].shape[1] for s in row) + gap * (len(row) + 1) for row in rows]
    heights = [max((images[s].shape[0] for s in row), default=0) for row in rows]
    canvas = np.empty((sum(heights) + gap * 3, max(widths), 3), np.uint8)
    canvas[:] = bg
    where, y = {}, gap
    for row, hgt in zip(rows, heights):
        x = gap
        for s in row:
            h, w = images[s].shape[:2]
            canvas[y:y + h, x:x + w] = images[s]
            where[s] = (x, y)
            x += w + gap
        y += hgt + gap
    return Image.fromarray(canvas), where


def _jpeg(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def _cal_init(paths: dict[str, str], queries: list[tuple[tuple[str, int], cm.Features]], group_of: dict[str, str],
              ident: dict[str, str], want_fits: bool = False) -> None:
    """queries: [((original, dihedral variant), its features)] (version 2: every original as variant 0)."""
    keys = [k for k, _ in queries]
    fs = [f for _, f in queries]
    _W.clear()
    _W.update(paths=paths, keys=keys, feats=fs, names=sorted({k[0] for k in keys}, key=name_key), group=group_of,
              ident=ident, vsize={k: f.size for k, f in queries}, want_fits=want_fits,
              hash=np.concatenate([f.hash for f in fs]) if fs else np.zeros(0, np.uint64),
              owner=np.concatenate([np.full(len(f), i, np.int32) for i, f in enumerate(fs)]) if fs else
              np.zeros(0, np.int32),
              offsets=np.cumsum([0] + [len(f) for f in fs]))


def _reference(spec: dict) -> tuple[Image.Image, dict[str, tuple[float, float, float]]]:
    """(synthetic reference, {original: (scale, x shift, y shift) of the true transform ref = scale * original's
    variant + shift}); the variant is the spec's dihedral variant (0 without one)."""
    rng = np.random.default_rng([spec.get("seed", SEED), spec["k"]])
    imgs = {n: load_rgb(Path(_W["paths"][n])) for n in spec["group"]}
    img, where = mosaic(imgs, spec["group"])
    g, degrade = spec["scale"], spec.get("degrade")
    size = (max(1, round(img.width * g)), max(1, round(img.height * g)))
    sx, sy = size[0] / img.width, size[1] / img.height
    img = img.resize(size, {"nearest": Image.NEAREST, "bilinear": Image.BILINEAR}.get(degrade, Image.LANCZOS))
    if degrade == "grey":
        img = img.convert("L").convert("RGB")
    elif degrade == "gamma":
        img = Image.fromarray((255.0 * (np.asarray(img) / 255.0) ** 0.7).round().astype(np.uint8))
    v = int(spec.get("dihedral", 0))
    w0, h0 = img.size
    if v:
        img = Image.fromarray(np.ascontiguousarray(dihedral_one(np.asarray(img), v)))
    if spec["outline"]:
        draw = ImageDraw.Draw(img)
        for s, (x, y) in where.items():
            h, wd = imgs[s].shape[:2]
            cx, cy = (x + wd * rng.uniform(0.3, 0.7)) * sx, (y + h * rng.uniform(0.3, 0.7)) * sy
            rx, ry = wd * sx * rng.uniform(0.15, 0.35), h * sy * rng.uniform(0.15, 0.35)
            colour = OUTLINE_COLOURS[int(rng.integers(len(OUTLINE_COLOURS)))]
            if v:
                cx, cy, _, _ = dihedral_point(v, cx, cy, w0, h0)
                if (v // 2) % 2:
                    rx, ry = ry, rx
            draw.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), outline=colour, width=OUTLINE_WIDTH)
    truth = {}
    for s, (x, y) in where.items():
        h, wd = imgs[s].shape[:2]
        if v:
            X0, Y0, _, _ = dihedral_rect(v, x * sx, y * sy, (x + wd) * sx, (y + h) * sy, w0, h0)
        else:
            X0, Y0 = x * sx, y * sy
        truth[s] = ((sx + sy) / 2, X0, Y0)
    return _jpeg(img, 50 if degrade == "jpeg50" else spec["quality"]), truth


def _calibrate_one(spec: dict) -> dict:
    """One reference: every query (original, variant) matched; per original its score (a member: the fit of the
    reference's own variant, as the truth is stated for it; a non-member: its best variant), the variant-0 score, and
    with want_fits every fit (top Hough cells with >= TWIN_PROPOSAL_MIN inliers) of a non-member, as twin proposals."""
    img, truth = _reference(spec)
    rf = cm.features(img)
    i, j = cm.candidate_pairs(_W["hash"], rf.hash)
    own = _W["owner"][i]
    order = np.argsort(own, kind="stable")
    i, j, own = i[order], j[order], own[order]
    ks, starts = np.unique(own, return_index=True)
    ends = np.append(starts[1:], len(own)).astype(np.int64)
    members = set(spec["group"])
    v_ref = int(spec.get("dihedral", 0))
    by_key, fits = {}, []
    for k, a, b in zip(ks.tolist(), starts.tolist(), ends.tolist()):
        key = _W["keys"][k]
        q = _W["feats"][k]
        pr = (i[a:b] - _W["offsets"][k], j[a:b])
        fit = cm.match(q, rf, pr)
        by_key[key] = (fit.score, fit.scale, fit.shift[0], fit.shift[1])
        if _W["want_fits"] and key[0] not in members and b - a >= 3:
            for sc, s, tx, ty in proposal_fits(q, rf, pr):
                fits.append([key[0], int(key[1]), int(sc), round(s, 6), round(tx, 3), round(ty, 3)])
    zero = (0, 0.0, 0.0, 0.0)
    nv = 1 + max((k[1] for k in _W["keys"]), default=0)
    scores, any_variant, sizes, scores_v0 = {}, {}, {}, {}
    for n in _W["names"]:
        if n in members:
            scores[n] = by_key.get((n, v_ref), zero)
            sizes[n] = _W["vsize"][(n, v_ref)]
            any_variant[n] = max(by_key.get((n, v), zero)[0] for v in range(nv))
        else:
            scores[n] = max((by_key.get((n, v), zero) for v in range(nv)), key=lambda t: t[0])
        scores_v0[n] = by_key.get((n, 0), zero)[0]
    groups_in = {_W["group"][n] for n in spec["group"]}
    idents_in = {_W["ident"][n] for n in spec["group"]}
    # a non-member whose twin group is in the mosaic is neither a positive nor a negative (version 2); version 1 knew
    # only pixel-identical originals as such
    twins_in = sorted(n for n in _W["names"] if n not in truth and _W["group"][n] in groups_in)
    identical = sorted(n for n in _W["names"] if n not in truth and _W["ident"][n] in idents_in)
    geometry = {"g": float(np.mean([t[0] for t in truth.values()])), "dihedral": v_ref,
                "members": {m: [round(t[1], 3), round(t[2], 3), round(t[1] + t[0] * _W["vsize"][(m, v_ref)][0], 3),
                                round(t[2] + t[0] * _W["vsize"][(m, v_ref)][1], 3)] for m, t in truth.items()}}
    out = {"spec": {k: v for k, v in spec.items() if k != "group"}, "truth": truth, "scores": scores,
           "scores_v0": scores_v0, "any_variant": any_variant, "sizes": sizes, "twins": twins_in,
           "identical": identical, "ref_keypoints": len(rf), "ref_size": list(img.size), "geometry": geometry}
    if _W["want_fits"]:
        out["fits"] = fits
    return out


def _cal_run(specs: list[dict], paths: dict[str, str], queries: list, group_of: dict[str, str], ident: dict[str, str],
             workers: int, want_fits: bool = False) -> list[dict]:
    if workers > 1 and len(specs) > 1:
        from data_engine.adapters.custom.brats2021 import mp_context
        with ProcessPoolExecutor(workers, mp_context=mp_context(), initializer=_cal_init,
                                 initargs=(paths, queries, group_of, ident, want_fits)) as ex:
            return list(ex.map(_calibrate_one, specs, chunksize=1))
    _cal_init(paths, queries, group_of, ident, want_fits)
    return [_calibrate_one(s) for s in specs]


def localised(fit: tuple, truth: tuple[float, float, float], size: tuple[int, int]) -> bool:
    """The match recovered the true transform: scale within 10 % and the original's centre within 5 % of its size."""
    score, sc, sx, sy = fit[:4]
    g, tx, ty = truth
    if score == 0 or sc <= 0:
        return False
    cx, cy = size[0] / 2, size[1] / 2
    err = float(np.hypot(sc * cx + sx - (g * cx + tx), sc * cy + sy - (g * cy + ty)))
    return abs(sc / g - 1) <= 0.1 and err <= 0.05 * g * max(size)


def setting_name(sp: dict) -> str:
    return (f"scale {sp['scale']}" + (" outline" if sp["outline"] else "")
            + (f" {sp['degrade']}" if sp.get("degrade") else "") + (" dihedral" if sp.get("dihedral") else ""))


def _neg_summary(neg: list[int], cutoff: int) -> dict:
    a = np.asarray(neg, np.int64)
    return {"negative_pairs": int(len(a)), "negative_score_max": int(a.max()) if len(a) else 0,
            "negatives_at_or_above_cutoff": int((a >= cutoff).sum()),
            "negative_score_hist": {str(k): int(v) for k, v in sorted(Counter(a.tolist()).items())}}


def summarise(results: list[dict], sizes: dict[str, tuple[int, int]], cutoff: int | None = None,
              sparse=frozenset()) -> dict:
    """Recall per setting (at or above the cutoff AND localised) over the originals that are not sparse ('recall',
    gated) and over all ('recall_all'); the negative pairs' scores under the twin rule (gated; version 3: an original's
    best dihedral variant) and under version 1's rule (pixel-identical originals only, 'without_twin_rule'); with
    variant-0 scores, also the identity-only accounting of version 2's matching on the references without a dihedral
    copy ('identity_query_only'); the twin pairs' scores (neither); for the dihedral copies, recall per variant."""
    cutoff = cm.MIN_INLIERS if cutoff is None else cutoff
    sparse = set(sparse)
    pos, scale_of, by_variant = defaultdict(list), {}, defaultdict(lambda: defaultdict(lambda: [0, 0]))
    neg, neg_v1, neg_q0, twin_pairs = [], [], [], []
    any_q0 = False
    for r in results:
        name = setting_name(r["spec"])
        scale_of[name] = r["spec"]["scale"]
        v_ref = int(r["spec"].get("dihedral", 0))
        tw, ident = set(r.get("twins", ())), set(r.get("identical", r.get("twins", ())))
        rs = r.get("sizes") or {}
        q0 = r.get("scores_v0") if not v_ref else None
        any_q0 = any_q0 or q0 is not None
        for n, fit in r["scores"].items():
            s = int(fit[0])
            if n in r["truth"]:
                loc = localised(tuple(fit), tuple(r["truth"][n]), tuple(rs.get(n, sizes[n])))
                pos[name].append((n, s, loc))
                if v_ref and n not in sparse:
                    by_variant[name][v_ref][0] += int(s >= cutoff and loc)
                    by_variant[name][v_ref][1] += 1
                continue
            if n not in ident:
                neg_v1.append(s)
            if n in tw:
                twin_pairs.append(s)
            else:
                neg.append(s)
                if q0 is not None:
                    neg_q0.append(int(q0[n]))
    settings = {}
    for name, v in sorted(pos.items(), key=lambda kv: (-scale_of[kv[0]], kv[0])):
        ok = [(n, s >= cutoff and loc) for n, s, loc in v]
        kept = [found for n, found in ok if n not in sparse]
        sc = np.asarray([s for _, s, _ in v])
        settings[name] = {"scale": scale_of[name], "positives": len(kept),
                          "recall": float(np.mean(kept)) if kept else 0.0, "missed": int(len(kept) - sum(kept)),
                          "positives_all": len(ok), "recall_all": float(np.mean([f for _, f in ok])),
                          "missed_all": int(len(ok) - sum(f for _, f in ok)),
                          "localised": int(sum(loc for _, _, loc in v)), "score_min": int(sc.min()),
                          "score_median": float(np.median(sc))}
        if name in by_variant:
            settings[name]["recall_by_variant"] = {str(k): [a, b] for k, (a, b) in sorted(by_variant[name].items())}
    tp = np.asarray(twin_pairs, np.int64)
    out = {"cutoff": int(cutoff), "settings": settings, **_neg_summary(neg, cutoff),
           "without_twin_rule": _neg_summary(neg_v1, cutoff),
           "twin_pairs": {"pairs": int(len(tp)), "at_or_above_cutoff": int((tp >= cutoff).sum())}}
    if any_q0:
        out["identity_query_only"] = _neg_summary(neg_q0, cutoff)
    return out


def verdict(summary: dict, min_scale: float = PASS_MIN_SCALE, recall: float = PASS_RECALL,
            neg_frac: float = PASS_NEG_FRAC) -> tuple[bool, list[str]]:
    """(holds, reasons it does not): every setting at scale >= min_scale reaches the recall, and at most neg_frac of the
    negative pairs reach the cutoff."""
    reasons = []
    gated = {k: v for k, v in summary["settings"].items() if v["scale"] >= min_scale}
    if not gated:
        reasons.append(f"no positive setting at scale >= {min_scale}")
    for k, v in gated.items():
        if v["recall"] < recall:
            reasons.append(f"{k}: recall {v['recall']:.3f} < {recall}")
    n, hi = summary["negative_pairs"], summary["negatives_at_or_above_cutoff"]
    if n == 0:
        reasons.append("no negative pair")
    elif hi > neg_frac * n:
        reasons.append(f"{hi} of {n} negative pairs at or above the cutoff (> {neg_frac:g})")
    return not reasons, reasons


def calibrate(raw: Path = RAW, state_dir: Path = STATE_DIR, workers: int = WORKERS, sample: int | None = None,
              log: Path = CALIBRATION_LOG, entry: dict | None = None, scales=CAL_SCALES, degrade=CAL_DEGRADE,
              mosaic_size: int = MOSAIC_SIZE, seed: int = SEED_V3, fits: Path | None = None) -> dict:
    """(b) The cutoff check on DMID-ESD's own originals (module docstring), version 3: every gated setting also as a
    dihedral copy, each original scored by its best variant of the dihedral query, twins as one group and sparse
    originals apart; writes log (numbers only) and the matcher's fits of originals on references they are not part of
    (CAL_FITS in state_dir, or fits: the matcher-fit twin proposals)."""
    gate()
    t0 = time.time()
    inp = read_inputs(raw, entry)
    feats, qpath = _query_for(inp, state_dir)
    featsd, qdpath = _query_d_for(inp, state_dir)
    query_sha = sha256_file(qpath)
    group_of, tw = load_twins(state_dir / TWINS, inp.digest(), query_sha, list(feats))
    specs, names = calibration_specs(list(feats), sample, scales, degrade, mosaic_size, group_of, seed,
                                     dihedral_copies=True)
    paths = {n: str(inp.originals[n]) for n in names}
    ident = {n: pixel_key(load_rgb(inp.originals[n]))[2] for n in names}
    groups = {n: group_of[n] for n in names}
    sparse = [n for n in sparse_originals(feats) if n in names]
    queries = [((n, v), featsd[variant_name(n, v)]) for n in names for v in range(8)]
    results = _cal_run(specs, paths, queries, groups, ident, workers, want_fits=True)
    summary = summarise(results, {n: feats[n].size for n in names}, sparse=sparse)
    holds, reasons = verdict(summary)
    fits_path = Path(fits) if fits else state_dir / CAL_FITS
    _write_json(fits_path, {
        "entry": ENTRY_ID, "version": CHECK_VERSION, "seed": seed, "inputs_sha256": inp.digest(),
        "query_dihedral_sha256": sha256_file(qdpath), "twins_sha256": sha256_file(state_dir / TWINS),
        "rule": "every top Hough cell (>= proposal_min inliers) of an original's dihedral variant on a reference it is "
                "not part of: [original, variant, inliers, scale, tx, ty] (reference = scale * variant + t); "
                "geometry: each member's rectangle in the reference (its own dihedral variant there) and the scale",
        "proposal_min": TWIN_PROPOSAL_MIN, "top_cells": TWIN_TOP_CELLS,
        "references": [{"k": r["spec"]["k"], "setting": setting_name(r["spec"]), "geometry": r["geometry"],
                        "fits": r["fits"]} for r in results]})
    kp = np.asarray([len(feats[n]) for n in names])
    rob = np.asarray([robust_keypoints(feats[n]) for n in names])
    first = [s for s in specs if s["scale"] == float(scales[0]) and not s["outline"] and not s.get("degrade")
             and not s.get("dihedral")]
    doc = {"entry": ENTRY_ID, "version": CHECK_VERSION, "date": dt.date.today().isoformat(),
           "data": "training images only: DMID-ESD's original images (no benchmark image)",
           "query_sha256": query_sha, "query_dihedral_sha256": sha256_file(qdpath), "inputs_sha256": inp.digest(),
           "twins_sha256": sha256_file(state_dir / TWINS), "fits_sha256": sha256_file(fits_path),
           "constants": constants(), "seed": seed, "originals": len(feats), "originals_used": len(names),
           "twin_groups": tw["counts"]["groups"], "originals_in_twin_groups": tw["counts"]["originals_in_groups"],
           "identical_original_pairs": tw["counts"]["identical_pairs"],
           "sparse": {"rule": sparse_rule(), "originals": sparse, "count": len(sparse)},
           "query_keypoints": {"min": int(kp.min()), "median": float(np.median(kp)), "max": int(kp.max())},
           "robust_keypoints": {"min": int(rob.min()), "median": float(np.median(rob)), "max": int(rob.max())},
           "query_variants": 8, "dihedral": dihedral_design(), "mosaic_size": mosaic_size,
           "mosaic_sizes": {str(k): v for k, v in sorted(Counter(len(s["group"]) for s in first).items())},
           "mosaic_bg": list(MOSAIC_BG), "scales": [float(s) for s in scales], "degrade": [list(d) for d in degrade],
           "jpeg_quality": JPEG_QUALITY, "references": len(specs),
           "references_dihedral": sum(bool(s.get("dihedral")) for s in specs), "summary": summary,
           "pass_bar": {"min_scale": PASS_MIN_SCALE, "recall": PASS_RECALL, "negative_fraction": PASS_NEG_FRAC},
           "holds": holds, "reasons": reasons, "seconds": round(time.time() - t0, 1)}
    _write_json(log, doc)
    return doc


def require_calibration(log: Path, query_path: Path, twins_path: Path, query_d_path: Path | None = None) -> dict:
    """The version-3 calibration log of this query file, this dihedral query, these twins and these constants, run in
    full (every gated scale, the degradations, a dihedral copy of every gated setting, the pass bar, the registered
    seed, at least MIN_CAL_ORIGINALS originals or all of them), whose verdict, recomputed from its summary, is 'holds';
    SystemExit otherwise (the training_hold stays and the user is asked)."""
    query_d_path = Path(query_path).parent / QUERY_D if query_d_path is None else Path(query_d_path)
    if not Path(log).exists():
        raise SystemExit(f"{log}: no calibration; run calibrate first")
    doc = json.loads(Path(log).read_text())
    if (doc.get("entry") != ENTRY_ID or doc.get("version") != CHECK_VERSION
            or doc.get("query_sha256") != sha256_file(query_path) or doc.get("constants") != constants()
            or not query_d_path.exists() or doc.get("query_dihedral_sha256") != sha256_file(query_d_path)
            or (doc.get("summary") or {}).get("cutoff") != cm.MIN_INLIERS
            or not Path(twins_path).exists() or doc.get("twins_sha256") != sha256_file(twins_path)
            or (doc.get("sparse") or {}).get("rule") != sparse_rule()):
        raise SystemExit(f"{log}: calibration of another version, query or dihedral query file, twins file, constants, "
                         "sparse rule or cutoff; run calibrate again")
    gated = {float(g) for g in CAL_SCALES if g >= PASS_MIN_SCALE}
    settings = (doc.get("summary") or {}).get("settings") or {}
    want_dihedral = {setting_name({"scale": g, "outline": o, "degrade": d, "dihedral": 1})
                     for g, o, d in gated_settings()}
    if (not gated <= {float(g) for g in doc.get("scales") or []} or doc.get("degrade") != [list(d) for d in CAL_DEGRADE]
            or doc.get("pass_bar") != {"min_scale": PASS_MIN_SCALE, "recall": PASS_RECALL,
                                       "negative_fraction": PASS_NEG_FRAC}
            or doc.get("seed") != SEED_V3 or doc.get("dihedral") != dihedral_design()
            or not want_dihedral <= set(settings)
            or int(doc.get("originals_used") or 0) < min(int(doc.get("originals") or 0), MIN_CAL_ORIGINALS)
            or not doc.get("originals")):
        raise SystemExit(f"{log}: a reduced calibration (scales, degradations, dihedral copies, pass bar, seed, or fewer "
                         f"than {MIN_CAL_ORIGINALS} originals) does not count; run calibrate with its defaults")
    holds, reasons = verdict(doc["summary"])
    if not holds or doc.get("holds") is not True:
        raise SystemExit(f"the crop_match cutoff does not hold on DMID-ESD's darkfield fields "
                         f"({reasons or doc.get('reasons')}): the training_hold stays and the user is asked (registry "
                         "needs_human (7b))")
    return doc


# ---- (a'''') matcher-fit twin proposals: every calibration fit between two originals, the twins step's pixel test ---
def fit_proposals(geometry: dict, fit: list, vsize: tuple[int, int]) -> list[tuple]:
    """The member proposals of one calibration fit [original, variant, inliers, scale, tx, ty] (reference = scale x the
    original's variant + t): for every other mosaic member whose rectangle in the reference overlaps the variant's
    footprint by >= FIT_MIN_OVERLAP px, (original, variant, member, the member's variant (the reference's), scale, tx,
    ty, inliers) mapping the original's variant into the member's (member's variant = scale x original's + t)."""
    n, v, score, s, tx, ty = fit
    W, H = vsize
    fx0, fy0, fx1, fy1 = tx, ty, tx + s * W, ty + s * H
    g, w = float(geometry["g"]), int(geometry["dihedral"])
    out = []
    for m, (X0, Y0, X1, Y1) in sorted(geometry["members"].items(), key=lambda kv: name_key(kv[0])):
        ix, iy = min(fx1, X1) - max(fx0, X0), min(fy1, Y1) - max(fy0, Y0)
        if m == n or ix <= 0 or iy <= 0 or ix * iy < FIT_MIN_OVERLAP:
            continue
        out.append((n, int(v), m, w, float(s) / g, (float(tx) - X0) / g, (float(ty) - Y0) / g, int(score)))
    return out


@lru_cache(maxsize=256)
def _variant_grey(name: str, v: int) -> np.ndarray:
    return np.ascontiguousarray(dihedral_one(_orig_grey(name), v))


def _fit_verify(p: dict) -> dict:
    e = pixel_evidence(_variant_grey(p["a"], p["va"]), _variant_grey(p["b"], p["vb"]), p["scale0"], p["tx0"], p["ty0"])
    return {**p, **e}


FITS_RULE = ("matcher-fit supplement twin pair: two originals not yet in one twin group (twins step and scale-1 scan) "
             "such that some fit of one on a calibration reference it is not part of (version 2 and version 3 "
             "calibrations; every top Hough cell with >= proposal_min inliers, any dihedral variant), mapped onto a "
             "mosaic member its footprint overlaps, passes the twins step's pixel test there (pixel_evidence refined; "
             "is_twin at twins.json's ncc_cutoff and tile_cutoff); the pairs only add drops (apply). Decoys (each "
             "proposal with the member in another dihedral variant) estimate the rate of false twins")


def twin_fits(raw: Path = RAW, state_dir: Path = STATE_DIR, workers: int = WORKERS, entry: dict | None = None,
              calibration: Path = CALIBRATION_LOG) -> dict:
    """(a'''') The matcher-fit supplement (module docstring); writes state_dir/FITS (numbers and training-side ids)."""
    gate()
    t0 = time.time()
    inp = read_inputs(raw, entry)
    digest = inp.digest()
    feats, qpath = _query_for(inp, state_dir)
    featsd, qdpath = _query_d_for(inp, state_dir)
    names = sorted(feats, key=name_key)
    query_sha, twpath = sha256_file(qpath), state_dir / TWINS
    official_of, tw = load_twins(twpath, digest, query_sha, names)
    scan_pairs, _ = load_scan(state_dir / SCAN, digest, query_sha, sha256_file(twpath), names)
    known = [tuple(p) for p in tw["identical_pairs"] + tw["verified_pairs"]] + scan_pairs
    known_of = twin_groups(names, known)
    cal = require_calibration(calibration, qpath, twpath, qdpath)
    fits_path = state_dir / CAL_FITS
    if not fits_path.exists() or sha256_file(fits_path) != cal.get("fits_sha256"):
        raise SystemExit(f"{fits_path}: not the fits of {calibration}; run calibrate again")
    f3 = json.loads(fits_path.read_text())
    # version 2's calibration references again (deterministic from SEED_V2 and the official twin groups), variant 0
    specs2, _ = calibration_specs(names, None, CAL_SCALES, CAL_DEGRADE, MOSAIC_SIZE, official_of, SEED_V2)
    paths = {n: str(inp.originals[n]) for n in names}
    ident = {n: pixel_key(load_rgb(inp.originals[n]))[2] for n in names}
    res2 = _cal_run(specs2, paths, [((n, 0), feats[n]) for n in names], official_of, ident, workers, want_fits=True)
    vsize = {variant_of(k): f.size for k, f in featsd.items()}
    props, st = {}, Counter()
    sources = (("calibration_v2", [(r["geometry"], r["fits"], r["spec"]["k"]) for r in res2]),
               ("calibration_v3", [(x["geometry"], x["fits"], x["k"]) for x in f3["references"]]))
    for source, refs in sources:
        st[f"{source}_references"] = len(refs)
        for geom, fits, k in refs:
            for fit in fits:
                st[f"{source}_fits"] += 1
                for n, v, m, w, s, tx, ty, score in fit_proposals(geom, fit, vsize[(fit[0], int(fit[1]))]):
                    if known_of[n] == known_of[m]:
                        st[f"{source}_proposals_in_known_groups"] += 1
                        continue
                    st[f"{source}_proposals"] += 1
                    key = (n, v, m, w, round(float(np.log2(s)), 6), round(tx, 3), round(ty, 3))
                    if key not in props or score > props[key]["inliers"]:
                        props[key] = {"a": n, "va": v, "b": m, "vb": w, "scale0": s, "tx0": tx, "ty0": ty,
                                      "inliers": score, "source": source, "k": k}
    jobs = [props[k] for k in sorted(props, key=lambda k: (name_key(k[0]), k[1], name_key(k[2])) + k[3:])]
    payload = {"paths": paths}
    _orig_grey.cache_clear()
    _variant_grey.cache_clear()
    checked = _run(_fit_verify, jobs, workers, payload)
    rng = np.random.default_rng(FIT_DECOY_SEED)
    decoy_jobs = [{**p, "vb": int((p["vb"] + 1 + int(rng.integers(7))) % 8)} for p in jobs]
    decoys = _run(_fit_verify, decoy_jobs, workers, payload)
    ncc_cut, tile_cut = tw["ncc_cutoff"], tw["tile_cutoff"]
    by_pair = defaultdict(list)
    for c in checked:
        c["twin"] = is_twin(c, ncc_cut, tile_cut)
        by_pair[_pair_key(c["a"], c["b"])].append(c)
    added = []
    for k in sorted(by_pair, key=lambda t: (name_key(t[0]), name_key(t[1]))):
        cs = by_pair[k]
        ok = [c for c in cs if c["twin"]]
        if ok:
            best = max(ok, key=lambda c: (c["tiles"], c["ncc"]))
            added.append({"a": k[0], "b": k[1], "proposals": len(cs), "twin_proposals": len(ok), "best": best})
    for d in decoys:
        d["twin"] = is_twin(d, ncc_cut, tile_cut)
    members = defaultdict(list)
    for n, g in known_of.items():
        members[g].append(n)
    for c in added:
        c["joins"] = [sorted(members[known_of[c["a"]]], key=name_key), sorted(members[known_of[c["b"]]], key=name_key)]
    merged = twin_groups(names, known + [(c["a"], c["b"]) for c in added])
    mm = defaultdict(list)
    for n, g in merged.items():
        mm[g].append(n)
    groups = sorted((sorted(v, key=name_key) for v in mm.values() if len(v) > 1), key=lambda v: name_key(v[0]))
    n_dec, k_dec = len(decoys), sum(d["twin"] for d in decoys)
    doc = {"entry": ENTRY_ID, "version": CHECK_VERSION, "date": dt.date.today().isoformat(), "inputs_sha256": digest,
           "query_sha256": query_sha, "query_dihedral_sha256": sha256_file(qdpath), "twins_sha256": sha256_file(twpath),
           "scan_sha256": sha256_file(state_dir / SCAN), "calibration_sha256": sha256_file(calibration),
           "fits_sha256": sha256_file(fits_path), "seed_v2": SEED_V2, "seed_v3": cal["seed"], "rule": FITS_RULE,
           "constants": fits_constants(), "ncc_cutoff": ncc_cut, "tile_cutoff": tile_cut,
           "counts": {**dict(sorted(st.items())), "proposals_checked": len(checked),
                      "proposal_pairs": len(by_pair), "pairs_added": len(added),
                      "groups_before": len([v for v in members.values() if len(v) > 1]), "groups": len(groups),
                      "originals_in_groups": sum(len(g) for g in groups)},
           "proposal_ncc_hist": _hist([c["ncc"] for c in checked], 0.05, 2),
           "proposal_tiles_hist": {str(k): v for k, v in sorted(Counter(c["tiles"] for c in checked).items())},
           "decoys": {"checked": n_dec, "judged_twin": k_dec,
                      "rate": round(k_dec / n_dec, 6) if n_dec else None,
                      "rate_upper_95": round((3.0 if k_dec == 0 else k_dec + 2.0 * np.sqrt(k_dec)) / n_dec, 6)
                      if n_dec else None,
                      "ncc_max": round(max((d["ncc"] for d in decoys), default=0.0), 4),
                      "tiles_max": max((d["tiles"] for d in decoys), default=0),
                      "ncc_hist": _hist([d["ncc"] for d in decoys], 0.05, 2),
                      "tiles_hist": {str(k): v for k, v in sorted(Counter(d["tiles"] for d in decoys).items())},
                      "judged_twin_list": [{k: d[k] for k in ("a", "va", "b", "vb", "ncc", "tiles", "overlap_px")}
                                           for d in decoys if d["twin"]]},
           "added_pairs": [[c["a"], c["b"]] for c in added], "added": added, "groups": groups,
           "pairs": [{"a": k[0], "b": k[1], "proposals": len(cs), "twin": any(c["twin"] for c in cs),
                      "best": max(cs, key=lambda c: (c["tiles"], c["ncc"]))}
                     for k, cs in sorted(by_pair.items(), key=lambda kv: (name_key(kv[0][0]), name_key(kv[0][1])))],
           "seconds": round(time.time() - t0, 1)}
    _write_json(state_dir / FITS, doc)
    return doc


def fits_constants() -> dict:
    return {"v2_seed": SEED_V2, "v2_scales": [float(g) for g in CAL_SCALES], "v2_degrade": [list(d) for d in CAL_DEGRADE],
            "v2_mosaic_size": MOSAIC_SIZE, "proposal_min": TWIN_PROPOSAL_MIN, "top_cells": TWIN_TOP_CELLS,
            "min_overlap_ref_px": FIT_MIN_OVERLAP,
            "decoy_seed": FIT_DECOY_SEED, "refine_side": TWIN_REFINE_SIDE, "tile": TWIN_TILE,
            "tile_ncc": TWIN_TILE_NCC, "struct_std": TWIN_STRUCT_STD, "min_overlap": TWIN_MIN_OVERLAP}


def load_fits(path: Path, inputs_sha256: str, query_sha256: str, twins_sha256: str, scan_sha256: str,
              calibration_sha256: str, names: list[str], cutoffs: tuple[float, int]
              ) -> tuple[list[tuple[str, str]], dict]:
    """(the matcher-fit supplement's pairs, the doc) of a FITS file of these inputs, query, twins, scale-1 scan and
    calibration files and this rule, each added pair's decision recomputed from its numbers; SystemExit otherwise."""
    if not Path(path).exists():
        raise SystemExit(f"{path}: no matcher-fit twin proposals; run twin-fits first")
    doc = json.loads(Path(path).read_text())
    if (doc.get("entry") != ENTRY_ID or doc.get("version") != CHECK_VERSION or doc.get("inputs_sha256") != inputs_sha256
            or doc.get("query_sha256") != query_sha256 or doc.get("twins_sha256") != twins_sha256
            or doc.get("scan_sha256") != scan_sha256 or doc.get("calibration_sha256") != calibration_sha256
            or doc.get("constants") != fits_constants()):
        raise SystemExit(f"{path}: matcher-fit proposals of other inputs, another query, twins, scan or calibration "
                         "file or other constants; run twin-fits again")
    cut = (doc.get("ncc_cutoff"), doc.get("tile_cutoff"))
    if cut != tuple(cutoffs):
        raise SystemExit(f"{path}: cutoffs {cut} are not twins.json's {tuple(cutoffs)}")
    pairs = [tuple(p) for p in doc.get("added_pairs") or []]
    want = sorted((p["a"], p["b"]) for p in doc.get("pairs") or [] if p["twin"])
    if sorted(pairs) != want or not all(is_twin(c["best"], *cut) for c in doc.get("added") or []):
        raise SystemExit(f"{path}: the added pairs are not the proposal pairs the pixel test calls twins")
    if not all(a in names and b in names for a, b in pairs):
        raise SystemExit(f"{path}: the proposals name originals that are not in the query file")
    return pairs, doc


# ---- rotations by other angles: a pre-registered probe (reported, never gated) ----------------------------------------
def _probe_one(job: tuple[str, float]) -> tuple[str, float, int, int]:
    n, angle = job
    img = Image.fromarray(load_rgb(Path(_T["paths"][n])))
    if angle:
        img = img.rotate(angle, resample=Image.BILINEAR, expand=True, fillcolor=MOSAIC_BG)
    rf = cm.features(_jpeg(img, JPEG_QUALITY))
    scores = [cm.match(q, rf).score for q in _T["queries"][n]]
    best = int(np.argmax(scores))
    return n, float(angle), int(scores[best]), best


def rotation_probe(raw: Path = RAW, state_dir: Path = STATE_DIR, workers: int = WORKERS, entry: dict | None = None,
                   log: Path = PROBE_LOG) -> dict:
    """The residual for rotations that are not quarter turns, reported and never gated: PROBE_ORIGINALS non-sparse
    originals (seeded) each shown alone, at full scale, rotated by each of PROBE_ANGLES (and the controls), JPEG q
    JPEG_QUALITY, scored by the best of their 8 dihedral query variants; recall = score >= the cutoff."""
    gate()
    t0 = time.time()
    inp = read_inputs(raw, entry)
    feats, qpath = _query_for(inp, state_dir)
    featsd, qdpath = _query_d_for(inp, state_dir)
    sparse = set(sparse_originals(feats))
    pool = [n for n in sorted(feats, key=name_key) if n not in sparse]
    rng = np.random.default_rng(PROBE_SEED)
    pick = sorted((pool[i] for i in rng.choice(len(pool), min(PROBE_ORIGINALS, len(pool)), replace=False)),
                  key=name_key)
    jobs = [(n, float(a)) for n in pick for a in PROBE_CONTROLS + PROBE_ANGLES]
    payload = {"paths": {n: str(inp.originals[n]) for n in pick},
               "queries": {n: [featsd[variant_name(n, v)] for v in range(8)] for n in pick}}
    got = _run(_probe_one, jobs, workers, payload)
    by_angle = defaultdict(list)
    for n, a, s, v in got:
        by_angle[a].append((s, v))
    angles = {}
    for a in sorted(by_angle):
        s = np.asarray([x for x, _ in by_angle[a]])
        angles[str(a)] = {"originals": len(s), "recall": round(float(np.mean(s >= cm.MIN_INLIERS)), 4),
                          "found": int((s >= cm.MIN_INLIERS).sum()), "score_median": float(np.median(s)),
                          "score_min": int(s.min()),
                          "best_variant_hist": {str(k): v for k, v in sorted(Counter(v for _, v in
                                                                                         by_angle[a]).items())}}
    doc = {"entry": ENTRY_ID, "version": CHECK_VERSION, "date": dt.date.today().isoformat(),
           "data": "training images only: DMID-ESD's original images (no benchmark image)", "gated": False,
           "inputs_sha256": inp.digest(), "query_dihedral_sha256": sha256_file(qdpath), "seed": PROBE_SEED,
           "originals": pick, "angles": angles, "controls": list(PROBE_CONTROLS), "cutoff": cm.MIN_INLIERS,
           "rule": "each original alone, rotated by the angle (bilinear, canvas expanded, black corners), JPEG q 85, "
                   "full scale; score = the best of its 8 dihedral query variants (crop_match.match)",
           "seconds": round(time.time() - t0, 1)}
    _write_json(log, doc)
    return doc


# ---- the user's approval of this version ------------------------------------------------------------------------------
DMID_QUERY_NAME = re.compile(rf"^orig_\d+(?:{re.escape(VARIANT_SEP)}[0-7])?$")


def _file_at_commit(commit: str, path: str = MODULE_PATH) -> bytes | None:
    """A file of the repository as committed at `commit` (git show), or None when git cannot show it."""
    try:
        r = subprocess.run(["git", "-C", str(REPO), "show", f"{commit}:{path}"], capture_output=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 else None


def running_modules() -> dict[str, str]:
    """sha256 of each APPROVAL_MODULES file as it is on disk now (the code a run would execute)."""
    return {p: sha256_file(REPO / p) for p in APPROVAL_MODULES}


def approval_problems(record: Path | None = None) -> list[str]:
    """Why the decision record (default APPROVAL_RECORD) does not approve the running code; [] when it does: decision
    'approve' of this entry, module and CHECK_VERSION by a named person on a date, every APPROVAL_RULINGS key true, and
    a commit at which every APPROVAL_MODULES file (git) equals both the record's sha256 and the running file."""
    record = Path(APPROVAL_RECORD if record is None else record)
    if not record.exists():
        return ["no decision record"]
    try:
        d = json.loads(record.read_text())
    except ValueError:
        return ["not JSON"]
    if not isinstance(d, dict):
        return ["not a JSON object"]
    probs = []
    for key, want in (("decision", "approve"), ("entry", ENTRY_ID), ("check", MODULE_PATH),
                      ("check_version", CHECK_VERSION)):
        if d.get(key) != want:
            probs.append(f"{key} is not {want!r}")
    if not str(d.get("approved_by") or "").strip():
        probs.append("approved_by is empty")
    try:
        dt.date.fromisoformat(str(d.get("approved_date")))
    except ValueError:
        probs.append("approved_date is not a date (YYYY-MM-DD)")
    rulings = d.get("rulings") if isinstance(d.get("rulings"), dict) else {}
    missing = [k for k in APPROVAL_RULINGS if rulings.get(k) is not True]
    if missing:
        probs.append(f"rulings not set to true: {missing}")
    running = running_modules()
    pinned = d.get("modules") if isinstance(d.get("modules"), dict) else {}
    if sorted(pinned) != sorted(APPROVAL_MODULES):
        probs.append(f"modules must pin exactly {list(APPROVAL_MODULES)}")
    for p, sha in running.items():
        if pinned.get(p) != sha:
            probs.append(f"modules[{p!r}] is not the running file's sha256 ({sha[:12]}...)")
    commit = str(d.get("commit") or "")
    if not re.fullmatch(r"[0-9a-f]{7,40}", commit):
        probs.append("commit is not a git commit id")
    else:
        for p, sha in running.items():
            blob = _file_at_commit(commit, p)
            if blob is None:
                probs.append(f"git cannot show {p} at commit {commit}")
            elif hashlib.sha256(blob).hexdigest() != sha:
                probs.append(f"{p} at commit {commit} is not the running file")
    return probs


def require_approval(record: Path | None = None) -> dict:
    """The user's decision record approving this version at this code's commit; SystemExit otherwise (crop-match,
    whole-image and apply call it right after the ledger gate, before reading or fetching anything; the builder's
    crop-match mode calls approval_problems for any DMID-ESD query)."""
    record = Path(APPROVAL_RECORD if record is None else record)
    probs = approval_problems(record)
    if probs:
        raise SystemExit(f"{record}: no approval of version {CHECK_VERSION} of this check holds ({'; '.join(probs)}): "
                         "crop-match, whole-image and apply refuse until the user writes this decision record "
                         "(approval-template prints one to fill in; agents never write it)")
    return json.loads(record.read_text())


def is_dmid_query(entry: str, names) -> bool:
    """A crop-match query of this entry: its entry is ENTRY_ID, or any of its region names is a DMID-ESD original's
    ('orig_<N>', or '<original>~v<k>' of the dihedral query), whatever entry it claims (a query mixing DMID-ESD's
    originals with other regions counts too)."""
    return str(entry) == ENTRY_ID or any(DMID_QUERY_NAME.match(str(n)) for n in names)


def approval_template() -> dict:
    """The decision record for the user to fill in (approved_by, approved_date, each ruling true) and save as
    APPROVAL_RECORD, naming HEAD's commit; SystemExit when a pinned module differs from HEAD's copy."""
    try:
        head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=60).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        head = ""
    running = running_modules()
    for p, sha in running.items():
        blob = _file_at_commit(head, p) if head else None
        if blob is None or hashlib.sha256(blob).hexdigest() != sha:
            raise SystemExit(f"{p} differs from HEAD's copy (or git is unavailable): commit it first")
    return {"decision": "approve", "entry": ENTRY_ID, "check": MODULE_PATH, "check_version": CHECK_VERSION,
            "commit": head, "modules": running, "approved_by": "", "approved_date": "",
            "rulings": {k: None for k in APPROVAL_RULINGS}, "rulings_text": dict(APPROVAL_RULINGS), "note": ""}


# ---- (c) crop-match against the benchmark reference sets ------------------------------------------------------------
def crop_match(state_dir: Path = STATE_DIR, workers: int = CROP_MATCH_WORKERS, sets: tuple[str, ...] = REQUIRED_SETS,
               calibration: Path = CALIBRATION_LOG, scratch_root: Path | None = None) -> dict:
    """(c) The builder's crop-match mode on each set with QUERY_D (every original in its 8 dihedral variants); writes
    state_dir/RESULT per set (training side only). Refuses without the user's approval of this version
    (require_approval)."""
    gate()
    require_approval()
    bad = [s for s in sets if s not in REQUIRED_SETS]
    if bad:
        raise SystemExit(f"{bad}: not a set of this check ({list(REQUIRED_SETS)})")
    qpath, qdpath = state_dir / QUERY, state_dir / QUERY_D
    for p, step in ((qpath, "query"), (qdpath, "query-dihedral")):
        if not p.exists():
            raise SystemExit(f"{p}: no query file; run {step} first")
    _, meta = load_query(qdpath)
    if meta["entry"] != ENTRY_ID:
        raise SystemExit(f"{qdpath}: query file of entry {meta['entry']!r}, not {ENTRY_ID}")
    require_calibration(calibration, qpath, state_dir / TWINS, qdpath)
    from data_engine.decontam import build_reference_hashes as B
    B.require_section4_approval(APPROVAL, ("crop-tolerant", ENTRY_ID))   # before any download (the builder again)
    out = {}
    for s in sets:
        kw = {} if scratch_root is None else {"scratch_root": Path(scratch_root)}
        res = B.crop_match_hf(s, qdpath, APPROVAL, workers=workers, **kw)
        path = state_dir / RESULT.format(s)
        _write_json(path, res)
        out[s] = {"images": res["images"], "unreadable": res["unreadable"], "unprocessable": res["unprocessable"],
                  "originals_matched": len({variant_of(n)[0] for n in res["matched"]}), "result": str(path)}
    return out


# ---- (e) whole-image check of the originals against every reference set ---------------------------------------
def reference_files(ref_dir: Path | None = None, required: set[str] | None = None) -> list[Path]:
    """Every reference .npz in ref_dir (default reference_hashes/), sorted as build_shards loads them; SystemExit unless
    every required set (default build_shards.required_reference_sets(): the dev set and its revisions included) is
    present."""
    from data_engine.build_shards import required_reference_sets
    from data_engine.decontam.build_reference_hashes import OUT_DIR
    ref_dir = Path(ref_dir or OUT_DIR)
    assert_not_quarantined(ref_dir)
    files = sorted(ref_dir.glob("*.npz"))
    required = required_reference_sets() if required is None else set(required)
    missing = sorted(set(required) - {p.stem for p in files})
    if missing:
        raise SystemExit(f"reference hashes missing for {len(missing)} required set(s) {missing}: refusing to check "
                         "before full decontamination (docs/compliance.md section 4)")
    return files


def whole_image(raw: Path = RAW, state_dir: Path = STATE_DIR, ref_dir: Path | None = None,
                required: set[str] | None = None, workers: int = WORKERS, entry: dict | None = None) -> dict:
    """(e) The originals through build_shards' Deduper against every reference set; writes state_dir/WHOLE (the
    training-side originals hit or unreadable, and counts; nothing reference-side). Refuses without the user's
    approval of this version (require_approval)."""
    from data_engine.decontam.index import Deduper, RefIndex
    gate()
    require_approval()
    inp = read_inputs(raw, entry)
    files = reference_files(ref_dir, required)
    index = RefIndex.load(files)
    names = sorted(inp.originals, key=name_key)
    records = [{"dataset_id": ENTRY_ID, "group": n, "image": str(inp.originals[n])} for n in names]
    dd = Deduper(index, workers=workers)
    hs = dd._hashes(records)
    hit = dd.hits(records, hs)
    unreadable = [records[i]["group"] for i, h in enumerate(hs) if h is None]
    doc = {"entry": ENTRY_ID, "date": dt.date.today().isoformat(), "inputs_sha256": inp.digest(),
           "rule": "build_shards' Deduper.hits: raw and de-padded candidate hashes vs every row (dihedral rows "
                   "included) under its set's SET_MATCH_RULES rule",
           "reference_sets": [p.stem for p in files], "reference_rows": len(index), "originals_checked": len(records),
           "hit": sorted((records[i]["group"] for i in hit), key=name_key),
           "unreadable": sorted(unreadable, key=name_key),
           "counts": {"image_hits": len(hit), "unreadable": len(unreadable)}}
    _write_json(state_dir / WHOLE, doc)
    return doc


# ---- (d) + (e): the training_exclude list ---------------------------------------------------------------------------
def _crop_match_result(path: Path, set_name: str, names: list[str], query_sha: str) -> dict:
    """One builder result, validated as lizard_crop_check.apply validates its results (names: the query's names, here
    the dihedral query's '<original>~v<k>')."""
    if not path.exists():
        raise SystemExit(f"no result for {set_name} ({path}): run crop-match")
    d = json.loads(path.read_text())
    s = d.get("set")
    if s != set_name:
        raise SystemExit(f"{path}: result of set {s!r}, not {set_name}")
    if d.get("entry") != ENTRY_ID:
        raise SystemExit(f"{s}: result of entry {d.get('entry')!r}, not {ENTRY_ID}")
    if d.get("query_sha256") != query_sha:
        raise SystemExit(f"{s}: result computed from another query file ({d.get('query_sha256')})")
    if d.get("cutoff") != cm.MIN_INLIERS:
        raise SystemExit(f"{s}: result cutoff {d.get('cutoff')!r} is not crop_match.MIN_INLIERS ({cm.MIN_INLIERS})")
    for k in ("unreadable", "unprocessable"):
        if k not in d:
            raise SystemExit(f"{s}: {k!r} missing from the result, so the check cannot be shown complete")
        if d[k]:
            raise SystemExit(f"{s}: {d[k]} {k} image(s) ({d.get('unreadable_reasons')}): the check is incomplete; fix "
                             "that and run the set again")
    if not d.get("images"):
        raise SystemExit(f"{s}: no image was checked")
    if d.get("images") != EXPECTED_SET_IMAGES[s]:
        raise SystemExit(f"{s}: {d.get('images')} images read, not the {EXPECTED_SET_IMAGES[s]} of the hashed revision "
                         "(a partial fetch or another revision of the benchmark): a person looks first")
    if sorted(d.get("best_score") or {}) != sorted(names) or not set(d.get("matched") or []) <= set(names):
        raise SystemExit(f"{s}: result originals differ from the query file's")
    if set(d["matched"]) != {n for n, v in d["best_score"].items() if v >= d["cutoff"]}:
        raise SystemExit(f"{s}: matched originals inconsistent with best_score at the cutoff")
    return d


def apply(raw: Path = RAW, state_dir: Path = STATE_DIR, drop_list: Path = DROP_LIST, report: Path = REPORT,
          calibration: Path = CALIBRATION_LOG, required: set[str] | None = None, entry: dict | None = None,
          max_untraced_frac: float = MAX_UNTRACED_FRAC) -> dict:
    """(d) + (e): DROP_LIST and REPORT from the outputs of every step, all for the inputs on disk (module docstring).
    Nothing is written on a refusal (the user's approval of this version included)."""
    gate()
    require_approval()
    inp = read_inputs(raw, entry)
    digest = inp.digest()
    tpath, qpath, qdpath, wpath = state_dir / TRACE, state_dir / QUERY, state_dir / QUERY_D, state_dir / WHOLE
    twpath, spath, fpath, mspath = state_dir / TWINS, state_dir / SCAN, state_dir / FITS, state_dir / SCAN_MS
    for p, step in ((tpath, "trace"), (qpath, "query"), (qdpath, "query-dihedral"), (twpath, "twins"),
                    (spath, "twin-scan"), (fpath, "twin-fits"), (mspath, "twin-scan-ms"), (wpath, "whole-image")):
        if not p.exists():
            raise SystemExit(f"{p}: missing; run {step} first")
    tr = json.loads(tpath.read_text())
    if tr.get("entry") != ENTRY_ID or tr.get("version") != TRACE_VERSION or tr.get("inputs_sha256") != digest:
        raise SystemExit(f"{tpath}: traced from other inputs or by another version; run trace again")
    if tr.get("constants") != trace_constants():
        raise SystemExit(f"{tpath}: traced with other constants than this module's trace_constants(); run trace again")
    if sorted(set(tr["crops"]) | set(tr["untraced"])) != sorted(inp.crops) or set(tr["crops"]) & set(tr["untraced"]):
        raise SystemExit(f"{tpath}: the trace does not account for every crop exactly once")
    group_check = resized_group_check(tr["crops"])
    if group_check["violations"]:
        raise SystemExit(f"{tpath}: layer C's id-group cross-check fails ({group_check['violations']} violation(s), "
                         f"e.g. {group_check['first_violations'][:3]}): the training_hold stays and a person looks")
    feats, meta = load_query(qpath)
    names = sorted(feats, key=name_key)
    if meta["entry"] != ENTRY_ID or meta["inputs_sha256"] != digest or sorted(names) != sorted(inp.originals):
        raise SystemExit(f"{qpath}: query file of other inputs; run query (and calibrate, crop-match) again")
    _query_d_for(inp, state_dir)
    query_sha, qd_sha = sha256_file(qpath), sha256_file(qdpath)
    official_of, tw = load_twins(twpath, digest, query_sha, names)
    twins_sha, scan_sha = sha256_file(twpath), sha256_file(spath)
    scan_pairs, sc = load_scan(spath, digest, query_sha, twins_sha, names)
    cal = require_calibration(calibration, qpath, twpath, qdpath)
    sparse = sparse_originals(feats)
    if cal["sparse"]["originals"] != sparse:
        raise SystemExit(f"{calibration}: its sparse originals differ from the query file's; run calibrate again")
    fit_pairs, fd = load_fits(fpath, digest, query_sha, twins_sha, scan_sha, sha256_file(calibration), names,
                              (tw["ncc_cutoff"], tw["tile_cutoff"]))
    ms_pairs, md = load_scan_ms(mspath, digest, query_sha, twins_sha, scan_sha, names)
    official = [tuple(p) for p in tw["identical_pairs"] + tw["verified_pairs"]]
    group_of = twin_groups(names, official + scan_pairs + fit_pairs + ms_pairs)
    vnames = [variant_name(n, v) for n in names for v in range(8)]
    results = {s: _crop_match_result(state_dir / RESULT.format(s), s, vnames, qd_sha) for s in REQUIRED_SETS}
    wh = json.loads(wpath.read_text())
    if required is None:
        from data_engine.build_shards import required_reference_sets
        required = required_reference_sets()
    need = set(required)
    if (wh.get("entry") != ENTRY_ID or wh.get("inputs_sha256") != digest
            or wh.get("originals_checked") != len(inp.originals) or not need <= set(wh.get("reference_sets") or [])
            or not set(wh.get("hit") or []) | set(wh.get("unreadable") or []) <= set(inp.originals)):
        raise SystemExit(f"{wpath}: whole-image result of other inputs or without every required reference set; "
                         "run whole-image again")
    untraced = list(tr["untraced"])
    if len(untraced) > max_untraced_frac * len(inp.crops):
        raise SystemExit(f"{len(untraced)} of {len(inp.crops)} crops are untraced (> {max_untraced_frac:.0%}): the "
                         "tracing failed systematically (check the crop sizes and readme.docx); the training_hold stays "
                         "and the user is asked")
    by_set = {s: {variant_of(n)[0] for n in d["matched"]} for s, d in results.items()}
    matched_cm = set().union(*by_set.values())
    matched_whole, unreadable = set(wh["hit"]), set(wh["unreadable"])
    matched = matched_cm | matched_whole | unreadable
    base = matched | set(sparse)

    def with_twins(ns: set, groups: dict[str, str] = group_of) -> set:
        members = defaultdict(set)
        for n, g in groups.items():
            members[g].add(n)
        return set().union(*(members[groups[n]] for n in ns)) if ns else set()
    dropped = with_twins(base)
    dropped_official = with_twins(base, official_of)
    with_original = sorted((c for c, t in tr["crops"].items() if set(t["originals"]) & dropped), key=name_key)
    ids = sorted(set(with_original) | set(untraced), key=name_key)
    pat = re.compile(TRAINING_EXCLUDE_PATTERN)
    if any(pat.fullmatch(i) is None for i in ids):
        raise SystemExit("a crop id does not fit the training_exclude pattern")
    gone = set(ids)
    counts = {"crops": len(inp.crops), "originals": len(inp.originals),
              "originals_matched_crop_match": {s: len(v) for s, v in by_set.items()},
              "originals_matched_crop_match_turned_or_mirrored_only": len({
                  variant_of(n)[0] for d in results.values() for n in d["matched"]}
                  - {variant_of(n)[0] for d in results.values() for n in d["matched"] if variant_of(n)[1] == 0}),
              "originals_matched_whole_image": len(matched_whole), "originals_unreadable_whole_image": len(unreadable),
              "originals_sparse": len(sparse), "originals_dropped_as_twins": len(dropped - base),
              "twin_pairs_added_by_scan": len(scan_pairs), "twin_pairs_added_by_fits": len(fit_pairs),
              "twin_pairs_added_by_ms_scan": len(ms_pairs),
              "originals_dropped_through_the_supplements": len(dropped - dropped_official),
              "originals_dropped_matched_with_twins": len(with_twins(matched)), "originals_dropped": len(dropped),
              "crops_dropped_with_their_original": len(with_original), "crops_untraced": len(untraced),
              "crops_dropped": len(ids), "crops_kept": len(inp.crops) - len(ids),
              "crops_kept_by_folder": dict(sorted(Counter(t["folder"] for c, t in tr["crops"].items()
                                                          if c not in gone).items()))}
    doc = {"entry": ENTRY_ID, "version": CHECK_VERSION, "ids": ids, "pattern": TRAINING_EXCLUDE_PATTERN,
           "originals": sorted(dropped, key=name_key), "counts": counts, "cutoff": cm.MIN_INLIERS,
           "query_sha256": query_sha, "query_dihedral_sha256": qd_sha, "trace_sha256": sha256_file(tpath),
           "twins_sha256": twins_sha, "twin_scan_sha256": scan_sha, "twin_fits_sha256": sha256_file(fpath),
           "twin_scan_ms_sha256": sha256_file(mspath), "whole_image_sha256": sha256_file(wpath),
           "inputs_sha256": digest, "date": dt.date.today().isoformat(),
           "source": "data_engine/decontam/dmid_esd_crop_check.py apply (version 3: trace with layer C, query, the "
                     "dihedral query, twins, the scale-1 twin scan, calibrate with dihedral copies, the matcher-fit "
                     "twin proposals, the multi-scale dihedral twin scan, the builder's crop-match mode on gmai_val and "
                     "gmai_test (every original in its 8 dihedral variants), whole-image check against every "
                     "reference set; twin groups (official pairs and the three supplements) dropped together, sparse "
                     "originals dropped)"}
    _write_json(drop_list, doc)
    rep = {"entry": ENTRY_ID, "date": doc["date"], "drop_list": str(drop_list),
           "drop_list_sha256": sha256_file(drop_list),
           "counts": counts, "trace": tr["counts"], "trace_id_group_check": group_check, "twins": tw["counts"],
           "twin_scan": sc["counts"], "twin_fits": fd["counts"], "twin_scan_ms": md["counts"],
           "crop_match": {s: {k: d[k] for k in ("images", "files", "unreadable", "unprocessable", "over_pillow_limit")}
                          for s, d in results.items()},
           "whole_image": {"reference_sets": len(wh["reference_sets"]), "reference_rows": wh["reference_rows"],
                           **wh["counts"]},
           "calibration": {"holds": cal["holds"], "references": cal["references"], "log": str(calibration)},
           "cutoff": cm.MIN_INLIERS, "query_sha256": query_sha, "inputs_sha256": digest}
    _write_json(report, rep)
    return doc


def registry_block(doc: dict) -> str:
    """The training_exclude block for data_engine/registry/datasets/dmid_esd_object_class.yaml (added by a person, with
    the hold lifted only after it)."""
    c = doc["counts"]
    return ("training_exclude:                    # data_engine.build_shards.apply_exclusions; ids written by "
            "data_engine/decontam/dmid_esd_crop_check.py apply\n"
            f"  ids_file: {DROP_LIST.name}\n"
            f"  pattern: '{TRAINING_EXCLUDE_PATTERN}'\n"
            f"  since: \"{doc['date']}\"\n"
            "  reason: \"docs/compliance.md section 4 (DMID-ESD line of 2026-12-06, user approval; license.needs_human "
            f"(7)): {c['crops_dropped']} of {c['crops']} crops dropped: {c['crops_dropped_with_their_original']} "
            f"crops of {c['originals_dropped']} originals (those that matched the crop-tolerant check against gmai_val "
            "and gmai_test in any quarter-turned or mirrored variant, or the whole-image check against every "
            f"reference set, the {c['originals_sparse']} sparse originals the matcher cannot verify, and "
            f"{c['originals_dropped_as_twins']} more that share content with them, found by the matcher's proposals, "
            "by the pixel test at the matcher's fits in the calibrations, by an exhaustive pixel scan of every pair at "
            "scale 1 or by a multi-scale scan of every pair at ratios 0.25 to 4, each in 8 dihedral variants), and "
            f"{c['crops_untraced']} crops that could not be traced to an original.\"\n")


def write_registry_block(doc: dict, path: Path = ENTRY_YAML, drop_list: Path = DROP_LIST) -> dict:
    """Insert registry_block(doc) into the entry's YAML right before its top-level training_hold block, as text (comments
    and formatting stay). Refuses when the entry has a training_exclude already, has no single top-level training_hold,
    when the drop list on disk is not this doc, or when the parsed YAML would change in anything but the new key (the
    licence block included). The training_hold itself stays: a person lifts it."""
    if not Path(drop_list).exists() or json.loads(Path(drop_list).read_text()) != doc:
        raise SystemExit(f"{drop_list}: not the drop list of this apply run; run apply first")
    text = Path(path).read_text()
    before = yaml.safe_load(text)
    if "training_exclude" in before:
        raise SystemExit(f"{path}: has a training_exclude already; edit it by hand")
    lines = text.splitlines(keepends=True)
    at = [i for i, ln in enumerate(lines) if ln.startswith("training_hold:")]
    if len(at) != 1:
        raise SystemExit(f"{path}: no single top-level training_hold block to insert the training_exclude before")
    new = "".join(lines[:at[0]]) + registry_block(doc) + "".join(lines[at[0]:])
    after = yaml.safe_load(new)
    te = after.pop("training_exclude", None)
    if (after != before or not te or te.get("ids_file") != DROP_LIST.name
            or te.get("pattern") != TRAINING_EXCLUDE_PATTERN):
        raise SystemExit(f"{path}: the insertion would change more than training_exclude; edit it by hand")
    tmp = Path(path).with_name(Path(path).name + f".{os.getpid()}.tmp")
    tmp.write_text(new)
    os.replace(tmp, path)
    return te


# ---- plan -----------------------------------------------------------------------------------------------------------
def plan(raw: Path = RAW, state_dir: Path = STATE_DIR, calibration: Path = CALIBRATION_LOG,
         drop_list: Path = DROP_LIST, ledger: dict | None = None) -> dict:
    """Dry run (no image read, nothing written): the gate, what is on disk, each step's output and the next step."""
    try:
        gate(ledger)
        blocked = None
    except ComplianceError as e:
        blocked = str(e)
    root = Path(raw) / "DMID-ESD"
    on_disk = {d: (sum(1 for _ in (root / d).rglob("*.png")) if (root / d).is_dir() else 0)
               for d in (ORIGINALS_DIR, SUB_DIR)}
    out = {"trace": (state_dir / TRACE).exists(), "query": (state_dir / QUERY).exists(),
           "query_dihedral": (state_dir / QUERY_D).exists(), "twins": (state_dir / TWINS).exists(),
           "twin_scan": (state_dir / SCAN).exists(), "calibration": Path(calibration).exists(),
           "twin_fits": (state_dir / FITS).exists(), "twin_scan_ms": (state_dir / SCAN_MS).exists(),
           "approval": not approval_problems(),
           **{f"crop_match_{s}": (state_dir / RESULT.format(s)).exists() for s in REQUIRED_SETS},
           "whole_image": (state_dir / WHOLE).exists(), "drop_list": Path(drop_list).exists()}
    holds = None
    if out["calibration"]:
        holds = json.loads(Path(calibration).read_text()).get("holds")
    mod = "uv run python -m data_engine.decontam.dmid_esd_crop_check"
    steps = [f"uv run python -m data_engine.download {ENTRY_ID}", "read DMID-ESD/readme.docx (masks, label files)",
             f"{mod} trace", f"{mod} query", f"{mod} query-dihedral", f"{mod} twins", f"{mod} twin-scan",
             f"{mod} calibrate", f"{mod} twin-fits", f"{mod} twin-scan-ms",
             f"the user's approval of version {CHECK_VERSION}: a person writes {_shown(APPROVAL_RECORD)} "
             f"({mod} approval-template prints one to fill in)",
             f"{mod} crop-match", f"{mod} whole-image", f"{mod} apply",
             "add the printed training_exclude block to the registry entry",
             f"uv run python -m data_engine.build_shards --datasets {ENTRY_ID} (standard dedup of the crops), after a "
             "person lifts the training_hold"]
    order = [("trace", 2), ("query", 3), ("query_dihedral", 4), ("twins", 5), ("twin_scan", 6), ("calibration", 7)]
    if blocked:
        nxt = (f"REFUSED until a person stamps {ENTRY_ID} (tools/stamp_ledger_rows.py --batch {STAMP_BATCH} --write); "
               "every step that reads data refuses before reading anything")
    elif not on_disk[ORIGINALS_DIR]:
        nxt = steps[0]
    elif any(not out[k] for k, _ in order):
        nxt = steps[next(i for k, i in order if not out[k])]
    elif holds is not True:
        nxt = "the cutoff does not hold on DMID-ESD's fields: the training_hold stays and the user is asked"
    elif not out["twin_fits"]:
        nxt = steps[8]
    elif not out["twin_scan_ms"]:
        nxt = steps[9]
    elif not out["approval"]:
        nxt = steps[10]
    elif not all(out[f"crop_match_{s}"] for s in REQUIRED_SETS):
        nxt = steps[11]
    elif not out["whole_image"]:
        nxt = steps[12]
    elif not out["drop_list"]:
        nxt = steps[13]
    else:
        nxt = steps[14]
    return {"entry": ENTRY_ID, "version": CHECK_VERSION, "blocked": bool(blocked), "gate": blocked or "approved",
            "raw": str(raw), "png_on_disk": on_disk, "state_dir": str(state_dir), "outputs": out,
            "calibration_holds": holds, "required_sets": list(REQUIRED_SETS), "drop_list": str(drop_list),
            "next": nxt, "steps": steps}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["plan", "trace", "query", "query-dihedral", "twins", "twin-scan", "calibrate",
                                    "twin-fits", "twin-scan-ms", "rotation-probe", "approval-template", "crop-match",
                                    "whole-image", "apply"])
    ap.add_argument("--workers", type=int, default=None, help=f"processes (default {WORKERS}, at most {MAX_WORKERS}; "
                                                               f"crop-match at most {CROP_MATCH_WORKERS})")
    ap.add_argument("--sample", type=int, default=None, help="calibrate: originals used (default all)")
    ap.add_argument("--max-untraced-frac", type=float, default=MAX_UNTRACED_FRAC,
                    help="apply: refuse above this fraction of untraced crops (a person's decision to raise it)")
    ap.add_argument("--write-registry", action="store_true",
                    help="apply: also insert the training_exclude block into the registry entry (text insertion, "
                         "checked; the training_hold stays for a person to lift)")
    a = ap.parse_args(argv)
    cap = CROP_MATCH_WORKERS if a.cmd == "crop-match" else MAX_WORKERS
    workers = (CROP_MATCH_WORKERS if a.cmd == "crop-match" else WORKERS) if a.workers is None else a.workers
    if workers > cap:
        raise SystemExit(f"--workers {workers}: at most {cap} (shared node)")
    progress = lambda s: print(s, flush=True)                                        # noqa: E731
    try:
        if a.cmd == "plan":
            print(json.dumps(plan(), indent=1))
        elif a.cmd == "trace":
            doc = trace(workers=workers)
            print(json.dumps({"counts": doc["counts"], "layer_c": doc["layer_c"]}, indent=1))
        elif a.cmd == "query":
            print(json.dumps(query(workers=workers)))
        elif a.cmd == "query-dihedral":
            print(json.dumps(query_dihedral(workers=workers)))
        elif a.cmd == "twins":
            doc = twins(workers=workers)
            print(json.dumps({k: doc[k] for k in ("ncc_cutoff", "tile_cutoff", "null", "proposals", "proposal_pairs",
                                                  "counts", "seconds")}, indent=1))
        elif a.cmd == "calibrate":
            doc = calibrate(workers=workers, sample=a.sample)
            print(json.dumps({k: doc[k] for k in ("originals_used", "references", "references_dihedral", "holds",
                                                  "reasons", "seconds")}))
        elif a.cmd == "twin-scan":
            doc = twin_scan(workers=workers, progress=progress)
            pc = {k: v for k, v in doc["positive_controls"].items() if k != "pairs"}
            print(json.dumps({"pairs_scanned": doc["pairs_scanned"], "tail": doc["tail"], "positive_controls": pc,
                              "added": doc["added"], "counts": doc["counts"], "seconds": doc["seconds"]}, indent=1))
        elif a.cmd == "twin-fits":
            doc = twin_fits(workers=workers)
            print(json.dumps({k: doc[k] for k in ("counts", "decoys", "added_pairs", "seconds")}, indent=1))
        elif a.cmd == "twin-scan-ms":
            doc = twin_scan_ms(workers=workers, progress=progress)
            pc = {k: v for k, v in doc["positive_controls"].items() if k != "pairs"}
            print(json.dumps({"pairs_scanned": doc["pairs_scanned"], "bar": doc["tail"]["bar"],
                              "pooled": doc["tail"]["pooled_score_hist"], "positive_controls": pc,
                              "added_pairs": doc["added_pairs"], "counts": doc["counts"], "seconds": doc["seconds"]},
                             indent=1))
        elif a.cmd == "rotation-probe":
            doc = rotation_probe(workers=workers)
            print(json.dumps({k: doc[k] for k in ("angles", "seconds")}, indent=1))
        elif a.cmd == "approval-template":
            print(json.dumps(approval_template(), indent=1))
            print(f"(fill in approved_by and approved_date, set each ruling to true after reading rulings_text, and "
                  f"save as {_shown(APPROVAL_RECORD)} in the checkout whose code it names: a person's decision, never an "
                  "agent's)", file=sys.stderr)
        elif a.cmd == "crop-match":
            print(json.dumps(crop_match(workers=workers), indent=1))
        elif a.cmd == "whole-image":
            doc = whole_image(workers=workers)
            print(json.dumps({k: doc[k] for k in ("originals_checked", "counts", "reference_rows")}))
        else:
            doc = apply(max_untraced_frac=a.max_untraced_frac)
            print(json.dumps(doc["counts"], indent=1))
            print(registry_block(doc))
            if a.write_registry:
                write_registry_block(doc)
                print(f"training_exclude inserted into {ENTRY_YAML.relative_to(REPO)} (the training_hold stays)")
    except ComplianceError as e:                          # reported and the run stops (exit 2); never ignored
        print(f"refused: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
