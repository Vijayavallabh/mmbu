"""Stage the reference set ram_test (docs/compliance.md section 4, user approval 2026-11-28) without registering it, and
match the two RAM releases crop-tolerantly while the reference images are on disk.

  uv run python -m data_engine.decontam.stage_ram_test calibrate  # both searches on TRAINING images only
  uv run python -m data_engine.decontam.stage_ram_test build      # received images -> STAGING/ram_test.{npz,json}
  uv run python -m data_engine.decontam.stage_ram_test check      # the staged npz (+ a re-hash while images exist)
  uv run python -m data_engine.decontam.stage_ram_test crop       # the val/test crop match -> CROP_LOG, DROP_LIST
  uv run python -m data_engine.decontam.stage_ram_test rederive --why <text>   # DROP_LIST's groups on today's caches
  uv run python -m data_engine.decontam.stage_ram_test views      # check images of the pairs around each cutoff
  uv run python -m data_engine.decontam.stage_ram_test overlap    # RAM and hand / wrist caches vs the staged set
  uv run python -m data_engine.decontam.stage_ram_test sample     # a sample of every compact cache vs the staged set
  uv run python -m data_engine.decontam.stage_ram_test entry      # print the TEST_SPLIT_SETS entry
  (--workers: processes; --threads: coarse-search threads; --views: pairs drawn on each side of each cutoff)

The images come from data_engine.fetch_lists.ram_test_reference (REF_DIR, member list MEMBERS): the official validation and
test images of RAM-W600 (BoneSegmentation/images and JointLocationDetection/images, by identifier) and RAM-H1200-v1
(Segmentation/{val,test}). One reference set for both releases (the approved name ram_test; reference groups 'RAM-W600'
and 'RAM-H1200-v1'); the TEST_SPLIT_SETS spec names ram_w600_wrist_bones as its registry id (the 'images' kind uses the
id only in its error message). build / check / sample / entry are the shared steps of data_engine/decontam/staging.py
(every reference variant with the dihedral rows; opaque ids keyed by the image's path below REF_DIR); install
STAGING/ram_test.npz into reference_hashes/ first, then the entry.

How the releases store one radiograph (identity-linked TRAINING pairs, calibrate): RAM-W600 keeps a wrist crop (600 x 600;
650 x 650 or 720 x 720 for some patients) of the original radiograph at its native 0.15 mm/pixel; RAM-H1200 keeps each
hand of the radiograph whole, resampled to about 0.175 mm/pixel (1670 -> 1431 rows), left hands mirrored. So a RAM-W600
image lies inside its RAM-H1200 image at scale 0.15 / 0.175 = 0.857, mirrored for a left hand (all 262 linked pairs):
neither identical files nor re-encodes at one framing, and whole-image hashes cannot link them. RAM-W600 also stores
some radiographs twice, under two patient identifiers, as crops shifted by up to 69 px.

The crop-tolerant search (match): 1. coarse: zero-normalised cross-correlation (ZNCC) of high-pass images (image minus a
Gaussian blur) at COARSE_F of the searched image's resolution, the template resized by COARSE_F x scale for each of
COARSE_SCALES, both left-right orientations, every position (FFT; the searched image zero-padded by PAD_FRAC of the
template); 2. fine: pairs with a coarse score >= COARSE_MIN or among the TOP_K of a template image are re-matched at full
resolution around the coarse peak (FINE_SCALES, +-FINE_PAD px). A match needs the fine high-pass ZNCC >= CUTOFF and the
raw ZNCC at that position >= RAW_MIN (is_match). The high-pass filter removes the anatomy every wrist shares (raw ZNCC of
different patients' wrists reaches 0.98), leaving the texture of the one radiograph; the raw condition rejects a fine
periodic pattern of the SARC radiographs that correlates in high-pass only.

crop, with every reference image on disk:
  A  every RAM-W600 training whole image (every file of the training snapshot, so radiographs the adapters skip today are
     covered) inside every RAM-H1200 validation / test radiograph;
  B  every internal RAM-W600 validation / test image inside every RAM-H1200 training radiograph;
  C  every internal RAM-W600 validation / test image (its central INNER_FRAC part; same scale, shift-tolerant) inside every
     RAM-W600 training whole image (W_CUTOFF, W_RAW_MIN).
The EXT_* (external-centre: USC Digital Hand Atlas, BTXRD, FracAtlas) RAM-W600 images are not searched in A-C (RAM-H1200
holds internal-centre images only); they are in the hash set. A match drops the training radiograph's whole patient group
(group_of: RAM-W600 the PatientID prefix, RAM-H1200 centre + patient) from every entry of its release; crop records (joint
crops, whole-image erosion records) belong to their parent radiograph. crop writes CROP_LOG (counts) and the committed
DROP_LIST (per entry the groups, record relpaths and counts; the group ids and per-release patterns in the form of
build_shards' training_exclude): training-side identifiers only, counts only (docs/compliance.md section 4: hit statistics
are logged only as counts and never steer data weighting); --views draws pairs around each cutoff into REF_DIR/_views,
which is deleted with the images. rederive applies DROP_LIST's groups to today's caches again after an adapter change adds
or removes records (cache side only, drop_groups; crop's radiograph-level counts stay under crop_run_counts).

calibrate (TRAINING images only, no test material): A's search on every RAM-W600 training image x every RAM-H1200 training
radiograph, classified by identity (identity_links, IDENTITY_OFFSETS: identity columns of the two Metadata.xlsx files,
training identifiers only), and C's search on RAM-W600 training x training of other identifiers; CALIBRATION_LOG and the
constants' comments. overlap applies build_shards' rule (staging.score) to the RAM caches and the other hand / wrist /
limb X-ray caches against the staged hash set.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from data_engine.decontam import build_reference_hashes as B
from data_engine.decontam import staging as G
from data_engine.decontam.index import RefIndex, candidate_depad_rule, set_rule
from data_engine.fetch_lists import ram_test_reference as F
from data_engine.fetch_lists import reference_only as R
from data_engine.guard import assert_not_quarantined

SET_NAME = F.SET_NAME
SPEC = ("images", F.ENTRY, str(F.REF_DIR), F.IMAGE_GLOB)
ENTRY_CODE = '''    # RAM-W600 and RAM-H1200-v1 official validation and test images (docs/compliance.md section 4, user approval
    # 2026-11-28): RAM-W600 BoneSegmentation images of the segmentation validation / test identifiers (69 + 124, 38 of
    # them EXT_* external-centre images) and JointLocationDetection images of the erosion validation / test identifiers
    # (81 + 160); RAM-H1200-v1 Segmentation/{val,test} hand radiographs (140 + 267). Images only (no mask, score file or
    # joint crop), fetched read-only at the pinned revisions (98af1c15 / 4fd528bb) from the gated Hugging Face
    # repositories into this reference-only folder by `uv run python -m data_engine.fetch_lists.ram_test_reference`,
    # hashed, then deleted by hand (`... --confirm-deleted` checks it); one set of 841 images keyed by <release>/<repo
    # path>. The releases store a shared radiograph at different framings (RAM-W600 a wrist crop at the native 0.15
    # mm/pixel, RAM-H1200 the whole hand at ~0.175 mm/pixel, left hands mirrored), which whole-image hashes cannot link,
    # and RAM-W600 stores some radiographs under two patient identifiers as shifted crops: while the images were on disk,
    # data_engine/decontam/stage_ram_test.py matched them crop-tolerantly (2026-11-28; counts only) and wrote the drop
    # list data_engine/registry/ram_test_drop.json: 66 RAM-W600 and 32 RAM-H1200 patient groups, i.e. 127 of 261
    # ram_w600_wrist_bones, 1,400 of 3,136 ram_w600_erosion_score, 182 of 793 ram_h1200_hand_bones, 3,094 of 13,481
    # ram_h1200_erosion_score and 2,912 of 12,688 ram_h1200_jsn_score records. This set's standard rule also drops 3
    # RAM-W600 and 22 RAM-H1200 groups that the list does not hold (30 RAM-H1200 test radiographs are byte copies of
    # RAM-H1200 training radiographs filed under other patient numbers); no hit outside the RAM caches (fracatlas,
    # grazpedwri_dx, rsna_bone_age_2017, a 40-record sample of every compact cache). Installed 2026-11-28 (npz sha256
    # 7aa3a51a...). The RAM entries enter training only after the drop list is applied and the dedup against this set.
    "ram_test": ("images", "ram_w600_wrist_bones", "/home/prachh/work/mmbu/raw/ram_reference/_reference_only/ram_test",
                 "*/*/*/*.bmp"),
'''
STAGING = G.STAGING
OVERLAP_LOG = Path("/home/prachh/work/mmbu/logs/ram_test_overlap.json")
CROP_LOG = Path("/home/prachh/work/mmbu/logs/ram_test_crop_match.json")
CALIBRATION_LOG = Path("/home/prachh/work/mmbu/logs/ram_test_crop_calibration.json")
DROP_LIST = Path(__file__).resolve().parents[1] / "registry" / "ram_test_drop.json"
# per release, a regex whose single group, found in a record's group / relpath / image_source, is the record's patient
# group (the form of a registry training_exclude pattern, data_engine.build_shards.apply_exclusions)
TRAINING_EXCLUDE_PATTERNS = {"RAM-W600": r"(?<![0-9A-Za-z_])(\d{4})_\d{4}_[LR]",
                             "RAM-H1200-v1": r"JP_([A-Z0-9]+_P\d{4})_\d{8}_\d{4}_[LR]"}
WORKERS = 4                              # shared node: at most 4 processes / FFT threads
RAW = Path("/home/prachh/work/mmbu/raw")
W_SNAP = RAW / "ram_w600" / "_hf" / "TokyoTechMagicYang__RAM-W600"
H_SNAP = RAW / "ram_h1200" / "_hf" / "TokyoTechMagicYang__RAM-H1200-v1"
W_ENTRIES = F.RELEASES["RAM-W600"]["entries"]
H_ENTRIES = F.RELEASES["RAM-H1200-v1"]["entries"]
W_FOLDERS = ("BoneSegmentation/images", "JointLocationDetection/images")
W_ID = re.compile(r"(?:EXT_)?\d{4}_\d{4}_[LR]")
H_ID = re.compile(r"JP_(?P<centre>[A-Z0-9]+)_P(?P<patient>\d{4})_(?P<date>\d{8})_\d{4}_(?P<side>[LR])")
OTHER_BODY_PARTS = ("hand", "wrist", "appendicular skeleton")
# crop matcher (calibrated on training pairs, see calibrate): RAM-W600 0.15 mm/pixel crops inside RAM-H1200 ~0.175 mm/pixel
SCALE = 0.15 / 0.175
COARSE_F = 0.25
COARSE_SIGMA = 1.0
COARSE_SCALES = (0.84, round(SCALE, 4), 0.875)
COARSE_MIN = 0.25
TOP_K = 5
PAD_FRAC = 0.10
FINE_SIGMA = 3.0
FINE_PAD = 12
FINE_SCALES = (-0.01, -0.005, 0.0, 0.005, 0.01)       # offsets around the coarse scale
# A match needs both scores (calibrated 2026-11-28 on training images only, CALIBRATION_LOG; every RAM-W600 training
# whole image x every RAM-H1200 training radiograph, 573,339 pairs, 22,313 refined): the fine high-pass ZNCC (the
# radiograph's own texture) >= CUTOFF and the raw ZNCC at that position >= RAW_MIN. The 262 identity-linked copies (193
# links) all match (high-pass >= 0.577, raw >= 0.900); of 8,710 refined pairs of different patients (identity offset
# blocks) none does: the best reaches high-pass 0.315 at raw >= 0.8, and RAM-H1200 SARC radiographs reach high-pass
# 0.63 through a fine periodic pattern, always at raw < 0.5. A patient's other studies can match (10 of 547 pairs,
# high-pass 0.47-0.59, raw >= 0.94): their patient group goes, as whole groups do anyway.
CUTOFF = 0.45
RAW_MIN = 0.80
# RAM-W600-internal same-scale search (one radiograph stored under two RAM-W600 identifiers, shifted): the central
# INNER_FRAC part of the validation / test image is searched inside every training whole image (shifts up to
# (1 - INNER_FRAC) / 2 of the side). Calibrated on training images only (521,668 pairs, 12,104 refined): the 56 copies
# (52 file pairs across patient identifiers, 4 within one; same pixels, crops shifted by up to 69 px) score high-pass
# >= 0.987 and raw >= 0.9999; one patient's other studies <= 0.574; different patients <= 0.417.
INNER_FRAC = 0.6
W_CUTOFF = 0.75
W_RAW_MIN = 0.90
CHUNK = 96


def is_match(v: tuple, cutoff: float = CUTOFF, raw_min: float = RAW_MIN) -> bool:
    """A refined pair (fine high-pass ZNCC, raw ZNCC, ...) is a match when both scores reach the rule's cutoffs."""
    return v[0] >= cutoff and v[1] >= raw_min
# RAM agent (branch worktree-wf_fb5cf6db-93c-1, c764fa3): RAM-H1200 patient = RAM-W600 patient + offset, per centre block of
# RAM-W600 patient numbers (identity columns only); used by calibrate to name the identity-linked training pairs
IDENTITY_OFFSETS = (("HMCRD", 123, 149, 44), ("HMCRD", 344, 390, -343), ("SCGH", 290, 337, -286))


# ---- the hash set ----------------------------------------------------------------------------------------------------
def selection(members: Path = F.MEMBERS) -> dict[str, dict[str, dict]]:
    return F.load_selection(members)


def expected_ids(sel: dict | None = None) -> dict[str, str]:
    """{opaque id: release} of the selected images: hash_files keys an image by its path below REF_DIR."""
    sel = selection() if sel is None else sel
    return {B._opaque(SET_NAME, n): n.split("/", 1)[0] for n in F.member_names(sel)}


def check_npz(npz: Path, sel: dict | None = None) -> dict:
    """Hash-only checks of a staged ram_test npz (staging.check_npz): exactly the expected ids with every reference
    variant; per_release counts. Raises ValueError on the first failure."""
    return G.check_npz(npz, SET_NAME, expected_ids(sel), label="release")


def rehash_check(npz: Path, ref_dir: Path = F.REF_DIR, sel: dict | None = None, workers: int = 1) -> dict:
    sel = selection() if sel is None else sel
    return G.rehash_check(npz, SET_NAME, ref_dir, F.images_on_disk(ref_dir), F.member_names(sel), workers=workers)


def build(out_dir: Path = STAGING, workers: int = WORKERS) -> dict:
    sel = selection()
    members = json.loads(F.MEMBERS.read_text())
    return G.build(SET_NAME, SPEC, expected_ids(sel), out_dir, workers, label="release",
                   extra={"registry": list(F.ENTRIES), "releases": members["releases"], "counts": members["counts"],
                          "names_sha256": members["names_sha256"]}, entry_code=ENTRY_CODE)


# ---- training records of the RAM entries -------------------------------------------------------------------------------
def parent_id(relpath: str) -> str | None:
    """The radiograph identifier a RAM record belongs to (whole image or joint crop), from its relpath."""
    for part in relpath.split("/"):
        stem = part.rsplit(".", 1)[0]
        if W_ID.fullmatch(stem) or H_ID.fullmatch(stem):
            return stem
    return None


def entry_records(eids) -> dict[str, list[dict]]:
    """{entry: records} from the compact caches (staging.cache_split_records: records.jsonl when this checkout lacks the
    entry), each with its parent radiograph id."""
    out = {}
    for eid in eids:
        recs, how = G.cache_split_records(eid)
        if recs is None:
            raise SystemExit(f"{eid}: no compact cache ({how})")
        for r in recs:
            r["parent"] = parent_id(r.get("relpath") or "")
            if r["parent"] is None:
                raise SystemExit(f"{eid}: no radiograph id in {r.get('relpath')!r}")
        out[eid] = recs
    return out


def w600_training_files(recs: dict[str, list[dict]] | None = None, snap: Path | None = None) -> dict[str, str]:
    """{'<folder>/<id>.bmp': id} of every RAM-W600 whole image of the training snapshot (BoneSegmentation/images and
    JointLocationDetection/images; the allow list fetched training identifiers only), so radiographs the adapters skip
    are matched too (the TUOMC hands were skipped until the 2026-11-28 reversal). recs: every RAM-W600 record's parent
    must be among them."""
    snap = W_SNAP if snap is None else snap
    out = {f"{folder}/{p.name}": p.stem for folder in W_FOLDERS for p in sorted((snap / folder).glob("*.bmp"))}
    bad = sorted(f for f, i in out.items() if not W_ID.fullmatch(i) or i.startswith("EXT_"))
    if bad:
        raise SystemExit(f"{len(bad)} unexpected RAM-W600 training files, e.g. {bad[:2]}")
    missing = sorted({r["parent"] for eid in W_ENTRIES for r in (recs or {}).get(eid, [])} - set(out.values()))
    if missing:
        raise SystemExit(f"{len(missing)} RAM-W600 record parents without a whole image in {snap}, e.g. {missing[:2]}")
    return out


def h1200_training_files(recs: dict[str, list[dict]] | None = None, snap: Path | None = None) -> dict[str, str]:
    """{'Segmentation/train/<id>.bmp': id} of every RAM-H1200 training radiograph of the training snapshot. recs: every
    RAM-H1200 record's parent must be among them."""
    snap = H_SNAP if snap is None else snap
    out = {f"Segmentation/train/{p.name}": p.stem for p in sorted((snap / "Segmentation" / "train").glob("*.bmp"))}
    bad = sorted(f for f, i in out.items() if not H_ID.fullmatch(i))
    if bad:
        raise SystemExit(f"{len(bad)} unexpected RAM-H1200 training files, e.g. {bad[:2]}")
    missing = sorted({r["parent"] for eid in H_ENTRIES for r in (recs or {}).get(eid, [])} - set(out.values()))
    if missing:
        raise SystemExit(f"{len(missing)} RAM-H1200 record parents without a radiograph in {snap}, e.g. {missing[:2]}")
    return out


# ---- crop matcher -----------------------------------------------------------------------------------------------------
def load_grey(path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("L"), dtype=np.float32)


def resize(a: np.ndarray, f: float) -> np.ndarray:
    h, w = a.shape
    return np.asarray(Image.fromarray(a).resize((max(1, round(w * f)), max(1, round(h * f))), Image.BILINEAR),
                      dtype=np.float32)


def highpass(a: np.ndarray, sigma: float) -> np.ndarray:
    from scipy import ndimage
    return (a - ndimage.gaussian_filter(a, sigma)).astype(np.float32)


def template(w_img: np.ndarray, flip: bool, scale: float, f: float, sigma: float) -> np.ndarray:
    """The zero-mean, unit-norm high-pass template of a RAM-W600 image at H1200 working resolution f."""
    t = np.ascontiguousarray(w_img[:, ::-1]) if flip else w_img
    t = highpass(resize(t, f * scale), sigma)
    t = t - t.mean()
    return (t / max(float(np.sqrt((t.astype(np.float64) ** 2).sum())), 1e-6)).astype(np.float32)


def _box(c: np.ndarray, h: int, w: int) -> np.ndarray:
    return c[h:, w:] - c[:-h, w:] - c[h:, :-w] + c[:-h, :-w]


def local_norm(img: np.ndarray, h: int, w: int) -> np.ndarray:
    """sqrt of the zero-mean energy of every h x w window of img (valid positions), from integral images."""
    a = img.astype(np.float64)
    c1 = np.pad(a, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    c2 = np.pad(a * a, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    s1, s2 = _box(c1, h, w), _box(c2, h, w)
    return np.sqrt(np.maximum(s2 - s1 * s1 / (h * w), 1e-6)).astype(np.float32)


def zncc_map(img: np.ndarray, tpl: np.ndarray) -> np.ndarray:
    """ZNCC of a zero-mean unit-norm template at every valid position of img (FFT)."""
    import scipy.fft as sfft
    H, W = img.shape
    h, w = tpl.shape
    corr = sfft.irfft2(sfft.rfft2(img) * np.conj(sfft.rfft2(tpl, s=img.shape)), s=img.shape)[:H - h + 1, :W - w + 1]
    return corr / local_norm(img, h, w)


class CoarseImages:
    """The RAM-H1200 images at COARSE_F, high-passed and zero-padded by PAD_FRAC of the largest template, grouped by canvas
    size, with their FFTs; local norms are computed per template size (norm) and kept for one size at a time."""

    def __init__(self, paths: list[Path], f: float = COARSE_F, sigma: float = COARSE_SIGMA, tpl_side: int = 0):
        import scipy.fft as sfft
        self.f, self.pad = f, int(round(PAD_FRAC * tpl_side))
        self.imgs = [np.pad(highpass(resize(load_grey(p), f), sigma), self.pad) for p in paths]
        self.canvas: dict[tuple[int, int], list[int]] = {}          # canvas shape -> image indices
        for k, (h, w) in enumerate(im.shape for im in self.imgs):
            self.canvas.setdefault((int(np.ceil(h / 32) * 32), int(np.ceil(w / 32) * 32)), []).append(k)
        self.fft = {}
        for cv, ks in self.canvas.items():
            stack = np.zeros((len(ks), *cv), np.float32)
            for j, k in enumerate(ks):
                stack[j, :self.imgs[k].shape[0], :self.imgs[k].shape[1]] = self.imgs[k]
            self.fft[cv] = sfft.rfft2(stack, workers=WORKERS)
        self._norm: dict[int, np.ndarray] = {}
        self._size: tuple[int, int] | None = None
        self._lock = threading.Lock()

    def norm(self, k: int, h: int, w: int) -> np.ndarray:
        """local_norm of image k for an h x w template (cached for one template size at a time; thread-safe)."""
        with self._lock:
            if self._size != (h, w):
                self._norm, self._size = {}, (h, w)
            got = self._norm.get(k)
        if got is None:
            got = local_norm(self.imgs[k], h, w)
            with self._lock:
                if self._size == (h, w):
                    self._norm[k] = got
        return got


def _tpl_shape(shape: tuple[int, int], scale: float, f: float) -> tuple[int, int]:
    return max(1, round(shape[0] * f * scale)), max(1, round(shape[1] * f * scale))


def coarse(w_imgs: list[np.ndarray], h_imgs: CoarseImages, need: np.ndarray, scales=COARSE_SCALES,
           threads: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """best[i, k]: the best coarse high-pass ZNCC of RAM-W600 image i inside RAM-H1200 image k over scales, both
    orientations and every position (-1 where need[i, k] is False); arg[i, k] = (flip, scale index, y, x) of it, at
    COARSE_F, in the padded image. Templates are processed in chunks of one size; the RAM-H1200 images of a chunk are
    correlated in `threads` threads (numpy and scipy.fft release the GIL)."""
    import scipy.fft as sfft
    threads = WORKERS if threads is None else threads
    nw, nh = len(w_imgs), len(h_imgs.imgs)
    best = np.full((nw, nh), -1.0, np.float32)
    arg = np.zeros((nw, nh, 4), np.int32)
    variants = sorted(((i, flip, si) for i in range(nw) if need[i].any() for flip in (False, True)
                       for si in range(len(scales))),
                      key=lambda v: (_tpl_shape(w_imgs[v[0]].shape, scales[v[2]], h_imgs.f), v))
    by_size: dict[tuple[int, int], list] = defaultdict(list)
    for v in variants:
        by_size[_tpl_shape(w_imgs[v[0]].shape, scales[v[2]], h_imgs.f)].append(v)

    def one(job):
        """(k, rows of the chunk, argmax, max) of one RAM-H1200 image against the chunk's templates."""
        cv, j, tf, rows_i, h, w = job
        k = h_imgs.canvas[cv][j]
        H, W = h_imgs.imgs[k].shape
        sel = np.nonzero(need[rows_i, k])[0]
        if h > H or w > W or not len(sel):
            return k, sel[:0], None, None, W - w + 1
        corr = sfft.irfft2(h_imgs.fft[cv][j][None] * tf[sel], s=cv, workers=1)
        z = (corr[:, :H - h + 1, :W - w + 1] / h_imgs.norm(k, h, w)[None]).reshape(len(sel), -1)
        am = z.argmax(axis=1)
        return k, sel, am, z[np.arange(len(sel)), am], W - w + 1

    with ThreadPoolExecutor(max(1, threads)) as ex:
        for (h, w), vs in by_size.items():
            for c0 in range(0, len(vs), CHUNK):
                chunk = vs[c0:c0 + CHUNK]
                tpls = [template(w_imgs[i], flip, scales[si], h_imgs.f, COARSE_SIGMA) for i, flip, si in chunk]
                rows_i = np.array([i for i, _, _ in chunk])
                for cv, ks in h_imgs.canvas.items():
                    ks_need = [j for j, k in enumerate(ks) if need[rows_i, k].any()]
                    if not ks_need or h > cv[0] or w > cv[1]:        # the template cannot lie inside these images
                        continue
                    stack = np.zeros((len(chunk), *cv), np.float32)
                    for t, tpl in enumerate(tpls):
                        stack[t, :tpl.shape[0], :tpl.shape[1]] = tpl
                    tf = np.conj(sfft.rfft2(stack, workers=threads))
                    for k, sel, am, vals, ww in ex.map(one, [(cv, j, tf, rows_i, h, w) for j in ks_need]):
                        for r, t in enumerate(sel):
                            i, flip, si = chunk[t]
                            if vals[r] > best[i, k]:
                                best[i, k] = vals[r]
                                arg[i, k] = (int(flip), si, *divmod(int(am[r]), ww))
    return best, arg


def fine_pair(w_img: np.ndarray, hpi: np.ndarray, raw: np.ndarray, flip: bool, scale: float, y0: int, x0: int
              ) -> tuple[float, float, float, int, int, int, int]:
    """(fine high-pass ZNCC, raw ZNCC at that position, scale, y, x, h, w) of one RAM-W600 image inside one (padded,
    high-passed) RAM-H1200 image at full resolution, searched +-FINE_PAD px around (y0, x0) at the scales FINE_SCALES
    around scale; (y, x, h, w) is the matched box in the padded image."""
    best = (-1.0, -1.0, scale, y0, x0, 0, 0)
    t0 = np.ascontiguousarray(w_img[:, ::-1]) if flip else w_img
    for ds in FINE_SCALES:
        s = scale + ds
        tr = resize(t0, s)
        th = highpass(tr, FINE_SIGMA)
        th = th - th.mean()
        th /= max(float(np.sqrt((th.astype(np.float64) ** 2).sum())), 1e-6)
        h, w = th.shape
        ya, xa = max(0, y0 - FINE_PAD), max(0, x0 - FINE_PAD)
        yb, xb = min(hpi.shape[0], y0 + h + FINE_PAD), min(hpi.shape[1], x0 + w + FINE_PAD)
        win = hpi[ya:yb, xa:xb]
        if win.shape[0] < h or win.shape[1] < w:
            continue
        m = zncc_map(win, th)
        k = int(np.argmax(m))
        dy, dx = divmod(k, m.shape[1])
        if float(m.flat[k]) > best[0]:
            patch = raw[ya + dy:ya + dy + h, xa + dx:xa + dx + w]
            a, b = patch - patch.mean(), tr - tr.mean()
            r = float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))
            best = (float(m.flat[k]), r, s, ya + dy, xa + dx, h, w)
    return best


def inner(img: np.ndarray, frac: float | None) -> np.ndarray:
    """The central frac x frac part of an image (the whole image when frac is None)."""
    if frac is None:
        return img
    h, w = img.shape
    dy, dx = int(round(h * (1 - frac) / 2)), int(round(w * (1 - frac) / 2))
    return np.ascontiguousarray(img[dy:h - dy, dx:w - dx])


def fine_image(job) -> list[tuple[float, float, float, int, int, int, int]]:
    """fine_pair for every candidate RAM-W600 image of one RAM-H1200 image: job = (h_path, pad at COARSE_F, [(w_path,
    flip, scale, y, x at COARSE_F), ...], w_crop). The H1200 image is read and high-passed once; boxes are returned in
    the unpadded full-resolution RAM-H1200 image."""
    h_path, pad_c, items, w_crop = job
    h_img = load_grey(h_path)
    pad = int(round(pad_c / COARSE_F))
    hpi, raw = np.pad(highpass(h_img, FINE_SIGMA), pad), np.pad(h_img, pad, mode="edge")
    out = []
    for w_path, flip, scale, y, x in items:
        s, r, sc, by, bx, bh, bw = fine_pair(inner(load_grey(w_path), w_crop), hpi, raw, flip, scale,
                                             int(round(y / COARSE_F)), int(round(x / COARSE_F)))
        out.append((s, r, sc, by - pad, bx - pad, bh, bw))
    return out


def match(w_files: list[Path], h_files: list[Path], need: np.ndarray, workers: int = WORKERS,
          scales=COARSE_SCALES, threads: int | None = None, w_crop: float | None = None) -> dict:
    """The two-stage search on need[i, k] pairs: {coarse: best [nw, nh], flip: [nw, nh], fine: {(i, k): (fine hp ZNCC,
    raw ZNCC, scale, y, x, h, w)}} for the refined candidates (coarse >= COARSE_MIN, or among the TOP_K of a RAM-W600
    image); (y, x, h, w) is the matched box in the RAM-H1200 image. workers: fine-stage processes; threads: coarse-stage
    threads (default WORKERS). w_crop: search only the central w_crop part of every w_files image (the same-scale
    shift-tolerant search of within_w600)."""
    w_imgs = [inner(load_grey(p), w_crop) for p in w_files]
    side = max(max(a.shape) for a in w_imgs) * max(scales) * COARSE_F
    himgs = CoarseImages(h_files, tpl_side=int(side))
    best, arg = coarse(w_imgs, himgs, need, scales, threads)
    pad_c = himgs.pad
    del himgs
    cand = {(int(i), int(k)) for i, k in zip(*np.nonzero((best >= COARSE_MIN) & need))}
    for i in range(len(w_files)):
        row = np.where(need[i], best[i], -2.0)
        cand |= {(i, int(k)) for k in np.argsort(-row)[:TOP_K] if need[i, k]}
    by_h: dict[int, list[int]] = defaultdict(list)
    for i, k in sorted(cand):
        by_h[k].append(i)
    jobs = [(str(h_files[k]), pad_c, [(str(w_files[i]), bool(arg[i, k, 0]), float(scales[arg[i, k, 1]]),
                                       int(arg[i, k, 2]), int(arg[i, k, 3])) for i in ii], w_crop)
            for k, ii in by_h.items()]
    if workers > 1 and len(jobs) > 1:
        from data_engine.adapters.custom.brats2021 import mp_context
        with ProcessPoolExecutor(workers, mp_context=mp_context()) as ex:
            vals = list(ex.map(fine_image, jobs, chunksize=1))
    else:
        vals = [fine_image(j) for j in jobs]
    fine = {(i, k): v for (k, ii), vv in zip(by_h.items(), vals) for i, v in zip(ii, vv)}
    return {"coarse": best, "flip": arg[:, :, 0], "fine": fine}


def view_pair(w_path: Path, h_path: Path, m: tuple, out: Path, label: str = "", height: int = 360,
              inner_frac: float | None = None, ref_dir: Path | None = None) -> Path:
    """A side-by-side check image of one matched pair: the RAM-W600 image as matched (its central inner_frac part when
    given, mirrored when flip, resized to the matched scale), the matched box of the other image, their difference
    (each contrast-stretched), and the whole other image with the box. m = (flip, scale, y, x, h, w) in the unpadded
    other image. A view of a validation or test image is drawn only into a folder below the reference-only folder
    (ref_dir, default REF_DIR; deleted with the images)."""
    from PIL import ImageDraw
    ref = (F.REF_DIR if ref_dir is None else ref_dir).resolve()
    if any(Path(p).resolve().is_relative_to(ref) for p in (w_path, h_path)) and not Path(out).resolve().is_relative_to(ref):
        raise SystemExit(f"{out}: a view of a reference image must stay below {ref}")
    flip, scale, y, x, bh, bw = m
    wi, hi = inner(load_grey(w_path), inner_frac), load_grey(h_path)
    t = resize(np.ascontiguousarray(wi[:, ::-1]) if flip else wi, scale)[:bh, :bw]
    y0, x0 = max(0, y), max(0, x)
    box = np.zeros_like(t)
    src = hi[y0:y + t.shape[0], x0:x + t.shape[1]]
    box[y0 - y:y0 - y + src.shape[0], x0 - x:x0 - x + src.shape[1]] = src

    def stretch(a):
        lo, hi_ = np.percentile(a, (1, 99))
        return Image.fromarray(np.clip((a - lo) / max(hi_ - lo, 1e-6) * 255, 0, 255).astype(np.uint8))

    diff = np.abs((t - t.mean()) / (t.std() + 1e-6) - (box - box.mean()) / (box.std() + 1e-6))
    panels = [stretch(t), stretch(box), stretch(-diff)]
    whole = stretch(hi).convert("RGB")
    ImageDraw.Draw(whole).rectangle([x, y, x + t.shape[1], y + t.shape[0]], outline=(255, 0, 0), width=6)
    panels = [p.convert("RGB").resize((round(p.size[0] * height / p.size[1]), height)) for p in panels]
    panels.append(whole.resize((round(whole.size[0] * height / whole.size[1]), height)))
    canvas = Image.new("RGB", (sum(p.size[0] for p in panels) + 8 * len(panels), height + 22), (0, 0, 0))
    xx = 0
    for p in panels:
        canvas.paste(p, (xx, 22))
        xx += p.size[0] + 8
    ImageDraw.Draw(canvas).text((4, 4), label, fill=(255, 255, 0))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    return Path(out)


# ---- identity links (calibration only; identity columns of training rows only) ------------------------------------------
def xlsx_columns(path: Path, sheet: str, columns: tuple[str, ...]) -> list[dict[str, str]]:
    """Rows of one worksheet as {column: cell text} for the named header columns only (shared / inline strings and
    numbers as stored); every other column is dropped as its row is read."""
    import xml.etree.ElementTree as ET
    import zipfile
    m = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    rid = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
    with zipfile.ZipFile(path) as z:
        sh = next(s for s in ET.fromstring(z.read("xl/workbook.xml")).iter(f"{m}sheet") if s.get("name") == sheet)
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        target = next(r.get("Target") for r in rels if r.get("Id") == sh.get(rid))
        part = target.lstrip("/") if target.startswith("/") else f"xl/{target}"
        shared = ["".join(t.text or "" for t in si.iter(f"{m}t"))
                  for si in ET.fromstring(z.read("xl/sharedStrings.xml")).iter(f"{m}si")] \
            if "xl/sharedStrings.xml" in z.namelist() else []
        rows = []
        for row in ET.fromstring(z.read(part)).iter(f"{m}row"):
            cells = {}
            for c in row.iter(f"{m}c"):
                col = re.match(r"[A-Z]+", c.get("r") or "")
                v = c.find(f"{m}v")
                if c.get("t") == "s":
                    val = shared[int(v.text)]
                elif c.get("t") == "inlineStr":
                    val = "".join(t.text or "" for t in c.iter(f"{m}t"))
                else:
                    val = v.text if v is not None else ""
                cells[col.group(0) if col else str(len(cells))] = (val or "").strip()
            rows.append(cells)
    if not rows:
        return []
    header = {k: v for k, v in rows[0].items() if v in columns}
    return [{name: r.get(col, "") for col, name in header.items()} for r in rows[1:] if any(r.values())]


def identity_links(w_train: set[str], h_train: set[str], w_meta: Path = W_SNAP / "Metadata.xlsx"
                   ) -> set[tuple[str, str]]:
    """{(RAM-W600 id, RAM-H1200 id)} of TRAINING radiographs linked by identity columns only: the patient-number offset
    blocks (IDENTITY_OFFSETS), the same side, and the RAM-W600 study-day offset landing on a RAM-H1200 study date of the
    linked patient (day 0 aligned to the date that explains the most RAM-W600 studies; RAM-H1200 dates are in its
    identifiers). Rows are filtered to training identifiers before any other use; score columns are never read."""
    stems = {i[:9] for i in w_train}
    wrows = {r["Mapped Image Stem"]: (r["InstitutionName"], r["StudyDate (Days)"])
             for r in xlsx_columns(w_meta, "Filtered", ("Mapped Image Stem", "InstitutionName", "StudyDate (Days)"))
             if r.get("Mapped Image Stem") in stems}
    by_h = defaultdict(list)
    for i in h_train:
        m = H_ID.fullmatch(i)
        d = m["date"]
        by_h[(m["centre"], int(m["patient"]))].append((dt.date(int(d[:4]), int(d[4:6]), int(d[6:])), i))
    by_w = defaultdict(list)
    for i in w_train:
        if i.startswith("EXT_") or i[:9] not in wrows:
            continue
        centre, days = wrows[i[:9]]
        by_w[(centre, int(i[:4]))].append((int(float(days or 0)), i))
    links = set()
    for (centre, p), studies in by_w.items():
        off = next((o for c, lo, hi, o in IDENTITY_OFFSETS if c == centre and lo <= p <= hi), None)
        hl = by_h.get((centre, p + off), []) if off is not None else []
        dates = sorted({d for d, _ in hl})
        if not dates:
            continue
        d0 = max(dates, key=lambda d: sum((d + dt.timedelta(days=x)) in dates for x, _ in studies))
        for x, wid in studies:
            hit = [hid for d, hid in hl if d == d0 + dt.timedelta(days=x) and hid.endswith("_" + wid[-1])]
            if len(hit) == 1:
                links.add((wid, hit[0]))
    return links


def _hist(v, edges=(-1, 0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.8, 1.01)) -> dict:
    h, _ = np.histogram(np.asarray(v, dtype=float), bins=edges)
    return {f"{edges[k]:g}-{edges[k + 1]:g}": int(h[k]) for k in range(len(h)) if h[k]}


def _band_counts(values, cutoff: float, raw_min: float) -> dict:
    """Counts of refined pairs [(high-pass, raw, ...)] under a rule: matches, the high-pass histogram, the highest
    high-pass score of a non-match and of a non-match that passes the raw rule, the lowest scores of the matches."""
    v = [(float(x[0]), float(x[1])) for x in values]
    m = [x for x in v if x[0] >= cutoff and x[1] >= raw_min]
    no = [x for x in v if not (x[0] >= cutoff and x[1] >= raw_min)]
    return {"pairs": len(v), "matches": len(m),
            "highest_high_pass_of_a_non_match": round(max((x[0] for x in no), default=-1), 4),
            "highest_high_pass_of_a_non_match_with_raw_ok": round(max((x[0] for x in no if x[1] >= raw_min),
                                                                     default=-1), 4),
            "lowest_high_pass_of_a_match": round(min((x[0] for x in m), default=-1), 4),
            "lowest_raw_of_a_match": round(min((x[1] for x in m), default=-1), 4),
            "non_matches_failing_only_the_raw_rule": sum(x[0] >= cutoff for x in no),
            "hist": _hist([x[0] for x in v])}


def calibrate(workers: int = WORKERS, threads: int | None = None, out: Path | None = CALIBRATION_LOG,
              views: int = 0, view_dir: Path | None = None) -> dict:
    """Both searches on TRAINING images only (no validation or test material):
      cross: every RAM-W600 training whole image x every RAM-H1200 training radiograph (crop search); the positives are
        the identity-linked pairs (identity_links), every other pair a candidate negative (the identity links are
        incomplete, so other pairs at copy-level scores are unlinked copies: they are listed for review, see views);
      within: every RAM-W600 training whole image (central INNER_FRAC part) x every RAM-W600 training whole image of
        another identifier (same-scale search); the positives are the pairs that the cross search puts inside one
        RAM-H1200 radiograph (one radiograph stored under two RAM-W600 identifiers).
    Writes CALIBRATION_LOG (counts, score bands, and the training-side pairs near the cutoffs); views: draw that many
    pairs on each side of each cutoff into view_dir (training images only)."""
    recs = entry_records(W_ENTRIES + H_ENTRIES)
    wf, hf = w600_training_files(recs), h1200_training_files(recs)
    w_keys, h_keys = sorted(wf), sorted(hf)
    wid, hid = [wf[k] for k in w_keys], [hf[k] for k in h_keys]
    links = identity_links(set(wid), set(hid))
    t0 = time.time()
    res = match([W_SNAP / k for k in w_keys], [H_SNAP / k for k in h_keys],
                np.ones((len(w_keys), len(h_keys)), bool), workers, threads=threads)
    lp = {(i, k) for i in range(len(w_keys)) for k in range(len(h_keys)) if (wid[i], hid[k]) in links}
    classes = defaultdict(list)                  # identity class of every refined pair (identity columns only)
    for (i, k), v in res["fine"].items():
        classes[identity_class(wid[i], hid[k], (i, k) in lp)].append(v)
    same_h = defaultdict(set)                    # RAM-H1200 radiograph -> RAM-W600 files matched inside it
    for (i, k), v in res["fine"].items():
        if is_match(v):
            same_h[k].add(i)
    w_pos = {(a, b) for ii in same_h.values() for a in ii for b in ii if wid[a] != wid[b]}
    t1 = time.time()
    need = np.array([[wid[a] != wid[b] for b in range(len(w_keys))] for a in range(len(w_keys))])
    rw = match([W_SNAP / k for k in w_keys], [W_SNAP / k for k in w_keys], need, workers, scales=(1.0,),
               threads=threads, w_crop=INNER_FRAC)
    w_rule = (W_CUTOFF, W_RAW_MIN)
    w_cls = defaultdict(list)
    for (a, b), v in rw["fine"].items():
        w_cls["one_radiograph_by_the_cross_search" if (a, b) in w_pos else
              "same_patient_id" if wid[a][:4] == wid[b][:4] else "different_patient_ids"].append(v)
    summary = {
        "cross": {"rule": {"cutoff": CUTOFF, "raw_min": RAW_MIN}, "w600_training_files": len(w_keys),
                  "h1200_training_files": len(h_keys), "pairs": len(w_keys) * len(h_keys),
                  "refined_pairs": len(res["fine"]), "identity_linked_pairs": len(lp),
                  "identity_linked_refined": sum(p in res["fine"] for p in lp),
                  "linked_coarse_min": round(float(min((res["coarse"][p] for p in lp), default=-1)), 4),
                  "linked_scale": dict(Counter(round(res["fine"][p][2], 3) for p in lp if p in res["fine"])),
                  "linked_flip_equals_left_side": sum(bool(res["flip"][i, k]) == (wid[i][-1] == "L") for i, k in lp),
                  "by_identity_class": {c: _band_counts(v, CUTOFF, RAW_MIN) for c, v in sorted(classes.items())},
                  "w600_files_inside_an_h1200_training_radiograph": len({i for ii in same_h.values() for i in ii}),
                  "seconds": round(t1 - t0, 1)},
        "within_w600": {"rule": {"cutoff": W_CUTOFF, "raw_min": W_RAW_MIN}, "inner_frac": INNER_FRAC,
                        "pairs": int(need.sum()), "refined_pairs": len(rw["fine"]),
                        "one_radiograph_pairs_from_the_cross_search": len(w_pos),
                        "of_which_refined": sum(p in rw["fine"] for p in w_pos),
                        "by_class": {c: _band_counts(v, *w_rule) for c, v in sorted(w_cls.items())},
                        "seconds": round(time.time() - t1, 1)},
        "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    near = lambda d, rule: sorted(d.items(), key=lambda kv: abs(kv[1][0] - rule[0]) if kv[1][1] >= rule[1]  # noqa: E731
                                  else 9.0)
    detail = {"cross_pairs_nearest_the_cutoff": [(w_keys[i], h_keys[k], round(v[0], 4), round(v[1], 4),
                                                  identity_class(wid[i], hid[k], (i, k) in lp))
                                                 for (i, k), v in near(res["fine"], (CUTOFF, RAW_MIN))[:200]],
              "within_pairs_nearest_the_cutoff": [(w_keys[a], w_keys[b], round(v[0], 4), round(v[1], 4))
                                                  for (a, b), v in near(rw["fine"], w_rule)[:200]]}
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"summary": summary, **detail}, indent=0) + "\n")
    if views and view_dir is not None:
        for n, ((i, k), v) in enumerate(near(res["fine"], (CUTOFF, RAW_MIN))[:2 * views]):
            view_pair(W_SNAP / w_keys[i], H_SNAP / h_keys[k], (bool(res["flip"][i, k]), *v[2:7]),
                      view_dir / f"cross_{n:02d}.png", f"{w_keys[i]} in {h_keys[k]}: fine {v[0]:.3f} raw {v[1]:.3f}")
        for n, ((a, b), v) in enumerate(near(rw["fine"], w_rule)[:2 * views]):
            view_pair(W_SNAP / w_keys[a], W_SNAP / w_keys[b], (bool(rw["flip"][a, b]), *v[2:7]),
                      view_dir / f"within_{n:02d}.png", f"{w_keys[a]} in {w_keys[b]}: fine {v[0]:.3f} raw {v[1]:.3f}",
                      inner_frac=INNER_FRAC)
    return summary


def identity_class(w: str, h: str, linked: bool) -> str:
    """Identity class of a RAM-W600 / RAM-H1200 training pair from identifiers and the offset blocks only: linked (the
    identity link of identity_links), same_patient / different_patient (the RAM-W600 patient lies in an offset block,
    the RAM-H1200 radiograph is / is not of the mapped patient), unresolved (no block)."""
    if linked:
        return "linked"
    p = int(w[:4]) if w[:4].isdigit() else -1
    mapped = {(c, p + o) for c, lo, hi, o in IDENTITY_OFFSETS if lo <= p <= hi}
    if not mapped:
        return "unresolved"
    m = H_ID.fullmatch(h)
    return "same_patient" if (m["centre"], int(m["patient"])) in mapped else "different_patient"


# ---- the val/test match and the drop list ------------------------------------------------------------------------------
def group_of(release: str, rid: str) -> str:
    """The adapters' patient group of a radiograph identifier: RAM-W600 the four-digit PatientID prefix, RAM-H1200
    centre + patient number."""
    if release == "RAM-W600":
        return rid[:4]
    m = H_ID.fullmatch(rid)
    return f"{m['centre']}_P{m['patient']}"


def crop(workers: int = WORKERS, threads: int | None = None, ref_dir: Path = F.REF_DIR, out: Path | None = CROP_LOG,
         drop_list: Path | None = DROP_LIST, views: int = 0, sel: dict | None = None,
         recs: dict[str, list[dict]] | None = None) -> dict:
    """The decontamination match of the received validation / test images (they must all be on disk below ref_dir):
      A  every RAM-W600 training whole image inside every RAM-H1200 validation / test radiograph (crop search);
      B  every internal RAM-W600 validation / test image inside every RAM-H1200 training radiograph (crop search);
      C  every internal RAM-W600 validation / test image (central INNER_FRAC part) inside every RAM-W600 training whole
         image of another identifier (same-scale shift-tolerant search: one radiograph under two identifiers).
    A match (is_match: CUTOFF and RAW_MIN; W_CUTOFF and W_RAW_MIN for C) drops the training radiograph's whole patient
    group from every entry of its release (A, C: RAM-W600; B: RAM-H1200). Writes CROP_LOG and DROP_LIST (counts and
    training-side identifiers only); views: draw that many matches at the lowest high-pass scores and non-matches at the
    highest of each search into ref_dir/_views (deleted with the images)."""
    sel = selection() if sel is None else sel
    on_disk = set(F.images_on_disk(ref_dir))
    if on_disk != set(F.member_names(sel)):
        raise SystemExit(f"crop needs the received images: {len(on_disk)} on disk below {ref_dir}")
    recs = entry_records(W_ENTRIES + H_ENTRIES) if recs is None else recs
    wf, hf = w600_training_files(recs), h1200_training_files(recs)
    w_keys, h_keys = sorted(wf), sorted(hf)
    vt_ids = {Path(p).stem for rel in sel.values() for p in rel}
    if vt_ids & (set(wf.values()) | set(hf.values())):
        raise SystemExit("a validation / test identifier is among the training files")
    w_vt = sorted(p for p in sel["RAM-W600"] if "/EXT_" not in p)
    h_vt = sorted(sel["RAM-H1200-v1"])
    w_list = [W_SNAP / k for k in w_keys] + [ref_dir / "RAM-W600" / p for p in w_vt]
    h_list = [H_SNAP / k for k in h_keys] + [ref_dir / "RAM-H1200-v1" / p for p in h_vt]
    nwt, nht = len(w_keys), len(h_keys)
    need = np.zeros((len(w_list), len(h_list)), bool)
    need[:nwt, nht:] = True                  # A
    need[nwt:, :nht] = True                  # B
    t0 = time.time()
    res = match(w_list, h_list, need, workers, threads=threads)
    t1 = time.time()
    rc = match(w_list[nwt:], w_list[:nwt], np.ones((len(w_vt), nwt), bool), workers, scales=(1.0,), threads=threads,
               w_crop=INNER_FRAC)                                                                          # C
    row = lambda w, h, flip, v: (str(w), str(h), bool(flip), *map(float, v))                       # noqa: E731
    pairs = {"A": [row(w_list[i], h_list[k], res["flip"][i, k], v) for (i, k), v in res["fine"].items()
                   if i < nwt and k >= nht],
             "B": [row(w_list[i], h_list[k], res["flip"][i, k], v) for (i, k), v in res["fine"].items()
                   if i >= nwt and k < nht],
             "C": [row(w_list[nwt + j], w_list[k], rc["flip"][j, k], v) for (j, k), v in rc["fine"].items()],
             "searched": {"w600_training_files": nwt, "h1200_training_files": nht,
                          "w600_val_test_internal_files": len(w_vt), "h1200_val_test_files": len(h_vt),
                          "w600_val_test_external_not_searched": len(sel["RAM-W600"]) - len(w_vt)},
             "seconds": {"cross": round(t1 - t0, 1), "within_w600": round(time.time() - t1, 1)}}
    keep = ref_dir / "_crop" / "pairs.json"          # refined pairs, kept only beside the images (deleted with them)
    keep.parent.mkdir(parents=True, exist_ok=True)
    keep.write_text(json.dumps(pairs) + "\n")
    summary = decide(pairs, recs, out, drop_list)
    if views:
        draw_views(ref_dir, views)
    return summary


def decide(pairs: dict, recs: dict[str, list[dict]], out: Path | None = CROP_LOG,
           drop_list: Path | None = DROP_LIST) -> dict:
    """The decision of crop on its refined pairs (crop's ref_dir/_crop/pairs.json: per search [w path, searched path,
    flip, high-pass, raw, scale, y, x, h, w]): matches by is_match, the matched training radiographs (A: the RAM-W600
    file; B: the RAM-H1200 file; C: the RAM-W600 training file searched), their patient groups and drop_entries; writes
    CROP_LOG and DROP_LIST. Returns the summary."""
    s = pairs["searched"]
    rule = {"A": (CUTOFF, RAW_MIN), "B": (CUTOFF, RAW_MIN), "C": (W_CUTOFF, W_RAW_MIN)}
    m = {k: [r for r in pairs[k] if is_match(r[3:], *rule[k])] for k in ("A", "B", "C")}
    hits = {"A": {Path(r[0]).stem for r in m["A"]}, "B": {Path(r[1]).stem for r in m["B"]},
            "C": {Path(r[1]).stem for r in m["C"]}}
    matched = {"RAM-W600": hits["A"] | hits["C"], "RAM-H1200-v1": hits["B"]}
    drops = drop_entries(recs, matched, {"A": ("RAM-W600", hits["A"]), "B": ("RAM-H1200-v1", hits["B"]),
                                         "C": ("RAM-W600", hits["C"])})
    summary = {
        "rule": {"cutoff": CUTOFF, "raw_min": RAW_MIN}, "w_rule": {"cutoff": W_CUTOFF, "raw_min": W_RAW_MIN},
        "inner_frac": INNER_FRAC,
        "coarse": {"f": COARSE_F, "sigma": COARSE_SIGMA, "scales": list(COARSE_SCALES), "min": COARSE_MIN,
                   "top_k": TOP_K, "pad_frac": PAD_FRAC},
        "fine": {"sigma": FINE_SIGMA, "pad": FINE_PAD, "scale_offsets": list(FINE_SCALES)}, **s,
        "A": {**_band_counts([r[3:] for r in pairs["A"]], *rule["A"]),
              "searched": s["w600_training_files"] * s["h1200_val_test_files"],
              "h1200_val_test_radiographs_holding_a_w600_training_crop": len({r[1] for r in m["A"]}),
              "w600_training_files_matched": len({r[0] for r in m["A"]}),
              "w600_training_radiographs_matched": len(hits["A"])},
        "B": {**_band_counts([r[3:] for r in pairs["B"]], *rule["B"]),
              "searched": s["w600_val_test_internal_files"] * s["h1200_training_files"],
              "w600_val_test_files_inside_an_h1200_training_radiograph": len({r[0] for r in m["B"]}),
              "h1200_training_radiographs_matched": len(hits["B"])},
        "C": {**_band_counts([r[3:] for r in pairs["C"]], *rule["C"]),
              "searched": s["w600_val_test_internal_files"] * s["w600_training_files"],
              "w600_val_test_files_with_a_training_copy": len({r[0] for r in m["C"]}),
              "w600_training_radiographs_matched": len(hits["C"]),
              "of_which_not_matched_by_A": len(hits["C"] - hits["A"])},
        "w600_val_test_files_inside_no_h1200_training_radiograph":
            s["w600_val_test_internal_files"] - len({r[0] for r in m["B"]}),
        "matched_patient_groups": {rel: len({group_of(rel, i) for i in ids}) for rel, ids in matched.items()},
        "drop_counts": {e: d["counts"] for e, d in drops.items()}, "seconds": pairs.get("seconds"),
        "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=1) + "\n")
    if drop_list is not None:
        write_drop_list(drops, summary, drop_list,
                        {rel: {group_of(rel, i) for i in ids} for rel, ids in matched.items()})
    return summary


def draw_views(ref_dir: Path = F.REF_DIR, n: int = 8) -> list[Path]:
    """Check images of the refined pairs crop kept in ref_dir/_crop/pairs.json, drawn into ref_dir/_views (both deleted
    with the images): per search the n matches with the lowest high-pass scores ('match'), the n non-matches that pass
    the raw rule with the highest high-pass scores ('no': the pairs nearest the cutoff), and the n non-matches with the
    highest high-pass scores that fail only the raw rule ('noraw')."""
    pairs = json.loads((ref_dir / "_crop" / "pairs.json").read_text())
    out = []
    for name, rows in ((k, pairs[k]) for k in ("A", "B", "C")):
        rule, frac = ((W_CUTOFF, W_RAW_MIN), INNER_FRAC) if name == "C" else ((CUTOFF, RAW_MIN), None)
        m = sorted((r for r in rows if is_match(r[3:], *rule)), key=lambda r: r[3])[:n]
        no = sorted((r for r in rows if not is_match(r[3:], *rule) and r[4] >= rule[1]), key=lambda r: -r[3])[:n]
        noraw = sorted((r for r in rows if r[3] >= rule[0] and r[4] < rule[1]), key=lambda r: -r[3])[:n]
        for tag, items in (("match", m), ("no", no), ("noraw", noraw)):
            for k, (w, h, flip, *v) in enumerate(items):
                out.append(view_pair(Path(w), Path(h), (flip, v[2], int(v[3]), int(v[4]), int(v[5]), int(v[6])),
                                     ref_dir / "_views" / f"{name}_{tag}_{k:02d}.png",
                                     f"{name} {Path(w).name} in {Path(h).name}: fine {v[0]:.3f} raw {v[1]:.3f}",
                                     inner_frac=frac, ref_dir=ref_dir))
    return out


def drop_groups(recs: dict[str, list[dict]], groups: dict[str, set[str]]) -> dict[str, dict]:
    """{entry: {release, groups, records, counts}}: every record of every entry of a release whose patient group is one of
    that release's groups ({release: groups}; whole groups go, from every entry of the release, since the groups are
    shared). counts are group-level: records, records dropped (train / holdout), groups, groups dropped, and the listed
    groups without a record in the entry (radiographs the adapters skip)."""
    out = {}
    for rel, eids in (("RAM-W600", W_ENTRIES), ("RAM-H1200-v1", H_ENTRIES)):
        gs = set(groups.get(rel) or ())
        for eid in eids:
            drop = sorted((r for r in recs[eid] if r["group"] in gs), key=lambda r: r["relpath"])
            have = {r["group"] for r in recs[eid]}
            counts = {"records": len(recs[eid]), "records_dropped": len(drop),
                      "train_records_dropped": sum(r.get("split") == "train" for r in drop),
                      "holdout_records_dropped": sum(r.get("split") == "holdout" for r in drop),
                      "groups": len(have), "groups_dropped": len({r["group"] for r in drop}),
                      "matched_groups_without_records_here": len(gs - have)}
            out[eid] = {"release": rel, "groups": sorted({r["group"] for r in drop}),
                        "records": [r["relpath"] for r in drop], "counts": counts}
    return out


def drop_entries(recs: dict[str, list[dict]], hits: dict[str, set[str]],
                 reasons: dict[str, tuple[str, set[str]]] | None = None) -> dict[str, dict]:
    """{entry: {release, groups, records, counts}}: the patient groups (group_of) of the matched training radiographs of
    a release, and every record of every entry of that release in one of those groups (drop_groups). counts also give
    the matched radiographs among the entry's records and, per search (reasons: {name: (release, matched ids)}), the
    groups it alone would drop (radiograph-level counts: only crop, which has the matched radiographs, can give them)."""
    out = drop_groups(recs, {rel: {group_of(rel, i) for i in hits[rel]} for rel in ("RAM-W600", "RAM-H1200-v1")})
    for eid, d in out.items():
        rel, have = d["release"], {r["group"] for r in recs[eid]}
        d["counts"]["matched_radiographs_in_entry"] = len({r["parent"] for r in recs[eid]} & hits[rel])
        for name, (rr, ids) in (reasons or {}).items():
            if rr == rel:
                d["counts"][f"groups_dropped_by_{name}"] = len({group_of(rel, i) for i in ids} & have)
    return out


RELEASE_GROUP = {"RAM-W600": re.compile(r"\d{4}"), "RAM-H1200-v1": re.compile(r"[A-Z0-9]+_P\d{4}")}


def rederive(drop_list: Path = DROP_LIST, recs: dict[str, list[dict]] | None = None, why: str = "",
             out: Path | None = None) -> dict:
    """The committed drop list applied again to today's caches (the cache side of decide; no reference image is needed):
    the same matched patient groups (ids, split by release with RELEASE_GROUP) and, per entry, every record of those
    groups with group-level counts (drop_groups). Run it when an adapter change adds or removes records, e.g. the TUOMC
    reversal of 2026-11-28, which added the records of the matched group 0175 that the adapters skipped when crop ran.
    The radiograph-level counts of crop (matched_radiographs_in_entry, groups_dropped_by_<search>) need the matched
    radiographs, which only crop had, so crop's per-entry counts stay as written under crop_run_counts (with
    crop_run_built). ids, matched, method and training_exclude_patterns are unchanged. Writes out (default drop_list);
    returns {entry: {groups_added, groups_removed, records_added, records_removed}} against the list read."""
    d = json.loads(drop_list.read_text())
    ids = set(d["ids"])
    groups = {rel: {g for g in ids if rx.fullmatch(g)} for rel, rx in RELEASE_GROUP.items()}
    if set().union(*groups.values()) != ids:
        raise SystemExit(f"ids that are no patient group of either release: {sorted(ids - set().union(*groups.values()))}")
    recs = entry_records(W_ENTRIES + H_ENTRIES) if recs is None else recs
    drops = drop_groups(recs, groups)
    changed = {}
    for eid, new in drops.items():
        old = d["entries"][eid]
        if old["release"] != new["release"]:
            raise SystemExit(f"{eid}: release {new['release']} differs from the list's {old['release']}")
        changed[eid] = {"groups_added": sorted(set(new["groups"]) - set(old["groups"])),
                        "groups_removed": sorted(set(old["groups"]) - set(new["groups"])),
                        "records_added": len(set(new["records"]) - set(old["records"])),
                        "records_removed": len(set(old["records"]) - set(new["records"]))}
    d.setdefault("crop_run_counts", d["counts"])         # the first re-derivation keeps crop's own counts
    d.setdefault("crop_run_built", d["built"])
    d["counts"] = {e: x["counts"] for e, x in drops.items()}
    d["entries"] = {e: {k: x[k] for k in ("release", "groups", "records")} for e, x in drops.items()}
    d.setdefault("rederived", []).append({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "why": why, "changed": changed})
    (out or drop_list).write_text(json.dumps(d, indent=1) + "\n")
    return changed


def write_drop_list(drops: dict[str, dict], summary: dict, path: Path = DROP_LIST,
                    matched_groups: dict[str, set[str]] | None = None) -> None:
    """The committed drop list: per RAM entry the patient groups and record relpaths to drop, with counts (training-side
    identifiers only; no validation or test identifier, no score). ids: every matched patient group of both releases
    (matched_groups), also those without a record in today's caches (e.g. radiographs the adapters skip), so a
    training_exclude built from it still drops them if they are added later."""
    ids = {g for d in drops.values() for g in d["groups"]} | {g for gs in (matched_groups or {}).values() for g in gs}
    data = {"set": SET_NAME,
            "what": "RAM training records to drop before the RAM training holds lift (docs/compliance.md section 4, "
                    "user approval 2026-11-28): whole patient groups of training radiographs that hold official "
                    "validation or test material of the other release (A: a RAM-W600 training image is a crop of a "
                    "RAM-H1200 validation / test radiograph; B: a RAM-W600 validation / test image is a crop of a "
                    "RAM-H1200 training radiograph) or of RAM-W600 itself under another identifier (C: a RAM-W600 "
                    "training image is the radiograph of a RAM-W600 validation / test image, shifted). Matched by the "
                    "crop-tolerant search of data_engine/decontam/stage_ram_test.py while the reference images were on "
                    "disk; a group goes from every entry of its release. Counts and training-side identifiers only; "
                    "the standard hash dedup against the installed ram_test set still runs in build_shards.",
            "method": {k: summary[k] for k in ("rule", "w_rule", "inner_frac", "coarse", "fine")},
            "matched": {s: {k: v for k, v in summary[s].items() if k != "hist"} for s in ("A", "B", "C")},
            "counts": {e: d["counts"] for e, d in drops.items()},
            "entries": {e: {k: d[k] for k in ("release", "groups", "records")} for e, d in drops.items()},
            # every matched patient group of both releases in the form of build_shards' training_exclude ids files (a
            # copy in data_engine/fetch_lists/ with the per-release pattern finds every record of a group)
            "ids": sorted(ids),
            "training_exclude_patterns": TRAINING_EXCLUDE_PATTERNS,
            "built": summary["time"]}
    path.write_text(json.dumps(data, indent=1) + "\n")


# ---- standard overlap -----------------------------------------------------------------------------------------------------
def score(index: RefIndex, records: list[dict], groups: dict[str, str], workers: int = WORKERS) -> dict:
    return G.score(index, records, groups, workers, label="release")


def other_entries(entries: dict | None = None) -> list[str]:
    """Registry X-ray training entries of the hand, wrist or limbs other than the RAM entries (this checkout)."""
    from data_engine.registry.ledger import load_entries
    entries = load_entries() if entries is None else entries
    return sorted(eid for eid, e in entries.items() if (e.get("metadata") or {}).get("modality") == "x-ray"
                  and (e.get("metadata") or {}).get("body_part") in OTHER_BODY_PARTS
                  and e.get("role", "train") == "train" and eid not in F.ENTRIES)


def overlap(npz: Path = STAGING / f"{SET_NAME}.npz", out: Path | None = OVERLAP_LOG, workers: int = WORKERS) -> dict:
    index = RefIndex.load([npz])
    groups = expected_ids()
    res = {"set": SET_NAME, "npz": str(npz), "npz_sha256": G.sha256_file(npz), "reference_rows": len(index),
           "rule": dict(zip(("long_t", "near_exact", "long_t_dihedral", "near_exact_dihedral"), set_rule(SET_NAME))),
           "candidate_depad_rule": candidate_depad_rule(), "ram_cache": {}, "other_cache": {}}
    for part, eids in (("ram_cache", F.ENTRIES), ("other_cache", other_entries())):
        for eid in eids:
            recs, how = G.cache_split_records(eid)
            res[part][eid] = {"records": 0 if recs is None else len(recs), "read": how}
            for split in sorted({r["split"] for r in recs or []}):
                res[part][eid][split] = score(index, [r for r in recs if r["split"] == split], groups, workers)
    res["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1) + "\n")
    return res


def overlap_counts(res: dict) -> dict:
    out = {}
    for part in ("ram_cache", "other_cache"):
        for eid, splits in res[part].items():
            out |= {f"{eid} {s}": v for s, v in splits.items() if isinstance(v, dict)}
            if splits.get("records") == 0:
                out[eid] = {"records": 0, "read": splits.get("read")}
    keep = ("records", "image_hits", "groups_dropped", "records_dropped", "read")
    return {k: {f: v[f] for f in keep if f in v} for k, v in out.items()}


def sample(npz: Path = STAGING / f"{SET_NAME}.npz", per: int = G.SAMPLE_PER_CACHE, workers: int = WORKERS) -> dict:
    return G.sample(npz, SET_NAME, per, workers)


def record(staging: Path, key: str, value) -> None:
    G.record(staging, SET_NAME, key, value)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["calibrate", "build", "check", "crop", "decide", "rederive", "views", "overlap",
                                     "sample", "entry"])
    ap.add_argument("--why", default="", help="rederive: the adapter change that made the caches change")
    ap.add_argument("--staging", default=str(STAGING))
    ap.add_argument("--workers", type=int, default=WORKERS, help="processes (hashing, fine search)")
    ap.add_argument("--threads", type=int, default=None, help="calibrate / crop: coarse-search threads")
    ap.add_argument("--views", type=int, default=0,
                    help="calibrate / crop: pairs to draw per side of each cutoff (crop: into REF_DIR/_views)")
    ap.add_argument("--view-dir", default=None, help="calibrate: folder for the training-pair views")
    ap.add_argument("--per-cache", type=int, default=G.SAMPLE_PER_CACHE, help="sample: records per compact cache")
    a = ap.parse_args(argv)
    staging = Path(a.staging)
    npz = staging / f"{SET_NAME}.npz"
    now = time.strftime("%Y-%m-%dT%H:%M:%S")
    assert_not_quarantined(F.REF_DIR)
    if a.step == "entry":
        print(ENTRY_CODE)
        if (staging / f"{SET_NAME}.json").exists():
            record(staging, "test_split_sets_entry", ENTRY_CODE)
    elif a.step == "calibrate":
        res = calibrate(a.workers, a.threads, views=a.views, view_dir=Path(a.view_dir) if a.view_dir else None)
        if (staging / f"{SET_NAME}.json").exists():
            record(staging, "crop_calibration", {**res, "log": str(CALIBRATION_LOG)})
        print(json.dumps(res, indent=1))
    elif a.step == "build":
        s = build(staging, a.workers)
        print(json.dumps({k: v for k, v in s.items() if k != "test_split_sets_entry"}, indent=1))
    elif a.step == "check":
        res = check_npz(npz)
        if F.images_on_disk():
            res |= rehash_check(npz, workers=a.workers)
            record(staging, "rehash_before_deletion", {k: res[k] for k in ("images_rehashed", "rows_equal")}
                   | {"time": now})
        else:
            res["images_rehashed"] = 0
            gone = R.last_event(F.GROUP_DIR, F.MODULE, "reference_only_deleted")
            if gone:
                record(staging, "images_deleted", gone)
        record(staging, "check", {**res, "time": now})
        print(json.dumps(res, indent=1))
    elif a.step in ("crop", "decide"):
        if a.step == "crop":
            res = crop(a.workers, a.threads, views=a.views)
        else:                                   # the decision again, on the pairs crop kept beside the images
            res = decide(json.loads((F.REF_DIR / "_crop" / "pairs.json").read_text()),
                         entry_records(W_ENTRIES + H_ENTRIES))
        record(staging, "crop_match", {**res, "log": str(CROP_LOG), "drop_list": str(DROP_LIST)})
        print(json.dumps(res, indent=1))
    elif a.step == "rederive":                  # cache side only: the list's groups applied to today's caches
        if not a.why:
            raise SystemExit("rederive needs --why (the adapter change that changed the caches)")
        res = rederive(why=a.why)
        if (staging / f"{SET_NAME}.json").exists():
            record(staging, "drop_list_rederived", {"changed": res, "why": a.why, "time": now})
        print(json.dumps(res, indent=1))
    elif a.step == "views":
        print(len(draw_views(n=a.views or 8)), "views below", F.REF_DIR / "_views")
    elif a.step == "sample":
        res = sample(npz, a.per_cache, a.workers)
        record(staging, "collateral_sample", res)
        print(json.dumps(res, indent=1))
    else:
        res = overlap(npz, workers=a.workers)
        record(staging, "overlap", {"counts": overlap_counts(res), "log": str(OVERLAP_LOG), "time": res["time"]})
        print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
