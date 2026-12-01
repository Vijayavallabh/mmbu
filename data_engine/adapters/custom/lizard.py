"""Lizard adapter (registry entry lizard, download_group lizard): the official CoNIC patch-level training release.

Layout (verified 2026-11-30 on the two Google Drive zip parts of the folder 'CoNIC Challenge Train', placed from the user's
HF mirror and extracted by `data_engine.download --local lizard`; fetch_config lizard): <raw>/CoNIC Challenge Train/
  images.npy      4981 x 256 x 256 x 3 uint8 RGB patches (README.txt; checked from the .npy header before any read)
  labels.npy      4981 x 256 x 256 x 2 uint16: [..., 0] instance ids 1..N per patch (CoNIC extract_patches.py remap_label),
                  [..., 1] class 0..6 (adapter_args.class_map). Every instance has exactly one class (checked per patch).
  counts.csv      per-class counts (columns neutrophil, epithelial, lymphocyte, plasma, eosinophil, connective; row order =
                  array order) of the nuclei with ANY pixel inside the central 224 x 224 window ([16:240, 16:240], CoNIC
                  utils.cropping_center; README.txt 'If ANY part of a nucleus is within this region, then it is considered')
  patch_info.csv  column 'patch_info': '<cohort>_<k>-<idx>' (e.g. 'dpath_12-0003'); cohort = the Lizard data source
                  (consep, crag, dpath, glas, pannuke), '<cohort>_<k>' = the Lizard source region the patch was cut from
  README.txt, by-nc-sa.md   documentation and the CC BY-NC-SA 4.0 legal code (never read here)
release_check (adapter_args) pins the shapes, the row counts and the sources/patches per cohort; any other release raises.

Patches of a region follow CoNIC misc/patch_extractor.PatchExtractor 'valid' (win = step = 256): the valid grid, then the
bottom-edge row, the right-edge column and the corner, shifted to the region border, so edge patches overlap their
neighbours. All patches of a region share one group (the region), so overlapping pixels never straddle anything.

Which patches are used is decided from patch_info.csv names alone, before any pixel or label is read:
  cohorts               adapter_args.cohorts: keep | exclude per cohort (registry notes and open questions give the reasons:
                        official test images of GlaS / CRAG / CoNSeP that cannot be told apart, PanNuke folds). A cohort
                        named 'tcga' is official test material (CoNIC test set) and is skipped as split 'test'; any other
                        unknown cohort raises.
  exclude_sources       regions that are official test images of their source dataset (always excluded, whatever the
                        cohort switch says), e.g. glas_39 = a GlaS Test Part A image (581 x 442 px: only Test Part A has
                        that size, GlaS paper Table 1).
  pannuke_provenance    data_engine/fetch_lists/<file> (sha256-pinned by pannuke_provenance_sha256): the PanNuke verdict of
                        every patch of the cohorts that hold PanNuke content (consep, pannuke), from an exhaustive search of
                        every held PanNuke Fold 1/2 colon image in every region. A patch of those cohorts is kept only when
                        its verdict is in pannuke_keep_verdicts (default fold1_train_only): a patch overlapping a PanNuke
                        cell of unknown fold (possible Fold 3, never used) is never kept.
  official split        the organisers' baseline recipe (HoVer-Net 'conic' branch generate_split.py + run.py FOLD_IDX = 0):
                        scikit-learn 0.23.1 StratifiedShuffleSplit(n_splits=10, train_size=0.8, test_size=0.2,
                        random_state=5) over the sorted unique source regions, stratified by cohort; re-implemented in
                        conic_split() (numpy RandomState only) and checked against adapter_args.split_valid_sources.
                        'train' -> official_split train, 'valid' -> val (evaluation only, never trained on).
Records (images JPEG q<jpeg_quality> 4:4:4 under <raw>/_derived/, written once; label maps rewritten every run):
  mask    one per kept patch (256 x 256): label map 1..6 = class of every instance pixel, IGNORE (255) for an instance
          with fewer than min_area pixels in the patch (slivers cut by the patch border); mask_labels = classes left.
          grounded_mask only.
  count   counts.csv window: for each class c with 1 <= count <= count_max, the central 224 x 224 crop, count = the
          counts.csv value (re-derived from labels.npy, which must agree), kept only when every counted nucleus has at
          least count_min_frac of its patch pixels and at least min_area pixels inside the crop (no barely-visible
          nucleus is counted). labels [c], count_label c, no boxes. counting only.
  boxes   per class c, windows inside the patch chosen by select_windows() (box_windows: square sizes 96-256 px on a
          16 px grid, largest size first, at most max_per_patch per class): every class-c nucleus (>= min_area px) is
          either >= in_frac inside (boxed: extent of its pixels in the window) or <= out_frac inside (ignored), no
          class-c nucleus cut by the PATCH border reaches into the window (its true extent is unknown), and 1..max_count
          (K = 10, docs/compliance.md section 7) nuclei are boxed, so the box list is the complete set. detection_ok,
          labels [c]. detection and grounded_box.
Group = the source region ('dpath_12'), or the smallest name among regions joined by adapter_args.group_links (regions
that share pixels: an exact 32 x 32 block search over all 238 regions found one pair, glas_10 / glas_53). holdout_frac 0
(overlap-prone set: edge patches overlap, cohorts share slides and PanNuke visual fields; holdout policy), so split is
'train' everywhere and Lizard yields no MSV-ID items.
mmbu_source_risk: records of sources matching adapter_args.source_risk_overrides globs carry the field (every cohort:
confirmed_source, each one a source of a never-train benchmark, registry notes finding 4). Shard samples carry the
ENTRY-level mmbu_source_risk (data_engine/tasks/build.py), so an override that differs from it is refused: it would
never reach the samples. The standard reference dedup applies at shard build to every record image (no dedup key, no
exemption); records of one region share its group, so a hit drops the whole region.
"""
from __future__ import annotations

import csv
import fnmatch
import hashlib
import json
import os
import random
import re
from dataclasses import dataclass
from math import ceil, floor
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context

LIST_DIR = Path(__file__).resolve().parents[2] / "fetch_lists"          # data_engine/fetch_lists
RELEASE = "CoNIC Challenge Train"
NAME_RE = re.compile(r"(?P<cohort>[a-z]+)_(?P<k>\d+)-(?P<idx>\d{4})")
COUNT_COLUMNS = ["neutrophil", "epithelial", "lymphocyte", "plasma", "eosinophil", "connective"]
KNOWN_COHORTS = {"consep", "crag", "dpath", "glas", "pannuke"}
TEST_COHORTS = {"tcga"}                     # CoNIC preliminary / final test material (never in the training release)
PANNUKE_VERDICTS = {"exclude:unknown_cell", "fold1_fold2", "fold2_only", "fold1_with_pannuke_colon_holdout",
                    "fold1_train_only"}
IGNORE = 255
SIDE = 256
COUNT_WINDOW = (16, 16, 224, 224)           # x, y, w, h: CoNIC utils.cropping_center(patch, [224, 224])
BOX_DEFAULTS = {"sizes": [96, 128, 160, 192, 256], "stride": 16, "in_frac": 0.7, "out_frac": 0.2, "max_count": 10,
                "max_per_patch": 2, "max_iou": 0.3, "margin": 4, "max_seeds": 40, "max_tries": 12}
Window = tuple[int, int, int, int]          # x, y, w, h in patch pixels


# ---- release files -----------------------------------------------------------------------------------------------
def npy_header(path: Path) -> tuple[tuple[int, ...], str]:
    """(shape, dtype string) of a .npy file from its header (memory-mapped: no array data is read)."""
    arr = np.load(path, mmap_mode="r", allow_pickle=False)
    if not arr.flags.c_contiguous:
        raise AdapterError(f"{path.name}: not a C-ordered array")
    return tuple(int(s) for s in arr.shape), arr.dtype.str


def read_patch_info(path: Path) -> list[str]:
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    if not rows or rows[0] != ["patch_info"]:
        raise AdapterError(f"{path.name}: header {rows[:1]} != ['patch_info']")
    names = []
    for r in rows[1:]:
        if len(r) != 1 or not NAME_RE.fullmatch(r[0]):
            raise AdapterError(f"{path.name}: unexpected row {r!r}")
        names.append(r[0])
    if len(set(names)) != len(names):
        raise AdapterError(f"{path.name}: duplicate patch names")
    return names


def read_counts(path: Path) -> np.ndarray:
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    if not rows or rows[0] != COUNT_COLUMNS:
        raise AdapterError(f"{path.name}: header {rows[:1]} != {COUNT_COLUMNS}")
    try:
        out = np.array([[int(v) for v in r] for r in rows[1:]], dtype=np.int64)
    except ValueError as e:
        raise AdapterError(f"{path.name}: non-integer count ({e})") from e
    if out.ndim != 2 or out.shape[1] != len(COUNT_COLUMNS) or (out < 0).any():
        raise AdapterError(f"{path.name}: malformed counts table")
    return out


def source_of(name: str) -> str:
    return name.split("-")[0]


def cohort_of(name: str) -> str:
    return name.split("_")[0]


def check_release(root: Path, check: dict) -> tuple[list[str], np.ndarray]:
    n = int(check["patches"])
    for f, want in (("images.npy", ((n, SIDE, SIDE, 3), "|u1")), ("labels.npy", ((n, SIDE, SIDE, 2), "<u2"))):
        if not (root / f).is_file():
            raise AdapterError(f"{root / f} is missing; run `uv run python -m data_engine.download --local lizard`")
        got = npy_header(root / f)
        if got != want:
            raise AdapterError(f"{f}: shape/dtype {got} != {want}")
    names = read_patch_info(root / "patch_info.csv")
    counts = read_counts(root / "counts.csv")
    if len(names) != n or len(counts) != n:
        raise AdapterError(f"patch_info.csv {len(names)} / counts.csv {len(counts)} rows, expected {n}")
    sources, patches = {}, {}
    for name in names:
        sources.setdefault(cohort_of(name), set()).add(source_of(name))
        patches[cohort_of(name)] = patches.get(cohort_of(name), 0) + 1
    got_sources = {c: len(s) for c, s in sources.items()}
    if got_sources != dict(check["sources"]) or patches != dict(check["patches_per_cohort"]):
        raise AdapterError(f"sources {got_sources} / patches {patches} per cohort differ from release_check")
    return names, counts


# ---- source regions (numeric use only: the crop-tolerant benchmark check, data_engine/decontam/lizard_crop_check.py) ----
def patch_layout(h: int, w: int) -> list[tuple[int, int]]:
    """(row, col) of every patch of an h x w region in release order: CoNIC misc/patch_extractor.PatchExtractor 'valid'
    with win = step = 256: the valid grid row-major, then the bottom-edge row, the right-edge column and the corner, each
    shifted to the region border (so edge patches overlap their neighbours)."""
    def info(length: int) -> tuple[bool, int]:
        return (length - SIDE) % SIDE != 0, ((length - SIDE) // SIDE + 1) * SIDE
    hf, hl = info(h)
    wf, wl = info(w)
    out = [(r, c) for r in range(0, hl, SIDE) for c in range(0, wl, SIDE)]
    if hf:
        out += [(h - SIDE, c) for c in range(0, wl, SIDE)]
    if wf:
        out += [(r, w - SIDE) for r in range(0, hl, SIDE)]
    if hf and wf:
        out.append((h - SIDE, w - SIDE))
    return out


def _place(patches: np.ndarray, h: int, w: int) -> tuple[np.ndarray, int] | None:
    """(region, overlap pixels verified) when every overlap of the h x w layout is pixel-identical, else None."""
    lay = patch_layout(h, w)
    if len(lay) != len(patches):
        return None
    canvas = np.zeros((h, w, 3), np.uint8)
    seen = np.zeros((h, w), bool)
    verified = 0
    for (r, c), p in zip(lay, patches):
        sl = (slice(r, r + SIDE), slice(c, c + SIDE))
        s = seen[sl]
        if s.any():
            if not np.array_equal(canvas[sl][s], p[s]):
                return None
            verified += int(s.sum())
        canvas[sl] = p
        seen[sl] = True
    return canvas, verified


def reconstruct_region(patches: np.ndarray) -> tuple[np.ndarray, int]:
    """(region RGB array, verified overlap pixels) of one source region from its patches in release order. Every layout
    (grid rows and columns, with or without the edge row / column) with the right patch count is tried, the edge
    offsets taken from pixel-identical overlaps; the layout used must be the only one with the most verified overlap
    pixels, and that number must be > 0 (a region whose sides are multiples of 256 has no overlap to pin it: raises)."""
    n = len(patches)
    sols = []
    for nr in range(1, 33):
        for nc in range(1, 33):
            for hf in (0, 1):
                for wf in (0, 1):
                    if (nr + hf) * (nc + wf) != n:
                        continue
                    hs, ws = [nr * SIDE], [nc * SIDE]
                    if hf:
                        last, edge = patches[(nr - 1) * nc], patches[nr * nc]
                        hs = [h for h in range(nr * SIDE + 1, (nr + 1) * SIDE)
                              if np.array_equal(last[SIDE - ((nr + 1) * SIDE - h):], edge[:(nr + 1) * SIDE - h])]
                    if wf:
                        last, edge = patches[nc - 1], patches[nr * nc + (nc if hf else 0)]
                        ws = [w for w in range(nc * SIDE + 1, (nc + 1) * SIDE)
                              if np.array_equal(last[:, SIDE - ((nc + 1) * SIDE - w):], edge[:, :(nc + 1) * SIDE - w])]
                    for h in hs:
                        for w in ws:
                            got = _place(patches, h, w)
                            if got is not None:
                                sols.append((got[1], h, w, got[0]))
    if not sols:
        raise AdapterError("no patch layout reproduces the region")
    sols.sort(key=lambda s: -s[0])
    if sols[0][0] == 0 or (len(sols) > 1 and sols[1][0] == sols[0][0]):
        raise AdapterError(f"region layout not pinned by overlaps: {[(s[1], s[2], s[0]) for s in sols[:3]]}")
    return sols[0][3], sols[0][0]


def iter_regions(root: Path, check: dict, cohorts: set[str], exclude_sources: set[str] = frozenset()
                 ) -> Iterator[tuple[str, np.ndarray, int]]:
    """(source region, RGB array, verified overlap pixels) of every region of `cohorts` (minus exclude_sources) in
    natural order, rebuilt from images.npy. The patches of a region must be stored in name order (-0000, -0001, ...)."""
    names, _ = check_release(root, check)
    by: dict[str, list[int]] = {}
    for i, n in enumerate(names):
        if cohort_of(n) in cohorts and source_of(n) not in exclude_sources:
            by.setdefault(source_of(n), []).append(i)
    images = np.load(root / "images.npy", mmap_mode="r")
    for src in sorted(by, key=lambda s: (cohort_of(s), int(s.split("_")[1]))):
        idx = by[src]
        if [int(names[i].split("-")[1]) for i in idx] != list(range(len(idx))):
            raise AdapterError(f"{src}: patches not stored in name order")
        region, verified = reconstruct_region(np.asarray(images[idx]))
        yield src, region, verified


# ---- official split (HoVer-Net conic generate_split.py, fold 0) ---------------------------------------------------
def approximate_mode(class_counts: np.ndarray, n_draws: int, rng: np.random.RandomState) -> np.ndarray:
    """scikit-learn 0.23.1 utils._approximate_mode (same operand order, same tie-breaking draws)."""
    continuous = n_draws * class_counts / class_counts.sum()
    floored = np.floor(continuous)
    need = int(n_draws - floored.sum())
    if need > 0:
        remainder = continuous - floored
        for value in np.sort(np.unique(remainder))[::-1]:
            (inds,) = np.where(remainder == value)
            add = min(len(inds), need)
            inds = rng.choice(inds, size=add, replace=False)
            floored[inds] += 1
            need -= add
            if need == 0:
                break
    return floored.astype(int)


def conic_split(names: list[str], seed: int = 5, n_splits: int = 10, train_size: float = 0.8, test_size: float = 0.2,
                fold: int = 0) -> dict[str, str]:
    """{source region: 'train' | 'val'} of split `fold` of StratifiedShuffleSplit(n_splits, train_size, test_size,
    random_state=seed).split(sorted unique sources, their cohort) as scikit-learn 0.23.1 computes it."""
    src = np.unique([source_of(n) for n in names])
    _, y = np.unique([s.split("_")[0] for s in src], return_inverse=True)
    n = len(src)
    n_test, n_train = ceil(test_size * n), floor(train_size * n)
    classes, yi = np.unique(y, return_inverse=True)
    counts = np.bincount(yi)
    if counts.min() < 2 or n_train < len(classes) or n_test < len(classes):
        raise AdapterError("split recipe: too few source regions per cohort")
    cidx = np.split(np.argsort(yi, kind="mergesort"), np.cumsum(counts)[:-1])
    rng = np.random.RandomState(seed)
    for k in range(n_splits):
        n_i = approximate_mode(counts, n_train, rng)
        t_i = approximate_mode(counts - n_i, n_test, rng)
        train, test = [], []
        for i in range(len(classes)):
            perm = cidx[i].take(rng.permutation(counts[i]), mode="clip")
            train.extend(perm[:n_i[i]])
            test.extend(perm[n_i[i]:n_i[i] + t_i[i]])
        train, test = rng.permutation(train), rng.permutation(test)
        if k == fold:
            out = {str(src[j]): "train" for j in train}
            out.update({str(src[j]): "val" for j in test})
            if len(out) != n:
                raise AdapterError("split recipe left source regions unassigned")
            return out
    raise AdapterError(f"split fold {fold} >= n_splits {n_splits}")


# ---- PanNuke provenance -------------------------------------------------------------------------------------------
def load_provenance(name: str | None, want: str | None) -> dict[str, str]:
    """{patch name: verdict} from data_engine/fetch_lists/<name>, verified against its pinned sha256."""
    if not name or not want:
        raise AdapterError("adapter_args.pannuke_provenance and pannuke_provenance_sha256 are required")
    path = LIST_DIR / name
    if Path(name).name != name or not path.is_file():
        raise AdapterError(f"{path} is missing or not a file name in data_engine/fetch_lists/")
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != want:
        raise AdapterError(f"{path.name}: sha256 {digest} != adapter_args.pannuke_provenance_sha256 {want}; update "
                           "lizard.yaml and rebuild the compact cache")
    patches = json.loads(data)["patches"]
    bad = {v["verdict"] for v in patches.values()} - PANNUKE_VERDICTS
    if bad:
        raise AdapterError(f"{path.name}: unknown verdicts {sorted(bad)}")
    return {k: v["verdict"] for k, v in patches.items()}


# ---- instances and windows ---------------------------------------------------------------------------------------
@dataclass
class Inst:
    cls: int
    x0: int                  # [x0, x1) x [y0, y1): bounding box in patch pixels
    y0: int
    x1: int
    y1: int
    mask: np.ndarray         # bool, the instance's pixels inside its box
    area: int                # pixels in the patch
    border: bool             # touches the patch border (cut by it: true extent unknown)

    def pixels_in(self, win: Window) -> int:
        x, y, w, h = win
        cx0, cy0, cx1, cy1 = max(self.x0, x), max(self.y0, y), min(self.x1, x + w), min(self.y1, y + h)
        if cx1 <= cx0 or cy1 <= cy0:
            return 0
        return int(self.mask[cy0 - self.y0:cy1 - self.y0, cx0 - self.x0:cx1 - self.x0].sum())

    def box_in(self, win: Window) -> list[float]:
        """[x, y, w, h] in window pixels: the extent of the instance's pixels inside the window."""
        x, y, w, h = win
        cx0, cy0, cx1, cy1 = max(self.x0, x), max(self.y0, y), min(self.x1, x + w), min(self.y1, y + h)
        m = self.mask[cy0 - self.y0:cy1 - self.y0, cx0 - self.x0:cx1 - self.x0] if cx1 > cx0 and cy1 > cy0 else None
        if m is None or not m.any():
            raise AdapterError("box requested for an instance with no pixel inside the window")
        rows, cols = np.nonzero(m.any(1))[0], np.nonzero(m.any(0))[0]
        return [float(cx0 + cols[0] - x), float(cy0 + rows[0] - y), float(cols[-1] - cols[0] + 1),
                float(rows[-1] - rows[0] + 1)]


def instances(inst: np.ndarray, cls: np.ndarray) -> list[Inst]:
    """Every instance of a patch's label pair; raises unless ids and classes are consistent."""
    if ((inst > 0) != (cls > 0)).any():
        raise AdapterError("instance map and class map disagree on foreground pixels")
    if int(cls.max(initial=0)) > 6:
        raise AdapterError(f"class value {int(cls.max())} outside 0..6")
    out = []
    for k, sl in enumerate(ndimage.find_objects(inst.astype(np.int32)), start=1):
        if sl is None:
            continue
        m = inst[sl] == k
        values = np.unique(cls[sl][m])
        if len(values) != 1 or values[0] == 0:
            raise AdapterError(f"instance {k} carries class values {values.tolist()}")
        ys, xs = sl
        out.append(Inst(int(values[0]), xs.start, ys.start, xs.stop, ys.stop, m, int(m.sum()),
                        xs.start == 0 or ys.start == 0 or xs.stop == inst.shape[1] or ys.stop == inst.shape[0]))
    return out


def label_map(insts: list[Inst], shape: tuple[int, int], min_area: int) -> np.ndarray:
    lm = np.zeros(shape, np.uint8)
    for n in insts:
        lm[n.y0:n.y1, n.x0:n.x1][n.mask] = n.cls if n.area >= min_area else IGNORE
    return lm


def candidate_windows(side: int, sizes: list[int], stride: int) -> list[Window]:
    out = set()
    for s in sizes:
        s = min(int(s), side)
        pos = list(range(0, side - s + 1, stride))
        if pos[-1] != side - s:
            pos.append(side - s)
        out.update((x, y, s, s) for y in pos for x in pos)
    return sorted(out)


def window_iou(a: Window, b: Window) -> float:
    iw = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    ih = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


def boxed_in_window(insts: list[Inst], win: Window, in_frac: float, out_frac: float, max_count: int) -> list[int] | None:
    """Indices of the instances boxed in the window, or None when the window is not usable: an instance cut by the patch
    border reaches into it, an instance is cut ambiguously (inside by more than out_frac and less than in_frac), or more
    than max_count would be boxed. `insts` holds one class's instances of >= min_area px."""
    x, y, w, h = win
    boxed = []
    for i, n in enumerate(insts):
        if n.x1 <= x or n.x0 >= x + w or n.y1 <= y or n.y0 >= y + h:
            continue
        if n.border:
            if n.pixels_in(win):
                return None
            continue
        if n.x0 >= x and n.y0 >= y and n.x1 <= x + w and n.y1 <= y + h:
            boxed.append(i)
        else:
            f = n.pixels_in(win) / n.area
            if f >= in_frac:
                boxed.append(i)
            elif f > out_frac:
                return None
        if len(boxed) > max_count:
            return None
    return boxed if boxed else None


def select_windows(insts: list[Inst], cands: list[Window], rng: random.Random, p: dict) -> list[tuple[Window, list[int]]]:
    """Seeded choice of windows for ONE class: seeds are its instances not cut by the patch border, in random order; for a
    seed, the candidates that hold its box at least `margin` px from every window edge (less toward the patch border)
    are tried largest size first, at most max_tries of each size in random order; the first usable one that boxes the
    seed and has IoU <= max_iou against the kept windows is kept. At most max_per_patch windows, max_seeds seeds."""
    seeds = [i for i, n in enumerate(insts) if not n.border]
    rng.shuffle(seeds)
    chosen: list[tuple[Window, list[int]]] = []
    covered: set[int] = set()
    margin = int(p["margin"])
    for s in seeds[:int(p["max_seeds"])]:
        if len(chosen) >= int(p["max_per_patch"]):
            break
        if s in covered:
            continue
        n = insts[s]
        ml, mt, mr, mb = min(margin, n.x0), min(margin, n.y0), min(margin, SIDE - n.x1), min(margin, SIDE - n.y1)
        fits = [c for c in cands if c[0] <= n.x0 - ml and c[1] <= n.y0 - mt and c[0] + c[2] >= n.x1 + mr
                and c[1] + c[3] >= n.y1 + mb]
        order = []
        for size in sorted({c[2] for c in fits}, reverse=True):
            same = [c for c in fits if c[2] == size]
            rng.shuffle(same)
            order += same[:int(p["max_tries"])]
        for win in order:
            if any(window_iou(win, c) > float(p["max_iou"]) for c, _ in chosen):
                continue
            boxed = boxed_in_window(insts, win, float(p["in_frac"]), float(p["out_frac"]), int(p["max_count"]))
            if boxed is None or s not in boxed:
                continue
            chosen.append((win, boxed))
            covered.update(boxed)
            break
    return chosen


def count_window_ok(insts: list[Inst], win: Window, min_frac: float, min_area: int) -> tuple[int, bool]:
    """(number of instances with any pixel in the window, whether every one of them shows >= min_frac of its patch pixels
    and >= min_area pixels inside it). `insts` holds one class's instances (all sizes)."""
    touching = [(n, n.pixels_in(win)) for n in insts]
    touching = [(n, k) for n, k in touching if k > 0]
    return len(touching), all(k >= min_area and k >= min_frac * n.area for n, k in touching)


# ---- records ---------------------------------------------------------------------------------------------------
def _save_atomic(img: Image.Image, path: Path, **kw) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp{path.suffix}")
    img.save(tmp, **kw)
    os.replace(tmp, path)


def _check_args(ctx: Context) -> dict:
    a = ctx.args
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    class_map = {int(k): v for k, v in (a.get("class_map") or {}).items()}
    if sorted(class_map) != [1, 2, 3, 4, 5, 6] or set(class_map.values()) != natives:
        raise AdapterError(f"class_map {class_map} must map 1..6 onto the registry natives {sorted(natives)}")
    if [class_map[i] for i in range(1, 7)] != COUNT_COLUMNS:
        raise AdapterError("class_map order must follow the counts.csv columns (CoNIC class ids 1..6)")
    cohorts = dict(a.get("cohorts") or {})
    if set(cohorts) != KNOWN_COHORTS or not set(cohorts.values()) <= {"keep", "exclude"}:
        raise AdapterError(f"adapter_args.cohorts must say keep or exclude for exactly {sorted(KNOWN_COHORTS)}")
    keep_verdicts = set(a.get("pannuke_keep_verdicts") or [])
    if not keep_verdicts <= PANNUKE_VERDICTS - {"exclude:unknown_cell"}:
        raise AdapterError(f"pannuke_keep_verdicts {sorted(keep_verdicts)}: unknown verdict, or one that may hold Fold 3")
    if float(a.get("holdout_frac", 0.08)) != 0.0:
        raise AdapterError("lizard: holdout_frac must be 0 (overlap-prone set; holdout policy)")
    box = {**BOX_DEFAULTS, **(a.get("box_windows") or {})}
    if not 1 <= int(box["max_count"]) <= 10:
        raise AdapterError("box_windows.max_count must be 1..10 (K = 10, docs/compliance.md section 7)")
    if not 1 <= int(a.get("count_max", 10)) <= 10:
        raise AdapterError("count_max must be 1..10")
    risk = dict(a.get("source_risk_overrides") or {})
    differ = {pat: v for pat, v in risk.items() if v != ctx.entry.get("mmbu_source_risk")}
    if differ:
        raise AdapterError(f"source_risk_overrides {differ} differ from the entry's mmbu_source_risk "
                           f"{ctx.entry.get('mmbu_source_risk')!r}: shard samples carry the entry-level value "
                           "(data_engine/tasks/build.py), so a different record-level value would never reach them")
    return {"class_map": class_map, "cohorts": cohorts, "keep_verdicts": keep_verdicts, "box": box, "risk": risk}


def link_groups(sources: set[str], links: list[list[str]]) -> dict[str, str]:
    """{source region: group}: a region's own name, or the smallest name of the regions linked to it (union-find over
    adapter_args.group_links: regions that share pixels, e.g. two GlaS images cut from one visual field with overlap)."""
    parent = {s: s for s in sources}

    def find(s: str) -> str:
        while parent[s] != s:
            parent[s] = parent[parent[s]]
            s = parent[s]
        return s
    for link in links:
        missing = set(link) - sources
        if missing or len(link) < 2:
            raise AdapterError(f"group_links entry {link}: needs >= 2 regions of the release (missing {sorted(missing)})")
        for other in link[1:]:
            ra, rb = find(link[0]), find(other)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    return {s: find(s) for s in sources}


def decide(name: str, cfg: dict, exclude_sources: set[str], provenance: dict[str, str], pannuke_cohorts: set[str]) -> str | None:
    """None when the patch is used, else the skip reason. From the name alone (no pixel is read)."""
    cohort, source = cohort_of(name), source_of(name)
    if cfg["cohorts"].get(cohort) != "keep":
        return f"cohort_excluded:{cohort}"
    if source in exclude_sources:
        return "official_test_image_of_source"
    if cohort in pannuke_cohorts:
        verdict = provenance.get(name)
        if verdict is None:
            raise AdapterError(f"{name}: no PanNuke provenance verdict (every {cohort} patch must be listed)")
        if verdict not in cfg["keep_verdicts"]:
            return f"pannuke:{verdict}"
    return None


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    cfg = _check_args(ctx)
    root = ctx.raw / a.get("release_dir", RELEASE)
    names, counts = check_release(root, a["release_check"])
    for name in names:
        if cohort_of(name) not in KNOWN_COHORTS | TEST_COHORTS:
            raise AdapterError(f"{name}: unknown Lizard cohort {cohort_of(name)!r}")
    rec = a["split_recipe"]
    names_known = [n for n in names if cohort_of(n) in KNOWN_COHORTS]      # the recipe ran on the training release
    split_of = conic_split(names_known, int(rec["seed"]), int(rec["n_splits"]), float(rec["train_size"]),
                           float(rec["test_size"]), int(rec["fold"]))
    pinned = set(a.get("split_valid_sources") or [])
    if pinned != {s for s, v in split_of.items() if v == "val"}:
        raise AdapterError("the split recipe no longer reproduces adapter_args.split_valid_sources")
    exclude_sources = set(a.get("exclude_sources") or [])
    unknown = exclude_sources - {source_of(n) for n in names}
    if unknown:
        raise AdapterError(f"exclude_sources not in the release: {sorted(unknown)}")
    provenance = load_provenance(a.get("pannuke_provenance"), a.get("pannuke_provenance_sha256"))
    pannuke_cohorts = set(a.get("pannuke_cohorts") or [])
    listed = {n for n in names if cohort_of(n) in pannuke_cohorts}
    if set(provenance) != listed:
        raise AdapterError("pannuke_provenance must list exactly the patches of pannuke_cohorts")
    group_of = link_groups({source_of(n) for n in names_known}, list(a.get("group_links") or []))
    for s, g in group_of.items():
        if split_of[s] != split_of[g]:
            raise AdapterError(f"linked regions {s} and {g} fall in different official splits")
    risk = cfg["risk"]
    images = labels = None
    for i, name in enumerate(names):
        cohort = cohort_of(name)
        if cohort in TEST_COHORTS:
            ctx.usable("test")                          # counted as skipped_split:test; never read
            continue
        why = decide(name, cfg, exclude_sources, provenance, pannuke_cohorts)
        if why:
            ctx.stats[f"skip:{why}"] += 1
            continue
        split = split_of[source_of(name)]
        if not ctx.usable(split):
            continue
        if images is None:
            images = np.load(root / "images.npy", mmap_mode="r")
            labels = np.load(root / "labels.npy", mmap_mode="r")
        extra = {}
        for pat, value in risk.items():
            if fnmatch.fnmatchcase(source_of(name), pat):
                extra["mmbu_source_risk"] = value
        yield from _patch_records(ctx, cfg, name, i, np.asarray(images[i]), np.asarray(labels[i]), counts[i], split,
                                  group_of[source_of(name)], extra)


def _patch_records(ctx: Context, cfg: dict, name: str, index: int, rgb: np.ndarray, lab: np.ndarray, counts_row: np.ndarray,
                   split: str, group: str, extra: dict) -> Iterator[dict]:
    a = ctx.args
    class_map = cfg["class_map"]
    min_area = int(a.get("min_area", 10))
    quality = int(a.get("jpeg_quality", 95))
    insts = instances(lab[..., 0], lab[..., 1])
    ctx.stats["patches_read"] += 1
    ctx.stats["instances"] += len(insts)
    der = ctx.raw / "_derived"
    source = source_of(name)
    common = {"cohort": cohort_of(name), "source_image": source, "patch": name, "patch_index": index,
              "group_override": group, **extra}

    def image(win: Window, sub: str) -> Path:
        x, y, w, h = win
        path = der / f"{sub}_q{quality}" / (f"{name}.jpg" if (w, h) == (SIDE, SIDE) else f"{name}_{x}_{y}_{w}_{h}.jpg")
        if not path.exists():
            _save_atomic(Image.fromarray(np.ascontiguousarray(rgb[y:y + h, x:x + w])), path, quality=quality, subsampling=0)
        return path

    # mask: the whole patch
    lm = label_map(insts, lab.shape[:2], min_area)
    present = sorted(class_map[c] for c in class_map if (lm == c).any())     # sorted names, as compact --verify compares
    if present:
        mpath = der / f"labelmaps_ma{min_area}" / f"{name}.png"
        _save_atomic(Image.fromarray(lm), mpath)
        ctx.stats["records:mask"] += 1
        yield ctx.record(image((0, 0, SIDE, SIDE), "patches"), f"{name}#mask", split, labels=present, mask=str(mpath),
                         mask_values={str(c): class_map[c] for c in sorted(class_map) if class_map[c] in present},
                         mask_labels=present, size=[SIDE, SIDE], window=[0, 0, SIDE, SIDE], record_kind="mask", **common)
    else:
        ctx.stats["skip:mask_without_nuclei"] += 1
    by_class = {c: [n for n in insts if n.cls == c] for c in class_map}
    # count: the counts.csv window
    count_max, min_frac = int(a.get("count_max", 10)), float(a.get("count_min_frac", 0.5))
    for c in sorted(class_map):
        n_touch, clear = count_window_ok(by_class[c], COUNT_WINDOW, min_frac, min_area)
        if n_touch != int(counts_row[c - 1]):
            raise AdapterError(f"{name}: counts.csv {class_map[c]} = {int(counts_row[c - 1])}, labels.npy gives {n_touch}")
        if not 1 <= n_touch <= count_max:
            continue
        if not clear:
            ctx.stats[f"count_skip_partial:{class_map[c]}"] += 1
            continue
        ctx.stats["records:count"] += 1
        yield ctx.record(image(COUNT_WINDOW, "count224"), f"{name}#count:{class_map[c]}", split, labels=[class_map[c]],
                         count=n_touch, count_label=class_map[c], size=[COUNT_WINDOW[2], COUNT_WINDOW[3]],
                         window=list(COUNT_WINDOW), record_kind="count", **common)
    # boxes: per-class windows with the complete set of <= max_count nuclei
    box = cfg["box"]
    cands = candidate_windows(SIDE, [int(s) for s in box["sizes"]], int(box["stride"]))
    for c in sorted(class_map):
        cand_insts = [n for n in by_class[c] if n.area >= min_area]
        if not cand_insts:
            continue
        rng = random.Random(f"{name}|{class_map[c]}")
        for win, boxed in select_windows(cand_insts, cands, rng, box):
            x, y, w, h = win
            boxes = [cand_insts[j].box_in(win) for j in boxed]
            ctx.stats["records:boxes"] += 1
            yield ctx.record(image(win, "windows"), f"{name}#{class_map[c]}@{x},{y},{w},{h}", split,
                             labels=[class_map[c]], boxes=boxes, box_labels=[class_map[c]] * len(boxes),
                             detection_ok=True, size=[w, h], window=list(win), record_kind="boxes", **common)
