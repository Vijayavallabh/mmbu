"""RxRx1 adapter (registry entry rxrx1_cell_type, download_group rxrx1): the cell type (HEPG2, HUVEC, RPE or U2OS) of a
six-channel Cell Painting-style fluorescence site, shown as one false-colour RGB composite per site.

Layout (archive central directory checked 2026-10-24 before the download and again on the local archive before
extraction; on disk 2026-10-25) under <raw> = /home/prachh/work/mmbu/raw/rxrx1:
  rxrx1/metadata.csv (from rxrx1-metadata.zip; byte-identical to <raw>/_precheck/metadata.csv, the copy read before the
      images were downloaded; sha256 pinned in adapter_args.metadata_sha256): 125,510 site rows with columns site_id,
      well_id, cell_type, dataset, experiment, plate, well, site, well_type, sirna, sirna_id. 81,224 rows have
      dataset == 'train' (33 experiments: HEPG2-01..07, HUVEC-01..16, RPE-01..07, U2OS-01..03) and 44,286 'test'
      (18 experiments: HEPG2-08..11, HUVEC-17..24, RPE-08..11, U2OS-04..05). Each experiment has one dataset value and
      one cell type, which equals the experiment-name prefix; 4 plates per experiment, 2 sites (s1, s2) in each of the
      40,612 training wells; site_id = '<experiment>_<plate>_<well>_<site>'.
  rxrx1/images/<experiment>/Plate<plate>/<well>_s<site>_w<channel>.png (from rxrx1-images.zip): channels w1..w6 of a
      site, each a 512 x 512 8-bit grey PNG (README: 'All six channels (w1 - w6) make up a single image of a given
      site'). Only the 33 training experiments are on disk (487,344 PNGs, 32.1 GB). The 18 test experiment folders
      were never written: fetch_config.yaml rxrx1.extract.exclude, checked against the zip's central directory and
      metadata.csv by data_engine/fetch_lists/rxrx1_split.py (265,716 test PNGs and 90 test folder entries excluded,
      487,344 training PNGs written; the archive was deleted after extraction). The raw files were released on
      2026-11-27 (verified RENDER_VERSION 1 cache) and the same 487,344 training members re-fetched on 2026-11-30 by
      HTTP range requests on the approved archive (rxrx1_split.py --fetch-train: CRC-checked against its central
      directory, no byte of a test experiment requested; per-plate fetch states in <raw>/_fetch/); rendered with
      RENDER_VERSION 1 they give back every composite of that cache pixel for pixel.
  rxrx1/README.md and rxrx1/LICENSE: documentation, not read here.

Splits: the split of a row is its metadata.csv column dataset ('train' | 'test'), decided before any file of the site is
touched; test rows are counted (skipped_split:test) and their files are never opened. The rule lives here, not in
adapter_args, so a YAML edit can never turn test rows into training rows. Before any row is used, the experiment folder
NAMES under adapter_args.images_root are listed (names only, never their contents): a folder of a test experiment
raises (test material on disk; remove it, it must never be read), and so does a folder of an experiment metadata.csv
does not know. Every PNG on disk must belong to a training site (stat unreferenced_file otherwise).

Groups and holdout: group = experiment (registry split.group_key case_id): one experimental batch, i.e. 4 plates of one
cell type imaged at least a week apart from every other batch (arXiv:2301.05768 Section 2). The label is constant within
an experiment and batch effects are strong, so all sites, wells and plates of an experiment stay on one side. Core's
plain group hash would hold out HUVEC-01, HUVEC-09 and HUVEC-16 only (no HEPG2, RPE or U2OS), so the holdout is
label-stratified at the experiment level, as split.notes asks (one experiment per cell type): within each cell type the
training experiments are ordered by sha1('<download_group>::<experiment>') and the first max(1, round(holdout_frac * n))
go to holdout. With the default 0.08 that is HEPG2-02, HUVEC-09, RPE-05 and U2OS-03 (2,464 sites each). No other registry
entry holds RxRx1 images, so there is no holdout_namespace.

Labels: metadata.csv column cell_type verbatim ('HEPG2', 'HUVEC', 'RPE', 'U2OS' = the registry natives). It is
experimental metadata (one cell type per batch; rxrx.ai: 'Each batch represents a single cell type'), not a per-image
annotation. sirna, sirna_id and well_type are never labels. A value outside the natives is counted as unknown_label:<v>.
Class balance follows the number of experiments per cell type (HUVEC is about half of the training sites); nothing is
capped here, build_shards samples class-uniformly.

Images: the six channels are rendered with the RxRx1 visualisation of Recursion's rxrx1-utils (rxrx/io.py,
convert_tensor_to_rgb with vmax 255), reimplemented here (never run) and bit-identical to it for any channel ranges:
for channel c with colour rgb_c and range [lo_c, hi_c], x_c = (t_c / 255) / ((hi_c - lo_c) / 255) + lo_c / 255, clipped
at 1; the channel's RGB contribution is int(x_c * rgb_c) per component (truncated); the six contributions are summed and
clipped at 255 (no division by the channel count). Colours and standard ranges (RGB_MAP): w1 Hoechst (nuclei)
[19, 0, 249], [0, 51]; w2 concanavalin A (ER) [42, 255, 31], [0, 107]; w3 phalloidin (actin) [255, 0, 25], [0, 64];
w4 SYTO 14 (nucleoli, RNA) [45, 255, 252], [0, 191]; w5 MitoTracker (mitochondria) [250, 0, 253], [0, 89]; w6 agglutinin
(Golgi) [254, 255, 40], [0, 191]. So a channel saturates at 255 / (hi - lo) times its 8-bit value, and overlapping stains
add up. RENDER_VERSION 1 (2026-10-25) used these fixed ranges for every site: two HepG2 batches (HEPG2-01, HEPG2-02),
whose channels are 3.8 to 14 times brighter than the median plate in five of the six stains, then blow out, and a
saturated field marks HepG2 (registry adapter_args.quirks). RENDER_VERSION 2 (2026-11-30) keeps the colours and the
formula and sets the ranges per plate (plate_rgb_map): channel c's range top on plate p is round(hi_c * g_pc, 3) with
lower bound 0, where the gain g_pc = Q_pc / NORM_REF_c (clamped to GAIN_LIMITS), Q_pc is the NORM_Q-th percentile of
that channel's 8-bit values pooled over all training sites of the plate (plate_stats) and NORM_REF_c the median Q_pc of
the train-side plates. A plate of reference brightness renders exactly as the standard view; a uniformly brighter or
dimmer plate (a batch effect of staining or exposure) is scaled back to it before compositing, and the sites of a plate
keep their relative brightness. The statistics use pixels only (no label, no other plate). They are kept, by atomic
rename, as <derived>/plate_stats/<experiment>_Plate<plate>.json (pooled 256-bin histograms, render_params(), gains and
range tops), so every composite of a plate uses the same ranges; a rerun reuses them and raises if they were computed
from other sites or under other render parameters. Each channel must be an 8-bit grey 512 x 512 PNG (a site with any
other channel is skipped as skip:render_error:<error> and left out of its plate's statistics). The composite is written
once, by atomic rename, as an RGB PNG (lossless, so data_engine.compact copies its bytes) to
<raw>/_derived/composite_v<RENDER_VERSION>/<experiment>/Plate<plate>/<well>_s<site>.png; an existing file is reused.
Bump RENDER_VERSION after any change to the pixels (NORM_Q, NORM_REF, GAIN_LIMITS, RGB_MAP or the formula). Plate
statistics and sites are computed by a process pool (adapter_args.workers, capped at 6: the node is shared), one plate
or CHUNK sites per job, and records are yielded in site order.

Records: one per training site, in (experiment, plate, well, site) order: labels [cell type], size [512, 512], relpath
'rxrx1/images/<experiment>/Plate<plate>/<well>_s<site>#composite_w1-w6' (the common prefix of the site's six files plus
the derivation), group = experiment, plus site_id, experiment, plate, well and site. Paths and these fields name the
experiment, and with it the cell type: they are provenance only and never reach a prompt (registry adapter_args.never_use).
Stats: records:<experiment>, class_split:<label>:<train|holdout>, holdout_experiment:<experiment>, metadata_rows, the
experiment counts per split, plate_stats_computed (plates whose statistics this run computed) and
range_clamped:<experiment>/Plate<plate>:w<channel>.
"""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
import os
import re
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import DEFAULT_HOLDOUT_FRAC, AdapterError, Context
from data_engine.guard import assert_not_quarantined

CHANNELS = (1, 2, 3, 4, 5, 6)
# rxrx1-utils rxrx/io.py RGB_MAP (https://github.com/recursionpharma/rxrx1-utils, read 2026-10-24): channel ->
# (display colour, intensity range mapped onto [0, 1]).
RGB_MAP = {1: ((19, 0, 249), (0, 51)), 2: ((42, 255, 31), (0, 107)), 3: ((255, 0, 25), (0, 64)),
           4: ((45, 255, 252), (0, 191)), 5: ((250, 0, 253), (0, 89)), 6: ((254, 255, 40), (0, 191))}
VMAX = 255                # convert_tensor_to_rgb default (8-bit channels)
SIDE = 512                # README: 'The images are 512x512 8-bit png files'
RENDER_VERSION = 2        # part of the derived folder name; bump after any change to the composite pixels
# Per-plate gain normalisation (RENDER_VERSION 2; registry adapter_args.render): a channel's range top on a plate is
# hi_c * Q_pc / NORM_REF_c, where Q_pc is the NORM_Q-th percentile of all 8-bit values of that channel over every
# training site of the plate and NORM_REF_c the median Q_pc of the 116 train-side plates (the 4 holdout experiments
# excluded), rounded to 0.01: measured 2026-11-30 on all 81,224 training sites. NORM_Q 98 lies inside the stained
# structures of every plate and below the top tail of the two bright HepG2 batches, which raw 8-bit clipping (up to
# 0.4% of a channel's pixels at 255) compresses: normalised at q99.5 they would still clip more than any other batch.
NORM_Q = 98.0
NORM_REF = {1: 23.84, 2: 51.91, 3: 23.44, 4: 27.11, 5: 12.16, 6: 20.04}
# Q_pc / NORM_REF_c is clamped to GAIN_LIMITS (counted as range_clamped:<experiment>/Plate<plate>:w<c>). Measured gains:
# 0.39 (HUVEC-05 plate 3, w2) to 14.4 (HEPG2-01 plate 4, w5); no plate comes near the limits.
GAIN_LIMITS = (1 / 32, 32.0)
MAX_WORKERS = 6           # the node is shared
CHUNK = 64                # sites per pool job
META_COLUMNS = ("site_id", "cell_type", "dataset", "experiment", "plate", "well", "site")
SPLIT_VALUES = ("train", "test")
EXPERIMENT = re.compile(r"^(?P<cell>[A-Z0-9]+)-(?P<n>\d{2})$")
WELL = re.compile(r"^[A-Z]\d{2}$")
NUMBER = re.compile(r"^[0-9]{1,4}$")


# ---- pure helpers (unit-tested) ------------------------------------------------------------------------------------
def composite(channels: list[np.ndarray], channel_ids: Iterable[int] = CHANNELS, vmax: int = VMAX,
              rgb_map: dict = RGB_MAP) -> np.ndarray:
    """rxrx1-utils convert_tensor_to_rgb, vectorised: the same float64 operations in the same order (so the same
    truncations), for 8-bit channel arrays of one shape. Returns an (h, w, 3) uint8 array."""
    channel_ids = tuple(channel_ids)
    if len(channels) != len(channel_ids) or not channels:
        raise AdapterError(f"rxrx1: {len(channels)} channel arrays for channels {channel_ids}")
    shape = channels[0].shape
    acc = np.zeros(shape + (3,), dtype=np.int64)
    for ch, t in zip(channel_ids, channels):
        if t.dtype != np.uint8 or t.shape != shape or t.ndim != 2:
            raise AdapterError(f"rxrx1: channel w{ch} is {t.dtype} {t.shape}, expected uint8 {shape}")
        rgb, (lo, hi) = rgb_map[ch]
        x = (t / vmax) / ((hi - lo) / 255) + lo / 255
        x = np.where(x > 1.0, 1.0, x)
        acc += (x[..., None] * np.asarray(rgb, dtype=np.int64)).astype(np.int64)
    return np.where(acc > 255, 255, acc).astype(np.uint8)


def percentile(hist, q: float) -> float:
    """q-th percentile (0 < q <= 100) of the 8-bit values counted in a 256-bin histogram, interpolated inside the
    integer bin that holds it (the values of bin k spread evenly over [k, k + 1)), so that a plate's brightness is not
    quantised to whole 8-bit steps."""
    h = np.asarray(hist, dtype=np.float64)
    if h.shape != (256,) or h.min() < 0 or h.sum() <= 0 or not 0 < q <= 100:
        raise AdapterError(f"rxrx1: percentile {q} of a histogram of shape {h.shape} and total {h.sum()}")
    c = np.cumsum(h)
    target = q / 100.0 * c[-1]
    k = int(np.searchsorted(c, target, side="left"))
    prev = c[k - 1] if k else 0.0
    return float(k + (target - prev) / h[k])


def plate_rgb_map(hists, q: float = NORM_Q, ref: dict = NORM_REF, rgb_map: dict = RGB_MAP,
                  limits: tuple[float, float] = GAIN_LIMITS) -> tuple[dict, list[int]]:
    """The rxrx1-utils RGB_MAP for one plate (RENDER_VERSION 2): every channel keeps its colour and lower bound 0, and
    its range top becomes round(hi_c * r, 3) with r = percentile(hists[c], q) / ref_c clamped to `limits`. A plate as
    bright as the reference plate keeps the standard ranges; a plate twice as bright gets twice the range top, so the
    same stain renders alike on both. Returns the map and the channels whose r was clamped."""
    out, clamped = {}, []
    for i, c in enumerate(CHANNELS):
        rgb, (lo, hi) = rgb_map[c]
        if lo != 0 or not ref.get(c):
            raise AdapterError(f"rxrx1: channel w{c} needs range bottom 0 and a reference brightness ({lo}, {ref.get(c)})")
        r = percentile(hists[i], q) / ref[c]
        rc = min(max(r, limits[0]), limits[1])
        if rc != r:
            clamped.append(c)
        out[c] = (rgb, (0, round(hi * rc, 3)))
    return out, clamped


def read_metadata(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = [{(k or "").strip(): (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f)]
    missing = [c for c in META_COLUMNS if rows and c not in rows[0]]
    if not rows or missing:
        raise AdapterError(f"rxrx1: {path.name}: {'no rows' if not rows else f'missing columns {missing}'}")
    return rows


def site_fields(row: dict) -> tuple[str, int, str, int]:
    """(experiment, plate, well, site) of a metadata row, validated (no path can escape the images root), with site_id
    cross-checked."""
    exp, well = row["experiment"], row["well"]
    if not (EXPERIMENT.match(exp) and WELL.match(well) and NUMBER.match(row["plate"]) and NUMBER.match(row["site"])):
        raise AdapterError(f"rxrx1: malformed metadata row {row.get('site_id')!r}")
    plate, site = int(row["plate"]), int(row["site"])
    if row["site_id"] != f"{exp}_{plate}_{well}_{site}":
        raise AdapterError(f"rxrx1: site_id {row['site_id']!r} does not match its experiment/plate/well/site")
    return exp, plate, well, site


def experiment_table(rows: list[dict]) -> dict[str, tuple[str, str]]:
    """experiment -> (dataset, cell_type). An experiment with several dataset values or cell types, a dataset value other
    than train/test, or a cell type that differs from the experiment-name prefix ('HUVEC-09' -> 'HUVEC') raises: the
    split and the label are per experiment."""
    seen: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for r in rows:
        seen[r["experiment"]].add((r["dataset"], r["cell_type"]))
    out = {}
    for exp, vals in sorted(seen.items()):
        m = EXPERIMENT.match(exp)
        if len(vals) != 1:
            raise AdapterError(f"rxrx1: experiment {exp!r} has several dataset/cell_type values {sorted(vals)}")
        ds, cell = next(iter(vals))
        if ds not in SPLIT_VALUES:
            raise AdapterError(f"rxrx1: experiment {exp!r} has dataset {ds!r} (expected train or test)")
        if m is None or m["cell"] != cell:
            raise AdapterError(f"rxrx1: experiment {exp!r} has cell_type {cell!r}, not its name prefix")
        out[exp] = (ds, cell)
    return out


def holdout_experiments(label_of: dict[str, str], key: str, frac: float) -> set[str]:
    """Label-stratified holdout of whole experiments: per label, the first max(1, round(frac * n)) experiments in
    sha1('<key>::<experiment>') order."""
    by_label: dict[str, list[str]] = defaultdict(list)
    for exp, lab in label_of.items():
        by_label[lab].append(exp)
    out: set[str] = set()
    for exps in by_label.values():
        exps.sort(key=lambda e: (hashlib.sha1(f"{key}::{e}".encode()).hexdigest(), e))
        out.update(exps[:max(1, round(frac * len(exps)))])
    return out


def site_order(row: dict) -> tuple[str, int, str, int]:
    """Sort key (experiment, plate, well, site) of a metadata row; a malformed number sorts first instead of raising
    (site_fields rejects it when the row is used)."""
    num = lambda v: int(v) if NUMBER.match(v) else -1                      # noqa: E731
    return row["experiment"], num(row["plate"]), row["well"], num(row["site"])


def channel_names(well: str, site: int) -> list[str]:
    return [f"{well}_s{site}_w{c}.png" for c in CHANNELS]


def load_channels(paths: list[str]) -> list[np.ndarray]:
    """The six channel PNGs of a site as uint8 arrays; each must be an 8-bit grey SIDE x SIDE image."""
    chans = []
    for p in paths:
        with Image.open(p) as im:
            if im.mode != "L" or im.size != (SIDE, SIDE):
                raise AdapterError(f"{Path(p).name}: {im.mode} {im.size[0]}x{im.size[1]}, expected L {SIDE}x{SIDE}")
            chans.append(np.asarray(im))
    return chans


def render_site(paths: list[str], out: str, rgb_map: dict = RGB_MAP) -> list[int]:
    """Composite of one site (with its plate's rgb_map) written once to `out` (atomic rename); returns [width, height].
    An existing file is complete (files appear only by rename) and is reused."""
    dst = Path(out)
    if dst.is_file():
        with Image.open(dst) as im:
            return list(im.size)
    rgb = composite(load_channels(paths), rgb_map=rgb_map)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    try:
        Image.fromarray(rgb).save(tmp, format="PNG")
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)
    return [rgb.shape[1], rgb.shape[0]]


def _render_chunk(jobs: list[tuple[list[str], str, dict]]) -> list[tuple[list[int] | None, str | None]]:
    out = []
    for paths, dst, rgb_map in jobs:
        try:
            out.append((render_site(paths, dst, rgb_map), None))
        except Exception as e:              # one unreadable site must not stop the dataset; it is counted
            out.append((None, type(e).__name__))
    return out


def _plate_hist(sites: list[list[str]]) -> tuple[list[list[int]], int, int]:
    """Pooled 256-bin histograms of each channel over the sites of one plate, with the counts of sites used and of
    unreadable sites (skipped here; their render fails and is counted as a render error)."""
    acc, ok, bad = np.zeros((len(CHANNELS), 256), np.int64), 0, 0
    for paths in sites:
        try:
            chans = load_channels(paths)
        except Exception:
            bad += 1
            continue
        for i, a in enumerate(chans):
            acc[i] += np.bincount(a.ravel(), minlength=256)
        ok += 1
    return acc.tolist(), ok, bad


def _run(fn, jobs: list, workers: int):
    """fn(job) results in job order; at most 2 x workers jobs in flight, the rest cancelled on early exit."""
    if workers <= 1:
        for j in jobs:
            yield fn(j)
        return
    ex = ProcessPoolExecutor(max_workers=workers)
    try:
        it = iter(jobs)
        pending = deque(ex.submit(fn, j) for j in itertools.islice(it, 2 * workers))
        while pending:
            res = pending.popleft().result()
            nxt = next(it, None)
            if nxt is not None:
                pending.append(ex.submit(fn, nxt))
            yield res
    finally:
        ex.shutdown(wait=True, cancel_futures=True)


def sites_sha1(site_ids: Iterable[str]) -> str:
    return hashlib.sha1("\n".join(sorted(site_ids)).encode()).hexdigest()


def render_params() -> dict:
    """Everything besides a plate's pixels that its ranges depend on (JSON-ready). Kept in every plate statistics file
    and compared when the file is reused, so composites rendered under other parameters are never mixed with new ones:
    a change here without a RENDER_VERSION bump raises instead of silently reusing old composites."""
    return {"render_version": RENDER_VERSION, "norm_q": NORM_Q, "norm_ref": {str(c): NORM_REF[c] for c in CHANNELS},
            "gain_limits": list(GAIN_LIMITS),
            "rgb_map": {str(c): [list(rgb), list(rng)] for c, (rgb, rng) in sorted(RGB_MAP.items())}}


def plate_stats(ctx: Context, plates: dict[tuple[str, int], list[tuple]], out_root: Path, workers: int) -> dict:
    """{(experiment, plate): pooled channel histograms} of every plate in `plates` (items as built in iter_records).
    Computed once per plate from all its training sites and kept, by atomic rename, as
    <out_root>/plate_stats/<experiment>_Plate<plate>.json next to the composites (with render_params() and, for the
    record, the plate's channel gains and range tops), so every composite of a plate uses the same ranges. A rerun
    reuses the file; one computed from another site list (the data changed) or under other render parameters raises."""
    folder = out_root / "plate_stats"
    params = render_params()
    out, todo = {}, []
    for (exp, plate), its in sorted(plates.items()):
        f = folder / f"{exp}_Plate{plate}.json"
        digest = sites_sha1(it[0]["site_id"] for it in its)
        if f.is_file():
            st = json.loads(f.read_text())
            if st.get("sites_sha1") != digest or st.get("params") != params:
                raise AdapterError(f"rxrx1: {f} was computed from other sites or under other render parameters "
                                   f"(RENDER_VERSION not bumped?); remove {out_root} to render again")
            out[(exp, plate)] = st["hist"]
            continue
        todo.append(((exp, plate), digest, [it[7] for it in its]))
    for ((exp, plate), digest, _), (hist, ok, bad) in zip(todo, _run(_plate_hist, [t[2] for t in todo], workers)):
        f = folder / f"{exp}_Plate{plate}.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        rec = {"plate": f"{exp}/Plate{plate}", "params": params, "sites": ok, "sites_unreadable": bad,
               "sites_sha1": digest, "hist": hist}
        if np.asarray(hist).sum(axis=1).all():
            rgb_map, _ = plate_rgb_map(hist)
            rec["gain"] = [round(percentile(hist[i], NORM_Q) / NORM_REF[c], 4) for i, c in enumerate(CHANNELS)]
            rec["range_top"] = [rgb_map[c][1][1] for c in CHANNELS]
        tmp = f.with_name(f".{f.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(rec))
        os.replace(tmp, f)
        ctx.stats["plate_stats_computed"] += 1
        out[(exp, plate)] = hist
    return out


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ---- entry point ---------------------------------------------------------------------------------------------------
def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    root_rel = str(a.get("images_root", "rxrx1/images")).strip("/")
    meta_path, images_root = ctx.raw / a.get("metadata_csv", "rxrx1/metadata.csv"), ctx.raw / root_rel
    for p in (ctx.raw, meta_path, images_root):
        assert_not_quarantined(p)
    pinned = a.get("metadata_sha256")
    if pinned and _sha256(meta_path) != pinned:
        raise AdapterError(f"rxrx1: {meta_path} differs from adapter_args.metadata_sha256 (the table decides the split)")
    rows = read_metadata(meta_path)
    table = experiment_table(rows)
    if not images_root.is_dir():
        raise AdapterError(f"rxrx1: images root {images_root} is missing")
    on_disk = sorted(p.name for p in images_root.iterdir())          # names only: nothing below them is listed yet
    test_dirs = [e for e in on_disk if table.get(e, ("",))[0] == "test"]
    if test_dirs:
        raise AdapterError(f"rxrx1: official test experiment folders on disk: {test_dirs} (never read; remove them)")
    unknown = [e for e in on_disk if e not in table]
    if unknown:
        raise AdapterError(f"rxrx1: folders under {root_rel} that metadata.csv does not list: {unknown[:5]}")
    ctx.stats["metadata_rows"] = len(rows)
    for ds in SPLIT_VALUES:
        ctx.stats[f"experiments:{ds}"] = sum(1 for d, _ in table.values() if d == ds)
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    label_col = a.get("label_col", "cell_type")
    key = (ctx.entry.get("source") or {}).get("download_group") or ctx.entry["id"]
    held = holdout_experiments({e: c for e, (d, c) in table.items() if d == "train"}, key,
                               float(a.get("holdout_frac", DEFAULT_HOLDOUT_FRAC)))
    out_root = ctx.raw / "_derived" / f"composite_v{RENDER_VERSION}"
    items, expected = [], set()
    for row in sorted(rows, key=site_order):
        split = table[row["experiment"]][0]                      # the row's dataset value (checked per experiment)
        if not ctx.usable(split):                                # test rows stop here, before any path is built
            continue
        exp, plate, well, site = site_fields(row)
        label = ctx.map_value(row[label_col])
        if label not in natives:
            ctx.stats[f"unknown_label:{label}"] += 1
            continue
        folder = images_root / exp / f"Plate{plate}"
        paths = [folder / n for n in channel_names(well, site)]
        expected.update(str(p) for p in paths)
        if not all(p.is_file() for p in paths):
            ctx.stats["skip:missing_channel"] += 1
            continue
        rel = f"{root_rel}/{exp}/Plate{plate}/{well}_s{site}#composite_w1-w6"
        dst = out_root / exp / f"Plate{plate}" / f"{well}_s{site}.png"
        items.append((row, exp, plate, well, site, label, rel, [str(p) for p in paths], str(dst)))
    for exp in on_disk:                                          # training folders only (test/unknown raised above)
        for dirpath, dirnames, filenames in os.walk(images_root / exp):
            dirnames.sort()
            ctx.stats["unreferenced_file"] += sum(1 for n in filenames if os.path.join(dirpath, n) not in expected)
    workers = max(1, min(MAX_WORKERS, int(a.get("workers", MAX_WORKERS))))
    plates: dict[tuple[str, int], list[tuple]] = defaultdict(list)
    for it in items:
        plates[(it[1], it[2])].append(it)
    maps: dict[tuple[str, int], dict | None] = {}
    for key, hist in plate_stats(ctx, plates, out_root, workers).items():
        if not np.asarray(hist).sum(axis=1).all():               # no readable site on the plate: nothing to scale by
            maps[key] = None
            continue
        maps[key], clamped = plate_rgb_map(hist)
        for c in clamped:
            ctx.stats[f"range_clamped:{key[0]}/Plate{key[1]}:w{c}"] += 1
    jobs = [(it[7], it[8], maps[(it[1], it[2])]) for it in items]
    chunks = [[j for j in jobs[i:i + CHUNK] if j[2] is not None] for i in range(0, len(jobs), CHUNK)]
    results = iter(itertools.chain.from_iterable(_run(_render_chunk, chunks, workers)))
    for exp in sorted(held):
        ctx.stats[f"holdout_experiment:{exp}"] = 1
    for (row, exp, plate, well, site, label, rel, _, dst) in items:
        if maps[(exp, plate)] is None:
            ctx.stats["skip:render_error:no_plate_stats"] += 1
            continue
        size, err = next(results)
        if err:
            ctx.stats[f"skip:render_error:{err}"] += 1
            continue
        side = "holdout" if exp in held else "train"
        rec = ctx.record(Path(dst), rel, "train", row=row, labels=[label], size=size, group_override=exp,
                         site_id=row["site_id"], experiment=exp, plate=plate, well=well, site=site)
        rec["split"] = side
        ctx.stats[f"records:{exp}"] += 1
        ctx.stats[f"class_split:{label}:{side}"] += 1
        yield rec
