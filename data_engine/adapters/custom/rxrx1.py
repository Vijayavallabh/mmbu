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
convert_tensor_to_rgb with the default RGB_MAP and vmax 255), reimplemented here (never run) and bit-identical to it:
for channel c with colour rgb_c and range [lo_c, hi_c], x_c = (t_c / 255) / ((hi_c - lo_c) / 255) + lo_c / 255, clipped
at 1; the channel's RGB contribution is int(x_c * rgb_c) per component (truncated); the six contributions are summed and
clipped at 255 (no division by the channel count). Colours and ranges: w1 Hoechst (nuclei) [19, 0, 249], [0, 51];
w2 concanavalin A (ER) [42, 255, 31], [0, 107]; w3 phalloidin (actin) [255, 0, 25], [0, 64]; w4 SYTO 14 (nucleoli, RNA)
[45, 255, 252], [0, 191]; w5 MitoTracker (mitochondria) [250, 0, 253], [0, 89]; w6 agglutinin (Golgi) [254, 255, 40],
[0, 191]. So a channel saturates at 255 / (hi - lo) times its 8-bit value, and overlapping stains add up. Each channel
must be an 8-bit grey 512 x 512 PNG (a site with any other channel is skipped as skip:render_error:<error>). The
composite is written once, by atomic rename, as an RGB PNG (lossless, so data_engine.compact copies its bytes) to
<raw>/_derived/composite_v<RENDER_VERSION>/<experiment>/Plate<plate>/<well>_s<site>.png; an existing file is reused.
Bump RENDER_VERSION after any change to the pixels. Sites are rendered by a process pool (adapter_args.workers, capped
at 6: the node is shared), CHUNK sites per job, and yielded in site order.

Records: one per training site, in (experiment, plate, well, site) order: labels [cell type], size [512, 512], relpath
'rxrx1/images/<experiment>/Plate<plate>/<well>_s<site>#composite_w1-w6' (the common prefix of the site's six files plus
the derivation), group = experiment, plus site_id, experiment, plate, well and site. Paths and these fields name the
experiment, and with it the cell type: they are provenance only and never reach a prompt (registry adapter_args.never_use).
Stats: records:<experiment>, class_split:<label>:<train|holdout>, holdout_experiment:<experiment>, metadata_rows and the
experiment counts per split.
"""
from __future__ import annotations

import csv
import hashlib
import itertools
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
RENDER_VERSION = 1        # part of the derived folder name; bump after any change to the composite pixels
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


def render_site(paths: list[str], out: str) -> list[int]:
    """Composite of one site written once to `out` (atomic rename); returns [width, height]. An existing file is
    complete (files appear only by rename) and is reused."""
    dst = Path(out)
    if dst.is_file():
        with Image.open(dst) as im:
            return list(im.size)
    chans = []
    for p in paths:
        with Image.open(p) as im:
            if im.mode != "L" or im.size != (SIDE, SIDE):
                raise AdapterError(f"{Path(p).name}: {im.mode} {im.size[0]}x{im.size[1]}, expected L {SIDE}x{SIDE}")
            chans.append(np.asarray(im))
    rgb = composite(chans)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    try:
        Image.fromarray(rgb).save(tmp, format="PNG")
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)
    return [rgb.shape[1], rgb.shape[0]]


def _render_chunk(jobs: list[tuple[list[str], str]]) -> list[tuple[list[int] | None, str | None]]:
    out = []
    for paths, dst in jobs:
        try:
            out.append((render_site(paths, dst), None))
        except Exception as e:              # one unreadable site must not stop the dataset; it is counted
            out.append((None, type(e).__name__))
    return out


def _run(chunks: list[list[tuple[list[str], str]]], workers: int):
    """_render_chunk results in chunk order; at most 2 x workers chunks in flight, the rest cancelled on early exit."""
    if workers <= 1:
        for c in chunks:
            yield _render_chunk(c)
        return
    ex = ProcessPoolExecutor(max_workers=workers)
    try:
        it = iter(chunks)
        pending = deque(ex.submit(_render_chunk, c) for c in itertools.islice(it, 2 * workers))
        while pending:
            res = pending.popleft().result()
            nxt = next(it, None)
            if nxt is not None:
                pending.append(ex.submit(_render_chunk, nxt))
            yield res
    finally:
        ex.shutdown(wait=True, cancel_futures=True)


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
    chunks = [[(it[7], it[8]) for it in items[i:i + CHUNK]] for i in range(0, len(items), CHUNK)]
    results = itertools.chain.from_iterable(_run(chunks, workers))
    for exp in sorted(held):
        ctx.stats[f"holdout_experiment:{exp}"] = 1
    for (row, exp, plate, well, site, label, rel, _, dst), (size, err) in zip(items, results):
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
