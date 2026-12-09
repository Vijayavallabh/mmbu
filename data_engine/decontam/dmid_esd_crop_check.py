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
  uv run python -m data_engine.decontam.dmid_esd_crop_check calibrate     # (b) the cutoff, on DMID-ESD training images
  uv run python -m data_engine.decontam.dmid_esd_crop_check crop-match    # (c) gmai_val and gmai_test, counts only
  uv run python -m data_engine.decontam.dmid_esd_crop_check whole-image   # (e) the originals vs every reference set
  uv run python -m data_engine.decontam.dmid_esd_crop_check apply         # (d) + (e): training_exclude list and report
  (--workers: processes, at most 5 beside this one)

Before it: `uv run python -m data_engine.download dmid_esd_object_class` (bytes and md5 checked; the RAR extracted under
fetch_config dmid_esd) and readme.docx read (what the masks and label files hold). Tier B: numbers only, no image is
viewed or sent anywhere.

Why: the entry's 11,062 single-object crops ('sub-images') are cut from DMID-ESD's 366 original darkfield images, which
are the images of a benchmark source (registry needs_human (4)). A benchmark item shows a whole source image (resized,
the annotated area possibly marked), so whole-image hashes of a crop cannot meet it: the originals are matched instead,
and every crop of a matching original is dropped.

trace (a): each crop is located in its original by exact pixel comparison (numbers only). First through the label
files' boxes (any XML element with xmin / ymin / xmax / ymax children, e.g. Pascal VOC): the box and its neighbours under
the 0- / 1-based and exclusive / inclusive conventions, padded by 0..MAX_PAD px and clipped to the image, are compared
byte for byte with every crop of that size (RGB). A crop no box explains is searched in every original: its most varied
grey row is found with bytes.find and each hit is confirmed over the whole crop (RGB, exact). A crop found in several
originals (byte-identical originals) is linked to all of them, so it drops if any of them matches. A crop that is too
small or too uniform to pin down (MIN_SIDE, MIN_DISTINCT), that is found nowhere, or whose search row is too common
(MAX_ROW_HITS) is untraced, and an untraced crop is dropped (section 4 line). TRACE in STATE_DIR keeps the placement of
every crop (training side only; it can also give the crops a source-image group later).

query (b): the 366 originals at their own size (no cap, no doubling, no overlay suppression: as Lizard's regions) are
reduced to crop_match.features (keypoint hashes and geometry; no pixel is written) in QUERY, with the entry, the
crop_match constants and the inputs digest; the builder's crop-match mode reads it.

calibrate (b): the matcher's cutoff (crop_match.MIN_INLIERS) is checked on DMID-ESD's own originals only (no benchmark
image). Positives: mosaics of MOSAIC_SIZE originals on a black canvas (darkfield fields), resized by each CAL_SCALES
factor, with and without a drawn outline in a saturated colour, JPEG-compressed, and a set of degradations (CAL_DEGRADE);
each original in a mosaic must score at or above the cutoff and be localised (scale within 10 %, centre within 5 % of its
size). Negatives: every other (original, mosaic) pair, i.e. other fields of the same microscope and preparation (pairs of
byte-identical originals are neither). The cutoff holds when every setting with scale >= PASS_MIN_SCALE reaches
PASS_RECALL and at most PASS_NEG_FRAC of the negative pairs reach the cutoff. If it does not hold, crop-match and apply
refuse: the training_hold stays and the user is asked. The log (CALIBRATION_LOG) holds numbers only.

crop-match (c): build_reference_hashes.crop_match_hf on gmai_val and gmai_test with QUERY, under the section 4 line
(APPROVAL, checked by the builder before any download): every image of each set is read and processed, raw files are
deleted, and only the training-side result is kept (per original its best score; the originals at or above the cutoff).
No benchmark hash, id, name or metadata is kept and no reference set is added.

whole-image (e): the 366 originals are hashed exactly as build_shards hashes a training image (Deduper: raw and
de-padded candidate hashes) and matched against every reference .npz in reference_hashes/ (every set of
build_shards.required_reference_sets(), the dev set and its revisions included, must be present; each row under its
set's rule, dihedral rows included; files in sorted order, so MMBU_REF_SIGNS_CACHE shares the data build's sign matrix).
WHOLE keeps the training-side originals hit and counts only (no reference id, set name per hit or distance). An
unreadable original cannot be shown clean: its crops are dropped too.

apply (d) + (e): refuses unless the trace, the query file, the passing calibration, exactly one complete crop-match
result per REQUIRED_SETS set (this entry, this query file, this cutoff, unreadable 0, unprocessable 0) and the
whole-image result all belong to the inputs on disk. It writes DROP_LIST (data_engine/fetch_lists/dmid_esd_crop_drop.json:
the crop ids to drop, the pattern for the registry's training_exclude, counts) and REPORT (counts only), and prints the
registry training_exclude block (apply --write-registry inserts it into the entry's YAML as text, refusing when anything
but that key would change). The crop ids are every crop of an original that matched in (c) or (e) or was unreadable in
(e), and every untraced crop; build_shards.apply_exclusions drops them (each crop is its own group). The training_hold is
lifted by a person only after the block is in the registry, and the standard dedup of the crops still runs as usual.
Counts never steer data weighting (docs/compliance.md section 4).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw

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
STATE_DIR = Path("/home/prachh/work/mmbu/dedup_only/dmid_esd_object_class")   # outside raw/: the adapter refuses extras
TRACE, QUERY, WHOLE = "trace.json", "query_features.npz", "whole_image.json"
RESULT = "crop_match_{}.json"
CALIBRATION_LOG = Path("/home/prachh/work/mmbu/logs/dmid_esd_crop_calibration.json")
REPORT = Path("/home/prachh/work/mmbu/logs/dmid_esd_crop_check.json")
DROP_LIST = REPO / "data_engine" / "fetch_lists" / "dmid_esd_crop_drop.json"
TRAINING_EXCLUDE_PATTERN = r"(?<![0-9A-Za-z_])((?:ero|spi)_\d+)(?![0-9A-Za-z_])"
REQUIRED_SETS = ("gmai_val", "gmai_test")    # reference-set ids of the approved check (docs/compliance.md section 4)
APPROVAL = ("Added 2026-12-06 (user approval): a crop-tolerant check of the source images of "
            "`dmid_esd_object_class`")       # the opening of the section 4 line (the builder checks it is there)
STAMP_BATCH = "docs/ledger_decisions/2026-12-07a.json"
WORKERS = 5                                  # shared node: at most 5 processes beside this one
CROP_MATCH_WORKERS = 4                       # build_reference_hashes.CROP_MATCH_WORKERS
# tracing
MAX_PAD = 4                                  # px of padding around a label box tried on each side
START_SHIFTS, END_SHIFTS = (0, -1), (0, 1)   # 0- / 1-based starts, exclusive / inclusive ends
MIN_SIDE = 4                                 # a crop with a shorter side is not traced
MIN_DISTINCT = 4                             # grey levels a crop (and its search row) needs to be traced
MAX_ROW_HITS = 20000                         # search-row hits in one original before the crop counts as unpinnable
MAX_UNTRACED_FRAC = 0.02                     # apply refuses above it (the tracing failed systematically: ask the user)
# calibration (training images only)
SEED = 20261207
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


def trace(raw: Path = RAW, state_dir: Path = STATE_DIR, workers: int = WORKERS, entry: dict | None = None) -> dict:
    """(a) Every crop located in its original(s) by exact pixel comparison (module docstring); writes TRACE."""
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
    crops, untraced, why = {}, [], Counter()
    for cid in sorted(inp.crops, key=name_key):
        if placed.get(cid):
            at = sorted(placed[cid], key=lambda t: (name_key(t[0]), t[1:]))
            crops[cid] = {"folder": inp.crops[cid][0], "originals": sorted({t[0] for t in at}, key=name_key),
                          "at": [list(t) for t in at], "method": method[cid]}
            continue
        untraced.append(cid)
        why["degenerate" if cid in degenerate or cid in rowless else "search_capped" if cid in capped else
            "not_found"] += 1
    per_orig = Counter(o for c in crops.values() for o in c["originals"])
    counts = {"crops": len(inp.crops), "originals": len(inp.originals), **xml_st,
              "traced_xml_box": sum(c["method"] == "xml_box" for c in crops.values()),
              "traced_search": sum(c["method"] == "search" for c in crops.values()), "untraced": len(untraced),
              **{f"untraced_{k}": v for k, v in sorted(why.items())},
              "linked_to_several_originals": sum(len(c["originals"]) > 1 for c in crops.values()),
              "originals_with_crops": len(per_orig), "crops_per_original_max": max(per_orig.values(), default=0)}
    doc = {"entry": ENTRY_ID, "date": dt.date.today().isoformat(), "inputs_sha256": inp.digest(),
           "originals": sorted(inp.originals, key=name_key), "crops": crops, "untraced": untraced, "counts": counts,
           "label_object_names": dict(sorted(names.items())),
           "constants": {"max_pad": MAX_PAD, "start_shifts": list(START_SHIFTS), "end_shifts": list(END_SHIFTS),
                         "min_side": MIN_SIDE, "min_distinct": MIN_DISTINCT, "max_row_hits": MAX_ROW_HITS},
           "seconds": round(time.time() - t0, 1)}
    _write_json(state_dir / TRACE, doc)
    return doc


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


def save_query(feats: dict[str, cm.Features], path: Path, inputs_sha256: str) -> dict:
    """QUERY in the builder's crop-match format (names, owner, xy, sigma, hash, sizes, entry, constants) plus the inputs
    digest: per original its features (hashes and keypoint geometry only)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    names = sorted(feats, key=name_key)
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


# ---- (b) calibration (training images only) -------------------------------------------------------------------------
_W: dict = {}


def calibration_specs(names: list[str], sample: int | None = None, scales=CAL_SCALES, degrade=CAL_DEGRADE,
                      mosaic_size: int = MOSAIC_SIZE) -> tuple[list[dict], list[str]]:
    """(specs, the originals used): deterministic mosaics of mosaic_size originals (the last one absorbs a remainder),
    each at every scale with and without an outline, plus the degradations without one."""
    rng = np.random.default_rng(SEED)
    names = sorted(names, key=name_key)
    if sample and sample < len(names):
        names = sorted((names[i] for i in rng.choice(len(names), sample, replace=False)), key=name_key)
    order = [names[i] for i in rng.permutation(len(names))]
    groups = [order[i:i + mosaic_size] for i in range(0, len(order), mosaic_size)]
    if len(groups) > 1 and len(groups[-1]) < mosaic_size:
        last = groups.pop()
        groups[-1] = groups[-1] + last
    specs = []
    for gi, grp in enumerate(groups):
        for g in scales:
            for outline in (False, True):
                specs.append({"group": grp, "group_id": gi, "scale": float(g), "outline": outline,
                              "quality": JPEG_QUALITY})
        for g, d in degrade:
            specs.append({"group": grp, "group_id": gi, "scale": float(g), "outline": False, "quality": JPEG_QUALITY,
                          "degrade": d})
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


def _cal_init(paths: dict[str, str], feats: dict[str, cm.Features], same: dict[str, str]) -> None:
    names = sorted(feats, key=name_key)
    _W.clear()
    _W.update(paths=paths, feats=feats, names=names, same=same, hash=np.concatenate([feats[n].hash for n in names]),
              owner=np.concatenate([np.full(len(feats[n]), k, np.int32) for k, n in enumerate(names)]),
              offsets=np.cumsum([0] + [len(feats[n]) for n in names]))


def _reference(spec: dict) -> tuple[Image.Image, dict[str, tuple[float, float, float]]]:
    """(synthetic reference, {original: (scale, x shift, y shift) of the true transform ref = scale * original + shift})."""
    rng = np.random.default_rng([SEED, spec["k"]])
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
    if spec["outline"]:
        draw = ImageDraw.Draw(img)
        for s, (x, y) in where.items():
            h, w = imgs[s].shape[:2]
            cx, cy = (x + w * rng.uniform(0.3, 0.7)) * sx, (y + h * rng.uniform(0.3, 0.7)) * sy
            rx, ry = w * sx * rng.uniform(0.15, 0.35), h * sy * rng.uniform(0.15, 0.35)
            colour = OUTLINE_COLOURS[int(rng.integers(len(OUTLINE_COLOURS)))]
            draw.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), outline=colour, width=OUTLINE_WIDTH)
    truth = {s: ((sx + sy) / 2, x * sx, y * sy) for s, (x, y) in where.items()}
    return _jpeg(img, 50 if degrade == "jpeg50" else spec["quality"]), truth


def _calibrate_one(spec: dict) -> dict:
    img, truth = _reference(spec)
    rf = cm.features(img)
    i, j = cm.candidate_pairs(_W["hash"], rf.hash)
    by = defaultdict(list)
    for a, b in zip(i.tolist(), j.tolist()):
        by[int(_W["owner"][a])].append((a, b))
    scores = {}
    for k, n in enumerate(_W["names"]):
        pr = by.get(k)
        if not pr:
            scores[n] = (0, 0.0, 0.0, 0.0)
            continue
        fit = cm.match(_W["feats"][n], rf, (np.asarray([p[0] for p in pr]) - _W["offsets"][k],
                                            np.asarray([p[1] for p in pr])))
        scores[n] = (fit.score, fit.scale, fit.shift[0], fit.shift[1])
    member_content = {_W["same"][n] for n in spec["group"]}
    twins = sorted(n for n in _W["names"] if n not in truth and _W["same"][n] in member_content)
    # a byte-identical original in the same mosaic is a correct location too (twins: neither positive nor negative)
    places = {n: [truth[m] for m in spec["group"] if _W["same"][m] == _W["same"][n]] for n in spec["group"]}
    return {"spec": {k: v for k, v in spec.items() if k != "group"}, "truth": truth, "places": places, "scores": scores,
            "twins": twins, "ref_keypoints": len(rf), "ref_size": list(img.size)}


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
            + (f" {sp['degrade']}" if sp.get("degrade") else ""))


def summarise(results: list[dict], sizes: dict[str, tuple[int, int]], cutoff: int | None = None) -> dict:
    """Recall per setting (at or above the cutoff AND localised), and the negative pairs' scores."""
    cutoff = cm.MIN_INLIERS if cutoff is None else cutoff
    pos, neg, scale_of = defaultdict(list), [], {}
    for r in results:
        name = setting_name(r["spec"])
        scale_of[name] = r["spec"]["scale"]
        for n, fit in r["scores"].items():
            if n in r["truth"]:
                places = r.get("places", {}).get(n) or [r["truth"][n]]
                pos[name].append((int(fit[0]), any(localised(tuple(fit), tuple(t), sizes[n]) for t in places)))
            elif n not in r["twins"]:
                neg.append(int(fit[0]))
    neg = np.asarray(neg, np.int64)
    settings = {}
    for name, v in sorted(pos.items(), key=lambda kv: (-scale_of[kv[0]], kv[0])):
        sc = np.asarray([s for s, _ in v])
        ok = np.asarray([s >= cutoff and loc for s, loc in v])
        settings[name] = {"scale": scale_of[name], "positives": int(len(v)), "recall": float(ok.mean()),
                          "localised": int(sum(loc for _, loc in v)), "score_min": int(sc.min()),
                          "score_median": float(np.median(sc))}
    return {"cutoff": int(cutoff), "settings": settings, "negative_pairs": int(len(neg)),
            "negative_score_max": int(neg.max()) if len(neg) else 0,
            "negatives_at_or_above_cutoff": int((neg >= cutoff).sum()),
            "negative_score_hist": {str(k): int(v) for k, v in sorted(Counter(neg.tolist()).items())}}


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
              mosaic_size: int = MOSAIC_SIZE) -> dict:
    """(b) The cutoff check on DMID-ESD's own originals (module docstring); writes log (numbers only)."""
    gate()
    t0 = time.time()
    inp = read_inputs(raw, entry)
    qpath = state_dir / QUERY
    if not qpath.exists():
        raise SystemExit(f"{qpath}: no query file; run query first")
    feats, meta = load_query(qpath)
    if meta["entry"] != ENTRY_ID or meta["inputs_sha256"] != inp.digest() or sorted(feats) != sorted(inp.originals):
        raise SystemExit(f"{qpath}: computed for other inputs; run query again")
    specs, names = calibration_specs(list(feats), sample, scales, degrade, mosaic_size)
    paths = {n: str(inp.originals[n]) for n in names}
    same = {n: pixel_key(load_rgb(inp.originals[n]))[2] for n in names}     # byte-identical originals: not negatives
    use = {n: feats[n] for n in names}
    if workers > 1 and len(specs) > 1:
        from data_engine.adapters.custom.brats2021 import mp_context
        with ProcessPoolExecutor(workers, mp_context=mp_context(), initializer=_cal_init,
                                 initargs=(paths, use, same)) as ex:
            results = list(ex.map(_calibrate_one, specs, chunksize=1))
    else:
        _cal_init(paths, use, same)
        results = [_calibrate_one(s) for s in specs]
    summary = summarise(results, {n: use[n].size for n in names})
    holds, reasons = verdict(summary)
    kp = np.asarray([len(use[n]) for n in names])
    doc = {"entry": ENTRY_ID, "date": dt.date.today().isoformat(),
           "data": "training images only: DMID-ESD's original images (no benchmark image)",
           "query_sha256": sha256_file(qpath), "inputs_sha256": inp.digest(), "constants": constants(),
           "originals": len(feats), "originals_used": len(names), "identical_original_pairs_excluded":
               sum(k * (k - 1) for k in Counter(same.values()).values()) // 2,
           "query_keypoints": {"min": int(kp.min()), "median": float(np.median(kp)), "max": int(kp.max())},
           "mosaic_size": mosaic_size, "mosaic_bg": list(MOSAIC_BG), "scales": [float(s) for s in scales],
           "degrade": [list(d) for d in degrade], "jpeg_quality": JPEG_QUALITY, "references": len(specs),
           "summary": summary, "pass_bar": {"min_scale": PASS_MIN_SCALE, "recall": PASS_RECALL,
                                            "negative_fraction": PASS_NEG_FRAC},
           "holds": holds, "reasons": reasons, "seconds": round(time.time() - t0, 1)}
    _write_json(log, doc)
    return doc


def require_calibration(log: Path, query_path: Path) -> dict:
    """The calibration log of this query file and these constants, run in full (every gated scale, the degradations,
    the pass bar, at least MIN_CAL_ORIGINALS originals or all of them), whose verdict, recomputed from its summary, is
    'holds'; SystemExit otherwise (the training_hold stays and the user is asked)."""
    if not Path(log).exists():
        raise SystemExit(f"{log}: no calibration; run calibrate first")
    doc = json.loads(Path(log).read_text())
    if (doc.get("entry") != ENTRY_ID or doc.get("query_sha256") != sha256_file(query_path)
            or doc.get("constants") != constants() or (doc.get("summary") or {}).get("cutoff") != cm.MIN_INLIERS):
        raise SystemExit(f"{log}: calibration of another query file, constants or cutoff; run calibrate again")
    gated = {float(g) for g in CAL_SCALES if g >= PASS_MIN_SCALE}
    if (not gated <= {float(g) for g in doc.get("scales") or []} or doc.get("degrade") != [list(d) for d in CAL_DEGRADE]
            or doc.get("pass_bar") != {"min_scale": PASS_MIN_SCALE, "recall": PASS_RECALL,
                                       "negative_fraction": PASS_NEG_FRAC}
            or int(doc.get("originals_used") or 0) < min(int(doc.get("originals") or 0), MIN_CAL_ORIGINALS)
            or not doc.get("originals")):
        raise SystemExit(f"{log}: a reduced calibration (scales, degradations, pass bar, or fewer than "
                         f"{MIN_CAL_ORIGINALS} originals) does not count; run calibrate with its defaults")
    holds, reasons = verdict(doc["summary"])
    if not holds or doc.get("holds") is not True:
        raise SystemExit(f"the crop_match cutoff does not hold on DMID-ESD's darkfield fields "
                         f"({reasons or doc.get('reasons')}): the training_hold stays and the user is asked (registry "
                         "needs_human (7b))")
    return doc


# ---- (c) crop-match against the benchmark reference sets ------------------------------------------------------------
def crop_match(state_dir: Path = STATE_DIR, workers: int = CROP_MATCH_WORKERS, sets: tuple[str, ...] = REQUIRED_SETS,
               calibration: Path = CALIBRATION_LOG, scratch_root: Path | None = None) -> dict:
    """(c) The builder's crop-match mode on each set with QUERY; writes state_dir/RESULT per set (training side only)."""
    gate()
    bad = [s for s in sets if s not in REQUIRED_SETS]
    if bad:
        raise SystemExit(f"{bad}: not a set of this check ({list(REQUIRED_SETS)})")
    qpath = state_dir / QUERY
    if not qpath.exists():
        raise SystemExit(f"{qpath}: no query file; run query first")
    _, meta = load_query(qpath)
    if meta["entry"] != ENTRY_ID:
        raise SystemExit(f"{qpath}: query file of entry {meta['entry']!r}, not {ENTRY_ID}")
    require_calibration(calibration, qpath)
    from data_engine.decontam import build_reference_hashes as B
    B.require_section4_approval(APPROVAL, ("crop-tolerant", ENTRY_ID))   # before any download (the builder again)
    out = {}
    for s in sets:
        kw = {} if scratch_root is None else {"scratch_root": Path(scratch_root)}
        res = B.crop_match_hf(s, qpath, APPROVAL, workers=workers, **kw)
        path = state_dir / RESULT.format(s)
        _write_json(path, res)
        out[s] = {"images": res["images"], "unreadable": res["unreadable"], "unprocessable": res["unprocessable"],
                  "originals_matched": len(res["matched"]), "result": str(path)}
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
    training-side originals hit or unreadable, and counts; nothing reference-side)."""
    from data_engine.decontam.index import Deduper, RefIndex
    gate()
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
    """One builder result, validated as lizard_crop_check.apply validates its results."""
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
    if sorted(d.get("best_score") or {}) != sorted(names) or not set(d.get("matched") or []) <= set(names):
        raise SystemExit(f"{s}: result originals differ from the query file's")
    if set(d["matched"]) != {n for n, v in d["best_score"].items() if v >= d["cutoff"]}:
        raise SystemExit(f"{s}: matched originals inconsistent with best_score at the cutoff")
    return d


def apply(raw: Path = RAW, state_dir: Path = STATE_DIR, drop_list: Path = DROP_LIST, report: Path = REPORT,
          calibration: Path = CALIBRATION_LOG, required: set[str] | None = None, entry: dict | None = None,
          max_untraced_frac: float = MAX_UNTRACED_FRAC) -> dict:
    """(d) + (e): DROP_LIST and REPORT from the outputs of every step, all for the inputs on disk (module docstring).
    Nothing is written on a refusal."""
    gate()
    inp = read_inputs(raw, entry)
    digest = inp.digest()
    tpath, qpath, wpath = state_dir / TRACE, state_dir / QUERY, state_dir / WHOLE
    for p, step in ((tpath, "trace"), (qpath, "query"), (wpath, "whole-image")):
        if not p.exists():
            raise SystemExit(f"{p}: missing; run {step} first")
    tr = json.loads(tpath.read_text())
    if tr.get("entry") != ENTRY_ID or tr.get("inputs_sha256") != digest:
        raise SystemExit(f"{tpath}: traced from other inputs; run trace again")
    if sorted(set(tr["crops"]) | set(tr["untraced"])) != sorted(inp.crops) or set(tr["crops"]) & set(tr["untraced"]):
        raise SystemExit(f"{tpath}: the trace does not account for every crop exactly once")
    feats, meta = load_query(qpath)
    names = sorted(feats, key=name_key)
    if meta["entry"] != ENTRY_ID or meta["inputs_sha256"] != digest or sorted(names) != sorted(inp.originals):
        raise SystemExit(f"{qpath}: query file of other inputs; run query (and calibrate, crop-match) again")
    query_sha = sha256_file(qpath)
    cal = require_calibration(calibration, qpath)
    results = {s: _crop_match_result(state_dir / RESULT.format(s), s, names, query_sha) for s in REQUIRED_SETS}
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
    by_set = {s: set(d["matched"]) for s, d in results.items()}
    matched_cm = set().union(*by_set.values())
    matched_whole, unreadable = set(wh["hit"]), set(wh["unreadable"])
    dropped = matched_cm | matched_whole | unreadable
    with_original = sorted((c for c, t in tr["crops"].items() if set(t["originals"]) & dropped), key=name_key)
    ids = sorted(set(with_original) | set(untraced), key=name_key)
    pat = re.compile(TRAINING_EXCLUDE_PATTERN)
    if any(pat.fullmatch(i) is None for i in ids):
        raise SystemExit("a crop id does not fit the training_exclude pattern")
    counts = {"crops": len(inp.crops), "originals": len(inp.originals),
              "originals_matched_crop_match": {s: len(v) for s, v in by_set.items()},
              "originals_matched_whole_image": len(matched_whole), "originals_unreadable_whole_image": len(unreadable),
              "originals_dropped": len(dropped), "crops_dropped_with_their_original": len(with_original),
              "crops_untraced": len(untraced), "crops_dropped": len(ids), "crops_kept": len(inp.crops) - len(ids)}
    doc = {"entry": ENTRY_ID, "ids": ids, "pattern": TRAINING_EXCLUDE_PATTERN,
           "originals": sorted(dropped, key=name_key), "counts": counts, "cutoff": cm.MIN_INLIERS,
           "query_sha256": query_sha, "trace_sha256": sha256_file(tpath), "whole_image_sha256": sha256_file(wpath),
           "inputs_sha256": digest, "date": dt.date.today().isoformat(),
           "source": "data_engine/decontam/dmid_esd_crop_check.py apply (trace, query, calibrate, the builder's "
                     "crop-match mode on gmai_val and gmai_test, whole-image check against every reference set)"}
    _write_json(drop_list, doc)
    rep = {"entry": ENTRY_ID, "date": doc["date"], "drop_list": str(drop_list),
           "drop_list_sha256": sha256_file(drop_list),
           "counts": counts, "trace": tr["counts"], "crop_match": {s: {k: d[k] for k in ("images", "files",
                                                                                         "unreadable", "unprocessable",
                                                                                         "over_pillow_limit")}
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
            f"crops of {c['originals_dropped']} originals that matched the crop-tolerant check against gmai_val and "
            f"gmai_test or the whole-image check against every reference set, and {c['crops_untraced']} crops that "
            "could not be traced to an original.\"\n")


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
           "calibration": Path(calibration).exists(),
           **{f"crop_match_{s}": (state_dir / RESULT.format(s)).exists() for s in REQUIRED_SETS},
           "whole_image": (state_dir / WHOLE).exists(), "drop_list": Path(drop_list).exists()}
    holds = None
    if out["calibration"]:
        holds = json.loads(Path(calibration).read_text()).get("holds")
    mod = "uv run python -m data_engine.decontam.dmid_esd_crop_check"
    steps = [f"uv run python -m data_engine.download {ENTRY_ID}", "read DMID-ESD/readme.docx (masks, label files)",
             f"{mod} trace", f"{mod} query", f"{mod} calibrate", f"{mod} crop-match", f"{mod} whole-image",
             f"{mod} apply", "add the printed training_exclude block to the registry entry",
             f"uv run python -m data_engine.build_shards --datasets {ENTRY_ID} (standard dedup of the crops), after a "
             "person lifts the training_hold"]
    if blocked:
        nxt = (f"REFUSED until a person stamps {ENTRY_ID} (tools/stamp_ledger_rows.py --batch {STAMP_BATCH} --write); "
               "every step that reads data refuses before reading anything")
    elif not on_disk[ORIGINALS_DIR]:
        nxt = steps[0]
    elif not out["trace"]:
        nxt = steps[2]
    elif not out["query"]:
        nxt = steps[3]
    elif not out["calibration"]:
        nxt = steps[4]
    elif holds is not True:
        nxt = "the cutoff does not hold on DMID-ESD's fields: the training_hold stays and the user is asked"
    elif not all(out[f"crop_match_{s}"] for s in REQUIRED_SETS):
        nxt = steps[5]
    elif not out["whole_image"]:
        nxt = steps[6]
    elif not out["drop_list"]:
        nxt = steps[7]
    else:
        nxt = steps[8]
    return {"entry": ENTRY_ID, "blocked": bool(blocked), "gate": blocked or "approved", "raw": str(raw),
            "png_on_disk": on_disk, "state_dir": str(state_dir), "outputs": out, "calibration_holds": holds,
            "required_sets": list(REQUIRED_SETS), "drop_list": str(drop_list), "next": nxt, "steps": steps}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["plan", "trace", "query", "calibrate", "crop-match", "whole-image", "apply"])
    ap.add_argument("--workers", type=int, default=None, help=f"processes (at most {WORKERS}; crop-match at most "
                                                               f"{CROP_MATCH_WORKERS})")
    ap.add_argument("--sample", type=int, default=None, help="calibrate: originals used (default all)")
    ap.add_argument("--max-untraced-frac", type=float, default=MAX_UNTRACED_FRAC,
                    help="apply: refuse above this fraction of untraced crops (a person's decision to raise it)")
    ap.add_argument("--write-registry", action="store_true",
                    help="apply: also insert the training_exclude block into the registry entry (text insertion, "
                         "checked; the training_hold stays for a person to lift)")
    a = ap.parse_args(argv)
    cap = CROP_MATCH_WORKERS if a.cmd == "crop-match" else WORKERS
    workers = cap if a.workers is None else a.workers
    if workers > cap:
        raise SystemExit(f"--workers {workers}: at most {cap} (shared node)")
    try:
        if a.cmd == "plan":
            print(json.dumps(plan(), indent=1))
        elif a.cmd == "trace":
            doc = trace(workers=workers)
            print(json.dumps(doc["counts"], indent=1))
        elif a.cmd == "query":
            print(json.dumps(query(workers=workers)))
        elif a.cmd == "calibrate":
            doc = calibrate(workers=workers, sample=a.sample)
            print(json.dumps({k: doc[k] for k in ("originals_used", "references", "holds", "reasons", "seconds")}))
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
