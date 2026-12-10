"""Dataset for Fetus Framework adapter (Mendeley Data n2rbrb9t4f, version 1, CC BY 4.0): registry entries
fetus_framework_plane and fetus_framework_structures, download_group fetus_framework.

Release (Mendeley public API https://data.mendeley.com/public-api/datasets/n2rbrb9t4f and its folders listing, read
2026-12-04; every file with its size and sha256 there): 1,684 RGB PNG frames with globally unique names <n>.png
(n = 0..1683) in seven folders, plus ObjectDetection.xlsx at the dataset root (the boxes of the nine structures):
  Set1-Training&Validation Sets CNN/Standard                        0 - 811     812
  Set2-Training&Validation Sets ANN Scoring system/Standard         812 - 1060  249
  Set2-Training&Validation Sets ANN Scoring system/Non-standard     1061 - 1371 311
  External Test Set/Standard, Non-standard (Longhua branch)          1372 - 1435 64, 1436 - 1527 92
  Internal Test Set/Standard, Non-standard                           1528 - 1599 72, 1600 - 1683 84
The two Training&Validation folders are the release's training material (the authors' training / validation division
inside them is not published); the internal and the external test sets are official test sets and are never fetched.
After the ledger stamp, data_engine/fetch_lists/fetus_framework_files.py places every listed file (the training frames
and the workbook, size and the API's sha256 checked) in <raw>/_downloads/<name>. 1290.png, byte-identical to the internal
test frame 1660.png (equal sha256 in the API), is never listed or fetched, and its rows in the box table are skipped
unread. With adapter_args.files_list (that module's JSON list, relative to data_engine/), every frame the adapter hashes
and the workbook it reads must carry the listed sha256, or the adapter raises.

Checks before any record is yielded (scan): every file in <raw>/_downloads is a training frame of adapter_args.folders,
ObjectDetection.xlsx (structures mode), a download marker ('<name>.done'), OS metadata or a hidden file of the downloaders'
bookkeeping (a name starting with '.', e.g. data_engine.download's .manual_index.json written by --local, or the placement's
.mendeley_staging/ left by an interrupted run); a frame number of adapter_args.test_ranges, a name of
adapter_args.not_fetched, any other file or a folder named like a split raises; the frames on disk must be exactly the
folders' ranges minus not_fetched (adapter_args.expected_files frames).

Burned-in status bar (adapter_args.text_blackout {list, sha256}, required; member review of 2026-12-07): 354 of the 1,371
training frames are screen crops that keep the scanner's status bar at the top, which prints the examination date and
time (GE E8 one-line bar, sometimes with an examination code 'D23148-<yy>-<mm>-<dd>-<k>'; GE Voluson header with the
hospital name; Mindray navy header, some with a temporary patient ID; and headers the authors smeared, partly legible),
and one frame (991) prints a small date and time over the image. The reviewed list (data_engine/fetch_lists/
fetus_framework_text_blackout.json, built from the bar detector and checked on tier-A sheets of every training frame)
gives each such frame the number of top rows y1 that hold the bar; the adapter checks the list file's sha256 against
adapter_args.text_blackout.sha256 and that every listed name is a training frame on disk, sets rows [0, y1) of the frame
to 0 over the full width in a derived PNG copy (written once by atomic rename to <raw>/_derived/text_blackout/<list
sha256 prefix>/<name>, with a PNG text chunk recording the source sha256 and y1; reused only when these match) and
yields that copy as the image. relpath, group, the identical-file hashes and the box geometry stay those of the raw
frame. A box row whose top lies inside its frame's band raises (none does: the bars sit above the annotated anatomy).
Stats: text_blackout_frames.

Modes (adapter_args.mode):
- plane: one record per frame, label = the frame's folder class ('Standard' or 'Non-standard', the release's folder
  names; adapter_args.folders[].plane).
- structures: one record per frame with at least one box row in ObjectDetection.xlsx. The workbook is first opened at
  the member review after the ledger stamp, which sets adapter_args.box_table ({sheet, image, label, x0, y0, x1, y1 |
  w, h} column names; format xyxy or xywh; image_pattern, a regex whose group 'n' is the frame number) and
  adapter_args.label_values ({workbook class string: registry native}); until both are set the adapter refuses to run.
  A row is joined to its frame by the number; rows of test frames and of not_fetched frames are skipped before their
  box or class cell is read and counted against adapter_args.rows_outside_training (set at the member review); a class
  string outside label_values, a row naming a frame that is neither a training nor a test frame, a box with x1 <= x0 or
  y1 <= y0, or a box more than BOX_TOLERANCE px outside its frame raises (boxes within the tolerance are clipped: stat
  clipped_box). labels = the sorted structures of the frame; boxes in the raw frame; frames without a row are not
  yielded (stat frames_without_boxes).

Identical files (identical_files.apply_rule; keys: the file names): every training frame is hashed (sha256) and the
groups of byte-identical frames must equal adapter_args.identical_groups (from the API's sha256 values: 134.png = 458.png
in Set1, 1104.png = 1105.png in Set2 Non-standard). A group whose labels agree keeps its first frame, a group whose labels
differ is dropped whole (in structures mode a frame without box rows carries the empty label set). adapter_args.
expected_kept_counts checks the counts after the rule when set (frames per label).

Group: the frame ('_downloads/<n>.png'; no woman or examination id is released, and the descriptor counts 1,528
internal frames of 1,519 women), the same in both entries, so a frame is held out of both or of neither.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image, PngImagePlugin

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.identical_files import apply_rule, sha256_file
from data_engine.adapters.custom.ram_common import read_xlsx
from data_engine.guard import assert_not_quarantined

FILES_DIR = "_downloads"
XLSX = "ObjectDetection.xlsx"
FRAME = re.compile(r"^(?P<n>\d+)\.png$")
IGNORED = {".DS_Store", "Thumbs.db"}
SPLIT_DIR = re.compile(r"^(test|testing|val|valid|validation|internal test set|external test set)$", re.I)
MODES = ("plane", "structures")
BOX_TOLERANCE = 2.0              # px a box may reach outside its frame before it raises (clipped within it)
DEFAULT_IMAGE_PATTERN = r"(?:.*[/\\])?(?P<n>\d+)(?:\.png)?"
BLACKOUT_VERSION = 1             # bump when the derived pixels change for the same list
BLACKOUT_KEY = "mmbu_text_blackout"   # PNG text chunk of a derived copy: {v, src_sha256, y1}


def _ranges(a: dict) -> tuple[dict[int, tuple[str, str]], list[tuple[int, int]]]:
    """({frame number: (folder, plane)} of the training folders, [(first, last)] test ranges); overlapping or
    malformed ranges raise."""
    folders = a.get("folders") or []
    if not folders:
        raise AdapterError("fetus_framework: adapter_args.folders (the training folders' frame ranges) is required")
    frames: dict[int, tuple[str, str]] = {}
    for f in folders:
        try:
            first, last, folder, plane = int(f["first"]), int(f["last"]), str(f["folder"]), str(f["plane"])
        except (KeyError, TypeError, ValueError):
            raise AdapterError(f"fetus_framework: bad adapter_args.folders item {f!r}") from None
        if last < first:
            raise AdapterError(f"fetus_framework: folder {folder!r}: last < first")
        for n in range(first, last + 1):
            if n in frames:
                raise AdapterError(f"fetus_framework: frame {n} lies in two folders")
            frames[n] = (folder, plane)
    tests = []
    for r in a.get("test_ranges") or []:
        first, last = int(r[0]), int(r[1])
        if last < first or any(first <= n <= last for n in frames):
            raise AdapterError(f"fetus_framework: test range {r!r} is malformed or overlaps a training folder")
        tests.append((first, last))
    if not tests:
        raise AdapterError("fetus_framework: adapter_args.test_ranges (the official test frames) is required")
    return frames, tests


def _is_test(n: int, tests: list[tuple[int, int]]) -> bool:
    return any(first <= n <= last for first, last in tests)


def scan(ctx: Context) -> dict[int, Path]:
    """{frame number: path} of the training frames on disk, after the layout checks of the module docstring."""
    a = ctx.args
    frames, tests = _ranges(a)
    not_fetched = {str(k) for k in (a.get("not_fetched") or {})}
    d = ctx.raw / a.get("files_dir", FILES_DIR)
    if not d.is_dir():
        raise AdapterError(f"fetus_framework: {d} is missing (download the registered training frames first)")
    for dirpath, dirnames, _ in os.walk(ctx.raw):
        for name in dirnames:
            if SPLIT_DIR.match(name):
                raise AdapterError(f"fetus_framework: {Path(dirpath, name)} is named like a split; only the training "
                                   "frames are ever fetched, one file per ref")
    out: dict[int, Path] = {}
    for p in sorted(d.iterdir()):
        name = p.name
        # hidden names are the downloaders' bookkeeping (.manual_index.json of `download --local`, a .mendeley_staging/
        # folder of an interrupted placement, macOS ._ files), never release files: all release names are '<n>.png'
        if name in IGNORED or name.startswith(".") or name.endswith(".done") or name == XLSX:
            continue
        m = FRAME.match(name)
        if not p.is_file() or not m:
            raise AdapterError(f"fetus_framework: unexpected file {name!r} in {d.name}/")
        n = int(m["n"])
        if _is_test(n, tests):
            raise AdapterError(f"fetus_framework: {name} is an official test frame (adapter_args.test_ranges); test "
                               "frames are never fetched")
        if name in not_fetched:
            raise AdapterError(f"fetus_framework: {name} is listed in adapter_args.not_fetched (a copy of a test "
                               "frame); it is never fetched")
        if n not in frames:
            raise AdapterError(f"fetus_framework: {name} lies in no training folder of adapter_args.folders")
        out[n] = p
    want = {n for n in frames if f"{n}.png" not in not_fetched}
    if set(out) != want:
        missing, extra = sorted(want - set(out)), sorted(set(out) - want)
        raise AdapterError(f"fetus_framework: training frames on disk differ from the registry: missing "
                           f"{missing[:5]} ({len(missing)}), extra {extra[:5]} ({len(extra)})")
    expected = a.get("expected_files")
    if expected is not None and len(out) != int(expected):
        raise AdapterError(f"fetus_framework: {len(out)} training frames, expected {expected}")
    return out


def listed_sha256(a: dict) -> dict[str, str] | None:
    """{file name: sha256} of adapter_args.files_list (relative to data_engine/), or None when it is not set."""
    rel = a.get("files_list")
    if not rel:
        return None
    path = Path(__file__).resolve().parents[2] / str(rel)
    data = json.loads(path.read_text())
    return {f["name"]: f["sha256"] for f in data["files"]}


def check_listed(digests: dict[str, str], listed: dict[str, str] | None) -> None:
    """Every hashed file must carry the sha256 the list (the Mendeley API) gives for its name."""
    if listed is None:
        return
    bad = sorted(k for k, d in digests.items() if listed.get(k) != d)
    if bad:
        raise AdapterError(f"fetus_framework: {len(bad)} files differ from adapter_args.files_list (sha256), e.g. {bad[:3]}")


def _num(v: str, what: str) -> float:
    try:
        return float(str(v).strip())
    except ValueError:
        raise AdapterError(f"fetus_framework: {XLSX}: {what} {v!r} is not a number") from None


def read_boxes(ctx: Context, frames: dict[int, Path], sizes: dict[int, tuple[int, int]]) -> dict[int, list]:
    """{frame number: [(native, [x, y, w, h]), ...]} from ObjectDetection.xlsx (structures mode; module docstring)."""
    a = ctx.args
    spec = a.get("box_table") or {}
    values = {str(k): v for k, v in (a.get("label_values") or {}).items()}
    if not spec or not values:
        raise AdapterError("fetus_framework: adapter_args.box_table and label_values are set at the member review "
                           f"after the ledger stamp ({XLSX} was never opened before it); until then the structures "
                           "mode does not run")
    fmt = spec.get("format", "xyxy")
    corner = ("x0", "y0", "x1", "y1") if fmt == "xyxy" else ("x0", "y0", "w", "h") if fmt == "xywh" else None
    if corner is None:
        raise AdapterError(f"fetus_framework: box_table.format must be xyxy or xywh, not {fmt!r}")
    cols = {k: spec.get(k) for k in ("image", "label", *corner)}
    if not all(cols.values()):
        raise AdapterError(f"fetus_framework: box_table needs the columns {sorted(cols)} (has {spec})")
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    unknown = sorted(set(values.values()) - natives)
    if unknown:
        raise AdapterError(f"fetus_framework: label_values map to {unknown}, which are not registry natives")
    pattern = re.compile(spec.get("image_pattern") or DEFAULT_IMAGE_PATTERN)
    _, tests = _ranges(a)
    not_fetched = {int(FRAME.match(str(k))["n"]) for k in (a.get("not_fetched") or {})}
    path = ctx.raw / a.get("files_dir", FILES_DIR) / XLSX
    if not path.is_file():
        raise AdapterError(f"fetus_framework: {path} is missing")
    check_listed({XLSX: sha256_file(path)}, listed_sha256(a))
    rows = read_xlsx(path, spec.get("sheet"))
    if rows and not set(cols.values()) <= set(rows[0]):
        raise AdapterError(f"fetus_framework: {XLSX} lacks the columns {sorted(set(cols.values()) - set(rows[0]))} "
                           f"(has {list(rows[0])})")
    out: dict[int, list] = {}
    outside = 0
    for r in rows:
        m = pattern.fullmatch(str(r[cols["image"]]).strip())
        if not m:
            raise AdapterError(f"fetus_framework: {XLSX}: image name {r[cols['image']]!r} does not match "
                               "box_table.image_pattern")
        n = int(m["n"])
        if _is_test(n, tests) or n in not_fetched:
            outside += 1                                  # a test frame or its copy: its box and class are not read
            continue
        if n not in frames:
            raise AdapterError(f"fetus_framework: {XLSX}: frame {n} is neither a training nor a test frame")
        raw_label = str(r[cols["label"]]).strip()
        if raw_label not in values:
            raise AdapterError(f"fetus_framework: {XLSX}: unknown class {raw_label!r} (registered: {sorted(values)})")
        x0, y0 = _num(r[cols["x0"]], "x0"), _num(r[cols["y0"]], "y0")
        if fmt == "xyxy":
            x1, y1 = _num(r[cols["x1"]], "x1"), _num(r[cols["y1"]], "y1")
        else:
            x1, y1 = x0 + _num(r[cols["w"]], "w"), y0 + _num(r[cols["h"]], "h")
        if x1 <= x0 or y1 <= y0:
            raise AdapterError(f"fetus_framework: {XLSX}: frame {n}: empty box {[x0, y0, x1, y1]} ({raw_label!r})")
        w, h = sizes[n]
        if x0 < -BOX_TOLERANCE or y0 < -BOX_TOLERANCE or x1 > w + BOX_TOLERANCE or y1 > h + BOX_TOLERANCE:
            raise AdapterError(f"fetus_framework: {XLSX}: frame {n} ({w}x{h}): box {[x0, y0, x1, y1]} lies outside it")
        c = [max(0.0, x0), max(0.0, y0), min(float(w), x1), min(float(h), y1)]
        if c != [x0, y0, x1, y1]:
            ctx.stats["clipped_box"] += 1
        out.setdefault(n, []).append((values[raw_label], [c[0], c[1], c[2] - c[0], c[3] - c[1]]))
    want = a.get("rows_outside_training")
    if want is not None and outside != int(want):
        raise AdapterError(f"fetus_framework: {outside} rows name a test frame or a copy of one, expected {want} "
                           "(adapter_args.rows_outside_training)")
    ctx.stats["rows_outside_training"] += outside
    return out


class HeaderBlackout:
    """adapter_args.text_blackout {list, sha256} (module docstring, 'Burned-in status bar'): rows [0, y1) of each listed
    frame set to 0 in a derived PNG copy below <raw>/_derived/text_blackout/<sha256 prefix>/."""

    def __init__(self, ctx: Context, spec, frames: dict[int, Path]):
        if not isinstance(spec, dict) or not spec.get("list") or not spec.get("sha256"):
            raise AdapterError("fetus_framework: adapter_args.text_blackout {list, sha256} is required (the scanner's "
                               "status bar with the examination date and time on 354 training frames; module docstring)")
        path = Path(__file__).resolve().parents[2] / str(spec["list"])
        if not path.is_file():
            raise AdapterError(f"fetus_framework: text_blackout list {path} is missing")
        body = path.read_bytes()
        digest = hashlib.sha256(body).hexdigest()
        if digest != str(spec["sha256"]):
            raise AdapterError(f"fetus_framework: {path.name} has sha256 {digest}, adapter_args.text_blackout.sha256 "
                               f"{spec['sha256']} (a changed list needs a new review record)")
        listed = json.loads(body)["frames"]
        names = {p.name: n for n, p in frames.items()}
        self.bands: dict[int, int] = {}
        for name, y1 in listed.items():
            if name not in names:
                raise AdapterError(f"fetus_framework: text_blackout lists {name!r}, which is not a training frame on disk")
            if not isinstance(y1, int) or y1 < 1:
                raise AdapterError(f"fetus_framework: text_blackout {name!r}: bad band height {y1!r}")
            self.bands[names[name]] = y1
        self.stats = ctx.stats
        self.root = ctx.raw / "_derived" / "text_blackout" / digest[:12]

    def check_boxes(self, boxes: dict[int, list]) -> None:
        """A box whose top lies inside its frame's band would lose annotated pixels: raise."""
        for n, items in boxes.items():
            y1 = self.bands.get(n)
            hit = [(lab, b) for lab, b in items if y1 and b[1] < y1]
            if hit:
                raise AdapterError(f"fetus_framework: frame {n}: boxes {hit[:3]} start inside its text_blackout band "
                                   f"(rows 0-{y1 - 1})")

    def apply(self, n: int, src: Path, src_sha256: str) -> Path:
        y1 = self.bands.get(n)
        if not y1:
            return src
        want = {"v": BLACKOUT_VERSION, "src_sha256": src_sha256, "y1": y1}
        dst = self.root / src.name
        meta = None
        if dst.exists():
            try:
                with Image.open(dst) as im:
                    meta = json.loads(im.info.get(BLACKOUT_KEY) or "null")
            except (OSError, ValueError):
                meta = None
        if meta != want:
            with Image.open(src) as im:
                arr = np.array(im.convert("RGB"))
            if y1 > arr.shape[0]:
                raise AdapterError(f"fetus_framework: {src.name}: band {y1} rows is taller than the frame")
            arr[:y1] = 0
            info = PngImagePlugin.PngInfo()
            info.add_text(BLACKOUT_KEY, json.dumps(want, sort_keys=True))
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
            try:
                Image.fromarray(arr).save(tmp, format="PNG", pnginfo=info)
                os.replace(tmp, dst)
            finally:
                tmp.unlink(missing_ok=True)
        self.stats["text_blackout_frames"] += 1
        return dst


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    mode = a.get("mode")
    if mode not in MODES:
        raise AdapterError(f"fetus_framework: adapter_args.mode must be one of {MODES}, not {mode!r}")
    split = "train"                                       # only the Training&Validation folders are ever fetched
    if not ctx.usable(split):
        return
    frames = scan(ctx)
    blackout = HeaderBlackout(ctx, a.get("text_blackout"), frames)
    folder_of, _ = _ranges(a)
    sizes = {}
    for n, p in frames.items():
        with Image.open(p) as im:                         # header only
            sizes[n] = im.size
    if mode == "plane":
        labels = {n: (folder_of[n][1],) for n in frames}
    else:                                                 # a frame without a box row carries no label: ()
        boxes = read_boxes(ctx, frames, sizes)
        blackout.check_boxes(boxes)
        labels = {n: tuple(sorted({lab for lab, _ in boxes.get(n, [])})) for n in frames}
        ctx.stats["frames_without_boxes"] += len(frames) - len(boxes)
    names = {n: frames[n].name for n in frames}
    digests = {names[n]: sha256_file(frames[n]) for n in frames}      # every frame, so recorded groups are always found
    check_listed(digests, listed_sha256(a))
    kept, _ = apply_rule(ctx, "fetus_framework", digests, {names[n]: labels[n] for n in frames})
    for n in sorted(frames):
        if names[n] not in kept or not labels[n]:
            continue
        p = frames[n]
        rel = p.relative_to(ctx.raw).as_posix()           # the raw frame: group, relpath and hashes are its own
        image = blackout.apply(n, p, digests[names[n]])   # the status-bar copy where listed, else the raw frame
        folder = folder_of[n][0]
        ctx.stats[f"folder:{folder}"] += 1
        if mode == "plane":
            ctx.stats[f"class:{labels[n][0]}"] += 1
            yield ctx.record(image, rel, split, labels=list(labels[n]), size=list(sizes[n]), image_id=p.stem)
            continue
        recs = sorted(boxes[n], key=lambda t: (t[0], t[1]))
        for lab in labels[n]:
            ctx.stats[f"class:{lab}"] += 1
        for lab, _ in recs:
            ctx.stats[f"boxes:{lab}"] += 1
        yield ctx.record(image, rel, split, labels=list(labels[n]), boxes=[b for _, b in recs],
                         box_labels=[lab for lab, _ in recs], count=len(recs), size=list(sizes[n]), image_id=p.stem)
