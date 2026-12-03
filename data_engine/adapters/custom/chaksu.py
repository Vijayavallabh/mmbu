"""Chákṣu IMAGE adapter (figshare 20123135, CC BY 4.0): registry entry chaksu_glaucoma, download_group chaksu.

Only the official TRAINING archive is ever read (Train.zip; Test.zip, the official test set, is never fetched), and of it
only the members on fetch_lists/chaksu_members.json (built after the ledger stamp by fetch_lists/chaksu_members.py:
the original photographs and the majority-decision tables), streamed by HTTP range requests into <raw>/chaksu/.

Layout (central directory of Train.zip, read 2026-12-02 by HTTP range requests, no member data):
  Train/1.0_Original_Fundus_Images/<device>/<image>   Bosch 104 (Image<n>.JPG, P<k>_Image<n>.JPG), Forus 95 (<n>.png),
                                                       Remidio 810 (IMG_<n>.JPG, <n>.jpg): 1,009 = the descriptor's
                                                       training set (Table 2)
  Train/6.0_Glaucoma_Decision/Glaucoma_Decision_Comparison_<device>_majority.csv
                                                       'Images', 'Expert.1' ... 'Expert.5', 'Majority Decision': the
                                                       five experts' decisions and their majority vote (descriptor:
                                                       'decided by a majority vote to arrive at a single decision per
                                                       image')
  Train/6.0_Glaucoma_Decision/Majority/<device>.csv    disc / cup measurements of the fused majority outlines (not read)
The decision tables were first opened at the member review after the stamp (2026-12-03), which set adapter_args
decision_files (the comparison tables), decision_columns ({image: 'Images', decision: 'Majority Decision'}),
expert_columns, image_name_pattern, label_values and rows_outside_training; until decision_columns and label_values are
set the adapter refuses to run. What the review found:
- a table names a photograph as '<stem>.<ext>-<stem>-1.<ext>' ('Image101.jpg-Image101-1.jpg',
  'IMG_3706.tif-IMG_3706-1.tif'): adapter_args.image_name_pattern, a regex whose group 'stem' is the photograph's stem;
- the decisions are 'NORMAL' and 'GLAUCOMA SUSPECT' (the experts' columns also spell it 'GLAUCOMA  SUSUPECT'), so the
  natives are 'Normal' and 'Glaucoma suspect';
- the Bosch tables also list 41 photographs that are not in the training archive (P<k>_Image<n>: the official Bosch test
  set has 41): those rows are skipped before their decision is read, and their number per device must equal
  adapter_args.rows_outside_training;
- Majority/Remidio.csv carries a 'Glaucoma Decision' column that differs from the experts' majority for 24 photographs
  (Majority/Bosch.csv and Forus.csv carry none), while 'Majority Decision' of the comparison tables equals the majority of
  the five experts' columns for all 1,009 training photographs: the comparison tables are the label source, and the
  adapter recomputes that majority for every row (expert_columns).

Checks before any record is yielded (scan): each device folder holds exactly adapter_args.devices[<device>] images
(.jpg / .jpeg / .png, any case) with unique case-insensitive stems; each device's table has the configured columns, one
row per photograph of that device (matched on the case-insensitive stem, so 'IMG_1.JPG', 'img_1.jpg' and 'IMG_1' are the
same photograph), exactly rows_outside_training[<device>] rows naming no training photograph, only values of
label_values, and (with expert_columns) a decision equal to the strict majority of the experts' votes; per-class counts
equal adapter_args.expected_counts when set (all 1,009 photographs, copies included); a folder named like a test or
validation split below <raw> raises (only the training archive is ever placed).

Identical files (keep_distinct, after the split check; the rule is in identical_files.py): every photograph is hashed
(sha256) and the groups of byte-identical photographs must equal adapter_args.identical_groups (keys
'<device>/<file name>'). The central directory shows 6 pairs, all in Bosch (Image102 = Image120, 107 = 128, 108 = 144,
109 = 145, 156 = 157, 168 = 169: equal size, compressed size and CRC-32; 1,003 distinct photographs). The experts
outlined the two copies of each pair separately (their annotation files differ), so their decisions may differ too: a
pair whose two majority decisions agree keeps its first photograph (natural order) and drops the other; a pair whose
decisions differ is dropped whole. adapter_args.expected_kept_counts, when set at the member review, checks the counts
after the rule.

Burned-in text (adapter_args.text_blackout, required; measured 2026-12-03 on all 1,009 training photographs): every
Remidio photograph (2448 x 3264) carries the capture app's text in the black surround, top left: 'Id: <n>', 'Date:
<yyyy/mm/dd hh:mm:ss>' and 'MRN: <n>' (a record number: quasi-identifiers) and, below it, 'OD' or 'OS' (809 of 810); 25 of
the 104 Bosch photographs (1920 x 1440) carry an 'OD' / 'OS' badge in the bottom-left corner; Forus photographs carry
none. As in DeepDRiD and FIVES (coordinator decision 2026-10-24), EVERY yielded photograph of a listed device gets the same
treatment, text or not: the rectangles text_blackout.frames[<device>]['<width>x<height>'] ([x0, y0, x1, y1] in pixels,
x1 / y1 exclusive), which hold all of that text and nothing of the field of view, are set to 0. Guard: the field of view
(the largest component of pixels with max channel > 20, opened twice, holes filled) must stay at least guard_px from
every rectangle (measured minimum: 89.7 px, Remidio's laterality label), or the adapter raises; so does a listed device's
frame size without rectangles. The copy is written once, as JPEG q<jpeg_quality> 4:4:4 by atomic rename, to
<raw>/_derived/text_blackout/<key>/<relpath with suffix .jpg> (key: hash of the frames table and quality), with a JPEG
comment recording the source bytes and mtime, the rectangles and the counts; an existing copy is reused only when these
match. Records keep the raw relpath (group, split, compact key and the identical-file hashes are of the raw file) and
`image` points to the copy, so the compact cache and every render see the blacked-out photograph. Stats:
text_blackout_images and text_blackout_text_images (more than TEXT_MIN_PX pixels with max channel > 80 in the rectangles
before the black-out).

Group: the photograph (no subject id is released; split.notes); holdout_frac 0.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.identical_files import apply_rule, sha256_file

IMG_EXT = {".jpg", ".jpeg", ".png"}
SPLIT_DIR = re.compile(r"^(test|testing|val|valid|validation)$", re.I)
IGNORED = {".DS_Store", "Thumbs.db"}
LIT, TEXT = 20, 80               # field of view: max channel > LIT; text: max channel > TEXT
TEXT_MIN_PX = 15
BLACKOUT_VERSION = 1             # bump when the derived pixels change for the same parameters


def _key(name: str) -> str:
    """Case-insensitive stem: the join key between a photograph and its decision row."""
    p = Path(name.strip())
    return (p.stem if p.suffix.lower() in IMG_EXT else p.name).lower()


def _guard_no_split_dirs(raw: Path) -> None:
    for dirpath, dirnames, _ in os.walk(raw):
        for d in dirnames:
            if SPLIT_DIR.match(d):
                raise AdapterError(f"chaksu: {Path(dirpath, d)} is named like a test / validation split; only the "
                                   "official training archive may be placed (Test.zip is never fetched)")


def parse_rects(frames) -> dict[str, dict[tuple[int, int], tuple[tuple[int, int, int, int], ...]]]:
    """text_blackout.frames {device: {'<w>x<h>': [[x0, y0, x1, y1], ...]}} -> {device: {(w, h): ((x0, y0, x1, y1),
    ...)}}; every rectangle must lie inside its frame with x0 < x1 and y0 < y1."""
    if not isinstance(frames, dict) or not frames:
        raise AdapterError(f"chaksu: text_blackout.frames must be a non-empty mapping, not {frames!r}")
    out: dict = {}
    for device, by_size in frames.items():
        if not isinstance(by_size, dict) or not by_size:
            raise AdapterError(f"chaksu: text_blackout.frames[{device!r}] must be a non-empty mapping")
        out[str(device)] = {}
        for k, rects in by_size.items():
            m = re.fullmatch(r"\s*(\d+)\s*x\s*(\d+)\s*", str(k))
            if not m or not rects:
                raise AdapterError(f"chaksu: text_blackout.frames[{device!r}]: bad entry {k!r}: {rects!r}")
            w, h = int(m.group(1)), int(m.group(2))
            parsed = []
            for r in rects:
                try:
                    x0, y0, x1, y1 = (int(v) for v in r)
                except (TypeError, ValueError):
                    raise AdapterError(f"chaksu: text_blackout rectangle {r!r} is not [x0, y0, x1, y1]") from None
                if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
                    raise AdapterError(f"chaksu: text_blackout rectangle {r!r} lies outside the {w}x{h} frame")
                parsed.append((x0, y0, x1, y1))
            out[str(device)][(w, h)] = tuple(parsed)
    return out


def field_of_view(grey: np.ndarray) -> np.ndarray:
    """The largest component of pixels with max channel > LIT (opened twice), holes filled."""
    lit = ndimage.binary_opening(grey > LIT, iterations=2)
    lab, n = ndimage.label(lit)
    if n == 0:
        return lit
    return ndimage.binary_fill_holes(lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1))


def read_meta(path: Path) -> dict | None:
    """The JSON comment of a derived JPEG; None when the file is missing, unreadable or has no such comment."""
    try:
        with Image.open(path) as im:
            comment = im.info.get("comment")
        meta = json.loads(comment) if comment else None
    except (OSError, ValueError):
        return None
    return meta if isinstance(meta, dict) else None


class TextBlackout:
    """adapter_args.text_blackout (module docstring): the blacked-out copy of each yielded photograph of a listed device,
    written once below <raw>/_derived/text_blackout/<key>/ and reused while its JPEG comment matches."""

    def __init__(self, ctx: Context, spec: dict):
        self.stats = ctx.stats
        self.frames = parse_rects((spec or {}).get("frames"))
        self.guard = float(spec.get("guard_px", 48))
        self.quality = int(spec.get("jpeg_quality", 95))
        if self.guard < 0 or not 50 <= self.quality <= 100:
            raise AdapterError(f"chaksu: bad guard_px / jpeg_quality in text_blackout {spec}")
        key = {"v": BLACKOUT_VERSION, "quality": self.quality,
               "frames": sorted([d, list(s), [list(r) for r in rs]] for d, by in self.frames.items()
                                for s, rs in by.items())}
        digest = hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:12]
        self.root = ctx.raw / "_derived" / "text_blackout" / digest

    def apply(self, src: Path, rel: str, device: str) -> tuple[Path, list[int]]:
        """(image to yield, [width, height]): the copy for a listed device, the raw file otherwise."""
        with Image.open(src) as im:                      # header only
            w, h = im.size
        by_size = self.frames.get(device)
        if by_size is None:
            return src, [w, h]
        rects = by_size.get((w, h))
        if rects is None:
            raise AdapterError(f"chaksu: {rel}: {device} frame {w}x{h} has no text_blackout rectangles (measure the "
                               "text before using this photograph)")
        st = src.stat()
        want = {"v": BLACKOUT_VERSION, "src_bytes": st.st_size, "src_mtime_ns": st.st_mtime_ns, "frame": [w, h],
                "rects": [list(r) for r in rects], "guard": self.guard, "quality": self.quality}
        dst = (self.root / rel).with_suffix(".jpg")
        meta = read_meta(dst)
        if meta is None or any(meta.get(k) != v for k, v in want.items()) or \
                not isinstance(meta.get("text_px"), int) or not isinstance(meta.get("fov_distance"), (int, float)):
            meta = self._write(src, dst, rects, want, rel)
        if meta["fov_distance"] < self.guard:
            raise AdapterError(f"chaksu: {rel}: the field of view lies {meta['fov_distance']} px from a text_blackout "
                               f"rectangle (guard_px {self.guard:g})")
        self.stats["text_blackout_images"] += 1
        if meta["text_px"] > TEXT_MIN_PX:
            self.stats["text_blackout_text_images"] += 1
        return dst, [w, h]

    def _write(self, src: Path, dst: Path, rects, want: dict, rel: str) -> dict:
        with Image.open(src) as im:
            a = np.array(im.convert("RGB"))
        grey = a.max(axis=2)
        dist = ndimage.distance_transform_edt(~field_of_view(grey))
        d = min(float(dist[y0:y1, x0:x1].min()) for x0, y0, x1, y1 in rects)
        if d < self.guard:
            raise AdapterError(f"chaksu: {rel}: the field of view lies {d:.1f} px from a text_blackout rectangle "
                               f"(guard_px {self.guard:g}): the rectangles do not fit this photograph")
        text_px = sum(int(np.count_nonzero(grey[y0:y1, x0:x1] > TEXT)) for x0, y0, x1, y1 in rects)
        for x0, y0, x1, y1 in rects:
            a[y0:y1, x0:x1] = 0
        meta = {**want, "text_px": text_px, "fov_distance": round(d, 1)}
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
        try:
            Image.fromarray(a).save(tmp, format="JPEG", quality=self.quality, subsampling=0,
                                    comment=json.dumps(meta, sort_keys=True).encode())
            os.replace(tmp, dst)
        finally:
            tmp.unlink(missing_ok=True)
        return meta


def row_key(name: str, pattern: re.Pattern | None) -> str:
    """The photograph key of a table row's image name: the group 'stem' of adapter_args.image_name_pattern (lower case),
    or the name's case-insensitive stem when no pattern is set. A name the pattern does not match raises."""
    if pattern is None:
        return _key(name)
    m = pattern.fullmatch(name.strip())
    if not m:
        raise AdapterError(f"chaksu: decision-table image name {name!r} does not match adapter_args.image_name_pattern")
    return m["stem"].lower()


def read_decisions(path: Path, cols: dict, values: dict, photos: set[str] | None = None,
                   pattern: re.Pattern | None = None, experts: list[str] | None = None) -> tuple[dict[str, str], int]:
    """({photograph key: native}, number of rows naming no photograph of `photos`) from one decision table. A row whose
    photograph is not in `photos` (with photos=None every row counts) is skipped before its decision is read. With
    `experts`, the decision must equal the strict majority of those columns' votes (values mapped by `values`)."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fields = [c.strip() for c in reader.fieldnames or []]
        missing = [c for c in (cols["image"], cols["decision"], *(experts or [])) if c not in fields]
        if missing:
            raise AdapterError(f"chaksu: {path.name} lacks the columns {missing} (has {fields})")
        out: dict[str, str] = {}
        seen: set[str] = set()
        outside = 0
        for row in reader:
            row = {k.strip(): (v or "").strip() for k, v in row.items() if k is not None}
            if not any(row.values()):
                continue
            key = row_key(row[cols["image"]], pattern)
            if not key:
                raise AdapterError(f"chaksu: {path.name}: a row without an image name: {row}")
            if key in seen:
                raise AdapterError(f"chaksu: {path.name}: {row[cols['image']]!r} has two rows")
            seen.add(key)
            if photos is not None and key not in photos:
                outside += 1                              # e.g. an official test photograph: its decision is not read
                continue
            raw = row[cols["decision"]]
            if raw not in values:
                raise AdapterError(f"chaksu: {path.name}: unknown decision {raw!r} (registered: {sorted(values)})")
            if experts:
                unknown = [row.get(c, "") for c in experts if row.get(c, "") not in values]
                if unknown:
                    raise AdapterError(f"chaksu: {path.name}: unknown expert decisions {unknown} "
                                       f"(registered: {sorted(values)})")
                top, n = Counter(values[row[c]] for c in experts).most_common(1)[0]
                if 2 * n <= len(experts) or top != values[raw]:
                    raise AdapterError(f"chaksu: {path.name}: {row[cols['image']]!r}: decision {raw!r} is not the "
                                       f"majority of {experts}")
            out[key] = values[raw]
    return out, outside


def scan(ctx: Context) -> list[tuple[str, str, str]]:
    """[(relpath, device, native)] of every training photograph, after the checks in the module docstring."""
    a = ctx.args
    cols, values = a.get("decision_columns"), {str(k): v for k, v in (a.get("label_values") or {}).items()}
    if not cols or not all(cols.get(k) for k in ("image", "decision")) or not values:
        raise AdapterError("chaksu: adapter_args.decision_columns and label_values are set at the member review after "
                           "the ledger stamp (the decision tables were never opened before it); until then the "
                           "adapter does not run")
    root = ctx.raw / a.get("root", "Train")
    images = root / a.get("images_dir", "1.0_Original_Fundus_Images")
    devices = a.get("devices") or {}
    files = a.get("decision_files") or {}
    if not devices or set(devices) != set(files):
        raise AdapterError("chaksu: adapter_args.devices and decision_files must name the same devices")
    pattern = re.compile(a["image_name_pattern"]) if a.get("image_name_pattern") else None
    experts = [str(c) for c in a.get("expert_columns") or []]
    outside_want = {str(k): int(v) for k, v in (a.get("rows_outside_training") or {}).items()}
    if set(outside_want) - set(devices):
        raise AdapterError(f"chaksu: rows_outside_training names unknown devices {sorted(set(outside_want) - set(devices))}")
    if not images.is_dir():
        raise AdapterError(f"chaksu: {images} is missing (fetch the listed training members first)")
    _guard_no_split_dirs(ctx.raw)
    out = []
    for device in sorted(devices):
        folder = images / device
        if not folder.is_dir():
            raise AdapterError(f"chaksu: {folder} is missing")
        names = {}
        for p in sorted(folder.iterdir()):
            if p.name in IGNORED or p.name.startswith("._"):
                continue
            if not p.is_file() or p.suffix.lower() not in IMG_EXT:
                raise AdapterError(f"chaksu: unexpected member {device}/{p.name}")
            if _key(p.name) in names:
                raise AdapterError(f"chaksu: {device}: {p.name} and {names[_key(p.name)]} share a stem")
            names[_key(p.name)] = p.name
        if len(names) != int(devices[device]):
            raise AdapterError(f"chaksu: {device}: {len(names)} photographs, expected {devices[device]}")
        table = root / files[device]
        if not table.is_file():
            raise AdapterError(f"chaksu: {table} is missing")
        dec, outside = read_decisions(table, cols, values, set(names), pattern, experts)
        if outside != outside_want.get(device, 0):
            raise AdapterError(f"chaksu: {device}: {outside} decision rows name no training photograph, expected "
                               f"{outside_want.get(device, 0)} (adapter_args.rows_outside_training)")
        ctx.stats["decision_rows_outside_training"] += outside
        if set(dec) != set(names):
            raise AdapterError(f"chaksu: {device}: photographs without a decision row: "
                               f"{sorted(set(names) - set(dec))[:5]}")
        for key, name in sorted(names.items()):
            out.append(((folder / name).relative_to(ctx.raw).as_posix(), device, dec[key]))
    expected = a.get("expected_counts")
    if expected:
        got = Counter(native for _, _, native in out)
        if dict(got) != {k: int(v) for k, v in expected.items()}:
            raise AdapterError(f"chaksu: per-class counts {dict(got)} differ from expected_counts {expected}")
    return out


def keep_distinct(ctx: Context, items: list[tuple[str, str, str]]) -> list[tuple[str, str, str]]:
    """The items that the identical-file rule keeps (module docstring); every photograph is hashed."""
    a = ctx.args
    images = ctx.raw / a.get("root", "Train") / a.get("images_dir", "1.0_Original_Fundus_Images")
    keys = {rel: (ctx.raw / rel).relative_to(images).as_posix() for rel, _, _ in items}
    digests = {keys[rel]: sha256_file(ctx.raw / rel) for rel, _, _ in items}
    kept, _ = apply_rule(ctx, "chaksu", digests, {keys[rel]: (native,) for rel, _, native in items})
    return [item for item in items if keys[item[0]] in kept]


def iter_records(ctx: Context) -> Iterator[dict]:
    split = "train"                                       # only the official training archive is ever placed
    if not ctx.usable(split):                             # before keep_distinct, which reads every photograph
        return
    if not ctx.args.get("text_blackout"):
        raise AdapterError("chaksu: adapter_args.text_blackout is required (burned-in identifiers and laterality text "
                           "on every Remidio and 25 Bosch photographs; module docstring)")
    blackout = TextBlackout(ctx, ctx.args["text_blackout"])
    for rel, device, native in keep_distinct(ctx, scan(ctx)):
        image, size = blackout.apply(ctx.raw / rel, rel, device)
        ctx.stats[f"class:{native}"] += 1
        ctx.stats[f"device:{device}"] += 1
        yield ctx.record(image, rel, split, labels=[native], size=size)
