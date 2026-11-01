"""DeepDRiD adapter (download_group deepdrid): one module for the six deepdrid_* registry entries.

Five entries read the regular-fundus tables: deepdrid_dr_grading, deepdrid_overall_quality, deepdrid_artifact,
deepdrid_clarity and deepdrid_field_definition. deepdrid_uwf_dr_grading reads the ultra-widefield tables.
adapter_args.label_col (or label_col_by_eye for the regular DR grade) names the entry's label column, so each entry
yields only its own label space.

Layout (Zenodo v1.1 zip = GitHub tag v1.1, commit 56d8af7; extracted 2026-10-19), below <raw>/deepdrdoc-DeepDRiD-56d8af7/:
  regular_fundus_images/regular-fundus-{training,validation}/
    regular-fundus-{training,validation}.csv   label table (CRLF, no BOM): patient_id, image_id, image_path,
                                               Overall quality, left_eye_DR_Level, right_eye_DR_Level,
                                               patient_DR_Level, Clarity, Field definition, Artifact
    Readme.docx                                column meanings and code strings (a 162-byte '.~Readme.docx' Word lock
                                               file sits next to it and is ignored)
    regular-fundus-source-*.csv                screening project per image (not used)
    Images/<patient_id>/<patient_id>_<l|r><n>.jpg   1,200 / 400 RGB JPEGs (4 per patient, 300 / 100 patients;
                                               1736 x 1824, 1976 x 1984 and four rarer sizes up to 2232 x 1727)
  ultra-widefield_images/ultra-widefield-{training,validation}/
    ultra-widefield-{training,validation}.csv  patient_id, image_id, image_path, DR_level, position
    Readme.txt
    Images/<patient_id>/<patient_id>_<l|r><n>.jpg   154 / 50 RGB JPEGs, 3900 x 3072 (2 per patient, 77 / 25 patients)
The official test folders regular_fundus_images/Online-Challenge1&2-Evaluation/ and
ultra-widefield_images/Online-Challenge3-Evaluation/ hold the Set-C images, upload templates and the published
Challenge1/2/3_labels.xlsx. They were never extracted: fetch_config.yaml deepdrid.extract.exclude matched exactly their
591 zip members (checked against the zip's central directory before the download) and no other member. If such a folder
is ever found on disk, the adapter raises before any table is read. It only checks the folder name and never lists or
reads the folder's contents.

Splits: each table's split comes from the folder name in its path (adapter_args.split_from / split_map), decided before
the table is opened. Only the tables in adapter_args.tables are opened. A table that resolves to test or to an unknown
split raises. Every row's image path must resolve to its table's split, and ctx.usable() is called before the image
is touched.
Set-B is test-like (coordinator decision 2026-10-24): adapter_args.test_like_splits [val] makes the official validation
folders (regular-fundus-validation/, ultra-widefield-validation/) behave like the official test folders. A table that
resolves to a test-like split raises exactly as a test table does, so adapter_args.tables lists only the training table,
and a split.use that names a test-like split raises before anything is read. Nothing below those folders is opened,
listed or read: no training records and no MSV items come from Set-B. The folders stay on disk from the 2026-10-19
extraction; only their names occur in split_map.

Screen captures (coordinator decision 2026-10-24): adapter_args.drop_patients lists the five regular-fundus training
patients 27, 96, 120, 130 and 330. All four images of each are 2230 x 1725 / 2232 x 1727 screen captures on a white
background with a red image-number, eye and date stamp ('02 L' / '2018-06-04'), unlike every other DeepDRiD image.
Their rows are skipped before any of their image files is touched (stat skip:drop_patients, 20 rows), in every
regular-fundus entry. Their files do not count as unreferenced. A kept screen capture could not slip through anyway:
its frame size has no corner_blackout geometry, so it would raise.

Corner black-out (coordinator decision 2026-10-24; adapter_args.corner_blackout, regular fundus only). All four images
of 49 patients (196 images, all 1976 x 1984 frames; 41 patients / 164 images in Set-A) carry burned-in white text in the
top-left corner, outside the field of view: a two-digit, age-like number, in some after a Chinese character cut off at
the frame edge. The text names no label but marks a subgroup with a different grade mix (registry adapter_args.overlays
of deepdrid_dr_grading). EVERY yielded regular-fundus image, with or without text, therefore gets the same treatment,
so a black corner is no cue: the top-left region outside its circular field of view is set to 0.
  Geometry: the field of view is the camera's fixed circular aperture, one per frame size. corner_blackout.frames maps
  '<width>x<height>' to [cx, cy, r] in pixel coordinates: x = column, y = row, pixel centres at integer coordinates,
  origin at the top-left pixel. The region is every pixel with x < cx, y < cy and (x - cx)^2 + (y - cy)^2 >
  (r + margin_px)^2, i.e. the frame's top-left quadrant around the disc centre, minus the field-of-view disc grown by
  margin_px. The margin leaves the disc's soft rim and a thin ring of background untouched, so no fundus pixel is
  blackened by a pixel or two of aperture jitter (corner_region). Values (measured 2026-10-24 on all 1,180 kept Set-A
  images: bounding box of the lit pixels plus a least-squares circle fit, within about 2 px in every well-exposed image)
  and the counts are documented in the registry YAMLs.
  Guard: lit pixels (max channel > 10; the background is 0 to 10) within guard_band_px of the grown disc, inside the
  region, would mean that the disc does not sit where the table says. More than guard_max_px of them raises, and so
  does a frame size without a table entry. The text lies 230 px or more outside the disc.
  Storage: the result is written once, as JPEG q<jpeg_quality> 4:4:4 by atomic rename, to
  <raw>/_derived/corner_blackout/<key>/<relpath>. The key hashes the frames table, margin and quality. The
  JPEG comment records the source byte size and mtime, the geometry and the counts, and an existing file is reused only
  when these match. Records keep the original relpath (group, split and compact key are unchanged), and `image` points to
  the derived file. The compact cache and every render therefore see the black corner, while the raw files stay
  untouched.
  Stats: corner_blackout_images (yielded images), corner_blackout_text_images (more than 15 near-white pixels, min
  channel > 170, in the region before the black-out: the overlay detector of 2026-10-19) and
  corner_blackout_lit_images (any lit pixel in the region).

Images: image_path is a Windows path '<split folder>\\<patient_id>\\<image_id>.jpg' without the Images/ level. Images
are therefore resolved as <split folder>/Images/<patient_id>/<image_id>.jpg, and image_path is only cross-checked
(stat image_path_differs). Every row resolves, and no image file is left without a row (stat unreferenced_image).
Quirk: UWF training patient 121's files are named l3.jpg and r2.jpg (rows 121_l3, 121_r2). When <image_id>.jpg is
missing, the file name without the '<patient_id>_' prefix is used (stat resolved_without_patient_prefix).

Labels: label_codes maps the integer code in the label column to the registry native, which is the Readme's string
verbatim. A null native drops the row (stat skip:dropped_code:<code>); UWF code 5, 'Image quality is low and cannot be
diagnosed and graded.', is dropped this way. An unknown code is counted as unknown_label:<column>=<value> and the row
is skipped (data_engine.adapters.check fails on it). On every run the natives are compared with the code strings in
the Readme next to each table (the Readme.docx table, or the Readme.txt list); any difference raises.

Regular DR grade (label_col_by_eye {l: left_eye_DR_Level, r: right_eye_DR_Level}): every row fills exactly one of the
two eye columns, the image's eye according to the CSV, and the grade is that value. Every eye of the CSV has two images
with the same grade (800 of 800 eyes), so in practice the grade is per eye. In 11 training rows (patients 56, 77, 164
and 167) the filled column contradicts the l/r letter of the file name. Wherever the optic disc is visible, the image
shows the eye of the file name (disc on the image's left = left eye, as in every consistent row; checked visually
2026-10-19), so the CSV put these images in the wrong eye. When all of such a patient's grades are equal (77, 164,
167: one grade for both eyes), every image's grade is unambiguous and the rows are kept (stat
eye_column_differs_from_file_name). When they differ (patient 56: CSV eyes {56_l1, 56_r3} grade 1 and {56_l3, 56_r2}
grade 0, while the true eyes are {l1, l3} and {r2, r3}), neither true eye's grade is known, so all of that patient's
images are skipped (skip:eye_grouping_conflict, 4 images). The quality entries keep these rows: their values are per
image and match the files (e.g. 56_r3's rim glare is Artifact 1, and 77_r4 / 77_r3, with no disc in view, have Field
definition 1 / 4). UWF rows give the eye in 'position' (right_eye / left_eye); it agrees with the file letter in all
204 rows (stat position_differs_from_file_name).

Groups and holdout: group = the patient folder '<part>/<split folder>/Images/<patient_id>' (group_from regex), so both
eyes and both views of a patient stay together. When several tables are read, their patient ids must be disjoint; the
adapter raises otherwise. UWF patients are a separate cohort, and their group strings never collide with regular-fundus
groups. The train/holdout slice is core's group hash keyed by the download group 'deepdrid', so all five regular-fundus
entries hold out the same patients. No other registry entry shares these patients, so no holdout_namespace is needed.
"""
from __future__ import annotations

import csv
import functools
import hashlib
import json
import os
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context

TEST_FOLDER = re.compile(r"online-challenge", re.I)
_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
LIT = 10                 # max(R, G, B) above this = lit pixel; the background outside the field of view is 0 to 10
WHITE = 170              # min(R, G, B) above this = near-white (burned-in text)
TEXT_MIN_PX = 15         # more near-white pixels than this in the corner region = an image with burned-in text
BLACKOUT_VERSION = 1     # bump when the derived pixels change for the same parameters


# ---- pure helpers (unit-tested) ---------------------------------------------------------------------------------
def parse_code(value) -> int | None:
    """Label cell -> integer code: ' 3 ' -> 3, '' -> None. Raises ValueError on anything that is not a whole number."""
    s = str(value if value is not None else "").strip()
    if s == "":
        return None
    if not s.isdigit():
        raise ValueError(f"not an integer code: {value!r}")
    return int(s)


def code_map(label_codes: dict) -> dict[int, str | None]:
    """adapter_args.label_codes (YAML int or str keys) -> {code: native or None}."""
    out = {}
    for k, v in (label_codes or {}).items():
        try:
            code = parse_code(k)
        except ValueError:
            code = None
        if code is None or code in out:
            raise AdapterError(f"bad or duplicate label_codes key {k!r}")
        out[code] = v
    if not out:
        raise AdapterError("adapter_args.label_codes is empty")
    return out


def eye_letter(image_id: str) -> str | None:
    """Eye letter of an image id or file stem: '56_l3' -> 'l', '1_r1' -> 'r', 'l3' -> 'l'; None without one."""
    m = re.search(r"(?:^|_)([lr])\d+$", str(image_id).strip())
    return m.group(1) if m else None


def filled_eye(row: dict, cols: dict[str, str]) -> tuple[str, str] | None:
    """(eye, cell) of the one non-empty eye column; None when no column or several are filled."""
    filled = [(eye, str(row.get(col) or "").strip()) for eye, col in cols.items() if str(row.get(col) or "").strip()]
    return filled[0] if len(filled) == 1 else None


def eye_conflict_patients(rows: list[dict], cols: dict[str, str]) -> tuple[set[str], int]:
    """Patients whose DR grades are ambiguous: at least one row's filled eye column contradicts the file-name letter
    AND the patient's grades are not all equal (so the misgrouped image's eye grade is unknown). Also returns the
    number of contradicting rows (kept or not)."""
    grades, conflict, n = defaultdict(set), set(), 0
    for r in rows:
        f = filled_eye(r, cols)
        if f is None:
            continue
        pid = str(r["patient_id"]).strip()
        grades[pid].add(f[1])
        letter = eye_letter(r["image_id"])
        if letter is not None and letter != f[0]:
            conflict.add(pid)
            n += 1
    return {p for p in conflict if len(grades[p]) > 1}, n


def image_candidates(patient_id: str, image_id: str) -> list[str]:
    """Paths below the split folder to try, in order: Images/<pid>/<image_id>.jpg, then the same name without the
    '<pid>_' prefix (UWF training patient 121 stores l3.jpg / r2.jpg for rows 121_l3 / 121_r2)."""
    pid, iid = str(patient_id).strip(), str(image_id).strip()
    if not re.fullmatch(r"\d+", pid) or not re.fullmatch(r"[A-Za-z0-9_]+", iid):
        raise AdapterError(f"unexpected patient_id / image_id {pid!r} / {iid!r}")
    out = [f"Images/{pid}/{iid}.jpg"]
    if iid.startswith(pid + "_"):
        out.append(f"Images/{pid}/{iid[len(pid) + 1:]}.jpg")
    return out


def image_path_matches(image_path: str, split_folder: str, patient_id: str, image_id: str) -> bool:
    """The table's image_path ('\\regular-fundus-training\\1\\1_l1.jpg', 'ultra-widefield-training\\1\\1_r1.jpg' or
    with '/') names <split folder>/<patient_id>/<image_id>.jpg."""
    parts = [p for p in re.split(r"[\\/]+", str(image_path).strip()) if p]
    return parts == [split_folder, str(patient_id).strip(), f"{str(image_id).strip()}.jpg"]


def docx_paragraphs(path: Path) -> list[str]:
    """Non-empty paragraph texts of a .docx body (table cells included), in document order."""
    with zipfile.ZipFile(path) as z:
        root = ET.fromstring(z.read("word/document.xml"))
    out = []
    for p in root.iter(f"{_W}p"):
        t = "".join(x.text or "" for x in p.iter(f"{_W}t")).strip()
        if t:
            out.append(t)
    return out


def txt_paragraphs(text: str) -> list[str]:
    """Readme.txt lines as paragraphs: '<TAB>3<TAB>severe NPDR ' -> ['3', 'severe NPDR'] and
    'DR_level   //Diabetic retinopathy grade ...' -> ['DR_level']."""
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.match(r"^(\d+)\s+(\S.*)$", line)
        if m:
            out += [m.group(1), m.group(2).strip()]
        else:
            out.append(re.split(r"\s*//", line, maxsplit=1)[0].strip())
    return out


def readme_codes(paragraphs: list[str], columns) -> dict[str, dict[int, str]]:
    """Code strings per column from a Readme's paragraphs: a paragraph equal to a column name opens that column;
    inside it, an integer paragraph directly followed by a non-integer paragraph is (code, string). `columns` must be
    every column the Readme describes (the table header), since each column name closes the previous section."""
    columns = set(columns)
    out: dict[str, dict[int, str]] = {}
    cur, prev = None, None
    for p in paragraphs:
        s = p.strip()
        if s in columns:
            cur, prev = s, None
            out.setdefault(cur, {})
            continue
        if cur is not None and prev is not None and prev.isdigit() and not s.isdigit():
            out[cur][int(prev)] = s
        prev = s
    return out


def check_readme(codes: dict[int, str | None], readme: dict[str, dict[int, str]], cols, where: str) -> None:
    """Every label column's Readme codes equal label_codes' codes, and each non-null native is the Readme's string."""
    for col in cols:
        doc = readme.get(col)
        if not doc:
            raise AdapterError(f"{where}: no code list for column {col!r} in the Readme")
        if set(doc) != set(codes):
            raise AdapterError(f"{where}: {col!r} codes {sorted(doc)} != label_codes {sorted(codes)}")
        for code, native in codes.items():
            if native is not None and doc[code] != native:
                raise AdapterError(f"{where}: {col!r} code {code} is {doc[code]!r} in the Readme, not {native!r}")


def parse_frames(frames) -> dict[tuple[int, int], tuple[float, float, float]]:
    """corner_blackout.frames {'<width>x<height>': [cx, cy, r]} -> {(width, height): (cx, cy, r)}."""
    if frames is not None and not isinstance(frames, dict):
        raise AdapterError(f"corner_blackout.frames must be a mapping, not {type(frames).__name__}")
    out = {}
    for k, v in (frames or {}).items():
        m = re.fullmatch(r"\s*(\d+)\s*x\s*(\d+)\s*", str(k))
        try:
            cx, cy, r = (float(x) for x in v)
        except (TypeError, ValueError):
            m = None
        if not m or (int(m.group(1)), int(m.group(2))) in out:
            raise AdapterError(f"corner_blackout.frames: bad or duplicate entry {k!r}: {v!r} (want '<w>x<h>': [cx, cy, r])")
        w, h = int(m.group(1)), int(m.group(2))
        if not (0 < cx < w and 0 < cy < h and r > 0):
            raise AdapterError(f"corner_blackout.frames: {k!r} centre ({cx}, {cy}) outside the frame or radius {r} <= 0")
        out[(w, h)] = (cx, cy, r)
    if not out:
        raise AdapterError("corner_blackout.frames is empty")
    return out


@functools.lru_cache(maxsize=16)
def corner_region(w: int, h: int, cx: float, cy: float, r: float, margin: float = 0.0) -> np.ndarray:
    """Boolean (h, w) map of the top-left region outside the circular field of view: the pixels (x = column, y = row,
    pixel centres at integer coordinates) with x < cx, y < cy and (x - cx)^2 + (y - cy)^2 > (r + margin)^2. Cached and
    read-only."""
    yy, xx = np.ogrid[:h, :w]
    out = (xx < cx) & (yy < cy) & ((xx - cx) ** 2 + (yy - cy) ** 2 > (r + margin) ** 2)
    out.flags.writeable = False
    return out


def blackout_corner(a: np.ndarray, circle, margin: float, band: float) -> dict[str, int]:
    """Set the corner region (corner_region with margin) of an RGB array (h, w, 3) to 0, in place. Returns counts taken
    before the black-out: lit_px (max channel > LIT) and white_px (min channel > WHITE) in the region, and near_lit_px,
    the lit pixels of the region within `band` px of the grown disc (the guard: the field of view reaching into it)."""
    h, w = a.shape[:2]
    cx, cy, r = circle
    region = corner_region(w, h, cx, cy, r, margin)
    near = region & ~corner_region(w, h, cx, cy, r, margin + band)
    lit = a.max(axis=2) > LIT
    counts = {"lit_px": int(np.count_nonzero(lit & region)),
              "white_px": int(np.count_nonzero((a.min(axis=2) > WHITE) & region)),
              "near_lit_px": int(np.count_nonzero(lit & near))}
    a[region] = 0
    return counts


def read_meta(path: Path) -> dict | None:
    """The JSON comment of a derived JPEG; None when the file is missing, unreadable or has no such comment."""
    try:
        with Image.open(path) as im:
            comment = im.info.get("comment")
        meta = json.loads(comment) if comment else None
    except (OSError, ValueError):
        return None
    return meta if isinstance(meta, dict) else None


def write_blackout(src: Path, dst: Path, circle, margin: float, band: float, guard_max: int, quality: int,
                   meta: dict) -> dict:
    """Write src with its corner region blacked out to dst (JPEG, 4:4:4, by atomic rename) and return meta plus the
    counts of blackout_corner, which are also stored as the JPEG comment. Raises, writing nothing, when more than
    guard_max lit pixels lie in the guard band."""
    with Image.open(src) as im:
        a = np.array(im.convert("RGB"))
    counts = blackout_corner(a, circle, margin, band)
    if counts["near_lit_px"] > guard_max:
        raise AdapterError(f"{src}: {counts['near_lit_px']} lit pixels within {band:g} px outside the field of view "
                           f"{list(circle)} + {margin:g} px in the top-left corner: the geometry does not fit this image")
    out = {**meta, **counts}
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    try:
        Image.fromarray(a).save(tmp, format="JPEG", quality=quality, subsampling=0,
                                comment=json.dumps(out, sort_keys=True).encode())
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)
    return out


# ---- adapter ----------------------------------------------------------------------------------------------------
class CornerBlackout:
    """adapter_args.corner_blackout (module docstring): the black-corner copy of each yielded regular-fundus image,
    written once below <raw>/_derived/corner_blackout/<key>/ and reused while its JPEG comment matches."""

    def __init__(self, ctx: Context, spec: dict):
        self.stats = ctx.stats
        self.frames = parse_frames(spec.get("frames"))
        self.margin = float(spec.get("margin_px", 8))
        self.band = float(spec.get("guard_band_px", 64))
        self.guard_max = int(spec.get("guard_max_px", 20))
        self.quality = int(spec.get("jpeg_quality", 95))
        if self.margin < 0 or self.band <= 0 or self.guard_max < 0 or not 50 <= self.quality <= 100:
            raise AdapterError(f"corner_blackout: bad margin_px / guard_band_px / guard_max_px / jpeg_quality in {spec}")
        key = {"v": BLACKOUT_VERSION, "margin": self.margin, "quality": self.quality,
               "frames": sorted([list(k), list(v)] for k, v in self.frames.items())}
        digest = hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:12]
        self.root = ctx.raw / "_derived" / "corner_blackout" / digest

    def apply(self, src: Path, rel: str) -> tuple[Path, list[int]]:
        """(derived image, [width, height]) for the raw image src at relpath rel."""
        with Image.open(src) as im:                    # header only
            w, h = im.size
        circle = self.frames.get((w, h))
        if circle is None:
            raise AdapterError(f"{rel}: frame {w}x{h} has no field-of-view geometry in corner_blackout.frames "
                               f"(measure it before using this image)")
        st = src.stat()
        want = {"v": BLACKOUT_VERSION, "src_bytes": st.st_size, "src_mtime_ns": st.st_mtime_ns, "frame": [w, h],
                "circle": list(circle), "margin": self.margin, "band": self.band, "quality": self.quality}
        dst = self.root / rel
        meta = read_meta(dst)
        if meta is None or any(meta.get(k) != v for k, v in want.items()) or \
                not all(isinstance(meta.get(k), int) for k in ("lit_px", "white_px", "near_lit_px")):
            meta = write_blackout(src, dst, circle, self.margin, self.band, self.guard_max, self.quality, want)
        elif meta["near_lit_px"] > self.guard_max:
            raise AdapterError(f"{rel}: {meta['near_lit_px']} lit pixels in the guard band (corner_blackout.guard_max_px "
                               f"{self.guard_max})")
        self.stats["corner_blackout_images"] += 1
        if meta["white_px"] > TEXT_MIN_PX:
            self.stats["corner_blackout_text_images"] += 1
        if meta["lit_px"]:
            self.stats["corner_blackout_lit_images"] += 1
        return dst, [w, h]


def _read_table(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise AdapterError(f"{path.name}: empty table")
    seen = Counter((str(r.get("patient_id", "")).strip(), str(r.get("image_id", "")).strip()) for r in rows)
    dup = [k for k, v in seen.items() if v > 1]
    if dup:
        raise AdapterError(f"{path.name}: duplicate (patient_id, image_id) rows, e.g. {dup[:3]}")
    return rows


def _readme(folder: Path) -> list[str]:
    if (folder / "Readme.docx").exists():
        return docx_paragraphs(folder / "Readme.docx")
    if (folder / "Readme.txt").exists():
        return txt_paragraphs((folder / "Readme.txt").read_text(encoding="utf-8", errors="replace"))
    raise AdapterError(f"no Readme.docx / Readme.txt next to the table in {folder}")


def _refuse_test_folders(base: Path) -> None:
    """Official test folders must never be on disk (fetch_config.yaml deepdrid.extract.exclude). Only the names of
    base's children and grandchildren are checked; nothing inside a test folder is listed or read."""
    for p in sorted(base.iterdir()):
        subs = [p] + (sorted(p.iterdir()) if p.is_dir() and not TEST_FOLDER.search(p.name) else [])
        for sub in subs:
            if TEST_FOLDER.search(sub.name):
                raise AdapterError(f"official test material on disk: {sub} (must never be extracted; delete it)")


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    root = str(a.get("root") or ".").strip("/")
    base = ctx.raw / root
    if not base.is_dir():
        raise AdapterError(f"{base} not found")
    _refuse_test_folders(base)
    codes = code_map(a.get("label_codes"))
    by_eye = a.get("label_col_by_eye")
    if bool(by_eye) == bool(a.get("label_col")):
        raise AdapterError("set exactly one of adapter_args.label_col / label_col_by_eye")
    cols = {str(k): v for k, v in by_eye.items()} if by_eye else None
    label_cols = list(cols.values()) if cols else [a["label_col"]]
    tables = a.get("tables") or {}
    if not tables:
        raise AdapterError("adapter_args.tables is empty")
    test_like = {str(s) for s in a.get("test_like_splits") or []}
    use = set(ctx.entry["split"].get("use", ["train", "val"]))
    if test_like & use:
        raise AdapterError(f"split.use {sorted(use)} names test-like split(s) {sorted(test_like & use)} "
                           f"(adapter_args.test_like_splits): they are never read")
    drop = {str(p).strip() for p in a.get("drop_patients") or []}
    blackout = CornerBlackout(ctx, a["corner_blackout"]) if a.get("corner_blackout") else None

    patients: dict[str, set[str]] = {}
    plan = []
    for key, table in tables.items():
        rel_table = f"{root}/{table}"
        split = ctx.official_split(rel_table)            # from the folder name, before the table is opened
        if split == "test" or split in test_like or split != key:
            raise AdapterError(f"table {table!r} resolves to split {split!r} (listed as {key!r}); official test and "
                               f"test-like tables are never read")
        if not ctx.usable(split):
            continue
        plan.append((split, ctx.raw / rel_table))

    for split, path in plan:
        folder = path.parent
        rows = _read_table(path)
        header = list(rows[0].keys())
        missing = [c for c in ["patient_id", "image_id", "image_path"] + label_cols if c not in header]
        if missing:
            raise AdapterError(f"{path.name}: missing columns {missing}")
        check_readme(codes, readme_codes(_readme(folder), header), label_cols, folder.name)
        ctx.stats[f"table_rows:{split}"] += len(rows)
        pids = {str(r["patient_id"]).strip() for r in rows}
        for other, ids in patients.items():
            if ids & pids:
                raise AdapterError(f"patients in both {other} and {split}: {sorted(ids & pids)[:5]}")
        patients[split] = pids
        ambiguous, n_conflict = eye_conflict_patients(rows, cols) if cols else (set(), 0)
        if n_conflict:
            ctx.stats["eye_column_differs_from_file_name"] += n_conflict
        used, dropped = set(), set()
        for row in rows:
            pid, iid = str(row["patient_id"]).strip(), str(row["image_id"]).strip()
            cands = image_candidates(pid, iid)
            rel = f"{folder.relative_to(ctx.raw).as_posix()}/{cands[0]}"
            row_split = ctx.official_split(rel)
            if row_split != split:
                raise AdapterError(f"{rel} resolves to split {row_split!r}, its table to {split!r}")
            if not ctx.usable(row_split):
                continue
            if pid in drop:                              # screen captures: skipped before any image file is touched
                ctx.stats["skip:drop_patients"] += 1
                dropped.update(cands)
                continue
            if not image_path_matches(row.get("image_path", ""), folder.name, pid, iid):
                ctx.stats["image_path_differs"] += 1
            if a.get("eye_col"):
                pos = str(row.get(a["eye_col"]) or "").strip().lower()
                if pos[:1] != eye_letter(iid):
                    ctx.stats["position_differs_from_file_name"] += 1
            found = next((c for c in cands if (folder / c).is_file()), None)
            if found is None:
                ctx.stats["skip:missing_image"] += 1
                continue
            used.add(found)
            if found != cands[0]:
                ctx.stats["resolved_without_patient_prefix"] += 1
            if cols:
                if pid in ambiguous:
                    ctx.stats["skip:eye_grouping_conflict"] += 1
                    continue
                f = filled_eye(row, cols)
                if f is None:
                    ctx.stats["skip:eye_columns_not_exactly_one"] += 1
                    continue
                col, cell = cols[f[0]], f[1]
            else:
                col, cell = a["label_col"], row.get(a["label_col"])
            try:
                code = parse_code(cell)
            except ValueError:
                code = -1
            if code is None:
                ctx.stats["skip:empty_label"] += 1
                continue
            if code not in codes:
                ctx.stats[f"unknown_label:{col}={str(cell).strip()}"] += 1
                continue
            native = codes[code]
            if native is None:
                ctx.stats[f"skip:dropped_code:{code}"] += 1
                continue
            rel = f"{folder.relative_to(ctx.raw).as_posix()}/{found}"
            if blackout is None:
                yield ctx.record(folder / found, rel, split, labels=[native])
            else:
                image, size = blackout.apply(folder / found, rel)
                yield ctx.record(image, rel, split, labels=[native], size=size)
        on_disk = {p.relative_to(folder).as_posix() for p in (folder / "Images").rglob("*") if p.is_file()}
        if on_disk - used - dropped:
            ctx.stats["unreferenced_image"] += len(on_disk - used - dropped)
    seen = set().union(*patients.values()) if patients else set()
    if drop - seen:
        ctx.stats["drop_patients_not_in_tables_read"] += len(drop - seen)
