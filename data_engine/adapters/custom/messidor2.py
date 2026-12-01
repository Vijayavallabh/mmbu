"""Messidor-2 adapter (registry entry messidor2_dr_grading, download_group messidor2).

Layout (verified 2026-11-30 on Messidor2.zip, 2,455,224,292 bytes, sha256 3f33907a...7638: the ADCIS release as the user
uploaded it to the team's HF mirror, placed into _downloads/ from revision 79003c32) below <raw>/:
  _downloads/Messidor2.zip   outer zip, five STORED members (data descriptors, UTF-8 names):
      Messidor2/IMAGES.zip.001 .. .004   ONE zip cut into four byte parts (734,003,200 bytes x 3 + 253,175,547 bytes): the
                                         first part starts with a local header, the last ends with the end record (disk 0,
                                         1,749 entries), so the concatenation of the parts is the zip
      Messidor2/messidor-2.csv           the image pairing, 'left;right ' header (CRLF) and 874 rows, one examination per
                                         row: the left-eye and the right-eye image of one visit
  The inner zip holds IMAGES/ and 1,748 images: 1,058 PNG (Messidor-Original, stored; <yyyymmdd>_<nnnnn>_<dept>_PP.png,
  dept 0100 / 0200 / 0400; 1440 x 960 or 2240 x 1488 or 2304 x 1536 RGB) and 690 JPEG (Messidor-Extension, deflated;
  IM<nnnnnn>.JPG; 2240 x 1488 or 2304 x 1536 RGB). Every pairing name is one of these images, each exactly once.
  Messidor2/messidor-2.csv     extracted by `data_engine.download --local` (fetch_config messidor2.extract.include_from:
                               the CSV is the only member written)
  _fetch/kaggle/messidor_data.csv   Google's adjudicated grades (Kaggle google-brain/messidor2-dr-grades v1, CC0-1.0):
                               columns image_id, adjudicated_dr_grade (ICDR 0-4), adjudicated_dme, adjudicated_gradable
                               (adapter_args.grade_columns); a row whose image was judged ungradable has no DR grade.
                               Fetched only after the ledger stamp, by `data_engine.download` (the entry's kaggle ref,
                               pinned to version 1): fetchers.kaggle_fetch downloads the dataset zip into _fetch/kaggle/
                               and extracts both files (messidor_data.csv, messidor_readme.txt) there, without the
                               group's member list (test_kaggle_ref_lands_where_the_adapter_reads).

In place: the inner zip is read through a seekable view of the four stored parts' bytes inside Messidor2.zip; neither the
parts nor the inner zip are ever written to disk (the raw staging budget is shared). Each usable image is copied
byte-identical (CRC-checked by zipfile) to <work>/messidor2/IMAGES/<name>, where <work> is the work folder the caller
passes (data_engine.compact builds in compact/<entry>.building/work and verifies in a temporary folder under compact/). A
work folder below the raw staging root raises: the 2.5 GB of images must not land in raw/.

Labels: adapter_args.label_codes maps each integer DR grade to a native label. The grade table is joined to the images
by exact name, else by the lower-cased name stem (join_grades: the table may spell an extension differently, e.g. .jpg
for .JPG); the join must be one-to-one, every image exactly one row and every row one image, or the adapter raises
(stat grade_rows_joined_by_stem counts the rows joined by stem). A row yields a record only when its gradable flag is 1
and it has a grade: flag 0 -> stat skip:ungradable, no flag -> skip:no_gradable_flag, flag 1 without a grade ->
skip:gradable_without_grade. Grades outside label_codes, flags other than 0/1 and unreadable cells raise.

Copies (adapter_args.pixel_copies): pairs of images with identical pixels (measured 2026-11-30: 4 pairs, the two images
of examination 20051202_54555 equal those of 20051202_55484 and the two of 20051202_54744 those of 20051202_55582; the
files differ only outside the pixels). The adapter decodes these images and raises unless each pair is pixel-identical.
A pair with equal grades yields one record (the lower name; stat dup_copies_collapsed); a pair whose grades differ holds
two gradings of one image and yields nothing (stat skip:dup_grade_conflict).

Groups: one group per examination (the pairing row, keyed by its left image name), merged (union-find) with every
examination linked by a pixel copy or by adapter_args.same_retina: image pairs that show the same retina at two visits
(found 2026-11-30 with a fundus-specific copy check and confirmed by eye; the release names no patients, and such repeat
visits exist across Messidor-Original and Messidor-Extension). The group key is the lowest examination key of the merged
set. adapter_args.holdout_frac is 0 (overlap-prone: repeat patients across examinations cannot all be found), so every
record trains and the groups serve the whole-group reference dedup.
Splits: Messidor-2 has no official split; every record is 'train' (no split_from).
Guards: archive size, stored and unencrypted parts, inner names (pattern and IMAGES/ root), counts
(adapter_args.expected_counts), the pairing (each image once), the grade table (header, one row per image) and the
listed pairs.
"""
from __future__ import annotations

import bisect
import csv
import io
import os
import re
import shutil
import struct
import zipfile
from pathlib import Path, PurePosixPath
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.guard import assert_not_quarantined

NAME = re.compile(r"(\d{8}_\d{5}_\d{4}_PP\.png|IM\d{6}\.JPG)")
GRADE_COLUMNS = {"image": "image_id", "grade": "adjudicated_dr_grade", "gradable": "adjudicated_gradable"}


# ---- in-place view of the stored parts ------------------------------------------------------------------------------
class _Windows(io.RawIOBase):
    """Read-only seekable view of byte windows [(offset, size), ...] of one file, concatenated."""

    def __init__(self, path: Path, windows: list[tuple[int, int]]):
        self.path, self.windows = str(path), list(windows)
        self.starts = []
        total = 0
        for _, size in self.windows:
            self.starts.append(total)
            total += size
        self.total, self.pos, self.fh = total, 0, None

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self.pos = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.total}[whence] + offset
        return self.pos

    def readinto(self, buf) -> int:
        if self.fh is None:
            self.fh = open(self.path, "rb")
        view, n = memoryview(buf), 0
        while n < len(view) and self.pos < self.total:
            i = bisect.bisect_right(self.starts, self.pos) - 1
            off, size = self.windows[i]
            within = self.pos - self.starts[i]
            self.fh.seek(off + within)
            chunk = self.fh.read(min(len(view) - n, size - within))
            if not chunk:
                break
            view[n:n + len(chunk)] = chunk
            n += len(chunk)
            self.pos += len(chunk)
        return n

    def close(self) -> None:
        if self.fh is not None:
            self.fh.close()
            self.fh = None
        super().close()


def part_windows(outer: Path, parts: list[str]) -> list[tuple[int, int]]:
    """(data offset, size) of each named member of the outer zip; every part must be STORED and unencrypted."""
    with zipfile.ZipFile(outer) as z:
        infos = [z.getinfo(p) for p in parts]
    out = []
    with open(outer, "rb") as f:
        for info in infos:
            if info.compress_type != zipfile.ZIP_STORED or info.flag_bits & 0x1:
                raise AdapterError(f"messidor2: {info.filename} is not a stored, unencrypted member of {outer.name}")
            f.seek(info.header_offset)
            head = f.read(30)
            if head[:4] != b"PK\x03\x04":
                raise AdapterError(f"messidor2: no local header for {info.filename} at {info.header_offset}")
            nlen, xlen = struct.unpack_from("<2H", head, 26)
            out.append((info.header_offset + 30 + nlen + xlen, info.compress_size))
    return out


class open_inner:
    """Context manager: the inner zip (the concatenated parts) read in place; closes the view and the file on exit."""

    def __init__(self, outer: Path, parts: list[str]):
        self.reader = io.BufferedReader(_Windows(outer, part_windows(outer, parts)), buffer_size=1 << 20)
        self.zip = zipfile.ZipFile(self.reader)

    def __enter__(self) -> zipfile.ZipFile:
        return self.zip

    def __exit__(self, *exc) -> None:
        self.zip.close()
        self.reader.close()


# ---- tables ---------------------------------------------------------------------------------------------------------
def read_pairing(path: Path) -> list[tuple[str, str]]:
    """'left;right' rows -> [(left, right)], names stripped."""
    lines = [ln for ln in path.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
    if not lines or [c.strip().lower() for c in lines[0].split(";")] != ["left", "right"]:
        raise AdapterError(f"messidor2: {path.name} header {lines[0][:40] if lines else ''!r} is not 'left;right'")
    rows = []
    for ln in lines[1:]:
        cells = [c.strip() for c in ln.split(";")]
        if len(cells) != 2 or not all(NAME.fullmatch(c) for c in cells):
            raise AdapterError(f"messidor2: unexpected pairing row {ln[:80]!r}")
        rows.append((cells[0], cells[1]))
    return rows


def _int_or_none(text: str, what: str) -> int | None:
    t = (text or "").strip()
    if t == "" or t.lower() == "nan":
        return None
    try:
        v = float(t)
    except ValueError:
        raise AdapterError(f"messidor2: unreadable {what} {text!r}") from None
    if v != int(v):
        raise AdapterError(f"messidor2: non-integer {what} {text!r}")
    return int(v)


def _flag(text: str) -> int | None:
    """The gradable column: 1 or 0 (also written 1.0 / 0.0 or True / False); empty -> None; anything else raises."""
    t = (text or "").strip().lower()
    if t in ("true", "false"):
        return int(t == "true")
    v = _int_or_none(t, "gradable flag")
    if v not in (None, 0, 1):
        raise AdapterError(f"messidor2: gradable flag {text!r} is not 0 or 1")
    return v


def read_grades(path: Path, cols: dict) -> dict[str, tuple[int | None, int | None]]:
    """grade-table name -> (DR grade or None, gradable flag or None)."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        rd = csv.DictReader(f)
        missing = [c for c in cols.values() if c not in (rd.fieldnames or [])]
        if missing:
            raise AdapterError(f"messidor2: {path.name} lacks columns {missing} (header {rd.fieldnames})")
        out = {}
        for row in rd:
            name = (row[cols["image"]] or "").strip()
            if name in out:
                raise AdapterError(f"messidor2: {path.name} grades {name!r} twice")
            out[name] = (_int_or_none(row[cols["grade"]], "grade"), _flag(row[cols["gradable"]]))
    return out


def _stem(name: str) -> str:
    return PurePosixPath(name).stem.lower()


def join_grades(names: list[str], grades: dict[str, tuple]) -> tuple[dict[str, tuple], int]:
    """Grade rows onto the release's image names: by exact name, else by the lower-cased name stem (the image ids are
    unique without their extension: <yyyymmdd>_<nnnnn>_<dept>_PP and IM<nnnnnn>). One-to-one or AdapterError.
    Returns ({image name: (grade, gradable)}, number of rows joined by stem rather than by exact name)."""
    if set(grades) == set(names):
        return {n: grades[n] for n in names}, 0
    by_image, by_row = {}, {}
    for n in names:
        by_image.setdefault(_stem(n), []).append(n)
    for r in grades:
        by_row.setdefault(_stem(r), []).append(r)
    clash = sorted(k for d in (by_image, by_row) for k, v in d.items() if len(v) > 1)
    if clash:
        raise AdapterError(f"messidor2: name stems {clash[:3]} are not unique, so grade rows cannot be joined")
    if set(by_image) != set(by_row):
        raise AdapterError(f"messidor2: grade rows and images differ: {sorted(set(by_image) ^ set(by_row))[:3]}")
    joined = {by_image[k][0]: grades[by_row[k][0]] for k in by_image}
    return joined, sum(by_image[k][0] != by_row[k][0] for k in by_image)


class _Union:
    def __init__(self, keys):
        self.parent = {k: k for k in keys}

    def find(self, k):
        while self.parent[k] != k:
            self.parent[k] = self.parent[self.parent[k]]
            k = self.parent[k]
        return k

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            lo, hi = sorted((ra, rb))
            self.parent[hi] = lo                    # the lowest key is the root: groups are order-independent


def exam_groups(pairing: list[tuple[str, str]], links: list[list[str]]) -> dict[str, str]:
    """image name -> group key: the lowest left-image name of the examinations merged through the image links."""
    exam_of = {}
    for left, right in pairing:
        for n in (left, right):
            exam_of[n] = left
    u = _Union(sorted({left for left, _ in pairing}))
    for pair in links:
        a, b = pair
        if a not in exam_of or b not in exam_of:
            raise AdapterError(f"messidor2: linked image not in the pairing: {[n for n in pair if n not in exam_of]}")
        u.union(exam_of[a], exam_of[b])
    return {n: u.find(e) for n, e in exam_of.items()}


def _extract(z: zipfile.ZipFile, member: str, out: Path) -> Path:
    """Byte-identical copy of one inner member (reused when already complete)."""
    info = z.getinfo(member)
    if out.exists() and out.stat().st_size == info.file_size:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.part")
    with z.open(info) as src, open(tmp, "wb") as dst:
        shutil.copyfileobj(src, dst, 1 << 20)
    os.replace(tmp, out)
    return out


def _pixels(z: zipfile.ZipFile, member: str) -> np.ndarray:
    with Image.open(io.BytesIO(z.read(member))) as im:
        return np.asarray(im.convert("RGB"))


def iter_records(ctx: Context) -> Iterator[dict]:
    from data_engine.download import RAW
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    work = Path(ctx.work).resolve()
    if work == RAW.resolve() or RAW.resolve() in work.parents:
        raise AdapterError(f"messidor2: work folder {work} is inside the raw staging root {RAW}; run data_engine.compact "
                           "(it extracts into its build folder) or pass a work folder outside raw/")
    codes = {int(k): v for k, v in (a.get("label_codes") or {}).items()}
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    if sorted(codes) != [0, 1, 2, 3, 4] or set(codes.values()) != natives:
        raise AdapterError(f"messidor2: label_codes must map 0-4 onto the entry's natives {sorted(natives)}: {codes}")
    cols = {**GRADE_COLUMNS, **(a.get("grade_columns") or {})}
    outer = ctx.raw / a.get("archive", "_downloads/Messidor2.zip")
    if not outer.is_file():
        raise AdapterError(f"{outer} missing; the release is placed in _downloads/ (source.download)")
    if a.get("archive_bytes") is not None and outer.stat().st_size != int(a["archive_bytes"]):
        raise AdapterError(f"messidor2: {outer.name} is {outer.stat().st_size} bytes, expected {a['archive_bytes']}")
    pairing_path = ctx.raw / a.get("pairing", "Messidor2/messidor-2.csv")
    if not pairing_path.is_file():
        raise AdapterError(f"{pairing_path} missing; run `uv run python -m data_engine.download --local {ctx.entry['id']}`")
    grades_path = ctx.raw / a.get("grades", "_fetch/kaggle/messidor_data.csv")
    if not grades_path.is_file():
        raise AdapterError(f"{grades_path} missing; run `uv run python -m data_engine.download {ctx.entry['id']}` "
                           "(the kaggle ref)")
    parts = list(a.get("image_parts") or [])          # not 'parts': core runs one adapter pass per entry of that key
    if not parts:
        raise AdapterError("messidor2: adapter_args.image_parts must list the IMAGES.zip parts in order")
    root = str(a.get("inner_root", "IMAGES/"))
    expected = {str(k): int(v) for k, v in (a.get("expected_counts") or {}).items()}

    with open_inner(outer, parts) as z:
        names, stray = [], []
        for info in z.infolist():
            if info.is_dir():
                if info.filename != root:
                    stray.append(info.filename)
                continue
            rel = PurePosixPath(info.filename)
            if str(rel.parent) + "/" != root or not NAME.fullmatch(rel.name):
                stray.append(info.filename)
                continue
            names.append(rel.name)
        if stray:
            raise AdapterError(f"messidor2: unexpected inner members {stray[:3]} (expected {root}<image>)")
        if len(set(names)) != len(names):
            raise AdapterError("messidor2: repeated inner image names")
        pairing = read_pairing(pairing_path)
        paired = [n for row in pairing for n in row]
        if len(set(paired)) != len(paired) or set(paired) != set(names):
            raise AdapterError(f"messidor2: the pairing and the images differ: {sorted(set(paired) ^ set(names))[:3]}, "
                               f"{len(paired) - len(set(paired))} repeated pairing names")
        grades, by_stem = join_grades(names, read_grades(grades_path, cols))
        if by_stem:
            ctx.stats["grade_rows_joined_by_stem"] += by_stem
        counts = {"images": len(names), "exams": len(pairing), "png": sum(n.endswith(".png") for n in names),
                  "jpg": sum(n.endswith(".JPG") for n in names)}
        for k, v in expected.items():
            if k in counts and counts[k] != v:
                raise AdapterError(f"messidor2: {k} = {counts[k]}, expected {v} (counts {counts})")
        copies = [list(p) for p in a.get("pixel_copies") or []]
        same = [list(p) for p in a.get("same_retina") or []]
        for p in copies + same:
            if len(p) != 2 or p[0] == p[1] or any(n not in grades for n in p):
                raise AdapterError(f"messidor2: bad image pair {p}")
        for x, y in copies:                           # decoded here; any pixel difference raises
            if not np.array_equal(_pixels(z, root + x), _pixels(z, root + y)):
                raise AdapterError(f"messidor2: pixel_copies {x} and {y} differ")
        group_of = exam_groups(pairing, copies + same)
        skip = {}
        for x, y in copies:
            if grades[x][0] == grades[y][0] and grades[x][1] == grades[y][1]:
                skip[max(x, y)] = "dup_copies_collapsed"
            else:
                skip[x] = skip[y] = "skip:dup_grade_conflict"
        dest = Path(ctx.work) / "messidor2"
        for name in sorted(names):
            member = root + name
            split = ctx.official_split(member)
            if not ctx.usable(split):
                continue
            grade, gradable = grades[name]
            if gradable != 1:
                ctx.stats["skip:ungradable" if gradable == 0 else "skip:no_gradable_flag"] += 1
                continue
            if grade is None:
                ctx.stats["skip:gradable_without_grade"] += 1
                continue
            if grade not in codes:
                raise AdapterError(f"messidor2: {name} has grade {grade}, outside label_codes")
            if name in skip:
                ctx.stats[skip[name]] += 1
                continue
            path = _extract(z, member, dest / member)
            with Image.open(path) as im:
                size = [int(im.size[0]), int(im.size[1])]
            ctx.stats[f"grade:{grade}"] += 1
            yield ctx.record(path, member, split, labels=[codes[grade]], size=size, group_override=group_of[name])
