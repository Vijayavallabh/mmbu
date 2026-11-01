"""Garden femoral neck fracture adapter (download_group garden_femoral_neck_ct): entry garden_femoral_neck_ct, role msv_ood
(evaluation only, never trained on; build_shards refuses it).

Layout (Zenodo record 22807611 = v5: classification.zip, metadata_all.csv and README.md.txt fetched 2026-10-24 by
data_engine.download with md5 verified; the zip was extracted without its official test folder (fetch_config.yaml
extract.exclude '*classification/test/*', 4,537 members) and then deleted; verified on disk 2026-10-25) under
<raw> = /home/prachh/work/mmbu/raw/garden_femoral_neck_ct:
  classification/{train,val}/<view>/<name>.jpg|JPG   15,410 JPEGs (train 12,367, val 3,043) in the six view folders
      {axial,coronal,3d_projection}_{original,occlusion_removed}. There is no test folder, and nothing outside train/ and val/
      is listed. classification/~$<garbled>.xlsx is a 165-byte Office lock file and is ignored.
  _downloads/253bb8fe65_content   metadata_all.csv. download.py names a file whose URL ends in '/content' after a hash of
      the URL. CRLF lines, header 'filename,garden_type,split,view_type', 13,751 rows (train 7,440, val 1,789, test 4,522).
      Only two rows hold bytes that are not UTF-8, and both are test rows. So the table is decoded with surrogateescape,
      every row whose split is not usable (test) is dropped before any other field is looked at, and a kept row that is not
      valid UTF-8 raises.

Labels: garden_type through adapter_args.label_values ('1'..'4' -> 'Type I'..'Type IV'; README: 'Garden classification
label (Types I-IV)'). A blank garden_type is skipped (skip:blank_label). On disk all 1,551 blank rows of the two original
views have dated file names ('<number>_<YYYYMMDD>_<series>_<instance>.jpg'), so no dated-name image carries a label. Any
other value raises. A row is joined to classification/<split>/<view_type>/<filename> (all 3,872 train/val rows of the two
original views exist on disk; a missing file raises). A file without a row is unlabelled and not emitted (stat
unlabelled_files:<view>).

Views: adapter_args.views (axial_original, coronal_original). For the 2,321 labelled originals, the *_occlusion_removed twin
is a byte-identical copy (2,200; the other 121 have no twin; checked 2026-10-25), and 3d_projection_* are volume
renderings. Neither is read.

Projection images: the coronal_original folder also holds projection images that are not CT reformats. They are plain
hip/pelvis radiographs (183 labelled files, 1,237-2,597 px a side) and CT localizer topograms (21 labelled files, 435 x 435,
with burned-in viewer text). They are recognised by the series number of the PACS-style name: adapter_args.projection
{view: coronal_original, series_below: 100} skips every name of that view whose series number is below 100. The rule was
checked by eye on all 204 labelled matches (each a radiograph or a topogram) and on samples of every other series, with a
background-statistics screen of all 2,117 remaining images: radiograph and topogram series are numbered 1-20, while CT
reformats are 502-606 or 1019-1063, and axial slices 2-22 or 1059. Skips are counted as
skip:projection:<radiograph|topogram>:<native>; the size, read from the file header, decides which of the two.

Names: every labelled image of the two views is named '<series>-<instance>_1_[WI_<YYYYMMDD>_]<8 hex digits>.jpg|JPG'
(PACS_NAME). The hex number is a PACS image id: within one series it rises by 1-4 per instance. A labelled image with any
other name raises.

Duplicates: files with identical decoded pixels are one image. The copy with the lowest image id is kept; the others are
counted as skip:duplicate_image. A copy pair under two labels raises. On disk there are 2 pairs, each of one axial
instance stored twice under consecutive image ids (one pair train + val, one pair val + val).

Groups (patient proxy): the README withholds patient ids, and the official split is not patient-level. Consecutive slices
of one series sit in both train and val (208 of the 299 labelled CT series clusters, a cluster being one series number with
image ids at most 8 apart). The group is therefore the CT exam, recovered from the image ids. All kept records are sorted by
image id and cut wherever two neighbours differ by more than adapter_args.link_gap (10,000). This links the axial and
coronal series of one exam. Evidence (the 299 clusters, 2026-10-25): all 344 cluster pairs closer than 10,000 carry the same
label. Pairs 10,000-20,000 apart disagree 15 times in 44, and beyond 100,000 the agreement is at chance level (33-45%,
against 42% for random cluster pairs). A group with two labels raises. On disk this gives 111 groups (Type I 4, Type II 11,
Type III 30, Type IV 66). The key is 'exam_<lowest image id, 8 hex digits>'.

Records: one per kept image. image = the raw JPEG; labels = [native]; size = [w, h]; plus view (the view folder), series
and instance (from the name). count stays None, and there are no boxes or masks (one ungrounded classification task).
role msv_ood: the MSV builder takes every record whatever its group-hash side (adapter_args.holdout_frac 1.0 puts them all
on the holdout side as well).

Privacy: about 300 of the CT images (a heuristic screen flags 303) carry burned-in viewer text: image time, IMA number,
scanner station name, and a numeric string cut off at the left edge. File names hold PACS ids. The adapter reads only pixels
and names; relpaths must never be published.
"""
from __future__ import annotations

import csv
import hashlib
import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.guard import assert_not_quarantined

COLUMNS = ("filename", "garden_type", "split", "view_type")
SPLITS = ("train", "val", "test")
VIEWS = ("axial_original", "axial_occlusion_removed", "coronal_original", "coronal_occlusion_removed",
         "3d_projection_original", "3d_projection_occlusion_removed")
PACS_NAME = re.compile(r"^(?P<series>\d+)-(?P<instance>\d+)_1_(?:WI_\d{8}_)?(?P<image_id>[0-9A-F]{8})\.(?:jpg|JPG)$")
RADIOGRAPH_MIN_SIDE = 1500        # projection images larger than this are plain radiographs; the rest are CT topograms


# ---- names, arguments ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class PacsName:
    series: int
    instance: int
    image_id: int                 # the 8 hex digits as an integer


def parse_name(name: str) -> PacsName | None:
    """'5-101_1_00ABC123.JPG' -> PacsName(5, 101, 0x00ABC123); None for any other name (dated or irregular names)."""
    m = PACS_NAME.match(name)
    if not m:
        return None
    return PacsName(int(m.group("series")), int(m.group("instance")), int(m.group("image_id"), 16))


def label_values(args: dict, natives: set[str]) -> dict[str, str]:
    """adapter_args.label_values ({garden_type value: native}); its values must cover exactly the entry's natives."""
    raw = args.get("label_values") or {}
    m = {str(k): v for k, v in raw.items()} if isinstance(raw, dict) else {}
    if not m or set(m.values()) != natives:
        raise AdapterError(f"garden_femoral_neck_ct: label_values {m} must map onto exactly the natives {sorted(natives)}")
    return m


def views(args: dict) -> list[str]:
    raw = args.get("views") or []
    v = [str(x) for x in raw] if isinstance(raw, list) else []
    if not v or set(v) - set(VIEWS) or len(set(v)) != len(v):
        raise AdapterError(f"garden_femoral_neck_ct: views {v} must be distinct names from {list(VIEWS)}")
    return v


def projection_rule(args: dict) -> tuple[str, int] | None:
    """adapter_args.projection {view, series_below} -> (view, series_below); None when unset."""
    p = args.get("projection")
    if not p:
        return None
    if not isinstance(p, dict) or p.get("view") not in VIEWS or int(p.get("series_below", 0)) < 1:
        raise AdapterError(f"garden_femoral_neck_ct: projection {p} needs a view from {list(VIEWS)} and series_below >= 1")
    return str(p["view"]), int(p["series_below"])


def link_gap(args: dict) -> int:
    g = int(args.get("link_gap", 0))
    if g < 1:
        raise AdapterError("garden_femoral_neck_ct: adapter_args.link_gap must be a positive image-id distance")
    return g


# ---- label table ---------------------------------------------------------------------------------------------------
def read_rows(path: Path) -> list[dict[str, str]]:
    """Every row of metadata_all.csv as {column: stripped text}. Undecodable bytes are kept as surrogate escapes, so
    callers must drop unusable rows before they rely on any other field (see usable_rows). A header other than COLUMNS,
    a row with another field count, or a row count that differs from the line count raises."""
    text = path.read_bytes().decode("utf-8", errors="surrogateescape")
    reader = csv.reader(io.StringIO(text, newline=""))
    header = next(reader, None)
    if header is None or tuple(h.strip().lstrip("\ufeff") for h in header) != COLUMNS:
        raise AdapterError(f"garden_femoral_neck_ct: {path.name}: header {header} is not {list(COLUMNS)}")
    rows = []
    for i, r in enumerate(reader, start=2):
        if not r:
            continue
        if len(r) != len(COLUMNS):
            raise AdapterError(f"garden_femoral_neck_ct: {path.name}: line {i} has {len(r)} fields, expected {len(COLUMNS)}")
        rows.append(dict(zip(COLUMNS, (c.strip() for c in r))))
    lines = sum(1 for ln in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")[1:] if ln.strip())
    if len(rows) != lines:
        raise AdapterError(f"garden_femoral_neck_ct: {path.name}: {len(rows)} rows parsed from {lines} lines (quoting?)")
    return rows


def _utf8(s: str) -> bool:
    try:
        s.encode("utf-8")
        return True
    except UnicodeEncodeError:
        return False


def usable_rows(ctx: Context, rows: Iterable[dict[str, str]], wanted_views: list[str]) -> list[dict[str, str]]:
    """Rows of usable splits (train/val) and wanted views. The split is decided first: a test row is dropped before any
    other field is examined (counted only, as skipped_split:test). An unknown split, or a kept row that is not valid
    UTF-8 or names an unknown view, raises."""
    out = []
    for r in rows:
        split = r["split"].lower()
        if split not in SPLITS:
            raise AdapterError(f"garden_femoral_neck_ct: unknown split value {r['split']!r}")
        if not ctx.usable(split):
            continue
        if not all(_utf8(v) for v in r.values()):
            raise AdapterError(f"garden_femoral_neck_ct: a {split} row of the label table is not valid UTF-8")
        if r["view_type"] not in VIEWS:
            raise AdapterError(f"garden_femoral_neck_ct: unknown view_type {r['view_type']!r}")
        ctx.stats[f"table_rows:{split}"] += 1
        if r["view_type"] in wanted_views:
            out.append(dict(r, split=split))
    return out


# ---- images --------------------------------------------------------------------------------------------------------
@dataclass
class Candidate:
    relpath: str                  # 'classification/<split>/<view>/<name>'
    path: Path
    split: str
    view: str
    name: PacsName
    label: str
    pixels: str = ""              # sha1 of mode, size and decoded pixels
    size: tuple[int, int] = (0, 0)
    mode: str = ""


def scan(c: Candidate) -> None:
    with Image.open(c.path) as im:
        if getattr(im, "n_frames", 1) != 1:
            raise AdapterError(f"garden_femoral_neck_ct: {c.relpath}: {im.n_frames} frames, expected one image")
        im.load()
        c.pixels = hashlib.sha1(f"{im.mode}|{im.size}|".encode() + im.tobytes()).hexdigest()
        c.size, c.mode = im.size, im.mode


def header_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as im:          # header only: pixels are not decoded
        return im.size


def keep_unique(cands: list[Candidate], stats) -> list[Candidate]:
    """One candidate per identical-pixel cluster: the lowest image id; the others are counted as skip:duplicate_image.
    A cluster under two labels raises."""
    clusters: dict[str, list[Candidate]] = {}
    for c in cands:
        clusters.setdefault(c.pixels, []).append(c)
    keep = set()
    for members in clusters.values():
        if len({c.label for c in members}) > 1:
            raise AdapterError(f"garden_femoral_neck_ct: identical pixels under two labels: {[c.relpath for c in members]}")
        best = min(members, key=lambda c: (c.name.image_id, c.relpath))
        keep.add(best.relpath)
        stats["skip:duplicate_image"] += len(members) - 1
    return [c for c in cands if c.relpath in keep]


def exam_groups(cands: list[Candidate], gap: int) -> dict[str, str]:
    """{relpath: group}: candidates sorted by image id, cut where neighbouring ids differ by more than `gap`; the key is
    'exam_<lowest image id as 8 hex digits>'. A group under two labels raises."""
    order = sorted(cands, key=lambda c: (c.name.image_id, c.relpath))
    out: dict[str, str] = {}
    start = prev = None
    labels: dict[str, set[str]] = {}
    for c in order:
        if prev is None or c.name.image_id - prev > gap:
            start = c.name.image_id
        prev = c.name.image_id
        key = f"exam_{start:08X}"
        out[c.relpath] = key
        labels.setdefault(key, set()).add(c.label)
    mixed = {k: sorted(v) for k, v in labels.items() if len(v) > 1}
    if mixed:
        raise AdapterError(f"garden_femoral_neck_ct: exam groups under two labels (link_gap {gap} too large?): {mixed}")
    return out


# ---- record iteration ----------------------------------------------------------------------------------------------
def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    values = label_values(a, natives)
    wanted = views(a)
    proj = projection_rule(a)
    gap = link_gap(a)
    root_name = str(a.get("root", "classification"))
    assert_not_quarantined(ctx.raw)
    table = ctx.raw / str(a.get("labels_csv", ""))
    assert_not_quarantined(table)
    if not a.get("labels_csv") or not table.is_file():
        raise AdapterError(f"garden_femoral_neck_ct: label table {table} is missing (adapter_args.labels_csv)")
    rows = read_rows(table)
    ctx.stats["table_rows"] = len(rows)
    kept = usable_rows(ctx, rows, wanted)
    use = [s for s in SPLITS if s != "test" and s in set(ctx.entry["split"].get("use", ["train", "val"]))]

    labelled: set[tuple[str, str, str]] = set()
    cands: list[Candidate] = []
    for r in kept:
        split, view, fn = r["split"], r["view_type"], r["filename"]
        relpath = f"{root_name}/{split}/{view}/{fn}"
        if (split, view, fn) in labelled:
            raise AdapterError(f"garden_femoral_neck_ct: {relpath} is listed twice in the label table")
        labelled.add((split, view, fn))
        path = ctx.raw / relpath
        if "/" in fn or not path.is_file():
            raise AdapterError(f"garden_femoral_neck_ct: {relpath} of the label table is not on disk")
        if not r["garden_type"]:
            ctx.stats["skip:blank_label"] += 1
            continue
        if r["garden_type"] not in values:
            raise AdapterError(f"garden_femoral_neck_ct: garden_type {r['garden_type']!r} is not in label_values")
        name = parse_name(fn)
        if name is None:
            raise AdapterError(f"garden_femoral_neck_ct: labelled image {relpath} does not have a PACS-style name")
        label = values[r["garden_type"]]
        if proj and view == proj[0] and name.series < proj[1]:
            assert_not_quarantined(path)
            kind = "radiograph" if max(header_size(path)) > RADIOGRAPH_MIN_SIDE else "topogram"
            ctx.stats[f"skip:projection:{kind}:{label}"] += 1
            continue
        cands.append(Candidate(relpath, path, split, view, name, label))

    for split in use:                                      # unlabelled files are counted, never opened
        for view in wanted:
            d = ctx.raw / root_name / split / view
            if not d.is_dir():
                raise AdapterError(f"garden_femoral_neck_ct: missing folder {d}")
            names = [p.name for p in d.iterdir() if p.is_file()]
            ctx.stats[f"files:{split}:{view}"] = len(names)
            ctx.stats[f"unlabelled_files:{view}"] += sum(1 for n in names if (split, view, n) not in labelled)
    if not cands:
        raise AdapterError(f"garden_femoral_neck_ct: no labelled CT images under {ctx.raw / root_name}")

    for c in cands:
        assert_not_quarantined(c.path)
        scan(c)
        ctx.stats[f"image:{c.mode}:{c.size[0]}x{c.size[1]}"] += 1
    cands = keep_unique(cands, ctx.stats)
    groups = exam_groups(cands, gap)
    ctx.stats["groups"] = len(set(groups.values()))
    for c in sorted(cands, key=lambda c: c.relpath):
        yield ctx.record(c.path, c.relpath, c.split, labels=[c.label], size=list(c.size), group_override=groups[c.relpath],
                         view=c.view, series=c.name.series, instance=c.name.instance)
