"""CRIC Cervix cell classification adapter (registry entry cric_cervix_cells, download_group cric_cervix).

Layout (figshare collection 4960286 v2: 404 single files fetched by data_engine.download into <raw>/_downloads/, md5
verified against source.download; nothing is extracted):
  <32 hex>.png               400 RGB 1376 x 1020 microscope fields, one per figshare image item '#<image_id>'
  classifications.csv        one row per classified cell; header image_id, image_filename, image_doi, cell_id,
                             bethesda_system, nucleus_x, nucleus_y (adapter_args.expected_header)
  classifications.json       the same cells grouped per image: [{image_id, image_doi, image_name, classifications:
                             [{cell_id, bethesda_system, nucleus_x, nucleus_y}]}] (adapter_args.table_crosscheck)
  README.md                  the data-field descriptions
  cric_api_v1_imagens.json   the publisher's image catalogue; only 'id' and 'codigo_lamina' (slide code) are read
The release has no split and no test material: every image is official 'train' (core split_default), and the MSV
holdout is core's group hash by slide under adapter_args.holdout_namespace (= the download group).

Checks (AdapterError, before any record is yielded, so a partial or changed raw copy never becomes a record set):
  * the CSV header equals expected_header, every row has every field, ids and coordinates are integers;
  * the JSON holds exactly the CSV's cells (the same multiset of (image_id, file name, DOI, cell_id, class, x, y));
  * every bethesda_system string is a key of label_values (identity map onto the registry natives);
  * per-class row counts equal expected_counts (paper Table 2), when given;
  * cell_id is unique, image_id and image_filename correspond one to one, file names are '<32 hex>.png';
  * nucleus_x in 1..width and nucleus_y in 1..height of image_size, and nucleus_x <= annotated_width when given;
  * slide_groups ({slide code: image id ranges, e.g. '8-9,375'}) lists every image id of the table exactly once and
    no other id, and, when the catalogue file (slide_catalogue) is on disk, equals its codigo_lamina per image id after
    whitespace removal and upper-casing;
  * every table image is on disk with the size image_size (PNG header).

Cells: one per CSV row at the nucleus mark (1-based pixel indices per the export README, so the mark's centre is
(x - 0.5, y - 0.5) in the continuous pixel frame; the registry entry records the overlay check of the frame). Rows of
one image with identical coordinates AND class are one mark entered twice: they become one cell (lowest cell_id;
counted as duplicate_marks_collapsed). Rows at one point with different classes stay separate cells, so the purity
tests below drop both.

Records:
  * one field record per image (relpath '_downloads/<name>.png', the 1376 x 1020 PNG): a point_box-px square centred
    on each cell (clipped to the image) with its class, for box-grounded classification only: count None and
    detection_ok False (synthetic boxes; marking is not exhaustive), labels empty (a field is not a classification
    unit). With box_pure, a box is kept only when every other cell whose centre lies inside it has the same class
    (skip:box_impure). Fields nuclei_src ([x, y] mark centres in the SOURCE frame src_size, aligned with boxes; the
    compact cache rescales boxes and size to its stored frame but not these), cell_ids (aligned with boxes), image_id
    and image_doi.
  * crop records (ungrounded classification): crop_size-px squares around a cell, centred and shifted inward at the
    image border (never padded), written once to <raw>/_derived/crops<size>_q<quality>/<slide>/<stem>_x<x0>_y<y0>.jpg
    (JPEG, 4:4:4) and named by their window, so a changed geometry never reuses a stale file. A crop is a candidate
    when its window lies inside the annotated area (left of annotated_width, when given: the release marks no cell
    right of it, so purity cannot be checked there; skip:crop_unannotated_band) and every other cell centred inside
    it has the same class (skip:crop_impure). Boxes need no such rule: each is centred on its marked nucleus and
    names that cell. Per image, candidates are taken
    rarest class first (dataset-wide cell counts), then by a hash of the position, keeping at most
    max_crops_per_class per class (skip:crop_quota) and windows overlapping an already kept one of the image by IoU
    <= crop_max_iou (skip:crop_overlap). relpath '_downloads/<name>.png#crop<size>_x<x0>_y<y0>', group = the field's
    slide, labels [class], fields crop_box (source frame), nucleus_xy (crop frame), cell_id, image_id, image_doi,
    source_image and context_override (for consumers that honour per-record contexts).
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from PIL import Image

from data_engine.adapters.core import AdapterError, Context, clip_box

NAME = re.compile(r"^[0-9a-f]{32}\.png$")
ID_RANGE = re.compile(r"^(\d+)(?:-(\d+))?$")
HEADER = ["image_id", "image_filename", "image_doi", "cell_id", "bethesda_system", "nucleus_x", "nucleus_y"]


@dataclass(frozen=True)
class Cell:
    x: float                 # mark centre, continuous px of the source image (1-based pixel index - 0.5)
    y: float
    label: str               # registry native
    cell_id: int


# ---- slide groups ---------------------------------------------------------------------------------------------------
def expand_ids(spec) -> list[int]:
    """'8-9,375' -> [8, 9, 375]."""
    out: list[int] = []
    for part in str(spec).split(","):
        m = ID_RANGE.match(part.strip())
        if not m or (m.group(2) and int(m.group(2)) < int(m.group(1))):
            raise AdapterError(f"bad image id range {part!r} in slide_groups")
        out += range(int(m.group(1)), int(m.group(2) or m.group(1)) + 1)
    return out


def slide_of_image(slide_groups: dict) -> dict[int, str]:
    """{image_id: slide code} from adapter_args.slide_groups; an id listed under two codes raises."""
    out: dict[int, str] = {}
    for slide, spec in slide_groups.items():
        for i in expand_ids(spec):
            if i in out:
                raise AdapterError(f"image_id {i} is listed under slide codes {out[i]!r} and {str(slide)!r}")
            out[i] = str(slide)
    return out


def norm_slide(code) -> str:
    """Catalogue slide code -> group key: whitespace removed, upper-cased ('3625 ' -> '3625', 'iag' -> 'IAG')."""
    return re.sub(r"\s+", "", str(code)).upper()


def catalogue_slides(path: Path) -> dict[int, str]:
    """{image id: normalized codigo_lamina} of the publisher's catalogue (no other field is read)."""
    out: dict[int, str] = {}
    for row in json.loads(path.read_text()):
        i = int(row["id"])
        if i in out:
            raise AdapterError(f"{path.name}: image id {i} occurs twice")
        out[i] = norm_slide(row["codigo_lamina"])
    return out


# ---- label table ----------------------------------------------------------------------------------------------------
def _int(v, what: str) -> int:
    try:
        return int(str(v).strip())
    except ValueError:
        raise AdapterError(f"{what} {v!r} is not an integer") from None


def read_csv_cells(path: Path, header: list[str]) -> list[tuple]:
    """[(image_id, image_filename, image_doi, cell_id, bethesda_system, nucleus_x, nucleus_y)] of the CSV, in file order."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        head = next(reader, None)
        if head != list(header):
            raise AdapterError(f"{path.name}: header {head} differs from expected_header {list(header)}")
        col = {k: j for j, k in enumerate(head)}
        out = []
        for n, row in enumerate(reader, 2):
            if not row:
                continue
            if len(row) != len(head):
                raise AdapterError(f"{path.name} line {n}: {len(row)} fields, expected {len(head)}")
            out.append((_int(row[col["image_id"]], "image_id"), row[col["image_filename"]], row[col["image_doi"]],
                        _int(row[col["cell_id"]], "cell_id"), row[col["bethesda_system"]],
                        _int(row[col["nucleus_x"]], "nucleus_x"), _int(row[col["nucleus_y"]], "nucleus_y")))
    return out


def read_json_cells(path: Path) -> list[tuple]:
    """The same tuples from classifications.json (per image: image_id, image_name, image_doi, classifications)."""
    out = []
    for im in json.loads(path.read_text()):
        for c in im["classifications"]:
            out.append((_int(im["image_id"], "image_id"), im["image_name"], im["image_doi"],
                        _int(c["cell_id"], "cell_id"), c["bethesda_system"],
                        _int(c["nucleus_x"], "nucleus_x"), _int(c["nucleus_y"], "nucleus_y")))
    return out


def crosscheck(csv_rows: list[tuple], json_rows: list[tuple], name: str) -> None:
    a, b = Counter(csv_rows), Counter(json_rows)
    if a != b:
        only_csv, only_json = sorted((a - b).elements())[:3], sorted((b - a).elements())[:3]
        raise AdapterError(f"classifications.csv and {name} differ ({sum((a - b).values())} rows only in the CSV, "
                           f"{sum((b - a).values())} only in the JSON; e.g. {only_csv} / {only_json})")


def build_cells(rows: list[tuple], label_values: dict, width: int, height: int,
                stats: Counter) -> tuple[dict[int, list[Cell]], dict[int, tuple[str, str]], Counter]:
    """({image_id: cells in raster order}, {image_id: (file name, DOI)}, per-class ROW counts) after every table check."""
    meta: dict[int, tuple[str, str]] = {}
    owner: dict[str, int] = {}
    seen_ids: set[int] = set()
    row_counts: Counter = Counter()
    marks: dict[int, dict[tuple[int, int, str], int]] = {}
    for image_id, fname, doi, cell_id, raw_label, x, y in rows:
        key = raw_label.strip()
        if key not in label_values:
            raise AdapterError(f"unknown bethesda_system {raw_label!r} (cell_id {cell_id})")
        label = label_values[key]
        if cell_id in seen_ids:
            raise AdapterError(f"cell_id {cell_id} occurs twice")
        seen_ids.add(cell_id)
        if not NAME.match(fname):
            raise AdapterError(f"unexpected image_filename {fname!r} (expected '<32 hex>.png')")
        if meta.setdefault(image_id, (fname, doi)) != (fname, doi):
            raise AdapterError(f"image_id {image_id} has two file names or DOIs: {meta[image_id]} / {(fname, doi)}")
        if owner.setdefault(fname, image_id) != image_id:
            raise AdapterError(f"{fname} belongs to image_ids {owner[fname]} and {image_id}")
        if not (1 <= x <= width and 1 <= y <= height):
            raise AdapterError(f"cell_id {cell_id}: nucleus ({x}, {y}) outside 1..{width} x 1..{height}")
        row_counts[label] += 1
        per = marks.setdefault(image_id, {})
        if (x, y, label) in per:                 # the same mark entered twice
            stats["duplicate_marks_collapsed"] += 1
            per[(x, y, label)] = min(per[(x, y, label)], cell_id)
            continue
        per[(x, y, label)] = cell_id
    cells = {i: sorted((Cell(x - 0.5, y - 0.5, lab, cid) for (x, y, lab), cid in per.items()),
                       key=lambda c: (c.y, c.x, c.cell_id))
             for i, per in marks.items()}
    return cells, meta, row_counts


# ---- geometry -------------------------------------------------------------------------------------------------------
def square(cx: float, cy: float, side: float, width: int, height: int) -> list[float]:
    """A side-px square centred on (cx, cy), clipped to the image: [x, y, w, h]."""
    return clip_box([cx - side / 2, cy - side / 2, side, side], width, height)


def crop_window(cx: float, cy: float, side: int, width: int, height: int) -> tuple[int, int] | None:
    """Integer origin of a side-px window centred on (cx, cy) and shifted inward at the border; None if it cannot fit."""
    if side > width or side > height:
        return None
    x0 = int(round(min(max(cx - side / 2, 0.0), width - side)))
    y0 = int(round(min(max(cy - side / 2, 0.0), height - side)))
    return x0, y0


def pure(i: int, cells: list[Cell], x0: float, y0: float, w: float, h: float) -> bool:
    """True when every other cell centred inside [x0, x0+w) x [y0, y0+h) has the class of cell i."""
    lab = cells[i].label
    return all(j == i or c.label == lab or not (x0 <= c.x < x0 + w and y0 <= c.y < y0 + h)
               for j, c in enumerate(cells))


def iou(a: tuple[int, int], b: tuple[int, int], side: int) -> float:
    ix = max(0, min(a[0], b[0]) + side - max(a[0], b[0]))
    iy = max(0, min(a[1], b[1]) + side - max(a[1], b[1]))
    inter = ix * iy
    return inter / (2 * side * side - inter)


def select_crops(stem: str, cells: list[Cell], width: int, height: int, side: int, max_per_class: int,
                 max_iou: float, rank: dict, stats: Counter | None = None, *,
                 annotated_width: int | None = None) -> list[tuple[int, tuple[int, int]]]:
    """[(cell index, window origin)] of the crops kept for one image (see the module docstring)."""
    stats = stats if stats is not None else Counter()
    cand = []
    for i, c in enumerate(cells):
        win = crop_window(c.x, c.y, side, width, height)
        if win is None:
            stats["skip:crop_too_small_image"] += 1
            continue
        if annotated_width is not None and win[0] + side > annotated_width:
            stats["skip:crop_unannotated_band"] += 1
            continue
        if not pure(i, cells, win[0], win[1], side, side):
            stats["skip:crop_impure"] += 1
            continue
        tie = hashlib.sha1(f"{stem}:{c.x:.3f}:{c.y:.3f}".encode()).hexdigest()
        cand.append((rank.get(c.label, len(rank)), tie, i, win))
    cand.sort()
    kept: list[tuple[int, tuple[int, int]]] = []
    per_class: Counter = Counter()
    for *_, i, win in cand:
        lab = cells[i].label
        if per_class[lab] >= max_per_class:
            stats["skip:crop_quota"] += 1
            continue
        if any(iou(win, w2, side) > max_iou for _, w2 in kept):
            stats["skip:crop_overlap"] += 1
            continue
        kept.append((i, win))
        per_class[lab] += 1
    return kept


def _write_crop(src: Image.Image, win: tuple[int, int], side: int, dst: Path, quality: int) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.stem}.{os.getpid()}.tmp.jpg")
    src.crop((win[0], win[1], win[0] + side, win[1] + side)).save(tmp, format="JPEG", quality=quality, subsampling=0)
    os.replace(tmp, dst)


# ---- records --------------------------------------------------------------------------------------------------------
def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    label_values = {str(k).strip(): v for k, v in (a.get("label_values") or {n: n for n in natives}).items()}
    if set(label_values.values()) - natives:
        raise AdapterError(f"label_values map to non-registry labels {sorted(set(label_values.values()) - natives)}")
    width, height = (int(v) for v in a.get("image_size", (1376, 1020)))
    images = ctx.raw / a.get("images", "_downloads")
    box_side = float(a.get("point_box", 90))
    box_pure = bool(a.get("box_pure", True))
    detection_ok = bool(a.get("detection_ok", False))
    side = int(a.get("crop_size", 256))
    max_per_class = int(a.get("max_crops_per_class", 3))
    max_iou = float(a.get("crop_max_iou", 0.25))
    quality = int(a.get("jpeg_quality", 95))
    ns = a.get("holdout_namespace")
    crop_root = ctx.raw / "_derived" / f"crops{side}_q{quality}"

    # pass 1: the label table and every check (no image pixels are read)
    rows = read_csv_cells(ctx.raw / a.get("table", "_downloads/classifications.csv"),
                          a.get("expected_header") or HEADER)
    if a.get("table_crosscheck"):
        xpath = ctx.raw / a["table_crosscheck"]
        crosscheck(rows, read_json_cells(xpath), xpath.name)
        ctx.stats["table_crosschecked"] += 1
    cells_of, meta, row_counts = build_cells(rows, label_values, width, height, ctx.stats)
    expected = a.get("expected_counts")
    if expected is not None and dict(row_counts) != {k: int(v) for k, v in expected.items() if int(v)}:
        raise AdapterError(f"cells per class {dict(sorted(row_counts.items()))} differ from expected_counts {expected}")
    annotated_width = None if a.get("annotated_width") is None else int(a["annotated_width"])
    if annotated_width is not None:
        if not side <= annotated_width <= width:
            raise AdapterError(f"annotated_width {annotated_width} outside crop_size {side} .. image width {width}")
        beyond = [r[3] for r in rows if r[5] > annotated_width]
        if beyond:                                   # the annotated area is not what the registry entry records
            raise AdapterError(f"{len(beyond)} marks lie right of annotated_width {annotated_width} "
                               f"(cell_ids {beyond[:5]})")
    slides = slide_of_image(a.get("slide_groups") or {})
    if set(slides) != set(meta):
        raise AdapterError(f"slide_groups and the table disagree: image ids without a slide "
                           f"{sorted(set(meta) - set(slides))[:10]}, slide ids not in the table "
                           f"{sorted(set(slides) - set(meta))[:10]}")
    cat_path = ctx.raw / a.get("slide_catalogue", "_downloads/cric_api_v1_imagens.json")
    if cat_path.exists():
        cat = catalogue_slides(cat_path)
        bad = {i: (slides[i], cat.get(i)) for i in sorted(meta) if cat.get(i) != slides[i]}
        if bad:
            raise AdapterError(f"slide_groups differ from {cat_path.name} for {len(bad)} image ids, e.g. "
                               f"{dict(list(bad.items())[:5])} (slide_groups / catalogue)")
        ctx.stats["slides_checked_against_catalogue"] += 1
    missing = [meta[i][0] for i in sorted(meta) if not (images / meta[i][0]).is_file()]
    if missing:
        raise AdapterError(f"{len(missing)} images of the table are not in {images} (incomplete download?): {missing[:5]}")
    for i in sorted(meta):
        with Image.open(images / meta[i][0]) as im:
            if im.size != (width, height):
                raise AdapterError(f"{meta[i][0]} (image_id {i}) is {im.size[0]} x {im.size[1]}, expected {width} x {height}")
    listed = {m[0] for m in meta.values()}
    unlisted = sum(p.name not in listed for p in images.glob("*.png"))
    if unlisted:                                     # PNGs the table does not name (none in the release)
        ctx.stats["skip:image_without_cells"] += unlisted
    freq = Counter(c.label for cs in cells_of.values() for c in cs)
    rank = {lab: r for r, (lab, _) in enumerate(sorted(freq.items(), key=lambda t: (t[1], t[0])))}

    # pass 2: records, image by image in image_id order
    for image_id in sorted(meta):
        fname, doi = meta[image_id]
        cells, slide, stem = cells_of[image_id], slides[image_id], fname[: -len(".png")]
        rel = f"{images.relative_to(ctx.raw).as_posix()}/{fname}"
        split = ctx.official_split(rel)
        if not ctx.usable(split):                    # no official test material exists; kept for split_from overrides
            continue
        ctx.stats["images"] += 1
        ctx.stats["cells"] += len(cells)
        boxes, box_labels, nuclei, cell_ids = [], [], [], []
        for i, c in enumerate(cells):
            box = square(c.x, c.y, box_side, width, height)
            if box_pure and not pure(i, cells, *box):
                ctx.stats["skip:box_impure"] += 1
                continue
            boxes.append(box)
            box_labels.append(c.label)
            nuclei.append([c.x, c.y])
            cell_ids.append(c.cell_id)
        if boxes:
            rec = ctx.record(images / fname, rel, split, row={"slide_id": slide}, labels=[], boxes=boxes,
                             box_labels=box_labels, count=None, size=[width, height], detection_ok=detection_ok,
                             nuclei_src=nuclei, src_size=[width, height], cell_ids=cell_ids, image_id=image_id,
                             image_doi=doi)
            if rec["group"] != slide:
                raise AdapterError(f"group_from gave {rec['group']!r} for {rel!r}, expected {slide!r}")
            if ns:                                   # hash under the shared namespace (cric_cervix)
                rec["split"] = Context({"id": ns}, ctx.raw, ctx.work, a).assign(rec["group"])
            ctx.stats["field_records"] += 1
            yield rec
        else:
            ctx.stats["skip:image_without_box"] += 1

        picks = select_crops(stem, cells, width, height, side, max_per_class, max_iou, rank, ctx.stats,
                             annotated_width=annotated_width)
        src = None
        for i, win in picks:
            c = cells[i]
            dst = crop_root / slide / f"{stem}_x{win[0]:04d}_y{win[1]:04d}.jpg"
            if not dst.exists():
                if src is None:
                    with Image.open(images / fname) as im:
                        src = im.convert("RGB")
                _write_crop(src, win, side, dst, quality)
                ctx.stats["crops_written"] += 1
            rec = ctx.record(dst, f"{rel}#crop{side}_x{win[0]}_y{win[1]}", split, row={"slide_id": slide},
                             labels=[c.label], count=None, size=[side, side], detection_ok=detection_ok,
                             crop_box=[win[0], win[1], side, side],
                             nucleus_xy=[round(c.x - win[0], 2), round(c.y - win[1], 2)], cell_id=c.cell_id,
                             image_id=image_id, image_doi=doi, source_image=rel)
            if a.get("context_override"):
                rec["context_override"] = a["context_override"]
            if rec["group"] != slide:
                raise AdapterError(f"group_from gave {rec['group']!r} for {rel!r}, expected {slide!r}")
            if ns:
                rec["split"] = Context({"id": ns}, ctx.raw, ctx.work, a).assign(rec["group"])
            ctx.stats["crop_records"] += 1
            yield rec
