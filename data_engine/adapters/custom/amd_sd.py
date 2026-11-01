"""AMD-SD adapter (registry entry amd_sd, download_group amd_sd).

Layout (figshare article 25513435 v1, AMD-SD.zip md5 0e391f57f76526f86e8b431bbf5b1157; downloaded and checked 2026-10-19):
  <raw>/AMD-SD/training.txt, validation.txt   one image name '<eye>_<x>.png' per line (ASCII, CRLF): 2,346 and 703
      names. No name is in both lists and all images of an eye are in one list: 125 training eyes and 31 test eyes
      (10, 11, 100-128). validation.txt is exactly the first 703 names in string order, a cut rather than a random draw.
  <raw>/AMD-SD/Demographics of the participants.xlsx   one sheet with the header 'Patient ID', 'Eye ID', 'Eye category'
      (OD/OS), 'Age(years)', 'Sex', 'time acquired' (naive / days after anti-VEGF treatment). Its 156 rows map eye IDs
      1-156 to 138 patient IDs: 18 patients have two eyes, and patient 17's two eyes (18 and 59) are both marked OS. No
      patient has eyes in both lists.
  <raw>/AMD-SD/images/<eye>/<eye>_<x>.png   RGB 1140 x 380 composites: the B-scan on the left (columns 0-569) and the
      expert mask on the right (columns 570-1139). Only the 2,346 training images are on disk. validation.txt is the
      paper's TEST partition despite its name, and its 31 eye folders were never extracted. The download ran in two
      passes: the lists and the table alone first, then the whole archive with fetch_config amd_sd.extract.exclude, which
      was built from validation.txt.

Splits: decided from the file name alone (adapter_args.split_lists, matched by base name), before any image is opened.
training.txt gives 'train' and validation.txt gives 'test' (never aliased to val; there is no official val split). Any
other name is 'unknown'. ctx.usable() rejects test and unknown. A validation.txt name found on disk raises AdapterError,
because official test images must never be extracted; the file itself is not opened.

Groups: the group is the patient ID, looked up in the demographics table via the eye ID (the folder name, which is also
the prefix of the file name), as 'patient_<id>'. Both eyes of a patient therefore share one group. The train/holdout
side is core's group hash keyed by the download group; no other registry entry shares these patients, so there is no
holdout_namespace. An eye missing from the table raises AdapterError.

Image: the left half, converted to 8-bit grey (PIL luma) and written once by atomic rename to
<raw>/_derived/<tag>/images/<eye>/<name>. The record's image is that file; its relpath stays the raw composite
'AMD-SD/images/<eye>/<name>'. The composite is never emitted, because its right half shows the answer. The left half is
exactly grey (R = G = B) except in the 11 columns next to the seam (559-569, on 1,830 of the 2,346 images), where the
mask's chroma bleeds in through compression blocks that straddle column 570. Luma keeps the B-scan. An image whose
channels differ by more than grey_tol more than seam_margin columns away from the seam is skipped
(skip:left_half_not_grey).

Mask decoding: the right half is not a clean palette. The masks were resampled, which left soft 4-6 px ramps at every
edge, and lossy-compressed with subsampled chroma before the PNG was written; the 2,346 masks hold 137,599 distinct
RGB values. Each pixel takes the nearest of black and the five adapter_args.mask_colors (max-abs RGB distance, ties go to
black). So a pixel is a class pixel when it is closer to the class colour than to black, which is about the midpoint of
an edge ramp (ramps jump from about 70 to about 190). The colour legend is from the paper's Data Records ('red pixels
representing SRF, pink pixels representing IS/OS, blue pixels representing PED, green pixels representing IRF, yellow
pixels representing SHRM, and black pixels representing the background'), checked against the anatomy on the B-scans;
the 'pink' band is magenta (255, 0, 255). Across the 2,346 masks, at most 0.47 % of an image's pixels lie farther than
off_palette_dist from every palette colour; 99.9 % of those lie within 3 px of a decoded region outline and the other
392 px are dim ramp tails (dark blue or dark red, decoded as background). An image above off_palette_max_frac is
skipped (skip:mask_off_palette).
Cleanup of the decoded map removes blend artifacts: a red/blue junction decodes as magenta, the red-tinted edge of a
yellow region as red, and a green edge with red bleed as yellow.
  1. Specks: every 8-connected component of a class smaller than speck_area px takes the most common value of its
     one-pixel ring. An embedded speck joins the region around it and an isolated one becomes background.
  2. Edge slivers: a component of which no pixel survives a 3 x 3 erosion (so it is at most 2 px wide), and whose ring
     is at least sliver_ring_frac other classes, takes the most common value of its ring.
On the 2,346 training masks these rules change 94 image label sets (SRF 46, PED 17, IS/OS 14, SHRM 10, IRF 7). Each
change removes one class that was present only as such artifacts: 91 involve fewer than 5 px, the other three 5, 5
and 27 px; the largest is a red sliver along a magenta/yellow junction. Small isolated regions (tiny IRF cysts, PED
tips) are kept. The cleaned map (0 = background, 1..5 = the classes in sorted native order) is written once to
<raw>/_derived/<tag>/masks/<eye>/<name>.

Records: mask_labels = labels = the classes present in the cleaned map. boxes = the 8-connected components of at least
min_area px of every class except box_exclude_labels; IS/OS, a band running across the scan, is mask-grounded only.
count is None. Images with no class left are skipped (skip:empty_mask; none on the 2026-10-19 download).

<tag> is 'v<DERIVE_VERSION>_<hash of seam_x, palette and cleanup args>', so changed args never reuse stale derived
files. Delete old tags by hand.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.masks import EIGHT, components
from data_engine.guard import assert_not_quarantined

DERIVE_VERSION = 1
NAME = re.compile(r"^(\d+)_(\d+)\.png$")
DEFAULTS = {"root": "AMD-SD", "seam_x": 570, "speck_area": 4, "sliver_ring_frac": 0.25, "min_area": 16,
            "grey_tol": 8, "seam_margin": 24, "off_palette_dist": 96, "off_palette_max_frac": 0.02}
_M = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PR = "http://schemas.openxmlformats.org/package/2006/relationships"


# ---- tables and lists ----------------------------------------------------------------------------------------------
def _col(ref: str | None, fallback: int) -> int:
    if not ref:
        return fallback
    n = 0
    for ch in re.match(r"[A-Z]+", ref).group(0):
        n = n * 26 + ord(ch) - 64
    return n - 1


def read_xlsx(path: Path) -> list[dict[str, str]]:
    """Rows of the first worksheet as {header: cell text} (shared/inline strings and numbers, stripped)."""
    with zipfile.ZipFile(path) as z:
        sheet = ET.fromstring(z.read("xl/workbook.xml")).find(f"{{{_M}}}sheets/{{{_M}}}sheet")
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels")).findall(f"{{{_PR}}}Relationship")
        target = next(r.get("Target") for r in rels if r.get("Id") == sheet.get(f"{{{_R}}}id"))
        part = target.lstrip("/") if target.startswith("/") else f"xl/{target}"
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            shared = ["".join(t.text or "" for t in si.iter(f"{{{_M}}}t"))
                      for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall(f"{{{_M}}}si")]
        rows = []
        for r in ET.fromstring(z.read(part)).iter(f"{{{_M}}}row"):
            cells: dict[int, str] = {}
            for c in r.findall(f"{{{_M}}}c"):
                t, v = c.get("t"), c.find(f"{{{_M}}}v")
                if t == "s":
                    val = shared[int(v.text)]
                elif t == "inlineStr":
                    val = "".join(x.text or "" for x in c.iter(f"{{{_M}}}t"))
                else:
                    val = v.text if v is not None else ""
                cells[_col(c.get("r"), max(cells, default=-1) + 1)] = (val or "").strip()
            if cells:
                rows.append([cells.get(i, "") for i in range(max(cells) + 1)])
    if not rows:
        return []
    header = rows[0]
    return [dict(zip(header, row + [""] * (len(header) - len(row)))) for row in rows[1:]]


def num_key(v) -> str:
    """'17', '17.0' and 17.0 -> '17' (spreadsheet cells may carry a float suffix); other text is kept, stripped."""
    s = str(v).strip()
    try:
        f = float(s)
    except ValueError:
        return s
    return str(int(f)) if f.is_integer() else s


def eye_patients(rows: list[dict[str, str]], eye_col: str = "Eye ID", patient_col: str = "Patient ID") -> dict[str, str]:
    """Eye ID -> patient ID from the demographics rows; an eye listed twice raises AdapterError."""
    out: dict[str, str] = {}
    for r in rows:
        eye, pat = num_key(r.get(eye_col, "")), num_key(r.get(patient_col, ""))
        if not eye:
            continue
        if not pat:
            raise AdapterError(f"amd_sd: eye {eye} has no patient ID")
        if eye in out:
            raise AdapterError(f"amd_sd: eye {eye} is listed twice in the demographics table")
        out[eye] = pat
    if not out:
        raise AdapterError(f"amd_sd: no rows with columns {eye_col!r} and {patient_col!r}")
    return out


def read_list(path: Path) -> list[str]:
    """Image names of a split list (one '<eye>_<x>.png' per line); any other line raises AdapterError."""
    names = [ln.strip() for ln in path.read_text(encoding="ascii").splitlines() if ln.strip()]
    bad = [n for n in names if not NAME.match(n)]
    if bad:
        raise AdapterError(f"amd_sd: {path.name}: {len(bad)} lines are not '<eye>_<x>.png', e.g. {bad[:3]}")
    return names


def name_splits(lists: dict[str, list[str]]) -> dict[str, str]:
    """Image name -> official split; a name in two lists raises AdapterError. The keys must be official split names
    (train/val/test, never aliases), and 'test' must be listed so that its images can be refused."""
    if set(lists) - {"train", "val", "test"} or "test" not in lists:
        raise AdapterError(f"amd_sd: split_lists must name train/val/test files including test, got {sorted(lists)}")
    out: dict[str, str] = {}
    for split, names in lists.items():
        for n in names:
            if out.get(n, split) != split:
                raise AdapterError(f"amd_sd: {n} is listed as {out[n]} and as {split}")
            out[n] = split
    return out


def parse_name(name: str) -> tuple[str, int]:
    """'12_3.png' -> ('12', 3)."""
    m = NAME.match(name)
    if not m:
        raise AdapterError(f"amd_sd: unexpected image name {name!r}")
    return m.group(1), int(m.group(2))


# ---- composite and mask --------------------------------------------------------------------------------------------
def palette_from_args(mask_colors: dict) -> tuple[np.ndarray, dict[int, str]]:
    """(K+1) x 3 palette with black first and the class colours in sorted native order; label value -> native."""
    by_native: dict[str, tuple[int, int, int]] = {}
    for key, native in (mask_colors or {}).items():
        if native is None:
            continue
        rgb = tuple(int(v) for v in str(key).replace(" ", "").split(","))
        if len(rgb) != 3 or not all(0 <= v <= 255 for v in rgb) or rgb == (0, 0, 0):
            raise AdapterError(f"amd_sd: bad mask colour {key!r}")
        if native in by_native:
            raise AdapterError(f"amd_sd: two colours for {native!r}")
        by_native[native] = rgb
    if not by_native:
        raise AdapterError("amd_sd: adapter_args.mask_colors is empty")
    natives = sorted(by_native)
    pal = np.array([(0, 0, 0)] + [by_native[n] for n in natives], dtype=np.int16)
    return pal, {i + 1: n for i, n in enumerate(natives)}


def split_composite(rgb: np.ndarray, seam_x: int) -> tuple[np.ndarray, np.ndarray]:
    """[B-scan | mask] H x 2*seam_x x 3 -> (left H x seam_x x 3, right H x seam_x x 3)."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[1] != 2 * seam_x:
        raise ValueError(f"composite of shape {rgb.shape} is not H x {2 * seam_x} x 3")
    return rgb[:, :seam_x], rgb[:, seam_x:]


def grey_deviation(left: np.ndarray, seam_margin: int) -> int:
    """Largest channel spread (max - min over R, G, B) of the left half more than seam_margin columns from the seam."""
    part = left[:, : max(0, left.shape[1] - seam_margin)].astype(np.int16)
    return int((part.max(axis=2) - part.min(axis=2)).max(initial=0))


def decode_mask(rgb: np.ndarray, palette: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """H x W x 3 -> (index of the nearest palette colour as uint8, its max-abs RGB distance). Ties go to the lower
    index, so a pixel exactly between black and a class colour stays background."""
    d = np.abs(rgb.astype(np.int16)[:, :, None, :] - palette.astype(np.int16)[None, None]).max(axis=3)
    return d.argmin(axis=2).astype(np.uint8), d.min(axis=2)


def _window(sl: tuple[slice, slice], shape: tuple[int, ...]) -> tuple[slice, slice]:
    ys, xs = sl
    return (slice(max(ys.start - 1, 0), min(ys.stop + 1, shape[0])),
            slice(max(xs.start - 1, 0), min(xs.stop + 1, shape[1])))


def _ring(comp: np.ndarray) -> np.ndarray:
    return ndimage.binary_dilation(comp, structure=EIGHT) & ~comp


def clean_label_map(lm: np.ndarray, n_values: int, speck_area: int, sliver_ring_frac: float,
                    stats=None) -> np.ndarray:
    """Speck and edge-sliver cleanup of a decoded label map (values 0..n_values-1); see the module docstring."""
    lm = lm.copy()
    for v in range(1, n_values):                       # 1. specks smaller than speck_area px
        cc, _ = ndimage.label(lm == v, structure=EIGHT)
        for i, sl in enumerate(ndimage.find_objects(cc), 1):
            if sl is None:
                continue
            win = _window(sl, lm.shape)
            comp = cc[win] == i
            if int(comp.sum()) >= speck_area:
                continue
            ring = lm[win][_ring(comp)]
            new = int(np.bincount(ring, minlength=n_values).argmax()) if ring.size else 0
            lm[win][comp] = new
            if stats is not None:
                stats["cleanup:speck"] += 1
    for v in range(1, n_values):                       # 2. edge slivers at most 2 px wide along another class
        cc, _ = ndimage.label(lm == v, structure=EIGHT)
        for i, sl in enumerate(ndimage.find_objects(cc), 1):
            if sl is None:
                continue
            win = _window(sl, lm.shape)
            comp = cc[win] == i
            if ndimage.binary_erosion(comp, structure=EIGHT).any():
                continue
            ring = lm[win][_ring(comp)]
            if not ring.size or float(((ring != 0) & (ring != v)).mean()) < sliver_ring_frac:
                continue
            lm[win][comp] = int(np.bincount(ring, minlength=n_values).argmax())
            if stats is not None:
                stats["cleanup:edge_sliver"] += 1
    return lm


def mask_fields(lm: np.ndarray, values: dict[int, str], box_exclude: set[str], min_area: int) -> dict:
    """Record fields from a cleaned label map: the classes present, and boxes around the components of at least
    min_area px of every class not in box_exclude."""
    present = [v for v in sorted(values) if (lm == v).any()]
    boxes, box_labels = [], []
    for v in present:
        if values[v] in box_exclude:
            continue
        for b in components(lm, v, min_area):
            boxes.append([float(t) for t in b])
            box_labels.append(values[v])
    labels = sorted({values[v] for v in present})
    return {"mask_values": {str(v): values[v] for v in present}, "mask_labels": labels, "labels": labels,
            "boxes": boxes, "box_labels": box_labels, "count": None, "size": [int(lm.shape[1]), int(lm.shape[0])]}


def derive_tag(seam_x: int, palette: np.ndarray, speck_area: int, sliver_ring_frac: float) -> str:
    key = json.dumps({"v": DERIVE_VERSION, "seam_x": int(seam_x), "palette": palette.tolist(),
                      "speck_area": int(speck_area), "sliver_ring_frac": float(sliver_ring_frac)}, sort_keys=True)
    return f"v{DERIVE_VERSION}_{hashlib.sha1(key.encode()).hexdigest()[:8]}"


def _save_png(arr: np.ndarray, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(arr).save(tmp)
    os.replace(tmp, dst)


# ---- adapter -------------------------------------------------------------------------------------------------------
def iter_records(ctx: Context) -> Iterator[dict]:
    a = {**DEFAULTS, **ctx.args}
    assert_not_quarantined(ctx.raw)
    root_rel = a["root"]
    root = ctx.raw / root_rel
    lists = {split: read_list(root / rel) for split, rel in (a.get("split_lists") or {}).items()}
    splits = name_splits(lists)
    table = a.get("patient_table") or {}
    patients = eye_patients(read_xlsx(root / table.get("file", "Demographics of the participants.xlsx")),
                            table.get("eye_column", "Eye ID"), table.get("patient_column", "Patient ID"))
    palette, values = palette_from_args(a.get("mask_colors"))
    box_exclude = set(a.get("box_exclude_labels") or [])
    unknown = box_exclude - set(values.values())
    if unknown:
        raise AdapterError(f"amd_sd: box_exclude_labels {sorted(unknown)} are not mask_colors natives")
    seam_x, min_area = int(a["seam_x"]), int(a["min_area"])
    speck_area, sliver_frac = int(a["speck_area"]), float(a["sliver_ring_frac"])
    derived = ctx.raw / "_derived" / derive_tag(seam_x, palette, speck_area, sliver_frac)

    images = root / "images"
    for eye_dir in sorted((p for p in images.iterdir() if p.is_dir()), key=lambda p: (len(p.name), p.name)):
        eye = eye_dir.name
        for path in sorted(eye_dir.iterdir(), key=lambda p: (len(p.name), p.name)):
            name = path.name
            split = splits.get(name, "unknown")
            if split == "test":                      # decided from the name; the file is never opened
                raise AdapterError(f"amd_sd: official test image {path} is on disk; it must never be extracted "
                                   "(fetch_config amd_sd.extract.exclude): delete it")
            if not ctx.usable(split):
                continue
            if parse_name(name)[0] != eye:
                ctx.stats["skip:name_folder_mismatch"] += 1
                continue
            if eye not in patients:
                raise AdapterError(f"amd_sd: eye {eye} is missing from the demographics table")
            img_out = derived / "images" / eye / name
            mask_out = derived / "masks" / eye / name
            if img_out.exists() and mask_out.exists():
                with Image.open(mask_out) as m:
                    lm = np.asarray(m)
                ctx.stats["derived_reused"] += 1
            else:
                with Image.open(path) as im:
                    rgb = np.asarray(im.convert("RGB"))
                try:
                    left, right = split_composite(rgb, seam_x)
                except ValueError:
                    ctx.stats["skip:composite_size"] += 1
                    continue
                if grey_deviation(left, int(a["seam_margin"])) > int(a["grey_tol"]):
                    ctx.stats["skip:left_half_not_grey"] += 1
                    continue
                raw_lm, dist = decode_mask(right, palette)
                if float((dist > int(a["off_palette_dist"])).mean()) > float(a["off_palette_max_frac"]):
                    ctx.stats["skip:mask_off_palette"] += 1
                    continue
                lm = clean_label_map(raw_lm, len(palette), speck_area, sliver_frac, ctx.stats)
                _save_png(lm.astype(np.uint8), mask_out)
                _save_png(np.asarray(Image.fromarray(np.ascontiguousarray(left)).convert("L")), img_out)
                ctx.stats["derived_written"] += 1
            fields = mask_fields(lm, values, box_exclude, min_area)
            if not fields["mask_labels"]:
                ctx.stats["skip:empty_mask"] += 1
                continue
            ctx.stats["images"] += 1
            yield ctx.record(img_out, f"{root_rel}/images/{eye}/{name}", split,
                             group_override=f"patient_{patients[eye]}", mask=str(mask_out), **fields)
