"""SICAPv2 adapter (registry entry sicapv2, download_group sicapv2).

Layout (Mendeley Data 9xxm58dvs3 v2, SICAPv2.zip extracted to <raw>/SICAPv2, verified 2026-10-04): images/<name>.jpg
(18,783 RGB 512x512 patches, flat, + Thumbs.db), masks/<name>.png (one 8-bit 512x512 mask per image), partition/
Validation/Val1..Val4/{Train,Test,TrainCribfriform,TestCribfriform}.xlsx, partition/Test/{Train,Test,TrainCribfriform,
TestCribfriform}.xlsx, wsi_labels.xlsx (slide_id, patient_id, Gleason_primary, Gleason_secondary; 155 slides, 95
patients) and readme.txt. openpyxl is not a project dependency, so the tables are read with a small stdlib reader.

Splits (official rotation Val1, registry split.official): Val1/Train.xlsx (7,472 patches, 56 patients) = train and
Val1/Test.xlsx (2,487 patches, 18 patients; a VALIDATION fold despite its name) = val. Their union equals
partition/Test/Train.xlsx (the cross-validation pool), and their slides and patients are disjoint. partition/Test/Test.xlsx
and TestCribfriform.xlsx (the held-out test group) are never opened. The split of every file in images/ is decided from
its name alone: listed in the train/val table -> train/val; a slide that has no patch in the cross-validation pool ->
'test' (the 31 test-group slides; 3,938 patches); an unlisted patch of a pool slide -> 'unknown' (4,886 patches that the
authors left out of the partition: per readme.txt the partition takes non-cancerous patches only from benign slides and
labels cancerous patches by majority vote). ctx.usable() runs before any file of an item is opened, so neither group
is read.

Labels: one-hot columns NC/G3/G4/G5 (exactly one 1 per row, checked) give the single patch label = the registry native
(the column name). G4C (cribriform glands; set only on G4 rows) is carried as `aux_flags`, never as a label, so G4 and
G4C never compete. Group = patient_id from wsi_labels.xlsx via the slide id (the name prefix before the first '_').

Masks: readme.txt documents 0..3, but the files hold the Gleason grade itself: values {0, 3, 4, 5} occur on the 9,959
train/val masks, every NC mask is all 0, and the majority non-zero value equals the table label on every sampled
cancerous patch. 0 is unannotated tissue/background (no region). Most minority-value pixels are label-map noise (8-connected
specks < 16 px along region boundaries, plus pinholes inside regions), so per grade value the module drops components
smaller than `min_region_area` px and fills enclosed holes smaller than that. Components of 256 px and more are real
annotation (slide-level polygons cut by the patch border, small glands, small G5 nests), hence the 256 px default. The
cleaned map is written once to <raw>/_derived/masks_min<min_region_area>/<stem>.png (values 0/3/4/5); the folder is keyed
by the threshold so that a changed threshold never reuses stale maps. Patches whose cleaned mask is empty (all NC) get no
mask fields.
"""
from __future__ import annotations

import os
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context

_M = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PR = "http://schemas.openxmlformats.org/package/2006/relationships"
EIGHT = np.ones((3, 3), dtype=bool)
TEST_TABLES = ("partition/Test/Test.xlsx", "partition/Test/TestCribfriform.xlsx")


def _col(ref: str | None, fallback: int) -> int:
    if not ref:
        return fallback
    n = 0
    for ch in re.match(r"[A-Z]+", ref).group(0):
        n = n * 26 + ord(ch) - 64
    return n - 1


def read_xlsx(path: Path) -> list[dict[str, str]]:
    """Rows of the first worksheet as {header: cell text} (shared/inline strings and numbers; stripped)."""
    with zipfile.ZipFile(path) as z:
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        rid = wb.find(f"{{{_M}}}sheets/{{{_M}}}sheet").get(f"{{{_R}}}id")
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        target = next(r.get("Target") for r in rels.findall(f"{{{_PR}}}Relationship") if r.get("Id") == rid)
        sheet = target.lstrip("/") if target.startswith("/") else f"xl/{target}"
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall(f"{{{_M}}}si"):
                shared.append("".join(t.text or "" for t in si.iter(f"{{{_M}}}t")))
        rows = []
        for r in ET.fromstring(z.read(sheet)).iter(f"{{{_M}}}row"):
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
    return [dict(zip(header, r + [""] * (len(header) - len(r)))) for r in rows[1:]]


def _on(v: str) -> bool:
    try:
        return float(v) == 1.0
    except ValueError:
        return False


def _num_key(v: str) -> str:
    """'667360' and '667360.0' -> '667360' (numeric cells may carry a float suffix)."""
    try:
        f = float(v)
        return str(int(f)) if f.is_integer() else v
    except ValueError:
        return v


def clean_label_map(lm: np.ndarray, values: list[int], min_area: int) -> np.ndarray:
    """Per value: drop 8-connected components < min_area and fill enclosed holes < min_area; first value wins ties."""
    out = np.zeros(lm.shape, dtype=np.uint8)
    for v in values:
        reg = lm == v
        if not reg.any():
            continue
        lab, _ = ndimage.label(reg, structure=EIGHT)
        keep = np.bincount(lab.ravel()) >= min_area
        keep[0] = False
        reg = keep[lab]
        if not reg.any():
            continue
        holes, n = ndimage.label(ndimage.binary_fill_holes(reg) & ~reg)
        if n:
            small = np.bincount(holes.ravel()) < min_area
            small[0] = False
            reg |= small[holes]
        out[reg & (out == 0)] = v
    return out


def _cleaned_mask(src: Path, dst: Path, values: list[int], min_area: int) -> np.ndarray:
    """Cleaned label map, cached at dst (an all-zero map is not written: NC masks are re-read, which is cheap)."""
    if dst.exists():
        return np.asarray(Image.open(dst))
    with Image.open(src) as m:
        if m.mode != "L":
            raise AdapterError(f"sicapv2: expected an 8-bit grayscale mask, got mode {m.mode!r} in {src}")
        lm = np.asarray(m)
    out = clean_label_map(lm, values, min_area)
    if out.any():
        tmp = dst.with_name(f".{dst.stem}.{os.getpid()}.tmp.png")
        Image.fromarray(out).save(tmp)
        tmp.replace(dst)
    return out


def _slide(name: str) -> str:
    return name.split("_", 1)[0]


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    root_rel = a.get("root", "SICAPv2")
    root = ctx.raw / root_rel
    id_col = a.get("id_column", "image_name")
    label_cols = list(a.get("label_columns", ["NC", "G3", "G4", "G5"]))
    flag_cols = list(a.get("aux_flag_columns") or [])
    mask_map = {int(k): v for k, v in (a.get("mask_values") or {}).items() if v is not None}
    values = sorted(mask_map)
    min_area = int(a.get("min_region_area", 256))

    tables: dict[str, dict[str, dict]] = {}
    for split, rel in (a.get("label_files") or {}).items():
        if split not in ("train", "val") or rel.replace("\\", "/").endswith(TEST_TABLES):
            raise AdapterError(f"sicapv2: refusing label file {rel!r} for split {split!r} (official test material)")
        tables[split] = {r[id_col]: r for r in read_xlsx(root / rel) if r.get(id_col)}
    if set(tables) != {"train", "val"}:
        raise AdapterError("sicapv2: adapter_args.label_files must name exactly the train and val tables")
    dup = set(tables["train"]) & set(tables["val"])
    if dup:
        raise AdapterError(f"sicapv2: {len(dup)} patches are listed in both the train and the val table")
    pool_slides = {_slide(n) for t in tables.values() for n in t}
    patient = {r["slide_id"]: _num_key(r["patient_id"]) for r in read_xlsx(root / a.get("slide_table", "wsi_labels.xlsx"))
               if r.get("slide_id")}

    out = ctx.raw / "_derived" / f"masks_min{min_area}"         # cache keyed by the cleaning threshold
    out.mkdir(parents=True, exist_ok=True)
    images_dir = a.get("images_dir", "images")
    for p in sorted((root / images_dir).iterdir()):
        if p.suffix.lower() != ".jpg":
            continue
        name = p.name
        split = next((s for s, t in tables.items() if name in t), None)
        if split is None:
            split = "unknown" if _slide(name) in pool_slides else "test"
        if not ctx.usable(split):                  # decided from the file name and the train/val tables only
            continue
        row = dict(tables[split][name])
        pos = [c for c in label_cols if _on(row.get(c, ""))]
        if len(pos) != 1:
            ctx.stats["skip:label_not_one_hot"] += 1
            continue
        label = ctx.map_value(pos[0])
        if label is None:
            continue
        slide = _slide(name)
        if slide in patient:
            row["patient_id"] = patient[slide]
        else:
            row["patient_id"] = f"slide:{slide}"
            ctx.stats["group_fallback:slide_without_patient"] += 1
        flags = [ctx.map_value(c) for c in flag_cols if _on(row.get(c, ""))]
        msrc = root / a.get("masks_dir", "masks") / f"{p.stem}.png"
        if not msrc.exists():
            ctx.stats["skip:no_mask"] += 1
            continue
        lm = _cleaned_mask(msrc, out / f"{p.stem}.png", values, min_area)
        with Image.open(p) as im:
            size = list(im.size)
        if tuple(lm.shape[::-1]) != tuple(size):
            ctx.stats["skip:mask_size_mismatch"] += 1
            continue
        fields = {"labels": [label], "size": size, "aux_flags": [f for f in flags if f]}
        present = [v for v in values if (lm == v).any()]
        if present:
            fields.update(mask=str(out / f"{p.stem}.png"), mask_values={str(v): mask_map[v] for v in present},
                          mask_labels=sorted({mask_map[v] for v in present}))
        elif label != "NC":
            ctx.stats["cancer_patch_without_mask_region"] += 1
        rel = f"{root_rel}/{images_dir}/{name}"
        yield ctx.record(p, rel, split, row=row, **fields)
