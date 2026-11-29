"""Helpers shared by the RAM-W600 and RAM-H1200 adapters (data_engine.adapters.custom.ram_w600 / ram_h1200) and the RAM-H1200
allow-list builder: a stdlib reader for the releases' Metadata.xlsx (openpyxl is not a project dependency), COCO box lookup by
image file name, and the mask helpers of the two segmentation modes."""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
from scipy import ndimage

from data_engine.adapters.core import AdapterError

_M = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PR = "http://schemas.openxmlformats.org/package/2006/relationships"
EIGHT = np.ones((3, 3), dtype=bool)


def _col(ref: str | None, fallback: int) -> int:
    if not ref:
        return fallback
    n = 0
    for ch in re.match(r"[A-Z]+", ref).group(0):
        n = n * 26 + ord(ch) - 64
    return n - 1


def read_xlsx(path: Path, sheet_name: str | None = None) -> list[dict[str, str]]:
    """Rows of one worksheet (default: the first) as {header: cell text}: shared / inline strings and numbers as stored,
    stripped. Rows whose cells are all empty are dropped; a missing sheet raises."""
    with zipfile.ZipFile(path) as z:
        sheets = ET.fromstring(z.read("xl/workbook.xml")).findall(f"{{{_M}}}sheets/{{{_M}}}sheet")
        sheet = next((s for s in sheets if sheet_name in (None, s.get("name"))), None)
        if sheet is None:
            raise AdapterError(f"{path.name}: no worksheet {sheet_name!r} (sheets {[s.get('name') for s in sheets]})")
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
            if any(cells.values()):
                rows.append([cells.get(i, "") for i in range(max(cells) + 1)])
    if not rows:
        return []
    header = rows[0]
    return [dict(zip(header, row + [""] * (len(header) - len(row)))) for row in rows[1:]]


def table_by(rows: list[dict[str, str]], key: str, path: Path) -> dict[str, dict[str, str]]:
    """{row[key]: row}; a missing column, an empty key or a key listed twice raises."""
    if rows and key not in rows[0]:
        raise AdapterError(f"{path.name}: no column {key!r} (columns {list(rows[0])})")
    out: dict[str, dict[str, str]] = {}
    for r in rows:
        k = r[key]
        if not k or k in out:
            raise AdapterError(f"{path.name}: {key} {k!r} is empty or listed twice")
        out[k] = r
    return out


def largest_component_box(mask: np.ndarray) -> tuple[list[float], int, int]:
    """([x, y, w, h] of the largest 8-connected component, its area, number of components) of a non-empty 2-D bool mask;
    ties go to the component that comes first in raster order."""
    lab, n = ndimage.label(mask, structure=EIGHT)
    areas = np.bincount(lab.ravel())[1:]
    k = int(np.argmax(areas)) + 1
    ys, xs = ndimage.find_objects(lab)[k - 1]
    return [float(xs.start), float(ys.start), float(xs.stop - xs.start), float(ys.stop - ys.start)], int(areas[k - 1]), int(n)


def paint_label_map(masks: list[tuple[int, np.ndarray]], shape: tuple[int, int]) -> np.ndarray:
    """uint8 label map from [(value, bool mask)], painted in DESCENDING area order (ties by value), so where two structures
    overlap on the radiograph the smaller one keeps its full extent and the larger one loses the overlapping sliver."""
    lm = np.zeros(shape, np.uint8)
    for value, m in sorted(masks, key=lambda vm: (-int(vm[1].sum()), vm[0])):
        lm[m] = value
    return lm
