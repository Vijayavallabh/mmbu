"""RFMiD 2.0 adapter (registry entry rfmid_v2, download_group rfmid_v2).

Layout (verified 2026-10-04): the downloader extracted RFMiD2_0.zip into <raw>, which leaves three flat inner archives:
Training_set.zip (509 JPEGs + RFMiD_2_Training_labels.csv), Validation_set.zip (177 JPEGs +
RFMiD_2_Validation_labels.csv) and Test_set.zip. The split comes from the archive name (adapter_args.archives) and
ctx.usable() is called before an archive is opened, so Test_set.zip is never opened.
The label CSVs are single-byte text (Latin-1/cp1252; the only non-ASCII byte is the 0xA0 no-break space after the
header cell 'ON'): column ID, 51 condition columns (WNL, the 49 Table 1 codes and CME) and a trailing unnamed column
that a few rows fill with their positive count (ignore_cols). Condition cells are 0/1 and a 1 is a positive label.
Column names are stripped of whitespace (so 'ON\\xa0' -> 'ON') and mapped through label_values. Images are named
'<ID>.jpg' or '<ID>.JPG' and are matched case-insensitively. CSV rows without an image file and images without a CSV
row are skipped and counted, and no pairing is guessed: training rows 89 and 216 have no image, while Training_set.zip
79.jpg and 222.jpg have no row and could belong to another split.
Usable images are extracted once to <raw>/_derived/<split>/; relpath is '<archive>/<member>'.
"""
from __future__ import annotations

import csv
import io
import os
import zipfile
from pathlib import Path
from typing import Iterator

from PIL import Image

from data_engine.adapters.core import IMG_EXTS, AdapterError, Context


def _extract(z: zipfile.ZipFile, member: str, dest: Path) -> None:
    if dest.exists():
        return
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    tmp.write_bytes(z.read(member))
    tmp.replace(dest)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    id_col = a.get("id_col", "ID")
    ignore = {str(c).strip() for c in a.get("ignore_cols", [""])}
    for split, zname in a["archives"].items():
        if not ctx.usable(split):                       # decided from the archive name; a test archive is never opened
            continue
        zpath = ctx.raw / zname
        if not zpath.exists():
            raise AdapterError(f"split archive missing: {zpath}")
        out = ctx.raw / "_derived" / split
        out.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath) as z:
            members: dict[str, str] = {}
            for name in z.namelist():
                p = Path(name)
                if p.suffix.lower() in IMG_EXTS and not p.name.startswith("._"):
                    if p.stem in members:
                        raise AdapterError(f"{zname}: two images share the ID {p.stem!r}")
                    members[p.stem] = name
            text = z.read(a["label_csv"][split]).decode(a.get("encoding", "latin-1"))
            seen: set[str] = set()
            for row in csv.DictReader(io.StringIO(text)):
                iid = row[id_col].strip()
                seen.add(iid)
                labels: list[str] = []
                for col, v in row.items():
                    if col is None or col == id_col or col.strip() in ignore:
                        continue
                    v = (v or "").strip()
                    if v not in ("0", "1"):
                        ctx.stats["odd_label_cell"] += 1
                    if v != "1":
                        continue
                    lab = ctx.map_value(col)            # strips whitespace incl. the no-break space, then label_values
                    if lab is not None and lab not in labels:
                        labels.append(lab)
                if iid not in members:
                    ctx.stats["skip:row_without_image"] += 1
                    continue
                if not labels:
                    ctx.stats["skip:no_label"] += 1
                    continue
                member = members[iid]
                dest = out / Path(member).name
                _extract(z, member, dest)
                with Image.open(dest) as im:
                    size = list(im.size)
                yield ctx.record(dest, f"{zname}/{member}", split, row=row, labels=labels, size=size)
            ctx.stats["skip:image_without_row"] += len(set(members) - seen)
