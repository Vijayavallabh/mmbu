"""CDD-CESM adapter (registry cdd_cesm_pathology, cdd_cesm_density and cdd_cesm_finding; download_group cdd_cesm, one
holdout for all).

Layout (verified 2026-12-26 on TCIA Faspex package 621 and the annotation workbook): <raw>/<image_root>/<folder of
adapter_args.image_folders>/P<patient>_<L|R>_<DM|CM>_<CC|MLO>[_2 or 2].jpg and
<raw>/<annotation_table>, sheet 'all': one row per image (2,006 rows, 326 patients) with Image_name, Patient_ID, Side,
Type (DM low energy, CESM subtracted), 'Breast density (ACR)' (A, B, C, D or '_'), View and
'Pathology Classification/ Follow up' (Normal, Benign, Malignant). No split anywhere, so every image is official 'train'.

Label = the row's label_col value, verbatim. adapter_args.missing_values are skipped and counted; adapter_args.image_type
(DM or CESM) keeps one image type. A row whose name disagrees with its patient, side, type or view, a row without exactly
one file and an image without a row raise (files listed in adapter_args.extra_files are never read). Group = patient.
Images that are byte-identical join their patients; a copy is used once, and a copy set with two labels is dropped."""
from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from typing import Iterator

from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.bmcells49 import read_xlsx
from data_engine.adapters.custom.near_dup_tiers import union_groups
from data_engine.guard import assert_not_quarantined

NAME = re.compile(r"^P(?P<p>\d+)_(?P<side>[LR])_(?P<type>DM|CM)_(?P<view>CC|MLO)_?\d?$")
TYPES = {"DM": "DM", "CM": "CESM"}


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if not a.get("label_col"):
        raise AdapterError(f"{ctx.entry['id']}: adapter_args.label_col is not set (see training_hold)")
    if not ctx.usable("train"):
        return
    rows = read_xlsx(ctx.raw / a["annotation_table"])[a["sheet"]]
    if len(rows) != int(a["expected_rows"]) or a["label_col"] not in rows[0]:
        raise AdapterError(f"cdd_cesm: {len(rows)} rows, columns {list(rows[0])}")
    files, extra = defaultdict(list), set(a.get("extra_files") or [])
    for folder in a["image_folders"]:
        for p in sorted((ctx.raw / a["image_root"] / folder).iterdir()):
            if p.name in extra:
                ctx.stats["skip:extra_file"] += 1
            elif p.name != ".aspera_done":
                files[p.stem.strip()].append(p)
    names = [r["Image_name"] for r in rows]
    bad = sorted(set(names) ^ set(files)) + sorted(n for n in files if len(files[n]) != 1)
    if bad or len(set(names)) != len(names):
        raise AdapterError(f"cdd_cesm: table and files disagree or a name repeats, e.g. {bad[:5]}")
    first, links, by_md5 = {}, [], defaultdict(list)
    for r in rows:
        m = NAME.match(r["Image_name"])
        if not m or (m["p"], m["side"], TYPES[m["type"]], m["view"]) != (r["Patient_ID"], r["Side"], r["Type"], r["View"]):
            raise AdapterError(f"cdd_cesm: the name {r['Image_name']!r} disagrees with its row")
        md5 = hashlib.md5(files[r["Image_name"]][0].read_bytes()).hexdigest()
        links.append((first.setdefault(md5, r["Patient_ID"]), r["Patient_ID"]))
        by_md5[md5].append(r)
    group = union_groups(sorted({r["Patient_ID"] for r in rows}), links)
    missing = set(a.get("missing_values") or [])
    for copies in by_md5.values():
        rs = [r for r in copies if a.get("image_type") in (None, r["Type"])]
        ctx.stats["skip:image_type"] += len(copies) - len(rs)
        kept = [r for r in rs if r[a["label_col"]] not in missing]
        ctx.stats["skip:no_label"] += len(rs) - len(kept)
        if len({r[a["label_col"]] for r in kept}) > 1:
            ctx.stats["skip:conflicting_copies"] += len(kept)
            continue
        ctx.stats["skip:duplicate_image"] += max(0, len(kept) - 1)
        for r in kept[:1]:
            p = files[r["Image_name"]][0]
            with Image.open(p) as im:
                size = list(im.size)
            yield ctx.record(p, p.relative_to(ctx.raw).as_posix(), "train", labels=[r[a["label_col"]]], size=size,
                             group_override=f"P{group[r['Patient_ID']]}")
