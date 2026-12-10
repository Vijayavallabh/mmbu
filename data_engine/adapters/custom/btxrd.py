"""BTXRD adapter (registry btxrd_bone_tumor; download_group btxrd).

Release: figshare 27865398 v1, BTXRD.zip (840,474,929 bytes, md5 59132a50...; Yao S et al., 'A Radiograph Dataset for the
Classification, Localization, and Segmentation of Primary Bone Tumors', Sci Data 12:88, 2025): 3,746 radiographs of limbs
and pelvis (1,879 normal, 1,525 benign, 342 malignant) from three centres, a summary table and a LabelMe json (rectangles
and polygons) per tumour image. Layout from the zip's central directory (read 2026-12-04 by range requests): BTXRD/images/
IMG<NNNNNN>.jpeg or .jpg (3,746: 3,719 + 27), BTXRD/Annotations/IMG<NNNNNN>.json (1,867), BTXRD/dataset.xlsx (the paper's 'dataset.csv'); an
Office lock file BTXRD/~$dataset(total).xlsx is never written (fetch_config btxrd).

Only the images of adapter_args.centers are used (registry license: centre 1 = the authors' three hospitals; centres 2 and 3
are images collected from Radiopaedia.org and MedPix, third-party material whose own terms the record's CC BY 4.0 cannot
grant). Rows of other centres are counted and never opened.

Checks (all raise AdapterError): the table's header holds every column used; it has adapter_args.expected_rows rows whose
image_ids are exactly the files in images/; each row's flags are consistent (tumor 0: no benign / malignant / subtype flag;
tumor 1: exactly one subtype, and benign or malignant as that subtype's group); per-centre counts of normal / benign /
malignant images equal adapter_args.expected (paper Table 2); a tumour image of a used centre has its LabelMe json with at
least one rectangle, inside the image. The one exception to 'exactly one subtype': the rows named in
adapter_args.multi_subtype_skip flag several subtypes of one group (the release, read 2026-12-07: IMG001276.jpeg, centre 1,
benign, osteochondroma and synovial osteochondroma), so they have no single label and are skipped (counted as
skip:multiple_subtypes); a listed row whose flags are anything else raises, and so does an unlisted multi-subtype row.

Records: one per image of a used centre: labels [subtype column name, or 'normal' when tumor = 0]; for tumour images the
LabelMe rectangles as boxes labelled with the image's subtype (the table's label, not the shape's free-text label, which is
counted in stats), count = number of rectangles, detection_ok false when rectangles and polygons differ in number (the paper
draws one box and one polygon per tumour instance). Groups: a pseudo-patient key (centre, age, gender, subtype and the
anatomical-site flags): the paper states that some images are other views of the same lesion and the table has no patient
id, so the views of one lesion share a group.

Copies (the rule of identical_files.py, as the glaucoma entries; scan of 2026-12-10): every image of a used row is hashed
(sha256) and the byte-identical groups must equal adapter_args.identical_groups (keys: the image_id), or the build stops.
The release's centre-1 images hold 14 byte-identical pairs: 12 filed twice under one label (the first file in natural
order is kept, the other dropped: drop:identical_copy) and 2 filed both as a tumour image and as a normal image
(IMG000591 / IMG003456, IMG000707 / IMG003346: the release gives two answers, so both are dropped:
drop:identical_label_conflict). The kept counts per label must equal adapter_args.expected_kept_counts. Pseudo-patient
groups that share an identical pair are merged into one holdout group (their keys joined by '+', in natural order;
identical_files.components), so one radiograph cannot sit on both sides of the holdout under two table rows; every other
group keeps its key.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Iterator

from data_engine.adapters.core import AdapterError, Context, clip_box
from data_engine.adapters.custom.identical_files import apply_rule, components, sha256_file
from data_engine.adapters.custom.ram_common import read_xlsx
from data_engine.guard import assert_not_quarantined

BENIGN = ["osteochondroma", "multiple osteochondromas", "simple bone cyst", "giant cell tumor", "osteofibroma",
          "synovial osteochondroma", "other bt"]
MALIGNANT = ["osteosarcoma", "other mt"]
SUBTYPES = BENIGN + MALIGNANT
NORMAL = "normal"
SITES = ["hand", "ulna", "radius", "humerus", "foot", "tibia", "fibula", "femur", "hip bone", "ankle-joint", "knee-joint",
         "hip-joint", "wrist-joint", "elbow-joint", "shoulder-joint"]
COLUMNS = ["image_id", "center", "age", "gender", "tumor", "benign", "malignant"] + SUBTYPES + SITES


def _flag(row: dict, col: str) -> int:
    v = str(row.get(col, "")).strip()
    if v not in ("0", "1", "0.0", "1.0"):
        raise AdapterError(f"btxrd: {row.get('image_id')}: column {col!r} holds {v!r}, not 0 / 1")
    return int(float(v))


def read_table(base: Path, expected_rows: int, multi_subtype=()) -> list[dict]:
    """The summary table, each row with '_label' (its subtype, or 'normal'), '_kind' (normal / benign / malignant) and
    '_group'. `multi_subtype` (adapter_args.multi_subtype_skip) names the tumour rows known to flag more than one subtype
    of one group: such a row has no single label, so it gets '_label' None and '_skip' 'multiple_subtypes'. Any other row
    with inconsistent flags, and a listed row that does not flag several subtypes of its group, raises."""
    rows = read_xlsx(base / "dataset.xlsx")
    missing = [c for c in COLUMNS if c not in rows[0]]
    if missing:
        raise AdapterError(f"btxrd: dataset.xlsx lacks columns {missing}")
    if len(rows) != expected_rows:
        raise AdapterError(f"btxrd: dataset.xlsx has {len(rows)} rows; expected {expected_rows}")
    ids = [r["image_id"] for r in rows]
    on_disk = {p.name for p in (base / "images").iterdir()}
    if len(set(ids)) != len(ids) or set(ids) != on_disk:
        raise AdapterError(f"btxrd: images/ differs from the table: extra {sorted(on_disk - set(ids))[:3]}, missing "
                           f"{sorted(set(ids) - on_disk)[:3]}, repeated {len(ids) - len(set(ids))}")
    multi = {str(i) for i in multi_subtype}
    if multi - set(ids):
        raise AdapterError(f"btxrd: multi_subtype_skip names rows that are not in the table: {sorted(multi - set(ids))}")
    for r in rows:
        tumor, ben, mal = _flag(r, "tumor"), _flag(r, "benign"), _flag(r, "malignant")
        subs = [s for s in SUBTYPES if _flag(r, s)]
        listed = r["image_id"] in multi
        if tumor == 0:
            ok = not (ben or mal or subs or listed)
            r["_label"], r["_kind"] = NORMAL, "normal"
        elif listed:                       # several subtypes of one group (all benign or all malignant): no single label
            ok = len(subs) > 1 and ((ben, mal) == (1, 0) and set(subs) <= set(BENIGN)
                                    or (ben, mal) == (0, 1) and set(subs) <= set(MALIGNANT))
            r["_label"], r["_kind"], r["_skip"] = None, "benign" if ben else "malignant", "multiple_subtypes"
        else:
            ok = len(subs) == 1 and (ben, mal) == ((1, 0) if subs[0] in BENIGN else (0, 1))
            r["_label"] = subs[0] if subs else None
            r["_kind"] = "benign" if r["_label"] in BENIGN else "malignant"
        if not ok:
            raise AdapterError(f"btxrd: {r['image_id']}: inconsistent flags tumor {tumor}, benign {ben}, malignant {mal}, "
                               f"subtypes {subs}{' (listed in multi_subtype_skip)' if listed else ''}")
        r["_group"] = "|".join([f"c{r['center']}", str(r["age"]), str(r["gender"]), r["_label"] or "+".join(subs)]
                               + [s for s in SITES if _flag(r, s)])
    return rows


def read_shapes(path: Path) -> tuple[list[list[float]], int, Counter, tuple[int, int]]:
    doc = json.loads(path.read_text())
    rects, polys, names = [], 0, Counter()
    for s in doc.get("shapes", []):
        names[str(s.get("label"))] += 1
        kind = s.get("shape_type")
        if kind == "rectangle":
            (x0, y0), (x1, y1) = s["points"][:2]
            rects.append([min(x0, x1), min(y0, y1), abs(x1 - x0), abs(y1 - y0)])
        elif kind == "polygon":
            polys += 1
    return rects, polys, names, (int(doc.get("imageWidth") or 0), int(doc.get("imageHeight") or 0))


def distinct(ctx: Context, base: Path, rows: list[dict]) -> tuple[set[str], dict[str, str]]:
    """(the image_ids that the identical-file rule keeps, {pseudo-patient group: holdout group}) for the used rows
    (module docstring, 'Copies')."""
    paths = {r["image_id"]: base / "images" / r["image_id"] for r in rows}
    for p in paths.values():
        assert_not_quarantined(p)
    kept, groups = apply_rule(ctx, "btxrd", {i: sha256_file(p) for i, p in paths.items()},
                              {r["image_id"]: (r["_label"],) for r in rows})
    linked = components({r["image_id"]: r["_group"] for r in rows}, groups)
    ctx.stats["holdout_groups_merged"] += sum(1 for c in set(linked.values()) if len(c) > 1)
    return kept, {u: c[0] if len(c) == 1 else "+".join(c) for u, c in linked.items()}


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    natives = [lab["native"] for lab in ctx.entry["labels"]]
    if sorted(natives) != sorted(SUBTYPES + [NORMAL]):
        raise AdapterError(f"btxrd: registry natives {natives} differ from the table's subtype columns + 'normal'")
    if not ctx.usable("train"):                        # no official split: every row is training data
        return
    base = ctx.raw / a["root"]
    if sorted(p.name for p in base.iterdir()) != ["Annotations", "dataset.xlsx", "images"]:
        raise AdapterError(f"btxrd: {base} holds {sorted(p.name for p in base.iterdir())}")
    rows = read_table(base, int(a["expected_rows"]), a.get("multi_subtype_skip") or ())
    got = Counter((str(r["center"]), r["_kind"]) for r in rows)
    want = Counter({(str(c), k): int(v) for c, d in a["expected"].items() for k, v in d.items()})
    if got != want:
        raise AdapterError(f"btxrd: per-centre counts {dict(got)} differ from the paper's Table 2 {dict(want)}")
    used = {str(c) for c in a["centers"]}
    kept, holdout_group = distinct(ctx, base, [r for r in rows if str(r["center"]) in used and not r.get("_skip")])
    for r in sorted(rows, key=lambda r: r["image_id"]):
        if str(r["center"]) not in used:
            ctx.stats[f"skip:center_{r['center']}"] += 1
            continue
        if r.get("_skip"):                             # no single subtype (adapter_args.multi_subtype_skip)
            ctx.stats[f"skip:{r['_skip']}"] += 1
            continue
        if r["image_id"] not in kept:                  # a copy (module docstring, 'Copies'); counted by apply_rule
            continue
        img = base / "images" / r["image_id"]
        assert_not_quarantined(img)
        lab = r["_label"]
        fields = {"labels": [lab]}
        if lab != NORMAL:
            ann = base / "Annotations" / (Path(r["image_id"]).stem + ".json")
            if not ann.is_file():
                raise AdapterError(f"btxrd: tumour image {r['image_id']} has no LabelMe json")
            rects, polys, names, (w, h) = read_shapes(ann)
            if not rects or not (w and h):
                raise AdapterError(f"btxrd: {ann.name}: {len(rects)} rectangle(s), image size {w} x {h}")
            for x, y, bw, bh in rects:
                if bw <= 0 or bh <= 0 or x < -1 or y < -1 or x + bw > w + 1 or y + bh > h + 1:
                    raise AdapterError(f"btxrd: {ann.name}: rectangle {[x, y, bw, bh]} outside {w} x {h}")
            ctx.stats.update({f"shape_label:{k}": v for k, v in names.items()})
            fields.update(boxes=[clip_box(b, w, h) for b in rects], box_labels=[lab] * len(rects), count=len(rects),
                          size=[w, h], detection_ok=len(rects) == polys)
            if len(rects) != polys:
                ctx.stats["rectangles_differ_from_polygons"] += 1
        ctx.stats[f"label:{lab}"] += 1
        yield ctx.record(img, f"{a['root']}/images/{r['image_id']}", "train", group_override=holdout_group[r["_group"]],
                         **fields)
