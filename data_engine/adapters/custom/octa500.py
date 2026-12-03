"""OCTA-500 adapter (registry octa500_disease and octa500_artery_vein_faz; download_group octa500).

Files: placed AFTER the ledger stamp by `python -m data_engine.fetch_lists.octa500_files place` from the user's upload of
the extracted IEEE DataPort release (plain files, nothing to extract), below <raw>/octa500/<root> (root '_downloads'):
exactly the allow-list adapter_args.allow_list (data_engine/fetch_lists/octa500_files.json, 1,282 files, with each file's
bytes and sha256, or git blob sha1 for the two workbooks):
  OCTA_6mm/Projection Maps/OCTA(ILM_OPL)/<id>.bmp   10001-10180   400 x 400 px, 8-bit
  OCTA_3mm/Projection Maps/OCTA(ILM_OPL)/<id>.bmp   10301-10440   304 x 304 px, 8-bit
  Label/GT_Artery|GT_Vein|GT_FAZ/<id>.bmp            the same 320 ids, each the size of its projection map
  OCTA_6mm/Text labels.xlsx, OCTA_3mm/Text labels.xlsx   one row per subject of the subset (id, gender, age, eye, disease)
These are the subjects that are training data in both published splits (adapter_args.train_ids; registry split.official).

Before any file is read (scan, names only): the files below the root must be the allow-list's, no more and no less (hidden
bookkeeping such as .manual_index.json or a staging folder excepted), every id must lie in adapter_args.train_ids, every
projection map must be of adapter_args.projection, and the subjects per subset must equal adapter_args.expected_subjects;
anything else raises, so a validation or test subject's file is never read. Every file is hashed before it is used and
must equal its allow-list checksum.

Identical files (identical_files.apply_rule; keys = the projection maps' repo paths): the release stores one scan under two
ids, 10333 and 10388 (byte-identical projection maps of all six types and all 304 OCTA B-scans: LFS sha256 of the upload
at the pinned revision, 2026-12-03), with different label files. adapter_args.identical_groups records the pair. The rule
keeps 10333 when both ids carry the same labels and drops both otherwise; either way the two ids are one holdout group
(identical_files.components).

Modes (adapter_args.mode):
- disease (octa500_disease): one record per subject: the projection map, labels [the workbook's disease value through
  label_values]. adapter_args.table_columns names the id and disease columns; values are matched after strip() and upper();
  a null native drops the subject (stat drop:label_null:<value>); a value without an entry, a training id without a row,
  an id listed twice and an id outside the workbook's subset (6 mm 10001-10300, 3 mm 10301-10500) raise. Rows of other
  ids are counted (stat table_rows_not_training) and never used. Identical rule labels: (the disease value,).
- structures (octa500_artery_vein_faz): three records per subject, one per class of adapter_args.label_dirs (native ->
  label folder), relpath '<projection relpath>#<native lower case>', so that each record shows one class: a 0/1 mask
  derived from the label BMP (the maximum over RGB after decoding; grey levels other than adapter_args.mask_levels raise;
  >= mask_threshold is the class), written once to <raw>/_derived/masks/<folder>/<id>.png. The FAZ record (box_class)
  also carries one box, the largest 8-connected component of its mask (detection; one FAZ per eye). An empty mask gives no
  record (stat skip:empty_mask:<native>). Identical rule labels: the sha256 of the subject's label files, so the pair
  10333 / 10388 (different label files) is dropped whole and adapter_args.expected_kept_subjects must hold. Alignment
  check, before any record is yielded: in every kept subject the mean projection intensity on the artery and vein pixels
  must exceed that on the pixels of no class by at least adapter_args.min_vessel_contrast grey levels (vessels are bright
  in an OCTA projection; a misregistered, flipped or transposed label set measures about 0), else the build stops.

Group: the subject id (one eye per subject, paper Sec. 3.1), merged across an identical group. holdout_frac from the
registry; core's assign keys the hash by the download group, so both entries hold out the same subjects.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.identical_files import apply_rule, components
from data_engine.adapters.custom.ram_common import largest_component_box, read_xlsx

DATA_ENGINE = Path(__file__).resolve().parents[2]
PROJ = re.compile(r"^(?P<subset>OCTA_6mm|OCTA_3mm)/Projection Maps/(?P<proj>[^/]+)/(?P<id>\d{5})\.bmp$")
LABEL = re.compile(r"^Label/(?P<folder>[^/]+)/(?P<id>\d{5})\.bmp$")
WORKBOOK = re.compile(r"^(?P<subset>OCTA_6mm|OCTA_3mm)/Text labels\.xlsx$")
ID_CELL = re.compile(r"^(?:NO\.?\s*)?(?P<id>\d{5})(?:\.0+)?$", re.I)
SUBSETS = ("OCTA_6mm", "OCTA_3mm")
FULL_RANGE = {"OCTA_6mm": (10001, 10300), "OCTA_3mm": (10301, 10500)}     # every subject of the subset (paper Sec. 3.1)


def load_allow(a: dict) -> dict[str, dict]:
    """{repo path: record} of adapter_args.allow_list (relative to data_engine/, or absolute)."""
    rel = a.get("allow_list")
    if not rel:
        raise AdapterError("octa500: adapter_args.allow_list is required (data_engine/fetch_lists/octa500_files.json)")
    path = Path(rel) if Path(rel).is_absolute() else DATA_ENGINE / rel
    files = json.loads(path.read_text())["files"]
    for p, r in files.items():
        if not isinstance(r, dict) or "bytes" not in r or not (r.get("sha256") or r.get("git_blob_sha1")):
            raise AdapterError(f"octa500: allow-list record of {p!r} lacks bytes or a checksum")
    return files


def _train_ranges(a: dict) -> dict[str, range]:
    t = a.get("train_ids") or {}
    if set(t) != set(SUBSETS):
        raise AdapterError(f"octa500: adapter_args.train_ids needs {SUBSETS}, got {sorted(t)}")
    return {s: range(int(t[s][0]), int(t[s][1]) + 1) for s in SUBSETS}


def scan(ctx: Context) -> dict:
    """{'projections': {id: relpath}, 'labels': {folder: {id: relpath}}, 'workbooks': {subset: relpath}, 'subset': {id:
    subset}, 'allow': {...}, 'root': Path} after the name-only checks of the module docstring. Relpaths are below
    <raw>/<root>. Every allow-list path is checked; the files this entry uses (the allow-list's 'entries') must be present,
    the other entry's may be absent (a row stamped alone is placed alone)."""
    a = ctx.args
    root = ctx.raw / a.get("root", "_downloads")
    allow = load_allow(a)
    if not root.is_dir():
        raise AdapterError(f"octa500: {root} is missing (place the files after the ledger stamp: python -m "
                           "data_engine.fetch_lists.octa500_files place)")
    present = set()
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))       # staging folders, caches
        for fn in filenames:
            if not fn.startswith("."):                                           # .manual_index.json, .DS_Store
                present.add(Path(dirpath, fn).relative_to(root).as_posix())
    extra = sorted(present - set(allow))
    if extra:
        raise AdapterError(f"octa500: {len(extra)} file(s) below {root} are not on the allow-list (never use them; "
                           f"remove them), e.g. {extra[:3]}")
    need = {p for p, r in allow.items() if ctx.entry["id"] in (r.get("entries") or [])}
    missing = sorted(need - present)
    if not need:
        raise AdapterError(f"octa500: the allow-list names no file of {ctx.entry['id']}")
    if missing:
        raise AdapterError(f"octa500: {len(missing)} allow-listed file(s) of {ctx.entry['id']} are missing below "
                           f"{root}, e.g. {missing[:3]}")
    ranges = _train_ranges(a)
    proj, labels, books, subset_of = {}, {}, {}, {}
    for p in sorted(allow):
        m = PROJ.match(p) or LABEL.match(p) or WORKBOOK.match(p)
        if m is None:
            raise AdapterError(f"octa500: unexpected allow-list path {p!r}")
        if m.re is WORKBOOK:
            if p in need:
                books[m["subset"]] = p
            continue
        sid = int(m["id"])
        sub = next((s for s, r in ranges.items() if sid in r), None)
        if sub is None:
            raise AdapterError(f"octa500: {p}: subject {sid} is not a training id of both published splits "
                               f"(adapter_args.train_ids); it must never be placed or read")
        if m.re is PROJ:
            if m["subset"] != sub:
                raise AdapterError(f"octa500: {p}: subject {sid} belongs to {sub}")
            if m["proj"] != a.get("projection"):
                raise AdapterError(f"octa500: {p}: projection {m['proj']!r} is not the registered "
                                   f"{a.get('projection')!r}")
            if p in need:
                proj[sid] = p
                subset_of[sid] = sub
        elif p in need:
            labels.setdefault(m["folder"], {})[sid] = p
    for folder, ids in labels.items():
        if set(ids) - set(proj):
            raise AdapterError(f"octa500: Label/{folder} holds ids without a projection map: "
                               f"{sorted(set(ids) - set(proj))[:5]}")
    got = Counter(subset_of.values())
    want = {s: int(n) for s, n in (a.get("expected_subjects") or {}).items()}
    if dict(got) != want:
        raise AdapterError(f"octa500: subjects per subset {dict(got)} differ from expected_subjects {want}")
    return {"projections": proj, "labels": labels, "workbooks": books, "subset": subset_of, "allow": allow, "root": root}


def checked_digest(ctx: Context, s: dict, rel: str) -> str:
    """The file's sha256 (or git blob sha1 for a non-LFS file) after checking it against the allow-list; raises on any
    difference, so a file that is not the listed one is never used."""
    rec, path = s["allow"][rel], s["root"] / rel
    size = path.stat().st_size
    if size != int(rec["bytes"]):
        raise AdapterError(f"octa500: {rel} is {size} bytes, the allow-list says {rec['bytes']}")
    if rec.get("sha256"):
        h = hashlib.sha256()
    else:
        h = hashlib.sha1()
        h.update(f"blob {size}\0".encode())
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    digest = h.hexdigest()
    if digest != (rec.get("sha256") or rec.get("git_blob_sha1")):
        raise AdapterError(f"octa500: {rel} differs from the allow-list checksum (sha256 / git blob sha1)")
    ctx.stats["files_verified"] += 1
    return digest


def _subject_id(cell: str, where: str) -> int:
    m = ID_CELL.match(str(cell).strip())
    if not m:
        raise AdapterError(f"octa500: {where}: id cell {cell!r} is not a five-digit subject number")
    return int(m["id"])


def disease_values(ctx: Context, s: dict) -> dict[int, str]:
    """{training id: disease value (strip + upper)} from the two workbooks (module docstring, mode disease)."""
    cols = ctx.args.get("table_columns") or {}
    id_col, dis_col = cols.get("id"), cols.get("disease")
    if not id_col or not dis_col:
        raise AdapterError("octa500: adapter_args.table_columns needs 'id' and 'disease'")
    if set(s["workbooks"]) != set(SUBSETS):
        raise AdapterError(f"octa500: workbooks of {sorted(s['workbooks'])} on the allow-list, expected {SUBSETS}")
    out: dict[int, str] = {}
    for sub in SUBSETS:
        rel = s["workbooks"][sub]
        checked_digest(ctx, s, rel)
        rows = read_xlsx(s["root"] / rel)
        if not rows or id_col not in rows[0] or dis_col not in rows[0]:
            raise AdapterError(f"octa500: {rel}: columns {list(rows[0]) if rows else []} lack {id_col!r} / {dis_col!r} "
                               "(adapter_args.table_columns)")
        seen: set[int] = set()
        for r in rows:
            if not any(str(v).strip() for v in r.values()):
                continue                                                         # blank row
            sid = _subject_id(r[id_col], rel)
            if sid in seen:
                raise AdapterError(f"octa500: {rel}: subject {sid} is listed twice")
            seen.add(sid)
            if not FULL_RANGE[sub][0] <= sid <= FULL_RANGE[sub][1]:
                raise AdapterError(f"octa500: {rel}: subject {sid} lies outside {sub} ({FULL_RANGE[sub][0]}-"
                                   f"{FULL_RANGE[sub][1]}, paper Sec. 3.1)")
            if sid not in s["subset"]:
                ctx.stats["table_rows_not_training"] += 1                         # validation / test subjects: unused
                continue
            if s["subset"][sid] != sub:
                raise AdapterError(f"octa500: {rel}: subject {sid} belongs to {s['subset'][sid]}")
            out[sid] = str(r[dis_col]).strip().upper()
    lost = sorted(set(s["subset"]) - set(out))
    if lost:
        raise AdapterError(f"octa500: training subjects without a workbook row: {lost[:5]}")
    return out


def binary_mask(src: Path, dst: Path, digest: str, levels: set[int], threshold: int) -> np.ndarray:
    """0/1 uint8 mask of one label BMP (module docstring), cached as dst while its sidecar matches."""
    meta = dst.with_suffix(".json")
    want = {"source_sha256": digest, "threshold": threshold, "levels": sorted(levels)}
    if dst.exists() and meta.exists():
        try:
            same = json.loads(meta.read_text()) == want
        except ValueError:
            same = False
        if same:
            with Image.open(dst) as m:
                return np.asarray(m).astype(np.uint8)
    with Image.open(src) as im:
        arr = np.asarray(im.convert("RGB")).max(axis=2)
    found = {int(v) for v in np.unique(arr)}
    if not found <= levels:
        raise AdapterError(f"octa500: {src.name} ({src.parent.name}) has grey levels {sorted(found - levels)[:8]} outside "
                           f"adapter_args.mask_levels {sorted(levels)}")
    mask = (arr >= threshold).astype(np.uint8)
    dst.parent.mkdir(parents=True, exist_ok=True)
    for path, write in ((dst, lambda p: Image.fromarray(mask).save(p, format="PNG")),
                        (meta, lambda p: p.write_text(json.dumps(want)))):
        tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp{path.suffix}")
        write(tmp)
        os.replace(tmp, path)
    return mask


def _groups(s: dict, groups: list[list[str]]) -> dict[int, str]:
    """{id: holdout group}: the subject id, merged across identical groups."""
    unit_of = {s["projections"][sid]: str(sid) for sid in s["projections"]}
    comp = components(unit_of, groups)
    return {sid: comp[str(sid)][0] for sid in s["projections"]}


def _image(path: Path, want: list[int], rel: str) -> np.ndarray:
    with Image.open(path) as im:
        if list(im.size) != list(want):
            raise AdapterError(f"octa500: {rel} is {im.size[0]} x {im.size[1]}, expected {want[0]} x {want[1]}")
        return np.asarray(im.convert("L"), dtype=np.float32)


def iter_disease(ctx: Context, s: dict, split: str) -> Iterator[dict]:
    a = ctx.args
    values = {str(k).strip().upper(): v for k, v in (a.get("label_values") or {}).items()}
    if not values:
        raise AdapterError("octa500: adapter_args.label_values (disease value -> native or null) is required")
    disease = disease_values(ctx, s)
    unknown = sorted({v for v in disease.values() if v not in values})
    if unknown:
        raise AdapterError(f"octa500: disease values without a label_values entry: {unknown}")
    digests = {s["projections"][sid]: checked_digest(ctx, s, s["projections"][sid]) for sid in s["projections"]}
    kept, groups = apply_rule(ctx, "octa500", digests, {s["projections"][sid]: (disease[sid],) for sid in disease})
    group = _groups(s, groups)
    sizes = a.get("image_size") or {}
    for sid in sorted(s["projections"]):
        rel = s["projections"][sid]
        if rel not in kept:
            continue
        native = values[disease[sid]]
        if native is None:
            ctx.stats[f"drop:label_null:{disease[sid]}"] += 1
            continue
        sub = s["subset"][sid]
        img = _image(s["root"] / rel, sizes[sub], rel)
        ctx.stats[f"class:{native}"] += 1
        ctx.stats[f"subset:{sub}"] += 1
        yield ctx.record(s["root"] / rel, rel, split, group_override=group[sid], labels=[native],
                         size=[img.shape[1], img.shape[0]], subject=str(sid), fov=sub)


def iter_structures(ctx: Context, s: dict, split: str) -> Iterator[dict]:
    a = ctx.args
    dirs = dict(a.get("label_dirs") or {})                                      # native -> Label/<folder>
    box_class = a.get("box_class")
    if not dirs or box_class not in dirs:
        raise AdapterError("octa500: adapter_args.label_dirs (native -> folder) and box_class (one of them) are required")
    for native, folder in dirs.items():
        if set(s["labels"].get(folder, {})) != set(s["projections"]):
            raise AdapterError(f"octa500: Label/{folder} does not hold exactly the subjects' label files")
    levels = {int(v) for v in a.get("mask_levels") or [0, 255]}
    threshold = int(a.get("mask_threshold", 128))
    min_contrast = float(a.get("min_vessel_contrast", 10))
    vessel = [n for n in dirs if n != box_class]
    digests, label_digests = {}, {}
    for sid in sorted(s["projections"]):
        rel = s["projections"][sid]
        digests[rel] = checked_digest(ctx, s, rel)
        label_digests[sid] = {n: checked_digest(ctx, s, s["labels"][f][sid]) for n, f in dirs.items()}
    kept, groups = apply_rule(ctx, "octa500", digests,
                              {s["projections"][sid]: tuple(label_digests[sid][n] for n in dirs) for sid in label_digests})
    expected = a.get("expected_kept_subjects")
    if expected is not None and len(kept) != int(expected):
        raise AdapterError(f"octa500: {len(kept)} subjects kept after the identical-file rule, expected {expected}")
    group = _groups(s, groups)
    sizes = a.get("image_size") or {}
    out, weak = [], []
    for sid in sorted(s["projections"]):
        rel = s["projections"][sid]
        if rel not in kept:
            continue
        sub = s["subset"][sid]
        img = _image(s["root"] / rel, sizes[sub], rel)
        masks = {}
        for native, folder in dirs.items():
            lrel = s["labels"][folder][sid]
            m = binary_mask(s["root"] / lrel, ctx.raw / "_derived" / "masks" / folder / f"{sid}.png",
                            label_digests[sid][native], levels, threshold)
            if m.shape != img.shape:
                raise AdapterError(f"octa500: {lrel} is {m.shape[1]} x {m.shape[0]}, its projection map "
                                   f"{img.shape[1]} x {img.shape[0]}")
            masks[native] = m.astype(bool)
        av = np.zeros(img.shape, bool)
        for n in vessel:
            av |= masks[n]
        bg = ~(av | masks[box_class])
        if av.any() and bg.any():
            contrast = float(img[av].mean() - img[bg].mean())
            ctx.stats["vessel_contrast_checked"] += 1
            if contrast < min_contrast:
                weak.append((sid, round(contrast, 1)))
        if len(vessel) == 2 and (masks[vessel[0]] & masks[vessel[1]]).any():
            ctx.stats["subjects_with_vessel_class_overlap"] += 1
        if (masks[box_class] & av).any():
            ctx.stats["subjects_with_box_class_vessel_overlap"] += 1
        for native, folder in dirs.items():
            m = masks[native]
            if not m.any():
                ctx.stats[f"skip:empty_mask:{native}"] += 1
                continue
            fields = {}
            if native == box_class:
                box, _area, n = largest_component_box(m)
                if n > 1:
                    ctx.stats[f"{native}_masks_with_several_components"] += 1
                fields = {"boxes": [box], "box_labels": [native]}
            ctx.stats[f"class:{native}"] += 1
            out.append(ctx.record(s["root"] / rel, f"{rel}#{native.lower()}", split, group_override=group[sid],
                                  labels=[native], mask=str(ctx.raw / "_derived" / "masks" / folder / f"{sid}.png"),
                                  mask_values={"1": native}, mask_labels=[native], size=[img.shape[1], img.shape[0]],
                                  subject=str(sid), fov=sub, **fields))
    if weak:
        raise AdapterError(f"octa500: {len(weak)} subject(s) whose artery and vein pixels are not brighter than the "
                           f"background by {min_contrast} grey levels (misregistered labels?): {weak[:8]}")
    yield from out


def iter_records(ctx: Context) -> Iterator[dict]:
    mode = ctx.args.get("mode")
    if mode not in ("disease", "structures"):
        raise AdapterError(f"octa500: adapter_args.mode must be disease or structures, not {mode!r}")
    s = scan(ctx)
    split = "train"                     # only ids that are training data in both published splits exist below the root
    if not ctx.usable(split):           # before any file is read
        return
    yield from (iter_disease if mode == "disease" else iter_structures)(ctx, s, split)
