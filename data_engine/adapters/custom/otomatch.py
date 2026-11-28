"""OtoMatch adapter (registry otomatch_eardrum; download_group otomatch).

Layout (verified 2026-11-28 on OtoMatch.zip, Zenodo 4558155: 458 file members, 455 extracted after the member review
recorded in fetch_config otomatch.extract; the three Windows Thumbs.db caches were never written), below
<raw>/'Tube_Effusion_Normal - 11_7_19'/ (adapter_args.root):
  README.txt                          'There are three classes; Effusion (170), Normal(179), and Tube(96) of eardrum images.'
  {Effusion,Normal,Tube}/<name>.jpg   454 RGB JPEGs, 179 / 179 / 96 (the README's and the record's 'Effusion (170)' is 9
                                      short of the folder and of the label table; the paper's Table 1 has 179)
and the label table <raw>/_downloads/'Image Names and Labels.xlsx' (a manual-drop file, not an archive: Sheet1 with
'Image Name' and 'Label', 454 rows; every name is wrapped in literal single quotes, "'AM156L.jpg'", which are stripped).
Names are <2 letters><number><L|R>.jpg (AM, CE, GE, CF, MZ, NT, AN and one 'Ce'; also GE78L_JedMEd.jpg and
GE78R_JedMEd.jpg) or OT<hhmmss>.jpg (23 Effusion images named by a capture clock time). The table and the folders hold
exactly the same 454 names with the same class. Anything else (another folder or file, a name of neither form, a table /
folder disagreement, a count other than expected_counts) raises before an image is opened.

Labels: the table's 'Label' value (natives = its verbatim values 'Effusion', 'Normal', 'Tube', which are also the folder
names), through adapter_args.label_values.

Groups (split.group_key patient_id): one patient = the name without its ear letter, upper-cased (AM75L and AM75R are
patient AM75; Ce95L joins CE95). The OT images carry no patient id: those whose capture times lie within
adapter_args.ot_session_gap_s (600 s) of each other, chained, form one session group (8 sessions of 1-6 images; within a
session the same ear recurs a few minutes apart). Patients are then merged by union-find with every patient that shares
a copy of an image: byte-identical files (md5) and near-duplicates by group_links.cross_group_pairs (whole-frame long
hash + 64 x 64 grey thumbnail MAD, tiers adapter_args.near_dup_tiers; cached in <raw>/_derived/near_dup_pairs.json).
Calibration (2026-11-28, all pairs up to long-hash 0.42 viewed or listed; centre crops checked too): two copies across
patient ids, Tube/GE32R.jpg = Tube/GE67R.jpg (byte-identical) and Effusion/AM341R.jpg ~ Effusion/AN341R.jpg (0.047, MAD
1.0; the same frame two pixels narrower, 'AN' a typo of 'AM'); the next pairs are different ears (0.264 / MAD 24 between
small full-drum normal images of different patients, 0.358 / MAD 17 otherwise). Group = smallest patient key of its
component. No copy of chile_ear_imagery's or otitismediakpj_diagnosis's cached images (closest long hash 0.276, a small
circular frame against a circular field; 0.39 on centre crops).
Conflicting labels: copies of one scene (a component of the copy and near-duplicate links) with more than one label are
dropped and counted (conflicting_label_clusters, skip:conflicting_label_cluster); none in this release. The two ears of
one patient may differ (AM428, CF2, GE117: an effusion ear and a tube or normal ear) and stay one group.
Byte-identical copies keep the smallest relpath (skip:duplicate_image): Tube/GE67R.jpg.
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.bmcells49 import read_xlsx
from data_engine.adapters.custom.group_links import cross_group_pairs, union
from data_engine.guard import assert_not_quarantined

EAR_NAME = re.compile(r"^(?P<p>[A-Za-z]{2}\d+)(?P<ear>[LR])(?:_JedMEd)?\.jpg$")
OT_NAME = re.compile(r"^OT(?P<h>[01]\d|2[0-3])(?P<m>[0-5]\d)(?P<s>[0-5]\d)\.jpg$")
ALLOWED_TOP_LEVEL = {"_downloads", "_derived", "download_log.jsonl"}


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def read_labels(path: Path, sheet: str = "Sheet1") -> dict[str, str]:
    """{image name: label} from the label table; names lose their wrapping single quotes. Raises on a missing sheet or
    column, an empty cell or a repeated name."""
    book = read_xlsx(path)
    if sheet not in book:
        raise AdapterError(f"otomatch: {path.name} has no sheet {sheet!r} (sheets {sorted(book)})")
    rows = book[sheet]
    if not rows or not {"Image Name", "Label"} <= set(rows[0]):
        raise AdapterError(f"otomatch: sheet {sheet!r} lacks the columns 'Image Name' / 'Label'")
    out: dict[str, str] = {}
    for r in rows:
        name, label = r["Image Name"].strip().strip("'").strip(), r["Label"].strip()
        if not name or not label:
            raise AdapterError(f"otomatch: empty cell in {path.name}: {r}")
        if name in out:
            raise AdapterError(f"otomatch: {name} listed twice in {path.name}")
        out[name] = label
    return out


def list_images(raw: Path, root: str, classes: list[str]) -> dict[str, Path]:
    """{name: path} of <raw>/<root>/<class>/<name>.jpg. Raises on any entry outside the expected layout or a name of
    neither form or a name in two class folders."""
    top = {p.name for p in raw.iterdir()}
    if root not in top or top - ALLOWED_TOP_LEVEL - {root}:
        raise AdapterError(f"otomatch: {raw} holds {sorted(top)}; expected {root!r} (and _downloads)")
    base = raw / root
    entries = sorted(p.name for p in base.iterdir())
    if entries != sorted(classes + ["README.txt"]):
        raise AdapterError(f"otomatch: {base} holds {entries}; expected {sorted(classes)} and README.txt")
    out: dict[str, Path] = {}
    for c in classes:
        for p in sorted((base / c).iterdir()):
            if not (p.is_file() and (EAR_NAME.match(p.name) or OT_NAME.match(p.name))):
                raise AdapterError(f"otomatch: unexpected entry {c}/{p.name}")
            if p.name in out:
                raise AdapterError(f"otomatch: {p.name} is in two class folders")
            out[p.name] = p
    return out


def patient_key(name: str) -> str | None:
    """'AM75' for AM75L.jpg / AM75R.jpg, 'CE95' for Ce95L.jpg, 'GE78' for GE78L_JedMEd.jpg; None for OT<hhmmss>.jpg."""
    m = EAR_NAME.match(name)
    return m["p"].upper() if m else None


def ot_sessions(names: list[str], gap_s: int) -> dict[str, str]:
    """{OT name: 'OT<hhmmss>' of the first image of its session}: capture times (seconds of the day, from the name) sorted
    and chained while consecutive times lie within gap_s."""
    times = sorted((int(m["h"]) * 3600 + int(m["m"]) * 60 + int(m["s"]), n) for n in names if (m := OT_NAME.match(n)))
    out, first, prev = {}, None, None
    for t, n in times:
        if prev is None or t - prev > gap_s:
            first = n[:-4]
        out[n] = first
        prev = t
    return out


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if not ctx.usable("train"):              # no official split: every image is official train
        return
    label_values = {str(k): v for k, v in a["label_values"].items()}
    classes = sorted(label_values)
    images = list_images(ctx.raw, a["root"], classes)
    table = read_labels(ctx.raw / a["label_table"], a.get("label_sheet", "Sheet1"))
    if set(table) != set(images):
        raise AdapterError(f"otomatch: names only in the folders {sorted(set(images) - set(table))[:5]}, only in the "
                           f"table {sorted(set(table) - set(images))[:5]}")
    folder_of = {n: p.parent.name for n, p in images.items()}
    bad = sorted(n for n in images if table[n] != folder_of[n])
    if bad:
        raise AdapterError(f"otomatch: table label differs from the class folder for {bad[:5]}")
    unmapped = sorted({v for v in table.values() if v not in label_values})
    if unmapped:
        raise AdapterError(f"otomatch: labels {unmapped} are not in adapter_args.label_values")
    native_of = {n: label_values[table[n]] for n in images}
    counts = dict(Counter(native_of.values()))
    if counts != {str(k): int(v) for k, v in a["expected_counts"].items()}:
        raise AdapterError(f"otomatch: images per label {counts} differ from expected_counts {a['expected_counts']}")

    sessions = ot_sessions(sorted(images), int(a.get("ot_session_gap_s", 600)))
    key_of = {n: patient_key(n) or sessions[n] for n in images}
    rel_of = {n: p.relative_to(ctx.raw).as_posix() for n, p in images.items()}
    name_of = {r: n for n, r in rel_of.items()}
    paths = {rel_of[n]: p for n, p in images.items()}
    md5s = {r: _md5(p) for r, p in sorted(paths.items())}
    pairs = cross_group_pairs(paths, {rel_of[n]: k for n, k in key_of.items()}, md5s, a["near_dup_tiers"],
                              int(a.get("near_dup_thumb", 64)), ctx.raw / "_derived" / "near_dup_pairs.json",
                              int(a.get("workers", 8)))
    by_md5 = defaultdict(list)
    for r, h in md5s.items():
        by_md5[h].append(r)
    copy_links = [(sorted(v)[0], x) for v in by_md5.values() for x in sorted(v)[1:]]
    scene_links = [(x, y) for x, y, _, _ in pairs] + copy_links
    scene_of = union(sorted(paths), scene_links)                     # copies of one scene (image level)
    group_root = union(sorted(set(key_of.values())), [(key_of[name_of[x]], key_of[name_of[y]]) for x, y in scene_links])
    labels_in = defaultdict(set)
    for r, s in scene_of.items():
        labels_in[s].add(native_of[name_of[r]])
    conflicted = {s for s, labs in labels_in.items() if len(labs) > 1}
    copies = {x for v in by_md5.values() for x in sorted(v)[1:]}

    groups = Counter(group_root[key_of[n]] for n in images if scene_of[rel_of[n]] not in conflicted
                     and rel_of[n] not in copies)
    ctx.stats["near_dup_pairs_cross_patient"] += len(pairs)
    ctx.stats["byte_copy_pairs"] += len(copy_links)
    ctx.stats["patient_keys"] += len(set(key_of.values()))
    ctx.stats["ot_sessions"] += len(set(sessions.values()))
    ctx.stats["merged_patient_groups"] += sum(1 for g in set(group_root.values())
                                              if sum(v == g for v in group_root.values()) > 1)
    ctx.stats["conflicting_label_clusters"] += len(conflicted)
    ctx.stats["groups"] += len(groups)
    ctx.stats["patients_with_two_labels"] += sum(1 for g in groups if len({native_of[n] for n in images
                                                                          if group_root[key_of[n]] == g}) > 1)
    for rel in sorted(paths):
        n = name_of[rel]
        if scene_of[rel] in conflicted:
            ctx.stats["skip:conflicting_label_cluster"] += 1
            continue
        if rel in copies:
            ctx.stats["skip:duplicate_image"] += 1
            continue
        m = EAR_NAME.match(n)
        with Image.open(paths[rel]) as im:
            w, h = im.size
        yield ctx.record(paths[rel], rel, "train", labels=[native_of[n]], size=[w, h], group_override=group_root[key_of[n]],
                         patient=key_of[n], ear=m["ear"] if m else None)
