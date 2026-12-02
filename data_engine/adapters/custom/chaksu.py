"""Chákṣu IMAGE adapter (figshare 20123135, CC BY 4.0): registry entry chaksu_glaucoma, download_group chaksu.

Only the official TRAINING archive is ever read (Train.zip; Test.zip, the official test set, is never fetched), and of it
only the members on fetch_lists/chaksu_members.json (built after the ledger stamp by fetch_lists/chaksu_members.py:
the original photographs and the majority-decision tables), streamed by HTTP range requests into <raw>/chaksu/.

Layout (central directory of Train.zip, read 2026-12-02 by HTTP range requests, no member data):
  Train/1.0_Original_Fundus_Images/<device>/<image>   Bosch 104 (Image<n>.JPG, P<k>_Image<n>.JPG), Forus 95 (<n>.png),
                                                       Remidio 810 (IMG_<n>.JPG, <n>.jpg): 1,009 = the descriptor's
                                                       training set (Table 2)
  Train/6.0_Glaucoma_Decision/Majority/<device>.csv    the majority decision of the five experts (descriptor: 'decided
                                                       by a majority vote to arrive at a single decision per image')
The decision tables were not opened before the stamp, so their column names and value strings are unknown here:
adapter_args.decision_columns ({image: <header>, decision: <header>}) and adapter_args.label_values ({raw value:
native}) are set at the member review after the stamp; until both are set the adapter refuses to run.

Checks before any record is yielded (scan): each device folder holds exactly adapter_args.devices[<device>] images
(.jpg / .jpeg / .png, any case) with unique case-insensitive stems; each device's table has the two configured columns,
one row per photograph of that device (matched on the case-insensitive stem, so 'IMG_1.JPG', 'img_1.jpg' and 'IMG_1'
are the same photograph), no row without its photograph, and only values of label_values; per-class counts equal
adapter_args.expected_counts when set (all 1,009 photographs, copies included); a folder named like a test or validation
split below <raw> raises (only the training archive is ever placed).

Identical files (keep_distinct, after the split check; the rule is in identical_files.py): every photograph is hashed
(sha256) and the groups of byte-identical photographs must equal adapter_args.identical_groups (keys
'<device>/<file name>'). The central directory shows 6 pairs, all in Bosch (Image102 = Image120, 107 = 128, 108 = 144,
109 = 145, 156 = 157, 168 = 169: equal size, compressed size and CRC-32; 1,003 distinct photographs). The experts
outlined the two copies of each pair separately (their annotation files differ), so their decisions may differ too: a
pair whose two majority decisions agree keeps its first photograph (natural order) and drops the other; a pair whose
decisions differ is dropped whole. adapter_args.expected_kept_counts, when set at the member review, checks the counts
after the rule.

Group: the photograph (no subject id is released; split.notes); holdout_frac 0.
"""
from __future__ import annotations

import csv
import os
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.identical_files import apply_rule, sha256_file

IMG_EXT = {".jpg", ".jpeg", ".png"}
SPLIT_DIR = re.compile(r"^(test|testing|val|valid|validation)$", re.I)
IGNORED = {".DS_Store", "Thumbs.db"}


def _key(name: str) -> str:
    """Case-insensitive stem: the join key between a photograph and its decision row."""
    p = Path(name.strip())
    return (p.stem if p.suffix.lower() in IMG_EXT else p.name).lower()


def _guard_no_split_dirs(raw: Path) -> None:
    for dirpath, dirnames, _ in os.walk(raw):
        for d in dirnames:
            if SPLIT_DIR.match(d):
                raise AdapterError(f"chaksu: {Path(dirpath, d)} is named like a test / validation split; only the "
                                   "official training archive may be placed (Test.zip is never fetched)")


def read_decisions(path: Path, cols: dict, values: dict) -> dict[str, str]:
    """{photograph key: native} from one majority-decision table."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fields = [c.strip() for c in reader.fieldnames or []]
        missing = [cols[k] for k in ("image", "decision") if cols[k] not in fields]
        if missing:
            raise AdapterError(f"chaksu: {path.name} lacks the columns {missing} (has {fields})")
        out: dict[str, str] = {}
        for row in reader:
            row = {k.strip(): (v or "").strip() for k, v in row.items() if k is not None}
            if not any(row.values()):
                continue
            key, raw = _key(row[cols["image"]]), row[cols["decision"]]
            if not key:
                raise AdapterError(f"chaksu: {path.name}: a row without an image name: {row}")
            if key in out:
                raise AdapterError(f"chaksu: {path.name}: {row[cols['image']]!r} has two rows")
            if raw not in values:
                raise AdapterError(f"chaksu: {path.name}: unknown decision {raw!r} (registered: {sorted(values)})")
            out[key] = values[raw]
    return out


def scan(ctx: Context) -> list[tuple[str, str, str]]:
    """[(relpath, device, native)] of every training photograph, after the checks in the module docstring."""
    a = ctx.args
    cols, values = a.get("decision_columns"), {str(k): v for k, v in (a.get("label_values") or {}).items()}
    if not cols or not all(cols.get(k) for k in ("image", "decision")) or not values:
        raise AdapterError("chaksu: adapter_args.decision_columns and label_values are set at the member review after "
                           "the ledger stamp (the decision tables were never opened before it); until then the "
                           "adapter does not run")
    root = ctx.raw / a.get("root", "Train")
    images = root / a.get("images_dir", "1.0_Original_Fundus_Images")
    devices = a.get("devices") or {}
    files = a.get("decision_files") or {}
    if not devices or set(devices) != set(files):
        raise AdapterError("chaksu: adapter_args.devices and decision_files must name the same devices")
    if not images.is_dir():
        raise AdapterError(f"chaksu: {images} is missing (fetch the listed training members first)")
    _guard_no_split_dirs(ctx.raw)
    out = []
    for device in sorted(devices):
        folder = images / device
        if not folder.is_dir():
            raise AdapterError(f"chaksu: {folder} is missing")
        names = {}
        for p in sorted(folder.iterdir()):
            if p.name in IGNORED or p.name.startswith("._"):
                continue
            if not p.is_file() or p.suffix.lower() not in IMG_EXT:
                raise AdapterError(f"chaksu: unexpected member {device}/{p.name}")
            if _key(p.name) in names:
                raise AdapterError(f"chaksu: {device}: {p.name} and {names[_key(p.name)]} share a stem")
            names[_key(p.name)] = p.name
        if len(names) != int(devices[device]):
            raise AdapterError(f"chaksu: {device}: {len(names)} photographs, expected {devices[device]}")
        table = root / files[device]
        if not table.is_file():
            raise AdapterError(f"chaksu: {table} is missing")
        dec = read_decisions(table, cols, values)
        if set(dec) != set(names):
            raise AdapterError(f"chaksu: {device}: photographs and decision rows differ: "
                               f"{sorted(set(dec) ^ set(names))[:5]}")
        for key, name in sorted(names.items()):
            out.append(((folder / name).relative_to(ctx.raw).as_posix(), device, dec[key]))
    expected = a.get("expected_counts")
    if expected:
        got = Counter(native for _, _, native in out)
        if dict(got) != {k: int(v) for k, v in expected.items()}:
            raise AdapterError(f"chaksu: per-class counts {dict(got)} differ from expected_counts {expected}")
    return out


def keep_distinct(ctx: Context, items: list[tuple[str, str, str]]) -> list[tuple[str, str, str]]:
    """The items that the identical-file rule keeps (module docstring); every photograph is hashed."""
    a = ctx.args
    images = ctx.raw / a.get("root", "Train") / a.get("images_dir", "1.0_Original_Fundus_Images")
    keys = {rel: (ctx.raw / rel).relative_to(images).as_posix() for rel, _, _ in items}
    digests = {keys[rel]: sha256_file(ctx.raw / rel) for rel, _, _ in items}
    kept, _ = apply_rule(ctx, "chaksu", digests, {keys[rel]: (native,) for rel, _, native in items})
    return [item for item in items if keys[item[0]] in kept]


def iter_records(ctx: Context) -> Iterator[dict]:
    split = "train"                                       # only the official training archive is ever placed
    if not ctx.usable(split):                             # before keep_distinct, which reads every photograph
        return
    for rel, device, native in keep_distinct(ctx, scan(ctx)):
        path = ctx.raw / rel
        with Image.open(path) as im:
            size = list(im.size)
        ctx.stats[f"class:{native}"] += 1
        ctx.stats[f"device:{device}"] += 1
        yield ctx.record(path, rel, split, labels=[native], size=size)
