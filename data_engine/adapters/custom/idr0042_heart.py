"""IDR idr0042 heart-failure H&E adapter (Nirschl et al., PLoS ONE 13(4): e0192726 (2018); Image Data Resource idr0042,
CC BY 4.0); registry entry nirschl2018_heart_failure, download_group idr0042_heart.

Layout (EBI FTP listings and SHA1SUMS, read 2026-12-04; data_engine.download crawls the training/ web directory into
<raw>/<adapter_args.root>/ and stores SHA1SUMS at <raw>/<adapter_args.sha1sums>):
  <root>/fold_1/<patient>_<code>_<class>_<roi>_0.png        770 ROIs
  <root>/test_fold_1/<patient>_<code>_<class>_<roi>_0.png   374 ROIs ('test_fold_1' is the held-in fold of the authors'
                                                          three-fold cross-validation inside the TRAINING set; the IDR
                                                          dataset of both folders is 'training')
  SHA1SUMS   '<sha1>  ./training/<folder>/<name>' for every training file (and the test and information files)
class = fal (failing; code 0) or nrm (non-failing; code 1); the two tokens must agree. The official test set
(held-out_validation/) is not a ref: any folder other than adapter_args.folders, and any file named in SHA1SUMS under
held-out_validation/, raises before an image is read.

Checks before any record is yielded: only the registered folders, each with its registered PNG count; every name parses;
every file's SHA-1 equals its SHA1SUMS line; class and patient counts equal adapter_args.expected_classes /
expected_patients; a patient carries one class only. Records: one per ROI, labels [class token], group = patient id
(holdout by patient), size checked against adapter_args.expected_size.
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

from PIL import Image

from data_engine.adapters.core import AdapterError, Context

NAME = re.compile(r"^(?P<patient>\d+)_(?P<code>[01])_(?P<cls>fal|nrm)_(?P<roi>\d+)_0\.png$")
CODE = {"fal": "0", "nrm": "1"}
SUMLINE = re.compile(r"^(?P<sha1>[0-9a-f]{40})\s+\./(?P<path>\S.*)$")
IGNORED = {".DS_Store", "Thumbs.db"}


def parse(name: str) -> dict:
    m = NAME.match(name)
    if not m:
        raise AdapterError(f"idr0042: {name!r} is not <patient>_<0|1>_<fal|nrm>_<roi>_0.png")
    if CODE[m["cls"]] != m["code"]:
        raise AdapterError(f"idr0042: {name!r}: class token {m['cls']} disagrees with code {m['code']}")
    return m.groupdict()


def read_sums(path: Path) -> dict[str, str]:
    """'training/<folder>/<name>' -> sha1 (training lines only; test lines are names and hashes, never files)."""
    if not path.is_file():
        raise AdapterError(f"idr0042: checksum file {path} is missing (it is a registry ref)")
    out = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        m = SUMLINE.match(line.strip())
        if not m:
            raise AdapterError(f"idr0042: unexpected SHA1SUMS line {line[:80]!r}")
        if m["path"].startswith("training/"):
            out[m["path"]] = m["sha1"]
    return out


def sha1(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def scan(ctx: Context) -> list[tuple[str, str, dict]]:
    """[(folder, name, parsed)] of every training ROI after the layout, checksum and count checks."""
    a = ctx.args
    folders = {str(k): int(v) for k, v in (a.get("folders") or {}).items()}
    if set(folders) != {"fold_1", "test_fold_1"}:
        raise AdapterError(f"idr0042: adapter_args.folders must be the two training folds, not {sorted(folders)}")
    root = ctx.raw / str(a.get("root") or "")
    if not a.get("root") or not root.is_dir():
        raise AdapterError(f"idr0042: training folder {root} is missing (crawl the training ref first)")
    sums = read_sums(ctx.raw / str(a.get("sha1sums") or "_downloads/SHA1SUMS"))
    out = []
    for p in sorted(root.iterdir()):
        if p.name in IGNORED or p.name.startswith("."):
            continue
        if not p.is_dir() or p.name not in folders:
            raise AdapterError(f"idr0042: unexpected entry {p.name!r} in {root} (registered: {sorted(folders)}); the "
                               "held-out test set is never fetched")
        n = 0
        for f in sorted(p.iterdir()):
            if f.name in IGNORED or f.name.startswith("."):
                continue
            if not f.is_file():
                raise AdapterError(f"idr0042: unexpected folder {p.name}/{f.name}")
            out.append((p.name, f.name, parse(f.name)))
            n += 1
        if n != folders[p.name]:
            raise AdapterError(f"idr0042: {p.name} holds {n} PNGs, registered {folders[p.name]}")
    missing = sorted(set(folders) - {f for f, _, _ in out})
    if missing:
        raise AdapterError(f"idr0042: training folders missing: {missing}")
    for folder, name, _ in out:
        want = sums.get(f"training/{folder}/{name}")
        if want is None:
            raise AdapterError(f"idr0042: training/{folder}/{name} is not in SHA1SUMS")
        if sha1(root / folder / name) != want:
            raise AdapterError(f"idr0042: SHA-1 of training/{folder}/{name} differs from SHA1SUMS")
    classes = Counter(d["cls"] for _, _, d in out)
    by_patient = defaultdict(set)
    for _, _, d in out:
        by_patient[d["patient"]].add(d["cls"])
    mixed = sorted(p for p, cs in by_patient.items() if len(cs) > 1)
    if mixed:
        raise AdapterError(f"idr0042: patients with two classes: {mixed[:10]}")
    patients = Counter(next(iter(cs)) for cs in by_patient.values())
    for key, got in (("expected_classes", classes), ("expected_patients", patients)):
        want = {str(k): int(v) for k, v in (a.get(key) or {}).items()}
        if want and dict(got) != want:
            raise AdapterError(f"idr0042: {key} {dict(got)} differ from the registry {want}")
    return out


def iter_records(ctx: Context) -> Iterator[dict]:
    split = "train"                                       # the training folders only (registry split.official)
    if not ctx.usable(split):                             # before any file is read
        return
    rois = scan(ctx)
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    unknown = sorted({d["cls"] for _, _, d in rois} - natives)
    if unknown:
        raise AdapterError(f"idr0042: class tokens {unknown} are not registered natives ({sorted(natives)})")
    want = tuple(ctx.args["expected_size"]) if ctx.args.get("expected_size") else None
    root = ctx.raw / str(ctx.args["root"])
    for folder, name, d in rois:
        path = root / folder / name
        with Image.open(path) as im:
            size = im.size
        if want and size != want:
            raise AdapterError(f"idr0042: {folder}/{name} is {size[0]}x{size[1]}, registered {want[0]}x{want[1]}")
        ctx.stats[f"class:{d['cls']}"] += 1
        yield ctx.record(path, f"{folder}/{name}", split, labels=[d["cls"]], size=[int(size[0]), int(size[1])],
                         group_override=f"patient_{d['patient']}")
