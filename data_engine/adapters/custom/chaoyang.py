"""Chaoyang adapter (registry entry chaoyang_colon, download_group chaoyang).

Layout (verified 2026-11-27 on the 4,023 members extracted from chaoyang-data-20261126T224054Z-1-001.zip, the team's
manual drop of the dataset-page download; fetch_config chaoyang.extract), below <raw>/chaoyang-data/:
  README.md      class counts ('Training set contains 1111 normal, 842 serrated, 1404 adenocarcinoma, 664 adenoma
                 samples'), citation and the licence terms (the registry's licence block quotes the same text)
  train.json     a JSON list of 4,021 objects {"label": <int>, "name": "train/<file>"}; no other key (no pathologist
                 agreement or consensus flag), no duplicate name. Labels 0 / 1 / 2 / 3 occur 1,111 / 842 / 1,404 / 664
                 times: the README's normal / serrated / adenocarcinoma / adenoma counts, which are all different, so the
                 counts fix the id -> class mapping, and it agrees with the GitHub README ('"0" means normal, "1" means
                 serrated, "2" means adenocarinoma, and "3" means adenoma')
  train/<file>   4,021 JPEG patches, all 512 x 512 RGB, exactly the files train.json names. File name
                 '<case>[<_|-><part>]-IMG<row>x<col>-<label>.JPG': a 6-digit case number, an optional slide part (e.g.
                 '353042_4', '538844-2'; case 538897 has '538897-1' and '538897_2'), the tile's grid position, and a final
                 digit equal to the train.json label for every file
  The official test part (test/, 2,139 consensus-labelled patches, and test.json) was never extracted. If either name is
  on disk the adapter raises before anything is read (name check only; the folder is never listed or opened).
Every patch is official 'train' (train.json names 'train/<file>' only), decided before train.json is opened.

Labels: native = label_values[str(label)] ('0'-'3'; registry targets normal / serrated / adenocarcinoma / adenoma).
expected_counts pins the per-label counts of train.json (any difference raises), and a name outside the file-name
pattern, a final digit that differs from the JSON label, a JSON name missing on disk or a file on disk missing from
train.json raises (layout drift). Label noise: the paper put every patch with a 3-pathologist consensus into the test
set, so each training label is one pathologist's label where they disagreed; the release has no agreement field, so a
cleaner training subset cannot be selected from it (registry needs_human item 3).

Groups (split.group_key case_id): the 6-digit case number of the file name (68 cases, 102 slide parts; 1-419 patches per
part), so every slide part of one case takes the same side of core's group-hash holdout (key: download group
'chaoyang'). Patches of a case can also sit in the never-used test part (the paper split by label agreement, not by
slide). Measured 2026-11-27: no byte-identical patch pair and no long-hash near duplicate (every patch's nearest
neighbour lies at a normalised distance above 0.40).
"""
from __future__ import annotations

import json
import re
from collections import Counter
from typing import Iterator

from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.guard import assert_not_quarantined

ROOT = "chaoyang-data"
LABEL_FILE = "train.json"
IMAGE_DIR = "train"
NEVER_ON_DISK = ("test", "test.json")        # official test part: never extracted, listed or opened
NAME = re.compile(r"^(?P<slide>(?P<case>\d{6})(?:[_-](?P<part>\d+))?)-IMG(?P<row>\d{3})x(?P<col>\d{3})-(?P<label>\d)\.JPG$")


def read_labels(path) -> dict[str, int]:
    """{file name: label} from train.json; raises on any structural surprise."""
    data = json.loads(path.read_text())
    if not isinstance(data, list):
        raise AdapterError(f"chaoyang: {path.name} is not a JSON list")
    out: dict[str, int] = {}
    for item in data:
        if not isinstance(item, dict) or set(item) != {"label", "name"} or not isinstance(item["label"], int) \
                or isinstance(item["label"], bool):
            raise AdapterError(f"chaoyang: unexpected item in {path.name}: {str(item)[:80]}")
        folder, _, name = str(item["name"]).partition("/")
        if folder != IMAGE_DIR or not name or "/" in name:
            raise AdapterError(f"chaoyang: {path.name} names {item['name']!r} outside {IMAGE_DIR}/")
        if name in out:
            raise AdapterError(f"chaoyang: {path.name} lists {name} twice")
        out[name] = item["label"]
    return out


def check_expected(labels: dict[str, int], expected: dict | None) -> None:
    if expected is None:
        return
    got = {str(k): v for k, v in sorted(Counter(labels.values()).items())}
    want = {str(k): int(v) for k, v in sorted(expected.items(), key=lambda kv: str(kv[0]))}
    if got != want:
        raise AdapterError(f"chaoyang: {LABEL_FILE} counts per label {got} differ from adapter_args.expected_counts {want}")


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    root = ctx.raw / a.get("root", ROOT)
    for name in NEVER_ON_DISK:                   # name check only: never listed or opened
        if (root / name).exists():
            raise AdapterError(f"chaoyang: official test material {root / name} is on disk (it must never be extracted)")
    if not ctx.usable("train"):                  # train.json and train/ hold official training patches only
        return
    labels = read_labels(root / LABEL_FILE)
    check_expected(labels, (a.get("expected_counts") or {}).get("train"))
    on_disk = {p.name for p in (root / IMAGE_DIR).iterdir()}
    if on_disk != set(labels):
        raise AdapterError(f"chaoyang: {len(set(labels) - on_disk)} {LABEL_FILE} names missing on disk, "
                           f"{len(on_disk - set(labels))} files without a {LABEL_FILE} entry")
    values = {str(k): v for k, v in (a.get("label_values") or {}).items()}
    slides, cases = set(), set()
    for name in sorted(labels):
        m = NAME.match(name)
        if not m:
            raise AdapterError(f"chaoyang: file name outside the release pattern: {name}")
        lab = labels[name]
        if int(m["label"]) != lab:
            raise AdapterError(f"chaoyang: {name} ends in {m['label']} but {LABEL_FILE} says {lab}")
        native = values.get(str(lab))
        if native is None:
            raise AdapterError(f"chaoyang: label {lab} of {name} is not in adapter_args.label_values")
        path = root / IMAGE_DIR / name
        with Image.open(path) as im:
            size = list(im.size)
        slides.add(m["slide"])
        cases.add(m["case"])
        ctx.stats[f"label:{lab}"] += 1
        yield ctx.record(path, path.relative_to(ctx.raw).as_posix(), "train", labels=[native], size=size,
                         group_override=m["case"], case=m["case"], slide=m["slide"])
    ctx.stats["cases"] += len(cases)
    ctx.stats["slides"] += len(slides)
