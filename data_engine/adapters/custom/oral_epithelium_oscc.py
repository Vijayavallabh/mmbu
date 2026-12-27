"""Oral cancer histopathology adapter (registry oral_epithelium_oscc, Mendeley Data ftmp4cvtmb v2).

Layout (verified 2026-12-27, all 1,196 files equal to the registered sha256): <raw>/<First Set|Second Set>/<100x|400x>
<Normal Oral Cavity|OSCC> Histopathological Images/<Normal|OSCC>_<100x|400x>_<n>.jpg. Label = leaf folder through
adapter_args.label_values, which must agree with the file-name prefix. No split in the release: every image is 'train'.
adapter_args.exclude_files (28 files, byte-identical under both labels) are never opened.

No patient or slide id is published. adapter_args.links names a JSON (how it was made is written in it) with
  overlap_links  two photographs of the same tissue, also turned or at the other magnification;
  run_links      neighbouring numbers of one folder with nearly the same mean colour (taken as one slide).
Labels: a cluster over overlap_links that carries both labels shows one tissue under two diagnoses and is dropped whole.
Groups: clusters over both kinds of link, dropped images included, so two remaining neighbours of a dropped image stay
on one side of the holdout. A group can therefore hold both labels. Byte-identical copies under one label keep one file.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterator

from data_engine.adapters.core import AdapterError, Context, image_size, walk_images
from data_engine.adapters.custom.near_dup_tiers import union_groups
from data_engine.guard import assert_not_quarantined

FETCH_LISTS = Path(__file__).resolve().parents[2] / "fetch_lists"
NAME = re.compile(r"^(?P<label>Normal|OSCC)_(?P<mag>100x|400x)_\d+\.jpg$")


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if not ctx.usable("train"):
        return
    root, exclude = ctx.raw / a.get("root", "."), set(a["exclude_files"])
    items: dict[str, tuple[str, str]] = {}                       # file name -> (relpath, native)
    for rel in walk_images(root):
        p = Path(rel)
        if p.name in exclude:
            ctx.stats["skip:same_file_under_both_labels"] += 1
            continue
        native, m = a["label_values"].get(p.parent.name), NAME.match(p.name)
        if native is None or not m or m["label"] != native or not p.parent.name.startswith(m["mag"]) or p.name in items:
            raise AdapterError(f"oral_epithelium_oscc: unexpected image {rel}")
        items[p.name] = (rel, native)
    if len(items) != int(a["expected_images"]):
        raise AdapterError(f"oral_epithelium_oscc: {len(items)} images, expected {a['expected_images']}")
    links = json.loads((FETCH_LISTS / a["links"]).read_text())
    overlap = [(x, y) for x, y, _ in links["overlap_links"]]
    runs = [(x, y) for x, y, _ in links["run_links"]]
    unknown = {n for pair in overlap + runs for n in pair} - set(items)
    if unknown:
        raise AdapterError(f"oral_epithelium_oscc: links name files that are not there: {sorted(unknown)[:3]}")
    tissue, group = union_groups(sorted(items), overlap), union_groups(sorted(items), overlap + runs)
    labels = defaultdict(set)
    for name, t in tissue.items():
        labels[t].add(items[name][1])
    copies = set(a.get("same_label_copies") or [])
    for name in sorted(items):
        rel, native = items[name]
        if len(labels[tissue[name]]) > 1:
            ctx.stats["skip:same_tissue_under_both_labels"] += 1
            continue
        if name in copies:
            ctx.stats["skip:duplicate_image"] += 1
            continue
        w, h = image_size(root / rel)
        yield ctx.record(root / rel, rel, "train", labels=[native], size=[w, h], group_override=group[name])
