"""WBCAtt attribute labels on the cached images of pbc_acevedo2020 (registry wbcatt_nucleus_shape, wbcatt_granule_type,
wbcatt_granule_color).

The images are those of the approved PBC archive (Mendeley Data snkd93bnjr v1). Its raw files were released on 2026-10-11
after pbc_acevedo2020 had been cached and verified, so nothing is downloaded again: the images are read from the compact
cache <compact root>/<adapter_args.image_cache>/ (360 x 363 px, stored as the exact source bytes; that cache is only read).

adapter_args.table: the authors' official training list (pbc_attr_v1_train.csv), one row per image: img_name, the
attribute columns (label_col is the one of this entry) and path = PBC_dataset_normal_DIB/<cell type>/<img_name>. The
validation and test lists are never fetched, and an image that the training list does not name is never opened.

Join by image name. The adapter raises when the table does not hold adapter_args.expected_rows rows, when a name occurs
twice in the table or in the cache, when a listed image is missing from the cache, or when the cache holds it under
another path than the table. relpath and group are those of the pbc_acevedo2020 record and the holdout key is the shared
download group, so each image has the same holdout side in both datasets; a difference raises.
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Iterator

from data_engine.adapters.core import AdapterError, Context, compact_root
from data_engine.guard import assert_not_quarantined


def iter_records(ctx: Context) -> Iterator[dict]:
    a, eid = ctx.args, ctx.entry["id"]
    if not ctx.usable("train"):                                  # the table is the official training list
        return
    cache = compact_root() / a["image_cache"]
    assert_not_quarantined(cache)
    if not (cache / "manifest.json").exists():                   # a manifest means a whole cache (data_engine.compact)
        raise AdapterError(f"{eid}: no compact cache of {a['image_cache']}")
    with open(ctx.raw / a["table"], newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != int(a["expected_rows"]):
        raise AdapterError(f"{eid}: {len(rows)} rows in {a['table']}, expected {a['expected_rows']}")
    twice = [n for n, k in Counter(r["img_name"] for r in rows).items() if k > 1]
    if twice:
        raise AdapterError(f"{eid}: {len(twice)} image names occur twice in the table, e.g. {twice[0]}")
    names, cached = {r["img_name"] for r in rows}, {}
    with open(cache / "records.jsonl") as f:
        for line in f:
            rec = json.loads(line)
            name = Path(rec["relpath"]).name
            if name not in names:
                continue
            if name in cached:
                raise AdapterError(f"{eid}: {name} occurs twice in the cache of {a['image_cache']}")
            cached[name] = rec
    missing = sorted(names - set(cached))
    if missing:
        raise AdapterError(f"{eid}: {len(missing)} listed images are not in the cache of {a['image_cache']}, e.g. {missing[0]}")
    for row in rows:
        src = cached[row["img_name"]]
        if src["relpath"] != row["path"]:
            raise AdapterError(f"{eid}: {row['img_name']} is {src['relpath']} in the cache and {row['path']} in the table")
        rec = ctx.record(cache / src["image"], src["relpath"], "train", labels=[ctx.map_value(row[a["label_col"]])],
                         size=src["size"], group_override=src["group"])
        if rec["split"] != src["split"]:
            raise AdapterError(f"{eid}: {src['relpath']} is {rec['split']} here and {src['split']} in {a['image_cache']}")
        yield rec
