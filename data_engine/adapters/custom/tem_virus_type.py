"""TEM virus adapter (registry tem_virus_type, Mendeley x4dwwfwtw3 v3): the generic imagefolder adapter on the official
training patches, with groups wider than one micrograph.

group_from gives '<class folder>/<micrograph number>'. Some numbers are repeated shots of one field (other focus or a small
stage shift), so their patches show the same particles: adapter_args.same_field lists those micrographs, and each connected
set becomes one group. adapter_args.drop_files lists byte copies. The lists were measured on the files on 2026-12-27 (see
split.notes of the entry); a listed name that does not occur, or class counts other than expected_counts, raise.
"""
from __future__ import annotations

from collections import Counter
from typing import Iterator

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.near_dup_tiers import union_groups
from data_engine.adapters.generic import imagefolder


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    recs = list(imagefolder(ctx))
    counts = Counter(r["labels"][0] for r in recs)
    if dict(counts) != dict(a["expected_counts"]):
        raise AdapterError(f"tem_virus_type: class counts {dict(counts)} differ from expected_counts")
    drop, links = set(a.get("drop_files") or ()), [tuple(x) for x in a.get("same_field") or ()]
    groups = {r["group"] for r in recs}
    missing = (drop - {r["relpath"] for r in recs}) | ({g for x in links for g in x} - groups)
    if missing:
        raise AdapterError(f"tem_virus_type: listed names not in the release: {sorted(missing)}")
    root = union_groups(sorted(groups), links)
    for r in recs:
        if r["relpath"] in drop:
            ctx.stats["skip:duplicate_image"] += 1
            continue
        r["group"] = root[r["group"]]
        r["split"] = ctx.assign(r["group"])
        yield r
