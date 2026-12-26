"""Class-folder radiographs grouped by near-duplicate clusters (registry fraiwan_ddh_xray).

Layout (verified 2026-12-26 on the Mendeley 'Download All' zip of jf3pv98m9g v2): <raw>/A dataset of DDH x-ray
images/331/{DDH,Normal}/<name>.jpg or .jpeg, 120 + 234 RGB images of 331 x 331 px; label = leaf folder. The four smaller
sizes of the same images are never extracted (fetch_config). A folder or a count other than adapter_args.expected_counts
raises before an image is opened. Files whose name starts with a key of adapter_args.exclude_prefix ({prefix: number of
files}) are left out and counted, also before an image is opened; another number raises.

The paper says one image per subject, but the release holds re-saved copies and repeated takes, and gives no patient id.
Images are therefore joined by union-find over near_dup_tiers.tiered_pairs (adapter_args.near_dup_tiers) and the pairs of
adapter_args.extra_links ('<class>/<file>', shifted or turned copies that the hash misses); group = smallest relpath of the
cluster. A cluster with more than one label is dropped whole.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Iterator

from data_engine.adapters.core import AdapterError, Context, image_size, walk_images
from data_engine.adapters.custom.near_dup_tiers import tiered_pairs, union_groups
from data_engine.guard import assert_not_quarantined


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if not ctx.usable("train"):              # no official split: every image is training or evaluation material of ours
        return
    root = ctx.raw / a["root"]
    label_of, path_of = {}, {}
    for r in walk_images(root):
        rel = f"{a['root']}/{r}"
        parts = r.split("/")
        if len(parts) != 2:
            raise AdapterError(f"{ctx.entry['id']}: unexpected file level below {a['root']}")
        label_of[rel], path_of[rel] = parts[0], root / r
    counts = dict(Counter(label_of.values()))
    if counts != {k: int(v) for k, v in a["expected_counts"].items()}:
        raise AdapterError(f"{ctx.entry['id']}: class folders {counts}, expected {a['expected_counts']}")
    for prefix, n in (a.get("exclude_prefix") or {}).items():
        out = [rel for rel in path_of if path_of[rel].name.startswith(prefix)]
        if len(out) != int(n):
            raise AdapterError(f"{ctx.entry['id']}: {len(out)} files named '{prefix}...', expected {n}")
        ctx.stats["skip:excluded_prefix"] += len(out)
        for rel in out:
            del path_of[rel], label_of[rel]
    pairs = tiered_pairs(path_of, a["near_dup_tiers"], int(a.get("near_dup_thumb", 64)),
                         ctx.raw / "_derived" / "near_dup_pairs.json")
    extra = [(f"{a['root']}/{x}", f"{a['root']}/{y}") for x, y in a.get("extra_links") or []]
    if {r for link in extra for r in link} - set(path_of):
        raise AdapterError(f"{ctx.entry['id']}: extra_links names an image that is not there")
    group_of = union_groups(sorted(path_of), [(x, y) for x, y, *_ in pairs] + extra)
    labels_in = defaultdict(set)
    for rel, g in group_of.items():
        labels_in[g].add(label_of[rel])
    ctx.stats["near_dup_pairs"] += len(pairs)
    ctx.stats["groups"] += sum(len(v) == 1 for v in labels_in.values())
    for rel in sorted(path_of):
        g = group_of[rel]
        if len(labels_in[g]) > 1:
            ctx.stats["skip:conflicting_label_cluster"] += 1
            continue
        yield ctx.record(path_of[rel], rel, "train", labels=[label_of[rel]], size=list(image_size(path_of[rel])),
                         group_override=g)
