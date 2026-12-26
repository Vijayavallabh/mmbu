"""Uganda lung ultrasound adapter (registry lus_uganda_diagnosis, download_group lus_uganda; role msv_ood, test only).

WRITTEN BEFORE THE FILES WERE HERE (2026-12-26: data.mendeley.com refuses this server with a browser check); it raises
until adapter_args.near_dup_calibrated is true.

Expected layout: [<top>/]train/{covid,other,healthy}/<image>. Only the official training folder is extracted (fetch_config
lus_uganda.extract.exclude). Any image outside a 'train' folder (validation, test or unknown) raises, unread, as do an
unknown class folder and class counts other than expected_counts. Groups = near-duplicate clusters (no documented patient
id in the processed files); a cluster with two labels is dropped whole.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

from data_engine.adapters.core import AdapterError, Context, image_size, walk_images
from data_engine.adapters.custom.longhash_groups import union_groups
from data_engine.adapters.custom.uidatagb import STATE, check_counts, check_ready, dihedral_links, label_conflicts


def iter_records(ctx: Context) -> Iterator[dict]:
    check_ready(ctx, "lus_uganda")
    if not ctx.usable("train"):
        return
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    paths, label = {}, {}
    for rel in walk_images(ctx.raw):
        parts = Path(rel).parts
        if parts[0] in STATE:
            continue
        if len(parts) < 3 or parts[-3] != "train" or parts[-2] not in natives:
            raise AdapterError(f"lus_uganda: {rel} is not in train/<class>/ (only the official training folder may be on disk)")
        paths[rel], label[rel] = ctx.raw / rel, parts[-2]
    check_counts(ctx, label, "lus_uganda")
    links = dihedral_links(paths, ctx.args["near_dup_max_dist"], ctx.raw / "_derived" / "dihedral_links.json")
    group = union_groups(paths, links)
    conflict = label_conflicts(group, label)
    ctx.stats.update(near_dup_links=len(links), near_dup_clusters=len(set(group.values())), clusters_label_conflict=len(conflict))
    for rel in sorted(paths):
        if group[rel] in conflict:
            ctx.stats["skip:cluster_label_conflict"] += 1
            continue
        yield ctx.record(paths[rel], rel, "train", labels=[label[rel]], size=list(image_size(paths[rel])),
                         group_override=group[rel])
