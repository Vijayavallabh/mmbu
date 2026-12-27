"""Uganda lung ultrasound adapter (registry lus_uganda_diagnosis, download_group lus_uganda; role msv_ood, test only).

Checked on the release 2026-12-27; it raises unless adapter_args.near_dup_calibrated is true.

Layout: [<top>/]train/{covid,other,healthy}/<image>. Only the official training folder is extracted (fetch_config
lus_uganda.extract.exclude). Any image outside a 'train' folder (validation, test or unknown) raises, unread, as do an
unknown class folder and class counts other than expected_counts.

Groups = scan sessions joined with near-duplicate clusters (the files name no patient). Sessions come from the file names
(session_links): '<n>-<hour>_<minute>_<second>' names of one class and one naming style whose times lie at most
session_gap_s apart, and names that are an epoch time in milliseconds by their date. Files of different days with nearby
times join too, which only makes groups larger. The label is the patient's, so a group is dropped whole when it carries two
labels, or when it holds a file of training_exclude (byte copies of official validation or test images, found in the zip's
central directory by CRC-32 and size; no validation or test member was opened).
"""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Iterator

from data_engine.adapters.core import AdapterError, Context, image_size, walk_images
from data_engine.adapters.custom.longhash_groups import union_groups
from data_engine.adapters.custom.uidatagb import STATE, check_counts, check_ready, dihedral_links, label_conflicts

CLOCK = re.compile(r"-(\d{1,2})_(\d{1,2})_(\d{1,2})$")
EPOCH_MS = re.compile(r"^\d{13}$")
DAY_MS = 86_400_000


def session_links(label: dict[str, str], gap: int) -> list[list]:
    """[[a, b]]: files of one scan session, from the times in the file names."""
    times = defaultdict(list)
    for rel, lab in label.items():
        stem = Path(rel).stem
        m = CLOCK.search(stem)
        if EPOCH_MS.match(stem):
            times[lab, "day", int(stem) // DAY_MS].append((0, rel))
        elif m:
            h, mi, s = map(int, m.groups())
            times[lab, "clock", stem.startswith("image_")].append((h * 3600 + mi * 60 + s, rel))
        else:
            raise AdapterError(f"lus_uganda: no time in the file name {rel}")
    return [[a, b] for v in times.values() for (ta, a), (tb, b) in zip(sorted(v), sorted(v)[1:]) if tb - ta <= gap]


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
    copies = set(ctx.args.get("training_exclude") or [])
    if copies - set(paths):
        raise AdapterError(f"lus_uganda: training_exclude names not in the release: {sorted(copies - set(paths))}")
    links = dihedral_links(paths, ctx.args["near_dup_max_dist"], ctx.raw / "_derived" / "dihedral_links.json")
    group = union_groups(paths, links + session_links(label, int(ctx.args["session_gap_s"])))
    evaluation = {group[r] for r in copies}
    conflict = label_conflicts(group, label) - evaluation
    ctx.stats.update(near_dup_links=len(links), near_dup_clusters=len(set(union_groups(paths, links).values())),
                     groups=len(set(group.values())), groups_eval_copy=len(evaluation), groups_label_conflict=len(conflict))
    for rel in sorted(paths):
        if group[rel] in evaluation:
            ctx.stats["skip:group_with_eval_copy"] += 1
        elif group[rel] in conflict:
            ctx.stats["skip:group_label_conflict"] += 1
        else:
            yield ctx.record(paths[rel], rel, "train", labels=[label[rel]], size=list(image_size(paths[rel])),
                             group_override=group[rel])
