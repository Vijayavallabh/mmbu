"""IQ-OTH/NCCD lung CT adapter (registry iq_oth_nccd_lung; download_group iq_oth_nccd_lung).

EXPECTED layout (from the public file list of the author's Kaggle record; the Mendeley zip has not been read yet, because
data.mendeley.com refused this server on 2026-12-26): <raw>/<root>/{Bengin cases,Malignant cases,Normal cases}/*.jpg plus one
text file. Any other folder, another file type in a class folder or a count other than expected_counts raises before an
image is opened. No split, so every image is official 'train'.

Label = class folder, verbatim. The files carry no patient id: groups are the connected components of near-duplicate links
over all classes together (near_dup_tiers.tiered_pairs with adapter_args.near_dup_tiers, to be calibrated on the real
images; the adapter refuses to run without them) and of byte-identical copies. A group with more than one label is dropped
whole and counted; a byte-identical copy is used once."""
from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Iterator

from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.near_dup_tiers import tiered_pairs, union_groups
from data_engine.guard import assert_not_quarantined


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if not a.get("near_dup_tiers"):
        raise AdapterError("iq_oth_nccd_lung: adapter_args.near_dup_tiers is not calibrated yet")
    if not ctx.usable("train"):
        return
    root = ctx.raw / a["root"]
    folders = sorted(p.name for p in root.iterdir() if p.is_dir())
    if folders != sorted(a["folder_labels"]):
        raise AdapterError(f"iq_oth_nccd_lung: folders {folders}, expected {sorted(a['folder_labels'])}")
    paths, native = {}, {}
    for f in folders:
        files = sorted((root / f).iterdir())
        if any(p.suffix.lower() not in (".jpg", ".jpeg", ".png") for p in files) or len(files) != a["expected_counts"][f]:
            raise AdapterError(f"iq_oth_nccd_lung: {f} holds {len(files)} entries, expected {a['expected_counts'][f]} images")
        for p in files:
            rel = p.relative_to(ctx.raw).as_posix()
            paths[rel], native[rel] = p, a["folder_labels"][f]
    first, copies = {}, {}
    for rel in sorted(paths):
        md5 = hashlib.md5(paths[rel].read_bytes()).hexdigest()
        if first.setdefault(md5, rel) != rel:
            copies[rel] = first[md5]
    pairs = tiered_pairs(paths, a["near_dup_tiers"], int(a.get("near_dup_thumb", 64)),
                         ctx.raw / "_derived" / "near_dup_pairs.json")
    group = union_groups(sorted(paths), [(x, y) for x, y, _, _ in pairs] + list(copies.items()))
    labels = defaultdict(set)
    for rel, g in group.items():
        labels[g].add(native[rel])
    ctx.stats["conflicting_label_clusters"] += sum(len(v) > 1 for v in labels.values())
    for rel in sorted(paths):
        if len(labels[group[rel]]) > 1:
            ctx.stats["skip:conflicting_label_cluster"] += 1
        elif rel in copies:
            ctx.stats["skip:duplicate_image"] += 1
        else:
            with Image.open(paths[rel]) as im:
                size = list(im.size)
            yield ctx.record(paths[rel], rel, "train", labels=[native[rel]], size=size, group_override=group[rel])
