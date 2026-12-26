"""Kurdistan kidney stone CT adapter (registry kurdistan_kidney_stone_ct; download_group kurdistan_kidney_stone_ct).

EXPECTED layout (paper section 4.4 and public name lists; the RAR has not been read yet, because data.mendeley.com refused
this server on 2026-12-26): <raw>/<root>/{Stone,Non-Stone}/P<nnn>_<FA|ME|RA>_<M|F>_<S|NS>_I<nn>.jpg. The augmented copies are
never extracted (fetch_config). No split, so every image is official 'train'.

Label = class folder, verbatim. A name without a patient number, a name whose S / NS code disagrees with its folder, another
folder or a count other than expected_counts raises before an image is opened. Group = patient number; patients that share a
byte-identical image are joined, a copy is used once, and an image filed under both classes is dropped and counted."""
from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from typing import Iterator

from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.near_dup_tiers import union_groups
from data_engine.guard import assert_not_quarantined

NAME = re.compile(r"^(?P<p>P\d+)_(?:FA|ME|RA)_[MF]_(?P<code>N?S)_I\d+\.jpe?g$", re.I)
CODE = {"S": "Stone", "NS": "Non-Stone"}


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if not ctx.usable("train"):
        return
    root = ctx.raw / a["root"]
    folders = sorted(p.name for p in root.iterdir())
    if folders != sorted(a["folder_labels"]):
        raise AdapterError(f"kurdistan_kidney_stone_ct: {folders}, expected {sorted(a['folder_labels'])}")
    items = []
    for f in folders:
        files = sorted((root / f).iterdir())
        if len(files) != a["expected_counts"][f]:
            raise AdapterError(f"kurdistan_kidney_stone_ct: {f} holds {len(files)} files, expected {a['expected_counts'][f]}")
        for p in files:
            m = NAME.match(p.name)
            if not m or CODE[m["code"].upper()] != f:
                raise AdapterError(f"kurdistan_kidney_stone_ct: {f}/{p.name}: no patient number, or its code is not the folder's")
            items.append((p, m["p"].upper(), a["folder_labels"][f]))
    by_md5 = defaultdict(list)
    for it in items:
        by_md5[hashlib.md5(it[0].read_bytes()).hexdigest()].append(it)
    group = union_groups(sorted({i[1] for i in items}), [(c[0][1], i[1]) for c in by_md5.values() for i in c[1:]])
    for copies in by_md5.values():
        if len({i[2] for i in copies}) > 1:
            ctx.stats["skip:conflicting_copies"] += len(copies)
            continue
        ctx.stats["skip:duplicate_image"] += len(copies) - 1
        p, patient, native = copies[0]
        with Image.open(p) as im:
            size = list(im.size)
        yield ctx.record(p, p.relative_to(ctx.raw).as_posix(), "train", labels=[native], size=size, group_override=group[patient])
