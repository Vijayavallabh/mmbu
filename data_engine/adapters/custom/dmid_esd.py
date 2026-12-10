"""DMID-ESD adapter (registry dmid_esd_object_class; download_group dmid_esd).

Release: figshare 22179311 v2, DMID-ESD.rar (file 40122634, 345,550,307 bytes, md5 98dff6aa...; MIaMIA Group; Lu G et al.,
'DMID-ESD: A Benchmark Darkfield Microscopy Image Dataset for Erythrocytes and Spirochaete Detection and Classification',
Biomedical Signal Processing and Control 112:108595, 2026). Layout from the RAR5 file headers (read 2026-12-04 by HTTP
range requests: the quick-open record and the headers it does not cache; no member data): DMID-ESD/readme.docx,
DMID-ESD/original images/<N>.png (366), DMID-ESD/masks/<N>.png (366), DMID-ESD/label files/<N>.xml (366) and
DMID-ESD/sub-images/{erythrocytes/ero_<n>.png (5,397), spirochaete/spi_<n>.png (5,665)}: 12,161 files. The release has
no split (no train / validation / test folder).

This entry: the sub-images (one object crop each) labelled by their folder, whose names are the natives 'erythrocytes' and
'spirochaete'. Checks before any image is read (all raise AdapterError): the top level holds only the release folder and
download bookkeeping; DMID-ESD/sub-images/ holds exactly the registry's folders; each folder holds exactly
adapter_args.expected[<folder>] files, all named <prefix>_<n>.png with that folder's prefix (adapter_args.prefixes).
Groups: the crop (no source-image id is released); adapter_args.holdout_frac is 0, because crops of one original image
cannot be kept on one side of a holdout (holdout policy of 2026-11-29).

Copies (the rule of identical_files.py, as the glaucoma entries; numeric scan of 2026-12-10): every crop is hashed
(sha256) and the byte-identical groups must equal adapter_args.identical_groups (keys '<folder>/<file name>'), or the
build stops. The release holds 286 pairs of byte-identical spirochaete crops (its 366 originals also hold 7
byte-identical pairs, which this entry does not read); a group under one folder keeps its
first crop (natural order) and drops the others (stat drop:identical_copy), a group across folders would drop every
member (drop:identical_label_conflict; none in the release). The kept counts per folder must equal
adapter_args.expected_kept_counts.
"""
from __future__ import annotations

import re
from typing import Iterator

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.identical_files import apply_rule, sha256_file
from data_engine.guard import assert_not_quarantined

ALLOWED_TOP_LEVEL = {"_downloads", "download_log.jsonl"}


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    root = str(a["root"])
    natives = [lab["native"] for lab in ctx.entry["labels"]]
    expected = {str(k): int(v) for k, v in a["expected"].items()}
    prefixes = {str(k): str(v) for k, v in a["prefixes"].items()}
    if sorted(natives) != sorted(expected) or sorted(expected) != sorted(prefixes):
        raise AdapterError(f"dmid_esd: registry natives {natives} differ from adapter_args.expected / prefixes")
    extra = {p.name for p in ctx.raw.iterdir()} - ALLOWED_TOP_LEVEL - {root}
    if extra:
        raise AdapterError(f"dmid_esd: unexpected entries under {ctx.raw}: {sorted(extra)}")
    if not ctx.usable("train"):                        # no official split: everything is training data
        return
    sub = ctx.raw / root / "sub-images"
    folders = sorted(p.name for p in sub.iterdir())
    if folders != sorted(natives):
        raise AdapterError(f"dmid_esd: {sub} holds {folders}; expected the registry's {sorted(natives)}")
    items = []                                         # (folder, crop) in folder order, files sorted by name
    for folder in sorted(natives):
        files = sorted((sub / folder).iterdir())
        name = re.compile(rf"^{re.escape(prefixes[folder])}_\d+\.png$")
        odd = [p.name for p in files if not p.is_file() or not name.match(p.name)]
        if odd or len(files) != expected[folder]:
            raise AdapterError(f"dmid_esd: {folder}/ holds {len(files)} files (expected {expected[folder]}); "
                               f"unexpected names {odd[:3]}")
        items += [(folder, p) for p in files]
    for _, p in items:
        assert_not_quarantined(p)
    kept, _ = apply_rule(ctx, "dmid_esd", {f"{f}/{p.name}": sha256_file(p) for f, p in items},
                         {f"{f}/{p.name}": (f,) for f, p in items})
    for folder, p in items:
        if f"{folder}/{p.name}" not in kept:           # a copy (module docstring, 'Copies'); counted by apply_rule
            continue
        ctx.stats[f"label:{folder}"] += 1
        yield ctx.record(p, f"{root}/sub-images/{folder}/{p.name}", "train", labels=[folder])
