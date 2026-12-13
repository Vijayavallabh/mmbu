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

Cuts only (2026-12-13, coordinator decision for the MMBU moonshot): adapter_args.resized_copies ({folder, first, last})
names the crops '<folder>/<prefix>_<n>.png', n = first .. last, that are resized or rotated copies of other crops, not
cuts of an original image: the release's 4,532 spirochaete crops spi_1133 .. spi_5664 (all 256 x 256 px), which the
DMID-ESD crop check traced (data_engine/decontam/dmid_esd_crop_check.py, trace layer C, 2026-12-11; ids and numbers only)
as nearest-neighbour upscales or rotations of the cuts spi_0 .. spi_1132, in id-groups of four. They are not records
(stat drop:resized_copy, counted after the copy rule, which still hashes and checks every crop of the release): every
256 px crop is a spirochaete, so the copies add an image-size shortcut and no information, and the per-class quotas cap
the rows anyway. Every named crop must be in the release, and the record counts per folder must equal
adapter_args.expected_record_counts when it is set.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Iterator

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.identical_files import apply_rule, natural_key, sha256_file
from data_engine.guard import assert_not_quarantined

ALLOWED_TOP_LEVEL = {"_downloads", "download_log.jsonl"}


def resized_copy_keys(args: dict, prefixes: dict[str, str], keys: set[str]) -> set[str]:
    """The keys '<folder>/<prefix>_<n>.png' that adapter_args.resized_copies names (module docstring, 'Cuts only'); set()
    without it. AdapterError when it is malformed or names a crop that is not in the release (keys)."""
    rc = args.get("resized_copies")
    if not rc:
        return set()
    try:
        folder, first, last = str(rc["folder"]), int(rc["first"]), int(rc["last"])
    except (KeyError, TypeError, ValueError) as e:
        raise AdapterError(f"dmid_esd: adapter_args.resized_copies needs folder, first and last: {rc}") from e
    if folder not in prefixes or first < 0 or last < first:
        raise AdapterError(f"dmid_esd: adapter_args.resized_copies {rc} names no folder of {sorted(prefixes)} or no "
                           "id range")
    want = {f"{folder}/{prefixes[folder]}_{n}.png" for n in range(first, last + 1)}
    missing = sorted(want - keys, key=natural_key)
    if missing:
        raise AdapterError(f"dmid_esd: adapter_args.resized_copies names {len(missing)} crop(s) that are not in the "
                           f"release, e.g. {missing[:3]}")
    return want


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
    resized = resized_copy_keys(a, prefixes, {f"{f}/{p.name}" for f, p in items})
    records = []
    for folder, p in items:
        key = f"{folder}/{p.name}"
        if key not in kept:                            # a copy (module docstring, 'Copies'); counted by apply_rule
            continue
        if key in resized:                             # a resized or rotated copy (module docstring, 'Cuts only')
            ctx.stats["drop:resized_copy"] += 1
            continue
        records.append((folder, p))
    want = a.get("expected_record_counts")
    if want is not None:
        got = Counter(folder for folder, _ in records)
        if dict(got) != {str(k): int(v) for k, v in want.items()}:
            raise AdapterError(f"dmid_esd: record counts {dict(got)} (after the copy rule and resized_copies) differ "
                               f"from adapter_args.expected_record_counts {want}")
    for folder, p in records:
        ctx.stats[f"label:{folder}"] += 1
        yield ctx.record(p, f"{root}/sub-images/{folder}/{p.name}", "train", labels=[folder])
