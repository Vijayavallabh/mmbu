"""Ear imagery database adapter (registry chile_ear_imagery; download_group chile_ear).

Layout (verified 2026-11-27 on Datos.rar, figshare file 21793293: 880 file members, of which the 720 below
'Datos/Training-validation/' were extracted after the member review recorded in fetch_config chile_ear.extract), below
<raw>/Datos/:
  Training-validation/<class folder>/<prefix><n>.jpg   720 RGB JPEGs, 420 x 380, 180 per class, n = 1..180 without gaps:
      'Chronic otitis media'/o<n>.jpg, 'Earwax plug'/e<n>.jpg, Myringosclerosis/mi<n>.jpg, Normal/n<n>.jpg
  Testing/ (the official testing set: the same four folders, 40 frames each, numbered 1..40) was never extracted. If it, or
  any name other than Training-validation, is on disk below Datos/, the adapter raises before anything is listed (names
  only), as it does for a class folder or file name outside adapter_args.
Every extracted frame is official 'train', decided from the folder name before any file is opened: the source study's
720-image training/validation pool (paper Table 1: 144 training + 36 validation frames per class, re-drawn at random 100
times; the release holds no fixed validation subset).

Labels: the class folder through adapter_args.label_values (the archive's verbatim folder names); each folder's files
must carry its prefix (adapter_args.file_prefix) and number 1..expected_counts[native] without gaps. Byte-identical copies
(md5) keep the lowest number (skip:duplicate_image): Chronic otitis media o99 = o103, the only pair.

Groups (split.group_key video_cluster): the frames come from video otoscopies and no video or patient id is published,
so frames are joined by union-find over near-duplicate links (near_dup_tiers.tiered_pairs, tiers in
adapter_args.near_dup_tiers; cached in <raw>/_derived/near_dup_pairs.json); a group is named by the smallest relpath
of its cluster (which names its class folder: links never cross classes). Calibration (2026-11-27, all 720 frames, every pair up to long-hash 0.45
inspected by distance band and samples viewed): no pair of different classes lies below 0.369, and the 4,913
cross-class pairs (different ears by definition) all have a thumbnail MAD of at least 15.4; same-class pairs viewed at
0.30-0.36 were all frames of one video, even at MAD 21 (camera motion), and so were same-class pairs at 0.36-0.43 with
MAD <= 20. Tiers: [0.30, none] (hash only), [0.40, 20], [0.45, 12]. Result: 289 groups, the largest 15 frames, 575 of the
720 frames (574 of the 719 records) in a multi-frame group, no cross-class link (a cross-class link raises: stats would hide
a label conflict).
The 2026 audit (PMC13152134) counted 145 near-duplicate sets over all 880 frames. Both ears of one patient cannot be
joined without an id, so the holdout (core's group hash, holdout_frac 0.08, keyed by the download group) stays
optimistic.

training_hold (registry): the entry may be adapted and cached but is not trained on until the user decides about the
84 official test frames with a near-duplicate in the training pool (audit Table 7).
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.near_dup_tiers import tiered_pairs, union_groups
from data_engine.guard import assert_not_quarantined


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def list_frames(root: Path, train_folder: str, label_values: dict, file_prefix: dict,
                expected: dict) -> list[tuple[str, int, Path]]:
    """[(native, n, path)] of <root>/<train_folder>/<class folder>/<prefix><n>.jpg, sorted. Raises on any name below
    <root> other than train_folder (the testing set above all: checked by name before anything is listed), on a class
    folder outside label_values, on a file that does not match its folder's prefix, and on a count or numbering that
    differs from expected (1..count without gaps)."""
    if not root.is_dir():
        raise AdapterError(f"chile_ear: {root} does not exist")
    names = sorted(p.name for p in root.iterdir())
    if names != [train_folder]:
        raise AdapterError(f"chile_ear: {root} holds {names}; only {train_folder!r} may be on disk (the testing set is "
                           "never extracted)")
    base = root / train_folder
    folders = sorted(p.name for p in base.iterdir())
    if folders != sorted(label_values):
        raise AdapterError(f"chile_ear: class folders {folders} differ from adapter_args.label_values")
    out = []
    for folder in folders:
        native = label_values[folder]
        pat = re.compile(rf"^{re.escape(file_prefix[folder])}(?P<n>[1-9]\d*)\.jpg$")
        nums = {}
        for p in (base / folder).iterdir():
            m = pat.match(p.name)
            if not m or not p.is_file():
                raise AdapterError(f"chile_ear: unexpected entry {folder}/{p.name}")
            nums[int(m["n"])] = p
        want = int(expected[native])
        if sorted(nums) != list(range(1, want + 1)):
            raise AdapterError(f"chile_ear: {folder} holds {len(nums)} frames, expected 1..{want}")
        out += [(native, n, nums[n]) for n in sorted(nums)]
    return out


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if not ctx.usable("train"):              # every extracted frame is official train, decided before any file is opened
        return
    root = ctx.raw / a["root"]
    label_values, prefix = dict(a["label_values"]), dict(a["file_prefix"])
    frames = list_frames(root, a["train_folder"], label_values, prefix, a["expected_counts"])
    rel_of = {(nat, n): p.relative_to(ctx.raw).as_posix() for nat, n, p in frames}
    native_of = {rel: nat for (nat, _), rel in rel_of.items()}

    first: dict[str, str] = {}
    copies = {}
    for nat, n, p in frames:                 # byte-identical copies: keep the lowest number
        h = _md5(p)
        if h in first:
            if native_of[first[h]] != nat:
                raise AdapterError(f"chile_ear: {rel_of[(nat, n)]} is a byte copy of {first[h]} in another class")
            copies[rel_of[(nat, n)]] = first[h]
        else:
            first[h] = rel_of[(nat, n)]

    pairs = tiered_pairs({rel_of[(nat, n)]: p for nat, n, p in frames}, a["near_dup_tiers"],
                         int(a.get("near_dup_thumb", 64)), ctx.raw / "_derived" / "near_dup_pairs.json")
    cross = [(x, y) for x, y, _, _ in pairs if native_of[x] != native_of[y]]
    if cross:
        raise AdapterError(f"chile_ear: {len(cross)} near-duplicate links join different classes, e.g. {cross[:3]}")
    links = [(x, y) for x, y, _, _ in pairs] + list(copies.items())
    root_of = union_groups(sorted(native_of), links)
    size = Counter(root_of[rel] for rel in native_of if rel not in copies)       # records per group
    ctx.stats["near_dup_pairs"] += len(pairs)
    ctx.stats["groups"] += len(size)
    ctx.stats["frames_in_multi_frame_groups"] += sum(k for k in size.values() if k > 1)
    ctx.stats["largest_group"] = max(ctx.stats["largest_group"], max(size.values(), default=0))
    for nat, n, p in frames:
        rel = rel_of[(nat, n)]
        if rel in copies:
            ctx.stats["skip:duplicate_image"] += 1
            continue
        with Image.open(p) as im:
            w, h = im.size
        yield ctx.record(p, rel, "train", labels=[nat], size=[w, h], group_override=root_of[rel], frame=n,
                         cluster_size=size[root_of[rel]])
