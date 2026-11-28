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
so frames are joined by union-find over four kinds of link; a group is named by the smallest relpath of its cluster
(which names its class folder: links never cross classes, and a cross-class link of any automatic kind raises, because
stats would hide a label conflict).
  1. Long-hash tiers (near_dup_tiers.tiered_pairs, adapter_args.near_dup_tiers; cache <raw>/_derived/near_dup_pairs.json):
     [0.30, none], [0.40, 20], [0.45, 12] (calibration 2026-11-27: no cross-class pair below 0.369; same-class pairs at
     0.30-0.36 were frames of one video even at MAD 21).
  2. NCC tiers (near_dup_xcorr.xcorr_links, adapter_args.near_dup_xcorr; cache <raw>/_derived/near_dup_xcorr.json), added
     2026-11-28 after the batch-5 audit found frames of one video on both sides of the holdout (camera motion puts them at
     long-hash 0.43-0.58). Calibrated on all 258,840 pairs of the 720 frames; frames of different classes are different
     ears by construction, and no cross-class pair (194,400) reaches any tier:
       central template (64 px, 32 px template, shifts <= 12, blur 1.5) >= 0.94 (cross-class maximum 0.9136; at
         0.915-0.938 it also linked different scenes that share a large glare region, e.g. o39 / o59 0.938);
       smaller template (24 px, shifts <= 16, blur 1) >= 0.95 (cross-class maximum 0.948);
       whole frame (crop_groups.xcorr_pairs definition, 64 px, shifts <= 8) >= 0.95 (cross-class maximum 0.946: the
         speculum ring and the bright-disc layout dominate this score);
       whole frame >= 0.94 together with the central template >= 0.80 (cross-class maximum 0.9242 under that condition).
     Pairs just above and just below each threshold were viewed on contact sheets: just above, frames of one scene (and
     the pair below); just below, frames that other links join anyway, and the glare and layout look-alikes that the
     thresholds keep apart. The whole-frame tier at 0.95 joins two Myringosclerosis views, a pale drum with a white
     horseshoe plaque (mi2-mi10, mi179, mi180) and a purple drum with an orange stripe (mi105-mi113), at 0.950-0.957;
     viewing could not rule out one drum under another white balance, so the link is kept (conservative).
  3. Byte copies (above).
  4. Reviewed links (adapter_args.near_dup_manual, pairs of file stems; an unknown stem or a pair across classes raises):
     94 pairs that every automatic score puts under its tier (zoom, rotation, blur, an instrument in the view or another
     white balance). Found by viewing, round by round, the best not-yet-judged frame pair of every two groups of one class
     above review floors (whole frame >= 0.92, central template >= 0.78, smaller template >= 0.80; about 300 frame pairs,
     205 judged different scenes) and then every group of the final grouping side by side, which found frames of one
     scene at whole-frame 0.68-0.76 (e.g. n172 / n177, the same fold with a knob over a dark area). 22 of the links are
     marked conservative in the registry: same layout, one ear likely but not certain; joining is the safe side for the
     holdout, and the cost is larger groups.
Result (2026-11-28): 87 groups (largest 26 frames, 714 of the 719 records in multi-frame groups), per split and class in
adapter_args.verified_counts. No same-class pair crosses the holdout at whole-frame NCC >= 0.92 (the audit's check found
20 holdout frames with a train partner at >= 0.94 before; the highest is now 0.9187, mi122 / mi7, two different drums),
central template >= 0.84 or smaller template >= 0.86; and between any two groups (whatever side the hash puts them on) no
same-class pair reaches whole frame 0.935, central template 0.938 or smaller template 0.92, all judged different on
viewing. The 2026 audit (PMC13152134) counted 145 near-duplicate sets over all 880 frames. Both ears of one patient
cannot be joined without an id, so the holdout (core's group hash, holdout_frac 0.08, keyed by the download group) stays
optimistic. The same matcher, followed by viewing, should decide which training groups match the 160 official testing
frames (training_hold below): a match drops the whole group.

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
from data_engine.adapters.custom.near_dup_xcorr import xcorr_links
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


def manual_links(pairs, rel_of_stem: dict[str, str], native_of: dict[str, str]) -> list[tuple[str, str]]:
    """adapter_args.near_dup_manual ([[stem, stem], ...]) as relpath pairs; raises on an unknown stem or a pair across
    classes."""
    out = []
    for pair in pairs or []:
        if len(pair) != 2 or any(s not in rel_of_stem for s in pair):
            raise AdapterError(f"chile_ear: near_dup_manual pair {pair!r} names a frame that is not on disk")
        a, b = (rel_of_stem[s] for s in pair)
        if native_of[a] != native_of[b]:
            raise AdapterError(f"chile_ear: near_dup_manual pair {pair!r} joins different classes")
        out.append((a, b))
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
    rel_of_stem = {p.stem: rel_of[(nat, n)] for nat, n, p in frames}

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

    paths = {rel_of[(nat, n)]: p for nat, n, p in frames}
    pairs = tiered_pairs(paths, a["near_dup_tiers"], int(a.get("near_dup_thumb", 64)),
                         ctx.raw / "_derived" / "near_dup_pairs.json")
    xlinks = xcorr_links(paths, a["near_dup_xcorr"], ctx.raw / "_derived" / "near_dup_xcorr.json")
    cross = [(x, y) for x, y, *_ in pairs + xlinks if native_of[x] != native_of[y]]
    if cross:
        raise AdapterError(f"chile_ear: {len(cross)} near-duplicate links join different classes, e.g. {cross[:3]}")
    manual = manual_links(a.get("near_dup_manual"), rel_of_stem, native_of)
    links = [(x, y) for x, y, *_ in pairs + xlinks] + list(copies.items()) + manual
    root_of = union_groups(sorted(native_of), links)
    size = Counter(root_of[rel] for rel in native_of if rel not in copies)       # records per group
    ctx.stats["near_dup_pairs"] += len(pairs)
    for _, _, k, _ in xlinks:
        ctx.stats[f"xcorr_links:tier{k}"] += 1
    ctx.stats["manual_links"] += len(manual)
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
