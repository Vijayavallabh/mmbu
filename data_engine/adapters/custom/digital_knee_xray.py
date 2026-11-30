"""Digital Knee X-ray Images adapter (registry entry digital_knee_xray_kl, download_group digital_knee_xray).

Layout (verified 2026-11-27 on the two Mendeley Data t9ndx37v5h v1 RARs, sha256 as registered, extracted with into_stem):
  <raw>/MedicalExpert-I/MedicalExpert-I/<grade folder>/<Name>G<k> (<n>).png    1,650 files
  <raw>/MedicalExpert-II/MedicalExpert-II/<grade folder>/<Name>G<k> (<n>).png  1,650 files
Grade folders 0Normal, 1Doubtful, 2Mild, 3Moderate, 4Severe (adapter_args.grade_values -> natives '0'-'4'); file names
repeat the folder's grade (NormalG0, DoubtfulG1, MildG2, ModerateG3, SevereG4). Per-folder counts equal the article's
Table 2: expert I 514 / 477 / 232 / 221 / 206, expert II 503 / 488 / 232 / 221 / 206 (adapter_args.expected_counts; any
other count, folder or file name raises). PNG: 1,570 RGB (1,567 with three equal channels) and 80 16-bit grey (I;16, read
through render.load_image's windowing); 1,464 images are 300 x 162 px and 186 are 640 x 161 px (both knees side by side).
No official split, no test material: every image is official 'train', decided before any file is read.

Pairing (the archives hold the same files, sorted by each expert's grade). File names cannot pair them: the name carries
the grade, and 473 of the images that both experts graded alike sit under different numbers in the two archives. The two
archives hold the same multiset of files byte for byte (1,633 distinct sha256 per archive, equal multiplicities), and some
images occur more than once inside an archive, byte-identical or with identical pixels in another encoding (71 extra
copies per archive). An image is therefore one decoded pixel array (key: sha1 of mode, size and pixel bytes; cached in
<raw>/_derived/pixel_keys.json): 1,579 images. Label rule (adapter_args.label_rule 'agreement'): an image is a record only
when every copy in both archives carries one grade. Measured 2026-11-27: 1,566 images agree (99.2%; KL 0 469, 1 469, 2 219,
3 203, 4 206); dropped: 10 images that the experts graded differently (all expert I 0, expert II 1) and 3 images whose two
copies inside each archive sit in the 0Normal and the 1Doubtful folder (drop:grades_differ_between_copies_in_one_archive).
No image is missing from either archive. The record's image is the first copy in MedicalExpert-I in path order.

Groups (split.group_key image; no patient id is released): near-duplicate clusters of the agreed images. The release holds
one radiograph many times: re-windowed (other brightness and contrast), shifted or re-cropped and re-sized to the frame
(stretched along one axis when the crop had another aspect ratio), mirrored left-right, and cut out of a 640 x 161 frame of
both knees (a single-knee frame equals one half). A whole-image long hash links only the re-windowed copies (audit
2026-11-28: shifted copies and single-knee crops sat on both sides of the holdout, some under another grade; its 14 named
holdout/train copy pairs lie at long-hash distances 0.36-0.53, above the old 0.32 cutoff, and (1) below scores them
0.59-0.83). Two link sources, joined by union-find (cluster = group, named by its smallest relpath):
  (1) phase correlation (poc_groups, adapter_args.poc) on autocontrasted thumbnails of the whole frame and, for a frame
      wider than 2.4 x its height, of each half; queries also mirrored; each image once the query, once the reference.
      Stage 1 scores all 1,225,395 pairs on 64 x 32 thumbnails (+-8 px) over the zoom grid 0.6-1.5 (x) by 0.5-1.2 (y),
      step 0.1: the copies linked on the cutoff study's pair sheets need zooms of 0.65-1.45 in x and 0.5-1.3 in y
      (re-sized to the frame from crops of another aspect ratio, so stretched by up to 2 along one axis), which a plain
      0.9-1.1 scale sweep misses. Stage 2 re-scores the 132,427 pairs whose coarse score is >= 0.3 on 128 x 64 thumbnails
      (+-16 px), within +-0.1 (step 0.05) of each direction's 3 best coarse zooms. Link at min_score 0.35, set 2026-11-29
      on pair sheets of the decisive pairs (two images in different clusters at the next stricter cutoff), one sheet row
      per distinct cluster merge: all 26 merges at 0.45-0.50 and all 14 at 0.40-0.45 show one radiograph (shifted,
      stretched, mirrored or half of a two-knee frame); at 0.35-0.40, 5 of 6 do and the lowest (0.355, two grade-0
      clusters) is unsure; 11 of the 13 merges at 0.30-0.35 show different knees of similar shape (an independent check,
      2026-11-30, found 2 copies among them: DoubtfulG1 (294)/(309) at 0.331 and NormalG0 (253)/(421) at 0.325), and 0.25-0.30 is the noise
      tail (pairs per 0.01 bin fall from 754 at 0.25 to 9-24 in the 0.30-0.37 valley). 3,721 links (full run 43 min with
      6 threads; scores cached in <raw>/_derived/poc_pairs.json).
  (2) long hash <= near_dup_max_dist 0.25 (re-windowed copies): 268 links, each also a phase-correlation link (>= 0.545).
      The cutoff was 0.32; the 17 long-hash pairs at 0.281-0.317 that phase correlation scores below 0.25 show different
      knees of the same projection.
A cluster whose agreed grades differ shows one radiograph, or the two knees of one two-knee frame, under two grades: with
drop_conflicting_near_dups (default true) it is dropped whole (drop:near_dup_grade_conflict). A one-grade cluster keeps one
record, its first member by file name (one_record_per_cluster, default true: sorted relpath, and all members sit in one
grade folder), so one radiograph is not over-weighted (drop:near_dup_extra_copy); records carry cluster_size. Measured
2026-11-29: 236 clusters of several images (largest 48: 20 two-knee frames and their single-knee crops, graded 2 and 3);
66 conflict clusters, 372 records dropped (16 of these clusters hold a two-knee frame; grades 1/2 in 24, 0/1 in 15, 3/4
in 12); 170 one-grade clusters reduced, 526 extra copies dropped. Result: 668 records, one per group (KL 0 242, 1 249, 2 41,
3 18, 4 118): KL 2 and 3 shrink most, their folders hold few radiographs many times (one KL 3 cluster has 35 images, 13 of
them two-knee frames). Holdout: core's group hash keyed by the download group (619 train / 49 holdout; no holdout x train
record pair scores above 0.27 on an exhaustive scan, registry notes).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.longhash_groups import link_pairs, long_hashes, union_groups
from data_engine.adapters.custom.poc_groups import pairs as poc_pairs    # module path spelled out: core's code hash follows it
from data_engine.guard import assert_not_quarantined

EXPERTS = ("expert_1", "expert_2")
NAME = re.compile(r"^(?P<word>Normal|Doubtful|Mild|Moderate|Severe)G(?P<k>[0-4]) \((?P<n>[1-9]\d*)\)\.png$")
WORD = {"Normal": "0", "Doubtful": "1", "Mild": "2", "Moderate": "3", "Severe": "4"}


def archive_root(raw: Path, archive: str) -> Path:
    """<raw>/<stem>/<stem>/: each RAR was extracted into its own folder and holds one top folder of the same name."""
    stem = archive[:-4] if archive.lower().endswith(".rar") else archive
    return raw / stem / stem


def list_archive(raw: Path, archive: str, grade_values: dict[str, str], expected: dict[str, int]) -> list[tuple]:
    """[(native grade, relpath, path)] of one expert's copy, in path order. Raises on any folder, file name or count
    outside the verified layout."""
    root = archive_root(raw, archive)
    if not root.is_dir():
        raise AdapterError(f"digital_knee_xray: missing {root}")
    folders = sorted(p.name for p in root.iterdir())
    if folders != sorted(grade_values):
        raise AdapterError(f"digital_knee_xray: {archive}: folders {folders}, expected {sorted(grade_values)}")
    out, counts = [], Counter()
    for folder in sorted(grade_values):
        native = grade_values[folder]
        for p in sorted((root / folder).iterdir()):
            m = NAME.match(p.name)
            if not m or not p.is_file() or WORD[m["word"]] != m["k"] or m["k"] != native:
                raise AdapterError(f"digital_knee_xray: unexpected file {p}")
            out.append((native, p.relative_to(raw).as_posix(), p))
            counts[native] += 1
    if dict(counts) != {str(k): int(v) for k, v in expected.items()}:
        raise AdapterError(f"digital_knee_xray: {archive}: counts {dict(counts)}, expected {expected}")
    return out


def pixel_key(path: Path) -> str:
    """sha1 of the decoded image (mode, size, pixel bytes): equal for byte-identical copies and for re-encodings of
    the same pixels."""
    with Image.open(path) as im:
        a = np.asarray(im)
        head = f"{im.mode}|{im.size[0]}x{im.size[1]}|{a.dtype.str}|".encode()
    return hashlib.sha1(head + np.ascontiguousarray(a).tobytes()).hexdigest()


def pixel_keys(files: dict[str, Path], cache: Path) -> dict[str, str]:
    """{relpath: pixel_key}, cached per relpath with the file's size and mtime."""
    old = json.loads(cache.read_text()) if cache.exists() else {}
    out, changed = {}, False
    for rel, p in files.items():
        st = p.stat()
        hit = old.get(rel)
        if hit and hit[:2] == [st.st_size, st.st_mtime_ns]:
            out[rel] = hit[2]
            continue
        out[rel] = pixel_key(p)
        old[rel] = [st.st_size, st.st_mtime_ns, out[rel]]
        changed = True
    if changed:
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_name(f".{cache.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps({r: old[r] for r in sorted(old) if r in files}, indent=0))
        os.replace(tmp, cache)
    return out


def agreed_images(copies: dict[str, list[tuple[str, str, str]]], stats: Counter) -> dict[str, tuple[str, str]]:
    """{pixel key: (agreed native, representative relpath)} from {pixel key: [(expert, native, relpath)]}: kept when
    both experts hold the image and every copy carries one grade; the representative is the first expert_1 copy in
    path order. Drops are counted in `stats`."""
    out = {}
    for key, cs in sorted(copies.items()):
        by = {e: sorted({g for ex, g, _ in cs if ex == e}) for e in EXPERTS}
        if not by[EXPERTS[0]] or not by[EXPERTS[1]]:
            stats["drop:image_in_one_archive_only"] += 1
            continue
        if len(by[EXPERTS[0]]) > 1 or len(by[EXPERTS[1]]) > 1:
            stats["drop:grades_differ_between_copies_in_one_archive"] += 1
            continue
        g1, g2 = by[EXPERTS[0]][0], by[EXPERTS[1]][0]
        if g1 != g2:
            stats[f"drop:experts_disagree:{g1}->{g2}"] += 1
            continue
        stats[f"agree:{g1}"] += 1
        out[key] = (g1, min(r for ex, _, r in cs if ex == EXPERTS[0]))
    return out


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if a.get("label_rule") != "agreement":
        raise AdapterError("digital_knee_xray: adapter_args.label_rule must be 'agreement' (registry needs_human 1)")
    if not ctx.usable("train"):                  # no official split: every image is train, decided before any read
        return
    grade_values = {str(k): str(v) for k, v in a["grade_values"].items()}
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    if set(grade_values.values()) != natives:
        raise AdapterError("digital_knee_xray: grade_values must map onto the registry natives")
    files, copies = {}, defaultdict(list)
    listed = {e: list_archive(ctx.raw, a["archives"][e], grade_values, a["expected_counts"][e]) for e in EXPERTS}
    for e in EXPERTS:
        for native, rel, p in listed[e]:
            files[rel] = p
    keys = pixel_keys(files, ctx.raw / "_derived" / "pixel_keys.json")
    for e in EXPERTS:
        for native, rel, _ in listed[e]:
            copies[keys[rel]].append((e, native, rel))
    ctx.stats["files"] += len(files)
    ctx.stats["images"] += len(copies)
    ctx.stats["extra_copies_in_archive"] += sum(len(cs) for cs in copies.values()) - 2 * len(copies)
    agreed = agreed_images(copies, ctx.stats)
    reps = {rel: native for native, rel in agreed.values()}
    n_copies = {agreed[k][1]: sum(1 for e, _, _ in copies[k] if e == EXPERTS[0]) for k in agreed}
    groups = near_dup_clusters({rel: files[rel] for rel in reps}, a, ctx.raw / "_derived", ctx.stats)
    for rel, (g, size_c) in sorted(select_records(reps, groups, a, ctx.stats).items()):
        native = reps[rel]
        with Image.open(files[rel]) as im:
            size, mode = list(im.size), im.mode
        ctx.stats[f"records:{native}"] += 1
        ctx.stats[f"mode:{mode}"] += 1
        yield ctx.record(files[rel], rel, "train", labels=[native], size=size, group_override=g,
                         copies_per_archive=n_copies[rel], cluster_size=size_c)


def near_dup_clusters(paths: dict[str, Path], a: dict, derived: Path, stats: Counter) -> dict[str, str]:
    """{relpath: cluster} over the agreed images: union-find of the phase-correlation links (adapter_args.poc; shifted,
    re-cropped, re-sized, mirrored and half-of-bilateral copies) and the long-hash links within near_dup_max_dist
    (re-windowed copies). A cluster is named by its smallest relpath."""
    workers = int(a.get("workers", 6))
    hashes = long_hashes(paths, derived / "long_hashes.json", workers)
    lh = link_pairs(hashes, float(a["near_dup_max_dist"]))
    poc = poc_pairs(paths, a["poc"], derived / "poc_pairs.json", workers, stats)
    lh_keys = {(x, y) for x, y, _ in lh}
    poc_keys = {(x, y) for x, y, _ in poc}
    stats["near_dup_pairs_longhash"] += len(lh)
    stats["near_dup_pairs_poc"] += len(poc)
    stats["near_dup_pairs_poc_only"] += len(poc_keys - lh_keys)
    stats["near_dup_pairs_longhash_only"] += len(lh_keys - poc_keys)
    return union_groups(paths, lh + poc)


def select_records(reps: dict[str, str], groups: dict[str, str], a: dict, stats: Counter) -> dict[str, tuple[str, int]]:
    """{kept relpath: (group, cluster size)}. A cluster whose agreed grades differ is dropped whole
    (drop_conflicting_near_dups, default true; kept whole when false); a one-grade cluster keeps its first member by
    relpath (one_record_per_cluster, default true: all its members sit in one grade folder, so this is the first by file
    name), else every member."""
    members = defaultdict(list)
    for rel, g in groups.items():
        members[g].append(rel)
    out = {}
    for g, rels in sorted(members.items()):
        rels.sort()
        if len(rels) > 1:
            stats["near_dup_clusters"] += 1
        if len({reps[r] for r in rels}) > 1:
            stats["near_dup_conflict_clusters"] += 1
            if a.get("drop_conflicting_near_dups", True):
                stats["drop:near_dup_grade_conflict"] += len(rels)
                continue
            keep = rels
        elif a.get("one_record_per_cluster", True):
            keep = rels[:1]
            if len(rels) > 1:
                stats["near_dup_clusters_reduced"] += 1
                stats["drop:near_dup_extra_copy"] += len(rels) - 1
        else:
            keep = rels
        for r in keep:
            out[r] = (g, len(rels))
    # reviewed_drops {relpath: reason}: copies the phase correlation missed, found by an independent check (2026-11-30;
    # SIFT inliers and band-passed ZNCC on viewed pairs): a radiograph under two grades, a kept image whose copy expert II
    # graded differently, or a second same-grade copy. Every listed image must be an agreed image (stale lists raise).
    drops = a.get("reviewed_drops") or {}
    unknown = sorted(set(drops) - set(groups))
    if unknown:
        raise AdapterError(f"digital_knee_xray: reviewed_drops names images that are not agreed images: {unknown[:3]}")
    for rel, why in sorted(drops.items()):
        if rel in out:
            del out[rel]
            stats[f"drop:reviewed:{why}"] += 1
    stats["groups"] += len({g for g, _ in out.values()})
    return out
