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

Groups (split.group_key image; no patient id is released): near-duplicate clusters of the records' images. The release
contains the same radiograph several times with other brightness and contrast (re-exported or re-windowed copies): pairs of
such copies lie at long-hash distances 0.02-0.30, while the bulk of unrelated knees lies at 0.35-0.45 (calibrated
2026-11-27 on the 1,650 files of expert I, pairs inspected in bands: every pair below 0.30 showed one knee radiograph,
0.30-0.35 mixes the same knee with different knees of the same projection). near_dup_max_dist 0.32 links them (union-find,
group = smallest relpath; largest cluster 12 images, no chaining). Records of one cluster whose agreed grades differ show one
radiograph graded differently (e.g. one image in the 1Doubtful, 2Mild and 3Moderate folders of both experts at distances
0.02-0.06): with drop_conflicting_near_dups (default true) the whole cluster is dropped (drop:near_dup_grade_conflict;
measured: 30 records of 7 clusters, 4 of them at distances <= 0.11 and 3 at 0.25-0.31). Result: 1,536 records (KL 0 459,
1 457, 2 213, 3 201, 4 206) in 1,369 groups. Holdout: core's group hash keyed by the download group.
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
    hashes = long_hashes({rel: files[rel] for rel in reps}, ctx.raw / "_derived" / "long_hashes.json",
                         int(a.get("workers", 6)))
    pairs = link_pairs(hashes, float(a["near_dup_max_dist"]))
    groups = union_groups(reps, pairs)
    members = defaultdict(list)
    for rel, g in groups.items():
        members[g].append(rel)
    drop_groups = set()
    if a.get("drop_conflicting_near_dups", True):
        for g, rels in members.items():
            if len({reps[r] for r in rels}) > 1:
                drop_groups.add(g)
                ctx.stats["drop:near_dup_grade_conflict"] += len(rels)
                ctx.stats["near_dup_conflict_clusters"] += 1
    ctx.stats["near_dup_pairs"] += len(pairs)
    ctx.stats["groups"] += len(members) - len(drop_groups)
    ctx.stats["groups_with_several_images"] += sum(1 for g, r in members.items() if len(r) > 1 and g not in drop_groups)
    for rel in sorted(reps):
        g = groups[rel]
        if g in drop_groups:
            continue
        native = reps[rel]
        with Image.open(files[rel]) as im:
            size, mode = list(im.size), im.mode
        ctx.stats[f"records:{native}"] += 1
        ctx.stats[f"mode:{mode}"] += 1
        yield ctx.record(files[rel], rel, "train", labels=[native], size=size, group_override=g,
                         copies_per_archive=n_copies[rel])
