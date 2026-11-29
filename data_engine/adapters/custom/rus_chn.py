"""RUS-CHN hand small-joint adapter (registry rus_chn_joint and rus_chn_grade_<atlas>; download_group rus_chn).

Layout (verified 2026-11-28 on arthrosis.zip, the git-lfs object of git.aistudio.baidu.com/181096/SnGEHZ4Q at commit
af6fbdf0, fetched without a credential by a route that is not public: registry source.download note; 8,210 file members,
all extracted after the member review recorded in fetch_config rus_chn.extract), below
<raw>/arthrosis/ (adapter_args.root):
  <atlas>/<grade>/<prefix>_<digits>.png   8,210 crops of single small joints cut from hand-wrist radiographs, RGB PNGs
      with grey content (R = G = B), 37-401 px wide and 45-528 px high, the bone's long axis roughly vertical, distal up.
  The nine atlas folders are the nine RUS-CHN atlases of the China-05 bone-age standard named in the repository README
  ('桡骨图谱、尺骨图谱、第一掌骨图谱、第一近节图谱、第一远节图谱、第三和五掌骨、第三和五近节指骨、第三和五中节指骨、第三和五远节指骨';
  folder -> atlas from the crops, checked on montages of every grade): Radius (distal radius, grades 1-14), Ulna (distal
  ulna, 1-12), MCPFirst (base of the first metacarpal, 1-11), PIPFirst (base of the first proximal phalanx, 1-12),
  DIPFirst (base of the first distal phalanx, 1-11), MCP (head of the third or fifth metacarpal, 1-10), PIP (base of the
  third or fifth proximal phalanx, 1-12), MIP (base of the third or fifth middle phalanx, 1-12; files named MID_*), DIP
  (base of the third or fifth distal phalanx, 1-11). The four third/fifth atlases hold about twice as many crops (two per
  hand). The grade folders are the maturity grades ('每一个图谱中对应10到14个不等的等级'). The prefix is the atlas folder name,
  except MIP/ (MID_). Anything else below the root (another folder, a non-numeric grade folder, a loose file, a name of
  another form, an atlas or grade count other than adapter_args) raises before any image is opened.
No split (the record and README mention none; dataset_infos.json is the platform's empty template), so every crop is
official 'train'.

Groups (split.group_key near_duplicate_cluster): no radiograph id is published (the digits after the prefix are 8,163
distinct numbers for 8,210 crops; they look like the crop's position in its radiograph, since crops of one radiograph
carry nearly equal digits, but positions do not identify a radiograph), so crops are joined from their pixels only.
Groups are the union-find clusters, over ALL crops, of three kinds of links, so a crop has the same group in every RUS-CHN
entry. No holdout (adapter_args.holdout_frac 0, 2026-11-29): crops of one radiograph overlap down to 1-7 px strips, or
not at all (the thumb-and-wrist chain and each finger), and carry no radiograph id, so no leak-free holdout exists; every
record trains and these entries give no MSV-ID items. The groups decide the whole-group drops of the reference-set dedup.
  copies (byte-identical files, and pairs that register as one image: data_engine.adapters.custom.registration_links,
  settings adapter_args.registration). Every pair of the 8,210 crops is registered, with no prefilter: 33,697,945 pairs,
  the centre of each crop matched in the other over scales 0.67-1.49 and every offset. Pairs scoring >= 0.8 (and each
  crop's 5 best partners, 399,216 in all) are refined, and those with a band-passed overlap NCC >= 0.7 are polished at
  sub-pixel scale and offset. A copy needs a polished band-passed NCC >= 0.95, a raw NCC >= 0.98 and an overlap
  covering at least half of one crop;
  same-exposure overlaps (data_engine.adapters.custom.exposure_links, settings adapter_args.exposure): crops of
  neighbouring bones cut from one radiograph overlap, and that overlap is the same 8-bit pixels (checked: MAD 0).
  Linked: every placement at native scale whose overlap is pixel-identical over >= 64 pixels (grey in both crops) and
  holds a textured seed (grey std >= 3): an 8 x 8 window, or, where the overlap is only w = 1-7 px thick, a
  w x max(8, ceil(64 / w)) window of that edge strip (exposure_links docstring: why every such overlap is proposed).
  Every textured seed of every crop is matched exactly (119,360,845 windows and 15,117,371 edge-strip windows, no
  prefilter; no seed value occurs more than 4 times, so none is ignored), each shared seed proposes a placement, and the
  4,389 proposed placements are checked on the whole overlap: 4,342 links, all 100% equal. 3,817 overlaps are at least
  8 px thick (72-41,796 pixels, 86% of them covering 5-30% of the smaller crop, some only a corner) and 525 are 1-7 px
  thick (64-1,806 pixels). By atlas pair: 1,250 MCP/PIP at the MCP joint, 914 MIP/PIP, 625 Radius/Ulna, 605
  DIPFirst/PIPFirst, 536 DIP/MIP, 295 MCPFirst/PIPFirst, 49 MCPFirst/Radius, 68 other. Not linked: identical overlaps
  without a textured seed (flat background, saturated strips), overlaps under 64 pixels, and crops whose boxes do not
  overlap. These crops show different bones: the links only join groups, never copies or conflicts. A neighbour cut
  from a re-scaled copy of the radiograph joins through that copy's own overlaps and the copy links.
  Result: 3,661 groups, 2,367 of them with 2-10 crops (6,916 crops: a thumb-and-wrist chain or a finger chain, doubled
  where a re-scaled copy of the radiograph is joined), 1,294 single crops.
Calibration (2026-11-28, on this release; registered pairs viewed as crop, aligned copy and difference): the polished
scores split into copies at 0.979-1.0 (498 pairs, raw NCC >= 0.993; the difference is noise, the overlap pixel for
pixel the same exposure, mostly a re-scaled radiograph cut with a slightly different box) and other exposures at 0.921
and below (the difference shows bone outlines and trabecula: similar-looking crops of other hands). Nothing scores in
between; the 18 lowest copies and the 19 highest other pairs were viewed. The earlier long-hash / thumbnail-MAD tiers
missed 344 of these copy pairs (re-scaled and re-cropped copies lie above long-hash 0.25) and linked 3 distal-phalanx
pairs that do not register as one exposure; they are not used any more. Cached in <raw>/_derived/registration_links.json
(the search keyed by the image list and its settings; the decision applied on load). Same-exposure calibration: of the
4,389 placements proposed by shared seeds (3,863 by 8 x 8 windows, 526 by edge strips), 4,342 have pixel-identical
overlaps; the other 47 share 1-3 seeds by chance and their overlaps differ (3-76% of pixels equal, median 9%). The
smallest overlaps, the rare atlas pairs, a random sample and 12 of the 1-7 px links were viewed as composites (both crops
at their offset): continuous anatomy of one hand in every one. The third verification's own all-pairs edge-strip search
(written separately, 2026-11-28) found 524 textured pixel-identical overlaps 1-7 px thick; all 524 are among these links.
Cached in <raw>/_derived/exposure_links.json (keyed by the image list and the matching settings; recomputed from scratch
on 2026-11-29 in 47 s at 32 workers, identical).
Conflicts (copy clusters only): a cluster whose crops lie in more than one atlas (one image region filed under two
atlases: 6 clusters, 13 crops; 5 Radius/Ulna and 1 DIPFirst/PIPFirst) is dropped from every entry
(skip:atlas_conflict_cluster). A cluster within one atlas whose crops carry more than one grade (108 clusters, 217
crops; 94 one grade apart, 14 two) is dropped from that atlas's grade entry (skip:grade_conflict_cluster) and kept in
the joint entry, whose label (the atlas) agrees. Byte-identical copies keep the smallest relpath (skip:duplicate_image);
other copies stay as records of their cluster (cluster_size; exposure_group_size counts the group). A crop that is not
grey (burned-in coloured detector boxes: PIPFirst/1/PIPFirst_60016.png) is skipped (skip:colour_overlay).

Modes (adapter_args.mode): 'joint' labels each crop with its atlas folder (registry rus_chn_joint natives); 'grade'
(adapter_args.atlas) labels the crops of one atlas with their grade folder ('1' ... '14', the registry natives).
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.exposure_links import exposure_links, exposure_overlaps
from data_engine.adapters.custom.near_dup_tiers import union_groups
from data_engine.adapters.custom.registration_links import copy_links, registration_candidates
from data_engine.guard import assert_not_quarantined

GRADE = re.compile(r"^[1-9][0-9]?$")


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def file_pattern(atlas: str, prefixes: dict) -> re.Pattern:
    return re.compile(rf"^{re.escape(prefixes.get(atlas, atlas))}_\d+\.png$")


def list_crops(root: Path, atlas_counts: dict, prefixes: dict) -> list[tuple[str, str, Path]]:
    """[(atlas, grade, path)] of <root>/<atlas>/<grade>/<prefix>_<digits>.png, sorted. Raises on an atlas folder set other
    than atlas_counts, a non-numeric grade folder, any entry of another form, and an atlas count other than expected."""
    if not root.is_dir():
        raise AdapterError(f"rus_chn: {root} does not exist")
    atlases = sorted(p.name for p in root.iterdir())
    if atlases != sorted(atlas_counts):
        raise AdapterError(f"rus_chn: {root} holds {atlases}; expected exactly the atlas folders {sorted(atlas_counts)}")
    out = []
    for atlas in atlases:
        pat = file_pattern(atlas, prefixes)
        n = 0
        for gdir in sorted((root / atlas).iterdir(), key=lambda p: (len(p.name), p.name)):
            if not (gdir.is_dir() and GRADE.match(gdir.name)):
                raise AdapterError(f"rus_chn: unexpected entry {atlas}/{gdir.name}")
            files = sorted(gdir.iterdir())
            bad = [p.name for p in files if not (p.is_file() and pat.match(p.name))]
            if bad:
                raise AdapterError(f"rus_chn: unexpected entries in {atlas}/{gdir.name}/: {bad[:5]}")
            out += [(atlas, gdir.name, p) for p in files]
            n += len(files)
        if n != int(atlas_counts[atlas]):
            raise AdapterError(f"rus_chn: {atlas} holds {n} crops, expected {atlas_counts[atlas]}")
    return out


def is_grey(path: Path) -> bool:
    with Image.open(path) as im:
        a = np.asarray(im.convert("RGB"))
    return bool(np.array_equal(a[..., 0], a[..., 1]) and np.array_equal(a[..., 1], a[..., 2]))


def clusters(crops: list[tuple[str, str, Path]], raw: Path, reg: dict, exp: dict) -> tuple[dict, dict, dict, list, list]:
    """({relpath: copy cluster}, {relpath: exposure group}, {relpath: relpath of its byte copy kept}, registration copy
    links, same-exposure links) over every crop. Copy clusters (byte copies + copy links) decide duplicates and label
    conflicts; exposure groups (copy clusters joined by same-exposure overlaps) are the record groups (whole-group dedup
    drops; the holdout, were holdout_frac above 0)."""
    path_of = {p.relative_to(raw).as_posix(): p for _, _, p in crops}
    rels = sorted(path_of)
    first, copies = {}, {}
    for rel in rels:                                # byte-identical copies: keep the smallest relpath
        h = _md5(path_of[rel])
        if h in first:
            copies[rel] = first[h]
        else:
            first[h] = rel
    found = registration_candidates(path_of, reg, raw / "_derived" / "registration_links.json",
                                    int(reg.get("workers", 1)))
    links = copy_links(found, reg["link"])
    pairs = [(s["a"], s["b"]) for s in links] + list(copies.items())
    copy_root = union_groups(rels, pairs)
    efound = exposure_overlaps(path_of, exp, raw / "_derived" / "exposure_links.json", int(exp.get("workers", 1)))
    if efound["stats"].get("ignored_windows", -1) != 0:      # the search claims every textured seed was matched
        raise AdapterError(f"rus_chn: the same-exposure search ignored {efound['stats'].get('ignored_windows')} seed "
                           f"windows (a hash shared by more than max_run windows); raise adapter_args.exposure.max_run")
    elinks = exposure_links(efound, exp)
    group_root = union_groups(rels, pairs + [(s["a"], s["b"]) for s in elinks])
    return copy_root, group_root, copies, links, elinks


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    mode = a.get("mode")
    if mode not in ("joint", "grade"):
        raise AdapterError(f"rus_chn: adapter_args.mode must be 'joint' or 'grade', not {mode!r}")
    if not ctx.usable("train"):                      # every crop is official train (no split in the release)
        return
    prefixes = dict(a.get("file_prefixes") or {})
    crops = list_crops(ctx.raw / a["root"], dict(a["expected_atlas_counts"]), prefixes)
    if mode == "grade":
        atlas = a["atlas"]
        got = Counter(g for at, g, _ in crops if at == atlas)
        want = {str(k): int(v) for k, v in (a.get("expected_grade_counts") or {}).items()}
        if dict(got) != want:
            raise AdapterError(f"rus_chn: {atlas} grade counts {dict(sorted(got.items()))} differ from "
                               f"expected_grade_counts {want}")
    root_of, group_of, copies, links, elinks = clusters(crops, ctx.raw, a["registration"], a["exposure"])
    atlas_of = {p.relative_to(ctx.raw).as_posix(): at for at, _, p in crops}
    grade_of = {p.relative_to(ctx.raw).as_posix(): g for _, g, p in crops}
    atlases_in, grades_in = defaultdict(set), defaultdict(set)
    for rel, g in root_of.items():                   # conflicts are judged on copy clusters only
        atlases_in[g].add(atlas_of[rel])
        grades_in[g].add(grade_of[rel])
    atlas_conflict = {g for g, s in atlases_in.items() if len(s) > 1}
    grade_conflict = {g for g, s in grades_in.items() if len(s) > 1 and g not in atlas_conflict}
    size = Counter(root_of.values())
    gsize = Counter(group_of.values())
    ctx.stats["copy_links"] += len(links)
    ctx.stats["byte_copies"] += len(copies)
    ctx.stats["exposure_links"] += len(elinks)
    ctx.stats["exposure_links_thin"] += sum(1 for s in elinks if s["thin"])
    ctx.stats["exposure_groups_multi"] += sum(1 for v in gsize.values() if v > 1)
    ctx.stats["atlas_conflict_clusters"] += len(atlas_conflict)
    ctx.stats["grade_conflict_clusters"] += len(grade_conflict)
    for at, gr, p in crops:
        rel = p.relative_to(ctx.raw).as_posix()
        if mode == "grade" and at != a["atlas"]:
            continue
        g = root_of[rel]
        if g in atlas_conflict:
            ctx.stats["skip:atlas_conflict_cluster"] += 1
            continue
        if mode == "grade" and g in grade_conflict:
            ctx.stats["skip:grade_conflict_cluster"] += 1
            continue
        if rel in copies:
            ctx.stats["skip:duplicate_image"] += 1
            continue
        if not is_grey(p):
            ctx.stats["skip:colour_overlay"] += 1
            continue
        with Image.open(p) as im:
            w, h = im.size
        label = at if mode == "joint" else gr
        e = group_of[rel]
        yield ctx.record(p, rel, "train", labels=[label], size=[w, h], group_override=e, cluster_size=size[g],
                         exposure_group_size=gsize[e])
