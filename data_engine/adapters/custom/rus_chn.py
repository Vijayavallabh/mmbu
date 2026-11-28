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
distinct numbers for 8,210 crops and look like the crop's position in its radiograph: copies under two atlases carry
nearly equal digits), so the crops of one hand cannot be joined. Copies of one exposure are: byte-identical files, and
pairs that register as one image (data_engine.adapters.custom.registration_links, settings adapter_args.registration).
Every pair of the 8,210 crops is registered, with no prefilter: 33,697,945 pairs, the centre of each crop matched in the
other over scales 0.67-1.49 and every offset. Pairs scoring >= 0.8 (and each crop's 5 best partners, 399,216 in all)
are refined, and those with a band-passed overlap NCC >= 0.7 are polished at sub-pixel scale and offset. A copy needs a
polished band-passed NCC >= 0.95, a raw NCC >= 0.98 and an overlap covering at least half of one crop. Groups are the
union-find clusters of these links over ALL crops, so a crop has the same group in every RUS-CHN entry and the holdout
(keyed by the download group) puts it on the same side everywhere.
Calibration (2026-11-28, on this release; registered pairs viewed as crop, aligned copy and difference): the polished
scores split into copies at 0.979-1.0 (498 pairs, raw NCC >= 0.993; the difference is noise, the overlap pixel for
pixel the same exposure, mostly a re-scaled radiograph cut with a slightly different box) and other exposures at 0.921
and below (the difference shows bone outlines and trabecula: similar-looking crops of other hands). Nothing scores in
between; the 18 lowest copies and the 19 highest other pairs were viewed. The earlier long-hash / thumbnail-MAD tiers
missed 344 of these copy pairs (re-scaled and re-cropped copies lie above long-hash 0.25) and linked 3 distal-phalanx
pairs that do not register as one exposure; they are not used any more. Cached in <raw>/_derived/registration_links.json
(the search keyed by the image list and its settings; the decision applied on load).
Conflicts (clusters of copies): a cluster whose crops lie in more than one atlas (one image region filed under two
atlases: 6 clusters, 13 crops; 5 Radius/Ulna and 1 DIPFirst/PIPFirst) is dropped from every entry
(skip:atlas_conflict_cluster). A cluster within one atlas whose crops carry more than one grade (108 clusters, 217
crops; 94 one grade apart, 14 two) is dropped from that atlas's grade entry (skip:grade_conflict_cluster) and kept in
the joint entry, whose label (the atlas) agrees. Byte-identical copies keep the smallest relpath (skip:duplicate_image);
other copies stay as records of their cluster (cluster_size). A crop that is not grey (burned-in coloured detector boxes:
PIPFirst/1/PIPFirst_60016.png) is skipped (skip:colour_overlay).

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


def clusters(crops: list[tuple[str, str, Path]], raw: Path, reg: dict) -> tuple[dict, dict, list]:
    """({relpath: copy cluster}, {relpath: relpath of its byte copy kept}, registration copy links) over every crop."""
    path_of = {p.relative_to(raw).as_posix(): p for _, _, p in crops}
    first, copies = {}, {}
    for rel in sorted(path_of):                     # byte-identical copies: keep the smallest relpath
        h = _md5(path_of[rel])
        if h in first:
            copies[rel] = first[h]
        else:
            first[h] = rel
    found = registration_candidates(path_of, reg, raw / "_derived" / "registration_links.json",
                                    int(reg.get("workers", 1)))
    links = copy_links(found, reg["link"])
    root_of = union_groups(sorted(path_of), [(s["a"], s["b"]) for s in links] + list(copies.items()))
    return root_of, copies, links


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
    root_of, copies, links = clusters(crops, ctx.raw, a["registration"])
    atlas_of = {p.relative_to(ctx.raw).as_posix(): at for at, _, p in crops}
    grade_of = {p.relative_to(ctx.raw).as_posix(): g for _, g, p in crops}
    atlases_in, grades_in = defaultdict(set), defaultdict(set)
    for rel, g in root_of.items():
        atlases_in[g].add(atlas_of[rel])
        grades_in[g].add(grade_of[rel])
    atlas_conflict = {g for g, s in atlases_in.items() if len(s) > 1}
    grade_conflict = {g for g, s in grades_in.items() if len(s) > 1 and g not in atlas_conflict}
    size = Counter(root_of.values())
    ctx.stats["copy_links"] += len(links)
    ctx.stats["byte_copies"] += len(copies)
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
        yield ctx.record(p, rel, "train", labels=[label], size=[w, h], group_override=g, cluster_size=size[g])
