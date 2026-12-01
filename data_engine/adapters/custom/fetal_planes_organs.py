"""Fetal planes and organs view-plane adapter (registry fetal_planes_organs_plane; download_group fetal_planes_organs).

Only the plane entry runs this module. The organ entry of the same download group (fetal_planes_organs_structures) is on a
training_hold (user decision 2026-12-01: plane labels only), so the adapter refuses any other entry id, never reads an
organ annotation, and raises if one is on disk (fetch_config fetal_planes_organs.extract never writes labels/, masks/ or
polig/ members).

Layout (verified 2026-12-01 on the 20 zips of Zenodo 14093338, placed from the user's HF repo jvv7/mmbu-user at ec892f9f
with bytes and md5 equal to the cached record JSON, listed and extracted by data_engine.download --local with into_stem),
below <raw>/<archive stem>/<one top folder>/:
  images/*.jpg                 the frames (RGB JPEG, 1059 x 787 or 1494 x 787; scanner text removed by the authors)
  classes.txt, notes.json      the per-zip organ class list of the annotation export (notes.json: 'Label Studio'); not read
Nine YOLO exports ('<plane>_format_YOLO*.zip', 'antepostkidney_Yolo.zip'; top folder format_YOLO, format_YOLO-2 or
format_YOLO-3; file names '<8 hex>-<plane>_<n>.jpg' or '<plane>_<n>.jpg'), eight segmentation exports
('<plane>_segmentare.zip'; top folder <plane>; '<plane>_<n>.jpg', some '<plane>_<n>(1).jpg') and three brain-plane zips
(transcerebelos.zip, translamic.zip: Segmentare/; transventricular.zip: 'Segmentare 2/'). adapter_args.archives maps every
archive stem to its plane (the native label), its image count and the file-name prefixes its images carry; a missing or
extra archive folder, any other entry, a prefix outside the list or another count raises (layout drift).

Labels: the view plane is the archive the image comes from (the record: 'divided in different view planes'; PARADISE
protocol, PMC10875539: 'The sonographer will select the best frames and place them into the dedicated folder'). The file
names repeat the plane and must agree with it. The YOLO export 'abdomen_format_YOLO-...' holds the abdomcirc_* frames
(abdominal circumference plane; its class list aorta, confluence, rib, spine, stomach is that plane's organ list in the
BMC article, PMC11027391). One label per image; organ annotations are never labels of this entry.

Duplicates within the record (deduplicated before anything is yielded):
  1. Byte-identical files (md5): every frame of the eight segmentation exports is a byte copy of a frame of the same
     plane's YOLO export (the '(1)' names too), and the YOLO exports repeat some frames under a second number. One file per
     md5 is kept: YOLO export first, then the smallest relpath (skip:byte_copy).
  2. Near-exact copies: long DCT hash (data_engine.decontam.hashing.long_hash, normalized Hamming) <= copy_max_dist links
     the same frame stored twice (re-encoded, or with another inpainted patch); calibrated 2026-12-01 on all pairs: up to
     0.05 every pair viewed was one frame (thumbnail mean abs difference <= 2.0 grey levels), consecutive frames start at
     0.07. Within one plane one image per copy cluster is kept (skip:near_exact_copy).
  3. Copies across planes: a copy cluster whose files sit in two planes' archives has conflicting labels, and every image
     of it is dropped (skip:conflicting_plane_copy): measured echogenic / sagittal cord insertion, gallbladder /
     transabdominal cord insertion and transthalamic / transventricular frames (hash 0.0-0.01). No pair of different
     planes lies between 0.0098 and 0.1349, where same-exam frames of adjacent planes begin (Doppler on and off).

Groups (split.group_key near_duplicate_cluster): the release names no patient, examination or video, so groups are
union-find clusters over long-hash pairs <= group_max_dist (also across planes: one examination's frames of adjacent
planes), over all distinct images; a group is named by the smallest relpath of its kept images. Calibration (2026-12-01,
pairs viewed per band): up to 0.30 the pairs were frames of one examination (consecutive frames, numbers often adjacent),
from about 0.33 different examinations of the same plane begin. Clusters stay small (3,412 groups for 3,578 records, the
largest 6 records; no chaining). holdout_frac 0 (holdout policy of 2026-11-29: an overlap-prone set without patient ids):
every record trains, the entry gives no MSV-ID item, and groups drive the whole-group drops of the shard-build dedup.

Colour Doppler (metadata): an image with >= doppler_min_pixels strongly saturated pixels (max - min channel > 60 and
max > 80; measured 2026-12-01 on the distinct images: B-mode frames 0-13, Doppler frames 396 and more, nothing between)
carries metadata_overrides {submodality: 'color doppler'} and context_override (adapter_args.doppler_context); every other
record metadata_overrides {submodality: 'b-mode'}. Both are for consumers that honour per-record overrides; the registry
card covers the others (no entry-wide submodality; per_class_overrides: 'color doppler' for the all-Doppler plane, 'b-mode'
for the planes without Doppler, none for mixed planes; the context names no grey scale). A kept image whose detected
submodality differs from the one the card gives its plane raises, so the card stays true. Counts are cached per file (size,
mtime) in <raw>/_derived/doppler_pixels.json, long hashes in <raw>/_derived/long_hashes.json
(data_engine.adapters.custom.longhash_groups).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.longhash_groups import MAX_WORKERS, link_pairs, long_hashes, union_groups
from data_engine.guard import assert_not_quarantined

ENTRY_ID = "fetal_planes_organs_plane"
NAME = re.compile(r"^(?:[0-9a-f]{8}-)?(?P<prefix>[0-9A-Za-z]+?)_(?P<n>\d+)(?:\((?P<dup>\d+)\))?\.jpg$")
SIDE_FILES = {"classes.txt", "notes.json"}
SKIP_DIRS = {"_downloads", "_derived", "_hf_staging"}
KIND_RANK = {"yolo": 0, "segmentare": 1, "brain": 2}
SAT_MIN, BRIGHT_MIN = 60, 80          # a 'strongly saturated' pixel: max - min channel > SAT_MIN and max channel > BRIGHT_MIN


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def doppler_pixels(path: str) -> int:
    """Pixels whose channels differ by more than SAT_MIN with a maximum above BRIGHT_MIN (colour flow, not grey)."""
    with Image.open(path) as im:
        a = np.asarray(im.convert("RGB"), dtype=np.int16)
    mx, mn = a.max(axis=2), a.min(axis=2)
    return int(((mx - mn > SAT_MIN) & (mx > BRIGHT_MIN)).sum())


def _cached_counts(paths: dict[str, Path], cache: Path, workers: int = MAX_WORKERS) -> dict[str, int]:
    """{relpath: doppler_pixels}, cached as JSON (relpath -> [size, mtime_ns, count]); reused while size and mtime hold."""
    old = json.loads(cache.read_text()) if cache.exists() else {}
    key = {r: [os.stat(p).st_size, os.stat(p).st_mtime_ns] for r, p in paths.items()}
    todo = sorted(r for r in paths if (old.get(r) or [None, None])[:2] != key[r])
    new = {r: old[r] for r in paths if r not in todo}
    if todo:
        n = max(1, min(MAX_WORKERS, int(workers)))
        if n == 1:
            got = [doppler_pixels(str(paths[r])) for r in todo]
        else:
            with ProcessPoolExecutor(n) as ex:
                got = list(ex.map(doppler_pixels, [str(paths[r]) for r in todo], chunksize=16))
        for r, c in zip(todo, got):
            new[r] = key[r] + [c]
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_name(f".{cache.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(dict(sorted(new.items())), indent=0))
        os.replace(tmp, cache)
    return {r: int(new[r][2]) for r in paths}


def list_images(raw: Path, archives: dict) -> list[dict]:
    """[{rel, path, stem, plane, kind, name}] of every image of every archive folder, in relpath order. Raises on a missing
    or extra archive folder, an entry other than <top>/images/*.jpg, <top>/classes.txt and <top>/notes.json, a file name
    whose prefix is not one of its archive's prefixes, or an image count other than the archive's 'images'."""
    found = sorted(p.name for p in raw.iterdir() if p.is_dir() and p.name not in SKIP_DIRS)
    if found != sorted(archives):
        raise AdapterError(f"fetal_planes_organs: archive folders {found} differ from adapter_args.archives "
                           f"(missing {sorted(set(archives) - set(found))}, extra {sorted(set(found) - set(archives))})")
    out = []
    for stem in sorted(archives):
        spec = archives[stem]
        tops = sorted(p.name for p in (raw / stem).iterdir())
        if len(tops) != 1 or not (raw / stem / tops[0]).is_dir():
            raise AdapterError(f"fetal_planes_organs: {stem}/ holds {tops}, expected one top folder")
        top = raw / stem / tops[0]
        for p in sorted(top.iterdir()):
            if not ((p.is_dir() and p.name == "images") or (p.is_file() and p.name in SIDE_FILES)):
                raise AdapterError(f"fetal_planes_organs: unexpected entry {p.relative_to(raw).as_posix()} (organ "
                                   "annotations are never extracted for this group)")
        n = 0
        for p in sorted((top / "images").iterdir()):
            m = NAME.match(p.name)
            if not p.is_file() or not m or m["prefix"] not in spec["prefixes"]:
                raise AdapterError(f"fetal_planes_organs: unexpected image {p.relative_to(raw).as_posix()} (prefixes of "
                                   f"{stem}: {spec['prefixes']})")
            out.append({"rel": p.relative_to(raw).as_posix(), "path": p, "stem": stem, "plane": spec["plane"],
                        "kind": spec["kind"], "name": p.name})
            n += 1
        if n != int(spec["images"]):
            raise AdapterError(f"fetal_planes_organs: {stem} holds {n} images, expected {spec['images']}")
    return sorted(out, key=lambda r: r["rel"])


def _rank(img: dict) -> tuple:
    return KIND_RANK[img["kind"]], img["rel"]


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    if ctx.entry["id"] != ENTRY_ID:
        raise AdapterError(f"fetal_planes_organs: only {ENTRY_ID} uses this release; {ctx.entry['id']} is not built "
                           "(fetal_planes_organs_structures: training_hold, user decision 2026-12-01)")
    assert_not_quarantined(ctx.raw)
    if not ctx.usable("train"):              # no split in the record: every image is official train, decided before any read
        return
    archives = {str(k): v for k, v in a["archives"].items()}
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    bad = sorted({v["plane"] for v in archives.values()} - natives)
    kinds = sorted({v["kind"] for v in archives.values()} - set(KIND_RANK))
    if bad or kinds:
        raise AdapterError(f"fetal_planes_organs: archive planes {bad} are not registry natives, or unknown kinds {kinds}")
    images = list_images(ctx.raw, archives)
    ctx.stats["images"] += len(images)

    by_md5: dict[str, list[dict]] = {}
    for img in images:                       # 1. byte-identical files
        by_md5.setdefault(_md5(img["path"]), []).append(img)
    rep = {h: min(v, key=_rank) for h, v in by_md5.items()}
    planes_of = {rep[h]["rel"]: {x["plane"] for x in v} for h, v in by_md5.items()}
    files_of = {rep[h]["rel"]: len(v) for h, v in by_md5.items()}
    distinct = {r["rel"]: r for r in rep.values()}
    ctx.stats["distinct_md5"] += len(distinct)

    hashes = long_hashes({rel: r["path"] for rel, r in distinct.items()}, ctx.raw / "_derived" / "long_hashes.json")
    copy_max, group_max = float(a["copy_max_dist"]), float(a["group_max_dist"])
    if not 0 < copy_max < group_max < 0.5:
        raise AdapterError("fetal_planes_organs: need 0 < copy_max_dist < group_max_dist < 0.5")
    pairs = link_pairs(hashes, group_max)
    copy_root = union_groups(distinct, [(x, y) for x, y, d in pairs if d <= copy_max])
    clusters: dict[str, list[str]] = {}
    for rel in sorted(distinct):
        clusters.setdefault(copy_root[rel], []).append(rel)
    kept, conflict = set(), set()
    for members in clusters.values():        # 2./3. near-exact copies within a plane, conflicting copies across planes
        planes = set().union(*(planes_of[m] for m in members))
        if len(planes) > 1:
            conflict.update(members)
            ctx.stats["conflicting_plane_clusters"] += 1
        else:
            kept.add(min((distinct[m] for m in members), key=_rank)["rel"])
    group_root = union_groups(distinct, [(x, y) for x, y, _ in pairs])
    name = {}
    for rel in sorted(kept):
        name.setdefault(group_root[rel], rel)            # smallest kept relpath of the cluster
    size = Counter(name[group_root[rel]] for rel in kept)
    dop = _cached_counts({rel: distinct[rel]["path"] for rel in kept}, ctx.raw / "_derived" / "doppler_pixels.json")
    min_dop = int(a["doppler_min_pixels"])
    meta = ctx.entry.get("metadata") or {}
    card = {plane: (ov or {}).get("submodality", meta.get("submodality"))       # the submodality the registry card teaches
            for plane, ov in ((meta.get("per_class_overrides") or {}).items())}
    for rel in sorted(kept):
        plane = distinct[rel]["plane"]
        want = card.get(plane, meta.get("submodality"))
        got = "color doppler" if dop[rel] >= min_dop else "b-mode"
        if want is not None and want != got:
            raise AdapterError(f"fetal_planes_organs: the registry card says submodality {want!r} for {plane}, but {rel} is "
                               f"{got!r} ({dop[rel]} colour pixels): fix metadata.per_class_overrides")
    ctx.stats["near_dup_pairs"] += len(pairs)
    ctx.stats["groups"] += len(size)
    ctx.stats["images_in_multi_image_groups"] += sum(k for k in size.values() if k > 1)
    ctx.stats["largest_group"] = max(ctx.stats["largest_group"], max(size.values(), default=0))
    for img in images:
        rel = img["rel"]
        if rel not in distinct:
            ctx.stats["skip:byte_copy"] += 1
            continue
        if rel in conflict:
            ctx.stats["skip:conflicting_plane_copy"] += 1
            continue
        if rel not in kept:
            ctx.stats["skip:near_exact_copy"] += 1
            continue
        with Image.open(img["path"]) as im:
            w, h = im.size
        extra = {"metadata_overrides": {"submodality": "b-mode"}}
        if dop[rel] >= min_dop:
            extra = {"metadata_overrides": {"submodality": "color doppler"}, "context_override": a["doppler_context"]}
            ctx.stats[f"color_doppler:{img['plane']}"] += 1
        group = name[group_root[rel]]
        yield ctx.record(img["path"], rel, "train", labels=[img["plane"]], size=[w, h], group_override=group,
                         archive=f"{img['stem']}.zip", file_copies=files_of[rel], cluster_size=size[group],
                         doppler_pixels=dop[rel], **extra)
