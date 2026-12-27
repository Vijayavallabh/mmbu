"""SkinDisNet adapter: registry skindisnet, Mendeley Data yj3md44hxg version 2 (SkinDisNet_2.zip).

Layout (verified 2026-12-27): Preprocessed/<Folder_name>/<Image_id>.jpg, six class folders, 1,710 RGB JPEGs of 512 x 512
px, and SkinDisNet_Metadata.csv with one row per image (Folder_name, Patient_id, Image_id, Age, Sex, Leision_location,
Diagnosis). The label is the Diagnosis string; it must be the folder's class ('<Diagnosis> (<code>)'). The authors'
augmented copies (Augmented/) are never extracted, and the adapter stops if that folder is on disk. No official split.

Groups. The Patient_id column alone is not enough: some photographs of two patient numbers show the same scene. Images
are therefore compared with
  the 1023-bit long hash of the whole image (near_dup.hash_dist), and
  local hashes that tolerate crops, shifts and scale, not rotation (data_engine/decontam/crop_match.py; the score is the
  number of keypoints that agree on one position and scale). Calibration on this release: of the 1.46 million pairs of
  an image and a MIRRORED image, which never match truly, none scores 8 or more; the real pairs of different patients
  hold 47 there.
Pairs with a score >= near_dup.min_score (or within hash_dist) are linked. The group is the patient joined with every
linked patient; for consecutive patient numbers near_dup.min_score_consecutive is enough to join. The numbers of
unreliable_patients [first, last] form ONE group: from Contact Dermatitis image 201 on, neighbouring rows match (score
>= 8) across the table's patient boundaries nearly as often as inside a patient (14 of 61 against 67 of 215; before that
0 of 50 against 52 of 150, and 0 of 303 boundaries in the other classes), so the column does not separate patients there,
and only about a third of the true neighbours match at all, so the matches cannot repair it. Linked images that carry
two labels are dropped as a whole cluster (skip:conflicting_label_cluster). The matcher misses rotated views, so
extra_links lists the pairs that a rotation-tolerant check over all pairs (SIFT with a similarity fit, independent of
these hashes; 0 of 1.46 million mirrored control pairs score 7 or more) found beyond the groups; they count as links. Scores are cached in
<raw>/_derived/skindisnet_links.json, keyed by every image's relpath and md5 and by the settings.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, image_size
from data_engine.adapters.custom.longhash_groups import _atomic_write, link_pairs, union_groups
from data_engine.guard import assert_not_quarantined

MAX_PER_OCTAVE = 120
_FEATS: list = []


def _features(path: str):
    from data_engine.decontam.crop_match import features
    from data_engine.decontam.hashing import long_hash
    with Image.open(path) as im:
        rgb = im.convert("RGB")
    return long_hash(rgb), features(rgb, suppress=False, max_per_octave=MAX_PER_OCTAVE)


def _init(feats: list) -> None:
    global _FEATS
    _FEATS = feats


def _scores(job: tuple[int, int]) -> list[tuple[int, int, int]]:
    from data_engine.decontam.crop_match import match
    i, low = job
    got = ((i, j, int(match(_FEATS[i], _FEATS[j]).score)) for j in range(i + 1, len(_FEATS)))
    return [x for x in got if x[2] >= low]


def find_links(paths: dict[str, Path], md5: dict[str, str], cfg: dict, cache: Path, workers: int = 8) -> dict:
    """{'hash': [[a, b, distance]], 'local': [[a, b, score]]} over all image pairs (score >= min_score_consecutive)."""
    rels = sorted(paths)
    low = int(cfg["min_score_consecutive"])
    key = {"settings": {"hash_dist": float(cfg["hash_dist"]), "low": low, "max_per_octave": MAX_PER_OCTAVE},
           "images": [[r, md5[r]] for r in rels]}
    if cache.exists():
        c = json.loads(cache.read_text())
        if {k: c.get(k) for k in key} == key:
            return c["links"]
    workers = min(workers, max(1, len(rels) // 8))
    with ProcessPoolExecutor(workers) as ex:
        feats = list(ex.map(_features, [str(paths[r]) for r in rels], chunksize=8))
    with ProcessPoolExecutor(workers, initializer=_init, initargs=([f[1] for f in feats],)) as ex:
        local = [[rels[i], rels[j], s] for row in ex.map(_scores, [(i, low) for i in range(len(rels))], chunksize=4)
                 for i, j, s in row]
    whole = link_pairs({r: np.asarray(f[0], bool) for r, f in zip(rels, feats)}, float(cfg["hash_dist"]))
    links = {"hash": [list(x) for x in whole], "local": local}
    _atomic_write(cache, json.dumps({**key, "links": links}, indent=0))
    return links


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if not ctx.usable("train"):                                  # no official split: every image is official train
        return
    if (ctx.raw / "Augmented").exists():
        raise AdapterError("skindisnet: the authors' augmented copies are on disk; only Preprocessed/ may be extracted")
    root = ctx.raw / a["images_root"]
    with open(ctx.raw / a["table"], newline="", encoding="utf-8-sig") as fh:
        rows = {f"{a['images_root']}/{r['Folder_name']}/{r['Image_id']}.jpg": r for r in csv.DictReader(fh)}
    images = {p.relative_to(ctx.raw).as_posix(): p for p in sorted(root.rglob("*")) if p.is_file()}
    if set(images) != set(rows):
        raise AdapterError(f"skindisnet: {len(set(rows) - set(images))} rows without an image, "
                           f"{len(set(images) - set(rows))} images without a row")
    label = {rel: rows[rel]["Diagnosis"] for rel in images}
    patient = {rel: rows[rel]["Patient_id"] for rel in images}
    for rel, lab in label.items():
        if rows[rel]["Folder_name"].rsplit(" (", 1)[0] != lab:
            raise AdapterError(f"skindisnet: {rel} has the diagnosis {lab!r}")
    counts = dict(Counter(label.values()))
    if counts != dict(a["expected_counts"]):
        raise AdapterError(f"skindisnet: images per class {counts}, expected {a['expected_counts']}")

    cfg = a["near_dup"]
    md5 = {rel: hashlib.md5(p.read_bytes()).hexdigest() for rel, p in images.items()}
    found = find_links(images, md5, cfg, ctx.raw / "_derived" / "skindisnet_links.json")
    number = {rel: int(p.split("_")[1]) for rel, p in patient.items()}
    links = [(x, y) for x, y, _ in found["hash"]] + \
            [(x, y) for x, y, s in found["local"] if s >= int(cfg["min_score"])] + \
            [(x, y) for x, y in a.get("extra_links") or []]
    if gone := {rel for pair in links for rel in pair} - set(images):
        raise AdapterError(f"skindisnet: linked images are not in the release: {sorted(gone)}")
    weak = [(x, y) for x, y, _ in found["local"] if abs(number[x] - number[y]) == 1]
    lo, hi = a["unreliable_patients"]
    block = [rel for rel in images if lo <= number[rel] <= hi]
    if len({label[rel] for rel in block}) > 1:
        raise AdapterError(f"skindisnet: patients {lo}-{hi} carry more than one label")
    first: dict[str, str] = {}
    same_patient = [(first.setdefault(patient[rel], rel), rel) for rel in images]
    cluster, group = union_groups(images, links), union_groups(images, links + weak + same_patient +
                                                                [(block[0], rel) for rel in block])
    classes = defaultdict(set)
    for rel, c in cluster.items():
        classes[c].add(label[rel])
    ctx.stats["linked_pairs_across_patients"] += sum(patient[x] != patient[y] for x, y in set(links + weak))
    ctx.stats["groups"] += len(set(group.values()))
    for rel, p in images.items():
        if len(classes[cluster[rel]]) > 1:
            ctx.stats["skip:conflicting_label_cluster"] += 1
        else:
            yield ctx.record(p, rel, "train", group_override=patient[group[rel]], labels=[label[rel]],
                             size=list(image_size(p)))
