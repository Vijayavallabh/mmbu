"""Match the images of a re-annotated release to the TRAINING images of the registry entries they were taken from, and
give each matched image the source's group and train/holdout side (focus_fetal_heart and fetal_head_biometry re-annotate
FETAL_PLANES_DB images, fetal_head_biometry also HC18 images).

Pool (load_pool): the compact caches (data_engine/compact.py, <compact root>/<entry>/records.jsonl) of the source entries.
Caches hold usable splits only; every row must be official_split 'train' (anything else raises). The same relpath in two
source entries (fetal_planes_db_plane and fetal_planes_db_brain_plane share images) must carry the same group and side.
A missing cache raises: the source entry has to be built first.

Distance: the 1023-bit long DCT hash (data_engine.decontam.hashing.long_hash of the image as render.load_image shows it;
longhash_groups.long_hashes, cached per file under the adapter's _derived/ folder), normalized Hamming distance. The hash
is taken on a 128 x 128 downsample, so it ignores the fetal head biometry set's non-uniform resize to 959 x 661.

Source components: pool images of DIFFERENT source groups within max_dist of each other are copies of one examination
filed under two ids (FETAL_PLANES_DB stores some examinations twice, e.g. patients 778 / 790 and 779 / 791, their images
at long-hash distance 0; measured 2026-12-01: 93 such cross-patient pairs within 0.10 among its training images, none
straddling train and holdout). Groups linked by such pairs form one component, named by its smallest group (numeric order when all digits). A
component whose records sit on both sides of the source holdout is unusable (images matched into it are skipped).

match(): a query image matches the pool images within max_dist. With a name hint (a release that kept the source file
name), the hinted pool image must be among them when it exists in the pool (else skip:name_content_disagree); a hint
absent from the pool (e.g. an official test image's name) leaves the content match to decide. The match takes the
component's group and side. The side is also recomputed as core's group hash under holdout_namespace with the source's
holdout_frac and must agree (else AdapterError: the namespace or fraction is misconfigured).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from data_engine.adapters.core import AdapterError, Context, compact_root
from data_engine.adapters.custom.longhash_groups import long_hashes
from data_engine.guard import assert_not_quarantined


@dataclass(frozen=True)
class PoolImage:
    key: str            # '<entry>/<relpath>'
    relpath: str
    path: Path
    group: str
    split: str
    labels: tuple = ()  # the source entries' image-level labels (diagnostics only)


def load_pool(entries: list[str]) -> dict[str, PoolImage]:
    """{source relpath: PoolImage} over the compact caches of `entries` (first entry wins for a shared relpath)."""
    pool: dict[str, PoolImage] = {}
    for e in entries:
        cache = compact_root() / e
        if not (cache / "manifest.json").exists():
            raise AdapterError(f"source entry {e}: no compact cache in {cache} (build it first)")
        assert_not_quarantined(cache)
        with open(cache / "records.jsonl") as f:
            for line in f:
                r = json.loads(line)
                if r.get("official_split") != "train":
                    raise AdapterError(f"source entry {e}: {r.get('relpath')} is official_split "
                                       f"{r.get('official_split')!r}; the pool holds training images only")
                img = PoolImage(f"{e}/{r['relpath']}", r["relpath"], cache / r["image"], str(r["group"]), r["split"],
                                tuple(r.get("labels") or ()))
                prev = pool.get(r["relpath"])
                if prev is None:
                    pool[r["relpath"]] = img
                elif (prev.group, prev.split) != (img.group, img.split):
                    raise AdapterError(f"{r['relpath']}: group/side differ between {prev.key} and {img.key}")
                else:
                    pool[r["relpath"]] = PoolImage(prev.key, prev.relpath, prev.path, prev.group, prev.split,
                                                   tuple(dict.fromkeys(prev.labels + img.labels)))
    if not pool:
        raise AdapterError(f"source entries {entries}: empty pool")
    return pool


def _signs(bits: list[np.ndarray]) -> np.ndarray:
    return np.where(np.stack(bits), 1.0, -1.0).astype(np.float32)


def _natural(g: str):
    return (0, int(g), g) if g.isdigit() else (1, 0, g)


def components(pool: dict[str, PoolImage], hashes: dict[str, np.ndarray], max_dist: float,
               block: int = 2048) -> tuple[dict[str, str], dict[str, set], int]:
    """({group: component name}, {component name: set of sides}, cross-group pairs) of the source pool."""
    rels = sorted(pool)
    groups = sorted({p.group for p in pool.values()}, key=_natural)
    parent = {g: g for g in groups}

    def find(g):
        while parent[g] != g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g

    s = _signs([hashes[r] for r in rels])
    n_bits, links = s.shape[1], 0
    gid = np.array([pool[r].group for r in rels], dtype=object)
    for i0 in range(0, len(rels), block):
        d = (n_bits - s[i0:i0 + block] @ s.T) / (2 * n_bits)
        for i, j in zip(*np.nonzero(d <= max_dist)):
            a, b = gid[i0 + int(i)], gid[int(j)]
            if i0 + int(i) < int(j) and a != b:
                links += 1
                ra, rb = find(a), find(b)
                if ra != rb:
                    lo, hi = sorted((ra, rb), key=_natural)
                    parent[hi] = lo
    comp = {g: find(g) for g in groups}
    sides: dict[str, set] = {}
    for p in pool.values():
        sides.setdefault(comp[p.group], set()).add(p.split)
    return comp, sides, links


class SourceMatcher:
    """Pool of one source (entries, holdout namespace, holdout fraction) with its hashes and components."""

    def __init__(self, ctx: Context, entries: list[str], namespace: str, holdout_frac: float, max_dist: float,
                 cache: Path, workers: int = 6):
        self.ctx, self.namespace, self.frac, self.max_dist = ctx, namespace, float(holdout_frac), float(max_dist)
        self.pool = load_pool(list(entries))
        self.rels = sorted(self.pool)
        self.index = {r: i for i, r in enumerate(self.rels)}
        hashes = long_hashes({r: self.pool[r].path for r in self.rels}, cache, workers=workers)
        self.signs = _signs([hashes[r] for r in self.rels])
        self.comp, self.sides, links = components(self.pool, hashes, self.max_dist)
        ctx.stats[f"pool:{namespace}:images"] = len(self.rels)
        ctx.stats[f"pool:{namespace}:groups"] = len(self.comp)
        ctx.stats[f"pool:{namespace}:cross_group_links"] = links
        ctx.stats[f"pool:{namespace}:straddling_components"] = sum(len(v) > 1 for v in self.sides.values())
        self._side_ctx = Context({"id": namespace}, ctx.raw, ctx.work, {"holdout_frac": self.frac})

    def side_of(self, component: str) -> str:
        side = self._side_ctx.assign(component)
        if {side} != self.sides[component]:
            raise AdapterError(f"{self.namespace}:{component}: source side(s) {sorted(self.sides[component])} differ from "
                               f"the hash under holdout_namespace {self.namespace!r} / holdout_frac {self.frac} ({side})")
        return side

    def match(self, bits: np.ndarray, hint: str | None = None) -> tuple[dict | None, str | None]:
        """(match, None) or (None, skip reason) for one query image's long-hash bits."""
        q = np.where(bits, 1.0, -1.0).astype(np.float32)
        d = (self.signs.shape[1] - self.signs @ q) / (2 * self.signs.shape[1])
        hits = np.nonzero(d <= self.max_dist)[0]
        if hint is not None and hint in self.index and d[self.index[hint]] > self.max_dist:
            return None, "skip:name_content_disagree"
        if not hits.size:
            return None, "skip:no_training_match"
        comps = {self.comp[self.pool[self.rels[i]].group] for i in hits}
        if len(comps) > 1:
            return None, "skip:matches_several_source_components"
        comp = comps.pop()
        if len(self.sides[comp]) > 1:
            return None, "skip:source_component_straddles"
        best = int(hits[np.argmin(d[hits])])
        if hint is not None and hint in self.index:            # the named source image (FETAL_PLANES_DB also stores
            best = self.index[hint]                           # repeated frames of one patient: equal distances)
        return {"group": comp, "split": self.side_of(comp), "source_relpath": self.rels[best],
                "distance": round(float(d[best]), 4), "n_source_hits": int(hits.size),
                "source_labels": self.pool[self.rels[best]].labels,
                "name_agrees": None if hint is None else hint in self.pool}, None


def cross_side_near_dups(bits: dict[str, np.ndarray], side: dict[str, str], max_dist: float) -> list[tuple[str, str, float]]:
    """Pairs of kept query images within max_dist whose sides differ: [(a, b, distance)] with a < b."""
    keys = sorted(bits)
    if len(keys) < 2:
        return []
    s = _signs([bits[k] for k in keys])
    n_bits, out = s.shape[1], []
    for i0 in range(0, len(keys), 2048):
        d = (n_bits - s[i0:i0 + 2048] @ s.T) / (2 * n_bits)
        for i, j in zip(*np.nonzero(d <= max_dist)):
            a, b = keys[i0 + int(i)], keys[int(j)]
            if a < b and side[a] != side[b]:
                out.append((a, b, round(float(d[i, j]), 4)))
    return sorted(out)
