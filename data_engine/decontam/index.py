"""Reference-hash index and the dedup API (feat-012).

- RefIndex: reference hashes (all variants) written by build_reference_hashes.py as .npz under
  /home/prachh/work/mmbu/reference_hashes/ (hashes and opaque ids only; no pixels, labels or questions).
- Match rule: long-hash normalized Hamming <= LONG_T (or >= 1 - LONG_T: an intensity-inverted copy), or
  near-exact 64-bit hashes (pHash <= P_EXACT and dHash <= D_EXACT). The long hash is robust to gamma (<= 0.10),
  CT-style windowing (<= 0.14) and grayscale conversion (~0) on the calibration scans. Thresholds come from the calibration in tests/test_dedup.py and are re-checked on real
  data against the aggregate distance distribution (a gap between the duplicate mode and the rest).
  Per-reference-set rules: a set listed in build_reference_hashes.SET_MATCH_RULES (the module that names the sets) uses
  its own long-hash cutoff (never looser than LONG_T) and may switch the near-exact rule off; every other set keeps the
  standard rule. The rule is applied per reference ROW, so a candidate can match set A under A's rule and set B under B's.
  An optional embedding stage (DINOv2, Env A) adds hits for intensity-remapped copies.
- Deduper.filter(records): on any hit, drop the whole group (case / volume / video / slide) the record belongs
  to. Only counts are reported; hit statistics never feed data weighting (docs/compliance.md section 4).
- Candidate-side variants (2026-11-28, coordinator decision option a; opt-in per registry entry,
  `dedup.candidate_variants`, read by candidate_variants()): Deduper.filter(records, candidate_variants=spec) also hashes
  every image's re-crops 1-3 px away, its centre crop and the centre crop re-cut the same way
  (hashing.candidate_variant_images) and matches them against every reference row under the entry's calibrated cap
  (RefIndex.match long_cap, near-exact as the entry says). build_shards and build_msv pass the entry's spec; every entry
  without the key runs exactly the standard check (tests/test_dedup_candidate_variants.py proves it byte for byte
  against the pre-variant code).
"""
from __future__ import annotations

import hashlib
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
from PIL import Image

from data_engine.decontam.hashing import LONG_BITS, candidate_hashes, candidate_variant_hashes

LONG_T = 0.28
P_EXACT, D_EXACT = 3, 3
BLOCK = 4096
BLOCK_CELLS = 400_000_000        # candidates x reference rows per block (float32 dot products: ~1.6 GB)
# Shared reference sign matrix (2026-11-26): with the dihedral variants the float32 +/-1 matrix of a full index is
# ~10 GB, and one private copy per worker process put the shared node under memory pressure (THP compaction stalls).
# When MMBU_REF_SIGNS_CACHE names a directory, an index of at least SIGNS_CACHE_MIN_ROWS rows writes the matrix once
# into a .npy file there (keyed by the hash content) and every process memory-maps it read-only (one page-cache copy).
SIGNS_CACHE_ENV = "MMBU_REF_SIGNS_CACHE"
SIGNS_CACHE_MIN_ROWS = 100_000


def _signs(packed: np.ndarray) -> np.ndarray:
    """packed uint8 [N, 128] -> float32 +/-1 [N, LONG_BITS]."""
    bits = np.unpackbits(packed, axis=1)[:, :LONG_BITS].astype(np.float32)
    return bits * 2.0 - 1.0


def shared_signs(packed: np.ndarray, cache_dir: Path, rows_per_chunk: int = 65536, wait_s: float = 3600) -> np.ndarray:
    """Read-only memory map of _signs(packed) stored in cache_dir/signs_<content hash>_<rows>.npy; the first process
    writes it chunk by chunk (small private memory) under a lock file, the others wait for it."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    packed = np.ascontiguousarray(packed, dtype=np.uint8)
    key = hashlib.sha1(packed.tobytes()).hexdigest()[:20]
    path = cache_dir / f"signs_{key}_{len(packed)}.npy"
    lock = path.with_suffix(".lock")
    t0 = time.time()
    while not path.exists():
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            if time.time() - lock.stat().st_mtime > 1800:      # a writer that died: take over
                lock.unlink(missing_ok=True)
                continue
            if time.time() - t0 > wait_s:
                raise TimeoutError(f"waiting for {path}")
            time.sleep(2)
            continue
        try:
            tmp = path.with_name(path.stem + f".{os.getpid()}.tmp.npy")
            mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(len(packed), LONG_BITS))
            for s in range(0, len(packed), rows_per_chunk):
                mm[s:s + rows_per_chunk] = _signs(packed[s:s + rows_per_chunk])
            mm.flush()
            del mm
            os.replace(tmp, path)
        finally:
            os.close(fd)
            lock.unlink(missing_ok=True)
    return np.load(path, mmap_mode="r")


def _signs64(u: np.ndarray) -> np.ndarray:
    """uint64 [N] -> float32 +/-1 [N, 64] (one fixed bit order, the same for candidates and references)."""
    b = np.unpackbits(np.ascontiguousarray(u, dtype=np.uint64).reshape(-1, 1).view(np.uint8), axis=1)
    return b.astype(np.float32) * 2.0 - 1.0


def default_set_rules() -> dict[str, dict]:
    """Per-reference-set overrides of the standard rule (build_reference_hashes.SET_MATCH_RULES; imported lazily because
    that module imports this one)."""
    from data_engine.decontam.build_reference_hashes import SET_MATCH_RULES
    return SET_MATCH_RULES


def set_rule(name: str, rules: dict[str, dict] | None = None) -> tuple[float, bool, float, bool]:
    """(long-hash cutoff, near-exact rule on?, cutoff of the rotation / flip rows, near-exact on those rows?) for one
    reference set: its own entry in the rules, else the '*' entry, else the standard rule (LONG_T, near-exact on).
    Rows whose variant name holds '@' are the dihedral variants (hashing.DIHEDRAL)."""
    rules = default_set_rules() if rules is None else rules
    r = rules.get(str(name), rules.get("*"))
    if r is None:
        return LONG_T, True, LONG_T, True
    t = float(r["long_t"])
    td = float(r.get("long_t_dihedral", t))
    for x in (t, td):
        if not 0.0 < x <= LONG_T:
            raise ValueError(f"reference set {name}: long_t {x} must lie in (0, {LONG_T}] (a set rule may only be "
                             "stricter than the standard long-hash cutoff)")
    near = bool(r.get("near_exact", True))
    return t, near, td, bool(r.get("near_exact_dihedral", near))


def candidate_depad_rule() -> dict:
    """match() keywords for the candidate-side de-padded hashes (build_reference_hashes.CANDIDATE_DEPAD_RULE)."""
    from data_engine.decontam.build_reference_hashes import CANDIDATE_DEPAD_RULE
    return {"long_cap": CANDIDATE_DEPAD_RULE["long_t"], "near_exact": CANDIDATE_DEPAD_RULE["near_exact"]}


@dataclass(frozen=True)
class CandidateVariants:
    """A registry entry's opt-in candidate-side variants (`dedup.candidate_variants`; hashing.candidate_variant_images)
    and the cap they are matched under: index.RefIndex.match(long_cap=long_t, near_exact=near_exact), i.e. long-hash
    distance <= min(long_t, the row's own cutoff), both polarities."""
    shifts_px: tuple[int, ...]
    centre_crop_px: int | None
    long_t: float
    near_exact: bool


CANDIDATE_VARIANT_KEYS = {"shifts_px", "centre_crop_px", "long_t", "near_exact", "provenance"}
MAX_VARIANT_SHIFT = 16


def candidate_variants(entry: dict) -> CandidateVariants | None:
    """The entry's `dedup.candidate_variants`, or None when it has none (every entry without the key is deduplicated
    exactly as before). Shape: {shifts_px: [distinct ints 1..MAX_VARIANT_SHIFT], centre_crop_px: int >= 8 or null,
    long_t: (0, LONG_T], near_exact: bool, provenance: text of the calibration}. Raises ValueError on anything else."""
    d = entry.get("dedup")
    if d is None:
        return None
    eid = entry.get("id", "<entry>")
    if not isinstance(d, dict) or set(d) != {"candidate_variants"}:
        raise ValueError(f"{eid}: dedup must be a mapping with exactly the key 'candidate_variants'")
    cv = d["candidate_variants"]
    if not isinstance(cv, dict) or set(cv) != CANDIDATE_VARIANT_KEYS:
        raise ValueError(f"{eid}: dedup.candidate_variants needs exactly the keys {sorted(CANDIDATE_VARIANT_KEYS)}")
    shifts, centre, t, near = cv["shifts_px"], cv["centre_crop_px"], cv["long_t"], cv["near_exact"]
    if not (isinstance(shifts, list) and shifts and len(set(shifts)) == len(shifts)
            and all(type(s) is int and 1 <= s <= MAX_VARIANT_SHIFT for s in shifts)):
        raise ValueError(f"{eid}: dedup.candidate_variants.shifts_px must list distinct integers in "
                         f"1..{MAX_VARIANT_SHIFT}")
    if centre is not None and not (type(centre) is int and centre >= 8):
        raise ValueError(f"{eid}: dedup.candidate_variants.centre_crop_px must be an integer >= 8 or null")
    if type(t) not in (int, float) or not 0.0 < float(t) <= LONG_T:
        raise ValueError(f"{eid}: dedup.candidate_variants.long_t must lie in (0, {LONG_T}] (a cap: never looser than "
                         "the standard long-hash cutoff)")
    if type(near) is not bool:
        raise ValueError(f"{eid}: dedup.candidate_variants.near_exact must be true or false")
    if not isinstance(cv["provenance"], str) or not cv["provenance"].strip():
        raise ValueError(f"{eid}: dedup.candidate_variants.provenance must name the calibration")
    return CandidateVariants(tuple(shifts), centre, float(t), near)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, stop) runs of True in a bool vector."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


@dataclass
class RefIndex:
    ph: np.ndarray                        # uint64 [N]
    dh: np.ndarray                        # uint64 [N]
    lh: np.ndarray                        # uint8 [N, 128] packed long hashes
    ref_set: np.ndarray                   # str [N]  reference set name (see build_reference_hashes.REFERENCE_SETS)
    ref_id: np.ndarray                    # str [N]  opaque per-image id
    variant: np.ndarray | None = None     # str [N]  hashing variant name ('raw', 'depad', 'raw@r90', ...); None: unknown
    _signs: np.ndarray | None = field(default=None, repr=False)
    rules: dict | None = field(default=None, repr=False)       # None: build_reference_hashes.SET_MATCH_RULES
    _row_rules: tuple | None = field(default=None, repr=False)
    _cut: np.ndarray | None = field(default=None, repr=False)
    _near: list | None = field(default=None, repr=False)

    def is_dihedral(self) -> np.ndarray:
        """bool [N]: the row is a rotation / flip variant (its variant name holds '@')."""
        if self.variant is None:
            return np.zeros(len(self.ph), dtype=bool)
        return np.char.find(self.variant.astype(str), "@") >= 0

    def row_rules(self) -> tuple[np.ndarray, list[tuple[int, int]], bool]:
        """(long-hash cutoff per row float32 [N], [start, stop) runs of rows under the near-exact rule, every row on the
        standard rule?)."""
        if self._row_rules is None:
            lt = np.full(len(self.ref_set), LONG_T, dtype=np.float32)
            ne = np.ones(len(self.ref_set), dtype=bool)
            dih = self.is_dihedral()
            for n in (np.unique(self.ref_set).tolist() if len(self.ref_set) else []):
                t, near, td, near_d = set_rule(n, self.rules)
                if (t, near, td, near_d) != (LONG_T, True, LONG_T, True):
                    sel = self.ref_set == n
                    lt[sel & ~dih], ne[sel & ~dih] = t, near
                    lt[sel & dih], ne[sel & dih] = td, near_d
            self._row_rules = (lt, _runs(ne), bool(ne.all() and (lt == np.float32(LONG_T)).all()))
        return self._row_rules

    @classmethod
    def from_rows(cls, rows: Iterable[tuple]) -> "RefIndex":
        """rows: (ref_set, ref_id, variant, phash, dhash, packed long hash)."""
        rows = list(rows)
        return cls(np.array([r[3] for r in rows], dtype=np.uint64), np.array([r[4] for r in rows], dtype=np.uint64),
                   np.stack([r[5] for r in rows]).astype(np.uint8) if rows else np.zeros((0, 128), np.uint8),
                   np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), np.array([str(r[2]) for r in rows]))

    @classmethod
    def load(cls, paths: Iterable[Path]) -> "RefIndex":
        parts = [np.load(p, allow_pickle=False) for p in paths]
        cat = lambda k: np.concatenate([p[k] for p in parts])       # noqa: E731
        variant = None
        if parts and any("variant" in p.files for p in parts):     # older files carry no variant: none of them dihedral
            variant = np.concatenate([p["variant"].astype(str) if "variant" in p.files
                                      else np.full(len(p["ph"]), "?", dtype=str) for p in parts])
        return cls(cat("ph"), cat("dh"), cat("lh"), cat("ref_set"), cat("ref_id"), variant)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        extra = {} if self.variant is None else {"variant": self.variant.astype(str)}
        np.savez_compressed(path, ph=self.ph, dh=self.dh, lh=self.lh, ref_set=self.ref_set, ref_id=self.ref_id, **extra)

    def __len__(self) -> int:
        return len(self.ph)

    def signs_matrix(self) -> np.ndarray:
        """float32 +/-1 [N, LONG_BITS] of the reference long hashes: private, or a shared memory map (SIGNS_CACHE_ENV)."""
        if self._signs is None:
            cache = os.environ.get(SIGNS_CACHE_ENV)
            if cache and len(self.lh) >= SIGNS_CACHE_MIN_ROWS:
                self._signs = shared_signs(self.lh, Path(cache))
            else:
                self._signs = _signs(self.lh)
        return self._signs

    def long_distances(self, lh: np.ndarray) -> np.ndarray:
        """Normalized Hamming distances [n_candidates, N] via +/-1 products: d = (L - x.y) / 2L."""
        self.signs_matrix()
        q = _signs(np.asarray(lh, dtype=np.uint8))
        return (LONG_BITS - q @ self._signs.T) / (2.0 * LONG_BITS)

    def match(self, ph: np.ndarray, dh: np.ndarray, lh: np.ndarray, long_cap: float | None = None,
              near_exact: bool = True) -> list[list[int]]:
        """For each candidate i return indices of matching reference rows (each row under its set's rule).
        long_cap: a stricter long-hash cutoff for these candidates (min with each row's cutoff); near_exact=False skips
        the 64-bit near-exact rule (both used for the candidate-side de-padded hashes, CANDIDATE_DEPAD_RULE).
        Computed on exact +/-1 dot products (integers in float32): long-hash Hamming h = (L - x.y) / 2, so normalized
        distance <= t or >= 1 - t  <=>  |x.y| >= L - 2 floor(t L); 64-bit Hamming <= k  <=>  x.y >= 64 - 2k."""
        ph, dh = np.asarray(ph, dtype=np.uint64), np.asarray(dh, dtype=np.uint64)
        lt, near_runs, standard = self.row_rules()
        self.signs_matrix()
        if self._cut is None:
            hmax = np.floor(lt.astype(np.float64) * LONG_BITS + 1e-6)
            self._cut = (LONG_BITS - 2.0 * hmax).astype(np.float32)
            self._near = [(a, b, _signs64(self.ph[a:b]), _signs64(self.dh[a:b])) for a, b in near_runs]
        cut = self._cut[0] if standard and len(self._cut) else self._cut[None, :]
        if long_cap is not None:
            cut = np.maximum(cut, np.float32(LONG_BITS - 2.0 * np.floor(float(long_cap) * LONG_BITS + 1e-6)))
        out: list[list[int]] = []
        block = max(64, min(BLOCK, BLOCK_CELLS // max(1, len(self.ph))))   # memory stays flat as the index grows
        for s in range(0, len(ph), block):
            e = s + block
            dot = _signs(np.asarray(lh[s:e], dtype=np.uint8)) @ self._signs.T
            np.abs(dot, out=dot)                                        # >= cut at -x.y: intensity-inverted copy
            hit = dot >= cut
            del dot
            if self._near and near_exact:
                qp, qd = _signs64(ph[s:e]), _signs64(dh[s:e])
                for a, b, rp, rd in self._near:                         # rows whose set keeps the near-exact rule
                    hit[:, a:b] |= ((qp @ rp.T) >= 64 - 2 * P_EXACT) & ((qd @ rd.T) >= 64 - 2 * D_EXACT)
            out += [np.nonzero(row)[0].tolist() for row in hit]
        return out


def open_image(path: str) -> Image.Image:
    return Image.open(path)


def _hash_one(args) -> tuple | None:
    """('raw', phash, dhash, long hash, [extra candidate variants as (name, phash, dhash, long hash)]) or None. Index
    1-3 are the raw image's hashes (as before 2026-11-26); index 4 holds the de-padded crop when it differs
    (hashing.candidate_hashes)."""
    load, path = args
    try:
        hs = candidate_hashes(load(path))
    except Exception:                    # truncated / corrupt file: it cannot be verified clean, so it is dropped
        return None
    return (*hs[0], hs[1:])


def _variant_hash_one(args) -> list[tuple] | None:
    """[(variant, phash, dhash, long hash)] of one candidate's opt-in variants (hashing.candidate_variant_hashes), or
    None when the file cannot be read (the record is then dropped as unreadable by Deduper.filter)."""
    load, path, shifts_px, centre_crop_px = args
    try:
        return candidate_variant_hashes(load(path), shifts_px, centre_crop_px)
    except Exception:
        return None


@dataclass
class Deduper:
    index: RefIndex
    load: Callable[[str], Image.Image] = open_image     # module-level so that it pickles for worker processes
    embed_hits: Callable[[list[dict]], set[int]] | None = None     # optional DINOv2 stage (Env A)
    stats: Counter = field(default_factory=Counter)
    workers: int = 1

    def _hashes(self, records: list[dict]) -> list[tuple | None]:
        jobs = [(self.load, r["image"]) for r in records]
        if self.workers > 1 and len(jobs) > 256:
            with ProcessPoolExecutor(self.workers) as ex:
                return list(ex.map(_hash_one, jobs, chunksize=64))
        return [_hash_one(j) for j in jobs]

    def hits(self, records: list[dict], hashes: list[tuple | None] | None = None) -> set[int]:
        """Indices of records whose image matches any reference image (unreadable images are not hits)."""
        if not records or len(self.index) == 0:
            return set()
        hs = self._hashes(records) if hashes is None else hashes
        found = set()
        raw = [(i, h[1], h[2], h[3]) for i, h in enumerate(hs) if h is not None]
        extra = [(i, v[1], v[2], v[3]) for i, h in enumerate(hs) if h is not None for v in (h[4] if len(h) > 4 else [])]
        for rows, kw in ((raw, {}), (extra, candidate_depad_rule())):
            if rows:
                ph = np.array([r[1] for r in rows], dtype=np.uint64)
                dh = np.array([r[2] for r in rows], dtype=np.uint64)
                lh = np.stack([r[3] for r in rows])
                found |= {rows[j][0] for j, m in enumerate(self.index.match(ph, dh, lh, **kw)) if m}
        if self.embed_hits is not None:
            found |= self.embed_hits(records)
        return found

    def _variant_hashes(self, records: list[dict], spec: CandidateVariants) -> list[list[tuple] | None]:
        jobs = [(self.load, r["image"], spec.shifts_px, spec.centre_crop_px) for r in records]
        if self.workers > 1 and len(jobs) > 256:
            with ProcessPoolExecutor(self.workers) as ex:
                return list(ex.map(_variant_hash_one, jobs, chunksize=16))
        return [_variant_hash_one(j) for j in jobs]

    def variant_hits(self, records: list[dict], spec: CandidateVariants,
                     hashes: list[list[tuple] | None] | None = None) -> set[int]:
        """Indices of records one of whose candidate-side variants (spec: the entry's `dedup.candidate_variants`)
        matches any reference row, under the cap: long-hash distance <= min(spec.long_t, the row's cutoff), near-exact
        rule only when spec.near_exact."""
        if not records or len(self.index) == 0:
            return set()
        hs = self._variant_hashes(records, spec) if hashes is None else hashes
        rows = [(i, v[1], v[2], v[3]) for i, h in enumerate(hs) if h for v in h]
        if not rows:
            return set()
        ph = np.array([r[1] for r in rows], dtype=np.uint64)
        dh = np.array([r[2] for r in rows], dtype=np.uint64)
        m = self.index.match(ph, dh, np.stack([r[3] for r in rows]), long_cap=spec.long_t, near_exact=spec.near_exact)
        return {rows[j][0] for j, mm in enumerate(m) if mm}

    def filter(self, records: list[dict], candidate_variants: CandidateVariants | None = None) -> list[dict]:
        """Drop every record of a group with a reference hit, and every record whose image cannot be read.
        candidate_variants (the entry's opt-in `dedup.candidate_variants`, index.candidate_variants): the re-crop and
        centre-crop variants of every image are matched too; None (every other entry) runs exactly the standard check."""
        hs = self._hashes(records) if records else []
        hit = self.hits(records, hs)
        if candidate_variants is not None:
            extra = self.variant_hits(records, candidate_variants) - hit
            self.stats["candidate_variant_image_hits"] += len(extra)       # images hit only through a variant
            hit |= extra
        unreadable = {i for i, h in enumerate(hs) if h is None}
        bad_groups = {(records[i]["dataset_id"], records[i]["group"]) for i in hit}
        kept = [r for i, r in enumerate(records)
                if (r["dataset_id"], r["group"]) not in bad_groups and i not in unreadable]
        self.stats["records_in"] += len(records)
        self.stats["image_hits"] += len(hit)
        self.stats["groups_dropped"] += len(bad_groups)
        self.stats["unreadable_dropped"] += len(unreadable)
        self.stats["records_dropped"] += len(records) - len(kept)
        return kept
