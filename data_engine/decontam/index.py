"""Reference-hash index and the dedup API (feat-012).

- RefIndex: reference hashes (all variants) written by build_reference_hashes.py as .npz under
  /home/prachh/work/mmbu/reference_hashes/ (hashes and opaque ids only; no pixels, labels or questions).
- Match rule: long-hash normalized Hamming <= LONG_T (or >= 1 - LONG_T: an intensity-inverted copy), or
  near-exact 64-bit hashes (pHash <= P_EXACT and dHash <= D_EXACT). The long hash is robust to gamma (<= 0.10),
  CT-style windowing (<= 0.14) and grayscale conversion (~0) on the calibration scans. Thresholds come from the calibration in tests/test_dedup.py and are re-checked on real
  data against the aggregate distance distribution (a gap between the duplicate mode and the rest).
  An optional embedding stage (DINOv2, Env A) adds hits for intensity-remapped copies.
- Deduper.filter(records): on any hit, drop the whole group (case / volume / video / slide) the record belongs
  to. Only counts are reported; hit statistics never feed data weighting (docs/compliance.md section 4).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
from PIL import Image

from data_engine.decontam.hashing import LONG_BITS, hamming, hash_image

LONG_T = 0.28
P_EXACT, D_EXACT = 3, 3
BLOCK = 4096


def _signs(packed: np.ndarray) -> np.ndarray:
    """packed uint8 [N, 128] -> float32 +/-1 [N, LONG_BITS]."""
    bits = np.unpackbits(packed, axis=1)[:, :LONG_BITS].astype(np.float32)
    return bits * 2.0 - 1.0


@dataclass
class RefIndex:
    ph: np.ndarray                        # uint64 [N]
    dh: np.ndarray                        # uint64 [N]
    lh: np.ndarray                        # uint8 [N, 128] packed long hashes
    ref_set: np.ndarray                   # str [N]  reference set name (see build_reference_hashes.REFERENCE_SETS)
    ref_id: np.ndarray                    # str [N]  opaque per-image id
    _signs: np.ndarray | None = field(default=None, repr=False)

    @classmethod
    def from_rows(cls, rows: Iterable[tuple]) -> "RefIndex":
        """rows: (ref_set, ref_id, variant, phash, dhash, packed long hash)."""
        rows = list(rows)
        return cls(np.array([r[3] for r in rows], dtype=np.uint64), np.array([r[4] for r in rows], dtype=np.uint64),
                   np.stack([r[5] for r in rows]).astype(np.uint8) if rows else np.zeros((0, 128), np.uint8),
                   np.array([r[0] for r in rows]), np.array([r[1] for r in rows]))

    @classmethod
    def load(cls, paths: Iterable[Path]) -> "RefIndex":
        parts = [np.load(p, allow_pickle=False) for p in paths]
        cat = lambda k: np.concatenate([p[k] for p in parts])       # noqa: E731
        return cls(cat("ph"), cat("dh"), cat("lh"), cat("ref_set"), cat("ref_id"))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, ph=self.ph, dh=self.dh, lh=self.lh, ref_set=self.ref_set, ref_id=self.ref_id)

    def __len__(self) -> int:
        return len(self.ph)

    def long_distances(self, lh: np.ndarray) -> np.ndarray:
        """Normalized Hamming distances [n_candidates, N] via +/-1 products: d = (L - x.y) / 2L."""
        if self._signs is None:
            self._signs = _signs(self.lh)
        q = _signs(np.asarray(lh, dtype=np.uint8))
        return (LONG_BITS - q @ self._signs.T) / (2.0 * LONG_BITS)

    def match(self, ph: np.ndarray, dh: np.ndarray, lh: np.ndarray) -> list[list[int]]:
        """For each candidate i return indices of matching reference rows."""
        ph, dh = np.asarray(ph, dtype=np.uint64), np.asarray(dh, dtype=np.uint64)
        out: list[list[int]] = []
        for s in range(0, len(ph), BLOCK):
            e = s + BLOCK
            near_exact = (hamming(self.ph[None, :], ph[s:e, None]) <= P_EXACT) & \
                         (hamming(self.dh[None, :], dh[s:e, None]) <= D_EXACT)
            dl = self.long_distances(lh[s:e])
            hit = near_exact | (dl <= LONG_T) | (dl >= 1.0 - LONG_T)    # >= 1-T: intensity-inverted copy (MONOCHROME1)
            out += [np.nonzero(row)[0].tolist() for row in hit]
        return out


@dataclass
class Deduper:
    index: RefIndex
    load: Callable[[str], Image.Image] = field(default=lambda p: Image.open(p))
    embed_hits: Callable[[list[dict]], set[int]] | None = None     # optional DINOv2 stage (Env A)
    stats: Counter = field(default_factory=Counter)

    def hits(self, records: list[dict]) -> set[int]:
        """Indices of records whose image matches any reference image."""
        if not records or len(self.index) == 0:
            return set()
        hs = [hash_image(self.load(r["image"]), reference=False)[0] for r in records]
        ph = np.array([h[1] for h in hs], dtype=np.uint64)
        dh = np.array([h[2] for h in hs], dtype=np.uint64)
        lh = np.stack([h[3] for h in hs])
        found = {i for i, m in enumerate(self.index.match(ph, dh, lh)) if m}
        if self.embed_hits is not None:
            found |= self.embed_hits(records)
        return found

    def filter(self, records: list[dict]) -> list[dict]:
        hit = self.hits(records)
        bad_groups = {(records[i]["dataset_id"], records[i]["group"]) for i in hit}
        kept = [r for r in records if (r["dataset_id"], r["group"]) not in bad_groups]
        self.stats["records_in"] += len(records)
        self.stats["image_hits"] += len(hit)
        self.stats["groups_dropped"] += len(bad_groups)
        self.stats["records_dropped"] += len(records) - len(kept)
        return kept
