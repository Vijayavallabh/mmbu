"""Calibrate the embedding dedup stage (feat-012; Env A, GPU optional).

Positives: benchmark-style copies (overlay, pad, JPEG, resize; references embedded in all hash variants) and
70% centre crops of the source scan. Negatives: other scans of the same synthetic 'scanner' family.
Prints the cosine distributions per backend. Neither SSCD nor DINOv2 separates this synthetic family (the long
DCT hash does), so the embedding stage stays disabled until calibrated on real known duplicates.
"""
from __future__ import annotations

import random

import numpy as np
import pytest

pytest.importorskip("torch")


def _scores(backend):
    from data_engine.decontam.embed import Embedder, max_similarity
    from data_engine.decontam.hashing import variants
    from tests.test_dedup import benchmarkify, scan

    rng = random.Random(0)
    emb = Embedder(backend=backend, batch=32)
    n = 40
    srcs = [scan(i, family=i % 3) for i in range(n)]
    ref_imgs, owner = [], []
    for i, s in enumerate(srcs):
        for _, v in variants(benchmarkify(s, rng), reference=True):
            ref_imgs.append(v)
            owner.append(i)
    refs, owner = emb(ref_imgs), np.array(owner)
    full = emb(srcs)
    crops = emb([s.crop((int(s.width * .15), int(s.height * .15), int(s.width * .85), int(s.height * .85))) for s in srcs])
    negs = emb([scan(10_000 + i, family=i % 3) for i in range(n)])
    own = lambda q, i: max_similarity(q[i:i + 1], refs[owner == i])[0]          # noqa: E731
    pos_full = np.array([own(full, i) for i in range(n)])
    pos_crop = np.array([own(crops, i) for i in range(n)])
    neg_max = max_similarity(negs, refs)
    print(f"\n[{backend}] full-frame copies min {pos_full.min():.3f} p10 {np.percentile(pos_full, 10):.3f} | "
          f"70% crops min {pos_crop.min():.3f} median {np.median(pos_crop):.3f} | "
          f"hard negatives max {neg_max.max():.3f} p99 {np.percentile(neg_max, 99):.3f}")
    return pos_full, pos_crop, neg_max


def test_embedding_stage_is_disabled_until_real_calibration():
    from data_engine.decontam.embed import COS_T, SSCD_PATH, embed_hits_fn
    assert COS_T is None
    with pytest.raises(ValueError):
        embed_hits_fn(None, np.zeros((1, 512), np.float16))
    if SSCD_PATH.exists():
        pos_full, pos_crop, neg_max = _scores("sscd")              # printed for the record (synthetic family)
        assert pos_full.min() > 0.5


def test_dinov2_is_not_discriminative_for_copies():
    pytest.importorskip("transformers")
    pos_full, _, neg_max = _scores("dinov2")
    assert neg_max.max() > np.percentile(pos_full, 10)      # documents why DINOv2 is comparison-only
