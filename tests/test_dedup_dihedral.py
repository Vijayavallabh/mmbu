"""Rotation / flip variants of reference images (user approval 2026-11-26, docs/compliance.md section 4): a rotated,
flipped or transposed copy of a reference image must be caught, whichever side was rotated, also after benchmark-style
padding and overlays; the dihedral rows carry their set's (calibrated) rule."""
import io

import numpy as np
import pytest
from PIL import Image
from scipy.ndimage import zoom

from data_engine.decontam import build_reference_hashes as B
from data_engine.decontam.hashing import DIHEDRAL, hash_image, variants
from data_engine.decontam.index import Deduper, RefIndex, set_rule
from data_engine.overlay import OverlayStyle, draw_boxes
from eval.harness_replica.images import pad_to_512


def image(seed: int, size=(300, 220)) -> Image.Image:
    """Smooth random texture (no symmetry) with a bright blob and an intensity ramp at random places / directions:
    every dihedral transform changes it, and different seeds give unrelated images."""
    rng = np.random.default_rng(seed)
    w, h = size
    tex = zoom(rng.random((h // 12 + 1, w // 12 + 1)), 12, order=3)[:h, :w]
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy = rng.uniform(0.15, 0.85) * w, rng.uniform(0.15, 0.85) * h
    blob = ((xx - cx) ** 2 + (yy - cy) ** 2) < (min(w, h) * rng.uniform(0.08, 0.2)) ** 2
    ang = rng.uniform(0, 2 * np.pi)
    ramp = (np.cos(ang) * xx / w + np.sin(ang) * yy / h) * 60
    a = np.clip(60 + 140 * tex + 60 * blob + ramp, 0, 255).astype(np.uint8)
    return Image.fromarray(np.stack([a, a, (a * 0.8).astype(np.uint8)], -1))


def jpeg(img: Image.Image, q: int = 85) -> Image.Image:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=q)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _index(imgs, dihedral=True, name="gmai_test"):
    rows = []
    for i, im in enumerate(imgs):
        rows += [(name, f"r{i}", v, p, d, lh) for v, p, d, lh in
                 hash_image(im, reference=True, dihedral_bases=None if not dihedral else
                            ("raw", "depad", "depad_nooverlay"))]
    return RefIndex.from_rows(rows)


def _matched(idx, img) -> set[str]:
    _, p, d, lh = hash_image(img, reference=False)[0]
    m = idx.match(np.array([p], np.uint64), np.array([d], np.uint64), lh[None])[0]
    return {str(idx.ref_id[k]) for k in m}


def test_variant_rows_per_reference_image():
    plain = image(1)
    assert [v for v, _ in variants(plain, True)] == ["raw", "depad"] + [f"raw@{op}" for op in DIHEDRAL]
    padded = pad_to_512(plain)
    names = [v for v, _ in variants(padded, True)]
    assert names == ["raw", "depad"] + [f"raw@{op}" for op in DIHEDRAL] + [f"depad@{op}" for op in DIHEDRAL]
    boxed = pad_to_512(draw_boxes(plain, [(40, 40, 100, 80)], OverlayStyle((0, 255, 0), 3, "outline", 1.0)))
    names = [v for v, _ in variants(boxed, True)]
    assert len(names) == 4 + 3 * 7 and "depad_nooverlay@transpose" in names
    assert [v for v, _ in variants(plain, True, dihedral_bases=None)] == ["raw", "depad"]
    assert [v for v, _ in variants(plain, False)] == ["raw"]


@pytest.mark.parametrize("op", sorted(DIHEDRAL))
def test_benchmark_copy_rotated_before_padding_is_caught(op):
    srcs = [image(s) for s in range(10, 16)]
    # the benchmark item is a rotated / flipped copy of training image 0, padded to 512 and re-encoded
    refs = [jpeg(pad_to_512(srcs[0].transpose(DIHEDRAL[op]).resize((240, 176) if op in ("r90", "r270", "transpose",
             "transverse") else (176, 240)[::-1])))] + [jpeg(pad_to_512(s)) for s in srcs[1:3]]
    assert "r0" in _matched(_index(refs), srcs[0])
    assert "r0" not in _matched(_index(refs, dihedral=False), srcs[0])          # caught only by the new variants
    assert _matched(_index(refs), image(99)) == set()                          # an unrelated image matches nothing


@pytest.mark.parametrize("op", sorted(DIHEDRAL))
def test_training_copy_stored_rotated_is_caught(op):
    ref = image(20)
    idx = _index([ref, image(21)])
    assert _matched(idx, jpeg(ref.transpose(DIHEDRAL[op]), 90)) == {"r0"}


def test_dihedral_rows_take_their_set_rule_and_drop_the_whole_case(tmp_path):
    src = image(30)
    idx = _index([jpeg(src.transpose(DIHEDRAL["transpose"]))])
    assert idx.is_dihedral().sum() == 7 and not idx.is_dihedral()[:2].any()
    idx.rules = {"gmai_test": {"long_t": 0.28, "long_t_dihedral": 0.001, "near_exact_dihedral": False}}
    assert set_rule("gmai_test", idx.rules) == (0.28, True, 0.001, False)
    assert _matched(idx, src) == set()                                        # dihedral rows switched off
    idx = _index([jpeg(src.transpose(DIHEDRAL["transpose"]))])
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    src.save(a)
    image(31).save(b)
    dd = Deduper(idx)
    kept = dd.filter([{"dataset_id": "d", "group": "case1", "image": str(a)},
                      {"dataset_id": "d", "group": "case1", "image": str(b)},
                      {"dataset_id": "d", "group": "case2", "image": str(b)}])
    assert [r["group"] for r in kept] == ["case2"] and dd.stats["groups_dropped"] == 1


def test_volume_sets_rotate_the_raw_slice_only():
    assert B.VOLUME_DIHEDRAL_BASES == ("raw",)
    im = Image.fromarray((np.arange(64 * 64).reshape(64, 64) % 251).astype(np.uint8))
    rows = hash_image(im, reference=True, dihedral_bases=B.VOLUME_DIHEDRAL_BASES)
    assert [r[0] for r in rows] == ["raw", "depad"] + [f"raw@{op}" for op in DIHEDRAL]


def test_padded_copy_of_a_black_bordered_image_needs_the_candidate_depad_hash(tmp_path):
    """Reference = a benchmark copy padded to 512 of a training image whose own right/bottom border is black: depad() on
    the reference over-crops (it also removes the image's own border), so only the candidate's de-padded hash
    (hashing.candidate_hashes, CANDIDATE_DEPAD_RULE) frames the same content."""
    from data_engine.decontam.hashing import candidate_hashes
    from data_engine.decontam.index import candidate_depad_rule
    src = np.zeros((300, 300, 3), np.uint8)
    src[:200, :210] = np.asarray(image(40, size=(210, 200)))                 # content top-left, black border right/bottom
    src = Image.fromarray(src)
    ref = jpeg(pad_to_512(src.resize((240, 240), Image.BICUBIC)), 90)
    idx = _index([ref])
    hs = candidate_hashes(src)
    assert [h[0] for h in hs] == ["raw", "depad"]
    raw_hit = idx.match(np.array([hs[0][1]], np.uint64), np.array([hs[0][2]], np.uint64), hs[0][3][None])[0]
    dp_hit = idx.match(np.array([hs[1][1]], np.uint64), np.array([hs[1][2]], np.uint64), hs[1][3][None],
                       **candidate_depad_rule())[0]
    assert not raw_hit and dp_hit
    p = tmp_path / "src.png"
    src.save(p)
    dd = Deduper(idx)
    assert dd.filter([{"dataset_id": "d", "group": "g", "image": str(p)}]) == [] and dd.stats["groups_dropped"] == 1
    assert len(candidate_hashes(image(41))) == 1                              # nothing to de-pad: raw only
    other = np.zeros((300, 300, 3), np.uint8)
    other[:200, :210] = np.asarray(image(42, size=(210, 200)))
    oh = candidate_hashes(Image.fromarray(other))[1]
    assert not idx.match(np.array([oh[1]], np.uint64), np.array([oh[2]], np.uint64), oh[3][None], **candidate_depad_rule())[0]
