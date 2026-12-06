"""Dihedral augmentation of CT / MRI / PET training renders (2026-11-26; docs/research/volumetric_slicing_2026-11-26.md
C4): the image, overlays, answer boxes and the size line follow the transform; laterality samples and orientation-defined
datasets are never transformed; the probability is respected; untransformed samples render exactly as before."""
import json
import random
from collections import Counter

import numpy as np
import pytest
from PIL import Image

from data_engine.harness_view import DIHEDRAL_OPS, ViewConfig, dihedral_box, dihedral_image, dihedral_mask, dihedral_size
from data_engine.render import (LATERALITY, ORIENTATION_DEPENDENT, _render, _stored_mask, dihedral_choice, render,
                                sample_modality)
from eval.harness_replica.parsers import extract_json, extract_tags, parse_boxes, strip_think

PLAIN = dict(native_prob=0.0, pad_prob=0.0, pre_resize_prob=0.0, jpeg_prob=0.0)


def _entry(labels=("liver", "spleen"), modality="ct", eid="toy_ct"):
    return {"id": eid, "mmbu_source_risk": "none",
            "labels": [{"native": n, "target": n.replace("_", " "), "provenance": "x"} for n in labels],
            "question": {"options_name": "structure", "context": "An axial computed tomography image of the human abdomen"},
            "metadata": {"medical_domain": ["radiology"], "modality": modality, "submodality": None,
                         "specimen": "homo sapiens", "body_part": "abdomen", "stain": None, "provenance": "x"}}


def _rec(tmp_path, size=(400, 300), labels=("liver", "spleen"), name="raw"):
    rng = np.random.default_rng(0)
    a = (rng.random((size[1], size[0])) * 200 + 20).astype(np.uint8)       # asymmetric texture
    img = tmp_path / f"{name}.png"
    Image.fromarray(a).save(img)
    mask = np.zeros(size[::-1], np.uint8)
    mask[30:90, 40:160] = 1                                                  # [x, y, w, h] = [40, 30, 120, 60]
    mask[150:270, 250:330] = 2                                               # [250, 150, 80, 120]
    Image.fromarray(mask).save(tmp_path / f"{name}_mask.png")
    return {"dataset_id": "toy_ct", "image": str(img), "relpath": f"{name}.png", "group": name, "official_split": "train",
            "split": "train", "labels": list(labels), "boxes": [[40, 30, 120, 60], [250, 150, 80, 120]],
            "box_labels": list(labels), "mask": str(tmp_path / f"{name}_mask.png"),
            "mask_values": {"1": labels[0], "2": labels[1]}, "mask_labels": sorted(labels), "count": 2,
            "size": list(size), "segments": None}


def _answer(s):
    body = strip_think(s["messages"][-1]["content"])
    if s["container"] == "tags":
        return extract_tags(body).answer
    if s["container"].startswith("json:"):
        return extract_json(body).answer
    return body.rsplit("Answer:", 1)[1].strip()


def _bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    return int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)


@pytest.mark.parametrize("size", [(64, 64), (90, 50), (37, 81)])
@pytest.mark.parametrize("op", DIHEDRAL_OPS)
def test_box_and_mask_transforms_agree_with_the_image(op, size):
    w, h = size
    m = np.zeros((h, w), bool)
    box = (5, 7, 13, 9)
    m[box[1]:box[1] + box[3], box[0]:box[0] + box[2]] = True
    tm = dihedral_mask(m, op)
    assert tm.shape[::-1] == dihedral_size(size, op)
    assert _bbox(tm) == tuple(int(v) for v in dihedral_box(box, op, w, h))
    # the mask follows the same pixel permutation as the image
    img = Image.fromarray((np.arange(w * h).reshape(h, w) % 251).astype(np.uint8))
    ti = np.asarray(dihedral_image(img, op))
    assert ti.shape == tm.shape and set(ti[tm].tolist()) == set(np.asarray(img)[m].tolist())


@pytest.mark.parametrize("op", DIHEDRAL_OPS)
def test_detection_render_image_boxes_and_size_line_follow_the_transform(tmp_path, op):
    rec = _rec(tmp_path)
    cfg = ViewConfig(**PLAIN, size_line_prob=1.0)
    s = _render(_entry(), rec, "detection", random.Random(1), tmp_path / "out", cfg, {"target": "liver"}, op)
    w, h = 400, 300
    assert s["stored_size"] == list(dihedral_size((w, h), op)) and s["dihedral"] == op
    assert parse_boxes(_answer(s)) == [tuple(int(round(v)) for v in dihedral_box((40, 30, 120, 60), op, w, h))]
    want = np.asarray(dihedral_image(Image.open(rec["image"]).convert("RGB"), op))
    assert np.array_equal(np.asarray(Image.open(s["images"][0]).convert("RGB")), want)
    W, H = dihedral_size((w, h), op)
    assert f"width={W} pixels, height={H} pixels" in s["messages"][-2]["content"] or \
        any(f"width={W} pixels, height={H} pixels" in m["content"] for m in s["messages"] if m["role"] == "user")
    # the stored-frame mask used for overlays is the transformed one
    m0 = _stored_mask(rec, {"liver"}, (w, h), (w, h), None)
    assert np.array_equal(_stored_mask(rec, {"liver"}, (w, h), (w, h), op), dihedral_mask(m0, op))


@pytest.mark.parametrize("op", ["r90", "transverse"])
def test_grounded_overlays_are_drawn_in_the_transformed_frame(tmp_path, op):
    rec = _rec(tmp_path)
    cfg = ViewConfig(**PLAIN)
    for kind in ("grounded_box", "grounded_mask"):
        s = _render(_entry(), rec, kind, random.Random(3), tmp_path / "out", cfg, {"target": "liver"}, op)
        a = np.asarray(Image.open(s["images"][0]).convert("RGB")).astype(int)
        base = np.asarray(dihedral_image(Image.open(rec["image"]).convert("RGB"), op)).astype(int)
        changed = np.any(a != base, axis=2)
        inside = np.zeros_like(changed)
        regions = [(40, 30, 120, 60)]                     # the target's region only (a mask outlines one class)
        for r in regions:
            x, y, bw, bh = (int(v) for v in dihedral_box(r, op, 400, 300))
            inside[max(0, y - 6):y + bh + 6, max(0, x - 6):x + bw + 6] = True
        assert changed.any() and not (changed & ~inside).any(), kind     # every drawn pixel is around a region


def test_laterality_samples_are_never_transformed(tmp_path):
    labels = ("kidney_left", "kidney_right")
    rec = _rec(tmp_path, labels=labels)
    entry = _entry(labels=labels)
    cfg = ViewConfig(**PLAIN, dihedral_prob=1.0)
    for kind in ("detection", "grounded_box", "grounded_mask", "metadata"):
        s = render(entry, rec, kind, random.Random(7), tmp_path / "aug", cfg)
        plain = render(entry, rec, kind, random.Random(7), tmp_path / "plain", ViewConfig(**PLAIN))
        if kind == "metadata":
            assert s.get("dihedral") in DIHEDRAL_OPS                 # no laterality in a metadata sample
            continue
        assert "dihedral" not in s and s["dihedral_skip"] == "laterality", kind
        assert s["messages"] == plain["messages"] and s["stored_size"] == plain["stored_size"]
        assert np.array_equal(np.asarray(Image.open(s["images"][0])), np.asarray(Image.open(plain["images"][0])))
    assert LATERALITY.search("kidney_left") and LATERALITY.search("LV myocardium") and LATERALITY.search("right lung")
    assert not LATERALITY.search("leftover") and not LATERALITY.search("LVOT") and not LATERALITY.search("bright")


def test_documentation_keys_of_the_card_are_not_scanned_for_laterality(tmp_path):
    """Laterality is read from metadata VALUES (a stain naming 'the right antecubital vein' counts, also through a class
    override), never from the card's documentation keys: provenance, *_provenance (specificity_provenance, free text
    since 2026-12-04) and *_note (submodality_note). A metadata sample of such a card is transformed."""
    from data_engine.render import mentions_laterality
    rec = _rec(tmp_path)
    cfg = ViewConfig(**PLAIN, dihedral_prob=1.0)
    entry = _entry()
    entry["metadata"].update(provenance="left and right lobes", submodality_note="left null (no submodality)",
                             specificity_provenance="body_part 'abdomen' -> 'left upper quadrant' (bilateral)")
    s = render(entry, rec, "metadata", random.Random(7), tmp_path / "doc", cfg)
    assert s.get("dihedral") in DIHEDRAL_OPS and "dihedral_skip" not in s
    view = dict(rec)
    assert not mentions_laterality(entry, rec, s, view, "metadata")
    for meta in ({"stain": "contrast through the right antecubital vein"},
                 {"per_class_overrides": {"liver": {"body_part": "left lobe of the liver"}}}):
        lat = json.loads(json.dumps(entry))
        lat["metadata"].update(meta)
        assert mentions_laterality(lat, rec, s, view, "metadata"), meta
        s2 = render(lat, rec, "metadata", random.Random(7), tmp_path / "lat", cfg)
        assert "dihedral" not in s2 and s2["dihedral_skip"] == "laterality", meta


def test_probability_eligibility_and_determinism(tmp_path):
    cfg = ViewConfig(dihedral_prob=0.3)
    entry = _entry()
    ops = Counter()
    n = 4000
    for i in range(n):
        rec = {"dataset_id": "toy_ct", "relpath": f"r{i}.png", "labels": ["liver"]}
        rng = random.Random(i)
        before = rng.getstate()
        op = dihedral_choice(entry, rec, "detection", rng, cfg)
        assert rng.getstate() == before                              # the sample generator is not advanced
        assert op == dihedral_choice(entry, rec, "detection", random.Random(i), cfg)
        ops[op] += 1
    frac = 1 - ops[None] / n
    assert abs(frac - 0.3) < 0.03 and set(ops) - {None} == set(DIHEDRAL_OPS)
    assert max(ops[o] for o in DIHEDRAL_OPS) < 1.6 * min(ops[o] for o in DIHEDRAL_OPS)
    rec = {"dataset_id": "x", "relpath": "a.png", "labels": ["liver"]}
    for mod in ("endoscopy", "x-ray", "ultrasound"):
        assert all(dihedral_choice(_entry(modality=mod), rec, "detection", random.Random(i), ViewConfig(dihedral_prob=1.0))
                   is None for i in range(50))
    assert sample_modality(_entry(modality="MRI"), rec) == "mri"
    for eid in ORIENTATION_DEPENDENT:
        assert dihedral_choice(_entry(eid=eid), rec, "detection", random.Random(0), ViewConfig(dihedral_prob=1.0)) is None
    assert dihedral_choice({**_entry(), "dihedral_augment": False}, rec, "detection", random.Random(0),
                           ViewConfig(dihedral_prob=1.0)) is None


def test_untransformed_samples_render_exactly_as_without_augmentation(tmp_path):
    entry = _entry()
    cfg_aug, cfg_off = ViewConfig(dihedral_prob=0.3, size_line_prob=0.5), ViewConfig(size_line_prob=0.5)
    same = transformed = 0
    for i in range(24):
        rec = _rec(tmp_path, name=f"r{i}")
        a = render(entry, rec, "detection", random.Random(i), tmp_path / "a", cfg_aug, {"target": "liver"})
        b = render(entry, rec, "detection", random.Random(i), tmp_path / "b", cfg_off, {"target": "liver"})
        if "dihedral" in a:
            transformed += 1
            continue
        same += 1
        assert {k: v for k, v in a.items() if k != "images"} == {k: v for k, v in b.items() if k != "images"}
        assert np.array_equal(np.asarray(Image.open(a["images"][0])), np.asarray(Image.open(b["images"][0])))
    assert same and transformed


def test_mix_config_passes_view_settings_and_defaults_reproduce(tmp_path):
    """MixConfig.view_config(): pad / pre-resize / size-line / dihedral probabilities reach the renders; with no
    setting in the config file every ViewConfig default is kept (older configs render as before)."""
    from data_engine.build_shards import MixConfig
    assert MixConfig().view_config() == ViewConfig()
    p = tmp_path / "mix.yaml"
    p.write_text("pad_prob: 0.1\npre_resize_prob: 0.1\nsize_line_prob: 0.5\ndihedral_prob: 0.3\n")
    v = MixConfig.load(p).view_config()
    assert (v.pad_prob, v.pre_resize_prob, v.size_line_prob, v.dihedral_prob) == (0.1, 0.1, 0.5, 0.3)
    assert (v.jpeg_prob, v.max_side) == (ViewConfig().jpeg_prob, ViewConfig().max_side)
