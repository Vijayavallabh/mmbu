"""Multi-scale storage of X-ray / CT / MRI training renders (2026-11-27; ViewConfig.multiscale_prob, off by default):
the default renders exactly as before, and so does every sample the option does not select (or whose source is smaller
than multiscale_min_source); boxes and masks scale exactly with the stored image; the per-sample selection is
deterministic, never advances the sample generator and is independent of the dihedral decision."""
import random
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from data_engine.build_shards import MixConfig
from data_engine.harness_view import ViewConfig, dihedral_box, storage_resize
from data_engine.render import _stored_mask, dihedral_choice, multiscale_choice, render
from eval.harness_replica.parsers import parse_boxes
from tests.test_dihedral_augment import PLAIN, _answer, _entry, _rec

TASKS = [("grounded_box", {"target": "liver"}), ("grounded_mask", {"target": "liver"}),
         ("detection", {"target": "liver"}), ("metadata", {})]


def _rec_big(tmp_path, size=(800, 600), name="big", labels=("liver", "spleen")):
    rng = np.random.default_rng(1)
    a = (rng.random((size[1], size[0])) * 200 + 20).astype(np.uint8)
    img = tmp_path / f"{name}.png"
    Image.fromarray(a).save(img)
    mask = np.zeros(size[::-1], np.uint8)
    mask[60:180, 80:320] = 1                                     # [x, y, w, h] = [80, 60, 240, 120]
    mask[300:540, 500:660] = 2                                   # [500, 300, 160, 240]
    Image.fromarray(mask).save(tmp_path / f"{name}_mask.png")
    return {"dataset_id": "toy_ct", "image": str(img), "relpath": f"{name}.png", "group": name, "official_split": "train",
            "split": "train", "labels": list(labels), "boxes": [[80, 60, 240, 120], [500, 300, 160, 240]],
            "box_labels": list(labels), "mask": str(tmp_path / f"{name}_mask.png"),
            "mask_values": {"1": labels[0], "2": labels[1]}, "mask_labels": sorted(labels), "count": 2,
            "size": list(size), "segments": None}


def _flat(s: dict) -> dict:
    """The sample with its image path replaced by the image bytes (renders into different folders compare equal)."""
    return {**{k: v for k, v in s.items() if k != "images"}, "image_bytes": [Path(p).read_bytes() for p in s["images"]]}


def _render_all(entry, rec, cfg, out, seeds=range(12)):
    return [_flat(render(entry, rec, kind, random.Random(seed), out / f"{kind}_{seed}", cfg, spec))
            for seed in seeds for kind, spec in TASKS]


def test_default_off_and_non_applicable_samples_render_exactly_as_before(tmp_path):
    big, small = _rec_big(tmp_path), _rec(tmp_path, name="small")            # 800 px and 400 px sources
    ct = _entry()
    base_big = _render_all(ct, big, ViewConfig(), tmp_path / "a")
    assert all("multiscale" not in s and "multiscale" not in s["view_steps"] for s in base_big)
    # off by default; on but no eligible modality; on but the source is below multiscale_min_source
    assert _render_all(ct, big, ViewConfig(multiscale_prob=0.0), tmp_path / "b") == base_big
    assert _render_all(ct, big, ViewConfig(multiscale_prob=1.0, multiscale_modalities=("x-ray",)), tmp_path / "c") == base_big
    assert _render_all(ct, small, ViewConfig(multiscale_prob=1.0), tmp_path / "d") == \
        _render_all(ct, small, ViewConfig(), tmp_path / "e")
    # at p = 0.5: every sample it does not select is identical to the default render
    half = _render_all(ct, big, ViewConfig(multiscale_prob=0.5), tmp_path / "f")
    picked = [s for s in half if "multiscale" in s]
    assert 0 < len(picked) < len(half)
    assert [s for s in half if "multiscale" not in s] == [b for s, b in zip(half, base_big) if "multiscale" not in s]
    assert all(s["sample_id"] == b["sample_id"] for s, b in zip(half, base_big))   # same draws before the sample key


def test_box_and_mask_scaling_is_exact(tmp_path):
    cfg = ViewConfig(**PLAIN)
    img = Image.new("L", (1000, 700))
    out, boxes = storage_resize(img, [(100.0, 70.0, 300.0, 140.0)], cfg, random.Random(0), max_side=333)
    nw, nh = out.size
    assert (nw, nh) == (333, round(700 * 333 / 1000))
    sx, sy = nw / 1000, nh / 700                                # the exact stored/source factors per axis
    assert boxes == [(100.0 * sx, 70.0 * sy, 300.0 * sx, 140.0 * sy)]
    # the max_side override makes the same generator draw as the default path
    r1, r2 = random.Random(5), random.Random(5)
    storage_resize(img, [], cfg, r1)
    storage_resize(img, [], cfg, r2, max_side=300)
    assert r1.getstate() == r2.getstate()
    rec = _rec_big(tmp_path)
    raw = np.asarray(Image.open(rec["mask"])) == 1
    want = np.asarray(Image.fromarray(raw.astype(np.uint8) * 255).resize((400, 300), Image.NEAREST)) > 127
    got = _stored_mask(rec, {"liver"}, (800, 600), (400, 300), None)
    assert got.shape == (300, 400) and np.array_equal(got, want)
    # through the renderer: stored at 400 px (factor 0.5), detection answer in the stored frame
    forced = ViewConfig(**PLAIN, multiscale_prob=1.0, multiscale_px=(400, 400))
    s = render(_entry(), rec, "detection", random.Random(3), tmp_path / "det", forced, {"target": "liver"})
    assert s["multiscale"] == 400 and s["view_steps"]["multiscale"] == 400 and s["stored_size"] == [400, 300]
    assert Image.open(s["images"][0]).size == (400, 300)
    assert [[round(v) for v in b] for b in parse_boxes(_answer(s))] == [[40, 30, 120, 60]]
    m = render(_entry(), rec, "grounded_mask", random.Random(4), tmp_path / "msk", forced, {"target": "spleen"})
    assert m["stored_size"] == [400, 300] and m["multiscale"] == 400


@pytest.mark.parametrize("seed", range(6))
def test_multiscale_composes_with_the_dihedral_transform(tmp_path, seed):
    rec = _rec_big(tmp_path)
    cfg = ViewConfig(**PLAIN, multiscale_prob=1.0, multiscale_px=(400, 400), dihedral_prob=1.0)
    s = render(_entry(), rec, "detection", random.Random(seed), tmp_path / "out", cfg, {"target": "liver"})
    op = s.get("dihedral")
    assert op is not None and s["multiscale"] == 400
    want = [int(round(v)) for v in dihedral_box((40, 30, 120, 60), op, 400, 300)]
    assert [[round(v) for v in b] for b in parse_boxes(_answer(s))] == [want]
    assert sorted(s["stored_size"]) == [300, 400]


def test_selection_is_deterministic_rng_neutral_and_independent_of_the_dihedral_one():
    entry, xr = _entry(), _entry(modality="x-ray", eid="toy_xr")
    rec = {"dataset_id": "toy_ct", "relpath": "a.png", "labels": ["liver"]}
    cfg = ViewConfig(multiscale_prob=0.3, dihedral_prob=0.3)
    sides, both, ms_n, dh_n = [], 0, 0, 0
    for seed in range(4000):
        rng = random.Random(seed)
        st = rng.getstate()
        a = multiscale_choice(entry, {**rec, "relpath": f"{seed}.png"}, "detection", rng, cfg)
        assert rng.getstate() == st                                            # the sample generator is not advanced
        assert multiscale_choice(entry, {**rec, "relpath": f"{seed}.png"}, "detection", random.Random(seed), cfg) == a
        d = dihedral_choice(entry, {**rec, "relpath": f"{seed}.png"}, "detection", random.Random(seed), cfg)
        ms_n += a is not None
        dh_n += d is not None
        both += a is not None and d is not None
        if a is not None:
            sides.append(a)
    assert abs(ms_n / 4000 - 0.3) < 0.03 and abs(both / 4000 - (ms_n / 4000) * (dh_n / 4000)) < 0.02
    assert min(sides) >= 224 and max(sides) <= 480 and min(sides) < 240 and max(sides) > 464
    assert multiscale_choice(xr, rec, "detection", random.Random(1), ViewConfig(multiscale_prob=1.0)) is not None
    assert multiscale_choice(_entry(modality="pet"), rec, "detection", random.Random(1),
                             ViewConfig(multiscale_prob=1.0)) is None                  # PET is not a multi-scale modality
    assert multiscale_choice(entry, rec, "detection", random.Random(1), ViewConfig()) is None


def test_mixconfig_passes_multiscale_prob_to_the_view():
    assert MixConfig().view_config().multiscale_prob == 0.0
    assert MixConfig(multiscale_prob=0.3).view_config().multiscale_prob == 0.3


def test_a_sample_the_smaller_size_cannot_render_falls_back_to_the_standard_storage(tmp_path):
    rec = _rec_big(tmp_path, size=(1000, 800), name="tiny")
    rec["boxes"] = [[500.0, 400.0, 3.0, 30.0], [100, 100, 200, 200]]   # 3 px wide: 1.5 px at 512, 0.67 px at 224
    forced = ViewConfig(multiscale_prob=1.0, multiscale_px=(224, 224))
    for seed in range(4):
        s = render(_entry(), rec, "grounded_box", random.Random(seed), tmp_path / f"a{seed}", forced, {"target": "liver"})
        b = render(_entry(), rec, "grounded_box", random.Random(seed), tmp_path / f"b{seed}", ViewConfig(),
                   {"target": "liver"})
        assert s.pop("multiscale_skip") == "render_error" and "multiscale" not in s
        assert _flat(s) == _flat(b)                                             # exactly the standard render
    with pytest.raises(ValueError):                  # a box under 1 px even at 512 px fails as without the option
        render(_entry(), {**rec, "boxes": [[500.0, 400.0, 1.6, 30.0], [100, 100, 200, 200]]}, "grounded_box",
               random.Random(0), tmp_path / "d", forced, {"target": "liver"})
    ok = render(_entry(), rec, "grounded_box", random.Random(0), tmp_path / "c", forced, {"target": "spleen"})
    assert ok["multiscale"] == 224 and "multiscale_skip" not in ok             # the other class renders at 224 px


def test_a_target_box_under_one_pixel_keeps_the_standard_storage_for_detection(tmp_path):
    rec = _rec_big(tmp_path, size=(1000, 800), name="thin")
    rec["boxes"] = [[500.0, 400.0, 40.0, 2.4], [100, 100, 200, 200]]   # 1.2 px high at 512 px, 0.54 px at 224 px
    forced = ViewConfig(multiscale_prob=1.0, multiscale_px=(224, 224))
    for seed in range(4):
        s = render(_entry(), rec, "detection", random.Random(seed), tmp_path / f"a{seed}", forced, {"target": "liver"})
        b = render(_entry(), rec, "detection", random.Random(seed), tmp_path / f"b{seed}", ViewConfig(), {"target": "liver"})
        assert s.pop("multiscale_skip") == "render_error" and "multiscale" not in s and _flat(s) == _flat(b)
        assert all(w >= 1 and h >= 1 for _, _, w, h in parse_boxes(_answer(b)))
    ok = render(_entry(), rec, "detection", random.Random(0), tmp_path / "c", forced, {"target": "spleen"})
    assert ok["multiscale"] == 224 and all(w >= 1 and h >= 1 for _, _, w, h in parse_boxes(_answer(ok)))
