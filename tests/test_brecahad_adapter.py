import json
from collections import Counter

import numpy as np
import pytest
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom import brecahad as m

EMPTY = {k: [] for k in m.JSON_KEYS}
NUCLEI_KEYS = {"mitosis": "mitosis", "apoptosis": "apoptosis", "tumor": "tumor", "non_tumor": "non_tumor",
               "non_mitosis": None, "lumen": None, "non_lumen": None}


def _write(path, data):
    path.write_text(json.dumps(data))
    return path


def test_read_points_accepts_exactly_the_seven_keys(tmp_path):
    good = _write(tmp_path / "Case_1-01.json", {**EMPTY, "mitosis": [{"x": 0.5, "y": 0.25}], "lumen": [{"x": 0, "y": 1}]})
    pts = m.read_points(good)
    assert pts["mitosis"] == [(0.5, 0.25)] and pts["lumen"] == [(0.0, 1.0)] and pts["tumor"] == []
    readme_keys = {k: [] for k in ("mitosis", "apoptosis", "tumor", "non_tumor", "tubule", "non_tubule")}
    for bad in (readme_keys,                                            # README.md's documented keys: not the files'
                {**EMPTY, "extra": []},                                 # unknown key
                {k: v for k, v in EMPTY.items() if k != "non_mitosis"},  # missing key
                {**EMPTY, "tumor": {"x": 0.1, "y": 0.1}},               # not a list
                {**EMPTY, "tumor": [{"x": 1.2, "y": 0.1}]},             # outside [0, 1]
                {**EMPTY, "tumor": [{"x": 0.1}]},                       # missing y
                {**EMPTY, "tumor": [{"x": True, "y": 0.1}]},            # bool is not a coordinate
                [EMPTY]):                                               # not an object
        with pytest.raises(AdapterError):
            m.read_points(_write(tmp_path / "bad.json", bad))


def test_crop_origin_and_display_factor():
    assert m.crop_origin(64.0, 64.0, 128, 1360, 1024) == (0, 0)
    assert m.crop_origin(63.4, 500, 128, 1360, 1024) is None              # would start at x = -1
    assert m.crop_origin(1296.0, 960.0, 128, 1360, 1024) == (1232, 896)   # ends exactly at the border
    assert m.crop_origin(1296.6, 500, 128, 1360, 1024) is None
    assert m.crop_origin(100.5, 100.5, 128, 1360, 1024) == (37, 37)       # rounds half up, not to even
    assert m.display_factor(128, 384, 512) == 3
    assert m.display_factor(256, 384, 512) == 2
    assert m.display_factor(128, 448, 512) == 4
    assert m.display_factor(300, 384, 512) == 1                            # x2 would pass the maximum
    assert m.display_factor(128, 128, 128) == 1


def test_check_class_keys():
    natives = {"mitosis", "apoptosis", "tumor", "non_tumor"}
    assert m.check_class_keys(NUCLEI_KEYS, natives) == {k: v for k, v in NUCLEI_KEYS.items() if v}
    with pytest.raises(AdapterError):                                       # every JSON key must be listed
        m.check_class_keys({k: v for k, v in NUCLEI_KEYS.items() if k != "non_lumen"}, natives)
    with pytest.raises(AdapterError):                                       # native outside the entry's labels
        m.check_class_keys({**NUCLEI_KEYS, "lumen": "lumen"}, natives)
    with pytest.raises(AdapterError):                                       # nothing emitted
        m.check_class_keys(dict.fromkeys(m.JSON_KEYS), natives)


def _args(**kw):
    return {"class_keys": NUCLEI_KEYS, "crop_side": 20, "ambiguity_keys": ["mitosis", "apoptosis", "tumor", "non_tumor"],
            "min_other_dist": 5, **kw}


def test_plan_field_border_and_ambiguity():
    w, h = 100, 50
    pts = {**EMPTY,
           "mitosis": [(0.5, 0.5), (0.05, 0.5)],          # (50, 25) kept; (5, 25) crosses the left border
           "apoptosis": [(0.3, 0.5)],                      # (30, 25): tumor point 3 px away -> ambiguous
           "tumor": [(0.33, 0.5), (0.8, 0.5)],             # (33, 25) ambiguous too; (80, 25) kept
           "lumen": [(0.51, 0.5)]}                         # not an ambiguity key: does not touch mitosis 0
    plan, st = m.plan_field("Case_1-01", pts, w, h, _args())
    assert [(c["key"], c["index"], c["x0"], c["y0"]) for c in plan] == [("mitosis", 0, 40, 15), ("tumor", 1, 70, 15)]
    assert st["skip:border:mitosis"] == 1 and st["skip:ambiguous:apoptosis"] == 1 and st["skip:ambiguous:tumor"] == 1
    assert st["points:tumor"] == 2 and "points:lumen" not in st                # lumen is not emitted here


def test_plan_field_cap_and_spacing_are_deterministic():
    w, h = 400, 100
    xs = [30, 35, 100, 105, 200, 300, 370]                                   # two close pairs
    pts = {**EMPTY, "tumor": [(x / w, 0.5) for x in xs], "mitosis": [(0.5, 0.2), (0.6, 0.2)]}
    args = _args(max_per_image={"tumor": 3}, min_spacing=20, ambiguity_keys=[])
    plan, st = m.plan_field("Case_3-02", pts, w, h, args)
    tumor = [c for c in plan if c["key"] == "tumor"]
    assert len(tumor) == 3 and st["skip:cap:tumor"] == len(xs) - 3
    cols = sorted(c["col"] for c in tumor)
    assert all(b - a >= 20 for a, b in zip(cols, cols[1:]))                  # no two chosen crops closer than spacing
    assert [c["index"] for c in tumor] == sorted(c["index"] for c in tumor)  # emitted in point order
    assert len([c for c in plan if c["key"] == "mitosis"]) == 2              # uncapped keys keep every point
    assert m.plan_field("Case_3-02", pts, w, h, args)[0] == plan             # same stem -> same choice
    with pytest.raises(AdapterError):
        m.plan_field("Case_3-02", pts, w, h, _args(max_per_image={"lumen": 3}))     # cap on a key not emitted
    with pytest.raises(AdapterError):
        m.plan_field("Case_3-02", pts, w, h, _args(ambiguity_keys=["tubule"]))       # not a JSON key


def test_white_fraction():
    a = np.full((10, 10, 3), 230, np.uint8)
    a[:, :5] = (230, 150, 230)                                                # pink: one channel below 200
    assert m.white_fraction(Image.fromarray(a), 200) == 0.5
    assert m.white_fraction(Image.fromarray(np.full((4, 4, 3), 255, np.uint8)), 200) == 1.0


def test_iter_records_end_to_end(tmp_path):
    raw = tmp_path / "brecahad"
    (raw / "images").mkdir(parents=True)
    (raw / "groundTruth").mkdir()
    rng = np.random.default_rng(0)
    field = rng.integers(0, 180, (60, 80, 3), dtype=np.uint8)
    field[:, 60:] = 250                                                       # an empty white band on the right
    Image.fromarray(field).save(raw / "images" / "Case_7-02.tif", compression="tiff_lzw")
    _write(raw / "groundTruth" / "Case_7-02.json",
           {**EMPTY, "mitosis": [{"x": 0.25, "y": 0.5}], "tumor": [{"x": 0.5, "y": 0.5}, {"x": 0.01, "y": 0.5}],
            "lumen": [{"x": 0.9, "y": 0.5}]})
    entry = {"id": "brecahad_nuclei", "source": {"download_group": "brecahad"}, "split": {"use": ["train", "val"]},
             "labels": [{"native": n} for n in ("mitosis", "apoptosis", "tumor", "non_tumor")]}
    args = {"mode": "nuclei", "class_keys": NUCLEI_KEYS, "crop_side": 16, "display_min_side": 48,
            "display_max_side": 64, "ambiguity_keys": [], "group_from": r"re:images/(?P<g>Case_\d+)-\d+\.tif#",
            "holdout_namespace": "brecahad", "holdout_frac": 1.0, "max_white_frac": 0.98}
    ctx = Context(entry, raw, tmp_path / "work", args, Counter())
    recs = list(m.iter_records(ctx))
    assert [r["relpath"] for r in recs] == ["images/Case_7-02.tif#mitosis/0", "images/Case_7-02.tif#tumor/0"]
    assert [r["labels"] for r in recs] == [["mitosis"], ["tumor"]]
    for r in recs:
        assert r["group"] == "Case_7" and r["official_split"] == "train" and r["split"] == "holdout"
        assert r["size"] == [48, 48] and r["count"] is None and r["crop"][2] == 16
        with Image.open(r["image"]) as im:
            assert im.size == (48, 48) and im.format == "JPEG"
    assert recs[0]["crop"] == [12, 22, 16] and recs[0]["point"] == [20.0, 30.0]
    assert "nuclei_s16_x3_q95" in recs[0]["image"]
    assert ctx.stats["skip:border:tumor"] == 1 and ctx.stats["crops_written"] == 2

    tub = {**entry, "id": "brecahad_tubule", "labels": [{"native": "lumen"}, {"native": "non_lumen"}]}
    tub_keys = {**dict.fromkeys(m.JSON_KEYS), "lumen": "lumen", "non_lumen": "non_lumen"}
    ctx = Context(tub, raw, tmp_path / "work", {**args, "mode": "tubule", "class_keys": tub_keys}, Counter())
    assert list(m.iter_records(ctx)) == [] and ctx.stats["skip:blank:lumen"] == 1   # all-white crop at col 72
    with pytest.raises(AdapterError):
        list(m.iter_records(Context(entry, raw, tmp_path / "work", {**args, "mode": "cells"}, Counter())))
