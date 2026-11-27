"""AnnoCerv adapter (data_engine/adapters/custom/annocerv.py) on a synthetic release: image-type records, stroke masks from
the colour map (anti-aliased edges, unmapped blends, specks), boxes only for strokes of a minimum size, the listed
annotation swaps, byte-identical copies (merged case groups, one record when the copies agree, none when the feature
copies disagree), layout guards, and the two registry entries."""
import copy
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, iter_dataset
from data_engine.adapters.custom import annocerv as m
from data_engine.registry.ledger import DATASETS

FEAT = yaml.safe_load((DATASETS / "annocerv_features.yaml").read_text())
TYPE = yaml.safe_load((DATASETS / "annocerv_image_type.yaml").read_text())
ROOT = FEAT["adapter_args"]["root"]
BLUE, PURPLE, VIOLET, RED, BROWN = (0, 0, 255), (255, 0, 255), (204, 0, 255), (255, 0, 0), (97, 7, 35)


def _jpg(path: Path, seed: int, size=(80, 60)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    a = np.random.default_rng(seed).integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(a).save(path, quality=90)


def _png(path: Path, strokes=(), size=(80, 60)) -> None:
    """strokes: (rgb, alpha, (x0, y0, x1, y1)) rectangles painted in order on a transparent canvas."""
    a = np.zeros((size[1], size[0], 4), np.uint8)
    for rgb, alpha, (x0, y0, x1, y1) in strokes:
        a[y0:y1, x0:x1, :3] = rgb
        a[y0:y1, x0:x1, 3] = alpha
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a, "RGBA").save(path)


RING = [(BLUE, 255, (10, 10, 50, 13)), (BLUE, 255, (10, 37, 50, 40)), (BLUE, 255, (10, 10, 13, 40)),
        (BLUE, 255, (47, 10, 50, 40))]                                  # a closed blue outline, 40 x 30 px
AREA = [(PURPLE, 255, (55, 5, 75, 9)), (PURPLE, 100, (55, 9, 75, 11))]  # a 20 x 4 purple stroke + a soft edge below alpha_min


def make_raw(tmp: Path) -> Path:
    raw = tmp / "raw"
    d = raw / ROOT
    c1, c2, c3, c4, c5 = (d / f"Case {n}" for n in range(1, 6))
    _jpg(c1 / "C1Aceto (1).jpg", 1)
    _png(c1 / "C1Aceto (1).png", RING + AREA + [((128, 0, 255), 255, (60, 40, 70, 50)),    # a blend: unmapped
                                               (RED, 255, (2, 55, 4, 57))])               # a 4-px speck: erased
    _jpg(c1 / "C1Aceto (2).jpg", 2)
    _png(c1 / "C1Aceto (2).png")                                        # fully transparent: no notable feature
    _jpg(c1 / "C1Iod (1).jpg", 3)
    (c2 / "C2Aceto (1).jpg").parent.mkdir(parents=True)
    (c2 / "C2Aceto (1).jpg").write_bytes((c1 / "C1Aceto (1).jpg").read_bytes())             # copy of Case 1 Aceto (1)
    _png(c2 / "C2Aceto (1).png", RING + [(VIOLET, 255, (55, 20, 75, 24))])                  # redrawn, same classes
    _jpg(c2 / "C2Green (1).jpg", 4)
    _jpg(c3 / "C3Aceto (1).jpg", 5, size=(80, 60))
    _jpg(c3 / "C3Aceto (4).jpg", 6, size=(120, 90))
    _png(c3 / "C3Aceto (1).png", [(RED, 255, (20, 20, 30, 70))], size=(120, 90))   # belongs to (4)
    _png(c3 / "C3Aceto (4).png", [(BROWN, 255, (5, 5, 20, 20))], size=(80, 60))    # belongs to (1)
    _jpg(c4 / "C4Aceto (1).jpg", 7)
    _png(c4 / "C4Aceto (1).png", RING)
    (c5 / "C5Aceto (1).jpg").parent.mkdir(parents=True)
    (c5 / "C5Aceto (1).jpg").write_bytes((c4 / "C4Aceto (1).jpg").read_bytes())             # copy of Case 4 Aceto (1)
    _png(c5 / "C5Aceto (1).png", RING + [(RED, 255, (60, 30, 70, 40))])                     # an extra class: conflict
    _jpg(c5 / "C5Iod (1).jpg", 8)
    (d / "swede_scores.csv").write_text("0\n2\n4\n2\n2\n")
    return raw


SWAPS = {"Case 3/C3Aceto (1).jpg": "Case 3/C3Aceto (4).png", "Case 3/C3Aceto (4).jpg": "Case 3/C3Aceto (1).png"}


def _entry(base: dict, **args) -> dict:
    e = copy.deepcopy(base)
    e["adapter_args"].pop("expected_files", None)
    if e["adapter_args"]["mode"] == "features":
        e["adapter_args"]["annotation_swaps"] = dict(SWAPS)
    e["adapter_args"].update(args)
    return e


def _run(raw: Path, entry: dict):
    st = Counter()
    recs = list(iter_dataset(entry, raw, raw.parent / "work", st, source="raw"))
    return {r["relpath"].split("dataset/")[1]: r for r in recs}, st


def test_image_type_records_and_merged_groups(tmp_path):
    raw = make_raw(tmp_path)
    by, st = _run(raw, _entry(TYPE))
    assert sorted(by) == ["Case 1/C1Aceto (1).jpg", "Case 1/C1Aceto (2).jpg", "Case 1/C1Iod (1).jpg",
                          "Case 2/C2Green (1).jpg", "Case 3/C3Aceto (1).jpg", "Case 3/C3Aceto (4).jpg",
                          "Case 4/C4Aceto (1).jpg", "Case 5/C5Iod (1).jpg"]      # the two later copies are skipped
    assert by["Case 1/C1Iod (1).jpg"]["labels"] == ["Iod"] and by["Case 2/C2Green (1).jpg"]["labels"] == ["Green"]
    assert by["Case 3/C3Aceto (4).jpg"]["labels"] == ["Aceto"] and by["Case 3/C3Aceto (4).jpg"]["size"] == [120, 90]
    assert {by[k]["group"] for k in by if k.startswith(("Case 1", "Case 2"))} == {"Case 1+Case 2"}
    assert by["Case 5/C5Iod (1).jpg"]["group"] == by["Case 4/C4Aceto (1).jpg"]["group"] == "Case 4+Case 5"
    assert by["Case 3/C3Aceto (1).jpg"]["group"] == "Case 3" and {r["official_split"] for r in by.values()} == {"train"}
    assert st["skip:duplicate_image"] == 2 and (st["groups"], st["merged_groups"]) == (3, 2)
    _run(raw, _entry(TYPE, expected_files={"Aceto": 7, "Iod": 2, "Green": 1}))
    with pytest.raises(AdapterError, match="expected_files"):
        _run(raw, _entry(TYPE, expected_files={"Aceto": 6, "Iod": 2, "Green": 1}))


def test_feature_strokes_boxes_and_duplicates(tmp_path):
    raw = make_raw(tmp_path)
    by, st = _run(raw, _entry(FEAT, box_min_side_frac=0.1))
    assert sorted(by) == ["Case 1/C1Aceto (1).jpg", "Case 3/C3Aceto (1).jpg", "Case 3/C3Aceto (4).jpg"]
    r = by["Case 1/C1Aceto (1).jpg"]
    assert r["labels"] == r["mask_labels"] == ["Aceto-white areas", "Squamous-cylindrical junction"]
    assert r["mask_values"] == {"1": "Squamous-cylindrical junction", "2": "Aceto-white areas"}
    lm = np.asarray(Image.open(r["mask"]))
    assert (lm == 1).sum() == 2 * 40 * 3 + 2 * 24 * 3 and (lm == 2).sum() == 20 * 4     # the soft edge is not a stroke
    assert lm[45, 65] == 0 and lm[56, 3] == 0                          # the blend is unmapped, the red speck erased
    assert r["boxes"] == [[10.0, 10.0, 40.0, 30.0]]                    # 8 px minimum side: the 4-px purple stroke has none
    assert r["box_labels"] == ["Squamous-cylindrical junction"] and r["detection_ok"] is False
    assert st["unmapped_px"] == 100 and st["erased_components"] >= 1 and st["skip:no_feature"] == 1   # C1Aceto (2)
    assert st["skip:duplicate_image"] == 1 and st["skip:duplicate_conflict"] == 2      # Case 2 copy; Case 4 vs 5
    assert r["group"] == "Case 1+Case 2" and "Case 4/C4Aceto (1).jpg" not in by
    assert {k: v for k, v in st.items() if k.startswith("images_with:")} == {
        "images_with:Aceto-white areas": 1, "images_with:Squamous-cylindrical junction": 1,
        "images_with:Mosaics": 1, "images_with:Atypical vessels and punctations": 1}


def test_box_rule_drops_small_strokes(tmp_path):
    raw = make_raw(tmp_path)
    by, _ = _run(raw, _entry(FEAT, box_min_side_frac=0.06))         # 4.8 px at 80 px: the 4-px purple stroke gets no box
    r = by["Case 1/C1Aceto (1).jpg"]
    assert r["boxes"] == [[10.0, 10.0, 40.0, 30.0]] and r["box_labels"] == ["Squamous-cylindrical junction"]
    by, _ = _run(raw, _entry(FEAT, box_min_side_frac=0.04))         # 3.2 px: it does
    r = by["Case 1/C1Aceto (1).jpg"]
    assert r["box_labels"] == ["Squamous-cylindrical junction", "Aceto-white areas"]
    assert r["boxes"][1] == [55.0, 5.0, 20.0, 4.0]


def test_listed_swaps_are_applied_and_unlisted_mismatches_raise(tmp_path):
    raw = make_raw(tmp_path)
    by, st = _run(raw, _entry(FEAT))
    assert by["Case 3/C3Aceto (1).jpg"]["labels"] == ["Mosaics"] and by["Case 3/C3Aceto (1).jpg"]["size"] == [80, 60]
    assert by["Case 3/C3Aceto (4).jpg"]["labels"] == ["Atypical vessels and punctations"]
    assert by["Case 3/C3Aceto (4).jpg"]["annotation"] == "Case 3/C3Aceto (1).png" and st["annotation_swapped"] == 2
    with pytest.raises(AdapterError, match="annotation_swaps"):
        _run(raw, _entry(FEAT, annotation_swaps={}))


@pytest.mark.parametrize("swaps", [{"Case 3/C3Aceto (1).jpg": "Case 3/C3Aceto (4).png"},           # not closed
                                   {"Case 3/C3Aceto (1).jpg": "Case 1/C1Aceto (1).png",
                                    "Case 1/C1Aceto (1).jpg": "Case 3/C3Aceto (1).png"},           # across cases
                                   {"Case 9/C9Aceto (1).jpg": "Case 9/C9Aceto (2).png",
                                    "Case 9/C9Aceto (2).jpg": "Case 9/C9Aceto (1).png"}])          # not on disk
def test_bad_swap_lists_raise(tmp_path, swaps):
    raw = make_raw(tmp_path)
    with pytest.raises(AdapterError):
        _run(raw, _entry(FEAT, annotation_swaps=swaps))


@pytest.mark.parametrize("damage", ["extra_top", "wrong_case_number", "aceto_without_png", "png_for_iod", "bad_type",
                                    "subfolder", "part_file"])
def test_layout_drift_raises(tmp_path, damage):
    raw = make_raw(tmp_path)
    d = raw / ROOT
    c1 = d / "Case 1"
    if damage == "extra_top":
        (d / "notes.txt").write_text("x")
    elif damage == "wrong_case_number":
        _jpg(c1 / "C7Aceto (3).jpg", 9)
    elif damage == "aceto_without_png":
        _jpg(c1 / "C1Aceto (3).jpg", 9)
    elif damage == "png_for_iod":
        _png(c1 / "C1Iod (1).png")
    elif damage == "bad_type":
        _jpg(c1 / "C1Lugol (1).jpg", 9)
    elif damage == "subfolder":
        (c1 / "extra").mkdir()
    else:
        (c1 / "C1Iod (1).jpg").rename(c1 / "C1Iod (1).jpg.part")
    for base in (TYPE, FEAT):
        with pytest.raises(AdapterError):
            _run(raw, _entry(base))


def test_stroke_map_unit(tmp_path):
    p = tmp_path / "a.png"
    _png(p, [(BLUE, 255, (0, 0, 10, 10)), ((20, 10, 240), 255, (10, 0, 20, 10)), (PURPLE, 127, (0, 10, 10, 20)),
             ((128, 0, 255), 200, (10, 10, 20, 20))], size=(20, 20))
    names, cols = m._colours(FEAT["adapter_args"]["colour_map"])
    lm, unmapped, erased = m.stroke_map(p, cols, 60, 128, 4)
    assert names[0] == "Squamous-cylindrical junction" and (lm[:10, :20] == 1).all()   # (20, 10, 240) is near blue
    assert (lm[10:, :10] == 0).all() and (lm[10:, 10:] == 0).all() and unmapped == 100 and erased == 0


def test_merge_cases_unit():
    got = m.merge_cases([[1, 23], [23, 40], [16, 26]], {1, 16, 23, 26, 40, 99})
    assert got == {1: "Case 1+Case 23+Case 40", 23: "Case 1+Case 23+Case 40", 40: "Case 1+Case 23+Case 40",
                   16: "Case 16+Case 26", 26: "Case 16+Case 26", 99: "Case 99"}


def test_no_usable_split_reads_nothing(tmp_path):
    e = _entry(TYPE)
    e["split"]["use"] = ["val"]
    by, st = _run(tmp_path / "missing_raw", e)
    assert not by and st["skipped_split:train"] == 1


def test_registry_entries():
    fa, ta = FEAT["adapter_args"], TYPE["adapter_args"]
    for e in (FEAT, TYPE):
        assert e["adapter"] == "custom" and e["source"]["download_group"] == "annocerv" and e["split"]["use"] == ["train"]
        assert e["adapter_args"]["status"].startswith("WRITTEN 2026-11-27")
    assert fa["root"] == ta["root"] and fa["expected_files"] == ta["expected_files"] == {"Aceto": 297, "Iod": 211,
                                                                                        "Green": 24}
    assert list(fa["colour_map"]) == [lab["native"] for lab in FEAT["labels"]]       # class order = label-map values
    assert {lab["native"] for lab in TYPE["labels"]} == set(ta["label_values"].values()) == {"Aceto", "Iod", "Green"}
    assert {t["type"] for t in FEAT["tasks"]} == {"grounded_mask", "grounded_box"}      # no detection task
    assert (fa["colour_tol"], fa["alpha_min"], fa["min_area"], fa["box_min_side_frac"]) == (60, 128, 64, 0.01)
    swaps = m._swaps(fa)
    assert sorted(swaps) == ["Case 3/C3Aceto (1).jpg", "Case 3/C3Aceto (4).jpg", "Case 53/C53Aceto (1).jpg",
                             "Case 53/C53Aceto (4).jpg"]
    shades = [tuple(c) for cs in fa["colour_map"].values() for c in cs]
    assert len(shades) == len(set(shades))
    near = min(max(abs(a - b) for a, b in zip(s, t)) for i, s in enumerate(shades) for t in shades[i + 1:]
               if [n for n, cs in fa["colour_map"].items() if list(s) in cs] != [n for n, cs in fa["colour_map"].items()
                                                                                if list(t) in cs])
    assert near > 2 * fa["colour_tol"] - 30                         # shades of different classes stay well apart
    merges = [[1, 23], [16, 26], [21, 28], [55, 87], [98, 100]]   # adapter_args.duplicates
    groups = m.merge_cases(merges, set(range(1, 101)))
    ctx = Context(FEAT, Path("."), Path("."), fa)
    held = sorted({g for g in groups.values() if ctx.assign(g) == "holdout"})
    assert held == ["Case 13", "Case 17", "Case 37", "Case 45", "Case 58"] and len(set(groups.values())) == 95
