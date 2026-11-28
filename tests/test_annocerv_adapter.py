"""AnnoCerv adapter (data_engine/adapters/custom/annocerv.py) on a synthetic release: image-type records, stroke masks from
the colour map (anti-aliased edges, unmapped blends, specks), boxes only around closed outlines of the outline classes
(as drawn, pen tails cut off; never the red class or the mosaic symbols), the listed annotation swaps, byte-identical
copies (merged case groups, one record when the copies agree, none when the feature copies disagree), layout guards, and
the two registry entries."""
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
    assert r["boxes"] == [[10.0, 10.0, 40.0, 30.0]]                    # the closed blue outline; the purple stroke is open
    assert r["box_labels"] == ["Squamous-cylindrical junction"] and r["detection_ok"] is False
    assert st["unmapped_px"] == 100 and st["erased_components"] >= 1 and st["skip:no_feature"] == 1   # C1Aceto (2)
    assert st["skip:duplicate_image"] == 1 and st["skip:duplicate_conflict"] == 2      # Case 2 copy; Case 4 vs 5
    assert r["group"] == "Case 1+Case 2" and "Case 4/C4Aceto (1).jpg" not in by
    assert {k: v for k, v in st.items() if k.startswith("images_with:")} == {
        "images_with:Aceto-white areas": 1, "images_with:Squamous-cylindrical junction": 1,
        "images_with:Mosaics": 1, "images_with:Atypical vessels and punctations": 1}


def _outline(rgb, x0, y0, x1, y1, t=3, gap=None, sides=("top", "bottom", "left", "right")):
    """A rectangle outline of thickness t (only the listed sides); gap = (gx0, gx1) cut out of the top side."""
    rect = {"top": (x0, y0, x1, y0 + t), "bottom": (x0, y1 - t, x1, y1), "left": (x0, y0, x0 + t, y1),
            "right": (x1 - t, y0, x1, y1)}
    out = [(rgb, 255, rect[s]) for s in sides]
    if gap:
        out.append(((0, 0, 0), 0, (gap[0], y0, gap[1], y0 + t)))            # transparent: a pen lift
    return out


BLACK = (0, 0, 0)
SHAPES = (_outline(BLUE, 10, 10, 50, 40)                                   # junction, closed
          + _outline(PURPLE, 60, 10, 90, 30)                               # aceto-white, closed
          + _outline(PURPLE, 60, 40, 90, 60, sides=("top", "bottom", "left"))    # aceto-white, open (a 'C')
          + _outline(PURPLE, 100, 10, 130, 30, gap=(114, 116))             # aceto-white, closed but for a 2-px pen lift
          + [(BROWN, 255, (5, 65, 25, 67)), (BROWN, 255, (5, 71, 25, 73)),     # mosaic '#': its centre square is
             (BROWN, 255, (10, 60, 12, 80)), (BROWN, 255, (16, 60, 18, 80))]   # enclosed, but never boxed
          + _outline(RED, 95, 60, 115, 80, t=2)                            # a closed red loop: never boxed
          + [((255, 240, 0), 255, (35, 55, 50, 70)), ((0, 0, 0), 0, (42, 62, 43, 63))]   # Naboth: a pinhole only
          + _outline(BLACK, 125, 50, 145, 70) + [(BLACK, 255, (134, 35, 137, 50))])   # cuffed gland ring with a pen tail


def test_boxes_only_for_closed_outlines_of_box_classes(tmp_path):
    raw = tmp_path / "raw"
    d = raw / ROOT / "Case 1"
    _jpg(d / "C1Aceto (1).jpg", 1, size=(160, 100))
    _png(d / "C1Aceto (1).png", SHAPES, size=(160, 100))
    by, st = _run(raw, _entry(FEAT, annotation_swaps={}))
    r = by["Case 1/C1Aceto (1).jpg"]
    assert r["labels"] == ["Aceto-white areas", "Atypical vessels and punctations", "Cuffed gland openings", "Mosaics",
                           "Naboth cysts", "Squamous-cylindrical junction"]   # every class keeps its mask
    assert r["box_labels"] == ["Squamous-cylindrical junction", "Aceto-white areas", "Cuffed gland openings"]
    assert r["boxes"][:2] == [[10.0, 10.0, 40.0, 30.0], [60.0, 10.0, 30.0, 20.0]]     # the closed outlines as drawn
    assert r["boxes"][2] == [125.0, 48.0, 20.0, 22.0]     # the ring grown by the stroke width (5 px at the tail's joint),
    #                                                       not the tail, which reaches up to y 35
    assert st["unboxed_class:Mosaics"] == 1 and st["unboxed_class:Atypical vessels and punctations"] == 1
    assert st["unboxed_open_strokes"] == 3                 # the 'C', the pen-lift outline (no gap bridging), the pinhole
    assert st["images_with_box:Aceto-white areas"] == 1 and st["images_with_box:Cuffed gland openings"] == 1
    by, st = _run(raw, _entry(FEAT, annotation_swaps={}, box_min_side_frac=0.15))   # 24 px: the 20-px boxes drop
    assert by["Case 1/C1Aceto (1).jpg"]["boxes"] == [[10.0, 10.0, 40.0, 30.0]] and st["unboxed_small_contours"] == 2
    with pytest.raises(AdapterError, match="box_classes"):
        _run(raw, _entry(FEAT, annotation_swaps={}, box_classes=["Aceto-white areas", "polyps"]))


def test_closed_contours_unit():
    lm = np.zeros((40, 60), np.uint8)
    lm[2:20, 2:6] = lm[2:20, 16:20] = lm[2:6, 2:20] = lm[16:20, 2:20] = 1     # closed 4-px ring: encloses 10 x 10 of 18 x 18
    lm[25:39, 2:20] = 1                                                     # filled block with a 1-px pinhole
    lm[30, 10] = 0
    lm[2:20, 30:32] = lm[2:4, 30:50] = lm[18:20, 30:50] = 1                 # a 'C', open on the right
    boxes, n_open = m.closed_contours(lm, 1, 16, 0.05)
    assert boxes == [(2, 2, 18, 18)] and n_open == 2
    lm[10:12, 20:28] = 1                                                   # a pen tail leaving the ring to the right
    assert m.closed_contours(lm, 1, 16, 0.05) == ([(2, 2, 20, 18)], 2)    # not the component's (2, 2, 26, 18): the
    #   enclosed 10 x 10 grown by the stroke width estimate (6 px: 2 x 2.83 at the ring's inner corners), so 2 px of tail
    lm[2:6, 10:12] = 0                                                     # a 2-px gap through the ring's top side
    assert m.closed_contours(lm, 1, 16, 0.05) == ([], 3)                   # open as drawn: gaps are not bridged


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
    assert fa["closed_min_frac"] == 0.05 and "closed_gap_px" not in fa   # closure as drawn (annocerv.py docstring)
    assert fa["box_classes"] == ["Squamous-cylindrical junction", "Aceto-white areas", "Naboth cysts",
                                 "Cuffed gland openings", "polyp"]       # never the red dots / vessels or the mosaic symbols
    assert not {"Atypical vessels and punctations", "Mosaics"} & set(fa["box_classes"])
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
