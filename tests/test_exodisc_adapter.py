import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, check_record
from data_engine.adapters.custom import exodisc as m
from data_engine.adapters.masks import polygons_to_mask

CATEGORIES = {1: "disc", 2: "dura", 3: "ligament", 4: "lamina", 5: "aspirator", 6: "burr", 7: "retractor", 8: "spatula",
              9: "forceps", 10: "scalpel", 11: "curettes", 12: "electrocautery", 13: "herniation"}
LEGEND = {0: "background", 1: "aspirator", 2: "burr", 3: "retractor", 4: "spatula", 5: "forceps", 6: "scalpel",
          7: "curettes", 8: "electrocautery", 9: "dura", 10: "ligament", 11: "herniation", 12: "disc"}
INSTRUMENTS = ["aspirator", "burr", "retractor", "spatula", "forceps", "scalpel", "curettes", "electrocautery"]
ANATOMY = ["dura", "ligament", "herniation", "disc"]
VALUE = {name: v for v, name in LEGEND.items()}


def rect(x0, y0, x1, y1):
    """Polygon ring of the axis-aligned rectangle with corners (x0, y0) and (x1, y1); its raster covers x0..x1, y0..y1."""
    return [float(v) for v in (x0, y0, x1, y0, x1, y1, x0, y1)]


def extent(ring):
    xs, ys = ring[0::2], ring[1::2]
    return [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]


# ---- pure helpers ------------------------------------------------------------------------------------------------------
def test_read_and_check_legend(tmp_path):
    p = tmp_path / "classes_semantic.txt"
    p.write_text("".join(f"{v}: {n}\n" for v, n in LEGEND.items()))
    assert len(p.read_bytes()) == 156                      # the size of the released file
    legend = m.read_legend(p)
    assert legend == LEGEND
    m.check_legend(legend, {str(k): v for k, v in LEGEND.items()})
    with pytest.raises(AdapterError, match="differs"):
        m.check_legend(legend, {**LEGEND, 12: "lamina"})
    p.write_text("0: background\n1 aspirator\n")
    with pytest.raises(AdapterError, match="malformed"):
        m.read_legend(p)
    p.write_text("0: background\n0: aspirator\n")
    with pytest.raises(AdapterError, match="twice"):
        m.read_legend(p)


def test_check_categories_by_name_and_id():
    cats = [{"id": k, "name": v, "supercategory": ""} for k, v in CATEGORIES.items()]
    assert m.check_categories(cats, {str(k): v for k, v in CATEGORIES.items()}, "x") == CATEGORIES
    swapped = [dict(c, name={"disc": "dura", "dura": "disc"}.get(c["name"], c["name"])) for c in cats]
    with pytest.raises(AdapterError, match="differ"):
        m.check_categories(swapped, CATEGORIES, "x")
    with pytest.raises(AdapterError, match="differ"):
        m.check_categories(cats[:-1], CATEGORIES, "x")
    with pytest.raises(AdapterError, match="twice"):
        m.check_categories(cats + [cats[0]], CATEGORIES, "x")


def test_frame_number_belongs_to_its_procedure():
    assert m.frame_number("op2_0017.png", "op2") == 17
    assert m.frame_number("images/op3_3046.png", "op3") == 3046
    for bad, op in (("op1_0017.png", "op2"), ("op2_0017.jpg", "op2"), ("op2-0017.png", "op2"), ("op21_0001.png", "op2")):
        with pytest.raises(AdapterError):
            m.frame_number(bad, op)


def test_resolve_label_values_and_semantic_values():
    values = {n: (n if n in INSTRUMENTS else None) for n in CATEGORIES.values()}
    assert m.resolve_label_values(values, set(CATEGORIES.values()), set(INSTRUMENTS)) == values
    with pytest.raises(AdapterError, match="without a value"):
        m.resolve_label_values({k: v for k, v in values.items() if k != "lamina"}, set(CATEGORIES.values()),
                               set(INSTRUMENTS))
    with pytest.raises(AdapterError, match="natives"):
        m.resolve_label_values({**values, "dura": "dura"}, set(CATEGORIES.values()), set(INSTRUMENTS))
    assert m.semantic_values({"9": "dura", "10": "ligament", "11": "herniation", "12": "disc"}, set(ANATOMY)) == \
        {"dura": 9, "ligament": 10, "herniation": 11, "disc": 12}
    with pytest.raises(AdapterError, match="every native"):
        m.semantic_values({"9": "dura"}, set(ANATOMY))
    with pytest.raises(AdapterError, match="two values"):
        m.semantic_values({"9": "dura", "13": "dura"}, {"dura"})


def test_polygon_parts_validation():
    ring = rect(1, 2, 5, 6)
    assert m.polygon_parts([ring]) == [ring]
    assert m.polygon_parts([[1, 2, 3, 4, 5, 6]]) == [[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]]
    for bad in (None, [], {"counts": "abc", "size": [4, 4]}, [[1, 2, 3, 4]], [[1, 2, 3, 4, 5]], [[1, 2, 3, 4, 5, float("nan")]],
                [[1, 2, 3, 4, 5, "x"]], [ring, []], ["ring"]):
        assert m.polygon_parts(bad) is None, bad


def test_polygon_iou_matches_full_frame_rasters():
    a, b = [rect(2, 2, 21, 11)], [rect(12, 2, 31, 11)]               # 20 x 10 each, sharing 10 x 10
    assert m.polygon_iou(a, a, 64, 48) == 1.0
    assert m.polygon_iou(a, b, 64, 48) == pytest.approx(100 / 300)
    assert m.polygon_iou(a, [rect(40, 30, 50, 40)], 64, 48) == 0.0
    tri = [[3.5, 2.2, 40.7, 9.9, 11.1, 30.3]]                         # windowed raster = full-frame raster
    full = polygons_to_mask(tri, 64, 48) & polygons_to_mask(b, 64, 48)
    union = polygons_to_mask(tri, 64, 48) | polygons_to_mask(b, 64, 48)
    assert m.polygon_iou(tri, b, 64, 48) == pytest.approx(full.sum() / union.sum())


# ---- frame_fields ------------------------------------------------------------------------------------------------------
CFG = {"min_area": 50, "box_min_area": 50, "box_min_purity": 0.5, "dup_iou": 0.5, "detection_exclude": frozenset(),
       "min_agreement": 0.9, "min_checked_px": 20, "erode_px": 2, "flip_iou": 0.5}


def inst(native, ring, ann_id, category=None, bbox="extent"):
    cat = category or native or "lamina"
    return m.Instance(cat, native, [ring], extent(ring) if bbox == "extent" else bbox, ann_id, VALUE.get(cat))


def semantic(instances, w=64, h=48, override=None):
    """Semantic map painted in annotation-id order (later polygons on top), like masks_semantic; lamina stays 0."""
    sem = np.zeros((h, w), np.uint8)
    for i in sorted(instances, key=lambda t: t.ann_id):
        v = (override or {}).get(i.ann_id, VALUE.get(i.category, 0))
        if v:
            sem[polygons_to_mask(i.parts, w, h)] = v
    return sem


def test_frame_fields_single_polygons_are_detection_ok():
    insts = [inst("aspirator", rect(2, 2, 21, 11), 1), inst(None, rect(30, 2, 59, 31), 2, category="dura"),
             inst("forceps", rect(2, 30, 21, 45), 3)]
    st = Counter()
    f = m.frame_fields(insts, 64, 48, CFG, st, semantic(insts), {"aspirator": 1, "forceps": 5})
    assert f["labels"] == f["mask_labels"] == ["aspirator", "forceps"]
    assert f["box_labels"] == ["aspirator", "forceps"] and f["boxes"] == [[2.0, 2.0, 19.0, 9.0], [2.0, 30.0, 19.0, 15.0]]
    assert [s["label"] for s in f["segments"]] == ["aspirator", "forceps"] and f["segments"][0]["segmentation"] == [rect(2, 2, 21, 11)]
    assert f["detection_ok"] is True and f["count"] is None and f["instances"] == [1, 3]
    assert f["detection_labels"] == ["aspirator", "forceps"]
    assert st["semantic_checked"] == 2 and not any(k.startswith("semantic_conflict") for k in st)


def test_frame_fields_several_polygons_of_a_class_are_not_detection_ok():
    # the two tines of a bipolar electrocautery: two polygons of one class
    insts = [inst("electrocautery", rect(2, 2, 11, 40), 1), inst("electrocautery", rect(14, 2, 23, 40), 2),
             inst("aspirator", rect(40, 2, 60, 20), 3)]
    st = Counter()
    f = m.frame_fields(insts, 64, 48, CFG, st, semantic(insts), {"electrocautery": 8, "aspirator": 1})
    assert f["box_labels"] == ["electrocautery", "electrocautery", "aspirator"] and len(f["segments"]) == 3
    assert f["detection_ok"] is False and st["frames_with_several_polygons:electrocautery"] == 1
    assert f["detection_labels"] == ["aspirator"]                      # the single-polygon class stays complete


def test_frame_fields_detection_exclude():
    insts = [inst("retractor", rect(2, 2, 30, 20), 1), inst("aspirator", rect(40, 2, 60, 20), 2)]
    st = Counter()
    f = m.frame_fields(insts, 64, 48, {**CFG, "detection_exclude": frozenset({"retractor"})}, st, None, None)
    assert f["box_labels"] == ["retractor", "aspirator"] and f["detection_ok"] is False
    assert f["detection_labels"] == ["aspirator"] and st["detection_excluded_class"] == 1
    f = m.frame_fields(insts[1:], 64, 48, {**CFG, "detection_exclude": frozenset({"retractor"})}, Counter(), None, None)
    assert f["detection_ok"] is True and f["detection_labels"] == ["aspirator"]


def test_frame_fields_small_class_dropped_small_polygon_unboxed():
    # burr: one 4 x 4 polygon (16 px < min_area 50) -> dropped. dura: a 10 x 10 window plus a 3 x 3 window -> the class
    # stays (union 109 px), the small polygon keeps its mask but gets no box, so detection is not reliable
    insts = [inst("burr", rect(2, 2, 5, 5), 1), inst("spatula", rect(10, 10, 30, 30), 2)]
    st = Counter()
    f = m.frame_fields(insts, 64, 48, CFG, st, None, None)
    assert f["labels"] == ["spatula"] and f["box_labels"] == ["spatula"] and f["detection_ok"] is True
    assert st["drop_class:small:burr"] == 1
    insts = [inst("dura", rect(2, 2, 11, 11), 1), inst("dura", rect(40, 40, 42, 42), 2)]
    st = Counter()
    f = m.frame_fields(insts, 64, 48, CFG, st, None, None)
    assert f["labels"] == ["dura"] and len(f["segments"]) == 2 and f["boxes"] == [[2.0, 2.0, 9.0, 9.0]]
    assert f["detection_ok"] is False and f["detection_labels"] == [] and st["box_skip:small:dura"] == 1
    assert m.frame_fields([inst("burr", rect(2, 2, 5, 5), 1)], 64, 48, CFG, Counter(), None, None) is None


def test_frame_fields_impure_box_is_skipped():
    # a thin L-shaped instrument whose box is dominated by another instrument of the entry
    l_shape = [2.0, 2.0, 40.0, 2.0, 40.0, 4.0, 4.0, 4.0, 4.0, 40.0, 2.0, 40.0]
    insts = [inst("curettes", l_shape, 1), inst("forceps", rect(8, 8, 38, 38), 2)]
    st = Counter()
    f = m.frame_fields(insts, 64, 48, CFG, st, None, None)
    assert f["box_labels"] == ["forceps"] and st["box_skip:impure:curettes"] == 1
    assert f["labels"] == ["curettes", "forceps"] and f["detection_ok"] is False and f["detection_labels"] == ["forceps"]
    # pixels of another label space never count against purity
    insts = [inst("curettes", l_shape, 1), inst(None, rect(8, 8, 38, 38), 2, category="dura")]
    f = m.frame_fields(insts, 64, 48, CFG, Counter(), None, None)
    assert f["box_labels"] == ["curettes"] and f["detection_ok"] is True


def test_frame_fields_incomplete_class_is_not_detection_ready():
    # a class that lost an invalid polygon (step 1) keeps its valid polygon, mask and box, but its box list may miss an
    # instance, so it is not in detection_labels
    insts = [inst("forceps", rect(2, 2, 30, 20), 1), inst("aspirator", rect(40, 2, 60, 20), 2)]
    f = m.frame_fields(insts, 64, 48, CFG, Counter(), None, None, incomplete=frozenset({"forceps"}))
    assert f["labels"] == ["aspirator", "forceps"] and f["box_labels"] == ["forceps", "aspirator"]
    assert f["detection_labels"] == ["aspirator"] and f["detection_ok"] is False


def test_frame_fields_duplicates_and_label_conflicts():
    # the same region twice under one category: the earlier copy is dropped, the class keeps one polygon
    insts = [inst("forceps", rect(2, 2, 30, 20), 1), inst("aspirator", rect(40, 2, 60, 20), 2),
             inst("forceps", rect(2, 2, 30, 21), 3)]
    st = Counter()
    f = m.frame_fields(insts, 64, 48, CFG, st, semantic(insts), {"forceps": 5, "aspirator": 1})
    assert f["instances"] == [2, 3] and f["box_labels"] == ["aspirator", "forceps"] and f["detection_ok"] is True
    assert st["dedup:forceps"] == 1 and not any(k.startswith("semantic_conflict") for k in st)
    # the same region under two categories, one of them in the entry: the label is ambiguous -> no record
    insts = [inst("scalpel", rect(2, 2, 30, 20), 1), inst("forceps", rect(2, 2, 30, 21), 2),
             inst("aspirator", rect(40, 2, 60, 20), 3)]
    st = Counter()
    assert m.frame_fields(insts, 64, 48, CFG, st, None, None) is None
    assert st["skip:label_conflict"] == 1 and st["label_conflict:forceps|scalpel"] == 1
    # ... while for another label space both copies are foreign and the frame is fine
    foreign = [inst(None, i.parts[0], i.ann_id, category=i.category) for i in insts[:2]] + \
        [inst("dura", rect(40, 2, 60, 20), 3)]
    f = m.frame_fields(foreign, 64, 48, CFG, Counter(), None, None)
    assert f["labels"] == ["dura"]
    # overlaps below dup_iou are ordinary occlusions
    insts = [inst("aspirator", rect(2, 2, 30, 20), 1), inst("forceps", rect(20, 2, 50, 20), 2)]
    assert m.frame_fields(insts, 64, 48, CFG, Counter(), None, None)["labels"] == ["aspirator", "forceps"]


def test_frame_fields_semantic_conflict_and_unchecked():
    insts = [inst("aspirator", rect(2, 2, 21, 21), 1), inst("forceps", rect(30, 2, 49, 21), 2),
             inst("retractor", rect(2, 30, 5, 33), 3)]
    sem = semantic(insts, override={2: VALUE["spatula"]})           # the map calls the forceps polygon a spatula
    st = Counter()
    f = m.frame_fields(insts, 64, 48, {**CFG, "min_area": 10, "box_min_area": 10}, st, sem,
                       {"aspirator": 1, "forceps": 5, "retractor": 3})
    assert f["labels"] == ["aspirator", "retractor"] and st["semantic_conflict:forceps"] == 1
    assert st["drop_class:semantic:forceps"] == 1
    assert st["semantic_unchecked:retractor"] == 1                 # 4 x 4 px: nothing left after a 2-px erosion
    assert st["semantic_agreement_lt_0.99"] == 1 and st["semantic_checked"] == 2


def test_frame_fields_semantic_check_follows_painting_order():
    # an earlier polygon is judged on the pixels it still shows: the later aspirator covers part of the dura
    insts = [inst(None, rect(2, 2, 40, 40), 1, category="dura"), inst("aspirator", rect(10, 10, 20, 20), 2)]
    st = Counter()
    f = m.frame_fields(insts, 64, 48, CFG, st, semantic(insts), {"aspirator": 1})
    assert f["labels"] == ["aspirator"] and st["semantic_checked"] == 1
    anat = [inst("dura", rect(2, 2, 40, 40), 1), inst(None, rect(10, 10, 20, 20), 2, category="aspirator")]
    st = Counter()
    assert m.frame_fields(anat, 64, 48, CFG, st, semantic(anat), {"dura": 9})["labels"] == ["dura"]
    assert st["semantic_checked"] == 1 and not any(k.startswith("semantic_conflict") for k in st)
    # a map showing the earlier dura on top of the later aspirator contradicts the release's painting order
    sem = semantic(insts)
    sem[10:21, 10:21] = VALUE["dura"]
    st = Counter()
    assert m.frame_fields(insts, 64, 48, CFG, st, sem, {"aspirator": 1}) is None
    assert st["semantic_conflict:aspirator"] == 1 and st["drop_class:semantic:aspirator"] == 1


def test_temporal_flips():
    tool = [inst("electrocautery", rect(2, 2, 30, 40), 1), inst(None, rect(40, 20, 60, 45), 2, category="dura")]
    as_forceps = [inst("forceps", rect(3, 2, 31, 40), 7), inst(None, rect(40, 20, 60, 45), 8, category="dura")]
    assert m.temporal_flips(tool, [as_forceps], 64, 48, 0.5) == [("electrocautery", "forceps")]
    assert m.temporal_flips(tool, [as_forceps], 64, 48, None) == [] and m.temporal_flips(tool, [], 64, 48, 0.5) == []
    # a same-category polygon on the region in the neighbour cancels it (the other one is a duplicate there)
    both = as_forceps + [inst("electrocautery", rect(2, 2, 30, 41), 9)]
    assert m.temporal_flips(tool, [both], 64, 48, 0.5) == []
    # the region moved: below flip_iou nothing is compared
    moved = [inst("forceps", rect(20, 2, 48, 40), 7)]
    assert m.temporal_flips(tool, [moved], 64, 48, 0.5) == []
    # only pairs touching the entry's label space count: for the anatomy space both instruments are foreign
    anat = [inst(None, rect(2, 2, 30, 40), 1, category="electrocautery"), inst("dura", rect(40, 20, 60, 45), 2)]
    anat_nb = [inst(None, rect(3, 2, 31, 40), 7, category="forceps"), inst("dura", rect(40, 20, 60, 45), 8)]
    assert m.temporal_flips(anat, [anat_nb], 64, 48, 0.5) == []
    # lamina (foreign everywhere) against an entry class does count: the region's entry label is in doubt
    lam = [inst(None, rect(2, 2, 30, 40), 5, category="lamina")]
    assert m.temporal_flips(tool, [lam], 64, 48, 0.5) == [("electrocautery", "lamina")]
    assert m.temporal_flips(lam, [tool], 64, 48, 0.5) == [("lamina", "electrocautery")]
    st = Counter()
    assert m.frame_fields(tool, 64, 48, CFG, st, None, None, neighbors=[as_forceps]) is None
    assert st["skip:temporal_flip"] == 1 and st["temporal_flip:electrocautery>forceps"] == 1
    assert m.frame_fields(tool, 64, 48, {**CFG, "flip_iou": None}, Counter(), None, None, neighbors=[as_forceps])


# ---- end to end on a synthetic release ---------------------------------------------------------------------------------
W, H = 64, 48
FRAMES = {   # procedure -> {frame number: [(category, ring)]}
    "op1": {1: [("aspirator", rect(2, 2, 21, 11)), ("dura", rect(30, 20, 59, 45)), ("lamina", rect(2, 30, 20, 45))],
            2: [],                                                                       # unannotated
            3: [("lamina", rect(2, 2, 40, 40))],                                         # only an unregistered class
            4: [("electrocautery", rect(2, 2, 11, 40)), ("electrocautery", rect(14, 2, 23, 40)),
                ("forceps", rect(30, 2, 60, 20)), ("herniation", rect(30, 25, 50, 45))],
            5: [("burr", rect(2, 2, 5, 5)), ("disc", rect(20, 20, 40, 40))]},           # burr: 16 px, below min_area
    "op3": {7: [("retractor", rect(0, 0, 63, 10)), ("ligament", rect(10, 20, 40, 40)), ("curettes", rect(45, 20, 60, 45))],
            # one instrument labelled electrocautery / forceps / electrocautery in three consecutive frames
            20: [("electrocautery", rect(2, 2, 30, 40)), ("dura", rect(40, 20, 60, 45))],
            21: [("forceps", rect(2, 2, 30, 40)), ("dura", rect(40, 20, 60, 45))],
            22: [("electrocautery", rect(3, 2, 31, 40)), ("dura", rect(40, 21, 60, 45))]},
}


def _args(mode):
    natives = INSTRUMENTS if mode == "instruments" else ANATOMY
    return {"mode": mode, "root": "ExoDisc", "procedures": ["op1", "op3"],
            "coco_categories": {str(k): v for k, v in CATEGORIES.items()},
            "label_values": {n: (n if n in natives else None) for n in CATEGORIES.values()},
            "mask_values": {str(VALUE[n]): n for n in natives},
            "semantic_legend": {str(k): v for k, v in LEGEND.items()},
            "group_from": r"re:^ExoDisc/(?P<g>op\d+)/", "holdout_namespace": "exodisc",
            "min_area": 50, "box_min_area": 50, "box_min_purity": 0.5, "dup_iou": 0.5, "flip_iou": 0.5,
            "detection_exclude": ["retractor"] if mode == "instruments" else [],
            "semantic_check": {"enabled": True, "min_agreement": 0.9, "min_checked_px": 20, "erode_px": 2}}


def _entry(mode):
    natives = INSTRUMENTS if mode == "instruments" else ANATOMY
    args = _args(mode)
    return {"id": f"exodisc_{mode}", "labels": [{"native": n} for n in natives], "split": {"use": ["train", "val"]},
            "source": {"download_group": "exodisc"}, "adapter_args": args}, args


def _write_release(root: Path, frames=FRAMES, categories=CATEGORIES, legend=LEGEND):
    base = root / "ExoDisc"
    base.mkdir(parents=True)
    (base / "classes_semantic.txt").write_text("".join(f"{v}: {n}\n" for v, n in legend.items()))
    ann_id = 0
    for op, by_frame in frames.items():
        for sub in ("images", "masks_semantic", "annotations"):
            (base / op / sub).mkdir(parents=True)
        images, anns = [], []
        for k, (n, objs) in enumerate(sorted(by_frame.items()), start=1):
            name = f"{op}_{n:04d}.png"
            rng = np.random.default_rng(n)
            Image.fromarray(rng.integers(0, 255, (H, W, 3), dtype=np.uint8)).save(base / op / "images" / name)
            images.append({"id": k, "width": W, "height": H, "file_name": name, "license": 0})
            insts = []
            for cat, ring in objs:
                ann_id += 1
                cid = next(i for i, c in categories.items() if c == cat)
                anns.append({"id": ann_id, "image_id": k, "category_id": cid, "segmentation": [ring], "area": 0.0,
                             "bbox": extent(ring), "iscrowd": 0, "attributes": {"occluded": False}})
                insts.append(m.Instance(cat, None, [ring], None, ann_id))
            Image.fromarray(semantic(insts, W, H)).save(base / op / "masks_semantic" / name)
        coco = {"licenses": [], "info": {}, "categories": [{"id": i, "name": c, "supercategory": ""} for i, c in categories.items()],
                "images": images, "annotations": anns}
        (base / op / "annotations" / "instances_default.json").write_text(json.dumps(coco))
    (base / "op9").mkdir()                                   # not a listed procedure: never opened
    (base / "op9" / "instances_default.json").write_text("not json")
    return base


@pytest.fixture()
def fake_raw(tmp_path):
    _write_release(tmp_path / "raw")
    return tmp_path / "raw"


def test_iter_records_instruments(fake_raw):
    entry, args = _entry("instruments")
    ctx = Context(entry, fake_raw, fake_raw / "work", args)
    recs = list(m.iter_records(ctx))
    natives = set(INSTRUMENTS)
    assert all(check_record(r, natives) == [] for r in recs)
    by = {r["relpath"]: r for r in recs}
    assert sorted(by) == ["ExoDisc/op1/images/op1_0001.png", "ExoDisc/op1/images/op1_0004.png",
                          "ExoDisc/op3/images/op3_0007.png"]
    r1 = by["ExoDisc/op1/images/op1_0001.png"]
    assert r1["labels"] == ["aspirator"] and r1["boxes"] == [[2.0, 2.0, 19.0, 9.0]] and r1["detection_ok"] is True
    assert r1["group"] == "op1" and r1["procedure"] == "op1" and r1["frame"] == 1 and r1["cv_val_fold"] == "fold1"
    assert r1["official_split"] == "train" and r1["size"] == [W, H] and r1["image"] == str(fake_raw / r1["relpath"])
    r4 = by["ExoDisc/op1/images/op1_0004.png"]
    assert r4["box_labels"] == ["electrocautery", "electrocautery", "forceps"] and r4["detection_ok"] is False
    r7 = by["ExoDisc/op3/images/op3_0007.png"]
    assert r7["labels"] == ["curettes", "retractor"] and r7["cv_val_fold"] == "fold3" and r7["group"] == "op3"
    assert r7["detection_ok"] is False                                                   # retractor: detection_exclude
    st = ctx.stats
    assert st["skip:unannotated_frame"] == 1 and st["skip:no_instance_of_entry"] == 1   # op1_0002, op1_0003
    assert st["skip:no_class_left"] == 1 and st["drop_class:small:burr"] == 1          # op1_0005: burr only
    assert st["skip:temporal_flip"] == 3 and st["temporal_flip:electrocautery>forceps"] == 2   # op3_0020-0022
    assert st["temporal_flip:forceps>electrocautery"] == 1 and st["detection_excluded_class"] == 1
    assert st["skip:unlisted_folder:op9"] == 1 and st["frames:op1"] == 5 and st["records:op1"] == 2
    assert st["other_space_instances:lamina"] == 2 and st["instances:electrocautery"] == 4
    assert not any(k.startswith("semantic_conflict") for k in st) and st["semantic_checked"] == 6
    # the holdout side is the group hash keyed by the download group (holdout_namespace names the same key)
    side = Context(entry, fake_raw, fake_raw, {}).assign
    assert all(r["split"] == side(r["group"]) for r in recs)
    # without the temporal check the three frames come back, with all their polygons
    recs = list(m.iter_records(Context(entry, fake_raw, fake_raw / "work", {**args, "flip_iou": None})))
    assert [r["frame"] for r in recs if r["group"] == "op3"] == [7, 20, 21, 22]


def test_iter_records_anatomy(fake_raw):
    entry, args = _entry("anatomy")
    ctx = Context(entry, fake_raw, fake_raw / "work", args)
    recs = {r["relpath"]: r for r in m.iter_records(ctx)}
    assert {k: v["labels"] for k, v in recs.items()} == {
        "ExoDisc/op1/images/op1_0001.png": ["dura"], "ExoDisc/op1/images/op1_0004.png": ["herniation"],
        "ExoDisc/op1/images/op1_0005.png": ["disc"], "ExoDisc/op3/images/op3_0007.png": ["ligament"],
        # the instrument label flip does not touch the anatomy label space
        "ExoDisc/op3/images/op3_0020.png": ["dura"], "ExoDisc/op3/images/op3_0021.png": ["dura"],
        "ExoDisc/op3/images/op3_0022.png": ["dura"]}
    assert all(r["detection_ok"] for r in recs.values())
    assert ctx.stats["other_space_instances:lamina"] == 2 and ctx.stats["skip:no_instance_of_entry"] == 1
    assert not ctx.stats["skip:temporal_flip"]


def test_iter_records_guards(fake_raw, tmp_path):
    entry, args = _entry("instruments")
    with pytest.raises(AdapterError, match="mode"):
        list(m.iter_records(Context(entry, fake_raw, fake_raw, {**args, "mode": "tools"})))
    with pytest.raises(AdapterError, match="natives"):
        list(m.iter_records(Context(entry, fake_raw, fake_raw, {**args, "label_values": {**args["label_values"], "lamina": "lamina"}})))
    with pytest.raises(AdapterError, match="semantic_legend"):
        list(m.iter_records(Context(entry, fake_raw, fake_raw, {**args, "semantic_legend": {**args["semantic_legend"], "12": "lamina"}})))
    with pytest.raises(AdapterError, match="procedures"):
        list(m.iter_records(Context(entry, fake_raw, fake_raw, {**args, "procedures": ["op1", "video1"]})))
    with pytest.raises(AdapterError, match="detection_exclude"):
        list(m.iter_records(Context(entry, fake_raw, fake_raw, {**args, "detection_exclude": ["dura"]})))
    for k, v in (("flip_iou", 0), ("flip_iou", 1.5), ("dup_iou", 0)):
        with pytest.raises(AdapterError, match=k):
            list(m.iter_records(Context(entry, fake_raw, fake_raw, {**args, k: v})))
    with pytest.raises(AdapterError, match="op2/annotations/instances_default.json is missing"):
        list(m.iter_records(Context(entry, fake_raw, fake_raw, {**args, "procedures": ["op1", "op2", "op3"]})))
    swapped = dict(CATEGORIES)
    swapped[1], swapped[2] = "dura", "disc"
    bad = tmp_path / "bad"
    _write_release(bad, categories=swapped)
    with pytest.raises(AdapterError, match="coco_categories"):
        list(m.iter_records(Context(entry, bad, bad, args)))
    (fake_raw / "ExoDisc" / "op1" / "masks_semantic" / "op1_0004.png").unlink()
    with pytest.raises(AdapterError, match="missing"):
        list(m.iter_records(Context(entry, fake_raw, fake_raw, args)))


def test_iter_records_semantic_value_outside_legend(fake_raw):
    entry, args = _entry("anatomy")
    p = fake_raw / "ExoDisc" / "op3" / "masks_semantic" / "op3_0007.png"
    a = np.asarray(Image.open(p)).copy()
    a[0, 0] = 13
    Image.fromarray(a).save(p)
    with pytest.raises(AdapterError, match="outside the legend"):
        list(m.iter_records(Context(entry, fake_raw, fake_raw, args)))


def test_iter_records_invalid_polygons_mark_class_incomplete(fake_raw):
    entry, args = _entry("instruments")
    p = fake_raw / "ExoDisc" / "op1" / "annotations" / "instances_default.json"
    coco = json.loads(p.read_text())
    cid = {c["name"]: c["id"] for c in coco["categories"]}
    nxt = max(a["id"] for a in coco["annotations"]) + 1
    coco["annotations"] += [                                   # op1_0001 (image id 1): a crowd forceps and a 2-point aspirator
        {"id": nxt, "image_id": 1, "category_id": cid["forceps"], "segmentation": [rect(40, 2, 60, 15)], "area": 0.0,
         "bbox": extent(rect(40, 2, 60, 15)), "iscrowd": 1, "attributes": {"occluded": False}},
        {"id": nxt + 1, "image_id": 1, "category_id": cid["aspirator"], "segmentation": [[1.0, 1.0, 5.0, 5.0]],
         "area": 0.0, "bbox": [1.0, 1.0, 4.0, 4.0], "iscrowd": 0, "attributes": {"occluded": False}}]
    p.write_text(json.dumps(coco))
    ctx = Context(entry, fake_raw, fake_raw / "work", args)
    r1 = {r["relpath"]: r for r in m.iter_records(ctx)}["ExoDisc/op1/images/op1_0001.png"]
    assert r1["labels"] == ["aspirator"] and r1["box_labels"] == ["aspirator"]      # the crowd forceps gives no class
    assert r1["detection_labels"] == [] and r1["detection_ok"] is False             # the aspirator lost a polygon
    assert ctx.stats["skip_instance:crowd:forceps"] == 1 and ctx.stats["skip_instance:bad_polygon:aspirator"] == 1


def test_iter_records_parallel_matches_serial(fake_raw):
    entry, args = _entry("instruments")
    serial = list(m.iter_records(Context(entry, fake_raw, fake_raw, {**args, "workers": 1})))
    parallel = list(m.iter_records(Context(entry, fake_raw, fake_raw, {**args, "workers": 3})))
    assert serial == parallel and len(serial) == 3


def test_registry_entries_agree_with_the_module():
    from data_engine.registry.ledger import DATASETS
    entries = {eid: yaml.safe_load((DATASETS / f"{eid}.yaml").read_text())
               for eid in ("exodisc_instruments", "exodisc_anatomy")}
    side = Context(entries["exodisc_instruments"], Path("/x"), Path("/x"), {}).assign
    for eid, mode, natives, exclude in (("exodisc_instruments", "instruments", INSTRUMENTS, ["retractor"]),
                                        ("exodisc_anatomy", "anatomy", ANATOMY, [])):
        e = entries[eid]
        a = e["adapter_args"]
        assert a["mode"] == mode and e["source"]["download_group"] == "exodisc" and e["role"] == "msv_ood"
        assert e["adapter"] == "custom" and e["split"]["use"] == ["train", "val"] and "split_from" not in a
        assert {lab["native"] for lab in e["labels"]} == set(natives)
        assert {int(k): v for k, v in a["coco_categories"].items()} == CATEGORIES
        assert m.resolve_label_values(a["label_values"], set(CATEGORIES.values()), set(natives))
        assert m.semantic_values(a["mask_values"], set(natives)) == {n: VALUE[n] for n in natives}
        assert {int(k): v for k, v in a["semantic_legend"].items()} == LEGEND
        assert a["procedures"] == ["op1", "op2", "op3", "op4"]
        assert list(a.get("detection_exclude") or []) == exclude
        cfg = m._settings(a)
        assert (cfg["min_area"], cfg["box_min_area"], cfg["box_min_purity"], cfg["dup_iou"], cfg["flip_iou"]) == \
            (2000, 2000, 0.5, 0.5, 0.5)
        assert cfg["semantic"] and (cfg["min_agreement"], cfg["min_checked_px"], cfg["erode_px"]) == (0.9, 200, 2)
        ctx = Context(e, Path("/x"), Path("/x"), a)
        for op in a["procedures"]:
            assert ctx.group(f"ExoDisc/{op}/images/{op}_0001.png") == op
            assert ctx.official_split(f"ExoDisc/{op}/images/{op}_0001.png") == "train"
            assert ctx.assign(op) == side(op)                  # both entries hold out the same procedures
