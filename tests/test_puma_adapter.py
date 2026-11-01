"""PUMA adapter: file-name guard, pixel-centre polygon fill (holes, windows, MultiPolygon), tissue paint order, nucleus
de-duplication, tile instances, border nuclei and the detection / counting gates, and a tiny synthetic end-to-end run of
the three modes (a non-matching file in the image folder holds garbage bytes: it must never be opened)."""
import json
from collections import Counter

import numpy as np
import pytest
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import puma as m

PATTERN = r"^training_set_(?P<type>primary|metastatic)_roi_(?P<n>\d{3})$"
FIELD = "properties.classification.name"


def _sq(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]


def _feat(name, coords, kind="Polygon"):
    return {"type": "Feature", "geometry": {"type": kind, "coordinates": coords},
            "properties": {"objectType": "annotation", "classification": {"name": name, "color": [0, 0, 0]}}}


def test_parse_stem_and_get_field():
    assert m.parse_stem("training_set_primary_roi_001.tif", PATTERN) == \
        {"stem": "training_set_primary_roi_001", "type": "primary", "n": "001"}
    assert m.parse_stem("training_set_metastatic_roi_103.tiff", PATTERN)["type"] == "metastatic"
    for bad in ("training_set_primary_roi_001.png", "test_set_primary_roi_001.tif", "training_set_primary_roi_01.tif",
                "training_set_primary_roi_001_context.tif", "training_set_other_roi_001.tif"):
        assert m.parse_stem(bad, PATTERN) is None
    f = _feat("nuclei_tumor", [_sq(0, 0, 2, 2)])
    assert m.get_field(f, FIELD) == "nuclei_tumor"
    assert m.get_field({"properties": {}}, FIELD) is None and m.get_field({"properties": None}, FIELD) is None


def test_fill_polygon_pixel_centres_holes_and_windows():
    sq = np.array(_sq(2, 2, 6, 6), float)
    full = m.fill_polygon([sq], 0, 0, 10, 10)
    assert full.sum() == 16 and full[2:6, 2:6].all()                        # corners 2..6 -> pixels 2..5
    assert m.fill_polygon([sq[::-1]], 0, 0, 10, 10).sum() == 16                # orientation does not matter
    assert m.fill_polygon([sq[:-1]], 0, 0, 10, 10).sum() == 16                 # open ring
    hole = np.array(_sq(3, 3, 5, 5), float)
    assert m.fill_polygon([sq, hole], 0, 0, 10, 10).sum() == 12                # even-odd: the hole stays empty
    win = m.fill_polygon([sq], 3, 1, 5, 4)                                     # window x 3..7, y 1..4
    assert win.tolist() == [[False] * 5] + [[True, True, True, False, False]] * 3
    assert m.fill_polygon([np.array(_sq(-5, -5, 3, 3), float)], 0, 0, 10, 10).sum() == 9   # clipped at the image
    assert m.fill_polygon([np.array([[1, 1], [5, 1], [9, 1]], float)], 0, 0, 10, 10).sum() == 0   # zero area
    tri = np.array([[0.3, 0.2], [900.7, 10.1], [400.2, 800.9]])
    area = 0.5 * abs((tri[1, 0] - tri[0, 0]) * (tri[2, 1] - tri[0, 1]) - (tri[1, 1] - tri[0, 1]) * (tri[2, 0] - tri[0, 0]))
    assert abs(int(m.fill_polygon([tri], 0, 0, 1024, 1024).sum()) - area) < 0.001 * area


def test_rasterize_feature_multipolygon_and_bad_geometry():
    g = {"type": "MultiPolygon", "coordinates": [[_sq(2, 2, 6, 6)], [_sq(12, 12, 16, 16)]]}
    (x0, y0, x1, y1), mask = m.rasterize_feature(g, 1024, 1024)
    assert (x0, y0, x1, y1) == (2, 2, 16, 16) and mask.sum() == 32
    (x0, y0, x1, y1), mask = m.rasterize_feature({"type": "Polygon", "coordinates": [_sq(-1, -1, 3.5, 2)]}, 8, 8)
    assert (x0, y0, x1, y1) == (0, 0, 4, 2) and mask.sum() == 6                # centres 0.5-2.5; 3.5 is on the edge
    with pytest.raises(AdapterError, match="unsupported geometry"):
        m.rasterize_feature({"type": "Point", "coordinates": [1, 2]}, 8, 8)


def test_tissue_label_map_paints_larger_polygons_first():
    values = {"tissue_tumor": 1, "tissue_stroma": 2, "tissue_blood_vessel": 5}
    feats = [_feat("tissue_blood_vessel", [_sq(4, 4, 8, 8)]),                 # inside the stroma drawn after it
             _feat("tissue_stroma", [_sq(0, 0, 20, 20)]),
             _feat("tissue_tumor", [_sq(20, 0, 40, 20)]),
             _feat("tissue_white_background", [_sq(30, 10, 34, 14)]),        # glass inside the tumor: 0
             _feat("tissue_mystery", [_sq(0, 30, 4, 34)]),
             _feat("tissue_tumor", [[[1, 1], [2, 1], [3, 1]]])]               # zero area
    st = Counter()
    lm = m.tissue_label_map(feats, values, {"tissue_white_background"}, 40, 40, FIELD, st)
    assert (lm[4:8, 4:8] == 5).all() and (lm[0:4, 0:20] == 2).all()
    assert (lm[10:14, 30:34] == 0).all() and (lm[0:10, 20:40] == 1).all()
    assert (lm[20:, :] == 0).all()                                            # the unknown class is not painted
    assert st["unknown_label:tissue_mystery"] == 1 and st["degenerate_polygons"] == 1
    assert st["overlap_px"] == 32                                             # vessel over stroma, glass over tumor


def test_keep_classes_zeroes_small_classes():
    lm = np.zeros((10, 10), np.uint8)
    lm[:5] = 1
    lm[9, 9] = 2
    out, kept = m.keep_classes(lm, {"a": 1, "b": 2, "c": 3}, 2)
    assert kept == {"1": "a"} and out[9, 9] == 0 and (out[:5] == 1).all() and lm[9, 9] == 2   # input untouched


def _inst(name, x0, y0, x1, y1, width=40, height=40):
    win, mask = m.rasterize_feature({"type": "Polygon", "coordinates": [_sq(x0, y0, x1, y1)]}, width, height)
    return (name, win, mask, int(mask.sum()))


def test_dedup_instances_duplicates_conflicts_and_nested():
    inst = [_inst("nuclei_tumor", 0, 0, 10, 10), _inst("nuclei_tumor", 0, 0, 10, 9),       # duplicate (IoU 0.9)
            _inst("nuclei_lymphocyte", 20, 0, 26, 6), _inst("nuclei_tumor", 20, 0, 26, 5),  # conflicting labels
            _inst("nuclei_stroma", 0, 20, 12, 32), _inst("nuclei_stroma", 2, 22, 5, 25),    # nested remnant
            _inst("nuclei_histiocyte", 30, 30, 36, 36), _inst("nuclei_tumor", 34, 30, 40, 36)]  # neighbours overlap
    st = Counter()
    kept = m.dedup_instances(inst, 40, 40, 0.5, 0.8, st)
    assert [(k[0], k[1]) for k in kept] == [("nuclei_tumor", (0, 0, 10, 10)), ("nuclei_stroma", (0, 20, 12, 32)),
                                            ("nuclei_histiocyte", (30, 30, 36, 36)), ("nuclei_tumor", (34, 30, 40, 36))]
    assert st == Counter({"duplicate_nuclei_dropped": 1, "conflicting_nuclei_dropped": 2, "nested_nuclei_dropped": 1})


def test_nuclei_label_map_keeps_smaller_nucleus_on_top():
    values = {"nuclei_tumor": 2, "nuclei_lymphocyte": 1}
    inst = [_inst("nuclei_lymphocyte", 2, 2, 5, 5), _inst("nuclei_tumor", 0, 0, 10, 10)]   # big tumor listed later
    st = Counter()
    lm = m.nuclei_label_map(inst, values, 40, 40, st)
    assert (lm[2:5, 2:5] == 1).all() and int((lm == 2).sum()) == 91 and st["overlap_px"] == 9


def test_tile_grid_and_tile_instances():
    assert m.tile_grid(64, 64, 32) == [(0, 0), (32, 0), (0, 32), (32, 32)]
    with pytest.raises(AdapterError, match="does not divide"):
        m.tile_grid(64, 64, 48)
    inst = [_inst("nuclei_tumor", 28, 4, 38, 14, 64, 64),        # 4 of 10 columns in tile (0, 0), 6 in tile (32, 0)
            _inst("nuclei_lymphocyte", 5, 5, 9, 9, 64, 64),      # 16 px: below min_area 20
            _inst("nuclei_stroma", 40, 40, 50, 50, 64, 64),
            _inst("nuclei_stroma", 31, 52, 41, 62, 64, 64)]      # 10 px sliver in tile (0, 32), 90 px in tile (32, 32)
    # (0, 0): 40 px (40%) of the tumor show at the border -> a border nucleus, not an instance; the 16 px lymphocyte
    # (whole, below min_area) is neither
    assert m.tile_instances(inst, 0, 0, 32, 20, 0.5) == ([], Counter({"nuclei_tumor": 1}))
    assert m.tile_instances(inst, 32, 0, 32, 20, 0.5) == ([("nuclei_tumor", [0.0, 4.0, 6.0, 10.0])], Counter())
    assert m.tile_instances(inst, 0, 0, 32, 10, 0.5) == ([("nuclei_lymphocyte", [5.0, 5.0, 4.0, 4.0])],
                                                         Counter({"nuclei_tumor": 1}))
    assert m.tile_instances(inst, 32, 32, 32, 20, 0.5) == ([("nuclei_stroma", [8.0, 8.0, 10.0, 10.0]),
                                                            ("nuclei_stroma", [0.0, 20.0, 9.0, 10.0])], Counter())
    assert m.tile_instances(inst, 0, 32, 32, 20, 0.5) == ([], Counter())             # a sliver < min_area is neither
    assert m.tile_instances(inst, 0, 0, 32, 20, 0.4) == ([("nuclei_tumor", [28.0, 4.0, 4.0, 10.0])], Counter())


def test_count_fields_gate_detection_and_counting():
    assert m.count_fields(["a"] * 3 + ["b"] * 10, 10, 10) == {"detection_ok": True, "count": 10}
    assert m.count_fields(["a"] * 11 + ["b"], 10, 10) == {"detection_ok": False, "count": None}
    assert m.count_fields(["a", "b"], 10, 10) == {"detection_ok": True, "count": 1}      # tie: equal counts
    assert m.count_fields([], 10, 10) == {"detection_ok": False, "count": None}
    # border nuclei (partly visible, left out by the instance rule) per class
    labs = ["a"] * 5 + ["b"] * 2
    assert m.count_fields(labs, 10, 10, Counter()) == {"detection_ok": True, "count": 5}
    assert m.count_fields(labs, 10, 10, Counter({"a": 1})) == {"detection_ok": False, "count": None}  # counted class
    assert m.count_fields(labs, 10, 10, Counter({"b": 2})) == {"detection_ok": False, "count": 5}     # another boxed
    assert m.count_fields(labs, 10, 10, Counter({"c": 3})) == {"detection_ok": True, "count": 5}      # never boxed
    assert m.count_fields(["a", "a", "b", "b"], 10, 10, Counter({"b": 1})) == {"detection_ok": False, "count": None}
    assert m.count_fields(["a"] * 11, 10, 10, Counter({"b": 1})) == {"detection_ok": False, "count": None}
    assert m.count_fields([], 10, 10, Counter({"a": 1})) == {"detection_ok": False, "count": None}


def test_write_if_changed_and_read_rgb(tmp_path):
    arr = np.zeros((4, 4), np.uint8)
    p = tmp_path / "a" / "m.png"
    assert m.write_if_changed(arr, p) is True and m.write_if_changed(arr, p) is False
    arr[0, 0] = 3
    assert m.write_if_changed(arr, p) is True and np.asarray(Image.open(p))[0, 0] == 3
    rgba = np.full((4, 4, 4), 255, np.uint8)
    rgba[..., 0] = 7
    Image.fromarray(rgba, "RGBA").save(tmp_path / "x.tif")
    st = Counter()
    assert m.read_rgb(tmp_path / "x.tif", st).shape == (4, 4, 3)
    rgba[0, 0, 3] = 0
    Image.fromarray(rgba, "RGBA").save(tmp_path / "y.tif")
    assert m.read_rgb(tmp_path / "y.tif", st) is None and st["skip:alpha_not_opaque"] == 1


# ---- end to end -------------------------------------------------------------------------------------------------------
NUCLEI = ["nuclei_tumor", "nuclei_lymphocyte"]
TISSUE = ["tissue_tumor", "tissue_stroma"]


def _entry(mode, labels, extra):
    args = {"module": "data_engine.adapters.custom.puma", "mode": mode, "root": ".", "images_dir": "rois",
            "stem_pattern": PATTERN, "class_field": FIELD, "split_default": "train",
            "group_from": r"re:(?P<g>training_set_(?:primary|metastatic)_roi_\d{3})", **extra}
    return {"id": f"toy_puma_{mode}", "source": {"download_group": "toy_puma"}, "adapter": "custom",
            "labels": [{"native": n, "target": n, "provenance": "x"} for n in labels],
            "split": {"use": ["train"], "group_key": "case_roi"}, "adapter_args": args}


def _write_roi(raw, stem, suffix, nuclei, tissue):
    rgba = np.full((64, 64, 4), 255, np.uint8)
    rgba[..., :3] = np.random.default_rng(0).integers(0, 255, (64, 64, 3))
    (raw / "rois").mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, "RGBA").save(raw / "rois" / f"{stem}{suffix}")
    for kind, feats in (("nuclei", nuclei), ("tissue", tissue)):
        (raw / kind).mkdir(exist_ok=True)
        (raw / kind / f"{stem}_{kind}.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}))


def test_end_to_end_three_modes(tmp_path):
    raw = tmp_path / "puma"
    _write_roi(raw, "training_set_primary_roi_001", ".tif",
               [_feat("nuclei_tumor", [_sq(2, 2, 12, 12)]), _feat("nuclei_tumor", [_sq(14, 2, 24, 12)]),
                _feat("nuclei_lymphocyte", [_sq(36, 36, 42, 42)]), _feat("nuclei_tumor", [_sq(28, 40, 38, 50)])],
               [_feat("tissue_tumor", [_sq(0, 0, 64, 32)]), _feat("tissue_stroma", [_sq(0, 32, 64, 64)])])
    _write_roi(raw, "training_set_metastatic_roi_103", ".tiff",
               [_feat("nuclei_lymphocyte", [_sq(40, 2, 46, 8)]),
                _feat("nuclei_lymphocyte", [_sq(50, 28, 56, 38)])],         # 24 px (40%) in tile (32, 0), 36 px below
               [_feat("tissue_tumor", [_sq(0, 0, 64, 64)])])                # one class filling the ROI: skipped
    (raw / "rois" / "test_set_primary_roi_001.tif").write_bytes(b"not an image - must never be opened")
    (raw / "rois" / "notes.txt").write_text("x")

    st = Counter()
    spec = list(iter_dataset(_entry("specimen_type", ["primary", "metastatic"], {
        "label_from": r"re:training_set_(?P<label>primary|metastatic)_roi_\d{3}"}), raw, stats=st))
    assert sorted((r["group"], r["labels"][0], r["official_split"]) for r in spec) == [
        ("training_set_metastatic_roi_103", "metastatic", "train"), ("training_set_primary_roi_001", "primary", "train")]
    assert st["skip:unexpected_file"] == 2 and st["invalid_records"] == 0
    assert spec[0]["image"].endswith((".tif", ".tiff")) and spec[0]["size"] == [64, 64]

    st = Counter()
    tis = list(iter_dataset(_entry("tissue", TISSUE, {
        "annotations": "tissue/{stem}_tissue.geojson", "mask_values": {"1": "tissue_tumor", "2": "tissue_stroma"},
        "ignore_classes": ["tissue_white_background"], "min_area_px": 10, "max_fill_frac": 0.95}), raw, stats=st))
    assert len(tis) == 1 and st["skip:single_class_fills_roi"] == 1
    t = tis[0]
    assert t["mask_labels"] == t["labels"] == ["tissue_stroma", "tissue_tumor"]
    assert t["mask_values"] == {"1": "tissue_tumor", "2": "tissue_stroma"} and t["boxes"] == []
    lm = np.asarray(Image.open(t["mask"]))
    assert (lm[:32] == 1).all() and (lm[32:] == 2).all()

    st = Counter()
    nuc = list(iter_dataset(_entry("nuclei", NUCLEI, {
        "annotations": "nuclei/{stem}_nuclei.geojson", "mask_values": {"1": "nuclei_lymphocyte", "2": "nuclei_tumor"},
        "tile_px": 32, "min_area": 20, "min_visible_frac": 0.5, "mask_min_px": 20, "det_max": 1, "count_max": 10}),
        raw, stats=st))
    by = {r["relpath"].split("/")[-1]: r for r in nuc}
    assert set(by) == {"training_set_primary_roi_001.tif#y0000_x0000", "training_set_primary_roi_001.tif#y0032_x0032",
                       "training_set_primary_roi_001.tif#y0032_x0000",
                       "training_set_metastatic_roi_103.tiff#y0000_x0032",
                       "training_set_metastatic_roi_103.tiff#y0032_x0032"}
    assert st["skip:empty_tile"] == 3 and st["invalid_records"] == 0 and st["rois"] == 2
    a = by["training_set_primary_roi_001.tif#y0000_x0000"]
    assert a["box_labels"] == ["nuclei_tumor"] * 2 and a["boxes"] == [[2.0, 2.0, 10.0, 10.0], [14.0, 2.0, 10.0, 10.0]]
    assert a["count"] == 2 and a["detection_ok"] is False and a["size"] == [32, 32]       # det_max 1 in this toy
    b = by["training_set_primary_roi_001.tif#y0032_x0032"]                 # lymphocyte + 60% of the cut tumor
    assert sorted(b["box_labels"]) == ["nuclei_lymphocyte", "nuclei_tumor"] and b["detection_ok"] is True
    assert b["mask_labels"] == ["nuclei_lymphocyte", "nuclei_tumor"] and b["count"] == 1
    c = by["training_set_primary_roi_001.tif#y0032_x0000"]                 # 40% of that tumor: mask only, no box
    assert c["boxes"] == [] and c["mask_labels"] == ["nuclei_tumor"] and c["count"] is None
    # border rule: the partly visible lymphocyte (40%, 24 px) is not boxed in tile (32, 0) and blocks detection and
    # counting there
    d = by["training_set_metastatic_roi_103.tiff#y0000_x0032"]
    assert d["boxes"] == [[8.0, 2.0, 6.0, 6.0]] and d["detection_ok"] is False and d["count"] is None
    e = by["training_set_metastatic_roi_103.tiff#y0032_x0032"]             # the tile holding 60% of it
    assert e["boxes"] == [[18.0, 0.0, 6.0, 6.0]] and e["detection_ok"] is True and e["count"] == 1
    assert (st["border_nuclei"], st["detection_dropped_border"], st["count_dropped_border"]) == (2, 1, 1)
    assert (st["detection_ok_tiles"], st["counted_tiles"]) == (2, 3)
    assert np.array_equal(np.asarray(Image.open(a["image"])),
                          np.asarray(Image.open(raw / "rois" / "training_set_primary_roi_001.tif"))[:32, :32, :3])
    # the three entries hold out the same ROIs (group hash keyed by the download group)
    sides = {}
    for r in spec + tis + nuc:
        sides.setdefault(r["group"], set()).add(r["split"])
    assert all(len(s) == 1 for s in sides.values())


def test_mask_values_must_cover_the_natives(tmp_path):
    raw = tmp_path / "puma"
    _write_roi(raw, "training_set_primary_roi_001", ".tif", [], [_feat("tissue_tumor", [_sq(0, 0, 64, 32)])])
    with pytest.raises(AdapterError, match="mask_values"):
        list(iter_dataset(_entry("tissue", TISSUE, {"annotations": "tissue/{stem}_tissue.geojson",
                                                    "mask_values": {"1": "tissue_tumor"}}), raw))
    with pytest.raises(AdapterError, match="unknown mode"):
        list(iter_dataset(_entry("other", TISSUE, {}), raw))
