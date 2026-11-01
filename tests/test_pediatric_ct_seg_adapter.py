"""Pediatric-CT-SEG adapter: ROI-name resolution (aliases, ignored, duplicate versions, unknown, ambiguous, uncontoured),
even-odd rasterisation, DICOM geometry, contour placement, mask cleanup, display flips, label-map painting with repaint,
slice sampling, boxes, body-part votes (region-free structures never vote), windows, the plausibility rules
(promiscuous, leak, z gap, region order, wrong-side pieces), airway runs and label bands, and two tiny synthetic DICOM
end-to-end runs: (1) head-first and feet-first patients, a sex-rule drop, an alias, a duplicate-version drop, swapped
laterality, a lone lateral structure on the wrong side of the midline, an excluded patient whose corrupt files must
never be read, an unfinished download and a structure set referencing another series; (2) one patient per rule: a
filled body outline stored as Skin, a lung grown into stomach gas, a stray spleen piece (and a gonad gap that is
allowed), a pelvic structure above the lungs, a kidney ROI holding both sides, a lung ROI running up the trachea and a
femoral head below its label band."""
import json
from collections import Counter

import numpy as np
import pytest

from data_engine.adapters.core import AdapterError, Context, iter_dataset
from data_engine.adapters.custom import pediatric_ct_seg as m

HFS = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
FFS = [-1.0, 0.0, 0.0, 0.0, 1.0, 0.0]


def _square(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


# ---- ROI names ----------------------------------------------------------------------------------------------------
def test_resolve_rois_aliases_ignored_duplicates_unknown():
    natives = {"Liver", "Spleen", "Adrenal Left", "Lung_L", "Bones", "Kidney Left", "Skin"}
    aliases, ignore = {"Lt Adrenal": "Adrenal Left"}, {"BODY", "Horseshoe Kidney"}
    dups = {"Lung_L1": "Lung_L", "Bones1": "Bones", "Skin1": "Skin"}
    rois = {1: "Liver", 2: "Lt Adrenal", 3: "BODY", 4: "Lung_L", 5: "Lung_L1", 6: "Bones", 7: "Bones1", 8: "PTV",
            9: "Spleen", 10: "Spleen", 11: "Kidney Left", 12: "Horseshoe Kidney"}
    use, events = m.resolve_rois(rois, {1, 2, 4, 5, 6, 8, 9, 10}, natives, aliases, ignore, dups)
    assert use == {"Liver": 1, "Adrenal Left": 2, "Bones": 6}      # Bones1 has no contours: the plain Bones is used
    ev = Counter(events)
    assert ev["roi_alias_used:Lt Adrenal"] == 1 and ev["roi_ignored:BODY"] == 1 and ev["roi_ignored:Horseshoe Kidney"] == 1
    assert ev["roi_duplicate:Lung_L1"] == 1 and ev["roi_dropped_duplicate_versions:Lung_L"] == 1   # both carry contours
    assert ev["unknown_label:PTV"] == 1 and ev["roi_dropped_ambiguous:Spleen"] == 1
    assert ev["roi_without_contours:Kidney Left"] == 1
    # only the '<name>1' version carries contours: the structure is absent, never mapped from the duplicate
    use2, ev2 = m.resolve_rois({1: "Skin", 2: "Skin1"}, {2}, natives, aliases, ignore, dups)
    assert use2 == {} and "roi_only_duplicate_contoured:Skin" in ev2
    use3, ev3 = m.resolve_rois({2: "Skin1"}, {2}, natives, aliases, ignore, dups)
    assert use3 == {} and "roi_only_duplicate_contoured:Skin" in ev3
    # two spellings of one native, only one contoured: the contoured one is used
    use4, _ = m.resolve_rois({1: "Adrenal Left", 2: "Lt Adrenal"}, {2}, natives, aliases, ignore, dups)
    assert use4 == {"Adrenal Left": 2}
    with pytest.raises(AdapterError):
        m.resolve_rois({1: "Liver"}, {1}, natives, {"Liver": "Spleen"}, ignore, dups)


def test_sex_and_laterality_rules():
    rules = {"Prostate": "M", "UteroCervix": "F"}
    assert m.sex_allows("Prostate", "M", rules) is True and m.sex_allows("Prostate", "F", rules) is False
    assert m.sex_allows("UteroCervix", "F", rules) is True and m.sex_allows("Prostate", "O", rules) is None
    assert m.sex_allows("Liver", "", rules) is True
    assert m.laterality_ok(60.0, -60.0) is True and m.laterality_ok(-60.0, 60.0) is False      # LPS: +x = left
    assert m.laterality_ok(None, 3.0) is None
    nan = float("nan")
    cx, area = np.array([nan, 10.0, 12.0, 30.0]), np.array([0, 100, 50, 10])
    assert m.midline_offset(cx, area, np.array([0.0, 0.0, 2.0, nan])) == pytest.approx(10.0)   # slice 3: no reference
    assert m.midline_offset(cx, area, np.full(4, nan)) is None


# ---- geometry and rasterisation -----------------------------------------------------------------------------------
def test_rasterize_pixel_centres_holes_and_clipping():
    sq = m.rasterize_even_odd([_square(1, 1, 4, 4)], (6, 6))
    assert sq.sum() == 9 and sq[1:4, 1:4].all()                    # centres 1..3; 4 lies on the right/bottom edge
    assert m.rasterize_even_odd([_square(1, 1, 1.4, 1.4)], (4, 4)).sum() == 1
    assert not m.rasterize_even_odd([_square(1.1, 1.1, 1.4, 1.4)], (4, 4)).any()
    ring = m.rasterize_even_odd([_square(0, 0, 10, 10), _square(3, 3, 7, 7)[::-1]], (12, 12))   # nested = hole
    assert ring.sum() == 100 - 16 and not ring[3:7, 3:7].any()
    shell = m.rasterize_even_odd([_square(-0.5, -0.5, 9.5, 9.5), _square(1.5, 1.5, 7.5, 7.5)], (10, 10))
    assert shell.sum() == 100 - 36                                 # the 2-px Skin shell: outer minus inner contour
    clip = m.rasterize_even_odd([_square(-5, -5, 3, 3)], (6, 6))
    assert clip.sum() == 9 and clip[:3, :3].all()
    assert not m.rasterize_even_odd([np.array([[1, 1], [3, 3]], float)], (4, 4)).any()


def test_to_pixels_inverse_and_placement():
    pts = np.array([[-20.0, -10.0, 5.0], [-19.0, -9.0, 5.0], [0.0, 0.0, 5.0]])
    px = m.to_pixels(pts, [-20.0, -10.0, 5.0], HFS, row_sp=0.5, col_sp=0.5)
    assert np.allclose(px, [[0, 0], [2, 2], [40, 20]])
    assert m.pixel_x_mm(40, 20, [-20.0, -10.0, 5.0], HFS, 0.5, 0.5) == pytest.approx(0.0)
    ffs = m.to_pixels(np.array([[10.0, 0.0, 0.0]]), [20.0, 0.0, 0.0], FFS, 1.0, 1.0)
    assert np.allclose(ffs, [[10, 0]]) and m.pixel_x_mm(10, 0, [20.0, 0.0, 0.0], FFS, 1.0, 1.0) == pytest.approx(10.0)
    normal, pos, sops = m.slice_normal(HFS), np.array([0.0, 2.0, 4.0]), {"a": 0, "b": 1, "c": 2}
    on2 = np.array([[0, 0, 2.0], [1, 0, 2.05], [1, 1, 2.0]])
    assert m.place_contour(on2, normal, pos, sops, ["b"], 0.2) == (1, "sop")
    assert m.place_contour(on2, normal, pos, sops, [], 0.2) == (1, "position")
    assert m.place_contour(on2, normal, pos, sops, ["c"], 0.2) == (None, "off_named_slice")
    assert m.place_contour(on2 + [0, 0, 1.0], normal, pos, sops, [], 0.2) == (None, "off_plane")
    assert m.place_contour(np.array([[0, 0, 2.0], [1, 0, 2.5], [1, 1, 2.0]]), normal, pos, sops, ["b"], 0.2) == \
        (None, "not_planar")


def test_display_and_reduction_helpers():
    assert m.display_flips(HFS) == (False, False) and m.display_flips(FFS) == (True, False)
    assert m.display_flips([-1, 0, 0, 0, -1, 0]) == (True, True) and m.display_flips([1, 0, 0, 0, 0, -1]) is None
    assert m.display_tag(True, False) == "_fx" and m.display_tag(False, False) == ""
    assert m.flip(np.array([[1, 2], [3, 4]]), True, True).tolist() == [[4, 3], [2, 1]]
    assert m.reduce_factor((512, 512), 512) == 1 and m.reduce_factor((1024, 1024), 512) == 2
    assert np.allclose(m.block_mean(np.arange(16, dtype=float).reshape(4, 4), 2), [[2.5, 4.5], [10.5, 12.5]])


def test_clean_mask_specks_and_small_holes():
    mk = np.zeros((12, 12), bool)
    mk[1:9, 1:9] = True
    mk[4, 4] = False                                               # 1-px hole: filled
    mk[10, 10] = True                                              # 1-px speck: removed
    out, removed, filled = m.clean_mask(mk, 4)
    assert (removed, filled) == (1, 1) and out[4, 4] and not out[10, 10] and out.sum() == 64
    ring = np.ones((10, 10), bool)
    ring[3:7, 3:7] = False                                         # 16-px hole (the inside of a shell) is kept
    assert not m.clean_mask(ring, 4)[0][3:7, 3:7].any()


# ---- painting, sampling, boxes, regions, windows -----------------------------------------------------------------------
def test_paint_label_map_repaints_below_min_px():
    shape = (10, 10)
    a = np.zeros(shape, bool)
    a[1:9, 1:9] = True                                             # big structure
    b = np.zeros(shape, bool)
    b[2, 2:5] = True                                               # 3 px inside a: below min_px 4
    c = np.zeros(shape, bool)
    c[5:7, 5:10] = True                                            # 10 px, partly outside a
    d = np.zeros(shape, bool)
    d[5, 6] = True                                                 # inside c, painted before c: hidden
    e = np.zeros(shape, bool)
    e[2, 3:5] = True                                               # under b: 0 px, then 2 px once b is removed
    vals = {"a": 1, "b": 2, "c": 3, "d": 4, "e": 5}
    lm, px, hidden, small = m.paint_label_map({"a": a, "b": b, "c": c, "d": d, "e": e}, ["a", "e", "b", "d", "c"],
                                              vals, 4, shape)
    assert small == ["b", "e"] and hidden == ["d"]
    assert lm[2, 2] == 1 and lm[2, 4] == 1                         # b's and e's pixels go back to a, not to background
    assert px == {"a": int((a & ~c).sum()), "c": 10} and set(np.unique(lm)) == {0, 1, 3}
    assert m.paint_sequence({"Liver": 900, "Skin": 5000, "Bones": 3000, "Spleen": 300}, ["Skin", "Bones"]) == \
        ["Skin", "Bones", "Liver", "Spleen"]


def test_even_picks_and_choose_slices():
    assert m.even_picks(list(range(10)), 3) == [1, 5, 8] and m.even_picks([4, 7], 5) == [4, 7]
    assert m.even_picks([], 2) == [] and m.even_picks([1, 2], 0) == []
    cands = list(range(10))
    big = np.full(10, 500)
    tiny = np.zeros(10, int)
    tiny[8] = 60                                                   # a small structure on one slice only
    assert m.choose_slices(cands, {"Liver": big, "Adrenal Left": tiny}, 2, 50, 2, 4) == ([2, 7, 8], 1)
    assert m.choose_slices(cands, {"Liver": big, "Adrenal Left": tiny}, 2, 50, 2, 0) == ([2, 7], 0)
    assert m.choose_slices([], {"Liver": big}, 2, 50, 2, 4) == ([], 0)


def test_structure_boxes_objects_instances_and_failures():
    mk = np.zeros((20, 20), bool)
    mk[2:12, 3:9] = True
    assert m.structure_boxes(mk, 1, 16, 0.1) == ([[3.0, 2.0, 6.0, 10.0]], "ok")
    mk[15, 15] = True                                              # < 10% of the structure: box the main piece
    assert m.structure_boxes(mk, 1, 16, 0.1)[1] == "ok"
    mk[14:19, 12:19] = True                                        # a second large piece
    assert m.structure_boxes(mk, 1, 16, 0.1) == ([], "split")
    two, why = m.structure_boxes(mk, 2, 16, 0.1)                   # e.g. both gonads: two boxes, largest first
    assert why == "ok" and two == [[3.0, 2.0, 6.0, 10.0], [12.0, 14.0, 7.0, 5.0]]
    small = np.zeros((8, 8), bool)
    small[1:3, 1:3] = True
    assert m.structure_boxes(small, 1, 16, 0.1) == ([], "small")
    assert m.structure_boxes(np.zeros((4, 4), bool), 1, 1, 0.1) == ([], "absent")


def test_slice_region_votes_and_windows():
    regions = {"Liver": "abdomen", "Spleen": "abdomen", "Lung_L": "chest"}
    assert m.slice_region({"Liver": 100, "Spleen": 50, "Lung_L": 300, "Skin": 900}, regions) == ("abdomen", "Liver")
    assert m.slice_region({"Liver": 100, "Lung_L": 300}, regions) == ("chest", "Lung_L")        # tie: larger area
    assert m.slice_region({"Skin": 900, "Spinal Canal": 40}, regions) == (None, None)        # no voting structure
    w = [[40.0, 400.0], [50.0, 350.0]]
    lung = {"chest": [[-600.0, 1500.0]]}
    assert m.window_for("g", "p", "1.2", w, "chest", lung, 0.5) == m.window_for("g", "p", "1.2", w, "chest", lung, 0.5)
    assert {m.window_for("g", "p", str(i), w, "chest", lung, 1.0) for i in range(20)} == {(-600.0, 1500.0)}
    assert {m.window_for("g", "p", str(i), w, "chest", lung, 0.0) for i in range(40)} == {(40.0, 400.0), (50.0, 350.0)}
    assert {m.window_for("g", "p", str(i), w, "abdomen", lung, 1.0) for i in range(40)} <= {(40.0, 400.0), (50.0, 350.0)}


# ---- plausibility rules -------------------------------------------------------------------------------------------
def test_promiscuous_and_leaking_structures():
    pk = m.pair_key
    vol = {"Skin": 100.0, "Liver": 10.0, "Heart": 8.0, "Bones": 20.0, "Femoral Head Lef": 2.0, "Femoral Head Rig": 2.0,
           "Adrenal Left": 0.5}
    ov = {pk("Skin", "Liver"): 10.0, pk("Skin", "Heart"): 7.9, pk("Skin", "Adrenal Left"): 0.5,
          pk("Bones", "Femoral Head Lef"): 2.0, pk("Bones", "Femoral Head Rig"): 2.0, pk("Liver", "Heart"): 0.1}
    # a filled body outline covers Liver and Heart (the 0.5 mL adrenal is below min_ml); Bones holds both femoral heads
    assert m.promiscuous_structures(vol, ov, 0.5, 2, 1.0, set()) == ["Bones", "Skin"]
    nested = {("Femoral Head Lef", "Bones"), ("Femoral Head Rig", "Bones")}
    assert m.promiscuous_structures(vol, ov, 0.5, 2, 1.0, nested) == ["Skin"]
    assert m.promiscuous_structures(vol, ov, 0.5, 3, 1.0, nested) == []
    ov_gas = {pk("Lung_L", "Stomach"): 0.7, pk("Lung_L", "Large Intestine"): 0.4, pk("Lung_R", "Stomach"): 0.2,
              pk("Lung_R", "Liver"): 5.0}
    into = ["Stomach", "Large Intestine"]
    assert m.leaking(ov_gas, {"Lung_L", "Lung_R"}, ["Lung_L", "Lung_R"], into, 1.0) == ["Lung_L"]   # 0.7 + 0.4 mL
    assert m.leaking(ov_gas, {"Lung_R"}, ["Lung_L", "Lung_R"], into, 1.0) == []      # the liver is not gas-holding


def test_z_gap_and_region_order():
    z = np.arange(0.0, 14.0, 2.0)                                  # 7 slices, 2 mm apart
    assert m.largest_z_gap(np.array([0, 20, 20, 0, 0, 20, 0]), z, 16) == pytest.approx(6.0)
    assert m.largest_z_gap(np.array([0, 20, 20, 20, 5, 0, 0]), z, 16) == 0.0           # 5 px < min_px: no piece
    assert m.largest_z_gap(np.array([20, 20]), np.array([0.0, 50.0]), 16) == 0.0       # a gap of the series itself
    regions = {"Bladder": "pelvis", "Rectum": "pelvis", "Liver": "abdomen", "Spleen": "abdomen", "Lung_L": "chest"}
    zr = {"Lung_L": (100.0, 200.0, 150.0, 1000.0), "Bladder": (0.0, 50.0, 25.0, 10.0),
          "Rectum": (80.0, 120.0, 100.0, 10.0), "Liver": (60.0, 140.0, 90.0, 10.0), "Spleen": (90.0, 200.0, 160.0, 10.0)}
    assert m.region_order_violations(zr, regions, ["Lung_L", "Lung_R"]) == ["Rectum", "Spleen"]
    assert m.region_order_violations({k: v for k, v in zr.items() if k != "Lung_L"}, regions, ["Lung_L"]) == []


def test_wrong_side_airway_and_band_helpers():
    mk = np.zeros((48, 48), bool)
    mk[10:15, 30:35] = True                                        # x = 6..10 mm: centroid 8 mm left of x = 0
    mk[20:25, 10:15] = True                                        # x = -14..-10 mm: 12 mm right of the midline
    ipp = [-24.0, -24.0, 0.0]                                      # HFS, 1 mm pixels: column j centre at x = -24 + j
    pieces = m.piece_offsets(mk, 0.0, ipp, HFS, 1.0, 1.0)
    assert sorted(pieces) == [(25, -12.0), (25, 8.0)]
    crop = m.piece_offsets(mk[10:25, 10:35], 0.0, ipp, HFS, 1.0, 1.0, 1, (10, 10))
    assert sorted(crop) == sorted(pieces)                          # a bounding-box crop gives the same pieces
    assert m.wrong_side_px(pieces, 1.0, 5.0) == 25 and m.wrong_side_px(pieces, 1.0, 15.0) == 0   # a left structure
    assert m.wrong_side_px(pieces, -1.0, 5.0) == 25 and m.wrong_side_px([], 1.0, 0.0) == 0
    assert m.midline_only([(10, 3.0), (5, -4.0)], 15.0) and m.midline_only(pieces, 15.0)
    assert not m.midline_only(pieces, 10.0) and not m.midline_only([], 15.0)   # the -12 mm piece is a lateral one
    z = np.arange(0.0, 12.0, 2.0)                                  # 6 slices: z 0..10
    area = np.array([20, 20, 20, 20, 3, 20])
    # from the top down: slice 5 is midline-only, slice 4 has 3 px (< min_px, skipped), slice 3 is lateral: run ends
    assert m.top_run(np.array([0, 0, 1, 0, 0, 1], bool), area, z, 16).tolist() == [False] * 5 + [True]
    assert m.top_run(np.array([0, 0, 1, 1, 0, 1], bool), area, z, 16).tolist() == [False, False, True, True, True, True]
    assert not m.top_run(np.zeros(6, bool), area, z, 16).any()
    band_area = np.array([0, 20, 20, 20, 20, 20, 0])
    zz = np.arange(0.0, 14.0, 2.0)                                 # extent z 2..10: the top half is z >= 6
    assert m.label_band(band_area, zz, 0.5, 16).tolist() == [False, False, False, True, True, True, True]
    assert m.label_band(band_area, zz, 1.0, 16)[1:6].all()
    assert m.label_band(np.array([0, 5, 5, 0]), np.arange(4.0), 0.5, 16).tolist() == [False, False, True, True]
    assert not m.label_band(np.zeros(3, int), np.arange(3.0), 0.5, 16).any()
    assert m.band_limit(band_area, zz, 0.5, 16) == pytest.approx(6.0)
    assert m.band_limit(np.zeros(3, int), np.arange(3.0), 0.5, 16) is None
    assert m.label_band(band_area, zz, 0.5, 16, 8.0).tolist() == [False] * 4 + [True] * 3   # a shared (group) limit


# ---- synthetic end-to-end -----------------------------------------------------------------------------------------
NATIVES =["Liver", "Spleen", "Kidney Left", "Kidney Right", "Adrenal Left", "Prostate", "UteroCervix", "Lung_L",
           "Spinal Canal", "Skin", "Bones"]
REGIONS = {"Liver": "abdomen", "Spleen": "abdomen", "Kidney Left": "abdomen", "Kidney Right": "abdomen",
           "Adrenal Left": "abdomen", "Prostate": "pelvis", "UteroCervix": "pelvis", "Lung_L": "chest",
           "Spinal Canal": "abdomen"}
# patient LPS mm (x: + = patient left, y: + = posterior); edges between pixel centres (HFS pixel centre x = -24 + col)
ORGANS = {"Liver": [(-18.5, -16.5, -6.5, -2.5)], "Spleen": [(8.5, -6.5, 16.5, 3.5)],
          "Kidney Left": [(6.5, 4.5, 12.5, 10.5)], "Kidney Right": [(-13.5, 4.5, -7.5, 10.5)],
          "Adrenal Left": [(2.5, 0.5, 5.5, 3.5)], "Lung_L": [(4.5, -18.5, 14.5, -10.5)]}
EVERY_SLICE = {"Skin": [(-22.5, -22.5, 22.5, 22.5), (-20.5, -20.5, 20.5, 20.5)],      # outer + inner = 2-px shell
               "Bones": [(-4.5, 10.5, 3.5, 18.5)], "Spinal Canal": [(-2.5, 11.5, 1.5, 15.5)]}   # canal inside the bone
PELVIC = (-2.5, -10.5, 1.5, -6.5)
BOXES = {"Liver": [6.0, 8.0, 12.0, 14.0], "Spleen": [33.0, 18.0, 8.0, 10.0], "Kidney Left": [31.0, 29.0, 6.0, 6.0],
         "Kidney Right": [11.0, 29.0, 6.0, 6.0], "Adrenal Left": [27.0, 25.0, 3.0, 3.0], "Lung_L": [29.0, 6.0, 10.0, 8.0],
         "Spinal Canal": [22.0, 36.0, 4.0, 4.0], "Prostate": [22.0, 14.0, 4.0, 4.0], "UteroCervix": [22.0, 14.0, 4.0, 4.0]}
N_SLICES = 8
ORGAN_SLICES = range(1, 6)                                       # slice 0 and 6-7 hold only Skin, Bones, Spinal Canal


def _uid(*parts):
    return "1.2.826.0.1.3680043.98." + ".".join(str(p) for p in parts)


def _save(ds, path, sop_class, sop_uid):
    from pydicom.dataset import FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID = sop_class, sop_uid
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.file_meta = meta
    ds.SOPClassUID, ds.SOPInstanceUID = sop_class, sop_uid
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.save_as(path, enforce_file_format=True)


def _done(d, pid, modality, n):
    (d / ".done").write_text(json.dumps({"PatientID": pid, "SeriesDescription": modality, "Modality": modality,
                                         "ImageCount": n}))


def _patient(root, idx, iop=HFS, sex="M", rois=None, ref_other=False):
    """One toy patient: a 48 x 48 CT (1 mm pixels, 2 mm slices, files named against slice order) and an RTSTRUCT whose
    ROIs (name -> list of LPS rectangles drawn together on each slice) cover ORGAN_SLICES, or every slice for the
    EVERY_SLICE structures; a {slice index: rectangles} value draws exactly those slices."""
    from pydicom.dataset import Dataset
    from pydicom.uid import CTImageStorage, RTStructureSetStorage
    pid = f"Pediatric-CT-SEG-{idx:08X}"
    ct_uid, frame = _uid(idx, 1), _uid(idx, 2)
    ct_dir = root / pid / ct_uid
    x0 = -24.0 if iop == HFS else 23.0                           # column j centre at x = x0 + j (HFS) or x0 - j (FFS)
    sops = []
    for k in range(N_SLICES):
        z = 2.0 * k
        ds = Dataset()
        ds.Modality, ds.PatientID, ds.PatientSex = "CT", pid, sex
        ds.SeriesInstanceUID, ds.FrameOfReferenceUID = ct_uid, frame
        ds.ImagePositionPatient, ds.ImageOrientationPatient, ds.PixelSpacing = [x0, -24.0, z], iop, [1.0, 1.0]
        ds.Rows, ds.Columns, ds.SamplesPerPixel, ds.PhotometricInterpretation = 48, 48, 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
        ds.RescaleSlope, ds.RescaleIntercept = 1, -1024
        ds.PixelData = np.full((48, 48), 1064, np.uint16).tobytes()         # 40 HU
        sop = _uid(idx, 3, k)
        _save(ds, ct_dir / f"{N_SLICES - k:08d}.dcm", CTImageStorage, sop)
        sops.append((sop, z, k))
    _done(ct_dir, pid, "CT", N_SLICES)
    rs = Dataset()
    rs.Modality, rs.PatientID = "RTSTRUCT", pid
    rfr, st, se = Dataset(), Dataset(), Dataset()
    se.SeriesInstanceUID = _uid(idx, 9) if ref_other else ct_uid
    st.RTReferencedSeriesSequence = [se]
    rfr.FrameOfReferenceUID, rfr.RTReferencedStudySequence = frame, [st]
    rs.ReferencedFrameOfReferenceSequence = [rfr]
    roi_items, contour_items = [], []
    for num, (name, rects) in enumerate((rois or {}).items(), start=1):
        r = Dataset()
        r.ROINumber, r.ROIName, r.ReferencedFrameOfReferenceUID = num, name, frame
        roi_items.append(r)
        rc = Dataset()
        rc.ReferencedROINumber, rc.ContourSequence = num, []
        every = name in EVERY_SLICE or name in ("BODY",)
        for sop, z, k in sops:
            if isinstance(rects, dict):
                todo = rects.get(k, [])
            elif not rects or (not every and k not in ORGAN_SLICES):
                continue
            else:
                todo = rects
            for a, b, c, d in todo:
                cs, ref = Dataset(), Dataset()
                ref.ReferencedSOPInstanceUID = sop
                cs.ContourImageSequence = [ref]
                cs.ContourGeometricType, cs.NumberOfContourPoints = "CLOSED_PLANAR", 4
                cs.ContourData = [a, b, z, c, b, z, c, d, z, a, d, z]
                rc.ContourSequence.append(cs)
        contour_items.append(rc)
    rs.StructureSetROISequence, rs.ROIContourSequence = roi_items, contour_items
    rs_dir = root / pid / _uid(idx, 4)
    _save(rs, rs_dir / "00000001.dcm", RTStructureSetStorage, _uid(idx, 5))
    _done(rs_dir, pid, "RTSTRUCT", 1)
    return pid


def _entry(extra=None):
    args = {"root": "_fetch/tcia", "patient_glob": "Pediatric-CT-SEG-*",
            "roi_aliases": {"Lt Adrenal": "Adrenal Left"}, "ignore_rois": ["BODY"],
            "duplicate_rois": {"Lung_L1": "Lung_L"}, "sex_rules": {"Prostate": "M", "UteroCervix": "F"},
            "laterality_pairs": [["Kidney Left", "Kidney Right"]], "paint_first": ["Skin", "Bones"],
            "envelope_labels": ["Skin", "Bones"], "region_free_labels": ["Spinal Canal"],
            "midline_labels": ["Spinal Canal", "Skin"],
            "mask_only_labels": ["Skin", "Bones"], "speck_area": 4, "label_min_px": 4, "box_min_area": 4,
            "edge_slices_skip": 1, "min_area": 10, "max_slices": 3, "cover_area": 4, "min_class_slices": 1,
            "max_extra": 0, "ct_windows": [[40, 400]], "workers": 1, **(extra or {})}
    return {"id": "toy_pediatric_ct_seg", "source": {"download_group": "toy_pediatric_ct_seg"}, "adapter": "custom",
            "labels": [{"native": n, "target": n, "provenance": "x"} for n in NATIVES],
            "metadata": {"per_class_overrides": {n: {"body_part": r} for n, r in REGIONS.items()}},
            "split": {"use": ["train", "val"], "group_key": "patient_id"},
            "adapter_args": {"module": "data_engine.adapters.custom.pediatric_ct_seg", **args}}


def _toy_root(tmp_path):
    root = tmp_path / "_fetch" / "tcia"
    male = _patient(root, 1, rois={**EVERY_SLICE, **ORGANS, "Prostate": [PELVIC], "UteroCervix": [],
                                   "BODY": [(-23.5, -23.5, 23.5, 23.5)], "PTV": []})
    organs = {k: v for k, v in ORGANS.items() if k != "Adrenal Left"}
    female = _patient(root, 2, iop=FFS, sex="F", rois={**EVERY_SLICE, **organs, "Lt Adrenal": ORGANS["Adrenal Left"],
                                                       "Prostate": [PELVIC], "UteroCervix": [PELVIC]})
    swapped = _patient(root, 3, rois={**EVERY_SLICE, **ORGANS, "Kidney Left": ORGANS["Kidney Right"],
                                      "Kidney Right": ORGANS["Kidney Left"], "Lung_L1": ORGANS["Lung_L"]})
    other = _patient(root, 4, rois={**EVERY_SLICE, **ORGANS}, ref_other=True)
    lone = _patient(root, 5, rois={**EVERY_SLICE, **{k: v for k, v in ORGANS.items() if k != "Kidney Right"},
                                   "Kidney Left": ORGANS["Kidney Right"]})          # no partner, on the wrong side
    bad = root / "Pediatric-CT-SEG-0000000E" / _uid(14, 1)       # excluded: corrupt, must never be opened
    bad.mkdir(parents=True)
    (bad / "00000001.dcm").write_bytes(b"not dicom - must never be read")
    _done(bad, "Pediatric-CT-SEG-0000000E", "CT", 1)
    (root / "Pediatric-CT-SEG-0000000F" / _uid(15, 1)).mkdir(parents=True)     # unfinished download (no .done)
    return male, female, swapped, other, lone


def test_end_to_end_synthetic_dicom(tmp_path):
    pytest.importorskip("pydicom")
    from PIL import Image
    male, female, swapped, other, lone = _toy_root(tmp_path)
    st = Counter()
    entry = _entry({"exclude_patients": ["Pediatric-CT-SEG-0000000E"]})
    recs = list(iter_dataset(entry, tmp_path, stats=st, source="raw"))
    assert st["skip:excluded_patient"] == 1 and st["skip:series_download_incomplete"] == 1
    assert st["skip:rtstruct_references_other_series"] == 1 and st["invalid_records"] == 0
    assert st["roi_ignored:BODY"] == 1 and st["unknown_label:PTV"] == 1 and st["roi_alias_used:Lt Adrenal"] == 1
    assert st["roi_without_contours:UteroCervix"] == 1 and st["roi_without_contours:PTV"] == 0
    assert st[f"roi_dropped:sex_F:Prostate:{female}"] == 1
    assert st[f"roi_dropped:laterality:Kidney Left:{swapped}"] == 1 and st[f"roi_dropped:laterality:Kidney Right:{swapped}"] == 1
    assert st[f"roi_dropped_duplicate_versions:Lung_L:{swapped}"] == 1
    assert st[f"roi_dropped:midline:Kidney Left:{lone}"] == 1 and st["laterality_not_checked:Kidney Left|Kidney Right"] == 1
    assert {r["group"] for r in recs} == {male, female, swapped, lone} and len(recs) == 4 * 3
    for r in recs:
        assert r["official_split"] == "train" and r["split"] in ("train", "holdout") and r["size"] == [48, 48]
        # organs on z = 2..10 mm; z = 12 shows only the region-free canal (slice index follows the slice normal, which
        # points down for the feet-first patient: index 7 - k there)
        assert abs(r["slice_pos_mm"]) in (2.0, 6.0, 10.0)
        assert r["body_part"] == "abdomen" and r["labels"][0] == "Liver" and r["count"] is None
        assert r["relpath"].startswith(f"_fetch/tcia/{r['group']}/") and r["relpath"].endswith(".dcm")
        boxes = dict(zip(r["box_labels"], r["boxes"]))
        assert "Skin" not in boxes and "Bones" not in boxes and {"Skin", "Bones"} <= set(r["mask_labels"])
        want = {"Liver", "Spleen", "Lung_L", "Spinal Canal", "Adrenal Left", "Kidney Left", "Kidney Right"}
        if r["group"] == male:
            want |= {"Prostate"}
            assert r["rois_dropped"] == {} and r["display"] == "as_stored"
        elif r["group"] == female:
            want |= {"UteroCervix"}
            assert r["rois_dropped"] == {"Prostate": "sex_F"} and r["display"] == "fx" and r["image"].endswith("_fx.png")
        elif r["group"] == swapped:
            want -= {"Kidney Left", "Kidney Right", "Lung_L"}
            assert r["rois_dropped"] == {"Kidney Left": "laterality", "Kidney Right": "laterality"}
        else:
            want -= {"Kidney Left", "Kidney Right"}
            assert r["rois_dropped"] == {"Kidney Left": "midline"}
        assert set(boxes) == want and set(r["mask_labels"]) == want | {"Skin", "Bones"}
        for name in want:                                        # radiological display whatever the orientation
            assert boxes[name] == BOXES[name], (r["group"], name)
        lm = np.asarray(Image.open(r["mask"]))
        vals = {lab: int(v) for v, lab in r["mask_values"].items()}
        assert set(np.unique(lm)) - {0} == set(vals.values())
        assert (lm[36:40, 22:26] == vals["Spinal Canal"]).all()   # painted over the bone that contains it
        assert lm[35, 20] == vals["Bones"] and lm[2, 2] == vals["Skin"] and lm[5, 5] == 0    # shell, then inside
        assert (lm[8:22, 6:18] == vals["Liver"]).all()
        img = np.asarray(Image.open(r["image"]))
        assert img.shape == (48, 48) and int(img[0, 0]) == round((40 - (40 - 200)) / 400 * 255)
    # rendering is cached and deterministic
    again = list(iter_dataset(entry, tmp_path, stats=Counter(), source="raw"))
    assert [(r["relpath"], r["image"], r["boxes"], r["split"]) for r in again] == \
        [(r["relpath"], r["image"], r["boxes"], r["split"]) for r in recs]
    # without region_free_labels the neck-like slice at z = 12 (canal only) becomes a candidate and takes the canal's
    # region
    loose = list(iter_dataset(_entry({"exclude_patients": ["Pediatric-CT-SEG-0000000E"], "region_free_labels": []}),
                              tmp_path, stats=Counter(), source="raw"))
    neck = [r for r in loose if abs(r["slice_pos_mm"]) == 12.0]
    assert neck and all(r["labels"][0] == "Spinal Canal" for r in neck)


def test_holdout_namespace_and_mirrored_groups(tmp_path):
    pytest.importorskip("pydicom")
    male, female, swapped, _, lone = _toy_root(tmp_path)
    st = Counter()
    recs = list(iter_dataset(_entry({"exclude_patients": ["Pediatric-CT-SEG-0000000E"], "holdout_namespace": "shared_ns",
                                     "holdout_frac": 0.5, "holdout_groups": {male: "s0001"}}),
                             tmp_path, stats=st, source="raw"))
    side = lambda g: Context({"id": "shared_ns"}, tmp_path, tmp_path, {"holdout_frac": 0.5}).assign(g)   # noqa: E731
    for r in recs:
        assert r["group"] in (male, female, swapped, lone)        # the group stays the patient
        assert r["split"] == side("s0001" if r["group"] == male else r["group"])
    assert st["holdout_mirrored_patients"] == 1
    with pytest.raises(AdapterError, match="holdout_namespace"):
        list(iter_dataset(_entry({"holdout_groups": {male: "s0001"}}), tmp_path, stats=Counter(), source="raw"))


def test_params_reject_inconsistent_args(tmp_path):
    (tmp_path / "_fetch" / "tcia").mkdir(parents=True)

    def run(extra):
        return list(iter_dataset(_entry(extra), tmp_path, stats=Counter(), source="raw"))
    with pytest.raises(AdapterError, match="unknown natives"):
        run({"region_free_labels": ["Spinal Cord"]})
    with pytest.raises(AdapterError, match="raw ROI name"):
        run({"ignore_rois": ["Liver"]})
    with pytest.raises(AdapterError, match="map to natives"):
        run({"roi_aliases": {"Lt Adrenal": "Left Adrenal Gland"}})
    with pytest.raises(AdapterError, match="laterality_pairs"):
        run({"laterality_pairs": [["Kidney Left"]]})
    with pytest.raises(AdapterError, match="region_windows"):
        run({"region_windows": {"head": [[40, 80]]}})
    with pytest.raises(AdapterError, match="max_wrong_side_frac"):
        run({"max_wrong_side_frac": 1.0})
    with pytest.raises(AdapterError, match="label_band_frac"):
        run({"label_band_frac": {"Liver": 0.0}})
    with pytest.raises(AdapterError, match="unknown natives"):
        run({"label_band_frac": {"Femoral Head Lef": 0.5}})            # not a native of this toy entry
    with pytest.raises(AdapterError, match="airway_labels"):
        run({"airway_labels": ["Lung_L"], "midline_labels": []})
    with pytest.raises(AdapterError, match="nested_ok"):
        run({"nested_ok": [["Liver"]]})
    with pytest.raises(AdapterError, match="label_band_groups"):
        run({"label_band_frac": {"Liver": 0.5}, "label_band_groups": [["Liver", "Spleen"]]})


# ---- synthetic end-to-end: plausibility rules, label band and airway slices -----------------------------------------
NATIVES2 = ["Liver", "Spleen", "Kidney Left", "Kidney Right", "Stomach", "Lung_L", "Lung_R", "Rectum", "Prostate",
            "Gonads", "Femoral Head Lef", "Femoral Head Rig", "Spinal Canal", "Skin", "Bones"]
REGIONS2 = {"Liver": "abdomen", "Spleen": "abdomen", "Kidney Left": "abdomen", "Kidney Right": "abdomen",
            "Stomach": "abdomen", "Lung_L": "chest", "Lung_R": "chest", "Rectum": "pelvis", "Prostate": "pelvis",
            "Gonads": "pelvis", "Femoral Head Lef": "pelvis", "Femoral Head Rig": "pelvis", "Spinal Canal": "abdomen"}
LUNG_R = (-14.5, -18.5, -4.5, -10.5)
TRACHEA = (-2.5, -8.5, 1.5, -4.5)                                # centroid on the midline (spinal canal x = -0.5)
FEMORAL_HEAD = (6.5, -6.5, 12.5, -0.5)                           # inside the second Bones rectangle of patient 7
FEMORAL_HEAD_R = (-12.5, 2.5, -6.5, 8.5)                         # inside the third one (patient's right)


def _entry2(extra=None):
    args = {"root": "_fetch/tcia", "patient_glob": "Pediatric-CT-SEG-*", "sex_rules": {"Prostate": "M"},
            "laterality_pairs": [["Kidney Left", "Kidney Right"], ["Lung_L", "Lung_R"],
                                 ["Femoral Head Lef", "Femoral Head Rig"]],
            "midline_labels": ["Spinal Canal", "Skin"], "region_free_labels": ["Spinal Canal"],
            "paint_first": ["Skin", "Bones"], "envelope_labels": ["Skin", "Bones"], "mask_only_labels": ["Skin", "Bones"],
            "speck_area": 4, "label_min_px": 4, "box_min_area": 4, "edge_slices_skip": 1, "min_area": 10,
            "max_slices": 3, "cover_area": 4, "min_class_slices": 1, "max_extra": 0, "ct_windows": [[40, 400]],
            "workers": 1, "max_wrong_side_frac": 0.04, "wrong_side_margin_mm": 3,
            "nested_ok": [["Femoral Head Lef", "Bones"], ["Femoral Head Rig", "Bones"], ["Spinal Canal", "Bones"]],
            "label_band_groups": [["Femoral Head Lef", "Femoral Head Rig"]],
            "promiscuous": {"frac": 0.5, "n": 2, "min_ml": 0.1}, "leak_labels": ["Lung_L", "Lung_R"],
            "leak_into": ["Stomach"], "leak_min_ml": 0.1, "z_gap_mm": 5, "z_gap_ok": ["Gonads"],
            "order_reference": ["Lung_L", "Lung_R"], "label_band_frac": {"Femoral Head Lef": 0.5, "Femoral Head Rig": 0.5},
            "airway_labels": ["Lung_L", "Lung_R"], "airway_midline_mm": 4, **(extra or {})}
    return {"id": "toy_pcs_rules", "source": {"download_group": "toy_pcs_rules"}, "adapter": "custom",
            "labels": [{"native": n, "target": n, "provenance": "x"} for n in NATIVES2],
            "metadata": {"per_class_overrides": {n: {"body_part": r} for n, r in REGIONS2.items()}},
            "split": {"use": ["train", "val"], "group_key": "patient_id"},
            "adapter_args": {"module": "data_engine.adapters.custom.pediatric_ct_seg", **args}}


def _rules_root(tmp_path):
    root = tmp_path / "_fetch" / "tcia"
    base = {**EVERY_SLICE, "Liver": ORGANS["Liver"]}
    pats = {
        "filled_skin": _patient(root, 1, rois={**base, "Skin": [(-22.5, -22.5, 22.5, 22.5)], "Spleen": ORGANS["Spleen"],
                                               "Kidney Left": ORGANS["Kidney Left"],
                                               "Kidney Right": ORGANS["Kidney Right"]}),
        "leak": _patient(root, 2, rois={**base, "Lung_L": ORGANS["Lung_L"], "Stomach": [(8.5, -14.5, 16.5, -6.5)]}),
        "z_gap": _patient(root, 3, rois={**base, "Spleen": {k: ORGANS["Spleen"] for k in (1, 2, 5)},
                                         "Gonads": {1: [PELVIC], 4: [PELVIC]}}),
        "order": _patient(root, 4, rois={**base, "Lung_L": {k: ORGANS["Lung_L"] for k in (3, 4, 5)},
                                         "Rectum": {4: [PELVIC], 5: [PELVIC]}, "Prostate": {1: [PELVIC], 2: [PELVIC]}}),
        # the right piece is 10 mm right of the midline, while the whole ROI's centroid still lies left of it
        "both_sides": _patient(root, 5, rois={**base, "Kidney Left": [(6.5, 4.5, 14.5, 12.5), (-13.5, 4.5, -7.5, 10.5)]}),
        "airway": _patient(root, 6, rois={**EVERY_SLICE, "Spleen": ORGANS["Spleen"],
                                          "Lung_R": {3: [LUNG_R], 4: [LUNG_R], 5: [TRACHEA], 6: [TRACHEA]}}),
        "band": _patient(root, 7, rois={**base, "Bones": EVERY_SLICE["Bones"] + [(4.5, -8.5, 14.5, 1.5),
                                                                                  (-14.5, 0.5, -4.5, 10.5)],
                                        "Femoral Head Lef": [FEMORAL_HEAD],
                                        "Femoral Head Rig": {k: [FEMORAL_HEAD_R] for k in (3, 4, 5)}}),
    }
    return pats


def test_end_to_end_plausibility_rules(tmp_path):
    pytest.importorskip("pydicom")
    from PIL import Image
    pats = _rules_root(tmp_path)
    st = Counter()
    recs = list(iter_dataset(_entry2(), tmp_path, stats=st, source="raw"))
    assert st["invalid_records"] == 0
    by = {name: [r for r in recs if r["group"] == pid] for name, pid in pats.items()}
    assert all(len(v) == 3 for v in by.values()), {k: len(v) for k, v in by.items()}
    expect_dropped = {"filled_skin": {"Skin": "promiscuous"}, "leak": {"Lung_L": "leak"}, "z_gap": {"Spleen": "z_gap"},
                      "order": {"Rectum": "region_order"}, "both_sides": {"Kidney Left": "wrong_side"},
                      "airway": {}, "band": {}}
    for name, pid in pats.items():
        for native, why in expect_dropped[name].items():
            assert st[f"roi_dropped:{why}:{native}:{pid}"] == 1, (name, native)
        for r in by[name]:
            assert r["rois_dropped"] == expect_dropped[name], name
            gone = set(expect_dropped[name])
            assert not gone & (set(r["labels"]) | set(r["mask_labels"]) | set(r["box_labels"])), name
    assert st["region_order_not_checked"] >= 1                      # e.g. the leak patient: its only lung was dropped
    assert any("Gonads" in r["mask_labels"] for r in by["z_gap"])  # z_gap_ok: one ROI for two organs keeps its gap
    assert all("Prostate" in r["mask_labels"] for r in by["order"] if r["slice_pos_mm"] <= 4.0)
    assert any(r["slice_pos_mm"] <= 4.0 for r in by["order"])
    assert any("Stomach" in r["mask_labels"] for r in by["leak"])
    # airway: the two midline-only top slices of Lung_R (the trachea) stay unlabelled; the lateral slices keep it
    assert st["airway_slices:Lung_R"] == 2 and st["patients_with_airway_slices:Lung_R"] == 1
    for r in by["airway"]:
        if r["slice_pos_mm"] >= 10.0:
            assert r["rois_unlabelled"] == {"Lung_R": "airway"} and "Lung_R" not in r["mask_labels"]
        elif r["slice_pos_mm"] >= 6.0:
            assert "Lung_R" in r["mask_labels"] and r["rois_unlabelled"] == {}
    assert {r["slice_pos_mm"] for r in by["airway"]} >= {6.0, 10.0}
    # label band: the left femoral head spans z 2..10 mm (own limit z >= 6), the right one z 6..10 (own limit z >= 8);
    # as a label_band_groups pair both are labelled down to the higher limit (z >= 8); below, Bones shows through
    assert (st["band_slices_in:Femoral Head Lef"], st["band_slices_out:Femoral Head Lef"]) == (2, 3)
    assert (st["band_slices_in:Femoral Head Rig"], st["band_slices_out:Femoral Head Rig"]) == (2, 1)
    heads = {"Femoral Head Lef": (slice(18, 24), slice(31, 37), [31.0, 18.0, 6.0, 6.0]),
             "Femoral Head Rig": (slice(27, 33), slice(12, 18), [12.0, 27.0, 6.0, 6.0])}
    seen = set()
    for r in by["band"]:
        lm = np.asarray(Image.open(r["mask"]))
        vals = {lab: int(v) for v, lab in r["mask_values"].items()}
        z = r["slice_pos_mm"]
        for name, (rows, cols, box) in heads.items():
            contoured = z <= 10.0 and (name == "Femoral Head Lef" or z >= 6.0)
            if not contoured:
                assert name not in r["mask_labels"] and name not in r["rois_unlabelled"]
            elif z >= 8.0:
                assert dict(zip(r["box_labels"], r["boxes"]))[name] == box and (lm[rows, cols] == vals[name]).all()
                assert name not in r["rois_unlabelled"]
                seen.add(f"{name}:in")
            else:
                assert name not in r["mask_labels"] + r["box_labels"] + r["labels"]
                assert r["rois_unlabelled"][name] == "below_band" and (lm[rows, cols] == vals["Bones"]).all()
                seen.add(f"{name}:below")
    assert seen == {"Femoral Head Lef:in", "Femoral Head Lef:below", "Femoral Head Rig:in", "Femoral Head Rig:below"}
    assert st["slices_below_band:Femoral Head Lef"] == 2 and st["slices_below_band:Femoral Head Rig"] == 1
    # each head on its own: the left one is labelled down to its own limit z >= 6
    st1 = Counter()
    own = [r for r in iter_dataset(_entry2({"label_band_groups": []}), tmp_path, stats=st1, source="raw")
           if r["group"] == pats["band"]]
    assert (st1["band_slices_in:Femoral Head Lef"], st1["band_slices_out:Femoral Head Lef"]) == (3, 2)
    assert any("Femoral Head Lef" in r["mask_labels"] and "Femoral Head Rig" in r["rois_unlabelled"] for r in own)
    # without nested_ok, Bones of patient 7 (holding both femoral heads and the spinal canal) is a promiscuous
    # structure; elsewhere it holds only the canal (one structure)
    st2 = Counter()
    list(iter_dataset(_entry2({"nested_ok": []}), tmp_path, stats=st2, source="raw"))
    assert st2[f"roi_dropped:promiscuous:Bones:{pats['band']}"] == 1
    assert not any(k.startswith("roi_dropped:promiscuous:Bones:") and not k.endswith(pats["band"]) for k in st2)
