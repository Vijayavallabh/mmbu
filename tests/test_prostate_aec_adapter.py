"""Prostate-Anatomical-Edge-Cases adapter: even-odd rasterisation, DICOM geometry, contour placement, mask cleanup,
display flips, prosthesis / laterality checks, slice selection, boxes, and a tiny synthetic DICOM end-to-end run
(head-first and feet-first patients, a hip-implant femoral ROI, unknown and ignored ROI names, an excluded patient whose
corrupt files must never be read, an unfinished download and a structure set referencing another series); the femoral
head label band; the patient-level hash sweep (contoured slices, orientations, rendering identical to the adapter's,
reference hits in another orientation, refusal without every reference set)."""
import json
from collections import Counter

import numpy as np
import pytest

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import prostate_aec as m

HFS = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
FFS = [-1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
NATIVES = ["Prostate", "Bladder", "Rectum", "Femur_Head_L", "Femur_Head_R"]


def _square(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


# ---- rasterisation ------------------------------------------------------------------------------------------------
def test_rasterize_pixel_centres_and_top_left_rule():
    lm = m.rasterize_even_odd([_square(1, 1, 4, 4)], (6, 6))
    assert lm.sum() == 9 and lm[1:4, 1:4].all()                 # centres 1, 2, 3 in both axes; 4 is on the right edge
    half = m.rasterize_even_odd([_square(0.5, 0.5, 2.5, 2.5)], (4, 4))
    assert half.sum() == 4 and half[1:3, 1:3].all()
    assert m.rasterize_even_odd([_square(1, 1, 1.4, 1.4)], (4, 4)).sum() == 1      # centre (1, 1) on the top-left corner
    assert not m.rasterize_even_odd([_square(1.1, 1.1, 1.4, 1.4)], (4, 4)).any()   # no pixel centre inside


def test_rasterize_even_odd_holes_islands_and_clipping():
    outer, inner = _square(0, 0, 10, 10), _square(3, 3, 7, 7)
    ring = m.rasterize_even_odd([outer, inner[::-1]], (12, 12))  # nested contour = hole, whatever its orientation
    assert ring.sum() == 100 - 16 and not ring[3:7, 3:7].any() and ring[0, 0] and ring[9, 9]
    two = m.rasterize_even_odd([_square(0, 0, 2, 2), _square(5, 5, 7, 7)], (8, 8))
    assert two.sum() == 8
    clip = m.rasterize_even_odd([_square(-5, -5, 3, 3)], (6, 6))   # parts outside the grid are dropped
    assert clip.sum() == 9 and clip[:3, :3].all()
    tri = m.rasterize_even_odd([np.array([[0, 0], [40, 0], [0, 40]], float)], (50, 50))
    assert abs(int(tri.sum()) - 800) <= 41                       # area 800 px, error at most one edge's length
    assert not m.rasterize_even_odd([np.array([[1, 1], [3, 3]], float)], (4, 4)).any()


def test_to_pixels_and_inverse_with_reduction():
    pts = np.array([[-20.0, -10.0, 5.0], [-19.0, -9.0, 5.0], [0.0, 0.0, 5.0]])
    px = m.to_pixels(pts, [-20.0, -10.0, 5.0], HFS, row_sp=0.5, col_sp=0.5)
    assert np.allclose(px, [[0, 0], [2, 2], [40, 20]])
    px2 = m.to_pixels(pts, [-20.0, -10.0, 5.0], HFS, row_sp=0.5, col_sp=0.5, factor=2)
    assert np.allclose(px2, [[-0.25, -0.25], [0.75, 0.75], [19.75, 9.75]])     # output pixel k = input 2k .. 2k + 1
    assert m.pixel_x_mm(19.75, 9.75, [-20.0, -10.0, 5.0], HFS, 0.5, 0.5, factor=2) == pytest.approx(0.0)
    ffs = m.to_pixels(np.array([[10.0, 0.0, 0.0]]), [20.0, 0.0, 0.0], FFS, 1.0, 1.0)
    assert np.allclose(ffs, [[10, 0]])                            # rows run toward the patient's right
    assert m.pixel_x_mm(10, 0, [20.0, 0.0, 0.0], FFS, 1.0, 1.0) == pytest.approx(10.0)


def test_place_contour_by_reference_or_plane():
    normal = m.slice_normal(HFS)
    pos = np.array([0.0, 2.0, 4.0])
    sops = {"a": 0, "b": 1, "c": 2}
    on2 = np.array([[0, 0, 2.0], [1, 0, 2.0], [1, 1, 2.0]])
    assert m.place_contour(on2, normal, pos, sops, ["b"], 0.2) == (1, "sop")
    assert m.place_contour(on2, normal, pos, sops, [], 0.2) == (1, "position")
    assert m.place_contour(on2, normal, pos, sops, ["zz"], 0.2) == (1, "position")     # unknown reference
    assert m.place_contour(on2, normal, pos, sops, ["c"], 0.2) == (None, "off_named_slice")
    assert m.place_contour(on2 + [0, 0, 1.0], normal, pos, sops, [], 0.2) == (None, "off_plane")
    tilted = np.array([[0, 0, 2.0], [1, 0, 2.5], [1, 1, 2.0]])
    assert m.place_contour(tilted, normal, pos, sops, ["b"], 0.2) == (None, "not_planar")


def test_ct_geometry_helpers():
    assert m.reduce_factor((1024, 1024), 512) == 2 and m.reduce_factor((512, 512), 512) == 1
    assert m.reduce_factor((600, 400), 512) == 2 and m.reduce_factor((512, 512), 0) == 1
    a = np.arange(16, dtype=float).reshape(4, 4)
    assert np.allclose(m.block_mean(a, 2), [[2.5, 4.5], [10.5, 12.5]]) and m.block_mean(a, 1) is a
    assert m.display_flips(HFS) == (False, False) and m.display_flips(FFS) == (True, False)
    assert m.display_flips([-1, 0, 0, 0, -1, 0]) == (True, True) and m.display_flips([1, 0, 0, 0, -1, 0]) == (False, True)
    assert m.display_flips([1, 0, 0, 0, 0, -1]) is None                    # coronal
    assert m.display_tag(True, True) == "_rot180" and m.display_tag(False, False) == ""
    b = np.array([[1, 2], [3, 4]])
    assert m.flip(b, True, False).tolist() == [[2, 1], [4, 3]] and m.flip(b, True, True).tolist() == [[4, 3], [2, 1]]


def test_clean_mask_specks_and_small_holes():
    mk = np.zeros((12, 12), bool)
    mk[1:9, 1:9] = True
    mk[4, 4] = False                                              # 1-px hole: filled
    mk[10, 10] = True                                             # 1-px speck: removed
    out, removed, filled = m.clean_mask(mk, 4)
    assert (removed, filled) == (1, 1) and out[4, 4] and not out[10, 10] and out.sum() == 64
    big = np.ones((10, 10), bool)
    big[3:7, 3:7] = False                                         # 16-px hole kept (>= min px)
    big[:, 0] = False                                             # background touching the border is not a hole
    out2, _, filled2 = m.clean_mask(big, 4)
    assert filled2 == 0 and not out2[3:7, 3:7].any() and not out2[:, 0].any()
    assert m.clean_mask(mk, 1)[0] is mk


# ---- checks, slices, boxes ----------------------------------------------------------------------------------------
def test_prosthesis_and_laterality_rules():
    assert m.is_prosthesis(170, 1000, 0.0, 0.1, 2.0)            # encloses the implant (17% metal)
    assert m.is_prosthesis(9, 1000, 23.0, 0.1, 2.0)             # wraps the implant: metal sits in its holes
    assert not m.is_prosthesis(50, 1000, 0.0, 0.1, 2.0)         # fixation screws in a native head (5%) are kept
    assert not m.is_prosthesis(0, 0, 0.0, 0.1, 2.0)
    assert m.laterality_ok(80.0, -80.0) is True and m.laterality_ok(-80.0, 80.0) is False
    assert m.laterality_ok(None, 3.0) is None


def test_even_picks_and_select_slices():
    assert m.even_picks(list(range(10)), 3) == [1, 5, 8] and m.even_picks([4, 7], 5) == [4, 7]
    assert m.even_picks([], 2) == [] and m.even_picks([1, 2], 0) == []
    pro = np.zeros(30, int)
    pro[10:20] = 200
    fem = np.zeros(30, int)
    fem[5:25] = 500
    # prostate targets 11, 13, 16, 18: 13 and 18 lie within 3 slices of a chosen prostate slice; femur targets 7, 12,
    # 17, 22: 12 and 17 lie within 3 slices of chosen slices that show the femur
    got = m.select_slices({"Prostate": pro, "Femur_Head_L": fem},
                          [("Prostate", 100, 4), ("Femur_Head_L", 300, 4)], gap=3)
    assert got == [7, 11, 16, 22]
    assert m.select_slices({"Prostate": pro}, [("Prostate", 100, 4)], gap=1) == [11, 13, 16, 18]
    assert m.select_slices({"Prostate": pro}, [("Prostate", 300, 3)], gap=1) == []


def test_structure_box_one_box_per_organ():
    mk = np.zeros((20, 20), bool)
    mk[2:12, 3:9] = True
    assert m.structure_box(mk, 16, 0.1) == ([3.0, 2.0, 6.0, 10.0], "ok")
    mk[15, 15] = True                                             # a 1-px piece (< 10% of the ROI): box the main piece
    assert m.structure_box(mk, 16, 0.1)[1] == "ok"
    mk[14:19, 12:19] = True                                       # a second big piece (femoral head + trochanter)
    assert m.structure_box(mk, 16, 0.1) == (None, "split")
    small = np.zeros((8, 8), bool)
    small[1:3, 1:3] = True
    assert m.structure_box(small, 16, 0.1) == (None, "small")
    assert m.structure_box(np.zeros((4, 4), bool), 1, 0.1) == (None, "absent")


def test_window_is_seeded_per_slice():
    w = [[40.0, 400.0], [50.0, 350.0]]
    assert m.window_for("g", "Prostate-AEC-001", "1.2.3", w) == m.window_for("g", "Prostate-AEC-001", "1.2.3", w)
    assert {m.window_for("g", "p", str(i), w) for i in range(40)} == {(40.0, 400.0), (50.0, 350.0)}


def test_window_u8_maps_the_window_to_0_255():
    hu = np.array([[-200.0, -160.0, 40.0], [240.0, 300.0, 39.0]], np.float32)
    assert m.window_u8(hu, (40, 400)).tolist() == [[0, 0, 128], [255, 255, 127]]


def test_label_band_boundaries():
    z = np.array([0.0, 2.0, 4.0, 6.0, 8.0, 10.0])
    present = np.array([False, True, True, True, True, False])         # ROI on z 2..8: superior extent z 8
    ok = m.label_band(z, present, 4.0)
    assert ok.tolist() == [False, False, True, True, True, True]        # 8 - z <= 4 (z 10 holds no ROI anyway)
    assert m.label_band(z[::-1], present[::-1], 4.0).tolist() == ok[::-1].tolist()    # any slice order
    assert m.label_band(z, present, 6.0)[1]                            # exactly band_mm below the top: inside
    assert not m.label_band(z, np.zeros(6, bool), 4.0).any()


def test_orient_gives_the_eight_flips_and_rotations():
    a = np.arange(6).reshape(2, 3)
    outs = {n: m.orient(a, n) for n in m.ORIENTATIONS}
    assert outs["displayed"].tolist() == a.tolist() and outs["rot90"].tolist() == np.rot90(a).tolist()
    assert outs["fx"].tolist() == a[:, ::-1].tolist() and outs["transpose"].tolist() == a.T.tolist()
    assert len({(o.shape, o.tobytes()) for o in outs.values()}) == 8 and all(o.flags.c_contiguous for o in outs.values())
    with pytest.raises(ValueError):
        m.orient(a, "skew")


def test_contoured_slices_any_roi_any_type():
    ix = {"slices": [{"sop": f"s{k}", "pos": 2.0 * k} for k in range(6)], "iop": HFS}

    def pts(z):
        return np.array([[0, 0, z], [1, 0, z], [1, 1, z]], float)
    rs = {"contours": {1: [{"type": "CLOSED_PLANAR", "points": pts(2.0), "sops": ["s1"]}],
                       2: [{"type": "POINT", "points": pts(6.1), "sops": []}],                 # nearest plane: slice 3
                       3: [{"type": "CLOSED_PLANAR", "points": pts(8.0), "sops": ["s0"]}]}}    # named slice and plane
    assert m.contoured_slices(rs, ix) == [0, 1, 3, 4]


# ---- synthetic end-to-end -----------------------------------------------------------------------------------------
RECTS = {  # patient LPS mm (x: + = patient left, y: + = posterior), edges between pixel centres; bladder and prostate
    # overlap on two rows, as clinical contours do at the bladder neck
    "Bladder": (-6.5, -14.5, 5.5, -4.5), "Prostate": (-4.5, -6.5, 3.5, -0.5), "Rectum": (-4.5, 1.5, 3.5, 7.5),
    "Femur_Head_L": (9.5, -6.5, 17.5, 1.5), "Femur_Head_R": (-18.5, -6.5, -10.5, 1.5)}


def _uid(*parts):
    return "1.2.826.0.1.3680043.99." + ".".join(str(p) for p in parts)


def _save(ds, path, sop_class, sop_uid):
    from pydicom.dataset import FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = sop_class
    meta.MediaStorageSOPInstanceUID = sop_uid
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.file_meta = meta
    ds.SOPClassUID, ds.SOPInstanceUID = sop_class, sop_uid
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.save_as(path, enforce_file_format=True)


def _done(d, pid, modality, n):
    (d / ".done").write_text(json.dumps({"PatientID": pid, "SeriesDescription": "x", "Modality": modality, "ImageCount": n}))


def _patient(root, idx, iop=HFS, implant_right=False, extra_rois=(), ref_other=False, z_count=6, rects=None,
             texture_seed=None):
    """One toy patient: a 48 x 48 CT (1 mm pixels, 2 mm slices) and an RTSTRUCT with the five ROIs on every slice
    (rects: ROI name -> LPS rectangle, default RECTS). texture_seed: add smooth +-150 HU texture, different per patient
    seed and slice, so that renderings of different slices hash apart."""
    from pydicom.dataset import Dataset
    from pydicom.uid import CTImageStorage, RTStructureSetStorage
    from scipy import ndimage
    pid = f"Prostate-AEC-{idx:03d}"
    ct_uid, frame = _uid(idx, 1), _uid(idx, 2)
    ct_dir = root / pid / ct_uid
    x0 = -24.0 if iop == HFS else 23.0                       # pixel (column j) centre at x = x0 + j (HFS) or x0 - j (FFS)
    sops = []
    for k in range(z_count):
        z = 2.0 * k
        hu = np.full((48, 48), 40.0)
        if texture_seed is not None:
            noise = ndimage.gaussian_filter(np.random.default_rng([texture_seed, k]).normal(size=(48, 48)), 3)
            hu += 150.0 * noise / np.abs(noise).max()
        if implant_right:
            hu[18:26, 6:14] = 3000.0                          # a hip implant filling the Femur_Head_R ROI (HFS grid)
        if iop == FFS:
            hu = hu[:, ::-1]                                  # stored with columns toward the patient's right
        ds = Dataset()
        ds.Modality, ds.PatientID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = "CT", pid, ct_uid, frame
        ds.ImagePositionPatient, ds.ImageOrientationPatient, ds.PixelSpacing = [x0, -24.0, z], iop, [1.0, 1.0]
        ds.Rows, ds.Columns, ds.SamplesPerPixel, ds.PhotometricInterpretation = 48, 48, 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
        ds.RescaleSlope, ds.RescaleIntercept, ds.InstanceNumber = 1, -1000, k + 1
        ds.PixelData = (hu + 1000).astype(np.uint16).tobytes()
        sop = _uid(idx, 3, k)
        _save(ds, ct_dir / f"{(z_count - k):08d}.dcm", CTImageStorage, sop)       # file order is not slice order
        sops.append((sop, z))
    _done(ct_dir, pid, "CT", z_count)
    rs = Dataset()
    rs.Modality, rs.PatientID = "RTSTRUCT", pid
    rfr, st, se = Dataset(), Dataset(), Dataset()
    se.SeriesInstanceUID = _uid(idx, 9) if ref_other else ct_uid
    st.RTReferencedSeriesSequence = [se]
    rfr.FrameOfReferenceUID, rfr.RTReferencedStudySequence = frame, [st]
    rs.ReferencedFrameOfReferenceSequence = [rfr]
    rois, conts = [], []
    for num, (name, rect) in enumerate(list((rects or RECTS).items()) + list(extra_rois), start=1):
        r = Dataset()
        r.ROINumber, r.ROIName, r.ReferencedFrameOfReferenceUID = num, name, frame
        rois.append(r)
        rc = Dataset()
        rc.ReferencedROINumber, rc.ContourSequence = num, []
        for sop, z in sops:
            a, b, c, d = rect
            cs, ref = Dataset(), Dataset()
            ref.ReferencedSOPInstanceUID = sop
            cs.ContourImageSequence = [ref]
            cs.ContourGeometricType, cs.NumberOfContourPoints = "CLOSED_PLANAR", 4
            cs.ContourData = [a, b, z, c, b, z, c, d, z, a, d, z]
            rc.ContourSequence.append(cs)
        conts.append(rc)
    rs.StructureSetROISequence, rs.ROIContourSequence = rois, conts
    rs_dir = root / pid / _uid(idx, 4)
    _save(rs, rs_dir / "00000001.dcm", RTStructureSetStorage, _uid(idx, 5))
    _done(rs_dir, pid, "RTSTRUCT", 1)
    return pid


def _entry(extra=None):
    args = {"root": "_fetch/tcia", "mask_values": {1: "Prostate", 2: "Bladder", 3: "Rectum", 4: "Femur_Head_L",
                                                   5: "Femur_Head_R"},
            "ignore_rois": ["BODY"], "paint_order": ["Bladder", "Femur_Head_L", "Femur_Head_R", "Rectum", "Prostate"],
            "metal_check_rois": ["Femur_Head_L", "Femur_Head_R"], "metal_hu": 2000, "metal_max_frac": 0.1,
            "metal_hole_cc": 2.0, "max_extent_mm": {"Femur_Head_L": 120, "Femur_Head_R": 120},
            "class_priority": ["Prostate", "Rectum", "Bladder", "Femur_Head_L", "Femur_Head_R"],
            "slices_per_class": {n: 2 for n in NATIVES}, "class_min_mm2": {n: 20 for n in NATIVES},
            "min_gap_mm": 2.0, "speck_area": 4, "box_min_area": 4, "max_outside_frac": 0.1, "ct_windows": [[40, 400]],
            "workers": 1, **(extra or {})}
    return {"id": "toy_prostate_aec", "source": {"download_group": "toy_prostate_aec"}, "adapter": "custom",
            "labels": [{"native": n, "target": n, "provenance": "x"} for n in NATIVES],
            "split": {"use": ["train", "val"], "group_key": "patient_id"},
            "adapter_args": {"module": "data_engine.adapters.custom.prostate_aec", **args}}


def test_end_to_end_synthetic_dicom(tmp_path):
    pytest.importorskip("pydicom")
    root = tmp_path / "_fetch" / "tcia"
    hfs = _patient(root, 1, extra_rois=[("BODY", (-23, -23, 23, 23)), ("PTV", (-5, -5, 5, 1))])
    ffs = _patient(root, 2, iop=FFS)
    implant = _patient(root, 3, implant_right=True)
    other = _patient(root, 4, ref_other=True)
    bad = root / "Prostate-AEC-005" / _uid(5, 1)                # excluded: corrupt, must never be opened
    bad.mkdir(parents=True)
    (bad / "00000001.dcm").write_bytes(b"not dicom - must never be read")
    _done(bad, "Prostate-AEC-005", "CT", 1)
    part = root / "Prostate-AEC-006" / _uid(6, 1)               # unfinished download (no .done marker)
    part.mkdir(parents=True)
    st = Counter()
    recs = list(iter_dataset(_entry({"exclude_patients": ["Prostate-AEC-005"]}), tmp_path, stats=st, source="raw"))
    assert st["skip:excluded_patient"] == 1 and st["skip:series_download_incomplete"] == 1
    assert st["skip:rtstruct_references_other_series"] == 1 and st["invalid_records"] == 0
    assert st["roi_ignored:BODY"] == 1 and st["unknown_label:PTV"] == 1
    assert st[f"roi_dropped:metal:Femur_Head_R:{implant}"] == 1 and st["contours_placed_by:sop"] == 3 * 6 * 5
    assert st["overlap_px:Bladder&Prostate"] == 3 * 6 * 2 * 8 and len(recs) == 3 * 2
    assert {r["group"] for r in recs} == {hfs, ffs, implant} and other not in {r["group"] for r in recs}
    for r in recs:
        assert r["official_split"] == "train" and r["split"] in ("train", "holdout") and r["size"] == [48, 48]
        assert r["count"] is None and len(r["boxes"]) == len(r["box_labels"]) and r["display"] in ("as_stored", "fx")
        boxes = dict(zip(r["box_labels"], r["boxes"]))
        # radiological display: the patient's left femoral head is on the viewer's right, whatever the orientation
        assert boxes["Femur_Head_L"] == [34.0, 18.0, 8.0, 8.0]
        assert boxes["Prostate"] == [20.0, 18.0, 8.0, 6.0] and boxes["Bladder"] == [18.0, 10.0, 12.0, 10.0]
        if r["group"] == implant:
            assert "Femur_Head_R" not in r["mask_labels"] and r["rois_dropped"] == {"Femur_Head_R": "metal"}
        else:
            assert boxes["Femur_Head_R"] == [6.0, 18.0, 8.0, 8.0] and r["mask_labels"] == sorted(NATIVES)
        from PIL import Image
        lm = np.asarray(Image.open(r["mask"]))
        assert set(np.unique(lm)) - {0} == {int(v) for v in r["mask_values"]}
        assert (lm[18:24, 20:28] == 1).all()                     # prostate painted over its overlap with the bladder
    ffs_img = [r for r in recs if r["group"] == ffs][0]["image"]
    assert ffs_img.endswith("_fx.png")
    # rendering is cached and deterministic: a second run yields identical records
    again = list(iter_dataset(_entry({"exclude_patients": ["Prostate-AEC-005"]}), tmp_path, stats=Counter(),
                              source="raw"))
    assert [(r["relpath"], r["image"], r["boxes"]) for r in again] == [(r["relpath"], r["image"], r["boxes"]) for r in recs]
    # reduction to max_side: boxes on the reduced grid
    half = list(iter_dataset(_entry({"max_side": 24, "exclude_patients": ["Prostate-AEC-005"]}), tmp_path,
                             stats=Counter(), source="raw"))
    hb = dict(zip(half[0]["box_labels"], half[0]["boxes"]))
    assert half[0]["size"] == [24, 24] and hb["Femur_Head_L"] == [17.0, 9.0, 4.0, 4.0]


def test_laterality_extent_drops_and_holdout_namespace(tmp_path):
    pytest.importorskip("pydicom")
    from data_engine.adapters.core import Context
    root = tmp_path / "_fetch" / "tcia"
    ok = _patient(root, 1)
    swapped = _patient(root, 2, rects={**RECTS, "Femur_Head_L": RECTS["Femur_Head_R"],
                                       "Femur_Head_R": RECTS["Femur_Head_L"]})    # 'left' ROI on the patient's right
    st = Counter()
    recs = list(iter_dataset(_entry({"holdout_namespace": "shared_ns", "holdout_frac": 0.5}), tmp_path, stats=st,
                             source="raw"))
    assert st[f"roi_dropped:laterality:Femur_Head_L:{swapped}"] == 1 and st[f"roi_dropped:laterality:Femur_Head_R:{swapped}"] == 1
    assert not any(k.startswith("roi_dropped:") and k.endswith(ok) for k in st)
    for r in recs:
        femurs = {"Femur_Head_L", "Femur_Head_R"} & (set(r["mask_labels"]) | set(r["box_labels"]))
        assert femurs == (set() if r["group"] == swapped else {"Femur_Head_L", "Femur_Head_R"})
        # holdout side hashed under the shared namespace, not the download group
        assert r["split"] == Context({"id": "shared_ns"}, tmp_path, tmp_path, {"holdout_frac": 0.5}).assign(r["group"])
    assert {r["group"] for r in recs} == {ok, swapped}
    # extent: 6 slices x 2 mm = 12 mm, over a 10 mm limit for Femur_Head_R only
    st2 = Counter()
    recs2 = list(iter_dataset(_entry({"max_extent_mm": {"Femur_Head_L": 120, "Femur_Head_R": 10}}), tmp_path, stats=st2,
                              source="raw"))
    assert st2[f"roi_dropped:extent:Femur_Head_R:{ok}"] == 1
    assert all("Femur_Head_R" not in r["mask_labels"] for r in recs2)
    assert all("Femur_Head_L" in r["mask_labels"] for r in recs2 if r["group"] == ok)


def test_params_reject_inconsistent_args(tmp_path):
    (tmp_path / "_fetch" / "tcia").mkdir(parents=True)
    with pytest.raises(AdapterError, match="paint_order"):
        list(iter_dataset(_entry({"paint_order": ["Bladder"]}), tmp_path, stats=Counter(), source="raw"))
    with pytest.raises(AdapterError, match="mask_values"):
        list(iter_dataset(_entry({"mask_values": {1: "Prostate"}}), tmp_path, stats=Counter(), source="raw"))
    with pytest.raises(AdapterError, match="ignore_rois"):
        list(iter_dataset(_entry({"ignore_rois": ["Rectum"]}), tmp_path, stats=Counter(), source="raw"))


# ---- label band and hash sweep --------------------------------------------------------------------------------------
FEMURS = {"Femur_Head_L", "Femur_Head_R"}


def test_label_band_keeps_femoral_heads_near_their_top(tmp_path):
    pytest.importorskip("pydicom")
    from PIL import Image
    _patient(tmp_path / "_fetch" / "tcia", 1)            # every ROI on z 0, 2, ..., 10: femoral heads' top at z 10
    st = Counter()
    recs = list(iter_dataset(_entry({"label_band_mm": {"Femur_Head_L": 4, "Femur_Head_R": 4}}), tmp_path, stats=st,
                             source="raw"))
    by_slice = {r["slice_index"]: r for r in recs}
    # prostate picks slices 1 and 4; the femoral heads are sampled only inside their band (z 6..10 = slices 3..5)
    assert sorted(by_slice) == [1, 3, 4, 5] and st["invalid_records"] == 0
    for k, r in by_slice.items():
        values = set(np.unique(np.asarray(Image.open(r["mask"]))).tolist())
        if r["slice_pos_mm"] >= 6.0:
            assert FEMURS <= set(r["mask_labels"]) and FEMURS <= set(r["box_labels"]) and r["rois_below_band"] == []
            assert {4, 5} <= values
        else:                                             # z 2: contoured, but 8 mm below the top: no label, mask or box
            assert not FEMURS & (set(r["labels"]) | set(r["mask_labels"]) | set(r["box_labels"]))
            assert r["rois_below_band"] == sorted(FEMURS) and not {4, 5} & values
            assert not FEMURS & set(r["mask_values"].values()) and "Prostate" in r["box_labels"]
    assert st["band_slices_in:Femur_Head_L"] == 3 and st["band_slices_out:Femur_Head_L"] == 3
    assert st["slices_below_band:Femur_Head_R"] == 1 and "band_slices_in:Prostate" not in st
    with pytest.raises(AdapterError, match="label_band_mm"):
        list(iter_dataset(_entry({"label_band_mm": {"Femur_Head_L": 0}}), tmp_path, stats=Counter(), source="raw"))
    with pytest.raises(AdapterError, match="label_band_mm"):
        list(iter_dataset(_entry({"label_band_mm": {"PTV": 50}}), tmp_path, stats=Counter(), source="raw"))


def _toy_refs(refdir, copies):
    """One .npz per reference set build_shards requires: the first holds the reference-side hashes of `copies` (PIL
    images), the others random rows. The copies are hashed WITHOUT the dihedral reference variants (2026-11-26), so the
    test still exercises the adapter's own orientation sweep (with them, the displayed orientation already matches a
    transposed copy: tests/test_dedup_dihedral.py)."""
    from PIL import Image
    from data_engine.build_shards import required_reference_sets
    from data_engine.decontam.hashing import hash_image
    from data_engine.decontam.index import RefIndex
    names = sorted(required_reference_sets())
    rng = np.random.default_rng(0)
    for i, name in enumerate(names):
        if i == 0:
            rows = [(name, f"c{j}", v, ph, dh, lh) for j, img in enumerate(copies)
                    for v, ph, dh, lh in hash_image(Image.fromarray(img), reference=True, dihedral_bases=None)]
        else:
            rows = [(name, f"x{j}", "raw", int(rng.integers(0, 2 ** 63)), int(rng.integers(0, 2 ** 63)),
                     np.packbits(rng.integers(0, 2, 1023).astype(bool))) for j in range(4)]
        RefIndex.from_rows(rows).save(refdir / f"{name}.npz")
    return names


def test_hash_sweep_flags_a_patient_whose_slice_is_a_reference_in_another_orientation(tmp_path):
    pytest.importorskip("pydicom")
    from PIL import Image
    root = tmp_path / "_fetch" / "tcia"
    p1 = _patient(root, 1, texture_seed=11)
    p2 = _patient(root, 2, texture_seed=22, z_count=7)
    entry = _entry({"exclude_patients": [p2], "ct_windows": [[40, 400], [50, 350]]})    # the sweep ignores exclusions
    # the sweep renders a slice exactly as the adapter does
    recs = list(iter_dataset(_entry({"ct_windows": [[40, 400], [50, 350]]}), tmp_path, stats=Counter(), source="raw"))
    r = [r for r in recs if r["group"] == p1][0]
    ix = m.ct_index(root / p1 / _uid(1, 1))
    s = ix["slices"][r["slice_index"]]
    mine = m.flip(m.window_u8(m.slice_hu(root / p1 / _uid(1, 1) / s["file"], s, 1), r["ct_window"]), False, False)
    assert np.array_equal(mine, np.asarray(Image.open(r["image"])))
    # a benchmark-style copy of p2's slice 3: stored transposed (window 40/400)
    ix2 = m.ct_index(root / p2 / _uid(2, 1))
    s2 = ix2["slices"][3]
    copy = np.ascontiguousarray(m.window_u8(m.slice_hu(root / p2 / _uid(2, 1) / s2["file"], s2, 1), (40, 400)).T)
    refdir = tmp_path / "refs"
    refdir.mkdir()
    names = _toy_refs(refdir, [copy])
    rep = m.hash_sweep(entry, tmp_path, ref_dir=refdir, workers=1)
    assert rep["patients"] == 2 and rep["patients_with_error"] == [] and rep["excluded_in_registry"] == [p2]
    assert rep["slices_hashed"] == 6 + 7 and rep["images_hashed"] == (6 + 7) * 2 * 8
    assert rep["hit_patients"] == [p2] == rep["hit_patients_other_orientations_only"] and rep["hit_patients_displayed"] == []
    hits = rep["per_patient"][p2]
    assert hits["hit_slices"] == 1 and hits["hit_images_by_reference_set"] == {names[0]: hits["hit_images_other_orientations"]}
    assert 1 <= hits["hit_images_other_orientations"] <= 2 and hits["min_distance_all"] < 0.05
    assert hits["min_distance_displayed"] > 0.28
    assert rep["per_patient"][p1]["hit_images_displayed"] == 0 == rep["per_patient"][p1]["hit_images_other_orientations"]
    assert sum(rep["min_distance_histogram"]["all"]) == 2 and set(rep["reference_sets"]) == set(names)
    shown = m.hash_sweep(entry, tmp_path, ref_dir=refdir, workers=1, orientations=("displayed",))
    assert shown["hit_patients"] == [] and shown["images_hashed"] == (6 + 7) * 2
    with pytest.raises(AdapterError, match="orientations"):
        m.hash_sweep(entry, tmp_path, ref_dir=refdir, workers=1, orientations=("fx",))
    (refdir / f"{names[1]}.npz").unlink()
    with pytest.raises(AdapterError, match="missing"):
        m.hash_sweep(entry, tmp_path, ref_dir=refdir, workers=1)
