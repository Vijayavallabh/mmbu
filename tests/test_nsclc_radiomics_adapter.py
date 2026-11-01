"""NSCLC-Radiomics (Lung1) adapter: even-odd rasterisation, DICOM geometry, contour placement (including CT slices
missing from the series), exact-duplicate slice merging, display flips, laterality and Lungs-Total side checks, slice
selection, GTV-1 instance boxes, the clinical-CSV histology mapping, and a synthetic DICOM end-to-end run of both modes
(head-first and feet-first patients, swapped and one-sided lung ROIs, ignored and near-native ROI names, a duplicate and
a missing CT slice, an excluded patient and 'nos'/NA patients whose corrupt files must never be read, an unfinished
download and a structure set that references another series)."""
import json
from collections import Counter

import numpy as np
import pytest
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import nsclc_radiomics as m

HFS = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
FFS = [-1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
LV = {"adenocarcinoma": "adenocarcinoma", "large cell": "large cell",
      "squamous cell carcinoma": "squamous cell carcinoma", "nos": None, "NA": None}
HIST = ["adenocarcinoma", "large cell", "squamous cell carcinoma"]


def _square(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


# ---- geometry -----------------------------------------------------------------------------------------------------
def test_rasterize_pixel_centres_holes_and_clipping():
    sq = m.rasterize_even_odd([_square(1, 1, 4, 4)], (6, 6))
    assert sq.sum() == 9 and sq[1:4, 1:4].all()                  # centres 1-3 inside; 4 lies on the right/bottom edge
    assert m.rasterize_even_odd([_square(1, 1, 1.4, 1.4)], (4, 4)).sum() == 1     # centre on the top-left corner
    assert not m.rasterize_even_odd([_square(1.1, 1.1, 1.4, 1.4)], (4, 4)).any()  # no pixel centre inside
    ring = m.rasterize_even_odd([_square(0, 0, 10, 10), _square(3, 3, 7, 7)[::-1]], (12, 12))
    assert ring.sum() == 100 - 16 and not ring[3:7, 3:7].any()  # a nested contour is a hole, whatever its orientation
    two = m.rasterize_even_odd([_square(0, 0, 2, 2), _square(5, 5, 7, 7)], (8, 8))
    assert two.sum() == 8                                         # two lungs drawn as two contours of one ROI
    clip = m.rasterize_even_odd([_square(-5, -5, 3, 3)], (6, 6))
    assert clip.sum() == 9 and clip[:3, :3].all()
    assert not m.rasterize_even_odd([np.array([[1, 1], [3, 3]], float)], (4, 4)).any()


def test_to_pixels_and_mask_x_mm():
    pts = np.array([[-20.0, -10.0, 5.0], [-19.0, -9.0, 5.0], [0.0, 0.0, 5.0]])
    assert np.allclose(m.to_pixels(pts, [-20.0, -10.0, 5.0], HFS, row_sp=0.5, col_sp=0.5), [[0, 0], [2, 2], [40, 20]])
    # PixelSpacing = (row spacing, column spacing): columns step along the row cosine by the column spacing
    assert np.allclose(m.to_pixels(np.array([[2.0, 3.0, 0.0]]), [0.0, 0.0, 0.0], HFS, row_sp=3.0, col_sp=2.0), [[1, 1]])
    assert np.allclose(m.to_pixels(np.array([[10.0, 0.0, 0.0]]), [20.0, 0.0, 0.0], FFS, 1.0, 1.0), [[10, 0]])
    mk = np.zeros((4, 4), bool)
    mk[1, 3] = True
    assert m.mask_x_mm(mk, [20.0, 0.0, 0.0], FFS, 1.0, 1.0).tolist() == [17.0]       # rows run toward the right
    assert m.mask_x_mm(mk, [-20.0, 0.0, 0.0], HFS, 1.0, 2.0).tolist() == [-14.0]


def test_place_contour_by_reference_plane_or_missing_slice():
    normal = m.slice_normal(HFS)
    pos = np.array([0.0, 3.0, 6.0, 12.0])                         # the slice at 9 mm is missing from the series
    sops = {"a": 0, "b": 1, "c": 2, "d": 3}
    on3 = np.array([[0, 0, 3.0], [1, 0, 3.0], [1, 1, 3.0]])
    assert m.place_contour(on3, normal, pos, sops, ["b"], 0.3) == (1, "sop")
    assert m.place_contour(on3, normal, pos, sops, [], 0.3) == (1, "position")
    assert m.place_contour(on3, normal, pos, sops, ["zz"], 0.3) == (1, "position")  # unknown reference
    assert m.place_contour(on3, normal, pos, sops, ["c"], 0.3) == (None, "off_named_slice")
    on9 = on3 + [0.0, 0.0, 6.0]
    assert m.place_contour(on9, normal, pos, sops, ["c"], 0.3) == (None, "no_slice")   # names the neighbour (LUNG1-194)
    assert m.place_contour(on9, normal, pos, sops, [], 0.3) == (None, "no_slice")
    tilted = np.array([[0, 0, 3.0], [1, 0, 3.5], [1, 1, 3.0]])
    assert m.place_contour(tilted, normal, pos, sops, ["b"], 0.3) == (None, "not_planar")


def test_merge_duplicates_keeps_one_exact_copy():
    def s(pos, sop, intercept=-1024.0, x=-250.0):
        return {"pos": pos, "sop": sop, "file": f"{sop}.dcm", "ipp": [x, -250.0, pos], "slope": 1.0,
                "intercept": intercept}
    kept, aliases, err = m.merge_duplicates([s(0, "a"), s(3, "b"), s(3, "c"), s(6, "d")], lambda a, b: True)
    assert [x["sop"] for x in kept] == ["a", "b", "d"] and aliases == {"c": "b"} and err is None
    assert m.merge_duplicates([s(0, "a"), s(0, "b")], lambda a, b: False)[2] == "duplicate_slice_position"
    assert m.merge_duplicates([s(0, "a"), s(0, "b", 0.0)], lambda a, b: True)[2] == "duplicate_slice_position"
    assert m.merge_duplicates([s(0, "a"), s(0, "b", x=-240.0)], lambda a, b: True)[2] == "duplicate_slice_position"
    # pixels are compared only for slices at one position
    assert m.merge_duplicates([s(0, "a"), s(0.5, "b")], lambda a, b: 1 / 0) == ([s(0, "a"), s(0.5, "b")], {}, None)


def test_drop_specks():
    mk = np.zeros((10, 10), bool)
    mk[1:5, 1:5] = True
    mk[8, 8] = True
    mk[7, 1] = mk[8, 2] = True                                    # one 8-connected 2-px piece
    out, n = m.drop_specks(mk, 3)
    assert n == 2 and out.sum() == 16 and not out[8, 8] and not out[7, 1]
    assert m.drop_specks(mk, 1)[0] is mk and m.drop_specks(np.zeros((3, 3), bool), 9)[1] == 0


def test_display_flips_tags_and_flip():
    assert m.display_flips(HFS) == (False, False) and m.display_flips(FFS) == (True, False)
    assert m.display_flips([-1, 0, 0, 0, -1, 0]) == (True, True) and m.display_flips([1, 0, 0, 0, -1, 0]) == (False, True)
    assert m.display_flips([1, 0, 0, 0, 0, -1]) is None                    # coronal
    assert (m.display_tag(True, True), m.display_tag(True, False), m.display_tag(False, False)) == ("_rot180", "_fx", "")
    b = np.array([[1, 2], [3, 4]])
    assert m.flip(b, True, False).tolist() == [[2, 1], [4, 3]] and m.flip(b, False, True).tolist() == [[3, 4], [1, 2]]


# ---- checks, slices, boxes ----------------------------------------------------------------------------------------
def test_lateral_and_lungs_total_checks():
    assert m.lateral_checks({"Lung-Left": 80.0, "Lung-Right": -80.0, "Spinal-Cord": 2.0}, {}, 0.1) == {}
    assert m.lateral_checks({"Lung-Left": -80.0, "Lung-Right": 80.0, "Spinal-Cord": 2.0}, {}, 0.1) == \
        {"Lung-Left": "laterality", "Lung-Right": "laterality"}
    assert m.lateral_checks({"Lung-Left": -5.0, "Spinal-Cord": 2.0}, {}, 0.1) == {"Lung-Left": "laterality"}
    assert m.lateral_checks({"Lung-Right": -60.0}, {}, 0.1) == {}                 # nothing to compare with
    lt = {"Lungs-Total": 3.0, "Esophagus": 10.0}
    assert m.lateral_checks(lt, {"Lungs-Total": 0.136}, 0.1) == {}               # LUNG1-367: one lung mostly collapsed
    assert m.lateral_checks(lt, {"Lungs-Total": 0.02}, 0.1) == {"Lungs-Total": "one_sided"}
    assert m.lateral_checks(lt, {}, 0.1) == {"Lungs-Total": "no_midline_reference"}
    assert m.side_fraction(np.array([-3.0, -1.0, 2.0, 4.0]), 0.0) == 0.5
    assert m.side_fraction(np.array([-3.0, 1.0, 2.0, 4.0, 0.0]), 0.0) == pytest.approx(0.2)   # on the midline: neither
    assert m.side_fraction(np.array([1.0, 2.0]), 0.0) == 0.0 and m.side_fraction(np.array([]), 0.0) == 0.0


def test_slice_selection():
    assert m.even_picks(list(range(10)), 3) == [1, 5, 8] and m.even_picks([4, 7], 5) == [4, 7]
    assert m.even_picks([], 2) == [] and m.even_picks([1, 2], 0) == []
    gtv = np.zeros(12, int)
    gtv[3:7] = 36
    heart = np.zeros(12, int)
    heart[0:4] = 100
    cord = np.full(12, 25)
    plan = [("GTV-1", 20, 1), ("Heart", 20, 1), ("Spinal-Cord", 20, 1)]
    # GTV-1 -> 5; Heart -> 2 (3 slices from 5); the cord's pick 6 lies within 3 slices of 5, which shows the cord
    assert m.select_slices({"GTV-1": gtv, "Heart": heart, "Spinal-Cord": cord}, plan, gap=3) == [2, 5]
    assert m.select_slices({"GTV-1": gtv}, [("GTV-1", 20, 2)], gap=3) == [4]
    assert m.select_slices({"GTV-1": gtv}, [("GTV-1", 20, 2)], gap=2) == [4, 6]
    assert m.select_slices({"GTV-1": gtv}, [("GTV-1", 40, 2)], gap=2) == []
    area = np.array([0, 10, 40, 100, 90, 35, 20, 0], float)
    boxable = np.ones(8, bool)
    assert m.gtv_slices(area, boxable, 6, 0.3, 30, 2) == [2, 4]   # >= max(30, 0.3 x 100) px, >= 2 slices apart
    boxable[2] = False
    assert m.gtv_slices(area, boxable, 6, 0.3, 30, 2) == [3, 5]
    assert m.gtv_slices(area, np.ones(8, bool), 6, 0.5, 30, 1) == [3, 4]
    assert m.gtv_slices(np.zeros(5), np.ones(5, bool), 6, 0.3, 30, 2) == []


def test_structure_box_one_box_per_organ():
    mk = np.zeros((20, 20), bool)
    mk[2:12, 3:9] = True
    assert m.structure_box(mk, 16, 0.1) == ([3.0, 2.0, 6.0, 10.0], "ok")
    mk[15, 15] = True                                             # a 1-px piece (< 10% of the ROI): box the main piece
    assert m.structure_box(mk, 16, 0.1) == ([3.0, 2.0, 6.0, 10.0], "ok")
    mk[14:19, 12:19] = True                                       # a second big piece: no single box
    assert m.structure_box(mk, 16, 0.1) == (None, "split")
    small = np.zeros((8, 8), bool)
    small[1:3, 1:3] = True
    assert m.structure_box(small, 16, 0.1) == (None, "small")
    assert m.structure_box(np.zeros((4, 4), bool), 1, 0.1) == (None, "absent")


def test_gtv_instances_26_connected_and_boxes_complete_or_none():
    a = np.zeros((6, 6), bool)
    a[1:3, 1:3] = True
    b = np.zeros((6, 6), bool)
    b[3:5, 3:5] = True                                            # touches a only diagonally on the next slice
    c = np.zeros((6, 6), bool)
    c[0, 5] = True                                                # two slices further: another instance
    inst, n = m.label_instances({4: a, 5: b, 7: c}, (6, 6))
    assert n == 2 and inst[4][1, 1] == inst[5][3, 3] != inst[7][0, 5] and inst[7][0, 5] > 0
    assert m.label_instances({}, (6, 6)) == ({}, 0)
    inst = np.zeros((20, 20), np.int32)
    mk = np.zeros((20, 20), bool)
    mk[2:8, 2:8] = True
    inst[2:8, 2:8] = 1
    mk[12:18, 12:16] = True
    inst[12:18, 12:16] = 2
    assert m.instance_boxes(mk, inst, 16, 0.1) == ([[2.0, 2.0, 6.0, 6.0], [12.0, 12.0, 4.0, 6.0]], "ok")   # largest first
    stray = mk.copy()
    stray[0, 18] = True                                           # a piece outside every instance is its own instance
    assert m.instance_boxes(stray, inst, 1, 0.1)[0][-1] == [18.0, 0.0, 1.0, 1.0]
    assert m.instance_boxes(stray, inst, 16, 0.1) == (None, "small_instance")
    split = mk.copy()
    split[12:18, 18] = True
    inst[12:18, 18] = 2                                           # instance 2 in two pieces (24 + 6 px) on this slice
    assert m.instance_boxes(split, inst, 4, 0.1) == (None, "split_instance")
    assert m.instance_boxes(np.zeros((4, 4), bool), np.zeros((4, 4), np.int32), 1, 0.1) == ([], "absent")


def test_window_is_seeded_per_slice():
    w = [[-300.0, 1700.0], [40.0, 600.0]]
    assert m.window_for("nsclc_radiomics", "LUNG1-001", "1.2.3", w) == m.window_for("nsclc_radiomics", "LUNG1-001",
                                                                                    "1.2.3", w)
    assert {m.window_for("nsclc_radiomics", "LUNG1-001", str(i), w) for i in range(40)} == {(-300.0, 1700.0),
                                                                                          (40.0, 600.0)}


# ---- clinical CSV -------------------------------------------------------------------------------------------------
def _csv(path, rows, header="PatientID,age,Histology,gender"):
    """Written like the TCIA file: UTF-8 with BOM, CRLF line ends."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(("﻿" + header + "\r\n" + "".join(r + "\r\n" for r in rows)).encode("utf-8"))
    return path


def test_read_histology_maps_verbatim_values_only(tmp_path):
    p = _csv(tmp_path / "c.csv", ["LUNG1-001,70,adenocarcinoma,male", "LUNG1-002,71,large cell,female",
                                  "LUNG1-003,72,nos,male", "LUNG1-004,73,NA,male", "LUNG1-005,74,,male",
                                  "LUNG1-006,75,squamous cell carcinoma,male"])
    labels, counts = m.read_histology(p, "PatientID", "Histology", LV)
    assert labels == {"LUNG1-001": "adenocarcinoma", "LUNG1-002": "large cell", "LUNG1-003": None, "LUNG1-004": None,
                      "LUNG1-005": None, "LUNG1-006": "squamous cell carcinoma"}
    assert counts == Counter({"NA": 2, "adenocarcinoma": 1, "large cell": 1, "nos": 1, "squamous cell carcinoma": 1})
    with pytest.raises(AdapterError, match="not in adapter_args.label_values"):     # never mapped by guess
        m.read_histology(_csv(tmp_path / "d.csv", ["LUNG1-001,70,Adenocarcinoma,male"]), "PatientID", "Histology", LV)
    with pytest.raises(AdapterError, match="repeated"):
        m.read_histology(_csv(tmp_path / "e.csv", ["LUNG1-001,70,nos,male"] * 2), "PatientID", "Histology", LV)
    with pytest.raises(AdapterError, match="lacks column"):
        m.read_histology(_csv(tmp_path / "f.csv", ["LUNG1-001,70,nos"], header="PatientID,age,Histo"),
                         "PatientID", "Histology", LV)


# ---- synthetic end-to-end -----------------------------------------------------------------------------------------
N, DZ = 48, 3.0                                                   # 48 x 48 px of 1 mm, 10 slices of 3 mm
ALL = range(10)
RECTS = {  # patient LPS mm (x: + = patient left, y: + = posterior), edges between pixel centres (x = column - 24 HFS)
    "GTV-1": (-17.5, -5.5, -11.5, 0.5), "Lung-Right": (-20.5, -15.5, -6.5, 10.5), "Lung-Left": (6.5, -15.5, 20.5, 10.5),
    "Heart": (-4.5, -12.5, 4.5, 0.5), "Esophagus": (-2.5, 5.5, 1.5, 10.5), "Spinal-Cord": (-2.5, 13.5, 2.5, 18.5)}
MID = [("GTV-1", [RECTS["GTV-1"]], range(3, 7)), ("Esophagus", [RECTS["Esophagus"]], ALL),
       ("Spinal-Cord", [RECTS["Spinal-Cord"]], ALL)]
BASE = MID + [("Heart", [RECTS["Heart"]], range(0, 4))]
LATERAL = BASE + [("Lung-Left", [RECTS["Lung-Left"]], ALL), ("Lung-Right", [RECTS["Lung-Right"]], ALL)]
SWAPPED = BASE + [("Lung-Left", [RECTS["Lung-Right"]], ALL), ("Lung-Right", [RECTS["Lung-Left"]], ALL)]
# Lungs-Total: both lungs on slices 0-7, the left lung only on 8-9 (a lung base); the heart sits low (6-9), so the heart
# pick lands on slice 8, where Lungs-Total shows one lung and is not labelled
TOTAL = MID + [("Heart", [RECTS["Heart"]], range(6, 10)),
               ("Lungs-Total", [RECTS["Lung-Right"], RECTS["Lung-Left"]], range(0, 8)),
               ("Lungs-Total", [RECTS["Lung-Left"]], range(8, 10))]
ONE_SIDED = BASE + [("Lungs-Total", [RECTS["Lung-Left"]], ALL)]
BOX = {"GTV-1": [7.0, 19.0, 6.0, 6.0], "Lung-Left": [31.0, 9.0, 14.0, 26.0], "Lung-Right": [4.0, 9.0, 14.0, 26.0],
       "Heart": [20.0, 12.0, 9.0, 13.0], "Esophagus": [22.0, 30.0, 4.0, 5.0], "Spinal-Cord": [22.0, 38.0, 5.0, 5.0]}
VALUES = {1: "GTV-1", 2: "Lung-Left", 3: "Lung-Right", 4: "Lungs-Total", 5: "Heart", 6: "Esophagus", 7: "Spinal-Cord"}


def _uid(*parts):
    return "1.2.826.0.1.3680043.99." + ".".join(str(p) for p in parts)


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
    d.mkdir(parents=True, exist_ok=True)
    (d / ".done").write_text(json.dumps({"PatientID": pid, "SeriesDescription": "x", "Modality": modality,
                                         "ImageCount": n}))


def _corrupt(root, idx):
    """A patient whose files must never be opened."""
    pid = f"LUNG1-{idx:03d}"
    for k, mod in ((1, "CT"), (4, "RTSTRUCT")):
        d = root / pid / _uid(idx, k)
        _done(d, pid, mod, 1)
        (d / "00000001.dcm").write_bytes(b"not dicom - must never be read")
    return pid


def _patient(root, idx, rois, iop=HFS, ref_other=False, duplicate=None, missing=None, extra_rois=()):
    """One toy Lung1 patient: CT files in reverse slice order, a marker (1000 HU) at the patient's anterior left, and
    one RTSTRUCT with `rois` [(ROIName, [rect, ...], slices)] (entries of one name form one ROI). duplicate: slice
    stored twice (the contours name the second copy); missing: slice absent from the CT whose contours name the previous
    slice (as in LUNG1-194)."""
    from pydicom.dataset import Dataset
    from pydicom.uid import CTImageStorage, RTStructureSetStorage
    pid = f"LUNG1-{idx:03d}"
    ct_uid, frame = _uid(idx, 1), _uid(idx, 2)
    ct_dir = root / pid / ct_uid
    x0 = -24.0 if iop == HFS else 23.0                            # column j centre at x = x0 + j (HFS) or x0 - j (FFS)
    hu = np.full((N, N), 40.0)
    hu[4, 39] = 1000.0                                            # display grid: x = 15 (left), y = -20 (anterior)
    stored = hu if iop == HFS else hu[:, ::-1]
    named, files = {}, 0
    for k in ALL:
        if k == missing:
            named[k] = named[k - 1]
            continue
        ds = Dataset()
        ds.Modality, ds.PatientID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = "CT", pid, ct_uid, frame
        ds.ImagePositionPatient, ds.ImageOrientationPatient, ds.PixelSpacing = [x0, -24.0, DZ * k], iop, [1.0, 1.0]
        ds.Rows, ds.Columns, ds.SamplesPerPixel, ds.PhotometricInterpretation = N, N, 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
        ds.RescaleSlope, ds.RescaleIntercept, ds.InstanceNumber = 1, -1024, k + 1
        ds.PixelData = (stored + 1024).astype(np.uint16).tobytes()
        _save(ds, ct_dir / f"{10 - k:08d}.dcm", CTImageStorage, _uid(idx, 3, k))
        named[k] = _uid(idx, 3, k)
        files += 1
        if k == duplicate:                                        # same header and pixels under another SOP UID
            _save(ds, ct_dir / "00000011.dcm", CTImageStorage, _uid(idx, 6, k))
            named[k] = _uid(idx, 6, k)
            files += 1
    _done(ct_dir, pid, "CT", files)
    rs = Dataset()
    rs.Modality, rs.PatientID = "RTSTRUCT", pid
    rfr, st, se = Dataset(), Dataset(), Dataset()
    se.SeriesInstanceUID = _uid(idx, 9) if ref_other else ct_uid
    st.RTReferencedSeriesSequence = [se]
    rfr.FrameOfReferenceUID, rfr.RTReferencedStudySequence = frame, [st]
    rs.ReferencedFrameOfReferenceSequence = [rfr]
    roi_seq, cont_seq, grouped = [], [], {}
    for name, rects, ks in list(rois) + list(extra_rois):
        grouped.setdefault(name, []).append((rects, ks))
    for num, (name, parts) in enumerate(grouped.items(), start=1):
        r = Dataset()
        r.ROINumber, r.ROIName, r.ReferencedFrameOfReferenceUID = num, name, frame
        roi_seq.append(r)
        rc = Dataset()
        rc.ReferencedROINumber, rc.ContourSequence = num, []
        for rects, ks in parts:
            for k in ks:
                for a, b, c, d in rects:
                    cs, ref = Dataset(), Dataset()
                    ref.ReferencedSOPInstanceUID = named[k]
                    cs.ContourImageSequence = [ref]
                    cs.ContourGeometricType, cs.NumberOfContourPoints = "CLOSED_PLANAR", 4
                    z = DZ * k
                    cs.ContourData = [a, b, z, c, b, z, c, d, z, a, d, z]
                    rc.ContourSequence.append(cs)
        cont_seq.append(rc)
    rs.StructureSetROISequence, rs.ROIContourSequence = roi_seq, cont_seq
    rs_dir = root / pid / _uid(idx, 4)
    _save(rs, rs_dir / "00000001.dcm", RTStructureSetStorage, _uid(idx, 5))
    _done(rs_dir, pid, "RTSTRUCT", 1)
    return pid


STRUCT_ARGS = {"mode": "structures", "root": "_fetch/tcia", "patient_glob": "LUNG1-[0-9][0-9][0-9]",
               "exclude_patients": ["LUNG1-006"], "mask_values": VALUES,
               "paint_order": ["Lungs-Total", "Lung-Left", "Lung-Right", "Heart", "Esophagus", "Spinal-Cord", "GTV-1"],
               "class_priority": ["GTV-1", "Heart", "Lungs-Total", "Esophagus", "Spinal-Cord", "Lung-Left",
                                  "Lung-Right"],
               "slices_per_class": {n: 1 for n in m.STRUCTURES}, "min_gap_mm": 9.0,
               "single_box_classes": ["Lung-Left", "Lung-Right", "Heart", "Esophagus", "Spinal-Cord"],
               "mask_only_classes": ["Lungs-Total"], "lungs_total_min_side_frac": 0.1, "z_tol_frac": 0.1,
               "speck_area": 4, "mask_min_px": 16, "min_area": 20, "box_min_area": 16, "max_outside_frac": 0.1,
               "ct_windows": [[40, 600]], "workers": 1}
HIST_ARGS = {"mode": "histology", "root": "_fetch/tcia", "exclude_patients": ["LUNG1-006"],
             "labels_csv": "_downloads/clinical.csv", "case_key": "PatientID", "label_field": "Histology",
             "label_values": LV, "z_tol_frac": 0.1, "speck_area": 4, "min_area": 20, "box_min_area": 16,
             "max_outside_frac": 0.1, "largest_frac": 0.3, "max_slices": 6, "min_gap_mm": 6.0,
             "ct_windows": [[40, 600]], "workers": 2}


def _k(rec):
    """Slice number k of a record, from its CT file name (written as 10 - k)."""
    return 10 - int(rec["relpath"].rsplit("/", 1)[1][:8])


def _entry(eid, args, natives):
    return {"id": eid, "source": {"download_group": "toy_nsclc"}, "adapter": "custom",
            "labels": [{"native": n, "target": n, "provenance": "x"} for n in natives],
            "split": {"use": ["train", "val"], "group_key": "patient_id"},
            "adapter_args": {"module": "data_engine.adapters.custom.nsclc_radiomics", **args}}


def test_end_to_end_both_modes(tmp_path):
    pytest.importorskip("pydicom")
    root = tmp_path / "_fetch" / "tcia"
    hfs = _patient(root, 1, LATERAL, duplicate=5,
                   extra_rois=[("gtv-2", [(-17.5, 3.5, -14.5, 6.5)], ALL), ("heart", [RECTS["Heart"]], ALL)])
    ffs = _patient(root, 2, LATERAL, iop=FFS, missing=8)
    total = _patient(root, 3, TOTAL)
    swapped = _patient(root, 4, SWAPPED)
    one_sided = _patient(root, 5, ONE_SIDED)
    _corrupt(root, 6)                                             # excluded: never opened
    (root / "LUNG1-007" / _uid(7, 1)).mkdir(parents=True)         # unfinished download (no .done marker)
    _patient(root, 8, LATERAL, ref_other=True)
    st = Counter()
    recs = list(iter_dataset(_entry("toy_structures", STRUCT_ARGS, m.STRUCTURES), tmp_path, stats=st, source="raw"))
    assert st["skip:excluded_patient"] == 1 and st["skip:series_download_incomplete"] == 1
    assert st["skip:rtstruct_references_other_series"] == 1 and st["invalid_records"] == 0
    assert st["roi_ignored:gtv-2"] == 1 and st["roi_ignored_near_native:heart"] == 1
    assert st["ct_duplicate_slices_merged"] == 1 and st["contours_placed_by:sop"] == 48 + 44 + 46 + 48 + 38
    assert all(st[f"contours_dropped_no_slice:{n}"] == 1 for n in ("Lung-Left", "Lung-Right", "Esophagus",
                                                                   "Spinal-Cord"))
    assert st["roi_dropped_laterality:Lung-Left"] == st["roi_dropped_laterality:Lung-Right"] == 1
    assert st["roi_dropped_one_sided:Lungs-Total"] == 1 and st["lungs_total_midline:Spinal-Cord"] == 2
    assert st["lungs_total_slices_two_sided"] == 8 and st["lungs_total_slices_one_sided"] == 2
    assert st["labels_one_sided_slice:Lungs-Total"] == 1
    assert st["overlap_px:GTV-1&Lung-Right"] == 2 * 4 * 36 and st["overlap_px:GTV-1&Lungs-Total"] == 4 * 36
    assert {r["group"] for r in recs} == {hfs, ffs, total, swapped, one_sided} and len(recs) == 10
    by = {(r["group"], _k(r)): r for r in recs}
    # slice indices run along the slice normal, which points to the feet in the feet-first series (row x column cosine
    # = -z): there the GTV-1 pick (centre of its 4 slices) falls on k = 4, and the heart pick on k = 1
    gtv_k = {hfs: 5, ffs: 4, total: 5, swapped: 5, one_sided: 5}
    heart_k = {p: {ffs: 1, total: 8}.get(p, 2) for p in gtv_k}
    assert sorted(by) == sorted([(p, k) for p, k in gtv_k.items()] + [(p, k) for p, k in heart_k.items()])
    for r in recs:
        assert r["official_split"] == "train" and r["split"] in ("train", "holdout") and r["size"] == [N, N]
        assert r["count"] is None and r["mask_labels"] == r["labels"] and r["image"].endswith("_c40_w600" + (
            "_fx.png" if r["group"] == ffs else ".png"))
        # radiological display: the patient's left lung and the marker on the viewer's right, whatever the orientation
        for lab, box in zip(r["box_labels"], r["boxes"]):
            assert box == BOX[lab]
        img = np.asarray(Image.open(r["image"]))
        assert img[4, 39] == 255 and img[0, 0] == 128
        lm = np.asarray(Image.open(r["mask"]))
        assert {int(v) for v in r["mask_values"]} == set(np.unique(lm)) - {0}
        assert {r["mask_values"][str(v)] for v in np.unique(lm) if v} == set(r["labels"])
    lateral = ["Esophagus", "GTV-1", "Lung-Left", "Lung-Right", "Spinal-Cord"]
    for p in (hfs, ffs):
        g, h = by[(p, gtv_k[p])], by[(p, heart_k[p])]
        assert g["labels"] == lateral and g["box_labels"] == ["GTV-1", "Lung-Left", "Lung-Right", "Esophagus",
                                                              "Spinal-Cord"]
        assert h["box_labels"] == ["Lung-Left", "Lung-Right", "Heart", "Esophagus", "Spinal-Cord"]
        lm = np.asarray(Image.open(g["mask"]))
        assert (lm[19:25, 7:13] == 1).all() and lm[9, 4] == 3 and lm[9, 31] == 2   # GTV-1 painted over the lung
    assert by[(hfs, 5)]["image"].split("/")[-1].startswith("00000005_")             # the first copy of the duplicate
    assert by[(total, 5)]["labels"] == ["Esophagus", "GTV-1", "Lungs-Total", "Spinal-Cord"]
    assert "Lungs-Total" not in by[(total, 5)]["box_labels"]                        # two lungs: mask only
    assert by[(total, 8)]["labels"] == ["Esophagus", "Heart", "Spinal-Cord"]        # one lung shown: no 'both lungs'
    for p in (swapped, one_sided):
        assert by[(p, 5)]["labels"] == ["Esophagus", "GTV-1", "Spinal-Cord"]
        assert by[(p, 2)]["labels"] == ["Esophagus", "Heart", "Spinal-Cord"]

    # histology: same raw tree plus 'nos' and NA patients whose corrupt files must never be read
    _corrupt(root, 9)
    _corrupt(root, 10)
    _csv(tmp_path / "_downloads" / "clinical.csv",
         ["LUNG1-001,70,adenocarcinoma,m", "LUNG1-002,71,squamous cell carcinoma,m", "LUNG1-003,72,large cell,f",
          "LUNG1-004,73,adenocarcinoma,m", "LUNG1-006,75,nos,m", "LUNG1-007,76,adenocarcinoma,m",
          "LUNG1-008,77,large cell,m", "LUNG1-009,78,nos,f", "LUNG1-010,79,,m"])
    hs = Counter()
    hrecs = list(iter_dataset(_entry("toy_histology", HIST_ARGS, HIST), tmp_path, stats=hs, source="raw"))
    assert hs["csv_values:nos"] == 2 and hs["csv_values:NA"] == 1 and hs["skip:histology_not_usable"] == 2
    assert hs["skip:no_clinical_row"] == 1 and hs["skip:excluded_patient"] == 1 and hs["invalid_records"] == 0
    assert hs["skip:series_download_incomplete"] == 1 and hs["skip:rtstruct_references_other_series"] == 1
    want = {hfs: "adenocarcinoma", ffs: "squamous cell carcinoma", total: "large cell", swapped: "adenocarcinoma"}
    # the 4 GTV-1 slices, thinned to >= 2 slices (6 mm) apart along the slice normal
    assert sorted((r["group"], _k(r)) for r in hrecs) == sorted((p, k) for p in want
                                                                for k in ((6, 4) if p == ffs else (3, 5)))
    twins = 0
    for r in hrecs:
        assert r["labels"] == [want[r["group"]]] and r["box_labels"] == r["labels"] and r["boxes"] == [BOX["GTV-1"]]
        assert r["mask"] is None and r["gtv_area_px"] == 36
        twin = by.get((r["group"], _k(r)))
        if twin:                                                  # one PNG and one holdout side for both entries
            twins += 1
            assert r["image"] == twin["image"] and r["split"] == twin["split"] and r["relpath"] == twin["relpath"]
    assert twins == 4


def test_lungs_total_dropped_when_painting_leaves_one_lung(tmp_path):
    """GTV-1 (painted last) covers the whole right-lung part of Lungs-Total on slices 3-6, as on LUNG1-303's apex
    slices: the label map would show the left lung only under 'both lungs', so the label and its pixels are dropped
    from the chosen slice, while the raw contours stay two-sided (a Lungs-Total candidate)."""
    pytest.importorskip("pydicom")
    root = tmp_path / "_fetch" / "tcia"
    pid = _patient(root, 1, [("GTV-1", [RECTS["Lung-Right"]], range(3, 7)), ("Esophagus", [RECTS["Esophagus"]], ALL),
                             ("Spinal-Cord", [RECTS["Spinal-Cord"]], ALL),
                             ("Lungs-Total", [RECTS["Lung-Right"], RECTS["Lung-Left"]], ALL)])
    st = Counter()
    recs = list(iter_dataset(_entry("toy_structures", STRUCT_ARGS, m.STRUCTURES), tmp_path, stats=st, source="raw"))
    assert st["invalid_records"] == 0 and st["lungs_total_slices_two_sided"] == 10
    assert st["labels_one_sided_after_paint:Lungs-Total"] == 1 and st["label_hidden_by_paint_order:Lungs-Total"] == 0
    assert [(r["group"], _k(r)) for r in recs] == [(pid, 5)]  # the GTV-1 pick; every other pick lies within 9 mm of it
    r = recs[0]
    assert r["labels"] == r["mask_labels"] == ["Esophagus", "GTV-1", "Spinal-Cord"] and "4" not in r["mask_values"]
    assert r["box_labels"] == ["GTV-1", "Esophagus", "Spinal-Cord"] and r["boxes"][0] == BOX["Lung-Right"]
    lm = np.asarray(Image.open(r["mask"]))
    assert 4 not in set(np.unique(lm)) and (lm[9:35, 4:18] == 1).all() and not lm[9:35, 31:45].any()


def test_params_reject_inconsistent_args(tmp_path):
    (tmp_path / "_fetch" / "tcia").mkdir(parents=True)

    def run(args, natives):
        return list(iter_dataset(_entry("toy", args, natives), tmp_path, stats=Counter(), source="raw"))
    with pytest.raises(AdapterError, match="mode"):
        run({**STRUCT_ARGS, "mode": "segmentation"}, m.STRUCTURES)
    with pytest.raises(AdapterError, match="paint_order"):
        run({**STRUCT_ARGS, "paint_order": ["GTV-1"]}, m.STRUCTURES)
    with pytest.raises(AdapterError, match="mask_values"):
        run({**STRUCT_ARGS, "mask_values": {1: "GTV-1"}}, m.STRUCTURES)
    with pytest.raises(AdapterError, match="partition"):
        run({**STRUCT_ARGS, "mask_only_classes": []}, m.STRUCTURES)
    with pytest.raises(AdapterError, match="label_values"):
        run({**HIST_ARGS, "label_values": {"adenocarcinoma": "adenocarcinoma", "x": "not a native"}}, HIST)
