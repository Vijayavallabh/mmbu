"""HCC-TACE-Seg adapter: SEG -> CT grid mapping (flips, translation), acquisition choice and tie-break, cleanup, slice
selection, boxes, and a synthetic end-to-end run on toy DICOM SEG + CT files (rotated and shifted SEGs, co-located
acquisitions, a dropped 'Necrosis' segment, an unmapped segment, a SEG without references, and an excluded patient whose
corrupt files must never be opened)."""
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, iter_dataset
from data_engine.adapters.custom import hcc_tace_seg as m
from data_engine.registry.ledger import load_entries

SP = 0.703125
EYE = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)


# ---- pure helpers ---------------------------------------------------------------------------------------------------
def test_segment_name_dotted_path():
    from pydicom.dataset import Dataset
    s, code = Dataset(), Dataset()
    code.CodeMeaning = " Portal vein "
    s.SegmentLabel, s.SegmentedPropertyTypeCodeSequence = "Portal vein", [code]
    assert m.segment_name(s, "SegmentLabel") == "Portal vein"
    assert m.segment_name(s, "SegmentedPropertyTypeCodeSequence[0].CodeMeaning") == "Portal vein"
    assert m.segment_name(s, "SegmentedPropertyTypeCodeSequence[1].CodeMeaning") == ""
    assert m.segment_name(s, "SegmentDescription") == ""
    with pytest.raises(AdapterError, match="bad segment_label_attr"):
        m.segment_name(s, "Segment-Label")


def test_grid_map_identity_rotation_and_translation():
    ct = ((-201.5, -180.0, -280.0), EYE, (SP, SP))
    assert m.grid_map(((-201.5, -180.0, -280.0), EYE, (SP, SP)), ct, 512, 512) == (False, False, 0, 0)
    # HCC_003: SEG stored rotated by 180 degrees, origin on the CT grid's far corner
    rot = ((-201.5 + 511 * SP, -180.0 + 511 * SP, -280.0), (-1.0, 0.0, 0.0, 0.0, -1.0, 0.0), (SP, SP))
    assert m.grid_map(rot, ct, 512, 512) == (True, True, 0, 0)
    # HCC_019: SEG grid 25 mm posterior (y) of the CT grid = -35.56 rows -> placed 36 rows up, only when allowed
    seg19, ct19 = ((-188.4, -180.0, -210.0), EYE, (SP, SP)), ((-188.4, -155.0, -210.0), EYE, (SP, SP))
    assert m.grid_map(seg19, ct19, 512, 512) is None
    assert m.grid_map(seg19, ct19, 512, 512, max_shift_mm=20) is None
    assert m.grid_map(seg19, ct19, 512, 512, max_shift_mm=30) == (False, False, -36, 0)
    assert m.grid_map(((-180.0, -180.0, 0.0), EYE, (SP, SP)), ((-182.0, -180.0, 0.0), EYE, (SP, SP)), 512, 512,
                      max_shift_mm=30) == (False, False, 0, 3)          # 2 mm = 2.84 px along x
    # different spacing (a scaling) or a transposed grid never maps
    assert m.grid_map(((-180.0, -180.0, 0.0), EYE, (0.7, 0.7)), ((-180.0, -180.0, 0.0), EYE, (SP, SP)), 512, 512,
                      max_shift_mm=30) is None
    assert m.grid_map(((-180.0, -180.0, 0.0), (0.0, 1.0, 0.0, 1.0, 0.0, 0.0), (SP, SP)), ct, 512, 512,
                      max_shift_mm=500) is None
    # within tolerance of the identity: no shift
    assert m.grid_map(((-201.52, -180.03, -280.0), EYE, (SP, SP)), ct, 512, 512) == (False, False, 0, 0)


def test_place_flips_shifts_and_lost_pixels():
    a = np.zeros((6, 6), bool)
    a[1, 2] = a[4, 5] = True
    out, lost = m.place(a, (True, True, 0, 0))
    assert lost == 0 and np.array_equal(out, a[::-1, ::-1])
    out, lost = m.place(a, (False, False, -2, 0))       # 2 rows up: the row-1 pixel leaves the grid
    assert lost == 1 and out[2, 5] and out.sum() == 1
    out, lost = m.place(a, (False, False, 1, -2))
    assert lost == 0 and out[2, 0] and out[5, 3] and out.sum() == 2
    out, lost = m.place(a, (False, True, 0, 1))         # flip columns ((1,3), (4,0)), then one column right
    assert lost == 0 and out[1, 4] and out[4, 1] and out.sum() == 2
    out, lost = m.place(a, (False, True, 0, -1))        # ... or one column left: (4,0) leaves the grid
    assert lost == 1 and out[1, 2] and out.sum() == 1


def test_display_flips():
    assert m.display_flips(EYE) == (False, False)
    assert m.display_flips((-1, 0, 0, 0, -1, 0)) == (True, True)
    assert m.display_flips((1, 0, 0, 0, 0, -1)) is None              # coronal


def test_closest_sources_and_acquisition_candidates():
    cands = [("a", 10.0), ("b", 10.0), ("c", 10.5), ("d", 12.0)]
    assert m.closest_sources(10.0, cands, 1.25) == ["a", "b"]
    assert m.closest_sources(10.4, cands, 1.25) == ["c"]
    assert m.closest_sources(20.0, cands, 1.25) == []
    assert m.acquisition_candidates({"s#1": {1.0, 2.0, 3.0}, "s#2": {1.0, 2.0}}) == ["s#1"]
    assert m.acquisition_candidates({"s#1": {1.0, 2.0}, "s#2": {1.0, 2.0}}) == ["s#1", "s#2"]
    assert m.acquisition_candidates({}) == []


def test_break_tie_needs_margin():
    assert m.break_tie({"a": 80.0, "b": 10.0}, 25) == "a"
    assert m.break_tie({"a": 22.0, "b": 10.0}, 25) is None              # HCC_030
    assert m.break_tie({"a": 82.0, "b": 50.0, "c": 1.0}, 25) == "a"     # HCC_008
    assert m.break_tie({"a": float("nan"), "b": 10.0}, 25) is None
    assert m.break_tie({"a": 5.0}, 25) == "a"


def test_absorb_small_3d_takes_ring_majority():
    vol = np.zeros((5, 10, 10), np.uint8)
    vol[:, 2:8, 2:8] = 1                                  # liver block
    vol[2, 4, 4] = 2                                      # 1-voxel mass speck inside the liver ...
    vol[1:4, 3:6, 5:8] = 2                                # ... touching a 27-voxel mass (26-connected: one component)
    vol[0, 0, 9] = 1                                      # 1-voxel liver speck in the background
    before = vol.copy()
    out, n = m.absorb_small_3d(vol, {1: 2, 2: 10})
    assert np.array_equal(vol, before)                    # input untouched
    assert n == Counter({1: 1})                           # the mass speck touches the 27-voxel mass: one component
    assert out[0, 0, 9] == 0 and (out == 2).sum() == (before == 2).sum()
    vol2 = np.zeros((3, 7, 7), np.uint8)
    vol2[:, 1:6, 1:6] = 1
    vol2[1, 3, 3] = 2
    out2, n2 = m.absorb_small_3d(vol2, {2: 5})
    assert n2 == Counter({2: 1}) and out2[1, 3, 3] == 1


def test_even_picks_and_select_slices():
    assert m.even_picks(list(range(10)), 3) == [1, 5, 8]
    assert m.even_picks([4, 7], 5) == [4, 7]
    assert m.even_picks([], 3) == [] and m.even_picks([1, 2], 0) == []
    liver = np.full(20, 500)
    mass = np.zeros(20, int)
    mass[8:12] = 100
    usable = np.ones(20, bool)
    usable[9] = False                                     # e.g. a slice with a dropped segment
    plan = [(2, 50, 2), (1, 200, 3)]
    # mass: usable 8, 10, 11 -> picks 8, 11; liver targets 3, 10, 16: 10 lies within 2 slices of 8/11 (both show liver)
    assert m.select_slices({1: liver, 2: mass}, usable, plan, gap=2) == [3, 8, 11, 16]
    assert 9 not in m.select_slices({1: liver, 2: mass}, usable, [(2, 50, 4)], gap=1)


def test_instance_boxes_group_by_3d_instance():
    lm = np.zeros((20, 20), np.uint8)
    lm[2:8, 2:8] = 2                                      # instance 1, one part
    lm[12:18, 12:18] = 2                                  # instance 2, main part ...
    lm[12, 19] = 2                                        # ... plus a 1-px part of the same instance
    inst = np.zeros_like(lm, np.int32)
    inst[2:8, 2:8] = 1
    inst[12:18, 12:20] = 2
    boxes, why = m.instance_boxes(lm, 2, inst, 16, 0.1)
    assert why == "ok" and boxes == [[2.0, 2.0, 6.0, 6.0], [12.0, 12.0, 6.0, 6.0]]
    lm[12:18, 19] = 2                                     # second part grows to 6 px (> 10% of 42) -> split
    assert m.instance_boxes(lm, 2, inst, 16, 0.1) == (None, "split_instance")
    small = np.zeros((20, 20), np.uint8)
    small[1:4, 1:4] = 2
    assert m.instance_boxes(small, 2, (small > 0).astype(np.int32), 16, 0.1) == (None, "small_instance")
    assert m.instance_boxes(np.zeros((5, 5), np.uint8), 2, np.zeros((5, 5), np.int32), 16, 0.1) == ([], "absent")


def test_single_box_uses_region_components():
    lm = np.zeros((30, 30), np.uint8)
    lm[5:25, 5:25] = 1                                    # liver
    lm[5:25, 14:16] = 2                                   # mass cutting the liver in two halves
    box, why = m.single_box(lm, 1, [2, 3], 16, 0.1)
    assert why == "ok" and box == [5.0, 5.0, 20.0, 20.0]  # one liver: halves joined through the mass
    assert m.single_box(lm, 1, [], 16, 0.1) == (None, "split_instance")   # without the region: two halves
    lm2 = np.zeros((30, 30), np.uint8)
    lm2[2:22, 2:22] = 1
    lm2[26:28, 26:28] = 1                                 # 4 px apart: 1% of the liver -> still boxed
    assert m.single_box(lm2, 1, [], 16, 0.1) == ([2.0, 2.0, 20.0, 20.0], "ok")
    assert m.single_box(np.zeros((4, 4), np.uint8), 1, [], 16, 0.1) == (None, "absent")


def test_window_and_slice_names_are_deterministic_and_source_specific(tmp_path):
    ws = [[90, 150], [50, 350], [40, 400]]
    assert m.window_for("hcc_tace_seg", "HCC_001", -100.0, ws) == m.window_for("hcc_tace_seg", "HCC_001", -100.0, ws)
    assert {m.window_for("hcc_tace_seg", "HCC_001", z, ws) for z in np.arange(-300, -50, 2.5)} == {(90.0, 150.0),
                                                                                                    (50.0, 350.0),
                                                                                                    (40.0, 400.0)}
    a = m.slice_png(tmp_path, "HCC_001", -100.0, (90.0, 150.0), "_fetch/tcia/HCC_001/s1/00000001.dcm")
    b = m.slice_png(tmp_path, "HCC_001", -100.0, (90.0, 150.0), "_fetch/tcia/HCC_001/s2/00000001.dcm")
    assert a != b and a.parent == b.parent == tmp_path / "HCC_001"
    assert a.name.startswith("HCC_001_z-0100.00_") and a.name.endswith("_c90_w150.png")


# ---- synthetic DICOM ------------------------------------------------------------------------------------------------
N, PX, DZ, NZ = 32, 1.0, 2.5, 6          # 32 x 32 px of 1 mm, 6 slices 2.5 mm apart
NAMES = ["Liver", "Mass", "Portal vein", "Abdominal aorta"]


def _uid(*parts):
    return "1.2.826.0.1.3680043.77." + ".".join(str(p) for p in parts)


def _save(ds, path: Path, sop_class: str, sop_uid: str) -> None:
    from pydicom.dataset import FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID = sop_class, sop_uid
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.file_meta = meta
    ds.SOPClassUID, ds.SOPInstanceUID = sop_class, sop_uid
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.save_as(path, enforce_file_format=True)


def _masks(necrosis: bool = False) -> dict[str, np.ndarray]:
    """Non-overlapping toy segments on the CT grid (slices x rows x cols)."""
    v = {n: np.zeros((NZ, N, N), bool) for n in NAMES + ["Necrosis"]}
    v["Liver"][:, 8:28, 4:24] = True
    v["Mass"][1:5, 12:18, 8:14] = True
    v["Portal vein"][:, 20:22, 14:22] = True
    v["Abdominal aorta"][2:, 20:25, 26:31] = True
    if necrosis:
        v["Mass"][3, 14:16, 10:12] = False                # Necrosis in a hole of the Mass (HCC_017)
        v["Necrosis"][3, 14:16, 10:12] = True
    v["Liver"] &= ~(v["Mass"] | v["Portal vein"] | v["Necrosis"])
    if necrosis:
        v["Liver"][3, 14:16, 10:12] = False
    return v


def _hu(vessel: float) -> np.ndarray:
    hu = np.full((NZ, N, N), -100.0)
    v = _masks()
    hu[v["Liver"]], hu[v["Mass"]], hu[v["Portal vein"]], hu[v["Abdominal aorta"]] = 100, 60, vessel, 250
    return hu


def _ct(root: Path, pid: str, series: str, acqs: dict) -> dict:
    """CT instances of one series: {acquisition number: HU volume}, all acquisitions at the same z positions."""
    from pydicom.dataset import Dataset
    from pydicom.uid import CTImageStorage
    sops, i = {}, 0
    for acq, vol in acqs.items():
        for k in range(NZ):
            ds = Dataset()
            ds.Modality, ds.PatientID, ds.SeriesInstanceUID, ds.AcquisitionNumber = "CT", pid, series, acq
            ds.ImagePositionPatient, ds.ImageOrientationPatient = [0.0, 0.0, DZ * k], list(EYE)
            ds.PixelSpacing, ds.Rows, ds.Columns = [PX, PX], N, N
            ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
            ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
            ds.RescaleSlope, ds.RescaleIntercept = 1, -1024
            ds.PixelData = (vol[k] + 1024).astype(np.uint16).tobytes()
            i += 1
            sop = f"{series}.{i}"
            _save(ds, root / pid / series / f"{i:08d}.dcm", CTImageStorage, sop)
            sops.setdefault(k, []).append(sop)
    (root / pid / series / ".done").write_text("{}")
    return sops


def _seg(root: Path, pid: str, series: str, masks: dict, cites: dict, names=NAMES, rotate=False, shift_rows=0) -> None:
    """One multi-frame BINARY SEG (one frame per segment and position, dcmqi layout). rotate: stored rotated by 180
    degrees with its origin on the CT grid's far corner (HCC_003); shift_rows: SEG grid shift_rows mm posterior of the
    CT grid, so CT row r is SEG row r - shift_rows (HCC_019)."""
    from pydicom.dataset import Dataset
    from pydicom.pixels import pack_bits
    from pydicom.uid import SegmentationStorage
    ds = Dataset()
    ds.Modality, ds.PatientID, ds.SeriesInstanceUID, ds.SegmentationType = "SEG", pid, series, "BINARY"
    ds.Rows, ds.Columns, ds.SamplesPerPixel, ds.PhotometricInterpretation = N, N, 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 1, 1, 0, 0
    items = []
    for i, name in enumerate(names, 1):
        s, code = Dataset(), Dataset()
        code.CodeValue, code.CodingSchemeDesignator, code.CodeMeaning = str(i), "SCT", name
        s.SegmentNumber, s.SegmentLabel, s.SegmentedPropertyTypeCodeSequence = i, name, [code]
        items.append(s)
    ds.SegmentSequence = items
    shared, po, pm = Dataset(), Dataset(), Dataset()
    po.ImageOrientationPatient = [-1.0, 0.0, 0.0, 0.0, -1.0, 0.0] if rotate else list(EYE)
    pm.PixelSpacing, pm.SliceThickness = [PX, PX], DZ
    shared.PlaneOrientationSequence, shared.PixelMeasuresSequence = [po], [pm]
    ds.SharedFunctionalGroupsSequence = [shared]
    origin = [(N - 1) * PX, (N - 1) * PX] if rotate else [0.0, shift_rows * PX]
    frames, pixels = [], []
    for i, name in enumerate(names, 1):
        for k in range(NZ):
            fr, pp, si, der = Dataset(), Dataset(), Dataset(), Dataset()
            pp.ImagePositionPatient = origin + [DZ * k]
            si.ReferencedSegmentNumber = i
            srcs = []
            for u in cites.get(k, []):
                src = Dataset()
                src.ReferencedSOPInstanceUID = u
                srcs.append(src)
            der.SourceImageSequence = srcs
            fr.PlanePositionSequence, fr.SegmentIdentificationSequence = [pp], [si]
            fr.DerivationImageSequence = [der]
            frames.append(fr)
            mk = masks[name][k]
            if rotate:
                mk = mk[::-1, ::-1]
            if shift_rows:
                mk = np.vstack([mk[shift_rows:], np.zeros((shift_rows, N), bool)])
            pixels.append(mk)
    ds.PerFrameFunctionalGroupsSequence, ds.NumberOfFrames = frames, len(frames)
    ds.PixelData = pack_bits(np.stack(pixels).astype(np.uint8))
    _save(ds, root / pid / series / "00000001.dcm", SegmentationStorage, f"{series}.99")
    (root / pid / series / ".done").write_text("{}")


def _patient(root: Path, idx: int, acqs=None, names=NAMES, necrosis=False, extra=None, cite=True, **kw) -> str:
    pid = f"HCC_{idx:03d}"
    sops = _ct(root, pid, _uid(idx, 1), acqs or {1: _hu(180.0)})
    masks = _masks(necrosis)
    if extra:
        masks.update(extra)
    _seg(root, pid, _uid(idx, 2), masks, sops if cite else {}, names=names, **kw)
    return pid


ARGS = {"root": "_fetch/tcia", "patient_glob": "HCC_[0-9][0-9][0-9]",
        "segment_label_attr": "SegmentedPropertyTypeCodeSequence[0].CodeMeaning",
        "segment_map": {"Liver": "Liver", "Mass": "Mass", "Portal vein": "Portal vein",
                        "Abdominal aorta": "Abdominal aorta", "Necrosis": None},
        "hold_out_classes": ["Portal vein"], "exclude_patients": ["HCC_009"],
        "acquisition_tie_break": {"vessel": "Portal vein", "reference": "Liver", "min_margin_hu": 25},
        "z_tol_mm": 1.25, "xy_tol_mm": 0.05, "max_grid_shift_mm": 30, "min_coverage_frac": 0.9,
        "instance_min_mm3": {"Liver": 5, "Mass": 5, "Abdominal aorta": 5},
        "region_classes": {"Liver": ["Mass", "Portal vein"]},
        "box_classes": ["Liver", "Mass", "Abdominal aorta"], "single_box_classes": ["Liver", "Abdominal aorta"],
        "box_min_area": 16, "max_outside_frac": 0.1, "mask_min_px": 16,
        "class_priority": ["Abdominal aorta", "Mass", "Liver"],
        "slices_per_class": {"Abdominal aorta": 6, "Mass": 6, "Liver": 6},
        "class_min_mm2": {"Abdominal aorta": 20, "Mass": 20, "Liver": 100}, "min_gap_mm": 1.0,
        "ct_windows": [[50, 350]], "workers": 1}


def _entry(**over) -> dict:
    e = dict(load_entries()["hcc_tace_seg"])
    e["adapter_args"] = {**ARGS, **over}
    return e


@pytest.fixture()
def toy(tmp_path):
    raw = tmp_path / "hcc_tace_seg"
    root = raw / "_fetch" / "tcia"
    _patient(root, 1)                                                     # reference
    _patient(root, 2, rotate=True)                                        # HCC_003-like
    _patient(root, 3, shift_rows=5)                                       # HCC_019-like
    _patient(root, 4, acqs={1: _hu(105.0), 2: _hu(180.0)})                # arterial + portal venous, co-located
    _patient(root, 5, acqs={1: _hu(105.0), 2: _hu(115.0)})                # ambiguous tie (5 vs 15 HU)
    _patient(root, 6, names=NAMES[:2] + ["Necrosis"] + NAMES[2:], necrosis=True)   # HCC_017-like
    spleen = np.zeros((NZ, N, N), bool)
    spleen[:, 1:4, 26:30] = True
    _patient(root, 7, names=NAMES + ["Spleen"], extra={"Spleen": spleen})  # unmapped non-empty segment
    _patient(root, 8, cite=False)                                         # HCC_048-like: no references
    bad = root / "HCC_009" / _uid(9, 1)                                   # excluded: must never be opened
    bad.mkdir(parents=True)
    (bad / "00000001.dcm").write_bytes(b"not a dicom file")
    (bad / ".done").write_text("{}")
    return raw


def _run(raw, **over):
    stats = Counter()
    recs = list(iter_dataset(_entry(**over), raw, raw.parent / "work", stats, source="raw"))
    return recs, stats


def test_end_to_end_synthetic(toy):
    recs, stats = _run(toy)
    by = Counter(r["group"] for r in recs)
    assert set(by) == {"HCC_001", "HCC_002", "HCC_003", "HCC_004", "HCC_006"}
    assert stats["skip:excluded_patient"] == 1 and stats["skip:ambiguous_acquisition"] == 1
    assert stats["skip:unmapped_segment"] == 1 and stats["skip:no_cited_instance_fetched"] == 1
    assert stats["grid_shift_px:5,0"] == 1 and stats["acquisition_chosen_by_vessel_contrast"] == 1
    assert stats["slices_with_dropped_segment"] == 1 and stats["invalid_records"] == 0
    for r in recs:
        assert r["official_split"] == "train" and r["split"] in ("train", "holdout") and r["count"] is None
        assert "Portal vein" not in set(r["labels"]) | set(r["mask_labels"]) | set(r["box_labels"])
        assert "3" not in r["mask_values"] and r["relpath"].startswith(f"_fetch/tcia/{r['group']}/")
        lm = np.asarray(Image.open(r["mask"]))
        assert (lm == 3).sum() == 16                       # held-out vessel pixels stay in the label map
        assert Image.open(r["image"]).size == (N, N) == tuple(r["size"])
    ref = {r["z_mm"]: r for r in recs if r["group"] == "HCC_001"}
    assert sorted(ref) == [0.0, 2.5, 5.0, 7.5, 10.0, 12.5]
    r5 = ref[5.0]
    assert r5["mask_labels"] == ["Abdominal aorta", "Liver", "Mass"]
    assert dict(zip(r5["box_labels"], map(tuple, r5["boxes"]))) == {
        "Liver": (4.0, 8.0, 20.0, 20.0), "Mass": (8.0, 12.0, 6.0, 6.0), "Abdominal aorta": (26.0, 20.0, 5.0, 5.0)}
    assert ref[0.0]["mask_labels"] == ["Liver"]
    # rotated and shifted SEGs give the reference label maps
    for pid in ("HCC_002", "HCC_003"):
        got = {r["z_mm"]: np.asarray(Image.open(r["mask"])) for r in recs if r["group"] == pid}
        assert sorted(got) == sorted(ref)
        for z, lm in got.items():
            assert np.array_equal(lm, np.asarray(Image.open(ref[z]["mask"]))), (pid, z)
    # co-located acquisitions: the portal venous one (vessel 180 HU vs liver 100) is used
    tie = [r for r in recs if r["group"] == "HCC_004"]
    assert {r["acquisition"] for r in tie} == {"2"}
    img = np.asarray(Image.open(tie[0]["image"])).astype(int)
    lm = np.asarray(Image.open(tie[0]["mask"]))
    assert img[lm == 3].mean() > img[lm == 1].mean() + 40              # bright vessel in the rendered slice
    # dropped segment: the Necrosis slice (z 7.5) is never used
    assert sorted(r["z_mm"] for r in recs if r["group"] == "HCC_006") == [0.0, 2.5, 5.0, 10.0, 12.5]


def test_end_to_end_holdout_namespace_and_rerun(toy):
    recs, _ = _run(toy)
    again, _ = _run(toy)                                  # slices are written once; records are stable
    assert [(r["relpath"], r["image"], r["boxes"]) for r in recs] == [(r["relpath"], r["image"], r["boxes"])
                                                                      for r in again]
    ns, _ = _run(toy, holdout_namespace="shared_ns")
    ctx = Context({"id": "shared_ns"}, toy, toy, {})
    assert all(r["split"] == ctx.assign(r["group"]) for r in ns)


def test_shift_needs_permission_and_unmapped_empty_segment_is_ignored(toy):
    recs, stats = _run(toy, max_grid_shift_mm=0)
    assert "HCC_003" not in {r["group"] for r in recs} and stats["skip:no_cited_instance_on_grid"] == 1
    root = toy / "_fetch" / "tcia"
    _patient(root, 10, names=NAMES + ["Spleen"], extra={"Spleen": np.zeros((NZ, N, N), bool)})
    recs, _ = _run(toy)
    assert "HCC_010" in {r["group"] for r in recs}


def test_params_validation(tmp_path):
    def ctx(**over):
        e = _entry(**over)
        return Context(e, tmp_path, tmp_path, e["adapter_args"])
    p = m._params(ctx())
    assert p["held_out"] == [3] and p["emitted"] == [1, 2, 4] and p["max_shift_mm"] == 30.0
    with pytest.raises(AdapterError, match="unknown classes"):
        m._params(ctx(hold_out_classes=["Vessel"]))
    with pytest.raises(AdapterError, match="held-out classes"):
        m._params(ctx(box_classes=["Liver", "Portal vein"]))
    with pytest.raises(AdapterError, match="acquisition_tie_break"):
        m._params(ctx(acquisition_tie_break={}))
    with pytest.raises(AdapterError, match="segment_map"):
        m._params(ctx(segment_map={"Liver": "liver"}))
    with pytest.raises(AdapterError, match="must name exactly"):
        m._params(ctx(slices_per_class={"Mass": 3}))


def test_series_allowlist_build_rules():
    """fetch_lists/hcc_tace_seg_series.build: SEGs first; then the CT series each SEG references (same patient and
    study), or every CT series of the SEG's study when the reference does not resolve; post-TACE studies never."""
    from data_engine.fetch_lists import hcc_tace_seg_series as fl

    def row(uid, pid, study, mod):
        return {"SeriesInstanceUID": uid, "PatientID": pid, "StudyInstanceUID": study, "Modality": mod}
    rows = [row("seg1", "HCC_001", "pre1", "SEG"), row("ct1a", "HCC_001", "pre1", "CT"),
            row("ct1b", "HCC_001", "pre1", "CT"), row("ct1post", "HCC_001", "post1", "CT"),
            row("seg2", "HCC_002", "pre2", "SEG"), row("ct2a", "HCC_002", "pre2", "CT"),
            row("ct2b", "HCC_002", "pre2", "CT"), row("ct2post", "HCC_002", "post2", "CT"),
            row("seg3", "HCC_003", "pre3", "SEG"), row("ct3", "HCC_003", "pre3", "CT")]
    refs = {"seg1": {"patient": "HCC_001", "study": "pre1", "series": ["ct1a"]},
            "seg2": {"patient": "HCC_002", "study": "pre2", "series": []}}          # HCC_048-like: no reference
    res = fl.build(rows, refs)
    assert {i["uid"]: i["role"] for i in res["series"]} == {
        "seg1": "seg", "ct1a": "ct", "seg2": "seg", "ct2a": "ct_unresolved", "ct2b": "ct_unresolved", "seg3": "seg"}
    assert res["segs_not_on_disk"] == ["HCC_003"] and [u["patient"] for u in res["unresolved"]] == ["HCC_002"]
    assert (res["seg_series"], res["ct_series"]) == (3, 3)
    refs["seg1"] = {"patient": "HCC_001", "study": "pre1", "series": ["ct1post"]}   # another study: unresolved
    assert {i["uid"] for i in fl.build(rows, refs)["series"] if i["role"] == "ct_unresolved"} >= {"ct1a", "ct1b"}
    with pytest.raises(ValueError, match="differ"):
        fl.build(rows, {"seg1": {"patient": "HCC_009", "study": "pre1", "series": ["ct1a"]}})


def test_committed_series_allowlist():
    """The allowlist the download used: 105 SEGs + the 107 CT series they cite, all in each SEG's own (pre-TACE) study."""
    import json
    from data_engine.fetch_lists import hcc_tace_seg_series as fl
    d = json.loads(fl.OUT.read_text())
    assert d["patients"] == d["seg_series"] == 105 and d["ct_series"] == 107 and not d["segs_not_on_disk"]
    segs = {(i["patient"], i["study"]) for i in d["series"] if i["role"] == "seg"}
    assert len(segs) == 105 and len({i["uid"] for i in d["series"]}) == 212
    assert all((i["patient"], i["study"]) in segs for i in d["series"] if i["role"] != "seg")
    assert [u["patient"] for u in d["unresolved"]] == ["HCC_048"]


def test_registry_args_match_the_code():
    """The registry entry's operational args parse, hold out Portal vein and keep the worker cap."""
    e = load_entries()["hcc_tace_seg"]
    a = e["adapter_args"]
    p = m._params(Context(e, Path("/nonexistent"), Path("/nonexistent"), a))
    assert p["held_out"] == [3] and "Portal vein" not in a["box_classes"]
    assert a["segment_map"]["Necrosis"] is None
    # HCC_012: arterial phase; the other five: SEG misregistered against the CT it cites (alignment_check)
    assert a["exclude_patients"] == ["HCC_005", "HCC_009", "HCC_012", "HCC_016", "HCC_027", "HCC_043"]
    assert int(a["workers"]) <= m.MAX_WORKERS == 6
