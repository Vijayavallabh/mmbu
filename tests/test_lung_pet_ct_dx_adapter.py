"""Lung-PET-CT-Dx adapter: VOC parsing, box conversion, SOP-UID join, sampling and windows on synthetic data, and an
end-to-end run over a tiny synthetic raw tree (CT and fused PET/CT DICOMs, annotation folders)."""
import json
from collections import Counter

import numpy as np
import pytest
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom import lung_pet_ct_dx as m

SHAPE = (32, 32)
LABEL_VALUES = {"A": "A", "a": "A", "B": "B", "b": "B", "E": "E", "G": "G", "g": "G"}
PARAMS = {"ct_windows_mediastinal": [[40.0, 350.0]], "ct_windows_lung": [[-700.0, 1400.0]], "lung_window_prob": 0.35,
          "mediastinal_min_solid": 0.4}


def _voc(objects, size=(32, 32)):
    """A LabelImg-style file whose submitter fields hold a marker that must never reach the output."""
    objs = "".join(f"<object><name>{n}</name><pose>Unspecified</pose><truncated>0</truncated><Difficult>0</Difficult>"
                   f"<bndbox><xmin>{b[0]}</xmin><ymin>{b[1]}</ymin><xmax>{b[2]}</xmax><ymax>{b[3]}</ymax></bndbox>"
                   f"</object>" for n, b in objects)
    return (f'<annotation verified="no"><folder>SECRET</folder><filename>SECRET.png</filename>'
            f"<path>/home/SECRET/x.png</path><source>Unknow<database>Unknown</database></source>"
            f"<size><width>{size[0]}</width><height>{size[1]}</height><depth>1</depth></size>"
            f"<segmented>0</segmented>{objs}</annotation>")


def test_parse_voc_reads_only_size_and_objects(tmp_path):
    p = tmp_path / "1.2.3.xml"
    p.write_text(_voc([("A", (286, 310, 355, 402)), ("a", (10, 20, 30, 40))], size=(512, 512)))
    doc = m.parse_voc(p)
    assert doc == {"width": 512, "height": 512, "objects": [{"name": "A", "box": (286.0, 310.0, 355.0, 402.0)},
                                                            {"name": "a", "box": (10.0, 20.0, 30.0, 40.0)}]}
    assert "SECRET" not in repr(doc)


@pytest.mark.parametrize("data", [
    b"\x00\x05\x16\x07\x00\x02\x00\x00Mac OS X        \x00\x02",                      # AppleDouble resource fork
    b"<annotation><size><width>512</width></size></annotation>",                      # no height
    b"<annotation><size><width>512</width><height>512</height></size><object><name>A</name></object></annotation>",
    b"<annotation><size><width>512</width><height>512</height></size><object><name>A</name><bndbox><xmin>1</xmin>"
    b"<ymin>2</ymin><xmax>x</xmax><ymax>4</ymax></bndbox></object></annotation>",       # non-numeric coordinate
    b"<LidcReadMessage/>",
])
def test_parse_voc_rejects_other_files(tmp_path, data):
    p = tmp_path / "bad.xml"
    p.write_bytes(data)
    with pytest.raises(AdapterError):
        m.parse_voc(p)


def test_voc_to_xywh_converts_clips_and_drops_degenerate():
    assert m.voc_to_xywh((286, 310, 355, 402), 512, 512) == [286.0, 310.0, 69.0, 92.0]
    assert m.voc_to_xywh((-5, 10, 600, 20), 512, 512) == [0.0, 10.0, 512.0, 10.0]
    assert m.voc_to_xywh((500, 10, 520, 30), 505, 512) == [500.0, 10.0, 5.0, 20.0]
    assert m.voc_to_xywh((215, 286, 215, 286), 512, 512) is None                     # A0188's point box
    assert m.voc_to_xywh((511.5, 0, 530, 10), 512, 512) is None                      # < 1 px left after clipping
    assert m.voc_to_xywh((30, 30, 10, 40), 512, 512) is None                         # swapped corners


def test_subject_ids_and_name_check():
    assert m.patient_subject("Lung_Dx-A0001") == "A0001" and m.patient_subject("Lung_Dx-E0005") == "E0005"
    assert m.patient_subject("Lung_Dx-A001") is None and m.patient_subject("LIDC-IDRI-0001") is None
    assert m.name_check("a", "A", LABEL_VALUES) == "ok" and m.name_check("b", "B", LABEL_VALUES) == "ok"
    assert m.name_check("B", "A", LABEL_VALUES) == "mismatch" and m.name_check("a", "B", LABEL_VALUES) == "mismatch"
    assert m.name_check("Q", "A", LABEL_VALUES) == "unknown" and m.name_check("A0192", "A", LABEL_VALUES) == "unknown"


def _entry(folder, stem, box=(1, 1, 9, 9)):
    return {"folder": folder, "stem": stem, "relpath": f"Annotation/{folder}/{stem}.xml",
            "doc": {"width": 512, "height": 512, "objects": [{"name": "A", "box": box}]}}


@pytest.mark.parametrize("reverse", [False, True])
def test_select_annotations_joins_by_sop_uid_and_prefers_the_home_folder(reverse):
    sop_index = {"1": {"patient": "Lung_Dx-A0003"}, "2": {"patient": "Lung_Dx-A0251"}, "3": None,
                 "4": {"patient": "Lung_Dx-B0001"}}
    entries = [_entry("A0004", "1", (1, 1, 9, 9)), _entry("A0003", "1", (2, 2, 9, 9)),   # copy in another folder
               _entry("A0266", "2"),                                                   # filed under another id only
               _entry("A0001", "3"),                                                   # UID held by two files
               _entry("A0001", "4"),                                                   # A folder, B patient
               _entry("A0001", "5")]                                                   # UID in no fetched file
    stats = Counter()
    out = m.select_annotations(entries[::-1] if reverse else entries, sop_index, stats)
    assert sorted(out) == ["1", "2"]
    assert out["1"]["folder"] == "A0003" and out["1"]["doc"]["objects"][0]["box"] == (2, 2, 9, 9)
    assert out["2"]["folder"] == "A0266" and out["2"]["slice"] == {"patient": "Lung_Dx-A0251"}
    assert stats == Counter({"xml_cross_filed": 2, "xml_duplicates_dropped": 1, "xml_duplicates_dropped:boxes_differ": 1,
                             "skip:xml_sop_uid_ambiguous": 1, "skip:xml_folder_letter_differs_from_image_patient": 1,
                             "skip:xml_unmatched": 1})


def test_slice_kind():
    axial = [1, 0, 0, 0, 1, 0]
    assert m.slice_kind("CT", "MONOCHROME2", 1, ["ORIGINAL", "PRIMARY", "AXIAL"], axial) == "ct"
    assert m.slice_kind("CT", "RGB", 3, ["DERIVED", "SECONDARY", "OTHER", "CSA FUSED MPR"], None) == "fused_pet_ct"
    assert m.slice_kind("CT", "RGB", 3, ["DERIVED", "SECONDARY"], None) == "other:colour"
    assert m.slice_kind("CT", "MONOCHROME2", 1, ["ORIGINAL", "PRIMARY", "LOCALIZER"], [1, 0, 0, 0, 0, -1]) == \
        "other:not_axial"
    assert m.slice_kind("CT", "MONOCHROME2", 1, ["ORIGINAL"], None) == "other:no_orientation"
    assert m.slice_kind("PT", "MONOCHROME2", 1, ["ORIGINAL"], axial) == "other:modality"


def test_allocate_spread_and_sample_subject():
    assert m.allocate([10, 3], 8) == [5, 3] and m.allocate([10, 10], 12) == [6, 6]
    assert m.allocate([1, 1], 12) == [1, 1] and m.allocate([4], 0) == [0] and m.allocate([], 5) == []
    assert m.spread(4, 12) == [0, 1, 2, 3] and m.spread(10, 4) == [1, 3, 6, 8]
    assert m.spread(10, 2, 0.25) == [1, 6] and m.spread(10, 2, 0.75) == [3, 8]
    assert m.sample_subject([10, 10], 4) == [[1, 6], [3, 8]]                         # sibling series interleave
    assert m.sample_subject([3, 20], 12) == [[0, 1, 2], [1, 3, 6, 8, 10, 12, 15, 17, 19]]
    picks = m.sample_subject([40, 25, 2], 12)
    assert [len(p) for p in picks] == [5, 5, 2] and all(len(set(p)) == len(p) for p in picks)


def test_core_solid_fraction_and_window_choice():
    hu = np.full((32, 32), -800.0)
    hu[12:20, 12:16] = 40.0                                     # half of the box core (x 12-19, y 12-19) is solid
    assert m.core_solid_fraction(hu, [8, 8, 16, 16], -100) == pytest.approx(0.5)
    assert m.core_solid_fraction(hu, [0, 0, 6, 6], -100) == 0.0
    assert m.choose_window("s", [0.1], PARAMS) == ("lung_subsolid", [-700.0, 1400.0])
    assert m.choose_window("s", [0.9, 0.39], PARAMS)[0] == "lung_subsolid"           # every box must be solid enough
    assert m.choose_window("s", [0.9], {**PARAMS, "lung_window_prob": 0.0}) == ("mediastinal", [40.0, 350.0])
    assert m.choose_window("s", [0.9], {**PARAMS, "lung_window_prob": 1.0}) == ("lung", [-700.0, 1400.0])
    kinds = Counter(m.choose_window(f"g::series::{i}", [1.0], PARAMS)[0] for i in range(2000))
    assert kinds["lung"] / 2000 == pytest.approx(0.35, abs=0.04)
    assert all(m.choose_window(f"x{i}", [1.0], PARAMS) == m.choose_window(f"x{i}", [1.0], PARAMS) for i in range(20))
    img = m.window_u8(np.array([[-200.0, 40.0, 300.0]]), 40, 350)
    assert img.tolist() == [[0, 128, 255]]


# ---- end to end ------------------------------------------------------------------------------------------------------
def _dicom(path, sop, patient, series, z=None, hu=None, fused=False):
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID = CTImageStorage, sop
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID, ds.SOPInstanceUID, ds.Modality = CTImageStorage, sop, "CT"
    ds.PatientID, ds.SeriesInstanceUID, ds.InstanceNumber = patient, series, 1
    ds.Rows, ds.Columns = SHAPE
    if fused:                                                   # Siemens fused PET/CT render: RGB, no geometry
        ds.ImageType = ["DERIVED", "SECONDARY", "OTHER", "CSA FUSED MPR"]
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 8, 8, 7, 0
        ds.SamplesPerPixel, ds.PhotometricInterpretation, ds.PlanarConfiguration = 3, "RGB", 0
        ds.PixelData = np.zeros(SHAPE + (3,), np.uint8).tobytes()
    else:
        ds.ImageType = ["ORIGINAL", "PRIMARY", "AXIAL"]
        ds.ImagePositionPatient, ds.ImageOrientationPatient = [0, 0, z], [1, 0, 0, 0, 1, 0]
        ds.PixelSpacing = [0.7, 0.7]
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 1
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.RescaleSlope, ds.RescaleIntercept = 1, -1024
        ds.PixelData = (hu + 1024).astype(np.int16).tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.save_as(path, enforce_file_format=True)


def _slice(tumour_hu=40.0, second=False):
    hu = np.full(SHAPE, -800, np.int16)
    hu[10:18, 8:16] = tumour_hu                                 # the box (8, 10, 16, 18) in VOC corners
    if second:
        hu[20:30, 20:30] = 30                                   # a second tumour, box (20, 20, 30, 30)
    return hu


def _raw(tmp_path):
    raw = tmp_path / "lung_pet_ct_dx"
    tcia = raw / "_fetch" / "tcia"
    (tcia / "_manifests").mkdir(parents=True)
    for i in range(5):                                           # A0001: 5 CT slices, z = -10 i; slice 3 ground glass
        _dicom(tcia / "Lung_Dx-A0001" / "1.1" / f"{i + 1:08d}.dcm", f"1.1.{i}", "Lung_Dx-A0001", "1.1", -10.0 * i,
               _slice(-600.0 if i == 3 else 40.0))
    _dicom(tcia / "Lung_Dx-A0001" / "1.9" / "00000001.dcm", "1.9.0", "Lung_Dx-A0001", "1.9", 0.0, _slice())  # no .done
    for i in range(2):
        _dicom(tcia / "Lung_Dx-A0002" / "2.1" / f"{i + 1:08d}.dcm", f"2.1.{i}", "Lung_Dx-A0002", "2.1", -5.0 * i, _slice())
    _dicom(tcia / "Lung_Dx-A0002" / "2.2" / "00000001.dcm", "2.2.0", "Lung_Dx-A0002", "2.2", fused=True)
    _dicom(tcia / "Lung_Dx-G0001" / "3.1" / "00000001.dcm", "3.1.0", "Lung_Dx-G0001", "3.1", 0.0, _slice(second=True))
    for d in ("Lung_Dx-A0001/1.1", "Lung_Dx-A0002/2.1", "Lung_Dx-A0002/2.2", "Lung_Dx-G0001/3.1"):
        (tcia / d / ".done").write_text("{}")
    box = (8, 10, 16, 18)
    xmls = {"A0001/1.1.0.xml": _voc([("A", box)]), "A0001/1.1.1.xml": _voc([("a", box), ("A", (5, 5, 5, 5))]),
            "A0001/1.1.2.xml": _voc([("A", box)]), "A0001/1.1.3.xml": _voc([("A", box)]),
            "A0001/1.1.4.xml": _voc([("A", box)]), "A0001/9.9.9.xml": _voc([("A", box)]),
            "A0003/2.1.0.xml": _voc([("A", (9, 11, 15, 17))]), "A0003/1.1.0.xml": _voc([("A", (1, 1, 30, 30))]),
            "A0002/2.2.0.xml": _voc([("A", box)]), "A0002/2.1.1.xml": _voc([("A", box)], size=(64, 64)),
            "A0060/1.1.3.xml": _voc([("A", box)]), "B0001/1.1.1.xml": _voc([("B", box)]),
            "G0001/3.1.0.xml": _voc([("g", box), ("B", (20, 20, 30, 30))])}
    for rel, text in xmls.items():
        (raw / "Annotation" / rel).parent.mkdir(parents=True, exist_ok=True)
        (raw / "Annotation" / rel).write_text(text)
    (raw / "Annotation" / "A0001" / "7.7.7.xml").write_bytes(b"\x00\x05\x16\x07\x00\x02\x00\x00Mac OS X        ")
    (raw / "Annotation" / "A0058").mkdir()
    return raw


def _ctx(raw, args):
    entry = {"id": "lung_pet_ct_dx_histology", "source": {"download_group": "lung_pet_ct_dx"},
             "split": {"use": ["train", "val"]}, "labels": [{"native": n} for n in "ABEG"]}
    base = {"skip_subjects": ["A0060"], "label_values": LABEL_VALUES, "max_slices_per_subject": 4,
            "lung_window_prob": 0.0, "workers": 1}
    return Context(entry, raw, raw.parent / "work", {**base, **args})


def test_iter_records_end_to_end(tmp_path):
    raw = _raw(tmp_path)
    ctx = _ctx(raw, {})
    recs = list(m.iter_records(ctx))
    assert [(r["group"], r["relpath"].rsplit("/", 2)[-2], r["labels"]) for r in recs] == \
        [("Lung_Dx-A0001", "1.1", ["A"])] * 4 + [("Lung_Dx-A0002", "2.1", ["A"]), ("Lung_Dx-G0001", "3.1", ["G"])]
    by_sop = {r["annotation"].rsplit("/", 1)[-1][:-4]: r for r in recs}
    assert sorted(by_sop) == ["1.1.0", "1.1.1", "1.1.3", "1.1.4", "2.1.0", "3.1.0"]       # 1.1.2 is beyond the cap
    assert [r["relpath"] for r in recs[:4]] == [f"_fetch/tcia/Lung_Dx-A0001/1.1/0000000{i}.dcm" for i in (5, 4, 2, 1)]
    assert by_sop["1.1.0"]["boxes"] == [[8.0, 10.0, 8.0, 8.0]] and by_sop["1.1.0"]["annotation"] == "Annotation/A0001/1.1.0.xml"
    assert by_sop["1.1.1"]["boxes"] == [[8.0, 10.0, 8.0, 8.0]]                           # point box dropped
    assert by_sop["2.1.0"]["annotation"] == "Annotation/A0003/2.1.0.xml" and by_sop["2.1.0"]["boxes"] == [[9.0, 11.0, 6.0, 6.0]]
    assert by_sop["3.1.0"]["box_labels"] == ["G", "G"] and len(by_sop["3.1.0"]["boxes"]) == 2
    assert all(r["box_labels"] == r["labels"] * len(r["boxes"]) and r["size"] == [32, 32] for r in recs)
    assert all(r["official_split"] == "train" and r["split"] in ("train", "holdout") for r in recs)
    assert by_sop["1.1.3"]["ct_window_kind"] == "lung_subsolid" and by_sop["1.1.3"]["ct_window"] == [-700.0, 1400.0]
    assert all(r["ct_window_kind"] == "mediastinal" for k, r in by_sop.items() if k != "1.1.3")
    for r in recs:
        img = np.asarray(Image.open(r["image"]))
        assert img.shape == SHAPE and img.dtype == np.uint8
        assert r["image"].startswith(str(raw / "_derived" / "slices" / r["group"]))
        assert f"_c{r['ct_window'][0]:g}_w{r['ct_window'][1]:g}.png" in r["image"]
    solid = np.asarray(Image.open(by_sop["1.1.0"]["image"]))
    assert solid[10:18, 8:16].min() == 128 and solid[0, 0] == 0                         # 40 HU mid-grey, lung black
    st = ctx.stats
    assert st["skip:series_download_incomplete"] == 1 and st["dicom_files:ct"] == 8 and st["dicom_files:fused_pet_ct"] == 1
    assert st["xml_skipped:skip_subjects"] == 1 and st["xml_files_read"] == 13 and st["skip:xml_unreadable"] == 1
    assert st["skip:xml_unmatched"] == 1 and st["skip:xml_folder_letter_differs_from_image_patient"] == 1
    assert st["xml_cross_filed"] == 2 and st["xml_duplicates_dropped"] == 1 and st["xml_duplicates_dropped:boxes_differ"] == 1
    assert st["skip:xml_on_fused_pet_ct"] == 1 and st["skip:xml_size_differs_from_slice"] == 1
    assert st["boxes_dropped:degenerate"] == 1 and st["label_name_mismatch:G:B"] == 1 and st["label_name_mismatch:B:B"] == 0
    assert st["slices_usable"] == 7 and st["subjects:A"] == 2 and st["subjects:G"] == 1 and st["window:lung_subsolid"] == 1
    assert not any("SECRET" in k for k in st) and "SECRET" not in json.dumps(recs)
    again = list(m.iter_records(_ctx(raw, {})))                                          # cached PNGs, same records
    assert [(r["image"], r["boxes"], r["split"]) for r in again] == [(r["image"], r["boxes"], r["split"]) for r in recs]


def test_iter_records_checks_label_values(tmp_path):
    raw = _raw(tmp_path)
    with pytest.raises(AdapterError):
        list(m.iter_records(_ctx(raw, {"label_values": {"A": "adenocarcinoma"}})))
    with pytest.raises(AdapterError):
        list(m.iter_records(_ctx(raw, {"max_slices_per_subject": 0})))
