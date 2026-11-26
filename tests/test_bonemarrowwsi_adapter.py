"""BoneMarrowWSI (bonemarrowwsi_cell_type / bonemarrowwsi_leukemia_type): the IDC fetcher (series selection from the
pinned metadata, train patients only; DICOM frame tables and frame range reads, both offset-table length conventions)
on synthetic objects without network, and the adapter on a synthetic raw tree (ROI squares and monolayer regions,
consensus boxes with ignore / no-item / oversized labels, tile completeness, the diagnosis check, split guards). While
the raw download is on disk, the documented counts are also checked on the real files."""
import copy
import io
import json
import xml.sax.saxutils as su
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from PIL import Image

from data_engine import fetchers as F
from data_engine.adapters.core import AdapterError, iter_dataset, raw_available
from data_engine.adapters.custom import bonemarrowwsi as m

REG = Path(__file__).resolve().parents[1] / "data_engine/registry/datasets"
CELL = yaml.safe_load((REG / "bonemarrowwsi_cell_type.yaml").read_text())
LEUK = yaml.safe_load((REG / "bonemarrowwsi_leukemia_type.yaml").read_text())
TR, VA, TE = "A" * 32, "B" * 32, "C" * 32
SOP = "1.2.3.4.5"


# ---- registry ----------------------------------------------------------------------------------------------------------
def test_registry_entries_agree_with_module():
    for e, mode in ((CELL, "cell_type"), (LEUK, "leukemia_type")):
        a = e["adapter_args"]
        assert e["adapter"] == "custom" and e["source"]["download_group"] == m.GROUP and a["mode"] == mode
        assert e["split"]["use"] == ["train"]
    for k in ("train_patients", "val_patients", "test_patients"):
        assert CELL["adapter_args"][k] == LEUK["adapter_args"][k]
    lists = m.split_lists(CELL["adapter_args"])
    assert (len(lists["train"]), len(lists["val"]), len(lists["test"])) == (140, 50, 56)
    assert set(LEUK["adapter_args"]["train_leukemia_type"]) == lists["train"]
    assert Counter(LEUK["adapter_args"]["train_leukemia_type"].values()) == {"ALL": 54, "AML": 52, "CML": 34}
    natives = {lab["native"] for lab in CELL["labels"]}
    a = CELL["adapter_args"]
    assert set(a["no_item_labels"]) | set(a["non_exhaustive_labels"]) <= natives
    assert not set(a["ignore_labels"]) & natives
    assert a["tiles"]["roi_size"] == LEUK["adapter_args"]["tiles"]["roi_size"]
    terms = LEUK["adapter_args"]["diagnosis_terms"]
    assert set(terms) == {lab["native"] for lab in LEUK["labels"]}
    flat = [t for v in terms.values() for t in v]
    assert len(flat) == len(set(flat))


def test_fetch_config_block():
    cfg = F.load_config()["bonemarrowwsi"]
    assert set(cfg["idc"]["whole_series"]) == {CELL["adapter_args"]["ann_series"]["consensus"],
                                               CELL["adapter_args"]["ann_series"]["rois"]}
    notes = [r.get("needs_human") for r in CELL["source"]["download"] if r["method"] == "idc"]
    assert len(notes) == 2 and all(any(s in n for s in cfg["extract"]["resolves"]) for n in notes)


# ---- fetcher: metadata selection ---------------------------------------------------------------------------------------
UU = {k: f"{k * 8}-{k * 4}-{k * 4}-{k * 4}-{k * 12}" for k in "abcdef"}


def test_manifest_and_split_lists():
    text = "# comment\n" + "".join(f"cp s3://idc-open-data/{u}/*  .\n" for u in UU.values())
    assert F.idc_manifest_series(text) == set(UU.values())
    with pytest.raises(F.FetchError):
        F.idc_manifest_series("cp s3://other-bucket/x/* .\n")
    ents = {"x": {"id": "x", "source": {"download_group": "g"}, "adapter_args": {"train_patients": [TR], "val_patients": [VA],
                                                                               "test_patients": [TE]}}}
    assert F.idc_split_patients("g", ents) == {"train": {TR}, "val": {VA}, "test": {TE}}
    ents["y"] = copy.deepcopy(ents["x"])
    ents["y"]["adapter_args"]["train_patients"] = [TR, VA]
    with pytest.raises(F.FetchError):
        F.idc_split_patients("g", ents)


def _rows():
    def r(pid, desc, u, lic="CC BY 4.0", mod="ANN"):
        return {"collection_id": "col", "PatientID": pid, "Modality": mod, "SeriesDescription": desc,
                "SeriesInstanceUID": "uid-" + u, "crdc_series_uuid": u, "license_short_name": lic, "series_size_MB": 0.01,
                "instanceCount": 1}
    return [r(TR, "Consensus", UU["a"]), r(TR, "ROIs", UU["b"]), r(TR, "Session 0", UU["c"]),
            r(VA, "Consensus", UU["d"]), r(TE, "ROIs", UU["e"]), r(TR, "Smear", UU["f"], mod="SM")]


def test_select_series_train_only():
    sel = F.idc_select_series(_rows(), "col", {TR}, ["Consensus", "ROIs"], set(UU.values()))
    assert [s["crdc_series_uuid"] for s in sel] == [UU["a"], UU["b"]]
    with pytest.raises(F.FetchError):                                  # not in the pinned manifest
        F.idc_select_series(_rows(), "col", {TR}, ["Consensus"], {UU["b"]})
    rows = _rows()
    rows[0]["license_short_name"] = "CC BY-NC 4.0"
    with pytest.raises(F.FetchError):
        F.idc_select_series(rows, "col", {TR}, ["Consensus"], set(UU.values()))


def test_tiled_frames():
    assert F.tiled_frames((0, 0, 1024, 1024), 1024, 1024, 3000, 2500) == [0]
    assert F.tiled_frames((1000, 1000, 1100, 1100), 1024, 1024, 3000, 2500) == [0, 1, 3, 4]
    assert F.tiled_frames((2900, 2400, 4000, 4000), 1024, 1024, 3000, 2500) == [8]
    assert F.tiled_frames((5000, 0, 6000, 10), 1024, 1024, 3000, 2500) == []


# ---- fetcher: DICOM frames by range reads -------------------------------------------------------------------------------
def _jpeg(color, size=8) -> bytes:
    b = io.BytesIO()
    Image.new("RGB", (size, size), color).save(b, "JPEG", quality=95)
    return b.getvalue()


def _sm_dicom(frames: list[bytes], quirk: bool, patient=TR, cols=16, rows=16, tile=8) -> bytes:
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.encaps import encapsulate_extended
    from pydicom.uid import JPEGBaseline8Bit
    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = JPEGBaseline8Bit
    ds.file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.77.1.6"
    ds.file_meta.MediaStorageSOPInstanceUID = SOP
    ds.SOPClassUID, ds.SOPInstanceUID, ds.PatientID = "1.2.840.10008.5.1.4.1.1.77.1.6", SOP, patient
    ds.Rows, ds.Columns, ds.TotalPixelMatrixColumns, ds.TotalPixelMatrixRows = tile, tile, cols, rows
    ds.NumberOfFrames, ds.DimensionOrganizationType = len(frames), "TILED_FULL"
    ds.SamplesPerPixel, ds.PhotometricInterpretation, ds.BitsAllocated, ds.BitsStored = 3, "YBR_FULL_422", 8, 8
    ds.HighBit, ds.PixelRepresentation, ds.PlanarConfiguration = 7, 0, 0
    ds.AdmittingDiagnosesDescription = "Acute Myeloid Leukemia"
    data, eot, eotl = encapsulate_extended(frames)
    if quirk:                                                          # lengths that include the 8-byte item header
        eotl = (np.frombuffer(eotl, "<u8") + 8).astype("<u8").tobytes()
    ds.ExtendedOffsetTable, ds.ExtendedOffsetTableLengths = eot, eotl
    ds.PixelData = data
    ds["PixelData"].VR = "OB"
    ds["PixelData"].is_undefined_length = True
    buf = io.BytesIO()
    ds.save_as(buf, enforce_file_format=True)
    return buf.getvalue()


@pytest.mark.parametrize("quirk", [False, True])
def test_fetch_frames_by_range(tmp_path, quirk):
    colors = [(250, 0, 0), (0, 250, 0), (0, 0, 250), (250, 250, 0)]
    blob = _sm_dicom([_jpeg(c) + (b"\0" if i == 1 else b"") for i, c in enumerate(colors)], quirk)
    asked = []

    def fetch(s, e):
        asked.append((s, e))
        return blob[s:e + 1]
    res = F.idc_fetch_frames("https://idc-open-data.s3.amazonaws.com/x/y.dcm", tmp_path, TR, [(9, 9, 12, 12)],
                             fetch=fetch, size=len(blob), expect={"SOPInstanceUID": SOP})
    assert res["frames_wanted"] == 1 and res["frames_fetched"] == 1
    assert sorted(p.name for p in (tmp_path / "frames").iterdir()) == ["3.jpg"]
    with Image.open(tmp_path / "frames" / "3.jpg") as im:
        assert np.abs(np.asarray(im.convert("RGB"), int).mean(axis=(0, 1)) - colors[3]).max() < 12
    meta = json.loads((tmp_path / "instance.json").read_text())
    assert meta["AdmittingDiagnosesDescription"] == ["Acute Myeloid Leukemia"] and set(meta["frames"]) == {"3"}
    # frames on disk are not requested again; a second window adds frames 0-2
    n = len(asked)
    F.idc_fetch_frames("https://idc-open-data.s3.amazonaws.com/x/y.dcm", tmp_path, TR, [(0, 0, 16, 16)], fetch=fetch,
                       size=len(blob))
    assert sorted(p.name for p in (tmp_path / "frames").iterdir()) == ["0.jpg", "1.jpg", "2.jpg", "3.jpg"]
    assert len(asked) > n
    n = len(asked)                                                     # everything on disk: not even the header is read
    res = F.idc_fetch_frames("https://idc-open-data.s3.amazonaws.com/x/y.dcm", tmp_path, TR, [(0, 0, 16, 16)],
                             fetch=fetch, size=len(blob), expect={"SOPInstanceUID": SOP})
    assert len(asked) == n and res["frames_fetched"] == 0 and res["frames_wanted"] == 4
    with pytest.raises(F.FetchError):                                  # another patient's object
        F.idc_fetch_frames("https://idc-open-data.s3.amazonaws.com/x/y.dcm", tmp_path / "o", VA, [(0, 0, 4, 4)],
                           fetch=fetch, size=len(blob))


def test_idc_fetch_selects_train_series_only(tmp_path):
    g = tmp_path / "grp"
    (g / "_downloads").mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(_rows()), g / "_downloads/idx.parquet")
    pq.write_table(pa.Table.from_pylist([
        {"SOPInstanceUID": SOP, "SeriesInstanceUID": "uid-" + UU["f"], "ImageType": list(F.IDC_LEVEL0_TYPE),
         "PixelSpacing_0": 0.0001, "instance_size": 100, "crdc_instance_uuid": "inst0", "TotalPixelMatrixColumns": 16,
         "TotalPixelMatrixRows": 16},
        {"SOPInstanceUID": "9.9", "SeriesInstanceUID": "uid-" + UU["f"], "ImageType": ["DERIVED", "PRIMARY", "VOLUME", "RESAMPLED"],
         "PixelSpacing_0": 0.0004, "instance_size": 10, "crdc_instance_uuid": "inst1", "TotalPixelMatrixColumns": 4,
         "TotalPixelMatrixRows": 4}]), g / "_downloads/inst.parquet")
    (g / "_downloads/man.s5cmd").write_text("".join(f"cp s3://idc-open-data/{u}/*  .\n" for u in UU.values()))
    ents = {"x": {"id": "x", "source": {"download_group": "grp"}, "adapter_args": {"train_patients": [TR], "val_patients": [VA],
                                                                                 "test_patients": [TE]}}}
    cfg = {"collection": "col", "series_index": "_downloads/idx.parquet", "instance_index": "_downloads/inst.parquet",
           "manifest": "_downloads/man.s5cmd", "whole_series": ["Consensus", "ROIs"], "max_object_mb": 1,
           "frames": {"series": ["Smear"], "plan": "_fetch/idc/plan.json"}}
    listed, fetched, framed = [], [], []

    def get(url):
        prefix = url.split("prefix=")[1].split("%2F")[0]
        listed.append(prefix)
        key = su.escape(f"{prefix}/obj.dcm")
        return (f'<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/"><IsTruncated>false</IsTruncated>'
                f"<Contents><Key>{key}</Key><Size>5</Size></Contents></ListBucketResult>").encode()

    def curl(url, out):
        fetched.append(url)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"12345")

    def frames(url, out_dir, pid, wins, budget=None, size=None, expect=None):
        framed.append((url, pid, wins, expect))
        return {"bytes_requested": 0}
    dest = g / "_fetch/idc"
    got = F.idc_fetch(g, dest, cfg, get=get, curl=curl, frames=frames, entries=ents)
    assert sorted(listed) == sorted([UU["a"], UU["b"]]) and len(got) == 2 and not framed
    assert all(TR in str(p) for p in got)
    assert json.loads((dest / "idc_state.json").read_text())["frames"].startswith("skipped")
    (dest / "plan.json").write_text(json.dumps({"patients": {TR: [[0, 0, 8, 8]]}}))
    F.idc_fetch(g, dest, cfg, get=get, curl=curl, frames=frames, entries=ents)
    assert len(fetched) == 2                                           # objects on disk are not fetched again
    assert framed == [(f"{F.IDC_BASE}/{UU['f']}/inst0.dcm", TR, [[0, 0, 8, 8]], {"SOPInstanceUID": SOP})]
    (dest / "plan.json").write_text(json.dumps({"patients": {VA: [[0, 0, 8, 8]]}}))
    with pytest.raises(F.FetchError):
        F.idc_fetch(g, dest, cfg, get=get, curl=curl, frames=frames, entries=ents)


# ---- adapter on a synthetic raw tree -------------------------------------------------------------------------------------
def _ann(path: Path, groups, ref=SOP) -> None:
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.sequence import Sequence
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid
    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.file_meta.MediaStorageSOPClassUID = m.ANN_SOP_CLASS
    uid = generate_uid()
    ds.file_meta.MediaStorageSOPInstanceUID = uid
    ds.SOPClassUID, ds.SOPInstanceUID, ds.AnnotationCoordinateType = m.ANN_SOP_CLASS, uid, "2D"
    inst = Dataset()
    inst.ReferencedSOPInstanceUID = ref
    ser = Dataset()
    ser.ReferencedInstanceSequence = Sequence([inst])
    ds.ReferencedSeriesSequence = Sequence([ser])
    items = []
    for i, (label, boxes, meas) in enumerate(groups):
        g = Dataset()
        g.AnnotationGroupNumber, g.AnnotationGroupLabel, g.GraphicType = i + 1, label, "RECTANGLE"
        g.NumberOfAnnotations = len(boxes)
        g.PointCoordinatesData = np.array([v for x0, y0, x1, y1 in boxes for v in (x0, y0, x1, y0, x1, y1, x0, y1)],
                                          "<f4").tobytes()
        ms = []
        for name, vals in meas.items():
            md, code, mv = Dataset(), Dataset(), Dataset()
            code.CodeMeaning = name
            md.ConceptNameCodeSequence = Sequence([code])
            mv.FloatingPointValues = np.array(vals, "<f4").tobytes()
            md.MeasurementValuesSequence = Sequence([mv])
            ms.append(md)
        if ms:
            g.MeasurementsSequence = Sequence(ms)
        items.append(g)
    ds.AnnotationGroupSequence = Sequence(items)
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.save_as(path, enforce_file_format=True)


CONS, ROIS = CELL["adapter_args"]["ann_series"]["consensus"], CELL["adapter_args"]["ann_series"]["rois"]
ROI_SQ, REGION = (0, 0, 2048, 2048), (2048, 0, 4096, 4096)       # level-0 boxes; slide 4096 x 4096 = 4 x 4 frames


def _cells():
    """(label, box, roi id or None, cell id) of the synthetic consensus boxes."""
    out = [("lymphocyte", (100, 100, 200, 200), 1, 1), ("lymphocyte", (300, 100, 400, 200), 1, 2),
           ("promyelocyte", (1500, 100, 1650, 250), 1, 3),
           ("lymphocyte", (980, 1500, 1080, 1600), 1, 4),               # straddles quadrants 2/3: cut for both
           ("no_consensus_found", (1200, 1200, 1300, 1300), 1, 5),       # makes quadrant 3 not fully labelled
           ("technically_unfit", (600, 600, 700, 700), 1, 6),            # no item, still labelled
           ("erythrocyte", (800, 300, 860, 360), 1, 7),                  # non-exhaustive: box only
           ("megakaryocyte", (3000, 3000, 3600, 3500), None, 8),         # outside every ROI: crop only
           ("spicule", (2100, 100, 4000, 2000), None, 9)]                # larger than max_box_side: no crop
    out += [("segmented_neutrophil", (1100 + 60 * i, 1100, 1150 + 60 * i, 1150), 1, 20 + i) for i in range(11)]
    return out                                                           # 11 neutrophils in quadrant 3


def _tree(raw: Path, patient=TR, diag="Acute Myeloid Leukemia") -> None:
    idc = raw / "_fetch/idc"
    cells, series = _cells(), []
    groups = {}
    for lab, box, roi, cid in cells:
        groups.setdefault((lab, roi is None), []).append((box, roi, cid))
    gl = []
    for (lab, out), v in sorted(groups.items()):
        meas = {"single cell identifier": [c for _, _, c in v]}
        if not out:
            meas["Referenced Region of Interest Identifier"] = [r for _, r, _ in v]
        gl.append((lab, [b for b, _, _ in v], meas))
    _ann(idc / patient / "s1/cons.dcm", gl)
    _ann(idc / patient / "s2/rois.dcm", [("region_of_interest", [ROI_SQ, REGION], {"Image Region": [1, 2]})])
    series = [{"PatientID": patient, "SeriesDescription": CONS, "path": f"{patient}/s1/cons.dcm"},
              {"PatientID": patient, "SeriesDescription": ROIS, "path": f"{patient}/s2/rois.dcm"}]
    (idc / "series.json").write_text(json.dumps({"collection": "c", "series": series}))
    lv = idc / patient / "level0"
    (lv / "frames").mkdir(parents=True, exist_ok=True)
    for k in range(16):
        Image.new("RGB", (1024, 1024), (40 + 10 * k, 90, 160)).save(lv / "frames" / f"{k}.jpg", "JPEG", quality=90)
    (lv / "instance.json").write_text(json.dumps({
        "PatientID": patient, "SOPInstanceUID": SOP, "Rows": 1024, "Columns": 1024, "TotalPixelMatrixColumns": 4096,
        "TotalPixelMatrixRows": 4096, "PixelSpacing_mm": [0.000111, 0.000111], "AdmittingDiagnosesDescription": [diag],
        "frames": {}}))


def _entry(base: dict, **over) -> dict:
    e = copy.deepcopy(base)
    a = e["adapter_args"]
    a.update(train_patients=[TR], val_patients=[VA], test_patients=[TE])
    if "train_leukemia_type" in a:
        a["train_leukemia_type"] = {TR: "AML"}
    a.update(over)
    return e


def test_level0_region_assembles_frames(tmp_path):
    _tree(tmp_path)
    lv = m.Level0(tmp_path / "_fetch/idc" / TR / "level0")
    reg = lv.region((1000, 1000, 1048, 1048))
    assert reg.shape == (48, 48, 3)
    assert abs(int(reg[0, 0, 0]) - 40) < 6 and abs(int(reg[-1, -1, 0]) - (40 + 10 * 5)) < 6     # frames 0 and 5
    edge = lv.region((4090, 4090, 4100, 4100))
    assert (edge[-1, -1] == 255).all()                                   # outside the matrix: white
    assert m.roi_tiles(ROI_SQ, 1024) == [(0, 0, 1024, 1024), (1024, 0, 2048, 1024), (0, 1024, 1024, 2048),
                                         (1024, 1024, 2048, 2048)]
    assert m.roi_tiles((0, 0, 3000, 1000), 1024) == []
    assert m.crop_window((0, 0, 100, 100), {"min_size": 256, "scale": 1.25}, 4096, 4096) == (0, 0, 256, 256)
    assert m.crop_window((1000, 1000, 1300, 1100), {"min_size": 256, "scale": 1.25}, 4096, 4096) == (962, 862, 1337, 1237)


def test_cell_type_records(tmp_path):
    _tree(tmp_path)
    st = Counter()
    recs = list(iter_dataset(_entry(CELL), tmp_path, stats=st, source="raw"))
    crops = [r for r in recs if r["view"] == "cell_crop"]
    tiles = [r for r in recs if r["view"] == "roi_tile"]
    assert sorted(r["cell_id"] for r in crops) == sorted([1, 2, 3, 4, 7, 8] + list(range(20, 31)))
    assert st["skip_box:ignore_label:no_consensus_found"] == 1 and st["skip_box:no_item_label:technically_unfit"] == 1
    assert st["skip_box:larger_than_max_box_side:spicule"] == 1
    big = next(r for r in crops if r["cell_id"] == 8)
    assert big["size"] == [384, 384] and big["window_level0"][2] - big["window_level0"][0] == 750
    assert {r["group"] for r in recs} == {TR} and all(r["official_split"] == "train" for r in recs)
    by = {(r["relpath"].split("#")[0].split("_")[-1], r["box_labels"][0]): r for r in tiles}
    lym0 = by[("q0", "lymphocyte")]
    assert len(lym0["boxes"]) == 2 and lym0["detection_ok"] and lym0["count"] == 2 and lym0["boxes"][0] == [100, 100, 100, 100]
    assert by[("q1", "promyelocyte")]["detection_ok"]
    assert not by[("q0", "erythrocyte")]["detection_ok"]                 # non-exhaustive class: box only
    assert ("q0", "technically_unfit") not in by                         # no-item label: never a record
    neu = by[("q3", "segmented_neutrophil")]
    assert len(neu["boxes"]) == 11 and not neu["detection_ok"] and neu["count"] is None and not neu["fully_labelled"]
    assert ("q2", "lymphocyte") not in by and ("q3", "lymphocyte") not in by     # the straddling box is cut from both
    assert not any(r["roi_id"] == 2 for r in tiles) and st["monolayer_regions_without_tiles"] == 1
    for r in recs:
        with Image.open(r["image"]) as im:
            assert list(im.size) == r["size"]


def test_leukemia_records_and_diagnosis_check(tmp_path):
    _tree(tmp_path)
    terms = {"ALL": ["B Acute Lymphoblastic Leukemia"], "AML": ["Acute Myeloid Leukemia"], "CML": ["x"]}
    e = _entry(LEUK, diagnosis_terms=terms, region_windows={"size": 2048, "per_region": 1, "max_glass_frac": 0.9})
    st = Counter()
    recs = list(iter_dataset(e, tmp_path, stats=st, source="raw"))
    assert [r["view"] for r in recs] == ["roi", "region"]                # per_region 1 of the region's two windows
    assert all(r["labels"] == ["AML"] and r["size"] == [1024, 1024] for r in recs)
    assert recs[0]["mpp"] == pytest.approx(0.222) and st["diagnosis_check:agrees"] == 1
    _tree(tmp_path / "b", diag="B Acute Lymphoblastic Leukemia")
    st = Counter()
    assert list(iter_dataset(e, tmp_path / "b", stats=st, source="raw")) == []
    assert st["skip_patient:diagnosis_disagrees"] == 1
    _tree(tmp_path / "c", diag="")
    st = Counter()
    assert len(list(iter_dataset(e, tmp_path / "c", stats=st, source="raw"))) == 2
    assert st["diagnosis_check:empty_or_unmapped"] == 1


def test_split_guards(tmp_path):
    _tree(tmp_path, patient=VA)
    with pytest.raises(AdapterError):                                     # a validation patient's files on disk
        list(iter_dataset(_entry(CELL), tmp_path, source="raw"))
    _tree(tmp_path / "w")
    with pytest.raises(AdapterError):
        list(iter_dataset(_entry(CELL, val_patients=[TR]), tmp_path / "w", source="raw"))
    _tree(tmp_path / "r")
    _ann(tmp_path / "r/_fetch/idc" / TR / "s2/rois.dcm", [("region_of_interest", [ROI_SQ], {"Image Region": [1]})], ref="9.9")
    st = Counter()
    assert list(iter_dataset(_entry(CELL), tmp_path / "r", stats=st, source="raw")) == []
    assert st["skip_patient:annotation_references_another_instance"] == 1


def test_plan_windows_cover_records(tmp_path):
    _tree(tmp_path)
    a, la = _entry(CELL)["adapter_args"], _entry(LEUK)["adapter_args"]
    rois, _ = m.read_rois(tmp_path / "_fetch/idc" / TR / "s2/rois.dcm")
    cells, _ = m.read_cells(tmp_path / "_fetch/idc" / TR / "s1/cons.dcm")
    natives = {lab["native"] for lab in CELL["labels"]}
    wins = m.plan_windows(TR, rois, cells, a, la, natives, 4096, 4096)
    assert list(ROI_SQ) in wins and [2048, 0, 4096, 2048] in wins and [2048, 2048, 4096, 4096] in wins
    assert not any(w[2] - w[0] > 2048 for w in wins)


# ---- real download -------------------------------------------------------------------------------------------------------
RAW = m.RAW


@pytest.mark.skipif(not raw_available(RAW) or not (RAW / "_fetch/idc/series.json").exists(), reason="raw not on disk")
def test_real_download_series():
    series = m.load_series(RAW)
    assert len(series) == 140 and set(series) == m.split_lists(CELL["adapter_args"])["train"]
    assert sum(CONS in s for s in series.values()) == 71
