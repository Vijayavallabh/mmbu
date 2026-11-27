"""Duke 2D breast/FGT fetches (data_engine.fetch_lists.duke_breast_fgt_2d_seg_series): id lists, the train-only SEG
selection (step 1), the SEG + cited-MR allowlist (step 2) and the fetch_config guards of the group."""
import json

import pytest
import yaml

from data_engine.fetch_lists import duke_breast_fgt_2d_seg_series as m

FAT = "Fatty tissue of breast"


def test_read_ids_drops_the_header_artifact():
    assert m.read_ids("0\nBreast_MRI_001\nBreast_MRI_007\n") == ["Breast_MRI_001", "Breast_MRI_007"]
    with pytest.raises(ValueError):
        m.read_ids("0\nfoo\n")


def test_select_keeps_train_series_only():
    series = [{"SeriesInstanceUID": "1", "PatientID": "Breast_MRI_001", "Modality": "SEG", "FileSize": "10"},
              {"SeriesInstanceUID": "2", "PatientID": "Breast_MRI_002", "Modality": "SEG", "FileSize": "20"},
              {"SeriesInstanceUID": "3", "PatientID": "Breast_MRI_003", "Modality": "MR", "FileSize": "30"}]
    plan = m.select(["1", "2"], series, ["Breast_MRI_001"], ["Breast_MRI_002"])
    assert [s["uid"] for s in plan["series"]] == ["1"] and plan["test_series_excluded"] == 1 and plan["bytes"] == 10
    with pytest.raises(ValueError, match="overlap"):
        m.select(["1"], series, ["Breast_MRI_001"], ["Breast_MRI_001"])
    with pytest.raises(ValueError, match="SEG"):
        m.select(["3"], series, ["Breast_MRI_003"], [])
    with pytest.raises(ValueError, match="without a series"):
        m.select(["1"], series, ["Breast_MRI_001", "Breast_MRI_009"], ["Breast_MRI_002"])


# ---- step 2 ---------------------------------------------------------------------------------------------------------
def _row(uid, pid, mod, study="st1", desc=None, images=0, size=0):
    return {"SeriesInstanceUID": uid, "PatientID": pid, "Modality": mod, "StudyInstanceUID": study,
            "SeriesDescription": desc, "ImageCount": images, "FileSize": str(size)}


def _header(pid, seg, study="st1", series=None, frames=None):
    return {"patient": pid, "study": study, "seg": seg, "modality": "SEG",
            "series": series if series is not None else {"mr1": ["i1", "i2", "i3"], "mr9": ["j1"]},
            "frames": frames if frames is not None else [{"label": FAT, "sources": ["i1"]},
                                                         {"label": m.FGT, "sources": ["i2"]},
                                                         {"label": m.FGT, "sources": ["i3"]},
                                                         {"label": FAT, "sources": ["j1"]}]}


ROWS = [_row("seg1", "Breast_MRI_001", "SEG", size=100),
        _row("mr1", "Breast_MRI_001", "MR", desc="ax dyn pre", images=160, size=5000),
        _row("mr9", "Breast_MRI_001", "MR", desc="ax t1", images=160, size=7000),
        _row("mrX", "Breast_MRI_001", "MR", study="st2", images=100, size=1)]
PLAN = {"series": [{"uid": "seg1", "patient": "Breast_MRI_001"}]}


def _build(header=None, train=("Breast_MRI_001",), test=("Breast_MRI_002",)):
    hs = {} if header is False else {"seg1": header or _header("Breast_MRI_001", "seg1")}
    return m.build_series(PLAN, hs, ROWS, list(train), list(test))


def test_build_series_keeps_the_series_fgt_frames_cite():
    doc = _build()
    assert [(i["uid"], i["role"]) for i in doc["series"]] == [("seg1", "seg"), ("mr1", "mr")]
    mr = doc["series"][1]
    assert mr["seg"] == "seg1" and mr["fgt_frames"] == 2 and mr["images"] == 160 and mr["bytes"] == 5000
    assert (doc["seg_series"], doc["mr_series"], doc["mr_images"], doc["mr_bytes"]) == (1, 1, 160, 5000)
    assert doc["frames_by_label"] == {FAT: 2, m.FGT: 2} and doc["test_patients"] == ["Breast_MRI_002"]
    assert doc["fat_only_series_not_fetched"] == [{"patient": "Breast_MRI_001", "series": "mr9"}]   # 'fat' frames only


def test_build_series_refuses_test_subjects_and_unresolved_references():
    with pytest.raises(ValueError, match="not a train subject"):              # on neither list
        _build(train=("Breast_MRI_003",))
    with pytest.raises(ValueError, match="not a train subject"):              # an official test subject
        _build(train=("Breast_MRI_004",), test=("Breast_MRI_001",))
    with pytest.raises(ValueError, match="overlap"):
        _build(test=("Breast_MRI_001",))
    with pytest.raises(ValueError, match="not on disk"):
        _build(header=False)
    with pytest.raises(ValueError, match="outside the ReferencedSeriesSequence"):
        _build(header=_header("Breast_MRI_001", "seg1", frames=[{"label": m.FGT, "sources": ["k7"]}]))
    with pytest.raises(ValueError, match="cites no instance"):
        _build(header=_header("Breast_MRI_001", "seg1", frames=[{"label": m.FGT, "sources": []}]))
    with pytest.raises(ValueError, match="not an MR series of this patient and study"):     # cited series in study 2
        _build(header=_header("Breast_MRI_001", "seg1", series={"mrX": ["x1"]},
                              frames=[{"label": m.FGT, "sources": ["x1"]}]))
    with pytest.raises(ValueError, match="header differs"):
        _build(header=_header("Breast_MRI_001", "seg1", study="st2"))
    no_fgt = _build(header=_header("Breast_MRI_001", "seg1", frames=[{"label": FAT, "sources": ["i1"]}]))
    assert no_fgt["mr_series"] == 0 and no_fgt["subjects_without_fgt_frames"] == ["Breast_MRI_001"]


def test_seg_header_reads_labels_references_and_frame_sources(tmp_path):
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, SegmentationStorage
    ds = Dataset()
    ds.Modality, ds.PatientID, ds.StudyInstanceUID, ds.SeriesInstanceUID = "SEG", "Breast_MRI_001", "1.9.1", "1.9.2"
    segs = []
    for n, lab in ((1, FAT), (2, m.FGT)):
        s = Dataset()
        s.SegmentNumber, s.SegmentLabel = n, lab
        segs.append(s)
    ds.SegmentSequence = segs
    ref = Dataset()
    ref.SeriesInstanceUID = "1.9.3"
    insts = []
    for u in ("1.9.3.2", "1.9.3.1"):
        i = Dataset()
        i.ReferencedSOPInstanceUID = u
        insts.append(i)
    ref.ReferencedInstanceSequence = insts
    ds.ReferencedSeriesSequence = [ref]
    frames = []
    for n, u in ((1, "1.9.3.1"), (2, "1.9.3.2")):
        fr, si, der, src = Dataset(), Dataset(), Dataset(), Dataset()
        si.ReferencedSegmentNumber = n
        src.ReferencedSOPInstanceUID = u
        der.SourceImageSequence = [src]
        fr.SegmentIdentificationSequence, fr.DerivationImageSequence = [si], [der]
        frames.append(fr)
    ds.PerFrameFunctionalGroupsSequence = frames
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID = SegmentationStorage, "1.2.3"
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.file_meta, ds.SOPClassUID, ds.SOPInstanceUID = meta, SegmentationStorage, "1.2.3"
    p = tmp_path / "Breast_MRI_001" / "1.9.2" / "00000001.dcm"
    p.parent.mkdir(parents=True)
    ds.save_as(p, enforce_file_format=True)
    h = m.seg_header(p)
    assert h == {"patient": "Breast_MRI_001", "study": "1.9.1", "seg": "1.9.2", "modality": "SEG",
                 "series": {"1.9.3": ["1.9.3.1", "1.9.3.2"]},
                 "frames": [{"label": FAT, "sources": ["1.9.3.1"]}, {"label": m.FGT, "sources": ["1.9.3.2"]}]}
    plan = {"series": [{"uid": "1.9.2", "patient": "Breast_MRI_001"}]}
    assert m.local_seg_headers(tmp_path, plan, []) == {}                       # no .done marker: not complete
    (p.parent / ".done").write_text("{}")
    assert m.local_seg_headers(tmp_path, plan, [])["1.9.2"] == h
    with pytest.raises(ValueError, match="official test subject"):
        m.local_seg_headers(tmp_path, plan, ["Breast_MRI_001"])


def test_fetch_config_guards_the_group():
    from data_engine.fetchers import CONFIG
    full = yaml.safe_load(CONFIG.read_text())
    cfg = full["duke_breast_cancer_mri"]
    assert cfg["aspera"]["exclude"] == ["*"] and "modality" not in cfg["tcia"]
    assert cfg["tcia"]["series_allowlist"] == f"fetch_lists/{m.OUT_ALL.name}" and int(cfg["tcia"]["workers"]) <= 4
    m.check_fetch_config(full)
    with pytest.raises(ValueError, match="series_allowlist"):
        m.check_fetch_config({m.GROUP: {"tcia": {"series_allowlist": f"fetch_lists/{m.OUT.name}", "modality": "SEG"}}})


def test_committed_allowlists():
    """Step 1 fetched the 100 train SEG series; step 2 lists them plus the 100 MR series their FGT frames cite."""
    seg = json.loads(m.OUT.read_text())
    doc = json.loads(m.OUT_ALL.read_text())
    assert seg["train_subjects"] == doc["train_subjects"] == 100 and doc["test_subjects"] == 27
    assert (doc["seg_series"], doc["mr_series"], doc["mr_images"]) == (100, 100, 17314)
    assert doc["frames_by_label"] == {FAT: 293, m.FGT: 280} and not doc["subjects_without_fgt_frames"]
    assert not doc["fat_only_series_not_fetched"]
    segs = {i["patient"]: i["uid"] for i in doc["series"] if i["role"] == "seg"}
    assert segs == {s["patient"]: s["uid"] for s in seg["series"]}
    mrs = [i for i in doc["series"] if i["role"] == "mr"]
    assert sorted(i["patient"] for i in mrs) == sorted(segs) and all(i["seg"] == segs[i["patient"]] for i in mrs)
    assert not set(doc["test_patients"]) & {i["patient"] for i in doc["series"]}
    assert sum(i["fgt_frames"] for i in mrs) == 280
