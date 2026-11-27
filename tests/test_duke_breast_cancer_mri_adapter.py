"""Duke 2D breast/FGT adapter (data_engine.adapters.custom.duke_breast_cancer_mri): ID lists and split decision, and a
synthetic end-to-end run on toy dcmqi-style SEG + MR files: the 'Fatty tissue of breast' frames are dropped, FGT frames
land on their cited slices (Siemens identity and GE 180-degree display), test / unlisted / excluded subjects are never
opened, and unmapped segments, unfetched instances, shifted SEG grids and tiny masks are counted and skipped."""
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, iter_dataset
from data_engine.adapters.custom import duke_breast_cancer_mri as m
from data_engine.registry.ledger import load_entries

FGT, FAT = "Mammary Fibroglandular Tissue", "Fatty tissue of breast"
N, NZ, SP, DZ = 24, 6, 0.75, 1.2              # 24 x 24 px of 0.75 mm, 6 slices 1.2 mm apart
SIEMENS, GE = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0), (-1.0, 0.0, 0.0, 0.0, -1.0, 0.0)


# ---- pure helpers ---------------------------------------------------------------------------------------------------
def test_read_ids_and_subject_split(tmp_path):
    p = tmp_path / "train_ids.csv"
    p.write_text("0\nBreast_MRI_002\nBreast_MRI_008\n")
    assert m.read_ids(p) == ["Breast_MRI_002", "Breast_MRI_008"]
    for bad in ("0\nfoo\n", "0\n", "0\nBreast_MRI_002\nBreast_MRI_002\n"):
        p.write_text(bad)
        with pytest.raises(AdapterError):
            m.read_ids(p)
    tr, te = {"Breast_MRI_002"}, {"Breast_MRI_014"}
    assert [m.subject_split(x, tr, te) for x in ("Breast_MRI_002", "Breast_MRI_014", "Breast_MRI_999")] == \
        ["train", "test", "unknown"]


def test_render_hash_and_normal():
    p = {"window_slices": 24, "mri_percentiles": [[0.0, 1.0], [99.0, 99.9]], "seed_key": "duke_breast_cancer_mri"}
    assert m.render_hash(p) == m.render_hash(dict(p)) != m.render_hash({**p, "window_slices": 12})
    assert np.allclose(m.normal(SIEMENS), [0, 0, 1]) and np.allclose(m.normal(GE), [0, 0, 1])


# ---- synthetic DICOM ------------------------------------------------------------------------------------------------
def _uid(*parts):
    return "1.2.826.0.1.3680043.78." + ".".join(str(x) for x in parts)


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


def _breast() -> tuple[np.ndarray, np.ndarray]:
    """(whole-breast region, FGT) on the stored grid: FGT is a fragmented subset of the breast region."""
    breast = np.zeros((N, N), bool)
    breast[4:16, 2:22] = True
    fgt = np.zeros((N, N), bool)
    fgt[6:9, 4:8] = fgt[10:13, 14:19] = True
    return breast, fgt


def _origin(iop) -> list[float]:
    return [(N - 1) * SP, (N - 1) * SP] if iop == GE else [0.0, 0.0]


def _mr(root: Path, pid: str, series: str, iop) -> dict[int, str]:
    """An MR series of NZ slices (files named in reverse download order); air 0, breast 200, FGT 800."""
    from pydicom.dataset import Dataset
    from pydicom.uid import MRImageStorage
    breast, fgt = _breast()
    img = np.where(fgt, 800, np.where(breast, 200, 0)).astype(np.uint16)
    sops = {}
    for k in range(NZ):
        ds = Dataset()
        ds.Modality, ds.PatientID, ds.SeriesInstanceUID, ds.InstanceNumber = "MR", pid, series, k + 1
        ds.ImagePositionPatient, ds.ImageOrientationPatient = _origin(iop) + [DZ * k], list(iop)
        ds.PixelSpacing, ds.Rows, ds.Columns = [SP, SP], N, N
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
        ds.RescaleSlope, ds.RescaleIntercept = 1, 0
        ds.PixelData = (img + 10 * k).astype(np.uint16).tobytes()
        sop = f"{series}.{k + 1}"
        _save(ds, root / pid / series / f"{NZ - k:08d}.dcm", MRImageStorage, sop)
        sops[k] = sop
    (root / pid / series / ".done").write_text("{}")
    return sops


def _seg(root: Path, pid: str, series: str, frames: list[tuple], iop, shift_px: int = 0) -> None:
    """One dcmqi-style BINARY SEG: one segment per frame. frames: [(label, slice index, cited SOP UID, mask)]."""
    from pydicom.dataset import Dataset
    from pydicom.pixels import pack_bits
    from pydicom.uid import SegmentationStorage
    ds = Dataset()
    ds.Modality, ds.PatientID, ds.SeriesInstanceUID, ds.SegmentationType = "SEG", pid, series, "BINARY"
    ds.Rows, ds.Columns, ds.SamplesPerPixel, ds.PhotometricInterpretation = N, N, 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 1, 1, 0, 0
    shared, po, pm = Dataset(), Dataset(), Dataset()
    po.ImageOrientationPatient = list(iop)
    pm.PixelSpacing, pm.SliceThickness = [SP, SP], DZ
    shared.PlaneOrientationSequence, shared.PixelMeasuresSequence = [po], [pm]
    ds.SharedFunctionalGroupsSequence = [shared]
    segs, fgs, pixels = [], [], []
    for i, (label, k, sop, mask) in enumerate(frames, 1):
        s, code = Dataset(), Dataset()
        code.CodeValue, code.CodingSchemeDesignator, code.CodeMeaning = str(i), "SCT", label
        s.SegmentNumber, s.SegmentLabel, s.SegmentedPropertyTypeCodeSequence = i, label, [code]
        segs.append(s)
        fr, pp, si, der, src = Dataset(), Dataset(), Dataset(), Dataset(), Dataset()
        o = _origin(iop)
        pp.ImagePositionPatient = [o[0] + shift_px * SP, o[1], DZ * k]
        si.ReferencedSegmentNumber = i
        src.ReferencedSOPInstanceUID = sop
        der.SourceImageSequence = [src]
        fr.PlanePositionSequence, fr.SegmentIdentificationSequence, fr.DerivationImageSequence = [pp], [si], [der]
        fgs.append(fr)
        pixels.append(mask)
    ds.SegmentSequence, ds.PerFrameFunctionalGroupsSequence, ds.NumberOfFrames = segs, fgs, len(fgs)
    ds.PixelData = pack_bits(np.stack(pixels).astype(np.uint8))
    _save(ds, root / pid / series / "00000001.dcm", SegmentationStorage, f"{series}.99")
    (root / pid / series / ".done").write_text("{}")


def _patient(root: Path, idx: int, iop=SIEMENS, plan=None, shift_px: int = 0, drop_mr: bool = False) -> str:
    """plan: [(label, slice index, mask kind)] with mask kind 'breast' | 'fgt' | 'tiny' | 'skin' | 'missing'."""
    pid = f"Breast_MRI_{idx:03d}"
    sops = _mr(root, pid, _uid(idx, 1), iop)
    breast, fgt = _breast()
    tiny = np.zeros((N, N), bool)
    tiny[7, 5] = tiny[7, 6] = True
    masks = {"breast": breast, "fgt": fgt, "tiny": tiny, "skin": breast ^ np.roll(breast, 1, axis=0),
             "missing": fgt}
    plan = plan or [(FAT, 1, "breast"), (FAT, 3, "breast"), (FGT, 2, "fgt"), (FGT, 3, "fgt"), (FGT, 4, "fgt")]
    frames = [(lab, k, sops[k] if kind != "missing" else _uid(idx, 9, k), masks[kind]) for lab, k, kind in plan]
    _seg(root, pid, _uid(idx, 2), frames, iop, shift_px)
    return pid


ARGS = {"train_ids": "_downloads/train_ids.csv", "test_ids": "_downloads/test_ids.csv", "root": "_fetch/tcia",
        "segment_map": {FGT: FGT, FAT: None}, "z_tol_mm": 0.05, "xy_tol_mm": 0.05, "mask_min_px": 4,
        "window_slices": 4, "mri_percentiles": [[0.0, 1.0], [99.0, 99.9]], "holdout_namespace": "duke_breast_mri",
        "exclude_patients": ["Breast_MRI_009"], "workers": 1}


@lru_cache(maxsize=1)
def _entries() -> dict:
    return load_entries()                       # the registry, read once for this module


def _entry(**over) -> dict:
    e = dict(_entries()["duke_breast_mri_breast_fgt_2d"])
    e["adapter_args"] = {**ARGS, **over}
    return e


def _corrupt(root: Path, pid: str) -> None:
    d = root / pid / _uid(99, int(pid[-3:]))
    d.mkdir(parents=True)
    (d / "00000001.dcm").write_bytes(b"not a dicom file")
    (d / ".done").write_text("{}")


@pytest.fixture()
def toy(tmp_path):
    raw = tmp_path / "duke_breast_cancer_mri"
    root = raw / "_fetch" / "tcia"
    (raw / "_downloads").mkdir(parents=True)
    train = [f"Breast_MRI_{i:03d}" for i in (1, 2, 3, 4, 5, 6, 9)]
    (raw / "_downloads" / "train_ids.csv").write_text("0\n" + "\n".join(train) + "\n")
    (raw / "_downloads" / "test_ids.csv").write_text("0\nBreast_MRI_007\n")
    _patient(root, 1)                                                            # Siemens, identity display
    _patient(root, 2, iop=GE)                                                    # GE: displayed rotated 180 degrees
    _patient(root, 3, plan=[(FGT, 2, "fgt"), ("Skin of breast", 3, "skin")])     # unmapped non-empty segment
    _patient(root, 4, plan=[(FGT, 2, "fgt"), (FGT, 4, "missing")])               # one cited instance not fetched
    _patient(root, 5, shift_px=2)                                                # SEG grid 2 px off the MR grid
    _patient(root, 6, plan=[(FGT, 1, "tiny"), (FGT, 2, "fgt")])                  # tiny FGT mask below mask_min_px
    for pid in ("Breast_MRI_007", "Breast_MRI_008", "Breast_MRI_009"):          # test / on no list / excluded
        _corrupt(root, pid)
    return raw


def _run(raw, **over):
    stats = Counter()
    recs = list(iter_dataset(_entry(**over), raw, raw.parent / "work", stats, source="raw"))
    return recs, stats


def test_end_to_end_synthetic(toy):
    recs, stats = _run(toy)
    assert Counter(r["group"] for r in recs) == {"Breast_MRI_001": 3, "Breast_MRI_002": 3, "Breast_MRI_004": 1,
                                                 "Breast_MRI_006": 1}
    assert stats["skipped_split:test"] == 1 and stats["skipped_split:unknown"] == 1
    assert stats["skip:excluded_patient"] == 1 and stats["skip:unmapped_segment"] == 1
    assert stats["frames_skipped:cited_instance_not_fetched"] == 1
    assert stats["slices_skipped:seg_grid_does_not_map"] == 3 and stats[f"frames_dropped:{FAT}"] == 6
    assert stats[f"slices_without:{FGT}:below_mask_min_px"] == 1 and stats["invalid_records"] == 0
    assert stats["display:rot180"] == 3 and stats["display:as_stored"] == 5
    breast, fgt = _breast()
    for r in recs:
        assert r["official_split"] == "train" and r["labels"] == r["mask_labels"] == [FGT]
        assert r["mask_values"] == {"1": FGT} and not r["boxes"] and r["count"] is None
        assert r["relpath"].startswith(f"_fetch/tcia/{r['group']}/") and r["relpath"].endswith(".dcm")
        assert r["split"] == Context({"id": "duke_breast_mri"}, toy, toy, {}).assign(r["group"])
        lm = np.asarray(Image.open(r["mask"]))
        img = np.asarray(Image.open(r["image"]))
        rot = r["display"] == "rot180"
        want, region = (fgt[::-1, ::-1], breast[::-1, ::-1]) if rot else (fgt, breast)
        assert np.array_equal(lm == 1, want) and set(np.unique(lm)) == {0, 1}      # FGT only, never the breast region
        assert img.shape == lm.shape == (N, N) and tuple(r["size"]) == (N, N)
        assert img[lm == 1].min() > img[region & (lm == 0)].max()                  # the mask sits on the bright FGT
    s1 = {r["instance_number"] for r in recs if r["group"] == "Breast_MRI_001"}
    assert s1 == {3, 4, 5}                      # FGT frames on slices 2, 3, 4 (InstanceNumber = index + 1)
    shared = next(r for r in recs if r["group"] == "Breast_MRI_001" and r["instance_number"] == 4)
    assert shared["mask_px"] == {FGT: int(fgt.sum())}  # the slice also carries a 'fat' frame: not in the label map
    assert {r["instance_number"] for r in recs if r["group"] == "Breast_MRI_006"} == {3}


def test_rerun_is_stable_and_namespace_optional(toy):
    recs, _ = _run(toy)
    again, st = _run(toy)
    assert [(r["relpath"], r["image"], r["mask"]) for r in recs] == [(r["relpath"], r["image"], r["mask"]) for r in again]
    assert st["slice_pngs_written"] == 0 and st["windows_computed"] == 0
    plain, _ = _run(toy, holdout_namespace=None)
    ctx = Context(_entry(), toy, toy, ARGS)
    assert all(r["split"] == ctx.assign(r["group"]) for r in plain)


def test_unknown_native_and_bad_args_are_refused(toy):
    with pytest.raises(AdapterError, match="segment_map"):
        _run(toy, segment_map={FAT: "fatty tissue of breast"})
    with pytest.raises(AdapterError, match="mri_percentiles"):
        _run(toy, mri_percentiles=[[0.0, 1.0]])
    (toy / "_downloads" / "test_ids.csv").write_text("0\nBreast_MRI_001\n")
    with pytest.raises(AdapterError, match="overlap"):
        _run(toy)


def test_registry_entry_uses_only_the_fgt_label():
    e = _entries()["duke_breast_mri_breast_fgt_2d"]
    a = e["adapter_args"]
    assert [lab["native"] for lab in e["labels"]] == [FGT]
    assert a["segment_map"] == {FGT: FGT, FAT: None} and a["holdout_namespace"] == "duke_breast_mri"
    assert int(a["workers"]) <= m.MAX_WORKERS == 4 and "holdout_frac" not in a
    p = m._params(Context(e, Path("/nonexistent"), Path("/nonexistent"), a))
    assert p["value_of"] == {FGT: 1} and p["seed_key"] == "duke_breast_cancer_mri"
    for sib in ("duke_breast_mri_tumor", "duke_breast_mri_molecular_subtype"):   # same holdout side for shared patients
        s = _entries()[sib]
        assert s["source"]["download_group"] == a["holdout_namespace"] and "holdout_frac" not in s["adapter_args"]
        assert "holdout_namespace" not in s["adapter_args"]
    assert [t["type"] for t in e["tasks"]] == ["grounded_mask"]
