"""Primary NPC MRI adapter (npc_mri_gtv): the member listing check, the DICOM series reader (sorting, refusals), the
ITK-style mask geometry check, records through the core on a synthetic zip release read in place (display orientation from
ImageOrientationPatient, mask on its series' grid, integer enlargement, boxes per instance, sequence contexts, patient
groups), the split decided from the member names before any read, the member-review rules (nothing of primary_data.zip is
extracted), the registry entry and the ledger row. Real-data tests (skipped when the archive or the cache are not on disk)
check the archive listing and the cache against the verified counts."""
import copy
import io
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, compact_root, iter_dataset
from data_engine.adapters.custom import npc_mri as nm
from data_engine.download import _excluded, _extract_cfg, raw_dir
from data_engine.guard import ComplianceError
from data_engine.registry.ledger import DATASETS, assert_dataset_approved, load_entries, load_ledger, terms_hash

ENTRY = yaml.safe_load((DATASETS / "npc_mri_gtv.yaml").read_text())
NATIVE = ENTRY["labels"][0]["native"]
REAL = raw_dir(ENTRY)
PATIENTS = [f"{i:03d}" for i in range(1, 278)]
ROOT = "data/MRI-Segments"


def dicom_bytes(arr: np.ndarray, iop, ps, ipp, uid: str, modality: str = "MR") -> bytes:
    import pydicom
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.4"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID, ds.SOPInstanceUID = meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID
    ds.Modality, ds.SeriesInstanceUID = modality, uid
    ds.ImagePositionPatient = [float(x) for x in ipp]
    ds.ImageOrientationPatient, ds.PixelSpacing = [float(x) for x in iop], [float(ps), float(ps)]
    ds.Rows, ds.Columns, ds.SamplesPerPixel, ds.PhotometricInterpretation = arr.shape[0], arr.shape[1], 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 1
    ds.PixelData = arr.astype(np.int16).tobytes()
    buf = io.BytesIO()
    pydicom.dcmwrite(buf, ds, enforce_file_format=True)
    return buf.getvalue()


def series_members(prefix: str, vol: np.ndarray, iop, ps, origin, dz: float, uid: str, modality: str = "MR"):
    """vol (slices, rows, cols); slice k at origin + k * dz along the normal; files numbered in reverse order (the reader
    must sort by position). Returns ({member: bytes}, geometry for the mask)."""
    normal = np.cross(np.array(iop[:3], float), np.array(iop[3:], float))
    out = {}
    for n, k in enumerate(range(vol.shape[0])[::-1]):
        ipp = np.array(origin, float) + k * dz * normal
        out[f"{prefix}/IMG-0001-{n + 1:05d}.dcm"] = dicom_bytes(vol[k], iop, ps, ipp, uid, modality)
    geo = {"iop": [float(x) for x in iop], "row_sp": float(ps), "col_sp": float(ps), "ipp0": list(map(float, origin)),
           "step": dz}
    return out, geo


def mask_bytes(mask: np.ndarray, geo: dict, shift_mm: float = 0.0, dtype=np.uint16) -> bytes:
    """ITK-style: array (cols, rows, slices), RAS affine of the series geometry."""
    aff = nm.series_affine(geo)
    aff[0, 3] += shift_mm
    return nib.Nifti1Image(np.transpose(mask, (2, 1, 0)).astype(dtype), aff).to_bytes()


def tumour(n: int, rows: int, cols: int) -> np.ndarray:
    m = np.zeros((n, rows, cols), np.uint8)
    m[1:5, rows // 4:rows // 2, cols // 4:cols // 2 + 2] = 1          # upper-left block, wider than tall
    return m


def patient_members(pid: str, iop=(1, 0, 0, 0, 1, 0), ce_shift: float = 0.0, t1_values: int = 1) -> dict:
    out = {}
    for seq, size, ps in (("T1WI", 32, 0.5), ("T2WI", 16, 1.0), ("CE-T1WI", 32, 0.5)):
        m = tumour(6, size, size)
        vol = np.full(m.shape, 100, np.int16) + np.arange(size, dtype=np.int16)[None, None, :]   # mild gradient
        vol[m > 0] = 900
        mem, geo = series_members(f"{ROOT}/{pid}/{seq}", vol, iop, ps, (-8.0, -8.0, -20.0), 5.5, f"1.2.3.{int(pid)}.{len(seq)}")
        out.update(mem)
        if seq == "T1WI":
            m = m * t1_values
        out[f"{ROOT}/{pid}/{nm.SEQUENCES[seq]}"] = mask_bytes(m, geo, shift_mm=ce_shift if seq == "CE-T1WI" else 0.0)
    return out


def write_zip(raw: Path, members: dict) -> Path:
    drop = raw / "_downloads"
    drop.mkdir(parents=True, exist_ok=True)
    path = drop / "primary_data.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("data/", b"")
        for n, b in members.items():
            z.writestr(n, b)
    return path


def make_raw(tmp: Path, extra: dict | None = None) -> Path:
    raw = tmp / "raw"
    members = {"data/README.md": b"# notes", "data/info_diagnoses.csv": b"ID;gender", "__MACOSX/data/._README.md": b"x",
               f"{ROOT}/.DS_Store": b"x"}
    members.update(patient_members("001"))
    members.update(patient_members("002", iop=(-1, 0, 0, 0, 1, 0)))       # rows run toward the patient's right
    members.update(patient_members("003", ce_shift=2.0))                  # CE mask off its series grid
    members[f"{ROOT}/999/T1WI/IMG-0001-00001.dcm"] = b"not dicom"        # not a listed patient: never opened
    members.update(extra or {})
    write_zip(raw, members)
    return raw


def entry(**over):
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({"workers": 1, "display_min_side": 64, "class_min_mm2": 4, "box_min_mm2": 2, **over})
    return e


def run(raw: Path, tmp: Path, **over):
    st = Counter()
    recs = list(iter_dataset(entry(**over), raw, tmp / "w", st, source="raw"))
    return recs, st


def test_check_listing():
    names = ["data/", "data/README.md", "__MACOSX/data/._x", f"{ROOT}/001/T1WI/IMG-1-2.dcm", f"{ROOT}/001/T1WI/IMG-1-1.dcm",
             f"{ROOT}/001/ROI-T1.nii", f"{ROOT}/001/ROI-CE-T1.nii", f"{ROOT}/002/.DS_Store"]
    out = nm.check_listing(names)
    assert out == {"001": {"dcm": {"T1WI": [f"{ROOT}/001/T1WI/IMG-1-1.dcm", f"{ROOT}/001/T1WI/IMG-1-2.dcm"]},
                           "roi": {"T1WI": f"{ROOT}/001/ROI-T1.nii", "CE-T1WI": f"{ROOT}/001/ROI-CE-T1.nii"}}}
    with pytest.raises(AdapterError, match="unexpected member"):
        nm.check_listing(names + [f"{ROOT}/001/T1WI.zip"])
    with pytest.raises(AdapterError, match="names a split"):
        nm.check_listing(names + ["data/test/001/T1WI/IMG-1-1.dcm"])


def test_read_series_sorts_and_refuses(tmp_path):
    vol = np.arange(4 * 8 * 8, dtype=np.int16).reshape(4, 8, 8)
    mem, _ = series_members("s", vol, (1, 0, 0, 0, 1, 0), 0.5, (0, 0, 0), 5.0, "1.2.3")
    ct, _ = series_members("ct", vol, (1, 0, 0, 0, 1, 0), 0.5, (0, 0, 0), 5.0, "1.2.4", modality="CT")
    path = tmp_path / "a.zip"
    with zipfile.ZipFile(path, "w") as z:
        for n, b in {**mem, **ct}.items():
            z.writestr(n, b)
    with zipfile.ZipFile(path) as z:
        s = nm.read_series(z, sorted(mem))
        assert np.array_equal(s["vol"], vol.astype(np.float32)) and s["step"] == pytest.approx(5.0)
        assert nm.read_series(z, sorted(ct)) == {"error": "non_mr_file"}
        assert nm.read_series(z, []) == {"error": "no_slices"}


def test_records_orientation_masks_and_contexts(tmp_path):
    raw = make_raw(tmp_path)
    recs, st = run(raw, tmp_path)
    assert st["patients"] == 3 and st["patients_missing"] == 274 and st["skipped_split:unknown"] == 1
    assert st["skip:mask_geometry:CE-T1WI"] == 1                           # patient 003's CE mask is refused
    assert Counter(r["group"] for r in recs) == {"001": 12, "002": 12, "003": 8}
    ctxs = ENTRY["adapter_args"]["sequence_contexts"]
    for r in recs:
        assert r["official_split"] == "train" and r["labels"] == [NATIVE] == r["mask_labels"]
        assert r["context_override"] == ctxs[r["sequence"]] and r["relpath"].startswith(f"{ROOT}/{r['group']}/")
        img, lab = np.asarray(Image.open(r["image"])), np.asarray(Image.open(r["mask"]))
        assert img.shape == lab.shape and r["size"] == [img.shape[1], img.shape[0]] and max(img.shape) >= 64
        assert img[lab > 0].mean() > img[lab == 0].mean() + 100             # the mask sits on the bright tumour
        ys, xs = np.nonzero(lab)
        left = xs.mean() < img.shape[1] / 2
        assert ys.mean() < img.shape[0] / 2                                 # anterior (upper) in both orientations
        assert left == (r["group"] != "002")                                 # mirrored when rows run to the right
        assert len(r["boxes"]) == 1 and r["box_labels"] == [NATIVE] and r["detection_ok"]
        x, y, w, h = r["boxes"][0]
        assert (x, y, x + w, y + h) == (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
        assert Path(r["image"]).parent == raw / "_derived" / "slices" / r["group"]
    t2 = [r for r in recs if r["sequence"] == "T2WI"]
    assert t2 and all(r["enlarge"] == 4 for r in t2)                         # 16 px series enlarged to 64
    assert sum(r["msv_ok"] for r in recs if r["group"] == "001" and r["sequence"] == "T1WI") == 1
    assert not [p for p in raw.rglob("*") if p.is_file() and "_derived" not in p.parts and p.suffix != ".zip"]


def test_runs_are_deterministic(tmp_path):
    raw = make_raw(tmp_path)
    a, _ = run(raw, tmp_path)
    b, _ = run(raw, tmp_path)
    key = lambda r: (r["relpath"], r["mri_window"], r["boxes"], r["split"])
    assert [key(r) for r in a] == [key(r) for r in b]


def test_split_decided_before_any_read(tmp_path):
    raw = make_raw(tmp_path, extra={f"{ROOT}/001/T1WI/IMG-0001-00001.dcm": b"would raise if read"})
    e = entry()
    e["split"]["use"] = ["val"]
    st = Counter()
    assert list(iter_dataset(e, raw, tmp_path / "w", st, source="raw")) == []
    assert st["skipped_split:train"] == 3 and st["skipped_split:unknown"] == 1


def test_mask_values_list_and_archive_are_checked(tmp_path):
    raw = tmp_path / "raw"
    write_zip(raw, patient_members("001", t1_values=2))
    with pytest.raises(AdapterError, match="mask values"):
        run(raw, tmp_path)
    with pytest.raises(AdapterError, match="277 patient folders"):
        run(raw, tmp_path, patients=["001"])
    with pytest.raises(AdapterError, match="not found"):
        run(raw, tmp_path, archive="_downloads/missing.zip")


# ---- member review, registry and ledger ----------------------------------------------------------------------------------
def test_member_rules():
    cfg = _extract_cfg("npc_mri")
    assert cfg["manual_reviewed"] is True
    never_written = ["data/README.md", "data/MRI-Segments/001/T1WI/IMG-0011-00001.dcm", "data/MRI-Segments/135/ROI-T1.nii",
                     "imgs/135/T2WI_009.tif", "imgs/135/CE-T1WI_032_mask.tif", "inner_reliability/103/ROI-T1.nii",
                     "__MACOSX/data/MRI-Segments/135/._ROI-T1.nii", "data/MRI-Segments/.DS_Store", "test/x.dcm"]
    for n in never_written:                     # primary_data.zip is read in place: --local writes none of its members
        assert _excluded(n, cfg["exclude"]), n
    for f in ("primary_data.zip", "images.zip", "inner_reliability.zip"):   # the drops themselves are not hidden files
        assert not _excluded(f, cfg["exclude"]), f


def test_registry_entry_agrees_with_the_module():
    a = ENTRY["adapter_args"]
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "npc_mri"
    assert ENTRY["split"]["use"] == ["train"] and ENTRY["split"]["group_key"] == "patient_id"
    assert [str(x) for x in a["patients"]] == PATIENTS and a["expected_patients"] == 277
    assert a["archive"] == "_downloads/primary_data.zip" and a["holdout_frac"] == 0.08 and a["workers"] <= 6
    assert set(a["sequence_contexts"]) == set(nm.SEQUENCES)
    refs = {r["filename"]: r for r in ENTRY["source"]["download"]}
    assert set(refs) == {"primary_data.zip", "images.zip", "inner_reliability.zip"}
    assert sum(r["bytes"] for r in refs.values()) == 5654132290
    lic = ENTRY["license"]
    assert lic["tier"] == "A" and lic["commercial_ok"] is True and "CC BY 4.0" in lic["terms"]
    p = nm.params(Context(ENTRY, Path("/x"), Path("/x"), a))
    assert p["native"] == NATIVE and p["body_part"] == ENTRY["metadata"]["body_part"]


def test_ledger_row_matches_the_yaml_and_gates_downloads():
    """Ledger approvals are a human gate (2026-12-01): the row is pending until a person stamps it with
    tools/stamp_ledger_rows.py; while it is pending, placement, --local and compact refuse the entry."""
    ledger, entries = load_ledger(), load_entries()
    row = ledger["npc_mri_gtv"]
    assert row["terms_hash"] == terms_hash(entries["npc_mri_gtv"]) and row["tier"] == "A"
    assert row["status"] in ("pending", "approved")
    if row["status"] == "approved":
        assert row["approved_by"] and row["approved_date"]
        assert_dataset_approved("npc_mri_gtv", ledger, entries)
    else:
        assert not row["approved_by"] and not row["approved_date"]
        with pytest.raises(ComplianceError, match="human must approve"):
            assert_dataset_approved("npc_mri_gtv", ledger, entries)


# ---- real data (skipped when the archive or its cache are not on disk) ------------------------------------------------
@pytest.mark.skipif(not (REAL / "_downloads" / "primary_data.zip").is_file(), reason="archive not on disk")
def test_real_listing():
    with zipfile.ZipFile(REAL / "_downloads" / "primary_data.zip") as z:
        members = nm.check_listing(z.namelist())
    assert sorted(members) == PATIENTS
    for pid, v in members.items():
        assert set(v["dcm"]) == set(v["roi"]) == set(nm.SEQUENCES), pid
    assert sum(len(x) for v in members.values() for x in v["dcm"].values()) == 22745


def test_real_cache_matches_verified_counts():
    path = compact_root() / "npc_mri_gtv" / "records.jsonl"
    if not path.is_file() or "verified_counts" not in ENTRY["adapter_args"]:
        pytest.skip("cache not built")
    recs = [json.loads(x) for x in path.read_text().splitlines()]
    vc = ENTRY["adapter_args"]["verified_counts"]
    splits, groups = Counter(r["split"] for r in recs), defaultdict(set)
    for r in recs:
        groups[r["split"]].add(r["group"])
        assert r["official_split"] == "train" and r["relpath"].startswith(f"{ROOT}/{r['group']}/")
    assert dict(splits) == vc["records"] and {k: len(v) for k, v in groups.items()} == vc["groups"]
    assert not groups["train"] & groups["holdout"]
