"""M&Ms-2 (mnms2_structures, mnms2_pathology) and MyoPS 2020 (myops2020_cardiac): registry entries registered as BLOCKED
(tier C, no permission, ledger rows blocked), and the shared adapter data_engine/adapters/custom/cmr_native_slices.py on
synthetic volumes: it refuses to read before training_subjects is set, never opens a non-training subject, cuts along
the stored slice axis, gives study labels in pathology mode and shows on each MyoPS sequence only the classes it images."""
import copy
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import yaml

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.download import download_dataset
from data_engine.registry.ledger import DATASETS, load_ledger, terms_hash
from data_engine.registry.validate import validate_entry

IDS = ("mnms2_structures", "mnms2_pathology", "myops2020_cardiac")
ENTRIES = {i: yaml.safe_load((DATASETS / f"{i}.yaml").read_text()) for i in IDS}


@pytest.mark.parametrize("eid", IDS)
def test_registered_blocked(eid):
    e = ENTRIES[eid]
    assert validate_entry(e, eid) == []
    lic = e["license"]
    assert lic["tier"] == "C" and lic["permission"] is None and lic["needs_human"].startswith("BLOCKED (tier C")
    assert "Stamp line for then: '" in lic["needs_human"]
    assert e["split"]["use"] == ["train"] and e["adapter_args"]["training_subjects"] is None
    assert e["adapter_args"]["module"] == "data_engine.adapters.custom.cmr_native_slices"
    row = load_ledger()[eid]
    assert row["status"] == "blocked" and row["terms_hash"] == terms_hash(e) and not row["approved_by"]


@pytest.mark.parametrize("eid", IDS)
def test_nothing_is_fetched_and_nothing_read_before_intake(eid, tmp_path):
    log = download_dataset(eid, raw_root=tmp_path, dry_run=True)
    assert not log.get("files")
    with pytest.raises(AdapterError, match="training_subjects is not set"):
        list(iter_dataset(copy.deepcopy(ENTRIES[eid]), tmp_path, tmp_path / "w", Counter(), source="raw"))


def _save(path: Path, data: np.ndarray, zooms=(1.25, 1.25, 8.0)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    aff = np.array([[0, 0, zooms[2], 0], [-zooms[0], 0, 0, 0], [0, -zooms[1], 0, 0], [0, 0, 0, 1.0]])   # oblique-like axes
    nib.save(nib.Nifti1Image(data, aff), str(path))


def _mnms2(raw: Path) -> None:
    rng = np.random.default_rng(1)
    for sid in ("001", "002"):
        for view, nz in (("SA", 5), ("LA", 1)):
            for frame in ("ED", "ES"):
                img = rng.normal(200, 30, (40, 32, nz)).astype(np.float32)
                lab = np.zeros((40, 32, nz), dtype=np.uint8)
                lab[10:20, 10:20, :] = 1
                lab[8:22, 8:10, :] = 2
                lab[24:32, 12:20, :] = 3
                if view == "SA":
                    lab[..., 0] = 0                                   # an unlabelled basal slice
                base = raw / "MnM2" / "dataset" / sid / f"{sid}_{view}_{frame}"
                _save(Path(f"{base}.nii.gz"), img)
                _save(Path(f"{base}_gt.nii.gz"), lab)
    (raw / "MnM2" / "dataset_information.csv").write_text("SUBJECT_CODE,DISEASE\n001,NOR\n002,HCM\n")


def _entry(eid: str, **args) -> dict:
    e = copy.deepcopy(ENTRIES[eid])
    e["adapter_args"].update(args)
    return e


def test_mnms2_structures(tmp_path):
    raw = tmp_path / "raw"
    _mnms2(raw)
    stats = Counter()
    recs = list(iter_dataset(_entry("mnms2_structures", training_subjects=["001"]), raw, tmp_path / "w", stats,
                             source="raw"))
    assert stats["skipped_split:test"] == 4                       # subject 002's four label volumes, never opened
    assert len(recs) == 2 * 4 + 2 * 1 and {r["group"] for r in recs} == {"001"}
    assert all(r["mask_labels"] == ["LV", "MYO", "RV"] for r in recs)
    assert all(r["size"] == [40, 32] for r in recs)              # data[:, :, z].T: rows = axis 1, never resliced
    assert not [r for r in recs if r["relpath"].endswith("SA_ED.nii.gz#z0")]


def test_mnms2_pathology(tmp_path):
    raw = tmp_path / "raw"
    _mnms2(raw)
    e = _entry("mnms2_pathology", training_subjects=["001", "002"],
               study_labels={"table": "MnM2/dataset_information.csv", "subject_col": "SUBJECT_CODE",
                             "label_col": "DISEASE"},
               label_values={"NOR": "Normal subjects", "HCM": "Hypertrophic Cardiomyopathy"})
    recs = list(iter_dataset(e, raw, tmp_path / "w", Counter(), source="raw"))
    by = Counter((r["group"], r["labels"][0]) for r in recs)
    assert by == {("001", "Normal subjects"): 8, ("002", "Hypertrophic Cardiomyopathy"): 8}   # 3 + 3 SA, 1 + 1 LA
    assert all(r["mask"] is None for r in recs)
    with pytest.raises(AdapterError, match="needs label_values"):
        list(iter_dataset(_entry("mnms2_pathology", training_subjects=["001"],
                                 study_labels=e["adapter_args"]["study_labels"]), raw, tmp_path / "w2", Counter(),
                          source="raw"))


def test_myops_sequences(tmp_path):
    raw = tmp_path / "raw"
    lab = np.zeros((36, 36, 3), dtype=np.int16)
    lab[10:26, 10:26, :] = 200
    lab[14:22, 14:22, :] = 500
    lab[28:34, 10:20, :] = 600
    lab[10:14, 10:18, :] = 1220
    lab[22:26, 18:26, :] = 2221
    for case in ("101", "102"):
        _save(raw / f"train25/myops_training_{case}_gd.nii.gz", lab)
        for seq in ("C0", "DE", "T2"):
            _save(raw / f"train25/myops_training_{case}_{seq}.nii.gz",
                  np.random.default_rng(int(case)).normal(300, 40, lab.shape).astype(np.float32))
    stats = Counter()
    recs = list(iter_dataset(_entry("myops2020_cardiac", training_subjects=["101"]), raw, tmp_path / "w", stats,
                             source="raw"))
    assert stats["skipped_split:test"] == 1
    seq = {name: [r for r in recs if f"_{name}.nii.gz#" in r["relpath"]] for name in ("C0", "DE", "T2")}
    assert all(len(v) == 3 for v in seq.values())
    assert {tuple(r["mask_labels"]) for r in seq["C0"]} == {("LV blood pool", "LV myocardium", "RV blood pool")}
    assert {tuple(r["mask_labels"]) for r in seq["DE"]} == {("LV blood pool", "LV myocardium", "RV blood pool", "scar")}
    assert {tuple(r["mask_labels"]) for r in seq["T2"]} == {("LV blood pool", "LV myocardium", "RV blood pool", "edema")}
