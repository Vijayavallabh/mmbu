"""ATLAS 2023 liver MRI (atlas2023_liver_tumor): registry entry (tier B, nc_hidden_only), ledger row, the manual-drop
member rules (the test set and its patient file never extracted, nothing extracted before the member review) and the
provisional generic nifti_seg configuration on a synthetic training volume: liver and tumour masks on axial slices,
test volumes never opened."""
import copy
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
import yaml

from data_engine.adapters.core import iter_dataset
from data_engine.download import _excluded, _extract_cfg, download_dataset
from data_engine.registry.ledger import DATASETS, load_ledger, terms_hash
from data_engine.registry.validate import validate_entry
from package.model_card import split_phrase

EID = "atlas2023_liver_tumor"
ENTRY = yaml.safe_load((DATASETS / f"{EID}.yaml").read_text())


def test_registry_entry():
    assert validate_entry(ENTRY, EID) == []
    lic = ENTRY["license"]
    assert lic["tier"] == "B" and lic["terms"].startswith("CC BY-NC-SA 4.0") and lic["commercial_ok"] is False
    assert ENTRY["mmbu_source_risk"] == "nc_hidden_only" and lic["permission"] is None
    assert lic["needs_human"].startswith("(0) LEDGER STAMP PENDING") and f"'{EID} - " in lic["needs_human"]
    (ref,) = ENTRY["source"]["download"]
    assert ref["method"] == "manual" and "atlas-challenge.u-bourgogne.fr" in ref["ref"]
    assert [lab["native"] for lab in ENTRY["labels"]] == ["liver", "tumor"]
    assert ENTRY["adapter_args"]["mask_values"] == {1: "liver", 2: "tumor"}
    assert ENTRY["split"]["use"] == ["train"] and "test" not in ENTRY["split"]["use"]
    assert split_phrase(ENTRY) == "official training split; holdout by patient"


def test_ledger_row_pending_or_human_stamped():
    row = load_ledger()[EID]
    assert row["terms_hash"] == terms_hash(ENTRY) and row["tier"] == "B" and row["status"] in ("pending", "approved")
    assert bool(row["approved_by"]) == bool(row["approved_date"]) == (row["status"] == "approved")


def test_server_never_fetches_it(tmp_path):
    log = download_dataset(EID, raw_root=tmp_path, dry_run=True)
    assert not log.get("files") and not any(tmp_path.rglob("*.zip"))


def test_member_rules():
    cfg = _extract_cfg("atlas2023")
    assert cfg["manual_reviewed"] is False
    for name in ("atlas-test-dataset/imagesTs/im60.nii.gz", "x/labelsTs/lb60.nii.gz", "patient_info_test.json",
                 "ATLAS_test.zip", "__MACOSX/a", "a/.DS_Store"):
        assert _excluded(name, cfg["exclude"]), name
    for name in ("atlas-train-dataset/train/imagesTr/im0.nii.gz", "atlas-train-dataset/train/labelsTr/lb0.nii.gz",
                 "atlas-train-dataset/patient_info_train.json"):
        assert not _excluded(name, cfg["exclude"]), name


def _volume(path: Path, data: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(data, np.diag([0.8, 0.8, 3.0, 1.0])), str(path))


def test_provisional_config_on_a_synthetic_volume(tmp_path):
    raw = tmp_path / "raw"
    img = np.random.default_rng(0).normal(100, 20, (48, 40, 6)).astype(np.float32)
    lab = np.zeros((48, 40, 6), dtype=np.uint8)
    lab[5:30, 5:30, 1:5] = 1                                       # liver on slices 1-4
    lab[10:18, 10:18, 2:4] = 2                                     # a tumour inside it on slices 2-3
    _volume(raw / "atlas-train-dataset/train/imagesTr/im0.nii.gz", img)
    _volume(raw / "atlas-train-dataset/train/labelsTr/lb0.nii.gz", lab)
    _volume(raw / "atlas-test/test/imagesTr/im60.nii.gz", img)     # a test volume that slipped in: never opened
    stats = Counter()
    recs = list(iter_dataset(copy.deepcopy(ENTRY), raw, tmp_path / "w", stats, source="raw"))
    assert len(recs) == 4 and stats["skipped_split:test"] == 1
    assert Counter(tuple(r["mask_labels"]) for r in recs) == {("liver",): 2, ("liver", "tumor"): 2}
    assert {r["official_split"] for r in recs} == {"train"} and len({r["group"] for r in recs}) == 1
    assert all(r["size"] == [48, 40] for r in recs)


def test_real_layout():
    import pytest
    raw = Path("/home/prachh/work/mmbu/raw/atlas2023")
    if not raw.is_dir() or not any(raw.glob("**/imagesTr")):
        pytest.skip("ATLAS 2023 raw not on disk (ledger row pending)")
    stats = Counter()
    recs = list(iter_dataset(ENTRY, raw, raw.parent / "atlas2023__work", stats, source="raw"))
    assert len({r["group"] for r in recs}) == 60 and not stats["invalid_records"]
