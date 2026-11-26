"""Inspect-only Duke 2D breast/FGT SEG fetch (data_engine.fetch_lists.duke_breast_fgt_2d_seg_series): id lists and the
train-only series selection; the fetch_config guards of the group."""
import pytest
import yaml

from data_engine.fetch_lists import duke_breast_fgt_2d_seg_series as m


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


def test_fetch_config_guards_the_group():
    from data_engine.fetchers import CONFIG
    cfg = yaml.safe_load(CONFIG.read_text())["duke_breast_cancer_mri"]
    assert cfg["aspera"]["exclude"] == ["*"] and cfg["tcia"]["modality"] == "SEG"
    assert cfg["tcia"]["series_allowlist"] == f"fetch_lists/{m.OUT.name}"
