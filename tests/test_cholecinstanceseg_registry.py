"""CholecInstanceSeg (registration and analysis only; skipped by the user on 2026-12-01): the entry keeps its training_hold,
build_shards refuses it, and its ledger row carries no approval (pending until the user records the rejection, then
rejected). The test checks the decision state and the licence fields, never a stamp's date or author."""
import pytest
import yaml

from data_engine.registry.ledger import DATASETS, load_ledger, terms_hash

E = yaml.safe_load((DATASETS / "cholecinstanceseg.yaml").read_text())


def test_training_hold_kept_and_refused_by_build_shards(tmp_path):
    hold = E["training_hold"]
    assert hold["since"] and "skipped" in hold["reason"].lower()
    from data_engine.build_shards import MixConfig, build_dataset
    with pytest.raises(SystemExit, match="training_hold"):
        build_dataset(E, tmp_path / "raw", tmp_path / "out", MixConfig())


def test_ledger_row_carries_no_approval():
    row = load_ledger()["cholecinstanceseg"]
    assert row["status"] in ("pending", "rejected")             # skipped: the user records the rejection
    if row["status"] == "pending":
        assert not row["approved_by"] and not row["approved_date"]
    assert row["terms_hash"] == terms_hash(E)                     # the row is current: no regeneration needed


def test_licence_fields():
    lic = E["license"]
    assert lic["tier"] == "B" and lic["commercial_ok"] is False and lic["permission"] is None
    assert lic["url"] == "https://creativecommons.org/licenses/by-nc-sa/4.0/"
    assert [r["method"] for r in E["source"]["download"]] == ["synapse", "synapse"]
