"""Registry training_hold: build_shards refuses the entry (isic2017_task1_3 since 2026-11-26: probable ISIC 2016 official
test images in its training split that cannot be identified from held data)."""
from pathlib import Path

import pytest

from data_engine.build_shards import MixConfig, build_dataset
from data_engine.registry.ledger import load_entries


def test_training_hold_refuses_the_entry(tmp_path):
    entry = {"id": "toy", "name": "toy", "training_hold": {"since": "2026-11-26", "reason": "test overlap"}}
    with pytest.raises(SystemExit, match="training_hold since 2026-11-26: test overlap"):
        build_dataset(entry, tmp_path / "raw", tmp_path / "out", MixConfig())
    assert not (tmp_path / "out").exists()


def test_isic2017_is_on_hold():
    e = load_entries()["isic2017_task1_3"]
    assert e["training_hold"]["since"] == "2026-11-26" and "ISIC 2016" in e["training_hold"]["reason"]
    with pytest.raises(SystemExit, match="training_hold"):
        build_dataset(e, Path("/nonexistent"), Path("/nonexistent"), MixConfig())
