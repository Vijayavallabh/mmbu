import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import training_inventory as T  # noqa: E402


def test_inventory_rows_and_files(tmp_path, monkeypatch):
    sh = tmp_path / "shards" / "toy"
    sh.mkdir(parents=True)
    (sh / "manifest.json").write_text(json.dumps({
        "dataset_id": "toy", "mmbu_source_risk": "possible_source", "samples": 12, "records_adapted_train": 30,
        "records_after_dedup": 28, "by_task": {"ungrounded_classification": 10, "metadata": 2},
        "dedup": {"image_hits": 1, "groups_dropped": 1, "records_dropped": 2},
        "adapter_stats": {"official_split_excluded": 4}, "reference_sets": ["mmbu_dev", "gmai_test"]}))
    (tmp_path / "shards" / "empty").mkdir()
    entry = {"name": "Toy", "version": "v1", "source": {"url": "https://x", "paper": "doi"},
             "license": {"terms": "CC BY 4.0", "tier": "A", "attribution": "A. Author"},
             "split": {"official": {"train": "a", "val": "b", "test": "c"}, "group_key": "patient_id"}}
    import data_engine.registry.ledger as L
    monkeypatch.setattr(L, "load_entries", lambda: {"toy": entry})
    monkeypatch.setattr(L, "load_ledger", lambda: {"toy": {"approved_by": "me", "approved_date": "2026-10-19"}})
    rows = T.build(tmp_path / "shards", ["train"])
    assert len(rows) == 1 and rows[0]["official_val_records_excluded"] == 4 and rows[0]["samples"] == 12
    assert "official train split(s) only" in rows[0]["split_used_for_training"]
    T.write(rows, tmp_path / "inv", tmp_path / "shards")
    md = (tmp_path / "inv.md").read_text()
    assert "1 datasets, 12 training samples" in md and "| toy |" in md and (tmp_path / "inv.csv").exists()
