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


def test_apply_exclusions_drops_whole_groups(tmp_path, monkeypatch):
    """Shard-build exclusions (2026-11-26): an entry's training_exclude ids (ISIC 2016 test candidates) and the extra
    official-test TCGA patients drop every record of the group that holds them; caches are untouched."""
    import json
    from collections import Counter
    from data_engine import build_shards as B
    lists = tmp_path / "fetch_lists"
    lists.mkdir()
    (lists / "ids.json").write_text(json.dumps({"ids": ["ISIC_0000001"]}))
    (lists / "extra.json").write_text(json.dumps({"patients": ["TCGA-AB-1234"]}))
    monkeypatch.setattr(B, "FETCH_LISTS", lists)
    monkeypatch.setattr(B, "TCGA_EXTRA_TEST", lists / "extra.json")
    recs = [{"group": "lesion1", "relpath": "x/ISIC_0000001.jpg"}, {"group": "lesion1", "relpath": "x/ISIC_0000009.jpg"},
            {"group": "lesion2", "relpath": "x/ISIC_0000002.jpg"},
            {"group": "TCGA-AB-1234", "relpath": "slide/TCGA-AB-1234-01Z-00-DX1/0.jpg"},
            {"group": "TCGA-CD-5678", "relpath": "slide/TCGA-CD-5678-01Z-00-DX1/0.jpg"}]
    entry = {"id": "toy", "training_exclude": {"ids_file": "ids.json", "pattern": r"ISIC_\d{7}"}}
    st = Counter()
    kept = B.apply_exclusions(entry, recs, st)
    assert [r["relpath"] for r in kept] == ["x/ISIC_0000002.jpg", "slide/TCGA-CD-5678-01Z-00-DX1/0.jpg"]
    assert st["training_exclude:ids.json:groups"] == 1 and st["training_exclude:tcga_extra_test:groups"] == 1
    assert st["training_exclude:records"] == 3
    with pytest.raises(SystemExit, match="ids_file"):
        B.apply_exclusions({"id": "toy", "training_exclude": {"ids_file": "../ids.json", "pattern": "x"}}, recs)


def test_registry_isic_and_tcga_exclusion_lists():
    import json
    from data_engine.build_shards import FETCH_LISTS, TCGA_EXTRA_TEST
    E = load_entries()
    ids = json.loads((FETCH_LISTS / "isic2016_test_candidates.json").read_text())["ids"]
    assert len(ids) == 305 and all(i.startswith("ISIC_") and int(i[5:]) <= 11402 for i in ids)
    for eid in ("isic2019", "isic2018_task1_2"):
        assert E[eid]["training_exclude"]["ids_file"] == "isic2016_test_candidates.json", eid
    extra = json.loads(TCGA_EXTRA_TEST.read_text())
    shared = json.loads((FETCH_LISTS / "tcga_test_patients.json").read_text())
    assert len(extra["patients"]) == 50 and not set(extra["patients"]) & (set(shared["patients"]) | set(shared["extra_patients"]))
    # MoNuSeg 2018 test images (Kumar et al. 2020 Table S1): 12 new here, 2 (AO-A0J2, FG-A4MU) already on the shared list
    mon = extra["sources"]["monuseg_test"]
    assert mon["test_patients"] == 14 and mon["already_on_shared_list"] == 2
    assert {"TCGA-CU-A0YN", "TCGA-HT-8564", "TCGA-2Z-A9J9"} <= set(extra["patients"])
    assert {"TCGA-AO-A0J2", "TCGA-FG-A4MU"} <= set(shared["patients"]) | set(shared["extra_patients"])
