"""Training-data inventory (tools/training_inventory.py): rows from the registry, the ledger and the shard manifests; the
split column is the model card's split phrase (package.model_card.split_phrase), stated for the shard build (a
training_exclude list that the build did not apply is stated as not applied)."""
import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import training_inventory as T  # noqa: E402
from package.model_card import split_phrase  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
EXCLUDE = {"ids_file": "lists.json", "pattern": "P\\d+", "since": "2026-12-02",
           "reason": "official validation cases of another dataset"}


def _entry(official=None, group="patient_id", **extra) -> dict:
    e = {"name": "Toy", "version": "v1", "source": {"url": "https://x", "paper": "doi"},
         "license": {"terms": "CC BY 4.0", "tier": "A", "attribution": "A. Author"},
         "split": {"official": official or {"train": "a", "val": "b", "test": "c"}, "group_key": group}}
    e.update(extra)
    return e


def _shards(tmp_path, manifests: dict) -> Path:
    for name, stats in manifests.items():
        sh = tmp_path / "shards" / name
        sh.mkdir(parents=True)
        (sh / "manifest.json").write_text(json.dumps({
            "dataset_id": name, "mmbu_source_risk": "possible_source", "samples": 12, "records_adapted_train": 30,
            "records_after_dedup": 28, "by_task": {"ungrounded_classification": 10, "metadata": 2},
            "dedup": {"image_hits": 1, "groups_dropped": 1, "records_dropped": 2},
            "adapter_stats": {"official_split_excluded": 4, **stats}, "reference_sets": ["mmbu_dev", "gmai_test"]}))
    (tmp_path / "shards" / "empty").mkdir()
    return tmp_path / "shards"


def _patch(monkeypatch, entries: dict):
    import data_engine.registry.ledger as L
    monkeypatch.setattr(L, "load_entries", lambda: entries)
    monkeypatch.setattr(L, "load_ledger", lambda: {k: {"approved_by": "me", "approved_date": "2026-10-19"}
                                                   for k in entries})


def test_inventory_rows_and_files(tmp_path, monkeypatch):
    _patch(monkeypatch, {"toy": _entry()})
    shards = _shards(tmp_path, {"toy": {}})
    rows = T.build(shards, ["train"])
    assert len(rows) == 1 and rows[0]["official_val_records_excluded"] == 4 and rows[0]["samples"] == 12
    assert rows[0]["split_used_for_training"] == "official training split; holdout by patient"
    T.write(rows, tmp_path / "inv", shards)
    md = (tmp_path / "inv.md").read_text()
    assert "1 datasets, 12 training samples" in md and (tmp_path / "inv.csv").exists()
    assert "| toy | v1 | CC BY 4.0 (A) | possible_source | official training split; holdout by patient | 12 |" in md
    assert "official train |" not in md and "Rulings of 2026-12-01, stated per dataset in the split column" in md
    # the exceptions to 'official validation splits serve evaluation only', stated as the model card's never-trained
    # sentence states them (split-ruling verifier, 2026-12-02)
    flat = " ".join(md.split())
    assert ("Official validation splits serve evaluation only, and official test splits are never used: adapters skip "
            "them before reading any file, and they are not downloaded where the source distributes them separately. "
            "The exception is evaluation material that a release includes without marking it (for example a paper's "
            "validation scans inside the released training folder): it cannot be left out, so it is in the training "
            "data, and the split column names it in parentheses.") in flat
    assert "evaluation material that a release includes without marking it is trained on and named in parentheses" \
        in flat
    assert ("A list added after this training data was built is stated as not applied in the split column: its cases "
            "were not removed from this training data.") in flat


def test_split_column_is_the_model_card_phrase_for_this_build(tmp_path, monkeypatch):
    """The split.disclosure of the rulings reaches the inventory as the card states it; an exclusion list counts as
    applied only when the build's manifest counts it."""
    outside = _entry({"train": "a", "test": "c"}, group="image")
    outside["split"]["disclosure"] = {"outside_official": {"records": 3305, "unit": "images"}, "since": "2026-12-02"}
    entries = {
        "outside": outside,
        "folds": _entry({"cv_5fold": "f.csv"}, adapter_args={"holdout_frac": 0}),
        "applied": _entry({"train": "none"}, training_exclude=EXCLUDE),
        "later": _entry({"train": "none"}, training_exclude=EXCLUDE),
    }
    _patch(monkeypatch, entries)
    shards = _shards(tmp_path, {"outside": {}, "folds": {}, "later": {"training_exclude:records": 0},
                                "applied": {"training_exclude:lists.json:groups": 3, "training_exclude:records": 40}})
    rows = {r["dataset_id"]: r["split_used_for_training"] for r in T.build(shards, ["train"])}
    assert rows == {
        "outside": "official training split + 3,305 images in no official split; holdout by image",
        "folds": "official cross-validation folds, all used for training (no held-out test split); no holdout",
        "applied": "no official split; holdout by patient; evaluation-overlap exclusion list applied",
        "later": f"no official split; holdout by patient; {T.NOT_APPLIED}"}
    assert all(rows[d] == split_phrase(entries[d]) for d in ("outside", "folds", "applied"))


def test_method_describes_the_test_split_sets_and_the_lizard_crop_check(tmp_path, monkeypatch):
    """The method paragraph names corn_pro_test and sars_cov2_ct_test among the test-split sets and describes the
    Lizard crop-tolerant check (docs/compliance.md section 4, 2026-12-01) with the counts of its record and of the
    build's lizard manifest; a build without lizard, or one built before the list, says so."""
    _patch(monkeypatch, {"toy": _entry(), "lizard": _entry()})
    shards = _shards(tmp_path, {"toy": {}, "lizard": {"training_exclude:lizard_crop_drop.json:groups": 2,
                                                       "training_exclude:records": 512}})
    T.write(T.build(shards, ["train"]), tmp_path / "inv", shards)
    flat = " ".join((tmp_path / "inv.md").read_text().split())
    assert "the CORN-Pro (CORN-4) official test images of both subsets (`corn_pro_test`;" in flat
    assert "the SARS-CoV-2 CT-scan dataset's official test images (`sars_cov2_ct_test`;" in flat
    assert "the authors split slices, not patients" in flat
    rec = json.loads(T.CROP_DROP.read_text())
    assert ("**Crop-tolerant check (Lizard).** Whole-image hashes cannot find a crop inside the image it was cut from, "
            f"so Lizard's kept source regions ({rec['regions_checked']} DigestPath regions") in flat
    assert (f"`gmai_test` {rec['per_set']['gmai_test']['images']:,} images, `gmai_val` "
            f"{rec['per_set']['gmai_val']['images']:,} images") in flat
    assert "no benchmark hash or identifier was kept and no reference set was added" in flat
    assert f"{len(rec['ids'])} regions matched ({', '.join(rec['ids'])})" in flat
    assert ("In this build the list removed 2 regions, and Lizard's exclusion lists removed 512 training records in "
            "all.") in flat
    assert "wherever no crop-tolerant check runs" in flat
    def check(s):
        return " ".join(T._crop_check(s).split())
    assert check(tmp_path / "none").endswith("Lizard is not in this build.")
    (shards / "lizard" / "manifest.json").write_text(json.dumps({"dataset_id": "lizard", "adapter_stats": {}}))
    assert check(shards).endswith("The list was added after this build and is not applied in it.")


def test_committed_inventory_describes_the_reference_sets_and_the_crop_check():
    """docs/training_data_inventory.md, regenerated 2026-12-03 from the v9.1 shard manifests (16 reference sets)."""
    flat = " ".join((REPO / "docs" / "training_data_inventory.md").read_text().split())
    for s in ("corn_pro_test", "sars_cov2_ct_test", "gmai_val", "gmai_test", "mmbu_dev"):
        assert f"`{s}`" in flat or f" {s}," in flat or f" {s}." in flat, s
    assert "**Crop-tolerant check (Lizard).**" in flat and "In this build the list removed 2 regions" in flat


def test_build_refuses_unknown_datasets_and_other_training_splits(tmp_path, monkeypatch):
    _patch(monkeypatch, {"toy": _entry()})
    shards = _shards(tmp_path, {"toy": {}, "stranger": {}})
    with pytest.raises(SystemExit, match="no registry entry"):
        T.build(shards, ["train"])
    with pytest.raises(SystemExit, match="official training splits only"):
        T.build(shards, ["train", "val"])


def test_committed_inventory_states_the_split_rulings():
    """docs/training_data_inventory.csv (regenerated 2026-12-02 from the v9 shard manifests) says what the rulings of
    2026-12-01 require for the datasets in it: exact counts of images outside a published split, cross-validation folds
    all trained, RIVA's patches that participants report as the challenge's validation set (the wording of
    docs/compliance.md section 4), ImageTAAD's unpublished train/validation division (its test scans are published) and
    insegcat_1's missing split; the BraTS 2021 validation-cohort exclusion is stated as applied or, for shards built
    before it, as not applied."""
    with open(REPO / "docs" / "training_data_inventory.csv", newline="") as f:
        split = {r["dataset_id"]: r["split_used_for_training"] for r in csv.DictReader(f)}
    expect = {
        "fracatlas": "official training split + 3,305 images in no official split; holdout by image",
        "gastrovision": "official training split + 70 images in no official split; holdout by image",
        "kvasir_capsule": "official cross-validation folds, all used for training (no held-out test split) + 76 frames "
                          "in no official split; holdout by video",
        "riva_pap_smear_cells": "no official split (the release includes the 131 patches that participants report the "
                                "ISBI 2026 challenge's Kaggle copy uses for validation, which cannot be separated "
                                "without that list); holdout by slide",
        "insegcat_1": "no official split; holdout by video",
        "imagetaad": "official training split (it includes the paper's 20 validation scans; the paper's "
                     "train/validation division is unpublished); holdout by case",
        "bus_bra_birads": "official cross-validation folds, all used for training (no held-out test split); holdout by "
                          "patient",
        "picai_case_cspca": "official cross-validation folds, all used for training (the official test sets are never "
                            "used); holdout by patient",
        "imagetbad": "no official split; the paper's split is unpublished; holdout by case",
    }
    for d, phrase in expect.items():
        assert split[d] == phrase, d
    for d in ("ucsf_pdgm_diagnosis", "ucsf_pdgm_mgmt", "ucsf_pdgm_tumor_subregion", "ucsf_pdgm_who_grade",
              "upenn_gbm_idh1", "upenn_gbm_mgmt", "upenn_gbm_tumor_subregion"):
        assert split[d] in ("no official split; holdout by patient; evaluation-overlap exclusion list applied",
                            f"no official split; holdout by patient; {T.NOT_APPLIED}"), d
    assert not any(s.startswith("official train split(s) only") for s in split.values())
