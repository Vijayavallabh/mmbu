"""Plasmodium / Trypanosoma / Babesia thin smears (ptb_thin_smear_parasites): registry entry, ledger row, the manual-drop
member rules (test material and model files never extracted; nothing extracted before the member review) and the provisional
generic yolo configuration on a synthetic release: only the training folder gives records, validation and test files are
never opened, the provisional names map the class indices."""
import copy
from collections import Counter
from pathlib import Path

import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import iter_dataset
from data_engine.download import _excluded, _extract_cfg, download_dataset
from data_engine.registry.ledger import DATASETS, load_ledger, terms_hash
from data_engine.registry.validate import validate_entry
from package.model_card import split_phrase

ENTRY = yaml.safe_load((DATASETS / "ptb_thin_smear_parasites.yaml").read_text())
NAMES = ["white blood cells", "red blood cells", "platelets", "Trypanosoma brucei", "P. falciparum", "P. ovale", "P. vivax",
         "P. malariae", "Babesia divergens"]


def test_registry_entry():
    assert validate_entry(ENTRY, "ptb_thin_smear_parasites") == []
    assert ENTRY["adapter"] == "yolo" and ENTRY["source"]["download_group"] == "ptb_rtdetr"
    assert ENTRY["split"]["use"] == ["train"] and ENTRY["adapter_args"]["holdout_frac"] == 0
    lic = ENTRY["license"]
    assert lic["tier"] == "A" and lic["terms"].startswith("CC BY 4.0") and lic["permission"] is None
    assert lic["needs_human"].startswith("(0) LEDGER STAMP PENDING") and "'ptb_thin_smear_parasites - " in lic["needs_human"]
    (ref,) = ENTRY["source"]["download"]
    assert ref["method"] == "manual" and ref["ref"] == "https://zenodo.org/records/8358829"
    assert [lab["native"] for lab in ENTRY["labels"]] == NAMES == ENTRY["adapter_args"]["names"]
    # targets are the dataset-native strings (fix of 2026-12-05: no singularised plurals; the singulars are synonyms)
    assert [lab["target"] for lab in ENTRY["labels"]] == NAMES
    assert {"white blood cell", "red blood cell", "platelet"} <= {s for lab in ENTRY["labels"] for s in lab["synonyms"]}
    assert split_phrase(ENTRY) == "official training split; no holdout"


def test_ledger_row_pending_or_human_stamped():
    row = load_ledger()["ptb_thin_smear_parasites"]
    assert row["terms_hash"] == terms_hash(ENTRY) and row["tier"] == "A" and row["status"] in ("pending", "approved")
    assert bool(row["approved_by"]) == bool(row["approved_date"]) == (row["status"] == "approved")


def test_server_never_fetches_it(tmp_path):
    log = download_dataset("ptb_thin_smear_parasites", raw_root=tmp_path, dry_run=True)
    assert not log.get("files") and not any(tmp_path.rglob("*.zip"))


def test_member_rules_wait_for_review_and_skip_test_and_models():
    cfg = _extract_cfg("ptb_rtdetr")
    assert cfg["manual_reviewed"] is False
    for name in ("dataset/test/images/a.jpg", "Test/labels/a.txt", "TEST.zip", "weights/best.pt", "rtdetr.pth",
                 "model.onnx", "__MACOSX/x", "a/.DS_Store", "dataset/val/images/b.jpg", "valid/labels/b.txt",
                 "data/validation/b.jpg", "Validation.zip"):
        assert _excluded(name, cfg["exclude"]), name                   # validation members are never extracted either
    for name in ("dataset/train/images/a.jpg", "dataset/train/labels/a.txt", "data.yaml", "interval_notes.txt"):
        assert not _excluded(name, cfg["exclude"]), name
    assert _excluded("models.zip", cfg["exclude"])           # the record's weights archive stops the group unread


def test_split_zip_declares_the_record_parts():
    """The record's archive is five byte-split volumes; fetch_config declares them with the record API's bytes and md5
    (the same table as the placement script), so --local checks every part and reads them as one zip."""
    from data_engine.download import split_zip_cfg
    from data_engine.fetch_lists.ptb_rtdetr_zenodo import NEVER, PARTS, RECORD_FILES
    split = split_zip_cfg(_extract_cfg("ptb_rtdetr"))
    assert split["archive"] == "Plasmodium-v1.zip" and split["names"] == sorted(PARTS)
    assert {p["name"]: (p["bytes"], p["md5"]) for p in split["parts"]} == PARTS
    assert set(RECORD_FILES) - set(PARTS) == set(NEVER) == {"models.zip"}


def make_raw(tmp: Path) -> Path:
    raw = tmp / "raw"
    for split, stem in (("train", "s001_01"), ("train", "s001_02"), ("val", "s400_01"), ("test", "t001_01")):
        (raw / split / "images").mkdir(parents=True, exist_ok=True)
        (raw / split / "labels").mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (100, 80), (200, 150, 150)).save(raw / split / "images" / f"{stem}.jpg")
        (raw / split / "labels" / f"{stem}.txt").write_text("1 0.5 0.5 0.1 0.1\n4 0.2 0.2 0.1 0.1\n8 0.7 0.7 0.05 0.05\n")
    return raw


def test_provisional_yolo_config_reads_only_training_files(tmp_path, monkeypatch):
    raw = make_raw(tmp_path)
    opened = []
    real_read = Path.read_text

    def spy(self, *a, **k):
        opened.append(self.as_posix())
        return real_read(self, *a, **k)
    monkeypatch.setattr(Path, "read_text", spy)
    stats = Counter()
    recs = list(iter_dataset(copy.deepcopy(ENTRY), raw, tmp_path / "work", stats, source="raw"))
    assert sorted(Path(r["relpath"]).name for r in recs) == ["s001_01.jpg", "s001_02.jpg"]
    assert recs[0]["box_labels"] == ["red blood cells", "P. falciparum", "Babesia divergens"]
    assert recs[0]["boxes"][0] == pytest.approx([45.0, 36.0, 10.0, 8.0])
    assert not [p for p in opened if "/val/" in p or "/test/" in p]
    assert stats["skipped_split:val"] == 1 and stats["skipped_split:test"] == 1
