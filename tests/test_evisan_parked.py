"""EVISAN (evisan_sperm) is parked: the entry carries a training_hold with the open question, the adapter raises instead
of yielding records, the member rules keep the frames and XML files and never the two test videos, and the ledger row is
approved (licence) while the build waits for the decision."""
import copy
import re
from collections import Counter
from pathlib import Path

import pytest
import yaml

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.download import _excluded, _extract_cfg, raw_dir
from data_engine.registry.ledger import DATASETS, assert_dataset_approved, load_ledger

ENTRY = yaml.safe_load((DATASETS / "evisan_sperm.yaml").read_text())
REAL = raw_dir(ENTRY)
ZIP = "EVISAN – a dataset for multi-sperm detection and tracking algorithm development.zip"


def test_entry_is_held_with_the_open_question():
    hold = ENTRY["training_hold"]
    assert hold["since"] == "2026-11-30" and "OPEN QUESTION" in hold["reason"]
    assert "'black'" in hold["reason"] and "'white'" in hold["reason"] and "fully annotated" in hold["reason"]
    assert ENTRY["adapter_args"]["status"].startswith("PARKED")


def test_adapter_raises_instead_of_guessing(tmp_path):
    (tmp_path / "images").mkdir()
    with pytest.raises(AdapterError, match="parked"):
        list(iter_dataset(copy.deepcopy(ENTRY), tmp_path, tmp_path / "w", Counter(), source="raw"))


def test_member_rules_never_write_the_test_videos():
    cfg = _extract_cfg("evisan")
    assert cfg["manual_reviewed"] is True
    assert not [n for n in ("images/1.jpg", "xml_file/6000.xml", "readme.txt") if _excluded(n, cfg["exclude"])]
    assert all(_excluded(n, cfg["exclude"]) for n in ("video/test_200x.wmv", "video/test_600x.wmv"))


@pytest.mark.skipif(not (REAL / "_downloads" / f"{ZIP}.members.txt").is_file(), reason="member list not on disk")
def test_real_member_list_matches_the_review():
    rows = [ln.split("\t") for ln in (REAL / "_downloads" / f"{ZIP}.members.txt").read_text().splitlines()
            if not ln.startswith("#")]
    keep = sorted(n for st, _, n in rows if st == "keep")
    skip = sorted(n for st, _, n in rows if st == "skip")
    assert skip == ["video/test_200x.wmv", "video/test_600x.wmv"]
    assert keep == sorted([f"images/{i}.jpg" for i in range(1, 6001)] + [f"xml_file/{i}.xml" for i in range(1, 6001)]
                          + ["readme.txt"])
    assert not [n for n in keep if re.search(r"(?i)test|valid|eval", n)]


def test_ledger_row_is_approved():
    ref = ENTRY["source"]["download"][0]
    assert ref["filename"] == ZIP and ref["bytes"] == 1049395685 and ref["md5"] == "3be567ec9d67f7a5ee97aee78b414a1e"
    row = load_ledger()["evisan_sperm"]
    assert row["status"] == "approved" and row["approved_date"] == "2026-11-30" and "item 6" in row["notes"]
    assert_dataset_approved("evisan_sperm")
