"""SARS-CoV-2 CT-scan dataset (sars_cov2_ct): the adapter on a synthetic release (class folders, numbering with a known
gap, byte copies, near-duplicate groups, cross-class and layout guards) and the registry entry (verified layout,
holdout_frac 0, approved ledger row)."""
import copy
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import sars_cov2_ct as m
from data_engine.registry.ledger import DATASETS, load_ledger, terms_hash

ENTRY = yaml.safe_load((DATASETS / "sars_cov2_ct.yaml").read_text())
ROOT = "_fetch/kaggle"


def _slice(seed: int, w: int = 300, h: int = 220) -> np.ndarray:
    """A smooth random grey slice (distinct structure per seed)."""
    small = np.random.default_rng(seed).integers(0, 256, (8, 8), dtype=np.uint8)
    return np.asarray(Image.fromarray(small).resize((w, h), Image.BICUBIC))


def _save(path: Path, grey: np.ndarray, mode: str = "RGBA") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grey).convert(mode).save(path, format="PNG")


def make_raw(tmp: Path) -> Path:
    """COVID 1..4 and non-COVID 1, 3, 4 (number 2 absent, as 151 on the release). Covid (2) is a byte copy of Covid (1),
    Covid (3) is Covid (1) made slightly brighter (a near-duplicate), Covid (4) is saved as RGB."""
    raw = tmp / "raw"
    c, n = raw / ROOT / "COVID", raw / ROOT / "non-COVID"
    _save(c / "Covid (1).png", _slice(1))
    (c / "Covid (2).png").write_bytes((c / "Covid (1).png").read_bytes())
    _save(c / "Covid (3).png", np.clip(_slice(1).astype(int) + 6, 0, 255).astype(np.uint8))
    _save(c / "Covid (4).png", _slice(4), mode="RGB")
    for i in (1, 3, 4):
        _save(n / f"Non-Covid ({i}).png", _slice(100 + i))
    (raw / ROOT / m.KAGGLE_MARKER).write_text('{"ref": "plameneduardo/sarscov2-ctscan-dataset/2"}')
    return raw


def _entry(**args) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({"expected_numbers": {"COVID": [1, 4, []], "non-COVID": [1, 4, [2]]}, **args})
    return e


def _run(raw: Path, entry: dict | None = None):
    st = Counter()
    recs = list(iter_dataset(entry or _entry(), raw, raw.parent / "work", st, source="raw"))
    return {Path(r["relpath"]).name: r for r in recs}, st


def test_records_copies_and_groups(tmp_path):
    raw = make_raw(tmp_path)
    by, st = _run(raw)
    assert sorted(by) == ["Covid (1).png", "Covid (3).png", "Covid (4).png",
                          "Non-Covid (1).png", "Non-Covid (3).png", "Non-Covid (4).png"]
    assert st["skip:duplicate_image"] == 1 and st["records"] == 6 and not st.get("invalid_records")
    assert by["Covid (4).png"]["labels"] == ["COVID"] and by["Non-Covid (3).png"]["labels"] == ["non-COVID"]
    g = f"{ROOT}/COVID/Covid (1).png"
    assert by["Covid (1).png"]["group"] == by["Covid (3).png"]["group"] == g and by["Covid (1).png"]["cluster_size"] == 2
    assert by["Covid (4).png"]["group"] == f"{ROOT}/COVID/Covid (4).png" and by["Covid (4).png"]["cluster_size"] == 1
    assert by["Covid (1).png"]["size"] == [300, 220] and by["Non-Covid (4).png"]["image_n"] == 4
    assert {r["split"] for r in by.values()} == {"train"}                # holdout_frac 0: nothing is held out
    assert {r["official_split"] for r in by.values()} == {"train"}
    assert st["mode:COVID:RGB"] == 1 and st["groups"] == 5 and st["largest_group"] == 2
    assert (raw / "_derived" / "near_dup_pairs.json").exists()


@pytest.mark.parametrize("damage", ["extra_file", "gap", "wrong_prefix", "folder", "unexpected_number",
                                    "cross_class_copy", "cross_class_bytes"])
def test_layout_drift_and_cross_class_copies_raise(tmp_path, damage):
    raw = make_raw(tmp_path)
    c, n = raw / ROOT / "COVID", raw / ROOT / "non-COVID"
    if damage == "extra_file":
        (c / "Thumbs.db").write_bytes(b"x")
    elif damage == "gap":
        (c / "Covid (4).png").unlink()
    elif damage == "wrong_prefix":
        (n / "Non-Covid (4).png").rename(n / "Covid (4).png")
    elif damage == "folder":
        (raw / ROOT / "test").mkdir()
    elif damage == "unexpected_number":
        _save(n / "Non-Covid (2).png", _slice(102))                    # the absent number appears
    elif damage == "cross_class_copy":
        _save(n / "Non-Covid (4).png", np.clip(_slice(4).astype(int) + 6, 0, 255).astype(np.uint8))   # near copy of Covid (4)
    else:
        (n / "Non-Covid (4).png").write_bytes((c / "Covid (4).png").read_bytes())
    with pytest.raises(AdapterError):
        _run(raw)


def test_loose_file_beside_the_folders_raises(tmp_path):
    raw = make_raw(tmp_path)
    (raw / ROOT / "notes.txt").write_text("x")
    with pytest.raises(AdapterError):
        _run(raw)


def test_no_usable_split_reads_nothing(tmp_path):
    e = _entry()
    e["split"]["use"] = ["val"]
    by, st = _run(tmp_path / "missing_raw", e)
    assert not by and st["skipped_split:train"] == 1


def test_registry_entry_and_ledger_row():
    a = ENTRY["adapter_args"]
    assert ENTRY["adapter"] == "custom" and ENTRY["split"]["use"] == ["train"] and ENTRY["split"]["official"] == "none"
    assert {lab["native"] for lab in ENTRY["labels"]} == set(a["folder_labels"].values()) == {"COVID", "non-COVID"}
    assert a["root"] == ROOT and a["folder_labels"] == {"COVID": "COVID", "non-COVID": "non-COVID"}
    assert a["expected_numbers"] == {"COVID": [1, 1252, []], "non-COVID": [1, 1230, [151]]}
    assert a["near_dup_tiers"] == [[0.28, None]] and a["holdout_frac"] == 0
    assert ENTRY["license"]["tier"] == "B" and ENTRY["mmbu_source_risk"] == "nc_hidden_only"
    assert ENTRY["source"]["download"][0] == {**ENTRY["source"]["download"][0], "method": "kaggle",
                                              "ref": "plameneduardo/sarscov2-ctscan-dataset/2"}
    row = load_ledger()["sars_cov2_ct"]
    assert row["status"] == "approved" and row["approved_by"] and row["approved_date"] == "2026-11-30"
    assert row["terms_hash"] == terms_hash(ENTRY)
