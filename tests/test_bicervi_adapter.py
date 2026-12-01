"""BiCervi adapter (bicervi_bethesda): the layout check from paths alone, the copy clusters (conflicting copies dropped,
same-class copies collapsed to the lowest index, near copies joined by the long-hash tier), labels from the class folder,
the split decided before any image is read, the member-review rules, the registry entry (training hold with its open
question) and the ledger row. A real-data test (skipped when the cache is not on disk) checks the cache against the
verified counts."""
import copy
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, compact_root, iter_dataset
from data_engine.adapters.custom import bicervi as bc
from data_engine.download import _excluded, _extract_cfg
from data_engine.guard import ComplianceError
from data_engine.registry.ledger import DATASETS, assert_dataset_approved, load_entries, load_ledger, terms_hash

ENTRY = yaml.safe_load((DATASETS / "bicervi_bethesda.yaml").read_text())
NATIVES = [lab["native"] for lab in ENTRY["labels"]]


def field(seed: int, noise: float = 0.0) -> np.ndarray:
    """A smooth random 'field' (blurred noise, so the long hash is stable); noise > 0 gives a re-captured copy."""
    rng = np.random.default_rng(seed)
    a = rng.random((12, 16, 3))
    img = np.asarray(Image.fromarray((a * 255).astype(np.uint8)).resize((160, 120), Image.BICUBIC), np.float32)
    if noise:
        img = img + np.random.default_rng(seed + 1000).normal(0, noise, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def save(raw: Path, rel: str, arr: np.ndarray) -> None:
    p = raw / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(p, quality=95)


def make_raw(tmp: Path) -> Path:
    raw = tmp / "raw"
    save(raw, "A/A_1.jpg", field(1))
    save(raw, "AGC/AGC_1.jpg", field(2))
    save(raw, "NILM/NEW/NILM_1.jpg", field(3))
    save(raw, "NILM/NEW/NILM_2.jpg", field(4))
    save(raw, "HSIL/NEW/HSIL_1.jpg", field(5))
    for rel in ("AGC/AGC_2.jpg", "NILM/NEW/NILM_3.jpg"):             # one field filed under two classes: dropped
        save(raw, rel, field(6))
    (raw / "NILM" / "NEW" / "NILM_7.jpg").write_bytes((raw / "NILM" / "NEW" / "NILM_2.jpg").read_bytes())   # byte copy
    save(raw, "HSIL/NEW/HSIL_9.jpg", field(5, noise=2.0))           # re-captured field, same class
    save(raw, "LSIL/NEW/LSIL_4.jpg", field(8))
    save(raw, "HSIL/NEW/HSIL_3.jpg", field(8, noise=2.0))           # re-captured field, another class: both dropped
    (raw / "_downloads").mkdir()
    (raw / "_downloads" / "NILM.zip.members.txt").write_text("# list")
    (raw / "download_log.jsonl").write_text("{}\n")
    return raw


COUNTS = {"A": 1, "AGC": 2, "NILM": 4, "HSIL": 3, "LSIL": 1}


def entry(**over):
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({"expected_counts": COUNTS, **over})
    return e


def run(raw: Path, tmp: Path, **over):
    st = Counter()
    recs = list(iter_dataset(entry(**over), raw, tmp / "w", st, source="raw"))
    return recs, st


def test_copies_are_dropped_or_collapsed(tmp_path):
    raw = make_raw(tmp_path)
    recs, st = run(raw, tmp_path)
    got = {r["relpath"]: r["labels"] for r in recs}
    assert got == {"A/A_1.jpg": ["A"], "AGC/AGC_1.jpg": ["AGC"], "NILM/NEW/NILM_1.jpg": ["NILM"],
                   "NILM/NEW/NILM_2.jpg": ["NILM"], "HSIL/NEW/HSIL_1.jpg": ["HSIL"]}
    assert st["conflicting_clusters"] == 2 and st["skip:conflicting_copies"] == 4
    assert st["same_class_clusters"] == 2 and st["skip:same_class_copy"] == 2
    for r in recs:
        assert r["split"] == "train" and r["official_split"] == "train" and r["group"] == r["relpath"]
        assert Path(r["image"]) == raw / r["relpath"]
    assert {r["relpath"]: r["copies"] for r in recs}["NILM/NEW/NILM_2.jpg"] == 1
    assert (raw / "_derived" / "near_dup_pairs.json").is_file()


@pytest.mark.parametrize("rel,match", [("XYZ/XYZ_1.jpg", "unexpected entry"), ("NILM/NILM_1.png", "unexpected file"),
                                       ("NILM/NEW/LSIL_9.jpg", "unexpected file"), ("NILM/OLD/NILM_9.jpg", "unexpected folder")])
def test_layout_is_checked_from_paths(tmp_path, rel, match):
    raw = make_raw(tmp_path)
    p = raw / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"never opened")
    with pytest.raises(AdapterError, match=match):
        run(raw, tmp_path)


def test_counts_are_checked(tmp_path):
    with pytest.raises(AdapterError, match="expected_counts"):
        run(make_raw(tmp_path), tmp_path, expected_counts={**COUNTS, "NILM": 5})


def test_no_usable_split_reads_nothing(tmp_path):
    raw = make_raw(tmp_path)
    (raw / "A" / "A_1.jpg").write_bytes(b"would raise if read")
    e = entry()
    e["split"]["use"] = ["val"]
    st = Counter()
    assert list(iter_dataset(e, raw, tmp_path / "w", st, source="raw")) == []
    assert st["skipped_split:train"] == 1 and not (raw / "_derived").exists()


# ---- member review, registry and ledger ----------------------------------------------------------------------------------
def test_member_rules():
    cfg = _extract_cfg("bicervi")
    assert cfg["manual_reviewed"] is True
    for n in ("A/A_1.jpg", "NILM/NEW/NILM_1447.jpg", "ASC-US/NEW/ASC-US_518.jpg", "SC/SC_11.jpg"):
        assert not _excluded(n, cfg["exclude"]), n
    for n in ("NILM/test/NILM_1.jpg", "val/A_1.jpg", "__MACOSX/A/._A_1.jpg", "A/.DS_Store"):
        assert _excluded(n, cfg["exclude"]), n


def test_registry_entry_agrees_with_the_module():
    a = ENTRY["adapter_args"]
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "bicervi"
    assert ENTRY["split"]["use"] == ["train"] and a["holdout_frac"] == 0
    assert set(a["expected_counts"]) == set(NATIVES) and sum(a["expected_counts"].values()) == 3000
    assert a["near_dup_tiers"] == [[0.2, None]]
    # the training_hold of 2026-11-30 was lifted by the user's decision of 2026-12-01 (cleaned build used): the copy and
    # conflict evidence that justified the hold stays recorded in adapter_args
    assert "training_hold" not in ENTRY and "copies_evidence" in a
    refs = ENTRY["source"]["download"]
    assert len(refs) == 9 and sum(r["bytes"] for r in refs) == 3196017685 and all(len(r["md5"]) == 32 for r in refs)
    lic = ENTRY["license"]
    assert lic["tier"] == "A" and lic["commercial_ok"] is True and "CC BY 4.0" in lic["terms"]


def test_ledger_row_matches_the_yaml_and_gates_downloads():
    """Ledger approvals are a human gate (2026-12-01): the row is pending until a person stamps it with
    tools/stamp_ledger_rows.py; while it is pending, placement, --local and compact refuse the entry."""
    ledger, entries = load_ledger(), load_entries()
    row = ledger["bicervi_bethesda"]
    assert row["terms_hash"] == terms_hash(entries["bicervi_bethesda"]) and row["tier"] == "A"
    assert row["status"] in ("pending", "approved")
    if row["status"] == "approved":
        assert row["approved_by"] and row["approved_date"]
        assert_dataset_approved("bicervi_bethesda", ledger, entries)
    else:
        assert not row["approved_by"] and not row["approved_date"]
        with pytest.raises(ComplianceError, match="human must approve"):
            assert_dataset_approved("bicervi_bethesda", ledger, entries)


def test_real_cache_matches_verified_counts():
    path = compact_root() / "bicervi_bethesda" / "records.jsonl"
    if not path.is_file() or "verified_counts" not in ENTRY["adapter_args"]:
        pytest.skip("cache not built")
    recs = [json.loads(x) for x in path.read_text().splitlines()]
    vc = ENTRY["adapter_args"]["verified_counts"]
    assert dict(Counter(r["split"] for r in recs)) == vc["records"]
    assert dict(Counter(r["labels"][0] for r in recs)) == vc["per_class"]
    assert all(r["official_split"] == "train" and r["group"] == r["relpath"] for r in recs)
