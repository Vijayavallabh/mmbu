"""Ziehl-Neelsen sputum smears (zn_tb_sputum_bacilli): registry entry, ledger row and gate, the committed member list
(fetch_lists/zn_tb_smear_members.json: training stems only, the current image of each stem), the list rules on a
synthetic central directory (leftover images, val / test members) and the adapter on a synthetic release: only listed
training files may be on disk, and records are the generic yolo adapter's."""
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.download import _excluded, _extract_cfg, download_dataset, include_names
from data_engine.fetch_lists import zn_tb_smear_members as zn
from data_engine.guard import ComplianceError
from data_engine.registry.ledger import DATASETS, load_ledger, terms_hash
from data_engine.registry.validate import validate_entry
from package.model_card import split_phrase

EID = "zn_tb_sputum_bacilli"
ENTRY = yaml.safe_load((DATASETS / f"{EID}.yaml").read_text())
LISTING = zn.load()
NATIVE = "Mycobacterium tuberculosis"


def test_registry_entry():
    assert validate_entry(ENTRY, EID) == []
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "zn_tb_smear"
    assert ENTRY["split"]["use"] == ["train"] and ENTRY["adapter_args"]["holdout_frac"] == 0
    lic = ENTRY["license"]
    assert lic["tier"] == "A" and lic["terms"].startswith("CC BY 4.0") and lic["permission"] is None
    assert lic["needs_human"].startswith("(0) LEDGER STAMP PENDING") and f"Stamp line: '{EID} - " in lic["needs_human"]
    (ref,) = ENTRY["source"]["download"]
    assert ref["method"] == "http" and ref["ref"] == zn.ARCHIVE["url"] and ref["filename"] == zn.ARCHIVE["name"]
    assert ref["bytes"] == zn.ARCHIVE["bytes"] and ref["sha256"] == zn.ARCHIVE["sha256"]
    assert [lab["native"] for lab in ENTRY["labels"]] == [NATIVE] == ENTRY["adapter_args"]["names"]
    assert split_phrase(ENTRY) == "official training split; no holdout"


def test_ledger_row_and_gate(tmp_path):
    row = load_ledger()[EID]
    assert row["terms_hash"] == terms_hash(ENTRY) and row["tier"] == "A" and row["status"] in ("pending", "approved")
    assert bool(row["approved_by"]) == bool(row["approved_date"]) == (row["status"] == "approved")
    if row["status"] == "approved":
        log = download_dataset(EID, raw_root=tmp_path, dry_run=True)
        assert [Path(f["out"]).name for f in log["files"]] == [zn.ARCHIVE["name"]]
    else:
        with pytest.raises(ComplianceError, match="ledger row is pending"):
            download_dataset(EID, raw_root=tmp_path, dry_run=True)
    assert not any(tmp_path.rglob("*.zip"))


def test_committed_list():
    pairs = LISTING["pairs"]
    assert len(pairs) == LISTING["counts"]["train_pairs"] == 1149 and LISTING["counts"]["empty_label_files"] == 31
    assert len(LISTING["leftovers"]) == 212 and not set(LISTING["leftovers"]) & set(LISTING["members"])
    members = sorted([p["image"] for p in pairs] + [p["label"] for p in pairs])
    assert members == LISTING["members"]
    assert hashlib.sha256("\n".join(members).encode()).hexdigest() == LISTING["sha256_of_names"]
    assert all(m.split("/")[1] == "train" for m in members)
    assert all(Path(p["image"]).stem == Path(p["label"]).stem for p in pairs)


def test_extract_rules():
    cfg = _extract_cfg("zn_tb_smear")
    assert include_names(cfg) == frozenset(LISTING["members"])
    for name in ("images/val/sputum_val_0001.jpg", "labels/test/sputum_test_0001.txt", "images/test/x.png",
                 "__MACOSX/x", "images/train/.DS_Store"):
        assert _excluded(name, cfg["exclude"]), name
    assert not any(_excluded(m, cfg["exclude"]) for m in LISTING["members"])


def _cd_entry(name: str, date: str, size: int = 10, crc: str | None = None) -> dict:
    return {"name": name, "size": size, "crc": crc or hashlib.sha1(name.encode()).hexdigest()[:8], "date": date}


def test_list_rules_on_a_synthetic_directory(monkeypatch):
    new, old = "2026-05-07", "2026-04-26"
    cd = [_cd_entry("images/", new), _cd_entry("labels/", new)]
    for split, n in (("train", 3), ("val", 1), ("test", 1)):
        for i in range(1, n + 1):
            stem = f"sputum_{split}_{i:04d}"
            cd.append(_cd_entry(f"labels/{split}/{stem}.txt", new))
            cd.append(_cd_entry(f"images/{split}/{stem}.jpg", new))
    cd.append(_cd_entry("images/train/sputum_train_0002.png", old))       # leftover of an earlier version
    monkeypatch.setattr(zn, "EXPECTED", {"entries": len(cd), "labels": {"train": 3, "val": 1, "test": 1},
                                         "images": {"train": 4, "val": 1, "test": 1},
                                         "two_images": {"train": 1}})
    out = zn.select(cd)
    assert [p["image"] for p in out["pairs"]] == [f"images/train/sputum_train_{i:04d}.jpg" for i in (1, 2, 3)]
    assert out["leftovers"] == ["images/train/sputum_train_0002.png"]
    assert not [m for m in out["members"] if "/val/" in m or "/test/" in m]
    cd[-1]["date"] = new                                                  # two images with the label's timestamp
    with pytest.raises(zn.ListError, match="share the label file's timestamp"):
        zn.select(cd)


# ---- adapter on a synthetic release -------------------------------------------------------------------------------
def _release(tmp: Path) -> tuple[Path, Path]:
    raw = tmp / "raw"
    files = {"sputum_train_0001": ("jpg", "0 0.5 0.5 0.1 0.2\n0 0.2 0.3 0.05 0.05\n"),
             "sputum_train_0002": ("png", "0 0.7 0.7 0.1 0.1\n"),
             "sputum_train_0003": ("jpg", "")}                            # an image without bacilli
    pairs = []
    for stem, (ext, lines) in files.items():
        img, lab = raw / "images" / "train" / f"{stem}.{ext}", raw / "labels" / "train" / f"{stem}.txt"
        img.parent.mkdir(parents=True, exist_ok=True)
        lab.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (200, 100), (210, 190, 120)).save(img)
        lab.write_text(lines)
        pairs.append({"image": img.relative_to(raw).as_posix(), "label": lab.relative_to(raw).as_posix(),
                      "image_bytes": img.stat().st_size, "label_bytes": lab.stat().st_size})
    listing = tmp / "list.json"
    listing.write_text(json.dumps({"pairs": pairs}))
    return raw, listing


def _entry(listing: Path) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"]["member_list"] = str(listing)
    return e


def test_adapter_records(tmp_path):
    raw, listing = _release(tmp_path)
    stats = Counter()
    recs = list(iter_dataset(_entry(listing), raw, tmp_path / "w", stats, source="raw"))
    assert [Path(r["relpath"]).name for r in recs] == ["sputum_train_0001.jpg", "sputum_train_0002.png"]
    assert recs[0]["box_labels"] == [NATIVE, NATIVE] and recs[0]["count"] == 2
    assert recs[0]["boxes"][0] == pytest.approx([90.0, 40.0, 20.0, 20.0])
    assert {r["official_split"] for r in recs} == {"train"} and {r["split"] for r in recs} == {"train"}
    assert stats["skip:no_annotations"] == 1


@pytest.mark.parametrize("extra", ["images/train/sputum_train_0002.jpg",      # a leftover beside the current image
                                   "images/val/sputum_val_0001.jpg", "labels/test/sputum_test_0001.txt"])
def test_adapter_refuses_unlisted_files(tmp_path, extra):
    raw, listing = _release(tmp_path)
    p = raw / extra
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x")
    with pytest.raises(AdapterError, match="not listed training members"):
        list(iter_dataset(_entry(listing), raw, tmp_path / "w", Counter(), source="raw"))


def test_real_layout():
    raw = Path("/home/prachh/work/mmbu/raw/zn_tb_smear")
    if not (raw / "images" / "train").is_dir():
        pytest.skip("ZN TB raw not on disk (ledger row pending)")
    stats = Counter()
    recs = list(iter_dataset(ENTRY, raw, raw.parent / "zn_tb_smear__work", stats, source="raw"))
    assert len(recs) == 1149 - 31 and not stats["invalid_records"]
