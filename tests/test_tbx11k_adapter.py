"""TBX11K (tbx11k_cxr_class, tbx11k_tb_area): registry entries, ledger rows, the after-stamp member-list builder (training
images only, chosen by the release's training list; never validation, imgs/test or imgs/extra; the ledger gate comes before
any request) and its range-request config, and the adapter on a synthetic release: the training list decides the records,
folder classes, COCO boxes on TB images, and the list, category, box, validation-image and test-material guards. The
real-data test runs once the members are fetched."""
import copy
import json
from collections import Counter
from pathlib import Path

import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset, raw_available
from data_engine.adapters.custom import tbx11k as m
from data_engine.download import _excluded, _extract_cfg, raw_dir
from data_engine.fetch_lists import tbx11k_members as tm
from data_engine.guard import ComplianceError
from data_engine.registry.ledger import DATASETS, load_ledger, terms_hash
from data_engine.registry.validate import validate_entry
from package.model_card import split_phrase

IDS = ("tbx11k_cxr_class", "tbx11k_tb_area")
ENTRIES = {i: yaml.safe_load((DATASETS / f"{i}.yaml").read_text()) for i in IDS}


@pytest.mark.parametrize("eid", IDS)
def test_registry_entry(eid):
    e = ENTRIES[eid]
    assert validate_entry(e, eid) == []
    assert e["source"]["download_group"] == "tbx11k" and e["split"]["use"] == ["train"]
    lic = e["license"]
    assert lic["tier"] == "A" and lic["terms"].startswith("CC BY 4.0") and lic["permission"] is None
    assert lic["needs_human"].startswith("(0) LEDGER STAMP PENDING") and "tbx11k_cxr_class + tbx11k_tb_area" in lic["needs_human"]
    (ref,) = e["source"]["download"]
    assert ref["bytes"] == tm.ARCHIVE_BYTES and "1r-oNYTPiPCOUzSjChjCIYTdkjBTugqxR" in ref["ref"]
    assert tm.CD_NAMES_SHA256[:8] in e["version"]
    a = e["adapter_args"]
    assert a["mode"] == {"tbx11k_cxr_class": "class", "tbx11k_tb_area": "tb_area"}[eid]
    assert {"TBX11K/imgs/test", "TBX11K/lists/TBX11K_val.txt", "TBX11K/annotations/json/TBX11K_val.json"} <= set(a["never_open"])
    assert {k: int(v) for k, v in a["expected"].items()} == tm.TRAIN_COUNTS
    assert [lab["native"] for lab in e["labels"]] == (list(m.FOLDERS) if eid.endswith("class") else list(m.BOX_NATIVES))
    # targets are the dataset-native strings (fix of 2026-12-05); the project page's class names are synonyms
    assert all(lab["target"] == lab["native"] for lab in e["labels"])
    readable = {"health": "healthy", "sick": "sick & non-TB", "tb": "TB", "ActiveTuberculosis": "active tuberculosis",
                "ObsoletePulmonaryTuberculosis": "obsolete pulmonary tuberculosis"}
    assert all(readable[lab["native"]] in lab["synonyms"] for lab in e["labels"])
    assert split_phrase(e) == "official training split; holdout by image"


@pytest.mark.parametrize("eid", IDS)
def test_ledger_row_pending_or_human_stamped(eid):
    row = load_ledger()[eid]
    assert row["terms_hash"] == terms_hash(ENTRIES[eid]) and row["tier"] == "A" and row["status"] in ("pending", "approved")
    assert bool(row["approved_by"]) == bool(row["approved_date"]) == (row["status"] == "approved")


# ---- after-stamp member list ---------------------------------------------------------------------------------------------
def archive_names():
    names = ["TBX11K/", "TBX11K/README.md", "TBX11K/TBX11K_CVPR2020.pdf", "TBX11K/lists/TBX11K_train.txt",
             "TBX11K/lists/TBX11K_val.txt", "TBX11K/lists/all_test.txt", "TBX11K/lists/TBX11K_trainval.txt",
             "TBX11K/annotations/json/TBX11K_train.json", "TBX11K/annotations/json/TBX11K_val.json",
             "TBX11K/annotations/json/all_test.json", "TBX11K/annotations/xml/tb0001.xml", "TBX11K/code/make_json_anno.py",
             "TBX11K/imgs/test/unknown_1.png", "TBX11K/imgs/extra/da+db/train/x.png", "TBX11K/imgs/health/"]
    for folder, prefix in tm.FOLDERS.items():
        names += [f"TBX11K/imgs/{folder}/{prefix}{i:04d}.png" for i in range(1, tm.FOLDER_COUNTS[folder] + 1)]
    return names


def train_text(drop=0, extra=()):
    lines = [f"{folder}/{prefix}{i:04d}.png" for folder, prefix in tm.FOLDERS.items()
             for i in range(1, tm.TRAIN_COUNTS[folder] + 1)]
    return "\n".join(lines[drop:] + list(extra)) + "\n"


def test_member_list_is_the_training_list_only():
    keep, counts = tm.select(archive_names(), train_text())
    assert len(keep) == 6600 + 3 and set(tm.DOCS) <= set(keep)
    assert not [n for n in keep if "_val" in n or "/test/" in n or "/extra/" in n or "all_" in n or "trainval" in n]
    assert counts["train:health"] == counts["train:sick"] == 3000 and counts["train:tb"] == 600
    assert counts["skipped:validation_images"] == 1800
    assert "TBX11K/imgs/health/h3001.png" not in keep and "TBX11K/imgs/tb/tb0600.png" in keep   # h3001: a validation image here
    cfg = _extract_cfg("tbx11k")
    assert not [n for n in keep if _excluded(n, cfg["exclude"])]


@pytest.mark.parametrize("problem", ["outside_folder", "repeat", "count", "absent", "odd_member"])
def test_member_list_drift_raises(problem):
    names, text = archive_names(), train_text()
    if problem == "outside_folder":
        text = train_text(extra=["extra/x.png"])
    if problem == "repeat":
        text = train_text(extra=["health/h0001.png"])
    if problem == "count":
        text = train_text(drop=1)
    if problem == "absent":
        text = train_text(drop=1, extra=["health/h9999.png"])
    if problem == "odd_member":
        names = names + ["TBX11K/imgs/tb/odd.jpg"]
    with pytest.raises(ValueError):
        tm.select(names, text)


def test_builder_stops_at_the_ledger_gate_before_any_request(monkeypatch):
    if load_ledger()["tbx11k_cxr_class"]["status"] == "approved":
        pytest.skip("row stamped: the builder may now read the archive")
    import data_engine.fetchers as f

    def no_request(*a, **k):
        raise AssertionError("a request was made before the ledger gate")
    monkeypatch.setattr(f, "_pinned_range", no_request)
    monkeypatch.setattr(f, "_RangeFile", no_request)
    with pytest.raises(ComplianceError):
        tm.build()


def test_fetch_config_requests_only_listed_members():
    cfg = _extract_cfg("tbx11k")
    assert cfg["range_members"] is True and cfg["include_from"] == "fetch_lists/tbx11k_members.json"
    for name in ("TBX11K/imgs/test/unknown_1.png", "TBX11K/imgs/extra/mc+shenzhen/train/x.png",
                 "TBX11K/annotations/json/all_test.json", "TBX11K/lists/all_test.txt", "TBX11K/lists/TBX11K_val.txt",
                 "TBX11K/annotations/json/TBX11K_val.json", "TBX11K/lists/TBX11K_trainval.txt",
                 "TBX11K/annotations/xml/tb0001.xml", "TBX11K/TBX11K_CVPR2020.pdf"):
        assert _excluded(name, cfg["exclude"]), name


# ---- synthetic release ---------------------------------------------------------------------------------------------------
def make_raw(tmp: Path, boxes=None, extra_list=()) -> Path:
    raw = tmp / "raw"
    base = raw / "TBX11K"
    train = ["health/h1.png", "health/h2.png", "sick/s1.png", "tb/tb1.png", "tb/tb2.png", *extra_list]
    for rel in train:
        (base / "imgs" / rel).parent.mkdir(parents=True, exist_ok=True)
        Image.new("L", (64, 64), 80).save(base / "imgs" / rel)
    (base / "lists").mkdir()
    (base / "lists" / "TBX11K_train.txt").write_text("\n".join(train) + "\n")
    (base / "annotations" / "json").mkdir(parents=True)
    images = [{"id": i, "file_name": r, "width": 64, "height": 64} for i, r in enumerate(train[:5])]
    anns = boxes if boxes is not None else [
        {"id": 1, "image_id": 3, "category_id": 1, "bbox": [5, 5, 10, 12]},
        {"id": 2, "image_id": 3, "category_id": 2, "bbox": [30, 30, 8, 8]},
        {"id": 3, "image_id": 4, "category_id": 2, "bbox": [1, 2, 3, 4]}]
    cats = [{"id": 1, "name": "ActiveTuberculosis"}, {"id": 2, "name": "ObsoletePulmonaryTuberculosis"},
            {"id": 3, "name": "PulmonaryTuberculosis"}]
    (base / "annotations" / "json" / "TBX11K_train.json").write_text(json.dumps({"images": images, "annotations": anns,
                                                                                  "categories": cats}))
    return raw


def run(raw: Path, eid: str, **args):
    e = copy.deepcopy(ENTRIES[eid])
    e["adapter_args"].update({"expected": {"health": 2, "sick": 1, "tb": 2}, **args})
    stats = Counter()
    return list(iter_dataset(e, raw, raw.parent / "work", stats, source="raw")), stats


def test_class_records(tmp_path):
    recs, st = run(make_raw(tmp_path), "tbx11k_cxr_class")
    assert sorted((Path(r["relpath"]).name, r["labels"][0]) for r in recs) == [
        ("h1.png", "health"), ("h2.png", "health"), ("s1.png", "sick"), ("tb1.png", "tb"), ("tb2.png", "tb")]


def test_tb_area_records(tmp_path):
    recs, st = run(make_raw(tmp_path), "tbx11k_tb_area")
    by = {Path(r["relpath"]).name: r for r in recs}
    assert sorted(by) == ["tb1.png", "tb2.png"]
    assert by["tb1.png"]["box_labels"] == ["ActiveTuberculosis", "ObsoletePulmonaryTuberculosis"]
    assert by["tb1.png"]["labels"] == ["ActiveTuberculosis", "ObsoletePulmonaryTuberculosis"]
    assert by["tb1.png"]["boxes"][0] == [5.0, 5.0, 10.0, 12.0] and by["tb2.png"]["count"] == 1


@pytest.mark.parametrize("problem", ["count", "test_dir", "val_list", "val_image", "category3", "outside",
                                     "tb_without_box", "box_on_health"])
def test_drift_raises(tmp_path, problem):
    boxes = None
    if problem == "category3":
        boxes = [{"id": 1, "image_id": 3, "category_id": 3, "bbox": [5, 5, 10, 12]},
                 {"id": 2, "image_id": 4, "category_id": 1, "bbox": [5, 5, 10, 12]}]
    if problem == "outside":
        boxes = [{"id": 1, "image_id": 3, "category_id": 1, "bbox": [60, 5, 10, 12]},
                 {"id": 2, "image_id": 4, "category_id": 1, "bbox": [5, 5, 10, 12]}]
    if problem == "tb_without_box":
        boxes = [{"id": 1, "image_id": 3, "category_id": 1, "bbox": [5, 5, 10, 12]}]
    if problem == "box_on_health":
        boxes = [{"id": 1, "image_id": 0, "category_id": 1, "bbox": [5, 5, 10, 12]},
                 {"id": 2, "image_id": 3, "category_id": 1, "bbox": [5, 5, 10, 12]},
                 {"id": 3, "image_id": 4, "category_id": 1, "bbox": [5, 5, 10, 12]}]
    raw = make_raw(tmp_path, boxes)
    if problem == "test_dir":
        (raw / "TBX11K" / "imgs" / "test").mkdir()
    if problem == "val_list":
        (raw / "TBX11K" / "lists" / "TBX11K_val.txt").write_text("tb/tb9.png\n")
    if problem == "val_image":                                         # an image the training list does not name
        Image.new("L", (64, 64), 80).save(raw / "TBX11K" / "imgs" / "tb" / "tb9.png")
    with pytest.raises(AdapterError):
        run(raw, "tbx11k_tb_area", **({"expected": {"health": 3, "sick": 1, "tb": 2}} if problem == "count" else {}))


REAL = raw_dir(ENTRIES["tbx11k_cxr_class"])


@pytest.mark.skipif(not raw_available(REAL) or not (REAL / "TBX11K" / "lists").is_dir(), reason="TBX11K raw not on disk")
def test_real_training_list():
    assert len(m.train_list(REAL / "TBX11K", ENTRIES["tbx11k_cxr_class"]["adapter_args"]["expected"])) == 6600
