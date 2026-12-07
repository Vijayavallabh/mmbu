"""Chula-ParasiteEgg-11 (chula_parasite_egg11): registry entry, ledger row and member rules (checked on the real member names of
the training zip's central directory, regenerated here and tied to the digest read on 2026-12-04), and the adapter on a
synthetic release: records with boxes, the category, count, name, type and box guards, and the test-material guard. The
real-data test runs once the training zip is extracted after the stamp."""
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset, raw_available
from data_engine.adapters.custom import chula_parasite_egg11 as m
from data_engine.download import _excluded, _extract_cfg, _wanted, raw_dir
from data_engine.registry.ledger import DATASETS, load_ledger, terms_hash
from data_engine.registry.validate import validate_entry
from package.model_card import split_phrase

ENTRY = yaml.safe_load((DATASETS / "chula_parasite_egg11.yaml").read_text())
ROOT = "Chula-ParasiteEgg-11/Chula-ParasiteEgg-11"
REAL_MEMBERS = sorted(["Chula-ParasiteEgg-11/", f"{ROOT}/", f"{ROOT}/data/", f"{ROOT}/labels.json"]
                      + [f"{ROOT}/data/{t}_{n:04d}.jpg" for t in m.TYPES for n in range(1, 1001)])


# ---- registry, ledger, fetch_config --------------------------------------------------------------------------------------
def test_registry_entry():
    assert validate_entry(ENTRY, "chula_parasite_egg11") == []
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "chula_parasite_egg11"
    assert ENTRY["split"]["use"] == ["train"] and ENTRY["split"]["group_key"] == "image"
    lic = ENTRY["license"]
    assert lic["tier"] == "A" and lic["terms"].startswith("MIT License") and lic["permission"] is None
    assert lic["needs_human"].startswith("(0) LEDGER STAMP PENDING") and "'chula_parasite_egg11 - " in lic["needs_human"]
    (ref,) = ENTRY["source"]["download"]
    assert ref["method"] == "http" and ref["bytes"] == 9116654386 and "/resolve/a74be06041ac93c4fb7492a4dc14a0a40a35048b/" in ref["ref"]
    assert ref["sha256"] == "22b395b3bb87819dad8969520c8c9ba161724d6742c280487be0460e02cc57df"
    assert "_test" not in ref["ref"] and "test_labels" not in ref["ref"]
    assert [lab["native"] for lab in ENTRY["labels"]] == m.TYPES
    assert all(lab["target"] == lab["native"] for lab in ENTRY["labels"])
    assert {t["type"] for t in ENTRY["tasks"]} == {"ungrounded_classification", "grounded_box", "detection"}
    assert ENTRY["adapter_args"]["per_type"] == 1000 and ENTRY["adapter_args"]["root"] == ROOT
    assert split_phrase(ENTRY) == "official training split; holdout by image"
    assert ENTRY["mmbu_source_risk"] == "possible_source"


def test_ledger_row_pending_or_human_stamped():
    row = load_ledger()["chula_parasite_egg11"]
    assert row["terms_hash"] == terms_hash(ENTRY) and row["tier"] == "A" and row["status"] in ("pending", "approved")
    assert bool(row["approved_by"]) == bool(row["approved_date"]) == (row["status"] == "approved")
    assert row["host"] == "huggingface.co ieee-dataport.org"


def test_member_rules_keep_every_training_member():
    assert hashlib.sha256("\n".join(REAL_MEMBERS).encode()).hexdigest() == \
        "04a03b7a258b2b11f950427600b502c1618e50e9b166c68938a8e83e2d016098"     # central directory read 2026-12-04
    cfg = _extract_cfg("chula_parasite_egg11")
    # no manual_reviewed key at all: its presence (true or false) makes the group manual-drop, and route 1 would only print
    # a human action instead of fetching (verification of 2026-12-04; fixed 2026-12-05)
    assert "manual_reviewed" not in cfg and not cfg.get("include_from")
    files = [n for n in REAL_MEMBERS if not n.endswith("/")]
    assert len(files) == 11001 and all(_wanted(n, False, cfg["exclude"], None) for n in files)
    for name in ("Chula-ParasiteEgg-11_test.zip", "test_labels_200.json", "Chula-ParasiteEgg-11_test/data/x.jpg",
                 "__MACOSX/x", f"{ROOT}/.DS_Store", f"{ROOT}/data/._a.jpg"):
        assert _excluded(name, cfg["exclude"]), name
    assert not _excluded("Chula-ParasiteEgg-11.zip", cfg["exclude"])


def _route1_dry_run(tmp_path, monkeypatch, ledger):
    """data_engine.download._download_ref on the registered ref, dry run, network blocked (nothing can be fetched)."""
    import socket

    from data_engine import download as d
    from data_engine.guard import ComplianceError
    from data_engine.registry.ledger import load_entries

    def no_net(*a, **k):
        raise RuntimeError("network blocked in this test")
    monkeypatch.setattr(socket.socket, "connect", no_net)
    monkeypatch.setattr(socket, "create_connection", no_net)
    entries = load_entries()
    log = {"files": [], "human_actions": [], "skipped": [], "deferred": [], "flags": []}
    (ref,) = entries["chula_parasite_egg11"]["source"]["download"]
    try:
        d._download_ref("chula_parasite_egg11", entries["chula_parasite_egg11"], ref, tmp_path / "chula_parasite_egg11",
                        tmp_path, ledger, entries, True, False, log)
    except ComplianceError as e:
        log["raised"] = str(e)
    return log, ref


def test_route1_fetches_the_pinned_ref_after_the_stamp(tmp_path, monkeypatch):
    """Route 1 is not a manual-drop group: before the stamp the ledger gate refuses (no human action is printed instead),
    and with the row as a stamp would leave it (an in-memory copy; the ledger file is not touched) the dry run plans the
    pinned Hugging Face resolve URL."""
    ledger = load_ledger()
    if ledger["chula_parasite_egg11"]["status"] != "approved":
        log, _ = _route1_dry_run(tmp_path, monkeypatch, ledger)
        assert "ledger row is pending" in log["raised"] and not log["human_actions"] and not log["files"]
    sim = copy.deepcopy(ledger)
    sim["chula_parasite_egg11"].update(status="approved", approved_by="test-simulation", approved_date="2026-12-05")
    log, ref = _route1_dry_run(tmp_path, monkeypatch, sim)
    assert not log.get("raised") and not log["human_actions"]
    assert log["files"] == [{"ref": ref["ref"], "dry_run": True,
                             "out": str(tmp_path / "chula_parasite_egg11" / "_downloads" / "Chula-ParasiteEgg-11.zip")}]


# ---- synthetic release ---------------------------------------------------------------------------------------------------
def make_raw(tmp: Path, per_type: int = 2, mutate=None) -> Path:
    raw = tmp / "raw"
    base = raw / ROOT
    (base / "data").mkdir(parents=True)
    images, anns = [], []
    for t in m.TYPES:
        for n in range(1, per_type + 1):
            fn = f"{t}_{n:04d}.jpg"
            Image.new("RGB", (40, 30), (120, 110, 90)).save(base / "data" / fn)
            iid = len(images) + 1
            images.append({"id": iid, "file_name": fn, "width": 40, "height": 30})
            anns.append({"id": len(anns) + 1, "image_id": iid, "category_id": m.TYPES.index(t), "bbox": [2, 3, 10, 8]})
            if n == 1:
                anns.append({"id": len(anns) + 1, "image_id": iid, "category_id": m.TYPES.index(t), "bbox": [20, 10, 15, 12]})
    doc = {"categories": [{"id": i, "name": t} for i, t in enumerate(m.TYPES)], "images": images, "annotations": anns}
    if mutate:
        mutate(doc, base)
    (base / "labels.json").write_text(json.dumps(doc))
    (raw / "_downloads").mkdir()
    (raw / "download_log.jsonl").write_text("{}\n")
    return raw


def entry(per_type: int = 2, skip_images=None) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"]["per_type"] = per_type
    e["adapter_args"]["skip_images"] = skip_images or {}           # the registry's 5 names are not in the synthetic release
    return e


def run(raw: Path, e=None):
    stats = Counter()
    return list(iter_dataset(e or entry(), raw, raw.parent / "work", stats, source="raw")), stats


def test_records(tmp_path):
    recs, st = run(make_raw(tmp_path))
    assert len(recs) == 22 and st["labels_json:images"] == 22
    r = {x["relpath"]: x for x in recs}[f"{ROOT}/data/Hookworm egg_0001.jpg"]
    assert r["labels"] == ["Hookworm egg"] and r["box_labels"] == ["Hookworm egg"] * 2 and r["count"] == 2
    assert r["boxes"] == [[2.0, 3.0, 10.0, 8.0], [20.0, 10.0, 15.0, 12.0]] and r["size"] == [40, 30]
    assert {x["official_split"] for x in recs} == {"train"} and {x["split"] for x in recs} <= {"train", "holdout"}


@pytest.mark.parametrize("problem", ["category", "count", "name", "type", "box", "extra_file", "test_zip", "outside"])
def test_drift_raises(tmp_path, problem):
    def mutate(doc, base):
        if problem == "category":
            doc["categories"][7]["name"] = "Opisthorchis viverrini"
        if problem == "count":
            doc["images"].pop()
        if problem == "name":
            doc["images"][0]["file_name"] = "Ascaris lumbricoides_9999.jpg"
        if problem == "type":
            doc["annotations"][0]["category_id"] = 3
        if problem == "box":
            doc["annotations"][0]["bbox"] = [2, 3, 0, 8]
        if problem == "outside":
            doc["annotations"][0]["bbox"] = [35, 3, 20, 8]          # a quarter inside the 40 x 30 image, image not listed
        if problem == "extra_file":
            Image.new("RGB", (4, 4)).save(base / "data" / "stray.jpg")
    raw = make_raw(tmp_path, mutate=mutate)
    if problem == "test_zip":
        (raw / "_downloads" / "Chula-ParasiteEgg-11_test.zip").write_bytes(b"PK")
    with pytest.raises(AdapterError):
        run(raw)


def test_no_usable_split_reads_nothing(tmp_path, monkeypatch):
    raw = make_raw(tmp_path)
    e = entry()
    e["split"]["use"] = ["val"]
    monkeypatch.setattr(m, "load_labels", lambda *a, **k: pytest.fail("labels.json was read"))
    assert list(iter_dataset(e, raw, tmp_path / "work", Counter(), source="raw")) == []


REAL = raw_dir(ENTRY)


@pytest.mark.skipif(not raw_available(REAL) or not (REAL / ROOT / "labels.json").is_file(), reason="Chula raw not on disk")
def test_real_release():
    images, counts = m.load_labels(REAL / ROOT, 1000, m.TYPES)
    assert counts["images"] == 11000 and len(images) == 11000


# ---- boxes across the image border (build of 2026-12-07: 99 of 11,031 boxes cross it by more than 1 px) -------------------
def test_visible_fraction():
    assert m.visible_fraction([0, 0, 10, 10], 40, 30) == 1.0
    assert m.visible_fraction([30, 3, 20, 8], 40, 30) == 0.5
    assert m.visible_fraction([-143, 357, 99, 66], 896, 960) == 0.0
    assert round(m.visible_fraction([2036, 2182, 349, 289], 2117, 4032), 3) == 0.232


def test_border_boxes_are_clipped_when_at_least_half_inside(tmp_path):
    def mutate(doc, base):
        doc["annotations"][0]["bbox"] = [30, 3, 20, 8]              # Ascaris lumbricoides_0001: half inside
    recs, st = run(make_raw(tmp_path, mutate=mutate))
    r = {x["relpath"]: x for x in recs}[f"{ROOT}/data/Ascaris lumbricoides_0001.jpg"]
    assert r["boxes"][0] == [30.0, 3.0, 10.0, 8.0] and st["clipped_box"] == 1 and len(recs) == 22


@pytest.mark.parametrize("listed", [True, False])
def test_mostly_outside_box_skips_only_a_listed_image(tmp_path, listed):
    def mutate(doc, base):
        doc["annotations"][0]["bbox"] = [-143, 3, 99, 6]            # wholly outside, as Opisthorchis viverrine_0012.jpg
    raw = make_raw(tmp_path, mutate=mutate)
    name = "Ascaris lumbricoides_0001.jpg"
    if not listed:
        with pytest.raises(AdapterError, match="skip_images"):
            run(raw)
        return
    recs, st = run(raw, entry(skip_images={name: "test"}))
    assert len(recs) == 21 and st["skip:box_mostly_outside"] == 1
    assert f"{ROOT}/data/{name}" not in {x["relpath"] for x in recs}


@pytest.mark.parametrize("problem", ["inside", "unknown"])
def test_skip_list_drift_raises(tmp_path, problem):
    raw = make_raw(tmp_path)
    name = "Ascaris lumbricoides_0002.jpg" if problem == "inside" else "Ascaris lumbricoides_0999.jpg"
    with pytest.raises(AdapterError, match="skip_images"):
        run(raw, entry(skip_images={name: "test"}))


def test_registered_skip_images():
    skip = ENTRY["adapter_args"]["skip_images"]
    assert sorted(skip) == ["Ascaris lumbricoides_0526.jpg", "Hookworm egg_0339.jpg", "Opisthorchis viverrine_0012.jpg",
                            "Opisthorchis viverrine_0143.jpg", "Opisthorchis viverrine_0144.jpg"]
    assert all(v for v in skip.values()) and m.MIN_INSIDE == 0.5


# ---- the compact cache of the build (numbers only; no image is shown) ---------------------------------------------------
def _cache():
    from data_engine.adapters.core import compact_root
    return compact_root() / "chula_parasite_egg11"


@pytest.mark.skipif(not (_cache() / "records.jsonl").is_file(), reason="chula_parasite_egg11 cache not built")
def test_real_cache_matches_verified_counts():
    """The cache of 2026-12-07 against adapter_args.verified_counts: records and boxes per split and type, one image per
    group, the 5 skipped images absent, every box of the image's type and inside the stored frame, the manifest verified."""
    from data_engine.adapters.core import compact_config_hash
    recs = [json.loads(x) for x in (_cache() / "records.jsonl").read_text().splitlines()]
    vc = ENTRY["adapter_args"]["verified_counts"]
    assert dict(Counter(r["split"] for r in recs)) == vc["records"] == vc["groups"]
    assert len({r["group"] for r in recs}) == len(recs) and sum(len(r["boxes"]) for r in recs) == vc["boxes"]
    for t in m.TYPES:
        assert dict(Counter(r["split"] for r in recs if r["labels"] == [t])) == vc[t]
    skipped = set(ENTRY["adapter_args"]["skip_images"])
    for r in recs:
        name = r["relpath"].rsplit("/", 1)[1]
        assert name not in skipped and name.startswith(r["labels"][0] + "_") and set(r["box_labels"]) == set(r["labels"])
        assert r["count"] == len(r["boxes"]) and max(r["size"]) <= 1280
        assert all(x >= 0 and y >= 0 and x + w <= r["size"][0] + 0.01 and y + h <= r["size"][1] + 0.01 for x, y, w, h in r["boxes"])
    manifest = json.loads((_cache() / "manifest.json").read_text())
    assert manifest["n_errors"] == 0 and manifest["verified"]["ok"] is True
    assert manifest["config_hash"] == compact_config_hash(ENTRY) and manifest["records"] == len(recs)
