"""Chákṣu adapter (chaksu_glaucoma) and its member-list builder: the adapter refuses to run until the member review has
set the decision columns and values; with them, photographs join their majority decision on the case-insensitive stem;
the layout checks; the identical-photograph rule (photographs hashed at build time; one copy kept when the two decisions
agree, none when they differ; the groups must match the registry's record); the builder keeps only the photographs and
the six decision tables of the training archive (checked on the real member names), refuses a Test folder or count
drift, and stops at the ledger gate before any request; the registry entry and the fetch_config rules."""
import copy
import csv
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, iter_dataset, raw_available
from data_engine.adapters.custom import chaksu as m
from data_engine.download import _excluded, _extract_cfg, raw_dir
from data_engine.fetch_lists import chaksu_members as cm
from data_engine.guard import ComplianceError
from data_engine.registry.ledger import DATASETS

E = yaml.safe_load((DATASETS / "chaksu_glaucoma.yaml").read_text())
COLS = {"image": "Images", "decision": "Majority Decision"}               # synthetic: the real headers are set after the stamp
VALUES = {"GLAUCOMA SUSPECT": "Glaucoma", "NORMAL": "Normal"}
PHOTOS = {"Bosch": ["Image1.JPG", "P7_Image2.JPG"], "Forus": ["13.png"], "Remidio": ["IMG_2459.JPG", "37749.jpg"]}
DECISIONS = {"Bosch": [("Image1.jpg", "NORMAL"), ("P7_Image2", "GLAUCOMA SUSPECT")], "Forus": [("13.png", "NORMAL")],
             "Remidio": [("img_2459.JPG", "GLAUCOMA SUSPECT"), ("37749.jpg", "NORMAL")]}


def write_table(path: Path, rows, header=("Images", "Expert 1", "Majority Decision")) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for name, dec in rows:
            w.writerow([name, dec, dec])


def make_raw(tmp: Path, photos=PHOTOS, decisions=DECISIONS, copies=None) -> Path:
    """Distinct photographs per device and name; copies {'<device>/<name>': '<device>/<name>'} then copies the bytes."""
    raw = tmp / "raw"
    images = raw / "Train" / "1.0_Original_Fundus_Images"
    for k, (dev, names) in enumerate(photos.items()):
        d = images / dev
        d.mkdir(parents=True)
        for i, n in enumerate(names):
            Image.fromarray(np.full((5, 7, 3), 30 * (i + 1) + 7 * k, np.uint8)).save(
                d / n, format="PNG" if n.endswith("png") else "JPEG")
    for dst, src in (copies or {}).items():
        (images / dst).write_bytes((images / src).read_bytes())
    for dev, rows in decisions.items():
        write_table(raw / "Train" / "6.0_Glaucoma_Decision" / "Majority" / f"{dev}.csv", rows)
    return raw


def entry(**over) -> dict:
    e = copy.deepcopy(E)
    e["adapter_args"].update({"devices": {k: len(v) for k, v in PHOTOS.items()}, "decision_columns": COLS,
                              "label_values": VALUES, "identical_groups": [], "expected_kept_counts": None, **over})
    return e


def run(raw: Path, **over):
    stats = Counter()
    return list(iter_dataset(entry(**over), raw, raw.parent / "work", stats, source="raw")), stats


def test_refuses_until_the_member_review(tmp_path):
    raw = make_raw(tmp_path)
    e = copy.deepcopy(E)                                                   # the registry as committed: columns unknown
    e["adapter_args"]["devices"] = {k: len(v) for k, v in PHOTOS.items()}
    with pytest.raises(AdapterError, match="member review"):
        list(iter_dataset(e, raw, tmp_path / "work", Counter(), source="raw"))


def test_records_join_on_the_case_insensitive_stem(tmp_path):
    raw = make_raw(tmp_path)
    recs, st = run(raw)
    got = {r["relpath"].split("/", 2)[2]: r["labels"][0] for r in recs}
    assert got == {"Bosch/Image1.JPG": "Normal", "Bosch/P7_Image2.JPG": "Glaucoma", "Forus/13.png": "Normal",
                   "Remidio/37749.jpg": "Normal", "Remidio/IMG_2459.JPG": "Glaucoma"}
    assert all(r["relpath"].startswith("Train/1.0_Original_Fundus_Images/") for r in recs)
    assert {r["split"] for r in recs} == {"train"} and all(r["group"] == r["relpath"] for r in recs)
    assert all(r["size"] == [7, 5] for r in recs) and st["device:Remidio"] == 2
    recs, _ = run(raw, expected_counts={"Glaucoma": 2, "Normal": 3})
    assert len(recs) == 5


@pytest.mark.parametrize("problem", ["unknown_value", "missing_row", "extra_row", "duplicate_row", "stem_clash",
                                     "device_count", "columns", "testdir", "counts", "filetype", "devices"])
def test_drift_raises(tmp_path, problem):
    decisions = copy.deepcopy(DECISIONS)
    over = {}
    if problem == "unknown_value":
        decisions["Forus"] = [("13.png", "SUSPECT")]
    elif problem == "missing_row":
        decisions["Remidio"] = decisions["Remidio"][:1]
    elif problem == "extra_row":
        decisions["Forus"] = decisions["Forus"] + [("99.png", "NORMAL")]
    elif problem == "duplicate_row":
        decisions["Forus"] = decisions["Forus"] * 2
    raw = make_raw(tmp_path, decisions=decisions)
    tables = raw / "Train" / "6.0_Glaucoma_Decision" / "Majority"
    if problem == "stem_clash":
        d = raw / "Train" / "1.0_Original_Fundus_Images" / "Forus"
        (d / "13.jpg").write_bytes((d / "13.png").read_bytes())
    elif problem == "device_count":
        over = {"devices": {**{k: len(v) for k, v in PHOTOS.items()}, "Bosch": 3}}
    elif problem == "columns":
        write_table(tables / "Bosch.csv", DECISIONS["Bosch"], header=("Image", "Expert 1", "Decision"))
    elif problem == "testdir":
        (raw / "Test" / "1.0_Original_Fundus_Images").mkdir(parents=True)
    elif problem == "counts":
        over = {"expected_counts": {"Glaucoma": 3, "Normal": 2}}
    elif problem == "filetype":
        (raw / "Train" / "1.0_Original_Fundus_Images" / "Forus" / "notes.xls").write_bytes(b"x")
    elif problem == "devices":
        over = {"decision_files": {"Bosch": "6.0_Glaucoma_Decision/Majority/Bosch.csv"}}
    with pytest.raises(AdapterError):
        run(raw, **over)


def test_no_usable_split_reads_nothing(tmp_path, monkeypatch):
    raw = make_raw(tmp_path)
    e = entry()
    e["split"]["use"] = ["val"]
    monkeypatch.setattr(m, "read_decisions", lambda *a: pytest.fail("a decision table was read"))
    monkeypatch.setattr(m, "sha256_file", lambda p: pytest.fail("a photograph was hashed"))
    assert list(iter_dataset(e, raw, tmp_path / "work", Counter(), source="raw")) == []


# Two identical Bosch pairs as in the release: Image102 = Image120 with equal decisions (one copy kept) and
# Image107 = Image128 with different decisions (both dropped).
DUP_PHOTOS = {"Bosch": ["Image102.JPG", "Image120.JPG", "Image107.JPG", "Image128.JPG", "Image5.JPG"],
              "Forus": ["13.png"], "Remidio": ["IMG_2459.JPG"]}
DUP_DECISIONS = {"Bosch": [("Image102", "NORMAL"), ("Image120", "NORMAL"), ("Image107", "NORMAL"),
                           ("Image128", "GLAUCOMA SUSPECT"), ("Image5", "GLAUCOMA SUSPECT")],
                 "Forus": [("13.png", "NORMAL")], "Remidio": [("IMG_2459.JPG", "GLAUCOMA SUSPECT")]}
DUP_COPIES = {"Bosch/Image120.JPG": "Bosch/Image102.JPG", "Bosch/Image128.JPG": "Bosch/Image107.JPG"}
DUP_GROUPS = [["Bosch/Image102.JPG", "Bosch/Image120.JPG"], ["Bosch/Image107.JPG", "Bosch/Image128.JPG"]]
DUP_ARGS = {"devices": {k: len(v) for k, v in DUP_PHOTOS.items()}, "identical_groups": DUP_GROUPS,
            "expected_counts": {"Glaucoma": 3, "Normal": 4}}


def test_identical_photographs_keep_one_copy_when_the_decisions_agree(tmp_path):
    raw = make_raw(tmp_path, DUP_PHOTOS, DUP_DECISIONS, DUP_COPIES)
    recs, st = run(raw, **DUP_ARGS, expected_kept_counts={"Glaucoma": 2, "Normal": 2})
    got = {r["relpath"].split("/", 2)[2]: r["labels"][0] for r in recs}
    assert got == {"Bosch/Image102.JPG": "Normal", "Bosch/Image5.JPG": "Glaucoma", "Forus/13.png": "Normal",
                   "Remidio/IMG_2459.JPG": "Glaucoma"}
    assert st["identical_groups"] == 2 and st["identical_label_conflict_groups"] == 1
    assert st["drop:identical_copy"] == 1 and st["drop:identical_label_conflict"] == 2 and st["device:Bosch"] == 2


@pytest.mark.parametrize("problem", ["unrecorded", "not_found", "missing_record", "kept_counts"])
def test_identical_photographs_must_match_the_record(tmp_path, problem):
    raw = make_raw(tmp_path, DUP_PHOTOS, DUP_DECISIONS, DUP_COPIES)
    over = dict(DUP_ARGS)
    if problem == "unrecorded":
        over["identical_groups"] = DUP_GROUPS[:1]
    elif problem == "not_found":
        over["identical_groups"] = DUP_GROUPS + [["Bosch/Image5.JPG", "Forus/13.png"]]
    elif problem == "missing_record":
        over["identical_groups"] = None
    else:
        over["expected_kept_counts"] = {"Glaucoma": 3, "Normal": 2}
    with pytest.raises(AdapterError):
        run(raw, **over)


# ---- the member list -------------------------------------------------------------------------------------------------
def real_like_names(counts=cm.DEVICES) -> list[str]:
    """Member names in the real archive's form (central directory read 2026-12-02), with fewer annotation files."""
    names = ["Train/", "Train/1.0_Original_Fundus_Images/", "Train/1.0_Original_Fundus_Images/.DS_Store"]
    stems = {"Bosch": lambda i: f"Image{i}.JPG" if i % 9 else f"P{i}_Image1.JPG",
             "Forus": lambda i: f"{i}.png", "Remidio": lambda i: f"IMG_{2000 + i}.JPG" if i % 50 else f"{30000 + i}.jpg"}
    for dev, n in counts.items():
        names.append(f"Train/1.0_Original_Fundus_Images/{dev}/")
        names += [f"Train/1.0_Original_Fundus_Images/{dev}/{stems[dev](i)}" for i in range(1, n + 1)]
        names += [f"Train/2.0_Doctors_Annotations/Expert 1/{dev}/x{dev}.jpg",
                  f"Train/5.0_OD_OC_Mean_Median_Majority_STAPLE/{dev}/Disc/STAPLE/x.png",
                  f"Train/6.0_Glaucoma_Decision/Expert 1/{dev}.csv", f"Train/6.0_Glaucoma_Decision/Mean/{dev}.csv",
                  f"__MACOSX/Train/1.0_Original_Fundus_Images/{dev}/._x.JPG"]
    names += list(cm.TABLES) + ["Train/6.0_Glaucoma_Decision/Expert 5/.Rhistory",
                                "Train/6.0_Glaucoma_Decision/Expert 2/MajorityVsMeanVsMedian.pdf"]
    return names


def test_select_keeps_only_photographs_and_decision_tables():
    keep, counts = cm.select(real_like_names())
    assert len(keep) == sum(cm.DEVICES.values()) + 6 and counts["decision_tables"] == 6
    assert all(k.startswith("Train/1.0_Original_Fundus_Images/") or k in cm.TABLES for k in keep)
    assert not any("Expert" in k or "STAPLE" in k or "MACOSX" in k or "DS_Store" in k for k in keep)
    assert {f"photographs_{d}": n for d, n in cm.DEVICES.items()}.items() <= counts.items()


@pytest.mark.parametrize("problem", ["test_member", "count", "table", "device", "filetype"])
def test_select_refuses_drift(problem):
    names = real_like_names()
    if problem == "test_member":
        names.append("Test/1.0_Original_Fundus_Images/Bosch/Image1.JPG")
    elif problem == "count":
        names.remove("Train/1.0_Original_Fundus_Images/Forus/1.png")
    elif problem == "table":
        names.remove(cm.TABLES[0])
    elif problem == "device":
        names.append("Train/1.0_Original_Fundus_Images/Zeiss/1.JPG")
    else:
        names.append("Train/1.0_Original_Fundus_Images/Forus/1.tif")
    with pytest.raises(ValueError):
        cm.select(names)


def _no_request(*a, **k):
    pytest.fail("a request was made before the ledger gate")


def test_build_calls_the_ledger_gate_before_any_request(monkeypatch):
    calls = []

    def gate(dataset_id, url, *a, **k):
        calls.append((dataset_id, url))
        raise ComplianceError(f"{dataset_id}: ledger row is pending")
    monkeypatch.setattr("data_engine.registry.ledger.assert_download_allowed", gate)
    monkeypatch.setattr("data_engine.fetchers.figshare_file_source", _no_request)
    with pytest.raises(ComplianceError):
        cm.build()
    assert calls == [("chaksu_glaucoma", "https://ndownloader.figshare.com/files/37875672")]


def test_unstamped_row_stops_the_build(monkeypatch):
    from data_engine.registry.ledger import load_ledger
    if (load_ledger().get("chaksu_glaucoma") or {}).get("status") == "approved":
        pytest.skip("the row is stamped: the gate lets the build through")
    monkeypatch.setattr("data_engine.fetchers.figshare_file_source", _no_request)
    with pytest.raises(ComplianceError):
        cm.build()


def test_listed_members_pass_the_extract_rules():
    exclude = _extract_cfg("chaksu")["exclude"]
    keep, _ = cm.select(real_like_names())
    assert not [n for n in keep if _excluded(n, exclude)]
    for name in ("Test/1.0_Original_Fundus_Images/Bosch/Image1.JPG", "Train/2.0_Doctors_Annotations/Expert 1/a.jpg",
                 "Train/5.0_OD_OC_Mean_Median_Majority_STAPLE/Forus/Cup/STAPLE/1.png", "__MACOSX/Train/x",
                 "Train/6.0_Glaucoma_Decision/.DS_Store", "Train/6.0_Glaucoma_Decision/Expert 5/.Rhistory"):
        assert _excluded(name, exclude), name


# ---- registry and fetch_config ---------------------------------------------------------------------------------------
def test_registry_entry_and_fetch_config():
    a = E["adapter_args"]
    assert E["adapter"] == "custom" and E["source"]["download_group"] == "chaksu" and E["split"]["use"] == ["train"]
    assert a["holdout_frac"] == 0 and E["split"]["group_key"] == "image" and a["root"] == "Train"
    assert a["devices"] == cm.DEVICES == {"Bosch": 104, "Forus": 95, "Remidio": 810}
    assert a["decision_columns"] is None and a["label_values"] is None   # set at the member review, after the stamp
    assert set(a["decision_files"]) == set(a["devices"])
    assert {f"Train/{p}" for p in a["decision_files"].values()} <= set(cm.TABLES)
    (ref,) = E["source"]["download"]
    assert ref["ref"] == "https://ndownloader.figshare.com/files/37875672" and ref["filename"] == "Train.zip"
    assert ref["bytes"] == 8629271653 and ref["md5"] == "116970c47a89d435523f5c371b8d74a6"
    assert "37875687" not in str(E["source"])                              # Test.zip (figshare file 37875687) is no ref
    assert E["license"]["tier"] == "A" and E["license"]["needs_human"].startswith("(0) LEDGER STAMP PENDING")
    cfg = _extract_cfg("chaksu")
    assert cfg["range_members"] is True and cfg["include_from"] == "fetch_lists/chaksu_members.json"
    assert {lab["native"] for lab in E["labels"]} == {"Glaucoma", "Normal"}
    # the 6 byte-identical pairs of the central directory, all in Bosch; kept counts follow the decisions (member review)
    pairs = [(102, 120), (107, 128), (108, 144), (109, 145), (156, 157), (168, 169)]
    assert a["identical_groups"] == [[f"Bosch/Image{x}.JPG", f"Bosch/Image{y}.JPG"] for x, y in pairs]
    assert a["expected_kept_counts"] is None and a["expected_counts"] is None


RAW = raw_dir(E)


@pytest.mark.skipif(not raw_available(RAW) or not (RAW / "Train").is_dir(), reason="Chaksu raw not on disk")
def test_real_layout():
    if not E["adapter_args"].get("decision_columns"):
        pytest.skip("decision columns not set yet (member review)")
    ctx = Context(E, RAW, RAW.parent / f"{RAW.name}__work", E["adapter_args"])
    items = m.scan(ctx)
    assert len(items) == 1009
    kept = m.keep_distinct(ctx, items)                                     # raises unless exactly the 6 pairs are found
    assert ctx.stats["identical_groups"] == 6 and len(kept) == 1003 - ctx.stats["identical_label_conflict_groups"]
