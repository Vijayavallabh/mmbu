"""SARS-CoV-2 CT-scan dataset (sars_cov2_ct): the adapter on a synthetic release (class folders, numbering with a known
gap, the authors' train/test ImageDatastores, test images and their byte-size twins never opened, byte copies,
near-duplicate groups, cross-class, layout and list guards) and the registry entry (split lists as pinned download
refs, holdout_frac 0, ledger row regenerated from the YAML)."""
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import sars_cov2_ct as m
from data_engine.registry.ledger import DATASETS, load_ledger, terms_hash
from tests.test_matlab_imds import write_imds_mat

ENTRY = yaml.safe_load((DATASETS / "sars_cov2_ct.yaml").read_text())
ROOT = "_fetch/kaggle"
AUTHORS = ("", "\\\\", "srv", "SARS-Cov-2")                           # the authors' folder above their class folders
TEST_LIST = ["COVID/Covid (5).png", "non-COVID/Non-Covid (3).png"]
ABSENT = {"non-COVID/Non-Covid (2).png": 12345}                      # on the train list, not in the release (as 151)
REPO = "https://raw.githubusercontent.com/Plamen-Eduardo/xDNN-SARS-CoV-2-CT-Scan/54548dec42274a633867cd2984307f6a4bd2dbe5/"


def _slice(seed: int, w: int = 300, h: int = 220) -> np.ndarray:
    """A smooth random grey slice (distinct structure per seed)."""
    small = np.random.default_rng(seed).integers(0, 256, (8, 8), dtype=np.uint8)
    return np.asarray(Image.fromarray(small).resize((w, h), Image.BICUBIC))


def _save(path: Path, grey: np.ndarray, mode: str = "RGBA") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grey).convert(mode).save(path, format="PNG")


def _authors_path(key: str) -> tuple:
    folder, name = key.split("/")
    return AUTHORS + ({"non-COVID": "0", "COVID": "1"}[folder], name)


def write_lists(raw: Path, test=TEST_LIST, train=None, extra=None) -> None:
    """The authors' two datastores: test = the given keys, train = every other release number (incl. ABSENT); sizes
    from disk (ABSENT: made up); `extra` adds (authors' path, size) entries to the train list."""
    fetch = raw / ROOT
    on_disk = sorted(p.relative_to(fetch).as_posix() for p in fetch.glob("*/*.png"))
    train = sorted(set(on_disk) | set(ABSENT)) if train is None else train
    train = [k for k in train if k not in test]
    size = {**ABSENT, **{k: (fetch / k).stat().st_size for k in on_disk}}
    order = lambda keys: sorted(keys, key=lambda k: (k.split("/")[0] != "non-COVID", k))     # noqa: E731
    write_imds_mat(raw / "_downloads" / "imdsTest_SARS.mat", [(_authors_path(k), size[k]) for k in order(test)])
    write_imds_mat(raw / "_downloads" / "imdsTrain_SARS.mat",
                   [(_authors_path(k), size[k]) for k in order(train)] + list(extra or []), var="imdsTrain",
                   compress=False)


def make_raw(tmp: Path, before_lists=None, lists: bool = True) -> Path:
    """COVID 1..6 and non-COVID 1, 3, 4 (number 2 absent, as 151 on the release). Covid (2) is a byte copy of Covid (1),
    Covid (3) is Covid (1) made slightly brighter (a near-duplicate), Covid (4) is saved as RGB. Test list: Covid (5)
    and Non-Covid (3), written as bytes that are no image (opening one would fail); Covid (6) is on the train list but
    a byte copy of test image Covid (5)."""
    raw = tmp / "raw"
    c, n = raw / ROOT / "COVID", raw / ROOT / "non-COVID"
    _save(c / "Covid (1).png", _slice(1))
    (c / "Covid (2).png").write_bytes((c / "Covid (1).png").read_bytes())
    _save(c / "Covid (3).png", np.clip(_slice(1).astype(int) + 6, 0, 255).astype(np.uint8))
    _save(c / "Covid (4).png", _slice(4), mode="RGB")
    (c / "Covid (5).png").write_bytes(b"official test image, never read " * 31)
    (c / "Covid (6).png").write_bytes((c / "Covid (5).png").read_bytes())
    for i in (1, 4):
        _save(n / f"Non-Covid ({i}).png", _slice(100 + i))
    (n / "Non-Covid (3).png").write_bytes(b"official test image, never read " * 37)
    (raw / ROOT / m.KAGGLE_MARKER).write_text('{"ref": "plameneduardo/sarscov2-ctscan-dataset/2"}')
    if before_lists:
        before_lists(raw)
    if lists:
        write_lists(raw)
    return raw


def _entry(**args) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({"expected_numbers": {"COVID": [1, 6, []], "non-COVID": [1, 4, [2]]},
                              "expected_list_counts": {"train": {"COVID": 5, "non-COVID": 3},
                                                       "test": {"COVID": 1, "non-COVID": 1}}, **args})
    return e


def _run(raw: Path, entry: dict | None = None):
    st = Counter()
    recs = list(iter_dataset(entry or _entry(), raw, raw.parent / "work", st, source="raw"))
    return {Path(r["relpath"]).name: r for r in recs}, st


def test_records_split_copies_and_groups(tmp_path, monkeypatch):
    raw = make_raw(tmp_path)
    opened, hashed = [], []
    orig_open, orig_md5 = Image.open, m._md5
    monkeypatch.setattr(Image, "open", lambda fp, *a, **k: opened.append(Path(fp).name) or orig_open(fp, *a, **k))
    monkeypatch.setattr(m, "_md5", lambda p: hashed.append(p.name) or orig_md5(p))
    by, st = _run(raw)
    assert sorted(by) == ["Covid (1).png", "Covid (3).png", "Covid (4).png", "Non-Covid (1).png", "Non-Covid (4).png"]
    never = {"Covid (5).png", "Non-Covid (3).png", "Covid (6).png"}   # test images and the byte copy of one
    assert not never & set(opened) and not never & set(hashed) and opened and hashed
    cached = json.loads((raw / "_derived" / "near_dup_pairs.json").read_text())["images"]
    assert len(cached) == 6 and not any(Path(r).name in never for r in cached)
    assert st["skipped_split:test"] == 2 and st["skip:size_twin_of_test"] == 1 and st["list_absent_on_disk"] == 1
    assert st["skip:duplicate_image"] == 1 and st["records"] == 5 and not st.get("invalid_records")
    assert by["Covid (4).png"]["labels"] == ["COVID"] and by["Non-Covid (4).png"]["labels"] == ["non-COVID"]
    g = f"{ROOT}/COVID/Covid (1).png"
    assert by["Covid (1).png"]["group"] == by["Covid (3).png"]["group"] == g and by["Covid (1).png"]["cluster_size"] == 2
    assert by["Covid (4).png"]["group"] == f"{ROOT}/COVID/Covid (4).png" and by["Covid (4).png"]["cluster_size"] == 1
    assert by["Covid (1).png"]["size"] == [300, 220] and by["Non-Covid (4).png"]["image_n"] == 4
    assert {r["split"] for r in by.values()} == {"train"}                # holdout_frac 0: nothing is held out
    assert {r["official_split"] for r in by.values()} == {"train"}
    assert st["mode:COVID:RGB"] == 1 and st["groups"] == 4 and st["largest_group"] == 2


@pytest.mark.parametrize("damage,reason", [("extra_file", "unexpected entry"), ("gap", "numbering differs"),
                                           ("wrong_prefix", "unexpected entry"), ("folder", "differ from"),
                                           ("unexpected_number", "numbering differs"),
                                           ("cross_class_copy", "join the two classes"),
                                           ("cross_class_bytes", "byte copy of .* in the other class")])
def test_layout_drift_and_cross_class_copies_raise(tmp_path, damage, reason):
    def hurt(raw):
        c, n = raw / ROOT / "COVID", raw / ROOT / "non-COVID"
        if damage == "cross_class_copy":
            _save(n / "Non-Covid (4).png", np.clip(_slice(4).astype(int) + 6, 0, 255).astype(np.uint8))   # near copy
        elif damage == "cross_class_bytes":
            (n / "Non-Covid (4).png").write_bytes((c / "Covid (4).png").read_bytes())
    raw = make_raw(tmp_path, before_lists=hurt)                         # the lists agree with the damaged files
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
    with pytest.raises(AdapterError, match=reason):
        _run(raw)


@pytest.mark.parametrize("damage,reason", [("size", "bytes, the authors' train list says"),
                                           ("unlisted", "do not name every COVID number"), ("both_lists", "listed twice"),
                                           ("counts", "split list counts"), ("list_folder", "outside the class folders"),
                                           ("list_prefix", "not a Covid file"), ("missing_list", "not on disk"),
                                           ("not_a_datastore", "not a little-endian MAT v5 file")])
def test_split_list_guards(tmp_path, damage, reason):
    raw = make_raw(tmp_path, lists=False)
    e = _entry()
    if damage == "size":
        write_lists(raw)
        with open(raw / ROOT / "COVID" / "Covid (4).png", "ab") as f:   # the release changed after the split
            f.write(b"\0")
    elif damage == "unlisted":
        write_lists(raw, train=["COVID/Covid (1).png", "COVID/Covid (2).png", "COVID/Covid (3).png",
                                "COVID/Covid (6).png", "non-COVID/Non-Covid (1).png", "non-COVID/Non-Covid (2).png",
                                "non-COVID/Non-Covid (4).png"])        # Covid (4) on neither list
        e["adapter_args"]["expected_list_counts"]["train"]["COVID"] = 4
    elif damage == "both_lists":                                        # test image Covid (5) also on the train list
        size = (raw / ROOT / "COVID" / "Covid (5).png").stat().st_size
        write_lists(raw, extra=[(_authors_path("COVID/Covid (5).png"), size)])
    elif damage == "counts":
        write_lists(raw)
        e["adapter_args"]["expected_list_counts"]["test"]["COVID"] = 2
    elif damage == "list_folder":
        write_lists(raw, extra=[(AUTHORS + ("2", "Covid (9).png"), 10)])
    elif damage == "list_prefix":
        write_lists(raw, extra=[(AUTHORS + ("1", "Non-Covid (9).png"), 10)])
    elif damage == "missing_list":
        write_lists(raw)
        (raw / "_downloads" / "imdsTest_SARS.mat").unlink()
    else:
        write_lists(raw)
        (raw / "_downloads" / "imdsTest_SARS.mat").write_bytes(b"MATLAB 5.0 MAT-file".ljust(128, b" "))
    with pytest.raises(AdapterError, match=reason):
        _run(raw, e)


def test_no_usable_split_reads_nothing(tmp_path):
    e = _entry()
    e["split"]["use"] = ["val"]
    by, st = _run(tmp_path / "missing_raw", e)
    assert not by and st["skipped_split:train"] == 1


def test_registry_entry_split_refs_and_ledger_row():
    a = ENTRY["adapter_args"]
    assert ENTRY["adapter"] == "custom" and ENTRY["split"]["use"] == ["train"]
    assert set(ENTRY["split"]["official"]) == {"train", "test"}         # the authors' published 80/20 split
    assert {lab["native"] for lab in ENTRY["labels"]} == set(a["folder_labels"].values()) == {"COVID", "non-COVID"}
    assert a["root"] == ROOT and a["folder_labels"] == {"COVID": "COVID", "non-COVID": "non-COVID"}
    assert a["expected_numbers"] == {"COVID": [1, 1252, []], "non-COVID": [1, 1230, [151]]}
    assert a["split_datastores"] == {"train": "_downloads/imdsTrain_SARS.mat", "test": "_downloads/imdsTest_SARS.mat"}
    assert a["list_folders"] == {"0": "non-COVID", "1": "COVID"}
    assert a["expected_list_counts"] == {"train": {"COVID": 1002, "non-COVID": 984},
                                         "test": {"COVID": 250, "non-COVID": 246}}
    assert a["near_dup_tiers"] == [[0.28, None]] and a["holdout_frac"] == 0
    # adapters.check on the release fetched after the user's stamp (2026-12-01) gave exactly the predicted counts
    assert a["verified_counts"] == a["expected_counts"] and a["verified_counts"]["records"] == 1975
    refs = ENTRY["source"]["download"]
    assert {r["method"] for r in refs} == {"kaggle", "http"}
    kaggle = next(r for r in refs if r["method"] == "kaggle")
    assert kaggle["ref"] == "plameneduardo/sarscov2-ctscan-dataset/2"
    lists = {Path(r["ref"]).name: r for r in refs if r["method"] == "http"}
    assert set(lists) == {"imdsTrain_SARS.mat", "imdsTest_SARS.mat"}
    for name, r in lists.items():                                       # pinned commit, declared bytes and sha256
        assert r["ref"] == REPO + name and "_downloads/" + name in a["split_datastores"].values()
        assert int(r["bytes"]) > 0 and len(r["sha256"]) == 64
    assert ENTRY["license"]["tier"] == "B" and ENTRY["mmbu_source_risk"] == "nc_hidden_only"
    row = load_ledger()["sars_cov2_ct"]
    assert row["terms_hash"] == terms_hash(ENTRY)                       # regenerated from this YAML
    assert row["status"] in ("approved", "pending")                     # a human decides; no agent stamp is pinned
    assert bool(row["approved_by"] and row["approved_date"]) == (row["status"] == "approved")
    assert row["tier"] == "B" and row["commercial_ok"] == "False" and "CC BY-NC-SA 4.0" in row["license_terms"]
    assert row["host"].split() == ["raw.githubusercontent.com", "www.kaggle.com"]


LISTS_ON_DISK = Path("/home/prachh/work/mmbu/raw/sars_cov2_ct/_downloads")


@pytest.mark.skipif(not (LISTS_ON_DISK / "imdsTest_SARS.mat").exists(), reason="split lists not on disk")
def test_the_authors_lists_on_disk():
    refs = {Path(r["ref"]).name: r for r in ENTRY["source"]["download"] if r["method"] == "http"}
    table = m.read_split_lists(LISTS_ON_DISK.parent, ENTRY["adapter_args"]["split_datastores"],
                               ENTRY["adapter_args"]["list_folders"])
    m.check_lists(table, ENTRY["adapter_args"]["expected_list_counts"], ENTRY["adapter_args"]["expected_numbers"])
    for name, r in refs.items():
        assert hashlib.sha256((LISTS_ON_DISK / name).read_bytes()).hexdigest() == r["sha256"]
    assert table["COVID/Covid (135).png"][0] == "test" and table["COVID/Covid (134).png"][0] == "train"
    assert table["non-COVID/Non-Covid (151).png"] == ("train", 44970)
