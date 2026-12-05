"""Wong 2022 amyloid-beta consensus adapter (wong2022_amyloid_consensus): fold CSVs pinned by git blob SHA-1, the
consensus-of-two floating-point labels to single labels at 0.99 (values above 1 allowed), fold disjointness, WSI and image
count guards, disk/fold agreement, size guard, the member-list selection, the registry entry, the ledger row and the
fetch_config guard, on a synthetic release; a real-data check when the release is on disk."""
import copy
import csv
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, iter_dataset, raw_available
from data_engine.adapters.custom import wong2022_amyloid as m
from data_engine.download import raw_dir
from data_engine.fetch_lists import wong2022_members as fl
from data_engine.fetchers import load_config
from data_engine.registry.ledger import DATASETS, LEDGER, terms_hash

E = yaml.safe_load((DATASETS / "wong2022_amyloid_consensus.yaml").read_text())
W1, W2 = "NA7UCDtemporalgyri _4G8", "cw13-0"
# fold -> [(imagename, cored, diffuse, CAA)]
FOLDS = {
    0: [(f"{W1}/{W1}_6_11_6.jpg", 1.0, 0.0, 0.0), (f"{W1}/{W1}_6_11_7.jpg", 0.0, 1.7, 0.0)],   # 1.7: summed overlaps
    1: [(f"{W2}/{W2}_1_2_3.jpg", 0.0, 0.0, 1.0)],
    2: [(f"{W2}/{W2}_1_2_4.jpg", 1.0, 1.0, 0.0)],
    3: [(f"{W2}/{W2}_9_9_9.jpg", 0.3, 0.0, 0.0)],
}


def blob(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def make_raw(tmp: Path, folds=FOLDS, size=(8, 8)):
    raw = tmp / "raw"
    (raw / "_downloads").mkdir(parents=True)
    shas = {}
    for k, rows in folds.items():
        name = f"val_fold_{k}_thresholding_2.csv"
        lines = [",username,sourcetile,imagename,cored,diffuse,CAA,negative,flag,notsure,source"]
        for img, c, d, a in rows:
            lines.append(f"0,consensus_of_2,{img[:-6]},{img},{c},{d},{a},0.0,0.0,0.0,{img.split('/')[0]}")
            p = raw / "tile_seg" / "blobs" / img
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.full((size[1], size[0], 3), 90, np.uint8)).save(p)
        data = ("\n".join(lines) + "\n").encode()
        (raw / "_downloads" / name).write_bytes(data)
        shas[name] = blob(data)
    (raw / "download_log.jsonl").write_text("{}\n")
    return raw, shas


def run(raw: Path, shas: dict, entry=None, **over):
    e = copy.deepcopy(entry or E)
    e["adapter_args"].update({"label_files": shas, "expected_wsis": 2, "expected_images": [5, 5], "expected_size": [8, 8]})
    e["adapter_args"].update(over)
    stats = Counter()
    return list(iter_dataset(e, raw, raw.parent / "work", stats, source="raw")), stats


def test_records_labels_groups(tmp_path):
    raw, shas = make_raw(tmp_path)
    recs, st = run(raw, shas)
    assert sorted((r["relpath"], r["labels"][0]) for r in recs) == [
        (f"{W1}/{W1}_6_11_6.jpg", "cored"), (f"{W1}/{W1}_6_11_7.jpg", "diffuse"), (f"{W2}/{W2}_1_2_3.jpg", "CAA")]
    assert st["skip:multi_class"] == 1 and st["skip:no_class"] == 1
    assert {r["group"] for r in recs} == {f"wsi_{W1}", f"wsi_{W2}"}
    assert all(r["official_split"] == "train" and r["size"] == [8, 8] for r in recs)


@pytest.mark.parametrize("problem", ["blob", "missing_csv", "three_folds", "test_file", "twice", "bad_name", "wsis",
                                     "images", "extra_image", "missing_image", "size", "negative_score", "classes"])
def test_drift_raises(tmp_path, problem):
    raw, shas = make_raw(tmp_path)
    over = {}
    if problem == "blob":
        shas = dict(shas, **{"val_fold_0_thresholding_2.csv": "0" * 40})
    elif problem == "missing_csv":
        (raw / "_downloads" / "val_fold_3_thresholding_2.csv").unlink()
    elif problem == "three_folds":
        shas = {k: v for k, v in shas.items() if "fold_3" not in k}
    elif problem == "test_file":
        p = raw / "_downloads" / "val_fold_3_thresholding_2.csv"
        p.rename(p.with_name("entire_test_thresholding_2.csv"))
        shas = {(k if "fold_3" not in k else "entire_test_thresholding_2.csv"): v for k, v in shas.items()}
    elif problem == "twice":
        raw, shas = make_raw(tmp_path / "b", folds={**FOLDS, 3: [FOLDS[0][0]]})
        over = {"expected_images": [4, 4]}
    elif problem == "bad_name":
        raw, shas = make_raw(tmp_path / "b", folds={**FOLDS, 3: [("noslash.jpg", 1, 0, 0)]})
    elif problem == "wsis":
        over = {"expected_wsis": 3}
    elif problem == "images":
        over = {"expected_images": [6, 9]}
    elif problem == "extra_image":
        Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(raw / "tile_seg" / "blobs" / W2 / f"{W2}_0_0_0.jpg")
    elif problem == "missing_image":
        (raw / "tile_seg" / "blobs" / W2 / f"{W2}_1_2_3.jpg").unlink()
    elif problem == "size":
        over = {"expected_size": [8, 9]}
    elif problem == "negative_score":
        raw, shas = make_raw(tmp_path / "b", folds={**FOLDS, 3: [(f"{W2}/{W2}_9_9_9.jpg", -0.3, 0.0, 0.0)]})
    else:
        over = {"classes": ["cored", "diffuse"]}
    with pytest.raises(AdapterError):
        run(raw, shas, **over)


def test_identical_repeat_inside_a_fold_counts_once(tmp_path):
    raw, shas = make_raw(tmp_path, folds={**FOLDS, 1: FOLDS[1] + FOLDS[1]})
    recs, st = run(raw, shas)
    assert len(recs) == 3 and st["dup_row_in_fold"] == 1
    raw, shas = make_raw(tmp_path / "b", folds={**FOLDS, 1: FOLDS[1] + [(FOLDS[1][0][0], 1.0, 0.0, 0.0)]})
    with pytest.raises(AdapterError):
        run(raw, shas)                                       # same image, other labels


def test_no_usable_split_reads_nothing(tmp_path, monkeypatch):
    raw, shas = make_raw(tmp_path)
    e = copy.deepcopy(E)
    e["adapter_args"]["label_files"] = shas
    e["split"]["use"] = ["val"]
    monkeypatch.setattr(m, "fold_rows", lambda *a: pytest.fail("the release was read"))
    assert list(iter_dataset(e, raw, tmp_path / "work", Counter(), source="raw")) == []


def test_member_selection():
    names = {"tile_seg/blobs/a/a_1_1_1.jpg", "tile_seg/blobs/a/a_1_1_2.jpg", "tile_seg/blobs/b/b_2_2_2.jpg"}
    assert fl.select(["a/a_1_1_1.jpg", "b/b_2_2_2.jpg", "a/a_1_1_1.jpg"], names) == [
        "tile_seg/blobs/a/a_1_1_1.jpg", "tile_seg/blobs/b/b_2_2_2.jpg"]
    with pytest.raises(ValueError):
        fl.select(["a/a_9_9_9.jpg"], names)


def test_registry_entry():
    a = E["adapter_args"]
    assert E["adapter"] == "custom" and E["source"]["download_group"] == "wong2022_amyloid" and E["split"]["use"] == ["train"]
    refs = E["source"]["download"]
    csvs = [r for r in refs if r["filename"].endswith(".csv")]
    assert sorted(r["filename"] for r in csvs) == sorted(a["label_files"]) and len(csvs) == 4
    assert all("2d204362569489b9ab4c861b6cb6c5b819659ada" in r["ref"] and "test" not in r["ref"] for r in csvs)
    (z,) = [r for r in refs if r["filename"] == "tile_seg.zip"]
    assert z["bytes"] == 21515070530 and z["ref"].startswith("https://files.osf.io/")
    assert a["classes"] == ["cored", "diffuse", "CAA"] and {lab["native"] for lab in E["labels"]} == set(a["classes"])
    assert a["expected_wsis"] == 20 and a["threshold"] == 0.99 and all(lab["provenance"] for lab in E["labels"])
    lic = E["license"]
    assert lic["tier"] == "A" and lic["permission"] is None and lic["needs_human"].startswith("(0) LEDGER STAMP PENDING")
    assert E["mmbu_source_risk"] == "confirmed_source"


def test_ledger_row_matches_the_registry_and_is_not_agent_stamped():
    with open(LEDGER, newline="") as f:
        row = {r["dataset_id"]: r for r in csv.DictReader(f)}["wong2022_amyloid_consensus"]
    assert row["terms_hash"] == terms_hash(E) and row["tier"] == "A"
    assert row["status"] in {"pending", "approved"}              # approved only by the user's stamp
    assert row["status"] == "pending" or (row["approved_by"] and row["approved_date"])


def test_fetch_config_guard():
    x = load_config()["wong2022_amyloid"]["extract"]
    assert x["include_from"] == "fetch_lists/wong2022_members.json" and x["range_members"] is True


RAW = raw_dir(E)


@pytest.mark.skipif(not raw_available(RAW) or not (RAW / "tile_seg").is_dir(), reason="Wong images not on disk")
def test_real_folds():
    rows = m.fold_rows(Context(E, RAW, RAW.parent / f"{RAW.name}__work", E["adapter_args"]))
    assert 12000 <= len(rows) <= 15000


def test_split_disclosure_cv_all_test():
    """The four training folds are all trained on; the phase-one test set and phase two never (ruling 2 of 2026-12-01)."""
    from package.model_card import split_disclosure, split_phrase
    d = split_disclosure(E)
    assert d["kind"] == "cv_all_test" and d["since"] == "2026-12-05" and "four cross-validation folds" in d["ruling"]
    assert split_phrase(E).startswith("official cross-validation folds, all used for training (the official test sets are "
                                      "never used); holdout by ")
