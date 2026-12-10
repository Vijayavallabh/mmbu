"""IDR idr0042 heart-failure adapter (nirschl2018_heart_failure): file-name classes and patients, SHA-1 checks against
SHA1SUMS, folder / count / size guards, the refusal of the held-out test set, the registry entry, the ledger row and the
fetch_config crawl guard, on a synthetic release; a real-data check when the crawled release is on disk."""
import copy
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, compact_root, iter_dataset, raw_available
from data_engine.adapters.custom import idr0042_heart as m
from data_engine.download import raw_dir
from data_engine.fetchers import load_config
from data_engine.registry.ledger import DATASETS, LEDGER, terms_hash

E = yaml.safe_load((DATASETS / "nirschl2018_heart_failure.yaml").read_text())
ROOT = E["adapter_args"]["root"]
# fold -> [(patient, class, rois)]
LAYOUT = {"fold_1": [("33381", "fal", 2), ("40001", "nrm", 2)], "test_fold_1": [("33385", "fal", 1), ("40002", "nrm", 1)]}


def make_raw(tmp: Path, layout=LAYOUT, size=(6, 5)) -> Path:
    raw = tmp / "raw"
    lines = []
    for folder, pats in layout.items():
        for patient, cls, n in pats:
            for k in range(1, n + 1):
                name = f"{patient}_{m.CODE[cls]}_{cls}_{k}_0.png"
                p = raw / ROOT / folder / name
                p.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(np.full((size[1], size[0], 3), (int(patient) + k) % 250, np.uint8)).save(p)
                lines.append(f"{hashlib.sha1(p.read_bytes()).hexdigest()}  ./training/{folder}/{name}")
    lines.append(f"{'0' * 40}  ./held-out_validation/33375_0_fal_1_0.png")      # test lines: names and hashes only
    lines.append(f"{'1' * 40}  ./information/20160816_training_patient_id.txt")
    (raw / "_downloads").mkdir(parents=True, exist_ok=True)
    (raw / "_downloads" / "SHA1SUMS").write_text("\n".join(lines) + "\n")
    (raw / "download_log.jsonl").write_text("{}\n")
    return raw


def args(**over) -> dict:
    a = {"folders": {"fold_1": 4, "test_fold_1": 2}, "expected_classes": {"fal": 3, "nrm": 3},
         "expected_patients": {"fal": 2, "nrm": 2}, "expected_size": [6, 5]}
    a.update(over)
    return a


def run(raw: Path, entry=None, **over):
    e = copy.deepcopy(entry or E)
    e["adapter_args"].update(args(**over))
    stats = Counter()
    return list(iter_dataset(e, raw, raw.parent / "work", stats, source="raw")), stats


def test_records_labels_groups(tmp_path):
    raw = make_raw(tmp_path)
    recs, st = run(raw)
    assert len(recs) == 6 and st["class:fal"] == 3 and st["class:nrm"] == 3
    assert Counter(r["labels"][0] for r in recs) == {"fal": 3, "nrm": 3}
    assert {r["group"] for r in recs} == {"patient_33381", "patient_40001", "patient_33385", "patient_40002"}
    assert all(r["official_split"] == "train" and r["size"] == [6, 5] for r in recs)
    assert {r["relpath"].split("/")[0] for r in recs} == {"fold_1", "test_fold_1"}
    a = [r for r in recs if r["group"] == "patient_33381"]
    assert len({r["split"] for r in a}) == 1                 # one patient, one side of the holdout


@pytest.mark.parametrize("problem", ["heldout_dir", "extra_folder", "count", "bad_name", "code_mismatch", "sha1",
                                     "not_in_sums", "class_counts", "patient_counts", "mixed_patient", "size",
                                     "no_sums", "folders_arg", "native"])
def test_drift_raises(tmp_path, problem):
    raw = make_raw(tmp_path)
    over, entry = {}, None
    if problem == "heldout_dir":
        (raw / ROOT / "held-out_validation").mkdir()
    elif problem == "extra_folder":
        (raw / ROOT / "fold_2").mkdir()
    elif problem == "count":
        over = {"folders": {"fold_1": 5, "test_fold_1": 2}}
    elif problem == "bad_name":
        (raw / ROOT / "fold_1" / "33381_0_fal_1_0.png").rename(raw / ROOT / "fold_1" / "33381-0-fal-1-0.png")
    elif problem == "code_mismatch":
        (raw / ROOT / "fold_1" / "33381_0_fal_1_0.png").rename(raw / ROOT / "fold_1" / "33381_1_fal_1_0.png")
    elif problem == "sha1":
        Image.fromarray(np.zeros((5, 6, 3), np.uint8)).save(raw / ROOT / "fold_1" / "40001_1_nrm_1_0.png")
    elif problem == "not_in_sums":
        p = raw / "_downloads" / "SHA1SUMS"
        p.write_text("\n".join(x for x in p.read_text().splitlines() if "40002_1_nrm_1_0" not in x) + "\n")
    elif problem == "class_counts":
        over = {"expected_classes": {"fal": 4, "nrm": 2}}
    elif problem == "patient_counts":
        over = {"expected_patients": {"fal": 1, "nrm": 3}}
    elif problem == "mixed_patient":
        src = raw / ROOT / "test_fold_1" / "40002_1_nrm_1_0.png"
        dst = raw / ROOT / "test_fold_1" / "33381_0_fal_9_0.png"
        src.rename(dst)
        sums = raw / "_downloads" / "SHA1SUMS"
        sums.write_text(sums.read_text().replace("test_fold_1/40002_1_nrm_1_0.png", "test_fold_1/33381_0_fal_9_0.png"))
        (raw / ROOT / "fold_1" / "40001_1_nrm_2_0.png").rename(raw / ROOT / "fold_1" / "33381_1_nrm_2_0.png")
        sums.write_text(sums.read_text().replace("fold_1/40001_1_nrm_2_0.png", "fold_1/33381_1_nrm_2_0.png"))
        over = {"expected_classes": {}, "expected_patients": {}}
    elif problem == "size":
        over = {"expected_size": [7, 5]}
    elif problem == "no_sums":
        (raw / "_downloads" / "SHA1SUMS").unlink()
    elif problem == "folders_arg":
        over = {"folders": {"fold_1": 4, "test_fold_1": 2, "held-out_validation": 1}}
    else:
        entry = copy.deepcopy(E)
        entry["labels"] = [lab for lab in entry["labels"] if lab["native"] != "nrm"]
    with pytest.raises(AdapterError):
        run(raw, entry, **over)


def test_os_metadata_ignored_and_no_usable_split_reads_nothing(tmp_path, monkeypatch):
    raw = make_raw(tmp_path)
    (raw / ROOT / ".DS_Store").write_bytes(b"\0")
    (raw / ROOT / "fold_1" / "._x.png").write_bytes(b"\0")
    recs, _ = run(raw)
    assert len(recs) == 6
    e = copy.deepcopy(E)
    e["adapter_args"].update(args())
    e["split"]["use"] = ["val"]
    monkeypatch.setattr(m, "scan", lambda *a: pytest.fail("the release was read"))
    assert list(iter_dataset(e, raw, tmp_path / "work", Counter(), source="raw")) == []


def test_registry_entry():
    a = E["adapter_args"]
    assert E["adapter"] == "custom" and E["source"]["download_group"] == "idr0042_heart" and E["split"]["use"] == ["train"]
    assert a["folders"] == {"fold_1": 770, "test_fold_1": 374} and sum(a["folders"].values()) == 1144
    assert a["expected_classes"] == {"fal": 517, "nrm": 627} and a["expected_patients"] == {"fal": 47, "nrm": 57}
    assert {lab["native"] for lab in E["labels"]} == {"fal", "nrm"} and all(lab["provenance"] for lab in E["labels"])
    refs = [r["ref"] for r in E["source"]["download"]]
    assert refs == ["https://ftp.ebi.ac.uk/pub/databases/IDR/idr0042-nirschl-wsideeplearning/training/",
                    "https://ftp.ebi.ac.uk/pub/databases/IDR/idr0042-nirschl-wsideeplearning/SHA1SUMS"]
    assert not any("held-out" in r for r in refs)
    assert E["source"]["download"][1]["sha256"] == "32027e31889ff09360853be410868a670269c64fdedf68e84812d9f5fbc5e7ef"
    lic = E["license"]
    assert lic["tier"] == "A" and lic["terms"].startswith("CC BY 4.0") and lic["permission"] is None
    assert lic["needs_human"].startswith("(0) LEDGER STAMP PENDING") and E["mmbu_source_risk"] == "confirmed_source"
    assert E["metadata"]["modality"] == "light microscopy" and E["metadata"]["stain"] == "hematoxylin and eosin"


def test_ledger_row_matches_the_registry_and_is_not_agent_stamped():
    with open(LEDGER, newline="") as f:
        row = {r["dataset_id"]: r for r in csv.DictReader(f)}["nirschl2018_heart_failure"]
    assert row["terms_hash"] == terms_hash(E) and row["tier"] == "A"
    assert row["status"] in {"pending", "approved"}              # approved only by the user's stamp
    assert row["status"] == "pending" or (row["approved_by"] and row["approved_date"])
    assert row["host"] == "ftp.ebi.ac.uk idr.openmicroscopy.org"


def test_fetch_config_crawl_guard():
    ex = load_config()["idr0042_heart"]["crawl"]["exclude"]
    import fnmatch
    assert any(fnmatch.fnmatch("held-out_validation/33375_0_fal_1_0.png", p) for p in ex)
    assert not any(fnmatch.fnmatch("fold_1/33381_0_fal_7_0.png", p) or fnmatch.fnmatch("test_fold_1/x.png", p) for p in ex)


RAW = raw_dir(E)


@pytest.mark.skipif(not raw_available(RAW) or not (RAW / ROOT).is_dir(), reason="idr0042 training folders not on disk")
def test_real_layout():
    ctx = Context(E, RAW, RAW.parent / f"{RAW.name}__work", E["adapter_args"])
    rois = m.scan(ctx)
    assert len(rois) == 1144


def test_split_disclosure_cv_all_test():
    """training/test_fold_1 is the paper's validation fold, trained on with fold_1 (ruling 2 of 2026-12-01)."""
    from package.model_card import split_disclosure, split_phrase
    d = split_disclosure(E)
    assert d["kind"] == "cv_all_test" and d["since"] == "2026-12-05" and "validation fold" in d["ruling"]
    assert split_phrase(E) == ("official cross-validation folds, all used for training (the official test sets are never "
                               "used); holdout by patient")


CACHE = compact_root() / "nirschl2018_heart_failure"


@pytest.mark.skipif(not (CACHE / "manifest.json").is_file(), reason="Nirschl compact cache not built")
def test_real_cache_counts():
    """Built 2026-12-07, re-verified 2026-12-10 (worktree w1b-micro; YAML notes): 1,144 records = fal 517 + nrm 627 (47 +
    57 patients, the paper's training set); the MSV-ID holdout by patient: train 1,001 (fal 462, nrm 539; 91 patients),
    holdout 143 (fal 55, nrm 88; 13 patients); every ROI 250 x 250; compact --verify ok."""
    mf = json.loads((CACHE / "manifest.json").read_text())
    assert mf["records"] == 1144 and mf["splits"] == {"train": 1001, "holdout": 143} and mf["n_errors"] == 0
    v = mf["verified"]
    assert v["ok"] is True and v["raw_records"] == v["cache_records"] == 1144 and not v["missing_in_cache"]
    recs = [json.loads(line) for line in open(CACHE / "records.jsonl")]
    assert Counter((r["split"], r["labels"][0]) for r in recs) == {("train", "fal"): 462, ("train", "nrm"): 539,
                                                                   ("holdout", "fal"): 55, ("holdout", "nrm"): 88}
    groups = {s: {r["group"] for r in recs if r["split"] == s} for s in ("train", "holdout")}
    assert (len(groups["train"]), len(groups["holdout"])) == (91, 13) and not groups["train"] & groups["holdout"]
    assert len({r["group"] for r in recs if r["labels"] == ["fal"]}) == 47 and len({r["group"] for r in recs}) == 104
    assert {tuple(r["size"]) for r in recs} == {(250, 250)} and {r["official_split"] for r in recs} == {"train"}
    assert not any("held-out" in r["relpath"] or "held_out" in r["relpath"] for r in recs)
