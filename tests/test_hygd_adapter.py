"""HYGD adapter (hygd_gon): Labels.csv -> labels, patient groups, the SHA256SUMS chain (pinned list, every file hashed),
the table / file / patient checks, the registry entry and the fetch_config rules, on a synthetic release; a real-data
check when the extracted release is on disk."""
import copy
import csv
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset, raw_available
from data_engine.adapters.custom import hygd as m
from data_engine.download import _excluded, _extract_cfg, raw_dir
from data_engine.registry.ledger import DATASETS

E = yaml.safe_load((DATASETS / "hygd_gon.yaml").read_text())
TOP = E["adapter_args"]["root"]
ROWS = [("0_0.jpg", "0", "GON+"), ("1_0.jpg", "1", "GON-"), ("1_1.jpg", "1", "GON-"), ("7_0.jpg", "7", "GON+"),
        ("7_1.jpg", "7", "GON+"), ("7_2.jpg", "7", "GON+")]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_sums(root: Path) -> str:
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt")
    (root / "SHA256SUMS.txt").write_text("".join(f"{sha(p)} {p.relative_to(root).as_posix()}\n" for p in files))
    return sha(root / "SHA256SUMS.txt")


def make_raw(tmp: Path, rows=ROWS) -> tuple[Path, str]:
    raw = tmp / "raw"
    root = raw / TOP
    (root / "Images").mkdir(parents=True)
    for i, (name, _, _) in enumerate(rows):
        Image.fromarray(np.full((10, 10, 3), 10 + 20 * i, np.uint8)).save(root / "Images" / name, quality=95)
    with open(root / "Labels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Image Name", "Patient", "Label", "Quality Score"])
        for name, patient, label in rows:
            w.writerow([name, patient, label, "5.9"])
    (root / "README.md").write_text("## Overview\n")
    (root / "LICENSE.txt").write_text("# ODC Attribution License (ODC-By)\n")
    return raw, write_sums(root)


def entry(pinned: str, **over) -> dict:
    e = copy.deepcopy(E)
    e["adapter_args"].update({"sha256sums_sha256": pinned, "expected_counts": {"GON+": 4, "GON-": 2},
                              "expected_patients": 3, **over})
    return e


def run(raw: Path, pinned: str, **over):
    stats = Counter()
    return list(iter_dataset(entry(pinned, **over), raw, raw.parent / "work", stats, source="raw")), stats


def test_records_labels_and_patient_groups(tmp_path):
    raw, pinned = make_raw(tmp_path)
    recs, st = run(raw, pinned)
    assert [(Path(r["relpath"]).name, r["labels"]) for r in recs] == [(n, [lab]) for n, _, lab in ROWS]
    assert all(r["relpath"].startswith(f"{TOP}/Images/") for r in recs)
    assert {r["official_split"] for r in recs} == {"train"} and all(r["size"] == [10, 10] for r in recs)
    groups = {Path(r["relpath"]).name: r["group"] for r in recs}
    assert groups["1_0.jpg"] == groups["1_1.jpg"] == "hygd_patient_1" and groups["0_0.jpg"] == "hygd_patient_0"
    for g in {r["group"] for r in recs}:                                   # one side of the holdout per patient
        assert len({r["split"] for r in recs if r["group"] == g}) == 1
    assert st["class:GON+"] == 4 and st["class:GON-"] == 2


def test_holdout_is_by_patient_hash(tmp_path):
    raw, pinned = make_raw(tmp_path)
    recs, _ = run(raw, pinned, holdout_frac=1.0)
    assert {r["split"] for r in recs} == {"holdout"}
    recs, _ = run(raw, pinned, holdout_frac=0.0)
    assert {r["split"] for r in recs} == {"train"}


@pytest.mark.parametrize("problem", ["tampered", "pinned", "unlisted", "missing_row", "extra_row", "patient", "label",
                                     "columns", "counts", "patients", "testdir", "duplicate"])
def test_drift_raises(tmp_path, problem):
    raw, pinned = make_raw(tmp_path)
    root, over = raw / TOP, {}
    if problem == "tampered":                                              # a file that no longer matches its checksum
        Image.fromarray(np.zeros((10, 10, 3), np.uint8)).save(root / "Images" / "7_2.jpg")
    elif problem == "pinned":
        over = {"sha256sums_sha256": "0" * 64}
    elif problem == "unlisted":
        Image.fromarray(np.zeros((10, 10, 3), np.uint8)).save(root / "Images" / "9_0.jpg")
    else:
        rows = list(ROWS)
        if problem == "missing_row":
            rows = rows[:-1]
        elif problem == "extra_row":
            rows = rows + [("8_0.jpg", "8", "GON+")]
        elif problem == "patient":
            rows[1] = ("1_0.jpg", "2", "GON-")
        elif problem == "label":
            rows[0] = ("0_0.jpg", "0", "suspect")
        elif problem == "duplicate":
            rows = rows + [rows[0]]
        with open(root / "Labels.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Image Name", "Patient", "Diagnosis" if problem == "columns" else "Label", "Quality Score"])
            for name, patient, label in rows:
                w.writerow([name, patient, label, "5.9"])
        pinned = write_sums(root)
        if problem == "counts":
            over = {"expected_counts": {"GON+": 3, "GON-": 3}}
        elif problem == "patients":
            over = {"expected_patients": 4}
        elif problem == "testdir":
            (raw / "test").mkdir()
    with pytest.raises(AdapterError):
        run(raw, pinned, **over)


def test_no_usable_split_reads_nothing(tmp_path, monkeypatch):
    raw, pinned = make_raw(tmp_path)
    e = entry(pinned)
    e["split"]["use"] = ["val"]
    monkeypatch.setattr(m, "sha256_file", lambda p: pytest.fail("a file was hashed"))
    assert list(iter_dataset(e, raw, tmp_path / "work", Counter(), source="raw")) == []


def test_registry_entry():
    a = E["adapter_args"]
    assert E["adapter"] == "custom" and E["source"]["download_group"] == "hygd" and E["split"]["use"] == ["train"]
    assert E["split"]["group_key"] == "patient_id" and a["holdout_frac"] == 0.08
    assert a["sha256sums_sha256"] == "0ef87def25b2e62fda566eaf1cf1d0976b786446b53572262573c292681dad1a"
    assert a["expected_counts"] == {"GON+": 548, "GON-": 199} and a["expected_patients"] == 288
    assert TOP == ("hillel-yaffe-glaucoma-dataset-hygd-a-gold-standard-annotated-fundus-dataset-for-glaucoma-detection"
                   "-1.1.0")
    assert {lab["native"] for lab in E["labels"]} == set(a["label_values"].values()) == {"GON+", "GON-"}
    (ref,) = E["source"]["download"]
    assert ref["ref"] == "https://physionet.org/content/hillel-yaffe-glaucoma-dataset/get-zip/1.1.0/"
    assert ref["bytes"] == 124214721
    lic = E["license"]
    assert lic["tier"] == "A" and "ODC-By 1.0" in lic["terms"] and lic["url"].startswith("https://opendatacommons.org/")
    assert lic["needs_human"].startswith("(0) LEDGER STAMP PENDING")


def test_fetch_config_keeps_every_real_member():
    cfg = _extract_cfg("hygd")
    for name in (f"{TOP}/Images/0_0.jpg", f"{TOP}/Images/288_1.jpg", f"{TOP}/Labels.csv", f"{TOP}/README.md",
                 f"{TOP}/LICENSE.txt", f"{TOP}/SHA256SUMS.txt"):
        assert not _excluded(name, cfg["exclude"]), name
    assert _excluded("__MACOSX/x", cfg["exclude"]) and _excluded(f"{TOP}/.DS_Store", cfg["exclude"])


RAW = raw_dir(E)


@pytest.mark.skipif(not raw_available(RAW) or not (RAW / TOP).is_dir(), reason="HYGD raw not on disk")
def test_real_layout():
    ctx = type("C", (), {})()
    ctx.raw, ctx.args = RAW, E["adapter_args"]
    items = m.scan(ctx)
    assert len(items) == 747 and len({p for _, p, _ in items}) == 288
