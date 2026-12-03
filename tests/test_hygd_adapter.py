"""HYGD adapter (hygd_gon): Labels.csv -> labels, patient groups, the SHA256SUMS chain (pinned list, every file hashed),
the table / file / patient checks, the identical-image rule (patients sharing an identical image form one holdout group;
one copy is kept when the labels agree, none when they differ; the groups must match the registry's record), the
registry entry and the fetch_config rules, on a synthetic release; a real-data check when the extracted release is on
disk."""
import copy
import json
import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, compact_root, iter_dataset, raw_available
from data_engine.adapters.custom import hygd as m
from data_engine.adapters.custom.identical_files import components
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


def make_raw(tmp: Path, rows=ROWS, copies=None) -> tuple[Path, str]:
    """Distinct images per row; copies {name: source name} then copies the bytes (before SHA256SUMS.txt is written)."""
    raw = tmp / "raw"
    root = raw / TOP
    (root / "Images").mkdir(parents=True)
    for i, (name, _, _) in enumerate(rows):
        colour = (10 + 20 * (i % 12), 10 + 20 * (i // 12), 90)
        Image.fromarray(np.full((10, 10, 3), colour, np.uint8)).save(root / "Images" / name, quality=95)
    for dst, src in (copies or {}).items():
        (root / "Images" / dst).write_bytes((root / "Images" / src).read_bytes())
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
                              "expected_patients": 3, "identical_groups": [], "expected_holdout_groups": None,
                              "expected_kept_counts": None, **over})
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


# Identical images as in the release: across patients with equal labels (3_0 = 5_0, and 5_1 = 12_0, a chain linking
# patients 3, 5 and 12), across patients with different labels (8_0 = 9_0) and inside one patient (4_0 = 4_1).
DUP_ROWS = [("0_0.jpg", "0", "GON+"), ("3_0.jpg", "3", "GON-"), ("3_1.jpg", "3", "GON-"), ("4_0.jpg", "4", "GON+"),
            ("4_1.jpg", "4", "GON+"), ("5_0.jpg", "5", "GON-"), ("5_1.jpg", "5", "GON+"), ("8_0.jpg", "8", "GON+"),
            ("8_1.jpg", "8", "GON+"), ("9_0.jpg", "9", "GON-"), ("9_1.jpg", "9", "GON-"), ("12_0.jpg", "12", "GON+")]
DUP_COPIES = {"5_0.jpg": "3_0.jpg", "12_0.jpg": "5_1.jpg", "9_0.jpg": "8_0.jpg", "4_1.jpg": "4_0.jpg"}
DUP_GROUPS = [["3_0.jpg", "5_0.jpg"], ["4_0.jpg", "4_1.jpg"], ["5_1.jpg", "12_0.jpg"], ["8_0.jpg", "9_0.jpg"]]
DUP_ARGS = {"expected_counts": {"GON+": 7, "GON-": 5}, "expected_patients": 7, "identical_groups": DUP_GROUPS}


def test_identical_images_merge_patients_and_keep_one_copy_per_agreeing_pair(tmp_path):
    raw, pinned = make_raw(tmp_path, DUP_ROWS, DUP_COPIES)
    recs, st = run(raw, pinned, **DUP_ARGS, expected_holdout_groups=4, expected_kept_counts={"GON+": 4, "GON-": 3})
    got = {Path(r["relpath"]).name: (r["labels"][0], r["group"]) for r in recs}
    assert got == {"0_0.jpg": ("GON+", "hygd_patient_0"),
                   "3_0.jpg": ("GON-", "hygd_patient_3+5+12"), "3_1.jpg": ("GON-", "hygd_patient_3+5+12"),
                   "5_1.jpg": ("GON+", "hygd_patient_3+5+12"),            # 5_1 kept, its copy 12_0 dropped
                   "4_0.jpg": ("GON+", "hygd_patient_4"),                 # 4_1 dropped (copy inside one patient)
                   "8_1.jpg": ("GON+", "hygd_patient_8+9"), "9_1.jpg": ("GON-", "hygd_patient_8+9")}   # 8_0 = 9_0: both out
    assert st["identical_groups"] == 4 and st["identical_label_conflict_groups"] == 1
    assert st["drop:identical_copy"] == 3 and st["drop:identical_label_conflict"] == 2
    assert st["holdout_groups"] == 4 and st["holdout_groups_merged"] == 2 and st["records"] == 7
    for frac in (0.0, 0.5, 1.0):                                           # one side of the holdout per merged group
        recs, _ = run(raw, pinned, **DUP_ARGS, holdout_frac=frac)
        for g in {r["group"] for r in recs}:
            assert len({r["split"] for r in recs if r["group"] == g}) == 1


@pytest.mark.parametrize("problem", ["unrecorded", "not_found", "missing_record", "holdout_groups", "kept_counts"])
def test_identical_images_must_match_the_record(tmp_path, problem):
    raw, pinned = make_raw(tmp_path, DUP_ROWS, DUP_COPIES)
    over = dict(DUP_ARGS)
    if problem == "unrecorded":
        over["identical_groups"] = DUP_GROUPS[1:]
    elif problem == "not_found":
        over["identical_groups"] = DUP_GROUPS + [["0_0.jpg", "3_1.jpg"]]
    elif problem == "missing_record":
        over["identical_groups"] = None
    elif problem == "holdout_groups":
        over["expected_holdout_groups"] = 7                               # the patients, not the merged groups
    else:
        over["expected_kept_counts"] = {"GON+": 5, "GON-": 3}
    with pytest.raises(AdapterError):
        run(raw, pinned, **over)


def write_release_labels(root: Path, rows=ROWS, last=lambda i: "", header_tail=("",)) -> str:
    """Labels.csv as 1.1.0 writes it (read 2026-12-03): CRLF lines that all end with a comma, the header too; returns
    the new pinned sha256 of SHA256SUMS.txt."""
    lines = [",".join(("Image Name", "Patient", "Label", "Quality Score") + tuple(header_tail))]
    lines += [f"{name},{patient},{label},5.9,{last(i)}" for i, (name, patient, label) in enumerate(rows)]
    (root / "Labels.csv").write_bytes(("\r\n".join(lines) + "\r\n").encode())
    return write_sums(root)


def test_the_release_layout_with_a_trailing_comma_on_every_line(tmp_path):
    raw, _ = make_raw(tmp_path)
    pinned = write_release_labels(raw / TOP)
    recs, st = run(raw, pinned)
    assert Counter(r["labels"][0] for r in recs) == {"GON+": 4, "GON-": 2} and st["records"] == 6


@pytest.mark.parametrize("problem", ["value_in_last_column", "two_unnamed_columns", "named_last_column", "short_row"])
def test_the_trailing_column_must_stay_empty(tmp_path, problem):
    raw, _ = make_raw(tmp_path)
    root = raw / TOP
    if problem == "value_in_last_column":
        pinned = write_release_labels(root, last=lambda i: "x" if i == 3 else "")
    elif problem == "two_unnamed_columns":
        pinned = write_release_labels(root, last=lambda i: ",", header_tail=("", ""))
    elif problem == "named_last_column":
        pinned = write_release_labels(root, header_tail=("Notes",))
    else:
        pinned = write_release_labels(root)
        text = (root / "Labels.csv").read_text().replace("7_1.jpg,7,GON+,5.9,", "7_1.jpg,7,GON+")
        (root / "Labels.csv").write_text(text)
        pinned = write_sums(root)
    with pytest.raises(AdapterError):
        run(raw, pinned)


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
    assert lic["needs_human"].startswith("(0) STAMPED by the user on 2026-12-02")
    assert ("other attribution-only licences such as ODC-By 1.0 (user decision 2026-12-02, hygd_gon: PhysioNet open "
            "access, not credentialed). Use.") in lic["needs_human"]               # the line the user approved verbatim


def test_registry_identical_groups_and_merged_patients():
    """The 10 identical pairs of the pinned SHA256SUMS.txt: 4 inside one patient, 6 across patients, which link 288
    patients into 283 holdout groups."""
    a = E["adapter_args"]
    groups = a["identical_groups"]
    assert len(groups) == 10 and all(len(g) == 2 for g in groups) and len({k for g in groups for k in g}) == 20
    patient = {k: k.split("_")[0] for g in groups for k in g}
    within = [g for g in groups if len({patient[k] for k in g}) == 1]
    assert sorted(patient[g[0]] for g in within) == ["148", "56", "86", "94"]
    linked = components(patient, groups)
    merged = sorted({c for c in linked.values() if len(c) > 1})
    assert merged == [("187", "197"), ("239", "257"), ("65", "81", "110", "180")]
    assert a["expected_holdout_groups"] == a["expected_patients"] - sum(len(c) - 1 for c in merged) == 283
    # member review 2026-12-03 (Labels.csv first read): both labels of every pair agree, so one copy of each is kept
    assert a["expected_kept_counts"] == {"GON+": 540, "GON-": 197}
    assert sum(a["expected_kept_counts"].values()) == sum(a["expected_counts"].values()) - len(groups) == 737


def test_fetch_config_keeps_every_real_member():
    cfg = _extract_cfg("hygd")
    for name in (f"{TOP}/Images/0_0.jpg", f"{TOP}/Images/288_1.jpg", f"{TOP}/Labels.csv", f"{TOP}/README.md",
                 f"{TOP}/LICENSE.txt", f"{TOP}/SHA256SUMS.txt"):
        assert not _excluded(name, cfg["exclude"]), name
    assert _excluded("__MACOSX/x", cfg["exclude"]) and _excluded(f"{TOP}/.DS_Store", cfg["exclude"])


RAW = raw_dir(E)


@pytest.mark.skipif(not raw_available(RAW) or not (RAW / TOP).is_dir(), reason="HYGD raw not on disk")
def test_real_layout():
    ctx = Context(E, RAW, RAW.parent / f"{RAW.name}__work", E["adapter_args"])
    items = m.scan(ctx)
    assert len(items) == 747 and len({p for _, p, _, _ in items}) == 288
    kept = m.select(ctx, items)                                            # raises unless the 10 pairs and 283 groups hold
    assert ctx.stats["identical_groups"] == 10 and len({g for _, _, g in kept}) <= 283
    assert 727 <= len(kept) == 747 - 10 - ctx.stats["identical_label_conflict_groups"] <= 737


# ---- the compact cache of the build (numbers only; no image is shown) ---------------------------------------------------
CACHE = compact_root() / E["id"]


def cached_records() -> list[dict]:
    return [json.loads(x) for x in (CACHE / "records.jsonl").read_text().splitlines()]


def check_verified_counts(recs: list[dict]) -> dict:
    """The cache against adapter_args.verified_counts: records, groups and classes per split; returns the manifest's
    adapter stats."""
    vc = E["adapter_args"]["verified_counts"]
    assert dict(Counter(r["split"] for r in recs)) == vc["records"]
    groups = defaultdict(set)
    for r in recs:
        groups[r["split"]].add(r["group"])
    assert {k: len(v) for k, v in groups.items()} == vc["groups"]
    assert not set.intersection(*groups.values()) if len(groups) > 1 else True   # a group sits on one side only
    for lab in E["labels"]:
        assert dict(Counter(r["split"] for r in recs if r["labels"] == [lab["native"]])) == vc[lab["native"]]
    assert {r["official_split"] for r in recs} == {"train"} and all(len(r["labels"]) == 1 for r in recs)
    return json.loads((CACHE / "manifest.json").read_text())["adapter_stats"]


@pytest.mark.skipif(not (CACHE / "records.jsonl").is_file(), reason="HYGD cache not built")
def test_real_cache_matches_verified_counts():
    recs = cached_records()
    stats = check_verified_counts(recs)
    assert stats["drop:identical_copy"] == 10 and stats["holdout_groups"] == 283 and stats["holdout_groups_merged"] == 3
    names = {r["relpath"].split("/")[-1] for r in recs}
    assert len(names) == 737 and not names & {g[1] for g in E["adapter_args"]["identical_groups"]}
    merged = {r["group"] for r in recs if "+" in r["group"]}
    assert merged == {"hygd_patient_65+81+110+180", "hygd_patient_187+197", "hygd_patient_239+257"}
