"""BraTS-PEDs 2023 (brats_ped_subregion): registry entry, ledger row, member rules (on the 495 member names that the committed
case list of the zip's central directory gives) and the adapter on synthetic NIfTI cases: brats2021's slice worker with this
release's sequence suffixes and label values (1 NC, 2 ED, 3 ET), subject groups and sides, and the guards (validation
material, case folders and files, time points, geometry, the committed case list), the build's duplicate rules (a
byte-identical copy skipped only when declared; one patient under two IDs in one group on the train side). On the build host:
the extracted release (until the raw release) and the compact cache against adapter_args.verified_counts (numbers only; tier
B: no image is viewed)."""
import copy
import json
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, compact_config_hash, compact_root, iter_dataset, raw_available
from data_engine.adapters.custom import brats_ped as m
from data_engine.download import _excluded, _extract_cfg, _wanted, download_dataset, raw_dir
from data_engine.registry.ledger import DATASETS, load_ledger, terms_hash
from data_engine.registry.validate import validate_entry
from package.model_card import split_phrase

ENTRY = yaml.safe_load((DATASETS / "brats_ped_subregion.yaml").read_text())
CASES = json.loads((m.LIST_DIR / "brats_ped_cases.json").read_text())


# ---- registry, ledger, fetch_config --------------------------------------------------------------------------------------
def test_registry_entry():
    assert validate_entry(ENTRY, "brats_ped_subregion") == []
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "brats_ped"
    assert ENTRY["mmbu_source_risk"] == "nc_hidden_only"
    sp = ENTRY["split"]
    assert sp["use"] == ["train"] and sp["group_key"] == "subject_id" and {"train", "val", "test"} <= set(sp["official"])
    assert "Never fetched" in sp["official"]["val"] and "never released" in sp["official"]["test"]
    assert split_phrase(ENTRY) == "official training split; holdout by subject"
    lic = ENTRY["license"]
    assert lic["tier"] == "B" and lic["terms"].startswith("CC BY-NC") and lic["commercial_ok"] is False
    assert lic["url"] == "https://creativecommons.org/licenses/by-nc/4.0/" and lic["permission"] is None
    assert "BY-SA" not in lic["evidence"] + lic["terms"] + lic["attribution"]
    assert "syn51156910" in lic["attribution"] and "2305.17033" in lic["attribution"]
    flat = " ".join(lic["needs_human"].split())
    assert lic["needs_human"].startswith("(0) STAMPED by the user on 2026-12-03") and "'brats_ped_subregion - " in flat
    assert "docs/ledger_decisions/2026-12-03k.json" in flat
    (ref,) = ENTRY["source"]["download"]
    assert (ref["method"], ref["ref"], ref["filename"], ref["bytes"], ref["md5"], ref["sha256"]) == (
        "synapse", "syn51615054", "ASNR-MICCAI-BraTS2023-PED-Challenge-TrainingData.zip", 2007935213,
        "ba476f92ebf3517a52d9b501c8e2f195", "06e4a986492195bf57638277ccc052604e7db07ca5b6e69cbc55ff41265e75e4")
    assert len(ENTRY["source"]["download"]) == 1                            # the training zip only; never the validation zip
    assert [lab["native"] for lab in ENTRY["labels"]] == ["NC", "ED", "ET"]
    a = ENTRY["adapter_args"]
    assert a["mask_values"] == {1: "NC", 2: "ED", 3: "ET"} and a["label_map_values"] == [1, 2, 3]
    assert a["sequences"] == ["t2f", "t1n", "t1c", "t2w"] and a["expected_cases"] == 99 and a["holdout_frac"] == 0.08
    assert a["expected_shape"] == [240, 240, 155] and a["expected_zooms"] == [1.0, 1.0, 1.0]
    assert a["case_list"] == "brats_ped_cases.json" and a["workers"] <= 6
    # build of 2026-12-03/04: one byte-identical copy, one patient under two IDs (split.notes has the evidence)
    assert a["identical_cases"] == {"BraTS-PED-00137-000": "BraTS-PED-00121-000"}
    assert a["same_patient"] == [["BraTS-PED-00057-000", "BraTS-PED-00143-000"]]
    assert a["status"].startswith("BUILT 2026-12-04") and a["cross_entry_check"].startswith("done 2026-12-04")
    assert "training_hold" not in ENTRY and "00137" in sp["notes"] and "00143" in sp["notes"]


def test_committed_case_list_is_the_central_directory():
    assert len(CASES["cases"]) == 99 == len(set(CASES["cases"])) and CASES["cases"] == sorted(CASES["cases"])
    assert all(m.CASE.match(c) and c.endswith("-000") for c in CASES["cases"])
    assert CASES["cases"][0] == "BraTS-PED-00002-000" and CASES["cases"][-1] == "BraTS-PED-00171-000"
    assert CASES["central_directory"] == {"entries": 595, "bytes": 97535,
                                          "sha256": "6f5f76f659e0020d8433964ae4a84cf104194f678751f52bd79264015a0bbc73"}
    assert CASES["members"] == {"files": 495, "dirs": 100, "uncompressed_bytes": 2054401199}


def test_ledger_row_pending_or_human_stamped():
    row = load_ledger()["brats_ped_subregion"]
    assert row["terms_hash"] == terms_hash(ENTRY) and row["tier"] == "B" and row["status"] in ("pending", "approved")
    assert bool(row["approved_by"]) == bool(row["approved_date"]) == (row["status"] == "approved")


def test_server_never_fetches_it(tmp_path):
    log = download_dataset("brats_ped_subregion", raw_root=tmp_path, dry_run=True)
    assert not log.get("files") and log["human_actions"] and not any(tmp_path.rglob("*.zip"))


def test_member_rules_keep_every_training_member_and_stop_validation_material():
    cfg = _extract_cfg("brats_ped")
    assert cfg["manual_reviewed"] is True and not cfg.get("include_from")
    names = [f"{m.ROOT}/{c}/{c}-{s}.nii.gz" for c in CASES["cases"] for s in ("t1c", "t1n", "t2f", "t2w", "seg")]
    assert len(names) == 495 and all(_wanted(n, False, cfg["exclude"], None) for n in names)
    assert _wanted(f"{m.ROOT}/", True, cfg["exclude"], None)
    for bad in ("ASNR-MICCAI-BraTS2023-PED-Challenge-ValidationData.zip",
                "ASNR-MICCAI-BraTS2023-PED-Challenge-ValidationData/BraTS-PED-00030-000/BraTS-PED-00030-000-t1c.nii.gz",
                "x/validation/y.nii.gz", "x/Test/y.nii.gz", "__MACOSX/._x", f"{m.ROOT}/.DS_Store"):
        assert _excluded(bad, cfg["exclude"]), bad


# ---- synthetic release -----------------------------------------------------------------------------------------------------
SHAPE = (20, 20, 8)
SUFFIXES = ("t1c", "t1n", "t2f", "t2w")


def make_case(root: Path, case: str, extra_value: int | None = None, shape=SHAPE, skip=(), extra_file=False) -> None:
    d = root / case
    d.mkdir(parents=True)
    aff = np.diag([-1.0, -1.0, 1.0, 1.0])
    lab = np.zeros(shape, np.uint8)
    lab[5:15, 5:15, 2:6] = 2                    # ED around
    lab[7:13, 7:13, 2:6] = 1                    # NC inside
    lab[9:11, 9:11, 2:6] = 3                    # ET in the middle
    if extra_value is not None:
        lab[1, 1, 3] = extra_value
    nib.save(nib.Nifti1Image(lab, aff), d / f"{case}-seg.nii.gz")
    rng = np.random.default_rng(int(case.split("-")[2]))      # distinct images per case (the build hashes every file)
    for s in SUFFIXES:
        if s in skip:
            continue
        img = rng.normal(600, 60, shape).astype(np.int16)
        img[:2] = 0                              # background
        nib.save(nib.Nifti1Image(img, aff), d / f"{case}-{s}.nii.gz")
    if extra_file:
        (d / f"{case}-t1c_old.nii.gz").write_bytes(b"x")


def make_raw(tmp: Path, cases=("BraTS-PED-00002-000", "BraTS-PED-00003-000", "BraTS-PED-00007-000"), **kw) -> Path:
    raw = tmp / "raw"
    root = raw / m.ROOT
    for c in cases:
        make_case(root, c, **(kw if c == cases[0] else {}))
    (raw / "_downloads").mkdir()
    (raw / "download_log.jsonl").write_text("{}\n")
    return raw


def entry(**args) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({"expected_cases": 3, "case_list": None, "expected_shape": list(SHAPE),
                              "expected_zooms": [1.0, 1.0, 1.0], "min_area": 4, "max_slices": 2, "box_min_area": 2,
                              "speck_area": 2, "workers": 1, "identical_cases": {}, "same_patient": [], **args})
    return e


def run(raw: Path, **args):
    stats = Counter()
    return list(iter_dataset(entry(**args), raw, raw.parent / "work", stats, source="raw")), stats


def test_records_sequences_masks_groups(tmp_path):
    raw = make_raw(tmp_path)
    recs, st = run(raw)
    assert len(recs) == 3 * 2 * 4 and st["cases"] == 3
    assert Counter(r["sequence"] for r in recs) == {"T2-FLAIR": 6, "T1": 6, "T1Gd": 6, "T2": 6}
    assert {r["group"] for r in recs} == {"BraTS-PED-00002", "BraTS-PED-00003", "BraTS-PED-00007"}
    assert all(len({x["split"] for x in recs if x["group"] == g}) == 1 for g in {r["group"] for r in recs})
    for r in recs:
        assert r["official_split"] == "train" and r["case"] == f"{r['group']}-000"
        assert set(r["mask_labels"]) <= {"NC", "ED", "ET"} and r["mask_values"]
        assert set(r["mask_values"].values()) == set(r["mask_labels"]) and r["box_labels"]
        lm = np.asarray(Image.open(r["mask"]))
        assert {int(v) for v in np.unique(lm)} - {0} == {int(k) for k in r["mask_values"]}
        assert r["relpath"].startswith(f"{m.ROOT}/{r['case']}/{r['case']}-") and "#axial" in r["relpath"]
    full = [r for r in recs if r["mask_labels"] == ["ED", "ET", "NC"]]
    assert full and all(r["detection_ok"] for r in full)


def test_holdout_side_is_the_subject_hash_under_the_download_group(tmp_path):
    from data_engine.adapters.core import Context
    raw = make_raw(tmp_path)
    recs, _ = run(raw)
    ctx = Context(entry(), raw, tmp_path / "w", {"holdout_frac": 0.08})
    assert all(r["split"] == ctx.assign(r["group"]) for r in recs)


def test_unlisted_label_values_skip_the_case(tmp_path):
    raw = make_raw(tmp_path, extra_value=4)
    recs, st = run(raw)
    assert st["skip:unlisted_mask_values"] == 1 and {r["case"] for r in recs} == {"BraTS-PED-00003-000",
                                                                                  "BraTS-PED-00007-000"}


@pytest.mark.parametrize("problem", ["validation_dir", "validation_zip", "extra_file", "missing_file", "timepoint",
                                     "geometry", "count", "rootfile", "not_a_case"])
def test_layout_drift_raises(tmp_path, problem):
    over, kw, cases = {}, {}, ("BraTS-PED-00002-000", "BraTS-PED-00003-000", "BraTS-PED-00007-000")
    if problem == "extra_file":
        kw = {"extra_file": True}
    elif problem == "missing_file":
        kw = {"skip": ("t2w",)}
    elif problem == "timepoint":
        cases = ("BraTS-PED-00002-000", "BraTS-PED-00003-001", "BraTS-PED-00007-000")
    elif problem == "geometry":
        over = {"expected_shape": [240, 240, 155]}
    elif problem == "count":
        over = {"expected_cases": 4}
    raw = make_raw(tmp_path, cases=cases, **kw)
    if problem == "validation_dir":
        (raw / "ASNR-MICCAI-BraTS2023-PED-Challenge-ValidationData").mkdir()
    elif problem == "validation_zip":
        (raw / "_downloads" / "ASNR-MICCAI-BraTS2023-PED-Challenge-ValidationData.zip").write_bytes(b"PK")
    elif problem == "rootfile":
        (raw / "notes.txt").write_text("x")
    elif problem == "not_a_case":
        (raw / m.ROOT / "BraTS-GLI-00001-000").mkdir()
    with pytest.raises(AdapterError):
        run(raw, **over)


def test_committed_case_list_is_enforced(tmp_path, monkeypatch):
    raw = make_raw(tmp_path)
    (tmp_path / "lists").mkdir()
    (tmp_path / "lists" / "cases.json").write_text(json.dumps({"cases": ["BraTS-PED-00002-000", "BraTS-PED-00003-000",
                                                                         "BraTS-PED-00008-000"]}))
    monkeypatch.setattr(m, "LIST_DIR", tmp_path / "lists")
    with pytest.raises(AdapterError, match="differ"):
        run(raw, case_list="cases.json")
    (tmp_path / "lists" / "cases.json").write_text(json.dumps({"cases": ["BraTS-PED-00002-000", "BraTS-PED-00003-000",
                                                                         "BraTS-PED-00007-000"]}))
    assert len(run(raw, case_list="cases.json")[0]) == 24


def copy_case(raw: Path, src: str, dst: str) -> None:
    """dst as a byte-identical copy of src (the release's BraTS-PED-00137-000 / 00121-000 pair)."""
    (raw / m.ROOT / dst).mkdir()
    for p in (raw / m.ROOT / src).iterdir():
        (raw / m.ROOT / dst / p.name.replace(src, dst)).write_bytes(p.read_bytes())


def test_identical_copy_is_skipped_only_when_declared(tmp_path):
    cases = ("BraTS-PED-00002-000", "BraTS-PED-00003-000")
    raw = make_raw(tmp_path, cases=cases)
    copy_case(raw, "BraTS-PED-00003-000", "BraTS-PED-00007-000")
    with pytest.raises(AdapterError, match="identical cases"):                    # an undeclared copy stops the run
        run(raw)
    recs, st = run(raw, identical_cases={"BraTS-PED-00007-000": "BraTS-PED-00003-000"})
    assert st["skip:identical_copy"] == 1 and {r["case"] for r in recs} == set(cases) and len(recs) == 16
    with pytest.raises(AdapterError, match="identical cases"):                    # the kept case is the lowest ID
        run(raw, identical_cases={"BraTS-PED-00003-000": "BraTS-PED-00007-000"})
    with pytest.raises(AdapterError, match="identical cases"):                    # a declared pair must be identical
        run(raw, identical_cases={"BraTS-PED-00007-000": "BraTS-PED-00003-000",
                                  "BraTS-PED-00003-000": "BraTS-PED-00002-000"})
    f = raw / m.ROOT / "BraTS-PED-00007-000" / "BraTS-PED-00007-000-t2w.nii.gz"
    f.write_bytes(f.read_bytes()[:-8] + b"\x00" * 8)                               # no longer a byte copy
    with pytest.raises(AdapterError, match="identical cases"):
        run(raw, identical_cases={"BraTS-PED-00007-000": "BraTS-PED-00003-000"})


def test_same_patient_cases_share_one_group_and_train(tmp_path):
    raw = make_raw(tmp_path)
    link = [["BraTS-PED-00007-000", "BraTS-PED-00003-000"]]
    recs, st = run(raw, same_patient=link, holdout_frac=1.0)                       # everything else is held out
    assert st["same_patient_cases"] == 2
    linked = [r for r in recs if r["case"] in ("BraTS-PED-00003-000", "BraTS-PED-00007-000")]
    assert len(linked) == 16 and {r["group"] for r in linked} == {"BraTS-PED-00003"} and {r["split"] for r in linked} == {"train"}
    assert {r["split"] for r in recs if r["case"] == "BraTS-PED-00002-000"} == {"holdout"}


@pytest.mark.parametrize("link", [[["BraTS-PED-00003-000"]], [["BraTS-PED-00003-000", "BraTS-PED-00009-000"]],
                                  [["BraTS-PED-00002-000", "BraTS-PED-00003-000"], ["BraTS-PED-00003-000",
                                                                                    "BraTS-PED-00007-000"]]])
def test_same_patient_sets_must_name_distinct_release_cases(tmp_path, link):
    raw = make_raw(tmp_path)
    with pytest.raises(AdapterError, match="same_patient"):
        run(raw, same_patient=link)


def test_a_skipped_copy_cannot_be_linked(tmp_path):
    raw = make_raw(tmp_path, cases=("BraTS-PED-00002-000", "BraTS-PED-00003-000"))
    copy_case(raw, "BraTS-PED-00003-000", "BraTS-PED-00007-000")
    with pytest.raises(AdapterError, match="same_patient"):
        run(raw, identical_cases={"BraTS-PED-00007-000": "BraTS-PED-00003-000"},
            same_patient=[["BraTS-PED-00002-000", "BraTS-PED-00007-000"]])


def test_no_usable_split_reads_nothing(tmp_path, monkeypatch):
    raw = make_raw(tmp_path)
    e = entry()
    e["split"]["use"] = ["val"]
    monkeypatch.setattr(m, "discover", lambda *a, **k: pytest.fail("the release was read"))
    assert list(iter_dataset(e, raw, tmp_path / "work", Counter(), source="raw")) == []


REAL = raw_dir(ENTRY)


@pytest.mark.skipif(not raw_available(REAL) or not (REAL / m.ROOT).is_dir(), reason="BraTS-PEDs raw not on disk")
def test_real_layout():
    a = ENTRY["adapter_args"]
    root = m.check_layout(REAL, a["root"], a["never_open"])
    cases = m.discover(root)
    assert sorted(cases) == CASES["cases"]
    for case in list(cases)[:5]:
        m.check_geometry(case, cases[case]["seg"], a["expected_shape"], a["expected_zooms"])


# ---- the compact cache of the build (numbers only; tier B: no image is viewed) ------------------------------------------
CACHE = compact_root() / "brats_ped_subregion"


@pytest.mark.skipif(not (CACHE / "records.jsonl").is_file(), reason="brats_ped_subregion cache not built")
def test_real_cache_matches_verified_counts():
    vc = ENTRY["adapter_args"]["verified_counts"]
    recs = [json.loads(x) for x in (CACHE / "records.jsonl").read_text().splitlines()]
    man = json.loads((CACHE / "manifest.json").read_text())
    assert man["config_hash"] == compact_config_hash(ENTRY) and man["n_errors"] == 0 and man["verified"]["ok"] is True
    assert dict(Counter(r["split"] for r in recs)) == vc["records"]
    groups = {s: {r["group"] for r in recs if r["split"] == s} for s in vc["records"]}
    cases = {s: {r["case"] for r in recs if r["split"] == s} for s in vc["records"]}
    assert {s: len(g) for s, g in groups.items()} == vc["groups"] and not groups["train"] & groups["holdout"]
    assert {s: len(c) for s, c in cases.items()} == vc["cases"] and sorted(cases["holdout"]) == vc["holdout_cases"]
    for lab in ("NC", "ED", "ET"):
        assert dict(Counter(r["split"] for r in recs if lab in r["mask_labels"])) == vc[lab]
    assert dict(Counter(r["sequence"] for r in recs)) == vc["sequences"]
    assert {s: sum(len(r["boxes"]) for r in recs if r["split"] == s) for s in vc["records"]} == vc["boxes"]
    assert "BraTS-PED-00137-000" not in cases["train"] | cases["holdout"]          # the byte-identical copy of 00121
    linked = [r for r in recs if r["case"] in ("BraTS-PED-00057-000", "BraTS-PED-00143-000")]
    assert {r["group"] for r in linked} == {"BraTS-PED-00057"} and {r["split"] for r in linked} == {"train"}
    assert len({r["case"] for r in linked}) == 2 and {r["official_split"] for r in recs} == {"train"}
