"""ATLAS 2023 liver MRI (atlas2023_liver_tumor): registry entry (tier B, nc_hidden_only), ledger row, the manual-drop
member rules (the test set and its patient file never extracted; the organisers' metric code never extracted), the
custom adapter (data_engine/adapters/custom/atlas2023.py: generic nifti_seg slices with the msd_task03_liver speck and
one-liver-box rules) on a synthetic release laid out like the real one, and, while the raw files or the compact cache
are on disk, the intake facts and the cache against adapter_args.verified_counts (numbers and metadata only: no image is
viewed)."""
import copy
import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, compact_config_hash, compact_root, iter_dataset
from data_engine.download import _excluded, _extract_cfg, download_dataset
from data_engine.registry.ledger import DATASETS, load_ledger, terms_hash
from data_engine.registry.validate import validate_entry
from package.model_card import split_phrase

EID = "atlas2023_liver_tumor"
ENTRY = yaml.safe_load((DATASETS / f"{EID}.yaml").read_text())
REAL = Path("/home/prachh/work/mmbu/raw/atlas2023")
TOP = "atlas-train-dataset-1.0.1"
CACHE = compact_root() / EID
NATIVES = ("liver", "tumor")


def test_registry_entry():
    assert validate_entry(ENTRY, EID) == []
    lic = ENTRY["license"]
    assert lic["tier"] == "B" and lic["terms"].startswith("CC BY-NC-SA 4.0") and lic["commercial_ok"] is False
    assert ENTRY["mmbu_source_risk"] == "nc_hidden_only" and lic["permission"] is None
    assert lic["needs_human"].startswith("(0) LEDGER STAMP PENDING") and f"'{EID} - " in lic["needs_human"]
    (ref,) = ENTRY["source"]["download"]
    assert ref["method"] == "manual" and "atlas-challenge.u-bourgogne.fr" in ref["ref"]
    assert [lab["native"] for lab in ENTRY["labels"]] == ["liver", "tumor"]
    a = ENTRY["adapter_args"]
    assert ENTRY["adapter"] == "custom" and "module" not in a          # data_engine.adapters.custom.atlas2023
    assert a["mask_values"] == {1: "liver", 2: "tumor"} and a["images"] == f"{TOP}/train/imagesTr/im*.nii.gz"
    assert a["single_box_classes"] == ["liver"] and a["speck_area"] == 16 and "holdout_frac" not in a
    assert ENTRY["split"]["use"] == ["train"] and "test" not in ENTRY["split"]["use"]
    assert split_phrase(ENTRY) == "official training split; holdout by patient"


def test_ledger_row_pending_or_human_stamped():
    row = load_ledger()[EID]
    assert row["terms_hash"] == terms_hash(ENTRY) and row["tier"] == "B" and row["status"] in ("pending", "approved")
    assert bool(row["approved_by"]) == bool(row["approved_date"]) == (row["status"] == "approved")


def test_server_never_fetches_it(tmp_path):
    log = download_dataset(EID, raw_root=tmp_path, dry_run=True)
    assert not log.get("files") and not any(tmp_path.rglob("*.zip"))


def test_member_rules():
    cfg = _extract_cfg("atlas2023")
    assert cfg["manual_reviewed"] is True                         # member review of 2026-12-13
    for name in ("atlas-test-dataset/imagesTs/im60.nii.gz", "x/labelsTs/lb60.nii.gz", "patient_info_test.json",
                 "ATLAS_test.zip", "__MACOSX/a", "a/.DS_Store", f"{TOP}/metric_calculation/metrics.py",
                 f"{TOP}/metric_calculation/evaluator.py", f"{TOP}/metric_calculation/README.md",
                 f"{TOP}/metric_calculation/"):
        assert _excluded(name, cfg["exclude"]), name
    for name in (f"{TOP}/train/imagesTr/im0.nii.gz", f"{TOP}/train/labelsTr/lb59.nii.gz",
                 f"{TOP}/train/patient_info_train.json", f"{TOP}/train/dataset.json", f"{TOP}/README.md",
                 f"{TOP}/CHANGELOG"):
        assert not _excluded(name, cfg["exclude"]), name


def _volume(path: Path, data: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(data, np.diag([0.8, 0.8, 3.0, 1.0])), str(path))


def test_adapter_on_a_synthetic_release(tmp_path):
    raw = tmp_path / "raw"
    img = np.random.default_rng(0).normal(100, 20, (48, 40, 6)).astype(np.float32)
    lab = np.zeros((48, 40, 6), dtype=np.uint8)
    lab[5:30, 5:30, 1:5] = 1                                       # liver on slices 1-4 (625 px each)
    lab[10:18, 10:18, 2:4] = 2                                     # a 64-px tumour inside it on slices 2-3
    lab[40:43, 35:38, 1] = 1                                       # slice 1: an isolated 9-px liver speck -> erased
    lab[35:45, 30:40, 3] = 1                                       # slice 3: a second liver piece (100 px, 15 %)
    lab[20:22, 20:22, 4] = 2                                       # slice 4: a 4-px tumour speck inside liver -> liver
    _volume(raw / f"{TOP}/train/imagesTr/im0.nii.gz", img)
    _volume(raw / f"{TOP}/train/labelsTr/lb0.nii.gz", lab)
    for stray in ("atlas-test-dataset/test/imagesTs/im60.nii.gz", "atlas-test-dataset/test/imagesTr/im61.nii.gz",
                  f"{TOP}/test/imagesTr/im62.nii.gz"):                 # never globbed, so never opened (not NIfTI)
        (raw / stray).parent.mkdir(parents=True, exist_ok=True)
        (raw / stray).write_bytes(b"not a volume")
    stats = Counter()
    recs = list(iter_dataset(copy.deepcopy(ENTRY), raw, tmp_path / "w", stats, source="raw"))
    assert len(recs) == 4 and not stats["invalid_records"] and not any(k.startswith("skipped_split") for k in stats)
    by_slice = {int(r["relpath"].rsplit("axial", 1)[1]): r for r in recs}
    assert sorted(by_slice) == [1, 2, 3, 4]
    assert {i: tuple(r["mask_labels"]) for i, r in by_slice.items()} == \
        {1: ("liver",), 2: ("liver", "tumor"), 3: ("liver", "tumor"), 4: ("liver",)}
    assert {i: r["box_labels"] for i, r in by_slice.items()} == \
        {1: ["liver"], 2: ["liver", "tumor"], 3: ["tumor"], 4: ["liver"]}
    assert stats["specks_absorbed"] == 2 and stats["label_dropped_as_speck:tumor"] == 1
    assert stats["slices_without_box:liver:not_one_component"] == 1
    m1 = np.asarray(Image.open(by_slice[1]["mask"]))
    m4 = np.asarray(Image.open(by_slice[4]["mask"]))
    assert int((m1 == 1).sum()) == 625 and int((m4 == 2).sum()) == 0 and int((m4 == 1).sum()) == 625
    assert {r["official_split"] for r in recs} == {"train"} and len({r["group"] for r in recs}) == 1
    assert all(r["size"] == [48, 40] and r["count"] is None for r in recs)
    assert (raw / "_derived" / "slices").is_dir()                  # slices go below the raw group dir


def test_adapter_refuses_subject_groups(tmp_path):
    e = copy.deepcopy(ENTRY)
    e["adapter_args"]["subject_groups"] = [["im0", "im1"]]
    with pytest.raises(AdapterError):
        list(iter_dataset(e, tmp_path, tmp_path / "w", Counter(), source="raw"))


# ---- the real release (numbers and metadata only) --------------------------------------------------------------------
needs_raw = pytest.mark.skipif(not (REAL / TOP / "train" / "imagesTr").is_dir(), reason="ATLAS 2023 raw not on disk")


@needs_raw
def test_real_intake_facts():
    """What the intake of 2026-12-13 found (fetch_config atlas2023 MEMBER REVIEW, registry adapter_args.status)."""
    tr = REAL / TOP / "train"
    ds = json.loads((tr / "dataset.json").read_text())
    assert ds["labels"] == {"0": "background", "1": "liver", "2": "tumour"}
    assert ds["numTraining"] == 60 and ds["numTest"] == 0 and ds["licence"] == "CC BY-NC-SA 4.0"
    assert ds["training"] == [{"image": f"imagesTr/im{n}.nii.gz", "label": f"labelsTr/lb{n}.nii.gz"} for n in range(60)]
    assert sorted(p.name for p in (tr / "imagesTr").iterdir()) == sorted(f"im{n}.nii.gz" for n in range(60))
    assert sorted(p.name for p in (tr / "labelsTr").iterdir()) == sorted(f"lb{n}.nii.gz" for n in range(60))
    assert sorted(p.name for p in (REAL / TOP).iterdir()) == ["CHANGELOG", "README.md", "train"]   # no test set, no code
    assert sorted(p.name for p in tr.iterdir()) == ["dataset.json", "imagesTr", "labelsTr", "patient_info_train.json"]
    info = json.loads((tr / "patient_info_train.json").read_text())
    assert sorted(info, key=int) == [str(n) for n in range(60)]
    assert Counter(v["contrast_phase"] for v in info.values()) == \
        {"arterial": 33, "portal": 10, "delayed": 8, "unkown": 7, "no contrast agent": 2}
    assert sorted(int(k) for k, v in info.items() if v["contrast_phase"] == "no contrast agent") == [29, 52]
    assert max(int(v["date"]) for v in info.values()) == 2020 and min(int(v["date"]) for v in info.values()) == 2012
    for n in (0, 29, 51):                                          # header pairing (all 60: scratch intake_numeric.json)
        im, lb = nib.load(str(tr / f"imagesTr/im{n}.nii.gz")), nib.load(str(tr / f"labelsTr/lb{n}.nii.gz"))
        assert im.shape == lb.shape and np.allclose(im.affine, lb.affine) and nib.aff2axcodes(im.affine) == ("L", "P", "S")


@needs_raw
def test_real_volumes_reproduce_the_cache():
    """The adapter on three real volumes (copied into a temporary raw folder, so nothing is written below raw/) gives
    the records the compact cache holds for them."""
    if not (CACHE / "records.jsonl").is_file():
        pytest.skip("atlas2023 cache not built")
    cached = {}
    for line in (CACHE / "records.jsonl").read_text().splitlines():
        r = json.loads(line)
        cached[r["relpath"]] = r
    stats = Counter()
    with tempfile.TemporaryDirectory(dir=compact_root(), prefix=".test_atlas2023_") as tmp:   # on /home, removed after
        raw = Path(tmp) / "raw"
        for n in (0, 29, 51):
            for sub, stem in (("imagesTr", "im"), ("labelsTr", "lb")):
                dst = raw / TOP / "train" / sub / f"{stem}{n}.nii.gz"
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(REAL / TOP / "train" / sub / f"{stem}{n}.nii.gz", dst)
        recs = list(iter_dataset(copy.deepcopy(ENTRY), raw, Path(tmp) / "w", stats, source="raw"))
    assert len(recs) == 36 and not stats["invalid_records"]
    for r in recs:
        c = cached[r["relpath"]]
        for k in ("labels", "mask_labels", "box_labels", "split", "group", "official_split", "size", "count"):
            assert r[k] == c[k], (r["relpath"], k)
        assert np.allclose(np.array(r["boxes"], float).reshape(-1, 4), np.array(c["boxes"], float).reshape(-1, 4))


@pytest.mark.skipif(not (CACHE / "records.jsonl").is_file(), reason="atlas2023 cache not built")
def test_real_cache_matches_verified_counts():
    vc = ENTRY["adapter_args"]["verified_counts"]
    recs = [json.loads(x) for x in (CACHE / "records.jsonl").read_text().splitlines()]
    man = json.loads((CACHE / "manifest.json").read_text())
    assert man["config_hash"] == compact_config_hash(ENTRY) and man["n_errors"] == 0 and man["verified"]["ok"] is True

    def per(pred) -> dict:
        return dict(Counter(r["split"] for r in recs if pred(r)))
    assert per(lambda r: True) == vc["records"]
    groups = {}
    for r in recs:
        groups.setdefault(r["group"], set()).add(r["split"])
    assert len(groups) == 60 and all(len(v) == 1 for v in groups.values())   # every slice of a patient on one side
    assert dict(Counter(next(iter(v)) for v in groups.values())) == vc["groups"]
    assert sorted(g.rsplit("/", 1)[1] for g, v in groups.items() if "holdout" in v) == vc["holdout_volumes"]
    for n in NATIVES:
        assert per(lambda r: n in (r.get("mask_labels") or [])) == vc["mask_rows"][n]
        boxes = Counter()
        for r in recs:
            boxes[r["split"]] += r["box_labels"].count(n)
        assert dict(boxes) == vc["boxes"][n]
    assert per(lambda r: not r["boxes"]) == vc["mask_only"]
    assert {r["official_split"] for r in recs} == {"train"} and all(r["count"] is None for r in recs)
    assert all(r["box_labels"].count("liver") <= 1 for r in recs)
