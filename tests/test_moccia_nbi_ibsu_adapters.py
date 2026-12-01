"""Moccia laryngeal tissue patches (moccia_nbi) and NBI-InfFrames + IBSU-1432 (nbi_inframes_ibsu), both on the generic
imagefolder adapter: the member-review rules on real member names, labels from the leaf folder, groups (the fold for the
patches; the video or recording for the frames), every record on the train side (holdout_frac 0), FRAMES/ never read and
the IBSU README never a record, on synthetic releases with the registry entries' own adapter_args. Real-data tests (skipped
without the caches) check the counts against adapter_args.verified_counts and that no record carries a test split."""
import copy
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import compact_root, iter_dataset
from data_engine.download import _excluded, _extract_cfg
from data_engine.registry.ledger import DATASETS, assert_dataset_approved, load_ledger, terms_hash

MOCCIA = yaml.safe_load((DATASETS / "moccia_nbi.yaml").read_text())
IBSU = yaml.safe_load((DATASETS / "nbi_inframes_ibsu.yaml").read_text())
RNG = np.random.default_rng(0)


def _img(path: Path, size=(12, 10)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(RNG.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)).save(path)


# ---- member review (fetch_config <group>.extract) ------------------------------------------------------------------------
def test_member_rules_on_real_names():
    cfg = _extract_cfg("moccia_nbi")
    assert cfg["manual_reviewed"] is True
    for n in ("laryngeal dataset/FOLD 3/He/cropped942.png", "laryngeal dataset/FOLD 2/IPCL/cropped815.png",
              "laryngeal dataset/FOLD 1/Hbv/cropped111.png", "laryngeal dataset/FOLD 1/Le/cropped221.png"):
        assert not _excluded(n, cfg["exclude"]), n
    cfg = _extract_cfg("nbi_inframes_ibsu")
    assert cfg["manual_reviewed"] is True
    for n in ("IBSU-1432/README_IBSU-1432.txt", "IBSU-1432/U/Rec1_hd_video_2022_03_14T12_45_36_447_01070.jpg",
              "IBSU-1432/U/video13_00249.jpg", "FRAMES/Fold1/B/mvideo20_01030.jpg"):
        assert not _excluded(n, cfg["exclude"]), n
    for n in ("__MACOSX/._IBSU-1432", "IBSU-1432/.DS_Store", "__MACOSX/FRAMES/._.DS_Store", "FRAMES/.DS_Store"):
        assert _excluded(n, cfg["exclude"]), n


# ---- synthetic releases ----------------------------------------------------------------------------------------------------
def test_moccia_patches_labels_folds_and_all_train(tmp_path):
    raw = tmp_path / "moccia_nbi"
    n = 0
    for fold in (1, 2, 3):
        for cls in ("He", "Hbv", "Le", "IPCL"):
            for _ in range(2):
                n += 1
                _img(raw / "laryngeal dataset" / f"FOLD {fold}" / cls / f"cropped{n}.png", (101, 101))
    st = Counter()
    recs = list(iter_dataset(copy.deepcopy(MOCCIA), raw, tmp_path / "work", st, source="raw"))
    assert len(recs) == 24 and st["records"] == 24
    assert Counter(r["labels"][0] for r in recs) == Counter({"He": 6, "Hbv": 6, "Le": 6, "IPCL": 6})
    assert {r["group"] for r in recs} == {"FOLD 1", "FOLD 2", "FOLD 3"}
    assert all(r["split"] == "train" and r["official_split"] == "train" for r in recs)
    for r in recs:
        assert r["group"] in r["relpath"] and r["relpath"].split("/")[-2] == r["labels"][0]


def test_ibsu_frames_groups_readme_and_frames_folder(tmp_path):
    raw = tmp_path / "nbi_inframes_ibsu"
    names = {"I": ["mvideo11_00557.jpg", "mvideo11_00558.jpg", "Rec1_hd_video_2022_03_04T11_42_15_197_00949.jpg"],
             "B": ["video13_00249.jpg", "Rec1_hd_video_2022_03_04T11_42_15_197_01443.jpg"],
             "S": ["video-00002_00333.jpg", "video-00002_00344.jpg"],
             "U": ["Rec1_hd_video_2022_03_07T07_28_55_265_00345.jpg"]}
    for cls, files in names.items():
        for f in files:
            _img(raw / "IBSU-1432" / cls / f)
    (raw / "IBSU-1432" / "README_IBSU-1432.txt").write_text("Source: https://doi.org/10.5281/zenodo.7929648\n")
    _img(raw / "FRAMES" / "Fold1" / "I" / "mvideo11_00557.jpg")          # the NBI-InfFrames copy: never read
    st = Counter()
    recs = list(iter_dataset(copy.deepcopy(IBSU), raw, tmp_path / "work", st, source="raw"))
    assert len(recs) == 8 and all(r["relpath"].startswith("IBSU-1432/") for r in recs)
    assert Counter(r["labels"][0] for r in recs) == Counter({"I": 3, "B": 2, "S": 2, "U": 1})
    groups = {r["relpath"].rsplit("/", 1)[-1]: r["group"] for r in recs}
    assert groups["mvideo11_00557.jpg"] == groups["mvideo11_00558.jpg"] == "mvideo11"
    assert groups["video13_00249.jpg"] == "video13" and groups["video-00002_00333.jpg"] == "video-00002"
    assert groups["Rec1_hd_video_2022_03_04T11_42_15_197_00949.jpg"] == "Rec1_hd_video_2022_03_04T11_42_15_197"
    assert groups["Rec1_hd_video_2022_03_07T07_28_55_265_00345.jpg"] == "Rec1_hd_video_2022_03_07T07_28_55_265"
    assert all(r["split"] == "train" and r["official_split"] == "train" for r in recs)


# ---- registry entries and ledger rows ------------------------------------------------------------------------------------
@pytest.mark.parametrize("entry", [MOCCIA, IBSU], ids=lambda e: e["id"])
def test_registry_entry_and_ledger_row(entry):
    a = entry["adapter_args"]
    assert entry["adapter"] == "imagefolder" and a["label_level"] == -1 and a["holdout_frac"] == 0
    natives = {lab["native"] for lab in entry["labels"]}
    assert set(a["verified_counts"]) - {"records", "groups"} == natives
    row = load_ledger()[entry["id"]]
    assert row["terms_hash"] == terms_hash(entry) and row["status"] in ("pending", "approved")
    if row["status"] == "approved":                      # a person's stamp (tools/stamp_ledger_rows.py)
        assert_dataset_approved(entry["id"])
    else:                                                # awaiting it: no approval column is filled
        assert not row["approved_by"] and not row["approved_date"]


# ---- real data -------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("entry", [MOCCIA, IBSU], ids=lambda e: e["id"])
def test_real_cache_counts(entry):
    path = compact_root() / entry["id"] / "records.jsonl"
    if not path.exists():
        pytest.skip("no compact cache")
    recs = [json.loads(x) for x in path.read_text().splitlines()]
    vc = entry["adapter_args"]["verified_counts"]
    assert len(recs) == vc["records"]["train"] and vc["records"]["holdout"] == 0
    assert len({r["group"] for r in recs}) == vc["groups"]["train"]
    assert all(r["split"] == "train" and r["official_split"] == "train" for r in recs)
    got = Counter(r["labels"][0] for r in recs)
    assert got == Counter({k: v["train"] for k, v in vc.items() if k not in ("records", "groups")})
