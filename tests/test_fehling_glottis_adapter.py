"""Fehling et al. 2020 (fehling_glottis): the member-review rules on real member names (training frames and masks kept;
validation, test, network, code, matlab and documentation members stopped), frame selection over the glottal-area range,
sequence groups, closed-glottis and sliver frames, the layout and never-open guards on a synthetic release, and the
registry entry with its ledger row (licence fields: the release README's CC BY-NC-SA 4.0; the row waits for a person's
stamp, or carries a complete one). Real-data tests
(skipped when the extracted training set or the cache is not on disk) check the counts and that no validation or test
member was written."""
import copy
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image, ImageDraw

from data_engine.adapters.core import AdapterError, compact_root, iter_dataset
from data_engine.adapters.custom import fehling_glottis as m
from data_engine.download import _excluded, _extract_cfg, raw_dir
from data_engine.registry.ledger import DATASETS, assert_dataset_approved, load_ledger, terms_hash

ENTRY = yaml.safe_load((DATASETS / "fehling_glottis.yaml").read_text())
REAL = raw_dir(ENTRY)
S = 32                                            # synthetic frame size


# ---- member review (fetch_config fehling_glottis.extract) -----------------------------------------------------------------
def test_member_rules_keep_only_training_frames_and_masks():
    cfg = _extract_cfg("fehling_glottis")
    assert cfg["manual_reviewed"] is True
    for n in ("version_1-1/dataset/train/00001_rgb.png", "version_1-1/dataset/train/10000_mask.png"):
        assert not _excluded(n, cfg["exclude"]), n
    for n in ("version_1-1/dataset/test/00001_rgb.png", "version_1-1/dataset/test/coord/00001.txt",
              "version_1-1/dataset/val/00001_mask.png", "version_1-1/dataset/train/Thumbs.db",
              "version_1-1/U-LSTM_5_CE/model30000/00001_pred.png", "version_1-1/U-LSTM_5_CE/parameters_U-LSTM5CE.out",
              "version_1-1/U-LSTM_5_CE/LSTM_SA_L5/model-30000.index", "version_1-1/code/README_code.txt",
              "version_1-1/code/unet_stable.py", "version_1-1/matlab/own_dice.m", "version_1-1/README.txt",
              "version_1-1/dataset/README_dataset.txt", "version_1-1/dataset/INFO_subjects.xlsx"):
        assert _excluded(n, cfg["exclude"]), n


def test_pick_frames_spreads_over_the_area_range():
    frames = [{"n": n, "areas": {1: a}} for n, a in enumerate([50, 0, 0, 400, 30, 20, 90, 70, 60, 80])]
    got = m.pick_frames(frames, 4, 1)
    assert [f["areas"][1] for f in got] == [0, 30, 70, 400] and got[0]["n"] == 1
    assert len(m.pick_frames(frames, 1, 1)) == 1 and len(m.pick_frames(frames, 20, 1)) == 10


# ---- synthetic release ----------------------------------------------------------------------------------------------------
def _mask(glottis: int, sliver: bool = False) -> Image.Image:
    im = Image.new("L", (S, S), 0)
    d = ImageDraw.Draw(im)
    d.rectangle([4, 4, 13, 27], fill=2)                                     # right vocal fold, image left
    d.rectangle([18, 4, 27, 27], fill=3)                                    # left vocal fold, image right
    if sliver:
        d.point([(15, 10), (15, 11)], fill=1)                               # 2 px of glottis, under min_area
    elif glottis:
        d.rectangle([14, 6, 14 + glottis, 25], fill=1)
    return im


def make_raw(tmp: Path, n_seq: int = 2, per: int = 4) -> Path:
    raw = tmp / "fehling_glottis"
    base = raw / "version_1-1" / "dataset" / "train"
    base.mkdir(parents=True)
    (raw / "_downloads").mkdir()
    rng = np.random.default_rng(0)
    for n in range(1, n_seq * per + 1):
        Image.fromarray(rng.integers(0, 256, (S, S, 3), dtype=np.uint8)).save(base / f"{n:05d}_rgb.png")
        i = (n - 1) % per
        _mask(glottis=i, sliver=(n == per + 2)).save(base / f"{n:05d}_mask.png")   # frame 1 of each sequence: closed
    return raw


def _entry(**over) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({"expected_frames": 8, "frames_per_sequence": 4, "size": [S, S], "min_area": 4,
                              "max_per_sequence": 2, "workers": 2, **over})
    return e


def test_synthetic_records_groups_and_masks(tmp_path, monkeypatch):
    monkeypatch.setenv("MMBU_COMPACT_ROOT", str(tmp_path / "compact"))
    raw = make_raw(tmp_path)
    st = Counter()
    recs = list(iter_dataset(_entry(), raw, tmp_path / "work", st, source="raw"))
    assert len(recs) == 4 and st["skip:glottis_below_min_area"] == 1 and st["frames_glottis_closed"] == 2
    assert {r["group"] for r in recs} == {"seq001", "seq002"}
    for r in recs:
        assert r["official_split"] == "train" and r["size"] == [S, S]
        assert set(r["mask_values"].values()) == set(r["mask_labels"]) == set(r["labels"])
        assert {"right vocal fold", "left vocal fold"} <= set(r["labels"])
        assert len(r["boxes"]) == len(r["box_labels"]) == r["count"]
        right = r["boxes"][r["box_labels"].index("right vocal fold")]
        left = r["boxes"][r["box_labels"].index("left vocal fold")]
        assert right[0] < left[0]                                            # right fold on the image left
    closed = [r for r in recs if r["glottal_area_px"] == 0]
    assert closed and all("glottis" not in r["labels"] and "1" not in r["mask_values"] for r in closed)
    assert all(r["frame"] != 6 for r in recs)                                # the sliver frame is never kept
    assert sorted(r["frame"] for r in recs) == [1, 4, 5, 8]                  # closed and widest frame of each sequence


@pytest.mark.parametrize("where", ["version_1-1/dataset/test", "version_1-1/dataset/val", "_downloads/version_1-1/code"])
def test_never_open_and_layout_guards(tmp_path, where):
    raw = make_raw(tmp_path)
    (raw / where).mkdir(parents=True)
    with pytest.raises(AdapterError):
        list(iter_dataset(_entry(never_open=["version_1-1/dataset/test", "version_1-1/dataset/val",
                                             "version_1-1/code"]), raw, tmp_path / "work", source="raw"))


def test_extra_file_wrong_value_and_size_raise(tmp_path):
    raw = make_raw(tmp_path)
    base = raw / "version_1-1" / "dataset" / "train"
    (base / "Thumbs.db").write_bytes(b"x")
    with pytest.raises(AdapterError, match="differs"):
        list(iter_dataset(_entry(), raw, tmp_path / "work", source="raw"))
    (base / "Thumbs.db").unlink()
    Image.new("L", (S, S), 5).save(base / "00002_mask.png")
    with pytest.raises(AdapterError, match="values"):
        list(iter_dataset(_entry(), raw, tmp_path / "work", source="raw"))
    _mask(1).resize((S, S + 1)).save(base / "00002_mask.png")
    with pytest.raises(AdapterError, match="expected"):
        list(iter_dataset(_entry(), raw, tmp_path / "work", source="raw"))


# ---- registry entry and ledger ----------------------------------------------------------------------------------------------
def test_registry_entry_and_ledger_row():
    a = ENTRY["adapter_args"]
    assert ENTRY["adapter"] == "custom" and a["root"] == "version_1-1/dataset/train"
    assert (a["expected_frames"], a["frames_per_sequence"], a["max_per_sequence"]) == (10000, 100, 10)
    assert a["mask_values"] == {"1": "glottis", "2": "right vocal fold", "3": "left vocal fold"}
    assert set(a["mask_values"].values()) == {lab["native"] for lab in ENTRY["labels"]}
    assert "version_1-1/dataset/test" in a["never_open"] and "version_1-1/dataset/val" in a["never_open"]
    assert a["holdout_frac"] == 0.08 and ENTRY["split"]["use"] == ["train"]
    lic = ENTRY["license"]
    assert lic["tier"] == "B" and lic["commercial_ok"] is False and lic["terms"].startswith("CC BY-NC-SA 4.0")
    assert "README" in lic["evidence"] and "cc-by-4.0" in lic["evidence"]
    row = load_ledger()["fehling_glottis"]
    assert row["terms_hash"] == terms_hash(ENTRY) and row["status"] in ("pending", "approved")
    if row["status"] == "approved":                      # a person's stamp (tools/stamp_ledger_rows.py)
        assert_dataset_approved("fehling_glottis")
    else:                                                # awaiting it: no approval column is filled
        assert not row["approved_by"] and not row["approved_date"]


# ---- real data ------------------------------------------------------------------------------------------------------------
@pytest.mark.skipif(not (compact_root() / "fehling_glottis" / "records.jsonl").exists(), reason="no compact cache")
def test_real_cache_counts():
    recs = [json.loads(x) for x in (compact_root() / "fehling_glottis" / "records.jsonl").read_text().splitlines()]
    assert len(recs) == 1000 and len({r["group"] for r in recs}) == 100
    assert all(r["official_split"] == "train" for r in recs)
    assert Counter(r["split"] for r in recs) == Counter({"train": 900, "holdout": 100})
    assert all(1 <= r["frame"] <= 10000 and r["group"] == f"seq{(r['frame'] - 1) // 100 + 1:03d}" for r in recs)


@pytest.mark.skipif(not (REAL / "version_1-1").exists(), reason="Fehling raw not on disk")
def test_real_raw_holds_no_validation_or_test_member():
    assert not (REAL / "version_1-1" / "dataset" / "test").exists()
    assert not (REAL / "version_1-1" / "dataset" / "val").exists()
    assert {p.name for p in (REAL / "version_1-1").iterdir()} == {"dataset"}
    assert {p.name for p in (REAL / "version_1-1" / "dataset").iterdir()} == {"train"}
