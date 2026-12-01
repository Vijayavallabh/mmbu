"""FIVES adapter (fives_diagnosis, fives_vessels): name / count / folder checks, the split-folder guard, the required
corner black-out (burned-in text removed on every yielded photograph, raw files untouched, guard band), vessel masks
(threshold, empty masks, size check), the registry entries and the fetch_config member rules; real-data checks when the
extracted training members are on disk."""
import copy
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset, raw_available
from data_engine.adapters.custom import fives as m
from data_engine.download import _excluded, _extract_cfg, raw_dir
from data_engine.registry.ledger import DATASETS

IDS = ("fives_diagnosis", "fives_vessels")
E = {k: yaml.safe_load((DATASETS / f"{k}.yaml").read_text()) for k in IDS}
TOP = "FIVES A Fundus Image Dataset for AI-based Vessel Segmentation"
S = 64                                             # fixture frame 64 x 64; field of view: disc (32, 32) r 20
BLACKOUT = {"frames": {"64x64": [32, 32, 20]}, "margin_px": 2, "guard_band_px": 4, "guard_max_px": 3, "jpeg_quality": 95}
COUNTS = {"AMD": 2, "DR": 2, "Glaucoma": 1, "Normal": 1}
NAMES = ["1_A.png", "2_A.png", "3_D.png", "4_D.png", "5_G.png", "6_N.png"]


def _photo(text: bool) -> np.ndarray:
    yy, xx = np.ogrid[:S, :S]
    a = np.zeros((S, S, 3), np.uint8)
    a[(xx - 32) ** 2 + (yy - 32) ** 2 <= 20 ** 2] = (180, 90, 40)          # the field of view
    if text:
        a[2:6, 0:4] = 255                                                  # burned-in white text, top-left corner
    return a


def make_raw(tmp: Path, names=NAMES, text=("1_A.png", "3_D.png"), empty=("5_G.png",)) -> Path:
    raw = tmp / "raw"
    orig, gt = raw / TOP / "train" / "Original", raw / TOP / "train" / "Ground truth"
    orig.mkdir(parents=True)
    gt.mkdir(parents=True)
    for n in names:
        Image.fromarray(_photo(n in text)).save(orig / n)
        mk = np.zeros((S, S, 4), np.uint8)
        mk[..., 3] = 255                                                   # RGBA, three equal channels, opaque
        if n not in empty:
            mk[30:34, 20:44, :3] = 255                                     # one horizontal vessel
        Image.fromarray(mk).save(gt / n)
    return raw


def entry(kind: str, **over) -> dict:
    e = copy.deepcopy(E[kind])
    e["adapter_args"].update({"corner_blackout": BLACKOUT, "expected_counts": COUNTS, **over})
    return e


def run(raw: Path, kind: str, **over):
    stats = Counter()
    return list(iter_dataset(entry(kind, **over), raw, raw.parent / "work", stats, source="raw")), stats


def test_diagnosis_records_labels_and_blackout(tmp_path):
    raw = make_raw(tmp_path)
    recs, st = run(raw, "fives_diagnosis")
    assert [r["labels"] for r in recs] == [["AMD"], ["AMD"], ["DR"], ["DR"], ["Glaucoma"], ["Normal"]]
    assert {r["split"] for r in recs} == {"train"} and {r["official_split"] for r in recs} == {"train"}
    assert all(r["relpath"].startswith(f"{TOP}/train/Original/") and r["relpath"].endswith(".png") for r in recs)
    assert all(r["group"] == r["relpath"] for r in recs) and all(r["size"] == [S, S] for r in recs)
    # 16 near-white px (> 15) in 1_A and 3_D: text images; no field-of-view pixel lies in the region
    assert st["corner_blackout_images"] == 6 and st["corner_blackout_text_images"] == 2
    assert st["corner_blackout_lit_images"] == 2
    for r in recs:                                                         # every image points to the derived copy
        p = Path(r["image"])
        assert "_derived/corner_blackout" in p.as_posix() and p.suffix == ".jpg"
        with Image.open(p) as im:
            a = np.asarray(im.convert("RGB"))
        assert a[:8, :8].max() == 0                                        # text gone, corner black
        assert a[32, 32].min() > 30                                        # field of view kept
    with Image.open(raw / TOP / "train" / "Original" / "1_A.png") as im:   # raw untouched
        assert np.asarray(im)[3, 1].min() == 255


def test_derived_copies_are_reused_and_follow_the_source(tmp_path):
    raw = make_raw(tmp_path)
    run(raw, "fives_diagnosis")
    derived = sorted((raw / "_derived" / "corner_blackout").rglob("*.jpg"))
    assert len(derived) == 6
    mtimes = [p.stat().st_mtime_ns for p in derived]
    _, st = run(raw, "fives_vessels")                                      # the second entry reuses the same copies
    assert [p.stat().st_mtime_ns for p in derived] == mtimes and st["corner_blackout_images"] == 6
    faint = _photo(False)
    faint[0:8, 0:8] = 40                                                   # lit, not near-white: no text, still blacked out
    Image.fromarray(faint).save(raw / TOP / "train" / "Original" / "2_A.png")
    recs, st = run(raw, "fives_diagnosis")
    assert st["corner_blackout_text_images"] == 2 and st["corner_blackout_lit_images"] == 3
    with Image.open(recs[1]["image"]) as im:
        assert np.asarray(im.convert("RGB"))[:8, :8].max() == 0


def test_blackout_is_required_and_guarded(tmp_path):
    raw = make_raw(tmp_path)
    with pytest.raises(AdapterError, match="corner_blackout is required"):
        run(raw, "fives_diagnosis", corner_blackout=None)
    with pytest.raises(AdapterError, match="outside the field of view"):  # disc not where the table says (guard band)
        run(raw, "fives_diagnosis", corner_blackout={**BLACKOUT, "frames": {"64x64": [32, 32, 12]}})
    with pytest.raises(AdapterError, match="no field-of-view geometry"):
        run(raw, "fives_diagnosis", corner_blackout={**BLACKOUT, "frames": {"128x128": [64, 64, 40]}})


def test_vessel_masks_threshold_empty_and_size(tmp_path):
    raw = make_raw(tmp_path)
    recs, st = run(raw, "fives_vessels")
    assert len(recs) == 5 and st["skip:empty_mask"] == 1 and st["vessel_masks"] == 5
    r = recs[0]
    assert r["labels"] == r["mask_labels"] == ["vessel"] and r["mask_values"] == {"1": "vessel"}
    with Image.open(r["mask"]) as mk:
        lm = np.asarray(mk)
    assert lm.dtype == np.uint8 and set(np.unique(lm)) == {0, 1} and lm[32, 30] == 1 and lm.sum() == 4 * 24
    small = raw / TOP / "train" / "Ground truth" / "1_A.png"
    Image.fromarray(np.zeros((32, 32, 4), np.uint8)).save(small)          # the cached map follows the new source file
    with pytest.raises(AdapterError, match="mask 1_A.png is"):
        run(raw, "fives_vessels")


@pytest.mark.parametrize("problem", ["name", "letter", "mismatch", "gap", "counts", "testdir"])
def test_layout_drift_raises(tmp_path, problem):
    raw = make_raw(tmp_path)
    orig, gt = raw / TOP / "train" / "Original", raw / TOP / "train" / "Ground truth"
    over = {}
    if problem == "name":
        (orig / "7_A.PNG.png").write_bytes((orig / "1_A.png").read_bytes())
        (gt / "7_A.PNG.png").write_bytes((gt / "1_A.png").read_bytes())
    elif problem == "letter":
        (orig / "6_N.png").rename(orig / "6_X.png")
        (gt / "6_N.png").rename(gt / "6_X.png")
    elif problem == "mismatch":
        (gt / "6_N.png").unlink()
    elif problem == "gap":
        (orig / "6_N.png").rename(orig / "8_N.png")
        (gt / "6_N.png").rename(gt / "8_N.png")
    elif problem == "counts":
        over = {"expected_counts": {**COUNTS, "Normal": 2}}
    else:
        (raw / TOP / "test" / "Original").mkdir(parents=True)
    with pytest.raises(AdapterError):
        run(raw, "fives_diagnosis", **over)


def test_no_usable_split_reads_nothing(tmp_path):
    raw = make_raw(tmp_path)
    e = entry("fives_diagnosis")
    e["split"]["use"] = ["val"]
    assert list(iter_dataset(e, raw, tmp_path / "work", Counter(), source="raw")) == []
    assert not (raw / "_derived").exists()


def test_registry_entries():
    for kind, e in E.items():
        a = e["adapter_args"]
        assert e["adapter"] == "custom" and e["source"]["download_group"] == "fives" and e["split"]["use"] == ["train"]
        assert a["holdout_frac"] == 0 and e["split"]["group_key"] == "image"
        assert a["root"] == f"{TOP}/train" and a["masks_dir"] == "Ground truth" and a["images_dir"] == "Original"
        assert a["expected_counts"] == {"AMD": 150, "DR": 150, "Glaucoma": 150, "Normal": 150}
        assert a["label_values"] == {"A": "AMD", "D": "DR", "G": "Glaucoma", "N": "Normal"}
        cb = a["corner_blackout"]
        assert cb["frames"] == {"2048x2048": [1021.5, 1030.8, 1047]} and cb["margin_px"] == 8
        assert cb["guard_band_px"] == 64 and cb["guard_max_px"] == 20 and cb["jpeg_quality"] == 95
        assert e["license"]["tier"] == "A" and e["source"]["download"][0]["md5"] == "789c80dd5376a82063e27fa49192bac9"
    assert {lab["native"] for lab in E["fives_diagnosis"]["labels"]} == \
        set(E["fives_diagnosis"]["adapter_args"]["label_values"].values())
    assert [lab["native"] for lab in E["fives_vessels"]["labels"]] == ["vessel"]
    assert E["fives_vessels"]["adapter_args"]["mask_threshold"] == 128
    assert "399" in E["fives_diagnosis"]["adapter_args"]["overlays"]


def test_fetch_config_extracts_only_training_members():
    cfg = _extract_cfg("fives")
    assert cfg["manual_reviewed"] is True
    for name in (f"{TOP}/test/Original/1_A.png", f"{TOP}/test/Ground truth/1_A.png", f"{TOP}/Quality Assessment.xlsx",
                 f"{TOP}/train/Original/Thumbs.db", "__MACOSX/x"):
        assert _excluded(name, cfg["exclude"]), name
    for name in (f"{TOP}/train/Original/1_A.png", f"{TOP}/train/Ground truth/600_N.png"):
        assert not _excluded(name, cfg["exclude"]), name


# ---- the real extracted members -------------------------------------------------------------------------------------
RAW = raw_dir(E["fives_diagnosis"])


@pytest.mark.skipif(not raw_available(RAW) or not (RAW / TOP / "train").is_dir(), reason="FIVES raw not on disk")
def test_real_layout():
    ctx = type("C", (), {})()
    ctx.raw, ctx.args = RAW, E["fives_diagnosis"]["adapter_args"]
    items = m.scan(ctx)
    assert len(items) == 600 and Counter(n for _, _, n in items) == Counter({"AMD": 150, "DR": 150, "Glaucoma": 150,
                                                                            "Normal": 150})
    assert not (RAW / TOP / "test").exists() and not (RAW / TOP / "Quality Assessment.xlsx").exists()
