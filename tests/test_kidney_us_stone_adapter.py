"""Kidney ultrasound 'Stone' / 'No Stone' (kidney_us_stone): the adapter on a synthetic release (class folders, the
patient-banner skip, byte copies, near-duplicate groups of brightness-augmented copies, cross-class and layout guards) and
the registry entry (verified layout, training_hold for the label shortcut and the patient banners)."""
import copy
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import kidney_us_stone as m
from data_engine.download import _excluded, _extract_cfg
from data_engine.registry.ledger import DATASETS

ENTRY = yaml.safe_load((DATASETS / "kidney_us_stone.yaml").read_text())
ROOT = "my dataset final 512x512(implemented)"


def _frame(seed: int) -> np.ndarray:
    """A smooth random grey 512 x 512 frame as RGB (distinct structure per seed)."""
    small = np.random.default_rng(seed).integers(0, 256, (8, 8), dtype=np.uint8)
    g = np.asarray(Image.fromarray(small).resize((512, 512), Image.BICUBIC))
    return np.repeat(g[..., None], 3, axis=2)


def _banner(a: np.ndarray) -> np.ndarray:
    """The frame with a fixed 'scanner banner' texture in the logo and MI / TIs regions (rows 0-44)."""
    out = a.copy()
    tex = np.random.default_rng(999).integers(0, 256, (44, 512), dtype=np.uint8)
    out[:44] = tex[..., None]
    return out


def _save(path: Path, a: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a).save(path, format="JPEG", quality=95)


def make_raw(tmp: Path) -> Path:
    """Normal_1..4 and Stone_1..5: Stone_1 and Stone_4 carry the banner (Stone_1 is the reference), Stone_3 is a byte copy
    of Stone_2, Normal_3 is Normal_1 made brighter (an augmented copy)."""
    raw = tmp / "raw"
    n, s = raw / ROOT / "Normal", raw / ROOT / "stone"
    for i in (1, 2, 4):
        _save(n / f"Normal_{i}.JPG", _frame(100 + i))
    _save(n / "Normal_3.JPG", (_frame(101) * 0.8 + 20).astype(np.uint8))                  # brightness / contrast copy
    _save(s / "Stone_1.JPG", _banner(_frame(201)))
    _save(s / "Stone_2.JPG", _frame(202))
    (s / "Stone_3.JPG").write_bytes((s / "Stone_2.JPG").read_bytes())
    _save(s / "Stone_4.JPG", _banner(_frame(204)))
    _save(s / "Stone_5.JPG", _frame(205))
    return raw


def _entry(**args) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({"expected_counts": {"Normal": 4, "Stone": 5}, "banner_reference": "stone/Stone_1.JPG", **args})
    return e


def _run(raw: Path, entry: dict | None = None):
    st = Counter()
    recs = list(iter_dataset(entry or _entry(), raw, raw.parent / "work", st, source="raw"))
    return {Path(r["relpath"]).name: r for r in recs}, st


def test_records_banner_skip_copies_and_groups(tmp_path):
    raw = make_raw(tmp_path)
    by, st = _run(raw)
    assert sorted(by) == ["Normal_1.JPG", "Normal_2.JPG", "Normal_3.JPG", "Normal_4.JPG", "Stone_2.JPG", "Stone_5.JPG"]
    assert st["skip:patient_banner"] == 2 and st["banner_frames"] == 2 and st["skip:duplicate_image"] == 1
    assert by["Normal_2.JPG"]["labels"] == ["Normal"] and by["Stone_5.JPG"]["labels"] == ["Stone"]
    assert by["Normal_1.JPG"]["group"] == by["Normal_3.JPG"]["group"] == f"{ROOT}/Normal/Normal_1.JPG"
    assert by["Normal_1.JPG"]["split"] == by["Normal_3.JPG"]["split"] and by["Normal_1.JPG"]["cluster_size"] == 2
    assert by["Stone_2.JPG"]["cluster_size"] == 1 and by["Stone_2.JPG"]["size"] == [512, 512]
    assert {r["official_split"] for r in by.values()} == {"train"} and not st.get("invalid_records")


def test_banner_scores_separate_banner_frames():
    ref = _banner(_frame(1))[..., 0].astype(np.float32)
    regions = {k: tuple(v) for k, v in ENTRY["adapter_args"]["banner_regions"].items()}
    hit = m.banner_scores(_banner(_frame(2))[..., 0].astype(np.float32), ref, regions)
    miss = m.banner_scores(_frame(3)[..., 0].astype(np.float32), ref, regions)
    assert min(hit.values()) > 0.99 and max(miss.values()) < ENTRY["adapter_args"]["banner_min_ncc"]
    assert m.ncc(np.ones((4, 4)), np.ones((4, 4))) == 0.0                 # flat regions never match


@pytest.mark.parametrize("damage", ["extra_file", "gap", "wrong_class", "folder", "cross_class_copy", "cross_class_bytes"])
def test_layout_drift_and_cross_class_copies_raise(tmp_path, damage):
    raw = make_raw(tmp_path)
    n, s = raw / ROOT / "Normal", raw / ROOT / "stone"
    if damage == "extra_file":
        (n / "Thumbs.db").write_bytes(b"x")
    elif damage == "gap":
        (n / "Normal_4.JPG").rename(n / "Normal_7.JPG")
    elif damage == "wrong_class":
        (n / "Normal_4.JPG").rename(n / "Stone_4.JPG")
    elif damage == "folder":
        (raw / ROOT / "test").mkdir()
    elif damage == "cross_class_copy":
        _save(s / "Stone_5.JPG", (_frame(102) * 0.8 + 20).astype(np.uint8))   # an augmented copy of Normal_2
    else:
        (s / "Stone_5.JPG").write_bytes((n / "Normal_2.JPG").read_bytes())
    with pytest.raises(AdapterError):
        _run(raw)


def test_no_usable_split_reads_nothing(tmp_path):
    e = _entry()
    e["split"]["use"] = ["val"]
    by, st = _run(tmp_path / "missing_raw", e)
    assert not by and st["skipped_split:train"] == 1


def test_extract_guards_pass_the_real_member_names():
    excl = _extract_cfg("kidney_us_stone")["exclude"]
    for name in (f"{ROOT}/Normal/Normal_1.JPG", f"{ROOT}/stone/Stone_5002.JPG", "kidney US images.zip"):
        assert not _excluded(name, excl), name
    for name in (f"{ROOT}/test/Stone_1.JPG", f"{ROOT}/validation/Normal_1.JPG", "__MACOSX/x"):
        assert _excluded(name, excl), name


def test_registry_entry():
    a = ENTRY["adapter_args"]
    assert ENTRY["adapter"] == "custom" and ENTRY["split"]["use"] == ["train"] and ENTRY["split"]["official"] == "none"
    assert {lab["native"] for lab in ENTRY["labels"]} == set(a["folder_labels"].values()) == {"Normal", "Stone"}
    assert a["root"] == ROOT and a["folder_labels"] == {"Normal": "Normal", "stone": "Stone"}
    assert a["expected_counts"] == {"Normal": 4414, "Stone": 5002} and a["near_dup_tiers"] == [[0.22, None]]
    assert a["banner_reference"] == "stone/Stone_1098.JPG" and 0.4 < a["banner_min_ncc"] < 0.9
    # rejected on user instruction 2026-11-28 (labels readable from export artefacts; raw and cache deleted)
    assert ENTRY["training_hold"]["since"] == "2026-11-28" and ENTRY["training_hold"]["reason"].startswith("REJECTED")
    assert ENTRY["mmbu_source_risk"] == "possible_source" and not a["status"].startswith("PROPOSED")
