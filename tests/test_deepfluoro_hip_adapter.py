"""DeepFluoro adapter: the HDF5 layout check (exact groups, members and image counts), the percentile window of the
log-corrected projections, label cleaning (speckle pieces, classes under min_area), union boxes (never for Vertebrae),
official split 'train' for every image, the whole-specimen holdout in core's hash order with a share cap and class
coverage, the guards, and the registry entry. Real-data checks run only while the HDF5 is on disk."""
import copy
import hashlib
import random
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset, raw_available
from data_engine.adapters.custom import deepfluoro_hip as m
from data_engine.download import raw_dir
from data_engine.registry.ledger import DATASETS

ENTRY = yaml.safe_load((DATASETS / "deepfluoro_hip_anatomy.yaml").read_text())
NATIVES = {1: "Left Hemipelvis", 2: "Right Hemipelvis", 3: "Vertebrae", 4: "Upper Sacrum", 5: "Left Femur",
           6: "Right Femur"}
S = 40
BLOCKS = {3: (0, 6, 14, 26), 4: (6, 12, 12, 28), 1: (8, 30, 28, 38), 2: (8, 30, 2, 12), 5: (30, 40, 30, 40),
          6: (30, 40, 0, 10)}                     # value: rows y0:y1, cols x0:x1 (patient's left on the viewer's right)
SMALL = {"specimens": {"01": 4, "02": 2, "03": 2}, "fragment_min_area": 3, "min_area": 10, "holdout_max_share": 0.3,
         "holdout_min_per_class": 1}


def _seg(drop=()) -> np.ndarray:
    s = np.zeros((S, S), dtype=np.uint8)
    for v, (y0, y1, x0, x1) in BLOCKS.items():
        if v not in drop:
            s[y0:y1, x0:x1] = v
    return s


def _special() -> np.ndarray:
    """01/000: a 2-px Upper Sacrum speck (erased), a second Right Hemipelvis piece (kept, inside the union box) and a
    6-px Left Femur (erased whole: under min_area)."""
    s = _seg(drop=(5,))
    s[20, 20:22] = 4
    s[32:36, 12:16] = 2
    s[38:40, 37:40] = 5
    return s


def make_raw(tmp: Path, specimens=None, segs_override=None, extra_top=None, extra_member=None, nan=False) -> Path:
    raw = tmp / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    specimens = specimens or SMALL["specimens"]
    rng = np.random.default_rng(0)
    with h5py.File(raw / "ipcai_2020_ds_2x.h5", "w") as f:
        g = f.create_group("land-names")
        g.create_dataset("num-lands", data=np.uint64(14))
        g.create_dataset("land-00", data=np.bytes_(b"FH-l"))
        for spec, n in specimens.items():
            segs = np.stack([_seg() for _ in range(n)])
            if spec == "01":
                segs[0] = _special()
            for (sp, i), s in (segs_override or {}).items():
                if sp == spec:
                    segs[i] = s
            projs = rng.uniform(0.0, 0.3, (n, S, S)).astype(np.float32) + 1.5 * (segs > 0)
            if nan and spec == "02":
                projs[1, 3, 3] = np.nan
            grp = f.create_group(spec)
            grp.create_dataset("projs", data=projs, chunks=(1, S, S), compression="gzip")
            grp.create_dataset("segs", data=segs, chunks=(1, S, S), compression="gzip")
            grp.create_dataset("lands", data=np.zeros((n, 2, 14), dtype=np.float32))
            if extra_member and spec == "01":
                grp.create_dataset(extra_member, data=np.zeros(3))
        if extra_top:
            f.create_group(extra_top)
    return raw


def _entry(use=None, drop=(), **args) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({**SMALL, **args})
    for k in drop:
        e["adapter_args"].pop(k, None)
    if use is not None:
        e["split"]["use"] = list(use)
    return e


def _run(raw: Path, entry: dict | None = None):
    st = Counter()
    recs = list(iter_dataset(entry or _entry(), raw, raw.parent / "work", st, source="raw"))
    return {r["relpath"].split("#")[1]: r for r in recs}, st


def test_records_masks_and_union_boxes(tmp_path):
    raw = make_raw(tmp_path)
    by, st = _run(raw)
    assert len(by) == 8 and {r["official_split"] for r in by.values()} == {"train"}
    r = by["02/001"]
    assert r["relpath"] == "ipcai_2020_ds_2x.h5#02/001" and r["group"] == r["specimen"] == "02" and r["index"] == 1
    assert r["labels"] == r["mask_labels"] == sorted(NATIVES.values()) and r["size"] == [S, S]
    assert r["mask_values"] == {str(k): v for k, v in NATIVES.items()}
    assert r["box_labels"] == ["Left Hemipelvis", "Right Hemipelvis", "Upper Sacrum", "Left Femur", "Right Femur"]
    assert "Vertebrae" not in r["box_labels"] and r["detection_ok"] is True               # mask-only class
    assert r["boxes"][0] == [28.0, 8.0, 10.0, 22.0] and r["boxes"][4] == [0.0, 30.0, 10.0, 10.0]
    assert np.array_equal(np.asarray(Image.open(r["mask"])), _seg())
    img = Image.open(r["image"])
    assert img.mode == "L" and img.size == (S, S) and Path(r["image"]).name == "02_001.png"
    a = np.asarray(img)
    assert a[0:6, 14:26].mean() > 200 and a[20, 20] < 60                  # bone bright, background dark
    s = by["01/000"]                                                       # the cleaned special image
    assert "Left Femur" not in s["labels"] and "5" not in s["mask_values"]
    assert s["boxes"][s["box_labels"].index("Right Hemipelvis")] == [2.0, 8.0, 14.0, 28.0]  # union of both pieces
    want = _special()
    want[20, 20:22] = 0
    want[38:40, 37:40] = 0
    assert np.array_equal(np.asarray(Image.open(s["mask"])), want)
    assert st["fragments_erased"] == 1 and st["class_erased_below_min_area:Left Femur"] == 1
    assert not st.get("invalid_records")


def test_holdout_whole_specimen_in_core_hash_order(tmp_path):
    raw = make_raw(tmp_path)
    by, st = _run(raw)
    held = {r["specimen"] for r in by.values() if r["split"] == "holdout"}
    assert m.specimen_order("deepfluoro_hip", ["01", "02", "03"]) == ["01", "03", "02"]     # core's hash order
    assert held == {"03"} and st["holdout_specimen:03"] == 1          # 01 is first but holds 4/8 > 0.3 of the images
    assert st["images:train:01"] == 4 and st["images:holdout:03"] == 2
    no_rf = {("03", 0): _seg(drop=(6,)), ("03", 1): _seg(drop=(6,))}
    by2, _ = _run(make_raw(tmp_path / "b", segs_override=no_rf))      # 03 lacks Right Femur: coverage fails -> 02
    assert {r["specimen"] for r in by2.values() if r["split"] == "holdout"} == {"02"}
    by3, _ = _run(raw, _entry(holdout_specimens=0))
    assert {r["split"] for r in by3.values()} == {"train"}
    with pytest.raises(AdapterError, match="qualify"):
        _run(raw, _entry(holdout_max_share=0.1))                       # no specimen is small enough


def test_holdout_specimens_unit():
    c = {"a": Counter(x=3, y=3), "b": Counter(x=1, y=0), "c": Counter(x=2, y=2)}
    order = m.specimen_order("k", c)
    assert order == sorted(c, key=lambda s: int(hashlib.sha1(f"k::{s}".encode()).hexdigest()[:8], 16))
    images = {"a": 6, "b": 1, "c": 4}                 # a: share 6/11 > 0.5; b: no 'y' record; c qualifies
    assert m.holdout_specimens(c, images, ["x", "y"], "k", 1, 0.5, 1) == ["c"]
    assert m.holdout_specimens(c, images, ["x", "y"], "k", 0, 0.5, 1) == []
    with pytest.raises(AdapterError):
        m.holdout_specimens(c, images, ["x", "y"], "k", 2, 0.5, 1)    # only one specimen qualifies


def test_window_and_union_box():
    p = np.linspace(0.0, 2.0, 101, dtype=np.float32).reshape(1, 101)
    w = m.window(p, (1, 99))
    assert w[0, 0] == 0 and w[0, 1] == 0 and w[0, 99] == 255 and w[0, 100] == 255 and w[0, 50] in (127, 128)
    assert m.window(np.ones((4, 4), np.float32), (1, 99)).max() == 0          # flat image: no division by zero
    mk = np.zeros((10, 10), bool)
    mk[1:3, 2:4] = mk[7, 8] = True
    assert m.union_box(mk) == [2.0, 1.0, 7.0, 7.0]


@pytest.mark.parametrize("damage", ["extra_top", "extra_member", "count", "value", "nan", "group_from", "holdout_frac",
                                    "no_holdout_args", "mask_only"])
def test_guards(tmp_path, damage):
    kw, entry = {}, _entry()
    if damage == "extra_top":
        kw["extra_top"] = "vol"
    elif damage == "extra_member":
        kw["extra_member"] = "gt-poses"
    elif damage == "count":
        entry = _entry(specimens={"01": 5, "02": 2, "03": 2})
    elif damage == "value":
        bad = _seg()
        bad[0, 0] = 7
        kw["segs_override"] = {("02", 0): bad}
    elif damage == "nan":
        kw["nan"] = True
    elif damage == "group_from":
        entry = _entry(group_from="re:#(?P<g>\\d)")
    elif damage == "holdout_frac":
        entry = _entry(holdout_frac=0.08)
    elif damage == "no_holdout_args":
        entry = _entry(drop=("holdout_specimens",))
    else:
        entry = _entry(mask_only_labels=["Sacrum"])
    raw = make_raw(tmp_path, **kw)
    with pytest.raises(AdapterError):
        _run(raw, entry)


def test_no_usable_split_reads_nothing(tmp_path):
    by, st = _run(tmp_path / "missing_raw", _entry(use=["val"]))       # the HDF5 is never opened
    assert not by and st["skipped_split:train"] == 1


# ---- registry --------------------------------------------------------------------------------------------------------
def test_registry_entry():
    a = ENTRY["adapter_args"]
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "deepfluoro_hip"
    assert {int(k): v for k, v in a["mask_values"].items()} == NATIVES
    assert {lab["native"] for lab in ENTRY["labels"]} == set(NATIVES.values())
    assert a["specimens"] == {"01": 111, "02": 104, "03": 24, "04": 48, "05": 55, "06": 24}
    assert sum(a["specimens"].values()) == 366 and a["hdf5"] == "ipcai_2020_ds_2x.h5"
    assert ENTRY["split"]["use"] == ["train"] and ENTRY["split"]["group_key"] == "specimen_id"
    assert a["mask_only_labels"] == ["Vertebrae"] and a["window_pct"] == [1, 99] and "holdout_frac" not in a
    assert a["holdout_specimens"] == 1 and 0 < a["holdout_max_share"] < 0.3 and a["holdout_min_per_class"] >= 1
    assert a["status"].startswith("WRITTEN 2026-11-27") and "hdf5_member" not in a


def test_never_mirror_augmented():
    """laterality_note: left/right labels follow the patient, so a sample is never mirrored (x-ray is outside the
    dihedral modalities)."""
    from data_engine.harness_view import ViewConfig
    from data_engine.render import dihedral_choice
    rec = {"dataset_id": ENTRY["id"], "relpath": "ipcai_2020_ds_2x.h5#01/000", "labels": ["Vertebrae"]}
    cfg = ViewConfig(dihedral_prob=1.0)
    assert ENTRY["metadata"]["modality"] == "x-ray"
    assert dihedral_choice(ENTRY, rec, "grounded_mask", random.Random(0), cfg) is None


# ---- the real file (while it is on disk) ----------------------------------------------------------------------------
REAL = raw_dir(ENTRY)


@pytest.mark.skipif(not raw_available(REAL) or not (REAL / "ipcai_2020_ds_2x.h5").is_file(),
                    reason="DeepFluoro HDF5 not on disk")
def test_real_file_layout():
    with h5py.File(REAL / "ipcai_2020_ds_2x.h5", "r") as f:
        m.check_layout(f, ENTRY["adapter_args"]["specimens"])
        assert f["03"]["projs"].dtype == np.float32 and f["03"]["segs"].shape == (24, 718, 718)
        seg, proj = f["03"]["segs"][0], f["03"]["projs"][0]
    assert set(np.unique(seg).tolist()) <= set(range(7)) and np.isfinite(proj).all()
    assert -0.01 < proj.min() < proj.max() < 3
    order = m.specimen_order("deepfluoro_hip", ENTRY["adapter_args"]["specimens"])
    assert order == ["01", "03", "02", "04", "06", "05"]
