"""OCELOT adapters: the 12 registry entries agree with the module and with each other; a synthetic release tree gives the
expected crops, counting windows, tissue masks and quadrants; the split, organ, TCGA test-patient, patient-leak and
sample-type rules and the label check work. While the raw download is on disk, its counts are checked too."""
import copy
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset, raw_available
from data_engine.adapters.custom import ocelot as m
from data_engine.adapters.custom.tcga_common import excluded_patients
from data_engine.download import raw_dir

REG = Path(__file__).resolve().parents[1] / "data_engine/registry/datasets"
ORGANS = ["bladder", "endometrium", "headneck", "kidney", "prostate", "stomach"]
ENTRIES = {f"ocelot_{k}_{o}": yaml.safe_load((REG / f"ocelot_{k}_{o}.yaml").read_text())
           for k in ("cell", "tissue") for o in ORGANS}
ROOT = "ocelot2023_v1.0.1"


def _entry(name, **args):
    e = copy.deepcopy(ENTRIES[name])
    e["adapter_args"]["expected_organs"] = None              # the synthetic release has two organs
    e["adapter_args"].update(args)
    e["adapter_args"] = {k: v for k, v in e["adapter_args"].items() if v is not None}
    return e


def test_registry_entries_consistent():
    keys = ("root", "metadata_file", "split_ids", "holdout_namespace", "holdout_frac", "test_patients",
            "test_patients_sha256")
    first = next(iter(ENTRIES.values()))["adapter_args"]
    for name, e in ENTRIES.items():
        a = e["adapter_args"]
        assert e["source"]["download_group"] == "ocelot" and e["split"]["use"] == ["train"] and e["adapter"] == "custom"
        assert {k: a[k] for k in keys} == {k: first[k] for k in keys}
        assert a["mode"] == name.split("_")[1] and a["organ"].replace("-and-", "") in name
        natives = {lab["native"] for lab in e["labels"]}
        if a["mode"] == "cell":
            assert set(a["label_values"].values()) == natives
        else:
            assert {v for v in a["mask_values"].values() if v} == natives
    excluded_patients(first)                                     # the pinned list has the pinned sha256


# ---- synthetic release ------------------------------------------------------------------------------------------------
PATIENTS = {1: "TCGA-AA-0001", 2: "TCGA-AA-0002", 3: "TCGA-AA-0003", 4: "TCGA-AA-0004", 5: "TCGA-AA-0005"}


def _meta(raw: Path, test_patient: str, excluded: str):
    samples = {}
    for i, p in PATIENTS.items():
        samples[f"{i:03d}"] = {"slide_name": f"{p}-01Z-00-DX1.X", "organ": "bladder", "subset": "train",
                               "patch_x_offset": 0.5, "patch_y_offset": 0.5}
    samples["003"]["slide_name"] = f"{PATIENTS[3]}-06Z-00-DX1.X"         # metastasis sample type: skipped
    samples["004"]["slide_name"] = f"{excluded}-01Z-00-DX1.X"            # on the shared TCGA test list: skipped
    samples["006"] = {"slide_name": "TCGA-BB-0006-01Z-00-DX1.X", "organ": "kidney", "subset": "train",
                      "patch_x_offset": 0.5, "patch_y_offset": 0.5}
    samples["401"] = {"slide_name": f"{PATIENTS[5]}-01Z-00-DX2.Y", "organ": "bladder", "subset": "val",
                      "patch_x_offset": 0.5, "patch_y_offset": 0.5}            # patient 5 has a val slide: leak
    samples["538"] = {"slide_name": f"{test_patient}-01Z-00-DX1.Z", "organ": "bladder", "subset": "test",
                      "patch_x_offset": 0.5, "patch_y_offset": 0.5}
    (raw / ROOT).mkdir(parents=True, exist_ok=True)
    (raw / ROOT / "metadata.json").write_text(json.dumps({"sample_pairs": samples}))


def _files(raw: Path, i: int, pts, tissue: np.ndarray):
    d = raw / ROOT
    for sub in ("images/train/cell", "images/train/tissue", "annotations/train/cell", "annotations/train/tissue"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(i)
    Image.fromarray(rng.integers(0, 255, (1024, 1024, 3), dtype=np.uint8)).save(d / f"images/train/cell/{i:03d}.jpg")
    Image.fromarray(rng.integers(0, 255, (1024, 1024, 3), dtype=np.uint8)).save(d / f"images/train/tissue/{i:03d}.jpg")
    (d / f"annotations/train/cell/{i:03d}.csv").write_text("".join(f"{x},{y},{c}\n" for x, y, c in pts))
    Image.fromarray(tissue).save(d / f"annotations/train/tissue/{i:03d}.png")


def _tissue():
    t = np.full((1024, 1024), 1, np.uint8)
    t[:, :400] = 2                        # cancer area on the left (cell patch window = centre 256 px: x 384-640)
    t[900:, 900:] = 255
    return t


def _pts():
    tc = [(x, y, 2) for x in range(40, 200, 70) for y in range(100, 900, 120)]   # tumour cells on the left (CA)
    bc = [(x, y, 1) for x in range(700, 1000, 90) for y in range(100, 900, 150)]
    return tc + bc


def _raw(tmp_path: Path) -> Path:
    raw = tmp_path / "ocelot"
    excl = sorted(excluded_patients(next(iter(ENTRIES.values()))["adapter_args"]))[0]
    _meta(raw, "TCGA-CC-0538", excl)
    for i in (1, 2, 3, 4, 5, 6):
        _files(raw, i, _pts(), _tissue())
    return raw


def test_cell_records(tmp_path):
    raw = _raw(tmp_path)
    stats = Counter()
    recs = list(iter_dataset(_entry("ocelot_cell_bladder", counting=None), raw, tmp_path / "w", stats, source="raw"))
    assert stats["skip:sample_type_not_01"] == 1 and stats["skip:tcga_test_patient"] == 1
    assert stats["skip:patient_in_val_or_test"] == 1 and stats["samples_used"] == 2
    assert stats["label_check:tc_on_cancer_area_pct"] > stats["label_check:bc_on_cancer_area_pct"]
    assert {r["group"] for r in recs} == {PATIENTS[1], PATIENTS[2]}
    crops = [r for r in recs if r["record_kind"] == "crop"]
    counts = [r for r in recs if r["record_kind"] == "count"]
    assert crops and counts
    assert all(r["size"] == [384, 384] and len(r["labels"]) == 1 for r in crops)
    assert Counter(r["labels"][0] for r in crops).keys() == {"Tumor Cell", "Background Cell"}
    for r in counts:
        assert 1 <= r["count"] <= 10 and r["labels"][0] == r["count_label"] and r["size"] == [512, 512]
        x0, y0, s = r["window"]
        pts = [(x, y) for x, y, c in _pts() if {1: "Background Cell", 2: "Tumor Cell"}[c] == r["count_label"]]
        assert r["count"] == sum(x0 <= x < x0 + s and y0 <= y < y0 + s for x, y in pts)
        assert not any((x0 - 20 <= x < x0 + s + 20 and y0 - 20 <= y < y0 + s + 20) and
                       not (x0 + 20 <= x < x0 + s - 20 and y0 + 20 <= y < y0 + s - 20) for x, y in pts)
    with Image.open(crops[0]["image"]) as im:
        assert im.size == (384, 384)
    recs2 = list(iter_dataset(_entry("ocelot_cell_bladder", counting=None, exclude_count_ids=[1, 2]), raw, tmp_path / "w", Counter(),
                              source="raw"))
    assert not [r for r in recs2 if r["record_kind"] == "count"]


def test_tissue_records(tmp_path):
    raw = _raw(tmp_path)
    stats = Counter()
    recs = list(iter_dataset(_entry("ocelot_tissue_bladder"), raw, tmp_path / "w", stats, source="raw"))
    patches = [r for r in recs if r["record_kind"] == "patch"]
    quads = [r for r in recs if r["record_kind"] == "quadrant"]
    assert len(patches) == 2 and all(r["labels"] == [] for r in patches)
    assert all(set(r["mask_labels"]) == {"Cancer Area", "Background"} for r in patches)
    assert all(r["mask_values"] == {"1": "Background", "2": "Cancer Area"} for r in patches)
    assert all(set(r["box_labels"]) == {"Cancer Area", "Background"} for r in patches)
    # quadrants: q0 (x 0-511) is 400/512 cancer -> mixed; q1 background; q2 mixed; q3 background with Unknown < 10%
    assert Counter((r["quadrant"][0], r["labels"][0]) for r in quads) == Counter({(512, "Background"): 4})


def test_guards(tmp_path):
    raw = _raw(tmp_path)
    (raw / ROOT / "images/test/cell").mkdir(parents=True)
    (raw / ROOT / "images/test/cell/538.jpg").write_bytes(b"x")
    with pytest.raises(AdapterError, match="official test"):
        list(iter_dataset(_entry("ocelot_cell_bladder"), raw, tmp_path / "w", Counter(), source="raw"))
    raw = _raw(tmp_path / "b")
    meta = json.loads((raw / ROOT / "metadata.json").read_text())
    meta["sample_pairs"]["002"]["subset"] = "val"
    (raw / ROOT / "metadata.json").write_text(json.dumps(meta))
    m._load_meta.cache_clear()
    with pytest.raises(AdapterError, match="subset"):
        list(iter_dataset(_entry("ocelot_tissue_bladder"), raw, tmp_path / "w", Counter(), source="raw"))
    raw = _raw(tmp_path / "c")
    m._load_meta.cache_clear()
    (raw / ROOT / "annotations/train/cell/001.csv").write_text("10,10,3\n")
    with pytest.raises(AdapterError, match="unknown cell label"):
        list(iter_dataset(_entry("ocelot_cell_bladder"), raw, tmp_path / "w", Counter(), source="raw"))
    raw = _raw(tmp_path / "d")
    m._load_meta.cache_clear()
    for i in (1, 2):                                             # swapped indices: TC off the cancer area
        _files(raw, i, [(x, y, 3 - c) for x, y, c in _pts()], _tissue())
    with pytest.raises(AdapterError, match="swapped"):
        list(iter_dataset(_entry("ocelot_cell_bladder"), raw, tmp_path / "w", Counter(), source="raw"))


@pytest.mark.skipif(not (raw_dir(ENTRIES["ocelot_cell_bladder"]) / ENTRIES["ocelot_cell_bladder"]["adapter_args"]["metadata_file"]).exists(), reason="raw OCELOT metadata not on disk")
def test_real_download_counts():
    a = ENTRIES["ocelot_cell_bladder"]["adapter_args"]
    meta = m._load_meta(str(raw_dir(ENTRIES["ocelot_cell_bladder"]) / a["metadata_file"]))
    assert sum(s["subset"] == "train" for s in meta.values()) == 400
    assert sorted({s["organ"] for s in meta.values()}) == sorted(a["expected_organs"])


def test_counting_is_off_in_the_registry(tmp_path):
    for e in ENTRIES.values():
        if e["adapter_args"]["mode"] == "cell":
            assert e["adapter_args"]["counting"] is False and "counting" not in {t["type"] for t in e["tasks"]}
    raw = _raw(tmp_path)
    m._load_meta.cache_clear()
    recs = list(iter_dataset(_entry("ocelot_cell_bladder"), raw, tmp_path / "w", Counter(), source="raw"))
    assert recs and all(r["record_kind"] == "crop" for r in recs)
