"""RSNA Pediatric Bone Age adapter on a synthetic release: month-to-bin mapping at the bin edges, CSV / PNG matching,
near-duplicate groups, the validation / test guard (decided before anything is listed), layout drift, and the registry
entry."""
import copy
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import rsna_bone_age as m
from data_engine.registry.ledger import DATASETS

ENTRY = yaml.safe_load((DATASETS / "rsna_bone_age_2017.yaml").read_text())
AGES = {"1377": 23, "1378": 24, "1379": 191, "1380": 192, "1381": 228, "1382": 0, "1383": 120}


def _img(seed: int) -> np.ndarray:
    small = np.random.default_rng(seed).integers(0, 256, (8, 6)).astype(np.uint8)
    return np.asarray(Image.fromarray(small).resize((60, 80), Image.BICUBIC))


def make_raw(tmp: Path, ages: dict | None = None) -> Path:
    raw = tmp / "raw"
    d = raw / "boneage-training-dataset"
    d.mkdir(parents=True)
    ages = AGES if ages is None else ages
    for k, i in enumerate(ages):
        Image.fromarray(_img(k)).save(d / f"{i}.png")
    Image.open(d / "1377.png").save(d / "1383.png", compress_level=1)        # the same radiograph under a second id
    rows = ["id,boneage,male"] + [f"{i},{v},{'True' if k % 2 else 'False'}" for k, (i, v) in enumerate(ages.items())]
    (raw / "train.csv").write_text("\n".join(rows) + "\n")
    return raw


def _entry(**args) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({"expected_records": len(AGES), "workers": 1, **args})
    return e


def _run(raw: Path, entry: dict | None = None):
    st = Counter()
    recs = list(iter_dataset(entry or _entry(), raw, raw.parent / "work", st, source="raw"))
    return {Path(r["relpath"]).stem: r for r in recs}, st


def test_bins_at_the_edges_and_records(tmp_path):
    by, st = _run(make_raw(tmp_path))
    got = {i: r["labels"] for i, r in by.items()}
    assert got == {"1377": ["0-23"], "1378": ["24-47"], "1379": ["168-191"], "1380": ["192+"], "1381": ["192+"],
                   "1382": ["0-23"], "1383": ["120-143"]}
    assert by["1381"]["bone_age_months"] == 228 and by["1377"]["relpath"] == "boneage-training-dataset/1377.png"
    assert {r["official_split"] for r in by.values()} == {"train"} and not st.get("invalid_records")
    assert "male" not in by["1378"] and st["records:192+"] == 2


def test_near_duplicate_groups(tmp_path):
    by, st = _run(make_raw(tmp_path))
    assert by["1377"]["group"] == by["1383"]["group"] == "boneage-training-dataset/1377.png"
    assert by["1377"]["split"] == by["1383"]["split"]
    assert len({r["group"] for r in by.values()}) == 6 and st["near_dup_pairs"] == 1
    assert st["images_in_shared_groups"] == 2


@pytest.mark.parametrize("name", ["boneage-validation-dataset", "Bone Age Test Set", "validation.csv"])
def test_validation_or_test_material_raises_before_listing(tmp_path, name):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / name).mkdir()                         # no training folder at all: the guard comes first
    with pytest.raises(AdapterError, match="validation/test"):
        _run(raw)


@pytest.mark.parametrize("damage", ["missing_png", "extra_png", "bad_age", "count", "bad_file"])
def test_layout_drift_raises(tmp_path, damage):
    raw = make_raw(tmp_path)
    d = raw / "boneage-training-dataset"
    entry = _entry()
    if damage == "missing_png":
        (d / "1380.png").unlink()
    elif damage == "extra_png":
        Image.fromarray(_img(99)).save(d / "9999.png")
    elif damage == "bad_age":
        (raw / "train.csv").write_text("id,boneage,male\n" + "\n".join(f"{i},{'12.5' if i == '1378' else v},True"
                                                                        for i, v in AGES.items()) + "\n")
    elif damage == "count":
        entry = _entry(expected_records=len(AGES) + 1)
    else:
        (d / "Thumbs.db").write_bytes(b"x")
    with pytest.raises(AdapterError):
        _run(raw, entry)


def test_bin_table_rejects_gaps_and_overlaps():
    assert m.to_bin(47, m.bin_table({"a": [0, 23], "b": [24, 10000]})) == "b"
    for bins in ({"a": [0, 23], "b": [25, 10000]}, {"a": [0, 23], "b": [23, 10000]}, {"a": [1, 23], "b": [24, 99]}):
        with pytest.raises(AdapterError):
            m.bin_table(bins)


def test_no_usable_split_reads_nothing(tmp_path):
    e = _entry()
    e["split"]["use"] = ["val"]
    raw = tmp_path / "raw"
    raw.mkdir()
    by, st = _run(raw, e)
    assert not by and st["skipped_split:train"] == 1


def test_registry_entry():
    a = ENTRY["adapter_args"]
    assert ENTRY["adapter"] == "custom" and ENTRY["split"]["use"] == ["train"]
    table = m.bin_table(a["bins"])
    assert table[0][0] == 0 and table[-1][1] >= 228 and len(table) == 9
    assert {lab["native"] for lab in ENTRY["labels"]} == set(a["bins"])
    assert a["images"] == "boneage-training-dataset" and a["label_csv"] == "train.csv" and a["label_column"] == "boneage"
    assert a["expected_records"] == 12611 and 0 < a["near_dup_max_dist"] < 0.154
    assert not a["status"].startswith(("PROPOSED", "PENDING"))
