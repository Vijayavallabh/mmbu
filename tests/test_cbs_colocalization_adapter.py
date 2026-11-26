"""CBS colocalization adapter: the registry entry agrees with the module; a synthetic tree of the three colour-pair sets
gives one record per image with the simulation number as group; exclude_cases (from the hash sweep) and name guards
work; the sweep's crop plan covers whole image, grids and dense crops. While the raw download is on disk, the 30 real
files are checked too."""
import copy
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset, raw_available
from data_engine.adapters.custom import cbs_colocalization as m
from data_engine.download import raw_dir

ENTRY = yaml.safe_load((Path(__file__).resolve().parents[1] /
                        "data_engine/registry/datasets/cbs_colocalization.yaml").read_text())


def _entry(**args):
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update(args)
    e["adapter_args"] = {k: v for k, v in e["adapter_args"].items() if v is not None}
    return e


def _tree(root: Path, pairs=("RG", "RB", "GB"), n=10):
    rng = np.random.default_rng(0)
    for pair in pairs:
        for i in range(1, n + 1):
            a = np.zeros((32, 32, 3), np.uint8)
            for c in pair:
                a[..., "RGB".index(c)] = rng.integers(0, 255, (32, 32))
            p = root / f"CBS001{pair}M-CBS010{pair}M" / f"CBS{i:03d}{pair}M.tiff"
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(a).save(p)
    (root / "CBS001RGM-CBS010RGM" / "notes.tiff").write_bytes(b"x")


def test_registry_entry_matches_module():
    a = ENTRY["adapter_args"]
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "cbs_colocalization"
    natives = {lab["native"] for lab in ENTRY["labels"]}
    assert set(a["label_values"].values()) == natives and len(natives) == 10
    assert a["holdout_frac"] == 0.0 and ENTRY["split"]["use"] == ["train"]
    assert a["expected_files"] == 30


def test_records_groups_and_exclusion(tmp_path):
    _tree(tmp_path)
    stats = Counter()
    recs = list(iter_dataset(_entry(expected_files=None, exclude_cases=None), tmp_path, tmp_path / "w", stats, source="raw"))
    assert len(recs) == 30 and stats["skip:unmatched_name"] == 1
    assert {r["split"] for r in recs} == {"train"} and {r["official_split"] for r in recs} == {"train"}
    by = {r["relpath"]: r for r in recs}
    r = by["CBS001RBM-CBS010RBM/CBS007RBM.tiff"]
    assert r["labels"] == ["60%"] and r["group"] == "007" and r["colour_pair"] == "RB"
    assert Counter(r["group"] for r in recs) == Counter({f"{i:03d}": 3 for i in range(1, 11)})
    recs = list(iter_dataset(_entry(expected_files=None, exclude_cases=["3", "010"]), tmp_path, tmp_path / "w",
                             Counter(), source="raw"))
    assert len(recs) == 24 and not {"003", "010"} & {r["group"] for r in recs}


def test_guards(tmp_path):
    _tree(tmp_path, pairs=("RG",))
    with pytest.raises(AdapterError, match="expected_files"):
        list(iter_dataset(_entry(expected_files=30), tmp_path, tmp_path / "w", Counter(), source="raw"))
    lv = dict(ENTRY["adapter_args"]["label_values"])
    lv.pop("010")
    with pytest.raises(AdapterError, match="registry natives"):
        list(iter_dataset(_entry(expected_files=None, label_values=lv), tmp_path, tmp_path / "w", Counter(), source="raw"))


def test_crop_plan():
    boxes = m.crop_boxes(1024, 1024)
    kinds = Counter(k for k, *_ in boxes)
    assert kinds["whole"] == 1 and kinds["grid2"] == 4 and kinds["grid4"] == 16
    assert kinds["crop128"] == 57 * 57 and kinds["crop768"] == 16
    assert all(x + s <= 1024 and y + s <= 1024 for _, x, y, s in boxes)
    a = np.arange(12).reshape(3, 4)
    assert {m.orient(a, o).tobytes() for o in m.ORIENTATIONS}.__len__() == 8


@pytest.mark.skipif(not raw_available(raw_dir(ENTRY)), reason="raw CBS download not on disk")
def test_real_download():
    stats = Counter()
    recs = list(iter_dataset(_entry(exclude_cases=None, expected_files=30), raw_dir(ENTRY), None, stats, source="raw"))
    assert len(recs) == 30 and all(r["size"] == [1024, 1024] for r in recs)


def test_registry_excludes_every_case_after_the_sweep():
    assert sorted(ENTRY["adapter_args"]["exclude_cases"]) == [f"{i:03d}" for i in range(1, 11)]
