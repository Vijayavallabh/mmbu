"""CADICA adapter: box-row parsing, keyframe subsampling per label multiset, the layout guards (lesion lists, keyframe
lists vs groundtruth files), patient groups on a synthetic release, and the registry entry."""
import copy
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import cadica as m
from data_engine.registry.ledger import DATASETS

E = yaml.safe_load((DATASETS / "cadica_stenosis_grade.yaml").read_text())
NATIVES = ["p0_20", "p20_50", "p50_70", "p70_90", "p90_98", "p99", "p100"]
LABELS = {n: n for n in NATIVES}


def test_parse_boxes(tmp_path):
    p = tmp_path / "b.txt"
    p.write_bytes(b"257 123 42 55 p0_20\r\n10 20 30 40 p100\r\n")
    assert m.parse_boxes(p, LABELS, 512, 512) == ([[257.0, 123.0, 42.0, 55.0], [10.0, 20.0, 30.0, 40.0]], ["p0_20", "p100"])
    for bad in ("257 123 42 p0_20", "1.5 2 3 4 p99", "500 10 20 20 p99", "1 2 3 4 p30_40", "1 2 0 4 p99"):
        p.write_text(bad + "\n")
        with pytest.raises(AdapterError):
            m.parse_boxes(p, LABELS, 512, 512)


def test_subsample_per_label_multiset():
    kfs = [(f"k{i}", [[0, 0, 1, 1]], ["p0_20"]) for i in range(9)] + [("x0", [[0, 0, 1, 1]] * 2, ["p99", "p0_20"])]
    kept = m.subsample(kfs, 4)
    assert [k for k, _, _ in kept] == ["k0", "k3", "k5", "k8", "x0"]          # round(linspace(0, 8, 4)) = 0, 3, 5, 8
    assert m.subsample(kfs, 0) == kfs and len(m.subsample(kfs[:3], 4)) == 3


def _frame(path: Path, seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.random.default_rng(seed).integers(0, 255, (512, 512), dtype=np.uint8)).save(path)


def make_raw(tmp: Path) -> Path:
    root = tmp / "raw" / "CADICA" / "selectedVideos"
    for p, lesion, clean in (("p1", ["v1"], ["v2"]), ("p2", ["v3"], [])):
        (root / p).mkdir(parents=True)
        (root / p / "lesionVideos.txt").write_text("\r\n".join(lesion) + "\r\n")
        (root / p / "nonlesionVideos.txt").write_text("\r\n".join(clean) + ("\r\n" if clean else ""))
        for v in lesion + clean:
            stem = f"{p}_{v}"
            n = 6 if v == "v1" else 2
            kfs = [f"{stem}_{i:05d}" for i in range(1, n + 1)]
            (root / p / v / f"{stem}_selectedFrames.txt").parent.mkdir(parents=True, exist_ok=True)
            (root / p / v / f"{stem}_selectedFrames.txt").write_text("\r\n".join(kfs) + "\r\n")
            for i, k in enumerate(kfs):
                _frame(root / p / v / "input" / f"{k}.png", i)
                if v in lesion:
                    rows = ["100 100 20 30 p50_70"] + (["300 200 10 10 p99"] if (v == "v1" and i >= 4) else [])
                    (root / p / v / "groundtruth").mkdir(exist_ok=True)
                    (root / p / v / "groundtruth" / f"{k}.txt").write_text("\r\n".join(rows) + "\r\n")
            (root / p / v / "input" / f"{stem}_00099.png").write_bytes(b"not a keyframe: never opened")
    return tmp / "raw"


def _entry(**args) -> dict:
    e = copy.deepcopy(E)
    e["adapter_args"].update(args)
    return e


def test_records_and_patient_groups(tmp_path):
    raw = make_raw(tmp_path)
    st = Counter()
    recs = list(iter_dataset(_entry(keyframes_per_config=2), raw, tmp_path / "work", st, source="raw"))
    # p1 v1: 4 keyframes with {p50_70} -> 2 kept (first, last), 2 with {p50_70, p99} -> both; p2 v3: 2 -> 2
    assert [(r["video"], r["frame"]) for r in recs] == [("p1_v1", 1), ("p1_v1", 4), ("p1_v1", 5), ("p1_v1", 6),
                                                         ("p2_v3", 1), ("p2_v3", 2)]
    assert {r["group"] for r in recs} == {"p1", "p2"} and {r["official_split"] for r in recs} == {"train"}
    r = recs[2]
    assert r["box_labels"] == ["p50_70", "p99"] and r["boxes"][1] == [300.0, 200.0, 10.0, 10.0] and r["size"] == [512, 512]
    assert st["skip:keyframe_subsample"] == 2 and st["keyframes_without_lesion"] == 2 and st["boxes"] == 8
    assert all(r["relpath"].startswith("CADICA/selectedVideos/") for r in recs)


def test_layout_guards(tmp_path):
    raw = make_raw(tmp_path)
    root = raw / "CADICA" / "selectedVideos"
    (root / "p1" / "v2" / "groundtruth").mkdir()                      # a non-lesion video with ground truth
    with pytest.raises(AdapterError, match="non-lesion"):
        list(iter_dataset(_entry(), raw, tmp_path / "work", Counter(), source="raw"))
    (root / "p1" / "v2" / "groundtruth").rmdir()
    (root / "p2" / "v3" / "groundtruth" / "p2_v3_00002.txt").unlink()  # keyframe list and box files disagree
    with pytest.raises(AdapterError, match="differ from the keyframe list"):
        list(iter_dataset(_entry(), raw, tmp_path / "work", Counter(), source="raw"))
    (root / "p2" / "nonlesionVideos.txt").write_text("v3\n")            # a video on both lists
    with pytest.raises(AdapterError, match="partition"):
        list(iter_dataset(_entry(), raw, tmp_path / "work", Counter(), source="raw"))


def test_registry_entry():
    assert [lab["native"] for lab in E["labels"]] == NATIVES
    a = E["adapter_args"]
    assert a["label_values"] == LABELS and a["keyframes_per_config"] == 4 and a["root"] == "CADICA/selectedVideos"
    assert "group_from" not in a and not str(a["status"]).startswith("PROPOSED")
    assert E["split"]["group_key"] == "patient_id" and E["split"]["use"] == ["train"]
    assert E["metadata"]["submodality"] == "fluoroscopy" and E["source"]["download_group"] == "cadica"
