"""LYSTO adapter: HDF5 patches + CSV counts, the central 267 px crop (the count ignores a 16 px border), official count bins,
slide groups from the 'organ' field, CSV/HDF5 agreement guards and the registry entry."""
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

h5py = pytest.importorskip("h5py")

from data_engine.adapters.core import AdapterError, Context, iter_dataset  # noqa: E402
from data_engine.adapters.custom import lysto as m  # noqa: E402

BINS = {"0": [0, 0], "1-5": [1, 5], "6-10": [6, 10], "11-20": [11, 20], "21-50": [21, 50], "51-200": [51, 200]}
ROWS = [(0, "breast_1"), (3, "breast_1"), (7, "colon_2"), (15, "prostate_12"), (70, "colon_2")]


def make_raw(tmp: Path, rows=ROWS, csv_rows=None) -> Path:
    raw = tmp / "raw"
    (raw / "_downloads").mkdir(parents=True)
    x = np.zeros((len(rows), 299, 299, 3), np.uint8)
    for k in range(len(rows)):
        x[k] = 200
        x[k, 16:283, 16:283] = (40 * k) % 250          # the central 267 x 267 px region differs from the border
    with h5py.File(raw / "_downloads/training.h5", "w") as f:
        f["x"] = x
        f["y"] = np.array([y for y, _ in rows], np.int32)
        f["organ"] = np.array([o.encode() for _, o in rows], dtype=object)
    lines = ["x,y,organ"] + [f"training_{k + 1}.png,{y},{o}" for k, (y, o) in enumerate(csv_rows or rows)]
    (raw / "_downloads/training_labels.csv").write_text("\n".join(lines) + "\n")
    return raw


def entry(**args) -> dict:
    a = {"h5": "_downloads/training.h5", "labels_csv": "_downloads/training_labels.csv", "bins": BINS, "border_px": 16,
         "jpeg_quality": 95, "expected_patches": len(ROWS), "expected_slides": 3}
    a.update(args)
    return {"id": "lysto_lymphocyte_count", "adapter": "custom", "adapter_args": a, "source": {"download_group": "lysto"},
            "split": {"official": {"train": "x"}, "use": ["train"]}, "labels": [{"native": k} for k in BINS]}


def test_bin_of():
    assert [m.bin_of(y, BINS) for y in (0, 1, 5, 6, 10, 11, 20, 21, 50, 51, 200)] == \
        ["0", "1-5", "1-5", "6-10", "6-10", "11-20", "11-20", "21-50", "21-50", "51-200", "51-200"]
    with pytest.raises(AdapterError):
        m.bin_of(201, BINS)


def test_records(tmp_path):
    raw = make_raw(tmp_path)
    st = Counter()
    recs = list(iter_dataset(entry(), raw, tmp_path / "w", st, source="raw"))
    assert len(recs) == 5 and st["slides"] == 3
    assert [r["labels"] for r in recs] == [["0"], ["1-5"], ["6-10"], ["11-20"], ["51-200"]]
    assert [r["count"] for r in recs] == [0, 3, 7, 15, 70]
    assert [r["group"] for r in recs] == ["breast_1", "breast_1", "colon_2", "prostate_12", "colon_2"]
    assert recs[3]["cancer_type"] == "prostate" and recs[0]["relpath"] == "_downloads/training.h5#training_1.png"
    side = Context(entry(), raw, raw, entry()["adapter_args"]).assign("colon_2")
    assert recs[2]["split"] == recs[4]["split"] == side            # core's hash keyed by the download group
    im = np.asarray(Image.open(recs[1]["image"]))
    assert im.shape == (267, 267, 3) and recs[1]["size"] == [267, 267]
    assert abs(int(im[0, 0, 0]) - 40) <= 2 and abs(int(im[-1, -1, 0]) - 40) <= 2   # border removed: only the centre is kept


@pytest.mark.parametrize("breakage", ["csv_count", "csv_organ", "slides", "bins", "columns"])
def test_guards(tmp_path, breakage):
    e = entry()
    if breakage == "csv_count":
        raw = make_raw(tmp_path, csv_rows=[(1, "breast_1")] + ROWS[1:])
    elif breakage == "csv_organ":
        raw = make_raw(tmp_path, csv_rows=[(0, "breast_2")] + ROWS[1:])
    else:
        raw = make_raw(tmp_path)
    if breakage == "slides":
        e = entry(expected_slides=43)
    elif breakage == "bins":
        e = entry(bins={k: v for k, v in BINS.items() if k != "0"})
    elif breakage == "columns":
        (raw / "_downloads/training_labels.csv").write_text("name,count,organ\ntraining_1.png,0,breast_1\n")
    with pytest.raises(AdapterError):
        list(iter_dataset(e, raw, tmp_path / "w", Counter(), source="raw"))


def test_registry_entry_agrees_with_the_module():
    from data_engine.registry.ledger import DATASETS
    e = yaml.safe_load((DATASETS / "lysto_lymphocyte_count.yaml").read_text())
    a = e["adapter_args"]
    assert e["adapter"] == "custom" and e["source"]["download_group"] == "lysto"
    assert set(a["bins"]) == {lab["native"] for lab in e["labels"]} == set(BINS) and a["bins"] == BINS
    assert a["border_px"] == 16 and a["expected_patches"] == 20000 and a["expected_slides"] == 43
    assert e["split"]["use"] == ["train"] and a["holdout_namespace"] is None
    counting = [t for t in e["tasks"] if t["type"] == "counting"][0]
    assert counting["objects"] == "positive lymphocytes" and counting["singular"] == "positive lymphocyte"
    assert "267 x 267" in e["question"]["context"] and not str(a["status"]).startswith("PROPOSED")
    assert all("test.h5" not in str(r["ref"]) for r in e["source"]["download"])
