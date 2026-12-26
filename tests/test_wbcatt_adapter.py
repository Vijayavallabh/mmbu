"""wbcatt adapter on a synthetic table and a synthetic image cache of pbc_acevedo2020 (no real data)."""
import json

import pytest
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, iter_dataset
from data_engine.compact import build, verify
from data_engine.registry.ledger import load_entries

IDS = {"wbcatt_nucleus_shape": "nucleus_shape", "wbcatt_granule_type": "granule_type",
       "wbcatt_granule_color": "granule_colour"}
ROWS = [(f"BNE_{i}.jpg", "neutrophil", "unsegmented-band", "small", "pink") for i in range(30)] + \
       [(f"EO_{i}.jpg", "eosinophil", "segmented-bilobed", "round", "red") for i in range(30)]
ROOT = "PBC_dataset_normal_DIB"


@pytest.fixture
def data(tmp_path, monkeypatch):
    """(entries, raw folder, write): the cache holds every listed image and one that the training list does not name."""
    monkeypatch.setenv("MMBU_COMPACT_ROOT", str(tmp_path / "compact"))
    entries = load_entries()
    pbc, cache, raw = entries["pbc_acevedo2020"], tmp_path / "compact/pbc_acevedo2020", tmp_path / "raw/pbc_acevedo2020"
    (cache / "images").mkdir(parents=True)
    (raw / "_downloads").mkdir(parents=True)
    split_of = Context(pbc, raw, raw, dict(pbc["adapter_args"])).assign
    recs = []
    for i, (cls, name) in enumerate([(r[1], r[0]) for r in ROWS] + [("monocyte", "MO_1.jpg")]):
        rel = f"{ROOT}/{cls}/{name}"
        Image.new("RGB", (36, 37), (4 * i, 90, 120)).save(cache / f"images/{i}.jpg")
        recs.append({"dataset_id": "pbc_acevedo2020", "image": f"images/{i}.jpg", "relpath": rel, "group": rel,
                     "official_split": "train", "split": split_of(rel), "labels": [cls], "size": [36, 37]})

    def write(records=recs, rows=ROWS):
        (cache / "manifest.json").write_text("{}")
        (cache / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
        (raw / "_downloads/pbc_attr_v1_train.csv").write_text(
            "img_name,label,nucleus_shape,granule_type,granule_colour,path\n" +
            "".join(f"{n},{c.capitalize()},{s},{t},{g},{ROOT}/{c}/{n}\n" for n, c, s, t, g in rows))
        for eid in IDS:
            entries[eid]["adapter_args"]["expected_rows"] = len(rows)
    write()
    return entries, raw, write, recs


@pytest.mark.parametrize("eid", sorted(IDS))
def test_join_labels_and_holdout(data, eid):
    entries, raw, _, cached = data
    assert entries[eid]["adapter_args"]["label_col"] == IDS[eid]
    recs = list(iter_dataset(entries[eid], raw, source="raw"))
    side = {r["relpath"]: (r["group"], r["split"]) for r in cached}
    assert [r["relpath"] for r in recs] == [f"{ROOT}/{r[1]}/{r[0]}" for r in ROWS]          # MO_1 is not listed
    assert all((r["group"], r["split"]) == side[r["relpath"]] for r in recs)
    assert {r["split"] for r in recs} == {"train", "holdout"}
    col = 2 + list(IDS).index(eid)
    assert [r["labels"] for r in recs] == [[r[col]] for r in ROWS]


def test_cache_builds_and_verifies(data):
    entries, raw, _, _ = data
    e = entries["wbcatt_nucleus_shape"]
    assert build(e, raw, workers=1)["records"] == len(ROWS)
    assert verify(e, raw)["ok"]


def test_missing_image_raises(data):
    entries, raw, write, recs = data
    write(records=recs[1:])
    with pytest.raises(AdapterError, match="not in the cache"):
        list(iter_dataset(entries["wbcatt_granule_type"], raw, source="raw"))


def test_image_twice_raises(data):
    entries, raw, write, recs = data
    write(records=recs + [recs[0]])
    with pytest.raises(AdapterError, match="twice in the cache"):
        list(iter_dataset(entries["wbcatt_granule_type"], raw, source="raw"))
    write(rows=ROWS + ROWS[:1])
    with pytest.raises(AdapterError, match="twice in the table"):
        list(iter_dataset(entries["wbcatt_granule_type"], raw, source="raw"))


def test_other_path_row_count_and_split_raise(data):
    entries, raw, write, recs = data
    e = entries["wbcatt_granule_color"]
    write(records=[{**recs[0], "relpath": f"{ROOT}/basophil/BNE_0.jpg"}] + recs[1:])
    with pytest.raises(AdapterError, match="in the table"):
        list(iter_dataset(e, raw, source="raw"))
    write(records=[{**r, "split": "train"} for r in recs])
    with pytest.raises(AdapterError, match="is holdout here"):
        list(iter_dataset(e, raw, source="raw"))
    write()
    e["adapter_args"]["expected_rows"] += 1
    with pytest.raises(AdapterError, match="rows in"):
        list(iter_dataset(e, raw, source="raw"))
