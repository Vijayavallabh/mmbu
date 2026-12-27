"""oral_epithelium_oscc adapter on synthetic files: excluded files, label conflicts over overlaps, groups over runs, guards."""
import copy
import json

import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import oral_epithelium_oscc as O
from data_engine.registry.ledger import DATASETS

ENTRY = yaml.safe_load((DATASETS / "oral_epithelium_oscc.yaml").read_text())
DIRS = {("Normal", "100x"): "First Set/100x Normal Oral Cavity Histopathological Images",
        ("OSCC", "100x"): "First Set/100x OSCC Histopathological Images",
        ("Normal", "400x"): "Second Set/400x Normal Oral Cavity Histopathological Images",
        ("OSCC", "400x"): "Second Set/400x OSCC Histopathological Images"}
FILES = ["Normal_100x_1", "Normal_100x_2", "Normal_100x_3", "Normal_100x_4", "OSCC_100x_1", "OSCC_100x_2", "OSCC_400x_1", "OSCC_400x_2",
         "Normal_400x_1"]


def put(raw, stem):
    label, mag, _ = stem.split("_")
    p = raw / DIRS[label, mag] / f"{stem}.jpg"
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (40, 30), (120, 60, 90)).save(p)


@pytest.fixture
def release(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    for s in FILES:
        put(raw, s)
    put(raw, "Normal_100x_72")                                   # byte-identical under both labels: in exclude_files
    links = {"overlap_links": [["Normal_100x_2.jpg", "OSCC_100x_1.jpg", 200], ["OSCC_100x_2.jpg", "OSCC_400x_1.jpg", 9],
                               ["OSCC_400x_1.jpg", "OSCC_400x_2.jpg", 500]],
             "run_links": [["Normal_100x_1.jpg", "Normal_100x_2.jpg", 3.0], ["Normal_100x_2.jpg", "Normal_100x_3.jpg", 4.0]]}
    (tmp_path / "links.json").write_text(json.dumps(links))
    monkeypatch.setattr(O, "FETCH_LISTS", tmp_path)
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update(links="links.json", expected_images=len(FILES), same_label_copies=["OSCC_400x_2.jpg"])
    return e, raw


def test_labels_conflicts_and_groups(release):
    entry, raw = release
    recs = {r["relpath"].rsplit("/", 1)[1][:-4]: r for r in iter_dataset(entry, raw, source="raw")}
    assert set(recs) == {"Normal_100x_1", "Normal_100x_3", "Normal_100x_4", "OSCC_100x_2", "OSCC_400x_1", "Normal_400x_1"}
    assert all(r["labels"] == [n.split("_")[0]] and r["size"] == [40, 30] for n, r in recs.items())
    g = {n: r["group"] for n, r in recs.items()}
    assert g["Normal_100x_1"] == g["Normal_100x_3"] != g["Normal_100x_4"]          # joined through the dropped image
    assert g["OSCC_100x_2"] == g["OSCC_400x_1"]                                     # one tissue at two magnifications


def test_unexpected_files_stop(release):
    entry, raw = release
    put(raw, "OSCC_100x_9")
    with pytest.raises(AdapterError):
        list(iter_dataset(entry, raw, source="raw"))
    (raw / DIRS["OSCC", "100x"] / "OSCC_100x_9.jpg").rename(raw / DIRS["OSCC", "100x"] / "Normal_100x_9.jpg")
    with pytest.raises(AdapterError):                                              # folder and name disagree
        list(iter_dataset(entry, raw, source="raw"))


def test_registered_links_match_the_file_list():
    a = ENTRY["adapter_args"]
    files = {f["path"].rsplit("/", 1)[1] for f in json.loads((DATASETS.parents[1] / "fetch_lists/oral_epithelium_oscc_files.json").read_text())["files"]}
    links = json.loads((DATASETS.parents[1] / "fetch_lists" / a["links"]).read_text())
    assert len(files) == a["expected_images"] and not files & set(a["exclude_files"])
    assert {n for k in ("overlap_links", "run_links") for x in links[k] for n in x[:2]} <= files
    pairs = {tuple(x[:2]) for x in links["overlap_links"]}
    assert {("Normal_100x_69.jpg", "OSCC_100x_350.jpg"), ("Normal_100x_70.jpg", "OSCC_100x_349.jpg"), ("Normal_100x_71.jpg", "OSCC_100x_348.jpg")} <= pairs
