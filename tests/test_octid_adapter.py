"""OCTID adapter (octid_diagnosis, octid_layers): class-folder checks, the Caserel MAT reader (matching struct, display
frame -> image mapping, crop, band painting, crossings), layout drift, the registry entries and the fetch_config group;
real-data checks when the extracted files are on disk."""
import copy
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import scipy.io as sio
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset, raw_available
from data_engine.adapters.custom import octid as m
from data_engine.download import _extract_cfg, raw_dir
from data_engine.registry.ledger import DATASETS

IDS = ("octid_diagnosis", "octid_layers")
E = {k: yaml.safe_load((DATASETS / f"{k}.yaml").read_text()) for k in IDS}
CLASSES = {"NORMAL": {"folder": "NORMAL", "prefix": "NORMAL", "expected": 2}, "MH": {"folder": "MH", "prefix": "MH",
                                                                                     "expected": 1}}
BOUNDARIES = ["ilm", "nflgcl", "iplinl", "inlopl", "oplonl", "isos", "rpe"]
ROWS = {"ilm": 2, "nflgcl": 3, "iplinl": 4, "inlopl": 5, "oplonl": 6, "isos": 8, "rpe": 10}   # display rows (1-based)
W, H = 40, 30                                        # fixture B-scan; crop rows 3-26, columns 5-36 (1-based), scale 0.5
NAME = "scan 1 - Copy.jpeg"


def _scan(path: Path) -> None:
    rng = np.random.default_rng(0)
    Image.fromarray(rng.integers(0, 255, (H, W, 3), dtype=np.uint8)).save(path, format="JPEG")


def _layers(rows: dict, cross: bool = False) -> np.ndarray:
    """Caserel-style paths: down the left padded column, across the 16 interior display columns, down the right one."""
    dt = [("pathX", "O"), ("pathY", "O"), ("path", "O"), ("pathXmean", "O"), ("name", "O")]
    arr = np.zeros((len(rows),), dtype=dt)
    for k, (name, r) in enumerate(rows.items()):
        inner = [r] * 16
        if cross and name == "nflgcl":
            inner[:4] = [1] * 4                      # above the ILM (row 2) in display columns 2-5
        px = list(range(1, r + 1)) + inner + list(range(r, 13))
        py = [1] * r + list(range(2, 18)) + [18] * (13 - r)
        arr[k] = (np.array(px, float), np.array(py, float), np.zeros(len(px)), float(np.mean(px)), name)
    return arr


def _mat(path: Path, image_name: str = NAME, rows=ROWS, cross=False, xrange=(5, 37), names=None) -> None:
    dt = [("imagePath", "O"), ("retinalLayers", "O"), ("params", "O")]
    il = np.zeros((2,), dtype=dt)
    params = {"isResize": np.array([1.0, 0.5]), "yrange": np.arange(3, 27), "xrange": np.arange(*xrange)}
    layers = _layers(rows, cross)
    other = image_name.replace(" - Copy", "")
    il[0] = (f"C:\\Users\\grader\\Data\\{image_name}", layers, params)
    il[1] = (f"C:\\Users\\grader\\Data\\{other}", layers, params)
    if names is not None:
        il[0] = (f"C:\\Users\\grader\\Data\\{names[0]}", layers, params)
        il[1] = (f"C:\\Users\\grader\\Data\\{names[1]}", layers, params)
    sio.savemat(path, {"imageLayer": il})


def make_raw(tmp: Path) -> Path:
    raw = tmp / "raw"
    for folder, stems in {"NORMAL": ["NORMAL1", "NORMAL2"], "MH": ["MH1"]}.items():
        (raw / folder).mkdir(parents=True)
        for s in stems:
            _scan(raw / folder / f"{s}.jpeg")
        for extra in m.EXTRA_FILES:
            (raw / folder / extra).write_text("x")
    seg = raw / "manual_segmentation"
    seg.mkdir()
    _scan(seg / NAME)
    _mat(seg / (NAME + m.MAT_SUFFIX))
    for extra in m.EXTRA_FILES:
        (seg / extra).write_text("x")
    return raw


def entry(kind: str, **over) -> dict:
    e = copy.deepcopy(E[kind])
    if kind == "octid_diagnosis":
        e["adapter_args"]["classes"] = CLASSES
    else:
        e["adapter_args"]["expected_images"] = 1
    e["adapter_args"].update(over)
    return e


def run(raw: Path, kind: str, **over):
    stats = Counter()
    return list(iter_dataset(entry(kind, **over), raw, raw.parent / "work", stats, source="raw")), stats


def test_diagnosis_records(tmp_path):
    raw = make_raw(tmp_path)
    recs, st = run(raw, "octid_diagnosis")
    assert [(r["relpath"], r["labels"]) for r in recs] == [("NORMAL/NORMAL1.jpeg", ["NORMAL"]),
                                                          ("NORMAL/NORMAL2.jpeg", ["NORMAL"]), ("MH/MH1.jpeg", ["MH"])]
    assert all(r["split"] == "train" and r["official_split"] == "train" and r["size"] == [W, H] for r in recs)
    assert len({r["group"] for r in recs}) == 3 and st["class:NORMAL"] == 2 and st["class:MH"] == 1


@pytest.mark.parametrize("problem", ["extra_image", "missing_number", "stray_file", "no_folder"])
def test_diagnosis_layout_drift_raises(tmp_path, problem):
    raw = make_raw(tmp_path)
    if problem == "extra_image":
        _scan(raw / "MH" / "MH2.jpeg")
    elif problem == "missing_number":
        (raw / "NORMAL" / "NORMAL2.jpeg").rename(raw / "NORMAL" / "NORMAL3.jpeg")
    elif problem == "stray_file":
        (raw / "NORMAL" / "labels.csv").write_text("x")
    else:
        for p in (raw / "MH").iterdir():
            p.unlink()
        (raw / "MH").rmdir()
    with pytest.raises(AdapterError):
        run(raw, "octid_diagnosis")


def test_layers_crop_mapping_and_bands(tmp_path):
    raw = make_raw(tmp_path)
    recs, st = run(raw, "octid_layers")
    assert len(recs) == 1
    r = recs[0]
    bands = E["octid_layers"]["adapter_args"]["bands"]
    assert r["relpath"] == f"manual_segmentation/{NAME}" and r["size"] == [32, 24] and r["crop_box"] == [4, 2, 32, 24]
    assert r["labels"] == r["mask_labels"] == sorted(bands)
    assert r["mask_values"] == {str(k + 1): b for k, b in enumerate(bands)}
    with Image.open(r["mask"]) as im:
        lm = np.asarray(im)
    with Image.open(r["image"]) as im:
        assert im.size == (32, 24)
    # display row i -> crop row 2 i - 1.5: ilm 2.5, nflgcl 4.5, iplinl 6.5, inlopl 8.5, oplonl 10.5, isos 14.5, rpe 18.5
    col = lm[:, 10]
    assert list(col) == [0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 0, 0, 0, 0, 0]
    assert (lm == lm[:, :1]).all()                                    # flat boundaries: every column alike
    assert not any(k.startswith("reordered_columns") for k in st)
    # the crop is the raw scan's rows 2-25 / columns 4-35 (0-based), unchanged pixels
    with Image.open(raw / "manual_segmentation" / NAME) as im:
        src = np.asarray(im.convert("RGB"))
    with Image.open(r["image"]) as im:
        assert np.array_equal(np.asarray(im.convert("RGB")), src[2:26, 4:36])


def test_layers_crossing_boundaries_are_lifted(tmp_path):
    raw = make_raw(tmp_path)
    seg = raw / "manual_segmentation"
    _mat(seg / (NAME + m.MAT_SUFFIX), cross=True)
    recs, st = run(raw, "octid_layers")
    with Image.open(recs[0]["mask"]) as im:
        lm = np.asarray(im)
    assert st["reordered_columns:nflgcl"] > 0
    assert not (lm[:, 0] == 1).any()                                   # no NFL band where nflgcl lies above the ILM
    assert (lm[:, -1] == 1).sum() == 2


@pytest.mark.parametrize("problem", ["no_mat", "no_match", "two_match", "boundary", "frame", "stray"])
def test_layers_drift_raises(tmp_path, problem):
    raw = make_raw(tmp_path)
    seg = raw / "manual_segmentation"
    mat = seg / (NAME + m.MAT_SUFFIX)
    if problem == "no_mat":
        mat.unlink()
    elif problem == "no_match":
        _mat(mat, names=("other.jpeg", "another.jpeg"))
    elif problem == "two_match":
        _mat(mat, names=(NAME, NAME))
    elif problem == "boundary":
        _mat(mat, rows={k: v for k, v in ROWS.items() if k != "oplonl"})
    elif problem == "frame":
        _mat(mat, xrange=(5, 39))                                      # 34 columns would need a 19-column frame
    else:
        (seg / "notes.xlsx").write_text("x")
    with pytest.raises(AdapterError):
        run(raw, "octid_layers")


def test_registry_entries_and_fetch_config():
    d, s = E["octid_diagnosis"], E["octid_layers"]
    for e in (d, s):
        a = e["adapter_args"]
        assert e["adapter"] == "custom" and e["source"]["download_group"] == "octid" and e["split"]["use"] == ["train"]
        assert a["holdout_frac"] == 0 and e["split"]["group_key"] == "image" and e["license"]["tier"] == "A"
        assert e["license"]["url"] == "https://creativecommons.org/publicdomain/zero/1.0/"
        assert all(r["ref"].startswith("https://borealisdata.ca/api/access/dataset/:persistentId/versions/1.0?")
                   for r in e["source"]["download"])
    classes = d["adapter_args"]["classes"]
    assert {lab["native"] for lab in d["labels"]} == set(classes)
    assert {k: v["expected"] for k, v in classes.items()} == {"NORMAL": 206, "MH": 102, "AMRD": 55, "CSR": 102, "DR": 107}
    assert sorted(Path(r["filename"]).stem for r in d["source"]["download"]) == sorted(v["folder"] for v in
                                                                                       classes.values())
    a = s["adapter_args"]
    assert a["boundaries"] == BOUNDARIES and [lab["native"] for lab in s["labels"]] == a["bands"]
    assert a["bands"] == [f"{u}-{v}" for u, v in zip(a["boundaries"], a["boundaries"][1:])]
    assert [Path(r["filename"]).stem for r in s["source"]["download"]] == [a["folder"]] and a["expected_images"] == 25
    assert [t["type"] for t in s["tasks"]] == ["grounded_mask"]
    assert _extract_cfg("octid") == {"into_stem": True}


REAL = raw_dir(E["octid_diagnosis"])


@pytest.mark.skipif(not raw_available(REAL), reason="OCTID raw files not on disk")
def test_real_release_counts():
    recs = list(iter_dataset(E["octid_diagnosis"], REAL, None, Counter(), source="raw"))
    assert Counter(r["labels"][0] for r in recs) == {"NORMAL": 206, "MH": 102, "AMRD": 55, "CSR": 102, "DR": 107}
    st = Counter()
    seg = list(iter_dataset(E["octid_layers"], REAL, None, st, source="raw"))
    assert len(seg) == 25 and all(r["labels"] == sorted(E["octid_layers"]["adapter_args"]["bands"]) for r in seg)
