"""MHSMA (mhsma_acrosome / _head / _vacuole / _tail): the adapter on a synthetic release (blob, shape, value and count
checks, crops written losslessly, near-duplicate groups shared by the four label spaces, the never_open guard decided
before any array is read), the registry entries, and the real training arrays when they are on disk."""
import copy
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset, raw_available
from data_engine.adapters.custom import mhsma as M
from data_engine.registry.ledger import DATASETS

MODES = ("acrosome", "head", "vacuole", "tail")
E = {m: yaml.safe_load((DATASETS / f"mhsma_{m}.yaml").read_text()) for m in MODES}
RAW = Path("/home/prachh/work/mmbu/raw/mhsma")
N, SIDE = 12, 32


def _blob(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _crops(seed: int = 0) -> np.ndarray:
    """N synthetic grey crops: a dark ellipse ('head') at a random position and size on a noisy, striped grey background,
    each cut from a canvas 2 px larger than the crop; crop 5 is crop 2's canvas cut 1 px further right (a re-crop), crop 9
    is crop 7 itself."""
    rng = np.random.default_rng(seed)
    side = SIDE + 2
    yy, xx = np.mgrid[0:side, 0:side]
    canvases = []
    for i in range(N):
        cy, cx = rng.uniform(9, 25, 2)
        ry, rx = rng.uniform(3, 7, 2)
        img = 128 + rng.normal(0, 12, (side, side))
        img[((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1] -= 70
        img += 25 * np.sin(xx / rng.uniform(2, 6) + rng.uniform(0, 6))
        canvases.append(np.clip(img, 0, 255).astype(np.uint8))
    out = [c[1:SIDE + 1, 1:SIDE + 1] for c in canvases]
    out[5] = canvases[2][1:SIDE + 1, 2:SIDE + 2]
    out[9] = out[7].copy()
    return np.stack(out)


def make_raw(tmp_path: Path, y_values=None) -> tuple[Path, dict]:
    raw = tmp_path / "raw" / "mhsma"
    dl = raw / "_downloads"
    dl.mkdir(parents=True)
    np.save(dl / "x_128_train.npy", _crops())
    ys = {m: np.array(y_values if y_values is not None else [i % 2 for i in range(N)], dtype=np.uint8) for m in MODES}
    ys["tail"] = np.array([1 if i in (3, 4) else 0 for i in range(N)], dtype=np.uint8)
    for m, y in ys.items():
        np.save(dl / f"y_{m}_train.npy", y)
    blobs = {p.name: _blob(p.read_bytes()) for p in dl.iterdir()}
    return raw, blobs


def _entry(mode: str, blobs: dict, ys: dict | None = None, **args) -> dict:
    e = copy.deepcopy(E[mode])
    counts = ys or ({"0": 10, "1": 2} if mode == "tail" else {"0": 6, "1": 6})
    e["adapter_args"].update({"shape": [N, SIDE, SIDE], "expected_counts": {"train": counts},
                              "git_blob_sha1": {"x_128_train.npy": blobs["x_128_train.npy"],
                                                f"y_{mode}_train.npy": blobs[f"y_{mode}_train.npy"]},
                              "near_dup": {"res": SIDE, "max_shift": 4, "min_score": 0.9}, **args})
    return e


def _run(raw: Path, entry: dict):
    st = Counter()
    recs = list(iter_dataset(entry, raw, raw.parent / "work", st, source="raw"))
    return {r["index"]: r for r in recs}, st


def test_records_crops_labels_and_shared_groups(tmp_path):
    raw, blobs = make_raw(tmp_path)
    x = np.load(raw / "_downloads" / "x_128_train.npy")
    runs = {m: _run(raw, _entry(m, blobs)) for m in MODES}
    by, st = runs["acrosome"]
    assert sorted(by) == list(range(N)) and st["records"] == N
    r = by[3]
    assert r["relpath"] == "_downloads/x_128_train.npy#0003" and r["official_split"] == "train"
    assert r["labels"] == ["1"] and r["size"] == [SIDE, SIDE] and not r["boxes"]
    im = Image.open(r["image"])
    assert im.mode == "L" and np.array_equal(np.asarray(im), x[3])          # lossless crop
    assert Path(r["image"]).parent == raw / "_derived" / "crops"
    assert by[5]["group"] == by[2]["group"] == by[2]["relpath"]             # shifted re-crop joins its original
    assert by[9]["group"] == by[7]["group"] == by[7]["relpath"]             # exact copy
    assert st["near_dup_pairs"] >= 2 and st["near_dup_largest_cluster"] >= 2
    tail = runs["tail"][0]
    assert [i for i, t in tail.items() if t["labels"] == ["1"]] == [3, 4]
    for m in MODES:                                                        # one side per crop in all four entries
        assert {i: (t["group"], t["split"]) for i, t in runs[m][0].items()} == \
            {i: (t["group"], t["split"]) for i, t in by.items()}
    assert (raw / "_derived" / "near_dup_xcorr.json").is_file()


def test_existing_crop_is_rewritten_when_it_differs(tmp_path):
    raw, blobs = make_raw(tmp_path)
    _run(raw, _entry("head", blobs))
    crop = raw / "_derived" / "crops" / "0004.png"
    Image.fromarray(np.zeros((SIDE, SIDE), np.uint8)).save(crop)
    by, _ = _run(raw, _entry("head", blobs))
    assert np.array_equal(np.asarray(Image.open(crop)), np.load(raw / "_downloads" / "x_128_train.npy")[4])


@pytest.mark.parametrize("damage", ["blob", "value", "count", "shape", "labels"])
def test_drift_raises(tmp_path, damage):
    raw, blobs = make_raw(tmp_path)
    kw = {}
    if damage == "blob":
        blobs = {**blobs, "y_acrosome_train.npy": "0" * 40}
    elif damage == "value":
        y = np.array([2] + [i % 2 for i in range(1, N)], dtype=np.uint8)
        np.save(raw / "_downloads" / "y_acrosome_train.npy", y)
        blobs = {**blobs, "y_acrosome_train.npy": _blob((raw / "_downloads" / "y_acrosome_train.npy").read_bytes())}
    elif damage == "count":
        kw["ys"] = {"0": 7, "1": 5}
    elif damage == "shape":
        kw["shape"] = [N, SIDE, SIDE + 1]
    else:
        kw["label_values"] = {"0": "0", "1": "abnormal"}
    with pytest.raises(AdapterError):
        _run(raw, _entry("acrosome", blobs, **kw))


@pytest.mark.parametrize("name", ["_downloads/x_128_valid.npy", "_downloads/y_head_test.npy", "elsewhere/x_64_test.npy"])
def test_validation_or_test_array_on_disk_raises_before_reading(tmp_path, name):
    raw, blobs = make_raw(tmp_path)
    (raw / "_downloads" / "x_128_train.npy").write_bytes(b"not an array")   # never read: the guard fires first
    (raw / name).parent.mkdir(parents=True, exist_ok=True)
    (raw / name).write_bytes(b"")
    with pytest.raises(AdapterError, match="validation / test"):
        _run(raw, _entry("acrosome", blobs))


def test_no_usable_split_reads_nothing(tmp_path):
    raw, blobs = make_raw(tmp_path)
    (raw / "_downloads" / "x_128_train.npy").write_bytes(b"not an array")
    e = _entry("vacuole", blobs)
    e["split"]["use"] = ["val"]
    by, st = _run(raw, e)
    assert not by and st["skipped_split:train"] == 1


def test_git_blob_sha1_matches_git():
    p = Path(__file__)
    assert M.git_blob_sha1(p) == _blob(p.read_bytes())


def test_registry_entries():
    first = E["acrosome"]["adapter_args"]
    total = Counter()
    for m, e in E.items():
        a = e["adapter_args"]
        assert e["adapter"] == "custom" and e["source"]["download_group"] == "mhsma" and e["split"]["use"] == ["train"]
        assert a["mode"] == m and a["labels_file"] == f"_downloads/y_{m}_train.npy" and a["status"].startswith("WRITTEN")
        assert "HOLDOUT_TBD" not in a["status"]
        assert {lab["native"] for lab in e["labels"]} == set(a["label_values"].values()) == {"0", "1"}
        for key in ("images", "shape", "near_dup", "holdout_frac", "never_open", "label_values"):
            assert a[key] == first[key], (m, key)                          # one image set, one holdout
        assert a["git_blob_sha1"]["x_128_train.npy"] == first["git_blob_sha1"]["x_128_train.npy"]
        refs = {r["filename"]: r for r in e["source"]["download"]}
        assert set(refs) == {"x_128_train.npy", f"y_{m}_train.npy"}
        for name, blob in a["git_blob_sha1"].items():                      # the pinned blob ids of the download refs
            assert blob in refs[name]["note"], (m, name)
        assert sum(a["expected_counts"]["train"].values()) == 1000
        total[m] = a["expected_counts"]["train"]["1"]
    assert dict(total) == {"acrosome": 301, "head": 273, "vacuole": 170, "tail": 46}


@pytest.mark.skipif(not raw_available(RAW) or not (RAW / "_downloads" / "x_128_train.npy").is_file(),
                    reason="MHSMA raw not on disk")
def test_real_arrays_counts_and_groups():
    st = Counter()
    runs = {m: {r["index"]: r for r in iter_dataset(E[m], RAW, None, st, source="raw")} for m in MODES}
    for m, by in runs.items():
        assert len(by) == 1000
        want = {str(k): v for k, v in E[m]["adapter_args"]["expected_counts"]["train"].items()}
        assert dict(Counter(r["labels"][0] for r in by.values())) == want
        assert {i: r["split"] for i, r in by.items()} == {i: r["split"] for i, r in runs["acrosome"].items()}
    by = runs["acrosome"]
    assert len({r["group"] for r in by.values()}) == 932
    assert Counter(r["split"] for r in by.values()) == {"train": 939, "holdout": 61}
    for a, b in ((422, 844), (835, 991), (757, 840)):                       # re-crops and same-pose copies
        assert by[a]["group"] == by[b]["group"]
