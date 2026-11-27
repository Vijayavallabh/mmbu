"""FASSD adapter (data_engine/adapters/custom/fassd.py) and its isolated annotation converter (fassd_npy.py): the restricted
unpickler refuses crafted pickles without running them, the converter runs as a separate python -I process and checks the
dictionaries, the adapter reads only plain .npz masks; records (priority label map, boxes from each structure's own
mask), byte-identical copies and merged subject groups, layout guards and the registry entry."""
import copy
import pickle
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import numpy.lib.format as npy_format
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, iter_dataset
from data_engine.adapters.custom import fassd as m
from data_engine.adapters.custom import fassd_npy as conv
from data_engine.registry.ledger import DATASETS

ENTRY = yaml.safe_load((DATASETS / "fassd_fetal_abdomen.yaml").read_text())
W, H = 40, 30
NAMES = ["artery", "liver", "stomach", "vein"]


def _rect(x0, y0, x1, y1) -> np.ndarray:
    a = np.zeros((H, W), np.uint8)
    a[y0:y1, x0:x1] = 1
    return a


LIVER, VEIN, ARTERY, STOMACH = _rect(2, 2, 22, 14), _rect(18, 10, 30, 14), _rect(30, 20, 34, 24), _rect(5, 18, 15, 26)


def _write(raw: Path, stem: str, seed: int, structures: dict | None = None, grey: bool = False, image=None) -> None:
    """IMAGES/<stem>.png and ARRAY_FORMAT/<stem>.npy as in the release: the dict's image is the PNG in reversed channel
    order (or grey); masks uint8 0/1."""
    rng = np.random.default_rng(seed)
    png = rng.integers(0, 256, (H, W) if grey else (H, W, 3), dtype=np.uint8)
    (raw / "IMAGES").mkdir(parents=True, exist_ok=True)
    (raw / "ARRAY_FORMAT").mkdir(parents=True, exist_ok=True)
    Image.fromarray(png).save(raw / "IMAGES" / f"{stem}.png")
    st = structures if structures is not None else {"artery": ARTERY, "liver": LIVER, "stomach": STOMACH, "vein": VEIN}
    emb = image if image is not None else (png if grey else png[..., ::-1].copy())
    np.save(raw / "ARRAY_FORMAT" / f"{stem}.npy", np.array({"image": emb, "structures": st}, dtype=object),
            allow_pickle=True)                       # writing our own synthetic file; the adapter never loads it this way


def make_raw(tmp: Path) -> Path:
    raw = tmp / "raw"
    _write(raw, "P01_IMG1", 1)
    _write(raw, "P01_IMG2", 2, grey=True, structures={"artery": ARTERY, "liver": LIVER, "stomach": STOMACH * 0,
                                                      "vein": VEIN})
    _write(raw, "P02_IMG1", 3)
    (raw / "IMAGES" / "P02_IMG1.png").write_bytes((raw / "IMAGES" / "P01_IMG1.png").read_bytes())   # a copy of P01_IMG1
    _write(raw, "P02_IMG1", 1)                                     # same pixels, the same masks redrawn identically
    _write(raw, "P010_IMG1", 4)
    (raw / "_downloads").mkdir()
    (raw / "download_log.jsonl").write_text("{}\n")
    return raw


def _entry(**args) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].pop("expected_counts", None)
    e["adapter_args"].update(args)
    return e


def _run(raw: Path, entry: dict | None = None):
    st = Counter()
    recs = list(iter_dataset(entry or _entry(), raw, raw.parent / "work", st, source="raw"))
    return {r["relpath"]: r for r in recs}, st


def test_records_label_map_priority_and_boxes(tmp_path):
    raw = make_raw(tmp_path)
    by, st = _run(raw)
    assert sorted(by) == ["IMAGES/P010_IMG1.png", "IMAGES/P01_IMG1.png", "IMAGES/P01_IMG2.png"]    # P02_IMG1 = copy
    r = by["IMAGES/P01_IMG1.png"]
    assert r["labels"] == r["mask_labels"] == ["artery", "liver", "stomach", "vein"]
    assert r["mask_values"] == {"1": "artery", "2": "vein", "3": "stomach", "4": "liver"}
    lm = np.asarray(Image.open(r["mask"]))
    assert lm[12, 20] == 2 and lm[5, 5] == 4 and lm[22, 32] == 1 and lm[20, 10] == 3    # vein wins over the liver
    assert (lm == 4).sum() == LIVER.sum() - (LIVER & VEIN).sum()
    boxes = dict(zip(r["box_labels"], r["boxes"]))
    assert boxes["liver"] == [2.0, 2.0, 20.0, 12.0] and boxes["vein"] == [18.0, 10.0, 12.0, 4.0]   # own masks, uncut
    assert r["count"] == 4 and r["size"] == [W, H] and r["group"] == "P01+P02" and r["subject"] == 1
    assert by["IMAGES/P01_IMG2.png"]["labels"] == ["artery", "liver", "vein"]          # empty stomach mask
    assert by["IMAGES/P010_IMG1.png"]["group"] == "P010" and {x["official_split"] for x in by.values()} == {"train"}
    assert st["skip:duplicate_image"] == 1 and (st["groups"], st["merged_groups"]) == (2, 1)
    assert st["image_order:bgr"] == 3 and st["image_order:gray"] == 1
    assert (raw / "_derived" / "npz_v1" / "P01_IMG1.npz").exists()


def test_converted_masks_are_reused_and_reconverted_when_the_npy_changes(tmp_path):
    raw = make_raw(tmp_path)
    stems = [p.stem for p in sorted((raw / "ARRAY_FORMAT").iterdir())]
    out = raw / "_derived" / "npz_v1"
    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        assert cmd[1] == "-I" and cmd[2] == str(m.CONVERTER) and kw["cwd"] == str(out) and set(kw["env"]) == {"PATH"}
        return subprocess.run(cmd, **kw)
    m.convert_annotations(raw, stems, out, run=run)
    m.convert_annotations(raw, stems, out, run=run)
    assert len(calls) == 1 and sorted(calls[0][6:]) == sorted(stems)
    _write(raw, "P010_IMG1", 9)
    man = m.convert_annotations(raw, stems, out, run=run)
    assert len(calls) == 2 and calls[1][6:] == ["P010_IMG1"] and man["P010_IMG1"]["structures"] == NAMES
    with np.load(out / "P01_IMG1.npz", allow_pickle=False) as z:
        assert sorted(z.files) == NAMES and z["vein"].dtype == np.uint8 and np.array_equal(z["vein"], VEIN)


class _Evil:
    """Pickles to a call of open(marker, 'w'): if this ever ran, the marker file would appear."""

    def __init__(self, marker: Path):
        self.marker = marker

    def __reduce__(self):
        return (open, (str(self.marker), "w"))


def _evil_npy(path: Path, marker: Path) -> None:
    with open(path, "wb") as f:
        npy_format.write_array_header_1_0(f, {"descr": "|O", "fortran_order": False, "shape": ()})
        pickle.dump(np.array({"image": _Evil(marker), "structures": {}}, dtype=object), f, protocol=3)


def test_restricted_unpickler_refuses_other_globals_without_running_them(tmp_path):
    marker = tmp_path / "pwned"
    p = tmp_path / "evil.npy"
    _evil_npy(p, marker)
    with pytest.raises(pickle.UnpicklingError, match="not allowed"):
        conv.read_object_npy(p)
    assert not marker.exists()
    with pytest.raises(pickle.UnpicklingError):
        conv.RestrictedUnpickler(__import__("io").BytesIO(b"cos\nsystem\n.")).load()      # GLOBAL os.system
    with pytest.raises(ValueError, match="0-d object array"):                             # a plain array is refused
        np.save(tmp_path / "plain.npy", np.zeros(3))
        conv.read_object_npy(tmp_path / "plain.npy")


def test_crafted_annotation_stops_the_adapter_and_runs_nothing(tmp_path):
    raw = make_raw(tmp_path)
    marker = tmp_path / "pwned"
    _evil_npy(raw / "ARRAY_FORMAT" / "P010_IMG1.npy", marker)
    with pytest.raises(AdapterError, match="not allowed"):
        _run(raw)
    assert not marker.exists() and not (raw / "_derived" / "npz_v1" / "P010_IMG1.npz").exists()


@pytest.mark.parametrize("bad", ["image_differs", "value_2", "wrong_shape", "extra_key", "not_a_dict"])
def test_converter_checks_the_dictionaries(tmp_path, bad):
    raw = make_raw(tmp_path)
    if bad == "image_differs":
        _write(raw, "P010_IMG1", 4, image=np.zeros((H, W, 3), np.uint8))
    elif bad == "value_2":
        _write(raw, "P010_IMG1", 4, structures={"artery": ARTERY * 2, "liver": LIVER, "stomach": STOMACH, "vein": VEIN})
    elif bad == "wrong_shape":
        _write(raw, "P010_IMG1", 4, structures={"artery": ARTERY[:-1], "liver": LIVER, "stomach": STOMACH, "vein": VEIN})
    elif bad == "extra_key":
        np.save(raw / "ARRAY_FORMAT" / "P010_IMG1.npy", np.array({"image": 0, "structures": {}, "x": 1}, dtype=object),
                allow_pickle=True)
    else:
        np.save(raw / "ARRAY_FORMAT" / "P010_IMG1.npy", np.array([1, 2], dtype=object), allow_pickle=True)
    with pytest.raises(AdapterError, match="converter failed"):
        _run(raw)


def test_unregistered_structure_key_raises(tmp_path):
    raw = make_raw(tmp_path)
    _write(raw, "P010_IMG1", 4, structures={"artery": ARTERY, "liver": LIVER, "stomach": STOMACH, "kidney": VEIN})
    with pytest.raises(AdapterError, match="annotates"):
        _run(raw)


def test_duplicate_copies_that_disagree_yield_nothing(tmp_path):
    raw = make_raw(tmp_path)
    moved = {"artery": _rect(0, 0, 4, 4), "liver": LIVER, "stomach": STOMACH, "vein": VEIN}   # the artery elsewhere
    png = np.asarray(Image.open(raw / "IMAGES" / "P01_IMG1.png"))
    np.save(raw / "ARRAY_FORMAT" / "P02_IMG1.npy", np.array({"image": png[..., ::-1].copy(), "structures": moved},
                                                            dtype=object), allow_pickle=True)
    by, st = _run(raw)
    assert "IMAGES/P01_IMG1.png" not in by and "IMAGES/P02_IMG1.png" not in by
    assert st["skip:duplicate_conflict"] == 2 and by["IMAGES/P01_IMG2.png"]["group"] == "P01+P02"


@pytest.mark.parametrize("damage", ["extra_top", "npy_without_png", "bad_name", "second_token", "part_file"])
def test_layout_drift_raises(tmp_path, damage):
    raw = make_raw(tmp_path)
    if damage == "extra_top":
        (raw / "test").mkdir()
    elif damage == "npy_without_png":
        (raw / "IMAGES" / "P010_IMG1.png").unlink()
    elif damage == "bad_name":
        (raw / "IMAGES" / "P010_IMG1.png").rename(raw / "IMAGES" / "P010_img1.png")
    elif damage == "second_token":
        _write(raw, "P001_IMG1", 7)              # subject 1 under a second token: not the release's '0' + number form
    else:
        (raw / "ARRAY_FORMAT" / "P010_IMG1.npy").rename(raw / "ARRAY_FORMAT" / "P010_IMG1.npy.part")
    with pytest.raises(AdapterError):
        _run(raw)


def test_expected_counts_are_checked(tmp_path):
    raw = make_raw(tmp_path)
    _run(raw, _entry(expected_counts={"images": 4, "subjects": 3}))
    with pytest.raises(AdapterError, match="expected_counts"):
        _run(raw, _entry(expected_counts={"images": 5, "subjects": 3}))


def test_no_usable_split_reads_nothing(tmp_path):
    e = _entry()
    e["split"]["use"] = ["val"]
    by, st = _run(tmp_path / "missing_raw", e)
    assert not by and st["skipped_split:train"] == 1


def test_sources_never_unpickle_with_numpy():
    import ast
    for f in (m.__file__, conv.__file__):
        for node in ast.walk(ast.parse(Path(f).read_text())):
            if not isinstance(node, ast.Call):
                continue
            name = ast.unparse(node.func)
            assert name not in ("pickle.load", "pickle.loads", "pickle.Unpickler"), f"{f}: {name}"
            if name.startswith("RestrictedUnpickler("):  # the only unpickling: the restricted class
                continue
            if name.endswith("load"):                   # np.load / numpy.load only with allow_pickle=False
                kw = {k.arg: ast.unparse(k.value) for k in node.keywords}
                assert name in ("np.load",) and kw.get("allow_pickle") == "False", f"{f}: {ast.unparse(node)}"
    assert conv.ALLOWED_GLOBALS == {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
                                    ("numpy", "ndarray"), ("numpy", "dtype")}


def test_registry_entry():
    a = ENTRY["adapter_args"]
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "fassd" and ENTRY["split"]["use"] == ["train"]
    assert a["status"].startswith("WRITTEN 2026-11-27") and a["annotation_safety"].startswith("REQUIRED")
    assert {lab["native"] for lab in ENTRY["labels"]} == set(a["label_values"].values()) == set(NAMES)
    assert sorted(a["mask_priority"]) == sorted(a["label_values"]) and a["mask_priority"][-1] == "liver"
    assert a["expected_counts"] == {"images": 1588, "subjects": 169} and a["min_area"] == 16
    assert {t["type"] for t in ENTRY["tasks"]} == {"grounded_mask", "grounded_box", "detection"}
    ctx = Context(ENTRY, Path("."), Path("."), a)
    assert ctx.assign("P019+P0119") in ("train", "holdout")
