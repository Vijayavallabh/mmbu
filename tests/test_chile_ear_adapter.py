"""Ear imagery database (chile_ear): the member-review rules on the archive's real member names (880 = 720
Training-validation kept + 160 Testing skipped), the near-duplicate helpers (near_dup_tiers) and the adapter on a synthetic
release (labels from the class folders, byte copies, near-duplicate groups, the testing-folder and layout guards)."""
import copy
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import near_dup_tiers as ndt
from data_engine.download import _excluded, _extract_cfg
from data_engine.registry.ledger import DATASETS

ENTRY = yaml.safe_load((DATASETS / "chile_ear_imagery.yaml").read_text())
CLASSES = {"Chronic otitis media": "o", "Earwax plug": "e", "Myringosclerosis": "mi", "Normal": "n"}


# ---- member review (fetch_config chile_ear.extract) -----------------------------------------------------------------
def _members(part: str, n: int) -> list[str]:
    return [f"Datos/{part}/{c}/{p}{i}.jpg" for c, p in CLASSES.items() for i in range(1, n + 1)]


def test_member_rules_keep_the_training_pool_and_skip_every_testing_member():
    cfg = _extract_cfg("chile_ear")
    assert cfg["manual_reviewed"] is True
    excl = cfg["exclude"]
    train, test = _members("Training-validation", 180), _members("Testing", 40)
    assert len(train) == 720 and len(test) == 160
    assert not [n for n in train if _excluded(n, excl)]
    assert all(_excluded(n, excl) for n in test)
    for name in ("Datos/Testing", "Datos/Validation/Normal/n1.jpg", "Datos/validation/x.jpg", "Datos/VALID/x.jpg",
                 "Datos/Prueba/Normal/n1.jpg", "Datos/evaluacion/n1.jpg", "__MACOSX/Datos/._n1.jpg"):
        assert _excluded(name, excl), name
    assert not _excluded("Datos.rar", excl)                 # the dropped archive itself passes the loose-file check
    assert ENTRY["adapter_args"]["never_open"] == ["Datos/Testing"]


# ---- near_dup_tiers ----------------------------------------------------------------------------------------------------
def test_linked_and_union_groups():
    tiers = ndt._tiers([[0.30, None], [0.40, 20], [0.45, 12]])
    assert ndt.linked(0.29, 99.0, tiers) and ndt.linked(0.39, 20.0, tiers) and ndt.linked(0.44, 11.9, tiers)
    assert not ndt.linked(0.39, 20.1, tiers) and not ndt.linked(0.44, 12.5, tiers) and not ndt.linked(0.46, 0.0, tiers)
    with pytest.raises(ValueError):
        ndt._tiers([[0.6, None]])
    g = ndt.union_groups(["a", "b", "c", "d", "e"], [("c", "a"), ("d", "e"), ("b", "b")])
    assert g == {"a": "a", "c": "a", "b": "b", "d": "d", "e": "d"}


def _smooth(seed: int, size=(84, 76)) -> np.ndarray:
    """A smooth random RGB frame (distinct structure per seed, so unrelated frames hash about 0.5 apart)."""
    small = np.random.default_rng(seed).integers(0, 256, (6, 7, 3), dtype=np.uint8)
    return np.asarray(Image.fromarray(small).resize(size, Image.BICUBIC))


def _save(path: Path, a: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a).save(path, quality=95)


def test_tiered_pairs_links_brightness_copies_and_caches(tmp_path):
    a = _smooth(1)
    _save(tmp_path / "a.jpg", a)
    _save(tmp_path / "b.jpg", np.clip(a.astype(int) + 30, 0, 255).astype(np.uint8))   # same frame, brighter: MAD ~30
    _save(tmp_path / "c.jpg", _smooth(2))
    paths = {p.name: p for p in tmp_path.glob("*.jpg")}
    cache = tmp_path / "_derived" / "pairs.json"
    pairs = ndt.tiered_pairs(paths, [[0.30, None]], 64, cache)
    assert [(x, y) for x, y, _, _ in pairs] == [("a.jpg", "b.jpg")] and pairs[0][3] > 20
    assert ndt.tiered_pairs(paths, [[0.30, 5.0]], 64, cache) == []          # a MAD bound drops the brighter copy
    (tmp_path / "c.jpg").unlink()
    assert ndt.tiered_pairs({k: v for k, v in paths.items() if k != "c.jpg"}, [[0.30, None]], 64, cache)[0][:2] == \
        ["a.jpg", "b.jpg"]


# ---- adapter on a synthetic release -----------------------------------------------------------------------------------
N = 4                                                         # frames per class in the synthetic release


def make_raw(tmp: Path) -> Path:
    raw = tmp / "raw"
    base = raw / "Datos" / "Training-validation"
    seed = 10
    for c, p in CLASSES.items():
        for i in range(1, N + 1):
            seed += 1
            _save(base / c / f"{p}{i}.jpg", _smooth(seed))
    o1 = base / "Chronic otitis media" / "o1.jpg"
    (base / "Chronic otitis media" / "o3.jpg").write_bytes(o1.read_bytes())          # byte copy of o1
    n1 = np.asarray(Image.open(base / "Normal" / "n1.jpg"))
    _save(base / "Normal" / "n4.jpg", np.clip(n1.astype(int) + 25, 0, 255).astype(np.uint8))   # n1, brighter
    return raw


def _entry(**args) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({"expected_counts": {c: N for c in CLASSES}, **args})
    return e


def _run(raw: Path, entry: dict | None = None):
    st = Counter()
    recs = list(iter_dataset(entry or _entry(), raw, raw.parent / "work", st, source="raw"))
    return {Path(r["relpath"]).name: r for r in recs}, st


def test_records_labels_copies_and_groups(tmp_path):
    raw = make_raw(tmp_path)
    by, st = _run(raw)
    assert len(by) == 4 * N - 1 and "o3.jpg" not in by and st["skip:duplicate_image"] == 1
    assert by["o1.jpg"]["labels"] == ["Chronic otitis media"] and by["mi2.jpg"]["labels"] == ["Myringosclerosis"]
    assert by["n2.jpg"]["labels"] == ["Normal"] and {r["official_split"] for r in by.values()} == {"train"}
    assert by["e1.jpg"]["size"] == [84, 76] and by["e1.jpg"]["relpath"] == "Datos/Training-validation/Earwax plug/e1.jpg"
    assert by["n1.jpg"]["group"] == by["n4.jpg"]["group"] == "Datos/Training-validation/Normal/n1.jpg"
    assert by["n1.jpg"]["split"] == by["n4.jpg"]["split"] and by["n1.jpg"]["cluster_size"] == 2
    assert by["o1.jpg"]["group"] == "Datos/Training-validation/Chronic otitis media/o1.jpg" and by["o1.jpg"]["cluster_size"] == 1
    assert len({r["group"] for r in by.values()}) == 4 * N - 2 and st["groups"] == 4 * N - 2
    assert (raw / "_derived" / "near_dup_pairs.json").exists() and not st.get("invalid_records")


def test_testing_folder_on_disk_raises_before_listing(tmp_path):
    raw = tmp_path / "raw"
    (raw / "Datos" / "Testing").mkdir(parents=True)               # not even the training pool exists
    with pytest.raises(AdapterError, match="only 'Training-validation'"):
        _run(raw)


@pytest.mark.parametrize("damage", ["extra_file", "gap", "prefix", "class", "cross_class"])
def test_layout_drift_and_cross_class_links_raise(tmp_path, damage):
    raw = make_raw(tmp_path)
    base = raw / "Datos" / "Training-validation"
    if damage == "extra_file":
        (base / "Normal" / "Thumbs.db").write_bytes(b"x")
    elif damage == "gap":
        (base / "Normal" / "n2.jpg").rename(base / "Normal" / "n9.jpg")
    elif damage == "prefix":
        (base / "Normal" / "n2.jpg").rename(base / "Normal" / "x2.jpg")
    elif damage == "class":
        (base / "Otitis externa").mkdir()
    else:
        n2 = np.asarray(Image.open(base / "Normal" / "n2.jpg"))
        _save(base / "Earwax plug" / "e2.jpg", np.clip(n2.astype(int) + 20, 0, 255).astype(np.uint8))
    with pytest.raises(AdapterError):
        _run(raw)


def test_no_usable_split_reads_nothing(tmp_path):
    e = _entry()
    e["split"]["use"] = ["val"]
    by, st = _run(tmp_path / "missing_raw", e)                     # the raw dir is never listed
    assert not by and st["skipped_split:train"] == 1


def test_registry_entry():
    a = ENTRY["adapter_args"]
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "chile_ear"
    assert ENTRY["split"]["use"] == ["train"] and "Testing" in ENTRY["split"]["notes"]
    assert {lab["native"] for lab in ENTRY["labels"]} == set(a["label_values"].values()) == set(CLASSES)
    assert a["file_prefix"] == CLASSES and a["expected_counts"] == {c: 180 for c in CLASSES}
    assert a["root"] == "Datos" and a["train_folder"] == "Training-validation"
    assert a["near_dup_tiers"] == [[0.30, None], [0.40, 20.0], [0.45, 12.0]] and a["holdout_frac"] == 0.08
    assert ENTRY["training_hold"]["since"] == "2026-11-27"            # the user's decision on the 160 test frames is pending
    assert not a["status"].startswith("PROPOSED")
