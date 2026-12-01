"""OtitisMediaKPJ (otitismediakpj): the member-review rules on the archive's real member names (793 kept, no split), the
centre-crop near-duplicate pairs, and the adapter on a synthetic release (labels from the class folders, byte copies,
near-duplicate groups, a conflicting-label cluster dropped and counted, the layout guards), plus the registry entry and
its ledger approval."""
import copy
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import otitismediakpj as kpj
from data_engine.download import _excluded, _extract_cfg
from data_engine.registry.ledger import DATASETS, assert_dataset_approved, load_ledger

ENTRY = yaml.safe_load((DATASETS / "otitismediakpj_diagnosis.yaml").read_text())
ROOT = "Final Dataset 1992025 - Copy"
CLASSES = ["AOM", "CAOM", "CIOM", "COMC", "NORMAL", "OME"]
COUNTS = {"AOM": 98, "CAOM": 85, "CIOM": 103, "COMC": 62, "NORMAL": 308, "OME": 137}
TIERS = [[0.25, None], [0.40, 12.0], [0.45, 11.0]]


# ---- member review (fetch_config otitismediakpj.extract) --------------------------------------------------------------
REAL_NAMES = {   # verbatim member names from Dataset.zip.members.txt (2026-11-28), the odd ones included
    "AOM": ["Processed_1.jpg", "Processed_1125.1.jpg", "Processed_16325.58.jpg", "Processed_72251.jpg",
            "Processed_I0012.jpg", "Processed_IMAGE002.jpg"],
    "CAOM": ["Processed_6 (2).jpg", "Processed_28725.66.jpg", "Processed_I0004.jpg", "Processed_IMAGE008.jpg"],
    "CIOM": ["Processed_COM.jpg", "Processed_5.jpg", "Processed_28725.15.jpg", "Processed_IMAGE006.jpg"],
    "COMC": ["Processed_10225.29.jpg", "Processed_25525.3.jpg", "Processed_IMAGE005.jpg"],
    "NORMAL": ["Processed_22125.13(1).jpg", "Processed_22125.13.jpg", "Processed_Ant ear.jpg", "Processed_I0017.jpg",
               "Processed_22125.102.jpg"],
    "OME": ["Processed_24325,7.jpg", "Processed_16725.5.jpg", "Processed_IMAGE005.jpg", "Processed_I0008.jpg"],
}


def test_member_rules_keep_every_real_member_and_skip_split_names():
    cfg = _extract_cfg("otitismediakpj")
    assert cfg["manual_reviewed"] is True
    excl = cfg["exclude"]
    real = [f"{ROOT}/{c}/{n}" for c, names in REAL_NAMES.items() for n in names]
    assert not [n for n in real if _excluded(n, excl)]
    for name in (f"{ROOT}/test/AOM/x.jpg", f"{ROOT}/Test/x.jpg", f"{ROOT}/TEST/x.jpg", f"{ROOT}/AOM/test_1.jpg",
                 f"{ROOT}/val/AOM/x.jpg", f"{ROOT}/validation/x.jpg", f"{ROOT}/Val/x.jpg", f"{ROOT}/VAL/x.jpg",
                 "val/AOM/x.jpg", "Validation/x.jpg", "__MACOSX/x", f"{ROOT}/.DS_Store", ".DS_Store"):
        assert _excluded(name, excl), name
    for name in ("Dataset.zip", f"{ROOT}/Training-validation/AOM/x.jpg"):   # the drop itself; a combined training pool
        assert not _excluded(name, excl), name


def test_session_of():
    assert kpj.session_of("Processed_16325.41.jpg") == "16325"
    assert kpj.session_of("Processed_22125.13(1).jpg") == "22125"
    assert kpj.session_of("Processed_24325,7.jpg") == "24325"
    assert kpj.session_of("Processed_1125.2.jpg") == "1125"
    for name in ("Processed_IMAGE002.jpg", "Processed_I0012.jpg", "Processed_3.jpg", "Processed_72251.jpg",
                 "Processed_Ant ear.jpg", "Processed_COM.jpg", "Processed_6 (2).jpg"):
        assert kpj.session_of(name) is None, name


# ---- centre-crop pairs ---------------------------------------------------------------------------------------------
def _frame(seed: int, size: int = 96) -> np.ndarray:
    """A smooth random RGB scene inside a circular field on black (distinct structure per seed)."""
    small = np.random.default_rng(seed).integers(0, 256, (6, 6, 3), dtype=np.uint8)
    a = np.asarray(Image.fromarray(small).resize((size, size), Image.BICUBIC)).copy()
    yy, xx = np.mgrid[0:size, 0:size]
    a[np.hypot(yy - (size - 1) / 2, xx - (size - 1) / 2) > size / 2] = 0
    return a


def _save(path: Path, a: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a).save(path, quality=95)


def _bright(a: np.ndarray, delta: int = 25) -> np.ndarray:
    return np.clip(a.astype(int) + delta, 0, 255).astype(np.uint8)


def test_centre_crop_box():
    im = Image.new("RGB", (100, 80))
    c = kpj.centre_crop(im, 0.70)
    assert c.size == (56, 56)
    with pytest.raises(ValueError):
        kpj.crop_pairs({}, {}, TIERS, 64, 1.5, Path("/nonexistent/cache.json"))


def test_crop_pairs_link_a_brightened_copy_only_and_cache(tmp_path):
    _save(tmp_path / "a.jpg", _frame(1))
    _save(tmp_path / "b.jpg", _bright(_frame(1)))               # same frame, brighter
    _save(tmp_path / "c.jpg", _frame(2))                        # another scene, same black circular mask
    paths = {p.name: p for p in sorted(tmp_path.glob("*.jpg"))}
    md5s = {k: kpj._md5(p) for k, p in paths.items()}
    cache = tmp_path / "_derived" / "pairs.json"
    pairs = kpj.crop_pairs(paths, md5s, TIERS, 64, 0.70, cache)
    assert [(x, y) for x, y, _, _ in pairs] == [("a.jpg", "b.jpg")] and pairs[0][2] <= 0.25
    c = json.loads(cache.read_text())
    assert c["images"] == [[k, md5s[k]] for k in sorted(paths)] and c["settings"]["crop"] == 0.70
    _save(tmp_path / "b.jpg", _frame(3))                        # b replaced: its md5 changes, so the cache is rebuilt
    md5s["b.jpg"] = kpj._md5(paths["b.jpg"])
    assert kpj.crop_pairs(paths, md5s, TIERS, 64, 0.70, cache) == []


# ---- adapter on a synthetic release -----------------------------------------------------------------------------------
N = 3                                                          # images per class in the synthetic release


def make_raw(tmp: Path) -> Path:
    raw = tmp / "raw"
    base = raw / ROOT
    seed = 100
    for c in CLASSES:
        for i in range(1, N + 1):
            seed += 1
            _save(base / c / f"Processed_1325.{seed}.jpg", _frame(seed))
    aom = sorted((base / "AOM").iterdir())
    (base / "AOM" / "Processed_1325.1(1).jpg").write_bytes(aom[0].read_bytes())        # byte copy of the first AOM image
    ome = sorted((base / "OME").iterdir())
    _save(base / "OME" / "Processed_IMAGE001.jpg", _bright(np.asarray(Image.open(ome[0]))))  # brightened copy, same class
    return raw


def _entry(**args) -> dict:
    e = copy.deepcopy(ENTRY)
    counts = {c: N for c in CLASSES} | {"AOM": N + 1, "OME": N + 1}
    e["adapter_args"].update({"expected_counts": counts, **args})
    return e


def _run(raw: Path, entry: dict | None = None):
    st = Counter()
    recs = list(iter_dataset(entry or _entry(), raw, raw.parent / "work", st, source="raw"))
    return {Path(r["relpath"]).name: r for r in recs}, st


def test_records_labels_copies_and_groups(tmp_path):
    raw = make_raw(tmp_path)
    by, st = _run(raw)
    assert len(by) == 6 * N + 1 and st["skip:duplicate_image"] == 1 and st["conflicting_label_clusters"] == 0
    assert "Processed_1325.1(1).jpg" in by and "Processed_1325.101.jpg" not in by    # smallest relpath kept
    assert {r["official_split"] for r in by.values()} == {"train"}
    assert {tuple(r["labels"]) for r in by.values()} == {(c,) for c in CLASSES}
    ome = sorted(n for n, r in by.items() if r["labels"] == ["OME"] and n.startswith("Processed_1325."))[0]
    cp = by["Processed_IMAGE001.jpg"]
    assert cp["group"] == by[ome]["group"] and cp["split"] == by[ome]["split"] and cp["cluster_size"] == 2
    assert cp["session"] is None and by[ome]["session"] == "1325"
    assert by[ome]["relpath"].startswith(f"{ROOT}/OME/") and by[ome]["size"] == [96, 96]
    assert len({r["group"] for r in by.values()}) == st["groups"] == 6 * N
    assert (raw / "_derived" / "near_dup_pairs.json").exists() and not st.get("invalid_records")


def test_conflicting_label_cluster_is_dropped_and_counted(tmp_path):
    raw = make_raw(tmp_path)
    base = raw / ROOT
    normal = sorted((base / "NORMAL").iterdir())[0]
    _save(base / "AOM" / "Processed_I0012.jpg", _bright(np.asarray(Image.open(normal)), 20))   # a NORMAL image filed as AOM
    by, st = _run(raw, _entry(expected_counts={c: N for c in CLASSES} | {"AOM": N + 2, "OME": N + 1}))
    assert st["conflicting_label_clusters"] == 1 and st["skip:conflicting_label_cluster"] == 2
    assert normal.name not in by and "Processed_I0012.jpg" not in by
    assert len(by) == 6 * N + 1 - 1                                 # the NORMAL image is gone with its copy


@pytest.mark.parametrize("damage", ["extra_folder", "loose_file", "bad_name", "count", "missing_root"])
def test_layout_drift_raises(tmp_path, damage):
    raw = make_raw(tmp_path)
    base = raw / ROOT
    if damage == "extra_folder":
        (base / "test").mkdir()
    elif damage == "loose_file":
        (base / "NORMAL" / "Thumbs.db").write_bytes(b"x")
    elif damage == "bad_name":
        first = sorted((base / "CIOM").iterdir())[0]
        first.rename(base / "CIOM" / "x.jpg")
    elif damage == "count":
        sorted((base / "COMC").iterdir())[0].unlink()
    else:
        base.rename(raw / "Dataset")
    with pytest.raises(AdapterError):
        _run(raw)


def test_no_usable_split_reads_nothing(tmp_path):
    e = _entry()
    e["split"]["use"] = ["val"]
    by, st = _run(tmp_path / "missing_raw", e)                     # the raw dir is never listed
    assert not by and st["skipped_split:train"] == 1


# ---- registry entry and ledger ------------------------------------------------------------------------------------------
def test_registry_entry():
    a = ENTRY["adapter_args"]
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "otitismediakpj"
    assert ENTRY["split"]["use"] == ["train"] and ENTRY["split"]["official"]["test"] == "none"
    assert {lab["native"] for lab in ENTRY["labels"]} == set(a["label_values"].values()) == set(a["label_values"]) == set(CLASSES)
    assert a["expected_counts"] == COUNTS and sum(COUNTS.values()) == 793 and a["root"] == ROOT
    assert a["near_dup_tiers"] == TIERS and a["near_dup_crop"] == 0.70 and a["near_dup_thumb"] == 64
    assert a["holdout_frac"] == 0.08 and not a["status"].startswith("PROPOSED")
    vc = a["verified_counts"]
    assert sum(vc["records"].values()) == 793 - 17 == sum(sum(vc[c].values()) for c in CLASSES)
    assert "training_hold" not in ENTRY and ENTRY.get("role", "train") == "train"
    assert ENTRY["mmbu_source_risk"] == "nc_hidden_only"    # NC licence: MMBU's NC sources are hidden-only
    lic = ENTRY["license"]
    assert lic["tier"] == "B" and lic["commercial_ok"] is False and "CC BY-NC-SA 4.0" in lic["terms"]
    ref = ENTRY["source"]["download"][0]
    assert ref["ref"] == "https://ndownloader.figshare.com/files/67138391" and ref["bytes"] == 65452097
    assert ref["md5"] == "9aacbbf68bff154ba75d0fed83e46c91"


def test_ledger_row_is_approved_on_the_user_instruction():
    row = load_ledger()["otitismediakpj_diagnosis"]
    assert row["status"] == "approved" and row["approved_by"] == "Vijayavallabh" and row["approved_date"] == "2026-11-28"
    assert "'yes' to training on OtitisMediaKPJ" in row["notes"] and "item-7 MSV-OOD default" in row["notes"]
    assert_dataset_approved("otitismediakpj_diagnosis")
