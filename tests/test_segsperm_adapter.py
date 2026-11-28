"""SegSperm (segsperm_parts): the member-review rules on the archive's real member names (865 kept: README + the 432 training
images and masks; test/ and test_small/ skipped), mask coding (L >= 128, LA masks, stray low values, specks), boxes, the
near-duplicate links (hash, hash + MAD, masked background correlation of shifted crops), the hash-order holdout, the
adapter on a synthetic release with its layout guards, the registry entry and its ledger approval, and real-data checks
while the release is on disk."""
import copy
import fnmatch
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset, raw_available
from data_engine.adapters.custom import segsperm as m
from data_engine.download import _excluded, _extract_cfg, raw_dir
from data_engine.registry.ledger import DATASETS, assert_dataset_approved, load_ledger
from data_engine.registry.qa import check_entry

ENTRY = yaml.safe_load((DATASETS / "segsperm_parts.yaml").read_text())
OS_METADATA = {"__MACOSX", "*/.DS_Store", ".DS_Store"}

# ---- member review (fetch_config segsperm.extract) ---------------------------------------------------------------------
KEEP = ["SegSperm/README.txt", "SegSperm/train/images/0.png", "SegSperm/train/images/431.png",
        "SegSperm/train/GT1_full/0.png", "SegSperm/train/GT1_full/250.png"]
SKIP = ["SegSperm/test/images/194_2020_1.png", "SegSperm/test/GT1_full/202_10148_2.png",                  # official test
        "SegSperm/test_small/images/195_3330_1.png", "SegSperm/test_small/GT1_head/195_3330_1.png",       # its 3-rater subset
        "SegSperm/test_small/GT2_full/196_4158_1.png", "SegSperm/test_small/GT3_tail/198_1203_1.png"]


def test_member_rules_keep_training_and_skip_every_test_member():
    cfg = _extract_cfg("segsperm")
    assert cfg["manual_reviewed"] is True
    excl = cfg["exclude"]
    assert not [n for n in KEEP if _excluded(n, excl)]
    assert all(_excluded(n, excl) for n in SKIP)
    assert not _excluded("SegSperm.zip", excl)
    assert ENTRY["adapter_args"]["never_open"] == [g for g in excl if g not in OS_METADATA]


# ---- masks and boxes ---------------------------------------------------------------------------------------------------
def _save_mask(path: Path, a: np.ndarray, mode: str = "L") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if mode == "LA":
        Image.fromarray(np.stack([a, np.full_like(a, 255)], -1), "LA").save(path)
    else:
        Image.fromarray(a).save(path)


def test_label_map_threshold_la_low_values_and_specks(tmp_path):
    a = np.zeros((40, 40), np.uint8)
    a[2:12, 2:6] = 255                       # piece 1: 40 px
    a[20:30, 20:24] = 244                    # piece 2: the 244 foreground of 51 masks
    a[35:38, 35:38] = 7                      # stray low value: background
    a[0:3, 30:40] = 3
    a[15, 15] = 255                          # 1 px speck under speck_area
    _save_mask(tmp_path / "l.png", a)
    _save_mask(tmp_path / "la.png", a, "LA")
    for name in ("l.png", "la.png"):
        lm = m.label_map(tmp_path / name, speck_area=20)
        assert lm.dtype == np.uint8 and set(np.unique(lm).tolist()) == {0, 1}
        assert int(lm.sum()) == 80 and lm[15, 15] == 0 and lm[36, 36] == 0 and lm[1, 35] == 0
        assert m.piece_boxes(lm, 20) == [[2.0, 2.0, 4.0, 10.0], [20.0, 20.0, 4.0, 10.0]]
    assert m.piece_boxes(m.label_map(tmp_path / "l.png", 1), 20) == [[2.0, 2.0, 4.0, 10.0], [20.0, 20.0, 4.0, 10.0]]


def test_holdout_groups_follow_hash_order_and_cap():
    sizes = {f"g{i}": 1 for i in range(50)}
    sizes["big"] = 40
    held = m.holdout_groups("segsperm", sizes, 0.08, 0.15)
    total = sum(sizes.values())
    n = sum(sizes[g] for g in held)
    assert 0.08 * total <= n <= 0.15 * total and "big" not in held
    order = sorted((g for g in sizes if g != "big"), key=lambda g: (m._h("segsperm", g), g))
    assert held == set(order[:n])                                    # the lowest hashes first
    assert m.holdout_groups("segsperm", {"a": 10}, 0.08, 0.15) == set()      # one group above the cap: no holdout


# ---- synthetic release ---------------------------------------------------------------------------------------------------
S = 512


def _scene(seed: int) -> np.ndarray:
    """A grey frame with a smooth illumination field and a static debris pattern (distinct per seed), float32."""
    rng = np.random.default_rng(seed)
    small = rng.normal(0, 1, (8, 8)).astype(np.float32)
    field = np.asarray(Image.fromarray(small).resize((S + 64, S + 64), Image.BICUBIC))
    img = 110 + 6 * field
    ys, xs = rng.integers(0, S + 64, 120), rng.integers(0, S + 64, 120)
    for y, x in zip(ys, xs):
        img[max(0, y - 2):y + 3, max(0, x - 2):x + 3] -= 35                    # dark debris dots
    img += rng.normal(0, 1.5, img.shape).astype(np.float32)
    return img


def _sperm(img: np.ndarray, mask: np.ndarray, y: int, x: int) -> None:
    img[y:y + 12, x:x + 8] = 40                                                 # head
    img[y + 5:y + 7, x + 8:x + 60] = 70                                         # tail
    mask[y:y + 12, x:x + 8] = 255
    mask[y + 5:y + 7, x + 8:x + 60] = 255


def _frame(scene: np.ndarray, dy: int, dx: int, sperm_at, gain: float = 1.0):
    img = scene[32 + dy:32 + dy + S, 32 + dx:32 + dx + S].copy() * gain
    mask = np.zeros((S, S), np.uint8)
    for y, x in sperm_at:
        _sperm(img, mask, y, x)
    return np.clip(img, 0, 255).astype(np.uint8), mask


def make_raw(tmp: Path, frames) -> Path:
    raw = tmp / "raw"
    root = raw / "SegSperm"
    (root / "train" / "images").mkdir(parents=True)
    (root / "train" / "GT1_full").mkdir(parents=True)
    (root / "README.txt").write_text("SegSperm\n")
    for n, (img, mask) in enumerate(frames):
        Image.fromarray(img).save(root / "train" / "images" / f"{n}.png")
        Image.fromarray(mask).save(root / "train" / "GT1_full" / f"{n}.png")
    return raw


def _frames():
    a, b, c = _scene(1), _scene(2), _scene(3)
    return [_frame(a, 0, 0, [(100, 100)]),                    # 0: scene A
            _frame(b, 0, 0, [(300, 200), (60, 380)]),         # 1: scene B, two sperm
            _frame(a, 0, 0, [(110, 130)]),                    # 2: scene A, the sperm moved (whole-frame near duplicate)
            _frame(c, 0, 0, [(250, 250)]),                    # 3: scene C
            _frame(a, 24, -20, [(200, 300)], gain=0.8)]       # 4: scene A shifted 24 / 20 px, darker, sperm elsewhere


def _entry(**args) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({"expected_images": 5, **args})
    return e


def _run(raw: Path, entry: dict | None = None):
    st = Counter()
    recs = list(iter_dataset(entry or _entry(), raw, raw.parent / "work", st, source="raw"))
    return {Path(r["relpath"]).name: r for r in recs}, st


def test_records_groups_and_links(tmp_path):
    raw = make_raw(tmp_path, _frames())
    by, st = _run(raw)
    assert sorted(by, key=lambda n: int(n[:-4])) == [f"{i}.png" for i in range(5)]
    r0 = by["0.png"]
    assert r0["official_split"] == "train" and r0["labels"] == r0["mask_labels"] == ["full sperm"]
    assert r0["mask_values"] == {"1": "full sperm"} and r0["count"] is None and r0["detection_ok"] is False
    assert r0["boxes"] == [[100.0, 100.0, 60.0, 12.0]] and r0["box_labels"] == ["full sperm"] and r0["size"] == [S, S]
    assert len(by["1.png"]["boxes"]) == 2
    lm = np.asarray(Image.open(r0["mask"]))
    assert set(np.unique(lm).tolist()) == {0, 1} and int(lm.sum()) == 12 * 8 + 2 * 52
    assert by["0.png"]["group"] == by["2.png"]["group"] == by["4.png"]["group"] == "SegSperm/train/images/0.png"
    assert len({by["0.png"]["group"], by["1.png"]["group"], by["3.png"]["group"]}) == 3
    assert by["0.png"]["cluster_size"] == 3 and st["groups"] == 3 and st["conflicting_label_clusters"] == 0
    pairs = json.loads((raw / "_derived" / "near_dup_pairs.json").read_text())["pairs"]
    tiers = {(x, y): t for x, y, _, _, _, t in pairs}
    a0, a2, a4 = (f"SegSperm/train/images/{n}.png" for n in (0, 2, 4))
    assert tiers[(a0, a2)] == "T1"                               # same frame, sperm moved
    assert tiers[(a0, a4)] == "T3" and tiers[(a2, a4)] == "T3"   # shifted, darker crop: the background correlation
    assert len(pairs) == 3 and not st.get("invalid_records")
    assert {r["split"] for r in by.values()} <= {"train", "holdout"}


def test_holdout_split_is_by_group(tmp_path):
    raw = make_raw(tmp_path, _frames())
    by, st = _run(raw, _entry(holdout_frac=0.5, holdout_max_share=1.0))
    held = {r["group"] for r in by.values() if r["split"] == "holdout"}
    assert held and st["holdout_groups"] == len(held)
    for r in by.values():                                         # a group is never split
        assert (r["split"] == "holdout") == (r["group"] in held)


def test_settings_change_rebuilds_the_link_cache(tmp_path):
    raw = make_raw(tmp_path, _frames())
    _run(raw)
    cache = raw / "_derived" / "near_dup_pairs.json"
    assert json.loads(cache.read_text())["settings"]["bg_min"] == 0.45
    by, _ = _run(raw, _entry(bg_min=0.999))             # the shifted crop's background NCC is 0.99
    assert json.loads(cache.read_text())["settings"]["bg_min"] == 0.999
    assert by["4.png"]["group"] == "SegSperm/train/images/4.png"            # the shifted crop is no longer joined


@pytest.mark.parametrize("damage", ["test_folder", "test_small_folder", "loose_file", "unpaired", "count", "bad_name",
                                    "missing_root", "val_name"])
def test_layout_drift_raises(tmp_path, damage):
    raw = make_raw(tmp_path, _frames())
    root = raw / "SegSperm"
    if damage == "test_folder":
        (root / "test" / "images").mkdir(parents=True)
    elif damage == "test_small_folder":
        (root / "test_small").mkdir()
    elif damage == "loose_file":
        (root / "train" / "images" / "Thumbs.db").write_bytes(b"x")
    elif damage == "unpaired":
        (root / "train" / "GT1_full" / "4.png").unlink()
    elif damage == "count":
        for d in ("images", "GT1_full"):
            (root / "train" / d / "4.png").unlink()
    elif damage == "bad_name":
        for d in ("images", "GT1_full"):
            (root / "train" / d / "4.png").rename(root / "train" / d / "04.png")
    elif damage == "val_name":
        (root / "train" / "images" / "VAL").mkdir()
    else:
        root.rename(raw / "segsperm")
    with pytest.raises(AdapterError):
        _run(raw)


def test_no_usable_split_reads_nothing(tmp_path):
    e = _entry()
    e["split"]["use"] = ["val"]
    by, st = _run(tmp_path / "missing_raw", e)
    assert not by and st["skipped_split:train"] == 1


# ---- registry entry and ledger --------------------------------------------------------------------------------------------
def test_registry_entry():
    a = ENTRY["adapter_args"]
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "segsperm"
    assert [lab["native"] for lab in ENTRY["labels"]] == ["full sperm"] and ENTRY["labels"][0]["target"] == "sperm"
    assert [t["type"] for t in ENTRY["tasks"]] == ["grounded_mask", "grounded_box"]
    assert ENTRY["split"]["use"] == ["train"] and ENTRY["split"]["group_key"] == "near_duplicate_cluster"
    assert "GT2" in ENTRY["split"]["official"]["val"] and "never trained on" in ENTRY["split"]["official"]["val"]
    assert a["expected_images"] == 432 and a["hash_max"] == 0.41 and a["hash_mad"] == [0.45, 1.0]
    assert a["bg_min"] == 0.45 and a["bg_shift"] == 24 and a["bg_dilate"] == 12
    assert a["holdout_frac"] == 0.08 and a["holdout_max_share"] == 0.15 and not a["status"].startswith("PROPOSED")
    assert ENTRY["source"]["download"][0]["bytes"] == 28704325 and ENTRY["mmbu_source_risk"] == "nc_hidden_only"
    lic = ENTRY["license"]
    assert lic["tier"] == "B" and lic["commercial_ok"] is False and "CC BY-NC 4.0" in lic["terms"]
    assert "sperm" not in ENTRY["question"]["context"].lower()           # the one class is never named in the context
    assert not [w for w in check_entry(ENTRY) if "context" in w]


def test_ledger_row_is_approved():
    row = load_ledger()["segsperm_parts"]
    assert row["status"] == "approved" and row["approved_by"] and row["approved_date"]
    assert_dataset_approved("segsperm_parts")


# ---- the real release (while it is on disk) ---------------------------------------------------------------------------------
REAL = raw_dir(ENTRY)
ON_DISK = raw_available(REAL) and (REAL / m.ROOT / "train").is_dir()


@pytest.mark.skipif(not ON_DISK, reason="SegSperm raw release not on disk")
def test_real_release_layout_and_no_test_member():
    names = m.list_frames(REAL / m.ROOT, 432, ENTRY["adapter_args"]["never_open"])
    assert names[0] == "0.png" and names[-1] == "431.png" and len(names) == 432
    on_disk = [p.relative_to(REAL).as_posix() for p in REAL.rglob("*") if p.is_file()
               and not p.relative_to(REAL).as_posix().startswith(("_downloads/", "_derived/"))]
    excl = _extract_cfg("segsperm")["exclude"]
    assert not [p for p in on_disk if _excluded(p, excl)]                       # no test / test_small / validation member
    assert not [p for p in on_disk if "test" in p.lower() or fnmatch.fnmatch(p, "*GT[23]*")]
    assert Counter(p.split("/")[2] if p.count("/") >= 3 else p for p in on_disk) == Counter(
        {"images": 432, "GT1_full": 432, "SegSperm/README.txt": 1, "download_log.jsonl": 1})


@pytest.mark.skipif(not ON_DISK, reason="SegSperm raw release not on disk")
def test_real_release_class_counts():
    root = REAL / m.ROOT / "train" / "GT1_full"
    pieces, records = 0, 0
    for p in sorted(root.iterdir()):
        lm = m.label_map(p, 20)
        records += int(lm.any())
        pieces += len(m.piece_boxes(lm, 20))
    assert records == 432 and pieces == 1115                                     # 'full sperm': 432 records, 1,115 boxes


CACHE = Path("/home/prachh/work/mmbu/compact/segsperm_parts")


@pytest.mark.skipif(not (CACHE / "records.jsonl").exists(), reason="segsperm_parts compact cache not built")
def test_cache_counts_groups_and_holdout():
    recs = [json.loads(line) for line in (CACHE / "records.jsonl").read_text().splitlines()]
    assert len(recs) == 432 and Counter(r["split"] for r in recs) == Counter({"train": 394, "holdout": 38})
    assert Counter(lab for r in recs for lab in r["mask_labels"]) == Counter({"full sperm": 432})
    assert sum(len(r["boxes"]) for r in recs) == 1115
    groups = Counter(r["group"] for r in recs)
    assert len(groups) == 35 and max(groups.values()) == 116
    held = {r["group"] for r in recs if r["split"] == "holdout"}
    assert not held & {r["group"] for r in recs if r["split"] == "train"}
    assert held == {f"SegSperm/train/images/{n}.png" for n in (11, 121, 165, 217, 381, 382)}    # 24 + 7 + 4 + 1 + 1 + 1
    assert min(m._h("segsperm", g) for g in groups) > 0.08         # core's hash slice would hold no group (docstring)
    assert sum(len(r["boxes"]) for r in recs if r["split"] == "holdout") == 136
    assert all(r["official_split"] == "train" for r in recs)
