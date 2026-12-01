"""BUSI (busi): the member-review rules on the real member names, the custom adapter on a synthetic release (class-folder
labels, united lesion masks without specks, one box per mask file, near-duplicate groups, conflicting-class clusters dropped
whole, byte copies kept once, normal images label-only, layout guards), the registry entry after the build (source and
licence unchanged, ledger row still approved) and, when the extracted release and its caches are on disk, the real counts and
the eight conflicting clusters."""
import copy
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, compact_root, iter_dataset
from data_engine.adapters.custom import busi as m
from data_engine.download import _excluded, _extract_cfg, raw_dir
from data_engine.registry.ledger import DATASETS, assert_dataset_approved, load_ledger

ENTRY = yaml.safe_load((DATASETS / "busi.yaml").read_text())
REAL = raw_dir(ENTRY)
ROOT = "Dataset_BUSI_with_GT"
W, H = 48, 40


# ---- member review (fetch_config busi.extract) ----------------------------------------------------------------------------
def test_member_rules_keep_the_release_and_stop_split_material():
    cfg = _extract_cfg("busi")
    assert cfg["manual_reviewed"] is True
    for name in (f"{ROOT}/benign/benign (1).png", f"{ROOT}/benign/benign (195)_mask_2.png",
                 f"{ROOT}/malignant/malignant (53)_mask_1.png", f"{ROOT}/normal/normal (133)_mask.png"):
        assert not _excluded(name, cfg["exclude"]), name
    for name in (f"{ROOT}/test/x.png", "Test/x.png", f"{ROOT}/val/x.png", "Validation/x.png", f"__MACOSX/{ROOT}/._x.png",
                 f"{ROOT}/.DS_Store"):
        assert _excluded(name, cfg["exclude"]), name


# ---- synthetic release ------------------------------------------------------------------------------------------------------
def _texture(seed: int) -> Image.Image:
    small = np.random.default_rng(seed).integers(0, 256, (5, 6), dtype=np.uint8)
    return Image.fromarray(small).resize((W, H), Image.BICUBIC).convert("RGB")


def _mask(rects=(), specks=(), mode="1") -> Image.Image:
    a = np.zeros((H, W), bool)
    for x0, y0, x1, y1 in rects:
        a[y0:y1, x0:x1] = True
    for x, y in specks:
        a[y, x] = True
    im = Image.fromarray(a.astype(np.uint8) * 255)
    return im.convert("1") if mode == "1" else im.convert(mode)


def make_raw(tmp: Path) -> Path:
    raw = tmp / "raw"
    base = raw / ROOT
    for cls in m.CLASSES:
        (base / cls).mkdir(parents=True)
    b, mal, nor = base / "benign", base / "malignant", base / "normal"
    _texture(1).save(b / "benign (1).png")
    _mask([(5, 5, 15, 12)], specks=[(40, 35)]).save(b / "benign (1)_mask.png")         # one lesion + a 1 px speck
    _texture(2).save(b / "benign (2).png")
    _mask([(2, 2, 10, 8)]).save(b / "benign (2)_mask.png")
    _mask([(30, 20, 44, 36)], mode="RGBA").save(b / "benign (2)_mask_1.png")           # a second lesion, RGBA 0 / 255
    (b / "benign (3).png").write_bytes((b / "benign (1).png").read_bytes())          # byte copy, same class
    _mask([(5, 5, 15, 12)]).save(b / "benign (3)_mask.png")
    _texture(4).save(mal / "malignant (1).png")
    _mask([(10, 10, 30, 30)]).save(mal / "malignant (1)_mask.png")
    _texture(6).save(nor / "normal (1).png")
    Image.new("RGB", (W, H), (0, 0, 0)).save(nor / "normal (1)_mask.png")
    _texture(7).save(nor / "normal (2).png")
    Image.new("RGB", (W, H), (0, 0, 0)).save(nor / "normal (2)_mask.png")
    (mal / "malignant (2).png").write_bytes((nor / "normal (2).png").read_bytes())   # conflicting copy: dropped with normal 2
    _mask([(1, 1, 5, 5)]).save(mal / "malignant (2)_mask.png")
    (raw / "_downloads").mkdir()
    (raw / "download_log.jsonl").write_text("{}\n")
    return raw


def _entry(**args) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({"expected_counts": {"benign": 3, "malignant": 2, "normal": 2}, **args})
    return e


def _run(raw: Path, **args):
    st = Counter()
    recs = list(iter_dataset(_entry(**args), raw, raw.parent / "work", st, source="raw"))
    return {Path(r["relpath"]).stem: r for r in recs}, st


def test_records_masks_groups_and_drops(tmp_path):
    raw = make_raw(tmp_path)
    by, st = _run(raw)
    assert sorted(by) == ["benign (1)", "benign (2)", "malignant (1)", "normal (1)"]
    assert st["skip:byte_copy"] == 1 and st["skip:conflicting_class_group"] == 2 and st["conflicting_class_groups"] == 1
    assert st["near_dup_pairs"] == 2 and st["near_dup_pairs_cross_class"] == 1 and st["skip:mask_speck_px"] == 1
    b1, b2, m1, n1 = by["benign (1)"], by["benign (2)"], by["malignant (1)"], by["normal (1)"]
    assert b1["group"] == "benign (1)" and b1["split"] == "train" and b1["official_split"] == "train"
    assert b1["labels"] == b1["mask_labels"] == ["benign"] and b1["mask_values"] == {"255": "benign"}
    assert b1["boxes"] == [[5.0, 5.0, 10.0, 7.0]] and b1["count"] == 1 and b1["size"] == [W, H]
    lm = np.asarray(Image.open(b1["mask"]))
    assert set(np.unique(lm).tolist()) == {0, 255} and lm[35, 40] == 0 and lm[6, 6] == 255   # the speck is gone
    assert b2["boxes"] == [[2.0, 2.0, 8.0, 6.0], [30.0, 20.0, 14.0, 16.0]] and b2["count"] == 2 and b2["mask_files"] == 2
    assert np.asarray(Image.open(b2["mask"]))[25, 35] == 255                         # union of both mask files
    assert m1["labels"] == ["malignant"] and m1["box_labels"] == ["malignant"]
    assert n1["labels"] == ["normal"] and not n1["boxes"] and n1["mask"] is None and not n1["mask_labels"]
    assert Path(b1["mask"]).parent == raw / "_derived" / "masks" / "benign"
    assert (raw / "_derived" / "near_dup_pairs.json").exists() and not st.get("invalid_records")


def test_second_run_reuses_maps_and_pairs(tmp_path):
    raw = make_raw(tmp_path)
    _run(raw)
    mp = raw / "_derived" / "masks" / "benign" / "benign (1).png"
    t0 = mp.stat().st_mtime_ns
    by, _ = _run(raw)
    assert mp.stat().st_mtime_ns == t0 and len(by) == 4


@pytest.mark.parametrize("damage", ["extra_top", "extra_folder", "foreign_file", "class_word", "missing_mask", "orphan_mask",
                                    "mask_gap", "count", "mask_size", "normal_foreground", "empty_lesion"])
def test_guards_raise(tmp_path, damage):
    raw = make_raw(tmp_path)
    base = raw / ROOT
    args = {}
    if damage == "extra_top":
        (raw / "readme.txt").write_text("x")
    elif damage == "extra_folder":
        (base / "test").mkdir()
    elif damage == "foreign_file":
        (base / "benign" / "Thumbs.db").write_bytes(b"x")
    elif damage == "class_word":
        _texture(9).save(base / "benign" / "malignant (9).png")                 # a malignant name in the benign folder
    elif damage == "missing_mask":
        (base / "malignant" / "malignant (1)_mask.png").unlink()
    elif damage == "orphan_mask":
        _mask([(1, 1, 5, 5)]).save(base / "benign" / "benign (7)_mask.png")
    elif damage == "mask_gap":
        _mask([(1, 1, 5, 5)]).save(base / "benign" / "benign (1)_mask_2.png")
    elif damage == "count":
        args = {"expected_counts": {"benign": 3, "malignant": 2, "normal": 3}}
    elif damage == "mask_size":
        Image.new("1", (W + 2, H)).save(base / "malignant" / "malignant (1)_mask.png")
    elif damage == "normal_foreground":
        _mask([(1, 1, 5, 5)], mode="RGB").save(base / "normal" / "normal (1)_mask.png")
    else:
        _mask([], specks=[(3, 3)]).save(base / "malignant" / "malignant (1)_mask.png")   # only a speck under min_area
    with pytest.raises(AdapterError):
        _run(raw, **args)


def test_no_usable_split_reads_nothing(tmp_path):
    e = _entry()
    e["split"]["use"] = ["val"]
    st = Counter()
    assert not list(iter_dataset(e, tmp_path / "missing_raw", None, st, source="raw"))
    assert st["skipped_split:train"] == 1


# ---- registry entry and ledger --------------------------------------------------------------------------------------------
def test_registry_entry_after_the_build():
    a = ENTRY["adapter_args"]
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "busi"
    assert a["root"] == ROOT and a["expected_counts"] == {"benign": 437, "malignant": 210, "normal": 133}
    assert a["near_dup_tiers"] == [[0.25, None], [0.42, 18.0], [0.47, 16.5]] and a["min_area"] == 16
    assert a["holdout_frac"] == 0 and a["status"].startswith("WRITTEN 2026-11-30")
    vc = a["verified_counts"]
    assert vc["records"] == {"train": 760, "holdout": 0} and vc["boxes"] == 647
    assert vc["benign"]["train"] + vc["malignant"]["train"] + vc["normal"]["train"] == 760
    assert "PUBLIC" in ENTRY["notes"] and "BUILT 2026-11-30" in ENTRY["notes"]
    (ref,) = ENTRY["source"]["download"]                                       # the route itself is unchanged
    assert ref["method"] == "manual" and ref["filename"] == "Dataset_BUSI.zip" and "private route only" in ref["needs_human"]
    assert [lab["native"] for lab in ENTRY["labels"]] == ["benign", "malignant", "normal"]


def test_ledger_row_still_approved():
    row = load_ledger()["busi"]
    assert row["status"] == "approved" and row["approved_date"] == "2026-11-28"
    assert_dataset_approved("busi")


# ---- real data (skipped when the extracted release or its caches are not on disk) ----------------------------------------
@pytest.mark.skipif(not (REAL / ROOT / "benign" / "benign (1).png").is_file(), reason="BUSI not extracted on disk")
def test_real_layout():
    items = m.scan_layout(REAL, ROOT, ENTRY["adapter_args"]["expected_counts"])
    assert len(items) == 780 and sum(len(v["masks"]) for v in items.values()) == 798
    assert Counter(len(v["masks"]) for v in items.values()) == {1: 763, 2: 16, 3: 1}


@pytest.mark.skipif(not (REAL / "_derived" / "near_dup_pairs.json").is_file(), reason="BUSI near-duplicate cache not built")
def test_real_conflicting_clusters():
    c = json.loads((REAL / "_derived" / "near_dup_pairs.json").read_text())
    assert c["settings"]["tiers"] == [[0.25, None], [0.42, 18.0], [0.47, 16.5]] and len(c["images"]) == 780
    group = m.group_images(c["images"], c["pairs"])
    members = {}
    for r, g in group.items():
        members.setdefault(g, []).append(Path(r).stem)
    conflicts = {g: sorted(v) for g, v in members.items() if len({s.split(" ")[0] for s in v}) > 1}
    assert conflicts == {
        "benign (269)": ["benign (269)", "normal (1)"],
        "benign (333)": ["benign (333)", "malignant (77)", "malignant (78)"],
        "benign (399)": ["benign (399)", "malignant (93)"],
        "benign (406)": ["benign (406)", "malignant (94)"],
        "benign (42)": ["benign (131)", "benign (42)", "malignant (51)"],
        "benign (433)": ["benign (433)", "benign (435)", "malignant (145)"],
        "benign (437)": ["benign (437)", "normal (34)"],
        "benign (85)": ["benign (164)", "benign (85)", "malignant (52)"],
    }


@pytest.mark.skipif(not (compact_root() / "busi" / "manifest.json").is_file(), reason="BUSI compact cache not built")
def test_real_cache_counts():
    mf = json.loads((compact_root() / "busi" / "manifest.json").read_text())
    assert mf["records"] == 760 and mf["splits"] == {"train": 760} and mf["verified"]["ok"] is True
    recs = [json.loads(line) for line in open(compact_root() / "busi" / "records.jsonl")]
    assert Counter(r["labels"][0] for r in recs) == {"benign": 426, "malignant": 203, "normal": 131}
    assert len({r["group"] for r in recs}) == ENTRY["adapter_args"]["verified_counts"]["groups"]["train"]
    assert sum(len(r["boxes"]) for r in recs) == 647
