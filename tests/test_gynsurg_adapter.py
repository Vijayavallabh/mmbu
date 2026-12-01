"""GynSurg segmentation (gynsurg_anatomy, gynsurg_instruments; download_group gynsurg): the member-review rules on the real
archive names, the adapter on a synthetic release (anatomy masks as released, instrument and auxiliary-tool sets merged
per frame with the later set on top, video groups shared by both entries, boxes per component with the small-piece and
whole-frame rules, every guard that raises), the registry entries and their re-stamped ledger rows. Real-data tests
(skipped when the release or its caches are not on disk) check the member lists, the frame counts and the caches
against the registry's verified counts."""
import copy
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, compact_root, iter_dataset
from data_engine.adapters.custom import gynsurg as m
from data_engine.download import _excluded, _extract_cfg, raw_dir
from data_engine.registry.ledger import DATASETS, assert_dataset_approved, load_ledger

ANAT = yaml.safe_load((DATASETS / "gynsurg_anatomy.yaml").read_text())
INST = yaml.safe_load((DATASETS / "gynsurg_instruments.yaml").read_text())
REAL = raw_dir(INST)
SPLIT_WORD = re.compile(r"test|valid|(^|[/_ .-])val([/_ .-]|$)|train|eval|hold|fold", re.I)
W, H = 40, 30


# ---- member review (fetch_config gynsurg.extract) --------------------------------------------------------------------------
def test_member_rules_keep_the_release_tree_and_skip_the_rest():
    cfg = _extract_cfg("gynsurg")
    assert cfg["manual_reviewed"] is True
    keep = ["GynSurg_Anatomy_Dataset/ganseg/GANSEG_01/0.mp4_/0_010800_06-00-00.png",
            "GynSurg_Anatomy_Dataset/ganseg_mask/GANSEG_05/2.mp4_/2_001234_00-41-08_mask.png",
            "GynSurg_Instrument_Dataset/insseg/INSSEG_10/7.mp4_/7_000368_00-12-08.png",
            "GynSurg_Instrument_Dataset/insseg_mask/INSSEG_09/10.mp4_/10_000001_00-00-00_mask.png",
            "GynSurg_Auxiliary_Tool_Dataset/tool/INSSEG_06/8.mp4_/8_016181_08-59-11.png",
            "GynSurg_Auxiliary_Tool_Dataset/tool_mask/INSSEG_01/1.mp4_/1_003421_01-54-01_mask.png"]
    assert not [n for n in keep if _excluded(n, cfg["exclude"])]
    for name in ("GynSurg_Instrument_Dataset/test/x.png", "Test/x.png", "GynSurg_Anatomy_Dataset/val/x.png", "val/x.png",
                 "Validation/x.png", "Instrument_Anatomy_Original_Dataset.zip", "x/Instrument_Anatomy_Original_Dataset/y.json",
                 "GynSurg_Action_3sec.zip", "GynSurg_Action_Segments/c.mp4", "__MACOSX/x", "a/__MACOSX/b", ".DS_Store",
                 "a/.DS_Store", "a/Thumbs.db"):
        assert _excluded(name, cfg["exclude"]), name


# ---- synthetic release -------------------------------------------------------------------------------------------------------
def _png_rgb(path: Path, seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.random.default_rng(seed).integers(0, 256, (H, W, 3), dtype=np.uint8)).save(path)


def _png_mask(path: Path, rects) -> None:
    """rects: [(value, x0, y0, x1, y1)] painted in order on a zero H x W label map."""
    a = np.zeros((H, W), np.uint8)
    for v, x0, y0, x1, y1 in rects:
        a[y0:y1, x0:x1] = v
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a).save(path)


def _pair(raw: Path, root: str, img: str, video: str, part: str, name: str, seed: int, rects) -> Path:
    p = raw / root / img / video / part / name
    _png_rgb(p, seed)
    _png_mask(raw / root / f"{img}_mask" / video / part / f"{name[:-4]}_mask.png", rects)
    return p


A, I, T = "GynSurg_Anatomy_Dataset", "GynSurg_Instrument_Dataset", "GynSurg_Auxiliary_Tool_Dataset"
F1, F2, F3 = "0_000100_00-00-03.png", "0_000200_00-00-06.png", "1_000050_00-00-01.png"


def make_raw(tmp: Path) -> Path:
    raw = tmp / "raw"
    # anatomy: video 01 (uterus + small ovary piece), video 02 (tube crossing the whole frame -> no box)
    _pair(raw, A, "ganseg", "GANSEG_01", "0.mp4_", F1, 1, [(85, 2, 2, 20, 20), (255, 30, 5, 32, 7)])
    _pair(raw, A, "ganseg", "GANSEG_02", "1.mp4_", F3, 2, [(170, 0, 0, W, H), (85, 5, 5, 10, 10)])
    # instruments: F1 of video 01 in both sets (same bytes), F2 instrument only, F3 of video 02 auxiliary only
    p = _pair(raw, I, "insseg", "INSSEG_01", "0.mp4_", F1, 11, [(36, 0, 0, 10, 10), (255, 20, 20, 30, 30)])
    # auxiliary tools on the shared frame: a 3-px cannula ring around the view (its box spans the frame) and a thread
    q = _pair(raw, T, "tool", "INSSEG_01", "0.mp4_", F1, 99, [(255, 0, 0, W, H), (0, 3, 3, W - 3, H - 3), (120, 5, 5, 15, 8)])
    q.write_bytes(p.read_bytes())                                   # the shared frame is byte-identical in both archives
    _pair(raw, I, "insseg", "INSSEG_01", "0.mp4_", F2, 12, [(182, 1, 1, 30, 9), (36, 33, 20, 35, 22)])
    _pair(raw, T, "tool", "INSSEG_02", "1.mp4_", F3, 13, [(60, 3, 3, 13, 23)])
    return raw


def _entry(base: dict, **args) -> dict:
    e = copy.deepcopy(base)
    exp = {"anatomy": 2, "frames": 2} if base["id"] == "gynsurg_anatomy" else \
        {"instrument": 2, "auxiliary_tool": 2, "frames": 3}
    e["adapter_args"].update({"expected": exp, "min_area": 6, "max_box_frac": 0.9, **args})
    return e


def _run(base: dict, raw: Path, **args):
    st = Counter()
    recs = list(iter_dataset(_entry(base, **args), raw, raw.parent / "work", st, source="raw"))
    return {r["relpath"]: r for r in recs}, st


def _lm(rec) -> np.ndarray:
    return np.asarray(Image.open(rec["mask"]))


def test_anatomy_records_keep_the_released_masks(tmp_path):
    raw = make_raw(tmp_path)
    by, st = _run(ANAT, raw)
    r1 = by[f"{A}/ganseg/GANSEG_01/0.mp4_/{F1}"]
    assert r1["labels"] == r1["mask_labels"] == ["ovary", "uterus"] and r1["official_split"] == "train"
    assert r1["mask_values"] == {"85": "uterus", "255": "ovary"} and r1["mask"].endswith(f"GANSEG_01/0.mp4_/{F1[:-4]}_mask.png")
    assert r1["box_labels"] == ["uterus"] and r1["boxes"] == [[2.0, 2.0, 18.0, 18.0]]   # the 4-px ovary piece: mask only
    assert r1["group"] == "video_01" and r1["video"] == "video_01" and r1["part"] == "0.mp4_" and r1["sets"] == ["anatomy"]
    r2 = by[f"{A}/ganseg/GANSEG_02/1.mp4_/{F3}"]
    assert r2["mask_labels"] == ["fallopian tube", "uterus"] and r2["box_labels"] == ["uterus"]   # whole-frame tube: no box
    assert st["box_dropped_large:fallopian tube"] == 1 and st["records"] == 2 and not st.get("frames_merged")
    assert not (raw / "_derived").exists()


def test_instrument_sets_merge_per_frame_in_draw_order(tmp_path):
    raw = make_raw(tmp_path)
    by, st = _run(INST, raw)
    assert len(by) == 3 and st["frames_merged"] == 1 and st["set:instrument"] == 2 and st["set:auxiliary_tool"] == 2
    natives = [lab["native"] for lab in INST["labels"]]
    ids = {n: i + 1 for i, n in enumerate(natives)}
    both = by[f"{I}/insseg/INSSEG_01/0.mp4_/{F1}"]                  # the image of the first set that holds the frame
    assert both["sets"] == ["instrument", "auxiliary_tool"] and both["group"] == "video_01"
    assert both["mask_labels"] == ["cannula", "grasper", "suturing-instrument", "thread"]
    assert both["mask_values"] == {str(ids[n]): n for n in ("grasper", "suturing-instrument", "thread", "cannula")}
    assert Path(both["mask"]) == raw / "_derived" / "merged_masks" / "video_01" / "0.mp4_" / F1
    lm = _lm(both)
    assert lm[6, 6] == ids["thread"] and lm[0, 35] == ids["cannula"]         # the thread over the grasper
    assert lm[0, 0] == ids["grasper"] and lm[28, 25] == ids["suturing-instrument"]   # instruments over the cannula ring
    assert lm[4, 4] == ids["grasper"] and lm[25, 25] == ids["suturing-instrument"]
    assert set(np.unique(lm).tolist()) == {0, ids["grasper"], ids["suturing-instrument"], ids["thread"], ids["cannula"]}
    assert sorted(both["box_labels"]) == ["grasper", "suturing-instrument", "thread"]
    assert st["no_box_label:cannula"] == 1 and not st.get("box_dropped_large:cannula")    # cannula: mask only
    assert not [k for k in st if k.startswith("label_hidden_by_merge")]
    split_ring, _ = _run(INST, raw, no_box_labels=[])                    # the ring, cut by the instruments, into 2 pieces
    assert split_ring[f"{I}/insseg/INSSEG_01/0.mp4_/{F1}"]["box_labels"].count("cannula") == 2
    inst_only = by[f"{I}/insseg/INSSEG_01/0.mp4_/{F2}"]
    assert inst_only["sets"] == ["instrument"] and inst_only["mask"].endswith(f"insseg_mask/INSSEG_01/0.mp4_/{F2[:-4]}_mask.png")
    assert inst_only["mask_values"] == {"36": "grasper", "182": "sealer-divider"}
    assert inst_only["box_labels"] == ["sealer-divider"]                   # the 4-px grasper tip stays mask-grounded
    aux_only = by[f"{T}/tool/INSSEG_02/1.mp4_/{F3}"]
    assert aux_only["sets"] == ["auxiliary_tool"] and aux_only["mask_values"] == {"60": "morcellator"}
    assert aux_only["boxes"] == [[3.0, 3.0, 10.0, 20.0]] and aux_only["group"] == "video_02"


def test_merge_keeps_instrument_pixels_where_no_auxiliary_tool_lies(tmp_path):
    raw = make_raw(tmp_path)
    _png_mask(raw / T / "tool_mask" / "INSSEG_01" / "0.mp4_" / f"{F1[:-4]}_mask.png", [(120, 5, 5, 15, 8)])
    by, _ = _run(INST, raw)
    ids = {lab["native"]: i + 1 for i, lab in enumerate(INST["labels"])}
    rec = by[f"{I}/insseg/INSSEG_01/0.mp4_/{F1}"]
    lm = _lm(rec)
    assert rec["mask_labels"] == ["grasper", "suturing-instrument", "thread"]
    assert lm[0, 0] == ids["grasper"] and lm[25, 25] == ids["suturing-instrument"] and lm[6, 6] == ids["thread"]
    assert lm[6, 9] == ids["thread"]                                     # overlap pixel: the auxiliary tool wins
    assert sorted(rec["box_labels"]) == ["grasper", "suturing-instrument", "thread"]


def test_a_label_wholly_covered_by_a_later_one_is_dropped_and_counted(tmp_path):
    tool_mask = Path(T) / "tool_mask" / "INSSEG_01" / "0.mp4_" / f"{F1[:-4]}_mask.png"
    raw = make_raw(tmp_path)
    _png_mask(raw / tool_mask, [(60, 0, 0, 12, 12)])                      # a morcellator (drawn late) over the grasper
    by, st = _run(INST, raw)
    rec = by[f"{I}/insseg/INSSEG_01/0.mp4_/{F1}"]
    assert rec["mask_labels"] == ["morcellator", "suturing-instrument"] and st["label_hidden_by_merge:grasper"] == 1
    assert set(rec["mask_values"].values()) == {"morcellator", "suturing-instrument"}
    raw2 = make_raw(tmp_path / "b")
    _png_mask(raw2 / tool_mask, [(255, 0, 0, 12, 12)])                    # a cannula (drawn first) under it: kept
    by2, st2 = _run(INST, raw2)
    assert by2[f"{I}/insseg/INSSEG_01/0.mp4_/{F1}"]["mask_labels"] == ["cannula", "grasper", "suturing-instrument"]
    assert not [k for k in st2 if k.startswith("label_hidden_by_merge")]
    by3, st3 = _run(INST, raw2, draw_order=None)                         # default order (sets in turn): cannula on top
    assert by3[f"{I}/insseg/INSSEG_01/0.mp4_/{F1}"]["mask_labels"] == ["cannula", "suturing-instrument"]
    assert st3["label_hidden_by_merge:grasper"] == 1


def test_both_entries_share_video_groups_and_holdout_side(tmp_path):
    raw = make_raw(tmp_path)
    a, _ = _run(ANAT, raw, holdout_frac=0.5)
    i, _ = _run(INST, raw, holdout_frac=0.5)
    side = defaultdict(set)
    for r in list(a.values()) + list(i.values()):
        side[r["group"]].add(r["split"])
    assert set(side) == {"video_01", "video_02"} and all(len(v) == 1 for v in side.values())
    zero, _ = _run(INST, raw, holdout_frac=0)
    assert {r["split"] for r in zero.values()} == {"train"}


def test_guards_raise(tmp_path):
    raw = make_raw(tmp_path)
    with pytest.raises(AdapterError, match="expected"):
        _run(INST, raw, expected={"instrument": 3})
    with pytest.raises(AdapterError, match="after merging"):
        _run(INST, raw, expected={"frames": 4})
    bad = copy.deepcopy(INST["adapter_args"]["sets"])
    bad[0]["mask_values"] = {36: "grasper", 255: "needle holder"}
    with pytest.raises(AdapterError, match="not in the registry"):
        _run(INST, raw, sets=bad)
    with pytest.raises(AdapterError, match="no_box_labels"):
        _run(INST, raw, no_box_labels=["trocar"])
    with pytest.raises(AdapterError, match="draw_order"):
        _run(INST, raw, draw_order=INST["adapter_args"]["draw_order"][:-1])
    with pytest.raises(AdapterError, match="draw_order"):
        _run(INST, raw, draw_order=INST["adapter_args"]["draw_order"][:-1] + ["grasper"])
    _png_mask(raw / I / "insseg_mask" / "INSSEG_01" / "0.mp4_" / f"{F2[:-4]}_mask.png", [(37, 0, 0, 5, 5)])
    with pytest.raises(AdapterError, match="outside"):
        _run(INST, raw)
    raw2 = make_raw(tmp_path / "b")
    (raw2 / T / "tool" / "INSSEG_01" / "0.mp4_" / F1).write_bytes((raw2 / I / "insseg" / "INSSEG_01" / "0.mp4_" / F2).read_bytes())
    with pytest.raises(AdapterError, match="differ"):
        _run(INST, raw2)
    raw3 = make_raw(tmp_path / "c")
    (raw3 / A / "ganseg_mask" / "GANSEG_02" / "1.mp4_" / f"{F3[:-4]}_mask.png").unlink()
    with pytest.raises(AdapterError, match="no mask"):
        _run(ANAT, raw3)
    raw4 = make_raw(tmp_path / "d")
    _png_rgb(raw4 / A / "ganseg" / "GANSEG_01" / "0.mp4_" / "1_000100_00-00-03.png", 5)     # part number disagrees
    with pytest.raises(AdapterError, match="unexpected file"):
        _run(ANAT, raw4)
    raw5 = make_raw(tmp_path / "e")
    _png_mask(raw5 / A / "ganseg_mask" / "GANSEG_01" / "0.mp4_" / "extra_mask.png", [])
    with pytest.raises(AdapterError, match="mask files"):
        _run(ANAT, raw5)
    raw6 = make_raw(tmp_path / "f")
    small = np.zeros((H - 2, W), np.uint8)
    Image.fromarray(small).save(raw6 / A / "ganseg_mask" / "GANSEG_01" / "0.mp4_" / f"{F1[:-4]}_mask.png")
    with pytest.raises(AdapterError, match="grey label map"):
        _run(ANAT, raw6)
    with pytest.raises(AdapterError, match="missing"):
        _run(ANAT, tmp_path / "nothing")


def test_frame_counts_names_only(tmp_path):
    raw = make_raw(tmp_path)
    assert m.frame_counts(raw, INST["adapter_args"]["sets"]) == Counter({"instrument": 2, "auxiliary_tool": 2, "frames": 3})
    assert m.frame_counts(raw, ANAT["adapter_args"]["sets"]) == Counter({"anatomy": 2, "frames": 2})


# ---- registry entries and ledger ------------------------------------------------------------------------------------------------
BASE = "http://ftp.itec.aau.at/datasets/GynSurge/Semantic_Segmentation_Dataset/"


def test_registry_entries_agree_with_the_module():
    for e in (ANAT, INST):
        assert e["adapter"] == "custom" and e["source"]["download_group"] == "gynsurg"
        assert e["split"]["use"] == ["train", "val"] and e["split"]["group_key"] == "video_id"
        assert "holdout_frac" not in e["adapter_args"]                    # core's default (0.08) by video
        assert {t["type"] for t in e["tasks"]} == {"grounded_mask", "grounded_box"}
        natives = [lab["native"] for lab in e["labels"]]
        mapped = [n for s in e["adapter_args"]["sets"] for n in s["mask_values"].values()]
        assert sorted(natives) == sorted(mapped) and len(set(mapped)) == len(mapped)
        assert e["license"]["tier"] == "C" and e["license"]["permission"] and e["mmbu_source_risk"] == "nc_hidden_only"
        for s in e["adapter_args"]["sets"]:
            assert all(0 < int(v) <= 255 for v in s["mask_values"])
    assert [lab["native"] for lab in ANAT["labels"]] == ["uterus", "ovary", "fallopian tube"]
    assert ANAT["adapter_args"]["sets"][0]["mask_values"] == {85: "uterus", 170: "fallopian tube", 255: "ovary"}
    aux = INST["adapter_args"]["sets"][1]
    assert aux["name"] == "auxiliary_tool" and aux["mask_values"] == {60: "morcellator", 120: "thread", 190: "trocar sleeve",
                                                                      255: "cannula"}
    assert INST["adapter_args"]["expected"] == {"instrument": 4992, "auxiliary_tool": 1579, "frames": 5456}
    order = INST["adapter_args"]["draw_order"]
    assert sorted(order) == sorted(lab["native"] for lab in INST["labels"]) and order[0] == "cannula"
    assert order[-3:] == ["morcellator", "trocar sleeve", "thread"] and "draw_order" not in ANAT["adapter_args"]
    assert INST["adapter_args"]["no_box_labels"] == ["cannula"] and "no_box_labels" not in ANAT["adapter_args"]
    assert ANAT["adapter_args"]["expected"] == {"anatomy": 725, "frames": 725}
    refs = {r.get("filename"): r for e in (ANAT, INST) for r in e["source"]["download"]}
    assert refs["GynSurg_Anatomy_Dataset.zip"]["bytes"] == 344889958
    assert refs["GynSurg_Instrument_Dataset.zip"]["bytes"] == 2375578777
    assert refs["GynSurg_Auxiliary_Tool_Dataset.zip"]["bytes"] == 764548828
    assert {refs[f]["md5"] for f in refs if f} == {"36e5ba394ca193ee54d4225ef3c72b89", "be7d4d01faf46dcf583f7147dcae570a",
                                                   "f2053a95dbda37319a684df56d3a1768"}
    assert all(r["ref"] == BASE + f for f, r in refs.items() if f)
    orig = [r for r in INST["source"]["download"] if r["ref"].endswith("Instrument_Anatomy_Original_Dataset.zip")]
    assert len(orig) == 1 and orig[0]["optional"] is True and "filename" not in orig[0]     # never fetched
    vc = INST["adapter_args"]["verified_counts"]
    assert sum(vc["records"].values()) == 5456 and sum(vc["sets"].values()) == 5456
    assert vc["sets"]["instrument"] + vc["sets"]["instrument+auxiliary_tool"] == 4992
    assert vc["sets"]["auxiliary_tool"] + vc["sets"]["instrument+auxiliary_tool"] == 1579
    assert sum(ANAT["adapter_args"]["verified_counts"]["records"].values()) == 725


def test_ledger_rows_match_the_permission():
    # 2026-12-01 (user decision): redistribution_ok corrected to false, as the written permission forbids redistribution;
    # the rows then wait for the user's own stamp (tools/stamp_ledger_rows.py), so both states are valid here.
    for ds in ("gynsurg_anatomy", "gynsurg_instruments"):
        row = load_ledger()[ds]
        assert row["redistribution_ok"] == "False"
        assert "route change 2026-11-30" in row["notes"]
        assert row["status"] in ("approved", "pending")
        if row["status"] == "approved":
            assert_dataset_approved(ds)


# ---- real data (skipped when the release or its caches are not on disk) ------------------------------------------------------------
LISTS = {"GynSurg_Anatomy_Dataset.zip": 1450, "GynSurg_Instrument_Dataset.zip": 9984, "GynSurg_Auxiliary_Tool_Dataset.zip": 3158}


@pytest.mark.skipif(not all((REAL / "_downloads" / f"{z}.members.txt").is_file() for z in LISTS), reason="member lists not on disk")
def test_real_member_lists_match_the_review():
    for z, n in LISTS.items():
        rows = [x.split("\t") for x in (REAL / "_downloads" / f"{z}.members.txt").read_text().splitlines()
                if not x.startswith("#")]
        assert len(rows) == n and {k for k, _, _ in rows} == {"keep"} and not [x for _, _, x in rows if SPLIT_WORD.search(x)]
        assert all(x.endswith(".png") for _, _, x in rows)


@pytest.mark.skipif(not (REAL / "GynSurg_Instrument_Dataset").is_dir() or not (REAL / "GynSurg_Anatomy_Dataset").is_dir(),
                    reason="GynSurg release not on disk")
def test_real_frame_counts_names_only():
    assert m.frame_counts(REAL, INST["adapter_args"]["sets"]) == Counter(INST["adapter_args"]["expected"])
    assert m.frame_counts(REAL, ANAT["adapter_args"]["sets"]) == Counter(ANAT["adapter_args"]["expected"])


@pytest.mark.parametrize("entry", [ANAT, INST], ids=["anatomy", "instruments"])
def test_real_cache_matches_verified_counts(entry):
    path = compact_root() / entry["id"] / "records.jsonl"
    if not path.is_file():
        pytest.skip("cache not built")
    recs = [json.loads(x) for x in path.read_text().splitlines()]
    vc = entry["adapter_args"]["verified_counts"]
    assert dict(Counter(r["split"] for r in recs)) == vc["records"]
    groups = defaultdict(set)
    labels = defaultdict(Counter)
    for r in recs:
        groups[r["split"]].add(r["group"])
        for lab in r["mask_labels"]:
            labels[lab][r["split"]] += 1
        assert r["official_split"] == "train" and r["group"] == r["video"] and re.fullmatch(r"video_(0[1-9]|10)", r["group"])
    assert {k: len(v) for k, v in groups.items()} == vc["groups"]
    assert {k: dict(v) for k, v in labels.items()} == vc["labels"]
    assert dict(Counter(r["split"] for r in recs if r["boxes"])) == vc["box_records"]
    assert sum(len(r["boxes"]) for r in recs) == vc["boxes"]
    if "sets" in vc:
        assert dict(Counter("+".join(r["sets"]) for r in recs)) == vc["sets"]
