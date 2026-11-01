"""Bone-Marrow-Cytomorphology MLL adapter: the registry entry agrees with the module, and a tiny synthetic package tree
(classes with and without numbered sub-folders, partial-transfer files, misplaced names) gives the expected records,
skips, drops, smear-run groups and errors. While the raw download is on disk, the listed corrupt file and the one
byte-identical copy pair are also checked on the real files."""
import copy
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, iter_dataset
from data_engine.adapters.custom import bone_marrow_cytomorphology_mll as m
from data_engine.download import raw_dir

ENTRY = yaml.safe_load((Path(__file__).resolve().parents[1] /
                        "data_engine/registry/datasets/bone_marrow_cytomorphology_mll.yaml").read_text())
CLASSES = sorted(lab["native"] for lab in ENTRY["labels"])
CODES = ["ABE", "ART", "BAS", "BLA", "EBO", "EOS", "FGC", "HAC", "KSC", "LYI", "LYT", "MMZ", "MON", "MYB", "NGB", "NGS",
         "NIF", "OTH", "PEB", "PLM", "PMO"]                  # TCIA 'Detailed Description - Abbreviations'
TABLE1 = {"ABE": 8, "ART": 19_630, "BAS": 441, "BLA": 11_973, "EBO": 27_395, "EOS": 5_883, "FGC": 47, "HAC": 409,
          "KSC": 42, "LYI": 65, "LYT": 26_242, "MMZ": 3_055, "MON": 4_040, "MYB": 6_557, "NGB": 9_968, "NGS": 29_424,
          "NIF": 3_538, "OTH": 294, "PEB": 2_740, "PLM": 7_629, "PMO": 11_994}     # Blood 2021 Table 1 (171,374 images)
DATA_KEYS = ("expected_counts", "copies_conflicting", "copies_same_class", "corrupt", "smear_runs")


def _entry(**args) -> dict:
    """The registry entry with its operational args, minus everything that names real images or counts."""
    e = copy.deepcopy(ENTRY)
    e["adapter_args"] = {k: v for k, v in e["adapter_args"].items() if k not in DATA_KEYS} | args
    return e


def _jpg(path: Path, seed: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.random.default_rng(seed).integers(0, 255, (8, 8, 3), dtype=np.uint8)).save(path, "JPEG")


def _tree(raw: Path) -> Path:
    """One image per class directly in its folder, NGS in numbered sub-folders, plus files that must be skipped."""
    root = raw / m.DEFAULT_ROOT
    root.mkdir(parents=True)
    for i, c in enumerate(CLASSES):
        if c != "NGS":
            _jpg(root / c / f"{c}_00001.jpg", i)
        (root / f"{c}.aspera_done").write_text("{}")              # fetcher markers sit next to the class folders
    for rel in ("0001-1000/NGS_00001.jpg", "0001-1000/NGS_00002.jpg", "1001-2000/NGS_01001.jpg"):
        _jpg(root / "NGS" / rel, 99)
    _jpg(root / "ABE" / "ABE_00002.jpg")
    (root / "ABE" / "ABE_00003.jpg.partial").write_bytes(b"x")     # interrupted FASP transfer
    (root / "ABE" / ".DS_Store").write_bytes(b"x")
    _jpg(root / "BAS" / "ABE_00009.jpg")                           # name says ABE, folder BAS
    _jpg(root / "NGS" / "0001-1000" / "NGS_01500.jpg")             # index outside its sub-folder
    _jpg(root / "NGS" / "misc" / "NGS_00003.jpg")                  # not a numbered sub-folder
    (root / "NGS" / "0001-1000" / "deeper").mkdir()
    (root / "PMO" / "PMO_00002.jpg").write_bytes(b"")              # empty file left by an interrupted transfer
    return root


def test_registry_entry_matches_module():
    assert CLASSES == CODES and len(CLASSES) == 21
    a = ENTRY["adapter_args"]
    assert ENTRY["adapter"] == "custom" and a["root"] == m.DEFAULT_ROOT
    assert ENTRY["split"]["official"] == "none"
    assert "group_from" not in a and "split_from" not in a
    assert a["expected_counts"] == TABLE1 and sum(a["expected_counts"].values()) == 171_374
    present = {f"{c}_{i:05d}" for c, n in TABLE1.items() for i in range(1, n + 1)}
    drop = m.drop_plan(a, present)                                 # well-formed, and every stem exists in the release
    assert set(drop.values()) <= {"skip:copy_conflicting_label", "skip:copy_same_class", "skip:corrupt_jpeg"}
    assert a["corrupt"] == ["MYB_05527"] and drop["MYB_05527"] == "skip:corrupt_jpeg"
    for g in a["copies_conflicting"]:
        assert all(drop[s] == "skip:copy_conflicting_label" for s in g) and len({s[:3] for s in g}) >= 2
    for g in a["copies_same_class"]:
        assert g[0] not in drop and all(drop[s] == "skip:copy_same_class" for s in g[1:])
        assert [int(s[4:]) for s in g] == sorted(int(s[4:]) for s in g)     # the lowest index is the one kept
    named = [s for k in ("copies_conflicting", "copies_same_class") for g in a[k] for s in g] + a["corrupt"]
    assert len(named) == len(set(named))                           # the groups are disjoint (connected components)
    runs = m.smear_runs(a, CLASSES, TABLE1)
    assert set(runs) == {"HAC"} and runs["HAC"][0][0] == 1 and runs["HAC"][-1][1] == TABLE1["HAC"]
    mc, lost = a["measured_counts"], Counter(s[:3] for s in drop)  # documented records = folder count minus the drops
    assert sorted(mc["train"]) == sorted(mc["holdout"]) == CLASSES
    assert {c: mc["train"][c] + mc["holdout"][c] for c in CLASSES} == {c: TABLE1[c] - lost[c] for c in CLASSES}
    assert sum(TABLE1.values()) - len(drop) == 171_045 and mc["holdout"]["HAC"] == 0


def test_end_to_end_layouts_and_skips(tmp_path):
    root = _tree(tmp_path)
    st = Counter()
    recs = list(iter_dataset(_entry(), tmp_path, stats=st, source="raw"))
    assert st["invalid_records"] == 0
    assert st["skip:not_jpg_name"] == 2 and st["skip:name_folder_mismatch"] == 1
    assert st["skip:index_outside_subfolder"] == 1 and st["skip:unexpected_folder"] == 2 and st["skip:empty_file"] == 1
    assert st["index_gaps:NGS"] == 998 and not [k for k in st if k.startswith("index_gaps:") and k != "index_gaps:NGS"]
    by = {r["relpath"]: r for r in recs}
    assert len(recs) == 20 + 1 + 3                                 # 20 single-image classes, ABE_00002, 3 NGS
    assert Counter(r["labels"][0] for r in recs) == Counter({**{c: 1 for c in CLASSES}, "ABE": 2, "NGS": 3})
    ngs = [r["relpath"] for r in recs if r["labels"] == ["NGS"]]
    assert ngs == [f"{m.DEFAULT_ROOT}/NGS/0001-1000/NGS_00001.jpg", f"{m.DEFAULT_ROOT}/NGS/0001-1000/NGS_00002.jpg",
                   f"{m.DEFAULT_ROOT}/NGS/1001-2000/NGS_01001.jpg"]   # index order across sub-folders
    ctx = Context(ENTRY, tmp_path, tmp_path, ENTRY["adapter_args"])
    for rel, r in by.items():
        assert r["official_split"] == "train" and r["group"] == rel and r["split"] == ctx.assign(rel)
        assert Path(r["image"]) == tmp_path / rel and Path(r["image"]).is_file()
        assert r["labels"] == [Path(rel).name[:3]] == [(tmp_path / rel).relative_to(root).parts[0]]
        assert not (r["boxes"] or r["mask"] or r["mask_labels"])
    assert {r["dataset_id"] for r in recs} == {"bone_marrow_cytomorphology_mll"}


def test_class_folders_must_match_registry(tmp_path):
    root = _tree(tmp_path)
    (root / "XYZ").mkdir()
    with pytest.raises(AdapterError, match="differ from the registry natives"):
        list(iter_dataset(_entry(), tmp_path, source="raw"))
    (root / "XYZ").rmdir()
    for f in (root / "OTH").iterdir():
        f.unlink()
    (root / "OTH").rmdir()
    with pytest.raises(AdapterError, match="differ from the registry natives"):
        list(iter_dataset(_entry(), tmp_path, source="raw"))
    with pytest.raises(AdapterError, match="differ from the registry natives"):
        list(iter_dataset(_entry(), tmp_path / "missing", source="raw"))


def test_expected_counts_guard_the_raw_copy(tmp_path):
    _tree(tmp_path)
    good = {c: 1 for c in CLASSES} | {"ABE": 2, "NGS": 3}
    assert len(list(iter_dataset(_entry(expected_counts=good), tmp_path, source="raw"))) == 24
    with pytest.raises(AdapterError, match=r"NGS.: .3 \(expected 4\)"):
        list(iter_dataset(_entry(expected_counts=good | {"NGS": 4}), tmp_path, source="raw"))
    with pytest.raises(AdapterError, match=r"PMO.: .1 \(expected 2\)"):            # the empty PMO_00002.jpg
        list(iter_dataset(_entry(expected_counts=good | {"PMO": 2}), tmp_path, source="raw"))
    with pytest.raises(AdapterError, match="not the natives"):
        list(iter_dataset(_entry(expected_counts={k: v for k, v in good.items() if k != "ABE"}), tmp_path, source="raw"))


def test_repeated_running_index_raises(tmp_path):
    root = _tree(tmp_path)
    _jpg(root / "ABE" / "0001-1000" / "ABE_00001.jpg")            # same index directly and in a sub-folder
    with pytest.raises(AdapterError, match="repeats a running index"):
        list(iter_dataset(_entry(), tmp_path, source="raw"))


def test_class_images_lists_names_only(tmp_path):
    d = tmp_path / "LYT"
    for rel in ("1001-2000/LYT_01001.jpg", "0001-1000/LYT_00002.jpg", "0001-1000/LYT_00001.jpg"):
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        (d / rel).write_bytes(b"not a jpeg")                       # never opened or decoded: listed by name
    (d / "0001-1000" / "LYT_00003.jpg").write_bytes(b"")
    st = Counter()
    assert m.class_images(d, "LYT", st) == [("0001-1000/LYT_00001.jpg", 1), ("0001-1000/LYT_00002.jpg", 2),
                                             ("1001-2000/LYT_01001.jpg", 1001)]
    assert st == Counter({"skip:empty_file": 1})


def _drops_tree(tmp_path) -> Path:
    root = _tree(tmp_path)
    for stem in ("MON_00002", "PMO_00003", "EBO_00002", "EBO_00003", "EBO_00004", "MYB_00002", "LYT_00002"):
        _jpg(root / stem[:3] / f"{stem}.jpg", 7)
    return root


def test_listed_copies_and_corrupt_files_are_dropped(tmp_path):
    _drops_tree(tmp_path)
    args = {"copies_conflicting": [["MON_00002", "PMO_00003"], ["EBO_00004", "LYT_00002"]],
            "copies_same_class": [["EBO_00002", "EBO_00003"]], "corrupt": ["MYB_00002"]}
    st = Counter()
    recs = list(iter_dataset(_entry(**args), tmp_path, stats=st, source="raw"))
    stems = {Path(r["relpath"]).stem for r in recs}
    assert st["skip:copy_conflicting_label"] == 4 and st["skip:copy_same_class"] == 1 and st["skip:corrupt_jpeg"] == 1
    assert {"MON_00002", "PMO_00003", "EBO_00004", "LYT_00002", "EBO_00003", "MYB_00002"}.isdisjoint(stems)
    assert {"EBO_00001", "EBO_00002", "MON_00001", "PMO_00001", "MYB_00001", "LYT_00001"} <= stems
    assert len(recs) == 24 + 7 - 6
    counts = {c: 1 for c in CLASSES} | {"ABE": 2, "NGS": 3, "MON": 2, "PMO": 2, "EBO": 4, "MYB": 2, "LYT": 2}
    assert len(list(iter_dataset(_entry(expected_counts=counts, **args), tmp_path, source="raw"))) == 25  # counts precede drops


@pytest.mark.parametrize("args, match", [
    ({"copies_conflicting": [["MON_00002", "PMO_00009"]]}, r"not on disk: \['PMO_00009'\]"),
    ({"corrupt": ["MYB_00005"]}, "not on disk"),
    ({"copies_same_class": [["EBO_00002", "EBO_00009"]]}, "not on disk"),
    ({"copies_same_class": [["EBO_00009", "EBO_00002"]]}, "not on disk"),        # the kept member must exist too
    ({"copies_conflicting": [["EBO_00002", "EBO_00003"]]}, "must span two classes"),
    ({"copies_conflicting": [["EBO_00002"]]}, "must span two classes"),
    ({"copies_same_class": [["EBO_00002", "MON_00002"]]}, "must lie in one class"),
    ({"copies_same_class": [["EBO_00002", "EBO_00003"]], "copies_conflicting": [["EBO_00002", "MON_00002"]]},
     "kept by copies_same_class but dropped"),
    ({"copies_same_class": [["EBO_00002", "EBO_00003"]], "corrupt": ["EBO_00002"]}, "kept by copies_same_class"),
    ({"corrupt": ["MYB_2"]}, "stems"),
    ({"corrupt": ["MYB_00002.jpg"]}, "stems"),
])
def test_drop_lists_are_validated(tmp_path, args, match):
    _drops_tree(tmp_path)
    with pytest.raises(AdapterError, match=match):
        list(iter_dataset(_entry(**args), tmp_path, source="raw"))


def test_smear_runs_group_consecutive_images(tmp_path):
    root = _tree(tmp_path)
    for i in range(2, 8):
        _jpg(root / "HAC" / f"HAC_{i:05d}.jpg", i)
    recs = list(iter_dataset(_entry(smear_runs={"HAC": [1, 4, 7]}), tmp_path, source="raw"))
    hac = {Path(r["relpath"]).stem: r for r in recs if r["labels"] == ["HAC"]}
    assert {s: r["group"] for s, r in hac.items()} == {
        **{f"HAC_{i:05d}": "HAC_run_00001-00003" for i in (1, 2, 3)},
        **{f"HAC_{i:05d}": "HAC_run_00004-00006" for i in (4, 5, 6)}, "HAC_00007": "HAC_run_00007-00007"}
    ctx = Context(ENTRY, tmp_path, tmp_path, ENTRY["adapter_args"])
    assert all(r["split"] == ctx.assign(r["group"]) for r in hac.values())          # one side per run
    others = [r for r in recs if r["labels"] != ["HAC"]]
    assert others and all(r["group"] == r["relpath"] for r in others)               # every other class: the image


@pytest.mark.parametrize("runs, match", [
    ({"HAC": [2, 4]}, "must start at 1"),
    ({"HAC": [1, 4, 4]}, "increase strictly"),
    ({"HAC": [1, 9]}, r"within 1\.\.7"),
    ({"XYZ": [1]}, "unknown class"),
])
def test_smear_runs_are_validated(tmp_path, runs, match):
    root = _tree(tmp_path)
    for i in range(2, 8):
        _jpg(root / "HAC" / f"HAC_{i:05d}.jpg", i)
    with pytest.raises(AdapterError, match=match):
        list(iter_dataset(_entry(smear_runs=runs), tmp_path, source="raw"))


def test_listed_evidence_on_the_raw_files():
    """The corrupt file does not decode and is the published file (the package's .sums lists its md5); MON_00437 and
    PMO_07208 are one file twice."""
    root = raw_dir(ENTRY) / m.DEFAULT_ROOT
    bad = root / "MYB" / "5001-6000" / "MYB_05527.jpg"
    if not bad.exists():
        pytest.skip("raw files not on disk (raw released)")
    md5 = "276d0bcdc35259dfc570e4c6bd17b5bf"
    assert hashlib.md5(bad.read_bytes()).hexdigest() == md5
    sums = raw_dir(ENTRY) / "_fetch" / "aspera" / "Bone-Marrow-Cytomorphology.sums"
    listed = {path: digest for digest, path in (line.split(None, 1) for line in sums.read_text().splitlines() if line)}
    assert len(listed) == 171_374 and listed[str(bad.relative_to(sums.parent))] == md5
    with pytest.raises(OSError, match="broken data stream"):
        with Image.open(bad) as im:
            im.load()
    a, b = root / "MON" / "0001-1000" / "MON_00437.jpg", root / "PMO" / "7001-8000" / "PMO_07208.jpg"
    assert a.read_bytes() == b.read_bytes()
    assert ["MON_00437", "PMO_07208"] in ENTRY["adapter_args"]["copies_conflicting"]
