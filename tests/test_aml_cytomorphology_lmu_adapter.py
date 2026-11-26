"""AML-Cytomorphology_LMU adapter: the registry entry agrees with the module and with annotations.dat, and a tiny
synthetic package tree (annotations.dat plus class folders with fetcher markers and transfer leftovers) gives the
expected records, groups, drops, skips and errors. While the raw download is on disk, the table, the image set, the
package's md5 list, the DocumentName-tagged smears and the listed same-cell copies are also checked on the real files."""
import copy
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, iter_dataset
from data_engine.adapters.custom import aml_cytomorphology_lmu as m
from data_engine.download import raw_dir

ENTRY = yaml.safe_load((Path(__file__).resolve().parents[1] /
                        "data_engine/registry/datasets/aml_cytomorphology_lmu.yaml").read_text())
CLASSES = sorted(lab["native"] for lab in ENTRY["labels"])
CODES = ["BAS", "EBO", "EOS", "KSC", "LYA", "LYT", "MMZ", "MOB", "MON", "MYB", "MYO", "NGB", "NGS", "PMB", "PMO"]  # abbreviations.txt
TABLE = {"BAS": 79, "EBO": 78, "EOS": 424, "KSC": 15, "LYA": 11, "LYT": 3_937, "MMZ": 15, "MOB": 26, "MON": 1_789,
         "MYB": 42, "MYO": 3_268, "NGB": 109, "NGS": 8_484, "PMB": 18, "PMO": 70}   # annotations.dat gold column (18,365)
DATA_KEYS = ("expected_counts", "smear_groups", "copies_conflicting", "copies_same_class")
COPY_OFFSETS = {("MON_0890", "MON_1765"): (5, -17), ("MON_0688", "MON_1496"): (-24, 38),     # copies_evidence:
                ("BAS_0017", "BAS_0026"): (-38, -11), ("NGB_0011", "NGS_5275"): (-16, 14),   # A(p) = B(p + d)
                ("BAS_0012", "NGS_0735"): (36, 46)}


def _entry(**args) -> dict:
    """The registry entry with its operational args, minus everything that names real images or counts."""
    e = copy.deepcopy(ENTRY)
    e["adapter_args"] = {k: v for k, v in e["adapter_args"].items() if k not in DATA_KEYS} | args
    return e


def _tif(path: Path, seed: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    a = np.random.default_rng(seed).integers(0, 255, (8, 8, 4), dtype=np.uint8)
    a[..., 3] = 255
    Image.fromarray(a, "RGBA").save(path, "TIFF")


def _write_table(raw: Path, lines: list[str]) -> None:
    (raw / m.DEFAULT_TABLE).write_text("".join(f"{line}\n" for line in lines))


def _tree(raw: Path) -> tuple[Path, list[str]]:
    """Two images per class (re-annotated in a few patterns), the fetcher markers, and files that must be skipped."""
    root = raw / m.DEFAULT_ROOT
    lines = []
    for i, c in enumerate(CLASSES):
        for k in (1, 2):
            _tif(root / c / f"{c}_{k:04d}.tiff", 10 * i + k)
            lines.append(f"{c}/{c}_{k:04d}.tiff {c} nan nan")
        (root / c / ".aspera_done").write_text("{}")                # include-mode markers sit in the class folders
    (root / ".aspera_done").write_text("{}")
    (root / "AML-Cytomorphology.sums").write_text("")
    lines[0] = "BAS/BAS_0001.tiff BAS BAS BAS"                     # both re-annotators agree
    lines[1] = "BAS/BAS_0002.tiff BAS UNC EOS"                     # one UNC, one different class
    lines[2] = "EBO/EBO_0001.tiff EBO EBO UNC"
    _write_table(raw, lines)
    (root / "BAS" / "BAS_0003.tiff.partial").write_bytes(b"x")     # interrupted FASP transfer
    (root / "BAS" / ".DS_Store").write_bytes(b"x")
    _tif(root / "EOS" / "BAS_0009.tiff")                           # name says BAS, folder EOS
    (root / "NGS" / "deeper").mkdir()
    return root, lines


def _table_stems() -> set[str]:
    return {f"{c}_{i:04d}" for c, n in TABLE.items() for i in range(1, n + 1)}


def test_registry_entry_matches_module():
    assert CLASSES == CODES and len(CLASSES) == 15
    a = ENTRY["adapter_args"]
    assert ENTRY["adapter"] == "custom" and a["root"] == m.DEFAULT_ROOT and a["table"] == m.DEFAULT_TABLE
    assert ENTRY["split"]["official"] == "none" and ENTRY["split"]["group_key"] == "image (smear group where known)"
    assert "group_from" not in a and "split_from" not in a
    assert a["expected_counts"] == TABLE and sum(TABLE.values()) == 18_365
    present = _table_stems()
    drop = m.drop_plan(a, present)
    assert Counter(drop.values()) == Counter({"skip:copy_conflicting_label": 4, "skip:copy_same_class": 3})
    assert {tuple(g) for k in ("copies_conflicting", "copies_same_class") for g in a[k]} == set(COPY_OFFSETS)
    for g in a["copies_same_class"]:
        assert g == sorted(g) and g[0] not in drop                 # the lowest index is the one kept
    smear = m.smear_groups(a, present)
    assert len(a["smear_groups"]) == 485 and len(smear) == 1_038 == sum(len(g) for g in a["smear_groups"])
    for s1, s2 in COPY_OFFSETS:                                    # crops of one cell come from one smear
        assert smear[s1] == smear[s2]
    lost = Counter(s[:3] for s in drop)
    mc = a["measured_counts"]
    assert sorted(mc["train"]) == sorted(mc["holdout"]) == CLASSES
    assert {c: mc["train"][c] + mc["holdout"][c] for c in CLASSES} == {c: TABLE[c] - lost[c] for c in CLASSES}
    assert sum(mc["holdout"].values()) == 1_495 and sum(mc["train"].values()) == 16_863


def test_end_to_end_records_groups_and_skips(tmp_path):
    root, lines = _tree(tmp_path)
    st = Counter()
    recs = list(iter_dataset(_entry(), tmp_path, stats=st, source="raw"))
    assert st["invalid_records"] == 0
    assert st["skip:not_tiff_name"] == 2 and st["skip:name_folder_mismatch"] == 1 and st["skip:unexpected_folder"] == 1
    assert st["skip:empty_file"] == 0
    assert st["reannotated"] == 3 and st["reannotation_both_agree"] == 1
    assert st["reannotation_unc"] == 2 and st["reannotation_differs"] == 1
    assert len(recs) == 2 * len(CLASSES)
    assert [r["relpath"] for r in recs] == [f"{m.DEFAULT_ROOT}/{line.split()[0]}" for line in lines]   # table order
    ctx = Context(ENTRY, tmp_path, tmp_path, ENTRY["adapter_args"])
    for r in recs:
        rel_in = r["relpath"][len(m.DEFAULT_ROOT) + 1:]
        assert r["official_split"] == "train" and r["group"] == rel_in and r["split"] == ctx.assign(rel_in)
        assert Path(r["image"]) == root / rel_in and Path(r["image"]).is_file()
        assert r["labels"] == [rel_in.split("/")[0]] == [Path(rel_in).name[:3]]
        assert not (r["boxes"] or r["mask"] or r["mask_labels"])
    assert Counter(r["labels"][0] for r in recs) == Counter({c: 2 for c in CLASSES})
    assert {r["dataset_id"] for r in recs} == {"aml_cytomorphology_lmu"}


@pytest.mark.parametrize("line, match", [
    ("BAS/BAS_0001.tiff BAS nan", "has 3 fields"),
    ("BAS/BAS_0001.tiff BAS nan nan extra", "has 5 fields"),
    ("BAS/BAS_0001.tiff EOS nan nan", "is not '<gold>/<gold>_<NNNN>.tiff'"),
    ("BAS/EOS_0001.tiff BAS nan nan", "is not '<gold>/<gold>_<NNNN>.tiff'"),
    ("BAS/BAS_001.tiff BAS nan nan", "is not '<gold>/<gold>_<NNNN>.tiff'"),
    ("BAS/BAS_0001.tif BAS nan nan", "is not '<gold>/<gold>_<NNNN>.tiff'"),
    ("XYZ/XYZ_0001.tiff XYZ nan nan", "unknown class 'XYZ'"),
    ("BAS/BAS_0001.tiff BAS XYZ nan", r"unknown re-annotation \['XYZ'\]"),
    ("BAS/BAS_0001.tiff BAS nan none", r"unknown re-annotation \['none'\]"),
    ("BAS/BAS_0002.tiff BAS nan nan", "repeats 'BAS/BAS_0002.tiff'"),
])
def test_table_is_validated(tmp_path, line, match):
    _, lines = _tree(tmp_path)
    _write_table(tmp_path, lines[:1] + [line] + lines[1:])
    with pytest.raises(AdapterError, match=match):
        list(iter_dataset(_entry(), tmp_path, source="raw"))


def test_missing_table_raises(tmp_path):
    _tree(tmp_path)
    (tmp_path / m.DEFAULT_TABLE).unlink()
    with pytest.raises(AdapterError, match="annotation table .* not found"):
        list(iter_dataset(_entry(), tmp_path, source="raw"))


def test_blank_lines_are_ignored(tmp_path):
    _, lines = _tree(tmp_path)
    _write_table(tmp_path, lines[:3] + ["", "   "] + lines[3:])
    assert len(list(iter_dataset(_entry(), tmp_path, source="raw"))) == 2 * len(CLASSES)


def test_class_folders_must_match_registry(tmp_path):
    root, _ = _tree(tmp_path)
    (root / "XYZ").mkdir()
    with pytest.raises(AdapterError, match="differ from the registry natives"):
        list(iter_dataset(_entry(), tmp_path, source="raw"))
    (root / "XYZ").rmdir()
    for f in (root / "PMB").iterdir():
        f.unlink()
    (root / "PMB").rmdir()
    with pytest.raises(AdapterError, match="differ from the registry natives"):
        list(iter_dataset(_entry(), tmp_path, source="raw"))


def test_images_must_match_the_table(tmp_path):
    root, lines = _tree(tmp_path)
    (root / "MON" / "MON_0002.tiff").unlink()                     # a row without its image
    with pytest.raises(AdapterError, match=r"1 annotated images missing on disk \(e.g. \['MON/MON_0002.tiff'\]"):
        list(iter_dataset(_entry(), tmp_path, source="raw"))
    (root / "MON" / "MON_0002.tiff").write_bytes(b"")              # an interrupted transfer: skipped, so still missing
    st = Counter()
    with pytest.raises(AdapterError, match="1 annotated images missing on disk"):
        list(iter_dataset(_entry(), tmp_path, stats=st, source="raw"))
    assert st["skip:empty_file"] == 1
    _tif(root / "MON" / "MON_0002.tiff")
    _tif(root / "MON" / "MON_0003.tiff")                           # an image without a row
    with pytest.raises(AdapterError, match=r"1 images without an annotation row \(e.g. \['MON/MON_0003.tiff'\]"):
        list(iter_dataset(_entry(), tmp_path, source="raw"))
    (root / "MON" / "MON_0003.tiff").unlink()
    assert len(list(iter_dataset(_entry(), tmp_path, source="raw"))) == 2 * len(CLASSES)


def test_expected_counts_guard_the_table(tmp_path):
    _tree(tmp_path)
    good = {c: 2 for c in CLASSES}
    assert len(list(iter_dataset(_entry(expected_counts=good), tmp_path, source="raw"))) == 2 * len(CLASSES)
    with pytest.raises(AdapterError, match=r"NGS.: .2 \(expected 3\)"):
        list(iter_dataset(_entry(expected_counts=good | {"NGS": 3}), tmp_path, source="raw"))
    with pytest.raises(AdapterError, match="not the natives"):
        list(iter_dataset(_entry(expected_counts={k: v for k, v in good.items() if k != "LYA"}), tmp_path, source="raw"))


def test_listed_copies_are_dropped(tmp_path):
    _tree(tmp_path)
    st = Counter()
    args = {"copies_conflicting": [["BAS_0001", "EOS_0002"]], "copies_same_class": [["MON_0001", "MON_0002"]]}
    recs = list(iter_dataset(_entry(**args), tmp_path, stats=st, source="raw"))
    assert st["skip:copy_conflicting_label"] == 2 and st["skip:copy_same_class"] == 1
    stems = {Path(r["relpath"]).stem for r in recs}
    assert len(recs) == 2 * len(CLASSES) - 3 and "MON_0001" in stems                 # the first listed copy is kept
    assert not stems & {"BAS_0001", "EOS_0002", "MON_0002"}
    assert st["reannotated"] == 3                                  # re-annotation statistics cover the whole table


@pytest.mark.parametrize("args, match", [
    ({"copies_conflicting": [["MON_0002", "PMO_0009"]]}, r"not in the table: \['PMO_0009'\]"),
    ({"copies_same_class": [["EBO_0009", "EBO_0002"]]}, "not in the table"),       # the kept member must exist too
    ({"copies_conflicting": [["EBO_0001", "EBO_0002"]]}, "must span two classes"),
    ({"copies_conflicting": [["EBO_0001"]]}, "two or more"),
    ({"copies_same_class": [["EBO_0001", "MON_0002"]]}, "must lie in one class"),
    ({"copies_same_class": [["EBO_0001", "EBO_0002"]], "copies_conflicting": [["EBO_0001", "MON_0002"]]},
     r"\['EBO_0001'\] listed twice"),
    ({"copies_same_class": [["EBO_1", "EBO_0002"]]}, "stems"),
    ({"copies_conflicting": [["EBO_0001.tiff", "MON_0002"]]}, "stems"),
    ({"copies_conflicting": {"a": ["EBO_0001", "MON_0002"]}}, "must be a list"),
])
def test_drop_lists_are_validated(tmp_path, args, match):
    _tree(tmp_path)
    with pytest.raises(AdapterError, match=match):
        list(iter_dataset(_entry(**args), tmp_path, source="raw"))


def test_smear_groups_group_the_listed_images(tmp_path):
    _tree(tmp_path)
    groups = [["NGS_0002", "MYO_0001"], ["BAS_0002", "BAS_0001", "EOS_0001"]]
    recs = list(iter_dataset(_entry(smear_groups=groups), tmp_path, source="raw"))
    by = {Path(r["relpath"]).stem: r for r in recs}
    assert by["MYO_0001"]["group"] == by["NGS_0002"]["group"] == "smear:MYO_0001"        # named by the lowest stem
    assert by["BAS_0001"]["group"] == by["BAS_0002"]["group"] == by["EOS_0001"]["group"] == "smear:BAS_0001"
    ctx = Context(ENTRY, tmp_path, tmp_path, ENTRY["adapter_args"])
    assert by["MYO_0001"]["split"] == by["NGS_0002"]["split"] == ctx.assign("smear:MYO_0001")   # one side per smear
    others = [r for s, r in by.items() if s not in {"MYO_0001", "NGS_0002", "BAS_0001", "BAS_0002", "EOS_0001"}]
    assert len(others) == 2 * len(CLASSES) - 5
    assert all(r["group"] == r["relpath"][len(m.DEFAULT_ROOT) + 1:] for r in others)        # every other image: itself


def test_dropped_copies_leave_their_smear_group(tmp_path):
    _tree(tmp_path)
    args = {"copies_same_class": [["MON_0001", "MON_0002"]], "smear_groups": [["MON_0001", "MON_0002", "LYT_0001"]]}
    by = {Path(r["relpath"]).stem: r for r in iter_dataset(_entry(**args), tmp_path, source="raw")}
    assert "MON_0002" not in by and by["MON_0001"]["group"] == by["LYT_0001"]["group"] == "smear:LYT_0001"


@pytest.mark.parametrize("groups, match", [
    ([["MYO_0009", "MYO_0001"]], r"not in the table: \['MYO_0009'\]"),
    ([["MYO_0001", "NGS_0002"], ["NGS_0001", "MYO_0001"]], r"\['MYO_0001'\] listed twice in smear_groups"),
    ([["MYO_0001", "MYO_0001"]], "listed twice"),
    ([["MYO_1", "NGS_0002"]], "stems"),
    ([["MYO_0001.tiff", "NGS_0002"]], "stems"),
    ([["MYO_0001"]], "two or more"),
    ([[]], "two or more"),
    ({"s1": ["MYO_0001", "NGS_0002"]}, "must be a list"),
])
def test_smear_groups_are_validated(tmp_path, groups, match):
    _tree(tmp_path)
    with pytest.raises(AdapterError, match=match):
        list(iter_dataset(_entry(smear_groups=groups), tmp_path, source="raw"))


def test_class_images_lists_names_only(tmp_path):
    d = tmp_path / "LYT"
    d.mkdir()
    for name in ("LYT_0002.tiff", "LYT_0001.tiff", "LYT_0010.tiff"):
        (d / name).write_bytes(b"not a tiff")                      # never opened or decoded: listed by name
    (d / "LYT_0003.tiff").write_bytes(b"")
    (d / ".aspera_done").write_text("{}")
    (d / "LYT_0004.tiff.aspera-ckpt").write_bytes(b"x")
    st = Counter()
    assert m.class_images(d, "LYT", st) == ["LYT_0001.tiff", "LYT_0002.tiff", "LYT_0010.tiff"]
    assert st == Counter({"skip:empty_file": 1, "skip:not_tiff_name": 1})


def _raw_root() -> Path:
    root = raw_dir(ENTRY) / m.DEFAULT_ROOT
    if not (root / "NGS").is_dir():
        pytest.skip("raw files not on disk (raw released)")
    return root


def test_table_and_images_on_the_raw_files():
    """The downloaded table holds TABLE per class, and the received package holds exactly its images."""
    root = _raw_root()
    rows = m.read_table(root.parents[1] / m.DEFAULT_TABLE, set(CLASSES))
    assert Counter(g for _, g, _, _ in rows) == Counter(TABLE)
    st = Counter()
    on_disk = {f"{c}/{n}" for c in CLASSES for n in m.class_images(root / c, c, st)}
    assert on_disk == {rel for rel, _, _, _ in rows} and not st
    sums = root / "AML-Cytomorphology.sums"
    listed = {path.strip() for _, path in (line.split(None, 1) for line in sums.read_text().splitlines() if line)}
    assert listed == on_disk


def test_listed_evidence_on_the_raw_files():
    """smear_evidence (1): the 30 DocumentName-tagged TIFFs (found by their larger header) name 8 source cases, the
    tagged images of one case share a smear group and no group holds two cases. copies_evidence: each listed pair is
    one cell cropped twice, pixel-identical over the common opaque overlap at its documented offset."""
    root = _raw_root()
    smear = m.smear_groups(ENTRY["adapter_args"], _table_stems())
    case_of = {}
    for c in CLASSES:
        for e in (root / c).iterdir():
            if e.suffix == ".tiff" and e.stat().st_size != 640_154:
                with Image.open(e) as im:
                    doc = im.tag_v2[269]
                cm = re.match(r"^(\d{2})[-_](\d{4})_Slot\d+_", doc.rsplit("/", 1)[-1])
                assert cm, e.name
                case_of[e.stem] = cm.group(1) + cm.group(2)
    assert len(case_of) == 30 and len(set(case_of.values())) == 8
    by_case = {}
    for s, k in case_of.items():
        by_case.setdefault(k, []).append(s)
    assert sorted(len(v) for v in by_case.values()) == [1, 1, 1, 1, 1, 4, 4, 17]
    for stems in by_case.values():
        if len(stems) > 1:
            groups = {smear.get(s) for s in stems}
            assert len(groups) == 1 and None not in groups
    group_cases = {}
    for s, k in case_of.items():
        if s in smear:
            group_cases.setdefault(smear[s], set()).add(k)
    assert all(len(v) == 1 for v in group_cases.values())
    for (s1, s2), (dy, dx) in COPY_OFFSETS.items():
        a = np.asarray(Image.open(root / s1[:3] / f"{s1}.tiff"))
        b = np.asarray(Image.open(root / s2[:3] / f"{s2}.tiff"))
        y0, y1, x0, x1 = max(0, -dy), min(400, 400 - dy), max(0, -dx), min(400, 400 - dx)
        pa, pb = a[y0:y1, x0:x1], b[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
        both = (pa[..., 3] == 255) & (pb[..., 3] == 255)
        assert both.sum() > 100_000 and (pa[..., :3] == pb[..., :3])[both].all(), (s1, s2)
        assert (dy * dy + dx * dx) ** 0.5 < 100
