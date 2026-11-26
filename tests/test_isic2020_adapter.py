"""ISIC 2020 adapter: the two registry entries agree with the module and with each other, and a tiny synthetic copy of
the release (ground truth, lesion table, duplicate list, train/ JPEGs) gives the expected records, skips, groups,
holdout sides and errors for both label spaces. While the raw download is on disk, the downloaded tables are also
checked against the publisher's S3 ETags and the measured counts, and extra_duplicates against the lesion table."""
import copy
import csv
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, iter_dataset
from data_engine.adapters.custom import isic2020 as m
from data_engine.download import raw_dir

REG = Path(__file__).resolve().parents[1] / "data_engine/registry/datasets"
MAL = yaml.safe_load((REG / "isic2020_malignancy.yaml").read_text())
DX = yaml.safe_load((REG / "isic2020_diagnosis.yaml").read_text())
HEADER = ["image_name", "patient_id", "sex", "age_approx", "anatom_site_general_challenge", "diagnosis",
          "benign_malignant", "target"]
V2_HEADER = HEADER[:2] + ["lesion_id"] + HEADER[2:]
SHARED = ("image_root", "image_suffix", "table", "expected_header", "image_col", "group_col", "lesion_table",
          "lesion_col", "duplicates_table", "duplicate_cols", "extra_duplicates", "holdout_namespace", "holdout_frac",
          "exclude_id_files", "expected_images", "expected_duplicate_pairs")
DATA_KEYS = ("expected_counts", "expected_images", "expected_duplicate_pairs", "extra_duplicates")
DX_COUNTS = {"unknown": 27_124, "nevus": 5_193, "melanoma": 584, "seborrheic keratosis": 135, "lentigo NOS": 44,
             "lichenoid keratosis": 37, "solar lentigo": 7, "cafe-au-lait macule": 1,
             "atypical melanocytic proliferation": 1}            # ISIC_2020_Training_GroundTruth.csv, 2026-11-01
DUP_DROPPED = {"unknown": 418, "melanoma": 3, "nevus": 2, "lichenoid keratosis": 2}   # second ids of the 425 pairs
EXTRA_DROPPED = {"unknown": 8}                                   # second ids of the 8 extra_duplicates (lesion ids)
MALFORMED_LESION = {"ISIC_3746471": "0"}                         # the only lesion id that is not IL_<7 digits>


def _entry(base: dict, **args) -> dict:
    """The registry entry with its operational args, minus everything that counts or names real images."""
    e = copy.deepcopy(base)
    e["adapter_args"] = {k: v for k, v in e["adapter_args"].items() if k not in DATA_KEYS} | args
    return e


# image, patient, lesion, diagnosis, benign_malignant (target follows benign_malignant unless overridden)
ROWS = [
    ("ISIC_0000001", "IP_0000001", "IL_0000001", "unknown", "benign"),
    ("ISIC_0000002", "IP_0000001", "IL_0000002", "nevus", "benign"),
    ("ISIC_0000003", "IP_0000002", "IL_0000003", "melanoma", "malignant"),
    ("ISIC_0000004", "IP_0000002", "IL_0000004", "seborrheic keratosis", "benign"),
    ("ISIC_0000005", "IP_0000003", "IL_0000005", "lentigo NOS", "benign"),
    ("ISIC_0000006", "IP_0000003", "IL_0000006", "lichenoid keratosis", "benign"),
    ("ISIC_0000007", "IP_0000004", "IL_0000007", "solar lentigo", "benign"),
    ("ISIC_0000008", "IP_0000004", "IL_0000008", "cafe-au-lait macule", "benign"),
    ("ISIC_0000009", "IP_0000005", "IL_0000009", "atypical melanocytic proliferation", "benign"),
    ("ISIC_0000010", "IP_0000005", "IL_0000010", "unknown", "benign"),
    ("ISIC_0000011", "IP_0000005", "IL_0000010", "unknown", "benign"),      # listed copy of ISIC_0000010
    ("ISIC_0000012", "IP_0000006", "IL_0000012", "melanoma", "malignant"),
    ("ISIC_0000013", "IP_0000006", "IL_0000012", "melanoma", "malignant"),  # listed copy of ISIC_0000012
]
PAIRS = [("ISIC_0000010", "ISIC_0000011"), ("ISIC_0000012", "ISIC_0000013")]


def _jpg(path: Path, seed: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.random.default_rng(seed).integers(0, 255, (6, 8, 3), dtype=np.uint8)).save(path, "JPEG")


def _write_csv(path: Path, header: list[str], rows: list[list[str]], crlf: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\r\n" if crlf else "\n")
        w.writerow(header)
        w.writerows(rows)


def _tree(raw: Path, rows=ROWS, pairs=PAIRS, files=None, target: dict | None = None, v2_rows=None) -> Path:
    """Write the three tables and the train/ JPEGs (all rows' images unless `files` is given)."""
    target = target or {}
    gt = [[img, pid, "male", "45.0", "torso", dx, bm, target.get(img, m.TARGET[bm])] for img, pid, _, dx, bm in rows]
    v2 = [[img, pid, les, "male", "45", "torso", dx, bm, target.get(img, m.TARGET[bm])]
          for img, pid, les, dx, bm in (v2_rows or rows)]
    _write_csv(raw / "_downloads/ISIC_2020_Training_GroundTruth.csv", HEADER, gt)
    _write_csv(raw / "_downloads/ISIC_2020_Training_GroundTruth_v2.csv", V2_HEADER, v2)
    _write_csv(raw / "_downloads/ISIC_2020_Training_Duplicates.csv", ["image_name_1", "image_name_2"],
               [list(p) for p in pairs], crlf=True)
    for i, img in enumerate(files if files is not None else [r[0] for r in rows]):
        _jpg(raw / "train" / f"{img}.jpg", i)
    return raw


def _run(base: dict, raw: Path, **args) -> tuple[list[dict], Counter]:
    st = Counter()
    return list(iter_dataset(_entry(base, **args), raw, stats=st, source="raw")), st


# ---- registry ----------------------------------------------------------------------------------------------------
def test_registry_entries_match_module():
    for e in (MAL, DX):
        a = e["adapter_args"]
        assert e["adapter"] == "custom" and e["source"]["download_group"] == "isic2020" and "module" not in a
        assert e["split"]["use"] == ["train"] and e["split"]["group_key"] == "patient_id"
        assert "split_from" not in a and "group_from" not in a
        assert a["expected_header"] == HEADER and a["image_root"] == "train" and a["image_suffix"] == ".jpg"
        assert a["holdout_namespace"] == "isic" and a["holdout_frac"] == 0.08
        natives = sorted(lab["native"] for lab in e["labels"])
        mapped = {k: v for k, v in a["label_values"].items() if v is not None}
        assert sorted(mapped.values()) == natives and all(k == v for k, v in mapped.items())   # verbatim natives
        assert sorted(a["expected_counts"]) == sorted(a["label_values"])                        # every table value
        assert sum(a["expected_counts"].values()) == a["expected_images"] == 33_126
        assert a["expected_duplicate_pairs"] == 425
    for k in SHARED:                                                # the shared rules are identical in both entries
        assert MAL["adapter_args"].get(k) == DX["adapter_args"].get(k), k
    assert MAL["adapter_args"]["label_col"] == "benign_malignant" and DX["adapter_args"]["label_col"] == "diagnosis"
    assert MAL["adapter_args"]["expected_counts"] == {"benign": 32_542, "malignant": 584}      # descriptor Table 1
    assert DX["adapter_args"]["expected_counts"] == DX_COUNTS and DX["adapter_args"]["label_values"]["unknown"] is None


def test_measured_counts_are_the_table_minus_the_skipped_copies():
    assert len(MAL["adapter_args"]["extra_duplicates"]) == sum(EXTRA_DROPPED.values())
    dx_dropped = Counter(DUP_DROPPED) + Counter(EXTRA_DROPPED)                    # 433 copies, all within one patient
    for e, dropped in ((MAL, {"benign": 430, "malignant": 3}), (DX, dx_dropped)):
        mc, want = e["adapter_args"]["measured_counts"], e["adapter_args"]["expected_counts"]
        classes = sorted(lab["native"] for lab in e["labels"])
        assert sorted(mc["train"]) == sorted(mc["holdout"]) == classes
        total = {c: mc["train"][c] + mc["holdout"][c] for c in classes}
        assert total == {c: want[c] - dropped.get(c, 0) for c in classes}
    assert sum(dx_dropped.values()) == 425 + 8
    mal, dx = MAL["adapter_args"]["measured_counts"], DX["adapter_args"]["measured_counts"]
    assert sum(mal["train"].values()) + sum(mal["holdout"].values()) == 33_126 - 433
    for side in ("train", "holdout"):                               # one image set, one holdout: melanoma == malignant
        assert dx[side]["melanoma"] == mal[side]["malignant"]


# ---- pure helpers ------------------------------------------------------------------------------------------------
def test_read_table_strips_bom_and_spaces_and_checks_cell_counts(tmp_path):
    p = tmp_path / "t.csv"
    p.write_bytes("﻿a ,b\r\n 1, x \r\n\r\n2,y\n".encode())
    assert m.read_table(p) == (["a", "b"], [{"a": "1", "b": "x"}, {"a": "2", "b": "y"}])
    p.write_text("a,b\n1,2,3\n")
    with pytest.raises(AdapterError, match="line 2 has 3 cells"):
        m.read_table(p)
    with pytest.raises(AdapterError, match="does not exist"):
        m.read_table(tmp_path / "missing.csv")


def test_index_rows_checks_ids():
    rows = [{"image_name": "ISIC_0000001", "patient_id": "IP_0000001"}]
    assert m.index_rows(rows, "image_name", "patient_id", "t") == {"ISIC_0000001": rows[0]}
    for bad, match in (([rows[0], rows[0]], "two rows"),
                       ([{"image_name": "ISIC_001", "patient_id": "IP_0000001"}], "ISIC_<7 digits>"),
                       ([{"image_name": "ISIC_0000001_downsampled", "patient_id": "IP_0000001"}], "ISIC_<7 digits>"),
                       ([{"image_name": "ISIC_0000001", "patient_id": ""}], "IP_<7 digits>")):
        with pytest.raises(AdapterError, match=match):
            m.index_rows(bad, "image_name", "patient_id", "t")


def _rows(*specs) -> dict[str, dict]:
    return {img: {"image_name": img, "patient_id": pid, "diagnosis": dx, "benign_malignant": bm, "target": m.TARGET[bm]}
            for img, pid, dx, bm in specs}


def test_duplicate_drops_rule():
    rows = _rows(("ISIC_0000001", "IP_0000001", "unknown", "benign"),
                 ("ISIC_0000002", "IP_0000001", "unknown", "benign"),
                 ("ISIC_0000003", "IP_0000002", "nevus", "benign"), ("ISIC_0000004", "IP_0000003", "nevus", "benign"),
                 ("ISIC_0000005", "IP_0000004", "nevus", "benign"),
                 ("ISIC_0000006", "IP_0000004", "unknown", "benign"),
                 ("ISIC_0000007", "IP_0000005", "melanoma", "malignant"),
                 ("ISIC_0000008", "IP_0000006", "nevus", "benign"), ("ISIC_0000009", "IP_0000006", "nevus", "benign"))
    lesions = {"ISIC_0000001": "IL_1", "ISIC_0000002": "IL_1", "ISIC_0000003": "IL_3", "ISIC_0000004": "IL_4",
               "ISIC_0000008": "IL_8"}                              # ISIC_0000009: lesion unknown (the release's '0')
    st = Counter()
    drop = m.duplicate_drops([("ISIC_0000001", "ISIC_0000002"), ("ISIC_0000003", "ISIC_0000004"),
                              ("ISIC_0000005", "ISIC_0000006"), ("ISIC_0000007", "ISIC_0000099"),
                              ("ISIC_0000008", "ISIC_0000009")],
                             rows, lesions, "patient_id", st)
    assert drop == {"ISIC_0000002": "skip:duplicate_copy", "ISIC_0000004": "skip:duplicate_copy",
                    "ISIC_0000005": "skip:duplicate_label_conflict", "ISIC_0000006": "skip:duplicate_label_conflict",
                    "ISIC_0000007": "skip:duplicate_partner_not_in_table", "ISIC_0000009": "skip:duplicate_copy"}
    assert st == Counter({"duplicate_pairs:copy_dropped": 3, "duplicate_pairs:two_patients": 1,
                          "duplicate_pairs:two_lesions": 1, "duplicate_pairs:label_conflict": 1,
                          "duplicate_pairs:not_in_table": 1, "duplicate_pairs:lesion_unknown": 1})
    for bad, match in (([("ISIC_0000001", "ISIC_0000002"), ("ISIC_0000002", "ISIC_0000003")], "disjoint"),
                       ([("ISIC_0000001", "ISIC_0000001")], "disjoint"),
                       ([("ISIC_0000001", "ISIC_2")], "not ISIC_<7 digits>")):
        with pytest.raises(AdapterError, match=match):
            m.duplicate_drops(bad, rows, lesions, "patient_id", Counter())


def test_list_images_names_only(tmp_path):
    d = tmp_path / "train"
    d.mkdir()
    for name in ("ISIC_0000001.jpg", "ISIC_0000002.jpg"):
        (d / name).write_bytes(b"not a jpeg")                       # never opened or decoded: listed by name
    (d / "ISIC_0000003.jpg").write_bytes(b"")
    (d / "ISIC_0000004.jpg.part").write_bytes(b"x")
    (d / "ISIC_0000005.png").write_bytes(b"x")
    (d / "sub").mkdir()
    st = Counter()
    assert m.list_images(d, ".jpg", st) == {"ISIC_0000001", "ISIC_0000002"}
    assert st == Counter({"skip:empty_file": 1, "skip:unexpected_file": 3})
    assert m.list_images(tmp_path / "missing", ".jpg", Counter()) == set()


# ---- end to end --------------------------------------------------------------------------------------------------
def test_both_entries_end_to_end(tmp_path):
    _tree(tmp_path)
    mal, st_mal = _run(MAL, tmp_path, expected_images=13, expected_duplicate_pairs=2,
                       expected_counts={"benign": 10, "malignant": 3})
    dx, st_dx = _run(DX, tmp_path, expected_images=13, expected_duplicate_pairs=2,
                     expected_counts=dict(Counter(r[3] for r in ROWS)))
    for st in (st_mal, st_dx):
        assert st["invalid_records"] == 0 and st["skip:duplicate_copy"] == 2
        assert st["duplicate_pairs:copy_dropped"] == 2 and not st["duplicate_pairs:two_lesions"]
    kept = [r for r in ROWS if r[0] not in ("ISIC_0000011", "ISIC_0000013")]
    assert [r["relpath"] for r in mal] == [f"train/{r[0]}.jpg" for r in kept]             # table order
    assert [r["labels"] for r in mal] == [[r[4]] for r in kept]
    assert st_dx["skip:label_value:unknown"] == 2 and len(dx) == len(kept) - 2
    assert [r["labels"] for r in dx] == [[r[3]] for r in kept if r[3] != "unknown"]
    assert Counter(r["labels"][0] for r in dx) == Counter({**{lab["native"]: 1 for lab in DX["labels"]}, "melanoma": 2})
    by_mal = {r["relpath"]: r for r in mal}
    ctx = Context({"id": "isic"}, tmp_path, tmp_path, {})
    for r in dx + mal:
        img = Path(r["relpath"]).stem
        pid = next(row[1] for row in ROWS if row[0] == img)
        assert r["official_split"] == "train" and r["group"] == pid and r["split"] == ctx.assign(pid)
        assert Path(r["image"]) == tmp_path / r["relpath"] and Path(r["image"]).is_file()
        assert not (r["boxes"] or r["mask"] or r["mask_labels"] or r["segments"])
        if r["dataset_id"] == "isic2020_diagnosis":                 # same image: same group and side in both entries
            assert (r["group"], r["split"]) == (by_mal[r["relpath"]]["group"], by_mal[r["relpath"]]["split"])
    assert {r["dataset_id"] for r in mal} == {"isic2020_malignancy"}
    assert {r["dataset_id"] for r in dx} == {"isic2020_diagnosis"}


def test_holdout_is_the_shared_isic_patient_hash(tmp_path):
    rows = [(f"ISIC_{i:07d}", f"IP_{i // 3:07d}", f"IL_{i:07d}", "nevus", "benign") for i in range(300)]
    _tree(tmp_path, rows=rows, pairs=[])
    recs, _ = _run(DX, tmp_path)
    sides = {}
    for r in recs:
        sides.setdefault(r["group"], set()).add(r["split"])
    assert len(sides) == 100 and all(len(s) == 1 for s in sides.values())                 # a patient on one side
    assert 0 < sum("holdout" in s for s in sides.values()) < 30
    other = Context({"id": "x", "source": {"download_group": "isic2020"}}, tmp_path, tmp_path, {"holdout_frac": 0.08})
    assert any(other.assign(g) != next(iter(s)) for g, s in sides.items())                 # not the download-group hash


def test_row_checks_skip_inconsistent_rows_in_both_entries(tmp_path):
    rows = ROWS + [("ISIC_0000020", "IP_0000007", "IL_0000020", "nevus", "malignant"),
                   ("ISIC_0000021", "IP_0000007", "IL_0000021", "melanoma", "benign")]
    _tree(tmp_path, rows=rows, target={"ISIC_0000001": "1", "ISIC_0000003": "0", "ISIC_0000002": ""})
    for base in (MAL, DX):
        recs, st = _run(base, tmp_path)
        assert st["skip:target_mismatch"] == 3 and st["skip:diagnosis_malignancy_mismatch"] == 2
        assert not {"ISIC_0000001", "ISIC_0000002", "ISIC_0000003", "ISIC_0000020", "ISIC_0000021"} & \
            {Path(r["relpath"]).stem for r in recs}


def test_missing_files_orphans_and_unmapped_values(tmp_path):
    rows = ROWS + [("ISIC_0000030", "IP_0000008", "IL_0000030", "lentigo simplex", "benign")]
    files = [r[0] for r in rows if r[0] != "ISIC_0000002"] + ["ISIC_0000099"]
    _tree(tmp_path, rows=rows, files=files)
    (tmp_path / "train" / "ISIC_0000040.jpg").write_bytes(b"")
    (tmp_path / "train" / "notes.txt").write_text("x")
    recs, st = _run(DX, tmp_path)
    assert st["skip:missing_image"] == 1 and st["skip:file_without_row"] == 1
    assert st["skip:empty_file"] == 1 and st["skip:unexpected_file"] == 1
    assert st["skip:unmapped_value:lentigo simplex"] == 1 and "nevus" not in {r["labels"][0] for r in recs}
    recs, st = _run(MAL, tmp_path)
    assert "train/ISIC_0000030.jpg" in {r["relpath"] for r in recs} and st["skip:missing_image"] == 1
    with pytest.raises(AdapterError, match=r"holds 14 usable image files, expected 15"):
        _run(MAL, tmp_path, expected_images=15)


def test_exclude_id_files(tmp_path):
    _tree(tmp_path)
    (tmp_path / "ids.txt").write_text("ISIC_0000003\nISIC_0000004\n\n")
    recs, st = _run(MAL, tmp_path, exclude_id_files=["ids.txt"])
    assert st["skip:excluded_id"] == 2
    assert not {"ISIC_0000003", "ISIC_0000004"} & {Path(r["relpath"]).stem for r in recs}
    with pytest.raises(AdapterError, match="does not exist"):
        _run(MAL, tmp_path, exclude_id_files=["missing.txt"])


def test_extra_duplicates_follow_the_same_rule(tmp_path):
    _tree(tmp_path, rows=ROWS + [("ISIC_0000050", "IP_0000009", "IL_0000050", "nevus", "benign")])
    recs, st = _run(MAL, tmp_path, extra_duplicates=[["ISIC_0000002", "ISIC_0000050"]])
    assert st["skip:duplicate_copy"] == 3 and st["duplicate_pairs:two_patients"] == 1
    assert st["duplicate_pairs:two_lesions"] == 1
    stems = {Path(r["relpath"]).stem for r in recs}
    assert "ISIC_0000050" not in stems and "ISIC_0000002" in stems
    recs, st = _run(MAL, tmp_path, extra_duplicates=[["ISIC_0000004", "ISIC_0000005"]])     # labels disagree
    assert st["skip:duplicate_label_conflict"] == 2 and not {"ISIC_0000004", "ISIC_0000005"} & \
        {Path(r["relpath"]).stem for r in recs}
    with pytest.raises(AdapterError, match="not rows of the table"):
        _run(MAL, tmp_path, extra_duplicates=[["ISIC_0000004", "ISIC_0000098"]])
    with pytest.raises(AdapterError, match=r"\[kept, dropped\] pairs"):
        _run(MAL, tmp_path, extra_duplicates=[["ISIC_0000004"]])
    with pytest.raises(AdapterError, match="disjoint"):
        _run(MAL, tmp_path, extra_duplicates=[["ISIC_0000010", "ISIC_0000005"]])


def test_table_checks_raise(tmp_path):
    _tree(tmp_path)
    gt = tmp_path / "_downloads/ISIC_2020_Training_GroundTruth.csv"
    with pytest.raises(AdapterError, match=r"benign_malignant counts .* differ"):
        _run(MAL, tmp_path, expected_counts={"benign": 10, "malignant": 2})
    with pytest.raises(AdapterError, match="lentigo"):
        _run(DX, tmp_path, expected_counts={"nevus": 13})
    with pytest.raises(AdapterError, match="must map"):
        _run(DX, tmp_path, expected_counts="about 5,000 nevi")
    with pytest.raises(AdapterError, match="2 pairs, expected 425"):
        _run(MAL, tmp_path, expected_duplicate_pairs=425)
    text = gt.read_text()
    gt.write_text(text.replace("benign_malignant", "benign_malign", 1))
    with pytest.raises(AdapterError, match="ground-truth header"):
        _run(MAL, tmp_path)
    gt.write_text(text)
    _tree(tmp_path, v2_rows=[r if r[0] != "ISIC_0000004" else r[:1] + ("IP_0000009",) + r[2:] for r in ROWS])
    with pytest.raises(AdapterError, match=r"disagrees .* \['patient_id'\] for ISIC_0000004"):
        _run(MAL, tmp_path)
    _tree(tmp_path, v2_rows=[r if r[0] != "ISIC_0000004" else r[:3] + ("nevus",) + r[4:] for r in ROWS])
    with pytest.raises(AdapterError, match=r"\['diagnosis'\]"):
        _run(DX, tmp_path)
    _tree(tmp_path, v2_rows=ROWS[:-1])
    with pytest.raises(AdapterError, match="other images"):
        _run(MAL, tmp_path)
    _tree(tmp_path, pairs=PAIRS + [("ISIC_0000011", "ISIC_0000001")])
    with pytest.raises(AdapterError, match="disjoint"):
        _run(MAL, tmp_path)
    _tree(tmp_path)
    dup = tmp_path / "_downloads/ISIC_2020_Training_Duplicates.csv"
    dup.write_text(dup.read_text().replace("image_name_1", "image_1"))
    with pytest.raises(AdapterError, match="header"):
        _run(MAL, tmp_path)
    _tree(tmp_path, rows=ROWS + [ROWS[0]])
    with pytest.raises(AdapterError, match="two rows"):
        _run(MAL, tmp_path)


def test_malformed_lesion_id_is_counted_not_fatal(tmp_path):
    """The release has one lesion id that is not IL_<7 digits> ('0', ISIC_3746471): that image's lesion is unknown. It
    is counted, the image stays a record, and a duplicate pair with it is counted as lesion_unknown."""
    for bad in ("0", ""):
        _tree(tmp_path, v2_rows=[r if r[0] != "ISIC_0000004" else r[:2] + (bad,) + r[3:] for r in ROWS])
        for base in (MAL, DX):
            recs, st = _run(base, tmp_path)
            assert st["lesion_table:malformed_lesion_id"] == 1 and not st["duplicate_pairs:lesion_unknown"]
            assert "train/ISIC_0000004.jpg" in {r["relpath"] for r in recs}
    _tree(tmp_path, v2_rows=[r if r[0] != "ISIC_0000013" else r[:2] + ("0",) + r[3:] for r in ROWS])
    recs, st = _run(MAL, tmp_path)
    assert st["duplicate_pairs:lesion_unknown"] == 1 and st["skip:duplicate_copy"] == 2
    assert "train/ISIC_0000013.jpg" not in {r["relpath"] for r in recs}


# ---- the download ------------------------------------------------------------------------------------------------
ETAGS = {"ISIC_2020_Training_GroundTruth.csv": "86657c7009b003543b377b62a8745b4c",       # source.download notes
         "ISIC_2020_Training_GroundTruth_v2.csv": "f894624ff25df80143501a2702d4d9fe",
         "ISIC_2020_Training_Duplicates.csv": "62992a2252b492095a54dbc5ce0d5b3e"}


def test_downloaded_tables_are_the_published_files():
    d = raw_dir(MAL) / "_downloads"
    if not (d / "ISIC_2020_Training_GroundTruth.csv").exists():
        pytest.skip("raw files not on disk (raw released)")
    notes = " ".join(ref["note"] for ref in MAL["source"]["download"])
    for name, etag in ETAGS.items():
        assert hashlib.md5((d / name).read_bytes()).hexdigest() == etag and etag in notes     # single-part ETag = md5
    header, table = m.read_table(d / "ISIC_2020_Training_GroundTruth.csv")
    assert header == HEADER and len(table) == 33_126
    assert Counter(r["diagnosis"] for r in table) == DX_COUNTS
    assert Counter(r["benign_malignant"] for r in table) == MAL["adapter_args"]["expected_counts"]
    assert len({r["patient_id"] for r in table}) == 2_056
    assert len({r["patient_id"] for r in table if r["benign_malignant"] == "malignant"}) == 428
    pairs = m.read_pairs(d / "ISIC_2020_Training_Duplicates.csv", ["image_name_1", "image_name_2"])
    rows = {r["image_name"]: r for r in table}
    assert Counter(rows[b]["diagnosis"] for _, b in pairs) == DUP_DROPPED
    assert all(rows[a]["patient_id"] == rows[b]["patient_id"] for a, b in pairs)
    # extra_duplicates = exactly the two-image lesions of the v2 table that the publisher's list omits, [lower, higher]
    _, v2 = m.read_table(d / "ISIC_2020_Training_GroundTruth_v2.csv")
    assert {r["image_name"]: r["lesion_id"] for r in v2 if not m.LESION_ID.match(r["lesion_id"])} == MALFORMED_LESION
    by_lesion: dict[str, list[str]] = {}
    for r in v2:
        by_lesion.setdefault(r["lesion_id"], []).append(r["image_name"])
    two = {tuple(sorted(x)) for les, x in by_lesion.items() if len(x) == 2 and m.LESION_ID.match(les)}
    assert len(two) == 425 and max(len(x) for x in by_lesion.values()) == 2
    extra = [tuple(p) for p in MAL["adapter_args"]["extra_duplicates"]]
    assert sorted(two - set(pairs)) == extra and all(a < b for a, b in extra)
    assert len(set(pairs) - two) == 8                                   # listed pairs of two one-image lesions
    assert Counter(rows[b]["diagnosis"] for _, b in extra) == EXTRA_DROPPED
    sizes = {p.stem: p.stat().st_size for p in (raw_dir(MAL) / "train").iterdir()}  # names and sizes only
    assert len(sizes) == 33_126 and set(sizes) == set(rows)
    assert all(sizes[a] == sizes[b] for a, b in pairs + extra)            # byte-identical copies (md5 checked once)
