"""DeepDRiD adapter: code/eye/path helpers, Readme code parsing (docx paragraphs and Readme.txt lines) and an end-to-end
run over a tiny synthetic raw tree (regular-fundus DR grade by eye with an eye-grouping conflict, a quality column, the
UWF prefix quirk and code 5, and the guards: test folder on disk, test table, patient overlap, Readme mismatch).
Coordinator decisions of 2026-10-24: the corner black-out geometry and its guard, the derived-image cache (written once,
reused while its JPEG comment matches), dropped screen-capture patients and Set-B as a test-like split."""
import os
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import deepdrid as m

ROOT = "deepdrdoc-DeepDRiD-56d8af7"
DR = {0: "No apparent retinopathy", 1: "Mild – NPDR", 2: "Moderate – NPDR", 3: "Severe – NPDR", 4: "PDR", 5: None}
OQ = {0: "Quality is not good enough for the diagnosis of retinal diseases",
      1: "Quality is good enough for the diagnosis of retinal diseases"}
UWF = {0: "No apparent retinopathy", 1: "mild NPDR", 2: "moderate NPDR", 3: "severe NPDR", 4: "PDR", 5: None}
REG_HEADER = ["patient_id", "image_id", "image_path", "Overall quality", "left_eye_DR_Level", "right_eye_DR_Level",
              "patient_DR_Level", "Clarity", "Field definition", "Artifact"]
UWF_HEADER = ["patient_id", "image_id", "image_path", "DR_level", "position"]
COLS = {"l": "left_eye_DR_Level", "r": "right_eye_DR_Level"}


# ---- pure helpers -------------------------------------------------------------------------------------------------
def test_parse_code_and_code_map():
    assert m.parse_code(" 3 ") == 3 and m.parse_code(10) == 10 and m.parse_code("") is None and m.parse_code(None) is None
    for bad in ("1.0", "x", "-1", "3 4"):
        with pytest.raises(ValueError):
            m.parse_code(bad)
    assert m.code_map({0: "a", "10": "b", 5: None}) == {0: "a", 10: "b", 5: None}
    for bad in ({}, None, {1: "a", "1": "b"}, {"x": "a"}):
        with pytest.raises(AdapterError):
            m.code_map(bad)


def test_eye_letter_and_filled_eye():
    assert [m.eye_letter(s) for s in ("56_l3", "1_r1", "l3", "r22", "2_l12")] == ["l", "r", "l", "r", "l"]
    assert m.eye_letter("56_x3") is None and m.eye_letter("56_l") is None and m.eye_letter("") is None
    assert m.filled_eye({"left_eye_DR_Level": " 2 ", "right_eye_DR_Level": ""}, COLS) == ("l", "2")
    assert m.filled_eye({"left_eye_DR_Level": "", "right_eye_DR_Level": "0"}, COLS) == ("r", "0")
    assert m.filled_eye({"left_eye_DR_Level": "1", "right_eye_DR_Level": "1"}, COLS) is None
    assert m.filled_eye({"left_eye_DR_Level": "", "right_eye_DR_Level": None}, COLS) is None


def _row(pid, iid, left="", right="", **kw):
    return {"patient_id": pid, "image_id": iid, "left_eye_DR_Level": left, "right_eye_DR_Level": right, **kw}


def test_eye_conflict_patients_only_when_grades_differ():
    rows = [  # patient 56: crossed groups with different eye grades -> ambiguous
        _row("56", "56_l1", left="1"), _row("56", "56_r3", left="1"), _row("56", "56_l3", right="0"),
        _row("56", "56_r2", right="0"),
        # patient 77: every row contradicts the file letter, but one grade for both eyes -> unambiguous
        _row("77", "77_r4", left="0"), _row("77", "77_r3", left="0"), _row("77", "77_l3", right="0"),
        _row("77", "77_l4", right="0"),
        # patient 1: consistent rows with different eye grades -> fine
        _row("1", "1_l1", left="0"), _row("1", "1_r1", right="2")]
    assert m.eye_conflict_patients(rows, COLS) == ({"56"}, 6)
    assert m.eye_conflict_patients(rows[8:], COLS) == (set(), 0)


def test_image_candidates_and_image_path_matches():
    assert m.image_candidates("121", "121_l3") == ["Images/121/121_l3.jpg", "Images/121/l3.jpg"]
    assert m.image_candidates(" 1 ", "1_r1 ") == ["Images/1/1_r1.jpg", "Images/1/r1.jpg"]
    assert m.image_candidates("12", "1_l1") == ["Images/12/1_l1.jpg"]               # prefix of another patient: no fallback
    for pid, iid in (("1/..", "1_l1"), ("1", "../1_l1"), ("x", "1_l1"), ("1", "")):
        with pytest.raises(AdapterError):
            m.image_candidates(pid, iid)
    assert m.image_path_matches("\\regular-fundus-training\\1\\1_l1.jpg", "regular-fundus-training", "1", "1_l1")
    assert m.image_path_matches("ultra-widefield-training/121/121_r2.jpg", "ultra-widefield-training", "121", "121_r2")
    assert not m.image_path_matches("\\regular-fundus-training\\1\\1_l2.jpg", "regular-fundus-training", "1", "1_l1")
    assert not m.image_path_matches("\\Images\\1\\1_l1.jpg", "regular-fundus-training", "1", "1_l1")


def _regular_readme_paragraphs(dr=DR, oq=OQ):
    """Flattened Readme.docx table of the publisher (Num | Label | Level code | Level text), as docx_paragraphs reads it."""
    p = ["Dear friends. This regular-fundus-training.7z file contains ...", "CSV file label:", "Num", "Label", "Level",
         "1", "patient_id", "Patients with the serial number.", "2", "image_id", "Image sequence number.",
         "3", "image_path", "Local path of fundus image.", "4", "Overall quality", "0", oq[0], "5", "1", oq[1],
         "6", "Artifact", "0", "Do not contain artifacts", "7", "1", "Outside the aortic arch with range less than 1/4 of the image"]
    n = 22
    for col in ("left_eye_DR_Level", "right_eye_DR_Level"):
        p += [str(n), col]
        for code in range(6):
            p += ([str(n + code)] if code else []) + [str(code), dr[code] or "Image quality is low and cannot be diagnosed and graded."]
        n += 6
    p += ["34", "patient_DR_Level", "0", "No apparent retinopathy", "For more details, please visit the competition website"]
    return p


def test_readme_codes_needs_every_column_as_a_section_boundary():
    paras = _regular_readme_paragraphs()
    got = m.readme_codes(paras, REG_HEADER)
    assert got["Overall quality"] == {0: OQ[0], 1: OQ[1]}
    assert got["Artifact"] == {0: "Do not contain artifacts", 1: "Outside the aortic arch with range less than 1/4 of the image"}
    assert got["left_eye_DR_Level"][1] == "Mild – NPDR" and got["right_eye_DR_Level"][5].startswith("Image quality is low")
    assert set(got["left_eye_DR_Level"]) == set(range(6)) and got["patient_DR_Level"] == {0: "No apparent retinopathy"}
    m.check_readme(m.code_map(OQ), got, ["Overall quality"], "toy")
    m.check_readme(m.code_map(DR), got, list(COLS.values()), "toy")
    # with only the label column as a boundary, the next column's codes leak in and the check refuses
    leaky = m.readme_codes(paras, ["Overall quality"])
    with pytest.raises(AdapterError, match="codes"):
        m.check_readme(m.code_map(OQ), leaky, ["Overall quality"], "toy")


def test_check_readme_refuses_mismatches():
    got = m.readme_codes(_regular_readme_paragraphs(), REG_HEADER)
    with pytest.raises(AdapterError, match="not 'Mild NPDR'"):
        m.check_readme(m.code_map({**DR, 1: "Mild NPDR"}), got, ["left_eye_DR_Level"], "toy")
    with pytest.raises(AdapterError, match="codes"):
        m.check_readme(m.code_map({k: v for k, v in DR.items() if k != 5}), got, ["left_eye_DR_Level"], "toy")
    with pytest.raises(AdapterError, match="no code list"):
        m.check_readme(m.code_map(OQ), got, ["Clarity"], "toy")


UWF_README = ("\r\n  Dear friends. This ultra-widefield-training.7z file contains two types of files.\r\n"
              "  There are 152 ultra-widefield images from 76 patients.\r\n  CSV file label:\r\n\r\n"
              "patient_id //Patients with the serial number.\r\n\r\nimage_id   //Image sequence number.\r\n\r\n"
              "image_path  //Local path of fundus image.\r\n\r\n"
              "DR_level   //Diabetic retinopathy grade. DR grading is divided into five grades.\r\n\r\n"
              "\t0\tNo apparent retinopathy\r\n\t1\tmild NPDR\t\r\n\t2\tmoderate NPDR\r\n\t3\tsevere NPDR \r\n\t4\tPDR\r\n"
              "\t5\tImage quality is low and cannot be diagnosed and graded.\r\n\t\r\n"
              "position  // Left and right eye label\r\n\tright_eye\r\n\tleft_eye\r\n\r\n"
              "  For more details, please visit the competition website.\r\n")


def test_txt_paragraphs_and_uwf_codes():
    paras = m.txt_paragraphs(UWF_README)
    assert "DR_level" in paras and "position" in paras and ["3", "severe NPDR"] == paras[paras.index("3"):paras.index("3") + 2]
    got = m.readme_codes(paras, UWF_HEADER)
    assert got["DR_level"] == {0: "No apparent retinopathy", 1: "mild NPDR", 2: "moderate NPDR", 3: "severe NPDR",
                               4: "PDR", 5: "Image quality is low and cannot be diagnosed and graded."}
    assert got["position"] == {}
    m.check_readme(m.code_map(UWF), got, ["DR_level"], "toy")


def _docx(path: Path, paragraphs) -> None:
    w = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    body = "".join(f"<w:p><w:r><w:t xml:space=\"preserve\">{t}</w:t></w:r></w:p>" for t in paragraphs)
    xml = (f'<?xml version="1.0" encoding="UTF-8"?><w:document xmlns:w="{w}"><w:body><w:tbl><w:tr><w:tc>'
           f"{body}</w:tc></w:tr></w:tbl><w:p/></w:body></w:document>")
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("[Content_Types].xml", "<Types/>")
        z.writestr("word/document.xml", xml.encode("utf-8"))


def test_docx_paragraphs_reads_table_cells_in_order(tmp_path):
    _docx(tmp_path / "Readme.docx", ["Num", "4", "Overall quality", "0", OQ[0], "  ", "5", "1", OQ[1]])
    assert m.docx_paragraphs(tmp_path / "Readme.docx") == ["Num", "4", "Overall quality", "0", OQ[0], "5", "1", OQ[1]]


# ---- end to end -----------------------------------------------------------------------------------------------------
def _jpg(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), (120, 60, 30)).save(path, format="JPEG")


def _write_regular(raw: Path, folder: str, rows: list[dict], files=None) -> None:
    d = raw / ROOT / "regular_fundus_images" / folder
    d.mkdir(parents=True, exist_ok=True)
    lines = [",".join(REG_HEADER)]
    for r in rows:
        full = {"image_path": f"\\{folder}\\{r['patient_id']}\\{r['image_id']}.jpg", "Overall quality": "1",
                "patient_DR_Level": "", "Clarity": "8", "Field definition": "8", "Artifact": "0", **r}
        lines.append(",".join(str(full.get(c, "")) for c in REG_HEADER))
    (d / f"{folder}.csv").write_bytes(("\r\n".join(lines) + "\r\n").encode())
    _docx(d / "Readme.docx", _regular_readme_paragraphs())
    (d / ".~Readme.docx").write_bytes(b"lock")
    for r in rows if files is None else []:
        _jpg(d / "Images" / r["patient_id"] / f"{r['image_id']}.jpg")
    for f in files or []:
        _jpg(d / f)


def _regular_tree(raw: Path) -> None:
    train = [_row("1", "1_l1", left="0", **{"Overall quality": "0"}), _row("1", "1_l2", left="0"),
             _row("1", "1_r1", right="2"), _row("1", "1_r2", right="2"),
             _row("56", "56_l1", left="1"), _row("56", "56_r3", left="1"), _row("56", "56_l3", right="0"),
             _row("56", "56_r2", right="0"),
             _row("77", "77_r4", left="0"), _row("77", "77_l3", right="0"),
             _row("3", "3_l1", left="5"), _row("3", "3_r1", right="4")]
    val = [_row("265", "265_l1", left="3"), _row("265", "265_r1", right="4", **{"Overall quality": "0"})]
    _write_regular(raw, "regular-fundus-training", train)
    _write_regular(raw, "regular-fundus-validation", val)


def _entry(label_args: dict, labels, tables=None, part="regular", eid="toy_deepdrid"):
    if part == "regular":
        tables = tables or {"train": "regular_fundus_images/regular-fundus-training/regular-fundus-training.csv",
                            "val": "regular_fundus_images/regular-fundus-validation/regular-fundus-validation.csv"}
        split_from = "re:/(?P<s>regular-fundus-training|regular-fundus-validation|Online-Challenge[^/]*)/"
        split_map = {"regular-fundus-training": "train", "regular-fundus-validation": "val",
                     "Online-Challenge1&2-Evaluation": "test"}
        group_from = "re:(?P<g>regular_fundus_images/[^/]+/Images/\\d+)/"
    else:
        tables = tables or {"train": "ultra-widefield_images/ultra-widefield-training/ultra-widefield-training.csv"}
        split_from = "re:/(?P<s>ultra-widefield-training|ultra-widefield-validation|Online-Challenge[^/]*)/"
        split_map = {"ultra-widefield-training": "train", "ultra-widefield-validation": "val",
                     "Online-Challenge3-Evaluation": "test"}
        group_from = "re:(?P<g>ultra-widefield_images/[^/]+/Images/\\d+)/"
    args = {"module": "data_engine.adapters.custom.deepdrid", "root": ROOT, "tables": tables, "split_from": split_from,
            "split_map": split_map, "group_from": group_from, **label_args}
    return {"id": eid, "source": {"download_group": "toy_deepdrid"}, "adapter": "custom",
            "labels": [{"native": n, "target": n, "provenance": "x"} for n in labels],
            "split": {"use": ["train", "val"], "group_key": "patient_id"}, "adapter_args": args}


def _run(entry, raw):
    st = Counter()
    recs = list(iter_dataset(entry, raw, raw.parent / "work", st, source="raw"))
    return recs, st


def test_end_to_end_dr_grade_by_eye(tmp_path):
    raw = tmp_path / "raw"
    _regular_tree(raw)
    recs, st = _run(_entry({"label_col_by_eye": COLS, "label_codes": DR}, [v for v in DR.values() if v]), raw)
    got = {Path(r["relpath"]).stem: (r["labels"], r["official_split"]) for r in recs}
    assert got == {"1_l1": (["No apparent retinopathy"], "train"), "1_l2": (["No apparent retinopathy"], "train"),
                   "1_r1": (["Moderate – NPDR"], "train"), "1_r2": (["Moderate – NPDR"], "train"),
                   "77_r4": (["No apparent retinopathy"], "train"), "77_l3": (["No apparent retinopathy"], "train"),
                   "3_r1": (["PDR"], "train"),
                   "265_l1": (["Severe – NPDR"], "val"), "265_r1": (["PDR"], "val")}
    assert st["skip:eye_grouping_conflict"] == 4 and st["eye_column_differs_from_file_name"] == 4
    assert st["skip:dropped_code:5"] == 1 and st["invalid_records"] == 0 and st["table_rows:train"] == 12
    assert not st["unreferenced_image"] and not st["image_path_differs"] and not st["skip:missing_image"]
    groups = {Path(r["relpath"]).stem: r["group"] for r in recs}
    assert groups["1_l1"] == groups["1_r2"] == "regular_fundus_images/regular-fundus-training/Images/1"
    assert groups["265_l1"] == "regular_fundus_images/regular-fundus-validation/Images/265"
    assert all(r["relpath"].startswith(f"{ROOT}/regular_fundus_images/") and Path(r["image"]).is_file() for r in recs)
    # a quality column keeps every row (also patient 56 and the code-5 DR row), labels per image
    recs_q, st_q = _run(_entry({"label_col": "Overall quality", "label_codes": OQ}, list(OQ.values()), eid="toy_q"), raw)
    q = {Path(r["relpath"]).stem: r["labels"][0] for r in recs_q}
    assert len(q) == 14 and q["1_l1"] == OQ[0] and q["265_r1"] == OQ[0] and q["56_r3"] == OQ[1]
    assert not st_q["skip:eye_grouping_conflict"] and not st_q["eye_column_differs_from_file_name"]
    # the holdout slice is keyed by the download group, so both entries hold out the same patients
    split_dr = {r["group"]: r["split"] for r in recs}
    assert all(split_dr[r["group"]] == r["split"] for r in recs_q if r["group"] in split_dr)


def test_unknown_code_and_unreferenced_file_are_counted(tmp_path):
    raw = tmp_path / "raw"
    _write_regular(raw, "regular-fundus-training", [_row("1", "1_l1", left="7"), _row("1", "1_r1", right="0")],
                   files=["Images/1/1_l1.jpg", "Images/1/1_r1.jpg", "Images/1/1_r9.jpg"])
    entry = _entry({"label_col_by_eye": COLS, "label_codes": DR}, [v for v in DR.values() if v],
                   tables={"train": "regular_fundus_images/regular-fundus-training/regular-fundus-training.csv"})
    recs, st = _run(entry, raw)
    assert [Path(r["relpath"]).stem for r in recs] == ["1_r1"]
    assert st["unknown_label:left_eye_DR_Level=7"] == 1 and st["unreferenced_image"] == 1


def test_uwf_prefix_quirk_code5_and_position_check(tmp_path):
    raw = tmp_path / "raw"
    d = raw / ROOT / "ultra-widefield_images" / "ultra-widefield-training"
    d.mkdir(parents=True)
    rows = [("121", "121_r2", "2", "right_eye"), ("121", "121_l3", "5", "left_eye"), ("1", "1_r1", "0", "left_eye")]
    (d / "ultra-widefield-training.csv").write_text(
        "patient_id,image_id,image_path,DR_level,position\r\n" +
        "".join(f"{p},{i},ultra-widefield-training\\{p}\\{i}.jpg,{c},{pos}\r\n" for p, i, c, pos in rows))
    (d / "Readme.txt").write_text(UWF_README)
    for f in ("Images/121/r2.jpg", "Images/121/l3.jpg", "Images/1/1_r1.jpg"):
        _jpg(d / f)
    entry = _entry({"label_col": "DR_level", "eye_col": "position", "label_codes": UWF},
                   [v for v in UWF.values() if v], part="uwf")
    recs, st = _run(entry, raw)
    assert {Path(r["relpath"]).name: r["labels"] for r in recs} == {"r2.jpg": ["moderate NPDR"],
                                                                     "1_r1.jpg": ["No apparent retinopathy"]}
    assert st["resolved_without_patient_prefix"] == 2 and st["skip:dropped_code:5"] == 1
    assert st["position_differs_from_file_name"] == 1 and not st["unreferenced_image"]
    assert {r["group"] for r in recs} == {"ultra-widefield_images/ultra-widefield-training/Images/121",
                                          "ultra-widefield_images/ultra-widefield-training/Images/1"}


@pytest.mark.parametrize("name", ["Online-Challenge1&2-Evaluation", "online-challenge3-evaluation"])
def test_refuses_official_test_folder_on_disk(tmp_path, name):
    raw = tmp_path / "raw"
    _regular_tree(raw)
    t = raw / ROOT / "regular_fundus_images" / name
    (t / "Images").mkdir(parents=True)
    (t / "Challenge1_labels.xlsx").write_bytes(b"must never be opened")
    with pytest.raises(AdapterError, match="official test material"):
        _run(_entry({"label_col": "Overall quality", "label_codes": OQ}, list(OQ.values())), raw)


def test_refuses_test_or_mismatched_tables_and_patient_overlap(tmp_path):
    raw = tmp_path / "raw"
    _regular_tree(raw)
    oq = {"label_col": "Overall quality", "label_codes": OQ}
    test_table = {"test": "regular_fundus_images/Online-Challenge1&2-Evaluation/Challenge1_upload.csv"}
    with pytest.raises(AdapterError, match="never read"):
        _run(_entry(oq, list(OQ.values()), tables=test_table), raw)
    swapped = {"val": "regular_fundus_images/regular-fundus-training/regular-fundus-training.csv"}
    with pytest.raises(AdapterError, match="listed as 'val'"):
        _run(_entry(oq, list(OQ.values()), tables=swapped), raw)
    with pytest.raises(AdapterError, match="exactly one"):
        _run(_entry({**oq, "label_col_by_eye": COLS}, list(OQ.values())), raw)
    _write_regular(raw, "regular-fundus-validation", [_row("1", "1_l9", left="0")])      # patient 1 also in val
    with pytest.raises(AdapterError, match="patients in both"):
        _run(_entry(oq, list(OQ.values())), raw)


def test_refuses_readme_that_disagrees_with_label_codes(tmp_path):
    raw = tmp_path / "raw"
    _regular_tree(raw)
    with pytest.raises(AdapterError, match="in the Readme"):
        _run(_entry({"label_col": "Overall quality", "label_codes": {**OQ, 1: "Quality is good"}}, list(OQ.values())), raw)


def test_split_use_train_only_never_opens_the_val_table(tmp_path):
    raw = tmp_path / "raw"
    _regular_tree(raw)
    (raw / ROOT / "regular_fundus_images/regular-fundus-validation/regular-fundus-validation.csv").write_bytes(b"\xff\xfe broken")
    entry = _entry({"label_col": "Overall quality", "label_codes": OQ}, list(OQ.values()))
    entry["split"]["use"] = ["train"]
    recs, st = _run(entry, raw)
    assert {r["official_split"] for r in recs} == {"train"} and st["skipped_split:val"] == 1


# ---- coordinator decisions 2026-10-24: corner black-out, dropped screen captures, Set-B test-like ------------------
FRAME = (128, 120)
CIRCLE = (64.0, 60.0, 40.0)
BLACKOUT = {"frames": {"128x120": list(CIRCLE)}, "margin_px": 3, "guard_band_px": 12, "guard_max_px": 0,
            "jpeg_quality": 95}
TRAIN_TABLE = {"train": "regular_fundus_images/regular-fundus-training/regular-fundus-training.csv"}
VAL_TABLE = {"val": "regular_fundus_images/regular-fundus-validation/regular-fundus-validation.csv"}


def _fundus_array(text=False, shift=(0, 0), size=FRAME) -> np.ndarray:
    """Black frame with an orange field-of-view disc (CIRCLE, optionally shifted), optional white text in the top-left
    corner and always a white mark in the top-right corner (which the black-out must leave alone)."""
    w, h = size
    yy, xx = np.mgrid[:h, :w]
    a = np.zeros((h, w, 3), np.uint8)
    cx, cy, r = CIRCLE
    a[(xx - cx - shift[0]) ** 2 + (yy - cy - shift[1]) ** 2 <= r ** 2] = (200, 110, 60)
    if text:
        a[4:14, 3:22] = 255
    a[4:14, 106:125] = 255
    return a


def _fundus(path: Path, **kw) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(_fundus_array(**kw)).save(path, format="PNG")    # lossless pixels under the .jpg name


def test_parse_frames():
    assert m.parse_frames({"1736x1824": [868, 912, 830], " 64 x 60 ": [32, 30.5, 20]}) == {
        (1736, 1824): (868.0, 912.0, 830.0), (64, 60): (32.0, 30.5, 20.0)}
    for bad in ({}, None, [["64x60", [32, 30, 20]]], {"64x60": [32, 30]}, {"64*60": [32, 30, 20]},
                {"64x60": [70, 30, 20]}, {"64x60": [32, 30, 0]}, {"64x60": None},
                {"64x60": [32, 30, 20], "64 x 60": [32, 30, 20]}):
        with pytest.raises(AdapterError):
            m.parse_frames(bad)


def test_corner_region_is_the_top_left_quadrant_outside_the_grown_disc():
    w, h, cx, cy, r, margin = 40, 36, 20.0, 18.0, 12.0, 2.0
    reg = m.corner_region(w, h, cx, cy, r, margin)
    assert reg.shape == (h, w) and reg.dtype == bool and not reg.flags.writeable
    brute = np.array([[x < cx and y < cy and (x - cx) ** 2 + (y - cy) ** 2 > (r + margin) ** 2 for x in range(w)]
                      for y in range(h)])
    assert (reg == brute).all()
    assert reg[0, 0] and reg[17, 0] and reg[0, 19] and reg[17, 5]           # corner, left / top edge, beyond r + margin
    assert not reg[17, 7]                                                    # 13.04 px from the centre: in the margin
    assert not reg[18, 0] and not reg[0, 20] and not reg[0, w - 1] and not reg[h - 1, 0] and not reg[h - 1, w - 1]
    assert not reg[18, 20]
    assert reg.sum() > m.corner_region(w, h, cx, cy, r, margin + 3).sum()


def test_blackout_corner_blackens_only_the_corner_region_and_counts_marks():
    a = _fundus_array(text=True)
    before = a.copy()
    counts = m.blackout_corner(a, CIRCLE, 3, 12)
    region = m.corner_region(FRAME[0], FRAME[1], *CIRCLE, 3)
    assert counts == {"lit_px": 190, "white_px": 190, "near_lit_px": 0}        # the 10 x 19 px text block
    assert a[region].max() == 0 and (a[~region] == before[~region]).all()
    assert (a[4:14, 106:125] == 255).all()                                     # top-right mark untouched
    plain = _fundus_array()
    assert m.blackout_corner(plain, CIRCLE, 3, 12) == {"lit_px": 0, "white_px": 0, "near_lit_px": 0}
    # a disc 6 px up and left of the table position reaches into the guard band (and the margin would not save it)
    shifted = m.blackout_corner(_fundus_array(shift=(-6, -6)), CIRCLE, 3, 12)
    assert shifted["near_lit_px"] > 0 and shifted["white_px"] == 0


def _blackout_tree(raw: Path) -> Path:
    rows = [_row("1", "1_l1", left="0"), _row("1", "1_r1", right="2"), _row("2", "2_l1", left="1"),
            _row("27", "27_l1", left="0"), _row("27", "27_r1", right="0")]
    _write_regular(raw, "regular-fundus-training", rows, files=[])
    d = raw / ROOT / "regular_fundus_images" / "regular-fundus-training" / "Images"
    _fundus(d / "1" / "1_l1.jpg", text=True)
    _fundus(d / "1" / "1_r1.jpg", text=True)
    _fundus(d / "2" / "2_l1.jpg")
    for name in ("27_l1.jpg", "27_r1.jpg"):              # screen captures: invalid bytes prove they are never opened
        (d / "27").mkdir(parents=True, exist_ok=True)
        (d / "27" / name).write_bytes(b"screen capture: must never be opened")
    _write_regular(raw, "regular-fundus-validation", [_row("265", "265_l1", left="3")], files=[])
    (raw / ROOT / "regular_fundus_images/regular-fundus-validation/regular-fundus-validation.csv").write_bytes(
        b"\xff\xfe Set-B is test-like: must never be read")
    return d


def _blackout_entry(**over):
    args = {"label_col_by_eye": COLS, "label_codes": DR, "test_like_splits": ["val"], "drop_patients": [27],
            "corner_blackout": BLACKOUT, **over}
    e = _entry(args, [v for v in DR.values() if v], tables=dict(TRAIN_TABLE))
    e["split"]["use"] = ["train"]
    return e


def test_end_to_end_corner_blackout_and_dropped_patients(tmp_path):
    raw = tmp_path / "raw"
    d = _blackout_tree(raw)
    entry = _blackout_entry()
    recs, st = _run(entry, raw)
    assert sorted(Path(r["relpath"]).stem for r in recs) == ["1_l1", "1_r1", "2_l1"]
    assert {r["official_split"] for r in recs} == {"train"} and st["invalid_records"] == 0
    assert st["skip:drop_patients"] == 2 and not st["unreferenced_image"] and not st["drop_patients_not_in_tables_read"]
    assert (st["corner_blackout_images"], st["corner_blackout_text_images"], st["corner_blackout_lit_images"]) == (3, 2, 2)
    far = m.corner_region(FRAME[0], FRAME[1], *CIRCLE, 3 + 8)     # the region minus one JPEG block next to the disc
    for r in recs:
        img, src = Path(r["image"]), d / Path(r["relpath"]).relative_to(
            f"{ROOT}/regular_fundus_images/regular-fundus-training/Images")
        assert img.is_relative_to(raw / "_derived" / "corner_blackout") and img.as_posix().endswith(r["relpath"])
        assert r["group"] == f"regular_fundus_images/regular-fundus-training/Images/{Path(r['relpath']).parent.name}"
        assert r["size"] == list(FRAME) and Image.open(img).format == "JPEG"
        a = np.asarray(Image.open(img).convert("RGB")).astype(int)
        assert a[:8, :8].max() == 0 and a[4:14, 3:22].max() <= 3                 # the text is gone
        assert np.abs(a[a.shape[0] // 2, 40:90] - (200, 110, 60)).max() <= 3     # the field of view is kept
        assert a[4:14, 106:125].min() >= 250                                     # top-right mark kept
        assert a[far].max() <= 3                                                 # black, up to JPEG noise
        meta = m.read_meta(img)
        assert meta["frame"] == list(FRAME) and meta["src_bytes"] == src.stat().st_size and meta["near_lit_px"] == 0
    # a second run reuses every derived file
    mtimes = {r["image"]: os.stat(r["image"]).st_mtime_ns for r in recs}
    recs2, st2 = _run(entry, raw)
    assert {r["image"]: os.stat(r["image"]).st_mtime_ns for r in recs2} == mtimes
    assert st2["corner_blackout_text_images"] == 2
    # a derived file whose comment does not match (here: a foreign JPEG) is rewritten
    victim = Path(recs[0]["image"])
    Image.new("RGB", FRAME, (9, 9, 9)).save(victim, format="JPEG", comment=b'{"v": 1}')
    _run(entry, raw)
    assert m.read_meta(victim)["frame"] == list(FRAME) and np.asarray(Image.open(victim))[60, 64].max() > 100
    # a changed source is redone; other parameters write to another folder
    _fundus(d / "2" / "2_l1.jpg", text=True)
    _, st3 = _run(entry, raw)
    assert st3["corner_blackout_text_images"] == 3
    def key_dirs(rs):
        return {Path(r["image"]).relative_to(raw / "_derived" / "corner_blackout").parts[0] for r in rs}
    recs4, _ = _run(_blackout_entry(corner_blackout={**BLACKOUT, "margin_px": 4}), raw)
    assert len(key_dirs(recs)) == len(key_dirs(recs4)) == 1 and key_dirs(recs) != key_dirs(recs4)
    # without corner_blackout the raw files are yielded unchanged
    recs5, st5 = _run(_blackout_entry(corner_blackout=None), raw)
    assert all(Path(r["image"]).is_relative_to(raw / ROOT) for r in recs5) and not st5["corner_blackout_images"]


def test_corner_blackout_refuses_unknown_frames_and_misplaced_discs(tmp_path):
    raw = tmp_path / "raw"
    d = _blackout_tree(raw)
    _fundus(d / "2" / "2_l1.jpg", size=(130, 120))
    with pytest.raises(AdapterError, match="no field-of-view geometry"):
        _run(_blackout_entry(), raw)
    _fundus(d / "2" / "2_l1.jpg", shift=(-6, -6))
    with pytest.raises(AdapterError, match="geometry does not fit"):
        _run(_blackout_entry(), raw)
    assert not list((raw / "_derived").rglob("2_l1.jpg"))                     # nothing written for the refused image


def test_set_b_is_test_like(tmp_path):
    raw = tmp_path / "raw"
    _blackout_tree(raw)
    listed = _blackout_entry()
    listed["adapter_args"]["tables"] = {**TRAIN_TABLE, **VAL_TABLE}
    with pytest.raises(AdapterError, match="test-like tables are never read"):
        _run(listed, raw)
    used = _blackout_entry()
    used["split"]["use"] = ["train", "val"]
    with pytest.raises(AdapterError, match="names test-like split"):
        _run(used, raw)
    # the default split.use (train + val) is refused as well, and so is a test-like UWF validation table
    default = _blackout_entry()
    del default["split"]["use"]
    with pytest.raises(AdapterError, match="names test-like split"):
        _run(default, raw)
    uwf = _entry({"label_col": "DR_level", "label_codes": UWF, "test_like_splits": ["val"]},
                 [v for v in UWF.values() if v], part="uwf",
                 tables={"val": "ultra-widefield_images/ultra-widefield-validation/ultra-widefield-validation.csv"})
    uwf["split"]["use"] = ["train"]
    with pytest.raises(AdapterError, match="test-like tables are never read"):
        _run(uwf, raw)
