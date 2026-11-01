import zipfile
from collections import Counter
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pytest
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom import amd_sd as m

COLORS = {"255,0,0": "SRF", "0,255,0": "IRF", "0,0,255": "PED", "255,255,0": "SHRM", "255,0,255": "IS/OS"}
PAL, VALUES = m.palette_from_args(COLORS)          # 1 IRF, 2 IS/OS, 3 PED, 4 SHRM, 5 SRF
IDX = {n: v for v, n in VALUES.items()}


# ---- lists and tables ----------------------------------------------------------------------------------------------
def test_read_list_crlf_and_format(tmp_path):
    p = tmp_path / "training.txt"
    p.write_bytes(b"129_1.png\r\n129_10.png\r\n\r\n9_9.png\r\n")
    assert m.read_list(p) == ["129_1.png", "129_10.png", "9_9.png"]
    q = tmp_path / "bad.txt"
    q.write_text("12_3.png\nimages/12/12_4.png\n12_5\n")
    with pytest.raises(AdapterError, match="not '<eye>_<x>.png'"):
        m.read_list(q)


def test_name_splits_refuses_overlap_and_aliases():
    assert m.name_splits({"train": ["1_1.png", "1_2.png"], "test": ["10_1.png"]}) == \
        {"1_1.png": "train", "1_2.png": "train", "10_1.png": "test"}
    with pytest.raises(AdapterError, match="listed as train and as test"):
        m.name_splits({"train": ["1_1.png"], "test": ["1_1.png"]})
    with pytest.raises(AdapterError, match="split_lists"):
        m.name_splits({"train": ["1_1.png"], "validation": ["10_1.png"]})     # an alias is never accepted
    with pytest.raises(AdapterError, match="split_lists"):
        m.name_splits({"train": ["1_1.png"]})                                 # the test list is required (guard)


def test_parse_name():
    assert m.parse_name("12_3.png") == ("12", 3)
    with pytest.raises(AdapterError):
        m.parse_name("12_3.jpg")


def test_eye_patients_normalises_and_refuses_duplicates():
    rows = [{"Patient ID": "17", "Eye ID": "18"}, {"Patient ID": "17.0", "Eye ID": "59.0"}, {"Patient ID": "", "Eye ID": ""}]
    assert m.eye_patients(rows) == {"18": "17", "59": "17"}
    with pytest.raises(AdapterError, match="listed twice"):
        m.eye_patients(rows + [{"Patient ID": "3", "Eye ID": "18"}])
    with pytest.raises(AdapterError, match="no patient ID"):
        m.eye_patients([{"Patient ID": "", "Eye ID": "4"}])
    assert m.num_key(" 61 ") == m.num_key("61.0") == m.num_key(61.0) == "61" and m.num_key("OD") == "OD"


def write_xlsx(path: Path, rows: list[list]) -> None:
    """Minimal one-sheet workbook: strings as shared strings, numbers as numeric cells."""
    strings: list[str] = []

    def cell(ref: str, v) -> str:
        if isinstance(v, str):
            if v not in strings:
                strings.append(v)
            return f'<c r="{ref}" t="s"><v>{strings.index(v)}</v></c>'
        return f'<c r="{ref}"><v>{v}</v></c>'
    body = "".join(f'<row r="{i + 1}">' + "".join(cell(f"{chr(65 + j)}{i + 1}", v) for j, v in enumerate(r)) + "</row>"
                   for i, r in enumerate(rows))
    ns = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("[Content_Types].xml", "<Types/>")
        z.writestr("xl/workbook.xml", f'<workbook {ns} xmlns:r="{rel}"><sheets>'
                                      f'<sheet name="Sheet1" sheetId="1" r:id="rId1"/></sheets></workbook>')
        z.writestr("xl/_rels/workbook.xml.rels",
                   '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   '<Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>')
        z.writestr("xl/worksheets/sheet1.xml", f"<worksheet {ns}><sheetData>{body}</sheetData></worksheet>")
        z.writestr("xl/sharedStrings.xml", f"<sst {ns}>" + "".join(f"<si><t>{escape(s)}</t></si>" for s in strings)
                   + "</sst>")


def test_read_xlsx_shared_strings_and_numbers(tmp_path):
    p = tmp_path / "d.xlsx"
    write_xlsx(p, [["Patient ID", "Eye ID", "Eye category"], [1, 1, "OS"], [17, 59.0, "OS"]])
    assert m.read_xlsx(p) == [{"Patient ID": "1", "Eye ID": "1", "Eye category": "OS"},
                              {"Patient ID": "17", "Eye ID": "59.0", "Eye category": "OS"}]


# ---- composite and mask --------------------------------------------------------------------------------------------
def test_palette_sorted_natives_black_first():
    assert VALUES == {1: "IRF", 2: "IS/OS", 3: "PED", 4: "SHRM", 5: "SRF"}
    assert PAL[0].tolist() == [0, 0, 0] and PAL[IDX["IS/OS"]].tolist() == [255, 0, 255]
    with pytest.raises(AdapterError, match="bad mask colour"):
        m.palette_from_args({"0,0,0": "SRF"})
    with pytest.raises(AdapterError, match="two colours"):
        m.palette_from_args({"255,0,0": "SRF", "254,0,0": "SRF"})


def test_split_composite_and_grey_deviation():
    rgb = np.zeros((4, 20, 3), np.uint8)
    rgb[:, :10] = 100                                   # grey B-scan
    rgb[:, 8, 0] = 160                                  # chroma bleed next to the seam
    left, right = m.split_composite(rgb, 10)
    assert left.shape == right.shape == (4, 10, 3)
    assert m.grey_deviation(left, seam_margin=3) == 0 and m.grey_deviation(left, seam_margin=0) == 60
    with pytest.raises(ValueError):
        m.split_composite(rgb, 9)


def test_decode_mask_nearest_colour_ties_to_black():
    px = np.array([[[0, 0, 0], [6, 1, 4], [247, 5, 247], [189, 47, 185], [73, 0, 69], [127, 0, 0]],
                   [[139, 80, 0], [240, 240, 112], [16, 16, 144], [0, 0, 254], [128, 128, 128], [128, 0, 0]]], np.uint8)
    lm, dist = m.decode_mask(px, PAL)
    names = [[VALUES.get(int(v), "bg") for v in row] for row in lm]
    assert names[0] == ["bg", "bg", "IS/OS", "IS/OS", "bg", "bg"]    # band core and ramp; dark ramp tail stays black
    assert names[1][1:4] == ["SHRM", "PED", "PED"]                    # chroma-tinted yellow edge, dim blue
    assert names[1][4] == "bg" and dist[1, 4] == 128                  # equidistant from every colour: tie goes to black
    assert names[1][5] == "SRF"                                       # just past the midpoint of a red ramp
    assert names[1][0] == "SRF" and dist[1, 0] == 116                 # an orange edge pixel decodes red (cleanup's job)


def _lm(rows: list[str]) -> np.ndarray:
    key = {".": 0, "i": IDX["IRF"], "o": IDX["IS/OS"], "p": IDX["PED"], "y": IDX["SHRM"], "r": IDX["SRF"]}
    return np.array([[key[c] for c in row] for row in rows], np.uint8)


def test_clean_label_map_specks():
    lm = _lm(["........",
              ".pppp...",
              ".prpp..r",
              ".pppp...",
              "........"])
    st = Counter()
    out = m.clean_label_map(lm, len(PAL), speck_area=4, sliver_ring_frac=0.25, stats=st)
    assert (out[1:4, 1:5] == IDX["PED"]).all()          # an embedded speck joins the region around it
    assert out[2, 7] == 0                               # an isolated speck becomes background
    assert st["cleanup:speck"] == 2


def test_clean_label_map_edge_sliver_vs_thin_isolated_and_thick():
    lm = _lm(["yyyyyyyyyyyy",
              "yyyyyyyyyyyy",
              "yyyyyyyyyyyy",
              "rrrrrrr.....",          # 7 px red line along the yellow edge: blend artifact
              "............",
              "..........i.",
              "..........i.",
              "..........i.",
              "..........i.",          # thin isolated IRF, 4 px (no other class in its ring): kept
              "............",
              "yyyy........",
              "yyyyrrr.....",
              "yyyyrrr.....",
              "yyyyrrr.....",          # 3 x 3 red block touching yellow: survives the erosion, kept
              "yyyy........"])
    st = Counter()
    out = m.clean_label_map(lm, len(PAL), speck_area=4, sliver_ring_frac=0.25, stats=st)
    assert not (out[3] == IDX["SRF"]).any() and (out[3] == 0).all()     # ring majority is background
    assert (out[5:9, 10] == IDX["IRF"]).all()
    assert (out[11:14, 4:7] == IDX["SRF"]).all() and (out[:3] == IDX["SHRM"]).all()
    assert st == Counter({"cleanup:edge_sliver": 1})


def test_mask_fields_boxes_skip_excluded_and_small():
    lm = np.zeros((20, 30), np.uint8)
    lm[2:4, :] = IDX["IS/OS"]                          # band: mask only
    lm[10:16, 5:10] = IDX["PED"]                       # 30 px: boxed
    lm[10:13, 20:23] = IDX["SRF"]                      # 9 px: mask only (below min_area)
    f = m.mask_fields(lm, VALUES, {"IS/OS"}, min_area=16)
    assert f["mask_labels"] == f["labels"] == ["IS/OS", "PED", "SRF"]
    assert f["mask_values"] == {"2": "IS/OS", "3": "PED", "5": "SRF"}
    assert f["boxes"] == [[5.0, 10.0, 5.0, 6.0]] and f["box_labels"] == ["PED"]
    assert f["count"] is None and f["size"] == [30, 20]


def test_derive_tag_tracks_args():
    t = m.derive_tag(570, PAL, 4, 0.25)
    assert t.startswith(f"v{m.DERIVE_VERSION}_")
    assert len({t, m.derive_tag(570, PAL, 5, 0.25), m.derive_tag(570, PAL, 4, 0.3), m.derive_tag(571, PAL, 4, 0.25)}) == 4


# ---- synthetic tree ------------------------------------------------------------------------------------------------
SEAM = 40


def _composite(path: Path, lesion: bool) -> None:
    rgb = np.zeros((30, 2 * SEAM, 3), np.uint8)
    rgb[:, :SEAM] = 90                                  # grey B-scan
    rgb[20:23, SEAM:] = (250, 3, 248)                  # IS/OS band across the mask
    if lesion:
        rgb[8:14, SEAM + 10: SEAM + 18] = (252, 2, 1)  # 48 px SRF
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(path)


def _tree(tmp_path: Path) -> tuple[Path, dict]:
    raw = tmp_path / "raw"
    root = raw / "AMD-SD"
    _composite(root / "images/1/1_1.png", lesion=True)
    _composite(root / "images/1/1_2.png", lesion=False)
    (root / "images/1/1_9.png").write_bytes(b"not a png")        # unlisted: must be skipped unopened
    _composite(root / "images/3/3_1.png", lesion=True)           # eye 3 = second eye of patient 1
    (root / "training.txt").write_bytes(b"1_1.png\r\n1_2.png\r\n3_1.png\r\n")
    (root / "validation.txt").write_bytes(b"2_1.png\r\n2_2.png\r\n")
    write_xlsx(root / "Demographics of the participants.xlsx",
               [["Patient ID", "Eye ID", "Eye category"], [1, 1, "OD"], [2, 2, "OS"], [1, 3, "OS"]])
    entry = {"id": "amd_sd", "source": {"download_group": "amd_sd"}, "split": {"use": ["train", "val"]}}
    args = {"split_lists": {"train": "training.txt", "test": "validation.txt"},
            "patient_table": {"file": "Demographics of the participants.xlsx"}, "seam_x": SEAM, "mask_colors": COLORS,
            "box_exclude_labels": ["IS/OS"], "min_area": 16}
    return raw, {"entry": entry, "args": args}


def test_iter_records_synthetic_tree(tmp_path):
    raw, cfg = _tree(tmp_path)
    ctx = Context(cfg["entry"], raw, tmp_path / "work", cfg["args"])
    recs = list(m.iter_records(ctx))
    assert [r["relpath"] for r in recs] == ["AMD-SD/images/1/1_1.png", "AMD-SD/images/1/1_2.png", "AMD-SD/images/3/3_1.png"]
    assert {r["group"] for r in recs} == {"patient_1"} and len({r["split"] for r in recs}) == 1
    assert ctx.stats["skipped_split:unknown"] == 1 and ctx.stats["derived_written"] == 3
    r = recs[0]
    assert r["official_split"] == "train" and r["mask_labels"] == ["IS/OS", "SRF"]
    assert r["box_labels"] == ["SRF"] and r["boxes"] == [[10.0, 8.0, 8.0, 6.0]] and r["size"] == [SEAM, 30]
    with Image.open(r["image"]) as im:                 # the derived left half, never the composite
        assert im.mode == "L" and im.size == (SEAM, 30)
    with Image.open(r["mask"]) as mk:
        assert set(np.unique(np.asarray(mk)).tolist()) == {0, IDX["IS/OS"], IDX["SRF"]}
    assert recs[1]["mask_labels"] == ["IS/OS"] and recs[1]["boxes"] == []
    again = list(m.iter_records(Context(cfg["entry"], raw, tmp_path / "work", cfg["args"])))   # derived files reused
    assert [(a["mask_labels"], a["boxes"]) for a in again] == [(b["mask_labels"], b["boxes"]) for b in recs]


def test_iter_records_refuses_test_images_on_disk(tmp_path):
    raw, cfg = _tree(tmp_path)
    (raw / "AMD-SD/images/2").mkdir()
    (raw / "AMD-SD/images/2/2_1.png").write_bytes(b"never opened")
    with pytest.raises(AdapterError, match="official test image"):
        list(m.iter_records(Context(cfg["entry"], raw, tmp_path / "work", cfg["args"])))


def test_iter_records_requires_every_eye_in_table(tmp_path):
    raw, cfg = _tree(tmp_path)
    _composite(raw / "AMD-SD/images/4/4_1.png", lesion=True)
    (raw / "AMD-SD/training.txt").write_bytes(b"1_1.png\r\n4_1.png\r\n")
    with pytest.raises(AdapterError, match="eye 4 is missing"):
        list(m.iter_records(Context(cfg["entry"], raw, tmp_path / "work", cfg["args"])))


def test_iter_records_skips_bad_composites(tmp_path):
    raw, cfg = _tree(tmp_path)
    root = raw / "AMD-SD"
    eye = root / "images/1"
    Image.fromarray(np.zeros((30, 2 * SEAM + 2, 3), np.uint8)).save(eye / "1_3.png")   # wrong width
    tinted = np.zeros((30, 2 * SEAM, 3), np.uint8)
    tinted[:, :SEAM] = (90, 90, 140)                                                      # B-scan not grey
    Image.fromarray(tinted).save(eye / "1_4.png")
    noisy = np.zeros((30, 2 * SEAM, 3), np.uint8)
    noisy[:, :SEAM] = 90
    noisy[:, SEAM:] = (0, 128, 128)                                                       # mask far from the palette
    Image.fromarray(noisy).save(eye / "1_5.png")
    blank = np.zeros((30, 2 * SEAM, 3), np.uint8)
    blank[:, :SEAM] = 90                                                                  # nothing annotated
    Image.fromarray(blank).save(eye / "1_6.png")
    (root / "training.txt").write_bytes(b"1_1.png\r\n1_3.png\r\n1_4.png\r\n1_5.png\r\n1_6.png\r\n")
    ctx = Context(cfg["entry"], raw, tmp_path / "work", cfg["args"])
    recs = list(m.iter_records(ctx))
    assert [r["relpath"] for r in recs] == ["AMD-SD/images/1/1_1.png"]
    skips = ("skip:composite_size", "skip:left_half_not_grey", "skip:mask_off_palette", "skip:empty_mask")
    assert [ctx.stats[k] for k in skips] == [1, 1, 1, 1]
