"""Spine-Mets-CT-SEG adapter: lesion-table parsing and join, SEG frame geometry, label-map clean-up (fragments, blanked
slices, scan-edge truncation), level runs and windows, slice picks, boxes, both render modes on a synthetic volume, and
a tiny synthetic DICOM CT + flipped multi-frame SEG patient end to end in both modes."""
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pytest
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, iter_dataset
from data_engine.adapters.custom import duke_breast_mri as duke
from data_engine.adapters.custom import spine_mets_ct_seg as m

NATIVES_V = [f"{lv} vertebra" for lv in m.LEVELS]
NATIVES_L = ["Not-involved", "Lytic", "Blastic", "Mixed"]
SEG_LEVEL = {f"{lv} vertebra": lv for lv in m.LEVELS}


# ---- lesion table ---------------------------------------------------------------------------------------------------
def test_level_tokens_and_lists():
    assert m.level_token("t11") == "T11" and m.level_token(" L5 ") == "L5" and m.level_token("S1") == "S1"
    assert m.level_token("L6") is None and m.level_token("T0") is None and m.level_token("C8") is None
    assert m.level_token("T") is None and m.level_token("lesion") is None
    assert m.parse_level_list("T1, T2 T3, T4, L3 L4, L5") == (["T1", "T2", "T3", "T4", "L3", "L4", "L5"], [])
    assert m.parse_level_list("L3,L4") == (["L3", "L4"], [])
    assert m.parse_level_list("L5, L4") == (["L5", "L4"], [])        # order kept as written
    assert m.parse_level_list(None) == ([], []) and m.parse_level_list("  ") == ([], [])
    assert m.parse_level_list("T9-T11") == (["T9", "T10", "T11"], [])
    assert m.parse_level_list("T11-L1") == ([], ["T11-L1"])           # ranges never cross regions
    assert m.parse_level_list("L1 fracture") == (["L1"], ["fracture"])


def test_parse_lesion_text():
    t = m.parse_lesion_text("Mixed lesion; L3, Small Blastic lesions: L5, L4")
    assert t == {"none": False, "levels": {"L3": "Mixed", "L5": "Blastic", "L4": "Blastic"}, "bad": []}
    t = m.parse_lesion_text("Hemangioma (noncancerous Tumor): T8, Mixed lesion: T2")
    assert t["levels"] == {"T8": "other:hemangioma", "T2": "Mixed"} and not t["bad"]
    assert m.parse_lesion_text("Lytic lesion:T12, L1, L5.")["levels"] == {"T12": "Lytic", "L1": "Lytic", "L5": "Lytic"}
    assert m.parse_lesion_text("Blastic lesions: T3, L2 and L3")["levels"] == {"T3": "Blastic", "L2": "Blastic",
                                                                               "L3": "Blastic"}
    assert m.parse_lesion_text("No lesions observed") == {"none": True, "levels": {}, "bad": []}
    assert m.parse_lesion_text("")["bad"] == ["empty"]
    assert m.parse_lesion_text("T4 lytic")["bad"] == ["level_before_class:T4"]
    assert "unknown_word:Sclerotic" in m.parse_lesion_text("Lytic lesion: T2, Sclerotic: T4")["bad"]
    assert m.parse_lesion_text("Lytic lesion: T4, Blastic lesion: T4")["bad"] == ["level_in_two_classes:T4"]


def test_join_classes_never_merges_or_guesses():
    cells = {"Blastic": "T2", "Lytic": None, "Mixed": None}
    out, st, stop = m.join_classes(["T1", "T2", "T3"], cells, "Blastic lesion: T2")
    assert stop is None and out == {"T1": "Not-involved", "T2": "Blastic", "T3": "Not-involved"} and not st
    # 12855: the text names another class than the column -> skipped, never resolved
    out, st, _ = m.join_classes(["L3", "L4", "L5"], {"Lytic": "L3, L4", "Blastic": None, "Mixed": None},
                                "Mixed lesions: L3, L4")
    assert out == {"L5": "Not-involved"} and st["skip_vertebra:text_conflict:Lytic->Mixed"] == 2
    # 10250: a hemangioma named only in the text is not 'Not-involved'
    out, st, _ = m.join_classes(["T7", "T8"], {"Lytic": None, "Blastic": None, "Mixed": None},
                                "Hemangioma (noncancerous Tumor): T8")
    assert out == {"T7": "Not-involved"} and st["skip_vertebra:text_only:other:hemangioma"] == 1
    out, st, _ = m.join_classes(["T5"], {"Lytic": "T5", "Blastic": "T5", "Mixed": None}, "Blastic lesion: T5")
    assert out == {} and st["skip_vertebra:several_class_columns"] == 1
    out, st, _ = m.join_classes(["T2"], {"Lytic": "T1, S1", "Blastic": None, "Mixed": None}, "Lytic lesion: T1, S1")
    assert out == {"T2": "Not-involved"}
    assert st["listed_level_without_mask:T1"] == 1 and st["listed_level_outside_seg_levels:S1"] == 1
    assert m.join_classes(["T1"], {"Lytic": "T1 fracture"}, "Lytic lesion: T1")[2] == "unparsed_class_cell:Lytic"
    assert m.join_classes(["T1"], {"Lytic": "T1"}, "No lesions observed")[2] == "text_none_but_class_cells"
    assert m.join_classes(["T1"], {"Lytic": None}, "T1 is odd")[2].startswith("unparsed_text:")


def _col(c: int) -> str:
    s = ""
    c += 1
    while c:
        c, r = divmod(c - 1, 26)
        s = chr(65 + r) + s
    return s


def _xlsx(path: Path, sheets: dict) -> None:
    """Minimal workbook: sheets = {name: {(row, col): value}} (row 1-based, col 0-based); text shared, numbers inline."""
    shared, index, parts = [], {}, {}
    for k, (name, cells) in enumerate(sheets.items(), 1):
        rows = defaultdict(list)
        for (r, c), v in sorted(cells.items()):
            ref = f"{_col(c)}{r}"
            if isinstance(v, (int, float)):
                rows[r].append(f'<c r="{ref}"><v>{v}</v></c>')
            else:
                index.setdefault(v, len(shared))
                if index[v] == len(shared):
                    shared.append(v)
                rows[r].append(f'<c r="{ref}" t="s"><v>{index[v]}</v></c>')
        body = "".join(f'<row r="{r}">{"".join(cs)}</row>' for r, cs in sorted(rows.items()))
        parts[f"xl/worksheets/sheet{k}.xml"] = f'<worksheet xmlns="{duke._M}"><sheetData>{body}</sheetData></worksheet>'
    parts["xl/workbook.xml"] = (f'<workbook xmlns="{duke._M}" xmlns:r="{duke._R}"><sheets>'
                                + "".join(f'<sheet name="{escape(n)}" sheetId="{k}" r:id="rId{k}"/>'
                                          for k, n in enumerate(sheets, 1)) + "</sheets></workbook>")
    parts["xl/_rels/workbook.xml.rels"] = (f'<Relationships xmlns="{duke._PR}">'
                                           + "".join(f'<Relationship Id="rId{k}" Type="ws" Target="worksheets/sheet{k}.xml"/>'
                                                     for k in range(1, len(sheets) + 1)) + "</Relationships>")
    parts["xl/sharedStrings.xml"] = f'<sst xmlns="{duke._M}">' + "".join(f"<si><t>{escape(s)}</t></si>" for s in shared) + "</sst>"
    with zipfile.ZipFile(path, "w") as z:
        for name, xml in parts.items():
            z.writestr(name, xml)


HEADER = ["Case", "Age (Y)", "Sex", "Vertebrae with Lesions", "Blastic", "Lytic", "Mixed", "Comments/Fractures"]
CLASS_COLUMNS = {"Blastic": "Blastic", "Lytic": "Lytic", "Mixed": "Mixed"}


def _table(path: Path, rows: list[list]) -> None:
    cells = {(1, j): h for j, h in enumerate(HEADER)}
    for i, row in enumerate(rows, 2):
        for j, v in enumerate(row):
            if v is not None:
                cells[(i, j)] = v
    _xlsx(path, {"Data Dictionary": {(1, 0): "Column Title", (1, 1): "Definition"}, "Spine-Mets-CT-SEG": cells})


def test_read_lesion_table(tmp_path):
    p = tmp_path / "t.xlsx"
    _table(p, [[10250, 60, "M", "Mixed lesion: T2", None, None, "T2", "x"],
               ["10352", 70, "F", "No lesions observed", None, None, None, None],
               [10355.0, 66, "M", "Lytic lesions: L1, T11", None, "L1, T11", None, None]])
    t = m.read_lesion_table(p, "Spine-Mets-CT-SEG", "Case", "Vertebrae with Lesions", CLASS_COLUMNS)
    assert sorted(t) == ["10250", "10352", "10355"]
    assert t["10250"] == {"cells": {"Blastic": None, "Lytic": None, "Mixed": "T2"}, "text": "Mixed lesion: T2"}
    assert t["10355"]["cells"]["Lytic"] == "L1, T11"
    with pytest.raises(AdapterError, match="no column"):
        m.read_lesion_table(p, "Spine-Mets-CT-SEG", "Case", "Vertebrae with Lesions", {"Sclerotic": "Blastic"})
    _table(p, [[10250, 1, "M", "x", None, None, None, None], [10250, 1, "M", "x", None, None, None, None]])
    with pytest.raises(AdapterError, match="repeated case id"):
        m.read_lesion_table(p, "Spine-Mets-CT-SEG", "Case", "Vertebrae with Lesions", CLASS_COLUMNS)


# ---- DICOM geometry ------------------------------------------------------------------------------------------------
def test_axial_flips():
    assert m.axial_flips([1, 0, 0, 0, 1, 0]) == (False, False)
    assert m.axial_flips([-1, 0, 0, 0, -1, 0]) == (True, True)
    assert m.axial_flips([1, 0, 0, 0, 0, -1]) is None                  # coronal
    assert m.axial_flips([1, 0, 0]) is None


def test_frame_mapping_follows_both_geometries():
    eye, flip = (1, 0, 0, 0, 1, 0), (1, 0, 0, 0, -1, 0)
    ipp = [-100.0, -50.0, 20.0]
    # the Spine-Mets layout: frame rows run anterior, origin on the slice's last row (40 rows of 0.5 mm)
    assert m.frame_mapping(flip, [-100.0, -50.0 + 39 * 0.5, 20.0], eye, ipp, (0.5, 0.5), 0.01) == (-1, 39, 1, 0)
    assert m.frame_mapping(eye, [-99.0, -50.0, 20.0], eye, ipp, (0.5, 0.5), 0.01) == (1, 0, 1, 2)
    assert m.frame_mapping(eye, [-100.0, -50.0, 21.0], eye, ipp, (0.5, 0.5), 0.01) is None     # another plane
    assert m.frame_mapping(eye, [-99.85, -50.0, 20.0], eye, ipp, (0.5, 0.5), 0.01) is None     # off the pixel grid
    assert m.frame_mapping((0, 1, 0, 1, 0, 0), ipp, eye, ipp, (0.5, 0.5), 0.01) is None        # rotated by 90 degrees
    assert m.frame_mapping(None, ipp, eye, ipp, (0.5, 0.5), 0.01) is None


# ---- label-map clean-up ----------------------------------------------------------------------------------------------
def test_clean_fragments_keeps_near_pieces_only():
    lab = np.zeros((60, 20, 20), np.uint8)
    lab[20:30, 5:15, 5:15] = 1                                     # vertebra
    lab[31:33, 6:8, 6:8] = 1                                       # detached piece 1 voxel above: kept
    lab[50:52, 6:8, 6:8] = 1                                       # 20 mm above the vertebra: dropped
    lab[2:8, 5:15, 5:15] = 2                                       # another level, one piece
    out, dropped = m.clean_fragments(lab, (1.0, 1.0, 1.0), 10.0)
    assert dropped == [(1, 8)]
    assert out[31:33, 6:8, 6:8].all() and not out[50:52].any() and (out == 2).sum() == (lab == 2).sum()
    out2, dropped2 = m.clean_fragments(lab, (1.0, 1.0, 1.0), 25.0)  # a wider margin keeps it
    assert dropped2 == [] and np.array_equal(out2, lab)


def test_blank_ends():
    assert m.blank_ends(np.array([300, 400, 350]), -500) == (0, 0)
    assert m.blank_ends(np.array([-1000, 300, 400, -1000, -1000]), -500) == (1, 2)
    assert m.blank_ends(np.array([300, -1000, 400]), -500) is None      # a blank slice inside the scan
    assert m.blank_ends(np.array([-1000, -1000]), -500) is None
    assert m.values_on(np.array([[[0, 2]], [[1, 1]]]), [0]) == {2}


def _vertebra(lab: np.ndarray, v: int, z0: int, z1: int) -> None:
    """Toy vertebra in a (z, y, x) map, y anterior -> posterior: body rows 2-11 over z0..z1, arch rows 15-24 over
    z0-2..z1-2 (the arch reaches lower than the body, like a spinous process), canal rows 12-14 between them."""
    lab[z0:z1 + 1, 2:12, 4:16] = v
    lab[max(0, z0 - 2):z1 - 1, 15:25, 8:12] = v


def test_edge_truncation_tells_cut_bodies_from_touching_processes():
    lab = np.zeros((40, 28, 20), np.uint8)
    _vertebra(lab, 13, 4, 15)                                       # L1: arch reaches slice 2, body starts at 4
    _vertebra(lab, 12, 20, 31)
    assert m.edge_truncation(lab, 13, 2, 12, 10, 0.2, 0.6) is None              # only the arch reaches slice 2
    lab2 = lab[4:]                                                  # cut through the body at its first slice
    assert m.edge_truncation(lab2, 13, 0, 12, 10, 0.2, 0.6) == "body_cut"
    small = np.zeros_like(lab)
    small[0:3, 15:25, 8:12] = 13                                    # arch only, far smaller than its neighbour
    small[6:9, 2:12, 4:16] = 13
    _vertebra(small, 12, 20, 31)
    assert m.edge_truncation(small, 13, 0, 12, 10, 0.9, 0.6) == "small"
    tiny = np.zeros_like(lab)
    tiny[0:2, 3:5, 9:11] = 13
    assert m.edge_truncation(tiny, 13, 0, None, 10, 0.2, 0.6) == "no_body"


def test_body_ranges_and_cuts_body():
    lab = np.zeros((20, 28, 20), np.uint8)
    _vertebra(lab, 1, 4, 15)
    prof = m.level_profiles(lab)
    assert m.body_ranges(lab, prof, 10) == {0: (2, 11)}
    assert m.cuts_body((2, 11), 6, 0.2) and not m.cuts_body((2, 11), 3, 0.2) and not m.cuts_body(None, 6, 0.2)
    bp = m.body_profile(lab, 1, (2, 11))                            # body z 4..15 (120 px); arch z 2..13 is not counted
    assert bp.tolist() == [0] * 4 + [120] * 12 + [0] * 4 and m.body_profile(lab, 1, None) is None


# ---- runs, windows and picks ----------------------------------------------------------------------------------------
def test_runs_gaps_and_windows():
    assert m.runs([5, 0, 1, 2, 6]) == [[0, 1, 2], [5, 6]] and m.runs([]) == []
    assert m.level_gaps([0, 1, 3, 4]) == [2] and m.level_gaps([]) == []
    assert m.anchored_run(list(range(8)), {0, 1, 2, 4, 5, 6, 7}, 0, None) == [0, 1, 2]
    assert m.anchored_run(list(range(8)), {0, 1, 2, 4, 5, 6, 7}, 0, 7) == [4, 5, 6, 7]
    assert m.anchored_run(list(range(8)), {1, 2}, 0, 7) == []
    full = list(range(17))
    assert m.choose_windows(full, True, True, 2.0, 8, 2.5, 4.0) == [(0, 16)]
    assert m.choose_windows(full, True, True, 5.0, 8, 2.5, 4.0) == [(0, 7), (9, 16)]          # T9 left out
    assert m.choose_windows(full, True, True, 3.0, 8, 2.5, 4.0) == [(0, 7), (0, 16), (9, 16)]
    assert m.choose_windows(list(range(9, 17)), False, True, 3.0, 8, 2.5, 4.0) == [(9, 16)]
    assert m.choose_windows(full, False, False, 1.0, 8, 2.5, 4.0) == []


def test_axial_picks_prefer_clean_slices():
    area = np.array([0, 0, 5, 10, 10, 10, 10, 10, 10, 5, 0])        # extent 2..9; central 60% = 3.4..7.6
    assert m.axial_picks(area, [0.3, 0.5, 0.7], 0.6, 0.5) == [4, 5, 7]
    assert m.axial_picks(area, [0.5], 0.6, 0.5) == [5]
    clean = np.zeros(11, bool)
    clean[6] = True
    assert m.axial_picks(area, [0.3, 0.5, 0.7], 0.6, 0.5, clean) == [6]
    assert m.axial_picks(area, [0.3, 0.5, 0.7], 0.6, 0.5, np.zeros(11, bool)) == [4, 5, 7]   # none clean: fall back
    assert m.axial_picks(np.zeros(5), [0.5], 0.6, 0.5) == []


def test_clean_slices():
    lab = np.zeros((4, 30, 30), np.uint8)
    lab[:, 10:20, 10:20] = 3                                        # target, 100 px per slice
    lab[1, 21:24, 10:20] = 4                                        # neighbour 1 px from the target: 30 px in the crop
    lab[2, 0:2, 0:2] = 4                                            # neighbour far outside the crop box
    clean = m.clean_slices(lab, 3, (0, 3), (1.0, 1.0), 5.0, 0.25)
    assert clean.tolist() == [True, False, True, True]
    assert m.clean_slices(lab, 3, (0, 3), (1.0, 1.0), 5.0, 0.5).tolist() == [True, True, True, True]


# ---- planes, boxes and fields -----------------------------------------------------------------------------------------
def test_planes_spacing_crop_and_square():
    vol = np.arange(3 * 4 * 5).reshape(3, 4, 5)
    assert np.array_equal(m.plane(vol, "axial", 1), vol[1])
    sag = m.plane(vol, "sagittal", 2)
    assert sag.shape == (3, 4) and sag[0, 0] == vol[2, 0, 2]        # superior row first, anterior column first
    cor = m.plane(vol, "coronal", 1)
    assert cor.shape == (3, 5) and cor[0, 0] == vol[2, 1, 0]
    with pytest.raises(AdapterError):
        m.plane(vol, "oblique", 0)
    assert m.plane_spacing((2.0, 0.5, 0.7), "sagittal") == (2.0, 0.5) and m.plane_spacing((2.0, 0.5, 0.7), "axial") == (0.5, 0.7)
    assert m.crop_box([(5, 10, 5, 10)], (1.0, 1.0), (100, 100), (2, 2, 3, 3)) == (3, 12, 2, 13)
    assert m.crop_box([(0, 4, 0, 4), (8, 9, 1, 2)], (2.0, 1.0), (10, 10), (4, 4, 0, 0)) == (0, 10, 0, 4)
    img, lm = np.ones((10, 20), np.float32), np.zeros((10, 20), np.uint8)
    lm[2:4, 5:9] = 7
    a, b, mm = m.to_square(img, lm, (2.0, 1.0))
    assert a.shape == b.shape == (20, 20) and mm == 1.0 and set(np.unique(b)) == {0, 7}
    a, b, mm = m.to_square(img, lm, (2.0, 1.0), 40)
    assert a.shape == (40, 40) and mm == 0.5 and set(np.unique(b)) == {0, 7}
    assert m.window_u8(np.array([-500.0, 400.0, 1300.0]), 400, 1800).tolist() == [0, 128, 255]


def test_boxes():
    mk = np.zeros((40, 40), bool)
    mk[5:15, 2:12] = True                                           # body
    mk[6:12, 20:30] = True                                          # arch (posterior)
    assert m.mask_box(mk, 10) == [2.0, 5.0, 28.0, 10.0] and m.mask_box(mk, 1000) is None
    assert m.body_box(mk, 10, 0.5) == [2.0, 5.0, 10.0, 10.0]                          # most anterior piece
    assert m.body_box(mk, 10, 0.5, max_col=16.0) == [2.0, 5.0, 10.0, 10.0]
    merged = mk.copy()
    merged[8:10, 12:20] = True                                      # off-midline: body and arch joined at a pedicle
    assert m.body_box(merged, 10, 0.5, max_col=16.0) is None
    split = np.zeros((40, 40), bool)
    split[5:9, 2:12], split[11:15, 2:12] = True, True               # a body split by a lytic band
    split[6:12, 20:30] = True
    assert m.body_box(split, 10, 0.5, max_col=16.0) == [2.0, 5.0, 10.0, 10.0]
    sliver = np.zeros((40, 40), bool)
    sliver[5:9, 2:5] = True                                         # tangential cut: small anterior piece
    sliver[2:20, 15:35] = True
    assert m.body_box(sliver, 10, 0.5) is None
    assert m.union_box(split, 10, 0.25) == [2.0, 5.0, 28.0, 10.0]
    tiny = split.copy()
    tiny[30:33, 30:34] = True                                       # 12 px: >= min_area but < 25% of the 60-px arch
    assert m.union_box(tiny, 10, 0.25) == [2.0, 5.0, 28.0, 10.0]
    assert m._posterior_limit((10, 40), 5, 0.5, 0.25, 5.0) == 91.0 and m._posterior_limit(None, 0, 1, 1, 5) is None


def test_vertebra_fields_and_specks():
    lm = np.zeros((40, 40), np.uint8)
    lm[2:12, 2:12] = 1
    lm[20:30, 2:12] = 2
    lm[35:37, 35:37] = 2                                            # 4-px speck
    clean = m.erase_specks(lm, 5)
    assert (clean == 2).sum() == 100 and (clean == 1).sum() == 100
    f = m.vertebra_fields(clean, {1: "T11 vertebra", 2: "T12 vertebra", 3: "L1 vertebra"}, 16)
    assert f["mask_labels"] == f["labels"] == ["T11 vertebra", "T12 vertebra"]
    assert f["mask_values"] == {"1": "T11 vertebra", "2": "T12 vertebra"} and f["box_labels"] == ["T11 vertebra", "T12 vertebra"]
    assert f["boxes"] == [[2.0, 2.0, 10.0, 10.0], [2.0, 20.0, 10.0, 10.0]] and f["size"] == [40, 40] and f["count"] is None


# ---- both modes on a synthetic volume -------------------------------------------------------------------------------
LEVEL_Z = {"L5": (30, 56), "L4": (60, 86), "L3": (90, 116), "L2": (120, 146), "L1": (150, 176)}


def _args(mode: str, **kw) -> dict:
    a = {"mode": mode, "root": "_fetch/tcia", "segment_level": SEG_LEVEL, "segment_label_attr": "SegmentLabel",
         "volume_margin_mm": 40, "ct_windows": [[400, 1800]], "workers": 1, "holdout_namespace": "spine_mets_ct_seg",
         "speck_px": 5, "box_min_area": 16}
    if mode == "vertebrae":
        a["segment_map"] = {k: k for k in SEG_LEVEL}
    else:
        a.update(labels_xlsx="_downloads/Spine-Mets-CT-SEG_Clinical.xlsx", class_columns=CLASS_COLUMNS,
                 min_long_side_px=96)
    a.update(kw)
    return a


def _entry(mode: str, **kw) -> dict:
    natives = NATIVES_V if mode == "vertebrae" else NATIVES_L
    return {"id": f"spine_mets_ct_{mode}", "source": {"download_group": "spine_mets_ct_seg"},
            "labels": [{"native": n} for n in natives], "split": {"use": ["train", "val"]},
            "adapter": "custom", "adapter_args": _args(mode, **kw)}


def _params(tmp_path: Path, mode: str, **kw) -> dict:
    e = _entry(mode, **kw)
    return m._params(Context(e, tmp_path, tmp_path / "w", e["adapter_args"]), {l["native"] for l in e["labels"]})


def _synthetic_patient(levels=("L1", "L2", "L3", "L4", "L5")) -> dict:
    """1-mm grid, z 0..199 inferior -> superior: unlabelled 'sacrum' bone below L5, vertebrae 4 mm apart."""
    lab = np.zeros((200, 60, 50), np.uint8)
    hu = np.full(lab.shape, 30, np.int16)
    hu[0:28, 8:34, 12:38] = 500                                     # sacrum: anatomy below the L5 anchor
    for lv in levels:
        z0, z1 = LEVEL_Z[lv]
        v = m.LEVEL_INDEX[lv] + 1
        lab[z0:z1, 8:34, 12:38] = v                                  # body
        lab[z0 - 3:z1 - 6, 40:56, 21:29] = v                         # arch, canal at rows 34-39
    hu[lab > 0] = 400
    return {"hu": hu, "lab": lab, "spacing": (1.0, 1.0, 1.0), "view_z": (0.0, 199.0), "z0": 0.0,
            "flips": (False, False), "crop": (0, 0, 60, 0, 50), "seg_levels": list(levels), "erased": {}}


def _run(monkeypatch, tmp_path, mode, P, cells=None, text="No lesions observed", **kw):
    monkeypatch.setattr(m, "load_patient", lambda *a, **k: P)
    job = {"patient": "10001", "ct_dir": "ct", "seg": "seg.dcm", "seg_rel": "_fetch/tcia/10001/s/00000001.dcm",
           "params": _params(tmp_path, mode, **kw), "cells": cells or {"Blastic": None, "Lytic": None, "Mixed": None},
           "text": text}
    return m.process_patient(job)


def test_vertebrae_mode_on_synthetic_spine(monkeypatch, tmp_path):
    recs, st = _run(monkeypatch, tmp_path, "vertebrae", _synthetic_patient())
    assert recs and st["patients_anchor:L5"] == 1
    planes = Counter(r["fields"]["plane"] for r in recs)
    assert planes["sagittal"] == 3 and planes["coronal"] == 1
    for r in recs:
        f = r["fields"]
        assert f["levels"] == ["L1", "L2", "L3", "L4", "L5"] and f["anchors"] == ["L5"]
        assert f["mask_labels"] == sorted(f"{lv} vertebra" for lv in f["levels"])
        lm = np.asarray(Image.open(f["mask"]))
        img = Image.open(r["image"])
        assert img.size == tuple(f["size"]) == (lm.shape[1], lm.shape[0])
        assert {int(v) for v in np.unique(lm) if v} == {int(k) for k in f["mask_values"]}
        assert len(f["boxes"]) == 5 and f["box_labels"] == sorted(f["box_labels"], key=lambda s: m.LEVEL_INDEX[s.split()[0]])
        for (x, y, w, h), lab in zip(f["boxes"], f["box_labels"]):
            v = m.LEVEL_INDEX[lab.split()[0]] + 1
            ys, xs = np.nonzero(lm[int(y):int(y + h), int(x):int(x + w)] == v)
            assert len(ys) and 0 <= x and x + w <= lm.shape[1] and y + h <= lm.shape[0]
        assert r["relpath"].startswith("_fetch/tcia/10001/s/00000001.dcm#")
    sag = next(r for r in recs if r["fields"]["plane"] == "sagittal")
    lm = np.asarray(Image.open(sag["fields"]["mask"]))
    top_row = next(i for i in range(lm.shape[0]) if lm[i].any())
    assert m.LEVELS[int(lm[top_row][lm[top_row] > 0][0]) - 1] == "L1"        # superior up
    for (x, y, w, h) in sag["fields"]["boxes"]:
        assert x + w <= 34                                          # bodies only (y 8-33; crop starts at y 0), never the arch


def test_vertebrae_mode_needs_an_anchor_and_confirmed_gaps(monkeypatch, tmp_path):
    P = _synthetic_patient()
    P["view_z"] = (20.0, 199.0)                                     # only 10 mm visible below L5: no anchor
    recs, st = _run(monkeypatch, tmp_path, "vertebrae", P)
    assert recs == [] and st["skip:patient_without_anchor_in_view"] == 1
    recs, st = _run(monkeypatch, tmp_path, "vertebrae", _synthetic_patient(("L1", "L3", "L4", "L5")))
    assert recs == [] and st["skip:level_gap_not_confirmed"] == 1
    recs, st = _run(monkeypatch, tmp_path, "vertebrae", _synthetic_patient(("L1", "L3", "L4", "L5")),
                    level_gaps_confirmed={"10001": ["L2"]})
    assert recs and {tuple(r["fields"]["levels"]) for r in recs} == {("L3", "L4", "L5")}   # never across the gap
    assert st["runs_without_anchor"] == 1                           # L1 alone: no anchor, not counted from the image


def test_lesion_mode_on_synthetic_spine(monkeypatch, tmp_path):
    P = _synthetic_patient()
    P["erased"] = {"T12": "at_scan_edge"}
    cells = {"Blastic": "L3", "Lytic": "T12", "Mixed": None}
    recs, st = _run(monkeypatch, tmp_path, "lesion_type", P, cells, "Blastic lesion: L3, Lytic lesion: T12")
    assert st["vertebra_dropped:at_scan_edge:Lytic"] == 1 and st["vertebrae:Blastic"] == 1 and st["vertebrae:Not-involved"] == 4
    by = defaultdict(list)
    for r in recs:
        by[(r["fields"]["vertebra"], r["relpath"].rsplit("_", 1)[-1] if "_ax" in r["relpath"] else "sag")].append(r)
    assert len(by[("L3", "box")]) == 3 and len(by[("L3", "crop")]) == 3 and len(by[("L3", "sag")]) == 1
    assert len(by[("L4", "box")]) == 1 and len(by[("L4", "crop")]) == 1 and len(by[("L4", "sag")]) == 1
    for r in recs:
        f = r["fields"]
        cls = "Blastic" if f["vertebra"] == "L3" else "Not-involved"
        img = Image.open(r["image"])
        assert max(img.size) >= 96 and img.size == tuple(f["size"])
        if f.get("mask"):
            assert f["labels"] == [] and f["box_labels"] == [cls] and f["mask_values"] == {"1": cls}
            lm = np.asarray(Image.open(f["mask"]))
            x, y, w, h = f["boxes"][0]
            assert (lm == 1).any() and x >= 0 and y >= 0 and x + w <= lm.shape[1] and y + h <= lm.shape[0]
        else:
            assert f["labels"] == [cls] and not f.get("boxes")
    recs, st = _run(monkeypatch, tmp_path, "lesion_type", _synthetic_patient(), {"Lytic": "L3 x"}, "Lytic lesion: L3")
    assert recs == [] and st["skip:lesion_table_unparsed_class_cell"] == 1


def test_lesion_axial_picks_cut_the_body_not_the_hanging_arch(monkeypatch, tmp_path):
    """A thoracic-like vertebra whose wide arch (laminae, transverse and spinous processes; >= 50% of the largest
    cross-section on its own) hangs 30 slices below the body: fractions of the whole vertebra's extent would pick
    arch-only slices (z 45 and 54), fractions of the body's extent pick body slices only."""
    lab = np.zeros((120, 60, 50), np.uint8)
    v = m.LEVEL_INDEX["T6"] + 1
    lab[60:80, 8:34, 12:38] = v                                      # body z 60..79
    lab[30:75, 40:58, 4:46] = v                                      # arch z 30..74, 756 px per slice (body 676)
    hu = np.where(lab > 0, 400, 30).astype(np.int16)
    P = {"hu": hu, "lab": lab, "spacing": (1.0, 1.0, 1.0), "view_z": (0.0, 119.0), "z0": 0.0, "flips": (False, False),
         "crop": (0, 0, 60, 0, 50), "seg_levels": ["T6"], "erased": {}}
    assert m.axial_picks(m.level_profiles(lab)[v - 1]["axial"], [0.3, 0.5, 0.7], 0.6, 0.5) == [45, 54, 64]
    recs, st = _run(monkeypatch, tmp_path, "lesion_type", P, {"Blastic": "T6", "Lytic": None, "Mixed": None},
                    "Blastic lesion: T6")
    ax = sorted({r["fields"]["plane_index"] for r in recs if r["fields"]["plane"] == "axial"})
    assert ax == [66, 69, 73] and st["records:axial_grounded:Blastic"] == 3 and st["records:axial_crop:Blastic"] == 3


def test_params_validate_the_configuration(tmp_path):
    p = _params(tmp_path, "vertebrae")
    assert p["level_native"]["L5"] == "L5 vertebra" and p["out_dir"].endswith("_derived/vertebrae")
    with pytest.raises(AdapterError, match="segment_map"):
        _params(tmp_path, "vertebrae", segment_map={"T1 vertebra": "T1 vertebra"})
    with pytest.raises(AdapterError, match="segment_level"):
        _params(tmp_path, "vertebrae", segment_level={"T1 vertebra": "C7"})
    with pytest.raises(AdapterError, match="class_columns"):
        _params(tmp_path, "lesion_type", class_columns={"Blastic": "Blastic"})
    with pytest.raises(AdapterError, match="volume_margin_mm"):
        _params(tmp_path, "vertebrae", volume_margin_mm=10)
    with pytest.raises(AdapterError, match="level_gaps_confirmed"):
        _params(tmp_path, "vertebrae", level_gaps_confirmed={"10001": ["S1"]})
    e = _entry("vertebrae")
    e["adapter_args"]["mode"] = "levels"
    with pytest.raises(AdapterError, match="mode"):
        list(m.iter_records(Context(e, tmp_path, tmp_path / "w", e["adapter_args"])))


# ---- synthetic DICOM patient end to end ---------------------------------------------------------------------------
R, C, PX, DZ, NZ = 30, 26, 2.0, 2.0, 60          # rows (y) != columns (x): catches swaps; 2-mm voxels
X0, Y0 = -26.0, -30.0
EYE, FLIP = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0, -1.0, 0.0]
SEG_Z = {"L3": (34, 45), "L4": (21, 32), "L5": (8, 19)}          # slices; 0-6 'sacrum', 54-56 soft tissue, 57-59 blanked


def _save(ds, path: Path, sop_class: str, sop_uid: str) -> None:
    from pydicom.dataset import FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID = sop_class, sop_uid
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.file_meta = meta
    ds.SOPClassUID, ds.SOPInstanceUID = sop_class, sop_uid
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.save_as(path, enforce_file_format=True)


def _masks() -> dict[str, np.ndarray]:
    v = {}
    for lv, (z0, z1) in SEG_Z.items():
        mk = np.zeros((NZ, R, C), bool)
        mk[z0:z1 + 1, 4:14, 5:21] = True                             # body (rows anterior)
        mk[z0 - 1:z1, 17:27, 10:16] = True                           # arch
        mk[z0 + 1:z0 + 5, 14:17, 10:12] = mk[z0 + 1:z0 + 5, 14:17, 14:16] = True   # pedicles: one connected vertebra
        v[f"{lv} vertebra"] = mk
    v["L3 vertebra"][2:4, 6:9, 8:11] = True                          # stray 'L3' piece inside the sacrum: dropped
    return v


def _dicom_patient(root: Path, pid: str = "10001") -> None:
    from pydicom.dataset import Dataset
    from pydicom.pixels import pack_bits
    from pydicom.uid import CTImageStorage, SegmentationStorage
    masks = _masks()
    hu = np.full((NZ, R, C), 20.0)
    hu[0:7, 4:14, 5:21] = 450                                       # sacrum
    for mk in masks.values():
        hu[mk] = 400
    hu[57:] = -1000                                                 # blanked top slices (de-identification)
    ct_series, seg_series = f"1.2.826.0.1.3680043.88.{pid}.1", f"1.2.826.0.1.3680043.88.{pid}.2"
    cdir = root / pid / ct_series
    sops, n = {}, 0
    for k in list(range(NZ)) + [10, 11]:                            # slices 10 and 11 stored twice (13653 layout)
        n += 1
        ds = Dataset()
        ds.Modality, ds.PatientID, ds.SeriesInstanceUID, ds.InstanceNumber = "CT", pid, ct_series, n
        ds.ImagePositionPatient, ds.ImageOrientationPatient = [X0, Y0, -100.0 + DZ * k], EYE
        ds.PixelSpacing, ds.Rows, ds.Columns = [PX, PX], R, C
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
        ds.RescaleSlope, ds.RescaleIntercept = 1, -1024
        ds.PixelData = (hu[k] + 1024).astype(np.uint16).tobytes()
        sop = f"{ct_series}.{n}"
        _save(ds, cdir / f"{n:08d}.dcm", CTImageStorage, sop)
        sops.setdefault(k, sop)                                     # the first copy (lowest InstanceNumber) is cited
    (cdir / ".done").write_text(json.dumps({"PatientID": pid, "Modality": "CT", "ImageCount": n}))
    seg = Dataset()
    seg.Modality, seg.PatientID, seg.SeriesInstanceUID, seg.SegmentationType = "SEG", pid, seg_series, "BINARY"
    seg.Rows, seg.Columns, seg.SamplesPerPixel, seg.PhotometricInterpretation = R, C, 1, "MONOCHROME2"
    seg.BitsAllocated, seg.BitsStored, seg.HighBit, seg.PixelRepresentation = 1, 1, 0, 0
    names = sorted(masks, key=lambda s: m.LEVEL_INDEX[s.split()[0]])
    items = []
    for i, name in enumerate(names, 1):
        s, code = Dataset(), Dataset()
        code.CodeValue, code.CodingSchemeDesignator, code.CodeMeaning = str(i), "SCT", name
        s.SegmentNumber, s.SegmentLabel, s.SegmentedPropertyTypeCodeSequence = i, name, [code]
        items.append(s)
    seg.SegmentSequence = items
    shared, po, pm = Dataset(), Dataset(), Dataset()
    po.ImageOrientationPatient = FLIP                               # every Spine-Mets SEG: frame rows run anterior
    pm.PixelSpacing, pm.SliceThickness = [PX, PX], DZ
    shared.PlaneOrientationSequence, shared.PixelMeasuresSequence = [po], [pm]
    seg.SharedFunctionalGroupsSequence = [shared]
    frames, pixels = [], []
    for i, name in enumerate(names, 1):
        for k in range(NZ):
            if not masks[name][k].any():
                continue
            fr, pp, si, der, src = Dataset(), Dataset(), Dataset(), Dataset(), Dataset()
            pp.ImagePositionPatient = [X0, Y0 + (R - 1) * PX, -100.0 + DZ * k]   # the slice's last row
            si.ReferencedSegmentNumber = i
            src.ReferencedSOPInstanceUID = sops[k]
            der.SourceImageSequence = [src]
            fr.PlanePositionSequence, fr.SegmentIdentificationSequence, fr.DerivationImageSequence = [pp], [si], [der]
            frames.append(fr)
            pixels.append(masks[name][k][::-1])                     # stored rows run anterior
    seg.PerFrameFunctionalGroupsSequence, seg.NumberOfFrames = frames, len(frames)
    seg.PixelData = pack_bits(np.stack(pixels).astype(np.uint8))
    sdir = root / pid / seg_series
    _save(seg, sdir / "00000001.dcm", SegmentationStorage, f"{seg_series}.1")
    (sdir / ".done").write_text(json.dumps({"PatientID": pid, "Modality": "SEG", "ImageCount": 1}))


def test_load_patient_maps_flipped_seg_frames_and_cleans(tmp_path):
    _dicom_patient(tmp_path)
    st = Counter()
    ct, seg = m.patient_series(tmp_path / "10001", st)
    p = _params(tmp_path, "vertebrae")
    P = m.load_patient(ct, seg, p, st, "10001")
    assert st["ct_duplicate_position_slices"] == 2 and st["fragments_dropped"] == 1 and st["blanked_slices"] == 3
    assert st["seg_frames_mapped:rows_flipped_columns_kept"] > 0 and not any(k.startswith("skip:") for k in st)
    lab, hu = P["lab"], P["hu"]
    assert lab.shape[0] == NZ - 3 and P["view_z"] == (-100.0, -100.0 + DZ * (NZ - 4))
    assert P["seg_levels"] == ["L3", "L4", "L5"] and P["erased"] == {}
    k0, r0, r1, c0, c1 = P["crop"]
    assert k0 == 0 and P["flips"] == (False, False)
    for lv, (z0, z1) in SEG_Z.items():                               # every label on bone, at its own slices and rows
        zz, yy, xx = np.nonzero(lab == m.LEVEL_INDEX[lv] + 1)
        assert zz.min() == z0 - 1 and zz.max() == z1
        assert yy.min() + r0 == 4 and yy.max() + r0 == 26             # body rows 4-13 anterior, arch 17-26 posterior
        assert xx.min() + c0 == 5 and xx.max() + c0 == 20
        assert (hu[lab == m.LEVEL_INDEX[lv] + 1] == 400).all()
    assert not lab[2:4].any()                                       # the stray 'L3' piece in the sacrum is gone


def test_iter_records_end_to_end_both_modes(tmp_path):
    raw = tmp_path / "raw"
    _dicom_patient(raw / "_fetch" / "tcia")
    (raw / "_downloads").mkdir(parents=True)
    _table(raw / "_downloads" / "Spine-Mets-CT-SEG_Clinical.xlsx",
           [["10001", 60, "M", "Blastic lesion: L4", "L4", None, None, None],
            ["10002", 61, "F", "No lesions observed", None, None, None, None]])
    out = {}
    for mode in ("vertebrae", "lesion_type"):
        e = _entry(mode, anchor_view_mm=10, anchor_margin_mm=10, margin_mm=10, min_part_levels=3)
        st = Counter()
        out[mode] = list(iter_dataset(e, raw, tmp_path / "w", st, source="raw"))
        assert out[mode] and st["invalid_records"] == 0, st
        assert {r["group"] for r in out[mode]} == {"10001"} and {r["official_split"] for r in out[mode]} == {"train"}
        if mode == "lesion_type":
            assert st["lesion_table_patients_without_images"] == 1
            assert {(r["box_labels"] or r["labels"])[0] for r in out[mode]} == {"Blastic", "Not-involved"}
            assert Counter(r["vertebra"] for r in out[mode] if (r["box_labels"] or r["labels"]) == ["Blastic"]) == {"L4": 7}
        else:
            assert st["patients_anchor:L5"] == 1 and all(r["levels"] == ["L3", "L4", "L5"] for r in out[mode])
    splits = {r["split"] for recs in out.values() for r in recs}
    assert len(splits) == 1                                         # one patient: one side of the holdout in both entries
