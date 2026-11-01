import os
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, check_record
from data_engine.adapters.custom import firat_lumbar_axial_mri as m

ROOT = "Medical_Lumbar_Spine_3D_Axial_MRI_Dataset V0.1"
REGIONS = {"CCS": "Central Canal Stenosis", "LLS": "Left Lateral Recess Stenosis", "RLS": "Right Lateral Recess Stenosis",
           "LFS": "Left Foraminal Stenosis", "RFS": "Right Foraminal Stenosis"}
GRADES = {"normal": "Normal", "stenosis": "Stenosis", "severe_stenosis": "Severe Stenosis"}
ORDER = ["RFS", "RLS", "CCS", "LLS", "LFS"]
LEVELS = ["L1-L2", "L2-L3", "L3-L4", "L4-L5", "L5-S1"]
MASK_VALUES = {"50": "Posterior Elements", "100": "Central Canal", "150": "Area of Anterior-Posterior",
               "200": "Intervertebral Disc"}
ANATOMY = sorted(MASK_VALUES.values())
# abutting strips as in the release: image left -> right RFS, RLS, CCS, LLS, LFS (patient right on the image left)
STRIP = {"RFS": (20, 22, 25, 38), "RLS": (25, 20, 30, 40), "CCS": (30, 20, 35, 44), "LLS": (35, 20, 40, 40),
         "LFS": (40, 22, 45, 38)}


# ---- synthetic release -----------------------------------------------------------------------------------------------
def voc(filename: str, size: tuple[int, int], objects: list[tuple[str, tuple, str, str]]) -> str:
    """A LabelImg-style Pascal VOC file as in the release; objects: (name, (xmin, ymin, xmax, ymax), ap text, level)."""
    objs = "".join(
        f"<object><ap_diameter>{ap}</ap_diameter><name>{name}</name><pose>Unspecified</pose><truncated>0</truncated>"
        f"<difficult>0</difficult><bndbox><xmin>{b[0]}</xmin><ymin>{b[1]}</ymin><xmax>{b[2]}</xmax><ymax>{b[3]}</ymax>"
        f"</bndbox><level>{level}</level></object>" for name, b, ap, level in objects)
    return (f"<?xml version='1.0' encoding='utf-8'?><annotation><folder>Axial</folder><filename>{filename}</filename>"
            f"<path>.\\{filename}</path><source><database>Unknown</database></source><size><width>{size[0]}</width>"
            f"<height>{size[1]}</height><depth>1</depth></size><segmented>0</segmented>{objs}</annotation>")


def objs(level: str, grades: dict[str, tuple[str, str]], boxes: dict | None = None) -> list:
    """Objects of one slice from {region: (grade code, ap text)}."""
    boxes = boxes or STRIP
    return [(f"{r}_{g}", boxes[r], ap, level) for r, (g, ap) in grades.items()]


ALL_NORMAL = {"CCS": ("normal", "13.0mm"), "LLS": ("normal", "6.1mm"), "RLS": ("normal", "6.2mm"),
              "LFS": ("normal", "5.0mm"), "RFS": ("normal", "4.9mm")}
SLICES = {   # graded slices: (patient, slice number) -> (level, objects, png mode)
    ("0001", "000003"): ("L5-S1", {"CCS": ("normal", "14.2mm"), "LLS": ("stenosis", "4.1mm"), "RLS": ("normal", "7.3mm"),
                                   "LFS": ("severe_stenosis", "1.2mm"), "RFS": ("normal", "5.0mm")}, "L"),
    ("0001", "000008"): ("L4-L5", ALL_NORMAL, "L"),
    ("0002", "000004"): ("L3-L4", {"CCS": ("severe_stenosis", "0.0mm"), "LLS": ("normal", "5.5mm"),
                                   "RLS": ("stenosis", "3.5mm"), "LFS": ("severe_stenosis", "0.0mm"),
                                   "RFS": ("stenosis", "2.5mm")}, "L"),
    ("0003", "000010"): ("L2-L3", {"CCS": ("stenosis", "11.0mm"), "LLS": ("normal", "6.0mm"), "RLS": ("normal", "6.0mm"),
                                   "LFS": ("normal", "4.5mm")}, "RGB"),          # no RFS object, RGB PNG (both occur)
}
SIZE = (64, 64)


def label_map(areas: dict[int, int], size=SIZE) -> np.ndarray:
    """A label map with `areas` pixels of each value, each class in its own rows."""
    lm = np.zeros((size[1], size[0]), np.uint8)
    flat = lm.reshape(-1)
    pos = 0
    for v, n in areas.items():
        flat[pos:pos + n] = v
        pos += size[0] * ((n + size[0] - 1) // size[0])
    return lm


MAPS = {   # Segmentation pairs: (patient, slice number) -> {value: area}
    ("0001", "000002"): {50: 100, 100: 40, 150: 60, 200: 200},
    ("0002", "000005"): {50: 90, 100: 10, 200: 150},          # Central Canal below min_region_area, AAP absent
    ("0003", "000001"): {},                                   # background only: no record
}


def png(path: Path, size=SIZE, mode: str = "L", shade: int = 90) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new(mode, size, shade if mode == "L" else (shade,) * 3).save(path)


def make_tree(raw: Path, slices=None, maps=None, patients=("0001", "0002", "0003")) -> Path:
    base = raw / ROOT
    for pid in patients:
        d = base / "DICOM" / pid
        d.mkdir(parents=True, exist_ok=True)
        (d / "IM000000.dcm").write_bytes(b"not a dicom: never opened")
        loc = base / m.ANNOTATIONS_DIR / pid
        for k in range(3):                                                   # ungraded slices: PNG only
            png(loc / f"IM00009{k}.png")
        (base / m.SEGMENTATION_DIR / pid).mkdir(parents=True, exist_ok=True)
    for (pid, n), (level, grades, mode) in (SLICES if slices is None else slices).items():
        loc = base / m.ANNOTATIONS_DIR / pid
        png(loc / f"IM{n}.png", mode=mode)
        (loc / f"IM{n}.xml").write_text(voc(f"IM{n}.png", SIZE, objs(level, grades)))
    for (pid, n), areas in (MAPS if maps is None else maps).items():
        seg = base / m.SEGMENTATION_DIR / pid
        png(seg / f"IM{n}.png", shade=70)
        Image.fromarray(label_map(areas)).save(seg / f"IM{n}_M.png")
    return raw


def entry(mode: str, **args) -> dict:
    natives = {"grade": list(GRADES.values()), "region": list(REGIONS.values()), "anatomy": ANATOMY}[mode]
    a = {"mode": mode, "root": ROOT, "patient_range": [1, 3], "group_from": r"re:/(?P<g>\d{4})/IM\d{6}\."}
    if mode == "anatomy":
        a.update(expected_masks=len(MAPS), mask_values=MASK_VALUES, min_region_area=32)
    else:
        a.update(expected_annotations=len(SLICES), region_values=REGIONS, grade_values=GRADES, lr_order=ORDER,
                 levels=LEVELS, drop_ap_zero=True)
        if mode == "region":
            a["keep_grades"] = ["Stenosis", "Severe Stenosis"]
    a.update(args)
    return {"id": f"firat_{mode}", "role": "msv_ood", "source": {"download_group": "firat_lumbar_axial_mri"},
            "split": {"use": ["train", "val"]}, "labels": [{"native": n} for n in natives], "adapter": "custom",
            "adapter_args": a}


def run(raw: Path, e: dict) -> tuple[list[dict], Counter]:
    ctx = Context(e, raw, raw.parent / "work", e["adapter_args"])
    recs = list(m.iter_records(ctx))
    natives = {lab["native"] for lab in e["labels"]}
    assert all(check_record(r, natives) == [] for r in recs)
    return recs, ctx.stats


@pytest.fixture
def raw(tmp_path):
    return make_tree(tmp_path / "firat_lumbar_axial_mri")


# ---- pure helpers ------------------------------------------------------------------------------------------------------
def test_patient_ids():
    assert m.patient_ids([1, 3]) == ["0001", "0002", "0003"]
    assert m.patient_ids([1, 500])[-1] == "0500" and len(m.patient_ids([1, 500])) == 500
    for bad in (None, [3, 1], [0, 5], [1], [1, 2, 3], ["1", "3"], [1, 10000]):
        with pytest.raises(AdapterError, match="patient_range"):
            m.patient_ids(bad)


def test_label_maps_check_the_entry():
    a = entry("region")["adapter_args"]
    regions, grades, order, keep = m.label_maps(a, "region", set(REGIONS.values()))
    assert (regions, grades, order, keep) == (REGIONS, GRADES, ORDER, {"Stenosis", "Severe Stenosis"})
    assert m.label_maps(a, "grade", set(GRADES.values()))[3] == set()
    with pytest.raises(AdapterError, match="natives"):
        m.label_maps(a, "grade", set(REGIONS.values()))
    with pytest.raises(AdapterError, match="natives"):
        m.label_maps(a, "region", set(REGIONS.values()) - {"Central Canal Stenosis"})
    with pytest.raises(AdapterError, match="lr_order"):
        m.label_maps({**a, "lr_order": ORDER[:4]}, "region", set(REGIONS.values()))
    with pytest.raises(AdapterError, match="keep_grades"):
        m.label_maps({**a, "keep_grades": ["Moderate"]}, "region", set(REGIONS.values()))
    with pytest.raises(AdapterError, match="keep_grades"):
        m.label_maps({**a, "keep_grades": []}, "region", set(REGIONS.values()))
    with pytest.raises(AdapterError, match="two codes"):
        m.label_maps({**a, "grade_values": {**GRADES, "severe": "Severe Stenosis"}}, "grade", set(GRADES.values()))
    with pytest.raises(AdapterError, match="every code"):
        m.label_maps({**a, "grade_values": {**GRADES, "moderate": None}}, "grade", set(GRADES.values()))


def test_mask_value_map():
    assert m.mask_value_map({"mask_values": MASK_VALUES}, set(ANATOMY)) == \
        {50: "Posterior Elements", 100: "Central Canal", 150: "Area of Anterior-Posterior", 200: "Intervertebral Disc"}
    with pytest.raises(AdapterError, match="each native"):
        m.mask_value_map({"mask_values": {"50": "Posterior Elements"}}, set(ANATOMY))
    with pytest.raises(AdapterError, match="8-bit foreground"):
        m.mask_value_map({"mask_values": {**MASK_VALUES, "0": "background"}}, set(ANATOMY) | {"background"})
    with pytest.raises(AdapterError, match="8-bit foreground"):
        m.mask_value_map({"mask_values": {**MASK_VALUES, "300": "x"}}, set(ANATOMY) | {"x"})


def test_parse_object_name_is_strict():
    assert m.parse_object_name("LFS_severe_stenosis", REGIONS, GRADES) == ("LFS", "severe_stenosis")
    assert m.parse_object_name("CCS_normal", REGIONS, GRADES) == ("CCS", "normal")
    for bad in ("LFS0", "LFS_moderate", "XYZ_normal", "lfs_normal", "LFS-normal", "LFS_Normal", "", "LFS_normal_"):
        with pytest.raises(AdapterError, match="object name"):
            m.parse_object_name(bad, REGIONS, GRADES)


def test_parse_ap():
    assert m.parse_ap("17.18mm") == 17.18 and m.parse_ap(" 3mm ") == 3.0 and m.parse_ap("0.0mm") == 0.0
    assert m.parse_ap("4.5 mm") == 4.5
    for bad in (None, "", "abc", "-1.0mm", "12.5", "mm"):
        assert m.parse_ap(bad) is None


def test_read_annotation(tmp_path):
    p = tmp_path / "IM000003.xml"
    p.write_text(voc("IM000003.png", (64, 48), objs("L5-S1", {"CCS": ("normal", "14.2mm"), "LFS": ("stenosis", "x")})))
    ann = m.read_annotation(p, REGIONS, GRADES)
    assert (ann.filename, ann.width, ann.height) == ("IM000003.png", 64, 48)
    assert [(o.name, o.region, o.grade, o.corners, o.level, o.ap_mm) for o in ann.objects] == [
        ("CCS_normal", "CCS", "normal", (30.0, 20.0, 35.0, 44.0), "L5-S1", 14.2),
        ("LFS_stenosis", "LFS", "stenosis", (40.0, 22.0, 45.0, 38.0), "L5-S1", None)]
    p.write_text("<root><object/></root>")
    with pytest.raises(AdapterError, match="Pascal VOC"):
        m.read_annotation(p, REGIONS, GRADES)
    p.write_text("<annotation><object><name>CCS_normal</name></object></annotation>")
    with pytest.raises(AdapterError, match="bndbox"):
        m.read_annotation(p, REGIONS, GRADES)
    p.write_text(voc("IM000003.png", (64, 48), objs("L5-S1", {"CCS": ("moderate", "14.2mm")})))
    with pytest.raises(AdapterError, match="object name"):
        m.read_annotation(p, REGIONS, GRADES)


def _ann(objects, size=SIZE, filename="IM000003.png"):
    return m.Annotation(filename, size[0], size[1],
                        [m.Obj(n, n.split("_", 1)[0], n.split("_", 1)[1], tuple(float(v) for v in b), lv, m.parse_ap(ap))
                         for n, b, ap, lv in objects])


def _fields(ann, mode="grade", drop=False, stats=None):
    keep = {"Stenosis", "Severe Stenosis"} if mode == "region" else set()
    stats = Counter() if stats is None else stats
    return m.slice_fields(ann, SIZE[0], SIZE[1], mode, REGIONS, GRADES, ORDER, keep, set(LEVELS), stats, drop), stats


def test_lr_order_ok():
    ann = _ann(objs("L5-S1", ALL_NORMAL))
    assert m.lr_order_ok(ann.objects, ORDER)
    assert m.lr_order_ok(ann.objects[:2], ORDER)                               # any subset keeps the order
    swapped = dict(STRIP, LLS=STRIP["RLS"], RLS=STRIP["LLS"])                  # left recess on the image left
    assert not m.lr_order_ok(_ann(objs("L5-S1", ALL_NORMAL, swapped)).objects, ORDER)


def test_slice_fields_grade_and_region():
    grades = SLICES[("0001", "000003")][1]
    f, st = _fields(_ann(objs("L5-S1", grades)))
    assert f["box_labels"] == ["Normal", "Stenosis", "Normal", "Severe Stenosis", "Normal"]
    assert f["box_codes"] == ["CCS_normal", "LLS_stenosis", "RLS_normal", "LFS_severe_stenosis", "RFS_normal"]
    assert f["boxes"][0] == [30.0, 20.0, 5.0, 24.0] and f["ap_diameter_mm"] == [14.2, 4.1, 7.3, 1.2, 5.0]
    assert (f["level"], f["labels"], f["detection_ok"], f["count"]) == ("L5-S1", [], False, None)
    assert st["objects:CCS_normal"] == 1
    f, st = _fields(_ann(objs("L5-S1", grades)), "region")
    assert f["box_labels"] == ["Left Lateral Recess Stenosis", "Left Foraminal Stenosis"]
    assert f["box_codes"] == ["LLS_stenosis", "LFS_severe_stenosis"] and f["detection_ok"] is True
    assert f["boxes"] == [[35.0, 20.0, 5.0, 20.0], [40.0, 22.0, 5.0, 16.0]]
    assert st["not_kept:CCS_normal"] == 1 and st["not_kept:RFS_normal"] == 1
    f, st = _fields(_ann(objs("L4-L5", ALL_NORMAL)), "region")
    assert f is None and st["skip:no_stenotic_box"] == 1


def test_slice_fields_drop_ap_zero():
    grades = SLICES[("0002", "000004")][1]
    kept, st = _fields(_ann(objs("L3-L4", grades)), "grade", drop=False)
    assert len(kept["boxes"]) == 5 and kept["ap_diameter_mm"][0] == 0.0 and not any(k.startswith("drop:") for k in st)
    f, st = _fields(_ann(objs("L3-L4", grades)), "grade", drop=True)
    assert f["box_codes"] == ["LLS_normal", "RLS_stenosis", "RFS_stenosis"] and 0.0 not in f["ap_diameter_mm"]
    assert st["drop:ap_zero:CCS_severe_stenosis"] == 1 and st["drop:ap_zero:LFS_severe_stenosis"] == 1
    f, _ = _fields(_ann(objs("L3-L4", grades)), "region", drop=True)
    assert f["box_labels"] == ["Right Lateral Recess Stenosis", "Right Foraminal Stenosis"]
    zero = {r: ("severe_stenosis", "0.0mm") for r in ORDER}
    f, st = _fields(_ann(objs("L3-L4", zero)), "grade", drop=True)
    assert f is None and st["skip:no_box"] == 1 and sum(v for k, v in st.items() if k.startswith("drop:ap_zero")) == 5
    f, _ = _fields(_ann(objs("L3-L4", {"CCS": ("severe_stenosis", "unreadable")})), "grade", drop=True)
    assert f["ap_diameter_mm"] == [None]                                       # unparseable is not zero: kept


def test_slice_fields_skips():
    for objects, why in (
            ([], "skip:no_objects"),
            (objs("L5-S1", ALL_NORMAL)[:4] + objs("L4-L5", ALL_NORMAL)[4:], "skip:level"),
            (objs("S1-S2", ALL_NORMAL), "skip:level"),
            (objs("L5-S1", ALL_NORMAL) + [("CCS_stenosis", STRIP["CCS"], "11.0mm", "L5-S1")], "skip:duplicate_region"),
            (objs("L5-S1", ALL_NORMAL, dict(STRIP, LFS=STRIP["RFS"], RFS=STRIP["LFS"])), "skip:lr_order")):
        for mode in ("grade", "region"):
            f, st = _fields(_ann(objects), mode)
            assert f is None and st[why] == 1, (why, mode)


def test_slice_fields_clips_and_drops_degenerate_boxes():
    boxes = dict(STRIP, LFS=(40, 22, 70, 38), RFS=(20, 22, 20, 38))           # LFS past the 64-px edge, RFS 0 px wide
    f, st = _fields(_ann(objs("L5-S1", ALL_NORMAL, boxes)))
    assert f["box_codes"] == ["CCS_normal", "LLS_normal", "RLS_normal", "LFS_normal"]
    assert f["boxes"][-1] == [40.0, 22.0, 24.0, 16.0]
    assert st["box_clipped"] == 1 and st["box_skip:degenerate:RFS_normal"] == 1


def test_mask_fields():
    values = {50: "Posterior Elements", 100: "Central Canal", 150: "Area of Anterior-Posterior", 200: "Intervertebral Disc"}
    st = Counter()
    f = m.mask_fields(label_map({50: 100, 100: 40, 150: 31, 200: 200}), values, 32, st, "x")
    assert f["mask_values"] == {"50": "Posterior Elements", "100": "Central Canal", "200": "Intervertebral Disc"}
    assert f["mask_labels"] == ["Central Canal", "Intervertebral Disc", "Posterior Elements"]
    assert f["class_area_px"] == {"Posterior Elements": 100, "Central Canal": 40, "Intervertebral Disc": 200}
    assert st["drop_class:small:Area of Anterior-Posterior"] == 1 and (f["labels"], f["count"]) == ([], None)
    assert m.mask_fields(label_map({}), values, 32, st, "x") is None and st["skip:no_class_left"] == 1
    assert st["absent:Central Canal"] == 1
    with pytest.raises(AdapterError, match="outside"):
        m.mask_fields(label_map({50: 100, 77: 5}), values, 32, st, "x")


# ---- iter_records on a synthetic release -------------------------------------------------------------------------------
def test_grade_mode(raw):
    recs, st = run(raw, entry("grade"))
    by = {r["relpath"].split("/", 2)[2]: r for r in recs}
    assert sorted(by) == ["0001/IM000003.png", "0001/IM000008.png", "0002/IM000004.png", "0003/IM000010.png"]
    r = by["0001/IM000003.png"]
    assert r["relpath"] == f"{ROOT}/{m.ANNOTATIONS_DIR}/0001/IM000003.png"
    assert Path(r["image"]) == raw / ROOT / m.ANNOTATIONS_DIR / "0001" / "IM000003.png"
    assert r["box_labels"] == ["Normal", "Stenosis", "Normal", "Severe Stenosis", "Normal"]
    assert (r["group"], r["patient"], r["slice"], r["level"], r["size"]) == ("0001", "0001", "IM000003", "L5-S1", [64, 64])
    assert r["official_split"] == "train" and r["dataset_id"] == "firat_grade" and r["detection_ok"] is False
    assert by["0002/IM000004.png"]["box_codes"] == ["LLS_normal", "RLS_stenosis", "RFS_stenosis"]   # 0.0 mm dropped
    assert len(by["0003/IM000010.png"]["boxes"]) == 4                         # RGB PNG, four objects
    assert st["boxes:grade"] == 5 + 5 + 3 + 4 and st["drop:ap_zero:CCS_severe_stenosis"] == 1
    assert all(len(r["boxes"]) == len(r["box_codes"]) == len(r["ap_diameter_mm"]) for r in recs)
    for g in ("0001", "0002", "0003"):                                         # one side per patient
        assert len({r["split"] for r in recs if r["group"] == g}) == 1
    kept, st = run(raw, entry("grade", drop_ap_zero=False))
    assert sum(len(r["boxes"]) for r in kept) == 19 and not any(k.startswith("drop:") for k in st)


def test_region_mode(raw):
    recs, st = run(raw, entry("region"))
    by = {r["relpath"].split("/", 2)[2]: r for r in recs}
    assert sorted(by) == ["0001/IM000003.png", "0002/IM000004.png", "0003/IM000010.png"]
    assert by["0001/IM000003.png"]["box_labels"] == ["Left Lateral Recess Stenosis", "Left Foraminal Stenosis"]
    assert by["0002/IM000004.png"]["box_labels"] == ["Right Lateral Recess Stenosis", "Right Foraminal Stenosis"]
    assert by["0003/IM000010.png"]["box_labels"] == ["Central Canal Stenosis"]
    assert all(r["detection_ok"] is True for r in recs) and st["skip:no_stenotic_box"] == 1
    assert st["boxes:region"] == 5
    kept, _ = run(raw, entry("region", drop_ap_zero=False))
    assert {r["relpath"].split("/", 2)[2]: r["box_labels"] for r in kept}["0002/IM000004.png"] == \
        ["Central Canal Stenosis", "Right Lateral Recess Stenosis", "Left Foraminal Stenosis", "Right Foraminal Stenosis"]
    grade, _ = run(raw, entry("grade"))
    g = {r["relpath"]: r for r in grade}
    for r in recs:                                                             # same slices, groups, sides, boxes
        assert (r["group"], r["split"]) == (g[r["relpath"]]["group"], g[r["relpath"]]["split"])
        assert all(b in g[r["relpath"]]["boxes"] for b in r["boxes"])


def test_anatomy_mode(raw):
    recs, st = run(raw, entry("anatomy"))
    by = {r["relpath"].split("/", 2)[2]: r for r in recs}
    assert sorted(by) == ["0001/IM000002.png", "0002/IM000005.png"]
    r = by["0001/IM000002.png"]
    assert r["relpath"] == f"{ROOT}/{m.SEGMENTATION_DIR}/0001/IM000002.png"
    assert Path(r["mask"]) == raw / ROOT / m.SEGMENTATION_DIR / "0001" / "IM000002_M.png"
    assert r["mask_labels"] == ANATOMY and r["mask_values"] == MASK_VALUES
    assert (r["boxes"], r["labels"], r["group"], r["official_split"], r["size"]) == ([], [], "0001", "train", [64, 64])
    assert by["0002/IM000005.png"]["mask_labels"] == ["Intervertebral Disc", "Posterior Elements"]
    assert st["drop_class:small:Central Canal"] == 1 and st["absent:Area of Anterior-Posterior"] == 2
    assert st["skip:no_class_left"] == 1
    lm = np.asarray(Image.open(r["mask"]))
    assert sorted(np.unique(lm).tolist()) == [0, 50, 100, 150, 200]           # the label map is used unchanged


def test_anatomy_mode_guards(tmp_path):
    raw = make_tree(tmp_path / "a")
    seg = raw / ROOT / m.SEGMENTATION_DIR
    png(seg / "0003" / "IM000007.png")                                         # image without label map
    Image.fromarray(label_map({50: 100}, (32, 32))).save(seg / "0003" / "IM000009_M.png")
    png(seg / "0003" / "IM000009.png")                                         # map and image sizes differ
    recs, st = run(raw, entry("anatomy", expected_masks=4))
    assert len(recs) == 2 and st["skip:image_without_mask"] == 1 and st["skip:size_mismatch"] == 1
    Image.fromarray(label_map({50: 100, 99: 3})).save(seg / "0002" / "IM000005_M.png")
    with pytest.raises(AdapterError, match="outside"):
        run(raw, entry("anatomy", expected_masks=4))
    Image.fromarray(np.stack([label_map({50: 100})] * 3, -1)).save(seg / "0002" / "IM000005_M.png")
    with pytest.raises(AdapterError, match="mode RGB"):
        run(raw, entry("anatomy", expected_masks=4))


def test_counts_are_checked_before_any_file_is_opened(raw):
    loc, seg = raw / ROOT / m.ANNOTATIONS_DIR, raw / ROOT / m.SEGMENTATION_DIR
    (loc / "0001" / "IM000003.xml").write_text("<not xml")
    (seg / "0001" / "IM000002_M.png").write_bytes(b"not a png")
    with pytest.raises(AdapterError, match="found 4 annotation XMLs, adapter_args expects 5"):
        run(raw, entry("grade", expected_annotations=5))
    with pytest.raises(AdapterError, match="found 3 label maps, adapter_args expects 2"):
        run(raw, entry("anatomy", expected_masks=2))


def test_folders_outside_the_patient_range(raw):
    loc = raw / ROOT / m.ANNOTATIONS_DIR
    (loc / "0004").mkdir()
    (loc / "0004" / "IM000001.xml").write_text("<never opened")
    (loc / "0004" / "IM000001.png").write_bytes(b"")
    (loc / "notes.txt").write_text("stray file")
    (loc / "0001" / "IM000001.json").write_text("{}")
    recs, st = run(raw, entry("grade"))
    assert len(recs) == 4 and st["skip:unlisted_folder:0004"] == 1 and st["skip:stray_file"] == 2
    with pytest.raises(AdapterError, match="1 patient folders missing"):
        run(raw, entry("grade", patient_range=[1, 5]))                         # 0005 is not on disk
    shutil.rmtree(raw / ROOT / m.SEGMENTATION_DIR / "0003")
    with pytest.raises(AdapterError, match="missing under Segmentation"):
        run(raw, entry("anatomy"))


def test_xml_that_names_another_image_is_skipped(raw):
    loc = raw / ROOT / m.ANNOTATIONS_DIR
    grades = SLICES[("0001", "000003")][1]
    (loc / "0001" / "IM000003.xml").write_text(voc("IM000013.png", SIZE, objs("L5-S1", grades)))
    (loc / "0001" / "IM000008.xml").write_text(voc("IM000008.png", (64, 65), objs("L4-L5", ALL_NORMAL)))
    recs, st = run(raw, entry("grade"))
    assert len(recs) == 2 and st["skip:xml_filename_mismatch"] == 1 and st["skip:xml_size_mismatch"] == 1
    (loc / "0002" / "IM000004.png").unlink()
    recs, st = run(raw, entry("grade"))
    assert len(recs) == 1 and st["skip:image_missing"] == 1


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root ignores directory permissions")
def test_dicom_folder_is_never_read(raw):
    dicom = raw / ROOT / "DICOM"
    dicom.chmod(0)
    try:
        for mode in ("grade", "region", "anatomy"):
            assert run(raw, entry(mode))[0]
    finally:
        dicom.chmod(0o755)


def test_bad_args(raw):
    e = entry("grade")
    e["adapter_args"]["mode"] = "severity"
    with pytest.raises(AdapterError, match="mode"):
        run(raw, e)
    with pytest.raises(AdapterError, match="root"):
        run(raw, entry("grade", root=""))
    with pytest.raises(AdapterError, match="levels"):
        run(raw, entry("grade", levels=[]))
    with pytest.raises(AdapterError, match="drop_ap_zero"):
        run(raw, entry("grade", drop_ap_zero="yes"))
    with pytest.raises(AdapterError, match="is missing"):
        run(raw, entry("grade", annotations_dir="Localization"))
    e = entry("grade", group_from=r"re:/(?P<g>\d{3})\d/IM\d{6}\.")              # a regex that misses the patient
    with pytest.raises(AdapterError, match="group_from"):
        run(raw, e)


# ---- the registry entries (repository files only) ----------------------------------------------------------------------
ENTRIES = {"firat_lumbar_mri_stenosis_grade": "grade", "firat_lumbar_mri_stenosis_region": "region",
           "firat_lumbar_mri_anatomy": "anatomy"}
SHARED_SLICE_ARGS = ("root", "patient_range", "expected_annotations", "region_values", "grade_values", "lr_order", "levels",
                     "drop_ap_zero", "group_from")


def test_registry_entries_agree_with_the_module():
    """The three entries read one download: the grade and region entries must read the same slices and boxes, and all
    three must group and hold out each patient identically (one download group, the default holdout fraction)."""
    from data_engine.registry.ledger import DATASETS
    es = {eid: yaml.safe_load((DATASETS / f"{eid}.yaml").read_text()) for eid in ENTRIES}
    for eid, mode in ENTRIES.items():
        e, a = es[eid], es[eid]["adapter_args"]
        assert (e["adapter"], e["role"], e["source"]["download_group"], a["mode"]) == \
            ("custom", "msv_ood", "firat_lumbar_axial_mri", mode), eid
        assert e["split"]["use"] == ["train", "val"] and e["split"]["official"] == "none", eid
        assert not {"split_from", "split_default", "holdout_frac", "holdout_namespace", "parts", "module"} & set(a), eid
        assert a["root"] == ROOT and a["patient_range"] == [1, 500], eid
        assert a["group_from"] == r"re:/(?P<g>\d{4})/IM\d{6}\.", eid
        natives = {lab["native"] for lab in e["labels"]}
        ctx = Context(e, Path("/x"), Path("/x"), a)
        sub = m.SEGMENTATION_DIR if mode == "anatomy" else m.ANNOTATIONS_DIR
        rel = f"{ROOT}/{sub}/0042/IM000013.png"
        assert ctx.group(rel) == "0042" and ctx.official_split(rel) == "train" and ctx.usable("train"), eid
        if mode == "anatomy":
            assert m.mask_value_map(a, natives) == {50: "Posterior Elements", 100: "Central Canal",
                                                    150: "Area of Anterior-Posterior", 200: "Intervertebral Disc"}
            assert natives == set(ANATOMY) and a["expected_masks"] == 2499 and a["min_region_area"] == 32
        else:
            regions, grades, order, keep = m.label_maps(a, mode, natives)
            assert (regions, grades, order) == (REGIONS, GRADES, ORDER) and a["levels"] == LEVELS, eid
            assert a["expected_annotations"] == 2491 and a["drop_ap_zero"] is True, eid
            assert keep == ({"Stenosis", "Severe Stenosis"} if mode == "region" else set()), eid
    g, r = (es[k]["adapter_args"] for k in ("firat_lumbar_mri_stenosis_grade", "firat_lumbar_mri_stenosis_region"))
    assert {k: g[k] for k in SHARED_SLICE_ARGS} == {k: r[k] for k in SHARED_SLICE_ARGS}
    sides = [Context(es[eid], Path("/x"), Path("/x"), es[eid]["adapter_args"]).assign for eid in ENTRIES]
    for pid in m.patient_ids([1, 500]):
        assert len({side(pid) for side in sides}) == 1                         # one side per patient in all entries
