"""PALM adapter (palm_pathologic_myopia, palm_segmentation): the training-only layout guard, the label workbook (rows vs
images, pinned counts, unknown labels), the masks (0 = structure, mode / value / size checks, files per class, overlap
priority with the disc first, boxes from each class's own mask with the box floor), the registry entries, the member list
builder (fetch_lists/palm_members.py) and fetch_config; real-data checks when the fetched members are on disk."""
import copy
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset, raw_available
from data_engine.adapters.custom import palm as m
from data_engine.download import _excluded, _extract_cfg, raw_dir
from data_engine.fetch_lists import palm_members as pm
from data_engine.registry.ledger import DATASETS

IDS = ("palm_pathologic_myopia", "palm_segmentation")
E = {k: yaml.safe_load((DATASETS / f"{k}.yaml").read_text()) for k in IDS}
W, H = 80, 60
LABELS = {"H0001": "0", "N0001": "0", "N0002": "0", "P0001": "1", "P0002": "1"}
SMALL = {"expected_images": 5, "min_mask_area_frac": 0.001, "min_box_side_frac": 0.05, "box_min_area": 9}


def _xlsx(path: Path, rows: list[list[str]]) -> None:
    """Minimal workbook with inline strings (the parts ram_common.read_xlsx reads)."""
    def ref(c, r):
        s = ""
        c += 1
        while c:
            c, k = divmod(c - 1, 26)
            s = chr(65 + k) + s
        return f"{s}{r}"
    body = "".join(f'<row r="{i + 1}">' + "".join(f'<c r="{ref(j, i + 1)}" t="inlineStr"><is><t>{v}</t></is></c>'
                                                  for j, v in enumerate(row)) + "</row>" for i, row in enumerate(rows))
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    r = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/workbook.xml", f'<workbook xmlns="{ns}" xmlns:r="{r}"><sheets><sheet name="Sheet1" sheetId="1" '
                                      f'r:id="rId1"/></sheets></workbook>')
        z.writestr("xl/_rels/workbook.xml.rels", '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/'
                                                 'relationships"><Relationship Id="rId1" Target="worksheets/sheet1.xml"/>'
                                                 '</Relationships>')
        z.writestr("xl/worksheets/sheet1.xml", f'<worksheet xmlns="{ns}"><sheetData>{body}</sheetData></worksheet>')


def _mask(path: Path, rects, size=(W, H), mode="L", value=0) -> None:
    """A PALM mask: background 255, each rect (x0, y0, x1, y1) = structure (0)."""
    a = np.full((size[1], size[0]), 255, np.uint8)
    for x0, y0, x1, y1 in rects:
        a[y0:y1, x0:x1] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(a)
    (im.convert(mode) if mode != "L" else im).save(path, format="BMP")


def make_raw(tmp: Path, labels=LABELS) -> Path:
    raw = tmp / "raw"
    t = raw / m.TRAIN
    (t / "Images").mkdir(parents=True)
    rng = np.random.default_rng(0)
    for stem in labels:
        Image.fromarray(rng.integers(0, 255, (H, W, 3), dtype=np.uint8)).save(t / "Images" / f"{stem}.jpg")
    _xlsx(t / m.LABELS_XLSX, [["imgName", "Label"]] + [[f"{s}.jpg", v] for s, v in labels.items()])
    _xlsx(t / m.SUPPLEMENT_XLSX, [["imgName", "Device(1:Zeiss, 2: Canon)"]] + [[f"{s}.jpg", "1"] for s in labels])
    # P0001: disc (10..20) inside an atrophy outline (5..30) plus a 2-px atrophy speck; detachment over the right half
    _mask(t / "Disc Masks" / "P0001.bmp", [(10, 10, 20, 20)])
    _mask(t / "Lesion Masks" / "Atrophy" / "P0001.bmp", [(5, 5, 30, 30), (70, 50, 72, 51)])
    _mask(t / "Lesion Masks" / "Detachment" / "P0001.bmp", [(25, 0, 80, 60)])
    _mask(t / "Disc Masks" / "N0001.bmp", [(40, 20, 52, 34)])
    _mask(t / "Lesion Masks" / "Atrophy" / "P0002.bmp", [(0, 0, 2, 2)])      # 4 px: below min_mask_area_frac
    (t / "Lesion Masks" / "Detachment").mkdir(parents=True, exist_ok=True)
    return raw


def entry(kind: str, **over) -> dict:
    e = copy.deepcopy(E[kind])
    a = e["adapter_args"]
    a.update(SMALL)
    if kind == "palm_pathologic_myopia":
        a["expected_counts"] = {"PM": 2, "non-PM": 3}
    else:
        a["expected_mask_files"] = {"Disc": 2, "Atrophy": 2, "Detachment": 1}
    a.update(over)
    return e


def run(raw: Path, kind: str, **over):
    stats = Counter()
    return list(iter_dataset(entry(kind, **over), raw, raw.parent / "work", stats, source="raw")), stats


def test_classification_records(tmp_path):
    raw = make_raw(tmp_path)
    recs, st = run(raw, "palm_pathologic_myopia")
    assert [(r["image_id"], r["labels"]) for r in recs] == [("H0001", ["non-PM"]), ("N0001", ["non-PM"]),
                                                            ("N0002", ["non-PM"]), ("P0001", ["PM"]), ("P0002", ["PM"])]
    assert {r["split"] for r in recs} == {"train"} and all(r["relpath"].startswith("PALM/Training/Images/") for r in recs)
    assert all(r["group"] == r["relpath"] and r["size"] == [W, H] for r in recs)
    assert st["class:PM"] == 2 and st["class:non-PM"] == 3


def test_segmentation_priority_boxes_and_skips(tmp_path):
    raw = make_raw(tmp_path)
    recs, st = run(raw, "palm_segmentation")
    by = {r["image_id"]: r for r in recs}
    assert sorted(by) == ["N0001", "P0001"] and st["skip:no_kept_class"] == 3 and st["small_mask:Atrophy"] == 1
    r = by["P0001"]
    assert r["labels"] == r["mask_labels"] == ["Atrophy", "Detachment", "Disc"]      # sorted, as compact --verify expects
    assert r["mask_values"] == {"1": "Disc", "2": "Atrophy", "3": "Detachment"}
    with Image.open(r["mask"]) as im:
        lm = np.asarray(im)
    assert lm[15, 15] == 1                                                 # disc inside the atrophy outline stays disc
    assert lm[7, 7] == 2 and lm[27, 27] == 2                               # atrophy outside the disc, also under detachment
    assert lm[40, 60] == 3 and lm[2, 2] == 0
    # boxes from each class's own mask: the atrophy box spans its whole outline; the 2-px speck is no box
    assert list(zip(r["box_labels"], r["boxes"])) == [("Atrophy", [5.0, 5.0, 25.0, 25.0]),
                                                      ("Detachment", [25.0, 0.0, 55.0, 60.0]),
                                                      ("Disc", [10.0, 10.0, 10.0, 10.0])]
    assert r["count"] == 3 and st["boxes:Atrophy"] == 1


def test_lesion_first_priority_can_erase_the_disc(tmp_path):
    raw = make_raw(tmp_path)
    recs, st = run(raw, "palm_segmentation", mask_priority=["Atrophy", "Disc", "Detachment"])
    r = {x["image_id"]: x for x in recs}["P0001"]
    assert "Disc" not in r["mask_labels"] and st["covered_by_priority:Disc"] == 1


@pytest.mark.parametrize("problem", ["validation", "extra", "row", "image", "label", "dup", "counts"])
def test_layout_and_workbook_drift_raise(tmp_path, problem):
    raw = make_raw(tmp_path)
    t = raw / m.TRAIN
    if problem == "validation":
        (raw / "PALM" / "Validation").mkdir()
    elif problem == "extra":
        (t / "Fovea Localization.xlsx").write_bytes(b"")
    elif problem == "row":
        _xlsx(t / m.LABELS_XLSX, [["imgName", "Label"]] + [[f"{s}.jpg", v] for s, v in LABELS.items()] + [["P0003.jpg", "1"]])
    elif problem == "image":
        _xlsx(t / m.LABELS_XLSX, [["imgName", "Label"]] + [[f"{s}.jpg", v] for s, v in LABELS.items() if s != "H0001"])
    elif problem == "label":
        _xlsx(t / m.LABELS_XLSX, [["imgName", "Label"]] + [[f"{s}.jpg", "2" if s == "H0001" else v]
                                                            for s, v in LABELS.items()])
    elif problem == "dup":
        _xlsx(t / m.LABELS_XLSX, [["imgName", "Label"]] + [[f"{s}.jpg", v] for s, v in LABELS.items()] + [["P0001.jpg", "1"]])
    with pytest.raises(AdapterError):
        if problem == "counts":
            run(raw, "palm_pathologic_myopia", expected_counts={"PM": 3, "non-PM": 2})
        else:
            run(raw, "palm_pathologic_myopia")


@pytest.mark.parametrize("problem", ["mode", "value", "size", "orphan", "files"])
def test_mask_drift_raises(tmp_path, problem):
    raw = make_raw(tmp_path)
    t = raw / m.TRAIN
    over = {}
    if problem == "mode":
        _mask(t / "Disc Masks" / "N0001.bmp", [(40, 20, 52, 34)], mode="RGB")
    elif problem == "value":
        _mask(t / "Disc Masks" / "N0001.bmp", [(40, 20, 52, 34)], value=128)
    elif problem == "size":
        _mask(t / "Disc Masks" / "N0001.bmp", [(40, 20, 52, 34)], size=(W + 1, H))
    elif problem == "orphan":
        _mask(t / "Disc Masks" / "P0009.bmp", [(1, 1, 5, 5)])
    else:
        over = {"expected_mask_files": {"Disc": 3, "Atrophy": 2, "Detachment": 1}}
    with pytest.raises(AdapterError):
        run(raw, "palm_segmentation", **over)


def test_no_usable_split_reads_nothing(tmp_path):
    raw = make_raw(tmp_path)
    e = entry("palm_segmentation")
    e["split"]["use"] = ["val"]
    assert list(iter_dataset(e, raw, tmp_path / "work", Counter(), source="raw")) == []
    assert not (raw / "_derived").exists()


def test_registry_entries():
    for kind, e in E.items():
        a = e["adapter_args"]
        assert e["adapter"] == "custom" and e["source"]["download_group"] == "palm" and e["split"]["use"] == ["train"]
        assert a["mode"] in m.MODES and a["holdout_frac"] == 0 and a["expected_images"] == 400
        assert a["label_values"] == {"1": "PM", "0": "non-PM"} and e["license"]["tier"] == "A"
        assert e["source"]["download"][0]["md5"] == "28636601413706884ea89ec1be835e94"
    assert E["palm_pathologic_myopia"]["adapter_args"]["expected_counts"] == {"PM": 213, "non-PM": 187}
    assert {lab["native"] for lab in E["palm_pathologic_myopia"]["labels"]} == {"PM", "non-PM"}
    s = E["palm_segmentation"]["adapter_args"]
    assert s["mask_priority"] == ["Disc", "Atrophy", "Detachment"]
    assert list(s["mask_folders"]) == [lab["native"] for lab in E["palm_segmentation"]["labels"]]
    assert s["expected_mask_files"] == {"Disc": 381, "Atrophy": 311, "Detachment": 12}
    assert s["box_min_area"] == 256 and s["min_box_side_frac"] == 0.01 and s["min_mask_area_frac"] == 0.00006
    assert {t["type"] for t in E["palm_segmentation"]["tasks"]} == {"grounded_mask", "grounded_box", "detection"}


def test_member_list_selects_only_training_members(monkeypatch):
    monkeypatch.setattr(pm, "N_TRAIN_IMAGES", 2)
    names = ["PALM/", "PALM/Training/", "PALM/Training/Images/P0001.jpg", "PALM/Training/Images/N0001.jpg",
             "PALM/Training/Disc Masks/P0001.bmp", "PALM/Training/Lesion Masks/Atrophy/N0001.bmp",
             "PALM/Training/Classification Labels.xlsx", "PALM/Training/Supplementary Information.xlsx",
             "PALM/Training/Fovea Localization.xlsx", "PALM/Training/.DS_Store", "__MACOSX/PALM/._Training",
             "PALM/Validation/Images/V0001.jpg", "PALM/Testing/Images/T0001.jpg", "PALM/Testing/Disc Masks/T0001.bmp"]
    keep, counts = pm.select(names)
    assert all(k.startswith("PALM/Training/") for k in keep) and len(keep) == 6
    assert counts["skipped:testing"] == 2 and counts["skipped:validation"] == 1 and counts["skipped:fovea_workbook"] == 1
    with pytest.raises(ValueError, match="unexpected member"):
        pm.select(names + ["PALM/Training/Images/notes.txt"])
    with pytest.raises(ValueError, match="without a training image"):
        pm.select(names + ["PALM/Training/Disc Masks/P0002.bmp"])
    monkeypatch.setattr(pm, "N_TRAIN_IMAGES", 3)
    with pytest.raises(ValueError, match="training images"):
        pm.select(names)


def test_fetch_config_and_member_list():
    cfg = _extract_cfg("palm")
    assert cfg["include_from"] == "fetch_lists/palm_members.json" and cfg["range_members"] is True
    for name in ("PALM/Validation/Images/V0001.jpg", "PALM/Testing/Disc Masks/T0001.bmp", "__MACOSX/PALM/._x"):
        assert _excluded(name, cfg["exclude"]), name
    doc = json.loads((Path(pm.__file__).with_name("palm_members.json")).read_text())
    assert doc["n_members"] == len(doc["members"]) == 1106 and doc["counts"]["image"] == 400
    assert all(n.startswith("PALM/Training/") and not _excluded(n, cfg["exclude"]) for n in doc["members"])
    assert "PALM/Training/Fovea Localization.xlsx" not in doc["members"]


# ---- the real fetched members ---------------------------------------------------------------------------------------
RAW = raw_dir(E["palm_pathologic_myopia"])


@pytest.mark.skipif(not raw_available(RAW) or not (RAW / m.TRAIN).is_dir(), reason="PALM raw not on disk")
def test_real_layout_matches_the_member_list():
    m.check_layout(RAW)
    doc = json.loads((Path(pm.__file__).with_name("palm_members.json")).read_text())
    on_disk = sorted(p.relative_to(RAW).as_posix() for p in (RAW / "PALM").rglob("*") if p.is_file())
    assert on_disk == sorted(doc["members"])
