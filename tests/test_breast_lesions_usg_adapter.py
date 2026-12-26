"""BrEaST adapter on synthetic files (no real data)."""
import zipfile
from collections import Counter
from xml.sax.saxutils import escape

import numpy as np
import pytest
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.registry.ledger import load_entries

COLS = ["Image_filename", "Mask_tumor_filename", "Classification", "BIRADS", "Echogenicity"]
ROWS = [["case001.png", "case001_tumor.png", "benign", "3", "hypoechoic"],
        ["case002.png", "case002_tumor.png", "malignant", "4c", "complex cystic/solid"],
        ["case003.png", "", "normal", "1", "not applicable"]]


def write_xlsx(path, rows):
    m = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    r = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    body = "".join("<row>" + "".join(f'<c r="{chr(65 + i)}{n}" t="inlineStr"><is><t>{escape(v)}</t></is></c>'
                                     for i, v in enumerate(row)) + "</row>" for n, row in enumerate(rows, 1))
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/workbook.xml", f'<workbook xmlns="{m}" xmlns:r="{r}"><sheets><sheet name="s" sheetId="1" r:id="rId1"/></sheets></workbook>')
        z.writestr("xl/_rels/workbook.xml.rels", '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   '<Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>')
        z.writestr("xl/worksheets/sheet1.xml", f'<worksheet xmlns="{m}"><sheetData>{body}</sheetData></worksheet>')


def setup(tmp_path, eid, rows=ROWS, two_parts=False):
    entry = dict(load_entries()[eid])
    entry["adapter_args"] = {**entry["adapter_args"], "expected_rows": 3}
    raw = tmp_path / "breast_lesions_usg"
    root = raw / entry["adapter_args"]["root"]
    root.mkdir(parents=True)
    (raw / "_downloads").mkdir()
    write_xlsx(raw / entry["adapter_args"]["table"], [COLS] + rows)
    for name in ("case001", "case002", "case003"):
        a = np.full((40, 60, 4), 100, np.uint8)
        a[..., 3] = 255
        if name == "case002":
            a[:, :10] = (255, 255, 255, 0)                   # white pixels hidden by the alpha channel
        Image.fromarray(a).save(root / f"{name}.png")
        if name != "case003":
            m = np.zeros((40, 60, 4), np.uint8)
            m[5:15, 20:40] = 255
            if two_parts:
                m[30:35, 5:9] = 255
            Image.fromarray(m).save(root / f"{name}_tumor.png")
    return entry, raw


def run(entry, raw):
    stats = Counter()
    return {r["group"]: r for r in iter_dataset(entry, raw, None, stats, source="raw")}, stats


def test_diagnosis_masks_and_black_background(tmp_path):
    recs, stats = run(*setup(tmp_path, "breast_lesions_usg_diagnosis"))
    assert {g: r["labels"] for g, r in recs.items()} == {"case001": ["benign"], "case002": ["malignant"], "case003": ["normal"]}
    assert recs["case001"]["boxes"] == [[20.0, 5.0, 20.0, 10.0]] and recs["case003"]["mask"] is None
    assert set(np.unique(np.asarray(Image.open(recs["case001"]["mask"])))) == {0, 1}
    im = np.asarray(Image.open(recs["case002"]["image"]))
    assert im.shape == (40, 60, 3) and im[:, :10].max() == 0 and im[:, 10:].min() == 100
    assert stats["images_flattened_on_black"] == 1 and not stats["invalid_records"]


def test_other_label_spaces(tmp_path):
    recs, _ = run(*setup(tmp_path / "b", "breast_lesions_usg_birads"))
    assert [recs[g]["labels"][0] for g in sorted(recs)] == ["3", "4c", "1"] and all(r["mask"] is None for r in recs.values())
    recs, stats = run(*setup(tmp_path / "e", "breast_lesions_usg_echogenicity"))
    assert sorted(recs) == ["case001", "case002"] and stats["skip:dropped_value:not applicable"] == 1


def test_layout_drift_raises(tmp_path):
    with pytest.raises(AdapterError, match="rows"):
        run(*setup(tmp_path / "a", "breast_lesions_usg_diagnosis", ROWS[:2]))
    with pytest.raises(AdapterError, match="components"):
        run(*setup(tmp_path / "b", "breast_lesions_usg_diagnosis", two_parts=True))


def test_same_sides_in_all_label_spaces(tmp_path):
    sides = [{g: r["split"] for g, r in run(*setup(tmp_path / e, e))[0].items()}
             for e in ("breast_lesions_usg_diagnosis", "breast_lesions_usg_birads")]
    assert sides[0] == sides[1]
