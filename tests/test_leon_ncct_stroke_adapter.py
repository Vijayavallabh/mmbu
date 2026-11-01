"""León NCCT stroke adapter: name/id/code helpers, the patient-rule arguments, the label-table reader (a synthetic xlsx
built like CAULE-ANOM.xlsx), the deep-tissue measure behind msv_ok, the copy check, an end-to-end run over a tiny
synthetic raw tree through the core (copies with a label conflict, an excluded patient whose files are never opened, a
two-class code, a blank frame, a bone cap, the 36/37-style join gaps) and the guards. Also checks that the registry
entry agrees with the module."""
import zipfile
from collections import Counter
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, iter_dataset
from data_engine.adapters.custom import leon_ncct_stroke as m

NATIVES = {"1", "2", "3", "4"}
MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
RELS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG = "http://schemas.openxmlformats.org/package/2006/relationships"


# ---- pure helpers -------------------------------------------------------------------------------------------------
def test_parse_name_and_id():
    assert m.parse_name("000001_10.jpg") == ("000001", 10) and m.parse_name("000099_1.jpg") == ("000099", 1)
    for bad in ("000001_01.jpg", "00001_1.jpg", "000001_0.jpg", "000001_1.JPG", "000001_1.png", "000001-1.jpg"):
        with pytest.raises(AdapterError):
            m.parse_name(bad)
    assert m.parse_id(" 000036_28 ") == ("000036", 28)
    for bad in ("000036_028", "36_28", "000036_28.jpg", "", "CLASS"):
        with pytest.raises(AdapterError):
            m.parse_id(bad)


def test_classify_code():
    assert m.classify_code(" 3 ", NATIVES) == ("3", None)
    assert m.classify_code("2.4", NATIVES) == (None, "skip:multi_label:2.4")
    assert m.classify_code("1,2", NATIVES) == (None, "skip:multi_label:1,2")      # the comma typed in the sheet
    assert m.classify_code("1.2.4", NATIVES) == (None, "skip:multi_label:1.2.4")
    for bad in ("5", "0", "1.5", "1.1", "1.0", "", "x", "12", "1.25", "CLASS"):
        with pytest.raises(AdapterError, match="class code"):
            m.classify_code(bad, NATIVES)


def test_patient_rules_arguments():
    assert m.patient_code("000019") == "000019"
    for bad in (19, "19", "0000019", "00001a"):
        with pytest.raises(AdapterError):
            m.patient_code(bad)
    assert m.exclude_patients({}) == {} and m.exclude_patients({"exclude_patients": None}) == {}
    assert m.exclude_patients({"exclude_patients": {"000019": " two series "}}) == {"000019": "two series"}
    for bad in (["000019"], {"000019": ""}, {"000019": None}, {19: "reason"}):
        with pytest.raises(AdapterError):
            m.exclude_patients({"exclude_patients": bad})
    assert m.duplicate_series({"duplicate_series": {"000032": "000017"}}) == {"000032": "000017"}
    for bad in ({"000032": "000032"}, {"000032": "000017", "000017": "000001"}, {"000032": "17"}):
        with pytest.raises(AdapterError):
            m.duplicate_series({"duplicate_series": bad})


# ---- label table ----------------------------------------------------------------------------------------------------
def write_xlsx(path: Path, rows, header=("B", "CLASS"), extra=None) -> None:
    """A one-sheet workbook laid out like CAULE-ANOM.xlsx: B1 = 'CLASS', then column A = id (shared string) and column
    B = code (a number, or a shared string when the code is given as ('s', text), or an inline string as ('i', text)).
    `extra` adds raw cells {row: '<c .../>'}."""
    strings: list[str] = []

    def sst(s: str) -> int:
        if s not in strings:
            strings.append(s)
        return strings.index(s)

    out = [f'<row r="1"><c r="{header[0]}1" t="s"><v>{sst(header[1])}</v></c></row>']
    for i, (iid, code) in enumerate(rows, start=2):
        cells = [] if iid is None else [f'<c r="A{i}" s="1" t="s"><v>{sst(iid)}</v></c>']
        if isinstance(code, tuple) and code[0] == "s":
            cells.append(f'<c r="B{i}" t="s"><v>{sst(code[1])}</v></c>')
        elif isinstance(code, tuple) and code[0] == "i":
            cells.append(f'<c r="B{i}" t="inlineStr"><is><t>{escape(code[1])}</t></is></c>')
        elif code is not None:
            cells.append(f'<c r="B{i}"><v>{code}</v></c>')
        cells += [(extra or {}).get(i, "")]
        out.append(f'<row r="{i}">{"".join(cells)}</row>')
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("[Content_Types].xml", "<Types/>")
        z.writestr("xl/workbook.xml", f'<workbook xmlns="{MAIN}" xmlns:r="{RELS}"><sheets>'
                                      f'<sheet name="Hoja1" sheetId="1" r:id="rId1"/></sheets></workbook>')
        z.writestr("xl/_rels/workbook.xml.rels", f'<Relationships xmlns="{PKG}"><Relationship Id="rId1" '
                                                 f'Type="{RELS}/worksheet" Target="worksheets/sheet1.xml"/></Relationships>')
        z.writestr("xl/worksheets/sheet1.xml", f'<worksheet xmlns="{MAIN}"><sheetData>{"".join(out)}</sheetData></worksheet>')
        z.writestr("xl/sharedStrings.xml", f'<sst xmlns="{MAIN}">' +
                   "".join(f"<si><t>{escape(s)}</t></si>" for s in strings) + "</sst>")


def test_read_table(tmp_path):
    p = tmp_path / "t.xlsx"
    write_xlsx(p, [("000001_1", 3), ("000001_2", ("s", "2")), ("000001_3", "2.4"), ("000001_4", ("i", " 4 ")),
                   (None, None), ("000002_1", 1)])
    assert m.read_table(p, {}) == {"000001_1": "3", "000001_2": "2", "000001_3": "2.4", "000001_4": "4", "000002_1": "1"}
    rows = m.read_sheet(p)
    assert rows[0] == (1, {"B": "CLASS"}) and rows[5] == (6, {})


@pytest.mark.parametrize("rows, header, extra, match", [
    ([("000001_1", 3)], ("B", "CLASE"), None, "row 1"),
    ([("000001_1", 3)], ("A", "CLASS"), None, "row 1"),
    ([("000001_1", 3), ("000001_1", 4)], ("B", "CLASS"), None, "listed twice"),
    ([("000001_1", 3)], ("B", "CLASS"), {2: '<c r="C2"><v>1</v></c>'}, "unexpected columns"),
    ([("000001_1", None)], ("B", "CLASS"), None, "missing id or class"),
    ([(None, 3)], ("B", "CLASS"), None, "missing id or class"),
    ([("1_1", 3)], ("B", "CLASS"), None, "unexpected image id"),
    ([], ("B", "CLASS"), None, "no labelled rows"),
])
def test_read_table_guards(tmp_path, rows, header, extra, match):
    p = tmp_path / "t.xlsx"
    write_xlsx(p, rows, header=header, extra=extra)
    with pytest.raises(AdapterError, match=match):
        m.read_table(p, {})


# ---- images -------------------------------------------------------------------------------------------------------
def head(kind: str = "brain", seed: int = 0, size=(256, 256), pad: int = 0) -> np.ndarray:
    """Grey axial 'slice': black frame, a 4 px scalp ring (grey 100) and a 6 px skull ring (255) around either a
    textured brain (grey 45-214, distinct per seed) or solid bone (a bone cap above the brain). `pad` adds a black
    border (the same slice exported at another frame size)."""
    w, h = size
    yy, xx = np.mgrid[:h, :w]
    r = np.sqrt(((xx - w / 2) / (0.40 * w)) ** 2 + ((yy - h / 2) / (0.45 * h)) ** 2)
    g = np.zeros((h, w), np.uint8)
    g[r <= 1.0] = 100
    g[r <= 0.96] = 255
    if kind == "brain":
        rng = np.random.default_rng(seed)
        tex = rng.integers(45, 215, size=(h // 16 + 1, w // 16 + 1)).astype(np.uint8)
        g[r <= 0.90] = np.kron(tex, np.ones((16, 16), np.uint8))[:h, :w][r <= 0.90]
    return np.pad(g, pad) if pad else g


def save_jpg(path: Path, g: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.stack([g] * 3, axis=-1)).save(path, format="JPEG", quality=95)


def test_tissue_area_ignores_the_scalp_and_bone_caps():
    brain, cap = m.tissue_area(head("brain")), m.tissue_area(head("cap"))
    assert brain > 10000 and cap == 0
    assert m.tissue_area(np.zeros((256, 256), np.uint8)) == 0
    # without the depth rule the scalp ring of the bone cap would read as tissue
    g = head("cap")
    from scipy import ndimage as ndi
    soft = ndi.binary_opening((g >= m.SOFT_LO) & (g < m.SOFT_HI), structure=np.ones((3, 3), bool))
    assert soft.sum() > 1000
    # scale-free within a series: a 2x larger export gives about the same value after the resize to 256 px
    big = np.asarray(Image.fromarray(head("brain")).resize((512, 512), Image.NEAREST))
    assert abs(m.tissue_area(big) - brain) < 0.05 * brain


def test_scan_image_and_same_slice(tmp_path):
    save_jpg(tmp_path / "a.jpg", head("brain", 1))
    save_jpg(tmp_path / "b.jpg", head("brain", 1, pad=40))          # the same slice at another frame size
    save_jpg(tmp_path / "c.jpg", head("brain", 2))
    save_jpg(tmp_path / "z.jpg", np.zeros((64, 64), np.uint8))
    a, b, c = (m.scan_image(tmp_path / f"{k}.jpg", want_thumb=True) for k in "abc")
    z = m.scan_image(tmp_path / "z.jpg", want_thumb=True)
    assert a.size == (256, 256) and b.size == (336, 336) and a.mode == "RGB" and not a.blank and a.tissue > 10000
    assert z.blank and z.tissue == 0 and z.thumb is None and m.scan_image(tmp_path / "a.jpg").thumb is None
    assert a.pixels != b.pixels and m.same_slice(a, b, 0.98) and not m.same_slice(a, c, 0.98)
    assert m.same_slice(z, z, 0.98) and not m.same_slice(a, z, 0.98) and not m.same_slice(z, a, 0.98)
    Image.fromarray(head()).save(tmp_path / "p.png", format="PNG")
    with pytest.raises(AdapterError, match="expected an 8-bit JPEG"):
        m.scan_image(tmp_path / "p.png")


# ---- end to end -----------------------------------------------------------------------------------------------------
ROOT = "NCCT Images"
TABLE = "CAULE-ANOM.xlsx"


def build_raw(raw: Path) -> dict:
    """Synthetic raw tree. Patients: 000001 (codes 3 3 1 1 3 3 3: slice 6 is a bone cap, slice 7 blank), 000003 and its
    copy 000004 (another frame size; codes 3 4 4 vs 3 4 3), 000005 (excluded; its files are not JPEGs), 000006 (a
    two-class code, a file without a row, a row without a file)."""
    d = raw / ROOT
    codes = {"000001_1": 3, "000001_2": 3, "000001_3": 1, "000001_4": 1, "000001_5": 3, "000001_6": 3, "000001_7": 3,
             "000003_1": 3, "000003_2": 4, "000003_3": 4, "000004_1": 3, "000004_2": 4, "000004_3": 3,
             "000005_1": 2, "000005_2": 2, "000006_1": 2, "000006_2": "2.4", "000006_4": 3}
    for n in range(1, 6):
        save_jpg(d / f"000001_{n}.jpg", head("brain", 10 + n))
    save_jpg(d / "000001_6.jpg", head("cap"))
    save_jpg(d / "000001_7.jpg", np.zeros((256, 256), np.uint8))
    for n in range(1, 4):
        save_jpg(d / f"000003_{n}.jpg", head("brain", 30 + n))
        save_jpg(d / f"000004_{n}.jpg", head("brain", 30 + n, pad=24))
    for n in (1, 2):
        (d / f"000005_{n}.jpg").write_bytes(b"excluded: must never be opened")
    for n in (1, 2, 3):
        save_jpg(d / f"000006_{n}.jpg", head("brain", 60 + n))
    write_xlsx(d / TABLE, list(codes.items()))
    return codes


def entry(**over) -> dict:
    args = {"module": "data_engine.adapters.custom.leon_ncct_stroke", "root": ROOT,
            "table": {"path": f"{ROOT}/{TABLE}", "id_col": "A", "label_col": "B", "header": "CLASS"},
            "exclude_patients": {"000005": "labels contradict a copy"}, "duplicate_series": {"000004": "000003"},
            "copy_min_corr": 0.98, "min_tissue_ratio": 0.02, **over}
    return {"id": "toy_leon", "source": {"download_group": "toy_leon"}, "adapter": "custom", "role": "msv_ood",
            "labels": [{"native": n, "target": n, "provenance": "x"} for n in sorted(NATIVES)],
            "split": {"official": "none", "use": ["train", "val"], "group_key": "patient_id"}, "adapter_args": args}


def run(e: dict, raw: Path):
    st = Counter()
    return list(iter_dataset(e, raw, raw.parent / "work", st, source="raw")), st


def test_end_to_end(tmp_path):
    raw = tmp_path / "raw"
    build_raw(raw)
    recs, st = run(entry(), raw)
    got = {Path(r["relpath"]).stem: (r["labels"], r["msv_ok"]) for r in recs}
    assert got == {"000001_1": (["3"], True), "000001_2": (["3"], True), "000001_3": (["1"], True),
                   "000001_4": (["1"], True), "000001_5": (["3"], True), "000001_6": (["3"], False),
                   "000003_1": (["3"], True), "000003_2": (["4"], True), "000006_1": (["2"], True)}
    for r in recs:
        p, n = Path(r["relpath"]).stem.split("_")
        assert r["relpath"] == f"{ROOT}/{p}_{n}.jpg" and r["image"] == str(raw / ROOT / f"{p}_{n}.jpg")
        assert r["group"] == r["patient"] == p and r["slice"] == int(n) and r["official_split"] == "train"
        assert r["split"] in ("train", "holdout") and r["size"] == [256, 256] and not r["boxes"] and r["mask"] is None
    assert st["skip:excluded_patient:000005"] == 2 and st["skip:duplicate_series_copy:000004"] == 3
    assert st["skip:duplicate_series_label_conflict:000003"] == 1 and st["skip:blank_image"] == 1
    assert st["skip:multi_label:2.4"] == 1 and st["skip:no_table_row"] == 1 and st["table_rows_without_file"] == 1
    assert st["msv_ok_false:no_brain_tissue"] == 1 and st["invalid_records"] == 0 and st["records"] == 9
    assert st["table:rows"] == 18 and st["table:code:2.4"] == 1 and st["files"] == 18 and st["patients_on_disk"] == 5
    assert (st["label_patients:1"], st["label_patients:2"], st["label_patients:3"], st["label_patients:4"]) == (1, 1, 2, 1)
    assert st["groups"] == 3 and st["image:RGB:256x256"] == 13 and st["image:RGB:304x304"] == 3


def test_split_use_without_train_reads_no_image(tmp_path):
    raw = tmp_path / "raw"
    build_raw(raw)
    e = entry()
    e["split"]["use"] = ["val"]                               # every file is official train: nothing is read
    for f in (raw / ROOT).glob("*.jpg"):
        f.write_bytes(b"never opened")
    recs, st = run(e, raw)
    assert recs == [] and st["skipped_split:train"] == 18


def test_unknown_code_stops_before_any_image_is_opened(tmp_path):
    raw = tmp_path / "raw"
    codes = build_raw(raw)
    for f in (raw / ROOT).glob("*.jpg"):
        f.write_bytes(b"never opened")
    write_xlsx(raw / ROOT / TABLE, list({**codes, "000006_1": 5}.items()))
    with pytest.raises(AdapterError, match="class code '5'"):
        run(entry(), raw)


def test_undocumented_cross_patient_copy_raises(tmp_path):
    raw = tmp_path / "raw"
    build_raw(raw)
    (raw / ROOT / "000006_1.jpg").write_bytes((raw / ROOT / "000001_2.jpg").read_bytes())
    with pytest.raises(AdapterError, match="pixel copy of 000001_2.jpg"):
        run(entry(), raw)
    # a copy within one patient keeps the first slice
    raw2 = tmp_path / "raw2"
    build_raw(raw2)
    (raw2 / ROOT / "000001_5.jpg").write_bytes((raw2 / ROOT / "000001_1.jpg").read_bytes())
    recs, st = run(entry(), raw2)
    assert st["skip:duplicate_image"] == 1 and "000001_5" not in {Path(r["relpath"]).stem for r in recs}


def test_duplicate_series_guards(tmp_path):
    raw = tmp_path / "raw"
    build_raw(raw)
    save_jpg(raw / ROOT / "000004_2.jpg", head("brain", 99, pad=24))          # copy slice 2 shows another slice
    with pytest.raises(AdapterError, match="slice 2 differs"):
        run(entry(), raw)
    save_jpg(raw / ROOT / "000004_2.jpg", head("brain", 32, pad=24))
    save_jpg(raw / ROOT / "000004_4.jpg", head("brain", 34, pad=24))          # one slice more than the original
    with pytest.raises(AdapterError, match="slice lists differ"):
        run(entry(), raw)


@pytest.mark.parametrize("over, match", [
    ({"exclude_patients": {"000009": "x"}}, "has no files"),
    ({"duplicate_series": {"000004": "000009"}}, "has no files"),
    ({"exclude_patients": {"000004": "x"}}, "both excluded and part of duplicate_series"),
    ({"exclude_patients": ["000005"]}, "reason"),
    ({"table": {"path": f"{ROOT}/missing.xlsx"}}, "label table"),
])
def test_argument_guards(tmp_path, over, match):
    raw = tmp_path / "raw"
    build_raw(raw)
    with pytest.raises(AdapterError, match=match):
        run(entry(**over), raw)


@pytest.mark.parametrize("name, match", [("000001_01.jpg", "unexpected file name"), ("notes.txt", "unexpected file name"),
                                         ("sub", "unexpected folder")])
def test_unexpected_files_raise(tmp_path, name, match):
    raw = tmp_path / "raw"
    build_raw(raw)
    if name == "sub":
        (raw / ROOT / name).mkdir()
    else:
        (raw / ROOT / name).write_bytes(b"x")
    with pytest.raises(AdapterError, match=match):
        run(entry(), raw)


# ---- registry -------------------------------------------------------------------------------------------------------
def test_registry_entry_agrees_with_the_module():
    from data_engine.registry.ledger import DATASETS
    e = yaml.safe_load((DATASETS / "leon_ncct_stroke.yaml").read_text())
    a = e["adapter_args"]
    assert e["role"] == "msv_ood" and e["adapter"] == "custom" and e["source"]["download_group"] == "leon_ncct_stroke"
    assert {lab["native"] for lab in e["labels"]} == NATIVES
    assert {lab["native"]: lab["target"] for lab in e["labels"]} == {
        "1": "posterior ischemic stroke", "2": "anterior ischemic stroke", "3": "no stroke", "4": "hemorrhagic stroke"}
    assert set(m.exclude_patients(a)) == {"000019", "000029", "000046", "000099"}
    assert m.duplicate_series(a) == {"000032": "000017", "000027": "000018", "000067": "000066"}
    assert a["root"] == ROOT and a["table"] == {"path": f"{ROOT}/{TABLE}", "id_col": "A", "label_col": "B",
                                                 "header": "CLASS"}
    assert a["copy_min_corr"] == 0.98 and a["min_tissue_ratio"] == 0.02
    assert "split_from" not in a and "group_from" not in a
    assert e["split"]["official"] == "none" and e["split"]["use"] == ["train", "val"]
    assert [t["type"] for t in e["tasks"]] == ["ungrounded_classification"]
    ctx = Context(e, Path("/x"), Path("/x"), a)
    assert ctx.official_split(f"{ROOT}/000001_1.jpg") == "train" and ctx.usable("train")
