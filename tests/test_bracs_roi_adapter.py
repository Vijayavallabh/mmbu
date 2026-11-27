"""BRACS RoI adapter: the train/<k>_<code>/ layout, labels from the file-name code (subtype) and its fixed grouping
(lesion type), patient groups from BRACS.xlsx (sheet WSI_Information, chosen by name), the split guards decided before
any folder is listed (test / previous_versions refused, val tagged or never listed), the count guards, the two
registry entries and fetch_config, and (when the drop is on disk) the real data."""
import copy
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, iter_dataset
from data_engine.adapters.custom import bracs_roi as m
from data_engine.registry.ledger import DATASETS

E = {k: yaml.safe_load((DATASETS / f"bracs_roi_{k}.yaml").read_text()) for k in ("subtype", "lesion_type")}
FOLDERS = {"0_N": "N", "1_PB": "PB", "2_UDH": "UDH", "3_FEA": "FEA", "4_ADH": "ADH", "5_DCIS": "DCIS", "6_IC": "IC"}
GROUP_OF = {"N": "BT", "PB": "BT", "UDH": "BT", "FEA": "AT", "ADH": "AT", "DCIS": "MT", "IC": "MT"}
REAL_RAW = Path("/home/prachh/work/mmbu/raw/bracs_roi")

# (folder, WSI, RoI number, width, height) of the synthetic train split
TRAIN = [("0_N", "BRACS_10", 1, 30, 20), ("1_PB", "BRACS_10", 2, 20, 30), ("6_IC", "BRACS_10", 3, 24, 24),
         ("2_UDH", "BRACS_11", 1, 16, 12), ("3_FEA", "BRACS_20", 1, 18, 14), ("4_ADH", "BRACS_20", 2, 14, 18),
         ("5_DCIS", "BRACS_20", 3, 12, 12), ("5_DCIS", "BRACS_1000001", 1, 40, 22)]
COUNTS = {"N": 1, "PB": 1, "UDH": 1, "FEA": 1, "ADH": 1, "DCIS": 2, "IC": 1}
HEADER = ["WSI Filename", "Patient Id", "RoI ", "WSI label", "Set"]
WSI_ROWS = [["BRACS_10", 1, 3, "IC", "Training"], ["BRACS_11", 1, 1, "UDH", "Training"],
            ["BRACS_12", 1, 0, "PB", "Validation"],         # a WSI without RoIs under another Set (like patient 67)
            ["BRACS_20", 2, 3, "DCIS", "Training"], ["BRACS_1000001", 3, 1, "DCIS", "Training"],
            ["BRACS_30", 4, 2, "ADH", "Validation"], ["BRACS_40", 5, 4, "IC", "Testing"]]


# ---- synthetic drop -------------------------------------------------------------------------------------------------
def write_workbook(path: Path, sheets: dict[str, list[list]]) -> None:
    """A minimal .xlsx: shared strings, numeric cells, a styled empty row and empty styled cells after each sheet's data
    (as in BRACS.xlsx, whose sheets carry ~500 empty rows)."""
    strings: list[str] = []

    def cell(ref, v):
        if v is None:
            return f'<c r="{ref}" s="1"/>'
        if isinstance(v, (int, float)):
            return f'<c r="{ref}"><v>{v}</v></c>'
        if v not in strings:
            strings.append(v)
        return f'<c r="{ref}" t="s"><v>{strings.index(v)}</v></c>'
    ns = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    rel = 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
    parts, book, rels = {}, [], []
    for k, (name, rows) in enumerate(sheets.items(), start=1):
        xml_rows = []
        for i, row in enumerate(rows + [[None] * 5, [None, None]], start=1):
            cells = "".join(cell(f"{'ABCDEFG'[j]}{i}", v) for j, v in enumerate(row))
            xml_rows.append(f'<row r="{i}">{cells}</row>')
        parts[f"xl/worksheets/sheet{k}.xml"] = f'<worksheet {ns}><sheetData>{"".join(xml_rows)}</sheetData></worksheet>'
        book.append(f'<sheet name="{name}" sheetId="{k}" r:id="rId{k}"/>')
        target = f"/xl/worksheets/sheet{k}.xml" if k % 2 == 0 else f"worksheets/sheet{k}.xml"   # both target forms
        rels.append(f'<Relationship Id="rId{k}" Type="worksheet" Target="{target}"/>')
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/workbook.xml", f'<workbook {ns} {rel}><sheets>{"".join(book)}</sheets></workbook>')
        z.writestr("xl/_rels/workbook.xml.rels", '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/'
                                                 f'relationships">{"".join(rels)}</Relationships>')
        for name, xml in parts.items():
            z.writestr(name, xml)
        z.writestr("xl/sharedStrings.xml", f'<sst {ns}>' + "".join(f"<si><t>{s}</t></si>" for s in strings) + "</sst>")


def _png(path: Path, w: int, h: int, seed: int, mode: str = "RGB") -> None:
    a = np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(a)
    (im.convert(mode) if mode != "RGB" else im).save(path)


def make_raw(tmp: Path, train=TRAIN, wsi_rows=WSI_ROWS) -> Path:
    raw = tmp / "raw"
    dl = raw / "_downloads"
    for folder in FOLDERS:
        (dl / "train" / folder).mkdir(parents=True, exist_ok=True)
    for k, (folder, wsi, n, w, h) in enumerate(train):
        _png(dl / "train" / folder / f"{wsi}_{FOLDERS[folder]}_{n}.png", w, h, k)
    distribution = [["", "", "", "", "RoI Distribution"], ["WSI Filename", "WSI label", "Set", "Total RoI number", "N"]]
    write_workbook(dl / "BRACS.xlsx", {"WSI_with_RoI_Distribution": distribution,      # decoy first: chosen by name
                                      "WSI_Information": [HEADER] + [list(r) for r in wsi_rows]})
    (dl / ".manual_index.json").write_text("{}")                     # placement metadata beside the drop: never read
    (dl / ".cache" / "huggingface" / "download" / "train" / "0_N").mkdir(parents=True)
    (dl / ".cache" / "huggingface" / "download" / "train" / "0_N" / "BRACS_10_N_1.png.metadata").write_text("x")
    return raw


def _entry(kind: str, use=("train",), **args) -> dict:
    e = copy.deepcopy(E[kind])
    e["split"]["use"] = list(use)
    e["adapter_args"].update({"expected_counts": COUNTS, "expected_wsis": 4, "expected_patients": 3, **args})
    return e


def _run(raw: Path, kind: str = "subtype", use=("train",), **args):
    st = Counter()
    recs = list(iter_dataset(_entry(kind, use, **args), raw, raw.parent / "work", st, source="raw"))
    return {Path(r["relpath"]).name: r for r in recs}, st


# ---- records --------------------------------------------------------------------------------------------------------
def test_subtype_records(tmp_path):
    raw = make_raw(tmp_path)
    by, st = _run(raw)
    assert len(by) == 8 and {r["official_split"] for r in by.values()} == {"train"}
    r = by["BRACS_10_PB_2.png"]
    assert r["labels"] == ["PB"] and r["relpath"] == "_downloads/train/1_PB/BRACS_10_PB_2.png"
    assert (r["group"], r["patient"], r["wsi"], r["roi"], r["subtype"]) == ("1", "1", "BRACS_10", 2, "PB")
    assert r["size"] == [20, 30] and by["BRACS_1000001_DCIS_1.png"]["size"] == [40, 22]
    assert by["BRACS_11_UDH_1.png"]["group"] == "1"                 # two WSIs of one patient: one group
    assert by["BRACS_1000001_DCIS_1.png"]["group"] == "3" and by["BRACS_20_FEA_1.png"]["labels"] == ["FEA"]
    assert Counter(r["labels"][0] for r in by.values()) == Counter(COUNTS)
    ctx = Context(_entry("subtype"), raw, raw, _entry("subtype")["adapter_args"])
    assert all(r["split"] == ctx.assign(r["group"]) for r in by.values())
    assert len({(r["group"], r["split"]) for r in by.values()}) == 3     # a patient never spans train and holdout
    assert (st["wsis:train"], st["patients:train"], st["long_side:<=1280"]) == (4, 3, 8)
    assert not st.get("invalid_records") and not any(k.startswith("skipped_split") for k in st)


def test_lesion_type_maps_the_code_and_keeps_groups(tmp_path):
    raw = make_raw(tmp_path)
    sub, _ = _run(raw, "subtype")
    les, _ = _run(raw, "lesion_type")
    assert set(sub) == set(les)
    for name, r in les.items():
        assert r["labels"] == [GROUP_OF[r["subtype"]]] and r["labels"] != sub[name]["labels"]
        assert (r["group"], r["split"], r["size"]) == (sub[name]["group"], sub[name]["split"], sub[name]["size"])
    assert Counter(r["labels"][0] for r in les.values()) == {"BT": 3, "AT": 2, "MT": 3}


def test_val_folder_is_tagged_or_never_listed(tmp_path):
    raw = make_raw(tmp_path)
    val = raw / "_downloads" / "val"
    for folder in FOLDERS:
        (val / folder).mkdir(parents=True)
    _png(val / "4_ADH" / "BRACS_30_ADH_1.png", 10, 10, 99)
    _png(val / "6_IC" / "BRACS_30_IC_2.png", 10, 10, 98)
    by, st = _run(raw)                                               # split.use [train]: val is never listed
    assert len(by) == 8 and st["skipped_split:val"] == 1
    (val / "junk.txt").write_text("x")                              # not even an unexpected file there is noticed
    _run(raw)
    (val / "junk.txt").unlink()
    by, st = _run(raw, use=("train", "val"))
    v = {n: r for n, r in by.items() if r["official_split"] == "val"}
    assert sorted(v) == ["BRACS_30_ADH_1.png", "BRACS_30_IC_2.png"] and {r["group"] for r in v.values()} == {"4"}
    assert v["BRACS_30_IC_2.png"]["relpath"].startswith("_downloads/val/6_IC/") and st["wsis:val"] == 1
    _png(val / "0_N" / "BRACS_11_N_7.png", 10, 10, 97)              # a train WSI's RoI in val: listed under Training
    with pytest.raises(AdapterError, match="listed under Set 'Training'"):
        _run(raw, use=("train", "val"))


def test_patient_in_two_splits_raises(tmp_path):
    rows = [list(r) for r in WSI_ROWS]
    rows[5][1] = 2                                                   # BRACS_30 (Validation) now belongs to patient 2
    raw = make_raw(tmp_path, wsi_rows=rows)
    for folder in FOLDERS:
        (raw / "_downloads" / "val" / folder).mkdir(parents=True)
    _png(raw / "_downloads" / "val" / "4_ADH" / "BRACS_30_ADH_1.png", 10, 10, 1)
    _run(raw)                                                        # train only: fine
    with pytest.raises(AdapterError, match="two splits"):
        _run(raw, use=("train", "val"))


# ---- guards ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["test", "previous_versions"])
def test_never_copied_folders_raise_before_anything_is_read(tmp_path, name):
    raw = tmp_path / "raw"
    (raw / "_downloads" / name).mkdir(parents=True)                 # no train folder and no workbook: refused first
    with pytest.raises(AdapterError, match="must never be copied"):
        _run(raw)


@pytest.mark.parametrize("damage,match", [
    ("extra_folder", "expected the class folders"), ("missing_folder", "expected the class folders"),
    ("bad_name", "unexpected entry"), ("code_mismatch", "unexpected entry"), ("part_file", "unexpected entry"),
    ("zero_number", "unexpected entry"), ("duplicate_number", "occurs twice"),
    ("unlisted_wsi", "is not in WSI_Information"),
    ("testing_wsi", "listed under Set 'Testing'"), ("validation_wsi", "listed under Set 'Validation'"),
    ("grey_png", "not 8-bit RGB"), ("not_png", "is not a PNG"), ("no_train", "is missing")])
def test_layout_drift_raises(tmp_path, damage, match):
    rows = [list(r) for r in WSI_ROWS]
    if damage == "unlisted_wsi":
        rows = [r for r in rows if r[0] != "BRACS_20"]
    elif damage == "testing_wsi":
        rows[3][4] = "Testing"
    elif damage == "validation_wsi":
        rows[1][4] = "Validation"
    raw = make_raw(tmp_path, wsi_rows=rows)
    tr = raw / "_downloads" / "train"
    if damage == "extra_folder":
        (tr / "7_XX").mkdir()
    elif damage == "missing_folder":
        (tr / "2_UDH" / "BRACS_11_UDH_1.png").unlink()
        (tr / "2_UDH").rmdir()
    elif damage == "bad_name":
        _png(tr / "0_N" / "BRACS_10_N.png", 8, 8, 5)
    elif damage == "code_mismatch":
        _png(tr / "0_N" / "BRACS_10_PB_9.png", 8, 8, 5)
    elif damage == "part_file":
        (tr / "6_IC" / "BRACS_10_IC_3.png").rename(tr / "6_IC" / "BRACS_10_IC_3.png.part")
    elif damage == "zero_number":
        _png(tr / "0_N" / "BRACS_10_N_0.png", 8, 8, 5)
    elif damage == "duplicate_number":
        _png(tr / "0_N" / "BRACS_20_N_2.png", 8, 8, 5)             # RoI 2 of BRACS_20 is already 4_ADH/..._ADH_2
    elif damage == "grey_png":
        _png(tr / "0_N" / "BRACS_10_N_1.png", 30, 20, 0, mode="L")
    elif damage == "not_png":
        Image.new("RGB", (8, 8)).save(tr / "0_N" / "BRACS_10_N_1.png", format="JPEG")
    elif damage == "no_train":
        import shutil
        shutil.rmtree(tr)
    with pytest.raises(AdapterError, match=match):
        _run(raw)


@pytest.mark.parametrize("args,match", [
    ({"expected_counts": {**COUNTS, "IC": 2}}, "per subtype"), ({"expected_wsis": 5}, "train WSIs"),
    ({"expected_patients": 4}, "train patients"),
    ({"label_values": {**{c: c for c in FOLDERS.values()}, "IC": "XX"}}, "natives")])
def test_count_and_label_guards(tmp_path, args, match):
    raw = make_raw(tmp_path)
    with pytest.raises(AdapterError, match=match):
        _run(raw, **args)


def test_lesion_type_needs_a_complete_mapping(tmp_path):
    raw = make_raw(tmp_path)
    lv = dict(E["lesion_type"]["adapter_args"]["label_values"])
    lv["DCIS"] = lv["IC"] = "AT"                                     # MT no longer reached
    with pytest.raises(AdapterError, match="registry natives"):
        _run(raw, "lesion_type", label_values=lv)


def test_no_usable_split_reads_nothing(tmp_path):
    by, st = _run(tmp_path / "missing_raw", use=("val",))           # nothing exists: nothing is listed or opened
    assert not by and st["skipped_split:train"] == 1


# ---- workbook and PNG header ----------------------------------------------------------------------------------------
def test_wsi_table_reads_the_named_sheet(tmp_path):
    raw = make_raw(tmp_path)
    t = m.wsi_table(raw / "_downloads" / "BRACS.xlsx")
    assert t["BRACS_10"] == ("1", "Training") and t["BRACS_40"] == ("5", "Testing") and len(t) == 7
    rows = m.read_sheet(raw / "_downloads" / "BRACS.xlsx", "WSI_Information")
    assert rows[0]["RoI"] == "3" and "WSI label" in rows[0] and len(rows) == 7    # 'RoI ' stripped; empty rows dropped
    with pytest.raises(AdapterError, match="no sheet"):
        m.read_sheet(raw / "_downloads" / "BRACS.xlsx", "Sheet1")


@pytest.mark.parametrize("bad", [["BRACS_10", 1, 3, "IC", "Train"], ["BRACS_10", "P1", 3, "IC", "Training"],
                                 ["BRACS-10", 1, 3, "IC", "Training"], ["BRACS_11", 9, 1, "UDH", "Training"],
                                 ["BRACS_10", 1.5, 3, "IC", "Training"]])
def test_wsi_table_rejects_bad_rows(tmp_path, bad):
    rows = [list(r) for r in WSI_ROWS]
    rows[0] = bad                                                    # bad Set / patient / name, or a WSI listed twice
    p = tmp_path / "BRACS.xlsx"
    write_workbook(p, {"WSI_Information": [HEADER] + rows})
    with pytest.raises(AdapterError, match="twice" if bad[0] == "BRACS_11" else "unexpected row"):
        m.wsi_table(p)
    write_workbook(p, {"WSI_Information": [["WSI Filename", "Patient", "Set"]] + [r[:2] + r[4:] for r in WSI_ROWS]})
    with pytest.raises(AdapterError, match="lacks the columns"):
        m.wsi_table(p)


def test_png_size_reads_the_header_only(tmp_path):
    p = tmp_path / "a.png"
    _png(p, 37, 11, 0)
    assert m.png_size(p) == (37, 11)
    Image.fromarray(np.zeros((5, 6), np.uint16)).save(tmp_path / "b.png")      # 16-bit grey
    _png(tmp_path / "c.png", 6, 5, 0, mode="RGBA")
    (tmp_path / "d.png").write_bytes(b"\x89PNG")
    for n in ("b.png", "c.png", "d.png"):
        with pytest.raises(AdapterError):
            m.png_size(tmp_path / n)


# ---- registry and fetch_config --------------------------------------------------------------------------------------
def test_registry_entries():
    sub, les = E["subtype"], E["lesion_type"]
    assert [lab["native"] for lab in sub["labels"]] == list(FOLDERS.values())
    assert [lab["native"] for lab in les["labels"]] == ["BT", "AT", "MT"]
    for e in (sub, les):
        a = e["adapter_args"]
        assert e["adapter"] == "custom" and e["source"]["download_group"] == "bracs_roi"
        assert e["split"]["use"] == ["train"] and e["split"]["group_key"] == "patient_id"
        assert a["class_folders"] == FOLDERS and all(f.split("_", 1)[1] == c for f, c in a["class_folders"].items())
        assert a["expected_counts"] == {"N": 357, "PB": 714, "UDH": 389, "FEA": 624, "ADH": 387, "DCIS": 665, "IC": 521}
        assert (a["expected_wsis"], a["expected_patients"]) == (281, 106)
        assert (a["root"], a["table"]) == ("_downloads", "BRACS.xlsx")
        assert a["status"].startswith("WRITTEN 2026-11-27") and "PROPOSED" not in a["status"]
        assert not {"split_from", "group_from", "label_from", "image_glob"} & set(a)   # generic keys, unused here
        assert "3,657 RoIs from 106 patients" in e["split"]["official"]["train"]
    for k in ("root", "table", "class_folders", "expected_counts", "expected_wsis", "expected_patients"):
        assert sub["adapter_args"][k] == les["adapter_args"][k], k          # one layout, one file set for both entries
    assert "label_values" not in sub["adapter_args"]
    assert les["adapter_args"]["label_values"] == GROUP_OF                       # the website's fixed grouping
    per_group = Counter()
    for code, k in sub["adapter_args"]["expected_counts"].items():
        per_group[GROUP_OF[code]] += k
    assert per_group == {"BT": 1460, "AT": 1011, "MT": 1186}
    assert "benign 1,460, atypical 1,011, malignant 1,186" in les["split"]["official"]["train"]


def test_fetch_config_keeps_val_test_and_other_releases_out():
    from data_engine.download import _excluded, _extract_cfg
    cfg = _extract_cfg("bracs_roi")
    assert cfg["manual_reviewed"] is True
    for name in ("test/0_N/BRACS_1_N_1.png", "Region of Interest Set/latest_version/test/6_IC/BRACS_2_IC_1.png",
                 "val/1_PB/BRACS_3_PB_1.png", "Region of Interest Set/latest_version/val/1_PB/BRACS_3_PB_1.png",
                 "Region of Interest Set/previous_versions/Version1_MedIA/train/x.png", "BRACS_264.svs",
                 "BRACS_264.qpdata"):
        assert _excluded(name, cfg["exclude"]), name
    for name in ("train/0_N/BRACS_1003675_N_1.png", "BRACS.xlsx", "latest_version/train/5_DCIS/BRACS_1238_DCIS_15.png"):
        assert not _excluded(name, cfg["exclude"]), name


# ---- real data (skipped when the drop is not on disk) ---------------------------------------------------------------
@pytest.mark.skipif(not (REAL_RAW / "_downloads" / "train").is_dir(), reason="BRACS RoI drop not on disk")
def test_real_drop():
    out = {}
    for kind in ("subtype", "lesion_type"):
        st = Counter()
        recs = list(iter_dataset(E[kind], REAL_RAW, None, st, source="raw"))
        out[kind] = {r["relpath"]: r for r in recs}
        assert len(recs) == 3657 and {r["official_split"] for r in recs} == {"train"}
        assert (st["wsis:train"], st["patients:train"], st["long_side:<=1280"]) == (281, 106, 1105)
        assert not st.get("invalid_records")
    sub, les = out["subtype"], out["lesion_type"]
    assert Counter(r["labels"][0] for r in sub.values()) == E["subtype"]["adapter_args"]["expected_counts"]
    assert Counter(r["labels"][0] for r in les.values()) == {"BT": 1460, "AT": 1011, "MT": 1186}
    assert all((les[k]["group"], les[k]["split"]) == (r["group"], r["split"]) for k, r in sub.items())
    hold = {r["group"] for r in sub.values() if r["split"] == "holdout"}
    assert hold == {"29", "64", "135", "144", "181"} and sum(r["split"] == "holdout" for r in sub.values()) == 230
    # the 4 UDH RoIs that the distribution sheet books under BRACS_1771 (patient 103): file names say BRACS_1667
    udh = [r for r in sub.values() if r["wsi"] == "BRACS_1667" and r["subtype"] == "UDH"]
    assert sorted(r["roi"] for r in udh) == [1, 2, 3, 5] and {r["group"] for r in udh} == {"74"}
    big = sub["_downloads/train/1_PB/BRACS_1003672_PB_1.png"]
    assert big["size"] == [17611, 9842] and json.dumps(big)
