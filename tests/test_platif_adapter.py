"""PlaTiF adapter (platif_schatzker, platif_tibia): records through the core on a synthetic MAT-file release (one struct per
patient with im0, im1, ... and an optional Coronal_CT) and a synthetic patient table (.xlsx with the release's header),
the knee crop around the labelled tibia (bilateral films stored once per knee), the largest-piece tibia mask and its box,
the mask-shape skip, the spreadsheet rules of the Schatzker entry (relabel to the table's type, drop the other knee,
unlisted disagreements and same-film copies that both carry a one-sided fracture raise, stale lists raise), the guards
(labels, fields, files, folders, duplicate ids), one holdout for both label spaces, the member-review rules, the registry
entries and ledger rows (decision state), and - when on disk - the real patient table, the real member lists and the
compact caches against the verified counts."""
import copy
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image
from scipy.io import savemat

from data_engine.adapters.core import AdapterError, compact_root, iter_dataset
from data_engine.adapters.custom import platif as pt
from data_engine.download import _excluded, _extract_cfg, raw_dir
from data_engine.registry.ledger import DATASETS, assert_dataset_approved, load_ledger, terms_hash

SCH = yaml.safe_load((DATASETS / "platif_schatzker.yaml").read_text())
TIB = yaml.safe_load((DATASETS / "platif_tibia.yaml").read_text())
REAL = raw_dir(SCH)
H, W = 400, 600
SHEET = "_downloads/meta.xlsx"
NS = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'


def film(seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).uniform(0.1, 0.9, (H, W))


def tibia(x0: int, x1: int, y0: int = 150, speck: bool = False) -> np.ndarray:
    bw = np.zeros((H, W), np.uint8)
    bw[y0:H, x0:x1] = 1                                    # the plateau at row y0, the shaft down to the film's edge
    if speck:
        bw[60:63, x0 + 50:x0 + 53] = 1                     # a 9-px speck above the plateau, inside the knee crop
    return bw


def rad(img: np.ndarray, bw: np.ndarray, label: str) -> dict:
    return {"OriginalImage": img, "BW": bw, "maskedImage": img * bw if bw.shape == img.shape else img, "label": label}


def write_patient(raw: Path, part: int, pid: str, rads: list[dict], ct: bool = False, extra: dict | None = None) -> None:
    s = {f"im{i}": r for i, r in enumerate(rads)}
    if ct:
        s["Coronal_CT"] = np.random.default_rng(1).uniform(0, 1, (64, 64))
    s.update(extra or {})
    d = raw / f"Patient Data_Part {part}"
    d.mkdir(parents=True, exist_ok=True)
    savemat(d / f"Patient_ID_{pid}.mat", {f"Patient_ID_{pid}": s})


def write_sheet(raw: Path, rows: list[tuple[str, str, str]], header_i: str = "Fracture Type of  Schatzker Classification"
                ) -> None:
    """A minimal .xlsx like the release's patient table: header row (A No., B Patient ID, I type, J side), one row per
    (pid, type, side) with the id as a number and the texts as shared strings, then a formatted empty row."""
    strings: list[str] = []

    def s(text: str) -> str:
        if text not in strings:
            strings.append(text)
        return f'<v>{strings.index(text)}</v>'

    head = {"A": "No.", "B": "Patient ID", "I": header_i, "J": "Fracture of the Right (R) or Left (L) Tibia"}
    xr = ['<row r="1">' + "".join(f'<c r="{c}1" t="s">{s(t)}</c>' for c, t in head.items()) + "</row>"]
    for i, (pid, typ, side) in enumerate(rows, start=2):
        xr.append(f'<row r="{i}"><c r="A{i}"><v>{i - 1}</v></c><c r="B{i}"><v>{int(pid)}</v></c>'
                  f'<c r="I{i}" t="s">{s(typ)}</c><c r="J{i}" t="s">{s(side)}</c></row>')
    xr.append(f'<row r="{len(rows) + 2}"/>')
    (raw / "_downloads").mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(raw / SHEET, "w") as z:
        z.writestr("xl/worksheets/sheet1.xml", f"<worksheet {NS}><sheetData>{''.join(xr)}</sheetData></worksheet>")
        z.writestr("xl/sharedStrings.xml", f"<sst {NS}>" + "".join(f"<si><t>{t}</t></si>" for t in strings) + "</sst>")


BASE_ROWS = [("001", "Type 1", "L"), ("003", "Type 6", "R"), ("097", "Type 2", "L")]


def make_raw(tmp: Path, rows: list | None = None) -> Path:
    raw = tmp / "raw"
    img = film(0)
    write_patient(raw, 1, "001", [rad(img, tibia(100, 220), "1"), rad(img, tibia(380, 500), "7")], ct=True)  # bilateral
    write_patient(raw, 1, "003", [rad(film(3), tibia(250, 370, speck=True), "6")])
    write_patient(raw, 2, "097", [rad(film(4), tibia(200, 320), "2"),
                                  rad(film(5), tibia(200, 320)[:-10], "2")])                 # BW of another shape
    write_sheet(raw, BASE_ROWS if rows is None else rows)
    return raw


def entry(base: dict, **over) -> dict:
    e = copy.deepcopy(base)
    a = e["adapter_args"]
    a.update({"workers": 1, "holdout_frac": 0.0, "min_crop_px": 64})                  # synthetic films are small
    if a["mode"] == "schatzker":
        a.update({"label_sheet": SHEET, "sheet_relabel": {}, "other_knee": {}})      # the real lists name real patients
    a.update(over)
    return e


def run(base: dict, raw: Path, tmp: Path, **over):
    st = Counter()
    return list(iter_dataset(entry(base, **over), raw, tmp / "w", st, source="raw")), st


def test_schatzker_records_are_knee_crops(tmp_path):
    raw = make_raw(tmp_path)
    recs, st = run(SCH, raw, tmp_path)
    assert st["radiographs"] == 5 and st["skip:mask_shape"] == 1 and st["patients:train"] == 3
    assert st["film_copy_pairs"] == 1 and not st["skip:other_knee"]                 # 001's bilateral film, types 1 and 7
    assert [(r["relpath"], r["labels"], r["group"]) for r in recs] == [
        ("Patient Data_Part 1/Patient_ID_001.mat#im0", ["1"], "001"),
        ("Patient Data_Part 1/Patient_ID_001.mat#im1", ["7"], "001"),
        ("Patient Data_Part 1/Patient_ID_003.mat#im0", ["6"], "003"),
        ("Patient Data_Part 2/Patient_ID_097.mat#im0", ["2"], "097")]
    a = SCH["adapter_args"]
    for r in recs:
        x0, y0, cw, ch = r["crop"]
        assert r["official_split"] == "train" and not r["boxes"] and r["mask"] is None
        assert Image.open(r["image"]).size == (cw, ch) == tuple(r["size"]) and r["source_size"] == [W, H]
        assert y0 == max(0, round(150 - a["crop_above"] * 120)) and y0 + ch == min(H, round(150 + a["crop_below"] * 120))
    left, right = recs[0]["crop"], recs[1]["crop"]               # each crop holds its own knee and not the other
    assert left[0] + left[2] <= 380 and right[0] >= 220
    assert left[0] <= 100 and left[0] + left[2] >= 220 and right[0] <= 380 and right[0] + right[2] >= 500


def test_crop_pixels_are_the_film(tmp_path):
    raw = make_raw(tmp_path)
    recs, _ = run(SCH, raw, tmp_path)
    r = recs[2]
    x0, y0, cw, ch = r["crop"]
    want = (np.clip(film(3)[y0:y0 + ch, x0:x0 + cw], 0, 1) * 255).round().astype(np.uint8)
    assert np.array_equal(np.asarray(Image.open(r["image"])), want)


def test_tibia_records_mask_the_largest_piece(tmp_path):
    raw = make_raw(tmp_path)
    recs, st = run(TIB, raw, tmp_path)
    assert len(recs) == 4 and st["speck_px"] == 9 and st["label:tibia"] == 4
    for r in recs:
        m = np.asarray(Image.open(r["mask"]))
        x0, y0, cw, ch = r["crop"]
        assert m.shape == (ch, cw) and set(np.unique(m).tolist()) == {0, 1}
        assert r["mask_values"] == {"1": "tibia"} and r["mask_labels"] == ["tibia"] == r["box_labels"]
        ys, xs = np.nonzero(m)
        assert r["boxes"] == [[float(xs.min()), float(ys.min()), float(np.ptp(xs) + 1), float(np.ptp(ys) + 1)]]
        assert not r["detection_ok"] and "schatzker" not in r                    # no .mat type rides along
    r = recs[2]                                                  # the speck lies inside the crop but not in the mask
    x0, y0, _, _ = r["crop"]
    assert y0 <= 60 and x0 <= 300
    assert int(np.asarray(Image.open(r["mask"])).sum()) == int(tibia(250, 370)[y0:y0 + r["size"][1], x0:x0 + r["size"][0]].sum())


def test_both_entries_share_records_groups_and_holdout(tmp_path):
    raw = make_raw(tmp_path)
    a, _ = run(SCH, raw, tmp_path / "a", holdout_frac=0.5)
    b, _ = run(TIB, raw, tmp_path / "b", holdout_frac=0.5)
    key = [(r["relpath"], r["group"], r["split"], r["crop"]) for r in a]
    assert key == [(r["relpath"], r["group"], r["split"], r["crop"]) for r in b]
    assert {r["group"]: r["split"] for r in a} == {r["group"]: r["split"] for r in b}


def test_sheet_relabel_takes_the_tables_type(tmp_path):
    raw = make_raw(tmp_path, BASE_ROWS + [("005", "Type 4", "R")])
    write_patient(raw, 1, "005", [rad(film(6), tibia(150, 270), "1"), rad(film(7), tibia(160, 280), "1")])
    with pytest.raises(AdapterError, match="disagrees with the spreadsheet"):
        run(SCH, raw, tmp_path)
    recs, st = run(SCH, raw, tmp_path, sheet_relabel={"005/im0": ["1", "4"], "005/im1": ["1", "4"]})
    assert [r["labels"] for r in recs if r["group"] == "005"] == [["4"], ["4"]] and st["sheet_relabel:1->4"] == 2
    tib, _ = run(TIB, raw, tmp_path)                             # the mask entry never reads labels
    assert [r["relpath"] for r in tib if r["group"] == "005"] == [r["relpath"] for r in recs if r["group"] == "005"]


def test_other_knee_is_dropped_from_schatzker_only(tmp_path):
    raw = make_raw(tmp_path, BASE_ROWS + [("006", "Type 3", "L")])
    write_patient(raw, 1, "006", [rad(film(8), tibia(150, 270), "3"), rad(film(9), tibia(300, 420), "3")])
    recs, st = run(SCH, raw, tmp_path, other_knee={"006/im1": "R marker on the film; table Type 3 L"})
    assert [r["relpath"].split("#")[1] for r in recs if r["group"] == "006"] == ["im0"] and st["skip:other_knee"] == 1
    tib, _ = run(TIB, raw, tmp_path)
    assert [r["relpath"].split("#")[1] for r in tib if r["group"] == "006"] == ["im0", "im1"]


def test_same_film_copies_with_one_sided_fracture_raise(tmp_path):
    img = film(10)
    raw = make_raw(tmp_path, BASE_ROWS + [("007", "Type 6", "R")])
    write_patient(raw, 1, "007", [rad(img, tibia(100, 220), "6"), rad(img, tibia(380, 500), "6")])
    with pytest.raises(AdapterError, match="copies of one film"):
        run(SCH, raw, tmp_path)
    recs, st = run(SCH, raw, tmp_path, other_knee={"007/im1": "bilateral film copy of the left knee"})
    assert [r["relpath"].split("#")[1] for r in recs if r["group"] == "007"] == ["im0"] and st["film_copy_pairs"] == 2
    write_sheet(raw, BASE_ROWS + [("007", "Type 6", "R and L")])                     # both knees fractured: both kept
    recs, _ = run(SCH, raw, tmp_path)
    assert [r["labels"] for r in recs if r["group"] == "007"] == [["6"], ["6"]]


def test_normal_patients_keep_only_label_7(tmp_path):
    raw = make_raw(tmp_path, [("001", "Type 1", "L"), ("003", "Normal", "R"), ("097", "Type 2", "L")])
    with pytest.raises(AdapterError, match="disagrees with the spreadsheet"):
        run(SCH, raw, tmp_path)


@pytest.mark.parametrize("over,match", [
    ({"sheet_relabel": {"999/im0": ["1", "4"]}}, "not in the release"),
    ({"other_knee": {"003/im5": "x"}}, "not in the release"),
    ({"sheet_relabel": {"003/im0": ["1", "6"]}}, "has .mat label"),                  # 003 im0 is '6' in the file
    ({"sheet_relabel": {"003/im0": ["6", "2"]}}, "has .mat label"),                  # the table says Type 6, not 2
    ({"other_knee": {"001/im1": "x"}}, "listed as the other knee"),                  # a '7' copy is no fracture
    ({"sheet_relabel": {"003/im0": ["6", "9"]}}, "sheet_relabel entry"),
    ({"other_knee": {"3/im0": "x"}}, "other_knee entry"),
    ({"sheet_relabel": {"097/im0": ["2", "2"]}, "other_knee": {"097/im0": "x"}}, "listed both"),
    ({"label_sheet": None}, "needs adapter_args.label_sheet")])
def test_stale_or_malformed_lists_raise(tmp_path, over, match):
    raw = make_raw(tmp_path)
    with pytest.raises(AdapterError, match=re.escape(match)):
        run(SCH, raw, tmp_path, **over)


def test_sheet_guards(tmp_path):
    raw = make_raw(tmp_path, BASE_ROWS[:2])                       # no row for 097
    with pytest.raises(AdapterError, match="has no row"):
        run(SCH, raw, tmp_path)
    write_sheet(raw, BASE_ROWS, header_i="Diagnosis")
    with pytest.raises(AdapterError, match="unexpected header"):
        run(SCH, raw, tmp_path)
    write_sheet(raw, BASE_ROWS + [("010", "Type 7", "R")])
    with pytest.raises(AdapterError, match="unreadable row"):
        run(SCH, raw, tmp_path)
    write_sheet(raw, BASE_ROWS + [("010", "Type 1", "both")])
    with pytest.raises(AdapterError, match="side"):
        run(SCH, raw, tmp_path)
    write_sheet(raw, BASE_ROWS + [("001", "Type 1", "L")])
    with pytest.raises(AdapterError, match="listed twice"):
        run(SCH, raw, tmp_path)


def test_read_sheet_values(tmp_path):
    raw = make_raw(tmp_path, BASE_ROWS + [("280", "Normal", "R and L")])
    assert pt.read_sheet(raw / SHEET) == {"001": ("1", "L"), "003": ("6", "R"), "097": ("2", "L"), "280": ("7", "R and L")}


def test_small_crops_are_skipped(tmp_path):
    raw = make_raw(tmp_path)
    recs, st = run(SCH, raw, tmp_path, min_crop_px=SCH["adapter_args"]["min_crop_px"])   # 256: every synthetic crop is narrower
    assert not recs and st["skip:small_crop"] == 4 and st["skip:mask_shape"] == 1


def test_knee_crop_rules():
    m = np.zeros((100, 200), bool)
    m[40:100, 50:90] = True                                      # 40 px wide
    assert pt.knee_crop(m, 0.5, 1.0, 1.5) == [30, 0, 80, 100]    # rows: 40 - 40 -> 0, min(100, 40 + 60)
    assert pt.knee_crop(m, 0.0, 0.5, 0.5) == [50, 20, 40, 40]    # stops 0.5 x width under the top row
    m2 = np.zeros((100, 200), bool)
    m2[10:30, 0:20] = True
    assert pt.knee_crop(m2, 1.0, 1.0, 5.0) == [0, 0, 40, 30]     # kept inside the image; the mask's last row ends it


@pytest.mark.parametrize("damage,match", [
    ("label", "not a registry native"), ("field", "fields"), ("bw", "not binary"), ("stranger", "unexpected file"),
    ("folder", "unexpected folder"), ("twice", "in two parts")])
def test_guards_raise(tmp_path, damage, match):
    raw = make_raw(tmp_path, BASE_ROWS + [("005", "Type 1", "R")])
    img = film(9)
    if damage == "label":
        write_patient(raw, 1, "005", [rad(img, tibia(100, 220), "8")])
    elif damage == "field":
        write_patient(raw, 1, "005", [rad(img, tibia(100, 220), "1")], extra={"notes": np.zeros(3)})
    elif damage == "bw":
        write_patient(raw, 1, "005", [rad(img, tibia(100, 220) * 2, "1")])
    elif damage == "stranger":
        (raw / "Patient Data_Part 1" / "readme.txt").write_text("x")
    elif damage == "folder":
        (raw / "Extra").mkdir()
    else:
        write_patient(raw, 3, "001", [rad(img, tibia(100, 220), "1")])
    with pytest.raises(AdapterError, match=match):
        run(SCH, raw, tmp_path)


def test_mode_and_native_guards(tmp_path):
    raw = make_raw(tmp_path)
    with pytest.raises(AdapterError, match="mode"):
        run(SCH, raw, tmp_path, mode="other")
    with pytest.raises(AdapterError, match="schatzker_values"):
        run(SCH, raw, tmp_path, schatzker_values=["1", "2"])


def test_member_rules():
    cfg = _extract_cfg("platif")
    assert cfg["manual_reviewed"] is True
    assert not _excluded("Patient Data_Part 1/Patient_ID_001.mat", cfg["exclude"])
    for n in ("test/Patient_ID_001.mat", "Patient Data_Test/x.mat", "val/x.mat", "__MACOSX/._x", ".DS_Store"):
        assert _excluded(n, cfg["exclude"]), n


@pytest.mark.skipif(not (REAL / "_downloads" / "Patient Data_Part 1.zip.members.txt").is_file(),
                    reason="member lists not on disk")
def test_real_member_lists_match_the_review():
    ids = []
    for i in range(1, 6):
        rows = [ln.split("\t") for ln in (REAL / "_downloads" / f"Patient Data_Part {i}.zip.members.txt").read_text()
                .splitlines() if not ln.startswith("#")]
        assert rows and all(st == "keep" for st, _, _ in rows)
        for _, _, n in rows:
            m = re.fullmatch(rf"Patient Data_Part {i}/Patient_ID_(\d{{3}})\.mat", n)
            assert m, n
            ids.append(m.group(1))
    assert len(ids) == len(set(ids)) == 186


@pytest.mark.skipif(not (REAL / SCH["adapter_args"]["label_sheet"]).is_file(), reason="patient table not on disk")
def test_real_patient_table_is_table_1_and_matches_the_lists():
    sheet = pt.read_sheet(REAL / SCH["adapter_args"]["label_sheet"])
    assert len(sheet) == 186
    assert Counter(t for t, _ in sheet.values()) == {"1": 27, "2": 34, "3": 12, "4": 11, "5": 12, "6": 32, "7": 58}
    a = SCH["adapter_args"]
    for k, (mat, new) in a["sheet_relabel"].items():
        assert sheet[k[:3]][0] == new != mat
    for k in a["other_knee"]:
        typ, side = sheet[k[:3]]
        assert typ != "7" and side in ("R", "L")
    assert len(a["sheet_relabel"]) == 8 and len(a["other_knee"]) == 17 and not set(a["sheet_relabel"]) & set(a["other_knee"])
    assert sheet["090"] == ("5", "L") and a["other_knee"]["090/im1"].startswith("side not established")   # 16 other knees + 090 im1
    assert "090/im0" not in a["other_knee"] and "090/im2" not in a["other_knee"]       # the left knee keeps its type V films


def test_registry_entries_and_ledger_rows():
    for e, mode in ((SCH, "schatzker"), (TIB, "tibia")):
        a = e["adapter_args"]
        assert e["adapter"] == "custom" and e["source"]["download_group"] == "platif" and a["mode"] == mode
        assert e["license"]["tier"] == "A" and e["license"]["terms"].startswith("CC BY 4.0")
        refs = {r["filename"]: (r["bytes"], r["md5"]) for r in e["source"]["download"]}
        assert sum(b for b, _ in refs.values()) == 6045594824 and len(refs) == 6
        assert refs["Patient Data_Part 1.zip"] == (1194173297, "e56e8b59cae71151bf3be7d757aefc6c")
        row = load_ledger()[e["id"]]                         # the decision state, not who stamped it or when
        assert row["status"] in ("approved", "pending") and row["tier"] == "A" and row["license_terms"].startswith("CC BY 4.0")
        assert row["terms_hash"] == terms_hash(e)
        if row["status"] == "approved":
            assert_dataset_approved(e["id"])
    assert set(SCH["adapter_args"]["schatzker_values"]) == {lab["native"] for lab in SCH["labels"]}
    assert SCH["adapter_args"]["label_sheet"].endswith("Tibial Plateau Fracture Metadata.xlsx")
    assert any(r["filename"] == "Tibial Plateau Fracture Metadata.xlsx" for r in SCH["source"]["download"])
    assert [lab["native"] for lab in TIB["labels"]] == ["tibia"]
    shared = ("crop_side", "crop_above", "crop_below", "min_crop_px")
    assert {k: SCH["adapter_args"][k] for k in shared} == {k: TIB["adapter_args"][k] for k in shared}


@pytest.mark.parametrize("e", [SCH, TIB], ids=["schatzker", "tibia"])
def test_real_cache_matches_verified_counts(e):
    path = compact_root() / e["id"] / "records.jsonl"
    if not path.is_file():
        pytest.skip("cache not built")
    recs = [json.loads(x) for x in path.read_text().splitlines()]
    vc = e["adapter_args"]["verified_counts"]
    splits, groups, per_class = Counter(), defaultdict(set), defaultdict(Counter)
    for r in recs:
        splits[r["split"]] += 1
        groups[r["split"]].add(r["group"])
        for n in (r["labels"] if e is SCH else r["mask_labels"]):
            per_class[n][r["split"]] += 1
        assert r["official_split"] == "train"
    assert dict(splits) == vc["records"] and {k: len(v) for k, v in groups.items()} == vc["groups"]
    assert {k: dict(v) for k, v in per_class.items()} == vc["per_class"]
    assert not groups["train"] & groups["holdout"]
    if e is SCH:                                                 # the other knees are gone, the relabelled ones carry the table's type
        have = {r["relpath"].split("Patient_ID_")[1].replace(".mat#", "/"): r["labels"][0] for r in recs}
        assert not set(e["adapter_args"]["other_knee"]) & set(have)
        assert all(have[k] == new for k, (_, new) in e["adapter_args"]["sheet_relabel"].items())
