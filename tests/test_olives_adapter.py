import csv
import io
import zipfile
from collections import Counter
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pytest
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom import olives as m

DEPTHS = {"TREX DME": 6, "Prime_FULL": 5}
BIOMARKERS = ["IR HRF", "Partially attached vitreous face", "Fully attached vitreous face"]
HEADER = [m.PATH_COL, m.SCAN_COL] + BIOMARKERS + ["Eye_ID", "BCVA", "CST", m.PATIENT_COL]
LABEL_TABLE = "OLIVES_Dataset_Labels/ml_centric_labels/Biomarker_Clinical_Data_Images.csv"
ALL_TABLE = "OLIVES_Dataset_Labels/ml_centric_labels/Clinical_Data_Images.xlsx"
ARCHIVES = {"TREX DME": {"zip": "OLIVES/TREX_DME.zip", "root": "TREX DME/"},
            "Prime_FULL": {"zip": "OLIVES/Prime_FULL.zip", "root": "Prime_FULL/"}}


# ---- pure helpers --------------------------------------------------------------------------------------------------
def test_parse_path_trex_and_prime():
    p = m.parse_path("/TREX DME/GILA/0201GOD/V1/OD/TREXJ_000000.tif", DEPTHS)
    assert (p.trial, p.eye_dir, p.visit, p.eye, p.name) == ("TREX DME", "TREX DME/GILA/0201GOD", "V1", "OD",
                                                            "TREXJ_000000.tif")
    assert p.visit_dir == "TREX DME/GILA/0201GOD/V1/OD" and p.relpath == "TREX DME/GILA/0201GOD/V1/OD/TREXJ_000000.tif"
    q = m.parse_path("/Prime_FULL/01-040/W104/OS/11.tif", DEPTHS)
    assert (q.eye_dir, q.visit, q.eye, q.name) == ("Prime_FULL/01-040", "W104", "OS", "11.tif")
    assert q.eye_key == ("Prime_FULL/01-040", "OS")
    for bad in ("/Other/01-040/W0/OD/1.tif", "/Prime_FULL/A/01-040/W0/OD/1.tif", "/TREX DME/0201GOD/V1/OD/1.tif",
                "/Prime_FULL/01-040/X1/OD/1.tif", "/Prime_FULL/01-040/W1/OU/1.tif", "/Prime_FULL//W1/OD/1.tif",
                "/TREX DME/GILA/0243GOD/V13/OD 2/fundus_OD 2_V13.tif"):
        with pytest.raises(AdapterError):
            m.parse_path(bad, DEPTHS)


def test_visit_number_and_first_visits_are_numeric():
    assert m.visit_number("V1") == 1 and m.visit_number("W104") == 104 and m.visit_number("W0") == 0
    with pytest.raises(AdapterError):
        m.visit_number("Visit1")
    paths = [m.parse_path(f"/TREX DME/GILA/0201GOD/{v}/OD/a.tif", DEPTHS) for v in ("V10", "V2", "V12")] + \
        [m.parse_path(f"/Prime_FULL/01-040/{v}/OD/1.tif", DEPTHS) for v in ("W104", "W0")]
    assert m.first_visits(paths) == {("TREX DME/GILA/0201GOD", "OD"): "V2", ("Prime_FULL/01-040", "OD"): "W0"}


def test_patient_key_normalises_float_cells():
    assert m.patient_key("61") == m.patient_key("61.0") == m.patient_key(" 61 ") == m.patient_key(61.0) == "61"
    for bad in ("", "abc", "61.5", "-1"):
        with pytest.raises(AdapterError):
            m.patient_key(bad)


def test_eye_patients_rejects_two_patients_for_one_eye():
    a = m.parse_path("/Prime_FULL/01-040/W0/OD/1.tif", DEPTHS)
    b = m.parse_path("/Prime_FULL/01-040/W4/OD/2.tif", DEPTHS)
    assert m.eye_patients([(a, "61"), (b, "61")], "t") == {("Prime_FULL/01-040", "OD"): "61"}
    with pytest.raises(AdapterError, match="Patient_IDs"):
        m.eye_patients([(a, "61"), (b, "62")], "t")


def test_biomarker_label_values_blanks_and_exclusive_conflicts():
    values = {"1": "present", "0": "absent"}
    col, other = "Fully attached vitreous face", "Partially attached vitreous face"
    assert m.biomarker_label({col: "1", other: "0"}, col, values, [other]) == ("present", None)
    assert m.biomarker_label({col: "0", other: "1"}, col, values, [other]) == ("absent", None)
    assert m.biomarker_label({col: " 1 ", other: ""}, col, values, [other]) == ("present", None)
    assert m.biomarker_label({col: "1", other: "1"}, col, values, [other]) == (None, "skip:exclusive_with_conflict")
    assert m.biomarker_label({col: "1", other: "1"}, col, values) == ("present", None)
    assert m.biomarker_label({col: "", other: "0"}, col, values, [other]) == (None, "skip:label_value:blank")
    assert m.biomarker_label({col: "1.0"}, col, values) == (None, "skip:label_value:1.0")


def test_read_csv_table_strips_bom_and_spaces(tmp_path):
    p = tmp_path / "t.csv"
    p.write_bytes("﻿a ,b\n 1, x \n".encode())
    assert m.read_csv_table(p) == [{"a": "1", "b": "x"}]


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
    p = tmp_path / "t.xlsx"
    write_xlsx(p, [["File_Path", "Patient_ID"], ["/Prime_FULL/01-040/W0/OD/0.tif", 61], ["/x", 61.0]])
    assert m.read_xlsx(p) == [{"File_Path": "/Prime_FULL/01-040/W0/OD/0.tif", "Patient_ID": "61"},
                              {"File_Path": "/x", "Patient_ID": "61.0"}]


# ---- image storage -------------------------------------------------------------------------------------------------
def _img(shade: int, size=(8, 6), tag: tuple[int, int] | None = None, fmt: str = "TIFF", mode: str = "L") -> bytes:
    im = Image.new(mode, size, shade if mode == "L" else (shade,) * 3)
    if tag is not None:                                   # unique pixels per (volume, scan)
        im.putpixel((0, 0), tag[0] if mode == "L" else (tag[0],) * 3)
        im.putpixel((1, 0), tag[1] if mode == "L" else (tag[1],) * 3)
    buf = io.BytesIO()
    im.save(buf, format=fmt)
    return buf.getvalue()


def _pixels(data_or_path) -> np.ndarray:
    src = io.BytesIO(data_or_path) if isinstance(data_or_path, bytes) else data_or_path
    with Image.open(src) as im:
        return np.asarray(im)


def test_derived_name_keeps_jpeg_and_png_and_renames_tiff():
    assert m.derived_name("TREX DME/A/B/V1/OD/TREXJ_000000.tif") == "TREX DME/A/B/V1/OD/TREXJ_000000.tif.png"
    assert m.derived_name("Prime_FULL/01-001/W0/OD/fundus_OD_W0.TIF") == "Prime_FULL/01-001/W0/OD/fundus_OD_W0.TIF.png"
    assert m.derived_name("TREX DME/A/B/V1/OD/TREX_DME_000000.jpg") == "TREX DME/A/B/V1/OD/TREX_DME_000000.jpg"
    assert m.derived_name("Prime_FULL/01-001/W0/OD/0.png") == "Prime_FULL/01-001/W0/OD/0.png"


def test_store_member_tiff_to_lossless_png_and_byte_copies(tmp_path):
    tif = _img(77, tag=(3, 250))
    out = tmp_path / "a" / "x.tif.png"
    m.store_member(tif, out, to_png=True)
    with Image.open(out) as im:
        assert im.format == "PNG" and im.mode == "L"
    assert np.array_equal(_pixels(out), _pixels(tif))
    for fmt, name in (("JPEG", "y.jpg"), ("PNG", "z.png")):
        data = _img(90, fmt=fmt)
        m.store_member(data, tmp_path / name, to_png=False)
        assert (tmp_path / name).read_bytes() == data
    assert not list(tmp_path.rglob("*.tmp"))
    frames = io.BytesIO()
    Image.new("L", (4, 4), 1).save(frames, format="TIFF", save_all=True, append_images=[Image.new("L", (4, 4), 2)])
    with pytest.raises(AdapterError, match="frames"):
        m.store_member(frames.getvalue(), tmp_path / "multi.tif.png", to_png=True)
    assert not (tmp_path / "multi.tif.png").exists() and not list(tmp_path.rglob("*.tmp"))


# ---- synthetic OLIVES tree -----------------------------------------------------------------------------------------
# labelled volumes (table Visit/Eye folder, patient, B-scan format): one PNG and one JPEG volume as in the real archives
VOLUMES = [("TREX DME/GILA/0201GOD/V1/OD", 201, "TIFF"), ("TREX DME/GILA/0201GOD/V12/OD", 201, "TIFF"),
           ("TREX DME/TREX/0201TOS/V1/OS", 201, "TIFF"), ("TREX DME/TREX/0201TOS/V3/OS", 201, "JPEG"),
           ("Prime_FULL/01-040/W0/OD", 61, "PNG"), ("Prime_FULL/01-040/W104/OD", 61, "TIFF")]
EXT = {"TIFF": "tif", "JPEG": "jpg", "PNG": "png"}


def _bscan_name(visit_dir: str, i: int, fmt: str) -> str:
    stem = (f"TREX_DME_{i:06d}" if fmt == "JPEG" else f"TREXJ_{i:06d}") if visit_dir.startswith("TREX") else f"{i}"
    return f"{stem}.{EXT[fmt]}"


def make_tree(raw: Path, drop: str | None = None, fellow: tuple[str, ...] = (), xlsx_pid: dict | None = None) -> dict:
    """The synthetic archives, tables and (returned) member bytes. `drop` leaves one member out of its archive;
    `fellow` volumes are graded in the biomarker table but missing from the all-scans table (like PRIME patient 79's
    OD); `xlsx_pid` overrides the all-scans Patient_ID of some volumes."""
    members: dict[str, dict[str, bytes]] = {"TREX DME": {}, "Prime_FULL": {}}
    rows, xrows = [], [["File_Path", "BCVA", "CST", "Eye_ID", "Patient_ID"]]
    for k, (vd, pid, fmt) in enumerate(VOLUMES):
        trial = vd.split("/")[0]
        for i in range(m.SCANS):
            name = _bscan_name(vd, i, fmt)
            members[trial][f"{vd}/{name}"] = _img(50, tag=(k, i), fmt=fmt)
            scan = i + 1
            hrf = "" if (k == 0 and scan == 2) else str(scan % 2)
            pavf, favf = ("1", "1") if (k == 1 and scan == 3) else \
                ("1" if scan % 3 == 0 else "0", "0" if scan % 3 == 0 else "1")
            rows.append([f"/{vd}/{name}", scan, hrf, pavf, favf, k + 1, 70, 300, f"{pid}.0" if k == 5 else pid])
            if vd not in fellow:
                xrows.append([f"/{vd}/{name}", 70, 300, k + 1, (xlsx_pid or {}).get(vd, pid)])
        eye, visit = vd.split("/")[-1], vd.split("/")[-2]
        if trial == "TREX DME":
            fundus = _img(200) if vd.endswith("V12/OD") else _img(100 + k)       # V12/OD repeats V1/OD's bytes
            members[trial][f"{vd}/fundus_{eye}_{visit}.tif"] = fundus
            members[trial][f"{vd}/TREXJ_001.tif"] = _img(1, mode="RGB")          # RGB copy in the real data; never used
        elif visit == "W104":
            members[trial][f"{vd}/fundus_{eye}_{visit}.tif"] = _img(120)
            members[trial][f"{vd}/fundus_{visit}.tif"] = _img(120, mode="RGB")   # RGB re-encoding; never used
        # Prime W0/OD has no fundus image (counted as skip:fundus_images_in_folder:0)
    members["TREX DME"]["TREX DME/GILA/0201GOD/V1/OD/fundus_OD_V1.tif"] = _img(200)
    # an unlabelled visit of a labelled eye (listed in the all-scans table), a fellow-eye folder and a repeat
    # acquisition folder (both listed nowhere)
    for name in ("TREXJ_000000.tif", "fundus_OD_V5.tif"):
        members["TREX DME"][f"TREX DME/GILA/0201GOD/V5/OD/{name}"] = _img(150)
    xrows.append(["/TREX DME/GILA/0201GOD/V5/OD/TREXJ_000000.tif", 70, 300, 1, 201])
    members["TREX DME"]["TREX DME/GILA/0201GOD/V1/OS/fundus_OS_V1.tif"] = _img(160)
    members["TREX DME"]["TREX DME/GILA/0201GOD/V12/OD 2/fundus_OD 2_V12.tif"] = _img(170)
    (raw / "OLIVES").mkdir(parents=True)
    for trial, spec in ARCHIVES.items():
        with zipfile.ZipFile(raw / spec["zip"], "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr(spec["root"], b"")
            for name, data in members[trial].items():
                if name != drop:
                    z.writestr(name, data)
            z.writestr(f"{spec['root']}sequence_1.npy", b"\x93NUMPY")
    t = raw / LABEL_TABLE
    t.parent.mkdir(parents=True)
    with open(t, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        w.writerows(rows)
    write_xlsx(raw / ALL_TABLE, xrows)
    return {name: data for tm in members.values() for name, data in tm.items()}


def entry(mode: str, **args) -> dict:
    natives = {"biomarker": ["present", "absent"]}.get(mode, ["DR", "DME"])
    base = {"mode": mode, "label_table": LABEL_TABLE, "all_scans_table": ALL_TABLE, "path_depth": DEPTHS,
            "archives": ARCHIVES, "group_from": "col:Patient_ID"}
    if mode == "biomarker":
        base.update(label_values={"1": "present", "0": "absent"})
    else:
        base.update(label_values={"Prime_FULL": "DR", "TREX DME": "DME"})
    base.update(args)
    return {"id": f"olives_{mode}", "source": {"download_group": "olives"}, "split": {"use": ["train", "val"]},
            "labels": [{"native": n} for n in natives], "adapter": "custom", "adapter_args": base}


def run(raw: Path, e: dict) -> tuple[list[dict], Counter]:
    ctx = Context(e, raw, raw.parent / "work", e["adapter_args"])
    return list(m.iter_records(ctx)), ctx.stats


@pytest.fixture
def tree(tmp_path):
    r = tmp_path / "olives"
    return r, make_tree(r)


def test_biomarker_mode_labels_groups_and_images(tree):
    raw, members = tree
    recs, st = run(raw, entry("biomarker", label_col="IR HRF"))
    assert len(recs) == 6 * 49 - 1 and st["skip:label_value:blank"] == 1
    assert {r["group"] for r in recs} == {"201", "61"}                    # '61.0' cells normalised to '61'
    assert all(r["official_split"] == "train" and len(r["labels"]) == 1 for r in recs)
    by_rel = {r["relpath"]: r for r in recs}
    assert by_rel["TREX DME/GILA/0201GOD/V1/OD/TREXJ_000000.tif"]["labels"] == ["present"]     # Scan 1 -> '1'
    assert by_rel["TREX DME/GILA/0201GOD/V1/OD/TREXJ_000003.tif"]["labels"] == ["absent"]      # Scan 4 -> '0'
    assert by_rel["TREX DME/GILA/0201GOD/V1/OD/TREXJ_000003.tif"]["scan"] == 4
    # TIFF members become lossless PNGs next to their relpath; JPEG and PNG members keep their bytes
    tif = by_rel["Prime_FULL/01-040/W104/OD/0.tif"]
    assert Path(tif["image"]) == raw / "_derived/images/Prime_FULL/01-040/W104/OD/0.tif.png"
    assert np.array_equal(_pixels(Path(tif["image"])), _pixels(members["Prime_FULL/01-040/W104/OD/0.tif"]))
    for rel in ("Prime_FULL/01-040/W0/OD/0.png", "TREX DME/TREX/0201TOS/V3/OS/TREX_DME_000000.jpg"):
        assert Path(by_rel[rel]["image"]) == raw / "_derived/images" / rel
        assert Path(by_rel[rel]["image"]).read_bytes() == members[rel]
    assert tif["size"] == [8, 6] and st["image:L:8x6"] == len(recs)
    for g in ("201", "61"):                                                # one side per patient
        assert len({r["split"] for r in recs if r["group"] == g}) == 1


def test_biomarker_mode_exclusive_conflict(tree):
    raw, _ = tree
    col, other = "Fully attached vitreous face", "Partially attached vitreous face"
    recs, st = run(raw, entry("biomarker", label_col=col, exclusive_with=[other]))
    assert st["skip:exclusive_with_conflict"] == 1 and len(recs) == 6 * 49 - 1
    recs2, st2 = run(raw, entry("biomarker", label_col=other, exclusive_with=[col]))
    assert st2["skip:exclusive_with_conflict"] == 1 and len(recs2) == 6 * 49 - 1


def test_oct_diagnosis_first_visit_central_slices(tree):
    raw, _ = tree
    recs, st = run(raw, entry("oct_diagnosis", slices=[13, 37], visits="first"))
    eyes = Counter((r["labels"][0], r["visit"]) for r in recs)
    assert eyes == {("DME", "V1"): 2 * 25, ("DR", "W0"): 25}
    assert {r["scan"] for r in recs} == set(range(13, 38))
    assert st["skip:not_first_visit"] == 3 * 49 and st["skip:outside_slices"] == 3 * 24
    assert st["skip:not_study_eye"] == 0


def test_fellow_eye_grades_kept_for_biomarkers_skipped_for_diagnosis(tmp_path):
    raw = tmp_path / "olives"
    fellow = ("TREX DME/TREX/0201TOS/V1/OS", "TREX DME/TREX/0201TOS/V3/OS")
    make_tree(raw, fellow=fellow)
    recs, st = run(raw, entry("oct_diagnosis", slices=[13, 37], visits="first"))
    assert Counter((r["labels"][0], r["visit"]) for r in recs) == {("DME", "V1"): 25, ("DR", "W0"): 25}
    assert st["skip:not_study_eye"] == 2 * 49 and not any("0201TOS" in r["relpath"] for r in recs)
    bio, _ = run(raw, entry("biomarker", label_col="IR HRF"))
    assert sum("0201TOS" in r["relpath"] for r in bio) == 2 * 49            # grades of the images at their own paths
    nir, _ = run(raw, entry("nir_diagnosis"))
    assert not any("0201TOS" in r["relpath"] for r in nir)


def test_tables_must_agree_on_patients(tmp_path):
    raw = tmp_path / "olives"
    make_tree(raw, xlsx_pid={"Prime_FULL/01-040/W104/OD": 62})
    for mode in ("oct_diagnosis", "nir_diagnosis"):
        with pytest.raises(AdapterError, match="Patient_ID"):
            run(raw, entry(mode))


def test_nir_diagnosis_one_fundus_per_listed_folder(tree):
    raw, _ = tree
    recs, st = run(raw, entry("nir_diagnosis"))
    rels = sorted(r["relpath"] for r in recs)
    # listed folders: TREX V1/OD, V5/OD, V12/OD (identical bytes to V1/OD -> skipped), 0201TOS V1/OS and V3/OS, Prime
    # W104/OD (its RGB 'fundus_W104.tif' is ignored) and Prime W0/OD (no fundus file); the fellow-eye folder
    # 0201GOD/V1/OS and the repeat acquisition 'V12/OD 2' are listed in no table
    assert rels == ["Prime_FULL/01-040/W104/OD/fundus_OD_W104.tif",
                    "TREX DME/GILA/0201GOD/V1/OD/fundus_OD_V1.tif", "TREX DME/GILA/0201GOD/V5/OD/fundus_OD_V5.tif",
                    "TREX DME/TREX/0201TOS/V1/OS/fundus_OS_V1.tif", "TREX DME/TREX/0201TOS/V3/OS/fundus_OS_V3.tif"]
    assert st["skip:identical_to_earlier_visit"] == 1 and st["skip:fundus_images_in_folder:0"] == 1
    assert st["archive_visit_folders_not_in_table"] == 2
    labels = {r["relpath"]: (r["labels"], r["group"]) for r in recs}
    assert labels["Prime_FULL/01-040/W104/OD/fundus_OD_W104.tif"] == (["DR"], "61")
    assert all(v == (["DME"], "201") for k, v in labels.items() if k.startswith("TREX"))
    assert all(Path(r["image"]).name.endswith(".tif.png") for r in recs)


def test_missing_image_and_bad_args_raise(tmp_path):
    raw = tmp_path / "olives"
    make_tree(raw, drop="Prime_FULL/01-040/W104/OD/5.tif")
    with pytest.raises(AdapterError, match="not in the archive"):
        run(raw, entry("biomarker", label_col="IR HRF"))
    with pytest.raises(AdapterError, match="mode"):
        run(raw, entry("segmentation"))
    with pytest.raises(AdapterError, match="label_values"):
        run(raw, entry("biomarker", label_col="IR HRF", label_values={"1": "present"}))
    with pytest.raises(AdapterError, match="missing columns"):
        run(raw, entry("biomarker", label_col="DRT/ME"))


def test_trial_archives_extract_once_and_list_folders(tree):
    raw, members = tree
    arch = m.TrialArchives(raw, ARCHIVES, raw / "_derived" / "images")
    p = m.parse_path("/TREX DME/GILA/0201GOD/V1/OD/TREXJ_000000.tif", DEPTHS)
    out = arch.extract(p)
    assert out == raw / "_derived/images/TREX DME/GILA/0201GOD/V1/OD/TREXJ_000000.tif.png"
    assert np.array_equal(_pixels(out), _pixels(members[p.relpath]))
    stamp = out.stat().st_mtime_ns
    assert arch.extract(p) == out and out.stat().st_mtime_ns == stamp          # written once
    files = arch.folder_files("TREX DME", DEPTHS["TREX DME"])
    assert "fundus_OS_V1.tif" in files["TREX DME/GILA/0201GOD/V1/OS"]
    assert arch.info(m.parse_path("/TREX DME/GILA/0201GOD/V9/OD/x.tif", DEPTHS)) is None
    arch.close()
    with pytest.raises(AdapterError, match="missing"):
        m.TrialArchives(raw, {"TREX DME": {"zip": "OLIVES/nope.zip", "root": "TREX DME/"}}, raw / "x")


# ---- the committed registry entries (repository files only) --------------------------------------------------------
OLIVES_MODES = {"olives_irhrf": "biomarker", "olives_pavf": "biomarker", "olives_favf": "biomarker",
                "olives_irf": "biomarker", "olives_drt_me": "biomarker", "olives_vitreous_debris": "biomarker",
                "olives_oct_diagnosis": "oct_diagnosis", "olives_nir_diagnosis": "nir_diagnosis"}


def test_registry_entries_share_tables_archives_and_patient_holdout():
    """The eight entries must read the same derived image for a path and hold out the same patients: one download
    group (the core holdout key), identical tables/archives/path depths, Patient_ID groups, the default holdout fraction,
    no holdout_namespace (no other entry holds these trial patients) and no official split source."""
    from data_engine.registry.ledger import load_entries
    entries = {k: v for k, v in load_entries().items() if k.startswith("olives_")}
    assert set(entries) == set(OLIVES_MODES)
    shared = {"label_table": LABEL_TABLE, "path_depth": DEPTHS, "archives": ARCHIVES, "group_from": "col:Patient_ID"}
    for eid, e in entries.items():
        a = e["adapter_args"]
        assert (e["adapter"], e["source"]["download_group"], a["mode"]) == ("custom", "olives", OLIVES_MODES[eid]), eid
        assert {k: a.get(k) for k in shared} == shared, eid
        assert a.get("holdout_namespace") is None and "holdout_frac" not in a and "parts" not in a, eid
        assert "split_from" not in a and "split_default" not in a and e["split"]["use"] == ["train", "val"], eid
        natives = {lab["native"] for lab in e["labels"]}
        assert set(a["label_values"].values()) == natives, eid
        if a["mode"] == "biomarker":
            assert set(a["label_values"]) == {"1", "0"} and natives == {"present", "absent"}, eid
        else:
            assert a["label_values"] == {"Prime_FULL": "DR", "TREX DME": "DME"} and a["all_scans_table"] == ALL_TABLE, eid
    cols = {e["adapter_args"]["label_col"] for e in entries.values() if e["adapter_args"]["mode"] == "biomarker"}
    assert cols == {"IR HRF", "Partially attached vitreous face", "Fully attached vitreous face", "Fluid (IRF)", "DRT/ME",
                    "Vitreous debris"}
    excl = {eid: e["adapter_args"].get("exclusive_with") for eid, e in entries.items()}
    assert excl["olives_favf"] == ["Partially attached vitreous face"]
    assert excl["olives_pavf"] == ["Fully attached vitreous face"]
    assert not any(v for k, v in excl.items() if k not in ("olives_favf", "olives_pavf"))
