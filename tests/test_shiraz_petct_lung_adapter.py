import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image, ImageCms

from data_engine.adapters.core import AdapterError, Context, check_record, iter_dataset
from data_engine.adapters.custom import shiraz_petct_lung as m

NORMAL, NSCLC, SCLC = "Normal Cases", "Non-Small Cell Lung Cancer (NSCLC)", "Small Cell Lung Cancer (SCLC)"
NATIVES = {NORMAL, NSCLC, SCLC}
FOLDERS = {NORMAL: NORMAL, "Normal Cases_part2": NORMAL, NSCLC: NSCLC, SCLC: SCLC}
TABLE_CLASSES = {"Normal": NORMAL, "Non-small Cell Lung Cancer (NSCLC)": NSCLC, "Small Cell Lung Cancer (SCLC)": SCLC}
TABLE_NAME = "_downloads/c2cf9984d3_content"
W, H = 24, 16
SECRETS = ("Q^Z^", "ACC-SECRET", "1900-01-01T00:00:00", "Dr^Who")     # header values that must never leave the module
UID = "1.2.840.99999"                                                  # root of the fake study / SOP instance UIDs


# ---- synthetic release ---------------------------------------------------------------------------------------------
def xmp_packet(pid, study, sop, name="Q^Z^"):
    """An XMP packet shaped like the release's (element form, DICOM namespace), with identifying fields."""
    fields = {"SOPInstanceUID": sop, "StudyInstanceUID": study, "SeriesInstanceUID": f"{study}.1",
              "AccessionNumber": f"ACC-SECRET-{pid}", "InstanceNumber": "7", "PatientName": name, "PatientID": pid,
              "PatientDOB": "1900-01-01T00:00:00", "PatientSex": "male", "StudyPhysician": "Dr^Who",
              "SeriesModality": "PT", "SeriesDescription": "Fused Transverse"}
    body = "".join(f"<DICOM:{k}>{v}</DICOM:{k}>" for k, v in fields.items() if v is not None)
    return ('<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?><x:xmpmeta xmlns:x="adobe:ns:meta/">'
            '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about=""'
            f' xmlns:DICOM="http://ns.adobe.com/DICOM/">{body}</rdf:Description></rdf:RDF></x:xmpmeta>'
            '<?xpacket end="w"?>')


def pixels(seed):
    return np.random.default_rng(seed).integers(0, 255, (H, W, 3), dtype=np.uint8)


def write_tif(path: Path, arr, pid, study, sop, **kw):
    path.parent.mkdir(parents=True, exist_ok=True)
    info = {700: xmp_packet(pid, study, sop, **kw).encode()} if pid is not None else {}
    Image.fromarray(arr).save(path, format="TIFF", tiffinfo=info)


def write_xlsx(path: Path, rows, header=("Patient Case ID", "Gender", "Age (yrs)", "Class")):
    """Minimal workbook like PETCTPatients_Metadata.xlsx: numeric IDs, shared strings, a summary block in G2:H3
    (the release's summary tables sit in G2:H6, beside the data rows)."""
    strings: list[str] = []

    def sst(s):
        if s not in strings:
            strings.append(s)
        return strings.index(s)

    def cell(ref, v):
        if isinstance(v, (int, float)):
            return f'<c r="{ref}"><v>{v}</v></c>'
        return f'<c r="{ref}" t="s"><v>{sst(v)}</v></c>'
    summary = {2: (("G", "Age Mean"), ("H", "Age SD")), 3: (("G", 54.13), ("H", 17.04))}    # beside the data rows
    xml_rows = ['<row r="1">' + "".join(cell(f"{c}1", h) for c, h in zip("ABCD", header)) + "</row>"]
    for i, r in enumerate(rows, start=2):
        cells = "".join(cell(f"{c}{i}", v) for c, v in zip("ABCD", r) if v is not None)
        cells += "".join(cell(f"{c}{i}", v) for c, v in summary.get(i, ()))
        xml_rows.append(f'<row r="{i}">{cells}</row>')
    xml_rows.append(f'<row r="{len(rows) + 2}"><c r="A{len(rows) + 2}" s="1"/></row>')    # a styled empty row
    ns = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    rel = 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/workbook.xml", f'<workbook {ns} {rel}><sheets><sheet name="Sheet1" sheetId="1" r:id="rId1"/>'
                                      '</sheets></workbook>')
        z.writestr("xl/_rels/workbook.xml.rels",
                   '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   '<Relationship Id="rId1" Type="worksheet" Target="worksheets/sheet1.xml"/></Relationships>')
        z.writestr("xl/worksheets/sheet1.xml", f'<worksheet {ns}><sheetData>{"".join(xml_rows)}</sheetData></worksheet>')
        z.writestr("xl/sharedStrings.xml", f'<sst {ns}>' + "".join(f"<si><t>{s}</t></si>" for s in strings) + "</sst>")


# case -> (folder, file-name case ID, [(slice, embedded PatientID, pixel seed)])
RELEASE = {
    "1": ("Normal Cases", "0001", [(1, "1", 101), (2, "1", 102)]),
    "12": ("Normal Cases", "00012", [(1, "00012", 121)]),                      # padded PatientID in the header
    "24": ("Normal Cases_part2", "0024", [(1, "24", 241), (2, "24", 242), (4, "24", 244)]),
    "25": ("Normal Cases_part2", "0025", [(1, "24", 241), (2, "24", 242), (4, "24", 244)]),   # copies of case 24
    "46": ("Normal Cases_part2", "0046", [(1, "46", 461), (2, "46", 462), (3, "45", 451), (4, "45", 452)]),
    "335": (NSCLC, "00335", [(1, "335", 3351)]),
    "3355": (NSCLC, "003355", [(1, "3355", 33551), (2, "3355", 33552)]),
    "103": (SCLC, "00103", [(1, "103", 1031), (2, "103", 1032)]),
}
TABLE = [(1, "Male", 11, "Normal"), (12, "Male", 54, "Normal"), (24, "Female", 39, "Normal"), (25, "Male", 2, "Normal"),
         (46, "Male", 65, "Normal"), (335, "Male", 61, "Non-small Cell Lung Cancer (NSCLC)"),
         (3355, "Male", "N/A", "Non-small Cell Lung Cancer (NSCLC)"), (103, "Male", 69, "Small Cell Lung Cancer (SCLC)")]


def write_release(raw: Path, release=RELEASE, table=TABLE):
    for case, (folder, name, slices) in release.items():
        for num, pid, seed in slices:
            pk = str(int(pid)) if pid is not None else case
            write_tif(raw / folder / f"{name} ({num}).tif", pixels(seed), pid, f"{UID}.{pk}", f"{UID}.{pk}.{seed}")
    write_xlsx(raw / TABLE_NAME, table)
    (raw / "_downloads" / "5f2ebba832_content").write_bytes(b"Rar!\x1a\x07\x01\x00")   # an archive: never opened
    (raw / "download_log.jsonl").write_text("{}\n")
    return raw


def make_args(**over):
    args = {"folder_labels": dict(FOLDERS), "metadata_table": TABLE_NAME, "table_classes": dict(TABLE_CLASSES),
            "group_aliases": {"3355": "335"}}
    args.update(over)
    return args


def make_entry(args):
    return {"id": "shiraz_petct_lung", "adapter": "custom", "role": "msv_ood",
            "labels": [{"native": n} for n in sorted(NATIVES)], "split": {"use": ["train", "val"]},
            "source": {"download_group": "shiraz_petct_lung"}, "adapter_args": args}


def run(raw, **over):
    args = make_args(**over)
    ctx = Context(make_entry(args), raw, raw / "work", args)
    return list(m.iter_records(ctx)), ctx.stats


@pytest.fixture()
def fake_raw(tmp_path):
    return write_release(tmp_path / "raw")


# ---- pure helpers --------------------------------------------------------------------------------------------------
def test_case_key_and_parse_name():
    assert [m.case_key(v) for v in ("0001", "003355", "95", 95, "95.0", " 12 ")] == ["1", "3355", "95", "95", "95", "12"]
    for bad in ("N/A", "", "12a", "1.5", None):
        with pytest.raises(AdapterError):
            m.case_key(bad)
    assert m.parse_name("00012 (10).tif") == ("12", 10)
    assert m.parse_name("003355 (1).tif") == ("3355", 1)
    for bad in ("00012(10).tif", "00012 (10).tiff", "00012 (10).TIF", "a12 (1).tif", "00012 (1) .tif", "Thumbs.db"):
        with pytest.raises(AdapterError, match="unexpected file name"):
            m.parse_name(bad)


def test_dicom_ids_reads_only_the_three_identifiers():
    x = xmp_packet("0024", "1.2.3", "1.2.3.4")
    assert m.dicom_ids(x) == {"PatientID": "0024", "StudyInstanceUID": "1.2.3", "SOPInstanceUID": "1.2.3.4"}
    attr = '<rdf:Description DICOM:PatientID="77" DICOM:SOPInstanceUID="9.9" DICOM:PatientName="Q^Z^"/>'
    assert m.dicom_ids(attr) == {"PatientID": "77", "StudyInstanceUID": None, "SOPInstanceUID": "9.9"}
    assert m.dicom_ids("") == {"PatientID": None, "StudyInstanceUID": None, "SOPInstanceUID": None}
    assert m.dicom_ids("<DICOM:PatientID> </DICOM:PatientID>")["PatientID"] is None
    assert m.DICOM_FIELDS == ("PatientID", "StudyInstanceUID", "SOPInstanceUID")


def test_arg_validation():
    assert m.folder_labels({"folder_labels": FOLDERS}, NATIVES) == FOLDERS
    with pytest.raises(AdapterError, match="folder_labels"):
        m.folder_labels({"folder_labels": {NORMAL: NORMAL, NSCLC: NSCLC}}, NATIVES)              # SCLC not covered
    with pytest.raises(AdapterError, match="folder_labels"):
        m.folder_labels({"folder_labels": {**FOLDERS, "Other": "normal"}}, NATIVES)
    with pytest.raises(AdapterError, match="folder_labels"):
        m.folder_labels({}, NATIVES)
    assert m.table_classes({"table_classes": TABLE_CLASSES}, NATIVES) == TABLE_CLASSES
    with pytest.raises(AdapterError, match="table_classes"):
        m.table_classes({"table_classes": {"Normal": "normal"}}, NATIVES)
    assert m.group_aliases({"group_aliases": {"003355": 335}}) == {"3355": "335"}
    assert m.group_aliases({}) == {}
    for bad in ({"5": "5"}, {"5": "6", "6": "7"}):
        with pytest.raises(AdapterError, match="group_aliases"):
            m.group_aliases({"group_aliases": bad})
    aliases = {"3355": "335"}
    assert m.excluded_patients({"exclude_patients": {"0045": "unlisted study"}}, aliases) == {"45": "unlisted study"}
    assert m.excluded_patients({}, aliases) == {}
    with pytest.raises(AdapterError, match="reason"):
        m.excluded_patients({"exclude_patients": {"45": " "}}, aliases)
    for p in ("3355", "335"):
        with pytest.raises(AdapterError, match="group_aliases"):
            m.excluded_patients({"exclude_patients": {p: "x"}}, aliases)


def test_read_table(tmp_path):
    p = tmp_path / "t.xlsx"
    write_xlsx(p, TABLE + [(None, None, None, None)])
    rows = m.read_xlsx(p)
    assert rows[0] == {"Patient Case ID": "1", "Gender": "Male", "Age (yrs)": "11", "Class": "Normal"}  # G/H dropped
    assert m.read_table(p, TABLE_CLASSES) == {"1": NORMAL, "12": NORMAL, "24": NORMAL, "25": NORMAL, "46": NORMAL,
                                              "335": NSCLC, "3355": NSCLC, "103": SCLC}
    write_xlsx(p, TABLE + [(95, "Male", 61, "Lung Cancer")])
    with pytest.raises(AdapterError, match="'Lung Cancer' of case 95 is not in table_classes"):
        m.read_table(p, TABLE_CLASSES)
    write_xlsx(p, TABLE + [(24.0, "Female", 39, "Normal")])
    with pytest.raises(AdapterError, match="case 24 is listed twice"):
        m.read_table(p, TABLE_CLASSES)
    write_xlsx(p, TABLE, header=("ID", "Gender", "Age (yrs)", "Class"))
    with pytest.raises(AdapterError, match="missing"):
        m.read_table(p, TABLE_CLASSES)


def test_keep_unique_and_resolve_groups():
    def sl(rel, case, patient, label, pix):
        return m.Slice(rel, "f", case, 1, label, patient, True, None, pix, (W, H), "RGB")
    a, b = sl("f/24 (1).tif", "24", "24", NORMAL, "p1"), sl("f/25 (1).tif", "25", "24", NORMAL, "p1")
    st = Counter()
    assert m.keep_unique([b, a], st) == [a] and st == {"skip:duplicate_image:25": 1}    # the case-ID match wins
    c, d = sl("f/7 (1).tif", "7", "8", NORMAL, "p2"), sl("f/9 (1).tif", "9", "8", NORMAL, "p2")
    assert m.keep_unique([c, d], Counter()) == [c]                                     # no match: the first one
    with pytest.raises(AdapterError, match="identical pixels under two labels"):
        m.keep_unique([a, sl("g/5 (1).tif", "5", "5", SCLC, "p1")], Counter())
    x, y = sl("n/335 (1).tif", "335", "335", NSCLC, "q1"), sl("n/3355 (1).tif", "3355", "3355", NSCLC, "q2")
    assert m.resolve_groups([x, y, a], {"3355": "335"}) == {"335": "335", "3355": "335", "24": "24"}
    with pytest.raises(AdapterError, match="joins two labels"):
        m.resolve_groups([x, a], {"24": "335"})
    with pytest.raises(AdapterError, match="no slices"):
        m.resolve_groups([x], {"3355": "335"})
    with pytest.raises(AdapterError, match="patients under two labels"):
        m.resolve_groups([a, sl("s/24 (2).tif", "24", "24", SCLC, "q3")], {})


# ---- end to end on a synthetic release -----------------------------------------------------------------------------
def test_iter_records(fake_raw):
    recs, st = run(fake_raw)
    assert all(check_record(r, NATIVES) == [] for r in recs)
    by = {r["relpath"]: r for r in recs}
    assert len(by) == len(recs) == 15                       # 18 files - 3 copies (case 25)
    assert not any("/0025 (" in rel for rel in by)
    assert Counter(r["labels"][0] for r in recs) == {NORMAL: 10, NSCLC: 3, SCLC: 2}
    groups = {rel: r["group"] for rel, r in by.items()}
    assert groups["Normal Cases_part2/0046 (1).tif"] == "46" and groups["Normal Cases_part2/0046 (3).tif"] == "45"
    assert groups[f"{NSCLC}/00335 (1).tif"] == groups[f"{NSCLC}/003355 (2).tif"] == "335"
    assert groups["Normal Cases/00012 (1).tif"] == "12" and groups["Normal Cases_part2/0024 (4).tif"] == "24"
    assert len(set(groups.values())) == 7 and st["groups"] == 7
    r = by["Normal Cases_part2/0046 (3).tif"]
    assert r["labels"] == [NORMAL] and r["case_id"] == "46" and r["slice"] == 3 and r["size"] == [W, H]
    assert r["official_split"] == "train" and r["image"] == str(fake_raw / r["relpath"]) and r["count"] is None
    assert r["boxes"] == [] and r["mask"] is None and r["dataset_id"] == "shiraz_petct_lung"
    side = Context(make_entry({}), fake_raw, fake_raw, {}).assign
    assert all(rec["split"] == side(rec["group"]) for rec in recs)
    # stats
    assert st["files:Normal Cases_part2"] == 10 and st["files:Normal Cases"] == 3 and st[f"files:{SCLC}"] == 2
    assert st[f"image:RGB:{W}x{H}"] == 18 and st["table:cases"] == 8 and st["table:cases_without_files"] == 0
    assert st["skip:duplicate_image:25"] == 3 and st["sop_instance_repeated"] == 3
    assert st["sop_instance_repeated_pixels_differ"] == 0
    assert st["xmp_patient_differs:case25:patient24"] == 3 and st["xmp_patient_differs:case46:patient45"] == 2
    assert st["table_case_without_own_slices:25"] == 1 and st["patient_not_in_table:45"] == 2
    assert st["group_alias:3355->335"] == 2 and "xmp_patient_id_missing" not in st
    assert st["studies"] == 8 and "study_uid_missing" not in st          # one study per embedded PatientID
    # privacy: no header value reaches records or stats
    dump = json.dumps(recs) + json.dumps(st)
    assert not any(s in dump for s in SECRETS) and UID not in dump


def test_study_guard(tmp_path):
    """One study (embedded StudyInstanceUID), one label, one group; messages never carry a UID."""
    def restudy(raw, rel, pid, study_pk, seed):                  # same pixels, another study (or none)
        write_tif(raw / rel, pixels(seed), pid, f"{UID}.{study_pk}" if study_pk else None, f"{UID}.x.{seed}")
    raw = write_release(tmp_path / "s1")
    restudy(raw, f"{NSCLC}/00335 (1).tif", "335", "103", 3351)   # an NSCLC slice inside the SCLC patient's study
    with pytest.raises(AdapterError, match="one study under two labels") as e:
        run(raw)
    assert UID not in str(e.value) and f"{NSCLC}/00335 (1).tif" in str(e.value) and f"{SCLC}/00103 (1).tif" in str(e.value)
    raw = write_release(tmp_path / "s2")
    restudy(raw, f"{NSCLC}/003355 (1).tif", "3355", "335", 33551)   # PatientIDs 335 and 3355 share a study
    recs, st = run(raw)                                            # one group through group_aliases 3355 -> 335
    assert len(recs) == 15 and st["studies"] == 8 and st["groups"] == 7
    with pytest.raises(AdapterError, match=r"one study in groups \['335', '3355'\]") as e:
        run(raw, group_aliases={})
    assert UID not in str(e.value)
    raw = write_release(tmp_path / "s3")
    restudy(raw, f"{SCLC}/00103 (2).tif", "103", None, 1032)       # no StudyInstanceUID: counted, still emitted
    recs, st = run(raw)
    assert len(recs) == 15 and st["study_uid_missing"] == 1 and st["studies"] == 8


def test_iter_dataset_runs_the_module_through_the_core(fake_raw, tmp_path, monkeypatch):
    monkeypatch.setenv("MMBU_COMPACT_ROOT", str(tmp_path / "compact"))
    st = Counter()
    recs = list(iter_dataset(make_entry(make_args()), fake_raw, tmp_path / "work", st, source="raw"))
    assert len(recs) == st["records"] == 15 and st["invalid_records"] == 0


def test_exclude_patients(fake_raw):
    recs, st = run(fake_raw, exclude_patients={"45": "unlisted second study inside case 46"})
    assert len(recs) == 13 and st["skip:excluded_patient:45"] == 2 and st["groups"] == 6
    assert "patient_not_in_table:45" not in st and {r["group"] for r in recs} == {"1", "12", "24", "46", "335", "103"}
    recs, st = run(fake_raw, exclude_patients={"46": "x"})
    assert "table_case_without_own_slices:46" not in st and st["skip:excluded_patient:46"] == 2
    with pytest.raises(AdapterError, match="no slices: \\['25'\\]"):            # case 25 holds only copies of 24
        run(fake_raw, exclude_patients={"25": "x"})
    with pytest.raises(AdapterError, match="group_aliases"):
        run(fake_raw, exclude_patients={"3355": "x"})


def test_no_xmp_patient_falls_back_to_the_case(tmp_path):
    raw = write_release(tmp_path / "raw", release={**RELEASE, "103": (SCLC, "00103", [(1, None, 1031), (2, None, 1032)])})
    recs, st = run(raw)
    assert st["xmp_patient_id_missing"] == 2
    assert {r["group"] for r in recs if r["labels"] == [SCLC]} == {"103"}


def test_guards(fake_raw, tmp_path):
    (fake_raw / "Other").mkdir()
    with pytest.raises(AdapterError, match="unexpected folder 'Other'"):
        run(fake_raw)
    (fake_raw / "Other").rmdir()
    (fake_raw / SCLC / "notes.txt").write_text("x")
    with pytest.raises(AdapterError, match="unexpected file name 'notes.txt'"):
        run(fake_raw)
    (fake_raw / SCLC / "notes.txt").unlink()
    (fake_raw / SCLC / "sub").mkdir()
    with pytest.raises(AdapterError, match="subfolder"):
        run(fake_raw)
    (fake_raw / SCLC / "sub").rmdir()
    with pytest.raises(AdapterError, match="metadata table .* is missing"):
        run(fake_raw, metadata_table="_downloads/nope")
    run(fake_raw)                                                                   # the fixture itself is clean

    def variant(name, release=RELEASE, table=TABLE):
        return write_release(tmp_path / name, release, table)
    with pytest.raises(AdapterError, match="case 103 is not in"):
        run(variant("t1", table=[t for t in TABLE if t[0] != 103]))
    with pytest.raises(AdapterError, match="case 103: folder label .* but table class"):
        run(variant("t2", table=[t if t[0] != 103 else (103, "Male", 69, "Normal") for t in TABLE]))
    with pytest.raises(AdapterError, match="identical pixels under two labels"):  # an SCLC slice copied into NSCLC
        run(variant("t3", release={**RELEASE, "335": (NSCLC, "00335", [(1, "335", 1031)])}))
    with pytest.raises(AdapterError, match="patients under two labels"):         # PatientID 103 inside an NSCLC case
        run(variant("t4", release={**RELEASE, "335": (NSCLC, "00335", [(1, "335", 3351), (2, "103", 3352)])}))
    with pytest.raises(AdapterError, match="joins two labels"):
        run(fake_raw, group_aliases={"103": "335"})
    with pytest.raises(AdapterError, match="no slices"):
        run(fake_raw, group_aliases={"3355": "335", "999": "1"})
    raw = variant("t5")
    multi = raw / SCLC / "00103 (2).tif"
    Image.fromarray(pixels(1)).save(multi, format="TIFF", save_all=True, append_images=[Image.fromarray(pixels(2))])
    with pytest.raises(AdapterError, match="2 frames"):
        run(raw)


def test_compaction_drops_the_embedded_header(fake_raw, tmp_path):
    """data_engine.compact re-encodes the TIFFs as PNG: same pixels, the ICC profile kept, no XMP or DICOM field."""
    from data_engine.compact import compact_record
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    src = fake_raw / NSCLC / "00335 (1).tif"
    Image.fromarray(pixels(3351)).save(src, format="TIFF", icc_profile=icc,
                                       tiffinfo={700: xmp_packet("335", f"{UID}.335", f"{UID}.335.1").encode()})
    with Image.open(src) as im:
        assert "xmp" in im.info and "Q^Z^" in m._xmp_text(im)
    recs, _ = run(fake_raw)
    rec = next(r for r in recs if r["relpath"] == f"{NSCLC}/00335 (1).tif")
    (tmp_path / "cache" / "images").mkdir(parents=True)
    out = compact_record(rec, tmp_path / "cache")
    png = tmp_path / "cache" / out["image"]
    data = png.read_bytes()
    assert out["image"].endswith(".png") and out["size"] == [W, H]
    assert not any(s.encode() in data for s in SECRETS + (UID, "DICOM", "xmpmeta", "x:xmp"))
    with Image.open(png) as im:
        assert im.format == "PNG" and sorted(im.info) == ["icc_profile"] and im.info["icc_profile"] == icc
        assert np.array_equal(np.asarray(im.convert("RGB")), pixels(3351))
    assert not any(s in json.dumps(out) for s in SECRETS)


# ---- registry ------------------------------------------------------------------------------------------------------
def test_registry_entry_agrees_with_the_module():
    from data_engine.registry.ledger import DATASETS
    e = yaml.safe_load((DATASETS / "shiraz_petct_lung.yaml").read_text())
    a = e["adapter_args"]
    assert e["role"] == "msv_ood" and e["adapter"] == "custom" and e["source"]["download_group"] == "shiraz_petct_lung"
    assert {lab["native"] for lab in e["labels"]} == NATIVES
    assert m.folder_labels(a, NATIVES) == FOLDERS
    assert m.table_classes(a, NATIVES) == TABLE_CLASSES
    assert m.group_aliases(a) == {"3355": "335"}
    assert m.excluded_patients(a, m.group_aliases(a)) == {}
    assert a["metadata_table"] == TABLE_NAME and "split_from" not in a and "group_from" not in a
    assert e["split"]["official"] == "none" and e["split"]["use"] == ["train", "val"]
    assert [t["type"] for t in e["tasks"]] == ["ungrounded_classification"]
    ctx = Context(e, Path("/x"), Path("/x"), a)
    assert ctx.official_split("Normal Cases_part2/0046 (3).tif") == "train" and ctx.usable("train")
