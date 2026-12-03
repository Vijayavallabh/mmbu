"""PAPILA adapter (papila_diagnosis): the two clinical workbooks (read with the standard library, in the layout the
authors' HelpCode/utils.py reads) -> per-eye diagnosis labels, patient groups, the layout and count checks, the
identical-photograph check (every photograph hashed at build time; the release shows none, so any identical pair stops
the build unless the registry records it), the registry entry and the fetch_config rules (checked against real member
names of PAPILA.zip), on a synthetic release; a real-data check when the extracted release is on disk."""
import copy
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, compact_root, iter_dataset, raw_available
from data_engine.adapters.custom import papila as m
from data_engine.download import _excluded, _extract_cfg, raw_dir
from data_engine.registry.ledger import DATASETS

E = yaml.safe_load((DATASETS / "papila_diagnosis.yaml").read_text())
TOP = E["adapter_args"]["root"]
# patient -> (OD code, OS code); numbering with gaps, as in the release (RET numbers 002 to 293 for 244 patients)
DIAG = {2: ("0", "0"), 5: ("1", "2"), 73: ("2", "1"), 292: ("0", "1")}
COUNTS = {"OD": {"Healthy": 2, "Glaucoma": 1, "Suspect": 1}, "OS": {"Healthy": 1, "Glaucoma": 2, "Suspect": 1}}


def col_letter(i: int) -> str:
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


def write_xlsx(path: Path, rows: list[list], shared: bool = True) -> None:
    """A minimal workbook: one sheet; text in shared strings (as Excel writes it) or inline, numbers as numbers."""
    strings: list[str] = []
    cells_xml = []
    for r, row in enumerate(rows, 1):
        cells = []
        for c, v in enumerate(row):
            if v is None or v == "":
                continue
            ref = f"{col_letter(c)}{r}"
            if isinstance(v, (int, float)):
                cells.append(f'<c r="{ref}"><v>{v}</v></c>')
            elif shared:
                strings.append(str(v))
                cells.append(f'<c r="{ref}" t="s"><v>{len(strings) - 1}</v></c>')
            else:
                cells.append(f'<c r="{ref}" t="inlineStr"><is><t>{escape(str(v))}</t></is></c>')
        cells_xml.append(f'<row r="{r}">{"".join(cells)}</row>')
    ns = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    rns = 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("[Content_Types].xml", '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/'
                   '2006/content-types"/>')
        z.writestr("xl/workbook.xml", f'<?xml version="1.0"?><workbook {ns} {rns}><sheets><sheet name="Hoja1" '
                   'sheetId="1" r:id="rId1"/></sheets></workbook>')
        z.writestr("xl/_rels/workbook.xml.rels", '<?xml version="1.0"?><Relationships xmlns="http://schemas.'
                   'openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.'
                   'openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
                   '</Relationships>')
        z.writestr("xl/worksheets/sheet1.xml", f'<?xml version="1.0"?><worksheet {ns}><sheetData>{"".join(cells_xml)}'
                   '</sheetData></worksheet>')
        if strings:
            z.writestr("xl/sharedStrings.xml", f'<?xml version="1.0"?><sst {ns}>' +
                       "".join(f"<si><t>{escape(s)}</t></si>" for s in strings) + "</sst>")


def workbook_rows(eye: int, diag=DIAG) -> list[list]:
    # row 1: a title (pandas' header row), row 2: the 'ID' row utils.py drops, row 3: the real header (index NaN)
    rows = [["", "Clinical data", None, None, None], ["ID", "Age", "Gender", "Diagnosis", "IOP"],
            ["", "years", "0 male / 1 female", "0 / 1 / 2", "mmHg"]]
    for n, codes in sorted(diag.items()):
        code = codes[eye]
        rows.append([f"#{n:03d}", 60, 1, float(code) if code.isdigit() else code, 15.5])
    return rows


def make_raw(tmp: Path, diag=DIAG, shared=True, copies=None) -> Path:
    """Distinct photographs per patient and eye; copies {name: source name} then copies the bytes."""
    raw = tmp / "raw"
    root = raw / TOP
    (root / "FundusImages").mkdir(parents=True)
    (root / "ClinicalData").mkdir()
    for n in diag:
        for k, eye in enumerate(("OD", "OS")):
            Image.fromarray(np.full((6, 8, 3), (n % 250, 40 + 100 * k, 90), np.uint8)).save(
                root / "FundusImages" / f"RET{n:03d}{eye}.jpg")
    for dst, src in (copies or {}).items():
        (root / "FundusImages" / dst).write_bytes((root / "FundusImages" / src).read_bytes())
    write_xlsx(root / "ClinicalData" / "patient_data_od.xlsx", workbook_rows(0, diag), shared)
    write_xlsx(root / "ClinicalData" / "patient_data_os.xlsx", workbook_rows(1, diag), shared)
    (root / "README.md").write_text("# PAPILAv1.1\n")
    return raw


def entry(**over) -> dict:
    e = copy.deepcopy(E)
    e["adapter_args"].update({"expected_counts": COUNTS, "expected_patients": len(DIAG), **over})
    return e


def run(raw: Path, **over):
    stats = Counter()
    return list(iter_dataset(entry(**over), raw, raw.parent / "work", stats, source="raw")), stats


@pytest.mark.parametrize("shared", [True, False])
def test_records_labels_eyes_and_patient_groups(tmp_path, shared):
    raw = make_raw(tmp_path, shared=shared)
    recs, st = run(raw)
    got = {Path(r["relpath"]).name: r["labels"][0] for r in recs}
    assert got == {"RET002OD.jpg": "Healthy", "RET002OS.jpg": "Healthy", "RET005OD.jpg": "Glaucoma",
                   "RET005OS.jpg": "Suspect", "RET073OD.jpg": "Suspect", "RET073OS.jpg": "Glaucoma",
                   "RET292OD.jpg": "Healthy", "RET292OS.jpg": "Glaucoma"}
    groups = {Path(r["relpath"]).name: r["group"] for r in recs}
    assert groups["RET005OD.jpg"] == groups["RET005OS.jpg"] == "papila_patient_005"
    for g in {r["group"] for r in recs}:                                   # both eyes on one side of the holdout
        assert len({r["split"] for r in recs if r["group"] == g}) == 1
    assert all(r["relpath"].startswith(f"{TOP}/FundusImages/") and r["size"] == [8, 6] for r in recs)
    assert st["eye:OD"] == st["eye:OS"] == 4 and {r["official_split"] for r in recs} == {"train"}


def test_read_rows_and_diagnoses(tmp_path):
    p = tmp_path / "w.xlsx"
    write_xlsx(p, workbook_rows(0))
    rows = m.read_rows(p)
    assert rows[1] == {0: "ID", 1: "Age", 2: "Gender", 3: "Diagnosis", 4: "IOP"}
    assert m.read_diagnoses(p, 3) == {2: "0", 5: "1", 73: "2", 292: "0"}       # 1.0 -> '1'; the header rows are skipped


@pytest.mark.parametrize("problem", ["code", "missing_image", "extra_image", "patients_differ", "counts", "patients",
                                     "name", "testdir", "duplicate", "column"])
def test_drift_raises(tmp_path, problem):
    raw = make_raw(tmp_path)
    root, over = raw / TOP, {}
    if problem == "code":
        write_xlsx(root / "ClinicalData" / "patient_data_od.xlsx", workbook_rows(0, {**DIAG, 2: ("3", "0")}))
    elif problem == "missing_image":
        (root / "FundusImages" / "RET073OS.jpg").unlink()
    elif problem == "extra_image":
        (root / "FundusImages" / "RET074OD.jpg").write_bytes((root / "FundusImages" / "RET073OD.jpg").read_bytes())
    elif problem == "patients_differ":
        write_xlsx(root / "ClinicalData" / "patient_data_os.xlsx", workbook_rows(1, {k: v for k, v in DIAG.items()
                                                                                     if k != 292}))
    elif problem == "counts":
        over = {"expected_counts": {**COUNTS, "OS": {"Healthy": 2, "Glaucoma": 1, "Suspect": 1}}}
    elif problem == "patients":
        over = {"expected_patients": 244}
    elif problem == "name":
        (root / "FundusImages" / "RET073OD 2.jpg").write_bytes(b"x")
    elif problem == "testdir":
        (raw / "Test").mkdir()
    elif problem == "duplicate":
        rows = workbook_rows(0)
        write_xlsx(root / "ClinicalData" / "patient_data_od.xlsx", rows + [rows[-1]])
    else:
        over = {"diagnosis_col": 2}                                        # gender column: codes 1 -> counts differ
    with pytest.raises(AdapterError):
        run(raw, **over)


def test_no_usable_split_reads_nothing(tmp_path, monkeypatch):
    raw = make_raw(tmp_path)
    e = entry()
    e["split"]["use"] = ["val"]
    monkeypatch.setattr(m, "read_rows", lambda p: pytest.fail("a workbook was read"))
    monkeypatch.setattr(m, "sha256_file", lambda p: pytest.fail("a photograph was hashed"))
    assert list(iter_dataset(e, raw, tmp_path / "work", Counter(), source="raw")) == []


# RET073OD.jpg (patient 73, Suspect) made a byte copy of RET005OS.jpg (patient 5, Suspect)
COPY = {"RET073OD.jpg": "RET005OS.jpg"}


def test_an_identical_pair_stops_the_build_unless_recorded(tmp_path):
    raw = make_raw(tmp_path, copies=COPY)
    with pytest.raises(AdapterError, match="identical"):                   # the registry records none ([])
        run(raw)
    recs, st = run(raw, identical_groups=[["RET005OS.jpg", "RET073OD.jpg"]])   # recorded: equal labels, one copy kept
    names = {Path(r["relpath"]).name: r["group"] for r in recs}
    assert "RET073OD.jpg" not in names and len(recs) == 7 and st["drop:identical_copy"] == 1
    assert names["RET005OS.jpg"] == names["RET073OS.jpg"] == names["RET005OD.jpg"] == "papila_patient_005+073"
    assert names["RET002OD.jpg"] == "papila_patient_002"


def test_registry_records_no_identical_photographs():
    assert E["adapter_args"]["identical_groups"] == []
    assert "no two of the 488 photographs share size and CRC-32" in E["license"]["needs_human"]


def test_registry_entry():
    a = E["adapter_args"]
    assert E["adapter"] == "custom" and E["source"]["download_group"] == "papila" and E["split"]["use"] == ["train"]
    assert E["split"]["group_key"] == "patient_id" and a["holdout_frac"] == 0.08 and a["diagnosis_col"] == 3
    assert a["label_values"] == {"0": "Healthy", "1": "Glaucoma", "2": "Suspect"}
    assert a["expected_counts"] == {"OD": {"Healthy": 170, "Glaucoma": 40, "Suspect": 34},
                                    "OS": {"Healthy": 163, "Glaucoma": 47, "Suspect": 34}}
    assert sum(sum(v.values()) for v in a["expected_counts"].values()) == 488 and a["expected_patients"] == 244
    assert {lab["native"] for lab in E["labels"]} == set(a["label_values"].values())
    (ref,) = E["source"]["download"]
    assert ref["ref"] == "https://ndownloader.figshare.com/files/35013982" and ref["bytes"] == 590857635
    assert ref["md5"] == "7d73fc5157d44b221a62ed5a4baf3779"
    lic = E["license"]
    assert lic["tier"] == "A" and lic["terms"].startswith("GPL 3.0+") and lic["needs_human"].startswith("(0) STAMPED by the user")
    assert E["split"]["disclosure"]["kind"] == "cv_all" and "test" not in E["split"]["official"]


def test_fetch_config_on_real_member_names():
    cfg = _extract_cfg("papila")
    keep = ["FundusImages/RET002OD.jpg", "ClinicalData/patient_data_od.xlsx", "ClinicalData/patient_data_os.xlsx",
            "ExpertsSegmentations/Contours/RET002OD_cup_exp1.txt", "ExpertsSegmentations/Contours/RET062OD_cup_exp2 2.txt",
            "HelpCode/kfold/Test 1/tr_Test1_index_fold_1.xlsx", "HelpCode/kfold/Test 2/te_Test2_index_fold_5.xlsx",
            "README.md"]
    skip = ["ExpertsSegmentations/ImagesWithContours/RET002OD.jpg", "HelpCode/utils.py", "HelpCode/Examples.ipynb",
            "HelpCode/Examples.html", ".DS_Store", "HelpCode/kfold/.DS_Store", "ExpertsSegmentations/.DS_Store"]
    for name in keep:
        assert not _excluded(f"{TOP}/{name}", cfg["exclude"]), name
    for name in skip:
        assert _excluded(f"{TOP}/{name}", cfg["exclude"]), name


RAW = raw_dir(E)


@pytest.mark.skipif(not raw_available(RAW) or not (RAW / TOP).is_dir(), reason="PAPILA raw not on disk")
def test_real_layout():
    ctx = Context(E, RAW, RAW.parent / f"{RAW.name}__work", E["adapter_args"])
    items = m.scan(ctx)
    assert len(items) == 488 and len({n for _, n, _, _ in items}) == 244
    assert len(m.keep_distinct(ctx, items)) == 488                         # hashes every photograph; none is identical


# ---- the compact cache of the build (numbers only; no image is shown) ---------------------------------------------------
CACHE = compact_root() / E["id"]


def cached_records() -> list[dict]:
    return [json.loads(x) for x in (CACHE / "records.jsonl").read_text().splitlines()]


def check_verified_counts(recs: list[dict]) -> dict:
    """The cache against adapter_args.verified_counts: records, groups and classes per split; returns the manifest's
    adapter stats."""
    vc = E["adapter_args"]["verified_counts"]
    assert dict(Counter(r["split"] for r in recs)) == vc["records"]
    groups = defaultdict(set)
    for r in recs:
        groups[r["split"]].add(r["group"])
    assert {k: len(v) for k, v in groups.items()} == vc["groups"]
    assert not set.intersection(*groups.values()) if len(groups) > 1 else True   # a group sits on one side only
    for lab in E["labels"]:
        assert dict(Counter(r["split"] for r in recs if r["labels"] == [lab["native"]])) == vc[lab["native"]]
    assert {r["official_split"] for r in recs} == {"train"} and all(len(r["labels"]) == 1 for r in recs)
    return json.loads((CACHE / "manifest.json").read_text())["adapter_stats"]


@pytest.mark.skipif(not (CACHE / "records.jsonl").is_file(), reason="PAPILA cache not built")
def test_real_cache_matches_verified_counts():
    recs = cached_records()
    stats = check_verified_counts(recs)
    assert stats["eye:OD"] == stats["eye:OS"] == 244 and stats["identical_groups"] == 0
    assert len({r["group"] for r in recs}) == 244 and all(r["group"].startswith("papila_patient_") for r in recs)
