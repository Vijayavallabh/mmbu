"""OCTA-500 (octa500_disease, octa500_artery_vein_faz): the adapter on a synthetic release (name-only layout checks: the
files must be exactly the allow-list's and of training ids; checksums; the identical-file rule for one scan under two ids;
the workbook rules; one record per class with the FAZ box; grey-level, size and registration checks), the allow-list and
placement module (selection rules, the committed list, placement refused without an approved ledger row and verified file
by file), the registry entries and the fetch_config globs; on the build host, the placed files and the two compact caches
against the allow-list and adapter_args.verified_counts."""
import copy
import hashlib
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, compact_root, iter_dataset
from data_engine.adapters.custom import octa500 as m
from data_engine.adapters.custom.ram_common import largest_component_box
from data_engine.download import _excluded, _extract_cfg, raw_dir
from data_engine.fetch_lists import octa500_files as F
from data_engine.guard import ComplianceError
from data_engine.registry.ledger import DATASETS, row_for

D, S = "octa500_disease", "octa500_artery_vein_faz"
E = {k: yaml.safe_load((DATASETS / f"{k}.yaml").read_text()) for k in (D, S)}
SIDE = {"OCTA_6mm": 10, "OCTA_3mm": 8}
IDS = {"OCTA_6mm": [10001, 10002, 10003], "OCTA_3mm": [10301, 10302, 10303]}
PAIR = [f"OCTA_3mm/Projection Maps/OCTA(ILM_OPL)/{i}.bmp" for i in (10302, 10303)]
ROWS = {"OCTA_6mm": [("10001", "NORMAL"), ("10002", "AMD"), ("10003", "OTHERS"), ("10250", "DR")],
        "OCTA_3mm": [("10301", "DR"), ("10302", "NORMAL"), ("10303", "NORMAL"), ("10450", "CNV")]}


def _xlsx(path: Path, rows: list[list[str]], numeric_ids: bool = False) -> None:
    """Minimal workbook (the parts ram_common.read_xlsx reads): inline strings, or numbers in the first column."""
    def cell(j, i, v):
        ref = f"{chr(65 + j)}{i + 1}"
        if numeric_ids and j == 0 and i > 0:
            return f'<c r="{ref}"><v>{v}</v></c>'
        return f'<c r="{ref}" t="inlineStr"><is><t>{v}</t></is></c>'
    body = "".join(f'<row r="{i + 1}">' + "".join(cell(j, i, v) for j, v in enumerate(row)) + "</row>"
                   for i, row in enumerate(rows))
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    r = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/workbook.xml", f'<workbook xmlns="{ns}" xmlns:r="{r}"><sheets><sheet name="Sheet1" sheetId="1" '
                                      f'r:id="rId1"/></sheets></workbook>')
        z.writestr("xl/_rels/workbook.xml.rels", '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/'
                                                 'relationships"><Relationship Id="rId1" Target="worksheets/sheet1.xml"/>'
                                                 '</Relationships>')
        z.writestr("xl/worksheets/sheet1.xml", f'<worksheet xmlns="{ns}"><sheetData>{body}</sheetData></worksheet>')


def _bmp(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8)).save(path, format="BMP")


def _maps(n: int, shift: int = 0) -> dict[str, np.ndarray]:
    """Binary 0/255 label maps of an n x n image: an artery row, a vein row, a 2 x 2 FAZ near the centre."""
    a, v, f = (np.zeros((n, n), np.uint8) for _ in range(3))
    a[1, 1:n - 1] = 255
    v[n - 2, 1:n - 1] = 255
    c = n // 2 - 1 + shift
    f[c:c + 2, c:c + 2] = 255
    return {"GT_Artery": a, "GT_Vein": v, "GT_FAZ": f}


def _record(path: Path, entries: list[str], workbook: bool = False) -> dict:
    data = path.read_bytes()
    if workbook:
        return {"bytes": len(data), "git_blob_sha1": hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest(),
                "entries": entries, "kind": "workbook", "subject": None}
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "entries": entries}


def make_raw(tmp: Path, rows=ROWS, numeric_ids=False) -> tuple[Path, Path]:
    """(raw dir, allow-list path) of a synthetic release: 3 + 3 subjects, 10302 and 10303 one scan with different FAZ."""
    raw = tmp / "raw" / "octa500"
    root = raw / "_downloads"
    files = {}
    for sub, ids in IDS.items():
        n = SIDE[sub]
        for i in ids:
            maps = _maps(n, shift=1 if i == 10303 else 0)
            img = np.full((n, n), 40, np.uint8)
            if i == 10303:                                       # the same scan as 10302: identical projection bytes
                img = np.full((n, n), 40, np.uint8)
            base = _maps(n)
            img[base["GT_Artery"] > 0] = 200
            img[base["GT_Vein"] > 0] = 180
            img[base["GT_FAZ"] > 0] = 10
            img[0, 0] = (i % 7) * 3 if i not in (10302, 10303) else 0      # distinct bytes per subject except the pair
            p = f"{sub}/Projection Maps/OCTA(ILM_OPL)/{i}.bmp"
            _bmp(root / p, img)
            files[p] = [D, S]
            for folder, arr in maps.items():
                q = f"Label/{folder}/{i}.bmp"
                _bmp(root / q, arr)
                files[q] = [S]
        wb = root / sub / "Text labels.xlsx"
        _xlsx(wb, [["ID", "Gender", "Age", "OS/OD", "Disease"]] +
              [[sid, "M", "50", "OD", dis] for sid, dis in rows[sub]], numeric_ids=numeric_ids)
        files[f"{sub}/Text labels.xlsx"] = [D]
    allow = {"files": {p: _record(root / p, ent, workbook=p.endswith(".xlsx")) for p, ent in files.items()}}
    path = tmp / "allow.json"
    path.write_text(json.dumps(allow))
    return raw, path


def entry(eid: str, allow: Path, **over) -> dict:
    e = copy.deepcopy(E[eid])
    e["adapter_args"].update({"allow_list": str(allow), "expected_subjects": {"OCTA_6mm": 3, "OCTA_3mm": 3},
                              "image_size": {s: [n, n] for s, n in SIDE.items()}, "identical_groups": [PAIR]})
    if eid == S:
        e["adapter_args"]["expected_kept_subjects"] = 4
    else:
        e["adapter_args"]["expected_kept_counts"] = None       # the real release's counts (registry), not this one's
    e["adapter_args"].update(over)
    return e


def run(raw: Path, allow: Path, eid: str, **over):
    stats = Counter()
    return list(iter_dataset(entry(eid, allow, **over), raw, raw.parent / "work", stats, source="raw")), stats


def rels(recs):
    return sorted(r["relpath"] for r in recs)


# ---- disease ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("numeric_ids", [False, True])
def test_disease_records(tmp_path, numeric_ids):
    raw, allow = make_raw(tmp_path, numeric_ids=numeric_ids)
    recs, st = run(raw, allow, D)
    got = {r["subject"]: r["labels"][0] for r in recs}
    assert got == {"10001": "NORMAL", "10002": "AMD", "10301": "DR", "10302": "NORMAL"}
    assert st["drop:label_null:OTHERS"] == 1 and st["drop:identical_copy"] == 1 and st["identical_groups"] == 1
    assert st["table_rows_not_training"] == 2                     # 10250 (v3 validation) and 10450 (validation)
    assert {r["official_split"] for r in recs} == {"train"}
    assert all(r["image"].endswith(".bmp") and r["relpath"] == Path(r["image"]).relative_to(raw / "_downloads").as_posix()
               for r in recs)
    assert {r["subject"]: r["size"] for r in recs}["10301"] == [8, 8]
    assert {r["subject"]: r["fov"] for r in recs}["10001"] == "OCTA_6mm"
    assert {r["subject"]: r["group"] for r in recs} == {"10001": "10001", "10002": "10002", "10301": "10301",
                                                         "10302": "10302"}


def test_disease_expected_kept_counts_is_enforced(tmp_path):
    """Counts of the workbook values after the identical-file rule (10303, the copy of 10302, dropped; OTHERS still
    counted: it is dropped later, as a null native)."""
    raw, allow = make_raw(tmp_path)
    recs, _ = run(raw, allow, D, expected_kept_counts={"NORMAL": 2, "AMD": 1, "OTHERS": 1, "DR": 1})
    assert len(recs) == 4
    with pytest.raises(AdapterError):
        run(raw, allow, D, expected_kept_counts={"NORMAL": 3, "AMD": 1, "OTHERS": 1, "DR": 1})


def test_disease_conflict_drops_both_ids_of_the_scan(tmp_path):
    rows = {**ROWS, "OCTA_3mm": [("10301", "DR"), ("10302", "NORMAL"), ("10303", "AMD"), ("10450", "CNV")]}
    raw, allow = make_raw(tmp_path, rows=rows)
    recs, st = run(raw, allow, D)
    assert sorted(r["subject"] for r in recs) == ["10001", "10002", "10301"]
    assert st["drop:identical_label_conflict"] == 2 and st["identical_label_conflict_groups"] == 1


@pytest.mark.parametrize("problem", ["column", "value", "twice", "missing_row", "bad_id", "wrong_subset", "out_of_range"])
def test_workbook_problems_raise(tmp_path, problem):
    rows = copy.deepcopy(ROWS)
    over = {}
    if problem == "column":
        over = {"table_columns": {"id": "ID", "disease": "Diagnosis"}}
    elif problem == "value":
        rows["OCTA_6mm"][1] = ("10002", "ERM")
    elif problem == "twice":
        rows["OCTA_6mm"].append(("10001", "AMD"))
    elif problem == "missing_row":
        rows["OCTA_6mm"] = rows["OCTA_6mm"][1:]
    elif problem == "bad_id":
        rows["OCTA_6mm"].append(("subject 7", "AMD"))
    elif problem == "wrong_subset":
        rows["OCTA_6mm"].append(("10301", "AMD"))                   # a 3 mm training subject in the 6 mm workbook
    else:
        rows["OCTA_6mm"].append(("10460", "AMD"))                   # a 3 mm test subject in the 6 mm workbook
    raw, allow = make_raw(tmp_path, rows=rows)
    with pytest.raises(AdapterError):
        run(raw, allow, D, **over)


# ---- structures ------------------------------------------------------------------------------------------------------
def test_structure_records_one_class_each_with_the_faz_box(tmp_path):
    raw, allow = make_raw(tmp_path)
    recs, st = run(raw, allow, S)
    subjects = ["10001", "10002", "10003", "10301"]                 # 10302 / 10303: one scan, two label sets: both dropped
    assert sorted({r["subject"] for r in recs}) == subjects
    assert st["drop:identical_label_conflict"] == 2 and st["records"] == 12
    assert Counter(r["labels"][0] for r in recs) == {"Artery": 4, "Vein": 4, "FAZ": 4}
    for r in recs:
        assert r["relpath"].endswith("#" + r["labels"][0].lower()) and r["mask_labels"] == r["labels"]
        assert r["mask_values"] == {"1": r["labels"][0]} and r["group"] == r["subject"]
        lm = np.asarray(Image.open(r["mask"]))
        assert lm.dtype == np.uint8 and set(np.unique(lm)) == {0, 1} and list(lm.shape[::-1]) == r["size"]
        assert (r["boxes"] != []) == (r["labels"] == ["FAZ"])
    faz = {r["subject"]: r for r in recs if r["labels"] == ["FAZ"]}
    assert faz["10001"]["boxes"] == [[4.0, 4.0, 2.0, 2.0]] and faz["10001"]["box_labels"] == ["FAZ"]
    assert faz["10301"]["boxes"] == [[3.0, 3.0, 2.0, 2.0]]
    by_subject = {}
    for r in recs:
        by_subject.setdefault(r["subject"], set()).add(r["split"])
    assert all(len(v) == 1 for v in by_subject.values())             # the three records of a subject share the holdout


def test_structure_masks_are_cached_and_rebuilt_on_change(tmp_path):
    raw, allow = make_raw(tmp_path)
    run(raw, allow, S)
    dst = raw / "_derived" / "masks" / "GT_FAZ" / "10001.png"
    mtime = dst.stat().st_mtime_ns
    run(raw, allow, S)
    assert dst.stat().st_mtime_ns == mtime                           # same source digest and threshold: reused
    run(raw, allow, S, mask_threshold=200)
    assert dst.stat().st_mtime_ns != mtime


def test_empty_mask_gives_no_record(tmp_path):
    raw, allow = make_raw(tmp_path)
    p = raw / "_downloads" / "Label/GT_Artery/10002.bmp"
    _bmp(p, np.zeros((10, 10), np.uint8))
    data = json.loads(allow.read_text())
    data["files"]["Label/GT_Artery/10002.bmp"] = _record(p, [S])
    allow.write_text(json.dumps(data))
    recs, st = run(raw, allow, S)
    assert st["skip:empty_mask:Artery"] == 1 and st["records"] == 11


@pytest.mark.parametrize("problem", ["levels", "size", "misregistered"])
def test_label_map_problems_raise(tmp_path, problem):
    raw, allow = make_raw(tmp_path)
    name = "Label/GT_Vein/10001.bmp"
    p = raw / "_downloads" / name
    maps = _maps(10)
    if problem == "levels":
        arr = maps["GT_Vein"].copy()
        arr[arr > 0] = 128
        _bmp(p, arr)
    elif problem == "size":
        _bmp(p, np.zeros((9, 10), np.uint8))
    else:                                                            # artery and vein maps moved onto the background
        for folder, row in (("GT_Artery", 6), ("GT_Vein", 7)):
            arr = np.zeros((10, 10), np.uint8)
            arr[row, 1:9] = 255
            _bmp(raw / "_downloads" / f"Label/{folder}/10001.bmp", arr)
    data = json.loads(allow.read_text())
    for q in data["files"]:
        if q.startswith("Label/") and q.endswith("/10001.bmp"):
            data["files"][q] = _record(raw / "_downloads" / q, [S])
    allow.write_text(json.dumps(data))
    with pytest.raises(AdapterError):
        run(raw, allow, S)


# ---- layout and checksums (both modes) -------------------------------------------------------------------------------
@pytest.mark.parametrize("eid", [D, S])
@pytest.mark.parametrize("problem", ["extra_test_id", "extra_volume", "missing", "checksum", "listed_test_id",
                                     "other_projection", "subjects", "identical_unrecorded", "identical_not_found"])
def test_layout_drift_raises(tmp_path, monkeypatch, eid, problem):
    raw, allow = make_raw(tmp_path)
    root = raw / "_downloads"
    data = json.loads(allow.read_text())
    over = {}
    if problem == "extra_test_id":                                   # a test subject's file is never read: scan stops
        _bmp(root / "Label/GT_FAZ/10260.bmp", np.zeros((10, 10), np.uint8))
        monkeypatch.setattr(m, "checked_digest", lambda *a: pytest.fail("a file was read"))
    elif problem == "extra_volume":
        _bmp(root / "OCTA_6mm/OCTA/10001/1.bmp", np.zeros((10, 10), np.uint8))
        monkeypatch.setattr(m, "checked_digest", lambda *a: pytest.fail("a file was read"))
    elif problem == "missing":
        (root / "OCTA_6mm/Projection Maps/OCTA(ILM_OPL)/10002.bmp").unlink()
    elif problem == "checksum":
        p = root / "OCTA_6mm/Projection Maps/OCTA(ILM_OPL)/10002.bmp"
        b = bytearray(p.read_bytes())
        b[-1] ^= 1
        p.write_bytes(bytes(b))
    elif problem == "listed_test_id":
        _bmp(root / "Label/GT_FAZ/10260.bmp", np.zeros((10, 10), np.uint8))
        data["files"]["Label/GT_FAZ/10260.bmp"] = _record(root / "Label/GT_FAZ/10260.bmp", [S])
    elif problem == "other_projection":
        _bmp(root / "OCTA_6mm/Projection Maps/OCTA(FULL)/10001.bmp", np.zeros((10, 10), np.uint8))
        data["files"]["OCTA_6mm/Projection Maps/OCTA(FULL)/10001.bmp"] = _record(
            root / "OCTA_6mm/Projection Maps/OCTA(FULL)/10001.bmp", [D, S])
    elif problem == "subjects":
        over = {"expected_subjects": {"OCTA_6mm": 3, "OCTA_3mm": 2}}
    elif problem == "identical_unrecorded":
        over = {"identical_groups": []}
    else:
        over = {"identical_groups": [PAIR, ["OCTA_6mm/Projection Maps/OCTA(ILM_OPL)/10001.bmp",
                                            "OCTA_6mm/Projection Maps/OCTA(ILM_OPL)/10002.bmp"]]}
    allow.write_text(json.dumps(data))
    with pytest.raises(AdapterError):
        run(raw, allow, eid, **over)


def test_expected_kept_subjects_is_enforced(tmp_path):
    raw, allow = make_raw(tmp_path)
    with pytest.raises(AdapterError):
        run(raw, allow, S, expected_kept_subjects=6)


def test_hidden_bookkeeping_is_ignored_and_other_entry_files_may_be_absent(tmp_path):
    raw, allow = make_raw(tmp_path)
    (raw / "_downloads" / ".manual_index.json").write_text("{}")
    (raw / "_downloads" / ".hf_staging" / "x").mkdir(parents=True)
    (raw / "_downloads" / ".hf_staging" / "x" / "10260.bmp").write_bytes(b"\0")
    for p in (raw / "_downloads" / "Label").rglob("*.bmp"):             # the disease row stamped and placed alone
        p.unlink()
    recs, _ = run(raw, allow, D)
    assert len(recs) == 4
    with pytest.raises(AdapterError):
        run(raw, allow, S)


@pytest.mark.parametrize("eid", [D, S])
def test_no_usable_split_reads_nothing(tmp_path, monkeypatch, eid):
    raw, allow = make_raw(tmp_path)
    e = entry(eid, allow)
    e["split"]["use"] = ["val"]
    monkeypatch.setattr(m, "checked_digest", lambda *a: pytest.fail("a file was read"))
    assert list(iter_dataset(e, raw, tmp_path / "work", Counter(), source="raw")) == []


def test_both_entries_hold_out_the_same_subjects(tmp_path):
    raw, allow = make_raw(tmp_path)
    d, _ = run(raw, allow, D, holdout_frac=0.5)
    s, _ = run(raw, allow, S, holdout_frac=0.5)
    split_d = {r["subject"]: r["split"] for r in d}
    split_s = {r["subject"]: r["split"] for r in s}
    assert {k: split_s[k] for k in split_d if k in split_s} == {k: split_d[k] for k in split_d if k in split_s}


# ---- registry, fetch_config and the committed allow-list --------------------------------------------------------------
def test_registry_entries():
    d, s = E[D], E[S]
    for e in (d, s):
        a = e["adapter_args"]
        assert e["adapter"] == "custom" and e["source"]["download_group"] == "octa500" and e["split"]["use"] == ["train"]
        assert e["license"]["tier"] == "A" and e["license"]["url"] == "https://creativecommons.org/licenses/by/4.0/"
        assert e["license"]["needs_human"].startswith("(0) STAMPED by the user on 2026-12-03")
        assert "docs/ledger_decisions/2026-12-03h.json" in " ".join(e["license"]["needs_human"].split())
        assert a["status"].startswith("BUILT 2026-12-03") and a["cross_entry_check"].startswith("done 2026-12-03")
        assert e["split"]["group_key"] == "subject_id" and a["holdout_frac"] == 0.08
        assert a["train_ids"] == {"OCTA_6mm": [10001, 10180], "OCTA_3mm": [10301, 10440]}
        assert a["expected_subjects"] == {"OCTA_6mm": 180, "OCTA_3mm": 140}
        assert a["image_size"] == {"OCTA_6mm": [400, 400], "OCTA_3mm": [304, 304]}
        assert a["projection"] == "OCTA(ILM_OPL)" and a["root"] == "_downloads"
        assert a["allow_list"] == "fetch_lists/octa500_files.json" and a["identical_groups"] == F.IDENTICAL
        assert e["metadata"]["submodality"] == "oct angiography" and e["mmbu_source_risk"] == "possible_source"
    assert d["source"]["download"] == s["source"]["download"]
    (ref,) = d["source"]["download"]
    assert ref["method"] == "manual" and ref["ref"] == "https://ieee-dataport.org/open-access/octa-500"
    assert F.REVISION in " ".join(ref["needs_human"].split())
    assert {k: v for k, v in d["license"].items() if k not in ("attribution", "needs_human")} == \
        {k: v for k, v in s["license"].items() if k not in ("attribution", "needs_human")}
    assert d["adapter_args"]["mode"] == "disease" and s["adapter_args"]["mode"] == "structures"
    assert {lab["native"] for lab in d["labels"]} == {v for v in d["adapter_args"]["label_values"].values() if v}
    assert d["adapter_args"]["label_values"]["OTHERS"] is None
    # the workbooks' disease values of the 320 training subjects (member review 2026-12-03), 10388 dropped as the copy
    assert d["adapter_args"]["expected_kept_counts"] == {"NORMAL": 166, "OTHERS": 55, "AMD": 34, "DR": 41, "CNV": 10,
                                                          "CSC": 7, "RVO": 6}
    assert [t["type"] for t in d["tasks"]] == ["ungrounded_classification"]
    assert [t["type"] for t in s["tasks"]] == ["grounded_mask", "detection"]
    assert {lab["native"] for lab in s["labels"]} == set(s["adapter_args"]["label_dirs"]) == {"Artery", "Vein", "FAZ"}
    assert s["adapter_args"]["box_class"] == "FAZ" and s["adapter_args"]["expected_kept_subjects"] == 318


def test_committed_allow_list():
    data = F.load()                                                  # repo / revision / exact path set / training ids
    files = data["files"]
    assert data["n_files"] == len(files) == 1282 and data["bytes"] == sum(r["bytes"] for r in files.values()) == 168366291
    assert data["counts"] == {"GT_Artery": 320, "GT_FAZ": 320, "GT_Vein": 320, "projection": 320, "workbook": 2}
    assert data["identical_groups"] == F.IDENTICAL
    for p, r in files.items():
        if r["kind"] == "workbook":
            assert len(r["git_blob_sha1"]) == 40 and r["entries"] == [D]
        else:
            assert len(r["sha256"]) == 64 and F.training_id(r["subject"])
            assert r["bytes"] == F.SIZE_EXCEPTIONS.get(p, F.BMP_BYTES[F.subset_of(r["subject"])])
    subjects = {r["subject"] for r in files.values() if r["subject"]}
    assert subjects == set(range(10001, 10181)) | set(range(10301, 10441))


@pytest.mark.parametrize("eid", [D, S])
def test_real_allow_list_passes_the_name_checks(tmp_path, eid):
    """The registry's adapter_args (train_ids, projection, expected_subjects) against the committed allow-list, on empty
    stand-in files at the real paths (names only: scan reads no content)."""
    raw = tmp_path / "octa500"
    for p in F.load()["files"]:
        (raw / "_downloads" / p).parent.mkdir(parents=True, exist_ok=True)
        (raw / "_downloads" / p).touch()
    s = m.scan(Context(E[eid], raw, tmp_path / "work", E[eid]["adapter_args"], Counter()))
    assert len(s["projections"]) == 320 and Counter(s["subset"].values()) == {"OCTA_6mm": 180, "OCTA_3mm": 140}
    if eid == D:
        assert s["labels"] == {} and sorted(s["workbooks"]) == ["OCTA_3mm", "OCTA_6mm"]
    else:
        assert s["workbooks"] == {} and {k: len(v) for k, v in s["labels"].items()} == \
            {f: 320 for f in E[S]["adapter_args"]["label_dirs"].values()}


RAW = raw_dir(E[D])


@pytest.mark.parametrize("eid", [D, S])
def test_real_files_match_the_allow_list(eid):
    if not all((RAW / "_downloads" / p).exists() for p, r in F.load()["files"].items() if eid in r["entries"]):
        pytest.skip(f"the files of {eid} are not placed (ledger stamp pending)")
    ctx = Context(E[eid], RAW, RAW.parent / f"{RAW.name}__work", E[eid]["adapter_args"], Counter())
    s = m.scan(ctx)                                                   # names: exactly the allow-list, training ids only
    for rel in list(s["projections"].values()) + [p for v in s["labels"].values() for p in v.values()] + \
            list(s["workbooks"].values()):
        m.checked_digest(ctx, s, rel)                                 # every placed file is the listed one


def test_fetch_config_globs():
    cfg = _extract_cfg("octa500")
    assert cfg["manual_reviewed"] is True
    for p in F.load()["files"]:
        assert not _excluded(p, cfg["exclude"]), p
    for p in ("Label/GT_FAZ/10181.bmp", "Label/GT_Artery/10240.bmp", "Label/GT_Vein/10300.bmp",
              "OCTA_6mm/Projection Maps/OCTA(ILM_OPL)/10255.bmp", "OCTA_3mm/Projection Maps/OCTA(ILM_OPL)/10441.bmp",
              "OCTA_3mm/Projection Maps/OCTA(ILM_OPL)/10500.bmp", "Label/GT_FAZ/10460.bmp",
              "OCTA_6mm/OCTA/10001/1.bmp", "OCTA_6mm/OCT/10001/1.bmp", "OCTA_6mm/Projection Maps/OCT(FULL)/10001.bmp",
              "OCTA_3mm/Projection Maps/OCTA(OPL_BM)/10301.bmp", "OCTA_3mm/Projection Maps/OCTA(FULL)/10301.bmp",
              "Label/GT_Capillary/10001.bmp", "Label/GT_LargeVessel/10001.bmp", "Label/GT_CAVF/10001.bmp",
              "Label/GT_FAZ3D/10001.mat", "Label/GT_Layers/10001.mat", "Label.zip", "OCTA_6mm_part7.zip",
              "__MACOSX/x", "OCTA_6mm/.DS_Store"):
        assert _excluded(p, cfg["exclude"]), p


# ---- the allow-list module -------------------------------------------------------------------------------------------
def _meta() -> dict:
    out = {}
    for p, w in F.wanted().items():
        if w["kind"] == "workbook":
            out[p] = {"bytes": 1000, "sha256": None, "lfs_bytes": None, "blob_id": "b" * 40}
        else:
            sha = hashlib.sha256(p.encode()).hexdigest()
            out[p] = {"bytes": F.SIZE_EXCEPTIONS.get(p, F.BMP_BYTES[w["subset"]]), "sha256": sha, "lfs_bytes": None}
    for p in F.IDENTICAL[0][1:]:
        out[p]["sha256"] = out[F.IDENTICAL[0][0]]["sha256"]
    return out


def test_wanted_and_check_path():
    want = F.wanted()
    assert len(want) == 1282 and Counter(w["kind"] for w in want.values())["projection"] == 320
    assert all(w["subject"] is None or F.training_id(w["subject"]) for w in want.values())
    with pytest.raises(ValueError, match="validation or test"):
        F.check_path("Label/GT_FAZ/10181.bmp")
    with pytest.raises(ValueError, match="validation or test"):
        F.check_path("OCTA_3mm/Projection Maps/OCTA(ILM_OPL)/10441.bmp")
    with pytest.raises(ValueError, match="allow-list"):
        F.check_path("Label/GT_Capillary/10001.bmp")
    assert F.check_path("Label/GT_FAZ/10180.bmp")["entries"] == [S]


@pytest.mark.parametrize("problem", [None, "missing", "no_lfs", "size", "lfs_size", "identical", "workbook"])
def test_select_rules(problem):
    meta = _meta()
    if problem == "missing":
        meta.pop("Label/GT_Vein/10005.bmp")
    elif problem == "no_lfs":
        meta["Label/GT_Vein/10005.bmp"]["sha256"] = None
    elif problem == "size":
        meta["Label/GT_Vein/10005.bmp"]["bytes"] += 2
    elif problem == "lfs_size":
        meta["Label/GT_Vein/10005.bmp"]["lfs_bytes"] = 5
    elif problem == "identical":
        meta["Label/GT_Vein/10005.bmp"]["sha256"] = meta["Label/GT_Vein/10006.bmp"]["sha256"]
    elif problem == "workbook":
        meta["OCTA_6mm/Text labels.xlsx"]["blob_id"] = None
    if problem is None:
        data = F.select(meta)
        assert data["n_files"] == 1282 and data["identical_groups"] == F.IDENTICAL
        assert json.loads(F.dumps(data)) == data                      # one line per file, still valid JSON
    else:
        with pytest.raises(ValueError):
            F.select(meta)


def _place_setup(tmp_path, approve: set[str]):
    paths = ["OCTA_6mm/Text labels.xlsx", "OCTA_6mm/Projection Maps/OCTA(ILM_OPL)/10001.bmp", "Label/GT_FAZ/10001.bmp"]
    content = {p: f"bytes of {p}".encode() for p in paths}
    files = {}
    for p in paths:
        w = F.wanted()[p]
        b = content[p]
        rec = {"bytes": len(b), "kind": w["kind"], "subject": w["subject"], "entries": w["entries"]}
        if w["kind"] == "workbook":
            rec["git_blob_sha1"] = hashlib.sha1(f"blob {len(b)}\0".encode() + b).hexdigest()
        else:
            rec["sha256"] = hashlib.sha256(b).hexdigest()
        files[p] = rec
    entries = {k: copy.deepcopy(v) for k, v in E.items()}
    ledger = {}
    for k, e in entries.items():
        row = row_for(e)
        if k in approve:
            row.update(status="approved", approved_by="tester", approved_date="2026-12-03")
        ledger[k] = row
    return {"files": files}, entries, ledger, content


def test_place_refuses_without_an_approved_row(tmp_path):
    allow, entries, ledger, _ = _place_setup(tmp_path, approve=set())
    with pytest.raises(ComplianceError):
        F.place(raw_root=tmp_path, allow=allow, ledger=ledger, entries=entries,
                fetch=lambda *a: pytest.fail("fetched"), visibility=lambda: "public")
    assert not (tmp_path / "octa500").exists()


def test_place_puts_only_verified_files_of_approved_entries(tmp_path):
    allow, entries, ledger, content = _place_setup(tmp_path, approve={D})
    asked = []

    def fetch(path, stage):
        asked.append(path)
        out = stage / path
        out.parent.mkdir(parents=True, exist_ok=True)
        data = content[path]
        out.write_bytes(data if path.endswith(".xlsx") else data[:-1] + b"X")   # the projection map arrives corrupted
        return out

    dry = F.place(raw_root=tmp_path, dry_run=True, allow=allow, ledger=ledger, entries=entries,
                  fetch=lambda *a: pytest.fail("fetched"), visibility=lambda: "public")
    assert dry["planned"] == 2 and dry["approved_entries"] == [D]
    res = F.place(raw_root=tmp_path, allow=allow, ledger=ledger, entries=entries, fetch=fetch, visibility=lambda: "public")
    assert sorted(asked) == ["OCTA_6mm/Projection Maps/OCTA(ILM_OPL)/10001.bmp", "OCTA_6mm/Text labels.xlsx"]
    drop = tmp_path / "octa500" / "_downloads"
    assert (drop / "OCTA_6mm/Text labels.xlsx").read_bytes() == content["OCTA_6mm/Text labels.xlsx"]
    assert not (drop / "OCTA_6mm/Projection Maps/OCTA(ILM_OPL)/10001.bmp").exists()
    assert not (drop / "Label").exists() and not (drop / ".hf_staging").exists()
    assert res["placed"] == 1 and list(res["rejected"]) == ["OCTA_6mm/Projection Maps/OCTA(ILM_OPL)/10001.bmp"]
    log = [json.loads(x) for x in (tmp_path / "octa500" / "download_log.jsonl").read_text().splitlines()]
    assert {x["file"]: x["placed"] for x in log} == {"OCTA_6mm/Text labels.xlsx": True,
                                                     "OCTA_6mm/Projection Maps/OCTA(ILM_OPL)/10001.bmp": False}
    assert all(x["method"] == "hf_mirror_placement" and x["revision"] == F.REVISION and x["entries"] == [D] for x in log)
    asked.clear()
    again = F.place(raw_root=tmp_path, allow=allow, ledger=ledger, entries=entries,
                    fetch=lambda p, s: fetch(p, s), visibility=lambda: "public")
    assert asked == ["OCTA_6mm/Projection Maps/OCTA(ILM_OPL)/10001.bmp"] and again["to_fetch"] == 1   # placed file kept


# ---- the compact caches of the build (numbers only; no image is shown) ------------------------------------------------
CACHES = {k: compact_root() / k for k in (D, S)}


def cached(eid: str) -> list[dict]:
    return [json.loads(x) for x in (CACHES[eid] / "records.jsonl").read_text().splitlines()]


def per_split(recs, keep=lambda r: True) -> dict:
    return dict(Counter(r["split"] for r in recs if keep(r)))


def check_verified_counts(eid: str, recs: list[dict]) -> dict:
    """The cache against adapter_args.verified_counts: records, groups, classes and subsets per split; returns the
    manifest."""
    vc = E[eid]["adapter_args"]["verified_counts"]
    assert per_split(recs) == vc["records"]
    groups = defaultdict(set)
    for r in recs:
        groups[r["split"]].add(r["group"])
    assert {k: len(v) for k, v in groups.items()} == vc["groups"]
    assert not groups["train"] & groups["holdout"]                    # a subject sits on one side only
    for lab in E[eid]["labels"]:
        assert per_split(recs, lambda r: r["labels"] == [lab["native"]]) == vc[lab["native"]]
    assert dict(Counter(r["fov"] for r in recs)) == vc["subsets"]
    assert {r["official_split"] for r in recs} == {"train"} and all(len(r["labels"]) == 1 for r in recs)
    subjects = {int(r["subject"]) for r in recs}
    assert all(F.training_id(s) for s in subjects) and 10388 not in subjects
    assert all(r["group"] == r["subject"] for r in recs)                # 10388 never yields, so no merged group shows
    manifest = json.loads((CACHES[eid] / "manifest.json").read_text())
    assert manifest["n_errors"] == 0 and manifest["verified"]["ok"] is True
    return manifest


@pytest.mark.skipif(not (CACHES[D] / "records.jsonl").is_file(), reason="octa500_disease cache not built")
def test_real_disease_cache():
    recs = cached(D)
    stats = check_verified_counts(D, recs)["adapter_stats"]
    assert len({r["subject"] for r in recs}) == len(recs) == 264 and "10333" in {r["subject"] for r in recs}
    assert all(r["size"] == ([400, 400] if r["fov"] == "OCTA_6mm" else [304, 304]) for r in recs)
    assert stats["identical_groups"] == 1 and stats["drop:identical_copy"] == 1
    assert stats["drop:label_null:OTHERS"] == 55 and stats["table_rows_not_training"] == 180
    assert stats["files_verified"] == 322


@pytest.mark.skipif(not (CACHES[S] / "records.jsonl").is_file(), reason="octa500_artery_vein_faz cache not built")
def test_real_structures_cache():
    recs = cached(S)
    stats = check_verified_counts(S, recs)["adapter_stats"]
    by_subject = defaultdict(list)
    for r in recs:
        by_subject[r["subject"]].append(r)
    assert len(by_subject) == 318 and {"10333", "10388"}.isdisjoint(by_subject)
    for rs in by_subject.values():
        assert sorted(r["labels"][0] for r in rs) == ["Artery", "FAZ", "Vein"] and len({r["split"] for r in rs}) == 1
    for r in recs:
        lm = np.asarray(Image.open(CACHES[S] / r["mask"]))
        assert lm.shape[::-1] == tuple(r["size"]) and set(np.unique(lm)) == {0, 1}
        assert r["mask_values"] == {"1": r["labels"][0]} and r["mask_labels"] == r["labels"]
        if r["labels"] == ["FAZ"]:                                      # one box: the mask's largest component
            assert r["box_labels"] == ["FAZ"] and r["boxes"] == [largest_component_box(lm.astype(bool))[0]]
        else:
            assert r["boxes"] == [] and r["box_labels"] == []
    assert sum(1 for r in recs if r["boxes"]) == 318
    assert stats["drop:identical_label_conflict"] == 2 and stats["vessel_contrast_checked"] == 318
    assert stats["FAZ_masks_with_several_components"] == 2 and stats["files_verified"] == 1280


@pytest.mark.skipif(not all((CACHES[k] / "records.jsonl").is_file() for k in (D, S)), reason="caches not built")
def test_real_caches_hold_out_the_same_subjects():
    split_d = {r["subject"]: r["split"] for r in cached(D)}
    split_s = {r["subject"]: r["split"] for r in cached(S)}
    common = set(split_d) & set(split_s)
    assert len(common) == 263 and {k: split_d[k] for k in common} == {k: split_s[k] for k in common}
