"""CE-NBI (cenbi): the member-review rules on real member names, the workbook / folder checks, patient groups merged over
image copies, conflicting-label groups and a folder / workbook source conflict dropped and counted, byte copies, the
layout guards, the three registry entries (one module, one holdout) and their ledger rows. Real-data tests (skipped when
the extracted release or its caches are not on disk) check the per-class counts, the merged patient pairs, and that no
test or validation member was ever written."""
import copy
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, compact_root, iter_dataset
from data_engine.adapters.custom import bmcells49
from data_engine.adapters.custom import cenbi as m
from data_engine.download import _excluded, _extract_cfg, raw_dir
from data_engine.registry.ledger import DATASETS, assert_dataset_approved, load_ledger

IDS = ("cenbi_histopathology", "cenbi_lesion_type", "cenbi_leukoplakia")
E = {i: yaml.safe_load((DATASETS / f"{i}.yaml").read_text()) for i in IDS}
REAL = raw_dir(E["cenbi_histopathology"])
TABLE = "Patients_List_Updated_Final.xlsx"
HEADER = ["Patient", "Histopathology", "Type of Lesion", "Leukoplakia", "Number of Images", "Image Size"]


# ---- member review (fetch_config cenbi.extract) ---------------------------------------------------------------------
REAL_NAMES = [   # verbatim member names from Larynx_CE-NBI_Dataset.zip.members.txt (2026-11-28)
    TABLE, "Benign/Amyloidosis/Patient055/P055 (1).jpg", "Benign/Namboo_node/Patient208/P208 (93).jpg",
    "Benign/Reinkes_edema/Patient166/P166 (10).jpg", "Benign/Low_grade_dysplasia/Patient017/P017 (72).jpg",
    "Malignant/Carcinoma_in_situ/Patient013/P013 (60).jpg", "Malignant/High_grade_dysplasia/Patient148/P148 (9).jpg",
    "Malignant/SCC/Patient092/P092 (1).jpg", "Benign/Hyperplasia/Patient039/P039 (30).jpg",
]


def test_member_rules_keep_every_real_member_and_skip_split_names():
    cfg = _extract_cfg("cenbi")
    assert cfg["manual_reviewed"] is True
    assert not [n for n in REAL_NAMES if _excluded(n, cfg["exclude"])]
    for name in ("test/Benign/x.jpg", "Benign/Test/x.jpg", "TEST/x.jpg", "validation/x.jpg", "Valid/x.jpg", "VALID_list.xlsx",
                 "__MACOSX/Benign/._x.jpg", "Benign/.DS_Store", ".DS_Store"):
        assert _excluded(name, cfg["exclude"]), name


# ---- synthetic release -----------------------------------------------------------------------------------------------
def _xlsx(path: Path, rows: list[list]) -> None:
    """One worksheet 'Final' through a shared-string table, as Excel writes it."""
    strings: list[str] = []
    body = []
    for r, row in enumerate(rows, 1):
        cells = []
        for c, v in enumerate(row):
            if v == "":
                continue
            ref = f"{chr(65 + c)}{r}"
            if isinstance(v, int):
                cells.append(f'<c r="{ref}"><v>{v}</v></c>')
            else:
                strings.append(str(v))
                cells.append(f'<c r="{ref}" t="s"><v>{len(strings) - 1}</v></c>')
        body.append(f'<row r="{r}">{"".join(cells)}</row>')
    parts = {
        "xl/worksheets/sheet1.xml": f'<worksheet xmlns="{bmcells49._M}"><sheetData>{"".join(body)}</sheetData></worksheet>',
        "xl/workbook.xml": (f'<workbook xmlns="{bmcells49._M}" xmlns:r="{bmcells49._R}"><sheets>'
                            '<sheet name="Final" sheetId="1" r:id="rId1"/></sheets></workbook>'),
        "xl/_rels/workbook.xml.rels": (f'<Relationships xmlns="{bmcells49._PR}"><Relationship Id="rId1" Type="ws" '
                                       'Target="worksheets/sheet1.xml"/></Relationships>'),
        "xl/sharedStrings.xml": f'<sst xmlns="{bmcells49._M}">' + "".join(f"<si><t>{escape(s)}</t></si>" for s in strings)
                                + "</sst>",
    }
    with zipfile.ZipFile(path, "w") as z:
        for name, xml in parts.items():
            z.writestr(name, xml)


def _scene(seed: int, size: int = 64) -> np.ndarray:
    small = np.random.default_rng(seed).integers(0, 256, (6, 6, 3), dtype=np.uint8)
    return np.asarray(Image.fromarray(small).resize((size, size), Image.BICUBIC))


def _save(path: Path, a: np.ndarray, quality: int = 95) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a).save(path, quality=quality)


FOLDERS = {"Benign/Cyst": "Cyst", "Benign/Reinkes_edema": "Reinke’s edema", "Malignant/SCC": "SCC"}
# patient: (folder, workbook histopathology, workbook type of lesion, leukoplakia, images)
PATIENTS = {"Patient001": ("Benign/Cyst", "Cyst", "Benign", "No", 3),
            "Patient002": ("Benign/Reinkes_edema", "Reinke’s edema", "Benign", "No", 3),
            "Patient003": ("Malignant/SCC", "SCC", "Malignant", "Yes", 3),
            "Patient004": ("Malignant/SCC", "SCC", "Benign", "Yes", 2),          # folder / workbook disagree (cf. Patient092)
            "Patient005": ("Benign/Cyst", "Cyst", "Benign", "Yes", 2),           # holds a byte copy of a Patient001 image
            "Patient006": ("Benign/Reinkes_edema", "Reinke’s edema", "Benign", "No", 3)}   # a re-encoded Patient003 image
MODES = {
    "histopathology": {"label_values": {"Cyst": "Cyst", "Reinke’s edema": "Reinke’s edema", "SCC": "SCC"},
                       "expected_counts": {"Cyst": 5, "Reinke’s edema": 6, "SCC": 5}, "expected_source_conflicts": []},
    "lesion_type": {"label_values": {"Benign": "Benign", "Malignant": "Malignant"},
                    "expected_counts": {"Benign": 11, "Malignant": 5}, "expected_source_conflicts": ["Patient004"]},
    "leukoplakia": {"label_values": {"Yes": "leukoplakia", "No": "no leukoplakia"},
                    "expected_counts": {"leukoplakia": 7, "no leukoplakia": 9}, "expected_source_conflicts": []},
}
ENTRY_OF = {"histopathology": "cenbi_histopathology", "lesion_type": "cenbi_lesion_type", "leukoplakia": "cenbi_leukoplakia"}


def make_raw(tmp: Path, patients: dict = PATIENTS, table_rows: list | None = None) -> Path:
    raw = tmp / "raw"
    seed = 0
    for p, (folder, *_, n) in patients.items():
        num = p[-3:]
        for k in range(1, n + 1):
            seed += 1
            _save(raw / folder / p / f"P{num} ({k}).jpg", _scene(1000 + seed))
    raw.joinpath("Benign/Reinkes_edema/Patient002/P002 (3).jpg").write_bytes(
        raw.joinpath("Benign/Reinkes_edema/Patient002/P002 (1).jpg").read_bytes())      # copy inside one patient
    raw.joinpath("Benign/Cyst/Patient005/P005 (1).jpg").write_bytes(
        raw.joinpath("Benign/Cyst/Patient001/P001 (2).jpg").read_bytes())               # byte copy across patients
    src = np.asarray(Image.open(raw / "Malignant/SCC/Patient003/P003 (1).jpg"))
    _save(raw / "Benign/Reinkes_edema/Patient006/P006 (2).jpg", src, quality=90)        # re-encoded copy across patients
    rows = table_rows or ([HEADER] + [[p, h, t, lk, n, "64*64 pixels"] for p, (_, h, t, lk, n) in patients.items()]
                          + [["", "", "", "", sum(v[-1] for v in patients.values()), ""]])
    _xlsx(raw / TABLE, rows)
    (raw / "_downloads").mkdir()
    (raw / "download_log.jsonl").write_text("{}\n")
    return raw


def _entry(kind: str, **args) -> dict:
    """The registry entry of mode `kind` on the synthetic release; args override adapter_args (also 'mode')."""
    e = copy.deepcopy(E[ENTRY_OF[kind]])
    e["adapter_args"].update({"folder_classes": FOLDERS, **MODES[kind], **args})
    e["labels"] = [{"native": v, "target": v.lower(), "provenance": "test"}
                   for v in sorted(set(e["adapter_args"]["label_values"].values()))]
    return e


def _run(raw: Path, kind: str, **args):
    st = Counter()
    recs = list(iter_dataset(_entry(kind, **args), raw, raw.parent / "work", st, source="raw"))
    return {r["relpath"]: r for r in recs}, st


def test_histopathology_groups_copies_and_conflicts(tmp_path):
    raw = make_raw(tmp_path)
    by, st = _run(raw, "histopathology")
    assert st["patients"] == 6 and st["cross_patient_links"] == 2 and st["merged_patient_groups"] == 2
    assert st["conflicting_label_clusters"] == 1 and st["skip:conflicting_label_cluster"] == 6      # 003 + 006 (SCC / Reinke's)
    assert st["skip:duplicate_image"] == 2 and st["label_source_conflict_patients"] == 0
    assert len(by) == 16 - 6 - 2 and st["groups"] == 3
    assert {r["patient"] for r in by.values()} == {"Patient001", "Patient002", "Patient004", "Patient005"}
    assert "Benign/Cyst/Patient005/P005 (1).jpg" not in by and "Benign/Cyst/Patient001/P001 (2).jpg" in by
    assert "Benign/Reinkes_edema/Patient002/P002 (3).jpg" not in by
    assert {r["group"] for r in by.values() if r["patient"] in ("Patient001", "Patient005")} == {"Patient001"}
    assert Counter(r["labels"][0] for r in by.values()) == {"Cyst": 4, "Reinke’s edema": 2, "SCC": 2}
    assert {r["official_split"] for r in by.values()} == {"train"} and not st.get("invalid_records")
    assert (raw / "_derived" / "near_dup_pairs.json").exists()


def test_lesion_type_drops_the_source_conflict_and_keeps_same_label_groups(tmp_path):
    raw = make_raw(tmp_path)
    by, st = _run(raw, "lesion_type")
    assert st["label_source_conflict_patients"] == 1 and st["skip:label_source_conflict"] == 2   # Patient004
    assert st["conflicting_label_clusters"] == 1 and st["skip:conflicting_label_cluster"] == 6   # 003 + 006 (Malignant / Benign)
    assert {r["patient"] for r in by.values()} == {"Patient001", "Patient002", "Patient005"}
    assert Counter(r["labels"][0] for r in by.values()) == {"Benign": 6}
    with pytest.raises(AdapterError, match="label-source conflicts"):
        _run(raw, "lesion_type", expected_source_conflicts=[])


def test_leukoplakia_drops_every_mixed_group(tmp_path):
    raw = make_raw(tmp_path)
    by, st = _run(raw, "leukoplakia")
    assert st["conflicting_label_clusters"] == 2 and st["skip:conflicting_label_cluster"] == 5 + 6
    assert {r["patient"] for r in by.values()} == {"Patient002", "Patient004"}
    assert Counter(r["labels"][0] for r in by.values()) == {"no leukoplakia": 2, "leukoplakia": 2}


def test_one_holdout_for_the_three_modes(tmp_path):
    raw = make_raw(tmp_path)
    sides = defaultdict(set)
    for mode in MODES:
        by, _ = _run(raw, mode)
        for r in by.values():
            sides[r["patient"]].add((r["group"], r["split"]))
    assert all(len(v) == 1 for v in sides.values())


@pytest.mark.parametrize("damage", ["extra_top", "extra_folder", "bad_name", "two_folders", "count", "histo",
                                    "expected", "mode", "no_total"])
def test_layout_drift_raises(tmp_path, damage):
    raw = make_raw(tmp_path)
    mode, args = "histopathology", {}
    if damage == "extra_top":
        (raw / "readme.txt").write_text("x")
    elif damage == "extra_folder":
        (raw / "Benign/Polyp/Patient009").mkdir(parents=True)
    elif damage == "bad_name":
        (raw / "Benign/Cyst/Patient001/P001 (1).jpg").rename(raw / "Benign/Cyst/Patient001/P002 (1).jpg")
    elif damage == "two_folders":
        (raw / "Malignant/SCC/Patient001").mkdir()
        _save(raw / "Malignant/SCC/Patient001/P001 (9).jpg", _scene(7))
    elif damage == "count":
        (raw / "Benign/Cyst/Patient001/P001 (3).jpg").unlink()
    elif damage == "histo":
        rows = [HEADER] + [[p, "Polyp" if p == "Patient002" else h, t, lk, n, ""] for p, (_, h, t, lk, n) in PATIENTS.items()]
        _xlsx(raw / TABLE, rows + [["", "", "", "", 16, ""]])
    elif damage == "expected":
        args = {"expected_counts": {"Cyst": 5, "Reinke’s edema": 6, "SCC": 4}}
    elif damage == "mode":
        args = {"mode": "something"}
    else:
        _xlsx(raw / TABLE, [HEADER] + [[p, h, t, lk, n, ""] for p, (_, h, t, lk, n) in PATIENTS.items()])
    with pytest.raises(AdapterError):
        _run(raw, mode, **args)


def test_no_usable_split_reads_nothing(tmp_path):
    e = _entry("histopathology")
    e["split"]["use"] = ["val"]
    st = Counter()
    assert not list(iter_dataset(e, tmp_path / "missing_raw", None, st, source="raw"))
    assert st["skipped_split:train"] == 1


def test_source_value_and_patient_groups():
    row = {"Histopathology": "SCC", "Type of Lesion": "Benign", "Leukoplakia": "Yes"}
    assert m.source_value("histopathology", "Malignant/SCC", row) == ("SCC", None)
    value, why = m.source_value("lesion_type", "Malignant/SCC", row)
    assert value == "Malignant" and "workbook" in why
    assert m.source_value("leukoplakia", "Malignant/SCC", row) == ("Yes", None)
    with pytest.raises(AdapterError):
        m.source_value("other", "Malignant/SCC", row)
    patient_of = {"a/P1/x": "P1", "a/P2/y": "P2", "a/P3/z": "P3", "a/P3/w": "P3"}
    groups, n = m.patient_groups(["P1", "P2", "P3"], patient_of, {"a/P1/x": "h1", "a/P2/y": "h2", "a/P3/z": "h1",
                                                                  "a/P3/w": "h4"}, [])
    assert groups == {"P1": "P1", "P2": "P2", "P3": "P1"} and n == 1


# ---- registry entries and ledger ------------------------------------------------------------------------------------------
def test_registry_entries():
    a0 = E["cenbi_histopathology"]["adapter_args"]
    for eid, e in E.items():
        a = e["adapter_args"]
        assert e["adapter"] == "custom" and e["source"]["download_group"] == "cenbi" and e["split"]["use"] == ["train"]
        assert e["split"]["official"]["test"] == "none" and e["split"]["group_key"] == "patient_id"
        assert a["label_table"] == TABLE and a["label_sheet"] == "Final" and a["folder_classes"] == a0["folder_classes"]
        assert a["near_dup_tiers"] == [[0.25, 4.0]] and a["holdout_frac"] == 0.08 and not a["status"].startswith("PROPOSED")
        assert {lab["native"] for lab in e["labels"]} == set(a["label_values"].values()) == set(a["expected_counts"])
        assert sum(a["expected_counts"].values()) == 11144
        vc = a["verified_counts"]
        natives = [lab["native"] for lab in e["labels"]]
        assert sum(vc["records"].values()) == sum(sum(vc[n].values()) for n in natives), eid
        assert vc["records"]["holdout"] == 750 and vc["groups"]["holdout"] == 15, eid
        assert e["license"]["tier"] == "A" and e["mmbu_source_risk"] == "possible_source"
        ref = e["source"]["download"][0]
        assert ref["filename"] == "Larynx_CE-NBI_Dataset.zip" and ref["bytes"] == 1411475854
        assert ref["md5"] == "17425958e554782ee2ccbaa066b44258"
    assert E["cenbi_histopathology"]["adapter_args"]["mode"] == "histopathology"
    assert E["cenbi_lesion_type"]["adapter_args"]["expected_source_conflicts"] == ["Patient092"]
    assert E["cenbi_leukoplakia"]["adapter_args"]["label_values"] == {"Yes": "leukoplakia", "No": "no leukoplakia"}
    assert set(a0["label_values"]) == set(a0["folder_classes"].values())      # the 16 workbook values
    assert "Reinke’s edema" in a0["label_values"] and "Papilloma" in a0["label_values"]
    assert "training_hold" not in E["cenbi_histopathology"] and "training_hold" not in E["cenbi_lesion_type"]
    hold = E["cenbi_leukoplakia"]["training_hold"]
    assert hold["since"] == "2026-11-28" and "umbrella effect" in hold["reason"]


def test_ledger_rows_are_approved():
    led = load_ledger()
    for eid in IDS:
        assert led[eid]["status"] == "approved" and led[eid]["approved_by"]
        assert_dataset_approved(eid)


# ---- real data (skipped when the release or its caches are not on disk) ----------------------------------------------
SPLIT_WORD = re.compile(r"test|valid|(^|[/_ -])val([/_ .-]|$)", re.I)


@pytest.mark.skipif(not (REAL / TABLE).is_file(), reason="CE-NBI release not extracted on disk")
def test_real_release_layout_and_counts():
    files = [p.relative_to(REAL).as_posix() for p in REAL.rglob("*") if p.is_file()
             and p.relative_to(REAL).parts[0] not in ("_downloads", "_derived")]
    assert len(files) == 11145 + 1                                          # the members + download_log.jsonl
    assert not [f for f in files if SPLIT_WORD.search(f)]                   # no test or validation member on disk
    rows = m.read_patients(REAL / TABLE, "Final")
    a = E["cenbi_histopathology"]["adapter_args"]
    layout = m.list_layout(REAL, TABLE, a["folder_classes"])
    m.check_tables(layout, rows, a["folder_classes"])
    assert len(layout) == 210 and sum(len(f) for _, f in layout.values()) == 11144
    for eid in IDS:
        b = E[eid]["adapter_args"]
        got = Counter()
        for p, (folder, imgs) in layout.items():
            got[b["label_values"][m.source_value(b["mode"], folder, rows[p])[0]]] += len(imgs)
        assert dict(got) == b["expected_counts"], eid
    assert [p for p, (folder, _) in layout.items() if m.source_value("lesion_type", folder, rows[p])[1]] == ["Patient092"]
    members = (REAL / "_downloads" / "Larynx_CE-NBI_Dataset.zip.members.txt").read_text().splitlines()
    assert all(ln.startswith("keep\t") for ln in members if not ln.startswith("#")) and len(members) == 11145 + 2


@pytest.mark.skipif(not (REAL / "_derived" / "near_dup_pairs.json").is_file(), reason="CE-NBI near-duplicate cache not built")
def test_real_cross_patient_copies():
    c = json.loads((REAL / "_derived" / "near_dup_pairs.json").read_text())
    assert c["settings"]["tiers"] == [[0.25, 4.0]] and len(c["images"]) == 11144
    linked = {tuple(sorted((a.split("/")[2], b.split("/")[2]))) for a, b, _, _ in c["pairs"]}
    assert linked == {("Patient060", "Patient061"), ("Patient148", "Patient166"), ("Patient155", "Patient178")}
    assert max(p[3] for p in c["pairs"]) <= 4.0 and len(c["pairs"]) == 116


def _cache(eid: str) -> list[dict] | None:
    f = compact_root() / eid / "records.jsonl"
    return [json.loads(x) for x in f.read_text().splitlines()] if f.is_file() else None


@pytest.mark.skipif(any(not (compact_root() / i / "records.jsonl").is_file() for i in IDS),
                    reason="CE-NBI compact caches not built")
def test_real_caches_match_verified_counts_and_share_one_holdout():
    side = {}
    for eid in IDS:
        recs = _cache(eid)
        vc = E[eid]["adapter_args"]["verified_counts"]
        per = defaultdict(Counter)
        for r in recs:
            per[r["labels"][0]][r["split"]] += 1
            assert r["official_split"] == "train" and not SPLIT_WORD.search(r["relpath"])
            assert side.setdefault(r["patient"], (r["group"], r["split"])) == (r["group"], r["split"])
        assert {k: dict(v) for k, v in per.items()} == {k: v for k, v in vc.items() if k not in ("records", "groups")}, eid
        assert dict(Counter(r["split"] for r in recs)) == vc["records"], eid
        groups = defaultdict(set)
        for r in recs:
            groups[r["split"]].add(r["group"])
        assert {k: len(v) for k, v in groups.items()} == vc["groups"], eid
    hist = {r["patient"] for r in _cache("cenbi_histopathology")}
    assert not hist & {"Patient060", "Patient061", "Patient148", "Patient166"}
    les = {r["patient"]: r["group"] for r in _cache("cenbi_lesion_type")}
    assert "Patient092" not in les and les["Patient061"] == les["Patient060"] == "Patient060"
    leu = {r["patient"] for r in _cache("cenbi_leukoplakia")}
    assert not leu & {"Patient060", "Patient061", "Patient148", "Patient166", "Patient155", "Patient178"}
