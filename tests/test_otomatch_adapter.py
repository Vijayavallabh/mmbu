"""OtoMatch (otomatch): the member-review rules on real member names (455 kept, the Thumbs.db caches skipped), the label
table reader (quoted names), patient keys and OT capture-time sessions, patient groups merged over copies, a
conflicting-label copy dropped and counted, byte copies, the layout guards, the registry entry and its ledger row.
Real-data tests (skipped when the extracted release or its cache is not on disk) check the per-class counts, the two
cross-id copies and that no test or validation member was ever written."""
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
from data_engine.adapters.custom import otomatch as m
from data_engine.download import _excluded, _extract_cfg, raw_dir
from data_engine.registry.ledger import DATASETS, assert_dataset_approved, load_ledger

ENTRY = yaml.safe_load((DATASETS / "otomatch_eardrum.yaml").read_text())
REAL = raw_dir(ENTRY)
ROOT = "Tube_Effusion_Normal - 11_7_19"
TABLE = "_downloads/Image Names and Labels.xlsx"


# ---- member review (fetch_config otomatch.extract) ----------------------------------------------------------------------
REAL_NAMES = [f"{ROOT}/{n}" for n in (   # verbatim member names from OtoMatch.zip.members.txt (2026-11-28)
    "README.txt", "Effusion/AM156L.jpg", "Effusion/OT074511.jpg", "Effusion/AN341R.jpg", "Effusion/Ce95L.jpg",
    "Normal/GE78L_JedMEd.jpg", "Normal/AM10L.jpg", "Tube/GE32R.jpg", "Tube/GE67R.jpg", "Tube/AM14L.jpg")]


def test_member_rules_keep_the_images_and_skip_thumbs_and_split_names():
    cfg = _extract_cfg("otomatch")
    assert cfg["manual_reviewed"] is True
    assert not [n for n in REAL_NAMES if _excluded(n, cfg["exclude"])]
    for name in (f"{ROOT}/Effusion/Thumbs.db", f"{ROOT}/Normal/Thumbs.db", f"{ROOT}/Tube/Thumbs.db", f"{ROOT}/test/x.jpg",
                 f"{ROOT}/Test/x.jpg", f"{ROOT}/val/x.jpg", f"{ROOT}/Validation/x.jpg", f"{ROOT}/VAL/x.jpg",
                 "val/x.jpg", "__MACOSX/x", f"{ROOT}/.DS_Store", ".DS_Store"):
        assert _excluded(name, cfg["exclude"]), name


# ---- helpers ------------------------------------------------------------------------------------------------------------
def _xlsx(path: Path, rows: list[list[str]]) -> None:
    strings: list[str] = []
    body = []
    for r, row in enumerate(rows, 1):
        cells = []
        for c, v in enumerate(row):
            strings.append(str(v))
            cells.append(f'<c r="{chr(65 + c)}{r}" t="s"><v>{len(strings) - 1}</v></c>')
        body.append(f'<row r="{r}">{"".join(cells)}</row>')
    parts = {
        "xl/worksheets/sheet1.xml": f'<worksheet xmlns="{bmcells49._M}"><sheetData>{"".join(body)}</sheetData></worksheet>',
        "xl/workbook.xml": (f'<workbook xmlns="{bmcells49._M}" xmlns:r="{bmcells49._R}"><sheets>'
                            '<sheet name="Sheet1" sheetId="1" r:id="rId1"/></sheets></workbook>'),
        "xl/_rels/workbook.xml.rels": (f'<Relationships xmlns="{bmcells49._PR}"><Relationship Id="rId1" Type="ws" '
                                       'Target="worksheets/sheet1.xml"/></Relationships>'),
        "xl/sharedStrings.xml": f'<sst xmlns="{bmcells49._M}">' + "".join(f"<si><t>{escape(s)}</t></si>" for s in strings)
                                + "</sst>",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        for name, xml in parts.items():
            z.writestr(name, xml)


def _scene(seed: int, size: int = 64) -> np.ndarray:
    small = np.random.default_rng(seed).integers(0, 256, (6, 6, 3), dtype=np.uint8)
    return np.asarray(Image.fromarray(small).resize((size, size), Image.BICUBIC))


def _save(path: Path, a: np.ndarray, quality: int = 95) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a).save(path, quality=quality)


IMAGES = {"Effusion": ["AM1L.jpg", "AM1R.jpg", "AM8R.jpg", "AN8R.jpg", "OT080000.jpg", "OT080500.jpg", "OT090000.jpg"],
          "Normal": ["CE2L.jpg", "Ce2R.jpg", "AM3L.jpg"],
          "Tube": ["GE4R.jpg", "GE5R.jpg", "GE7L_JedMEd.jpg", "AM3R.jpg"]}
COUNTS = {k: len(v) for k, v in IMAGES.items()}


def make_raw(tmp: Path, images: dict = IMAGES) -> Path:
    raw = tmp / "raw"
    base = raw / ROOT
    seed = 0
    for c, names in images.items():
        for n in names:
            seed += 1
            _save(base / c / n, _scene(500 + seed))
    (base / "Tube/GE5R.jpg").write_bytes((base / "Tube/GE4R.jpg").read_bytes())             # byte copy across ids
    _save(base / "Effusion/AN8R.jpg", np.asarray(Image.open(base / "Effusion/AM8R.jpg")), 90)  # re-encoded copy ('AN' typo)
    (base / "README.txt").write_text("There are three classes")
    _xlsx(raw / TABLE, [["Image Name", "Label"]] + [[f"'{n}'", c] for c, names in images.items() for n in names])
    (raw / "download_log.jsonl").write_text("{}\n")
    return raw


def _entry(**args) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({"expected_counts": COUNTS, **args})
    return e


def _run(raw: Path, **args):
    st = Counter()
    recs = list(iter_dataset(_entry(**args), raw, raw.parent / "work", st, source="raw"))
    return {Path(r["relpath"]).name: r for r in recs}, st


# ---- unit pieces ------------------------------------------------------------------------------------------------------------
def test_patient_key_and_sessions():
    assert m.patient_key("AM75L.jpg") == m.patient_key("AM75R.jpg") == "AM75"
    assert m.patient_key("Ce95L.jpg") == m.patient_key("CE95R.jpg") == "CE95"
    assert m.patient_key("GE78L_JedMEd.jpg") == "GE78" and m.patient_key("OT074511.jpg") is None
    s = m.ot_sessions(["OT074511.jpg", "OT074623.jpg", "OT080417.jpg", "OT081312.jpg", "OT213607.jpg", "AM1L.jpg"], 600)
    assert s == {"OT074511.jpg": "OT074511", "OT074623.jpg": "OT074511", "OT080417.jpg": "OT080417",
                 "OT081312.jpg": "OT080417", "OT213607.jpg": "OT213607"}
    assert m.OT_NAME.match("OT246000.jpg") is None and m.EAR_NAME.match("AM75.jpg") is None


def test_read_labels_strips_the_quotes(tmp_path):
    _xlsx(tmp_path / "t.xlsx", [["Image Name", "Label"], ["'AM1L.jpg'", "Effusion"], ["'CE2R.jpg'", "Normal"]])
    assert m.read_labels(tmp_path / "t.xlsx") == {"AM1L.jpg": "Effusion", "CE2R.jpg": "Normal"}
    _xlsx(tmp_path / "d.xlsx", [["Image Name", "Label"], ["'AM1L.jpg'", "Effusion"], ["AM1L.jpg", "Normal"]])
    with pytest.raises(AdapterError, match="twice"):
        m.read_labels(tmp_path / "d.xlsx")


# ---- adapter on a synthetic release ---------------------------------------------------------------------------------------
def test_records_groups_and_copies(tmp_path):
    raw = make_raw(tmp_path)
    by, st = _run(raw)
    assert len(by) == 14 - 1 and "GE5R.jpg" not in by and st["skip:duplicate_image"] == 1
    assert st["near_dup_pairs_cross_patient"] == 2 and st["byte_copy_pairs"] == 1 and st["conflicting_label_clusters"] == 0
    assert by["AM1L.jpg"]["group"] == by["AM1R.jpg"]["group"] == "AM1"
    assert by["Ce2R.jpg"]["group"] == by["CE2L.jpg"]["group"] == "CE2"
    assert by["AN8R.jpg"]["group"] == by["AM8R.jpg"]["group"] == "AM8"                    # merged over the copy
    assert by["GE4R.jpg"]["group"] == "GE4" and by["GE7L_JedMEd.jpg"]["group"] == "GE7"
    assert by["OT080000.jpg"]["group"] == by["OT080500.jpg"]["group"] == "OT080000" != by["OT090000.jpg"]["group"]
    assert by["AM3L.jpg"]["group"] == by["AM3R.jpg"]["group"] and st["patients_with_two_labels"] == 1   # Normal + Tube ear
    assert by["AM1L.jpg"]["ear"] == "L" and by["OT090000.jpg"]["ear"] is None
    assert Counter(r["labels"][0] for r in by.values()) == {"Effusion": 7, "Normal": 3, "Tube": 3}
    assert {r["official_split"] for r in by.values()} == {"train"} and not st.get("invalid_records")
    assert st["groups"] == len({r["group"] for r in by.values()}) == 8


def test_conflicting_label_copy_is_dropped_and_counted(tmp_path):
    images = copy.deepcopy(IMAGES)
    images["Tube"].append("MZ9L.jpg")
    raw = make_raw(tmp_path, images)
    base = raw / ROOT
    _save(base / "Tube/MZ9L.jpg", np.asarray(Image.open(base / "Normal/AM3L.jpg")), 90)    # a Normal ear filed as Tube
    by, st = _run(raw, expected_counts={**COUNTS, "Tube": 5})
    assert st["conflicting_label_clusters"] == 1 and st["skip:conflicting_label_cluster"] == 2
    assert "MZ9L.jpg" not in by and "AM3L.jpg" not in by and "AM3R.jpg" in by


@pytest.mark.parametrize("damage", ["extra_top", "extra_file", "bad_name", "table_label", "table_missing", "count",
                                    "unmapped", "two_folders"])
def test_layout_drift_raises(tmp_path, damage):
    raw = make_raw(tmp_path)
    base = raw / ROOT
    args = {}
    if damage == "extra_top":
        (raw / "OtoMatch extra").mkdir()
    elif damage == "extra_file":
        (base / "Tube" / "Thumbs.db").write_bytes(b"x")
    elif damage == "bad_name":
        (base / "Normal/AM3L.jpg").rename(base / "Normal/AM3.jpg")
    elif damage == "table_label":
        _xlsx(raw / TABLE, [["Image Name", "Label"]] + [[f"'{n}'", "Normal" if n == "AM1L.jpg" else c]
                                                        for c, names in IMAGES.items() for n in names])
    elif damage == "table_missing":
        _xlsx(raw / TABLE, [["Image Name", "Label"]] + [[f"'{n}'", c] for c, names in IMAGES.items() for n in names][1:])
    elif damage == "count":
        args = {"expected_counts": {**COUNTS, "Normal": 4}}
    elif damage == "unmapped":
        args = {"label_values": {"Effusion": "Effusion", "Normal": "Normal"}}
    else:
        _save(base / "Normal" / "AM1L.jpg", _scene(9))
    with pytest.raises(AdapterError):
        _run(raw, **args)


def test_no_usable_split_reads_nothing(tmp_path):
    e = _entry()
    e["split"]["use"] = ["val"]
    st = Counter()
    assert not list(iter_dataset(e, tmp_path / "missing_raw", None, st, source="raw"))
    assert st["skipped_split:train"] == 1


# ---- registry entry and ledger ----------------------------------------------------------------------------------------------
def test_registry_entry():
    a = ENTRY["adapter_args"]
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "otomatch"
    assert ENTRY["split"]["use"] == ["train"] and ENTRY["split"]["official"]["test"] == "none"
    assert {lab["native"] for lab in ENTRY["labels"]} == set(a["label_values"]) == set(a["label_values"].values()) == \
        {"Effusion", "Normal", "Tube"}
    assert a["expected_counts"] == {"Effusion": 179, "Normal": 179, "Tube": 96} and a["root"] == ROOT
    assert a["label_table"] == TABLE and a["ot_session_gap_s"] == 600 and a["near_dup_tiers"] == [[0.25, 4.0]]
    assert a["holdout_frac"] == 0.08 and not a["status"].startswith("PROPOSED") and "training_hold" not in ENTRY
    vc = a["verified_counts"]
    assert sum(vc["records"].values()) == 453 == sum(sum(vc[n].values()) for n in ("Effusion", "Normal", "Tube"))
    assert ENTRY["license"]["tier"] == "A" and ENTRY["mmbu_source_risk"] == "possible_source"
    refs = {r["filename"]: r for r in ENTRY["source"]["download"]}
    assert refs["OtoMatch.zip"]["md5"] == "03ee92b02c99757b408d08b6ae910daf"
    assert refs["Image Names and Labels.xlsx"]["md5"] == "dc9b64d9f527bb9c36d511a26eb3ba39"


def test_ledger_row_is_approved():
    row = load_ledger()["otomatch_eardrum"]
    assert row["status"] == "approved" and row["approved_by"]
    assert_dataset_approved("otomatch_eardrum")


# ---- real data (skipped when the release or its cache are not on disk) --------------------------------------------------
SPLIT_WORD = re.compile(r"test|valid|(^|[/_ -])val([/_ .-]|$)", re.I)


@pytest.mark.skipif(not (REAL / ROOT).is_dir() or not (REAL / TABLE).is_file(), reason="OtoMatch release not on disk")
def test_real_release_layout_and_counts():
    files = [p.relative_to(REAL).as_posix() for p in REAL.rglob("*") if p.is_file()
             and p.relative_to(REAL).parts[0] not in ("_downloads", "_derived")]
    assert len(files) == 455 + 1 and not [f for f in files if SPLIT_WORD.search(f) or f.endswith("Thumbs.db")]
    images = m.list_images(REAL, ROOT, ["Effusion", "Normal", "Tube"])
    table = m.read_labels(REAL / TABLE)
    assert set(images) == set(table) and len(images) == 454
    assert all(table[n] == p.parent.name for n, p in images.items())
    assert dict(Counter(table.values())) == ENTRY["adapter_args"]["expected_counts"]
    assert sum(n.startswith("OT") for n in images) == 23 and len(set(m.ot_sessions(sorted(images), 600).values())) == 8
    assert len({m.patient_key(n) for n in images if m.patient_key(n)}) == 332


@pytest.mark.skipif(not (REAL / "_derived" / "near_dup_pairs.json").is_file(), reason="OtoMatch near-duplicate cache not built")
def test_real_cross_id_copies():
    c = json.loads((REAL / "_derived" / "near_dup_pairs.json").read_text())
    assert c["settings"]["tiers"] == [[0.25, 4.0]] and len(c["images"]) == 454
    assert sorted((Path(a).name, Path(b).name) for a, b, _, _ in c["pairs"]) == [("AM341R.jpg", "AN341R.jpg"),
                                                                                 ("GE32R.jpg", "GE67R.jpg")]


@pytest.mark.skipif(not (compact_root() / "otomatch_eardrum" / "records.jsonl").is_file(), reason="OtoMatch cache not built")
def test_real_cache_matches_verified_counts():
    recs = [json.loads(x) for x in (compact_root() / "otomatch_eardrum" / "records.jsonl").read_text().splitlines()]
    vc = ENTRY["adapter_args"]["verified_counts"]
    per = defaultdict(Counter)
    groups = defaultdict(set)
    for r in recs:
        per[r["labels"][0]][r["split"]] += 1
        groups[r["split"]].add(r["group"])
        assert r["official_split"] == "train" and not SPLIT_WORD.search(r["relpath"])
    assert {k: dict(v) for k, v in per.items()} == {k: v for k, v in vc.items() if k not in ("records", "groups")}
    assert {k: len(v) for k, v in groups.items()} == vc["groups"]
    by = {Path(r["relpath"]).name: r for r in recs}
    assert "GE67R.jpg" not in by and by["AN341R.jpg"]["group"] == by["AM341R.jpg"]["group"] == "AM341"
    assert by["GE32L.jpg"]["group"] == by["GE32R.jpg"]["group"] == "GE32"                 # GE67's only image is the copy
