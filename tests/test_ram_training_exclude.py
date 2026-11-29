"""The RAM training_exclude ids file (data_engine/fetch_lists/ram_training_exclude.json, built by
data_engine.fetch_lists.ram_training_exclude): the drop list's patient groups plus the RAM-W600 cross-task patients (coordinator
decision 2026-11-28), and its wiring into the five RAM registry entries (build_shards.apply_exclusions)."""
import json
import re
import zipfile
from pathlib import Path

import pytest

from data_engine.build_shards import FETCH_LISTS, apply_exclusions
from data_engine.decontam import stage_ram_test as S
from data_engine.fetch_lists import ram_test_reference as F
from data_engine.fetch_lists import ram_training_exclude as X
from data_engine.registry.ledger import load_entries

GROUP = {"RAM-W600": r"\d{4}", "RAM-H1200-v1": r"[A-Z0-9]+_P\d{4}"}


def _committed() -> dict:
    return json.loads(X.OUT.read_text())


def _xlsx(path: Path, rows: list[list[str]]) -> None:
    """Minimal one-sheet ('Filtered') workbook with inline strings."""
    def ref(c, r):
        return f"{chr(65 + c)}{r}"
    body = "".join(f'<row r="{i + 1}">' + "".join(f'<c r="{ref(j, i + 1)}" t="inlineStr"><is><t>{v}</t></is></c>'
                                                  for j, v in enumerate(row)) + "</row>" for i, row in enumerate(rows))
    m = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    r = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/workbook.xml", f'<workbook xmlns="{m}" xmlns:r="{r}"><sheets><sheet name="Filtered" sheetId="1" '
                                      f'r:id="rId1"/></sheets></workbook>')
        z.writestr("xl/_rels/workbook.xml.rels", '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/'
                                                 'relationships"><Relationship Id="rId1" Target="worksheets/sheet1.xml"/>'
                                                 '</Relationships>')
        z.writestr("xl/worksheets/sheet1.xml", f'<worksheet xmlns="{m}"><sheetData>{body}</sheetData></worksheet>')


def _synthetic(tmp_path: Path) -> dict[str, Path]:
    """Allow list (training ids per task), member list (validation / test names per task) and drop list:
    0001 erosion-train + segmentation-test (cross-task, not listed), 0002 erosion-train + segmentation-val (cross-task,
    listed), 0003 segmentation-train + erosion-test (cross-task, the reverse), 0004 training only, EXT_0005 external."""
    allow = tmp_path / "allow_ids.json"
    allow.write_text(json.dumps({"segmentation_ids": ["0003_0001_L", "0004_0001_L"], "revision": "98af1c15xx",
                                 "erosion_ids": ["0001_0002_R", "0002_0001_R", "0004_0001_L"]}))
    files = {"BoneSegmentation/images/0001_0001_L.bmp": ("seg", "test"),
             "BoneSegmentation/images/0002_0003_L.bmp": ("seg", "val"),
             "BoneSegmentation/images/EXT_0004_0001_L.bmp": ("seg", "test"),
             "JointLocationDetection/images/0003_0002_R.bmp": ("ero", "test"),
             "JointLocationDetection/images/0009_0001_R.bmp": ("ero", "val")}
    members = tmp_path / "members.json"
    members.write_text(json.dumps({"files": {"RAM-W600": {p: {"task": t, "split": s, "bytes": 1, "sha256": "0"}
                                                          for p, (t, s) in files.items()},
                                             "RAM-H1200-v1": {}}}))
    drop = tmp_path / "drop.json"
    drop.write_text(json.dumps({"ids": ["0002", "0007", "HMCRD_P0001"], "built": "t0",
                                "training_exclude_patterns": S.TRAINING_EXCLUDE_PATTERNS}))
    meta = tmp_path / "Metadata.xlsx"
    _xlsx(meta, [["Mapped Image Stem", "PatientID", "InstitutionName"], ["0001_0002", "1", "HMCRD"],
                 ["0002_0001", "2", "SCGH"], ["0003_0001", "3", "HU"], ["0004_0001", "4", "TUOMC"],
                 ["0001_0001", "1", "HMCRD"]])
    return {"allow": allow, "members": members, "drop_list": drop, "metadata": meta}


def test_cross_task_patients_from_names_both_directions(tmp_path):
    p = _synthetic(tmp_path)
    got = X.build(**p)
    ct = got["parts"]["cross_task_patients"]
    assert ct["patients"] == {"erosion_train_segmentation_val_test": ["0001", "0002"],
                              "segmentation_train_erosion_val_test": ["0003"]}
    assert ct["in_ram_test_drop"] == ["0002"] and ct["added"] == ["0001", "0003"]
    assert ct["training_ids_added"] == {"0001": {"segmentation": [], "erosion": ["0001_0002_R"]},
                                        "0003": {"segmentation": ["0003_0001_L"], "erosion": []}}
    assert got["ids"] == ["0001", "0002", "0003", "0007", "HMCRD_P0001"] and "0004" not in got["ids"]
    assert got["counts"] == {"ids": 5, "ram_test_drop": 3, "cross_task_patients": 3, "cross_task_in_ram_test_drop": 1,
                             "cross_task_added": 2, "training_ids_added": 2}
    assert got["patterns"] == S.TRAINING_EXCLUDE_PATTERNS and set(got["entries"]) == set(F.ENTRIES)
    text = json.dumps(got)
    for vt in ("0001_0001_L", "0002_0003_L", "0003_0002_R", "0009_0001_R", "EXT_0004"):   # no validation / test name
        assert vt not in text
    assert X.same(got, {**got, "built": "other"}) and not X.same(got, {**got, "ids": []})


def test_build_refuses_overlap_external_training_ids_and_patient_mismatch(tmp_path):
    p = _synthetic(tmp_path)
    allow = json.loads(p["allow"].read_text())
    p["allow"].write_text(json.dumps({**allow, "erosion_ids": allow["erosion_ids"] + ["0001_0001_L"]}))
    with pytest.raises(ValueError, match="among the training"):
        X.build(**{**p, "metadata": None})
    p["allow"].write_text(json.dumps({**allow, "segmentation_ids": ["EXT_0004_0001_L"]}))
    with pytest.raises(ValueError, match="external-centre or malformed"):
        X.build(**{**p, "metadata": None})
    p["allow"].write_text(json.dumps(allow))
    _xlsx(p["metadata"], [["Mapped Image Stem", "PatientID"], ["0001_0002", "1"], ["0002_0001", "2"],
                          ["0003_0001", "30"], ["0004_0001", "4"]])
    with pytest.raises(ValueError, match="PatientID differs"):
        X.build(**p)


def test_committed_file_is_the_drop_list_plus_the_cross_task_patients():
    d, x = json.loads(S.DROP_LIST.read_text()), _committed()
    ct = x["parts"]["cross_task_patients"]
    patients = {g for by in ct["patients"].values() for g in by}
    assert x["parts"]["ram_test_drop"]["ids"] == d["ids"] and set(x["ids"]) == set(d["ids"]) | patients
    assert x["ids"] == sorted(set(x["ids"])) and all(re.fullmatch(r"\d{4}|[A-Z0-9]+_P\d{4}", g) for g in x["ids"])
    assert set(ct["added"]) == patients - set(d["ids"]) and set(ct["in_ram_test_drop"]) == patients & set(d["ids"])
    assert set(ct["training_ids_added"]) == set(ct["added"])
    assert all(i[:4] == g for g, t in ct["training_ids_added"].items() for ids in t.values() for i in ids)
    assert x["patterns"] == d["training_exclude_patterns"] and x["entries"] == \
        {e: rel for rel, r in F.RELEASES.items() for e in r["entries"]}
    assert x["counts"]["ids"] == len(x["ids"]) and x["since"] == "2026-11-28"
    if F.MEMBERS.exists():                                  # never a validation / test identifier
        text = X.OUT.read_text()
        assert not [v for files in F.load_selection().values() for p in files if Path(p).stem in text]


def test_committed_file_equals_a_fresh_build():
    if not (X.ALLOW.exists() and F.MEMBERS.exists() and X.METADATA.exists()):
        pytest.skip("RAM-W600 allow list, ram_test member list or Metadata.xlsx not on this machine")
    assert X.same(_committed(), X.build())


SAMPLE = {"RAM-W600": ("SvdHBEScoreClassification/train/0131_0001_R/Lunate.bmp", "0131"),
          "RAM-H1200-v1": ("SvdH_Scoring/SvdH_JSN_Scoring/train/JP_HU2_P0012_20200101_0001_R/SC.bmp", "HU2_P0012")}


def test_registry_entries_exclude_with_their_release_pattern():
    """Every RAM entry reads the one ids file with its own release's pattern, which finds its release's patient groups
    and nothing in the other release's paths (so one file serves both releases)."""
    entries, d = load_entries(), json.loads(S.DROP_LIST.read_text())
    for rel, r in F.RELEASES.items():
        other = "RAM-H1200-v1" if rel == "RAM-W600" else "RAM-W600"
        for eid in r["entries"]:
            te = entries[eid]["training_exclude"]
            assert te["ids_file"] == X.OUT.name and (FETCH_LISTS / te["ids_file"]).is_file()
            assert te["pattern"] == d["training_exclude_patterns"][rel] and te["since"] == "2026-11-28"
            assert re.findall(te["pattern"], SAMPLE[rel][0]) == [SAMPLE[rel][1]]
            assert re.fullmatch(GROUP[rel], SAMPLE[rel][1]) and re.findall(te["pattern"], SAMPLE[other][0]) == []


def test_apply_exclusions_drops_the_listed_and_cross_task_groups_in_the_caches():
    from data_engine.decontam.staging import cache_split_records
    entries, d, x = load_entries(), json.loads(S.DROP_LIST.read_text()), _committed()
    added, seen = set(x["parts"]["cross_task_patients"]["added"]), 0
    for eid in F.ENTRIES:
        recs, _ = cache_split_records(eid)
        if recs is None:
            continue
        seen += 1
        kept = apply_exclusions(entries[eid], recs)
        gone = {r["group"] for r in recs} - {r["group"] for r in kept}
        assert gone == set(d["entries"][eid]["groups"]) | (added & {r["group"] for r in recs}), eid
        assert not [r for r in kept if r["group"] in set(x["ids"])], eid
    if not seen:
        pytest.skip("no RAM compact cache on this machine")
