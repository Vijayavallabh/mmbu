"""FETAL_PLANES_DB official test images as the reference set fpdb_test (docs/compliance.md section 4, user approval
2026-11-28), on a small synthetic FETAL_PLANES_ZENODO.zip: the split table (only the name, patient and partition columns
are kept; 'Train ' = '0 ' selects the test rows), the copy of exactly the test images into the reference-only folder (no
byte of a training image, the .xlsx or README is read; the archive must be the registered one), the 'images' kind of
build_reference_hashes on that layout, the staging entry point and the npz checks. Staging itself waits for the user's
archive."""
import copy
import hashlib
import io
import json
import types
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import data_engine.decontam.build_reference_hashes as B
from data_engine.decontam import stage_fpdb_test as S
from data_engine.decontam.hashing import DIHEDRAL
from data_engine.fetch_lists import fpdb_test_reference as F
from data_engine.fetchers import member_spans
from data_engine.guard import ComplianceError
from data_engine.registry.ledger import load_entries, load_ledger
from tests.test_arcade_test_reference import texture

HEADER = "Image_name;Patient_num;Plane;Brain_plane;Operator;US_Machine;Train "
SMALL = {"rows": 6, "test": 3, "train": 3, "test_patients": 2, "train_patients": 2}


def _rows(drift: str = "") -> list[str]:
    """CSV rows laid out like FETAL_PLANES_DB_data.csv: patients 1-2 train ('1 '), 3-4 test ('0 ')."""
    rows = [("Patient00001_Plane2_1_of_2", "1", "Fetal abdomen", "Not A Brain", "Op. 1", "Voluson E6", "1 "),
            ("Patient00001_Plane3_2_of_2", "1", "Fetal brain", "Trans-thalamic", "Op. 1", "Voluson E6", "1 "),
            ("Patient00002_Plane1_1_of_1", "2", "Other", "Not A Brain", "Op. 2", "Aloka", "1 "),
            ("Patient00003_Plane5_1_of_2", "3", "Fetal femur", "Not A Brain", "Op. 3", "Aloka", "0 "),
            ("Patient00003_Plane6_2_of_2", "3", "Fetal thorax", "Not A Brain", "Op. 3", "Aloka", "0 "),
            ("Patient00004_Plane4_1_of_1", "4", "Maternal cervix", "Not A Brain", "Op. 1", "Other", "0 ")]
    if drift == "patient":
        rows[3] = rows[3][:1] + ("1",) + rows[3][2:]           # a test row of a training patient
    if drift == "value":
        rows[5] = rows[5][:6] + ("2 ",)
    return [HEADER] + [";".join(r) for r in rows]


def _png(seed: int) -> bytes:
    buf = io.BytesIO()
    texture(seed, size=(120, 90)).convert("L").save(buf, format="PNG")
    return buf.getvalue()


def _zip(path: Path, rows=None, drop_member: str | None = None) -> dict[str, bytes]:
    rows = _rows() if rows is None else rows
    members = {F.TABLE: ("\n".join(rows) + "\n").encode(), "FETAL_PLANES_DB_data.xlsx": b"PK-xlsx", "README.md": b"readme"}
    for k, ln in enumerate(rows[1:]):
        members[f"{F.IMAGE_ROOT}/{ln.split(';')[0]}.png"] = _png(100 + k)
    if drop_member:
        members.pop(drop_member)
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{F.IMAGE_ROOT}/", b"")
        for n, data in members.items():
            z.writestr(n, data)
    return members


def _group(tmp_path: Path, **kw) -> tuple[Path, dict, dict]:
    """group/_downloads/FETAL_PLANES_ZENODO.zip, the 2026-10-11-style download_log line of the registered ref, and
    registry entries whose registered md5 is the synthetic archive's. Returns (group, entries, members)."""
    group = tmp_path / "fetal_planes_db"
    arc = group / "_downloads" / F.ARCHIVE
    members = _zip(arc, **kw)
    data = arc.read_bytes()
    entries = copy.deepcopy(load_entries())
    ref = entries[F.ENTRY]["source"]["download"][0]["ref"]
    for eid in F.ENTRIES:
        entries[eid]["source"]["download"][0]["md5"] = hashlib.md5(data).hexdigest()
    (group / "download_log.jsonl").write_text(json.dumps({
        "dataset_id": "fetal_planes_db_brain_plane", "group": group.name,
        "files": [{"ref": ref, "file": "26b1e895f1_content", "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                   "extracted": True, "archive_deleted": True}]}) + "\n")
    return group, entries, members


def _ledger(entries: dict) -> dict:
    """The ledger with the terms hashes of the edited synthetic entries (the md5 is part of the download refs)."""
    from data_engine.registry.ledger import terms_hash
    led = copy.deepcopy(load_ledger())
    for eid in F.ENTRIES:
        led[eid] = {**led[eid], "terms_hash": terms_hash(entries[eid])}
    return led


# ---- the split table ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("eol,bom", [("\n", ""), ("\r\n", "﻿")])
def test_split_rows_keep_only_name_patient_and_partition(eol, bom):
    rows = F.split_rows((bom + eol.join(_rows()) + eol).encode())
    assert rows[0] == ("Patient00001_Plane2_1_of_2", "1", "1 ") and all(len(r) == 3 for r in rows)
    assert [r[2] for r in rows] == ["1 "] * 3 + ["0 "] * 3                         # the trailing space survives
    assert not any("Fetal" in v or "Brain" in v for r in rows for v in r)            # labels are dropped
    with pytest.raises(ValueError, match="lack"):
        F.split_rows(b"Image_name;Patient_num;Plane\nx;1;y\n")


def test_test_names_are_the_test_rows_only():
    rows = F.split_rows(("\n".join(_rows()) + "\n").encode())
    members = [f"{F.IMAGE_ROOT}/{r[0]}.png" for r in rows]
    got = F.test_names(rows, members, SMALL)
    assert got == sorted(f"{F.IMAGE_ROOT}/{n}.png" for n in ("Patient00003_Plane5_1_of_2", "Patient00003_Plane6_2_of_2",
                                                               "Patient00004_Plane4_1_of_1"))
    assert all(F.TEST_IMAGE.match(n) for n in got)
    assert F.EXPECTED == {"rows": 12400, "test": 5271, "train": 7129, "test_patients": 896, "train_patients": 896}


@pytest.mark.parametrize("drift,members_drop,match", [
    ("patient", None, "expected|both"),            # a test row moved to a training patient: counts / patients differ
    ("value", None, "unknown"),                    # an unknown partition value
    ("", "Images/Patient00004_Plane4_1_of_1.png", "exactly one member"),
])
def test_test_names_refuse_drift(drift, members_drop, match):
    rows = F.split_rows(("\n".join(_rows(drift)) + "\n").encode())
    members = [f"{F.IMAGE_ROOT}/{r[0]}.png" for r in rows if f"{F.IMAGE_ROOT}/{r[0]}.png" != members_drop]
    with pytest.raises(ValueError, match=match):
        F.test_names(rows, members, SMALL)


# ---- copy from the synthetic archive ----------------------------------------------------------------------------------
class _Tracked(io.FileIO):
    reads: list = []

    def read(self, n=-1):
        pos = self.tell()
        data = super().read(n)
        if data:
            _Tracked.reads.append((pos, pos + len(data) - 1))
        return data


def test_receive_copies_only_the_test_images(tmp_path, monkeypatch):
    group, entries, members = _group(tmp_path)
    ref = group / "_reference_only" / "fpdb_test"
    _Tracked.reads = []
    monkeypatch.setattr(F, "zipfile", types.SimpleNamespace(ZipFile=lambda p: zipfile.ZipFile(_Tracked(str(p)))))
    line = F.receive(ref, group, _ledger(entries), entries, check_disk=False, expected=SMALL)
    want = sorted(n for n in members if n.startswith("Images/Patient0000") and ("Patient00003" in n or "Patient00004" in n))
    assert F.images_on_disk(ref) == want and all((ref / n).read_bytes() == members[n] for n in want)
    assert sorted(p.relative_to(ref).as_posix() for p in ref.rglob("*") if p.is_file()) == want   # nothing else written
    with zipfile.ZipFile(group / "_downloads" / F.ARCHIVE) as z:
        spans = member_spans(z.infolist(), z.start_dir)
    for name, (lo, hi) in spans.items():                            # no byte of a training image, the xlsx or README
        if name not in want and name != F.TABLE:
            assert not [(s, e) for s, e in _Tracked.reads if s <= hi and e >= lo], name
    assert line["method"] == "reference_only" and line["event"] == "reference_only_copy" and line["approval"] == F.APPROVAL
    assert line["names_count"] == 3 and line["test_patients"] == 2 and line["images_on_disk"] == 3
    assert {f["member"]: f["sha256"] for f in line["files"]} == {n: hashlib.sha256(members[n]).hexdigest() for n in want}
    stored = json.loads((group / "_fetch" / F.MEMBERS.name).read_text())
    assert stored["names"] == want and stored["names_sha256"] == line["names_sha256"]
    assert "Fetal" not in json.dumps(stored)                         # names only, no label


def test_copy_member_refuses_every_other_member(tmp_path):
    group, _, members = _group(tmp_path)
    with zipfile.ZipFile(group / "_downloads" / F.ARCHIVE) as z:
        for name in ("Images/Patient00001_Plane2_1_of_2.png", "FETAL_PLANES_DB_data.xlsx", "README.md", F.TABLE):
            with pytest.raises(ComplianceError, match="refused"):
                F.copy_member(z, name, tmp_path / "ref", {"Images/Patient00003_Plane5_1_of_2.png"})
    assert not (tmp_path / "ref").exists()


def test_receive_refuses_another_file_or_an_unapproved_entry(tmp_path):
    group, entries, _ = _group(tmp_path)
    ref = group / "_reference_only" / "fpdb_test"
    led = _ledger(entries)
    with pytest.raises(SystemExit, match="differ"):                  # the registered md5 (the real archive's)
        F.receive(ref, group, load_ledger(), load_entries(), check_disk=False, expected=SMALL)
    with open(group / "_downloads" / F.ARCHIVE, "ab") as f:          # changed after the download
        f.write(b"x")
    with pytest.raises(SystemExit, match="differ"):
        F.receive(ref, group, led, entries, check_disk=False, expected=SMALL)
    (group / "download_log.jsonl").write_text("")
    with pytest.raises(SystemExit, match="download_log"):
        F.receive(ref, group, led, entries, check_disk=False, expected=SMALL)
    pending = {**led, F.ENTRY: {**led[F.ENTRY], "status": "pending"}}
    with pytest.raises(ComplianceError):
        F.archive_check(group, pending, entries)
    assert not ref.exists()


def test_confirm_deleted_refuses_left_files_and_logs(tmp_path):
    group = tmp_path / "fetal_planes_db"
    ref = group / "_reference_only" / "fpdb_test"
    img = ref / "Images" / "x.png"
    img.parent.mkdir(parents=True)
    img.write_bytes(b"x")
    with pytest.raises(SystemExit, match="left"):
        F.confirm_deleted(ref, group, entries=())
    img.unlink()
    line = F.confirm_deleted(ref, group, entries=())
    assert line["event"] == "reference_only_deleted" and line["files_left"] == 0 and line["dataset_id"] == F.ENTRY


def test_reference_only_folder_is_not_an_adapter_path():
    for eid in F.ENTRIES:
        e = load_entries()[eid]
        assert e["source"]["download_group"] == F.GROUP_DIR.name and e["adapter_args"]["image_root"] == F.IMAGE_ROOT
        assert not F.REF_DIR.is_relative_to(F.GROUP_DIR / e["adapter_args"]["image_root"])
    assert F.REF_DIR.relative_to(F.GROUP_DIR).parts[0] == "_reference_only"
    assert S.SPEC == ("images", F.ENTRY, str(F.REF_DIR), F.IMAGE_GLOB)


# ---- staging ----------------------------------------------------------------------------------------------------------
def test_staged_set_checks_and_rehash(tmp_path, monkeypatch):
    group, entries, members = _group(tmp_path)
    ref, out = group / "_reference_only" / "fpdb_test", tmp_path / "out"
    F.receive(ref, group, _ledger(entries), entries, check_disk=False, expected=SMALL)
    names = F.member_names(group / "_fetch" / F.MEMBERS.name)
    before = dict(B.TEST_SPLIT_SETS)
    res = B.build_test_split_spec(S.SET_NAME, ("images", F.ENTRY, str(ref), F.IMAGE_GLOB), out_dir=out, workers=1)
    assert B.TEST_SPLIT_SETS == before and res["images"] == 3
    npz = out / f"{S.SET_NAME}.npz"
    got = S.check_npz(npz, names)
    assert got["images"] == 3 and got["per_group"] == {"test": 3} and got["variant_rows"]["raw"] == 3
    assert all(got["variant_rows"][f"raw@{op}"] == 3 for op in DIHEDRAL)
    assert S.rehash_check(npz, ref, names) == {"images_rehashed": 3, "rows_equal": True}
    with pytest.raises(ValueError, match="missing"):
        S.check_npz(npz, names + ["Images/extra.png"])
    z = np.load(npz, allow_pickle=False)
    assert all(len(r) == 16 and "png" not in r for r in z["ref_id"].tolist())


def test_build_refuses_the_live_reference_dir(monkeypatch, tmp_path):
    members = tmp_path / "m.json"
    members.write_text(json.dumps({"names": ["Images/a.png"], "names_count": 1, "names_sha256": "x"}))
    monkeypatch.setattr(F, "MEMBERS", members)
    with pytest.raises(SystemExit, match="staging only"):
        S.build(B.OUT_DIR)


def test_entry_code_is_the_staged_spec():
    assert eval("{" + S.ENTRY_CODE + "}") == {S.SET_NAME: S.SPEC}                   # noqa: S307 (our own literal)
    assert S.STAGING != B.OUT_DIR and S.SET_NAME not in B.REFERENCE_SETS
    assert B.TEST_SPLIT_SETS.get(S.SET_NAME, S.SPEC) == S.SPEC


def test_obstetric_entries_are_the_other_obstetric_ultrasound_entries():
    got = S.obstetric_entries()
    assert not set(got) & set(F.ENTRIES) and {"hc18_fetal_head", "fassd_fetal_abdomen"} <= set(got)
    # the 2026-12-04 specificity audit narrowed these from 'obstetrics & gynecology' to 'gynecology': still candidates
    assert {"pfus1_pelvic_floor", "mmotu_otu2d", "mmotu_ceus"} <= set(got)
    toy = {"a": {"metadata": {"modality": "ultrasound", "medical_domain": ["gynecology", "oncology"]}},
           "b": {"metadata": {"modality": "ultrasound", "medical_domain": "obstetrics & gynecology"}},
           "c": {"metadata": {"modality": "ultrasound", "medical_domain": ["radiology"]}}}
    assert S.obstetric_entries(toy) == ["a", "b"]


def test_summary_records_overlap_counts(tmp_path):
    (tmp_path / "fpdb_test.json").write_text(json.dumps({"set": "fpdb_test", "rows": 9}))
    one = {"records": 3, "image_hits": 1, "records_dropped": 2, "groups_dropped": 1}
    res = {"fpdb_cache": {F.ENTRY: {"records": 3, "read": "iter_dataset (compact)", "train": one}},
           "obstetric_cache": {"focus_fetal_heart": {"records": 0, "read": "no cache"}}}
    S.record(tmp_path, "overlap", {"counts": S.overlap_counts(res)})
    got = json.loads((tmp_path / "fpdb_test.json").read_text())
    assert got["rows"] == 9 and set(got["overlap"]["counts"]) == {f"{F.ENTRY} train", "focus_fetal_heart"}
