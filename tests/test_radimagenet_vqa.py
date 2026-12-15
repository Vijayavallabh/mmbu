"""RadImageNet-VQA (radimagenet_vqa_ct_mri_pathology), prepared 2026-12-15 before the gates open: the exact-id exception
for excluded datasets and the forbidden_hf_files rule (guard), the 59-file download allow list, the PENDING permission
placeholder (validator, ledger, stamp tool) and the adapter on synthetic parquet files laid out like the card's declared
features. Every denylist change is tested on a TEMPORARY denylist (the real configs/denylist.yaml is never written); with
the real one, everything here stays refused. No image is viewed: synthetic images are random arrays, checked as bytes.
PROPOSED_DENYLIST is the exact text proposed to the user (scratch WORDING_v2.txt, which quotes it)."""
import copy
import fnmatch
import hashlib
import io
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from PIL import Image

from data_engine import guard
from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import radimagenet_vqa as R
from data_engine.guard import ComplianceError
from data_engine.registry import ledger as L
from data_engine.registry.validate import validate_entry

EID = "radimagenet_vqa_ct_mri_pathology"
NAME = "RadImageNet-VQA (CT/MRI pathology)"
REPO = "raidium/RadImageNet-VQA"
REV = "9add2548cca069f088b9d0e44bfac849a53a5c31"
ENTRY = yaml.safe_load((L.DATASETS / f"{EID}.yaml").read_text())
TRAIN = [f"alignment/train-{i:05d}-of-00059.parquet" for i in range(59)]
# every other file of the repository at REV (HF tree API, names only, 2026-12-15): never fetched
OTHER = ([f"alignment/val-{i:05d}-of-00007.parquet" for i in range(7)] +
         [f"instruct/train-{i:05d}-of-00060.parquet" for i in range(60)] +
         [f"instruct/val-{i:05d}-of-00007.parquet" for i in range(7)] +
         ["benchmark/test-00000-of-00001.parquet", "README.md", ".gitattributes"])
FORBIDDEN_GLOBS = ["benchmark/*", "*/val-*", "instruct/*"]

# The proposed configs/denylist.yaml additions (WORDING_v2.txt D2 and D3, verbatim); D1 deletes the forbidden_mirrors line
# "raidium/RadImageNet-VQA" and adds convergedmachine/Refined-RadImagenet.
PROPOSED_DENYLIST = """\
forbidden_hf_files:
  - "raidium/RadImageNet-VQA/benchmark/*"   # RadImageNet-VQA benchmark: 1,000 RadImageNet test-split images with 9,000 questions; an official test split, never fetched or trained on
  - "raidium/RadImageNet-VQA/*/val-*"       # alignment/val and instruct/val (83,668 images): evaluation only, never fetched for training
  - "raidium/RadImageNet-VQA/instruct/*"    # template questions on the same images: never used
excluded_dataset_exceptions:
  - excluded: "RadImageNet"
    id: "radimagenet_vqa_ct_mri_pathology"
    name: "RadImageNet-VQA (CT/MRI pathology)"
    approved: "user approval of docs/compliance.md section 5 'RadImageNet-VQA exception'; written permission from RadImageNet LLC (on file); official training split only (alignment/train-*, 59 files at revision 9add2548)"
"""


def _proposed(tmp_path, extra: dict | None = None):
    """A temporary denylist: the real rules with the proposed changes (and test variations) applied."""
    r = yaml.safe_load(guard.DENYLIST_PATH.read_text())
    r["forbidden_mirrors"] = [m for m in r["forbidden_mirrors"] if m != REPO] + ["convergedmachine/Refined-RadImagenet"]
    r.update(yaml.safe_load(PROPOSED_DENYLIST))
    r.update(extra or {})
    p = tmp_path / "denylist.yaml"
    p.write_text(yaml.safe_dump(r, sort_keys=False))
    return p


@pytest.fixture
def proposed(tmp_path, monkeypatch):
    p = _proposed(tmp_path)
    rules = yaml.safe_load(p.read_text())
    monkeypatch.setattr(guard, "rules", lambda: rules)
    return rules


def _with_permission(e: dict) -> dict:
    e = copy.deepcopy(e)
    e["license"]["permission"] = "Written permission from RadImageNet LLC of 2026-01-01 (test text)"
    return e


def _pending(e: dict) -> dict:
    e = copy.deepcopy(e)
    e["license"]["permission"] = "PENDING: written permission reported, text not on file (test)"
    return e


# The real state moves through the gates (exception key in the real denylist; permission text recorded; row stamped), so
# the tests on the REAL files check whichever state holds; the gate logic itself is tested on temporary copies.
def _real_exception() -> bool:
    return bool(guard.rules().get("excluded_dataset_exceptions"))


def _real_row_approved() -> bool:
    return (L.load_ledger().get(EID) or {}).get("status") == "approved"


# ---- guard: exact id + name exception ------------------------------------------------------------------------------------
NEGATIVE_NAMES = ["RadImageNet", "radimagenet", "RadImageNet (MSK MRI)", "Refined RadImageNet", "RadImageNet-VQA",
                  "RadImageNet-VQA benchmark", "RadImageNet-VQA 500 test", "radimagenet-vqa (ct/mri pathology)",
                  NAME + " ", " " + NAME, NAME + " benchmark", "RadImageNet-VQA (CT/MRI pathology, test)",
                  "RadImageNet-VQA (CT/MRI region)"]
NEGATIVE_IDS = ["radimagenet", "radimagenet_vqa", "radimagenet_vqa_test", "radimagenet_vqa_ct_mri_pathology_test",
                "radimagenet_vqa_ct_mri_region", "radimagenet_vqa_benchmark", "radimagenet_vqa_500_test", EID.upper()]


@pytest.mark.parametrize("s", NEGATIVE_NAMES + NEGATIVE_IDS)
def test_real_denylist_refuses_every_other_radimagenet_name_and_id(s):
    """Before and after the user's wording is applied."""
    with pytest.raises(ComplianceError, match="excluded"):
        guard.assert_dataset_not_excluded(s)


def test_real_denylist_state_for_the_planned_entry():
    """Today (no exception key): the id, the name, the entry and the repository are refused. Once WORDING_v2 D1-D3 are
    applied: the real records must be exactly the approved ones, and only then does this entry pass the guard."""
    r = guard.rules()
    errs = "\n".join(validate_entry(ENTRY, EID))
    if not _real_exception():
        assert not r.get("forbidden_hf_files") and REPO in r["forbidden_mirrors"]
        for s in (EID, NAME):
            with pytest.raises(ComplianceError, match="excluded"):
                guard.assert_dataset_not_excluded(s)
        with pytest.raises(ComplianceError, match="excluded"):
            guard.assert_entry_not_excluded(ENTRY)
        with pytest.raises(ComplianceError, match="denylisted mirror"):
            guard.assert_allowed_hf_repo(REPO, purpose="train")
        assert "is excluded (RadImageNet" in errs and f"download ref {REPO} is denylisted" in errs
    else:
        want = yaml.safe_load(PROPOSED_DENYLIST)
        assert r["excluded_dataset_exceptions"] == want["excluded_dataset_exceptions"]
        assert r["forbidden_hf_files"] == want["forbidden_hf_files"] and REPO not in r["forbidden_mirrors"]
        guard.assert_entry_not_excluded(ENTRY)
        assert "excluded" not in errs and "denylisted" not in errs
    assert ("PENDING placeholder" in errs) == (not L.permission_on_file(ENTRY["license"]))


@pytest.mark.parametrize("s", [EID, NAME])
def test_exception_lets_through_the_exact_id_and_name(proposed, s):
    guard.assert_dataset_not_excluded(s)


@pytest.mark.parametrize("s", NEGATIVE_NAMES + NEGATIVE_IDS)
def test_exception_refuses_every_other_name_and_id(proposed, s):
    with pytest.raises(ComplianceError, match="excluded"):
        guard.assert_dataset_not_excluded(s)


def test_exception_covers_the_pair_only(proposed):
    guard.assert_entry_not_excluded(ENTRY)
    for eid, name in [("radimagenet_vqa_test", NAME), (EID, "RadImageNet-VQA benchmark"),
                      ("rin_vqa_copy", NAME), (EID, "Some other CT set"), ("radimagenet_vqa_test", "RadImageNet-VQA 500 test")]:
        with pytest.raises(ComplianceError):
            guard.assert_entry_not_excluded({"id": eid, "name": name})
    with pytest.raises(ComplianceError, match="uses part of the exception"):
        guard.assert_entry_not_excluded({"id": "rin_vqa_copy", "name": NAME})       # passes the name-only checks


@pytest.mark.parametrize("s", ["Fitzpatrick17k", "PH2 dermoscopy", "MIMIC-CXR-JPG v2", "GMAI-VL-5.5M"])
def test_exception_leaves_other_exclusions_alone(proposed, s):
    with pytest.raises(ComplianceError, match="excluded"):
        guard.assert_dataset_not_excluded(s)
    guard.assert_dataset_not_excluded("HyperKvasir")


GOOD_REC = {"excluded": "RadImageNet", "id": EID, "name": NAME, "approved": "test"}


@pytest.mark.parametrize("recs", [
    [{k: v for k, v in GOOD_REC.items() if k != "approved"}],             # a field missing
    [GOOD_REC | {"scope": "all"}],                                        # an extra field
    [GOOD_REC | {"excluded": "RadImageNet-VQA"}],                         # not an excluded_datasets entry
    [GOOD_REC | {"id": "Radimagenet VQA"}],                               # not a registry id
    [GOOD_REC | {"id": "hyperkvasir_extra"}],                             # nothing to lift: never refused
    [GOOD_REC | {"name": NAME + " "}],                                    # padded string
    [GOOD_REC, GOOD_REC | {"id": "radimagenet_vqa_other"}],               # the name twice
    {"excluded": "RadImageNet"},                                           # not a list
])
def test_malformed_exceptions_fail_closed(tmp_path, monkeypatch, recs):
    rules = yaml.safe_load(_proposed(tmp_path, {"excluded_dataset_exceptions": recs}).read_text())
    monkeypatch.setattr(guard, "rules", lambda: rules)
    with pytest.raises(ComplianceError):
        guard.assert_dataset_not_excluded(NAME)
    guard.assert_dataset_not_excluded("HyperKvasir")                       # names no exclusion matches are untouched


# ---- guard: forbidden_hf_files and the 59-file allow list --------------------------------------------------------------
def test_forbidden_hf_files_rules(proposed):
    guard.assert_hf_files_allowed(REPO, TRAIN)
    guard.assert_hf_files_allowed("someorg/other", None)                   # repositories without rules: unchanged
    with pytest.raises(ComplianceError, match="never as a whole snapshot"):
        guard.assert_hf_files_allowed(REPO, None)
    for bad in OTHER[:-2] + ["Benchmark/test-00000-of-00001.parquet", "ALIGNMENT/VAL-00000-of-00007.parquet"]:
        with pytest.raises(ComplianceError, match="forbidden_hf_files"):
            guard.assert_hf_files_allowed(REPO, [bad])
    for glob in ("alignment/train-*", "alignment/*", "*.parquet", "alignment/", ""):
        with pytest.raises(ComplianceError, match="not an exact file name"):
            guard.assert_hf_files_allowed(REPO, [glob])
    assert guard.forbidden_hf_file_globs(REPO) == FORBIDDEN_GLOBS and guard.forbidden_hf_file_globs("someorg/x") == []


def test_forbidden_hf_files_also_bind_http_refs(proposed, tmp_path):
    base = f"https://huggingface.co/datasets/{REPO}"
    guard.assert_hf_url_allowed(f"{base}/resolve/{REV}/{TRAIN[0]}")
    guard.assert_hf_url_allowed("https://huggingface.co/datasets/someorg/other/resolve/main/benchmark/x.parquet")
    for bad in (f"{base}/resolve/{REV}/benchmark/test-00000-of-00001.parquet", f"{base}/blob/main/instruct/x.parquet",
                f"https://hf.co/datasets/{REPO}/resolve/{REV}/alignment/val-00000-of-00007.parquet",
                f"{base}/resolve/{REV}/benchmark%2Ftest-00000-of-00001.parquet", base, f"{base}/tree/main"):
        with pytest.raises(ComplianceError):
            guard.assert_hf_url_allowed(bad)
    e = _with_permission(ENTRY)
    e["source"]["download"].append({"method": "http", "ref": f"{base}/resolve/{REV}/benchmark/test-00000-of-00001.parquet"})
    assert any("forbidden_hf_files" in x for x in validate_entry(e, EID))
    import data_engine.download as DL
    with pytest.raises(ComplianceError, match="forbidden_hf_files"):
        DL._download_ref(EID, e, e["source"]["download"][-1], tmp_path / "radimagenet_vqa", tmp_path, _approved(e),
                         {EID: e}, True, False, {"files": [], "human_actions": [], "skipped": [], "flags": [],
                                                 "deferred": []})


def test_forbidden_hf_files_bind_the_tar_and_range_routes(proposed, tmp_path, monkeypatch):
    import data_engine.download as DL
    import data_engine.fetchers as F
    e = _with_permission(ENTRY)
    called = []
    monkeypatch.setattr(DL, "_hf_tar_stream", lambda *a, **k: called.append("tar"))
    monkeypatch.setattr(DL, "_hf_range_members", lambda *a, **k: called.append("range"))
    bench = "benchmark/test-00000-of-00001.parquet"

    def run(hcfg, ref):
        monkeypatch.setattr(F, "load_config", lambda: {"radimagenet_vqa": {"hf": hcfg}})
        DL._download_ref(EID, e, ref, tmp_path / "radimagenet_vqa", tmp_path, _approved(e), {EID: e}, True, False,
                         {"files": [], "human_actions": [], "skipped": [], "flags": [], "deferred": []})
    tar = {"tar_stream": {"keep_from": "_fetch/keep.json"}}
    part = {"bytes": 1, "git_oid": "0" * 40}
    with pytest.raises(ComplianceError, match="forbidden_hf_files"):
        run(tar, {"method": "hf", "ref": REPO, "revision": REV, "parts": [{"filename": bench, **part}]})
    with pytest.raises(ComplianceError, match="forbidden_hf_files"):
        run({"range_members": True}, {"method": "hf", "ref": REPO, "revision": REV, "filename": bench})
    assert not called
    run(tar, {"method": "hf", "ref": REPO, "revision": REV, "parts": [{"filename": TRAIN[0], **part}]})
    run({"range_members": True}, {"method": "hf", "ref": REPO, "revision": REV, "filename": TRAIN[0]})
    assert called == ["tar", "range"]                                       # training files pass the guard


def test_registry_ref_lists_exactly_the_59_training_files():
    (ref,) = ENTRY["source"]["download"]
    assert ref["method"] == "hf" and ref["ref"] == REPO and ref["revision"] == REV
    files = ref["only_files"]
    assert [f["filename"] for f in files] == TRAIN and sum(f["bytes"] for f in files) == 34526424338
    assert all(len(f["git_oid"]) == 40 for f in files) and len({f["git_oid"] for f in files}) == 59
    assert R.allow_ids(ENTRY) == [f"{i:05d}" for i in range(59)]


def test_fetch_config_allow_list_is_exactly_the_59_training_files(tmp_path):
    """The allow list can never reach the benchmark, a validation file or the instruct files, and never a whole
    snapshot: 59 exact names, each matching only itself among the repository's files."""
    from data_engine.download import hf_allow_patterns
    from data_engine.fetchers import load_config
    hcfg = load_config()["radimagenet_vqa"]["hf"]
    assert hcfg == {"allow_from": "_fetch/hf/allow_ids.json", "allow_templates": ["alignment/train-{id}-of-00059.parquet"],
                    "workers": 4}
    dest = tmp_path / "radimagenet_vqa"
    assert hf_allow_patterns(dest, hcfg) is None                           # no list: the ref is deferred, nothing fetched
    (dest / "_fetch" / "hf").mkdir(parents=True)
    (dest / "_fetch" / "hf" / "allow_ids.json").write_text(json.dumps({"ids": R.allow_ids(ENTRY)}))
    pats = hf_allow_patterns(dest, hcfg)
    assert len(pats) == 59 and pats == TRAIN == R.allow_patterns(ENTRY, hcfg)
    for p in pats:
        assert not any(c in p for c in "*?[]{}")
        assert not any(fnmatch.fnmatch(p, g) or fnmatch.fnmatch(p.lower(), g) for g in FORBIDDEN_GLOBS), p
        assert [f for f in TRAIN + OTHER if fnmatch.fnmatch(f, p)] == [p]


# ---- validator, ledger and stamp tool: the PENDING placeholder ----------------------------------------------------------
def test_ledger_row_matches_the_permission_state():
    """While license.permission is the PENDING placeholder the row is blocked; once the text is recorded it is pending
    (for the user's stamp) or approved."""
    row = L.load_ledger()[EID]
    assert row["tier"] == "C" and row["terms_hash"] == L.terms_hash(ENTRY)
    assert row["mmbu_source_risk"] == "nc_hidden_only" and row["split_policy"] == "use=train; group=image"
    assert bool(row["approved_by"]) == bool(row["approved_date"]) == (row["status"] == "approved")
    if L.permission_on_file(ENTRY["license"]):
        assert row["status"] in ("pending", "approved") and not row["permission"].upper().startswith("PENDING")
    else:
        assert row["status"] == "blocked" and row["permission"].startswith("PENDING:")
    assert not L.permission_on_file(_pending(ENTRY)["license"]) and L.permission_on_file(_with_permission(ENTRY)["license"])


def test_pending_permission_can_never_be_stamped_or_downloaded():
    e = _pending(ENTRY)
    forged = {EID: dict(L.row_for(e), status="approved", approved_by="x", approved_date="2026-12-15")}
    assert L.row_for(e)["status"] == "blocked" and L.regenerate({EID: e}, forged)[0]["status"] == "blocked"
    with pytest.raises(ComplianceError, match="tier C without written permission"):
        L.assert_dataset_approved(EID, forged, {EID: e})
    with pytest.raises(ComplianceError, match="tier C without written permission"):
        L.assert_download_allowed(EID, f"https://huggingface.co/datasets/{REPO}", forged, {EID: e})
    assert L.row_for(_with_permission(e))["status"] == "pending"          # filled: the row becomes stampable
    if L.load_ledger()[EID]["status"] == "blocked":                         # the real row today
        from tools.stamp_ledger_rows import plan
        with pytest.raises(SystemExit, match="status is 'blocked'"):      # reads the real ledger; writes nothing
            plan({"stamp": ([EID], "test")}, "tester", "2026-12-15", True)


def test_entry_validates_once_the_gates_are_open(proposed):
    errs = validate_entry(_pending(ENTRY), EID)
    assert len(errs) == 1 and "PENDING placeholder" in errs[0]           # only the permission text is missing
    assert validate_entry(_with_permission(ENTRY), EID) == []
    bad = _with_permission(ENTRY)
    bad["source"]["download"][0]["only_files"][0]["filename"] = "benchmark/test-00000-of-00001.parquet"
    assert any("forbidden_hf_files" in x for x in validate_entry(bad, EID))
    nofiles = _with_permission(ENTRY)
    del nofiles["source"]["download"][0]["only_files"]
    assert any("never as a whole snapshot" in x for x in validate_entry(nofiles, EID))


PROVISIONAL_NATIVES = 158     # the paper's Table 3 (abdomen in CT and MRI); the intake's label pass replaces them


def test_registry_labels_and_metadata_are_consistent():
    """Every native has its region's metadata. The draft's provisional label set is pinned until the intake corrects
    it from the label pass (then update PROVISIONAL_NATIVES and the brain check with the registry)."""
    natives = [lab["native"] for lab in ENTRY["labels"]]
    over = ENTRY["metadata"]["per_class_overrides"]
    assert len(natives) == len(set(natives)) == len(over) and set(over) == set(natives)
    regions = {"abdomen": "abdomen", "ankle foot": "ankle and foot", "brain": "brain", "hip": "hip", "knee": "knee",
               "lung": "lung", "shoulder": "shoulder", "spine": "spine"}
    for n in natives:
        mod, rest = n.split(" ", 1)
        region = next(r for r in regions if rest.startswith(r + ": "))
        o = over[n]
        assert (o["modality"], o["submodality"]) == {"CT": ("ct", "conventional ct"), "MRI": ("mri", "structural mri")}[mod]
        assert o["body_part"] == regions[region] and "radiology" in o["medical_domain"]
        assert mod == ("CT" if region == "lung" else mod if region == "abdomen" else "MRI")
    if "PROVISIONAL native" in str(ENTRY["labels"][0]["provenance"]):
        assert len(natives) == PROVISIONAL_NATIVES and sum(n.endswith(": normal") for n in natives) == 9
        brain = {lab["native"]: lab for lab in ENTRY["labels"]}["MRI brain: intra-articular abnormality"]
        assert brain["target"] == "intracranial abnormality" and "intra-articular abnormality" not in brain["renderings"]
    a = ENTRY["adapter_args"]
    assert a["holdout_frac"] == 0 and a["per_class_cap"] == 1000 and a["expected"] == {"files": 59, "rows": 750009}
    assert ENTRY["split"]["use"] == ["train"] and ENTRY["mmbu_source_risk"] == "nc_hidden_only"
    assert ENTRY["license"]["tier"] == "C" and ENTRY["license"]["generator"] is None


# ---- the download route (fake snapshot; temporary denylist, ledger row approved in memory) ------------------------------
def _approved(e):
    return {e["id"]: dict(L.row_for(e), status="approved", approved_by="tester", approved_date="2026-12-15")}


def test_download_refused_until_every_gate_is_open(tmp_path):
    import data_engine.download as DL
    if _real_row_approved() and _real_exception():
        pytest.skip("the gates are open (real exception record and stamped row)")
    with pytest.raises(ComplianceError, match="excluded" if not _real_exception() else "approve|permission"):
        DL.download_dataset(EID, raw_root=tmp_path, dry_run=True)
    assert not any(tmp_path.iterdir())


def test_download_route_requests_only_the_59_files(tmp_path, monkeypatch, proposed):
    import huggingface_hub

    import data_engine.download as DL
    import data_engine.fetchers as F
    e = _with_permission(ENTRY)
    ledger, entries = _approved(e), {EID: e}
    seen = []

    def fake_snapshot(repo, repo_type, local_dir, revision, **kw):
        seen.append((repo, revision, kw))
        for name in kw["allow_patterns"]:
            (local_dir / name).parent.mkdir(parents=True, exist_ok=True)
            (local_dir / name).write_bytes(b"x")
        return str(local_dir)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot)
    monkeypatch.setattr(DL, "check_budget", lambda gb, root: None)
    log = DL.download_dataset(EID, tmp_path, ledger, entries, dry_run=True)
    assert "not built yet" in log["deferred"][0] and not seen
    allow = tmp_path / "radimagenet_vqa" / "_fetch" / "hf" / "allow_ids.json"
    allow.parent.mkdir(parents=True)
    allow.write_text(json.dumps({"ids": R.allow_ids(e)}))
    log = DL.download_dataset(EID, tmp_path, ledger, entries)
    ((repo, rev, kw),) = seen
    assert repo == REPO and rev == REV and kw["allow_patterns"] == TRAIN
    assert log["files"][0]["only_files_match"] is True and log["files"][0]["files_on_disk"] == 59 and not log["flags"]
    allow.write_text(json.dumps({"ids": R.allow_ids(e) + ["00059"]}))      # one pattern more than only_files
    with pytest.raises(ComplianceError, match="not exactly the ref's only_files"):
        DL.download_dataset(EID, tmp_path, ledger, entries, dry_run=True)
    monkeypatch.setattr(F, "load_config", lambda: {})                       # the fetch_config block removed
    with pytest.raises(ComplianceError, match="only through fetch_config"):
        DL.download_dataset(EID, tmp_path, ledger, entries, dry_run=True)
    bare = copy.deepcopy(e)
    del bare["source"]["download"][0]["only_files"]                         # and no declared files: whole snapshot
    with pytest.raises(ComplianceError, match="never as a whole snapshot"):
        DL.download_dataset(EID, tmp_path, _approved(bare), {EID: bare}, dry_run=True)
    assert len(seen) == 1


# ---- adapter gate ------------------------------------------------------------------------------------------------------
def test_adapter_steps_refuse_until_every_gate_is_open(tmp_path):
    if _real_row_approved() and _real_exception():
        pytest.skip("the gates are open (real exception record and stamped row)")
    with pytest.raises(ComplianceError):
        R.gate(ENTRY)
    with pytest.raises(ComplianceError):
        R.write_allow_list(ENTRY, tmp_path)
    for cmd in ("allow-list", "verify", "labels", "keep"):
        assert R.main([cmd, "--raw", str(tmp_path)]) == 1
    assert not any(tmp_path.iterdir())


def test_adapter_gate_passes_only_when_every_gate_is_open(proposed):
    e = _with_permission(ENTRY)
    R.gate(e, _approved(e))
    with pytest.raises(ComplianceError, match="tier C without written permission"):
        R.gate(_pending(ENTRY), _approved(_pending(ENTRY)))                 # PENDING permission
    with pytest.raises(ComplianceError, match="excluded"):
        R.gate(dict(e, id="radimagenet_vqa_test"), _approved(dict(e, id="radimagenet_vqa_test")))
    with pytest.raises(ComplianceError, match="human must approve"):
        R.gate(e, {EID: L.row_for(e)})                                      # not stamped


# ---- adapter on synthetic files ----------------------------------------------------------------------------------------
IMG_TYPE = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
CONV_TYPE = pa.list_(pa.struct([("from", pa.string()), ("value", pa.string())]))
META_TYPE = pa.struct([("content_type", pa.string()), ("correct_text", pa.null()), ("is_abnormal", pa.bool_()),
                       ("location", pa.string()), ("modality", pa.string()), ("pathology", pa.string()),
                       ("question_id", pa.string())])
CLASSES = [("MRI", "knee", "meniscal abnormality"), ("MRI", "knee", "normal"), ("CT", "lung", "nodule")]


def _image_bytes(seed: int, fmt: str) -> bytes:
    arr = np.random.default_rng(seed).integers(0, 255, (12 + seed % 5, 16), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, "L").save(buf, format=fmt)
    return buf.getvalue()


def _write_parquet(path, rows, row_group_size=3):
    t = pa.table({
        "image": pa.array([{"bytes": r["img"], "path": f"img/{r['k']:05d}.png"} for r in rows], type=IMG_TYPE),
        "conversations": pa.array([[{"from": "human", "value": "<image>describe"}, {"from": "gpt", "value": "caption"}]
                                   for _ in rows], type=CONV_TYPE),
        "metadata": pa.array([{"content_type": "description", "correct_text": None, "is_abnormal": r["abn"],
                               "location": r["loc"], "modality": r["mod"], "pathology": r["pat"], "question_id": "c1"}
                              for r in rows], type=META_TYPE)})
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(t, path, row_group_size=row_group_size)


def _release(tmp_path, n_files=2, rows_per_file=7, extra=None):
    """A synthetic release under raw/radimagenet_vqa/_hf/raidium__RadImageNet-VQA/ and an entry pinned to it."""
    from data_engine.fetchers import lfs_blob_oid
    raw = tmp_path / "raw" / "radimagenet_vqa"
    snap = raw / "_hf" / "raidium__RadImageNet-VQA"
    files, source, k = [], {}, 0
    for fi in range(n_files):
        rows = []
        for j in range(rows_per_file):
            mod, loc, pat = CLASSES[k % len(CLASSES)]
            rows.append({"k": k, "mod": mod, "loc": loc, "pat": pat, "abn": pat != "normal",
                         "img": _image_bytes(k, "PNG" if k % 2 else "JPEG")})
            k += 1
        if extra and fi == 0:
            rows.append(extra)
        name = f"alignment/train-{fi:05d}-of-{n_files:05d}.parquet"
        _write_parquet(snap / name, rows)
        data = (snap / name).read_bytes()
        files.append({"filename": name, "bytes": len(data),
                      "git_oid": lfs_blob_oid(hashlib.sha256(data).hexdigest(), len(data))})
        source[name] = rows
    e = _with_permission(ENTRY)
    e["source"]["download"][0]["only_files"] = files
    e["adapter_args"] = dict(e["adapter_args"], expected={"files": n_files, "rows": sum(len(v) for v in source.values())},
                             per_class_cap=2)
    return e, raw, source


@pytest.fixture
def open_gate(monkeypatch):
    calls = []
    monkeypatch.setattr(R, "gate", lambda entry, ledger=None: calls.append(entry["id"]))
    return calls


class _Spy:
    """Wraps pq.ParquetFile and records the columns of every row-group read."""
    def __init__(self, path, reads):
        self._pf, self._reads = pq.ParquetFile(path), reads

    def __getattr__(self, k):
        return getattr(self._pf, k)

    def read_row_group(self, i, columns=None):
        self._reads.append(tuple(columns or ()))
        return self._pf.read_row_group(i, columns=columns)


def test_adapter_end_to_end_on_synthetic_files(tmp_path, monkeypatch, open_gate):
    e, raw, source = _release(tmp_path)
    args = e["adapter_args"]
    reads = []
    monkeypatch.setattr(R, "_parquet", lambda path: _Spy(path, reads))
    doc = R.verify_files(e, raw, args)
    assert len(doc["files"]) == 2 and (raw / "_index" / "files_verified.json").exists()
    labels = R.label_pass(e, raw, args)
    assert labels["rows"] == 14 and not labels["unregistered"] and labels["checks"]["is_abnormal_disagrees"] == 0
    assert labels["checks"]["image_path_present"] == 14 and labels["checks"]["image_path_distinct"] == 14
    assert labels["image_path_shapes_top"] == [["a/9.a", 14]]
    assert all(c in [("metadata.modality", "metadata.location", "metadata.pathology", "metadata.is_abnormal",
                      "image.path")] for c in reads)                        # label pass: label columns only
    keep = R.build_keep(e, raw, args)
    assert keep["kept_counts"] == {"CT lung: nodule": 2, "MRI knee: meniscal abnormality": 2, "MRI knee: normal": 2}
    assert keep["class_counts"] == {"CT lung: nodule": 4, "MRI knee: meniscal abnormality": 5, "MRI knee: normal": 5}
    assert R.build_keep(e, raw, args)["members"] == keep["members"]       # reproducible
    reads.clear()
    recs = list(iter_dataset(e, raw, tmp_path / "work", source="raw"))
    assert len(recs) == 6 and open_gate == [EID]
    assert {c for c in reads} <= {("metadata.modality", "metadata.location", "metadata.pathology",
                                   "metadata.is_abnormal", "image.path"), ("image.bytes",)}
    assert not any("conversations" in c for cols in reads for c in cols)  # the generated text is never read
    for rec in recs:
        stem, row = rec["group"].split(":")
        src = source[f"alignment/{stem}.parquet"][int(row)]
        assert rec["labels"] == [f"{src['mod']} {src['loc']}: {src['pat']}"] == [keep["classes"][rec["group"]]]
        assert rec["official_split"] == "train" and rec["split"] == "train"   # holdout_frac 0
        assert open(rec["image"], "rb").read() == src["img"]                 # written byte for byte as stored
        assert rec["image"].endswith(".png" if src["img"].startswith(b"\x89PNG") else ".jpg")
    again = list(iter_dataset(e, raw, tmp_path / "work", source="raw"))   # images are not written twice
    assert [r["image"] for r in again] == [r["image"] for r in recs]


def test_verify_refuses_tampered_or_extra_files(tmp_path, open_gate):
    e, raw, _ = _release(tmp_path)
    snap = R.snapshot_dir(raw, e["adapter_args"])
    extra = snap / "alignment" / "val-00000-of-00007.parquet"
    extra.write_bytes(b"never read")
    with pytest.raises(AdapterError, match="not official training files are on disk"):
        R.verify_files(e, raw, e["adapter_args"])
    extra.unlink()
    p = snap / "alignment" / "train-00001-of-00002.parquet"
    data = bytearray(p.read_bytes())
    data[100] ^= 1
    p.write_bytes(bytes(data))
    with pytest.raises(AdapterError, match="git blob id"):
        R.verify_files(e, raw, e["adapter_args"])
    with pytest.raises(AdapterError, match="missing"):
        R.label_pass(e, raw, e["adapter_args"])                           # nothing is read before verify passes


def test_label_pass_refuses_unregistered_classes_and_disagreeing_flags(tmp_path, open_gate):
    odd = {"k": 99, "mod": "MR", "loc": "knee", "pat": "Meniscal Abnormality", "abn": True, "img": _image_bytes(99, "PNG")}
    e, raw, _ = _release(tmp_path, extra=odd)
    R.verify_files(e, raw, e["adapter_args"])
    with pytest.raises(AdapterError, match="1 classes are not registered"):
        R.label_pass(e, raw, e["adapter_args"])
    doc = json.loads((raw / "_index" / "labels.json").read_text())
    assert doc["unregistered"] == {"MR knee: Meniscal Abnormality": 1}
    with pytest.raises(AdapterError, match="not registered"):
        R.build_keep(e, raw, e["adapter_args"])
    flag = {"k": 98, "mod": "MRI", "loc": "knee", "pat": "normal", "abn": True, "img": _image_bytes(98, "PNG")}
    e2, raw2, _ = _release(tmp_path / "b", extra=flag)
    R.verify_files(e2, raw2, e2["adapter_args"])
    with pytest.raises(AdapterError, match="is_abnormal disagrees"):
        R.label_pass(e2, raw2, e2["adapter_args"])


def test_keep_list_tampering_and_unknown_encodings_stop_the_adapter(tmp_path, open_gate):
    e, raw, _ = _release(tmp_path)
    args = e["adapter_args"]
    R.verify_files(e, raw, args)
    R.label_pass(e, raw, args)
    keep = R.build_keep(e, raw, args)
    path = raw / "_fetch" / "keep.json"
    edited = dict(keep, members=keep["members"] + ["train-00000-of-00002:000001"])
    path.write_text(json.dumps(edited))
    with pytest.raises(AdapterError, match="sha256_of_names"):
        list(iter_dataset(e, raw, tmp_path / "work", source="raw"))
    path.write_text(json.dumps(dict(keep, per_class_cap=5)))
    with pytest.raises(AdapterError, match="does not belong"):
        list(iter_dataset(e, raw, tmp_path / "work", source="raw"))
    gif = {"k": 97, "mod": "CT", "loc": "lung", "pat": "nodule", "abn": True, "img": b"GIF89a" + bytes(40)}
    e2, raw2, _ = _release(tmp_path / "c", n_files=1, rows_per_file=1, extra=gif)
    a2 = e2["adapter_args"]
    R.verify_files(e2, raw2, a2)
    R.label_pass(e2, raw2, a2)
    R.build_keep(e2, raw2, a2)
    with pytest.raises(AdapterError, match="neither PNG nor JPEG"):
        list(iter_dataset(e2, raw2, tmp_path / "work2", source="raw"))
