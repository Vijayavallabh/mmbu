"""RadImageNet-VQA (radimagenet_vqa_ct_mri_pathology), prepared 2026-12-15 before the gates open: the exact id + name
exception for excluded datasets and its repository binding (guard), the 59-file download allow list, the permission
record and its placeholder check (validator, ledger, stamp tool) and the adapter on synthetic parquet files laid out like
the card's declared features. Every denylist change is tested on a TEMPORARY denylist (the real configs/denylist.yaml is
never written); with the real one, everything here stays refused. No image is viewed: synthetic images are random
arrays, checked as bytes. D1_*, D2_* and PROPOSED_DENYLIST are the exact text proposed to the user (scratch
WORDING_v3.txt quotes them). The repository-binding, URL and permission tests start from the independent review's probes
of 2026-12-15 (scratch review_prep/out/probe_guard.json and probe_download.txt): each bypass found there is a case here.
The review of 1dce948 (scratch review_fix/out/probe_review_*.json) found Hugging Face hosts in other spellings (A02-A04,
A39, A42, B07, B08, B12: fullwidth letters, the ideographic full stop); each is a case here too."""
import copy
import fnmatch
import hashlib
import io
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from PIL import Image

from data_engine import guard
from data_engine.adapters.core import AdapterError, compact_config_hash, compact_root, iter_dataset
from data_engine.adapters.custom import radimagenet_vqa as R
from data_engine.guard import ComplianceError
from data_engine.registry import ledger as L
from data_engine.registry.validate import _hf_repo_of, validate_entry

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
BENCH = "benchmark/test-00000-of-00001.parquet"

# ---- the exact configs/denylist.yaml text proposed to the user (WORDING_v3.txt D1 and D2, verbatim) ----------------------
# D1: forbidden_mirrors keeps the repository (comment amended), corrects the 500-test comment, adds Refined-RadImagenet.
D1_OLD = ('  - "VQA-DeepLearning/radimagenet-vqa-500-test"\n'
          '  - "raidium/RadImageNet-VQA"   # RadImageNet abandoned by the user on 2026-11-26\n')
D1_NEW = ('  - "VQA-DeepLearning/radimagenet-vqa-500-test"   # ungated re-host of 500 RadImageNet-VQA test items with a '
          'CC-BY-4.0 tag and no grant from RadImageNet LLC on record; a test set: never used\n'
          '  - "raidium/RadImageNet-VQA"   # stays denylisted; only its excluded_dataset_exceptions record (end of this file) '
          'lets one entry fetch 59 training files at one revision\n'
          '  - "convergedmachine/Refined-RadImagenet"   # ungated re-host of RadImageNet\'s official split lists (the test '
          'list included) with correction masks, no licence; never used\n')
# D2: the excluded_datasets comment, and the exception record appended at the end of the file.
D2_COMMENT_OLD = "# Excluded datasets (license or contamination); adapters for these must not exist.\n"
D2_COMMENT_NEW = ("# Excluded datasets (license or contamination); adapters for these must not exist, except for the exact "
                  "registry entries\n# of excluded_dataset_exceptions at the end of this file.\n")
PROPOSED_DENYLIST = """\
# Registry entries that an excluded_datasets name would refuse but that the user approved by their exact registry id AND
# name (docs/compliance.md section 5). data_engine/guard.py lets an entry through only if its id and its name both equal
# one record's, and lifts only the exclusion that the record names: every other name, id, spelling, copy or split stays
# refused (e.g. 'RadImageNet', 'RadImageNet (MSK MRI)', 'Refined RadImageNet', 'RadImageNet-VQA benchmark',
# 'radimagenet_vqa_test', 'RadImageNet-VQA 500 test'). hf_repo binds a repository that stays in forbidden_mirrors: only
# the record's entry may fetch from it, for training, and only the hf_files at hf_revision, each by its exact name (an hf
# snapshot whose allow patterns are those names, or https://huggingface.co/datasets/<hf_repo>/resolve/<hf_revision>/<file>).
# Every other entry, file, revision, URL form and fetch path that reaches the repository stays refused. Repository ids are
# compared case-insensitively. A malformed record refuses everything it would touch.
excluded_dataset_exceptions:
  - excluded: "RadImageNet"
    id: "radimagenet_vqa_ct_mri_pathology"
    name: "RadImageNet-VQA (CT/MRI pathology)"
    hf_repo: "raidium/RadImageNet-VQA"
    hf_revision: "9add2548cca069f088b9d0e44bfac849a53a5c31"
    hf_files: "alignment/train-NNNNN-of-00059.parquet, NNNNN = 00000 to 00058"
    approved: "user approval of docs/compliance.md section 5 'RadImageNet-VQA exception'; written permission from RadImageNet LLC dated 2026-12-12, held by the user (recorded on the user's report); the official training split only"
"""
D2_RECORDS = PROPOSED_DENYLIST

# The permission as recorded (coordinator decision of 2026-12-15 on the user's report; the kvasir_capsule precedent).
PERMISSION_RECORD = (
    "Written permission from RadImageNet LLC dated 2026-12-12, countersigned (the user's report), held by the user; its "
    "text was not provided to the repository (the user's choice, 2026-12-15 05:49 CET). Scope as confirmed by the user on "
    "2026-12-15 05:52 CET: (1) training on the official train split, including training samples derived from its "
    "images; (2) the public CC BY-NC-SA 4.0 weights of both tracks with RadImageNet named as the source, and the "
    "technical report; (3) the whole team, a for-profit-affiliated team and cash prizes; (4) overriding the Hugging Face "
    "click-through agreement's restrictions for this use, with no recall of the released weights; (5) the val split for "
    "evaluation. Recorded on the user's report.")


def _proposed_text() -> str:
    """The real configs/denylist.yaml with D1 and D2 applied by exact text replacement, as a person following
    WORDING_v3 would (the real file is only read). Once the user has applied the wording, the real text is used as it is;
    test_real_denylist_state_for_the_planned_entry then checks that it holds exactly the approved records."""
    text = guard.DENYLIST_PATH.read_text()
    if PROPOSED_DENYLIST in text:
        return text
    assert text.count(D1_OLD) == 1 and text.count(D2_COMMENT_OLD) == 1, "configs/denylist.yaml changed: re-derive the wording"
    text = text.replace(D1_OLD, D1_NEW).replace(D2_COMMENT_OLD, D2_COMMENT_NEW)
    return text.rstrip("\n") + "\n\n" + PROPOSED_DENYLIST


def _proposed(tmp_path, extra: dict | None = None):
    """A temporary denylist: the real rules with the proposed changes (and test variations) applied."""
    r = yaml.safe_load(_proposed_text())
    r.update(extra or {})
    p = tmp_path / "denylist.yaml"
    p.write_text(yaml.safe_dump(r, sort_keys=False))
    return p


@pytest.fixture
def proposed(tmp_path, monkeypatch):
    rules = yaml.safe_load(_proposed(tmp_path).read_text())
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


def _approved(e):
    return {e["id"]: dict(L.row_for(e), status="approved", approved_by="tester", approved_date="2026-12-15")}


def _other_entry(ref=None, eid="raidium_ct_mri_region", name="Raidium CT/MRI region VQA"):
    """Another entry, whose id and name avoid every exclusion, pointed at the repository (the review's probe)."""
    e = _with_permission(ENTRY)
    e["id"], e["name"] = eid, name
    if ref is not None:
        e["source"]["download"] = [ref]
    return e


# The real state moves through the gates (exception record in the real denylist; row stamped), so the tests on the REAL
# files check whichever state holds; the gate logic itself is tested on temporary copies.
def _real_exception() -> bool:
    return bool(guard.rules().get("excluded_dataset_exceptions"))


def _real_row_approved() -> bool:
    return (L.load_ledger().get(EID) or {}).get("status") == "approved"


def _refused(fn, *a, **k) -> bool:
    try:
        fn(*a, **k)
    except ComplianceError:
        return True
    return False


# ---- guard: exact id + name exception ------------------------------------------------------------------------------------
NEGATIVE_NAMES = ["RadImageNet", "radimagenet", "RadImageNet (MSK MRI)", "Refined RadImageNet", "RadImageNet-VQA",
                  "RadImageNet-VQA benchmark", "RadImageNet-VQA 500 test", "radimagenet-vqa (ct/mri pathology)",
                  NAME + " ", " " + NAME, NAME + " benchmark", "RadImageNet-VQA (CT/MRI pathology, test)",
                  "RadImageNet-VQA (CT/MRI region)", "Refined-RadImagenet"]
NEGATIVE_IDS = ["radimagenet", "radimagenet_vqa", "radimagenet_vqa_test", "radimagenet_vqa_ct_mri_pathology_test",
                "radimagenet_vqa_ct_mri_region", "radimagenet_vqa_benchmark", "radimagenet_vqa_500_test", EID.upper(),
                EID + "\n", EID + "_2"]


@pytest.mark.parametrize("s", NEGATIVE_NAMES + NEGATIVE_IDS)
def test_real_denylist_refuses_every_other_radimagenet_name_and_id(s):
    """Before and after the user's wording is applied."""
    with pytest.raises(ComplianceError, match="excluded"):
        guard.assert_dataset_not_excluded(s)


def test_real_denylist_state_for_the_planned_entry():
    """Today (no exception record): the id, the name, the entry and the repository are refused. Once WORDING_v3 D1-D2 are
    applied: the real records must be exactly the approved ones, the repository stays in forbidden_mirrors, and only
    then does this entry pass the guard."""
    r = guard.rules()
    errs = "\n".join(validate_entry(ENTRY, EID))
    assert REPO in r["forbidden_mirrors"] and "forbidden_hf_files" not in r
    if not _real_exception():
        for s in (EID, NAME):
            with pytest.raises(ComplianceError, match="excluded"):
                guard.assert_dataset_not_excluded(s)
        with pytest.raises(ComplianceError, match="excluded"):
            guard.assert_entry_not_excluded(ENTRY)
        with pytest.raises(ComplianceError, match="denylisted mirror"):
            guard.assert_allowed_hf_repo(REPO, purpose="train", entry=ENTRY)
        assert "is excluded (RadImageNet" in errs and f"download ref {REPO} is denylisted" in errs
    else:
        want = yaml.safe_load(PROPOSED_DENYLIST)["excluded_dataset_exceptions"]
        assert r["excluded_dataset_exceptions"] == want
        text = guard.DENYLIST_PATH.read_text()
        assert D1_NEW in text and D2_COMMENT_NEW in text and PROPOSED_DENYLIST in text
        guard.assert_entry_not_excluded(ENTRY)
        assert "excluded" not in errs and "denylisted" not in errs
    assert ("placeholder" in errs) == (not L.permission_on_file(ENTRY["license"]))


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


GOOD_REC = yaml.safe_load(PROPOSED_DENYLIST)["excluded_dataset_exceptions"][0]
BASE_REC = {k: GOOD_REC[k] for k in ("excluded", "id", "name", "approved")}


@pytest.mark.parametrize("recs", [
    [{k: v for k, v in GOOD_REC.items() if k != "approved"}],             # a field missing
    [GOOD_REC | {"scope": "all"}],                                        # an extra field
    [GOOD_REC | {"excluded": "RadImageNet-VQA"}],                         # not an excluded_datasets entry
    [GOOD_REC | {"id": "Radimagenet VQA"}],                               # not a registry id
    [GOOD_REC | {"id": "hyperkvasir_extra"}],                             # nothing to lift: never refused
    [GOOD_REC | {"name": NAME + " "}],                                    # padded string
    [GOOD_REC, BASE_REC | {"id": "radimagenet_vqa_other"}],               # the name twice
    {"excluded": "RadImageNet"},                                           # not a list
    [{k: v for k, v in GOOD_REC.items() if k != "hf_files"}],             # a partial repository binding
    [GOOD_REC | {"hf_repo": "someorg/radimagenet-copy"}],                  # a repository that is not in forbidden_mirrors
    [GOOD_REC | {"hf_repo": "raidium/RadImageNet-VQA/benchmark"}],         # not an owner/name id
    [GOOD_REC | {"hf_revision": "main"}],                                 # a branch, not a pinned commit
    [GOOD_REC | {"hf_revision": REV.upper()}],                            # not lower-case hex
    [GOOD_REC | {"hf_files": "alignment/train-*-of-00059.parquet"}],      # a glob, not the NNNNN form
    [GOOD_REC | {"hf_files": "alignment/train-NNNNN-of-00059.parquet"}],  # no range
    [GOOD_REC | {"hf_files": "alignment/train-NNNNN-of-00059.parquet, NNNNN = 00058 to 00000"}],    # reversed range
    [GOOD_REC | {"hf_files": "alignment/../benchmark/NNNNN.parquet, NNNNN = 00000 to 00000"}],     # a dot segment
    [GOOD_REC | {"hf_files": "alignment//train-NNNNN.parquet, NNNNN = 00000 to 00001"}],          # an empty segment
    [GOOD_REC | {"hf_files": "alignment/*NNNNN.parquet, NNNNN = 00000 to 00001"}],                # a glob character
    [GOOD_REC, GOOD_REC | {"id": "radimagenet_vqa_other", "name": "RadImageNet-VQA (other)"}],     # the repository twice
    [GOOD_REC, GOOD_REC | {"id": "radimagenet_vqa_other", "name": "RadImageNet-VQA (other)",
                           "hf_repo": "RAIDIUM/radimagenet-vqa"}],                                   # twice, other case
])
def test_malformed_exceptions_fail_closed(tmp_path, monkeypatch, recs):
    rules = yaml.safe_load(_proposed(tmp_path, {"excluded_dataset_exceptions": recs}).read_text())
    monkeypatch.setattr(guard, "rules", lambda: rules)
    with pytest.raises(ComplianceError):
        guard.assert_dataset_not_excluded(NAME)
    with pytest.raises(ComplianceError):
        guard.assert_allowed_hf_repo(REPO, purpose="train", entry=ENTRY)
    guard.assert_dataset_not_excluded("HyperKvasir")                       # names no exclusion matches are untouched


def test_an_exception_without_a_repository_binding_binds_no_repository(tmp_path, monkeypatch):
    """A record of the four base fields lifts the name exclusion only; the repository stays a denylisted mirror."""
    rules = yaml.safe_load(_proposed(tmp_path, {"excluded_dataset_exceptions": [BASE_REC]}).read_text())
    monkeypatch.setattr(guard, "rules", lambda: rules)
    guard.assert_entry_not_excluded(ENTRY)
    with pytest.raises(ComplianceError, match="denylisted mirror"):
        guard.assert_allowed_hf_repo(REPO, purpose="train", entry=ENTRY)
    assert any("denylisted" in x for x in validate_entry(ENTRY, EID))


# ---- guard: the repository binding (probe_guard.json real_repo_refused / prop_*; probe_download.txt) ---------------------
REPO_SPELLINGS = [REPO, "raidium/radimagenet-vqa", "RAIDIUM/RadImageNet-VQA", "Raidium/RadImageNet-VQA",
                  "RAIDIUM/RADIMAGENET-VQA", "datasets/raidium/RadImageNet-VQA", "DATASETS/raidium/radimagenet-vqa",
                  " raidium/RadImageNet-VQA", "raidium/RadImageNet-VQA ", "raidium/RadImageNet-VQA/",
                  "ｒａｉｄｉｕｍ/ＲａｄＩｍａｇｅＮｅｔ-ＶＱＡ"]          # the last one fullwidth (NFKC)
PURPOSES = ["train", "eval", "reference", "audit"]


@pytest.mark.parametrize("repo", REPO_SPELLINGS + ["VQA-DeepLearning/RADIMAGENET-VQA-500-TEST", "ryandcunha/MMBU",
                                                   "OPENGVLAB/gmai-mmbench", "nirschl-lab/X", "MedOtter/BRATS2023-x"])
@pytest.mark.parametrize("purpose", PURPOSES)
def test_real_denylist_refuses_denylisted_repositories_in_any_spelling(repo, purpose):
    """Hugging Face resolves repository ids case-insensitively (review: /api/datasets/RAJPURKAR/SQUAD answers
    rajpurkar/squad), so the denylist is compared case-folded (and NFKC, without a type prefix or padding). Without an
    entry every spelling is refused, before and after the wording is applied; once it is applied, the bound entry alone
    passes, for training."""
    with pytest.raises(ComplianceError):
        guard.assert_allowed_hf_repo(repo, purpose=purpose)
    if _real_exception() and purpose == "train" and guard.repo_key(repo) == guard.repo_key(REPO):
        guard.assert_allowed_hf_repo(repo, purpose=purpose, entry=ENTRY)
    else:
        with pytest.raises(ComplianceError):
            guard.assert_allowed_hf_repo(repo, purpose=purpose, entry=ENTRY)


@pytest.mark.parametrize("repo", REPO_SPELLINGS)
@pytest.mark.parametrize("purpose", PURPOSES)
def test_repository_refused_without_its_bound_entry(proposed, repo, purpose):
    """Every caller without the bound entry (build_reference_hashes, the fetch_lists modules, package/export.py, ...) is
    refused, for every purpose; the bound entry itself only for training."""
    with pytest.raises(ComplianceError, match="denylisted mirror"):
        guard.assert_allowed_hf_repo(repo, purpose=purpose)
    for other in (_other_entry(), {"id": EID, "name": "RadImageNet-VQA benchmark"}, {"id": "rin_vqa_copy", "name": NAME}):
        with pytest.raises(ComplianceError):
            guard.assert_allowed_hf_repo(repo, purpose=purpose, entry=other)
    if purpose == "train":
        guard.assert_allowed_hf_repo(repo, purpose=purpose, entry=ENTRY)
    else:
        with pytest.raises(ComplianceError):
            guard.assert_allowed_hf_repo(repo, purpose=purpose, entry=ENTRY)


def test_other_repositories_are_unchanged(proposed):
    guard.assert_allowed_hf_repo("SimulaMet-HOST/HyperKvasir", purpose="train")
    guard.assert_allowed_hf_repo("simulamet-host/hyperkvasir", purpose="train", entry=_other_entry())
    guard.assert_hf_files_allowed("SimulaMet-HOST/HyperKvasir", None, None, None)       # no file rule for other repos
    with pytest.raises(ComplianceError, match="denylisted mirror"):
        guard.assert_allowed_hf_repo("convergedmachine/refined-radimagenet", purpose="train")


@pytest.mark.parametrize("repo", REPO_SPELLINGS)
def test_only_the_59_files_at_the_pinned_revision(proposed, repo):
    guard.assert_hf_files_allowed(repo, TRAIN, REV, ENTRY)
    guard.assert_hf_files_allowed(repo, TRAIN[3:5], REV, ENTRY)             # a subset of the 59 files
    with pytest.raises(ComplianceError, match="never as a whole snapshot"):
        guard.assert_hf_files_allowed(repo, None, REV, ENTRY)
    for files in ([BENCH], ["alignment/val-00000-of-00007.parquet"], ["instruct/train-00000-of-00060.parquet"],
                  ["README.md"], TRAIN + [BENCH], ["alignment/train-*"], ["alignment/*"], ["*.parquet"], ["alignment/"],
                  [""], [TRAIN[0].upper()], ["./" + TRAIN[0]], ["/" + TRAIN[0]], ["alignment//" + TRAIN[0][10:]],
                  ["alignment/train-00059-of-00059.parquet"], [], "alignment/train-00000-of-00059.parquet"):
        with pytest.raises(ComplianceError):
            guard.assert_hf_files_allowed(repo, files, REV, ENTRY)
    for rev in ("main", REV.upper(), REV[:12], "refs/convert/parquet", "0" * 40, None):
        with pytest.raises(ComplianceError, match="revision"):
            guard.assert_hf_files_allowed(repo, TRAIN, rev, ENTRY)
    for entry in (None, _other_entry(), {"id": "rin_vqa_copy", "name": NAME}):
        with pytest.raises(ComplianceError):
            guard.assert_hf_files_allowed(repo, TRAIN, REV, entry)


# ---- guard: URLs into the repository (probe_guard.json prop_url_refused / validate_hf_repo_of) ---------------------------
BASE = f"https://huggingface.co/datasets/{REPO}"
GOOD_URLS = [f"{BASE}/resolve/{REV}/{TRAIN[0]}", f"https://hf.co/datasets/{REPO}/resolve/{REV}/{TRAIN[58]}",
             f"https://huggingface.co/datasets/raidium/radimagenet-vqa/resolve/{REV}/{TRAIN[7]}",
             f"HTTPS://HUGGINGFACE.CO/datasets/{REPO}/resolve/{REV}/{TRAIN[1]}"]
BAD_URLS = [
    # the review's probe (probe_guard.json prop_url_refused), every one of them refused now
    f"{BASE}/resolve/{REV}/{BENCH}",
    f"https://HuggingFace.co/datasets/{REPO}/resolve/{REV}/{BENCH}",
    f"HTTPS://huggingface.co/datasets/{REPO}/resolve/{REV}/{BENCH}",
    f"https://huggingface.co/datasets/raidium/radimagenet-vqa/resolve/{REV}/{BENCH}",
    f"https://huggingface.co/api/datasets/{REPO}/parquet/benchmark/test/0.parquet",
    f"{BASE}/resolve/refs%2Fconvert%2Fparquet/benchmark/test/0000.parquet",
    f"{BASE}/resolve/refs/convert/parquet/benchmark/test/0000.parquet",
    f"{BASE}/resolve/{REV}/./{BENCH}",
    f"{BASE}/resolve/{REV}/alignment/../{BENCH}",
    f"{BASE}/resolve/{REV}//{BENCH}",
    f"https://huggingface.co:443/datasets/{REPO}/resolve/{REV}/{BENCH}",
    f"{BASE}/resolve/{REV}/benchmark%252Ftest-00000-of-00001.parquet",
    f"https://datasets-server.huggingface.co/rows?dataset={REPO}&config=benchmark&split=test",
    # more forms: aliases, encodings, other files and revisions, other URL forms
    f"https://hf.co/datasets/{REPO}/resolve/{REV}/{BENCH}",
    f"https://www.huggingface.co/datasets/{REPO}/resolve/{REV}/{TRAIN[0]}",
    f"https://huggingface.co.:443/datasets/{REPO}/resolve/{REV}/{BENCH}",
    f"https://huggingface.co:443/datasets/{REPO}/resolve/{REV}/{TRAIN[0]}",
    f"https://huggingface.co:8443/datasets/{REPO}/resolve/{REV}/{TRAIN[0]}",
    f"http://huggingface.co/datasets/{REPO}/resolve/{REV}/{TRAIN[0]}",
    f"https://user@huggingface.co/datasets/{REPO}/resolve/{REV}/{TRAIN[0]}",
    f"{BASE}/resolve/{REV}/alignment%2F..%2F{BENCH}",
    f"{BASE}/resolve/{REV}/alignment/%2e%2e/{BENCH}",
    f"{BASE}/resolve/{REV}/alignment/%252e%252e/{BENCH}",
    f"{BASE}/resolve/{REV}/{TRAIN[0]}/",
    f"{BASE}/resolve/{REV}/{TRAIN[0]}?download=true",
    f"{BASE}/resolve/{REV}/{TRAIN[0]}#frag",
    f"{BASE}/resolve/{REV}/{TRAIN[0]};x",
    f"{BASE}/resolve/{REV}\\{TRAIN[0]}",
    f"{BASE}/resolve/{REV}/{TRAIN[0]}\t",
    f"{BASE}/blob/{REV}/{TRAIN[0]}",
    f"{BASE}/raw/{REV}/{TRAIN[0]}",
    f"{BASE}/resolve/main/{TRAIN[0]}",
    f"{BASE}/resolve/{REV.upper()}/{TRAIN[0]}",
    f"{BASE}/resolve/{REV}/alignment/val-00000-of-00007.parquet",
    f"{BASE}/resolve/{REV}/instruct/train-00000-of-00060.parquet",
    f"{BASE}/resolve/{REV}/README.md",
    f"{BASE}/resolve/{REV}/alignment/train-00059-of-00059.parquet",
    BASE, BASE + "/", f"{BASE}/tree/main", f"{BASE}/tree/{REV}/alignment",
    f"https://huggingface.co/{REPO}/resolve/{REV}/{TRAIN[0]}",
    f"https://huggingface.co/spaces/{REPO}/resolve/{REV}/{TRAIN[0]}",
    f"https://huggingface.co/api/datasets/{REPO}/tree/{REV}/alignment",
    f"https://huggingface.co/api/resolve-cache/datasets/{REPO}/{REV}/{BENCH}",
    f"https://huggingface.co/datasets/someorg/other/resolve/main/../../{REPO}/resolve/{REV}/{BENCH}",
    f"https://cdn-lfs.huggingface.co/datasets/{REPO}/{BENCH}",
    f"https://datasets-server.huggingface.co/parquet?dataset=raidium%2FRadImageNet-VQA",
    f"https://datasets-server.huggingface.co/rows?dataset=RAIDIUM/radimagenet-vqa&config=alignment&split=train",
    f"huggingface.co/datasets/{REPO}/resolve/{REV}/{TRAIN[0]}",              # no scheme: curl would complete it
    f"https:huggingface.co/datasets/{REPO}/resolve/{REV}/{BENCH}",
    f"//huggingface.co/datasets/{REPO}/resolve/{REV}/{TRAIN[0]}",
    f"HF.CO/datasets/{REPO}/resolve/{REV}/{BENCH}",
    # the host in other spellings (review of 1dce948, A02-A04; curl resolves them to huggingface.co): never the one form
    f"https://ｈｕｇｇｉｎｇｆａｃｅ.co/datasets/{REPO}/resolve/{REV}/{BENCH}",
    f"https://huggingface。co/datasets/{REPO}/resolve/{REV}/{BENCH}",
    f"https://ｈｆ.co/datasets/{REPO}/resolve/{REV}/{BENCH}",
    f"https://ｈｕｇｇｉｎｇｆａｃｅ.co/datasets/{REPO}/resolve/{REV}/{TRAIN[0]}",
    f"https://ＨＵＧＧＩＮＧＦＡＣＥ．ＣＯ/datasets/{REPO}/resolve/{REV}/{TRAIN[0]}",
    f"https://huggingface\uff61co/datasets/{REPO}/resolve/{REV}/{TRAIN[0]}",
    f"https://hugging\u00adface.co/datasets/{REPO}/resolve/{REV}/{TRAIN[0]}",
    # a variation selector (UTS #46 drops it)
    f"https://hugging\U000e0100face.co/datasets/{REPO}/resolve/{REV}/{BENCH}",
    f"ｈｕｇｇｉｎｇｆａｃｅ.co/datasets/{REPO}/resolve/{REV}/{TRAIN[0]}",
]


@pytest.mark.parametrize("url", BAD_URLS)
def test_every_other_url_into_the_repository_is_refused(proposed, url):
    """Refused for the bound entry too: only a resolve URL at the pinned revision naming one of the 59 files passes."""
    for entry in (ENTRY, None, _other_entry()):
        with pytest.raises(ComplianceError):
            guard.assert_hf_url_allowed(url, entry=entry)


@pytest.mark.parametrize("url", BAD_URLS + GOOD_URLS)
def test_real_denylist_refuses_every_url_into_the_repository(url):
    """Before the wording is applied every URL into the repository is refused; after it, only GOOD_URLS pass, for the
    bound entry only."""
    with pytest.raises(ComplianceError):
        guard.assert_hf_url_allowed(url)
    if _real_exception() and url in GOOD_URLS:
        guard.assert_hf_url_allowed(url, entry=ENTRY)
    else:
        with pytest.raises(ComplianceError):
            guard.assert_hf_url_allowed(url, entry=ENTRY)


@pytest.mark.parametrize("url", GOOD_URLS)
def test_a_resolve_url_of_a_training_file_passes_for_the_bound_entry_only(proposed, url):
    guard.assert_hf_url_allowed(url, entry=ENTRY)
    for entry in (None, _other_entry(), {"id": "rin_vqa_copy", "name": NAME}, {"id": EID, "name": "x"}):
        with pytest.raises(ComplianceError):
            guard.assert_hf_url_allowed(url, entry=entry)
    with pytest.raises(ComplianceError):
        guard.assert_hf_url_allowed(url, entry=ENTRY, purpose="reference")


@pytest.mark.parametrize("url", [u for u in BAD_URLS if "datasets-server" not in u and "cdn-lfs" not in u])
def test_hf_urls_name_their_repository(url):
    """validate._hf_repo_of finds the repository of every Hugging Face URL form (the review's probe got None for the
    upper-case host, the upper-case scheme and the explicit port)."""
    repo = _hf_repo_of({"method": "http", "ref": url})
    assert repo is not None and guard.repo_key(repo) in (guard.repo_key(REPO), "someorg/other"), (url, repo)


REGISTRY_HF_URLS = sorted({str(r["ref"]) for p in sorted(L.DATASETS.glob("*.yaml"))
                           for r in (yaml.safe_load(p.read_text())["source"].get("download") or [])
                           if str(r.get("ref", "")).startswith("https://huggingface.co/")})


def test_other_hugging_face_urls_are_unchanged_but_must_be_clean():
    """Every Hugging Face URL in the registry (other repositories) passes as before; any Hugging Face URL with '.', '..'
    or empty path segments, a backslash, whitespace or double percent-encoding is refused (a client may resolve it into
    another repository)."""
    assert len(REGISTRY_HF_URLS) >= 5
    for url in REGISTRY_HF_URLS + ["https://huggingface.co/datasets/someorg/other/resolve/main/x.zip",
                                   "https://huggingface.co/datasets/SomeOrg/Other", "https://hf.co/someorg/model",
                                   "https://example.org/a/../b.zip", "https://example.org//b.zip"]:
        guard.assert_hf_url_allowed(url)
    assert guard.parse_hf_url("someorg/other") is None and guard.parse_hf_url("kaggle:owner/dataset") is None
    for url in ("huggingface.co/datasets/someorg/other/resolve/main/x.zip",
                "https://huggingface.co/datasets/someorg/other/resolve/main/a/../x.zip",
                "https://huggingface.co/datasets/someorg/other/resolve/main/./x.zip",
                "https://huggingface.co/datasets/someorg/other/resolve/main//x.zip",
                "https://huggingface.co/datasets/someorg/other/resolve/main/a%2F..%2Fx.zip",
                "https://huggingface.co/datasets/someorg/other/resolve/main/x%2520y.zip",
                "https://huggingface.co/datasets/someorg/other/resolve/main\\x.zip",
                "https://HF.CO:443/datasets/someorg/other/resolve/main/a/../x.zip"):
        with pytest.raises(ComplianceError):
            guard.assert_hf_url_allowed(url)


# ---- the review of 1dce948 (scratch review_fix/out/probe_review_wt*.json): the host in other spellings ---------------
# A02-A04, A39 and A42 passed assert_hf_url_allowed in both states (parse_hf_url gave None, validate._hf_repo_of None),
# and B07, B08 and B12 reached fetch_http, i.e. curl, which resolves a fullwidth host to huggingface.co (libidn2,
# UTS #46). guard.normalize_host now reads the host as clients do before any matching.
FW = "ｈｕｇｇｉｎｇｆａｃｅ.co"
REVIEW_HOST_URLS = {
    "A02 fullwidth host, benchmark": (f"https://{FW}/datasets/{REPO}/resolve/{REV}/{BENCH}", REPO, "huggingface.co"),
    "A03 ideographic full stop in host, benchmark": (
        f"https://huggingface。co/datasets/{REPO}/resolve/{REV}/{BENCH}", REPO, "huggingface.co"),
    "A04 fullwidth hf.co, benchmark": (f"https://ｈｆ.co/datasets/{REPO}/resolve/{REV}/{BENCH}", REPO, "hf.co"),
    "A39 500-test re-host, fullwidth host": (
        f"https://{FW}/datasets/VQA-DeepLearning/radimagenet-vqa-500-test/resolve/main/data/test.parquet",
        "VQA-DeepLearning/radimagenet-vqa-500-test", "huggingface.co"),
    "A42 fullwidth host, dev set repo (forbidden_hf_repos)": (f"https://{FW}/datasets/ryandcunha/mmbu/resolve/main/x",
                                                              "ryandcunha/mmbu", "huggingface.co"),
}
HOST_SPELLINGS = {                       # host as written -> the host clients resolve (curl, Python's socket, urllib)
    "ｈｕｇｇｉｎｇｆａｃｅ.co": "huggingface.co", "ＨＵＧＧＩＮＧＦＡＣＥ．ＣＯ": "huggingface.co",
    "huggingface。co": "huggingface.co", "huggingface\uff61co": "huggingface.co", "huggingface．co": "huggingface.co",
    "huggingface\ufe52co": "huggingface.co", "huggingface\u2024co": "huggingface.co",
    "huggingface\ufe12co": "huggingface.co",
    "ｈｆ.co": "hf.co", "ｈｆ。ｃｏ": "hf.co", "hf.co。": "hf.co", "HUGGINGFACE.CO.": "huggingface.co",
    "hugging\u00adface.co": "huggingface.co", "hugging\u200bface.co": "huggingface.co",
    "hugging\u200dface.co": "huggingface.co", "hugging\ufe0fface.co": "huggingface.co",
    "hugging\U000e0100face.co": "huggingface.co", "hugging\u180fface.co": "huggingface.co",
    "datasets-server。huggingface。co": "datasets-server.huggingface.co", "cdn-lfs.ｈｆ.co": "cdn-lfs.hf.co",
    "huggingface.co": "huggingface.co", "bücher.example": "xn--bcher-kva.example",
    "huggingface.cö": "huggingface.xn--c-1ga", "": ""}
UNNORMALISABLE_HOSTS = ["huggingface.co..", ".huggingface.co", "huggingface.co。。", "hugging%66ace.co",
                        "hugging face.co", "\u200b", "a" * 64 + ".huggingface.co"]


@pytest.mark.parametrize("written,want", HOST_SPELLINGS.items())
def test_normalize_host_reads_the_host_as_clients_do(written, want):
    assert guard.normalize_host(written) == want


@pytest.mark.parametrize("written", UNNORMALISABLE_HOSTS)
def test_a_host_that_cannot_be_normalised_is_refused(written):
    """Refused for any repository, a clean path into a repository that no rule names included."""
    assert guard.normalize_host(written) is None
    url = f"https://{written}/datasets/someorg/other/resolve/main/x.zip"
    u = guard.parse_hf_url(url)
    assert u is not None and u["problems"] and u["repo"] is None
    with pytest.raises(ComplianceError, match="cannot be normalised"):
        guard.assert_hf_url_allowed(url)


@pytest.mark.parametrize("url", [f"https://huggingface.co\uff1a443/datasets/{REPO}/resolve/{REV}/{BENCH}",   # NFKC ':'
                                 f"https://huggingface。co\ufe55443/datasets/{REPO}/resolve/{REV}/{BENCH}",
                                 "https://example.org\uff0fx.zip", "https://[::1/x.zip",
                                 "https://example.org:99999/x.zip"])
def test_an_unparsable_url_is_refused(url):
    """urlparse refuses these (a netloc that NFKC turns into ':' or '/', an unclosed IPv6 bracket, a port out of range):
    their host cannot be normalised, so the Hugging Face rules refuse them, whichever host they name."""
    assert guard.parse_hf_url(url)["problems"]
    with pytest.raises(ComplianceError, match="unparsable"):
        guard.assert_hf_url_allowed(url)


@pytest.mark.parametrize("label", REVIEW_HOST_URLS)
def test_review_host_spellings_are_hugging_face_urls(label):
    url, repo, host = REVIEW_HOST_URLS[label]
    u = guard.parse_hf_url(url)
    assert u is not None
    assert (u["host"], u["host_plain"], u["kind"], u["repo"], u["problems"]) == (host, False, "dataset", repo, [])
    assert _hf_repo_of({"method": "http", "ref": url}) == repo


@pytest.mark.parametrize("label", REVIEW_HOST_URLS)
@pytest.mark.parametrize("applied", [False, True], ids=["real denylist", "wording applied"])
def test_review_host_spellings_are_refused(tmp_path, monkeypatch, label, applied):
    """A02-A04, A39, A42: refused with the real denylist and with WORDING_v3 applied, for the bound entry, another entry
    and no entry, for every purpose."""
    if applied:
        rules = yaml.safe_load(_proposed(tmp_path).read_text())
        monkeypatch.setattr(guard, "rules", lambda: rules)
    url = REVIEW_HOST_URLS[label][0]
    for entry in (ENTRY, _other_entry(), None):
        for purpose in ("train", "reference"):
            with pytest.raises(ComplianceError, match="denylisted"):
                guard.assert_hf_url_allowed(url, entry=entry, purpose=purpose)


@pytest.mark.parametrize("written", [h for h, want in HOST_SPELLINGS.items() if want in guard.HF_MAIN_HOSTS and
                                     guard.normalize_host(h) != h.lower().removesuffix(".")])
def test_other_spellings_of_the_host_are_judged_by_the_same_rules(proposed, written):
    """A Hugging Face host in another spelling: a clean URL into a repository that no rule names passes as before, one
    with '..' segments or into a denylisted repository is refused, and a training file at the pinned revision is refused
    for the bound entry too (only https://huggingface.co/... or https://hf.co/..., the host in plain ASCII, is the one
    form that passes)."""
    clean = f"https://{written}/datasets/someorg/other/resolve/main/x.zip"
    if not guard.parse_hf_url(clean)["problems"]:          # invisible characters (format, Cf) are problems themselves
        guard.assert_hf_url_allowed(clean)
    for url in (f"https://{written}/datasets/someorg/other/resolve/main/a/../x.zip",
                f"https://{written}/datasets/{REPO}/resolve/{REV}/{TRAIN[0]}",
                f"https://{written}/datasets/{REPO}/resolve/{REV}/{BENCH}",
                f"https://{written}/datasets/ryandcunha/mmbu/resolve/main/x",
                f"{written}/datasets/{REPO}/resolve/{REV}/{TRAIN[0]}"):
        for entry in (ENTRY, None):
            with pytest.raises(ComplianceError):
                guard.assert_hf_url_allowed(url, entry=entry)
    guard.assert_hf_url_allowed(f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{TRAIN[0]}", entry=ENTRY)


def test_hosts_of_other_sites_are_unchanged():
    for url in ("https://bücher.example/x.zip", "https://例え.テスト/x.zip", "https://huggingface.cö/datasets/" + REPO,
                "https://hf-co.example/datasets/" + REPO, "https://a_b.example.org/x.zip", "https://192.0.2.1/x.zip",
                "https://[2001:db8::1]:8443/x.zip", "kaggle:owner/dataset", "owner/dataset", "…/x.zip"):
        assert guard.parse_hf_url(url) is None, url
        guard.assert_hf_url_allowed(url)


# ---- validate and download: the review's probe_download.txt cases ------------------------------------------------------
HTTP_PROBES = [f"{BASE}/resolve/{REV}/{BENCH}", f"{BASE}/resolve/{REV}/alignment/../{BENCH}",
               f"{BASE}/resolve/{REV}//{BENCH}", f"https://HuggingFace.co/datasets/{REPO}/resolve/{REV}/{BENCH}",
               f"https://huggingface.co:443/datasets/{REPO}/resolve/{REV}/{BENCH}",
               f"https://huggingface.co/datasets/raidium/radimagenet-vqa/resolve/{REV}/{BENCH}",
               f"{BASE}/resolve/{REV}/{TRAIN[0]}"]
PROBE_CASES = (
    [("hf ref, exact repo id, no only_files", _other_entry({"method": "hf", "ref": REPO, "revision": REV, "size_gb": 77}))] +
    [("hf ref, lower-case repo id, no only_files",
      _other_entry({"method": "hf", "ref": "raidium/radimagenet-vqa", "revision": REV, "size_gb": 77}))] +
    [("hf ref, the 59 files, another entry", _other_entry(copy.deepcopy(ENTRY["source"]["download"][0])))] +
    [(f"http ref {u[-60:]}", _other_entry({"method": "http", "ref": u, "size_gb": 0.36})) for u in HTTP_PROBES])


def _no_fetch(monkeypatch, tmp_path):
    """Recorders in place of every fetch: snapshot_download, the http fetch and the budget check."""
    import huggingface_hub

    import data_engine.download as DL
    calls = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo, **kw: calls.append(("snapshot", repo)) or str(tmp_path))
    monkeypatch.setattr(DL, "fetch_http", lambda url, out: calls.append(("http", url)))
    monkeypatch.setattr(DL, "check_budget", lambda *a, **k: None)
    return calls


@pytest.mark.parametrize("label,e", PROBE_CASES, ids=[c[0] for c in PROBE_CASES])
def test_review_probe_refs_of_another_entry_are_refused(proposed, monkeypatch, tmp_path, label, e):
    import data_engine.download as DL
    import data_engine.fetchers as F
    calls = _no_fetch(monkeypatch, tmp_path)
    monkeypatch.setattr(F, "load_config", lambda: {})
    errs = validate_entry(e, label)
    assert errs and all("denylisted" in x or "refused" in x for x in errs), errs
    for dry in (True, False):
        with pytest.raises(ComplianceError):
            DL.download_dataset(e["id"], tmp_path / "raw", _approved(e), {e["id"]: e}, dry_run=dry)
    assert calls == []


@pytest.mark.parametrize("url", HTTP_PROBES[:-1] + [f"{BASE}/resolve/{REV}/{TRAIN[0]}?download=true",
                                                    f"{BASE}/resolve/main/{TRAIN[0]}"])
def test_review_probe_extra_http_ref_on_the_bound_entry_is_refused(proposed, monkeypatch, tmp_path, url):
    """The approved entry with one crafted http ref added (an edit that changes terms_hash, so it would need a new
    human stamp; probed with the stamp simulated): refused by validate and by the download route."""
    import data_engine.download as DL
    import data_engine.fetchers as F
    calls = _no_fetch(monkeypatch, tmp_path)
    monkeypatch.setattr(F, "load_config", lambda: {})
    e = _with_permission(ENTRY)
    e["source"]["download"].append({"method": "http", "ref": url, "size_gb": 0.36})
    assert any("denylisted" in x or "refused" in x for x in validate_entry(e, EID))
    with pytest.raises(ComplianceError):
        DL._download_ref(EID, e, e["source"]["download"][-1], tmp_path / "radimagenet_vqa", tmp_path, _approved(e),
                         {EID: e}, False, False, {"files": [], "human_actions": [], "skipped": [], "flags": [],
                                                  "deferred": []})
    assert calls == []


def test_a_resolve_url_ref_of_a_training_file_passes_for_the_bound_entry(proposed, monkeypatch, tmp_path):
    import data_engine.download as DL
    import data_engine.fetchers as F
    _no_fetch(monkeypatch, tmp_path)
    monkeypatch.setattr(F, "load_config", lambda: {})
    e = _with_permission(ENTRY)
    e["source"]["download"] = [{"method": "http", "ref": f"{BASE}/resolve/{REV}/{TRAIN[0]}", "size_gb": 0.5}]
    assert validate_entry(e, EID) == []
    log = {"files": [], "human_actions": [], "skipped": [], "flags": [], "deferred": []}
    DL._download_ref(EID, e, e["source"]["download"][0], tmp_path / "radimagenet_vqa", tmp_path, _approved(e), {EID: e},
                     True, False, log)
    assert log["files"][0]["dry_run"] is True


# The review of 1dce948 (probe_review_wt*.json B_download): B07 and B08 (another entry) and B12 (the bound entry with an
# http ref added; its stamp simulated) reached fetch_http with a fullwidth-host URL. Now validate.py and the download
# route refuse them before any request, with the real denylist and with WORDING_v3 applied.
REVIEW_HOST_REFS = {
    "B07 other entry, fullwidth-host http ref to the benchmark": (
        "other", REVIEW_HOST_URLS["A02 fullwidth host, benchmark"][0]),
    "B08 other entry, fullwidth-host http ref to the 500-test re-host": (
        "other", REVIEW_HOST_URLS["A39 500-test re-host, fullwidth host"][0]),
    "B12 bound entry + fullwidth-host http ref to the benchmark": (
        "bound", REVIEW_HOST_URLS["A02 fullwidth host, benchmark"][0]),
}


@pytest.mark.parametrize("label", REVIEW_HOST_REFS)
@pytest.mark.parametrize("applied", [False, True], ids=["real denylist", "wording applied"])
def test_review_fullwidth_host_refs_are_refused_before_any_request(monkeypatch, tmp_path, label, applied):
    import data_engine.download as DL
    import data_engine.fetchers as F
    if applied:
        rules = yaml.safe_load(_proposed(tmp_path).read_text())
        monkeypatch.setattr(guard, "rules", lambda: rules)
    kind, url = REVIEW_HOST_REFS[label]
    ref = {"method": "http", "ref": url, "size_gb": 0.36}
    if kind == "other":
        e = _other_entry(ref)
    else:
        e = _with_permission(ENTRY)
        e["source"]["download"].append(ref)
    calls = _no_fetch(monkeypatch, tmp_path)
    monkeypatch.setattr(F, "load_config", lambda: {"radimagenet_vqa": {"hf": {
        "allow_from": "_fetch/hf/allow_ids.json", "allow_templates": ["alignment/train-{id}-of-00059.parquet"]}}})
    allow = tmp_path / "raw" / "radimagenet_vqa" / "_fetch" / "hf"
    allow.mkdir(parents=True)
    (allow / "allow_ids.json").write_text(json.dumps({"ids": R.allow_ids(ENTRY)}))
    errs = validate_entry(e, label)
    assert any("denylisted" in x for x in errs), errs
    for dry in (True, False):
        with pytest.raises(ComplianceError):
            DL.download_dataset(e["id"], tmp_path / "raw", _approved(e), {e["id"]: e}, dry_run=dry)
    assert calls == []


def test_the_bound_repository_never_takes_the_tar_or_range_routes(proposed, tmp_path, monkeypatch):
    import data_engine.download as DL
    import data_engine.fetchers as F
    e = _with_permission(ENTRY)
    called = []
    monkeypatch.setattr(DL, "_hf_tar_stream", lambda *a, **k: called.append("tar"))
    monkeypatch.setattr(DL, "_hf_range_members", lambda *a, **k: called.append("range"))
    part = {"bytes": 1, "git_oid": "0" * 40}
    for hcfg, ref in (({"tar_stream": {"keep_from": "_fetch/keep.json"}},
                       {"method": "hf", "ref": REPO, "revision": REV, "parts": [{"filename": TRAIN[0], **part}]}),
                      ({"range_members": True}, {"method": "hf", "ref": REPO, "revision": REV, "filename": TRAIN[0]}),
                      ({}, {"method": "hf", "ref": REPO, "revision": REV, "parts": [{"filename": TRAIN[0], **part}]})):
        monkeypatch.setattr(F, "load_config", lambda hcfg=hcfg: {"radimagenet_vqa": {"hf": hcfg}})
        with pytest.raises(ComplianceError):
            DL._download_ref(EID, e, ref, tmp_path / "radimagenet_vqa", tmp_path, _approved(e), {EID: e}, True, False,
                             {"files": [], "human_actions": [], "skipped": [], "flags": [], "deferred": []})
    assert not called


# ---- every other fetch path (review: build_reference_hashes, the fetch_lists modules, package/export.py) ----------------
@pytest.mark.parametrize("repo", REPO_SPELLINGS[:6])
def test_every_other_fetch_path_refuses_the_repository(proposed, monkeypatch, tmp_path, repo):
    import huggingface_hub

    import data_engine.fetchers as F
    from data_engine.decontam import build_reference_hashes as BR
    from package import export
    calls = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: calls.append(("snapshot", a, k)))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **k: calls.append(("file", a, k)))
    with pytest.raises(ComplianceError):                                   # package/export.py
        export._snapshot(repo, [TRAIN[0]])
    monkeypatch.setitem(BR.REFERENCE_SETS, "rin_probe", (repo, [BENCH]))    # the reference-hash builder (hf sets)
    with pytest.raises(ComplianceError):
        BR.build_hf("rin_probe", scratch_root=tmp_path, out_dir=tmp_path)

    class _Opener:                                                          # fetchers.hf_file_source: nothing requested
        def open(self, *a, **k):
            calls.append(("open", a))
            raise AssertionError("no request may be sent")
    for name in (TRAIN[0], BENCH):
        with pytest.raises(ComplianceError):
            F.hf_file_source(repo.strip().removeprefix("datasets/").removeprefix("DATASETS/"), name, REV, opener=_Opener())
    assert calls == []


def test_the_ledger_gate_of_every_url_fetch_applies_the_repository_rules(proposed, monkeypatch):
    """data_engine.registry.ledger.assert_download_allowed is the gate of every URL fetch (download.py, its spanned and
    crawled parts, the fetch_lists modules, the reference-hash builder's http sets, tools/gmai_vl_audit.py): it applies
    guard.assert_hf_url_allowed with the entry's own id and name."""
    e = _with_permission(ENTRY)
    ledger, entries = _approved(e), {EID: e}
    L.assert_download_allowed(EID, f"{BASE}/resolve/{REV}/{TRAIN[0]}", ledger, entries)
    L.assert_download_allowed(EID, BASE, ledger, entries, repo_page=True)  # the hf route's host check (repo and files
    for url in BAD_URLS:                                                   # are checked by the hf route itself)
        with pytest.raises(ComplianceError):
            L.assert_download_allowed(EID, url, ledger, entries)
    other = _other_entry()
    with pytest.raises(ComplianceError):
        L.assert_download_allowed(other["id"], f"{BASE}/resolve/{REV}/{TRAIN[0]}", _approved(other), {other["id"]: other})
    from data_engine.decontam import build_reference_hashes as BR           # its http sets go through that gate
    monkeypatch.setattr(L, "load_ledger", lambda *a, **k: ledger)
    monkeypatch.setattr(L, "load_entries", lambda *a, **k: entries)
    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: pytest.fail("no request may be sent"))
    with pytest.raises(ComplianceError):
        BR.build_test_split_spec("rin_probe", ("http", EID, f"{BASE}/resolve/{REV}/{BENCH}"))


def test_crawled_links_into_the_repository_are_refused(proposed, monkeypatch, tmp_path):
    import data_engine.download as DL
    got = []

    def fake_fetch(url, out):
        got.append(url)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"x")
    monkeypatch.setattr(DL, "fetch_http", fake_fetch)
    index = "https://huggingface.co/datasets/someorg/other/resolve/main/"
    page = (f'<html>Index of /<a href="ok.zip">ok</a><a href="a/../../../../{REPO}/resolve/{REV}/{BENCH}">x</a>'
            f'<a href="b/%2e%2e/c.zip">y</a></html>')
    with pytest.raises(ComplianceError):
        DL.crawl_index(index, tmp_path / "crawl", max_bytes=1e9, fetch=lambda u: page)
    assert got == [index + "ok.zip"]                                       # the clean link only


# ---- build paths: the id + name pair check (review: a1_overlay.py and the fetch_lists modules) -----------------------
# data_engine/build_shards.py is render code (build_v9.py RENDER_CODE; e8086b1b is the render code of all 447 v9
# shards), so it keeps its name check, byte-identical to registry-v1 (coordinator, 2026-12-15): for this entry the
# adapter's gate and validate.py check the id and the name together, so no build of the approved name under another id
# gets a record.
PAIR_CHECK_FILES = ["data_engine/a1_overlay.py",
                    *sorted(str(p.relative_to(guard.REPO_ROOT)) for p in (guard.REPO_ROOT / "data_engine" / "fetch_lists").glob("*.py"))]
BORROWED = [("rin_vqa_copy", NAME, "uses part of the exception"), ("radimagenet_vqa_test", NAME, "excluded")]


def test_overlay_and_fetch_list_paths_check_the_id_and_name_pair():
    """No fetch-list module, and not the A1 overlay builder, checks an entry by its name alone: a name-only check would
    let the approved name through under any id."""
    name_only = re.compile(r"assert_dataset_not_excluded\([^)]*\[\s*[\"']name[\"']\s*\]\s*\)")
    hits = [f for f in PAIR_CHECK_FILES if name_only.search((guard.REPO_ROOT / f).read_text())]
    assert hits == []
    assert "assert_entry_not_excluded(cur)" in (guard.REPO_ROOT / "data_engine/a1_overlay.py").read_text()


@pytest.mark.parametrize("eid,name,why", BORROWED)
def test_build_shards_refuses_the_approved_name_under_another_id(proposed, tmp_path, eid, name, why):
    """build_shards.build_dataset passes the approved name (its name check), and the adapter's gate refuses the entry
    before any record is read or written; validate.py refuses the entry as well."""
    from data_engine import build_shards
    e = dict(_with_permission(ENTRY), id=eid, name=name)
    with pytest.raises(ComplianceError, match=why):
        build_shards.build_dataset(e, tmp_path / "raw", tmp_path / "out", None)
    assert not (tmp_path / "raw").exists() and not (tmp_path / "out").exists()
    with pytest.raises(ComplianceError, match=why):
        R.gate(e, _approved(e))
    assert any(why in x for x in validate_entry(e, eid))


# ---- the registry ref and the 59-file allow list -------------------------------------------------------------------------
def test_registry_ref_lists_exactly_the_59_training_files():
    (ref,) = ENTRY["source"]["download"]
    assert ref["method"] == "hf" and ref["ref"] == REPO and ref["revision"] == REV
    files = ref["only_files"]
    assert [f["filename"] for f in files] == TRAIN and sum(f["bytes"] for f in files) == 34526424338
    assert all(len(f["git_oid"]) == 40 for f in files) and len({f["git_oid"] for f in files}) == 59
    assert R.allow_ids(ENTRY) == [f"{i:05d}" for i in range(59)]
    rec = yaml.safe_load(PROPOSED_DENYLIST)["excluded_dataset_exceptions"][0]
    assert (rec["id"], rec["name"], rec["hf_repo"], rec["hf_revision"]) == (EID, NAME, REPO, REV)


def test_the_exception_record_allows_exactly_the_registry_files(proposed):
    (rec,) = guard.excluded_dataset_exceptions()
    assert sorted(rec["hf_file_set"]) == TRAIN and guard.hf_exception_for("RAIDIUM/radimagenet-vqa") == rec
    assert guard.hf_exception_for("raidium/RadImageNet-VQA-copy") is None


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
        assert not any(fnmatch.fnmatch(p, g) for g in ("benchmark/*", "*/val-*", "instruct/*")), p
        assert [f for f in TRAIN + OTHER if fnmatch.fnmatch(f, p)] == [p]


# ---- the permission record, the placeholder check, the ledger row and the stamp tool --------------------------------------
PLACEHOLDERS = ["PENDING: x", "pending: x", "  PENDING", "﻿PENDING: x", "\"PENDING\": x", "Pending", "TBD", "tbd",
                "Written permission dated <PERMISSION_DATE>, scope <SCOPE_AS_WRITTEN>",
                "Written permission from RadImageNet LLC ... Its text is requested and NOT on file, PENDING",
                "Written permission from RadImageNet LLC ... Its text is requested and NOT on file",
                "Written permission from X (text pending)", "Written permission from X; status: Pending review",
                "Written permission from X, PEN​DING", "Written permission from X <date>", "Written permission {DATE}",
                "", "   ", "﻿", "\"\"", "''", None, 0, ["Written permission"], {"text": "x"}, "N/A", "n/a",
                "NA", "none", "null", "-", "?", "TODO", "Written permission (TBC)", "FIXME: permission", "placeholder",
                "﻿Written permission from RadImageNet LLC", "\"Written permission from RadImageNet LLC\"",
                "'Written permission from RadImageNet LLC'", "​Written permission", "“Written permission”"]


@pytest.mark.parametrize("value", PLACEHOLDERS)
def test_permission_placeholders_count_as_no_permission(value):
    assert L.permission_on_file({"permission": value}) is False
    assert not L.permission_on_file({})


def test_recorded_permissions_count_as_on_file():
    assert L.permission_on_file({"permission": PERMISSION_RECORD})
    assert L.permission_on_file({"permission": "Written permission from Simula, received by the user on 2026-11-28."})
    on_file = {}
    for p in sorted(L.DATASETS.glob("*.yaml")):                           # every permission already registered
        d = yaml.safe_load(p.read_text())
        if d["license"].get("permission"):
            on_file[d["id"]] = L.permission_on_file(d["license"])
    assert len(on_file) >= 27 and all(on_file.values()), [k for k, v in on_file.items() if not v]


def test_registry_permission_is_the_recorded_one():
    """The coordinator's record of 2026-12-15, on the user's report: nothing beyond the five confirmed points."""
    lic = ENTRY["license"]
    assert lic["permission"] == PERMISSION_RECORD and L.permission_on_file(lic)
    assert "WORDING_v3" in lic["needs_human"] and "WORDING_v2" not in yaml.safe_dump(ENTRY)
    for gone in ("PENDING", "<PERMISSION_DATE>", "<SCOPE_AS_WRITTEN>", "requested", "benchmark hashing",
                 "radimagenet_vqa_test reference set is adopted", "(on file)"):
        assert gone not in lic["needs_human"], gone


def test_ledger_row_matches_the_permission_state():
    """The permission is recorded, so the row is pending (for the user's stamp after the wording) or approved."""
    row = L.load_ledger()[EID]
    assert row["tier"] == "C" and row["terms_hash"] == L.terms_hash(ENTRY)
    assert row["mmbu_source_risk"] == "nc_hidden_only" and row["split_policy"] == "use=train; group=image"
    assert bool(row["approved_by"]) == bool(row["approved_date"]) == (row["status"] == "approved")
    assert row["status"] in ("pending", "approved") and row["permission"] == PERMISSION_RECORD
    assert not L.permission_on_file(_pending(ENTRY)["license"]) and L.permission_on_file(_with_permission(ENTRY)["license"])


def test_placeholder_permission_can_never_be_stamped_or_downloaded():
    for value in ("PENDING: x", "Written permission dated <PERMISSION_DATE>", "TBD", "\"PENDING\""):
        e = copy.deepcopy(ENTRY)
        e["license"]["permission"] = value
        forged = {EID: dict(L.row_for(e), status="approved", approved_by="x", approved_date="2026-12-15")}
        assert L.row_for(e)["status"] == "blocked" and L.regenerate({EID: e}, forged)[0]["status"] == "blocked"
        with pytest.raises(ComplianceError, match="tier C without written permission"):
            L.assert_dataset_approved(EID, forged, {EID: e})
        with pytest.raises(ComplianceError, match="tier C without written permission"):
            L.assert_download_allowed(EID, f"https://huggingface.co/datasets/{REPO}", forged, {EID: e}, repo_page=True)
        assert any("placeholder" in x for x in validate_entry(e, EID))
    assert L.row_for(ENTRY)["status"] == "pending"                          # recorded: stampable by the user only


def test_entry_validates_once_the_gates_are_open(proposed):
    assert validate_entry(ENTRY, EID) == []
    errs = validate_entry(_pending(ENTRY), EID)
    assert len(errs) == 1 and "placeholder" in errs[0]
    for bad_name in (BENCH, "alignment/val-00000-of-00007.parquet", "alignment/train-00059-of-00059.parquet"):
        bad = copy.deepcopy(ENTRY)
        bad["source"]["download"][0]["only_files"][0]["filename"] = bad_name
        assert any("not one of the 59 files" in x for x in validate_entry(bad, EID)), bad_name
    nofiles = copy.deepcopy(ENTRY)
    del nofiles["source"]["download"][0]["only_files"]
    assert any("never as a whole snapshot" in x for x in validate_entry(nofiles, EID))
    other_rev = copy.deepcopy(ENTRY)
    other_rev["source"]["download"][0]["revision"] = "0" * 40
    assert any("revision" in x for x in validate_entry(other_rev, EID))


def test_registry_wide_validation_is_unchanged(proposed):
    """Under the proposed denylist no other registry entry gains an error (the only one left is the audit-only
    gmai_vl_5_5m_audit entry of an excluded dataset, as before), and this entry validates."""
    errs = {}
    for p in sorted(L.DATASETS.glob("*.yaml")):
        d = yaml.safe_load(p.read_text())
        e = validate_entry(d, d["id"])
        if e:
            errs[d["id"]] = e
    assert set(errs) == {"gmai_vl_5_5m_audit"}, errs


def test_registry_wide_validation_today():
    errs = {}
    for p in sorted(L.DATASETS.glob("*.yaml")):
        d = yaml.safe_load(p.read_text())
        e = validate_entry(d, d["id"])
        if e:
            errs[d["id"]] = e
    assert set(errs) <= {"gmai_vl_5_5m_audit", EID}, errs
    assert (EID in errs) == (not _real_exception())


RELEASE_NATIVES = 150     # the intake's label pass of 2026-12-15 (the draft's 158 provisional natives came from Table 3)
CT_ONLY_ABDOMEN = {"abnormal_entire_organ", "fat_containing_tumor", "gallstone", "post_op", "urolithiasis"}
MRI_ONLY_ABDOMEN = {"enlarged_organ", "liver_disease_", "marrow_abn"}


def test_registry_labels_and_metadata_are_consistent():
    """Every native is a release class '<modality> <location>: <pathology>' (the exact metadata strings of
    alignment/train, label pass of 2026-12-15) with its region's metadata; the abdomen classes are CT or MRI as observed."""
    natives = [lab["native"] for lab in ENTRY["labels"]]
    over = ENTRY["metadata"]["per_class_overrides"]
    assert len(natives) == len(set(natives)) == len(over) == RELEASE_NATIVES and set(over) == set(natives)
    regions = {"abdomen": "abdomen", "ankle foot": "ankle and foot", "brain": "brain", "hip": "hip", "knee": "knee",
               "lung": "lung", "shoulder": "shoulder", "spine": "spine"}
    for n in natives:
        mod, rest = n.split(" ", 1)
        region, pathology = rest.split(": ", 1)
        o = over[n]
        assert (o["modality"], o["submodality"]) == {"ct": ("ct", "conventional ct"), "mri": ("mri", "structural mri")}[mod]
        assert o["body_part"] == regions[region] and "radiology" in o["medical_domain"]
        assert mod == ("ct" if region == "lung" else mod if region == "abdomen" else "mri")
    labs = {lab["native"]: lab for lab in ENTRY["labels"]}
    assert sum(n.endswith(": normal") for n in natives) == 9 and len({lab["target"] for lab in labs.values()}) == 98
    assert not any("PROVISIONAL" in lab["provenance"] for lab in labs.values())
    assert all(lab["provenance"].startswith("release class (alignment/train metadata: ") for lab in labs.values())
    ct_abd = {n.split(": ", 1)[1] for n in natives if n.startswith("ct abdomen: ")}
    mri_abd = {n.split(": ", 1)[1] for n in natives if n.startswith("mri abdomen: ")}
    assert ct_abd - mri_abd == CT_ONLY_ABDOMEN and mri_abd - ct_abd == MRI_ONLY_ABDOMEN and len(ct_abd & mri_abd) == 23
    # 'intra' is one release string in three regions: intra-articular in the knee and ankle foot (Table 3); in the brain,
    # paired with 'extra' (Table 3: extra-axial lesion), intra-axial. Table 3's brain 'intra-articular' is never a target.
    assert labs["mri knee: intra"]["target"] == labs["mri ankle foot: intra"]["target"] == "intra-articular abnormality"
    assert labs["mri brain: intra"]["target"] == "intra-axial lesion" and labs["mri brain: extra"]["target"] == "extra-axial lesion"
    assert "intra-articular abnormality" not in labs["mri brain: intra"]["renderings"]
    a = ENTRY["adapter_args"]
    assert a["holdout_frac"] == 0 and a["per_class_cap"] == 1000 and a["expected"] == {"files": 59, "rows": 750009}
    assert ENTRY["split"]["use"] == ["train"] and ENTRY["mmbu_source_risk"] == "nc_hidden_only"
    assert ENTRY["license"]["tier"] == "C" and ENTRY["license"]["generator"] is None


# ---- the download route (fake snapshot; temporary denylist, ledger row approved in memory) ------------------------------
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
    e = copy.deepcopy(ENTRY)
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
    allow.write_text(json.dumps({"ids": R.allow_ids(e)}))
    moved = copy.deepcopy(e)                                                 # another revision: refused
    moved["source"]["download"][0]["revision"] = "0" * 40
    with pytest.raises(ComplianceError, match="revision"):
        DL.download_dataset(EID, tmp_path, _approved(moved), {EID: moved}, dry_run=True)
    other = _other_entry(copy.deepcopy(e["source"]["download"][0]))         # another entry with the same ref: refused
    with pytest.raises(ComplianceError, match="denylisted mirror"):
        DL.download_dataset(other["id"], tmp_path, _approved(other), {other["id"]: other}, dry_run=True)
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
CLASSES = [("mri", "knee", "meniscal_abnormality"), ("mri", "knee", "normal"), ("ct", "lung", "Nodule")]   # release strings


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
            rows += extra if isinstance(extra, list) else [extra]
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
    with pytest.raises(AdapterError, match="image_sha1.json missing"):
        R.build_keep(e, raw, args)                                         # no keep list without the hash index
    reads.clear()
    hashes = R.hash_pass(e, raw, args)
    assert set(reads) == {("image.bytes",)} and hashes["rows"] == 14 and hashes["identical_group_sizes"] == {"1": 14}
    keep = R.build_keep(e, raw, args)
    assert keep["kept_counts"] == {"ct lung: Nodule": 2, "mri knee: meniscal_abnormality": 2, "mri knee: normal": 2}
    assert keep["class_counts"] == {"ct lung: Nodule": 4, "mri knee: meniscal_abnormality": 5, "mri knee: normal": 5}
    assert keep["eligible_counts"] == keep["class_counts"] and keep["excluded"] == {}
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
    odd = {"k": 99, "mod": "MRI", "loc": "knee", "pat": "Meniscal Abnormality", "abn": True, "img": _image_bytes(99, "PNG")}
    e, raw, _ = _release(tmp_path, extra=odd)
    R.verify_files(e, raw, e["adapter_args"])
    with pytest.raises(AdapterError, match="1 classes are not registered"):
        R.label_pass(e, raw, e["adapter_args"])
    doc = json.loads((raw / "_index" / "labels.json").read_text())
    assert doc["unregistered"] == {"MRI knee: Meniscal Abnormality": 1}          # upper case: not the release spelling
    with pytest.raises(AdapterError, match="not registered"):
        R.build_keep(e, raw, e["adapter_args"])
    flag = {"k": 98, "mod": "mri", "loc": "knee", "pat": "normal", "abn": True, "img": _image_bytes(98, "PNG")}
    e2, raw2, _ = _release(tmp_path / "b", extra=flag)
    R.verify_files(e2, raw2, e2["adapter_args"])
    with pytest.raises(AdapterError, match="is_abnormal disagrees"):
        R.label_pass(e2, raw2, e2["adapter_args"])


def test_keep_list_tampering_and_unknown_encodings_stop_the_adapter(tmp_path, open_gate):
    e, raw, _ = _release(tmp_path)
    args = e["adapter_args"]
    R.verify_files(e, raw, args)
    R.label_pass(e, raw, args)
    R.hash_pass(e, raw, args)
    keep = R.build_keep(e, raw, args)
    path = raw / "_fetch" / "keep.json"
    edited = dict(keep, members=keep["members"] + ["train-00000-of-00002:000001"])
    path.write_text(json.dumps(edited))
    with pytest.raises(AdapterError, match="sha256_of_names"):
        list(iter_dataset(e, raw, tmp_path / "work", source="raw"))
    path.write_text(json.dumps(dict(keep, per_class_cap=5)))
    with pytest.raises(AdapterError, match="does not belong"):
        list(iter_dataset(e, raw, tmp_path / "work", source="raw"))
    path.write_text(json.dumps(dict(keep, dup_max_copies=9)))
    with pytest.raises(AdapterError, match="does not belong"):
        list(iter_dataset(e, raw, tmp_path / "work", source="raw"))
    path.write_text(json.dumps(keep))
    hidx = raw / "_index" / "image_sha1.json"
    h = json.loads(hidx.read_text())
    hidx.write_text(json.dumps(dict(h, time="changed")) + "\n")               # another hash index than the keep list's
    with pytest.raises(AdapterError, match="does not belong"):
        list(iter_dataset(e, raw, tmp_path / "work", source="raw"))
    h["files"][0]["sha1_16"] = h["files"][0]["sha1_16"][:-1]
    hidx.write_text(json.dumps(h) + "\n")                                   # one row short of the label index
    with pytest.raises(AdapterError, match="does not cover the label index"):
        R.build_keep(e, raw, args)
    gif = {"k": 97, "mod": "ct", "loc": "lung", "pat": "Nodule", "abn": True, "img": b"GIF89a" + bytes(40)}
    e2, raw2, _ = _release(tmp_path / "c", n_files=1, rows_per_file=1, extra=gif)
    a2 = e2["adapter_args"]
    R.verify_files(e2, raw2, a2)
    R.label_pass(e2, raw2, a2)
    R.hash_pass(e2, raw2, a2)
    R.build_keep(e2, raw2, a2)
    with pytest.raises(AdapterError, match="neither PNG nor JPEG"):
        list(iter_dataset(e2, raw2, tmp_path / "work2", source="raw"))


def test_identical_images_are_excluded_or_kept_once(tmp_path, open_gate):
    """The keep step's identical-image rules (the release holds 35,071 groups of byte-identical images, 1,060 of them
    under two or more classes): an image under two classes is left out everywhere, a same-class copy is kept once and a
    group of more than dup_max_copies copies is left out whole."""
    def row(k, cls, seed, fmt):
        mod, loc, pat = cls
        return {"k": k, "mod": mod, "loc": loc, "pat": pat, "abn": pat != "normal", "img": _image_bytes(seed, fmt)}
    men, nor, nod = CLASSES
    extra = [row(90, nod, 0, "JPEG"),                                       # k=0's image (meniscal) as a nodule
             row(91, nor, 1, "PNG"),                                        # k=1's image (normal) once more
             row(92, nod, 2, "JPEG"), row(93, nod, 2, "JPEG"), row(94, nod, 2, "JPEG")]   # k=2's image 4 times
    e, raw, source = _release(tmp_path, extra=extra)
    args = e["adapter_args"] = dict(e["adapter_args"], per_class_cap=100)
    R.verify_files(e, raw, args)
    R.label_pass(e, raw, args)
    assert R.hash_pass(e, raw, args)["identical_group_sizes"] == {"1": 11, "2": 2, "4": 1}
    keep = R.build_keep(e, raw, args)
    assert keep["excluded"] == {"conflicting_classes": 2, "duplicate_copy": 1, "over_max_copies": 4}
    assert keep["class_counts"] == {"ct lung: Nodule": 8, "mri knee: meniscal_abnormality": 5, "mri knee: normal": 6}
    assert keep["kept_counts"] == keep["eligible_counts"] == {"ct lung: Nodule": 3, "mri knee: meniscal_abnormality": 4,
                                                              "mri knee: normal": 5}
    f0 = "train-00000-of-00002"
    gone = {f"{f0}:000000", f"{f0}:000007", f"{f0}:000002", f"{f0}:000009", f"{f0}:000010", f"{f0}:000011"}
    assert not gone & set(keep["members"])
    assert len({f"{f0}:000001", f"{f0}:000008"} & set(keep["members"])) == 1          # one copy of the normal image
    recs = list(iter_dataset(e, raw, tmp_path / "work", source="raw"))
    images = [open(r["image"], "rb").read() for r in recs]
    assert len(recs) == 12 and len(set(images)) == 12                     # no image twice, none under two classes
    args3 = dict(args, dup_max_copies=4)                                    # the 4 copies now count as one image
    e3 = dict(e, adapter_args=args3)
    assert R.build_keep(e3, raw, args3)["excluded"] == {"conflicting_classes": 2, "duplicate_copy": 4}


# ---- the real release and its cache (numbers only: no image is opened or shown; tier C) --------------------------------
REAL = R.RAW / "radimagenet_vqa"
VC = ENTRY["adapter_args"]["verified_counts"]
CACHE = compact_root() / EID
needs_index = pytest.mark.skipif(not (REAL / "_index" / "image_sha1.json").is_file(),
                                 reason="RadImageNet-VQA indexes not on disk (not fetched, or the raw folder released)")


def _kept_counts() -> dict:
    """kept per class = min(release - excluded, per_class_cap)"""
    cap = ENTRY["adapter_args"]["per_class_cap"]
    return {c: min(n - VC["excluded_by_class"].get(c, 0), cap) for c, n in VC["release_class_counts"].items()}


def test_verified_counts_add_up():
    """The intake's numbers agree with each other and with the registered natives (no data needed)."""
    assert sorted(VC["release_class_counts"]) == sorted(lab["native"] for lab in ENTRY["labels"])
    assert sum(VC["release_class_counts"].values()) == VC["rows"] == ENTRY["adapter_args"]["expected"]["rows"] == 750009
    assert VC["classes"] == len(VC["release_class_counts"]) == RELEASE_NATIVES
    assert sum(n for c, n in VC["release_class_counts"].items() if c.endswith(": normal")) == VC["normal_rows"] == 196507
    assert sum(VC["excluded_by_class"].values()) == sum(VC["excluded"].values()) == VC["rows"] - VC["eligible"]
    assert set(VC["excluded_by_class"]) <= set(VC["release_class_counts"])
    assert sum(int(k) * v for k, v in VC["identical_group_sizes"].items()) == VC["rows"]
    assert sum(_kept_counts().values()) == VC["keep"]["members"] == VC["records"]["train"] == 104983
    assert VC["files"] == 59 and VC["bytes"] == sum(f["bytes"] for f in ENTRY["source"]["download"][0]["only_files"])
    assert ENTRY["adapter_args"]["dup_max_copies"] == R.DUP_MAX_COPIES == 3


@needs_index
def test_real_indexes_match_verified_counts():
    ver = json.loads((REAL / "_index" / "files_verified.json").read_text())
    only = {f["filename"]: f for f in ENTRY["source"]["download"][0]["only_files"]}
    assert [f["filename"] for f in ver["files"]] == TRAIN
    assert all((f["bytes"], f["git_oid"]) == (only[f["filename"]]["bytes"], only[f["filename"]]["git_oid"])
               for f in ver["files"])
    assert R.local_parquets(R.snapshot_dir(REAL, ENTRY["adapter_args"])) == TRAIN    # never a val/instruct/benchmark file
    labels = json.loads((REAL / "_index" / "labels.json").read_text())
    assert labels["rows"] == VC["rows"] and labels["class_counts"] == VC["release_class_counts"]
    assert not labels["unregistered"] and not labels["registered_unseen"] and labels["checks"]["is_abnormal_disagrees"] == 0
    hashes = json.loads((REAL / "_index" / "image_sha1.json").read_text())
    assert hashes["rows"] == VC["rows"] and hashes["identical_group_sizes"] == VC["identical_group_sizes"]
    assert (REAL.stat().st_mode & 0o7777) == 0o700                         # tier C: owner-only


@needs_index
def test_real_keep_list_matches_verified_counts():
    keep = R.load_keep(ENTRY, REAL, ENTRY["adapter_args"])                 # refuses an edited list or other indexes
    assert len(keep["members"]) == VC["keep"]["members"] and keep["sha256_of_names"] == VC["keep"]["sha256_of_names"]
    assert keep["excluded"] == VC["excluded"] and keep["kept_counts"] == _kept_counts()
    assert {c: keep["class_counts"][c] - keep["eligible_counts"][c] for c in keep["class_counts"]
            if keep["class_counts"][c] != keep["eligible_counts"][c]} == VC["excluded_by_class"]


@pytest.mark.skipif(not (CACHE / "records.jsonl").is_file(), reason="radimagenet_vqa cache not built")
def test_real_cache_matches_verified_counts():
    recs = [json.loads(x) for x in (CACHE / "records.jsonl").read_text().splitlines()]
    man = json.loads((CACHE / "manifest.json").read_text())
    assert man["config_hash"] == compact_config_hash(ENTRY) and man["n_errors"] == 0 and man["verified"]["ok"] is True
    assert dict(Counter(r["split"] for r in recs)) == VC["records"] and {r["official_split"] for r in recs} == {"train"}
    assert dict(Counter(r["labels"][0] for r in recs)) == _kept_counts()
    assert all(len(r["labels"]) == 1 and r["size"] == [224, 224] for r in recs)
    assert len({r["group"] for r in recs}) == len(recs)                     # each image is its own group
    assert (CACHE.stat().st_mode & 0o7777) == 0o700                        # tier C: owner-only


# ---- render text of the CT classes (tasks.build._card; the intake's review item b) ---------------------------------------
# The entry level is MRI ('structural mri'); the 34 CT classes set modality 'ct' / 'conventional ct' in their
# per_class_overrides. The question, rationale, think text and modality context follow the record's class (the metadata
# pass always did). Text only: no image is opened (the view's image path is never read by tasks.build).
OVER = ENTRY["metadata"]["per_class_overrides"]
CT_NATIVES = sorted(n for n in OVER if OVER[n]["modality"] == "ct")


def _view(native, image="/nonexistent/view.png"):
    return {"dataset_id": EID, "image": image, "labels": [native], "relpath": native, "group": native}


def _without_overrides(entry):
    e = copy.deepcopy(entry)
    del e["metadata"]["per_class_overrides"]
    return e


def _sample_text(s):
    return "\n".join(m["content"] for m in s["messages"])


def test_ct_classes_render_ct_wording_and_never_mri():
    """Every CT class over 40 seeds (each context level, the thinking branch, every container, Pass 2): no 'mri' in the
    prompts, answers, rationales or think text; 'conventional ct' and 'A ct image' where the image type is named."""
    from data_engine.tasks import build as B
    assert len(CT_NATIVES) == 34 and all(n.startswith(("ct abdomen: ", "ct lung: ")) for n in CT_NATIVES)
    assert {(OVER[n]["modality"], OVER[n]["submodality"]) for n in CT_NATIVES} == {("ct", "conventional ct")}
    seen = Counter()
    for n in CT_NATIVES:
        for seed in range(40):
            u = B.ungrounded(ENTRY, _view(n), random.Random(seed))
            m = B.metadata(ENTRY, _view(n), random.Random(seed))
            for s in (u, m):
                assert "mri" not in _sample_text(s).lower(), (n, seed, s["task"])
            user, asst = u["messages"][-2]["content"], u["messages"][-1]["content"]
            seen["modality context"] += "A ct image" in user
            seen["question"] += "conventional ct" in user
            seen["think"] += asst.startswith("<think>\nThe image is a conventional ct;")
            seen["rationale"] += "conventional ct" in asst.split("\n</think>\n\n")[-1]
    assert len(seen) == 4 and min(seen.values()) > 0, seen


def test_mri_classes_unchanged_and_ct_classes_differ_only_in_the_modality_words():
    """Against the entry level (what the earlier code rendered for every class): an MRI class renders byte for byte the
    same; a CT class renders the same sample with 'structural mri' -> 'conventional ct' and 'A mri image' -> 'A ct
    image' (same draws, same answer, same everything else)."""
    from data_engine.tasks import build as B
    level = _without_overrides(ENTRY)
    changed = 0
    for n in sorted(OVER):
        for seed in range(12):
            new = json.dumps(B.ungrounded(ENTRY, _view(n), random.Random(seed)))
            old = json.dumps(B.ungrounded(level, _view(n), random.Random(seed)))
            if OVER[n]["modality"] == "mri":
                assert new == old, (n, seed)
            else:
                assert new == old.replace("structural mri", "conventional ct").replace("A mri image", "A ct image")
                changed += new != old
    assert len(OVER) - len(CT_NATIVES) == 116 and changed > 0


@pytest.mark.skipif(not (CACHE / "records.jsonl").is_file(), reason="radimagenet_vqa cache not built")
def test_real_ct_records_render_without_mri():
    """The cached records (label fields only; no image is opened): 26,794 CT records in the 34 CT classes; 20 of each
    class, rendered as text, never say 'mri' and their metadata answers modality 'ct'."""
    from data_engine.tasks import build as B
    by_class = {}
    n_ct = 0
    for line in (CACHE / "records.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["labels"][0] in CT_NATIVES:
            n_ct += 1
            by_class.setdefault(r["labels"][0], [])
            if len(by_class[r["labels"][0]]) < 20:
                by_class[r["labels"][0]].append(r)
    assert n_ct == 26794 and sorted(by_class) == CT_NATIVES
    for n, recs in by_class.items():
        for i, r in enumerate(recs):
            for s in (B.ungrounded(ENTRY, r, random.Random(i)), B.metadata(ENTRY, r, random.Random(i))):
                assert "mri" not in _sample_text(s).lower(), (n, i, s["task"])
            meta = B.metadata(ENTRY, r, random.Random(1000 + i), style_weights=[1, 0, 0, 0])
            pred = json.loads(meta["messages"][-1]["content"])["predicted_metadata"]
            assert pred.get("modality", "ct") == "ct" and pred.get("submodality", "conventional ct") == "conventional ct"
