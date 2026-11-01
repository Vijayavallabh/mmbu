"""Shared TCGA helpers (data_engine/adapters/custom/tcga_common.py, tcga_lists.py), the shared TCGA test-patient list
(data_engine/fetch_lists/tcga_test_patients.py / .json) of the bcss, nucls and tcga_ut entries, and the BCSS
concordance-patient list (data_engine/fetch_lists/bcss_concordance_patients.json) of nucls and tcga_ut."""
import fnmatch
import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest
import yaml

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom import bcss as B
from data_engine.adapters.custom import tcga_common as tc
from data_engine.adapters.custom import tcga_lists as tl
from data_engine.fetch_lists import tcga_test_patients as T

REPO = Path(__file__).resolve().parents[1]
LIST = REPO / "data_engine" / "fetch_lists" / "tcga_test_patients.json"
CONC_LIST = REPO / "data_engine" / "fetch_lists" / "bcss_concordance_patients.json"
DATASETS = REPO / "data_engine" / "registry" / "datasets"


def _write_list(d: Path, patients, extra=(), name="list.json") -> str:
    raw = json.dumps({"patients": list(patients), "extra_patients": list(extra)}).encode()
    (d / name).write_bytes(raw)
    tc._load_list.cache_clear()
    return hashlib.sha256(raw).hexdigest()


# ---- tcga_common ----------------------------------------------------------------------------------------------------
def test_patient_and_site_of_names():
    assert tc.patient_of("rgb/TCGA-A1-A0SK-DX1_id-5ea4_left-1.png") == "TCGA-A1-A0SK"
    assert tc.patient_of("Cholangiocarcinoma/0/TCGA-W5-AA2I-01Z-00-DX1/0_3_502.jpg") == "TCGA-W5-AA2I"
    assert tc.patient_of("TCGA_CS_4941_19960909") is None and tc.patient_of("TCGA-A1-A0S") is None
    assert tc.site_of("TCGA-OL-A5D6") == "OL"


def test_excluded_patients_needs_the_pinned_sha256(tmp_path, monkeypatch):
    monkeypatch.setattr(tc, "LIST_DIR", tmp_path)
    digest = _write_list(tmp_path, ["TCGA-OL-A5D6"], ["TCGA-2Z-A9JN"])
    got = tc.excluded_patients({"test_patients": "list.json", "test_patients_sha256": digest})
    assert got == frozenset({"TCGA-OL-A5D6", "TCGA-2Z-A9JN"})          # patients U extra_patients
    with pytest.raises(AdapterError, match="required"):
        tc.excluded_patients({"test_patients": "list.json"})
    with pytest.raises(AdapterError, match="sha256"):
        tc.excluded_patients({"test_patients": "list.json", "test_patients_sha256": "0" * 64})


@pytest.mark.parametrize("patients", [[], ["TCGA-OL-A5D6-DX1"], ["tcga-ol-a5d6"]])
def test_excluded_patients_refuses_a_list_without_barcodes(tmp_path, monkeypatch, patients):
    monkeypatch.setattr(tc, "LIST_DIR", tmp_path)
    digest = _write_list(tmp_path, patients)
    with pytest.raises(AdapterError, match="barcodes"):
        tc.excluded_patients({"test_patients": "list.json", "test_patients_sha256": digest})


# ---- tcga_lists (pinned lists beside the shared one) -----------------------------------------------------------------
def test_pinned_patients_needs_both_keys_and_the_pinned_sha256(tmp_path, monkeypatch):
    monkeypatch.setattr(tl, "LIST_DIR", tmp_path)
    raw = json.dumps({"patients": ["TCGA-AR-A0TS", "TCGA-C8-A12V"], "note": "free text TCGA-ZZ-ZZZZ"}).encode()
    (tmp_path / "conc.json").write_bytes(raw)
    args = {"concordance_patients": "conc.json", "concordance_patients_sha256": hashlib.sha256(raw).hexdigest()}
    assert tl.pinned_patients(args, "concordance_patients") == frozenset({"TCGA-AR-A0TS", "TCGA-C8-A12V"})
    for drop in args:
        with pytest.raises(AdapterError, match="required"):
            tl.pinned_patients({k: v for k, v in args.items() if k != drop}, "concordance_patients")
    with pytest.raises(AdapterError, match="sha256"):
        tl.pinned_patients(dict(args, concordance_patients_sha256="0" * 64), "concordance_patients")
    with pytest.raises(AdapterError, match="missing"):
        tl.pinned_patients(dict(args, concordance_patients="other.json"), "concordance_patients")
    with pytest.raises(AdapterError, match="file name"):
        tl.pinned_patients(dict(args, concordance_patients="../conc.json"), "concordance_patients")


@pytest.mark.parametrize("doc, why", [({"patients": []}, "barcodes"), ({"patients": ["TCGA-AR-A0TS-DX1"]}, "barcodes"),
                                      ({"patients": [7]}, "barcodes"), ({"patient": ["TCGA-AR-A0TS"]}, "not a TCGA"),
                                      ({"patients": ["TCGA-C8-A12V", "TCGA-AR-A0TS"]}, "sorted"),
                                      ({"patients": ["TCGA-AR-A0TS", "TCGA-AR-A0TS"]}, "duplicates")])
def test_load_patients_refuses_malformed_lists(doc, why):
    with pytest.raises(AdapterError, match=why):
        tl.load_patients(json.dumps(doc).encode())


def test_holdout_is_shared_across_entries_of_one_namespace(tmp_path):
    def ctx(group, frac=0.08, ns="tcga"):
        entry = {"id": group, "source": {"download_group": group}}
        return Context(entry, tmp_path, tmp_path, {"holdout_namespace": ns, "holdout_frac": frac} if ns else {})
    pats = [f"TCGA-A{i % 10}-{i:04d}" for i in range(400)]
    sides = {g: [tc.holdout(ctx(g), p) for p in pats] for g in ("bcss", "nucls", "tcga_ut")}
    assert sides["bcss"] == sides["nucls"] == sides["tcga_ut"]           # the download group does not matter
    expect = ["holdout" if int(hashlib.sha1(f"tcga::{p}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < 0.08 else "train"
              for p in pats]
    assert sides["bcss"] == expect and 0 < expect.count("holdout") < 80
    with pytest.raises(AdapterError, match="holdout_namespace"):
        tc.holdout(ctx("bcss", ns=None), pats[0])


def _square(x):
    return x * x


def test_run_pool_keeps_job_order_and_caps_workers():
    assert list(tc.run_pool(_square, range(7), 1)) == [(i, i * i) for i in range(7)]
    assert list(tc.run_pool(_square, range(30), 3)) == [(i, i * i) for i in range(30)]
    assert tc.workers_arg({"workers": 64}) == tc.MAX_WORKERS == 6
    assert tc.workers_arg({"workers": 0}) == 1 and tc.workers_arg({}) == 6


# ---- list builder (pure readers) --------------------------------------------------------------------------------------
def test_bcss_patients_split_by_test_site():
    rows = [{"": "TCGA-A1-A0SK-DX1"}, {"": "TCGA-OL-A5D6-DX1"}, {"": "TCGA-E2-A14N-DX1"}, {"": "TCGA-AO-A0J2-DX1"}]
    assert T.bcss_patients(rows) == (["TCGA-A1-A0SK", "TCGA-AO-A0J2", "TCGA-E2-A14N", "TCGA-OL-A5D6"],
                                     ["TCGA-E2-A14N", "TCGA-OL-A5D6"])
    with pytest.raises(ValueError, match="barcode"):
        T.bcss_patients([{"": "slide_1"}])


def test_nucls_patients_reads_fold_1_and_requires_test_rows():
    folds = {"fold_1_train.csv": [{"slide_name": "TCGA-A2-A04T-DX1", "type": "train"}],
             "fold_1_test.csv": [{"slide_name": "TCGA-OL-A5D6-DX1", "type": "test"}],
             "fold_999_test.csv": [{"slide_name": "TCGA-A2-A04Q-DX1", "type": "test"}]}
    universe, tests = T.nucls_patients(folds)
    assert universe == ["TCGA-A2-A04T", "TCGA-OL-A5D6"]
    assert tests == {"fold_1_test.csv": ["TCGA-OL-A5D6"], "fold_999_test.csv": ["TCGA-A2-A04Q"]}
    folds["fold_999_test.csv"][0]["type"] = "train"
    with pytest.raises(ValueError, match="fold_999_test"):
        T.nucls_patients(folds)


def test_tcga_ut_patients_reads_internal_and_external_test():
    def row(p, si, se, slide="01Z-00-DX1"):
        return {"path": f"X/0/{p}-{slide}/0_0_500.jpg", "patient": p, "split_internal": si, "split_external": se}
    rows = [row("TCGA-AA-0001", "train", "test"), row("TCGA-AA-0001", "train", "test", "01Z-00-DX2"),
            row("TCGA-AA-0002", "test", "train"), row("TCGA-AA-0003", "valid", "valid")]
    assert T.tcga_ut_patients(rows) == (["TCGA-AA-0001", "TCGA-AA-0002", "TCGA-AA-0003"], ["TCGA-AA-0002"],
                                        ["TCGA-AA-0001"])
    with pytest.raises(ValueError, match="several split values"):
        T.tcga_ut_patients(rows + [row("TCGA-AA-0003", "train", "valid")])
    with pytest.raises(ValueError, match="does not match path"):
        T.tcga_ut_patients([dict(row("TCGA-AA-0001", "train", "train"), patient="TCGA-AA-0009")])


def _matches(globs, name):
    return any(fnmatch.fnmatch(name, g) for g in globs)


def test_site_or_patient_globs_match_exactly_the_excluded_universe_patients():
    universe = ["TCGA-A1-0001", "TCGA-A1-0002", "TCGA-B2-0001", "TCGA-B2-0002", "TCGA-OL-0001"]
    excluded = {"TCGA-A1-0001", "TCGA-B2-0001", "TCGA-B2-0002", "TCGA-OL-0001", "TCGA-ZZ-0001"}
    g = T.site_or_patient_globs(excluded, universe, "*/TCGA-{site}-*", "*/{patient}-*")
    assert g == ["*/TCGA-B2-*", "*/TCGA-OL-*", "*/TCGA-A1-0001-*"]
    for p in universe:
        assert _matches(g, f"Cls/0/{p}-01Z-00-DX1/0_0_500.jpg") == (p in excluded)
    forced = T.site_or_patient_globs(excluded, universe, "TCGA-{site}-*", "{patient}-*", ("OL", "QQ"))
    assert forced == ["TCGA-B2-*", "TCGA-OL-*", "TCGA-QQ-*", "TCGA-A1-0001-*"]
    with pytest.raises(ValueError, match="forced site glob"):
        T.site_or_patient_globs(excluded, universe, "TCGA-{site}-*", "{patient}-*", ("A1",))


def test_bcss_globs_add_the_concordance_test_sites_for_bcss_only():
    data = {"patients": ["TCGA-OL-0001", "TCGA-A2-0002"], "extra_patients": ["TCGA-2Z-0001"],
            "universe": {"bcss": ["TCGA-OL-0001", "TCGA-AR-0001", "TCGA-A2-0001", "TCGA-A2-0002", "TCGA-C8-0002"],
                         "nucls": ["TCGA-AR-0001", "TCGA-A2-0001"], "tcga_ut": ["TCGA-AR-0001", "TCGA-2Z-0001"]}}
    assert T.bcss_excluded(data) == {"TCGA-OL-0001", "TCGA-A2-0002", "TCGA-2Z-0001", "TCGA-AR-0001", "TCGA-C8-0002"}
    g = T.globs(data)
    assert set(T.BCSS_CONCORDANCE_TEST_SITES) | set(T.BCSS_TEST_SITES) <= {x[5:7] for x in g["bcss"] if len(x) == 9}
    assert "TCGA-A2-0002-*" in g["bcss"] and not _matches(g["bcss"], "TCGA-A2-0001-DX1_xmin1_ymin2_MPP-0.2500.png")
    assert not _matches(g["nucls"], "rgb/TCGA-AR-0001-DX1_id-5ea4.png")               # the shared exclusions only
    assert g["tcga_ut"] == ["*/TCGA-2Z-*"] and not _matches(g["tcga_ut"], "Cls/0/TCGA-AR-0001-01Z-00-DX1/0_0_500.jpg")


# ---- the committed list and fetch_config (repository files only) ------------------------------------------------------
def test_committed_list_is_the_union_of_its_sources_and_is_pinned_by_the_three_entries():
    raw = LIST.read_bytes()
    data = json.loads(raw)
    union = set().union(*(set(s["patients"]) for s in data["sources"].values()))
    assert set(data["patients"]) == union and data["patients"] == sorted(union)
    assert not set(data["extra_patients"]) & union
    assert set(data["sources"]) == {"bcss_test_sites", "nucls_fold_1_test", "nucls_fold_999_test",
                                    "tcga_ut_internal_test", "tcga_ut_external_test"}
    bcss_test = data["sources"]["bcss_test_sites"]["patients"]
    assert len(bcss_test) == 45 and {p.split("-")[1] for p in bcss_test} == set(T.BCSS_TEST_SITES)
    digest = hashlib.sha256(raw).hexdigest()
    for eid in ("bcss", "nucls", "tcga_ut"):
        entry = yaml.safe_load((REPO / "data_engine" / "registry" / "datasets" / f"{eid}.yaml").read_text())
        a = entry["adapter_args"]
        assert (a["test_patients"], a["test_patients_sha256"]) == ("tcga_test_patients.json", digest), eid
        assert (a["holdout_namespace"], a["holdout_frac"]) == ("tcga", 0.08), eid


def test_fetch_config_globs_are_generated_from_the_committed_list():
    data = json.loads(LIST.read_text())
    cfg = yaml.safe_load((REPO / "data_engine" / "fetch_config.yaml").read_text())
    want = T.globs(data)
    assert cfg["bcss"]["gdrive"]["exclude"] == want["bcss"]
    assert cfg["nucls"]["extract"]["exclude"] == want["nucls"]
    assert cfg["tcga_ut"]["extract"]["exclude"] == want["tcga_ut"]
    excluded = set(data["patients"]) | set(data["extra_patients"])
    concordance = {p for p in data["universe"]["bcss"] if p.split("-")[1] in T.BCSS_CONCORDANCE_TEST_SITES}
    assert len(concordance) == 48 and T.bcss_excluded(data) == excluded | concordance
    names = {"bcss": "{p}-DX1_xmin1_ymin2_MPP-0.2500.png", "nucls": "rgb/{p}-DX1_id-5ea4_left-1_top-2_bottom-3_right-4.png",
             "tcga_ut": "Cls/3/{p}-01Z-00-DX1/0_0_500.jpg"}
    seen = Counter()
    for group, fmt in names.items():
        for p in data["universe"][group]:
            hit = _matches(want[group], fmt.format(p=p))
            assert hit == (p in excluded or (group == "bcss" and p in concordance)), (group, p)
            seen[group] += hit
    assert seen == {"bcss": 113, "nucls": 81, "tcga_ut": 1988}            # bcss: 90 listed + 23 concordance-site ROIs
    for group in ("bcss", "nucls"):                       # official BCSS test sites as whole-site globs
        assert all(_matches(want[group], fmt) for fmt in (names[group].format(p=f"TCGA-{s}-ZZZZ")
                                                          for s in T.BCSS_TEST_SITES))
    assert all(_matches(want["bcss"], names["bcss"].format(p=f"TCGA-{s}-ZZZZ"))   # concordance sites: whole-site
               for s in T.BCSS_CONCORDANCE_TEST_SITES)                             # globs in bcss only


def test_committed_concordance_list_matches_the_bcss_rois_and_is_pinned_by_nucls_and_tcga_ut():
    raw = CONC_LIST.read_bytes()
    data = json.loads(raw)
    shared = json.loads(LIST.read_text())
    listed = set(shared["patients"]) | set(shared["extra_patients"])
    # the BCSS ROIs (universe = meta/roiBounds.csv) of the concordance-model test sites that are not on the shared list
    want = sorted(p for p in shared["universe"]["bcss"]
                  if p.split("-")[1] in T.BCSS_CONCORDANCE_TEST_SITES and p not in listed)
    pats = data["patients"]
    assert pats == want and len(pats) == 23 and tl.load_patients(raw)[1] == frozenset(pats)
    assert data["counts"] == {"patients": 23, **Counter(p.split("-")[1] for p in pats)}
    assert data["sites"] == list(T.BCSS_CONCORDANCE_TEST_SITES)
    bcss = yaml.safe_load((DATASETS / "bcss.yaml").read_text())["adapter_args"]
    # bcss skips these ROIs by site (concordance_test_sites, before any read), so it does not pin the list
    assert set(bcss["concordance_test_sites"]) == set(T.BCSS_CONCORDANCE_TEST_SITES) and "concordance_patients" not in bcss
    assert {B.site_rule(p.split("-")[1], set(bcss["test_sites"]), set(bcss["concordance_test_sites"]))
            for p in pats} == {"concordance_test"}
    digest = hashlib.sha256(raw).hexdigest()
    for eid in ("nucls", "tcga_ut"):
        a = yaml.safe_load((DATASETS / f"{eid}.yaml").read_text())["adapter_args"]
        assert (a["concordance_patients"], a["concordance_patients_sha256"]) == (CONC_LIST.name, digest), eid
    for organ in ("breast", "kidney", "lung", "prostate"):    # MoNuSAC 2020 training release: no listed patient
        a = yaml.safe_load((DATASETS / f"monusac2020_{organ}.yaml").read_text())["adapter_args"]
        slides = list(a["slides"]) + list(a.get("exclude_slides") or [])
        assert not {s[:12] for s in slides} & set(pats) and "concordance_patients" not in a, organ
