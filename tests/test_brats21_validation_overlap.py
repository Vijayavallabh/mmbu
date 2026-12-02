"""BraTS 2021 validation-cohort cases excluded from the ucsf_pdgm_* and upenn_gbm_* entries (user ruling of 2026-12-01 on
the official-split audit, ruling 3): the builder data_engine.fetch_lists.brats21_validation_overlap on synthetic inputs,
the committed list against the pinned crosswalk and, while it is on disk, TCIA's xlsx itself, the registry wiring
(training_exclude of the seven entries, adapter_args unchanged so the compact caches stay valid), and, while the compact
caches are on disk, the rebuilt list and the groups build_shards.apply_exclusions drops from each cache."""
import copy
import json
import re
from collections import Counter

import pytest

from data_engine import build_shards as B
from data_engine.adapters.core import compact_config_hash, compact_root
from data_engine.fetch_lists import brats21_validation_overlap as M
from data_engine.registry.ledger import load_entries
from package.model_card import split_phrase

DOC = json.loads(M.OUT.read_text())
E = load_entries()
CACHED = all((compact_root() / e / "records.jsonl").is_file() for e in M.ENTRIES)
needs_caches = pytest.mark.skipif(not CACHED, reason="compact caches of ucsf_pdgm_* / upenn_gbm_* not on disk")
# per entry: train-side record groups (patients) and official-train records of the listed patients in the caches as built
# on 2026-11-26 (ucsf_pdgm_*) and 2026-11-30 (upenn_gbm_*); 554 rows of v9 and v9pre came from them
TRAIN_SIDE = {"ucsf_pdgm_diagnosis": (31, 742), "ucsf_pdgm_mgmt": (31, 742), "ucsf_pdgm_tumor_subregion": (31, 1484),
              "ucsf_pdgm_who_grade": (31, 742), "upenn_gbm_idh1": (40, 320), "upenn_gbm_mgmt": (28, 224),
              "upenn_gbm_tumor_subregion": (21, 1004)}


def _row(b, coll, pid=None, t1="Training", t2=""):
    return {"brats21_id": b, "collection": coll, "ucsf_id": pid if coll == "UCSF-PDGM" else None,
            "upenn_id": pid if coll == "UPENN-GBM" else None, "task1_cohort": t1, "task2_cohort": t2}


TOY_CW = {"sources": {"brats2021_mapping": {"sha256": "a" * 64}}, "sha256": "b" * 64, "patients": [
    _row("BraTS2021_00000", "UCSF-PDGM", "UCSF-PDGM-0057", "Training", "Training"),
    _row("BraTS2021_00001", "UCSF-PDGM", "UCSF-PDGM-0096", "Validation", "Validation"),
    _row("BraTS2021_00422", "UPENN-GBM", "UPENN-GBM-00022", "Validation", ""),
    _row("BraTS2021_00423", "UPENN-GBM", "UPENN-GBM-00023", "Validation", "Validation"),
    _row("BraTS2021_01034", "UPENN-GBM", "UPENN-GBM-00001", "Training", ""),
    _row("BraTS2021_01700", "UCSF-PDGM_Additional", None, "Validation", ""),
    _row("BraTS2021_01800", "TCGA-GBM", None, "Validation", "Validation")]}


def _g(records, train, holdout=False, cohorts=()):
    return {"records": records, "train_records": train, "holdout": holdout, "cohorts": set(cohorts)}


def _caches():
    ucsf = {"UCSF-PDGM-0057": _g(24, 24), "UCSF-PDGM-0096": _g(24, 0, holdout=True)}
    upenn = {"UPENN-GBM-00001": _g(8, 8, cohorts=["Training"]), "UPENN-GBM-00022": _g(8, 8, cohorts=["Validation"]),
             "UPENN-GBM-00099": _g(8, 8, cohorts=[None])}
    return {eid: copy.deepcopy(ucsf if part == "ucsf_pdgm" else upenn) for eid, part in M.ENTRIES.items()}


# ---- builder on synthetic inputs ------------------------------------------------------------------------------------
def test_build_on_synthetic_inputs():
    """Validation in either task of the two collections is listed (other collections are not); contained_in counts the
    listed patients each cache holds, by side; the _Additional collections are counted as not held."""
    doc = M.build(TOY_CW, [], set(), _caches())
    assert doc["parts"] == {"ucsf_pdgm": ["UCSF-PDGM-0096"], "upenn_gbm": ["UPENN-GBM-00022", "UPENN-GBM-00023"]}
    assert doc["ids"] == ["UCSF-PDGM-0096", "UPENN-GBM-00022", "UPENN-GBM-00023"]
    assert doc["contained_in"]["ucsf_pdgm_mgmt"] == {"patients": 1, "train_side_patients": 0, "holdout_patients": 1,
                                                     "records": 24, "train_side_official_train_records": 0}
    assert doc["contained_in"]["upenn_gbm_idh1"] == {"patients": 1, "train_side_patients": 1, "holdout_patients": 0,
                                                     "records": 8, "train_side_official_train_records": 8}
    assert doc["not_held"] == {"UCSF-PDGM_Additional": 1, "UPENN-GBM_Additional": 0}
    c = doc["counts"]
    assert (c["ucsf_pdgm"], c["upenn_gbm"], c["upenn_gbm_task1_validation"], c["upenn_gbm_task2_validation"]) == (1, 2, 2, 1)
    assert c["crosswalk_rows_by_cohort (task 1 | task 2)"]["UPENN-GBM"] == {"Training | -": 1, "Validation | -": 1,
                                                                             "Validation | Validation": 1}
    assert doc["patterns"] == M.PATTERNS and doc["source"]["crosswalk"]["sha256"] == "b" * 64
    assert json.loads(M.render(doc)) == doc
    assert M.build(TOY_CW, [], set(), _caches(), xlsx=doc["parts"]) == doc


@pytest.mark.parametrize("change, match", [
    (lambda cw, d, w, c, x: d.append({"scans": {"BraTS2021_00001": "UCSF-PDGM-0433_FU007d"}}), "renamed follow-up"),
    (lambda cw, d, w, c, x: w.add("BraTS2021_00001"), "no UCSF-PDGM v5 scan carries"),
    (lambda cw, d, w, c, x: x["upenn_gbm"].pop(), "xlsx selection differs"),
    (lambda cw, d, w, c, x: c["upenn_gbm_mgmt"]["UPENN-GBM-00001"]["cohorts"].add("Validation"), "upenn_gbm_mgmt"),
    (lambda cw, d, w, c, x: c["upenn_gbm_idh1"]["UPENN-GBM-00022"]["cohorts"].clear(), "upenn_gbm_idh1"),
    (lambda cw, d, w, c, x: c.pop("ucsf_pdgm_who_grade"), "no cache groups"),
    (lambda cw, d, w, c, x: cw["patients"].append(_row("BraTS2021_00002", "UCSF-PDGM", "UCSF-PDGM-0096", "Validation")),
     "shares one"),
])
def test_build_refuses_inconsistent_inputs(change, match):
    cw, documented, without, caches = copy.deepcopy(TOY_CW), [], set(), _caches()
    xlsx = {"ucsf_pdgm": ["UCSF-PDGM-0096"], "upenn_gbm": ["UPENN-GBM-00022", "UPENN-GBM-00023"]}
    change(cw, documented, without, caches, xlsx)
    with pytest.raises(ValueError, match=match):
        M.build(cw, documented, without, caches, xlsx)


def test_rows_from_xlsx():
    """UCSF-PDGM rows give the bare patient number, UPENN-GBM rows the baseline scan; anything else stops the build."""
    from data_engine.adapters.custom.brats2021 import COLS

    def row(b, coll, pid, t1, t2=""):
        return {COLS["collection"]: coll, COLS["patient"]: pid, COLS["task1"]: t1, COLS["task2"]: t2, "brats21_id": b}
    mapping = {"a": row("a", "UCSF-PDGM", "96", "Validation", "Validation"), "b": row("b", "UCSF-PDGM", "57", "Training"),
               "c": row("c", "UPENN-GBM", "UPENN-GBM-00022_11", "Validation"),
               "d": row("d", "UPENN-GBM_Additional", "", "", "Validation")}
    assert M.rows_from_xlsx(mapping) == {"ucsf_pdgm": ["UCSF-PDGM-0096"], "upenn_gbm": ["UPENN-GBM-00022"]}
    mapping["c"][COLS["patient"]] = "UPENN-GBM-00022_21"
    with pytest.raises(ValueError, match="baseline _11"):
        M.rows_from_xlsx(mapping)


def test_cache_groups_reads_one_id_per_group(tmp_path):
    cache = tmp_path / "upenn_gbm_mgmt"
    cache.mkdir()
    (cache / "manifest.json").write_text("{}")
    recs = [{"group": "UPENN-GBM-00022", "split": "train", "official_split": "train", "brats21_task1_cohort": "Validation"},
            {"group": "UPENN-GBM-00022", "split": "train", "official_split": "train", "brats21_task1_cohort": "Validation"},
            {"group": "UPENN-GBM-00031", "split": "holdout", "official_split": "train", "brats21_task1_cohort": None}]
    (cache / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    got = M.cache_groups("upenn_gbm_mgmt", "upenn_gbm", tmp_path)
    assert got == {"UPENN-GBM-00022": _g(2, 2, cohorts=["Validation"]), "UPENN-GBM-00031": _g(1, 0, True, [None])}
    (cache / "records.jsonl").write_text(json.dumps({"group": "UPENN-GBM", "split": "train"}) + "\n")
    with pytest.raises(ValueError, match="holds 0"):
        M.cache_groups("upenn_gbm_mgmt", "upenn_gbm", tmp_path)
    with pytest.raises(FileNotFoundError):
        M.cache_groups("upenn_gbm_idh1", "upenn_gbm", tmp_path)


@pytest.mark.parametrize("part, text, found", [
    ("ucsf_pdgm", "UCSF-PDGM-0433", ["UCSF-PDGM-0433"]),
    ("ucsf_pdgm", "_fetch/aspera/UCSF-PDGM-v5/UCSF-PDGM-0433_FU007d_nifti/UCSF-PDGM-0433_FU007d_T1c.nii.gz#axial84",
     ["UCSF-PDGM-0433", "UCSF-PDGM-0433"]),
    ("ucsf_pdgm", "/w/raw/ucsf_pdgm/_derived/slices/r1/UCSF-PDGM-0004/UCSF-PDGM-0004_FLAIR_axi0084.png",
     ["UCSF-PDGM-0004", "UCSF-PDGM-0004"]),
    ("ucsf_pdgm", "UCSF-PDGM-04330 XUCSF-PDGM-0433 UCSF-PDGM-433", []),
    ("upenn_gbm", "_fetch/aspera/UPENN-GBM/NIfTI-files/images_structural/UPENN-GBM-00022_11/UPENN-GBM-00022_11_FLAIR.nii.gz",
     ["UPENN-GBM-00022", "UPENN-GBM-00022"]),
    ("upenn_gbm", "UPENN-GBM-000220 UPENN-GBM-0022 A-UPENN-GBM-00022", []),
])
def test_patterns_find_the_patient_id_only(part, text, found):
    assert re.findall(M.PATTERNS[part], text) == found


# ---- the committed list -------------------------------------------------------------------------------------------
def test_committed_list():
    """36 UCSF-PDGM patients (both validation cohorts) and 44 UPENN-GBM patients (Task 1 validation; 29 also Task 2),
    selected from the pinned crosswalk; ids = the union of the parts; the seven entries hold them as audited."""
    parts = DOC["parts"]
    assert set(parts) == {"ucsf_pdgm", "upenn_gbm"} and DOC["ids"] == sorted(parts["ucsf_pdgm"] + parts["upenn_gbm"])
    assert len(parts["ucsf_pdgm"]) == 36 and all(re.fullmatch(r"UCSF-PDGM-\d{4}", i) for i in parts["ucsf_pdgm"])
    assert len(parts["upenn_gbm"]) == 44 and all(re.fullmatch(r"UPENN-GBM-\d{5}", i) for i in parts["upenn_gbm"])
    crosswalk = json.loads(M.CROSSWALK.read_text())
    assert M.select(crosswalk["patients"]) == parts
    assert DOC["source"]["brats2021_mapping"]["sha256"] == crosswalk["sources"]["brats2021_mapping"]["sha256"]
    assert (DOC["counts"]["upenn_gbm_task1_validation"], DOC["counts"]["upenn_gbm_task2_validation"]) == (44, 29)
    assert DOC["not_held"] == {"UCSF-PDGM_Additional": 20, "UPENN-GBM_Additional": 1}
    for eid, (groups, records) in TRAIN_SIDE.items():
        held = DOC["contained_in"][eid]
        assert (held["train_side_patients"], held["train_side_official_train_records"]) == (groups, records), eid
    assert "2026-12-01" in DOC["rule"] and "section 4" in DOC["rule"]


def test_committed_list_matches_tcias_xlsx():
    """The primary source: the same selection read from TCIA's BraTS2021_MappingToTCIA.xlsx (sha256 as the crosswalk
    records), while the file is on disk."""
    if not M.XLSX.is_file():
        pytest.skip(f"{M.XLSX} is not on this machine")
    from data_engine.adapters.custom.brats2021 import read_mapping, sha256_file
    assert sha256_file(M.XLSX) == DOC["source"]["brats2021_mapping"]["sha256"]
    assert M.rows_from_xlsx(read_mapping(M.XLSX)) == DOC["parts"]


def test_registry_wiring():
    """Each of the seven entries names the list with its part's pattern and a validation-overlap reason (so the model
    card states the exclusion); the adapters' own switches stay off, so the compact config hash is unchanged."""
    for eid, part in M.ENTRIES.items():
        te = E[eid]["training_exclude"]
        assert te["ids_file"] == M.OUT.name and te["pattern"] == M.PATTERNS[part], eid
        assert te["since"] == "2026-12-02" and "validation" in te["reason"] and "2026-12-01" in te["reason"], eid
        args = E[eid]["adapter_args"]
        assert args.get("brats_eval_cohorts" if part == "ucsf_pdgm" else "exclude_brats21_task1_cohorts") == [], eid
        assert split_phrase(E[eid]).endswith("; evaluation-overlap exclusion list applied"), eid


# ---- the compact caches (read-only) -------------------------------------------------------------------------------
@needs_caches
def test_rebuilt_list_equals_the_committed_one():
    assert M.render(M.load()) == M.OUT.read_text()


@needs_caches
def test_compact_caches_stay_valid():
    for eid in M.ENTRIES:
        manifest = json.loads((compact_root() / eid / "manifest.json").read_text())
        assert manifest["config_hash"] == compact_config_hash(E[eid]), eid


@needs_caches
def test_apply_exclusions_drops_exactly_the_listed_patients():
    """On the training records of each cache (train side, official 'train'), build_shards.apply_exclusions drops the
    listed patients' whole groups and nothing else."""
    ids = set(DOC["ids"])
    for eid, part in M.ENTRIES.items():
        pat = re.compile(M.PATTERNS[part])
        with open(compact_root() / eid / "records.jsonl") as f:
            recs = [r for r in map(json.loads, f) if r["split"] == "train" and r.get("official_split", "train") == "train"]
        stats = Counter()
        kept = B.apply_exclusions(E[eid], recs, stats)
        gone = {r["group"] for r in recs} - {r["group"] for r in kept}
        assert gone == {r["group"] for r in recs if set(pat.findall(r["group"])) & ids}, eid
        groups, records = TRAIN_SIDE[eid]
        assert (len(gone), len(recs) - len(kept)) == (groups, records), eid
        assert stats[f"training_exclude:{M.OUT.name}:groups"] == groups and stats["training_exclude:records"] == records
