"""BraTS 2021 official validation-cohort cases held by the UCSF-PDGM and UPENN-GBM entries (brats21_validation_overlap.json
beside this file): the case-id list named by the registry `training_exclude` of ucsf_pdgm_diagnosis, ucsf_pdgm_mgmt,
ucsf_pdgm_tumor_subregion, ucsf_pdgm_who_grade, upenn_gbm_idh1, upenn_gbm_mgmt and upenn_gbm_tumor_subregion (user ruling
of 2026-12-01 on the official-split audit, ruling 3).

  uv run python -m data_engine.fetch_lists.brats21_validation_overlap           # (re)writes brats21_validation_overlap.json
  uv run python -m data_engine.fetch_lists.brats21_validation_overlap --check   # rebuilds it in memory; exit 1 if it differs

Why. BraTS 2021 (registry brats2021, brats2021_mgmt) includes scans of TCIA's UCSF-PDGM and UPENN-GBM collections and made
some of them its official validation cohorts: Task 1 (segmentation) and Task 2 (MGMT). UCSF-PDGM and UPENN-GBM define no
split of their own and release their own labels for those scans, so the ucsf_pdgm_* and upenn_gbm_* entries trained on them
until the user's ruling of 2026-12-01: they are excluded by case id, as the official validation and test cases of CTPelvic1K
and RAM are excluded from the entries that hold the same scans (docs/compliance.md section 4). A listed patient is dropped as
a whole record group at shard build (data_engine.build_shards.apply_exclusions). The compact caches stay valid: neither
training_exclude nor this file is part of the compact config hash. The adapters' own switches (ucsf_pdgm_*
adapter_args.brats_eval_cohorts, upenn_gbm_* exclude_brats21_task1_cohorts) stay unchanged, because changing them changes
the compact config hash and the raw files are released.

Source. TCIA's BraTS2021_MappingToTCIA.xlsx (MAPPING_URL, sheet 'TCIA'; TCIA added it 'to prevent any data leak when both
datasets are used'): one row per BraTS2021 ID with its 'Data Collection (as on TCIA+additional)', 'PatientID on TCIA
Radiology Portal' (the bare patient number for UCSF-PDGM rows, the baseline scan UPENN-GBM-NNNNN_11 for UPENN-GBM rows),
'Segmentation (Task 1) Cohort' and 'MGMT (Task 2) Cohort'. The pinned brain-tumour crosswalk (brain_tumour_crosswalk.json,
which both adapters pin by sha256 in adapter_args.crosswalk_sha256) holds every row of it with ucsf_id / upenn_id and both
cohorts. build() selects from the crosswalk; load() also re-reads the xlsx when it is on disk (XLSX, sha256 as the crosswalk
records) and requires the same selection from it (rows_from_xlsx).
Selection: the rows of collection 'UCSF-PDGM' or 'UPENN-GBM' with 'Validation' in either cohort column. The id is the
collection's patient id (crosswalk ucsf_id 'UCSF-PDGM-NNNN', upenn_id 'UPENN-GBM-NNNNN'), the record group of both adapters.
For UCSF-PDGM the adapter links a scan to its BraTS case by the metadata's 'BraTS21 ID'; the xlsx patient number names
another patient than the scan's only for renamed follow-up scans (brain_tumour_same_patient.json documented_links), and a
selected row that is one of them, or a crosswalk row that no v5 scan carries (adapter_args.crosswalk_rows_without_scan),
stops the build. UPENN-GBM's adapter reads only the baseline _11 scan, the one the xlsx maps.
Checks against the compact caches (read-only, ids only): every record group of an entry holds exactly one id of its
pattern; in the upenn_gbm_* caches the records' own brats21_task1_cohort is 'Validation' exactly for the listed patients.

Not covered (NOT_HELD): BraTS 2021 also validated on cases of the collections 'UCSF-PDGM_Additional' and
'UPENN-GBM_Additional' ('new-not-previously-in-TCIA' in the xlsx). TCIA's mapping links none of them to a scan of the
UCSF-PDGM or UPENN-GBM collections, so no entry is known to hold them. Same-patient links were computed between the 1,251
Task 1 training cases only (the validation images were never downloaded), so another time point of such a patient in the
UCSF-PDGM or UPENN-GBM release cannot be identified.

Result (2026-12-02): 36 UCSF-PDGM patients (all 36 in both validation cohorts) and 44 UPENN-GBM patients (Task 1 validation;
29 of them are also Task 2 validation cases, and no UPENN-GBM row is Task 2 validation only).
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "brats21_validation_overlap.json"
CROSSWALK = HERE / "brain_tumour_crosswalk.json"
SAME_PATIENT = HERE / "brain_tumour_same_patient.json"
REGISTRY = HERE.parent / "registry" / "datasets"
XLSX = Path("/home/prachh/work/mmbu/raw/brats2021/_downloads/BraTS2021_MappingToTCIA.xlsx")
MAPPING_URL = "https://www.cancerimagingarchive.net/wp-content/uploads/BraTS2021_MappingToTCIA.xlsx"
COHORT = "Validation"
COLLECTIONS = {"ucsf_pdgm": "UCSF-PDGM", "upenn_gbm": "UPENN-GBM"}       # part -> xlsx 'Data Collection'
ID_KEY = {"ucsf_pdgm": "ucsf_id", "upenn_gbm": "upenn_id"}                # part -> crosswalk field
# The registry training_exclude.pattern of each part: the patient id, never a piece of a longer id (a follow-up scan
# UCSF-PDGM-0433_FU007d names its patient UCSF-PDGM-0433; the folder UPENN-GBM/ and the collection UCSF-PDGM-v5 hold none).
PATTERNS = {"ucsf_pdgm": r"(?<![A-Za-z0-9-])UCSF-PDGM-\d{4}(?!\d)",
            "upenn_gbm": r"(?<![A-Za-z0-9-])UPENN-GBM-\d{5}(?!\d)"}
ENTRIES = {"ucsf_pdgm_diagnosis": "ucsf_pdgm", "ucsf_pdgm_mgmt": "ucsf_pdgm", "ucsf_pdgm_tumor_subregion": "ucsf_pdgm",
           "ucsf_pdgm_who_grade": "ucsf_pdgm", "upenn_gbm_idh1": "upenn_gbm", "upenn_gbm_mgmt": "upenn_gbm",
           "upenn_gbm_tumor_subregion": "upenn_gbm"}
NOT_HELD = ("UCSF-PDGM_Additional", "UPENN-GBM_Additional")
RULE = ("User ruling of 2026-12-01 on the official-split audit (ruling 3): the BraTS 2021 validation-cohort cases inside "
        "ucsf_pdgm_* and upenn_gbm_* are excluded from training by case id through the registry training_exclude, as the "
        "official validation and test cases of CTPelvic1K and RAM are excluded from the entries that hold the same scans "
        "(docs/compliance.md section 4).")


def _validation(rec: dict) -> bool:
    return COHORT in (rec.get("task1_cohort") or "", rec.get("task2_cohort") or "")


def select(patients: list[dict]) -> dict[str, list[str]]:
    """{part: sorted patient ids} of the crosswalk rows of each collection with a validation cohort (either task)."""
    out = {}
    for part, coll in COLLECTIONS.items():
        ids = [r[ID_KEY[part]] for r in patients if r.get("collection") == coll and _validation(r)]
        if not all(ids) or len(set(ids)) != len(ids):
            raise ValueError(f"{coll}: a validation-cohort row has no {ID_KEY[part]} or shares one with another row")
        out[part] = sorted(ids)
    return out


def rows_from_xlsx(mapping: dict[str, dict]) -> dict[str, list[str]]:
    """The same selection from TCIA's xlsx itself (brats2021.read_mapping rows): UCSF-PDGM rows give the bare patient
    number, UPENN-GBM rows the baseline scan id UPENN-GBM-NNNNN_11."""
    from data_engine.adapters.custom.brats2021 import COLS
    out: dict[str, list[str]] = {}
    for part, coll in COLLECTIONS.items():
        ids = []
        for row in mapping.values():
            if row[COLS["collection"]] != coll or COHORT not in (row[COLS["task1"]], row[COLS["task2"]]):
                continue
            pid = str(row[COLS["patient"]]).strip()
            if part == "ucsf_pdgm":
                if not pid.isdigit():
                    raise ValueError(f"xlsx {row['brats21_id']}: UCSF-PDGM patient number {pid!r}")
                ids.append(f"UCSF-PDGM-{int(pid):04d}")
            else:
                m = re.fullmatch(r"(UPENN-GBM-\d{5})_11", pid)
                if not m:
                    raise ValueError(f"xlsx {row['brats21_id']}: UPENN-GBM scan id {pid!r} is not a baseline _11 scan")
                ids.append(m.group(1))
        out[part] = sorted(ids)
    return out


def cache_groups(entry_id: str, part: str, root: Path | None = None) -> dict[str, dict]:
    """{patient id: {'records', 'train_records', 'holdout', 'cohorts'}} of an entry's compact cache (read-only): the one
    PATTERNS[part] id of each record group, its record counts, whether the group is on the holdout side, and the records'
    brats21_task1_cohort values (upenn_gbm_* records carry one)."""
    from data_engine.adapters.core import compact_root
    from data_engine.guard import assert_not_quarantined
    cache = (root or compact_root()) / entry_id
    for p in (cache / "manifest.json", cache / "records.jsonl"):
        assert_not_quarantined(p)
        if not p.is_file():
            raise FileNotFoundError(f"{entry_id}: no complete compact cache ({p} is missing)")
    pat, out = re.compile(PATTERNS[part]), {}
    with open(cache / "records.jsonl") as f:
        for line in f:
            r = json.loads(line)
            found = set(pat.findall(r["group"]))
            if len(found) != 1:
                raise ValueError(f"{entry_id}: record group {r['group']!r} holds {len(found)} {part} ids")
            g = out.setdefault(found.pop(), {"records": 0, "train_records": 0, "holdout": False, "cohorts": set()})
            g["records"] += 1
            g["train_records"] += r["split"] == "train" and r.get("official_split", "train") == "train"
            g["holdout"] |= r["split"] != "train"
            if "brats21_task1_cohort" in r:
                g["cohorts"].add(r["brats21_task1_cohort"])
    return out


def build(crosswalk: dict, documented: list[dict], without_scan: set[str], caches: dict[str, dict[str, dict]],
          xlsx: dict[str, list[str]] | None = None) -> dict:
    """The JSON document from the crosswalk, the documented follow-up links, the crosswalk rows without a scan
    (ucsf_pdgm_* adapter_args.crosswalk_rows_without_scan), each ENTRIES cache (cache_groups) and, when given, the
    selection re-read from the xlsx (rows_from_xlsx); raises ValueError when the inputs disagree."""
    patients = crosswalk["patients"]
    parts = select(patients)
    by_id = {r["brats21_id"]: r for r in patients}
    chosen = {r["brats21_id"] for r in patients if r.get("collection") in COLLECTIONS.values() and _validation(r)}
    problems = []
    renamed = sorted(chosen & {b for link in documented for b in link.get("scans", {})})
    if renamed:
        problems.append(f"validation-cohort cases that are renamed follow-up scans (map them by the metadata): {renamed}")
    if chosen & without_scan:
        problems.append(f"validation-cohort cases that no UCSF-PDGM v5 scan carries: {sorted(chosen & without_scan)}")
    if xlsx is not None and xlsx != parts:
        problems.append("the xlsx selection differs from the crosswalk selection")
    for eid, part in ENTRIES.items():
        groups = caches.get(eid)
        if groups is None:
            problems.append(f"{eid}: no cache groups")
            continue
        if part == "upenn_gbm":
            listed, val = set(parts[part]), {g for g, v in groups.items() if COHORT in v["cohorts"]}
            mixed = sorted(g for g, v in groups.items() if len(v["cohorts"]) > 1)
            if mixed or val != listed & set(groups):
                problems.append(f"{eid}: records' brats21_task1_cohort 'Validation' groups differ from the list "
                                f"(only in the cache {sorted(val - listed)}, only listed {sorted((listed & set(groups)) - val)}, "
                                f"mixed {mixed})")
    if problems:
        raise ValueError("; ".join(problems))
    cohorts = {coll: dict(sorted(Counter(f"{r.get('task1_cohort') or '-'} | {r.get('task2_cohort') or '-'}"
                                         for r in patients if r.get("collection") == coll).items()))
               for coll in (*COLLECTIONS.values(), *NOT_HELD)}
    contained = {}
    for eid, part in ENTRIES.items():
        held = [caches[eid][g] for g in parts[part] if g in caches[eid]]
        contained[eid] = {"patients": len(held), "train_side_patients": sum(not v["holdout"] for v in held),
                          "holdout_patients": sum(v["holdout"] for v in held),
                          "records": sum(v["records"] for v in held),
                          "train_side_official_train_records": sum(v["train_records"] for v in held)}
    up = [by_id[b] for b in sorted(chosen) if by_id[b]["collection"] == COLLECTIONS["upenn_gbm"]]
    return {
        "description": "BraTS 2021 official validation-cohort cases (Task 1 segmentation or Task 2 MGMT 'Validation' in "
                       "TCIA's BraTS2021_MappingToTCIA.xlsx) of the UCSF-PDGM and UPENN-GBM collections, as patient ids. "
                       "The registry training_exclude of each entry in 'contained_in' drops their record groups (whole "
                       "patients) at shard build (data_engine.build_shards.apply_exclusions). Built by "
                       "data_engine/fetch_lists/brats21_validation_overlap.py.",
        "rule": RULE,
        "source": {"brats2021_mapping": {"url": MAPPING_URL, "sheet": "TCIA",
                                         "sha256": crosswalk["sources"]["brats2021_mapping"]["sha256"]},
                   "crosswalk": {"file": CROSSWALK.name, "sha256": crosswalk["sha256"]},
                   "selection": "rows of collection 'UCSF-PDGM' or 'UPENN-GBM' with 'Validation' in 'Segmentation (Task 1) "
                                "Cohort' or 'MGMT (Task 2) Cohort'; id = the patient id (UCSF-PDGM-NNNN from the bare "
                                "patient number, UPENN-GBM-NNNNN from the baseline scan id UPENN-GBM-NNNNN_11)"},
        "patterns": dict(PATTERNS),
        "counts": {"crosswalk_rows_by_cohort (task 1 | task 2)": cohorts,
                   "ucsf_pdgm": len(parts["ucsf_pdgm"]), "upenn_gbm": len(parts["upenn_gbm"]),
                   "upenn_gbm_task1_validation": sum(r["task1_cohort"] == COHORT for r in up),
                   "upenn_gbm_task2_validation": sum(r["task2_cohort"] == COHORT for r in up)},
        "contained_in": contained,
        "not_held": {coll: sum(_validation(r) for r in patients if r.get("collection") == coll) for coll in NOT_HELD},
        "notes": "not_held: validation-cohort cases of the collections UCSF-PDGM_Additional and UPENN-GBM_Additional "
                 "('new-not-previously-in-TCIA' in the xlsx). TCIA's mapping links none of them to a scan of the "
                 "UCSF-PDGM or UPENN-GBM collections, so no entry is known to hold them. Same-patient links were computed "
                 "between the 1,251 Task 1 training cases only (the validation images were never downloaded), so another "
                 "time point of such a patient in the UCSF-PDGM or UPENN-GBM release cannot be identified.",
        "parts": parts,
        "ids": sorted({i for ids in parts.values() for i in ids}),
    }


def load(root: Path | None = None, xlsx: Path | None = XLSX) -> dict:
    """build() on the repository's crosswalk, same-patient file and ucsf_pdgm registry entry, the compact caches under root
    (default compact_root) and, when the file is on disk, TCIA's xlsx (its sha256 must be the crosswalk's)."""
    import hashlib

    import yaml
    from data_engine.guard import assert_not_quarantined
    raw = CROSSWALK.read_bytes()
    crosswalk = {**json.loads(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    for eid in ENTRIES:
        pinned = (yaml.safe_load((REGISTRY / f"{eid}.yaml").read_text())["adapter_args"] or {}).get("crosswalk_sha256")
        if pinned != crosswalk["sha256"]:
            raise ValueError(f"{eid}: adapter_args.crosswalk_sha256 {pinned} is not the sha256 of {CROSSWALK.name}")
    documented = json.loads(SAME_PATIENT.read_text()).get("documented_links") or []
    ucsf = yaml.safe_load((REGISTRY / "ucsf_pdgm_tumor_subregion.yaml").read_text())["adapter_args"]
    without_scan = set(ucsf.get("crosswalk_rows_without_scan") or {})
    selection = None
    if xlsx is not None and xlsx.is_file():
        from data_engine.adapters.custom.brats2021 import read_mapping, sha256_file
        assert_not_quarantined(xlsx)
        want = crosswalk["sources"]["brats2021_mapping"]["sha256"]
        if sha256_file(xlsx) != want:
            raise ValueError(f"{xlsx}: sha256 differs from the crosswalk's source ({want[:12]}...)")
        selection = rows_from_xlsx(read_mapping(xlsx))
    caches = {eid: cache_groups(eid, part, root) for eid, part in ENTRIES.items()}
    return build(crosswalk, documented, without_scan, caches, selection)


def render(doc: dict) -> str:
    return json.dumps(doc, indent=1) + "\n"


def main(argv: list[str]) -> int:
    if set(argv) - {"--check"}:
        print(__doc__.split("\n\n")[1], file=sys.stderr)
        return 2
    doc = load()
    text = render(doc)
    if "--check" in argv:
        equal = OUT.exists() and OUT.read_text() == text
        print(json.dumps({"file": OUT.name, "ids": len(doc["ids"]), "xlsx_read": XLSX.is_file(), "equal": equal}))
        return 0 if equal else 1
    OUT.write_text(text)
    print(json.dumps({"wrote": OUT.name, "ids": len(doc["ids"]), "xlsx_read": XLSX.is_file(),
                      "contained_in": doc["contained_in"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
