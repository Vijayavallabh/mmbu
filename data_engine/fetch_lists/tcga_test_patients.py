"""Build the shared TCGA test-patient exclusion list of the bcss, nucls and tcga_ut entries (tcga_test_patients.json).

  uv run python -m data_engine.fetch_lists.tcga_test_patients            # writes tcga_test_patients.json beside it
  uv run python -m data_engine.fetch_lists.tcga_test_patients --globs    # also prints the fetch_config.yaml globs

User condition on the three ledger rows (approved 2026-10-19, docs/registry_batch_2026-10-19.md 'Cross-dataset condition
(TCGA)'): BCSS, NuCLS and TCGA-UT share TCGA patients (NuCLS fields of view are tiles of BCSS ROIs; TCGA-UT patches cover
110 of the 151 BCSS patients) and whole-image hashing cannot catch overlapping crops, so all three adapters exclude, at
patient level, every TCGA patient (12-character participant barcode TCGA-XX-XXXX) in an official test split of any of them:
  - BCSS: the ROIs of the official test sites OL, LL, E2, EW, GM, S3 (raw/bcss/_downloads/roiBounds.csv, one ROI per
    patient; bcss.yaml split.official.test);
  - NuCLS: train_test_splits/fold_1_test.csv (the fold the registry uses as the official split) and fold_999_test.csv
    (an undocumented two-slide fold whose type column says 'test'; excluded as well, at the cost of one patient);
  - TCGA-UT: the union of split_internal == 'test' and split_external == 'test' in train_val_test_split.csv.
That union is 'patients'. 'extra_patients' holds patients excluded by default although no ruling names them: the official
MoNuSAC 2020 test slides that also have TCGA-UT patches (19 barcodes, listed per organ in monusac2020_*.yaml
license.needs_human item 6 from the test-zip listing; tcga_ut.yaml adapter_args.cross_dataset_exclusion (c) proposes
skipping them). None of them is a BCSS or NuCLS patient. Relax only on a user ruling (then re-run this builder without
them, update the adapters' test_patients_sha256 and rebuild the compact caches).

'universe' records every patient of each entry's release (the BCSS ROIs, the NuCLS fold-1 slides, the TCGA-UT split
table), so tests can check the fetch_config globs against the list without the raw files. The adapters skip
patients ∪ extra_patients from file and folder names before any image is read, and verify the file's sha256 against
adapter_args.test_patients_sha256 (a changed list changes the compact config hash).

BCSS only (coordinator decision 2026-10-24): the concordance-model test sites A1, A7, AR, BH, C8 (bcss.yaml
split.official.concordance_model_test; adapter_args.concordance_test_sites) are excluded from BCSS as well. They are not
on the shared list (which, and whose sha256, is unchanged); globs() adds them to the bcss gdrive globs only. A second
coordinator decision of 2026-10-24 extends the exclusion to nucls and tcga_ut at patient level: their 23 BCSS patients that
are not on the shared list are in bcss_concordance_patients.json, which those two entries pin by sha256
(adapter_args.concordance_patients; data_engine.adapters.custom.tcga_lists). globs() does not cover them for nucls and
tcga_ut (their files were extracted before the decision; the adapters skip them unread).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

OUT = Path(__file__).with_name("tcga_test_patients.json")
RAW = Path("/home/prachh/work/mmbu/raw")
BARCODE = re.compile(r"^TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}$")
BCSS_TEST_SITES = ("OL", "LL", "E2", "EW", "GM", "S3")
BCSS_CONCORDANCE_TEST_SITES = ("A1", "A7", "AR", "BH", "C8")     # bcss globs only (not on the shared list)
NUCLS_TEST_FILES = ("fold_1_test.csv", "fold_999_test.csv")
# monusac2020_{breast,kidney,lung,prostate}.yaml license.needs_human item 6 ('here N of the M <organ> test slides: ...'):
# the official MoNuSAC 2020 test slides that also have TCGA-UT patches (19 of 25).
MONUSAC_TEST_WITH_TCGA_UT = {
    "monusac2020_breast": ["TCGA-A2-A0ES", "TCGA-D8-A3Z6"],
    "monusac2020_kidney": ["TCGA-2Z-A9JN", "TCGA-DW-7838", "TCGA-DW-7963", "TCGA-F9-A8NY", "TCGA-IZ-A6M9"],
    "monusac2020_lung": ["TCGA-49-6743", "TCGA-50-6591", "TCGA-55-7570", "TCGA-55-7573", "TCGA-73-4662", "TCGA-78-7152",
                         "TCGA-MP-A4T7"],
    "monusac2020_prostate": ["TCGA-G9-6367", "TCGA-VP-A87E", "TCGA-VP-A87H", "TCGA-X4-A8KS", "TCGA-YL-A9WL"],
}


def patient(barcode: str) -> str:
    """First 12 characters of a TCGA slide / sample barcode ('TCGA-A1-A0SK-DX1' -> 'TCGA-A1-A0SK'), validated."""
    p = barcode.strip()[:12]
    if not BARCODE.match(p):
        raise ValueError(f"not a TCGA barcode: {barcode!r}")
    return p


def tss(p: str) -> str:
    """Tissue source site: 'TCGA-A1-A0SK' -> 'A1'."""
    return p.split("-")[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---- per-source readers (pure functions of the file contents) -------------------------------------------------------
def bcss_patients(rows: list[dict]) -> tuple[list[str], list[str]]:
    """roiBounds.csv rows (first column = slide prefix 'TCGA-XX-XXXX-DX1') -> (all patients, test-site patients)."""
    allp = sorted({patient(r[""]) for r in rows})
    return allp, sorted(p for p in allp if tss(p) in BCSS_TEST_SITES)


def nucls_patients(folds: dict[str, list[dict]]) -> tuple[list[str], dict[str, list[str]]]:
    """{fold file name: rows with 'slide_name' and 'type'} -> (fold-1 universe, {test file: patients})."""
    universe = sorted({patient(r["slide_name"]) for f in ("fold_1_train.csv", "fold_1_test.csv") for r in folds[f]})
    tests = {}
    for f in NUCLS_TEST_FILES:
        types = {r["type"] for r in folds[f]}
        if types != {"test"}:
            raise ValueError(f"{f}: type column {sorted(types)}, expected only 'test'")
        tests[f] = sorted({patient(r["slide_name"]) for r in folds[f]})
    return universe, tests


def tcga_ut_patients(rows) -> tuple[list[str], list[str], list[str]]:
    """train_val_test_split.csv rows -> (all patients, internal-test patients, external-test patients). Every patient
    must carry one split_internal and one split_external value, and the 'patient' column must match the path."""
    si, se = defaultdict(set), defaultdict(set)
    for r in rows:
        p = patient(r["patient"])
        m = re.search(r"/(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})-", r["path"])
        if not m or m.group(1) != p:
            raise ValueError(f"patient column {p!r} does not match path {r['path']!r}")
        si[p].add(r["split_internal"])
        se[p].add(r["split_external"])
    bad = [p for p in si if len(si[p]) != 1 or len(se[p]) != 1]
    if bad:
        raise ValueError(f"{len(bad)} patients with several split values, e.g. {bad[:3]}")
    allp = sorted(si)
    return allp, sorted(p for p in allp if "test" in si[p]), sorted(p for p in allp if "test" in se[p])


# ---- fetch_config globs ---------------------------------------------------------------------------------------------
def site_or_patient_globs(excluded: set[str], universe: list[str], fmt_site: str, fmt_patient: str,
                          sites: tuple[str, ...] = ()) -> list[str]:
    """Globs that match exactly the excluded patients of `universe` (plus, for whole sites, patients outside the
    universe): one site glob for each site in `sites` and for each site whose universe patients are ALL excluded, one
    patient glob for every other excluded universe patient."""
    by_site = defaultdict(list)
    for p in universe:
        by_site[tss(p)].append(p)
    whole = sorted(set(sites) | {s for s, ps in by_site.items() if all(p in excluded for p in ps)})
    if any(p not in excluded for s in sites for p in by_site.get(s, [])):
        raise ValueError("a forced site glob would exclude a patient that is not on the list")
    out = [fmt_site.format(site=s) for s in whole]
    out += [fmt_patient.format(patient=p) for p in sorted(excluded & set(universe)) if tss(p) not in whole]
    return out


def bcss_excluded(data: dict) -> set[str]:
    """Patients whose BCSS ROI is never requested: the shared list plus the BCSS patients of the concordance-model test
    sites (BCSS only; not on the shared list)."""
    ex = set(data["patients"]) | set(data["extra_patients"])
    return ex | {p for p in data["universe"]["bcss"] if tss(p) in BCSS_CONCORDANCE_TEST_SITES}


def globs(data: dict) -> dict[str, list[str]]:
    """fetch_config.yaml exclusion globs per download group (bcss: gdrive file names; nucls / tcga_ut: archive members)."""
    ex = set(data["patients"]) | set(data["extra_patients"])
    u = data["universe"]
    return {
        "bcss": site_or_patient_globs(bcss_excluded(data), u["bcss"], "TCGA-{site}-*", "{patient}-*",
                                      BCSS_TEST_SITES + BCSS_CONCORDANCE_TEST_SITES),
        "nucls": site_or_patient_globs(ex, u["nucls"], "*TCGA-{site}-*", "*{patient}-*", BCSS_TEST_SITES),
        "tcga_ut": site_or_patient_globs(ex, u["tcga_ut"], "*/TCGA-{site}-*", "*/{patient}-*"),
    }


def build(raw: Path = RAW) -> dict:
    roi = raw / "bcss" / "_downloads" / "roiBounds.csv"
    split_dir = raw / "nucls" / "train_test_splits"
    table = raw / "tcga_ut" / "_downloads" / "train_val_test_split.csv"
    with open(roi, newline="") as f:
        b_all, b_test = bcss_patients(list(csv.DictReader(f)))
    folds = {}
    for name in ("fold_1_train.csv", "fold_1_test.csv") + NUCLS_TEST_FILES:
        with open(split_dir / name, newline="") as f:
            folds[name] = list(csv.DictReader(f))
    n_all, n_tests = nucls_patients(folds)
    with open(table, newline="") as f:
        t_all, t_int, t_ext = tcga_ut_patients(csv.DictReader(f))
    sources = {
        "bcss_test_sites": {"entry": "bcss", "rule": f"ROIs of the official test sites {', '.join(BCSS_TEST_SITES)}",
                            "file": "bcss/_downloads/roiBounds.csv", "sha256": sha256(roi), "patients": b_test},
        **{f"nucls_{name[:-4]}": {"entry": "nucls", "rule": f"slides of train_test_splits/{name}",
                                  "file": f"nucls/train_test_splits/{name}", "sha256": sha256(split_dir / name),
                                  "patients": n_tests[name]} for name in NUCLS_TEST_FILES},
        "tcga_ut_internal_test": {"entry": "tcga_ut", "rule": "split_internal == 'test'",
                                  "file": "tcga_ut/_downloads/train_val_test_split.csv", "sha256": sha256(table),
                                  "patients": t_int},
        "tcga_ut_external_test": {"entry": "tcga_ut", "rule": "split_external == 'test'",
                                  "file": "tcga_ut/_downloads/train_val_test_split.csv", "sha256": sha256(table),
                                  "patients": t_ext},
    }
    patients = sorted(set().union(*(s["patients"] for s in sources.values())))
    extra = sorted({p for ps in MONUSAC_TEST_WITH_TCGA_UT.values() for p in ps} - set(patients))
    data = {
        "description": "TCGA participant barcodes excluded from training by the bcss, nucls and tcga_ut adapters "
                       "(see data_engine/fetch_lists/tcga_test_patients.py)",
        "rule": "user condition 2026-10-19 (docs/registry_batch_2026-10-19.md): exclude at patient level every TCGA "
                "patient in an official test split of BCSS, NuCLS or TCGA-UT",
        "sources": sources,
        "extra_sources": {"monusac2020_test_with_tcga_ut": {
            "rule": "official MoNuSAC 2020 test slides that also have TCGA-UT patches; default exclusion pending a "
                    "user ruling (monusac2020_* license.needs_human item 6; tcga_ut adapter_args.cross_dataset_exclusion)",
            "by_entry": MONUSAC_TEST_WITH_TCGA_UT}},
        "patients": patients,
        "extra_patients": extra,
        "universe": {"bcss": b_all, "nucls": n_all, "tcga_ut": t_all},
    }
    data["counts"] = {"patients": len(patients), "extra_patients": len(extra),
                      **{k: len(v["patients"]) for k, v in sources.items()},
                      **{f"excluded_{k}": len((set(patients) | set(extra)) & set(v)) for k, v in data["universe"].items()},
                      **{f"universe_{k}": len(v) for k, v in data["universe"].items()}}
    return data


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--globs", action="store_true", help="print the fetch_config.yaml exclusion globs per group")
    a = ap.parse_args(argv)
    data = build()
    OUT.write_text(json.dumps(data, indent=1) + "\n")
    print(json.dumps(data["counts"]), "sha256", sha256(OUT))
    if a.globs:
        for group, gl in globs(data).items():
            print(group, len(gl), json.dumps(gl))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
