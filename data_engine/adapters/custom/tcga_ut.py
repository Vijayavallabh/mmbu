"""TCGA-UT adapter (registry entry tcga_ut, download_group tcga_ut): 256 x 256 px H&E patches from tumour regions of TCGA
diagnostic slides, labelled with the slide's TCGA study (32 classes, one per Zenodo zip), at six resolutions.

Layout (verified 2026-10-19) under <raw> = /home/prachh/work/mmbu/raw/tcga_ut: the 32 Zenodo zips extracted with
fetch_config tcga_ut.extract.exclude (no patch of an excluded patient was written to disk), one top-level folder per class:
  <class>/<level>/<slide barcode>/<region>_<n>_<source px>.jpg     e.g. Cholangiocarcinoma/0/TCGA-W5-AA2I-01Z-00-DX1/0_3_502.jpg
  level 0-5 = 0.5-1.0 um/px (level_mpp); region 0, 1, 2, ...; n 0-9 (ten random-angle crops per region and level); source px
  = side of the crop in scanner pixels before the resize to 256. Other level folders (the empty '40.000000/' of
  Breast_invasive_carcinoma, Head_and_Neck_squamous_cell_carcinoma and Pancreatic_adenocarcinoma) are counted and ignored.
  _downloads/train_val_test_split.csv  authors' benchmark split (Hugging Face dakomura/tcga-ut at f4efeeb): columns path,
  case, patient, split_internal, facility, split_external; 271,710 level-0 rows, 7,175 patients, one split_internal and one
  split_external value per patient. Its 'case' merges COAD and READ (Colon_Rectum_adenocarcinoma); labels here come from
  the Zenodo folders, which keep the two classes apart.

Splits and guard, per patient (participant barcode = the slide folder's first 12 characters), decided from the table and
the folder names before any patch is opened (patient_split; coordinator decision 2026-10-24: a patient trains only when
it is 'train' in BOTH protocols): test when split_internal or split_external is 'test' (never read; the extraction already
left them out); train when split_internal and split_external are both 'train'; val when either is 'valid' (official
validation of the internal or the external protocol: cached for evaluation, dropped by build_shards, never trained); a
patient missing from the table, or with an unrecognized value, is skipped ('unknown'). Usable patients are counted per
(split_internal, split_external) pair (stat patients_split:<internal>/<external>). A patient on the shared TCGA
test-patient list (tcga_common.excluded_patients: TCGA-UT internal and external test, BCSS test sites, NuCLS fold_1_test
and fold_999_test, MoNuSAC 2020 test slides with TCGA-UT patches; user condition 2026-10-19) is skipped, whatever its
split here; so is a patient on the BCSS concordance list (adapter_args.concordance_patients, tcga_lists.pinned_patients:
fetch_lists/bcss_concordance_patients.json, the 23 BCSS concordance-model test patients of sites A1, A7, AR, BH, C8 that
are not on the shared list; test-like, coordinator decision 2026-10-24; stats skip:bcss_concordance_patient per slide
folder and level, patients_skipped:bcss_concordance:<split> per patient). Sample codes (barcode characters 14-15): 10-19
(normal tissue) are skipped;
06/07 (metastases) are skipped in classes whose metadata body_part is set (their site differs from the class's primary
site; SKCM, PCPG, SARC and DLBC have body_part null and keep them). Group = patient; train/holdout = core's hash under
holdout_namespace 'tcga' (shared with bcss and nucls). Patches are not opened by the adapter (size None).
"""
from __future__ import annotations

import csv
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.tcga_common import excluded_patients, holdout
from data_engine.adapters.custom.tcga_lists import pinned_patients
from data_engine.guard import assert_not_quarantined

SLIDE = re.compile(r"^(?P<patient>TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})-(?P<sample>\d{2})[A-Z]-\d{2}-DX[0-9A-Z]+$")
PATCH = re.compile(r"^\d+_\d_\d+\.jpg$")
MERGED = {"Colon_Rectum_adenocarcinoma": {"Colon_adenocarcinoma", "Rectum_adenocarcinoma"}}


def read_split_table(path: Path) -> dict[str, tuple[str, str, str]]:
    """{patient: (split_internal, split_external, case)}; a patient with several values raises."""
    out: dict[str, tuple[str, str, str]] = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            v = (r["split_internal"].strip(), r["split_external"].strip(), r["case"].strip())
            if out.setdefault(r["patient"].strip(), v) != v:
                raise AdapterError(f"patient {r['patient']} has several split rows: {out[r['patient'].strip()]} vs {v}")
    return out


def patient_split(split_internal: str | None, split_external: str | None) -> str:
    """Official split of a patient from both benchmark protocols: 'test' if either test set holds it; 'train' only if
    split_internal and split_external are both 'train'; 'val' if it is 'valid' in either protocol (and test in neither);
    'unknown' when a value is missing or unrecognized."""
    pair = (split_internal, split_external)
    if "test" in pair:
        return "test"
    if not set(pair) <= {"train", "valid"}:
        return "unknown"
    return "train" if pair == ("train", "train") else "val"


def parse_slide(name: str) -> tuple[str, int] | None:
    """'TCGA-OR-A5J1-01Z-00-DX1' -> ('TCGA-OR-A5J1', 1); None if it is not a diagnostic-slide barcode."""
    m = SLIDE.match(name)
    return (m.group("patient"), int(m.group("sample"))) if m else None


def sample_skip(sample: int, body_part) -> str | None:
    """Why a slide's sample code excludes it, or None: normal tissue (10-19), or a metastasis (06/07) in a class whose
    body_part is set (null where the site varies)."""
    if sample >= 10:
        return "normal_sample"
    if sample in (6, 7) and body_part is not None:
        return "metastasis_in_site_class"
    return None


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    overrides = (ctx.entry.get("metadata") or {}).get("per_class_overrides") or {}
    missing_bp = sorted(n for n in natives if "body_part" not in (overrides.get(n) or {}))
    if missing_bp:
        raise AdapterError(f"per_class_overrides lacks body_part for {missing_bp}")
    levels = {str(k): float(v) for k, v in (a.get("level_mpp") or {}).items()}
    use_levels = {str(v) for v in a.get("use_levels") or []}
    if not use_levels or not use_levels <= set(levels):
        raise AdapterError("use_levels must be a non-empty subset of level_mpp")
    table = read_split_table(ctx.raw / a["split_table"])
    excluded = excluded_patients(a)
    concordance = pinned_patients(a, "concordance_patients")
    sides: dict[str, str] = {}
    seen_case = defaultdict(set)
    skipped_concordance = defaultdict(set)
    for cls_dir in sorted(p for p in ctx.raw.iterdir() if p.is_dir() and not p.name.startswith("_")):
        cls = cls_dir.name
        if cls not in natives:
            raise AdapterError(f"class folder {cls!r} is not a registry native")
        body_part = overrides[cls]["body_part"]
        for level_dir in sorted(p for p in cls_dir.iterdir() if p.is_dir()):
            level = level_dir.name
            if level not in use_levels:
                ctx.stats[f"skip:level_folder:{level}"] += 1
                continue
            for slide_dir in sorted(p for p in level_dir.iterdir() if p.is_dir()):
                parsed = parse_slide(slide_dir.name)
                if parsed is None:
                    ctx.stats["skip:unparsed_slide_folder"] += 1
                    continue
                patient, sample = parsed
                si, se, case = table.get(patient, (None, None, None))
                split = patient_split(si, se)
                if not ctx.usable(split):              # official test (either set) or not in the table: never opened
                    continue
                if patient in excluded:
                    ctx.stats["skip:tcga_test_patient"] += 1
                    continue
                if patient in concordance:             # BCSS concordance-model test patient (test-like): never opened
                    ctx.stats["skip:bcss_concordance_patient"] += 1
                    skipped_concordance[split].add(patient)
                    continue
                why = sample_skip(sample, body_part)
                if why:
                    ctx.stats[f"skip:{why}:{cls}"] += 1
                    continue
                if case != cls and cls not in MERGED.get(case, ()):
                    ctx.stats["table_case_differs_from_folder"] += 1
                seen_case[cls].add(patient)
                side = sides.get(patient)
                if side is None:
                    side = sides[patient] = holdout(ctx, patient)
                    ctx.stats[f"patients_split:{si}/{se}"] += 1      # once per usable patient
                for name in sorted(os.listdir(slide_dir)):
                    if not PATCH.match(name):
                        ctx.stats["skip:unexpected_file"] += 1
                        continue
                    rel = f"{cls}/{level}/{slide_dir.name}/{name}"
                    rec = ctx.record(slide_dir / name, rel, split, labels=[cls])
                    if rec["group"] != patient:
                        raise AdapterError(f"group_from gave {rec['group']!r} for {rel!r}, expected {patient!r}")
                    rec["split"] = side
                    rec["mpp"] = levels[level]
                    ctx.stats[f"level:{level}"] += 1
                    yield rec
    for cls, pats in seen_case.items():
        ctx.stats[f"patients:{cls}"] = len(pats)
    for split, pats in skipped_concordance.items():
        ctx.stats[f"patients_skipped:bcss_concordance:{split}"] = len(pats)
