"""CTPelvic1K official validation and test cases that other training entries train on (ctpelvic1k_eval_overlap.json beside
this file): the case-id list named by the registry `training_exclude` of msd_task10_colon, kits23_segmentation and
kits23_histology and btcv_cervix_organs (docs/compliance.md section 4, amended 2026-11-29 with the user's approval).

  uv run python -m data_engine.fetch_lists.ctpelvic1k_eval_overlap           # (re)writes ctpelvic1k_eval_overlap.json
  uv run python -m data_engine.fetch_lists.ctpelvic1k_eval_overlap --check   # rebuilds it in memory; exit 1 if it differs

Why. CTPelvic1K (registry ctpelvic1k_pelvic_bones) re-annotates pelvic bones on scans of other public datasets, and its
official split (splits_final.pkl fold 0; per sub-dataset 3/5 training, 1/5 validation, 1/5 test) puts some of those scans
into validation and test. Sub-dataset 3 (MSD_T10) holds MSD Task10 scans, and msd_task10_colon trains on the MSD imagesTr
cases. Sub-dataset 4 (KITS19) holds KiTS19 scans, and kits23_segmentation / kits23_histology train on every KiTS23 training
case, which includes the KiTS19 test range case_00210-00299. A listed case is dropped as a whole record group at shard build
(data_engine.build_shards.apply_exclusions). The compact caches stay valid: training_exclude is not part of the compact
config hash. Sub-dataset 5 (CERVIX) holds BTCV-Cervix scans, and btcv_cervix_organs trains on the 30 BTCV training
subjects: its part is the CERVIX validation and test ids (CERVIX_VAL_TEST, read from the split file) that its cache holds.

Source. The split file (SPLIT_FILE; sha256 prefix as registered in ctpelvic1k_pelvic_bones.yaml) is not reachable through a
registered route. That entry's download allowlist is zenodo.org (its refs are four Zenodo archives), while the file is in the
GitHub repository, so the ledger gate (registry.ledger.assert_download_allowed) refuses github.com and
raw.githubusercontent.com for it. The lists are therefore derived from what the repository already holds. All of it was
written from the split file at registration (2026-11-27) and checked against it twice at the member review (2026-11-28):
  - fetch_config ctpelvic1k.extract.exclude: one '*<id>*' glob per sub-dataset 3, 4 and 6 case that is never written, i.e.
    the validation and test cases plus the CTPelvic1K training cases that are official test images of their source;
  - registry ctpelvic1k_pelvic_bones adapter_args: train_cases (the cases written) and excluded_training_cases (the training
    cases among the globs: 32 MSD imagesTs cases, counted, and 5 KiTS19 test-range cases, listed);
  - the compact caches of msd_task10_colon (its 126 imagesTr cases; MSD imagesTs is official test and never read) and of
    kits23_segmentation / kits23_histology (read-only, case ids only).
The msd_task10_colon part is the colon globs that this cache holds. The 32 training globs are imagesTs cases, which the
cache never holds, so exactly the validation and test cases in imagesTr remain. The kits23 part is the case globs minus the
5 listed training cases (= the 9 validation and 9 test cases), each kept when a kits23 cache holds it. The paper's
validation and test counts (VAL_TEST) check the inputs; any inconsistency raises.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
OUT = HERE / "ctpelvic1k_eval_overlap.json"
CTP_YAML = HERE.parent / "registry" / "datasets" / "ctpelvic1k_pelvic_bones.yaml"
FETCH_GROUP = "ctpelvic1k"
SPLIT_FILE = {"name": "splits_final.pkl", "repository": "https://github.com/MIRACLE-Center/CTPelvic1K",
              "commit": "ebd422e00d4ca64c6a7e1d3e92a50b75d5e87af7", "sha256": "c34453c2..."}
ID_GLOB = re.compile(r"\*(CLINIC_\d{4}|colon_\d{3}|case_\d{5})\*")     # the fixed-width case ids of sub-datasets 6, 3, 4
# The registry training_exclude.pattern of each part. Each one finds only ids of its own form and never a piece of a
# longer id; btcv_cervix is the 7-digit BTCV-Cervix subject number.
PATTERNS = {"msd_task10_colon": r"(?<![A-Za-z0-9])colon_\d{3}(?!\d)",
            "kits23": r"(?<![A-Za-z0-9])case_\d{5}(?!\d)",
            "btcv_cervix": r"(?<![0-9])[0-9]{7}(?![0-9])"}
ENTRIES = {"msd_task10_colon": "msd_task10_colon", "kits23_segmentation": "kits23", "kits23_histology": "kits23",
           "btcv_cervix_organs": "btcv_cervix"}
# CTPelvic1K paper Table 1 'Val' + 'Ts' per sub-dataset (ctpelvic1k_pelvic_bones.yaml split.official)
VAL_TEST = {"CLINIC": 21 + 21, "colon": 31 + 31, "case": 9 + 9}
KITS19_TRAINING_LAST = 209           # KiTS19's official training range: case_00000-00209
# Sub-dataset 5 (CERVIX = BTCV-Cervix): the fold-0 validation (8) and test (9) ids, read on 2026-11-29 by the coordinator
# from a local copy of the split file (sha256 c34453c228a8e8f75885c584ab42c9153e5d3d4ab4a542218f61388a08e24d51, the file
# the registration read on 2026-11-27) by walking pickle opcodes (nothing unpickled). The names are
# 'train_dataset5_<7-digit BTCV subject number>_Image'. 6 of the 17 are BTCV testing subjects, which no entry holds; an
# independent verifier derived the same 11 that btcv_cervix_organs trains on.
CERVIX_VAL_TEST = ["0763890", "1411226", "1614236", "1689606", "2101064", "2477092", "2609008", "2717726", "3388252",
                   "3431484", "3463338", "4746810", "5458334", "5502532", "5664630", "8745574", "9570942"]
CERVIX_COUNTS = (8, 9)
PENDING: dict[str, str] = {}             # nothing pending since 2026-11-29 (the CERVIX part is CERVIX_VAL_TEST)
# Sub-datasets whose validation / test scans no other training entry holds (registry-v1 and the open branches checked
# 2026-11-29: no entry but ctpelvic1k_pelvic_bones, and btcv_cervix_organs for the cervix part only, names the challenge
# or the collection), so they need no part.
OTHER = {"1 ABDOMEN": "BTCV abdomen (MICCAI 2015 Beyond the Cranial Vault, abdomen part): no registry entry holds these "
                      "scans",
         "2 COLONOG": "TCIA CT Colonography: no registry entry holds these scans",
         "6 CLINIC": "new clinical data of CTPelvic1K: ctpelvic1k_pelvic_bones writes only its 61 training cases "
                     "(the 42 validation / test cases are fetch_config globs)",
         "7 CLINIC-metal": "new clinical data of CTPelvic1K (its 14 annotated volumes are the test set): never downloaded"}


def glob_ids(exclude: list[str]) -> dict[str, list[str]]:
    """{'CLINIC' | 'colon' | 'case': sorted ids} of the '*<id>*' globs of fetch_config ctpelvic1k.extract.exclude."""
    out: dict[str, list[str]] = {"CLINIC": [], "colon": [], "case": []}
    for g in exclude:
        m = ID_GLOB.fullmatch(g)
        if m:
            out[m.group(1).rsplit("_", 1)[0]].append(m.group(1))
    for kind, ids in out.items():
        if len(set(ids)) != len(ids):
            raise ValueError(f"fetch_config {FETCH_GROUP}: duplicate {kind} globs")
        out[kind] = sorted(ids)
    return out


def cache_ids(entry_id: str, part: str, root: Path | None = None) -> set[str]:
    """Case ids of an entry's compact cache (read-only): the one PATTERNS[part] id in each record's group."""
    from data_engine.adapters.core import compact_root
    from data_engine.guard import assert_not_quarantined
    cache = (root or compact_root()) / entry_id
    for p in (cache / "manifest.json", cache / "records.jsonl"):
        assert_not_quarantined(p)
        if not p.is_file():
            raise FileNotFoundError(f"{entry_id}: no complete compact cache ({p} is missing)")
    pat, ids = re.compile(PATTERNS[part]), set()
    with open(cache / "records.jsonl") as f:
        for line in f:
            group = json.loads(line)["group"]
            found = pat.findall(group)
            if len(found) != 1:
                raise ValueError(f"{entry_id}: record group {group!r} holds {len(found)} {part} ids")
            ids.add(found[0])
    return ids


def build(exclude: list[str], ctp: dict, caches: dict[str, set[str]], val_test: dict[str, int] = VAL_TEST) -> dict:
    """The JSON document from the fetch_config globs, the ctpelvic1k_pelvic_bones entry and the case ids of each ENTRIES
    cache; raises ValueError when the inputs disagree."""
    g = glob_ids(exclude)
    train, held = ctp["adapter_args"]["train_cases"], ctp["adapter_args"]["excluded_training_cases"]
    kits_held = set(held["kits19_test"])
    written = set(train["clinic"]) | set(train["msd_task10"]) | set(train["kits19"])
    msd = caches["msd_task10_colon"]
    kits = caches["kits23_segmentation"] | caches["kits23_histology"]
    outside = set(g["colon"]) - msd               # MSD imagesTs cases: the training globs and the val / test cases there
    problems = []
    if written & {i for ids in g.values() for i in ids}:
        problems.append("a written CTPelvic1K training case is globbed")
    if len(g["CLINIC"]) != val_test["CLINIC"]:
        problems.append(f"{len(g['CLINIC'])} CLINIC globs, expected {val_test['CLINIC']} validation + test cases")
    if len(g["colon"]) != val_test["colon"] + held["msd_imagesTs"]:
        problems.append(f"{len(g['colon'])} colon globs, expected {val_test['colon']} validation + test cases and "
                        f"{held['msd_imagesTs']} training cases in imagesTs")
    if len(outside) < held["msd_imagesTs"]:
        problems.append(f"only {len(outside)} colon globs outside the msd_task10_colon cache, fewer than the "
                        f"{held['msd_imagesTs']} training cases in imagesTs")
    if not set(train["msd_task10"]) <= msd:
        problems.append("a written MSD training case is not an imagesTr case of the msd_task10_colon cache")
    if not kits_held <= set(g["case"]) or len(g["case"]) != val_test["case"] + len(kits_held):
        problems.append(f"{len(g['case'])} case globs, expected {val_test['case']} validation + test cases and the "
                        f"{len(kits_held)} listed training cases")
    if any(int(c[5:]) <= KITS19_TRAINING_LAST for c in kits_held):
        problems.append("a listed KiTS19 test-range training case lies in KiTS19's training range")
    if len(CERVIX_VAL_TEST) != sum(CERVIX_COUNTS) or len(set(CERVIX_VAL_TEST)) != len(CERVIX_VAL_TEST):
        problems.append(f"{len(CERVIX_VAL_TEST)} CERVIX validation + test ids, expected {sum(CERVIX_COUNTS)} distinct")
    if problems:
        raise ValueError("; ".join(problems))
    kits_vt = sorted(set(g["case"]) - kits_held)
    parts = {"msd_task10_colon": sorted(set(g["colon"]) & msd), "kits23": [c for c in kits_vt if c in kits],
             "btcv_cervix": sorted(set(CERVIX_VAL_TEST) & caches.get("btcv_cervix_organs", set()))}
    kits_low = [c for c in parts["kits23"] if int(c[5:]) <= KITS19_TRAINING_LAST]
    kits_high = [c for c in parts["kits23"] if int(c[5:]) > KITS19_TRAINING_LAST]
    return {
        "description": "CTPelvic1K (ctpelvic1k_pelvic_bones) official validation and test cases (splits_final.pkl fold 0) "
                       "that other training entries train on. The registry training_exclude of each entry in "
                       "'contained_in' drops their record groups (whole cases) at shard build "
                       "(data_engine.build_shards.apply_exclusions). Built by "
                       "data_engine/fetch_lists/ctpelvic1k_eval_overlap.py.",
        "rule": "docs/compliance.md section 4, amended 2026-11-29 with the user's approval: CTPelvic1K's official "
                "validation and test cases are excluded by case id from the training entries that hold the same scans; "
                "CTPelvic1K itself trains only on its official training split.",
        "source": {"split_file": SPLIT_FILE, "split_file_read": "CERVIX part only (CERVIX_VAL_TEST, 2026-11-29)",
                   "route": "not reachable through a registered route: the ctpelvic1k_pelvic_bones download allowlist "
                            "is zenodo.org and the file is in the GitHub repository (assert_download_allowed refuses "
                            "github.com and raw.githubusercontent.com for this entry)",
                   "derived_from": ["data_engine/fetch_config.yaml ctpelvic1k.extract.exclude (one glob per never-written "
                                    "sub-dataset 3 / 4 / 6 case, written from the split file 2026-11-27 and checked "
                                    "against it twice on 2026-11-28)",
                                    "data_engine/registry/datasets/ctpelvic1k_pelvic_bones.yaml adapter_args.train_cases "
                                    "and excluded_training_cases",
                                    "compact caches of msd_task10_colon, kits23_segmentation and kits23_histology "
                                    "(case ids only, read-only)",
                                    "CERVIX_VAL_TEST: fold-0 sub-dataset 5 validation and test ids, read from a local "
                                    "copy of the split file by pickle opcodes (2026-11-29), and the btcv_cervix_organs "
                                    "compact cache (subject numbers only, read-only)"]},
        "counts": {"fetch_config_globs": {k: len(v) for k, v in g.items()},
                   "ctpelvic1k_training_among_globs": {"colon (MSD imagesTs)": held["msd_imagesTs"],
                                                       "case (KiTS19 test range)": len(kits_held)},
                   "validation_and_test": dict(val_test),
                   "colon_in_msd_imagesTr": len(parts["msd_task10_colon"]),
                   "colon_in_msd_imagesTs": len(outside) - held["msd_imagesTs"],
                   "case_in_kits19_training_range": len(kits_low),
                   "case_in_kits19_test_range": len(kits_high),
                   "cervix_validation_and_test": len(CERVIX_VAL_TEST),
                   "cervix_in_btcv_training": len(parts["btcv_cervix"])},
        "notes": f"kits23: {len(kits_low)} cases in KiTS19's training range case_00000-00{KITS19_TRAINING_LAST} plus "
                 f"{len(kits_high)} KiTS19 test-range cases ({', '.join(kits_high)}) that KiTS21 / KiTS23 release as "
                 "training cases and kits23_* train on; the rule covers both, and docs/compliance.md section 4 names all 18.",
        "contained_in": {eid: len(set(parts[part]) & caches.get(eid, set())) for eid, part in ENTRIES.items()},
        "parts": parts,
        "pending": PENDING,
        "other_sub_datasets": OTHER,
        "ids": sorted({i for ids in parts.values() for i in ids}),
    }


def load(root: Path | None = None) -> dict:
    """build() on the repository's fetch_config and registry and the compact caches under root (default compact_root)."""
    from data_engine.download import _extract_cfg
    exclude = _extract_cfg(FETCH_GROUP).get("exclude") or []
    ctp = yaml.safe_load(CTP_YAML.read_text())
    return build(exclude, ctp, {eid: cache_ids(eid, part, root) for eid, part in ENTRIES.items()})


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
        print(json.dumps({"file": OUT.name, "ids": len(doc["ids"]), "contained_in": doc["contained_in"], "equal": equal}))
        return 0 if equal else 1
    OUT.write_text(text)
    print(json.dumps({"wrote": OUT.name, "ids": len(doc["ids"]), "contained_in": doc["contained_in"],
                      "counts": doc["counts"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
