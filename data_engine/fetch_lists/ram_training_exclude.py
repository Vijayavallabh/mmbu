"""Build data_engine/fetch_lists/ram_training_exclude.json, the training_exclude ids file of the five RAM registry entries
(ram_w600_wrist_bones, ram_w600_erosion_score, ram_h1200_hand_bones, ram_h1200_erosion_score, ram_h1200_jsn_score):
data_engine.build_shards.apply_exclusions drops every record group that holds one of its ids, found by the entry's
training_exclude pattern (its release's pattern of data_engine/registry/ram_test_drop.json training_exclude_patterns).

  uv run python -m data_engine.fetch_lists.ram_training_exclude           # (re)write the JSON
  uv run python -m data_engine.fetch_lists.ram_training_exclude --check   # the committed JSON equals a fresh build

ids are patient groups (RAM-W600: the four-digit PatientID; RAM-H1200: <centre>_P<patient>), the union of two parts:
  ram_test_drop        the ids of data_engine/registry/ram_test_drop.json (docs/compliance.md section 4, user approval
                       2026-11-28): the patient groups whose training radiographs hold official validation or test material
                       of either release, matched crop-tolerantly by data_engine/decontam/stage_ram_test.py while the
                       ram_test reference images were on disk;
  cross_task_patients  RAM-W600 patients with training radiographs of one task while other radiographs of theirs are
                       validation or test images of the other task (coordinator decision 2026-11-28: whole patient groups).
                       The two tasks were split independently (paper B.4), and adapter_args.cross_task_drop drops only the
                       shared radiograph ids, not the patient. At revision 98af1c15 all 14 such patients have
                       erosion-training radiographs and segmentation validation / test images (none the reverse); 9 are in
                       the drop list already, so 5 patient groups (12 erosion training ids) are added.
They are found from file names and training-row identity columns only, as the stager found its identity links: the
training ids per task are the RAM-W600 allow list (raw/ram_w600/_fetch/hf/allow_ids.json, built from the names-only HF
listing), the validation and test images per task are names of the ram_test member list
(raw/ram_reference/_fetch/ram_test_members.json, names only; EXT_* external-centre names are not patients of the internal
centres), and the Metadata.xlsx PatientID of every training study must equal the training ids' prefix (the stager's
xlsx_columns reads the two identity columns 'Mapped Image Stem' and 'PatientID' only, and the rows are filtered to the
training studies before any other use). No score or other clinical column is read, no validation or test row is used, and
the file holds patient groups and training ids only, never a validation or test identifier.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "ram_training_exclude.json"
DROP_LIST = HERE.parent / "registry" / "ram_test_drop.json"
RAW = Path("/home/prachh/work/mmbu/raw")
ALLOW = RAW / "ram_w600" / "_fetch" / "hf" / "allow_ids.json"
METADATA = RAW / "ram_w600" / "_hf" / "TokyoTechMagicYang__RAM-W600" / "Metadata.xlsx"
W_ID = re.compile(r"\d{4}_\d{4}_[LR]")
SINCE = "2026-11-28"
DIRECTIONS = (("erosion_train_segmentation_val_test", "ero", "seg"), ("segmentation_train_erosion_val_test", "seg", "ero"))


def valtest_ids(files: dict[str, dict]) -> dict[str, set[str]]:
    """{'seg' | 'ero': internal RAM-W600 validation / test identifiers} from the member list's RAM-W600 names ({repo path:
    {task, split}}); EXT_* (external-centre) names are left out."""
    out: dict[str, set[str]] = {"seg": set(), "ero": set()}
    for path, v in files.items():
        i = Path(path).stem
        if not i.startswith("EXT_"):
            out[v["task"]].add(i)
    return out


def cross_task(train: dict[str, set[str]], vt: dict[str, set[str]]) -> dict[str, dict[str, dict[str, list[str]]]]:
    """{direction: {patient: {'segmentation' | 'erosion': that patient's training ids}}}: the patients with training ids of
    one task and validation / test ids of the other. Raises ValueError when a validation / test id is a training id."""
    if (train["seg"] | train["ero"]) & (vt["seg"] | vt["ero"]):
        raise ValueError("a validation / test identifier is among the training identifiers")
    out = {}
    for name, tr, other in DIRECTIONS:
        pats = {i[:4] for i in train[tr]} & {i[:4] for i in vt[other]}
        out[name] = {p: {"segmentation": sorted(i for i in train["seg"] if i[:4] == p),
                         "erosion": sorted(i for i in train["ero"] if i[:4] == p)} for p in sorted(pats)}
    return out


def check_patient_ids(train_ids: set[str], metadata: Path = METADATA) -> int:
    """Metadata.xlsx PatientID of every training study equals the training ids' four-digit prefix. Only the identity
    columns 'Mapped Image Stem' and 'PatientID' are read, and the rows are filtered to the training studies before any
    other use. Returns the number of training studies checked."""
    from data_engine.decontam.stage_ram_test import xlsx_columns
    stems = {i[:9] for i in train_ids}
    rows = {r["Mapped Image Stem"]: r["PatientID"]
            for r in xlsx_columns(metadata, "Filtered", ("Mapped Image Stem", "PatientID"))
            if r.get("Mapped Image Stem") in stems}
    missing = sorted(stems - set(rows))
    if missing:
        raise ValueError(f"{len(missing)} training studies have no Metadata.xlsx row, e.g. {missing[:3]}")
    bad = sorted(s for s, p in rows.items() if not p or int(float(p)) != int(s[:4]))
    if bad:
        raise ValueError(f"Metadata.xlsx PatientID differs from the identifier prefix for {bad[:3]}")
    return len(rows)


def build(allow: Path = ALLOW, members: Path | None = None, drop_list: Path = DROP_LIST,
          metadata: Path | None = METADATA) -> dict:
    """The ids file (see the module docstring); metadata None skips the PatientID check (synthetic tests)."""
    from data_engine.fetch_lists import ram_test_reference as F
    a = json.loads(Path(allow).read_text())
    train = {"seg": set(a["segmentation_ids"]), "ero": set(a["erosion_ids"])}
    bad = sorted(i for i in train["seg"] | train["ero"] if not W_ID.fullmatch(i))
    if bad:
        raise ValueError(f"external-centre or malformed training identifiers in {allow}: {bad[:3]}")
    sel = F.load_selection(members or F.MEMBERS)
    ct = cross_task(train, valtest_ids(sel["RAM-W600"]))
    studies = check_patient_ids(train["seg"] | train["ero"], metadata) if metadata is not None else None
    d = json.loads(Path(drop_list).read_text())
    drop_ids = set(d["ids"])
    patients = sorted({p for by in ct.values() for p in by})
    added = [p for p in patients if p not in drop_ids]
    added_ids = {p: next(by[p] for by in ct.values() if p in by) for p in added}
    entries = {e: rel for rel, r in F.RELEASES.items() for e in r["entries"]}
    return {
        "what": "Patient groups dropped from the five RAM entries at shard build (registry training_exclude, "
                "data_engine.build_shards.apply_exclusions; each entry finds the ids with its release's pattern): the "
                "groups of data_engine/registry/ram_test_drop.json plus the RAM-W600 cross-task patients. Patient groups "
                "and training ids only.",
        "ids": sorted(drop_ids | set(patients)),
        "patterns": d["training_exclude_patterns"],
        "entries": entries,
        "since": SINCE,
        "parts": {
            "ram_test_drop": {
                "from": f"data_engine/registry/ram_test_drop.json ids (data_engine/decontam/stage_ram_test.py crop, "
                        f"built {d.get('crop_run_built', d['built'])})",
                "rule": "docs/compliance.md section 4 (user approval 2026-11-28): patient groups whose training "
                        "radiographs hold official validation or test material of either release (crop-tolerant match "
                        "while the ram_test reference images were on disk)",
                "ids": sorted(drop_ids)},
            "cross_task_patients": {
                "from": "file names and training-row identity columns only: training ids per task from "
                        "raw/ram_w600/_fetch/hf/allow_ids.json (names-only HF listing at revision "
                        f"{a.get('revision', '?')[:8]}); validation / test images per task from the names of "
                        "raw/ram_reference/_fetch/ram_test_members.json; Metadata.xlsx PatientID of the training studies "
                        f"({studies if studies is not None else 'not'} checked) equals the id prefix",
                "rule": "coordinator decision 2026-11-28: a RAM-W600 patient with training radiographs of one task and "
                        "validation or test images of the other task is dropped as a whole patient group (the tasks "
                        "were split independently; adapter_args.cross_task_drop drops the shared radiograph ids only)",
                "patients": {name: sorted(by) for name, by in ct.items()},
                "in_ram_test_drop": [p for p in patients if p in drop_ids],
                "added": added,
                "training_ids_added": added_ids},
        },
        "counts": {"ids": len(drop_ids | set(patients)), "ram_test_drop": len(drop_ids),
                   "cross_task_patients": len(patients), "cross_task_in_ram_test_drop": len(patients) - len(added),
                   "cross_task_added": len(added),
                   "training_ids_added": sum(len(v["segmentation"]) + len(v["erosion"]) for v in added_ids.values())},
        "built": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def same(a: dict, b: dict) -> bool:
    """Equal apart from the build time."""
    return {k: v for k, v in a.items() if k != "built"} == {k: v for k, v in b.items() if k != "built"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="compare a fresh build with the committed file; write nothing")
    a = ap.parse_args(argv)
    data = build()
    if a.check:
        ok = OUT.exists() and same(json.loads(OUT.read_text()), data)
        print(json.dumps({"file": str(OUT), "up_to_date": ok, "counts": data["counts"]}, indent=1))
        return 0 if ok else 1
    OUT.write_text(json.dumps(data, indent=1) + "\n")
    print(json.dumps({"written": str(OUT), "counts": data["counts"], "added": data["parts"]["cross_task_patients"]["added"]},
                     indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
