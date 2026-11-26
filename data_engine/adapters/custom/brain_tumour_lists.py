"""Pinned brain-tumour family crosswalk: data_engine/fetch_lists/brain_tumour_crosswalk.json, built by
data_engine/fetch_lists/brain_tumour_crosswalk.py (see its docstring for the sources, the MSD Task01 matching and the
same-patient check).

One record per BraTS2021 ID of TCIA's BraTS2021_MappingToTCIA.xlsx (Task 1 training and validation cohorts and the
Task 2-only cases) with its source-collection IDs, its patient key and the train/holdout side that every registry entry
holding the patient must use, so that no patient trains in one entry and is held out in another:
  brats21_id      'BraTS2021_NNNNN' (normalised; the xlsx writes eight IDs without the prefix)
  patient         patient key: the lowest BraTS2021 ID of the patient's IDs. It equals brats21_id except where two or
                  more IDs are scans of one patient (brain_tumour_same_patient.json: documented, pixel-identical or
                  reviewed shift-tolerant links); all IDs of a patient share one side
  collection      xlsx 'Data Collection (as on TCIA+additional)', e.g. 'UCSF-PDGM', 'UPENN-GBM_Additional', 'Collection 5'
  site_id         xlsx 'Site ID'
  tcia_patient_id xlsx 'PatientID on TCIA Radiology Portal' verbatim, null for 'new-not-previously-in-TCIA'
  ucsf_id         'UCSF-PDGM-NNNN' for the 299 'UCSF-PDGM' rows (the xlsx gives the bare patient number), else null
  upenn_id        'UPENN-GBM-NNNNN' (patient, without the '_11' scan suffix) for the 447 'UPENN-GBM' rows, else null
  msd01_case      the msd_task01_braintumour training case that is the same scan (pixel match), else null
  msd01_group     that case's group in the msd_task01_braintumour compact cache (subject groups share one), else null
  task1_cohort / task2_cohort   xlsx 'Segmentation (Task 1) Cohort' / 'MGMT (Task 2) Cohort' ('' when blank)
  side            'train' | 'holdout' (one per patient)
  side_source     'msd01' (the cached msd_task01_braintumour split of the msd01_group of one of the patient's IDs),
                  'same_patient' ('train' for every patient with two or more IDs and no MSD Task01 scan: the
                  conservative same-patient rule of 2026-11-01, so that no scan of a linked patient is held out while
                  another trains) or 'hash' (core's group hash of '<namespace>::<patient>', namespace 'brats', with the
                  file's holdout frac; one-ID patients only)

load(args, key) checks the file against adapter_args[key + '_sha256'] (both keys are required, so dropping them cannot
silently fall back to another side assignment, and a changed file changes the entry's compact config hash) and checks
the records: sorted unique IDs, well-formed patient keys (the lowest ID of each patient, itself a record), one side and
side source per patient, hash sides equal to the hash of the patient key, MSD sides carried by an ID with its MSD case
and group, and side 'train' for every patient with several IDs (same_patient, or an MSD Task01 side that is 'train').
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from data_engine.adapters.core import AdapterError, Context

LIST_DIR = Path(__file__).resolve().parents[2] / "fetch_lists"
BRATS_ID = re.compile(r"^BraTS2021_\d{5}$")
UCSF_ID = re.compile(r"^UCSF-PDGM-(\d{4})$")
UPENN_ID = re.compile(r"^UPENN-GBM-(\d{5})$")
SIDES = ("train", "holdout")
SOURCES = ("msd01", "hash", "same_patient")


def hash_side(namespace: str, key: str, frac: float) -> str:
    """core's group-hash side of `key` under `namespace` (Context.assign keyed by the namespace)."""
    return Context({"id": namespace}, Path("."), Path("."), {"holdout_frac": frac}).assign(key)


@dataclass(frozen=True)
class Crosswalk:
    patients: dict              # brats21_id -> record
    namespace: str
    frac: float
    sha256: str

    def record(self, brats21_id: str) -> dict:
        rec = self.patients.get(brats21_id)
        if rec is None:
            raise AdapterError(f"{brats21_id} is not in the brain-tumour crosswalk")
        return rec

    def side(self, brats21_id: str) -> str:
        return self.record(brats21_id)["side"]

    def patient(self, brats21_id: str) -> str:
        """The patient key of a BraTS2021 ID (the group every entry should use for the patient's scans)."""
        return self.record(brats21_id)["patient"]

    def members(self) -> dict[str, list[str]]:
        """patient key -> its BraTS2021 IDs (sorted)."""
        out: dict[str, list[str]] = defaultdict(list)
        for b, r in self.patients.items():
            out[r["patient"]].append(b)
        return {p: sorted(ids) for p, ids in out.items()}

    def by_ucsf(self) -> dict[int, dict]:
        """UCSF-PDGM patient number -> record (the 'UCSF-PDGM' collection rows)."""
        return {int(UCSF_ID.match(r["ucsf_id"]).group(1)): r for r in self.patients.values() if r.get("ucsf_id")}

    def by_upenn(self) -> dict[str, dict]:
        """UPENN-GBM patient number ('00011') -> record (the 'UPENN-GBM' collection rows)."""
        return {UPENN_ID.match(r["upenn_id"]).group(1): r for r in self.patients.values() if r.get("upenn_id")}


def parse(raw: bytes, name: str = "crosswalk") -> Crosswalk:
    """Crosswalk from the JSON bytes; AdapterError on any inconsistency."""
    try:
        data = json.loads(raw)
        rows, hold = data["patients"], data["holdout"]
        namespace, frac = str(hold["namespace"]), float(hold["frac"])
    except (ValueError, KeyError, TypeError) as e:
        raise AdapterError(f"{name}: not a brain-tumour crosswalk ({type(e).__name__}: {e})") from e
    ids = [r.get("brats21_id") for r in rows]
    if not ids or ids != sorted(set(ids)) or not all(isinstance(i, str) and BRATS_ID.match(i) for i in ids):
        raise AdapterError(f"{name}: patients must be sorted, unique BraTS2021_NNNNN IDs")
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        b = r["brats21_id"]
        if r.get("side") not in SIDES or r.get("side_source") not in SOURCES:
            raise AdapterError(f"{name}: {b}: side {r.get('side')!r} / side_source {r.get('side_source')!r}")
        if bool(r.get("msd01_case")) != bool(r.get("msd01_group")):
            raise AdapterError(f"{name}: {b}: msd01_case and msd01_group must be given together")
        if r.get("ucsf_id") and not UCSF_ID.match(r["ucsf_id"]) or r.get("upenn_id") and not UPENN_ID.match(r["upenn_id"]):
            raise AdapterError(f"{name}: {b}: malformed ucsf_id / upenn_id")
        if not isinstance(r.get("patient"), str) or not BRATS_ID.match(r["patient"]):
            raise AdapterError(f"{name}: {b}: patient key {r.get('patient')!r} is not a BraTS2021 ID")
        groups[r["patient"]].append(r)
    for p, recs in groups.items():
        members = sorted(r["brats21_id"] for r in recs)
        if members[0] != p:
            raise AdapterError(f"{name}: patient key {p} is not the lowest of its IDs {members} (or not one of them)")
        if len({(r["side"], r["side_source"]) for r in recs}) != 1:
            raise AdapterError(f"{name}: the IDs {members} of patient {p} differ in side or side_source")
        side, source = recs[0]["side"], recs[0]["side_source"]
        msd = [r for r in recs if r.get("msd01_case")]
        if (source == "msd01") != bool(msd):
            raise AdapterError(f"{name}: patient {p}: MSD Task01 side without an MSD case and group, or the reverse")
        if source == "hash" and side != hash_side(namespace, p, frac):
            raise AdapterError(f"{name}: patient {p}: side {side} is not the group hash under {namespace!r}")
        if (source == "same_patient") != (len(recs) > 1 and not msd):
            raise AdapterError(f"{name}: patient {p}: side_source same_patient is the side source of every patient with "
                               f"several IDs and no MSD Task01 scan, and of no other ({members}: {source})")
        if len(recs) > 1 and side != "train":
            raise AdapterError(f"{name}: patient {p}: a patient with several IDs {members} must train, not {side}")
    return Crosswalk({r["brats21_id"]: r for r in rows}, namespace, frac, hashlib.sha256(raw).hexdigest())


def load(args: dict, key: str = "crosswalk") -> Crosswalk:
    """The crosswalk named by adapter_args[key] (a file name in data_engine/fetch_lists/), whose sha256 must equal
    adapter_args[key + '_sha256']."""
    name, want = args.get(key), args.get(f"{key}_sha256")
    if not name or not want:
        raise AdapterError(f"adapter_args.{key} and {key}_sha256 are required (the pinned brain-tumour crosswalk in "
                           "data_engine/fetch_lists/); without them patients shared across entries could change sides")
    if Path(name).name != name:
        raise AdapterError(f"adapter_args.{key} must be a file name in data_engine/fetch_lists/, not {name!r}")
    path = LIST_DIR / name
    if not path.is_file():
        raise AdapterError(f"{path} is missing (adapter_args.{key})")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != want:
        raise AdapterError(f"{path.name}: sha256 {digest} != adapter_args.{key}_sha256 {want}; the crosswalk changed, so "
                           f"update {key}_sha256 in every entry that pins it and rebuild their compact caches")
    return parse(raw, path.name)
