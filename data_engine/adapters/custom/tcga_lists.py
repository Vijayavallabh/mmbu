"""Pinned TCGA patient lists of the TCGA-sharing adapters, beside the shared test-patient list of tcga_common.

- pinned_patients(args, key): the participant barcodes (TCGA-XX-XXXX) under 'patients' in data_engine/fetch_lists/
  <args[key]>, verified against args[key + '_sha256']. Both keys are required, so dropping them from a registry entry
  cannot silently re-admit the listed patients, and a changed list changes the entry's compact config hash (a cache built
  with another list is stale). The list must be sorted and free of duplicates.
  nucls and tcga_ut use key 'concordance_patients' = bcss_concordance_patients.json: the 23 BCSS concordance-model test
  patients (sites A1, A7, AR, BH, C8; test-like) that are not on the shared list (coordinator decision 2026-10-24).
This is a module of its own so that bcss (which skips those ROIs by site, adapter_args.concordance_test_sites) and
tcga_common keep their compact code hash.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from data_engine.adapters.core import AdapterError
from data_engine.adapters.custom.tcga_common import BARCODE

LIST_DIR = Path(__file__).resolve().parents[2] / "fetch_lists"


def load_patients(raw: bytes, name: str = "list") -> tuple[str, frozenset[str]]:
    """(sha256 of the file bytes, its 'patients') of a pinned list's JSON bytes. Raises AdapterError unless 'patients'
    is a non-empty, sorted, duplicate-free list of TCGA participant barcodes."""
    try:
        pats = json.loads(raw)["patients"]
    except (ValueError, KeyError, TypeError) as e:
        raise AdapterError(f"{name}: not a TCGA patient list ({type(e).__name__}: {e})") from e
    if not isinstance(pats, list) or not pats or not all(isinstance(p, str) and BARCODE.fullmatch(p) for p in pats):
        raise AdapterError(f"{name}: 'patients' must be a non-empty list of TCGA participant barcodes (TCGA-XX-XXXX)")
    if pats != sorted(set(pats)):
        raise AdapterError(f"{name}: 'patients' must be sorted and free of duplicates")
    return hashlib.sha256(raw).hexdigest(), frozenset(pats)


def pinned_patients(args: dict, key: str) -> frozenset[str]:
    """Patients of the list adapter_args[key] (a file name in data_engine/fetch_lists/), whose sha256 must equal
    adapter_args[key + '_sha256']."""
    name, want = args.get(key), args.get(f"{key}_sha256")
    if not name or not want:
        raise AdapterError(f"adapter_args.{key} and {key}_sha256 are required (a pinned TCGA patient list in "
                           "data_engine/fetch_lists/); without them its patients would be read")
    if Path(name).name != name:
        raise AdapterError(f"adapter_args.{key} must be a file name in data_engine/fetch_lists/, not {name!r}")
    path = LIST_DIR / name
    if not path.is_file():
        raise AdapterError(f"{path} is missing (adapter_args.{key})")
    digest, pats = load_patients(path.read_bytes(), path.name)
    if digest != want:
        raise AdapterError(f"{path.name}: sha256 {digest} != adapter_args.{key}_sha256 {want}; the list changed, so update "
                           f"{key}_sha256 in every entry that pins it and rebuild their compact caches")
    return pats
