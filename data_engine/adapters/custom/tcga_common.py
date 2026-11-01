"""Shared helpers of the TCGA-derived adapters bcss, nucls and tcga_ut, whose entries share TCGA patients (NuCLS fields
of view are tiles of BCSS ROIs; TCGA-UT patches cover 110 of the 151 BCSS patients).

- patient_of(text): the 12-character TCGA participant barcode (TCGA-XX-XXXX) in a file or folder name.
- excluded_patients(args): the shared test-patient list data_engine/fetch_lists/tcga_test_patients.json (patients ∪
  extra_patients: every TCGA patient in an official test split of BCSS, NuCLS or TCGA-UT, user condition 2026-10-19, plus
  the MoNuSAC 2020 test slides with TCGA-UT patches). Its sha256 must equal adapter_args.test_patients_sha256, so a changed
  list also changes the entry's compact config hash (a cache built with an older list is then stale).
- holdout(ctx, group): core's group hash under adapter_args.holdout_namespace ('tcga'), so a patient shared by several
  TCGA entries takes the same train/holdout side in all of them.
- run_pool(fn, jobs, workers): ordered results of a process pool with a bounded number of jobs in flight (adapter_args
  workers, capped at MAX_WORKERS: the node is shared).
"""
from __future__ import annotations

import hashlib
import itertools
import json
import multiprocessing
import os
import re
import threading
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterable, Iterator

from PIL import Image

from data_engine.adapters.core import AdapterError, Context

BARCODE = re.compile(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}")
LIST_DIR = Path(__file__).resolve().parents[2] / "fetch_lists"
DEFAULT_LIST = "tcga_test_patients.json"
MAX_WORKERS = 6


def patient_of(text: str) -> str | None:
    """First TCGA participant barcode in `text` ('rgb/TCGA-A1-A0SK-DX1_id-...' -> 'TCGA-A1-A0SK'), or None."""
    m = BARCODE.search(text)
    return m.group(0) if m else None


def site_of(patient: str) -> str:
    """Tissue source site of a participant barcode: 'TCGA-A1-A0SK' -> 'A1'."""
    return patient.split("-")[1]


@lru_cache(maxsize=8)
def _load_list(path: str) -> tuple[str, frozenset[str]]:
    raw = Path(path).read_bytes()
    data = json.loads(raw)
    pats = list(data["patients"]) + list(data.get("extra_patients") or [])
    bad = [p for p in pats if not BARCODE.fullmatch(p)]
    if bad or not pats:
        raise AdapterError(f"{path}: not a list of TCGA participant barcodes (e.g. {bad[:3]})")
    return hashlib.sha256(raw).hexdigest(), frozenset(pats)


def excluded_patients(args: dict) -> frozenset[str]:
    """Patients never read by the TCGA adapters (see the module docstring); verified against test_patients_sha256."""
    path = LIST_DIR / (args.get("test_patients") or DEFAULT_LIST)
    want = args.get("test_patients_sha256")
    if not want:
        raise AdapterError("adapter_args.test_patients_sha256 is required (sha256 of the shared TCGA test-patient list)")
    digest, pats = _load_list(str(path))
    if digest != want:
        raise AdapterError(f"{path.name}: sha256 {digest} != adapter_args.test_patients_sha256 {want}; the list changed, "
                           "so update test_patients_sha256 in bcss.yaml, nucls.yaml and tcga_ut.yaml and rebuild their caches")
    return pats


def holdout(ctx: Context, group: str) -> str:
    """'train' | 'holdout' from core's group hash keyed by holdout_namespace (e.g. 'tcga::TCGA-A1-A0SK')."""
    ns = ctx.args.get("holdout_namespace")
    if not ns:
        raise AdapterError("TCGA entries need adapter_args.holdout_namespace (shared patients)")
    return Context({"id": ns}, ctx.raw, ctx.work, ctx.args).assign(group)


def atomic_save(img: Image.Image, path: Path, **kw) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp{path.suffix}")
    img.save(tmp, **kw)
    os.replace(tmp, path)


def atomic_write_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def workers_arg(args: dict) -> int:
    return max(1, min(MAX_WORKERS, int(args.get("workers", MAX_WORKERS))))


def mp_context():
    """'fork' while this process runs one thread; 'forkserver' otherwise (compact feeds records to its own pool from a
    thread, and a child forked from a multi-threaded process can deadlock on a lock held at fork time)."""
    return multiprocessing.get_context("fork" if threading.active_count() == 1 else "forkserver")


def run_pool(fn: Callable, jobs: Iterable, workers: int) -> Iterator[tuple[object, object]]:
    """(job, fn(job)) in job order; at most 2 x workers jobs in flight, the rest cancelled on early exit."""
    if workers <= 1:
        for job in jobs:
            yield job, fn(job)
        return
    ex = ProcessPoolExecutor(max_workers=workers, mp_context=mp_context())
    try:
        it = iter(jobs)
        pending = deque((job, ex.submit(fn, job)) for job in itertools.islice(it, 2 * workers))
        while pending:
            job, fut = pending.popleft()
            res = fut.result()
            nxt = next(it, None)
            if nxt is not None:
                pending.append((nxt, ex.submit(fn, nxt)))
            yield job, res
    finally:
        ex.shutdown(wait=True, cancel_futures=True)
