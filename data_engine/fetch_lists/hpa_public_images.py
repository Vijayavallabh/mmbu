"""Image fetch for hpa_public_subcellular (download group hpa_public): the two channel JPEGs of every selected field,
and (composite mode) HPA's red-green-blue display composite of every TRAINING field, for the decontamination hash only.

  uv run python -m data_engine.fetch_lists.hpa_public_images list                 # selection -> URL list, no request
  uv run python -m data_engine.fetch_lists.hpa_public_images fetch [--limit N] [--workers 4] [--interval 0.2]
  uv run python -m data_engine.fetch_lists.hpa_public_images composites-list      # training fields -> list, no request
  uv run python -m data_engine.fetch_lists.hpa_public_images composites-fetch [--limit N] [--workers 4] [--interval 0.2]

The registry's image ref (http https://images.proteinatlas.org/, needs_human 'per-image list fetch ...') is not
resolved in code (it feeds the ledger terms_hash); data_engine.download reports it as a human action, and this module
is the list fetcher that note asks for (its kind (a): the two channel JPEGs):
- `list` runs the adapter's own selection (data_engine.adapters.custom.hpa_public.load_selection, registry
  adapter_args.selection; tables downloaded by data_engine.download) and writes the selected fields to
  hpa_public_images.json beside this file (committed, reviewable) and the plain URL list to
  <raw>/_fetch/images/urls.txt: per field exactly <prefix>_green.jpg and <prefix>_blue.jpg, never the red
  (microtubules) or yellow (ER) channel, the composite (dedup-only, below) or the TIFFs, and nothing else on the host.
- `fetch` requests each URL of that list only after data_engine.registry.ledger.assert_download_allowed(
  'hpa_public_subcellular', url) (approved row, unchanged terms, host on the entry's allowlist; registry and ledger
  re-read every GATE_REFRESH_S) and after check_url (the exact channel-JPEG pattern on images.proteinatlas.org, and a
  field of the list). At most MAX_WORKERS requests are in flight, request starts are at least --interval seconds apart
  (all workers together), 429/503 answers wait (Retry-After, else a growing pause) and a run stops after
  MAX_CONSECUTIVE_FAILURES failures in a row. Files go to <raw>/images/<antibody number>/<plate>_<well>_<field>_
  <channel>.jpg through a .part file (atomic rename), so a rerun resumes: files on disk are never requested again.
  Every request is logged with its size and sha256 in <raw>/_fetch/images/fetch_log.jsonl; each run appends one summary
  line in data_engine.download's format to <raw>/download_log.jsonl (failed URLs under 'deferred', so a group with a
  partial fetch is never released; HTTP 404 under 'flags'). The raw budget (download.check_budget) is checked before the
  run and after every BUDGET_EVERY_GB.

Composites (user decision 2026-11-27; ledger row re-approved for this scope 2026-11-27): the registry image ref also
covers HPA's red-green-blue composite <prefix>_blue_red_green.jpg of the TRAINING records only (fields whose gene is on
the train side of the gene holdout), requested only to be hashed for the decontamination and never trained on, rendered,
cached or shown (registry notes: composite dedup plan). The channel mode never requests one: URL_RE, check_url and
urls_of stay on the two channel JPEGs, so a composite URL is refused there before any request. The composite mode is
separate, with the same gate and pacing:
- `composites-list` runs the same selection, keeps the fields whose gene core's group-hash holdout puts on the train side
  (adapters.core.Context.assign: key '<download group>::<gene>', the entry's holdout_frac), checks them against the
  committed channel list and, when the compact cache exists, against its 'train' records (same relpaths), and writes
  {field: Ensembl gene id} to hpa_public_composites.json beside this file (committed, reviewable). A holdout field is
  never listed.
- `composites-fetch` re-checks that every listed gene is still on the train side, then requests each URL only after the
  same ledger gate and after check_composite_url (exactly https://images.proteinatlas.org/<field>_blue_red_green.jpg of
  a listed field; any other URL, a holdout field included, raises before the first request). Files go to
  <raw>/_dedup_only/composites/<antibody number>/<plate>_<well>_<field>_blue_red_green.jpg (COMPOSITE_DIR: no adapter,
  compact or shard-build path reads it); size and sha256 per file are logged in STATE_DIR/composites_fetch_log.jsonl
  (outside the raw dir, so the log outlives the files and does not change the group's raw fingerprint), one summary line
  per run in <raw>/download_log.jsonl. data_engine/decontam/hpa_composite_dedup.py hashes the files, matches them against
  every reference set, writes the drop list (STATE_DIR, outside git; applied by the adapter through the registry's
  adapter_args.composite_dedup pin) and deletes them. After that the cross-check of `composites-list` against the
  compact cache expects the listed fields minus the dropped ones.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

ENTRY = "hpa_public_subcellular"
TOOL = "data_engine.fetch_lists.hpa_public_images"
OUT = Path(__file__).with_name("hpa_public_images.json")
HOST = "images.proteinatlas.org"
IMAGE_REF = f"https://{HOST}/"              # the registry download ref this module serves
URL_RE = re.compile(r"^https://images\.proteinatlas\.org/(?P<field>\d+/\d+_[A-Z]\d{1,2}_\d+)_(?P<channel>green|blue)\.jpg$")
# composite mode (dedup-only): URL_RE with the channel group replaced by HPA's composite suffix
COMPOSITE = "blue_red_green"
COMPOSITE_RE = re.compile(r"^https://images\.proteinatlas\.org/(?P<field>\d+/\d+_[A-Z]\d{1,2}_\d+)_blue_red_green\.jpg$")
COMPOSITE_OUT = Path(__file__).with_name("hpa_public_composites.json")
COMPOSITE_DIR = Path("_dedup_only") / "composites"   # below the raw dir; no adapter, compact or shard-build path reads it
STATE_DIR = Path("/home/prachh/work/mmbu/dedup_only/hpa_public_subcellular")   # = hpa_public.COMPOSITE_DEDUP_DIR: log, signatures, drop list, counts (kept)
COMPOSITE_LOG = "composites_fetch_log.jsonl"
COMPOSITE_SIGS = "composite_sigs.npz"        # signature store of data_engine/decontam/hpa_composite_dedup.py
COVERED_STATUS = ("ok", "unreadable", "missing")    # its final statuses ('pending': not hashed yet)
EST_BYTES_PER_COMPOSITE = 300_000            # HEAD sample 2026-11-27: mean 293,058 bytes
GENE_ID = re.compile(r"^ENSG\d{11}$")
COMPOSITE_PURPOSE = ("dedup-only: HPA's red-green-blue display composite of every TRAINING field, requested only to be "
                     "hashed for the decontamination (registry notes: composite dedup plan; user decision 2026-11-27); "
                     "never trained on, rendered, cached or shown, and deleted after hashing")
MAX_WORKERS = 4
DEFAULT_INTERVAL = 0.2                       # seconds between request starts, all workers together (<= 5 requests/s)
GATE_REFRESH_S = 600
MAX_CONSECUTIVE_FAILURES = 25
BUDGET_EVERY_GB = 1.0
EST_BYTES_PER_URL = 160_000                  # registry estimate: green ~250 kB + blue ~50 kB per field
USER_AGENT = "mmbu-data-engine"


def _compliance_error():
    from data_engine.guard import ComplianceError
    return ComplianceError


class RefusedRun(Exception):
    """The download gate refused a URL: the run stopped before requesting it. Carries the run's counts so the refusal
    is logged; main() re-raises the gate's ComplianceError (never caught and ignored)."""

    def __init__(self, res: dict, error: Exception):
        super().__init__(str(error))
        self.res, self.error = res, error


class HttpStatus(RuntimeError):
    def __init__(self, code: int, retry_after: float | None = None):
        super().__init__(f"HTTP {code}")
        self.code, self.retry_after = code, retry_after


# ---- list ---------------------------------------------------------------------------------------------------------
def urls_of(fields: list[str]) -> list[str]:
    from data_engine.adapters.custom.hpa_public import CHANNELS
    return [f"https://{HOST}/{p}_{c}.jpg" for p in fields for c in CHANNELS]


def file_digest(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def build_list(entry: dict, raw: Path) -> dict:
    from data_engine.adapters.custom import hpa_public as A
    from data_engine.guard import assert_not_quarantined
    assert_not_quarantined(raw)
    args = entry.get("adapter_args") or {}
    stats = Counter()
    fields = A.load_selection(raw, args, {lab["native"] for lab in entry["labels"]}, stats)
    A.check_expected(fields, args.get("expected_selection"))
    tables = {**A.DEFAULT_TABLES, **(args.get("tables") or {})}
    return {"entry": entry["id"], "release": A.RELEASE, "host": HOST,
            "url_template": f"https://{HOST}/{{field}}_{{channel}}.jpg", "channels": list(A.CHANNELS),
            "tables": {name: {"bytes": (raw / name).stat().st_size, "sha256": file_digest(raw / name)}
                       for name in sorted(tables.values())},
            "selection": args.get("selection"), "counts": A.summarize(fields),
            "stats": dict(sorted(stats.items())), "fields": [f.prefix for f in fields],
            "created": time.strftime("%Y-%m-%dT%H:%M:%S")}


def write_list(plan: dict, raw: Path, out: Path = OUT) -> Path:
    out.write_text(json.dumps(plan, indent=1) + "\n")
    urls = raw / "_fetch" / "images" / "urls.txt"
    urls.parent.mkdir(parents=True, exist_ok=True)
    urls.write_text("\n".join(urls_of(plan["fields"])) + "\n")
    return urls


def load_list(out: Path = OUT) -> dict:
    plan = json.loads(out.read_text())
    if plan.get("entry") != ENTRY or plan.get("host") != HOST or not plan.get("fields"):
        raise ValueError(f"{out}: not a {ENTRY} image list")
    return plan


def check_tables(plan: dict, raw: Path) -> None:
    """The tables the list was built from are still the ones on disk (same sizes)."""
    for name, meta in plan["tables"].items():
        size = (raw / name).stat().st_size if (raw / name).exists() else None
        if size != meta["bytes"]:
            raise ValueError(f"{name}: {size} bytes on disk, the list was built from {meta['bytes']}; rebuild the list")


def check_url(url: str, allowed: set[str]) -> str:
    """The field of an allowed channel URL; raises for anything else (other host, channel, file or field)."""
    m = URL_RE.match(url)
    if not m or m["field"] not in allowed:
        raise ValueError(f"not a listed channel JPEG of {HOST}: {url!r}")
    return m["field"]


def out_path(raw: Path, url: str) -> Path:
    return raw / "images" / urlparse(url).path.lstrip("/")


# ---- composite list (dedup-only) ------------------------------------------------------------------------------------
def composite_url(field: str) -> str:
    return f"https://{HOST}/{field}_{COMPOSITE}.jpg"


def composite_urls_of(fields) -> list[str]:
    return [composite_url(f) for f in fields]


def check_composite_url(url: str, allowed) -> str:
    """The field of an allowed composite URL; raises for anything else (other host, suffix, file or an unlisted field,
    e.g. a holdout field)."""
    m = COMPOSITE_RE.match(url)
    if not m or m["field"] not in allowed:
        raise ValueError(f"not a listed training-field composite of {HOST}: {url!r}")
    return m["field"]


def composite_out_path(raw: Path, url: str) -> Path:
    return raw / COMPOSITE_DIR / urlparse(url).path.lstrip("/")


def holdout_context(entry: dict, raw: Path):
    """core's own holdout assignment for this entry (adapters.core.Context.assign: key '<download group>::<group>', the
    entry's adapter_args.holdout_frac or the core default)."""
    from data_engine.adapters.core import Context
    return Context(entry, raw, raw.parent / f"{raw.name}__work", dict(entry.get("adapter_args") or {}))


def training_split(entry: dict, raw: Path, fields) -> tuple[list, list]:
    """(train fields, holdout fields) of the selected fields, by their gene (the record group)."""
    ctx = holdout_context(entry, raw)
    train, holdout = [], []
    for f in fields:
        (train if ctx.assign(f.gene) == "train" else holdout).append(f)
    return train, holdout


def cache_train_relpaths(entry_id: str = ENTRY) -> set[str] | None:
    """relpaths of the compact cache's 'train' records, or None without a cache."""
    from data_engine.adapters.core import compact_root
    path = compact_root() / entry_id / "records.jsonl"
    if not path.exists():
        return None
    out = set()
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r["split"] == "train":
                out.add(r["relpath"])
    return out


def build_composite_list(entry: dict, raw: Path, channel_list: dict | None = None,
                         cache_relpaths: set[str] | None | bool = True) -> dict:
    """The TRAINING fields of the selection with their Ensembl gene ids (module docstring). Checks: every gene id is an
    Ensembl gene id, every field is on the committed channel list (same tables), and the fields equal the compact cache's
    'train' records (cache_relpaths True: read the cache when it exists; a set: those relpaths; None: no check)."""
    from data_engine.adapters.custom import hpa_public as A
    from data_engine.guard import assert_not_quarantined
    assert_not_quarantined(raw)
    args = entry.get("adapter_args") or {}
    stats = Counter()
    fields = A.load_selection(raw, args, {lab["native"] for lab in entry["labels"]}, stats)
    A.check_expected(fields, args.get("expected_selection"))
    train, holdout = training_split(entry, raw, fields)
    bad = [f.gene for f in train if not GENE_ID.match(f.gene)]
    if bad:
        raise ValueError(f"not Ensembl gene ids: {bad[:3]}")
    channel_list = load_list() if channel_list is None else channel_list
    missing = sorted({f.prefix for f in fields} - set(channel_list["fields"]))
    if missing:
        raise ValueError(f"{len(missing)} selected field(s) are not on the channel list, e.g. {missing[:3]}")
    tables = {**A.DEFAULT_TABLES, **(args.get("tables") or {})}
    sizes = {name: (raw / name).stat().st_size for name in sorted(set(tables.values()))}
    if any(channel_list["tables"].get(n, {}).get("bytes") != b for n, b in sizes.items()):
        raise ValueError(f"tables on disk {sizes} differ from the channel list's; rebuild the channel list first")
    if cache_relpaths is True:
        cache_relpaths = cache_train_relpaths(entry["id"])
    drop = A.load_composite_drop(args)                   # after the composite dedup the cache lacks the dropped fields
    in_cache = {f.relpath for f in train if drop is None or (f.gene not in drop.genes and f.prefix not in drop.fields)}
    if cache_relpaths is not None and set(cache_relpaths) != in_cache:
        raise ValueError(f"training fields differ from the compact cache's train records "
                         f"({len(in_cache ^ set(cache_relpaths))} relpaths differ)")
    field_gene = {f.prefix: f.gene for f in train}
    return {"entry": entry["id"], "release": A.RELEASE, "host": HOST, "kind": "composites",
            "purpose": COMPOSITE_PURPOSE, "url_template": f"https://{HOST}/{{field}}_{COMPOSITE}.jpg",
            "tables": {n: channel_list["tables"][n] for n in sorted(channel_list["tables"])},
            "channel_list": {"file": OUT.name, "fields": len(channel_list["fields"]),
                             "fields_sha256": hashlib.sha256("\n".join(channel_list["fields"]).encode()).hexdigest()},
            "holdout": {"key": "<download group>::<gene> (adapters.core.Context.assign)",
                        "download_group": (entry.get("source") or {}).get("download_group") or entry["id"],
                        "holdout_frac": float(args.get("holdout_frac", _default_holdout())),
                        "selected_fields": len(fields), "train_fields": len(train),
                        "holdout_fields_never_listed": len(holdout),
                        "cache_checked": cache_relpaths is not None},
            "counts": {"fields": len(train), "genes": len({f.gene for f in train}),
                       "antibodies": len({f.antibody for f in train})},
            "field_gene": field_gene, "created": time.strftime("%Y-%m-%dT%H:%M:%S")}


def _default_holdout() -> float:
    from data_engine.adapters.core import DEFAULT_HOLDOUT_FRAC
    return float(DEFAULT_HOLDOUT_FRAC)


def write_composite_list(plan: dict, out: Path = COMPOSITE_OUT) -> Path:
    out.write_text(json.dumps(plan, indent=1) + "\n")
    return out


def load_composite_list(out: Path = COMPOSITE_OUT) -> dict:
    plan = json.loads(out.read_text())
    if plan.get("entry") != ENTRY or plan.get("host") != HOST or plan.get("kind") != "composites" or \
            not plan.get("field_gene"):
        raise ValueError(f"{out}: not a {ENTRY} composite list")
    return plan


def composite_list_digest(plan: dict) -> str:
    """sha256 of the list's {field: gene} mapping (keys sorted): ties signatures and drop lists to one list."""
    return hashlib.sha256(json.dumps(plan["field_gene"], sort_keys=True).encode()).hexdigest()


def covered_fields(plan: dict, state_dir: Path = STATE_DIR) -> set[str]:
    """Fields whose composite the dedup's signature store (STATE_DIR/COMPOSITE_SIGS) already covers: hashed (status ok
    or unreadable; the file may be deleted since) or confirmed missing (HTTP 404). composites-fetch never requests them
    again, so the composites can be hashed and deleted in batches while the raw staging budget is tight."""
    import numpy as np
    path = Path(state_dir) / COMPOSITE_SIGS
    if not path.exists():
        return set()
    with np.load(path, allow_pickle=False) as z:
        if str(z["list_sha256"]) != composite_list_digest(plan) or list(z["field"]) != list(plan["field_gene"]):
            raise ValueError(f"{path}: signatures of another composite list")
        return {f for f, s in zip(z["field"].tolist(), z["status"].tolist()) if s in COVERED_STATUS}


def check_training_only(plan: dict, entry: dict, raw: Path) -> None:
    """Every listed field's gene is on the train side of the entry's CURRENT holdout (raises otherwise), so a holdout
    field is never requested even if the list or the holdout settings drifted."""
    ctx = holdout_context(entry, raw)
    held = sorted(f for f, g in plan["field_gene"].items() if ctx.assign(g) != "train")
    if held:
        raise ValueError(f"{len(held)} listed field(s) are holdout fields now, e.g. {held[:3]}; rebuild the list")


# ---- fetch --------------------------------------------------------------------------------------------------------
class Gate:
    """assert_download_allowed for every URL, with the registry and ledger re-read every `refresh_s` seconds."""

    def __init__(self, entry_id: str = ENTRY, refresh_s: float = GATE_REFRESH_S, loader=None, check=None):
        from data_engine.registry import ledger as L
        self.entry_id, self.refresh_s = entry_id, refresh_s
        self.loader = loader or (lambda: (L.load_ledger(), L.load_entries()))
        self.check = check or L.assert_download_allowed
        self.lock, self.loaded, self.ledger, self.entries = threading.Lock(), -1e18, None, None

    def __call__(self, url: str) -> None:
        with self.lock:
            if time.monotonic() - self.loaded > self.refresh_s:
                self.ledger, self.entries = self.loader()
                self.loaded = time.monotonic()
            ledger, entries = self.ledger, self.entries
        self.check(self.entry_id, url, ledger, entries)


class Pacer:
    """At least `interval` seconds between the starts of consecutive requests, across all threads."""

    def __init__(self, interval: float, clock=time.monotonic, sleep=time.sleep):
        self.interval, self.clock, self.sleep = interval, clock, sleep
        self.lock, self.last = threading.Lock(), -1e18

    def wait(self) -> None:
        with self.lock:
            pause = self.last + self.interval - self.clock()
            if pause > 0:
                self.sleep(pause)
            self.last = self.clock()


def http_get(url: str, timeout: int = 60) -> bytes:
    """One GET on the URL's own host (a redirect elsewhere is refused); the body must be a complete JPEG."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            if urlparse(r.geturl()).netloc.lower() != urlparse(url).netloc.lower():
                raise HttpStatus(310)
            size, data = r.headers.get("Content-Length"), r.read()
    except urllib.error.HTTPError as e:
        try:
            wait = float(e.headers.get("Retry-After")) if e.headers and e.headers.get("Retry-After") else None
        except (TypeError, ValueError):
            wait = None
        raise HttpStatus(e.code, wait) from e
    if size is not None and int(size) != len(data):
        raise http.client.IncompleteRead(data, int(size) - len(data))
    if not (data.startswith(b"\xff\xd8") and data.rstrip(b"\x00").endswith(b"\xff\xd9")):
        raise ValueError(f"{url}: body is not a complete JPEG ({len(data)} bytes)")
    return data


def fetch_one(url: str, out: Path, get, pacer: Pacer, attempts: int = 4, sleep=time.sleep) -> dict:
    """Fetch one URL to `out` (atomic); returns its log record. 404 is final; 429/503 wait; other errors retry."""
    err = None
    for i in range(attempts):
        pacer.wait()
        t0 = time.monotonic()
        try:
            data = get(url)
        except HttpStatus as e:
            err = str(e)
            if e.code == 404:
                return {"url": url, "status": "missing", "error": err}
            if e.code in (429, 503):
                sleep(min(900.0, e.retry_after if e.retry_after is not None else 60.0 * (i + 1)))
                continue
            if e.code < 500:
                return {"url": url, "status": "error", "error": err}
        except (OSError, ValueError, http.client.HTTPException) as e:
            err = f"{type(e).__name__}: {str(e)[:120]}"
        else:
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(out.name + ".part")
            tmp.write_bytes(data)
            os.replace(tmp, out)
            return {"url": url, "status": "ok", "file": out.as_posix(), "bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(), "seconds": round(time.monotonic() - t0, 3)}
        sleep(5.0 * (i + 1))
    return {"url": url, "status": "error", "error": err}


def fetch_all(urls: list[str], allowed: set[str], raw: Path, gate, get=http_get, workers: int = MAX_WORKERS,
              interval: float = DEFAULT_INTERVAL, budget=None, sleep=time.sleep,
              max_consecutive_failures: int = MAX_CONSECUTIVE_FAILURES, check=check_url, out_path=out_path,
              log_path: Path | None = None, est_bytes_per_url: int = EST_BYTES_PER_URL) -> dict:
    """Fetch the URLs not on disk yet; returns counts (module docstring). `gate(url)` raises to refuse a URL.
    Channel mode by default; the composite mode passes check_composite_url, composite_out_path and its own log."""
    for u in urls:                                       # the whole list is checked before the first request
        check(u, allowed)
    todo = [u for u in urls if not out_path(raw, u).is_file()]
    log_path = Path(log_path) if log_path is not None else raw / "_fetch" / "images" / "fetch_log.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    pacer, lock = Pacer(interval, sleep=sleep), threading.Lock()
    state = {"consecutive": 0, "since_budget": 0.0, "stop": None, "refused": None}
    counts, examples = Counter(), {"missing": [], "error": []}
    compliance_error = _compliance_error()

    def one(url: str) -> None:
        if state["stop"]:
            with lock:
                counts["not_attempted"] += 1
            return
        try:
            gate(url)                                    # no request for a URL the gate refuses or cannot check
        except Exception as e:                           # e.g. a registry YAML mid-write: stop, log, rerun resumes
            with lock:
                refused = isinstance(e, compliance_error)
                state["stop"] = state["stop"] or (f"download gate {'refused' if refused else 'failed on'} {url}: "
                                                  f"{type(e).__name__}: {str(e)[:200]}")
                if refused:
                    state["refused"] = state["refused"] or e
                counts["not_attempted"] += 1
            return
        rec = fetch_one(url, out_path(raw, url), get, pacer, sleep=sleep)
        rec["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        with lock:
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            counts[rec["status"]] += 1
            if rec["status"] == "ok":
                counts["bytes"] += rec["bytes"]
                state["consecutive"] = 0
                state["since_budget"] += rec["bytes"] / 1e9
                if budget and state["since_budget"] >= BUDGET_EVERY_GB:
                    state["since_budget"] = 0.0
                    try:
                        budget(BUDGET_EVERY_GB)
                    except Exception as e:                # budget exceeded: finish nothing more
                        state["stop"] = f"budget: {e}"
            else:
                if len(examples[rec["status"]]) < 5:
                    examples[rec["status"]].append(f"{url} ({rec.get('error')})")
                state["consecutive"] += rec["status"] == "error"
                if state["consecutive"] >= max_consecutive_failures:
                    state["stop"] = f"{state['consecutive']} failures in a row"

    if budget and todo:
        budget(len(todo) * est_bytes_per_url / 1e9)
    with ThreadPoolExecutor(max(1, min(MAX_WORKERS, workers))) as ex:
        list(ex.map(one, todo))
    on_disk = [out_path(raw, u) for u in urls if out_path(raw, u).is_file()]
    res = {"urls": len(urls), "already_on_disk": len(urls) - len(todo), "fetched_now": counts["ok"],
           "bytes_now": counts["bytes"], "missing_404": counts["missing"], "failed": counts["error"],
           "not_attempted": counts["not_attempted"], "files_on_disk": len(on_disk),
           "bytes_on_disk": sum(p.stat().st_size for p in on_disk), "stopped": state["stop"],
           "examples": examples, "fetch_log": (log_path.relative_to(raw).as_posix() if log_path.is_relative_to(raw)
                                               else str(log_path))}
    if state["refused"] is not None:
        raise RefusedRun(res, state["refused"])
    return res


def summary_line(res: dict, group: str, kind: str = "channels") -> dict:
    """One data_engine.download-style log line for <raw>/download_log.jsonl (kind 'composites': the dedup-only
    composite mode, with its list and purpose)."""
    lst = OUT if kind == "channels" else COMPOSITE_OUT
    rec = {"ref": IMAGE_REF, "method": "url-list", "tool": TOOL, "list": f"data_engine/fetch_lists/{lst.name}",
           **({} if kind == "channels" else {"kind": kind, "purpose": COMPOSITE_PURPOSE,
                                             "dest": COMPOSITE_DIR.as_posix()}),
           **{k: v for k, v in res.items() if k != "examples"}, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    deferred = []
    if res["failed"] or res["not_attempted"]:
        deferred.append(f"{res['failed']} URL(s) failed and {res['not_attempted']} not attempted (rerun to resume): "
                        f"{res['examples']['error'][:3]}")
    if res["stopped"]:
        deferred.append(f"run stopped: {res['stopped']}")
    skipped_by = "fields skipped by the adapter" if kind == "channels" else \
        "these fields are dropped by the composite dedup: no composite, no clean check"
    flags = [f"{res['missing_404']} URL(s) answered 404 ({skipped_by}): "
             f"{res['examples']['missing'][:3]}"] if res["missing_404"] else []
    return {"dataset_id": ENTRY, "group": group, "files": [rec], "human_actions": [], "skipped": [], "flags": flags,
            "deferred": deferred, "tool": TOOL, **({} if kind == "channels" else {"event": "dedup_only_fetch"})}


def fetch_composites(entry: dict, raw: Path, limit: int | None = None, workers: int = MAX_WORKERS,
                     interval: float = DEFAULT_INTERVAL, gate=None, get=http_get, budget=None,
                     state_dir: Path = STATE_DIR, list_path: Path = COMPOSITE_OUT, sleep=time.sleep) -> dict:
    """composites-fetch (module docstring): the listed training-field composites into <raw>/COMPOSITE_DIR, one summary
    line in <raw>/download_log.jsonl; re-raises a gate refusal after logging it."""
    from data_engine.guard import assert_not_quarantined
    assert_not_quarantined(raw)
    plan = load_composite_list(list_path)
    check_tables(plan, raw)
    check_training_only(plan, entry, raw)
    covered = covered_fields(plan, state_dir)            # hashed (and maybe deleted) or confirmed 404: never again
    fields = [f for f in plan["field_gene"] if f not in covered]
    urls = composite_urls_of(fields)[:limit] if limit else composite_urls_of(fields)
    refused = None
    try:
        res = fetch_all(urls, set(plan["field_gene"]), raw, gate or Gate(), get=get, workers=workers,
                        interval=interval, budget=budget, sleep=sleep, check=check_composite_url,
                        out_path=composite_out_path, log_path=Path(state_dir) / COMPOSITE_LOG,
                        est_bytes_per_url=EST_BYTES_PER_COMPOSITE)
    except RefusedRun as e:
        res, refused = e.res, e.error
    res = {**res, "covered_by_signatures": len(covered)}
    line = summary_line(res, raw.name, kind="composites")
    if limit:
        line["files"][0]["limit"] = limit
    with open(raw / "download_log.jsonl", "a") as f:
        f.write(json.dumps(line) + "\n")
    if refused is not None:
        raise refused
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog=f"python -m {TOOL}")
    ap.add_argument("action", choices=["list", "fetch", "composites-list", "composites-fetch"])
    ap.add_argument("--limit", type=int, default=None, help="fetch only the first N URLs of the list (pilot)")
    ap.add_argument("--workers", type=int, default=MAX_WORKERS)
    ap.add_argument("--interval", type=float, default=DEFAULT_INTERVAL)
    a = ap.parse_args(argv)
    if not 1 <= a.workers <= MAX_WORKERS or a.interval < 0.1:
        ap.error(f"1-{MAX_WORKERS} workers and an interval of at least 0.1 s")
    from data_engine.download import check_budget, raw_dir
    from data_engine.guard import assert_dataset_not_excluded
    from data_engine.registry.ledger import assert_dataset_approved, load_entries
    entry = load_entries()[ENTRY]
    assert_dataset_not_excluded(entry["name"])
    assert_dataset_approved(ENTRY)
    raw = raw_dir(entry)
    if a.action == "composites-list":
        plan = build_composite_list(entry, raw)
        write_composite_list(plan)
        print(json.dumps({"list": str(COMPOSITE_OUT), "counts": plan["counts"], "holdout": plan["holdout"]}, indent=1))
        return 0
    if a.action == "composites-fetch":
        res = fetch_composites(entry, raw, a.limit, a.workers, a.interval, budget=lambda gb: check_budget(gb))
        print(json.dumps(res, indent=1))
        return 0 if not (res["failed"] or res["stopped"]) else 1
    if a.action == "list":
        plan = build_list(entry, raw)
        urls = write_list(plan, raw)
        print(json.dumps({"list": str(OUT), "urls": str(urls), "fields": len(plan["fields"]),
                          "counts": plan["counts"], "stats": plan["stats"]}, indent=1))
        return 0
    plan = load_list()
    check_tables(plan, raw)
    urls = urls_of(plan["fields"])[:a.limit] if a.limit else urls_of(plan["fields"])
    refused = None
    try:
        res = fetch_all(urls, set(plan["fields"]), raw, Gate(), workers=a.workers, interval=a.interval,
                        budget=lambda gb: check_budget(gb))
    except RefusedRun as e:
        res, refused = e.res, e.error
    line = summary_line(res, raw.name)
    if a.limit:
        line["files"][0]["limit"] = a.limit
    with open(raw / "download_log.jsonl", "a") as f:
        f.write(json.dumps(line) + "\n")
    print(json.dumps(res, indent=1))
    if refused is not None:
        raise refused
    return 0 if not (res["failed"] or res["stopped"]) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
