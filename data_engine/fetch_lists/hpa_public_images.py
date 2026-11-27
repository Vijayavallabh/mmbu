"""Image fetch for hpa_public_subcellular (download group hpa_public): the two channel JPEGs of every selected field.

  uv run python -m data_engine.fetch_lists.hpa_public_images list                 # selection -> URL list, no request
  uv run python -m data_engine.fetch_lists.hpa_public_images fetch [--limit N] [--workers 4] [--interval 0.2]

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

Composites (user decision 2026-11-27): the registry image ref now also covers HPA's red-green-blue composite
<prefix>_blue_red_green.jpg of the TRAINING records only (fields whose gene is on the train side of the gene holdout),
requested only to be hashed for the decontamination and never trained on, rendered or cached (registry notes: composite
dedup plan). This module does not request composites: URL_RE, check_url and urls_of stay on the two channel JPEGs, so a
composite URL is refused before any request. The composite list and fetch are a separate mode, not written yet, with
the same gate and pacing, its own training-field list and the dedup-only folder <raw>/_dedup_only/composites/. The image
ref changed, so its terms_hash changed: the ledger gate refuses every URL of this entry until the coordinator re-approves
the row.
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
              max_consecutive_failures: int = MAX_CONSECUTIVE_FAILURES) -> dict:
    """Fetch the URLs not on disk yet; returns counts (module docstring). `gate(url)` raises to refuse a URL."""
    for u in urls:                                       # the whole list is checked before the first request
        check_url(u, allowed)
    todo = [u for u in urls if not out_path(raw, u).is_file()]
    log_path = raw / "_fetch" / "images" / "fetch_log.jsonl"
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
        budget(len(todo) * EST_BYTES_PER_URL / 1e9)
    with ThreadPoolExecutor(max(1, min(MAX_WORKERS, workers))) as ex:
        list(ex.map(one, todo))
    on_disk = [out_path(raw, u) for u in urls if out_path(raw, u).is_file()]
    res = {"urls": len(urls), "already_on_disk": len(urls) - len(todo), "fetched_now": counts["ok"],
           "bytes_now": counts["bytes"], "missing_404": counts["missing"], "failed": counts["error"],
           "not_attempted": counts["not_attempted"], "files_on_disk": len(on_disk),
           "bytes_on_disk": sum(p.stat().st_size for p in on_disk), "stopped": state["stop"],
           "examples": examples, "fetch_log": log_path.relative_to(raw).as_posix()}
    if state["refused"] is not None:
        raise RefusedRun(res, state["refused"])
    return res


def summary_line(res: dict, group: str) -> dict:
    """One data_engine.download-style log line for <raw>/download_log.jsonl."""
    rec = {"ref": IMAGE_REF, "method": "url-list", "tool": TOOL, "list": f"data_engine/fetch_lists/{OUT.name}",
           **{k: v for k, v in res.items() if k != "examples"}, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    deferred = []
    if res["failed"] or res["not_attempted"]:
        deferred.append(f"{res['failed']} URL(s) failed and {res['not_attempted']} not attempted (rerun to resume): "
                        f"{res['examples']['error'][:3]}")
    if res["stopped"]:
        deferred.append(f"run stopped: {res['stopped']}")
    flags = [f"{res['missing_404']} URL(s) answered 404 (fields skipped by the adapter): "
             f"{res['examples']['missing'][:3]}"] if res["missing_404"] else []
    return {"dataset_id": ENTRY, "group": group, "files": [rec], "human_actions": [], "skipped": [], "flags": flags,
            "deferred": deferred, "tool": TOOL}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog=f"python -m {TOOL}")
    ap.add_argument("action", choices=["list", "fetch"])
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
