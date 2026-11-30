"""Slice fetch for empiar_11464 (EMPIAR-11464, CC0): only the z-sections the adapter needs, read from the one registered
MRC stack by HTTP range requests; the 36 GB stack is never downloaded whole.

  uv run python -m data_engine.fetch_lists.empiar_11464_slices header             # gate, size check, MRC header only
  uv run python -m data_engine.fetch_lists.empiar_11464_slices fetch [--workers 2]

The registry ref (http https://ftp.ebi.ac.uk/empiar/world_availability/11464/data/SBFSEM_Haptomonad-likeCellsOnPlastic.mrc,
36,114,826,624 bytes) carries a needs_human note, so data_engine.download reports it and never fetches it whole; this
module is the route that note names (the registry adapter_args.read plan: 'read only the selected z-slices ... HTTP range
requests'):
- header: the ledger gate data_engine.registry.ledger.assert_download_allowed('empiar_11464', <ref>) (approved row,
  unchanged terms, host on the entry's allowlist), one HEAD (the Content-Length must equal the ref's declared bytes; a
  redirect to another host is refused) and one range request for the 1024-byte MRC header. The header must agree with
  adapter_args.volume_shape / mode (data_engine.adapters.custom.empiar_11464.check_header: MRC2014 'MAP ', little-endian,
  int16, no extended header, file size = 1024 + nx * ny * nz * 2). Written to <raw>/slices/header.bin.
- fetch: for each section z of adapter_args.slices (0-based), exactly its bytes 1024 + z * S .. 1024 + (z + 1) * S - 1
  (S = nx * ny * 2) in CHUNK-byte range requests (fetchers._pinned_range: answered 206 by the ref's own host with exactly
  the requested bytes; 5xx and network errors retried, 429 waits), each request preceded by the ledger gate (registry and
  ledger re-read every GATE_REFRESH_S). At most MAX_WORKERS sections are read at a time. A section goes to
  <raw>/slices/<volume stem>_z<zzz>.i16 (raw little-endian int16, ny rows of nx samples, as stored) through a .part file
  that a rerun continues; a finished file is never requested again. HEAD before and after the run: a changed size, ETag
  or Last-Modified is flagged (the sections read may then mix two versions of the file). The raw budget
  (download.check_budget) is checked first. One summary line per run in <raw>/download_log.jsonl lists every section
  read (range, bytes, sha256), so no per-request log lives in the raw dir.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ENTRY = "empiar_11464"
MODULE = "data_engine.fetch_lists.empiar_11464_slices"
SLICE_DIR = "slices"
HEADER_FILE = "header.bin"
CHUNK = 16 << 20                             # bytes per range request
MAX_WORKERS = 2
GATE_REFRESH_S = 600


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def registered_ref(entries: dict | None = None) -> tuple[str, int]:
    """(url, declared bytes) of the entry's one download ref."""
    from data_engine.registry.ledger import load_entries
    entry = (entries if entries is not None else load_entries())[ENTRY]
    (ref,) = entry["source"]["download"]
    return str(ref["ref"]), int(ref["bytes"])


class Gate:
    """assert_download_allowed(ENTRY, url) before every request, the registry and ledger re-read every refresh_s."""

    def __init__(self, url: str, refresh_s: float = GATE_REFRESH_S, loader=None, check=None):
        from data_engine.registry import ledger as L
        self.url, self.refresh_s = url, refresh_s
        self.loader = loader or (lambda: (L.load_ledger(), L.load_entries()))
        self.check = check or L.assert_download_allowed
        self.lock, self.loaded, self.state = threading.Lock(), -1e18, None

    def __call__(self) -> None:
        with self.lock:
            if time.monotonic() - self.loaded > self.refresh_s:
                self.state = self.loader()
                self.loaded = time.monotonic()
            ledger, entries = self.state
        self.check(ENTRY, self.url, ledger, entries)


def slice_bytes(h: dict) -> int:
    return h["nx"] * h["ny"] * 2


def slice_range(h: dict, z: int) -> tuple[int, int]:
    """First and last byte of section z (0-based) in the stack."""
    from data_engine.adapters.custom.empiar_11464 import HEADER_BYTES
    if not 0 <= z < h["nz"]:
        raise ValueError(f"section {z} outside 0..{h['nz'] - 1}")
    s = slice_bytes(h)
    return HEADER_BYTES + z * s, HEADER_BYTES + (z + 1) * s - 1


def head(url: str, http_head=None) -> dict:
    from data_engine import fetchers
    return (http_head or fetchers.http_head)(url)


def fetch_header(raw: Path, args: dict, url: str, size: int, fetch, gate) -> dict:
    """Gate, header range request, header checks; writes <raw>/slices/header.bin. Returns the parsed header."""
    from data_engine.adapters.custom.empiar_11464 import HEADER_BYTES, check_header, parse_header
    gate()
    hdr = fetch(0, HEADER_BYTES - 1)
    h = parse_header(hdr)
    check_header(h, args, size)
    out = raw / SLICE_DIR / HEADER_FILE
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists() or out.read_bytes() != hdr:
        tmp = out.with_name(out.name + ".part")
        tmp.write_bytes(hdr)
        os.replace(tmp, out)
    return h


def fetch_slice(raw: Path, h: dict, stem: str, z: int, fetch, gate, chunk: int = CHUNK) -> dict:
    """Section z into <raw>/slices/<stem>_z<zzz>.i16 (resumable through its .part file); returns its log record."""
    from data_engine.adapters.custom.empiar_11464 import slice_name
    out = raw / SLICE_DIR / slice_name(stem, z)
    a, b = slice_range(h, z)
    want = b - a + 1
    if out.is_file() and out.stat().st_size == want:
        return {"slice": z, "file": out.name, "status": "already_on_disk", "bytes": want, "range": [a, b]}
    part = out.with_name(out.name + ".part")
    done = (part.stat().st_size // chunk) * chunk if part.exists() else 0
    with open(part, "r+b" if part.exists() else "wb") as f:
        f.truncate(done)
        f.seek(done)
        t0 = time.monotonic()
        pos = a + done
        while pos <= b:
            end = min(b, pos + chunk - 1)
            gate()                                   # no request for a URL the gate refuses
            data = fetch(pos, end)
            if len(data) != end - pos + 1:
                raise IOError(f"section {z}: {len(data)} bytes for range {pos}-{end}")
            f.write(data)
            pos = end + 1
    if part.stat().st_size != want:
        raise IOError(f"section {z}: {part.stat().st_size} bytes written, expected {want}")
    sha = hashlib.sha256()
    with open(part, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            sha.update(c)
    os.replace(part, out)
    return {"slice": z, "file": out.name, "status": "ok", "bytes": want, "range": [a, b], "resumed_from": done,
            "sha256": sha.hexdigest(), "seconds": round(time.monotonic() - t0, 1), "time": now()}


def fetch_slices(entry: dict, raw: Path, workers: int = MAX_WORKERS, fetch=None, http_head=None, gate=None,
                 budget=None, chunk: int = CHUNK) -> dict:
    """header + every section of adapter_args.slices (module docstring); appends one line to <raw>/download_log.jsonl
    and returns it. Raises after logging when a section failed."""
    from data_engine.adapters.custom.empiar_11464 import selected_slices, volume_stem
    from data_engine.fetchers import _pinned_range
    from data_engine.fetch_lists import reference_only as R
    from data_engine.guard import assert_not_quarantined
    assert_not_quarantined(raw)
    args = entry.get("adapter_args") or {}
    url, size = registered_ref({ENTRY: entry})
    gate = gate or Gate(url)
    gate()
    before = head(url, http_head)
    if before["bytes"] != size:
        raise SystemExit(f"{url}: {before['bytes']} bytes, registered {size}: not reading a different file")
    fetch = fetch or _pinned_range(url)
    h = fetch_header(raw, args, url, size, fetch, gate)
    stem, zs = volume_stem(args), selected_slices(args, h["nz"])
    need = sum(slice_bytes(h) for z in zs if not (raw / SLICE_DIR / f"{stem}_z{z:03d}.i16").is_file())
    if budget and need:
        budget(need / 1e9)
    records, errors = [], []
    lock = threading.Lock()

    def one(z: int) -> None:
        try:
            rec = fetch_slice(raw, h, stem, z, fetch, gate, chunk)
        except Exception as e:                       # logged; the rerun continues from the .part file
            rec = {"slice": z, "status": "error", "error": f"{type(e).__name__}: {str(e)[:200]}"}
        with lock:
            (records if rec["status"] != "error" else errors).append(rec)

    with ThreadPoolExecutor(max(1, min(MAX_WORKERS, workers))) as ex:
        list(ex.map(one, zs))
    after = head(url, http_head)
    flags = [] if (before["bytes"], before.get("etag"), before.get("last_modified")) == \
        (after["bytes"], after.get("etag"), after.get("last_modified")) else \
        [f"the object changed during the run (HEAD before {before}, after {after}): re-read the sections"]
    records.sort(key=lambda r: r["slice"])
    line = {"dataset_id": ENTRY, "group": raw.name, "event": "range_slices", "module": MODULE,
            "ref": url, "method": "http-range", "object": before, "header": {k: h[k] for k in ("nx", "ny", "nz", "mode")},
            "slices_planned": len(zs), "slices_on_disk": sum(1 for z in zs if (raw / SLICE_DIR /
                                                                                f"{stem}_z{z:03d}.i16").is_file()),
            "range_bytes_now": sum(r["bytes"] - r.get("resumed_from", 0) for r in records if r["status"] == "ok"),
            "files": records, "human_actions": [], "skipped": [], "flags": flags,
            "deferred": [f"section {r['slice']}: {r['error']} (rerun to resume)" for r in sorted(
                errors, key=lambda r: r["slice"])], "time": now()}
    R.log(raw, line)
    if errors:
        raise SystemExit(f"{len(errors)} section(s) failed (logged); rerun to resume")
    return line


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog=f"python -m {MODULE}", description=__doc__.splitlines()[0])
    ap.add_argument("action", choices=["header", "fetch"])
    ap.add_argument("--workers", type=int, default=MAX_WORKERS)
    a = ap.parse_args(argv)
    if not 1 <= a.workers <= MAX_WORKERS:
        ap.error(f"1-{MAX_WORKERS} workers")
    from data_engine.download import check_budget, raw_dir
    from data_engine.fetchers import _pinned_range
    from data_engine.guard import assert_dataset_not_excluded
    from data_engine.registry.ledger import assert_dataset_approved, load_entries
    entry = load_entries()[ENTRY]
    assert_dataset_not_excluded(entry["name"])
    assert_dataset_approved(ENTRY)
    raw = raw_dir(entry)
    if a.action == "header":
        url, size = registered_ref({ENTRY: entry})
        gate = Gate(url)
        gate()
        h = head(url)
        if h["bytes"] != size:
            raise SystemExit(f"{url}: {h['bytes']} bytes, registered {size}: not reading a different file")
        print(json.dumps({"object": h, "header": fetch_header(raw, entry.get("adapter_args") or {}, url, size,
                                                                _pinned_range(url), gate)}, indent=1))
        return 0
    line = fetch_slices(entry, raw, a.workers, budget=lambda gb: check_budget(gb))
    print(json.dumps({k: v for k, v in line.items() if k != "files"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
