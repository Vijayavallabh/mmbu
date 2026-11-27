"""Shared steps of the reference-only receivers (data_engine/fetch_lists/arcade_test_reference.py,
idrid_test_reference.py): the official test images of a training dataset are received alone into
raw/<group>/_reference_only/<set>/ (a folder no adapter path covers), hashed as a reference set
(data_engine.decontam.build_reference_hashes kind 'images', staged by data_engine/decontam/stage_<set>.py), then deleted
by hand (literal paths); confirm_deleted records that none is left. Every run appends one line to the group's
download_log.jsonl.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def log(group_dir: Path, line: dict) -> None:
    """Append one json line to group_dir/download_log.jsonl."""
    group_dir.mkdir(parents=True, exist_ok=True)
    with open(group_dir / "download_log.jsonl", "a") as f:
        f.write(json.dumps(line) + "\n")


def log_lines(group_dir: Path) -> list[dict]:
    """The json lines of group_dir/download_log.jsonl (unparsable lines skipped)."""
    path = group_dir / "download_log.jsonl"
    out = []
    for ln in (path.read_text().splitlines() if path.exists() else []):
        try:
            out.append(json.loads(ln))
        except json.JSONDecodeError:
            continue
    return out


def last_event(group_dir: Path, module: str, event: str) -> dict | None:
    """The group's last download_log line of `event` written by `module`, or None."""
    return next((ln for ln in reversed(log_lines(group_dir)) if ln.get("module") == module and ln.get("event") == event),
                None)


def images_on_disk(ref_dir: Path, glob: str) -> list[str]:
    """Paths (posix, sorted) below ref_dir of the files matching glob."""
    return sorted(p.relative_to(ref_dir).as_posix() for p in ref_dir.glob(glob) if p.is_file())


def files_left(ref_dir: Path) -> list[str]:
    """Every file below ref_dir (none when it does not exist)."""
    return [os.path.join(d, f) for d, _, fs in os.walk(ref_dir) for f in fs] if ref_dir.exists() else []


def confirm_deleted(ref_dir: Path, group_dir: Path, entries: tuple[str, ...], dataset_id: str, module: str,
                    purpose: str) -> dict:
    """After the deletion by hand: no file may be left below ref_dir (images or receiver state), and the group's raw
    fingerprint should equal the compact caches' of `entries` again (the images change it while they are on disk; None:
    no cache). Logged either way; raises when a file is left."""
    from data_engine.adapters.core import compact_root, raw_fingerprint
    left = files_left(ref_dir)
    fp = raw_fingerprint(group_dir)
    caches = {}
    for eid in entries:
        mf = compact_root() / eid / "manifest.json"
        caches[eid] = (json.loads(mf.read_text()).get("raw_fingerprint") == fp) if mf.exists() else None
    line = {"dataset_id": dataset_id, "group": group_dir.name, "module": module, "purpose": purpose,
            "dest": str(ref_dir), "event": "reference_only_deleted" if not left else "reference_only_files_left",
            "files_left": len(left), "raw_fingerprint": fp, "compact_raw_fingerprint_match": caches, "time": now()}
    log(group_dir, line)
    if left:
        raise SystemExit(f"{len(left)} file(s) left below {ref_dir}, e.g. {left[:2]}")
    return line
