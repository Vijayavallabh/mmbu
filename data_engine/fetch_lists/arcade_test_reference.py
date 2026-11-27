"""Receive the ARCADE official test FRAMES into a reference-only folder for the reference set arcade_test (hash only,
never trained on; docs/compliance.md section 4, user approval 2026-11-26).

  uv run python -m data_engine.fetch_lists.arcade_test_reference --list             # central directory only
  uv run python -m data_engine.fetch_lists.arcade_test_reference                    # fetch the 600 frames (resumable)
  uv run python -m data_engine.fetch_lists.arcade_test_reference --confirm-deleted  # after the deletion by hand

arcade.zip (Zenodo record 10390295; registry arcade_syntax and arcade_stenosis, download_group arcade) holds the official
test folders of both objectives, arcade/{syntax,stenosis}/test/ (300 PNG frames + test.json each). The objectives share
re-exported frames (arcade_syntax split.notes), so a training frame of one objective can be a test frame of the other;
with the test frames hashed as a reference set (data_engine.decontam.build_reference_hashes kind 'images', staged by
data_engine/decontam/stage_arcade_test.py), build_shards' dedup drops such training frames.

Route, with the range helpers of the train/val fetch (fetch_config arcade.extract; data_engine.fetchers):
  1. the ledger gate assert_download_allowed('arcade_syntax', <the one registered ref>), then a HEAD size check against
     the registered bytes;
  2. the central directory only (range requests on the end records and the directory: names, sizes, offsets, CRCs; no
     member data). The layout is checked by arcade_members.select (raises on drift; frames 1..300 per test folder);
  3. exactly the 600 test FRAMES arcade/<objective>/test/images/<n>.png are streamed by fetchers.remote_zip_members
     (CRC-checked; one worker, 16 MB primed runs of byte-adjacent listed members, as fetch_config arcade.extract): no
     byte of either test.json, of any train or val member or of any other member is requested;
  4. they are written to REF_DIR/<member name>. REF_DIR is outside the arcade adapter's root (raw/arcade/arcade/
     <objective>/{train,val}), so no adapter path reads them. The fetch state (member, bytes, crc32) is kept inside
     REF_DIR and goes with the frames, which are deleted by hand (literal paths) once the reference .npz is written and
     checked; --confirm-deleted then checks that no file is left below REF_DIR and that the raw fingerprint of the group
     equals the compact caches' again (the frames change it while they are on disk);
  5. every run appends one line to raw/arcade/download_log.jsonl.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

from data_engine.fetch_lists import arcade_members as members

SET_NAME = "arcade_test"
ENTRY = members.ENTRY                    # 'arcade_syntax'; arcade_stenosis carries the same single ref
ENTRIES = ("arcade_syntax", "arcade_stenosis")
GROUP_DIR = Path("/home/prachh/work/mmbu/raw/arcade")
REF_DIR = GROUP_DIR / "_reference_only" / SET_NAME
STATE = ".fetch_state.json"              # fetchers.remote_zip_members state, inside REF_DIR (deleted with the frames)
TEST_FRAME = re.compile(r"^arcade/(?P<obj>syntax|stenosis)/test/images/(?P<n>[1-9]\d*)\.png$")
FRAME_GLOB = "arcade/*/test/images/*.png"     # the frames below REF_DIR (the build_reference_hashes 'images' glob)
PRIME_BYTES = 16 << 20                   # fetch_config arcade.extract.range_prime_bytes
MODULE = "data_engine.fetch_lists.arcade_test_reference"
PURPOSE = (f"reference-only: {SET_NAME} (docs/compliance.md section 4, user approval 2026-11-26): the official test "
           "frames of both objectives, hashed as a reference set, then deleted; never trained on")
RULE = "arcade/{syntax,stenosis}/test/images/<n>.png only; no test.json, no train or val member"


def test_frames(names: list[str]) -> list[str]:
    """The 600 test FRAME members (sorted) among the archive's member names. The whole layout is checked first
    (arcade_members.select raises on a member outside it or on missing / extra frames in any folder); test.json and
    every train / val member are never selected."""
    members.select(names)
    out = sorted(n for n in names if TEST_FRAME.match(n))
    per = dict(Counter(TEST_FRAME.match(n)["obj"] for n in out))
    want = {obj: members.EXPECTED["test"] for obj in members.OBJECTIVES}
    if per != want:
        raise ValueError(f"test frames per objective {per}, expected {want}")
    return out


def registered_ref(entries: dict | None = None) -> tuple[str, int]:
    """(url, bytes) of the entry's one registered download ref."""
    from data_engine.registry.ledger import load_entries
    entry = (entries if entries is not None else load_entries())[ENTRY]
    (ref,) = entry["source"]["download"]
    return str(ref["ref"]), int(ref["bytes"])


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _log(group_dir: Path, line: dict) -> None:
    group_dir.mkdir(parents=True, exist_ok=True)
    with open(group_dir / "download_log.jsonl", "a") as f:
        f.write(json.dumps(line) + "\n")


def listing(fetch=None, size: int | None = None) -> dict:
    """Ledger gate, size check and central directory (no member data): {url, size, frames, counts, compressed_bytes}."""
    from data_engine.fetchers import _http_size, _pinned_range, _RangeFile
    from data_engine.registry.ledger import assert_download_allowed
    url, registered = registered_ref()
    assert_download_allowed(ENTRY, url)
    size = _http_size(url) if size is None else int(size)
    if size != registered:
        raise SystemExit(f"{url}: {size} bytes, registered {registered}: not reading a different file")
    with zipfile.ZipFile(_RangeFile(size, fetch or _pinned_range(url))) as z:
        infos = z.infolist()
    frames = test_frames([i.filename for i in infos])
    csize = {i.filename: i.compress_size for i in infos}
    return {"url": url, "size": size, "frames": frames,
            "counts": dict(Counter(TEST_FRAME.match(n)["obj"] for n in frames)),
            "compressed_bytes": sum(csize[n] for n in frames), "archive_members": len(infos)}


def frames_on_disk(ref_dir: Path = REF_DIR) -> list[str]:
    """Member names of the frames below ref_dir."""
    return sorted(p.relative_to(ref_dir).as_posix() for p in ref_dir.glob(FRAME_GLOB) if p.is_file())


def fetch_frames(ref_dir: Path = REF_DIR, group_dir: Path = GROUP_DIR, fetch=None, size: int | None = None,
                 check_disk: bool = True) -> dict:
    """Stream the 600 test frames into ref_dir (resumable: a frame in the fetch state is not requested again) and
    append the run to group_dir/download_log.jsonl. Returns the log line; raises if a frame is missing afterwards."""
    from data_engine.fetchers import _pinned_range, _throttled_budget, remote_zip_members
    from data_engine.guard import assert_not_quarantined
    assert_not_quarantined(ref_dir)
    lst = listing(fetch, size)
    budget = None
    if check_disk:
        from data_engine.download import check_budget
        budget = _throttled_budget(lambda gb: check_budget(gb))
    rec = remote_zip_members(lst["url"], lst["frames"], ref_dir, ref_dir / STATE, budget,
                             fetch=fetch or _pinned_range(lst["url"]), size=lst["size"], workers=1,
                             prime_bytes=PRIME_BYTES)
    on_disk = frames_on_disk(ref_dir)
    line = {"dataset_id": ENTRY, "group": group_dir.name, "event": "reference_only_fetch", "purpose": PURPOSE,
            "module": MODULE, "dest": str(ref_dir), "rule": RULE, "frames_listed": len(lst["frames"]),
            "counts": lst["counts"], "compressed_bytes_listed": lst["compressed_bytes"], "frames_on_disk": len(on_disk),
            "names_sha256": hashlib.sha256("\n".join(lst["frames"]).encode()).hexdigest(), "files": [rec],
            "range_bytes": rec["bytes"], "human_actions": [], "skipped": [], "flags": [], "deferred": [], "time": _now()}
    _log(group_dir, line)
    if on_disk != lst["frames"]:
        raise SystemExit(f"{len(set(lst['frames']) - set(on_disk))} listed frames missing below {ref_dir} "
                         f"({len(set(on_disk) - set(lst['frames']))} unexpected); rerun to resume")
    return line


def confirm_deleted(ref_dir: Path = REF_DIR, group_dir: Path = GROUP_DIR, entries: tuple[str, ...] = ENTRIES) -> dict:
    """After the deletion by hand: no file may be left below ref_dir (frames or fetch state), and the group's raw
    fingerprint should equal the compact caches' again. Logged either way; raises when a file is left."""
    from data_engine.adapters.core import compact_root, raw_fingerprint
    left = [os.path.join(d, f) for d, _, fs in os.walk(ref_dir) for f in fs] if ref_dir.exists() else []
    fp = raw_fingerprint(group_dir)
    caches = {}
    for eid in entries:
        mf = compact_root() / eid / "manifest.json"
        caches[eid] = (json.loads(mf.read_text()).get("raw_fingerprint") == fp) if mf.exists() else None
    line = {"dataset_id": ENTRY, "group": group_dir.name, "module": MODULE, "purpose": PURPOSE, "dest": str(ref_dir),
            "event": "reference_only_deleted" if not left else "reference_only_files_left", "files_left": len(left),
            "raw_fingerprint": fp, "compact_raw_fingerprint_match": caches, "time": _now()}
    _log(group_dir, line)
    if left:
        raise SystemExit(f"{len(left)} file(s) left below {ref_dir}, e.g. {left[:2]}")
    return line


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--list", action="store_true", help="central directory only: counts and bytes, no member data")
    g.add_argument("--confirm-deleted", action="store_true", help="after the deletion by hand: nothing left in REF_DIR")
    a = ap.parse_args(argv)
    if a.confirm_deleted:
        print(json.dumps(confirm_deleted()))
        return 0
    if a.list:
        lst = listing()
        line = {"dataset_id": ENTRY, "group": GROUP_DIR.name, "event": "reference_only_listing", "purpose": PURPOSE,
                "module": MODULE, "rule": RULE, "frames_listed": len(lst["frames"]), "counts": lst["counts"],
                "compressed_bytes_listed": lst["compressed_bytes"], "archive_members": lst["archive_members"],
                "names_sha256": hashlib.sha256("\n".join(lst["frames"]).encode()).hexdigest(), "time": _now()}
        _log(GROUP_DIR, line)
        print(json.dumps(line))
        return 0
    line = fetch_frames()
    print(json.dumps({k: v for k, v in line.items() if k not in ("human_actions", "skipped", "flags", "deferred")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
