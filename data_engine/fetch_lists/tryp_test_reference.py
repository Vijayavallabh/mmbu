"""Receive the Tryp official TEST frames into a reference-only folder for the reference set tryp_test (hash only, never
trained on; docs/compliance.md section 4, the Tryp line of 2026-12-06, user approval; user ruling of 2026-12-04 'Hash test
frames'). Runs only after the ledger stamps of BOTH Tryp entries (tryp_trypanosome_dic and tryp_trypanosome_phase): the
gate refuses before any network use while either row is not approved.

  uv run python -m data_engine.fetch_lists.tryp_test_reference --plan             # dry run: gate, route, state; no network
  uv run python -m data_engine.fetch_lists.tryp_test_reference --list             # central directory only
  uv run python -m data_engine.fetch_lists.tryp_test_reference                    # fetch the 612 test frames (resumable)
  uv run python -m data_engine.fetch_lists.tryp_test_reference --confirm-deleted  # nothing left below REF_DIR

Tryp.zip (figshare 22825787 v1, file 42415056; registry tryp_trypanosome_dic and tryp_trypanosome_phase, download_group
tryp) packs the official train / validation / test partitions, split by frame, not by video: 85 of the 88 training
videos also give frames to the test partition, so a training frame can be a near-copy of a test frame. With the 612 test
frames hashed as a reference set (data_engine.decontam.build_reference_hashes kind 'images', staged by
data_engine/decontam/stage_tryp_test.py), build_shards' dedup drops every training frame of either entry that matches
one; both entries keep their training_hold until that dedup has run. The test frames cannot be told apart by microscope
before they are read (frame size), so the set holds all 612 and serves both entries.

Route, with the range helpers of the training fetch (fetch_config tryp; data_engine.fetchers):
  1. the ledger gate: assert_download_allowed for BOTH entries on their one registered ref (the same Tryp.zip URL and
     bytes in each), before any network use;
  2. the file's size from a one-byte range request through figshare's signed storage redirect
     (fetchers.figshare_file_source; no other redirect is followed), checked against the registered bytes;
  3. the central directory only (range requests on the end records and the directory: names, sizes, offsets, CRCs; no
     member data). The training layout is checked by tryp_members.select (raises on drift), and the test partition
     Tryp/positive_images/test/ must hold exactly the 612 frames images/positive_video_<NNN>_<frame>.jpg, a label file
     labels/<frame>.txt for each, and test.json; any other member there, a frame without its label file (or the
     reverse), a duplicate name or an encrypted member raises;
  4. exactly the 612 test FRAMES are streamed by fetchers.remote_zip_members (CRC-checked; one worker and 16 MB primed
     runs of byte-adjacent listed members): no byte of a label file, of test.json, of a training, validation, negative or
     video member, or of any other member is requested;
  5. they are written to REF_DIR/<member name>. REF_DIR = raw/tryp/_reference_only/tryp_test lies outside every adapter
     path: the tryp adapter reads raw/Tryp/positive_images/train only and refuses raw/Tryp/positive_images/test and
     raw/_downloads/Tryp/positive_images/test (adapter_args.never_open), neither of which this module writes. The fetch
     state (member, bytes, crc32) is kept inside REF_DIR and goes with the frames;
  6. every run appends one line to raw/tryp/download_log.jsonl. The fetch line lists the frame names (names only), so the
     stager knows the expected opaque ids after the frames are deleted (received_names).
The set is built from SPEC by data_engine/decontam/stage_tryp_test.py (build, check, overlap, left, sample) into the
staging folder; its `delete` step removes exactly the received frames and the fetch state (literal paths from the fetch
line; any other file below REF_DIR stops it before anything is removed) once the staged npz equals a re-hash of every
frame on disk, then records confirm_deleted. The coordinator installs the npz into reference_hashes/ and registers SPEC in
build_reference_hashes.TEST_SPLIT_SETS (ENTRY_CODE) only once the npz is installed: build_shards, build_msv and
train.prepare_data refuse to start while a registered set has no npz.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

from data_engine.fetch_lists import reference_only as R
from data_engine.fetch_lists import tryp_members as members
from data_engine.guard import ComplianceError

SET_NAME = "tryp_test"
ENTRY = "tryp_trypanosome_dic"           # the registry id of the TEST_SPLIT_SETS spec (both entries share the archive)
ENTRIES = ("tryp_trypanosome_dic", "tryp_trypanosome_phase")
GROUP_DIR = Path("/home/prachh/work/mmbu/raw/tryp")
REF_DIR = GROUP_DIR / "_reference_only" / SET_NAME
STATE = ".fetch_state.json"              # fetchers.remote_zip_members state, inside REF_DIR (deleted with the frames)
TEST = "Tryp/positive_images/test/"
TEST_IMAGE = re.compile(r"^Tryp/positive_images/test/images/(?P<frame>(?P<video>positive_video_\d{3})_\d{4,8})\.jpg$")
TEST_LABEL = re.compile(r"^Tryp/positive_images/test/labels/(?P<frame>positive_video_\d{3}_\d{4,8})\.txt$")
TEST_JSON = TEST + "test.json"
IMAGE_GLOB = "Tryp/positive_images/test/images/*.jpg"   # the frames below REF_DIR (the builder's 'images' glob)
EXPECTED_IMAGES = 612                    # paper Table 2; central directory read 2026-12-04 (612 images, 612 labels)
SPEC = ("images", ENTRY, str(REF_DIR), IMAGE_GLOB)
ENTRY_CODE = (f'    "{SET_NAME}": ("images", "{ENTRY}",\n'
              f'                  "{REF_DIR}",\n'
              f'                  "{IMAGE_GLOB}"),')
PRIME_BYTES = 16 << 20                   # primed runs of byte-adjacent listed members (fetchers.remote_zip_members)
MODULE = "data_engine.fetch_lists.tryp_test_reference"
APPROVAL = "user approval 2026-12-06 (docs/compliance.md section 4; user ruling 2026-12-04 'Hash test frames')"
PURPOSE = (f"reference-only: {SET_NAME} ({APPROVAL}): the official test frames, hashed as a reference set, then "
           "deleted; never trained on")
RULE = ("Tryp/positive_images/test/images/positive_video_<NNN>_<frame>.jpg only; never a label file, test.json, or a "
        "train, validation, negative or video member")
STAMP_BATCH = "docs/ledger_decisions/2026-12-07a.json"


def names_sha256(names: list[str]) -> str:
    """sha256 of the sorted names joined by newlines."""
    return hashlib.sha256("\n".join(sorted(names)).encode()).hexdigest()


def test_images(names: list[str]) -> list[str]:
    """The test FRAME members (sorted) among the archive's member names. The training layout is checked first
    (tryp_members.select raises on drift); in the test partition only the frames, their label files and test.json may
    exist, one label file per frame and EXPECTED_IMAGES frames, or ValueError. Label files and test.json are never
    selected."""
    members.select(names)
    test = [n for n in names if n.startswith(TEST) and not n.endswith("/")]
    dup = [n for n, k in Counter(test).items() if k > 1]
    if dup:
        raise ValueError(f"{len(dup)} duplicate test-partition member name(s), e.g. {dup[:2]}")
    frames, labels, has_json = {}, set(), False
    for n in test:
        m_i, m_l = TEST_IMAGE.match(n), TEST_LABEL.match(n)
        if m_i:
            frames[m_i["frame"]] = n
        elif m_l:
            labels.add(m_l["frame"])
        elif n == TEST_JSON:
            has_json = True
        else:
            raise ValueError(f"unexpected test-partition member {n!r}")
    if len(frames) != EXPECTED_IMAGES or set(frames) != labels or not has_json:
        raise ValueError(f"test partition: {len(frames)} frames (expected {EXPECTED_IMAGES}), {len(labels)} label "
                         f"files, {len(set(frames) ^ labels)} frame / label mismatches, test.json "
                         f"{'present' if has_json else 'missing'}")
    return sorted(frames.values())


def tryp_entries() -> dict[str, dict]:
    """The two Tryp registry entries, read from their own YAML files only (the gate needs no other entry)."""
    import yaml

    from data_engine.registry.ledger import DATASETS
    out = {}
    for eid in ENTRIES:
        e = yaml.safe_load((DATASETS / f"{eid}.yaml").read_text())
        if e.get("id") != eid:
            raise ValueError(f"{DATASETS / f'{eid}.yaml'} holds id {e.get('id')!r}")
        out[eid] = e
    return out


def registered_ref(entries: dict | None = None) -> tuple[str, int]:
    """(url, bytes) of the one registered download ref, which both Tryp entries must carry identically."""
    entries = tryp_entries() if entries is None else entries
    refs = set()
    for eid in ENTRIES:
        (ref,) = entries[eid]["source"]["download"]
        refs.add((str(ref["ref"]), int(ref["bytes"])))
    if len(refs) != 1:
        raise ValueError(f"the Tryp entries register different download refs {sorted(refs)}")
    return refs.pop()


def gate_status(url: str, ledger: dict | None = None, entries: dict | None = None) -> dict[str, str | None]:
    """{entry: None when its ledger row allows the download of url, else the gate's reason}. Reads the ledger and the
    two registry entries only."""
    from data_engine.registry import ledger as L
    ledger = L.load_ledger() if ledger is None else ledger
    entries = tryp_entries() if entries is None else entries
    out = {}
    for eid in ENTRIES:
        try:
            L.assert_download_allowed(eid, url, ledger, entries)
            out[eid] = None
        except ComplianceError as e:
            out[eid] = str(e)
    return out


def gate(url: str, ledger: dict | None = None, entries: dict | None = None) -> None:
    """The ledger gate of both Tryp entries (raises ComplianceError, naming every row that is not approved)."""
    refused = {eid: why for eid, why in gate_status(url, ledger, entries).items() if why}
    if refused:
        raise ComplianceError(
            f"{SET_NAME}: refused before any network use: both Tryp ledger rows must be approved, and "
            + "; ".join(refused.values()) + ". Ledger stamps are human-only (a person runs tools/stamp_ledger_rows.py "
            f"--batch {STAMP_BATCH} --write); nothing was fetched")


def source(url: str, fetch=None, size: int | None = None) -> tuple:
    """(fetch, size) of Tryp.zip: the given ones, else figshare_file_source (a one-byte range request through the
    signed storage redirect; the only network use before the central directory)."""
    if fetch is None or size is None:
        from data_engine.fetchers import figshare_file_source
        f, total = figshare_file_source(url)
        fetch, size = fetch or f, total if size is None else size
    return fetch, int(size)


def listing(fetch=None, size: int | None = None, ledger: dict | None = None, entries: dict | None = None) -> dict:
    """Ledger gate, size check and central directory (no member data): {url, size, images, videos, compressed_bytes,
    bytes, archive_members, fetch}."""
    from data_engine.fetchers import _RangeFile
    url, registered = registered_ref(entries)
    gate(url, ledger, entries)
    fetch, size = source(url, fetch, size)
    if size != registered:
        raise SystemExit(f"{url}: {size} bytes, registered {registered}: not reading a different file")
    with zipfile.ZipFile(_RangeFile(size, fetch)) as z:
        infos = z.infolist()
    enc = [i.filename for i in infos if i.flag_bits & 1]
    if enc:
        raise ValueError(f"{len(enc)} encrypted member(s), e.g. {enc[:2]}")
    images = test_images([i.filename for i in infos])
    by = {i.filename: i for i in infos}
    return {"url": url, "size": size, "images": images,
            "videos": len({TEST_IMAGE.match(n)["video"] for n in images}),
            "compressed_bytes": sum(by[n].compress_size for n in images), "bytes": sum(by[n].file_size for n in images),
            "archive_members": len(infos), "fetch": fetch}


def images_on_disk(ref_dir: Path = REF_DIR) -> list[str]:
    """Member names of the frames below ref_dir."""
    return R.images_on_disk(ref_dir, IMAGE_GLOB)


def installed(out_dir: Path | None = None) -> bool:
    """Whether tryp_test.npz is already in the live reference folder (then nothing is fetched again)."""
    from data_engine.decontam.build_reference_hashes import OUT_DIR
    return (Path(out_dir or OUT_DIR) / f"{SET_NAME}.npz").exists()


def fetch_images(ref_dir: Path = REF_DIR, group_dir: Path = GROUP_DIR, fetch=None, size: int | None = None,
                 check_disk: bool = True, ledger: dict | None = None, entries: dict | None = None,
                 out_dir: Path | None = None) -> dict:
    """Stream the 612 test frames into ref_dir (resumable: a frame in the fetch state is not requested again) and append
    the run to group_dir/download_log.jsonl. Returns the log line; raises if a frame is missing afterwards."""
    from data_engine.fetchers import _throttled_budget, remote_zip_members
    from data_engine.guard import assert_not_quarantined
    assert_not_quarantined(ref_dir)
    if installed(out_dir):
        raise SystemExit(f"{SET_NAME}.npz is installed already: the test frames are not fetched again")
    lst = listing(fetch, size, ledger, entries)
    budget = None
    if check_disk:
        from data_engine.download import check_budget
        budget = _throttled_budget(lambda gb: check_budget(gb))
    rec = remote_zip_members(lst["url"], lst["images"], ref_dir, ref_dir / STATE, budget, fetch=lst["fetch"],
                             size=lst["size"], workers=1, prime_bytes=PRIME_BYTES)
    on_disk = images_on_disk(ref_dir)
    line = {"dataset_id": ENTRY, "entries": list(ENTRIES), "group": group_dir.name, "event": "reference_only_fetch",
            "purpose": PURPOSE, "approval": APPROVAL, "module": MODULE, "dest": str(ref_dir), "rule": RULE,
            "images_listed": len(lst["images"]), "videos": lst["videos"],
            "compressed_bytes_listed": lst["compressed_bytes"],
            "bytes_listed": lst["bytes"], "archive_members": lst["archive_members"], "images_on_disk": len(on_disk),
            "names_count": len(lst["images"]), "names_sha256": names_sha256(lst["images"]), "names": lst["images"],
            "files": [rec], "range_bytes": rec["bytes"], "human_actions": [], "skipped": [], "flags": [],
            "deferred": [], "time": R.now()}
    R.log(group_dir, line)
    if on_disk != lst["images"]:
        raise SystemExit(f"{len(set(lst['images']) - set(on_disk))} listed frames missing below {ref_dir} "
                         f"({len(set(on_disk) - set(lst['images']))} unexpected); rerun to resume")
    return line


def received_line(group_dir: Path = GROUP_DIR) -> dict:
    """The last fetch line this module logged (raises when none is logged or its names disagree with its digest)."""
    line = R.last_event(group_dir, MODULE, "reference_only_fetch")
    if line is None:
        raise SystemExit(f"no {SET_NAME} fetch is logged in {group_dir / 'download_log.jsonl'}: fetch the frames first")
    names = list(line.get("names") or [])
    if (len(names) != line.get("names_count") or names_sha256(names) != line.get("names_sha256")
            or len(names) != EXPECTED_IMAGES or not all(TEST_IMAGE.match(n) for n in names)):
        raise SystemExit(f"{group_dir / 'download_log.jsonl'}: the logged {SET_NAME} fetch's names disagree with its "
                         f"names_count / names_sha256 or with the test-frame rule")
    return line


def received_names(group_dir: Path = GROUP_DIR) -> list[str]:
    """The test frames' member names (sorted), as the last fetch line lists them."""
    return sorted(received_line(group_dir)["names"])


def delete_received(ref_dir: Path, names: list[str]) -> dict:
    """Delete exactly the received frames (literal paths ref_dir/<name>), their .part leftovers and the fetch state, then
    the empty folders below ref_dir and ref_dir itself. Any other file below ref_dir stops it before anything is removed.
    Called by stage_tryp_test delete only after the staged npz matched a re-hash of every frame."""
    allowed = {ref_dir / n for n in names} | {ref_dir / f"{n}.part" for n in names}
    allowed |= {ref_dir / STATE, ref_dir / f"{STATE}.tmp"}
    left = [Path(p) for p in R.files_left(ref_dir)]
    odd = sorted(str(p) for p in left if p not in allowed)
    if odd:
        raise SystemExit(f"{len(odd)} unexpected file(s) below {ref_dir}, e.g. {odd[:2]}: nothing was deleted")
    removed = 0
    for p in sorted(set(left)):
        p.unlink()
        removed += 1
    for d in sorted((p for p in ref_dir.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
        d.rmdir()                                         # empty by now; rmdir refuses a non-empty folder
    if ref_dir.exists():
        ref_dir.rmdir()
    return {"files_removed": removed, "frames": sum(1 for p in left if p.suffix == ".jpg")}


def confirm_deleted(ref_dir: Path = REF_DIR, group_dir: Path = GROUP_DIR, entries: tuple[str, ...] = ENTRIES) -> dict:
    """No file may be left below ref_dir (frames or fetch state), and the group's raw fingerprint should equal the compact
    caches' of both entries again (reference_only.confirm_deleted). Logged either way; raises when a file is left."""
    return R.confirm_deleted(ref_dir, group_dir, entries, ENTRY, MODULE, PURPOSE)


def plan(ledger: dict | None = None, entries: dict | None = None, ref_dir: Path = REF_DIR,
         group_dir: Path = GROUP_DIR, out_dir: Path | None = None, staging: Path | None = None) -> dict:
    """Dry run (no network, no image read): the gate of both rows, the route, what is on disk and the next step."""
    from data_engine.decontam.build_reference_hashes import OUT_DIR, TEST_SPLIT_SETS
    from data_engine.decontam.staging import STAGING
    url, registered = registered_ref(entries)
    status = gate_status(url, ledger, entries)
    blocked = {eid: why for eid, why in status.items() if why}
    on_disk = images_on_disk(ref_dir) if ref_dir.exists() else []
    fetched = R.last_event(group_dir, MODULE, "reference_only_fetch")
    staged = Path(staging or STAGING) / f"{SET_NAME}.npz"
    live = Path(out_dir or OUT_DIR) / f"{SET_NAME}.npz"
    gone = R.last_event(group_dir, MODULE, "reference_only_deleted")
    if blocked:
        nxt = (f"REFUSED until a person stamps both Tryp ledger rows (tools/stamp_ledger_rows.py --batch {STAMP_BATCH} "
               "--write); every step that touches the archive refuses before any network use")
    elif live.exists() and SET_NAME in TEST_SPLIT_SETS:
        nxt = ("done: tryp_test is installed and registered; run the dedup of both entries, then lift their "
               "training_hold")
    elif live.exists():
        nxt = "add ENTRY_CODE to build_reference_hashes.TEST_SPLIT_SETS (the npz is installed)"
    elif gone and not on_disk and staged.exists():
        nxt = "install the staged npz into reference_hashes/, then add ENTRY_CODE to TEST_SPLIT_SETS"
    elif not fetched or len(on_disk) < EXPECTED_IMAGES:
        nxt = f"uv run python -m {MODULE}   (fetch the {EXPECTED_IMAGES} test frames; resumable)"
    elif not staged.exists():
        nxt = "uv run python -m data_engine.decontam.stage_tryp_test build"
    else:
        nxt = ("uv run python -m data_engine.decontam.stage_tryp_test check / overlap / sample, then ... delete "
               "(removes the frames after an exact re-hash) and install")
    return {"set": SET_NAME, "entries": list(ENTRIES), "archive": url, "archive_bytes": registered,
            "gate": {eid: ("approved" if why is None else why) for eid, why in status.items()},
            "blocked": bool(blocked), "rule": RULE, "dest": str(ref_dir), "frames_expected": EXPECTED_IMAGES,
            "frames_on_disk": len(on_disk), "fetch_logged": bool(fetched), "staged_npz": staged.exists(),
            "installed_npz": live.exists(), "registered": SET_NAME in TEST_SPLIT_SETS, "deletion_logged": bool(gone),
            "spec": list(SPEC), "next": nxt,
            "steps": [f"uv run python -m {MODULE} --list", f"uv run python -m {MODULE}",
                      "uv run python -m data_engine.decontam.stage_tryp_test build",
                      "uv run python -m data_engine.decontam.stage_tryp_test check",
                      "uv run python -m data_engine.decontam.stage_tryp_test overlap",
                      "uv run python -m data_engine.decontam.stage_tryp_test sample",
                      "uv run python -m data_engine.decontam.stage_tryp_test delete",
                      "install STAGING/tryp_test.npz into reference_hashes/, then add ENTRY_CODE to TEST_SPLIT_SETS",
                      "uv run python -m data_engine.decontam.stage_tryp_test left",
                      "dedup of both Tryp entries (build_shards), then lift both training_hold blocks"]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--plan", action="store_true", help="dry run: gate of both rows, route and state; no network use")
    g.add_argument("--list", action="store_true", help="central directory only: counts and bytes, no member data")
    g.add_argument("--confirm-deleted", action="store_true", help="nothing left below REF_DIR (logged either way)")
    a = ap.parse_args(argv)
    try:
        if a.plan:
            print(json.dumps(plan(), indent=1))
            return 0
        if a.confirm_deleted:
            print(json.dumps(confirm_deleted()))
            return 0
        if a.list:
            lst = listing()
            line = {"dataset_id": ENTRY, "entries": list(ENTRIES), "group": GROUP_DIR.name,
                    "event": "reference_only_listing", "purpose": PURPOSE, "approval": APPROVAL, "module": MODULE,
                    "rule": RULE, "images_listed": len(lst["images"]), "videos": lst["videos"],
                    "compressed_bytes_listed": lst["compressed_bytes"], "bytes_listed": lst["bytes"],
                    "archive_members": lst["archive_members"], "names_sha256": names_sha256(lst["images"]),
                    "time": R.now()}
            R.log(GROUP_DIR, line)
            print(json.dumps(line))
            return 0
        line = fetch_images()
    except ComplianceError as e:                          # reported and the run stops (exit 2); never ignored
        print(f"refused: {e}", file=sys.stderr)
        return 2
    print(json.dumps({k: v for k, v in line.items() if k not in ("names", "human_actions", "skipped", "flags",
                                                                 "deferred")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
