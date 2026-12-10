"""Receive the Tang 2019 official HOLD-OUT tiles into a reference-only folder for the reference set tang2019_test (hash
only, never trained on; user ruling of 2026-12-04 'Exclude 2 slides + hash'; docs/compliance.md section 4 proposal of
2026-12-05). Runs only after the ledger stamp of tang2019_amyloid_plaques (the ledger gate refuses it before).

  uv run python -m data_engine.fetch_lists.tang2019_test_reference --list             # central directory only
  uv run python -m data_engine.fetch_lists.tang2019_test_reference                    # fetch the 10,873 tiles (resumable)
  uv run python -m data_engine.fetch_lists.tang2019_test_reference --confirm-deleted  # after the deletion by hand

Once reference_hashes/tang2019_test.npz is installed (it was on 2026-12-10), the fetch is refused before any network use,
as the Tryp receiver's is (installed): the hold-out tiles are never fetched again.

Tiles.zip (Zenodo record 1470797; registry tang2019_amyloid_plaques, download_group tang2019_plaques) packs the tiles of
the official training, validation and hold-out test sets. The hold-out set (Phase III, 10 WSIs) is the release's only
tiled hold-out set: its CERAD-like hold-out (Dataset 3, 20 WSIs) 'was color-normalized but not segmented', and the Wong
2022 slides that match it are excluded by slide id instead (wong2022_amyloid_consensus training_exclude). Tang and Wong
come from one lab and one brain bank, so with the hold-out tiles hashed as a reference set (build_reference_hashes kind
'images'), build_shards drops every training image of any entry that copies a Tang hold-out tile.

Route, with the range helpers of the group fetch (fetch_config tang2019_plaques.extract; data_engine.fetchers):
  1. the ledger gate assert_download_allowed('tang2019_amyloid_plaques', <its one registered ref>), then a size check
     against the registered bytes;
  2. the central directory only (range requests on the end records and the directory: names, sizes, offsets, CRCs; no
     member data). The archive layout is checked by tang2019_members.classify (any member outside it raises);
  3. exactly the 10,873 hold-out TILES tiles/hold-out/<WSI>/<WSI>_<row>_<col>.jpg_<k>.jpg are selected; the per-WSI counts
     must equal HOLDOUT_TILES and the name digest the registry's adapter_args.reference_test_set (both read 2026-12-04).
     No byte of tiles/hold-out.csv (the hold-out labels), of a training or validation member or of any other member is
     requested;
  4. they are streamed by fetchers.remote_zip_members (CRC-checked; one worker and 16 MB primed runs of byte-adjacent
     members, as fetch_config tang2019_plaques.extract) to REF_DIR/<member name>. REF_DIR is outside the tang2019 adapter's
     root (raw/tang2019_plaques/tiles), so no adapter path reads them. The fetch state (member, bytes, crc32) is kept inside
     REF_DIR and goes with the tiles, which are deleted by hand (literal paths) once the reference .npz is written and
     checked; --confirm-deleted then checks that no file is left below REF_DIR and that the group's raw fingerprint equals
     the compact cache's again;
  5. every run appends one line to raw/tang2019_plaques/download_log.jsonl.
The set is built from SPEC by build_reference_hashes.build_test_split_spec into a staging out_dir and registered in
build_reference_hashes.TEST_SPLIT_SETS (ENTRY_CODE) only when its npz is installed: build_shards, build_msv and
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
from data_engine.fetch_lists import tang2019_members as members
from data_engine.fetch_lists.reference_only import log as _log, now as _now

SET_NAME = "tang2019_test"
ENTRY = members.ENTRY                    # 'tang2019_amyloid_plaques'
ENTRIES = (ENTRY,)
GROUP_DIR = Path("/home/prachh/work/mmbu/raw/tang2019_plaques")
REF_DIR = GROUP_DIR / "_reference_only" / SET_NAME
STATE = ".fetch_state.json"              # fetchers.remote_zip_members state, inside REF_DIR (deleted with the tiles)
HOLDOUT_TILE = re.compile(r"^tiles/hold-out/(?P<wsi>[^/]+)/(?P=wsi)_\d+_\d+\.jpg_\d+\.jpg$")
TILE_GLOB = "tiles/hold-out/*/*.jpg"     # the tiles below REF_DIR (the build_reference_hashes 'images' glob)
# hold-out tiles per WSI folder (Tiles.zip central directory read 2026-12-04: 10 WSIs, 10,873 tiles, 484,560,075 bytes)
HOLDOUT_TILES = {"NA4053-02_AB": 1328, "NA4129-2_AB": 460, "NA4133_2_AB": 1171, "NA4156-2_AB": 1466, "NA4167-2_AB": 1564,
                 "NA4853-02_AB17-24": 1052, "NA4953-02_AB17-24": 689, "NA4954-02_AB17-24": 1079,
                 "NA4964-02_AB17-24": 1815, "NA4974-02_AB17-24": 249}
SPEC = ("images", ENTRY, str(REF_DIR), TILE_GLOB)
ENTRY_CODE = (f'    "{SET_NAME}": ("images", "{ENTRY}",\n'
              f'                      "{REF_DIR}",\n'
              f'                      "{TILE_GLOB}"),')
PRIME_BYTES = 16 << 20                   # fetch_config tang2019_plaques.extract.range_prime_bytes
MODULE = "data_engine.fetch_lists.tang2019_test_reference"
PURPOSE = (f"reference-only: {SET_NAME} (user ruling 2026-12-04 'Exclude 2 slides + hash'): the official hold-out test "
           "tiles, hashed as a reference set, then deleted; never trained on")
RULE = "tiles/hold-out/<WSI>/<WSI>_<row>_<col>.jpg_<k>.jpg only; never tiles/hold-out.csv, a train or validation member"


def registered_set(entries: dict | None = None) -> dict:
    """adapter_args.reference_test_set of the registry entry: {name, tiles, names_sha256}."""
    from data_engine.registry.ledger import load_entries
    return (entries if entries is not None else load_entries())[ENTRY]["adapter_args"]["reference_test_set"]


def holdout_tiles(names: list[str], expected: dict | None = None) -> list[str]:
    """The hold-out TILE members (sorted) among the archive's member names. Every member must fit the release layout
    (tang2019_members.classify raises otherwise); tiles/hold-out.csv and every training or validation member are never
    selected; the per-WSI counts must equal HOLDOUT_TILES and, when given, the count and name digest the registry's."""
    out = []
    for n in names:
        if members.classify(n) == "held" and HOLDOUT_TILE.match(n):
            out.append(n)
        elif n.startswith("tiles/hold-out/") and not n.endswith("/"):
            raise ValueError(f"unexpected hold-out member {n!r}")
    out.sort()
    per = dict(Counter(HOLDOUT_TILE.match(n)["wsi"] for n in out))
    if per != HOLDOUT_TILES:
        raise ValueError(f"hold-out tiles per WSI {per}, expected {HOLDOUT_TILES}")
    if expected is not None:
        digest = hashlib.sha256("\n".join(out).encode()).hexdigest()
        if len(out) != int(expected["tiles"]) or digest != expected["names_sha256"]:
            raise ValueError(f"{len(out)} hold-out tiles with name digest {digest}; registered {expected['tiles']} "
                             f"with {expected['names_sha256']}")
    return out


def registered_ref(entries: dict | None = None) -> tuple[str, int]:
    """(url, bytes) of the entry's one registered download ref (Tiles.zip)."""
    from data_engine.registry.ledger import load_entries
    entry = (entries if entries is not None else load_entries())[ENTRY]
    (ref,) = entry["source"]["download"]
    return str(ref["ref"]), int(ref["bytes"])


def listing(fetch=None, size: int | None = None) -> dict:
    """Ledger gate, size check and central directory (no member data): {url, size, tiles, counts, compressed_bytes}."""
    from data_engine.fetchers import _http_size, _pinned_range, _RangeFile
    from data_engine.registry.ledger import assert_download_allowed
    url, registered = registered_ref()
    assert_download_allowed(ENTRY, url)
    size = _http_size(url) if size is None else int(size)
    if size != registered:
        raise SystemExit(f"{url}: {size} bytes, registered {registered}: not reading a different file")
    with zipfile.ZipFile(_RangeFile(size, fetch or _pinned_range(url))) as z:
        infos = z.infolist()
    tiles = holdout_tiles([i.filename for i in infos], registered_set())
    csize = {i.filename: i.compress_size for i in infos}
    return {"url": url, "size": size, "tiles": tiles, "counts": dict(Counter(HOLDOUT_TILE.match(n)["wsi"] for n in tiles)),
            "compressed_bytes": sum(csize[n] for n in tiles), "archive_members": len(infos)}


def tiles_on_disk(ref_dir: Path = REF_DIR) -> list[str]:
    """Member names of the tiles below ref_dir."""
    return R.images_on_disk(ref_dir, TILE_GLOB)


def installed(out_dir: Path | None = None) -> bool:
    """Whether tang2019_test.npz is already in the live reference folder (then nothing is fetched again)."""
    from data_engine.decontam.build_reference_hashes import OUT_DIR
    return (Path(out_dir or OUT_DIR) / f"{SET_NAME}.npz").exists()


def fetch_tiles(ref_dir: Path = REF_DIR, group_dir: Path = GROUP_DIR, fetch=None, size: int | None = None,
                check_disk: bool = True, out_dir: Path | None = None) -> dict:
    """Stream the 10,873 hold-out tiles into ref_dir (resumable: a tile in the fetch state is not requested again) and
    append the run to group_dir/download_log.jsonl. Returns the log line; raises if a tile is missing afterwards.
    Refused before any network use once the set's npz is installed in out_dir (default: the live reference folder)."""
    from data_engine.fetchers import _pinned_range, _throttled_budget, remote_zip_members
    from data_engine.guard import assert_not_quarantined
    assert_not_quarantined(ref_dir)
    if installed(out_dir):
        raise SystemExit(f"{SET_NAME}.npz is installed already: the hold-out tiles are not fetched again")
    lst = listing(fetch, size)
    budget = None
    if check_disk:
        from data_engine.download import check_budget
        budget = _throttled_budget(lambda gb: check_budget(gb))
    rec = remote_zip_members(lst["url"], lst["tiles"], ref_dir, ref_dir / STATE, budget,
                             fetch=fetch or _pinned_range(lst["url"]), size=lst["size"], workers=1,
                             prime_bytes=PRIME_BYTES)
    on_disk = tiles_on_disk(ref_dir)
    line = {"dataset_id": ENTRY, "group": group_dir.name, "event": "reference_only_fetch", "purpose": PURPOSE,
            "module": MODULE, "dest": str(ref_dir), "rule": RULE, "tiles_listed": len(lst["tiles"]),
            "counts": lst["counts"], "compressed_bytes_listed": lst["compressed_bytes"], "tiles_on_disk": len(on_disk),
            "names_sha256": hashlib.sha256("\n".join(lst["tiles"]).encode()).hexdigest(), "files": [rec],
            "range_bytes": rec["bytes"], "human_actions": [], "skipped": [], "flags": [], "deferred": [], "time": _now()}
    _log(group_dir, line)
    if on_disk != lst["tiles"]:
        raise SystemExit(f"{len(set(lst['tiles']) - set(on_disk))} listed tiles missing below {ref_dir} "
                         f"({len(set(on_disk) - set(lst['tiles']))} unexpected); rerun to resume")
    return line


def confirm_deleted(ref_dir: Path = REF_DIR, group_dir: Path = GROUP_DIR, entries: tuple[str, ...] = ENTRIES) -> dict:
    """After the deletion by hand: no file may be left below ref_dir (tiles or fetch state), and the group's raw
    fingerprint should equal the compact cache's again (reference_only.confirm_deleted). Logged either way; raises
    when a file is left."""
    return R.confirm_deleted(ref_dir, group_dir, entries, ENTRY, MODULE, PURPOSE)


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
                "module": MODULE, "rule": RULE, "tiles_listed": len(lst["tiles"]), "counts": lst["counts"],
                "compressed_bytes_listed": lst["compressed_bytes"], "archive_members": lst["archive_members"],
                "names_sha256": hashlib.sha256("\n".join(lst["tiles"]).encode()).hexdigest(), "time": _now()}
        _log(GROUP_DIR, line)
        print(json.dumps(line))
        return 0
    line = fetch_tiles()
    print(json.dumps({k: v for k, v in line.items() if k not in ("human_actions", "skipped", "flags", "deferred")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
