"""Build the Arvaniti member list (fetch_config.yaml arvaniti.extract.include_from) for the registry entry
arvaniti_tma_gleason, AFTER the ledger stamp, one archive at a time.

  uv run python -m data_engine.fetch_lists.arvaniti_members init     # once: the pass-1 list (no member listed yet)
  uv run python -m data_engine.fetch_lists.arvaniti_members          # after each download pass: list the kept archive
  uv run python -m data_engine.fetch_lists.arvaniti_members status   # per archive: extracted, kept, listed or not fetched

Why one archive at a time. The eight refs (Harvard Dataverse doi:10.7910/DVN/OCYCMP version 1.0: the training mask
archive Gleason_masks_train.tar.gz and the seven image archives of the training TMAs ZT111, ZT199 and ZT204) are tar.gz
files: they have no central directory and cannot be range-fetched by member, and nothing of the release may be read
before the stamp (NA-11 of docs/overhaul_addendum_newdata_2026-12-21.md), so an archive's member names are known only
once it is on disk. With include_from set, data_engine.download defers every archive until this list exists. With the
pass-1 list (no member) it fetches the smallest pending archive, writes none of its members, keeps it and defers the
other refs (ExtractStop 'matched no listed member', the FedBCa precedent of fetch_config fedbca). This module then reads
that archive's member NAMES from its tar headers (tarfile stream mode: the member data are skipped, never read, decoded
or written; the archive's bytes and md5 are checked against the registry ref first) and adds the selected members. The
next download pass writes exactly those members into raw/arvaniti/<archive stem>/ (fetch_config into_stem), deletes the
archive and stops at the next archive. Repeat until `status` shows every ref extracted. data_engine.download takes the
refs smallest first, so the mask archive is listed and extracted before any image archive is fetched.

Selection (select_members; registry adapter_args spot_regex, train_tmas, val_tmas, test_tmas):
- folders and OS metadata (__MACOSX/, ._*, .DS_Store, Thumbs.db, desktop.ini) are never listed;
- every other member must be a regular file whose file name carries a spot id of spot_regex naming a TMA of the paper's
  Table 1, with a lossless image extension in the mask archive and an image extension in an image archive; anything
  else raises (layout drift: review the names, then adapt adapter_args.spot_regex or this module);
- Gleason_masks_train.tar.gz: the masks of training-TMA spots (ZT111, ZT199, ZT204: 'Tissue Microarrays 111, 199, 204
  were used as training set', paper Table 1) are listed; masks of the validation TMA (ZT76) and of the test TMA (ZT80)
  are left out and recorded by name and count (left_out_members), so they are never written or opened;
- an image archive <TMA>_<n>_<letter>.tar.gz must be a training TMA's, and each of its members must carry that TMA;
- a listed member that matches fetch_config arvaniti.extract.exclude, a name listed for two archives, a left-out name
  that is also listed, two members of one spot in one role, or an archive with nothing selected raises.
Once every ref is listed or extracted the list is 'complete': masks and images are paired by spot id (unpaired members
are recorded; the adapter skips them) and the training spots per TMA are recorded next to the paper's Table 1 (ZT111
227, ZT199 176, ZT204 105) for adapter_args.expected_spots, which a person sets after reviewing them.
The adapter (data_engine/adapters/custom/arvaniti.py) reads by_archive and into from this list: which member is a mask
and which an image, and where each was written.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import tarfile
import time
from collections import Counter
from pathlib import Path

ENTRY = "arvaniti_tma_gleason"
GROUP = "arvaniti"
REL = "fetch_lists/arvaniti_members.json"          # fetch_config include_from = registry adapter_args.members_list
OUT = Path(__file__).with_name("arvaniti_members.json")
MASK_ARCHIVE = "Gleason_masks_train.tar.gz"
IMAGE_ARCHIVE = re.compile(r"^(?P<tma>ZT\d+)_\d+_[A-Z]\.tar\.gz$")
MASK_EXTS = (".png", ".tif", ".tiff", ".bmp", ".gif")      # lossless only: a mask's pixel values are class indices
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff")
OS_NAMES = {".DS_Store", "Thumbs.db", "desktop.ini"}
PAPER_TABLE1 = {"ZT111": 227, "ZT199": 176, "ZT204": 105}   # Arvaniti et al. 2018 Table 1: spots of the training TMAs
RULE = ("Gleason_masks_train.tar.gz: the members whose spot id (registry adapter_args.spot_regex) names a training TMA "
        "(ZT111, ZT199, ZT204); masks of ZT76 (validation) and ZT80 (test) are left out. Image archives (training TMAs "
        "only): every member, each carrying its archive's TMA. Folders and OS metadata are never listed.")


def os_metadata(name: str) -> bool:
    parts = name.strip("/").split("/")
    return "__MACOSX" in parts or parts[-1].startswith("._") or parts[-1] in OS_NAMES


def archive_role(archive: str, args: dict) -> tuple[str, str | None]:
    """('masks', None) for the training mask archive, ('images', <TMA>) for an image archive of a training TMA; any
    other archive raises (only these are refs of the entry)."""
    from data_engine.adapters.custom.arvaniti import split_of
    if archive == MASK_ARCHIVE:
        return "masks", None
    m = IMAGE_ARCHIVE.match(archive)
    if not m:
        raise ValueError(f"{archive}: not an archive of this release that the entry fetches")
    if split_of(m["tma"], args) != "train":
        raise ValueError(f"{archive}: TMA {m['tma']} is not a training TMA (adapter_args.train_tmas); never a ref")
    return "images", m["tma"]


def select_members(archive: str, members: list[tuple[str, str]], args: dict, exclude=()) -> dict:
    """members: [(name, kind)] in archive order, kind 'file' | 'dir' | 'other', as list_tar gives them. Returns
    {'selected': [names], 'left_out': {'val': [names], 'test': [names]}, 'spots': {spot: name}, 'counts': {...}};
    raises ValueError on layout drift (see the module docstring)."""
    from data_engine.adapters.custom.arvaniti import spot_of, split_of
    from data_engine.download import _excluded
    role, own_tma = archive_role(archive, args)
    exts = MASK_EXTS if role == "masks" else IMAGE_EXTS
    counts: Counter = Counter()
    selected, left_out, spots = [], {"val": [], "test": []}, {}
    for name, kind in members:
        if kind == "dir":
            counts["folders"] += 1
            continue
        if kind != "file":
            raise ValueError(f"{archive}: member {name!r} is neither a regular file nor a folder ({kind})")
        counts["file_members"] += 1
        if os_metadata(name):
            counts["os_metadata"] += 1
            continue
        if name.startswith("/") or ".." in name.split("/"):
            raise ValueError(f"{archive}: unsafe member name {name!r}")
        got = spot_of(name, args["spot_regex"])
        if got is None or not name.lower().endswith(exts):
            raise ValueError(f"{archive}: unexpected member {name!r} (no spot id of adapter_args.spot_regex, or not a "
                             f"{'/'.join(exts)} file): review the member names, then adapt spot_regex or this module")
        spot, tma = got
        split = split_of(tma, args)
        if split == "unknown":
            raise ValueError(f"{archive}: member {name!r} names TMA {tma}, which the paper's Table 1 does not list")
        if role == "images" and tma != own_tma:
            raise ValueError(f"{archive}: member {name!r} names TMA {tma}, not the archive's {own_tma}")
        if split != "train":                    # only in the mask archive: image archives are training TMAs
            left_out[split].append(name)
            counts[f"left_out:{split}:{tma}"] += 1
            continue
        if spot in spots:
            raise ValueError(f"{archive}: two members of spot {spot}: {spots[spot]!r} and {name!r}")
        if _excluded(name, exclude):
            raise ValueError(f"{archive}: training member {name!r} matches fetch_config {GROUP}.extract.exclude, so "
                             "the downloader would never write it: fix the globs or this list")
        spots[spot] = name
        selected.append(name)
        counts[f"selected:{tma}"] += 1
    if not selected:
        raise ValueError(f"{archive}: no member selected ({dict(counts)}); layout drift?")
    return {"role": role, "selected": sorted(selected), "left_out": {k: sorted(v) for k, v in left_out.items() if v},
            "spots": spots, "counts": dict(sorted(counts.items()))}


def list_tar(path: Path) -> list[tuple[str, str]]:
    """[(member name, 'file' | 'dir' | 'other')] from the tar headers, in archive order. Stream mode reads past each
    member's data without returning it: no member is read, decoded or written."""
    out = []
    with tarfile.open(path, "r|*") as t:
        for m in t:
            out.append((m.name, "file" if m.isfile() else "dir" if m.isdir() else "other"))
    return out


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def names_sha256(names) -> str:
    """As data_engine.download.names_sha256: sha256 of the sorted names joined by newlines."""
    return hashlib.sha256("\n".join(sorted(str(n).lstrip("/") for n in names)).encode()).hexdigest()


def refs_in_order(entry: dict) -> list[dict]:
    """The download refs in data_engine.download's order (smallest size_gb first); the mask archive must come first,
    so that it is extracted (and deleted) before any image archive is listed."""
    refs = sorted(entry["source"]["download"], key=lambda r: float(r.get("size_gb") or 0))
    if not refs or refs[0].get("filename") != MASK_ARCHIVE:
        raise ValueError(f"{MASK_ARCHIVE} must be the smallest ref, so that the downloader takes it first")
    return refs


def check_config(entry: dict, xcfg: dict) -> None:
    if (entry.get("adapter_args") or {}).get("members_list") != REL or xcfg.get("include_from") != REL:
        raise ValueError(f"registry adapter_args.members_list and fetch_config {GROUP}.extract.include_from must both "
                         f"be {REL!r}")
    if xcfg.get("into_stem") is not True:
        raise ValueError(f"fetch_config {GROUP}.extract.into_stem must be true (each archive in its own folder)")


def init_doc() -> dict:
    return {"entry": ENTRY, "group": GROUP, "complete": False,
            "rule": "pass 1: no member is listed yet. data_engine.download fetches the smallest pending archive, writes "
                    "none of its members and keeps it for this builder (ExtractStop); then run the builder.",
            "archives": {}, "into": {}, "by_archive": {}, "left_out_members": {}, "n_members": 0,
            "sha256_of_names": names_sha256([]), "members": []}


def build(entry: dict, xcfg: dict, raw: Path, prev: dict) -> dict:
    """The next list, from the archives kept in raw/_downloads (listed now) and the archives already extracted (their
    done markers; their selection is taken from `prev`, the current list)."""
    from data_engine.download import extract_dest
    from data_engine.guard import assert_not_quarantined
    check_config(entry, xcfg)
    args, exclude = entry["adapter_args"], xcfg.get("exclude") or ()
    prev_arch, prev_by = prev.get("archives") or {}, prev.get("by_archive") or {}
    prev_left = prev.get("left_out_members") or {}
    archives, by_archive, left_out, into, spots_by = {}, {}, {}, {}, {}
    for ref in refs_in_order(entry):
        a = ref["filename"]
        role, _ = archive_role(a, args)
        path = raw / "_downloads" / a
        done = path.with_name(a + ".done")
        into[a] = extract_dest(Path("."), a, xcfg).as_posix()
        if path.exists():
            assert_not_quarantined(path)
            size, md5 = path.stat().st_size, file_md5(path)
            if size != int(ref["bytes"]) or md5 != ref["md5"]:
                raise ValueError(f"{a}: {size} bytes, md5 {md5}; the registry ref declares {ref['bytes']} / {ref['md5']}")
            members = list_tar(path)
            sel = select_members(a, members, args, exclude)
            archives[a] = {"state": "listed", "role": role, "bytes": size, "md5": md5, "into": into[a],
                           "counts": sel["counts"], "selected": len(sel["selected"]),
                           "sha256_of_all_names": names_sha256(n for n, k in members if k == "file"),
                           "listed_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
            by_archive[a], spots_by[a] = sel["selected"], sel["spots"]
            if sel["left_out"]:
                left_out[a] = sel["left_out"]
        elif done.exists():
            if a not in prev_by or a not in prev_arch:
                raise ValueError(f"{a} was extracted ({done.name}) but the current list does not record its members")
            rec = json.loads(done.read_text())
            if rec.get("include_from") != REL or rec.get("written") != len(prev_by[a]):
                raise ValueError(f"{a}: the extraction wrote {rec.get('written')} members through "
                                 f"{rec.get('include_from')}; this list selects {len(prev_by[a])} through {REL}")
            if prev_arch[a].get("into") != into[a]:
                raise ValueError(f"{a}: extracted into {prev_arch[a].get('into')!r}, fetch_config now gives {into[a]!r}")
            archives[a] = {**prev_arch[a], "state": "extracted",
                           "extracted": {k: rec.get(k) for k in ("time", "sha256", "members", "written")}}
            by_archive[a] = list(prev_by[a])
            spots_by[a] = {spot_of_name(n, args): n for n in prev_by[a]}
            if prev_left.get(a):
                left_out[a] = prev_left[a]
        else:
            if a in prev_by:
                raise ValueError(f"{a} is on the list but neither kept in _downloads nor extracted (no {done.name})")
            archives[a] = {"state": "not_fetched", "role": role, "into": into[a]}
    listed = [n for names in by_archive.values() for n in names]
    dup = sorted(n for n, c in Counter(listed).items() if c > 1)
    if dup:
        raise ValueError(f"{len(dup)} member names are listed for two archives, e.g. {dup[:3]}")
    left_names = {n for d in left_out.values() for names in d.values() for n in names}
    if left_names & set(listed):
        raise ValueError(f"left-out (validation / test) names are also listed: {sorted(left_names & set(listed))[:3]}")
    image_spots: dict[str, str] = {}
    for a, sp in spots_by.items():
        if a == MASK_ARCHIVE:
            continue
        for spot in sp:
            if spot in image_spots:
                raise ValueError(f"spot {spot} has images in {image_spots[spot]} and {a}")
            image_spots[spot] = a
    complete = all(v["state"] != "not_fetched" for v in archives.values())
    members = sorted(listed)
    left_counts = Counter(f"{split}:{spot_of_name(n, args, 1)}" for d in left_out.values()
                          for split, names in d.items() for n in names)
    doc = {"entry": ENTRY, "group": GROUP, "complete": complete, "rule": RULE,
           "built": time.strftime("%Y-%m-%dT%H:%M:%S"), "archives": archives, "into": into,
           "by_archive": {a: sorted(v) for a, v in by_archive.items()}, "left_out_members": left_out,
           "left_out_counts": dict(sorted(left_counts.items()))}
    if complete:
        doc["spots"] = spot_summary(spots_by.get(MASK_ARCHIVE) or {}, image_spots, args)
    doc.update(n_members=len(members), sha256_of_names=names_sha256(members), members=members)
    return doc


def spot_of_name(name: str, args: dict, part: int = 0) -> str:
    """The spot id (part 0) or the TMA (part 1) of a recorded member name."""
    from data_engine.adapters.custom.arvaniti import spot_of
    got = spot_of(name, args["spot_regex"])
    if got is None:
        raise ValueError(f"recorded member {name!r} has no spot id of adapter_args.spot_regex")
    return got[part]


def spot_summary(masks: dict[str, str], images: dict[str, str], args: dict) -> dict:
    """Pairing of the listed masks and images by spot id, and the paired training spots per TMA next to Table 1."""
    from data_engine.adapters.custom.arvaniti import spot_of
    paired = sorted(set(masks) & set(images))
    per_tma = Counter(spot_of(masks[s], args["spot_regex"])[1] for s in paired)
    return {"paired": len(paired), "paired_per_tma": dict(sorted(per_tma.items())), "paper_table1": PAPER_TABLE1,
            "matches_table1": dict(per_tma) == PAPER_TABLE1,
            "masks_without_image": sorted(set(masks) - set(images)),
            "images_without_mask": len(set(images) - set(masks)),
            "images_without_mask_examples": sorted(set(images) - set(masks))[:10]}


def status(entry: dict, raw: Path, doc: dict | None) -> list[str]:
    lines = []
    for ref in refs_in_order(entry):
        a = ref["filename"]
        path = raw / "_downloads" / a
        state = ("kept in _downloads (run the builder)" if path.exists() else
                 "extracted" if path.with_name(a + ".done").exists() else "not fetched")
        listed = len((doc or {}).get("by_archive", {}).get(a) or [])
        lines.append(f"{a:<28} {state:<38} listed {listed}")
    lines.append(f"list: {'complete' if (doc or {}).get('complete') else 'incomplete'}, "
                 f"{(doc or {}).get('n_members', 0)} members")
    return lines


def _gate() -> None:
    """The ledger gate: nothing is read or written for this entry before its row is approved (stamped)."""
    from data_engine.registry.ledger import assert_dataset_approved
    assert_dataset_approved(ENTRY)


def _context() -> tuple[dict, dict, Path]:
    from data_engine.download import RAW, _extract_cfg
    from data_engine.registry.ledger import load_entries
    return load_entries()[ENTRY], _extract_cfg(GROUP), RAW / GROUP


def write(doc: dict, path: Path | None = None) -> None:
    path = path or OUT
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1) + "\n")
    tmp.replace(path)


def main(argv: list[str]) -> int:
    cmd = argv[0] if argv else "build"
    if cmd not in ("init", "build", "status"):
        raise SystemExit("usage: python -m data_engine.fetch_lists.arvaniti_members [init | build | status]")
    entry, xcfg, raw = _context()
    if cmd == "status":
        print("\n".join(status(entry, raw, json.loads(OUT.read_text()) if OUT.exists() else None)))
        return 0
    _gate()
    check_config(entry, xcfg)
    if cmd == "init":
        if OUT.exists():
            raise SystemExit(f"{OUT.name} exists; run the builder (no argument) instead")
        write(init_doc())
        print(f"wrote {OUT.name} (pass 1, no member); now run data_engine.download {ENTRY}")
        return 0
    if not OUT.exists():
        raise SystemExit(f"{OUT.name} does not exist: run `init` first")
    doc = build(entry, xcfg, raw, json.loads(OUT.read_text()))
    write(doc)
    print(json.dumps({k: v for k, v in doc.items() if k not in ("members", "by_archive", "left_out_members")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
