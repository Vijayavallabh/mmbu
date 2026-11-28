"""Build the VerSe member list (fetch_config.yaml verse.extract.include_from).

  uv run python -m data_engine.fetch_lists.verse_members      # writes verse_members.json beside it

The VerSe-complete release (registry verse_vertebrae / verse_fracture_grade, download_group verse) is fetched from the
three zip refs on https://s3.bonescreen.de/public/VerSe-complete/. Their central directories were read 2026-11-27 (range
requests through the ledger gate, no member data, after a check that each archive's size equals the registered bytes):
  info_and_license.zip          info_and_license/{readme.txt, license.txt, log-of-changes.txt}
  dataset-verse19training.zip   800 files: 400 below dataset-verse19training/ and 400 macOS resource forks below
                                __MACOSX/. 67 subjects sub-verseNNN, 80 CT series: 55 single-series subjects with
                                rawdata/sub-<s>/sub-<s>_ct.{nii.gz,json} and derivatives/sub-<s>/sub-<s>_seg-vert_msk.nii.gz,
                                _seg-subreg_ctd.json, _seg-vert_snp.png; 12 subjects (sub-verse401-415) with 2-3 series each,
                                file entity 'split-verseNNN' (sub-<s>_split-verseNNN_ct.nii.gz ...)
  dataset-verse20training.zip   621 files: 359 below dataset-01training/ (the zip's own top folder name), 64 of them
                                macOS .DS_Store files, and 262 below __MACOSX/. 61 subjects: 51 TUM subjects (49 with
                                the entity 'dir-<ax|iso|sag>', e.g. sub-verse500_dir-ax_ct.nii.gz, 2 without) and the 10
                                Glocker scans sub-gl003 ... sub-gl453 (CT + mask + centroids + snapshot, no ct.json;
                                upstream CC BY-NC-ND 4.0)
The list holds, per official TRAINING series of the registry subjects (verse_vertebrae adapter_args.train_subjects: 67
subjects / 80 series + 51 subjects / 51 series), its CT volume, CT sidecar JSON, vertebra mask and centroid JSON, plus the
three licence files: 527 files (80 x 4 = 320 + 51 x 4 = 204 + 3; verse_members.json n_members). Never listed: every member
of the 10 Glocker subjects (adapter_args.excluded_subjects), the macOS resource forks and .DS_Store files, and the authors'
snapshot PNGs (*_seg-vert_snp.png: rendered previews with drawn labels, not needed). The validation and test zips are
separate objects and are never refs. A member outside this layout, a subject that is not on the registry lists, a training
subject without its four files per series, or a listed member that matches fetch_config verse.extract.exclude raises
(layout drift).
With verse.extract.range_members, data_engine.download streams only the listed members (fetchers.remote_zip_members), so
no byte of a Glocker scan is transferred and the zips are never stored. That route takes the member list alone: it does
not apply verse.extract.exclude (the globs act only where whole archives are extracted: the whole-file and local routes),
so the exclude check in build() above is what keeps an excluded name off the list.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

OUT = Path(__file__).with_name("verse_members.json")
ENTRY = "verse_vertebrae"                # verse_fracture_grade carries the same zip refs (same download_group)
INFO = {"info_and_license/readme.txt", "info_and_license/license.txt", "info_and_license/log-of-changes.txt"}
TOPS = {"dataset-verse19training.zip": ("dataset-verse19training", "verse19"),
        "dataset-verse20training.zip": ("dataset-01training", "verse20")}      # the 2020 zip's own top folder name
SUFFIX = {"rawdata": ("ct.nii.gz", "ct.json"), "derivatives": ("seg-vert_msk.nii.gz", "seg-subreg_ctd.json",
                                                               "seg-vert_snp.png")}
KEEP_SUFFIXES = {"ct.nii.gz", "ct.json", "seg-vert_msk.nii.gz", "seg-subreg_ctd.json"}
MEMBER = re.compile(r"^(?P<top>dataset-verse19training|dataset-01training)/(?P<area>rawdata|derivatives)/sub-(?P<s>[a-z]+\d{3})/"
                    r"sub-(?P<s2>[a-z]+\d{3})(?:_split-(?P<series>verse\d{3}))?(?:_dir-(?P<dir>[a-z]+))?_"
                    r"(?P<suffix>ct\.nii\.gz|ct\.json|seg-vert_msk\.nii\.gz|seg-subreg_ctd\.json|seg-vert_snp\.png)$")


def series_key(m: re.Match) -> str:
    """'<subject>' or '<subject>/<series>' of a member (a multi-series subject keeps one key per 'split-verseNNN')."""
    return m["s"] + (f"/{m['series']}" if m["series"] else "")


def select(archive: str, names: list[str], train: set[str], excluded: set[str]) -> tuple[list[str], dict]:
    """(sorted kept members, counts) of one archive. info_and_license.zip: its three text files. A training zip: the
    CT, CT JSON, mask and centroid JSON of every training subject; the Glocker subjects, macOS forks and snapshot PNGs
    are skipped. Raises ValueError on layout drift (see the module docstring)."""
    files = [n for n in names if not n.endswith("/")]
    counts: Counter = Counter()
    if archive == "info_and_license.zip":
        keep = [n for n in files if not n.startswith("__MACOSX/")]
        if set(keep) != INFO:
            raise ValueError(f"info_and_license.zip: unexpected members {sorted(set(keep) ^ INFO)}")
        counts["licence_files"] = len(keep)
        return sorted(keep), dict(counts)
    top, edition = TOPS[archive]
    keep, seen = [], {}
    for n in files:
        if n.startswith("__MACOSX/"):
            counts["skip:macos_fork"] += 1
            continue
        if n == f"{top}/.DS_Store" or (n.startswith(f"{top}/") and n.endswith("/.DS_Store")):
            counts["skip:ds_store"] += 1
            continue
        m = MEMBER.match(n)
        if not m or m["top"] != top or m["s"] != m["s2"]:
            raise ValueError(f"{archive}: unexpected member {n!r}")
        s = m["s"]
        if s in excluded:
            counts["skip:glocker_subject"] += 1
            continue
        if s not in train:
            raise ValueError(f"{archive}: subject {s} is not on the registry training list ({edition})")
        if m["suffix"] not in SUFFIX[m["area"]]:
            raise ValueError(f"{archive}: {m['suffix']} in {m['area']}: {n!r}")
        seen.setdefault(series_key(m), set()).add(m["suffix"])
        if m["suffix"] not in KEEP_SUFFIXES:
            counts["skip:snapshot_png"] += 1
            continue
        keep.append(n)
        counts[f"keep:{m['suffix']}"] += 1
    subjects = {k.split("/")[0] for k in seen}
    if subjects != train:
        raise ValueError(f"{archive}: training subjects missing: {sorted(train - subjects)}")
    for k, sfx in sorted(seen.items()):
        if not KEEP_SUFFIXES <= sfx:
            raise ValueError(f"{archive}: series {k} lacks {sorted(KEEP_SUFFIXES - sfx)}")
    counts["subjects"] = len(subjects)
    counts["series"] = len(seen)
    return sorted(keep), dict(counts)


def excluded(name: str, exclude) -> bool:
    """Same matching as data_engine.download extract excludes: a glob also covers everything below it."""
    name = name.lstrip("/")
    return any(fnmatch.fnmatch(name, p) or fnmatch.fnmatch(name, p.rstrip("/") + "/*") for p in exclude)


def config_exclude() -> list[str]:
    from data_engine.fetchers import load_config
    return list(((load_config().get("verse") or {}).get("extract") or {}).get("exclude") or [])


def registry_lists(entry: dict) -> tuple[dict[str, set[str]], set[str]]:
    a = entry["adapter_args"]
    train = {ed: {f"{s}" for s in a["train_subjects"][ed]} for ed in ("verse19", "verse20")}
    return train, set(a["excluded_subjects"])


def build() -> dict:
    from data_engine.fetchers import _http_size, _pinned_range, _RangeFile
    from data_engine.registry.ledger import assert_download_allowed, load_entries
    entry = load_entries()[ENTRY]
    train, glocker = registry_lists(entry)
    keep_all, sources, counts = [], {}, {}
    for ref in entry["source"]["download"]:
        url, name = str(ref["ref"]), str(ref["filename"])
        assert_download_allowed(ENTRY, url)
        size = _http_size(url)
        if size != int(ref["bytes"]):
            raise SystemExit(f"{url}: {size} bytes, registered {ref['bytes']}: not listing a different file")
        with zipfile.ZipFile(_RangeFile(size, _pinned_range(url))) as z:
            infos = z.infolist()
        names = [i.filename for i in infos]
        ed = TOPS.get(name, (None, None))[1]
        keep, c = select(name, names, train.get(ed, set()), glocker)
        hit = [n for n in keep if excluded(n, config_exclude())]
        if hit:
            raise SystemExit(f"{len(hit)} listed members match verse.extract.exclude, e.g. {hit[:3]}")
        csize = {i.filename: i.compress_size for i in infos}
        sources[url] = {"archive_bytes": size, "archive_files": sum(not n.endswith("/") for n in names),
                        "listed": len(keep), "compressed_bytes": sum(csize[n] for n in keep)}
        counts[name] = c
        keep_all += keep
    keep_all = sorted(keep_all)
    if len(set(keep_all)) != len(keep_all):
        raise SystemExit("a member name occurs in two archives")
    return {"group": "verse", "sources": sources,
            "rule": "per registry training subject (verse_vertebrae adapter_args.train_subjects): rawdata *_ct.nii.gz, "
                    "*_ct.json and derivatives *_seg-vert_msk.nii.gz, *_seg-subreg_ctd.json; info_and_license/*.txt. "
                    "Never: sub-gl* (Glocker scans), __MACOSX/, .DS_Store, *_seg-vert_snp.png",
            "counts": counts, "n_members": len(keep_all),
            "compressed_bytes": sum(s["compressed_bytes"] for s in sources.values()),
            "sha256_of_names": hashlib.sha256("\n".join(keep_all).encode()).hexdigest(), "members": keep_all}


def main() -> int:
    data = build()
    OUT.write_text(json.dumps(data, indent=0) + "\n")
    print(json.dumps({k: v for k, v in data.items() if k != "members"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
