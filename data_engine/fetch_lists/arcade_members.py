"""Build the ARCADE member list (fetch_config.yaml arcade.extract.include_from).

  uv run python -m data_engine.fetch_lists.arcade_members      # writes arcade_members.json beside it

arcade.zip (Zenodo record 10390295; registry arcade_syntax and arcade_stenosis, download_group arcade) packs both ARCADE
objectives with their official splits under one top folder (central directory read 2026-11-26: 3,027 members, 3,006
files, 21 directory entries):
  arcade/{syntax,stenosis}/{train,val,test}/images/<n>.png            1,000 / 200 / 300 frames per objective, n = 1..N
  arcade/{syntax,stenosis}/{train,val,test}/annotations/<split>.json  one COCO-style JSON per objective and split
Only the central directory of the approved archive is read here: HTTP range requests through the ledger gate, no member
data, after a check that the archive size equals the registered bytes. The list holds every TRAIN and VAL member of both
objectives (2,404 files). The official validation frames are kept for evaluation-only use: the adapter tags them
official_split=val and does not read them while split.use is [train]. No member of a test folder is listed. A member
outside this layout, an annotation JSON in the wrong split folder, frame numbers with gaps, or a count other than
1,000 / 200 / 300 raises (layout drift), and so does a listed member that matches fetch_config arcade.extract.exclude.
With arcade.extract.range_members, data_engine.download streams only the listed members (fetchers.remote_zip_members),
so no byte of syntax/test or stenosis/test is transferred and the zip itself is never stored.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import re
import zipfile
from pathlib import Path

OUT = Path(__file__).with_name("arcade_members.json")
ENTRY = "arcade_syntax"                  # arcade_stenosis carries the same single ref (same download_group)
OBJECTIVES = ("syntax", "stenosis")
EXPECTED = {"train": 1000, "val": 200, "test": 300}
KEEP_SPLITS = ("train", "val")
MEMBER = re.compile(r"^arcade/(?P<obj>syntax|stenosis)/(?P<split>train|val|test)/"
                    r"(?:images/(?P<n>[1-9]\d*)\.png|annotations/(?P<ann>train|val|test)\.json)$")


def select(names: list[str]) -> tuple[list[str], dict]:
    """(sorted kept members, counts per '<objective>/<split>/<images|annotations>'): the train and val members of both
    objectives. Raises ValueError on any member outside the layout or on missing / extra frames."""
    keep, counts, frames = [], {}, {}
    for n in names:
        if n.endswith("/"):
            continue                     # directory entries
        m = MEMBER.match(n)
        if not m:
            raise ValueError(f"unexpected member {n!r}")
        obj, split = m["obj"], m["split"]
        if m["ann"] is not None and m["ann"] != split:
            raise ValueError(f"annotation JSON in the wrong split folder: {n!r}")
        key = f"{obj}/{split}/{'images' if m['n'] else 'annotations'}"
        counts[key] = counts.get(key, 0) + 1
        if m["n"]:
            frames.setdefault((obj, split), []).append(int(m["n"]))
        if split in KEEP_SPLITS:
            keep.append(n)
    for obj in OBJECTIVES:
        for split, k in EXPECTED.items():
            got = sorted(frames.get((obj, split), []))
            if got != list(range(1, k + 1)):
                raise ValueError(f"{obj}/{split}: {len(got)} frames, expected 1..{k}")
            if counts.get(f"{obj}/{split}/annotations") != 1:
                raise ValueError(f"{obj}/{split}: expected exactly one annotation JSON")
    if any(f"/{s}/" in n for n in keep for s in set(EXPECTED) - set(KEEP_SPLITS)):
        raise ValueError("a test member was selected")
    return sorted(keep), counts


def excluded(name: str, exclude) -> bool:
    """Same matching as data_engine.download extract excludes: a glob also covers everything below it."""
    name = name.lstrip("/")
    return any(fnmatch.fnmatch(name, p) or fnmatch.fnmatch(name, p.rstrip("/") + "/*") for p in exclude)


def config_exclude() -> list[str]:
    from data_engine.fetchers import load_config
    return list(((load_config().get("arcade") or {}).get("extract") or {}).get("exclude") or [])


def build() -> dict:
    from data_engine.fetchers import _http_size, _pinned_range, _RangeFile
    from data_engine.registry.ledger import assert_download_allowed, load_entries
    entry = load_entries()[ENTRY]
    (ref,) = entry["source"]["download"]
    url = str(ref["ref"])
    assert_download_allowed(ENTRY, url)
    size = _http_size(url)
    if size != int(ref["bytes"]):
        raise SystemExit(f"{url}: {size} bytes, registered {ref['bytes']}: not listing a different file")
    with zipfile.ZipFile(_RangeFile(size, _pinned_range(url))) as z:
        infos = z.infolist()
    names = [i.filename for i in infos]
    keep, counts = select(names)
    hit = [n for n in keep if excluded(n, config_exclude())]
    if hit:
        raise SystemExit(f"{len(hit)} listed members match arcade.extract.exclude, e.g. {hit[:3]}")
    csize = {i.filename: i.compress_size for i in infos}
    return {"group": "arcade", "source": url, "archive_bytes": size, "archive_members": len(names),
            "archive_files": sum(not n.endswith("/") for n in names),
            "rule": "arcade/{syntax,stenosis}/{train,val}/images/<n>.png and annotations/{train,val}.json; "
                    "no member of arcade/{syntax,stenosis}/test/",
            "counts": counts, "n_members": len(keep), "compressed_bytes": sum(csize[n] for n in keep),
            "sha256_of_names": hashlib.sha256("\n".join(keep).encode()).hexdigest(), "members": keep}


def main() -> int:
    data = build()
    OUT.write_text(json.dumps(data, indent=0) + "\n")
    print(json.dumps({k: v for k, v in data.items() if k != "members"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
