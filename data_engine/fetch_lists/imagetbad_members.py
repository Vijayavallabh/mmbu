"""Build the ImageTBAD member list (fetch_config.yaml imagetbad.kaggle.include_from).

  uv run python -m data_engine.fetch_lists.imagetbad_members --list [--out <listing.json>]   # central directory only
  uv run python -m data_engine.fetch_lists.imagetbad_members                                # writes imagetbad_members.json

The Kaggle record's 19 files form one split zip (imageTBAD.z01-z18 + imageTBAD.change2zip = disks 0-18). Kaggle serves
each file as a one-member DEFLATED zip (fetchers.kaggle_wrapped_source), so byte ranges of the split archive cannot be
requested: the central directory (in the last part) is read by unwrapping the last part only, after the licence-ledger
gate (registry.ledger.assert_download_allowed). The unwrapped part lands where the download unwraps the parts
(raw/imagetbad/_fetch/kaggle/_parts/), which reuses it and deletes it with the others.
Central directory (read 2026-11-26): 203 entries = the folder imageTBAD/, imageTBAD/TBAD_ct_info.xlsx, its macOS
AppleDouble shadow imageTBAD/._TBAD_ct_info.xlsx, and imageTBAD/<N>_image.nii.gz + imageTBAD/<N>_label.nii.gz for 100
case ids N (2-192, gaps). No test or validation folder and no split file.
Default mode, before any volume is listed: fetches TBAD_ct_info.xlsx alone (it unwraps the first part, which the
download reuses) and refuses to write the list if a header or cell of it names a split or fold (the release has no
official split: registry split.official, three-fold CV in the paper without fold lists). Then lists the xlsx and every
case's two volumes; a member naming a test/validation folder, or a case with only one of its volumes, raises.
"""
from __future__ import annotations

import json
import re
import sys
import zipfile
from pathlib import Path

OUT = Path(__file__).with_name("imagetbad_members.json")
DS_ID = "imagetbad"
REF = "xiaoweixumedicalai/imagetbad/10"
PARTS = [f"imageTBAD.z{i:02d}" for i in range(1, 19)] + ["imageTBAD.change2zip"]
CASE = re.compile(r"^imageTBAD/(?P<id>\d+)_(?P<kind>image|label)\.nii\.gz$")
TABLE = "imageTBAD/TBAD_ct_info.xlsx"
SPLIT_WORD = re.compile(r"(^|[^a-z])(test|testing|val|valid|validation|fold|split|train|training)([^a-z]|$)", re.I)


def dest_dir() -> Path:
    """data_engine.download's destination for this ref (raw/<group>/_fetch/kaggle): the parts are unwrapped into its
    _parts/ (reused by the download, which deletes them) and members land below it."""
    from data_engine.download import raw_dir
    from data_engine.registry.ledger import load_entries
    return raw_dir(load_entries()[DS_ID]) / "_fetch" / "kaggle"


def archive():
    """(fetch, size) of the split archive over the wrapped parts (each unwrapped only when first read)."""
    from data_engine.download import check_budget
    from data_engine.fetchers import kaggle_wrapped_source, split_zip_view
    from data_engine.registry.ledger import assert_download_allowed
    assert_download_allowed(DS_ID, f"https://www.kaggle.com/datasets/{REF}")
    parts_dir = dest_dir() / "_parts"
    fetch, size, _ = split_zip_view([kaggle_wrapped_source(REF, p, parts_dir, check_budget) for p in PARTS])
    return fetch, size


def listing(infos: list[zipfile.ZipInfo]) -> list[dict]:
    return [{"name": i.filename, "bytes": i.file_size, "compressed": i.compress_size, "crc32": f"{i.CRC:08x}",
             "date": "%04d-%02d-%02d %02d:%02d:%02d" % i.date_time, "dir": i.is_dir()} for i in infos]


def select(names: list[str]) -> tuple[list[str], dict]:
    """(members to fetch, counts). Raises on anything that looks like split material or an unpaired case."""
    files = [n for n in names if not n.endswith("/")]
    flagged = [n for n in files if SPLIT_WORD.search(n)]
    if flagged:
        raise ValueError(f"members name a test/validation split, re-register the split first: {flagged[:5]}")
    cases: dict[int, dict[str, str]] = {}
    other = []
    for n in files:
        m = CASE.match(n)
        if m:
            cases.setdefault(int(m["id"]), {})[m["kind"]] = n
        elif n != TABLE:
            other.append(n)
    unpaired = sorted(i for i, k in cases.items() if set(k) != {"image", "label"})
    if unpaired:
        raise ValueError(f"cases without both volumes: {unpaired[:10]}")
    if TABLE not in files:
        raise ValueError(f"{TABLE} missing")
    keep = [TABLE] + [cases[i][kind] for i in sorted(cases) for kind in ("image", "label")]
    return keep, {"cases": len(cases), "case_ids": sorted(cases), "not_listed": sorted(other)}


def check_table(path: Path) -> dict:
    """Headers and row count of TBAD_ct_info.xlsx; raises if a header or cell names a split or fold."""
    from data_engine.adapters.custom.bmcells49 import read_xlsx
    book = read_xlsx(path)
    hits = [(s, k, v) for s, rows in book.items() for r in rows for k, v in r.items()
            if SPLIT_WORD.search(str(k)) or SPLIT_WORD.fullmatch(str(v).strip() or "-")]
    hits += [(s, k, "") for s, rows in book.items() for k in (rows[0] if rows else {}) if SPLIT_WORD.search(str(k))]
    if hits:
        raise ValueError(f"{TABLE} names a split or fold, re-register the split first: {hits[:5]}")
    return {s: {"rows": len(rows), "headers": list(rows[0]) if rows else []} for s, rows in book.items()}


def build() -> dict:
    from data_engine.fetchers import _RangeFile, remote_zip_members
    fetch, size = archive()
    with zipfile.ZipFile(_RangeFile(size, fetch)) as z:
        names = z.namelist()
    keep, counts = select(names)
    dest = dest_dir()
    remote_zip_members(f"kaggle:{REF}", [TABLE], dest, dest / "_members.json", fetch=fetch, size=size, workers=1)
    table = check_table(dest / TABLE)
    return {"group": "imagetbad", "source": f"kaggle:{REF}", "parts": PARTS, "archive_members": len(names),
            "rule": "TBAD_ct_info.xlsx (read first: no split or fold named) + every case's <N>_image.nii.gz and "
                    "<N>_label.nii.gz (no official split; a member naming a test/validation folder raises)",
            "table": table, "counts": counts, "n_members": len(keep), "members": keep}


def main(argv: list[str]) -> int:
    if "--list" in argv:
        from data_engine.fetchers import _RangeFile
        fetch, size = archive()
        with zipfile.ZipFile(_RangeFile(size, fetch)) as z:
            rows = listing(z.infolist())
        text = json.dumps({"source": f"kaggle:{REF}", "parts": PARTS, "members": rows}, indent=0)
        if "--out" in argv:
            Path(argv[argv.index("--out") + 1]).write_text(text + "\n")
        else:
            print(text)
        print(json.dumps({"archive_members": len(rows), "bytes": sum(r["bytes"] for r in rows),
                          "compressed": sum(r["compressed"] for r in rows)}), file=sys.stderr)
        return 0
    data = build()
    OUT.write_text(json.dumps(data, indent=0) + "\n")
    print(json.dumps({k: v for k, v in data.items() if k not in ("members", "counts")}))
    print(json.dumps({k: v for k, v in data["counts"].items() if k != "case_ids"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
