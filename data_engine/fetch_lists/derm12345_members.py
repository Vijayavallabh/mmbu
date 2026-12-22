"""DERM12345 (registry derm12345_main_class): the NA-10 comparison with version 1.0 and the extraction list.

  uv run python -m data_engine.fetch_lists.derm12345_members ids       # after download pass 1 (the two training tables)
  uv run python -m data_engine.fetch_lists.derm12345_members members   # after each download pass that kept a training zip

Nothing here runs before the ledger stamp: the tables and zips are download refs of the entry, fetched by the guarded
downloader (NA-11). Version 1.0's training table is read once (NA-10: if it cannot be read in one attempt the entry is
not READY); no test metadata of any version is ever fetched or read.

Passes of `uv run python -m data_engine.download derm12345_main_class` (fetch_config derm12345.extract.include_from):
  1. No member list yet: derm12345_metadata_train.csv (version 2.1) and derm12345_metadata_train_v1.0.csv are fetched; both
     training zips are deferred. `ids` then reads both tables (training rows only), writes derm12345_v1_nontrain.json
     (the version-2.1 training ids that are not version-1.0 training ids, with their count: the entry's training_exclude
     list, NA-10) and an empty member list.
  2. derm12345_train_part_1.zip is fetched whole (Dataverse answers range requests only through an off-host redirect, which
     the range route refuses) and its md5 checked; with the empty list nothing is written and the downloader keeps the
     archive (ExtractStop). `members` reads its central directory (names only, no member data) and lists the image
     members whose stem is a kept training id.
  3. part 1 is extracted (listed members only) and deleted; part 2 is fetched and kept the same way; `members` adds its
     members (the record's description says the two parts merge into one folder, so their names do not collide; a
     collision stops `members`).
  4. part 2 is extracted (listed members only) and deleted.
A version-2.1 training id that was not a version-1.0 training id (for example an image moved from the version-1.0 test
split into training) is never listed, so its image is never written, opened or trained on; neither is any member that
the version-2.1 training table does not list.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path

import yaml

from data_engine.adapters.core import IMG_EXTS, SPLIT_ALIASES, AdapterError
from data_engine.adapters.custom.derm12345 import ROLES, id_key, norm, read_table

HERE = Path(__file__).resolve().parent
ENTRY_ID = "derm12345_main_class"
ENTRY = HERE.parent / "registry" / "datasets" / f"{ENTRY_ID}.yaml"
RAW = Path("/home/prachh/work/mmbu/raw/derm12345")
EXCLUDE_OUT = HERE / "derm12345_v1_nontrain.json"
MEMBERS_OUT = HERE / "derm12345_members.json"
ZIPS = ("derm12345_train_part_1.zip", "derm12345_train_part_2.zip")
# training_exclude pattern for the shard build: the file stem of a record's relpath (ids are matched by stem)
EXCLUDE_PATTERN = r"[^/\s]+(?=\.(?:jpe?g|png|bmp|tiff?)(?:\s|$))"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def is_train(value, split_map: dict | None = None) -> bool:
    v = str(value or "").strip()
    return ((split_map or {}).get(v) or SPLIT_ALIASES.get(v.lower())) == "train"


def training_rows(path: Path, args: dict, expected_rows: int | None = None, earlier: bool = False
                  ) -> tuple[dict[str, dict], dict, Counter]:
    """id -> row for the training rows of one table, its columns, and the split values counted (other rows are never
    used). An earlier version's table needs only the id and split columns (patient and label are compared if present)."""
    roles, optional = (("id", "split"), ("patient", "label")) if earlier else (ROLES, ())
    rows, cols = read_table(path, args, expected_rows, roles, optional)
    splits = Counter(str(r.get(cols["split"]) or "").strip() for r in rows)
    out = {id_key(r[cols["id"]]): r for r in rows if is_train(r.get(cols["split"]), args.get("split_map"))}
    return out, cols, splits


def compare(new: Path, old: Path, args: dict) -> tuple[dict, list[str]]:
    """The NA-10 comparison: training ids of version 2.1 that are not training ids of version 1.0 are excluded.
    Returns (the exclusion record, the kept ids)."""
    v21, c21, s21 = training_rows(new, args, args.get("expected_table_rows"))
    v10, c10, s10 = training_rows(old, args, earlier=True)   # version 1.0's own count is not known before the stamp
    if not v21 or not v10:
        raise AdapterError(f"derm12345: no training rows in {new.name if not v21 else old.name}")
    keep = sorted(set(v21) & set(v10))
    drop = sorted(set(v21) - set(v10))
    label_changed = (sum(norm(v21[k][c21["label"]]) != norm(v10[k][c10["label"]]) for k in keep)
                     if "label" in c10 else None)
    patient_changed = (sum(str(v21[k][c21["patient"]]).strip() != str(v10[k][c10["patient"]]).strip() for k in keep)
                       if "patient" in c10 else None)
    return {
        "entry": ENTRY_ID, "since": None,
        "rule": "NA-10 (docs/overhaul_addendum_newdata_2026-12-21.md): only ids that are training ids in version 2.1 and in "
                "version 1.0 are trained; every other version-2.1 training id is listed here (the entry's training_exclude) "
                "and its image is never extracted (fetch_config derm12345.extract.include_from)",
        "v21_table": new.name, "v21_sha256": sha256(new), "v21_split_values": dict(s21), "v21_columns": c21,
        "v10_table": old.name, "v10_sha256": sha256(old), "v10_split_values": dict(s10), "v10_columns": c10,
        "n_v21_train": len(v21), "n_v10_train": len(v10), "n_keep": len(keep),
        "v10_train_not_v21_train": len(set(v10) - set(v21)),
        "kept_label_changed": label_changed, "kept_patient_changed": patient_changed,
        "pattern": EXCLUDE_PATTERN, "count": len(drop), "ids": drop, "keep_sha256": names_sha(keep),
    }, keep


def names_sha(names) -> str:
    return hashlib.sha256("\n".join(sorted(names)).encode()).hexdigest()


def list_members(archive: Path, keep: set[str], v1_nontrain: set[str], table_ids: set[str]) -> tuple[list[str], dict]:
    """(listed member names, counts) of one training zip, from its central directory only (no member data is read)."""
    with zipfile.ZipFile(archive) as z:
        names = [i.filename for i in z.infolist() if not i.is_dir()]
    c = Counter(members=len(names))
    listed = []
    for n in names:
        p = Path(n)
        if "__MACOSX" in p.parts or p.name.startswith(".") or p.suffix.lower() not in IMG_EXTS:
            c["not_an_image"] += 1
            continue
        stem = p.stem
        if stem in keep:
            listed.append(n)
            c["listed"] += 1
        elif stem in v1_nontrain:
            c["v1_nontrain_not_listed"] += 1
        elif stem not in table_ids:
            c["not_in_training_table_not_listed"] += 1
        else:
            c["other_not_listed"] += 1                       # a training row that is not a training split row
    stems = Counter(Path(n).stem for n in listed)
    dup = sorted(s for s, k in stems.items() if k > 1)
    if dup:
        raise AdapterError(f"derm12345: {archive.name} holds {len(dup)} listed stem(s) twice, e.g. {dup[:5]}")
    return sorted(listed), dict(c)


def entry_args(entry_path: Path = ENTRY) -> dict:
    return dict(yaml.safe_load(entry_path.read_text())["adapter_args"])


def cmd_ids(raw: Path = RAW, args: dict | None = None, exclude_out: Path = EXCLUDE_OUT,
            members_out: Path = MEMBERS_OUT, since: str | None = None, force: bool = False) -> dict:
    args = args if args is not None else entry_args()
    if exclude_out.exists() and not force:
        raise SystemExit(f"{exclude_out.name} exists; the version-1.0 list is read once (NA-10). Use --force only to "
                         "rebuild it from the same files.")
    data, keep = compare(raw / args["table"], raw / args["v1_table"], args)
    data["since"] = since
    exclude_out.write_text(json.dumps(data, indent=0) + "\n")
    if not members_out.exists():
        members_out.write_text(json.dumps({"group": "derm12345", "keep_sha256": data["keep_sha256"], "n_keep": len(keep),
                                           "archives": {}, "members": []}, indent=0) + "\n")
    return {k: v for k, v in data.items() if k != "ids"}


def cmd_members(raw: Path = RAW, args: dict | None = None, exclude_out: Path = EXCLUDE_OUT,
                members_out: Path = MEMBERS_OUT) -> dict:
    args = args if args is not None else entry_args()
    excl = json.loads(exclude_out.read_text())
    v21, _, _ = training_rows(raw / args["table"], args, args.get("expected_table_rows"))
    rows, cols = read_table(raw / args["table"], args)
    table_ids = {id_key(r[cols["id"]]) for r in rows}
    drop = {id_key(i) for i in excl["ids"]}
    keep = set(v21) - drop
    if names_sha(keep) != excl["keep_sha256"]:
        raise AdapterError("derm12345: the training table changed since the version-1.0 comparison; rerun `ids --force`")
    state = json.loads(members_out.read_text())
    if state.get("keep_sha256") != excl["keep_sha256"]:
        raise AdapterError(f"derm12345: {members_out.name} was built for another comparison")
    present = [raw / "_downloads" / z for z in ZIPS if (raw / "_downloads" / z).is_file()]
    if not present:
        raise SystemExit("no training zip is kept in _downloads/ (the downloader keeps one only when no listed member "
                         "matched it)")
    others = {n for a, rec in state["archives"].items() for n in rec["members"]}
    for archive in present:
        listed, counts = list_members(archive, keep, drop, table_ids)
        clash = sorted(set(listed) & (others - set(state["archives"].get(archive.name, {}).get("members", []))))
        if clash:
            raise AdapterError(f"derm12345: {archive.name} repeats {len(clash)} member name(s) of the other part, "
                               f"e.g. {clash[:3]}")
        state["archives"][archive.name] = {"bytes": archive.stat().st_size, "counts": counts,
                                           "names_sha256": names_sha(listed), "members": listed}
    state["members"] = sorted({n for rec in state["archives"].values() for n in rec["members"]})
    listed_stems = {Path(n).stem for n in state["members"]}
    state["n_listed"] = len(state["members"])
    state["keep_without_member_so_far"] = len(keep - listed_stems)
    members_out.write_text(json.dumps(state, indent=0) + "\n")
    return {"archives": {a: rec["counts"] for a, rec in state["archives"].items()}, "n_listed": state["n_listed"],
            "keep_without_member_so_far": state["keep_without_member_so_far"]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["ids", "members"])
    ap.add_argument("--since", default=None, help="date written into the exclusion list (ids)")
    ap.add_argument("--force", action="store_true", help="rebuild the exclusion list from the same files (ids)")
    a = ap.parse_args(argv)
    out = cmd_ids(since=a.since, force=a.force) if a.step == "ids" else cmd_members()
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
