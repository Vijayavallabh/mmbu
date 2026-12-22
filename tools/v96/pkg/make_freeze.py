"""Write release/FREEZE_FINAL_<yyyymmdd>_n2.json or _n3.json after the gate's ADOPTED (tools/v96/INTERFACES.md section 8).
Adapted from scratch/rc6_t3/make_freeze_rc6.py and scratch/xp_t3/chain/make_freeze_x.py (same record structure). The
caller holds flock on <release>/.freeze.lock.

Checks before writing; any failure stops with 'FREEZE NOT WRITTEN' and writes nothing:
- a FREEZE_FINAL_*_<cand>.json of this package exists (a resumed chain): it must match the package; then exit 0;
- the newest FREEZE_FINAL_*.json (largest frozen_at) names --previous as this track's package, and every package it lists
  still matches it file by file;
- the package is read-only, holds no symbolic link, and equals <work>/sha256_readonly.txt = <work>/sha256_checked.txt;
- final.json's .status is ADOPTED (of its other fields only .prelook_sha256 is read; the file holds dev numbers), and it is
  a test record only in TEST mode; every exported weight file is older than final.json;
- the export's safetensors have the sha256 that the gate decided on: .weights of the prelook.json that final.json names
  (hashes only; no statistic is read or printed).
The FREEZE_FINAL files are listed again just before the write; a new one since then stops it (exit 75: run again). The
other track's entry and every older entry are carried over unchanged. Written once (O_EXCL), then 0444."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def files_of(d: Path) -> dict:
    paths = sorted(Path(d).iterdir())
    with ThreadPoolExecutor(max_workers=8) as ex:
        hashes = list(ex.map(sha256, paths))
    return {p.name: {"sha256": h, "bytes": p.stat().st_size} for p, h in zip(paths, hashes)}


def sha_list(f: Path) -> dict:
    return {n: h for h, n in (x.split("  ", 1) for x in f.read_text().splitlines())}


def stop(msg: str, rc: int = 1) -> None:
    print(f"FREEZE NOT WRITTEN: {msg}")
    sys.exit(rc)


def main() -> None:
    ap = argparse.ArgumentParser()
    for k in ("release", "cand", "run", "base-model", "package", "work", "previous", "export", "final", "code-commit",
              "chain", "now", "facts"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    test = os.environ.get("V96_TEST") == "1"
    rel, pkg, work = Path(a.release), Path(a.package), Path(a.work)
    track, other = ("track2", "track3") if a.cand == "n2" else ("track3", "track2")
    now = datetime.fromisoformat(a.now)
    new = rel / f"FREEZE_FINAL_{now:%Y%m%d}_{a.cand}.json"

    for p in [pkg, *sorted(pkg.iterdir())]:
        st = os.lstat(p)
        if stat.S_ISLNK(st.st_mode) or st.st_mode & 0o222:
            stop(f"{p} is a symbolic link or writable")
    if (work / "sha256_readonly.txt").read_bytes() != (work / "sha256_checked.txt").read_bytes():
        stop("sha256_readonly.txt differs from sha256_checked.txt")
    files = files_of(pkg)
    if {n: v["sha256"] for n, v in files.items()} != sha_list(work / "sha256_readonly.txt"):
        stop(f"{pkg} no longer matches sha256_readonly.txt")

    listed = sorted(rel.glob("FREEZE_FINAL_*.json"))
    recs = {f: json.loads(f.read_text()) for f in listed}
    for f, rec in recs.items():
        if rec["packages"].get(track, {}).get("dir") == str(pkg):
            if rec["packages"][track]["files"] != files:
                stop(f"{f} names this package with other files: stop and ask")
            if f.name.endswith(f"_{a.cand}.json"):
                print(f"exists and matches: {f} sha256 {sha256(f)}")
                return
    if new.exists():
        stop(f"{new} exists: never replaced")
    if not recs:
        stop(f"no FREEZE_FINAL_*.json in {rel}")
    if not test and any(r.get("test") is True for r in recs.values()):
        stop("a freeze record holds \"test\": true")
    old_f = max(recs, key=lambda f: datetime.fromisoformat(recs[f]["frozen_at"]))
    old = recs[old_f]
    pk = old["packages"]
    if pk[track]["dir"] != a.previous:
        stop(f"{old_f.name}'s {track} is {pk[track]['dir']}, not {a.previous}: the candidate changed; stop and ask")
    for key, entry in pk.items():
        if not Path(entry["dir"]).is_dir() or files_of(Path(entry["dir"])) != entry["files"]:
            stop(f"{entry['dir']} no longer matches {old_f.name} packages.{key}")

    final = Path(a.final)
    rec = json.loads(final.read_text())
    status, is_test, pre_sha = rec.get("status"), rec.get("test") is True, rec.get("prelook_sha256")
    del rec
    if status != "ADOPTED" or is_test != test:
        stop(f"{final}: status {status!r}, test record {is_test}")
    late = [p.name for p in Path(a.export).glob("*.safetensors") if p.stat().st_mtime > final.stat().st_mtime]
    if late:
        stop(f"{a.export}: {late} are newer than the decision")
    pre = final.with_name("prelook.json")
    if not pre.is_file() or sha256(pre) != pre_sha:
        stop(f"{pre} is not the prelook that {final} names")
    w = json.loads(pre.read_text()).get("weights") or {}
    decided = (w.get("runs") or {}).get(a.run) if a.cand == "n2" else ((w.get("soups") or {}).get(a.run) or {}).get("safetensors")
    if not decided or decided != {p.name: sha256(p) for p in Path(a.export).glob("*.safetensors")}:
        stop(f"{a.export}: its safetensors are not the ones that the gate decided on ({pre}, .weights)")

    facts = json.loads(Path(a.facts).read_text())
    params = json.loads((work / "param_count_final.json").read_text())["total"]
    prev = pk[track]
    entry = {"run": a.run, "base_model": a.base_model, "params": params, "dir": str(pkg), "n_files": len(files),
             "bytes": sum(v["bytes"] for v in files.values()), "files": files,
             "differs_from_previous": sorted(n for n in set(files) | set(prev["files"])
                                             if files.get(n, {}).get("sha256") != prev["files"].get(n, {}).get("sha256")),
             "previous_dir": prev["dir"], "training_rows": facts["rows"], "dataset_entries": facts["entries"]}
    if track == "track3":
        entry["multiplier"] = f"(4.66e9/P)^0.1 = {(4.66e9 / params) ** 0.1:.7f}"
        entry["soup_ingredients"] = facts["soup_ingredients"]
    tag = Path(prev["dir"]).name.split("_")[0]
    packages = {"track3": entry if track == "track3" else pk["track3"], "track2": entry if track == "track2" else pk["track2"],
                f"previous_{track}_{tag}": {**prev, "matches": f"{old_f.name} packages.{track}"}}
    for key in pk:
        if key not in ("track2", "track3"):
            packages.setdefault(key, pk[key])
    name = a.cand.upper()
    doc = {
        "kind": "mmbu_final_freeze", "frozen_at": now.isoformat(timespec="seconds"), "supersedes": old_f.name,
        "basis": (f"v9.6a gate decision: {name} ({a.run}) ADOPTED (docs/overhaul_addendum_newdata_2026-12-21.md section 5; "
                  f"{final}). The package was built, checked, frozen and uploaded privately by an unattended chain "
                  f"({a.chain}); validate --final has 0 errors; it is not yet independently verified. {other} is "
                  f"unchanged ({old_f.name} packages.{other}). Designation, publication and the final form are the "
                  "user's. Previous basis: " + str(old.get("basis", ""))),
        "code_commit": a.code_commit, "chain": {"path": a.chain, "sha256": sha256(Path(a.chain))},
        "gates": {**old.get("gates", {}), f"{track}_v96a_{name}": {"final": str(final), "sha256": sha256(final), "status": status}},
        "packages": packages}
    if test:
        doc["test"] = True
    if sorted(rel.glob("FREEZE_FINAL_*.json")) != listed:
        stop("a new FREEZE_FINAL file appeared during the checks", 75)
    fd = os.open(new, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(json.dumps(doc, indent=1) + "\n")
    os.chmod(new, 0o444)
    print(f"wrote {new} sha256 {sha256(new)}")


if __name__ == "__main__":
    main()
