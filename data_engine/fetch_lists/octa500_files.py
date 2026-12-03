"""OCTA-500: the allow-list of the files the registry entries use (octa500_files.json, next to this module) and their
placement from the user's Hugging Face upload, which runs only AFTER the ledger stamp.

  uv run python -m data_engine.fetch_lists.octa500_files build            # HF metadata only -> octa500_files.json
  uv run python -m data_engine.fetch_lists.octa500_files place --dry-run  # the plan (needs an approved ledger row)
  uv run python -m data_engine.fetch_lists.octa500_files place            # places the files (approved rows only)

Release: IEEE DataPort 'OCTA-500' (open access, CC BY 4.0; registry octa500_disease and octa500_artery_vein_faz,
download_group octa500). Every archive of the release is password-protected. The user downloaded Label.zip,
OCTA_3mm_part3.zip, OCTA_6mm_part7.zip and OCTA_6mm_part8.zip, extracted them and uploaded the folders Label/, OCTA_3mm/
and OCTA_6mm/ to the user's HF dataset repo (REPO at REVISION, 2026-12-02 14:18-16:16 UTC in 192 commits: 187,802 files, no OCT
volume, which those four archives do not hold).

Selection (user decision 2026-12-01, docs/manual_downloads_round4_2026-11-30.md section F): only the subjects that are
training data in BOTH published splits, OCTA_6mm 10001-10180 and OCTA_3mm 10301-10440. arXiv 2012.07261 v1 (2020): 6mm
train 10001-10180 / val 10181-10200 / test 10201-10300; v3 (2022, the text of Medical Image Analysis 93:103092, 2024):
6mm train 10001-10240 / val 10241-10250 / test 10251-10300; both: 3mm train 10301-10440 / val 10441-10450 / test
10451-10500. Of those 320 subjects, 1,282 files:
  <subset>/Projection Maps/OCTA(ILM_OPL)/<id>.bmp       320   the OCTA maximum projection of the inner retina (the
                                                                paper's map B5, on which the 2D labels were drawn)
  Label/GT_Artery/<id>.bmp, GT_Vein/<id>.bmp, GT_FAZ/<id>.bmp   960   octa500_artery_vein_faz
  OCTA_6mm/Text labels.xlsx, OCTA_3mm/Text labels.xlsx      2     octa500_disease (one row per subject of the subset; the
                                                                adapter uses only the training ids' rows)
Never requested: any file of 10181-10300 or 10441-10500, the OCTA volumes (<subset>/OCTA/<id>/<n>.bmp), the other five
projection maps and the label folders GT_Capillary, GT_LargeVessel, GT_CAVF, GT_FAZ3D and GT_Layers.

build: HfApi.get_paths_info at REVISION (size, LFS sha256, git blob id; no file content). It raises when a path is
missing, a BMP has no LFS pointer or a size other than its subset's 8-bit BMP size (400 x 400: 161,078 bytes; 304 x 304:
93,494; SIZE_EXCEPTIONS lists the one exception of the listing), or when the byte-identical files differ from IDENTICAL.
place: a file is placed only for an entry whose ledger row is approved (assert_dataset_approved), after the guards
(assert_dataset_not_excluded, assert_allowed_hf_repo, assert_not_quarantined, check_budget). Each listed file is fetched
with hf_hub_download at REVISION into a hidden staging folder, and its size and sha256 (git blob sha1 for the two
workbooks) are checked against the list before it is moved to raw/octa500/_downloads/<repo path>; a file that fails is
deleted. One download_log.jsonl line per file (method hf_mirror_placement, with the revision and the repo's visibility).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = "jvv7/mmbu-user"
REVISION = "39cae9b4619d82ed37c7e42e5229bf1b7daa9d2e"     # head on 2026-12-03 (the OCTA-500 upload of 2026-12-02)
GROUP = "octa500"
OUT = Path(__file__).with_name("octa500_files.json")
DISEASE, STRUCTURES = "octa500_disease", "octa500_artery_vein_faz"
ENTRIES = (DISEASE, STRUCTURES)
TRAIN = {"OCTA_6mm": range(10001, 10181), "OCTA_3mm": range(10301, 10441)}
PROJECTION = "OCTA(ILM_OPL)"
LABEL_DIRS = ("GT_Artery", "GT_Vein", "GT_FAZ")
WORKBOOK = "Text labels.xlsx"
BMP_BYTES = {"OCTA_6mm": 161078, "OCTA_3mm": 93494}       # 8-bit BMP: 54-byte header, 1,024-byte palette, W x H pixels
SIZE_EXCEPTIONS = {"Label/GT_Vein/10391.bmp": 93496}      # 2 bytes longer (listing 2026-12-03); the adapter checks pixels
IDENTICAL = [[f"OCTA_3mm/Projection Maps/{PROJECTION}/10333.bmp", f"OCTA_3mm/Projection Maps/{PROJECTION}/10388.bmp"]]
PATH = re.compile(r"^(?:Label/(?P<label>GT_Artery|GT_Vein|GT_FAZ)|(?P<subset>OCTA_6mm|OCTA_3mm)/Projection Maps/"
                  r"OCTA\(ILM_OPL\))/(?P<id>\d{5})\.bmp$")


def subset_of(subject: int) -> str | None:
    """'OCTA_6mm' (10001-10300), 'OCTA_3mm' (10301-10500) or None."""
    return "OCTA_6mm" if 10001 <= subject <= 10300 else "OCTA_3mm" if 10301 <= subject <= 10500 else None


def training_id(subject: int) -> bool:
    """Training data in both published splits (module docstring)."""
    return any(subject in r for r in TRAIN.values())


def wanted() -> dict[str, dict]:
    """{repo path: {kind, subset, subject, entries}} of the 1,282 files the entries use."""
    out: dict[str, dict] = {}
    for subset, ids in TRAIN.items():
        out[f"{subset}/{WORKBOOK}"] = {"kind": "workbook", "subset": subset, "subject": None, "entries": [DISEASE]}
        for i in ids:
            out[f"{subset}/Projection Maps/{PROJECTION}/{i}.bmp"] = {"kind": "projection", "subset": subset,
                                                                    "subject": i, "entries": [DISEASE, STRUCTURES]}
            for lab in LABEL_DIRS:
                out[f"Label/{lab}/{i}.bmp"] = {"kind": lab, "subset": subset, "subject": i, "entries": [STRUCTURES]}
    return dict(sorted(out.items()))


def check_path(path: str) -> dict:
    """The wanted() record of a path; raises ValueError for any other path, above all one of a validation or test id."""
    want = wanted()
    if path not in want:
        m = PATH.match(path)
        if m and not training_id(int(m["id"])):
            raise ValueError(f"{path}: subject {m['id']} is validation or test material in a published split")
        raise ValueError(f"{path}: not on the OCTA-500 allow-list")
    rec = want[path]
    if rec["subject"] is not None and not training_id(rec["subject"]):      # defence in depth: TRAIN is the only source
        raise ValueError(f"{path}: subject {rec['subject']} is not a training id of both published splits")
    return rec


def select(meta: dict[str, dict]) -> dict:
    """The allow-list from HF metadata {repo path: {bytes, sha256 (LFS, or None), blob_id}} of at least the wanted paths.
    Raises ValueError on a missing path, a BMP without an LFS sha256, an LFS size that is not the file size, a BMP size
    other than BMP_BYTES / SIZE_EXCEPTIONS, a workbook without a git blob id, or identical files other than IDENTICAL."""
    want = wanted()
    missing = [p for p in want if p not in meta]
    if missing:
        raise ValueError(f"{len(missing)} wanted path(s) are not in the listing, e.g. {missing[:3]}")
    files: dict[str, dict] = {}
    for path, w in want.items():
        m = meta[path]
        rec = {"bytes": int(m["bytes"]), "kind": w["kind"], "subject": w["subject"], "entries": w["entries"]}
        if w["kind"] == "workbook":
            if m.get("sha256"):
                rec["sha256"] = m["sha256"]
            elif m.get("blob_id"):
                rec["git_blob_sha1"] = m["blob_id"]
            else:
                raise ValueError(f"{path}: neither an LFS sha256 nor a git blob id")
        else:
            if not m.get("sha256"):
                raise ValueError(f"{path}: no LFS sha256 (every BMP of the upload is an LFS file)")
            if m.get("lfs_bytes") is not None and int(m["lfs_bytes"]) != rec["bytes"]:
                raise ValueError(f"{path}: LFS size {m['lfs_bytes']} differs from the file size {rec['bytes']}")
            expected = SIZE_EXCEPTIONS.get(path, BMP_BYTES[w["subset"]])
            if rec["bytes"] != expected:
                raise ValueError(f"{path}: {rec['bytes']} bytes, expected {expected} (an 8-bit BMP of the subset's size)")
            rec["sha256"] = m["sha256"]
        files[path] = rec
    by: dict[str, list[str]] = defaultdict(list)
    for path, rec in files.items():
        if rec.get("sha256"):
            by[rec["sha256"]].append(path)
    groups = sorted(sorted(g) for g in by.values() if len(g) > 1)
    if groups != sorted(sorted(g) for g in IDENTICAL):
        raise ValueError(f"byte-identical files {groups} differ from the recorded {IDENTICAL}")
    kinds = Counter(r["kind"] for r in files.values())
    return {"dataset": "OCTA-500, IEEE DataPort (open access, CC BY 4.0; doi:10.21227/fe1k-td03)",
            "repo": REPO, "revision": REVISION,
            "route": "the user's upload of the release extracted from Label.zip, OCTA_3mm_part3.zip, OCTA_6mm_part7.zip and "
                     "OCTA_6mm_part8.zip (2026-12-02); placed only after the ledger stamp (fetch_lists/octa500_files.py "
                     "place)",
            "selection": "subjects that are training data in both published splits: OCTA_6mm 10001-10180, OCTA_3mm "
                         "10301-10440 (user decision 2026-12-01); their OCTA(ILM_OPL) projection map and GT_Artery, GT_Vein "
                         "and GT_FAZ labels, and the two text-label workbooks",
            "checks": "bytes and LFS sha256 (git blob sha1 for the non-LFS workbooks) from HfApi.get_paths_info at the "
                      "revision; no file content was read",
            "n_files": len(files), "bytes": sum(r["bytes"] for r in files.values()),
            "counts": dict(sorted(kinds.items())),
            "subjects": {s: [r.start, r.stop - 1, len(r)] for s, r in TRAIN.items()},
            "identical_groups": groups,
            "files": files}


def build() -> dict:
    """select() on live HF metadata at REVISION (paths-info only)."""
    from huggingface_hub import HfApi
    api = HfApi()
    paths = list(wanted())
    meta: dict[str, dict] = {}
    for k in range(0, len(paths), 200):
        for attempt in range(4):
            try:
                res = api.get_paths_info(REPO, paths[k:k + 200], repo_type="dataset", revision=REVISION)
                break
            except Exception:                              # noqa: BLE001 - transient API errors: retried, then raised
                if attempt == 3:
                    raise
                time.sleep(5 * (attempt + 1))
        for r in res:
            lfs = getattr(r, "lfs", None)
            meta[r.path] = {"bytes": r.size, "sha256": lfs.sha256 if lfs else None,
                            "lfs_bytes": lfs.size if lfs else None, "blob_id": getattr(r, "blob_id", None)}
    data = select(meta)
    data["checked"] = time.strftime("%Y-%m-%d")
    return data


def dumps(data: dict) -> str:
    """The list as JSON with one line per file, in path order (diff-friendly, like the other fetch lists)."""
    head = [f"{json.dumps(k)}: {json.dumps(v, sort_keys=True)}," for k, v in sorted(data.items()) if k != "files"]
    files = [f"{json.dumps(p)}: {json.dumps(data['files'][p], sort_keys=True)}" for p in sorted(data["files"])]
    return "\n".join(["{", *head, '"files": {', ",\n".join(files), "}", "}"]) + "\n"


def load(path: Path = OUT) -> dict:
    data = json.loads(Path(path).read_text())
    if data.get("repo") != REPO or data.get("revision") != REVISION:
        raise ValueError(f"{path}: repo / revision {data.get('repo')}@{data.get('revision')} is not {REPO}@{REVISION}")
    for p in data["files"]:
        check_path(p)
    if set(data["files"]) != set(wanted()):
        raise ValueError(f"{path}: the listed files differ from wanted()")
    return data


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_blob_sha1(path: Path) -> str:
    """The git object id of a file's bytes (what the Hub reports for a non-LFS file)."""
    h = hashlib.sha1()
    h.update(f"blob {Path(path).stat().st_size}\0".encode())
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(path: Path, rec: dict) -> list[str]:
    """Problems of a local copy against its allow-list record ([] when it matches)."""
    size = Path(path).stat().st_size
    if size != rec["bytes"]:
        return [f"{size} bytes, listed {rec['bytes']}"]
    if rec.get("sha256"):
        return [] if sha256_file(path) == rec["sha256"] else ["sha256 differs from the listed LFS sha256"]
    if rec.get("git_blob_sha1"):
        return [] if git_blob_sha1(path) == rec["git_blob_sha1"] else ["git blob sha1 differs from the listed blob id"]
    return ["the record has no checksum"]


def _approved(eid: str, ledger: dict, entries: dict) -> bool:
    from data_engine.guard import ComplianceError
    from data_engine.registry.ledger import assert_dataset_approved
    try:
        assert_dataset_approved(eid, ledger, entries)
        return True
    except ComplianceError:
        return False


def _hf_fetch(path: str, stage: Path) -> Path:
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(REPO, path, repo_type="dataset", revision=REVISION, local_dir=stage))


def _visibility() -> str:
    from huggingface_hub import HfApi
    return "private" if HfApi().dataset_info(REPO, revision=REVISION).private else "public"


def place(raw_root: Path | None = None, dry_run: bool = False, workers: int = 4, allow: dict | None = None,
          ledger: dict | None = None, entries: dict | None = None, fetch=None, visibility=None) -> dict:
    """Place the allow-listed files of the approved entries (module docstring). fetch(path, stage) -> local file and
    visibility() -> 'public' | 'private' default to the Hub; tests pass fakes."""
    from data_engine.download import RAW, check_budget
    from data_engine.guard import ComplianceError, assert_allowed_hf_repo, assert_dataset_not_excluded, assert_not_quarantined
    from data_engine.registry.ledger import load_entries, load_ledger
    entries = load_entries() if entries is None else entries
    ledger = load_ledger() if ledger is None else ledger
    allow = load() if allow is None else allow
    for eid in ENTRIES:
        assert_dataset_not_excluded(entries[eid]["name"])
    approved = sorted(e for e in ENTRIES if _approved(e, ledger, entries))
    if not approved:
        raise ComplianceError(f"no OCTA-500 ledger row is approved ({', '.join(ENTRIES)}); nothing is placed")
    plan = {p: r for p, r in allow["files"].items() if set(r["entries"]) & set(approved)}
    for p in plan:
        check_path(p)
    root = Path(raw_root or RAW) / GROUP
    drop = root / "_downloads"
    assert_not_quarantined(drop)
    todo = {p: r for p, r in plan.items() if not ((drop / p).exists() and not verify(drop / p, r))}
    summary = {"approved_entries": approved, "planned": len(plan), "to_fetch": len(todo),
               "bytes_to_fetch": sum(r["bytes"] for r in todo.values()), "dry_run": dry_run}
    if dry_run or not todo:
        return {**summary, "placed": 0, "rejected": {}}
    assert_allowed_hf_repo(REPO, purpose="train")
    check_budget(summary["bytes_to_fetch"] / 1e9, Path(raw_root or RAW))
    vis = (visibility or _visibility)()
    fetch = fetch or _hf_fetch
    stage = drop / ".hf_staging"                           # hidden: data_engine.download.manual_files never lists it
    stage.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    def one(item):
        path, rec = item
        t0 = time.time()
        final = drop / path
        final.unlink(missing_ok=True)                      # a copy that failed verify() above is replaced
        problems: list[str] = []
        try:
            got = Path(fetch(path, stage))
            assert_not_quarantined(got)
            problems = verify(got, rec)
            if problems:
                got.unlink(missing_ok=True)
            else:
                final.parent.mkdir(parents=True, exist_ok=True)
                os.replace(got, final)
        except Exception as e:                             # noqa: BLE001 - one failed file must not stop the others
            problems = [f"{type(e).__name__}: {str(e)[:200]}"]
        line = {"dataset_id": sorted(set(rec["entries"]) & set(approved))[0],
                "entries": sorted(set(rec["entries"]) & set(approved)), "group": GROUP, "method": "hf_mirror_placement",
                "repo": REPO, "revision": REVISION, "repo_visibility_at_placement": vis, "file": path,
                "repo_path": path, "bytes": rec["bytes"],
                **({"sha256": rec["sha256"]} if rec.get("sha256") else {"git_blob_sha1": rec.get("git_blob_sha1")}),
                "placed": not problems, "problems": problems, "seconds": round(time.time() - t0, 2),
                "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "note": "OCTA-500 file from the user's upload of the extracted IEEE DataPort release, placed after the "
                        "ledger stamp from the pinned revision; size and checksum verified against "
                        "data_engine/fetch_lists/octa500_files.json"}
        with lock:
            with open(root / "download_log.jsonl", "a") as f:
                f.write(json.dumps(line) + "\n")
        return path, problems

    rejected = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for path, problems in ex.map(one, sorted(todo.items())):
            if problems:
                rejected[path] = problems
    shutil.rmtree(stage, ignore_errors=True)
    return {**summary, "placed": len(todo) - len(rejected), "rejected": rejected}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m data_engine.fetch_lists.octa500_files")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build", help="write octa500_files.json from HF metadata (no file content)")
    p = sub.add_parser("place", help="place the files of the approved entries (after the ledger stamp)")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        data = build()
        tmp = OUT.with_name(OUT.name + ".part")
        tmp.write_text(dumps(data))
        tmp.rename(OUT)
        print(json.dumps({k: v for k, v in data.items() if k != "files"}, indent=1))
        return 0
    res = place(dry_run=a.dry_run, workers=a.workers)
    print(json.dumps(res, indent=1))
    return 1 if res["rejected"] else 0


if __name__ == "__main__":
    sys.exit(main())
