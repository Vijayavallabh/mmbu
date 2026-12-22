"""The Hub side of the N2/N3 packaging chains (tools/v96/INTERFACES.md section 8). It never creates a repo, never makes
one public and never deletes a file. Adapted from scratch/xp_t3/chain/hf_upload_x.py and hf_verify_x.py.

  hub.py head --repo R --expect-dir D            read-only: exists, private, head, names at the head that D lacks
  hub.py precheck --repo R --track track2|track3 --freeze F     read-only: the head against the freeze (also stale names)
  hub.py upload --repo R --dir D --parent-commit SHA [--dry-run]    one new commit; prints {"repo","commit","private"}
  hub.py verify --repo R --track T --freeze F --commit SHA      read-only: exit 1 on any difference

upload = package.hub_upload.upload (same validation, token and upload_folder call) without its create_repo(exist_ok=True),
which would create a missing repo, and with parent_commit, so that it fails if the head moved since the precheck.
Verify rule (rc6's): private; exactly the frozen files plus .gitattributes; every LFS sha256 and size and every git blob
id equal to the freeze. --offline <json> {exists, private, head, files} replaces the Hub, in TEST mode only. The token is
never printed. Exit 0; 1 a difference, or the Hub could not be read."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def git_blob_sha1(p: Path) -> str:
    data = p.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def compare(pk: dict, remote: dict, private: bool) -> tuple[list[str], list[str]]:
    """(problems, names at the remote that the package lacks). remote: {name: {"lfs": {sha256, size} | None, "blob_id"}}."""
    expected = set(pk["files"])
    extra = sorted(set(remote) - expected - {".gitattributes"})
    problems = [] if private else ["the repo is PUBLIC"]
    problems += [f"extra files: {extra}"] if extra else []
    missing = sorted(expected - set(remote))
    problems += [f"missing files: {missing}"] if missing else []
    for name, meta in pk["files"].items():
        s = remote.get(name)
        if s is None:
            continue
        if s.get("lfs"):
            if (s["lfs"].get("sha256"), s["lfs"].get("size")) != (meta["sha256"], meta["bytes"]):
                problems.append(f"{name}: LFS sha256 or size differs")
            continue
        lp = Path(pk["dir"]) / name
        if sha256(lp) != meta["sha256"]:
            problems.append(f"{name}: the local file differs from the freeze")
        elif s.get("blob_id") != git_blob_sha1(lp):
            problems.append(f"{name}: git blob differs")
    return problems, extra


def listing(repo: str, revision: str | None, offline: Path | None) -> dict:
    """{exists, private, head, at, files}."""
    if offline:
        if os.environ.get("V96_TEST") != "1":
            sys.exit("--offline is for TEST mode only")
        doc = json.loads(offline.read_text())
        return {"exists": doc.get("exists", True), "private": doc.get("private"), "head": doc.get("head"),
                "at": revision or doc.get("head"), "files": doc.get("files", {})}
    from huggingface_hub import HfApi
    from huggingface_hub.errors import RepositoryNotFoundError
    from package.hub_upload import _token
    api = HfApi(token=_token())
    try:
        head = api.model_info(repo).sha
    except RepositoryNotFoundError:
        return {"exists": False, "private": None, "head": None, "at": None, "files": {}}
    info = api.model_info(repo, revision=revision or head, files_metadata=True)
    files = {}
    for s in info.siblings or []:
        lfs = s.lfs
        if lfs is not None:
            get = lfs.get if isinstance(lfs, dict) else (lambda k, o=lfs: getattr(o, k, None))
            lfs = {"sha256": get("sha256"), "size": get("size")}
        files[s.rfilename] = {"lfs": lfs, "blob_id": s.blob_id}
    return {"exists": True, "private": info.private is True, "head": head, "at": info.sha, "files": files}


def upload(a) -> int:
    from package.validate_submission import validate            # as package.hub_upload.upload
    if not re.fullmatch(r"[0-9a-f]{40}", a.parent_commit):
        sys.exit("--parent-commit must be the 40-hex head that the precheck saw")
    v = validate(a.dir)
    if not v["ok"]:
        sys.exit(f"{a.dir} fails package.validate_submission: {v['errors']}")
    kw = dict(folder_path=str(a.dir), repo_id=a.repo, repo_type="model", commit_message=a.message,
              parent_commit=a.parent_commit)
    if a.dry_run:
        print(json.dumps({"dry_run": True, "validate_ok": True, "upload_folder": kw}))
        return 0
    if os.environ.get("V96_TEST") == "1":
        sys.exit("TEST mode never uploads")
    from huggingface_hub import HfApi
    from package.hub_upload import _token
    api = HfApi(token=_token())
    if api.model_info(a.repo).private is not True:              # raises if the repo does not exist
        sys.exit(f"refusing to upload: {a.repo} is PUBLIC (publishing is the user's action)")
    print(json.dumps({"repo": a.repo, "commit": api.upload_folder(**kw).oid, "private": True}))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("head", "precheck", "upload", "verify"))
    ap.add_argument("--repo", required=True)
    ap.add_argument("--track", choices=("track2", "track3"))
    ap.add_argument("--freeze", type=Path)
    ap.add_argument("--expect-dir", type=Path)
    ap.add_argument("--dir", type=Path)
    ap.add_argument("--message", default="Upload model package")
    ap.add_argument("--parent-commit", default="")
    ap.add_argument("--commit")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--offline", type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "upload":
        return upload(a)
    if a.track and not a.repo.endswith("-" + a.track):
        sys.exit(f"{a.repo} is not {a.track}'s repo")
    r = listing(a.repo, a.commit, a.offline)
    out = {"repo": a.repo, "exists": r["exists"], "private": r["private"], "head": r["head"], "files_remote": len(r["files"])}
    if not r["exists"]:
        print(json.dumps(out))
        return 1 if a.cmd == "verify" else 0
    if a.cmd == "head":
        have = {p.name for p in a.expect_dir.iterdir()} | {".gitattributes"}
        print(json.dumps({**out, "stale": sorted(set(r["files"]) - have)}))
        return 0
    pk = json.loads(a.freeze.read_text())["packages"][a.track]
    problems, extra = compare(pk, r["files"], r["private"])
    if a.cmd == "precheck":
        print(json.dumps({**out, "stale": extra, "matches_freeze": not problems}))
        return 0
    if r["head"] != a.commit:
        problems.append(f"the head {r['head']} is not the uploaded commit {a.commit}")
    if r["at"] != a.commit:
        problems.append(f"files read at {r['at']}, not at {a.commit}")
    print(json.dumps({**out, "commit": a.commit, "files_frozen": len(pk["files"]), "problems": problems}))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
