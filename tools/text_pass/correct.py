"""Write a corrected copy of a frozen package: exact text corrections, everything else byte-identical.

  uv run python -m tools.text_pass.correct --package <release>/<package> --kind <kind> --check
  uv run python -m tools.text_pass.correct --package <release>/<package> --kind <kind> --out-root <release>/text_pass_<yyyymmdd>

corrections.json holds the package kinds (track, base model, run), the corrections (file, exact old and new text, how often
the old text must occur, the kinds it applies to), patterns that no text of any package may hold afterwards, and the parts
that must stay byte-identical (the published dev-set examples). Steps; any surprise refuses and leaves nothing behind:
1. The package is the one that <release>/FREEZE_FINAL_*.json froze, file by file (sha256), is read-only and flat, and is of
   the given kind. The oldest record that names it is the one that introduced it: its code_commit built it.
2. Every old text of the kind's corrections occurs exactly as often as stated, and no new text is there yet.
3. (Not with --check, which writes nothing.) The copy is written to <out-root>/<package name>_t1 (--suffix): weights are hard links, whose
   mode is never touched, corrected files are new, every other file is copied and compared with the freeze.
4. validate_submission --final of the building commit (git archive, so no checkout matters) runs on the package and on the
   copy: 0 errors, and the same report apart from the folder and its size.
5. <out-root>/TEXT_PASS_<package name>_t1.json records the sha256 of every file, what changed and what it derives from. It is
   not named FREEZE_FINAL_*: other chains take the newest file of that name in <release> as the current candidate.
Nothing is uploaded, and the package itself is never changed."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SPEC = Path(__file__).with_name("corrections.json")
SCHEMA = "mmbu-text-pass/1"
TEXTS = ("README.md", "MMBU_EVAL.md", "TRAINING_DATA.md")       # the generated texts: nothing else may be corrected
VALIDATE = """import json, sys
from pathlib import Path
import package.validate_submission as v
assert Path(v.__file__).resolve().is_relative_to(Path(sys.argv[1]).resolve()), v.__file__
print(json.dumps(v.validate(sys.argv[2], final=True), default=str))"""


class Refused(Exception):
    pass


def need(ok, msg: str) -> None:
    if not ok:
        raise Refused(msg)


def digest(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256(p: Path) -> str:
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def files_of(d: Path) -> dict:
    """{name: {sha256, bytes}} as the freeze records hold it."""
    paths = sorted(d.iterdir())
    with ThreadPoolExecutor(max_workers=8) as ex:
        return {p.name: {"sha256": h, "bytes": p.stat().st_size} for p, h in zip(paths, ex.map(sha256, paths))}


# --------------------------------------------------------------------------------------------------------- corrections
def load_spec(path: Path = SPEC) -> dict:
    spec = json.loads(path.read_text())
    need(spec.get("schema") == SCHEMA, f"{path}: schema {spec.get('schema')!r}, expected {SCHEMA!r}")
    ids = [c["id"] for c in spec["corrections"]]
    need(len(set(ids)) == len(ids), f"{path}: repeated correction ids")
    for c in spec["corrections"]:
        need(c["kinds"] and set(c["kinds"]) <= set(spec["kinds"]), f"{c['id']}: unknown or no package kind")
        need(c["file"] in TEXTS, f"{c['id']}: {c['file']} is not one of the generated texts")
        need(c["old"] and c["old"] != c["new"] and type(c["count"]) is int and c["count"] > 0, f"{c['id']}: malformed")
    return spec


def correct(texts: dict[str, bytes], spec: dict, kind: str) -> tuple[dict[str, bytes], list[dict]]:
    """The corrected files (only those that change) and the corrections made. texts: the package's TEXTS as bytes."""
    todo = [c for c in spec["corrections"] if kind in c["kinds"]]
    need(todo, f"no correction applies to {kind}")
    for c in todo:
        t = texts[c["file"]]
        n, old, new = t.count(c["old"].encode()), c["old"].encode(), c["new"].encode()
        need(n == c["count"], f"{c['id']}: old text found {n} times in {c['file']}, expected {c['count']}")
        need(not new or new in old or t.count(new) == 0, f"{c['id']}: the new text is already in {c['file']}")
    out = dict(texts)
    for c in todo:
        old, new = c["old"].encode(), c["new"].encode()
        need(out[c["file"]].count(old) == c["count"], f"{c['id']}: another correction touches the same text")
        out[c["file"]] = out[c["file"]].replace(old, new)
    for c in todo:
        need(c["new"].encode() in out[c["file"]], f"{c['id']}: another correction changed its new text")
    for p in spec["protected"]:
        at = [t[p["file"]].find(p["from"].encode()) for t in (texts, out)]
        need(min(at) >= 0, f"{p['file']}: no {p['from']!r}, where the protected part starts")
        need(texts[p["file"]][at[0]:] == out[p["file"]][at[1]:], f"{p['file']}: the protected part would change")
    for f in spec["forbidden"]:
        for name, t in out.items():
            m = re.search(f["pattern"], t.decode(), re.I)
            need(not m, f"{f['id']}: {name} line {t.decode()[:m.start()].count(chr(10)) + 1 if m else 0} still matches "
                        f"/{f['pattern']}/")
    return {n: t for n, t in out.items() if t != texts[n]}, todo


# ------------------------------------------------------------------------------------------------- the package's freeze
def frozen(package: Path, release: Path) -> dict:
    """The record that introduced the package: {record, record_sha256, key, entry, code_commit}. Every record that names
    the package must list the same files."""
    hits = []
    for f in sorted(release.glob("FREEZE_FINAL_*.json")):
        rec = json.loads(f.read_text())
        hits += [(datetime.fromisoformat(rec["frozen_at"]), f, k, e, rec.get("code_commit"))
                 for k, e in rec["packages"].items() if e.get("dir") == str(package)]
    need(hits, f"no FREEZE_FINAL_*.json in {release} names {package}")
    need(all(h[3]["files"] == hits[0][3]["files"] for h in hits), f"the freeze records disagree about {package}")
    _, f, key, entry, commit = min(hits, key=lambda h: h[0])
    need(re.fullmatch(r"[0-9a-f]{40}", str(commit)), f"{f.name} names no code commit")
    return {"record": str(f), "record_sha256": sha256(f), "key": key, "entry": entry, "code_commit": commit}


def check_package(package: Path, fr: dict) -> None:
    for p in [package, *sorted(package.iterdir())]:
        st = os.lstat(p)
        need(p == package or stat.S_ISREG(st.st_mode), f"{p} is not a regular file")
        need(not st.st_mode & 0o222, f"{p} is writable: only a frozen package is corrected")
    have, want = files_of(package), fr["entry"]["files"]
    need(have == want, f"{package} differs from {fr['record']}: "
                       f"{sorted(n for n in have.keys() | want.keys() if have.get(n) != want.get(n))}")


def check_kind(package: Path, entry: dict, spec: dict, kind: str) -> None:
    import yaml
    need(kind in spec["kinds"], f"unknown kind {kind!r}; known: {', '.join(spec['kinds'])}")
    want = spec["kinds"][kind]
    base = yaml.safe_load((package / "README.md").read_text().split("\n---", 1)[0])["base_model"]
    have = {"track": yaml.safe_load((package / "mmbu_eval.yaml").read_text())["track"],
            "base_model": base[0] if isinstance(base, list) and len(base) == 1 else base, "run": entry.get("run")}
    diff = {k: (have[k], v) for k, v in want.items() if v is not None and have[k] != v}
    need(not diff, f"{package.name} is not of kind {kind} (package, kind): {diff}")


# ---------------------------------------------------------------------------------------------------------- validation
def validate_with(commit: str, folders: list[Path]) -> list[dict]:
    """package.validate_submission --final of that commit, run from an archive of its package/ tree, per folder."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONSAFEPATH")}
    with tempfile.TemporaryDirectory(prefix="text-pass-code-") as d:
        tar = Path(d) / "code.tar"
        r = subprocess.run(["git", "-C", str(REPO), "archive", "-o", str(tar), commit, "package"], capture_output=True, text=True)
        need(r.returncode == 0, f"git archive {commit}: {r.stderr.strip()}")
        with tarfile.open(tar) as t:
            t.extractall(d, filter="data")
        out = []
        for f in folders:
            r = subprocess.run([sys.executable, "-B", "-c", VALIDATE, d, str(f)], cwd=d, env=env, capture_output=True, text=True)
            need(r.returncode == 0, f"validate_submission of {commit[:12]} failed on {f}: {r.stderr[-2000:]}")
            out.append(json.loads(r.stdout))
    return out


def same_report(old: dict, new: dict) -> bool:
    drop = ("repo", "size_bytes")
    return {k: v for k, v in old.items() if k not in drop} == {k: v for k, v in new.items() if k not in drop}


# ---------------------------------------------------------------------------------------------------------------- copy
def write_copy(package: Path, staging: Path, changed: dict[str, bytes]) -> dict[str, str]:
    """{file: linked | copied | corrected}. A linked weight shares its inode with the package: its mode is not touched."""
    how = {}
    for src in sorted(package.iterdir()):
        dst = staging / src.name
        if src.suffix == ".safetensors":
            os.link(src, dst, follow_symlinks=False)
            how[src.name] = "linked"
            continue
        if src.name in changed:
            dst.write_bytes(changed[src.name])
        else:
            shutil.copyfile(src, dst)
        dst.chmod(0o400)
        how[src.name] = "corrected" if src.name in changed else "copied"
    return how


def tool_state() -> dict:
    def git(*a: str) -> str:
        return subprocess.run(["git", "--no-optional-locks", "-C", str(REPO), *a], capture_output=True, text=True, check=True).stdout.strip()
    return {"commit": git("rev-parse", "HEAD"), "uncommitted": bool(git("status", "--porcelain", "--", "tools/text_pass"))}


def run(package: Path, kind: str, out_root: Path | None, spec_path: Path = SPEC, suffix: str = "_t1") -> dict:
    """out_root None: check only, nothing is written. Otherwise the copy, its validation and its record."""
    package = Path(os.path.abspath(package))
    release, spec = package.parent, load_spec(spec_path)
    need(package.is_dir() and not package.is_symlink(), f"{package} is not a package folder")
    if out_root is not None:
        out_root = Path(os.path.abspath(out_root))
        need(re.fullmatch(r"_t\d+", suffix), f"--suffix must be _t<number>, not {suffix!r}")
        dst, rec_path = out_root / (package.name + suffix), out_root / f"TEXT_PASS_{package.name}{suffix}.json"
        need(re.fullmatch(r"text_pass_\d{8}", out_root.name) and out_root.parent == release,
             f"--out-root must be {release}/text_pass_<yyyymmdd>")
        need(not dst.exists() and not rec_path.exists(), f"{dst} or its record exists: never replaced")
    fr = frozen(package, release)
    check_kind(package, fr["entry"], spec, kind)
    check_package(package, fr)
    texts = {n: (package / n).read_bytes() for n in TEXTS}
    changed, made = correct(texts, spec, kind)
    changes = [{"file": n, "old_sha256": digest(texts[n]), "new_sha256": digest(t), "bytes": [len(texts[n]), len(t)]}
               for n, t in sorted(changed.items())]
    if out_root is None:
        return {"checked_only": True, "package": str(package), "kind": kind, "corrections": [c["id"] for c in made],
                "changed_files": changes, "code_commit": fr["code_commit"], "freeze": fr["record"]}

    new_root = not out_root.exists()
    out_root.mkdir(exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{package.name}.", dir=out_root))
    try:
        how = write_copy(package, staging, changed)
        files, want = files_of(staging), fr["entry"]["files"]
        need(files.keys() == want.keys(), "the copy's file list differs from the package's")
        for n, v in files.items():
            need(v["sha256"] == digest(changed[n]) if n in changed else v == want[n], f"{n}: the copy differs")
        before, after = validate_with(fr["code_commit"], [package, staging])
        need(before["ok"], f"the package itself fails its final validation: {before['errors']}")
        need(after["ok"], f"the corrected copy fails the final validation: {after['errors']}")
        need(same_report(before, after), "the corrected copy's validation report differs from the package's")
        record = {
            "kind": "mmbu_text_pass_freeze", "written_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "basis": "Text corrections only: the weights and every file not listed in changed_files are byte-identical to the "
                     "package this one derives from. Not uploaded and not independently verified when this record was written.",
            "package": {**{k: v for k, v in fr["entry"].items()
                           if k not in ("dir", "files", "bytes", "n_files", "differs_from_previous", "previous_dir")},
                        "dir": str(dst), "package_kind": kind, "n_files": len(files),
                        "bytes": sum(v["bytes"] for v in files.values()),
                        "files": {n: {**v, "how": how[n]} for n, v in files.items()}},
            "derives_from": {"dir": str(package), "freeze": fr["record"], "freeze_sha256": fr["record_sha256"],
                             "freeze_key": fr["key"], "code_commit": fr["code_commit"]},
            "changed_files": changes, "corrections": [{k: v for k, v in c.items() if k != "kinds"} for c in made],
            "forbidden_absent": spec["forbidden"], "protected_unchanged": spec["protected"],
            "validation": {"code_commit": fr["code_commit"], "final": True, "same_report_as_the_original": True,
                           **{k: after[k] for k in ("ok", "errors", "warnings", "params")}},
            "tool": {**tool_state(), "correct_py_sha256": sha256(Path(__file__)), "corrections_sha256": sha256(spec_path)}}
        staging.rename(dst)
        dst.chmod(stat.S_IMODE(package.stat().st_mode))
    finally:
        if staging.exists():                    # refused: only our own staging folder goes (its links, not the weights)
            shutil.rmtree(staging)
            if new_root and not any(out_root.iterdir()):
                out_root.rmdir()
    fd = os.open(rec_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    rec_path.chmod(0o444)
    return {"written": str(dst), "record": str(rec_path), "record_sha256": sha256(rec_path), "kind": kind,
            "corrections": [c["id"] for c in made], "changed_files": changes, "warnings": after["warnings"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Corrected copy of a frozen package (exact text corrections only)")
    ap.add_argument("--package", type=Path, required=True)
    ap.add_argument("--kind", required=True, help="a package kind of corrections.json")
    ap.add_argument("--corrections", type=Path, default=SPEC)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true", help="check the package and every correction; write nothing")
    g.add_argument("--out-root", type=Path, help="<release>/text_pass_<yyyymmdd>")
    ap.add_argument("--suffix", default="_t1", help="of the copy's name: _t<number>")
    a = ap.parse_args(argv)
    try:
        if a.out_root and tool_state()["uncommitted"]:
            raise Refused("tools/text_pass has uncommitted changes: commit them, so that the record names the code")
        print(json.dumps(run(a.package, a.kind, a.out_root, a.corrections, a.suffix), indent=1, ensure_ascii=False))
    except Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
