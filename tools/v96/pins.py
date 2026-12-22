"""The pins of the new-data wave v9.6a (candidates N3 and N2): reads and checks tools/v96/PINS.txt, and no other pins file.

  uv run --no-sync python tools/v96/pins.py check-pins --stage 1|2

Rules: docs/overhaul_addendum_newdata_2026-12-21.md section 5.6 and NA-15. Stage 1 is committed before the round's GO,
stage 2 after the freeze and before the first N export is scored; --stage 2 checks both stages. Read-only.
Exit 0: 'PINS OK ...'. Exit 2: 'PINS REFUSED ...' (every problem on stderr). It refuses while
  - PINS.txt differs from the file committed at HEAD of this checkout, or holds an unknown, missing or repeated key, or a
    key in the wrong stage's block;
  - a key of a requested stage reads TO_FILL, reads ABSENT (a filled value for OOD_V3 only) or has the wrong form;
  - a pinned file, git blob, eval/, the addendum's rule sections, the proxy ids or M1's images differ from their pin.
Two kinds of pins are named and never opened here: rc5's dev aggregates (only the gate reads them, at its final phase)
and X's record paths (nobody reads X before its decision).
v9/mixture_v9.yaml is pinned as it was before the round; the round appends '  <id>: <scale>' lines at the end of
dataset_scale (NA-2). So the file must be the pinned bytes, or give them back when those lines are taken out; each line
must name an id that the file does not hold yet, and a scale of 1.0, 0.5, 0.25, 0.15 or 0.1 (section 3.7).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PINS_REL = "tools/v96/PINS.txt"
TO_FILL, ABSENT = "TO_FILL", "ABSENT"
BLOCK = re.compile(r"# === STAGE ([12])\b.*")
PIN_LINE = re.compile(r"([A-Z][A-Z0-9_]*)=(.*)")
# an appended dataset_scale line: a new id, one of the five size scales of section 3.7 and at most a comment
SCALE_LINE = re.compile(rb"  ([a-z0-9_]+): (?:1\.0|0\.5|0\.25|0\.15|0\.1)(?: +#.*)?\n")
OLD_SCALE = re.compile(rb"  ([^\s#:]+):.*\n")
FORM = {"file": r"[0-9a-f]{64}  /\S+", "blob": r"[0-9a-f]{40}  [A-Za-z0-9_./-]+", "hex64": r"[0-9a-f]{64}",
        "hex40": r"[0-9a-f]{40}", "path": r"/\S+", "int": r"[0-9]+", "text": r"\S.*", "yesno": r"yes|no",
        "file_or_absent": r"[0-9a-f]{64}  /\S+|ABSENT",
        "time": r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+01:00"}

# key -> kind, per stage: exactly the items of section 5.6
KINDS = {
    1: {
        "text": "PINS_FORMAT APPROVAL RULES_DOC X_PASS_WORD RC5_T3_RUN RC5_T2_RUN F1_RUN "
                "N3_SEEDS N3_RUNS N3_SOUP N3_SUBSOUP N3_GPUS N3_GPUS36_LAUNCH_PLUS_HOURS N3_RECIPE N2_RUN N2_GPUS N2_RECIPE NS_N2_RATE_PERCENT",
        "int": "RULES_BYTES N3_MIN_RUNS N3_GPUS_PER_RUN N2_SEED N2_GPU_COUNT CUTOFF_READY_STAMP1_PLUS_HOURS",
        "hex40": "RULES_COMMIT EVAL_TREE",
        "hex64": "RULES_TEXT_SHA256 PROXY_IDS1_SHA256 PROXY_IDS2_SHA256 M1_IMAGES_SHA256 RC5T3_DEV_AGG_SHA256 "
                 "RC5T2_DEV_AGG_SHA256",
        "blob": "CODE_TRAIN_REWARDS CODE_TRAIN_PREPARE_RL CODE_TAXONOMY CODE_GUARD CODE_SOUP CODE_WISE "
                "CODE_SAFETENSORS_IO CODE_EXPORT CODE_PARAM_COUNT CODE_TRAIN_PREPARE_DATA CODE_LEDGER "
                "CODE_ENV_TRAIN_SH CODE_ENV_TRAIN_LOCK RECIPE_SFT_SH RECIPE_TRAINABLE_ARGS",
        "file": "OPTION_S_GATE V94_FREEZE_MANIFEST MSVID_P1 MSVID_P2 NEW5_P1 NEW5_P2 NEW6_P1 NEW6_P2 PROXY_P1 PROXY_P2 "
                "MSD01_P1 MSD01_P2 M1_ITEMS M1_CONSTANT XCHECK MIXTURE_PRE F1_PRELOOK F1_FINAL G5_PRELOOK V_PRELOOK "
                "RC5T3_MSVID_REPORT RC5T3_MSVID_PENDING RC5T3_MSVID_VERDICTS RC5T3_MSVID_P1_PREDS RC5T3_MSVID_P2_PREDS "
                "RC5T3_PROXY_P1_PREDS RC5T3_PROXY_P2_PREDS RC5T3_NEW5_P1_PREDS RC5T3_NEW5_P2_PREDS RC5T3_NEW6_P1_PREDS "
                "RC5T3_NEW6_P2_PREDS "
                "RC5T2_MSVID_REPORT RC5T2_MSVID_PENDING RC5T2_MSVID_VERDICTS RC5T2_MSVID_P1_PREDS RC5T2_MSVID_P2_PREDS "
                "RC5T2_PROXY_P1_PREDS RC5T2_PROXY_P2_PREDS RC5T2_NEW5_P1_PREDS RC5T2_NEW5_P2_PREDS RC5T2_NEW6_P1_PREDS "
                "RC5T2_NEW6_P2_PREDS NS_N2_RECORD",
        "path": "RC5T3_DEV_AGG RC5T2_DEV_AGG X_PRELOOK X_FINAL",
        "yesno": "NS_N2_GATES",
        "time": "CUTOFF_READY_EARLIEST CUTOFF_READY_LATEST CUTOFF_FREEZE_N2_N3 CUTOFF_FREEZE_N2_ALONE "
                "CUTOFF_LAST_TRAIN_START CUTOFF_N3_GPUS36_STOP CUTOFF_N3 CUTOFF_N3_FOURTH_EXPORT CUTOFF_N2 CUTOFF_X_DUE UPLOAD_TARGET "
                "UPLOAD_LATEST"},
    2: {
        "file": "N_GATE N_GATE_TESTS EVAL_JOB N2_TRAIN_CHAIN N3_TRAIN_CHAIN N2_PACKAGE_CHAIN N3_PACKAGE_CHAIN "
                "V96A_FREEZE_MANIFEST V96A_VERIFIED READY_LIST MIXTURE_POST NEW7_P1 NEW7_P2 XCHECK_EXT7 "
                "XCHECK_DETAIL_V96A M1_VALIDITY_V96A NONTHINK_TEMPLATE DEV_SNAPSHOT_EVAL",
        "path": "EVAL_JOB_LOG N2_TRAIN_LOG N3_TRAIN_LOG N2_PACKAGE_LOG N3_PACKAGE_LOG JUDGE_SNAPSHOT",
        "blob": "PINS_PY V95_GATE_LIB",
        "int": "V96A_ROWS",
        "hex64": "PROXY96_IDS1_SHA256 PROXY96_IDS2_SHA256",
        "file_or_absent": "OOD_V3"}}
KIND = {s: {k: kind for kind, keys in kinds.items() for k in keys.split()} for s, kinds in KINDS.items()}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git(repo: Path, *args: str) -> tuple[int, bytes]:
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"})
    return r.returncode, r.stdout


def parse(text: str) -> tuple[dict[str, str], dict[str, int], list[str]]:
    """(key -> value, key -> the stage block it stands in, problems)."""
    pins, block, probs, stage = {}, {}, [], 0
    for n, line in enumerate(text.splitlines(), 1):
        if m := BLOCK.fullmatch(line):
            stage = int(m.group(1))
        elif line.strip() and not line.startswith("#"):
            m = PIN_LINE.fullmatch(line)
            if not m:
                probs.append(f"line {n} is not a whole KEY=value line")
            elif m.group(1) in pins:
                probs.append(f"{m.group(1)} is given twice")
            else:
                pins[m.group(1)], block[m.group(1)] = m.group(2), stage
    return pins, block, probs


def read_pins(repo: Path = REPO, stage: int = 2) -> tuple[dict[str, str], list[str]]:
    """PINS.txt as committed at HEAD, with every key of the stages 1..stage, each in its stage's block. A stage-2 key may
    still be missing at stage 1: the coordinator adds the later stage-2 keys to PINS.txt."""
    f = repo / PINS_REL
    if not f.is_file():
        return {}, [f"{PINS_REL} is missing"]
    data = f.read_bytes()
    rc, committed = git(repo, "show", f"HEAD:{PINS_REL}")
    pins, block, probs = parse(data.decode())
    if rc != 0 or committed != data:
        probs.append(f"{PINS_REL} differs from the file committed at HEAD (the pins are read only as committed)")
    want = {k: s for s in KIND for k in KIND[s]}
    probs += [f"{k} is missing" for k in want if k not in pins and want[k] <= stage]
    probs += [f"{k} is not a known key" for k in pins if k not in want]
    probs += [f"{k} stands outside the STAGE {want[k]} block" for k in pins if k in want and block[k] != want[k]]
    return pins, probs


def rule_sections(doc: str) -> str:
    """Sections 5 and 6 of the addendum: from the section 5 heading to the next '## ' heading after section 6, or the
    end of the file."""
    lines = doc.splitlines(keepends=True)
    heads = [i for i, x in enumerate(lines) if x.startswith("## ")]
    at = [i for i in heads if lines[i].startswith("## 5. Pre-registered decision rules")]
    after = [i for i in heads if at and i > at[0]]
    if len(at) != 1 or not after or not lines[after[0]].startswith("## 6. "):
        raise ValueError("no single '## 5. Pre-registered decision rules' heading followed by '## 6. '")
    return "".join(lines[at[0]:after[1] if len(after) > 1 else None])


def mixture_is_pre_round(data: bytes, pinned: str) -> bool:
    """The pinned bytes themselves, or the pinned bytes plus scale lines of new ids at the end of dataset_scale (YAML
    keeps the last of two lines with one id, so a repeated id would change an old scale)."""
    lines = data.splitlines(keepends=True)
    end = next((i for i, x in enumerate(lines) if x.startswith(b"size_line_prob:")), 0)
    start = end
    while sha256(b"".join(lines[:start] + lines[end:])) != pinned:
        if start == 0 or not SCALE_LINE.fullmatch(lines[start - 1]):
            return False
        start -= 1
    old = lines[next((i for i, x in enumerate(lines) if x.startswith(b"dataset_scale:")), start):start]
    ids = [m.group(1) for m in map(OLD_SCALE.fullmatch, old) if m]
    ids += [SCALE_LINE.fullmatch(x).group(1) for x in lines[start:end]]
    return start == end or len(set(ids)) == len(ids)


def m1_images_digest(items: Path) -> str:
    """The digest of tools/v95/v95_gate.py (m1_images_digest): sorted '<relative path>\\t<sha256>\\n' lines."""
    images = {Path(json.loads(x)["image"]) for x in items.read_text().splitlines() if x.strip()}
    return sha256("".join(sorted(f"{p.relative_to(items.parent).as_posix()}\t{sha256(p.read_bytes())}\n"
                                 for p in images)).encode())


def proxy_id_digests(pins: dict[str, str], repo: Path) -> tuple[str, str]:
    """sha256 of the sorted unseen_v92 ids unseen by v9.4, Pass 1 and Pass 2: option_s_gate.proxy_rows (the pinned,
    verified file), as the V95 gate calls it."""
    path = {k: Path(pins[k].split("  ")[1]) for k in ("OPTION_S_GATE", "V94_FREEZE_MANIFEST", "XCHECK")}
    spec = importlib.util.spec_from_file_location("option_s_gate_v96pins", path["OPTION_S_GATE"])
    og = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(og)
    cwd = Path.cwd()
    os.chdir(repo)                       # option_s_gate imports the repository's modules from the working directory
    try:
        rows = og.proxy_rows("unseen_v92", og.rows_per_dataset(path["V94_FREEZE_MANIFEST"], "v9.4 freeze"),
                             og.load_xcheck(path["XCHECK"], [], None))
    finally:
        os.chdir(cwd)
    return tuple(sha256("".join(i + "\n" for i in sorted(rows[k])).encode()) for k in ("ids1", "ids2"))


def check(stage: int, repo: Path = REPO, may_be_open: tuple[str, ...] = ()) -> tuple[dict[str, str], list[str]]:
    """(pins, problems) for the stages 1..stage; no problem = the pins hold. Files are hashed only if every form is
    right. may_be_open: keys that may still read TO_FILL (OOD_V3, for the comparators' scoring)."""
    pins, probs = read_pins(repo, stage)
    kind = {k: v for s in range(1, stage + 1) for k, v in KIND[s].items()
            if k in pins and not (k in may_be_open and pins[k] == TO_FILL)}
    for k, how in kind.items():
        if pins[k].strip() == TO_FILL:
            probs.append(f"{k} is TO_FILL")
        elif pins[k].strip() == ABSENT and how != "file_or_absent":
            probs.append(f"{k} is ABSENT, a value that only OOD_V3 may have")
        elif not re.fullmatch(FORM[how], pins[k]):
            probs.append(f"{k}={pins[k][:60]} does not have the form '{how}'")
        elif how == "time":
            try:
                dt.datetime.fromisoformat(pins[k])
            except ValueError:
                probs.append(f"{k}={pins[k]} is not a time")
    if probs:
        return pins, probs
    for k, how in kind.items():
        if how in ("file", "file_or_absent") and pins[k] != ABSENT:
            sha, path = pins[k].split("  ")
            if not Path(path).is_file():
                probs.append(f"{k}: {path} is missing")
                continue
            data = Path(path).read_bytes()
            if not (mixture_is_pre_round(data, sha) if k == "MIXTURE_PRE" else sha256(data) == sha):
                probs.append(f"{k}: {path} has sha256 {sha256(data)[:12]}.. now, pinned {sha[:12]}..")
        elif how == "blob":
            blob, rel = pins[k].split("  ")
            now = [git(repo, *a)[1].decode().strip() for a in (("rev-parse", f"HEAD:{rel}"), ("hash-object", rel))]
            if now != [blob, blob]:
                probs.append(f"{k}: {rel} is blob {now[0][:12]} at HEAD and {now[1][:12]} in the checkout, pinned "
                             f"{blob[:12]}")
    if git(repo, "rev-parse", "HEAD:eval")[1].decode().strip() != pins["EVAL_TREE"] or \
            git(repo, "status", "--porcelain", "--", "eval/") != (0, b""):
        probs.append("EVAL_TREE: eval/ is not the pinned tree, or has uncommitted changes")
    doc = pins["RULES_DOC"]
    for where, (rc, raw) in {pins["RULES_COMMIT"][:12]: git(repo, "show", f"{pins['RULES_COMMIT']}:{doc}"),
                             "HEAD": git(repo, "show", f"HEAD:{doc}"),
                             "the checkout": (0, (repo / doc).read_bytes() if (repo / doc).is_file() else b"")}.items():
        try:
            text = rule_sections(raw.decode()).encode()
        except ValueError as e:
            probs.append(f"RULES_TEXT_SHA256: {doc} at {where}: {e}")
            continue
        if (str(len(text)), sha256(text)) != (pins["RULES_BYTES"], pins["RULES_TEXT_SHA256"]):
            probs.append(f"RULES_TEXT_SHA256: sections 5-6 at {where} are {len(text)} bytes, sha256 "
                         f"{sha256(text)[:12]}.., pinned {pins['RULES_BYTES']} bytes, {pins['RULES_TEXT_SHA256'][:12]}..")
    if not probs:                        # both read files that are known to be the pinned ones by now
        if m1_images_digest(Path(pins["M1_ITEMS"].split("  ")[1])) != pins["M1_IMAGES_SHA256"]:
            probs.append("M1_IMAGES_SHA256: the images of M1's items differ from the pin")
        if proxy_id_digests(pins, repo) != (pins["PROXY_IDS1_SHA256"], pins["PROXY_IDS2_SHA256"]):
            probs.append("PROXY_IDS*_SHA256: the proxy ids unseen by v9.4 differ from the pin")
    return pins, probs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check the pins of the v9.6a wave (tools/v96/PINS.txt).")
    c = ap.add_subparsers(dest="cmd", required=True).add_parser("check-pins")
    c.add_argument("--stage", type=int, choices=(1, 2), required=True)
    a = ap.parse_args(argv)
    pins, probs = check(a.stage)
    for p in probs:
        print(f"  {p}", file=sys.stderr)
    f = REPO / PINS_REL
    ident = f"PINS.txt {sha256(f.read_bytes())[:12]}" if f.is_file() else "no PINS.txt"
    if probs:
        print(f"PINS REFUSED stage {a.stage}: {len(probs)} problem(s), first: {probs[0]} ({ident})")
        return 2
    n = sum(len(KIND[s]) for s in range(1, a.stage + 1))
    print(f"PINS OK stage {a.stage}: {n} keys filled, every pinned file, blob, id list and rule text re-hashed and equal; "
          f"rc5's 2 dev aggregates and X's 2 record paths named, not opened ({ident})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
