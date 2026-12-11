"""Public-dev scoring of checkpoints for checkpoint and data selection. QUARANTINE-ALLOWED MODULE
(configs/denylist.yaml quarantine_allowed_modules).

Basis: docs/compliance.md section 2 (e), user approval 2026-11-26: judge-scoring our checkpoints and the stock bases
with the strict official parser, to choose among checkpoints and to decide which datasets to add (the organizers'
Submission Guide, Step 2 item 6, asks every team to disclose "how the public dev set was used (checkpoint or data
selection only)"; we disclose this use in the final form).
Forbidden here and everywhere: any tuning on dev (prompts, decoding, processor or training settings), any training on
dev, copying any dev label, option, question text or metadata value into code, the registry, generators, prompts or
training data, using hash-hit statistics for data decisions, and any attempt to find or reconstruct hidden-set items.
The prompts, decoding and parser below are fixed in code that never reads dev results.

Data flow: only this module opens the quarantined dev files (data_engine.guard checks and logs every path). Images and
prompts reach vLLM and the local judge in memory. Per-item outputs (replies, verdicts) stay inside the quarantine
(<quarantine>/runs/<run>/, mode 700); only aggregate numbers (overall, per task type, per modality and medical
domain, with n per cell) are written to /home/prachh/work/mmbu/logs/dev_scores/<run>.json.

Inference follows the Guide's "Inference settings": Pass 1 (task) and Pass 2 (metadata) are separate requests with no
shared context, built by our replica (prompts.pass1_messages / prompts.pass2_messages); greedy (temperature 0, seed 0,
n 1), at most 4,096 new tokens; the original image is passed to the model's own processor (no harness-side padding or
resizing; only the mode conversion to RGB that qwen-vl-utils also applies); the model's own chat template with its
shipped thinking default; max_model_len 16,384. Parsing: eval.harness_replica.official_parse (strict, no fallback).
Scoring: eval.harness_replica.official_score (detection IoU >= 0.5; local v3 judge for other answers; deterministic
taxonomy matcher for metadata fields).

  source envs/train/env.sh
  CUDA_VISIBLE_DEVICES=1 uv run --project envs/train --no-sync python -m eval.harness_replica.sanity.dev_score \
      infer --model /home/prachh/work/mmbu/ckpt/<run>/export --run <run>
  CUDA_VISIBLE_DEVICES=2 uv run --project envs/train --no-sync python -m eval.harness_replica.sanity.dev_score \
      judge --run <run>
  uv run python -m eval.harness_replica.sanity.dev_score score --run <run>      # -> logs/dev_scores/<run>.json
  ... dev_score --snapshot <40-hex commit> <subcommand> --run <run> ...   # a side-by-side snapshot (use_snapshot):
                                                                         # run name and score file get '@<12 hex>'
  ... dev_score judge-meta --run <run1> <run2> ...    # several runs share one judge load (Pass-2 field judge)
  ... dev_score score --run <run> --score-tag <tag>   # -> logs/dev_scores/<run>.<tag>.json; <run>.json stays
  ... dev_score agree --runs <A> <B> [--snapshot C]   # Pass-1 agreement counts per task group (stdout only)

Refusals (added 2026-12-07, exit status 2): a --run that already ends in '@<12 hex>' unless --snapshot gives that tag
(the name is then not tagged twice); judge, judge-meta and score of a run whose meta.json dev_snapshot is not the copy
ROOT points at (runs inferred before 2026-12-05 carry no dev_snapshot and were inferred on the live copy); score without
--score-tag over an aggregate written under another Pass-2 field-judge version (field_judge_version: the FIELD_JUDGE
template and the hedge pre-filter; an aggregate written before the version was recorded counts as the v1 prompt).
Hedge pre-filter (added 2026-12-07): a Pass-2 value that offers alternatives (official_score.hedged_value) is never
sent to the field judge and scores 0 (docs/compliance.md section 7).
"""
from __future__ import annotations

import argparse
import ast
import datetime as dt
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from data_engine.guard import assert_not_quarantined
from eval import vllm_env  # noqa: F401  (vLLM usage statistics off; before vLLM is imported)
from eval.harness_replica.official_parse import (PASS2_FIELDS, field_value, last_object, norm_key, parse_pass1,
                                                 parse_pass2)
from eval.harness_replica.official_score import (FIELD_JUDGE, HEDGE, exact_match, expand_variants,
                                                 field_judge_prompt, hedged_value, judge_prompt, meta_field_credit,
                                                 needs_judge, parse_field_verdict, pass1_correct, snake)
from eval.harness_replica.parsers import parse_boxes
from eval.harness_replica.run_official import MAX_MODEL_LEN, MAX_NEW_TOKENS
from eval.harness_replica.prompts import PASS1_ANSWER_KEY, PASS1_CONTAINER, TaskKind, pass1_messages, pass2_messages, \
    route_task

DEV = Path("/home/prachh/work/mmbu/dev_quarantine")
LIVE = "mmbu-public"                    # the live (October) copy; meta.json of runs inferred before 2026-12-05 omits it
ROOT = DEV / LIVE
RUNS = DEV / "runs"
SCORES = Path("/home/prachh/work/mmbu/logs/dev_scores")
BASIS = "docs/compliance.md section 2 (e), user approval 2026-11-26"
_SNAPSHOT_TAG = re.compile(r"@[0-9a-f]{12}$")


class Refused(RuntimeError):
    """A refusal of dev_score (another snapshot's run, a run name tagged twice, an aggregate of another judge version);
    main() prints it and exits with status 2."""


def run_name(run: str, tag: str) -> str:
    """The run name for this invocation: run + the snapshot tag. A run that already ends in '@<12 hex>' names a
    snapshot's run and is accepted only when --snapshot gives that same tag; it is then not tagged twice."""
    m = _SNAPSHOT_TAG.search(run)
    if m is None:
        return run + tag
    if m.group(0) != tag:
        raise Refused(f"run {run!r} already carries the snapshot tag {m.group(0)}, but "
                      + (f"--snapshot gives {tag}" if tag else "no --snapshot was given (the live copy)")
                      + "; give the run name without its tag, or --snapshot with the commit of that tag")
    return run


def use_snapshot(commit: str | None) -> str:
    """Score a side-by-side snapshot instead of the live copy (added 2026-12-05). The organizers updated the public dev
    set on 2026-11-10 (commit cf3445eb...); dev_access.fetch(<commit>) keeps that version beside the October copy that
    every earlier score used. With a full 40-hex commit, ROOT becomes dev_access.snapshot_dir(commit) and the returned
    tag '@<first 12 hex digits>' is appended to the run name, so the run's private outputs (RUNS/<run>@<tag>/) and its
    aggregate file (logs/dev_scores/<run>@<tag>.json) never mix with scores of the live copy. Without a commit: the live
    copy and an empty tag. Same sanctioned use as scoring the live copy (docs/compliance.md section 2 (e))."""
    global ROOT
    if commit is None:
        ROOT = DEV / LIVE
        return ""
    from eval.harness_replica.sanity.dev_access import snapshot_dir
    ROOT = snapshot_dir(commit)           # refuses anything but a full 40-hex commit hash
    return "@" + commit[:12]


# --- dev records (in memory only) -----------------------------------------------------------------------------------
def records() -> list[dict]:
    assert_not_quarantined(ROOT / "metadata.jsonl")
    with open(ROOT / "metadata.jsonl") as f:
        return [json.loads(line) for line in f]


def load_image(rec: dict):
    """The original image (no pad / resize), converted to RGB as qwen-vl-utils does (RGBA over white)."""
    from PIL import Image

    from eval.harness_replica.images import to_rgb_like_qwen_vl_utils
    p = ROOT / rec["file_name"]
    assert_not_quarantined(p)
    with Image.open(p) as im:
        im.load()
        return to_rgb_like_qwen_vl_utils(im)


def task_group(task: str) -> str:
    if task.strip().lower().startswith("counting"):
        return "counting"
    return {TaskKind.DETECTION: "object detection", TaskKind.SEG_MULTI: "fine-grained (from segmentation)",
            TaskKind.DET_SINGLE: "fine-grained (from detection)", TaskKind.SINGLE: "classification"}[route_task(task)]


def item_for(rec: dict) -> dict:
    """The record as an MSV-style item for official_score (in memory only)."""
    opts = rec.get("options") or ""
    try:
        options = [str(o) for o in ast.literal_eval(opts)] if opts.strip().startswith("[") else []
    except (ValueError, SyntaxError):
        options = []
    item = {"task": rec["task"], "answer": rec["answer"], "options": options, "question": rec["question"]}
    if route_task(rec["task"]) is TaskKind.DETECTION:
        item["gt_boxes"] = parse_boxes(rec["answer"])
    return item


def _domains(rec: dict) -> list[str]:
    v = (rec.get("metadata_medical_domain") or "").strip()
    try:
        vals = ast.literal_eval(v) if v.startswith("[") else [v]
    except (ValueError, SyntaxError):
        vals = [v]
    out = []
    for x in vals if isinstance(vals, list) else [vals]:
        out.extend(p.strip() for p in str(x).replace(";", ",").split(","))
    return [p for p in out if p]


def pass2_fields(rec: dict) -> list[str]:
    """The annotated fields (non-empty; medical domain: at least one domain), in the brief's order: the fields the
    Pass-2 request names (infer, dev_examples) and pass2_gold scores. Reads only whether a field holds a value."""
    out = []
    for f in PASS2_FIELDS:
        v = (rec.get("metadata_" + snake(f)) or "").strip()
        if not v or v in ("[]", "['']"):
            continue
        if f == "medical domain" and not _domains(rec):
            continue
        out.append(f)
    return out


def pass2_gold(rec: dict) -> dict[str, list[str]]:
    """Annotated fields (pass2_fields), in the brief's order -> accepted variants (domain: the gold value list)."""
    gold = {}
    for f in pass2_fields(rec):
        if f == "medical domain":
            gold[f] = _domains(rec)
        else:
            v = (rec.get("metadata_" + snake(f)) or "").strip()
            gold[f] = expand_variants(f, [p.strip() for p in v.split("|") if p.strip()])
    return gold


# --- inference --------------------------------------------------------------------------------------------------------
def _private_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    os.chmod(p, 0o700)
    return p


def infer(model: str, run: str, gpu_mem: float = 0.85, passes=(1, 2), limit: int | None = None) -> dict:
    """Both passes through run_official's protocol (load_llm / generate); dev images and prompts stay in memory."""
    from eval.harness_replica.run_official import generate, load_llm
    recs = records()[:limit] if limit else records()
    _private_dir(RUNS)
    out_dir = _private_dir(RUNS / run)
    t_load = time.time()
    images = [load_image(r) for r in recs]
    llm = load_llm(model, gpu_mem)
    meta = {"model": model, "run": run, "n": len(recs), "dev_snapshot": ROOT.name, "pass1_container": PASS1_CONTAINER,
            "pass1_answer_key": PASS1_ANSWER_KEY, "max_new_tokens": MAX_NEW_TOKENS, "max_model_len": MAX_MODEL_LEN,
            "decoding": "temperature 0, seed 0, n 1", "images": "original, RGB, processor resizes",
            "chat_template": "model's own, shipped thinking default", "opened_think": {},
            "timing_s": {"load_images_and_model": round(time.time() - t_load, 1)},
            "started": dt.datetime.now().isoformat()}
    try:
        import vllm
        meta["vllm"] = vllm.__version__
    except Exception:
        pass
    for pss in passes:
        if pss == 1:
            msgs = [pass1_messages(r["question"], r["task"]) for r in recs]
        else:
            msgs = [pass2_messages(pass2_fields(r)) for r in recs]
        rows, opened, sec = generate(llm, msgs, images)
        meta["opened_think"][str(pss)] = opened
        meta["timing_s"][f"pass{pss}"] = round(sec, 1)
        with open(out_dir / f"pass{pss}.jsonl", "w") as f:
            for r, row in zip(recs, rows):
                f.write(json.dumps({"uid": r["unique_id"], **row}) + "\n")
    meta["finished"] = dt.datetime.now().isoformat()
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    return {k: meta[k] for k in ("n", "timing_s", "opened_think")}


# --- judge ----------------------------------------------------------------------------------------------------------
def _read(path: Path) -> list[dict]:
    assert_not_quarantined(path)
    with open(path) as f:
        return [json.loads(line) for line in f]


def _sha(s: str) -> str:
    return hashlib.sha1(s.encode()).hexdigest()


def _meta(run: str) -> dict:
    p = RUNS / run / "meta.json"
    assert_not_quarantined(p)
    return json.loads(p.read_text())


def _run_meta(run: str) -> dict:
    """meta.json of a run, refused unless the run was inferred on the dev copy that ROOT points at (judging or scoring
    it against another copy would pair its replies with other records). A meta.json without dev_snapshot predates
    2026-12-05 and was inferred on the live copy."""
    meta = _meta(run)
    made_on = meta.get("dev_snapshot", LIVE)
    if made_on != ROOT.name:
        raise Refused(f"run {run!r} was inferred on {made_on}, not on {ROOT.name}; pass --snapshot for that copy "
                      "(or none for the live copy)")
    return meta


def judge(run: str, model: str | None = None, gpu_mem: float = 0.85) -> dict:
    from eval.judge.run_local_judge import DEFAULT_JUDGE
    from eval.judge.run_local_judge import judge as run_judge
    opened = bool(_run_meta(run)["opened_think"].get("1"))
    recs = {r["unique_id"]: r for r in records()}
    out = RUNS / run / "verdicts.jsonl"
    done = {d["prompt_sha"]: d for d in _read(out)} if out.exists() else {}
    todo, uids = [], []
    for p in _read(RUNS / run / "pass1.jsonl"):
        rec = recs[p["uid"]]
        item, p1 = item_for(rec), parse_pass1(p["raw"], PASS1_ANSWER_KEY, opened)
        if needs_judge(item, p1):
            prompt = judge_prompt(item, p1)
            if _sha(prompt) not in done:
                todo.append(prompt)
                uids.append(p["uid"])
    if todo:
        texts, verdicts = run_judge(todo, model or DEFAULT_JUDGE, gpu_mem)
        with open(out, "a") as f:
            for u, pr, t, v in zip(uids, todo, texts, verdicts):
                f.write(json.dumps({"uid": u, "prompt_sha": _sha(pr), "verdict": v, "judge_output": t,
                                    "judge_model": model or DEFAULT_JUDGE}) + "\n")
    return {"judged_now": len(todo), "cached": len(done)}


def gold_display(rec: dict, field: str) -> str:
    """The gold value as the metadata judge sees it (in memory only): '|' alternatives as ' | ', domain list joined."""
    if field == "medical domain":
        return ", ".join(_domains(rec))
    v = (rec.get("metadata_" + snake(field)) or "").strip()
    return " | ".join(p.strip() for p in v.split("|") if p.strip())


def _meta_judge_requests(run: str) -> tuple[dict[str, str], int]:
    """(sha -> prompt for every (item, field, value) whose value parsed, under the strict and the lenient parse, number
    of such values left out because they hedge: official_score.hedged_value scores them 0 without a judge call)."""
    opened = bool(_run_meta(run)["opened_think"].get("2"))
    recs = {r["unique_id"]: r for r in records()}
    out, hedged = {}, 0
    for p in _read(RUNS / run / "pass2.jsonl"):
        rec = recs[p["uid"]]
        fields = list(pass2_gold(rec))
        strict = parse_pass2(p["raw"], fields, opened).values
        lenient = _lenient_pass2(p["raw"], fields, opened)
        for f in fields:
            for v in {strict.get(f), lenient.get(f)} - {None}:
                if hedged_value(v):
                    hedged += 1
                    continue
                pr = field_judge_prompt(f, gold_display(rec, f), v)
                out[_sha(pr)] = pr
    return out, hedged


def judge_meta(runs: str | list[str], model: str | None = None, gpu_mem: float = 0.85) -> dict:
    """Pass-2 fields through the local judge (FIELD_JUDGE); verdicts stay in the quarantine (meta_verdicts.jsonl of
    each run, appended; keyed by prompt, so only prompts not judged before are judged). Several runs share one judge
    load, and a prompt that several runs need is judged once (added 2026-12-06). A hedged value (official_score.
    hedged_value) is never sent to the judge; score gives it 0 (added 2026-12-07)."""
    from eval.judge.run_local_judge import DEFAULT_JUDGE
    from eval.judge.run_local_judge import judge as run_judge
    runs = [runs] if isinstance(runs, str) else list(dict.fromkeys(runs))
    for run in runs:                                 # every run is checked before anything is judged
        _run_meta(run)
    need: dict[str, list[str]] = {}
    cached: dict[str, int] = {}
    hedged: dict[str, int] = {}
    todo: dict[str, str] = {}
    for run in runs:
        out = RUNS / run / "meta_verdicts.jsonl"
        done = {d["prompt_sha"] for d in _read(out)} if out.exists() else set()
        requests, hedged[run] = _meta_judge_requests(run)
        new = {sha: pr for sha, pr in requests.items() if sha not in done}
        need[run], cached[run] = list(new), len(done)
        todo.update(new)
    if todo:
        shas = list(todo)
        texts, verdicts = run_judge([todo[s] for s in shas], model or DEFAULT_JUDGE, gpu_mem)
        got = dict(zip(shas, zip(texts, verdicts)))
        for run in runs:
            if need[run]:
                with open(RUNS / run / "meta_verdicts.jsonl", "a") as f:
                    for sha in need[run]:
                        t, v = got[sha]
                        f.write(json.dumps({"prompt_sha": sha, "verdict": v, "judge_output": t,
                                            "judge_model": model or DEFAULT_JUDGE}) + "\n")
    out = {"judged_now": len(todo), "cached": sum(cached.values()), "hedged_not_judged": sum(hedged.values())}
    if len(runs) > 1:
        out["runs"] = {r: {"new": len(need[r]), "cached": cached[r], "hedged_not_judged": hedged[r]} for r in runs}
    return out


# --- aggregate score --------------------------------------------------------------------------------------------------
def _cell() -> dict:
    return {"n": 0, "sum": 0.0}


def _fmt(cells: dict) -> dict:
    return {k: {"n": v["n"], "acc": round(v["sum"] / v["n"], 4) if v["n"] else None} for k, v in sorted(cells.items())}


def _lenient_pass2(raw: str, fields: list[str], opened: bool) -> dict[str, str | None]:
    """Diagnostic only: the last object, flat or nested, keys matched case-insensitively."""
    obj, _, _ = last_object(raw, opened)
    if obj is None:
        return {f: None for f in fields}
    pm = obj["predicted_metadata"] if isinstance(obj.get("predicted_metadata"), dict) else obj
    low = {norm_key(k).lower(): v for k, v in pm.items() if isinstance(k, str)}
    return {f: field_value(low.get(norm_key(f).lower()))[0] for f in fields}


def _pass1_verdicts(run: str) -> dict[str, int | None]:
    vpath = RUNS / run / "verdicts.jsonl"
    return {d["prompt_sha"]: d["verdict"] for d in _read(vpath)} if vpath.exists() else {}


def _pass1_item(rec: dict, raw: str | None, opened: bool, verdicts: dict) -> tuple:
    """(item, parsed answer, judge state, verdict, correct) of one Pass-1 reply, in memory only. judge state: '' when
    no verdict is needed (detection, an exact match or no parsed answer), 'unjudged' when one is needed but missing
    (counts as wrong), 'judged' otherwise (an unparsable verdict is None and counts as wrong)."""
    item, p1 = item_for(rec), parse_pass1(raw, PASS1_ANSWER_KEY, opened)
    v, state = None, ""
    if needs_judge(item, p1):
        sha = _sha(judge_prompt(item, p1))
        state = "judged" if sha in verdicts else "unjudged"
        v = verdicts.get(sha)
    return item, p1, state, v, pass1_correct(item, p1, v)


def score_path(run: str, score_tag: str | None = None) -> Path:
    """logs/dev_scores/<run>.json, or <run>.<score_tag>.json with a score tag (added 2026-12-06), so a re-score under
    changed scoring (e.g. a new FIELD_JUDGE prompt) is written beside the earlier aggregate instead of over it."""
    if score_tag is None:
        return SCORES / f"{run}.json"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", score_tag):
        raise ValueError(f"score tag {score_tag!r}: letters, digits, '_' and '-' only")
    return SCORES / f"{run}.{score_tag}.json"


def field_judge_version() -> dict:
    """How this code scores Pass-2 fields with the judge; recorded in every aggregate (field_judge_version)."""
    return {"prompt_template_sha1": _sha(FIELD_JUDGE)[:12], "hedge_prefilter_sha1": _sha(HEDGE.pattern)[:12]}


def aggregate_field_judge_version(agg: dict) -> dict:
    """The field-judge version an aggregate was written under: its field_judge_version (from 2026-12-07: the FIELD_JUDGE
    template and the hedge pre-filter), else its pass2.judge.prompt_template_sha1 (2026-12-06, no pre-filter), else
    the v1 prompt (eval.judge.field_judge_check.FIELD_JUDGE_V1): aggregates written before either key existed count as
    v1."""
    v = agg.get("field_judge_version")
    if isinstance(v, dict):
        return v
    from eval.judge.field_judge_check import FIELD_JUDGE_V1
    sha = ((agg.get("pass2") or {}).get("judge") or {}).get("prompt_template_sha1")
    return {"prompt_template_sha1": sha or _sha(FIELD_JUDGE_V1)[:12]}


def _refuse_other_version(out_path: Path) -> None:
    """score without --score-tag never overwrites an aggregate written under another field-judge version."""
    if not out_path.exists():
        return
    try:
        old = json.loads(out_path.read_text())
    except (OSError, ValueError) as e:
        raise Refused(f"{out_path} exists and is not a readable aggregate ({e}); use --score-tag") from None
    have = aggregate_field_judge_version(old) if isinstance(old, dict) else None
    if have != field_judge_version():
        raise Refused(f"{out_path} was written under field-judge version {have}, this code scores under "
                      f"{field_judge_version()}; use --score-tag to write beside it")


def score(run: str, score_tag: str | None = None) -> dict:
    out_path = score_path(run, score_tag)            # a bad tag is refused before any file is read
    if score_tag is None:
        _refuse_other_version(out_path)
    meta = _run_meta(run)
    recs = {r["unique_id"]: r for r in records()}
    opened1, opened2 = bool(meta["opened_think"].get("1")), bool(meta["opened_think"].get("2"))
    verdicts = _pass1_verdicts(run)
    res: dict = {"run": run, "model": meta["model"], "basis": BASIS, "scored_at": dt.datetime.now().isoformat(),
                 "settings": {k: meta.get(k) for k in ("pass1_container", "pass1_answer_key", "max_new_tokens",
                                                       "max_model_len", "decoding", "images", "chat_template",
                                                       "opened_think", "vllm")},
                 "timing_s": meta.get("timing_s"), "n_items": meta["n"], "dev_snapshot": ROOT.name,
                 "field_judge_version": field_judge_version()}
    if score_tag is not None:
        res["score_tag"] = score_tag
    p1path = RUNS / run / "pass1.jsonl"
    T = None
    if p1path.exists():
        fails, think, by_task, by_mod, by_dom = Counter(), Counter(), defaultdict(_cell), defaultdict(_cell), \
            defaultdict(_cell)
        n = correct = trunc = n_exact = n_judged = n_unjudged = n_bad_verdict = n_str_box = 0
        for p in _read(p1path):
            rec = recs[p["uid"]]
            item, p1, state, v, ok = _pass1_item(rec, p["raw"], opened1, verdicts)
            n_unjudged += state == "unjudged"
            n_judged += state == "judged"
            n_bad_verdict += state == "judged" and v is None
            n += 1
            correct += ok
            trunc += bool(p.get("truncated"))
            think[p1.think] += 1
            fails[p1.status] += 1
            n_exact += exact_match(item, p1)
            if p1.ok and route_task(rec["task"]) is TaskKind.DETECTION and isinstance(p1.value, str):
                n_str_box += 1
            for cells, key in ((by_task, task_group(rec["task"])), (by_mod, rec.get("metadata_modality") or "?")):
                cells[key]["n"] += 1
                cells[key]["sum"] += ok
            for d in set(x.lower() for x in _domains(rec)):
                by_dom[d]["n"] += 1
                by_dom[d]["sum"] += ok
        T = correct / max(1, n)
        res["pass1"] = {"n": n, "accuracy_strict": round(T, 4), "parse_ok_rate": round(fails["ok"] / max(1, n), 4),
                        "status_counts": dict(fails.most_common()), "truncated": trunc, "think": dict(think),
                        "correct_by_exact_match": n_exact, "judged": n_judged, "unjudged": n_unjudged,
                        "judge_unparsable": n_bad_verdict, "detection_box_as_string": n_str_box,
                        "by_task": _fmt(by_task), "by_modality": _fmt(by_mod), "by_domain": _fmt(by_dom)}
    p2path = RUNS / run / "pass2.jsonl"
    C = None
    if p2path.exists():
        status, fstat, per_field, by_mod = Counter(), defaultdict(Counter), defaultdict(_cell), defaultdict(_cell)
        per_field_len = defaultdict(_cell)
        mv_path = RUNS / run / "meta_verdicts.jsonl"
        mverd = {d["prompt_sha"]: parse_field_verdict(d.get("judge_output")) for d in _read(mv_path)} \
            if mv_path.exists() else None
        jud = {"strict": defaultdict(_cell), "lenient": defaultdict(_cell)}
        jud_item = {"strict": 0.0, "lenient": 0.0}
        jud_hedged = {"strict": 0, "lenient": 0}
        jud_missing = 0
        n = 0
        c_sum = c_len_sum = c_ex_sum = allc = trunc = 0.0
        for p in _read(p2path):
            rec = recs[p["uid"]]
            gold = pass2_gold(rec)
            fields = list(gold)
            p2 = parse_pass2(p["raw"], fields, opened2)
            len_vals = _lenient_pass2(p["raw"], fields, opened2)
            credits = {f: meta_field_credit(f, p2.values.get(f), gold[f]) for f in fields}
            len_credits = {f: meta_field_credit(f, len_vals.get(f), gold[f]) for f in fields}
            c_i = sum(credits.values()) / len(fields) if fields else 0.0
            c_len = sum(len_credits.values()) / len(fields) if fields else 0.0
            c_ex_sum += sum(meta_field_credit(f, p2.values.get(f), gold[f], narrower=False)
                            for f in fields) / len(fields) if fields else 0.0
            n += 1
            c_sum += c_i
            c_len_sum += c_len
            allc += bool(fields) and all(x >= 0.999 for x in credits.values())
            trunc += bool(p.get("truncated"))
            status[p2.status] += 1
            for f in fields:
                fstat[f][p2.field_status[f]] += 1
                per_field[f]["n"] += 1
                per_field[f]["sum"] += credits[f]
                per_field_len[f]["n"] += 1
                per_field_len[f]["sum"] += len_credits[f]
            m = rec.get("metadata_modality") or "?"
            by_mod[m]["n"] += 1
            by_mod[m]["sum"] += c_i
            if mverd is not None and fields:
                for mode, vals in (("strict", p2.values), ("lenient", len_vals)):
                    cr = []
                    for f in fields:
                        v = vals.get(f)
                        if v is None:
                            cr.append(0.0)
                            continue
                        if hedged_value(v):                      # 0 without a judge verdict (2026-12-07)
                            jud_hedged[mode] += 1
                            cr.append(0.0)
                            continue
                        verdict = mverd.get(_sha(field_judge_prompt(f, gold_display(rec, f), v)))
                        jud_missing += verdict is None          # not judged, or judge reply unparsable -> 0
                        cr.append(float(verdict == 1))
                    for f, x in zip(fields, cr):
                        jud[mode][f]["n"] += 1
                        jud[mode][f]["sum"] += x
                    jud_item[mode] += sum(cr) / len(fields)
        C = c_sum / max(1, n)
        res["pass2"] = {"n": n, "field_credit_strict": round(C, 4), "field_credit_lenient_parse": round(
            c_len_sum / max(1, n), 4), "all_fields_correct_strict": round(allc / max(1, n), 4),
                        "parse_ok_rate": round(status["ok"] / max(1, n), 4), "status_counts": dict(status.most_common()),
                        "truncated": int(trunc), "field_status": {f: dict(c.most_common()) for f, c in fstat.items()},
                        "per_field_credit": _fmt(per_field), "per_field_credit_lenient_parse": _fmt(per_field_len),
                        "by_modality": _fmt(by_mod),
                        "field_credit_strict_exact_match": round(c_ex_sum / max(1, n), 4),
                        "matcher": "deterministic taxonomy matcher (proxy for the official LLM metadata judge); "
                                   "documented narrower values match, broader never (organizer ruling 2026-12-04, "
                                   "official_score.meta_field_credit / meta_narrower); field_credit_strict_exact_match: "
                                   "the exact rule used before"}
        if mverd is not None:
            res["pass2"]["judge"] = {
                "field_credit_strict": round(jud_item["strict"] / max(1, n), 4),
                "field_credit_lenient_parse": round(jud_item["lenient"] / max(1, n), 4),
                "per_field_strict": _fmt(jud["strict"]), "per_field_lenient_parse": _fmt(jud["lenient"]),
                "missing_verdicts": jud_missing, "prompt": "official_score.FIELD_JUDGE (local judge; binary per field)",
                "prompt_template_sha1": _sha(FIELD_JUDGE)[:12],
                "hedged_scored_0": {"strict": jud_hedged["strict"], "lenient_parse": jud_hedged["lenient"]},
                "hedge_prefilter": "official_score.hedged_value: a value offering alternatives scores 0 unjudged",
                "hedge_prefilter_sha1": _sha(HEDGE.pattern)[:12]}
            C = jud_item["strict"] / max(1, n)
    if T is not None and C is not None:
        res["base_score_0.8T_0.2C"] = round(0.8 * T + 0.2 * C, 4)
        res["base_score_C_source"] = "pass2.judge.field_credit_strict" if "judge" in res["pass2"] else \
            "pass2.field_credit_strict (deterministic matcher)"
    SCORES.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=1))
    return res


_AGREE = ("both", "a_only", "b_only", "neither")


def agree(run_a: str, run_b: str) -> dict:
    """Aggregate agreement of two runs' Pass-1 correctness on one dev copy (added 2026-12-07): per task group and over
    all items both runs answered, the counts of items both runs get right, only A, only B and neither (the correctness
    of score: strict parse, exact match, detection IoU or the stored judge verdict; an unjudged item counts as wrong),
    and of items with the same raw reply or the same parsed answer; same_reply_discordant counts items with the same raw
    reply that only one run gets right (their judge prompts are identical, so only the stored verdicts can differ), and
    discordant_routes how the two runs decided their discordant items (exact match, judged, unjudged, detection IoU or
    no parsed answer). Only these counts leave the quarantine; nothing per item is printed or written."""
    if run_a == run_b:
        raise Refused("agree needs two different runs")
    metas = {run: _run_meta(run) for run in (run_a, run_b)}
    recs = {r["unique_id"]: r for r in records()}
    from eval.harness_replica.official_score import norm_answer
    per: dict[str, dict] = {}
    totals: dict[str, dict] = {}
    for run in (run_a, run_b):
        opened, verdicts, rows = bool(metas[run]["opened_think"].get("1")), _pass1_verdicts(run), {}
        for p in _read(RUNS / run / "pass1.jsonl"):
            rec = recs[p["uid"]]
            _, p1, state, _, ok = _pass1_item(rec, p["raw"], opened, verdicts)
            route = "no_answer" if not p1.ok else "detection" if route_task(rec["task"]) is TaskKind.DETECTION \
                else state or "exact"
            rows[p["uid"]] = (task_group(rec["task"]), bool(ok), route, p["raw"],
                              norm_answer(p1.text) if p1.ok and p1.text is not None else None)
        per[run] = rows
        totals[run] = {"n": len(rows), "correct": sum(r[1] for r in rows.values()),
                       "unjudged": sum(r[2] == "unjudged" for r in rows.values())}
    a, b = per[run_a], per[run_b]
    cells: dict[str, Counter] = defaultdict(Counter)
    routes: Counter = Counter()
    for uid in a.keys() & b.keys():
        (task, ok_a, route_a, raw_a, ans_a), (_, ok_b, route_b, raw_b, ans_b) = a[uid], b[uid]
        kind = "both" if ok_a and ok_b else "a_only" if ok_a else "b_only" if ok_b else "neither"
        if ok_a != ok_b:
            routes[f"{kind}: {route_a} / {route_b}"] += 1
        for key in (task, "all"):
            c = cells[key]
            c["n"] += 1
            c[kind] += 1
            c["same_reply"] += raw_a == raw_b
            c["same_answer"] += ans_a is not None and ans_a == ans_b
            c["same_reply_discordant"] += raw_a == raw_b and ok_a != ok_b
    fmt = {k: {f: cells[k][f] for f in ("n", *_AGREE, "same_reply", "same_answer", "same_reply_discordant")}
           for k in sorted(cells)}
    return {"runs": {"a": run_a, "b": run_b}, "dev_snapshot": ROOT.name, "basis": BASIS,
            "per_run": {"a": totals[run_a], "b": totals[run_b]},
            "items_in_one_run_only": {"a": len(a.keys() - b.keys()), "b": len(b.keys() - a.keys())},
            "overall": fmt.pop("all", {}), "by_task": fmt, "discordant_routes": dict(sorted(routes.items())),
            "note": "counts only; per-item replies, answers and verdicts stay in the quarantine"}


def schema() -> dict:
    """Key names, value types and non-empty counts of the dev records (no values)."""
    types, nonempty = Counter(), Counter()
    rows = records()
    for d in rows:
        for k, v in d.items():
            types[f"{k}:{type(v).__name__}"] += 1
            nonempty[k] += int(v not in (None, "", [], {}))
    return {"n": len(rows), "types": dict(types), "nonempty": dict(nonempty)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", default=None, metavar="COMMIT",
                    help="full 40-hex commit of a side-by-side dev snapshot (dev_access fetch <commit>); "
                         "default: the live copy")
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("infer")
    i.add_argument("--model", required=True)
    i.add_argument("--run", required=True)
    i.add_argument("--gpu-mem", type=float, default=0.85)
    i.add_argument("--passes", type=int, nargs="+", default=[1, 2])
    i.add_argument("--limit", type=int, default=None)
    j = sub.add_parser("judge")
    j.add_argument("--run", required=True)
    j.add_argument("--model", default=None)
    j.add_argument("--gpu-mem", type=float, default=0.85)
    jm = sub.add_parser("judge-meta")
    jm.add_argument("--run", required=True, nargs="+", help="one or more runs; they share one judge load")
    jm.add_argument("--model", default=None)
    jm.add_argument("--gpu-mem", type=float, default=0.85)
    s = sub.add_parser("score")
    s.add_argument("--run", required=True)
    s.add_argument("--score-tag", default=None, metavar="TAG",
                   help="write logs/dev_scores/<run>.<TAG>.json instead of <run>.json (keeps the earlier aggregate)")
    ag = sub.add_parser("agree", help="aggregate Pass-1 agreement of two runs (counts per task group only)")
    ag.add_argument("--runs", required=True, nargs=2, metavar=("A", "B"))
    ag.add_argument("--snapshot", dest="agree_snapshot", default=None, metavar="COMMIT",
                    help="as the top-level --snapshot (either place)")
    sub.add_parser("schema")
    a = ap.parse_args(argv)
    try:
        return _dispatch(a)
    except Refused as e:
        print(f"dev_score: refused: {e}", file=sys.stderr)
        return 2


def _dispatch(a: argparse.Namespace) -> int:
    commit, sub_commit = a.snapshot, getattr(a, "agree_snapshot", None)
    if commit and sub_commit and commit != sub_commit:
        raise Refused(f"two different --snapshot commits: {commit} and {sub_commit}")
    tag = use_snapshot(commit or sub_commit)
    if getattr(a, "run", None):
        a.run = [run_name(r, tag) for r in a.run] if isinstance(a.run, list) else run_name(a.run, tag)
    if getattr(a, "runs", None):
        a.runs = [run_name(r, tag) for r in a.runs]
    if a.cmd == "infer":
        out = infer(a.model, a.run, a.gpu_mem, tuple(a.passes), a.limit)
    elif a.cmd == "judge":
        out = judge(a.run, a.model, a.gpu_mem)
    elif a.cmd == "judge-meta":
        out = judge_meta(a.run, a.model, a.gpu_mem)
    elif a.cmd == "score":
        r = score(a.run, a.score_tag)
        out = {k: r[k] for k in ("run", "base_score_0.8T_0.2C") if k in r}
        out.update({f"pass1_{k}": r["pass1"][k] for k in ("accuracy_strict", "parse_ok_rate") if "pass1" in r})
        out.update({f"pass2_{k}": r["pass2"][k] for k in ("field_credit_strict", "parse_ok_rate") if "pass2" in r})
        if "judge" in r.get("pass2", {}):
            out["pass2_judge_field_credit_strict"] = r["pass2"]["judge"]["field_credit_strict"]
            out["pass2_judge_field_credit_lenient_parse"] = r["pass2"]["judge"]["field_credit_lenient_parse"]
    elif a.cmd == "agree":
        out = agree(*a.runs)
    else:
        out = schema()
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
