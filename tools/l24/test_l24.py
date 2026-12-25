"""Tests of l24_gate.py on made-up data only: no model, no GPU, no dev score file. The gate runs its real code on a small tree: 1,510 questions, answered in
three runs (the counting set in nine) by a made-up candidate and a made-up uploaded model, scored by the pinned harness; packages of header-only weights with
the real shapes, made-up dry runs and a made-up look. Real are the rule text (git), the records of X3's and rc5's gates (their stored dev numbers are the bars
of the look) and the functions of the X3, X2, MoE and V95 gates. Stored predictions: rehearse.py. The scoring job: test_score_l24.py.

  cd <this checkout> && env -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= TMPDIR=/home/prachh/work/tmp \\
      uv run --project /home/prachh/v/mmbu-moe --no-sync python -m pytest -q -p no:cacheprovider tools/l24
"""
import dataclasses
import datetime as dt
import functools
import hashlib
import importlib.util
import json
import os
import re
import struct
import sys
import time
from fractions import Fraction as F
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("l24_gate_under_test", HERE / "l24_gate.py")
g = sys.modules[spec.name] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)
mg, v = g.mg, g.v
APPROVAL, TEXT, OLDER = "a" * 40, "b" * 40, "c" * 40                         # made-up commits: the approval, the last change of the rules, one before it
YES = {"approved": ["L-1", "L-2", "L-3", "L-4"], "tracks": [3, 2], "at": "2026-12-25T09:00:00+01:00", "words": "yes, both tracks"}
APPROVED = "**Status: APPROVED by the user on 2026-12-25 09:00 CET (see Approval).**"
RUN = {3: "l24_t3_new", 2: "l24_t2_new"}
W0 = "model.safetensors"


def T(s):
    return dt.datetime.fromisoformat(s).replace(tzinfo=g.CET)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def put(p, text, at=None):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text if isinstance(text, str) else json.dumps(text))
    if at:
        os.utime(p, (at.timestamp(), at.timestamp()))
    return p


# --- questions and replies ---------------------------------------------------------------------------------------------------------
def region(i, d):
    return {"id": i, "dataset_id": d, "task": f"classification | {d}", "answer": "yes", "synonyms": [], "options": ["A) yes", "B) no"], "question": "Q?"}


def box(i, d):
    return {"id": i, "dataset_id": d, "task": f"object detection | {d}", "answer": "", "options": [], "question": "Q?", "gt_boxes": [[10, 10, 20, 20]]}


def count(i, d):
    return {"id": i, "dataset_id": d, "task": f"counting | {d}", "answer": "5", "synonyms": [], "options": [], "question": "Q?"}


def meta(i, d):
    return {"id": i, "dataset_id": d, "question": "Q?", "metadata_gt": {"modality": "mri"}}


SAYS = {region: ('"yes"', '"no"'), box: ("[10, 10, 20, 20]", "[200, 200, 5, 5]"), count: ("5", "6")}
# group -> (set, pass, kind of question, how many, how many the uploaded model gets right)
GROUPS = {"regions": ("msv_id", 1, region, 200, 140), "boxes": ("msv_id", 1, box, 200, 140), "meta": ("msv_id", 2, meta, 200, 196),
          "ext5": ("new_v9_ext5", 1, region, 100, 80), "ext5_meta": ("new_v9_ext5", 2, meta, 10, 10), "ext6": ("new_v9_ext6", 1, region, 100, 80),
          "ext6_meta": ("new_v9_ext6", 2, meta, 10, 10), "ext7": ("new_v9_ext7", 1, region, 100, 70), "ext7_meta": ("new_v9_ext7", 2, meta, 10, 10),
          "proxy": ("unseen_v92", 1, region, 200, 10), "chance": ("unseen_v92", 1, region, 20, 10), "proxy_meta": ("unseen_v92", 2, meta, 20, 12),
          "cell": ("covcheck_v1", 1, region, 100, 30), "cell_boxes": ("covcheck_v1", 1, box, 20, 6), "neighbour": ("covcheck_v1", 1, region, 100, 80),
          "neighbour_boxes": ("covcheck_v1", 1, box, 20, 10), "m1": ("m1", 1, count, 100, 40)}
OLD = {k: x[4] for k, x in GROUPS.items()}
NEW = {**OLD, "cell": 55}                                                  # the candidate, unless a test says otherwise: + 25 points on the gap test


def group_rows(k):
    s, n, kind, many, _ = GROUPS[k]
    rows = [kind(f"{k}-{j:03d}", g.CHANCE[j % 2] if k == "chance" else f"{k}_{j % 2}") for j in range(many)]
    return [{**r, "role": k.split("_")[0]} if s == "covcheck_v1" else r for r in rows]


def rows_of(s, n):
    return [r for k, x in GROUPS.items() if x[:2] == (s, n) for r in group_rows(k)]


def reply(kind, ok, spoiled=False, grader=False):
    if spoiled:
        return "no answer"
    more = "[RESULT]" if grader else "r"
    if kind is meta:
        return json.dumps({"predicted_metadata": {"modality": "mri" if ok else "ct"}, "perception_rationale": more})
    return '{"final_answer": %s, "rationale": "%s"}' % (SAYS[kind][not ok], more)


def replies(s, n, right, **kw):
    """The answers of one run to a set. The first right[group] questions of each group are answered right; the last ones are spoiled, cut off or directed at a
    grader (kw: {group: how many})."""
    return _replies(s, n, tuple(sorted(right.items())), **{k: tuple(sorted(x.items())) for k, x in kw.items()})


@functools.lru_cache(None)
def _replies(s, n, right, spoiled=(), cut=(), grader=()):
    right, spoiled, cut, grader, out = dict(right), dict(spoiled), dict(cut), dict(grader), []
    for k, (s_, n_, kind, many, _) in GROUPS.items():
        if (s_, n_) == (s, n):
            for j, r in enumerate(group_rows(k)):
                back = many - j
                out.append({"id": r["id"], "raw": reply(kind, j < right[k], back <= spoiled.get(k, 0), back <= grader.get(k, 0)), "n_tokens": 3,
                            "truncated": back <= cut.get(k, 0), "opened_think": False})
    return "".join(json.dumps(x) + "\n" for x in out)


def engine_log(model, more=""):
    return f"INFO [core.py:105] Initializing a V1 LLM engine (v0.19.1) with config: model='{model}', speculative_config=None {more}\n"


def made_runs(m, right, at, only=g.UNITS, per_run={}, **kw):
    """The runs of a model, as the job and the gate leave them: eight GPUs side by side from `at` on, a minute for each run. right: {group: right answers}, the
    same in every run; per_run: {run: {group: right answers}} or {run: {"cut": {..}, ..}} for single runs."""
    for k, (r, s) in enumerate(only):
        start = at + dt.timedelta(minutes=k // 8)
        end, d = start + dt.timedelta(seconds=50), g.ROOT / m.name / r
        own = per_run.get(r, {})
        for n, f in enumerate(g.pred_files(d, s), 1):
            if f is not None:
                put(f, replies(s, n, {**right, **{x: y for x, y in own.items() if x in GROUPS}}, **{**kw, **{x: y for x, y in own.items() if x not in GROUPS}}), end)
        put(d / f"{s}.log", engine_log(m.package["dir"], f"{m.name} {r} {s} {start}"), end)
        run = {"format": g.RUN_FORMAT, "track": 3 if "_t3_" in m.name else 2, "model": m.name, "run": r, "set": s, "package": {"dir": m.package["dir"], "sha256": m.digest}, "gpu": k % 8,
               "gpu_memory_setting": g.RUN_MEM, "start": mg.iso(start)}
        f = put(g.record_of(m.name, r, s), g.run_record(m, r, s, run, mg.iso(end)))
        with open(g.ROOT / m.name / "runs.log", "a") as h:
            h.write(f"{mg.iso(start)}\t{r}/{s}\tstart\tgpu={k % 8}\tpid=1\n{mg.iso(end)}\t{r}/{s}\tfinished\trecord_sha256={sha(f)}\n")


# --- packages --------------------------------------------------------------------------------------------------------------------------
def tensors_file(path, shapes, dtype="BF16"):
    """A safetensors header with real shapes and no data."""
    h = json.dumps({"__metadata__": {"tag": str(path)}, **{n: {"dtype": dtype, "shape": s, "data_offsets": [0, 0]} for n, s in shapes.items()}}).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(h)) + h)


def model(no, d, vocab, layers, at, texts=True, **config):
    """A package folder: header-only weights with the real counts, and the small files."""
    width = 2048 if no == 3 else 4096
    shapes = {"model.language_model.embed_tokens.weight": [vocab, width], "lm_head.weight": [vocab, width]}
    for i in range(layers):
        p = f"model.language_model.layers.{i}.mlp."
        shapes |= {p + "experts.gate_up_proj": [72, 1024, 2048], p + "experts.down_proj": [72, 2048, 512], p + "gate.weight": [72, 2048]} if no == 3 else \
            {p + "up_proj.weight": [12288, 4096]}
    shapes["model.visual.rest"] = [11_939_550_576 - 2 * 248_320 * 2048 - 40 * 72 * (3 * 1024 * 1024 + 2048) if no == 3 else 9_409_813_744 - 2 * 248_320 * 4096 - 32 * 12288 * 4096]
    tensors_file(d / W0, shapes)
    tc = {"num_hidden_layers": layers, "layer_types": (["linear", "linear", "linear", "full"] * 10)[:layers], "vocab_size": vocab, "eos_token_id": vocab - 1}
    put(d / "config.json", {"architectures": ["A"], "image_token_id": vocab - 2, "text_config": tc | ({"num_experts": 72, "num_experts_per_tok": 4} if no == 3 else {}), **config})
    put(d / "generation_config.json", {"eos_token_id": [vocab - 1], "max_new_tokens": 4096})
    for n in ("mmbu_eval.yaml", "preprocessor_config.json", "video_preprocessor_config.json", "chat_template.jinja"):
        put(d / n, n)
    put(d / "tokenizer_config.json", {"model_max_length": 262144, "added_tokens_decoder": {str(vocab - 1): 1}})
    for n in ("tokenizer.json", "model.safetensors.index.json", *(("README.md", "LICENSE") if texts else ())):
        put(d / n, f"{n} {vocab}")
    for f in d.iterdir():
        os.utime(f, (at.timestamp(),) * 2)


SHAPE = {3: (127_961, 40), 2: (248_320, 32)}                                 # vocabulary rows and layers of the uploaded packages


def score_file(no, run=None, package="?", base=None, other=None, counting=None, C=None, malformed=0, **kw):
    """The look's score file. Without numbers: Track 3 clearly better than X3; Track 2 exactly rc5's numbers."""
    base, other, counting, C = (x if x is not None else y for x, y in zip((base, other, counting, C), ("0.5000", 1300, 100, "0.8") if no == 3 else ("0.4696", 1095, 129, "0.7723")))
    return {"run": (run or RUN[no]) + v.DEV_TAG, "model": package, "dev_snapshot": v.og().DEV_SNAPSHOT, "field_judge_version": v.og().FACT_JUDGE_VERSION,
            "base_score_C_source": "pass2.judge.field_credit_strict", "base_score_0.8T_0.2C": float(base), "n_items": 3107,
            "pass1": {"n": 3107, "unjudged": 0, "accuracy_strict": round((other + counting) / 3107, 4), "status_counts": {"ok": 3107 - malformed},
                      "by_task": {"counting": {"n": 207, "acc": counting / 207}, "other": {"n": 2900, "acc": other / 2900}}},
            "pass2": {"judge": {"field_credit_strict": float(C), "missing_verdicts": 0, "hedged_scored_0": 0}}, "scored_at": "2026-12-26T12:00:30", **kw}


class World:
    """An uploaded model and a new one, trained from it, with the records of its training; every place of the gate points into tmp."""

    def __init__(self, mp, w, no):
        self.mp, self.w, self.no, self.t, self.run = mp, w, no, T("2026-12-26T08:00"), RUN[no]
        self.tr = g.TRACKS[no] = dataclasses.replace(g.TRACKS[no], ref_package=w / "release" / g.TRACKS[no].ref)
        for m, kv in ((g, dict(ROOT=w / "eval_l24", LIFT=w, PINS_REL=str(w / "PINS.txt"), now=lambda: self.t, code_problems=lambda: [], history_pairs=lambda: [self.pair],
                               same_model=lambda p, e, keep=None: {"tensors_equal": 9},
                               load_items=lambda pins: {s: tuple(v.jsonl(g.pin_file(pins, k)) if (k := f"ITEMS_{s.upper()}_P{i}") in pins else None for i in (1, 2)) for s in g.SETS})),
                      (mg, dict(MOE=mg.MOE, GATE_DIR=mg.GATE_DIR, JUDGE_DIR=mg.JUDGE_DIR, CKPT=w / "ckpt")),
                      (v, dict(LOGS=w / "logs", DEV_SCORES=w / "logs/dev_scores", DEV_ACCESS_LOG=w / "logs/dev_access.log", BOOT=50,
                               proxy_ids=lambda *a: ([r["id"] for r in rows_of("unseen_v92", 1)[10:]], [], {})))):        # the real one reads 25 s of files
            for n, x in kv.items():
                mp.setattr(m, n, x)
        put(w / "logs/dev_access.log", "2026-12-23T19:46:00\ttools/x3/score_x3.sh\tMOE-DEV-LOOK-START cand=X3 run=sft_t3_q36moe72_v96a_k4_x3 x\n")
        files = {f"ITEMS_{s.upper()}_P{i}": put(w / "msv" / f, "".join(json.dumps(r) + "\n" for r in rows_of(s, i)))
                 for s, x in g.SETS.items() for i, f in enumerate(x.filtered, 1) if f}
        model(no, self.tr.ref_package, *SHAPE[no], T("2026-12-23T19:00"))
        files |= {f"{self.tr.ref.upper()}_PACKAGE_{k}": self.tr.ref_package / f for k, f in g.SMALL_FILES.items()}
        files["REFERENCE_FREEZE"] = put(w / "release/FREEZE.json", {"packages": {f"track{no}": {"dir": str(self.tr.ref_package), "run": self.tr.ref_run, "files": {
            n: {"sha256": h, "bytes": 1} for n, h in g.file_hashes(self.tr.ref_package).items()}}}})
        mp.setattr(g, "FIXED_FILES", {**g.FIXED_FILES, **files})
        q = v.mods()["judge_prompt"](region("x", "x"), v.mods()["parse_pass1"](reply(region, False), v.mods()["key"], False))
        self.pair = put(w / "judge/pending.jsonl", json.dumps({"id": "1", "prompt": q}) + "\n"), put(w / "judge/verdicts.jsonl", '{"id": "1", "verdict": 0}\n')
        # the new model
        self.pkg, self.start, self.data = w / "pkg", w / "ckpt" / self.tr.ref_run / "export", put(w / "data/full.jsonl", "{}\n" * 3)
        model(no, self.pkg, 67_067 if no == 3 else 248_320, SHAPE[no][1], T("2026-12-25T20:00"))
        model(no, self.start, 248_320, SHAPE[no][1], T("2026-12-23T18:00"), texts=False)
        self.exp, self.log, self.vocab = self.training("new", self.start), w / "new/log", self.pieces() if no == 3 else None
        self.git()
        self.pins = {**{k: g.TO_FILL for k in g.SPECS}, **g.fixed_values(), **{k: f"{sha(f)}  {f}" for k, f in g.FIXED_FILES.items() if g._who(k) in (None, no)},
                     "RULES_TEXT_SHA256": v.sha256_text(g.rule_text(g.MAIN_REF)), "RULES_COMMIT": APPROVAL, "GATE_SHA256": sha(g.REPO / g.GATE_REL), "SCORE_JOB_SHA256": sha(g.REPO / g.JOB_REL)}
        self.pins["INDEPENDENT_CHECK"] = self.checked()
        self.commit()
        self.cand = w / "cand.json"
        assert self.make(self.cand) == 0
        self.commit(**{f"T{no}_CANDIDATE": f"{sha(self.cand)}  {self.cand}"})

    def checked(self, who="somebody else, 2026-12-26 07:55", **kw):
        """The pin INDEPENDENT_CHECK of a check that ended well."""
        return f"PASS; {who}; " + " ".join(f"{k}={kw.get(k, self.pins[k])}" for k in ("GATE_SHA256", "SCORE_JOB_SHA256", "RULES_TEXT_SHA256"))

    # --- models and the records beside them
    def training(self, name, start, data=None, ended="2026-12-25T18:46:23+01:00", **kw):
        """A training of 8 steps as run97.sh and avg97.py leave it; returns its export, the average of checkpoints 4 to 8. kw: other values for args.json."""
        run, data = self.w / name, data or self.data
        put(run / "env.first", f"# made up\nRUN={name}\nSTART={start}\nDATA={data}\nDATA_SHA={sha(data)}\nSTEPS=9\n")
        put(run / "ckpt/v0/args.json", {"model": str(start), "dataset": [str(data)], "max_steps": 8, "resume_from_checkpoint": None, **kw})
        put(run / "log", f"2026-12-25T01:00:00+01:00 start\n{ended} swift exit 0\n2026-12-25T18:50:00+01:00 DONE\n")
        model(self.no, run / "export", 248_320, SHAPE[self.no][1], T("2026-12-25T19:00"), texts=False)
        put(run / "export/average_report.json", {"start": str(start), "snapshots": [str(run / f"snap/checkpoint-{k}") for k in (4, 5, 6, 7, 8)]}, T("2026-12-25T19:00"))
        return run / "export"

    def mix(self, name, base, other, factor, at="2026-12-25T19:00"):
        """base + factor x (other - base), as mixg.py leaves it."""
        d = self.w / "models" / name
        model(self.no, d, 248_320, SHAPE[self.no][1], T(at), texts=False)
        put(d / "MIX.txt", f"{name} = {base} + {factor} * ({other} - {base})\n{{'same': 1}}\n", T(at))
        return d

    def pieces(self, name="vocab", rows=67_067, listed=None, **kw):
        """The calculation for a vocabulary of the first rows of the export."""
        f = put(self.w / f"{name}_list.json", list(range(rows if listed is None else listed)))
        return put(self.w / f"{name}_check.json", {"rows": rows, "share_questions": 0.0008, "share_answers": 0.0029, "share_items": 0.003, "list_file": str(f), "list_sha256": sha(f), **kw})

    # --- commits
    def git(self):
        real_show, real_git = mg.git_show, mg.git
        base = real_show(g.MAIN_REF, g.RULES_DOC).decode().split("\n## Approval")[0]
        self.status, self.lines, self.main = APPROVED, ["- L24-GATE: " + json.dumps(YES)], None
        self.changed = lambda text: text                                     # edits the rules at the approval and on registry-v1
        self.times = {APPROVAL: "2026-12-25T09:05:00+01:00", TEXT: "2026-12-25T02:05:51+01:00", OLDER: "2026-12-24T22:35:28+01:00"}
        self.history = [APPROVAL, TEXT, OLDER]

        def doc(lines):
            text = re.sub(r"(?m)^\*\*Status:.*$", lambda m: self.status, base)
            return self.changed(text) + "\n## Approval\n\n" + "\n".join(lines) + "\n"

        def show(rev, rel):
            if rel == g.PINS_REL:
                return self.committed
            if rev == g.GATE_REF:
                return (g.REPO / rel).read_bytes()
            if rel != g.RULES_DOC:
                return real_show(rev, rel)
            if rev == OLDER:
                return doc(self.lines).replace("at least + 20 points", "at least + 10 points").encode()
            return doc(self.main if rev == g.MAIN_REF and self.main is not None else self.lines).encode()

        def git(*a, **q):
            if a[0] == "log" and a[2] in self.times:
                return 0, self.times[a[2]] if a[1] == "-1" or "%H" not in a[1] else "\n".join(f"{c} {self.times[c]}" for c in self.history) + "\n"
            if a[0] == "log" and a[-1] in self.times:
                return 0, self.times[a[-1]] + "\n"
            return (0, "") if a[0] == "merge-base" and a[2] in self.times else real_git(*a, **q)
        self.mp.setattr(mg, "git_show", show)
        self.mp.setattr(mg, "git", git)

    def commit(self, **kw):
        self.pins.update(kw)
        self.committed = "".join(f"{k}={x}\n" for k, x in self.pins.items()).encode()
        (self.w / "PINS.txt").write_bytes(self.committed)

    # --- the commands
    def cmd(self, *a, early=False):
        a = (*a, "--run", self.run) if a == ("take-look",) else a
        return g.main(["--track", str(self.no), *(["--before-approval"] if early else []), *map(str, a)])

    def make(self, out, **kw):
        a = {"run": self.run, "what": "a test model", "choice": "the only one", "start": f"old={self.start}", "data": self.data, "log": self.log, "export": self.exp, "package": self.pkg, "out": out,
             "vocab-check": self.vocab, **kw}
        return self.cmd("make-candidate", *(y for k, x in a.items() if x is not None for z in (x if isinstance(x, list) else [x]) for y in (f"--{k}", z)))

    def make_mix(self, out, d, parts, logs=None, **kw):
        """make-candidate for the mix in folder d. parts: {folder: weight}."""
        return self.make(out, kind="blend", start=[f"m{i}:{x}={p}" for i, (p, x) in enumerate(parts.items())], export=d, log=[self.log] if logs is None else logs, **kw)

    def another(self, name):
        """A candidate file for other weights, a training of its own under the name of the run, pinned."""
        exp = self.training(name, self.start)
        f = self.w / f"cand_{name}.json"
        self.run = name
        assert self.make(f, export=exp, log=self.w / name / "log") == 0
        self.commit(**{f"T{self.no}_CANDIDATE": f"{sha(f)}  {f}"})

    def edit_candidate(self, f=None, **kw):
        """The candidate file with other values, pinned."""
        c = json.loads(self.cand.read_text())
        c.update(kw)
        f = put(f or self.w / f"cand_{len(list(self.w.glob('cand*')))}.json", c)
        self.commit(**{f"T{self.no}_CANDIDATE": f"{sha(f)}  {f}"})

    def dir(self, run=None):
        return self.w / "eval_l24/gate" / f"T{self.no}" / (run or self.run)

    def rec(self, name, run=None):
        f = self.dir(run) / f"{name}.json"
        return json.loads(f.read_text()) if f.is_file() else None

    def refused(self, run=None):
        fs = sorted(self.dir(run).glob("refused_*"), key=lambda f: f.stat().st_mtime_ns)
        return json.loads(fs[-1].read_text())["refused"] if fs else ""

    def failed(self, name="prelook"):
        return [k for k, b in self.rec(name)["bars"].items() if not b["passed"]]

    def dry(self, u, **kw):
        d = self.w / "eval_l24" / self.run / f"dry_run_{u}"
        res = {"gpu_memory_utilization": float(u), "gpu_memory_utilization_set_by": "--gpu-mem", "peak_gib": 77.0, "s_per_q_batched": kw.pop("batched", 0.03), "s_per_q_sequential": kw.pop("single", 0.5)}
        put(d / "dry_run.json", {"versions": {"vllm": "0.32.0"}, "engine_args": {"tensor_parallel_size": 1, "trust_remote_code": False}, "resources": res, "gpu": "NVIDIA H100 80GB HBM3",
                                 "n_pass1": 5, "n_pass2": 5, "truncated": 0, "repo": str(self.pkg), **kw}, T("2026-12-26T09:30"))
        if self.no == 3:
            put(d / "moe_kernel.txt", "Using TRITON Unquantized MoE backend\n")

    @property
    def ref(self):
        """The uploaded model, as the gate knows it."""
        return g.Model(g.reference_name(self.tr), g.reference_package(self.tr, self.pins), "2026-12-26T08:05:00+01:00")

    def new(self):
        return g.Model(self.run, json.loads(g.pin_file(self.pins, f"T{self.no}_CANDIDATE").read_text())["package"], "2026-12-26T09:00:00+01:00")

    def reference(self, early=False, right={}, **kw):
        """The uploaded model's runs, once: opened at 08:05, made from 08:10 on."""
        if not (g.ROOT / "gate" / f"T{self.no}" / "reference.json").exists():
            self.t = T("2026-12-26T08:05")
            assert self.cmd("begin-reference", early=early) == 0
            made_runs(self.ref, {**OLD, **right}, T("2026-12-26T08:10"), **kw)

    def score(self, right={}, early=False, **kw):
        """The reference's runs; begin at 09:00, the candidate's runs from 09:10 on, the dry runs at 09:30."""
        self.reference(early)
        self.t = T("2026-12-26T09:00")
        assert self.cmd("begin", early=early) == 0, self.refused()
        made_runs(self.new(), {**NEW, **right}, T("2026-12-26T09:10"), **kw)
        put(self.w / "eval_l24" / self.run / "package.txt", f"{self.pkg}\n")
        for u in ("0.92", "0.90"):
            self.dry(u)
        self.t = T("2026-12-26T10:00")

    def prelook(self, right={}, **kw):
        self.score(right, **kw)
        return self.cmd("decide", "--phase", "prelook")

    def look(self, at="2026-12-26T12:00:00", rc=0, take=True, end=True, name=None, **kw):
        """The one look, as the job takes it: take-look, the START line, the score file, the END line."""
        self.t = t = T(at)
        if take:
            assert self.cmd("take-look") == 0, self.refused()
        f = put(v.DEV_SCORES / f"{self.run}{v.DEV_TAG}.json", score_file(self.no, **{"package": str(self.pkg), **kw}), t + dt.timedelta(seconds=30))
        pre, c = sha(self.dir() / "prelook.json"), name or f"T{self.no}"
        self.line(t, f"MOE-DEV-LOOK-START cand={c} run={self.run} prelook_sha256={pre}")
        if end:
            self.line(t + dt.timedelta(seconds=60), f"MOE-DEV-LOOK-END cand={c} run={self.run} rc={rc} aggregate_sha256={sha(f)}")
        self.t = t + dt.timedelta(minutes=5)
        return f

    def line(self, at, text, caller=None):
        with open(self.w / "logs/dev_access.log", "a") as h:
            h.write(f"{at.strftime('%Y-%m-%dT%H:%M:%S')}\t{caller or g.JOB_CALLER}\t{text}\n")

    def final(self):
        return self.cmd("decide", "--phase", "final")


def build(monkeypatch, tmp_path, no):
    monkeypatch.setitem(g.TRACKS, no, g.TRACKS[no])                          # restored afterwards
    return World(monkeypatch, tmp_path, no)


@pytest.fixture(params=[3, 2], ids=["track3", "track2"])
def world(request, monkeypatch, tmp_path):
    cwd = os.getcwd()
    yield build(monkeypatch, tmp_path, request.param)
    os.chdir(cwd)


@pytest.fixture
def world3(monkeypatch, tmp_path):
    cwd = os.getcwd()
    yield build(monkeypatch, tmp_path, 3)
    os.chdir(cwd)


@pytest.fixture
def world2(monkeypatch, tmp_path):
    cwd = os.getcwd()
    yield build(monkeypatch, tmp_path, 2)
    os.chdir(cwd)


def refuses(world, why, *a, early=False):
    """The command refuses with this reason; no record is written."""
    before = sorted(x.name for x in world.dir().glob("*.json") if not x.name.startswith("refused")) if world.dir().is_dir() else []
    assert world.cmd(*a, early=early) == 2 and why in world.refused(), world.refused()
    assert sorted(x.name for x in world.dir().glob("*.json") if not x.name.startswith("refused")) == before


# --- the rules and the code ----------------------------------------------------------------------------------------------------------------
def test_the_numbers_in_the_code_are_those_of_the_committed_rules():
    t = " ".join(g.rule_text(g.MAIN_REF).split())
    for words in ("MSV-ID Pass 1 and Pass 2 each at least the reference - 1.0; MSV-new (ext5 and ext6) Pass 1 at least - 2.0; Track 3 also ext7 at least - 3.0",
                  "Proxy unseen_v92 without the two chance-level datasets at least - 1.0 (Track 3) and - 1.5 (Track 2)", "Counting set M1 at least - 3.0. Boxes on MSV-ID at least - 2.0",
                  'role "cell") at least + 20 points; its neighbour labels (role "neighbour") at least - 5.0',
                  "Pass 1 parsed at least 0.997, Pass 2 complete, no grader-directed text, at most 5 cut-off replies in all sets",
                  "vLLM 0.32.0 on one H100, at most 10 s per question; Track 3 at most 4B active and 12B total", "A version of our own model with 4, 8 or 12 of its 40 text layers left out",
                  "S at least X3's S (0.4799, exact comparison), S without counting items at least X3's - 0.0157, at most 5 malformed replies. Track 2: T, base, and base without counting each "
                  "at least rc5's (0.3939, 0.4696), at most 5 malformed replies", "E = [0.8 (0.4 a + 0.1 b + 0.5 c) + 0.2 (0.5 C_a + 0.5 C_c)] x (4.66e9 / P)^0.1",
                  "Track 2: the same without the size factor. Ties within 0.3% of E: the smaller change from the uploaded model",
                  "c alone does not decide between candidates that differ by less than 1.5 in E: then the mean of c over its eight datasets must agree in sign",
                  "If two candidates differ by less than 1.5 in E and the mean of c over its eight datasets does not agree in sign, they count as a tie: the smaller change from the uploaded model goes on",
                  "read strictly: at most 1% of the ITEMS (question or answer or both) may be written with other word pieces, each source left out in turn, in the calculation that the candidate's file names",
                  "E of an uploaded model is computed with its own size (X3: 2,890,179,952 active", "Size (Track 3, added 22:10):** the final package may keep fewer vocabulary rows than X3's 127,961",
                  "a step of up to 125% from a model's start is also allowed as a candidate, under the same bars and the same single look",
                  "Further rounds** are allowed until Sat Dec 26 12:00: other training rows from approved datasets, another start among our own models, or an average or partial step (85%)", "training ends Sat Dec 26 12:00; looks by Sat Dec 26 20:00; frozen and independently checked by Sun "
                  "Dec 27 08:00; private upload by Sun Dec 27 12:00", "No second look",
                  "made with the package in **three runs of every set and nine runs of the counting set M1**, each a new start of the engine; in the same way for the track's reference, the "
                  "uploaded package of X3 or rc5", "Every bar and E use the **mean over the runs** of the candidate minus the mean over the runs of the reference. Bar 5 (readable, complete, not cut "
                  "off) must hold in every single run", "No number is looked at before all runs of the candidate and of the reference are complete; none is left out or replaced (a run that breaks off "
                  "for a technical reason is made again as a whole, and this is recorded); there is no further run afterwards. All runs are kept and reported",
                  "a model that misses a bar in the mean is out, also under another name or with another vocabulary list", "The dev look stays a single look with one run"):
        assert words in t, words
    both = {"MSV_ID_P1": -1, "MSV_ID_P2": -1, "EXT5": -2, "EXT6": -2, "COUNTING": -3, "BOXES": -2, "CELL": 20, "NEIGHBOUR": -5}
    assert g.TRACKS[3].limits == {**both, "EXT7": -3, "PROXY": -1} and g.TRACKS[2].limits == {**both, "PROXY": F(-3, 2)}
    assert (str(g.S_NC_MARGIN), g.MAX_CUT, g.MAX_MALFORMED, g.MAX_S_PER_Q, mg.X7_MAX_S_PER_Q, mg.X7_VLLM, g.TIE, g.CLOSE, g.WEIGHTS, g.VOCAB_LIMIT, g.reference_size(g.TRACKS[3])) == \
        ("0.0157", 5, 5, 10, 10, "0.32.0", F(3, 1000), F(3, 200), (F(-1, 4), F(5, 4)), F(1, 100), 2_890_179_952)
    assert (mg.MOE_CAP_ACTIVE, mg.MOE_CAP_TOTAL, g.TRACKS[3].layers, g.TRACKS[2].layers) == (4_000_000_000, 12_000_000_000, (40, 36, 32, 28), (32,))
    assert [mg.iso(x) for x in (g.TRAINED_BY, g.LOOK_BY, g.FROZEN_BY, g.UPLOAD_BY)] == [f"2026-12-{x}:00:00+01:00" for x in ("26T12", "26T20", "27T08", "27T12")]
    assert g.CHANCE == ("firat_lumbar_mri_stenosis_grade", "garden_femoral_neck_ct")
    assert {s: len(g.runs_of(s)) for s in g.SETS} == {**{s: 3 for s in g.SETS}, "m1": 9} and len(g.UNITS) == len(set(g.UNITS)) == 6 * 3 + 9


def test_the_references_on_dev_come_out_of_the_records_exactly():
    """X3's and rc5's gates wrote them; no score file is opened."""
    pins = {k: f"{'0' * 64}  {f}" for k, f in g.FIXED_FILES.items()}
    a, b = (g.reference_on_dev(g.TRACKS[n], pins) for n in (3, 2))
    assert (a["base"], a["T_nc"], a["P"], a["malformed"]) == (F("0.4575"), F(1082, 2900), 2_890_179_952, 3) and str(a["S"]).startswith("0.479885029241320")
    assert str(a["S_nc"]).startswith("0.473489455782081") and float(a["base_nc"]) == pytest.approx(0.451403, abs=5e-7)
    assert (b["base"], b["T"], b["T_nc"], b["malformed"]) == (F("0.4696"), F(1224, 3107), F(1095, 2900), 0) and float(b["base_nc"]) == pytest.approx(0.456529, abs=5e-7)


def test_a_record_that_does_not_reproduce_its_own_numbers_refuses(tmp_path):
    real = json.loads(g.FIXED_FILES["X3_FINAL_RECORD"].read_text())
    for fn in (lambda r: r.update(status="NOT_PASSED"), lambda r: r["dev"][g.TRACKS[3].ref_run].update(base=0.4574), lambda r: r["dev"][g.TRACKS[3].ref_run].update(T_nc=0.3732),
               lambda r: r["bars"]["DEV"].update(P=2_890_179_953)):
        r = json.loads(json.dumps(real))
        fn(r)
        with pytest.raises(g.Refused):
            g.reference_on_dev(g.TRACKS[3], {"X3_FINAL_RECORD": f"{'0' * 64}  {put(tmp_path / 'x.json', r)}"})


def test_harness_scoring_code_and_judge_are_the_pinned_ones(monkeypatch, tmp_path):
    assert g.code_problems() == []                                           # this checkout and registry-v1, as they are
    real = mg.git
    for a, b, why in ((("rev-parse", "HEAD:eval"), (0, "1" * 40), "HEAD:eval is tree"), (("status", "--porcelain", "--untracked-files=no", "--", "eval/"), (0, " M eval/x.py"), "uncommitted changes in eval/"),
                      (("rev-parse", "registry-v1:train/rewards.py"), (0, "1" * 40), "train/rewards.py is blob"),
                      (("rev-parse", "HEAD:tools/v95/v95_gate.py"), (0, "1" * 40), "tools/v95/v95_gate.py is blob"), (("rev-parse", "registry-v1:tools/v95/v95_gate.py"), (0, "1" * 40), "tools/v95/v95_gate.py is blob"),
                      # the list that tells the guard which folders are quarantined
                      (("rev-parse", "HEAD:configs/denylist.yaml"), (0, "1" * 40), "configs/denylist.yaml is blob"), (("rev-parse", "registry-v1:configs/denylist.yaml"), (0, "1" * 40), "configs/denylist.yaml is blob"),
                      (("status", "--porcelain", "--untracked-files=no", "--", "configs/denylist.yaml"), (0, " M configs/denylist.yaml"), "configs/denylist.yaml has uncommitted changes")):
        monkeypatch.setattr(mg, "git", lambda *x, **q: b if x == a else real(*x, **q))
        assert any(why in p for p in g.code_problems()), why
    monkeypatch.setattr(g, "OLD_PINS_SHA256", "0" * 64)
    with pytest.raises(g.Refused, match="not the pin file of the earlier gates"):
        g.code_problems()


def test_the_committed_pins_name_this_gate_and_this_job():
    """PINS.txt of this checkout: every value that can be computed is right."""
    pins, p = v.parse_pins((g.REPO / "tools/l24/PINS.txt").read_text())
    assert p == [] and set(pins) == set(g.SPECS)
    assert (pins["GATE_SHA256"], pins["SCORE_JOB_SHA256"]) == (sha(HERE / "l24_gate.py"), sha(HERE / "score_l24.sh"))
    assert all(pins[k] == x for k, x in g.fixed_values().items())
    assert all(pins[k] == f"{sha(f)}  {f}" for k, f in g.FIXED_FILES.items())


# --- the bars on our own sets ---------------------------------------------------------------------------------------------------------------
# track, group, right answers exactly at the limit, the bar; more: other groups that keep the other bars where they are
AT = [(0, "regions", 136, "MSV_ID_P1", {}), (0, "meta", 194, "MSV_ID_P2", {}), (0, "ext5", 78, "EXT5", {}), (0, "ext6", 78, "EXT6", {}), (3, "ext7", 67, "EXT7", {}), (3, "proxy", 8, "PROXY", {}),
      (2, "proxy", 7, "PROXY", {}), (0, "m1", 37, "COUNTING", {}), (0, "boxes", 136, "BOXES", {"regions": 150}), (0, "cell", 50, "CELL", {}), (0, "neighbour", 75, "NEIGHBOUR", {})]


@pytest.mark.parametrize("step", [-1, 0, 1], ids=["just below", "at the limit", "just above"])
@pytest.mark.parametrize("no,group,k,bar,more", [(n, *x[1:]) for x in AT for n in (3, 2) if x[0] in (0, n)])
def test_every_own_set_bar_on_both_sides_of_its_limit(monkeypatch, tmp_path, no, group, k, bar, more, step):
    w = build(monkeypatch, tmp_path, no)
    assert w.prelook({group: k + step, **more}) == (10 if step < 0 else 0), w.refused()
    r = w.rec("prelook")
    assert r["status"] == ("NOT_PASSED" if step < 0 else "LOOK_AUTHORIZED") and w.failed() == ([bar] if step < 0 else [])
    b = r["bars"][bar]
    assert (b["diff"] == pytest.approx(b["limit"], abs=1e-12)) == (step == 0) and b["range95"][0] <= b["diff"] <= b["range95"][1]


def test_ext7_is_no_bar_for_track_2(world2):
    assert world2.prelook({"ext7": 0}) == 0
    r = world2.rec("prelook")
    assert "EXT7" not in r["bars"] and r["reported_only"]["ext7, Pass 1"]["diff"] == pytest.approx(-0.7) and "passed" not in r["reported_only"]["ext7, Pass 1"]


def test_the_two_chance_level_datasets_and_the_boxes_of_the_gap_test_are_only_reported(world):
    assert world.prelook({"chance": 0, "cell_boxes": 0, "neighbour_boxes": 0}) == 0
    r = world.rec("prelook")
    assert r["reported_only"]["full proxy, Pass 1"]["diff"] == pytest.approx(-10 / 220) and r["reported_only"]["gap test, boxes, role neighbour"]["diff"] == pytest.approx(-0.5)
    assert r["bars"]["PROXY"]["n"] == 200


FORM = [(dict(spoiled={"regions": 1}), True), (dict(spoiled={"regions": 2}), False), (dict(spoiled={"proxy": 3}), True), (dict(spoiled={"proxy": 4}), False),       # 1,257 and 1,256 of 1,260
        (dict(spoiled={"proxy_meta": 1}), False), (dict(spoiled={"proxy_meta": 1}, cut={"proxy_meta": 1}), True),       # a metadata reply that does not parse: only if it was cut off
        (dict(cut={"regions": 2, "meta": 2, "m1": 1}), True), (dict(cut={"regions": 2, "meta": 2, "m1": 2}), False),       # over all sets and passes together
        (dict(grader={"ext7": 1}), False), (dict(grader={"ext7_meta": 1}), False), (dict(grader={"m1": 1}), False)]


@pytest.mark.parametrize("kw,ok", FORM)
def test_the_form_of_the_replies(world, kw, ok):
    assert world.prelook(**kw) == (0 if ok else 10), world.refused()
    assert world.failed() == ([] if ok else ["FORMAT"])


@pytest.mark.parametrize("parsed,ok", [(996, False), (997, True), (998, True)])
def test_the_share_of_parsed_replies_is_exact(parsed, ok):
    one = {"replies": 1000, "parsed": parsed, "cut": 0, "grader": 0}
    two = {"replies": 9, "parsed": 9, "cut": 0, "cut_unparsed": 0, "fields_absent": 0, "grader": 0}
    assert g.form_of({"msv_id": {"pass1": one, "pass2": two}})["passed"] is ok
    assert g.form_of({"msv_id": {"pass1": {**one, "parsed": 1000}, "pass2": two}, "m1": {"pass1": {**one, "parsed": 2 * parsed - 1000}}})["passed"] is ok        # over all sets


# --- E ----------------------------------------------------------------------------------------------------------------------------------------
def test_e_has_the_size_factor_in_track_3_and_not_in_track_2(world):
    assert world.prelook() == 0
    e = world.rec("prelook")["E"]["candidate"]
    a, b, c = (4 * 0.7 + 4 * 0.8 + 2 * 0.7) / 10, (28 / 50 + 27 / 50 + 0.3 + 0.3) / 4, 10 / 200           # a: ten datasets; b: four; c without the two at chance level
    base = 0.8 * (0.4 * a + 0.1 * b + 0.5 * c) + 0.2 * (0.5 * 196 / 200 + 0.5 * 12 / 20)
    assert (e["a"], e["b"], e["c"], e["C_a"], e["C_c"], e["base"]) == pytest.approx((a, b, c, 0.98, 0.6, base), abs=1e-12)
    assert (e["datasets_a"], e["datasets_b"], e["datasets_c"]) == (10, 4, 2) and e["c_mean_over_datasets"] == pytest.approx(c)           # not part of E
    assert e["c_right_of_all_by_dataset"] == {"proxy_0": [5, 100], "proxy_1": [5, 100]}
    if world.no == 3:
        assert e["P_active"] == 2_640_758_128 and e["E"] == pytest.approx(base * (4.66e9 / 2_640_758_128) ** 0.1, rel=1e-12) and e["size_factor"] > 1.058
    else:
        assert e["P_active"] == 9_409_813_744 and e["size_factor"] == 1 and e["E"] == pytest.approx(base, abs=1e-15)


def rival(world, name, status=None, **right):
    """Another candidate of the track, with other weights, that this gate has scored."""
    keep, run = world.pins[f"T{world.no}_CANDIDATE"], world.run
    world.another(name)
    world.score(right)
    assert world.cmd("report") == 0
    if status:
        world.dry("0.90", batched=11 if status == "NOT_PASSED" else 1)
        assert world.cmd("decide", "--phase", "prelook") == (10 if status == "NOT_PASSED" else 0) and world.rec("prelook")["status"] == status
    e = json.loads(sorted(world.dir().glob("own_*.json"))[-1].read_text())["E"]["candidate"]["E"]
    world.run = run
    world.commit(**{f"T{world.no}_CANDIDATE": keep})
    return e


def test_the_highest_e_goes_to_the_look(world):
    name = f"l24_t{world.no}_other"
    high = rival(world, name, cell=100)
    world.score()
    refuses(world, f"another candidate has a higher E and passes our own sets: {name}", "decide", "--phase", "prelook")
    assert high > 1.003 * 0.4488


@pytest.mark.parametrize("kw", [dict(cell=56), dict(cell=54), dict(cell=100, m1=0), dict(cell=100, status="NOT_PASSED")], ids=["a tie above", "a tie below", "misses a bar", "its dry run failed"])
def test_a_tie_or_a_candidate_that_is_out_does_not_stop_the_look(world, kw):
    rival(world, f"l24_t{world.no}_other", **kw)
    assert world.prelook() == 0, world.refused()
    o = world.rec("prelook")["others"]
    assert [x["place"] for x in o] == (["tie"] if set(kw) == {"cell"} else [])
    assert ("l24_t%d_other" % world.no in (world.dir() / "prelook.txt").read_text()) == bool(o)


def test_a_better_candidate_that_comes_after_the_authorization_stops_the_look(world):
    assert world.prelook() == 0
    rival(world, f"l24_t{world.no}_other", cell=100)
    world.t = T("2026-12-26T11:00")
    refuses(world, "another candidate has a higher E", "verify")
    refuses(world, "another candidate has a higher E", "take-look")
    assert not g.lock_file(world.tr).exists()


# E, c and c by dataset of another candidate against one with 0.5, 0.4, 0.4
PLACES = [((0.5015, 0.4, 0.4), "tie"), ((0.501501, 0.4, 0.41), "higher"), ((0.4985, 0.4, 0.39), "lower"), ((0.49851, 0.4, 0.39), "tie"),               # 0.3% of E
          ((0.501501, 0.4, 0.4), "tie: c"), ((0.4985, 0.4, 0.4), "tie: c"),                                                       # c by dataset equal: it does not agree
          ((0.5149, 0.43, 0.41), "higher"), ((0.5149, 0.43, 0.4), "tie: c"), ((0.5149, 0.43, 0.39), "tie: c"), ((0.515, 0.43, 0.39), "higher"),       # 1.5 points
          ((0.5149, 0.4, 0.39), "tie: c"), ((0.5149, 0.39, 0.39), "tie: c"), ((0.5149, 0.39, 0.41), "higher"),                     # c over all questions does not matter
          ((0.4851, 0.37, 0.41), "tie: c"), ((0.4851, 0.37, 0.39), "lower"), ((0.485, 0.37, 0.41), "lower"), ((0.4851, 0.41, 0.39), "lower"), ((0.5015, 0.43, 0.39), "tie")]


@pytest.mark.parametrize("other,place", PLACES)
def test_when_two_candidates_are_a_tie(other, place):
    mine = dict(zip(("E", "c", "c_mean_over_datasets"), (0.5, 0.4, 0.4)))
    assert g.against(mine, dict(zip(mine, other))) == place
    back = {"higher": "lower", "lower": "higher"}.get(place, place)
    assert g.against(dict(zip(mine, other)), mine) == back                    # the same from the other side


def test_c_alone_does_not_decide_between_close_candidates(world):
    other = f"l24_t{world.no}_other"
    rival(world, other, proxy=14)                                            # + 0.8 points of E, all of it from c
    world.score()
    refuses(world, f"another candidate has a higher E and passes our own sets: {other}", "decide", "--phase", "prelook")
    f = max(world.dir(other).glob("own_*.json"))
    os.chmod(f, 0o600)
    r = json.loads(f.read_text())
    r["E"]["candidate"]["c_mean_over_datasets"] -= 0.03                      # as if the gain came from one large dataset
    f.write_text(json.dumps(r))
    assert world.cmd("decide", "--phase", "prelook") == 0, world.refused()
    assert world.rec("prelook")["others"][0]["place"] == "tie: c" and "c by dataset does not point the same way" in (world.dir() / "prelook.txt").read_text()


def test_a_candidate_that_was_begun_and_not_reported_is_not_forgotten(world):
    other, mine = f"l24_t{world.no}_other", world.run
    keep = world.pins[f"T{world.no}_CANDIDATE"]
    world.another(other)
    world.score({"cell": 100})                                               # all runs made, never reported
    world.run = mine
    world.commit(**{f"T{world.no}_CANDIDATE": keep})
    world.score()
    refuses(world, f"begun and neither reported nor withdrawn: {other}", "decide", "--phase", "prelook")
    assert world.cmd("withdraw", "--run", other, "--why", "its data were wrong") == 0 and world.cmd("decide", "--phase", "prelook") == 0, world.refused()
    third = f"l24_t{world.no}_third"                                         # and one that comes after the authorization
    world.another(third)
    world.score()
    world.run = mine
    world.commit(**{f"T{world.no}_CANDIDATE": keep})
    world.t = T("2026-12-26T11:00")
    refuses(world, f"begun and neither reported nor withdrawn: {third}", "take-look")
    assert not g.lock_file(world.tr).exists()


def test_a_withdrawn_candidate_is_out_with_its_reason(world):
    other = f"l24_t{world.no}_other"
    rival(world, other, cell=100)
    world.score()
    assert world.cmd("decide", "--phase", "prelook") == 2                      # the other one has the higher E
    assert world.cmd("withdraw", "--run", other, "--why", " ") == world.cmd("withdraw", "--run", "l24_x", "--why", "x") == 2
    assert world.cmd("withdraw", "--run", other, "--why", "an error in its data") == 0 and world.cmd("withdraw", "--run", other, "--why", "again") == 2
    assert world.cmd("decide", "--phase", "prelook") == 0 and world.rec("prelook")["others"][0]["place"] == "withdrawn: an error in its data"
    assert "an error in its data" in (world.dir() / "prelook.txt").read_text()
    world.look()
    assert world.cmd("withdraw", "--run", world.run, "--why", "x") == 2          # the look is its own: its result counts


def test_a_withdrawn_candidate_takes_no_look(world):
    world.score()
    assert world.cmd("withdraw", "--run", world.run, "--why", "x") == 0
    refuses(world, "was withdrawn: x", "decide", "--phase", "prelook")
    world.another(world.run + "b")
    assert world.prelook() == 0 and world.cmd("withdraw", "--run", world.run, "--why", "y") == 0
    refuses(world, "was withdrawn: y", "take-look")
    assert not g.lock_file(world.tr).exists()


# --- verdicts ---------------------------------------------------------------------------------------------------------------------------------------
def test_a_missing_verdict_refuses_and_the_job_is_told_which(world, capsys):
    world.pair[0].write_text('{"id": "1", "prompt": "another"}\n')
    world.score()
    for a in (("decide", "--phase", "prelook"), ("report",)):
        capsys.readouterr()
        assert world.cmd(*a) == 2
        said = capsys.readouterr()
        assert "some answers need a judge verdict that no judged pair holds" in said.err and said.out == "" and not re.search(r"\d+ Pass-1 items", said.err)         # not how many
    out = world.w / "eval_l24/judge" / f"T{world.no}" / "S_1/pending.jsonl"
    assert world.cmd("pending", "--runs", world.run, "--out", out) == 0 and json.loads(capsys.readouterr().out)["pending"] == 1        # the same prompt from every set and run, once
    q = json.loads(out.read_text())
    put(out.with_name("verdicts.jsonl"), json.dumps({"id": q["id"], "verdict": 0}) + "\n")
    assert world.cmd("pending", "--runs", world.run, "--out", world.w / "x.jsonl") == 0 and json.loads(capsys.readouterr().out)["pending"] == 0
    assert world.cmd("decide", "--phase", "prelook") == 0 and len(world.rec("prelook")["judge_pairs"]["of_this_track"]) == 1


def rewrite(m, r, s, edit, n=1):
    """A run that gave other answers: the file changed by edit, its record and its line in runs.log as if they had been so from the start."""
    f, rec = g.pred_files(g.ROOT / m.name / r, s)[n - 1], g.record_of(m.name, r, s)
    at, old, book = f.stat().st_mtime, sha(rec), g.ROOT / m.name / "runs.log"
    put(f, edit(f.read_text())), os.utime(f, (at, at))
    x = json.loads(rec.read_text())
    x["files"][str(f.relative_to(rec.parent))] = sha(f)
    put(rec, x)
    book.write_text(book.read_text().replace(old, sha(rec)))


@pytest.mark.parametrize("who", ["new", "old"])
@pytest.mark.parametrize("run", ["r1", "r3"])
def test_a_missing_verdict_in_a_single_run_of_either_model_refuses(world, who, run):
    world.score()
    m = world.new() if who == "new" else world.ref
    rewrite(m, run, "covcheck_v1", lambda x: x.replace('\\"no\\"', '\\"maybe\\"', 1))
    refuses(world, f"{m.name} {run} on covcheck_v1: some answers need a judge verdict", "decide", "--phase", "prelook")


def test_a_verdict_that_cannot_be_read_counts_as_wrong_and_is_named(world):
    world.pair[1].write_text('{"id": "1", "verdict": null}\n')
    assert world.prelook() == 0
    assert world.rec("prelook")["unreadable_verdicts_counted_wrong"]["candidate"] > 100


def test_a_question_without_an_answer_or_with_two_refuses(world):
    """The end of a run looks at this too; here the record says that all is well."""
    world.score()
    f = g.pred_files(world.w / "eval_l24" / world.run / "r2", "msv_id")[0]
    text = f.read_text()
    rewrite(world.new(), "r2", "msv_id", lambda x: "".join(x.splitlines(True)[1:]))
    refuses(world, "predictions do not cover each item row exactly once", "decide", "--phase", "prelook")
    rewrite(world.new(), "r2", "msv_id", lambda x: text + text.splitlines(True)[0])
    refuses(world, "predictions do not cover each item row exactly once", "decide", "--phase", "prelook")
    rewrite(world.new(), "r2", "msv_id", lambda x: text)
    assert world.cmd("decide", "--phase", "prelook") == 0, world.refused()


# --- dry runs -------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kw,ok", [(dict(batched=10), True), (dict(batched=10.001), False), (dict(single=10), True), (dict(single=10.001), False), (dict(single=None), False), (dict(n_pass2=0), False)])
def test_dry_run_speed(world, kw, ok):
    world.score()
    world.dry("0.90", **kw)
    assert world.cmd("decide", "--phase", "prelook") == (0 if ok else 10) and world.failed() == ([] if ok else ["DRY_RUNS"])


@pytest.mark.parametrize("kw,why", [(dict(versions={"vllm": "0.31.0"}), "vLLM 0.31.0"), (dict(repo="/other"), "another folder"), (dict(gpu="A100"), "not an H100")])
def test_a_dry_run_of_something_else_refuses(world, kw, why):
    world.score()
    world.dry("0.92", **kw)
    refuses(world, why, "decide", "--phase", "prelook")


def test_a_missing_or_old_dry_run_refuses_and_one_that_failed_twice_fails(world):
    world.score()
    d = world.w / "eval_l24" / world.run / "dry_run_0.92"
    os.utime(d / "dry_run.json", (T("2026-12-25T19:59").timestamp(),) * 2)
    refuses(world, "older than the package", "decide", "--phase", "prelook")
    (d / "dry_run.json").unlink()
    refuses(world, "no dry run at 0.92", "decide", "--phase", "prelook")
    put(d / "FAILED", "exit 1 after two attempts", T("2026-12-26T09:30"))
    assert world.cmd("decide", "--phase", "prelook") == 10 and world.failed() == ["DRY_RUNS"]


# --- the bars of the look ---------------------------------------------------------------------------------------------------------------------------------
# Track 3 at P = 2,640,758,128: the lowest four-decimal base, and the fewest right answers without counting (C = 0.8), that reach the bars
_f, _r = [(4.66e9 / p) ** 0.1 for p in (2_640_758_128, 2_890_179_952)]
BASE = next(k for k in range(4000, 5000) if k * _f >= 4575 * _r)
NC = next(k for k in range(2000) if _f * (0.8 * k / 2900 + 0.16) - _r * (0.8 * 1082 / 2900 + 0.2 * 0.7646) >= -0.0157)
LOOK3 = [("S", dict(base=f"0.{BASE - 1}"), False), ("S", dict(base=f"0.{BASE}"), True), ("S", dict(base=f"0.{BASE + 1}"), True), ("S_WITHOUT_COUNTING", dict(other=NC - 1), False),
         ("S_WITHOUT_COUNTING", dict(other=NC), True), ("S_WITHOUT_COUNTING", dict(other=NC + 1), True), ("MALFORMED", dict(malformed=6), False), ("MALFORMED", dict(malformed=5), True),
         ("MALFORMED", dict(malformed=4), True)]
LOOK2 = [("T", dict(counting=128), False), ("T", {}, True), ("T", dict(counting=130), True), ("BASE", dict(base="0.4695"), False), ("BASE", dict(base="0.4697"), True),
         ("BASE_WITHOUT_COUNTING", dict(other=1094, counting=130), False), ("BASE_WITHOUT_COUNTING", dict(C="0.7722"), False), ("BASE_WITHOUT_COUNTING", dict(other=1096), True),
         ("MALFORMED", dict(malformed=6), False), ("MALFORMED", dict(malformed=5), True)]


@pytest.mark.parametrize("no,bar,kw,ok", [(3, *x) for x in LOOK3] + [(2, *x) for x in LOOK2])
def test_every_bar_of_the_look_on_both_sides_of_its_limit(monkeypatch, tmp_path, no, bar, kw, ok):
    w = build(monkeypatch, tmp_path, no)
    assert w.prelook() == 0
    w.look(**kw)
    assert w.final() == (0 if ok else 10), w.refused()
    r = w.rec("final")
    assert r["status"] == ("PASSED" if ok else "NOT_PASSED") and w.failed("final") == ([] if ok else [bar])
    assert set(r["bars"]) == ({"S", "S_WITHOUT_COUNTING", "MALFORMED"} if no == 3 else {"T", "BASE", "BASE_WITHOUT_COUNTING", "MALFORMED"})


def test_s_is_compared_exactly_at_equality():
    r = g.reference_on_dev(g.TRACKS[3], {k: f"{'0' * 64}  {f}" for k, f in g.FIXED_FILES.items()})
    n = {"base": r["base"], "base_nc": r["base_nc"], "malformed": 0}
    same, less = g.look_bars(g.TRACKS[3], n, r, g.P_X3), g.look_bars(g.TRACKS[3], {**n, "base": F("0.4574")}, r, g.P_X3)
    assert same["S"]["passed"] and same["S"]["diff"] == 0 and not less["S"]["passed"]
    assert not g.look_bars(g.TRACKS[3], n, r, g.P_X3 + 1)["S"]["passed"] and g.look_bars(g.TRACKS[3], n, r, g.P_X3 - 1)["S"]["passed"]                # one parameter decides


def test_track_2_has_no_size_factor_at_the_look():
    r = g.reference_on_dev(g.TRACKS[2], {k: f"{'0' * 64}  {f}" for k, f in g.FIXED_FILES.items()})
    n = {**r, "malformed": 0}
    assert g.look_bars(g.TRACKS[2], n, r, 1) == g.look_bars(g.TRACKS[2], n, r, 10 ** 12) and g.look_bars(g.TRACKS[2], n, r, 1)["BASE"]["candidate"] == F("0.4696")


# --- the user's approval ----------------------------------------------------------------------------------------------------------------------------------------
def yes(**kw):
    return "- L24-GATE: " + json.dumps({**YES, **kw})


APPROVAL_FAULTS = {
    "proposed": (dict(status="**Status: PROPOSED, waiting for the user.**"), "the rules are not approved"), "both words": (dict(status="**Status: APPROVED (was PROPOSED)**"), "not approved"),
    "another word": (dict(status="**Status: DRAFT.**"), "not approved"), "not approved": (dict(status="**Status: NOT APPROVED yet.**"), "not approved"),
    "approved in part of a word": (dict(status="**Status: APPROVEDX**"), "not approved"), "two status lines": (dict(status=f"{APPROVED}\n{APPROVED}"), "not approved"),
    "a second status that says something else": (dict(status=f"{APPROVED}\n**Status: PROPOSED.**"), "not approved"), "approved and no more": (dict(status="**Status: APPROVED**"), "not approved"),
    "approved without a time": (dict(status="**Status: APPROVED by the user (see Approval).**"), "not approved"), "approved with a question": (dict(status="**Status: APPROVED? no"), "not approved"),
    "approved and more words": (dict(status=APPROVED + " Drafted by the assistant."), "not approved"), "approved by somebody else": (dict(status=APPROVED.replace("the user", "the assistant")), "not approved"),
    "approved with a condition": (dict(status=APPROVED.replace("(see Approval)", "(if x6 passes)")), "not approved"), "approved in small letters": (dict(status=APPROVED.replace("APPROVED", "approved")), "not approved"),
    "no line": (dict(lines=[]), "the user's approval is not recorded"), "two lines": (dict(lines=[yes(), yes()]), "not recorded"), "another gate's line": (dict(lines=[yes().replace("L24", "X3")]), "not recorded"),
    "no words": (dict(lines=[yes(words=" ")]), "needs exactly approved"), "one key more": (dict(lines=[yes(by="agent")]), "needs exactly approved"), "no zone": (dict(lines=[yes(at="2026-12-25T09:00:00")]), "needs exactly approved"),
    "not json": (dict(lines=["- L24-GATE: yes"]), "needs exactly approved"), "a part missing": (dict(lines=[yes(approved=["L-1", "L-2", "L-3"])]), "does not cover L-4"),
    "no track": (dict(lines=[yes(tracks=[])]), "needs exactly approved"), "an unknown track": (dict(lines=[yes(tracks=[1, 2, 3])]), "needs exactly approved"),
    "a part twice": (dict(lines=[yes(approved=["L-1", "L-1"])]), "needs exactly approved"),
    "a yes to an older text": (dict(lines=[yes(at="2026-12-25T02:05:50+01:00")]), "not between the last change of the rules (2026-12-25T02:05:51+01:00)"),
    "a yes from after its commit": (dict(lines=[yes(at="2026-12-25T09:10:01+01:00")]), "not between the last change"), "changed later": (dict(main=[yes(words="other")]), "the approval changed"),
    "withdrawn": (dict(main=[]), "not recorded"), "another text": (dict(changed=lambda t: t.replace("at least + 20 points", "at least + 15 points")), "are not the text this gate was written for")}


@pytest.mark.parametrize("kw,why", APPROVAL_FAULTS.values(), ids=APPROVAL_FAULTS)
def test_nothing_runs_without_the_users_approval(world, kw, why):
    for k, x in kw.items():
        setattr(world, k, x)
    refuses(world, why, "begin")
    refuses(world, why, "decide", "--phase", "prelook")
    refuses(world, why, "take-look")
    assert not g.lock_file(world.tr).exists() and world.rec("scoring") is None


@pytest.mark.parametrize("tracks", [[3], [2]])
def test_a_yes_for_one_track_is_no_yes_for_the_other(world, tracks):
    world.lines = [yes(tracks=tracks)]
    if world.no in tracks:
        assert world.prelook() == 0 and world.cmd("take-look") == 0
        return
    refuses(world, f"does not cover Track {world.no}", "begin")
    refuses(world, f"does not cover Track {world.no}", "take-look")
    assert not g.lock_file(world.tr).exists()


def test_the_steps_that_never_touch_dev_may_run_before_the_approval_and_only_they(world):
    world.status, world.lines = "**Status: PROPOSED, waiting for the user.**", []
    world.commit(RULES_COMMIT=g.TO_FILL)
    refuses(world, "RULES_COMMIT is TO_FILL", "begin")
    for a in (("begin-reference",), ("check-pins", "--for", "reference")):
        assert world.cmd(*a) == 2
    world.score(early=True)
    for a in (("check-pins", "--for", "score"), ("check-pins", "--for", "reference"), ("report",), ("plan",), ("runs", "--of", "reference"), ("runs", "--of", world.run)):
        assert world.cmd(*a, early=True) == 0, a
    for a in (("report",), ("decide", "--phase", "prelook"), ("verify",), ("take-look",), ("decide", "--phase", "final")):
        assert world.cmd(*a) == 2
    for a in (("decide", "--phase", "prelook"), ("verify",), ("take-look",), ("decide", "--phase", "final"), ("check-pins", "--for", "decide"), ("status",)):
        with pytest.raises(SystemExit) as e:                                  # the option does not exist for these
            world.cmd(*a, early=True)
        assert e.value.code == 2
    assert [x.name for x in world.dir().glob("*.json") if not x.name.startswith(("refused", "own_"))] == ["scoring.json"] and not g.lock_file(world.tr).exists()
    # the user says yes: the predictions made before count, and the record says when they were made
    world.status, world.lines = APPROVED.replace("09:00", "09:00:41"), [yes()]          # seconds are fine
    world.commit(RULES_COMMIT=APPROVAL)
    assert world.cmd("decide", "--phase", "prelook") == 0, world.refused()
    assert world.rec("prelook")["scoring"]["before_the_approval"] is True and "before the user's approval" in (world.dir() / "prelook.txt").read_text()


def test_rules_that_the_user_changed_with_his_yes_need_a_new_pin_and_keep_the_predictions(world):
    world.commit(RULES_COMMIT=g.TO_FILL)
    world.score(early=True)
    world.changed = lambda t: t.replace("at least + 20 points", "at least + 21 points")
    world.commit(RULES_COMMIT=APPROVAL)
    refuses(world, "not the text this gate was written for", "decide", "--phase", "prelook")
    text = v.sha256_text(g.rule_text(g.MAIN_REF))
    world.commit(RULES_TEXT_SHA256=text)
    refuses(world, "the check was of something else", "decide", "--phase", "prelook")
    world.commit(INDEPENDENT_CHECK=world.checked())
    assert world.cmd("decide", "--phase", "prelook") == 0, world.refused()


def test_the_approval_commit_must_be_on_registry_v1(world):
    world.commit(RULES_COMMIT="d" * 40)
    assert world.cmd("begin") == 2 and world.rec("scoring") is None


def test_the_template_has_the_accepted_form(capsys):
    assert g.main(["approval-line"]) == 0
    status, line = capsys.readouterr().out.splitlines()
    d = json.loads(line.removeprefix("- L24-GATE: "))
    assert set(d) == set(YES) and d["approved"] == YES["approved"]
    assert not g.STATUS_RX.fullmatch(status) and g.STATUS_RX.fullmatch(status.replace("<YYYY-MM-DD HH:MM>", "2026-12-25 09:38")) and g.STATUS_RX.fullmatch(APPROVED)


def test_the_real_approval_is_read_once_it_is_committed():
    """The rules file on registry-v1: either it still says PROPOSED and refuses, or it has the approved form and the line of the user's yes."""
    text = g.doc_at(g.MAIN_REF)
    if "**Status: PROPOSED" in text:
        with pytest.raises(g.Refused, match="not approved"):
            g.approval_line(g.MAIN_REF)
    else:
        d = g.approval_line(g.MAIN_REF)
        assert set(d["approved"]) == set(g.ITEMS) and set(d["tracks"]) == {3, 2} and d["words"].strip()


# --- pins, files, hashes ------------------------------------------------------------------------------------------------------------------------------------------------
def test_wrong_pinned_files_refuse_at_every_step(world):
    r = world.tr.ref.upper()
    for key in ("ITEMS_COVCHECK_V1_P1", "ITEMS_MSV_ID_P2", "REFERENCE_FREEZE", f"{r}_PACKAGE_CONFIG", f"T{world.no}_CANDIDATE"):
        f = g.pin_file(world.pins, key)
        old, at = f.read_bytes(), f.stat().st_mtime
        os.chmod(f, 0o600)
        f.write_bytes(old + b" ")
        for a in (("begin",), ("decide", "--phase", "prelook"), ("take-look",)):
            assert world.cmd(*a) == 2 and world.rec("scoring") is None
        why = [json.loads(x.read_text())["refused"] for x in (world.w / "eval_l24/gate" / f"T{world.no}").rglob("refused_*")]
        assert all(f"PINS: {key}" in x for x in why), why
        for x in (world.w / "eval_l24/gate" / f"T{world.no}").rglob("refused_*"):
            x.unlink()
        f.write_bytes(old), os.utime(f, (at, at))
    assert world.cmd("begin") == 0


BAD_PINS = [("GATE_SHA256", "0" * 64, "l24_gate.py is not the pinned file"), ("SCORE_JOB_SHA256", "0" * 64, "score_l24.sh is not the pinned file"), ("X3_GATE_SHA256", "0" * 64, "must be"),
            ("LOOK_BY", "2026-12-27T20:00:00+01:00", "must be"), ("RULES_TEXT_SHA256", "1" * 64, "are not the text this gate was written for"), ("RULES_COMMIT", "abc", "not a full commit"),
            ("ITEMS_M1_P1", "x", "not '<sha256>  <absolute path>'"), ("ITEMS_M1_P1", "TO_FILL", "TO_FILL but needed"), ("ITEMS_M1_P1", f"{'0' * 64}  /other", "path must be"), ("NEW_KEY", "1", "unknown key")]


@pytest.mark.parametrize("key,val,why", BAD_PINS, ids=[f"{k}={x[:12]}" for k, x, _ in BAD_PINS])
def test_bad_pins_refuse(world, key, val, why):
    world.commit(**{key: val})
    refuses(world, why, "begin")


def test_pins_count_only_as_committed_and_the_other_track_needs_none(world):
    other = f"T{5 - world.no}_CANDIDATE"
    assert world.pins[other] == "TO_FILL" and world.cmd("check-pins", "--for", "decide") == 0
    (world.w / "PINS.txt").write_text((world.w / "PINS.txt").read_text() + "# x\n")
    refuses(world, "pins count only as committed", "begin")
    del world.pins["ITEMS_M1_P1"]
    world.commit()
    refuses(world, "key ITEMS_M1_P1 missing", "begin")


def test_the_independent_check_must_name_gate_job_and_rules(world):
    text = world.pins["INDEPENDENT_CHECK"]
    for k in ("GATE_SHA256", "SCORE_JOB_SHA256", "RULES_TEXT_SHA256"):
        for other in ("0" * 64, "x"):
            world.commit(INDEPENDENT_CHECK=text.replace(world.pins[k], other))
            refuses(world, "the check was of something else", "decide", "--phase", "prelook")
    for other in (text + " and more", text.replace("GATE_SHA256=", ""), " ".join(reversed(text.split(" "))), text.replace(" SCORE_JOB_SHA256", "  SCORE_JOB_SHA256")):
        world.commit(INDEPENDENT_CHECK=other)
        refuses(world, "the check was of something else", "decide", "--phase", "prelook")
    world.commit(INDEPENDENT_CHECK="TO_FILL")
    world.score()                                                            # not needed for our own sets
    refuses(world, "INDEPENDENT_CHECK is TO_FILL", "decide", "--phase", "prelook")
    for word in ("FAIL", "FAILED", "checked", "PASSED in part", "passed", "PASS, then FAIL", "not PASS", "Not yet PASS", "no PASS", "not a PASS", "BYPASS", "PASS: false", "PASS=False", "does not fully PASS",
                 "cannot PASS as it is", "PASS pending", "PASS? no", "never PASS", "NOT A PASS", "PASS with 3 open problems"):          # the result must be the word PASS alone
        world.commit(INDEPENDENT_CHECK=text.replace("PASS", word))
        refuses(world, "INDEPENDENT_CHECK is not 'PASS; <who and when>", "decide", "--phase", "prelook")
    for who in ("somebody, incomplete", "somebody, once point 1 is corrected, 2026-12-26 07:55", "preliminary, tests still running", "somebody", "2026-12-26 07:55", "somebody; PASS", "somebody, but not finished", "somebody, 2 problems left", "somebody (failed once)", "pending", "it passes without the tests", "result withheld", "somebody; 07:55", ""):
        world.commit(INDEPENDENT_CHECK=world.checked(who))
        refuses(world, "INDEPENDENT_CHECK is not 'PASS; <who and when>", "decide", "--phase", "prelook")
    world.commit(INDEPENDENT_CHECK=text)
    assert world.cmd("decide", "--phase", "prelook") == 0, world.refused()


def spoil(f, data=b" "):
    f = Path(f)
    at = f.stat().st_mtime
    f.write_bytes(f.read_bytes() + data)
    os.utime(f, (at, at))


BEGIN_FAULTS = {
    "weights": (lambda w: spoil(w.pkg / W0), "wrong package"), "tokenizer": (lambda w: spoil(w.pkg / "tokenizer.json"), "tokenizer.json"), "a file more": (lambda w: put(w.pkg / "x.json", "{}"), "x.json"),
    "a file gone": (lambda w: (w.pkg / "tokenizer_config.json").unlink(), "tokenizer_config.json"), "export": (lambda w: spoil(w.exp / W0), "wrong export"),
    "start model": (lambda w: spoil(w.start / W0), "wrong start model"), "data": (lambda w: spoil(w.data), "wrong data file"), "data gone": (lambda w: w.data.unlink(), "is missing or not the one that it was trained on"),
    "log": (lambda w: spoil(w.log, b"\n2026-12-25T19:00:00+01:00 more\n"), "the training log")}


@pytest.mark.parametrize("fn,why", BEGIN_FAULTS.values(), ids=BEGIN_FAULTS)
def test_a_file_that_is_not_the_candidate_files_refuses_the_scoring(world, fn, why):
    fn(world)
    refuses(world, why, "begin")


@pytest.mark.parametrize("name", [W0, "config.json", "chat_template.jinja"])
def test_a_package_that_changes_later_refuses_at_every_step(world, name):
    f = world.pkg / name
    old, at = f.read_bytes(), f.stat().st_mtime

    def restore():
        f.write_bytes(old), os.utime(f, (at, at))
    world.score()
    spoil(f)
    refuses(world, "wrong package", "decide", "--phase", "prelook")
    restore()
    assert world.cmd("decide", "--phase", "prelook") == 0
    spoil(f)
    refuses(world, "wrong package", "take-look")
    restore()
    world.look()
    spoil(f)
    refuses(world, "wrong package", "decide", "--phase", "final")
    restore()
    assert world.final() == 0


def test_the_texts_for_readers_may_change_and_the_record_names_them(world):
    world.score()
    spoil(world.pkg / "README.md"), put(world.pkg / "MMBU_EVAL.md", "new")
    assert world.cmd("decide", "--phase", "prelook") == 0, world.refused()
    assert sorted(world.rec("prelook")["package"]["texts_changed_since"]) == ["MMBU_EVAL.md", "README.md"]


def test_a_changed_judge_pair_refuses(world):
    world.score()
    spoil(world.pair[1], b'{"id": "2", "verdict": 1}\n')
    refuses(world, "a judge pair that was listed when the reference's runs began has changed", "decide", "--phase", "prelook")


# --- the candidate file ----------------------------------------------------------------------------------------------------------------------------------------------------
CAND_FAULTS = {"track": (dict(track=1), "track 1"), "run": (dict(run="x5"), "run 'x5' is not"), "no reason": (dict(choice=""), "choice is empty"), "kind": (dict(kind="soup"), "kind 'soup'"),
               "no start": (dict(start=[]), "start needs"), "no data": (dict(data=[]), "data needs"), "no log": (dict(training=[]), "training needs"), "layers": (dict(layers=0), "layers is not a count"),
               "P": (dict(P={"active": 1}), "P needs"), "a key more": (dict(x=1), "its keys are not"), "folder": (dict(package={"dir": "pkg", "files": {}}), "package needs dir and files")}


@pytest.mark.parametrize("kw,why", CAND_FAULTS.values(), ids=CAND_FAULTS)
def test_a_candidate_file_of_another_form_refuses(world, kw, why):
    world.edit_candidate(**kw)
    assert world.cmd("begin") == 2
    f = max((world.w / "eval_l24/gate" / f"T{world.no}").rglob("refused_*"), key=lambda x: x.stat().st_mtime_ns)
    assert why in json.loads(f.read_text())["refused"]


@pytest.mark.parametrize("kw", [dict(layers=36), dict(vocab_rows=67_066), dict(P={"active": 2_640_758_127, "total": 11_197_138_288})])
def test_counts_that_are_not_the_packages_refuse(world3, kw):
    world3.edit_candidate(**kw)
    refuses(world3, "the candidate file says", "begin")


def test_the_words_about_a_candidate_may_change_until_the_authorization_and_nothing_else(world):
    world.score()
    world.edit_candidate(choice="a tie with another one; this is the smaller change")
    assert world.cmd("decide", "--phase", "prelook") == 0 and "the smaller change" in (world.dir() / "prelook.txt").read_text()
    world.edit_candidate(choice="another reason")
    refuses(world, "the candidate file changed", "take-look")


def test_another_candidate_needs_another_name(world):
    world.score()
    world.edit_candidate(data=[{"file": str(world.data), "sha256": sha(world.data), "rows": 2}])
    refuses(world, "changed since the scoring began: the candidate file", "decide", "--phase", "prelook")
    refuses(world, "give the new candidate a new run name", "begin")


@pytest.mark.parametrize("log,said,ok", [
    ("2026-12-25T18:46:23+01:00 swift exit 0\n", "2026-12-25T18:46:23+01:00 swift exit 0", True), ("2026-12-25T18:46:23+01:00 swift exit 0\n2026-12-26T12:30:00+01:00 swift exit 0\n", "2026-12-25T18:46:23+01:00 swift exit 0", False),
    ("2026-12-25T18:46:23+01:00 swift exit 0\n2026-12-25T19:46:23+01:00 swift exit 1\n", "2026-12-25T18:46:23+01:00 swift exit 0", False),
    ("2026-12-25T18:40:00+01:00 step 5\n2026-12-25T18:46:23+01:00 swift exit 0\n", "2026-12-25T18:40:00+01:00 step 5", False), ("2026-12-25T18:40:00+01:00 step 5\n", "2026-12-25T18:40:00+01:00 step 5", False)])
def test_the_end_of_a_training_is_what_its_log_says_last(world, log, said, ok):
    put(world.log, log)
    world.edit_candidate(training=[{"log": str(world.log), "sha256": sha(world.log), "ended": said}])
    assert world.cmd("begin") == (0 if ok else 2)
    assert ok or any(x in world.refused() for x in ("is not the line of the training log", "holds no line"))


def test_a_candidate_file_lies_where_the_job_reads_it(world, capsys):
    out = world.w.parent / f"{world.w.name}_elsewhere.json"
    assert world.make(out) == 2 and "the scoring job reads a candidate file only from there" in capsys.readouterr().err and not out.exists()


def test_make_candidate_writes_what_the_gate_counts_and_never_overwrites(world, capsys):
    c = json.loads(world.cand.read_text())
    assert c["layers"] == SHAPE[world.no][1] and c["P"] == ({"active": 2_640_758_128, "total": 11_197_138_288} if world.no == 3 else {"active": 9_409_813_744, "total": 9_409_813_744})
    assert c["data"] == [{"file": str(world.data), "sha256": sha(world.data), "rows": 3}] and c["training"][0]["ended"] == "2026-12-25T18:46:23+01:00 swift exit 0"
    assert c["package"]["files"][W0] == sha(world.pkg / W0) and oct(world.cand.stat().st_mode)[-3:] == "400"
    capsys.readouterr()
    assert world.make(world.cand) == 2 and "written once" in capsys.readouterr().err
    assert world.make(world.w / "b.json", run="wrong") == 2 and not (world.w / "b.json").exists()
    put(world.w / "bad/log", "2026-12-25T18:46:23+01:00 swift exit 1\n")
    assert world.make(world.w / "b.json", log=world.w / "bad/log") == 2 and "holds no line" in capsys.readouterr().err


@pytest.mark.parametrize("at,ok", [("2026-12-26T12:00:00", True), ("2026-12-26T12:00:01", False)])
def test_a_training_or_blend_after_the_cutoff_is_no_candidate(world, at, ok, capsys):
    late = world.training("late", world.start, ended=f"{at}+01:00")
    assert world.make(world.w / "b.json", export=late, log=world.w / "late/log") == (0 if ok else 2)
    os.utime(world.exp / W0, (T(at).timestamp(),) * 2)                        # one training: its own average may be written later
    assert world.make(world.w / "c.json") == 0
    capsys.readouterr()
    d = world.mix("m", world.start, world.exp, 1.25, at=at)
    assert world.make_mix(world.w / "d.json", d, {world.start: -0.25, world.exp: 1.25}) == (0 if ok else 2)
    assert ok or "it cannot be a candidate" in capsys.readouterr().err


@pytest.mark.parametrize("weights,ok", [(("-0.25", "1.25"), True), (("0.15", "0.85"), True), (("-0.26", "1.26"), False), (("0.15", "0.86"), False), (("0.5", "0.4"), False), (("1",), False),
                                        (("0.5", "0.25", "0.25"), False), (("1.2", "-0.1", "-0.1"), False), ((None, "1"), False)])
def test_a_blend_names_its_two_models_and_their_weights(world, weights, ok, capsys, monkeypatch):
    d, start = world.mix("m", world.start, world.exp, weights[-1]), [f"m{i}{':' + w if w else ''}={x}" for i, (w, x) in enumerate(zip(weights, (world.start, world.exp, world.exp)))]
    with monkeypatch.context() as m:
        m.setattr(g, "origin_check", lambda t, c: {"steps": [], "data_and_logs_checked": True})                     # the form alone is enough to refuse
        assert world.make(world.w / "form.json", kind="blend", start=start, export=d) == (0 if ok else 2)
    assert world.make(world.w / "b.json", kind="blend", start=start, export=d) == (0 if ok else 2)
    if ok:
        c = json.loads((world.w / "b.json").read_text())
        assert [x["weight"] for x in c["start"]] == [float(w) for w in weights]
        world.edit_candidate(**{k: c[k] for k in ("kind", "start", "training", "export")})
        assert world.prelook() == 0, world.refused()
        text = (world.dir() / "prelook.txt").read_text()
        assert f"m0 x {float(weights[0]):g}, m1 x {float(weights[1]):g}" in text and f"m = {float(weights[0]):g} x {world.tr.ref} + {float(weights[1]):g} x new" in text
    for bad in ([f"a={world.start}", f"b={world.start}"], [f"a:1={world.start}"], ["a"], [f"a={world.start.name}"]):       # one training has one start, without a weight
        assert world.make(world.w / "e.json", kind="training", start=bad) == 2


# --- where the weights come from -----------------------------------------------------------------------------------------------------------------------------------------------
def steps_of(f):
    return [s["name"] for s in g.origin_check(g.TRACKS[f["track"]], f)["steps"]]


def test_what_a_candidate_may_be(world, capsys):
    """One training; a second one that starts from the first one's average; steps, averages and mixes of two models of ours; a mix with the original model."""
    w, both = world, [world.log, world.w / "second/log"]
    more = put(w.w / "data/more.jsonl", "{}\n")
    second = w.training("second", w.exp, more)
    assert steps_of(json.loads(w.cand.read_text())) == [w.tr.ref, "new"]
    assert w.make(w.w / "a.json", start=f"new={w.exp}", export=second, data=[w.data, more], log=both) == 0           # with every training behind it
    assert w.make(w.w / "b.json", start=f"new={w.exp}", export=second, data=more, log=both[1]) == 0                      # or with its own data and log
    assert w.make(w.w / "x.json", start=f"new={w.exp}", export=second, data=[w.data, more], log=both[1]) == 2
    assert w.make(w.w / "x.json", start=f"new={w.exp}", export=second, data=w.data, log=both[0]) == 2
    c = json.loads((w.w / "a.json").read_text())
    assert steps_of(c) == [w.tr.ref, "new", "second"] and len(c["training"]) == 2
    for name, base, other, x, data, logs, ok in (("step", w.start, w.exp, 1.25, w.data, both[:1], 1), ("half", w.exp, second, 0.5, [w.data, more], both, 1), ("on", w.exp, second, 1.25, [w.data, more], both, 1),
                                                 ("far", w.start, second, 1.25, [w.data, more], both, 1), ("toofar", w.start, second, 1.26, [w.data, more], both, 0), ("only", w.exp, second, 0.5, more, both[1:], 0)):
        d = w.mix(name, base, other, x)
        assert w.make_mix(w.w / f"{name}.json", d, {base: float(1 - F(str(x))), other: x}, logs, data=data) == (0 if ok else 2), name
    base = w.w / "original"
    w.mp.setitem(g.TRACKS, w.no, dataclasses.replace(g.TRACKS[w.no], original=(base,)))
    model(w.no, base, 248_320, SHAPE[w.no][1], T("2026-12-01T00:00"), texts=False)
    back = w.mix("back", base, w.exp, 0.85)
    if w.no == 3:                                                            # mixs.py writes another line
        put(back / "MIX.txt", f"back = 0.85 * ({w.exp}) + 0.15 * Qwen3.6-35B-A3B (same experts) on the trained tensors\n", T("2026-12-25T19:00"))
    assert w.make_mix(w.w / "back.json", back, {base: 0.15, w.exp: 0.85}) == 0
    capsys.readouterr()
    assert w.make_mix(w.w / "x.json", back, {base: 0.2, w.exp: 0.8}) == 2 and "another start, other weights or another kind" in capsys.readouterr().err
    old = w.mix("old", base, w.start, 0.85)                                  # no training of this round: nothing to compare the data with, and the record says so
    if w.no == 3:
        put(old / "MIX.txt", f"old = 0.85 * ({w.start}) + 0.15 * Qwen3.6-35B-A3B (same experts) on the trained tensors\n", T("2026-12-25T19:00"))
    assert w.make_mix(w.w / "x.json", old, {base: 0.15, w.start: 0.85}) == 2 and "no training of this round is behind the model" in capsys.readouterr().err
    assert w.make_mix(w.w / "old.json", old, {base: 0.15, w.start: 0.85}, logs=[]) == 0 and "its data files are only what the candidate file says" in capsys.readouterr().out
    raw = w.training("raw", base)
    assert w.make(w.w / "x.json", start=f"o={base}", export=raw, log=w.w / "raw/log") == 2 and "starts from the original model" in capsys.readouterr().err


def test_a_mix_of_mixes_is_worked_out_to_the_trained_models(world, capsys):
    w = world
    step = w.mix("step", w.start, w.exp, 1.25)                               # -0.25 and 1.25
    for name, base, other, x, made in (("again", w.start, step, 0.8, {"start": 0.0, "new": 1.0}), ("more", w.start, step, 1.1, {"start": -0.375, "new": 1.375}), ("back", w.exp, step, -0.25, {"start": 0.0625, "new": 0.9375})):
        d, ok = w.mix(name, base, other, x), max(made.values()) <= 1.25
        assert w.make_mix(w.w / f"{name}.json", d, {base: float(1 - F(str(x))), other: x}) == (0 if ok else 2), name
        err = capsys.readouterr().err
        assert ok or (f"worked out, {name} is {made['start']:g} x {w.tr.ref} + {made['new']:g} x new, which is none of the mixes of reading 11" in err)
    second = w.training("second", step, put(w.w / "data/more.jsonl", "{}\n"))        # a training may start from a mix; a step of 125% from its start counts as it stands
    put(second / "MIX.txt", (step / "MIX.txt").read_text(), T("2026-12-25T19:00"))            # avg97.py copies the start's small files: the average's own record counts
    d = w.mix("last", step, second, 1.25)
    assert w.make_mix(w.w / "last.json", d, {step: -0.25, second: 1.25}, [w.log, w.w / "second/log"], data=[w.data, w.w / "data/more.jsonl"]) == 0, capsys.readouterr().err


def test_plain_averages_of_sister_trainings(world, capsys):
    """L-2, 05:35 and 05:55: x5c (f9c) starts where x5 (f9) started and is trained on the data of x6 (f10). Averages of two of the three, and of all three in two steps."""
    w, more = world, put(world.w / "data/more.jsonl", "{}\n")
    x6, x5c = w.training("x6", w.exp, more), w.training("x5c", w.start, more)
    log = {"new": w.log, "x6": w.w / "x6/log", "x5c": w.w / "x5c/log"}
    data = [w.data, more]
    assert w.make(w.w / "alone.json", start=f"old={w.start}", export=x5c, data=more, log=log["x5c"]) == 0
    two, other = w.mix("two", x5c, w.exp, 0.5), w.mix("other", x5c, x6, 0.5)
    assert w.make_mix(w.w / "two.json", two, {x5c: 0.5, w.exp: 0.5}, [log["new"], log["x5c"]], data=data) == 0, capsys.readouterr().err
    assert "two = 0.5 x x5c + 0.5 x new" in capsys.readouterr().out
    assert w.make_mix(w.w / "x.json", other, {x5c: 0.5, x6: 0.5}, [log["x6"], log["x5c"]], data=data) == 2 and str(log["new"]) in capsys.readouterr().err            # x6 started from x5
    assert w.make_mix(w.w / "other.json", other, {x5c: 0.5, x6: 0.5}, [*log.values()], data=data) == 0, capsys.readouterr().err
    three = w.mix("three", two, x6, 0.3333333333333333)
    assert w.make_mix(w.w / "three.json", three, {two: 0.6666666666666667, x6: 0.3333333333333333}, [*log.values()], data=data) == 0, capsys.readouterr().err
    made = g.origin_check(w.tr, json.loads((w.w / "three.json").read_text()))["weights"]
    assert set(made) == {str(x.resolve()) for x in (w.exp, x6, x5c)} and sum(made.values()) == 1 and all(abs(x - F(1, 3)) < F(1, 10 ** 15) for x in made.values())
    capsys.readouterr()
    assert w.make_mix(w.w / "x.json", three, {two: 0.5, x6: 0.5}, [*log.values()], data=data) == 2 and "other weights" in capsys.readouterr().err
    put(two / "MIX.txt", (three / "MIX.txt").read_text(), T("2026-12-25T19:00"))              # mixg.py with the mix as its first model writes over the mix's own record
    assert w.make_mix(w.w / "x.json", three, {two: 0.6666666666666667, x6: 0.3333333333333333}, [*log.values()], data=data) == 2 and f"no record says how {two} was made" in capsys.readouterr().err


WRONG = {"another start": (lambda w: dict(start=f"a={w.w / 'ckpt/other/export'}"), "another start"), "a mix instead of a training": (lambda w: dict(kind="blend", start=[f"a:-0.25={w.start}", f"b:1.25={w.exp}"]), "another kind"),
         "other data": (lambda w: dict(data=put(w.w / "data/other.jsonl", "{}\n")), "other data files or logs"), "the log of another training": (lambda w: dict(log=w.w / "other/log"), "other data files or logs"),
         "one log more": (lambda w: dict(log=[w.log, w.w / "other/log"]), "other data files or logs"), "one data file more": (lambda w: dict(data=[w.data, put(w.w / "data/other.jsonl", "{}\n")]), "other data files or logs")}


@pytest.mark.parametrize("fn,why", WRONG.values(), ids=WRONG)
def test_a_statement_that_the_records_do_not_bear_out_refuses(world, fn, why, capsys):
    world.training("other", world.start)
    model(world.no, world.w / "ckpt/other/export", 248_320, SHAPE[world.no][1], T("2026-12-23T18:00"), texts=False)
    kw = fn(world)
    assert world.make(world.w / "b.json", **kw) == 2 and why in capsys.readouterr().err and not (world.w / "b.json").exists()
    # the same statement written by hand, for the scoring
    c = json.loads(world.cand.read_text())
    if "kind" in kw:
        c.update(kind="blend", start=[{**c["start"][0], "weight": -0.25}, {"name": "b", "dir": str(world.exp), "digest": g.digest_of(g.file_hashes(world.exp)), "weight": 1.25}])
    elif "start" in kw:
        c["start"] = [{"name": "a", "dir": str(world.w / "ckpt/other/export"), "digest": g.digest_of(g.file_hashes(world.w / "ckpt/other/export"))}]
    if "data" in kw:
        c["data"] = [{"file": str(f), "sha256": sha(f), "rows": 1} for f in (kw["data"] if isinstance(kw["data"], list) else [kw["data"]])]
    if "log" in kw:
        c["training"] = [{"log": str(f), "sha256": sha(f), "ended": g.last_line(Path(f))} for f in (kw["log"] if isinstance(kw["log"], list) else [kw["log"]])]
    world.edit_candidate(**c)
    refuses(world, why, "begin")


def edit(f, old, new):
    text = Path(f).read_text()
    assert old in text, (f, old)
    return put(f, text.replace(old, new), T("2026-12-25T19:00"))


RECORD_FAULTS = {
    "no average report": (lambda w: (w.exp / "average_report.json").unlink(), "no record says how"), "not json": (lambda w: put(w.exp / "average_report.json", "x"), "cannot be read"),
    "no settings": (lambda w: (w.w / "new/ckpt/v0/args.json").unlink(), "args.json is missing"), "no plan": (lambda w: (w.w / "new/env.first").unlink(), "env.first is missing"),
    "a start in the report only": (lambda w: edit(w.exp / "average_report.json", str(w.start), "/other"), "more than one start model"), "a start in the settings only": (lambda w: edit(w.w / "new/ckpt/v0/args.json", str(w.start), "/other"), "more than one start model"),
    "other data in the settings": (lambda w: edit(w.w / "new/ckpt/v0/args.json", str(w.data), "/other"), "more than one data file"),
    "a second try with other data": (lambda w: put(w.w / "new/ckpt/v1/args.json", {"model": str(w.start), "dataset": ["/other"], "max_steps": 8}), "more than one data file"),
    "a second try with other steps": (lambda w: put(w.w / "new/ckpt/v1/args.json", {"model": str(w.start), "dataset": [str(w.data)], "max_steps": 16}), "or number of steps"),
    "a checkpoint of another training": (lambda w: put(w.w / "new/ckpt/v1/args.json", {"model": str(w.start), "dataset": [str(w.data)], "max_steps": 8, "resume_from_checkpoint": "/other/checkpoint-4"}), "a checkpoint of another training"),
    "four snapshots": (lambda w: edit(w.exp / "average_report.json", f', "{w.w}/new/snap/checkpoint-8"', ""), "five snapshots"), "an early snapshot": (lambda w: edit(w.exp / "average_report.json", "checkpoint-4", "checkpoint-3"), "five snapshots"),
    "snapshots of another training": (lambda w: edit(w.exp / "average_report.json", f"{w.w}/new/snap", f"{w.w}/other/snap"), "five snapshots"),
    "data that changed since": (lambda w: edit(w.w / "new/env.first", sha(w.data), "0" * 64), "not the one that it was trained on"), "a failed end": (lambda w: put(w.log, "2026-12-25T18:46:23+01:00 swift exit 1\n"), "the training did not end"),
    "no log": (lambda w: w.log.unlink(), "missing")}


@pytest.mark.parametrize("fn,why", RECORD_FAULTS.values(), ids=RECORD_FAULTS)
def test_records_that_do_not_fit_each_other_refuse(world, fn, why, capsys):
    fn(world)
    assert world.make(world.w / "b.json") == 2 and why in capsys.readouterr().err


def test_a_second_try_of_the_same_training_is_one_training(world):
    put(world.w / "new/ckpt/v1/args.json", {"model": str(world.start), "dataset": [str(world.data)], "max_steps": 8, "resume_from_checkpoint": str(world.w / "new/ckpt/v0/checkpoint-4")})
    put(world.log, "2026-12-25T10:00:00+01:00 swift exit 1\n2026-12-25T18:46:23+01:00 swift exit 0\n")
    assert world.make(world.w / "b.json") == 0


@pytest.mark.parametrize("line,why", [("other = {a} + 1.25 * ({b} - {a})", "MIX.txt says"), ("m = {a} + 1.25 * ({b} - {b})", "MIX.txt says"), ("m = {a} + 1.25 * ({a} - {a})", "MIX.txt says"),
                                      ("m = {b} + 1.25 * ({a} - {b})", "another start, other weights"), ("m = {a} + 1.15 * ({b} - {a})", "another start, other weights"), ("m = {a} + 1.25 * ({b} - {a}) and more", "MIX.txt says"),
                                      ("m = {a} + 1.25 * ({m} - {a})", "lead back to itself"), ("m = 1.25 * ({b}) + -0.25 * another model", "MIX.txt says")])
def test_only_the_mix_that_its_record_describes_is_accepted(world, line, why, capsys):
    d = world.mix("m", world.start, world.exp, 1.25)
    parts = {world.start: -0.25, world.exp: 1.25}
    assert world.make_mix(world.w / "a.json", d, parts) == 0
    put(d / "MIX.txt", line.format(a=world.start, b=world.exp, m=d) + "\n", T("2026-12-25T19:00"))
    assert world.make_mix(world.w / "b.json", d, parts) == 2 and why in capsys.readouterr().err
    (d / "MIX.txt").unlink()
    assert world.make_mix(world.w / "b.json", d, parts) == 2 and "no MIX.txt" in capsys.readouterr().err


def test_a_training_may_start_from_a_model_with_fewer_layers(world3, capsys):
    w = world3
    cut = w.w / "models/cut36"
    model(3, cut, 248_320, 36, T("2026-12-25T12:00"), texts=False)
    put(cut / "CUT.txt", f"{w.start} without text layers [8, 9, 10, 11]: 36 layers left\nmore\n")
    short = w.training("short", cut)
    assert w.make(w.w / "a.json", start=f"cut36={cut}", export=short, log=w.w / "short/log") == 0
    assert "cut36 = 1 x X3 with fewer text layers; short = cut36 trained for 8 steps" in capsys.readouterr().out
    assert w.make(w.w / "b.json", start=f"X3={w.start}", export=cut, log=None) == 2 and "another kind" in capsys.readouterr().err        # it was never trained


L24 = Path("/home/prachh/work/mmbu/scratch/lift24")
X3_EXPORT, RC5_EXPORT = (Path("/home/prachh/work/mmbu/ckpt") / x / "export" for x in ("sft_t3_q36moe72_v96a_k4_x3", "sft_t2_9b_v94_mlp"))
DATA_SHA = {"v97b": "f8989c085565d4a0cd748a4a46f82390f336c719e05b3b201f1d4a13165465bf", "v98c": "0224f913d3fc9046a8da6cb6237a911cf5466bc9cd3f75bdd02b370490c96886"}
BASE3, BASE2 = g.TRACKS[3].original[0], g.TRACKS[2].original[1]


def real(name):
    return RC5_EXPORT if name == "rc5" else X3_EXPORT if name == "X3" else {"base3": BASE3, "base2": BASE2}.get(name) or (L24 / "run97" / name / "export" if "_p16" in name else L24 / "models" / name)


def statement(model, start, data, logs, kind=None):
    """The part of a candidate file about the origin of a real model."""
    return {"kind": kind or ("training" if None in start.values() else "blend"), "export": {"dir": str(real(model))}, "start": [{"name": n, "dir": str(real(n)), **({} if w is None else {"weight": w})} for n, w in start.items()],
            "data": [{"file": f"/home/prachh/work/mmbu/sft/{d}/full.jsonl", "sha256": DATA_SHA[d], "rows": 1} for d in data], "training": [{"log": str(L24 / "run97" / r / "log")} for r in logs]}


A, B, C5, C9, D5, D9 = ["x5_moe_p16"], ["x5_moe_p16", "x6_moe_p16"], "x5c_moe_p16", "f9c_9b_p16", "x5d_moe_p16", "f9d_9b_p16"
TWO3, THIRD = 0.6666666666666667, 0.3333333333333333
REAL = [(3, "x5_moe_p16", {"X3": None}, ["v97b"], A), (3, "x5e125", {"X3": -0.25, "x5_moe_p16": 1.25}, ["v97b"], A), (3, "x5s90", {"base3": 0.1, "x5_moe_p16": 0.9}, ["v97b"], A),
        (3, "x6_moe_p16", {"x5_moe_p16": None}, ["v97b", "v98c"], B), (3, "x6_moe_p16", {"x5_moe_p16": None}, ["v98c"], B[1:]), (3, "x6e125", {"x5_moe_p16": -0.25, "x6_moe_p16": 1.25}, ["v97b", "v98c"], B),
        (3, "x5x6h", {"x5_moe_p16": 0.5, "x6_moe_p16": 0.5}, ["v97b", "v98c"], B), (3, C5, {"X3": None}, ["v98c"], [C5]),
        (3, "x5x5c", {"x5_moe_p16": 0.5, C5: 0.5}, ["v97b", "v98c"], [*A, C5]), (3, "x6x5c", {"x6_moe_p16": 0.5, C5: 0.5}, ["v97b", "v98c"], [*B, C5]),
        (2, "f9_9b_p16", {"rc5": None}, ["v97b"], ["f9_9b_p16"]), (2, "f9e125", {"rc5": -0.25, "f9_9b_p16": 1.25}, ["v97b"], ["f9_9b_p16"]), (2, "f9s85", {"base2": 0.15, "f9_9b_p16": 0.85}, ["v97b"], ["f9_9b_p16"]),
        (2, "f10_9b_p16", {"f9_9b_p16": None}, ["v97b", "v98c"], ["f9_9b_p16", "f10_9b_p16"]), (2, "f10_9b_p16", {"f9_9b_p16": None}, ["v98c"], ["f10_9b_p16"]),
        (2, C9, {"rc5": None}, ["v98c"], [C9]), (2, "f9f9c", {"f9_9b_p16": 0.5, C9: 0.5}, ["v97b", "v98c"], ["f9_9b_p16", C9]),
        (2, "f10f9c", {"f10_9b_p16": 0.5, C9: 0.5}, ["v97b", "v98c"], ["f9_9b_p16", "f10_9b_p16", C9]),
        (3, "x5x6x5c", {"x5x5c": TWO3, "x6_moe_p16": THIRD}, ["v97b", "v98c"], [*B, C5]), (3, D5, {"X3": None}, ["v98c"], [D5]), (3, "x5cd", {"x5x5c": TWO3, D5: THIRD}, ["v97b", "v98c"], [*A, C5, D5]),
        (2, D9, {"rc5": None}, ["v98c"], [D9]), (2, "f9cd", {"f9f9c": TWO3, D9: THIRD}, ["v97b", "v98c"], ["f9_9b_p16", C9, D9])]


@pytest.mark.parametrize("no,model,start,data,logs", REAL, ids=[f"{x[1]} {len(x[4])}" for x in REAL])
def test_the_real_models_of_this_round_have_the_origin_that_we_say(no, model, start, data, logs):
    """Only the records are read: the weights of models that are out were deleted, their MIX.txt stay."""
    if not any((real(model) / x).exists() for x in ("average_report.json", "MIX.txt")) or model in (C5, C9, D5, D9, "f10_9b_p16") and not (real(model) / "config.json").exists():
        pytest.skip("not finished yet, or gone")
    o = g.origin_check(g.TRACKS[no], statement(model, start, data, logs))
    assert o["data_and_logs_checked"] and o["steps"][-1]["name"] == model and sum(o["weights"].values()) == 1 and g.origin_text(o)


FALSE = {"x5 from x5": ("x5_moe_p16", {"x5_moe_p16": None}, ["v97b"], A), "x5 on the second data": ("x5_moe_p16", {"X3": None}, ["v98c"], A), "x5 with x6's log": ("x5_moe_p16", {"X3": None}, ["v97b"], B[1:]),
         "x5 as a step": ("x5_moe_p16", {"X3": -0.25, "x5_moe_p16": 1.25}, ["v97b"], A), "a step of 115%": ("x5e125", {"X3": -0.15, "x5_moe_p16": 1.15}, ["v97b"], A), "a step the wrong way": ("x5e125", {"X3": 1.25, "x5_moe_p16": -0.25}, ["v97b"], A),
         "a step as a training": ("x5e125", {"X3": None}, ["v97b"], A), "80% instead of 90%": ("x5s90", {"base3": 0.2, "x5_moe_p16": 0.8}, ["v97b"], A), "a step without its log": ("x5e125", {"X3": -0.25, "x5_moe_p16": 1.25}, ["v97b"], []),
         "the old model as a new one": ("X3", {"X3": None}, ["v97b"], []), "a mix without a record": ("w85", {"base2": 0.15, "rc5": 0.85}, ["v97b"], [])}


@pytest.mark.parametrize("x", FALSE.values(), ids=FALSE)
def test_a_wrong_statement_about_a_real_model_refuses(x):
    if not (real("x5_moe_p16") / "average_report.json").exists():
        pytest.skip("gone")
    with pytest.raises(g.Refused):
        g.origin_check(g.TRACKS[2 if x[0] == "w85" else 3], statement(*x))


# --- several runs instead of one ----------------------------------------------------------------------------------------------------------------------------------------------
def runs_side(world, of):
    return world.ref if of == "reference" else world.new()


def run_start(world, of, unit="r1/msv_id", gpu=0, mem=g.RUN_MEM, pid=None, **kw):
    return world.cmd("run-start", "--of", of, "--unit", unit, "--gpu", gpu, "--gpu-mem", mem, "--pid", pid or os.getpid(), **kw)


def run_end(world, of, unit="r1/msv_id", rc=0):
    return world.cmd("run-end", "--of", of, "--unit", unit, "--rc", rc)


def answered(world, of, unit="r1/msv_id", right=OLD, model=None, starts=1):
    """What a run leaves on the disk: its answers and the engine's log."""
    m, (r, s) = runs_side(world, of), unit.split("/")
    d = g.ROOT / m.name / r
    for n, f in enumerate(g.pred_files(d, s), 1):
        if f is not None:
            put(f, replies(s, n, right), world.t)
    put(d / f"{s}.log", "".join(engine_log(model or m.package["dir"], f"{unit} {world.t} {i}") for i in range(starts)), world.t)
    return d


def opened(world, of="reference"):
    world.t = T("2026-12-26T08:05")
    assert world.cmd("begin-reference") == 0
    if of != "reference":
        world.t = T("2026-12-26T09:00")
        assert world.cmd("begin") == 0, world.refused()
    world.t += dt.timedelta(minutes=5)
    return runs_side(world, of)


@pytest.fixture(params=["reference", "candidate"])
def of(request, world):
    return "reference" if request.param == "reference" else world.run


def test_a_run_has_a_record_from_its_start_to_its_end(world, of, capsys):
    m = opened(world, of)
    capsys.readouterr()
    assert world.cmd("runs", "--of", of) == 0
    want = capsys.readouterr().out.split("\n")[:-1]
    assert want == [f"{r} {s}" for r, s in g.UNITS] and want[:3] == ["r1 msv_id", "r2 msv_id", "r3 msv_id"] and want[-9:] == [f"m{i} m1" for i in range(1, 10)] and len(want) == 27
    assert run_start(world, of, gpu=5) == 0 and capsys.readouterr().out == m.package["dir"] + "\n"                       # the folder that the job gives to the engine
    d = answered(world, of)
    world.t += dt.timedelta(minutes=6)
    for f in (*d.rglob("preds.jsonl"), d / "msv_id.log"):
        os.utime(f, (world.t.timestamp(),) * 2)
    assert run_end(world, of) == 0
    rec = json.loads((d / "msv_id.json").read_text())
    assert (rec["package"], rec["gpu"], rec["start"], rec["end"], rec["exit_code"]) == ({"dir": m.package["dir"], "sha256": m.digest}, 5, mg.iso(world.t - dt.timedelta(minutes=6)), mg.iso(world.t), 0)
    assert rec["files"] == {f"official_v1cu_{x}/preds.jsonl": sha(d / f"official_v1cu_{x}/preds.jsonl") for x in ("f", "meta")} and rec["log_sha256"] == sha(d / "msv_id.log") and rec["made_again_after"] == []
    assert set(rec) == g.RUN_KEYS and all(oct(f.stat().st_mode)[-3:] == "400" for f in (d / "msv_id.json", d / "msv_id.log", *d.rglob("preds.jsonl"))) and not (d / "msv_id.running.json").exists()
    book = (d.parent / "runs.log").read_text().splitlines()
    assert [x.split("\t")[1:3] for x in book] == [["r1/msv_id", "start"], ["r1/msv_id", "finished"]] and book[1].endswith(f"record_sha256={sha(d / 'msv_id.json')}")
    capsys.readouterr()
    assert world.cmd("runs", "--of", of) == 0 and capsys.readouterr().out.split("\n")[:-1] == want[1:]
    assert not re.search(r"\d\.\d|%", (d / "msv_id.json").read_text().replace(g.RUN_MEM, "")) and g.run_problems(m, "r1", "msv_id", rec, g.finished_lines(m.name)) == []       # nothing about how good the answers are


def test_the_made_up_runs_of_these_tests_look_like_real_ones(world):
    world.score()
    m = world.new()
    rec = json.loads(g.record_of(m.name, "m9", "m1").read_text())
    assert set(rec) == g.RUN_KEYS and g.run_problems(m, "m9", "m1", rec, g.finished_lines(m.name)) == [] and [len(x) for x in g.runs_of_both(m, world.ref)] == [27, 27]


def _twice(d):
    f = d / "official_v1cu_meta/preds.jsonl"
    f.write_text(f.read_text() + f.read_text().splitlines(True)[0])


BREAKS = {"killed": (137, lambda w, d: None, "exit code 137: it was stopped"), "the deadline": (124, lambda w, d: None, "exit code 124: it was stopped"), "an error": (1, lambda w, d: None, "exit code 1"),
          "an answer is missing": (0, lambda w, d: (d / "official_v1cu_f/preds.jsonl").write_text("".join((d / "official_v1cu_f/preds.jsonl").read_text().splitlines(True)[1:])), "Pass 1 do not hold every question once"),
          "an answer twice": (0, lambda w, d: _twice(d), "Pass 2 do not hold every question once"), "no answers": (0, lambda w, d: (d / "official_v1cu_meta/preds.jsonl").unlink(), "Pass 2 do not hold every question once"),
          "half a line": (0, lambda w, d: (d / "official_v1cu_f/preds.jsonl").write_text('{"id": "a", "ra'), "Pass 1 do not hold every question once"), "no log": (0, lambda w, d: (d / "msv_id.log").unlink(), "exactly one start of the engine"),
          "another package": (0, lambda w, d: (d / "msv_id.log").write_text(engine_log("/other/package")), "exactly one start of the engine, with this package"),
          "two starts": (0, lambda w, d: (d / "msv_id.log").write_text((d / "msv_id.log").read_text() * 2), "exactly one start of the engine")}


@pytest.mark.parametrize("code,spoil_it,why", BREAKS.values(), ids=BREAKS)
def test_a_run_that_breaks_off_is_put_aside_and_made_again_as_a_whole(world, of, code, spoil_it, why, capsys):
    m = opened(world, of)
    assert run_start(world, of, gpu=2) == 0
    d = answered(world, of)
    left = {f.name for f in d.iterdir()} - {"msv_id.running.json"}
    spoil_it(world, d)
    left &= {f.name for f in d.iterdir()}
    capsys.readouterr()
    assert run_end(world, of, rc=code) == 10 and why in capsys.readouterr().out
    old = next((d.parent / "broken").iterdir())
    rec = json.loads((old / "record.json").read_text())
    assert why in rec["why"] and (rec["exit_code"], rec["gpu"], rec["package"]["sha256"], rec["start"], rec["end"]) == (code, 2, m.digest, mg.iso(world.t), mg.iso(world.t))
    assert {f.name for f in old.iterdir()} == left | {"record.json"} and list(d.iterdir()) == []                     # everything is kept, nothing stays in the way
    assert ("r1", "msv_id") in g.open_runs(m.name) and run_end(world, of) == 2                                   # it has to begin again first
    world.t += dt.timedelta(minutes=1)
    assert run_start(world, of, gpu=3) == 0
    answered(world, of)
    world.t += dt.timedelta(seconds=30)
    for f in d.rglob("preds.jsonl"):
        os.utime(f, (world.t.timestamp(),) * 2)
    assert run_end(world, of) == 0 and json.loads((d / "msv_id.json").read_text())["made_again_after"] == [old.name] and [x["run"] for x in g.made_again(m.name)] == ["r1"]
    assert [x.split("\t")[2] for x in (d.parent / "runs.log").read_text().splitlines()] == ["start", "broke off", "start", "finished"]


def test_a_run_whose_job_ended_is_made_again(world, of):
    """A killed job writes no end. The next start finds the open record of a process that is gone."""
    import subprocess
    m = opened(world, of)
    gone = subprocess.run(["bash", "-c", "echo $$"], capture_output=True, text=True).stdout.strip()
    assert run_start(world, of, pid=gone) == 0
    d = answered(world, of)                                                  # even with complete answers: nobody knows how it ended
    world.t += dt.timedelta(minutes=3)
    assert run_start(world, of) == 0
    old = next((d.parent / "broken").iterdir())
    assert json.loads((old / "record.json").read_text())["why"] == "the job ended before this run did" and json.loads((old / "record.json").read_text())["exit_code"] is None
    assert (old / "official_v1cu_f/preds.jsonl").exists() and [f.name for f in d.iterdir()] == ["msv_id.running.json"] and ("r1", "msv_id") in g.open_runs(m.name)


def test_a_run_that_is_going_is_not_begun_twice(world, of, capsys):
    opened(world, of)
    assert run_start(world, of) == 0 and run_start(world, of) == 2
    assert f"is being made by process {os.getpid()}" in capsys.readouterr().err


def test_what_a_crash_or_a_clock_may_leave_is_no_fault(world):
    """The gate was killed between the record and the end of the book; the clock was set back by some seconds between two runs on a GPU."""
    world.score()
    m = world.new()
    put(g.ROOT / m.name / "r1/msv_id.running.json", "{}")
    book = g.ROOT / m.name / "runs.log"
    book.write_text("".join(x + "\n" for x in book.read_text().splitlines() if "\tr1/msv_id\tfinished" not in x))
    rec = json.loads(g.record_of(m.name, "r3", "unseen_v92").read_text())          # the next one on GPU 0 after r1/msv_id
    assert rec["gpu"] == 0
    edit_record(m, "r1", "msv_id", end=mg.iso(mg.parse_time(rec["start"]) + dt.timedelta(seconds=4)))
    assert world.cmd("decide", "--phase", "prelook") == 0, world.refused()


def test_a_run_answers_questions_with_odd_signs(world, of):
    """Some questions hold signs that Python takes for the end of a line; only a real end of a line counts."""
    f = g.pin_file(world.pins, "ITEMS_M1_P1")
    text = f.read_text().replace('"Q?"', '"Q\u2028\x85?"')
    f.write_text(text, encoding="utf-8")
    world.commit(ITEMS_M1_P1=f"{sha(f)}  {f}")
    opened(world, of)
    assert len(text.splitlines()) > len(text.split("\n")) and run_start(world, of, "m1/m1") == 0
    answered(world, of, "m1/m1")
    world.t += dt.timedelta(seconds=1)
    assert run_end(world, of, "m1/m1") == 0


def test_a_finished_run_is_never_made_again(world, of, capsys):
    m = opened(world, of)
    made_runs(m, OLD, world.t)
    world.t += dt.timedelta(hours=1)
    assert run_start(world, of) == 2 and "a finished run is never made again" in capsys.readouterr().err
    d = g.ROOT / m.name / "r1"
    for f in (*g.parts_of(m.name, "r1", "msv_id"), d / "msv_id.json"):       # somebody takes it away
        f.rename(world.w / f"away_{f.name}")
    assert run_start(world, of) == 2 and "a finished run is never made again" in capsys.readouterr().err
    assert run_end(world, of) == 2


def test_answers_without_a_record_are_not_touched(world, of, capsys):
    opened(world, of)
    d = answered(world, of)
    assert run_start(world, of) == 2 and "no record says where it comes from" in capsys.readouterr().err and (d / "official_v1cu_f/preds.jsonl").exists() and not (d.parent / "broken").exists()


def test_only_the_runs_of_the_rules_can_be_made(world, of, capsys):
    opened(world, of)
    for unit in ("r4/msv_id", "r0/msv_id", "m10/m1", "r1/m1", "m1/msv_id", "r1/unseen_v91", "r1", "", "../r1/msv_id", "r1/msv_id/x"):
        assert run_start(world, of, unit) == 2 and "is not one of the 27 runs of L-3" in capsys.readouterr().err, unit
        assert run_end(world, of, unit) == 2
    for kw in (dict(mem="0.92"), dict(gpu=8), dict(gpu=-1)):
        assert run_start(world, of, **kw) == 2 and "a run is made on GPU 0 to 7 with the memory setting 0.85" in capsys.readouterr().err
    assert run_start(world, f"l24_t{world.no}_other") == 2 and run_end(world, f"l24_t{world.no}_other") == 2 and run_end(world, "../x") == 2
    assert not list((g.ROOT / runs_side(world, of).name).glob("r*"))


def test_a_run_needs_its_model_opened_first(world, capsys):
    assert run_start(world, "reference") == 2 and "never began (score_l24.sh reference)" in capsys.readouterr().err
    assert run_start(world, world.run) == 2 and "has not begun with this candidate" in capsys.readouterr().err
    assert run_end(world, "reference") == run_end(world, world.run) == 2
    opened(world, world.run)
    assert world.cmd("withdraw", "--run", world.run, "--why", "an error") == 0
    assert run_start(world, world.run) == 2 and "was withdrawn: an error" in capsys.readouterr().err


def test_the_reference_runs_need_no_candidate(world, capsys):
    world.commit(**{f"T{world.no}_CANDIDATE": g.TO_FILL})
    m = opened(world)
    assert run_start(world, "reference") == 0 and m.name == {3: "reference_t3_x3", 2: "reference_t2_rc5"}[world.no]
    answered(world, "reference")
    world.t += dt.timedelta(seconds=1)
    assert run_end(world, "reference") == 0
    capsys.readouterr()
    assert world.cmd("begin-reference") == 0 and "were opened already" in capsys.readouterr().out
    assert g.main(["status"]) == 0 and f"Track {world.no} {world.tr.ref}: 1 of 27 runs finished\n" in capsys.readouterr().out
    assert world.cmd("begin") == 2                                             # the candidate's steps do need one


FREEZE_FAULTS = {"a weight": lambda w: spoil(w.tr.ref_package / W0), "a setting": lambda w: spoil(w.tr.ref_package / "chat_template.jinja"), "a file more": lambda w: put(w.tr.ref_package / "x.py", "x"),
                 "a file less": lambda w: (w.tr.ref_package / "preprocessor_config.json").unlink()}


@pytest.mark.parametrize("fn", FREEZE_FAULTS.values(), ids=FREEZE_FAULTS)
def test_the_uploaded_package_must_be_the_one_of_the_freeze(world, fn, capsys):
    fn(world)
    assert world.cmd("begin-reference") == 2 and "wrong package" in capsys.readouterr().err and not (world.w / f"eval_l24/gate/T{world.no}/reference.json").exists()


def test_the_freeze_must_name_the_uploaded_package_and_model(world, capsys):
    f = g.pin_file(world.pins, "REFERENCE_FREEZE")
    real = json.loads(f.read_text())
    k = f"track{world.no}"
    for change in (dict(dir="/other"), dict(run="another"), dict(files={}), dict(files={"config.json": {"sha256": "0" * 64}}), dict(files={"config.json": {}, W0: {}})):
        put(f, {"packages": {k: {**real["packages"][k], **change}}})
        world.commit(REFERENCE_FREEZE=f"{sha(f)}  {f}")
        assert world.cmd("begin-reference") == 2 and "does not name" in capsys.readouterr().err, change
    put(f, {"packages": {f"track{5 - world.no}": real["packages"][k]}})
    world.commit(REFERENCE_FREEZE=f"{sha(f)}  {f}")
    assert world.cmd("begin-reference") == 2


def test_the_real_freeze_names_both_uploaded_packages():
    pins = {"REFERENCE_FREEZE": f"{'0' * 64}  {g.FIXED_FILES['REFERENCE_FREEZE']}"}
    for no, n in ((3, 5), (2, 4)):
        p = g.reference_package(g.TRACKS[no], pins)
        assert Path(p["dir"]) == g.TRACKS[no].ref_package and sum(x.endswith(".safetensors") for x in p["files"]) == n
        assert set(p["files"]) == {f.name for f in g.TRACKS[no].ref_package.iterdir()} and all(sha(g.TRACKS[no].ref_package / x) == p["files"][x] for x in ("config.json", "mmbu_eval.yaml", "tokenizer_config.json"))


def test_a_package_that_changes_between_the_runs_stops_them(world, of, capsys):
    m = opened(world, of)
    f = Path(m.package["dir"]) / W0
    assert run_start(world, of) == 0
    answered(world, of)
    world.t += dt.timedelta(minutes=1)
    spoil(f)                                                                 # spoil() keeps the time of the last change: the inode's own time gives it away
    assert run_end(world, of) == 10 and "the package changed while it ran" in capsys.readouterr().out
    assert run_start(world, of) == 2 and "wrong package" in capsys.readouterr().err


def test_a_package_that_is_only_touched_is_read_again_and_goes_on(world, of, monkeypatch):
    m = opened(world, of)
    real, read = g.file_hashes, []
    monkeypatch.setattr(g, "file_hashes", lambda d: read.append(str(d)) or real(d))
    assert run_start(world, of) == 0 and read == []                          # nobody touched it: not read again for every run
    answered(world, of), run_end(world, of)
    os.chmod(Path(m.package["dir"]) / W0, 0o400)                             # for example made read-only
    spoil(Path(m.package["dir"]) / "README.md")                               # a text for readers may change
    assert run_start(world, of, "r2/msv_id") == 0 and read == [m.package["dir"]] and run_start(world, of, "r3/msv_id") == 0 and read == [m.package["dir"]]
    (world.w / "elsewhere").hardlink_to(Path(m.package["dir"]) / W0)               # another packaging uses the same file
    assert run_start(world, of, "r1/unseen_v92") == 0 and read == [m.package["dir"]] * 2


def test_a_package_that_is_touched_while_it_is_read_is_read_again(world, monkeypatch, capsys):
    m = opened(world)
    f, real, n = Path(m.package["dir"]) / W0, g.file_hashes, []

    def busy(d):
        out = real(d)
        n.append(1), time.sleep(0.02)                                         # the disk's clock ticks every 4 ms
        if len(n) < limit:
            (world.w / f"link{len(n)}_{limit}").hardlink_to(f)
        return out
    monkeypatch.setattr(g, "file_hashes", busy)
    for limit, unit, ok in ((3, "r1/msv_id", 0), (99, "r2/msv_id", 2)):        # touched twice, then no more; touched all the time
        n.clear(), os.chmod(f, 0o440 if limit == 3 else 0o444)
        assert run_start(world, "reference", unit) == ok and len(n) == 3
    assert "is being changed" in capsys.readouterr().err


def test_no_number_before_every_run_of_both_models_is_finished(world, capsys):
    for who in ("new", "old"):
        world.score()
        m = world.new() if who == "new" else world.ref
        f = g.record_of(m.name, "m7", "m1")
        f.rename(world.w / "away.json")
        out = world.w / "eval_l24/judge" / f"T{world.no}/S_1/pending.jsonl"
        for a in (("report",), ("pending", "--runs", world.run, "--out", out), ("decide", "--phase", "prelook")):
            capsys.readouterr()
            assert world.cmd(*a) == 2
            said = capsys.readouterr()
            assert said.out == "" and f"asked too early: 1 of the 27 runs of {m.name} are not finished (m7/m1). No number before every run of both models is complete" in said.err and not out.exists(), a
        assert not list(world.dir().glob("own_*")) and world.rec("prelook") is None
        (world.w / "away.json").rename(f)
        assert world.cmd("report") == 0
        break_dir = g.ROOT / "gate" / f"T{world.no}" / world.run
        for x in break_dir.iterdir():
            os.chmod(x, 0o600), x.unlink()
        (g.ROOT / world.run).rename(world.w / f"away_{who}")


def test_a_report_needs_the_reference_runs_at_all(world, capsys):
    world.t = T("2026-12-26T09:00")
    assert world.cmd("begin") == 0
    made_runs(world.new(), NEW, T("2026-12-26T09:10"))
    world.t = T("2026-12-26T10:00")
    capsys.readouterr()
    assert world.cmd("report") == 2 and capsys.readouterr().out == ""
    refuses(world, "never began (score_l24.sh reference)", "decide", "--phase", "prelook")
    world.t = T("2026-12-26T10:05")
    assert world.cmd("begin-reference") == 0
    assert world.cmd("report") == 2 and f"27 of the 27 runs of {world.ref.name} are not finished" in capsys.readouterr().err


def copy_run(m, a, b, s, **kw):
    """Run a of a set once more, as run b; kw: what is changed in its record."""
    import shutil
    top = g.ROOT / m.name
    for f in g.parts_of(m.name, b, s):
        shutil.rmtree(f) if f.is_dir() else f.unlink()
    for f in g.parts_of(m.name, a, s):
        shutil.copytree(f, top / b / f.name) if f.is_dir() else shutil.copy2(f, top / b / f.name)
    put(g.record_of(m.name, b, s), {**json.loads(g.record_of(m.name, a, s).read_text()), **kw})
    (top / "runs.log").write_text("".join(x + "\n" for x in (top / "runs.log").read_text().splitlines() if f"\t{b}/{s}\t" not in x))


def edit_record(m, r, s, **kw):
    f, book = g.record_of(m.name, r, s), g.ROOT / m.name / "runs.log"
    old = sha(f)
    put(f, {**json.loads(f.read_text()), **kw})
    book.write_text(book.read_text().replace(old, sha(f)))


RUN_FAULTS = {
    "a copy that says so": (lambda w, m: copy_run(m, "r1", "r2", "msv_id"), "r2/msv_id: its record is that of another run"),
    "a copy under another name": (lambda w, m: copy_run(m, "r1", "r2", "msv_id", run="r2"), "one run under two names"),
    "a counting run twice": (lambda w, m: copy_run(m, "m1", "m8", "m1", run="m8"), "one run under two names"),
    "two runs at once on a GPU": (lambda w, m: edit_record(m, "r2", "msv_id", gpu=0), "they are not two runs"),
    "another package": (lambda w, m: edit_record(m, "r2", "msv_id", package={"dir": m.package["dir"], "sha256": "0" * 64}), "r2/msv_id: it was made with another package"),
    "another folder": (lambda w, m: edit_record(m, "r2", "msv_id", package={"dir": "/x", "sha256": m.digest}), "r2/msv_id: it was made with another package"),
    "the engine had another package": (lambda w, m: (put(g.ROOT / m.name / "r2/msv_id.log", engine_log("/x")), edit_record(m, "r2", "msv_id", log_sha256=sha(g.ROOT / m.name / "r2/msv_id.log"))), "with this package"),
    "an exit code": (lambda w, m: edit_record(m, "m3", "m1", exit_code=1), "m3/m1: exit code 1"), "another memory setting": (lambda w, m: edit_record(m, "m3", "m1", gpu_memory_setting="0.92"), "memory setting 0.92"),
    "answers changed": (lambda w, m: spoil(g.pred_files(g.ROOT / m.name / "r3", "covcheck_v1")[0]), "r3/covcheck_v1: its answers are missing or changed since it ended"),
    "answers gone": (lambda w, m: g.pred_files(g.ROOT / m.name / "r3", "covcheck_v1")[0].unlink(), "r3/covcheck_v1: its answers are missing or changed since it ended"),
    "answers from another time": (lambda w, m: os.utime(g.pred_files(g.ROOT / m.name / "r3", "covcheck_v1")[0], (T("2026-12-26T08:00").timestamp(),) * 2), "not written between its start and its end"),
    "before its model was opened": (lambda w, m: edit_record(m, "r1", "msv_id", start="2026-12-26T08:00:00+01:00"), "not made after its model's runs were opened"),
    "an end before the start": (lambda w, m: edit_record(m, "r1", "msv_id", end="2026-12-26T08:06:00+01:00"), "or its times are wrong"), "no log": (lambda w, m: (g.ROOT / m.name / "r1/msv_id.log").unlink(), "its log is missing or changed"),
    "a tenth counting run": (lambda w, m: put(g.ROOT / m.name / "m10/official_counting_m1_v1/preds.jsonl", "{}"), "has more than the runs that the rules name: m10"),
    "a fourth run": (lambda w, m: (g.ROOT / m.name / "r4").mkdir(), "has more than the runs that the rules name: r4"),
    "answers of the old kind": (lambda w, m: (g.ROOT / m.name / "official_v1cu_f").mkdir(), "has more than the runs that the rules name: official_v1cu_f"),
    "something more in a run": (lambda w, m: (g.ROOT / m.name / "r1/official_unseen_v91").mkdir(), "has more than the runs that the rules name: r1/official_unseen_v91"),
    "finished twice": (lambda w, m: open(g.ROOT / m.name / "runs.log", "a").write(f"2026-12-26T09:50:00+01:00\tr1/msv_id\tfinished\trecord_sha256={'1' * 64}\n"), "runs.log knows 2 finished runs of this name"),
    "another record": (lambda w, m: put(g.record_of(m.name, "r1", "msv_id"), json.loads(g.record_of(m.name, "r1", "msv_id").read_text()) | {"gpu": 7}), "or another record")}


@pytest.mark.parametrize("who", ["new", "old"])
@pytest.mark.parametrize("fn,why", RUN_FAULTS.values(), ids=RUN_FAULTS)
def test_runs_that_are_not_those_of_the_rules_give_no_number(world, who, fn, why, capsys):
    world.score()
    fn(world, world.new() if who == "new" else world.ref)
    capsys.readouterr()
    assert world.cmd("report") == 2
    said = capsys.readouterr()
    assert said.out == "" and why in said.err and not list(world.dir().glob("own_*")), said.err
    refuses(world, why, "decide", "--phase", "prelook")
    assert world.cmd("pending", "--runs", world.run, "--out", world.w / "p.jsonl") == 2 and not (world.w / "p.jsonl").exists()


def test_the_same_answers_in_two_runs_are_allowed_and_named(world):
    """In this small world every run of a model says the same. Every run has its own start, end and log, so they are runs."""
    assert world.prelook() == 0
    text = (world.dir() / "prelook.txt").read_text()
    assert "the same answers to the last letter in more than one run: candidate: r1/msv_id, r2/msv_id, r3/msv_id" in text
    assert world.cmd("decide", "--phase", "prelook") == 2


# a bar on the mean: right answers of the candidate in every run, their sum exactly at the limit, or one below
MEANS = [(0, "regions", (133, 136, 139), "MSV_ID_P1", {}), (0, "meta", (191, 194, 197), "MSV_ID_P2", {}), (0, "ext5", (70, 80, 84), "EXT5", {}), (0, "ext6", (77, 78, 79), "EXT6", {}), (3, "ext7", (60, 67, 74), "EXT7", {}),
         (3, "proxy", (5, 8, 11), "PROXY", {}), (2, "proxy", (4, 7, 10), "PROXY", {}), (0, "m1", (30, 44, 37, 37, 36, 38, 37, 35, 39), "COUNTING", {}), (0, "boxes", (133, 136, 139), "BOXES", {"regions": 150}),
         (0, "cell", (40, 50, 60), "CELL", {}), (0, "neighbour", (74, 75, 76), "NEIGHBOUR", {})]


@pytest.mark.parametrize("below", [0, 1], ids=["at the limit", "one answer below in one run"])
@pytest.mark.parametrize("no,group,right,bar,more", [(n, *x[1:]) for x in MEANS for n in (3, 2) if x[0] in (0, n)])
def test_the_mean_over_the_runs_decides_every_bar(monkeypatch, tmp_path, no, group, right, bar, more, below):
    w = build(monkeypatch, tmp_path, no)
    names = g.runs_of(GROUPS[group][0])
    w.score(more, per_run={r: {group: k - below * (r == names[0])} for r, k in zip(names, right)})
    assert w.cmd("decide", "--phase", "prelook") == (10 if below else 0), w.refused()
    b = w.rec("prelook")["bars"][bar]
    assert w.failed() == ([bar] if below else []) and (b["diff"] == pytest.approx(b["limit"], abs=1e-12)) == (not below)
    single = w.rec("prelook")["single_runs"]["candidate"][bar]
    assert list(single) == list(names) and sum(single.values()) / len(single) == pytest.approx(b["candidate"], abs=1e-12) and len(set(single.values())) > 1


def test_one_unlucky_run_no_longer_decides(world):
    """The case that the rule was made for: one counting run of nine is 20 points below the bar."""
    assert world.prelook(per_run={"m4": {"m1": 17}, "m5": {"m1": 45}}) == 0
    b = world.rec("prelook")["bars"]["COUNTING"]
    assert b["diff"] == pytest.approx((7 * 40 + 17 + 45) / 900 - 0.4) and b["passed"]


def test_the_references_runs_are_averaged_too(world):
    world.reference(per_run={"r1": {"regions": 150}, "m2": {"m1": 13}})
    assert world.prelook() == 0
    b = world.rec("prelook")["bars"]
    assert b["MSV_ID_P1"]["reference"] == pytest.approx((3 * 280 + 10) / 1200) and b["COUNTING"]["reference"] == pytest.approx((9 * 40 - 27) / 900) and b["MSV_ID_P1"]["candidate"] == pytest.approx(0.7)


ONE_RUN = [({"r2": {"spoiled": {"regions": 2}}}, ["r2 with m1", "r2 with m9"]), ({"r3": {"spoiled": {"proxy_meta": 1}}}, ["r3 with m1"]), ({"r1": {"cut": {"regions": 6}}}, ["r1 with m5"]), ({"m7": {"cut": {"m1": 6}}}, ["r1 with m7", "r3 with m7"]),
           ({"r1": {"cut": {"regions": 5}}, "r2": {"cut": {"regions": 5}}, "r3": {"cut": {"ext5": 5}}}, []), ({"r1": {"cut": {"regions": 5}}, "m7": {"cut": {"m1": 1}}}, ["r1 with m7"]), ({"r2": {"grader": {"ext7": 1}}}, ["r2 with m1"]),
           ({"m9": {"grader": {"m1": 1}}}, ["r1 with m9"]), ({"r2": {"spoiled": {"regions": 1}}, "r3": {"spoiled": {"regions": 1}}}, []), ({"r2": {"spoiled": {"proxy": 3}}, "m2": {"spoiled": {"m1": 1}}}, ["r2 with m2"])]


@pytest.mark.parametrize("per_run,failed", ONE_RUN)
def test_the_form_of_the_replies_must_hold_in_every_single_run(world, per_run, failed):
    """At most 5 cut-off replies in one run of all seven sets: the three runs of six sets, each with each of the nine counting runs."""
    assert world.prelook(per_run=per_run) == (10 if failed else 0), world.refused()
    f = world.rec("prelook")["bars"]["FORMAT"]
    assert world.failed() == (["FORMAT"] if failed else []) and set(failed) <= set(f["failed_runs"]) and bool(f["failed_runs"]) == bool(failed) and len(f["every_run"]) == 27
    assert all(set(per_run) & set(x.split(" with ")) for x in f["failed_runs"])
    text = (world.dir() / "prelook.txt").read_text()
    assert ("Form of the replies in every run: FAILED in " if failed else "Form of the replies in every run: ok.") in text
    cut = sum(y for x in per_run.values() for y in x.get("cut", {}).values())
    assert f["cut_off"] == cut and f["replies"] == 3 * 1410 + 9 * 100 and sum(x[p]["cut"] for x in f["per_set"].values() for p in x) == cut


def test_the_references_form_is_only_reported(world):
    world.reference(cut={"regions": 9}, per_run={"m3": {"spoiled": {"m1": 50}}})
    assert world.prelook() == 0
    assert world.rec("prelook")["form_of_the_reference"]["passed"] is False


def test_e_is_the_mean_of_the_runs_own_e(world):
    assert world.prelook(per_run={"r1": {"proxy": 14, "cell": 70}, "r2": {"meta": 200, "ext7": 80}, "r3": {"proxy_meta": 20}, "m3": {"m1": 45}}) == 0, world.refused()
    r = world.rec("prelook")
    for n in ("candidate", world.tr.ref):
        assert list(r["single_runs"][n]["E"]) == ["r1", "r2", "r3"] and sum(r["single_runs"][n]["E"].values()) / 3 == pytest.approx(r["E"][n]["E"], abs=1e-14)
    assert len(set(r["single_runs"]["candidate"]["E"].values())) == 3 and r["E"]["candidate"]["c"] == pytest.approx((14 + 10 + 10) / 600)


def test_a_tie_is_judged_on_the_means(world):
    """One run of the other candidate is far better, its mean is a tie."""
    other = f"l24_t{world.no}_other"
    keep = world.pins[f"T{world.no}_CANDIDATE"]
    mine = world.run
    world.another(other)
    world.score(per_run={"r1": {"cell": 58}, "r2": {"cell": 55}, "r3": {"cell": 55}})
    assert world.cmd("report") == 0
    world.run = mine
    world.commit(**{f"T{world.no}_CANDIDATE": keep})
    assert world.prelook() == 0, world.refused()
    assert [x["place"] for x in world.rec("prelook")["others"]] == ["tie"]


def test_the_range_is_drawn_over_the_questions_with_their_means():
    """Against a plain bootstrap written here: questions are drawn, each with its mean over the runs."""
    import numpy as np
    rng = np.random.default_rng(1)
    a, b = rng.integers(0, 10, 400), rng.integers(0, 10, 400)                 # right answers of 9 runs
    d = (a - b) / 9
    lo, hi = g.spread([F(int(x), 9) for x in a - b], [1] * 400)
    m = np.sort([d[rng.integers(0, 400, 400)].mean() for _ in range(8000)])
    assert abs(lo - m[200]) < 0.006 and abs(hi - m[7799]) < 0.006


def test_the_report_lists_every_single_run(world, capsys):
    world.score(per_run={"r2": {"regions": 150}, "m6": {"m1": 47}})
    out = world.w / "p.jsonl"
    assert world.cmd("pending", "--runs", world.run, "--out", out) == 0
    capsys.readouterr()
    assert world.cmd("report") == 0
    text = capsys.readouterr().out
    assert "mean of 3 runs (counting set: 9)" in text and re.search(rf"MSV-ID, Pass 1 +new 70.00 72.50 70.00   {world.tr.ref} 70.00 70.00 70.00\n", text)
    assert "new 40.00 40.00 40.00 40.00 40.00 47.00 40.00 40.00 40.00\n" in text and re.search(r"\n  E +new \d\d\.\d\d \d\d\.\d\d \d\d\.\d\d ", text)
    assert "that broke off and were made again as a whole: none" in text and "replies cut off, new  r1 0 r2 0 r3 0 m1 0" in text
    r = json.loads(next(world.dir().glob("own_*.json")).read_text())
    assert set(r["runs"]["candidate"]) == set(r["runs"][world.tr.ref]) == {"/".join(u) for u in g.UNITS} and all(set(x) == {"gpu", "start", "end", "exit_code"} for x in r["runs"]["candidate"].values())
    assert r["packages"][world.tr.ref]["sha256"] == world.ref.digest and all(len(r["single_runs"][n]["COUNTING"]) == 9 for n in ("candidate", world.tr.ref))


def test_a_run_that_was_made_again_is_in_the_report(world):
    world.reference()
    m = world.ref
    d = g.ROOT / m.name / "broken/r2_msv_id_20261226T081000"
    put(d / "record.json", {"run": "r2", "set": "msv_id", "start": "2026-12-26T08:10:00+01:00", "end": "2026-12-26T08:11:00+01:00", "exit_code": 124, "why": "exit code 124: it was stopped"})
    assert world.prelook() == 0
    r = world.rec("prelook")
    assert [x["folder"] for x in r["made_again"][world.tr.ref]] == [d.name] and r["made_again"]["candidate"] == []
    assert f"runs of {world.tr.ref} that broke off and were made again as a whole: r2 of msv_id (exit code 124: it was stopped)" in (world.dir() / "prelook.txt").read_text()


def test_one_reference_for_every_candidate_of_the_track(world):
    """The runs of the uploaded model and the list of earlier verdicts are fixed once."""
    other = f"l24_t{world.no}_other"
    rival(world, other, cell=54)
    first = json.loads(next(world.dir(other).glob("own_*.json")).read_text())
    before = {f: f.stat().st_mtime_ns for f in (g.ROOT / world.ref.name).rglob("*")}
    new_pair = put(world.w / "later/pending.jsonl", world.pair[0].read_text()), put(world.w / "later/verdicts.jsonl", '{"id": "1", "verdict": 1}\n')          # the helper scripts judged something meanwhile
    world.mp.setattr(g, "history_pairs", lambda: [world.pair, new_pair])
    assert world.prelook() == 0, world.refused()
    r = world.rec("prelook")
    assert r["predictions"][world.tr.ref] == first["predictions"][world.tr.ref] and r["E"][world.tr.ref] == first["E"][world.tr.ref] and r["single_runs"][world.tr.ref] == first["single_runs"][world.tr.ref]
    assert {f: f.stat().st_mtime_ns for f in (g.ROOT / world.ref.name).rglob("*")} == before


def test_other_reference_runs_than_those_of_an_earlier_report_refuse(world):
    rival(world, f"l24_t{world.no}_other", cell=54)
    world.score()
    rewrite(world.ref, "r1", "msv_id", lambda x: x.replace('\\"no\\"', '\\"yes\\"', 1))
    refuses(world, f"the runs of {world.tr.ref} are not those of the report", "decide", "--phase", "prelook")
    assert world.cmd("report") == 2


# --- one try per model -----------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("how", ["a bar", "a bar, not decided", "the form of one run", "the dry runs"])
def test_weights_that_missed_a_bar_get_no_second_try_under_another_name(world, how, capsys):
    first = world.run
    world.score({"m1": 36} if how.startswith("a bar") else {}, **({"per_run": {"r2": {"grader": {"ext6": 1}}}} if "form" in how else {}))
    if how == "the dry runs":
        world.dry("0.92", batched=11)
    assert world.cmd("report") == 0
    if how != "a bar, not decided":
        assert world.cmd("decide", "--phase", "prelook") == 10
    world.run = f"l24_t{world.no}_again"
    world.edit_candidate(run=world.run)
    world.t = T("2026-12-26T10:30")
    refuses(world, f"was begun already as {first}, where it missed a bar: every model has one try", "begin")
    if world.no == 3:                                                        # nor with another list of vocabulary rows and another package
        other, vocab = world.w / "pkg_more", world.pieces("more", 67_068)
        model(3, other, 67_068, 40, T("2026-12-25T21:00"))
        f = world.w / "cand_more.json"
        assert world.make(f, package=other, **{"vocab-check": vocab}) == 0
        world.commit(T3_CANDIDATE=f"{sha(f)}  {f}")
        refuses(world, f"was begun already as {first}, where it missed a bar", "begin")
    world.another(f"l24_t{world.no}_other")                                   # other weights may
    assert world.prelook() == 0, world.refused()


def test_a_model_that_passed_gets_no_second_scoring_either(world):
    """There is no further run afterwards: a second scoring could only be a second draw for a higher E."""
    first, second = world.run, f"l24_t{world.no}_again"
    world.score()
    world.run = second
    world.edit_candidate(run=second)
    for step in ("open", "reported", "withdrawn after its report"):
        if step != "open":
            keep = world.pins[f"T{world.no}_CANDIDATE"]
            world.run = first
            world.commit(**{f"T{world.no}_CANDIDATE": f"{sha(world.cand)}  {world.cand}"})
            assert world.cmd("report") == 0 if step == "reported" else world.cmd("withdraw", "--run", first, "--why", "x") == 0
            world.run = second
            world.commit(**{f"T{world.no}_CANDIDATE": keep})
        refuses(world, f"was begun already as {first}: every model has one try, and there is no further run afterwards", "begin")
    assert not (g.ROOT / second).exists()


def test_finished_runs_are_not_replaced_by_a_withdrawal(world):
    """L-3: none is left out or replaced, and there is no further run afterwards. No report was made here, but the answers of all runs lay on the disk."""
    first, again = world.run, f"l24_t{world.no}_again"
    world.score()
    assert world.cmd("withdraw", "--run", first, "--why", "its package lacked a file") == 0
    world.run = again
    world.edit_candidate(run=again)
    refuses(world, f"was begun already as {first}, withdrawn when 27 of its 27 runs were finished", "begin")
    m = json.loads(world.cand.read_text())
    other = world.w / "pkg_other"                                             # nor with another package once all runs were finished
    model(world.no, other, *((67_067, 40) if world.no == 3 else SHAPE[2]), T("2026-12-25T21:00"))
    f = world.w / "cand_other.json"
    assert world.make(f, package=other) == 0 and json.loads(f.read_text())["package"]["files"] != m["package"]["files"]
    keep = world.pins[f"T{world.no}_CANDIDATE"]
    world.commit(**{f"T{world.no}_CANDIDATE": f"{sha(f)}  {f}"})
    refuses(world, "withdrawn when 27 of its 27 runs were finished", "begin")
    g.record_of(first, "m9", "m1").unlink()                                    # it was stopped after 26 runs
    world.commit(**{f"T{world.no}_CANDIDATE": keep})
    refuses(world, f"was begun already as {first}, withdrawn when 26 of its 27 runs were finished", "begin")
    world.commit(**{f"T{world.no}_CANDIDATE": f"{sha(f)}  {f}"})
    assert world.cmd("begin") == 0, world.refused()                            # another package: the finished runs were not this one's


def test_a_scoring_that_was_withdrawn_before_any_run_was_finished_may_begin_again_and_the_record_names_it(world):
    first = world.run
    world.reference()
    world.t = T("2026-12-26T09:00")
    assert world.cmd("begin") == 0 and world.cmd("withdraw", "--run", first, "--why", "its package lacked a file") == 0
    world.run = f"l24_t{world.no}_again"
    world.edit_candidate(run=world.run)
    assert world.prelook() == 0, world.refused()
    assert world.rec("prelook")["withdrawn_before_a_report"] == [f"{first}, 0 of 27 runs finished (its package lacked a file)"]
    assert f"Withdrawn before a report: {first}, 0 of 27 runs finished (its package lacked a file)" in (world.dir() / "prelook.txt").read_text()


def test_there_is_no_further_run_and_no_second_table_after_a_report(world, capsys):
    """The answers of a model were thrown away after its report, with their book."""
    world.score({"m1": 36})
    assert world.cmd("report") == 0 and len(list(world.dir().glob("own_*.json"))) == 1
    (g.ROOT / world.run).rename(world.w / "away")
    for of in (world.run, "reference"):
        capsys.readouterr()
        assert run_start(world, of) == 2 and "there is no further run afterwards" in capsys.readouterr().err
    made_runs(world.new(), NEW, T("2026-12-26T09:10"))                          # runs laid there by hand, every record in order
    world.t += dt.timedelta(minutes=1)
    capsys.readouterr()
    assert world.cmd("report") == 2
    said = capsys.readouterr()
    assert said.out == "" and "other answers for the same model are a second try" in said.err and len(list(world.dir().glob("own_*.json"))) == 1


def test_nobody_sees_a_table_that_has_no_record(world, capsys, monkeypatch):
    world.score()
    monkeypatch.setattr(g, "write_once", lambda p, t: (_ for _ in ()).throw(OSError(28, "No space left on device")))
    capsys.readouterr()
    assert world.cmd("report") == 1 and capsys.readouterr().out == ""


def test_a_mix_that_is_almost_a_model_is_that_model(world):
    second = world.training("second", world.exp, put(world.w / "data/more.jsonl", "{}\n"))
    a, b, c = str(second), str(world.exp), {"run": "x", "export": {"files": {W0: "0" * 64}}, "package": {"files": {W0: "0" * 64}}}
    put(world.dir("l24_x_second") / "scoring.json", {"candidate": {"export": {"files": {W0: "1" * 64}}, "package": {"files": {}}}, "checked": {"origin": {"weights": {a: 1.0}}}})
    for x, same in ((1, True), (0.9999, True), (1.04, True), (0.951, True), (0.95, False), (0.85, False), (1.25, False)):
        assert bool(g.tried_before(world.tr, c, {a: F(str(x)), b: 1 - F(str(x))})) is same, x


def test_the_same_average_calculated_another_way_is_the_same_model(world):
    """mixg.py with its two models the other way round: other bytes, the same model."""
    more = put(world.w / "data/more.jsonl", "{}\n")
    x5c = world.training("x5c", world.start, more)
    logs, data, half = [world.log, world.w / "x5c/log"], [world.data, more], []
    for name, a, b in (("one", x5c, world.exp), ("two", world.exp, x5c)):
        d, f = world.mix(name, a, b, 0.5), world.w / f"cand_{name}.json"
        world.run = f"l24_t{world.no}_{name}"
        assert world.make_mix(f, d, {a: 0.5, b: 0.5}, logs, data=data) == 0
        world.commit(**{f"T{world.no}_CANDIDATE": f"{sha(f)}  {f}"})
        half.append(sha(d / W0))
        if name == "one":
            world.score()
            assert world.cmd("report") == 0
    assert half[0] != half[1]
    refuses(world, f"was begun already as l24_t{world.no}_one: every model has one try", "begin")
    third = world.mix("other", world.start, world.exp, 0.85)                  # another mix is another model
    f = world.w / "cand_other.json"
    world.run = f"l24_t{world.no}_three"
    assert world.make_mix(f, third, {world.start: 0.15, world.exp: 0.85}) == 0
    world.commit(**{f"T{world.no}_CANDIDATE": f"{sha(f)}  {f}"})
    assert world.cmd("begin") == 0, world.refused()


def test_a_second_scoring_of_the_same_model_found_later_stops_the_look(world):
    """Begun by an older version of the gate, or by hand: seen before the authorization and before the look."""
    assert world.prelook() == 0
    other = world.dir(f"l24_t{world.no}_byhand")
    put(other / "scoring.json", {**world.rec("scoring"), "X": other.name})
    world.t = T("2026-12-26T10:40")
    refuses(world, f"was begun already as {other.name}", "take-look")
    assert not g.lock_file(world.tr).exists()
    (other / "scoring.json").unlink(), other.rmdir()
    assert world.cmd("take-look") == 0


def test_a_report_cannot_be_followed_by_other_answers(world):
    """The answers of a run thrown away and made again after a missed bar: seen even if every record fits."""
    world.score({"ext6": 77})
    assert world.cmd("report") == 0
    for r in g.RUNS:
        rewrite(world.new(), r, "new_v9_ext6", lambda x: x.replace('\\"no\\"', '\\"yes\\"', 1))
    refuses(world, "are a second try; stop and ask", "decide", "--phase", "prelook")


def test_a_report_cannot_be_followed_by_other_verdicts(world):
    world.score({"ext6": 77})
    assert world.cmd("report") == 0
    d = world.w / "eval_l24/judge" / f"T{world.no}/S_2"                         # a pair laid there by hand: every answer 'no' is right now
    put(d / "pending.jsonl", world.pair[0].read_text()), put(d / "verdicts.jsonl", '{"id": "1", "verdict": 1}\n')
    refuses(world, "are a second try; stop and ask", "decide", "--phase", "prelook")
    (d / "verdicts.jsonl").unlink()
    assert world.cmd("decide", "--phase", "prelook") == 10 and world.failed() == ["EXT6"]


# --- averages of siblings ---------------------------------------------------------------------------------------------------------------------------------------------------------
def test_siblings_are_averaged_only_in_equal_parts(world, capsys):
    """The decision on point 5 of the second check. x5, x5c and x5d start from the uploaded model, x6 from x5."""
    w, more = world, put(world.w / "data/more.jsonl", "{}\n")
    x5, x5c, x5d, x5e, x6 = w.exp, *(w.training(n, w.start, more) for n in ("x5c", "x5d", "x5e")), w.training("x6", w.exp, more)
    logs = {x5: w.log, **{x: x.parent / "log" for x in (x5c, x5d, x5e, x6)}}

    def attempt(name, base, other, x, trainings, data=None):
        d = w.mix(name, base, other, x)
        parts = {base: float(1 - F(str(x))), other: x}                        # as mixg.py is called
        ok = w.make_mix(w.w / f"{name}.json", d, parts, [logs[y] for y in trainings], data=data or ([w.data, more] if x5 in trainings else [more]))
        return d, ok, capsys.readouterr().err
    half, ok, err = attempt("half", x5c, x5, 0.5, [x5, x5c])
    assert ok == 0, err
    for name, base, other, x, trainings, good in (
            ("seventy", x5c, x5, 0.7, [x5, x5c], 0), ("beyond", x5c, x5, 1.25, [x5, x5c], 0), ("almost", x5c, x5, 0.5001, [x5, x5c], 0), ("cousins", x5c, x6, 0.5, [x5, x5c, x6], 1), ("cousins60", x5c, x6, 0.6, [x5, x5c, x6], 0),
            ("three", half, x5d, 0.3333333333333333, [x5, x5c, x5d], 1), ("three_third", half, x5d, 0.33, [x5, x5c, x5d], 0), ("three_half", half, x5d, 0.5, [x5, x5c, x5d], 0),
            ("three_with_x6", half, x6, 0.3333333333333333, [x5, x5c, x6], 1), ("with_the_start", w.start, half, 0.9, [x5, x5c], 0), ("line", x5, x6, 0.6, [x5, x6], 1), ("line125", x5, x6, 1.25, [x5, x6], 1), ("line126", x5, x6, 1.24, [x5, x6], 1),
            ("back", w.start, x6, 0.85, [x5, x6], 1)):
        d, ok, err = attempt(name, base, other, x, trainings)
        assert ok == (0 if good else 2), (name, err)
        assert good or "which is none of the mixes of reading 11" in err, (name, err)
        if name == "three":
            three = d
    _, ok, err = attempt("four", three, x5e, 0.25, [x5, x5c, x5d, x5e])
    assert ok == 0, err
    five = w.training("x5f", w.start, more)
    logs[five] = five.parent / "log"
    _, ok, err = attempt("five", w.w / "models/four", five, 0.2, [x5, x5c, x5d, x5e, five])
    assert ok == 2 and "none of the mixes" in err
    # a mix that is not allowed is not allowed on the way either: 0.7 x5 + 0.3 x5c, trained once more, or put back to one half
    bad = w.w / "models/seventy"
    again = w.training("again", bad, more)
    assert w.make(w.w / "again.json", start=f"seventy={bad}", export=again, data=[w.data, more], log=[logs[x5], logs[x5c], again.parent / "log"]) == 2 and "none of the mixes" in capsys.readouterr().err
    good = w.training("good", half, more)                                    # from a plain average it may start
    assert w.make(w.w / "good.json", start=f"half={half}", export=good, data=[w.data, more], log=[logs[x5], logs[x5c], good.parent / "log"]) == 0, capsys.readouterr().err


def test_the_original_model_gets_at_most_a_quarter(world, capsys):
    w, base = world, world.w / "original"
    w.mp.setitem(g.TRACKS, w.no, dataclasses.replace(g.TRACKS[w.no], original=(base,)))
    model(w.no, base, 248_320, SHAPE[w.no][1], T("2026-12-01T00:00"), texts=False)
    for x, ok in ((0.75, 1), (0.85, 1), (0.74, 0), (0.5, 0), (1.1, 0)):
        d = w.mix(f"back{int(100 * x)}", base, w.exp, x)
        if w.no == 3:
            put(d / "MIX.txt", f"{d.name} = {x} * ({w.exp}) + {round(1 - x, 2)} * Qwen3.6-35B-A3B (same experts) on the trained tensors\n", T("2026-12-25T19:00"))
        assert w.make_mix(w.w / f"{d.name}.json", d, {base: round(1 - x, 2), w.exp: x}) == (0 if ok else 2), (x, capsys.readouterr().err)
    more = put(w.w / "data/more.jsonl", "{}\n")
    x5c = w.training("x5c", w.start, more)
    half = w.mix("half", x5c, w.exp, 0.5)
    d = w.mix("back_half", base, half, 0.9)                                  # an average of siblings is not mixed with the original model
    if w.no == 3:
        put(d / "MIX.txt", f"back_half = 0.9 * ({half}) + 0.1 * Qwen3.6-35B-A3B (same experts) on the trained tensors\n", T("2026-12-25T19:00"))
    capsys.readouterr()
    assert w.make_mix(w.w / "x.json", d, {base: 0.1, half: 0.9}, [w.log, x5c.parent / "log"], data=[w.data, more]) == 2 and "none of the mixes" in capsys.readouterr().err


@pytest.mark.parametrize("no,a,b", [(3, "x5_moe_p16", C5), (3, "x6_moe_p16", C5), (2, "f9_9b_p16", C9)])
def test_unequal_averages_of_the_real_siblings_refuse(tmp_path, no, a, b):
    """0.7 x5 + 0.3 x5c and 1.25 x5 - 0.25 x5c, from the records of the real trainings: a made-up MIX.txt is enough, no weights."""
    if not all((real(x) / "average_report.json").exists() for x in (a, b)):
        pytest.skip("not finished yet, or gone")
    runs = {"x6_moe_p16": B}.get(a, [a])
    for x, ok in ((0.5, 1), (0.7, 0), (0.3, 0), (1.25, 0), (-0.25, 0), (0.51, 0)):
        d = tmp_path / f"m{x}"
        put(d / "MIX.txt", f"{d.name} = {real(b)} + {x} * ({real(a)} - {real(b)})\n{{}}\n")
        s = statement(a, {b: float(1 - F(str(x))), a: x}, ["v97b", "v98c"], [*runs, b])
        s["export"]["dir"] = str(d)
        if ok:
            assert g.origin_check(g.TRACKS[no], s)["data_and_logs_checked"]
        else:
            with pytest.raises(g.Refused, match="none of the mixes of reading 11"):
                g.origin_check(g.TRACKS[no], s)


# the averages of this round by their names: track, {model: weight} as mixg.py is called (base first), what each training started from and its data; other: also with other weights
NAMED = {"x5x5c": (3, {C5: 0.5, "x5_moe_p16": 0.5}, 0), "x6x5c": (3, {C5: 0.5, "x6_moe_p16": 0.5}, 0), "x5x6h": (3, {"x5_moe_p16": 0.5, "x6_moe_p16": 0.5}, 1), "f9f9c": (2, {C9: 0.5, "f9_9b_p16": 0.5}, 0),
         "f10f9c": (2, {C9: 0.5, "f10_9b_p16": 0.5}, 0), "x5cd": (3, {"x5x5c": TWO3, D5: THIRD}, 0), "f9cd": (2, {"f9f9c": TWO3, D9: THIRD}, 0),
         "x5x6x5c": (3, {"x5x5c": TWO3, "x6_moe_p16": THIRD}, 0)}
BORN = {"x5_moe_p16": ("X3", "v97b"), C5: ("X3", "v98c"), D5: ("X3", "v98c"), "x6_moe_p16": ("x5_moe_p16", "v98c"), "f9_9b_p16": ("rc5", "v97b"), C9: ("rc5", "v98c"), D9: ("rc5", "v98c"), "f10_9b_p16": ("f9_9b_p16", "v98c")}


@pytest.mark.parametrize("name", NAMED)
def test_the_averages_of_this_round_by_name(tmp_path, name):
    """The real records of the trainings where they exist; for the others (still training, or deleted) the records that run97.sh and avg97.py leave, made up. No weights are read."""
    no, parts, line = NAMED[name]
    logs, data = {}, {}

    def training(m):
        start, d = BORN[m]
        start = training(start) if start in BORN else real(start)
        file, run = f"/home/prachh/work/mmbu/sft/{d}/full.jsonl", L24 / "run97" / m
        if not all((run / x).exists() for x in ("export/average_report.json", "env.first", "log")):
            run = tmp_path / m
            put(run / "env.first", f"RUN={m}\nSTART={start}\nDATA={file}\nDATA_SHA={DATA_SHA[d]}\nSTEPS=1\n"), put(run / "log", "2026-12-25T18:46:23+01:00 swift exit 0\n")
            put(run / "ckpt/v0/args.json", {"model": str(start), "dataset": [file], "max_steps": 8, "resume_from_checkpoint": None})
            put(run / "export/average_report.json", {"start": str(start), "snapshots": [str(run / f"snap/checkpoint-{k}") for k in (4, 5, 6, 7, 8)]})
        logs[m], data[d] = str(run / "log"), file
        return run / "export"

    def mix(m, w):
        a, b = (mix(x, NAMED[x][1]) if x in NAMED else training(x) for x in w)
        put(tmp_path / "models" / m / "MIX.txt", f"{m} = {a} + {list(w.values())[1]} * ({b} - {a})\n{{}}\n")
        said[m] = {str(a): list(w.values())[0], str(b): list(w.values())[1]}
        return tmp_path / "models" / m

    def attempt(m, w):
        d = mix(m, w)
        return g.origin_check(g.TRACKS[no], {"kind": "blend", "export": {"dir": str(d)}, "start": [{"name": x, "dir": x, "weight": y} for x, y in said[m].items()],
                                             "data": [{"file": f, "sha256": DATA_SHA[k], "rows": 1} for k, f in data.items()], "training": [{"log": x} for x in logs.values()]})
    said = {}
    o = attempt(name, parts)
    want = 0.5 if 0.5 in parts.values() else 1 / 3
    assert len(o["weights"]) == (3 if want < 0.5 else 2) and all(abs(float(x) - want) < 1e-12 for x in o["weights"].values()) and o["data_and_logs_checked"]
    a, b = parts
    for x in (0.7, 0.3, 1.25, -0.25, 0.34 if want < 0.5 else 0.51):
        if line and 0 <= x <= 1.25:                                          # x6 was trained from x5: any step from 0 to 125% is one along the line
            attempt(name, {a: float(1 - F(str(x))), b: x})
        else:
            with pytest.raises(g.Refused, match="none of the mixes of reading 11"):
                attempt(name, {a: float(1 - F(str(x))), b: x})


def test_the_copies_of_the_vocabulary_calculation_are_the_real_one():
    """README's commands name copies that no script writes again."""
    f, old = L24 / "gate/vocab_check_67067.json", L24 / "vocab/onepct/vocab_check.json"
    k, keep = g.vocab_check(f)
    assert k["rows"] == len(keep) == 67_067 and k["items"] == 0.004867 and json.loads(f.read_text())["list_file"] == str(L24 / "gate/keep_67067.json") and str(f) in (HERE / "README.md").read_text()
    if old.is_file():
        assert {x: y for x, y in g.vocab_check(old)[0].items() if x not in ("file", "sha256")} == {x: y for x, y in k.items() if x not in ("file", "sha256")}


# --- quarantined folders --------------------------------------------------------------------------------------------------------------------------------------------------------
WATCH, OPENED = [], []


def _see(event, args):
    """Every file that Python opens and every folder that it lists below the watched folder."""
    if WATCH and event in ("open", "os.listdir", "os.scandir") and isinstance(args[0], (str, os.PathLike)) and (os.path.realpath(args[0]) + "/").startswith(WATCH[0] + "/"):
        OPENED.append(str(args[0]))


sys.addaudithook(_see)


@pytest.fixture
def closed(world, monkeypatch):
    """A made-up quarantined folder beside the world."""
    from data_engine import guard
    d = world.w / "closed"
    d.mkdir()
    monkeypatch.setitem(guard.rules(), "quarantined_paths", [str(d)])
    WATCH[:], OPENED[:] = [os.path.realpath(d)], []
    yield d
    WATCH.clear()


def test_the_watch_sees_what_is_opened(world, closed):
    put(closed / "a/b", "x"), OPENED.clear()
    (closed / "a/b").read_text(), list((closed / "a").iterdir()), (world.w / "link").symlink_to(closed / "a/b"), (world.w / "link").read_text()
    assert len(OPENED) == 3


@pytest.mark.parametrize("what,how", [(x, y) for x in ("data", "log", "start", "export", "package", "vocab-check", "its list", "out") for y in ("the path itself", "a link", "a link inside the folder")
                                      if y != "a link inside the folder" or x in ("start", "export", "package")])
def test_make_candidate_opens_nothing_in_a_quarantined_folder(world, closed, what, how, capsys):
    import shutil
    if what in ("vocab-check", "its list") and world.no == 2:
        world.vocab = world.pieces()                                         # Track 2 has none: the guard comes first all the same
    src = {"data": world.data, "log": world.log, "start": world.start, "export": world.exp, "package": world.pkg, "vocab-check": world.vocab, "its list": world.w / "vocab_list.json", "out": put(world.w / "x", "")}[what]
    dst = closed / "x"
    shutil.copytree(src, dst) if src.is_dir() else shutil.copy(src, dst)
    if how == "a link":
        (world.w / "link").symlink_to(dst)
        dst = world.w / "link"
    elif how == "a link inside the folder":
        (src / "config.json").unlink(), (src / "config.json").symlink_to(dst / "config.json")
        dst = src
    if what == "its list":
        dst = put(world.w / "check2.json", {**json.loads(world.vocab.read_text()), "list_file": str(dst)})
    OPENED.clear()
    kw = {{"its list": "vocab-check"}.get(what, what): f"old={dst}" if what == "start" else dst}
    assert world.make(kw.pop("out", world.w / "b.json"), **kw) == 2 and "is quarantined" in capsys.readouterr().err and OPENED == [] and not (world.w / "b.json").exists()


def test_no_step_opens_a_quarantined_file_that_pins_or_candidate_name(world, closed):
    import shutil
    c, steps = json.loads(world.cand.read_text()), (("check-pins",), ("begin",), ("runs", "--of", world.run), ("run-start", "--of", world.run, "--unit", "r1/m1", "--gpu", 0, "--gpu-mem", g.RUN_MEM, "--pid", 1),
                                                    ("pending", "--runs", world.run, "--out", world.w / "p"), ("plan",), ("report",), ("decide", "--phase", "prelook"), ("verify",), ("take-look",), ("decide", "--phase", "final"))
    f = closed / "cand.json"
    shutil.copy(world.cand, f), shutil.copytree(world.pkg, closed / "pkg"), shutil.copy(world.data, closed / "data")
    inside = [dict(package={**c["package"], "dir": str(closed / "pkg")}), dict(export={**c["export"], "dir": str(closed / "pkg")}), dict(start=[{**c["start"][0], "dir": str(closed / "pkg")}]),
              dict(data=[{**c["data"][0], "file": str(closed / "data")}]), dict(training=[{**c["training"][0], "log": str(closed / "data")}])]
    inside += [dict(vocab_check={**c["vocab_check"], "file": str(closed / "data")})] if world.no == 3 else []
    OPENED.clear()
    world.commit(**{f"T{world.no}_CANDIDATE": f"{sha(world.cand)}  {f}"})
    for a in steps:
        assert world.cmd(*a) == (0 if a == ("plan",) else 2) and OPENED == [], a
    for kw in inside:
        world.edit_candidate(**kw)
        for a in steps:
            assert world.cmd(*a) == (0 if a == ("plan",) else 2) and OPENED == [], (a, kw)
    world.commit(**{f"T{world.no}_CANDIDATE": f"{sha(world.cand)}  {world.cand}", "ITEMS_M1_P1": world.pins["ITEMS_M1_P1"]})
    world.score()
    assert world.cmd("pending", "--runs", world.run, "--out", closed / "p") == 2 and OPENED == [] and world.cmd("decide", "--phase", "prelook") == 0


def test_a_freeze_that_names_a_quarantined_package_opens_nothing(world, closed, capsys):
    import shutil
    shutil.copytree(world.tr.ref_package, closed / "ref")
    world.tr = g.TRACKS[world.no] = dataclasses.replace(world.tr, ref_package=closed / "ref")
    f = g.pin_file(world.pins, "REFERENCE_FREEZE")
    put(f, f.read_text().replace(json.loads(f.read_text())["packages"][f"track{world.no}"]["dir"], str(closed / "ref")))
    world.commit(REFERENCE_FREEZE=f"{sha(f)}  {f}")
    OPENED.clear()
    assert world.cmd("begin-reference") == 2 and "is quarantined" in capsys.readouterr().err and OPENED == []


def test_the_records_of_a_training_are_not_followed_into_a_quarantined_folder(world, closed, capsys):
    """The names in the records are paths as well."""
    import shutil
    d = shutil.copytree(world.exp, closed / "m")
    shutil.copy(world.data, closed / "data"), OPENED.clear()
    mix = world.mix("m", world.start, d, 1.25)
    assert world.make_mix(world.w / "b.json", mix, {world.start: -0.25, world.exp: 1.25}) == 2 and "is quarantined" in capsys.readouterr().err
    for f, old, new in ((world.w / "new/env.first", str(world.data), str(closed / "data")), (world.exp / "average_report.json", str(world.start), str(d))):
        text = f.read_text()
        put(f, text.replace(old, new))
        assert world.make(world.w / "b.json") == 2 and OPENED == []
        put(f, text)
    (world.w / "new/ckpt/v0/args.json").unlink(), (world.w / "new/ckpt/v0/args.json").symlink_to(closed / "data")
    assert world.make(world.w / "b.json") == 2 and "is quarantined" in capsys.readouterr().err and OPENED == []


def test_the_real_quarantined_folder_is_refused_by_name(world):
    """The folder's name comes from the denylist and only the name is used: nothing is opened."""
    from data_engine import guard
    q = guard.rules()["quarantined_paths"][0] + "/x"
    c = json.loads(world.cand.read_text())
    g.guard_paths(c)
    for kw in (dict(data=[{"file": q, "sha256": "0" * 64, "rows": 1}]), dict(start=[{"name": "a", "dir": q, "digest": "0" * 64}]), dict(package={**c["package"], "dir": q}),
               dict(export={**c["export"], "dir": q}), dict(training=[{**c["training"][0], "log": q}]), dict(vocab_check={"file": q})):
        with pytest.raises(g.Refused, match="is quarantined"):
            g.guard_paths({**c, **kw})


# --- the package ----------------------------------------------------------------------------------------------------------------------------------------------------------------
def edit_config(f, fn):
    c = json.loads(f.read_text())
    fn(c)
    put(f, c)


PACKAGE_FAULTS = {
    "code": (lambda w: put(w.pkg / "modeling.py", "x"), "files that"), "a working file": (lambda w: put(w.pkg / "trim_report.json", "{}"), "trim_report.json"),
    "yaml": (lambda w: spoil(w.pkg / "mmbu_eval.yaml"), "mmbu_eval.yaml is missing or not"), "template": (lambda w: spoil(w.pkg / "chat_template.jinja"), "chat_template.jinja"),
    "a setting": (lambda w: edit_config(w.pkg / "config.json", lambda c: c.update(rope=1)), "settings that differ"), "a text setting": (lambda w: edit_config(w.pkg / "config.json", lambda c: c["text_config"].update(x=1)), "text_config.x"),
    "generation": (lambda w: edit_config(w.pkg / "generation_config.json", lambda c: c.update(max_new_tokens=9)), "generation_config: max_new_tokens"),
    "vocabulary": (lambda w: edit_config(w.pkg / "config.json", lambda c: c["text_config"].update(vocab_size=5)), "the config says 5"),
    "layer types": (lambda w: edit_config(w.pkg / "config.json", lambda c: c["text_config"].update(layer_types=["full"] * w.tr.layers[0])), "layer types"),
    "no tokenizer": (lambda w: (w.pkg / "tokenizer.json").unlink(), "tokenizer.json is missing"), "a folder with code": (lambda w: put(w.pkg / "sub/modeling.py", "x"), "entries that are not files: sub"),
    "an empty folder": (lambda w: (w.pkg / "sub").mkdir(), "entries that are not files: sub"), "a link to a folder": (lambda w: (w.pkg / "sub").symlink_to(w.exp), "entries that are not files: sub"),
    "a chat template in the tokenizer's settings": (lambda w: edit_config(w.pkg / "tokenizer_config.json", lambda c: c.update(chat_template="x")), "tokenizer_config: chat_template"),
    "code for the tokenizer": (lambda w: edit_config(w.pkg / "tokenizer_config.json", lambda c: c.update(auto_map={"AutoTokenizer": "x.Y"})), "tokenizer_config: auto_map"),
    "another length": (lambda w: edit_config(w.pkg / "tokenizer_config.json", lambda c: c.update(model_max_length=9)), "tokenizer_config: model_max_length")}


@pytest.mark.parametrize("fn,why", PACKAGE_FAULTS.values(), ids=PACKAGE_FAULTS)
def test_a_package_that_is_not_like_the_uploaded_one_is_no_candidate(world, fn, why, capsys):
    fn(world)
    assert world.make(world.w / "b.json") == 2 and why in capsys.readouterr().err and not (world.w / "b.json").exists()


@pytest.mark.parametrize("how", ["folder", "link"])
def test_a_folder_that_appears_in_the_package_later_refuses_at_every_step(world, how):
    def add():
        (world.pkg / "sub").symlink_to(world.exp) if how == "link" else (world.pkg / "sub").mkdir()

    def remove():
        (world.pkg / "sub").unlink() if how == "link" else (world.pkg / "sub").rmdir()
    add()
    refuses(world, "entries that are not files: sub", "begin")
    remove(), world.score(), add()
    refuses(world, "entries that are not files: sub", "decide", "--phase", "prelook")
    remove()
    assert world.cmd("decide", "--phase", "prelook") == 0
    add()
    refuses(world, "entries that are not files: sub", "take-look")
    remove(), world.look(), add()
    refuses(world, "entries that are not files: sub", "decide", "--phase", "final")


# --- fewer vocabulary rows --------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kw,ok", [(dict(items=0.01, questions=0.01, answers=0.002), True), (dict(items=0.010001), False), (dict(items=0.012, questions=0.0074, answers=0.0034), False), (dict(items=0), True), (dict(items=1), False),
                                   (dict(items=0.3), False)])
def test_at_most_1_percent_of_the_items_may_be_written_with_other_word_pieces(world3, kw, ok, capsys):
    f = world3.pieces("other", **{f"share_{x}": y for x, y in kw.items()})
    assert world3.make(world3.w / "b.json", **{"vocab-check": f}) == (0 if ok else 2)
    k = json.loads(f.read_text())
    if not ok:
        assert f"{100 * k['share_items']:.2f}% of the items would be written with other word pieces" in capsys.readouterr().err
        return
    said = json.loads((world3.w / "b.json").read_text())["vocab_check"]
    assert said == {"file": str(f), "sha256": sha(f), "rows": 67_067, **{x: k[f"share_{x}"] for x in ("questions", "answers", "items")}}
    world3.edit_candidate(vocab_check=said)
    assert world3.prelook() == 0, world3.refused()
    line = f"other word pieces with 67,067 rows: {100 * said['items']:.2f}% of the items (at most 1%), {100 * said['questions']:.2f}% of the questions, {100 * said['answers']:.2f}% of the answers"
    assert line in (world3.dir() / "prelook.txt").read_text() and world3.rec("prelook")["candidate"]["vocab_check"] == said


def test_a_smaller_vocabulary_needs_a_calculation_about_its_own_rows(world3, capsys):
    w = world3

    def no(why, **kw):
        assert w.make(w.w / "b.json", **kw) == 2 and why in capsys.readouterr().err and not (w.w / "b.json").exists()
    no("no check of the word pieces is named", **{"vocab-check": None})
    no("is about 67,068 rows, the package has only 67,067", **{"vocab-check": w.pieces("more", 67_068)})
    no("is not a list of 67067 rows", **{"vocab-check": w.pieces("fewer", listed=67_066)})
    no("is not a list of 3 rows", **{"vocab-check": w.pieces("twice", 3, list_file=str(put(w.w / "l.json", [1, 2, 2])), list_sha256=sha(w.w / "l.json"))})
    no("is missing or not the one that", **{"vocab-check": w.pieces("changed", list_sha256="0" * 64)})
    for k in ("rows", "share_items", "share_questions", "share_answers", "list_file", "list_sha256"):
        x = json.loads(w.vocab.read_text())
        del x[k]
        no("each with one value", **{"vocab-check": put(w.w / "x.json", x)})
    no("each with one value", **{"vocab-check": w.pieces("two", items=0.004)})                         # share_items says 0.003
    for bad in (30, -0.1, True, "0.3%", None, [1]):                          # a percentage or no number is not a share
        no("vocab_check needs file, sha256, rows and the shares", **{"vocab-check": w.pieces("bad", share_questions=bad)})
    assert w.make(w.w / "both.json", **{"vocab-check": w.pieces("both", items=0.003, questions=0.0008, answers=0.0029)}) == 0           # the packaging's names beside ours
    assert w.make(w.w / "a.json", **{"vocab-check": w.pieces("less", 60_000)}) == 0                    # the package may keep more rows than the calculation
    for rows, ok in ((127_960, False), (127_961, True), (248_320, True)):                       # X3's own number of rows needs none
        model(3, w.pkg, rows, 40, T("2026-12-25T20:00"))
        assert w.make(w.w / f"r{rows}.json", **{"vocab-check": None}) == (0 if ok else 2)
    assert json.loads((w.w / "r127961.json").read_text())["vocab_check"] is None


def test_the_real_calculation_has_the_form_that_the_gate_reads():
    f = L24 / "vocab/onepct/vocab_check.json"
    if not f.is_file():
        pytest.skip("gone")
    k, keep = g.vocab_check(f)
    assert k["rows"] == len(keep) and 0 < k["items"] <= 0.01 and k["items"] >= max(k["questions"], k["answers"])


def test_the_calculation_must_stay_as_it_was(world3):
    world3.score()
    f, text = world3.vocab, world3.vocab.read_text()
    put(f, text.replace("0.003,", "0.004,"))
    refuses(world3, "is not as the candidate file says", "decide", "--phase", "prelook")
    put(f, text)
    keep = (world3.w / "vocab_list.json").read_text()
    put(world3.w / "vocab_list.json", list(range(1, 67_068)))
    refuses(world3, "is missing or not the one that", "decide", "--phase", "prelook")
    put(world3.w / "vocab_list.json", keep)
    world3.edit_candidate(vocab_check=None)
    refuses(world3, "changed since the scoring began: the candidate file", "decide", "--phase", "prelook")


@pytest.mark.parametrize("rows", [67_067, 127_961, 248_319, 248_321])
def test_track_2_keeps_every_vocabulary_row(world2, rows, capsys):
    model(2, world2.pkg, rows, 32, T("2026-12-25T20:00"))
    for check in (None, world2.pieces(rows=min(rows, 67_067))):
        assert world2.make(world2.w / "b.json", **{"vocab-check": check}) == 2 and "Track 2 keeps the 248,320 of rc5" in capsys.readouterr().err


@pytest.mark.parametrize("layers,ok", [(40, True), (36, True), (32, True), (28, True), (24, False), (38, False)])
def test_track_3_may_leave_out_windows_of_four_layers(world3, layers, ok, capsys):
    model(3, world3.pkg, 67_067, layers, T("2026-12-25T20:00"))
    assert world3.make(world3.w / "b.json") == (0 if ok else 2)
    if ok:
        c = json.loads((world3.w / "b.json").read_text())
        # 4 of 72 experts are active; a layer's experts and its router are left out
        assert c["layers"] == layers and c["P"]["active"] == 2_640_758_128 - (40 - layers) * (4 * 3 * 1024 * 1024 + 72 * 2048)


def test_tensors_must_be_those_of_the_uploaded_package(world, capsys):
    h = g.mg.tensors(world.pkg)
    shapes = {k: x["shape"] for k, x in h.items()}
    k = next(x for x in shapes if "layers.3." in x)
    for change, why in (({k: None}, "missing"), ({"model.more.weight": [3]}, "does not have"), ({k: [*shapes[k][:-1], shapes[k][-1] + 1]}, "another type or shape"), ({"mtp.x": [3]}, "does not have")):
        tensors_file(world.pkg / W0, {n: s for n, s in {**shapes, **change}.items() if s})
        assert world.make(world.w / "b.json") == 2 and why in capsys.readouterr().err
    tensors_file(world.pkg / W0, shapes, dtype="F32")
    assert world.make(world.w / "b.json") == 2 and "another type or shape" in capsys.readouterr().err


def test_the_size_limits_of_track_3(world3, monkeypatch, capsys):
    monkeypatch.setattr(mg, "MOE_CAP_ACTIVE", 2_640_758_128), monkeypatch.setattr(mg, "MOE_CAP_TOTAL", 11_197_138_288)
    assert world3.make(world3.w / "b.json") == 0
    monkeypatch.setattr(mg, "MOE_CAP_ACTIVE", 2_640_758_127)
    assert world3.make(world3.w / "c.json") == 2 and "over the size limits" in capsys.readouterr().err


def small(path, vocab, body=b"\1\2\3\4", swap=False):
    """Real little weights: vocab = the row bytes of both vocabulary tables."""
    a, b = b"".join(x for x, _ in vocab), b"".join(y for _, y in vocab)
    T_, raw, at = {}, a + b + body, 0
    for n, shape, x in (("model.language_model.embed_tokens.weight", [len(vocab), 2], a), ("lm_head.weight", [len(vocab), 2], b), ("w", [2], body)):
        T_[n] = {"dtype": "BF16", "shape": shape, "data_offsets": [at, at + len(x)]}
        at += len(x)
    h = json.dumps(T_).encode()
    path.mkdir(parents=True, exist_ok=True)
    (path / W0).write_bytes(struct.pack("<Q", len(h)) + h + raw)
    return path


def test_the_scoring_opens_only_for_a_package_with_the_exports_weights(world, monkeypatch):
    def differ(p, e, keep):
        assert (p, e) == (world.pkg, world.exp) and keep == (list(range(67_067)) if world.no == 3 else None)
        raise g.Refused("the package is not the export")
    monkeypatch.setattr(g, "same_model", differ)
    refuses(world, "the package is not the export", "begin")
    assert world.make(world.w / "b.json") == 2 and not (world.w / "b.json").exists()


def test_a_question_id_that_occurs_twice_refuses():
    rows = [region("a", "d"), region("b", "d")]
    assert g.once(rows, {"c": {("a", 0): 1, ("b", 0): 0}}, "x") == {"a": 1, "b": 0}
    with pytest.raises(g.Refused, match="occurs twice"):
        g.once([rows[0]] * 2, {"c": {("a", 0): 1, ("a", 1): 0}}, "x")


def test_the_package_holds_the_exports_weights_and_only_rows_of_its_vocabulary(tmp_path):
    rows = [(bytes([i] * 4), bytes([i + 100] * 4)) for i in range(6)]
    e = small(tmp_path / "e", rows)
    p = small(tmp_path / "p", [rows[4], rows[1]])
    assert g.same_model(p, e) == {"tensors_equal": 1, "vocabulary_rows_found_in_export": 2, "rows_of_the_checked_list": 0}
    assert g.same_model(p, e, [1, 4])["rows_of_the_checked_list"] == 2 and g.same_model(p, e, [4])["rows_of_the_checked_list"] == 1         # the package may keep more
    for keep, n in (([1, 3], 1), ([0, 1, 2], 2), ([1, 6], 1), ([-1, 4], 1)):                            # a listed row that the package dropped, or that the export never had
        with pytest.raises(g.Refused, match=f"{n} of the {len(keep)} vocabulary rows that the check of the word pieces is about are not in the package"):
            g.same_model(p, e, keep)
    for name, vocab, body, why in (("body", rows[:2], b"\1\2\3\5", "bytes differ"), ("row", [rows[0], (b"xxxx", rows[1][1])], b"\1\2\3\4", "1 vocabulary rows"), ("mixed", [(rows[0][0], rows[1][1])], b"\1\2\3\4", "1 vocabulary rows")):
        with pytest.raises(g.Refused, match=why):                             # mixed: a row of one table beside another word's row of the other
            g.same_model(small(tmp_path / name, vocab, body), e)


# --- the order of the steps, one look -----------------------------------------------------------------------------------------------------------------------------------------------
def test_steps_out_of_order_refuse(world):
    refuses(world, "never began", "decide", "--phase", "prelook")
    refuses(world, "no authorized look", "verify")
    refuses(world, "no authorized look", "take-look")
    refuses(world, "no authorized look", "decide", "--phase", "final")
    for a in (("report",), ("pending", "--runs", world.run, "--out", world.w / "x")):
        assert world.cmd(*a) == 2
    for old in ("r1/official_v1cu_f/preds.jsonl", "official_v1cu_f/preds.jsonl"):
        f = put(world.w / "eval_l24" / world.run / old, "{}")
        refuses(world, f"answers exist before the runs of {world.run} were opened", "begin")
        f.unlink(), f.parent.rmdir()
        put(world.w / "eval_l24" / world.ref.name / old, "{}")
        assert world.cmd("begin-reference") == 2
        (world.w / "eval_l24" / world.ref.name / old).unlink(), (world.w / "eval_l24" / world.ref.name / old).parent.rmdir()
    assert world.prelook() == 0, world.refused()
    refuses(world, "is decided once", "decide", "--phase", "prelook")
    refuses(world, "LOOK is missing", "decide", "--phase", "final")
    assert not g.lock_file(world.tr).exists()


def test_no_look_after_a_missed_bar(world):
    assert world.prelook({"m1": 0}) == 10
    for a in (("verify",), ("take-look",), ("decide", "--phase", "final")):
        refuses(world, "no authorized look (prelook: NOT_PASSED)", *a)
    assert not g.lock_file(world.tr).exists()


def test_the_look_is_taken_once_and_never_again(world):
    assert world.prelook() == 0 and world.cmd("verify") == 0 and not g.lock_file(world.tr).exists()
    world.look()
    lock = json.loads(g.lock_file(world.tr).read_text())
    assert (lock["X"], lock["prelook_sha256"], oct(g.lock_file(world.tr).stat().st_mode)[-3:]) == (world.run, sha(world.dir() / "prelook.json"), "400")
    refuses(world, "never a second", "take-look")
    assert world.final() == 0, world.refused()
    for a in (("take-look",), ("verify",)):
        refuses(world, "is decided already", *a)
    refuses(world, "is decided once", "decide", "--phase", "final")
    # nor by another candidate of the track
    world.another(f"l24_t{world.no}_second")
    world.score({"cell": 100})
    refuses(world, "there is one look per track, never a second", "decide", "--phase", "prelook")


@pytest.mark.parametrize("trace", ["lock", "score file", "log", "line of the job", "line of another caller"])
def test_any_trace_of_a_look_refuses_another(world, trace):
    assert world.prelook() == 0
    t = T("2026-12-26T11:00")
    {"lock": lambda: put(g.lock_file(world.tr), "{}"), "score file": lambda: put(v.DEV_SCORES / f"{world.run}{v.DEV_TAG}.json", "{}"), "log": lambda: put(v.LOGS / f"eval_dev_{world.run}@x.log", ""),
     "line of the job": lambda: world.line(t, f"MOE-DEV-LOOK-START cand=T{world.no} run=x prelook_sha256=y"),
     "line of another caller": lambda: world.line(t, f"infer run=l24_t{world.no}_other@cf3445ebef35", "somebody")}[trace]()
    refuses(world, "there is one look per track, never a second", "take-look")
    refuses(world, "there is one look per track, never a second", "verify")


def scorers(world, run, at):
    """What the pinned scorer writes when it opens a run's folder."""
    world.line(T(at), f"/made/up/runs/{run}{v.DEV_TAG}/p1.jsonl", g.DEV_SCORER)


OTHER_LOOKS = {"the scorer opens another run": lambda w, at: scorers(w, "x5_moe_p16", at), "a job of an earlier round": lambda w, at: w.line(T(at), "MOE-DEV-LOOK-START cand=X3 run=x5_moe_p16 prelook_sha256=y", "tools/x3/score_x3.sh"),
               "only an end": lambda w, at: w.line(T(at), "MOE-DEV-LOOK-END cand=X run=y rc=0", "somebody"), "a name that only holds ours": lambda w, at: scorers(w, f"xl24_t{w.no}_new", at)}


@pytest.mark.parametrize("fn", OTHER_LOOKS.values(), ids=OTHER_LOOKS)
def test_a_dev_look_of_this_round_under_any_other_name_stops_everything(world, fn):
    fn(world, "2026-12-24T18:09:59")                                         # before the round began: X3's own look, for example
    assert world.prelook() == 0, world.refused()
    log = world.w / "logs/dev_access.log"
    clean = log.read_text()
    fn(world, "2026-12-26T10:30")
    refuses(world, "there is one look per track, never a second", "verify")
    refuses(world, "there is one look per track, never a second", "take-look")
    assert not g.lock_file(world.tr).exists()
    log.write_text(clean)
    world.look()
    clean = log.read_text()
    for at in ("2026-12-26T12:00:20", "2026-12-26T12:03"):                    # inside the look's time and after it
        fn(world, at)
        refuses(world, "names another dev look of this round", "decide", "--phase", "final")
        log.write_text(clean)
    assert world.final() == 0, world.refused()


def test_the_looks_own_lines_are_not_another_look(world):
    assert world.prelook() == 0
    scorers(world, f"l24_t{5 - world.no}_new", "2026-12-26T11:00")               # the other track's own look
    refuses(world, "there is one look per track, never a second", "take-look")         # but only if that track's lock file says so
    put(world.w / "eval_l24/gate" / f"T{5 - world.no}" / "LOOK", {"X": f"l24_t{5 - world.no}_new"})
    world.look()
    scorers(world, world.run, "2026-12-26T12:00:10")
    world.line(T("2026-12-26T12:00:20"), "/made/up/images/1.png", g.DEV_SCORER)     # the scorer's lines on images name no run
    assert world.final() == 0, world.refused()
    text = (world.dir() / "final.txt").read_text()
    assert world.rec("final")["other_dev_accesses_of_this_round"] == {g.DEV_SCORER: 1} and f"since the round began: {g.DEV_SCORER} 1\n" in text        # the other track's


def test_the_look_belongs_to_the_candidate_of_the_job(world, capsys):
    """Another candidate is pinned while the job waits for a GPU: the job's own run is not what PINS.txt names now."""
    assert world.prelook() == 0
    with pytest.raises(SystemExit):
        g.main(["--track", str(world.no), "take-look"])                       # the job must say which run it wants to look at
    assert g.main(["--track", str(world.no), "take-look", "--run", f"l24_t{world.no}_other"]) == 2 and f"PINS.txt now names {world.run}: no look" in capsys.readouterr().err
    assert not g.lock_file(world.tr).exists() and world.cmd("take-look") == 0


def test_the_other_tracks_look_is_not_this_ones(world):
    assert world.prelook() == 0
    put(world.w / "eval_l24/gate" / f"T{5 - world.no}" / "LOOK", {"X": f"l24_t{5 - world.no}_new"})
    log = world.w / "logs/dev_access.log"
    clean = log.read_text()
    for run in (f"l24_t{5 - world.no}_byhand", f"l24_t{5 - world.no}_new l24_t{5 - world.no}_byhand"):          # the other track's prefix does not make a look its own
        world.line(T("2026-12-26T11:00"), f"MOE-DEV-LOOK-START cand=T{5 - world.no} run={run} prelook_sha256=y")
        refuses(world, "there is one look per track, never a second", "take-look")
        log.write_text(clean)
    world.line(T("2026-12-26T11:00"), f"MOE-DEV-LOOK-START cand=T{5 - world.no} run=l24_t{5 - world.no}_new prelook_sha256=y")
    assert world.cmd("take-look") == 0, world.refused()


def test_a_look_that_broke_off_is_never_repeated_or_decided(world):
    assert world.prelook() == 0
    f = world.look(end=False)
    f.unlink()
    refuses(world, "no score file of the look", "decide", "--phase", "final")
    refuses(world, "never a second", "take-look")
    world.t = T("2026-12-27T08:01")
    assert world.final() == 10
    r = world.rec("final")
    assert (r["status"], r["look_begun"]) == ("ABANDONED", True) and "dev" not in r


def broken(w, how):
    if how == "exit code":
        w.look(rc=1)
    elif how == "no end":
        w.look(end=False)
    elif how == "two starts":
        w.look(), w.line(T("2026-12-26T12:02"), f"MOE-DEV-LOOK-START cand=T{w.no} run={w.run} prelook_sha256=x")
    elif how == "another authorization":
        w.look()
        f = w.w / "logs/dev_access.log"
        f.write_text(f.read_text().replace(sha(w.dir() / "prelook.json"), "0" * 64))
    elif how == "score file changed":
        spoil(w.look())
    elif how == "score file older":
        os.utime(w.look(), (T("2026-12-26T11:58").timestamp(),) * 2)
    elif how == "somebody else's access":
        w.look(), w.line(T("2026-12-26T12:03"), f"score run={w.run}{v.DEV_TAG}", "somebody")
    elif how == "another candidate inside":
        w.look(), w.line(T("2026-12-26T12:00:20"), f"infer run=l24_t{w.no}_other{v.DEV_TAG}", g.DEV_SCORER)
    elif how == "lock of another":
        w.look()
        f = g.lock_file(w.tr)
        os.chmod(f, 0o600)
        f.write_text(f.read_text().replace(w.run, f"l24_t{w.no}_x"))
    elif how == "begun too late":
        w.look(at="2026-12-26T19:57:59")
        f = w.w / "logs/dev_access.log"
        f.write_text(f.read_text().replace("T19:57:59", "T20:00:01"))


BROKEN = {"exit code": "do not name", "no end": "1 START and 0 END", "two starts": "2 START and 1 END", "another authorization": "do not name", "score file changed": "do not name", "score file older": "do not fit",
          "somebody else's access": "outside the one look", "another candidate inside": "outside the one look", "lock of another": "was taken by", "begun too late": "do not fit"}


@pytest.mark.parametrize("how", BROKEN)
def test_a_look_that_is_not_the_authorized_one_decides_nothing(world, how):
    assert world.prelook() == 0
    broken(world, how)
    refuses(world, BROKEN[how], "decide", "--phase", "final")


def test_the_scorers_own_lines_inside_the_look_are_its_own(world):
    assert world.prelook() == 0
    world.look()
    world.line(T("2026-12-26T12:00:10"), f"infer run={world.run}{v.DEV_TAG}", g.DEV_SCORER)
    world.line(T("2026-12-26T12:03"), "something else", "tools/x")
    assert world.final() == 0, world.refused()
    assert world.rec("final")["other_dev_accesses_of_this_round"] == {"tools/x": 1} and "other entries in logs/dev_access.log since the round began: tools/x 1\n" in (world.dir() / "final.txt").read_text()


SCORE_FAULTS = {"another run": (dict(run="other"), "run"), "the export, not the package": (dict(package="/x/export"), "model"), "another snapshot": (dict(dev_snapshot="x"), "dev_snapshot"),
                "another judge": (dict(field_judge_version={}), "field_judge_version"), "a side score": (dict(score_tag="x"), "score_tag"), "another C": (dict(base_score_C_source="pass2.exact"), "base_score_C_source")}


@pytest.mark.parametrize("kw,why", SCORE_FAULTS.values(), ids=SCORE_FAULTS)
def test_a_score_file_of_something_else_refuses(world, kw, why):
    assert world.prelook() == 0
    world.look(**kw)
    refuses(world, f"not the one of this package and this harness: {why}", "decide", "--phase", "final")


def test_the_dummy_score_file_of_a_dry_run_is_no_look(world):
    assert world.prelook() == 0
    world.look(**{v.og().DUMMY: True})
    refuses(world, "a dry run's dummy", "decide", "--phase", "final")


def test_answers_without_a_verdict_on_dev_refuse(world):
    assert world.prelook() == 0
    a = score_file(world.no)["pass1"]
    world.look(pass1={**a, "unjudged": 1})
    refuses(world, "answers without a verdict", "decide", "--phase", "final")


def test_the_cutoffs(world, monkeypatch):
    world.t = T("2026-12-26T20:00:01")
    refuses(world, "no candidate can take a look any more", "begin")
    assert world.prelook() == 0
    world.t = T("2026-12-26T20:00:01")
    refuses(world, "no look may begin any more", "take-look")
    assert world.final() == 10
    r = world.rec("final")
    assert (r["status"], r["look_begun"]) == ("ABANDONED", False) and "dev" not in r and "bars" not in r


@pytest.mark.parametrize("at,ok", [("2026-12-26T19:58:00", True), ("2026-12-26T19:58:01", False), ("2026-12-26T19:59:59", False)])
def test_the_look_is_given_until_two_minutes_before_the_cutoff(world, at, ok):
    """The job writes its START line after the lock, and final wants that line by 20:00."""
    assert world.prelook() == 0
    world.t = T(at)
    if not ok:
        refuses(world, "less than two minutes before it", "take-look")
        assert not g.lock_file(world.tr).exists() and world.cmd("verify") == 0
        return
    world.look(at=at)
    log = world.w / "logs/dev_access.log"
    log.write_text(log.read_text().replace("T19:58:00", "T19:59:00"))            # a slow start is still in time
    assert world.final() == 0, world.refused()


def test_a_prelook_after_the_cutoff_is_abandoned(world):
    world.score()
    world.t = T("2026-12-26T20:00:01")
    assert world.cmd("decide", "--phase", "prelook") == 10 and world.rec("prelook")["status"] == "ABANDONED" and "bars" not in world.rec("prelook")


def test_a_final_after_the_cutoff_reads_no_number(world, monkeypatch):
    assert world.prelook() == 0
    world.look()
    world.t = T("2026-12-27T08:00:01")
    monkeypatch.setattr(g, "look_numbers", lambda *a: pytest.fail("read"))
    assert world.final() == 10 and world.rec("final")["status"] == "ABANDONED" and "dev" not in world.rec("final")


def test_the_organizers_answers_are_read_for_track_3(world, monkeypatch):
    world.score()
    monkeypatch.setattr(mg, "designation", lambda *a: "DROPPED")
    if world.no == 2:
        assert world.cmd("decide", "--phase", "prelook") == 0
    else:
        refuses(world, "no longer allow", "decide", "--phase", "prelook")


# --- records -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_no_dev_number_on_the_screen_and_the_record_holds_everything(world, capsys):
    assert world.prelook() == 0
    world.look()
    capsys.readouterr()
    assert world.final() == 0
    out = capsys.readouterr()
    assert not re.search(r"0\.\d{3}", out.out + out.err) and "PASSED" in out.out
    r, text = world.rec("final"), (world.dir() / "final.txt").read_text()
    n = r["dev"]["candidate"]
    assert n["aggregate_sha256"] == sha(v.DEV_SCORES / f"{world.run}{v.DEV_TAG}.json") and n["n"] == 3107 and r["dev"][world.tr.ref]["base"] in (0.4575, 0.4696)
    assert r["prelook_sha256"] == sha(world.dir() / "prelook.json") and r["pins"] == {k: x for k, x in world.pins.items()} and r["gate"]["sha256"] == sha(HERE / "l24_gate.py")
    assert "## L-4." in r["rules"]["text"] and r["reading"] == g.READING and r["candidate"]["package"]["files"][W0] == sha(world.pkg / W0) and r["approval"]["words"] == YES["words"]
    assert text.count("\n") < 40 and "ask the user for the upload" in text and YES["words"] in text and "PASSED" in text
    p = world.rec("prelook")
    assert all({"candidate", "reference", "diff", "limit", "range95", "n"} <= set(b) for k, b in p["bars"].items() if k not in ("FORMAT", "DRY_RUNS")) and (world.dir() / "prelook.txt").read_text().count("\n") < 90
    assert all(sha(f) == h for s in p["predictions"].values() for x in s.values() for f, h in x.items())
    assert [{s: len(x) for s, x in p["predictions"][n].items()} for n in ("candidate", world.tr.ref)] == [{s: 9 if s == "m1" else 3 if s == "covcheck_v1" else 6 for s in g.SETS}] * 2
    assert all(oct((world.dir() / x).stat().st_mode)[-3:] == "400" for x in ("scoring.json", "prelook.json", "prelook.txt", "final.json", "final.txt"))


def test_a_lost_look_says_that_the_uploaded_model_stays(world):
    assert world.prelook() == 0
    world.look(malformed=6)
    assert world.final() == 10
    text = (world.dir() / "final.txt").read_text()
    assert f"{world.tr.ref} stays" in text and "No second look" in text and "ask the user" not in text


def test_a_crash_while_recording_leaves_no_decision(world, monkeypatch):
    world.score()
    real = g.write_once
    monkeypatch.setattr(g, "write_once", lambda p, t: real(p, t) if p.suffix == ".txt" else 1 / 0)
    assert world.cmd("decide", "--phase", "prelook") == 1 and world.rec("prelook") is None and (world.dir() / "prelook.txt").exists()
    monkeypatch.setattr(g, "write_once", real)
    assert world.cmd("decide", "--phase", "prelook") == 0


def test_what_may_be_corrected_between_the_scoring_and_the_authorization(world, monkeypatch):
    """The gate and the job, with a new check; the record then names both versions. After the authorization nothing."""
    world.score()
    first = world.pins["GATE_SHA256"]
    monkeypatch.setattr(g, "GATE_REL", str(put(world.w / "gate2.py", "corrected")))
    new = sha(world.w / "gate2.py")
    show = mg.git_show
    monkeypatch.setattr(mg, "git_show", lambda rev, rel: b"corrected" if rel == g.GATE_REL else show(rev, rel))
    world.commit(GATE_SHA256=new)
    world.commit(INDEPENDENT_CHECK=world.checked())
    assert world.cmd("decide", "--phase", "prelook") == 0, world.refused()
    r = world.rec("prelook")
    assert (r["scoring"]["gate_then"], r["pins"]["GATE_SHA256"]) == (first, new)
    world.commit(INDEPENDENT_CHECK=world.checked("a third one, 2026-12-26 10:30"))
    refuses(world, "changed since the look was authorized: INDEPENDENT_CHECK", "take-look")


def test_pins_that_a_scoring_holds_never_change(world):
    world.score()
    f = g.pin_file(world.pins, "ITEMS_M1_P1")
    spoil(f, b"\n")
    world.commit(ITEMS_M1_P1=f"{sha(f)}  {f}")
    refuses(world, "changed since the scoring began: ITEMS_M1_P1", "decide", "--phase", "prelook")


def test_an_error_in_a_reported_number_stops_nothing(world):
    """The earlier gates' own rule for the counting set cannot be used on this small tree: it is recorded as an error and decides nothing."""
    assert world.prelook() == 0
    o = world.rec("prelook")["older_readings"]
    assert "error" in o.pop("counting set M1 by the tolerant rule") and len(o) == 3 and all(x["decides_the_same"] is True for x in o.values())


def test_a_bar_that_the_older_reading_would_decide_differently_is_named(world):
    assert world.prelook({"ext5": 77, "ext6": 90}) == 10                      # ext5 alone misses its bar; both in one number would pass
    assert world.rec("prelook")["older_readings"]["ext5 and ext6 in one number"]["decides_the_same"] is False
    assert "DECIDES DIFFERENTLY" in (world.dir() / "prelook.txt").read_text()


def test_the_record_says_how_the_model_was_made(world):
    assert world.prelook() == 0
    r, text = world.rec("prelook"), (world.dir() / "prelook.txt").read_text()
    o = r["package"]["origin"]
    assert [s["kind"] for s in o["steps"]] == ["earlier", "training"] and o["weights"] == {str(world.exp): 1.0} and o["data_and_logs_checked"] is True
    assert f"its records say: new = {world.tr.ref} trained for 8 steps on data/full.jsonl until 2026-12-25T18:46:23+01:00, average of 5 snapshots\n" in text
    seen = {Path(f).name: x for f, x in o["steps"][1]["records"].items()}
    assert seen == {n: sha(world.w / "new" / f) for n, f in (("args.json", "ckpt/v0/args.json"), ("env.first", "env.first"), ("log", "log"), ("average_report.json", "export/average_report.json"))}
    reading = " ".join(g.READING.split())
    for words in ("at most 1% of the items", "(their ruling 3)", "neither a report nor a withdrawal", "two minutes before", "plain average of the five snapshots", "the smaller change from the uploaded model goes on",
                  "only the helper scripts scored", "This gate believes these records", "three runs of every set, nine of the counting set M1", "must hold in every single run", "A finished run is never made again",
                  "A verdict that the judge gave but that cannot be read counts as wrong", "with at most 0.25 of the original model"):
        assert words in reading, words


def test_status_and_plan(world, capsys):
    assert world.cmd("plan") == 0 and json.loads(capsys.readouterr().out.splitlines()[-1])["ingredients_final"] is False
    world.score()
    capsys.readouterr()
    assert world.cmd("plan") == 0 and json.loads(capsys.readouterr().out) == {"ingredients_final": True, "why": "", "XP": {"exists": True, "candidate": world.run}}
    assert g.main(["status"]) == 0
    out = capsys.readouterr().out
    assert f"Track {world.no} {world.run}: scoring begun" in out and "the one look is not begun" in out


def test_the_report_decides_nothing_and_can_be_repeated(world, capsys):
    world.score({"m1": 0})
    assert world.cmd("report") == 0 and "FAILED: COUNTING" in capsys.readouterr().out
    world.t += dt.timedelta(seconds=1)
    assert world.cmd("report") == 0 and len(list(world.dir().glob("own_*.json"))) == 2 and world.rec("prelook") is None


def test_the_command_line(world):
    for a in (["begin"], ["--track", "1", "begin"], ["--track", "3"], ["--track", "3", "decide", "--phase", "x"]):
        with pytest.raises(SystemExit) as e:
            g.main(a)
        assert e.value.code == 2
