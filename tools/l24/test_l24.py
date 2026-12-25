"""Tests of l24_gate.py on made-up data only: no model, no GPU, no dev file. The gate runs its real code on a small tree: 1,510 questions whose replies are
scored by the pinned harness, packages of header-only weights with the real shapes, made-up dry runs and a made-up look. Real are the rule text (git), the
records of X3's and rc5's gates (their dev numbers are the bars) and the functions of the X3, X2, MoE and V95 gates. Stored predictions: rehearse.py. The
scoring job: test_score_l24.py.

  cd <this checkout> && env -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= TMPDIR=/home/prachh/work/tmp \\
      uv run --project /home/prachh/v/mmbu-moe --no-sync python -m pytest -q -p no:cacheprovider tools/l24
"""
import dataclasses
import datetime as dt
import hashlib
import importlib.util
import json
import os
import re
import struct
import sys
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


def replies(s, n, right, spoiled={}, cut={}, grader={}):
    """The first right[group] questions of each group are answered right; the last ones are spoiled, cut off or directed at a grader."""
    out = []
    for k, (s_, n_, kind, many, _) in GROUPS.items():
        if (s_, n_) == (s, n):
            for j, r in enumerate(group_rows(k)):
                back = many - j
                out.append({"id": r["id"], "raw": reply(kind, j < right[k], back <= spoiled.get(k, 0), back <= grader.get(k, 0)), "n_tokens": 3,
                            "truncated": back <= cut.get(k, 0), "opened_think": False})
    return "".join(json.dumps(x) + "\n" for x in out)


def side(root, right, at, only=None, **kw):
    """The prediction folders of a run."""
    for s in only or g.SETS:
        for n, f in enumerate(g.pred_files(root, s), 1):
            if f is not None:
                put(f, replies(s, n, right, **kw), at)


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
    for n in ("tokenizer.json", "tokenizer_config.json", "model.safetensors.index.json", *(("README.md", "LICENSE") if texts else ())):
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
    """An uploaded model and a new one with its export, start model, data and log; every place of the gate points into tmp."""

    def __init__(self, mp, w, no):
        self.mp, self.w, self.no, self.t, self.run = mp, w, no, T("2026-12-26T08:00"), RUN[no]
        self.tr = g.TRACKS[no] = dataclasses.replace(g.TRACKS[no], ref_package=w / "release" / g.TRACKS[no].ref)
        for m, kv in ((g, dict(ROOT=w / "eval_l24", PINS_REL=str(w / "PINS.txt"), now=lambda: self.t, code_problems=lambda: [], history_pairs=lambda: [self.pair],
                               REF_ROOT={**g.REF_ROOT, no: {s: w / "old" for s in g.SETS}}, same_model=lambda p, e: {"tensors_equal": 9},
                               load_items=lambda pins: {s: tuple(v.jsonl(g.pin_file(pins, k)) if (k := f"ITEMS_{s.upper()}_P{i}") in pins else None for i in (1, 2)) for s in g.SETS})),
                      (mg, dict(MOE=mg.MOE, GATE_DIR=mg.GATE_DIR, JUDGE_DIR=mg.JUDGE_DIR)),
                      (v, dict(LOGS=w / "logs", DEV_SCORES=w / "logs/dev_scores", DEV_ACCESS_LOG=w / "logs/dev_access.log", BOOT=50,
                               proxy_ids=lambda *a: ([r["id"] for r in rows_of("unseen_v92", 1)[10:]], [], {})))):        # the real one reads 25 s of files
            for n, x in kv.items():
                mp.setattr(m, n, x)
        put(w / "logs/dev_access.log", "2026-12-23T19:46:00\ttools/x3/score_x3.sh\tMOE-DEV-LOOK-START cand=X3 run=sft_t3_q36moe72_v96a_k4_x3 x\n")
        files = {f"ITEMS_{s.upper()}_P{i}": put(w / "msv" / f, "".join(json.dumps(r) + "\n" for r in rows_of(s, i)))
                 for s, x in g.SETS.items() for i, f in enumerate(x.filtered, 1) if f}
        side(w / "old", OLD, T("2026-12-24T01:00"))
        model(no, self.tr.ref_package, *SHAPE[no], T("2026-12-23T19:00"))
        files |= {f"{self.tr.ref.upper()}_{s.upper()}_P{i}": f for s in g.SETS for i, f in enumerate(g.pred_files(w / "old", s), 1) if f is not None}
        files |= {f"{self.tr.ref.upper()}_PACKAGE_{k}": self.tr.ref_package / f for k, f in g.SMALL_FILES.items()}
        mp.setattr(g, "FIXED_FILES", {**g.FIXED_FILES, **files})
        q = v.mods()["judge_prompt"](region("x", "x"), v.mods()["parse_pass1"](reply(region, False), v.mods()["key"], False))
        self.pair = put(w / "judge/pending.jsonl", json.dumps({"id": "1", "prompt": q}) + "\n"), put(w / "judge/verdicts.jsonl", '{"id": "1", "verdict": 0}\n')
        # the new model
        self.pkg, self.exp, self.start = w / "pkg", w / "export", w / "start"
        model(no, self.pkg, 67_067 if no == 3 else 248_320, SHAPE[no][1], T("2026-12-25T20:00"))
        for d in (self.exp, self.start):
            model(no, d, 248_320, SHAPE[no][1], T("2026-12-25T19:00"), texts=False)
        self.data = put(w / "data/full.jsonl", "{}\n" * 3)
        self.log = put(w / "train/log", "2026-12-25T01:00:00+01:00 start\n2026-12-25T18:46:23+01:00 swift exit 0\n2026-12-25T18:50:00+01:00 DONE\n")
        self.git()
        self.pins = {**{k: g.TO_FILL for k in g.SPECS}, **g.fixed_values(), **{k: f"{sha(f)}  {f}" for k, f in g.FIXED_FILES.items() if g._who(k) in (None, no)},
                     "RULES_TEXT_SHA256": v.sha256_text(g.rule_text(g.MAIN_REF)), "RULES_COMMIT": APPROVAL, "GATE_SHA256": sha(g.REPO / g.GATE_REL), "SCORE_JOB_SHA256": sha(g.REPO / g.JOB_REL)}
        self.pins["INDEPENDENT_CHECK"] = "made up, of " + " ".join(self.pins[k] for k in ("GATE_SHA256", "SCORE_JOB_SHA256", "RULES_TEXT_SHA256"))
        self.commit()
        self.cand = w / "cand.json"
        assert self.make(self.cand) == 0
        self.commit(**{f"T{no}_CANDIDATE": f"{sha(self.cand)}  {self.cand}"})

    # --- commits
    def git(self):
        real_show, real_git = mg.git_show, mg.git
        base = real_show(g.MAIN_REF, g.RULES_DOC).decode().split("\n## Approval")[0]
        self.status, self.lines, self.main = "**Status: APPROVED by the user.**", ["- L24-GATE: " + json.dumps(YES)], None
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
        return g.main(["--track", str(self.no), *(["--before-approval"] if early else []), *map(str, a)])

    def make(self, out, **kw):
        a = {"run": self.run, "what": "a test model", "choice": "the only one", "start": f"old={self.start}", "data": self.data, "log": self.log, "export": self.exp, "package": self.pkg, "out": out, **kw}
        return self.cmd("make-candidate", *(y for k, x in a.items() if x is not None for z in (x if isinstance(x, list) else [x]) for y in (f"--{k}", z)))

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

    def score(self, right={}, early=False, **kw):
        """begin at 09:00, the predictions at 09:20, the dry runs at 09:30."""
        self.t = T("2026-12-26T09:00")
        assert self.cmd("begin", early=early) == 0, self.refused()
        side(self.w / "eval_l24" / self.run, {**NEW, **right}, T("2026-12-26T09:20"), **kw)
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
                  "a step of up to 125% from a model's start is also allowed as a candidate, under the same bars and the same single look",
                  "Further rounds** are allowed until Sat Dec 26 12:00: other training rows from approved datasets, another start among our own models, or an average or partial step (85%)", "training ends Sat Dec 26 12:00; looks by Sat Dec 26 20:00; frozen and independently checked by Sun "
                  "Dec 27 08:00; private upload by Sun Dec 27 12:00", "No second look"):
        assert words in t, words
    both = {"MSV_ID_P1": -1, "MSV_ID_P2": -1, "EXT5": -2, "EXT6": -2, "COUNTING": -3, "BOXES": -2, "CELL": 20, "NEIGHBOUR": -5}
    assert g.TRACKS[3].limits == {**both, "EXT7": -3, "PROXY": -1} and g.TRACKS[2].limits == {**both, "PROXY": F(-3, 2)}
    assert (str(g.S_NC_MARGIN), g.MAX_CUT, g.MAX_MALFORMED, g.MAX_S_PER_Q, mg.X7_MAX_S_PER_Q, mg.X7_VLLM, g.TIE, g.CLOSE, g.WEIGHTS) == \
        ("0.0157", 5, 5, 10, 10, "0.32.0", F(3, 1000), F(3, 200), (F(-1, 4), F(5, 4)))
    assert (mg.MOE_CAP_ACTIVE, mg.MOE_CAP_TOTAL, g.TRACKS[3].layers, g.TRACKS[2].layers) == (4_000_000_000, 12_000_000_000, (40, 36, 32, 28), (32,))
    assert [mg.iso(x) for x in (g.TRAINED_BY, g.LOOK_BY, g.FROZEN_BY, g.UPLOAD_BY)] == [f"2026-12-{x}:00:00+01:00" for x in ("26T12", "26T20", "27T08", "27T12")]
    assert g.CHANCE == ("firat_lumbar_mri_stenosis_grade", "garden_femoral_neck_ct")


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
                      (("rev-parse", "registry-v1:train/rewards.py"), (0, "1" * 40), "train/rewards.py is blob")):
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
    assert g.format_bar({"msv_id": {"pass1": one, "pass2": two}})["passed"] is ok
    assert g.format_bar({"msv_id": {"pass1": {**one, "parsed": 1000}, "pass2": two}, "m1": {"pass1": {**one, "parsed": 2 * parsed - 1000}}})["passed"] is ok        # over all sets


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
    """Another candidate of the track that this gate has scored."""
    keep, run = world.pins[f"T{world.no}_CANDIDATE"], world.run
    world.run = name
    world.edit_candidate(run=name)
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
PLACES = [((0.5015, 0.4, 0.4), "tie"), ((0.501501, 0.4, 0.4), "higher"), ((0.4985, 0.4, 0.4), "lower"), ((0.49851, 0.4, 0.4), "tie"),                  # 0.3% of E
          ((0.5149, 0.43, 0.41), "higher"), ((0.5149, 0.43, 0.4), "tie: c"), ((0.5149, 0.43, 0.39), "tie: c"), ((0.515, 0.43, 0.39), "higher"),       # 1.5 points
          ((0.5149, 0.4, 0.39), "higher"), ((0.5149, 0.39, 0.39), "higher"), ((0.5149, 0.39, 0.41), "higher"),                     # c is not what makes E higher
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
    assert world.rec("prelook")["others"][0]["place"] == "tie: c" and "its order in c does not hold by dataset" in (world.dir() / "prelook.txt").read_text()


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
    world.run += "b"
    world.edit_candidate(run=world.run)
    assert world.prelook() == 0 and world.cmd("withdraw", "--run", world.run, "--why", "y") == 0
    refuses(world, "was withdrawn: y", "take-look")
    assert not g.lock_file(world.tr).exists()


# --- verdicts ---------------------------------------------------------------------------------------------------------------------------------------
def test_a_missing_verdict_refuses_and_the_job_is_told_which(world, capsys):
    world.pair[0].write_text('{"id": "1", "prompt": "another"}\n')
    world.score()
    refuses(world, "need a judge verdict that no judged pair holds", "decide", "--phase", "prelook")
    capsys.readouterr()
    out = world.w / "eval_l24/judge" / f"T{world.no}" / "S_1/pending.jsonl"
    assert world.cmd("pending", "--runs", world.run, "--out", out) == 0 and json.loads(capsys.readouterr().out)["pending"] == 1        # the same prompt from every set, once
    q = json.loads(out.read_text())
    put(out.with_name("verdicts.jsonl"), json.dumps({"id": q["id"], "verdict": 0}) + "\n")
    assert world.cmd("pending", "--runs", world.run, "--out", world.w / "x.jsonl") == 0 and json.loads(capsys.readouterr().out)["pending"] == 0
    assert world.cmd("decide", "--phase", "prelook") == 0 and len(world.rec("prelook")["judge_pairs"]["of_this_job"]) == 1


@pytest.mark.parametrize("who", ["new", "old"])
def test_a_missing_verdict_of_either_model_refuses(world, who):
    world.score()
    f = g.pred_files(world.w / "old" if who == "old" else world.w / "eval_l24" / world.run, "covcheck_v1")[0]
    text = f.read_text().replace('\\"no\\"', '\\"maybe\\"', 1)
    put(f, text, T("2026-12-26T09:20"))
    if who == "old":
        world.commit(**{f"{world.tr.ref.upper()}_COVCHECK_V1_P1": f"{sha(f)}  {f}"})
        world.dir().joinpath("scoring.json").unlink()                         # the pin changed: begin again
        for d in (world.w / "eval_l24" / world.run).glob("official_*"):
            d.rename(world.w / d.name)
        assert world.cmd("begin") == 0
        for d in world.w.glob("official_*"):
            d.rename(world.w / "eval_l24" / world.run / d.name)
        side(world.w / "eval_l24" / world.run, NEW, T("2026-12-26T10:00"))
        world.t = T("2026-12-26T10:30")
    refuses(world, f"{world.tr.ref if who == 'old' else world.run} on covcheck_v1: 1 Pass-1 items need a judge verdict", "decide", "--phase", "prelook")


def test_a_verdict_that_cannot_be_read_counts_as_wrong_and_is_named(world):
    world.pair[1].write_text('{"id": "1", "verdict": null}\n')
    assert world.prelook() == 0
    assert world.rec("prelook")["unreadable_verdicts_counted_wrong"]["candidate"] > 100


def test_predictions_must_cover_every_question_once(world):
    world.score()
    f = g.pred_files(world.w / "eval_l24" / world.run, "msv_id")[0]
    text = f.read_text()
    put(f, "".join(text.splitlines(True)[1:]), T("2026-12-26T09:20"))
    refuses(world, "predictions do not cover each item row exactly once", "decide", "--phase", "prelook")
    put(f, text + text.splitlines(True)[0], T("2026-12-26T09:20"))
    refuses(world, "predictions do not cover each item row exactly once", "decide", "--phase", "prelook")
    f.unlink()
    refuses(world, "no predictions", "decide", "--phase", "prelook")


def test_only_the_package_as_it_is_may_have_made_the_predictions(world):
    world.score()
    f = g.pred_files(world.w / "eval_l24" / world.run, "m1")[0]
    os.utime(f, (T("2026-12-26T08:59").timestamp(),) * 2)
    refuses(world, "is older than the package or than the start of the scoring", "decide", "--phase", "prelook")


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
    "approved in part of a word": (dict(status="**Status: APPROVEDX**"), "not approved"), "two status lines": (dict(status="**Status: APPROVED**\n**Status: APPROVED**"), "not approved"),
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
    world.score(early=True)
    assert world.cmd("check-pins", "--for", "score", early=True) == world.cmd("report", early=True) == world.cmd("plan", early=True) == 0
    for a in (("report",), ("decide", "--phase", "prelook"), ("verify",), ("take-look",), ("decide", "--phase", "final")):
        assert world.cmd(*a) == 2
    for a in (("decide", "--phase", "prelook"), ("verify",), ("take-look",), ("decide", "--phase", "final"), ("check-pins", "--for", "decide"), ("status",)):
        with pytest.raises(SystemExit) as e:                                  # the option does not exist for these
            world.cmd(*a, early=True)
        assert e.value.code == 2
    assert [x.name for x in world.dir().glob("*.json") if not x.name.startswith(("refused", "own_"))] == ["scoring.json"] and not g.lock_file(world.tr).exists()
    # the user says yes: the predictions made before count, and the record says when they were made
    world.status, world.lines = "**Status: APPROVED by the user.**", [yes()]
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
    world.commit(INDEPENDENT_CHECK=world.pins["INDEPENDENT_CHECK"] + " " + text)
    assert world.cmd("decide", "--phase", "prelook") == 0, world.refused()


def test_the_approval_commit_must_be_on_registry_v1(world):
    world.commit(RULES_COMMIT="d" * 40)
    assert world.cmd("begin") == 2 and world.rec("scoring") is None


def test_the_template_has_the_accepted_form(capsys):
    assert g.main(["approval-line"]) == 0
    d = json.loads(capsys.readouterr().out.removeprefix("- L24-GATE: "))
    assert set(d) == set(YES) and d["approved"] == YES["approved"]


# --- pins, files, hashes ------------------------------------------------------------------------------------------------------------------------------------------------
def test_wrong_pinned_files_refuse_at_every_step(world):
    r = world.tr.ref.upper()
    for key in ("ITEMS_COVCHECK_V1_P1", "ITEMS_MSV_ID_P2", f"{r}_M1_P1", f"{r}_PACKAGE_CONFIG", f"T{world.no}_CANDIDATE"):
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
        world.commit(INDEPENDENT_CHECK=text.replace(world.pins[k], "x"))
        refuses(world, "the check was of something else", "decide", "--phase", "prelook")
    world.commit(INDEPENDENT_CHECK="TO_FILL")
    world.score()                                                            # not needed for our own sets
    refuses(world, "INDEPENDENT_CHECK is TO_FILL", "decide", "--phase", "prelook")


def spoil(f, data=b" "):
    f = Path(f)
    at = f.stat().st_mtime
    f.write_bytes(f.read_bytes() + data)
    os.utime(f, (at, at))


BEGIN_FAULTS = {
    "weights": (lambda w: spoil(w.pkg / W0), "wrong package"), "tokenizer": (lambda w: spoil(w.pkg / "tokenizer.json"), "tokenizer.json"), "a file more": (lambda w: put(w.pkg / "x.json", "{}"), "x.json"),
    "a file gone": (lambda w: (w.pkg / "tokenizer_config.json").unlink(), "tokenizer_config.json"), "export": (lambda w: spoil(w.exp / W0), "wrong export"),
    "start model": (lambda w: spoil(w.start / W0), "wrong start model"), "data": (lambda w: spoil(w.data), "wrong data file"), "data gone": (lambda w: w.data.unlink(), "wrong data file"),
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
    refuses(world, "a judge pair that was listed when the scoring began has changed", "decide", "--phase", "prelook")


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
    put(world.log, f"{at}+01:00 swift exit 0\n")
    assert world.make(world.w / "b.json", log=world.log) == (0 if ok else 2)
    put(world.log, "2026-12-25T18:46:23+01:00 swift exit 0\n")
    os.utime(world.exp / W0, (T(at).timestamp(),) * 2)                        # one training: its own average may be written later
    assert world.make(world.w / "c.json") == 0
    capsys.readouterr()
    assert world.make(world.w / "d.json", kind="blend", start=[f"a:-0.25={world.start}", f"b:1.25={world.exp}"], log=None) == (0 if ok else 2)
    assert ok or "it cannot be a candidate" in capsys.readouterr().err


@pytest.mark.parametrize("weights,ok", [(("-0.25", "1.25"), True), (("0.15", "0.85"), True), (("0.5", "0.25", "0.25"), True), (("-0.26", "1.26"), False), (("0.15", "0.86"), False), (("0.5", "0.4"), False),
                                        (("1",), False), (("1.2", "-0.1", "-0.1"), True), ((None, "1"), False)])
def test_a_blend_names_every_model_and_its_weight(world, weights, ok, capsys):
    start = [f"m{i}{':' + w if w else ''}={world.start}" for i, w in enumerate(weights)]
    assert world.make(world.w / "b.json", kind="blend", start=start, log=None) == (0 if ok else 2)
    if ok:
        assert [x["weight"] for x in json.loads((world.w / "b.json").read_text())["start"]] == [float(w) for w in weights]
        world.edit_candidate(**{k: x for k, x in json.loads((world.w / "b.json").read_text()).items() if k in ("kind", "start", "training")})
        assert world.prelook() == 0 and f"m0 x {float(weights[0]):g}, m1 x {float(weights[1]):g}" in (world.dir() / "prelook.txt").read_text()
    for bad in ([f"a={world.start}", f"b={world.start}"], [f"a:1={world.start}"], ["a"], [f"a={world.start.name}"]):       # one training has one start, without a weight
        assert world.make(world.w / "e.json", kind="training", start=bad) == 2


def test_nothing_may_come_from_a_quarantined_folder(world):
    """The folder's name comes from the denylist and only the name is used: nothing is opened."""
    from data_engine import guard
    q = guard.rules()["quarantined_paths"][0] + "/x"
    c = json.loads(world.cand.read_text())
    g.guard_paths(c)
    for kw in (dict(data=[{"file": q, "sha256": "0" * 64, "rows": 1}]), dict(start=[{"name": "a", "dir": q, "digest": "0" * 64}]), dict(package={**c["package"], "dir": q}),
               dict(export={**c["export"], "dir": q}), dict(training=[{**c["training"][0], "log": q}])):
        with pytest.raises(guard.ComplianceError, match="is quarantined"):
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
    "no tokenizer": (lambda w: (w.pkg / "tokenizer.json").unlink(), "tokenizer.json is missing")}


@pytest.mark.parametrize("fn,why", PACKAGE_FAULTS.values(), ids=PACKAGE_FAULTS)
def test_a_package_that_is_not_like_the_uploaded_one_is_no_candidate(world, fn, why, capsys):
    fn(world)
    assert world.make(world.w / "b.json") == 2 and why in capsys.readouterr().err and not (world.w / "b.json").exists()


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
    def differ(p, e):
        assert (p, e) == (world.pkg, world.exp)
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
    assert g.same_model(small(tmp_path / "p", [rows[4], rows[1]]), e) == {"tensors_equal": 1, "vocabulary_rows_found_in_export": 2}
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
    side(world.w / "eval_l24" / world.run, NEW, T("2026-12-26T07:00"))
    refuses(world, "predictions exist before the scoring began", "begin")
    for f in (world.w / "eval_l24" / world.run).iterdir():
        f.rename(world.w / f"away_{f.name}")
    assert world.prelook() == 0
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
    world.run = f"l24_t{world.no}_second"
    world.edit_candidate(run=world.run)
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


def test_the_other_tracks_look_is_not_this_ones(world):
    assert world.prelook() == 0
    world.line(T("2026-12-26T11:00"), f"MOE-DEV-LOOK-START cand=T{5 - world.no} run=l24_t{5 - world.no}_new prelook_sha256=y")
    put(world.w / "eval_l24/gate" / f"T{5 - world.no}" / "LOOK", "{}")
    assert world.cmd("take-look") == 0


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
        w.look(at="2026-12-26T19:59:59")
        f = w.w / "logs/dev_access.log"
        f.write_text(f.read_text().replace("T19:59:59", "T20:00:01"))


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
    assert world.rec("final")["other_dev_accesses_of_this_round"] == {"tools/x": 1}


SCORE_FAULTS = {"another run": (dict(run="other"), "run"), "the export, not the package": (dict(package="/x/export"), "model"), "another snapshot": (dict(dev_snapshot="x"), "dev_snapshot"),
                "another judge": (dict(field_judge_version={}), "field_judge_version"), "a side score": (dict(score_tag="x"), "score_tag"), "another C": (dict(base_score_C_source="pass2.exact"), "base_score_C_source")}


@pytest.mark.parametrize("kw,why", SCORE_FAULTS.values(), ids=SCORE_FAULTS)
def test_a_score_file_of_something_else_refuses(world, kw, why):
    assert world.prelook() == 0
    world.look(**kw)
    refuses(world, f"not the one of this package and this harness: {why}", "decide", "--phase", "final")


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
    assert all({"candidate", "reference", "diff", "limit", "range95", "n"} <= set(b) for k, b in p["bars"].items() if k not in ("FORMAT", "DRY_RUNS")) and (world.dir() / "prelook.txt").read_text().count("\n") < 60
    assert all(sha(f) == h for s in p["predictions"].values() for x in s.values() for f, h in x.items()) and len(p["predictions"]["candidate"]) == 7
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
    world.commit(GATE_SHA256=new, INDEPENDENT_CHECK=world.pins["INDEPENDENT_CHECK"] + " " + new)
    assert world.cmd("decide", "--phase", "prelook") == 0, world.refused()
    r = world.rec("prelook")
    assert (r["scoring"]["gate_then"], r["pins"]["GATE_SHA256"]) == (first, new)
    world.commit(INDEPENDENT_CHECK=world.pins["INDEPENDENT_CHECK"] + " again")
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
