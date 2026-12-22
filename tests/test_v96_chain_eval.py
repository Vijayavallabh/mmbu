"""Tests of tools/v96/chain_v96_eval.sh (the N2/N3 scoring job; tools/v96/INTERFACES.md sections 6 and 9) in its TEST
mode: the whole script runs in a throwaway root under /home/prachh/work/tmp/ with stubs for uv (predictions, judge,
soups), nvidia-smi, sleep, pgrep and dev_snapshot_eval.sh, a fake gate, and two shared clones of this repository as the
gate's and the main checkout. Fake data only; no GPU, no model, no dev data."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
JOB = REPO / "tools" / "v96" / "chain_v96_eval.sh"
TMP = Path("/home/prachh/work/tmp")
pytestmark = pytest.mark.skipif(not (TMP.is_dir() and shutil.which("jq") and shutil.which("flock")),
                                reason="needs /home/prachh/work/tmp, jq and flock")
RUNS = ["sft_t3_08b_v96a"] + [f"sft_t3_08b_v96a_d{i}" for i in range(2, 8)]
SHIP, SUB, N2 = "soup_t3_08b_n3", "soup_t3_08b_n3s4", "sft_t2_9b_v96a_mlp"
F1, RC5, R2 = "soup_t3_08b_f1", "soup_t3_08b_v94", "sft_t2_9b_v94_mlp"
AGG = "@cf3445ebef35.json"
SETS = {"MSVID": "v1cu", "NEW5": "new_v9_ext5", "NEW6": "new_v9_ext6", "PROXY": "unseen_v92", "NEW7": "new_v9_ext7"}

FAKE_GATE = r'''
import datetime as dt, json, os, sys
from pathlib import Path
W = Path(__file__).resolve().parents[3]
F, E, L = W / "fake", W / "eval_v96", W / "logs"
a = sys.argv[1:]
opt = dict(zip(a[1::2], a[2::2]))
with open(F / "gate_calls", "a") as f:
    f.write(" ".join(a) + "\n")
def flag(n, d=""):
    return (F / n).read_text().strip() if (F / n).exists() else d
if a[0] == "check-pins":
    sys.exit(int(flag("check_rc", "0")))
c = opt["--candidate"]
x = W / "eval_moe/gate/X/final.json"
x = json.loads(x.read_text())["status"] if x.exists() else ""
now = dt.datetime.fromisoformat(flag("../NOW"))
shut = (W / "scratch/v96_prep/round/WAVE_CANCELLED").exists() or (c == "N3" and x == "PASSED") or \
    (c == "N2" and now > dt.datetime.fromisoformat("2026-12-25T20:00:00+01:00")) or bool(flag("shut"))
ok = lambda r: (L / f"export_{r}.log").exists()
rec = E / "gate" / c
if a[0] == "plan":
    out, rc = {"candidate": c, "status": "NOT_YET", "why": "exports"}, 3
    if (rec / "prelook.json").exists():
        out, rc = {"status": "RECORDED"}, 10
    elif shut:
        out, rc = {"status": "ABANDONED", "why": "closed"}, 10
    elif c == "N2" and ok("sft_t2_9b_v96a_mlp"):
        out, rc = {"candidate": c, "status": "GO", "runs": [{"name": "sft_t2_9b_v96a_mlp", "exported_at": "t"}]}, 0
    elif c == "N3":
        runs = [r for r in flag("n3_runs").split() if ok(r)]
        if len(runs) >= int(flag("need", "7")) and x:
            out = {"candidate": c, "status": "GO", "runs": [{"name": r, "exported_at": "t"} for r in runs],
                   "sub_ingredients": runs[:4]}
            rc = 0
    print(json.dumps(out))
    sys.exit(rc)
rec.mkdir(parents=True, exist_ok=True)
ph = opt["--phase"]
print("SECRET 0.777")
if shut:
    st = "ABANDONED"
elif ph == "prelook":
    if not (E / "state" / f"{c}_SCORED").exists():
        sys.exit(2)
    st = flag("prelook", "LOOK_AUTHORIZED")
else:
    if (L / "dev_access.log").read_text().count(f"V96-DEV-LOOK-END cand={c} ") != 1:
        sys.exit(2)
    st = "ADOPTED"
(rec / f"{ph}.json").write_text(json.dumps({"status": st, "test": True}))
sys.exit(0 if st in ("LOOK_AUTHORIZED", "ADOPTED") else 10)
'''

FAKE_UV = r'''#!%(py)s
import hashlib, json, os, sys
from pathlib import Path
W = Path(%(root)r)
F = W / "fake"
a = sys.argv[1:]
i = a.index("python")
a = a[i + 1:]
if a[0] == "-" and not (F / "real_pending").exists():      # the job's 'pending' step
    assert sys.stdin.read()
    trip = a[5:]
    n = 0 if (F / "none_pending").exists() else len(trip) // 3
    Path(a[4]).write_text("".join(json.dumps({"id": str(k), "prompt": str(k)}) + "\n" for k in range(n)))
    print(json.dumps({"pending": n}))
    sys.exit(0)
if a[0] != "-m":
    os.execv(sys.executable, [sys.executable, *a])
o = {a[k]: a[k + 1] for k in range(2, len(a) - 1) if a[k].startswith("--")}
with open(F / "uv_calls", "a") as f:
    f.write(json.dumps({"mod": a[1], "gpu": os.environ["CUDA_VISIBLE_DEVICES"], "cwd": os.getcwd(), "o": o,
                        "ex": [Path(x).parent.name for x in a[6:]] if a[1] == "package.soup" else []}) + "\n")
def fail(name):
    p = F / f"fail_{name}"
    if p.exists():
        n = int(p.read_text())
        p.write_text(str(n - 1))
        if n > 0:
            sys.exit(1)
if a[1] == "package.soup":
    fail(Path(o["--out"]).parent.name)
    out = Path(o["--out"]); out.mkdir()
    (out / "config.json").write_text("{}")
    ex = [Path(x) for x in a[6:]]
    (out / "soup_report.json").write_text(json.dumps({"ingredients": [{"export": str(x), "safetensors_sha256": {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in x.glob("*.safetensors")}} for x in ex]}))
    print(json.dumps({"ok": True}, indent=1))
elif a[1] == "eval.harness_replica.run_official":
    run = Path(o["--model"]).parent.name
    hook = F / f"on_{run}"
    if hook.exists():
        os.system(f"bash {hook}")
    fail(run)
    for src, dst in (("--items", "--out"), ("--meta-items", "--meta-out")):
        if src not in o:
            continue
        it = Path(o[src]); it = it if it.name.endswith("_f2.jsonl") else it.with_name(it.stem + "_f2.jsonl")
        rows = [json.loads(x) for x in it.read_text().splitlines()]
        reply = (F / "reply").read_text() if (F / "reply").exists() else "{}"
        rows = rows[:-1] if (F / f"short_{run}").exists() else rows
        Path(o[dst]).write_text("".join(json.dumps({"id": r["id"], "raw": reply}) + "\n" for r in rows))
elif a[1] == "eval.judge.run_local_judge":
    rq = [json.loads(x) for x in Path(o["--requests"]).read_text().splitlines()]
    Path(o["--out"]).write_text("".join(json.dumps({"id": r["id"], "verdict": 1}) + "\n" for r in rq))
    print(f"judged {len(rq)}; unparsable verdicts: 0; accuracy among parsed: 0.777")
    fail("judge")
else:
    sys.exit("unknown module " + a[1])
'''


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def git(repo: Path, *args: str) -> str:
    who = ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false"]
    return subprocess.run(["git", "-C", str(repo), *who, *args], check=True, capture_output=True, text=True).stdout.strip()


class World:
    def __init__(self, root: Path):
        self.root = root
        for d in ("fake", "bin", "logs/dev_scores", "scratch/coordinator/chain_n2/state", "scratch/v96_prep/round",
                  "eval_moe/gate/X", "eval_moe/locks", "eval_v95/locks", "judge_snap", "eval_v96/state"):
            (root / d).mkdir(parents=True)
        for g in "0127":
            (root / f"eval_v95/locks/gpu{g}.lock").touch()
        for name in ("main", "nd"):
            subprocess.run(["git", "clone", "-q", "--shared", "--no-checkout", str(REPO), str(root / name)], check=True,
                           capture_output=True)
            git(root / name, "sparse-checkout", "set", "eval", "tools", "package", "envs", "data_engine", "train", "configs")
            git(root / name, "checkout", "-q", "HEAD")
        git(root / "main", "checkout", "-q", "-B", "registry-v1")
        self.nd = root / "nd"
        (self.nd / "tools/v96/n_gate.py").write_text(FAKE_GATE)
        (root / "judge_snap/config.json").write_text("{}")
        self.stub("uv", FAKE_UV % {"py": sys.executable, "root": str(root)})
        self.stub("sleep", "#!/bin/bash\nexec /bin/sleep 0.01\n")
        self.stub("pgrep", "#!/bin/bash\nexit 1\n")
        self.stub("nvidia-smi", f'#!/bin/bash\ncase "$*" in *compute-apps*) cat {root}/fake/apps 2>/dev/null ;; '
                                '*memory.used*) echo 5 ;; *uuid*) echo "GPU-$2" ;; esac\n')
        dev = root / "scratch/coordinator/dev_snapshot_eval.sh"
        dev.write_text(f'#!/bin/bash\necho "$REPO $*" >> {root}/fake/looks\n[ -e {root}/fake/look_fails ] && exit 1\n'
                       f'echo "{{}}" > "{root}/logs/dev_scores/$3@${{1:0:12}}.json"\n')
        for run in (F1, RC5, R2):
            self.export(run)
        self.pins(self.base_pins())
        self.now("2026-12-24T07:00:00+01:00")
        self.x("NOT_PASSED")
        self.fake("n3_runs", " ".join(RUNS))

    def stub(self, name, text):
        p = self.root / "bin" / name
        p.write_text(text)
        p.chmod(0o755)

    def fake(self, name, text=""):
        (self.root / "fake" / name).write_text(str(text))

    def now(self, t):
        (self.root / "NOW").write_text(t)

    def x(self, status):
        (self.root / "eval_moe/gate/X/final.json").write_text(json.dumps({"status": status}))

    def export(self, run, template="nothink"):
        d = self.root / "ckpt" / run / "export"
        d.mkdir(parents=True)
        (d / "config.json").write_text("{}")
        (d / "chat_template.jinja").write_text(template)
        (d / "model.safetensors").write_text(run)
        (self.root / f"logs/export_{run}.log").write_text('{\n "ok": true\n}\n')

    def items(self, name, n):
        f = self.root / "msv" / name
        f.parent.mkdir(parents=True, exist_ok=True)
        rows = [{"id": f"{f.parent.name}-{k}", "dataset_id": "fake_ds", "group": f"g{k}", "task": "classification | fake_ds",
                 "answer": "melanoma", "options": ["A) melanoma", "B) nevus"], "question": f"Which lesion, case {k}?",
                 "image": f"/nope/{k}.png"} for k in range(n)]
        f.write_text("".join(json.dumps(r) + "\n" for r in rows))
        if f.name.endswith("_f2.jsonl"):
            shutil.copy(f, f.with_name(f.name.replace("_f2.jsonl", ".jsonl")))
        return f"{sha(f)}  {f}"

    def base_pins(self):
        r = self.root
        text = (REPO / "tools/v96/PINS.txt").read_text()
        p = dict(re.findall(r"(?m)^([A-Z][A-Z0-9_]*)=(.*)$", text))
        p = {k: ("filled" if v.startswith("TO_FILL") else v) for k, v in p.items() if not k.startswith("CODE_")}
        head = lambda rel: f"{git(self.nd, 'rev-parse', 'HEAD:' + rel)}  {rel}"
        p.update(CODE_SOUP=head("package/soup.py"), V95_GATE_LIB=head("tools/v95/v95_gate.py"),
                 EVAL_TREE=git(self.nd, "rev-parse", "HEAD:eval"), EVAL_JOB=f"{sha(JOB)}  {JOB}", OOD_V3="ABSENT",
                 JUDGE_SNAPSHOT=str(r / "judge_snap"), X_FINAL=str(r / "eval_moe/gate/X/final.json"),
                 X_PRELOOK=str(r / "eval_moe/gate/X/prelook.json"))
        t, d = r / "ckpt" / R2 / "export/chat_template.jinja", r / "scratch/coordinator/dev_snapshot_eval.sh"
        p.update(NONTHINK_TEMPLATE=f"{sha(t)}  {t}", DEV_SNAPSHOT_EVAL=f"{sha(d)}  {d}")
        for k, name in SETS.items():
            p[f"{k}_P1"] = self.items(f"{name}/{'items_f_f2' if k == 'MSVID' else 'items_f2'}.jsonl", 3)
            p[f"{k}_P2"] = self.items(f"{name}/metadata_items_f2.jsonl", 2)
        p["M1_ITEMS"] = self.items("counting_m1_v1/items_f2.jsonl", 2)
        return p

    def pins(self, p, checked=True):
        self.p = p
        f = self.nd / "tools/v96/PINS.txt"
        f.write_text("".join(f"{k}={v}\n" for k, v in p.items()))
        git(self.nd, "add", "-A")
        git(self.nd, "commit", "-q", "--allow-empty", "-m", "pins")
        if checked:
            with open(self.root / "scratch/v96_prep/round/V96_PINS_CHECKED.txt", "a") as c:
                c.write(f"{sha(f)}  PASS  /nope/report.md\n")

    def done(self, *names):
        for n in names:
            (self.root / "eval_v96/state" / n).write_text("{}")

    def start(self, mode, **env):
        e = {k: v for k, v in os.environ.items() if not k.startswith("V96_TEST")}
        e.update(V96_TEST="1", V96_TEST_ROOT=str(self.root), **env)
        return subprocess.Popen(["bash", str(JOB), mode], env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    def run(self, mode, **env):
        p = self.start(mode, **env)
        try:
            out, _ = p.communicate(timeout=60)
        except subprocess.TimeoutExpired:
            p.kill()
            pytest.fail("the job hangs:\n" + self.log()[-3000:])
        assert "unbound variable" not in out and "syntax error" not in out, out
        return p.returncode

    def wait_log(self, p, text):
        for _ in range(1500):
            if text in self.log():
                return
            assert p.poll() is None, self.log()
            time.sleep(0.02)
        p.kill()
        pytest.fail(f"no '{text}' in:\n{self.log()}")

    def log(self):
        f = self.root / "logs/chain_v96_eval.log"
        return f.read_text() if f.exists() else ""

    def calls(self, mod=""):
        f = self.root / "fake/uv_calls"
        c = [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []
        return [x for x in c if mod in x["mod"]]

    def predicted(self):
        """run -> the set folders of its launched predictions, in order"""
        out = {}
        for c in self.calls("run_official"):
            o = Path(c["o"]["--out"])
            out.setdefault(o.parent.parent.name, []).append(o.parent.name.removeprefix("official_"))
        return out

    def gate_calls(self):
        f = self.root / "fake/gate_calls"
        return f.read_text().splitlines() if f.exists() else []

    def looks(self):
        f = self.root / "fake/looks"
        return f.read_text().splitlines() if f.exists() else []

    def judged(self, kind="S"):
        return sorted(d.name.split("_", 2)[2] for d in (self.root / "eval_v96/judge").glob(f"{kind}_*"))


@pytest.fixture
def w():
    base = TMP / "claude-1004" / "v96_stage2"
    base.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="eval_", dir=base))
    yield World(root)
    shutil.rmtree(root, ignore_errors=True)


FOUR = ["v1cu_f", "new_v9_ext5", "new_v9_ext6", "unseen_v92"]
ALL = FOUR + ["new_v9_ext7", "counting_m1_v1"]


def test_shared_gpu_functions_are_the_unchanged_copy():
    src = (REPO / "tools/v96/v96_gpu.sh").read_text()
    assert src[src.index("v96_x_state() {"):] in JOB.read_text()
    assert subprocess.run(["bash", "-n", str(JOB)]).returncode == 0


def test_refusals_at_the_start():
    env = {k: v for k, v in os.environ.items() if not k.startswith("V96_TEST")}
    for extra, arg in (({"V96_TEST_NOW": "x"}, "n2"), ({"V96_TEST": "1"}, "n2"),
                       ({"V96_TEST": "1", "V96_TEST_ROOT": "/home/prachh/work/mmbu"}, "n2"),
                       ({"V96_TEST": "1", "V96_TEST_ROOT": "/home/prachh/work/tmp/../mmbu"}, "n2")):
        r = subprocess.run(["bash", str(JOB), arg], env={**env, **extra}, capture_output=True, text=True)
        assert r.returncode == 2 and "V96_TEST" in r.stderr


def test_unknown_mode_is_refused(w):
    assert w.run("t3") == 2 and w.log() == ""


def test_n2_from_export_to_adopted(w):
    w.done("COMPARATORS_DONE", "COMPARATORS_OOD_DONE")
    w.export(N2)
    assert w.run("n2") == 0, w.log()
    assert w.predicted() == {N2: ALL}                                  # OOD_V3=ABSENT: no ood_v3
    assert {c["gpu"] for c in w.calls("run_")} == {"1"} and {c["cwd"] for c in w.calls()} == {str(w.nd)}
    assert w.judged() == ["n2"] and not w.judged("T") and not w.judged("X")
    assert w.looks() == [f"{w.root}/main cf3445ebef3544cb974ee48926554502da9efa38 1 {N2}"]
    pre = sha(w.root / "eval_v96/gate/N2/prelook.json")
    lines = [x.split("\t") for x in (w.root / "logs/dev_access.log").read_text().splitlines()]
    assert [x[1] for x in lines] == ["tools/v96/chain_v96_eval.sh"] * 2
    assert lines[0][2] == f"V96-DEV-LOOK-START cand=N2 run={N2} prelook_sha256={pre}"
    agg = sha(w.root / f"logs/dev_scores/{N2}{AGG}")
    assert lines[1][2] == f"V96-DEV-LOOK-END cand=N2 run={N2} rc=0 aggregate_sha256={agg}"
    assert "N2 DECIDED: ADOPTED" in w.log()
    assert all(re.match(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d \[n2\] ", x) for x in w.log().splitlines())
    logs = [*(w.root / "logs").glob("*.log"), *(w.root / "eval_v96/judge").glob("*/judge.log")]
    assert not [f for f in logs if "0.777" in f.read_text()]          # no accuracy in any log
    before = len(w.calls())
    assert w.run("n2") == 0 and len(w.calls()) == before and len(w.looks()) == 1      # a restart repeats nothing


def test_no_n_export_is_scored_while_a_stage_2_pin_is_open(w):
    w.done("COMPARATORS_DONE", "COMPARATORS_OOD_DONE")
    w.export(N2)
    full = dict(w.p)
    w.pins({**full, "OOD_V3": "TO_FILL"})                              # even with a PASS line and a gate that says OK
    p = w.start("n2")
    w.wait_log(p, "waits for the pins: not filled: OOD_V3")
    w.pins({**full, "READY_LIST": "TO_FILL "})
    w.fake("check_rc", 2)
    w.pins(full, checked=False)
    time.sleep(1)
    w.pins({**full, "READY_LIST": "filled again"})                      # checked, but the gate's check-pins refuses
    time.sleep(1)
    assert p.poll() is None and not w.calls()
    w.fake("check_rc", 0)
    assert p.wait(60) == 0 and w.predicted() == {N2: ALL}


@pytest.mark.parametrize("when", ["during a prediction", "after the prelook"])
def test_an_appended_fail_line_withdraws_the_check(w, when):
    """The last line of PINS.txt's sha256 counts: nothing more is predicted, and no look is taken, until a new PASS line."""
    w.done("COMPARATORS_DONE", "COMPARATORS_OOD_DONE")
    w.export(N2)
    checked = w.root / "scratch/v96_prep/round/V96_PINS_CHECKED.txt"
    pins = sha(w.nd / "tools/v96/PINS.txt")
    if when == "during a prediction":
        w.fake(f"on_{N2}", f"[ -e {w.root}/fake/once ] || {{ touch {w.root}/fake/once; echo '{pins}  FAIL  /nope/2.md' >> {checked}; }}")
    else:
        gate = w.nd / "tools/v96/n_gate.py"
        gate.write_text(FAKE_GATE.replace('print("SECRET 0.777")', f"""print("SECRET 0.777")
if ph == "prelook":
    open({str(checked)!r}, "a").write("{pins}  FAIL  /nope/2.md" + chr(10))"""))
        git(w.nd, "commit", "-qam", "gate")
    p = w.start("n2")
    w.wait_log(p, "waits for the pins: the last line for PINS.txt")
    time.sleep(0.5)
    assert p.poll() is None and not w.looks() and not (w.root / "logs/dev_access.log").exists()
    assert w.predicted() == {N2: ALL if when == "after the prelook" else ["v1cu_f"]}
    with open(checked, "a") as f:
        f.write(f"{pins}  PASS  /nope/3.md\n")
    assert p.wait(60) == 0 and w.predicted() == {N2: ALL} and len(w.looks()) == 1


def test_a_missing_judge_or_template_pin_holds_the_job(w):
    w.pins({k: v for k, v in w.p.items() if k != "NONTHINK_TEMPLATE"})
    p = w.start("comparators")
    w.wait_log(p, "NONTHINK_TEMPLATE(missing)")
    w.done("STOP")
    assert p.wait(60) == 4 and not w.calls()


def test_comparators_before_and_after_the_probe_pin(w):
    ood = w.items("ood_v3/items_f2.jsonl", 2)
    (w.root / "scratch/coordinator/chain_n2/state/N2_TRAIN_ENDED").touch()
    full = dict(w.p)
    w.pins({**full, "OOD_V3": "TO_FILL"})
    p = w.start("comparators")
    w.wait_log(p, "waits for the pins: not filled: OOD_V3")
    assert w.predicted() == {F1: ["new_v9_ext7", "counting_m1_v1"], RC5: ["new_v9_ext7"], R2: ["new_v9_ext7", "counting_m1_v1"]}
    assert (w.root / "eval_v96/state/COMPARATORS_DONE").exists() and w.judged() == ["cmp_t2", "cmp_t3"]
    assert {c["gpu"] for c in w.calls("run_")} == {"0"}
    w.pins({**full, "OOD_V3": ood})
    assert p.wait(60) == 0 and w.judged() == ["cmp_ood", "cmp_t2", "cmp_t3"]
    assert all(v[-1] == "ood_v3" for v in w.predicted().values())
    assert not w.looks() and not [c for c in w.gate_calls() if not c.startswith("check-pins")]


def test_comparators_absent_probe_and_x_passed(w):
    w.x("PASSED")
    assert w.run("comparators") == 0 and list(w.predicted()) == [R2]
    assert (w.root / "eval_v96/state/COMPARATORS_OOD_DONE").exists() and w.judged() == ["cmp_t2"]


def test_gpu0_waits_for_x_and_gpu1_for_n2(w):
    (w.root / "eval_moe/gate/X/final.json").unlink()                    # X is DUE: GPU 0 closed; N2 has not trained
    p = w.start("comparators")
    w.wait_log(p, "waits for one of GPUs 0 1")
    assert not w.calls()
    (w.root / "scratch/coordinator/chain_n2/state/N2_TRAIN_ENDED").touch()
    assert p.wait(60) == 0 and {c["gpu"] for c in w.calls("run_")} == {"1"}


def test_locked_and_busy_gpus_are_skipped(w):
    w.done("COMPARATORS_DONE", "COMPARATORS_OOD_DONE")
    w.export(N2)
    w.fake("apps", "GPU-2\n")
    held = subprocess.Popen(["flock", str(w.root / "eval_v95/locks/gpu1.lock"), "/bin/sleep", "100"])
    try:
        assert w.run("n2") == 0 and {c["gpu"] for c in w.calls("run_")} == {"7"}
    finally:
        subprocess.run(["pkill", "-P", str(held.pid)])
        held.wait()


@pytest.mark.parametrize("n", [4, 7])
def test_n3_soups_of_the_plans_runs(w, n):
    ood = w.items("ood_v3/items_f2.jsonl", 2)
    w.pins({**w.p, "OOD_V3": ood})
    w.done("COMPARATORS_DONE", "COMPARATORS_OOD_DONE")
    (w.root / "scratch/coordinator/chain_n2/state/N2_TRAIN_ENDED").touch()
    runs = RUNS if n == 7 else [RUNS[0], RUNS[2], RUNS[3], RUNS[5]]
    w.fake("need", n)
    for r in runs[:-1]:
        w.export(r)
    p = w.start("n3")
    w.wait_log(p, f"judge_n3_{runs[-2]}: 2 prompts judged")             # exports are scored as they come
    assert not (w.root / "ckpt" / SHIP).exists()
    w.export(runs[-1])
    assert p.wait(60) == 0, w.log()
    pr = w.predicted()
    assert all(pr[r] == ["v1cu_f", "unseen_v92"] for r in runs) and pr[SHIP] == ALL + ["ood_v3"]
    soups = {Path(c["o"]["--out"]).parent.name: c["ex"] for c in w.calls("package.soup")}
    if n == 7:
        assert soups == {SHIP: runs, SUB: runs[:4]} and pr[SUB] == FOUR + ["ood_v3"]
    else:
        assert soups == {SHIP: runs} and SUB not in pr
    assert w.judged() == sorted([f"n3_{r}" for r in runs] + ["n3_soups"])
    assert len(w.looks()) == 1 and w.looks()[0].endswith(f" {SHIP}")


def test_n3_refuses_a_plan_out_of_order(w):
    (w.root / "scratch/coordinator/chain_n2/state/N2_TRAIN_ENDED").touch()
    w.fake("n3_runs", " ".join([RUNS[1], RUNS[0], *RUNS[2:4]]))
    w.fake("need", 4)
    for r in RUNS[:4]:
        w.export(r)
    assert w.run("n3") == 2 and "do not follow N3_RUNS" in w.log() and not w.calls("package.soup")


def test_x_passed_mid_run_stops_n3(w):
    (w.root / "scratch/coordinator/chain_n2/state/N2_TRAIN_ENDED").touch()
    w.export(RUNS[0])
    fin = w.root / "eval_moe/gate/X/final.json"
    w.fake(f"on_{RUNS[0]}", f"""echo '{{"status": "PASSED"}}' > {fin}; touch {w.root}/fake/began
/bin/sleep 30; touch {w.root}/fake/ended""")
    assert w.run("n3") == 3, w.log()
    assert "ending this job's own running stage" in w.log() and "N3 DECIDED: ABANDONED" in w.log()
    assert (w.root / "fake/began").exists() and not (w.root / "fake/ended").exists()
    assert not w.judged() and not w.looks() and w.gate_calls()[-1] == "decide --candidate N3 --phase prelook"


def test_wave_cancelled_and_missed_freeze_are_abandoned_with_open_pins(w):
    w.pins({**w.p, "NEW7_P1": "TO_FILL"})
    w.fake("shut", "missed freeze")
    assert w.run("n2") == 3 and "N2 DECIDED: ABANDONED" in w.log()
    (w.root / "scratch/v96_prep/round/WAVE_CANCELLED").write_text("reason\n")
    assert w.run("n3") == 3 and w.run("comparators") == 3 and not w.calls()


def test_n2_cutoff_before_scoring_and_before_the_look(w):
    w.done("COMPARATORS_DONE", "COMPARATORS_OOD_DONE")
    w.export(N2)
    w.fake(f"on_{N2}", f"echo 2026-12-25T20:00:01+01:00 > {w.root}/NOW")
    assert w.run("n2") == 3 and w.predicted() == {N2: ["v1cu_f"]} and not w.looks()
    shutil.rmtree(w.root / "eval_v96/gate/N2")                          # now: authorized, then the cutoff passes
    (w.root / "eval_v96/gate/N2").mkdir()
    (w.root / "eval_v96/gate/N2/prelook.json").write_text('{"status": "LOOK_AUTHORIZED"}')
    w.done("N2_SCORED")
    assert w.run("n2") == 0 and not w.looks() and "N2 final: ABANDONED" in w.log()


def test_one_resume_per_stage(w):
    w.done("COMPARATORS_DONE", "COMPARATORS_OOD_DONE")
    w.export(N2)
    w.fake(f"fail_{N2}", 1)
    w.fake("fail_judge", 1)
    assert w.run("n2") == 0 and w.predicted()[N2] == ["v1cu_f", *ALL]
    assert (w.root / f"eval_v96/state/pred_{N2}_msv_id_resumed").exists() and w.judged("X") == ["n2"] and w.judged() == ["n2"]


def hang(w, run, now, times=9):
    """The stub's prediction of this run sets the clock and hangs, the first <times> times."""
    n = w.root / "fake/hangs"
    w.fake(f"on_{run}", f"""echo x >> {n}; [ "$(wc -l < {n})" -le {times} ] || exit 0
echo {now} > {w.root}/NOW; trap '' TERM; /bin/sleep 30 & wait; wait; touch {w.root}/fake/ended""")


def gpu_free(w, g):
    return subprocess.run(["flock", "-n", str(w.root / f"eval_v96/locks/gpu{g}.lock"), "true"]).returncode == 0


def test_a_hung_stage_is_ended_after_an_hour_and_counts_as_an_attempt(w):
    w.done("COMPARATORS_DONE", "COMPARATORS_OOD_DONE")
    w.export(N2)
    hang(w, N2, "2026-12-24T08:00:02+01:00", times=1)                    # it started at 07:00:00
    assert w.run("n2") == 0, w.log()
    assert "it runs for more than 3600 s" in w.log() and w.predicted()[N2] == ["v1cu_f", *ALL] and len(w.looks()) == 1
    assert (w.root / f"eval_v96/state/pred_{N2}_msv_id_resumed").exists() and not (w.root / "fake/ended").exists()


def test_a_stage_that_hangs_twice_fails_and_frees_the_gpu(w):
    w.export(N2)
    w.fake(f"on_{N2}", f"date -Is -d \"$(cat {w.root}/NOW) + 61 minutes\" > {w.root}/N; mv {w.root}/N {w.root}/NOW; /bin/sleep 30")
    assert w.run("n2") == 1 and w.predicted() == {N2: ["v1cu_f"] * 2} and gpu_free(w, 1)
    assert "failed" in w.log().splitlines()[-1] and w.run("n2") == 1 and len(w.calls()) == 2


def test_a_hung_stage_never_outlives_a_cutoff(w):
    w.export(N2)
    hang(w, N2, "2026-12-25T20:00:01+01:00")
    w.now("2026-12-25T19:50:00+01:00")
    assert w.run("n2") == 3 and "past CUTOFF_N2" in w.log() and "N2 DECIDED: ABANDONED" in w.log(), w.log()
    assert w.predicted() == {N2: ["v1cu_f"]} and gpu_free(w, 1) and not (w.root / "fake/ended").exists()
    (w.root / "scratch/coordinator/chain_n2/state/N2_TRAIN_ENDED").touch()
    w.export(RUNS[0])
    hang(w, RUNS[0], "2026-12-27T12:00:01+01:00")
    w.now("2026-12-27T11:50:00+01:00")
    assert w.run("n3") == 1 and "past UPLOAD_LATEST" in w.log() and len(w.predicted()[RUNS[0]]) == 1 and gpu_free(w, 1)


def test_second_failure_is_final_over_restarts(w):
    w.export(N2)
    w.fake(f"short_{N2}")                                               # exits 0 with a row missing: incomplete
    assert w.run("n2") == 1 and len(w.calls()) == 2 and len(list((w.root / "eval_v96" / N2).glob("*.incomplete_*"))) == 2
    assert w.run("n2") == 1 and len(w.calls()) == 2 and "its one resume is used" in w.log()


def test_not_adopted_takes_no_look(w):
    w.done("COMPARATORS_DONE", "COMPARATORS_OOD_DONE")
    w.export(N2)
    w.fake("prelook", "NOT_ADOPTED")
    assert w.run("n2") == 0 and not w.looks() and "N2 DECIDED: NOT_ADOPTED" in w.log()


@pytest.mark.parametrize("trace", ["start", "failed", "aggregate"])
def test_never_a_second_look(w, trace):
    d = w.root / "eval_v96/gate/N2"
    d.mkdir(parents=True)
    (d / "prelook.json").write_text('{"status": "LOOK_AUTHORIZED"}')
    w.export(N2)
    if trace == "start":
        (w.root / "logs/dev_access.log").write_text(
            f"2026-12-24T09:00:00\ttools/v96/chain_v96_eval.sh\tV96-DEV-LOOK-START cand=N2 run={N2} prelook_sha256=x\n")
        assert w.run("n2") == 1 and not w.looks()
    elif trace == "failed":
        w.fake("look_fails")
        assert w.run("n2") == 1 and w.run("n2") == 1 and len(w.looks()) == 1
        assert " rc=1 " in (w.root / "logs/dev_access.log").read_text()
    else:
        (w.root / f"logs/dev_scores/{N2}{AGG}").write_text("{}")
        assert w.run("n2") == 2 and not w.looks() and not (w.root / "logs/dev_access.log").exists()
    assert not (d / "final.json").exists()


@pytest.mark.parametrize("what", ["eval_main", "eval_nd", "code", "branch", "dev_script", "items", "template", "job"])
def test_changed_code_or_inputs_are_refused(w, what):
    w.export(N2, template="thinking" if what == "template" else "nothink")
    if what == "eval_main":
        (w.root / "main/eval/new.py").write_text("x = 1\n")
    elif what == "eval_nd":
        with open(w.nd / "eval/devsize.py", "a") as f:
            f.write("#\n")
    elif what == "code":
        with open(w.nd / "package/soup.py", "a") as f:
            f.write("#\n")
    elif what == "branch":
        git(w.root / "main", "checkout", "-q", "-b", "other")
    elif what == "dev_script":
        (w.root / "scratch/coordinator/dev_snapshot_eval.sh").write_text("# edited\n")
    elif what == "items":
        (w.root / "msv/v1cu/items_f_f2.jsonl").write_text("{}\n")
    elif what == "job":
        w.pins({**w.p, "EVAL_JOB": "0" * 64 + f"  {JOB}"})
    assert w.run("n2") == 2 and not w.calls() and "ABORT" in w.log()


def test_real_pending_step(w):
    """The embedded pending step on the real v95_gate library: one prompt per item that needs a judge, none that an S_ pair
    answers, and every pair's folder complete when it gets its S_ name."""
    w.done("COMPARATORS_DONE", "COMPARATORS_OOD_DONE")
    w.export(N2)
    w.fake("real_pending")
    w.fake("reply", '{"rationale": "r", "final_answer": "a kind of melanoma"}')
    assert w.run("n2") == 0, w.log()
    d, = (w.root / "eval_v96/judge").glob("S_*_n2")
    rows = [json.loads(x) for x in (d / "pending.jsonl").read_text().splitlines()]
    asked = [r["prompt"] for r in rows]
    assert len(asked) == len(set(asked)) == 3                           # cases 0-2 have the same text in every set
    assert len((d / "verdicts.jsonl").read_text().splitlines()) == 3
    shutil.rmtree(w.root / "eval_v96/gate/N2")
    (w.root / "logs/dev_access.log").unlink()
    (w.root / f"logs/dev_scores/{N2}{AGG}").unlink()
    assert w.run("n2") == 0 and "judge_n2: nothing pending" in w.log() and w.judged() == ["n2"]


def test_one_instance_per_mode(w):
    (w.root / "eval_moe/gate/X/final.json").unlink()
    p = w.start("comparators")
    w.wait_log(p, "waits for one of GPUs")
    assert w.run("comparators") == 1
    w.done("STOP")
    assert p.wait(60) == 4


def test_a_killed_waiting_driver_leaves_no_lock_behind(w):
    (w.root / "eval_moe/gate/X/final.json").unlink()
    w.stub("sleep", "#!/bin/bash\nexec /bin/sleep 8\n")
    p = w.start("comparators")
    w.wait_log(p, "waits for one of GPUs")
    time.sleep(0.3)
    p.kill()                                                            # its sleep goes on
    p.stdout.close()
    p.wait()
    w.done("STOP")
    assert w.run("comparators") == 4                                    # not 1: "another instance"
