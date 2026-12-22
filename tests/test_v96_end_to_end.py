"""One fake v9.6a wave through the real stage-2 scripts (tools/v96/INTERFACES.md): the freeze marker, make_chain_v96.sh and
the training chains it generates, chain_v96_eval.sh with the real n_gate.py and package.soup, and the deployed packaging
chains up to the printed upload. All in TEST mode in one folder under /home/prachh/work/tmp: no GPU, no model, no judge, no
dev data, no Hub. Stubbed: training, FP32 and export commands, predictions, verdicts, the dev look's script,
package.export.verify inside the soup, and what the packaging stubs replace. The probe is ABSENT in every case.

The wave is built once; N2 trains and the comparators are scored once; each case starts from that state."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

import tests.test_v96_gate as G
import tests.test_v96_package_chains as K
import tests.test_v96_train_chains as T

REPO = Path(__file__).resolve().parents[1]
pytestmark = [pytest.mark.skipif(not shutil.which("jq"), reason="needs jq"), G.pytestmark, K.pytestmark, T.pytestmark]
N2, RUNS, SHIP, SUB = G.N2, G.RUNS, G.SHIP, G.SUB
RECIPE_BASE = "b408653f7fe4df0ad187db8488563c826105f66d"            # as make_chain_v96.sh compares for real
THU, FRI = "2026-12-24T12:30:00", "2026-12-25T10:00:00"
KEPT = ["eval_v96", "eval_moe", "logs", "release", "ckpt", "fake", *(f"scratch/coordinator/{d}" for d in (
    "chain_n2/state", "chain_n3/state", "package_n2/chain_state", "package_n3/chain_state"))]

UV = r'''#!%(py)s
import json, os, shutil, sys
from pathlib import Path
W, a = Path(%(root)r), sys.argv[1:]
if a[0] == "sync":
    sys.exit(0)
a = a[a.index("python") + 1:]
o = {a[k]: a[k + 1] for k in range(2, len(a) - 1) if a[k].startswith("--")} if a[0] == "-m" else {}
if a[0] != "-m":                                         # the gate and the job's judge-prompt step: for real
    os.execv(sys.executable, [sys.executable, *a])
with open(W / "fake/uv_calls", "a") as f:
    f.write(json.dumps([a[1], os.environ["CUDA_VISIBLE_DEVICES"], o.get("--out")]) + "\n")
if a[1] == "eval.harness_replica.run_official":
    for k in ("--out", "--meta-out"):
        if k in o:
            shutil.copy(W / "fake/preds" / Path(o[k]).relative_to(W / "eval_v96"), o[k])
elif a[1] == "eval.judge.run_local_judge":
    rq = [json.loads(x) for x in open(o["--requests"])]
    Path(o["--out"]).write_text("".join(json.dumps({"id": r["id"], "verdict": 0}) + "\n" for r in rq))
elif a[1] == "package.soup":                             # the real tool; only its check of the architecture is faked
    sys.path.insert(0, os.getcwd())
    import package.export, package.soup
    package.export.verify = lambda out, track=None: {"census": {"total": 107}, "problems": [], "ok": True}
    sys.exit(package.soup.main(a[2:]))
else:
    sys.exit("unknown module " + a[1])
'''
LOOK = r'''#!/bin/bash
[ "$REPO" = "%(root)s/main" ] && [ $# = 3 ] || exit 9
echo "$3" >> %(root)s/fake/looks
f="%(root)s/logs/dev_scores/$3@${1:0:12}.json"; cp "%(root)s/fake/dev/$3.json" "$f" && touch -d "$V96_TEST_NOW" "$f"
'''
STUBS = {**T.STUBS,
         # the training chains read a clock file, the scoring job a fixed time
         "sleep": '[ -f "$V96_TEST_NOW" ] || exec /bin/sleep 0.01\n' + T.STUBS["sleep"].strip(),
         # an export as package.export leaves it; its log gets the fake clock's time, which the gate reads as the export time
         "export": r"""
while [ $# -gt 1 ]; do case $1 in --out) O=$2 ;; esac; shift 2; done
R=$(basename $(dirname $O)); cp -r $V96_TEST_ROOT/fake/export/$R $O; echo '{"ok": true}'
touch -d "@$(cat $V96_TEST_NOW)" $V96_TEST_ROOT/logs/export_$R.log"""}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


class Wave(G.Fake):
    """The fake round of the gate's tests (items, comparators, dev aggregates) in the folder layout that every script shares,
    with the packaging tests' weights and previous packages, and both checkouts."""

    def __init__(self, mp: pytest.MonkeyPatch):
        G.AREA.joinpath("claude-1004/v96_stage2").mkdir(parents=True, exist_ok=True)
        self.root = root = Path(tempfile.mkdtemp(prefix="e2e_", dir=G.AREA / "claude-1004/v96_stage2"))
        self.mp, self.nd, self.C = mp, root / "nd", root / "scratch/coordinator"
        self.round, self.pins_file = root / "scratch/v96_prep/round", self.nd / "tools/v96/PINS.txt"
        mp.setenv("V96_TEST", "1")
        mp.setenv("V96_TEST_ROOT", str(root))
        self.n = G.load()
        self.n.environment()
        self.M = self.n.g.mods()
        for d in ("bin", "behave", "fake/dev", "fake/export", "logs/dev_scores", "eval_moe/gate/X", "eval_v95/locks",
                  "scratch/coordinator/jobs", "ckpt", "judge"):
            (root / d).mkdir(parents=True)
        self.checkouts()
        self.items = {}
        self.pins = {k: G.REAL[k] if s == 1 else "TO_FILL" for s in (1, 2) for k in self.n.P.KIND[s]}
        for k, kind in self.n.P.KIND[1].items():
            if kind == "file":
                self.pin(k, G.js(root / "dummy" / k, k))
        self.make_items(probe=False)
        for key in self.items:                                      # the raw file next to each filtered one
            f = Path(self.file(key))
            shutil.copy(f, f.with_name("items.jsonl"))
        self.make_round()
        self.make_comparators()
        self.make_candidates()
        self.pins.update(X_FINAL=str(root / "eval_moe/gate/X/final.json"), X_PRELOOK=str(root / "eval_moe/gate/X/prelook.json"))
        self.x("NOT_PASSED")
        self.stubs()

    def checkouts(self) -> None:
        for name, branch in (("main", "registry-v1"), ("nd", "newdata-v96")):
            subprocess.run(["git", "clone", "-q", "--shared", "--no-checkout", str(REPO), str(self.root / name)], check=True)
            if name == "main":
                K.git(self.root / name, "sparse-checkout", "set", "eval", "tools", "package", "envs", "data_engine", "train", "configs")
            K.git(self.root / name, "checkout", "-q", "-B", branch, "HEAD")
        (self.root / "main/envs/train/.venv").mkdir()
        shutil.copytree(REPO / "tools/v96", self.nd / "tools/v96", dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
        K.new_entries(self.nd, self.root)                           # the round's registry, ledger, inventory and shard records
        self.commit("the round")

    def commit(self, what: str) -> None:
        K.git(self.nd, "add", "-A")
        K.git(self.nd, "commit", "-q", "--allow-empty", "-m", what)

    def make_round(self) -> None:
        """sft/v94 and the frozen, verified sft/v96a, with the records that the round tools and the coordinator write."""
        for v, rows in (("v94", K.OLD), ("v96a", K.OLD | K.NEW)):
            d, n = self.root / "sft" / v, sum(rows.values())
            K.meta(d / "full.meta.jsonl", rows)
            (d / "full.jsonl").write_text("{}\n" * n)
            G.js(d / "FREEZE_MANIFEST.json", {"rows": n, "data": {"rows_per_dataset": rows}, "verify": {
                f"frozen_{f}_sha256": sha(d / f) for f in ("full.jsonl", "full.meta.jsonl")}})
        (d / "V96A_TRAIN_GO").write_text(f"{n}\n")
        self.pin("V94_FREEZE_MANIFEST", self.root / "sft/v94/FREEZE_MANIFEST.json")
        report = self.round / "report.md"
        report.parent.mkdir(parents=True)
        report.write_text("PASS\n")
        G.js(self.round / "V96A_VERIFIED.json", {
            "test": True, "verdict": "PASS", "verified_at": "2026-12-23T02:00:00+01:00", "minimum_wave_ok": True,
            "manifest_sha256": sha(d / "FREEZE_MANIFEST.json"), "rows": n, "new_rows": sum(K.NEW.values()),
            "d_sha": sha(d / "full.jsonl"), "ready_ids": sorted(K.NEW), "report": str(report), "report_sha256": sha(report)})
        # the cross-check (counts) and proxy96_detail.py's records (ids): one MSV-ID item is in v9.6a's training
        hit = {"MSVID_P1": [self.items["MSVID_P1"][250]["id"]]}
        xc = {"datasets": sorted(K.NEW), "plan": "v9x"}
        detail = {"datasets": sorted(K.NEW)}
        for key in ("MSVID_P1", "MSVID_P2", "NEW5_P1", "NEW6_P1"):
            ids = hit.get(key, [])
            rec = {"items": len(self.items[key]), "items_matching_training": len(ids), "by_msv_dataset": {"d2": 1} if ids else {}}
            xc[self.file(key)], detail[self.file(key)] = rec, {**rec, "items_matching_training_ids": ids}
        detail["proxy96"] = {f"ids{n}": [r["id"] for r in self.items[f"PROXY_P{n}"]] for n in "12"}
        G.js(self.root / "v9/xc7.json", xc)
        G.js(self.round / "proxy96.json", detail)
        for n in "12":                                              # STAGE2_FILL.md's command
            subprocess.run(["bash", "-c", f"jq -r '.proxy96.ids{n}[]' proxy96.json > proxy96_ids{n}.txt"], cwd=self.round, check=True)
        G.js(self.round / "m1.json", {"unreadable": 0, "reference_hits": 0, "training_hit_items": [],
                                      "training_indexes": {"v94_training": {}, "frozen_v96a": {}}})
        (self.round / "ready_ids.txt").write_text("".join(f"{d}\n" for d in sorted(K.NEW)))

    def predict(self, run: str, set_name: str, w=0, w2=0) -> None:
        """What the stub of run_official will write for a run."""
        d1, d2, k1, k2 = self.n.SETS[set_name] if set_name != "m1" else ("official_counting_m1_v1", None, "M1_ITEMS", None)
        self.preds(self.root / "fake/preds" / run / d1 / "preds.jsonl", k1, w)
        if d2:
            self.preds(self.root / "fake/preds" / run / d2 / "preds.jsonl", k2, w2)

    def dev(self, run: str, **kw) -> None:
        """What the stub of the dev look will write for a run."""
        self.aggregate(run, **kw).rename(self.root / f"fake/dev/{run}.json")

    def make_candidates(self) -> None:
        for run in (G.F1, G.T3, G.T2):
            d = self.root / "ckpt" / run / "export"
            d.mkdir(parents=True)
            (d / "config.json").write_text("{}")
            (d / "chat_template.jinja").write_text(K.TEMPLATE)
            (self.root / f"logs/export_{run}.log").write_text('{"ok": true}\n')
        packages = {}
        for cand, run, track in (("n2", N2, "track2"), ("n3", SHIP, "track3")):
            p = K.Root.__new__(K.Root)
            p.paths(cand, self.root)
            exp = self.root / "ckpt" / run / "export"
            getattr(p, cand)(exp, self.root / "hub" / K.SNAP[cand], 4)       # the export, its base and the previous package
            packages[track] = K.freeze_entry(p.rel / K.PREV[cand], p.prev_params)
            shutil.move(exp, self.root / "fake/export" / run)
            exp.parent.rmdir()
            setattr(self, cand, p)
        K.put(self.root / "release/FREEZE_FINAL_20261221.json", {"kind": "mmbu_final_freeze", "frozen_at": "2026-12-21T10:39:12+01:00",
                                                                 "basis": "old", "gates": {}, "packages": packages})
        soup = self.root / "fake/export" / SHIP                     # the runs: their mean is the weights that the trim stub keeps
        (soup / "soup_report.json").unlink()
        for run, v in zip(RUNS, (6, 8, 5, 9, 4, 10, 3)):
            d = shutil.copytree(soup, self.root / "fake/export" / run)
            old = (soup / "model.safetensors").read_bytes()
            seven, new = (K.np.full((4, 4), x, K.np.uint16).tobytes() for x in (7, v))
            assert old.count(seven) == 1
            (d / "model.safetensors").write_bytes(old.replace(seven, new))
            self.predict(run, "msv_id", 30)
            self.predict(run, "unseen_v92", 101)
        for run in (N2, SHIP):
            for s in ("msv_id", "new_v9_ext5", "new_v9_ext6", "unseen_v92", "new_v9_ext7", "m1"):
                self.predict(run, s, G.BASE[s])
            self.dev(run)

    def stubs(self) -> None:
        fill = {"py": sys.executable, "root": str(self.root)}
        for name, body in {**STUBS, "uv": None}.items():
            f = self.root / "bin" / name
            f.write_text(UV % fill if name == "uv" else f"#!/bin/bash\n{body.strip()}\n")
            f.chmod(0o755)
        (self.root / "speed").write_text("12\n")
        (self.root / "hours").write_text("8\n")
        (self.root / "judge/config.json").write_text("{}")
        (self.C / "dev_snapshot_eval.sh").write_text(LOOK % fill)

    def x(self, status: str) -> None:
        G.js(self.root / "eval_moe/gate/X/final.json", {"status": status, "bars": "never read"})

    # the scripts
    def sh(self, *cmd, now: str | None = None, clock: str | None = None, timeout=60, **env) -> subprocess.CompletedProcess:
        """now: the fixed time of the scoring job, the gate and packaging; clock: the start of the training chains' clock."""
        if clock:
            now = str(self.root / "now")
            Path(now).write_text(f"{int(G.when(clock))}\n")
        e = {k: v for k, v in os.environ.items() if not k.startswith("V96_") and k not in ("VIRTUAL_ENV", "HF_TOKEN")}
        e |= {"V96_TEST": "1", "V96_TEST_ROOT": str(self.root), "V96_TEST_NOW": now if clock else f"{now}+01:00",
              "TMPDIR": "/home/prachh/work/tmp", "UV_PROJECT_ENVIRONMENT": sys.prefix, **env}
        return subprocess.run([str(x) for x in cmd], env=e, capture_output=True, text=True, timeout=timeout)

    def stage_2(self) -> None:
        """What STAGE2_FILL.md says, in its order: the generators and deployers print their own pin lines."""
        self.write_pins()
        self.commit("stage 1")
        lines = []
        for cand in ("n2", "n3"):
            r = self.sh("bash", self.nd / f"tools/v96/make_chain_{cand}.sh", clock="2026-12-23T02:30:00", V96_TEST_RECIPE_BASE=RECIPE_BASE)
            assert r.returncode == 0, r.stderr
            lines += re.findall(r"^pin: (.*)$", r.stdout, re.M)
            r = self.sh("bash", self.nd / "tools/v96/make_package_chain.sh", cand, now=THU)
            assert r.returncode == 0, r.stderr
            lines += r.stdout.splitlines()
        self.pins.update(x.split("=", 1) for x in lines)
        job = self.C / "jobs/chain_v96_eval.sh"
        shutil.copy(self.nd / "tools/v96/chain_v96_eval.sh", job)
        t2 = self.root / "ckpt" / G.T2 / "export/chat_template.jinja"
        for key, f in (("EVAL_JOB", job), ("N_GATE", self.nd / "tools/v96/n_gate.py"), ("N_GATE_TESTS", self.nd / "tests/test_v96_gate.py"),
                       ("NONTHINK_TEMPLATE", t2), ("DEV_SNAPSHOT_EVAL", self.C / "dev_snapshot_eval.sh"),
                       ("V96A_FREEZE_MANIFEST", self.root / "sft/v96a/FREEZE_MANIFEST.json"),
                       ("V96A_VERIFIED", self.round / "V96A_VERIFIED.json"), ("READY_LIST", self.round / "ready_ids.txt"),
                       ("MIXTURE_POST", self.root / "dummy/MIXTURE_PRE"), ("XCHECK_EXT7", self.root / "v9/xc7.json"),
                       ("XCHECK_DETAIL_V96A", self.round / "proxy96.json"), ("M1_VALIDITY_V96A", self.round / "m1.json")):
            self.pin(key, f)
        for key, rel in (("PINS_PY", "tools/v96/pins.py"), ("V95_GATE_LIB", "tools/v95/v95_gate.py")):
            self.pins[key] = f"{K.git(self.nd, 'rev-parse', f'HEAD:{rel}')}  {rel}"
        self.pins.update(EVAL_JOB_LOG=str(self.root / "logs/chain_v96_eval.log"), JUDGE_SNAPSHOT=str(self.root / "judge"),
                         V96A_ROWS=str(sum((K.OLD | K.NEW).values())), OOD_V3="ABSENT",
                         **{f"PROXY96_IDS{n}_SHA256": sha(self.round / f"proxy96_ids{n}.txt") for n in "12"})
        assert "TO_FILL" not in self.pins.values()
        self.write_pins()
        self.commit("stage 2")

    def train(self, cand: str, clock: str) -> int:
        return self.sh("bash", self.C / f"chain_{cand}/chain_{cand}.sh", clock=clock).returncode

    def score(self, mode: str, now: str) -> int:
        return self.sh("bash", self.C / "jobs/chain_v96_eval.sh", mode, now=now).returncode

    def package(self, cand: str, now: str = FRI) -> int:
        p = getattr(self, cand)
        K.put(self.root / "hub/head.json", K.stubs().head_of(p.rel / K.PREV[cand]))
        return self.sh("bash", p.chain, now=now, DEV_EXAMPLES_OK="1").returncode

    # what they left behind
    def text(self, rel: str) -> str:
        f = self.root / rel
        return f.read_text(errors="replace") if f.exists() else ""

    def looks(self) -> list[str]:
        return self.text("fake/looks").split()

    def predicted(self, run: str) -> set[str]:
        d = self.root / "eval_v96" / run
        return {x.name for x in d.iterdir()} if d.is_dir() else set()

    def why(self) -> str:
        """For a failed assertion: the ends of the logs, and the gate's refusals."""
        out = [f"== {f}\n{self.text(f'logs/{f}')[-1500:]}" for f in ("chain_n2.log", "chain_n3.log", "chain_v96_eval.log", "package_n2.log",
                                                                     "package_n3.log")]
        return "\n".join(out + [f.read_text() for f in (self.root / "eval_v96/gate").glob("*/refused_*")])

    # the common state
    def save(self) -> None:
        for d in KEPT:
            (self.root / d).mkdir(parents=True, exist_ok=True)
            shutil.copytree(self.root / d, self.root / "saved" / d, symlinks=True)

    def restore(self) -> None:
        for d in KEPT:
            subprocess.run(["chmod", "-R", "u+w", str(self.root / d)], check=True)
            shutil.rmtree(self.root / d)
            shutil.copytree(self.root / "saved" / d, self.root / d, symlinks=True)


@pytest.fixture(scope="module")
def wave():
    mp = pytest.MonkeyPatch()
    w = Wave(mp)
    try:
        w.stage_2()
        assert w.train("n2", "2026-12-23T03:00:00") == 0, w.why()
        assert w.score("comparators", "2026-12-23T14:00:00") == 0, w.why()
        w.save()
        yield w
    finally:
        mp.undo()
        subprocess.run(["chmod", "-R", "u+w", str(w.root)])
        shutil.rmtree(w.root, ignore_errors=True)


@pytest.fixture
def w(wave):
    wave.restore()
    return wave


def shipped(w: Wave, cand: str) -> dict:
    """The packaging chain ran to its end: frozen, the upload printed once and not run, verified against the fake head."""
    p, log = getattr(w, cand), w.text(f"logs/package_{cand}.log")
    track = {"n2": "track2", "n3": "track3"}[cand]
    printed = [x for x in log.splitlines() if "UPLOAD (TEST, printed, not run)" in x]
    assert len(printed) == 1 and f"--repo jvv7/mithrl-mmbu-{track} --dir {p.pkg} " in printed[0], w.why()
    assert p.marker("DONE") and len(list(p.state.glob("*.done"))) == K.STEPS[cand]
    f, = p.rel.glob(f"FREEZE_FINAL_*_{cand}.json")
    doc = json.loads(f.read_text())
    final = w.root / f"eval_v96/gate/{cand.upper()}/final.json"
    assert doc["test"] is True and doc["gates"][f"{track}_v96a_{cand.upper()}"] == {"final": str(final), "sha256": sha(final), "status": "ADOPTED"}
    assert doc["packages"][track]["dir"] == str(p.pkg)
    return doc["packages"][track]


def skipped(w: Wave, cand: str, status: str) -> None:
    p = getattr(w, cand)
    assert w.package(cand) == 0 and status in p.marker("SKIPPED"), w.why()
    assert not p.pkg.exists() and "UPLOAD" not in w.text(f"logs/package_{cand}.log") and not list(p.rel.glob(f"FREEZE_FINAL_*_{cand}.json"))


def test_the_common_state(w):
    """N2 trained once on the pinned data; every comparator set was predicted and judged; nothing of a candidate was."""
    calls = [x.split("|") for x in w.text("calls").splitlines()]
    assert [c[0] for c in calls] == [N2] and " 1,2,7 " in calls[0][3]
    assert re.search(r"(?m)^\S+ v96a data ok: 12 rows, sha256 [0-9a-f]{64}$", w.text("logs/chain_n2.log"))
    assert {r: w.predicted(r) for r in (G.F1, G.T3, G.T2)} == {
        G.F1: {"official_new_v9_ext7", "official_new_v9_ext7_meta", "official_counting_m1_v1"},
        G.T3: {"official_new_v9_ext7", "official_new_v9_ext7_meta"},
        G.T2: {"official_new_v9_ext7", "official_new_v9_ext7_meta", "official_counting_m1_v1"}}
    assert {p.name for p in (w.root / "eval_v96/state").glob("COMPARATORS*")} == {"COMPARATORS_DONE", "COMPARATORS_OOD_DONE"}
    assert not w.predicted(N2) and not w.looks() and not list((w.root / "eval_v96/gate").glob("*/*.json"))


def test_n2_adopted_packaged_and_the_upload_printed(w):
    assert w.score("n2", THU) == 0, w.why()
    pre, fin = w.rec("N2"), w.rec("N2", "final")
    assert (pre["status"], fin["status"]) == ("LOOK_AUTHORIZED", "ADOPTED") and w.looks() == [N2]
    assert pre["plan"]["decision_time"].startswith("2026-12-23T1")             # the chain's own export time, about 8 h after 03:00
    assert pre["training_chain"]["D_ROWS"] == 12 and pre["probe"]["blind"] and fin["margins"]["against_comparator"] == 0
    assert pre["exclusions"]["MSVID_P1"]["how"] == "ids of XCHECK_DETAIL_V96A" and len(pre["exclusions"]["MSVID_P1"]["ids"]) == 1
    assert "diff_points" not in w.text("logs/chain_v96_eval.log")
    assert w.package("n2") == 0, w.why()
    assert shipped(w, "n2")["training_rows"] == 12


def test_n2_rejected_before_the_dev_look(w):
    w.predict(N2, "unseen_v92", 104)                                           # -2.0 against -1.5
    assert w.score("n2", THU) == 0, w.why()
    r = w.rec("N2")
    assert r["status"] == "NOT_ADOPTED" and r["why"].endswith("look: NB3")
    assert not w.looks() and not (w.root / "logs/dev_access.log").exists() and not (w.root / "eval_v96/gate/N2/final.json").exists()
    skipped(w, "n2", "NOT_ADOPTED")


def test_n2_rejected_by_the_dev_look(w):
    w.dev(N2, correct=985)                                                     # -0.39 base; the probe is blind: margin 0
    assert w.score("n2", THU) == 0, w.why()
    r = w.rec("N2", "final")
    assert r["status"] == "NOT_ADOPTED" and r["why"].endswith("NB6") and w.looks() == [N2]
    assert w.score("n2", THU) == 0 and w.looks() == [N2]                       # a restart takes no second look
    skipped(w, "n2", "NOT_ADOPTED")


def test_n3_abandoned_because_x_passed(w):
    w.x("PASSED")
    calls = w.text("calls")
    assert w.train("n3", "2026-12-23T14:00:00") == 3 and w.text("calls") == calls, w.why()
    assert w.score("n3", THU) == 3, w.why()
    r = w.rec("N3")
    assert r["status"] == "ABANDONED" and "X passed" in r["why"] and "bars" not in r and "inputs" not in r
    assert not any(w.predicted(x) for x in (*RUNS, SHIP, SUB)) and not w.looks()
    skipped(w, "n3", "ABANDONED")
    assert w.score("n2", THU) == 0 and w.rec("N2", "final")["status"] == "ADOPTED", w.why()        # N2 is not affected


def test_n3_decided_with_four_runs_while_the_probe_is_absent(w):
    for r in RUNS[4:]:
        (w.root / "behave" / r).write_text("fail\n")
    assert w.train("n3", "2026-12-23T14:00:00") == 1, w.why()                  # three runs failed twice, four exported
    assert [r for r in RUNS if (w.C / f"chain_n3/state/{r}.exported").exists()] == RUNS[:4]
    assert w.score("n3", THU) == 0, w.why()
    pre, fin = w.rec("N3"), w.rec("N3", "final")
    assert (pre["status"], fin["status"]) == ("LOOK_AUTHORIZED", "ADOPTED") and w.looks() == [SHIP]
    assert pre["ship"] == pre["sub"] == SHIP and not w.predicted(SUB)          # the shipped soup is also the sub-soup
    assert [r["name"] for r in pre["plan"]["runs"]] == RUNS[:4] and pre["plan"]["decision_time"].startswith("2026-12-24T12:00:00")
    assert pre["weights"]["soups"][SHIP]["ingredients"] == RUNS[:4] and pre["bars"]["NB4"]["N"] == 4
    assert not pre["bars"]["NI"]["applies"] and pre["probe"] == {"pin": "ABSENT", "blind": True, "per_set": {}, "blind_cells": [
        "endoscopy", "anterior-segment OCT"]} and fin["margins"] == {"against_comparator": 0, "against_rc5": -1.52}
    assert w.package("n3") == 0, w.why()
    assert [Path(x).parent.name for x in shipped(w, "n3")["soup_ingredients"]] == RUNS[:4]
