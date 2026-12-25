"""Rehearsal of l24_gate.py on stored data. CPU only; decides nothing, writes only into a temporary folder. The runs are made up from the stored single runs of
the models: as they are, or with small random changes (the answers of a related model to a few questions, so that every answer has its verdict).

  own [TAG]     a scored model of scratch/lift24/eval against the uploaded one: x.. against X3 (default x5x5c), f.. against rc5. Every run is the stored single run,
                so every single answer must be judged as scratch/lift24/sc.py judges it, and every number that own.py and est.py print must come out of the gate
                with the same digits. --active N: the parameters for E
  same 3|2      X3 against X3, rc5 against rc5: every difference must be exactly 0, so only the bar 'at least + 20 points' may fail
  chain 3|2     the whole way with a real model of this round, its records and its predictions: the runs of the uploaded model, candidate file, begin, the
                candidate's runs, report, prelook, take-look, final. Every run differs a little, one breaks off and is made again. The means must be those that own.py
                and est.py give run by run. Track 3: x5x5c, its real package with 67,067 vocabulary rows; Track 2: f9. Made up are the approval, the runs, the
                dry runs and the look (log lines and score file, in the temporary folder)
Stored dev numbers of the uploaded models are read from the final records of their gates by prelook and final, as in the real run. No dev score file is
opened: the folders logs/dev_scores and logs/eval_dev_* are never opened or listed, every path to them points into the temporary folder.

  cd <this checkout> && env -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= TMPDIR=/home/prachh/work/tmp \\
      uv run --project /home/prachh/v/mmbu-moe --no-sync python tools/l24/rehearse.py own
"""
import argparse
import datetime as dt
import importlib.util
import json
import os
import random
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import l24_gate as g  # noqa: E402

MAIN = Path("/home/prachh/v/mmbu")
v, mg, LIFT = g.v, g.mg, g.LIFT
X3_PREDS, RC5 = g.W / "eval_x3" / g.TRACKS[3].ref_run, g.TRACKS[2].ref_run
# the stored single runs of the uploaded models: set -> folder
REF_ROOT = {3: {**{s: X3_PREDS for s in g.SETS}, "covcheck_v1": LIFT / "eval" / "X3"},
            2: {"msv_id": g.W / "eval" / RC5, "unseen_v92": g.W / "eval" / RC5, "new_v9_ext5": g.W / "eval_v95" / RC5, "new_v9_ext6": g.W / "eval_v95" / RC5,
                "new_v9_ext7": g.W / "eval_v96" / RC5, "covcheck_v1": LIFT / "eval" / "rc5", "m1": LIFT / "eval" / "rc5"}}
# track -> the tag of its predictions, a related model for the changes, and one for the uploaded model; the statements for make-candidate; the package
RUN97 = LIFT / "run97"
CHAIN = {3: {"tag": "x5x5c", "near": "x5", "near_ref": "x5h", "kind": "blend", "start": [f"x5c_moe_p16:0.5={RUN97}/x5c_moe_p16/export", f"x5_moe_p16:0.5={RUN97}/x5_moe_p16/export"], "data": ["v97b", "v98c"],
             "logs": ["x5_moe_p16", "x5c_moe_p16"], "export": LIFT / "models" / "x5x5c", "package": g.W / "release" / "x5x5c_t3_q36moe72_k4_v98c_v67"},
         2: {"tag": "f9", "near": "f9s85", "near_ref": "f9s85", "kind": "training", "start": [f"rc5={mg.CKPT / RC5 / 'export'}"], "data": ["v97b"], "logs": ["f9_9b_p16"], "export": RUN97 / "f9_9b_p16" / "export",
             "package": RUN97 / "f9_9b_p16" / "export"}}
VOCAB = LIFT / "gate" / "vocab_check_67067.json"               # the calculation for the 67,067 rows, a copy that no script writes again
OK = True


def check(what: str, good: bool, more: str = "") -> None:
    global OK
    OK &= bool(good)
    print(f"  {'ok    ' if good else 'WRONG '} {what}{': ' + more if more else ''}")


def sandbox(tmp: Path) -> None:
    """Every place the gate writes to, and every dev path, inside tmp."""
    g.ROOT, g.LIFT = tmp / "eval_l24", tmp
    v.LOGS, v.DEV_SCORES, v.DEV_ACCESS_LOG = tmp / "logs", tmp / "logs" / "dev_scores", tmp / "logs" / "dev_access.log"
    v.DEV_SCORES.mkdir(parents=True)
    v.DEV_ACCESS_LOG.write_text("")


def pins_now() -> dict:
    return {**{k: g.TO_FILL for k in g.SPECS}, **g.fixed_values(), **{k: f"{v.sha256_file(f)}  {f}" for k, f in g.FIXED_FILES.items()},
            "RULES_TEXT_SHA256": v.sha256_text(g.rule_text(g.MAIN_REF)), "GATE_SHA256": v.sha256_file(Path(g.__file__)), "SCORE_JOB_SHA256": "0" * 64}


def stored(root) -> dict:
    """{(set, pass): the lines of a stored single run}. root: a folder, or {set: folder}."""
    return {(s, n): f.read_text().splitlines(True) for s in g.SETS for n, f in enumerate(g.pred_files(root if isinstance(root, Path) else root[s], s), 1) if f is not None}


def changed(own: dict, near: dict, share: float, seed: str) -> dict:
    """A made-up run: the stored one with the related model's answers to a random share of the questions."""
    rng, out = random.Random(seed), {}
    for k, rows in own.items():
        other = {json.loads(x)["id"]: x for x in near[k]}
        out[k] = [other.get(json.loads(x)["id"], x) if rng.random() < share else x for x in rows]
    return out


def lay(m, r: str, s: str, texts: dict, end: dt.datetime) -> None:
    """What a run of the job leaves: the answers and the engine's log."""
    d = g.ROOT / m.name / r
    for n, f in enumerate(g.pred_files(d, s), 1):
        if f is not None:
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text("".join(texts[s, n]))
            os.utime(f, (end.timestamp(),) * 2)
    (d / f"{s}.log").write_text(f"INFO Initializing a V1 LLM engine (v0) with config: model='{m.package['dir']}', made up for {m.name} {r} {s}\n")


def made_up(m, texts_of, at: dt.datetime) -> None:
    """All runs of a model with their records, eight side by side. texts_of(run): the answers of that run."""
    for k, (r, s) in enumerate(g.UNITS):
        start = at + dt.timedelta(minutes=k // 8)
        end = start + dt.timedelta(seconds=50)
        lay(m, r, s, texts_of(r), end)
        run = {"format": g.RUN_FORMAT, "track": 3, "model": m.name, "run": r, "set": s, "package": {"dir": m.package["dir"], "sha256": m.digest}, "gpu": k % 8, "gpu_memory_setting": g.RUN_MEM, "start": mg.iso(start)}
        g.record_of(m.name, r, s).write_text(json.dumps(g.run_record(m, r, s, run, mg.iso(end))))


def results(t, run: str, active: int, texts: dict) -> dict:
    """own_results on made-up runs: every run is the stored single one."""
    pins, at, pkg = pins_now(), dt.datetime(2026, 12, 25, 1, 0, tzinfo=g.CET), {"dir": "/made/up", "files": {"config.json": "0" * 64}}
    f = g.ROOT / "gate" / t.name / "reference.json"
    f.parent.mkdir(parents=True)
    f.write_text(json.dumps({"X": g.reference_name(t), "written_at": mg.iso(at), "pins": pins, "approval": None, "package": g.reference_package(t, pins), "judge_pairs": v.Cache(g.history_pairs()).files}))
    own_, ref = {"run": run, "P": {"active": active}, "package": pkg}, stored(REF_ROOT[t.no])
    made_up(g.the_reference(t, pins)[0], lambda r: ref, at), made_up(g.the_candidate(own_, {"written_at": mg.iso(at)}), lambda r: texts, at + dt.timedelta(minutes=10))
    return g.own_results(t, pins, own_, {"written_at": mg.iso(at)})


def run_by_run(t, name: str, ref: str, active: int) -> tuple[dict, dict, dict]:
    """The same made-up runs through own.py and est.py of the main session, unchanged but for the folder they read: ({bar: the mean of the nine differences},
    {model: the mean of E over three runs}, {bar: the spread between the runs}). Pair k has run r1, r2 or r3 of every set, and counting run mk."""
    S0 = g.ROOT.parent / "helpers"
    (S0 / "eval").mkdir(parents=True)
    (S0 / "judge").symlink_to(LIFT / "judge")
    for f in ("own.py", "est.py", "sc.py"):
        (S0 / f).write_text((LIFT / f).read_text().replace(f'Path("{LIFT}")', f'Path("{S0}")').replace('W/"scratch/lift24"', f'Path("{S0}")'))
        assert str(S0) in (S0 / f).read_text(), f
    # own.py's own words for the tracks: against X3 it has the limits of Track 3; here only the differences count
    for m, who in ((name, "new"), (ref, "old")):
        for k in range(1, 10):
            d = S0 / "eval" / f"{who}{k}"
            d.mkdir()
            for s in g.SETS:
                for f in g.pred_files(g.ROOT / m / (f"m{k}" if s == "m1" else f"r{(k - 1) % 3 + 1}"), s):
                    if f is not None:
                        (d / f.parent.name).symlink_to(f.parent)

    def one(a):
        return helper(S0 / a[0], *a[1:])
    size = {"new": active, "old": g.reference_size(t)}
    with ThreadPoolExecutor(6) as ex:
        jobs = [("own.py", f"new{k}", f"new{k}", f"old{k}") for k in range(1, 10)] + [("est.py", "--track", str(t.no), *(f"{w}{k}:{size[w] / 1e6}" for w in ("new", "old") for k in (1, 2, 3)))]
        text = list(ex.map(one, jobs))
    diff = {k: [float(re.search(rx, x).group(1)) for x in text[:9]] for k, rx in OWN_LINES.items()}
    e = {w: sum(float(re.search(rf"(?m)^{w}{k} .* E +(\S+) +missing verdicts 0", text[9]).group(1)) for k in (1, 2, 3)) / 3 for w in ("new", "old")}
    return {k: sum(x) / 9 for k, x in diff.items()}, e, {k: max(x) - min(x) for k, x in diff.items()}


OWN_LINES = {"MSV_ID_P1": r"1 MSV-ID Pass 1: (\S+)", "MSV_ID_P2": r"1 MSV-ID Pass 2: (\S+)", "EXT5": r"1 ext5: (\S+)", "EXT6": r"1 ext6: (\S+)", "EXT7": r"ext7(?: \(reported\))?: (\S+)",
             "PROXY": r"2 proxy without the two chance-level sets: (\S+)", "BOXES": r"3 boxes on MSV-ID: (\S+)", "CELL": r"4 gap test regions, cell \([^)]*\): (\S+)",
             "NEIGHBOUR": r"4 gap test regions, neighbour \([^)]*\): (\S+)", "COUNTING": r"3 counting M1: (\S+)"}


def helper(script: str, *args) -> str:
    """The output of one of the main session's helper scripts, in its own environment."""
    r = subprocess.run(["uv", "run", "--quiet", "--no-sync", "python", str(LIFT / script), *args], cwd=MAIN, capture_output=True, text=True,             # a full path stays as it is
                       env={k: x for k, x in os.environ.items() if k != "VIRTUAL_ENV"} | {"CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"})
    if r.returncode:
        raise SystemExit(f"{script} failed: {r.stderr[-500:]}")
    return r.stdout


def own(tag: str, active: int) -> None:
    t = g.TRACKS[2 if tag.startswith("f") else 3]
    run, active = f"{t.prefix}rehearsal", active or (2_640_758_128 if t.no == 3 else g.reference_size(t))
    r = results(t, run, active, stored(LIFT / "eval" / tag))
    print("\n".join(g.own_text(t, r) + g.single_text(t, r) + g.more_text(t, r)))
    one = r["single_runs"]
    check("every run gives the same, so every mean is that of the stored run", all(len({y for y in x.values()}) == 1 for z in one.values() for x in z.values()))
    print("answer by answer against scratch/lift24/sc.py")
    spec = importlib.util.spec_from_file_location("sc", LIFT / "sc.py")
    sc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sc)
    check("the same judge pairs in the same order", [tuple(map(str, p)) for p in sc.JP] == [tuple(map(str, p)) for p in g.history_pairs()], f"{len(sc.JP)} pairs")
    items = g.load_items(pins_now())
    cache = v.Cache(g.history_pairs())
    for name, folder in ((tag, run), (t.ref, g.reference_name(t))):
        side = g.score_side(folder, items, cache)
        for s in ("msv_id", "new_v9_ext5", "new_v9_ext6", "new_v9_ext7", "unseen_v92"):
            a, miss = sc.p1(name, s)
            check(f"{name} {s}, Pass 1", a == side[s]["p1"] and miss == 0, f"{len(a)} answers")
            b = sc.p2(name, s)
            check(f"{name} {s}, Pass 2", {i: list(x.values()) for i, x in b.items()} == {i: [float(y) for y in x] for i, x in side[s]["p2"].items()}, f"{len(b)} questions")
    print("against the numbers that own.py prints")
    text, B, m = helper("own.py", tag, tag, t.ref), r["bars"], r["reported_only"]
    for k, rx in OWN_LINES.items():
        if k not in B:
            continue
        said, mine = re.search(rx, text).group(1), f"{float(B[k]['diff'] * 100):+.2f}"
        check(g.LABEL[k], said == mine, f"own.py {said}, gate {mine}")
    e = r["E"]
    for n, k in ((tag, "candidate"), (t.ref, t.ref)):
        said = re.search(rf"(?m)^{re.escape(n)} +\(a\) .*? datasets (\S+) +\(b\) .*? datasets (\S+) ", text).groups()
        mine = tuple(f"{float(e[k][x] * 100):.2f}" for x in ("a", "b"))
        check(f"{n}: a and b", said == mine, f"own.py {said}, gate {mine}")
    for role, k in (("cell", "CELL"), ("neighbour", "NEIGHBOUR")):
        said = re.search(rf"gap test regions, {role} \((\S+) -> (\S+)\)", text).groups() + re.search(rf"gap test boxes, {role} \(reported\): (\S+) -> (\S+)", text).groups()
        c = [B[k], m[f"gap test, boxes, role {role}"]]
        mine = tuple(f"{float(x[y] * 100):.1f}" for x in c for y in ("reference", "candidate"))
        check(f"levels of the gap test, {role}", said == mine, f"own.py {said}, gate {mine}")
    said = re.search(r"full proxy \(reported\): (\S+) \| C on the proxy (\S+) against (\S+)", text).groups()
    mine = (str(round(float(m["full proxy, Pass 1"]["diff"] * 100), 2)), *(str(round(float(m["full proxy, Pass 2"][x] * 100), 1)) for x in ("candidate", "reference")))
    check("full proxy", said == mine, f"own.py {said}, gate {mine}")
    print("against the numbers that est.py prints")
    text = helper("est.py", "--track", str(t.no), f"{t.ref}:{g.reference_size(t) / 1e6}", f"{tag}:{active / 1e6}")
    for n, k in ((tag, "candidate"), (t.ref, t.ref)):
        x = e[k]
        said = re.search(rf"(?m)^{re.escape(n)} +a +(\S+) +b +(\S+) +c +(\S+) +C +(\S+) +(\S+) \| T +(\S+) +factor (\S+) +E +(\S+) +missing verdicts (\d+)", text).groups()
        mine = (*(f"{float(x[y] * 100):.2f}" for y in ("a", "b", "c", "C_a", "C_c", "T")), f"{float(x['size_factor']):.4f}", f"{float(x['E'] * 100):.3f}", "0")
        check(f"{n}: every part of E", said == mine, f"est.py {said}, gate {mine}")


def same(no: int) -> None:
    t = g.TRACKS[no]
    r = results(t, f"{t.prefix}rehearsal", g.reference_size(t), stored(REF_ROOT[no]))
    zero = [k for k, b in {**r["bars"], **r["reported_only"], **r["older_readings"]}.items() if k != "FORMAT" and (b.get("diff") != 0 or b.get("range95") != (0.0, 0.0))]
    check(f"{t.ref} against itself: every difference is exactly 0", not zero, ", ".join(zero))
    failed = [k for k, b in r["bars"].items() if not b["passed"]]
    check("only the bar on the gap test fails", failed == ["CELL"], ", ".join(failed))
    check("both have the same E", r["E"]["candidate"] == r["E"][t.ref], f"{float(r['E'][t.ref]['E'] * 100):.3f}")
    f = r["bars"]["FORMAT"]
    check("form of the replies", f["passed"], f"{f['replies']:,} replies in all runs, cut off {f['cut_off']}, metadata fields absent {sum(x['pass2']['fields_absent'] for x in f['per_set'].values() if 'pass2' in x)}")
    print("\n".join(g.own_text(t, r)[-2:]))


def chain(no: int, tmp: Path) -> None:
    x = CHAIN[no]
    t, run, track = g.TRACKS[no], f"l24_t{no}_rehearsal", ["--track", str(no)]
    g.use(t)
    pkg = tmp / "package"                               # links only: nothing here may write into a real package. Track 2: an export as a finished package
    pkg.mkdir()
    for f in x["package"].iterdir():
        if g.SHARD_RX.fullmatch(f.name) or ((t.ref_package / f.name).is_file() and f.name != "mmbu_eval.yaml"):
            (pkg / f.name).symlink_to(f)
    (pkg / "mmbu_eval.yaml").symlink_to((x["package"] if (x["package"] / "mmbu_eval.yaml").is_file() else t.ref_package) / "mmbu_eval.yaml")
    out = tmp / "candidate.json"
    clock = [dt.datetime.now(g.CET).replace(microsecond=0)]
    g.now = lambda: clock[0]
    first = clock[0]

    def make(to=tmp / "x.json", **kw):
        a = {"run": run, "what": "rehearsal with stored files", "choice": "rehearsal", "kind": x["kind"], "start": x["start"], "data": [g.W / "sft" / d / "full.jsonl" for d in x["data"]],
             "log": [RUN97 / r / "log" for r in x["logs"]], "export": x["export"], "package": pkg, "out": to, **({"vocab-check": VOCAB} if no == 3 else {}), **kw}
        return g.main([*track, "make-candidate", *(str(z) for k, y in a.items() if y is not None for w in (y if isinstance(y, list) else [y]) for z in (f"--{k}", w))])
    other = CHAIN[5 - no]
    check("the log of another training is refused", make(log=[RUN97 / r / "log" for r in other["logs"]]) == 2)
    check("another start model is refused", make(start=[y.replace(y.split("=")[1], str(mg.CKPT / g.TRACKS[5 - no].ref_run / "export")) if i == 0 else y for i, y in enumerate(x["start"])]) == 2)
    check("other training data are refused", make(data=g.W / "sft" / "v96a" / "full.jsonl") == 2)
    if no == 3:
        check("fewer vocabulary rows without a calculation are refused", make(**{"vocab-check": None}) == 2)
        check("unequal parts of two siblings are refused", make(start=[y.replace(":0.5=", w) for y, w in zip(x["start"], (":0.3=", ":0.7="))]) == 2)
    pins = {**pins_now(), "INDEPENDENT_CHECK": "rehearsal"}
    appr = {"approved": list(g.ITEMS), "tracks": [3, 2], "at": "2026-12-25T08:00:00+01:00", "words": "made up for the rehearsal", "commit": g.MAIN_REF, "committed_at": clock[0]}
    g.require = lambda stage, tr, early=False: (dict(pins), None if early else appr)
    early = [*track, "--before-approval"]

    def runs(of: str, m, own_: dict, near: dict, share: float, again: str = "") -> None:
        """Every run of a model through run-start and run-end, eight side by side, each a little different; the run `again` breaks off once."""
        left = list(g.UNITS)
        while left:
            now, left, begun = left[:8], left[8:], clock[0]
            good = [g.main([*early, "run-start", "--of", of, "--unit", "/".join(u), "--gpu", str(i), "--gpu-mem", g.RUN_MEM, "--pid", str(os.getpid())]) == 0 for i, u in enumerate(now)]
            clock[0] = begun + dt.timedelta(minutes=2)
            for u in now:
                lay(m, *u, changed(own_, near, share, f"{of} {'/'.join(u)}"), clock[0])
                broken = "/".join(u) == again
                good.append(g.main([*early, "run-end", "--of", of, "--unit", "/".join(u), "--rc", "137" if broken else "0"]) == (10 if broken else 0))
                if broken:
                    again, left = "", [u, *left]
            clock[0] += dt.timedelta(minutes=1)
            if not all(good):
                check(f"runs of {m.name}: {now}", False)
        check(f"every run of {m.name}", g.open_runs(m.name) == [], f"{len(g.UNITS)} runs, {len(g.made_again(m.name))} broke off and was made again" if g.made_again(m.name) else f"{len(g.UNITS)} runs")
    check("begin-reference before the approval, with the real package and the real freeze", g.main([*early, "begin-reference"]) == 0)
    ref = g.the_reference(t, pins)[0]
    with open(os.devnull, "w") as quiet:                 # 108 lines that say the same
        keep, sys.stdout = sys.stdout, quiet
        try:
            runs("reference", ref, stored(REF_ROOT[no]), stored(LIFT / "eval" / x["near_ref"]), 0.03, again="r2/covcheck_v1")
        finally:
            sys.stdout = keep
    check("the runs of the uploaded model", g.open_runs(ref.name) == [] and len(g.made_again(ref.name)) == 1)
    check("make-candidate", make(out) == 0)
    pins[f"{t.name}_CANDIDATE"] = f"{v.sha256_file(out)}  {out}"
    check("a report before the scoring began is refused", g.main([*early, "report"]) == 2)
    check("begin before the approval", g.main([*early, "begin"]) == 0)
    check("a report before the candidate's runs are made is refused", g.main([*early, "report"]) == 2)
    with open(os.devnull, "w") as quiet:
        keep, sys.stdout = sys.stdout, quiet
        try:
            new = g.the_candidate(json.loads(out.read_text()), json.loads((g.rec_dir(t, run) / "scoring.json").read_text()))
            runs(run, new, stored(LIFT / "eval" / x["tag"]), stored(LIFT / "eval" / x["near"]), 0.06)
        finally:
            sys.stdout = keep
    check("the runs of the candidate", g.open_runs(run) == [])
    check("a run that is finished is not made again", g.main([*early, "run-start", "--of", run, "--unit", "r1/msv_id", "--gpu", "0", "--gpu-mem", g.RUN_MEM, "--pid", "1"]) == 2)
    check("pending", g.main([*early, "pending", "--runs", run, "--out", str(tmp / "pending.jsonl")]) == 0 and (tmp / "pending.jsonl").read_text() == "", "every answer has its verdict")
    check("report", g.main([*early, "report"]) == 0)
    r = json.loads(next(g.rec_dir(t, run).glob("own_*.json")).read_text())
    mean, e, spread_ = run_by_run(t, run, ref.name, json.loads(out.read_text())["P"]["active"])
    print("the means against own.py and est.py, run by run")
    for k, b in r["bars"].items():
        if k in mean:
            check(g.LABEL[k], abs(mean[k] - 100 * b["diff"]) < 0.0051, f"own.py {mean[k]:+.3f} (between runs {spread_[k]:.2f} apart), gate {100 * b['diff']:+.3f}")
    for w, n in (("new", "candidate"), ("old", t.ref)):
        check(f"E of {n}", abs(e[w] - 100 * r["E"][n]["E"]) < 0.00051, f"est.py {e[w]:.4f}, gate {100 * r['E'][n]['E']:.4f}")
    for u in mg.X7_UTILS:
        d = g.ROOT / run / f"dry_run_{u}"
        d.mkdir()
        rec = json.loads((X3_PREDS / f"dry_run_{u}" / "dry_run.json").read_text())
        (d / "dry_run.json").write_text(json.dumps({**rec, "repo": str(pkg)}))
        (d / "moe_kernel.txt").write_text((X3_PREDS / f"dry_run_{u}" / "moe_kernel.txt").read_text())
        os.utime(d / "dry_run.json", (clock[0].timestamp(),) * 2)
    (g.ROOT / run / "package.txt").write_text(f"{pkg}\n")
    check("final before the look is refused", g.main([*track, "decide", "--phase", "final"]) == 2)
    check("prelook", g.main([*track, "decide", "--phase", "prelook"]) == 0)
    check("a second prelook is refused", g.main([*track, "decide", "--phase", "prelook"]) == 2)
    check("a look for another run is refused", g.main([*track, "take-look", "--run", f"{run}2"]) == 2)
    check("take-look", g.main([*track, "take-look", "--run", run]) == 0)
    check("a second look is refused", g.main([*track, "take-look", "--run", run]) == 2)
    pre = v.sha256_file(g.rec_dir(t, run) / "prelook.json")
    agg = v.DEV_SCORES / f"{run}{v.DEV_TAG}.json"
    end = clock[0] + dt.timedelta(minutes=9)
    agg.write_text(json.dumps(made_up_score(run, str(pkg), end)))
    os.utime(agg, (end.timestamp(), end.timestamp()))

    def line(at, x):
        return f"{at:%Y-%m-%dT%H:%M:%S}\t{g.JOB_CALLER}\t{x}\n"
    v.DEV_ACCESS_LOG.write_text(line(clock[0], f"MOE-DEV-LOOK-START cand={t.name} run={run} prelook_sha256={pre}")
                                + line(end, f"MOE-DEV-LOOK-END cand={t.name} run={run} rc=0 aggregate_sha256={v.sha256_file(agg)}"))
    clock[0] = end + dt.timedelta(minutes=1)
    check("final", g.main([*track, "decide", "--phase", "final"]) == 0)
    check("nothing was written outside the temporary folder", not (g.W / "eval_l24" / run).exists() and first <= clock[0])
    for n in ("prelook.txt", "final.txt"):
        print(f"----- {n}\n" + (g.rec_dir(t, run) / n).read_text())


def made_up_score(run: str, package: str, at: dt.datetime) -> dict:
    """A score file in dev_score.py's form with invented numbers."""
    n, right, counting = {"counting": 207, "other": 2900}, 1200, 160
    T = (right + counting) / 3107
    return {"run": run + v.DEV_TAG, "model": package, "dev_snapshot": v.og().DEV_SNAPSHOT, "field_judge_version": v.og().FACT_JUDGE_VERSION, "n_items": 3107,
            "scored_at": at.replace(tzinfo=None).isoformat(), "base_score_C_source": v.og().DEV_C_SOURCE, "base_score_0.8T_0.2C": round(0.8 * T + 0.2 * 0.79, 4),
            "pass1": {"n": 3107, "unjudged": 0, "accuracy_strict": round(T, 4), "status_counts": {"ok": 3106, "no_json_object": 1},
                      "by_task": {"counting": {"n": n["counting"], "acc": round(counting / 207, 4)}, "other": {"n": n["other"], "acc": round(right / 2900, 4)}}},
            "pass2": {"judge": {"field_credit_strict": 0.79, "missing_verdicts": 0, "hedged_scored_0": {"strict": 0}}}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("own", "same", "chain"))
    ap.add_argument("tag", nargs="?")
    ap.add_argument("--active", type=int)
    a = ap.parse_args()
    os.chdir(g.REPO)
    os.umask(0o077)
    with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as d:
        sandbox(Path(d))
        if a.what == "own":
            own(a.tag or "x5x5c", a.active)
        elif a.what == "same":
            same(int(a.tag or 3))
        else:
            chain(int(a.tag or 3), Path(d))
    print("REHEARSAL", "OK" if OK else "FAILED")
    return 0 if OK else 1


if __name__ == "__main__":
    sys.exit(main())
