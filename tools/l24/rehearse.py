"""Rehearsal of l24_gate.py on stored data. CPU only; reads no dev number, decides nothing, writes only into a temporary folder.

  own [TAG]     a scored model of scratch/lift24/eval against the uploaded one: x.. against X3 (default x5), f.. against rc5. Every single answer must be judged as
                scratch/lift24/sc.py judges it, and every number that own.py and est.py print must come out of the gate with the same digits. --active N: the
                parameters for E
  same 3|2      X3 against X3, rc5 against rc5: every difference must be exactly 0, so only the bar 'at least + 20 points' may fail
  chain 3|2     the whole way with a real model of this round, its records and its predictions: candidate file, begin, report, prelook, take-look, final. Track 3: x5
                with 67,067 vocabulary rows (scratch/lift24/trim/x5_v67); Track 2: f9. Made up are the approval, the dry runs and the look (log lines and score
                file, in the temporary folder)
The folders logs/dev_scores and logs/eval_dev_* are never opened or listed: every path to them points into the temporary folder.

  cd <this checkout> && env -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= TMPDIR=/home/prachh/work/tmp \\
      uv run --project /home/prachh/v/mmbu-moe --no-sync python tools/l24/rehearse.py own
"""
import argparse
import datetime as dt
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import l24_gate as g  # noqa: E402

MAIN = Path("/home/prachh/v/mmbu")
v, mg, LIFT = g.v, g.mg, g.LIFT
# track -> the training, the tag of its predictions, the folder that becomes the package
CHAIN = {3: ("x5_moe_p16", "x5v67", LIFT / "trim" / "x5_v67"), 2: ("f9_9b_p16", "f9", LIFT / "run97" / "f9_9b_p16" / "export")}
VOCAB = LIFT / "vocab" / "onepct" / "vocab_check.json"         # the calculation for the 67,067 rows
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


def link(root: Path, run: str) -> None:
    """A stored run's predictions under the candidate's name."""
    (g.ROOT / run).mkdir(parents=True)
    for s in g.SETS:
        for f in g.pred_files(root if isinstance(root, Path) else root[s], s):
            if f is not None:
                (g.ROOT / run / f.parent.name).symlink_to(f.parent)


def results(t, run: str, active: int) -> dict:
    """own_results on linked predictions (their age does not matter here)."""
    g.model_time = lambda d: dt.datetime(2026, 1, 1, tzinfo=g.CET)
    scoring = {"judge_pairs": v.Cache(g.history_pairs()).files, "written_at": "2026-01-01T00:00:00+01:00"}
    return g.own_results(t, pins_now(), {"run": run, "P": {"active": active}, "package": {"dir": "/"}}, scoring)


def helper(script: str, *args) -> str:
    """The output of one of the main session's helper scripts, in its own environment."""
    r = subprocess.run(["uv", "run", "--quiet", "--no-sync", "python", str(LIFT / script), *args], cwd=MAIN, capture_output=True, text=True,
                       env={k: x for k, x in os.environ.items() if k != "VIRTUAL_ENV"} | {"CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"})
    if r.returncode:
        raise SystemExit(f"{script} failed: {r.stderr[-500:]}")
    return r.stdout


def own(tag: str, active: int) -> None:
    t = g.TRACKS[2 if tag.startswith("f") else 3]
    run, active = f"{t.prefix}rehearsal", active or (2_640_758_128 if t.no == 3 else g.reference_size(t))
    link(LIFT / "eval" / tag, run)
    r = results(t, run, active)
    print("\n".join(g.own_text(t, r) + g.more_text(t, r)))
    print("answer by answer against scratch/lift24/sc.py")
    spec = importlib.util.spec_from_file_location("sc", LIFT / "sc.py")
    sc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sc)
    check("the same judge pairs in the same order", [tuple(map(str, p)) for p in sc.JP] == [tuple(map(str, p)) for p in g.history_pairs()], f"{len(sc.JP)} pairs")
    items = g.load_items(pins_now())
    cache = v.Cache(g.history_pairs())
    for name, files in ((tag, {s: g.pred_files(g.ROOT / run, s) for s in g.SETS}), (t.ref, {s: g.pred_files(g.REF_ROOT[t.no][s], s) for s in g.SETS})):
        side = g.score_side(name, files, items, cache)
        for s in ("msv_id", "new_v9_ext5", "new_v9_ext6", "new_v9_ext7", "unseen_v92"):
            a, miss = sc.p1(name, s)
            check(f"{name} {s}, Pass 1", a == side[s]["p1"] and miss == 0, f"{len(a)} answers")
            b = sc.p2(name, s)
            check(f"{name} {s}, Pass 2", {i: list(x.values()) for i, x in b.items()} == {i: [float(y) for y in x] for i, x in side[s]["p2"].items()}, f"{len(b)} questions")
    print("against the numbers that own.py prints")
    text, B, m = helper("own.py", tag, tag, t.ref), r["bars"], r["reported_only"]
    for k, rx in {"MSV_ID_P1": r"1 MSV-ID Pass 1: (\S+)", "MSV_ID_P2": r"1 MSV-ID Pass 2: (\S+)", "EXT5": r"1 ext5: (\S+)", "EXT6": r"1 ext6: (\S+)", "EXT7": r"1 ext7: (\S+)",
                  "PROXY": r"2 proxy without the two chance-level sets: (\S+)", "BOXES": r"3 boxes on MSV-ID: (\S+)", "CELL": r"4 gap test regions, cell \([^)]*\): (\S+)",
                  "NEIGHBOUR": r"4 gap test regions, neighbour \([^)]*\): (\S+)", "COUNTING": r"3 counting M1: (\S+)"}.items():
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
    run = f"{t.prefix}rehearsal"
    link(g.REF_ROOT[no], run)
    r = results(t, run, g.reference_size(t))
    zero = [k for k, b in {**r["bars"], **r["reported_only"], **r["older_readings"]}.items() if k != "FORMAT" and (b.get("diff") != 0 or b.get("range95") != (0.0, 0.0))]
    check(f"{t.ref} against itself: every difference is exactly 0", not zero, ", ".join(zero))
    failed = [k for k, b in r["bars"].items() if not b["passed"]]
    check("only the bar on the gap test fails", failed == ["CELL"], ", ".join(failed))
    check("both have the same E", r["E"]["candidate"] == r["E"][t.ref], f"{float(r['E'][t.ref]['E'] * 100):.3f}")
    f = r["bars"]["FORMAT"]
    check("form of the replies", f["passed"], f"{f['replies']:,} replies, cut off {f['cut_off']}, metadata fields absent {f['pass2_fields_absent']}")
    print("\n".join(g.own_text(t, r)[-2:]))


def chain(no: int, tmp: Path) -> None:
    training, tag, package = CHAIN[no]
    t, run, track = g.TRACKS[no], f"l24_t{no}_rehearsal", ["--track", str(no)]
    g.use(t)
    pkg = tmp / "package"                               # the trimmed folder as a finished package: no working files, and mmbu_eval.yaml
    pkg.mkdir()
    for f in package.iterdir():
        if g.SHARD_RX.fullmatch(f.name) or ((t.ref_package / f.name).is_file() and f.name != "mmbu_eval.yaml"):
            (pkg / f.name).symlink_to(f)
    (pkg / "mmbu_eval.yaml").symlink_to(t.ref_package / "mmbu_eval.yaml")               # links only: nothing here may write into a real package
    out = tmp / "candidate.json"
    clock = [dt.datetime(2026, 12, 25, 9, 0, tzinfo=g.CET)]
    g.now = lambda: clock[0]
    g.model_time = lambda d: dt.datetime(2026, 12, 25, 1, 0, tzinfo=g.CET)

    def make(to=tmp / "x.json", **kw):
        a = {"run": run, "what": "rehearsal with stored files", "choice": "rehearsal", "start": f"{t.ref}={mg.CKPT / t.ref_run / 'export'}", "data": g.W / "sft" / "v97b" / "full.jsonl",
             "log": LIFT / "run97" / training / "log", "export": LIFT / "run97" / training / "export", "package": pkg, "out": to, **({"vocab-check": VOCAB} if no == 3 else {}), **kw}
        return g.main([*track, "make-candidate", *(str(y) for k, x in a.items() if x is not None for y in (f"--{k}", x))])
    check("the log of another training is refused", make(log=LIFT / "run97" / CHAIN[5 - no][0] / "log") == 2)
    check("another start model is refused", make(start=f"x={mg.CKPT / g.TRACKS[5 - no].ref_run / 'export'}") == 2)
    check("other training data are refused", make(data=g.W / "sft" / "v96a" / "full.jsonl") == 2)
    if no == 3:
        check("fewer vocabulary rows without a calculation are refused", make(**{"vocab-check": None}) == 2)
    check("make-candidate", make(out) == 0)
    pins = {**pins_now(), f"{t.name}_CANDIDATE": f"{v.sha256_file(out)}  {out}", "INDEPENDENT_CHECK": "rehearsal"}
    appr = {"approved": list(g.ITEMS), "tracks": [3, 2], "at": "2026-12-25T08:00:00+01:00", "words": "made up for the rehearsal", "commit": g.MAIN_REF, "committed_at": clock[0]}
    g.require = lambda stage, tr, early=False: (dict(pins), None if early else appr)
    check("begin before the approval", g.main([*track, "--before-approval", "begin"]) == 0)
    link(LIFT / "eval" / tag, run)
    real = v.file_time
    v.file_time = lambda p: clock[0] if str(p).startswith(str(g.ROOT / run)) else real(p)       # as if the predictions had been made now
    check("pending", g.main([*track, "--before-approval", "pending", "--runs", run, "--out", str(tmp / "pending.jsonl")]) == 0)
    check("report", g.main([*track, "--before-approval", "report"]) == 0)
    for u in mg.X7_UTILS:
        d = g.ROOT / run / f"dry_run_{u}"
        d.mkdir()
        rec = json.loads((g._X3 / f"dry_run_{u}" / "dry_run.json").read_text())
        (d / "dry_run.json").write_text(json.dumps({**rec, "repo": str(pkg)}))
        (d / "moe_kernel.txt").write_text((g._X3 / f"dry_run_{u}" / "moe_kernel.txt").read_text())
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
            own(a.tag or "x5", a.active)
        elif a.what == "same":
            same(int(a.tag or 3))
        else:
            chain(int(a.tag or 3), Path(d))
    print("REHEARSAL", "OK" if OK else "FAILED")
    return 0 if OK else 1


if __name__ == "__main__":
    sys.exit(main())
