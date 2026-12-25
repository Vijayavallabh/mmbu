"""Rehearsal of Track 2's look with three runs of each model: the whole job look3.sh with the real packages, the real engine, the real judge and the pinned scorer, but on
a stand-in set of our own questions and in a stand-in folder tree. The dev set is never touched: every path to it, to the scores and to the access log points into
the tree, also in the scorer and in its guard.

  rehearse_look3.py DIR --gpus "3 4" [--new CANDIDATE.json] [--stop] [--break] [--build-only]
      DIR        a new folder for the tree, below /home/prachh/work/tmp
      --gpus     from 3, 4, 5 and 6 (the look itself uses 0, 1, 2 and 7). Their real locks are held by this script from start to end; our placeholder may stay
      --new      the candidate file of the new model (default: the one that PINS.txt names)
      --stop     the job is stopped after its first runs (kill <pid>) and started again
      --break    one engine is killed in the middle of a run
      --build-only   makes the tree, checks its places and asks the job's 'check'; no GPU is used
Real are: look3.sh, score_l24.sh, score_moe.sh, look3.py, the scorer dev_score with parser and judge, both packages with their sums, the freeze, vLLM, nvidia-smi.
Made up are: the user's yes, the pins, the gate's prelook, the 32 questions (from our own MSV sets), the check of eval/ (its copy here has other paths).
It prints no number of a model. About 25 minutes on two GPUs.

  cd <this checkout> && env -u VIRTUAL_ENV PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= TMPDIR=/home/prachh/work/tmp \\
      uv run --project /home/prachh/v/mmbu-moe --no-sync python tools/l24/rehearse_look3.py /home/prachh/work/tmp/<new folder> --gpus "3 4" --stop --break
"""
import argparse
import collections
import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO, W, MOE, MAIN = HERE.parents[1], "/home/prachh/work/mmbu", "/home/prachh/v/mmbu-moe", "/home/prachh/v/mmbu"
COMMIT, OTHERS, COUNTING, RC5 = "cf3445ebef3544cb974ee48926554502da9efa38", 24, 8, "reference_t2_rc5"
PLACES = {}                                                                  # where the scorer of the tree looks for its set and keeps the answers, as it says itself
FIELDS = {"body_part": "body_part", "medical_domain": "medical_domain", "modality": "modality", "specimen": "specimen", "submodality": "submodality", "stain": "stain"}
OK = True

BOOKS = r'''"""look3.py in the stand-in tree: its real code; the pins, the yes and the gate's prelook are made up."""
import dataclasses, datetime as dt, importlib.util, json, sys
sys.dont_write_bytecode = True
from pathlib import Path
spec = importlib.util.spec_from_file_location("look3", "@HERE@/look3.py")
look = sys.modules["look3"] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(look)
g, W = look.g, Path("@TREE@/W")
v, t = g.v, g.TRACKS[2]
pins = v.parse_pins((look.REPO / g.PINS_REL).read_text())[0]
ref, old = g.reference_package(t, pins), g.reference_on_dev(t, pins)
g.ROOT, v.LOGS, v.DEV_SCORES, v.DEV_ACCESS_LOG = W / "eval_l24", W / "logs", W / "logs/dev_scores", W / "logs/dev_access.log"
v.DEV_N, v.DEV_N_COUNTING, v.DEV_N_OTHER, g.DEV_N, g.DEV_N_OTHER = @N@, @COUNTING@, @N@ - @COUNTING@, @N@, @N@ - @COUNTING@
now, h = dt.datetime.now(look.CET), dt.timedelta(hours=1)
look.BEGIN_BY, g.FROZEN_BY, look.GPUS = now + h, now + 9 * h, (3, 4, 5, 6)
c = json.loads((W / "scratch/lift24/gate/T2.json").read_text())


def state():
    recs = g.records(t, c["run"])
    m = {"new": {"run": c["run"], "package": c["package"], "digest": g.digest_of(g.model_files(c["package"]))}, "rc5": {"run": g.reference_name(t), "package": ref, "digest": g.digest_of(g.model_files(ref))}}
    yes = {"approved": True, "at": "2026-12-25T21:00:00+01:00", "words": "made up for the rehearsal", "commit": "0" * 40, "committed_at": "x", "text_last_changed_at": "x"}
    return look.State({"made up": "for the rehearsal"}, yes, pins, {"at": "x", "words": "made up", "commit": g.MAIN_REF}, c, "0" * 64, recs, m)


def take(a, t):
    if g.lock_file(t).exists():
        raise g.Refused("there is one look per track")
    g.write_once(g.lock_file(t), json.dumps({"track": 2, "X": a.run, "at": g.mg.iso(g.now()), "prelook_sha256": g.records(t, a.run)["prelook"]["_sha256"], "package": c["package"]["dir"], "note": "rehearsal"}))
    return 0


text = look.addendum(look.TEXT_COMMIT)
look.state, look.addendum, g.COMMANDS["take-look"], g.reference_on_dev = state, lambda rev: text, take, lambda t, pins: old
look.missing_for_the_look = lambda: ([], "a rehearsal", "")
g.standing = lambda t, pins, c, sha, recs: g.authorized(recs)
if __name__ == "__main__":
    sys.exit(look.main(sys.argv[1:]))
'''
GATE = r'''"""The gate in the stand-in tree: it says yes and writes a made-up authorization."""
import datetime as dt, json, sys
from pathlib import Path
W, a = Path("@TREE@/W"), sys.argv[1:]
c = json.loads((W / "scratch/lift24/gate/T2.json").read_text())
if a[2:] == ["decide", "--phase", "prelook"]:
    d = W / "eval_l24/gate/T2" / c["run"]
    d.mkdir(parents=True, exist_ok=True)
    (d / "prelook.json").write_text(json.dumps({"status": "LOOK_AUTHORIZED", "X": c["run"], "plan": {"k4_latest": "2099-01-01T00:00:00+01:00"}, "written_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                                                "package": {"layers": c["layers"], "vocab_rows": c["vocab_rows"], **c["P"], "origin": {"steps": [], "data_and_logs_checked": True}}}))
sys.exit(0)
'''


def check(what: str, good: bool, more: str = "") -> None:
    global OK
    OK &= bool(good)
    print(f"  {'ok    ' if good else 'WRONG '} {what}{': ' + more if more else ''}", flush=True)


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def put(p: Path, text: str) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p


def questions(d: Path) -> int:
    """The stand-in set in the form of the dev set's records (the fields that dev_score reads), from our own validation questions."""
    rows = [json.loads(x) for x in open(f"{W}/msv/v1cu/items_f_f2.jsonl")]
    count = [json.loads(x) for x in open(f"{W}/msv/counting_m1_v1/items_f2.jsonl")][:COUNTING]
    meta = {}
    for x in open(f"{W}/msv/v1cu/metadata_items_f2.jsonl"):
        r = json.loads(x)
        meta.setdefault(r["dataset_id"], r["metadata_gt"])
    kinds, take = collections.defaultdict(list), []
    for r in rows:
        if r["dataset_id"] in meta and len(kinds[r["task"].split("|")[0]]) < OTHERS // 4 + 1 and r["dataset_id"] not in {x["dataset_id"] for x in kinds[r["task"].split("|")[0]]}:
            kinds[r["task"].split("|")[0]].append(r)
    while len(take) < OTHERS:
        for k in sorted(kinds):
            if kinds[k] and len(take) < OTHERS:
                take.append(kinds[k].pop(0))
        if not any(kinds.values()):
            take += [r for r in rows if r not in take][:OTHERS - len(take)]
    (d / "images").mkdir(parents=True)
    with open(d / "metadata.jsonl", "w") as f:
        for i, r in enumerate([*take, *count]):
            img = f"images/{i:03d}{Path(r['image']).suffix}"
            shutil.copyfile(r["image"], d / img)
            gt = meta.get(r["dataset_id"], {"modality": "ct"})
            f.write(json.dumps({"unique_id": f"stand-in-{i:03d}", "file_name": img, "question": r["question"], "task": r["task"], "options": json.dumps(r["options"]) if r.get("options") else "",
                                "answer": json.dumps(r["gt_boxes"]) if r["task"].startswith("object detection") else str(r["answer"]), **{f"metadata_{FIELDS[k]}": str(x) for k, x in gt.items() if k in FIELDS}}) + "\n")
    return len(take) + len(count)


def tree(d: Path, new: Path) -> dict:
    """The stand-in folders: d/W for /home/prachh/work/mmbu, d/moe for the checkout that scores, d/l24 for this checkout."""
    w, moe, l24 = d / "W", d / "moe", d / "l24"

    def sub(t):
        return re.sub(MAIN + r"(?![\w-])", str(d / "main"), t.replace(MOE, str(moe)).replace(W, str(w)))
    for x in ("logs/dev_scores", "eval_moe/locks", "scratch/larger_models/locks", "scratch/lift24/full/locks", "scratch/lift24/loan/loan", "scratch/lift24/gate", "scratch/coordinator/jobs"):
        (w / x).mkdir(parents=True)
    put(w / "logs/dev_access.log", "")
    os.chmod(w / "logs", 0o700)
    shutil.copyfile(f"{W}/scratch/lift24/loan/loan/reservation.pid", w / "scratch/lift24/loan/loan/reservation.pid")
    # the checkout that scores: the committed code with other places
    moe.mkdir()
    tar = subprocess.run(["git", "-C", MOE, "archive", "HEAD", "eval", "train", "data_engine", "configs", "tools/moe/PINS.txt", "pyproject.toml", "uv.lock"], capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(moe)], input=tar, check=True)
    changed = 0
    for f in [*moe.glob("eval/**/*.py"), moe / "data_engine/guard.py", moe / "configs/denylist.yaml"]:
        t = f.read_text()
        if W in t:
            f.write_text(t.replace(W, str(w)))
            changed += 1
    (moe / "envs").symlink_to(f"{MOE}/envs"), (moe / ".venv").symlink_to(f"{MOE}/.venv")
    left = [f for f in [*moe.glob("eval/**/*.py"), moe / "data_engine/guard.py", moe / "configs/denylist.yaml"] if W in f.read_text()]
    check("no path of the scorer or of its guard leads out of the tree", not left and changed > 4, f"{changed} files changed")
    # what the job will import, asked in its own environment; nothing is opened
    ask = ("import eval.harness_replica.sanity.dev_score as a, eval.harness_replica.sanity.dev_access as b, data_engine.guard as c; "
           f"print(b.snapshot_dir('{COMMIT}'), a.RUNS, a.__file__, a.DEV, a.ROOT, a.SCORES, b.DEV, c.__file__, c._log_dir(), *c.rules()['quarantined_paths'])")
    r = subprocess.run(["bash", "-c", 'source envs/train/env.sh && exec uv run --project envs/train --no-sync python -c "$0"', ask], cwd=moe, capture_output=True, text=True,
                       env={k: x for k, x in os.environ.items() if k not in ("VIRTUAL_ENV", "MMBU_LOG_DIR")} | {"CUDA_VISIBLE_DEVICES": ""})
    seen = r.stdout.split()
    check("the scorer that the job will run lies in the tree, with every place it uses", len(seen) >= 10 and all(x.startswith(f"{d}/") for x in seen), r.stderr[-300:] if r.returncode else f"{len(seen)} places")
    if not OK:
        raise SystemExit("REHEARSAL FAILED: the tree is not closed; nothing was run")
    PLACES.update(set=Path(seen[0]), runs=Path(seen[1]))
    n = questions(PLACES["set"])
    # the jobs
    mark, real = 'if [ "${SCORE_MOE_TEST:-0}" = 1 ]', Path(W) / "scratch/coordinator/jobs/score_moe.sh"
    old = put(w / "scratch/coordinator/jobs/score_moe.sh", sub(real.read_text()).replace(mark, "eval_frozen() { true; }\n" + mark))
    job = put(l24 / "tools/l24/score_l24.sh", sub((HERE / "score_l24.sh").read_text()).replace(sha(real), sha(old)))
    text = (HERE / "look3.sh").read_text()
    assert text.count(sha(HERE / "score_l24.sh")) == 1 and text.count("0|1|2|7) ;;") == 1
    put(l24 / "tools/l24/look3.sh", sub(text).replace(sha(HERE / "score_l24.sh"), sha(job)).replace("0|1|2|7) ;;", "3|4|5|6) ;;"))
    put(l24 / "tools/l24/look3.py", BOOKS.replace("@HERE@", str(HERE)).replace("@TREE@", str(d)).replace("@N@", str(n)).replace("@COUNTING@", str(COUNTING)))
    put(l24 / "tools/l24/l24_gate.py", GATE.replace("@TREE@", str(d)))
    cand = w / "scratch/lift24/gate/T2.json"
    shutil.copyfile(new, cand)
    put(l24 / "tools/l24/PINS.txt", f"SCORE_JOB_SHA256={sha(job)}\nOLD_PINS_SHA256={sha(moe / 'tools/moe/PINS.txt')}\nT2_CANDIDATE={sha(cand)}  {cand}\n")
    return json.loads(cand.read_text())


def hold(gpus: list[str]) -> list:
    """Every real lock of these GPUs, as l24_lock takes them, without waiting."""
    out = []
    for g in gpus:
        own = Path(W) / f"scratch/lift24/full/locks/gpu{g}.lock"
        more = [Path(W) / x / f"locks/gpu{g}.lock" for x in ("eval_v96", "eval_v95", "eval_moe", "scratch/larger_models")]
        for f in [own, *(x for x in more if x.exists())]:
            h = open(f, "a" if f == own else "r")
            try:
                fcntl.flock(h, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                raise SystemExit(f"GPU {g}: {f} is held by another job: no rehearsal now") from None
            out.append(h)
    return out


def ours(pattern: str, d: Path) -> list[int]:
    """The processes of this rehearsal whose command matches."""
    out = []
    for p in Path("/proc").iterdir():
        if p.name.isdigit():
            try:
                cmd = (p / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
                cwd = os.readlink(p / "cwd")
            except OSError:
                continue
            if re.search(pattern, cmd) and cwd.startswith(str(d)):
                out.append(int(p.name))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--gpus", required=True)
    ap.add_argument("--new", type=Path)
    ap.add_argument("--stop", action="store_true")
    ap.add_argument("--break", dest="break_", action="store_true")
    ap.add_argument("--build-only", action="store_true")
    a = ap.parse_args()
    d, gpus = a.dir.absolute(), a.gpus.split()
    if not d.is_relative_to("/home/prachh/work/tmp") or d.exists() or not gpus or not set(gpus) <= set("3456"):
        raise SystemExit("DIR must be a new folder below /home/prachh/work/tmp, --gpus from 3, 4, 5 and 6")
    os.umask(0o077)
    new = a.new or Path(next(x.split("  ", 1)[1] for x in (HERE / "PINS.txt").read_text().splitlines() if x.startswith("T2_CANDIDATE=")))
    locks = [] if a.build_only else hold(gpus)
    print(f"rehearsal in {d}, GPUs {a.gpus}, real locks held ({len(locks)}), new model {new}", flush=True)
    d.mkdir()
    c = tree(d, new)
    run, w = c["run"], d / "W"
    g_dir, log = w / f"eval_l24/gate/T2/{run}", w / "logs/look3_T2.log"
    env = {k: x for k, x in os.environ.items() if k not in ("VIRTUAL_ENV", "CUDA_VISIBLE_DEVICES", "MMBU_LOG_DIR")}
    broken, t0 = [], time.time()
    r = subprocess.run(["bash", str(d / "l24/tools/l24/look3.sh"), "check"], env=env, capture_output=True, text=True)
    check("the job's check", r.returncode == 0, (r.stdout + r.stderr)[-300:].strip())
    if a.build_only or not OK:
        print("REHEARSAL", "BUILT" if OK else "FAILED")
        return 0 if OK else 1

    def breaker():
        """Kills the engine of the judge of the first run of rc5 while it loads."""
        while not broken and time.time() - t0 < 3600:
            for p in ours(rf"^\S*python3? -m eval\.harness_replica\.sanity\.dev_score .* judge --run {RC5}_look3_run\d ", d):
                time.sleep(30)                                               # it has taken memory on the GPU by then
                try:
                    os.kill(p, signal.SIGKILL)
                    broken.append(p)
                except OSError:
                    continue
            time.sleep(1)

    def start():
        return subprocess.Popen(["bash", str(d / "l24/tools/l24/look3.sh"), "go"], env={**env, "GPUS": a.gpus, "DEADLINE": f"@{int(time.time()) + 6 * 3600}"}, start_new_session=True,
                                stdout=open(d / "outer.log", "a"), stderr=subprocess.STDOUT)
    if a.break_:
        threading.Thread(target=breaker, daemon=True).start()
    p = start()
    if a.stop:
        while p.poll() is None and len(list((g_dir / "look3").glob("*_run?.json"))) < 1:
            time.sleep(2)
        if p.poll() is None:
            os.kill(p.pid, signal.SIGTERM)
            p.wait()
            print("  the job was stopped after its first finished run", flush=True)
            while (code := start()).wait() == 1 and "another job for Track 2 holds" in (d / "outer.log").read_text().splitlines()[-1]:
                time.sleep(10)
            p = code
    code = p.wait()
    print((d / "outer.log").read_text()[-1500:])
    print(log.read_text())
    check("the job ended well", code == 0, f"exit {code}, {(time.time() - t0) / 60:.0f} minutes")
    if not (g_dir / "final.json").is_file():
        check("a decision", False)
        return 1
    f = json.loads((g_dir / "final.json").read_text())
    runs = f["look"]["runs"]
    check("six runs, three of each model", sorted((r["model"], r["run"]) for r in runs) == [(m, k) for m in ("new", "rc5") for k in (1, 2, 3)])
    check("a pair on one GPU", all(len({r["gpu"] for r in runs if r["run"] == k}) == 1 for k in (1, 2, 3)), ", ".join(f"{r['model']} {r['run']}: GPU {r['gpu']}, {r['minutes']} min" for r in runs))
    check("the run that was killed was made again as a whole", len(f["look"]["broke_off_and_made_again"]) == len(broken) == int(a.break_), "; ".join(f"{r['name']}: {r['why']}" for r in f["look"]["broke_off_and_made_again"]))
    access = (w / "logs/dev_access.log").read_text()
    names = [r["name"] for r in [*runs, *f["look"]["broke_off_and_made_again"]]]
    check("one START and one END line for every run", all(len(re.findall(rf"\tMOE-DEV-LOOK-{x} cand=T2 run={n} ", access)) == 1 for x in ("START", "END") for n in names) and access.count("DEV-LOOK") == 2 * len(names))
    check("the scorer's guard wrote its lines into the tree", all(f"/runs/{r['name']}@cf3445ebef35/pass1.jsonl" in access for r in runs) and f"\t{W}/" not in access)
    texts = {n: (w / f"logs/eval_dev_{n}@cf3445ebef35.log").read_text(errors="replace") for n in names}
    engine = {n: re.findall(r"Initializing a V1 LLM engine .*?with config: model='([^']*)'", t) for n, t in texts.items()}
    check("every run is one new start of the engine with its own package, and two of the judge", all(engine[r["name"]][0] == r["package"]["dir"] and engine[r["name"]].count(r["package"]["dir"]) == 1 and len(engine[r["name"]]) == 3
                                                                                                       for r in runs), str(sorted({len(x) for x in engine.values()})))
    again, shown = [], []
    for r in runs:
        s = json.loads((w / f"logs/dev_scores/{r['name']}@cf3445ebef35.json").read_text())
        T = sum(round(x["n"] * x["acc"]) for x in s["pass1"]["by_task"].values()) / s["pass1"]["n"]
        again.append(abs(T - r["numbers"]["T"]) < 1e-12 and r["numbers"]["base"] == s["base_score_0.8T_0.2C"] and r["numbers"]["C"] == s["pass2"]["judge"]["field_credit_strict"] and s["model"] == r["package"]["dir"]
                     and s["dev_snapshot"] == PLACES["set"].name and s["pass1"]["unjudged"] == 0)
        for k in ("base_score_0.8T_0.2C", "accuracy_strict", "field_credit_strict"):
            shown += [n for n, t in texts.items() if k in t] + (["look3_T2.log"] if k in log.read_text() else [])
    check("the numbers of the record are those of the score files", all(again))
    check("no score in any log", not shown, ", ".join(sorted(set(shown))))
    mean = {m: sum(r["numbers"]["base"] for r in runs if r["model"] == m) / 3 for m in ("new", "rc5")}
    check("the bar on base decides on the means", f["bars"]["BASE"]["passed"] == (mean["new"] >= mean["rc5"] - 1e-15) and abs(f["bars"]["BASE"]["candidate"] - mean["new"]) < 1e-12)
    replies = {r["name"]: (PLACES["runs"] / f"{r['name']}@{COMMIT[:12]}/pass1.jsonl").read_text() for r in runs}
    check("the runs of one model answered for themselves", all(len({json.loads(x)["uid"] for x in t.splitlines()}) == OTHERS + COUNTING for t in replies.values()), f"{len(set(replies.values()))} different sets of answers in 6 runs")
    check("nothing goes on after the end", not ours(".", d))
    print("REHEARSAL", "OK" if OK else "FAILED")
    return 0 if OK else 1


if __name__ == "__main__":
    sys.exit(main())
