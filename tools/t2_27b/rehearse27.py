"""Rehearsal of the 27B's scoring on TRAINING rows (sft/v94), on one free GPU, about 20 minutes. No approval is needed: it scores no
fine-tuned model and none of our evaluation sets, opens no dev file and writes only to judge27/rehearsal/<time>.

  cd /home/prachh/work/mmbu/scratch/larger_models/judge27/code && env -u VIRTUAL_ENV CUDA_VISIBLE_DEVICES= \\
      uv run --no-sync python tools/t2_27b/rehearse27.py --gpu <0|1|2|7>

It goes the real way: score27's scheduler, the wrapper (engine27) and eval/'s own code, beside a stand-in of the reservation's size:
run_official (both passes) with the stock 27B, thinking off; dev_score infer, judge, judge-meta and score on made-up records
with the stock 27B in both modes and the stock 9B in both. Then it checks the wrapper's records, that every item is answered, judged
and scored, the thinking modes, and the highest memory use. PASSED or FAILED is in result.json; the numbers in it mean nothing.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import random  # noqa: E402
import signal  # noqa: E402
import subprocess  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.t2_27b import gate27 as g  # noqa: E402
from tools.t2_27b import score27 as s  # noqa: E402

TRAIN = g.W / "sft" / "v94" / "full.jsonl"
N_P1, N_P2, N_DEV = 64, 32, 48
MAX_MINUTES = 45
GPU_MIB = 81559


def standin(pidfile: Path) -> int:
    """1 GiB and a CUDA context: about what the reservation holds on each of GPUs 3-6."""
    import torch
    x = torch.empty(1 << 30, dtype=torch.uint8, device="cuda:0")
    torch.cuda.synchronize()
    pidfile.write_text(str(os.getpid()))
    signal.sigwait({signal.SIGTERM, signal.SIGINT})
    del x
    return 0


def training_rows(seed: int = 11) -> tuple[list[dict], list[dict]]:
    """(questions with the harness's JSON container, metadata requests), without thinking, one image each."""
    from data_engine.guard import assert_not_quarantined
    assert_not_quarantined(TRAIN)
    rng, size, q, m = random.Random(seed), TRAIN.stat().st_size, {}, {}
    with open(TRAIN, "rb") as f:
        while len(q) < N_P1 or len(m) < max(N_P2, N_DEV):
            f.seek(rng.randrange(size))
            f.readline()
            r = json.loads(f.readline() or b"{}")
            if len(r.get("images") or []) != 1:
                continue
            ask, ans = r["messages"][-2]["content"].replace("<image>", "").strip(), r["messages"][-1]["content"]
            try:
                a = json.loads(ans)
            except ValueError:
                continue
            tail = '\n\nRespond with a single JSON object with keys "final_answer"'
            if tail in ask and "final_answer" in a and len(q) < N_P1:
                box = isinstance(a["final_answer"], list)
                q[r["images"][0]] = {"question": ask.split(tail)[0], "answer": str(a["final_answer"]), "image": r["images"][0],
                                     "task": "object detection" if box else "classification"}
            elif "predicted_metadata" in a and len(m) < max(N_P2, N_DEV):
                meta = {k.replace(" ", "_"): v for k, v in a["predicted_metadata"].items() if v and v != "unknown"}
                if meta.get("modality"):
                    m[r["images"][0]] = {"image": r["images"][0], "metadata_gt": meta}
    for p in (*q, *m):
        assert_not_quarantined(p)
    return list(q.values()), list(m.values())


def write_inputs(root: Path) -> None:
    from eval.harness_replica.sanity.dev_score import LIVE
    q, m = training_rows()

    def dump(p: Path, rows):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    dump(root / "p1.jsonl", [{"id": f"r{i}", "options": [], **x} for i, x in enumerate(q)])
    dump(root / "p2.jsonl", [{"id": f"m{i}", **x} for i, x in enumerate(m[:N_P2])])
    # made-up records in the form dev_score reads: training images, and a question about their modality
    dump(root / LIVE / "metadata.jsonl", [
        {"unique_id": f"u{i}", "file_name": x["image"], "task": "classification", "options": "",
         "question": "Which imaging modality produced this image?", "answer": x["metadata_gt"]["modality"],
         **{f"metadata_{k}": v for k, v in x["metadata_gt"].items()}} for i, x in enumerate(m[:N_DEV])])


class OneGpu(s.Gpus):
    """One GPU of ours beside the stand-in."""
    standin_pid = None
    end = 0.0

    def __post_init__(self):
        if len(self.ids) != 1 or self.ids[0] not in (0, 1, 2, 7):
            raise g.Refused("--gpu must be 0, 1, 2 or 7")

    loaned = False

    def problem(self):
        return "judge27/STOP exists" if s.STOP.exists() else "45 minutes are over" if time.time() > self.end else None

    def busy(self, i):
        used, pids = s.gpu_state(i)
        other = set(pids) - {self.standin_pid}
        return f"GPU {i} is in use ({used} MiB)" if other or used >= (2048 if self.standin_pid else 100) else None

    def acquire(self):
        for p in [s.GPU_LOCKS / f"gpu{self.ids[0]}.lock"] + (s.GPU0_LOCKS if self.ids == [0] else []):
            f = s.take(p, ours=p.parent == s.GPU_LOCKS)
            if f is None:
                raise g.Refused(f"another job holds {p}")
            if f:
                self.locks.append(f)
        for k in range(3):
            if self.busy(self.ids[0]):
                raise g.Refused(self.busy(self.ids[0]))
            time.sleep(s.EMPTY_GAP if k < 2 else 0)


def models(root: Path) -> dict[str, tuple[Path, str, tuple[int, ...]]]:
    off = root / "stock27_off"
    return {"r27_think": (g.SNAP27, "on", (1,)), "r27_nothink": (off, "off", (1, 2)), "r9_think": (g.SNAP9, "on", (1,)),
            "r9_nothink": (g.STOCK9_OFF, "off", (1,))}


def steps(root: Path) -> list[s.Step]:
    judge, log = g.pins()["JUDGE_SNAPSHOT"], s.LOG_DIR
    M = models(root)
    out = [s.Step("own", s.engine("own", "off", "run_official", "--model", str(M["r27_nothink"][0]), "--items", str(root / "p1.jsonl"),
                                  "--out", str(root / "own" / "p1.jsonl"), "--meta-items", str(root / "p2.jsonl"), "--meta-out",
                                  str(root / "own" / "p2.jsonl"), "--non-selection", "compat"), log / "own.log")]
    dev = ["-m", "tools.t2_27b.engine27", "--rehearsal-root", str(root), "dev_score"]
    for run, (model, thinking, passes) in M.items():
        rec = ["-m", "tools.t2_27b.engine27", "--thinking", thinking, "--record", str(g.RECORDS / f"dev_{run}.json"), *dev[2:]]
        out.append(s.Step(f"infer_{run}", [*rec, "infer", "--model", str(model), "--run", run, "--passes", *map(str, passes)],
                          log / f"{run}.log", ("own",)))
        need = [f"infer_{run}"]
        out.append(s.Step(f"judge_{run}", [*dev, "judge", "--run", run, "--model", judge], log / f"{run}.log", tuple(need)))
        need.append(f"judge_{run}")
        if 2 in passes:
            out.append(s.Step(f"judge_meta_{run}", [*dev, "judge-meta", "--run", run, "--model", judge], log / f"{run}.log", tuple(need)))
            need.append(f"judge_meta_{run}")
        out.append(s.Step(f"score_{run}", [*dev, "score", "--run", run], log / f"{run}.log", tuple(need), gpu=False, quiet=True))
    return out


def check(root: Path, peak: int) -> dict:
    """What the gate and the look need to be true, on the rehearsal's files. Returns the problems and the facts."""
    bad, M, P = [], models(root), g.pins()
    for name, model, thinking in [("own", M["r27_nothink"][0], "off")] + [(f"dev_{r}", m, t) for r, (m, t, _) in M.items()]:
        try:
            g.engine_ok(name, model, thinking)
        except g.Refused as e:
            bad.append(str(e))
    facts = {}
    for f, n in ((root / "own" / "p1.jsonl", N_P1), (root / "own" / "p2.jsonl", N_P2)):
        rows = [json.loads(x) for x in f.read_text().splitlines()]
        facts[f.stem] = {"n": len(rows), "truncated": sum(x["truncated"] for x in rows)}
        if len(rows) != n or any(x["opened_think"] is not False or x["max_new_tokens"] != 4096 for x in rows):
            bad.append(f"{f.name}: rows, thinking mode or token limit")
    for run, (model, thinking, passes) in M.items():
        a = g.load_json(root / "scores" / f"{run}.json", run)
        p1, st = a["pass1"], a["settings"]
        facts[run] = {"n": p1["n"], "judged": p1["judged"], "truncated": p1["truncated"], "timing_s": a["timing_s"]}
        if p1["n"] != N_DEV or p1["unjudged"] or st["vllm"] != P["VLLM_VERSION"] or a["model"] != str(model) or \
                bool(st["opened_think"]["1"]) != (thinking == "on"):
            bad.append(f"{run}: items, verdicts, vLLM, model or thinking mode")
        if 2 in passes and a["base_score_C_source"] != g.v95().og().DEV_C_SOURCE:
            bad.append(f"{run}: no judged Pass 2")
    if not 0 < peak < GPU_MIB - 512:
        bad.append(f"peak memory {peak} MiB leaves less than 512 MiB")
    return {"status": "FAILED" if bad else "PASSED", "problems": bad, "peak_mib": peak, "facts": facts}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    ap.add_argument("--gpu", type=int)
    ap.add_argument("--standin", type=Path, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.standin:
        return standin(a.standin)
    root = g.J27 / "rehearsal" / f"{g.now():%Y%m%dT%H%M%S}"
    s.STATE, s.LOG_DIR, g.RECORDS = root / "state", root / "logs", root / "engine"
    peak, helper, stop = [0], None, threading.Event()
    gpu = None
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(s.Stopped("SIGTERM")))
    t0 = time.time()
    try:
        gpu = OneGpu([a.gpu if a.gpu is not None else -1])
        gpu.end = t0 + 60 * MAX_MINUTES
        gpu.acquire()
        s.STATE.mkdir(parents=True)
        write_inputs(root)
        g.serving_folder(g.SNAP27, root / "stock27_off", g.off_template())
        pidfile = root / "standin.pid"
        helper = subprocess.Popen(s.command(["tools/t2_27b/rehearse27.py", "--standin", str(pidfile)]), cwd=s.CODE,
                                  env=s.child_env(a.gpu), start_new_session=True)
        while not pidfile.exists() or not pidfile.read_text():
            if helper.poll() is not None or time.time() > t0 + 600:
                raise RuntimeError("the stand-in did not start")
            time.sleep(1)
        gpu.standin_pid = int(pidfile.read_text())

        def watch():
            while not stop.wait(2):
                try:
                    peak[0] = max(peak[0], s.gpu_state(a.gpu)[0])
                except (subprocess.CalledProcessError, ValueError, IndexError):
                    pass
        threading.Thread(target=watch, daemon=True).start()
        s.run_steps(steps(root), gpu)
        res = check(root, peak[0])
    except g.Refused as e:
        print(f"rehearse27: REFUSED: {e}", file=sys.stderr)
        return 2
    except (s.Stopped, RuntimeError) as e:
        res = {"status": "FAILED", "problems": [str(e)], "peak_mib": peak[0]}
    finally:
        stop.set()
        if helper:
            s.end_group(helper)
        if gpu:
            gpu.release()
    res.update(minutes=round((time.time() - t0) / 60, 1), gpu=a.gpu, root=str(root))
    (root / "result.json").write_text(json.dumps(res, indent=1) + "\n")
    s.say(f"rehearsal {res['status']} in {res['minutes']} min, peak {res['peak_mib']} MiB: {res['problems']} ({root / 'result.json'})")
    return 0 if res["status"] == "PASSED" else 1


if __name__ == "__main__":
    sys.exit(main())
