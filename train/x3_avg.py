"""X3 (docs/overhaul_addendum_x3_2026-12-23.md): the recipe, the snapshots of the run and their average WITHOUT the start model. Used by
train/chain_x3.sh; CPU only; no torch. Completeness of a save, links, resume, the comparison with the start model and the recomputed mean are
train/x2_avg.py's functions, unchanged.

  recipe    compare the chain's settings (JSON) field by field with this file's recipe, the start folder's record and the committed X3-RECIPE line
  live      the logged steps of the running training so far: rate on the curve, losses finite
  link      hard-link the weights of every complete checkpoint of a snapshot step into <run>/snapshots/checkpoint-<step>
  resume    print the checkpoint the next attempt starts from ('' = none); refuses if a snapshot would be lost or doubled
  trained   all steps done in time, losses finite, the rate on its curve at every logged step, the arguments the recipe's, all snapshots there
  export    export one snapshot (package.export, --base = the pruned base), verify it, compare it with the start folder
  verify    verify the average of the snapshots (made by package.soup), also against the start folder

The rate (transformers' warmup_stable_decay): from lr x r up to lr in the warm-up (3% of the steps), down to lr x r on a half cosine in
num_decay_steps, then lr x r to the end; r = min_lr_ratio. A resume carries the log history on, so one check covers every attempt.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from train import x2_avg as x2

CKPT = "/home/prachh/work/mmbu/ckpt"
MOE_HEAL = r"^model\.language_model\.layers\.[0-9]+\.mlp\.(experts\.gate_up_proj|gate\.weight|shared_expert\.(gate_proj|up_proj)\.weight)$"
FIXED = {   # the arguments the recipe leaves as in X and X2 (train/sft.sh)
    "warmup_ratio": 0.03, "weight_decay": 0.0, "adam_beta1": 0.9, "adam_beta2": 0.95, "max_grad_norm": 1.0, "gradient_accumulation_steps": 1,
    "per_device_train_batch_size": 1, "max_length": 16384, "packing": True, "padding_free": True, "bf16": True, "router_aux_loss_coef": 0.001,
    "freeze_vit": True, "freeze_aligner": True, "freeze_parameters_ratio": 1.0, "trainable_parameters_regex": MOE_HEAL, "tuner_type": "full",
    "logging_steps": 10, "save_total_limit": 1, "ignore_data_skip": False, "resume_only_model": False}


def recipe(k: int, form: str) -> dict:
    """The X3-RECIPE line for this K and form: the contract with the committed addendum and the gate."""
    return {"run": f"sft_t3_q36moe72_v96a_k{k}_x3", "start_model": f"{CKPT}/x3_start_k{k}", "k": k, "form": form, "teacher": None,
            "data": "/home/prachh/work/mmbu/sft/v96a/full.jsonl", "data_sha256": "7f1cf26e417b09760a20fa0b322ace4f789d43a2da992f796d6ac3edb3fa4473",
            "steps": 10256, "gpus": "0,1,2,7", "learning_rate": 1e-05, "lr_scheduler": "warmup_stable_decay",
            "lr_scheduler_kwargs": {"num_stable_steps": 0, "num_decay_steps": 4820, "min_lr_ratio": 0.5}, "warmup_ratio": 0.03, "seed": 44, "data_seed": 44,
            "save_steps": 1282, "snapshots": [5128, 6410, 7692, 8974, 10256],
            "average": "uniform, of the five snapshots: weight 1/5 each; the start model is not in it"}


def differences(got: dict, want: dict, what: str) -> list[str]:
    """Field by field; 44 and 44.0 count as equal, True and 1 or "44" and 44 do not."""
    def same(a, b):
        if isinstance(a, dict) and isinstance(b, dict):
            return set(a) == set(b) and all(same(a[q], b[q]) for q in a)
        if isinstance(a, list) and isinstance(b, list):
            return len(a) == len(b) and all(map(same, a, b))
        num = (int, float)
        return a == b and (type(a) is type(b) or (type(a) in num and type(b) in num))
    none = object()
    return [f"{what}: {f} is {'missing' if (g := got.get(f, none)) is none else json.dumps(g)}, not {'in the recipe' if (w := want.get(f, none)) is none else json.dumps(w)}"
            for f in sorted(set(got) | set(want)) if got.get(f, none) is none or want.get(f, none) is none or not same(got[f], want[f])]


def committed_line(text: str) -> dict:
    lines = [ln.strip().lstrip("->* `").rstrip("`") for ln in text.splitlines() if "X3-RECIPE: {" in ln]
    if len(lines) != 1 or not lines[0].startswith("X3-RECIPE: "):
        raise ValueError(f"{len(lines)} X3-RECIPE lines in the addendum, not one")

    def once(pairs):
        if len({q for q, _ in pairs}) != len(pairs):
            raise ValueError("a field twice in the X3-RECIPE line")
        return dict(pairs)
    return json.loads(lines[0].removeprefix("X3-RECIPE: "), object_pairs_hook=once)


def recipe_problems(settings: dict, strict: bool, start_verify: Path | None, addendum: str | None) -> list[str]:
    bad = []
    if strict:
        bad += [] if settings["k"] in (4, 5, 6) and settings["form"] in ("plain", "factor") else ["K must be 4, 5 or 6 and the form plain or factor"]
        bad += differences(settings, recipe(settings["k"], settings["form"]), "the settings")
    if start_verify:
        r = json.loads(start_verify.read_text())
        if (r.get("ok"), r.get("k"), r.get("form"), r.get("export_final")) != (True, settings["k"], settings["form"], settings["start_model"]):
            bad.append(f"{start_verify} does not say that {settings['start_model']} is the start model for K={settings['k']}, {settings['form']}")
    if addendum is not None:
        try:
            bad += differences(settings, committed_line(addendum), "against the committed X3-RECIPE line")
        except ValueError as e:
            bad.append(f"the addendum: {e}")
    return bad


# ---- the run ----------------------------------------------------------------------------------------------------------
def rate(step: int, lr: float, warm: int, kw: dict) -> float:
    r, d = kw["min_lr_ratio"], kw["num_decay_steps"]
    s = step - warm - kw["num_stable_steps"]
    f = step / warm if step < warm else 1.0 if s < 0 else 0.5 * (1 + math.cos(math.pi * s / d)) if s < d else 0.0
    return lr * (r + (1 - r) * f)


def off_curve(hist: list[tuple[int, float]], lr: float, warm: int, kw: dict, tol) -> list:
    return [(s, v) for s, v in hist if v is None or not abs(v - rate(s, lr, warm, kw)) <= tol(rate(s, lr, warm, kw))]


def live(run: Path, total: int, lr: float, warm: int, kw: dict) -> list[str]:
    """The log file rounds the rate to 8 decimals; the exact check is trained()'s."""
    f = max(run.glob("v*/logging.jsonl"), key=lambda p: int(p.parent.name[1:].split("-")[0]), default=None)
    rows, bad = [], []
    for ln in f.read_text().splitlines() if f else []:
        try:
            h = json.loads(ln)
            if "learning_rate" in h:
                rows.append((int(h["global_step/max_steps"].split("/")[0]), h))
        except (ValueError, KeyError):          # the line that is being written
            continue
    if any(not math.isfinite(h.get(q, 0.0)) for _, h in rows for q in ("loss", "grad_norm")):
        bad.append("a non-finite loss or gradient")
    off = off_curve([(s, h["learning_rate"]) for s, h in rows], lr, warm, kw, lambda v: 1e-8)
    return bad + ([f"learning rate off the curve at (step, rate) {off[:3]}"] if off else [])


def args_problems(d: Path, want: dict) -> list[str]:
    a = json.loads((d / "args.json").read_text())
    if isinstance(a.get("lr_scheduler_kwargs"), str):
        a["lr_scheduler_kwargs"] = json.loads(a["lr_scheduler_kwargs"])
    return differences({q: a.get(q) for q in want}, want, f"{d.parent.name}/{d.name}/args.json")


def trained(run: Path, steps: list[int], world: int, total: int, lr: float, kw: dict, want_args: dict, not_after: float) -> tuple[list[str], dict]:
    """Judged by the last checkpoint, its log history and the snapshots. A crash after that save changes nothing."""
    cks = x2.checkpoints(run)
    ck = next((c for c in reversed(cks) if x2.step_of(c) == total), None)
    if ck is None:
        return [f"no checkpoint at step {total} (the last one is at {max([x2.step_of(c) for c in cks], default=0)})"], {}
    why = x2.problem(ck, world)
    if why:
        return [f"{ck}: {why}"], {}
    bad, end = [], (ck / "trainer_state.json").stat().st_mtime
    if end > not_after:
        bad.append(f"DROPPED: the last step was saved at {datetime.fromtimestamp(end).astimezone().isoformat(timespec='seconds')}, too late")
    state = json.loads((ck / "trainer_state.json").read_text())
    if state["max_steps"] != total:
        bad.append(f"max_steps {state['max_steps']}, expected {total}")
    hist = [h for h in state["log_history"] if "learning_rate" in h]
    if any(h.get(q) is None or not math.isfinite(h[q]) for h in hist for q in ("loss", "grad_norm")):
        bad.append("a non-finite loss or gradient")
    lost = sorted({1, *range(10, total + 1, 10)} - {h["step"] for h in hist})
    if lost:
        bad.append(f"{len(lost)} steps are not logged, e.g. {lost[:3]}")
    warm = math.ceil(total * FIXED["warmup_ratio"])
    off = off_curve([(h["step"], h["learning_rate"]) for h in hist], lr, warm, kw, lambda v: 1e-6 * v)
    if off:
        bad.append(f"learning rate off the curve at (step, rate) {off[:3]}")
    for s in steps:
        d = run / "snapshots" / f"checkpoint-{s}"
        why = x2.snapshot_problem(d)
        bad += [f"snapshot {s}: {why}"] if why else args_problems(d, want_args)
    extra = {x2.step_of(p) for p in (run / "snapshots").glob("checkpoint-*")} - set(steps)
    if extra:
        bad.append(f"unexpected snapshots {sorted(extra)}")
    loss = [round(h["loss"], 4) for h in hist]
    return bad, {"steps": total, "attempts": len({c.parent for c in cks}), "checkpoint": str(ck), "warmup_steps": warm, "rates_checked": len(hist),
                 "first_losses": loss[:4], "last_losses": loss[-4:]}


# ---- the average --------------------------------------------------------------------------------------------------------
def verify_average(a) -> int:
    from package.soup import _sha256
    from tools.moe import verify_export as ve
    avg, start, bad = a.avg, a.x, []
    sib = Path(json.loads((a.parts[0].with_name(a.parts[0].name + "_verify.json")).read_text())["sibling"])
    rep = {"kind": "uniform average of the run's snapshots (package.soup); the start model is not in it", "checkpoint": str(a.checkpoint), "export": str(avg),
           "x": str(start), "x_verify": str(a.x_verify), "snapshots": [str(p) for p in a.parts], "sibling": str(sib), "base": str(a.base),
           "time": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
    soup = json.loads((avg / "soup_report.json").read_text())
    if [i["export"] for i in soup["ingredients"]] != [str(p) for p in a.parts] or soup["verify_ok"] is not True:
        bad.append(f"soup_report.json: not the {len(a.parts)} snapshots alone, or not ok")
    if [x2.step_of(p) for p in a.parts] != a.steps:
        bad.append(f"the parts are not the snapshots of steps {a.steps}")
    with ThreadPoolExecutor(8) as ex:
        shards = x2.weight_files(start)
        now = dict(zip([p.name for p in shards], ex.map(_sha256, shards)))
        rec = json.loads(a.x_verify.read_text())["tensors"]["sha256"]
        if now != {q: v for q, v in rec.items() if q.endswith(".safetensors")}:
            bad.append("the start model's weights are not the ones its record names")
        if any(i["safetensors_sha256"] == now for i in soup["ingredients"]):
            bad.append("the start model is in the average")
        files = sorted(p for p in avg.iterdir() if p.is_file())
        rep["tensors"] = {"sha256": dict(zip([p.name for p in files], ex.map(_sha256, files)))}
    if {q: v for q, v in rep["tensors"]["sha256"].items() if q.endswith(".safetensors")} != soup["soup_safetensors_sha256"]:
        bad.append("the weights changed since the average was written")
    rep["files"] = ve.check_files(avg, sib, True)
    rep["files"]["problems"] = [p for p in rep["files"]["problems"] if p != "unexpected files ['soup_report.json']"]
    others = [f.name for f in start.iterdir() if not f.name.endswith(".safetensors") and f.name not in x2.RECOMPUTED]       # config.json (K) among them
    rep["equal_to_x"] = {"files": sorted(others), "problems": [f"{n} differs from the start model's" for n in others
                                                               if not (avg / n).exists() or (avg / n).read_bytes() != (start / n).read_bytes()]}
    rep["dtypes"], rep["census"] = ve.check_dtypes(avg, a.base), ve.check_census(avg, x2._expect(a))
    rep["sibling_files"] = ve.check_sibling_files(avg, sib)
    er = json.loads((avg / "export_report.json").read_text())
    rep["export_report"] = {"ok": er.get("ok"), "problems": [] if er.get("ok") and er.get("census") == rep["census"]["census"]
                            else ["export_report.json is not ok or its census differs"]}
    rep["against_x"], rep["mean"] = x2.against_x(start, avg, a.trained), x2.mean_check(a.parts, avg, 1)
    rep["problems"] = bad + [p for k in ("files", "equal_to_x", "dtypes", "census", "sibling_files", "export_report", "against_x", "mean")
                             for p in rep[k]["problems"]]
    rep["ok"] = not rep["problems"]
    if rep["ok"]:
        os.rename(avg, a.final)
        rep["export_final"] = str(a.final)
    a.json.write_text(json.dumps(rep, indent=2) + "\n")
    c = rep["census"]["census"]
    print(json.dumps({"ok": rep["ok"], "problems": rep["problems"][:10], "total": c["total"], "active": c["active"], "k": (c["moe"] or {}).get("top_k"),
                      "mean_checked": rep["mean"]["tensors"], "untrained_identical": rep["against_x"].get("untrained_identical"),
                      "trained_changed": rep["against_x"].get("trained_changed")}))
    return 0 if rep["ok"] else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("recipe")
    p.add_argument("--settings", type=json.loads, required=True)
    p.add_argument("--strict", action="store_true", help="the settings must be this file's recipe")
    p.add_argument("--start-verify", type=Path, default=None)
    p.add_argument("--addendum", choices=("-",), default=None, help="read the addendum from stdin")
    ints = lambda s: [int(q) for q in s.split(",")]  # noqa: E731
    for c in ("live", "link", "resume", "trained"):
        p = sub.add_parser(c)
        p.add_argument("--run", type=Path, required=True)
        p.add_argument("--steps", type=ints, required=True)
        p.add_argument("--world", type=int, required=True)
        if c in ("live", "trained"):
            p.add_argument("--settings", type=json.loads, required=True)
            p.add_argument("--not-after", type=float, default=math.inf, help="unix time by which the last save must be there")
    for c in ("export", "verify"):
        p = sub.add_parser(c)
        p.add_argument("--x", type=Path, required=True, help="the start folder")
        p.add_argument("--base", type=Path, required=True)
        for n in ("experts", "top-k", "total", "active", "trained"):
            p.add_argument(f"--{n}", type=int, required=True)
        if c == "export":
            p.add_argument("--snapshot", type=Path, required=True)
            p.add_argument("--out", type=Path, required=True)
            p.add_argument("--sibling", required=True)
        else:
            p.add_argument("--avg", type=Path, required=True)
            p.add_argument("--final", type=Path, required=True)
            p.add_argument("--x-verify", type=Path, required=True)
            p.add_argument("--checkpoint", type=Path, required=True, help="the run's last checkpoint, for the record")
            p.add_argument("--steps", type=ints, required=True)
            p.add_argument("--json", type=Path, required=True)
            p.add_argument("parts", type=Path, nargs="+")
    a = ap.parse_args(argv)
    if a.cmd == "recipe":
        bad = recipe_problems(a.settings, a.strict, a.start_verify, sys.stdin.read() if a.addendum else None)
        print("; ".join(bad) if bad else "the settings are the recipe's")
        return 1 if bad else 0
    if a.cmd in ("live", "trained"):
        s = a.settings
        kw, total = s["lr_scheduler_kwargs"], s["steps"]
        if a.cmd == "live":
            bad = live(a.run, total, s["learning_rate"], math.ceil(total * s["warmup_ratio"]), kw)
            print("; ".join(bad))
            return 1 if bad else 0
        want = {**FIXED, "model": s["start_model"], "dataset": [s["data"]], "max_steps": total, "learning_rate": s["learning_rate"], "warmup_ratio": s["warmup_ratio"],
                "lr_scheduler_type": s["lr_scheduler"], "lr_scheduler_kwargs": kw, "seed": s["seed"], "data_seed": s["data_seed"], "save_steps": s["save_steps"], "global_world_size": a.world}
        bad, info = trained(a.run, a.steps, a.world, total, s["learning_rate"], kw, want, a.not_after)
        print("; ".join(bad) if bad else json.dumps(info))
        return 0 if not bad else 1 if info else 2           # 2: not finished, a resume may go on
    try:
        if a.cmd == "link":
            for n in x2.link(a.run, a.steps, a.world):
                print(f"linked {n}")
        elif a.cmd == "resume":
            print(x2.resume(a.run, a.steps, a.world))
        else:
            return x2.export_one(a) if a.cmd == "export" else verify_average(a)
    except x2.SnapshotError as e:
        print(f"SnapshotError: {e}")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
