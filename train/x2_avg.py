"""X2 (docs/overhaul_addendum_larger_2026-12-22.md, sections 6 and 9): snapshots of one training run and their average with X.
Used by train/chain_x2.sh; CPU only; no torch.

  link      hard-link the weights of every complete checkpoint of a snapshot step into <run>/snapshots/checkpoint-<step>
  resume    print the checkpoint a second attempt starts from ('' = none); refuses if a snapshot would be lost or doubled
  trained   all steps done, losses finite, learning rate = linear warm-up then constant, all snapshots there
  export    export one snapshot (package.export, --base = the pruned base, as X), verify it, compare it with X
  verify    verify the average of X and the snapshots (made by package.soup) as X's export was verified, and against X

A checkpoint is complete only if the trainer has written its last file (trainer_state.json, after every optimizer shard and
DeepSpeed's 'latest'), every weight shard has the size its header states, the index names exactly the stored tensors, and
every rank's optimizer and random-state file is a whole zip archive (its directory is written last). The same rule decides
what is a snapshot and what a resume may start from, so a snapshot always lies on the path of the run that continues.
Rotation removes names, not data: the linked files stay. A snapshot appears under its name only when whole (rename).
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import re
import shutil
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from package.safetensors_io import iter_tensors, numel, read_header

TRAINED = re.compile(r"^model\.language_model\.layers\.(\d+)\.mlp\."                       # TRAINABLE=moe_heal, as stored
                     r"(experts\.(?:\d+\.(?:gate|up)_proj\.weight|gate_up_proj)|gate\.weight|shared_expert\.(?:gate|up)_proj\.weight)$")
INDEX = "model.safetensors.index.json"
SIDE = ("config.json", INDEX, "args.json", "latest", "trainer_state.json")     # what the export and its checks read
RECOMPUTED = {"export_report.json", "soup_report.json"}


class SnapshotError(Exception):
    pass


def step_of(ck: Path) -> int:
    return int(ck.name.rsplit("-", 1)[1])


def weight_files(d: Path) -> list[Path]:
    return sorted(p for p in d.glob("*.safetensors") if p.name != "fp32_overrides.safetensors")


def weights_problem(d: Path) -> str | None:
    """None if d holds whole weights and the small files for step N of its name, else the reason."""
    try:
        n = step_of(d)
        if json.loads((d / "trainer_state.json").read_text())["global_step"] != n:
            return "trainer_state.json is of another step"
        if (d / "latest").read_text().strip() != f"global_step{n}":
            return "latest names another step"
        json.loads((d / "config.json").read_text()), json.loads((d / "args.json").read_text())
        files, where = weight_files(d), {}
        for f in files:
            h, start = read_header(f)
            if f.stat().st_size != start + max((m["data_offsets"][1] for m in h.values()), default=0):
                return f"{f.name} is cut"
            where.update(dict.fromkeys(h, f.name))
        if not where:
            return "no weights"
        if (len(files) > 1 or (d / INDEX).exists()) and json.loads((d / INDEX).read_text())["weight_map"] != where:
            return "the index does not match the shards"
    except (OSError, ValueError, KeyError, TypeError) as e:       # missing, cut or still being written
        return f"{type(e).__name__}: {e}"[:200]
    return None


def problem(ck: Path, world: int) -> str | None:
    """None if checkpoint ck (world ranks) is complete, else the reason."""
    if not (ck / "trainer_state.json").is_file():
        return "no trainer_state.json (the save has not ended)"
    n = step_of(ck)
    need = [ck / f"global_step{n}" / f"zero_pp_rank_{r}_mp_rank_00_model_states.pt" for r in range(world)]
    need += sorted((ck / f"global_step{n}").glob("*_optim_states.pt"))
    if len(need) != 2 * world:
        return f"{len(need) - world} optimizer files for {world} ranks"
    need += [ck / f"rng_state_{r}.pth" for r in range(world)]
    for f in need:
        try:
            if not zipfile.is_zipfile(f):
                return f"{f.name} is missing or cut"
        except OSError as e:
            return str(e)
    return weights_problem(ck)


def checkpoints(run: Path) -> list[Path]:
    """All checkpoint folders of the run's attempts, the oldest attempt first, by step."""
    ck = [p for p in run.glob("v*/checkpoint-*") if re.fullmatch(r"checkpoint-\d+", p.name)]
    return sorted(ck, key=lambda p: (int(re.match(r"v(\d+)", p.parent.name).group(1)), p.parent.name, step_of(p)))


def snapshot_problem(d: Path) -> str | None:
    try:
        rec = json.loads((d / "SNAPSHOT.json").read_text())
        for n, (size, inode) in rec["files"].items():
            s = (d / n).stat()
            if (s.st_size, s.st_ino) != (size, inode):
                return f"{n} is not the linked file"
    except (OSError, ValueError, KeyError) as e:
        return f"{type(e).__name__}: {e}"[:200]
    return weights_problem(d)


def link(run: Path, steps: list[int], world: int) -> list[str]:
    """Link every complete checkpoint of a snapshot step that has no snapshot yet. Safe to repeat and to run twice at once."""
    snaps, done = run / "snapshots", []
    cks = [c for c in checkpoints(run) if step_of(c) in steps]
    if not cks:
        return done
    snaps.mkdir(exist_ok=True)
    with open(snaps / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for ck in cks:
            dst, tmp = snaps / ck.name, snaps / f".{ck.name}.partial"
            if dst.exists():
                src = json.loads((dst / "SNAPSHOT.json").read_text())["source"]
                if src != str(ck) and problem(ck, world) is None:
                    raise SnapshotError(f"{ck} is a second complete save of step {step_of(ck)}; the snapshot comes from {src}")
                continue
            if problem(ck, world) is not None:
                continue
            shutil.rmtree(tmp, ignore_errors=True)
            try:
                tmp.mkdir()
                names = [f.name for f in weight_files(ck)] + [n for n in SIDE if (ck / n).exists()]
                for n in names:
                    os.link(ck / n, tmp / n)
                st = {n: (tmp / n).stat() for n in names}
                (tmp / "SNAPSHOT.json").write_text(json.dumps({
                    "step": step_of(ck), "source": str(ck), "linked": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    "files": {n: [s.st_size, s.st_ino] for n, s in st.items()}}, indent=1) + "\n")
                os.rename(tmp / "SNAPSHOT.json", tmp / "SNAPSHOT.json")
                bad = problem_of_partial(tmp, step_of(ck))
                if bad:
                    raise OSError(bad)
                os.rename(tmp, dst)
            except OSError as e:         # disk full, or the source vanished: nothing counts, the next call tries again
                shutil.rmtree(tmp, ignore_errors=True)
                print(f"snapshot {step_of(ck)} not linked: {e}", file=sys.stderr)
                continue
            done.append(dst.name)
    return done


def problem_of_partial(tmp: Path, step: int) -> str | None:
    """The checks of a snapshot on the unfinished folder, whose name does not end in the step yet."""
    rec = json.loads((tmp / "SNAPSHOT.json").read_text())
    if rec["step"] != step or not weight_files(tmp):
        return "no weights linked"
    for f in weight_files(tmp):
        h, start = read_header(f)
        if f.stat().st_size != start + max(m["data_offsets"][1] for m in h.values()):
            return f"{f.name} is cut"
    return None


def resume(run: Path, steps: list[int], world: int) -> str:
    """The newest complete checkpoint; refuses if a snapshot lies after it (it would be saved twice) or is missing before it."""
    ok = [c for c in checkpoints(run) if problem(c, world) is None]
    ck = max(ok, key=lambda c: (step_of(c), checkpoints(run).index(c)), default=None)
    at = step_of(ck) if ck else 0
    have = {step_of(p) for p in (run / "snapshots").glob("checkpoint-*")}
    late, lost = sorted(s for s in have if s > at), sorted(s for s in steps if s <= at and s not in have)
    if late:
        raise SnapshotError(f"the snapshots of steps {late} lie after the last complete checkpoint (step {at})")
    if lost:
        raise SnapshotError(f"the snapshots of steps {lost} are missing; they cannot be made again after step {at}")
    return str(ck) if ck else ""


def trained(run: Path, steps: list[int], world: int, total: int, lr: float, warmup: float) -> tuple[list[str], dict]:
    """Judged by the last checkpoint: it is complete, at the last step, and its log history (which a resume carries on) is
    finite and on the schedule. A crash after that save changes nothing."""
    ck = next((c for c in reversed(checkpoints(run)) if step_of(c) == total), None)
    if ck is None:
        at = max([step_of(c) for c in checkpoints(run)], default=0)
        return [f"no checkpoint at step {total} (the last one is at {at})"], {}
    why, bad = problem(ck, world), []
    if why:
        return [f"{ck}: {why}"], {}
    state = json.loads((ck / "trainer_state.json").read_text())
    if state["max_steps"] != total:
        bad.append(f"max_steps {state['max_steps']}, expected {total}")
    hist = [h for h in state["log_history"] if "learning_rate" in h]
    if any(h.get(k) is None or not math.isfinite(h[k]) for h in hist for k in ("loss", "grad_norm")):
        bad.append("a non-finite loss or gradient")
    w = math.ceil(total * warmup)
    off = [(h["step"], h["learning_rate"]) for h in hist if abs(h["learning_rate"] / (lr * min(1, h["step"] / w)) - 1) > 1e-6]
    if off or not hist:
        bad.append(f"learning rate off the schedule at (step, rate) {off[:3]}")
    if hist and hist[-1]["step"] < total - 10:
        bad.append(f"the log ends at step {hist[-1]['step']}")
    for s in steps:
        why = snapshot_problem(run / "snapshots" / f"checkpoint-{s}")
        if why:
            bad.append(f"snapshot {s}: {why}")
    extra = {step_of(p) for p in (run / "snapshots").glob("checkpoint-*")} - set(steps)
    if extra:
        bad.append(f"unexpected snapshots {sorted(extra)}")
    loss = [round(h["loss"], 4) for h in hist]
    return bad, {"steps": total, "attempts": len({c.parent for c in checkpoints(run)}), "checkpoint": str(ck), "warmup_steps": w,
                 "constant_rate": lr, "first_losses": loss[:4], "last_losses": loss[-4:]}


# ---- comparisons of exports -------------------------------------------------------------------------------------------
def tensors_of(d: Path) -> dict:
    return {n: (dt, list(sh), f, s, e) for n, dt, sh, f, s, e in iter_tensors(weight_files(d))}


def _bytes(t) -> bytes:
    with open(t[2], "rb") as f:
        f.seek(t[3])
        b = f.read(t[4] - t[3])
    if len(b) != t[4] - t[3]:
        raise OSError(f"short read in {t[2]}")
    return b


def bf16(raw: bytes) -> np.ndarray:
    return (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view(np.float32)


def against_x(x: Path, d: Path, expect_trained: int | None) -> dict:
    """Every tensor of d against X: same names, dtypes and shapes; the untrained ones byte for byte; the trained ones finite,
    and in every layer the experts, the router and the shared expert changed."""
    a, b, bad = tensors_of(x), tensors_of(d), []
    if set(a) != set(b):
        return {"problems": [f"tensor names differ from X's: {sorted(set(a) ^ set(b))[:4]}"]}
    names = sorted(a)
    bad += [f"{n}: dtype or shape differs from X's" for n in names if a[n][:2] != b[n][:2]][:5]
    if bad:
        return {"problems": bad}

    def one(n):
        p, q, m = _bytes(a[n]), _bytes(b[n]), TRAINED.match(n)
        if not m:
            return n, None, p == q, True
        if a[n][0] != "BF16":
            raise ValueError(f"{n}: a trained tensor in {a[n][0]}")
        v = np.frombuffer(q, "<u2")
        return n, (int(m.group(1)), re.sub(r"\d+\.", "", m.group(2))), p == q, bool(((v & 0x7F80) != 0x7F80).all())
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(one, names))
    changed_u = [n for n, k, same, _ in res if k is None and not same]
    if changed_u:
        bad.append(f"{len(changed_u)} untrained tensors differ from X, e.g. {changed_u[:3]}")
    inf = [n for n, _, _, fin in res if not fin]
    if inf:
        bad.append(f"{len(inf)} trained tensors hold NaN or Inf, e.g. {inf[:3]}")
    groups = {}
    for n, k, same, _ in res:
        if k is not None:
            groups[k] = groups.get(k, False) or not same
    still = sorted(k for k, c in groups.items() if not c)
    if still or not groups:
        bad.append(f"{len(still)} of {len(groups)} trained groups (layer, kind) equal X, e.g. {still[:3]}")
    count = sum(numel(a[n][1]) for n, k, *_ in res if k is not None)
    if expect_trained and count != expect_trained:
        bad.append(f"{count:,} trained parameters, expected {expect_trained:,}")
    return {"untrained_identical": sum(k is None and same for _, k, same, _ in res), "trained_params": count,
            "trained_changed": sum(k is not None and not same for _, k, same, _ in res),
            "trained_unchanged": [n for n, k, same, _ in res if k is not None and same][:200], "problems": bad}


def mean_check(parts: list[Path], avg: Path, every: int) -> dict:
    """The average recomputed apart from package.soup: |stored - float64 mean| <= half a BF16 step, for all routers and shared
    experts and the routed experts of every `every`-th layer."""
    ps, a = [tensors_of(p) for p in parts], tensors_of(avg)
    names = [n for n in sorted(a) if (m := TRAINED.match(n)) and (".experts." not in n or int(m.group(1)) % every == 0)]

    def one(n):
        m = sum(bf16(_bytes(p[n])).astype(np.float64) for p in ps) / len(ps)
        v = bf16(_bytes(a[n]))
        return n, bool((np.abs(v - m) <= np.spacing(np.abs(v)).astype(np.float64) * 32768 * (1 + 1e-9)).all())
    with ThreadPoolExecutor(8) as ex:
        off = [n for n, ok in ex.map(one, names) if not ok]
    return {"tensors": len(names), "problems": [f"{len(off)} tensors are not the mean, e.g. {off[:3]}"] if off or not names else []}


def _expect(a) -> dict:
    return {"experts": a.experts, "top_k": a.top_k, "total": a.total, "active": a.active}


def export_one(a) -> int:
    from package.export import export
    from tools.moe.verify_export import verify_export
    out, part = a.out, a.out.with_name(a.out.name + ".partial")
    vj = a.out.with_name(a.out.name + "_verify.json")
    if out.exists() and vj.exists() and json.loads(vj.read_text())["ok"]:
        print(f"{out}: already exported and verified")
        return 0
    why = snapshot_problem(a.snapshot)
    if why:
        print(f"{a.snapshot}: {why}")
        return 1
    for d in (out, part):
        shutil.rmtree(d, ignore_errors=True)
    rep = export(a.snapshot, part, a.sibling, None, a.base)
    v = verify_export(a.snapshot, part, Path(rep["export"]["sibling"]["dir"]), a.base, _expect(a))
    v["against_x"] = against_x(a.x, part, a.trained)
    v["problems"] += v["against_x"]["problems"]
    v["ok"] = not v["problems"]
    vj.write_text(json.dumps(v, indent=2) + "\n")
    print(json.dumps({"export": str(out), "ok": v["ok"], "problems": v["problems"][:10], "trained_changed": v["against_x"].get("trained_changed"),
                      "trained_unchanged": len(v["against_x"].get("trained_unchanged", []))}))
    if v["ok"]:
        os.rename(part, out)
    return 0 if v["ok"] else 1


def verify_average(a) -> int:
    from tools.moe import verify_export as ve
    avg, x, bad = a.avg, a.x, []
    sib = Path(json.loads((x / "export_report.json").read_text())["export"]["sibling"]["dir"])
    rep = {"kind": "uniform average of X and the run's snapshots (package.soup)", "checkpoint": str(a.checkpoint), "export": str(avg),
           "x": str(x), "snapshots": [str(p) for p in a.parts], "sibling": str(sib), "base": str(a.base), "time": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
    soup = json.loads((avg / "soup_report.json").read_text())
    want = [str(p) for p in (x, *a.parts)]
    if [i["export"] for i in soup["ingredients"]] != want or soup["verify_ok"] is not True:
        bad.append(f"soup_report.json: not X and the {len(a.parts)} snapshots, or not ok")
    xs = json.loads(a.x_verify.read_text())["tensors"]["sha256"]
    if soup["ingredients"][0]["safetensors_sha256"] != {k: v for k, v in xs.items() if k.endswith(".safetensors")}:
        bad.append("X's weights are not the ones its own verification recorded")
    rep["files"] = ve.check_files(avg, sib, True)
    rep["files"]["problems"] = [p for p in rep["files"]["problems"] if p != "unexpected files ['soup_report.json']"]
    others = [f.name for f in x.iterdir() if not f.name.endswith(".safetensors") and f.name not in RECOMPUTED]
    rep["equal_to_x"] = {"files": sorted(others), "problems": [f"{n} differs from X's" for n in others
                                                               if not (avg / n).exists() or (avg / n).read_bytes() != (x / n).read_bytes()]}
    rep["dtypes"], rep["census"] = ve.check_dtypes(avg, a.base), ve.check_census(avg, _expect(a))
    rep["sibling_files"] = ve.check_sibling_files(avg, sib)
    er = json.loads((avg / "export_report.json").read_text())
    rep["export_report"] = {"ok": er.get("ok"), "problems": [] if er.get("ok") and er.get("census") == rep["census"]["census"]
                            else ["export_report.json is not ok or its census differs"]}
    rep["against_x"] = against_x(x, avg, a.trained)
    rep["mean"] = mean_check([x, *a.parts], avg, a.every)
    from package.soup import _sha256
    with ThreadPoolExecutor(8) as ex:
        files = sorted(p for p in avg.iterdir() if p.is_file())
        rep["tensors"] = {"sha256": dict(zip([p.name for p in files], ex.map(_sha256, files)))}
    if {k: v for k, v in rep["tensors"]["sha256"].items() if k.endswith(".safetensors")} != soup["soup_safetensors_sha256"]:
        bad.append("the weights changed since the average was written")
    rep["problems"] = bad + [p for k in ("files", "equal_to_x", "dtypes", "census", "sibling_files", "export_report", "against_x", "mean")
                             for p in rep[k]["problems"]]
    rep["ok"] = not rep["problems"]
    if rep["ok"]:
        os.rename(avg, a.final)
        rep["export_final"] = str(a.final)
    a.json.write_text(json.dumps(rep, indent=2) + "\n")
    c = rep["census"]["census"]
    print(json.dumps({"ok": rep["ok"], "problems": rep["problems"][:10], "total": c["total"], "active": c["active"], "mean_checked": rep["mean"]["tensors"],
                      "untrained_identical": rep["against_x"].get("untrained_identical"), "trained_changed": rep["against_x"].get("trained_changed")}))
    return 0 if rep["ok"] else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("link", "resume", "trained"):
        p = sub.add_parser(c)
        p.add_argument("--run", type=Path, required=True)
        p.add_argument("--steps", type=lambda s: [int(x) for x in s.split(",")], required=True)
        p.add_argument("--world", type=int, required=True)
        if c == "trained":
            p.add_argument("--total-steps", type=int, required=True)
            p.add_argument("--lr", type=float, required=True)
            p.add_argument("--warmup", type=float, default=0.03)
    for c in ("export", "verify"):
        p = sub.add_parser(c)
        p.add_argument("--x", type=Path, required=True)
        p.add_argument("--base", type=Path, required=True)
        for n in ("experts", "top-k", "total", "active", "trained"):
            p.add_argument(f"--{n}", type=int, default=None)
        if c == "export":
            p.add_argument("--snapshot", type=Path, required=True)
            p.add_argument("--out", type=Path, required=True)
            p.add_argument("--sibling", required=True)
        else:
            p.add_argument("--avg", type=Path, required=True)
            p.add_argument("--final", type=Path, required=True)
            p.add_argument("--x-verify", type=Path, required=True)
            p.add_argument("--checkpoint", type=Path, required=True, help="the run's last checkpoint, for the record")
            p.add_argument("--json", type=Path, required=True)
            p.add_argument("--every", type=int, default=8)
            p.add_argument("parts", type=Path, nargs="+")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "link":
            for n in link(a.run, a.steps, a.world):
                print(f"linked {n}")
        elif a.cmd == "resume":
            print(resume(a.run, a.steps, a.world))
        elif a.cmd == "trained":
            bad, info = trained(a.run, a.steps, a.world, a.total_steps, a.lr, a.warmup)
            print("; ".join(bad) if bad else json.dumps(info))
            return 1 if bad else 0
        else:
            return export_one(a) if a.cmd == "export" else verify_average(a)
    except SnapshotError as e:
        print(f"SnapshotError: {e}")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
