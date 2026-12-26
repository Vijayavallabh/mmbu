"""A Track 3 model that was developed further after X3 (docs/overhaul_addendum_lift24_2026-12-24.md): trained again on other examples of the
same dataset entries, averaged, blended with another model of ours, or cut to fewer text layers or fewer experts per token, in any order.

Two records, each made once and then checked by sha256, so that the texts can be written again within a minute:
  earlier.json   changes 1 to 8 of the model card: package.submission.moe_context of X3, after package.fewer_experts compared every
                 stage tensor by tensor (python -m package.later_rounds earlier ...)
  later.json     everything after change 8: read() walks back from the candidate's folder through the records that the tools of the round
                 left in the folders (average_report.json, MIX.txt, CUT.txt) until it reaches X3 (change 8) or its start folder (change
                 6), compares every stage tensor by tensor and counts the training data (python -m package.later_rounds read ...)
package.submission --moe-later later.json checks that the package's weights are the compared ones; the functions at the end of this file
word the result for package.model_card and package.submission. Nothing about the candidate is an option: the number of layers and experts,
the counts, the stages and the data come from the folders. What the records do not support stops the build."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

from package import fewer_experts as F

ROOT_X3, ROOT_START = 8, 6                       # the changes of the model card after which X3 and its start folder exist
VISION = re.compile(r"^model\.visual\.")
LAYER = re.compile(r"^(model\.language_model\.layers\.)(\d+)(\..*)$")
NUM = r"[0-9]+(?:\.[0-9]+)?"
MIX_OWN = re.compile(rf"^(?P<name>\S+) = (?P<base>/\S+) \+ (?P<lam>{NUM}) \* \((?P<ft>/\S+) - (?P<again>/\S+)\)$")
MIX_BACK = re.compile(rf"^(?P<name>\S+) = (?P<lam>{NUM}) \* \((?P<ft>/\S+)\) \+ {NUM} \* (?P<base>\S+) \(same experts\) on the trained tensors$")
MIX_FEWER = re.compile(rf"^(?P<ft>/\S+) with (?P<k>\d+) instead of (?P<from_k>\d+) experts per token, factors (?P<lo>{NUM}) to (?P<hi>{NUM})$")
CUT = re.compile(r"^(?P<ft>/\S+) without text layers \[(?P<gone>\d+(?:, \d+)*)\]: (?P<left>\d+) layers left$")
SNAPSHOT = re.compile(r"checkpoint-([1-9][0-9]*)")
RUN_ARGS = ("model", "dataset", "learning_rate", "vit_lr", "aligner_lr", "lr_scheduler_type", "lr_scheduler_kwargs", "warmup_ratio", "seed",
            "data_seed", "global_world_size", "freeze_parameters_ratio", "trainable_parameters_regex")
OLD_DATA = {"v94": "changes 1, 3 and 4", "v96a": "change 7"}       # the data folders of the trainings before X3
# the parts that the builders of the round's data files name in their .meta.jsonl; an unknown one stops the build, because it needs words
PARTS = {"v96a": "again", "rest": "again", "small": "again", "neighbour": "again", "cov": "repair", "fill": "repair", "cov2": "repair",
         "ext": "extra"}


def refuse(what, why: str):
    raise SystemExit(f"later rounds: {what}: {why}")


def load(p: Path) -> dict:
    try:
        doc = json.loads(Path(p).read_text())
    except (OSError, ValueError) as e:
        refuse(p, f"this record is needed to describe the model: {e}")
    return doc if isinstance(doc, dict) else refuse(p, "no JSON object")


def trained_pattern(vision: bool) -> re.Pattern:
    """The tensors, as the folders store them, that a training of the heal's parameters changes; with vision also the vision
    encoder and the projector (which is stored as model.visual.merger)."""
    from package import model_card as M
    heal = M.MOE_SCOPES["moe_heal"]["pattern"].pattern
    return re.compile(heal + r"|^model\.visual\." if vision else heal)


def trained_regexes() -> dict[str, bool]:
    """ms-swift's trainable_parameters_regex of the two recipes -> whether the vision encoder and the projector train too."""
    from package import model_card as M
    heal = M.MOE_SCOPES["moe_heal"]["train_regex"]
    assert heal.startswith(r"^model\.")
    return {heal: False, r"^model\.(visual\.|" + heal[len(r"^model\."):-1] + "$)": True, heal[:-1] + "$": False}


# ------------------------------------------------------------------------------------------------- one folder's origin
def _first(p: Path) -> str:
    return p.read_text().splitlines()[0].strip()


def origin(d: Path) -> dict:
    """How the folder was made, from the one record that its last tool left there: {"kind": "train" (a training and the average of its
    snapshots) | "blend" | "back" (a step back toward the base) | "cut" (fewer text layers) | "fewer" (experts per token), "parents", ...}.
    The tools copy or link the other small files of their source, also an older MIX.txt or CUT.txt; average_report.json is never copied."""
    d = Path(d)
    if (d / "average_report.json").is_file():
        rep = load(d / "average_report.json")
        snaps = [Path(x) for x in rep.get("snapshots") or []]
        if not isinstance(rep.get("start"), str) or len(snaps) < 2:
            refuse(d / "average_report.json", "it names no start model or fewer than 2 snapshots")
        start = Path(rep["start"])
        for n in ("MIX.txt", "CUT.txt"):         # an average keeps its start model's small files
            if (d / n).is_file() and (not (start / n).is_file() or (d / n).read_bytes() != (start / n).read_bytes()):
                refuse(d / n, f"it is not the one of the start model {start}")
        return {"kind": "train", "parents": [start], "snapshots": snaps, "tensors": rep.get("tensors")}
    got = {}
    if (d / "CUT.txt").is_file():
        m = CUT.match(_first(d / "CUT.txt")) or refuse(d / "CUT.txt", "not the first line that layers/cut.py writes")
        got["CUT.txt"] = {"kind": "cut", "parents": [Path(m["ft"])], "gone": [int(x) for x in m["gone"].split(", ")], "left": int(m["left"])}
    if (d / "MIX.txt").is_file():
        line = _first(d / "MIX.txt")
        if m := MIX_OWN.match(line):
            if m["base"] != m["again"]:
                refuse(d / "MIX.txt", "it names two base models")
            got["MIX.txt"] = {"kind": "blend", "name": m["name"], "parents": [Path(m["base"]), Path(m["ft"])], "lam": float(m["lam"])}
        elif m := MIX_BACK.match(line):
            got["MIX.txt"] = {"kind": "back", "name": m["name"], "parents": [Path(m["ft"])], "lam": float(m["lam"]), "base": m["base"]}
        elif m := MIX_FEWER.match(line):
            got["MIX.txt"] = {"kind": "fewer", "parents": [Path(m["ft"])], "k": int(m["k"]), "from_k": int(m["from_k"]), "ends": [m["lo"], m["hi"]]}
        else:
            refuse(d / "MIX.txt", f"its first line is none of the three known forms: {line[:160]!r}")
    if not got:
        refuse(d, "it holds none of average_report.json, MIX.txt and CUT.txt, and it is neither X3 nor its start folder")
    last = next(iter(got))
    if len(got) == 2:                            # one of them came with the source folder: that one is the source's own file, unchanged
        def came_along(name: str, other: str) -> bool:
            f = got[other]["parents"][-1] / name
            return f.is_file() and f.read_bytes() == (d / name).read_bytes()
        both = [n for n, o in (("MIX.txt", "CUT.txt"), ("CUT.txt", "MIX.txt")) if came_along(o, n)]
        if len(both) != 1:
            refuse(d, "it is not clear whether MIX.txt or CUT.txt was written last")
        last = both[0]
    o = got[last]
    if o.pop("name", d.name) != d.name:          # mixg.py and mixs.py write through a link to the source's MIX.txt: this may be a later blend's
        refuse(d / last, f"it describes another folder: {_first(d / last)[:160]!r}")
    return o


def walk(folder: Path, roots: dict[Path, int], nodes: dict | None = None) -> dict[Path, dict]:
    """Every folder behind `folder`, parents first, back to the roots {folder: number of the change after which it exists}."""
    nodes = {} if nodes is None else nodes
    d = Path(folder).resolve()
    if d in nodes:
        return nodes
    if len(nodes) > 40:
        refuse(folder, "more than 40 folders behind it")
    if d in roots:
        nodes[d] = {"kind": "root", "step": roots[d], "parents": []}
        return nodes
    o = origin(d)
    o["parents"] = [p.resolve() for p in o["parents"]]
    if d in o["parents"]:
        refuse(folder, "it names itself as its source")
    for p in o["parents"]:
        walk(p, roots, nodes)
    nodes[d] = o
    return nodes


def started(avg: Path) -> str:
    """When the training behind an average began: the date and time in the name of its first trainer folder (ckpt/v0-<date>-<time>); '' without one."""
    return min((m[1] for p in Path(avg).parent.glob("ckpt/v*") if (m := re.fullmatch(r"v\d+-(\d{8}-\d{6})", p.name))), default="")


def number(nodes: dict[Path, dict], after: int = ROOT_X3) -> dict[Path, dict]:
    """The same folders in the order of the card's list: each after its sources, and of two trainings the one first that began first (two trainings
    may start from the same model). node["step"]: the number of the change after which the folder exists; a training and its average are two changes."""
    left, out, n = list(nodes), {}, after
    while left:
        ready = [d for d in left if all(p in out for p in nodes[d]["parents"])]
        d = min(ready, key=lambda d: (("root", "blend", "back", "cut", "fewer", "train").index(nodes[d]["kind"]), started(d) if nodes[d]["kind"] == "train" else "", left.index(d)))
        left.remove(d)
        o = out[d] = nodes[d]
        if o["kind"] != "root":
            n += 2 if o["kind"] == "train" else 1
            o["step"] = n
    return out


# --------------------------------------------------------------------------------------------------- tensors of a folder
class Folder:
    """The tensors of a folder: names, types, shapes and bytes (read with pread, so threads can share the open files)."""

    def __init__(self, d: Path):
        from package.submission import iter_tensors_of
        self.dir, self.fd = Path(d), {}
        self.t = {n: (dt, list(sh), str(fp), s, e) for n, dt, sh, fp, s, e in iter_tensors_of(d) if not n.startswith("mtp.")}
        if not self.t:
            refuse(d, "no tensors there")
        for x in {v[2] for v in self.t.values()}:
            self.fd[x] = os.open(x, os.O_RDONLY)

    def raw(self, n: str) -> bytes:
        _, _, fp, s, e = self.t[n]
        out = bytearray()
        while len(out) < e - s:
            b = os.pread(self.fd[fp], min(1 << 30, e - s - len(out)), s + len(out))
            if not b:
                refuse(fp, f"{n}: the file ends too early")
            out += b
        return bytes(out)

    def close(self) -> None:
        for f in self.fd.values():
            os.close(f)


def wide(raw: bytes, dtype: str):
    """The stored values as float64."""
    import numpy as np
    if dtype == "BF16":
        return (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4").astype("<f8")
    if dtype in ("F32", "F16"):
        return np.frombuffer(raw, "<f4" if dtype == "F32" else "<f2").astype("<f8")
    raise SystemExit(f"later rounds: a tensor in {dtype}")


def narrow(x, dtype: str) -> bytes:
    """float64 rounded to the stored type as torch's .to() does it: first to float32, then to the nearest, ties to even."""
    y = x.astype("<f4")
    if dtype == "F32":
        return y.tobytes()
    if dtype == "F16":
        return y.astype("<f2").tobytes()
    u = y.view("<u4")
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2").tobytes()


def each(names, one, workers: int = 12) -> list:
    with ThreadPoolExecutor(workers) as ex:
        return list(zip(names, ex.map(one, names)))


def _shapes(a: Folder, b: Folder, what: str) -> None:
    if {n: t[:2] for n, t in a.t.items()} != {n: t[:2] for n, t in b.t.items()}:
        odd = sorted(n for n in set(a.t) | set(b.t) if a.t.get(n, (0,))[:2] != b.t.get(n, (0,))[:2])
        refuse(a.dir, f"{what}: other tensors, types or shapes than {b.dir}, e.g. {odd[:3]}")


def _bad(a: Folder, rows: list, what: str) -> None:
    bad = [n for n, r in rows if r is False]
    if bad:
        refuse(a.dir, f"{len(bad)} tensor(s) are not {what}, e.g. {sorted(bad)[:3]}")


def check_trained(new: Folder, start: Folder, snaps: list[Folder] | None, vision: bool) -> dict:
    """The average against the training's start: only tensors that the recipe trains differ; while the snapshots are there, every tensor is
    also computed again (a tensor that no snapshot changed is the start's, another one the mean of the snapshots in float64)."""
    import numpy as np
    _shapes(new, start, "the average")
    pattern = trained_pattern(vision)
    for s in snaps or []:
        if {n: t[1] for n, t in s.t.items()} != {n: t[1] for n, t in start.t.items()}:
            refuse(s.dir, f"other tensors or shapes than {start.dir}")

    def one(n: str):
        a, b, dt = new.raw(n), start.raw(n), start.t[n][0]
        if snaps:
            parts = [s.raw(n) for s in snaps]
            base = [b if s.t[n][0] == dt else narrow(wide(b, dt), s.t[n][0]) for s in snaps]
            if all(p == q for p, q in zip(parts, base)):
                want = b
            else:
                total = np.zeros(1)
                for s, p in zip(snaps, parts):
                    total = total + wide(p, s.t[n][0])
                want = narrow(total / len(snaps), dt)
            if a != want:
                return False
        return "same" if a == b else "changed" if pattern.match(n) else False
    rows = each(sorted(new.t), one)
    _bad(new, rows, "the average of the snapshots of a training of only the stated weights")
    c = Counter(r for _, r in rows)
    scope = [n for n in new.t if pattern.match(n)]
    if not c["changed"]:
        refuse(new.dir, "no tensor differs from the start of the training")
    return {"tensors": len(rows), "scope": len(scope), "changed": c["changed"], "identical": c["same"], "recomputed": bool(snaps),
            "trainable": sum(math.prod(new.t[n][1]) for n in scope), "stored": sum(math.prod(t[1]) for t in new.t.values())}


def check_blend(new: Folder, base: Folder, ft: Folder, lam: float) -> dict:
    """base + lam x (ft - base) in float64 on every tensor in which the two differ, computed again."""
    _shapes(new, ft, "the blend")
    _shapes(base, ft, "the blend's base")

    def one(n: str):
        a, b, x = new.raw(n), base.raw(n), ft.raw(n)
        if b == x:
            return "same" if a == x else False
        s, y = wide(b, base.t[n][0]), wide(x, ft.t[n][0])
        return "mixed" if a == narrow(s + lam * (y - s), ft.t[n][0]) else False
    rows = each(sorted(new.t), one)
    _bad(new, rows, f"the blend with the factor {lam}")
    c = Counter(r for _, r in rows)
    return {"tensors": len(rows), "mixed": c["mixed"], "same": c["same"]}


def check_back(new: Folder, ft: Folder, lam: float, base_dir: Path, keep: list[list[int]], vision: bool = True) -> dict:
    """lam x ft + (1 - lam) x the base model's own tensor (its kept experts and router rows) on the tensors that our trainings after the
    pruning changed; everything else stays ft's."""
    from package.submission import _EXPERT
    base, pattern = Folder(base_dir), trained_pattern(vision)
    _shapes(new, ft, "the step back")
    if {int(m[2]) for m in map(LAYER.match, ft.t) if m} != set(range(len(keep))):
        refuse(new.dir, f"a step back toward the base after layers were left out: {ft.dir} numbers its layers otherwise than the base")
    cache: dict = {}

    def original(n: str) -> tuple[bytes, str]:
        m = _EXPERT.match(n)
        if m:
            f = f"model.language_model.layers.{m['l']}.mlp.experts.gate_up_proj"
            dt, sh, fp, s, e = base.t[f]
            per = (e - s) // sh[0]
            at = s + keep[int(m["l"])][int(m["e"])] * per + (0 if m["proj"] == "gate_proj" else per // 2)
            return os.pread(base.fd[fp], per // 2, at), dt
        if n.endswith(".mlp.gate.weight"):
            rows = keep[int(LAYER.match(n)[2])]
            raw = cache.setdefault(n, base.raw(n))
            per = len(raw) // base.t[n][1][0]
            return b"".join(raw[r * per:(r + 1) * per] for r in rows), base.t[n][0]
        return base.raw(n), base.t[n][0]

    def one(n: str):
        a, x = new.raw(n), ft.raw(n)
        if not pattern.match(n):
            return "kept" if a == x else False
        s, dt = original(n)
        if s == x and dt == ft.t[n][0]:
            return "same" if a == x else False
        y, z = wide(x, ft.t[n][0]), wide(s, dt)
        return "mixed" if a == narrow(z + lam * (y - z), ft.t[n][0]) else False
    rows = each(sorted(new.t), one)
    base.close()
    _bad(new, rows, f"the step back toward the base with the factor {lam}")
    c = Counter(r for _, r in rows)
    return {"tensors": len(rows), "mixed": c["mixed"], "same": c["same"], "kept": c["kept"]}


def check_cut(new: Folder, ft: Folder, gone: list[int]) -> dict:
    """Fewer text layers: every tensor of a layer that stays is there, renumbered and byte-identical; nothing else changed."""
    layers = sorted({int(m[2]) for m in map(LAYER.match, ft.t) if m})
    stay = [j for j in layers if j not in gone]
    if layers != list(range(len(layers))) or not set(gone) < set(layers):
        refuse(new.dir, f"the layers {gone} are not layers of {ft.dir}")
    now = {j: i for i, j in enumerate(stay)}
    want, lost = {}, []
    for n in ft.t:
        m = LAYER.match(n)
        if m and int(m[2]) in gone:
            lost.append(n)
        else:
            want[f"{m[1]}{now[int(m[2])]}{m[3]}" if m else n] = n
    if set(want) != set(new.t):
        refuse(new.dir, "other tensors than its source without the removed layers")
    rows = each(sorted(want), lambda n: "same" if new.t[n][:2] == ft.t[want[n]][:2] and new.raw(n) == ft.raw(want[n]) else False)
    _bad(new, rows, "those of its source")
    return {"tensors": len(rows), "removed_tensors": len(lost), "removed_parameters": sum(math.prod(ft.t[n][1]) for n in lost)}


def check_fewer(new: Folder, ft: Folder, factors: list[float]) -> dict:
    """Fewer experts per token: every expert's down projection times its layer's factor, everything else byte-identical."""
    _shapes(new, ft, "the change of the number of experts per token")

    def one(n: str):
        m, a, x = F.DOWN.match(n), new.raw(n), ft.raw(n)
        return ("scaled" if a == F.scaled(x, ft.t[n][0], factors[int(m.group(1))]) else False) if m else "same" if a == x else False
    rows = each(sorted(new.t), one)
    _bad(new, rows, "those of its source times the layer's factor")
    c = Counter(r for _, r in rows)
    return {"tensors": len(rows), "scaled": c["scaled"], "same": c["same"]}


# --------------------------------------------------------------------------------------------------------- the trainings
def training(avg: Path, start: Path, snaps: list[Path]) -> dict:
    """The facts of one training from its own records: <run>/ckpt/v*/args.json, the trainer's state in every snapshot, and env.first (the
    plan with the data's sha256). Refused unless the snapshots are all saves from the first of them to the last step, the run started from
    `start` with a known set of trained weights and no teacher, all planned steps are done, and the logged rate is on its curve."""
    run, bad = Path(avg).parent, []
    at = [int(m.group(1)) if (m := SNAPSHOT.fullmatch(s.name)) else 0 for s in snaps]
    if at != sorted(set(at)) or not all(at) or {s.parent for s in snaps} != {run / "snap"}:
        refuse(avg, f"not the snapshots of one run under {run}/snap: {[str(s) for s in snaps]}")
    records, resumed = [], []
    for f in sorted(run.glob("ckpt/v*/args.json")):
        a = load(f)
        if isinstance(a.get("lr_scheduler_kwargs"), str):
            a["lr_scheduler_kwargs"] = json.loads(a["lr_scheduler_kwargs"])
        records.append({k: a.get(k) for k in RUN_ARGS})
        resumed += [str(a["resume_from_checkpoint"])] if a.get("resume_from_checkpoint") else []
        teacher = sorted(k for k, v in a.items() if v and ("teacher" in k or k == "rlhf_type"))
        if teacher:
            bad.append(f"{f} names a distillation teacher or another loss: {teacher}")
    if not records or any(r != records[-1] for r in records) or len(resumed) != len(records) - 1:
        refuse(run, f"{len(records)} args.json with {len({json.dumps(r) for r in records})} recipes, resumed {len(resumed)} times: not one training")
    a = records[-1]
    state = {}
    for s, n in zip(snaps, at):
        state = load(s / "trainer_state.json")
        if state.get("global_step") != n:
            bad.append(f"{s} holds step {state.get('global_step')}")
    every, last = state.get("save_steps"), at[-1]
    if not isinstance(every, int) or every < 1 or at != list(range(at[0], last + 1, every)) or state.get("max_steps") != last:
        bad.append(f"the snapshots {at} are not every save from the first of them on (one every {every} steps, {state.get('max_steps')} planned)")
    if not F._same(a["model"], start):
        bad.append(f"the run started from {a['model']}, not from {start}")
    vision = trained_regexes().get(a["trainable_parameters_regex"])
    if a["freeze_parameters_ratio"] != 1 or vision is None:
        bad.append(f"unknown set of trained weights: {a['trainable_parameters_regex']}")
    kw = a["lr_scheduler_kwargs"]
    numbers = all(isinstance(a[k], (int, float)) and not isinstance(a[k], bool) for k in ("learning_rate", "warmup_ratio", "seed", "data_seed", "global_world_size"))
    if not numbers or a["lr_scheduler_type"] != "warmup_stable_decay" or not isinstance(kw, dict) or set(kw) != {"num_stable_steps", "num_decay_steps", "min_lr_ratio"} \
            or kw["num_stable_steps"] or (vision and not a["vit_lr"]):
        refuse(run, "; ".join([*bad, "no learning rate with a warm-up and a decay to a constant value in args.json"]))
    warm, top = math.ceil(last * a["warmup_ratio"]), a["vit_lr"] if vision else a["learning_rate"]        # ms-swift logs its first group's rate
    logged = [h for h in state.get("log_history") or [] if "learning_rate" in h]
    if not logged or any(abs(h["learning_rate"] - F.rate(h["step"], top, warm, kw)) > 1e-6 * top for h in logged):
        bad.append("the logged learning rate is not on its curve")
    if not isinstance(state.get("epoch"), (int, float)):
        bad.append("trainer_state.json counts no epochs")
    plan = dict(x.split("=", 1) for x in (run / "env.first").read_text().splitlines() if "=" in x and not x.startswith("#")) if (run / "env.first").is_file() else {}
    data = [Path(x) for x in a["dataset"]]
    if len(data) != 1 or not F._same(plan.get("DATA"), data[0]) or F.sha256(data[0]) != plan.get("DATA_SHA"):
        bad.append(f"the data file {a['dataset']} is not the one of the plan (env.first), or it changed")
    if plan.get("P") != "16":
        bad.append(f"the plan's image patch size is {plan.get('P')}, not the base model's 16")
    if bad:
        refuse(run, "; ".join(bad))
    return {"run": str(run), "data": [str(x) for x in data], "data_sha256": plan["DATA_SHA"], "vision": vision, "n": len(at), "at": at, "every": every, "steps": last,
            "epochs": round(state["epoch"], 1), "gpus": a["global_world_size"], "learning_rate": a["learning_rate"], "low_rate": a["learning_rate"] * kw["min_lr_ratio"],
            "low_from": warm + kw["num_decay_steps"], "vit_lr": a["vit_lr"] if vision else None, "aligner_lr": a["aligner_lr"] if vision else None,
            "warmup_ratio": a["warmup_ratio"], "seed": a["seed"], "data_seed": a["data_seed"],
            "resumed_from": sorted(int(SNAPSHOT.fullmatch(Path(r).name)[1]) for r in resumed)}


# ------------------------------------------------------------------------------------------------------------- the data
def meta_of(data: str) -> Path:
    return Path(data).with_suffix(".meta.jsonl")


UNCERTAIN = ("left out: broad body part without evidence", "left out: metadata value not certain")      # mix98.py's names for these metadata rows
CORRECTED = {"A": "body_part", "B": "body_part", "C": "body_part", "D": "body_part", "F": "body_part", "S": "stain"}       # rule of the list of corrections -> the field it corrects
# corrected values that say more than the documents of the dataset: (entry, value, what the documents say)
SAYS_MORE = (("bbbc038_fluorescence", "Hoechst 33342", "the release names this stain only for part of its images"),
             ("cadica_stenosis_grade", "iodinated contrast", "our notes on its paper only say radiocontrast"))


def data_name(path: str) -> str:
    return Path(path).parent.name


def data_facts(files: dict[str, str], union: Path, shared: dict | None = None, corrections: Path | None = None) -> dict:
    """files: {training data file: the changes that used it, as the card names them}, in the order of the trainings. Counts every example
    of every file from its .meta.jsonl (one id each), writes `union` (each different example once, as it first appears) and returns
    {"files": [{name, file, rows, new, parts, manifest facts}], "different", "entries", "per_entry": {entry: {file name: rows, ...}}}.
    shared: {"old": ids, "new": ids, "by_id": ids, "by_picture": ids} of examples on patients, videos, images or other units that also belong to a validation part or to our
    holdout, counted per file and entry (facts.py: which entries were searched how).
    corrections: the list of corrected metadata fields (how many examples of a file have one; "near_different" and "says_more": in how many different examples of the later
    trainings the value follows from a neighbouring slice, or says more than the documents of the dataset, per entry of SAYS_MORE)."""
    seen: dict[str, str] = {}
    again: set[str] = set()                                       # the examples of the trainings after X3's
    per: dict[str, Counter] = {}
    out, first_entries = [], None
    near, mended, more = set(), set(), {}
    exceptions: dict[str, set[str]] = {}                                                   # of these, the ones that a later training used
    held: dict[str, set[str]] = {k: set() for k in shared or {}}
    if corrections is not None:
        for line in open(corrections):
            c = json.loads(line)
            rule = c["rule"].split()[0]
            if rule in CORRECTED:
                mended.add(c["sample_id"])
            if rule in ("A", "B") and "within" in c["evidence"]:
                near.add(c["sample_id"])
            if rule == "S" and (c["dataset"], c["new"]) in {x[:2] for x in SAYS_MORE}:
                more.setdefault(c["dataset"], set()).add(c["sample_id"])
    with open(union, "w") as u:
        for path, used_in in files.items():
            name, meta = data_name(path), meta_of(path)
            ids, parts, new, entries, tasks = set(), Counter(), Counter(), Counter(), Counter()
            hit, first_hit = ({k: Counter() for k in shared or {}} for _ in range(2))           # shared examples in this file; and those that no earlier file has
            reuse = Counter()                                     # of a later file: rows of X3's data used for the first time since then or again, new rows used again
            n_near = n_mended = 0
            for line in open(meta):
                r = json.loads(line)
                i, e, part = r["sample_id"], r["dataset_id"], r.get("part")
                if i in ids:
                    refuse(meta, f"the example {i} is in it twice")
                ids.add(i)
                parts[part] += 1
                entries[e] += 1
                tasks[r["task"]] += 1
                n_near += i in near
                n_mended += i in mended
                for k, s in (shared or {}).items():
                    if i in s:
                        hit[k][e] += 1
                        first_hit[k][e] += i not in seen
                        held[k].add(i)
                per.setdefault(e, Counter())[name] += 1
                if i not in seen:
                    seen[i] = name
                    new[part] += 1
                    per[e]["different"] += 1
                    if name not in OLD_DATA:
                        kind = PARTS.get(part) or refuse(meta, f"the part {part!r} is not known: the texts have no words for it")
                        per[e][f"{name} {kind}"] += 1
                    u.write(json.dumps({k: r.get(k) for k in ("sample_id", "dataset_id", "task")}) + "\n")
                elif name not in OLD_DATA:
                    if (seen[i] in OLD_DATA) != (PARTS.get(part) == "again"):
                        refuse(meta, f"the example {i} of part {part!r} was in {seen[i]} already")
                    reuse["new again" if seen[i] not in OLD_DATA else "old again" if i in again else "old first"] += 1
            if name not in OLD_DATA:
                again |= ids
                for k, found in {"": near, **more}.items():
                    exceptions.setdefault(k, set()).update(found & ids)
            if name == "v96a":
                first_entries = set(entries)
            doc = {"name": name, "file": str(path), "used_in": used_in, "rows": len(ids), "new": sum(new.values()), "entries": len(entries),
                   "meta": str(meta), "meta_sha256": F.sha256(meta), "metadata_rows": tasks["metadata"], "near_slice": n_near,
                   "shared": {k: dict(sorted(c.items())) for k, c in hit.items()}, "shared_first": {k: dict(sorted((+c).items())) for k, c in first_hit.items()}}
            if name not in OLD_DATA:
                man = load(Path(path).parent / "MANIFEST.json")
                if man.get("rows") != len(ids) or man.get("full.meta.jsonl") != doc["meta_sha256"]:
                    refuse(path, "its MANIFEST.json counts other rows or names another .meta.jsonl")
                back, left = man, Counter()
                while True:                                       # v9.7b = v9.7a and more rows, v9.8c = v9.8a and rows of v9.7b
                    left.update({k: v for k, v in back["stats"].items() if k.startswith("left out")})
                    if "from" not in back or any("corrected" in k for k in back["stats"]):
                        break
                    back = load(Path(next(iter(back["from"]))).parent / "MANIFEST.json")
                fixed = Counter()                                     # corrected fields of the image-metadata answers, by what they name
                for k, v in back["stats"].items():
                    if k.startswith("metadata field corrected"):
                        fixed[CORRECTED.get(k.removeprefix("metadata field corrected, rule ")) or refuse(path, f"the texts have no words for {k!r}")] += v
                doc.update(sha256=man["full.jsonl"], parts=dict(sorted(parts.items())), new_parts=dict(sorted(new.items())), again=len(ids) - sum(new.values()),
                           corrected=sum(fixed.values()), corrected_by=dict(sorted(fixed.items())), corrected_examples=n_mended,
                           left_out=dict(sorted(left.items())), uncertain=sum(left[k] for k in UNCERTAIN), reuse=dict(sorted((+reuse).items())),
                           made_from=dict(man.get("from") or {}))
                if any("did not fit" in k for k in back["stats"]):
                    refuse(path, "some corrections did not fit (MANIFEST.json)")
                if first_entries is None or not set(entries) <= first_entries:
                    refuse(path, f"it holds dataset entries that v9.6a does not have: {sorted(set(entries) - (first_entries or set()))[:5]}")
            out.append(doc)
    for k, s in (shared or {}).items():
        if len(held[k]) != len(s):
            refuse("the shared patients", f"the training files hold {len(held[k])} of the {len(s)} examples that the list ({k}) names")
    return {"files": out, "different": len(seen), "entries": len(per), "per_entry": {e: dict(c) for e, c in sorted(per.items())}, "near_different": len(exceptions.pop("", ())),
            "says_more": {e: len(x) for e, x in exceptions.items() if x}, "union": str(union), "union_sha256": F.sha256(union)}


# -------------------------------------------------------------------------------------------------- how the layers were chosen
def screening(out: Path, rows: Path, gone: list[int], unused_by: Path) -> dict:
    """layers/screen.py's records: how many windows of 4 neighbouring layers were compared, on how many of our own training examples (none
    of them in the data of the first later training), and the rank of each removed window in its stage (1 = the smallest loss)."""
    doc = json.loads(Path(rows).read_text())
    used = {json.loads(x)["sample_id"] for x in open(unused_by)}
    ids = [r.get("sample_id") for r in doc]
    if any(i in used for i in ids if i):
        refuse(rows, "some of the examples were used in the training")
    blocks = [gone[i:i + 4] for i in range(0, len(gone), 4)]
    ranks, compared = [], 0
    stages = {}
    for f in Path(out).glob("s*_w*.json"):
        m = re.fullmatch(r"s(\d+)_w(\d+)-(\d+)\.json", f.name)
        if m:
            stages.setdefault(int(m[1]), {})[int(m[2]), int(m[3])] = json.loads(f.read_text())["score"]
    for b in blocks:
        got = [(s, sorted(w.values()).index(w[b[0], b[-1]]) + 1, len(w)) for s, w in stages.items() if (b[0], b[-1]) in w]
        if not got:
            refuse(out, f"no result for the window {b[0]} to {b[-1]}")
        s, r, n = min(got, key=lambda x: x[1])
        ranks.append({"window": [b[0], b[-1]], "stage": s, "rank": r, "of": n})
        compared = max(compared, n)
    return {"examples": len(doc), "windows": compared, "ranks": ranks}


def factors_of(folder: Path, k: int, layers: int, ends: list[str], alphas: Path) -> dict:
    """The factors that layers/bakek.py multiplied in: the calibration's record for this model and number."""
    hits = [(f, d) for f in sorted(Path(alphas).glob("alpha_*.json")) if (d := load(f)).get("k") == k and F._same(d.get("model"), folder)]
    hits = [(f, d) for f, d in hits if len(d["alpha"]) == layers and [f"{min(d['alpha']):.3f}", f"{max(d['alpha']):.3f}"] == ends]
    if len(hits) != 1:
        refuse(alphas, f"{len(hits)} calibration records fit {folder} with {k} experts per token and factors {ends}")
    return {"file": str(hits[0][0]), "alpha": hits[0][1]["alpha"]}


# ------------------------------------------------------------------------------------------------------------ the two records
LOW_KEYS = ("k", "from_k", "form", "factors", "n_cal", "compared", "first", "continued", "again", "growth", "weights")


def _plain(x):
    return json.loads(json.dumps(x, default=str))


def make_earlier(export: Path, base_dir: Path, base: str, keep: dict, select: dict, heal_start: Path, start_verify: Path, k_chosen: Path,
                 calib_log: Path) -> dict:
    """Changes 1 to 8, checked on X3's untrimmed export exactly as for X3's own package."""
    from package import submission as S
    from package.param_count import census
    keep_doc = S.check_keep(keep)
    low = F.lineage(start_verify, k_chosen, calib_log, export, heal_start)
    if not low["again"]:
        refuse(export, "not X3: no training after the change of the number of experts per token")
    checks = F.checks(export, base_dir, keep_doc["keep"], heal_start, None, low)
    cfg = json.loads((Path(export) / "config.json").read_text())
    ctx = S.moe_context(Path(export), cfg, census(export), base, base_dir, "moe_heal", keep=keep_doc, select=S.select_info(select, keep_doc),
                        heal_start=heal_start, checks=checks, low=low)
    ctx["low"] = {k: low[k] for k in LOW_KEYS}
    return _plain({"kind": "mmbu_changes_1_to_8", "base": base, "x3": str(Path(export).resolve()), "x3_weights": low["weights"],
                   "start": str(Path(low["start"]).resolve()), "start_weights": low["start_weights"], "keep": keep_doc["keep"], "context": ctx})


def load_earlier(p: Path) -> dict:
    doc = load(p)
    if doc.get("kind") != "mmbu_changes_1_to_8":
        refuse(p, "not the record of changes 1 to 8")
    low = doc["context"]["low"]
    low["compared"] = {int(k): v for k, v in low["compared"].items()}
    return doc


def geometry(folder: Path) -> dict:
    """Layers, experts and counts of a folder, from its config.json and its tensors."""
    from package.param_count import census
    cfg = json.loads((Path(folder) / "config.json").read_text())
    c, t = census(folder), cfg["text_config"]
    m, lt = c["moe"], t.get("layer_types") or []
    n = t["num_hidden_layers"]
    if m["problems"] or m["layers"] != n or len(lt) != n or any((x == "full_attention") != (i % 4 == 3) for i, x in enumerate(lt)):
        refuse(folder, f"{n} layers, {m['layers']} of them with experts, {m['problems']}: not the base's repeating pattern of layers")
    return {"layers": n, "linear": lt.count("linear_attention"), "full": lt.count("full_attention"), "experts": m["num_experts"], "top_k": m["top_k"],
            "total": c["total"], "active": c["active"], "rows": next((s[0] for x, s in _vocab_shapes(folder)), None)}


def _vocab_shapes(folder: Path):
    from package.submission import VOCAB_TENSORS, iter_tensors_of
    return [(n, sh) for n, dt, sh, *_ in iter_tensors_of(folder) if n in VOCAB_TENSORS]


def check_added_set(data: dict, round_facts: dict) -> None:
    """The questions that were added to our own validation sets share no group or record with any later training file: the check named the file
    itself, or every file that it was put together from."""
    known = round_facts["own_sets"]["leak_checked"]
    for x in data["files"]:
        if x["name"] not in OLD_DATA and x["sha256"] not in known and not (x["made_from"] and all(h in known for h in x["made_from"].values())):
            refuse(x["file"], "no check of this file, or of the files it was made from, against the questions that were added to our own validation sets")


def check_scored(stages: list[dict], round_facts: dict) -> None:
    """The texts say of every average that no snapshot of its training was scored, chosen or left out."""
    for st in stages:
        hit = [x for x in round_facts["own_sets"]["snapshots_scored"] if st["kind"] == "train" and Path(x).is_relative_to(st["training"]["run"])]
        if hit:
            refuse(hit[0], "this snapshot was scored on its own, but the texts say of its training that no snapshot was scored, chosen or left out")


def read(export: Path, trim: Path, earlier: Path, union: Path, base_dir: Path, *, layers_out: Path | None = None, round_facts: dict | None = None,
         shared: dict | None = None, corrections: Path | None = None) -> dict:
    """later.json for the candidate `export` and its vocabulary trim."""
    e = load_earlier(earlier)
    roots = {Path(e["x3"]): ROOT_X3, Path(e["start"]): ROOT_START}
    nodes = walk(export, roots)
    if Path(e["x3"]) not in nodes or len(nodes) < 2:
        refuse(export, "X3 is not among the models it came from: changes 7 and 8 of the card would be wrong")
    for d, want in ((e["x3"], e["x3_weights"]), (e["start"], e["start_weights"])):
        if Path(d) in nodes and F.weights_sha(Path(d)) != want:
            refuse(d, f"its weights are not those of {earlier}")
    nodes = number(nodes)
    stages, used, opened = [], {}, {}

    def folder(d: Path) -> Folder:
        return opened.setdefault(d, Folder(d))
    for d, o in nodes.items():
        if o["kind"] == "root":
            continue
        new, src = folder(d), folder(o["parents"][-1])
        st = {"kind": o["kind"], "step": o["step"], "from": [nodes[p]["step"] for p in o["parents"]], "dir": str(d), "weights": F.weights_sha(d)}
        if o["kind"] == "train":
            t = training(d, o["parents"][0], o["snapshots"]) | {"began": started(d)}
            live = [s for s in o["snapshots"] if any(s.glob("*.safetensors"))]
            if live and len(live) != len(o["snapshots"]):
                refuse(d, "only some of its snapshots still have weights")
            snaps = [Folder(s) for s in live]
            st.update(training=t, check=check_trained(new, src, snaps, t["vision"]))
            for s in snaps:
                s.close()
            for f in t["data"]:
                used.setdefault(f, []).append(o["step"] - 1)
        elif o["kind"] == "blend":
            st.update(lam=o["lam"], check=check_blend(new, folder(o["parents"][0]), src, o["lam"]))
        elif o["kind"] == "back":
            st.update(lam=o["lam"], check=check_back(new, src, o["lam"], base_dir, e["keep"]))
        elif o["kind"] == "cut":
            g = geometry(o["parents"][-1])
            st.update(gone=o["gone"], left=o["left"], of=g["layers"], check=check_cut(new, src, o["gone"]))
            if g["layers"] - len(o["gone"]) != o["left"] or len(o["gone"]) % 4 or any(b != list(range(b[0], b[0] + 4)) for b in
                                                                                     (o["gone"][i:i + 4] for i in range(0, len(o["gone"]), 4))):
                refuse(d, f"the removed layers {o['gone']} are not groups of 4 neighbouring layers")
        else:
            g = geometry(o["parents"][-1])
            a = factors_of(o["parents"][-1], o["k"], g["layers"], o["ends"], layers_out.parent if layers_out else Path("."))
            if (g["top_k"], geometry(d)["top_k"]) != (o["from_k"], o["k"]):
                refuse(d, "its config.json or its source's has another number of experts per token than MIX.txt says")
            st.update(k=o["k"], from_k=o["from_k"], ends=o["ends"], factors=a["file"], check=check_fewer(new, src, a["alpha"]))
        stages.append(st)
    files = {d: "" for d in e["context"]["low"]["continued"]["data"] + e["context"]["low"]["again"]["data"]}
    if [data_name(x) for x in files] != list(OLD_DATA):
        refuse(earlier, f"the trainings before X3 used {list(files)}")
    files = {f: OLD_DATA[data_name(f)] for f in files}
    for f, steps in used.items():
        if f in files:
            refuse(f, "a later training used the data of an earlier one unchanged: the texts have no words for it")
        files[f] = f"change{'s' * (len(steps) > 1)} " + " and ".join(str(s) for s in steps)
    data = data_facts(files, union, shared, corrections)
    if round_facts is not None:
        check_added_set(data, round_facts)
        check_scored(stages, round_facts)
    for st in stages:
        if st["kind"] == "train":
            doc = next(x for x in data["files"] if x["file"] == st["training"]["data"][0])
            if doc["sha256"] != st["training"]["data_sha256"]:
                refuse(doc["file"], "its MANIFEST.json names another sha256 than the training's plan")
            st["training"]["rows"] = doc["rows"]
        if st["kind"] == "cut":
            first = next((x for x in data["files"] if x["name"] not in OLD_DATA), None)
            if layers_out is None or first is None:
                refuse(st["dir"], "no records of how the layers were chosen")
            st["chosen"] = screening(layers_out, layers_out.parent / "rows.json", st["gone"], Path(first["meta"])) | {"unused_by": first["used_in"]}
    for f in opened.values():
        f.close()
    trim, tr = Path(trim), load(Path(trim) / "trim_report.json")
    keep = load(trim / "vocab_remap.json")["keep"]
    if not F._same(tr.get("source"), export) or (tr.get("proofs") or {}).get("ok") is not True or tr.get("kept") != len(keep):
        refuse(trim, f"not the proven trim of {export}")
    want = {str(Path(x["file"])): x.get("sha256") for x in data["files"]}
    scanned = {x["path"]: x["sha256"] for x in (tr["corpus"].get("sft_files") or [])}
    missing = sorted(f for f, h in want.items() if f not in scanned or (h and scanned[f] != h))
    if missing:
        refuse(trim, f"its proofs did not read the training files {missing}")
    same = F.same_check(trim, Path(export), keep)
    if same["problems"]:
        refuse(trim, "; ".join(same["problems"]))
    g = geometry(trim)
    if g["rows"] != len(keep) or {k: v for k, v in g.items() if k in ("layers", "experts", "top_k")} != {k: v for k, v in geometry(export).items() if k in ("layers", "experts", "top_k")}:
        refuse(trim, "its config.json does not fit the export")
    return _plain({"kind": "mmbu_later_rounds", "export": str(Path(export).resolve()), "trim": str(trim.resolve()), "earlier": str(earlier),
                   "earlier_sha256": F.sha256(earlier), "stages": stages, "steps": max(o["step"] for o in nodes.values()), "geometry": g,
                   "package_weights": F.weights_sha(trim), "vocabulary_check": {k: same[k] for k in ("tensors", "identical")}, "data": data,
                   "round": round_facts or {}})


# --------------------------------------------------------------------------------------------------- package.submission's side
def check_inputs(moe_in: dict, given: list[str], trainable: str, src: Path, limit: int) -> dict:
    """The MoE inputs of a package with --moe-later: later.json with its earlier.json, and only what the dry runs, the template check, the
    own-set record and the look add. {"later", "earlier", "kernel", "template_check", "length", "runs", "look"}."""
    from package import submission as S
    other = sorted(set(given) - {"later", "kernel", "template_check", "gate_record", "look_record"})
    if trainable != "moe_heal" or other:
        raise SystemExit(f"--moe-later goes with --trainable moe_heal and holds the stages itself: not with {other or trainable}")
    doc = load(moe_in["later"])
    if doc.get("kind") != "mmbu_later_rounds" or F.sha256(Path(doc["earlier"])) != doc["earlier_sha256"]:
        raise SystemExit("--moe-later: not the record that package.later_rounds read wrote, or its earlier.json changed")
    if F.weights_sha(src) != doc["package_weights"]:
        raise SystemExit(f"--moe-later: the weights in {src} are not those that were compared")
    gate, length, runs, look = moe_in.get("gate_record"), None, None, None
    if gate is not None:
        w = (gate.get("run") or {}).get("safetensors")
        if gate.get("phase") != "prelook" or w not in (doc["stages"][-1]["weights"], doc["package_weights"]):
            raise SystemExit(f"--moe-gate-record: not the own-set record (phase {gate.get('phase')!r}) of this candidate's weights")
        length = {"truncated": gate["bars"]["FORMAT"]["cut_off"]["total"], "note": F.cut_replies(gate, limit)}
        runs = check_runs(gate)
        if length["note"]:
            length["note"] = length["note"].replace(" (before the vocabulary reduction)", f" ({_runs_words(runs)})" + (" before the vocabulary reduction" if w != doc["package_weights"] else ""))
    if moe_in.get("look_record") is not None:
        look = F.look_info(moe_in["look_record"], gate)
    return {"later": doc, "earlier": load_earlier(Path(doc["earlier"]))["context"],
            "kernel": S.kernel_record(moe_in["kernel"]) if moe_in.get("kernel") is not None else None,
            "template_check": S.template_check_record(moe_in["template_check"], src) if moe_in.get("template_check") is not None else None,
            "length": length, "runs": runs, "look": look}


def check_runs(gate: dict) -> dict:
    """In how many runs of our own validation sets the package was compared with our previous model's: {"sets": how many sets, "each": runs of each of them,
    "counting": runs of the set of counting questions, "replies": of this model, in all of them, "again": how many runs broke off and were made again as a
    whole, "course": every new model that went through these runs, in the order in which they began, each {"this": is it this model, "missed": the limits that it missed,
    "single": the limits that it had missed in its single run before}, "listed": how many of those after the first stood in the list that we wrote after the first result and
    before any later one, "withdrawn": how many further ones were begun and withdrawn for a reason outside their results}."""
    r = gate.get("runs")
    if not isinstance(r, dict) or any(type(r.get(k)) is not int or r[k] < 0 for k in ("sets", "each", "counting", "replies", "again", "listed", "withdrawn")) \
            or min(r["sets"], r["each"], r["counting"]) < 1 or r["replies"] != gate["bars"]["FORMAT"]["replies"]:
        raise SystemExit(f"--moe-gate-record: does not say in how many runs of our own validation sets this model was scored: {r!r}")
    c = r.get("course")
    if not isinstance(c, list) or [x["missed"] for x in c if x["this"]] != [[]] or not r["listed"] < len(c) or {k for x in c for k in x["missed"] + x["single"]} - set(LIMITS):
        raise SystemExit(f"--moe-gate-record: does not say how the new models went through these runs, or this model missed a limit: {c!r}")
    return r


TIMES = {1: "once", 2: "twice", 3: "three times", 4: "four times", 5: "five times", 6: "six times", 7: "seven times", 8: "eight times", 9: "nine times"}
NUMBERS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}


ORDER = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth")
# the gate's names of our limits -> what they are about, after 'the limit on'
LIMITS = {"MSV_ID_P1": "our main set of held-out questions", "MSV_ID_P2": "image metadata", "EXT5": "the first of three sets of questions from datasets that we had added late",
          "EXT6": "the second of three sets of questions from datasets that we had added late", "EXT7": "the third of three sets of questions from datasets that we had added late", "PROXY": "datasets that we had never trained on", "COUNTING": "counting questions", "BOXES": "boxes",
          "CELL": "labels that had been asked too rarely", "NEIGHBOUR": "labels that are easily confused with the rarely asked ones", "FORMAT": "replies that cannot be read or are cut off"}


def _runs_words(r: dict) -> str:
    return f"{NUMBERS.get(r['each'], r['each'])} runs of every set, {NUMBERS.get(r['counting'], r['counting'])} of the counting questions"


def check_meta(doc: dict, meta) -> None:
    """The model card's data list is made from the examples of all trainings, each once."""
    if [str(m) for m in meta or []] != [doc["data"]["union"]] or F.sha256(Path(doc["data"]["union"])) != doc["data"]["union_sha256"]:
        raise SystemExit(f"--training-meta must be {doc['data']['union']}, the examples of all trainings, unchanged")


def context(repo: Path, cfg: dict, c: dict, base: str, base_dir: Path, inputs: dict) -> dict:
    """package.submission.moe_context of a later model: the geometry and the counts of the package itself, the changes 1 to 8 as they were
    checked ("earlier"), and the later ones ("later")."""
    from package import submission as S
    doc, before = inputs["later"], inputs["earlier"]
    g = geometry(repo)
    if g != doc["geometry"]:
        raise SystemExit(f"--moe-later: the package has {g}, the record {doc['geometry']}")
    ctx = S.moe_geometry(repo, cfg, c, base, base_dir)
    ctx.update(recipe="moe_heal", soup_n=None, checks=before["checks"], planned=None, kernel=inputs["kernel"], template_check=inputs["template_check"],
               continued=None, length=inputs["length"], runs=inputs["runs"], look=inputs["look"], stage1=before["stage1"], prune=before["prune"], heal=before["heal"],
               low=before["low"], earlier=dict(before, superseded=True), later=doc)
    if ctx["experts"] != before["experts"] or ctx["base_experts"] != before["base_experts"] or ctx["base_top_k"] != before["base_top_k"]:
        raise SystemExit(f"--moe-later: {ctx['experts']} experts per layer, change 2 kept {before['experts']}")
    fewer = [s["k"] for s in doc["stages"] if s["kind"] == "fewer"]
    if ctx["top_k"] != ([before["low"]["k"]] + fewer)[-1] or ctx["layers"] != ctx["base_layers"] - sum(len(s["gone"]) for s in doc["stages"] if s["kind"] == "cut"):
        raise SystemExit(f"--moe-later: {ctx['top_k']} experts per token and {ctx['layers']} text layers do not follow from the changes")
    return ctx


# ------------------------------------------------------------------------------------------------------------------ the words
def _pct(x: float) -> str:
    return f"{x:g}"


def _seeds(t: dict) -> str:
    return f"seed {t['seed']}" + ("" if t["data_seed"] == t["seed"] else f", data-order seed {t['data_seed']}")


def _train_words(s: dict, moe: dict) -> str:
    from package import model_card as M
    t, c = s["training"], s["check"]
    lr = M._rate(t["learning_rate"])
    own = [f"{M._rate(t[k])} for the {w}" for k, w in (("vit_lr", "vision encoder"), ("aligner_lr", "projector")) if t[k] and t[k] != t["learning_rate"]]
    resumed = "".join(f"; after an interruption it was resumed from its checkpoint at step {n:,}" for n in t["resumed_from"])
    what = ("the same parameters as in step 3 were trained, and now also the vision encoder and the projector" if t["vision"] else
            "the same parameters as in step 3 were trained")
    return (f"further training on repaired data: the model of step {s['from'][0]} was trained further, supervised as before and without a distillation teacher, on "
            f"{t['rows']:,} training examples ({M.CARD_NAME}, '{REPAIR}'); {what}: {c['trainable']:,} of the model's {c['stored']:,} parameters. {t['steps']:,} steps (about "
            f"{t['epochs']:g} {'epoch' if t['epochs'] == 1 else 'epochs'}) on {M._n(t['gpus'], 'GPU')}; the learning rate rose to {lr}"
            f"{' (' + ', '.join(own) + ')' if own else ''} in a {100 * t['warmup_ratio']:g}% warm-up, fell along a half cosine to {_pct(100 * t['low_rate'] / t['learning_rate'])}% "
            f"of that at step {t['low_from']:,} and then stayed there ({_seeds(t)}){resumed}. Snapshots of the weights were kept every {t['every']:,} steps from step "
            f"{t['at'][0]:,} on, {t['n']:,} in all")


def _average_words(s: dict, last: bool) -> str:
    t, c = s["training"], s["check"]
    who = "the released weights are" if last else "the model of this step is"
    again = "; the average was computed again from the snapshots, with the same bytes" if c["recomputed"] else ""
    return (f"{who} the uniform average of these {t['n']:,} snapshots (weight 1/{t['n']} each), without the model of step {s['from'][0]}; no snapshot was scored, chosen or "
            f"left out (checked tensor by tensor against the model of step {s['from'][0]}: {c['changed']:,} of the {c['scope']:,} trained tensors differ, and the other "
            f"{c['identical']:,} tensors are byte-identical to it{again})")


def _layers_words(gone: list[int]) -> str:
    from package import model_card as M
    return M._and([f"{gone[i]} to {gone[i + 3]}" for i in range(0, len(gone), 4)])


def _shares(every: list[dict], step: int) -> dict[int, float]:
    """How much each model that is not itself a blend counts in the model of `step`: {its step: weight}."""
    s = next((x for x in every if x["step"] == step and x["kind"] == "blend"), None)
    if s is None:
        return {step: 1.0}
    out: Counter = Counter()
    for p, w in zip(s["from"], (1 - s["lam"], s["lam"])):
        for k, v in _shares(every, p).items():
            out[k] += w * v
    return dict(out)


def _stage_words(s: dict, moe: dict, last: bool) -> list[str]:
    """One or, for a training with its average, two items of the card's list of changes."""
    from package import model_card as M
    if s["kind"] == "train":
        return [_train_words(s, moe), _average_words(s, last)]
    who, c = "the released weights are" if last else "the model of this step is", s["check"]
    if s["kind"] == "blend":
        a, b = s["from"]
        lam, rest = s["lam"], round(1 - s["lam"], 6)
        w = _shares(moe["later"]["stages"], s["step"])
        if len(w) > 1 and min(w) > ROOT_X3 and max(abs(x - 1 / len(w)) for x in w.values()) < 1e-9:            # every model counts the same
            n, made = len(w), ""
            if n > 2:                                                                                     # made from an earlier average, in one more step
                part = [f"{Fraction(x).limit_denominator(100)} x the {'average' if len(_shares(moe['later']['stages'], y)) > 1 else 'model'} of step {y}" for x, y in ((lam, b), (rest, a))]
                made = ", calculated as " + " + ".join(part)
            which = f"the model of step {min(w)} and the model of step {max(w)}" if n == 2 else f"the models of steps {M._and([str(x) for x in sorted(w)])}"
            return [f"plain average of {({2: 'two', 3: 'three', 4: 'four'}).get(n, str(n))} of our models: in every weight in which they differ, {who} the mean of {which} (weight 1/{n} each{made}). "
                    "Nothing was trained in this step; which models to average, and whether to take the average, was decided on our own validation sets (checked: computed again, all "
                    f"{c['tensors']:,} tensors have the same bytes; {c['mixed']:,} of them differ between the two folders that it was calculated from)"]
        if lam <= 1:
            what = f"blend of two of our models: in every weight in which they differ, {who} {_pct(lam)} x the model of step {b} + {_pct(rest)} x the model of step {a}"
        else:
            what = (f"longer step: in every weight in which they differ, {who} the model of step {a} + {_pct(lam)} x (the model of step {b} - the model of step {a}), "
                    "so further in the direction of the training than the training itself went")
        return [f"{what}. Nothing was trained in this step; the factor was chosen on our own validation sets (checked: computed again, all {c['tensors']:,} tensors have the "
                f"same bytes; {c['mixed']:,} of them differ between the two models)"]
    if s["kind"] == "back":
        return [f"step back toward the base model: in the weights that our trainings after the pruning changed (the experts' gate and up projections, the routers, the shared "
                f"experts' gate and up projections, the vision encoder and the projector), {who} {_pct(s['lam'])} x the model of step {s['from'][0]} + {_pct(round(1 - s['lam'], 6))} x "
                f"the base model, with the same kept experts; every other weight is that of step {s['from'][0]}. Nothing was trained in this step; the factor was chosen on our "
                f"own validation sets (checked: computed again, all {c['tensors']:,} tensors have the same bytes)"]
    if s["kind"] == "cut":
        h, n = s["chosen"], len(s["gone"])
        return [f"fewer text layers: {n} of the {s['of']} text layers were left out, numbers {_layers_words(s['gone'])} (counted from 0), and {s['left']} remain; nothing was "
                f"trained in this step, and every other weight stayed as it was (checked: all {c['tensors']:,} tensors are byte-identical, only the layer numbers changed; "
                f"{c['removed_parameters']:,} parameters went). Only groups of 4 neighbouring layers can go, because the order of 3 linear-attention layers and 1 "
                f"full-attention layer repeats. The group{'s were' if n > 4 else ' was'} chosen by how little the loss of the right answers rose without "
                f"{'them' if n > 4 else 'it'}, measured for {h['windows']} such groups on {h['examples']:,} of our own training examples that {h['unused_by']} did not use. No "
                "evaluation data was used"]
    lo, hi = s["ends"]
    return [f"fewer experts per token again: the router now sends each token to {s['k']} experts instead of {s['from_k']} (`num_experts_per_tok`: {s['k']}); nothing was trained in "
            f"this step. As in step 6, the down projections of all kept experts were multiplied by one factor per layer ({lo} to {hi}), measured on at most 240 rows of our own "
            f"training data; no new parameter and no custom code (checked: all {c['scaled']:,} down-projection tensors are those of step {s['from'][0]} times their layer's "
            f"factor, and the other {c['same']:,} tensors are byte-identical)"]


def stages(moe: dict) -> list[str]:
    every = moe["later"]["stages"]
    return [x for i, s in enumerate(every) for x in _stage_words(s, moe, i == len(every) - 1)]


def layers_clause(moe: dict) -> str:
    """'' or the words for a model with fewer text layers than the base."""
    return "" if moe["layers"] == moe["base_layers"] else f"{moe['layers']} of the base's {moe['base_layers']} text layers"


REPAIR = "Repaired training data"
SHARED = "Patients shared with validation parts"
ARCADE = {"arcade_stenosis", "arcade_syntax"}                       # two entries of one dataset that share images across their official splits
KVASIR = {"kvasir_v2", "kvasir_seg", "hyperkvasir"}                 # the training half of a challenge of 2017, and the two datasets that also hold images of its test half
MORE_CASES = f'More cases are listed under "{SHARED}".'            # after the examples in TRAINING_DATA.md's first paragraph (package.model_card.never_trained_sentence); the card: more_cases
SHARED_WHAT = ("Some training examples show a patient, video, slide, image or other unit that also appears in an official validation part, or in our own holdout, of the same or a related "
               "dataset. In their own dataset all of them are training material (its official training split, an official cross-validation fold that we train on, or data without an official "
               "split).")
VOCABULARY = "Vocabulary"
# when we had counted the examples that share a patient with a validation part (or anything like it): those in the entries of the first search, and the others
FIRST_SEARCH, SECOND_SEARCH = "20261224-213900", "20261225-120200"
FAMILIES = {"livecell_": "LIVECell", "ocelot_": "OCELOT", "monusac2020_": "MoNuSAC", "monuseg_": "MoNuSeg", "nucls": "NuCLS", "camelyon16_": "CAMELYON16", "cholec80_": "Cholec80",
            "nuinsseg_": "NuInsSeg"}                              # how the id of a dataset entry begins -> the name of its dataset, for the examples found by id only


def _files(moe: dict) -> tuple[list[dict], list[dict]]:
    f = moe["later"]["data"]["files"]
    return [x for x in f if x["name"] in OLD_DATA], [x for x in f if x["name"] not in OLD_DATA]


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def data_sizes(moe: dict) -> str:
    """'950,900 in changes 1, 3 and 4, ... and 835,672 in change 9'."""
    from package import model_card as M
    return M._and([f"{x['rows']:,} in {x['used_in']}" for x in moe["later"]["data"]["files"]])


def _kinds(x: dict, key: str) -> dict:
    c: Counter = Counter()
    for p, n in x[key].items():
        c[PARTS[p]] += n
    return c


def repair_lines(moe: dict, table: str | None = None) -> list[str]:
    """The bullets on what was wrong in the data, what each later training used, the corrected answers and how all this was decided. table: where the numbers per dataset
    entry are, in the words of TRAINING_DATA.md; without it the bullets are the card's, with a last one on the examples that show a patient of a validation part (shared_line)."""
    from package import model_card as M
    card = table is None
    old, new = _files(moe)
    r = moe["later"]["round"]["repair"]
    table = table or f"[`{M.DATA_LIST_NAME}`]({M.DATA_LIST_NAME})"
    out = [f"- {REPAIR} ({M._and([x['used_in'] for x in new])}): for questions about a marked box, a marked area or the place of an object, the program that picks our training questions had "
           "given an image with several labelled structures only to the label that is rarest in its dataset. Labels that are on almost every image of a dataset were therefore almost never "
           f"asked about: for {r['cells']:,} combinations of dataset entry, question type and label, change 7's data held fewer than {r['rows_below']} examples although at least {r['images_min']} training images could be used for them, and for {r['never']:,} of "
           f"them none (for example the aorta in one CT entry, which {r['aorta_images']:,} images show). Our own validation sets were drawn by the same rule and did not "
           "show the error."]
    for i, x in enumerate(new):
        k, n = _kinds(x, "parts"), _kinds(x, "new_parts")
        if not i:
            which = [f"{k['again']:,} of the {old[-1]['rows']:,} examples of change 7",
                     f"{k['repair']:,} new ones for these and other labels with fewer than {r['new_below']} examples of a question type (from the datasets' own labels)",
                     *([f"{k['extra']:,} new ones from records of the same dataset entries that we had not used before (for some of them, another entry had used the same image)"]
                       if k["extra"] else [])]
        else:
            u, before = x["reuse"], M._and([y["used_in"] for y in new[:i]])
            small = (" (from small groups: at most 100 examples of one dataset entry that share the question type and, in most cases, the answer or the end of the question)"
                     if u.get("old again") == x["parts"].get("small") else "")                       # mix98.py, KEEP
            which = [f"{m:,} {w}" for m, w in ((u.get("old first"), f"of change 7's that {before} had not used"), (u.get("old again"), f"of change 7's that {before} had used too{small}"),
                                               (u.get("new again"), f"of the new ones of {before}"),
                                               (n["repair"], "more new ones for labels that had been asked too rarely")) if m]
        out.append(f"- {_cap(x['used_in'])} used {'the same ' if x['used_in'].startswith('changes') else ''}{x['rows']:,} examples: " + (", ".join(which[:-1]) + ", and " if which[1:] else "") + which[-1] + ".")
    out += corrected_line(moe)
    out.append("- How these examples were chosen: no dataset was added after change 7, and no text of a proprietary model was used. Which labels were asked about, and how often, was decided from our own training "
               "data and our own validation sets, without looking at the public dev set; only the upper limits for new examples on some image types (light and fluorescence microscopy, "
               "endoscopy, dermoscopy and other optical images) were those of an earlier round, which aggregate dev scores had helped to set. The numbers per dataset entry are in "
               f"{table}.")
    return out + ([shared_line(moe)] if card else [])


def corrected_line(moe: dict) -> list[str]:
    """The bullet on the corrected image-metadata answers; none if no file has any."""
    from package import model_card as M
    new, d, r = _files(moe)[1], moe["later"]["data"], moe["later"]["round"]["repair"]
    fixed = [x for x in new if x["corrected"]]
    if not fixed:
        return []
    by = {k: sum(x["corrected_by"].get(k, 0) for x in fixed) for k in ("body_part", "stain")}
    words = (("body_part", "on the body part"), ("stain", "on the stain or contrast agent"))
    each_file = [f"{x['corrected']:,} answers in {x['corrected_examples']:,} image-metadata examples of {x['used_in']} (" +
                 ", ".join(f"{x['corrected_by'][k]:,} {w}" for k, w in words if x["corrected_by"].get(k)) + ")" for x in fixed]
    but = [f"in {d['near_different']:,} different examples it follows from a label on a neighbouring slice of the same scan, at most {r['near_slices']} slices away"] if d["near_different"] else []
    but += [f"{d['says_more'][e]:,} different examples of `{e}` now say {value}, although {source}" for e, value, source in SAYS_MORE if d["says_more"].get(e)]
    left = [f"{x['uncertain']:,} image-metadata examples whose value we could not confirm were left out of {x['used_in']}." for x in new if x["uncertain"]]
    return [f"- Corrected answers: {M._and(each_file)} differ from our earlier data." +
            (" The body part is now more specific, for example \"lung\" instead of \"chest\"." if by["body_part"] else "") +
            (" The stain or contrast agent is now named in a shorter or uniform way, for example \"intravenous contrast\" without the remark that the agent was not reported." if by["stain"] else "") +
            " Each new value follows from the documents of the dataset or from a label on the image" +
            (f", with {NUMBERS[len(but)]} exception{'' if len(but) == 1 else 's'}: {'; '.join(but)}" if but else "") +
            ". " + " ".join([*left, "Changes 1, 3, 4 and 7 used the earlier answers."])]


def more_cases(moe: dict) -> str:
    """The card's own words for MORE_CASES (its item on these examples lists none), after the one case that such an item must name itself: images of a test half. The numbers: _kvasir_line."""
    from package import model_card as M
    return ("Images of the test half of an endoscopy challenge of 2017 are in our training data as well, through two other public datasets (`kvasir_seg` and `hyperkvasir`; details in "
            f'{M.DATA_LIST_NAME}). More cases are listed in {M.DATA_LIST_NAME}, section "{SHARED}".')


def former_tests(moe: dict, disc: dict) -> str:
    """package.fewer_rows names the former test cases in the KiTS23 training set (added on 2026-12-26). The cards of this kind stay as they were: no model of this kind was uploaded, and one that is needs the count first."""
    return ""


def answers_note(moe: dict) -> str:
    """After the card's words on where the answers of the image-metadata examples come from: some corrected ones come from the image's own labels."""
    return " or, for some corrected answers, from a label on the image" if any((x.get("corrected_by") or {}).get("body_part") for x in _files(moe)[1]) else ""


def by_label_note(moe: dict) -> str:
    """After the card's words on the documented properties: in some dataset entries a property differs from image to image. It then follows from the dataset's own labels of the image, by the
    registry's list of values per label. The counts: facts.py, from the answers of the training files."""
    n = moe["later"]["round"]["by_label"]
    return f"; in {n['body_part']:,} entries the body part, and in {n['other']:,} entries another of these properties, follows from the dataset's own labels of the image"


def _scope_of_search(s: dict) -> str:
    return (f"This search covered our own holdout and the validation parts of {s['val_entries']:,} dataset entries; other validation parts and official test sets were not part of it.")


def _counted_when(late: list[int]) -> str:
    """late: the trainings that began when we had counted the examples in their data."""
    from package import model_card as M
    return "We counted these examples only after the trainings that used them had started." if not late else \
        f"We counted these examples only on 24 and 25 December 2026; change{'s' if late[1:] else ''} {M._and([str(n) for n in late])} started after that and used them too."


def shared_line(moe: dict) -> str:
    """The card's bullet on the examples on a patient, video, slide, image or other unit that also belongs to a validation part or to our own holdout. The numbers for every
    training, the datasets and the known cases are in TRAINING_DATA.md (shared_section)."""
    from package import model_card as M
    s = shared_facts(moe)
    n = {k: sum(s[k]["entries"].values()) for k in KINDS}
    return (f"- {SHARED}: {SHARED_WHAT[0].lower()}{SHARED_WHAT[1:]} In {len(s['searched']):,} of the {s['of']:,} dataset entries we searched by id and by picture and found {n['both']:,} different "
            f"examples. In the other {s['of'] - len(s['searched']):,} entries we searched by id and found {n['by_id']:,} different examples; a comparison by picture found {n['by_picture']:,} more. "
            f"Some cases may still be missing. {_scope_of_search(s)} {_counted_when(s['late'])} Some of the overlaps we had known before the first training and had accepted. The numbers for each "
            f"training, the datasets and what we had known before: [`{M.DATA_LIST_NAME}`]({M.DATA_LIST_NAME}), section \"{SHARED}\".")


KINDS = ("both", "by_id", "by_picture")                            # the rows of the table below


def shared_section(moe: dict) -> list[str]:
    """TRAINING_DATA.md's section on the same, in full."""
    from package import model_card as M
    s = shared_facts(moe)
    n, rest = len(s["searched"]), s["of"] - len(s["searched"])
    row = lambda what, k: f"| {what} | " + " | ".join(f"{x:,}" for x in s[k]["files"]) + f" | {sum(s[k]['entries'].values()):,} |"  # noqa: E731
    return ["", f"## {SHARED}", "", SHARED_WHAT, "",
            "| Where and how we searched | Changes 1, 3, 4 and 7 | " + " | ".join(_cap(x["used_in"]) for x in _files(moe)[1]) + " | Different examples |", "|---|" + "---:|" * (len(s["both"]["files"]) + 1),
            row(f"{n:,} of the {s['of']:,} dataset entries, by id and by picture", "both"), row(f"The other {rest:,} entries, by id", "by_id"),
            row(f"The same {rest:,} entries, by picture (examples that are not in the row above)", "by_picture"), "",
            f"- First row: the examples are from {_ranked(s['both']['entries'])}. {_whole_units(s)} {f'All but {s['outside']:,} of the {s['repair']:,}' if s['outside'] else f'All {s['repair']:,}'} new "
            f"examples for labels asked too rarely come from these {n:,} entries.",
            *_rows_and_cases(s), f"- {_scope_of_search(s)}", f"- {_counted_when(s['late'])} {KNOWN_BEFORE}", "", _searched_entries(s)]


def _ranked(c: dict, tick: str = "`") -> str:
    from package import model_card as M
    return M._and([f"{tick}{e}{tick} ({k:,})" for e, k in sorted(c.items(), key=lambda z: (-z[1], z[0]))])


LOOKS_LIKE = " Some examples of `ddr_lesions` and `ead2020_artefacts` are counted only because one of their images looks much like one that we keep; they may show another patient."


def _whole_units(s: dict) -> str:
    """What the first row counts when one picture is shared, the scans whose shared picture shows next to nothing, and the entries with pairs that only the looser first search found."""
    return ("If one image of a patient, video or scan is the same picture as one that we keep for validation, all examples of this patient, video or scan are counted" +
            "".join(f"; the {n:,} of `{e}` are of one scan that has only a nearly empty slice in common with a scan that we keep" for e, n in sorted(s["empty"].items())) + "." + (LOOKS_LIKE if {"ddr_lesions", "ead2020_artefacts"} <= set(s["both"]["entries"]) else ""))


def _kvasir_line(s: dict) -> str:
    """The images of a challenge's test half that are in the training data through two other datasets."""
    k = s["kvasir"]
    return ("- Our images of `kvasir_v2` are the training half of a challenge of 2017 (Medico, a task of MediaEval 2017), and most of them are also in HyperKvasir. Our training data also hold images of the "
            f"test half of that challenge: the {k['images']:,} images of `kvasir_seg` are, apart from a few, the polyp images of both halves, so about {k['images'] // 2:,} of them are from the test half, and all "
            f"{k['images']:,} are in HyperKvasir as well, half of them in the fold that we train on. We trained on {k['used']:,} images of `kvasir_seg` and on one of HyperKvasir's two folds. We never downloaded the "
            "test half itself, so we cannot count its other images in HyperKvasir; there are probably many, also in the fold that we train on.")


def _rows_and_cases(s: dict) -> list[str]:
    """What the second and the third row of the table count, and the cases that it does not count."""
    from package import model_card as M
    a, sets = s["arcade"], s["copies"]
    return [f"- Second row: the examples are from {len(s['by_id']['entries']):,} entries of {_ranked(s['families'], '')}.",
            f"- Third row: a search by id cannot find the same image under another name, so we compared every training image of these entries with every image that we keep for validation, and counted an "
            f"example if the two images, laid over each other, differ by less than {s['levels']:,} of 255 grey levels on average (black borders and the green position picture of some endoscopes left out). "
            f"Other examples of the same patient or video are not counted here. {M._and([f'`{e}`' for e in sets])} hold many of the same endoscopy images, partly cut in another way; only between these "
            f"{NUMBERS.get(len(sets), len(sets))} did we also look for copies with another cut.{f' The examples are from {_ranked(s['by_picture']['entries'])}.' if s['by_picture']['entries'] else ''} HyperKvasir "
            "has no official validation part, only cross-validation folds: we train on one of its two folds and keep the other one for validation. Some copies may still be missing.",
            _kvasir_line(s),
            f"- ARCADE is not in the table: {a['stenosis_in_syntax']:,} of the {a['images']:,} images in the official training split of `arcade_stenosis` are also in the official validation split of "
            f"`arcade_syntax`, and {a['syntax_in_stenosis']:,} the other way round. We did not leave them out. We no longer hold the validation images, so we did not count our examples that show them."]


KNOWN_BEFORE = ("Some of the overlaps we had known before the first training. Two of them we had accepted: LIVECell's official training and validation images come from the same culture wells, and several "
                "dataset entries use the same Cholec80 videos, so that a training video of one can be a validation video of another. We had also known that all images of `kvasir_seg` are copies of "
                "HyperKvasir images, that the X-rays of ChestX-Det are from NIH ChestX-ray14, and that the two ARCADE entries share images.")


def _searched_entries(s: dict) -> str:
    return f"The {len(s['searched']):,} dataset entries that we searched by id and by picture: " + ", ".join(f"`{e}`" for e in s["searched"]) + "."


def shared_facts(moe: dict) -> dict:
    """What shared_line and shared_section say. "both": in the "searched" dataset entries, by id and by picture; "by_id" and "by_picture" (found only so): in the others. Each holds
    "files", the examples in the data of changes 1, 3, 4 and 7 (the same ones in both files) and of every later file, and "entries" {dataset entry: different examples}. "of": all
    dataset entries; "repair", "outside": the new examples for rarely asked labels, and those of them from entries that are not among the "searched"; "families": {dataset: different
    examples} of those found by id; "copies": the entries that were also searched for copies cut in another way; "levels": two images are the same picture if they differ by less on average;
    "empty": {dataset entry: examples of a scan that shares only a nearly empty slice with a kept one}; "kvasir": how many images `kvasir_seg` has and how many of them were trained on;
    "arcade": the images that its two entries share across their splits; "val_entries": of how many entries the search covered the validation part; "late": the numbers of the trainings that
    began when we had counted the shared examples of their data."""
    old, new = _files(moe)
    d, known = moe["later"]["data"], moe["later"]["round"]["shared"]
    searched = set(known["entries"])
    of = lambda x, name, key="shared": sum((Counter(x[key].get(k, {})) for k in (("old", "new") if name == "both" else (name,))), Counter())  # noqa: E731
    out = {}
    for name in KINDS:
        if of(old[0], name) != of(old[1], name) or of(old[1], name, "shared_first") or old[0]["shared"].get("new") or old[1]["shared"].get("new"):
            refuse("the shared patients", f"the trainings before X3 hold different ones ({name}): the texts have no words for it")
        out[name] = {"files": [sum(of(x, name).values()) for x in (old[0], *new)], "entries": sum((of(x, name, "shared_first") for x in old + new), Counter())}
    others = set(out["by_id"]["entries"]) | set(out["by_picture"]["entries"])
    if not searched or not set(out["both"]["entries"]) <= searched <= set(d["per_entry"]) or searched & others:
        refuse("the shared patients", "one of them is in a dataset entry that was not searched in that way, or a searched entry is not in the training data")
    if not set(known["copies"]) <= set(d["per_entry"]) - searched or not ARCADE | KVASIR <= set(d["per_entry"]):
        refuse("the shared patients", "the Kvasir sets or ARCADE are not in the training data as the texts say")
    if any(not 0 < n <= out["both"]["entries"][e] for e, n in known["empty"].items()) or not 0 < known["kvasir"]["used"] <= known["kvasir"]["images"] or known["kvasir"]["images"] % 100:
        refuse("the shared patients", f"the counts of the scans with an empty slice or of `kvasir_seg` do not fit: {known['empty']}, {known['kvasir']}")
    families: Counter = Counter()
    for e, n in out["by_id"]["entries"].items():
        families[next((name for p, name in FAMILIES.items() if e.startswith(p)), None) or refuse("the shared patients", f"the texts have no name for the dataset of {e}")] += n
    repair = Counter()
    for e, c in d["per_entry"].items():
        repair[e in searched] += sum(n for k, n in c.items() if k.endswith(" repair"))
    since = {x["file"]: FIRST_SEARCH if x["shared"].get("old") else SECOND_SEARCH for x in new if any(x["shared"].values())}
    late = [st["step"] - 1 for st in moe["later"]["stages"] if st["kind"] == "train" and st["training"].get("began", "") > since.get(st["training"]["data"][0], "~")]
    return out | {"searched": sorted(searched), "val_entries": known["val_entries"], "of": len(d["per_entry"]), "repair": sum(repair.values()), "outside": repair[False], "families": families,
                  "copies": known["copies"], "levels": known["levels"], "empty": known["empty"], "kvasir": known["kvasir"], "arcade": known["arcade"], "late": late}


def examples_word(moe: dict) -> str:
    """Before 'examples' in the card's first sentence on the data: every example of the trainings is counted once."""
    return "different "


def sizes_sentence(moe: dict) -> str:
    """The card's sentence after the number of different examples."""
    return f" Not every training used all of them: {data_sizes(moe)}."


def data_note(moe: dict) -> str:
    """TRAINING_DATA.md's paragraph on the trainings."""
    from package import model_card as M
    old, new = _files(moe)
    d = moe["later"]["data"]
    s = [f"These are all examples of all trainings, each counted once: {data_sizes(moe)} ({M.CARD_NAME}).",
         f"Change 7 used all examples of changes 1, 3 and 4 and {old[1]['new']:,} more."]
    for x in new:
        s.append(f"{_cap(x['used_in'])} used {x['again']:,} examples of earlier trainings and {x['new']:,} new ones, all from the same {d['entries']:,} dataset entries.")
    return " ".join(s) + " No distillation teacher was used."


def data_sections(moe: dict) -> list[str]:
    """TRAINING_DATA.md's sections on the repair, on the shared patients and on the number of examples per dataset entry and training."""
    from package import model_card as M
    old, new = _files(moe)
    d = moe["later"]["data"]
    o = moe["later"]["round"]["own_sets"]
    lines = ["", f"## {REPAIR}", ""] + repair_lines(moe, "the last section of this file") + [
        f"- Our own validation sets: after we had found the error, we added a set of {o['added_items']:,} questions about labels that had been asked too rarely and labels that are easily "
        f"confused with them. In the last round of our work we scored {o['models']:,} different models of both tracks on our own validation sets (counted on {o['counted_on']}). How this model was "
        f"chosen: {M.CARD_NAME}, '{M.HOW_CHOSEN}'.",] + shared_section(moe)
    names = {x["name"]: x["used_in"] for x in d["files"]}
    cols = []
    for x in d["files"]:
        cols.append((_cap(names[x["name"]]), x["name"]))
        if x["name"] not in OLD_DATA:
            cols += [("of these new, for labels asked too rarely", f"{x['name']} repair")]
            cols += [("of these new, from unused records", f"{x['name']} extra")] if _kinds(x, "new_parts")["extra"] else []
    cols.append(("Different examples", "different"))
    lines += ["", "## Examples per dataset entry and training", "",
              f"The changes are numbered as in {M.CARD_NAME}. An example that several trainings used counts once in the last column.", "",
              "| Dataset entry | " + " | ".join(c for c, _ in cols) + " |", "|---|" + "---:|" * len(cols)]
    total = Counter()
    for e, c in d["per_entry"].items():
        total.update({k: c.get(k, 0) for _, k in cols})
        lines.append(f"| `{e}` | " + " | ".join(f"{c.get(k, 0):,}" for _, k in cols) + " |")
    lines.append("| All | " + " | ".join(f"{total[k]:,}" for _, k in cols) + " |")
    return lines


def _vocabulary_sources(v: dict) -> str:
    return ("Always kept are the special tokens, the 256 byte tokens and every row that our training examples, prompts, label names and own validation sets need. "
            "The label names include those of public datasets that we had only considered. The other rows come from a fixed list: plain lower-case words among the base tokenizer's first 25,000 merges, then the rows that a small model ranked as most likely "
            "to be needed by a biomedical dataset that we do not have, the words of public lists (WordNet nouns on the body, diseases and other states, substances, animals, "
            "plants and actions; the DICOM and SNOMED terms in the Python package pydicom), common punctuation, and the words of the public MMBU paper. No text of the public "
            "dev set was used")


def vocabulary_line(moe: dict, trim: dict) -> str:
    """The card's bullet on the reduced vocabulary (only a trim with a fixed list). v['test']: the calculation behind the list, shares in percent."""
    v = moe["later"]["round"]["vocabulary"]
    t = v["test"]
    return (f"- {VOCABULARY}: {trim['kept']:,} of the base's {trim['source_rows']:,} rows were kept. {_vocabulary_sources(v)}. {v['plain_removed']:,} of the base's {v['plain']:,} tokens "
            f"of plain English characters (ASCII) were removed, about {round(100 * v['plain_removed'] / v['plain'])}%. Any text can still be read and written, but a word whose "
            f"token was removed is cut into smaller pieces. In a test that left out all texts of a dataset and of its relatives when the rows were ranked, with lists of about "
            f"{round(t['rows'], -3):,} rows, {t['items']:g}% of its items needed a removed row in the question, the answer or both ({t['questions']:g}% of the question texts, {t['answers']:g}% of the answer texts; "
            "means over groups of related datasets, the higher result of two calculations).")


def vocabulary_change(trim: dict, tokenizer_ids: int | None) -> str:
    """The last change of the card."""
    ids = f"the vocabulary was reduced from {trim['source_tokens']:,} to {tokenizer_ids:,} token ids and " if trim.get("source_tokens") and tokenizer_ids else ""
    return (f"{ids}the input embedding and the output projection were each reduced from {trim['source_rows']:,} to {trim['kept']:,} rows (how the rows were chosen: see "
            f"'{VOCABULARY}' under Parameters); the tokenizer was rebuilt, and no kept row was changed")


def vocabulary_note(moe: dict, trim: dict) -> str:
    """MMBU_EVAL.md's bullet on the reduced vocabulary."""
    v = moe["later"]["round"]["vocabulary"]
    n = trim["proofs"]["corpus"]
    return (f"- Vocabulary: reduced from {trim['source_rows']:,} to {trim['kept']:,} rows of the input embedding and of the output projection; the tokenizer (vocab, merges, added "
            "tokens), `config.json` and `generation_config.json` were rebuilt with contiguous ids in the base order, and the chat template is unchanged by this step. All special "
            f"tokens and the 256 byte-level tokens are kept, so any text still tokenizes. {_vocabulary_sources(v)}. Checked: {n['strings']:,} different strings (every text of "
            f"our training files, the prompts, and our own validation sets but three) and the {v['more_strings']:,} strings of those three sets give the same tokens as with the "
            "base tokenizer. Other text may be split into smaller tokens than the base tokenizer would use, down to byte-level tokens; `README.md` says how often.")


def course_words(r: dict) -> str:
    """How the new models came into the deciding comparison, one after the other, and which limits they missed."""
    from package import model_card as M
    c = r["course"]
    n, met = len(c), [i for i, x in enumerate(c) if not x["missed"]]
    limits = lambda names: f"the limit{'s' if names[1:] else ''} on {M._and([LIMITS[k] for k in names])}"  # noqa: E731
    if n == 1:
        return "This model was the only new one that went through these runs; one run of each new model had decided which one."
    out = [f"{_cap(NUMBERS.get(n, str(n)))} new models went through these runs, one after the other. One run of each new model had decided which one came first."]
    i = 0
    while i < n:
        if i == 1 and r["listed"]:
            out.append("We then wrote down which ones came next, and in which order, before any of these had a result in these runs.")
        if i == r["listed"] + 1:
            k = n - i
            out.append(f"{'One' if k == 1 else _cap(NUMBERS.get(k, str(k)))} more came later, chosen when the earlier results were known.")
        x, who = c[i], f"The {ORDER[i]}"
        if x["missed"]:
            also = [k for k in x["single"] if k in x["missed"]]
            out.append(f"{who} missed {limits(x['missed'])}" + ("" if not also else ", as it had in its single run before" if also == x["missed"] else f"; in its single run before, it had missed {limits(also)}") + ".")
            i += 1
            continue
        j = i + 1
        while j < n and not c[j]["missed"] and j != 1 and j != r["listed"] + 1:                                   # those next to each other in one sentence
            j += 1
        names = [f"the {ORDER[k]}" for k in range(i, j)]
        mine = next((k for k in range(i, j) if c[k]["this"]), None)
        out.append(f"{who} is this model; it met all limits." if j == i + 1 and mine == i else
                   f"{_cap(M._and(names))} met all limits{'' if mine is None else f'; the {ORDER[mine]} is this model'}.")
        out += [f"In its single run before, the {ORDER[k]} had missed {limits(c[k]['single'])}." for k in range(i, j) if c[k]["single"]]
        i = j
    if met[1:]:
        out.append("The rule above, applied to the means of these runs, chose this model.")
    return " ".join(out)


def runs_line(r: dict | None) -> str:
    """The card's bullet on the comparison that decided on our own validation sets: the means of several runs."""
    from package import model_card as M
    head = "- The deciding comparison: "
    if r is None:
        return head + M.fill("in how many runs of our own validation sets this model and our previous one were compared (--moe-gate-record, after these runs)")
    again = "" if not r["again"] else (f"; {r['again']:,} {'run that broke' if r['again'] == 1 else 'runs that broke'} off "
                                       f"{'was' if r['again'] == 1 else 'were'} made again as a whole")
    which = " " + course_words(r)
    if r["withdrawn"]:
        which += (f" {r['withdrawn']:,} more new {'model was' if r['withdrawn'] == 1 else 'models were'} begun in the same way and withdrawn for a reason outside "
                  f"{'its' if r['withdrawn'] == 1 else 'their'} results.")
    return (f"{head}the same model does not answer every question the same way twice (`MMBU_EVAL.md`, known issues), so the mean of several runs decided and not a single run. The package of "
            f"this model and the package of our previous model were each run {TIMES.get(r['each'], str(r['each']) + ' times')} on {NUMBERS.get(r['sets'], r['sets'])} of our own validation sets and "
            f"{TIMES.get(r['counting'], str(r['counting']) + ' times')} on the set of counting questions, with a new start of the engine for every run ({r['replies']:,} replies of this model in "
            "all). The limits apply to the means over these runs; the limits for replies that cannot be read or are cut off had to be met in every single run as well. We decided this "
            "on 25 December 2026, before the first of these runs: in the single runs until then, the best new model had kept the limit on counting questions by only one question, and two runs "
            "of one model can differ by more than that. The number of runs was fixed in advance, and none was left out" + again + "." + which)


def choice_lines(moe: dict) -> list[str]:
    """The card's section on the choice of the number of experts, the layers and the model itself."""
    from package import model_card as M
    r, look, doc = moe["later"]["round"]["own_sets"], moe.get("look"), moe["later"]
    lines = M.moe_choice(dict(moe["earlier"], look=None))[:3]                      # heading and the bullet on the experts per token
    for s in doc["stages"]:
        if s["kind"] == "fewer":
            lines.append(f"- The later change to {s['k']} experts per token (step {s['step']}) was decided on our own validation sets in the same way as the candidates below.")
        if s["kind"] == "cut":
            lines.append(f"- Number of text layers: {len(s['gone'])} of {s['of']} were left out (step {s['step']}), for fewer active parameters. The models with fewer and with all "
                         "layers were compared like all other candidates, on our own validation sets.")
    lines.append(f"- Our own validation sets: in the last round of our work (from 24 December 2026) we scored {r['models']:,} different models of both tracks on them, those that we only "
                 f"compared with included (counted on {r['counted_on']}; a model counts once, also if it was run again, with a smaller vocabulary, or on further held-out questions for diagnosis). "
                 f"These sets had the same gap as the training data ('{REPAIR}' below). After we had found it, and before any model trained on the repaired data was scored, we added a set of "
                 f"{r['added_items']:,} questions on {r['added_datasets']:,} dataset entries ({r['added_groups']:,} patients or other groups that were not trained on) about labels that had been "
                 "asked too rarely and labels that are easily confused with them.")
    lines.append("- The choice: among the new models that kept our limits on these sets, the one with the highest weighted mean accuracy, times the size factor of Track 3, was chosen. A lead of "
                 "less than 0.3% counted as a tie, and so did a lead of less than 1.5 points that did not show in the mean over the datasets that we had never trained on; in a tie, the smaller "
                 "change from our previous model was taken. We had written down the limits before any model trained on the repaired data was scored, and they did not change. The rule for choosing "
                 "between models that meet the limits, the list of further models that we allowed ourselves to try, and the number of runs behind each number (see the deciding comparison) were "
                 "changed during this work, after results of some of the models were known. We fixed the weights of the mean on 25 December 2026, when we knew the scores of the first model trained "
                 "on the repaired data and of models made without it, but of no other model made with it.")
    lines.append(runs_line(moe.get("runs")))
    if look:
        d = look["dev_models"]
        waived = "".join(f"; for one earlier candidate we waived one of these limits (no cut-off reply; it had {x['cut_off']:,} of {x['replies']:,}) after seeing that result and "
                         "before its dev score" for x in look["waived"])
        lines.append(f"- Candidates and the public dev set: over the whole project we scored {d['scored']:,} Track 3 models on the public MMBU dev set (checkpoints and averages, this "
                     f"model included, and {d['copies']:,} {'copy' if d['copies'] == 1 else 'copies'} of a checkpoint with a reduced vocabulary), {d['two_versions']:,} of them on two "
                     "versions of it and some of them before any test on our own validation sets. We used the aggregate scores to choose between them and to help decide which "
                     f"datasets to add; for the datasets added for change {M.LAST_TRAINING} we also looked at how many dev items there are per modality and medical domain. In the last "
                     f"rounds of our work each candidate was first tested on our own validation sets, and one that met our own limits there was then "
                     f"scored once on the dev set{waived}. Aggregate dev scores decided whether a candidate replaced the one before it: this model was the {M.ORDINALS[look['number']]} "
                     "candidate scored in this way, and it replaced the one before. No dev-set item was used for training.")
    else:
        lines.append("- Candidates and the public dev set: " + M.fill("how many candidates were scored on the public dev set and that this one passed (--moe-look-record, after the "
                                                                     "gate's decision)"))
    return lines + [""]


# -------------------------------------------------------------------------------------------------------------- command line
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("earlier", help="changes 1 to 8, checked on X3's export")
    for k in ("export", "base-dir", "keep", "select-report", "heal-start", "start-verify", "k-chosen", "calib-log", "out"):
        a.add_argument(f"--{k}", type=Path, required=True)
    a.add_argument("--base", required=True)
    b = sub.add_parser("read", help="everything after change 8, for one candidate and its vocabulary trim")
    for k in ("export", "trim", "earlier", "union", "base-dir", "round-facts", "shared", "corrections", "out"):
        b.add_argument(f"--{k}", type=Path, required=True)
    b.add_argument("--layers-out", type=Path, help="layers/out: the records of the layer screening (only for a model with fewer layers or experts)")
    p = ap.parse_args(argv)
    if p.cmd == "earlier":
        doc = make_earlier(p.export, p.base_dir, p.base, json.loads(p.keep.read_text()), json.loads(p.select_report.read_text()), p.heal_start, p.start_verify,
                           p.k_chosen, p.calib_log)
    else:
        doc = read(p.export, p.trim, p.earlier, p.union, p.base_dir, layers_out=p.layers_out, round_facts=json.loads(p.round_facts.read_text()),
                   shared={k: set(v) for k, v in json.loads(p.shared.read_text()).items()}, corrections=p.corrections)
    tmp = p.out.with_name(p.out.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1) + "\n")
    tmp.replace(p.out)
    print(json.dumps({"written": str(p.out), **({"steps": doc["steps"], "stages": [(s["kind"], s["step"], s["check"]) for s in doc["stages"]], "geometry": doc["geometry"]}
                                               if p.cmd == "read" else {})}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
