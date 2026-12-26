"""A dense model that was trained further from an earlier model of ours (Track 2 since 2026-12-24: f9 and what may replace it;
docs/overhaul_addendum_lift24_2026-12-24.md).

trace() reads how the weights were made from the folder that a package is built from and from the records of the runs, never from an option:
- a first training from the base model (its args.json and logging.jsonl: package.fewer_experts.trained_once);
- a further training and the plain average of its snapshots (run97.sh and avg97.py: average_report.json in the folder of the average);
- a weighted average of two such models, or of one and the base model, for example 85% of the way from a model to the one trained from it
  (mixg.py: MIX.txt).
checks() compares the weights tensor by tensor with the base model and with the model or models they come from. The other functions word
README.md, TRAINING_DATA.md and MMBU_EVAL.md. The numbers on the training data come from the facts file of the packaging (facts.py), which
must be about exactly the data files of these trainings. What the records do not support stops the build.

model_card and submission call this module only when they are given a `further` context, so the texts of every other model stay as they are."""
from __future__ import annotations

import datetime
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

from package import fewer_experts as E

REPORT, MIX = "average_report.json", "MIX.txt"
SNAPSHOT = re.compile(r"checkpoint-(\d+)")
BEGAN = re.compile(r"v\d+-(\d{8}-\d{6})")                                  # the folder of one try of a training, with the time when it began
MIXED = re.compile(r"\S+ = (?P<b>/\S+) \+ (?P<lam>\d(?:\.\d+)?) \* \((?P<a>/\S+) - (?P<b2>/\S+)\)")
RECIPE = ("model", "dataset", "learning_rate", "vit_lr", "aligner_lr", "lr_scheduler_type", "lr_scheduler_kwargs", "warmup_ratio", "max_steps", "seed",
          "data_seed", "global_world_size", "freeze_parameters_ratio", "trainable_parameters_regex", "freeze_vit", "freeze_aligner")
ORDINALS = ("First", "Second", "Third", "Fourth", "Fifth", "Sixth")
NUMBERS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}
TIMES = {1: "once", 2: "twice", **{n: f"{NUMBERS[n]} times" for n in range(3, 10)}}
PROJECTOR, VISION = re.compile(r"\.visual\.(?:deepstack_)?merger"), re.compile(r"\.visual\.")
TRIAL = ("TRIAL, not a released model: the weights in this folder are those of our earlier model, and the records of the last training are "
         "made up. Do not publish this folder.")


def refuse(what, why: str):
    raise SystemExit(f"--further-facts: {what}: {why}")


class Records:
    """The small files that the runs wrote. `copies` (made when the candidate was chosen, each at its own full path below that folder) stands in
    for a file that is gone; where both exist they must be equal. sha256 of everything read: self.sha."""

    def __init__(self, copies: Path | None = None):
        self.copies, self.sha = Path(copies) if copies else None, {}

    def _copy(self, p: Path) -> Path | None:
        return self.copies / Path(p).relative_to("/") if self.copies else None

    def has(self, p: Path) -> bool:
        c = self._copy(p)
        return Path(p).is_file() or (c is not None and c.is_file())

    def raw(self, p: Path) -> bytes:
        c = self._copy(p)
        here = Path(p).read_bytes() if Path(p).is_file() else None
        copy = c.read_bytes() if c is not None and c.is_file() else None
        if here is None and copy is None:
            refuse(p, "this record is needed to describe the model, and it does not exist")
        if None not in (here, copy) and here != copy:
            refuse(p, f"it is not the file that was there when the candidate was chosen ({c})")
        got = copy if here is None else here
        self.sha[str(p)] = hashlib.sha256(got).hexdigest()
        return got

    def json(self, p: Path) -> dict:
        try:
            doc = json.loads(self.raw(p))
        except ValueError as e:
            refuse(p, f"no JSON: {e}")
        return doc if isinstance(doc, dict) else refuse(p, "no JSON object")

    def glob(self, d: Path, pattern: str) -> list[Path]:
        c = self._copy(d)
        return sorted(set(Path(d).glob(pattern)) | ({Path(d) / x.relative_to(c) for x in c.glob(pattern)} if c is not None else set()))


# -------------------------------------------------------------------------------------------------- how the weights were made
def _scope(args: dict, where: Path) -> str:
    """The name of what a run trained (model_card.TRAINABLE_SCOPES), by its arguments."""
    from package import model_card as M
    names = [n for n, s in M.TRAINABLE_SCOPES.items() if s["pattern"].pattern == args.get("trainable_parameters_regex")]
    if args.get("freeze_parameters_ratio") != 1 or len(names) != 1:
        refuse(where, f"it does not train exactly one known set of weights: {args.get('trainable_parameters_regex')!r}")
    vision = "vision" in names[0]
    if bool(args.get("freeze_vit")) is vision or bool(args.get("freeze_aligner")) is vision:
        refuse(where, "its switches for the vision encoder and the projector do not fit the weights it trains")
    return names[0]


def _first(export: Path, base: str) -> dict:
    own = sorted(export.parent.glob("v*/args.json"))
    if len(own) != 1:
        refuse(export, f"no {REPORT}, no {MIX} and {len(own)} args.json beside it: nothing says how these weights were made")
    args = E.load(own[0])
    if args.get("model") != base:
        refuse(own[0], f"this training began with {args.get('model')}, not with {base}")
    scope = _scope(args, own[0])
    t = E.trained_once(export.parent, base, args.get("dataset") or [], {"trainable_parameters_regex": args["trainable_parameters_regex"],
                                                                      "freeze_parameters_ratio": 1})
    return {"kind": "first", "export": str(export), "start": base, "scope": scope, "data": _one(args["dataset"], own[0]), "data_sha256": None, "began": _began(own), **t}


def _one(data, where) -> str:
    if not isinstance(data, list) or len(data) != 1:
        refuse(where, f"not one data file: {data}")
    return str(data[0])


def _began(files: list[Path]) -> str:
    """When a training began: the earliest time in the names of the folders that hold its args.json (one per try)."""
    at = [BEGAN.fullmatch(p.parent.name) for p in files]
    if not all(at):
        refuse(files[0].parent, "the names of the training's folders do not say when it began (v<number>-<day>-<time>)")
    return min(m[1] for m in at)


def _number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _again(export: Path, rec: Records) -> dict:
    """A further training and the average of its snapshots. Refused unless: the snapshots are every save of one run from the first of them to its
    last step; one recipe, without a teacher; the logged learning rate on its curve; all planned steps done."""
    rep = rec.json(export / REPORT)
    snaps = [Path(s) for s in rep.get("snapshots") or []]
    at = [int(m[1]) if (m := SNAPSHOT.fullmatch(s.name)) else 0 for s in snaps]
    if len(at) < 2 or at[0] < 1 or at != sorted(set(at)) or len({s.parent for s in snaps}) != 1 or not isinstance(rep.get("start"), str):
        refuse(export / REPORT, f"not an average of 2 or more snapshots of one run: {[str(s) for s in snaps]}")
    run, bad = snaps[0].parent.parent, []
    files = rec.glob(run, "ckpt/v*/args.json")
    args = [rec.json(p) for p in files]
    for a in args:
        if isinstance(a.get("lr_scheduler_kwargs"), str):
            a["lr_scheduler_kwargs"] = json.loads(a["lr_scheduler_kwargs"])
    if not args or any({k: x.get(k) for k in RECIPE} != {k: args[0].get(k) for k in RECIPE} for x in args):
        refuse(run, f"{len(args)} args.json under ckpt/v*, or they differ in the recipe")
    a, states = args[0], [rec.json(s / "trainer_state.json") for s in snaps]
    scope = _scope(a, files[0])
    for s, n, st in zip(snaps, at, states):
        if st.get("global_step") != n:
            bad.append(f"{s} holds step {st.get('global_step')}")
    last, every = states[-1], states[-1].get("save_steps")
    if not isinstance(every, int) or every < 1 or at[0] % every or at != list(range(at[0], at[-1] + 1, every)):
        bad.append(f"the snapshots {at} are not every save from the first of them on (one every {every} steps)")
    if not last.get("max_steps") == a.get("max_steps") == at[-1]:
        bad.append(f"{a.get('max_steps')} steps were planned, the last snapshot is at step {at[-1]}")
    teacher = sorted({k for x in args for k, v in x.items() if v and ("teacher" in k or k == "rlhf_type")})
    if teacher:
        bad.append(f"args.json names a distillation teacher or another loss: {teacher}")
    if Path(str(a.get("model"))).resolve() != Path(rep["start"]).resolve():
        bad.append(f"the run began with {a.get('model')}, the average names {rep['start']}")
    kw, warm = a.get("lr_scheduler_kwargs"), 0
    if a.get("lr_scheduler_type") != "warmup_stable_decay" or not isinstance(kw, dict) or set(kw) != {"num_stable_steps", "num_decay_steps", "min_lr_ratio"} \
            or kw["num_stable_steps"] or not all(_number(a.get(k)) for k in ("learning_rate", "warmup_ratio", "seed", "data_seed", "global_world_size")):
        bad.append("no learning rate with a warm-up and a decay to a constant value, with seeds and GPU count, in args.json")
    else:                                                      # the trainer logs the rate of its first group of weights, the vision encoder's
        warm, top = math.ceil(at[-1] * a["warmup_ratio"]), a.get("vit_lr") or a["learning_rate"]
        logged = [h for h in last.get("log_history") or [] if "learning_rate" in h]
        if not logged or any(abs(h["learning_rate"] - E.rate(h["step"], top, warm, kw)) > 1e-6 * top for h in logged):
            bad.append("the logged learning rate is not on its curve")
    back = [int(m[1]) if (m := SNAPSHOT.fullmatch(Path(x["resume_from_checkpoint"]).name)) else -1 for x in args if x.get("resume_from_checkpoint")]
    if -1 in back:
        bad.append("it was resumed from something else than a checkpoint of the run")
    if not _number(last.get("epoch")):
        bad.append("trainer_state.json counts no epochs")
    if bad:
        refuse(export / REPORT, "; ".join(bad))
    pins = dict(re.findall(r"^(\w+)=(\S+)$", rec.raw(run / "env.first").decode(), re.M)) if rec.has(run / "env.first") else {}
    data = _one(a["dataset"], files[0])
    if pins and pins.get("DATA") != data:
        refuse(run / "env.first", f"its data file {pins.get('DATA')} is not {data}")
    return {"kind": "again", "export": str(export), "start": str(Path(rep["start"]).resolve()), "scope": scope, "data": data, "data_sha256": pins.get("DATA_SHA"),
            "steps": at[-1], "epochs": round(last["epoch"], 1), "gpus": a["global_world_size"], "learning_rate": a["learning_rate"], "vit_lr": a.get("vit_lr"),
            "aligner_lr": a.get("aligner_lr"), "low_ratio": kw["min_lr_ratio"], "low_from": warm + kw["num_decay_steps"], "warmup_ratio": a["warmup_ratio"],
            "seed": a["seed"], "data_seed": a["data_seed"], "every": every, "at": at, "n": len(at), "resumed_from": sorted(set(back)), "run": str(run),
            "snapshots": [str(s) for s in snaps], "tensors": rep.get("tensors"), "began": _began(files), "trial": bool(rep.get("trial"))}


def _mixed(export: Path, rec: Records) -> dict:
    m = MIXED.match(rec.raw(export / MIX).decode())
    if not m or m["b"] != m["b2"] or not float(m["lam"]) or m["a"] == m["b"]:
        refuse(export / MIX, "not one line 'NAME = B + LAM * (A - B)' of two models")
    return {"kind": "mix", "export": str(export), "a": str(Path(m["a"]).resolve()), "b": str(Path(m["b"]).resolve()), "lam": float(m["lam"])}


def trace(export: Path, base: str, base_dir: Path, rec: Records) -> list[dict]:
    """How the weights in `export` were made: one record per training or weighted average, in the order of in_time; the last one made `export`
    itself. The base model has no record: it is named by its folder, base_dir."""
    out: list[dict] = []

    def visit(p: Path) -> None:
        p = Path(p).resolve()
        if p == Path(base_dir).resolve() or any(n["export"] == str(p) for n in out):
            return
        has = [k for k in (REPORT, MIX) if rec.has(p / k)]
        if len(has) == 2:
            refuse(p, f"it holds both {REPORT} and {MIX}")
        n = _first(p, base) if not has else _again(p, rec) if has == [REPORT] else _mixed(p, rec)
        for k in ("start", "b", "a"):
            if k in n and n["kind"] != "first":
                visit(Path(n[k]))
        out.append(n)
    visit(export)
    return in_time(out)


def made_from(n: dict) -> list[str]:
    """The folders of the models that a step was made from."""
    return [n["b"], n["a"]] if n["kind"] == "mix" else [n["start"]]


def in_time(nodes: list[dict]) -> list[dict]:
    """The trainings in the order in which they began, and every average or blend of models directly after the last model that it needs."""
    out, left = [], list(nodes)
    while left:
        waiting = {n["export"] for n in left}
        ready = [n for n in left if not waiting & set(made_from(n))]
        n = min(ready, key=lambda n: (n["kind"] != "mix", n.get("began", ""), n["export"]))
        out.append(n)
        left.remove(n)
    return out


def trainings(nodes: list[dict]) -> list[dict]:
    return [n for n in nodes if n["kind"] != "mix"]


def widest(nodes: list[dict]) -> str:
    """The set of weights that covers what every training of these trained (--trainable must name it)."""
    names = {n["scope"] for n in trainings(nodes)}
    return "mlp_gate_up_vision" if "mlp_gate_up_vision" in names else names.pop()


def context(export: Path, base: str, base_dir: Path, trainable: str, meta: list[Path], given: dict) -> dict:
    """What the texts say, before anything is written. given: {"facts": facts.py's document, "records": folder of copies or None, "choice":
    choice.py's document or None, "look": look.py's or None, "dev_examples": the record of the run for the three examples of MMBU_EVAL.md or
    None}. meta: the .meta.jsonl files given for the data list, which must be those of the trainings, in order."""
    rec = Records(given.get("records"))
    nodes, facts = trace(export, base, base_dir, rec), given["facts"]
    if len(nodes) < 2:
        refuse(export, "a first training alone: its package needs no facts file")
    runs = trainings(nodes)
    if trainable != widest(nodes):
        refuse(export, f"its trainings trained {widest(nodes)!r}, --trainable says {trainable!r}")
    said = [t["data"] for t in facts["trainings"]]
    if said != [n["data"] for n in runs] or facts["export"] != str(Path(export).resolve()):
        refuse("facts", f"they are about {facts['export']} and the data files {said}, not about {export} and {[n['data'] for n in runs]}")
    for n, t in zip(runs, facts["trainings"]):
        if n["data_sha256"] not in (None, t["sha256"]):
            refuse(n["data"], f"the run used the file with sha256 {n['data_sha256']}, the facts are about {t['sha256']}")
    files = list(dict.fromkeys(Path(n["data"]).with_suffix(".meta.jsonl").resolve() for n in runs))
    if [Path(p).resolve() for p in meta or []] != files:
        refuse("--training-meta", f"give the data files of the trainings, in order: {[str(f) for f in files]}")
    trial = any(n.get("trial") for n in nodes)
    if trial is not bool(facts.get("trial")) or given.get("choice") and trial is not bool(given["choice"].get("trial")):
        refuse("facts", "the records and the facts do not agree on whether this is a trial")
    return {"nodes": nodes, "facts": facts, "look": given.get("look"), "choice": given.get("choice"), "dev_step": dev_step(given.get("dev_examples")), "trial": trial, "records": rec.sha,
            "former_tests": former_tests(facts), "base_dir": str(Path(base_dir).resolve())}


def reader_fixes(ctx: dict, doc: dict) -> dict:
    """The context with the split phrases that model_card.reader_fixes corrects in the table of TRAINING_DATA.md: the lists of the new entries (new_entries) name the split as well."""
    entries = []
    for e in ctx["facts"]["new_entries"]:
        fix = (doc["entries"].get(e["id"]) or {}).get("split")
        if fix and e["split"] not in (fix["old"], fix["new"]):
            raise SystemExit(f"--reader-fixes: {e['id']}: the split of this new entry in the facts is not the text that the file corrects: {e['split'][:120]!r}")
        entries.append({**e, "split": fix["new"]} if fix else e)
    return {**ctx, "facts": {**ctx["facts"], "new_entries": entries}}


# ------------------------------------------------------------------------------------------------------ tensor by tensor
def group(name: str) -> str:
    return "projector" if PROJECTOR.search(name) else "vision" if VISION.search(name) else "text"


def against(repo: Path, parent: Path, scope: str) -> dict:
    """The package against a model that it comes from: the tensors that differ, all of them in `scope`, counted per group."""
    from package import model_card as M
    from package.identity_check import compare_tensors
    cmp, pattern = compare_tensors(Path(parent), Path(repo)), M.TRAINABLE_SCOPES[scope]["pattern"]
    names = [d["name"] for d in cmp["different"]]
    bad = [n for n in names if not pattern.match(n)]
    problems = [f"{len(bad)} tensors differ from {parent} that no training trained, e.g. {bad[:3]}"] if bad else []
    if [n for n in cmp["only_export"] if not n.startswith("mtp.")] or cmp["only_repo"] or any(d["export"] != d["repo"] for d in cmp["different"]):
        problems.append(f"{repo} and {parent} do not hold the same tensors with the same types and shapes")
    return {"parent": str(parent), "changed": len(names), "identical": cmp["identical"], "groups": dict(sorted(Counter(map(group, names)).items())),
            "problems": problems}


def checks(repo: Path, trained: dict, ctx: dict) -> dict:
    """{"base": trained_scope's result with the counts per group, "parents": [against ...]}. The build stops on any problem, and unless this is a
    trial also when the last training changed fewer than all projections or fewer than half of the vision tensors."""
    from package import model_card as M
    from package.submission import iter_tensors_of
    last, runs, bad = ctx["nodes"][-1], trainings(ctx["nodes"]), []
    pattern = M.TRAINABLE_SCOPES[trained["trainable"]]["pattern"]
    size = {g: [0, 0] for g in ("text", "vision", "projector")}
    for n, _, shape, *_ in iter_tensors_of(repo):
        if pattern.match(n):
            size[group(n)][0] += 1
            size[group(n)][1] += math.prod(shape)
    parents = [against(repo, Path(p), widest(ctx["nodes"])) for p in ([last["start"]] if last["kind"] == "again" else [last["b"], last["a"]])]
    for p in parents:
        bad += p["problems"]
        need = {"text": size["text"][0], **({"vision": size["vision"][0] / 2, "projector": 1} if runs[-1]["scope"] == "mlp_gate_up_vision" else {})}
        low = {g: p["groups"].get(g, 0) for g, n in need.items() if p["groups"].get(g, 0) < n}
        if low and not ctx["trial"]:
            bad.append(f"too few tensors differ from {p['parent']} for a real training: {low} (expected at least {need})")
    if last["kind"] == "again" and not ctx["trial"]:
        t = last["tensors"] or {}
        said = sum(n for k, n in t.items() if k.startswith("trained "))
        if parents[0]["changed"] > said or said + sum(n for k, n in t.items() if k.startswith("frozen ")) != trained["tensors"]:
            bad.append(f"{REPORT} counts {said} trained tensors, the package differs from its start in {parents[0]['changed']}")
    if bad:
        raise SystemExit("further training: " + "; ".join(bad))
    return {"scope": {g: {"tensors": a, "params": b} for g, (a, b) in size.items() if a}, "parents": parents}


# ------------------------------------------------------------------------------------------------------ README.md: the model
def _steps(ctx: dict) -> dict[str, int]:
    """folder of a model -> the number of the change in README.md's list that made it; the base model: 0."""
    at, n = {ctx["base_dir"]: 0}, 0
    for x in ctx["nodes"]:
        n += 2 if x["kind"] == "again" else 1
        at[x["export"]] = n
    return at


def _last_step(ctx: dict) -> int:
    return _steps(ctx)[ctx["nodes"][-1]["export"]]


def _seeds(r: dict) -> str:
    return f"seed {r['seed']}" + ("" if r["data_seed"] == r["seed"] else f", data-order seed {r['data_seed']}")


def _ordinal(ctx: dict, n: dict) -> str:
    return ORDINALS[[x["export"] for x in trainings(ctx["nodes"])].index(n["export"])]


def _facts(ctx: dict, n: dict) -> dict:
    return ctx["facts"]["trainings"][[x["export"] for x in trainings(ctx["nodes"])].index(n["export"])]


def changes(ctx: dict, trained: dict) -> list[str]:
    """README.md's numbered list of changes."""
    from package import model_card as M
    nodes, at, scope, items, seen = ctx["nodes"], _steps(ctx), ctx["checks"]["scope"], [], False
    model = lambda folder: f"the model of step {at[folder]}" if at[folder] else "the base model"  # noqa: E731
    mlp = M.TRAINABLE_SCOPES["mlp_gate_up"]
    eyes = {k: sum(scope.get(g, {}).get(k, 0) for g in ("vision", "projector")) for k in ("tensors", "params")}
    for i, n in enumerate(nodes):
        final = i == len(nodes) - 1
        if n["kind"] == "first":
            again = "" if i == 0 else ", from the base model again and separate from the steps before"
            what = f"only {mlp['what']} (the {mlp['weights']} {M.scope_layers(trained)}, {scope['text']['params']:,} parameters)"
            if n["scope"] == "mlp_gate_up_vision":
                what = what.replace("only ", "") + f", the vision encoder and the projector ({eyes['params']:,} parameters)"
            items.append(f"{_ordinal(ctx, n)} training: supervised fine-tuning of {what} on {_facts(ctx, n)['rows']:,} examples{again}. {M.run_words(n)}")
        elif n["kind"] == "again":
            more = n["scope"] == "mlp_gate_up_vision"
            what = ("The same projections were trained" if not more else
                    "The same projections, the vision encoder and the projector were trained" if seen else
                    "The same projections were trained and, for the first time, also the vision encoder and the projector, which passes its output to the "
                    f"language model ({eyes['params']:,} parameters)")
            own = f" ({E_rate(n['vit_lr'])} for the vision encoder)" if more and n["vit_lr"] and n["vit_lr"] != n["learning_rate"] else ""
            low = "half of that" if n["low_ratio"] == 0.5 else f"{100 * n['low_ratio']:g}% of that"
            resumed = "".join(f"; after an interruption it was resumed from its checkpoint at step {x:,}" for x in n["resumed_from"])
            items.append(f"{_ordinal(ctx, n)} training: the model of step {at[n['start']]} was trained further on {_facts(ctx, n)['rows']:,} examples, supervised as "
                         f"before and without a distillation teacher. {what}. {n['steps']:,} steps (about {n['epochs']:g} {'epoch' if n['epochs'] == 1 else 'epochs'}) "
                         f"on {M._n(n['gpus'], 'GPU')}; the learning rate rose to {E_rate(n['learning_rate'])}{own} in a {100 * n['warmup_ratio']:g}% warm-up, fell along a "
                         f"half cosine to {low} at step {n['low_from']:,} and then stayed there ({_seeds(n)}){resumed}. Snapshots of the weights were kept every "
                         f"{n['every']:,} steps from step {n['at'][0]:,} on, {n['n']:,} in all")
            head = "The released weights are" if final else "The weights of this step are"
            alone = " and none was scored on its own" if ctx["facts"]["own"]["snapshots_scored"] == 0 else ""
            items.append(f"{head} the plain average of these {n['n']:,} snapshots (weight 1/{n['n']} each), without the model of step {at[n['start']]}; no snapshot was "
                         f"left out{alone}")
            seen = seen or more
        else:
            head, a, b, lam = "The released weights are" if final else "The weights of this step are", model(n["a"]), model(n["b"]), n["lam"]
            grown = at[n["b"]] == 0 or n["b"] in _behind(nodes, n["a"])
            even = _even(nodes, n)
            if grown and lam < 1:
                items.append(f"{head} {100 * lam:g}% of the way from {b} to {a}: each weight is that of {b} plus {lam:g} times the change between the two")
            elif len(even) == 2:
                items.append(f"{head} the plain average of {model(even[0])} and {model(even[1])} (weight 1/2 each){_apart(nodes, even)}")
            elif len(even) > 2 and _parts(nodes, n["a"]) == {n["a"]: 1}:       # the average of all but one of them comes first, then one part of the way to the last one
                part = {3: "one third", 4: "one quarter"}.get(len(even), f"1/{len(even)}")
                items.append(f"{head} the plain average of the models of steps {M._and([str(at[x]) for x in even])} (weight 1/{len(even)} each), calculated in two steps: first the "
                             f"average of step {at[n['b']]}, then {part} of the way from it to {a}{_apart(nodes, even)}")
            elif lam < 1:
                items.append(f"{head} a weighted average of {a} (weight {lam:g}) and {b} (weight {round(1 - lam, 6):g})")
            else:
                items.append(f"{head} those of {b} plus {lam:g} times the change from it to {a}")
    return items


def _behind(nodes: list[dict], folder: str) -> set[str]:
    """The folders of all models that the model in `folder` was trained or averaged from, directly or over other steps."""
    n, out = next((n for n in nodes if n["export"] == folder), None), set()
    for x in made_from(n) if n else []:
        out |= {x} | _behind(nodes, x)
    return out


def _parts(nodes: list[dict], folder: str) -> Counter:
    """{folder of a trained model: its weight in the model in `folder`}, with every average and blend on the way worked out."""
    n, out = next((n for n in nodes if n["export"] == folder), None), Counter()
    if n is None or n["kind"] != "mix":
        return Counter({folder: 1.0})
    for x, w in ((n["b"], 1 - n["lam"]), (n["a"], n["lam"])):
        for k, v in _parts(nodes, x).items():
            out[k] += w * v
    return out


def _even(nodes: list[dict], mix: dict) -> list[str]:
    """The trained models of which this mix is the plain average, in the order of the steps; empty if their weights differ."""
    w = _parts(nodes, mix["export"])
    found = [n["export"] for n in nodes if n["export"] in w]
    return found if len(found) == len(w) and all(abs(v - 1 / len(w)) < 1e-12 for v in w.values()) else []


def _apart(nodes: list[dict], models: list[str]) -> str:
    """The clause that says that none of these models was trained from another one of them; empty if one was."""
    if any(a in _behind(nodes, b) for a in models for b in models):
        return ""
    return "; these two models were trained separately, neither from the other" if len(models) == 2 else \
        f"; these {({3: 'three', 4: 'four'}).get(len(models), len(models))} models were trained separately, none from another one"


def E_rate(x: float) -> str:
    from package import model_card as M
    return M._rate(x)


def check_sentence(trained: dict) -> str:
    n, k = trained["scope_tensors"], trained["changed"]
    found = f"all {n:,} tensors that were trained differ from it" if k == n else \
        f"{k:,} of the {n:,} tensors that were trained differ from it (the other {n - k:,} still hold the base's values in the stored 16-bit format)"
    return f"checked tensor by tensor against the base checkpoint: {found}, and the {trained['tensors'] - n:,} tensors that were not trained are byte-identical to it"


def trial_line(ctx: dict) -> list[str]:
    return [f"**{TRIAL}**", ""] if ctx["trial"] else []


def card_head(*, base: str, track: int, team_name: str, params_line: str, mtp: bool, trim_text: str | None, trained: dict, further: dict) -> list[str]:
    """The card from its title to its section on the choice of the model."""
    from package import model_card as M
    items = changes(further, trained)
    last = ([] if mtp else ["the multi-token-prediction head of the base checkpoint is not included"]) + ([trim_text] if trim_text else [])
    items += ["; ".join(last)] if last else []
    return [f"# MMBU Challenge Track {track} model (team {team_name})", "", *trial_line(further),
            f"A vision-language model for biomedical image understanding, fine-tuned from [{base}](https://huggingface.co/{base}) for the MMBU Challenge, "
            f"Track {track}.", "", "## Base model", "",
            f"- Base: `{base}` (Apache-2.0), same architecture.", "- Changes, in order:"] + [f"  {i}. {M._cap(x)}." for i, x in enumerate(items, 1)] + [
            f"- The weights that no training trained are the base model's, unchanged. {M._cap(check_sentence(trained))}.", "", "## Parameters", "", params_line,
            ""] + choice(track, further)


# ------------------------------------------------------------------------------------------- README.md: how it was chosen
def look_info(look: dict, track: int) -> tuple[dict, dict]:
    """look.py's record of the one look at the public dev set in this round: no dev number, only that this model passed, how many models of the track were scored on the dev set in the whole project, and the runs of
    the look: `each` of this model and of our earlier one, how many broke off and were made `again`, the day on which several runs were `decided_on`, before the look, and how often the run for the examples of
    MMBU_EVAL.md that follows the look was begun (`examples_begun`; every beginning but the last one broke off) and whether our earlier model had answered the `same_examples` items for its own (None: not known yet)."""
    dev, runs = look.get("dev_models"), look.get("look_runs")
    if look.get("status") != "PASSED" or look.get("track") != track or not isinstance(dev, dict) or \
            not all(type(dev.get(k)) is int for k in ("scored", "two_versions")) or not 0 <= dev["two_versions"] < dev["scored"]:
        raise SystemExit(f"--further-look: not the record of a passed look for Track {track}")
    if not isinstance(runs, dict) or any(type(runs.get(k)) is not int for k in ("each", "again", "examples_begun")) or runs["each"] not in range(2, 10) or min(runs["again"], runs["examples_begun"]) < 0 \
            or not isinstance(runs.get("decided_on"), str) or runs.get("same_examples", 0) not in (True, False, None) or "same_examples" not in runs:
        raise SystemExit(f"--further-look: does not say in how many runs both models were scored at the look: {runs!r}")
    return dev, runs


def dev_step(doc: dict | None) -> dict | None:
    """What the package was asked on the dev set for the three examples of MMBU_EVAL.md, from the record of that run (eval/harness_replica/sanity/dev_examples.py, "selection"): {"items", "types", "each", "shown"}.
    Every request was sent once in a batch and once alone. A record that the card's sentence does not fit is refused. The same as package/fewer_rows.py reads for Track 3 (branch l24-pkg3)."""
    if doc is None:
        return None
    no = lambda why: SystemExit(f"--dev-examples: {why}")  # noqa: E731
    s = doc["selection"]
    if missing := sorted({"probed", "stable", "probe_per_type", "batched_equals_one_at_a_time", "rule"} - set(s)):
        raise no(f"the record does not say what the package was asked on the dev set: {missing}")
    n, kinds, each = s["probed"]["items"], s["probed"].get("by_task_type") or {}, s["probe_per_type"]
    if sum(kinds.values()) != n or set(kinds.values()) != {each} or len(kinds) not in NUMBERS or len(doc["examples"]) != 3 or s["stable"]["items"] < 3 \
            or any(x.split("/")[1] != str(n) for x in s["batched_equals_one_at_a_time"].values()) or set(s["batched_equals_one_at_a_time"]) != {"pass1", "pass2"} \
            or f"the first {each} pool items of each task type" not in s["rule"] or "then every request again one at a time" not in s["rule"] or "each byte-identical batched and one at a time" not in s["rule"]:
        raise no("the card says that the package was asked the same number of items of every task type, every request twice, and that a rule picked three; the record says something else")
    return {"items": n, "types": len(kinds), "each": each, "shown": len(doc["examples"])}


def example_step(x: dict | None, runs: dict, track: int) -> str:
    """The one run of this package on the dev set besides the scored ones. runs: look_info's."""
    from package import model_card as M
    if x is None:
        return M.fill("what the run for the three example items of MMBU_EVAL.md asked this package on the dev set (--dev-examples)") + "."
    begun, same = runs["examples_begun"], runs["same_examples"]
    if begun < 1 or same is None:
        raise SystemExit("--further-look: there are dev examples of this package, but the record of the look does not count the run that made them")
    times = lambda n: TIMES.get(n, f"{n} times")  # noqa: E731
    broke = "" if begun == 1 else f" This run was begun {times(begun)}, because it broke off {times(begun - 1)}."
    broke += f" Our earlier Track {track} model had answered the same {x['items']:,} items for its own examples." if same else ""
    return (f"The only other run of this package on the dev set came after that, for the {NUMBERS[x['shown']]} example items of `MMBU_EVAL.md`, which the Submission Guide asks for: it answered {x['items']:,} items (the "
            f"first {x['each']:,} of each of {NUMBERS[x['types']]} task types in a fixed order), each request twice, and a rule fixed in code picked {NUMBERS[x['shown']]} whose replies were the same both times.{broke} No reply of "
            "this run was scored, and none was used to choose a model or a setting.")


# the uses that no other item of the card names (docs/compliance.md, section 2 (a), (b) and the additions to (e); the published prompt format; progress.md, 2026-12-26 00:32): the scoring and the run for the examples
# stand in the item on the public dev set, the comparison by hashes under 'Exclusions'. The Track 3 card (package/fewer_rows.py on branch l24-pkg3) has the same words where the same holds
def other_uses() -> str:
    return ("- Other uses of the public dev set, besides the search for copies (see 'Exclusions' under Training data): aggregate statistics of it, without the text of any item, set defaults for how our training examples and some "
            "of our own validation questions are made, among them the image size, the JPEG quality, the look of the boxes and masks drawn on images and the number of answer options. How the aggregate scores had changed after two "
            "earlier additions of datasets informed how large each of the dataset entries that are new since the first training could be. We also used aggregate scores to find weak areas (again at the start of the last round of our work, from which this model comes), which we then investigated on our own "
            "validation sets, and to estimate which further changes were worth trying. The weighted mean with which we ranked the new models on our own validation sets gives half of "
            "its weight to datasets that we never trained on, because we had estimated, with the help of an aggregate dev score, that about half of the benchmark comes from datasets that are new to our models; none of the new "
            "models had been scored on the dev set then. We also checked the format of our replies on the dev set. And many of our training prompts repeat, word for word, the prompt format that is published on the dev set's card.")


# the gate's names of our limits -> what they are about, after "the limit on" (the same words as in the Track 3 card)
LIMITS = {"MSV_ID_P1": "our main set of held-out questions", "MSV_ID_P2": "image metadata", "EXT5": "the first of two sets of questions from datasets that we had added late",
          "EXT6": "the second of two sets of questions from datasets that we had added late", "PROXY": "datasets that we had never trained on", "COUNTING": "counting questions", "BOXES": "boxes",
          "CELL": "structures that had been asked about too rarely", "NEIGHBOUR": "structures that are easily confused with the rarely asked ones", "FORMAT": "replies that cannot be read or are cut off"}
CLOSE, APART = 0.003, 1.5                                   # two models tie: within 0.3% of the weighted mean, or less than 1.5 points apart if the other mean does not point the same way


def tie(a: dict, b: dict) -> str | None:
    """How two models tie by our rule: "close" (within 0.3% of the weighted mean E), "crossed" (less than 1.5 points of it apart, and the model that is ahead is not ahead in "eight", the plain mean over
    the eight datasets that we had never trained on), or None."""
    if a["E"] <= b["E"] * (1 + CLOSE) and b["E"] <= a["E"] * (1 + CLOSE):
        return "close"
    return "crossed" if abs(a["E"] - b["E"]) < APART and (a["eight"] - b["eight"]) * (a["E"] - b["E"]) <= 0 else None


def goes_before(a: dict, b: dict) -> bool:
    """Which of two models goes on by our rule: in a tie the one that changed less from our earlier model ("distance"), otherwise the one with the higher weighted mean."""
    return a["distance"] < b["distance"] if tie(a, b) else a["E"] > b["E"]


def outcome(models: list[dict]) -> tuple[dict, list[dict], dict | None]:
    """(the model with the highest weighted mean, those that tie with it, the one that goes before every other one by our rule), among the models that missed no limit. The last is None if there is none:
    the rule is about two models, and three can form a circle."""
    fit = [m for m in models if not m["missed"]]
    best = max(fit, key=lambda m: m["E"])
    return best, [m for m in fit if m is not best and tie(m, best)], next((m for m in fit if all(goes_before(m, x) for x in fit if x is not m)), None)


def cases(models: list[dict]) -> set:
    """The cases that the records allow for this package's model. "A": it ties with the model that has the highest weighted mean and changed less. "C": it has the highest weighted mean and goes before every other
    one. "B": it has the highest weighted mean, but another one ties with it and changed less. By the rule alone only {"A"} or {"C"}; {None, "B"} or {None, "A"} if the rule chose another model or none (a circle):
    then a decision is needed (None: not made yet). Empty: the card has no words for going on with this model."""
    best, tied, goes = outcome(models)
    this = next(m for m in models if m["this"])
    if goes is this:
        return {"C" if this is best else "A"}
    if this is best:
        return {None, "B"}
    return {None, "A"} if goes is None and this in tied and goes_before(this, best) else set()


def choice_info(ctx: dict) -> dict | None:
    """choice.py's record of the comparison that decided on our own validation sets; None if this model has no result there yet. "runs": sets run `each` times, runs of the set of `counting` questions, `replies` of
    this model in all of them and how many were `cut_off`, runs that broke off and were made `again` as a whole (this model's and the earlier model's), and how many new models were `withdrawn` before they
    had a result. "models": every new model that went through these runs, in the order in which they began: is it `this` one, its `export`, how it was `made`, `why` it went in ("highest" in one run of each new
    model that there was then, or "tie": it ties there with every model before it in the list and is a smaller change, which was found before the runs of the model at place `found_before` began), the limits it
    `missed`, E, eight and distance. "measured_after": the runs of how many of them were over when the measure of a change was written down. "proxy": never_trained(). "left_out": the new models that did not go in: how many "models" they
    are, how many "met" the limits in their single run, and those that go "before" this model there by our rule, because they tie with it and changed less: how each was `made`, its `distance`, whether it `ties`
    with the best model of the single runs, and `because` of what it was set aside: "worse" (not better than the model it is made `of`) or "higher" (another new model had a higher weighted mean then). "case": as
    in cases(); "decided_on": the day of the decision, if one was needed."""
    c = ctx.get("choice")
    if not c or c.get("open"):
        return None
    r, ms = c.get("runs"), c.get("models")
    if not isinstance(r, dict) or any(type(r.get(k)) is not int or r[k] < 0 for k in ("sets", "each", "counting", "replies", "cut_off", "again", "withdrawn")) \
            or min(r["sets"], r["each"], r["counting"], r["replies"]) < 1:
        raise SystemExit(f"--further-choice: does not say in how many runs of our own validation sets this model was compared: {r!r}")
    if not isinstance(ms, list) or [m.get("missed") for m in ms if m.get("this")] != [[]] or {k for m in ms for k in m["missed"]} - set(LIMITS) or len(ms) > len(ORDINALS) or \
            ms[0].get("why") != "highest" or any(m.get("why") != "highest" and (m.get("why"), type(m.get("found_before"))) != ("tie", int) for m in ms) or \
            not all(_number(m.get(k)) for m in ms for k in ("E", "eight", "distance")):
        raise SystemExit(f"--further-choice: does not say how the new models went through these runs, or this model missed a limit: {ms!r}")
    may = cases(ms)
    if c.get("case") not in may or (None in may and c["case"] is not None) is not bool(c.get("decided_on")):
        raise SystemExit(f"--further-choice: it says case {c.get('case')!r} ({c.get('decided_on')}), but by the records it is {' or '.join(sorted(map(str, may))) or 'no case'}: the card has no words for this")
    out, (this,) = c.get("left_out"), [m for m in ms if m["this"]]
    if not isinstance(out, dict) or any(type(out.get(k)) is not int for k in ("models", "met")) or not isinstance(out.get("before"), list) or not len(out["before"]) <= out["met"] <= out["models"] or \
            any(b.get("because") not in ("worse", "higher") or type(b.get("ties")) is not bool or not _number(b.get("distance")) or not b["distance"] < this["distance"] for b in out["before"]):
        raise SystemExit(f"--further-choice: does not say which new models did not go through these runs, or one that goes before this model is no smaller change: {out!r}")
    return c


def _step_name(ctx: dict, export: str) -> str | None:
    at = _steps(ctx)
    return None if at.get(export, 0) == 0 else "this model" if export == ctx["nodes"][-1]["export"] else f"the model of step {at[export]}"


def called(ctx: dict, c: dict, m: dict) -> str:
    """What the card calls a model of the comparison: this model, the model of a step of its own list, or by its place in the comparison."""
    return "this model" if m["this"] else _step_name(ctx, m["export"]) or f"the {ORDINALS[[x is m for x in c['models']].index(True)].lower()} model"


def made_words(ctx: dict, c: dict, m: dict) -> str:
    """How a model of the comparison was made, for a reader who knows only this card's list of changes."""
    from package import model_card as M
    if m["this"] or _step_name(ctx, m["export"]):
        return called(ctx, c, m)
    x = m["made"]
    if x["kind"] == "training" and (start := _step_name(ctx, x["start"])):
        return f"a model that we trained once more, starting from {'this one' if start == 'this model' else start}"
    if x["kind"] == "blend" and (of := _step_name(ctx, x["of"])):
        return f"a blend of {100 * x['weight']:g}% of {of} and {100 - 100 * x['weight']:g}% of the base model"
    if x["kind"] == "average" and len(set(x["trainings"])) == 1:
        known = [called(ctx, c, y) for y in c["models"] if y["export"] in x["of"]]
        rest = len(x["of"]) - len(known)
        if known and rest:
            return (f"the plain average of {M._and(known + [f'{NUMBERS[rest]} other' + ('s' if rest > 1 else '')])}; each of the {NUMBERS[len(x['of'])]} had been trained "
                    f"{TIMES[x['trainings'][0]]} more, starting from our earlier model")
    raise SystemExit(f"--further-choice: the card has no words for how {m['export']} was made: {x}")


def left_out_words(ctx: dict, c: dict, m: dict, met: list[str]) -> str:
    """The same for a model that did not go through these runs: a blend (made_words), or the plain average of two trained models. A trained model that this card names nowhere else is described when it comes up first
    (`met` keeps it) and is "that other model" after that. Its "starts": {each of the two: the model that its last training began with}."""
    x, names = m["made"], []
    if x["kind"] != "average":
        return made_words(ctx, c, {**m, "this": False})
    for part in x["of"]:
        place = next((called(ctx, c, y) for y in c["models"] if y["export"] == part), _step_name(ctx, part))
        if place is None and part not in met:
            if met or x["starts"].get(part) != ctx["nodes"][0]["export"]:
                raise SystemExit(f"--further-choice: the card has no words for a model that a left-out average holds: {part}")
            met.append(part)
            place = "another model that we had trained once more from our earlier model"
        names.append((place or "that other model", place is None or "another" in place))
    names = [n for n, _ in sorted(names, key=lambda k: k[1])]                                         # the known one first
    if len(names) != 2:
        raise SystemExit(f"--further-choice: the card has no words for how {m['export']} was made: {x}")
    return f"the plain average of {names[0]} and {names[1]}"


def deciding(r: dict, track: int) -> str:
    """README.md's paragraph on the comparison that decided on our own validation sets: the means of several runs (addendum L-3)."""
    times = lambda n: TIMES.get(n, f"{n} times")  # noqa: E731
    again = f"; {r['again']:,} {'run that broke off was' if r['again'] == 1 else 'runs that broke off were'} made again as a whole" if r["again"] else ""
    return ("- The deciding comparison: the same model does not answer every question the same way twice (`MMBU_EVAL.md`, known issues), so the mean of several runs decided and not a "
            f"single run. The package of this model and the package of our earlier Track {track} model were each run {times(r['each'])} on {NUMBERS.get(r['sets'], r['sets'])} of our own "
            f"validation sets and {times(r['counting'])} on the set of counting questions, with a new start of the engine for every run ({r['replies']:,} replies of this model in all). The "
            "limits apply to the means over these runs; the limits for replies that cannot be read or are cut off had to be met in every single run as well. We decided on several runs on 25 December "
            "2026, after the single runs of several of the new models were known and before the first of these runs. The number of runs was fixed in advance, and none was left out"
            f"{again}.")


def course(ctx: dict, c: dict) -> list[str]:
    """Which new models went through the deciding runs, in which order and why."""
    from package import model_card as M
    ms, gone = c["models"], c["runs"]["withdrawn"]
    out = "" if not gone else f" {M._cap(NUMBERS.get(gone, str(gone)))} other new model{' was' if gone == 1 else 's were'} taken out of this comparison before {'its' if gone == 1 else 'their'} result was known."
    lost = lambda m: f" It missed the limit{'s' if m['missed'][1:] else ''} on {M._and([LIMITS[k] for k in m['missed']])}." if m["missed"] else ""  # noqa: E731
    if len(ms) == 1:
        return [f"- The new models in this comparison: this model was the only one that went through these runs. In one run of each new model that we had then, it had the highest weighted mean.{out}"]
    all_met = not any(m["missed"] for m in ms)
    lines = [f"- The new models in this comparison: {NUMBERS[len(ms)]} went through the same runs, one after the other" + (f", and {'both' if len(ms) == 2 else 'all of them'} met the limits." if all_met else ".") + out]
    for i, m in enumerate(ms):
        if m["why"] == "highest":
            why = f"In one run of each new model that we had {'then' if i == 0 else 'by then'}, it had the highest weighted mean."
        else:
            than = {1: "the model before it by our rule and changed less", 2: "both models before it by our rule and changed less than either"}.get(i, "all models before it by our rule and changed less than any of them")
            found = f"a check of our texts found it before the runs of the {ORDINALS[m['found_before'] - 1].lower()} began" if m["found_before"] <= i else "a later check of our texts found it"
            why = f"In the single runs it ties with {than}. We had overlooked this when we chose the first model; {found}."
        lines.append(f"  {i + 1}. {M._cap(made_words(ctx, c, m))}. {why}{lost(m)}")
    return lines


def measured(c: dict) -> str:
    """When it was written down how a change is measured, if that mattered: the runs of some of the models were over then, those of the others had not begun."""
    n, k = len(c["models"]), c["measured_after"]
    if not outcome(c["models"])[1]:
        return ""
    if not 0 < k < n:
        raise SystemExit(f"--further-choice: the measure of a change was written down after the runs of {k} of {n} models: the card has no words for this")
    return f" How we measure a change was written down after the deciding runs of the {'first model' if k == 1 else f'first {NUMBERS[k]} models'} below and before those of the other{'' if n - k == 1 else 's'}."


def result(ctx: dict, c: dict, track: int) -> str:
    """Which of them goes on by our rule and why, and whether this model did so by a decision of ours: an exception, or because the rule names none. No accuracy, no difference between accuracies and no dev score
    (docs/compliance.md, section 10): only the limits of the rule, which model is ahead, and the distances of the weights."""
    from package import model_card as M
    ms = c["models"]
    name = lambda m: called(ctx, c, m)  # noqa: E731
    fit = [m for m in ms if not m["missed"]]
    best, tied, goes = outcome(ms)
    if len(ms) == 1:
        return ""

    def far(a: dict, b: dict, word: str) -> str:
        """How a is ahead of b, which it does not tie with."""
        if a["E"] - b["E"] >= APART:
            return f"{APART:g} points or more {word}"
        return f"{word} in both means" if a["eight"] > b["eight"] else refuse_words(a, b)

    def refuse_words(a, b):
        raise SystemExit(f"--further-choice: the card has no words for how {a['export']} and {b['export']} compare")
    say = [f"in the means over these runs {name(best)} has the highest weighted mean{'' if len(fit) == len(ms) else ' of those that met the limits'}."] if len(fit) > 1 else [f"only {name(best)} met the limits."]
    for how in ("crossed", "close"):
        some = [m for m in tied if tie(m, best) == how]
        if some:
            if how == "crossed" and any(m["eight"] <= best["eight"] for m in some):
                refuse_words(best, some[0])
            many = len(some) > 1
            say.append(f"{M._cap(M._and([name(m) for m in some]))} tie{'' if many else 's'} with it: {'they are' if many else 'it is'} less than " + (
                f"{APART:g} points behind, but ahead in the mean over the eight datasets." if how == "crossed" else "0.3% behind."))
    for m in fit:
        if m is not best and m not in tied:
            say.append(f"{M._cap(name(m))} does not tie with it: it is {far(best, m, 'behind')}.")
    if tied:
        least = min([best, *tied], key=lambda m: m["distance"])
        rest = [m for m in ms if m in [best, *tied] and m is not least]
        n = len(rest) + 1
        say.append(f"Of {'these two' if n == 2 else f'these {NUMBERS[n]}'}, {name(least)} changed {'less' if n == 2 else 'least'} from our earlier model: its distance is {least['distance']:.2f}, against "
                   f"{M._and([f'{m['distance']:.2f} for {name(m)}' for m in rest])}.")
    day = _day(c["decided_on"]) if c.get("decided_on") else None
    wait = M.fill("the decision for this model before the look (the decision file); without it another model goes on, and this package is not used")
    before = f"before any of the new Track {track} models was scored on the public dev set."
    if goes is None:
        over = [m for m in fit if m is not least and goes_before(m, least)]
        if any(tie(m, least) for m in over) or not over:
            raise SystemExit(f"--further-choice: no model goes before all others, and {least['export']} does not lose to one that is ahead of it: the card has no words for this")
        for i, m in enumerate(over):
            say.append(f"{'But ' if not i else 'And '}{name(m)} does not tie with {name(least)}: it is {far(m, least, 'ahead')}.")
        say.append(f"So none of the {NUMBERS[len(fit)]} wins against {'both others' if len(fit) == 3 else 'all others'}, and our rule, which is about two models, does not say which one goes on then.")
        why = "the one with the highest weighted mean" if best["this"] else f"the one of the {NUMBERS[n]} that changed least from our earlier model" if least["this"] else \
            "which ties with the one with the highest weighted mean and changed less from our earlier model"
        say.append(f"We chose this model, {why}, on {day}, {before}" if day else wait)
    elif goes["this"]:
        say.append("So by our rule this model goes on.")
    else:
        say.append(f"So by our rule {name(goes)} would go on.")
        say.append(f"We made an exception and went on with this model, the one with the highest weighted mean. We decided this on {day}, {before}" if day else wait)
    return "- The result: " + " ".join(say)


def left_out(ctx: dict, c: dict) -> list[str]:
    """How many new models were not in the comparison, and which of them go before this model by our rule in the single runs."""
    from package import model_card as M
    out = c["left_out"]
    n, met, before, seen = out["models"], out["met"], out["before"], []
    if not n:
        return []
    count = lambda k: NUMBERS.get(k, str(k))  # noqa: E731
    say = ["one other new model. " + ("It met the limits in its single run." if met else "It missed a limit in its single run.")] if n == 1 else [
        f"the other {count(n)} new models. " + ("All of them met the limits in their single run." if met == n else "None of them met the limits in its single run." if not met else
                                               f"{M._cap(count(met))} of them met the limits in their single run, the other{'s' if n - met > 1 else ''} did not.")]
    told = [left_out_words(ctx, c, b, seen) for b in before]
    of = lambda b: _step_name(ctx, b["made"]["of"])  # noqa: E731
    if len(before) == 1:
        b = before[0]
        why = f"We had set it aside early, because it was not better than {of(b)}." if b["because"] == "worse" else "We had set it aside, because another new model had a higher weighted mean."
        least = b["distance"] < min(m["distance"] for m in c["models"])
        say.append(f"By our rule {'it' if n == 1 else 'one of them'} could have gone before this model: {told[0]}. {why} In its single run it tied with {'the best model there' if b['ties'] else 'this model'}, and it changed "
                   f"less than {'all models above' if least else 'this model'} (distance {b['distance']:.2f}). So we do not know whether it would have gone on by our rule.")
    elif before:
        worse, higher = ([b for b in before if b["because"] == k] for k in ("worse", "higher"))
        what = lambda bs: f"the {({'blend': 'blend', 'average': 'average'}).get(bs[0]['made']['kind'], 'model')}" if len(bs) == 1 else f"the {count(len(bs))} averages"  # noqa: E731
        if len(worse) > 1 or any(b["made"]["kind"] != "average" for b in higher) and len(higher) > 1:
            raise SystemExit(f"--further-choice: the card has no words for why these new models were set aside: {before}")
        why = "We had set them aside, because another new model had a higher weighted mean." if not worse else \
            f"We had set {what(worse)} aside early, because it was not better than {of(worse[0])}, and {what(higher)}, because another new model had a higher weighted mean."
        listed = [f"{x} ({'distance ' * (not i)}{b['distance']:.2f})" for i, (x, b) in enumerate(zip(told, before))]
        say.append(f"By our rule {count(len(before))} of them go before this model there, because they tie with it and changed less: {', '.join(listed[:-1])}, and {listed[-1]}. {why} So we do not know whether one of them "
                   "would have gone on by our rule.")
    elif met:
        say.append("By our rule it does not go before this model there." if n == 1 else "By our rule none of them goes before this model there.")
    return ["- Not in this comparison: " + " ".join(say)]


def never_trained(c: dict | None) -> str:
    """In the item on the rule: our sets hold ten datasets that we had never trained on, and two of them do not count (rules of the round, L-2 and L-3, point 2: "without the two chance-level datasets"). c["proxy"]: how many
    "datasets" there are and are "counted", and whether this model would have `met` the limit on them over all of them. Empty as long as there is no record of the comparison."""
    if not c:
        return ""
    x = c.get("proxy") or {}
    if (x.get("datasets"), x.get("counted")) != (10, 8) or type(x.get("met")) is not bool:
        raise SystemExit(f"--further-choice: the card has words for eight of ten datasets that we had never trained on, the record says {x}")
    return (" (we have ten; two of them are left out here, in the limit on these datasets and, except for the image metadata, in the weighted mean, because our models answer the questions about them no better than by guessing; "
            f"over all ten, this model would have {'met that limit as well' if x['met'] else 'missed that limit'})")


def _not_in_training(ctx: dict) -> str:
    """That no added question is on a patient, video or image of the later trainings' data: by the check that was run on each data file."""
    from package import model_card as M
    ts, checked = ctx["facts"]["trainings"], ctx["facts"]["own"]["gap_checked"]
    if set(checked) != set(range(2, len(ts) + 1)):
        return M.fill("that no patient, video or image of these questions is in the data of the later trainings (the check of each data file)")
    names = [ORDINALS[i - 1].lower() for i in checked]
    return f"No patient, video or image of these questions is in the data of the {M._and(names)} training{'' if len(names) == 1 else 's'}."


def choice(track: int, ctx: dict) -> list[str]:
    from package import model_card as M
    own, look, c = ctx["facts"]["own"], ctx["look"], choice_info(ctx)
    lines = ["## " + M.HOW_CHOSEN, "",
             f"- Our own validation sets: since {own['since']}, when we found the gap in our training questions that is described under Training data, we "
             f"scored {own['models_scored']:,} different models of both tracks on our own validation sets, those that we only compared with included (counted on "
             f"{own['counted_at'][:10]}; a model counts once, also if it was run again or with a smaller vocabulary). These sets had "
             f"been built by the same rule as the training questions, so they had hidden the gap. We therefore added {own['gap_items']:,} held-out "
             f"questions from {own['gap_entries']:,} dataset entries: about structures that the training questions had rarely or never asked about, and about "
             "structures that are easily confused with them. " +
             _not_in_training(ctx),
             f"- The choice: the new Track {track} models (called the new models below), that is the models trained on the new questions described under Training data and the averages and blends made with them, "
             "were compared with each other on our own validation sets only. We had written down limits before we knew the results of any of them, and these limits did not "
             "change. Among the models that meet the limits, the one with the highest weighted mean accuracy on these sets goes on to the public dev set. But if two models tie, the one goes on that "
             f"changed less from our earlier Track {track} model ({_step_name(ctx, ctx['nodes'][0]['export'])}). Two models tie if their weighted means differ by less than 0.3%, or if they differ by less than 1.5 "
             f"percentage points and the model that is ahead is not also ahead in the plain mean over eight datasets in these sets that we had never trained on{never_trained(c)}. We measure a change as the distance between the weights of a "
             "model and those of our earlier model (the square root of the summed squared differences). This rule, the list of further models that we allowed ourselves to try, and the number of runs behind each number "
             "(see the deciding comparison) were changed during this work, after results of some of the models were known."]
    if c:
        lines[-1] += measured(c)
        lines += [deciding(c["runs"], track), *course(ctx, c), *([result(ctx, c, track)] if len(c["models"]) > 1 else []), *left_out(ctx, c)]
    else:
        lines.append("- The deciding comparison: " + M.fill("in how many runs of our own validation sets the new models were compared, which of them went through these runs, and which one goes on by our rule "
                                                            "(--further-choice, after the deciding runs of this model)"))
    if look:
        d, runs = look_info(look, track)
        if not c or c["case"] is None or look.get("case") != c["case"]:
            raise SystemExit(f"--further-look: this model passed its look, but the record of the choice does not say why it went there (look: {look.get('case')!r}, choice: {c and c['case']!r})")
        two = f", {d['two_versions']:,} of them on two versions of it" if d["two_versions"] else ""
        new = len(ctx["facts"]["new_entries"])
        counts = f"; for the {new} dataset entries that are new since the first training we also looked at how many dev items there are per modality and medical " \
                 "domain" if new else ""
        alone = f" None of the other new Track {track} models was scored on it." if len(c["models"]) > 1 else ""
        n = NUMBERS[runs["each"]]
        broke = "" if not runs["again"] else f" {M._cap(NUMBERS.get(runs['again'], str(runs['again'])))} {'run that broke off was' if runs['again'] == 1 else 'runs that broke off were'} made again as a whole."
        small = f" Its lead was far smaller than the spread between the {n} runs of our earlier model: the dev set shows no real difference between the two." if look.get("small_lead") is True else ""
        lines.append(f"- The public dev set: this model was then scored in {n} runs on the public MMBU dev set, next to {n} new runs of our earlier Track {track} model. We had decided on {n} runs instead of one on "
                     f"{_day(runs['decided_on'])}, before this look.{broke}{alone} It replaced our earlier Track {track} model because none of the three aggregate dev scores that decide by our rule was lower in the mean over "
                     f"these runs: accuracy, the combined score of accuracy and image metadata, and this combined score without counting questions.{small} {example_step(ctx.get('dev_step'), runs, track)} Over the whole project we scored {d['scored']:,} Track {track} "
                     f"models on this set (checkpoints and averages, this model included){two}, and some of them before any test on our own validation sets. We "
                     "used the aggregate scores to choose between them, to decide that only the MLP projections were trained in the first training, and to help "
                     f"decide which datasets to add{counts}. No dev-set item was used for training.")
    else:
        lines.append("- The public dev set: " + M.fill("that this model passed its one look at the public dev set, and how many models of this track were scored "
                                                      "on it in the whole project (--further-look, after the decision)"))
    return lines + [other_uses(), ""]


# --------------------------------------------------------------------------------------------- the training data, both texts
def _kinds(ts: list[dict], i: int) -> list[str]:
    """The rows of the further training ts[i] by origin, as phrases; they add up to its rows."""
    t, k = ts[i], ts[i]["origin"]
    if sum(k.values()) != t["rows"]:
        raise SystemExit(f"facts: the origins {k} do not add up to {t['rows']}")
    same = [ORDINALS[j].lower() for j in range(1, i) if ts[j]["data"] == t["data"]]
    if same:
        return [f"the same {t['rows']:,} examples as in the {same[0]} training"]
    second = i == 1
    said = [(k["again"], f"examples that {'the first training' if second else 'a training before'} had used as well"),
            (k["new_entries"], f"examples of {t['new_entry_count']} dataset entries that the first training did not have (named below)" if second else
             "more examples of the dataset entries that are new since the first training"),
            (k["rare"], f"{'' if second else 'more '}new questions about structures that the first training had asked about rarely or never in the same type of question"),
            (k["unused"], "new questions on training images that the same dataset entry had not used before" +
             (f" (for at least {t['unused_seen']:,} of them, another entry had used the same source image)" if t["unused_seen"] else "")),
            (k["used"], "more new questions on training images that the same dataset entry had used before")]
    return [f"{n:,} {words}" for n, words in said if n]


def examples_sentence(ctx: dict) -> str:
    """'The first training used 950,900 examples of 455 entries, the second 835,672 examples of 464; ... different examples in all.'"""
    ts = ctx["facts"]["trainings"]
    each = [f"the {ORDINALS[i].lower()} training{' used' if i == 0 else ''} {t['rows']:,} examples of {t['entries']:,} entries" for i, t in enumerate(ts)]
    from package import model_card as M
    return f"{M._cap(M._and(each))}. Together they are {ctx['facts']['distinct']:,} different examples (a corrected example counts once)."


def round_lines(ctx: dict) -> list[str]:
    """What the further trainings' data are made of and why, and the corrected answers."""
    from package import model_card as M
    f, lines = ctx["facts"], []
    ts, gap = f["trainings"], f["gap"]
    for i in range(1, len(ts)):
        lines.append(f"- {ORDINALS[i]} training data, by origin: " + "; ".join(_kinds(ts, i)) + ".")
    lines.append(f"- No dataset beyond the {f['entries']:,} entries listed in {M.DATA_LIST_NAME} was used.")
    x = gap["example"]
    lines.append(
        "- Why the new questions: for a question about a marked box, a marked area or the place of an object, the program that picks our training questions had "
        "given an image with several labelled structures only to the label that is rarest in its dataset. Structures that appear on most images were therefore "
        f"rarely or never asked about. In the first training data, {gap['cells']:,} combinations of dataset entry, question type (marked box or marked area) and "
        f"structure had fewer than {gap['below']:,} questions each, although at least {gap['images']:,} training images show the structure, and {gap['never']:,} of them "
        f"had none; the {'second' if len(ts) == 2 else 'later'} training data has new questions about {gap['covered']:,} of the {gap['cells']:,}. "
        f"Example: of the {x['questions_first']:,} questions of these three types on the CT images of TotalSegmentator, none was about the {x['label']}; the "
        f"second training data has {x['about_second']:,}. Which structures were asked about, and how often, was decided from our own training data and our own "
        "validation sets, without looking at the public dev set; only the upper limits for new questions on some image types (light and fluorescence microscopy, "
        "endoscopy, dermoscopy and other optical images) were those of an earlier round, which aggregate dev scores had helped to set.")
    if any(t["corrected"]["fields"] for t in ts):
        lines.append(corrected_line(ctx))
    return lines


# corrected answers on the stain or contrast agent that say more than our records of the dataset's documents (registry, metadata.provenance): what these say
SAYS_LESS = {"bbbc038_fluorescence": "the release names this stain only for part of its images", "cadica_stenosis_grade": "our notes on its paper only say radiocontrast"}


def corrected_line(ctx: dict) -> str:
    """The bullet on the corrected image-metadata answers. Trainings on the same data file are named together."""
    f, files = ctx["facts"], {}
    for i, t in enumerate(f["trainings"]):
        if t["corrected"]["fields"]:
            files.setdefault(t["data"], (t["corrected"], []))[1].append(i)
    if any(c["body_part"] + c["stain"] != c["fields"] for c, _ in files.values()):
        raise SystemExit("facts: corrected answers on something else than the body part and the stain or contrast agent")
    said = _said([f"{c['fields']:,} answers in {c['rows']:,} image-metadata examples of the {_the(which)} ({c['body_part']:,} on the body part, {c['stain']:,} on the stain or contrast agent)"
                  for c, which in files.values()])
    near = f["neighbours"]
    but = [f"in {near:,} different examples it follows from a label on a neighbouring slice of the same scan, at most {f['neighbour_slices']} slices away"] if near else []
    but += [f"{x['examples']:,} different examples of `{x['entry']}` now say {x['value']}, although {SAYS_LESS[x['entry']]}" for x in f["stain_says_more"] if x["examples"]]
    return (f"- Corrected answers: {said} differ from our earlier data. The body part is now more specific, for example \"lung\" instead of \"chest\". The stain or contrast agent "
            "is now named in a shorter or uniform way, for example \"intravenous contrast\" without the remark that the agent was not reported. "
            "Each new value follows from the documents of the dataset or from a label on the image" +
            (f", with {NUMBERS[len(but)]} exception{'' if len(but) == 1 else 's'}: {'; '.join(but)}" if but else "") + ". The first training used the earlier answers.")


def answers_note(ctx: dict) -> str:
    """After README.md's words on where the answers of the image-metadata examples come from: some corrected ones come from the image's own labels."""
    return " or, for some corrected answers, from a label on the image" if any(t["corrected"]["body_part"] for t in ctx["facts"]["trainings"]) else ""


def by_label_note(ctx: dict) -> str:
    """After README.md's words on the documented properties: in some dataset entries a property differs from image to image. It then follows from the dataset's own labels of the image, by the registry's list
    of values per label. facts.py counts these entries in the answers of the training data."""
    n = ctx["facts"]["by_label"]
    return f"; in {n['body_part']:,} entries the body part, and in {n['other']:,} entries another of these properties, follows from the dataset's own labels of the image"


def _the(which: list[int]) -> str:
    """'second training', 'second and fifth trainings'."""
    return f"{_said([ORDINALS[i].lower() for i in which])} training{'' if len(which) == 1 else 's'}"


def _late(ctx: dict, kinds: tuple[str, ...], since: str) -> list[int]:
    """The trainings that began when we had counted the shared examples of these kinds in their data already."""
    return [i for i, (t, n) in enumerate(zip(ctx["facts"]["trainings"], trainings(ctx["nodes"]))) if any(t["shared"][k] for k in kinds) and n["began"] > t["shared"][since]]


def _counted_when(what: str, days: str, late: list[int], share: str = "") -> str:
    """share: how much of it we had counted before the late ones of these trainings began, if not all ("most", "a part")."""
    if not late:
        return f"We counted {what} only after the trainings that used them had started."
    if not share:
        return f"We counted {what} only on {days}; the {_the(late)} started after that and used them too."
    return f"We counted {what} only on {days}, {share} of them before the {_the(late)} started; {'it' if len(late) == 1 else 'these trainings'} used them too."


SHARED = "Patients shared with validation parts"
# after the examples in the first paragraph of TRAINING_DATA.md (model_card.never_trained_sentence); README.md's "Splits": more_cases_card
MORE_CASES = f'More cases are listed under "{SHARED}".'
COUNT_DAYS, COPIES_DAY = "24 and 25 December 2026", "25 December 2026"                       # when we counted the examples found by id or in the searched entries, and the copies
SHARED_WHAT = ("Some training examples show a patient, video, slide, image or other unit that also appears in an official validation part, or in our own holdout, of the same or a related "
               "dataset. In their own dataset all of them are training material (its official training split, an official cross-validation fold that we train on, or data without an official "
               "split).")


def more_cases_card() -> str:
    """The same for README.md, which does not list them itself, after the one case that such a list of splits must name: images of a test half (shared_section has the numbers)."""
    from package import model_card as M
    return (f"Images of the test half of an endoscopy challenge of 2017 are in our training data as well, through two other public datasets (`kvasir_seg` and `hyperkvasir`; details in {M.DATA_LIST_NAME}). "
            f'More cases are listed in {M.DATA_LIST_NAME}, section "{SHARED}".')


def former_tests(facts: dict) -> str:
    """The clause on the KiTS23 cases that had been test cases of two earlier challenges, for the list of such images in README.md's "Splits" and in the first paragraph of TRAINING_DATA.md
    (model_card.cross_use_sentence). facts.py counts those that we trained on: {"KiTS19" | "KNIGHT": {"cases", "examples"}}, or {} if no training used one: then ''."""
    n = facts.get("former_tests")
    if n == {}:
        return ""
    if not isinstance(n, dict) or set(n) != {"KiTS19", "KNIGHT"} or not all(isinstance(x, dict) and type(x.get("cases")) is int and x["cases"] > 1 for x in n.values()):
        refuse("facts", f"the card has no words for this count of the former test cases in the KiTS23 training set: {n!r}")
    return (f"former test cases of two earlier kidney CT challenges in the KiTS23 training set ({n['KiTS19']['cases']:,} cases of KiTS19 and {n['KNIGHT']['cases']:,} of KNIGHT; KiTS23 released them as "
            "training cases)")


def _scope_of_search(ctx: dict) -> str:
    return (f"This search covered our own holdout and the validation parts of {ctx['facts']['shared']['val_entries']:,} dataset entries; other validation parts and official test sets were not "
            "part of it.")


def shared_line(ctx: dict) -> str:
    """README.md's bullet on the examples on a patient, video, slide, image or other unit that also appears in a validation part or in our own holdout; the numbers per training, the
    datasets and what we had known before stand in TRAINING_DATA.md (shared_section)."""
    from package import model_card as M
    f = ctx["facts"]
    c, rest, late = f["shared"], f["entries"] - f["shared"]["searched"], _late(ctx, ("both", "by_id"), "known_since")
    return (f"- {SHARED}: {SHARED_WHAT[0].lower()}{SHARED_WHAT[1:]} In {c['searched']:,} of the {f['entries']:,} dataset entries we searched by id and by picture and found {c['both']:,} different examples. In the other "
            f"{rest:,} entries we searched by id and found {c['by_id']:,} different examples; a comparison by picture found {c['copies']['examples']:,} more. Some cases may still be missing. {_scope_of_search(ctx)} " +
            _counted_when("these examples", COUNT_DAYS, late, "most") + " Some of the overlaps we had known before the first training. The numbers for each training, "
            f"the datasets and what we had known before: [`{M.DATA_LIST_NAME}`]({M.DATA_LIST_NAME}), section \"{SHARED}\".")


def shared_section(ctx: dict) -> list[str]:
    """TRAINING_DATA.md's section on the same, in full."""
    f, ts = ctx["facts"], ctx["facts"]["trainings"]
    c, rest = f["shared"], f["entries"] - f["shared"]["searched"]
    copies, arcade, half = c["copies"], c["arcade"], c["copies"]["challenge"]
    row = lambda what, k, n: f"| {what} | " + " | ".join(f"{t['shared'][k]:,}" for t in ts) + f" | {n:,} |"  # noqa: E731
    of = lambda xs, tick="`": _said([f"{tick}{name}{tick} ({n:,})" for name, n in xs])  # noqa: E731
    part = f"All but {c['outside']:,} of the {c['rare_rows']:,}" if c["outside"] else f"All {c['rare_rows']:,}"
    empty = "".join(f"; the {n:,} of `{e}` are of one scan that has only a nearly empty slice in common with a scan that we keep" for e, n in c["empty"])
    alike = [e for e, _ in c["alike"]]                                                         # entries of which the first search counted images that only look much like one that we keep
    ids, pictures = _late(ctx, ("both", "by_id"), "known_since"), _late(ctx, ("copies",), "copies_since")
    when = _counted_when("these examples", "", []) if not ids + pictures else \
        _counted_when("the examples of the first two rows", COUNT_DAYS, ids) + " " + _counted_when("those of the third row", COPIES_DAY, pictures, "a part")
    return [f"## {SHARED}", "", SHARED_WHAT, "",
            "| Where and how we searched | " + " | ".join(f"{ORDINALS[i]} training" for i in range(len(ts))) + " | Different examples |", "|---|" + "---|" * (len(ts) + 1),
            row(f"{c['searched']:,} of the {f['entries']:,} dataset entries, by id and by picture", "both", c["both"]),
            row(f"The other {rest:,} entries, by id", "by_id", c["by_id"]),
            row(f"The same {rest:,} entries, by picture (examples that are not in the row above)", "copies", copies["examples"]), "",
            f"- First row: the examples are from {of(c['both_from'])}. If one image of a patient, video or scan is the same picture as one that we keep for validation, all examples of this patient, video or "
            f"scan are counted{empty}.{f' Some examples of {_said([f'`{e}`' for e in alike])} are counted only because one of their images looks much like one that we keep; they may show another patient.' if alike else ''} "
            f"{part} new questions about rarely asked structures come from these {c['searched']:,} entries.",
            f"- Second row: the examples are from {c['by_id_entries']:,} entries of {of(c['by_id_from'], '')}.",
            f"- Third row: a search by id cannot find the same image under another name, so we compared every training image of these entries with every image that we keep for validation, and counted an "
            f"example if the two images, laid over each other, differ by less than {copies['levels']} of 255 grey levels on average (black borders and the green position picture of some endoscopes left out). "
            "Other examples of the same patient or video are not counted here. "
            f"{_said([f'`{x}`' for x in copies['endoscopy']])} hold many of the same "
            f"endoscopy images, partly cut in another way; only between these {NUMBERS[len(copies['endoscopy'])]} did we also look for copies with another cut. The examples are from {of(copies['from'])}. "
            "HyperKvasir has no official validation part, only cross-validation folds: we train on one of its two folds and keep the other one for validation. Some copies may still be missing.",
            f"- Our images of `kvasir_v2` are the training half of a challenge of 2017 ({half['name']}), and most of them are also in HyperKvasir. Our training data also hold images of the test half of that "
            f"challenge: the {half['images']:,} images of `kvasir_seg` are, apart from a few, the polyp images of both halves, so about {half['images'] // 2:,} of them are from the test half, and all {half['images']:,} "
            f"are in HyperKvasir as well, half of them in the fold that we train on. We trained on {half['used']:,} images of `kvasir_seg` and on one of HyperKvasir's two folds. We never downloaded the test half itself, "
            "so we cannot count its other images in HyperKvasir; there are probably many, also in the fold that we train on.",
            f"- ARCADE is not in the table: {arcade['stenosis_in_syntax']:,} of the {arcade['images']:,} images in the official training split of `arcade_stenosis` are also in the official validation "
            f"split of `arcade_syntax`, and {arcade['syntax_in_stenosis']:,} the other way round. We did not leave them out. We no longer hold the validation images, so we did not count our examples "
            "that show them.",
            f"- {_scope_of_search(ctx)}",
            f"- {when} Some of the overlaps we had known before the first training. LIVECell's official training and validation images come from the same culture wells. Several dataset entries use the "
            "same Cholec80 videos. All images of `kvasir_seg` are copies of HyperKvasir images. The X-rays of ChestX-Det are from NIH ChestX-ray14. The shared images of ARCADE were known as well.", ""]


def _said(items: list[str]) -> str:
    from package import model_card as M
    return M._and(items)


def card_data(disc: dict, further: dict, note: str) -> list[str]:
    """The first bullets of README.md's section on the training data, up to where the answers come from."""
    from package import model_card as M
    return [f"- Fine-tuned on examples rendered from the labels and documentation of {M.entries_phrase(disc)}{note}. {examples_sentence(further)}", *round_lines(further), shared_line(further)]


def metadata_phrase(ctx: dict) -> str:
    """'124,039 image-metadata examples of the first training and the 81,516 of the second' for the sentence on where the answers come from."""
    ts = ctx["facts"]["trainings"]
    each = [f"{ts[0]['metadata']:,} image-metadata examples of the first training"] + [f"{t['metadata']:,} of the {ORDINALS[i].lower()}" for i, t in enumerate(ts[1:], 1)]
    return ", the ".join(each[:-1]) + " and the " + each[-1]


def new_entries(ctx: dict) -> list[str]:
    """'`id` (licence; split; holdout; 930 training examples in the second training; what an exclusion list left out)' for each new entry."""
    ts, out = ctx["facts"]["trainings"], []
    for e in ctx["facts"]["new_entries"]:
        n = [f"{r:,} training examples in the {ORDINALS[i].lower()} training" for i, r in enumerate(e["rows"]) if r]
        out.append(f"`{e['id']}` ({e['licence']}; {e['split']}; {_said(n)}" + (f"; {e['left_out']}" if e["left_out"] else "") + ")")
    return out if len(ts) > 1 else []


def card_new_entries(ctx: dict) -> list[str]:
    e = new_entries(ctx)
    n = f"{len(e)} dataset {'entry' if len(e) == 1 else 'entries'}"
    return [f"- New since the first training: {n}, from datasets that we had approved before {_day(ctx['facts']['own']['since'])}: " + "; ".join(e) + "."] if e else []


def _day(iso: str) -> str:
    """'2026-12-24' -> '24 December 2026'."""
    d = datetime.date.fromisoformat(iso)
    return f"{d.day} {d:%B %Y}"


def table(disc: dict, ctx: dict) -> tuple[list[str], dict[str, str]]:
    """TRAINING_DATA.md: the names of the extra columns, and per entry their cells: examples per training, and for a further training those among
    them that no training before had."""
    ts = ctx["facts"]["trainings"]
    cols = [f"Examples, {ORDINALS[i].lower()} training" + (" (new ones)" if i else "") for i in range(len(ts))]
    cells = {}
    for r in disc["datasets"]:
        d, c = r["dataset_id"], []
        for i, t in enumerate(ts):
            n, new = t["rows_per_entry"].get(d, 0), t["new_per_entry"].get(d, 0)
            c.append(f"{n:,}" + (f" ({new:,})" if new else ""))
        cells[d] = " | ".join(c)
    for i, t in enumerate(ts):
        if sum(t["rows_per_entry"].values()) != t["rows"] or set(t["rows_per_entry"]) - set(cells):
            raise SystemExit(f"facts: the rows per entry of training {i + 1} do not add up to {t['rows']}, or name an entry that the list lacks")
    return cols, cells


def data_list_head(ctx: dict) -> list[str]:
    from package import model_card as M
    own = ctx["facts"]["own"]
    sets = (f"- Our own validation sets had been built by the same program rule as the training questions (see \"Why the new questions\"), so they had hidden the gap. After we had found it on {own['since']}, we added "
            f"{own['gap_items']:,} held-out questions from {own['gap_entries']:,} dataset entries to them. Since that day we scored {own['models_scored']:,} different models of both tracks on our "
            f"own validation sets (counted on {own['counted_at'][:10]}). How this model was chosen: {M.CARD_NAME}, section \"{M.HOW_CHOSEN}\".")
    return [examples_sentence(ctx) + f" What each training did: {M.CARD_NAME}, changes 1 to {_last_step(ctx)}.", "",
            "## What the later training data adds", "", *round_lines(ctx), sets, "", *shared_section(ctx), "## The dataset entries", ""]


def empty_lists(disc: dict) -> str:
    """The end of the legend's line on exclusion lists: the entries whose list names nothing. README.md does not count them among those from which
    something was removed."""
    from package import model_card as M
    ids = [f"`{r['dataset_id']}`" for r in disc["datasets"] if M.EXCLUSION in r["split"] and not r["excluded"]]
    return f" For {M._and(ids)} the list is empty, so nothing was removed." if ids else ""


def data_list_new_entries(ctx: dict) -> list[str]:
    e = new_entries(ctx)
    return ["", "## Entries that are new since the first training", "", *[f"- {x}." for x in e]] if e else []


# ----------------------------------------------------------------------------------------------------------- MMBU_EVAL.md
def weights_line(trained: dict, mtp: str, ctx: dict) -> str:
    from package import model_card as M
    s, scope, runs = M.TRAINABLE_SCOPES["mlp_gate_up"], ctx["checks"]["scope"], trainings(ctx["nodes"])
    eyes = {k: sum(scope.get(g, {}).get(k, 0) for g in ("vision", "projector")) for k in ("tensors", "params")}
    n = f"{NUMBERS.get(len(runs), len(runs))} training{'' if len(runs) == 1 else 's'}"
    when = [ORDINALS[i].lower() for i, r in enumerate(runs) if r["scope"] == "mlp_gate_up_vision"]
    more = (f" and, in the {M._and(when)} training{'' if len(when) == 1 else 's'}, the vision encoder and the projector (`model.visual.*`: {eyes['tensors']:,} tensors, "
            f"{eyes['params']:,} parameters)") if when else ""
    return (f"- Weights: fine-tuned from the base in {n} (`{M.CARD_NAME}`, changes 1 to {_last_step(ctx)}). Trained: {s['what']} "
            f"({s['tensors']} {M.scope_layers(trained)}: {scope['text']['tensors']:,} tensors, {scope['text']['params']:,} parameters){more}. Every other weight stayed "
            f"frozen. {M._cap(check_sentence(trained))}. {mtp}")
