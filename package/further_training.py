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

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

from package import fewer_experts as E

REPORT, MIX = "average_report.json", "MIX.txt"
SNAPSHOT = re.compile(r"checkpoint-(\d+)")
MIXED = re.compile(r"\S+ = (?P<b>/\S+) \+ (?P<lam>\d(?:\.\d+)?) \* \((?P<a>/\S+) - (?P<b2>/\S+)\)")
RECIPE = ("model", "dataset", "learning_rate", "vit_lr", "aligner_lr", "lr_scheduler_type", "lr_scheduler_kwargs", "warmup_ratio", "max_steps", "seed",
          "data_seed", "global_world_size", "freeze_parameters_ratio", "trainable_parameters_regex", "freeze_vit", "freeze_aligner")
ORDINALS = ("First", "Second", "Third", "Fourth", "Fifth", "Sixth")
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
    return {"kind": "first", "export": str(export), "start": base, "scope": scope, "data": _one(args["dataset"], own[0]), "data_sha256": None, **t}


def _one(data, where) -> str:
    if not isinstance(data, list) or len(data) != 1:
        refuse(where, f"not one data file: {data}")
    return str(data[0])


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
            "snapshots": [str(s) for s in snaps], "tensors": rep.get("tensors"), "trial": bool(rep.get("trial"))}


def _mixed(export: Path, rec: Records) -> dict:
    m = MIXED.match(rec.raw(export / MIX).decode())
    if not m or m["b"] != m["b2"] or not float(m["lam"]) or m["a"] == m["b"]:
        refuse(export / MIX, "not one line 'NAME = B + LAM * (A - B)' of two models")
    return {"kind": "mix", "export": str(export), "a": str(Path(m["a"]).resolve()), "b": str(Path(m["b"]).resolve()), "lam": float(m["lam"])}


def trace(export: Path, base: str, base_dir: Path, rec: Records) -> list[dict]:
    """How the weights in `export` were made: one record per training or weighted average, in order; the last one made `export` itself. The base
    model has no record: it is named by its folder, base_dir."""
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
    return out


def trainings(nodes: list[dict]) -> list[dict]:
    return [n for n in nodes if n["kind"] != "mix"]


def widest(nodes: list[dict]) -> str:
    """The set of weights that covers what every training of these trained (--trainable must name it)."""
    names = {n["scope"] for n in trainings(nodes)}
    return "mlp_gate_up_vision" if "mlp_gate_up_vision" in names else names.pop()


def context(export: Path, base: str, base_dir: Path, trainable: str, meta: list[Path], given: dict) -> dict:
    """What the texts say, before anything is written. given: {"facts": facts.py's document, "records": folder of copies or None, "look":
    look.py's document or None}. meta: the .meta.jsonl files given for the data list, which must be those of the trainings, in order."""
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
    if trial is not bool(facts.get("trial")):
        refuse("facts", "the records and the facts do not agree on whether this is a trial")
    return {"nodes": nodes, "facts": facts, "look": given.get("look"), "trial": trial, "records": rec.sha, "base_dir": str(Path(base_dir).resolve())}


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
            grown = at[n["b"]] == 0 or _from(nodes, n["a"], n["b"])
            if grown and lam < 1:
                items.append(f"{head} {100 * lam:g}% of the way from {b} to {a}: each weight is that of {b} plus {lam:g} times the change between the two")
            elif lam == 0.5:
                x, y = sorted((n["a"], n["b"]), key=at.get)
                items.append(f"{head} the plain average of {model(x)} and {model(y)} (weight 1/2 each)")
            elif lam < 1:
                items.append(f"{head} a weighted average of {a} (weight {lam:g}) and {b} (weight {round(1 - lam, 6):g})")
            else:
                items.append(f"{head} those of {b} plus {lam:g} times the change from it to {a}")
    return items


def _from(nodes: list[dict], a: str, b: str) -> bool:
    """Whether the model in folder a was trained from the model in folder b, directly or over other steps."""
    by = {n["export"]: n for n in nodes}
    while a in by and by[a]["kind"] == "again":
        a = by[a]["start"]
        if a == b:
            return True
    return False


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
def look_info(look: dict, track: int) -> dict:
    """look.py's record of the one look at the public dev set in this round: no dev number, only that this model passed, and how many models of the
    track were scored on the dev set in the whole project."""
    dev = look.get("dev_models")
    if look.get("status") != "PASSED" or look.get("track") != track or not isinstance(dev, dict) or \
            not all(type(dev.get(k)) is int for k in ("scored", "two_versions")) or not 0 <= dev["two_versions"] < dev["scored"]:
        raise SystemExit(f"--further-look: not the record of a passed look for Track {track}")
    return dev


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
    own, look = ctx["facts"]["own"], ctx["look"]
    lines = ["## " + M.HOW_CHOSEN, "",
             f"- Our own validation sets: since {own['since']}, when we found the gap in our training questions that is described under Training data, we "
             f"scored {own['models_scored']:,} model versions of both tracks on our own validation sets, those that we only compared with included (counted on "
             f"{own['counted_at'][:10]}). These sets had "
             f"been built by the same rule as the training questions, so they had hidden the gap. We therefore added {own['gap_items']:,} held-out "
             f"questions from {own['gap_entries']:,} dataset entries: about structures that the training questions had rarely or never asked about, and about "
             "structures that are easily confused with them. " +
             _not_in_training(ctx),
             "- The choice: the new models, that is the models trained on the new questions described under Training data and the averages and blends made with them, "
             "were compared with each other on our own validation sets only. We had written down limits before we knew the results of any of them. The rule "
             "for choosing between models that meet the limits, and the list of further models that we allowed ourselves to try, were changed during this "
             "work, after results of some of the models were known."]
    if look:
        d = look_info(look, track)
        two = f", {d['two_versions']:,} of them on two versions of it" if d["two_versions"] else ""
        new = len(ctx["facts"]["new_entries"])
        counts = f"; for the {new} dataset entries that are new since the first training we also looked at how many dev items there are per modality and medical " \
                 "domain" if new else ""
        lines.append(f"- The public dev set: this model met our limits and was then scored once on the public MMBU dev set. It replaced our earlier Track {track} "
                     f"model because none of the aggregate dev scores that we compare was lower. Over the whole project we scored {d['scored']:,} Track {track} "
                     f"models on this set (checkpoints and averages, this model included){two}, and some of them before any test on our own validation sets. We "
                     "used the aggregate scores to choose between them, to decide that only the MLP projections were trained in the first training, and to help "
                     f"decide which datasets to add{counts}. No dev-set item was used for training.")
    else:
        lines.append("- The public dev set: " + M.fill("that this model passed its one look at the public dev set, and how many models of this track were scored "
                                                      "on it in the whole project (--further-look, after the decision)"))
    return lines + [""]


# --------------------------------------------------------------------------------------------- the training data, both texts
def _kinds(t: dict) -> list[str]:
    """The rows of a further training by origin, as phrases; they add up to its rows."""
    k = t["origin"]
    if sum(k.values()) != t["rows"]:
        raise SystemExit(f"facts: the origins {k} do not add up to {t['rows']}")
    second = t["number"] == 2
    said = [(k["again"], f"examples that {'the first training' if second else 'a training before'} had used as well"),
            (k["new_entries"], f"examples of {t['new_entry_count']} dataset entries that the first training did not have (named below)" if second else
             "more examples of the dataset entries that are new since the first training"),
            (k["rare"], f"{'' if second else 'more '}new questions about structures that the first training had asked about rarely or never"),
            (k["unused"], "new questions on training images of the same datasets that had not been used before")]
    return [f"{n:,} {words}" for n, words in said if n]


def examples_sentence(ctx: dict) -> str:
    """'The first training used 950,900 examples of 455 entries, the second 835,672 examples of 464; ... different examples in all.'"""
    ts = ctx["facts"]["trainings"]
    each = [f"the {ORDINALS[i].lower()} training{' used' if i == 0 else ''} {t['rows']:,} examples of {t['entries']:,} entries" for i, t in enumerate(ts)]
    from package import model_card as M
    return f"{M._cap(M._and(each))}. Together they are {ctx['facts']['distinct']:,} different examples (a corrected example counts once)."


def round_lines(ctx: dict) -> list[str]:
    """What the further trainings' data are made of and why, the corrected answers, and the patients shared with related datasets."""
    from package import model_card as M
    f, lines = ctx["facts"], []
    ts, gap = f["trainings"], f["gap"]
    for i, t in enumerate(ts[1:], 1):
        lines.append(f"- {ORDINALS[i]} training data, by origin: " + "; ".join(_kinds(t)) + ".")
    lines.append(f"- No dataset beyond the {f['entries']:,} entries listed in {M.DATA_LIST_NAME} was used.")
    x = gap["example"]
    lines.append(
        "- Why the new questions: for a question about a marked box, a marked area or the place of an object, the program that picks our training questions had "
        "given an image with several labelled structures only to the label that is rarest in its dataset. Structures that appear on most images were therefore "
        f"rarely or never asked about. In the first training data, {gap['cells']:,} combinations of dataset entry, question type (marked box or marked area) and "
        f"structure had fewer than {gap['below']:,} questions each, although at least {gap['images']:,} training images show the structure, and {gap['never']:,} of them "
        "had none. "
        f"Example: of the {x['questions_first']:,} questions of these three types on the CT images of TotalSegmentator, none was about the {x['label']}; the "
        f"second training data has {x['about_second']:,}. Which structures were asked about, and how often, was decided from our own training data and our own "
        "validation sets, without looking at the public dev set; only the upper limits for new questions on some image types (light and fluorescence microscopy, "
        "endoscopy, dermoscopy and other optical images) were those of an earlier round, which aggregate dev scores had helped to set.")
    fixed = [(i, t["corrected"]) for i, t in enumerate(ts) if t["corrected"]["fields"]]
    if fixed:
        said = _said([f"{c['fields']:,} answers in {c['rows']:,} image-metadata examples of the {ORDINALS[i].lower()} training" for i, c in fixed])
        near = sum(c["neighbour_slice"] for _, c in fixed)
        lines.append(f"- Corrected answers: {said} are more specific than in our earlier data, for example \"lung\" instead of \"chest\", or a stain without added "
                     "remarks. Each new value follows from the documents of the dataset or from a label on the image" +
                     (f"; in {near:,} of these examples it follows from a label on a neighbouring slice of the same scan, at most {f['neighbour_slices']} slices away"
                      if near else "") + ". The first training used the earlier answers.")
    r = [(i, t["shared"]) for i, t in enumerate(ts) if t["shared"]["rows"]]
    if r:
        none = [ORDINALS[i].lower() for i, t in enumerate(ts) if not t["shared"]["rows"]]
        said = _said([f"{s['rows']:,} examples of the {ORDINALS[i].lower()} training" for i, s in r])
        top = r[-1][1]["most"]
        c = f["shared_checked"]
        part = f"all but {c['outside']:,} of the {c['rare_rows']:,}" if c["outside"] else f"all {c['rare_rows']:,}"
        lines.append(f"- Images shared with validation parts of related datasets: we checked {c['entries']:,} of the {f['entries']:,} dataset entries, the ones that {part} new "
                     f"questions about rarely asked structures come from. In these entries, {said} come from patients, videos or images that are training material in their own dataset (its "
                     "official training split, or a dataset without an official split) and also belong to the official validation part, or to our own holdout, of the "
                     "same or a related dataset (most of them from "
                     f"`{top['entry']}`: {_said([format(s['most']['rows'], ',') for _, s in r])}). None is from an official test set." +
                     (f" The {M._and(none)} training{' has' if len(none) == 1 else 's have'} none of them." if none else ""))
    return lines


def _said(items: list[str]) -> str:
    from package import model_card as M
    return M._and(items)


def card_data(disc: dict, further: dict, note: str) -> list[str]:
    """The first bullets of README.md's section on the training data, up to where the answers come from."""
    from package import model_card as M
    return [f"- Fine-tuned on examples rendered from the labels and documentation of {M.entries_phrase(disc)}{note}. {examples_sentence(further)}"] + round_lines(further)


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
    return [f"- New since the first training: {n}, from datasets that we had approved before this round: " + "; ".join(e) + "."] if e else []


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
    return [examples_sentence(ctx) + f" What each training did: {M.CARD_NAME}, changes 1 to {_last_step(ctx)}.", "",
            "## What the later training data adds", ""] + round_lines(ctx) + [""]


def data_list_new_entries(ctx: dict) -> list[str]:
    e = new_entries(ctx)
    return ["", "## Entries that are new since the first training", "", *[f"- {x}." for x in e]] if e else []


# ----------------------------------------------------------------------------------------------------------- MMBU_EVAL.md
def weights_line(trained: dict, mtp: str, ctx: dict) -> str:
    from package import model_card as M
    s, scope, runs = M.TRAINABLE_SCOPES["mlp_gate_up"], ctx["checks"]["scope"], trainings(ctx["nodes"])
    eyes = {k: sum(scope.get(g, {}).get(k, 0) for g in ("vision", "projector")) for k in ("tensors", "params")}
    n = {1: "one training", 2: "two trainings", 3: "three trainings", 4: "four trainings", 5: "five trainings"}.get(len(runs), f"{len(runs)} trainings")
    when = [ORDINALS[i].lower() for i, r in enumerate(runs) if r["scope"] == "mlp_gate_up_vision"]
    more = (f" and, in the {M._and(when)} training{'' if len(when) == 1 else 's'}, the vision encoder and the projector (`model.visual.*`: {eyes['tensors']:,} tensors, "
            f"{eyes['params']:,} parameters)") if when else ""
    return (f"- Weights: fine-tuned from the base in {n} (`{M.CARD_NAME}`, changes 1 to {_last_step(ctx)}). Trained: {s['what']} "
            f"({s['tensors']} {M.scope_layers(trained)}: {scope['text']['tensors']:,} tensors, {scope['text']['params']:,} parameters){more}. Every other weight stayed "
            f"frozen. {M._cap(check_sentence(trained))}. {mtp}")
