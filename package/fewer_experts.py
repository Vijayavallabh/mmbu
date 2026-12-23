"""A mixture-of-experts model that sends each token to fewer experts than its base does (docs/overhaul_addendum_x3_2026-12-23.md):
X3 and its fallback U. Both come from an earlier average of ours (X2: package.submission.continued_training). First X2 got K experts per
token and, in form "factor", one factor per layer multiplied into the routed experts' down_proj (train/x3_start.py on branch x3-chain):
the start folder. U is that folder. X3 is the plain average of the last snapshots of one training that began there.

lineage() reads which of the two a package is from the folder its weights come from and from the records of the runs, never from an
option; checks() compares the weights of every stage tensor by tensor. package.submission calls both before it writes a text, and
package.model_card words what they return. Anything that the records do not support stops the build."""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DOWN = re.compile(r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(?:\d+\.down_proj\.weight|down_proj)$")   # routed experts only
RULE_LINE = re.compile(r"^K=(\d+) (plain|factor): (base .*|no complete result)$", re.M)
RULE_END = re.compile(r"^RULE: K=(\d+), form (plain|factor)$", re.M)
AGAIN_ARGS = ("model", "dataset", "learning_rate", "lr_scheduler_type", "lr_scheduler_kwargs", "warmup_ratio", "seed", "data_seed",
              "global_world_size", "freeze_parameters_ratio", "trainable_parameters_regex")


def refuse(what, why: str):
    raise SystemExit(f"--moe-start-verify: {what}: {why}")


def load(p: Path) -> dict:
    try:
        doc = json.loads(Path(p).read_text())
    except (OSError, ValueError) as e:
        refuse(p, f"this record is needed to describe the model: {e}")
    return doc if isinstance(doc, dict) else refuse(p, "no JSON object")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def weights_sha(d: Path) -> dict[str, str]:
    files = sorted(Path(d).glob("*.safetensors"))
    with ThreadPoolExecutor(8) as ex:
        return dict(zip([f.name for f in files], ex.map(sha256, files)))


def _weights(record: dict) -> dict:
    return {k: v for k, v in ((record.get("tensors") or {}).get("sha256") or {}).items() if k.endswith(".safetensors")}


def _same(a, b) -> bool:
    return isinstance(a, (str, Path)) and Path(a).resolve() == Path(b).resolve()


# ------------------------------------------------------------------------------------------------ how K was chosen
def rule_info(k_chosen: Path, k: int, form: str) -> dict:
    """K_CHOSEN (K=, FORM=, RULE_OUTPUT_SHA256=) and the rule's output rule_output.txt next to it: the settings that were compared
    ({K: [forms with a complete result]}) and that the rule ended at this K and form."""
    k_chosen = Path(k_chosen)
    try:
        got = dict(ln.split("=", 1) for ln in k_chosen.read_text().split())
        raw = (k_chosen.parent / "rule_output.txt").read_bytes()
    except (OSError, ValueError) as e:
        refuse(k_chosen, f"the rule's record cannot be read: {e}")
    text, end = raw.decode(), RULE_END.findall(raw.decode())
    if (got.get("K"), got.get("FORM")) != (str(k), form) or got.get("RULE_OUTPUT_SHA256") != hashlib.sha256(raw).hexdigest() \
            or end != [(str(k), form)]:
        refuse(k_chosen, f"it does not record that the rule chose {k} experts per token in form {form}")
    compared: dict[int, list[str]] = {}
    for n, f, result in RULE_LINE.findall(text):
        compared.setdefault(int(n), []).extend([f] if result.startswith("base ") else [])
    if form not in compared.get(k, []) or not all(compared.values()):
        refuse(k_chosen, f"the rule's output lists {compared}: not every setting has a result")
    return {"compared": compared}


def calibration_rows(log: Path, k: int, factors: list[float]) -> int:
    """The number of training rows that the factors were computed on: the 'cal' lines of the calibration's log, whose summary line
    for k must name the smallest and largest of these factors."""
    text = Path(log).read_text()
    rows = [int(n) for n in re.findall(r"^cal (\d+) ", text, re.M)]
    ends = re.findall(rf"^k={k}: per-layer factor median [\d.]+ min ([\d.]+) max ([\d.]+);", text, re.M)
    if not rows or rows != list(range(len(rows))) or ends != [(f"{min(factors):.3f}", f"{max(factors):.3f}")]:
        refuse(log, f"not the calibration that made these factors ({len(rows)} rows, smallest and largest {ends})")
    return len(rows)


# ---------------------------------------------------------------------------------------- the trainings before the change
def trained_once(run: Path, start: str, data: list[str], scope: dict) -> dict:
    """The facts of one training that finished in one go, from <run>/v*/args.json and logging.jsonl (whose last line is the trainer's
    state at the end). Refused unless: it started from `start`, on `data`, without a teacher, with the trainable parameters of `scope`;
    all planned epochs done; one warm-up and a cosine to 0, with the logged rate on that curve. ms-swift logs the rate of its first
    parameter group, which is the vision encoder's (vit_lr) when the encoder has a rate of its own."""
    own = sorted(Path(run).glob("v*/args.json"))
    if len(own) != 1:
        refuse(run, f"{len(own)} args.json under v*: not one training in one go")
    a, log = load(own[0]), own[0].with_name("logging.jsonl")
    try:
        end = json.loads(log.read_text().splitlines()[-1])
        steps, history = end["global_step"], [h for h in end["log_history"] if "learning_rate" in h]
        epochs = end["log_history"][-1]["epoch"]
    except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
        refuse(log, f"this record is needed to describe the training: {e!r}")
    bad = []
    if a.get("model") != start:
        bad.append(f"it started from {a.get('model')}, not from {start}")
    if [Path(d).resolve() for d in a.get("dataset") or []] != [Path(d).resolve() for d in data]:
        bad.append(f"it was trained on {a.get('dataset')}, not on {data}")
    if any(a.get(k) != v for k, v in scope.items()):
        bad.append(f"its trainable parameters are not those of {scope}")
    teacher = sorted(k for k, v in a.items() if v and ("teacher" in k or k == "rlhf_type"))
    if teacher or a.get("resume_from_checkpoint"):
        bad.append(f"it names a distillation teacher, another loss or an earlier checkpoint: {teacher or a['resume_from_checkpoint']}")
    names = ("learning_rate", "warmup_ratio", "seed", "data_seed", "global_world_size", "num_train_epochs")
    if not all(isinstance(a.get(k), (int, float)) and not isinstance(a.get(k), bool) for k in names) \
            or a.get("lr_scheduler_type") != "cosine" or a.get("lr_scheduler_kwargs"):
        bad.append("no plain cosine schedule with rate, warm-up, seeds, epochs and GPU count in args.json")
    elif not steps or epochs != a["num_train_epochs"]:
        bad.append(f"it ended at epoch {epochs} of {a['num_train_epochs']}")
    else:
        warm, top = math.ceil(steps * a["warmup_ratio"]), a.get("vit_lr") or a["learning_rate"]
        curve = [top * (h["step"] / warm if h["step"] < warm else 0.5 * (1 + math.cos(math.pi * (h["step"] - warm) / (steps - warm))))
                 for h in history]
        if not curve or any(abs(h["learning_rate"] - c) > 1e-6 * top for h, c in zip(history, curve)):
            bad.append("the logged learning rate is not on its curve")
    if bad:
        refuse(own[0], "; ".join(bad))
    return {"steps": steps, "epochs": epochs, "gpus": a["global_world_size"], "learning_rate": a["learning_rate"],
            "vit_lr": a.get("vit_lr"), "aligner_lr": a.get("aligner_lr"), "warmup_ratio": a["warmup_ratio"], "seed": a["seed"],
            "data_seed": a["data_seed"]}


def first_trainings(heal_start: Path, healed: Path, data: list[str]) -> dict:
    """{"stage1", "heal"}: trained_once of the training of everything but the routed experts, whose export the pruned model was cut
    from (its prune_manifest.json), and of the healing run (healed: its export). `data`: the training data of the healed model."""
    from package import model_card as M
    source = load(heal_start / "prune_manifest.json").get("source")
    base = str(load(heal_start / "export_base.json").get("base")).split("@")[0]
    if not isinstance(source, str):
        refuse(heal_start / "prune_manifest.json", "it names no source")
    return {"stage1": trained_once(Path(source).parent, base, data, {
                "freeze_parameters_regex": M.MOE_SCOPES["moe_nonrouted"]["frozen_regex"], "freeze_parameters_ratio": 0}),
            "heal": trained_once(healed.parent, str(heal_start), data, {
                "trainable_parameters_regex": M.MOE_SCOPES["moe_heal"]["train_regex"], "freeze_parameters_ratio": 1})}


# ------------------------------------------------------------------------------------------- the training after the change
def rate(step: int, lr: float, warm: int, kw: dict) -> float:
    """transformers' warmup_stable_decay with a cosine, as train/x3_avg.py checks it."""
    r, d = kw["min_lr_ratio"], kw["num_decay_steps"]
    s = step - warm - kw["num_stable_steps"]
    f = step / warm if step < warm else 1.0 if s < 0 else 0.5 * (1 + math.cos(math.pi * s / d)) if s < d else 0.0
    return lr * (r + (1 - r) * f)


def trained_again(soup: dict, start: Path) -> dict:
    """The facts of the training that began at the start folder, from its snapshots' own records; soup: soup_info of the average.
    Refused unless: the average holds snapshots of one run only, and every save of that run from the first of them to its last step;
    each export is the verified one of its snapshot; one recipe, from the start folder, training exactly the heal's parameters,
    without a teacher; all planned steps done; the logged rate on its curve."""
    from package import model_card as M
    from package.submission import SNAPSHOT_NAME
    exports = [i["export"] for i in soup["ingredients"]]
    at = [int(m.group(1)) if (m := SNAPSHOT_NAME.fullmatch(e.name)) else None for e in exports]
    if None in at or len({e.parent for e in exports}) != 1 or exports[0].parent.name != "snapshot_exports" or len(at) < 2:
        refuse(soup["report"], f"not an average of 2 or more snapshots of one run alone: {[str(e) for e in exports]}")
    run = exports[0].parent.parent
    bad, records, sources, resumed, state = [], [], set(), set(), {}
    for i, e, n in sorted(zip(soup["ingredients"], exports, at), key=lambda x: x[2]):
        s = run / "snapshots" / e.name
        ev, origin = load(e.with_name(e.name + "_verify.json")), load(s / "SNAPSHOT.json")
        if ev.get("ok") is not True or not _same(ev.get("checkpoint"), s) or _weights(ev) != i["safetensors_sha256"]:
            bad.append(f"{e} is not the verified export of {s} that was averaged")
        args, state = load(s / "args.json"), load(s / "trainer_state.json")
        if (origin.get("step"), state.get("global_step")) != (n, n):
            bad.append(f"{s} holds step {state.get('global_step')} (SNAPSHOT.json: {origin.get('step')})")
        if isinstance(args.get("lr_scheduler_kwargs"), str):
            args["lr_scheduler_kwargs"] = json.loads(args["lr_scheduler_kwargs"])
        records.append({k: args.get(k) for k in AGAIN_ARGS})
        sources.add(str(Path(str(origin.get("source"))).parent))
        if args.get("resume_from_checkpoint"):
            resumed.add(str(args["resume_from_checkpoint"]))
        teacher = sorted(k for k, v in args.items() if v and ("teacher" in k or k == "rlhf_type"))
        if teacher:
            bad.append(f"{s}/args.json names a distillation teacher or another loss: {teacher}")
    a, at = records[-1], sorted(at)
    if any(r != a for r in records):
        bad.append("the snapshots' args.json differ in the recipe")
    if not _same(a["model"], start):
        bad.append(f"the run started from {a['model']}, not from {start}")
    if a["freeze_parameters_ratio"] != 1 or a["trainable_parameters_regex"] != M.MOE_SCOPES["moe_heal"]["train_regex"]:
        bad.append("the run did not train exactly the heal's parameters")
    every, last = state.get("save_steps"), at[-1]
    if not isinstance(every, int) or every < 1 or at != list(range(at[0], last + 1, every)) or at[0] % every:
        bad.append(f"the snapshots {at} are not every save from the first of them on (one every {every} steps)")
    if state.get("max_steps") != last:
        bad.append(f"{state.get('max_steps')} steps were planned, the last snapshot is at step {last}")
    kw = a["lr_scheduler_kwargs"]
    numbers = all(isinstance(a[k], (int, float)) and not isinstance(a[k], bool)
                  for k in ("learning_rate", "warmup_ratio", "seed", "data_seed", "global_world_size"))
    if not numbers or a["lr_scheduler_type"] != "warmup_stable_decay" or not isinstance(kw, dict) \
            or set(kw) != {"num_stable_steps", "num_decay_steps", "min_lr_ratio"} or kw["num_stable_steps"]:
        bad.append("no learning rate with a warm-up and a decay to a constant value, with seeds and GPU count, in args.json")
    else:
        warm = math.ceil(last * a["warmup_ratio"])
        logged = [h for h in state.get("log_history") or [] if "learning_rate" in h]
        if not logged or any(abs(h["learning_rate"] - rate(h["step"], a["learning_rate"], warm, kw)) >
                             1e-6 * rate(h["step"], a["learning_rate"], warm, kw) for h in logged):
            bad.append("the logged learning rate is not on its curve")
    back = sorted(int(m.group(1)) if (m := SNAPSHOT_NAME.fullmatch(Path(r).name)) else -1 for r in resumed)
    if -1 in back:
        bad.append(f"resumed from {sorted(resumed)}: not a checkpoint of the run")
    if not isinstance(state.get("epoch"), (int, float)):
        bad.append("trainer_state.json counts no epochs")
    if bad:
        refuse(soup["report"], "; ".join(bad))
    return {"n": len(at), "at": at, "every": every, "steps": last, "epochs": round(state["epoch"], 1), "gpus": a["global_world_size"],
            "learning_rate": a["learning_rate"], "low_rate": a["learning_rate"] * kw["min_lr_ratio"],
            "low_from": warm + kw["num_decay_steps"], "warmup_ratio": a["warmup_ratio"], "seed": a["seed"], "data_seed": a["data_seed"],
            "resumed_from": back, "data": list(a["dataset"]), "run": str(run)}


def meta_of(data: list[str]) -> list[Path]:
    return [Path(d).with_suffix(".meta.jsonl") for d in data]


def data_growth(old: list[Path], new: list[Path]) -> dict:
    """Every example of the old training data is in the new one, and the added ones are of other entries (by the .meta.jsonl
    files, which name each example's id and entry). {"old", "new", "added", "entries": {entry: added examples}}."""
    a, b = (Counter(line for f in fs for line in open(f)) for fs in (old, new))
    gone, plus = a - b, b - a
    names = Counter()
    for line, n in plus.items():
        names[json.loads(line)["dataset_id"]] += n
    both = {json.loads(x)["dataset_id"] for x in a} & set(names)
    if gone or both or not plus:
        refuse(new[0], f"{sum(gone.values())} examples of {old[0]} are missing in it, and entries {sorted(both)[:5]} hold old and added examples")
    return {"old": sum(a.values()), "new": sum(b.values()), "added": sum(plus.values()), "entries": dict(sorted(names.items()))}


# ------------------------------------------------------------------------------------------------------------ the lineage
def lineage(start_verify: Path, k_chosen: Path, calib_log: Path | None, export: Path, heal_start: Path) -> dict:
    """What the package's weights are. {"k", "from_k", "form", "factors", "n_cal", "compared", "start", "previous": soup_info of X2,
    "first": first_trainings, "continued": X2's further epoch, "source": the folder of the shipped weights, "weights": their sha256, "soup" and "again": the
    average and the training of X3 (None for U), "growth": data_growth (None for U), "meta": the .meta.jsonl that the card counts}."""
    from package import submission as S
    rec = load(start_verify)
    cmp, k, form, factors = rec.get("against_x2") or {}, rec.get("k"), rec.get("form"), rec.get("factors")
    if rec.get("ok") is not True or rec.get("problems") or cmp.get("problems") != [] or form not in ("plain", "factor") \
            or not isinstance(k, int) or bool(factors) != (form == "factor"):
        refuse(start_verify, "not the record of a verified start folder (train/x3_start.py)")
    start, prev = Path(rec["export_final"]), Path(rec["x2"])
    text = json.loads((prev / "config.json").read_text())["text_config"]
    if factors and len(factors) != text["num_hidden_layers"]:
        refuse(start_verify, f"{len(factors)} factors for {text['num_hidden_layers']} layers")
    if sha256(Path(rec["x2_verify"])) != rec["x2_verify_sha256"]:
        refuse(rec["x2_verify"], "changed since the start folder was made")
    previous = S.soup_info(prev / "soup_report.json", prev)
    if _weights(load(rec["x2_verify"])) != previous["soup_sha256"]:
        refuse(rec["x2_verify"], f"not of the weights that {prev}/soup_report.json averaged")
    S.check_soup_starts(previous, heal_start)
    continued = S.continued_training(previous, heal_start)
    if continued is None:
        refuse(prev, "not the average of a healed model and the snapshots of its further training")
    source = S.weights_source(export)
    if source is None:
        refuse(export, "its trim_report.json names no source")
    weights, soup, again, growth = weights_sha(source), None, None, None
    data = continued["data"]
    if weights != _weights(rec):
        if not (source / "soup_report.json").is_file():
            refuse(source, "neither the start folder's weights nor an average with a soup_report.json")
        soup = S.soup_info(source / "soup_report.json", source)
        S.check_soup_starts(soup, heal_start)
        if weights != soup["soup_sha256"]:
            refuse(source, "its safetensors are not the files package.soup wrote (soup_report.json)")
        again = trained_again(soup, start)
        growth, data = data_growth(meta_of(data), meta_of(again["data"])), again["data"]
    return {"k": k, "from_k": text["num_experts_per_tok"], "form": form, "factors": factors, "start": start, "start_weights": _weights(rec),
            "n_cal": calibration_rows(calib_log, k, factors) if factors and calib_log else None, "compared": rule_info(k_chosen, k, form)["compared"],
            "previous": previous, "first": first_trainings(Path(heal_start), previous["ingredients"][0]["export"], continued["data"]),
            "continued": continued, "source": source, "weights": weights, "soup": soup, "again": again, "growth": growth,
            "meta": meta_of(data)}


# ------------------------------------------------------------------------------------------------- tensor by tensor
def scaled(raw: bytes, dtype: str, f: float) -> bytes:
    """raw x f as the start folder was made: the product in float32, rounded to the stored type (nearest, ties to even)."""
    import numpy as np
    if dtype == "F16":
        return (np.frombuffer(raw, "<f2").astype("<f4") * np.float32(f)).astype("<f2").tobytes()
    if dtype != "BF16":
        raise SystemExit(f"a routed expert's down_proj in {dtype}")
    x = (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4")
    u = (x * np.float32(f)).view("<u4")
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2").tobytes()


def _compare(a: Path, b: Path, one, remap=None) -> tuple[list, list[str]]:
    """one(name, dtype, bytes of a, bytes of b) for every tensor of a and b, which must have the same names, types and shapes; with
    remap, the vocabulary tensors of b are cut to the kept rows first."""
    import numpy as np
    from package.submission import VOCAB_TENSORS, iter_tensors_of
    x, y = ({n: (dt, list(sh), fp, s, e) for n, dt, sh, fp, s, e in iter_tensors_of(d)} for d in (a, b))
    if set(x) != set(y):
        return [], [f"{a} and {b} do not hold the same tensors, e.g. {sorted(set(x) ^ set(y))[:3]}"]

    def read(t) -> bytes:
        with open(t[2], "rb") as f:
            f.seek(t[3])
            return f.read(t[4] - t[3])

    def job(n):
        p, q = x[n], y[n]
        if remap and n in VOCAB_TENSORS and p[1] != q[1] and p[1][1:] == q[1][1:] and p[1][0] == len(remap) and max(remap) < q[1][0]:
            rows = np.frombuffer(read(q), np.uint8).reshape(q[1][0], -1)
            return p[0] == q[0] and one(n, p[0], read(p), rows[np.asarray(remap)].tobytes())
        return p[:2] == q[:2] and one(n, p[0], read(p), read(q))
    with ThreadPoolExecutor(8) as ex:
        res = list(zip(sorted(x), ex.map(job, sorted(x))))
    return res, [f"{n}: another type or shape, or not what it should be" for n, r in res if r is False][:3]


def change_check(start: Path, previous: Path, factors: list[float] | None) -> dict:
    """The start folder against the previous model: every routed expert's down_proj is that model's times its layer's factor, exactly
    (form "factor"); every other tensor is byte-identical."""
    def one(n, dtype, p, q):
        m = DOWN.match(n) if factors else None
        return "scaled" if m and p == scaled(q, dtype, factors[int(m.group(1))]) else "same" if not m and p == q else False
    res, bad = _compare(start, previous, one)
    c = Counter(r for _, r in res)
    if factors and not c["scaled"]:
        bad.append("no down_proj was scaled")
    return {"tensors": len(res), "scaled": c["scaled"], "identical": c["same"], "problems": bad}


def same_check(repo: Path, start: Path, remap) -> dict:
    """U: the package against the start folder: nothing trained, every tensor the same (the vocabulary's kept rows)."""
    res, bad = _compare(repo, start, lambda n, dt, p, q: "same" if p == q else False, remap)
    return {"tensors": len(res), "identical": sum(r == "same" for _, r in res), "rows": bool(remap), "problems": bad}


def snapshots_check(soup: dict, tensors: int, scope: int) -> dict:
    """X3's snapshots by the records that train/x3_avg.py wrote while their weights existed: the averaged files; against the start
    folder every untrained tensor identical, and only the heal's tensors changed. Weights that are still there are hashed again."""
    bad, live = [], 0
    for i in soup["ingredients"]:
        d = i["export"]
        ev = load(d.with_name(d.name + "_verify.json"))
        x, t = ev.get("against_x") or {}, ev.get("tensors") or {}
        still = x.get("trained_unchanged")
        if ev.get("ok") is not True or ev.get("problems") != [] or x.get("problems") != [] or _weights(ev) != i["safetensors_sha256"] \
                or t.get("tensors") != tensors or x.get("untrained_identical") != tensors - scope or not isinstance(still, list) \
                or not x.get("trained_changed") or not scope - 200 <= x["trained_changed"] <= scope or x["trained_changed"] + len(still) != scope:
            bad.append(f"{d}_verify.json does not show a training of only the heal's {scope} tensors on the averaged files")
        if any(d.glob("*.safetensors")):
            live += 1
            if weights_sha(d) != i["safetensors_sha256"]:
                bad.append(f"ingredient {d}: its safetensors changed since the average was made (soup_report.json)")
    return {"n": soup["n"], "still_there": live, "problems": bad}


def checks(repo: Path, base_dir: Path, keep: list[list[int]], heal_start: Path, remap, low: dict) -> dict:
    """Every stage, tensor by tensor: the pruned model's experts are the base's ("start"); the previous average differs from the pruned
    model only in what the heal trains ("previous"), and so does each run in it ("soup"); the change of the number of experts per token
    ("change"); the package against the start folder: the same (U, "same") or only the heal's tensors trained (X3, "again", with
    "snapshots"). The build stops on any problem."""
    from package import submission as S
    prev = low["previous"]
    out = {"recipe": "moe_heal", "start": S.routed_vs_base(heal_start, base_dir, keep), "previous": S.heal_vs_start(prev["dir"], heal_start),
           "soup": S.soup_checks(prev, "moe_heal", base_dir, heal_start)}
    if out["start"]["different"]:
        out["start"]["problems"].append(f"kept-expert projections differ from the base's experts: {out['start']['different']}")
    if weights_sha(low["start"]) != low["start_weights"]:
        out["start"]["problems"].append(f"{low['start']} changed since its record was written")
    out["change"] = change_check(low["start"], prev["dir"], low["factors"])
    if low["again"]:
        out["again"] = S.heal_vs_start(repo, low["start"], remap)
        out["snapshots"] = snapshots_check(low["soup"], out["again"]["tensors"], out["again"]["scope"])
    else:
        out["same"] = same_check(repo, low["start"], remap)
    bad = [f"{k}: {p}" for k, c in out.items() if isinstance(c, dict) for p in c["problems"]]
    if bad:
        raise SystemExit("fewer experts per token: " + "; ".join(bad))
    return out


# --------------------------------------------------------------------------------------------- after the gate's decision
def cut_replies(doc: dict, limit: int) -> str | None:
    """The known issue on replies that were cut off, from the X3 gate's prelook.json (bars.FORMAT.cut_off and pass2_cut_off); None if
    there was none. Every number is the record's."""
    f = doc["bars"]["FORMAT"]
    n, total, p2 = f["cut_off"]["total"], f["replies"], f["pass2_cut_off"].values()
    second, lost = sum(c["cut"] for c in p2), sum(c["cut_unparsed"] for c in p2)
    if n == 0:
        return None
    parts = [f"{n - second:,} in Pass 1"] * (n > second) + [f"{second:,} in Pass 2 (metadata), of which {lost:,} did not parse"] * bool(second)
    return (f"Token limit: on our own validation sets, {n:,} of the model's {total:,} replies (before the vocabulary reduction) reached the "
            f"{limit:,}-token limit and {'was' if n == 1 else 'were'} cut off: {' and '.join(parts)}.")


def look_info(look: dict, gate: dict | None) -> dict:
    """The one dev look, as the packaging's look.py wrote it from the gates' records without any dev number: {"candidate", "status":
    PASSED, "prelook_sha256", "before": names of the earlier looks of the round, "waived": [{"name", "cut_off", "replies"}] of the
    earlier candidates (at most one) that were scored although they had missed the limit on cut-off replies, "dev_models": {"scored",
    "two_versions", "copies"}, the Track 3 models of the whole project in the log of dev accesses}. It must follow the given gate
    record."""
    if not gate or look.get("status") != "PASSED" or look.get("prelook_sha256") != gate.get("_sha256") \
            or look.get("candidate") != gate.get("candidate") or not isinstance(look.get("before"), list):
        raise SystemExit("--moe-look-record: not the passed look that followed --moe-gate-record")
    waived = look.get("waived")
    if not isinstance(waived, list) or len(waived) > 1 or any(
            x.get("name") not in look["before"] or not all(type(x.get(k)) is int for k in ("cut_off", "replies"))
            or not 0 < x["cut_off"] < x["replies"] for x in waived):
        raise SystemExit(f"--moe-look-record: does not say which earlier candidate was scored under a waived limit: {waived!r}")
    dev, names = look.get("dev_models"), ("scored", "two_versions", "copies")
    if not isinstance(dev, dict) or not all(type(dev.get(k)) is int for k in names) \
            or not dev["scored"] > max(len(look["before"]), dev["two_versions"], dev["copies"]) or min(dev["two_versions"], dev["copies"]) < 1:
        raise SystemExit(f"--moe-look-record: does not say how many Track 3 models were scored on the dev set over the whole project: {dev!r}")
    return {"candidate": look["candidate"], "number": len(look["before"]) + 1, "dev_models": {k: dev[k] for k in names},
            "waived": [{k: x[k] for k in ("name", "cut_off", "replies")} for x in waived]}
