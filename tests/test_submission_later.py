"""The texts of a Track 3 model that was developed further after X3 (package/later_rounds.py; docs/overhaul_addendum_lift24_2026-12-24.md).
Made-up records on the toy model of test_submission_moe.py, widened to 8 text layers in the base's order, laid out as the tools of the round
write them (run97's average_report.json, mixg.py's, mixs.py's and bakek.py's MIX.txt, cut.py's CUT.txt); CPU only, no dev data.
- how the candidate was made comes from its folder and is compared tensor by tensor; no option selects it;
- 40, 36 or 32 layers, the counts, the data and the vocabulary come from the package and the files;
- a record that does not support a sentence stops the reading, a package with other weights stops the build."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from package import fewer_experts as F
from package import fewer_rows as Q
from package import later_rounds as R
from package import model_card as M
from package import submission as S
from package.validate_submission import validate
from tests import test_submission_moe as toy
from tests import test_submission_x2 as toy_x2
from tests import test_submission_x3 as toy_x3
from tests.test_submission_moe import BASE_ID, EMB, HEAD, REMAP, V0, V, _build, _folder, _read, _write_st
from tests.test_submission_x3 import _changes, _x3

LAYERS = 8
PATTERN = (["linear_attention"] * 3 + ["full_attention"]) * 2
KEEP = [[0, 2, 3], [1, 2, 3]] * 4
FACTORS = [0.75, 0.625, 0.7, 0.71, 0.72, 0.73, 0.74, 0.69]
SNAPS = (40, 50, 60, 70, 80)
KW = {"num_stable_steps": 0, "num_decay_steps": 37, "min_lr_ratio": 0.5}                    # 3 warm-up steps of 80, low from step 40
HEAL = M.MOE_SCOPES["moe_heal"]["train_regex"]
BOTH = r"^model\.(visual\.|language_model\.layers\.[0-9]+\.mlp\.(experts\.gate_up_proj|gate\.weight|shared_expert\.(gate_proj|up_proj)\.weight)$)"
SCOPE = 8 * (3 * 2 + 1 + 2)                                                                 # gate and up of 3 experts, the router, the shared expert's two
OLD = [("ds_by0", "ds_by"), ("ds_by1", "ds_by"), ("ds_by2", "ds_by"), ("ds_cc00", "ds_cc0"), ("ds_ncsa0", "ds_ncsa"), ("ds_ncsa1", "ds_ncsa")]       # _x3's data
V97 = [("ds_by0", "ds_by", "v96a"), ("ds_by1", "ds_by", "v96a"), ("ds_cc00", "ds_cc0", "v96a"), ("c0", "ds_by", "cov"), ("c1", "ds_ncsa", "cov"), ("f0", "ds_ncsa", "fill"),
       ("e0", "ds_cc0", "ext")]
V98 = [("ds_by2", "ds_by", "rest"), ("ds_ncsa0", "ds_ncsa", "rest"), ("ds_by0", "ds_by", "small"), ("d0", "ds_cc0", "cov2")]
V98C = V98 + [("c1", "ds_ncsa", "cov"), ("f0", "ds_ncsa", "fill")]                          # and two of the new examples of v9.7b a second time
ROUND = {"repair": {"cells": 642, "never": 414, "rows_below": 20, "images_min": 100, "aorta_images": 11749, "near_slices": 15, "new_below": 100},
         "own_sets": {"models": 24, "counted_on": "2026-12-25", "added_items": 4619, "added_datasets": 52, "added_groups": 874, "snapshots_scored": [], "leak_checked": {}},
         "vocabulary": {"plain": 1000, "plain_removed": 473, "test": {"rows": 67067, "questions": 0.08, "answers": 0.3, "items": 0.35}, "more_strings": 21560},
         "by_label": {"body_part": 20, "other": 10},
         "shared": {"new": 1, "old": 2, "by_id": 1, "by_picture": 1, "entries": ["ds_by", "ds_ncsa"], "val_entries": 69, "copies": ["ds_cc0"], "levels": 3, "empty": {"ds_by": 1},
                    "kvasir": {"images": 1000, "used": 525}, "arcade": {"images": 1000, "stenosis_in_syntax": 71, "syntax_in_stenosis": 18}}}
SHARED = {"new": ["c0"], "old": ["ds_by0", "ds_by2"], "by_id": ["ds_cc00"], "by_picture": ["e0"]}         # the third entry, ds_cc0, is not among those of the first search


def _wide_base() -> dict:
    rng, h, i, e0 = np.random.default_rng(0), toy.H, toy.I, toy.E0
    f = lambda *shape: rng.standard_normal(shape).astype(np.float16)                       # noqa: E731
    t = {}
    for j in range(LAYERS):
        p = toy.L.format(j)
        t |= {p + "mlp.experts.gate_up_proj": f(e0, 2 * i, h), p + "mlp.experts.down_proj": f(e0, h, i), p + "mlp.gate.weight": f(e0, h),
              p + "mlp.shared_expert.gate_proj.weight": f(i, h), p + "mlp.shared_expert.up_proj.weight": f(i, h), p + "mlp.shared_expert.down_proj.weight": f(h, i),
              p + "mlp.shared_expert_gate.weight": f(1, h), p + "input_layernorm.weight": f(h)}
        t[p + ("self_attn.q_proj.weight" if j % 4 == 3 else "linear_attn.A_log")] = f(h, h)
    return t | {EMB: f(V0, h), HEAD: f(V0, h), "model.visual.patch_embed.proj.weight": f(2, 2), "model.visual.merger.linear_fc1.weight": f(2, h),
                "mtp.fc.weight": f(2, 2)}


_narrow_cfg = toy._cfg


def _cfg(n_experts: int, vocab: int, k: int | None = None, layers: int = LAYERS) -> dict:
    c = _narrow_cfg(n_experts, vocab)
    c["text_config"] |= {"num_hidden_layers": layers, "layer_types": PATTERN[:layers]} | ({"num_experts_per_tok": k} if k else {})
    return c


@pytest.fixture
def x3(tmp_path, monkeypatch):
    """X3's records with 8 layers, and earlier.json made from them; the data folders' names stand for v94 and v96a."""
    for mod in (toy, toy_x2, toy_x3):
        monkeypatch.setattr(mod, "_cfg", _cfg)
        monkeypatch.setattr(mod, "KEEP", KEEP)
    monkeypatch.setattr(toy, "_base_tensors", _wide_base)
    monkeypatch.setattr(toy_x3, "FACTORS", FACTORS)
    monkeypatch.setattr(R, "FAMILIES", R.FAMILIES | {"ds_cc": "Made-up CC"})
    monkeypatch.setattr(R, "ARCADE", {"ds_by", "ds_cc0"})
    monkeypatch.setattr(R, "KVASIR", {"ds_cc0"})
    names = {"full": "v94", "more": "v96a"}
    monkeypatch.setattr(R, "data_name", lambda p: names.get(Path(p).stem, "") if Path(p).parent == tmp_path else Path(p).parent.name)
    case = _x3(tmp_path)
    case["moe"]["keep"]["num_layers"] = LAYERS
    m = case["moe"]
    doc = R.make_earlier(case["x3"] / "export", case["base"], BASE_ID, m["keep"], m["select"], case["start"], m["start_verify"], m["k_chosen"], m["calib_log"])
    case["earlier"] = tmp_path / "earlier.json"
    case["earlier"].write_text(json.dumps(doc))
    case["root"] = tmp_path
    return case


def _data(case: dict, name: str, rows: list, corrected: int = 0, made_from: list = (), left: dict | None = None) -> Path:
    """A training file with its .meta.jsonl and MANIFEST.json. made_from: the files it was put together from; without them it was checked itself
    against the questions that were added to our own validation sets."""
    d = case["root"] / name
    d.mkdir()
    (d / "full.jsonl").write_text(f"{name}\n" * len(rows))
    (d / "full.meta.jsonl").write_text("".join(json.dumps({"sample_id": i, "dataset_id": e, "task": "metadata" if i == "ds_by0" else "detection", "part": p}) + "\n"
                                               for i, e, p in rows))
    stats = (left or {}) | ({} if made_from else {"metadata field corrected, rule A": 1, "metadata field corrected, rule S": corrected - 1} if corrected else {})
    (d / "MANIFEST.json").write_text(json.dumps({"rows": len(rows), "stats": stats, "full.jsonl": F.sha256(d / "full.jsonl"), "full.meta.jsonl": F.sha256(d / "full.meta.jsonl")}
                                                | ({"from": {str(f): F.sha256(f) for f in made_from}} if made_from else {})))
    if not made_from:
        case.setdefault("checked", {})[F.sha256(d / "full.jsonl")] = "check.json"
    return d / "full.jsonl"


def _mean(ts: list) -> np.ndarray:
    return (sum(t.astype(np.float64) for t in ts) / len(ts)).astype(np.float32).astype(np.float16)


def _train(case: dict, name: str, start: Path, data: Path, vision: bool = True, seed: int = 46, begun: str = "1") -> Path:
    """One training of the round and the average of its snapshots, as run97.sh and avg97.py leave them. begun: <date>-<time> in the trainer folder's name."""
    run, t = case["root"] / "run97" / name, _read(start)
    cfg, scope = json.loads((start / "config.json").read_text()), R.trained_pattern(vision)
    (run / "ckpt" / f"v0-{begun}").mkdir(parents=True)
    args = {"model": str(start), "dataset": [str(data)], "learning_rate": 1e-5, "vit_lr": 2e-6 if vision else None, "aligner_lr": 1e-5 if vision else None,
            "lr_scheduler_type": "warmup_stable_decay", "lr_scheduler_kwargs": json.dumps(KW), "warmup_ratio": 0.03, "seed": seed, "data_seed": seed, "global_world_size": 4,
            "freeze_parameters_ratio": 1.0, "trainable_parameters_regex": BOTH if vision else HEAL, "resume_from_checkpoint": None, "router_aux_loss_coef": 0.001}
    (run / "ckpt" / f"v0-{begun}" / "args.json").write_text(json.dumps(args))
    (run / "env.first").write_text(f"RUN={name}\nP=16\nDATA={data}\nDATA_SHA={F.sha256(data)}\n")
    top, snaps = 2e-6 if vision else 1e-5, []
    for i, n in enumerate(SNAPS):
        s = run / "snap" / f"checkpoint-{n}"
        _folder(s, {k: ((a + 0.25 * (i + 1)).astype(np.float16) if scope.match(k) else a) for k, a in t.items()}, cfg)
        (s / "trainer_state.json").write_text(json.dumps({"global_step": n, "max_steps": 80, "save_steps": 10, "epoch": n / 78.5, "log_history": [
            {"step": k, "learning_rate": F.rate(k, top, 3, KW)} for k in (1, *range(10, n + 1, 10))]}))
        snaps.append(s)
    ts = [_read(s) for s in snaps]
    out = run / "export"
    _copy(start, out, lambda f: "report" not in f.name)
    _write_st(out / "model.safetensors", {k: (_mean([x[k] for x in ts]) if scope.match(k) else a) for k, a in t.items()})
    (out / "average_report.json").write_text(json.dumps({"start": str(start), "snapshots": [str(s) for s in snaps], "tensors": {}}))
    return out


def _copy(src: Path, out: Path, keep=lambda f: True) -> None:
    out.mkdir(parents=True)
    for f in src.iterdir():
        if f.is_file() and f.suffix != ".safetensors" and keep(f):
            shutil.copyfile(f, out / f.name)


def _blend(case: dict, name: str, base: Path, ft: Path, lam: float) -> Path:
    """mixg.py."""
    a, b, out = _read(base), _read(ft), case["root"] / "models" / name
    _copy(ft, out, lambda f: "report" not in f.name and f.name != "MIX.txt")
    _write_st(out / "model.safetensors", {n: x if (x == a[n]).all() else (a[n].astype(np.float64) + lam * (x.astype(np.float64) - a[n].astype(np.float64))).astype(
        np.float32).astype(np.float16) for n, x in b.items()})
    (out / "MIX.txt").write_text(f"{name} = {base} + {lam} * ({ft} - {base})\n{{}}\n")
    return out


def _back(case: dict, name: str, ft: Path, lam: float) -> Path:
    """mixs.py: part of the way back to the base model, on what our trainings after the pruning changed."""
    own, x = toy._per_expert(case["base_t"], KEEP), _read(ft)
    out, scope = case["root"] / "models" / name, R.trained_pattern(True)
    _copy(ft, out, lambda f: "report" not in f.name and f.name != "MIX.txt")
    _write_st(out / "model.safetensors", {n: (own[n].astype(np.float64) + lam * (a.astype(np.float64) - own[n].astype(np.float64))).astype(np.float32).astype(np.float16)
                                          if scope.match(n) else a for n, a in x.items()})
    (out / "MIX.txt").write_text(f"{name} = {lam} * ({ft}) + {1 - lam:.2f} * Qwen3.6-35B-A3B (same experts) on the trained tensors\n{{}}\n")
    return out


def _cut(case: dict, name: str, ft: Path, gone: list[int]) -> Path:
    """cut.py."""
    out, t = case["root"] / "models" / name, _read(ft)
    n = json.loads((ft / "config.json").read_text())["text_config"]["num_hidden_layers"]
    now = {j: i for i, j in enumerate(x for x in range(n) if x not in gone)}
    _copy(ft, out, lambda f: "report" not in f.name)
    new = {}
    for k, a in t.items():
        m = R.LAYER.match(k)
        if not m:
            new[k] = a
        elif int(m[2]) in now:
            new[f"{m[1]}{now[int(m[2])]}{m[3]}"] = a
    _write_st(out / "model.safetensors", new)
    k = json.loads((ft / "config.json").read_text())
    (out / "config.json").write_text(json.dumps(_cfg(3, k["text_config"]["vocab_size"], k["text_config"]["num_experts_per_tok"], len(now))))
    (out / "CUT.txt").write_text(f"{ft} without text layers {gone}: {len(now)} layers left\n{{}}\n")
    return out


def _layer_records(case: dict) -> Path:
    """layers/rows.json and out/s*_w*.json: 3 windows measured in the first stage; layers 0 to 3 lose the least."""
    d = case["root"] / "layers"
    (d / "out").mkdir(parents=True)
    (d / "rows.json").write_text(json.dumps([{"sample_id": "ds_by2"}, {"sample_id": "ds_ncsa1"}]))
    for a, score in ((0, 0.01), (1, 0.05), (4, 0.03)):
        (d / "out" / f"s1_w{a:02d}-{a + 3:02d}.json").write_text(json.dumps({"score": score}))
    return d / "out"


def _trim(case: dict, export: Path, data: list[Path], name: str = "trim") -> Path:
    """train/trim_vocab.py with the list margin."""
    out, t = case["root"] / name, _read(export)
    _copy(case["exp"], out)
    t[EMB], t[HEAD] = t[EMB][REMAP], t[HEAD][REMAP]
    _write_st(out / "model.safetensors", t)
    cfg = json.loads((export / "config.json").read_text())
    cfg["text_config"]["vocab_size"] = V
    (out / "config.json").write_text(json.dumps(cfg))
    files = [case["root"] / "full.jsonl", case["root"] / "more.jsonl", *data]
    rep = json.loads((case["exp"] / "trim_report.json").read_text())
    rep.pop("margin_ranges")
    (out / "trim_report.json").write_text(json.dumps(rep | {
        "source": str(export), "margin": "list", "keep_list": {"path": "/x/keep.json", "sha256": "ab", "ids": V, "rows_beyond_the_list": 0},
        "corpus": {"sft_files": [{"path": str(p), "sha256": F.sha256(p) if p.is_file() else "-"} for p in files]},
        "proofs": {"ok": True, "corpus": {"strings": 2081561, "encode_mismatch": 0}}}))
    return out


def _read_later(case: dict, export: Path, trim: Path, **kw) -> Path:
    corr = case["root"] / "corrections.jsonl"
    corr.write_text("".join(json.dumps(x) + "\n" for x in ({"sample_id": "ds_by0", "dataset": "ds_by", "new": "lung", "rule": "A chest", "evidence": "label within 15 slices"}, *case.get("corr", []))))
    facts = ROUND | {"own_sets": ROUND["own_sets"] | {"leak_checked": case.get("checked", {})}}
    doc = R.read(export, trim, case["earlier"], case["root"] / "union.meta.jsonl", case["base"], **{"round_facts": facts, "shared": {k: set(v) for k, v in SHARED.items()},
                                                                                             "corrections": corr, **kw})
    out = case["root"] / "later.json"
    out.write_text(json.dumps(doc))
    return out


def _records(case: dict, later: Path) -> dict:
    """The MoE inputs of the build: later.json, and what the dry runs, the gate and the look added."""
    w = json.loads(later.read_text())["package_weights"]
    gate = {"candidate": "x5", "phase": "prelook", "run": {"safetensors": w}, "_sha256": "cd" * 32, "bars": {"FORMAT": {"replies": 48000, "cut_off": {"total": 0},
                                                                                                                   "pass2_cut_off": {}}},
            "runs": {"sets": 6, "each": 3, "counting": 9, "replies": 48000, "again": 0, "course": [{"name": "x5", "this": True, "missed": [], "single": []}], "listed": 0, "withdrawn": 0}}
    look = {"candidate": "x5", "status": "PASSED", "prelook_sha256": gate["_sha256"], "before": ["F1", "X", "X2", "X3"], "waived": [{"name": "X", "cut_off": 1, "replies": 14204}],
            "dev_models": {"scored": 48, "two_versions": 9, "copies": 1}}
    return {"later": later, "kernel": case["moe"]["kernel"], "template_check": case["moe"]["template_check"], "gate_record": gate, "look_record": look}


def _package(case: dict, export: Path, data: list[Path], out: str = "pkg", **kw):
    trim = _trim(case, export, data, f"trim_{out}")
    later = _read_later(case, export, trim, **kw)
    built = dict(case, exp=trim, moe=_records(case, later))
    where, rep = _build(case["root"], built, card=dict(case["card"], meta=[case["root"] / "union.meta.jsonl"]), out=case["root"] / out)
    assert rep["ok"], rep["errors"]
    texts = tuple((where / n).read_text() for n in S.TEXT_FILES)
    for t in texts:
        assert "<<" not in t and str(case["root"]) not in t and not re.search(r"auxiliary|load[- ]balanc|aux_loss", t, re.I)
    assert validate(where, final=True)["ok"]
    return where, rep, texts, json.loads(later.read_text())


NINE = (f"  9. Further training on repaired data: the model of step 8 was trained further, supervised as before and without a distillation teacher, on 7 training examples "
        "(README.md, 'Repaired training data'); the same parameters as in step 3 were trained, and now also the vision encoder and the projector: ")
RATE = (" 80 steps (about 1 epoch) on 4 GPUs; the learning rate rose to 1e-5 (2e-6 for the vision encoder) in a 3% warm-up, fell along a half cosine to 50% of that at step 40 and "
        "then stayed there (seed 46). Snapshots of the weights were kept every 10 steps from step 40 on, 5 in all.")


def test_a_training_and_its_average_continue_the_list_of_changes(x3):
    v97 = _data(x3, "v97b", V97, corrected=4)
    out, rep, (card, data, md), later = _package(x3, _train(x3, "x5", x3["x3"] / "export", v97), [v97])
    ch = _changes(card)
    assert len(ch) == 11 and [int(c.split(".")[0]) for c in ch] == list(range(1, 12))
    assert ch[7].startswith("  8. The model of this step is the uniform average of these 5 snapshots (weight 1/5 each), without the model of step 6;")
    assert ch[8].startswith(NINE) and ch[8].endswith(RATE)
    assert ch[9] == (f"  10. The released weights are the uniform average of these 5 snapshots (weight 1/5 each), without the model of step 8; no snapshot was scored, chosen or left "
                     f"out (checked tensor by tensor against the model of step 8: {SCOPE + 2} of the {SCOPE + 2} trained tensors differ, and the other "
                     f"{later['stages'][0]['check']['identical']} tensors are byte-identical to it; the average was computed again from the snapshots, with the same bytes).")
    assert ch[10].startswith("  11. The multi-token-prediction head of the base checkpoint is not included; the vocabulary was reduced from 15 to ")
    assert "how the rows were chosen: see 'Vocabulary' under Parameters" in ch[10] and "printable" not in card + md
    assert card.count("the released weights are") + card.count("The released weights are") == 1
    s = later["stages"][0]
    assert s["check"]["recomputed"] and (s["check"]["scope"], s["check"]["changed"]) == (SCOPE + 2, SCOPE + 2) and rep["moe"]["stages"][0]["step"] == 10
    weights = next(x for x in md.splitlines() if x.startswith("- Weights:"))
    assert "; (8) the model of this step is the uniform average" in weights and "; (9) further training on repaired data" in weights and "; (10) the released weights are" in weights


KVASIR = ("\n- Our images of `kvasir_v2` are the training half of a challenge of 2017 (Medico, a task of MediaEval 2017), and most of them are also in HyperKvasir. Our training data also hold images of the test half "
          "of that challenge: the 1,000 images of `kvasir_seg` are, apart from a few, the polyp images of both halves, so about 500 of them are from the test half, and all 1,000 are in HyperKvasir as well, half of "
          "them in the fold that we train on. We trained on 525 images of `kvasir_seg` and on one of HyperKvasir's two folds. We never downloaded the test half itself, so we cannot count its other images in "
          "HyperKvasir; there are probably many, also in the fold that we train on.\n")


def test_the_data_of_every_training_is_counted_from_its_own_file(x3):
    v97 = _data(x3, "v97b", V97, corrected=4)
    x5 = _train(x3, "x5", x3["x3"] / "export", v97)
    v98 = _data(x3, "v98a", V98, corrected=1)
    out, rep, (card, data, md), later = _package(x3, _train(x3, "x6", x5, v98, seed=47), [v97, v98])
    d = later["data"]
    assert (d["different"], d["entries"]) == (11, 3) and [(f["name"], f["rows"], f["new"]) for f in d["files"]] == [("v94", 4, 4), ("v96a", 6, 2), ("v97b", 7, 4), ("v98a", 4, 1)]
    assert "- Fine-tuned on 11 different examples rendered from" in card
    assert " Not every training used all of them: 4 in changes 1, 3 and 4, 6 in change 7, 7 in change 9 and 4 in change 11." in card
    assert ("\n- Change 9 used 7 examples: 3 of the 6 examples of change 7, 3 new ones for these and other labels with fewer than 100 examples of a question type (from the datasets' own labels), and 1 new "
            "ones from records of the same dataset entries that we had not used before (for some of them, another entry had used the same image).\n") in card
    assert ("\n- Change 11 used 4 examples: 2 of change 7's that change 9 had not used, 1 of change 7's that change 9 had used too (from small groups: at most 100 examples of one dataset entry that "
            "share the question type and, in most cases, the answer or the end of the question), and 1 more new ones for labels that had been asked too rarely.\n") in card
    assert ("\n- Corrected answers: 4 answers in 1 image-metadata examples of change 9 (1 on the body part, 3 on the stain or contrast agent) and 1 answers in 1 image-metadata examples of change 11 (1 on the "
            "body part) differ from our earlier data. The body part is now more specific, for example \"lung\" instead of \"chest\". The stain or contrast agent is now named in a shorter or uniform way, "
            "for example \"intravenous contrast\" without the remark that the agent was not reported. Each new value follows from the documents of the dataset or from a label on the image, with one exception: "
            "in 1 different examples it follows from a label on a neighbouring slice of the same scan, at most 15 slices away. Changes 1, 3, 4 and 7 used the earlier answers.\n") in card
    assert R.answers_note({"later": later}) == " or, for some corrected answers, from a label on the image"                    # goes into the card's item 'Answers'
    assert R.by_label_note({"later": later}) == "; in 20 entries the body part, and in 10 entries another of these properties, follows from the dataset's own labels of the image"           # into the same item
    assert ("- Repaired training data (change 9 and change 11): for questions about a marked box, a marked area or the place of an object, the program that picks our training questions had given an image "
            "with several labelled structures only to the label that is rarest in its dataset. Labels that are on almost every image of a dataset were therefore almost never asked about: for 642 "
            "combinations") in card
    assert ("for 642 combinations of dataset entry, question type and label, change 7's data held fewer than 20 examples although at least 100 training images could be used for them, and for 414 "
            "of them none (for example the aorta in one CT entry, which 11,749 images show)") in card
    what = ("ome training examples show a patient, video, slide, image or other unit that also appears in an official validation part, or in our own holdout, of the same or a related dataset. In their "
            "own dataset all of them are training material (its official training split, an official cross-validation fold that we train on, or data without an official split).")
    scope = "This search covered our own holdout and the validation parts of 69 dataset entries; other validation parts and official test sets were not part of it."
    assert (f"- Patients shared with validation parts: s{what} In 2 of the 3 dataset entries we searched by id and by picture and found 3 different examples. In the other 1 entries we searched by id and "
            f"found 1 different examples; a comparison by picture found 1 more. Some cases may still be missing. {scope} We counted these examples only after the trainings that used them had started. "
            "Some of the overlaps we had known before the first training and had accepted. The numbers for each training, the datasets and what we had known before: "
            "[`TRAINING_DATA.md`](TRAINING_DATA.md), section \"Patients shared with validation parts\".\n") in card and card.count("- Patients shared with validation parts: ") == 1
    part = data.split("\n## Patients shared with validation parts\n\n", 1)[1].split("\n## ", 1)[0]
    assert part.startswith(f"S{what}\n\n| Where and how we searched | Changes 1, 3, 4 and 7 | Change 9 | Change 11 | Different examples |\n|---|---:|---:|---:|---:|\n"
                           "| 2 of the 3 dataset entries, by id and by picture | 2 | 2 | 2 | 3 |\n| The other 1 entries, by id | 1 | 1 | 0 | 1 |\n"
                           "| The same 1 entries, by picture (examples that are not in the row above) | 0 | 1 | 0 | 1 |\n\n- First row: the examples are from `ds_by` (3). If one image of a patient, video "
                           "or scan is the same picture as one that we keep for validation, all examples of this patient, video or scan are counted; the 1 of `ds_by` are of one scan that has only a nearly "
                           "empty slice in common with a scan that we keep. All but 1 of the 4 new examples for labels asked too rarely come from these 2 entries.\n- Second row: the examples are from 1 "
                           "entries of Made-up CC (1).\n")
    assert ("\n- Third row: a search by id cannot find the same image under another name, so we compared every training image of these entries with every image that we keep for validation, and counted an "
            "example if the two images, laid over each other, differ by less than 3 of 255 grey levels on average (black borders and the green position picture of some endoscopes left out). Other examples of "
            "the same patient or video are not counted here. `ds_cc0` hold many of the same endoscopy images, partly cut in another way; only between these one did we also look for copies with another cut. "
            "The examples are from `ds_cc0` (1). HyperKvasir has no official validation part, only cross-validation folds: we train on one of its two folds and keep the other one for validation. Some copies "
            "may still be missing.\n") in part and f"\n- {scope}\n" in part
    assert KVASIR in part
    assert ("\n- ARCADE is not in the table: 71 of the 1,000 images in the official training split of `arcade_stenosis` are also in the official validation split of `arcade_syntax`, and 18 the other way "
            "round. We did not leave them out.") in part
    assert part.count("We counted these examples only after the trainings that used them had started.") == 1 and part.endswith("The 2 dataset entries that we searched by id and by picture: `ds_by`, `ds_ncsa`.\n")
    assert "- Patients shared" not in data and card.count("only by id") + data.count("by id only") == 0
    assert "## Repaired training data" in data and "## Examples per dataset entry and training" in data
    assert "\n- How these examples were chosen: no dataset was added after change 7, and no text of a proprietary model was used. Which labels were asked about" in card
    assert "The numbers per dataset entry are in the last section of this file.\n" in data and "The numbers per dataset entry are in [`TRAINING_DATA.md`](TRAINING_DATA.md).\n" in card
    assert ("- Our own validation sets: after we had found the error, we added a set of 4,619 questions about labels that had been asked too rarely and labels that are easily confused with them. In the "
            "last round of our work we scored 24 different models of both tracks on our own validation sets (counted on 2026-12-25). How this model was chosen: README.md, 'How this model was "
            "chosen'.\n") in data
    table = data.split("## Examples per dataset entry and training", 1)[1]
    assert ("| Dataset entry | Changes 1, 3 and 4 | Change 7 | Change 9 | of these new, for labels asked too rarely | of these new, from unused records | Change 11 | "
            "of these new, for labels asked too rarely | Different examples |") in table
    assert "| `ds_by` | 3 | 3 | 3 | 1 | 0 | 2 | 0 | 4 |" in table and "| All | 4 | 6 | 7 | 3 | 1 | 4 | 1 | 11 |" in table
    assert "These are all examples of all trainings, each counted once" in data and "Change 11 used 3 examples of earlier trainings and 1 new ones" in data
    assert len(_changes(card)) == 13 and "the model of step 10 was trained further" in card and "without the model of step 10" in card


def test_new_examples_that_a_later_training_used_again_are_not_new_twice(x3):
    """v9.8c is v9.8a and rows of v9.7b: the corrections and the rows left out come from the manifests of the files it was made from."""
    v97 = _data(x3, "v97b", V97, corrected=4)
    x5 = _train(x3, "x5", x3["x3"] / "export", v97)
    v98a = _data(x3, "v98a", V98, corrected=2, left={"left out: broad body part without evidence": 5, "left out: metadata value not certain": 1})
    v98c = _data(x3, "v98c", V98C, made_from=[v98a, v97], left={"left out: cov": 1})
    x6 = _train(x3, "x6", x5, v98c, seed=47)
    _, _, (card, data, _), later = _package(x3, x6, [v97, v98c])
    x = later["data"]["files"][-1]
    assert (x["name"], x["rows"], x["new"], x["again"], x["reuse"], x["corrected"], x["uncertain"]) == ("v98c", 6, 1, 5, {"new again": 2, "old again": 1, "old first": 2}, 2, 6)
    assert later["data"]["different"] == 11 and x["left_out"]["left out: cov"] == 1 and list(x["made_from"]) == [str(v98a), str(v97)]
    small = "1 of change 7's that change 9 had used too (from small groups: at most 100 examples of one dataset entry that share the question type and, in most cases, the answer or the end of the question)"
    assert (f"Change 11 used 6 examples: 2 of change 7's that change 9 had not used, {small}, 2 of the new ones of change 9, and 1 more new ones for labels that had been asked too rarely.") in card
    assert "and 2 answers in 1 image-metadata examples of change 11 (1 on the body part, 1 on the stain or contrast agent) differ from our earlier data." in card
    assert " slices away. 6 image-metadata examples whose value we could not confirm were left out of change 11. Changes 1, 3, 4 and 7 used the earlier answers." in card
    assert "| `ds_ncsa` | 0 | 2 | 2 | 2 | 0 | 3 | 0 | 4 |" in data and "Change 11 used 5 examples of earlier trainings and 1 new ones" in data


SIBLING = [("ds_by1", "ds_by", "rest"), ("ds_ncsa0", "ds_ncsa", "rest"), ("ds_cc00", "ds_cc0", "small"), ("d0", "ds_cc0", "cov2"), ("c1", "ds_ncsa", "cov"), ("f0", "ds_ncsa", "fill")]


def _second_data(x3) -> tuple[Path, Path]:
    """(v9.7b, v9.8c): the second one without the examples on shared patients, as the real one."""
    v97 = _data(x3, "v97b", V97, corrected=4)
    v98a = _data(x3, "v98a", V98, corrected=2, left={"left out: metadata value not certain": 1})
    return v97, _data(x3, "v98c", SIBLING, made_from=[v98a, v97])


def test_a_training_on_the_second_data_alone(x3):
    """X3 trained once on v9.8c, without v9.7b behind it: its new examples and the patients that it does not hold."""
    _, v98c = _second_data(x3)
    _, _, (card, data, _), later = _package(x3, _train(x3, "x5c", x3["x3"] / "export", v98c, seed=48), [v98c], shared={"old": {"ds_by0", "ds_by2"}, "new": set(), "by_id": {"ds_cc00"}})
    d = later["data"]
    assert [(f["name"], f["rows"], f["new"]) for f in d["files"]] == [("v94", 4, 4), ("v96a", 6, 2), ("v98c", 6, 3)] and d["different"] == 9 and len(_changes(card)) == 11
    assert "- Repaired training data (change 9): " in card
    assert "Change 9 used 6 examples: 3 of the 6 examples of change 7, and 3 new ones for these and other labels with fewer than 100 examples of a question type (from the datasets' own labels).\n" in card
    assert ("In 2 of the 3 dataset entries we searched by id and by picture and found 2 different examples. In the other 1 entries we searched by id and found 1 different examples; a comparison by "
            "picture found 0 more.") in card
    assert "All but 1 of the 3 new examples for labels asked too rarely come from these 2 entries." in data
    assert "| Changes 1, 3, 4 and 7 | Change 9 | Different examples |" in data and "by id and by picture | 2 | 0 | 2 |\n| The other 1 entries, by id | 1 | 1 | 1 |" in data
    assert "Change 9 used 3 examples of earlier trainings and 3 new ones" in data
    assert "| `ds_ncsa` | 0 | 2 | 3 | 2 | 4 |" in data


def test_the_average_of_two_models_that_start_from_the_same_one(x3):
    v97, v98c = _second_data(x3)
    x5 = _train(x3, "x5", x3["x3"] / "export", v97, begun="20261224-213206")
    x5c = _train(x3, "x5c", x3["x3"] / "export", v98c, seed=48, begun="20261225-055404")
    _, _, (card, data, md), later = _package(x3, _blend(x3, "x5x5c", x5c, x5, 0.5), [v97, v98c])
    assert [(s["kind"], s["step"], s["from"]) for s in later["stages"]] == [("train", 10, [8]), ("train", 12, [8]), ("blend", 13, [12, 10])]
    ch = _changes(card)
    assert len(ch) == 14 and "the model of step 8 was trained further" in ch[8] and " on 7 training examples" in ch[8] and "(seed 46)" in ch[8]
    assert "the model of step 8 was trained further" in ch[10] and " on 6 training examples" in ch[10] and "(seed 48)" in ch[10] and "without the model of step 8" in ch[11]
    words = "lain average of two of our models: in every weight in which they differ, the released weights are the mean of the model of step 10 and the model of step 12 (weight 1/2 each). Nothing was trained"
    assert words in ch[12] and words in md and card.count("the released weights are") == 1
    assert "Change 9 used 7 examples:" in card and "Change 11 used 6 examples: 1 of change 7's that change 9 had not used, 2 of change 7's that change 9 had used too, 2 of the new ones of change 9, and 1 more" in card
    assert ("| Changes 1, 3, 4 and 7 | Change 9 | Change 11 | Different examples |" in data and "by id and by picture | 2 | 2 | 0 | 3 |\n| The other 1 entries, by id | 1 | 1 | 1 | 1 |\n| The same 1 entries, by "
            "picture (examples that are not in the row above) | 0 | 1 | 0 | 1 |") in data


def test_new_shared_examples_that_a_second_training_used_again(x3):
    """As in v9.8c: its only examples on shared patients are new ones that change 9 had used already; both texts say so, and nobody counts them twice."""
    v97, v98c = _second_data(x3)
    x5 = _train(x3, "x5", x3["x3"] / "export", v97, begun="20261224-213206")
    x5c = _train(x3, "x5c", x3["x3"] / "export", v98c, seed=48, begun="20261225-055404")
    ids = {"old": {"ds_by0", "ds_by2"}, "new": {"c0", "c1"}, "by_id": {"ds_cc00", "e0"}}
    _, _, (card, data, _), later = _package(x3, _blend(x3, "x5x5c", x5c, x5, 0.5), [v97, v98c], shared=ids)
    assert "searched by id and by picture and found 4 different examples. In the other 1 entries we searched by id and found 2 different examples; a comparison by picture found 0 more." in card
    assert "by id and by picture | 2 | 3 | 1 | 4 |\n| The other 1 entries, by id | 1 | 2 | 1 | 2 |" in data and "the examples are from `ds_by` (3) and `ds_ncsa` (1)." in data
    assert card.endswith("\n") and "We counted these examples only after the trainings that used them had started." in card
    s = R.shared_facts({"later": later})
    assert (s["both"]["files"], s["by_id"]["files"], s["by_picture"]["files"]) == ([2, 3, 1], [1, 2, 1], [0, 0, 0]) and s["families"] == {"Made-up CC": 2} and s["late"] == []
    second = next(x for x in later["stages"] if x["step"] == 12)
    assert second["training"]["began"] == "20261225-055404"
    second["training"]["began"] = "20261225-130000"                                         # a training that began when we knew of these examples
    late = "We counted these examples only on 24 and 25 December 2026; change 11 started after that and used them too. Some of the overlaps we had known"
    assert late in R.shared_line({"later": later}) and late in "\n".join(R.shared_section({"later": later}))


def test_a_list_of_shared_examples_that_the_files_do_not_hold_is_refused(x3):
    v97 = _data(x3, "v97b", V97)
    x5 = _train(x3, "x5", x3["x3"] / "export", v97)
    trim = _trim(x3, x5, [v97])
    with pytest.raises(SystemExit, match=r"the training files hold 1 of the 2 examples that the list \(new\) names"):
        _read_later(x3, x5, trim, shared={"old": {"ds_by0", "ds_by2"}, "new": {"c0", "elsewhere"}, "by_id": set()})


def test_which_entries_were_searched_how_is_named(x3):
    """Every new example for a rarely asked label from an entry of the first search; and a listed example in an entry of the other kind stops the build."""
    v97 = _data(x3, "v97b", V97, corrected=4)
    x5 = _train(x3, "x5", x3["x3"] / "export", v97)
    _, _, (card, data, _), later = _package(x3, x5, [v97])
    assert "All 3 new examples for labels asked too rarely come from these 2 entries.\n" in data and "\nThe 2 dataset entries that we searched by id and by picture: `ds_by`, `ds_ncsa`.\n" in data
    odd = "one of them is in a dataset entry that was not searched in that way, or a searched entry is not in the training data"
    for entries in (["ds_ncsa"], ["ds_by", "elsewhere"], ["ds_by", "ds_ncsa", "ds_cc0"], []):
        later["round"]["shared"]["entries"] = entries
        with pytest.raises(SystemExit, match=odd):
            R.repair_lines({"later": later})
    later["round"]["shared"]["entries"] = ["ds_by", "ds_ncsa"]
    with pytest.MonkeyPatch.context() as m:
        m.setattr(R, "FAMILIES", {})
        with pytest.raises(SystemExit, match="no name for the dataset of ds_cc0"):
            R.repair_lines({"later": later})
    for key, value in (("copies", ["ds_by"]), ("copies", ["elsewhere"])):                    # a set of endoscopy images that is not among the other entries
        with pytest.raises(SystemExit, match="the Kvasir sets or ARCADE are not in the training data as the texts say"):
            R.repair_lines({"later": later | {"round": later["round"] | {"shared": later["round"]["shared"] | {key: value}}}})
    for key, value in (("empty", {"ds_by": 4}), ("empty", {"ds_ncsa": 1}), ("empty", {"ds_by": 0}), ("kvasir", {"images": 1000, "used": 1001}), ("kvasir", {"images": 1000, "used": 0}),
                       ("kvasir", {"images": 990, "used": 5})):
        with pytest.raises(SystemExit, match="do not fit"):
            R.repair_lines({"later": later | {"round": later["round"] | {"shared": later["round"]["shared"] | {key: value}}}})
    with pytest.MonkeyPatch.context() as m:
        m.setattr(R, "KVASIR", {"ds_cc0", "kvasir_seg"})
        with pytest.raises(SystemExit, match="the Kvasir sets or ARCADE are not in the training data as the texts say"):
            R.repair_lines({"later": later})
    later["data"]["files"][1]["shared"]["old"] = {"ds_by": 1}
    with pytest.raises(SystemExit, match="the trainings before X3 hold different ones"):
        R.repair_lines({"later": later})


def test_the_average_of_three_models_in_two_steps(x3):
    v97, v98c = _second_data(x3)
    x5 = _train(x3, "x5", x3["x3"] / "export", v97, begun="20261224-213206")
    x6 = _train(x3, "x6", x5, v98c, seed=47, begun="20261225-025850")
    x5c = _train(x3, "x5c", x3["x3"] / "export", v98c, seed=48, begun="20261225-055404")
    two = _blend(x3, "x5x5c", x5c, x5, 0.5)
    _, _, (card, _, md), later = _package(x3, _blend(x3, "x5x6x5c", two, x6, 0.3333333333333333), [v97, v98c])
    assert [(s["kind"], s["step"], s["from"]) for s in later["stages"]] == [("train", 10, [8]), ("train", 12, [10]), ("train", 14, [8]), ("blend", 15, [14, 10]), ("blend", 16, [15, 12])]
    ch = _changes(card)
    assert "Plain average of two of our models" in ch[14] and "the model of this step is the mean of the model of step 10 and the model of step 14 (weight 1/2 each)" in ch[14]
    assert ("Plain average of three of our models: in every weight in which they differ, the released weights are the mean of the models of steps 10, 12 and 14 (weight 1/3 each, calculated as "
            "1/3 x the model of step 12 + 2/3 x the average of step 15)") in ch[15] and len(ch) == 17 and "the mean of the models of steps 10, 12 and 14" in md


def test_the_average_of_three_siblings_of_which_two_used_the_same_file(x3):
    """x5cd: x5 on the first data, x5c and x5d on the second one with another data order; 2/3 of the average of the first two and 1/3 of the third."""
    v97, v98c = _second_data(x3)
    at = x3["x3"] / "export"
    x5, x5c, x5d = (_train(x3, n, at, f, seed=s, begun=b) for n, f, s, b in (("x5", v97, 46, "20261224-213206"), ("x5c", v98c, 48, "20261225-055404"), ("x5d", v98c, 49, "20261225-101500")))
    two = _blend(x3, "x5x5c", x5c, x5, 0.5)
    _, _, (card, data, md), later = _package(x3, _blend(x3, "x5cd", two, x5d, 0.3333333333333333), [v97, v98c])
    assert [(s["kind"], s["step"], s["from"]) for s in later["stages"]] == [("train", 10, [8]), ("train", 12, [8]), ("blend", 13, [12, 10]), ("train", 15, [8]), ("blend", 16, [13, 15])]
    ch = _changes(card)
    assert len(ch) == 17 and "the model of this step is the mean of the model of step 10 and the model of step 12 (weight 1/2 each)" in ch[12] and "(seed 49)" in ch[13]
    words = ("lain average of three of our models: in every weight in which they differ, the released weights are the mean of the models of steps 10, 12 and 15 (weight 1/3 each, calculated as 1/3 x the "
             "model of step 15 + 2/3 x the average of step 13).")
    assert words in ch[15] and words in md and card.count("the released weights are") == 1
    assert "7 in change 9 and 6 in changes 11 and 14." in card and "- Repaired training data (change 9 and changes 11 and 14): " in card and "Changes 11 and 14 used the same 6 examples: 1 of change 7's" in card
    assert "| Changes 1, 3, 4 and 7 | Change 9 | Changes 11 and 14 | Different examples |" in data and "by id | 1 | 1 | 1 | 1 |" in data and "| Changes 11 and 14 | of these new, for labels asked too rarely |" in data


def test_two_trainings_on_the_same_file(x3):
    v97, v98c = _second_data(x3)
    x5 = _train(x3, "x5", x3["x3"] / "export", v97, begun="20261224-213206")
    x6 = _train(x3, "x6", x5, v98c, seed=47, begun="20261225-025850")
    x5c = _train(x3, "x5c", x3["x3"] / "export", v98c, seed=48, begun="20261225-055404")
    _, _, (card, data, _), later = _package(x3, _blend(x3, "x6x5c", x5c, x6, 0.5), [v97, v98c])
    assert [(s["kind"], s["step"], s["from"]) for s in later["stages"]] == [("train", 10, [8]), ("train", 12, [10]), ("train", 14, [8]), ("blend", 15, [14, 12])]
    assert "7 in change 9 and 6 in changes 11 and 13." in card and "- Repaired training data (change 9 and changes 11 and 13): " in card and "Changes 11 and 13 used the same 6 examples: " in card
    assert "| Changes 1, 3, 4 and 7 | Change 9 | Changes 11 and 13 | Different examples |" in data and "by id | 1 | 1 | 1 | 1 |" in data and "| Changes 11 and 13 | of these new, for labels asked too rarely |" in data
    assert "the mean of the model of step 12 and the model of step 14" in _changes(card)[14]


def test_a_file_that_was_not_checked_against_the_added_questions_is_refused(x3):
    v97 = _data(x3, "v97b", V97)
    x5 = _train(x3, "x5", x3["x3"] / "export", v97)
    trim = _trim(x3, x5, [v97])
    x3["checked"].clear()
    with pytest.raises(SystemExit, match="no check of this file, or of the files it was made from"):
        _read_later(x3, x5, trim)


def test_a_correction_without_words_is_refused(x3):
    """Only the rules whose fields the texts can describe (body part, stain); a file without corrections says nothing about them."""
    plain = _data(x3, "v97b", V97)
    x5 = _train(x3, "x5", x3["x3"] / "export", plain)
    _, _, (card, _, _), _ = _package(x3, x5, [plain])
    assert "Corrected answers" not in card and "earlier answers" not in card
    m = plain.parent / "MANIFEST.json"
    _edit(m, stats={"metadata field corrected, rule G": 3})
    with pytest.raises(SystemExit, match="the texts have no words for 'metadata field corrected, rule G'"):
        _read_later(x3, x5, _trim(x3, x5, [plain], "other"))


def test_a_snapshot_that_was_scored_on_its_own_is_refused(x3):
    v97 = _data(x3, "v97b", V97)
    x5 = _train(x3, "x5", x3["x3"] / "export", v97)
    trim, snap = _trim(x3, x5, [v97]), x5.parent / "snap" / "checkpoint-60"
    own = ROUND["own_sets"] | {"leak_checked": x3["checked"]}
    _read_later(x3, x5, trim, round_facts=ROUND | {"own_sets": own | {"snapshots_scored": [str(x3["root"] / "run97" / "pilot" / "ckpt" / "checkpoint-60")]}})
    with pytest.raises(SystemExit, match="checkpoint-60: this snapshot was scored on its own"):
        _read_later(x3, x5, trim, round_facts=ROUND | {"own_sets": own | {"snapshots_scored": [str(snap)]}})


def test_the_way_to_the_choice_counts_models_and_dev_looks(x3):
    v97 = _data(x3, "v97b", V97)
    _, _, (card, data, md), _ = _package(x3, _train(x3, "x5", x3["x3"] / "export", v97), [v97])
    part = card.split("## How this model was chosen", 1)[1].split("\n## ", 1)[0]
    assert part.count("\n- ") == 5 and "- Experts per token: 2 (without factors) and 1" in part
    assert ("from 24 December 2026) we scored 24 different models of both tracks on them, those that we only compared with included (counted on 2026-12-25; a model counts once, also if it was run again, "
            "with a smaller vocabulary, or on further held-out questions for diagnosis).") in part
    assert "and before any model trained on the repaired data was scored, we added a set of 4,619 questions on 52 dataset entries (874 patients or other groups that were not trained on)" in part
    assert "about labels that had been asked too rarely and labels that are easily confused with them.\n- The choice: among the new models that kept our limits on these sets" in part
    assert ("A lead of less than 0.3% counted as a tie, and so did a lead of less than 1.5 points that did not show in the mean over the datasets that we had never trained on; in a tie, the "
            "smaller change from our previous model was taken.") in part
    assert "We had written down the limits before any model trained on the repaired data was scored, and they did not change." in part
    assert ("The rule for choosing between models that meet the limits, the list of further models that we allowed ourselves to try, and the number of runs behind each number (see the deciding "
            "comparison) were changed during this work, after results of some of the models were known. We fixed the weights of the mean on 25 December 2026, when we knew the scores of the first model "
            "trained on the repaired data and of models made without it, but of no other model made with it.\n") in part
    assert "over the whole project we scored 48 Track 3 models on the public MMBU dev set" in part and "this model was the fifth candidate scored in this way" in part
    assert "it had 1 of 14,204" in part and "written down before" not in part.split("- Our own validation sets", 1)[1]


def test_the_means_of_several_runs_decided(x3):
    """The numbers of runs come from the gate's record; without it a marker; a record that does not say them stops the build."""
    v97 = _data(x3, "v97b", V97)
    x5 = _train(x3, "x5", x3["x3"] / "export", v97)
    _, rep, (card, _, md), _ = _package(x3, x5, [v97])
    line = next(x for x in card.splitlines() if x.startswith("- The deciding comparison: "))
    assert ("so the mean of several runs decided and not a single run. The package of this model and the package of our previous model were each run three times on six of our own validation sets and nine "
            "times on the set of counting questions, with a new start of the engine for every run (48,000 replies of this model in all).") in line
    assert ("The limits apply to the means over these runs; the limits for replies that cannot be read or are cut off had to be met in every single run as well. We decided this on 25 December 2026, before "
            "the first of these runs: in the single runs until then, the best new model had kept the limit on counting questions by only one question, and two runs of one model can differ by more than "
            "that. The number of runs was fixed in advance, and none was left out.") in line and "weighted accuracy" not in line
    assert rep["moe"]["runs"]["each"] == 3 and card.index("- The choice: ") < card.index(line) < card.index("- Candidates and the public dev set")


def _went(*models, this=-1, listed=None, **kw) -> dict:
    """The record of a comparison: one tuple per new model, (the limits that it missed, those that it had missed in its single run)."""
    c = [{"name": f"m{i}", "this": False, "missed": list(m), "single": list(o)} for i, (m, o) in enumerate(models)]
    c[this]["this"] = True
    return {"sets": 6, "each": 3, "counting": 9, "replies": 48000, "again": 0, "withdrawn": 0, "course": c, "listed": len(c) - 1 if listed is None else listed} | kw


OK, COUNT, NEAR = ((), ()), (("COUNTING",), ()), (("NEIGHBOUR",), ("NEIGHBOUR",))
ALONE = " This model was the only new one that went through these runs; one run of each new model had decided which one."
FOUR = " Four new models went through these runs, one after the other. One run of each new model had decided which one came first. The first missed the limit on counting questions."
THEN = " We then wrote down which ones came next, and in which order, before any of these had a result in these runs."
SECOND = " The second missed the limit on labels that are easily confused with the rarely asked ones, as it had in its single run before."
RULE = " The rule above, applied to the means of these runs, chose this model."


@pytest.mark.parametrize("runs, end", [
    (_went(OK), "and none was left out." + ALONE),
    (_went(OK, again=1), "none was left out; 1 run that broke off was made again as a whole." + ALONE),
    (_went(COUNT, NEAR, OK, OK), "and none was left out." + FOUR + THEN + SECOND + " The third and the fourth met all limits; the fourth is this model." + RULE),
    (_went(COUNT, NEAR, OK, OK, this=2, again=2), "none was left out; 2 runs that broke off were made again as a whole." + FOUR + THEN + SECOND + " The third and the fourth met all limits; the third is this model."
     + RULE),
    (_went(COUNT, NEAR, OK, (("PROXY", "BOXES"), ()), this=2), FOUR + THEN + SECOND + " The third is this model; it met all limits. The fourth missed the limits on datasets that we had never trained on and boxes."),
    (_went(COUNT, NEAR, OK, ((), ("CELL",)), listed=2), FOUR + THEN + SECOND + " The third met all limits. One more came later, chosen when the earlier results were known. The fourth is this model; it met all "
     "limits. In its single run before, the fourth had missed the limit on labels that had been asked too rarely." + RULE),
    (_went(COUNT, OK, listed=0), " Two new models went through these runs, one after the other. One run of each new model had decided which one came first. The first missed the limit on counting questions. One more "
     "came later, chosen when the earlier results were known. The second is this model; it met all limits."),
    (_went(OK, OK, this=0), " came first. The first is this model; it met all limits." + THEN + " The second met all limits." + RULE),
    (_went(OK, withdrawn=1), ALONE + " 1 more new model was begun in the same way and withdrawn for a reason outside its results."),
    (_went(COUNT, OK, withdrawn=2), " it met all limits. 2 more new models were begun in the same way and withdrawn for a reason outside their results.")])
def test_how_the_new_models_went_through_these_runs(runs, end):
    assert R.check_runs({"runs": runs, "bars": {"FORMAT": {"replies": 48000}}}) is runs and R.runs_line(runs).endswith(end)


def test_a_record_that_does_not_count_the_runs_is_refused():
    r = _went(COUNT, OK, again=1)
    gate = {"runs": r, "bars": {"FORMAT": {"replies": 48000}}}
    assert R.check_runs(gate) is r
    for bad in (None, {}, r | {"each": 0}, r | {"counting": None}, r | {"counting": True}, r | {"listed": -1}, r | {"replies": 47999}, *({k: v for k, v in r.items() if k != gone} for gone in ("again", "withdrawn", "listed"))):
        with pytest.raises(SystemExit, match="does not say in how many runs"):
            R.check_runs(gate | {"runs": bad})
    for bad in (r | {"course": None}, r | {"course": []}, _went(COUNT, NEAR), _went(OK, listed=1), _went((("ELSE",), ()), OK), r | {"course": [x | {"this": True} for x in r["course"]]}):
        with pytest.raises(SystemExit, match="does not say how the new models went through these runs, or this model missed a limit"):
            R.check_runs(gate | {"runs": bad})


def test_corrected_answers_that_do_not_follow_from_the_image_itself_are_named(x3):
    """A label on a neighbouring slice, and two values that say more than the documents of the dataset: each counted once, also if two trainings used them."""
    x3["corr"] = [{"sample_id": i, "dataset": d, "new": n, "rule": "S stain wording", "evidence": "same source sentence"} for i, d, n in (
        ("ds_by1", *R.SAYS_MORE[0][:2]), ("ds_cc00", R.SAYS_MORE[0][0], "Hoechst"), ("ds_ncsa1", *R.SAYS_MORE[0][:2]), ("ds_by2", *R.SAYS_MORE[1][:2]))]     # ds_ncsa1 was in no later training
    v97 = _data(x3, "v97b", V97, corrected=4)
    v98 = _data(x3, "v98a", V98, corrected=1)
    _, _, (card, _, _), later = _package(x3, _train(x3, "x6", _train(x3, "x5", x3["x3"] / "export", v97), v98, seed=47), [v97, v98])
    assert (later["data"]["near_different"], later["data"]["says_more"]) == (1, {"bbbc038_fluorescence": 1, "cadica_stenosis_grade": 1})
    assert (" or from a label on the image, with three exceptions: in 1 different examples it follows from a label on a neighbouring slice of the same scan, at most 15 slices away; 1 different examples of "
            "`bbbc038_fluorescence` now say Hoechst 33342, although the release names this stain only for part of its images; 1 different examples of `cadica_stenosis_grade` now say iodinated contrast, although "
            "our notes on its paper only say radiocontrast. Changes 1, 3, 4 and 7 used the earlier answers.\n") in card


def test_the_examples_of_shared_images_point_to_the_other_cases():
    """The list in 'Splits' is not complete, so a text with the section on shared patients says where the other cases are; a text without such a list says nothing."""
    d = {"datasets": [{"dataset_id": "cholec80_tool"}]}
    assert M.never_trained_sentence(d, "x", R.MORE_CASES) == M.never_trained_sentence(d, "x") + ' More cases are listed under "Patients shared with validation parts".'
    assert M.never_trained_sentence({"datasets": []}, "x", R.MORE_CASES) == M.never_trained_sentence({"datasets": []}, "x")
    assert R.more_cases({}) == ('Images of the test half of an endoscopy challenge of 2017 are in our training data as well, through two other public datasets (`kvasir_seg` and `hyperkvasir`; details in '
                                'TRAINING_DATA.md). More cases are listed in TRAINING_DATA.md, section "Patients shared with validation parts".')                  # README.md's item of this name lists none
    assert Q.more_cases is R.more_cases and M.never_trained_sentence(d, "x", R.more_cases({})).endswith(f"derived from Cholec80. {R.more_cases({})}")


def test_replies_that_were_cut_off_are_counted_over_all_runs(x3):
    v97 = _data(x3, "v97b", V97)
    x5 = _train(x3, "x5", x3["x3"] / "export", v97)
    trim = _trim(x3, x5, [v97])
    moe = _records(x3, _read_later(x3, x5, trim))
    moe["gate_record"]["bars"]["FORMAT"].update(cut_off={"total": 3}, pass2_cut_off={"a": {"cut": 2, "cut_unparsed": 1}})
    out, _ = _build(x3["root"], dict(x3, exp=trim, moe=moe), card=dict(x3["card"], meta=[x3["root"] / "union.meta.jsonl"]), out=x3["root"] / "p")
    assert ("- Token limit: on our own validation sets, 3 of the model's 48,000 replies (three runs of every set, nine of the counting questions) reached the 4,096-token limit and were cut off: "
            "1 in Pass 1 and 2 in Pass 2 (metadata), of which 1 did not parse.") in (out / "MMBU_EVAL.md").read_text()


def test_the_smaller_vocabulary_is_named_with_its_list_and_what_it_costs(x3):
    v97 = _data(x3, "v97b", V97)
    _, _, (card, data, md), _ = _package(x3, _train(x3, "x5", x3["x3"] / "export", v97), [v97])
    line = next(x for x in card.splitlines() if x.startswith("- Vocabulary: "))
    assert line.startswith(f"- Vocabulary: {V} of the base's {V0} rows were kept.") and "473 of the base's 1,000 tokens of plain English characters (ASCII) were removed, about 47%" in line
    assert ("In a test that left out all texts of a dataset and of its relatives when the rows were ranked, with lists of about 67,000 rows, 0.35% of its items needed a removed row in the "
            "question, the answer or both (0.08% of the question texts, 0.3% of the answer texts; means over groups of related datasets, the higher result of two calculations).") in line and "the words of the public MMBU paper. No text of the public dev set was used" in line
    note = next(x for x in md.splitlines() if x.startswith("- Vocabulary: "))
    assert "2,081,561 different strings" in note and "the 21,560 strings of those three sets give the same tokens" in note and "WordNet" in note


@pytest.mark.parametrize("lam, needle", [
    (0.5, "blend of two of our models: in every weight in which they differ, the released weights are 0.5 x the model of step 10 + 0.5 x the model of step 8."),
    (1.25, "longer step: in every weight in which they differ, the released weights are the model of step 8 + 1.25 x (the model of step 10 - the model of step 8), so further")])
def test_a_blend_of_two_models_is_computed_again(x3, lam, needle):
    v97 = _data(x3, "v97b", V97)
    x3x = x3["x3"] / "export"
    x5 = _train(x3, "x5", x3x, v97)
    _, _, (card, _, md), later = _package(x3, _blend(x3, "x5h", x3x, x5, lam), [v97])
    ch = _changes(card)
    assert len(ch) == 12 and needle.lower() in ch[10].lower() and "the factor was chosen on our own validation sets" in ch[10]
    assert "The model of this step is the uniform average" in ch[9] and later["stages"][-1]["check"]["mixed"] == SCOPE + 2


@pytest.mark.parametrize("lam, needle", [(1.25, "the released weights are the model of step 10 + 1.25 x (the model of step 12 - the model of step 10), so further in the direction of the training"),
                                         (0.4, "the released weights are 0.4 x the model of step 12 + 0.6 x the model of step 10"),
                                         (0.5, "the released weights are the mean of the model of step 10 and the model of step 12 (weight 1/2 each)")])
def test_a_blend_that_starts_from_a_later_model_than_x3(x3, lam, needle):
    v97 = _data(x3, "v97b", V97)
    x5 = _train(x3, "x5", x3["x3"] / "export", v97)
    v98 = _data(x3, "v98a", V98)
    _, _, (card, _, md), later = _package(x3, _blend(x3, "x6b", x5, _train(x3, "x6", x5, v98, seed=47), lam), [v97, v98])
    ch = _changes(card)
    assert len(ch) == 14 and needle in ch[12].replace("The released", "the released") and needle in md.replace("The released", "the released")
    assert [(x["kind"], x["step"], x["from"]) for x in later["stages"]] == [("train", 10, [8]), ("train", 12, [10]), ("blend", 13, [10, 12])]


def test_a_blend_with_the_start_folder_and_a_step_back_to_the_base(x3):
    v97 = _data(x3, "v97b", V97)
    x5 = _train(x3, "x5", x3["x3"] / "export", v97)
    b = _blend(x3, "x5w85", x3["k1"], x5, 0.85)
    _, _, (card, _, _), later = _package(x3, _back(x3, "x5s90", b, 0.9), [v97])
    ch = _changes(card)
    assert "0.85 x the model of step 10 + 0.15 x the model of step 6" in ch[10] and later["stages"][-1]["kind"] == "back"
    assert "0.9 x the model of step 11 + 0.1 x the base model, with the same kept experts" in ch[11] and "The released weights are 0.9" not in ch[11]


def test_a_step_back_after_layers_were_left_out_is_refused(x3):
    """The base model numbers its layers otherwise: the wrong tensors would be compared."""
    v97 = _data(x3, "v97b", V97)
    cut = _cut(x3, "x5l4", _train(x3, "x5", x3["x3"] / "export", v97), [0, 1, 2, 3])
    x = x3["root"] / "models" / "x5l4s90"
    _copy(cut, x, lambda f: f.name != "CUT.txt")
    shutil.copyfile(cut / "model.safetensors", x / "model.safetensors")
    (x / "MIX.txt").write_text(f"x5l4s90 = 0.9 * ({cut}) + 0.10 * Qwen3.6-35B-A3B (same experts) on the trained tensors\n{{}}\n")
    trim = _trim(x3, x, [v97])
    with pytest.raises(SystemExit, match="a step back toward the base after layers were left out"):
        _read_later(x3, x, trim, layers_out=_layer_records(x3))


def test_fewer_layers_change_every_number_that_the_texts_state(x3):
    v97 = _data(x3, "v97b", V97)
    x5 = _train(x3, "x5", x3["x3"] / "export", v97)
    out4 = _cut(x3, "x5l4", x5, [0, 1, 2, 3])
    v98 = _data(x3, "v98a", V98)
    x6 = _train(x3, "x6", out4, v98, seed=47)
    _, rep, (card, data, md), later = _package(x3, x6, [v97, v98], layers_out=_layer_records(x3))
    assert (later["geometry"]["layers"], later["geometry"]["linear"], later["geometry"]["full"]) == (4, 3, 1)
    ch = _changes(card)
    assert ch[10].startswith("  11. Fewer text layers: 4 of the 8 text layers were left out, numbers 0 to 3 (counted from 0), and 4 remain; nothing was trained in this step")
    assert "measured for 3 such groups on 2 of our own training examples that change 9 did not use" in ch[10]
    assert "the model of step 11 was trained further" in ch[11] and len(ch) == 14
    assert "and with 4 of its 8 text layers, for the MMBU Challenge, Track 3." in card and "the language model has 4 of the base's 8 text layers" in card
    assert "The language model has 4 of the base's 8 text layers" in md or "that the language model has 4 of the base's 8 text layers" in md
    assert "- Number of text layers: 4 of 8 were left out (step 11), for fewer active parameters." in card
    assert "`text_config.layer_types` 8 -> 4 entries (the first entries of the same repeating pattern)" in md


def test_fewer_experts_per_token_again(x3):
    """layers/bakek.py's folder: only the reader of MIX.txt and the words are tested, because the toy model has one expert per token already."""
    d = x3["root"] / "k"
    d.mkdir()
    (d / "MIX.txt").write_text("/x/x5 with 3 instead of 4 experts per token, factors 0.812 to 0.951\n{}\n")
    o = R.origin(d)
    assert (o["kind"], o["k"], o["from_k"], o["ends"], o["parents"]) == ("fewer", 3, 4, ["0.812", "0.951"], [Path("/x/x5")])
    s = {"kind": "fewer", "k": 3, "from_k": 4, "ends": ["0.812", "0.951"], "from": [10], "step": 11, "check": {"scaled": 2880, "same": 6706}}
    text = R._stage_words(s, {}, True)[0]
    assert text.startswith("fewer experts per token again: the router now sends each token to 3 experts instead of 4 (`num_experts_per_tok`: 3); nothing was trained")
    assert "all 2,880 down-projection tensors are those of step 10 times their layer's factor, and the other 6,706 tensors are byte-identical" in text


def _touch(d: Path, name: str, by: float = 1) -> None:
    t = _read(d)
    t[name] = (t[name] + by).astype(np.float16)
    _write_st(d / "model.safetensors", t)


FROZEN = "model.language_model.layers.1.mlp.shared_expert.down_proj.weight"
TRAINED = "model.language_model.layers.1.mlp.experts.0.gate_proj.weight"


def _edit(p: Path, **kw) -> None:
    p.write_text(json.dumps({**json.loads(p.read_text()), **kw}))


@pytest.mark.parametrize("change, needle", [
    (lambda c, x5: _touch(x5, TRAINED), "not the average of the snapshots"),
    (lambda c, x5: _touch(x5, FROZEN), "not the average of the snapshots"),
    (lambda c, x5: _touch(x5.parent / "snap" / "checkpoint-60", TRAINED), "not the average of the snapshots"),
    (lambda c, x5: [_touch(x5.parent / "snap" / f"checkpoint-{n}", FROZEN) for n in SNAPS] + [_touch(x5, FROZEN)], "of only the stated weights"),
    (lambda c, x5: _edit(x5 / "average_report.json", snapshots=json.loads((x5 / "average_report.json").read_text())["snapshots"][1:3]), "not every save"),
    (lambda c, x5: _edit(x5.parent / "ckpt" / "v0-1" / "args.json", model="/elsewhere"), "the run started from /elsewhere"),
    (lambda c, x5: _edit(x5.parent / "ckpt" / "v0-1" / "args.json", teacher_model="some/teacher"), "names a distillation teacher"),
    (lambda c, x5: _edit(x5.parent / "ckpt" / "v0-1" / "args.json", trainable_parameters_regex="^model"), "unknown set of trained weights"),
    (lambda c, x5: _edit(x5.parent / "ckpt" / "v0-1" / "args.json", vit_lr=1e-6), "not on its curve"),
    (lambda c, x5: _edit(x5.parent / "snap" / "checkpoint-80" / "trainer_state.json", max_steps=90), "90 planned"),
    (lambda c, x5: (c["root"] / "v97b" / "full.jsonl").write_text("other"), "is not the one of the plan"),
    (lambda c, x5: _edit(c["root"] / "v97b" / "MANIFEST.json", rows=8), "counts other rows"),
    (lambda c, x5: _touch(c["x3"] / "export", TRAINED), "its weights are not those of"),
], ids=["average", "frozen weight", "snapshot", "frozen weight trained", "left out snapshots", "start", "teacher", "scope", "rate", "unfinished", "data", "manifest", "x3"])
def test_records_that_do_not_support_the_training_stop_the_reading(x3, change, needle):
    v97 = _data(x3, "v97b", V97)
    x5 = _train(x3, "x5", x3["x3"] / "export", v97)
    trim = _trim(x3, x5, [v97])
    change(x3, x5)
    with pytest.raises(SystemExit, match=needle):
        _read_later(x3, x5, trim)


def test_the_trim_must_have_read_the_training_files_and_hold_the_models_weights(x3):
    v97 = _data(x3, "v97b", V97)
    x5 = _train(x3, "x5", x3["x3"] / "export", v97)
    with pytest.raises(SystemExit, match="its proofs did not read the training files"):
        _read_later(x3, x5, _trim(x3, x5, [], "a"))
    t = _trim(x3, x5, [v97], "b")
    _touch(t, TRAINED)
    with pytest.raises(SystemExit, match="another type or shape, or not what it should be"):
        _read_later(x3, x5, t)
    with pytest.raises(SystemExit, match="not the proven trim of"):
        _read_later(x3, x5, _trim(x3, x3["x3"] / "export", [v97], "c"))


def test_marker_files_that_came_with_the_source_are_told_from_the_last_tools_own(x3):
    v97 = _data(x3, "v97b", V97)
    x3x = x3["x3"] / "export"
    x5 = _train(x3, "x5", x3x, v97)
    cut = _cut(x3, "l4", _blend(x3, "x5h", x3x, x5, 0.5), [4, 5, 6, 7])
    assert (cut / "MIX.txt").is_file() and R.origin(cut)["kind"] == "cut"
    v98 = _data(x3, "v98a", V98)
    x6 = _train(x3, "x6", cut, v98)
    assert (x6 / "CUT.txt").is_file() and R.origin(x6)["kind"] == "train"
    kinds = [o["kind"] for o in R.walk(x6, {x3x.resolve(): 8, x3["k1"].resolve(): 6}).values()]
    assert kinds == ["root", "train", "blend", "cut", "train"]
    (cut / "CUT.txt").write_text((cut / "CUT.txt").read_text() + "changed\n")
    with pytest.raises(SystemExit, match="it is not the one of the start model"):
        R.origin(x6)


def test_a_mix_record_that_another_blend_overwrote_is_refused(x3):
    """mixg.py links the small files of FT and then writes MIX.txt through the link: a blend of a blend destroys the first one's record."""
    v97 = _data(x3, "v97b", V97)
    x3x = x3["x3"] / "export"
    x5 = _train(x3, "x5", x3x, v97)
    a = _blend(x3, "a", x3x, x5, 0.5)
    b = _blend(x3, "b", x3x, a, 0.5)
    (a / "MIX.txt").write_text((b / "MIX.txt").read_text())
    with pytest.raises(SystemExit, match="it describes another folder"):
        R.walk(b, {x3x.resolve(): 8})


def test_a_model_without_x3_behind_it_and_a_wrong_factor_are_refused(x3):
    v97 = _data(x3, "v97b", V97)
    x5 = _train(x3, "x5", x3["x3"] / "export", v97)
    lone = _train(x3, "lone", x3["k1"], v97)
    with pytest.raises(SystemExit, match="X3 is not among the models it came from"):
        _read_later(x3, lone, _trim(x3, lone, [v97]))
    b = _blend(x3, "b", x3["x3"] / "export", x5, 0.5)
    (b / "MIX.txt").write_text((b / "MIX.txt").read_text().replace(" 0.5 *", " 0.6 *"))
    with pytest.raises(SystemExit, match="not the blend with the factor 0.6"):
        _read_later(x3, b, _trim(x3, b, [v97], "t2"))
    with pytest.raises(SystemExit, match="none of average_report.json"):
        R.origin(x3["exp"])


def test_the_build_takes_only_the_compared_weights_and_the_union_of_the_data(x3):
    v97 = _data(x3, "v97b", V97)
    x5 = _train(x3, "x5", x3["x3"] / "export", v97)
    trim = _trim(x3, x5, [v97])
    later = _read_later(x3, x5, trim)
    built = dict(x3, exp=trim, moe=_records(x3, later))
    card = dict(x3["card"], meta=[x3["root"] / "union.meta.jsonl"])
    for moe, needle in ((dict(built["moe"], keep=x3["moe"]["keep"]), "holds the stages itself"),
                        (dict(built["moe"], gate_record=dict(built["moe"]["gate_record"], run={"safetensors": {"a": "b"}})), "not the own-set record"),
                        (dict(built["moe"], look_record=dict(built["moe"]["look_record"], status="FAILED")), "not the passed look")):
        with pytest.raises(SystemExit, match=needle):
            _build(x3["root"], dict(built, moe=moe), card=card, out=x3["root"] / "bad")
    with pytest.raises(SystemExit, match="--training-meta must be"):
        _build(x3["root"], built, card=x3["card"], out=x3["root"] / "bad")
    _touch(trim, TRAINED)
    with pytest.raises(SystemExit, match="are not those that were compared"):
        _build(x3["root"], built, card=card, out=x3["root"] / "bad")
    assert not (x3["root"] / "bad").exists()
    x3["earlier"].write_text(x3["earlier"].read_text() + "\n")
    with pytest.raises(SystemExit, match="its earlier.json changed"):
        _build(x3["root"], built, card=card, out=x3["root"] / "bad")


def test_before_the_gate_the_texts_keep_only_markers_for_what_the_gate_adds(x3):
    v97 = _data(x3, "v97b", V97)
    x5 = _train(x3, "x5", x3["x3"] / "export", v97)
    trim = _trim(x3, x5, [v97])
    moe = {"later": _read_later(x3, x5, trim)}
    out, _ = _build(x3["root"], dict(x3, exp=trim, moe=moe), card=dict(x3["card"], meta=[x3["root"] / "union.meta.jsonl"]), out=x3["root"] / "p", runtime=None, dev_examples=None)
    card, data, md = ((out / n).read_text() for n in S.TEXT_FILES)
    assert card.count("<<FILL IN AT PACKAGING:") == 2 and "how many candidates were scored on the public dev set" in card and "<<" not in data
    assert "- The deciding comparison: <<FILL IN AT PACKAGING: in how many runs of our own validation sets this model and our previous one were compared" in card
    assert not validate(out, final=True)["ok"] and md.count("<<FILL IN AT PACKAGING:") >= 4


def test_rounding_is_torchs():
    """float64 -> float32 -> the stored type, ties to even; against exact values around ties of BF16."""
    x = np.array([1.0, 1.00390625, 1.01171875, -1.00390625, 0.1, 3.3e-39, 65504.0, 1e-30], np.float64)
    assert np.frombuffer(R.narrow(x, "BF16"), "<u2").tolist() == [0x3F80, 0x3F80, 0x3F82, 0xBF80, 0x3DCD, int(np.array([3.3e-39], np.float32).view(np.uint32)[0] + 0x7FFF >> 16),
                                                              0x4780, int(np.array([1e-30], np.float32).view(np.uint32)[0] + 0x7FFF >> 16)]
    raw = np.array([0x3F81, 0xBF80], "<u2").tobytes()
    assert R.wide(raw, "BF16").tolist() == [1.0078125, -1.0] and R.narrow(R.wide(raw, "BF16"), "BF16") == raw
    assert hashlib.sha256(R.narrow(np.array([0.1]), "F16")).hexdigest() == hashlib.sha256(np.array([0.1], np.float16).tobytes()).hexdigest()
