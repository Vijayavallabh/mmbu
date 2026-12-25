"""The texts of a dense model that was trained further from an earlier one of ours (package/further_training.py), on toy weights with made-up
records laid out as run97.sh, avg97.py and mixg.py write them; CPU only.
- how the weights were made is read from the records: a first training, further trainings with the average of their snapshots, blends;
- README.md, TRAINING_DATA.md and MMBU_EVAL.md name each step, the data of each training and what the tensor-by-tensor checks found;
- records that do not support a sentence stop the build; a trial says so in every text; other models' texts are untouched (their own tests)."""
from __future__ import annotations

import json
import math
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from package import fewer_experts as E
from package import further_training as F
from package import model_card as M
from package import submission as S
from package.validate_submission import validate
from tests.test_model_card import REGISTRY, _tables
from tests.test_submission import _base_for, _export, _mlp_tensors, _read_st, _scope, _write_st

BASE = "Qwen/Qwen3.5-9B"
LAYERS = (0, 1, 2, 3)
EYES = ["model.visual.patch.weight", "model.visual.blocks.0.weight", "model.visual.merger.weight"]
KW = {"num_stable_steps": 0, "num_decay_steps": 38, "min_lr_ratio": 0.5}
FIRST, SECOND, THIRD = {"ds_by": 3, "ds_cc0": 1}, {"ds_by": 5, "ds_cc0": 2, "ds_ncsa": 2, "ds_custom": 2}, {"ds_by": 1, "ds_ncsa": 1}


def _meta(path: Path, counts: dict) -> None:
    """A .meta.jsonl with these rows per entry; the first row is an image-metadata example."""
    rows = [{"sample_id": f"{d}{k}", "dataset_id": d, "task": "x"} for d, n in counts.items() for k in range(n)]
    rows[0]["task"] = "metadata"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _weights(src: Path, dst: Path, change, by=1.0) -> None:
    """A copy of the folder src in which the tensors named in `change` are larger by `by`."""
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file() and "report" not in f.name and f.name != F.MIX:
            shutil.copyfile(f, dst / f.name)
    _write_st(dst / "model.safetensors", {n: (a + np.asarray(by, a.dtype) if n in change else a) for n, a in _read_st(src / "model.safetensors").items()})


def _args(model, data, **kw) -> dict:
    return {"model": str(model), "dataset": [str(data)], "learning_rate": 1e-5, "vit_lr": None, "aligner_lr": None, "warmup_ratio": 0.03, "seed": 42, "data_seed": 42,
            "global_world_size": 3, "num_train_epochs": 2.0, "lr_scheduler_type": "cosine", "lr_scheduler_kwargs": None, "freeze_parameters_ratio": 1,
            "freeze_vit": True, "freeze_aligner": True, "trainable_parameters_regex": M.TRAINABLE_SCOPES["mlp_gate_up"]["pattern"].pattern, **kw}


def _first(tmp: Path) -> dict:
    """The base model and a first training of its MLP gate and up projections, as rc5's."""
    kept = _export(tmp / "plain", extra_tensors={**_mlp_tensors(LAYERS), **{n: np.ones((2, 2), np.float16) for n in EYES}})
    (kept / "export_report.json").unlink()
    base = _base_for(kept, tmp / "base", [])
    run = tmp / "ckpt" / "first"
    _weights(kept, run / "export", _scope(LAYERS))
    v, data = run / "v0-0", tmp / "v1" / "full.jsonl"
    v.mkdir()
    data.parent.mkdir()
    _meta(data.with_suffix(".meta.jsonl"), FIRST)
    (v / "args.json").write_text(json.dumps(_args(BASE, data)))
    steps, warm = 60, math.ceil(60 * 0.03)
    at = [{"step": k, "epoch": k / 30, "learning_rate": 1e-5 * (k / warm if k < warm else 0.5 * (1 + math.cos(math.pi * (k - warm) / (steps - warm))))} for k in (1, 10, 40)]
    (v / "logging.jsonl").write_text(json.dumps({"global_step": steps, "log_history": [*at, {"step": steps, "epoch": 2.0}]}) + "\n")
    return {"base": base, "export": run / "export", "data": [data], "tmp": tmp}


def _again(case: dict, name: str, rows: dict, start: Path | None = None, change=None, **args) -> dict:
    """A further training from `start` with the vision encoder and the projector, and the average of its five snapshots."""
    start, run, data = Path(start or case["export"]), case["tmp"] / "run97" / name, case["tmp"] / name / "full.jsonl"
    data.parent.mkdir()
    _meta(data.with_suffix(".meta.jsonl"), rows)
    v = run / "ckpt" / "v0-0"
    v.mkdir(parents=True)
    a = _args(start, data, **{"vit_lr": 2e-6, "aligner_lr": 1e-5, "lr_scheduler_type": "warmup_stable_decay", "lr_scheduler_kwargs": json.dumps(KW), "max_steps": 80, "seed": 46,
                              "data_seed": 46, "global_world_size": 4, "freeze_vit": False, "freeze_aligner": False,
                              "trainable_parameters_regex": M.TRAINABLE_SCOPES["mlp_gate_up_vision"]["pattern"].pattern, **args})
    (v / "args.json").write_text(json.dumps(a))
    (run / "env.first").write_text(f"# plan\nRUN={name}\nDATA={data}\nDATA_SHA={name}-sha\n")
    snaps = []
    for n in (40, 50, 60, 70, 80):
        d = run / "snap" / f"checkpoint-{n}"
        d.mkdir(parents=True)
        (d / "trainer_state.json").write_text(json.dumps({"global_step": n, "max_steps": 80, "save_steps": 10, "epoch": round(n / 78.5, 3), "log_history": [
            {"step": k, "learning_rate": E.rate(k, a["vit_lr"] or a["learning_rate"], math.ceil(80 * 0.03), KW)} for k in range(1, n + 1, 3)] + [{"step": n, "loss": 1}]}))
        snaps.append(str(d))
    change = [*_scope(LAYERS), *EYES] if change is None else change
    _weights(start, run / "export", change, 0.5)
    n = len(_read_st(start / "model.safetensors"))
    (run / "export" / F.REPORT).write_text(json.dumps({"start": str(start), "snapshots": snaps, "tensors": {"trained mlp": len(change), "frozen other": n - len(change)}}))
    return {**case, "export": run / "export", "data": [*case["data"], data], "run": run, "start": start}


def _mix(case: dict, a: Path, b: Path, lam: float, change=None) -> dict:
    out = case["tmp"] / "models" / "blend"
    _weights(a, out, [*_scope(LAYERS), *EYES] if change is None else change, 0.25)
    (out / F.MIX).write_text(f"blend = {b} + {lam} * ({a} - {b})\n{{'same': 3}}\n")
    return {**case, "export": out}


def _facts(case: dict, rows: list[dict], trial: bool = False) -> dict:
    """What facts.py writes, for these toy files."""
    ts, before = [], set()
    for i, (data, r) in enumerate(zip(case["data"], rows)):
        new = {d: n for d, n in r.items() if d not in rows[0]} if i else {}
        total = sum(r.values())
        ts.append({"number": i + 1, "data": str(data), "sha256": f"{data.parent.name}-sha", "rows": total, "entries": len(r), "metadata": 2 - (i > 0), "rows_per_entry": r,
                   "new_per_entry": new, "new_entry_count": len(new), "origin": {"again": total - sum(new.values()) - 2 * (i == 1), "new_entries": sum(new.values()), "rare": 2 * (i == 1), "unused": 0},
                   "corrected": {"fields": 3 * (i == 1), "rows": 2 * (i == 1), "neighbour_slice": int(i == 1)},
                   "shared": {"rows": 2 * (i < 2), "most": {"entry": "ds_by", "rows": 1} if i < 2 else None}})
        before |= set(r)
    return {"export": str(case["export"].resolve()), "trial": trial, "entries": len(before), "distinct": 1234, "trainings": ts, "neighbour_slices": 15, "shared_checked": {"entries": 3, "rare_rows": 1234, "outside": 21},
            "gap": {"cells": 546, "below": 100, "never": 259, "images": 60, "example": {"label": "aorta", "questions_first": 27606, "about_second": 461}},
            "own": {"since": "2026-12-24", "counted_at": "2026-12-26T09:00:00+01:00", "models_scored": 23, "snapshots_scored": 0, "gap_items": 4619, "gap_entries": 52, "gap_checked": list(range(2, len(ts) + 1))},
            "new_entries": [{"id": d, "licence": "CC BY-NC-SA 4.0", "split": "official training split; holdout by patient", "rows": [r.get(d, 0) for r in rows],
                             "left_out": "1 training id left out"} for d in ("ds_custom", "ds_ncsa")]}


LOOK = {"status": "PASSED", "track": 2, "dev_models": {"scored": 12, "two_versions": 1}}


def _build(case: dict, facts: dict | None, out: Path | None = None, look: dict | None = None, meta=None, records=None, **kw) -> tuple[Path, dict]:
    out = out or case["tmp"] / "pkg"
    if not (case["tmp"] / "tables").exists():
        case["tables"] = _tables(case["tmp"] / "tables")
    inv, led = case.setdefault("tables", (case["tmp"] / "tables" / "inv.csv", case["tmp"] / "tables" / "led.csv"))
    card = {"meta": meta or [p.with_suffix(".meta.jsonl") for p in case["data"]], "inventory": inv, "ledger": led, "registry": REGISTRY}
    rep = S.build(case["export"], out, base=BASE, team_name="T", overrides={"track": 2}, base_dir=case["base"], trainable=kw.pop("trainable", "mlp_gate_up_vision"), card=card,
                  further=None if facts is None else {"facts": facts, "look": look, "records": records}, **kw)
    return out, rep


@pytest.fixture
def f9(tmp_path):
    return _again(_first(tmp_path), "v2", SECOND)


def _texts(out: Path) -> dict[str, str]:
    return {n: (out / n).read_text() for n in S.TEXT_FILES}


def test_a_second_training_with_the_vision_encoder(f9):
    out, rep = _build(f9, _facts(f9, [FIRST, SECOND]), look=LOOK)
    assert rep["ok"], rep["errors"]
    t = _texts(out)
    card = t["README.md"]
    assert ("  1. First training: supervised fine-tuning of only the language model's MLP gate and up projections (the `gate_proj` and `up_proj` weights in each of its 4 "
            "layers, 128 parameters) on 4 examples. 60 steps (2 epochs) on 3 GPUs; the learning rate rose to 1e-5 in a 3% warm-up and then fell along a cosine to 0 (seed 42).") in card
    assert ("  2. Second training: the model of step 1 was trained further on 11 examples, supervised as before and without a distillation teacher. The same projections were "
            "trained and, for the first time, also the vision encoder and the projector, which passes its output to the language model (12 parameters). 80 steps (about 1 "
            "epoch) on 4 GPUs; the learning rate rose to 1e-5 (2e-6 for the vision encoder) in a 3% warm-up, fell along a half cosine to half of that at step 41 and then "
            "stayed there (seed 46). Snapshots of the weights were kept every 10 steps from step 40 on, 5 in all.") in card
    assert ("  3. The released weights are the plain average of these 5 snapshots (weight 1/5 each), without the model of step 1; no snapshot was left out and none was "
            "scored on its own.") in card
    assert "  4. The multi-token-prediction head of the base checkpoint is not included." in card
    assert ("Checked tensor by tensor against the base checkpoint: all 11 tensors that were trained differ from it, and the 8 tensors that were not trained are byte-identical "
            "to it.") in card
    assert "the models trained on the new questions described under Training data and the averages and blends made with them, were compared with each other on our own validation sets only. We had" in card
    assert "we scored 23 model versions of both tracks on our own validation sets, those that we only compared with included (counted on 2026-12-26). These" in card and "added 4,619 held-out questions from 52 dataset entries" in card
    assert "No patient, video or image of these questions is in the data of the second training." in card
    assert ("Over the whole project we scored 12 Track 2 models on this set (checkpoints and averages, this model included), 1 of them on two versions of it, and some of "
            "them before any test on our own validation sets.") in card
    assert "; for the 2 dataset entries that are new since the first training we also looked at how many dev items there are per modality" in card
    for n in ("README.md", "TRAINING_DATA.md"):
        assert "The first training used 4 examples of 2 entries and the second training 11 examples of 4 entries. Together they are 1,234 different examples" in t[n]
        assert "5 examples that the first training had used as well; 4 examples of 2 dataset entries that the first training did not have (named below); 2 new questions" in t[n]
        assert "546 combinations" in t[n] and "259 of them had none" in t[n] and "of the 27,606 questions" in t[n] and "the second training data has 461" in t[n]
        assert ("we checked 3 of the 4 dataset entries, the ones that all but 21 of the 1,234 new questions about rarely asked structures come from. In these entries, 2 examples of the "
                "first training and 2 examples of the second training come from patients, videos or images") in t[n]
        assert "3 answers in 2 image-metadata examples of the second training are more specific" in t[n] and "in 1 of these examples it follows from a label on a" in t[n]
        assert "`ds_ncsa` (CC BY-NC-SA 4.0; official training split; holdout by patient; 2 training examples in the second training; 1 training id left out)" in t[n]
    assert "the 2 image-metadata examples of the first training and the 1 of the second take their answers" in card
    assert re.search(r"^\| .*\(`ds_ncsa`\) \|.*\| 0 \| 2 \(2\) \|$", t["TRAINING_DATA.md"], re.M) and re.search(r"\(`ds_by`\) \|.*\| 3 \| 5 \|$", t["TRAINING_DATA.md"], re.M)
    line = next(x for x in t["MMBU_EVAL.md"].splitlines() if x.startswith("- Weights:"))
    assert "fine-tuned from the base in two trainings (`README.md`, changes 1 to 3)" in line and "8 tensors, 128 parameters) and, in the second training, the vision" in line
    assert "(`model.visual.*`: 3 tensors, 12 parameters)" in line and "Every other weight stayed frozen" in line
    assert not [n for n, x in t.items() if "FILL IN" in x or "TRIAL" in x]
    assert not validate(out)["errors"]


def test_without_the_look_record_a_marker_stays_and_final_validation_fails(f9):
    out, rep = _build(f9, _facts(f9, [FIRST, SECOND]))
    assert rep["ok"] and _texts(out)["README.md"].count("FILL IN AT PACKAGING") == 1
    assert "whole project we scored" not in _texts(out)["README.md"]
    assert not validate(out, final=True)["ok"]


def test_a_third_training_and_the_text_only_rewrite(f9):
    case = _again(f9, "v3", THIRD, start=f9["export"])
    facts = _facts(case, [FIRST, SECOND, THIRD])
    out, rep = _build(case, facts, look=LOOK)
    card = _texts(out)["README.md"]
    assert "  4. Third training: the model of step 3 was trained further on 2 examples" in card
    assert "The same projections, the vision encoder and the projector were trained. 80 steps" in card and "without the model of step 3; no snapshot" in card
    assert "in the data of the second and third trainings." in card and "The third training has none of them." in card
    assert "in three trainings (`README.md`, changes 1 to 5)" in _texts(out)["MMBU_EVAL.md"] and "in the second and third trainings, the vision" in _texts(out)["MMBU_EVAL.md"]
    before = _texts(out)
    _build(case, facts, look=LOOK, text_only=True)
    assert _texts(out) == before
    assert [p["changed"] for p in rep["further"]["checks"]["parents"]] == [11]


@pytest.mark.parametrize("which,lam,said", [
    ("start", 0.85, "The released weights are 85% of the way from the model of step 1 to the model of step 3: each weight is that of the model of step 1 plus 0.85 times the "
                    "change between the two."),
    ("base", 0.9, "The released weights are 90% of the way from the base model to the model of step 3: each weight is that of the base model plus 0.9 times the change between the two."),
    ("start", 1.25, "The released weights are those of the model of step 1 plus 1.25 times the change from it to the model of step 3."),
])
def test_a_blend_of_two_models(f9, which, lam, said):
    b = f9["start"] if which == "start" else f9["base"]
    case = _mix(f9, f9["export"], b, lam)
    out, rep = _build(case, _facts(case, [FIRST, SECOND]), look=LOOK)
    card = _texts(out)["README.md"]
    assert rep["ok"] and "  3. The weights of this step are the plain average of these 5 snapshots" in card and f"  4. {said}" in card
    assert len(rep["further"]["checks"]["parents"]) == 2


@pytest.mark.parametrize("lam,said", [(0.5, "the plain average of the model of step 3 and the model of step 5 (weight 1/2 each)"),
                                      (0.4, "a weighted average of the model of step 5 (weight 0.4) and the model of step 3 (weight 0.6)")])
def test_an_average_of_two_models_from_the_same_start(f9, lam, said):
    other = _again(f9, "v3", THIRD, start=f9["start"])
    case = _mix(other, other["export"], f9["export"], lam)
    card = _texts(_build(case, _facts(case, [FIRST, SECOND, THIRD]), look=LOOK)[0])["README.md"]
    assert "  4. Third training: the model of step 1 was trained further on 2 examples" in card and f"  6. The released weights are {said}." in card


def test_four_trainings_of_which_two_from_the_same_start(f9):
    longer = _again(f9, "v3", THIRD, start=f9["export"])
    other = _again(longer, "v4", THIRD, start=f9["start"])
    case = _mix(other, other["export"], longer["export"], 0.5)
    t = _texts(_build(case, _facts(case, [FIRST, SECOND, THIRD, THIRD]), look=LOOK)[0])
    card = t["README.md"]
    assert "  4. Third training: the model of step 3 was trained further on 2 examples" in card and "  6. Fourth training: the model of step 1 was trained further on 2 examples" in card
    assert "  8. The released weights are the plain average of the model of step 5 and the model of step 7 (weight 1/2 each)." in card
    assert "The third and fourth trainings have none of them." in card and "in the data of the second, third and fourth trainings." in card
    assert "in four trainings (`README.md`, changes 1 to 8)" in t["MMBU_EVAL.md"] and "in the second, third and fourth trainings, the vision" in t["MMBU_EVAL.md"]


def _edit(p: Path, **kw) -> None:
    p.write_text(json.dumps({**json.loads(p.read_text()), **kw}))


@pytest.mark.parametrize("harm,needle", [
    (lambda c, f: _edit(c["run"] / "ckpt/v0-0/args.json", model="/somewhere/else"), "the run began with"),
    (lambda c, f: _edit(c["run"] / "ckpt/v0-0/args.json", teacher_model="/t"), "distillation teacher"),
    (lambda c, f: _edit(c["run"] / "ckpt/v0-0/args.json", trainable_parameters_regex="^model"), "exactly one known set"),
    (lambda c, f: _edit(c["run"] / "ckpt/v0-0/args.json", freeze_vit=True), "switches for the vision encoder"),
    (lambda c, f: _edit(c["run"] / "ckpt/v0-0/args.json", learning_rate=2e-5, vit_lr=None), "not on its curve"),
    (lambda c, f: _edit(c["run"] / "snap/checkpoint-60/trainer_state.json", global_step=59), "holds step 59"),
    (lambda c, f: _edit(c["run"] / "snap/checkpoint-80/trainer_state.json", max_steps=90), "steps were planned"),
    (lambda c, f: _edit(c["export"] / F.REPORT, snapshots=[str(c["run"] / f"snap/checkpoint-{n}") for n in (40, 60, 80)]), "not every save"),
    (lambda c, f: (c["run"] / "snap/checkpoint-50/trainer_state.json").unlink(), "does not exist"),
    (lambda c, f: (c["run"] / "env.first").write_text(f"DATA={c['data'][1]}\nDATA_SHA=another\n"), "the run used the file with sha256 another"),
    (lambda c, f: (c["run"] / "env.first").write_text("DATA=/another\n"), "its data file /another is not"),
    (lambda c, f: f.update(export="/another"), "not about"),
    (lambda c, f: f["trainings"].reverse(), "not about"),
    (lambda c, f: f.update(trial=True), "do not agree on whether this is a trial"),
    (lambda c, f: f["trainings"][1]["origin"].update(again=1), "do not add up"),
    (lambda c, f: f["trainings"][1]["rows_per_entry"].update(ds_by=9), "do not add up"),
    (lambda c, f: _edit(c["export"] / F.REPORT, tensors={"trained mlp": 5, "frozen other": 14}), "counts 5 trained tensors"),
])
def test_records_that_do_not_support_the_texts_stop_the_build(f9, harm, needle):
    facts = _facts(f9, [FIRST, SECOND])
    harm(f9, facts)
    with pytest.raises(SystemExit, match=re.escape(needle)):
        _build(f9, facts)


def test_weights_that_do_not_fit_the_trainings_stop_the_build(tmp_path):
    case = _first(tmp_path)
    with pytest.raises(SystemExit, match="that no training trained|that the recipe does not train"):
        c = _again(case, "v2", SECOND, change=[*_scope(LAYERS), *EYES, "model.language_model.embed_tokens.weight"])
        _build(c, _facts(c, [FIRST, SECOND]))
    with pytest.raises(SystemExit, match="too few tensors differ"):
        c = _again(case, "v4", SECOND, change=_scope(LAYERS))
        _build(c, _facts(c, [FIRST, SECOND]), out=tmp_path / "p2")


def test_what_must_be_given_and_what_is_refused(f9, tmp_path):
    facts = _facts(f9, [FIRST, SECOND])
    with pytest.raises(SystemExit, match="its texts must say how it was trained further"):
        _build(f9, None)
    with pytest.raises(SystemExit, match="--trainable says 'mlp_gate_up'"):
        _build(f9, facts, trainable="mlp_gate_up")
    with pytest.raises(SystemExit, match="give the data files of the trainings, in order"):
        _build(f9, facts, meta=[p.with_suffix(".meta.jsonl") for p in reversed(f9["data"])])
    for bad in ({**LOOK, "status": "FAILED"}, {**LOOK, "track": 3}, {**LOOK, "dev_models": {"scored": 0, "two_versions": 0}}):
        with pytest.raises(SystemExit, match="not the record of a passed look"):
            _build(f9, facts, look=bad)
        shutil.rmtree(tmp_path / "pkg")
    first = {**f9, "export": f9["start"], "data": f9["data"][:1]}
    with pytest.raises(SystemExit, match="a first training alone"):
        _build(first, {**facts, "export": str(first["export"])}, trainable="mlp_gate_up")
    facts["own"]["gap_checked"] = []
    out, _ = _build(f9, facts, look=LOOK)
    assert "the check of each data file" in _texts(out)["README.md"]


def test_copies_of_the_records_stand_in_for_files_that_are_gone(f9, tmp_path):
    """The snapshots are large and may be deleted; the copies made when the model was chosen then speak for them, and a changed file is refused."""
    copies = tmp_path / "copies"
    for p in [*f9["run"].glob("snap/*/trainer_state.json"), *f9["run"].glob("ckpt/v*/args.json"), f9["run"] / "env.first", f9["export"] / F.REPORT]:
        c = copies / p.relative_to("/")
        c.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, c)
    facts = _facts(f9, [FIRST, SECOND])
    one, _ = _build(f9, facts, look=LOOK)
    before = _texts(one)
    shutil.rmtree(f9["run"] / "snap")
    shutil.rmtree(f9["run"] / "ckpt")
    with pytest.raises(SystemExit, match="does not exist|0 args.json"):
        _build(f9, facts, out=tmp_path / "p2", look=LOOK)
    two, rep = _build(f9, facts, out=tmp_path / "p3", look=LOOK, records=copies)
    assert _texts(two) == before and len(rep["further"]["records"]) == 8
    (f9["run"] / "env.first").write_text("DATA=/x\n")
    with pytest.raises(SystemExit, match="not the file that was there when the candidate was chosen"):
        _build(f9, facts, out=tmp_path / "p4", look=LOOK, records=copies)


def test_a_trial_says_so_in_every_text(tmp_path):
    case = _again(_first(tmp_path), "v2", SECOND, change=[])
    _edit(case["export"] / F.REPORT, trial=True)
    out, rep = _build(case, _facts(case, [FIRST, SECOND], trial=True))
    assert rep["ok"] and rep["further"]["trial"] and all(x.count(F.TRIAL) == 1 for x in _texts(out).values())
    assert "8 of the 11 tensors that were trained differ from it (the other 3 still hold the base's values in the stored 16-bit format)" in _texts(out)["README.md"]


def test_metadata_phrase_is_a_list_for_three_trainings():
    ctx = {"facts": {"trainings": [{"metadata": 124_039}, {"metadata": 81_516}, {"metadata": 55_459}]}}
    assert F.metadata_phrase(ctx) == "124,039 image-metadata examples of the first training, the 81,516 of the second and the 55,459 of the third"
    ctx["facts"]["trainings"].pop()
    assert F.metadata_phrase(ctx) == "124,039 image-metadata examples of the first training and the 81,516 of the second"
