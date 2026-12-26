"""The texts of a dense model that was trained further from an earlier one of ours (package/further_training.py), on toy weights with made-up
records laid out as run97.sh, avg97.py and mixg.py write them; CPU only.
- how the weights were made is read from the records: a first training, further trainings with the average of their snapshots, blends;
- README.md, TRAINING_DATA.md and MMBU_EVAL.md name each step, the data of each training and what the tensor-by-tensor checks found;
- the comparison of the new models is told without an accuracy, and the use of the dev set with what the records of the look and of the run for the three examples say;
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
from tests.test_submission_final import _doc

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


BEGAN = {"first": "20261216-100052", "v2": "20261224-213207", "v3": "20261225-050357", "v4": "20261225-092651", "v5": "20261225-123000", "v6": "20261225-161900"}


def _first(tmp: Path) -> dict:
    """The base model and a first training of its MLP gate and up projections, as rc5's."""
    kept = _export(tmp / "plain", extra_tensors={**_mlp_tensors(LAYERS), **{n: np.ones((2, 2), np.float16) for n in EYES}})
    (kept / "export_report.json").unlink()
    base = _base_for(kept, tmp / "base", [])
    run = tmp / "ckpt" / "first"
    _weights(kept, run / "export", _scope(LAYERS))
    v, data = run / f"v0-{BEGAN['first']}", tmp / "v1" / "full.jsonl"
    v.mkdir()
    data.parent.mkdir()
    _meta(data.with_suffix(".meta.jsonl"), FIRST)
    (v / "args.json").write_text(json.dumps(_args(BASE, data)))
    steps, warm = 60, math.ceil(60 * 0.03)
    at = [{"step": k, "epoch": k / 30, "learning_rate": 1e-5 * (k / warm if k < warm else 0.5 * (1 + math.cos(math.pi * (k - warm) / (steps - warm))))} for k in (1, 10, 40)]
    (v / "logging.jsonl").write_text(json.dumps({"global_step": steps, "log_history": [*at, {"step": steps, "epoch": 2.0}]}) + "\n")
    return {"base": base, "export": run / "export", "data": [data], "tmp": tmp}


def _again(case: dict, name: str, rows: dict, start: Path | None = None, change=None, data: Path | None = None, **args) -> dict:
    """A further training from `start` with the vision encoder and the projector, and the average of its five snapshots. data: a file that exists already."""
    start, run = Path(start or case["export"]), case["tmp"] / "run97" / name
    if data is None:
        data = case["tmp"] / name / "full.jsonl"
        data.parent.mkdir()
        _meta(data.with_suffix(".meta.jsonl"), rows)
    v = run / "ckpt" / f"v0-{BEGAN[name]}"
    v.mkdir(parents=True)
    a = _args(start, data, **{"vit_lr": 2e-6, "aligner_lr": 1e-5, "lr_scheduler_type": "warmup_stable_decay", "lr_scheduler_kwargs": json.dumps(KW), "max_steps": 80, "seed": 46,
                              "data_seed": 46, "global_world_size": 4, "freeze_vit": False, "freeze_aligner": False,
                              "trainable_parameters_regex": M.TRAINABLE_SCOPES["mlp_gate_up_vision"]["pattern"].pattern, **args})
    (v / "args.json").write_text(json.dumps(a))
    (run / "env.first").write_text(f"# plan\nRUN={name}\nDATA={data}\nDATA_SHA={data.parent.name}-sha\n")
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


def _mix(case: dict, a: Path, b: Path, lam: float, change=None, name: str = "blend", by: float = 0.25) -> dict:
    """As mixg.py NAME A B LAM makes it: b + lam * (a - b)."""
    out = case["tmp"] / "models" / name
    _weights(a, out, [*_scope(LAYERS), *EYES] if change is None else change, by)
    (out / F.MIX).write_text(f"{name} = {b} + {lam} * ({a} - {b})\n{{'same': 3}}\n")
    return {**case, "export": out}


def _facts(case: dict, rows: list[dict], trial: bool = False) -> dict:
    """What facts.py writes, for these toy files."""
    ts, before = [], set()
    for i, (data, r) in enumerate(zip(case["data"], rows)):
        new = {d: n for d, n in r.items() if d not in rows[0]} if i else {}
        total = sum(r.values())
        ts.append({"number": i + 1, "data": str(data), "sha256": f"{data.parent.name}-sha", "rows": total, "entries": len(r), "metadata": 2 - (i > 0), "rows_per_entry": r, "unused_seen": 0,
                   "new_per_entry": new, "new_entry_count": len(new), "origin": {"again": total - sum(new.values()) - 2 * (i == 1), "new_entries": sum(new.values()), "rare": 2 * (i == 1), "unused": 0, "used": 0},
                   "corrected": {"fields": 3 * (i == 1), "rows": 2 * (i == 1), "body_part": int(i == 1), "stain": 2 * (i == 1)},
                   "shared": {"both": 2 * (i < 2), "by_id": 3 + i, "copies": 4 - i, "known_since": "20261224-213900" if i < 2 else "20261225-120200", "copies_since": "20261225-153000"}})
        before |= set(r)
    return {"export": str(case["export"].resolve()), "trial": trial, "entries": len(before), "distinct": 1234, "trainings": ts, "neighbour_slices": 15, "neighbours": 1,
            "stain_says_more": [{"entry": "bbbc038_fluorescence", "value": "Hoechst 33342", "examples": 2}, {"entry": "cadica_stenosis_grade", "value": "iodinated contrast", "examples": 283}],
            "shared": {"searched": 3, "val_entries": 69, "rare_rows": 1234, "outside": 21, "both": 3, "both_from": [["ds_by", 2], ["ds_cc0", 1]], "empty": [["ds_cc0", 1]], "alike": [["ds_by", 2], ["ds_cc0", 1]], "by_id": 1005, "by_id_entries": 2,
                       "by_id_from": [["LIVECell", 1000], ["OCELOT", 5]], "copies": {"endoscopy": ["ds_custom", "ds_ncsa"], "levels": "3", "examples": 7, "from": [["ds_ncsa", 7]], "challenge": {
                           "name": "Medico, a task of MediaEval 2017", "of": 3958, "sample": 700, "found": 666, "in_training": 327, "images": 1000, "used": 525}},
                       "arcade": {"images": 1000, "stenosis_in_syntax": 71, "syntax_in_stenosis": 18}},
            "by_label": {"body_part": 25, "other": 10}, "former_tests": {},
            "gap": {"cells": 648, "covered": 546, "below": 100, "never": 284, "images": 60, "example": {"label": "aorta", "questions_first": 27606, "about_second": 461}},
            "own": {"since": "2026-12-24", "counted_at": "2026-12-26T09:00:00+01:00", "models_scored": 23, "snapshots_scored": 0, "gap_items": 4619, "gap_entries": 52, "gap_checked": list(range(2, len(ts) + 1))},
            "new_entries": [{"id": d, "licence": "CC BY-NC-SA 4.0", "split": "official training split; holdout by patient", "rows": [r.get(d, 0) for r in rows],
                             "left_out": "1 training id left out"} for d in ("ds_custom", "ds_ncsa")]}


RUNS = {"sets": 6, "each": 3, "counting": 9, "replies": 60954, "cut_off": 0, "again": 0, "withdrawn": 0}
RUNS_OF_LOOK = {"each": 3, "again": 0, "decided_on": "2026-12-25", "examples_begun": 1, "same_examples": True}
LOOK = {"status": "PASSED", "track": 2, "case": "C", "dev_models": {"scored": 12, "two_versions": 1}, "look_runs": RUNS_OF_LOOK}
ASKED = {"rule": "3. Probe: the first 16 pool items of each task type in that order; Pass 1 of all probes as one batch, then Pass 2 as one batch, then every request again one at a time. 4. Stable: the Pass-1 and the Pass-2 "
                 "reply each byte-identical batched and one at a time.", "summary": "a rule summary.", "probe_per_type": 16, "probed": {"items": 64, "by_task_type": {k: 16 for k in "abcd"}},
         "stable": {"items": 35, "by_task_type": {"a": 35}}, "batched_equals_one_at_a_time": {"pass1": "60/64", "pass2": "36/64"}}


def _went(export="/x", *, this=False, E=50.0, eight=6.0, distance=20.0, why="highest", missed=(), made=None, **kw) -> dict:
    """One model of choice.py's record: a new model that went through the deciding runs."""
    return {"this": this, "export": str(export), "made": made or {"kind": "training", "start": "/x"}, "why": why, "missed": list(missed), "E": E, "eight": eight, "distance": distance, **kw}


def _choice(*models, case="C", **kw) -> dict:
    return {"case": case, "decided_on": None, "runs": RUNS, "models": list(models) or [_went(this=True)], "measured_after": 1, "left_out": {"models": 0, "met": 0, "before": []}, "proxy": {"datasets": 10, "counted": 8, "met": True}, **kw}


def _examples(folder: Path, **selection) -> dict:
    """The record of the run for the three examples (eval/harness_replica/sanity/dev_examples.py) for the weights in this folder; selection: what it says otherwise."""
    return _doc(S.weights_sha256(folder), dict(S.YAML_DEFAULTS, team_name="T")) | {"selection": ASKED | selection}


def _build(case: dict, facts: dict | None, out: Path | None = None, look: dict | None = None, meta=None, records=None, choice="with the look", card: dict | None = None, **kw) -> tuple[Path, dict]:
    """With a look also the examples, as pack.sh gives them."""
    out = out or case["tmp"] / "pkg"
    kw = {"dev_examples": _examples(case["export"]) if look else None} | kw
    if not (case["tmp"] / "tables").exists():
        case["tables"] = _tables(case["tmp"] / "tables")
    inv, led = case.setdefault("tables", (case["tmp"] / "tables" / "inv.csv", case["tmp"] / "tables" / "led.csv"))
    card = {"meta": meta or [p.with_suffix(".meta.jsonl") for p in case["data"]], "inventory": inv, "ledger": led, "registry": REGISTRY} | (card or {})
    rep = S.build(case["export"], out, base=BASE, team_name="T", overrides={"track": 2}, base_dir=case["base"], trainable=kw.pop("trainable", "mlp_gate_up_vision"), card=card,
                  further=None if facts is None else {"facts": facts, "look": look, "records": records, "choice": (_choice() if look else None) if choice == "with the look" else choice}, **kw)
    return out, rep


@pytest.fixture
def f9(tmp_path):
    return _again(_first(tmp_path), "v2", SECOND)


SCOPE = "This search covered our own holdout and the validation parts of 69 dataset entries; other validation parts and official test sets were not part of it."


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
    assert "- The choice: the new Track 2 models (called the new models below), that is the models trained on the new questions described under Training data and the averages and blends made with them, were compared with each other on our own validation sets only. We had" in card
    assert ("before we knew the results of any of them, and these limits did not change. Among the models that meet the limits, the one with the highest weighted mean accuracy on these sets goes on to the "
            "public dev set. But if two models tie, the one goes on that changed less from our earlier Track 2 model (the model of step 1). Two models tie if their weighted means "
            "differ by less than 0.3%, or if they differ by less than 1.5 percentage points and the model that is ahead is not also ahead in the plain mean over eight datasets in these sets that we had never trained on "
            "(we have ten; two of them are left out here, in the limit on these datasets and, except for the image metadata, in the weighted mean, because our models answer the questions about them no better than by guessing; over "
            "all ten, this model would have met that limit as well). "
            "We measure a change as the distance between the weights of a model and those of our earlier model (the square root of the summed squared differences). This rule, the list") in card and \
        "and the number of runs behind each number (see the deciding comparison) were changed during this work, after results of some of the models were known.\n- The deciding" in card
    assert ("we scored 23 different models of both tracks on our own validation sets, those that we only compared with included (counted on 2026-12-26; a model counts once, also if it was run "
            "again or with a smaller vocabulary). These") in card and "added 4,619 held-out questions from 52 dataset entries" in card
    assert ("The package of this model and the package of our earlier Track 2 model were each run three times on six of our own validation sets and nine times on the set of counting questions, "
            "with a new start of the engine for every run (60,954 replies of this model in all).") in card and (
                "in advance, and none was left out.\n- The new models in this comparison: this model was the only one that went through these runs. In one run of each new model that we had then, it had the highest "
                "weighted mean.\n- The public dev set: this model was then") in card
    assert ("this model was then scored in three runs on the public MMBU dev set, next to three new runs of our earlier Track 2 model. We had decided on three runs instead of one on 25 December 2026, before "
            "this look. It replaced our earlier Track 2 model because none of the three aggregate dev scores that decide by our rule was lower in the mean over these runs: accuracy, the combined score of accuracy and image metadata, and this combined score without counting questions. The only other run of this package on the dev set came after that, "
            "for the three example items of `MMBU_EVAL.md`, which the Submission Guide asks for: it answered 64 items (the first 16 of each of four task types in a fixed order), each request twice, and a rule fixed in code "
            "picked three whose replies were the same both times. Our earlier Track 2 model had answered the same 64 items for its own examples. No reply of this run was scored, and none was used to choose a model or a "
            "setting. Over the whole") in card and "- The result:" not in card
    assert "Not in this comparison" not in card and rep["further"]["dev_step"] == {"items": 64, "types": 4, "each": 16, "shown": 3}
    assert ("dev-set item was used for training.\n- Other uses of the public dev set, besides the search for copies (see 'Exclusions' under Training data): aggregate statistics of it, without the text of any item, set "
            "defaults for how our training examples and some of our own validation questions are made, among them the image size, the JPEG quality, the look of the boxes and masks drawn on images and the number of answer options. "
            "How the aggregate scores had changed after two earlier additions of datasets informed how large each of the dataset entries that are new since the first training could be. We also used aggregate "
            "scores to find weak areas (again at the start of the last round of our work, from which this model comes), which we then investigated on our own validation sets, and to estimate which further changes were worth trying. The weighted mean with "
            "which we ranked the new models on our own validation sets gives half of its weight to datasets that we never trained on, because we had estimated, with the help of an aggregate dev score, that about half of the benchmark "
            "comes from datasets that are new to our models; none of the new models had been scored on the dev set then. We also checked the format of our replies on the dev set. And many of our training prompts repeat, word for "
            "word, the prompt format that is published on the dev set's card.\n\n## Licence\n") in card
    assert "No patient, video or image of these questions is in the data of the second training." in card
    assert ("Over the whole project we scored 12 Track 2 models on this set (checkpoints and averages, this model included), 1 of them on two versions of it, and some of "
            "them before any test on our own validation sets.") in card
    assert "; for the 2 dataset entries that are new since the first training we also looked at how many dev items there are per modality" in card
    for n in ("README.md", "TRAINING_DATA.md"):
        assert "The first training used 4 examples of 2 entries and the second training 11 examples of 4 entries. Together they are 1,234 different examples" in t[n]
        assert "5 examples that the first training had used as well; 4 examples of 2 dataset entries that the first training did not have (named below); 2 new questions" in t[n]
        assert "648 combinations" in t[n] and "284 of them had none; the second training data has new questions about 546 of the 648. Example: of the 27,606 questions" in t[n]
        assert "the second training data has 461" in t[n] and "had asked about rarely or never in the same type of question" in t[n]
        assert SCOPE in t[n] and "We counted these examples only after the trainings that used them had started. Some of the overlaps we had known before the first training. " in t[n]
        assert "3 answers in 2 image-metadata examples of the second training (1 on the body part, 2 on the stain or contrast agent) differ from our earlier data. The body" in t[n]
        assert ("or from a label on the image, with three exceptions: in 1 different examples it follows from a label on a neighbouring slice of the same scan, at most 15 slices away; 2 different "
                "examples of `bbbc038_fluorescence` now say Hoechst 33342, although the release names this stain only for part of its images; 283 different examples of `cadica_stenosis_grade` now say "
                "iodinated contrast, although our notes on its paper only say radiocontrast. The first training used the earlier answers.") in t[n]
        assert "`ds_ncsa` (CC BY-NC-SA 4.0; official training split; holdout by patient; 2 training examples in the second training; 1 training id left out)" in t[n]
    assert ("the 2 image-metadata examples of the first training and the 1 of the second take their answers from each dataset's documented properties (modality, submodality, specimen, body part, stain, "
            "medical domain) or, for some corrected answers, from a label on the image, using the MMBU paper's metadata terms where it has one; in 25 entries the body part, and in 10 entries another of these "
            "properties, follows from the dataset's own labels of the image; rationales are fixed") in card
    assert "More cases are listed" not in card                                                  # the toy data has none of the approved examples before it
    assert "- New since the first training: 2 dataset entries, from datasets that we had approved before 24 December 2026: `ds_custom`" in card
    assert ("After we had found it on 2026-12-24, we added 4,619 held-out questions from 52 dataset entries to them. Since that day we scored 23 different models of both tracks on our own "
            'validation sets (counted on 2026-12-26). How this model was chosen: README.md, section "How this model was chosen".') in t["TRAINING_DATA.md"]
    assert re.search(r"^\| .*\(`ds_ncsa`\) \|.*\| 0 \| 2 \(2\) \|$", t["TRAINING_DATA.md"], re.M) and re.search(r"\(`ds_by`\) \|.*\| 3 \| 5 \|$", t["TRAINING_DATA.md"], re.M)
    line = next(x for x in t["MMBU_EVAL.md"].splitlines() if x.startswith("- Weights:"))
    assert "fine-tuned from the base in two trainings (`README.md`, changes 1 to 3)" in line and "8 tensors, 128 parameters) and, in the second training, the vision" in line
    assert "(`model.visual.*`: 3 tensors, 12 parameters)" in line and "Every other weight stayed frozen" in line
    assert not [n for n, x in t.items() if "FILL IN" in x or "TRIAL" in x]
    assert not validate(out)["errors"]


def test_the_examples_shared_with_validation_parts(f9):
    """README.md says how we searched, what we found and what we had known; the numbers per training, the datasets and the copies under other names stand in TRAINING_DATA.md."""
    t = _texts(_build(f9, _facts(f9, [FIRST, SECOND]), look=LOOK)[0])
    line = next(x for x in t["README.md"].splitlines() if x.startswith("- Patients shared"))
    assert line == (
        "- Patients shared with validation parts: some training examples show a patient, video, slide, image or other unit that also appears in an official validation part, or in our own holdout, of "
        "the same or a related dataset. In their own dataset all of them are training material (its official training split, an official cross-validation fold that we train on, or data without an "
        "official split). In 3 of the 4 dataset entries we searched by id and by picture and found 3 different examples. In the other 1 entries we searched by id and found 1,005 different examples; a "
        "comparison by picture found 7 more. Some cases may still be missing. " + SCOPE + " We counted these examples only after the trainings that used them had started. Some of the overlaps we had known "
        'before the first training. The numbers for each training, the datasets and what we had known before: [`TRAINING_DATA.md`](TRAINING_DATA.md), section "Patients shared with validation parts".')
    data = t["TRAINING_DATA.md"]
    part = data.split("\n## Patients shared with validation parts\n")[1].split("\n## The dataset entries\n\nHow to read the table:")[0]
    assert part.startswith("\nSome training examples show a patient, video, slide")
    assert ("| Where and how we searched | First training | Second training | Different examples |\n|---|---|---|---|\n"
            "| 3 of the 4 dataset entries, by id and by picture | 2 | 2 | 3 |\n| The other 1 entries, by id | 3 | 4 | 1,005 |\n"
            "| The same 1 entries, by picture (examples that are not in the row above) | 4 | 3 | 7 |\n") in part
    assert ("- First row: the examples are from `ds_by` (2) and `ds_cc0` (1). If one image of a patient, video or scan is the same picture as one that we keep for validation, all examples of this patient, "
            "video or scan are counted; the 1 of `ds_cc0` are of one scan that has only a nearly empty slice in common with a scan that we keep. Some examples of `ds_by` and `ds_cc0` are counted only because one of their images looks "
            "much like one that we keep; they may show another patient. All but 21 of the 1,234 new questions about rarely asked structures come from these 3 entries.") in part
    assert "- Second row: the examples are from 2 entries of LIVECell (1,000) and OCELOT (5)." in part
    assert ("so we compared every training image of these entries with every image that we keep for validation, and counted an example if the two images, laid over each other, differ by less than 3 of 255 "
            "grey levels on average (black borders and the green position picture of some endoscopes left out). Other examples of the same patient or video are not counted here. `ds_custom` and `ds_ncsa` hold many of the same endoscopy images, partly cut in another way; only between these two did we also look for copies with another cut. The "
            "examples are from `ds_ncsa` (7). HyperKvasir has no official validation part, only cross-validation folds: we train on one of its two folds and keep the other one for validation. Some copies may "
            "still be missing.\n") in part
    assert ("- Our images of `kvasir_v2` are the training half of a challenge of 2017 (Medico, a task of MediaEval 2017), and most of them are also in HyperKvasir. Our training data also hold images of the test "
            "half of that challenge: the 1,000 images of `kvasir_seg` are, apart from a few, the polyp images of both halves, so about 500 of them are from the test half, and all 1,000 are in HyperKvasir as well, "
            "half of them in the fold that we train on. We trained on 525 images of `kvasir_seg` and on one of HyperKvasir's two folds. We never downloaded the test half itself, so we cannot count its other images "
            "in HyperKvasir; there are probably many, also in the fold that we train on.\n") in part
    assert ("71 of the 1,000 images in the official training split of `arcade_stenosis` are also in the official validation split of `arcade_syntax`, and 18 the other way round. We did not leave them "
            "out.") in part and "the first two rows" not in part
    assert ("LIVECell's official training and validation images come from the same culture wells. Several dataset entries use the same Cholec80 videos. All images of `kvasir_seg` are copies of HyperKvasir "
            "images. The X-rays of ChestX-Det are from NIH ChestX-ray14. The shared images of ARCADE were known as well.") in part
    assert '- Our own validation sets had been built by the same program rule as the training questions (see "Why the new questions"), so they had hidden the gap.' in data
    assert data.index("Why the new questions: for a question") < data.index("- Our own validation sets had been built")
    facts = _facts(f9, [FIRST, SECOND])
    facts["shared"]["alike"] = []
    assert "looks much like one that we keep" not in "".join(F.shared_section({"facts": facts, "nodes": F.trace(f9["export"], BASE, f9["base"], F.Records())}))


FORMER = {"KiTS19": {"cases": 82, "examples": 1215}, "KNIGHT": {"cases": 86, "examples": 1137}}
KIDNEYS = "former test cases of two earlier kidney CT challenges in the KiTS23 training set (82 cases of KiTS19 and 86 of KNIGHT; KiTS23 released them as training cases)"


def test_former_test_cases_that_kits23_released_as_training_cases(f9):
    """Both texts name them among the images that others use for evaluation, before the videos of Cholec80, with the numbers that facts.py counted; a card without a further training does not."""
    t = _texts(_build(f9, _facts(f9, [FIRST, SECOND]) | {"former_tests": FORMER}, look=LOOK)[0])
    cross = "Some official training sets also contain images that other datasets use for evaluation, and we trained on some of those: "
    line = next(x for x in t["README.md"].splitlines() if x.startswith("- Splits: "))
    assert f"{cross}{KIDNEYS}. Images of the test half of an endoscopy challenge" in line
    assert f'{cross}{KIDNEYS}. More cases are listed under "Patients shared with validation parts".\n' in t["TRAINING_DATA.md"]
    ids = ["isic2018_task1_2", "isic2019", "isic2016_task1_3", "cholec80_phase", "kits23_segmentation"]
    disc = {"datasets": [{"dataset_id": d} for d in ids]}
    said, cholec = M.cross_use_sentence(disc), ", and Cholec80 training videos that are validation videos of other datasets"
    assert said.count(cholec) == 1 and "KiTS" not in said
    assert M.cross_use_sentence({**disc, "former_tests": KIDNEYS}) == said.replace(cholec, f", {KIDNEYS}{cholec}")
    assert M.cross_use_sentence({**disc, "former_tests": ""}) == said


@pytest.mark.parametrize("count", [None, {"KiTS19": FORMER["KiTS19"]}, {**FORMER, "KNIGHT": {"cases": 0, "examples": 0}}, {**FORMER, "KNIGHT": {"cases": 1, "examples": 9}}, {**FORMER, "KNIGHT": {"cases": "86"}},
                                   {**FORMER, "PI-CAI": FORMER["KNIGHT"]}, {"KiTS19": 82, "KNIGHT": 86}, [], 82])
def test_another_count_of_former_test_cases_stops_the_build_before_anything_is_written(f9, count):
    facts = _facts(f9, [FIRST, SECOND])
    if count is None:
        del facts["former_tests"]
    else:
        facts["former_tests"] = count
    with pytest.raises(SystemExit, match="former test cases"):
        _build(f9, facts)
    assert not (f9["tmp"] / "pkg").exists()


def test_the_place_that_names_more_shared_images():
    """After the approved examples, a further trained model's texts point to the bullet or section with more; every other model's sentence stays as it was."""
    disc = {"inseparable": [], "not_applied": [], "datasets": [{"dataset_id": "cholecseg8k"}]}
    said = M.never_trained_sentence(disc, "X")
    assert said.endswith("we trained on some of those: Cholec80 training videos that are validation videos of other datasets derived from Cholec80.")
    assert M.never_trained_sentence(disc, "X", F.MORE_CASES) == said + ' More cases are listed under "Patients shared with validation parts".'
    assert M.never_trained_sentence({**disc, "datasets": []}, "X", F.MORE_CASES) == M.never_trained_sentence({**disc, "datasets": []}, "X")
    assert F.more_cases_card() == ("Images of the test half of an endoscopy challenge of 2017 are in our training data as well, through two other public datasets (`kvasir_seg` and `hyperkvasir`; details in "
                                   'TRAINING_DATA.md). More cases are listed in TRAINING_DATA.md, section "Patients shared with validation parts".')      # README.md lists no other itself


@pytest.mark.parametrize("near,stain,said", [
    (0, 51, "label on the image, with one exception: 51 different examples of `bbbc038_fluorescence` now say Hoechst 33342, although the release names this stain only for part of its images. The first"),
    (232, 51, "label on the image, with two exceptions: in 232 different"),
    (232, 0, "label on the image, with one exception: in 232 different examples it follows from a label on a neighbouring slice of the same scan, at most 15 slices away. The first training"),
    (0, 0, "label on the image. The first training")])
def test_what_the_corrected_answers_do_not_follow_from(f9, near, stain, said):
    facts = _facts(f9, [FIRST, SECOND])
    facts["neighbours"], facts["stain_says_more"][0]["examples"], facts["stain_says_more"][1]["examples"] = near, stain, 0
    assert said in F.corrected_line({"facts": facts})


def test_without_the_look_record_a_marker_stays_and_final_validation_fails(f9):
    out, rep = _build(f9, _facts(f9, [FIRST, SECOND]))
    assert rep["ok"] and _texts(out)["README.md"].count("FILL IN AT PACKAGING") == 2                 # the deciding comparison, and the look
    assert "whole project we scored" not in _texts(out)["README.md"] and rep["further"]["choice"] is None
    _build(f9, _facts(f9, [FIRST, SECOND]), text_only=True, choice={"trial": False, "open": "no result yet"})
    assert _texts(out)["README.md"].count("FILL IN AT PACKAGING") == 2
    rep = _build(f9, _facts(f9, [FIRST, SECOND]), text_only=True, choice=_choice())[1]
    assert _texts(out)["README.md"].count("FILL IN AT PACKAGING") == 1 and "The new models in this comparison: this model" in _texts(out)["README.md"] and rep["further"]["choice"] == "C"
    assert not validate(out, final=True)["ok"]


def test_a_third_training_and_the_text_only_rewrite(f9):
    case = _again(f9, "v3", THIRD, start=f9["export"])
    facts = _facts(case, [FIRST, SECOND, THIRD])
    out, rep = _build(case, facts, look=LOOK)
    card = _texts(out)["README.md"]
    assert "  4. Third training: the model of step 3 was trained further on 2 examples" in card
    assert "The same projections, the vision encoder and the projector were trained. 80 steps" in card and "without the model of step 3; no snapshot" in card
    assert "in the data of the second and third trainings." in card and "| 3 of the 4 dataset entries, by id and by picture | 2 | 2 | 0 | 3 |" in _texts(out)["TRAINING_DATA.md"]
    assert "in three trainings (`README.md`, changes 1 to 5)" in _texts(out)["MMBU_EVAL.md"] and "in the second and third trainings, the vision" in _texts(out)["MMBU_EVAL.md"]
    before = _texts(out)
    _build(case, facts, look=LOOK, text_only=True)
    assert _texts(out) == before
    assert [p["changed"] for p in rep["further"]["checks"]["parents"]] == [11]
    assert "the later training data has new questions about 546 of the 648" in card


@pytest.mark.parametrize("runs,said", [
    ({"again": 1}, "none was left out; 1 run that broke off was made again as a whole."), ({"again": 2}, "; 2 runs that broke off were made again as a whole."),
    ({"each": 2, "counting": 12, "sets": 11}, "each run twice on 11 of our own validation sets and 12 times on the set of counting questions")])
def test_what_the_card_says_about_the_runs_that_decided(runs, said):
    assert said in F.deciding({**RUNS, **runs}, 2)


@pytest.fixture
def three(f9):
    """The three new models of the round as the packages of two of them see them: the second training's model (f9), the one trained once more from it (f10) and the average of f10 and two others (f10cb)."""
    f10 = _again(f9, "v3", THIRD, start=f9["export"])
    f9c = _again(f10, "v4", THIRD, start=f9["start"], data=f10["data"][-1])
    f10c = _again(f9c, "v5", SECOND, start=f9c["export"], data=f9["data"][-1])
    two = _mix(f10c, f10["export"], f10c["export"], 0.5, name="f10f10c")
    f10b = _again(two, "v6", THIRD, start=f9["export"], data=f10["data"][-1])
    cb = _mix(f10b, f10b["export"], two["export"], 1 / 3, name="f10cb", by=0.125)

    def models(this, third=(49.67, 6.88), **more):
        out = [_went(f10["export"], E=50.41, eight=6.25, distance=25.05, made={"kind": "training", "start": str(f9["export"])}),
               _went(cb["export"], E=50.68, eight=6.07, distance=19.0, made={"kind": "average", "of": [str(x["export"]) for x in (f10, f10b, f10c)], "trainings": [2, 2, 2]}),
               _went(f9["export"], E=third[0], eight=third[1], distance=18.76, why="tie", found_before=2, made={"kind": "training", "start": str(f9["start"])}, **more)]
        return [{**m, "this": m["export"] == str(this["export"])} for m in out]
    return f9, cb, models


def _section(case: dict, choice: dict | None, look=None) -> str:
    """README.md's section on the choice, without the build."""
    nodes = F.trace(case["export"], BASE, case["base"], F.Records())
    rows = {str(k): v for k, v in zip(case["data"], [FIRST, SECOND, THIRD])}
    facts = _facts({**case, "data": [Path(n["data"]) for n in F.trainings(nodes)]}, [rows.get(n["data"], THIRD) for n in F.trainings(nodes)])
    return "\n".join(F.choice(2, {"nodes": nodes, "base_dir": str(case["base"].resolve()), "facts": facts, "look": look, "choice": choice, "dev_step": F.dev_step({"selection": ASKED, "examples": [1, 2, 3]})}))


def test_this_model_goes_on_because_it_ties_and_changed_least(three):
    """Case A: the model of the second training, third in the deciding runs; it wins against both others by the rule (the first one ties with it as well)."""
    f9, cb, models = three
    said = _section(f9, _choice(*models(f9), case="A", left_out=_left_out(three)), {**LOOK, "case": "A", "look_runs": {**RUNS_OF_LOOK, "again": 1}})
    assert ("after results of some of the models were known. How we measure a change was written down after the deciding runs of the first model below and before those of the others.\n- The deciding comparison:") in said
    assert ("- The new models in this comparison: three went through the same runs, one after the other, and all of them met the limits.\n"
            "  1. A model that we trained once more, starting from this one. In one run of each new model that we had then, it had the highest weighted mean.\n"
            "  2. The plain average of the first model and two others; each of the three had been trained twice more, starting from our earlier model. In one run of each new model that we had by then, it had the "
            "highest weighted mean.\n"
            "  3. This model. In the single runs it ties with both models before it by our rule and changed less than either. We had overlooked this when we chose the first model; a check of our texts found it "
            "before the runs of the second began.\n"
            "- The result: in the means over these runs the second model has the highest weighted mean. The first model and this model tie with it: they are less than 1.5 points behind, but ahead in the mean over "
            "the eight datasets. Of these three, this model changed least from our earlier model: its distance is 18.76, against 25.05 for the first model and 19.00 for the second model. "
            "So by our rule this model goes on.\n"
            "- Not in this comparison: the other eight new models. All of them met the limits in their single run. By our rule three of them go before this model there, because they tie with it and changed less: a blend of 85% of "
            "this model and 15% of the base model (distance 16.53), the plain average of this model and another model that we had trained once more from our earlier model (13.24), and the plain average of the first model and that "
            "other model (16.11). We had set the blend aside early, because it was not better than this model, and the two averages, because another new model had a higher weighted mean. So we do not know whether one of them would "
            "have gone on by our rule.\n"
            "- The public dev set: this model was then scored in three runs on the public MMBU dev set, next to three new runs of our earlier Track 2 model. We had decided on three runs instead of one on 25 December "
            "2026, before this look. One run that broke off was made again as a whole. None of the other new Track 2 models was scored on it. It replaced our earlier Track 2 model because") in said


def _left_out(three, *names, models=8, met=None, **kw) -> dict:
    """The new models that did not go through the deciding runs: how many, and those that go before the package's model in the single runs (all three of the real ones if no name is given)."""
    f9, cb, _ = three
    f10, f9c = (str(f9["tmp"] / f"run97/{v}/export") for v in ("v3", "v4"))
    average = lambda n, x, d: {"name": n, "export": f"/gone/{n}", "made": {"kind": "average", "of": [x, "/another"], "starts": {x: "/x", "/another": str(f9["start"])}}, "distance": d, "ties": True, "because": "higher"}  # noqa: E731
    known = {"f9s85": {"name": "f9s85", "export": "/gone/f9s85", "made": {"kind": "blend", "of": str(f9["export"]), "weight": 0.85}, "distance": 16.53, "ties": True, "because": "worse"},
             "f9f9c": average("f9f9c", str(f9["export"]), 13.24), "f10f9c": average("f10f9c", f10, 16.11)}
    return {"models": models, "met": models if met is None else met, "before": [{**known[n], **kw} for n in names or known]}


CIRCLE = (49.6, 6.19)                                                              # the third model against (50.41, 6.25) and (50.68, 6.07): it ties with the second only, and the first is ahead of it


@pytest.mark.parametrize("which,case,first,least,chose", [(0, "A", "the first model", "this model", "We chose this model, the one of the three that changed least from our earlier model, on"),
                                                          (1, "B", "the model of step 5", "the model of step 3", "We chose this model, the one with the highest weighted mean, on")])
def test_three_models_that_form_a_circle(three, which, case, first, least, chose):
    """The rule is about two models: the third goes before the second (a tie, and it changed less), the second before the first (the same), and the first before the third (ahead in both means)."""
    this = three[which]
    ms = three[2](this, CIRCLE)
    assert F.outcome(ms)[2] is None and F.cases(ms) == {None, case}
    said = _section(this, _choice(*ms, case=case, decided_on="2026-12-26"), {**LOOK, "case": case})
    assert (f"But {first} does not tie with {least}: it is ahead in both means. So none of the three wins against both others, and our rule, which is "
            f"about two models, does not say which one goes on then. {chose} 26 December 2026, before any of the new Track 2 models was scored on the public dev set.\n- The public dev set:") in said
    assert "exception" not in said and "goes on.\n" not in said
    waits = _section(this, _choice(*ms, case=None))
    assert waits.count("FILL IN AT PACKAGING") == 2 and "goes on then. <<FILL IN AT PACKAGING: the decision for this model before the look (the decision file); without it another model goes on, and this" in waits
    for bad in ({"case": case}, {"case": None, "decided_on": "2026-12-26"}, {"case": "C"}, {"case": "AB".replace(case, ""), "decided_on": "2026-12-26"}):
        with pytest.raises(SystemExit, match="by the records it is"):
            _section(this, _choice(*ms, **bad))


def test_an_exception_to_the_rule_is_told(three):
    """Case B: the average has the highest mean, the model of the second training wins against both others by the rule, and the average went on all the same."""
    f9, cb, models = three
    said = _section(cb, _choice(*models(cb), case="B", decided_on="2026-12-26"), {**LOOK, "case": "B"})
    assert ("  1. The model of step 5. In one run of each new model that we had then, it had the highest weighted mean.\n"
            "  2. This model. In one run of each new model that we had by then, it had the highest weighted mean.\n"
            "  3. The model of step 3. In the single runs it ties with both models before it by our rule and changed less than either. We had overlooked this") in said
    assert ("- The result: in the means over these runs this model has the highest weighted mean. The model of step 5 and the model of step 3 tie with it: they are less than 1.5 points behind, but ahead in the mean over "
            "the eight datasets. Of these three, the model of step 3 changed least from our earlier model: its distance is 18.76, against 25.05 for the model of step 5 and 19.00 for "
            "this model. So by our rule the model of step 3 would go on. We made an exception and went on with this model, the one with the highest weighted mean. We decided this on 26 December 2026, before any of "
            "the new Track 2 models was scored on the public dev set.\n- The public dev set:") in said
    waits = _section(cb, _choice(*models(cb), case=None))
    assert waits.count("FILL IN AT PACKAGING") == 2 and "would go on. <<FILL IN AT PACKAGING: the decision for this model before the look (the decision file); without it another model" in waits


@pytest.mark.parametrize("third,more,said", [
    ((49.15, 6.88), {}, "The model of step 3 does not tie with it: it is 1.5 points or more behind. Of these two, this model changed less from our earlier model: its distance is 19.00, against 25.05 for the model of step 5. So"),
    ((49.67, 5.96), {}, "The model of step 3 does not tie with it: it is behind in both means. Of these two, this model changed less"),
    ((49.67, 6.88), {"missed": ["COUNTING"]}, "this model has the highest weighted mean of those that met the limits. The model of step 5 ties with it: it is less than 1.5 points behind, but ahead in the mean over")])
def test_this_model_goes_on_with_the_highest_mean(three, third, more, said):
    """Case C: the average has the highest mean, and the model of the second training does not tie with it, or missed a limit."""
    f9, cb, models = three
    text = _section(cb, _choice(*models(cb, third, **more)), LOOK)
    assert said in text and "So by our rule this model goes on.\n- The public dev set:" in text and "exception" not in text
    assert ("before the runs of the second began. It missed the limit on counting questions.\n" in text and "one after the other.\n  1. The" in text) is bool(more)


def test_a_fourth_model_and_a_tie_within_a_part_of_a_percent(three):
    f9, cb, models = three
    ms = [*models(f9), _went("/blend", E=49.6, eight=6.9, distance=16.5, why="tie", found_before=4, made={"kind": "blend", "of": str(f9["export"]), "weight": 0.85})]
    assert "None of the other" not in _section(f9, _choice(*ms[:3], case="A"))                     # the look is not taken yet
    with pytest.raises(SystemExit, match="by the records it is no case"):
        _section(f9, _choice(*ms, case="A"))
    last = [{**m, "this": m is ms[3]} for m in ms]
    mix = _mix(f9, f9["export"], f9["base"], 0.85)
    text = _section(mix, _choice(*last, case="A"))
    assert ("  4. This model. In the single runs it ties with all models before it by our rule and changed less than any of them. We had overlooked this when we chose the first model; a later check of our texts found "
            "it.") in text and "  3. The model of step 3. In the single runs it ties with both models before it" in text
    assert "Of these four, this model changed least from our earlier model: its distance is 16.50, against 25.05 for the first model, 19.00 for the second model and 18.76 for the model of step 3. So by our" in text
    near = _choice(_went("/a", E=50.0, eight=6.0, distance=25.0, made={"kind": "training", "start": str(f9["export"])}), _went(this=True, E=50.1, eight=6.5, distance=19.0))
    assert "The first model ties with it: it is less than 0.3% behind. Of these two, this model changed less from our earlier model" in _section(f9, near)


def test_the_two_datasets_that_do_not_count(f9):
    assert "over all ten, this model would have missed that limit). We measure" in _section(f9, _choice(proxy={"datasets": 10, "counted": 8, "met": False}))
    assert "that we had never trained on. We measure" in _section(f9, None)                                                # no record yet
    for x in (None, {"datasets": 9, "counted": 8, "met": True}, {"datasets": 10, "counted": 8, "met": None}):
        with pytest.raises(SystemExit, match="eight of ten datasets"):
            _section(f9, _choice(proxy=x))


def test_the_card_prints_no_accuracy(three):
    """docs/compliance.md, section 10: no difference that we measured on our own sets, only the limits of the rule (0.3%, 1.5 points) and the distances of the weights."""
    f9, cb, models = three
    for this, case, kw in ((f9, "A", {}), (cb, "B", {"decided_on": "2026-12-26"})):
        said = _section(this, _choice(*models(this, CIRCLE), case=case, decided_on="2026-12-26", left_out=_left_out(three, *(() if this is f9 else ("f9s85",)))), {**LOOK, "case": case})
        assert set(re.findall(r"\d+\.\d+(?:%| percentage points| points)?", said)) == {"0.3%", "1.5 percentage points", "1.5 points", "18.76", "19.00", "25.05", "16.53"} | ({"13.24", "16.11"} if this is f9 else set())


def test_the_new_models_that_were_not_in_the_comparison(three):
    """Told with their number, and by name only if they go before this package's model by the rule in the single runs."""
    f9, cb, models = three
    said = _section(cb, _choice(*models(cb, CIRCLE), case="B", decided_on="2026-12-25", left_out=_left_out(three, "f9s85")))
    assert ("\n- Not in this comparison: the other eight new models. All of them met the limits in their single run. By our rule one of them could have gone before this model: a blend of 85% of the model of step 3 and 15% of the "
            "base model. We had set it aside early, because it was not better than the model of step 3. In its single run it tied with the best model there, and it changed less than all models above (distance 16.53). So we do not "
            "know whether it would have gone on by our rule.\n- The public dev set: <<FILL IN AT PACKAGING: ") in said
    ctx = {"nodes": F.trace(cb["export"], BASE, cb["base"], F.Records()), "base_dir": str(cb["base"].resolve())}
    left = lambda *names, **kw: "".join(F.left_out(ctx, _choice(*models(cb, CIRCLE), left_out=_left_out(three, *names, **kw))))  # noqa: E731
    none = lambda n, met: "".join(F.left_out({}, _choice(left_out={"models": n, "met": met, "before": []})))  # noqa: E731
    assert none(0, 0) == "" and none(3, 3) == "- Not in this comparison: the other three new models. All of them met the limits in their single run. By our rule none of them goes before this model there."
    assert "seven new models. Five of them met the limits in their single run, the others did not. By our" in none(7, 5) and none(1, 0) == "- Not in this comparison: one other new model. It missed a limit in its single run."
    assert left("f9f9c", "f10f9c", models=7) == (
        "- Not in this comparison: the other seven new models. All of them met the limits in their single run. By our rule two of them go before this model there, because they tie with it and changed less: the plain average of the "
        "model of step 3 and another model that we had trained once more from our earlier model (distance 13.24), and the plain average of the model of step 5 and that other model (16.11). We had set them aside, because another new "
        "model had a higher weighted mean. So we do not know whether one of them would have gone on by our rule.")
    alone = left("f9s85", models=1, distance=18.9, ties=False)
    assert "one other new model. It met the limits in its single run. By our rule it could have gone before this model: a blend" in alone and "it tied with this model, and it changed less than this model (distance 18.90)" in alone


@pytest.mark.parametrize("harm,needle", [
    (lambda x: x.update(before=x["before"][:1], models=0, met=0), "does not say which new models did not go"), (lambda x: x.pop("met"), "does not say which new models did not go"),
    (lambda x: x["before"][0].update(distance=18.8), "does not say which new models did not go"), (lambda x: x["before"][0].update(because="old"), "does not say which new models did not go"),
    (lambda x: x["before"][1]["made"].update(starts={"/another": "/y"}), "no words for a model that a left-out average holds"), (lambda x: x["before"][1]["made"].update(of=["/another"]), "no words for how"),
    (lambda x: x["before"][2]["made"].update(of=["/a third one", "/b"]), "no words for a model that a left-out average holds"), (lambda x: x["before"][1].update(because="worse"), "no words for why these new models")])
def test_left_out_models_that_the_card_has_no_words_for(three, harm, needle):
    f9, _, models = three
    out = json.loads(json.dumps(_left_out(three)))
    harm(out)
    with pytest.raises(SystemExit, match=needle):
        _section(f9, _choice(*models(f9), case="A", left_out=out))


@pytest.mark.parametrize("harm,needle", [
    (lambda c: c.update(runs=None), "does not say in how many runs"), (lambda c: c.update(runs={**RUNS, "replies": 0}), "does not say in how many runs"), (lambda c: c.update(runs={**RUNS, "each": 3.0}), "does not say in how many runs"),
    (lambda c: c.update(runs={k: v for k, v in RUNS.items() if k != "withdrawn"}), "does not say in how many runs"), (lambda c: c.update(models=[]), "does not say how the new models went"),
    (lambda c: c["models"][2].update(this=False), "does not say how the new models went"), (lambda c: c["models"][2].update(missed=["COUNTING"]), "this model missed a limit"),
    (lambda c: c["models"][0].update(missed=["COUNTS"]), "does not say how the new models went"), (lambda c: c["models"][0].update(why="tie", found_before=1), "does not say how the new models went"),
    (lambda c: c["models"][2].pop("found_before"), "does not say how the new models went"), (lambda c: c["models"][1].update(distance=None), "does not say how the new models went"),
    (lambda c: c.update(case="C"), "by the records it is A"), (lambda c: c.update(case="B", decided_on="2026-12-26"), "by the records it is A"), (lambda c: c.update(decided_on="2026-12-26"), "by the records it is A"),
    (lambda c: c["models"][2].update(eight=5.0), "by the records it is no case"), (lambda c: c["models"][2].update(distance=30.0), "by the records it is no case"),
    (lambda c: c["models"][1].update(made={"kind": "average", "of": ["/a", "/b"], "trainings": [2, 2]}), "no words for how"), (lambda c: c.update(measured_after=0), "no words for this")])
def test_a_record_of_the_choice_that_does_not_fit_stops_the_build(three, harm, needle):
    f9, _, models = three
    c = json.loads(json.dumps(_choice(*models(f9), case="A")))
    harm(c)
    with pytest.raises(SystemExit, match=needle):
        _section(f9, c)


@pytest.mark.parametrize("runs", [None, {}, {**RUNS_OF_LOOK, "each": 1}, {**RUNS_OF_LOOK, "again": -1}, {**RUNS_OF_LOOK, "decided_on": None}, {**RUNS_OF_LOOK, "examples_begun": None}, {**RUNS_OF_LOOK, "examples_begun": -1},
                                  {k: v for k, v in RUNS_OF_LOOK.items() if k != "examples_begun"}, {**RUNS_OF_LOOK, "same_examples": "yes"}, {k: v for k, v in RUNS_OF_LOOK.items() if k != "same_examples"}])
def test_a_look_record_without_its_runs_stops_the_build(f9, runs):
    with pytest.raises(SystemExit, match="does not say in how many runs both models"):
        _section(f9, _choice(), {**LOOK, "look_runs": runs})


def test_what_the_run_for_the_examples_asked_comes_from_its_record(f9):
    """The numbers are read from dev_examples.json; without it the place stays open; a run that broke off and was made again is told."""
    facts, fewer = _facts(f9, [FIRST, SECOND]), dict(probe_per_type=8, probed={"items": 24, "by_task_type": {k: 8 for k in "abc"}}, batched_equals_one_at_a_time={"pass1": "20/24", "pass2": "9/24"}, rule=ASKED["rule"].replace("16", "8"))
    out, rep = _build(f9, facts, look={**LOOK, "look_runs": {**RUNS_OF_LOOK, "examples_begun": 2, "same_examples": False}}, dev_examples=_examples(f9["export"], **fewer))
    card = _texts(out)["README.md"]
    assert ("it answered 24 items (the first 8 of each of three task types in a fixed order), each request twice, and a rule fixed in code picked three whose replies were the same both times. This run was begun twice, because it "
            "broke off once. No reply of this run was scored") in card and rep["further"]["dev_step"] == {"items": 24, "types": 3, "each": 8, "shown": 3}
    assert "Its lead was far smaller" not in card                              # said only if the look's record says so
    _build(f9, facts, look={**LOOK, "small_lead": True}, text_only=True)
    assert ("this combined score without counting questions. Its lead was far smaller than the spread between the three runs of our earlier model: the dev set shows no real difference between the two. "
            "The only other run of this package on the dev set") in _texts(out)["README.md"]
    _build(f9, facts, look=LOOK, dev_examples=None, text_only=True)
    card = _texts(out)["README.md"]
    assert "and this combined score without counting questions. <<FILL IN AT PACKAGING: what the run for the three example items of MMBU_EVAL.md asked this package on the dev set (--dev-examples)>>. Over the whole" in card
    assert card.count("FILL IN AT PACKAGING") == 1 and not validate(out, final=True)["ok"]
    with pytest.raises(SystemExit, match="does not count the run that made them"):
        _build(f9, facts, look={**LOOK, "look_runs": {**RUNS_OF_LOOK, "examples_begun": 0}}, text_only=True)
    with pytest.raises(SystemExit, match="does not count the run that made them"):
        _build(f9, facts, look={**LOOK, "look_runs": {**RUNS_OF_LOOK, "same_examples": None}}, text_only=True)


@pytest.mark.parametrize("change", [{"probed": {"items": 65, "by_task_type": {k: 16 for k in "abcd"}}}, {"probed": {"items": 64, "by_task_type": {"a": 20, "b": 12, "c": 16, "d": 16}}}, {"probe_per_type": 15}, {"stable": {"items": 2}},
                                    {"probed": {"items": 64}}, {"batched_equals_one_at_a_time": {"pass1": "60/64"}}, {"batched_equals_one_at_a_time": {"pass1": "60/64", "pass2": "2/3"}},
                                    {"rule": ASKED["rule"].replace("then every request again one at a time", "")}, {"rule": ASKED["rule"].replace("16", "20")}])
def test_another_run_for_the_examples_than_the_card_describes_is_refused(f9, change):
    with pytest.raises(SystemExit, match="--dev-examples: the card says that the package was asked the same number"):
        _build(f9, _facts(f9, [FIRST, SECOND]), look=LOOK, dev_examples=_examples(f9["export"], **change))
    with pytest.raises(SystemExit, match="--dev-examples: the record does not say what the package was asked"):
        F.dev_step({"selection": {"rule": "rule"}, "examples": [1, 2, 3]})


def test_word_only_with_the_words_of_the_user(f9, monkeypatch):
    """WORD's page names GPL-3.0 and limits the data to research: the card names it next to the GPL data only with the user's recorded decision (package.submission --word-licence)."""
    monkeypatch.setattr(M, "WORD", "ds_by")                                               # an entry of the toy data stands for it
    facts, yes = _facts(f9, [FIRST, SECOND]), {"approved": True, "at": "2026-12-25T21:00:00+01:00", "words": "yes, name it"}
    without = _texts(_build(f9, facts, look=LOOK)[0])
    named = _texts(_build(f9, facts, look=LOOK, out=f9["tmp"] / "word", card={"word_licence": yes})[0])
    new = [x for x in named["README.md"].split("\n") if x not in without["README.md"].split("\n")]
    assert len(new) == 1 and "one dataset whose page names GPL-3.0 and also limits the data to research (`word_organs`) were used for training. " in new[0] and "copyleft" in new[0].split(":")[0].lower() and "GPL licence" in new[0]
    assert "word_organs" not in "".join(without.values()) + named["TRAINING_DATA.md"] and named["TRAINING_DATA.md"] == without["TRAINING_DATA.md"]
    for wrong in ({}, yes | {"approved": "yes"}, yes | {"at": "2026-12-25T21:00:00"}, yes | {"at": "2099-01-01T00:00:00+01:00"}, yes | {"words": " "}):
        with pytest.raises(SystemExit, match="--word-licence needs approved: true"):
            M.word_decision(wrong)


def test_corrections_for_readers_replace_whole_texts_only(f9):
    """package.submission --reader-fixes: names, split phrases and attributions of the data list, a section for its end, and the split of a new entry wherever it is named; the records keep their texts."""
    facts = _facts(f9, [FIRST, SECOND])
    before = _texts(_build(f9, facts, look=LOOK)[0])
    data = before["TRAINING_DATA.md"]
    row = next(x for x in data.split("\n") if x.startswith("| ") and " (`ds_by`) | " in x).split(" | ")
    credit = next(x for x in data.split("\n") if x.startswith("- `ds_by`: ")).removeprefix("- `ds_by`: ")
    name, split = row[0].removeprefix("| ").removesuffix(" (`ds_by`)"), row[3]
    later = next(x for x in data.split("\n") if x.startswith("| ") and " (`ds_ncsa`) | " in x).split(" | ")[3]                 # a new entry: its split stands in the table, in README.md and in a list
    facts["new_entries"][1]["split"] = later
    before = _texts(_build(f9, facts, look=LOOK, text_only=True)[0])
    data = before["TRAINING_DATA.md"]
    doc = {"entries": {"ds_by": {"name": {"old": name, "new": "A clearer name"}, "split": {"old": split, "new": "official training split; holdout by slide"}, "attribution": {"old": credit, "new": "A credit"}},
                       "ds_ncsa": {"split": {"old": later, "new": "a clearer split"}}}, "sections": ["## Pages of the images\n\n000001 000002\n"]}
    fixed = _texts(_build(f9, facts, look=LOOK, out=f9["tmp"] / "fixed", card={"reader_fixes": doc})[0])
    want = data.replace(f"| {name} (`ds_by`)", "| A clearer name (`ds_by`)").replace(" | ".join(row[1:4]), " | ".join([*row[1:3], "official training split; holdout by slide"]), 1).replace(f"- `ds_by`: {credit}", "- `ds_by`: A credit")
    rows = want.split("\n")
    rows = [x.replace(later, "a clearer split") if "`ds_ncsa`" in x else x for x in rows]
    assert fixed["TRAINING_DATA.md"] == "\n".join(rows) + "\n## Pages of the images\n\n000001 000002\n" and "`ds_ncsa` (CC BY-NC-SA 4.0; a clearer split; 2 training" in fixed["TRAINING_DATA.md"]
    changed = [(a, b) for a, b in zip(before["README.md"].split("\n"), fixed["README.md"].split("\n"), strict=True) if a != b]
    assert len(changed) == 1 and changed[0][0].startswith("- New since the first training: ") and changed[0][1] == changed[0][0].replace(f"`ds_ncsa` (CC BY-NC-SA 4.0; {later};", "`ds_ncsa` (CC BY-NC-SA 4.0; a clearer split;")
    e = doc["entries"]["ds_by"]
    for wrong, why in (({"ds_by": e | {"name": {"old": "another", "new": "x"}}}, "its name is not the text"), ({"ds_by": {"licence": {"old": "a", "new": "b"}}}, "licence is not a text of the list that may be corrected"),
                       ({"ds_none": e}, "not in the training data"), ({"ds_by": {"attribution": {"old": credit, "new": " "}}}, "its attribution is not the text")):
        with pytest.raises(SystemExit, match=why):
            _build(f9, facts, look=LOOK, text_only=True, card={"reader_fixes": {"entries": wrong, "sections": []}})
    with pytest.raises(SystemExit, match="a section without a heading"):
        _build(f9, facts, look=LOOK, text_only=True, card={"reader_fixes": {"entries": {}, "sections": ["no heading"]}})
    facts["new_entries"][1]["split"] = "another split"
    with pytest.raises(SystemExit, match="the split of this new entry in the facts"):
        _build(f9, facts, look=LOOK, text_only=True, card={"reader_fixes": doc})


def test_a_look_needs_the_decision_behind_it(three):
    f9, cb, models = three
    for choice, case in ((None, "A"), (_choice(*models(f9), case="A"), "C"), (_choice(*models(f9), case="A"), None)):
        with pytest.raises(SystemExit, match="does not say why it went there"):
            _section(f9, choice, {**LOOK, "case": case})
    with pytest.raises(SystemExit, match="does not say why it went there"):
        _section(cb, _choice(*models(cb), case=None), {**LOOK, "case": None})


@pytest.mark.parametrize("gone,said", [(1, " One other new model was taken out of this comparison before its result was known."), (2, " Two other new models were taken out of this comparison before their result was known.")])
def test_models_that_were_taken_out_before_a_result(f9, gone, said):
    assert f"highest weighted mean.{said}\n" in _section(f9, _choice(runs={**RUNS, "withdrawn": gone}))


def test_trainings_that_began_when_a_part_was_counted():
    """README.md speaks of all examples, TRAINING_DATA.md of the rows of its table."""
    say = F._counted_when
    assert say("these examples", "24 and 25 December 2026", [4, 5], "most") == ("We counted these examples only on 24 and 25 December 2026, most of them before the fifth and sixth trainings started; "
                                                                                "these trainings used them too.")
    assert say("those of the third row", "25 December 2026", [5], "a part") == "We counted those of the third row only on 25 December 2026, a part of them before the sixth training started; it used them too."
    assert say("the examples of the first two rows", "24 and 25 December 2026", [4]) == ("We counted the examples of the first two rows only on 24 and 25 December 2026; the fifth training started after that "
                                                                                         "and used them too.")


def test_images_that_another_entry_had_used_and_lists_without_an_entry(f9):
    facts = _facts(f9, [FIRST, SECOND])
    facts["trainings"][1].update(origin={"again": 4, "new_entries": 4, "rare": 0, "unused": 2, "used": 1}, unused_seen=1)
    t = _texts(_build(f9, facts, look=LOOK)[0])
    for n in ("README.md", "TRAINING_DATA.md"):
        assert ("; 2 new questions on training images that the same dataset entry had not used before (for at least 1 of them, another entry had used the same source image); 1 more new questions "
                "on training images that the same dataset entry had used before.") in t[n]
    row = {"dataset_id": "a", "split": f"official training split; no holdout; {M.EXCLUSION}", "excluded": True}
    assert F.empty_lists({"datasets": [row, {**row, "dataset_id": "b", "split": "no official split"}]}) == ""
    assert F.empty_lists({"datasets": [row, {**row, "dataset_id": "c", "excluded": False}]}) == " For `c` the list is empty, so nothing was removed."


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


@pytest.mark.parametrize("lam,said", [
    (0.5, "the plain average of the model of step 3 and the model of step 5 (weight 1/2 each); these two models were trained separately, neither from the other"),
    (0.4, "a weighted average of the model of step 3 (weight 0.4) and the model of step 5 (weight 0.6)")])
def test_an_average_of_two_models_from_the_same_start(f9, lam, said):
    """mixg.py is called with the older model first, so that MIX.txt names the younger one first; the texts keep the order in time."""
    other = _again(f9, "v3", THIRD, start=f9["start"])
    case = _mix(other, f9["export"], other["export"], lam)
    card = _texts(_build(case, _facts(case, [FIRST, SECOND, THIRD]), look=LOOK)[0])["README.md"]
    assert "  2. Second training: the model of step 1 was trained further on 11 examples" in card
    assert "  4. Third training: the model of step 1 was trained further on 2 examples" in card and f"  6. The released weights are {said}." in card


def test_the_trainings_are_told_in_the_order_in_which_they_began(f9):
    """The model that began later was continued; its second training began before the other one was continued."""
    other = _again(f9, "v3", THIRD, start=f9["start"])
    longer = _again(other, "v4", THIRD, start=f9["export"])
    case = _mix(longer, longer["export"], other["export"], 0.5)
    nodes = F.trace(case["export"], BASE, case["base"], F.Records())
    assert [n["began"] for n in F.trainings(nodes)] == [BEGAN[k] for k in ("first", "v2", "v3", "v4")] and nodes[-1]["export"] == str(case["export"])
    (longer["run"] / "ckpt" / f"v0-{BEGAN['v4']}").rename(longer["run"] / "ckpt" / "v0-0")
    with pytest.raises(SystemExit, match="do not say when it began"):
        F.trace(case["export"], BASE, case["base"], F.Records())


def test_the_average_of_three_that_two_mixes_make(f9):
    """As f9f9c and f9cd are made: mixg.py f9f9c F9 F9C 0.5, then mixg.py f9cd F9D F9F9C 0.3333333333333333; F9D has the data file of F9C."""
    c = _again(f9, "v4", THIRD, start=f9["start"])
    two = _mix(c, f9["export"], c["export"], 0.5, name="f9f9c")
    d = _again(two, "v5", THIRD, start=f9["start"], data=c["data"][-1])
    three = _mix(d, d["export"], two["export"], 1 / 3, name="f9cd", by=0.125)
    facts = _facts(three, [FIRST, SECOND, THIRD, THIRD])
    t = _texts(_build(three, facts, look=LOOK, meta=[p.with_suffix(".meta.jsonl") for p in three["data"][:3]])[0])
    card = t["README.md"]
    assert ("  6. The weights of this step are the plain average of the model of step 3 and the model of step 5 (weight 1/2 each); these two models were trained separately, neither "
            "from the other.") in card and "  7. Fourth training: the model of step 1 was trained further on 2 examples" in card
    assert ("  9. The released weights are the plain average of the models of steps 3, 5 and 8 (weight 1/3 each), calculated in two steps: first the average of step 6, then one third of the way "
            "from it to the model of step 8; these three models were trained separately, none from another one.") in card
    assert all("- Fourth training data, by origin: the same 2 examples as in the third training." in t[n] for n in ("README.md", "TRAINING_DATA.md"))
    nodes = F.trace(three["export"], BASE, three["base"], F.Records())
    assert F._even(nodes, nodes[-1]) == [str(x["export"]) for x in (f9, c, d)]
    assert F._even([{**n, "lam": 0.3} if n is nodes[-1] else n for n in nodes], {**nodes[-1], "lam": 0.3}) == []


def test_the_way_of_f10_the_other_way_round(f9):
    """As f10f10c: f9 and f10, then f9c and, on the data of f9, f10c, which began when we knew the examples shared with validation parts."""
    f10 = _again(f9, "v3", THIRD, start=f9["export"])
    f9c = _again(f10, "v4", THIRD, start=f9["start"], data=f10["data"][-1])
    f10c = _again(f9c, "v5", SECOND, start=f9c["export"], data=f9["data"][-1])
    case = _mix(f10c, f10["export"], f10c["export"], 0.5)
    facts = _facts(case, [FIRST, SECOND, THIRD, THIRD, SECOND])
    facts["trainings"][4]["shared"]["known_since"] = "20261224-213900"
    for i, (body, stain, rows) in {1: (3, 4, 5), 2: (1, 1, 1), 3: (1, 1, 1), 4: (3, 4, 5)}.items():
        facts["trainings"][i]["corrected"] = {"fields": body + stain, "rows": rows, "body_part": body, "stain": stain}
    t = _texts(_build(case, facts, look=LOOK, meta=[p.with_suffix(".meta.jsonl") for p in case["data"][:3]])[0])
    card = t["README.md"]
    assert "  8. Fifth training: the model of step 7 was trained further on 11 examples" in card
    assert "  10. The released weights are the plain average of the model of step 5 and the model of step 9 (weight 1/2 each); these two models were trained separately, neither from the other." in card
    for n in ("README.md", "TRAINING_DATA.md"):
        assert "- Fourth training data, by origin: the same 2 examples as in the third training." in t[n] and "- Fifth training data, by origin: the same 11 examples as in the second training." in t[n]
        assert "7 answers in 5 image-metadata examples of the second and fifth trainings (3 on the body part, 4 on the stain or contrast agent) and 2 answers in 1 image-metadata examples of the third and fourth trainings (" in t[n]
    assert "We counted these examples only on 24 and 25 December 2026, most of them before the fifth training started; it used them too. Some of the" in card
    assert ("- We counted the examples of the first two rows only on 24 and 25 December 2026; the fifth training started after that and used them too. We counted those of the third row only after the "
            "trainings that used them had started. Some of the") in t["TRAINING_DATA.md"]
    assert "in five trainings (`README.md`, changes 1 to 10)" in t["MMBU_EVAL.md"]


def test_the_average_of_f10_and_its_two_siblings(f9):
    """As f10cb: f10 (from f9), f10c (from f9c) and f10b (from f9 again), a third each, mixed in two steps."""
    f10 = _again(f9, "v3", THIRD, start=f9["export"])
    f9c = _again(f10, "v4", THIRD, start=f9["start"], data=f10["data"][-1])
    f10c = _again(f9c, "v5", SECOND, start=f9c["export"], data=f9["data"][-1])
    two = _mix(f10c, f10["export"], f10c["export"], 0.5, name="f10f10c")
    f10b = _again(two, "v6", THIRD, start=f9["export"], data=f10["data"][-1])
    case = _mix(f10b, f10b["export"], two["export"], 1 / 3, name="f10cb", by=0.125)
    facts = _facts(case, [FIRST, SECOND, THIRD, THIRD, SECOND, THIRD])
    for i in (4, 5):
        facts["trainings"][i]["shared"].update(both=1, known_since="20261225-120200", copies=1, copies_since="20261225-152800")
    out, rep = _build(case, facts, look=LOOK, meta=[p.with_suffix(".meta.jsonl") for p in case["data"][:3]])
    t = _texts(out)
    card, data = t["README.md"], t["TRAINING_DATA.md"]
    assert rep["ok"] and "  11. Sixth training: the model of step 3 was trained further on 2 examples" in card
    assert "  10. The weights of this step are the plain average of the model of step 5 and the model of step 9 (weight 1/2 each); these two models were trained separately, neither from the other." in card
    assert ("  13. The released weights are the plain average of the models of steps 5, 9 and 12 (weight 1/3 each), calculated in two steps: first the average of step 10, then one third of the way from it "
            "to the model of step 12; these three models were trained separately, none from another one.") in card
    assert "- Sixth training data, by origin: the same 2 examples as in the third training." in data and "in six trainings (`README.md`, changes 1 to 13)" in t["MMBU_EVAL.md"]
    assert "We counted these examples only on 24 and 25 December 2026, most of them before the fifth and sixth trainings started; these trainings used them too. Some of the" in card
    assert ("We counted the examples of the first two rows only on 24 and 25 December 2026; the fifth and sixth trainings started after that and used them too. We counted those of the third row only on 25 "
            "December 2026, a part of them before the sixth training started; it used them too. Some of the") in data


def test_four_trainings_of_which_two_from_the_same_start(f9):
    longer = _again(f9, "v3", THIRD, start=f9["export"])
    other = _again(longer, "v4", THIRD, start=f9["start"])
    case = _mix(other, longer["export"], other["export"], 0.5)
    t = _texts(_build(case, _facts(case, [FIRST, SECOND, THIRD, THIRD]), look=LOOK)[0])
    card = t["README.md"]
    assert "  4. Third training: the model of step 3 was trained further on 2 examples" in card and "  6. Fourth training: the model of step 1 was trained further on 2 examples" in card
    assert "  8. The released weights are the plain average of the model of step 5 and the model of step 7 (weight 1/2 each); these two models were trained separately, neither from the other." in card
    assert "| The other 1 entries, by id | 3 | 4 | 5 | 6 | 1,005 |" in t["TRAINING_DATA.md"]
    assert "in the data of the second, third and fourth trainings." in card and "only after the trainings that used them had started." in card
    assert "in four trainings (`README.md`, changes 1 to 8)" in t["MMBU_EVAL.md"] and "in the second, third and fourth trainings, the vision" in t["MMBU_EVAL.md"]


def _edit(p: Path, **kw) -> None:
    p.write_text(json.dumps({**json.loads(p.read_text()), **kw}))


@pytest.mark.parametrize("harm,needle", [
    (lambda c, f: _edit(c["run"] / "ckpt/v0-20261224-213207/args.json", model="/somewhere/else"), "the run began with"),
    (lambda c, f: _edit(c["run"] / "ckpt/v0-20261224-213207/args.json", teacher_model="/t"), "distillation teacher"),
    (lambda c, f: _edit(c["run"] / "ckpt/v0-20261224-213207/args.json", trainable_parameters_regex="^model"), "exactly one known set"),
    (lambda c, f: _edit(c["run"] / "ckpt/v0-20261224-213207/args.json", freeze_vit=True), "switches for the vision encoder"),
    (lambda c, f: _edit(c["run"] / "ckpt/v0-20261224-213207/args.json", learning_rate=2e-5, vit_lr=None), "not on its curve"),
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
