"""The texts of X3 and U (docs/overhaul_addendum_x3_2026-12-23.md; package/fewer_experts.py): X2 with fewer experts per token than the
base and one factor per layer (U), and the average of the last snapshots of a training that began there on more data (X3). Made-up
records on the toy model of test_submission_moe.py, laid out as train/x3_start.py, train/x3_avg.py and the X3 gate write them; CPU only.
- which of the two a package is comes from its weights and the runs' records; no option selects it;
- the texts name every stage in order, the change of the number, its rule, the data of each stage and the dev look;
- a number that is not the base's needs those records, and records that do not support a sentence stop the build;
- X2 and every other model keep their texts (test_submission_x2.py, test_submission_moe.py)."""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

from package import fewer_experts as F
from package import model_card as M
from package import submission as S
from package.soup import soup as make_soup
from package.validate_submission import validate
from tests.test_model_card import _meta
from tests.test_submission_moe import BASE_ID, EMB, HEAD, KEEP, REMAP, TOP, V0, V, _build, _cfg, _folder, _heal, _read, _run_export
from tests.test_submission_x2 import AVERAGE, FURTHER, _edit, _texts, _x2

FACTORS = [0.75, 0.625]
SNAPS = (40, 50, 60, 70, 80)
RULE = ("K=2 plain: base -0.35; id1 -0.42 (+-0.48)\nK=2 factor: no complete result\nK=1 plain: base -1.11; id1 -1.27 (+-0.66)\n"
        "K=1 factor: base -0.39; id1 -0.46 (+-0.58)\nstep 2 to 1 (factor against plain): base -0.04 -> go down\nRULE: K=1, form factor\n")
CALIB = ("loaded 5\n" + "".join(f"cal {i} some_dataset 248 64 nll 0.029 2.9\n" for i in range(14)) +
         "k=2: per-layer factor median 0.884 min 0.857 max 0.925; mean cosine 0.969; mean kept weight 0.852\n"
         "k=1: per-layer factor median 0.688 min 0.625 max 0.750; mean cosine 0.919; mean kept weight 0.675\n")


def _k1(vocab: int) -> dict:
    c = _cfg(3, vocab)
    c["text_config"]["num_experts_per_tok"] = 1
    return c


def _shipped(case: dict, source: Path) -> None:
    t = _read(source)
    t[EMB], t[HEAD] = t[EMB][REMAP], t[HEAD][REMAP]
    (case["exp"] / "model.safetensors").unlink()
    _folder(case["exp"], t, _k1(V))
    _edit(case["exp"] / "trim_report.json", source=str(source))


def _gate(case: dict, source: Path, cand: str, cut=(0, 0), lost: int = 0) -> dict:
    """The X3 gate's prelook.json: cut = cut-off replies of Pass 1 and of Pass 2."""
    return {"candidate": cand, "phase": "prelook", "X": "run", "run": {"safetensors": S.weights_sha256(source)}, "_sha256": "ab" * 32,
            "bars": {"FORMAT": {"replies": 14204, "cut_off": {"total": sum(cut)}, "pass2_cut_off": {
                "msv": {"cut": cut[1], "cut_unparsed": lost}, "proxy": {"cut": 0, "cut_unparsed": 0}}}}}


def _log(v: Path, top: float, steps: int = 60, epochs: float = 2.0) -> None:
    """logging.jsonl as ms-swift leaves it: its last line is the trainer's state; warm-up 3%, then a cosine to 0."""
    warm = math.ceil(0.03 * steps)
    at = [{"step": k, "epoch": epochs * k / steps, "learning_rate": top * (k / warm if k < warm else 0.5 * (
        1 + math.cos(math.pi * (k - warm) / (steps - warm))))} for k in (1, *range(10, steps, 10))]
    (v / "logging.jsonl").write_text(json.dumps({"loss": 1.0, "global_step/max_steps": f"1/{steps}"}) + "\n" + json.dumps(
        {"global_step": steps, "log_history": [*at, {"step": steps, "epoch": epochs, "train_loss": 0.1}]}) + "\n")


def _first(case: dict, tmp_path: Path) -> None:
    """The records of the first two trainings: run 1 (tools/moe/prune_experts.py's manifest names its export) and the heal's log."""
    v, heal = tmp_path / "ckpt" / "run1" / "v0-0", case["x"] / "v0-1"
    v.mkdir(parents=True)
    own = json.loads((heal / "args.json").read_text())
    (v / "args.json").write_text(json.dumps(dict(
        own, model=BASE_ID, learning_rate=2e-5, vit_lr=2e-6, aligner_lr=1e-5, freeze_parameters_ratio=0.0, trainable_parameters_regex=None,
        freeze_parameters_regex=M.MOE_SCOPES["moe_nonrouted"]["frozen_regex"])))
    _log(v, 2e-6)                                                          # ms-swift logs the vision encoder's rate
    _log(heal, 1e-5)
    (case["start"] / "prune_manifest.json").write_text(json.dumps({"source": str(v.parent / "export")}))
    (case["start"] / "export_base.json").write_text(json.dumps({"base": f"{BASE_ID}@345d467b"}))


def _u(tmp_path: Path) -> dict:
    """X2 as in test_submission_x2.py, its export's verification, the start folder with its record, the rule's files, and U's trim."""
    case = _x2(tmp_path)
    _first(case, tmp_path)
    prev = case["run"] / "export"
    names = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in prev.iterdir()}
    (case["run"] / "export_verify.json").write_text(json.dumps({"ok": True, "tensors": {"sha256": names}}))
    t = {n: ((a.astype(np.float32) * np.float32(FACTORS[int(m.group(1))])).astype(np.float16) if (m := F.DOWN.match(n)) else a)
         for n, a in _read(prev).items()}
    start = _run_export(tmp_path / "ckpt" / "start", t, _k1(V0), case["start"])
    rec = tmp_path / "ckpt" / "start_verify.json"
    rec.write_text(json.dumps({
        "ok": True, "problems": [], "k": 1, "form": "factor", "factors": FACTORS, "export_final": str(start), "x2": str(prev),
        "x2_verify": str(case["run"] / "export_verify.json"), "x2_verify_sha256": F.sha256(case["run"] / "export_verify.json"),
        "against_x2": {"problems": []}, "tensors": {"sha256": S.weights_sha256(start)}}))
    (tmp_path / "rule").mkdir()
    (tmp_path / "rule" / "rule_output.txt").write_text(RULE)
    (tmp_path / "rule" / "K_CHOSEN").write_text(f"K=1\nFORM=factor\nRULE_OUTPUT_SHA256={hashlib.sha256(RULE.encode()).hexdigest()}\n")
    (tmp_path / "calib.log").write_text(CALIB)
    _shipped(case, start)
    for k in ("soup_report", "gate_record"):
        case["moe"].pop(k)
    gate = _gate(case, start, "U")
    case["moe"] |= {"start_verify": rec, "k_chosen": tmp_path / "rule" / "K_CHOSEN", "calib_log": tmp_path / "calib.log", "gate_record": gate,
                    "look_record": {"candidate": "U", "status": "PASSED", "prelook_sha256": gate["_sha256"], "before": ["F1", "X", "X2"],
                                    "waived": [{"name": "X", "cut_off": 1, "replies": 14204}],
                                    "dev_models": {"scored": 47, "two_versions": 9, "copies": 1}}}
    return {**case, "k1": start, "k1_t": t, "rec": rec}


def _x3(tmp_path: Path, resumed_at: int | None = None) -> dict:
    """U's records, and the training from the start folder on more data: five snapshots, their exports, their average, its trim."""
    case = _u(tmp_path)
    run, start = tmp_path / "ckpt" / "x3", case["k1"]
    meta = _meta(tmp_path / "more.meta.jsonl", {"ds_by": 3, "ds_cc0": 1, "ds_ncsa": 2})
    kw = {"num_stable_steps": 0, "num_decay_steps": 37, "min_lr_ratio": 0.5}                 # 3 warm-up steps of 80, low from step 40
    args = {"model": str(start), "dataset": [str(tmp_path / "more.jsonl")], "learning_rate": 1e-5, "lr_scheduler_type":
            "warmup_stable_decay", "lr_scheduler_kwargs": json.dumps(kw), "warmup_ratio": 0.03, "seed": 44, "data_seed": 44,
            "global_world_size": 4, "freeze_parameters_ratio": 1.0, "resume_from_checkpoint": None,
            "trainable_parameters_regex": M.MOE_SCOPES["moe_heal"]["train_regex"]}
    exports = []
    for i, n in enumerate(SNAPS):
        late = resumed_at is not None and n > resumed_at
        s, e = run / "snapshots" / f"checkpoint-{n}", run / "snapshot_exports" / f"checkpoint-{n}"
        s.mkdir(parents=True)
        s.joinpath("args.json").write_text(json.dumps(dict(
            args, resume_from_checkpoint=str(run / "v0-2" / f"checkpoint-{resumed_at}") if late else None)))
        s.joinpath("SNAPSHOT.json").write_text(json.dumps({"step": n, "source": str(run / ("v1-3" if late else "v0-2") / f"checkpoint-{n}")}))
        s.joinpath("trainer_state.json").write_text(json.dumps({
            "global_step": n, "max_steps": 80, "save_steps": 10, "epoch": n / 40.2,
            "log_history": [{"step": k, "learning_rate": F.rate(k, 1e-5, math.ceil(80 * 0.03), kw)} for k in (1, *range(10, n + 1, 10))]}))
        exports.append(_run_export(e, _heal(case["k1_t"], 2 + i), _k1(V0), case["start"]))
        r = S.heal_vs_start(e, start)
        e.with_name(e.name + "_verify.json").write_text(json.dumps(
            {"ok": True, "problems": [], "checkpoint": str(s), "tensors": {"sha256": S.weights_sha256(e), "tensors": r["tensors"]},
             "against_x": {"untrained_identical": r["tensors"] - r["scope"], "trained_changed": r["scope"], "trained_unchanged": [],
                           "problems": []}}))
    rep = make_soup(exports, run / "export")
    assert rep["ok"], rep["problems"]
    _shipped(case, run / "export")
    gate = _gate(case, run / "export", "X3")
    case["moe"] |= {"gate_record": gate, "look_record": dict(case["moe"]["look_record"], candidate="X3")}
    return {**case, "x3": run, "card": dict(case["card"], meta=[meta])}


def _changes(card: str) -> list[str]:
    return card.split("- Changes, in order:\n", 1)[1].split("\n\n", 1)[0].splitlines()


SIX = ("Fewer experts per token: the router now sends each token to 1 experts instead of the base's 2 (`num_experts_per_tok`: 1); nothing was "
       "trained in this step. An average over 1 experts is larger in size than one over 2, so in every layer the down projections of all kept "
       "experts were multiplied by one factor per layer (0.625 to 0.750; after arXiv 2612.13386): the factor that brings the output of the 1 "
       "experts closest to that of the 2 (least squares), measured on 14 rows of our own training data. The factors are part of the stored "
       "weights: no new parameter and no custom code (checked: all 6 down-projection tensors are those of step 5 times their layer's factor, "
       "and the other ")
RULE_TEXT = ("- Experts per token: 2 (without factors) and 1 (without and with the factors) were compared with the base's 2 on our own "
             "validation sets, with the model of step 5 and no further training. A rule that we had written down before any of these answers "
             "was scored allowed a smaller number only while the loss of accuracy stayed under fixed limits, and gave 1 with the factors. "
             "So a small loss of accuracy was accepted for fewer active parameters. None of the settings with fewer than 2 experts was "
             "scored on the public dev set before the choice. When we set the limits, we knew the results of an earlier model of ours with "
             "fewer experts on our own validation sets, and we took into account how much one expert fewer is worth at the aggregate dev "
             "score of the model of step 5.\n")
PROJECT = ("- Candidates and the public dev set: over the whole project we scored 47 Track 3 models on the public MMBU dev set (checkpoints and "
           "averages, this model included, and 1 copy of a checkpoint with a reduced vocabulary), 9 of them on two versions of it and some of "
           "them before any test on our own validation sets. We used the aggregate scores to choose between them and to help decide which "
           "datasets to add")
COUNTS = ("; for the datasets added for the last training (change 7) we also looked at how many dev items there are per modality and medical "
          "domain")
MET = (". In the last round of our work each candidate was first tested on our own validation sets, and one that met our own limits there was "
       "then scored once on the dev set")
REST = (" Aggregate dev scores decided whether a candidate replaced the one before it: this model was the fourth candidate scored in this way, "
        "and it replaced the one before. No dev-set item was used for training.\n")
WAIVED = ("; for one earlier candidate we waived one of these limits (no cut-off reply; it had 1 of 14,204) after seeing that result and "
          "before its dev score.")
LOOK_TEXT, LOOK_TEXT_X3 = PROJECT + MET + WAIVED + REST, PROJECT + COUNTS + MET + WAIVED + REST


RUN1 = ("60 steps (2 epochs) on 4 GPUs; the learning rate rose to 2e-5 (1e-5 for the projector, 2e-6 for the vision encoder) in a 3% warm-up "
        "and then fell along a cosine to 0 (seed 42)")
HEAL = "60 steps (2 epochs) on 4 GPUs; the learning rate rose to 1e-5 in a 3% warm-up and then fell along a cosine to 0 (seed 42)"
CONFIRMED = ('(the brief: "P is the submitted model\'s active parameter count"; the organizers confirmed in writing on 2026-12-20 that P is the '
             "active parameter count; the number is our own count)")


def _common(card: str, data: str, md: str) -> None:
    """What the text check of 2026-12-23 asked of X3's and U's texts alike."""
    ch = _changes(card)
    assert ch[0].endswith(f"the routed experts stayed the base model's. {RUN1}.") and ch[2].endswith(f"byte-identical to it). {HEAL}.")
    weights = next(x for x in md.splitlines() if x.startswith("- Weights:"))
    assert f" trainable parameters): {RUN1}; (2) pruned to" in weights and f" parameters): {HEAL}; (4) further training" in weights
    assert CONFIRMED in card and CONFIRMED in md and "confirmed in writing by the organizers" not in card + md
    assert f"\n- Images: {M.IMAGES_TEXT}.\n" in card and f"\n- Images: {M.IMAGES_TEXT}.\n\n| Dataset |" in data


def test_u_texts_state_the_change_its_rule_and_that_nothing_was_trained(tmp_path):
    case = _u(tmp_path)
    out, rep = _build(tmp_path, case, card=case["card"])
    assert rep["ok"], rep["errors"]
    card, data, md = _texts(out)
    ch = _changes(card)
    assert len(ch) == 7 and ch[3] == f"  4. {FURTHER}" and ch[6].startswith("  7. The multi-token-")
    assert "the router still sends each token to 2 experts" in ch[1]                      # the pruning kept the base's number
    assert "(checked tensor by tensor on the average of step 5 against the pruned model: exactly the 18 healed tensors differ" in ch[2]
    assert ch[4] == ("  5. The healed model of step 3 and all 6 snapshots of step 4 were averaged uniformly (weight 1/7 each); no snapshot "
                     "was scored, chosen or left out.")
    assert ch[5].startswith(f"  6. {SIX}") and "no training followed (checked: all " in ch[5]
    assert "sending each token to 1 of them instead of 2," in card and "sends each token to 1 experts instead of 2." in card
    assert "## How this model was chosen" in card and RULE_TEXT in card and LOOK_TEXT in card
    assert "the 2 routed experts not chosen for a token" in card                          # active count at the new number
    assert "(`num_experts_per_tok: 1`, 2 in the base; see step 6 below)" in md and "as in the base)" not in md
    assert "top-2 routing kept" in md and "; (6) fewer experts per token" in md
    assert "changed to" not in data and "The later change to 1 experts per token trained nothing (README.md, changes 3 to 6)." in data
    for text in (card, data, md):
        assert "<<" not in text and str(tmp_path) not in text and AVERAGE not in text
    assert "oken limit: on our own" not in md
    _common(card, data, md)
    final = validate(out, final=True)
    assert final["ok"], final["errors"]
    m = rep["moe"]
    assert (m["candidate"], m["k"], m["from_k"], m["again"], m["growth"]) == ("U", 1, 2, None, None)


def test_x3_texts_state_every_stage_in_order_and_the_data_of_each(tmp_path):
    case = _x3(tmp_path)
    out, rep = _build(tmp_path, case, card=case["card"])
    assert rep["ok"], rep["errors"]
    card, data, md = _texts(out)
    ch = _changes(card)
    assert len(ch) == 9 and ch[3] == f"  4. {FURTHER}" and ch[5].startswith(f"  6. {SIX}") and "no training followed" not in card + md
    assert ch[6] == (
        "  7. Training with 1 experts per token: the model of step 6 was trained further, supervised as before and without a distillation "
        "teacher, with the same parameters trained as in step 3, on 6 training examples: the 4 of steps 3 and 4 and 2 more from 1 new "
        "dataset entry. 80 steps (about 2 epochs) on 4 GPUs; the learning rate rose to 1e-5 in a 3% warm-up, fell along a half cosine to "
        "5e-6 at step 40 and then stayed there (seed 44). Snapshots of the weights were kept every 10 steps from step 40 on, 5 in all.")
    assert ch[7].startswith("  8. The released weights are the uniform average of these 5 snapshots (weight 1/5 each), without the model of "
                            "step 6; no snapshot was scored, chosen or left out (checked tensor by tensor against the model of step 6: 18 of "
                            "the 18 trained tensors differ")
    assert ("\n\nThese are the 6 examples of the last training (README.md, change 7). The trainings before it (changes 1, 3 and 4) used 4 of "
            "them; the other 2, from 1 new dataset entry, were added for the last training only. No distillation teacher was used.\n\n") in data
    assert RULE_TEXT in card and LOOK_TEXT_X3 in card and "; (8) the released weights" in md
    _common(card, data, md)
    for text in (card, data, md):
        assert "<<" not in text and str(tmp_path) not in text
    assert validate(out, final=True)["ok"]
    assert rep["moe"]["candidate"] == "X3" and rep["moe"]["checks"]["snapshots"]["still_there"] == 5


def _run1(d: Path) -> Path:
    return d / "ckpt" / "run1" / "v0-0"


@pytest.mark.parametrize("change, needle", [
    (lambda c, d: _edit(_run1(d) / "args.json", model="Other/Model"), "it started from Other/Model"),
    (lambda c, d: _edit(_run1(d) / "args.json", dataset=["other.jsonl"]), "it was trained on"),
    (lambda c, d: _edit(_run1(d) / "args.json", freeze_parameters_regex=None), "its trainable parameters are not those"),
    (lambda c, d: _edit(_run1(d) / "args.json", teacher_model="some/teacher"), "names a distillation teacher"),
    (lambda c, d: _edit(_run1(d) / "args.json", lr_scheduler_type="linear"), "no plain cosine schedule"),
    (lambda c, d: _edit(_run1(d) / "args.json", vit_lr=None), "not on its curve"),
    (lambda c, d: _log(_run1(d), 2e-6, epochs=1.5), "it ended at epoch 1.5 of 2.0"),
    (lambda c, d: (_run1(d) / "logging.jsonl").unlink(), "needed to describe the training"),
    (lambda c, d: (_run1(d).with_name("v1-0").mkdir(), (_run1(d).with_name("v1-0") / "args.json").write_text("{}")), "2 args.json under v"),
    (lambda c, d: _log(c["x"] / "v0-1", 2e-5), "not on its curve"),
    (lambda c, d: (c["start"] / "prune_manifest.json").unlink(), "needed to describe the model"),
], ids=["start", "data", "scope", "teacher", "schedule", "rate", "not finished", "no log", "two runs", "heal's rate", "no manifest"])
def test_records_that_do_not_support_the_first_trainings_stop_the_build(tmp_path, change, needle):
    case = _u(tmp_path)
    change(case, tmp_path)
    with pytest.raises(SystemExit, match=needle):
        _build(tmp_path, case, card=case["card"])


def test_the_real_records_of_the_first_two_trainings():
    """X3's and U's own: 2 epochs, 10,124 steps, 2e-5 and 1e-5, seed 42, 4 GPUs each (args.json and logging.jsonl of both runs)."""
    ckpt = Path("/home/prachh/work/mmbu/ckpt")
    start = ckpt / "q36moe72_v94_xp_base"
    if not (start / "prune_manifest.json").is_file():
        pytest.skip(f"{start} is not on this machine")
    got = F.first_trainings(start, ckpt / "sft_t3_q36moe72_v94_heal" / "export", ["/home/prachh/work/mmbu/sft/v94/full.jsonl"])
    same = {"steps": 10124, "epochs": 2, "gpus": 4, "warmup_ratio": 0.03, "seed": 42, "data_seed": 42}
    assert got == {"stage1": {**same, "learning_rate": 2e-5, "vit_lr": 2e-6, "aligner_lr": 1e-5},
                   "heal": {**same, "learning_rate": 1e-5, "vit_lr": None, "aligner_lr": None}}
    assert M.run_words(got["stage1"]) == RUN1.replace("60 steps", "10,124 steps") and M.run_words(got["heal"]) == HEAL.replace("60 steps", "10,124 steps")


def test_a_resumed_training_and_cleared_snapshots(tmp_path):
    case = _x3(tmp_path, resumed_at=50)
    for w in (case["x3"] / "snapshot_exports").glob("*/*.safetensors"):
        w.unlink()
    out, rep = _build(tmp_path, case, card=case["card"])
    assert rep["ok"] and rep["moe"]["checks"]["snapshots"]["still_there"] == 0
    assert "(seed 44); after an interruption it was resumed from its checkpoint at step 50. Snapshots" in (out / "README.md").read_text()


def test_replies_that_were_cut_off_are_stated_from_the_gate_record(tmp_path):
    case = _u(tmp_path)
    moe = {k: v for k, v in case["moe"].items() if k not in ("gate_record", "look_record")}
    out, _ = _build(tmp_path, case, card=case["card"], moe=moe)
    card, _, md = _texts(out)
    assert md.count("<<FILL IN AT PACKAGING:") == 1 == card.count("<<FILL IN AT PACKAGING:") and not validate(out, final=True)["ok"]
    g = _gate(case, case["k1"], "U", (1, 1), 1)
    out, _ = _build(tmp_path, case, card=case["card"], moe=dict(moe, gate_record=g), out=tmp_path / "two")
    assert ("\n- Token limit: on our own validation sets, 2 of the model's 14,204 replies (before the vocabulary reduction) reached the "
            "4,096-token limit and were cut off: 1 in Pass 1 and 1 in Pass 2 (metadata), of which 1 did not parse.\n"
            ) in (out / "MMBU_EVAL.md").read_text()
    look = case["moe"]["look_record"]
    for bad, needle in (({"gate_record": dict(g, phase="final")}, "not the own-set record"),
                        ({"gate_record": dict(g, candidate="X3")}, "not the own-set record"),
                        ({"gate_record": dict(g, run={"safetensors": {"a": "b"}})}, "not the own-set record"),
                        ({"gate_record": dict(g, bars={})}, "no counts of the replies"),
                        ({"look_record": look}, "not the passed look"),
                        ({"gate_record": g, "look_record": dict(look, status="FAILED")}, "not the passed look"),
                        ({"gate_record": g, "look_record": dict(look, prelook_sha256="0")}, "not the passed look"),
                        ({"soup_n": 1}, "do not go with it"), ({"k_chosen": None}, "needs --moe-k-chosen")):
        with pytest.raises(SystemExit, match=needle):
            _build(tmp_path, case, card=case["card"], moe=dict(moe, **bad), out=tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_the_card_says_which_limit_was_waived_and_never_that_dev_played_no_part(tmp_path):
    """The approved exception (docs/overhaul_addendum_larger_2026-12-22.md, section 4): X was scored on dev although one of its replies
    was cut off. A look record without that statement stops the build; without an exception the sentence ends before it."""
    case = _u(tmp_path)
    look = case["moe"]["look_record"]
    out, rep = _build(tmp_path, case, card=case["card"])
    card = (out / "README.md").read_text()
    assert LOOK_TEXT in card and rep["moe"]["look"]["waived"] == look["waived"]
    assert "No dev-set score was used" not in card and "A candidate that passed was" not in card
    x = look["waived"][0]
    for bad in (None, "X", [x, x], [dict(x, name="N3")], [dict(x, cut_off=0)], [dict(x, cut_off="1")], [dict(x, replies=None)]):
        with pytest.raises(SystemExit, match="which earlier candidate was scored under a waived limit"):
            _build(tmp_path, case, card=case["card"], moe=dict(case["moe"], look_record=dict(look, waived=bad)), out=tmp_path / "bad")
    assert not (tmp_path / "bad").exists()
    out, _ = _build(tmp_path, case, card=case["card"], moe=dict(case["moe"], look_record=dict(look, waived=[])), out=tmp_path / "none")
    assert PROJECT + MET + "." + REST in (out / "README.md").read_text()


def test_the_card_counts_every_track3_model_scored_on_dev_over_the_whole_project(tmp_path):
    """Not only the last round: 46 Track 3 models were scored on dev before U or X3, some more than once and some before our own sets. A look
    record without these counts stops the build, and the sentence that spoke of all candidates as tested on our own sets first is gone."""
    case = _u(tmp_path)
    look = case["moe"]["look_record"]
    out, rep = _build(tmp_path, case, card=case["card"])
    card = (out / "README.md").read_text()
    assert rep["moe"]["look"]["dev_models"] == {"scored": 47, "two_versions": 9, "copies": 1}
    assert card.count(PROJECT) == 1 and COUNTS not in card
    assert "one of several Track 3 candidates" not in card and "Each was first tested" not in card
    d = look["dev_models"]
    for bad in (None, 47, {}, dict(d, scored="47"), dict(d, scored=3), dict(d, two_versions=47), dict(d, two_versions=0), dict(d, copies=None)):
        with pytest.raises(SystemExit, match="how many Track 3 models were scored on the dev set"):
            _build(tmp_path, case, card=case["card"], moe=dict(case["moe"], look_record=dict(look, dev_models=bad)), out=tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_another_number_than_the_bases_needs_the_records(tmp_path):
    case = _x2(tmp_path)
    _edit(case["exp"] / "config.json", **_k1(V))
    with pytest.raises(SystemExit, match="1 experts per token, the base has 2.*needs --moe-start-verify"):
        _build(tmp_path, case, card=case["card"])


def _tensor(folder: Path, name: str, cfg: dict) -> None:
    t = _read(folder)
    t[name] = (t[name] + 1).astype(np.float16)
    _folder(folder, t, cfg)


def _snap(case, name, n=80, **kw):
    _edit(case["x3"] / "snapshots" / f"checkpoint-{n}" / name, **kw)


def _all(case, **kw):
    for n in SNAPS:
        _snap(case, "args.json", n, **kw)


def _drop(case, i):
    f = case["x3"] / "export" / "soup_report.json"
    ings = json.loads(f.read_text())["ingredients"]
    _edit(f, ingredients=ings[:i] + ings[i + 1:])


@pytest.mark.parametrize("change, needle", [
    (lambda c, d: _edit(c["rec"], ok=False), "not the record of a verified start folder"),
    (lambda c, d: _edit(c["rec"], factors=[0.75]), "1 factors for 2 layers"),
    (lambda c, d: _edit(c["run"] / "export_verify.json", ok=False), "changed since the start folder was made"),
    (lambda c, d: (d / "rule" / "rule_output.txt").write_text(RULE + " "), "does not record that the rule chose"),
    (lambda c, d: (d / "calib.log").write_text(CALIB.replace("max 0.750", "max 0.760")), "not the calibration that made these factors"),
    (lambda c, d: _tensor(c["exp"], "model.visual.patch_embed.proj.weight", _k1(V)), "not what it should be"),
], ids=["start record", "factors", "x2 record", "rule", "calibration", "a changed tensor"])
def test_records_that_do_not_support_us_texts_stop_the_build(tmp_path, change, needle):
    case = _u(tmp_path)
    change(case, tmp_path)
    with pytest.raises(SystemExit, match=needle):
        _build(tmp_path, case, card=case["card"])


def test_a_down_projection_that_is_not_x2s_times_the_factor_stops_the_build(tmp_path):
    case = _u(tmp_path)
    _tensor(case["k1"], "model.language_model.layers.1.mlp.experts.0.down_proj.weight", _k1(V0))
    _edit(case["rec"], tensors={"sha256": S.weights_sha256(case["k1"])})
    _shipped(case, case["k1"])
    case["moe"].pop("gate_record"), case["moe"].pop("look_record")
    with pytest.raises(SystemExit, match=r"change: .*experts\.0\.down_proj\.weight: another type or shape, or not what it should be"):
        _build(tmp_path, case, card=case["card"])


@pytest.mark.parametrize("change, needle", [
    (lambda c: _all(c, model="elsewhere"), "the run started from elsewhere"),
    (lambda c: _all(c, teacher_model="some/teacher"), "names a distillation teacher"),
    (lambda c: _all(c, lr_scheduler_type="cosine"), "no learning rate with a warm-up"),
    (lambda c: _all(c, trainable_parameters_regex=None), "did not train exactly the heal's parameters"),
    (lambda c: _snap(c, "args.json", 50, seed=45), "args.json differ in the recipe"),
    (lambda c: _snap(c, "trainer_state.json", log_history=[{"step": 60, "learning_rate": 1e-5}]), "is not on its curve"),
    (lambda c: _snap(c, "trainer_state.json", max_steps=90), "90 steps were planned"),
    (lambda c: _snap(c, "SNAPSHOT.json", 70, step=60), "holds step 70"),
    (lambda c: _drop(c, 2), "are not every save from the first of them on"),
    (lambda c: _drop(c, 4), "80 steps were planned"),
    (lambda c: _edit(c["x3"] / "snapshot_exports" / "checkpoint-60_verify.json", ok=False), "not the verified export"),
    (lambda c: _edit(c["x3"] / "snapshot_exports" / "checkpoint-60_verify.json", against_x={}), "does not show a training of only"),
    (lambda c: _meta(Path(c["card"]["meta"][0]), {"ds_by": 2, "ds_cc0": 1, "ds_ncsa": 2}), "1 examples of .* are missing in it"),
    (lambda c: _meta(Path(c["card"]["meta"][0]), {"ds_by": 4, "ds_cc0": 1, "ds_ncsa": 2}), r"entries \['ds_by'\] hold old and added"),
    (lambda c: c["card"].update(meta=[c["run"].parent.parent / "full.meta.jsonl"]), "is not the metadata of the data"),
], ids=["start", "teacher", "schedule", "scope", "recipe", "rate", "steps", "step", "one left out", "last left out", "export record",
        "no comparison", "data lost", "old entry grew", "other data list"])
def test_records_that_do_not_support_x3s_texts_stop_the_build(tmp_path, change, needle):
    case = _x3(tmp_path)
    change(case)
    with pytest.raises(SystemExit, match=needle):
        _build(tmp_path, case, card=case["card"])


def test_the_scaling_is_the_start_folders_own():
    """fewer_experts.scaled is float32 times the factor, rounded to BF16 to nearest, ties to even (torch's rule)."""
    x = np.array([0x3F80, 0x3F81, 0xBF83, 0x0001, 0x7F00, 0x0000], "<u2")
    exact = (x.astype("<u4") << 16).view("<f4") * np.float32(0.734)
    got = (np.frombuffer(F.scaled(x.tobytes(), "BF16", 0.734), "<u2").astype("<u4") << 16).view("<f4")
    assert np.all(np.abs(got.astype(np.float64) - exact.astype(np.float64)) <= np.spacing(np.abs(exact)).astype(np.float64) * 32768)
    tie = np.array([0x3F80, 0x3F81, 0x3F82], "<u2")                         # x 1.5: 1.5, 1.51171875 (tie), 1.5234375
    assert np.frombuffer(F.scaled(tie.tobytes(), "BF16", 1.5), "<u2").tolist() == [0x3FC0, 0x3FC2, 0x3FC3]


def test_the_command_line_builds_u_and_never_opens_the_dev_record(tmp_path, capsys):
    case = _u(tmp_path)
    (tmp_path / "keep.json").write_text(json.dumps(case["moe"]["keep"]))
    gate = {k: v for k, v in case["moe"]["gate_record"].items() if k != "_sha256"}
    (tmp_path / "prelook.json").write_text(json.dumps(gate))
    look = dict(case["moe"]["look_record"], prelook_sha256=F.sha256(tmp_path / "prelook.json"))
    (tmp_path / "look.json").write_text(json.dumps(look))
    args = ["--export", str(case["exp"]), "--out", str(tmp_path / "pkg"), "--base", BASE_ID, "--base-dir", str(case["base"]), "--trainable",
            "moe_heal", "--moe-keep", str(tmp_path / "keep.json"), "--moe-heal-start", str(case["start"]), "--moe-start-verify",
            str(case["rec"]), "--moe-k-chosen", str(case["moe"]["k_chosen"]), "--moe-calib-log", str(case["moe"]["calib_log"]),
            "--moe-look-record", str(tmp_path / "look.json"), "--moe-gate-record"]
    assert S.main(args + [str(tmp_path / "prelook.json")]) == 0
    assert LOOK_TEXT in (tmp_path / "pkg" / "README.md").read_text()
    with pytest.raises(SystemExit):
        S.main(args + [str(tmp_path / "final.json")])
    assert "takes the gate's prelook.json only" in capsys.readouterr().err
    assert TOP == 2 and len(KEEP) == 2 and re.fullmatch(r"[0-9a-f]{64}", look["prelook_sha256"])
