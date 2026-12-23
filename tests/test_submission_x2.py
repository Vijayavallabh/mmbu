"""The texts of X2 (docs/overhaul_addendum_larger_2026-12-22.md section 9; tools/x2/PACKAGING.md on x2-gate): the uniform
average of one healed model (X) and every snapshot of one further epoch from it, at a constant low rate, on the same data.
Made-up records on the toy model of test_submission_moe.py, laid out as train/x2_avg.py and train/chain_x2.sh write them;
CPU only, no dev data.
- the case is read from the average's soup_report.json and the run's own records; no option selects it;
- README.md, TRAINING_DATA.md and MMBU_EVAL.md name the further epoch, its snapshots and the average, no teacher and no
  choice, and never "differ only in seed and data order"; no text claims a router auxiliary or load-balancing loss;
- records that do not support those sentences stop the build before anything is written;
- an average of separate healing runs, and one healing run, keep their texts (test_submission_moe.py)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from package import model_card as M
from package import submission as S
from package.soup import soup as make_soup
from package.validate_submission import validate
from tests.test_submission_final import _card
from tests.test_submission_moe import BASE_ID, EMB, HEAD, KEEP, REMAP, V0, V, _build, _case, _cfg, _folder, _heal, _read, \
    _run_export, _soup

STEPS = (1125, 2250, 3375, 4500, 5625, 6750)
LR = 4.33e-6
FURTHER = ("Further training: the healed model of step 3 (one healing run) was trained for one more epoch on the same "
           "training examples, supervised as before and without a distillation teacher, with the same parameters trained as "
           "in step 3: 6,750 steps on 3 GPUs at a constant learning rate of 4.33e-6 after a 3% warm-up (seed 43). A "
           "snapshot of the weights was kept every 1,125 steps, 6 in all.")
AVERAGE = ("The released weights are the uniform average of the healed model of step 3 and all 6 snapshots of step 4 "
           "(weight 1/7 each); no snapshot was scored, chosen or left out.")
SEPARATE = "differ only in seed and data order"


def _edit(p: Path, **kw) -> None:
    p.write_text(json.dumps({**json.loads(p.read_text()), **kw}))


def _x2(tmp_path: Path, steps=STEPS, resumed_at: int | None = None) -> dict:
    """The pruned model, X (<run>/export with its training's args.json), the further run with its snapshots, their exports
    and verifications, package.soup's average in <run>/export, and its vocabulary-trimmed export."""
    case = _case(tmp_path, soup=False)
    card = _card(tmp_path)
    data = [str(p).replace(".meta.jsonl", ".jsonl") for p in card["meta"]]
    start, start_t = case["start"], case["start_t"]
    x, run = tmp_path / "ckpt" / "x", tmp_path / "ckpt" / "x2"
    healed = _run_export(x / "export", _heal(start_t, 1), _cfg(3, V0), start)
    args = {"model": str(start), "dataset": data, "learning_rate": 1e-5, "lr_scheduler_type": "cosine",
            "warmup_ratio": 0.03, "seed": 42, "data_seed": 42, "num_train_epochs": 2.0, "global_world_size": 4,
            "freeze_parameters_ratio": 1.0, "trainable_parameters_regex": M.MOE_SCOPES["moe_heal"]["train_regex"],
            "resume_from_checkpoint": None, "router_aux_loss_coef": 0.001}
    (x / "v0-1").mkdir()
    (x / "v0-1" / "args.json").write_text(json.dumps(args))
    args |= {"model": str(healed), "learning_rate": LR, "lr_scheduler_type": "constant_with_warmup", "seed": 43,
             "data_seed": 43, "num_train_epochs": 1.0, "global_world_size": 3}
    exports = []
    for i, n in enumerate(steps):
        late = resumed_at is not None and n > resumed_at
        s, e = run / "snapshots" / f"checkpoint-{n}", run / "snapshot_exports" / f"checkpoint-{n}"
        s.mkdir(parents=True)
        s.joinpath("args.json").write_text(json.dumps(dict(
            args, resume_from_checkpoint=str(run / "v0-2" / f"checkpoint-{resumed_at}") if late else None)))
        s.joinpath("SNAPSHOT.json").write_text(json.dumps(
            {"step": n, "source": str(run / ("v1-3" if late else "v0-2") / f"checkpoint-{n}")}))
        s.joinpath("trainer_state.json").write_text(json.dumps({
            "global_step": n, "max_steps": 6750, "save_steps": 1125,
            "log_history": [{"step": k, "learning_rate": LR * min(1, k / 203), "loss": 0.1} for k in (1, *range(10, n, 10))]}))
        exports.append(_run_export(e, _heal(start_t, 2 + i), _cfg(3, V0), start))
        e.with_name(e.name + "_verify.json").write_text(json.dumps(
            {"ok": True, "checkpoint": str(s), "tensors": {"sha256": {**S.weights_sha256(e), "config.json": "0"}}}))
    rep = make_soup([healed, *exports], run / "export")
    assert rep["ok"], rep["problems"]
    t = _read(run / "export")
    t[EMB], t[HEAD] = t[EMB][REMAP], t[HEAD][REMAP]
    (case["exp"] / "model.safetensors").unlink()
    _folder(case["exp"], t, _cfg(3, V))
    _edit(case["exp"] / "trim_report.json", source=str(run / "export"))
    case["moe"].pop("soup_n")
    case["moe"]["soup_report"] = report = run / "export" / "soup_report.json"
    case["moe"]["gate_record"] = _record(report)
    return {**case, "card": card, "x": x, "run": run, "report": report}


def _record(report: Path, truncated: int = 0) -> dict:
    return {"candidate": "X2", "phase": "prelook", "bars": {"FORMAT": {"truncated": truncated}},
            "run": {"safetensors": json.loads(report.read_text())["soup_safetensors_sha256"]}}


def _texts(out: Path) -> tuple[str, str, str]:
    return tuple((out / n).read_text() for n in S.TEXT_FILES)


def test_x2_texts_state_the_further_epoch_its_snapshots_and_the_average(tmp_path):
    case = _x2(tmp_path)
    out, rep = _build(tmp_path, case, card=case["card"])
    assert rep["ok"], rep["errors"]
    card, data, md = _texts(out)
    changes = card.split("- Changes, in order:\n", 1)[1].split("\n\n", 1)[0].splitlines()
    assert [x.split(":")[0].strip() for x in changes[:3]] == [
        "1. Supervised fine-tuning of every weight except the routed experts (attention and Gated DeltaNet layers, norms, "
        "routers, shared experts, embeddings, output projection, vision encoder and projector", "2. Expert pruning",
        "3. Healing"]
    assert changes[3:5] == [f"  4. {FURTHER}", f"  5. {AVERAGE}"] and changes[5].startswith("  6. The multi-token-")
    assert len(changes) == 6
    weights = next(x for x in md.splitlines() if x.startswith("- Weights:"))
    assert f"; (4) f{FURTHER[1:-1]}; (5) t{AVERAGE[1:]} Checked: in the pruned model" in weights
    assert "exactly the 18 healed tensors differ" in weights
    assert ("\n\nThe healed model was trained on these examples, and so was the further epoch after it, which added no data "
            "and used no distillation teacher. The released weights are the uniform average of the healed model and the 6 "
            "snapshots of that epoch (README.md, changes 3 to 5).\n\nHow to read the table:") in data
    for text in (card, data, md):
        assert SEPARATE not in text and "such healing runs" not in text and "<<" not in text and str(tmp_path) not in text
        assert not re.search(r"auxiliary|load[- ]balanc|aux_loss", text, re.I)
        assert all(text[:m.start()].endswith(("without a distillation ", "no distillation ")) for m in
                   re.finditer("teacher", text))
    assert "they were not used individually." in md and "never used for model selection" not in md
    assert "token limit on our own" not in md                              # the gate record counts no such reply
    final = validate(out, final=True)
    assert final["ok"], final["errors"]
    c = rep["moe"]["continued"]
    assert (c["n"], c["every"], c["steps"], c["gpus"], c["resumed_from"]) == (6, 1125, 6750, 3, [])
    for new in (M.IMAGES_TEXT, M.P_SOURCE_LOW, "2 epochs", "own labels were made"):       # for X3 and U only: X2's texts are frozen
        assert new not in card + data + md
    assert M.P_SOURCE in card and M.P_SOURCE in md
    assert rep["moe"]["soup_n"] == 7 and len(rep["moe"]["checks"]["soup"]["ingredients"]) == 7


def test_a_resumed_training_is_stated_as_resumed(tmp_path):
    case = _x2(tmp_path, resumed_at=2250)
    out, rep = _build(tmp_path, case, card=case["card"])
    assert rep["ok"] and rep["moe"]["continued"]["resumed_from"] == [2250]
    assert ("(seed 43); after an interruption it was resumed from its checkpoint at step 2,250. A snapshot"
            in (out / "README.md").read_text())


def test_an_average_of_separate_runs_keeps_its_text_and_no_option_selects_x2(tmp_path):
    case = _case(tmp_path)
    out, rep = _build(tmp_path, case)
    card, data, md = _texts(out)
    assert (f"  4. The released weights are the uniform average of 2 such healing runs, which share the kept experts of "
            f"step 2 and {SEPARATE}.\n") in card
    assert "continued" not in rep["moe"] and "further" not in card + md + data.split("| Dataset |")[0]
    for moe in ({"gate_record": _record(case["report"])}, {"length_note": "x"}):
        with pytest.raises(SystemExit, match="is for an average of a healed model and the snapshots"):
            _build(tmp_path, case, moe=dict(case["moe"], **moe), out=tmp_path / "x")
    with pytest.raises(SystemExit, match=r"unknown MoE inputs \['continued'\]"):
        _build(tmp_path, case, moe=dict(case["moe"], continued={"n": 6}), out=tmp_path / "x")
    assert not (tmp_path / "x").exists()


def test_separate_runs_text_is_refused_for_a_run_that_continued_another(tmp_path):
    """X averaged with a later run's last export (no snapshot folder): not runs that differ only in seed and data order,
    although every export_base.json names the pruned model."""
    case = _case(tmp_path, soup=False)
    runs = []
    for name, d in (("x", 1), ("y", 3)):
        runs.append(_run_export(tmp_path / name / "export", _heal(case["start_t"], d), _cfg(3, V0), case["start"]))
        (tmp_path / name / "v0-1").mkdir()
        (tmp_path / name / "v0-1" / "args.json").write_text(json.dumps({"model": str(case["start"])}))
    report = _soup(tmp_path, runs)
    soup = S.soup_info(report, report.parent)
    assert S.continued_training(soup, case["start"]) is None
    _edit(tmp_path / "y" / "v0-1" / "args.json", model=str(runs[0]))
    with pytest.raises(SystemExit, match=r"y/export is no healing run of \S+/pruned"):
        S.continued_training(soup, case["start"])


def _snap(case, name="args.json", n=6750, **kw):
    _edit(case["run"] / "snapshots" / f"checkpoint-{n}" / name, **kw)


def _all_args(case, **kw):
    for n in STEPS:
        _snap(case, n=n, **kw)


def _ingredients(case, order):
    doc = json.loads(case["report"].read_text())
    _edit(case["report"], ingredients=[doc["ingredients"][i] for i in order])


@pytest.mark.parametrize("change, needle", [
    (lambda c: _ingredients(c, [1, 0, 2, 3, 4, 5, 6]), "one healed model, first, and 2 or more snapshots"),
    (lambda c: _ingredients(c, [1, 2, 3, 4, 5, 6]), "one healed model, first, and 2 or more snapshots"),
    (lambda c: _ingredients(c, [0, 6]), "one healed model, first, and 2 or more snapshots"),
    (lambda c: _ingredients(c, [0, 1, 3, 4, 5, 6]), "are not every save of the run"),
    (lambda c: _ingredients(c, [0, 1, 2, 3, 4, 5]), "not one completed epoch"),
    (lambda c: _all_args(c, model=str(c["start"])), "not from the healed model"),
    (lambda c: _all_args(c, dataset=["/data/other.jsonl"]), "the run trained on .*other.jsonl"),
    (lambda c: _all_args(c, teacher_model="some/teacher"), "names a distillation teacher"),
    (lambda c: _all_args(c, num_train_epochs=2.0), "not one completed epoch"),
    (lambda c: _all_args(c, lr_scheduler_type="cosine"), "no constant learning rate"),
    (lambda c: _all_args(c, trainable_parameters_regex=None), "did not train exactly the heal's parameters"),
    (lambda c: _snap(c, n=2250, seed=44), "args.json differ in the recipe"),
    (lambda c: _snap(c, "trainer_state.json", log_history=[{"step": 6740, "learning_rate": 1e-6}]), "is not constant at"),
    (lambda c: _snap(c, "SNAPSHOT.json", step=5625), r"holds step 6750 \(SNAPSHOT.json: 5625\)"),
    (lambda c: _snap(c, "SNAPSHOT.json", source=str(c["run"] / "v1-3" / "checkpoint-6750")), "not one training with"),
    (lambda c: _edit(c["run"] / "snapshot_exports" / "checkpoint-4500_verify.json", ok=False), "not the verified export"),
    (lambda c: _edit(c["x"] / "v0-1" / "args.json", model="elsewhere"), "did not start from the pruned model"),
    (lambda c: (c["x"] / "v0-1" / "args.json").unlink(), "no args.json of the healed model's own training"),
    (lambda c: (c["x"] / "export" / "soup_report.json").write_text("{}"), "is an average itself"),
    (lambda c: (c["run"] / "snapshots" / "checkpoint-1125" / "args.json").unlink(), "is needed to describe this average"),
], ids=lambda v: v if isinstance(v, str) else "")
def test_records_that_do_not_support_the_texts_stop_the_build(tmp_path, change, needle):
    case = _x2(tmp_path)
    change(case)
    with pytest.raises(SystemExit, match=needle):
        _build(tmp_path, case, card=case["card"])
    assert not (tmp_path / "pkg").exists()


# ---------------------------------------------- the snapshots' weights are cleared once the average is verified (chain's DONE)
def _cleared(case) -> dict:
    """The records as train/x2_avg.py writes them (against_x), then the snapshots' weight files deleted."""
    for n in STEPS:
        e = case["run"] / "snapshot_exports" / f"checkpoint-{n}"
        r = S.heal_vs_start(e, case["start"])
        f = e.with_name(e.name + "_verify.json")
        doc = json.loads(f.read_text())
        doc["problems"] = []
        doc["tensors"] |= {"tensors": r["tensors"], "problems": []}
        doc["against_x"] = {"untrained_identical": r["tensors"] - r["scope"], "trained_changed": r["scope"],
                            "trained_unchanged": [], "problems": []}
        f.write_text(json.dumps(doc))
        for w in e.glob("*.safetensors"):
            w.unlink()
    return case


def test_cleared_snapshots_are_checked_by_their_records_and_the_texts_stay_the_same(tmp_path):
    case = _x2(tmp_path)
    before, _ = _build(tmp_path, case, card=case["card"], out=tmp_path / "before")
    out, rep = _build(tmp_path, _cleared(case), card=case["card"])
    assert rep["ok"], rep["errors"]
    assert _texts(out) == _texts(before)
    ings = rep["moe"]["checks"]["soup"]["ingredients"]
    assert len(ings) == 7 and "changed" in ings[0] and all("verification record" in i["weights"] for i in ings[1:])


def _verify(case, change, n=4500):
    f = case["run"] / "snapshot_exports" / f"checkpoint-{n}_verify.json"
    doc = json.loads(f.read_text())
    change(doc)
    f.write_text(json.dumps(doc))


@pytest.mark.parametrize("change, needle", [
    (lambda c: _verify(c, lambda d: d.pop("against_x")), "does not describe them"),
    (lambda c: _verify(c, lambda d: d.update(problems=["x"])), "is not ok"),
    (lambda c: _verify(c, lambda d: d["against_x"].update(problems=["x"])), "is not ok"),
    (lambda c: _verify(c, lambda d: d["against_x"].update(
        untrained_identical=d["against_x"]["untrained_identical"] - 1)), "does not count exactly"),
    (lambda c: _verify(c, lambda d: d["against_x"].update(
        trained_changed=d["against_x"]["trained_changed"] - 1, trained_unchanged=["t"])), "does not count exactly"),
    (lambda c: (c["run"] / "snapshot_exports" / "checkpoint-4500" / "model.safetensors").write_bytes(b"part"),
     "its safetensors changed since the soup was made"),
    (lambda c: [w.unlink() for w in (c["x"] / "export").glob("*.safetensors")], "its safetensors changed since the soup"),
], ids=["no comparison", "problems", "comparison problems", "an untrained tensor changed", "a trained tensor unchanged",
        "a file left", "the healed model cleared"])
def test_cleared_snapshots_without_a_full_record_stop_the_build(tmp_path, change, needle):
    case = _cleared(_x2(tmp_path))
    change(case)
    with pytest.raises(SystemExit, match=needle):
        _build(tmp_path, case, card=case["card"])


def test_only_snapshots_may_be_cleared(tmp_path):
    case = _case(tmp_path)                                                       # two separate healing runs
    d = json.loads(Path(case["report"]).read_text())["ingredients"][1]["export"]
    for w in Path(d).glob("*.safetensors"):
        w.unlink()
    with pytest.raises(SystemExit, match="its safetensors changed since the soup was made"):
        _build(tmp_path, case)


def test_the_data_list_must_be_the_runs_data(tmp_path):
    case = _x2(tmp_path)
    other = tmp_path / "other.meta.jsonl"
    other.write_text(Path(case["card"]["meta"][0]).read_text())
    with pytest.raises(SystemExit, match="is not the metadata of the data that the further training used"):
        _build(tmp_path, case, card=dict(case["card"], meta=[other]))
    assert not (tmp_path / "pkg").exists()


def test_replies_at_the_token_limit_come_from_x2s_own_gate_record(tmp_path):
    """Without the record a fill marker stays (validate --final refuses); a record with such a reply needs its sentence;
    one without them takes none; another model's record and the dev look's record are refused."""
    case = _x2(tmp_path)
    moe = {k: v for k, v in case["moe"].items() if k != "gate_record"}
    out, rep = _build(tmp_path, case, card=case["card"], moe=moe)
    md = (out / "MMBU_EVAL.md").read_text()
    assert rep["ok"] and md.count("<<FILL IN AT PACKAGING:") == 1
    assert "\n- <<FILL IN AT PACKAGING: replies of this model that reached the token limit on our own" in md
    assert not validate(out, final=True)["ok"]
    note = "Length limit: 1 of 100 replies on our own validation sets repeated a list up to the token limit."
    one = _record(case["report"], 1)
    out, rep = _build(tmp_path, case, card=case["card"], moe=dict(moe, gate_record=one, length_note=note),
                      out=tmp_path / "one")
    issues = (out / "MMBU_EVAL.md").read_text().split("## Known issues and workarounds", 1)[1].split("\n## ", 1)[0]
    assert f"\n- {note}\n" in issues and validate(out, final=True)["ok"]
    zero = case["moe"]["gate_record"]
    for bad, needle in (({"gate_record": one}, "counts 1 truncated reply: describe it"),
                        ({"gate_record": zero, "length_note": note}, "counts no truncated reply"),
                        ({"length_note": note}, "is for an average"),
                        ({"gate_record": dict(zero, phase="final")}, "only the gate's own-set record"),
                        ({"gate_record": dict(zero, run={"safetensors": {"a": "b"}})}, "are not this average's"),
                        ({"gate_record": dict(zero, bars={})}, "no count of truncated replies")):
        with pytest.raises(SystemExit, match=needle):
            _build(tmp_path, case, card=case["card"], moe=dict(moe, **bad), out=tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_the_command_line_builds_x2_and_never_opens_the_dev_record(tmp_path, capsys):
    case = _x2(tmp_path)
    (tmp_path / "keep.json").write_text(json.dumps({"k": 3, "num_experts": 4, "num_layers": 2, "criterion":
                                                    "reap_modality", "n_cal": 4096, "keep": KEEP}))
    (tmp_path / "prelook.json").write_text(json.dumps(case["moe"]["gate_record"]))
    args = ["--export", str(case["exp"]), "--out", str(tmp_path / "pkg"), "--base", BASE_ID, "--base-dir",
            str(case["base"]), "--trainable", "moe_heal", "--moe-keep", str(tmp_path / "keep.json"), "--moe-heal-start",
            str(case["start"]), "--moe-soup-report", str(case["report"]), "--moe-gate-record"]
    assert S.main(args + [str(tmp_path / "prelook.json")]) == 0
    assert AVERAGE in (tmp_path / "pkg" / "README.md").read_text()
    with pytest.raises(SystemExit):                                         # refused by its name: the file does not exist
        S.main(args + [str(tmp_path / "final.json")])
    assert "takes the gate's prelook.json only" in capsys.readouterr().err


def test_the_generators_claim_no_router_auxiliary_loss():
    """--router_aux_loss_coef 0.001 was passed in the MoE trainings and had no effect: no text may name such a loss."""
    for f in (S.__file__, M.__file__):
        assert not re.search(r"load[- ]balanc|auxiliary loss|aux_loss", Path(f).read_text(), re.I), f


# ------------------------------------------------------------- both dry runs, as corrected in X's text on 2026-12-22
def _dry(util, pass1: str | None = "10/10", vllm="0.32.0") -> dict:
    return {"versions": {"vllm": vllm}, "engine_args": {} if util is None else {"gpu_memory_utilization": util},
            "engine_memory": {"gpu_memory_utilization": 0.92},
            "sequential": {"batched_equals_one_at_a_time_pass1": pass1, "batched_equals_one_at_a_time_pass2": "10/10"}}


def test_the_agreement_sentence_counts_every_dry_run():
    one = S._agreement(_dry(0.92))
    assert one == (" In the dry run below (vLLM 0.32.0), batched and one-at-a-time replies were identical for 10 of 10 Pass-1 "
                   "and 10 of 10 Pass-2 requests.")
    assert S._agreement_of_all([_dry(0.92)]) == S._agreement_of_all([_dry(0.92), _dry(0.9, None)]) == one
    assert S._agreement_of_all([_dry(0.92, None)]) is None
    both = (" In the dry runs below (vLLM 0.32.0), batched and one-at-a-time replies were identical for 10 of 10 Pass-1 and "
            "10 of 10 Pass-2 requests at `gpu_memory_utilization=0.92`, and for 9 of 10 and 10 of 10 at 0.9.")
    assert S._agreement_of_all([_dry(0.92), _dry(0.9, "9/10")]) == S._agreement_of_all([_dry(None), _dry(0.9, "9/10")]) == both
    assert S._agreement_of_all([_dry(0.92), _dry(0.9, "9/10", "0.34.0")]).endswith("at 0.9 (vLLM 0.34.0).")


def test_x2_eval_file_states_both_dry_runs_and_the_default_memory_fraction(tmp_path):
    case = _x2(tmp_path)
    runs = [dict(_dry(u, p), gpu="NVIDIA H100 80GB HBM3", resources={"weights_gib": 1}) for u, p in
            ((0.92, "10/10"), (0.9, "9/10"))]
    out, _ = _build(tmp_path, case, card=case["card"], runtime=runs[0], extra_runs=runs[1:])
    md = (out / "MMBU_EVAL.md").read_text()
    assert S._agreement_of_all(runs) in md and "In the dry run below (vLLM 0.32.0), batched" not in md
    assert ("engine arguments otherwise (`gpu_memory_utilization=0.92`, passed explicitly, is also vLLM 0.32.0's default)") in md
