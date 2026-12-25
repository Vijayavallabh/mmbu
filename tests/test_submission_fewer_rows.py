"""X3 itself, packed again with fewer rows of its vocabulary (package/fewer_rows.py; docs/addendum_x3_small_vocabulary_2026-12-25.md). Made-up records on the toy model of
test_submission_later.py; CPU only, no dev data.
- the texts are X3's own, except the vocabulary, the counts, the candidates after it, this package and the shared patients;
- nothing may have been trained, no row may be new, no dev look may be claimed; a record that does not support a sentence stops the build."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from package import fewer_rows as Q
from package import later_rounds as R
from package import model_card as M
from package import submission as S
from package.validate_submission import validate
from tests.test_submission_later import KVASIR, ROUND, _copy, _trim, x3  # noqa: F401
from tests.test_submission_moe import EMB, HEAD, REMAP, _build, _read, _write_st

BEFORE = sorted({*REMAP, 9, 10})                                                            # the 14 of 16 rows that X3's package had; REMAP: the 12 that stay
COURSE = {"dev_models": {"scored": 48, "two_versions": 9, "copies": 1}, "number": 4, "waived": [{"name": "X", "cut_off": 1, "replies": 14204}],
          "after": {"run": "x", "trainings": 3, "rows": 12, "models": 4, "met_the_limits": 2}}
SHARED = {"new": set(), "old": {"ds_by0", "ds_by2"}, "by_id": {"ds_cc00"}, "by_picture": set()}


def _before(case: dict) -> tuple[Path, Path]:
    """X3's package of before and the folder that it was built from."""
    out = []
    for name in ("old_pkg", "old_trim"):
        d, t = case["root"] / name, _read(case["x3"] / "export")
        _copy(case["exp"], d)
        t[EMB], t[HEAD] = t[EMB][BEFORE], t[HEAD][BEFORE]
        _write_st(d / "model.safetensors", t)
        cfg = json.loads((case["x3"] / "export" / "config.json").read_text())
        cfg["text_config"]["vocab_size"] = len(BEFORE)
        (d / "config.json").write_text(json.dumps(cfg))
        (d / "vocab_remap.json").write_text(json.dumps({"keep": BEFORE}))
        out.append(d)
    return out[0], out[1]


def _small(case: dict) -> Path:
    """The new weights: the trim of X3's export with a fixed list, after the two training files are there."""
    for n in ("full", "more"):
        (case["root"] / f"{n}.jsonl").write_text(f"{n}\n")
    return _trim(case, case["x3"] / "export", [])


def _record(case: dict, trim: Path | None = None, course: dict = COURSE, **kw) -> Path:
    trim = trim or _small(case)
    before = _before(case) if not (case["root"] / "old_pkg").exists() else (case["root"] / "old_pkg", case["root"] / "old_trim")
    look = {"weights": json.loads(case["earlier"].read_text())["x3_weights"], "rows": 16, "active": R.geometry(before[0])["active"]}          # X3's look: its export, with the size of its package
    facts = {"candidates": {"scored_on_dev": look} | course, "vocabulary": ROUND["vocabulary"], "shared": ROUND["shared"], "by_label": ROUND["by_label"]}
    doc = Q.read(case["x3"] / "export", trim, *before, case["earlier"], case["root"] / "union.meta.jsonl", **{"round_facts": facts, "shared": SHARED, **kw})
    (case["root"] / "fewer_rows.json").write_text(json.dumps(doc))
    return case["root"] / "fewer_rows.json"


def _tested(record: Path, **kw) -> dict:
    """own/prelook.json as the packaging's rows_record.py writes it."""
    return {"candidate": "x3v67", "phase": "own sets", "result": "PASS", "run": {"safetensors": json.loads(record.read_text())["package_weights"]},
            "bars": {"FORMAT": {"replies": 58872, "cut_off": {"total": 0}, "pass2_cut_off": {}}},
            "runs": {"sets": 6, "each": 3, "counting": 9, "replies": 58872, "again": 0, "limits": [1, 5]}} | kw


def _package(case: dict, record: Path, out: str = "pkg", gate: dict | None = None, **kw):
    moe = {"later": record, "kernel": case["moe"]["kernel"], "template_check": case["moe"]["template_check"]} | ({"gate_record": gate} if gate else {})
    where, rep = _build(case["root"], dict(case, exp=case["root"] / "trim", moe=moe), card=dict(case["card"], meta=[case["root"] / "union.meta.jsonl"]), out=case["root"] / out, **kw)
    assert rep["ok"], rep["errors"]
    return where, rep, tuple((where / n).read_text() for n in S.TEXT_FILES)


def test_only_the_lines_that_must_differ_from_the_card_of_x3(x3):  # noqa: F811
    """X3's own package, built as on December 23 (package.fewer_experts), against the same model with fewer rows: which lines are new."""
    was, _ = _build(x3["root"], x3, card=x3["card"], out=x3["root"] / "x3_pkg")
    record = _record(x3)
    out, rep, (card, data, md) = _package(x3, record, gate=_tested(record))
    assert validate(out, final=True)["ok"] and "<<" not in card + data + md
    lines = lambda n: [x for x in (out / n).read_text().split("\n") if x not in (was / n).read_text().split("\n")]  # noqa: E731
    begin = ("  9. The multi-token-prediction head", "- Vocabulary: 12 of the base's 16 rows were kept. ", "- Candidates and the public dev set: ", "- The smaller vocabulary: ", "- Patients shared with validation parts: ")
    assert [next((b for b in begin if x.startswith(b)), x[:80]) for x in lines("README.md")] == list(begin)                                 # both toy packages have 12 rows: the counts are the same
    assert lines("TRAINING_DATA.md")[0].startswith("## Patients shared with validation parts") and data.startswith((was / "TRAINING_DATA.md").read_text().rstrip("\n"))
    other = [x for x in lines("MMBU_EVAL.md") if not x.startswith("- Vocabulary: reduced from 16 to 12 rows")]
    assert not other, other[:2]
    assert "  8. The released weights are the uniform average of these 5 snapshots (weight 1/5 each), without the model of step 6;" in card
    assert "the input embedding and the output projection compared on the rows that the vocabulary reduction kept)" in card
    assert "\n- Fine-tuned on 6 examples rendered from" in card and "different examples" not in card + data and "Repaired" not in card + data and "Corrected answers" not in card + data
    assert "These are the 6 examples of the last training (README.md, change 7). The trainings before it (changes 1, 3 and 4) used 4 of them;" in data
    assert rep["moe"]["stages"] == [] and rep["moe"]["look"] is None


def test_where_the_answers_on_image_metadata_come_from(x3):  # noqa: F811
    for n in ("full", "more"):                                                             # the toy data has no such examples: the first one of both files becomes one
        p = x3["root"] / f"{n}.meta.jsonl"
        rows = [json.loads(x) for x in p.read_text().splitlines()]
        p.write_text("".join(json.dumps(r | ({"task": "metadata"} if r["sample_id"] == "ds_by0" else {})) + "\n" for r in rows))
    record = _record(x3)
    _, _, (card, _, _) = _package(x3, record, gate=_tested(record))
    assert ("- Answers: the datasets' own labels, except that the 1 image-metadata examples take their answers from each dataset's documented properties (modality, submodality, specimen, body part, stain, medical "
            "domain), using the MMBU paper's metadata terms where it has one; in 20 entries the body part, and in 10 entries another of these properties, follows from the dataset's own labels of the image; "
            "rationales are fixed template sentences.") in card


def test_the_words_on_the_candidates_and_on_this_package(x3):  # noqa: F811
    record = _record(x3)
    _, _, (card, _, md) = _package(x3, record, gate=_tested(record))
    g, was = (json.loads(record.read_text())[k] for k in ("geometry", "previous_geometry"))
    assert (was["rows"], g["rows"]) == (14, 12) and was["active"] - g["active"] == 2 * 2 * 4
    assert ("over the whole project we scored 48 Track 3 models on the public MMBU dev set (checkpoints and averages, this model with its whole vocabulary included, and 1 copy of a checkpoint with a reduced "
            "vocabulary), 9 of them on two versions of it") in card
    assert ("one that met our own limits there was then scored once on the dev set (in the last round four models went through the deciding runs on our own sets, two of them met the limits, and only the better one "
            "was scored); for one earlier candidate we waived one of these limits (no cut-off reply; it had 1 of 14,204) after seeing that result and before its dev score.") in card
    assert ("this model was the fourth candidate scored in this way, and it replaced the one before. The fifth was the best model of a further round among those that met our limits on our own validation sets: a plain "
            "average of three models that we had trained further from this one, on examples of the same dataset entries of which a part was new. It did not replace this model: the Track 3 score that we calculated from the "
            "dev set, each model with the active parameters of its package, was lower for it than for this model. The fifth candidate had answered with the vocabulary of 12 rows. This model had answered with its whole "
            f"vocabulary of 16 rows, and we used the {was['active']:,} active parameters of its package of that time, which kept 14 rows. No dev-set item was used for training.\n") in card
    assert (f"- The smaller vocabulary: after that we packed this model again with 12 instead of 14 rows of the vocabulary (change 9), for fewer active parameters ({g['active']:,} instead of {was['active']:,}). Nothing "
            "was trained, and every weight that is left is the same, byte for byte. This package was not scored on the public dev set, and neither was the one with 14 rows, so we cannot show what the smaller vocabulary "
            "changes there. This package only answered the three example items of `MMBU_EVAL.md`") in card
    assert ("This package and the one with 14 rows were each run three times on six of our own validation sets and nine times on a set of counting questions (58,872 replies of this package in all). The mean accuracy "
            "could be at most 1 to 5 points lower, depending on the set and the kind of question;") in card and "This package met all of them." in card
    assert "On the public dev set we scored this model before any row was removed, with all 16 rows (see 'How this model was chosen')." in card and "scored on the public dev set kept" not in card
    assert "every text of this model's training files, the prompts," in md


@pytest.mark.parametrize("course", [{"S": 0.479885}, {"after": COURSE["after"] | {"S": 0.475874}}, {"after": COURSE["after"] | {"met_the_limits": 1}}, {"after": COURSE["after"] | {"models": 1}}])
def test_a_dev_score_has_no_place_in_the_card(x3, course):  # noqa: F811
    """docs/compliance.md, section 10: a record that brings a score of the public dev set stops the build, and so does one whose counts the sentence on the last round does not fit."""
    record = _record(x3, course=COURSE | course)
    with pytest.raises(SystemExit, match="a dev score, or other counts than the card has words for"):
        _package(x3, record, gate=_tested(record))


@pytest.mark.parametrize("course", [{"scored_on_dev": {"rows": 14}}, {"scored_on_dev": {"weights": {"model.safetensors": "00"}}}, {"scored_on_dev": {"active": 1}}, {"after": {"rows": 14}}])
def test_who_was_scored_with_which_vocabulary_is_not_taken_on_trust(x3, course):  # noqa: F811
    """X3's look used its export with every row, and the size of its package of before; the candidate after it had the new list."""
    trim = _small(x3)
    before = _before(x3)
    look = {"weights": json.loads(x3["earlier"].read_text())["x3_weights"], "rows": 16, "active": R.geometry(before[0])["active"]}
    _record(x3, trim)
    with pytest.raises(SystemExit, match="scored on the dev set with its whole vocabulary"):
        _record(x3, trim, course=COURSE | {"scored_on_dev": look | course.get("scored_on_dev", {}), "after": COURSE["after"] | course.get("after", {})})


def test_the_shared_examples_in_one_column(x3):  # noqa: F811
    record = _record(x3)
    _, _, (card, data, _) = _package(x3, record, gate=_tested(record))
    assert ("In 2 of the 3 dataset entries we searched by id and by picture and found 2 examples. In the other 1 entries we searched by id and found 1 examples; a comparison by picture found 0 more. Some cases may "
            "still be missing.") in card and "We counted these examples only on 24 and 25 December 2026, after the trainings of this model." in card
    part = data.split("\n## Patients shared with validation parts\n", 1)[1]
    assert ("| Where and how we searched | Training examples |\n|---|---:|\n| 2 of the 3 dataset entries, by id and by picture | 2 |\n| The other 1 entries, by id | 1 |\n| The same 1 entries, by picture (examples that are "
            "not in the row above) | 0 |\n\n- All these examples are in the data of every training of this model (changes 1, 3, 4 and 7).\n- First row: the examples are from `ds_by` (2). If one image of a patient, "
            "video or scan is the same picture as one that we keep for validation, all examples of this patient, video or scan are counted; the 1 of `ds_by` are of one scan that has only a nearly empty slice in common "
            "with a scan that we keep.\n") in part
    assert KVASIR in part and "asked too rarely" not in part and "Change 9" not in data and "differ by less than 3 of 255 grey levels on average (black borders and the green position picture" in part


def test_open_markers_until_the_runs_are_there(x3):  # noqa: F811
    record = _record(x3)
    out, _, (card, _, md) = _package(x3, record)
    assert card.count("<<FILL IN AT PACKAGING: ") == 1 and "<<FILL IN AT PACKAGING: what the runs of this package on our own validation sets gave" in card and "met all of them" not in card
    assert "<<FILL IN AT PACKAGING: replies of this model that reached the token limit" in md and not validate(out, final=True)["ok"]


def test_cut_off_replies_and_runs_that_broke_off(x3):  # noqa: F811
    record = _record(x3)
    gate = _tested(record)
    gate["bars"]["FORMAT"] = {"replies": 58872, "cut_off": {"total": 2}, "pass2_cut_off": {"a": {"cut": 1, "cut_unparsed": 0}}}
    gate["runs"]["again"] = 1
    _, _, (card, _, md) = _package(x3, record, gate=gate)
    assert "(58,872 replies of this package in all; 1 run that broke off was made again as a whole)" in card
    assert "2 of the model's 58,872 replies (three runs of every set, nine of the counting questions) reached the 4,096-token limit and were cut off: 1 in Pass 1 and 1 in Pass 2 (metadata), of which 0 did not parse." in md


@pytest.mark.parametrize("change, why", [
    ({"result": "FAIL"}, "not the passed comparison"), ({"phase": "prelook"}, "not the passed comparison"), ({"run": {"safetensors": {"model.safetensors": "00"}}}, "not the passed comparison"),
    ({"runs": {"sets": 6, "each": 3, "counting": 9, "replies": 5, "again": 0, "limits": [1, 5]}}, "in how many runs"), ({"runs": {"sets": 6, "each": 3, "counting": 9, "replies": 58872, "again": 0}}, "does not name the limits")])
def test_only_a_passed_comparison_of_these_weights(x3, change, why):  # noqa: F811
    record = _record(x3)
    with pytest.raises(SystemExit, match=why):
        _package(x3, record, gate=_tested(record, **change))


def test_no_dev_look_can_be_claimed(x3):  # noqa: F811
    record = _record(x3)
    moe = {"later": record, "gate_record": _tested(record), "look_record": x3["moe"]["look_record"]}
    with pytest.raises(SystemExit, match="not with \\['look_record'\\]"):
        _build(x3["root"], dict(x3, exp=x3["root"] / "trim", moe=moe), card=dict(x3["card"], meta=[x3["root"] / "union.meta.jsonl"]), out=x3["root"] / "no")


def test_a_tensor_that_is_not_x3s_is_refused(x3):  # noqa: F811
    trim = _small(x3)
    t = _read(trim)
    name = next(n for n in t if n.endswith("mlp.gate.weight"))
    t[name] = t[name] + np.float16(0.5)
    _write_st(trim / "model.safetensors", t)
    with pytest.raises(SystemExit, match="not what it should be"):
        _record(x3, trim)


def test_a_vocabulary_row_that_is_not_x3s_is_refused(x3):  # noqa: F811
    trim = _small(x3)
    t = _read(trim)
    t[HEAD][3] += np.float16(1)
    _write_st(trim / "model.safetensors", t)
    with pytest.raises(SystemExit, match="not what it should be"):
        _record(x3, trim)


def test_a_row_that_the_package_of_before_did_not_have_is_refused(x3):  # noqa: F811
    trim = _small(x3)
    _record(x3, trim)
    (x3["root"] / "old_trim" / "vocab_remap.json").write_text(json.dumps({"keep": [r for r in BEFORE if r != 13] + [11]}))
    with pytest.raises(SystemExit, match="1 of its rows were not in X3's package"):
        _record(x3, trim)


def test_another_model_or_an_unproven_trim_is_refused(x3):  # noqa: F811
    trim = _small(x3)
    rep = json.loads((trim / "trim_report.json").read_text())
    for wrong, why in (({"margin": "ascii"}, "with a fixed list"), ({"proofs": {"ok": False, "corpus": {}}}, "not the proven trim"), ({"source": str(x3["k1"])}, "not the proven trim"),
                       ({"corpus": {"sft_files": rep["corpus"]["sft_files"][:1]}}, "did not read the training files")):
        (trim / "trim_report.json").write_text(json.dumps(rep | wrong))
        with pytest.raises(SystemExit, match=why):
            _record(x3, trim)
    (trim / "trim_report.json").write_text(json.dumps(rep))
    doc = json.loads(x3["earlier"].read_text())
    x3["earlier"].write_text(json.dumps(doc | {"x3": str(x3["k1"])}))
    with pytest.raises(SystemExit, match="not X3's export"):
        _record(x3, trim)


def test_other_weights_or_another_record_stop_the_build(x3):  # noqa: F811
    record = _record(x3)
    t = _read(x3["root"] / "trim")
    t["model.visual.patch_embed.proj.weight"] = t["model.visual.patch_embed.proj.weight"] * np.float16(2)
    keep = (x3["root"] / "trim" / "model.safetensors").read_bytes()
    _write_st(x3["root"] / "trim" / "model.safetensors", t)
    with pytest.raises(SystemExit, match="are not those that were compared"):
        _package(x3, record)
    (x3["root"] / "trim" / "model.safetensors").write_bytes(keep)
    doc = json.loads(record.read_text())
    record.write_text(json.dumps(doc | {"earlier_sha256": "00"}))
    with pytest.raises(SystemExit, match="earlier.json changed"):
        _package(x3, record)


def test_both_kinds_have_the_same_functions():
    """package.model_card.later_words picks one of the two modules: every function that the card asks for is in both."""
    source = "".join(Path(m.__file__).read_text() for m in (M, S))
    asked = set(re.findall(r'_later\(moe, "(\w+)"', source)) | set(re.findall(r"_later\(moe, '(\w+)'", source)) | {"stages", "vocabulary_change", "vocabulary_note", "layers_clause", "data_note", "check_inputs", "context"}
    assert len(asked) >= 14 and not [(m.__name__, n) for m in (R, Q) for n in asked if not callable(getattr(m, n, None))]
    assert M.later_words({"later": {"kind": Q.KIND}}) is Q and M.later_words({"later": {"kind": "mmbu_later_rounds"}}) is R
