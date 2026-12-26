"""X3 itself, packed again with fewer rows of its vocabulary (package/fewer_rows.py; docs/addendum_x3_small_vocabulary_2026-12-25.md). Made-up records on the toy model of
test_submission_later.py; CPU only, no dev data.
- the texts are X3's own, except the vocabulary, the counts, the candidates after it, the use of the dev set, this package and the shared patients;
- what the package was asked on the dev set for its three examples is read from the record of that step, and so is whether the package of before had answered the same items;
- the former test cases that KiTS23 released as training cases are named with the counts of the record, and no other kind of card names them;
- nothing may have been trained, no row may be new, no dev look may be claimed; a record that does not support a sentence stops the build."""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from package import fewer_rows as Q
from package import later_rounds as R
from package import model_card as M
from package import submission as S
from package.validate_submission import validate
from tests.test_submission_final import COMMIT, _doc
from tests.test_submission_later import KVASIR, ROUND, _copy, _trim, x3  # noqa: F401
from tests.test_submission_moe import EMB, HEAD, REMAP, _build, _read, _write_st

BEFORE = sorted({*REMAP, 9, 10})                                                            # the 14 of 16 rows that X3's package had; REMAP: the 12 that stay
COURSE = {"dev_models": {"scored": 48, "two_versions": 9, "copies": 1}, "number": 4, "waived": [{"name": "X", "cut_off": 1, "replies": 14204}],
          "after": {"run": "x", "trainings": 3, "rows": 12, "models": 4, "met_the_limits": 2}, "loosened": {"datasets": 9, "left_out": 2, "missed_over_all": True, "cut_off": [1, 2, 0],
                       "when": ["2026-12-23T09:21:58+01:00", "2026-12-23T10:22:03+01:00", "2026-12-23T11:38:10+01:00", "2026-12-23T11:55:00+01:00"]},
          "other_uses": {"scale": ["experts per token", "vocabulary rows"], "never_trained": 0.5, "new_to_us": 0.53}}
UNEVEN = {"first": {"entries": 475, "above": 7, "highest": ["ds_z", 84], "share": 0.4, "without": 1.07}, "second": {"entries": 464, "above": 4, "highest": ["ds_z", 88], "share": 0.49, "without": 0.9},
          "lists_came_later": True, "only_validation": 11, "word": "bouton", "definitions": 5.1}
ASKED = {"rule": "3. Probe: the first 16 pool items of each task type in that order; Pass 1 of all probes as one batch, then Pass 2 as one batch, then every request again one at a time. 4. Stable: the Pass-1 and the Pass-2 "
                 "reply each byte-identical batched and one at a time.", "summary": "a rule summary.", "probe_per_type": 16, "probed": {"items": 64, "by_task_type": {k: 16 for k in "abcd"}},
         "stable": {"items": 35, "by_task_type": {"a": 35}}, "batched_equals_one_at_a_time": {"pass1": "60/64", "pass2": "36/64"}}
COURSE["asked_before"] = Q.asked({"selection": ASKED, "dev_snapshot": {"commit": COMMIT}})
SHARED = {"new": set(), "old": {"ds_by0", "ds_by2"}, "by_id": {"ds_cc00"}, "by_picture": set()}
FORMER = {"KiTS19": {"cases": 82, "examples": 1054}, "KNIGHT": {"cases": 86, "examples": 937}}
KIDNEYS = "former test cases of two earlier kidney CT challenges in the KiTS23 training set (82 cases of KiTS19 and 86 of KNIGHT; KiTS23 released them as training cases)"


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
    facts = {"candidates": {"scored_on_dev": look} | course, "vocabulary": ROUND["vocabulary"] | {"uneven": UNEVEN}, "shared": ROUND["shared"], "by_label": ROUND["by_label"], "former_tests": {}}                   # {}: the toy data has no case of KiTS23
    doc = Q.read(case["x3"] / "export", trim, *before, case["earlier"], case["root"] / "union.meta.jsonl", **{"round_facts": facts, "shared": SHARED, **kw})
    (case["root"] / "fewer_rows.json").write_text(json.dumps(doc))
    return case["root"] / "fewer_rows.json"


def _tested(record: Path, **kw) -> dict:
    """own/prelook.json as the packaging's rows_record.py writes it."""
    return {"candidate": "x3v67", "phase": "own sets", "result": "PASS", "run": {"safetensors": json.loads(record.read_text())["package_weights"]},
            "bars": {"FORMAT": {"replies": 58872, "cut_off": {"total": 0}, "pass2_cut_off": {}}},
            "runs": {"sets": 6, "each": 3, "counting": 9, "replies": 58872, "again": 0, "limits": [1, 5]}} | kw


def _examples(weights: dict, **selection) -> dict:
    """The record of the example step (eval/harness_replica/sanity/dev_examples.py); selection: what it says otherwise."""
    return _doc(weights, dict(S.YAML_DEFAULTS, team_name="Mithrl")) | {"selection": ASKED | selection}


def _package(case: dict, record: Path, out: str = "pkg", gate: dict | None = None, card: dict | None = None, **kw):
    moe = {"later": record, "kernel": case["moe"]["kernel"], "template_check": case["moe"]["template_check"]} | ({"gate_record": gate} if gate else {})
    kw = {"dev_examples": _examples(S.weights_sha256(case["root"] / "trim"))} | kw
    where, rep = _build(case["root"], dict(case, exp=case["root"] / "trim", moe=moe), card=dict(case["card"], meta=[case["root"] / "union.meta.jsonl"]) | (card or {}), out=case["root"] / out, **kw)
    assert rep["ok"], rep["errors"]
    return where, rep, tuple((where / n).read_text() for n in S.TEXT_FILES)


def test_only_the_lines_that_must_differ_from_the_card_of_x3(x3):  # noqa: F811
    """X3's own package, built as on December 23 (package.fewer_experts), against the same model with fewer rows: which lines are new."""
    was, _ = _build(x3["root"], x3, card=x3["card"], out=x3["root"] / "x3_pkg")
    record = _record(x3)
    out, rep, (card, data, md) = _package(x3, record, gate=_tested(record))
    assert validate(out, final=True)["ok"] and "<<" not in card + data + md
    lines = lambda n: [x for x in (out / n).read_text().split("\n") if x not in (was / n).read_text().split("\n")]  # noqa: E731
    begin = ("  6. Fewer experts per token: ", "  9. The multi-token-prediction head", "- Vocabulary: 12 of the base's 16 rows were kept. ", "- Candidates and the public dev set: ", "- Limits that we loosened for this model: ",
             "- The smaller vocabulary: ", "- Other uses of the public dev set, ", "- Patients shared with validation parts: ")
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
    assert ("In the last rounds of our work each Track 3 candidate was first tested on our own validation sets, and one that met our own limits there was then scored once on the dev set (in the last round four models went through the deciding runs on our own sets, two of them met the limits, and only the better one "
            "was scored); for one earlier candidate we waived one of these limits (no cut-off reply; it had 1 of 14,204) after seeing that result and before its dev score.") in card
    assert ("this model was the fourth candidate scored in this way, and it replaced the one before. The fifth was the best model of a further round among those that met our limits on our own validation sets: a plain "
            "average of three models that we had trained further from this one, on examples of the same dataset entries of which a part was new. It did not replace this model: the Track 3 score that we calculated from the "
            "dev set, each model with the active parameters of its package, was lower for it than for this model. The fifth candidate had answered with the vocabulary of 12 rows. This model had answered with its whole "
            f"vocabulary of 16 rows, and we used the {was['active']:,} active parameters of its package of that time, which kept 14 rows. No dev-set item was used for training.\n") in card
    assert (f"- The smaller vocabulary: after that we packed this model again with 12 instead of 14 rows of the vocabulary (change 9), for fewer active parameters ({g['active']:,} instead of {was['active']:,}). Nothing "
            "was trained, and every weight that is left is the same, byte for byte. This package was not scored on the public dev set, and neither was the one with 14 rows, so we cannot show what the smaller vocabulary "
            "changes there. The only run of this package on the dev set was for the three example items of `MMBU_EVAL.md`, which the Submission Guide asks for: it answered 64 items (the first 16 of each of four task types in a "
            "fixed order), each request twice, and a rule fixed in code picked three whose replies were the same both times. The package with 14 rows had answered the same 64 items for its "
            "own examples. No reply was scored, and none was used to choose a model or a setting. The list of rows had been "
            "fixed before the fifth candidate was scored on the dev set. Before any test of this package") in card
    assert ("\n- Limits that we loosened for this model: before its last training (change 7) we changed two of the limits on our own validation sets. The limit for datasets that we never trained on had covered nine datasets; "
            "from then on it left out two of them, because our models answered these two no better than by guessing. Over all nine, this model would have missed the earlier limit. The other limit allowed two cut-off replies "
            "instead of one; this model had none then. We proposed these changes when we knew the results of the model before this one, its dev score included. When we approved them, we also knew how this model did with 1 "
            "experts per token on our own validation sets, before its last training.\n- The smaller vocabulary: ") in card                                                          # the toy model has 1 expert per token
    assert ("\n- Other uses of the public dev set, besides the search for copies (see 'Exclusions' under Training data): aggregate statistics of it, without the text of any item, set defaults for how our training examples and "
            "some of our own validation questions are made, among them the image size, the JPEG quality, the look of the boxes and masks drawn on images and the number of answer options. How the aggregate scores had changed "
            "after two earlier additions of datasets informed how large each dataset added for the last training could be. We also used aggregate scores to find weak areas, which we then investigated on our own validation sets, and to estimate which further changes were worth trying. Aggregate dev scores of our models also served as the scale when we decided how much accuracy we "
            "could give up for a smaller size: for the number of experts per token and for the number of vocabulary rows (the rows themselves were not chosen by these scores). And the weighted mean with which we ranked "
            "models on our own validation sets in the last round gives half of its weight to datasets that we never trained on, because we had estimated, with the help of an aggregate dev score, that about half of the "
            "benchmark comes from datasets that are new to our models. We also checked the format of our replies on the dev set. And many of our training prompts repeat, word for word, the prompt format that is published on "
            "the dev set's card.\n\n## Licence\n") in card
    assert ("This package and the one with 14 rows were each run three times on six of our own validation sets and nine times on a set of counting questions (58,872 replies of this package in all). The mean accuracy "
            "could be at most 1 to 5 points lower, depending on the set and the kind of question;") in card and "This package met all of them." in card
    assert ("the higher result of two calculations). This estimate has three weaknesses. The public word lists were added after the first results of this test were known, so they may fit it too well; without the rows from these lists, "
            "the punctuation and the words of the paper, the share was 1.07% in one calculation and 0.90% in the other. Our own questions share their wording, so the list still holds most question words of a dataset that is "
            "left out; text by other authors needs removed rows more often, for example about 5% of WordNet's definitions of diseases and other states. And the share is very uneven: in one calculation it was above 1% for only 7 of 475 dataset entries (the 475 "
            "include 11 that we use only for validation), in the other for 4 of 464, but for one entry, `ds_z`, it was 84% and 88%, because of the word 'bouton'. On the public dev set we scored this model before any row was removed, "
            "with all 16 rows (see 'How this model was chosen').") in card
    assert "scored on the public dev set kept" not in card and all("No text of an item of the public dev set was used." in x and "No text of the public dev set" not in x for x in (card, md))
    assert "How 1 was chosen: see 'How this model was chosen' below." in card and "in README.md." not in card and "How 1 was chosen: see 'How this model was chosen' in README.md; (7)" in md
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


def test_what_the_example_step_asked_comes_from_its_record(x3):  # noqa: F811
    """The card had said that the package answered only the three items that MMBU_EVAL.md shows. The numbers are read from the record of the step now; without it the place stays open."""
    trim = _small(x3)
    weights = S.weights_sha256(trim)
    fewer = _examples(weights, probe_per_type=8, probed={"items": 24, "by_task_type": {k: 8 for k in "abc"}}, batched_equals_one_at_a_time={"pass1": "20/24", "pass2": "9/24"}, rule=ASKED["rule"].replace("16", "8"))
    record = _record(x3, trim, course=COURSE | {"asked_before": Q.asked(fewer)})
    _, rep, (card, _, _) = _package(x3, record, gate=_tested(record), dev_examples=fewer)
    assert "it answered 24 items (the first 8 of each of three task types in a fixed order), each request twice, and a rule fixed in code picked three" in card and "had answered the same 24 items for its own examples. No reply was scored" in card
    assert rep["moe"]["dev_step"] == {"items": 24, "types": 3, "each": 8, "shown": 3}
    out, _, (card, _, _) = _package(x3, record, out="open", gate=_tested(record), dev_examples=None)
    assert "changes there. <<FILL IN AT PACKAGING: what the run for the three example items of MMBU_EVAL.md asked this package on the dev set (--dev-examples)>>. The list of rows had been fixed" in card
    assert not validate(out, final=True)["ok"]


@pytest.mark.parametrize("change", [{"probed": {"items": 65, "by_task_type": {k: 16 for k in "abcd"}}}, {"probed": {"items": 64, "by_task_type": {"a": 20, "b": 12, "c": 16, "d": 16}}}, {"probe_per_type": 15},
                                    {"stable": {"items": 2}}, {"batched_equals_one_at_a_time": {"pass1": "60/64"}}, {"batched_equals_one_at_a_time": {"pass1": "60/64", "pass2": "2/3"}},
                                    {"rule": ASKED["rule"].replace("then every request again one at a time", "")}, {"rule": ASKED["rule"].replace("16", "20")}])
def test_another_example_step_than_the_card_describes_is_refused(x3, change):  # noqa: F811
    record = _record(x3)
    with pytest.raises(SystemExit, match="the example step: the card says that it asked the same number"):
        _package(x3, record, gate=_tested(record), dev_examples=_examples(S.weights_sha256(x3["root"] / "trim"), **change))
    bare = _doc(S.weights_sha256(x3["root"] / "trim"), dict(S.YAML_DEFAULTS, team_name="Mithrl"))
    with pytest.raises(SystemExit, match="does not say what it asked on the dev set"):
        _package(x3, record, out="bare", gate=_tested(record), dev_examples=bare)


@pytest.mark.parametrize("change", [{"order_salt": "another order"}, {"excluded_task_types": ["counting"]}, {"rule": ASKED["rule"] + " 5. Another step."}])
def test_the_package_of_before_had_answered_the_same_items(x3, change):  # noqa: F811
    """The card says so: both records must name the same rule, order, task types and version of the dev set."""
    record = _record(x3)
    with pytest.raises(SystemExit, match="the package of before had answered the same items"):
        _package(x3, record, gate=_tested(record), dev_examples=_examples(S.weights_sha256(x3["root"] / "trim"), **change))
    asked = Q.asked(_examples({}))
    assert asked == COURSE["asked_before"] and asked != Q.asked(_examples({}) | {"dev_snapshot": {"commit": "0" * 40}}) and not {"examples", "dev_item_id"} & set(asked)


@pytest.mark.parametrize("x", [{"cut_off": [1, 2, 1]}, {"cut_off": [0, 2, 0]}, {"missed_over_all": False}, {"left_out": 0}, {"left_out": 9}, {"when": COURSE["loosened"]["when"][:3]},
                               {"when": [COURSE["loosened"]["when"][i] for i in (1, 0, 2, 3)]}, {"when": [COURSE["loosened"]["when"][i] for i in (0, 2, 1, 3)]}, {"when": [COURSE["loosened"]["when"][i] for i in (0, 1, 3, 2)]}])
def test_other_limits_than_the_card_describes_are_refused(x3, x):  # noqa: F811
    record = _record(x3, course=COURSE | {"loosened": COURSE["loosened"] | x})
    with pytest.raises(SystemExit, match="the limits that were loosened"):
        _package(x3, record, gate=_tested(record))


@pytest.mark.parametrize("x", [{"scale": ["experts per token"]}, {"scale": []}, {"never_trained": 0.4}, {"never_trained": 0.6}, {"new_to_us": 0.3}, {"new_to_us": 0.7}])
def test_other_uses_than_the_records_show_are_refused(x):
    with pytest.raises(SystemExit, match="the other uses of the dev set"):
        Q.other_uses(COURSE["other_uses"] | x)
    assert not re.search(r"0\.\d|\d%", Q.other_uses(COURSE["other_uses"]))                            # no score and no estimate is printed


@pytest.mark.parametrize("x", [{"definitions": 0.4}, {"first": UNEVEN["first"] | {"above": 70}}, {"second": UNEVEN["second"] | {"highest": ["ds_y", 88]}}, {"second": UNEVEN["second"] | {"highest": ["ds_z", 8]}},
                               {"lists_came_later": False}, {"first": UNEVEN["first"] | {"without": 0.4}}, {"second": UNEVEN["second"] | {"without": 0.3}}])
def test_the_limits_of_the_share_fit_the_calculation(x):
    with pytest.raises(SystemExit, match="the share of removed rows"):
        Q.share_limits(UNEVEN | x)


def test_word_only_with_the_words_of_the_user(x3, monkeypatch):  # noqa: F811
    """WORD's page names GPL-3.0 and limits the data to research: the card names it next to the GPL data only with the user's recorded decision."""
    monkeypatch.setattr(M, "WORD", "ds_by")                                               # an entry of the toy data stands for it
    record, yes = _record(x3), {"approved": True, "at": "2026-12-25T21:00:00+01:00", "words": "yes, name it"}
    _, _, (without, data, _) = _package(x3, record, gate=_tested(record))
    _, _, (card, same, _) = _package(x3, record, out="word", gate=_tested(record), card={"word_licence": yes})
    line, before = (next((x for x in c.split("\n") if "were used for training. If model weights were considered" in x), "") for c in (card, without))
    assert "one dataset whose page names GPL-3.0 and also limits the data to research (`word_organs`) were used for training. " in line and "copyleft" in line.split(":")[0].lower() and "GPL licence" in line
    assert "word_organs" not in without + data + same and "GPL" not in before and same == data
    assert [x for x in card.split("\n") if x not in without.split("\n")] == [line]
    for wrong in ({}, yes | {"approved": "yes"}, yes | {"at": "2026-12-25T21:00:00"}, yes | {"at": "2099-01-01T00:00:00+01:00"}, yes | {"words": " "}):
        with pytest.raises(SystemExit, match="--word-licence needs approved: true"):
            M.word_decision(wrong)


def test_corrections_for_readers_replace_whole_texts_only(x3):  # noqa: F811
    """package.submission --reader-fixes: names, split phrases and attributions of the data list, and a section for its end; the records keep their texts, the card does not change."""
    record = _record(x3)
    _, _, (before, data, _) = _package(x3, record, gate=_tested(record))
    row = next(x for x in data.split("\n") if x.startswith("| ") and " (`ds_by`) | " in x).split(" | ")
    credit = next(x for x in data.split("\n") if x.startswith("- `ds_by`: ")).removeprefix("- `ds_by`: ")
    name, split = row[0].removeprefix("| ").removesuffix(" (`ds_by`)"), row[3]
    doc = {"entries": {"ds_by": {"name": {"old": name, "new": "A clearer name"}, "split": {"old": split, "new": "official training split; holdout by slide"}, "attribution": {"old": credit, "new": "A credit"}}},
           "sections": ["## Pages of the images\n\n000001 000002\n"]}
    _, _, (card, fixed, _) = _package(x3, record, out="fixed", gate=_tested(record), card={"reader_fixes": doc})
    assert card == before and fixed.endswith("\n\n## Pages of the images\n\n000001 000002\n")
    want = data.replace(f"| {name} (`ds_by`)", "| A clearer name (`ds_by`)").replace(" | ".join(row[1:4]), " | ".join([*row[1:3], "official training split; holdout by slide"]), 1).replace(f"- `ds_by`: {credit}", "- `ds_by`: A credit")
    assert fixed == want + "\n## Pages of the images\n\n000001 000002\n"
    disc = {"datasets": [{"dataset_id": "ds_by", "name": "A clearer name", "split": "official training split; holdout by slide", "attribution": "A credit"}]}
    assert M.reader_fixes(disc, doc)["datasets"] == disc["datasets"]                                            # a second time changes nothing
    e = doc["entries"]["ds_by"]
    for wrong, why in (({"ds_by": e | {"name": {"old": "another", "new": "x"}}}, "its name is not the text"), ({"ds_by": {"licence": {"old": "a", "new": "b"}}}, "licence is not a text of the list that may be corrected"), ({"ds_none": e}, "not in the training data"),
                       ({"ds_by": {"attribution": {"old": credit, "new": " "}}}, "its attribution is not the text"), ({"ds_by": {"attribution": {"old": credit, "new": "two\nlines"}}}, "its attribution is not the text")):
        with pytest.raises(SystemExit, match=why):
            _package(x3, record, out="wrong", gate=_tested(record), card={"reader_fixes": {"entries": wrong, "sections": []}})
        shutil.rmtree(x3["root"] / "wrong", ignore_errors=True)
    with pytest.raises(SystemExit, match="a section without a heading"):
        _package(x3, record, out="wrong", gate=_tested(record), card={"reader_fixes": {"entries": {}, "sections": ["no heading"]}})
    shutil.rmtree(x3["root"] / "wrong", ignore_errors=True)
    with pytest.raises(ValueError, match="private reference"):
        _package(x3, record, out="wrong", gate=_tested(record), card={"reader_fixes": {"entries": {"ds_by": {"attribution": {"old": credit, "new": "see /home/x/y"}}}}})


def _with_former(record: Path, count) -> Path:
    """The record with another count of the former test cases (None: a record from before they were counted)."""
    doc = json.loads(record.read_text())
    doc["round"].pop("former_tests", None)
    record.write_text(json.dumps(doc | {"round": doc["round"] | ({} if count is None else {"former_tests": count})}))
    return record


def test_former_test_cases_that_kits23_released_as_training_cases(x3, monkeypatch):  # noqa: F811
    """Both texts name them among the images that other datasets use for evaluation, before the videos of Cholec80, with the counts of the record; nothing else changes."""
    record = _record(x3)
    _, _, without = _package(x3, record, gate=_tested(record))
    assert not any("KiTS" in x for x in without)
    monkeypatch.setattr(Q, "KITS23", ("ds_by",))                                          # an entry of the toy data stands for it
    _, _, named = _package(x3, _with_former(record, FORMER), out="former", gate=_tested(record))
    cross = f"Some official training sets also contain images that other datasets use for evaluation, and we trained on some of those: {KIDNEYS}. "
    new = [[x for x in a.split("\n") if x not in b.split("\n")] for a, b in zip(named, without)]
    assert [len(x) for x in new] == [1, 1, 0] and all(x.count(KIDNEYS) == 1 for x in (named[0], named[1])) and new[0][0].startswith("- Splits: ") and new[1][0].startswith("3 datasets, 6 training examples. ")
    assert f"{cross}Images of the test half of an endoscopy challenge of 2017" in new[0][0] and new[1][0].endswith(f'{cross}More cases are listed under "Patients shared with validation parts".')


def test_the_place_of_the_former_test_cases_in_the_approved_sentence():
    ids = ["isic2018_task1_2", "isic2019", "isic2016_task1_3", "cholec80_phase", "kits23_segmentation"]
    disc = {"datasets": [{"dataset_id": d} for d in ids]}
    said, cholec = M.cross_use_sentence(disc), ", and Cholec80 training videos that are validation videos of other datasets"
    assert said.count(cholec) == 1 and "KiTS" not in said                                 # a card that does not count them keeps the sentence of December 22
    moe = {"later": {"kind": Q.KIND, "round": {"former_tests": FORMER}}}
    assert Q.former_tests(moe, disc) == KIDNEYS
    assert M.cross_use_sentence(disc | {"former_tests": KIDNEYS}) == said.replace(cholec, f", {KIDNEYS}{cholec}") and M.cross_use_sentence(disc | {"former_tests": ""}) == said
    assert R.former_tests({"later": {"kind": "mmbu_later_rounds", "round": {"former_tests": FORMER}}}, disc) == ""


@pytest.mark.parametrize("count", [None, {}, [], 82, {"KiTS19": 82, "KNIGHT": 86}, {"KiTS19": FORMER["KiTS19"]}, FORMER | {"PI-CAI": FORMER["KNIGHT"]}, FORMER | {"KNIGHT": {"cases": 0, "examples": 0}},
                                   FORMER | {"KNIGHT": {"cases": 1, "examples": 9}}, FORMER | {"KNIGHT": {"cases": "86", "examples": 937}}, FORMER | {"KNIGHT": {"cases": True, "examples": 937}},
                                   FORMER | {"KNIGHT": {"cases": 86, "examples": 85}}, FORMER | {"KNIGHT": {"cases": 86}}])
def test_a_record_without_the_right_count_of_former_test_cases_stops_the_build(x3, monkeypatch, count):  # noqa: F811
    """With KiTS23 in the training data the card must name them: a record from before the count, an empty one or another form is refused, and so is a count without KiTS23 in the data."""
    record = _with_former(_record(x3), count)
    monkeypatch.setattr(Q, "KITS23", ("ds_by",))
    with pytest.raises(SystemExit, match="former test cases"):
        _package(x3, record, gate=_tested(record))
    monkeypatch.setattr(Q, "KITS23", ("kits23_segmentation",))
    shutil.rmtree(x3["root"] / "pkg", ignore_errors=True)
    if count == {}:
        _package(x3, record, gate=_tested(record))
    else:
        with pytest.raises(SystemExit, match="former test cases"):
            _package(x3, _with_former(record, count or FORMER), gate=_tested(record))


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
    out, _, (card, _, md) = _package(x3, record, dev_examples=None)
    assert card.count("<<FILL IN AT PACKAGING: ") == 2 and "<<FILL IN AT PACKAGING: what the run for the three example items of MMBU_EVAL.md asked this package" in card and "<<FILL IN AT PACKAGING: what the runs of this package on our own validation sets gave" in card and "met all of them" not in card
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
