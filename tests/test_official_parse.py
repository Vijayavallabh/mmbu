"""Official output parsing (Submission Guide "Output parsing") and the scoring built on it."""
import json

from eval.harness_replica import official_parse as OP
from eval.harness_replica.official_score import (VerdictCache, exact_match, expand_variants, judge_prompt,
                                                 meta_field_credit, needs_judge, pass1_correct)
from eval.harness_replica.prompts import PASS1_ANSWER_KEY, PASS1_CONTAINER, pass1_messages, pass2_messages

FA = {"final_answer": "melanoma", "rationale": "Asymmetric pigmented lesion."}


def p1(raw, **kw):
    return OP.parse_pass1(raw, "final_answer", **kw)


# --- extraction rules -------------------------------------------------------------------------------------------------
def test_plain_object():
    r = p1(json.dumps(FA))
    assert r.ok and r.text == "melanoma" and r.n_objects == 1


def test_json_inside_code_fence():
    r = p1("```json\n" + json.dumps(FA) + "\n```")
    assert r.ok and r.text == "melanoma"
    assert p1("Here you go:\n```\n" + json.dumps(FA) + "\n```\nDone.").text == "melanoma"


def test_last_of_two_objects_is_scored():
    raw = '{"final_answer": "nevus", "rationale": "draft"}\nOn reflection:\n{"final_answer": "melanoma", "rationale": "x"}'
    r = p1(raw)
    assert r.ok and r.text == "melanoma" and r.n_objects == 2


def test_last_object_without_answer_key_scores_zero_even_if_an_earlier_one_has_it():
    raw = '{"final_answer": "melanoma"} {"note": "done"}'
    assert p1(raw).status == "missing_answer_key"


def test_trailing_and_leading_prose():
    r = p1('Looking at the lesion... ' + json.dumps(FA) + ' I hope this helps!')
    assert r.ok and r.text == "melanoma"


def test_nested_braces_inside_strings():
    raw = json.dumps({"rationale": "the {border} is } irregular {", "final_answer": "melanoma {in situ}"})
    r = p1(raw)
    assert r.ok and r.text == "melanoma {in situ}" and r.n_objects == 1


def test_nested_object_belongs_to_parent():
    raw = json.dumps({"final_answer": "melanoma", "evidence": {"color": "brown", "detail": {"a": 1}}})
    r = p1(raw)
    assert r.ok and r.n_objects == 1


def test_think_block_removed():
    raw = '<think>\nMaybe {"final_answer": "nevus"}?\n</think>\n\n' + json.dumps(FA)
    r = p1(raw)
    assert r.ok and r.text == "melanoma" and r.think == "block"
    # the only object sits inside the think block -> nothing left -> 0
    assert p1('<think>{"final_answer": "nevus"}</think>\nmelanoma').status == "no_json_object:plain_text"


def test_orphan_close_and_unclosed_think():
    # thinking-default template: the prompt opened <think>; the reply closes it
    raw = 'Let me think. {"final_answer": "nevus"} is wrong.\n</think>\n\n' + json.dumps(FA)
    assert p1(raw).text == "melanoma" and p1(raw).think == "orphan_close"
    assert p1(raw, opened_think=True).text == "melanoma"
    # truncated inside the thinking: a draft object there is not scored
    assert p1('Draft: {"final_answer": "nevus"} hmm', opened_think=True).status == "unclosed_think"
    assert p1('<think>still thinking {"final_answer": "nevus"}').status == "unclosed_think"
    assert p1("<think>done</think>   ").status == "empty_after_think"


def test_no_fallback_to_raw_reply():
    assert p1("melanoma").status == "no_json_object:plain_text"
    assert p1("Rationale.\n<answer>melanoma</answer>").status == "no_json_object:answer_tags"
    assert p1('{"final_answer": "melanoma", "rationale": "trunc').status == "no_json_object:malformed_json"
    assert p1("I'm sorry, I cannot determine this from the image.").status == "no_json_object:refusal"
    assert p1('"melanoma"').status == "no_json_object:non_object_json"
    assert p1("[10, 20, 30, 40]").status == "no_json_object:non_object_json"
    assert p1("").status == "empty_reply" and p1(None).status == "empty_reply"
    assert p1("{'final_answer': 'melanoma'}").status == "no_json_object:malformed_json"   # Python dict, not JSON


def test_answer_key_is_strict():
    assert p1('{"answer": "melanoma", "rationale": "x"}').status == "other_answer_key"
    assert p1('{"label": "melanoma"}').status == "missing_answer_key"
    assert p1('{"final_answer": "", "rationale": "x"}').status == "empty_answer"
    assert p1('{"final_answer": null}').status == "empty_answer"
    assert OP.parse_pass1('{"answer": "melanoma"}', "answer").text == "melanoma"


def test_answer_values_serialised_for_the_judge():
    assert p1('{"final_answer": 12}').text == "12"
    assert p1('{"final_answer": ["effusion", "cardiomegaly"]}').text == "effusion, cardiomegaly"
    assert p1('{"final_answer": [10, 20, 30, 40]}').text == "[10, 20, 30, 40]"


def test_rationale_is_never_the_answer():
    r = p1('{"rationale": "This is melanoma.", "final_answer": "nevus"}')
    assert r.text == "nevus"


def test_replica_pass1_prompt_asks_for_the_parsed_key():
    assert PASS1_CONTAINER == "final_answer_rationale" and PASS1_ANSWER_KEY == "final_answer"
    msgs = pass1_messages("What lesion is shown?", "classification | derm")
    assert '"final_answer"' in msgs[-1]["content"]


# --- detection ----------------------------------------------------------------------------------------------------
def test_boxes_from_answer():
    assert OP.boxes_from_answer([10, 20, 30, 40]) == ([(10.0, 20.0, 30.0, 40.0)], "ok")
    assert OP.boxes_from_answer([[1, 2, 3, 4], [5, 6, 7, 8]])[0] == [(1, 2, 3, 4), (5, 6, 7, 8)]
    assert OP.boxes_from_answer("[10, 20, 30, 40]") == ([(10.0, 20.0, 30.0, 40.0)], "ok:string_encoded")
    for bad in ([10, 20, 30], ["10", 20, 30, 40], "box at 10,20", [10, 20, 0, 0], {"x": 1}, [], None, True):
        assert OP.boxes_from_answer(bad) == ([], "invalid_box")


def test_detection_iou_threshold_in_code():
    item = {"task": "object detection | polyp", "answer": "[100, 100, 100, 100]", "gt_boxes": [[100, 100, 100, 100]]}
    hit = p1('{"final_answer": [110, 110, 100, 100], "rationale": "r"}')        # IoU 0.68
    miss = p1('{"final_answer": [150, 150, 100, 100], "rationale": "r"}')       # IoU 0.14
    norm = p1('{"final_answer": [0.1, 0.1, 0.1, 0.1], "rationale": "r"}')        # normalized coords: no conversion
    assert pass1_correct(item, hit, None) and not pass1_correct(item, miss, None)
    assert not pass1_correct(item, norm, None)
    assert not needs_judge(item, hit)                                            # detection never goes to the judge
    multi = p1('{"final_answer": [[0, 0, 5, 5], [100, 100, 100, 100]]}')
    assert pass1_correct(item, multi, None)                                      # max IoU over boxes


# --- Pass 2 -------------------------------------------------------------------------------------------------------
FIELDS = ["modality", "body part", "medical domain"]


def test_pass2_official_schema_spaces_or_underscores():
    raw = json.dumps({"predicted_metadata": {"modality": "mri", "body_part": "brain", "medical domain": "radiology"},
                      "perception_rationale": "Axial MR slice."})
    r = OP.parse_pass2(raw, FIELDS)
    assert r.ok and r.values == {"modality": "mri", "body part": "brain", "medical domain": "radiology"}
    r2 = OP.parse_pass2(raw, ["modality", "body_part", "medical_domain"])
    assert r2.values["body_part"] == "brain"


def test_pass2_flat_object_scores_zero():
    raw = json.dumps({"modality": "mri", "body_part": "brain", "medical_domain": "radiology"})
    r = OP.parse_pass2(raw, FIELDS)
    assert r.status == "flat_metadata_object" and all(v is None for v in r.values.values())
    assert OP.parse_pass2('{"foo": 1}', FIELDS).status == "missing_predicted_metadata"
    assert OP.parse_pass2('{"predicted_metadata": "mri"}', FIELDS).status == "predicted_metadata_not_object"


def test_pass2_unknown_missing_and_case():
    raw = json.dumps({"predicted_metadata": {"modality": "Unknown", "Body Part": "brain"}})
    r = OP.parse_pass2(raw, FIELDS)
    assert r.field_status == {"modality": "unknown", "body part": "key_case_mismatch", "medical domain": "missing"}
    assert all(v is None for v in r.values.values())
    assert OP.parse_pass2('{"predicted_metadata": {"modality": "unknown."}}', ["modality"]).field_status == \
        {"modality": "unknown"}


def test_pass2_last_object_and_fences_and_think():
    good = {"predicted_metadata": {"modality": "ct"}, "perception_rationale": "r"}
    raw = '<think>{"predicted_metadata": {"modality": "mri"}}</think>```json\n' + json.dumps(good) + "\n```"
    assert OP.parse_pass2(raw, ["modality"]).values == {"modality": "ct"}
    two = json.dumps(good) + "\n" + json.dumps({"modality": "mri"})      # last object is flat -> 0
    assert OP.parse_pass2(two, ["modality"]).status == "flat_metadata_object"


def test_pass2_list_values_and_prompt():
    raw = json.dumps({"predicted_metadata": {"medical domain": ["radiology", "oncology"]}})
    assert OP.parse_pass2(raw, ["medical domain"]).values == {"medical domain": "radiology, oncology"}
    msg = pass2_messages(["modality", "body_part"])[0]["content"]
    assert "predicted_metadata" in msg and msg.endswith("Requested metadata fields for this example: modality, body part")


def test_meta_field_credit():
    assert meta_field_credit("modality", "MRI", expand_variants("modality", ["magnetic resonance imaging"])) == 1.0
    assert meta_field_credit("modality", "ct", expand_variants("modality", ["mri"])) == 0.0
    assert meta_field_credit("modality", None, ["mri"]) == 0.0
    assert meta_field_credit("medical_domain", "radiology, oncology", ["radiology"]) == 0.5
    assert meta_field_credit("medical domain", "Radiology", ["radiology"]) == 1.0
    assert meta_field_credit("body part", "chest", ["chest", "lung"]) == 1.0


# --- judge plumbing -------------------------------------------------------------------------------------------------
def test_exact_match_judge_prompt_and_cache(tmp_path):
    item = {"task": "classification | derm", "answer": "melanoma", "synonyms": ["MEL"],
            "options": ["A) melanoma", "B) nevus"], "question": "Which lesion?"}
    assert exact_match(item, p1('{"final_answer": "Melanoma."}')) and exact_match(item, p1('{"final_answer": "mel"}'))
    other = p1('{"final_answer": "malignant melanoma", "rationale": "SECRET RATIONALE"}')
    assert needs_judge(item, other)
    prompt = judge_prompt(item, other)
    assert "malignant melanoma" in prompt and "SECRET RATIONALE" not in prompt     # rationales are not judged
    req, ver = tmp_path / "req.jsonl", tmp_path / "ver.jsonl"
    req.write_text(json.dumps({"id": "a", "prompt": prompt}) + "\n")
    ver.write_text(json.dumps({"id": "a", "verdict": 1}) + "\n")
    cache = VerdictCache()
    assert cache.add_files(req, ver) == 1 and cache.get(prompt) == 1
    assert pass1_correct(item, other, cache.get(prompt))
    assert not pass1_correct(item, p1("melanoma"), 1)                             # unparsed -> 0 whatever the judge


def test_field_judge_prompt():
    from eval.harness_replica.official_score import field_judge_prompt
    pr = field_judge_prompt("body_part", "chest | lung", "Chest")
    assert "Metadata field: body part" in pr and "TRUE VALUE: chest | lung" in pr and "MODEL VALUE: Chest" in pr
    assert pr.rstrip().endswith("Rationale:")


def test_field_judge_follows_the_specificity_ruling():
    """Organizer ruling 2026-12-04 (docs/office_hours_log.md): more specific is ok but not broader. Pinned wording: any
    change to FIELD_JUDGE re-judges every dev field (verdicts are cached by prompt), so it must be deliberate."""
    import hashlib

    from eval.harness_replica.official_score import FIELD_JUDGE, field_judge_prompt
    one = ('[RESULT] 1 only if the MODEL VALUE names the same {field} as the TRUE VALUE (the same concept, or an '
           'unambiguous\nsynonym, abbreviation or spelling variant of it) or a more specific {field} within the TRUE '
           'VALUE (a part or subtype\nof it, or a specimen type of the TRUE VALUE\'s organism; for example TRUE "chest", '
           'MODEL "lung"; TRUE "homo sapiens",\nMODEL "human tissue"; TRUE "obstetrics and gynecology", MODEL '
           '"gynecology").')
    zero = ('[RESULT] 0 for a broader value (for example TRUE "lung", MODEL "chest"), a related-but-different value, a '
            'hedged\nMODEL VALUE that offers alternatives ("A or B", "either A or B"; 0 even when one of them matches), '
            'or "unknown".')
    kept = ('When the TRUE VALUE lists alternatives\nseparated by " | ", matching one of them is enough. When the TRUE '
            'VALUE lists several values separated by commas, the\nMODEL VALUE must name the same values (each one the '
            'same or more specific).')
    fmt = ("Output rules:\n- Output exactly one line.\n- Format: Rationale: <brief rationale> [RESULT] <0 or 1>\n"
           "- No markdown, JSON, or extra text.")
    for part in (one, zero, kept, fmt):
        assert part in FIELD_JUDGE
    assert "narrower" not in FIELD_JUDGE and "same specificity" not in FIELD_JUDGE and "conservative" not in FIELD_JUDGE
    assert hashlib.sha256(FIELD_JUDGE.encode()).hexdigest() == \
        "8b18d6e43e92caa929574d45ac627cca41a0957c9c491490f7b2c1ba9c809adf"
    pr = field_judge_prompt("specimen", "homo sapiens", "human smear")
    assert "a more specific specimen within the TRUE VALUE" in pr and pr.rstrip().endswith("Rationale:")


def test_parse_field_verdict():
    from eval.harness_replica.official_score import parse_field_verdict
    assert parse_field_verdict("Rationale: same organ. [RESULT] 1") == 1
    assert parse_field_verdict("Rationale: broader concept. [0]") == 0
    assert parse_field_verdict("Rationale: no verdict") is None and parse_field_verdict(None) is None
