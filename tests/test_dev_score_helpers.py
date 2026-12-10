"""Pure helpers of the dev scorer, on synthetic records (no quarantined file is read)."""
import json

import pytest

from eval.harness_replica.official_parse import parse_pass1, parse_pass2
from eval.harness_replica.sanity import dev_score as D

REC = {"unique_id": "u1", "task": "classification | fine-grained (from segmentation) | x", "answer": "alpha",
       "options": "['A) alpha', 'B) beta', 'C) None of the above']", "question": "Q?",
       "metadata_modality": "computed tomography|x-ray imaging", "metadata_submodality": "conventional ct",
       "metadata_specimen": "Homo sapiens", "metadata_body_part": "", "metadata_stain": "",
       "metadata_medical_domain": "['Radiology, Oncology']", "file_name": "images/u1.png"}


def test_task_group_and_item():
    assert D.task_group(REC["task"]) == "fine-grained (from segmentation)"
    assert D.task_group("counting | cells") == "counting"
    assert D.task_group("object detection | polyp") == "object detection"
    it = D.item_for(REC)
    assert it["options"] == ["A) alpha", "B) beta", "C) None of the above"] and "gt_boxes" not in it
    det = D.item_for(dict(REC, task="object detection | polyp", answer="[1, 2, 3, 4]", options="[]"))
    assert det["gt_boxes"] == [(1.0, 2.0, 3.0, 4.0)]


def test_pass2_gold_annotated_fields_in_brief_order():
    gold = D.pass2_gold(REC)
    assert list(gold) == ["modality", "submodality", "specimen", "medical domain"]     # empty fields not requested
    assert "ct" in gold["modality"] and "x-ray imaging" in gold["modality"]         # '|' parts + taxonomy synonyms
    assert gold["medical domain"] == ["Radiology", "Oncology"]


@pytest.mark.parametrize("patch,fields", [
    ({}, ["modality", "submodality", "specimen", "medical domain"]),
    ({"metadata_stain": "H&E", "metadata_body_part": "  "}, ["modality", "submodality", "specimen", "stain",
                                                              "medical domain"]),
    ({"metadata_medical_domain": "['']"}, ["modality", "submodality", "specimen"]),
    ({"metadata_medical_domain": "[]", "metadata_modality": None}, ["submodality", "specimen"]),
    ({"metadata_medical_domain": " ; , "}, ["modality", "submodality", "specimen"]),   # no domain after splitting
])
def test_pass2_fields_are_the_fields_pass2_gold_scores(patch, fields):
    """The Pass-2 request (infer, dev_examples) names exactly the fields pass2_gold scores, in the brief's order."""
    rec = dict(REC, **patch)
    assert D.pass2_fields(rec) == fields == list(D.pass2_gold(rec))


def test_pass2_parse_and_lenient_diagnostic():
    flat = json.dumps({"modality": "ct", "specimen": "homo sapiens"})
    fields = list(D.pass2_gold(REC))
    assert parse_pass2(flat, fields).status == "flat_metadata_object"
    assert D._lenient_pass2(flat, fields, False)["modality"] == "ct"


def test_guard_refuses_quarantine_from_other_modules():
    from data_engine.guard import ComplianceError
    from eval.harness_replica import run_official
    with pytest.raises(ComplianceError):
        run_official.load_image(str(D.ROOT / "images" / "x.png"))


def test_pass1_key_constant_used():
    assert parse_pass1('{"final_answer": "alpha"}', D.PASS1_ANSWER_KEY).ok
