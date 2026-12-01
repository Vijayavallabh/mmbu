"""Offline dry run (package/dry_run.py): request construction and parse accounting, without vLLM or a GPU.

The dry run must send what the official protocol replica (eval.harness_replica.run_official) sends: the ORIGINAL image
(Submission Guide: "The original image is passed to your processor"; only the RGB conversion), the Pass-1 stand-in
prompt, and the published Pass-2 prompt naming the fields in the brief's order. Images here are synthetic.
"""
from __future__ import annotations

import json

import pytest
from PIL import Image

from eval.harness_replica import prompts as P
from eval.harness_replica.run_official import ordered_fields
from package import dry_run as D

GT = {"body_part": "chest", "medical_domain": "pulmonology", "modality": "x-ray", "specimen": "human",
      "submodality": "radiograph"}                       # MSV metadata items store the fields in alphabetical order


@pytest.fixture
def rows(tmp_path):
    p = tmp_path / "img.png"
    Image.new("L", (300, 200), 128).save(p)
    p1 = [{"id": "a", "question": "Which finding is shown?", "task": "classification | pneumonia", "image": str(p)}]
    p2 = [{"id": "m", "question": "q", "metadata_gt": dict(GT), "image": str(p)}]
    return p1, p2


def _image(conv):
    return next(c["image_pil"] for c in conv[-1]["content"] if c["type"] == "image_pil")


def _text(conv):
    return next(c["text"] for c in conv[-1]["content"] if c["type"] == "text")


def test_default_sends_the_original_image_rgb_unpadded(rows):
    c1, c2 = D.build_conversations(*rows)
    for conv in (c1[0], c2[0]):
        im = _image(conv)
        assert im.size == (300, 200) and im.mode == "RGB"


def test_pad_flag_keeps_the_old_padded_variant(rows):
    c1, c2 = D.build_conversations(*rows, pad=True)
    assert _image(c1[0]).size == (512, 512) and _image(c2[0]).size == (512, 512)


def test_prompts_match_the_official_protocol_replica(rows):
    p1, p2 = rows
    c1, c2 = D.build_conversations(p1, p2)
    want1 = P.pass1_messages(p1[0]["question"], p1[0]["task"])
    assert [m["role"] for m in c1[0]] == [m["role"] for m in want1]
    assert c1[0][0] == want1[0] and _text(c1[0]) == want1[-1]["content"]
    want2 = P.pass2_messages(ordered_fields(GT))
    assert len(c2[0]) == 1 and c2[0][0]["role"] == "user" and _text(c2[0]) == want2[-1]["content"]
    assert "for this example: modality, submodality, specimen, body part, medical domain" in _text(c2[0])


def test_parse_rates_count_statuses_and_fields(rows):
    p1, p2 = rows
    p2 = p2 * 4
    off = json.dumps({"predicted_metadata": {"modality": "x-ray", "submodality": "radiograph", "specimen": "human",
                                             "body part": "chest", "medical_domain": "unknown"},
                      "perception_rationale": "r"})
    flat = json.dumps({"modality": "x-ray", "body part": "chest"})
    missing = json.dumps({"predicted_metadata": {"modality": "x-ray"}, "perception_rationale": "r"})
    r = D.parse_rates(p1, ['{"final_answer": "pneumonia", "rationale": "r"}'], p2,
                      [off, flat, missing, "no json here"], opened_think=False)
    assert r["pass1_parse_ok"] == 1 and r["pass1_n"] == 1 and r["pass1_status"] == {"ok": 1}
    assert r["pass2_parse_ok"] == 2 and r["pass2_n"] == 4
    assert r["pass2_status"] == {"ok": 2, "flat_metadata_object": 1, "no_json_object:plain_text": 1}
    f = r["pass2_fields"]
    assert f["requested"] == 20 and f["ok"] == 4 + 1 and f["unknown"] == 1 and f["missing"] == 4
    assert f["ok_fraction"] == pytest.approx(5 / 20)
