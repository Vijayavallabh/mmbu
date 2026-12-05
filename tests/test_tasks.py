import json
import random

import pytest

from data_engine.guard import has_grader_directed_text
from data_engine.tasks import build as B
from eval.harness_replica.parsers import extract_json, extract_tags, parse_boxes
from eval.harness_replica.prompts import SUFFIX_MULTI

ENTRY = {
    "id": "example_endo", "mmbu_source_risk": "possible_source",
    "labels": [{"native": "barretts", "target": "Barrett's esophagus", "provenance": "x"},
               {"native": "polyp", "target": "polyp", "provenance": "x"},
               {"native": "esophagitis-a", "target": "esophagitis grade A", "provenance": "x"}],
    "question": {"options_name": "finding", "context": "A white-light endoscopy image of the human gastrointestinal tract"},
    "metadata": {"medical_domain": ["gastroenterology"], "modality": "endoscopy", "submodality": "white-light endoscopy",
                 "specimen": "homo sapiens", "body_part": "gastrointestinal tract", "stain": None,
                 "per_class_overrides": {"barretts": {"body_part": "esophagus"}}, "provenance": "x"},
}
REC = {"dataset_id": "example_endo", "image": "/tmp/x.jpg", "labels": ["barretts"],
       "boxes": [[10, 10, 20, 20], [50, 60, 100, 80], [5, 5, 4, 4]], "box_labels": ["polyp", "polyp", "polyp"],
       "mask_labels": ["polyp", "barretts"], "count": 3}


def _assistant(s):
    return s["messages"][-1]["content"]


def _strip_think(t):
    return t.split("</think>\n\n", 1)[1] if t.startswith("<think>\n") else t


@pytest.mark.parametrize("seed", range(30))
def test_samples_parse_back_to_targets(seed):
    rng = random.Random(seed)
    for s, expect in [(B.ungrounded(ENTRY, REC, rng), "Barrett's esophagus"),
                      (B.grounded(ENTRY, REC, rng, "grounded_box"), "polyp"),
                      (B.counting(ENTRY, REC, rng, "polyps", "polyp"), "3")]:
        body = _strip_think(_assistant(s))
        c = s["container"]
        ans = extract_tags(body).answer if c == "tags" else (extract_json(body).answer if c.startswith("json:") else body.rsplit("Answer:", 1)[1].strip())
        assert ans == expect, (c, body)
        assert "<image>" in s["messages"][-2]["content"] and not has_grader_directed_text(body)


def test_detection_area_sorted_capped_and_pixel_ints():
    rng = random.Random(1)
    rec = dict(REC, boxes=[[i, i, 10 + i, 10] for i in range(15)], box_labels=["polyp"] * 15)
    s = B.detection(ENTRY, rec, rng, "polyp")
    body = _strip_think(_assistant(s))
    if s["container"] == "tags":
        boxes = parse_boxes(extract_tags(body).answer)
    elif s["container"].startswith("json:"):
        boxes = parse_boxes(extract_json(body).answer)
    else:
        boxes = parse_boxes(body)
    assert len(boxes) == B.K_MAX_BOXES
    areas = [b[2] * b[3] for b in boxes]
    assert areas == sorted(areas, reverse=True)


def test_grounded_mask_answers_the_one_outlined_label():
    """Organizer reply 2026-12-04: a mask-grounded item is judged as a single label. The view that render passes holds
    the one outlined class; its registry target is the whole answer in every container (a plain string, never a list),
    under the organizers' mask suffix; a view with several mask classes is refused."""
    containers = set()
    for seed in range(40):
        s = B.grounded(ENTRY, dict(REC, mask_labels=["barretts"]), random.Random(seed), "grounded_mask")
        body = _strip_think(_assistant(s))
        c = s["container"]
        ans = extract_tags(body).answer if c == "tags" else (extract_json(body).answer if c.startswith("json:") else body.rsplit("Answer:", 1)[1].strip())
        assert ans == "Barrett's esophagus" and "polyp" not in body, (c, body)
        if c == "tags":
            assert SUFFIX_MULTI in s["messages"][-2]["content"]
        containers.add(c.split(":")[0])
    assert containers == {"tags", "json", "plain"}
    with pytest.raises(ValueError, match="exactly one label"):
        B.grounded(ENTRY, REC, random.Random(3), "grounded_mask")


def test_metadata_is_image_only_json_with_requested_keys():
    containers = set()
    for seed in range(40):
        s = B.metadata(ENTRY, REC, random.Random(seed))
        user = s["messages"][0]["content"]
        assert "endoscopy image of the human" not in user        # no question context in Pass 2
        body = _assistant(s)
        containers.add(s["container"])
        if s["container"] == "tags:metadata":                   # rationale sentence + <answer>{json}</answer>
            body = body.split("<answer>", 1)[1].rsplit("</answer>", 1)[0]
        obj = json.loads(body)
        if s["container"] == "json:metadata_official":           # official Pass-2 schema: plain-word keys, nested
            assert set(obj) == {"predicted_metadata", "perception_rationale"}
            words = list(obj["predicted_metadata"])
            assert user.endswith("Requested metadata fields for this example: " + ", ".join(words))
            obj = {w.replace(" ", "_"): v for w, v in obj["predicted_metadata"].items()}
        fields = set(obj) - {"rationale"}
        assert ("rationale" in obj) == (s["container"] == "json:metadata")
        assert fields and fields <= set(B.META_FIELDS)
        if s["container"] != "json:metadata_official" and '"' in user.split("\n\n", 1)[-1]:
            assert {k for k in B.META_FIELDS if f'"{k}"' in user} == fields   # quoted keys are exactly these
        if "body_part" in obj:
            assert obj["body_part"] == "esophagus"                # per-class override applied
    assert containers == {"json:metadata_official", "json:metadata", "json:metadata_fields", "tags:metadata"}


def test_thinking_branch_is_nonempty_and_token_consistent_prefix():
    rng = random.Random(0)
    seen = 0
    for _ in range(200):
        s = B.ungrounded(ENTRY, REC, rng)
        if s["thinking_branch"]:
            body = _assistant(s)
            assert body.startswith("<think>\n") and not body.startswith("<think>\n\n")   # non-empty think
            seen += 1
    assert 20 < seen < 70


def test_null_submodality_falls_back_to_modality_and_is_not_asked():
    import copy
    e = copy.deepcopy(ENTRY)
    e["metadata"]["submodality"] = None
    rng = random.Random(0)
    for _ in range(40):
        s = B.ungrounded(e, REC, rng)
        assert "None" not in s["messages"][-2]["content"] and "None" not in s["messages"][-1]["content"]
        m = B.metadata(e, REC, rng)
        assert '"submodality"' not in m["messages"][0]["content"]


def test_paraphrase_bank_is_mixed_in_and_placeholders_filled():
    rng = random.Random(3)
    qs = [B.ungrounded(ENTRY, REC, rng)["messages"][-2]["content"] for _ in range(200)]
    gs = [B.grounded(ENTRY, REC, rng, "grounded_box")["messages"][-2]["content"] for _ in range(100)]
    assert not any("{" in q.split("\n\n")[0] for q in qs + gs)
    originals = {s.format(opt="finding", sub="white-light endoscopy") for s in __import__("data_engine.tasks.templates", fromlist=["x"]).CLASSIFICATION_STEMS}
    from_bank = [q for q in qs if not any(o in q for o in originals)]
    assert 40 < len(from_bank) < 160                                        # ~50% paraphrases
    assert not any(" of region " in g or " with region " in g for g in gs)  # article restored


def test_pluralize_and_counting_objects_fallback():
    assert [B.pluralize(w) for w in ("nucleus", "polyp", "body", "box", "white blood cell")] == \
        ["nuclei", "polyps", "bodies", "boxes", "white blood cells"]
    rec = dict(REC, box_labels=["polyp", "polyp", "barretts"])
    assert B.counting_objects(ENTRY, rec) == ("polyps", "polyp")


def test_metadata_fields_follow_the_brief_order_and_rationales_vary():
    """Requested fields are listed and answered in the brief's order (official Pass-2 prompt), not alphabetically,
    and the rationale pool is varied (progress.md 2026-11-28)."""
    import json as _json
    from data_engine.tasks import templates as T
    assert B.BRIEF_META_ORDER == ["modality", "submodality", "specimen", "body_part", "stain", "medical_domain"]
    assert set(B.BRIEF_META_ORDER) == set(B.META_FIELDS)
    assert len(set(T.RATIONALE_META)) >= 10
    seen_official = 0
    for seed in range(200):
        s = B.metadata(ENTRY, REC, random.Random(seed))
        if s["container"] != "json:metadata_official":
            continue
        seen_official += 1
        obj = _json.loads(s["messages"][-1]["content"])
        words = [w.replace(" ", "_") for w in obj["predicted_metadata"]]
        assert words == sorted(words, key=B.BRIEF_META_ORDER.index)
    assert seen_official > 0
