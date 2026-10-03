from eval.harness_replica import parsers as P
from eval.harness_replica.prompts import TaskKind, build_messages, route_task


def test_tags_last_answer_wins_and_fallback():
    assert P.extract_tags("r <answer>a</answer> more <answer>glioma</answer>").answer == "glioma"
    e = P.extract_tags("no tags here: melanoma")
    assert e.mode == "raw_fallback" and e.answer == "no tags here: melanoma" and not e.ok
    assert P.extract_tags("no tags", raw_fallback=False).answer is None
    assert P.extract_tags("   ").mode == "empty"


def test_json_strict_vs_lenient():
    assert P.extract_json('{"rationale": "x", "answer": "nevus"}').answer == "nevus"
    assert P.extract_json('{"final_answer": "PDR", "rationale": "x"}').answer == "PDR"
    fenced = '```json\n{"answer": "nevus"}\n```'
    assert P.extract_json(fenced).mode == "json_failed"            # strict: malformed -> no credit
    assert P.extract_json(fenced, strict=False).answer == "nevus"
    assert P.extract_json('{"answer": [10, 20, 30, 40]}').answer == "[10, 20, 30, 40]"
    assert P.extract_json('{"label": "x"}').mode == "json_failed"


def test_parse_boxes_single_multi_and_invalid():
    assert P.parse_boxes("[10, 20, 30, 40]") == [(10, 20, 30, 40)]
    assert P.parse_boxes("[[1,2,3,4], [5.5, 6, 7, 8]]") == [(1, 2, 3, 4), (5.5, 6, 7, 8)]
    assert P.parse_boxes("[10, 20, 0, 40]") == []           # zero width dropped
    assert P.parse_boxes("x=10 y=20") == []
    assert P.parse_boxes(None) == []


def test_parse_int():
    assert P.parse_int(" 339 ") == 339
    assert P.parse_int("about 339") is None


def test_strip_think():
    assert P.strip_think("<think>long</think><answer>a</answer>") == "<answer>a</answer>"


def test_routing_and_messages():
    assert route_task("object detection | polyp") is TaskKind.DETECTION
    assert route_task("fine-grained classification (from segmentation) | x") is TaskKind.SEG_MULTI
    assert route_task("fine-grained classification (from detection) | x") is TaskKind.DET_SINGLE
    assert route_task("counting | nuclei") is TaskKind.SINGLE
    msgs = build_messages("What is shown?", "classification | derm")
    assert msgs[0]["role"] == "system" and "<answer>" in msgs[0]["content"]
    assert msgs[1]["content"].startswith("What is shown?\n\nOutput format:")
    jm = build_messages("Q?", "object detection | x", container="final_answer_rationale", system=False)
    assert len(jm) == 1 and '"final_answer"' in jm[0]["content"]
