"""eval.judge.field_judge_check: the synthetic case set, the frozen pre-ruling prompt and the report / gate logic
(no judge model is loaded)."""
import hashlib
from collections import Counter

from eval.judge import field_judge_check as F


def test_cases_cover_every_category_with_unique_ids():
    cases = F.load_cases()
    assert len(cases) >= 60
    assert len({c["id"] for c in cases}) == len(cases)
    assert len({(c["field"], c["true"].lower(), c["model"].lower()) for c in cases}) == len(cases)
    counts = Counter(c["category"] for c in cases)
    assert set(counts) == set(F.TARGET) and counts["list"] >= 4
    assert min(n for cat, n in counts.items() if cat != "list") >= 8
    assert {c.get("batch", 1) for c in cases} == {1, 2}
    fields = {"modality", "submodality", "specimen", "body_part", "stain", "medical_domain"}
    assert {c["field"] for c in cases} == fields
    for c in cases:
        assert c["true"].strip() and c["model"].strip()


def test_no_case_repeats_an_example_named_in_the_prompt():
    in_prompt = {("chest", "lung"), ("homo sapiens", "human tissue"), ("obstetrics and gynecology", "gynecology"),
                 ("lung", "chest")}
    assert not in_prompt & {(c["true"].lower(), c["model"].lower()) for c in F.load_cases()}


def test_v1_is_the_pre_ruling_prompt_verbatim():
    assert hashlib.sha256(F.FIELD_JUDGE_V1.encode()).hexdigest() == \
        "ba182b261ea34539579804d4cb531c4ecafa5fdab28f5bf4a941f115063a1257"     # official_score.FIELD_JUDGE at ccfa045
    case = {"id": "x", "category": "narrower", "field": "body_part", "true": "abdomen", "model": "liver"}
    v1, v2 = F.prompt_for("v1", case), F.prompt_for("v2", case)
    assert "Metadata field: body part\nTRUE VALUE: abdomen\nMODEL VALUE: liver" in v1
    assert "at the same specificity" in v1 and "a more specific body part within the TRUE VALUE" in v2


def test_report_and_gate():
    cases = [{"id": f"{cat}{i}", "category": cat, "field": "modality", "true": "ct", "model": "x"}
             for cat in F.TARGET for i in range(5)]
    perfect = {(ver, c["id"]): F.TARGET[c["category"]] for ver in F.VERSIONS for c in cases}
    rep = F.report(cases, perfect)
    assert rep["v2"]["acc"] == 1.0 and rep["v2"]["unparsable"] == 0 and F.gate(rep) == []
    worse = dict(perfect)
    worse[("v2", "broader0")] = 1                     # a broader value accepted
    worse[("v2", "broader1")] = None                  # an unparsable reply counts as wrong
    rep = F.report(cases, worse)
    assert rep["v2"]["by_category"]["broader"] == {"n": 5, "correct": 3, "unparsable": 1, "acc": 0.6}
    assert rep["v2"]["wrong"] == ["broader0", "broader1"] and rep["v1"]["wrong"] == []
    assert rep["v2"]["by_batch"] == {"1": {"n": 40, "correct": 38, "acc": 0.95}}
    failed = F.gate(rep)
    assert len(failed) == 1 and failed[0].startswith("broader 0.600")
