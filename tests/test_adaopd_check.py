"""eval.adaopd_check: the AdaOPD pre-check's pure parts (token classes, gap statistics, mixing weight, prompt quotas)."""
import math
import random

import pytest

from eval import adaopd_check as ac

EOS = [9, 8]


def test_repeat_flags_marks_tokens_completing_an_earlier_4gram():
    ids = [1, 2, 3, 4, 1, 2, 3, 4, 5]
    assert ac.repeat_flags(ids) == [False] * 7 + [True, False]
    assert ac.repeat_flags([7] * 6) == [False, False, False, False, True, True]   # overlapping occurrences count
    assert ac.repeat_flags([1, 2, 3]) == [False] * 3


def test_token_classes_partition_with_end_and_teacher_end_precedence():
    ids = [1, 2, 3, 4, 1, 2, 3, 4, 9]
    low = [0.0] * len(ids)
    assert ac.token_classes(ids, EOS, low) == ["fresh"] * 7 + ["repeated", "end"]
    late = low[:]
    late[5] = 0.6                                  # the teacher would have ended at position 5
    assert ac.token_classes(ids, EOS, late) == ["fresh"] * 5 + ["after_teacher_end"] * 3 + ["end"]
    at_end = low[:]
    at_end[-1] = 0.99                              # agreeing to end where the student ends is not 'after' its end
    assert ac.token_classes(ids, EOS, at_end) == ["fresh"] * 7 + ["repeated", "end"]
    exactly = low[:]
    exactly[2] = 0.5                               # 'above 0.5' is strict
    assert "after_teacher_end" not in ac.token_classes(ids, EOS, exactly)
    truncated = [1, 2, 3]                          # no end token when the length limit cut the response
    assert ac.token_classes(truncated, EOS, [0.0] * 3) == ["fresh"] * 3


def test_adaopd_mu_follows_eq_11():
    assert ac.adaopd_mu(0.64, 0.64) == 0.0                       # the paper's VQA teacher: plain OPD
    assert ac.adaopd_mu(1.0, 1.0) == 0.0                         # at tau exactly
    assert ac.adaopd_mu(1.4, 1.4) == pytest.approx(0.4)          # excess below 1 nat: scale 1
    assert ac.adaopd_mu(3.05, 3.05) == 1.0                       # the report teacher starts on pure SFT
    assert ac.adaopd_mu(2.0, 3.05) == pytest.approx(1.0 / 2.05)  # later steps scale by the initial excess
    assert ac.adaopd_mu(0.5, 0.5, tau=0.0) == pytest.approx(0.5)
    v = ac.verdict(0.64)
    assert v["passes"] and v["mu_0"] == 0.0
    assert not ac.verdict(1.2)["passes"]


def _resp(lp_s, lp_t, lp_tn, lp_sn=None, ids=None, peos=None):
    n = len(lp_s)
    sc = {"lp_s_img": lp_s, "lp_t_img": lp_t, "lp_t_noimg": lp_tn, "lp_s_noimg": lp_sn or lp_s}
    ids = ids or list(range(10, 10 + n))
    return {"tok": ac.per_token(sc), "classes": ac.token_classes(ids, EOS, peos or [0.0] * n), "kind": "x"}


def test_gap_identity_and_pooled_fresh_mean():
    r = _resp([-0.1, -0.2], [-0.3, -0.1], [-1.1, -2.2])
    for i in range(2):
        assert r["tok"]["g"][i] == pytest.approx(r["tok"]["e"][i] - r["tok"]["A"][i])   # g = e - A
    assert r["tok"]["g"] == pytest.approx([1.0, 2.0])
    r2 = _resp([-1.0], [-1.0], [-1.0])                                                  # one fresh token, g = 0
    assert ac.pooled_fresh_mean([r, r2]) == pytest.approx(1.0)                          # pooled over tokens: 3 / 3
    tab = ac.class_table([r, r2])
    assert tab["fresh"]["tokens"] == 3 and tab["fresh"]["share"] == 1.0
    lo, hi = ac.bootstrap_ci([r, r2], reps=500)
    assert 0.0 <= lo <= 1.0 <= hi <= 1.5


def test_quota_round_robin_spreads_entries_and_kinds():
    items = {f"e{i}": {"ungrounded_classification": [f"e{i}c{j}" for j in range(10)]} for i in range(20)}
    items["e20"] = {"grounded_box": ["b1", "b2"], "detection": ["d1", "d2"], "grounded_mask": ["m1"]}
    out = ac.quota_round_robin(items, 128, random.Random(0))
    assert len(out) == 128 and len(set(out)) == 128
    per = {e: sum(o.startswith(e + "c") for o in out) for e in items if e != "e20"}
    assert set(per.values()) <= {6, 7}
    assert {"b1", "b2", "d1", "d2", "m1"} <= set(out)          # a short entry gives all it has; others fill its share
    short = {"a": {"detection": ["x"]}, "b": {"grounded_mask": ["y"]}}
    assert sorted(ac.quota_round_robin(short, 5, random.Random(0))) == ["x", "y"]


def test_task_kind_routes_the_four_msv_tasks():
    assert ac.task_kind("classification | x") == "ungrounded_classification"
    assert ac.task_kind("fine-grained classification (from detection) | x") == "grounded_box"
    assert ac.task_kind("fine-grained classification (from segmentation) | x") == "grounded_mask"
    assert ac.task_kind("object detection | x") == "detection"


def test_summarize_end_to_end_on_synthetic_scores():
    prompts = [{"id": "p0", "kind": "ungrounded_classification"}, {"id": "p1", "kind": "detection"}]
    samples, scores = [], []
    for mode in ("sampled", "greedy"):
        for pid, ids in (("p0", [5, 6, 9]), ("p1", [1, 2, 3, 4, 1, 2, 3, 4])):   # p1: truncated, one repeat
            n = len(ids)
            samples.append({"id": pid, "mode": mode, "token_ids": ids,
                            "finish_reason": "stop" if ids[-1] in EOS else "length"})
            scores.append({"id": pid, "mode": mode, "token_ids": ids, "lp_s_img": [-0.5] * n,
                           "lp_s_noimg": [-0.7] * n, "lp_t_img": [-0.6] * n, "lp_t_noimg": [-1.5] * n,
                           "peos_t_img": [0.0] * n})
    res = ac.summarize(prompts, samples, scores, EOS)
    s = res["modes"]["sampled"]
    assert s["g_hat"] == pytest.approx(1.0) and s["e_bar"] == pytest.approx(0.9) and s["A_bar"] == pytest.approx(-0.1)
    assert s["truncated"] == 1 and s["classes"]["end"]["tokens"] == 1 and s["classes"]["repeated"]["tokens"] == 1
    assert math.isclose(sum(c["share"] for c in s["classes"].values()), 1.0)
    assert res["decision"]["passes"] and res["decision"]["mu_0"] == 0.0
    bad = [dict(x, token_ids=[1]) if i == 0 else x for i, x in enumerate(scores)]
    with pytest.raises(SystemExit):
        ac.summarize(prompts, samples, bad, EOS)


def test_exclude_proxy_prefers_groups_and_falls_back_to_the_proxy_items_records():
    recs = [{"group": "g1", "relpath": "a.png"}, {"group": "g1", "relpath": "b.png"}, {"group": "g2", "relpath": "c.png"}]
    used = next(iter(ac.record_item_ids("ds", "a.png") - {i for i in ac.record_item_ids("ds", "a.png") if "meta" in i}))
    assert ac.exclude_proxy("ds", recs, {("ds", "g1")}, {used}) == ([recs[2]], "group")
    kept, rule = ac.exclude_proxy("ds", recs, {("ds", "g1"), ("ds", "g2")}, {used})
    assert rule == "record" and kept == recs[1:]
    meta = next(i for i in ac.record_item_ids("ds", "b.png") if i.endswith("-meta"))
    assert ac.exclude_proxy("ds", recs, {("ds", "g1"), ("ds", "g2")}, {used, meta})[0] == [recs[2]]
    assert len(ac.record_item_ids("ds", "a.png")) == 5


def test_answer_span_mask_marks_the_final_answer_value():
    pieces = ['{"', 'final', '_answer', '":', ' "', 'nuc', 'lear', '",', ' "', 'rationale', '":', ' "', 'x', '"}', '']
    m = ac.answer_span_mask(pieces)
    assert [p for p, k in zip(pieces, m) if k] == [' "', 'nuc', 'lear', '",']   # tokens overlapping '"nuclear"'
    lst = ['{"final_answer": ', '["a", ', '"b"]', ', "rationale": "y"}']
    assert ac.answer_span_mask(lst) == [False, True, True, False]
    assert ac.answer_span_mask(['not json']) == [False]
    assert ac.answer_span_mask(['{"final_answer": ', 'oops']) == [False, False]
