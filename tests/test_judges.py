import json

import pytest

from eval.judge import calibrate as C
from eval.judge import run_sonnet_judge as S


class FakeBatches:
    """Mimics client.messages.batches: answers '[RESULT] 1' when the prompt contains 'GOOD', a malformed
    line on the 96-token pass for 'FLAKY' (fixed on the 192-token retry), and errors for 'BROKEN'."""

    def __init__(self):
        self.store, self.created = {}, []

    def create(self, requests):
        bid = f"b{len(self.created)}"
        self.created.append(requests)
        self.store[bid] = requests
        return {"id": bid}

    def retrieve(self, bid):
        return {"processing_status": "ended"}

    def results(self, bid):
        for r in self.store[bid]:
            p, mt = r["params"]["messages"][0]["content"], r["params"]["max_tokens"]
            assert r["params"]["temperature"] == 0.0 and isinstance(p, str)            # text only, T=0
            if "BROKEN" in p:
                yield {"custom_id": r["custom_id"], "result": {"type": "errored"}}
                continue
            text = "Rationale: x [RESULT] 1" if "GOOD" in p else "Rationale: y [RESULT] 0"
            if "FLAKY" in p and mt == S.FIRST_MAX_TOKENS:
                text = "Rationale: cut off"
            yield {"custom_id": r["custom_id"], "result": {"type": "succeeded", "message": {"content": [{"type": "text", "text": text}]}}}


class FakeClient:
    def __init__(self):
        self.messages = type("M", (), {})()
        self.messages.batches = FakeBatches()


def _reqs():
    return [{"id": "a", "source": "msv", "prompt": "GOOD answer"}, {"id": "b", "source": "msv", "prompt": "bad answer"},
            {"id": "c", "source": "calibration", "prompt": "GOOD FLAKY"}, {"id": "d", "source": "msv", "prompt": "BROKEN"}]


def test_sonnet_judge_settings_retry_and_cache(tmp_path):
    client, cache = FakeClient(), tmp_path / "cache.jsonl"
    rows = S.judge(_reqs(), client, "claude-sonnet-5", cache_path=cache, poll_s=0)
    assert [r["verdict"] for r in rows] == [1, 0, 1, None]
    assert [r["max_tokens"] for r in rows] == [96, 96, 192, 192]
    assert len(client.messages.batches.created) == 2                    # first pass + one retry batch
    assert {r["custom_id"] for r in client.messages.batches.created[1]} and len(client.messages.batches.created[1]) == 2
    client2 = FakeClient()
    rows2 = S.judge(_reqs(), client2, "claude-sonnet-5", cache_path=cache, poll_s=0)
    assert [r["verdict"] for r in rows2] == [1, 0, 1, None]
    assert sum(len(b) for b in client2.messages.batches.created) == 2   # only the errored item is re-sent (both passes)
    retest = S.judge(_reqs()[:1], FakeClient(), "claude-sonnet-5", rep=1, cache_path=cache, poll_s=0)
    assert retest[0]["rep"] == 1


def test_only_proxy_items_are_judgeable(tmp_path):
    with pytest.raises(S.JudgeRequestError):
        S.judge([{"id": "x", "source": "dev", "prompt": "GOOD"}], FakeClient(), cache_path=tmp_path / "c.jsonl", poll_s=0)


def test_calibration_strata_sampling_and_report(tmp_path):
    rows = []
    for ck in range(4):
        for i in range(50):
            exact = i % 5 == 0
            rows.append({"id": f"{ck}-{i}", "source": "msv", "checkpoint": f"ck{ck}", "true_answer": "melanocytic nevus",
                         "model_answer": "melanocytic nevus" if exact else ("nevus" if i % 2 else "dermatofibroma"),
                         "options": ["A) melanoma", "B) melanocytic nevus", "C) dermatofibroma"]})
    p = tmp_path / "in.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    calib = C.sample([p], n=100)
    assert len(calib) == 100 and sum(r["stratum"] != "exact" for r in calib) >= 50
    assert C.stratum({"true_answer": "Melanoma.", "model_answer": "melanoma"}) == "exact"
    assert C.stratum({"true_answer": "melanocytic nevus", "model_answer": "nevus"}) == "borderline"
    local = {r["id"]: int(r["stratum"] == "exact") for r in calib}
    sonnet = dict(local)
    retest = dict(local)
    rep = C.report(calib, local, sonnet, retest)
    assert rep["all"]["agreement"] == 1.0 and rep["sonnet_test_retest"] == 1.0 and rep["gate_pass"] is True
