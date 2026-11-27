import random
from collections import Counter

from data_engine.tasks.build import metadata
from train.prepare_rl import gold_for
from train.rewards import reward

ENTRY = {"id": "toy", "mmbu_source_risk": "none",
         "metadata": {"modality": "mri", "submodality": "structural mri", "specimen": "homo sapiens",
                      "body_part": "heart", "medical_domain": ["cardiology", "radiology"], "stain": None,
                      "per_class_overrides": {}}}


def test_metadata_containers_vary_and_targets_score_full_reward():
    seen = Counter()
    for seed in range(200):
        s = metadata(ENTRY, {"labels": ["x"], "image": "/x.png"}, random.Random(seed))
        seen[s["container"]] += 1
        g = gold_for(s, None)
        assert g is not None and g["task"] == "metadata"
        assert reward(s["messages"][-1]["content"], g) == 1.0, s["container"]
        if s["container"] not in ("json:metadata", "json:metadata_official"):
            assert "rationale" not in s["messages"][-1]["content"].split("<answer>")[-1]
    assert set(seen) == {"json:metadata_official", "json:metadata", "json:metadata_fields", "tags:metadata"}
    assert seen["json:metadata_official"] > max(seen["json:metadata"], seen["json:metadata_fields"], seen["tags:metadata"])


def test_official_pass2_sample_matches_the_brief():
    import json
    from eval.metadata_eval import OFFICIAL_PASS2
    from train.rewards import extract_answer
    for seed in range(400):
        s = metadata(ENTRY, {"labels": ["x"], "image": "/x.png"}, random.Random(seed))
        if s["container"] == "json:metadata_official":
            break
    user, answer = s["messages"][0]["content"], s["messages"][-1]["content"]
    obj = json.loads(answer)
    words = list(obj["predicted_metadata"])
    assert user == "<image>" + OFFICIAL_PASS2.format(fields=", ".join(words))
    assert all("_" not in w for w in words) and set(obj) == {"predicted_metadata", "perception_rationale"}
    assert extract_answer(answer, "json:metadata_official")[1] == obj["predicted_metadata"]
    assert extract_answer('{"body part": "heart"}', "json:metadata_official") == (None, None)   # schema required
    assert reward(answer, gold_for(s, None)) == 1.0


def test_meta_style_weights_default_is_v7_and_byte_identical():
    from data_engine.build_shards import MixConfig
    from data_engine.tasks.build import META_STYLES, OFFICIAL_META_WEIGHTS
    assert list(META_STYLES) == ["official", "rationale_json", "fields_json", "tags"]
    assert OFFICIAL_META_WEIGHTS == [0.6, 0.15, 0.15, 0.1] and MixConfig().meta_style_weights == OFFICIAL_META_WEIGHTS
    for seed in range(300):
        rec = {"labels": ["x"], "image": "/x.png"}
        assert metadata(ENTRY, rec, random.Random(seed)) == \
            metadata(ENTRY, rec, random.Random(seed), None, list(OFFICIAL_META_WEIGHTS))


def test_meta_style_weights_official_only():
    seen = Counter()
    for seed in range(300):
        s = metadata(ENTRY, {"labels": ["x"], "image": "/x.png"}, random.Random(seed), None, [1, 0, 0, 0])
        seen[s["container"]] += 1
        assert s["thinking_branch"] is False and s["messages"][0]["role"] == "user"
    assert seen == {"json:metadata_official": 300}


def test_meta_style_weights_rejected_when_invalid():
    import pytest
    from data_engine.build_shards import MixConfig
    for bad in ([1, 0, 0], [0, 0, 0, 0], [1, -1, 0, 1], [float("nan"), 0, 0, 1], "abcd", None):
        with pytest.raises(ValueError):
            MixConfig(meta_style_weights=bad)
        with pytest.raises(ValueError):
            metadata(ENTRY, {"labels": ["x"], "image": "/x.png"}, random.Random(0), None, bad if bad is not None else [])
