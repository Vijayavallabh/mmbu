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
        if s["container"] != "json:metadata":
            assert "rationale" not in s["messages"][-1]["content"].split("<answer>")[-1]
    assert set(seen) == {"json:metadata", "json:metadata_fields", "tags:metadata"}
    assert seen["json:metadata"] > seen["tags:metadata"]
