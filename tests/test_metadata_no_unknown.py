"""Official Pass-2 rule (Submission Guide: "A metadata field answered `unknown` scores 0"): no training answer holds
'unknown' (or another no-value placeholder) as a metadata value; a field without a ground-truth value is never
requested."""
import json
import random
import re

import pytest

from data_engine.registry.ledger import load_entries
from data_engine.tasks.build import META_FIELDS, NO_VALUE, metadata

REC = {"labels": ["x"], "image": "/x.png"}


def _values(sample: dict) -> dict:
    """Requested field -> answered value, from any of the four Pass-2 containers."""
    body = sample["messages"][-1]["content"]
    if sample["container"] == "tags:metadata":
        body = re.search(r"<answer>(.*)</answer>", body, re.S).group(1)
    obj = json.loads(body)
    obj = obj.get("predicted_metadata", obj)
    return {k.replace(" ", "_"): v for k, v in obj.items() if k not in ("rationale", "perception_rationale")}


def _is_placeholder(v) -> bool:
    return any(p.strip().lower() in NO_VALUE for p in str(v).split(","))


def test_fields_without_ground_truth_are_never_requested():
    entry = {"id": "toy", "mmbu_source_risk": "none",
             "metadata": {"modality": "mri", "submodality": "Unknown", "specimen": "homo sapiens", "body_part": ["unknown"],
                          "medical_domain": ["radiology", "unknown"], "stain": "N/A",
                          "per_class_overrides": {"x": {"specimen": " unknown "}}}}
    seen = set()
    for seed in range(300):
        s = metadata(entry, REC, random.Random(seed))
        vals = _values(s)
        seen |= set(vals)
        assert not any(_is_placeholder(v) for v in vals.values()), (s["container"], vals)
        assert "unknown" not in s["messages"][0]["content"].split("If a field genuinely")[0].lower()
    assert seen == {"modality", "medical_domain"}        # the only fields with a ground-truth value
    vocab = {"modality": ["mri", "ct", "unknown"]}
    for seed in range(200):
        s = metadata(entry, REC, random.Random(seed), vocab)
        if "Allowed modality values" in s["messages"][0]["content"]:
            assert "Allowed modality values: mri, ct." in s["messages"][0]["content"]
            break
    else:
        pytest.fail("no vocabulary prompt drawn")


def test_entry_without_any_ground_truth_field_is_an_error():
    entry = {"id": "toy", "mmbu_source_risk": "none", "metadata": {f: "unknown" for f in META_FIELDS}}
    with pytest.raises(ValueError, match="no metadata field"):
        metadata(entry, REC, random.Random(0))


def test_no_registry_entry_trains_an_unknown_metadata_value():
    for eid, e in sorted(load_entries().items()):
        if e.get("role", "train") != "train" or not e.get("metadata"):
            continue
        natives = [None] + sorted((e["metadata"].get("per_class_overrides") or {}))
        for i, native in enumerate(natives):
            for seed in range(8):
                s = metadata(e, {"labels": [native] if native else [], "image": "/x.png"}, random.Random(f"{eid}:{i}:{seed}"))
                vals = _values(s)
                assert vals and not any(_is_placeholder(v) for v in vals.values()), (eid, native, vals)
