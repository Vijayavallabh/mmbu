import json
import random
from collections import Counter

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


# ---- the record's class modality (tasks.build._card, 2026-12-15) ------------------------------------------------------
# _sub and build_context read the modality and submodality of the record's class per_class_overrides (its first label,
# as the metadata pass does) when the class overrides the modality with another one, so a CT class of an MRI-level entry
# is not called MRI. Before, they read the entry level only; the entry level without the overrides (_entry_level) is
# therefore what the earlier code rendered, and it is what every class without a modality change still renders.
MIXED = {
    "id": "example_mixed", "mmbu_source_risk": "none",
    "labels": [{"native": n, "target": n.split(": ")[1] + " finding", "provenance": "x"}
               for n in ("ct: nodule", "ct: gap", "ct: nosub", "mri: edema", "mri: sub", "mri: other", "mri: null",
                         "mri: plain")],
    "question": {"options_name": "finding", "context": "A computed tomography or magnetic resonance image of the body"},
    "metadata": {"medical_domain": ["radiology"], "modality": "mri", "submodality": "structural mri",
                 "specimen": "homo sapiens", "body_part": None, "stain": None, "provenance": "x",
                 "per_class_overrides": {
                     "ct: nodule": {"modality": "ct", "submodality": "conventional ct", "body_part": "lung"},
                     "ct: gap": {"modality": "ct", "submodality": None},            # taxonomy gap: the class modality
                     "ct: nosub": {"modality": "ct"},                             # no submodality: never the MRI one
                     "mri: edema": {"modality": "mri", "submodality": "structural mri", "body_part": "brain"},
                     "mri: sub": {"submodality": "other mri"},     # same modality, more specific submodality
                     "mri: other": {"body_part": "knee"},
                     "mri: null": {"modality": None, "body_part": "spine"}}},    # 'mri: plain' has no override
}
KINDS = ("ungrounded_classification", "grounded_box", "detection", "counting")


def _entry_level(entry):
    import copy
    e = copy.deepcopy(entry)
    e["metadata"].pop("per_class_overrides", None)
    return e


def _class_rec(entry, native):
    return {"dataset_id": entry["id"], "image": "/tmp/x.jpg", "labels": [native], "boxes": [[4, 5, 30, 20]],
            "box_labels": [native], "count": 2, "relpath": native, "group": native}


def _render(entry, rec, kind, seed):
    rng = random.Random(seed)
    if kind == "ungrounded_classification":
        return B.ungrounded(entry, rec, rng)
    if kind == "grounded_box":
        return B.grounded(entry, rec, rng, kind)
    if kind == "detection":
        return B.detection(entry, rec, rng, rec["box_labels"][0])
    return B.counting(entry, rec, rng, "objects", "object")


def _text(s):
    return "\n".join(m["content"] for m in s["messages"])


def test_class_modality_override_renders_the_class_modality():
    """A CT class of an MRI-level entry: its question, rationale and think text name 'conventional ct', its modality
    context says 'A ct image', no text says 'mri', and the sample is the entry-level one with exactly those words
    replaced (same draws, same everything else)."""
    rec = _class_rec(MIXED, "ct: nodule")
    assert B._sub(MIXED, rec) == "conventional ct" and B._card(MIXED, rec)["modality"] == "ct"
    seen = Counter()
    for kind in KINDS:
        for seed in range(150):
            s = _render(MIXED, rec, kind, seed)
            assert "mri" not in _text(s).lower(), (kind, seed, _text(s))
            old = json.dumps(_render(_entry_level(MIXED), rec, kind, seed))
            assert json.dumps(s) == old.replace("structural mri", "conventional ct").replace("A mri image", "A ct image")
            seen["context"] += "A ct image" in s["messages"][-2]["content"]
            seen["think"] += s["messages"][-1]["content"].startswith("<think>\nThe image is a conventional ct;")
            seen["prompt_or_rationale"] += "conventional ct" in _strip_think(s["messages"][-1]["content"]) + \
                s["messages"][-2]["content"]
    assert min(seen.values()) > 0 and len(seen) == 3, seen


def test_class_modality_override_without_submodality_falls_back_to_the_class_modality():
    """A class that changes the modality and gives no submodality (null or absent) is named by its modality, never by
    the entry's submodality of the other modality."""
    for native in ("ct: gap", "ct: nosub"):
        rec = _class_rec(MIXED, native)
        assert B._sub(MIXED, rec) == "ct" and B._card(MIXED, rec)["submodality"] is None
        for seed in range(60):
            s = _render(MIXED, rec, "ungrounded_classification", seed)
            assert "mri" not in _text(s).lower() and "None" not in _text(s)


def test_classes_without_a_modality_change_render_exactly_as_the_entry_level():
    """Overrides that repeat the entry's modality, change only the submodality within the same modality, give a null
    modality or touch other fields only, classes without an override, records without labels, and entries without
    per_class_overrides (ENTRY's override is body_part only): every task renders byte for byte as the entry level, i.e.
    as before."""
    cases = [(MIXED, _class_rec(MIXED, n)) for n in ("mri: edema", "mri: sub", "mri: other", "mri: null", "mri: plain")]
    cases += [(MIXED, dict(_class_rec(MIXED, "mri: plain"), labels=[])), (ENTRY, REC), (_entry_level(ENTRY), REC)]
    for entry, rec in cases:
        assert B._card(entry, rec) is entry["metadata"]
        assert B._sub(entry, rec) == B._sub(entry) == entry["metadata"]["submodality"]
        for kind in KINDS:
            if kind == "ungrounded_classification" and not rec["labels"]:
                continue
            for seed in range(40):
                assert _render(entry, rec, kind, seed) == _render(_entry_level(entry), rec, kind, seed), (kind, seed)
    assert B._card(MIXED, None) is MIXED["metadata"]
    for lvl in ("modality", "full", "none"):                   # build_context without a record: the entry level
        assert B.build_context(MIXED, lvl, random.Random(1)) == \
            B.build_context(MIXED, lvl, random.Random(1), _class_rec(MIXED, "mri: sub"))
    assert "A mri image" in B.build_context(MIXED, "modality", random.Random(1))
    assert "A ct image" in B.build_context(MIXED, "modality", random.Random(1), _class_rec(MIXED, "ct: nodule"))


def test_registry_class_overrides_change_the_text_of_one_entry_only():
    """In the registry, only radimagenet_vqa_ct_mri_pathology has classes of another modality than its entry level
    (its 34 CT classes). The entries whose classes override only the submodality within the entry's modality
    (endoscopy: colonoscopy / gastroscopy under white-light endoscopy; fetal ultrasound: b-mode / color doppler) render
    every class byte for byte as the entry level: the v9 shards rendered them so (render code e8086b1b). A new entry
    with classes of another modality changes only its own samples; list it here once its wording is checked."""
    import yaml
    from data_engine.registry.ledger import DATASETS
    changed, submodality_only = {}, set()
    for f in sorted(DATASETS.glob("*.yaml")):
        e = yaml.safe_load(f.read_text())
        over = (e.get("metadata") or {}).get("per_class_overrides") or {}
        for native, o in over.items():
            rec = _class_rec(e, native)
            if B._card(e, rec) is not e["metadata"]:
                changed.setdefault(e["id"], set()).add(native)
                continue
            if (o or {}).get("submodality", e["metadata"].get("submodality")) != e["metadata"].get("submodality"):
                submodality_only.add(e["id"])
                for seed in range(3):
                    s = _render(e, rec, "ungrounded_classification", seed)
                    assert s == _render(_entry_level(e), rec, "ungrounded_classification", seed), (e["id"], native)
    assert {k: len(v) for k, v in changed.items()} == {"radimagenet_vqa_ct_mri_pathology": 34}
    assert submodality_only >= {"edd2020", "fetal_planes_organs_plane", "gastrovision", "hyperkvasir", "kvasir_v2"}
