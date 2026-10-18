import json
import random

from train.projection_sampling import rival_terms, split_target, valid_candidate, word_cut

ENTRY = {"labels": [{"native": "Liver", "target": "liver", "renderings": ["hepatic tissue"]},
                    {"native": "Liver Ligament", "target": "liver ligament"},
                    {"native": "Gallbladder", "target": "gallbladder"},
                    {"native": "2", "target": "2"}]}


def test_split_and_render_every_container():
    cases = [
        ("tags", "The visible features are most consistent with liver.\n<answer>liver</answer>", ["liver"]),
        ("plain", "The marked region shows features most consistent with BI-RADS 2. Answer: BI-RADS 2", ["BI-RADS 2"]),
        ("json:answer_reasoning", json.dumps({"answer": "liver", "reasoning": "It is liver."}), ["liver"]),
        ("json:rationale_answer", '<think>\nI will answer directly.\n</think>\n\n'
                                  + json.dumps({"rationale": "Two lesions are visible.", "answer": ["a", "b"]}), ["a", "b"]),
        ("json:metadata", json.dumps({"rationale": "Grey CT slice.", "modality": "ct"}), []),
    ]
    for container, content, answers in cases:
        sp = split_target(content, container)
        assert sp is not None and sp["render"](sp["rationale"]) == content and sp["answers"] == answers
        new = sp["render"]("A new sentence about the image")
        assert new != content and "A new sentence about the image" in new
    sp = split_target(json.dumps({"answer": [[1, 2, 3, 4]], "reasoning": "Boxes."}), "json:answer_reasoning")
    assert sp["answers"] == [] and json.loads(sp["render"]("x y"))["answer"] == [[1, 2, 3, 4]]   # boxes untouched
    assert split_target("no container here", "tags") is None
    assert split_target("{not json", "json:answer_reasoning") is None


def test_rivals_and_candidate_filter():
    rivals = rival_terms(ENTRY, ["liver"])
    assert valid_candidate("The smooth reddish-brown organ surface fills most of the view, typical of liver.", rivals)
    assert not valid_candidate("This looks like gallbladder wall rather than anything else here.", rivals)
    assert not valid_candidate("The liver ligament crosses the field of view near the top.", rivals)   # rival contains answer
    assert valid_candidate("A broad band of tissue crosses grade 2 of the frame, typical of liver.", rivals)  # '2' too short
    assert not valid_candidate("Too short", rivals)
    assert not valid_candidate("The organ is liver here. Answer: liver and nothing else at all", rivals)
    assert valid_candidate('It is "liver" because the surface is smooth and dark red.', rivals)          # quotes ok
    assert not valid_candidate('The organ {liver} has a smooth and dark red surface here.', rivals)       # braces not


def test_word_cut_keeps_a_prefix_of_whole_words():
    rng = random.Random(0)
    text = "The visible features in this image are consistent with liver."
    for _ in range(50):
        cut = word_cut(text, rng)
        assert text.startswith(cut.rstrip()) and len(cut.split()) < len(text.split())


def test_incomplete_sentences_are_rejected():
    from train.projection_sampling import reject_reason
    assert reject_reason("The image characteristics indicate the reported acquisition", []) == "incomplete"
    assert reject_reason("The image characteristics indicate the reported acquisition.", []) is None


def test_first_sentence_trims_run_on_output():
    from train.projection_sampling import first_sentence
    assert first_sentence("The nucleus is bilobed. Granules are orange. Therefore eosinophil.") == "The nucleus is bilobed."
    assert first_sentence("A lesion of 2.5 mm is seen near the duct.") == "A lesion of 2.5 mm is seen near the duct."
    assert first_sentence("no period at the end") == "no period at the end"
