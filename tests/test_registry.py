import copy

from data_engine.registry.validate import validate_entry

GOOD = {
    "id": "example_endoscopy", "name": "Example Endoscopy Set", "mmbu_source_risk": "possible_source",
    "source": {"url": "https://example.org/data", "download": [{"method": "http", "ref": "https://example.org/data.zip"}]},
    "license": {"terms": "CC BY 4.0", "url": "https://example.org/license", "tier": "A", "attribution": "cite X"},
    "split": {"official": {"train": "train/", "test": "test/"}, "use": ["train"], "group_key": "patient_id"},
    "tasks": [{"type": "ungrounded_classification"}, {"type": "detection"}],
    "labels": [{"native": "barretts", "target": "Barrett's esophagus", "renderings": ["barretts"], "provenance": "dataset README"}],
    "question": {"options_name": "finding", "context": "A white-light endoscopy image of the upper gastrointestinal tract"},
    "metadata": {"medical_domain": ["gastroenterology"], "modality": "endoscopy", "submodality": "white-light endoscopy",
                 "specimen": "homo sapiens", "body_part": "esophagus", "provenance": "dataset paper"},
    "adapter": "imagefolder",
}


def test_good_entry_passes():
    assert validate_entry(copy.deepcopy(GOOD)) == []


def test_rules_catch_violations():
    bad = copy.deepcopy(GOOD)
    bad["split"]["use"] = ["train", "test"]
    bad["labels"][0].pop("provenance")
    bad["metadata"]["modality"] = "magnetic resonance imaging"   # not the paper's canonical name
    bad["license"]["tier"] = "C"
    bad["source"]["download"].append({"method": "hf", "ref": "nirschl-lab/acevedo_et_al_2020"})
    errs = "\n".join(validate_entry(bad))
    for frag in ["never include 'test'", "missing provenance", "not in paper taxonomy", "tier C", "denylisted"]:
        assert frag in errs, frag


def test_excluded_dataset_rejected():
    bad = copy.deepcopy(GOOD)
    bad["name"] = "RadImageNet"
    assert any("excluded" in e for e in validate_entry(bad))


def test_submodality_must_match_modality():
    bad = copy.deepcopy(GOOD)
    bad["metadata"]["submodality"] = "dermoscopy"
    assert any("does not belong" in e for e in validate_entry(bad))


def test_hf_url_download_refs_checked_against_denylist():
    bad = copy.deepcopy(GOOD)
    bad["source"]["download"] = [{"method": "http", "ref": "https://huggingface.co/datasets/nirschl-lab/pbc/resolve/main/x.zip"}]
    assert any("denylisted" in e for e in validate_entry(bad))


def test_null_submodality_needs_a_documented_gap():
    e = copy.deepcopy(GOOD)
    e["metadata"]["submodality"] = None
    assert any("not in paper taxonomy" in x for x in validate_entry(e))
    e["metadata"]["submodality_note"] = "plain radiography has no paper submodality"
    assert validate_entry(e) == []
