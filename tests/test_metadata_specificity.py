"""Pass-2 metadata specificity (organizer e-mail of 2026-12-04, docs/office_hours_log.md: "Metadata is not exact matching
and more specific is ok but not broader"). Registry metadata cards carry the most specific value that the dataset's own
documentation and the MMBU paper's vocabulary (arXiv 2606.06696; docs/compliance.md section 3) support, never a broader
one, and the Pass-2 renderer emits those values unchanged."""
import copy
import json
import random
import re

import pytest

from data_engine.registry.ledger import load_entries, terms_hash
from data_engine.registry.validate import TAXONOMY, validate_entry
from data_engine.tasks.build import metadata

HUMAN_FORMS = {"human tissue", "human fluid", "human smear"}      # paper section 3.3 specimen types
MICROSCOPY = {"light microscopy", "fluorescence microscopy", "electron microscopy"}
PREPARED = re.compile(r"smear|tissue section|section of [\w ,-]*tissue|tissue microarray|biops|semen|urine|aspirate|"
                      r"paraffin|resected|excised|surgical specimen|\btissue\b", re.I)
OBSTETRIC = re.compile(r"fetal|fetus|prenatal|pregnan|labou?r|gestation|trimester", re.I)
OG, GYN = "obstetrics & gynecology", "gynecology"


@pytest.fixture(scope="module")
def entries():
    return load_entries()


def _specimens(e: dict) -> list:
    m = e["metadata"]
    return [m.get("specimen")] + [o["specimen"] for o in (m.get("per_class_overrides") or {}).values() if "specimen" in o]


def _domains(e: dict) -> list:
    d = e["metadata"].get("medical_domain") or []
    return [d] if isinstance(d, str) else list(d)


def _values(sample: dict) -> dict:
    body = sample["messages"][-1]["content"]
    if sample["container"] == "tags:metadata":
        body = re.search(r"<answer>(.*)</answer>", body, re.S).group(1)
    obj = json.loads(body)
    obj = obj.get("predicted_metadata", obj)
    return {k.replace(" ", "_"): v for k, v in obj.items() if k not in ("rationale", "perception_rationale")}


def _rendered(entry: dict, native=None, n: int = 60) -> dict:
    """Every value the Pass-2 renderer gives each field over n draws."""
    seen: dict = {}
    for seed in range(n):
        rec = {"labels": [native] if native else [], "image": "/x.png"}
        for f, v in _values(metadata(entry, rec, random.Random(f"{entry['id']}:{seed}"))).items():
            seen.setdefault(f, set()).add(v)
    return seen


def test_taxonomy_holds_the_paper_specimen_types_and_gynecology():
    assert HUMAN_FORMS <= set(TAXONOMY["specimen_examples"])
    assert {GYN, OG} <= set(TAXONOMY["domains"])
    assert "breast tissue" in TAXONOMY["body_parts_examples"]


def test_human_specimens_are_the_organism_or_a_paper_preparation_form(entries):
    for eid, e in entries.items():
        for s in _specimens(e):
            if isinstance(s, str) and s.startswith("human"):
                assert s in HUMAN_FORMS, (eid, s)


def test_microscopy_of_human_material_names_the_preparation(entries):
    """An organism-level human specimen is kept only for in vivo or cultured-cell microscopy; sections, smears and fluids
    use the paper's specimen types, and each type agrees with the card's documented preparation (question.context)."""
    n = {k: 0 for k in HUMAN_FORMS}
    for eid, e in entries.items():
        m, ctx = e["metadata"], e["question"]["context"]
        if m["modality"] in MICROSCOPY and m.get("specimen") == "homo sapiens":
            assert not PREPARED.search(ctx), (eid, ctx)
        if m.get("specimen") in HUMAN_FORMS:
            n[m["specimen"]] += 1
            want = {"human tissue": r"tissue|section|biops|specimen", "human smear": r"smear|cytology",
                    "human fluid": r"semen|urine"}[m["specimen"]]
            assert re.search(want, ctx, re.I), (eid, m["specimen"], ctx)
    assert n["human tissue"] >= 70 and n["human smear"] >= 20 and n["human fluid"] >= 9, n


def test_breast_histopathology_uses_the_paper_tissue_body_part(entries):
    for eid, e in entries.items():
        m = e["metadata"]
        parts = [(None, m.get("body_part"))] + [(k, o.get("body_part")) for k, o in
                                                (m.get("per_class_overrides") or {}).items()]
        for native, bp in parts:
            if m["modality"] == "light microscopy" and bp == "breast":
                pytest.fail(f"{eid} {native}: breast histopathology uses 'breast tissue' (paper Fig. 3d)")
    assert entries["tcga_ut"]["metadata"]["per_class_overrides"]["Breast_invasive_carcinoma"]["body_part"] == \
        "breast tissue"


def test_obstetrics_and_gynecology_is_kept_only_for_obstetric_sources(entries):
    n_gyn = 0
    for eid, e in entries.items():
        doms, ctx = _domains(e), e["question"]["context"]
        assert not (OG in doms and GYN in doms), eid
        if OG in doms:
            assert OBSTETRIC.search(ctx), (eid, ctx)
        if GYN in doms:
            n_gyn += 1
            assert not OBSTETRIC.search(ctx), (eid, ctx)
    assert n_gyn >= 23


def test_specificity_provenance_is_recorded_and_outside_the_licence_hash(entries):
    changed = [e for e in entries.values() if e["metadata"].get("specificity_provenance")]
    assert len(changed) >= 130
    for e in changed:
        note = e["metadata"]["specificity_provenance"]
        assert "2026-12-04" in note and "arXiv 2606.06696" in note, e["id"]
        before = copy.deepcopy(e)
        before["metadata"].update(specimen="homo sapiens", body_part="breast", medical_domain=[OG])
        assert terms_hash(before) == terms_hash(e)       # metadata never enters the ledger's terms_hash


def test_gynecology_validates_and_an_invented_domain_does_not(entries):
    e = copy.deepcopy(entries["pannuke_uterus"])
    assert validate_entry(e) == []
    e["metadata"]["medical_domain"] = ["oncology", "pathology", "obstetrics"]
    assert any("not in paper taxonomy" in x for x in validate_entry(e))


def test_pass2_render_emits_the_specific_values(entries):
    seen = _rendered(entries["pannuke_uterus"])
    assert seen["specimen"] == {"human tissue"} and seen["medical_domain"] == {"oncology, pathology, gynecology"}
    seen = _rendered(entries["pannuke_breast"])
    assert seen["body_part"] == {"breast tissue"} and seen["specimen"] == {"human tissue"}
    assert _rendered(entries["nlm_malaria_thin_pf_smears"])["specimen"] == {"human smear"}
    assert _rendered(entries["visem_tracking"])["specimen"] == {"human fluid"}
    assert _rendered(entries["lidc_idri_nodule"])["body_part"] == {"lung"}
    assert _rendered(entries["tcga_ut"], "Breast_invasive_carcinoma")["body_part"] == {"breast tissue"}
    assert _rendered(entries["kvasir_seg"])["specimen"] == {"homo sapiens"}            # in vivo: the organism
    assert _rendered(entries["hc18_fetal_head"])["medical_domain"] == {OG}               # obstetric source
    org = entries["nuinsseg_organ"]
    mouse = next(k for k, o in org["metadata"]["per_class_overrides"].items() if o.get("specimen") == "mus musculus")
    assert _rendered(org, mouse)["specimen"] == {"mus musculus"}                         # class override still wins
    assert _rendered(org)["specimen"] == {"human tissue"}
