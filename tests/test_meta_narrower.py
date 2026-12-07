"""The Pass-2 field matcher follows the organizers' ruling of 2026-12-04 (docs/office_hours_log.md: "Metadata is not exact
matching and more specific is ok but not broader. It is generally lenient."): a documented narrower value of the gold
value earns the field's credit, a broader one never does. The relations live in one table with provenance
(eval.harness_replica.meta_narrower); the RL reward keeps exact matching."""
import json
import re

import pytest

from eval.harness_replica import meta_narrower as M
from eval.harness_replica.official_parse import PASS2_FIELDS
from eval.harness_replica.official_score import meta_field_credit, snake

PAPER_SPECIMEN_TYPES = {"human tissue", "human fluid", "human smear"}          # arXiv 2606.06696 section 3.3
STATED = re.compile(r"\b(specimen|body_part|medical_domain|modality|submodality|stain) '([^']+)' -> '([^']+)'")


@pytest.fixture(scope="module")
def entries():
    from data_engine.registry.ledger import load_entries
    return load_entries()


def _official(**fields) -> str:
    return json.dumps({"predicted_metadata": fields, "perception_rationale": "visible evidence"})


def test_every_row_has_provenance_and_names_a_pass2_field():
    fields = {snake(f) for f in PASS2_FIELDS}
    assert len(M.rows()) > len(M.DOCUMENTED)                        # the taxonomy hierarchy adds modality rows
    for field, broad, narrow, prov in M.rows():
        assert field in fields and broad and narrow and M._norm(broad) != M._norm(narrow), (field, broad, narrow)
        assert len(prov) > 20 and ("arXiv 2606.06696" in prov or "specificity audit" in prov), prov


def test_documented_rows_are_the_audit_relations_and_the_paper_specimen_types():
    assert {(f, b, n) for f, b, n, _ in M.DOCUMENTED} == {
        ("specimen", "homo sapiens", "human tissue"), ("specimen", "homo sapiens", "human smear"),
        ("specimen", "homo sapiens", "human fluid"), ("body_part", "breast", "breast tissue"),
        ("body_part", "chest", "lung"), ("body_part", "chest", "heart"), ("body_part", "head and neck", "nasopharynx"),
        ("body_part", "head and neck", "nasal cavity and paranasal sinuses"), ("body_part", "abdomen", "liver"),
        ("medical_domain", "obstetrics & gynecology", "gynecology")}
    assert {n for f, b, n, _ in M.DOCUMENTED if f == "specimen"} == PAPER_SPECIMEN_TYPES
    assert all("section 3.3" in p for f, _, _, p in M.DOCUMENTED if f == "specimen")


def test_the_table_and_the_registry_narrowings_agree(entries):
    """Every narrowing a card states in metadata.specificity_provenance (the 2026-12-04 audit and its follow-ups) is a
    table relation, and every DOCUMENTED row is stated by at least one card: a later narrowing adds its row here."""
    stated = set()
    for e in entries.values():
        stated |= set(STATED.findall((e.get("metadata") or {}).get("specificity_provenance") or ""))
    assert len(stated) >= 10
    for field, old, new in stated:
        assert M._norm(new) in M.narrower_values(field, old), (field, old, new)
    assert {(f, b, n) for f, b, n, _ in M.DOCUMENTED} <= stated


def test_taxonomy_hierarchy_rows_are_submodalities_of_their_modality_without_siblings():
    rows = {(b, n) for f, b, n, _ in M.taxonomy_rows()}
    assert all(f == "modality" for f, *_ in M.taxonomy_rows())
    assert ("x-ray", "chest x-ray") in rows and ("light microscopy", "brightfield") in rows
    assert ("optical imaging", "clinical photography") not in rows       # also a top-level modality: a sibling


def test_narrower_answers_score_and_broader_answers_score_zero():
    for field, broad, narrow, _ in M.rows():
        assert meta_field_credit(field, narrow, [broad]) == 1.0, (field, broad, narrow)
        assert meta_field_credit(field, narrow, [broad], narrower=False) == 0.0, (field, broad, narrow)
        assert meta_field_credit(field, broad, [narrow]) == 0.0, (field, broad, narrow)      # broader: never


def test_siblings_and_unrelated_values_score_zero():
    assert meta_field_credit("body_part", "heart", ["lung"]) == 0.0                 # both narrower than chest
    assert meta_field_credit("specimen", "human smear", ["human tissue"]) == 0.0
    assert meta_field_credit("specimen", "human tissue", ["mus musculus"]) == 0.0
    assert meta_field_credit("modality", "clinical photography", ["optical imaging"]) == 0.0
    assert meta_field_credit("modality", "brightfield", ["x-ray"]) == 0.0
    assert meta_field_credit("submodality", "x-ray", ["mammography"]) == 0.0        # a modality is broader
    assert meta_field_credit("body part", "chest", ["lung"]) == 0.0                  # space form of the field name
    assert meta_field_credit("specimen", None, ["homo sapiens"]) == 0.0


def test_synonyms_carry_over_and_relations_are_transitive(monkeypatch):
    assert meta_field_credit("modality", "CXR", ["x-ray"]) == 1.0                    # synonym of a narrower value
    assert meta_field_credit("modality", "mammogram", ["radiography"]) == 1.0        # synonym of the gold value
    assert meta_field_credit("body part", "Breast Tissue", ["Breast"]) == 1.0
    monkeypatch.setattr(M, "DOCUMENTED", M.DOCUMENTED + (("body_part", "lung", "left lung", "test only"),))
    M.table.cache_clear()
    try:
        assert "left lung" in M.narrower_values("body_part", "chest")
        assert meta_field_credit("body_part", "left lung", ["chest"]) == 1.0
    finally:
        monkeypatch.undo()
        M.table.cache_clear()
    assert "left lung" not in M.narrower_values("body_part", "chest")


def test_no_value_is_narrower_than_itself_or_than_a_narrower_value():
    for field, d in M.table().items():
        for value, narrower in d.items():
            assert value not in narrower, (field, value)
            for n in narrower:
                assert value not in M.narrower_values(field, n), (field, value, n)


def test_medical_domain_sets_credit_a_narrower_domain_as_the_gold_domain_it_refines():
    og = ["obstetrics & gynecology", "oncology"]
    assert meta_field_credit("medical_domain", "gynecology, oncology", og) == 1.0
    assert meta_field_credit("medical_domain", "gynecology", og) == 0.5
    assert meta_field_credit("medical_domain", "gynecology, oncology", og, narrower=False) == pytest.approx(1 / 3)
    assert meta_field_credit("medical_domain", ["surgery", "gynecology", "obstetrics & gynecology"],
                             ["surgery", "obstetrics & gynecology"]) == 1.0
    assert meta_field_credit("medical_domain", "obstetrics & gynecology, oncology",
                             ["gynecology", "oncology"]) == pytest.approx(1 / 3)      # broader: no credit
    assert meta_field_credit("medical domain", "radiology, oncology", ["radiology"]) == 0.5


def test_score_one_credits_narrower_answers_on_pre_ruling_gold_and_never_the_reverse():
    from eval.metadata_eval import score_one
    broad = {"specimen": "homo sapiens", "body_part": "breast", "modality": "light microscopy",
             "medical_domain": "oncology, pathology, obstetrics & gynecology"}
    narrow = {"specimen": "human tissue", "body_part": "breast tissue", "modality": "light microscopy",
              "medical_domain": "oncology, pathology, gynecology"}
    res = score_one(_official(**{k.replace("_", " "): v for k, v in narrow.items()}), broad)
    assert res["all_correct"] and res["credit"] == 1.0
    old = score_one(_official(**narrow), broad, narrower=False)
    assert old["credit"] == pytest.approx((0 + 0 + 1 + 0.5) / 4)
    rev = score_one(_official(**broad), narrow)
    assert rev["per_field"] == {"specimen": 0.0, "body_part": 0.0, "modality": 1.0, "medical_domain": 0.5}


def test_rl_reward_keeps_exact_matching():
    from train.rewards import metadata_score
    assert metadata_score({"specimen": "human tissue"}, {"specimen": ["homo sapiens"]}) == 0.0
    assert metadata_score({"medical_domain": "gynecology"}, {"medical_domain": ["obstetrics & gynecology"]}) == 0.0


def test_strict_rescore_reports_exact_credit_and_changed_items_per_field():
    from eval.strict_rescore import pass2_report
    items = {"a": {"metadata_gt": {"specimen": "homo sapiens", "body_part": "chest"}},
             "b": {"metadata_gt": {"specimen": "human tissue", "body_part": "lung"}}}
    preds = [{"id": "a", "raw": _official(specimen="human smear", **{"body part": "chest"})},
             {"id": "b", "raw": _official(specimen="homo sapiens", **{"body part": "lung"})},
             {"id": "zz", "raw": _official(specimen="homo sapiens")}]                  # not an item: not scored
    rep = pass2_report(items, preds)
    assert rep["n"] == 2 and rep["strict"] == 0.75 and rep["strict_exact_match"] == 0.5 and rep["lenient"] == 0.75
    assert rep["narrower_changed_items"] == {"specimen": 1}


def test_dev_scorer_matcher_credits_a_narrower_value():
    from eval.harness_replica.sanity import dev_score as D
    rec = {"metadata_modality": "x-ray", "metadata_submodality": "", "metadata_specimen": "Homo sapiens",
           "metadata_body_part": "chest", "metadata_stain": "", "metadata_medical_domain": "['Radiology']"}
    gold = D.pass2_gold(rec)
    assert D.meta_field_credit("specimen", "human tissue", gold["specimen"]) == 1.0
    assert D.meta_field_credit("body part", "lung", gold["body part"]) == 1.0
    assert D.meta_field_credit("modality", "chest x-ray", gold["modality"]) == 1.0
    assert D.meta_field_credit("specimen", "homo sapiens", D.pass2_gold(dict(
        rec, metadata_specimen="human tissue"))["specimen"]) == 0.0
