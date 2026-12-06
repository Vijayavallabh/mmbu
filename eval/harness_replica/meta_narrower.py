"""Documented narrower-than relations between Pass-2 metadata values: the one table that lets the deterministic field
matcher (official_score.meta_field_credit; eval.metadata_eval.score_one, eval.strict_rescore and
eval.harness_replica.sanity.dev_score go through it) follow the organizers' ruling of 2026-12-04
(docs/office_hours_log.md): "Metadata is not exact matching and more specific is ok but not broader. It is generally
lenient."

A predicted value earns a field's credit when it matches the gold value or a documented synonym (as before), or when it
is a documented NARROWER value of the gold value; never when it is broader. Narrower-than relations come only from
documented sources, each row with its provenance:
  - DOCUMENTED: the registry specificity audit of 2026-12-04 (rule-meta 66014e5; every card change pinned in
    tests/test_metadata_specificity.py AUDIT, each card's reason in metadata.specificity_provenance) and its later
    follow-ups (FOLLOW_UPS there): the old card value -> the new, more specific value of the same field. The specimen
    rows are also the MMBU paper's specimen types (arXiv 2606.06696 section 3.3: 'human tissue', 'human fluid',
    'human smear', prepared forms of the organism 'homo sapiens').
  - taxonomy_rows(): the taxonomy's own hierarchy (data_engine/registry/taxonomy.yaml): every submodality names its
    modality (paper Fig. 3b / Fig. 10), so it is a narrower value of the modality field. A submodality whose name or
    synonym is itself a top-level modality or a synonym of one ('clinical photography') names a sibling modality and is
    left out.
Relations carry over to documented taxonomy synonyms of either side (modality and submodality values) and are
transitive. Values never come from the dev set or the organizers' website files (docs/compliance.md section 3).
Evaluation only: the RL reward (train.rewards.metadata_score) keeps exact matching.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

TAXONOMY_PATH = Path(__file__).resolve().parents[2] / "data_engine" / "registry" / "taxonomy.yaml"
RULING = "organizer e-mail of 2026-12-04 (docs/office_hours_log.md): more specific is ok but not broader"
_AUDIT = "registry specificity audit 2026-12-04 (rule-meta 66014e5; tests/test_metadata_specificity.py AUDIT)"
_PAPER_SPECIMEN = "arXiv 2606.06696 section 3.3 specimen types ('human tissue, human fluid, human smear')"

# field (snake_case) | broader value | narrower value | provenance
DOCUMENTED: tuple[tuple[str, str, str, str], ...] = (
    ("specimen", "homo sapiens", "human tissue",
     f"{_PAPER_SPECIMEN}; {_AUDIT}: 76 cards (histopathology sections, tissue microarrays, ex vivo specimens)"),
    ("specimen", "homo sapiens", "human smear",
     f"{_PAPER_SPECIMEN}; {_AUDIT}: 22 cards (blood, bone marrow, Pap and semen smears)"),
    ("specimen", "homo sapiens", "human fluid",
     f"{_PAPER_SPECIMEN}; {_AUDIT}: 9 cards (wet semen preparations, urine)"),
    ("body_part", "breast", "breast tissue",
     f"{_AUDIT}: 12 breast histopathology cards and the tcga_ut breast class (both values in paper Fig. 3d)"),
    ("body_part", "chest", "lung", f"{_AUDIT}: lidc_idri_diagnosis, lidc_idri_malignancy, lidc_idri_nodule, "
                                   "luna16_lungs"),
    ("body_part", "chest", "heart", f"{_AUDIT}: focus_fetal_heart (fetal four-chamber view)"),
    ("body_part", "head and neck", "nasopharynx", f"{_AUDIT}: npc_mri_gtv"),
    ("body_part", "head and neck", "nasal cavity and paranasal sinuses", f"{_AUDIT}: nasalseg_ct"),
    ("body_part", "abdomen", "liver",
     "2026-12-05 follow-up of the registry specificity audit (tests/test_metadata_specificity.py FOLLOW_UPS): chaos_ct"),
    ("medical_domain", "obstetrics & gynecology", "gynecology",
     f"arXiv 2606.06696 v1 Fig. 8 domain ring (taxonomy.yaml domains); {_AUDIT}: 23 gynecologic, non-obstetric cards"),
)


def field_key(field: str) -> str:
    """'body part' / 'body_part' -> 'body_part' (official_score.snake)."""
    return "_".join(field.strip().replace("_", " ").split())


def _norm(s) -> str:
    from train.rewards import norm
    return norm(s)


@lru_cache(maxsize=1)
def _taxonomy() -> dict:
    import yaml
    return yaml.safe_load(TAXONOMY_PATH.read_text())


def _names(key: str) -> dict[str, frozenset]:
    """Taxonomy entries of `key` (modalities / submodalities) -> the entry's normalised name and synonyms."""
    return {k: frozenset(_norm(x) for x in [k, *(v or {}).get("synonyms", [])]) for k, v in _taxonomy()[key].items()}


def taxonomy_rows() -> tuple[tuple[str, str, str, str], ...]:
    """The taxonomy hierarchy as table rows: modality <- each of its submodalities (siblings left out)."""
    top = frozenset().union(*_names("modalities").values())
    subs = _names("submodalities")
    rows = []
    for sub, spec in _taxonomy()["submodalities"].items():
        parent = (spec or {}).get("modality")
        if parent and not subs[sub] & top:
            rows.append(("modality", parent, sub, f"data_engine/registry/taxonomy.yaml: submodality '{sub}' of "
                                                  f"modality '{parent}' (arXiv 2606.06696 v1 Fig. 3b / Fig. 10)"))
    return tuple(rows)


def rows() -> tuple[tuple[str, str, str, str], ...]:
    """Every narrower-than relation with its provenance: DOCUMENTED plus the taxonomy hierarchy."""
    return DOCUMENTED + taxonomy_rows()


def _synonyms(field: str, value: str) -> frozenset:
    """The value and its documented taxonomy synonyms (modality and submodality values only), normalised."""
    v = _norm(value)
    out = {v}
    if field in ("modality", "submodality"):
        for key in ("modalities", "submodalities"):
            for members in _names(key).values():
                if v in members:
                    out |= members
    return frozenset(out)


@lru_cache(maxsize=1)
def table() -> dict[str, dict[str, frozenset]]:
    """field -> normalised value -> every documented narrower value (synonyms included, transitive closure)."""
    direct: dict[str, dict[str, set]] = {}
    for field, broad, narrow, _ in rows():
        for b in _synonyms(field, broad):
            direct.setdefault(field, {}).setdefault(b, set()).update(_synonyms(field, narrow))
    out: dict[str, dict[str, frozenset]] = {}
    for field, d in direct.items():
        closed = {}
        for b, first in d.items():
            seen, todo = set(), list(first)
            while todo:
                n = todo.pop()
                if n not in seen:
                    seen.add(n)
                    todo.extend(d.get(n, ()))
            closed[b] = frozenset(seen)
        out[field] = closed
    return out


def narrower_values(field: str, value) -> frozenset:
    """Normalised documented values narrower than `value` in `field` (empty when none are documented)."""
    return table().get(field_key(field), {}).get(_norm(value), frozenset())


def lift_to_gold(field: str, got: frozenset, want: frozenset) -> frozenset:
    """Multi-valued fields (normalised value sets): a predicted value that is a documented narrower value of a gold value
    counts as that gold value (for the Jaccard index); every other value stays as it is."""
    out = set()
    for g in got:
        if g not in want:
            parents = sorted(w for w in want if g in narrower_values(field, w))
            g = parents[0] if parents else g
        out.add(g)
    return frozenset(out)
