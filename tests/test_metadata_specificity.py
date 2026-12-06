"""Pass-2 metadata specificity (organizer e-mail of 2026-12-04, docs/office_hours_log.md: "Metadata is not exact matching
and more specific is ok but not broader"). Registry metadata cards carry the most specific value that the dataset's own
documentation and the MMBU paper's vocabulary (arXiv 2606.06696; docs/compliance.md section 3) support, never a broader
one, and the Pass-2 renderer emits those values unchanged. AUDIT pins every change of the 2026-12-04 audit (rule-meta
66014e5) and FOLLOW_UPS every later narrowing: a card narrowed later gets its row there and its reason in
metadata.specificity_provenance (docs/dataset_spec.md)."""
import copy
import json
import random
import re
from collections import Counter

import pytest

from data_engine.registry.ledger import load_entries, terms_hash
from data_engine.registry.validate import REG, TAXONOMY, validate_entry
from data_engine.tasks.build import metadata

HUMAN_FORMS = {"human tissue", "human fluid", "human smear"}      # paper section 3.3 specimen types
MICROSCOPY = {"light microscopy", "fluorescence microscopy", "electron microscopy"}
PREPARED = re.compile(r"smear|tissue section|section of [\w ,-]*tissue|tissue microarray|biops|semen|urine|aspirate|"
                      r"paraffin|resected|excised|surgical specimen|\btissue\b|cytolog|liquid[- ]based", re.I)
# an ex vivo human specimen, whatever the modality (e.g. CT of a cadaveric temporal bone specimen); a whole cadaver
# imaged like a patient ('a human cadaver', deepfluoro_hip_anatomy) is the organism
EX_VIVO = re.compile(r"\bspecimens?\b|\bex vivo\b|excised|resected|explant|cadaveric|post-?mortem|autops", re.I)
OBSTETRIC = re.compile(r"fetal|fetus|prenatal|pregnan|labou?r|gestation|trimester", re.I)
OG, GYN = "obstetrics & gynecology", "gynecology"
APPROVED_FIGURES = {"3", "8", "9", "10"}        # docs/compliance.md section 3: arXiv 2606.06696 Figs. 3, 8, 9 and 10

# card | field (a class override: field@class) | value before | value after (a list as its ', '-joined items)
AUDIT = """
    aml_cytomorphology_lmu | specimen | homo sapiens | human smear
    annocerv_features | medical_domain | obstetrics & gynecology | gynecology
    annocerv_image_type | medical_domain | obstetrics & gynecology | gynecology
    bbbc051 | specimen | homo sapiens | human tissue
    bccd | specimen | homo sapiens | human smear
    bcss | specimen | homo sapiens | human tissue
    bcss | body_part | breast | breast tissue
    bicervi_bethesda | specimen | homo sapiens | human smear
    blood_cell_images_mooney | specimen | homo sapiens | human smear
    bmcells49_cell_type | specimen | homo sapiens | human smear
    bone_marrow_cytomorphology_mll | specimen | homo sapiens | human smear
    bonemarrowwsi_cell_type | specimen | homo sapiens | human smear
    bonemarrowwsi_leukemia_type | specimen | homo sapiens | human smear
    bony_labyrinth_ct | specimen | homo sapiens | human tissue
    bowen_colposcopy | medical_domain | obstetrics & gynecology | gynecology
    bracs_roi_lesion_type | specimen | homo sapiens | human tissue
    bracs_roi_lesion_type | body_part | breast | breast tissue
    bracs_roi_subtype | specimen | homo sapiens | human tissue
    bracs_roi_subtype | body_part | breast | breast tissue
    breakhis | specimen | homo sapiens | human tissue
    breakhis | body_part | breast | breast tissue
    brecahad_nuclei | specimen | homo sapiens | human tissue
    brecahad_nuclei | body_part | breast | breast tissue
    brecahad_tubule | specimen | homo sapiens | human tissue
    brecahad_tubule | body_part | breast | breast tissue
    btcv_cervix_organs | medical_domain | oncology, radiology, obstetrics & gynecology | oncology, radiology, gynecology
    c_nmc_2019 | specimen | homo sapiens | human smear
    camelyon16_tumor | specimen | homo sapiens | human tissue
    camelyon17_tumor | specimen | homo sapiens | human tissue
    chaoyang_colon | specimen | homo sapiens | human tissue
    cric_cervix_cells | specimen | homo sapiens | human smear
    ebhiseg | specimen | homo sapiens | human tissue
    evisan_sperm | specimen | homo sapiens | human fluid
    focus_fetal_heart | body_part | chest | heart
    gchtid | specimen | homo sapiens | human tissue
    glenda_endometriosis | medical_domain | obstetrics & gynecology, surgery | gynecology, surgery
    gynsurg_actions | medical_domain | surgery, obstetrics & gynecology | surgery, gynecology
    gynsurg_anatomy | medical_domain | surgery, obstetrics & gynecology | surgery, gynecology
    gynsurg_instruments | medical_domain | surgery, obstetrics & gynecology | surgery, gynecology
    herlev_pap_smear | specimen | homo sapiens | human smear
    hthb_lung_alveolus | specimen | homo sapiens | human tissue
    hthb_prostate_acinus | specimen | homo sapiens | human tissue
    hthb_spleen_white_pulp | specimen | homo sapiens | human tissue
    hubmap_htk_glomeruli | specimen | homo sapiens | human tissue
    huncrc_patch | specimen | homo sapiens | human tissue
    hushem_head_shape | specimen | homo sapiens | human smear
    kather2016_crc_textures | specimen | homo sapiens | human tissue
    lapgyn4_actions_on_anatomy | medical_domain | surgery, obstetrics & gynecology | surgery, gynecology
    lapgyn4_anatomical_structures | medical_domain | surgery, obstetrics & gynecology | surgery, gynecology
    lapgyn4_instrument_count | medical_domain | surgery, obstetrics & gynecology | surgery, gynecology
    lapgyn4_surgical_actions | medical_domain | surgery, obstetrics & gynecology | surgery, gynecology
    lbc_pap_smear_hussain2019 | specimen | homo sapiens | human smear
    lc25000_colon | specimen | homo sapiens | human tissue
    lc25000_lung | specimen | homo sapiens | human tissue
    lidc_idri_diagnosis | body_part | chest | lung
    lidc_idri_malignancy | body_part | chest | lung
    lidc_idri_nodule | body_part | chest | lung
    lizard | specimen | homo sapiens | human tissue
    luna16_lungs | body_part | chest | lung
    lysto_lymphocyte_count | specimen | homo sapiens | human tissue
    mhist | specimen | homo sapiens | human tissue
    mhsma_acrosome | specimen | homo sapiens | human fluid
    mhsma_head | specimen | homo sapiens | human fluid
    mhsma_tail | specimen | homo sapiens | human fluid
    mhsma_vacuole | specimen | homo sapiens | human fluid
    mmotu_ceus | medical_domain | obstetrics & gynecology, oncology | gynecology, oncology
    mmotu_otu2d | medical_domain | obstetrics & gynecology, oncology | gynecology, oncology
    monusac2020_breast | specimen | homo sapiens | human tissue
    monusac2020_breast | body_part | breast | breast tissue
    monusac2020_kidney | specimen | homo sapiens | human tissue
    monusac2020_lung | specimen | homo sapiens | human tissue
    monusac2020_prostate | specimen | homo sapiens | human tissue
    monuseg_nuclei | specimen | homo sapiens | human tissue
    nasalseg_ct | body_part | head and neck | nasal cavity and paranasal sinuses
    nct_crc_he_100k | specimen | homo sapiens | human tissue
    nlm_malaria_thick_pf | specimen | homo sapiens | human smear
    nlm_malaria_thick_pv | specimen | homo sapiens | human smear
    nlm_malaria_thick_uninfected | specimen | homo sapiens | human smear
    nlm_malaria_thin_cell_images | specimen | homo sapiens | human smear
    nlm_malaria_thin_pf_smears | specimen | homo sapiens | human smear
    npc_mri_gtv | body_part | head and neck | nasopharynx
    nucls | specimen | homo sapiens | human tissue
    nucls | body_part | breast | breast tissue
    nuinsseg_human | specimen | homo sapiens | human tissue
    nuinsseg_organ | specimen | homo sapiens | human tissue
    ocelot_cell_bladder | specimen | homo sapiens | human tissue
    ocelot_cell_endometrium | specimen | homo sapiens | human tissue
    ocelot_cell_endometrium | medical_domain | oncology, pathology, obstetrics & gynecology | oncology, pathology, gynecology
    ocelot_cell_headneck | specimen | homo sapiens | human tissue
    ocelot_cell_kidney | specimen | homo sapiens | human tissue
    ocelot_cell_prostate | specimen | homo sapiens | human tissue
    ocelot_cell_stomach | specimen | homo sapiens | human tissue
    ocelot_tissue_bladder | specimen | homo sapiens | human tissue
    ocelot_tissue_endometrium | specimen | homo sapiens | human tissue
    ocelot_tissue_endometrium | medical_domain | oncology, pathology, obstetrics & gynecology | oncology, pathology, gynecology
    ocelot_tissue_headneck | specimen | homo sapiens | human tissue
    ocelot_tissue_kidney | specimen | homo sapiens | human tissue
    ocelot_tissue_prostate | specimen | homo sapiens | human tissue
    ocelot_tissue_stomach | specimen | homo sapiens | human tissue
    osteosarcoma_tumor_assessment | specimen | homo sapiens | human tissue
    pannuke_adrenal_gland | specimen | homo sapiens | human tissue
    pannuke_bile_duct | specimen | homo sapiens | human tissue
    pannuke_bladder | specimen | homo sapiens | human tissue
    pannuke_breast | specimen | homo sapiens | human tissue
    pannuke_breast | body_part | breast | breast tissue
    pannuke_cervix | specimen | homo sapiens | human tissue
    pannuke_cervix | medical_domain | oncology, pathology, obstetrics & gynecology | oncology, pathology, gynecology
    pannuke_colon | specimen | homo sapiens | human tissue
    pannuke_esophagus | specimen | homo sapiens | human tissue
    pannuke_headneck | specimen | homo sapiens | human tissue
    pannuke_kidney | specimen | homo sapiens | human tissue
    pannuke_liver | specimen | homo sapiens | human tissue
    pannuke_lung | specimen | homo sapiens | human tissue
    pannuke_ovarian | specimen | homo sapiens | human tissue
    pannuke_ovarian | medical_domain | oncology, pathology, obstetrics & gynecology | oncology, pathology, gynecology
    pannuke_pancreatic | specimen | homo sapiens | human tissue
    pannuke_prostate | specimen | homo sapiens | human tissue
    pannuke_skin | specimen | homo sapiens | human tissue
    pannuke_stomach | specimen | homo sapiens | human tissue
    pannuke_testis | specimen | homo sapiens | human tissue
    pannuke_thyroid | specimen | homo sapiens | human tissue
    pannuke_uterus | specimen | homo sapiens | human tissue
    pannuke_uterus | medical_domain | oncology, pathology, obstetrics & gynecology | oncology, pathology, gynecology
    par_prostate_wsi_gleason_score | specimen | homo sapiens | human tissue
    par_prostate_wsi_isup_grade | specimen | homo sapiens | human tissue
    pbc_acevedo2020 | specimen | homo sapiens | human smear
    pcam | specimen | homo sapiens | human tissue
    pfus1_pelvic_floor | medical_domain | obstetrics & gynecology | gynecology
    puma_nuclei | specimen | homo sapiens | human tissue
    puma_specimen_type | specimen | homo sapiens | human tissue
    puma_tissue | specimen | homo sapiens | human tissue
    riva_pap_smear_cells | specimen | homo sapiens | human smear
    segpc2021_plasma_cells | specimen | homo sapiens | human smear
    segsperm_parts | specimen | homo sapiens | human fluid
    sicapv2 | specimen | homo sapiens | human tissue
    smids_sperm_class | specimen | homo sapiens | human smear
    surgicalactions160 | medical_domain | surgery, obstetrics & gynecology | surgery, gynecology
    svia_sperm_impurity | specimen | homo sapiens | human fluid
    tcga_ut | specimen | homo sapiens | human tissue
    tcga_ut | body_part@Breast_invasive_carcinoma | breast | breast tissue
    tiger_lymphocytes | specimen | homo sapiens | human tissue
    tiger_lymphocytes | body_part | breast | breast tissue
    tiger_tissue | specimen | homo sapiens | human tissue
    tiger_tissue | body_part | breast | breast tissue
    tiger_tumor_bulk | specimen | homo sapiens | human tissue
    tiger_tumor_bulk | body_part | breast | breast tissue
    umd_uterine_myoma | medical_domain | obstetrics & gynecology, radiology | gynecology, radiology
    ut_endomri_pelvic_organs | medical_domain | obstetrics & gynecology, radiology | gynecology, radiology
    uti_urine_microscopy | specimen | homo sapiens | human fluid
    visem_tracking | specimen | homo sapiens | human fluid
"""
FOLLOW_UPS = """
    chaos_ct | body_part | abdomen | liver
    nirschl2018_heart_failure | specimen | homo sapiens | human tissue
    ptb_thin_smear_parasites | specimen | homo sapiens | human smear
    tang2019_amyloid_plaques | specimen | homo sapiens | human tissue
    wong2022_amyloid_consensus | specimen | homo sapiens | human tissue
    zn_tb_sputum_bacilli | specimen | homo sapiens | human smear
"""


def _table(text: str) -> list[tuple[str, str, str, str]]:
    return [tuple(x.strip() for x in line.split("|")) for line in text.strip().splitlines()]


@pytest.fixture(scope="module")
def entries():
    return load_entries()


def _specimens(e: dict) -> list:
    m = e["metadata"]
    return [m.get("specimen")] + [o["specimen"] for o in (m.get("per_class_overrides") or {}).values() if "specimen" in o]


def _domains(e: dict) -> list:
    d = e["metadata"].get("medical_domain") or []
    return [d] if isinstance(d, str) else list(d)


def _value(e: dict, field: str):
    f, _, cls = field.partition("@")
    m = e["metadata"]["per_class_overrides"][cls] if cls else e["metadata"]
    v = m.get(f)
    return ", ".join(v) if isinstance(v, list) else v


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


def test_human_material_names_the_preparation(entries):
    """An organism-level human specimen is kept only for in vivo imaging and cultured-cell microscopy; sections, smears,
    liquid-based cytology preparations, fluids and ex vivo specimens (any modality) use the paper's specimen types, and
    each type agrees with the card's documented preparation (question.context)."""
    n = {k: 0 for k in HUMAN_FORMS}
    for eid, e in entries.items():
        m, ctx = e["metadata"], e["question"]["context"]
        if m.get("specimen") == "homo sapiens":
            assert not (m["modality"] in MICROSCOPY and PREPARED.search(ctx)), (eid, ctx)
            assert not EX_VIVO.search(ctx), (eid, ctx)
        if m.get("specimen") in HUMAN_FORMS:
            n[m["specimen"]] += 1
            want = {"human tissue": r"tissue|section|biops|specimen", "human smear": r"smear|cytology",
                    "human fluid": r"semen|urine"}[m["specimen"]]
            assert re.search(want, ctx, re.I), (eid, m["specimen"], ctx)
    assert n["human tissue"] >= 76 and n["human smear"] >= 22 and n["human fluid"] >= 9, n     # the audit's counts


def test_the_preparation_patterns_cover_the_audited_contexts(entries):
    """The audited liquid-based cytology card and the cadaveric CT card are recognised as prepared material."""
    assert PREPARED.search(entries["lbc_pap_smear_hussain2019"]["question"]["context"])
    assert EX_VIVO.search(entries["bony_labyrinth_ct"]["question"]["context"])
    assert not EX_VIVO.search(entries["deepfluoro_hip_anatomy"]["question"]["context"])     # a whole cadaver


def test_every_audited_change_is_in_the_registry(entries):
    """Table-driven regression of the 2026-12-04 audit (150 field changes on 132 cards, exact counts) and of its
    follow-ups: each card holds the new value, and its specificity_provenance states the change."""
    audit, follow = _table(AUDIT), _table(FOLLOW_UPS)
    assert (len(audit), len({r[0] for r in audit})) == (150, 132)
    assert len(set((r[0], r[1]) for r in audit + follow)) == len(audit + follow)          # one row per card field
    assert Counter(r[1].partition("@")[0] for r in audit) == {"specimen": 107, "body_part": 20, "medical_domain": 23}
    assert Counter((r[1].partition("@")[0], r[2], r[3]) for r in audit if r[1] != "medical_domain") == {
        ("specimen", "homo sapiens", "human tissue"): 76, ("specimen", "homo sapiens", "human smear"): 22,
        ("specimen", "homo sapiens", "human fluid"): 9, ("body_part", "breast", "breast tissue"): 13,
        ("body_part", "chest", "lung"): 4, ("body_part", "chest", "heart"): 1,
        ("body_part", "head and neck", "nasopharynx"): 1,
        ("body_part", "head and neck", "nasal cavity and paranasal sinuses"): 1}
    for eid, field, old, new in audit + follow:
        f = field.partition("@")[0]
        assert _value(entries[eid], field) == new != old, (eid, field)
        if f == "medical_domain":                                  # O&G -> gynecology inside the domain list
            assert [GYN if d == OG else d for d in old.split(", ")] == new.split(", ") and OG in old, (eid, old)
            old, new = OG, GYN
        assert f"{f} '{old}' -> '{new}'" in entries[eid]["metadata"]["specificity_provenance"], (eid, field)


def test_specificity_provenance_is_recorded_and_outside_the_licence_hash(entries):
    changed = {eid for eid, e in entries.items() if e["metadata"].get("specificity_provenance")}
    assert changed == {r[0] for r in _table(AUDIT) + _table(FOLLOW_UPS)} and len(changed) == 138
    for eid in sorted(changed):
        e = entries[eid]
        note = e["metadata"]["specificity_provenance"]
        assert "2026-12-04" in note and "arXiv 2606.06696" in note, eid
        before = copy.deepcopy(e)
        before["metadata"].update(specimen="homo sapiens", body_part="breast", medical_domain=[OG])
        assert terms_hash(before) == terms_hash(e)       # metadata never enters the ledger's terms_hash


def test_vocabulary_figures_are_the_approved_ones(entries):
    """docs/compliance.md section 3: the metadata vocabulary comes from Figs. 3, 8, 9 and 10 and section 3.3 of the
    paper; neither the taxonomy nor a specificity reason cites another figure (Fig. 2 is an item-level example)."""
    fig = re.compile(r"\bFigs?\.\s*(\d+)")
    texts = {"taxonomy.yaml": (REG / "taxonomy.yaml").read_text()}
    texts.update({eid: e["metadata"]["specificity_provenance"] for eid, e in entries.items()
                  if e["metadata"].get("specificity_provenance")})
    cited = {(k, n) for k, t in texts.items() for n in fig.findall(t)}
    assert cited and {n for _, n in cited} <= APPROVED_FIGURES, sorted(c for c in cited if c[1] not in APPROVED_FIGURES)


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
    assert _rendered(entries["chaos_ct"])["body_part"] == {"liver"}                     # 2026-12-05 follow-up
    assert _rendered(entries["tcga_ut"], "Breast_invasive_carcinoma")["body_part"] == {"breast tissue"}
    assert _rendered(entries["kvasir_seg"])["specimen"] == {"homo sapiens"}            # in vivo: the organism
    assert _rendered(entries["hc18_fetal_head"])["medical_domain"] == {OG}               # obstetric source
    org = entries["nuinsseg_organ"]
    mouse = next(k for k, o in org["metadata"]["per_class_overrides"].items() if o.get("specimen") == "mus musculus")
    assert _rendered(org, mouse)["specimen"] == {"mus musculus"}                         # class override still wins
    assert _rendered(org)["specimen"] == {"human tissue"}
