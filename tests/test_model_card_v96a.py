"""The model card's numbers for the v9.6a training data (v9 extension 7, 2026-12-22: v9.4 plus nine entries of seven
datasets). Addendum NA-7: new pins next to the v9.4 ones of tests/test_model_card.py, which stay as they are.

The rows are read from the frozen sft/v96a once it exists and from the live sft/v9 before that: the freeze copies
full.meta.jsonl byte for byte. The tests skip where neither file is on the machine."""
from __future__ import annotations

from pathlib import Path

import pytest

from package import model_card as M

SFT = Path("/home/prachh/work/mmbu/sft")
SHARDS = Path("/home/prachh/work/mmbu/v9/shards")
V94 = SFT / "v94" / "full.meta.jsonl"
NEW_ROWS = {"arvaniti_tma_gleason": 1035, "bbbc041_malaria": 2579, "derm12345_main_class": 431,
            "gastrohun_stations": 1898, "kromp_blastocyst_expansion": 862, "kromp_blastocyst_icm": 397,
            "kromp_blastocyst_te": 490, "milk10k_diagnosis": 897, "uaal_clinical_landmarks": 3020}


def _v96a_meta() -> Path:
    frozen = SFT / "v96a" / "full.meta.jsonl"
    return frozen if frozen.is_file() else SFT / "v9" / "full.meta.jsonl"


@pytest.fixture(scope="module")
def data():
    meta = _v96a_meta()
    for p in (meta, V94):
        if not p.is_file():
            pytest.skip(f"{p} is not on this machine")
    if not SHARDS.is_dir():
        pytest.skip(f"{SHARDS} is not on this machine")
    old, new = M.dataset_rows([V94]), M.dataset_rows([meta])
    return old, new, M.disclosure(old, shards=SHARDS), M.disclosure(new, shards=SHARDS)


def test_v96a_is_v94_plus_the_nine_new_entries(data):
    old, new, _, _ = data
    assert sum(old.values()) == 950900 and sum(new.values()) == 962509
    assert {d: n for d, n in new.items() if d not in old} == NEW_ROWS
    assert {d: n for d, n in new.items() if d in old} == dict(old)


def test_v96a_disclosure_counts(data):
    """n_excluded is 28, not 29: UAAL's exclusion list is empty, so nothing was removed there (AMENDMENTS.md A9), and the legend of the data list says so."""
    _, _, a, d = data
    empty = " For `uaal_clinical_landmarks` the list is empty: the comparison found nothing to remove."
    text = M.render_dataset_list(d, "this model")
    assert empty in text and sum(f"{M.EXCLUSION} |" in x for x in text.splitlines()) == 29 and "the list is empty" not in M.render_dataset_list(a, "this model")
    assert d["n_rows"] == 962509 and d["n_datasets"] == 464 and d["n_sources"] == 262
    assert d["mmbu_overlap"] == {"n": 459, "tiers_all": ["B", "C"], "named": ["Bone-Marrow-Cytomorphology", "BBBC048"]}
    assert dict(d["by_tier"]) == {"A": 254, "B": 189, "C": 21}
    assert d["n_holdout"] == 397 and d["n_excluded"] == 28 and d["not_applied"] == []


def test_v96a_adds_no_sharealike_only_copyleft_or_tier_c_entry(data):
    """BBBC041 is CC BY-NC-SA 3.0 (the NC-SA family), so the CC BY-SA line stays at 24 and the GPL line at 3."""
    _, _, a, b = data
    for key in ("sharealike_only", "sharealike_in_part", "copyleft", "sharealike_terms", "tier_c", "no_holdout", "outside"):
        assert a[key] == b[key], key
    assert len(b["sharealike_only"]) == 24
    assert b["copyleft"] == ["papila_diagnosis", "papila_optic_cup", "papila_optic_disc"]


def test_v96a_new_entries_licences_and_splits(data):
    """Every new entry trains on an official training split and keeps a holdout; BBBC041's archive does not mark the
    paper's time-course holdout, which its split line states (user ruling 2026-12-22)."""
    _, _, _, d = data
    rows = {r["dataset_id"]: r for r in d["datasets"] if r["dataset_id"] in NEW_ROWS}
    assert set(rows) == set(NEW_ROWS)
    assert {k: (r["licence"], r["tier"]) for k, r in rows.items()} == {
        "arvaniti_tma_gleason": ("CC0 1.0", "A"), "bbbc041_malaria": ("CC BY-NC-SA 3.0", "B"),
        "derm12345_main_class": ("CC BY 4.0", "A"), "gastrohun_stations": ("CC BY 4.0", "A"),
        "kromp_blastocyst_expansion": ("CC BY 4.0", "A"), "kromp_blastocyst_icm": ("CC BY 4.0", "A"),
        "kromp_blastocyst_te": ("CC BY 4.0", "A"), "milk10k_diagnosis": ("CC BY-NC 4.0", "B"),
        "uaal_clinical_landmarks": ("CC BY 4.0", "A")}
    assert all(r["source_split"] == "official" and r["holdout"] and r["split"].startswith("official training split")
               for r in rows.values())
    assert {k for k, r in rows.items() if r["inseparable"]} == {"bbbc041_malaria"}
    assert {k for k, r in rows.items() if r["excluded"]} == {
        "derm12345_main_class", "kromp_blastocyst_expansion", "kromp_blastocyst_icm", "kromp_blastocyst_te",
        "milk10k_diagnosis"}                                       # UAAL's list was applied but is empty
    assert rows["uaal_clinical_landmarks"]["split"].endswith(M.EXCLUSION)
    assert rows["arvaniti_tma_gleason"]["split"] == (
        "official training split; holdout by tissue spot, row pair or grid column, depending on the microarray (the release "
        "names no patients)")


def test_v96a_texts_carry_the_approved_corrections(data):
    """The sentences that the user approved on 2026-12-22 (AMENDMENTS.md A9), for v9.4 and v9.6a alike."""
    for d in data[2:]:
        card = M.render_card(base="b", track=2, team_name="T", params={"total": 1, "by_component": {}}, tied=True, trim=None,
                             disc=d, teacher=None, generators=[], base_license="")
        text = M.render_dataset_list(d, "t")
        for t in (card, text):
            assert ("Some official training sets also contain images that other datasets use for evaluation, and we trained on "
                    "some of those: official validation or test images of ISIC 2017 in the ISIC 2018 (Tasks 1 and 2) and ISIC "
                    "2019 training sets (we removed most of the ISIC 2016 test images from these two sets, but not all, and some "
                    "were trained on), possibly up to three ISIC 2017 validation images in the ISIC 2016 training set, and "
                    "Cholec80 training videos that are validation videos of other datasets derived from Cholec80.") in t
            assert "units on a list of known or probable overlaps with official validation or test material" in t
            for old in ("splits were never trained on", "units that overlap", "written permissions for the tier C"):
                assert old not in t, old
        assert "(the lists do not cover every overlap; see Splits)" in card
        assert "the written permissions that we hold for tier C datasets were given for a release" in card
        assert "The lists do not cover every overlap (see the first paragraph)." in text


def test_reader_texts_change_only_what_a_reader_of_x3_and_u_must_not_misread(data):
    """The text check of 2026-12-23: DERM12345's name and BBBC041's name and split for readers, where the labels come from, and what was
    done to the images. The records keep their texts, and so do the texts of every other model."""
    from data_engine.harness_view import ViewConfig
    _, _, old, new = data
    for d in (old, new):
        r = M.reader_texts(d)
        text, before = M.render_dataset_list(r, "t"), M.render_dataset_list(d, "t")
        card = M.render_card(base="b", track=3, team_name="T", params={"total": 1, "by_component": {}}, tied=True, trim=None,
                             disc=dict(r, rows_per_task={"metadata": 1}), teacher=None, generators=[], base_license="")
        assert M.reader_texts(r) == r                                                      # a second time changes nothing
        assert ("; rationales are fixed template sentences. Some datasets' own labels were made or pre-made by segmentation models or "
                "text mining, as their papers describe.\n- Images: before training, images were resized to at most 512 pixels on the longest "
                "side, re-encoded (most of them as JPEG) and in some cases cropped or cut into tiles.\n") in card
        changed = [x for x in text.splitlines() if x not in before.splitlines()]
        if d is old:
            assert changed == [f"- Images: {M.IMAGES_TEXT}."]
            continue
        assert "plan's fallback" in before and "plan's fallback" not in text and "- Images:" not in before and len(changed) == 3
        assert "super class, 5 classes (most images belong to main classes that are nevus subtypes) - official patient-level training split" in text
        assert "main classes are" not in text                      # 6 of the 15 main classes are nevus subtypes: a majority of the images only
        record = " ".join((Path(M.__file__).parents[1] / "data_engine/registry/datasets/derm12345_main_class.yaml").read_text().split())
        assert "They are: 6 of the 15 main classes" in record and "are nevus subtypes and hold 9,952 of the 12,345 images" in record
        assert ("cell classes and parasite stages with boxes (the archive's own training list only) (`bbbc041_malaria`)") in text
        assert ("official training split (images of the paper's time-course holdout may be among the training images, because the archive "
                "does not mark that holdout; the archive's own training list was taken as the paper's training part; it includes the "
                "paper's validation images; the paper's 50/50 train/validation division is unpublished); holdout by") in text
    row = next(r for r in new["datasets"] if r["dataset_id"] == "bbbc041_malaria")
    with pytest.raises(SystemExit, match="bbbc041_malaria: its split holds neither"):
        M.reader_row(dict(row, split="official training split"))
    v = ViewConfig()
    assert (v.max_side, v.native_prob) == (512, 0.0) and v.jpeg_prob > 0.5
    assert M.label_makers_sentence({"datasets": [{"generator": ""}]}) == ""
