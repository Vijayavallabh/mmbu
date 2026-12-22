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
    _, _, _, d = data
    assert d["n_rows"] == 962509 and d["n_datasets"] == 464 and d["n_sources"] == 262
    assert d["mmbu_overlap"] == {"n": 459, "tiers_all": ["B", "C"], "named": ["Bone-Marrow-Cytomorphology", "BBBC048"]}
    assert dict(d["by_tier"]) == {"A": 254, "B": 189, "C": 21}
    assert d["n_holdout"] == 397 and d["n_excluded"] == 29 and d["not_applied"] == []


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
        "milk10k_diagnosis", "uaal_clinical_landmarks"}
