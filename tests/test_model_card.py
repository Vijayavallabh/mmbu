"""Model card, training-data list and licence files of a submission folder (package/model_card.py and the builder).

Decided licence: CC BY-NC-SA 4.0 for both tracks (MMBU_PLAN.md 12.4b item 8). The card holds only the base model, the
parameter counts, the licence and the data disclosure (docs/compliance.md section 10), with no private references.
Every dataset's split phrase comes from its registry entry (official split, holdout_frac with core's default, group
key, training_exclude), never from a blanket sentence; tier C datasets approved as exceptions are listed with their
permission basis from the ledger. The tests marked "real" read the registry, the ledger and the v9pre / v9 training
metadata of this machine and skip where those files are absent.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import pytest
import yaml

from package import model_card as M
from package import submission as S
from package.validate_submission import front_matter, validate
from tests.test_submission import _export

INV_COLS = ["dataset_id", "name", "version", "source_url", "licence", "licence_tier", "split_used_for_training",
            "attribution"]
LED_COLS = ["dataset_id", "name", "license_terms", "license_url", "tier", "status", "attribution_text", "permission"]
DATASETS = [  # id, licence text, licence URL, tier
    ("ds_by", "CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/", "A"),
    ("ds_cc0", "CC0 1.0", "https://creativecommons.org/publicdomain/zero/1.0/", "A"),
    ("ds_ncsa", "CC BY-NC-SA 4.0 plus terms", "https://creativecommons.org/licenses/by-nc-sa/4.0/", "B"),
    ("ds_sa", "CC BY-SA 4.0", "https://creativecommons.org/licenses/by-sa/4.0/", "A"),
    ("ds_custom", "Research use with citation", "https://example.org/terms", "B"),
    ("ds_unused", "CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/", "A"),
]
PERMISSION = ("Written permission from Ada Lovelace (Example Lab), received by the user on 2026-11-28 in reply to our "
              "request (docs/permission_emails_2026-11-26.md draft 9): training a research model, trained weights "
              "released under a non-commercial licence (CC BY-NC-SA 4.0). Recorded on the user's report.")
REAL_V9PRE = Path("/home/prachh/work/mmbu/sft/v9pre/full.meta.jsonl")
REAL_V9 = Path("/home/prachh/work/mmbu/sft/v9/full.meta.jsonl")
COMPACT = Path("/home/prachh/work/mmbu/compact")
VERIFIER_SIX = ("ct_kidney_islam2022", "empiar_10994_condition", "empiar_10994_organelle", "empiar_10994_specimen",
                "empiar_11831", "nuinsseg_organ")      # holdout_frac 0, trained without a holdout (verifier, 8bbba09)
V9_TIER_C = {"btcv_cervix_organs", "cellcognition_golgi", "cellcognition_h2b", "cellcognition_pcna",
             "cellcognition_tubulin", "hanseg_ct", "herlev_pap_smear", "kvasir_capsule", "lc25000_colon", "lc25000_lung",
             "mnms_pathology", "mnms_structures"}


def _entry(i: str, official=None, frac=None, group="patient_id", exclude=None, parts=None, args=None) -> dict:
    a = dict(args or {})
    if frac is not None:
        a["holdout_frac"] = frac
    if parts is not None:
        a["parts"] = parts
    e = {"id": i, "split": {"official": official if official is not None else {"train": "train/", "test": "test/"},
                            "use": ["train"], "group_key": group}, "adapter_args": a}
    if exclude:
        e["training_exclude"] = exclude
    return e


REGISTRY = {"ds_by": _entry("ds_by"), "ds_cc0": _entry("ds_cc0", official="none", frac=0),
            "ds_ncsa": _entry("ds_ncsa", group="video_id"), "ds_sa": _entry("ds_sa", frac=0.12, group="case_id"),
            "ds_custom": _entry("ds_custom", official={"train": "No official split: one folder"}, group="image"),
            "ds_unused": _entry("ds_unused"),
            "ds_c": _entry("ds_c", official="none", frac=0)}


def _tables(d: Path, rows=DATASETS, status="approved", permission: dict | None = None) -> tuple[Path, Path]:
    d.mkdir(parents=True, exist_ok=True)
    inv, led = d / "inventory.csv", d / "ledger.csv"
    with open(inv, "w", newline="") as f:
        w = csv.DictWriter(f, INV_COLS)
        w.writeheader()
        for i, lic, url, tier in rows:
            w.writerow({"dataset_id": i, "name": f"Dataset {i}", "version": "1", "source_url": f"https://example.org/{i}",
                        "licence": lic, "licence_tier": tier,
                        "split_used_for_training": "official train split(s) only, minus our group-hash holdout",
                        "attribution": f"Authors of {i} | 2024"})
    with open(led, "w", newline="") as f:
        w = csv.DictWriter(f, LED_COLS)
        w.writeheader()
        for i, lic, url, tier in rows:
            w.writerow({"dataset_id": i, "name": f"Dataset {i}", "license_terms": lic, "license_url": url, "tier": tier,
                        "status": status, "attribution_text": f"Authors of {i} | 2024, full citation",
                        "permission": (permission or {}).get(i, "")})
    return inv, led


def _meta(path: Path, counts: dict) -> Path:
    with open(path, "w") as f:
        for d, n in counts.items():
            for k in range(n):
                f.write(json.dumps({"sample_id": f"{d}{k}", "dataset_id": d, "task": "x"}) + "\n")
    return path


@pytest.fixture
def card_inputs(tmp_path):
    inv, led = _tables(tmp_path / "t")
    meta = _meta(tmp_path / "full.meta.jsonl", {"ds_by": 3, "ds_cc0": 1, "ds_ncsa": 2, "ds_sa": 1, "ds_custom": 1})
    return {"meta": [meta], "inventory": inv, "ledger": led, "registry": REGISTRY,
            "teacher": "a Qwen3.5-9B fine-tuned on the same data", "generators": ["question paraphrases by model X"]}


@pytest.fixture(scope="module")
def real_rows():
    cache = {}

    def get(path: Path):
        if not path.is_file():
            pytest.skip(f"{path} is not on this machine")
        if path not in cache:
            cache[path] = M.dataset_rows([path])
        return cache[path]
    return get


def test_legal_code_is_the_pinned_cc_by_nc_sa_text():
    data = M.legal_code()
    assert hashlib.sha256(data).hexdigest() == M.LEGAL_CODE_SHA256
    text = data.decode()
    assert text.startswith("Attribution-NonCommercial-ShareAlike 4.0 International")
    assert "Section 3 -- License Conditions." in text and "NonCommercial" in text


@pytest.mark.parametrize("url,family", [
    ("https://creativecommons.org/licenses/by/4.0/", "CC BY 4.0"),
    ("http://creativecommons.org/licenses/by-nc/3.0/", "CC BY-NC 3.0"),
    ("https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode", "CC BY-NC-SA 4.0"),
    ("https://creativecommons.org/licenses/by-sa/4.0/", "CC BY-SA 4.0"),
    ("https://creativecommons.org/publicdomain/zero/1.0/", "CC0 1.0"),
    ("https://www.apache.org/licenses/LICENSE-2.0", "Apache-2.0"),
    ("https://example.org/terms", "dataset-specific terms"),
])
def test_licence_family(url, family):
    assert M.licence_family(url) == family


# ---------------------------------------------------------------------------------- split phrase from the registry
@pytest.mark.parametrize("entry,phrase", [
    (_entry("a"), "official training split; holdout by patient"),
    (_entry("b", frac=0), "official training split; no holdout"),
    (_entry("c", frac=0.0, official="none"), "no official split; no holdout"),
    (_entry("d", official="none - the record holds one archive", group="video_id"), "no official split; holdout by video"),
    (_entry("e", official={"train": "none: the release has no split"}, group="case_id"), "no official split; holdout by case"),
    (_entry("f", official={"zenodo": "none: no split files", "test": "challenge test set, released separately"}),
     "no official split; holdout by patient"),
    (_entry("g", official={"cv_5fold": "5-fold-cv.csv", "cv_10fold": "10-fold-cv.csv"}),
     "no official split (cross-validation folds only, not used); holdout by patient"),
    (_entry("h", official={"fold_0": "split csv index 0", "fold_1": "split csv index 1"}, group="image",
            args={"split_csv": "x.csv", "split_map": {"0": "train", "1": "val"}}),
     "official cross-validation folds, training folds chosen by us; holdout by image"),
    (_entry("i", official={"cv_folds": "cvind.mat", "train": "folds 1-3 (our fixed choice)", "test": "fold 5"}),
     "official cross-validation folds, training folds chosen by us; holdout by patient"),
    (_entry("j", official={"cholec80": "first forty videos are the finetuning subset", "test": "41-80"}),
     "official training split; holdout by patient"),
    (_entry("k", parts=[{"holdout_frac": 0}, {"holdout_frac": 0}]), "official training split; no holdout"),
    (_entry("l", frac=0, parts=[{"holdout_frac": 0}, {"name": "second part, default holdout"}]),
     "official training split; no holdout"),
    (_entry("m", parts=[{"holdout_frac": 0}, {"name": "second part keeps the default"}]),
     "official training split; holdout by patient"),
    (_entry("n", group="image (smear group where known)"), "official training split; holdout by image (smear group "
                                                           "where known)"),
    (_entry("p", parts=[{"holdout_frac": 1.0}, {"holdout_frac": 0}]), "official training split; holdout by patient"),
    (_entry("o", exclude={"ids_file": "x.json", "reason": "probable official test images of another dataset"}),
     "official training split; holdout by patient; evaluation-overlap exclusion list applied"),
])
def test_split_phrase_follows_the_registry_entry(entry, phrase):
    assert M.split_phrase(entry) == phrase


def test_split_phrase_refuses_entries_it_cannot_state():
    with pytest.raises(ValueError, match="holds every unit out"):
        M.split_phrase(_entry("x", frac=1.0))
    with pytest.raises(ValueError, match="holds every unit out"):
        M.split_phrase(_entry("x", parts=[{"holdout_frac": 1}, {"holdout_frac": 1.0}]))
    with pytest.raises(ValueError, match="test-overlap reason"):
        M.split_phrase(_entry("y", exclude={"ids_file": "x.json", "reason": "noisy labels"}))


def test_holdout_default_is_cores():
    from data_engine.adapters.core import DEFAULT_HOLDOUT_FRAC
    assert M.holdout_fracs(_entry("a")) == [DEFAULT_HOLDOUT_FRAC]
    assert M.holdout_fracs(_entry("b", frac=0.12, parts=[{}, {"holdout_frac": 0}])) == [0.12, 0.0]


@pytest.mark.parametrize("meta", [REAL_V9PRE, REAL_V9], ids=["v9pre", "v9"])
def test_real_split_phrase_matches_holdout_frac_for_every_trained_dataset(meta, real_rows):
    """Every dataset in the training metadata: the phrase says 'no holdout' exactly when the registry's holdout_frac
    (core's default when unset; per part) is 0, and names the exclusion list exactly when training_exclude is set."""
    from data_engine.adapters.core import DEFAULT_HOLDOUT_FRAC
    rows = real_rows(meta)
    reg = M.load_registry(rows)
    assert set(reg) == set(rows)
    for d in sorted(rows):
        e = reg[d]
        args = e.get("adapter_args") or {}
        base = args.get("holdout_frac", DEFAULT_HOLDOUT_FRAC)
        fracs = [p.get("holdout_frac", base) for p in args.get("parts") or [] if isinstance(p, dict)] or [base]
        phrase = M.split_phrase(e)
        if all(float(f) == 0 for f in fracs):
            assert "; no holdout" in phrase and "holdout by" not in phrase, (d, fracs, phrase)
        else:
            assert "; holdout by " in phrase and "no holdout" not in phrase, (d, fracs, phrase)
        assert ("exclusion list" in phrase) == bool(e.get("training_exclude")), (d, phrase)
    for d in VERIFIER_SIX:
        if d in rows:
            assert M.split_phrase(reg[d]) == "no official split; no holdout", d


def test_real_datasets_without_holdout_hold_nothing_out_in_their_compact_caches(real_rows):
    """The data behind 'no holdout': the compact cache of every such dataset in the v9 training metadata holds no
    holdout record (caches absent on this machine are skipped)."""
    rows = real_rows(REAL_V9)
    reg = M.load_registry(rows)
    checked = 0
    for d in sorted(rows):
        if "no holdout" not in M.split_phrase(reg[d]) or not (COMPACT / d / "manifest.json").is_file():
            continue
        splits = json.loads((COMPACT / d / "manifest.json").read_text()).get("splits") or {}
        assert not splits.get("holdout"), (d, splits)
        checked += 1
    if not checked:
        pytest.skip("no compact cache of a no-holdout dataset on this machine")


@pytest.mark.parametrize("dataset,kind", [
    ("acdc_diagnosis", "official"), ("tiger_tissue", "official"), ("tcga_ut", "official"), ("cholec80_phase", "official"),
    ("cholect50_verb", "official"), ("bmcells49_cell_type", "official"), ("sicapv2", "official"),
    ("ct_kidney_islam2022", "none"), ("surgicalactions160", "none"), ("cadica_stenosis_grade", "none"),
    ("fumpe", "none"), ("olives_irf", "none"), ("kvasir_capsule", "none"), ("deepfluoro_hip_anatomy", "none"),
    ("riva_pap_smear_cells", "none"), ("rus_chn_joint", "none"),
    ("hyperkvasir", "cv_ours"), ("figshare_brain_tumor_cheng", "cv_ours"), ("bus_bra_birads", "cv_unused"),
])
def test_real_registry_source_split(dataset, kind):
    """Pinned readings of the registry's free-text split.official, including the shapes a blanket rule got wrong (a
    'train' entry that says none, CV folds only, our own fold choice)."""
    reg = M.load_registry([dataset])
    if dataset not in reg:
        pytest.skip(f"{dataset} not in this registry")
    assert M.source_split(reg[dataset]) == kind


# ------------------------------------------------------------------------------------------------ the disclosure
def test_disclosure_lists_only_trained_datasets_with_tiers(card_inputs):
    rows = M.dataset_rows(card_inputs["meta"])
    d = M.disclosure(rows, card_inputs["inventory"], card_inputs["ledger"], REGISTRY)
    assert [r["dataset_id"] for r in d["datasets"]] == ["ds_by", "ds_cc0", "ds_custom", "ds_ncsa", "ds_sa"]
    assert d["n_datasets"] == 5 and d["n_rows"] == 8 and d["by_tier"] == {"A": 3, "B": 2}
    assert d["by_family"]["CC BY 4.0"] == 1 and d["by_family"]["dataset-specific terms"] == 1
    assert d["sharealike_only"] == ["ds_sa"]
    by_id = {r["dataset_id"]: r for r in d["datasets"]}
    assert by_id["ds_by"]["split"] == "official training split; holdout by patient"
    assert by_id["ds_cc0"]["split"] == "no official split; no holdout"
    assert by_id["ds_custom"]["split"] == "no official split; holdout by image"
    assert d["by_split"] == {"official": 3, "none": 2} and d["n_holdout"] == 4 and d["no_holdout"] == ["ds_cc0"]
    assert d["tier_c"] == [] and not d["tier_c_noncommercial"]


def test_disclosure_refuses_unknown_unapproved_or_private(tmp_path, card_inputs):
    with pytest.raises(SystemExit, match="missing"):
        M.disclosure({"nope": 1}, card_inputs["inventory"], card_inputs["ledger"], REGISTRY)
    with pytest.raises(SystemExit, match="registry"):
        M.disclosure({"ds_by": 1}, card_inputs["inventory"], card_inputs["ledger"], {})
    inv, led = _tables(tmp_path / "pending", status="pending")
    with pytest.raises(SystemExit, match="approved"):
        M.disclosure({"ds_by": 1}, inv, led, REGISTRY)
    rows = [("ds_x", "CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/", "A")]
    inv, led = _tables(tmp_path / "private", rows)
    inv.write_text(inv.read_text().replace("https://example.org/ds_x", "/home/someone/raw/ds_x"))
    with pytest.raises(ValueError, match="private"):
        M.disclosure({"ds_x": 1}, inv, led, {"ds_x": _entry("ds_x")})


C_ROW = [("ds_c", "No licence stated (unclear)", "https://example.org/c", "C")]


def test_tier_c_with_permission_is_listed_with_its_basis(tmp_path):
    inv, led = _tables(tmp_path / "c", DATASETS[:1] + C_ROW, permission={"ds_c": PERMISSION})
    d = M.disclosure({"ds_by": 2, "ds_c": 1}, inv, led, REGISTRY)
    c = {r["dataset_id"]: r for r in d["datasets"]}["ds_c"]
    assert c["permission"] == "written permission from Ada Lovelace (Example Lab), 2026-11-28"
    assert d["by_tier"] == {"A": 1, "C": 1} and d["tier_c"] == ["ds_c"] and d["tier_c_noncommercial"]
    text = M.render_dataset_list(d, "t")
    assert "## Used with permission (tier C)" in text
    assert "- `ds_c`: written permission from Ada Lovelace (Example Lab), 2026-11-28." in text
    assert "C = no licence stated" in text and "docs/" not in text and "the user" not in text


def test_tier_c_is_refused_without_approval_or_a_readable_permission(tmp_path):
    inv, led = _tables(tmp_path / "blocked", C_ROW, status="blocked", permission={"ds_c": PERMISSION})
    with pytest.raises(SystemExit, match="approved"):
        M.disclosure({"ds_c": 1}, inv, led, REGISTRY)
    inv, led = _tables(tmp_path / "vague", C_ROW, permission={"ds_c": "They said it is fine."})
    with pytest.raises(SystemExit, match="permission"):
        M.disclosure({"ds_c": 1}, inv, led, REGISTRY)
    inv, led = _tables(tmp_path / "none", C_ROW)
    with pytest.raises(SystemExit, match="permission"):
        M.disclosure({"ds_c": 1}, inv, led, REGISTRY)


def test_permission_basis_forms():
    confirmed = ("User-approved exception to the tier-C 'unclear terms' rule (docs/compliance.md section 5, user ruling "
                 "2026-11-28), with the organizers' confirmation as docs/compliance.md section 5 records it (amended "
                 "2026-11-29): the organizers were asked (docs/permission_emails_2026-11-28.md, draft 1, sent by the "
                 "user on 2026-11-28: weights released under CC BY-NC-SA 4.0 for non-commercial use).")
    assert M.permission_basis("b", {"permission": confirmed}) == (
        "an exception to our rule for unclear licence terms, with the organizers' confirmation, 2026-11-28")
    approval = ("Written clause-1 approval for non-academic research use from the M&Ms organizers, received by the user "
                "together with the download link on 2026-11-28 (user message: the link came with approval), in reply")
    assert M.permission_basis("m", {"permission": approval}) == (
        "written clause-1 approval for non-academic research use from the M&Ms organizers, 2026-11-28")


def _ledger_tiers() -> dict:
    return {r["dataset_id"]: r["tier"] for r in csv.DictReader(open(M.DEFAULT_LEDGER, newline=""))}


def test_real_v9_lists_the_tier_c_exceptions_with_their_permission(real_rows):
    """sft/v9 holds 12 tier C datasets (2026-12-01): each is listed with its permission basis from the ledger. The pinned
    basis texts apply while the ledger keeps those rows in tier C."""
    rows = real_rows(REAL_V9)
    disc = M.disclosure(rows)
    tiers = _ledger_tiers()
    c = {r["dataset_id"]: r for r in disc["datasets"] if r["tier"] == "C"}
    assert set(c) == {d for d in rows if tiers[d] == "C"} and c and disc["tier_c_noncommercial"]
    pinned = {"cellcognition_golgi": "written permission from Daniel Gerlich (IMBA Vienna, CellCognition project), "
                                     "2026-11-28",
              "btcv_cervix_organs": "an exception to our rule for unclear licence terms, with the organizers' "
                                    "confirmation, 2026-11-28",
              "mnms_structures": "written clause-1 approval for non-academic research use from the M&Ms organizers, "
                                 "2026-11-28"}
    for d, basis in pinned.items():
        if d in c:
            assert c[d]["permission"] == basis, d
    assert {d for d in V9_TIER_C if tiers.get(d) == "C"} <= set(c)            # the 12 of 2026-12-01, while tier C
    for r in c.values():
        assert r["permission"] and "docs/" not in r["permission"] and "user" not in r["permission"].lower()
    text = M.render_dataset_list(disc, "t")
    assert all(f"- `{d}`: {c[d]['permission']}." in text for d in c)
    card = M.render_card(base="Qwen/Qwen3.5-0.8B", track=3, team_name="T", params={"total": 1, "by_component": {}},
                         tied=True, trim=None, disc=disc, teacher=None, generators=[], base_license="")
    n = len(c)
    assert f"tier C (" in card and f": {n} datasets" in card and f"The {n} tier C datasets are used with the permission" \
        in card
    assert "permissions for the tier C datasets were given for a release under a non-commercial licence" in card


def test_real_v9pre_disclosure_has_no_blanket_sentence(real_rows):
    rows = real_rows(REAL_V9PRE)
    disc = M.disclosure(rows)
    tiers = _ledger_tiers()
    assert disc["n_datasets"] == 318 and disc["by_tier"] == dict(sorted(Counter(tiers[d] for d in rows).items()))
    assert set(VERIFIER_SIX) <= set(disc["no_holdout"])
    card = M.render_card(base="b", track=3, team_name="T", params={"total": 1, "by_component": {}}, tied=True, trim=None,
                         disc=disc, teacher=None, generators=[], base_license="")
    assert "minus a held-out group split" not in card and "a held-out group split excluded" not in card
    assert f"; {len(disc['no_holdout'])} datasets have no holdout." in card and len(disc["no_holdout"]) > 1


# ------------------------------------------------------------------------------------------- folder and the card
def _build(tmp_path, card_inputs, **kw):
    exp = _export(tmp_path / "e")
    (exp / "LICENSE").write_text("Apache License\nVersion 2.0\n\n   Copyright 2026 Alibaba Cloud\n")
    out = tmp_path / "s"
    rep = S.build(exp, out, base="Qwen/Qwen3.5-0.8B", card=card_inputs, **kw)
    return exp, out, rep


def test_build_ships_licence_files_and_the_model_card(tmp_path, card_inputs):
    exp, out, rep = _build(tmp_path, card_inputs)
    assert rep["ok"], rep["errors"]
    assert (out / "LICENSE").read_bytes() == M.legal_code()
    assert (out / "LICENSE.base-model").read_bytes() == (exp / "LICENSE").read_bytes()
    card = (out / "README.md").read_text()
    meta = front_matter(card)
    assert meta["license"] == "cc-by-nc-sa-4.0" and meta["base_model"] == ["Qwen/Qwen3.5-0.8B"]
    assert meta["pipeline_tag"] == "image-text-to-text" and meta["language"] == ["en"]
    total = rep["params"]["total"]
    assert f"{total:,} total, {total:,} active" in card
    assert "**Non-commercial use only.**" in card and "[`LICENSE`](LICENSE)" in card
    assert "Copyright 2026 Alibaba Cloud" in card and "Apache License, Version 2.0" in card
    assert "[`LICENSE.base-model`](LICENSE.base-model)" in card
    assert "team TODO_TEAM_NAME" in card                     # the user fills the team name in
    assert "tier A (" in card and ": 3 datasets" in card and "tier B (" in card and ": 2 datasets" in card
    assert "[`TRAINING_DATA.md`](TRAINING_DATA.md)" in card and "8 examples" in card and "5 public" in card
    assert ("- Splits: for 3 datasets the source defines an official training split, and only that split (or part of "
            "it) was trained on; for 2 datasets the source defines no official split.") in card
    assert "- Holdout: for 4 datasets," in card and "; 1 dataset has no holdout." in card
    assert "(the rule may select no unit of a dataset, for example of a small one)" in card   # e.g. chaos_ct, 20 patients
    assert "minus a held-out group split" not in card
    assert "Distillation teacher: a Qwen3.5-9B fine-tuned on the same data." in card
    assert "Synthetic text: question paraphrases by model X." in card
    assert "ShareAlike" in card and "`ds_sa`" in card
    for forbidden in ("/home/", "file://", "score", "accuracy"):
        assert forbidden not in card.lower()
    data = (out / "TRAINING_DATA.md").read_text()
    assert ("| Dataset ds_ncsa (`ds_ncsa`) | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) | B "
            "| official training split; holdout by video | https://example.org/ds_ncsa |") in data
    assert "| no official split; no holdout |" in data
    assert "'holdout by <unit>' states the rule, not that units were held out" in data
    assert "| [dataset-specific terms](https://example.org/terms) |" in data
    assert "ds_unused" not in data and "- `ds_by`: Authors of ds_by \\| 2024, full citation" in data
    assert "Used with permission" not in data and "C = " not in data          # tier C appears only when present
    assert any("README.md" in w and w.startswith("PLACEHOLDER") for w in rep["warnings"])
    assert not validate(out, final=True)["ok"]


def test_card_without_training_meta_keeps_a_placeholder_and_no_sharealike(tmp_path):
    exp = _export(tmp_path / "e")
    rep = S.build(exp, tmp_path / "s", base="b", team_name="T042")
    card = (tmp_path / "s" / "README.md").read_text()
    assert "TODO: training data disclosure" in card and "ShareAlike:" not in card and "T042" in card
    assert any("README.md" in w for w in rep["warnings"]) and rep["ok"]


def test_vocabulary_sentence_names_rows_and_token_ids_as_what_they_are(tmp_path, card_inputs):
    exp = _export(tmp_path / "e")
    (exp / "trim_report.json").write_text(json.dumps({"source_rows": 248320, "source_tokens": 248077, "kept": 127961}))
    S.build(exp, tmp_path / "s", base="b", card=card_inputs)
    card = (tmp_path / "s" / "README.md").read_text()
    ids = S.tokenizer_id_count(tmp_path / "s")
    assert (f"the vocabulary was reduced from 248,077 to {ids:,} token ids and the embedding matrix from 248,320 to "
            "127,961 embedding rows") in card
    assert "248,320 to 127,961 tokens" not in card and "tied embedding counted once" in card
    trim = {"source_rows": 248320, "kept": 127961}                       # an older trim report: rows only
    assert M.vocabulary_change(trim).startswith("the embedding matrix was reduced from 248,320 to 127,961 embedding rows")


def test_private_references():
    for text in ("see /home/someone/x", "`/mnt/data/run`", "(/work/mmbu/sft)", "cache in ~/.cache", "file:///tmp/a",
                 "token hf_" + "a" * 30, "https://huggingface.co/datasets/jvv7/mmbu-user/tree/main",
                 "placed from jvv7/mmbu-user @ cf404990", "hf.co/jvv7/another-repo", "https://huggingface.co/JVV7/x"):
        assert M.private_references(text), text
    for text in ("https://huggingface.co/Qwen/Qwen3.5-0.8B", "https://zenodo.org/records/1/files/data/x.zip",
                 "physionet.org/content/a/1.0/data/", "and/or 1/2", "doi:10.1117/12.2512426", "w/o",
                 "https://huggingface.co/datasets/someone/public-set", "https://example.org/home/page",
                 "jvv7/mmbu-users-other"):
        assert not M.private_references(text), text


def test_validator_checks_card_licence_and_base_licence(tmp_path, card_inputs):
    _, out, rep = _build(tmp_path, card_inputs)
    assert rep["ok"]
    (out / "LICENSE").write_text("MIT")
    assert any("LICENSE is not the CC BY-NC-SA 4.0 legal code" in e for e in validate(out)["errors"])
    (out / "LICENSE").write_bytes(M.legal_code())
    (out / "LICENSE.base-model").unlink()
    assert any("LICENSE.base-model" in e for e in validate(out)["errors"])
    (out / "LICENSE.base-model").write_text("Apache License")
    card = (out / "README.md").read_text()
    (out / "README.md").write_text(card.replace("license: cc-by-nc-sa-4.0", "license: apache-2.0"))
    r = validate(out)
    assert r["ok"] and any("not the decided cc-by-nc-sa-4.0" in w for w in r["warnings"])
    (out / "README.md").write_text(card + "\nSee /home/someone/notes.\n")
    assert any("private reference" in e for e in validate(out)["errors"])
    (out / "README.md").write_text("# no front matter\n")
    assert any("front matter misses" in e for e in validate(out)["errors"])
    (out / "README.md").unlink()
    assert any("missing README.md" in e for e in validate(out)["errors"])


def test_validator_catches_private_hf_repos_and_local_paths_in_every_text_file(tmp_path, card_inputs):
    _, out, rep = _build(tmp_path, card_inputs)
    assert rep["ok"], rep["errors"]
    originals = {n: (out / n).read_text() for n in ("README.md", "TRAINING_DATA.md", "MMBU_EVAL.md", "config.json")}
    cases = [("README.md", originals["README.md"] + "\nData mirror: https://huggingface.co/datasets/jvv7/mmbu-user\n"),
             ("TRAINING_DATA.md", originals["TRAINING_DATA.md"] + "\nPlaced from jvv7/mmbu-user.\n"),
             ("MMBU_EVAL.md", originals["MMBU_EVAL.md"] + "\n- Measured in /home/prachh/work/mmbu/release.\n"),
             ("config.json", json.dumps(dict(json.loads(originals["config.json"]), _name_or_path="/mnt/x/ckpt")))]
    for name, text in cases:
        (out / name).write_text(text)
        errs = [e for e in validate(out)["errors"] if "private reference" in e]
        assert errs and errs[0].startswith(f"{name}: "), (name, errs)
        (out / name).write_text(originals[name])
    (out / "tokenizer.json").write_text((out / "tokenizer.json").read_text().replace('"a"', '"/home/"'))
    assert not [e for e in validate(out)["errors"] if "private reference" in e]     # vocabulary, not prose


def test_cli_builds_the_card_from_training_meta(tmp_path, card_inputs):
    exp = _export(tmp_path / "e")
    reg = tmp_path / "registry"
    reg.mkdir()
    for d, e in REGISTRY.items():
        (reg / f"{d}.yaml").write_text(yaml.safe_dump(e))
    args = ["--export", str(exp), "--out", str(tmp_path / "s"), "--base", "b", "--team-name", "T042",
            "--training-meta", str(card_inputs["meta"][0]), "--inventory", str(card_inputs["inventory"]),
            "--ledger", str(card_inputs["ledger"]), "--registry", str(reg), "--kd-teacher", "teacher T",
            "--text-generator", "gen G"]
    assert S.main(args) == 0
    card = (tmp_path / "s" / "README.md").read_text()
    assert yaml.safe_load(card.split("---")[1])["license"] == "cc-by-nc-sa-4.0"
    assert "Distillation teacher: teacher T." in card and "Synthetic text: gen G." in card
    assert "| official training split; holdout by video |" in (tmp_path / "s" / "TRAINING_DATA.md").read_text()


def test_identity_check_maps_the_base_licence(tmp_path, card_inputs):
    from package import identity_check as I
    exp, out, _ = _build(tmp_path, card_inputs)
    r = I.compare_files(exp, out)
    assert r["ok"], r["files"]
    assert r["files"]["LICENSE"].startswith("byte-identical") and "LICENSE.base-model" in r["files"]["LICENSE"]
    (out / "LICENSE.base-model").write_text("other")
    assert not I.compare_files(exp, out)["files_ok"]


def test_build_needs_the_base_licence_and_prefers_the_base_snapshot(tmp_path):
    exp = _export(tmp_path / "e")
    (exp / "LICENSE").unlink()
    with pytest.raises(SystemExit, match="LICENSE"):
        S.build(exp, tmp_path / "s", base="b")
    base = tmp_path / "base"
    base.mkdir()
    (base / "LICENSE").write_text("Apache License from the base snapshot")
    rep = S.build(exp, tmp_path / "s2", base="b", base_dir=base)
    assert rep["ok"], rep["errors"]
    assert (tmp_path / "s2" / "LICENSE.base-model").read_text() == "Apache License from the base snapshot"
    md = (tmp_path / "s2" / "MMBU_EVAL.md").read_text()
    assert "byte-identical to the base repository's `LICENSE`" in md and "`LICENSE` (this model's licence" in md


def test_card_states_the_non_commercial_reason_only_with_tier_b_data(tmp_path):
    rows = [("ds_by", "CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/", "A")]
    inv, led = _tables(tmp_path / "t", rows)
    meta = _meta(tmp_path / "m.meta.jsonl", {"ds_by": 2})
    S.build(_export(tmp_path / "e"), tmp_path / "s", base="b",
            card={"meta": [meta], "inventory": inv, "ledger": led, "registry": REGISTRY})
    card = (tmp_path / "s" / "README.md").read_text()
    assert "Why non-commercial" not in card and "ShareAlike:" not in card and "tier A (" in card


# --------------------------------------------------------------------------------------------- --text-only rebuild
def _stat(out: Path) -> dict:
    return {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in sorted(out.iterdir())
            if p.name not in S.TEXT_FILES}


def test_text_only_rewrites_the_texts_and_nothing_else(tmp_path, card_inputs):
    exp, out, rep = _build(tmp_path, card_inputs)
    before = _stat(out)
    old_md = (out / "MMBU_EVAL.md").read_text()
    for n in S.TEXT_FILES:
        (out / n).write_text("stale\n")
    os.utime(out / "model.safetensors", ns=(1, 1))
    before["model.safetensors"] = ((out / "model.safetensors").stat().st_mtime_ns, before["model.safetensors"][1])
    rep = S.build(exp, out, base="Qwen/Qwen3.5-0.8B", card=card_inputs, text_only=True)
    assert rep["ok"], rep["errors"]
    assert rep["text_only"] == list(S.TEXT_FILES) and rep["cast_fp32_tensors"] == 0
    assert _stat(out) == before                                              # weights, configs, licences untouched
    assert (out / "MMBU_EVAL.md").read_text() == old_md
    assert "| official training split; holdout by patient |" in (out / "TRAINING_DATA.md").read_text()
    assert "## Training data" in (out / "README.md").read_text()
    rep = S.build(exp, out, base="Qwen/Qwen3.5-0.8B", text_only=True)       # no metadata: no stale data list
    assert not (out / "TRAINING_DATA.md").exists() and "TODO: training data" in (out / "README.md").read_text()


def test_text_only_refuses_a_folder_built_with_other_settings(tmp_path, card_inputs):
    exp, out, _ = _build(tmp_path, card_inputs)
    with pytest.raises(SystemExit, match="mmbu_eval.yaml differs"):
        S.build(exp, out, base="Qwen/Qwen3.5-0.8B", team_name="T042", card=card_inputs, text_only=True)
    with pytest.raises(SystemExit, match="mmbu_eval.yaml differs"):
        S.build(exp, out, base="Qwen/Qwen3.5-0.8B", overrides={"track": 2}, card=card_inputs, text_only=True)
    with pytest.raises(SystemExit, match="FP32"):
        S.build(exp, out, base="Qwen/Qwen3.5-0.8B", cast_fp32=True, card=card_inputs, text_only=True)
    (out / "LICENSE.base-model").write_text("another licence")
    with pytest.raises(SystemExit, match="LICENSE.base-model"):
        S.build(exp, out, base="Qwen/Qwen3.5-0.8B", card=card_inputs, text_only=True)
    with pytest.raises(SystemExit, match="not a submission folder"):
        S.build(exp, tmp_path / "empty", base="Qwen/Qwen3.5-0.8B", text_only=True)
    with pytest.raises(SystemExit):
        S.main(["--export", str(exp), "--out", str(out), "--base", "b", "--text-only", "--force"])
