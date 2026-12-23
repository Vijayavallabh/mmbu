"""Model card, training-data list and licence files of a submission folder (package/model_card.py and the builder).

Decided licence: CC BY-NC-SA 4.0 for both tracks (MMBU_PLAN.md 12.4b item 8). The card holds only the base model, the
parameter counts, the licence and the data disclosure (docs/compliance.md section 10), with no private references.
Every dataset's split phrase comes from its registry entry (official split, holdout_frac with core's default, group
key, training_exclude as the shard build of the training data applied it), never from a blanket sentence; tier C
datasets approved as exceptions are listed with their permission basis from the ledger. The tests marked "real" read the
registry, the ledger, the v9pre / v9 training metadata and the v9 shard manifests of this machine and skip where those
files are absent.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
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
EXCEPTION = ("User-approved exception to the tier-C 'unclear terms' rule (docs/compliance.md section 5, user ruling "
             "2026-11-28), with the organizers' confirmation as docs/compliance.md section 5 records it (amended "
             "2026-11-29): the organizers were asked (docs/permission_emails_2026-11-28.md, draft 1, sent by the "
             "user on 2026-11-28: weights released under CC BY-NC-SA 4.0 for non-commercial use).")
REAL_V9PRE = Path("/home/prachh/work/mmbu/sft/v9pre/full.meta.jsonl")
REAL_V9 = Path("/home/prachh/work/mmbu/sft/v94/full.meta.jsonl")   # sft/v9 of the v9.4 round, frozen (NA-7 item 4)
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


def _disc(e: dict, **disclosure) -> dict:
    """The entry with a split.disclosure (the user's rulings of 2026-12-01 on the official-split audit)."""
    e["split"]["disclosure"] = disclosure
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
    # the Open Data Commons Attribution License (hygd_gon), attribution-only like CC BY (compliance section 5, tier A)
    ("https://opendatacommons.org/licenses/by/1-0/", "ODC-By 1.0"),
    ("http://opendatacommons.org/licenses/by/1.0/", "ODC-By 1.0"),
    ("https://spdx.org/licenses/ODC-By-1.0.html", "ODC-By 1.0"),
    ("https://opendatacommons.org/licenses/by/summary/", "ODC-By"),
    # the other Open Data Commons licences are not ODC-By: ODbL is ShareAlike, PDDL a public-domain dedication
    ("https://opendatacommons.org/licenses/odbl/1-0/", "dataset-specific terms"),
    ("https://opendatacommons.org/licenses/pddl/1-0/", "dataset-specific terms"),
    # MIT and Apache-2.0 from every form of their OSI and SPDX URLs: the OSI's current form (chula_parasite_egg11's
    # ledger URL, 'dataset-specific terms' until 2026-12-11), its former form and SPDX's
    ("https://opensource.org/license/mit", "MIT"),
    ("https://opensource.org/license/mit/", "MIT"),
    ("https://opensource.org/licenses/MIT", "MIT"),
    ("http://www.opensource.org/licenses/mit-license.php", "MIT"),
    ("https://spdx.org/licenses/MIT.html", "MIT"),
    ("https://opensource.org/license/apache-2-0", "Apache-2.0"),
    ("https://opensource.org/licenses/Apache-2.0", "Apache-2.0"),
    ("https://spdx.org/licenses/Apache-2.0.html", "Apache-2.0"),
    # MIT-0 (MIT No Attribution) and the other MIT variants are other licences, not MIT
    ("https://opensource.org/license/mit-0", "dataset-specific terms"),
    ("https://spdx.org/licenses/MIT-0.html", "dataset-specific terms"),
    ("https://spdx.org/licenses/MIT-CMU.html", "dataset-specific terms"),
])
def test_licence_family(url, family):
    assert M.licence_family(url) == family


@pytest.mark.parametrize("url,terms,family", [
    # terms that are nothing but the licence's name name it under any URL ...
    ("https://example.org/terms", "MIT License", "MIT"),
    ("https://example.org/terms", "Apache License 2.0", "Apache-2.0"),
    # ... terms that only begin with it do not: bccd (blocked) states 'MIT License as stated by the repository, but ...
    # chain of title unclear' under its repository's LICENSE file, and the OCELOT rows CC BY-NC 4.0 'as granted by'
    # Lunit's terms, which add their own conditions, under those terms' page
    ("https://github.com/Shenggan/BCCD_Dataset/blob/master/LICENSE", "MIT License as stated by the repository, but the "
     "repository only re-organized images and annotations taken from two other GitHub repositories that carry no "
     "license; chain of title unclear", "dataset-specific terms"),
    ("https://lunit-io.github.io/research/ocelot_tc/", "CC BY-NC 4.0 (Creative Commons Attribution-NonCommercial 4.0 "
     "International), as granted by Lunit's OCELOT Terms and Conditions", "dataset-specific terms"),
    # chula_parasite_egg11's ledger row: named from its URL
    ("https://opensource.org/license/mit", "MIT License (the licence of the authors' Hugging Face dataset repo, card "
     "metadata 'license: mit', and of Zenodo record 15866298, field 'MIT License'): use, copy, modify and distribute "
     "with the copyright and permission notice; no other condition", "MIT"),
])
def test_licence_family_reads_a_licence_name_only_from_bare_terms(url, terms, family):
    assert M.licence_family(url, terms) == family


# User decision 2026-12-11 ('Add the stricter reading'): a tier B row under a CC BY licence URL, of any version, reads
# its licence with the version and the stricter reading the ledger applies; every other row reads its licence family
RESEARCH_ONLY_CC_BY_4 = "CC BY 4.0 (used under research-only terms; tier B)"


@pytest.mark.parametrize("url,tier,label", [
    ("https://creativecommons.org/licenses/by/4.0/", "B", RESEARCH_ONLY_CC_BY_4),
    ("https://creativecommons.org/licenses/by/4.0/legalcode", "B", RESEARCH_ONLY_CC_BY_4),
    ("https://creativecommons.org/licenses/by/4.0/deed.en", "B", RESEARCH_ONLY_CC_BY_4),
    ("http://creativecommons.org/licenses/by/3.0/", "B", "CC BY 3.0 (used under research-only terms; tier B)"),
    ("https://creativecommons.org/licenses/by/2.5/", "B", "CC BY 2.5 (used under research-only terms; tier B)"),
    ("https://creativecommons.org/licenses/by/2.0/", "B", "CC BY 2.0 (used under research-only terms; tier B)"),
    # tiers A and C keep the licence's name: only tier B adds the stricter reading
    ("https://creativecommons.org/licenses/by/4.0/", "A", "CC BY 4.0"),
    ("https://creativecommons.org/licenses/by/3.0/", "A", "CC BY 3.0"),
    ("https://creativecommons.org/licenses/by/4.0/", "C", "CC BY 4.0"),
    # the other licences of tier B rows keep their names
    ("https://creativecommons.org/licenses/by-nc/4.0/", "B", "CC BY-NC 4.0"),
    ("https://creativecommons.org/licenses/by-nc-sa/4.0/", "B", "CC BY-NC-SA 4.0"),
    ("https://creativecommons.org/licenses/by-sa/4.0/", "B", "CC BY-SA 4.0"),
    ("https://creativecommons.org/licenses/by-nd/4.0/", "B", "CC BY-ND 4.0"),
    ("https://creativecommons.org/publicdomain/zero/1.0/", "B", "CC0 1.0"),
    ("https://opendatacommons.org/licenses/by/1-0/", "B", "ODC-By 1.0"),
    ("https://example.org/terms", "B", "dataset-specific terms"),
    ("https://lunit-io.github.io/research/ocelot_tc/", "B", "dataset-specific terms"),
])
def test_licence_label_adds_the_stricter_reading_to_tier_b_cc_by(url, tier, label):
    assert M.licence_label(url, "", tier) == label
    assert M.licence_family(url) == label.split(" (")[0]                    # the licence family itself is unchanged


def test_licence_label_reads_cc_by_from_the_licence_url_only():
    """The rule reads the ledger's licence URL, as licence_family does: terms that mention CC BY under a terms page stay
    'dataset-specific terms'; the label is exactly the one the user chose."""
    assert M.STRICTER_READING == "used under research-only terms; tier B"
    assert M.licence_label("https://example.org/terms", "CC BY 4.0 per the licence field; research use only", "B") == \
        "dataset-specific terms"
    assert M.licence_label("https://creativecommons.org/licenses/by/4.0/", "research use only", "B") == \
        "CC BY 4.0 (used under research-only terms; tier B)"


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
     "official cross-validation folds, all used for training (no held-out test split); holdout by patient"),
    (_entry("g2", official={"cv_5fold": "5-fold-cv.csv", "test": "hidden challenge test set, never released"}),
     "official cross-validation folds, all used for training (the official test sets are never used); holdout by "
     "patient"),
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
    # split.disclosure (the user's rulings of 2026-12-01 on the official-split audit)
    (_disc(_entry("q", group="image"), outside_official={"records": 3305, "unit": "images"}),
     "official training split + 3,305 images in no official split; holdout by image"),
    (_disc(_entry("r", official={"fold_0": "split_0.csv", "fold_1": "split_1.csv", "train": "No official train / test "
                                 "partition: both folds are training material", "test": "none"}, group="video_id"),
           kind="cv_all", outside_official={"records": 76, "unit": "frames"}),
     "official cross-validation folds, all used for training (no held-out test split) + 76 frames in no official split; "
     "holdout by video"),
    (_disc(_entry("s", official={"train": "none for the subjects used", "test": "the published split's subjects"}),
           outside_official={"records": 430, "unit": "slice images of 78  subjects"}),
     "430 slice images of 78 subjects in no official split; holdout by patient"),
    (_disc(_entry("t", official={"zenodo": "none: no split file", "test": "challenge test sets, never downloaded"},
                  group="slide_id"),
           inseparable_eval="the release includes a challenge's 131 validation\n patches"),
     "no official split (the release includes a challenge's 131 validation patches); holdout by slide"),
    (_disc(_entry("u", official={"train": "none: the release has no split"}, group="case_id"), kind="unpublished",
           since="2026-12-02", ruling="the paper's three folds were never published"),
     "no official split; the paper's split is unpublished; holdout by case"),
    (_disc(_entry("v", official={"train": "five official folds", "test": "hidden cohorts, never released"}, frac=0),
           kind="cv_all_test"),
     "official cross-validation folds, all used for training (the official test sets are never used); no holdout"),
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
    with pytest.raises(ValueError, match="evaluation-only"):
        M.split_phrase({**_entry("z"), "role": "msv_ood"})


@pytest.mark.parametrize("entry, match", [
    (_disc(_entry("a"), note="free text"), "takes only"),
    (_disc(_entry("b"), kind="official"), "kind must be one of"),
    (_disc(_entry("c"), kind="cv_all"), "names an official test set"),                  # _entry has a test folder
    (_disc(_entry("d", official={"cv_folds": "folds.csv"}), kind="cv_all_test"), "names no official test set"),
    (_disc(_entry("e"), outside_official={"records": 0, "unit": "images"}), "outside_official"),
    (_disc(_entry("f"), outside_official={"records": True, "unit": "images"}), "outside_official"),
    (_disc(_entry("g"), outside_official={"records": 5}), "outside_official"),
    (_disc(_entry("h"), outside_official={"records": 5, "unit": " "}), "outside_official"),
    (_disc(_entry("i"), inseparable_eval=""), "inseparable_eval"),
])
def test_split_disclosure_refuses_what_the_phrase_cannot_state(entry, match):
    """split.disclosure is checked wherever it is read: the phrase and the source_split summary refuse it alike."""
    with pytest.raises(ValueError, match=match):
        M.split_phrase(entry)
    with pytest.raises(ValueError, match=match):
        M.source_split(entry)


def test_holdout_default_is_cores():
    from data_engine.adapters.core import DEFAULT_HOLDOUT_FRAC
    assert M.holdout_fracs(_entry("a")) == [DEFAULT_HOLDOUT_FRAC]
    assert M.holdout_fracs(_entry("b", frac=0.12, parts=[{}, {"holdout_frac": 0}])) == [0.12, 0.0]


def test_source_side_holdout_is_a_holdout():
    """A record that copies a related source entry's image takes that source's train / holdout side (focus_fetal_heart:
    source_holdout_frac; fetal_head_biometry: sources.<name>.holdout_frac), so the entry holds units out although its
    own holdout_frac is 0, and its phrase says 'holdout by <unit>', not 'no holdout'."""
    own = _entry("a", official="none", frac=0)
    single = _entry("b", frac=0, args={"source_holdout_frac": 0.08})
    mapping = _entry("c", official="none", frac=0,
                     args={"sources": {"x": {"entries": ["e1"], "holdout_frac": 0.08}, "w": {"holdout_frac": 0.1},
                                       "v": {"entries": ["e2"]}}})
    assert M.holdout_fracs(own) == [0.0]
    assert M.holdout_fracs(single) == [0.0, 0.08]
    assert M.holdout_fracs(mapping) == [0.0, 0.1, 0.08]
    assert M.split_phrase(own) == "no official split; no holdout"
    assert M.split_phrase(single) == "official training split; holdout by patient"
    assert M.split_phrase(mapping) == "no official split; holdout by patient"


@pytest.mark.parametrize("meta", [REAL_V9PRE, REAL_V9], ids=["v9pre", "v9"])
def test_real_split_phrase_matches_holdout_frac_for_every_trained_dataset(meta, real_rows):
    """Every dataset in the training metadata: the phrase says 'no holdout' exactly when the registry's holdout_frac
    (core's default when unset; per part) is 0 and no related source's side applies (source_holdout_frac, sources.<name>
    .holdout_frac), and names the exclusion list exactly when training_exclude is set."""
    from data_engine.adapters.core import DEFAULT_HOLDOUT_FRAC
    rows = real_rows(meta)
    reg = M.load_registry(rows)
    assert set(reg) == set(rows)
    for d in sorted(rows):
        e = reg[d]
        args = e.get("adapter_args") or {}
        base = args.get("holdout_frac", DEFAULT_HOLDOUT_FRAC)
        fracs = [p.get("holdout_frac", base) for p in args.get("parts") or [] if isinstance(p, dict)] or [base]
        if args.get("source_holdout_frac") is not None:
            fracs.append(args["source_holdout_frac"])
        srcs = args.get("sources")                 # a mapping of related source entries (a list names input files)
        if isinstance(srcs, dict):
            fracs += [s["holdout_frac"] for s in srcs.values()
                      if isinstance(s, dict) and s.get("holdout_frac") is not None]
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
    # RIVA since 2026-12-03: the challenge's training split of its Kaggle copy (split.official.train)
    ("riva_pap_smear_cells", "official"),
    ("ct_kidney_islam2022", "none"), ("surgicalactions160", "none"), ("cadica_stenosis_grade", "none"),
    ("fumpe", "none"), ("olives_irf", "none"), ("rus_chn_joint", "none"),
    ("insegcat_1", "none"), ("ut_endomri_pelvic_organs", "none"),
    ("hyperkvasir", "cv_ours"), ("figshare_brain_tumor_cheng", "cv_ours"),
    # the user's rulings of 2026-12-01 (split.disclosure.kind, or folds only that the adapter does not read)
    ("bus_bra_birads", "cv_all"), ("kvasir_capsule", "cv_all"), ("deepfluoro_hip_anatomy", "cv_all"),
    ("picai_case_cspca", "cv_all_test"), ("c_nmc_2019", "cv_all_test"), ("imagetbad", "unpublished"),
])
def test_real_registry_source_split(dataset, kind):
    """Pinned readings of the registry's free-text split.official, including the shapes a blanket rule got wrong (a
    'train' entry that says none, CV folds only, our own fold choice), and of split.disclosure.kind."""
    reg = M.load_registry([dataset])
    if dataset not in reg:
        pytest.skip(f"{dataset} not in this registry")
    assert M.source_split(reg[dataset]) == kind


# the user's rulings of 2026-12-01 on the official-split audit, as the inventory and the card state them
CV_ALL = "official cross-validation folds, all used for training (no held-out test split)"
CV_ALL_TEST = "official cross-validation folds, all used for training (the official test sets are never used)"
UNPUBLISHED = "no official split; the paper's split is unpublished; holdout by case"
RULING_PHRASES = {
    "fracatlas": "official training split + 3,305 images in no official split; holdout by image",
    "gastrovision": "official training split + 70 images in no official split; holdout by image",
    "kvasir_capsule": f"{CV_ALL} + 76 frames in no official split; holdout by video",
    "ut_endomri_pelvic_organs": "430 slice images of 78 subjects in no official split; holdout by patient",
    # RIVA: ruling 4 as decided on 2026-12-03 (docs/compliance.md section 4): the 131 validation patches, identified
    # from the challenge's Kaggle copy, are excluded (training_exclude), so it trains on the challenge's training split
    "riva_pap_smear_cells": "official training split; holdout by slide; evaluation-overlap exclusion list applied",
    "insegcat_1": "no official split; holdout by video",
    # ImageTAAD: its 20 test scans are published (imagesTs); only the train/validation division of imagesTr is not
    "imagetaad": "official training split (it includes the paper's 20 validation scans; the paper's train/validation "
                 "division is unpublished); holdout by case",
    "cataract1k_phase": UNPUBLISHED, "imagechd_structures": UNPUBLISHED, "imagetbad": UNPUBLISHED,
    "bus_bra_birads": f"{CV_ALL}; holdout by patient", "bus_bra_histology": f"{CV_ALL}; holdout by patient",
    "bus_bra_pathology": f"{CV_ALL}; holdout by patient", "deepfluoro_hip_anatomy": f"{CV_ALL}; holdout by specimen",
    "moccia_nbi": f"{CV_ALL}; no holdout", "nbi_inframes_ibsu": f"{CV_ALL}; no holdout",
    "nasalseg_ct": f"{CV_ALL}; holdout by patient", "cataract1k_seg": f"{CV_ALL}; holdout by case",
    "picai_case_cspca": f"{CV_ALL_TEST}; holdout by patient", "picai_cspca_isup": f"{CV_ALL_TEST}; holdout by patient",
    "picai_cspca_lesion": f"{CV_ALL_TEST}; holdout by patient", "c_nmc_2019": f"{CV_ALL_TEST}; holdout by patient",
}


def test_real_registry_states_the_split_rulings():
    """Each entry the rulings name reads as ruled (counts as the compact caches hold them on 2026-12-02; RIVA as decided
    on 2026-12-03), and every registry entry's split.disclosure is well-formed (the phrase of every trained entry can be
    stated)."""
    from data_engine.registry.ledger import load_entries
    reg = load_entries()
    since = {"riva_pap_smear_cells": "2026-12-03"}
    for d, phrase in RULING_PHRASES.items():
        assert M.split_phrase(reg[d]) == phrase, d
        assert d == "insegcat_1" or reg[d]["split"]["disclosure"]["since"] == since.get(d, "2026-12-02"), d
    for d, e in reg.items():
        M.source_split(e)
        if e.get("role", "train") == "train":
            M.split_phrase(e)
    assert not any("disclosure" in reg[d]["split"] for d in ("exodisc_anatomy", "exodisc_instruments"))  # msv_ood


def test_card_states_images_outside_the_split_and_inseparable_evaluation_material(tmp_path):
    """README and TRAINING_DATA.md explain the phrases of the rulings: images outside the published split in their own
    clause, cross-validation folds all trained, and evaluation material inside a release as the stated exception."""
    rows = DATASETS[:4]
    reg = {"ds_by": _disc(_entry("ds_by", group="image"), outside_official={"records": 70, "unit": "images"}),
           "ds_cc0": _disc(_entry("ds_cc0", official={"cv_5fold": "f.csv"}, frac=0), kind="cv_all"),
           "ds_ncsa": _disc(_entry("ds_ncsa", official={"zenodo": "none: no split file"}),
                            inseparable_eval="the release includes a challenge's 131 validation patches"),
           "ds_sa": _entry("ds_sa")}
    inv, led = _tables(tmp_path / "t", rows)
    d = M.disclosure({"ds_by": 2, "ds_cc0": 1, "ds_ncsa": 1, "ds_sa": 1}, inv, led, reg)
    assert d["outside"] == ["ds_by"] and d["inseparable"] == ["ds_ncsa"]
    assert d["by_split"] == {"official": 2, "cv_all": 1, "none": 1}
    card = M.render_card(base="b", track=3, team_name="T", params={"total": 1, "by_component": {}}, tied=True,
                         trim=None, disc=d, teacher=None, generators=[], base_license="")
    assert ("- Splits: for 1 dataset the source defines an official training split, and only that split (or part of "
            "it) was trained on; for 1 dataset the source defines no official split; for 1 dataset the source's "
            "training data comes only as cross-validation folds, all of which were trained on; for 1 dataset the "
            "source's published split leaves some labelled images out, and those images were trained on as data "
            "without an official split (counts in TRAINING_DATA.md). No dataset's own official validation or test "
            "split was trained on, except evaluation material that the release of 1 dataset includes without marking it (named "
            "in the split column of TRAINING_DATA.md).") in card
    data = M.render_dataset_list(d, "t")
    assert "5 training examples. No dataset's own official validation or test split was trained on, except evaluation " \
           "material that the release of 1 dataset includes without marking it (named in the split column of the " \
           "table below)." in data
    assert f"'{CV_ALL}': the source defines only cross-validation folds and no held-out test split; every fold was " \
           "trained on" in data
    assert "- '+ <n> <unit> in no official split' (or '<n> <unit> in no official split' alone): labelled images" in data
    assert "- In the split column, a parenthesis after the split names evaluation material" in data
    assert ("(for example a paper's validation scans inside the released training folder); it could not be left out "
            "and was trained on.") in data
    assert "| official training split + 70 images in no official split; holdout by image |" in data
    plain = M.render_dataset_list(M.disclosure({"ds_sa": 1}, inv, led, reg), "t")
    assert "1 training examples. No dataset's own official validation or test split was trained on.\n" in plain
    assert "in no official split" not in plain and "parenthesis" not in plain


CROSS = ("Some official training sets also contain images that other datasets use for evaluation, and we trained on some of "
         "those: ")
ISIC17 = ("official validation or test images of ISIC 2017 in the ISIC 2018 (Tasks 1 and 2) and ISIC 2019 training sets (we "
          "removed most of the ISIC 2016 test images from these two sets, but not all, and some were trained on)")
ISIC16 = "possibly up to three ISIC 2017 validation images in the ISIC 2016 training set"
CHOLEC = "Cholec80 training videos that are validation videos of other datasets derived from Cholec80"


@pytest.mark.parametrize("ids, named", [
    (["ds_a"], None), (["isic2018_task3", "isic2020_diagnosis"], None),
    (["isic2018_task1_2", "isic2019", "isic2016_task1_3", "cholec80_tool"], f"{ISIC17}, {ISIC16}, and {CHOLEC}"),
    (["isic2016_task2b", "cholecseg8k"], f"{ISIC16} and {CHOLEC}"), (["cholec80_phase"], CHOLEC)])
def test_cross_use_sentence_names_only_what_is_in_the_training_data(ids, named):
    """The user's decision of 2026-12-22 ("disclose ISIC 2017"): the approved sentence, each clause for its own data."""
    disc = {"datasets": [{"dataset_id": d} for d in ids]}
    text = M.cross_use_sentence(disc)
    assert text == (CROSS + named + "." if named else "")
    assert M.never_trained_sentence(disc, "x") == " ".join(
        filter(None, ["No dataset's own official validation or test split was trained on.", text]))


@pytest.mark.parametrize("one", ["isic2018_task1_2", "isic2019"])
def test_cross_use_sentence_stops_with_one_of_the_two_isic_2017_hosts(one):
    with pytest.raises(SystemExit, match="have a wording for this training data approved first"):
        M.cross_use_sentence({"datasets": [{"dataset_id": one}]})


def test_an_empty_exclusion_list_is_not_counted_as_a_removal(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "FETCH_LISTS", tmp_path)
    e = {"id": "a", "training_exclude": {"ids_file": "lists/l.json"}}
    assert not M.exclusion_empty({"id": "a"}) and not M.exclusion_empty(e)         # no list; a list we cannot read
    for ids, empty in (([], True), (["x"], False)):
        (tmp_path / "l.json").write_text(json.dumps({"ids": ids}))
        assert M.exclusion_empty(e) is empty


# ------------------------------------------------- exclusion lists, as the shard build of the training data has them
EXCL = {"ids_file": "overlap.json", "pattern": "P\\d+", "since": "2026-12-02",
        "reason": "official validation cases of another dataset"}
OVERLAP = "the units that overlap, or probably overlap, official validation or test material"
REAL_V9_SHARDS = Path("/home/prachh/work/mmbu/v9/shards")      # the build sft/v9 is assembled from (v9.1 since 12-02)
BRATS_LISTED = ("ucsf_pdgm_diagnosis", "ucsf_pdgm_mgmt", "ucsf_pdgm_tumor_subregion", "ucsf_pdgm_who_grade",
                "upenn_gbm_idh1", "upenn_gbm_mgmt", "upenn_gbm_tumor_subregion")   # lists of 12-02, applied in v9.1


def _manifests(**stats) -> dict:
    """Shard manifests by dataset id, with the keys the card reads (samples; adapter_stats as build_shards writes
    it)."""
    return {d: {"dataset_id": d, "samples": 5, "adapter_stats": s} for d, s in stats.items()}


def _real_shards() -> Path:
    if not REAL_V9_SHARDS.is_dir():
        pytest.skip(f"{REAL_V9_SHARDS} is not on this machine")
    return REAL_V9_SHARDS


def test_split_phrase_states_a_list_the_shard_build_did_not_apply():
    e = _entry("a", exclude=EXCL)
    assert M.NOT_APPLIED == "evaluation-overlap exclusion list added after this training data was built (not applied)"
    assert M.split_phrase(e) == "official training split; holdout by patient; evaluation-overlap exclusion list applied"
    assert M.split_phrase(e, applied=False) == f"official training split; holdout by patient; {M.NOT_APPLIED}"
    counted = {"training_exclude:tcga_extra_test:groups": 0, "training_exclude:overlap.json:groups": 0}
    assert M.exclusion_applied(e, {"adapter_stats": counted})               # applied, even where no group matched
    assert not M.exclusion_applied(e, {"adapter_stats": {"training_exclude:tcga_extra_test:groups": 0}})
    assert not M.exclusion_applied(e, {}) and not M.exclusion_applied(_entry("b"), {"adapter_stats": counted})
    assert M.build_split_phrase(e, {"adapter_stats": counted}) == M.split_phrase(e)
    assert M.build_split_phrase(e, {"adapter_stats": {}}) == M.split_phrase(e, applied=False)
    assert M.build_split_phrase(_entry("b"), {}) == "official training split; holdout by patient"
    with pytest.raises(ValueError, match="test-overlap reason"):            # the reason is checked either way
        M.split_phrase(_entry("y", exclude={"ids_file": "x.json", "reason": "noisy labels"}), applied=False)


def test_card_states_exclusion_lists_as_the_shard_build_applied_them(tmp_path):
    """A card for a model trained on a shard build made before an exclusion list was added (the split-ruling verifier,
    2026-12-02: sft/v9 and v9pre, built before the BraTS 2021 validation-cohort lists) states that list as not applied:
    in the split column, the Exclusions line and the never-trained sentence, as the training-data inventory states it
    for the same build. The shard build is given as its directory or as its manifests."""
    rows = DATASETS[:4]
    reg = {"ds_by": _entry("ds_by", exclude=EXCL), "ds_cc0": _entry("ds_cc0", official="none", exclude=EXCL),
           "ds_ncsa": _disc(_entry("ds_ncsa", official={"zenodo": "none: no split file"}),
                            inseparable_eval="the release includes a challenge's 131 validation patches"),
           "ds_sa": _entry("ds_sa")}
    inv, led = _tables(tmp_path / "t", rows)
    counts = {"ds_by": 2, "ds_cc0": 1, "ds_ncsa": 1, "ds_sa": 1}
    man = _manifests(ds_by={"training_exclude:overlap.json:groups": 3, "training_exclude:records": 40},
                     ds_cc0={"training_exclude:tcga_extra_test:groups": 0, "training_exclude:records": 0}, ds_ncsa={},
                     ds_sa={})
    d = M.disclosure(counts, inv, led, reg, man)
    split = {r["dataset_id"]: r["split"] for r in d["datasets"]}
    assert split["ds_by"] == "official training split; holdout by patient; evaluation-overlap exclusion list applied"
    assert split["ds_cc0"] == f"no official split; holdout by patient; {M.NOT_APPLIED}"
    assert split["ds_sa"] == "official training split; holdout by patient"
    assert d["n_excluded"] == 1 and d["not_applied"] == ["ds_cc0"] and d["inseparable"] == ["ds_ncsa"]
    shards = tmp_path / "shards"                         # the same build as a directory, as build_shards writes it
    for name, m in {**man, "ds_unused": {"dataset_id": "ds_unused", "samples": 0}}.items():
        (shards / name).mkdir(parents=True)
        (shards / name / "manifest.json").write_text(json.dumps(m))
    (shards / "empty").mkdir()
    assert M.shard_manifests(shards) == man
    assert M.disclosure(counts, inv, led, reg, shards) == d
    card = M.render_card(base="b", track=3, team_name="T", params={"total": 1, "by_component": {}}, tied=True,
                         trim=None, disc=d, teacher=None, generators=[], base_license="")
    assert ("No dataset's own official validation or test split was trained on, except evaluation material that the release of "
            f"1 dataset includes without marking it and, in 1 dataset, {OVERLAP}, whose exclusion list was added after "
            "this model's training data was built (named in the split column of TRAINING_DATA.md).") in card
    assert ("- Exclusions: for 1 dataset, units on a list of known or probable overlaps with official validation or test "
            "material of this or another dataset were removed before training (the lists do not cover every overlap); for 1 dataset, the list of units that "
            "overlap, or probably overlap, official validation or test material was made after this model's training "
            "data was built, so it was not applied (named in TRAINING_DATA.md); for every dataset, every training "
            "image was hash-matched") in card
    data = M.render_dataset_list(d, "t")
    assert (f"- '{M.NOT_APPLIED}': the dataset's list of units that overlap, or probably overlap, official validation "
            "or test material of this or another dataset was made after this model's training data was built, so it "
            "was not applied to that data.") in data
    assert f"| no official split; holdout by patient; {M.NOT_APPLIED} |" in data
    late = M.disclosure({"ds_cc0": 1}, inv, led, reg, man)                    # the late list alone, and two of them
    assert late["n_excluded"] == 0 and late["not_applied"] == ["ds_cc0"]
    assert ("1 training examples. No dataset's own official validation or test split was trained on, except, in 1 dataset, "
            f"{OVERLAP}, whose exclusion list was added after this model's training data was built (named in the split "
            "column of the table below).") in M.render_dataset_list(late, "t")
    assert "- Exclusions: for 1 dataset, the list of units" in M.render_card(
        base="b", track=3, team_name="T", params={"total": 1, "by_component": {}}, tied=True, trim=None, disc=late,
        teacher=None, generators=[], base_license="")
    man2 = _manifests(ds_by={}, ds_cc0={})
    two = M.disclosure({"ds_by": 1, "ds_cc0": 1}, inv, led, reg, man2)
    assert two["n_excluded"] == 0 and two["not_applied"] == ["ds_by", "ds_cc0"]
    assert (f"except, in 2 datasets, {OVERLAP}, whose exclusion lists were added after this model's training data was "
            "built") in M.never_trained_sentence(two, "x")
    assert f"'{M.EXCLUSION}'" not in M.render_dataset_list(two, "t")


def test_the_trained_evaluation_images_of_other_datasets_are_stated():
    """The text pass of 2026-12-22 (branch text-pass, tools/text_pass/corrections.json S1 to S3): the card and the data list
    say which official training sets hold other datasets' evaluation images, and that the exclusion lists have gaps."""
    def disc(ids, n_excluded=1):
        return {"datasets": [{"dataset_id": d, "name": d, "licence": "x", "licence_url": "", "tier": "A", "split": "s",
                              "source": "x", "attribution": ""} for d in ids],
                "by_tier": {"A": len(ids)}, "by_split": {"official": len(ids)}, "n_datasets": len(ids), "n_rows": 9,
                "n_excluded": n_excluded}
    note = ("Some official training sets also contain images that other datasets use for evaluation, and we trained on some of "
            "those: official validation or test images of ISIC 2017 in the ISIC 2018 (Tasks 1 and 2) and ISIC 2019 training sets "
            "(we removed most of the ISIC 2016 test images from these two sets, but not all, and some were trained on), possibly "
            "up to three ISIC 2017 validation images in the ISIC 2016 training set, and Cholec80 training videos that are "
            "validation videos of other datasets derived from Cholec80.")
    every = disc(["cholec80_phase", "isic2016_task1_3", "isic2018_task1_2", "isic2019", "other"])
    text = M.render_dataset_list(every, "t")
    assert f"No dataset's own official validation or test split was trained on. {note}\n" in text
    assert ("(we removed most of the ISIC 2016 test images from these two sets, but not all, and some were trained on), "
            "possibly up to three ISIC 2017 validation images in the ISIC 2016 training set, and Cholec80") in text
    assert ("': units on a list of known or probable overlaps with official validation or test material of this or another "
            "dataset were removed before training. The lists do not cover every overlap (see the first paragraph).\n") in text
    none = M.render_dataset_list(disc(["other"]), "t")
    assert "ISIC" not in none and "The lists do not cover every overlap.\n" in none
    with pytest.raises(SystemExit, match="have a wording for this training data approved first"):
        M.never_trained_sentence(disc(["isic2019", "other"]), "x")


def test_disclosure_needs_the_shard_build_for_exclusion_lists(tmp_path):
    """Without the shard build the card cannot tell whether a list was applied, so a dataset with a list stops it; the
    shard build must hold every trained dataset (a manifest with samples)."""
    rows = DATASETS[:2]
    reg = {"ds_by": _entry("ds_by", exclude=EXCL), "ds_cc0": _entry("ds_cc0", official="none")}
    inv, led = _tables(tmp_path / "t", rows)
    with pytest.raises(SystemExit, match=r"exclusion list .*\['ds_by'\].*shard build"):
        M.disclosure({"ds_by": 1, "ds_cc0": 1}, inv, led, reg)
    assert M.disclosure({"ds_cc0": 1}, inv, led, reg)["n_datasets"] == 1        # no list: no shard build needed
    applied = {"training_exclude:overlap.json:groups": 0}
    with pytest.raises(SystemExit, match=r"without a manifest with samples .*\['ds_cc0'\]"):
        M.disclosure({"ds_by": 1, "ds_cc0": 1}, inv, led, reg, _manifests(ds_by=applied))
    no_samples = {**_manifests(ds_by=applied), "ds_cc0": {"dataset_id": "ds_cc0", "samples": 0, "adapter_stats": {}}}
    with pytest.raises(SystemExit, match=r"without a manifest with samples .*\['ds_cc0'\]"):
        M.disclosure({"ds_by": 1, "ds_cc0": 1}, inv, led, reg, no_samples)
    with pytest.raises(SystemExit, match="not a directory"):
        M.disclosure({"ds_by": 1}, inv, led, reg, tmp_path / "no_such_build")


def test_cli_states_exclusion_lists_for_the_given_shard_build(tmp_path, card_inputs):
    exp = _export(tmp_path / "e")
    reg = tmp_path / "registry"
    reg.mkdir()
    for d, e in dict(REGISTRY, ds_by=_entry("ds_by", exclude=EXCL)).items():
        (reg / f"{d}.yaml").write_text(yaml.safe_dump(e))
    shards = tmp_path / "shards"
    for d in ("ds_by", "ds_cc0", "ds_ncsa", "ds_sa", "ds_custom"):
        (shards / d).mkdir(parents=True)
        (shards / d / "manifest.json").write_text(json.dumps({"dataset_id": d, "samples": 3, "adapter_stats": {}}))
    args = ["--export", str(exp), "--base", "b", "--training-meta", str(card_inputs["meta"][0]), "--inventory",
            str(card_inputs["inventory"]), "--ledger", str(card_inputs["ledger"]), "--registry", str(reg)]
    with pytest.raises(SystemExit, match="shard build"):
        S.main(args + ["--out", str(tmp_path / "s1")])
    assert S.main(args + ["--out", str(tmp_path / "s2"), "--shards", str(shards)]) == 0
    data = (tmp_path / "s2" / "TRAINING_DATA.md").read_text()
    assert f"| official training split; holdout by patient; {M.NOT_APPLIED} |" in data
    assert f"in 1 dataset, {OVERLAP}, whose exclusion list was added" in (tmp_path / "s2" / "README.md").read_text()


def test_real_v9_card_states_the_lists_its_shard_build_applied(real_rows):
    """sft/v9 is assembled from v9/shards. Since the v9.1 data round (v9 extension 3, 2026-12-02) that build applies the
    BraTS 2021 validation-cohort lists of the user's ruling 3 (2026-12-01): the card states those 7 lists as applied,
    every list the build counted reads applied, and every other list reads 'not applied' (RIVA's validation-patch list
    of 2026-12-03 came after that build). (The build before v9.1, which the earlier sft/v9 and sft/v9pre came from, had
    not applied the BraTS lists: 554 of its rows were such cases; a card for a model trained on those files cannot be
    generated from today's v9/shards.) Without the shard build it refuses."""
    rows = real_rows(REAL_V9)
    shards = _real_shards()
    with pytest.raises(SystemExit, match="shard build"):
        M.disclosure(rows)
    disc = M.disclosure(rows, shards=shards)
    man = M.shard_manifests(shards)
    reg = M.load_registry(rows)
    listed = {d for d in rows if reg[d].get("training_exclude")}
    assert set(BRATS_LISTED) <= listed
    assert all(M.exclusion_applied(reg[d], man[d]) for d in BRATS_LISTED)
    assert not set(BRATS_LISTED) & set(disc["not_applied"])
    assert set(disc["not_applied"]) == {d for d in listed if not M.exclusion_applied(reg[d], man[d])}
    assert disc["n_excluded"] == len(listed) - len(disc["not_applied"]) > 0
    split = {r["dataset_id"]: r["split"] for r in disc["datasets"]}
    assert all(split[d].endswith(f"; {M.NOT_APPLIED}") for d in disc["not_applied"])
    assert all(split[d].endswith(f"; {M.EXCLUSION}") for d in listed - set(disc["not_applied"]))
    card = M.render_card(base="b", track=3, team_name="T", params={"total": 1, "by_component": {}}, tied=True,
                         trim=None, disc=disc, teacher=None, generators=[], base_license="")
    u = len(disc["not_applied"])
    if u:
        assert f"in {M._n(u)}, {OVERLAP}, whose exclusion list" in card
    else:
        assert "after this model's training data was built" not in card and M.NOT_APPLIED not in card
    assert "No dataset's own official validation or test split was trained on." not in card


def test_real_card_and_inventory_state_the_same_split_for_the_inventorys_shard_build():
    """The committed training-data inventory names the shard build it was generated from; for that build the card's
    split phrase equals the inventory's split column for every dataset (both use model_card.build_split_phrase)."""
    md = M.DEFAULT_INVENTORY.with_suffix(".md").read_text()
    shards = Path(re.search(r"shard manifests of `([^`]+)`", md).group(1))
    if not shards.is_dir():
        pytest.skip(f"{shards} is not on this machine")
    with open(M.DEFAULT_INVENTORY, newline="") as f:
        inv = {r["dataset_id"]: r["split_used_for_training"] for r in csv.DictReader(f)}
    disc = M.disclosure(Counter(dict.fromkeys(inv, 1)), shards=shards)
    assert {r["dataset_id"]: r["split"] for r in disc["datasets"]} == inv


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
    assert c["permission"] == M.PUBLIC_PERMISSION          # the ledger's names stay internal (user decision 2026-12-01)
    assert d["by_tier"] == {"A": 1, "C": 1} and d["tier_c"] == ["ds_c"] and d["tier_c_noncommercial"]
    text = M.render_dataset_list(d, "t")
    assert "\n## Used with permission or an approved exception (tier C)\n" in text
    assert "- `ds_c`: written permission from the data owner (on file)." in text and "Lovelace" not in text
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
    # the approved-exception form, for a dataset whose exception wording the user has not confirmed (2026-12-10)
    inv, led = _tables(tmp_path / "exception", C_ROW, permission={"ds_c": EXCEPTION})
    with pytest.raises(SystemExit, match="exception wording"):
        M.disclosure({"ds_c": 1}, inv, led, REGISTRY)


def test_tier_c_exception_is_listed_as_an_exception_not_a_permission(tmp_path):
    """User decision 2026-12-10: btcv_cervix_organs, used under an approved exception with a recorded confirmation (not
    a permission from the data owner), reads PUBLIC_EXCEPTION; a written permission still reads PUBLIC_PERMISSION."""
    rows = DATASETS[:1] + C_ROW + [("btcv_cervix_organs", "No licence stated", "https://example.org/btcv", "C")]
    inv, led = _tables(tmp_path / "x", rows, permission={"ds_c": PERMISSION, "btcv_cervix_organs": EXCEPTION})
    reg = dict(REGISTRY, btcv_cervix_organs=_entry("btcv_cervix_organs", official="none", frac=0))
    d = M.disclosure({"ds_by": 2, "ds_c": 1, "btcv_cervix_organs": 1}, inv, led, reg)
    by_id = {r["dataset_id"]: r for r in d["datasets"]}
    assert by_id["btcv_cervix_organs"]["permission"] == M.PUBLIC_EXCEPTION
    assert by_id["ds_c"]["permission"] == M.PUBLIC_PERMISSION
    assert d["tier_c"] == ["btcv_cervix_organs", "ds_c"] and d["tier_c_noncommercial"]
    text = M.render_dataset_list(d, "t")
    assert "- `btcv_cervix_organs`: used under an approved exception (on file)." in text
    assert "- `ds_c`: written permission from the data owner (on file)." in text
    assert "`btcv_cervix_organs`: written permission" not in text
    card = M.render_card(base="Qwen/Qwen3.5-0.8B", track=3, team_name="T", params={"total": 1, "by_component": {}},
                         tied=True, trim=None, disc=d, teacher=None, generators=[], base_license="")
    for t in (text, card):          # no person, organisation, date or internal reference from the ledger
        assert not re.search(r"organi[sz]er|Lovelace|Example Lab|\b2026-\d\d-\d\d\b|docs/|the user", t), t


# User decision 2026-12-10 ('Reword the four'): the general tier C texts cover btcv_cervix_organs' approved exception
TIER_C_LEGEND = ("no licence stated, unclear terms, or terms that do not by themselves permit this use, such as no "
                 "derivatives or use only with approval; used only with the permission or approved exception listed for "
                 "it")
TIER_C_LINE = ("- {} used with the permission or approved exception listed for each in "
               "[`TRAINING_DATA.md`](TRAINING_DATA.md).")
TIER_C_REASON = ("the written permissions that we hold for tier C datasets were given for a release under a non-commercial "
                 "licence")
# What the ledger's permission texts hold and the card never shows: a person, an organisation, a date, an internal
# reference (our documents, drafts, e-mails, the user's rulings and decisions, the ledger, the confirmation).
NOT_PUBLIC = re.compile(r"organi[sz]|Lovelace|Example Lab|\b\d{4}-\d\d-\d\d\b|docs/|draft \d|e-?mail|\bthe user\b|"
                        r"user (?:ruling|decision|message)|ledger|compliance|confirmation", re.I)


def test_tier_c_general_texts_name_the_permission_or_approved_exception(tmp_path):
    """The four general tier C texts, exactly as the user worded them on 2026-12-10 (TRAINING_DATA.md heading and tier
    legend, README.md tier C line in its plural and singular forms, README.md non-commercial reason); the per-dataset
    bases stay PUBLIC_PERMISSION / PUBLIC_EXCEPTION. No person, organisation, date or internal reference appears."""
    assert M.TIERS["C"] == TIER_C_LEGEND
    assert M.TIER_C_HEADING == "## Used with permission or an approved exception (tier C)"
    rows = DATASETS[:1] + C_ROW + [("btcv_cervix_organs", "No licence stated", "https://example.org/btcv", "C")]
    inv, led = _tables(tmp_path / "x", rows, permission={"ds_c": PERMISSION, "btcv_cervix_organs": EXCEPTION})
    reg = dict(REGISTRY, btcv_cervix_organs=_entry("btcv_cervix_organs", official="none", frac=0))
    texts = []
    for counts, n, subject in (({"ds_by": 2, "ds_c": 1, "btcv_cervix_organs": 1}, 2, "The 2 tier C datasets are"),
                               ({"ds_by": 2, "btcv_cervix_organs": 1}, 1, "The tier C dataset is")):
        d = M.disclosure(counts, inv, led, reg)
        assert len(d["tier_c"]) == n and d["tier_c_noncommercial"]
        text = M.render_dataset_list(d, "t")
        card = M.render_card(base="Qwen/Qwen3.5-0.8B", track=3, team_name="T", params={"total": 1, "by_component": {}},
                             tied=True, trim=None, disc=d, teacher=None, generators=[], base_license="")
        assert f"\n{M.TIER_C_HEADING}\n" in text and "## Used with permission (tier C)" not in text
        assert f"; C = {TIER_C_LEGEND}." in text
        assert f"tier C ({TIER_C_LEGEND}): {n} dataset{'s' if n > 1 else ''}." in card
        assert TIER_C_LINE.format(subject) in card and "used with the permission listed" not in card
        assert f"- Why non-commercial: {TIER_C_REASON}, so the model is non-commercial too." in card   # no tier B here
        assert "- `btcv_cervix_organs`: used under an approved exception (on file)." in text
        texts += [text, card]
    for t in texts:
        hit = NOT_PUBLIC.search(t)
        assert hit is None, (hit.group(0), t)
        assert M.private_references(t) == []


def test_permission_basis_forms():
    # user decision 2026-12-10: the recorded confirmation of an approved exception is not a permission from the data
    # owner; it reads PUBLIC_EXCEPTION for the datasets whose wording the user confirmed, and stops the build otherwise
    assert M.permission_basis("btcv_cervix_organs", {"permission": EXCEPTION}) == M.PUBLIC_EXCEPTION
    with pytest.raises(SystemExit, match="exception wording"):
        M.permission_basis("b", {"permission": EXCEPTION})
    assert M.EXCEPTION_WORDING == {"btcv_cervix_organs"}
    # the form decides: a written permission reads PUBLIC_PERMISSION, whichever the dataset
    assert M.permission_basis("btcv_cervix_organs", {"permission": PERMISSION}) == M.PUBLIC_PERMISSION
    approval = ("Written clause-1 approval for non-academic research use from the M&Ms organizers, received by the user "
                "together with the download link on 2026-11-28 (user message: the link came with approval), in reply")
    assert M.permission_basis("m", {"permission": approval}) == M.PUBLIC_PERMISSION
    # user decision 2026-12-01: never the granting person or organisation, nor a date
    assert M.PUBLIC_PERMISSION == "written permission from the data owner (on file)"
    assert M.PUBLIC_EXCEPTION == "used under an approved exception (on file)" and "permission" not in M.PUBLIC_EXCEPTION


def _ledger_tiers() -> dict:
    return {r["dataset_id"]: r["tier"] for r in csv.DictReader(open(M.DEFAULT_LEDGER, newline=""))}


def test_real_ledger_tier_c_rows_read_their_basis_by_form():
    """Every approved tier C row of the ledger reads its public basis by the form of its permission text (user decision
    2026-12-10): btcv_cervix_organs, the only row of the approved-exception form, reads PUBLIC_EXCEPTION; every other
    row is a written permission or approval and reads PUBLIC_PERMISSION. A new row of the exception form stops the
    build until the user confirms its wording (EXCEPTION_WORDING)."""
    rows = [r for r in csv.DictReader(open(M.DEFAULT_LEDGER, newline=""))
            if r["tier"] == "C" and r["status"] == "approved"]
    basis = {r["dataset_id"]: M.permission_basis(r["dataset_id"], r) for r in rows}
    assert {d for d, b in basis.items() if b == M.PUBLIC_EXCEPTION} == {"btcv_cervix_organs"} == M.EXCEPTION_WORDING
    assert len(basis) > 1 and all(b == M.PUBLIC_PERMISSION for d, b in basis.items() if d != "btcv_cervix_organs")


def test_permission_held_by_the_user_reads_the_approved_wording_only_for_its_dataset():
    """A written permission the user holds, recorded on the user's report (docs/compliance.md section 5, RadImageNet-VQA
    exception, approved 2026-12-15): the card reads PUBLIC_PERMISSION for the dataset whose wording the user approved
    (HELD_BY_USER_WORDING); the same form for any other dataset stops the build; the form is not the _WRITTEN one."""
    held = ("Written permission from RadImageNet LLC dated 2026-12-12, countersigned (the user's report), held by the "
            "user; its text was not provided to the repository (the user's choice, 2026-12-15 05:49 CET).")
    assert M.HELD_BY_USER_WORDING == {"radimagenet_vqa_ct_mri_pathology"}
    assert not M._WRITTEN.match(held) and M._HELD.match(held)
    assert M.permission_basis("radimagenet_vqa_ct_mri_pathology", {"permission": held}) == M.PUBLIC_PERMISSION
    with pytest.raises(SystemExit, match="HELD_BY_USER_WORDING"):
        M.permission_basis("some_other_dataset", {"permission": held})
    with pytest.raises(SystemExit):   # a held form without the user's report or the date is not accepted
        M.permission_basis("radimagenet_vqa_ct_mri_pathology",
                           {"permission": "Written permission from RadImageNet LLC, held by the user"})


def test_a_permission_for_a_cc_by_nc_release_counts_as_non_commercial():
    """The card's tier C non-commercial sentence needs every tier C permission to be for a non-commercial release: the
    ledger text says 'non-commercial' or names a CC BY-NC licence for the release (RadImageNet-VQA's 'the public CC
    BY-NC-SA 4.0 weights of both tracks', 2026-12-15); a permission that says neither does not count."""
    rx = M.NONCOMMERCIAL_PERMISSION
    assert rx.search("for non-commercial research use only") and rx.search("Non-Commercial use")
    assert rx.search("(2) the public CC BY-NC-SA 4.0 weights of both tracks") and rx.search("released under CC BY-NC 4.0")
    assert not rx.search("for research use, weights released publicly") and not rx.search("CC BY 4.0 release")
    assert not rx.search("CC BY-NCX")   # a whole licence name only


def test_real_v9_lists_the_tier_c_exceptions_with_their_permission(real_rows):
    """sft/v9 holds 12 tier C datasets (2026-12-01): each is listed with its permission basis from the ledger. The pinned
    basis texts apply while the ledger keeps those rows in tier C."""
    rows = real_rows(REAL_V9)
    disc = M.disclosure(rows, shards=_real_shards())
    tiers = _ledger_tiers()
    c = {r["dataset_id"]: r for r in disc["datasets"] if r["tier"] == "C"}
    assert set(c) == {d for d in rows if tiers[d] == "C"} and c and disc["tier_c_noncommercial"]
    # user decisions 2026-12-01 and 2026-12-10: every tier C row reads the same neutral basis, except btcv_cervix_organs
    # (an approved exception, not a permission), which reads the exception phrase; no name from the ledger reaches the
    # card
    for d, r in c.items():
        assert r["permission"] == (M.PUBLIC_EXCEPTION if d == "btcv_cervix_organs" else M.PUBLIC_PERMISSION), d
    for name in ("Gerlich", "IMBA", "M&Ms organizers", "organizers", "2026-11-28"):
        assert all(name not in r["permission"] for r in c.values()), name
    assert {d for d in V9_TIER_C if tiers.get(d) == "C"} <= set(c)            # the 12 of 2026-12-01, while tier C
    for r in c.values():
        assert r["permission"] and "docs/" not in r["permission"] and "user" not in r["permission"].lower()
    text = M.render_dataset_list(disc, "t")
    assert all(f"- `{d}`: {c[d]['permission']}." in text for d in c)
    card = M.render_card(base="Qwen/Qwen3.5-0.8B", track=3, team_name="T", params={"total": 1, "by_component": {}},
                         tied=True, trim=None, disc=disc, teacher=None, generators=[], base_license="")
    n = len(c)
    assert f"tier C ({TIER_C_LEGEND}): {n} datasets" in card and f"C = {TIER_C_LEGEND}." in text
    assert TIER_C_LINE.format(f"The {n} tier C datasets are") in card and f"\n{M.TIER_C_HEADING}\n" in text
    assert f", and {TIER_C_REASON}, so the model is non-commercial too." in card


def test_real_v9pre_disclosure_has_no_blanket_sentence(real_rows):
    rows = real_rows(REAL_V9PRE)
    disc = M.disclosure(rows, shards=_real_shards())     # v9pre came from the v9 shards before their extension
    tiers = _ledger_tiers()
    assert disc["n_datasets"] == 318 and disc["by_tier"] == dict(sorted(Counter(tiers[d] for d in rows).items()))
    assert set(VERIFIER_SIX) <= set(disc["no_holdout"])
    card = M.render_card(base="b", track=3, team_name="T", params={"total": 1, "by_component": {}}, tied=True, trim=None,
                         disc=disc, teacher=None, generators=[], base_license="")
    assert "minus a held-out group split" not in card and "a held-out group split excluded" not in card
    assert f"; {len(disc['no_holdout'])} datasets have no holdout." in card and len(disc["no_holdout"]) > 1


# --- ShareAlike and copyleft: every CC BY-SA dataset, every dataset whose images are CC BY-SA material under another
# licence and every GPL dataset is named; ODC-By is attribution-only ---------------------------------------------
SA_TAIL = ("were used for training. If model weights were considered adapted material of those datasets, their "
           "ShareAlike terms would call for a CC BY-SA licence, which the non-commercial terms of other training "
           "datasets do not permit.")
SA_GPL_TAIL = ("were used for training. If model weights were considered adapted material of those datasets (for the "
               "GPL, a work based on them), their ShareAlike and copyleft terms would call for a CC BY-SA or GPL "
               "licence, which the non-commercial terms of other training datasets do not permit.")
GPL_ROW = ("ds_gpl", "GPL 3.0+ (GNU General Public License version 3 or later)",
           "https://www.gnu.org/licenses/gpl-3.0.html", "A")


def _card(disc: dict) -> str:
    return M.render_card(base="b", track=3, team_name="T", params={"total": 1, "by_component": {}}, tied=True,
                         trim=None, disc=disc, teacher=None, generators=[], base_license="")


def test_card_names_datasets_with_cc_by_sa_images_of_another_source(tmp_path, monkeypatch):
    """A dataset registered under another licence whose images are CC BY-SA material of another source
    (SHAREALIKE_IN_PART) is named in the ShareAlike line with the CC BY-SA datasets (docs/compliance.md section 5)."""
    inv, led = _tables(tmp_path / "t")
    monkeypatch.setattr(M, "SHAREALIKE_IN_PART", {"ds_custom": "the Example Decathlon",
                                                  "ds_sa": "the Example Decathlon"})
    both = M.disclosure({"ds_sa": 1, "ds_custom": 2, "ds_by": 1}, inv, led, REGISTRY)
    assert both["sharealike_only"] == ["ds_sa"] and both["sharealike_in_part"] == ["ds_custom"]   # ds_sa named once
    assert ("- ShareAlike: datasets licensed CC BY-SA (`ds_sa`) and datasets that contain CC BY-SA images of the "
            f"Example Decathlon (`ds_custom`) {SA_TAIL}") in _card(both)
    part = M.disclosure({"ds_custom": 1, "ds_by": 1}, inv, led, REGISTRY)
    assert part["sharealike_only"] == [] and part["sharealike_in_part"] == ["ds_custom"]
    assert f"- ShareAlike: datasets that contain CC BY-SA images of the Example Decathlon (`ds_custom`) {SA_TAIL}" \
        in _card(part)
    none = M.disclosure({"ds_by": 1, "ds_ncsa": 1}, inv, led, REGISTRY)
    assert none["sharealike_in_part"] == [] and "ShareAlike:" not in _card(none)
    monkeypatch.setattr(M, "SHAREALIKE_IN_PART", {})
    assert f"- ShareAlike: datasets licensed CC BY-SA (`ds_sa`) {SA_TAIL}" in _card(
        M.disclosure({"ds_sa": 1, "ds_custom": 1}, inv, led, REGISTRY))


@pytest.mark.parametrize("url,terms,family", [
    ("https://www.gnu.org/licenses/gpl-3.0.html", "", "GPL-3.0"),
    ("https://www.gnu.org/licenses/gpl-3.0.html", GPL_ROW[1], "GPL-3.0-or-later"),
    ("https://www.gnu.org/licenses/gpl-3.0.en.html", "GNU GPL, version 3 or any later version", "GPL-3.0-or-later"),
    ("https://spdx.org/licenses/GPL-3.0-or-later.html", "", "GPL-3.0-or-later"),
    ("https://www.gnu.org/licenses/lgpl-3.0.html", "", "dataset-specific terms"),
    # the OSI's current URL form (lower case, the version's dots as hyphens); its LGPL and AGPL pages are not the GPL
    ("https://opensource.org/license/gpl-3-0", "", "GPL-3.0"),
    ("https://opensource.org/license/gpl-3-0", GPL_ROW[1], "GPL-3.0-or-later"),
    ("https://opensource.org/licenses/GPL-3.0", "", "GPL-3.0"),
    ("https://opensource.org/license/lgpl-3-0", "", "dataset-specific terms"),
    ("https://opensource.org/license/agpl-v3", "", "dataset-specific terms"),
    # a GPL statement in the terms of a row whose licence URL is not the GNU GPL (word_organs: research-only applied)
    ("https://github.com/HiLab-git/WORD/blob/c5ab397/README.md", "research use only; README: GNU General Public "
     "License v3.0", "dataset-specific terms"),
])
def test_licence_family_gpl(url, terms, family):
    """The GNU GPL 3.0 is read from the ledger's licence URL, and 'or later' from the URL or the terms (PAPILA: 'GPL
    3.0+')."""
    assert M.licence_family(url, terms) == family


def test_card_names_gpl_datasets_next_to_the_sharealike_ones(tmp_path, monkeypatch):
    """A dataset whose ledger licence URL is the GNU GPL 3.0 is copyleft like CC BY-SA (PAPILA, GPL 3.0+: the user chose
    on 2026-12-02 to include it, and the docs/compliance.md section 5 bullet the user approved word for word that day
    says it is 'named next to them in the data disclosure'): the card names it in the same line, whose tail then names
    both licences ('ShareAlike and copyleft'); with GPL data alone the line is 'Copyleft'. Without a GPL dataset the
    line reads as before."""
    inv, led = _tables(tmp_path / "t", DATASETS + [GPL_ROW])
    reg = dict(REGISTRY, ds_gpl=_entry("ds_gpl"))
    monkeypatch.setattr(M, "SHAREALIKE_IN_PART", {"ds_custom": "the Example Decathlon"})
    d = M.disclosure({"ds_sa": 1, "ds_custom": 1, "ds_gpl": 2, "ds_by": 1}, inv, led, reg)
    assert d["copyleft"] == ["ds_gpl"] and d["sharealike_only"] == ["ds_sa"]
    assert d["sharealike_in_part"] == ["ds_custom"] and d["by_family"]["GPL-3.0-or-later"] == 1
    assert ("- ShareAlike and copyleft: datasets licensed CC BY-SA (`ds_sa`), datasets that contain CC BY-SA images of "
            f"the Example Decathlon (`ds_custom`) and datasets licensed GPL-3.0-or-later (`ds_gpl`) {SA_GPL_TAIL}") \
        in _card(d)
    assert "| [GPL-3.0-or-later](https://www.gnu.org/licenses/gpl-3.0.html) | A |" in M.render_dataset_list(d, "t")
    only = M.disclosure({"ds_gpl": 1, "ds_by": 1}, inv, led, reg)
    assert only["copyleft"] == ["ds_gpl"] and only["sharealike_only"] == only["sharealike_in_part"] == []
    assert ("- Copyleft: datasets licensed GPL-3.0-or-later (`ds_gpl`) were used for training. If model weights were "
            "considered a work based on those datasets, their copyleft terms would call for a GPL licence, which the "
            "non-commercial terms of other training datasets do not permit.") in _card(only)
    assert not [x for x in _card(only).splitlines() if x.startswith("- ShareAlike")]
    without = M.disclosure({"ds_sa": 1, "ds_custom": 1, "ds_by": 1}, inv, led, reg)
    assert without["copyleft"] == []
    assert ("- ShareAlike: datasets licensed CC BY-SA (`ds_sa`) and datasets that contain CC BY-SA images of the "
            f"Example Decathlon (`ds_custom`) {SA_TAIL}") in _card(without)
    assert "copyleft" not in _card(without).lower() and "GPL" not in _card(without)


ODC_ROW = ("ds_odc", "Open Data Commons Attribution License v1.0 (ODC-By 1.0)",
           "https://opendatacommons.org/licenses/by/1-0/", "A")


def test_card_reads_odc_by_as_attribution_only_like_cc_by(tmp_path):
    """ODC-By 1.0 (hygd_gon; docs/compliance.md section 5 tier A: 'other attribution-only licences such as ODC-By 1.0',
    user decision 2026-12-02) is a licence family of its own, like CC BY: tier A, counted in the licence summary and
    linked in the dataset list with its attribution, and never named as ShareAlike or copyleft. The tier A text names
    ODC-By, and does not call tier A permissive, since the CC BY-SA and GPL datasets are tier A too (named in the
    ShareAlike line)."""
    inv, led = _tables(tmp_path / "t", DATASETS + [ODC_ROW, GPL_ROW])
    reg = dict(REGISTRY, ds_odc=_entry("ds_odc"), ds_gpl=_entry("ds_gpl"))
    d = M.disclosure({"ds_odc": 2, "ds_by": 1, "ds_ncsa": 1}, inv, led, reg)
    odc = next(r for r in d["datasets"] if r["dataset_id"] == "ds_odc")
    assert odc["family"] == "ODC-By 1.0" and odc["tier"] == "A" and d["by_family"]["ODC-By 1.0"] == 1
    assert d["sharealike_only"] == d["sharealike_in_part"] == d["copyleft"] == []
    card, data_list = _card(d), M.render_dataset_list(d, "t")
    assert not [x for x in card.splitlines() if x.startswith(("- ShareAlike", "- Copyleft"))]
    assert "By licence: " in card and "ODC-By 1.0 1" in card
    assert "| [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/) | A |" in data_list
    assert "- `ds_odc`: Authors of ds_odc \\| 2024, full citation" in data_list        # its attribution text
    assert M.TIERS["A"] == "CC0, CC BY, ODC-By, MIT, Apache or similar terms that permit commercial use"
    assert f"tier A ({M.TIERS['A']}): 2 datasets" in card
    # next to a GPL dataset it stays unnamed, and the GPL dataset alone makes the line 'Copyleft'
    g = M.disclosure({"ds_odc": 1, "ds_gpl": 1}, inv, led, reg)
    assert g["copyleft"] == ["ds_gpl"] and "`ds_odc`" not in next(
        x for x in _card(g).splitlines() if x.startswith("- Copyleft: "))


# User decision 2026-12-11 ('Name OCELOT there'): the datasets under Lunit's OCELOT terms (SHAREALIKE_TERMS) are named
# in the ShareAlike line, in a sentence of their own, with the share-alike condition of those terms
OCELOT_URL = "https://lunit-io.github.io/research/ocelot_tc/"
OC_ROW = ("ds_oc", "CC BY-NC 4.0, as granted by the dataset's terms, which add a share-alike condition", OCELOT_URL,
          "B")
OC_SENTENCE = ("{} with a share-alike condition in Lunit's OCELOT terms ({}) were used for training{}: those terms "
               "license the data under CC BY-NC 4.0 on the condition that any derivative works are shared under the "
               "same licence, so if model weights were considered a derivative work of those datasets, the condition "
               "would call for CC BY-NC 4.0 rather than this model's CC BY-NC-SA 4.0.")


def _oc_sentence(ids, first: bool = False) -> str:
    named = ", ".join(f"`{d}`" for d in ids)
    return OC_SENTENCE.format("datasets", named, "") if first else OC_SENTENCE.format("Datasets", named, " as well")


def test_card_names_datasets_under_share_alike_terms_in_a_sentence_of_their_own(tmp_path):
    """A dataset whose ledger licence URL is Lunit's OCELOT terms keeps the label 'dataset-specific terms', linked to
    the terms, and the ShareAlike line names it in a sentence of its own, after the CC BY-SA and GPL datasets, with the
    condition as the terms state it (licensed CC BY-NC 4.0, derivative works shared under the same licence). Such
    datasets alone make a line labelled 'ShareAlike', and next to GPL data one labelled 'ShareAlike and copyleft';
    without them the line reads as before. The terms are matched by their URL, without case or a trailing slash."""
    inv, led = _tables(tmp_path / "t", DATASETS + [GPL_ROW, OC_ROW])
    reg = dict(REGISTRY, ds_gpl=_entry("ds_gpl"), ds_oc=_entry("ds_oc"))
    d = M.disclosure({"ds_sa": 1, "ds_gpl": 1, "ds_oc": 2, "ds_by": 1}, inv, led, reg)
    assert d["sharealike_terms"] == ["ds_oc"] and d["sharealike_only"] == ["ds_sa"] and d["copyleft"] == ["ds_gpl"]
    oc = next(r for r in d["datasets"] if r["dataset_id"] == "ds_oc")
    assert oc["family"] == oc["licence"] == "dataset-specific terms" and d["by_licence"]["dataset-specific terms"] == 1
    assert f"| [dataset-specific terms]({OCELOT_URL}) | B |" in M.render_dataset_list(d, "t")
    cards = {"all": _card(d)}
    assert (f"- ShareAlike and copyleft: datasets licensed CC BY-SA (`ds_sa`) and datasets licensed GPL-3.0-or-later "
            f"(`ds_gpl`) {SA_GPL_TAIL} {_oc_sentence(['ds_oc'])}") in cards["all"]
    cards["alone"] = _card(M.disclosure({"ds_oc": 1, "ds_by": 1}, inv, led, reg))
    assert f"- ShareAlike: {_oc_sentence(['ds_oc'], first=True)}" in cards["alone"]
    cards["gpl"] = _card(M.disclosure({"ds_gpl": 1, "ds_oc": 1}, inv, led, reg))
    assert ("- ShareAlike and copyleft: datasets licensed GPL-3.0-or-later (`ds_gpl`) were used for training. If model "
            "weights were considered a work based on those datasets, their copyleft terms would call for a GPL "
            "licence, which the non-commercial terms of other training datasets do not permit. "
            f"{_oc_sentence(['ds_oc'])}") in cards["gpl"]
    cards["sa"] = _card(M.disclosure({"ds_sa": 1, "ds_oc": 1}, inv, led, reg))
    assert f"- ShareAlike: datasets licensed CC BY-SA (`ds_sa`) {SA_TAIL} {_oc_sentence(['ds_oc'])}" in cards["sa"]
    without = _card(M.disclosure({"ds_sa": 1, "ds_gpl": 1, "ds_by": 1}, inv, led, reg))
    assert next(x for x in without.splitlines() if x.startswith("- ShareAlike")) == (
        f"- ShareAlike and copyleft: datasets licensed CC BY-SA (`ds_sa`) and datasets licensed GPL-3.0-or-later "
        f"(`ds_gpl`) {SA_GPL_TAIL}")
    assert "OCELOT" not in without and "share-alike condition" not in without
    assert M.sharealike_terms("HTTPS://lunit-io.github.io/research/ocelot_tc") == ("Lunit's OCELOT terms",
                                                                                  "CC BY-NC 4.0")
    assert M.sharealike_terms(" https://lunit-io.github.io/research/ocelot_tc/ ") is not None
    assert M.sharealike_terms("https://lunit-io.github.io/research/ocelot_dataset/") is None
    assert M.sharealike_terms("") is None
    for name, card in cards.items():                   # no person, organisation staff, date or internal reference
        hit = NOT_PUBLIC.search(card)
        assert hit is None, (name, hit.group(0))
        assert M.private_references(card) == [], name


def test_card_labels_tier_b_cc_by_with_the_stricter_reading_and_counts_it_so(tmp_path):
    """A tier B dataset whose ledger licence URL is CC BY reads 'CC BY <version> (used under research-only terms; tier
    B)' in TRAINING_DATA.md, linked to the same CC BY page, and the README's licence summary counts it under that label,
    apart from the CC BY datasets of tier A: the summary counts each label as the table shows it, so its counts add up
    to the number of datasets. Its tier, its licence family and the ShareAlike line are unchanged."""
    rows = DATASETS + [("ds_bres", "CC BY 4.0 licence field; the description restricts use to research",
                        "https://creativecommons.org/licenses/by/4.0/", "B"),
                       ("ds_bres3", "CC BY 3.0 licence field; non-commercial use only per the authors",
                        "https://creativecommons.org/licenses/by/3.0/", "B")]
    inv, led = _tables(tmp_path / "t", rows)
    reg = dict(REGISTRY, ds_bres=_entry("ds_bres"), ds_bres3=_entry("ds_bres3"))
    d = M.disclosure({"ds_by": 1, "ds_bres": 2, "ds_bres3": 1, "ds_ncsa": 1, "ds_sa": 1}, inv, led, reg)
    by = {r["dataset_id"]: r for r in d["datasets"]}
    assert (by["ds_bres"]["licence"], by["ds_bres"]["family"]) == (RESEARCH_ONLY_CC_BY_4, "CC BY 4.0")
    assert by["ds_bres3"]["licence"] == "CC BY 3.0 (used under research-only terms; tier B)"
    assert by["ds_by"]["licence"] == "CC BY 4.0" and d["by_tier"] == {"A": 2, "B": 3}
    assert d["by_licence"] == {RESEARCH_ONLY_CC_BY_4: 1, "CC BY 3.0 (used under research-only terms; tier B)": 1,
                               "CC BY 4.0": 1, "CC BY-NC-SA 4.0": 1, "CC BY-SA 4.0": 1}
    assert d["by_family"]["CC BY 4.0"] == 2 and sum(d["by_licence"].values()) == d["n_datasets"] == 5
    data = M.render_dataset_list(d, "t")
    assert f"| [{RESEARCH_ONLY_CC_BY_4}](https://creativecommons.org/licenses/by/4.0/) | B |" in data
    assert ("| [CC BY 3.0 (used under research-only terms; tier B)](https://creativecommons.org/licenses/by/3.0/) | B |"
            in data)
    assert "| [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | A |" in data
    card = _card(d)
    summary = next(x for x in card.splitlines() if x.startswith("- Licence summary by tier: "))
    assert summary.endswith(" By licence: CC BY 4.0 (used under research-only terms; tier B) 1, CC BY 3.0 (used under "
                            "research-only terms; tier B) 1, CC BY 4.0 1, CC BY-NC-SA 4.0 1, CC BY-SA 4.0 1.")
    assert "tier A (" in summary and ": 2 datasets; tier B (" in summary and ": 3 datasets." in summary
    assert next(x for x in card.splitlines() if x.startswith("- ShareAlike")) == \
        f"- ShareAlike: datasets licensed CC BY-SA (`ds_sa`) {SA_TAIL}"
    hit = NOT_PUBLIC.search(card)
    assert hit is None, hit.group(0)


# The ledger fields that state a dataset's licence (needs_human and notes discuss decisions and are not scanned).
SA_FIELDS = ("license_terms", "license_url", "license_evidence", "attribution_text")
SA_TERMS = re.compile(r"BY-SA|Attribution-ShareAlike", re.I)  # never part of 'BY-NC-SA' or 'NonCommercial-ShareAlike'
# Ledger rows that mention CC BY-SA in those fields while the ledger applies another licence, and why the card does not
# name them (reviewed 2026-12-02; the user's BY-SA list of 2026-11-27 leaves them out too). Each reason starts with the
# licence the ledger applies (its licence_family). A row may be listed while it is pending (LEDGER_STATES).
# msd_task03_liver left this table on 2026-12-02: by the user's decision of that day its LiTS scans are used under MSD's
# CC BY-SA 4.0 re-release, so the card names it with the datasets whose images are CC BY-SA material
# (SHAREALIKE_IN_PART; test_real_msd_task03_is_named_by_the_users_decision).
SA_READ_OTHERWISE = {
    "ctpelvic1k_pelvic_bones": "CC BY-NC-SA 4.0 applied; the CC BY-SA statements concern the MSD Task10 images of its "
                               "dataset 3, which it does not train on (adapter_args.sources ['clinic']: its CLINIC "
                               "training cases only)",
    "dentex_diagnosis": "CC BY-NC-SA 4.0 applied; only the HierarchicalDet README says CC BY-SA 4.0",
    "dentex_enumeration": "CC BY-NC-SA 4.0 applied; only the HierarchicalDet README says CC BY-SA 4.0",
    "dentex_quadrant": "CC BY-NC-SA 4.0 applied; only the HierarchicalDet README says CC BY-SA 4.0",
    "hthb_lung_alveolus": "CC BY 4.0 applied: the HPA's own investigators deposited the set under CC BY 4.0, the HPA's "
                          "licence today; the evidence records the HPA's former CC BY-SA 3.0 and 4.0 licences",
    "hthb_prostate_acinus": "CC BY 4.0 applied: the HPA's own investigators deposited the set under CC BY 4.0, the "
                            "HPA's licence today; the evidence records the HPA's former CC BY-SA 3.0 and 4.0 licences",
    "hthb_spleen_white_pulp": "CC BY 4.0 applied: the HPA's own investigators deposited the set under CC BY 4.0, the "
                              "HPA's licence today; the evidence records the HPA's former CC BY-SA 3.0 and 4.0 "
                              "licences",
    "hushem_head_shape": "CC BY 4.0 applied, the licence of the origin's record; only a Kaggle re-upload, which is not "
                         "used, shows CC BY-SA 4.0",
}
# Every GNU licence name, matched at the start of a word ('GPL', 'AGPL' or 'LGPL', so 'GPLv3' and 'GPL-3.0' match
# too), or 'GNU General Public' with or without 'Affero', 'Lesser' or 'Library'. The card names GNU GPL 3.0 data only
# (licence family GPL-*), so an AGPL or LGPL data licence stops the scan below until the card reads it or the row is
# classified here.
GPL_TERMS = re.compile(r"\b[AL]?GPL|GNU (?:Affero |Lesser |Library )?General Public", re.I)
# Ledger rows whose licence terms or URL mention a GNU licence while the ledger applies another licence (2026-12-02),
# with the licence applied first. A row may be listed while it is pending (LEDGER_STATES).
GPL_READ_OTHERWISE = {
    "cric_cervix_cells": "CC BY 4.0 applied; the AGPL-3.0 covers the CRIC website code, which is not used",
    "deepfluoro_hip_anatomy": "CC BY-NC 4.0 applied; the GPLv3 covers the repository's code, which is not used",
    "word_organs": "dataset-specific terms applied: the data owner's research-only statement (tier B), the stricter of "
                   "its two statements; its README also licenses the data under the GPL-3.0",
}
# The real-ledger scans run twice: on the ledger as it stands ('ledger_as_is': the scan reads the approved rows, which
# a model can be trained on) and with every pending row treated as approved ('pending_rows_stamped': the scan reads the
# pending rows too). In each, every row the scan reads that mentions the licence must be classified: named by the card
# (its licence URL, or SHAREALIKE_IN_PART) or listed with the licence the ledger applies (SA_READ_OTHERWISE,
# GPL_READ_OTHERWISE). Every classified row must be an approved or pending ledger row, and a scan that reads it requires
# it to still mention the licence and to match its entry. The scan of the ledger as it stands does not read a pending
# row, so a registration branch can classify its pending rows and pass both scans before and after the user stamps
# them; left unclassified, a pending row fails the second scan. (Until 2026-12-03 every classified row had to be
# approved, so a pending row that mentions the licence failed whether or not it was classified: the round5-sweep
# verifier's case, test_ledger_scans_accept_a_pending_row_classified_before_its_stamp.)
LEDGER_STATES = pytest.mark.parametrize("statuses", [("approved",), ("approved", "pending")],
                                        ids=["ledger_as_is", "pending_rows_stamped"])


def _ledger(path: Path) -> dict:
    return {r["dataset_id"]: r for r in csv.DictReader(open(path, newline="", encoding="utf-8"))}


def _real_ledger() -> dict:
    return _ledger(M.DEFAULT_LEDGER)


def _entry_problems(led: dict, statuses: tuple, mentions: set, table: dict, name: str, check) -> list[tuple]:
    """The entries of one classification table that fail a scan of the rows whose status is in statuses: an entry
    without an approved or pending ledger row (rejected, blocked, absent), and an entry whose row the scan reads but
    which no longer mentions the licence (mentions) or fails check (a message, '' when it holds). A pending entry that
    the scan does not read is left to the scan that does."""
    out = []
    for d in sorted(table):
        status = (led.get(d) or {}).get("status")
        if status not in ("approved", "pending"):
            out.append((name, d, f"no approved or pending ledger row (status {status})"))
        elif status in statuses:
            why = check(d) if d in mentions else "its ledger row no longer mentions the licence"
            if why:
                out.append((name, d, why))
    return out


def _sharealike_problems(led: dict, statuses: tuple, in_part: dict, read_otherwise: dict) -> list[tuple]:
    """The CC BY-SA scan of a ledger (rows by id; see LEDGER_STATES), as (kind, dataset id, detail): [] when every row
    it reads that mentions CC BY-SA ('BY-SA' or 'Attribution-ShareAlike' in any case, in its licence terms, licence URL,
    licence evidence or attribution text) is named by the card, by its licence URL (family CC BY-SA) or as a dataset
    registered under another licence whose images are CC BY-SA material (in_part), or is listed in read_otherwise with
    the licence the ledger applies, and every entry of in_part and read_otherwise holds."""
    mentions = {d for d, r in led.items() if any(SA_TERMS.search(r[k]) for k in SA_FIELDS)}
    fam = {d: M.licence_family(led[d]["license_url"], led[d]["license_terms"]) for d in mentions}

    def in_part_holds(d: str) -> str:       # a row whose own ledger texts state the CC BY-SA images of the source named
        r = led[d]
        if fam[d].startswith("CC BY-SA") or d in read_otherwise:
            return "named by its licence URL or listed in SA_READ_OTHERWISE as well"
        text = " ".join((r["license_terms"], r["license_evidence"], r["attribution_text"]))
        return "" if re.search(r"CC[- ]BY-SA 4\.0", text) and "Decathlon" in in_part[d] else \
            "its ledger texts do not state CC BY-SA 4.0 images of the Medical Segmentation Decathlon"

    def read_otherwise_holds(d: str) -> str:
        return "" if not fam[d].startswith("CC BY-SA") and read_otherwise[d].startswith(f"{fam[d]} applied") else \
            f"the reason must start with the licence the ledger applies: '{fam[d]} applied'"

    return ([("unclassified", d, fam[d]) for d in sorted(mentions) if led[d]["status"] in statuses
             and not (fam[d].startswith("CC BY-SA") or d in in_part or d in read_otherwise)]
            + _entry_problems(led, statuses, mentions, in_part, "SHAREALIKE_IN_PART", in_part_holds)
            + _entry_problems(led, statuses, mentions, read_otherwise, "SA_READ_OTHERWISE", read_otherwise_holds))


def _gpl_problems(led: dict, statuses: tuple, read_otherwise: dict) -> list[tuple]:
    """The GNU scan of a ledger (see LEDGER_STATES), as (kind, dataset id, detail): [] when every row it reads whose
    licence terms or licence URL mention a GNU licence (GPL_TERMS) is named by the card as copyleft (its ledger licence
    URL is the GNU GPL 3.0: licence family GPL-*) or is listed in read_otherwise with the licence the ledger applies,
    and every entry of read_otherwise holds."""
    mentions = {d for d, r in led.items() if GPL_TERMS.search(f"{r['license_terms']} {r['license_url']}")}
    fam = {d: M.licence_family(led[d]["license_url"], led[d]["license_terms"]) for d in mentions}

    def holds(d: str) -> str:
        return "" if not fam[d].startswith("GPL") and read_otherwise[d].startswith(f"{fam[d]} applied") else \
            f"the reason must start with the licence the ledger applies: '{fam[d]} applied'"

    return ([("unclassified", d, fam[d]) for d in sorted(mentions) if led[d]["status"] in statuses
             and not (fam[d].startswith("GPL") or d in read_otherwise)]
            + _entry_problems(led, statuses, mentions, read_otherwise, "GPL_READ_OTHERWISE", holds))


@LEDGER_STATES
def test_real_ledger_every_cc_by_sa_statement_is_named_or_read_otherwise(statuses):
    """Every row of the real ledger that the scan reads and that mentions CC BY-SA is named by the card or listed in
    SA_READ_OTHERWISE, and every entry of SHAREALIKE_IN_PART and SA_READ_OTHERWISE holds (_sharealike_problems,
    LEDGER_STATES). A new registration that mentions CC BY-SA under another licence URL fails the scan with pending rows
    treated as approved until it is classified; a classified pending row passes both scans."""
    assert _sharealike_problems(_real_ledger(), statuses, M.SHAREALIKE_IN_PART, SA_READ_OTHERWISE) == []


@LEDGER_STATES
def test_real_ledger_every_gpl_statement_is_named_or_read_otherwise(statuses):
    """Every row of the real ledger that the scan reads and whose licence terms or licence URL mention a GNU licence
    (GPL_TERMS: AGPL and LGPL too) is named by the card as copyleft or listed in GPL_READ_OTHERWISE, and every entry of
    GPL_READ_OTHERWISE holds (_gpl_problems, LEDGER_STATES). papila_diagnosis (GPL 3.0+, licence URL gnu.org; stamped
    by the user's batch docs/ledger_decisions/2026-12-02b.json) reads as GPL-3.0-or-later and is named once trained
    on."""
    led = _real_ledger()
    assert _gpl_problems(led, statuses, GPL_READ_OTHERWISE) == []
    papila = led.get("papila_diagnosis")
    if papila and papila["status"] in statuses:
        assert GPL_TERMS.search(papila["license_url"])
        assert M.licence_family(papila["license_url"], papila["license_terms"]) == "GPL-3.0-or-later"


# The sites of licence publishers: a ledger licence URL there is a licence's own page, which the card must name
# (licence_family), never as 'dataset-specific terms' (chula_parasite_egg11's https://opensource.org/license/mit, MIT,
# was until 2026-12-11).
LICENCE_SITES = re.compile(r"https?://(?:www\.)?(?:creativecommons|opensource|spdx|gnu|apache|opendatacommons)\.org/",
                           re.I)


@LEDGER_STATES
def test_real_ledger_every_licence_page_url_is_named(statuses):
    """Every row of the real ledger that the scan reads (LEDGER_STATES) and whose licence URL is a page of a licence
    publisher (LICENCE_SITES) gets a licence name from licence_family, not 'dataset-specific terms'. A new registration
    whose licence URL the matcher does not know fails the scan with pending rows treated as approved, before its stamp."""
    read = {d: r for d, r in _real_ledger().items()
            if r["status"] in statuses and LICENCE_SITES.match(r["license_url"].strip())}
    unnamed = sorted((d, r["license_url"]) for d, r in read.items()
                     if M.licence_family(r["license_url"], r["license_terms"]) == "dataset-specific terms")
    assert unnamed == []
    assert "chula_parasite_egg11" in read                                          # the scan reads chula's OSI URL


def test_real_chula_parasite_egg11_is_named_mit(tmp_path):
    """chula_parasite_egg11 (tier A, in the v9.3s training data): its ledger licence URL is the OSI's MIT page in its
    current form, https://opensource.org/license/mit, and its terms begin 'MIT License'. The card names it MIT, linked to
    that page, and counts it as MIT in its licence summary. Until 2026-12-11 licence_family knew only the OSI's former
    form (opensource.org/licenses/MIT) and labelled it 'dataset-specific terms' (found by the verifier of the rc3 Track-3
    package). The ledger row is read from the real ledger, the registry entry from the real registry."""
    r = _real_ledger()["chula_parasite_egg11"]
    assert r["status"] == "approved" and r["tier"] == "A"
    assert r["license_url"] == "https://opensource.org/license/mit" and r["license_terms"].startswith("MIT License (")
    assert M.licence_family(r["license_url"], r["license_terms"]) == M.licence_family(r["license_url"]) == "MIT"
    t = tmp_path / "t"
    t.mkdir()
    ledger, inv = t / "ledger.csv", t / "inventory.csv"
    with open(ledger, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(r))
        w.writeheader()
        w.writerow(r)
    with open(inv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["dataset_id", "name", "source_url", "attribution"])
        w.writeheader()
        w.writerow({"dataset_id": "chula_parasite_egg11", "name": r["name"], "source_url": r["source_url"],
                    "attribution": ""})
    d = M.disclosure(Counter({"chula_parasite_egg11": 3}), inv, ledger, M.load_registry(["chula_parasite_egg11"]))
    assert [x["family"] for x in d["datasets"]] == ["MIT"] and d["by_family"] == {"MIT": 1}
    assert d["by_tier"] == {"A": 1} and d["sharealike_only"] == d["sharealike_in_part"] == d["copyleft"] == []
    assert "| [MIT](https://opensource.org/license/mit) | A |" in M.render_dataset_list(d, "t")
    assert "By licence: MIT 1." in _card(d) and "dataset-specific terms" not in _card(d)


# --- the user's decisions of 2026-12-11 on the real ledger and the final packages' training data -------------------
OCELOT = tuple(f"ocelot_{kind}_{organ}" for kind in ("cell", "tissue")
               for organ in ("bladder", "endometrium", "headneck", "kidney", "prostate", "stomach"))
STRICTER_13 = ("breakhis", "cataracts_step", "cataracts_tool", "corn_pro_ccm_cells", "dmid_abnormality", "dmid_density",
               "dmid_pathology", "dsad", "kermany2018_cxr", "kermany2018_oct", "svia_sperm_impurity",
               "ut_endomri_pelvic_organs", "v7labs_kermany_lungs")
SAME_LICENCE = re.compile(r"shared under the same licen[cs]e", re.I)
REAL_V92 = Path("/home/prachh/work/mmbu/sft/v92/full.meta.jsonl")      # the v9.2 training data (frozen 2026-12-06)
REAL_V93S = Path("/home/prachh/work/mmbu/sft/v93s/full.meta.jsonl")    # the v9.3s training data (frozen 2026-12-10)


def _label(r: dict) -> str:
    return M.licence_label(r["license_url"], r["license_terms"], r["tier"])


def test_real_ocelot_rows_keep_their_label_and_state_the_share_alike_condition():
    """'Name OCELOT there' (user decision 2026-12-11), on the real ledger: the rows under Lunit's OCELOT terms
    (SHAREALIKE_TERMS) are exactly the 12 ocelot_* datasets, approved in tier B and labelled 'dataset-specific terms'.
    Their licence terms and the section 2 that their licence evidence quotes state what the card's sentence says: the
    data licensed CC BY-NC 4.0, provided that any derivative works are shared under the same licence."""
    led = _real_ledger()
    assert M.SHAREALIKE_TERMS == {"https://lunit-io.github.io/research/ocelot_tc": ("Lunit's OCELOT terms",
                                                                                   "CC BY-NC 4.0")}
    assert sorted(d for d, r in led.items() if M.sharealike_terms(r["license_url"])) == sorted(OCELOT)
    for d in OCELOT:
        r = led[d]
        assert (r["status"], r["tier"], _label(r)) == ("approved", "B", "dataset-specific terms"), d
        assert r["license_url"] == OCELOT_URL, d
        assert r["license_terms"].startswith("CC BY-NC 4.0 (Creative Commons Attribution-NonCommercial 4.0 "
                                             "International), as granted by Lunit's OCELOT Terms and Conditions"), d
        assert "derivative works 'shared under the same license' (section 2" in r["license_terms"], d
        assert ("section 2 'License' - 'The Dataset is licensed under the Creative Commons Attribution-NonCommercial "
                "4.0 International License (CC-BY-NC 4.0). This license grants Users the right to share, copy, "
                "distribute, and adapt the Dataset for non-commercial purposes, provided that appropriate credit is "
                "given to the Dataset creators and Lunit and that any derivative works are shared under the same "
                "license.'") in r["license_evidence"], d


@LEDGER_STATES
def test_real_ledger_every_same_licence_condition_is_named(statuses):
    """Every row of the real ledger that the scan reads (LEDGER_STATES) whose licence terms state that derivative works
    are 'shared under the same license', and whose licence is not one the ShareAlike line already names or one with a
    ShareAlike element (CC BY-SA, CC BY-NC-SA, GPL), is named by the line: its licence URL is one of SHAREALIKE_TERMS.
    Today these are the 12 OCELOT rows."""
    read = {d: r for d, r in _real_ledger().items() if r["status"] in statuses}
    stated = {d for d, r in read.items() if SAME_LICENCE.search(r["license_terms"])}
    fam = {d: M.licence_family(read[d]["license_url"], read[d]["license_terms"]) for d in stated}
    unnamed = sorted(d for d in stated if not ("-SA" in fam[d] or fam[d].startswith("GPL")
                                               or M.sharealike_terms(read[d]["license_url"])))
    assert unnamed == []
    assert set(OCELOT) <= stated


def test_real_ledger_tier_b_cc_by_rows_read_the_stricter_reading():
    """'Add the stricter reading' (user decision 2026-12-11), on the real ledger: the approved rows that licence_label
    relabels (tier B under a CC BY licence URL) are the 13 datasets of the v9.2 and v9.3s training data (STRICTER_13)
    and leon_ncct_stroke (approved, in neither), all under the CC BY 4.0 deed, so all read 'CC BY 4.0 (used under
    research-only terms; tier B)'. Every relabelled row, approved or pending, is tier B and states its stricter
    non-commercial or research-only reading in its licence terms (the reason it is tier B)."""
    led = _real_ledger()
    relabelled = {d: _label(r) for d, r in led.items() if r["status"] in ("approved", "pending")
                  and _label(r) != M.licence_family(r["license_url"], r["license_terms"])}
    approved = sorted(d for d in relabelled if led[d]["status"] == "approved")
    assert approved == sorted(STRICTER_13 + ("leon_ncct_stroke",))
    for d, label in relabelled.items():
        r = led[d]
        assert r["tier"] == "B" and label == f"{M.licence_family(r['license_url'])} ({M.STRICTER_READING})", d
        assert re.search(r"non-commercial|research", r["license_terms"], re.I), d
    assert {relabelled[d] for d in STRICTER_13} == {RESEARCH_ONLY_CC_BY_4}
    assert {led[d]["license_url"] for d in STRICTER_13} == {"https://creativecommons.org/licenses/by/4.0/"}


@pytest.mark.parametrize("meta,n", [(REAL_V93S, 443), (REAL_V92, 427)], ids=["v93s", "v92"])
def test_real_final_training_data_cards_state_the_decisions_of_2026_12_11(meta, n, real_rows):
    """The training data of the final packages (v9.3s: rc3_t3_08b_v93s_ascii, rc3_t2_9b_v93s_mlp) and of the fallback
    packages (v9.2), as the card states them after the user's decisions of 2026-12-11. 'Add the stricter reading':
    exactly the 13 datasets of STRICTER_13 read 'CC BY 4.0 (used under research-only terms; tier B)' in
    TRAINING_DATA.md, linked to the CC BY 4.0 deed, and the README's licence summary counts them under that label (13),
    apart from the CC BY 4.0 datasets, none of which is tier B; each count of the summary is the number of table rows
    with that label. 'Name OCELOT there': the 12 OCELOT datasets keep 'dataset-specific terms', linked to Lunit's terms,
    and the ShareAlike line ends with their sentence. No person (such as the OCELOT authors), date or internal reference
    is in the texts that the decisions change."""
    rows = real_rows(meta)
    disc = M.disclosure(rows, shards=_real_shards())
    assert disc["n_datasets"] == n and set(OCELOT) | set(STRICTER_13) <= set(rows)
    by = {r["dataset_id"]: r for r in disc["datasets"]}
    assert sorted(d for d, r in by.items() if r["licence"] != r["family"]) == sorted(STRICTER_13)
    data = M.render_dataset_list(disc, "t")
    table = {m.group(1): x for x in data.splitlines() if (m := re.match(r"\| .* \(`([a-z0-9_]+)`\) \| ", x))}
    assert len(table) == n
    for d in STRICTER_13:
        assert f"(`{d}`) | [{RESEARCH_ONLY_CC_BY_4}](https://creativecommons.org/licenses/by/4.0/) | B | " in table[d]
    for d in OCELOT:
        assert f"(`{d}`) | [dataset-specific terms]({OCELOT_URL}) | B | " in table[d]
    shown = Counter(re.match(r"\| .* \(`[a-z0-9_]+`\) \| \[(.+?)\]\(", x).group(1) for x in table.values())
    assert shown == Counter(disc["by_licence"]) and sum(shown.values()) == n
    card = _card(disc)
    summary = next(x for x in card.splitlines() if x.startswith("- Licence summary by tier: "))
    counts = summary.split(" By licence: ")[1].removesuffix(".").split(", ")
    assert counts == [f"{k} {v}" for k, v in disc["by_licence"].items()]
    assert f"{RESEARCH_ONLY_CC_BY_4} 13" in counts and f"CC BY 4.0 {shown['CC BY 4.0']}" in counts
    assert all(r["tier"] != "B" for r in disc["datasets"] if r["licence"] == "CC BY 4.0")
    assert disc["by_tier"] == dict(sorted(Counter(_ledger_tiers()[d] for d in rows).items()))
    assert disc["sharealike_terms"] == sorted(OCELOT)
    line = next(x for x in card.splitlines() if x.startswith("- ShareAlike"))
    assert line.startswith("- ShareAlike and copyleft: datasets licensed CC BY-SA (") and line.count("OCELOT") == 1
    assert line.endswith(f"{SA_GPL_TAIL} {_oc_sentence(sorted(OCELOT))}")
    authors = set(re.findall(r"\b([A-Z][a-z]+(?: [A-Z][a-z]+)?) [A-Z]{1,2}(?=[,.;])",
                             _real_ledger()["ocelot_cell_bladder"]["attribution_text"]))
    assert {"Ryu", "Valero Puche", "Pereira"} <= authors
    for t in [line, summary, RESEARCH_ONLY_CC_BY_4]:
        hit = NOT_PUBLIC.search(t)
        assert hit is None, hit.group(0)
        assert [a for a in authors if re.search(rf"\b{re.escape(a)}\b", t)] == []


# The round5-sweep verifier's scratch rows (2026-12-02): pending registrations whose licence URL is CC BY 4.0 while
# their texts mention CC BY-SA (zz_pending_sa) or the AGPL of code that is not used (zz_pending_gnu), and one registered
# under research-only terms whose CT images are CC BY-SA scans of the Medical Segmentation Decathlon (zz_pending_msd).
PENDING_ROWS = {
    "zz_pending_sa": {"license_url": "https://creativecommons.org/licenses/by/4.0/",
                      "license_terms": "CC BY 4.0 (from the owner's record)",
                      "license_evidence": "record says CC BY 4.0; an older page said CC BY-SA 4.0 and the code is "
                                          "GPL-3.0"},
    "zz_pending_gnu": {"license_url": "https://creativecommons.org/licenses/by/4.0/",
                       "license_terms": "CC BY 4.0 (from the owner record). The website code (AGPL-3.0) is not used.",
                       "license_evidence": "record says CC BY 4.0"},
    "zz_pending_msd": {"license_url": "https://example.org/terms",
                       "license_terms": "Research use only; the CT images are Medical Segmentation Decathlon scans, "
                                        "which MSD releases under CC BY-SA 4.0",
                       "license_evidence": "the challenge page; the images stay ShareAlike"},
}


def _scratch_ledger(tmp_path: Path, rows: dict) -> dict:
    """The real ledger plus the given pending rows, written to a scratch CSV with the real columns and read back as the
    real ledger is read."""
    real = list(csv.DictReader(open(M.DEFAULT_LEDGER, newline="", encoding="utf-8")))
    path = tmp_path / "ledger.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(real[0]))
        w.writeheader()
        w.writerows(real + [dict(dict.fromkeys(real[0], ""), dataset_id=d, name=f"Dataset {d}", status="pending",
                                 attribution_text="Authors", **r) for d, r in rows.items()])
    return _ledger(path)


def test_ledger_scans_accept_a_pending_row_classified_before_its_stamp(tmp_path):
    """The round5-sweep verifier's case (373a236, 2026-12-02), on a scratch copy of the real ledger with the pending
    rows of PENDING_ROWS. Unclassified, the rows pass the scan of the ledger as it stands and fail the scan with pending
    rows treated as approved, each named; classified with the licence the ledger applies (zz_pending_msd: its CC BY-SA
    images named), they pass both scans while pending and after the stamp, so a registration branch can pass ./init.sh
    before the user stamps its rows. Mutations of the tables still fail: an entry whose row was rejected or is absent
    fails both scans; an entry with a wrong reason or source, or whose row no longer mentions the licence, fails each
    scan that reads the row; and a real row taken out of its table fails both. Only what the scratch rows and the
    changed tables add to the real ledger's result is compared."""
    real, led = _real_ledger(), _scratch_ledger(tmp_path, PENDING_ROWS)
    as_is, stamped = ("approved",), ("approved", "pending")

    def sa(statuses, in_part=M.SHAREALIKE_IN_PART, other=SA_READ_OTHERWISE, ledger=led):
        base = _sharealike_problems(real, statuses, M.SHAREALIKE_IN_PART, SA_READ_OTHERWISE)
        return [p[:2] for p in _sharealike_problems(ledger, statuses, in_part, other) if p not in base]

    def gnu(statuses, other=GPL_READ_OTHERWISE, ledger=led):
        base = _gpl_problems(real, statuses, GPL_READ_OTHERWISE)
        return [p[:2] for p in _gpl_problems(ledger, statuses, other) if p not in base]

    assert sa(as_is) == gnu(as_is) == []
    assert sa(stamped) == [("unclassified", "zz_pending_msd"), ("unclassified", "zz_pending_sa")]
    assert gnu(stamped) == [("unclassified", "zz_pending_gnu")]
    in_part = dict(M.SHAREALIKE_IN_PART, zz_pending_msd="the Medical Segmentation Decathlon")
    sa_other = dict(SA_READ_OTHERWISE, zz_pending_sa="CC BY 4.0 applied; only an older page said CC BY-SA 4.0")
    gnu_other = dict(GPL_READ_OTHERWISE, zz_pending_gnu="CC BY 4.0 applied; the AGPL-3.0 covers the website code, "
                                                        "which is not used")
    approved = {d: dict(r, status="approved") if d in PENDING_ROWS else r for d, r in led.items()}
    rejected = {d: dict(r, status="rejected") if d in PENDING_ROWS else r for d, r in led.items()}
    cleared = dict(approved, zz_pending_sa=dict(approved["zz_pending_sa"], license_evidence="record says CC BY 4.0"))
    wrong = dict(sa_other, zz_pending_sa="CC BY-NC 4.0 applied; not the licence the ledger applies")
    for st in (as_is, stamped):
        assert sa(st, in_part, sa_other) == gnu(st, gnu_other) == []                         # classified while pending
        assert sa(st, in_part, sa_other, approved) == gnu(st, gnu_other, approved) == []     # and once stamped
        assert sa(st, in_part, sa_other, rejected) == [("SHAREALIKE_IN_PART", "zz_pending_msd"),
                                                       ("SA_READ_OTHERWISE", "zz_pending_sa")]
        assert gnu(st, gnu_other, rejected) == [("GPL_READ_OTHERWISE", "zz_pending_gnu")]
        assert gnu(st, dict(gnu_other, zz_absent="CC BY 4.0 applied")) == [("GPL_READ_OTHERWISE", "zz_absent")]
        assert sa(st, in_part, {d: w for d, w in sa_other.items() if d != "dentex_diagnosis"}) == \
            [("unclassified", "dentex_diagnosis")]
        assert gnu(st, {d: w for d, w in gnu_other.items() if d != "word_organs"}) == [("unclassified", "word_organs")]
        assert sa(st, in_part, wrong, approved) == [("SA_READ_OTHERWISE", "zz_pending_sa")]
        assert gnu(st, dict(gnu_other, zz_pending_gnu="CC BY-NC 4.0 applied; the code"), approved) == \
            [("GPL_READ_OTHERWISE", "zz_pending_gnu")]
        assert sa(st, in_part, sa_other, cleared) == [("SA_READ_OTHERWISE", "zz_pending_sa")]   # no longer mentions it
        assert sa(st, dict(in_part, zz_pending_msd="another archive"), sa_other, approved) == \
            [("SHAREALIKE_IN_PART", "zz_pending_msd")]
    assert sa(as_is, in_part, wrong) == [] and sa(stamped, in_part, wrong) == [("SA_READ_OTHERWISE", "zz_pending_sa")]


def test_real_msd_task03_is_named_by_the_users_decision():
    """msd_task03_liver (the LiTS scans as MSD Task03): the user's decision of 2026-12-02 keeps it and treats MSD's CC
    BY-SA 4.0 re-release as the operative licence for its LiTS scans. The LiTS owners state CC BY-NC-SA (their benchmark
    paper) and CC BY-NC-ND 4.0 (their CodaLab challenge page, not treated as binding for the MSD copy); the CT-ORG
    rejection of 2026-10-19 is not revisited, and the ledger row keeps its terms (conflicting statements, applied as CC
    BY-NC-SA 4.0, tier B). So the card names it with the datasets whose images are CC BY-SA material
    (SHAREALIKE_IN_PART), while its licence column keeps the applied CC BY-NC-SA 4.0. The decision is recorded in the
    user's batch docs/ledger_decisions/2026-12-02b.json, which the user ran: the row's notes carry its text."""
    led = _real_ledger()
    r = led["msd_task03_liver"]
    assert r["status"] == "approved" and r["tier"] == "B"
    assert M.licence_family(r["license_url"], r["license_terms"]) == "CC BY-NC-SA 4.0"
    assert "MSD states CC BY-SA 4.0" in r["license_terms"] and "'The data is licensed as CC BY-NC-SA.'" in \
        r["license_terms"]
    assert M.SHAREALIKE_IN_PART["msd_task03_liver"] == "the Medical Segmentation Decathlon"
    assert "msd_task03_liver" not in SA_READ_OTHERWISE and led["ctorg"]["status"] == "rejected"
    batch = json.loads((M.REPO / "docs" / "ledger_decisions" / "2026-12-02b.json").read_text())
    assert batch["ratify"]["ids"] == ["msd_task03_liver"] and batch["ratify"]["note"] in r["notes"]
    for part in ("MSD's CC BY-SA 4.0 re-release treated as the operative licence for these LiTS scans",
                 "'CC BY-NC-ND 4.0'", "is not treated as binding for the MSD copy",
                 "the CT-ORG rejection of 2026-10-19 is not revisited",
                 "terms unchanged (conflicting statements, applied as CC BY-NC-SA 4.0)"):
        assert part in batch["ratify"]["note"], part


GLAUCOMA = {"chaksu_glaucoma": "CC BY 4.0", "hygd_gon": "ODC-By 1.0", "keh_glaucoma": "CC0 1.0",
            "papila_diagnosis": "GPL-3.0-or-later"}


def test_real_glaucoma_rows_as_the_card_will_state_them(tmp_path):
    """The four glaucoma rows that the user's batch 2026-12-02b stamped, read from the real ledger and registry with
    their status set to approved in a copy (as a model trained on them will show them; the test held while they were
    pending as well): PAPILA (GPL 3.0+) is named as GPL-3.0-or-later in the card's copyleft line, next to the CC BY-SA
    datasets when there are any (the section 5 bullet the user approved on 2026-12-02); HYGD (ODC-By 1.0) is tier A and
    attribution-only like CC BY; Chaksu (CC BY 4.0) and KEH (CC0 1.0) are not named in that line."""
    led = _real_ledger()
    ids = sorted(GLAUCOMA) + ["msd_task02_heart"]
    off = [i for i in GLAUCOMA if (led.get(i) or {}).get("status") not in ("pending", "approved")]
    if off:
        pytest.skip(f"glaucoma rows not pending or approved on this branch: {off}")
    t = tmp_path / "t"
    t.mkdir()
    ledger, inv = t / "ledger.csv", t / "inventory.csv"
    with open(ledger, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(led[ids[0]]))
        w.writeheader()
        w.writerows(dict(led[i], status="approved") for i in ids)
    with open(inv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["dataset_id", "name", "source_url", "attribution"])
        w.writeheader()
        w.writerows({"dataset_id": i, "name": led[i]["name"], "source_url": led[i]["source_url"], "attribution": ""}
                    for i in ids)
    reg = M.load_registry(ids)
    d = M.disclosure(Counter({i: 1 for i in GLAUCOMA}), inv, ledger, reg)
    assert {r["dataset_id"]: r["family"] for r in d["datasets"]} == GLAUCOMA
    assert {r["tier"] for r in d["datasets"]} == {"A"} and d["by_tier"] == {"A": 4}
    assert d["copyleft"] == ["papila_diagnosis"] and d["sharealike_only"] == d["sharealike_in_part"] == []
    assert ("- Copyleft: datasets licensed GPL-3.0-or-later (`papila_diagnosis`) were used for training. If model "
            "weights were considered a work based on those datasets, their copyleft terms would call for a GPL "
            "licence, which the non-commercial terms of other training datasets do not permit.") in _card(d)
    assert "| [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/) | A |" in M.render_dataset_list(d, "t")
    both = M.disclosure(Counter({i: 1 for i in ids}), inv, ledger, reg)
    assert ("- ShareAlike and copyleft: datasets licensed CC BY-SA (`msd_task02_heart`) and datasets licensed "
            f"GPL-3.0-or-later (`papila_diagnosis`) {SA_GPL_TAIL}") in _card(both)


def test_ctpelvic1k_is_named_only_if_it_reads_its_msd_task10_cases():
    """CTPelvic1K's dataset 3 re-annotates MSD Task10 scans (CC BY-SA 4.0). The entry reads only the sources named in
    adapter_args.sources (the adapter refuses any other): while that is its CLINIC source alone, none of its training
    images is CC BY-SA and the card does not name it (the round5-sweep verifier, 2026-12-02). If it ever reads its MSD
    Task10 cases, SHAREALIKE_IN_PART must name it."""
    e = M.load_registry(["ctpelvic1k_pelvic_bones"])["ctpelvic1k_pelvic_bones"]
    sources = e["adapter_args"]["sources"]
    assert sources and set(sources) <= {"clinic", "msd_task10", "kits19"}, sources   # the adapter's source names
    assert ("ctpelvic1k_pelvic_bones" in M.SHAREALIKE_IN_PART) == ("msd_task10" in sources)


def test_real_v9_ctpelvic1k_shard_holds_its_clinic_cases_only():
    """v9/shards/ctpelvic1k_pelvic_bones: the 61 CLINIC training cases were sliced, the 61 MSD Task10 masks stayed
    unused, and every training example was cut from a CLINIC volume (source relpath and group of each row)."""
    shard = _real_shards() / "ctpelvic1k_pelvic_bones"
    m = json.loads((shard / "manifest.json").read_text())
    st = m["adapter_stats"]
    assert st["unused_masks:msd_task10"] == 61 and st["cases_sliced"] == st["cases:train"] == 61
    groups, n = set(), 0
    for part in sorted(shard.glob("part-*.jsonl")):
        with open(part) as f:
            for line in f:
                src = json.loads(line)["source"]
                assert src["relpath"].startswith("CTPelvic1K_dataset6_data/"), src["relpath"]
                groups.add(src["group"])
                n += 1
    assert n == m["samples"] == 2142 and groups and all(g.startswith("CLINIC_") for g in groups)


def test_real_v9_sharealike_line_names_every_cc_by_sa_dataset(real_rows):
    """sft/v9 as the v9.4 data round built it (v9 extension 6, 2026-12-15: 950,900 rows from 455 datasets; the v9.3s data
    of 2026-12-10, 875,716 rows from 443 datasets, had the same lists, and none of the 12 v9.4 entries is CC BY-SA or
    GPL): 24 CC BY-SA
    datasets (VerSe included, the Sechenov cystoscopy videos, cystoscopy_videos_lesions, new in v9.1, and the three
    PCST entries, CC BY-SA 4.0, new in v9.2), FLARE22, whose CT images are Medical Segmentation Decathlon Task07 scans
    (CC BY-SA 4.0), and MSD Task03, whose LiTS scans are used under MSD's CC BY-SA 4.0 re-release (the user's decision
    of 2026-12-02). CTPelvic1K is in v9 too, but on its CLINIC cases only, so the line does not name it. The three
    PAPILA entries are the copyleft datasets (GPL 3.0+, docs/compliance.md section 5, 2026-12-02): papila_diagnosis,
    new in v9.2, and papila_optic_cup / papila_optic_disc, new in v9.3s (none of the 16 v9.3s entries is CC BY-SA).
    The v9.2 data (2026-12-05: 849,656 rows from 427 datasets) had the same 24 CC BY-SA datasets and one GPL dataset,
    papila_diagnosis; the v9.1 data (2026-12-02: 836,312 rows from 406 datasets) had 21 CC BY-SA datasets and no GPL
    dataset. Since the user's decision of 2026-12-11 ('Name OCELOT there') the line ends with a sentence of its own on
    the 12 OCELOT datasets and the share-alike condition of Lunit's OCELOT terms."""
    rows = real_rows(REAL_V9)
    disc = M.disclosure(rows, shards=_real_shards())
    led = _real_ledger()
    by_sa = sorted(d for d in rows if M.licence_family(led[d]["license_url"]).startswith("CC BY-SA"))
    assert disc["sharealike_only"] == by_sa and len(by_sa) == 24
    assert {"verse_vertebrae", "verse_fracture_grade", "cystoscopy_videos_lesions", "isles2022", "opencell",
            "red_lesion_endoscopy", "pcst_contour_randomness", "pcst_eccentricity", "pcst_texture_scale"} <= set(by_sa)
    assert disc["sharealike_in_part"] == ["flare22", "msd_task03_liver"]
    assert disc["copyleft"] == ["papila_diagnosis", "papila_optic_cup", "papila_optic_disc"]
    assert disc["sharealike_terms"] == sorted(OCELOT)
    line = next(x for x in _card(disc).splitlines() if x.startswith("- ShareAlike and copyleft:"))
    names = ", ".join(f"`{d}`" for d in by_sa)
    assert line == (f"- ShareAlike and copyleft: datasets licensed CC BY-SA ({names}), datasets that contain CC BY-SA "
                    f"images of the Medical Segmentation Decathlon (`flare22`, `msd_task03_liver`) and datasets "
                    f"licensed GPL-3.0-or-later (`papila_diagnosis`, `papila_optic_cup`, `papila_optic_disc`) "
                    f"{SA_GPL_TAIL} {_oc_sentence(sorted(OCELOT))}")
    assert "ctpelvic1k_pelvic_bones" in rows and "ctpelvic1k" not in line


REAL_RC1B_READMES = [Path("/home/prachh/work/mmbu/release/rc1b_t3_08b/README.md"),
                     Path("/home/prachh/work/mmbu/release/rc1b_t2_9b/README.md")]


def test_real_v9pre_sharealike_line_adds_flare22_and_msd_task03(real_rows):
    """sft/v9pre, the training data of the release candidates rc1b_t3_08b and rc1b_t2_9b, which were packaged before
    the line named the datasets whose images are CC BY-SA material under another licence: their README lines name the
    18 CC BY-SA datasets of v9pre and omit FLARE22 and MSD Task03 (msd_task03_liver), the two that the line names now.
    v9pre holds no CTPelvic1K, VerSe or GPL row."""
    rows = real_rows(REAL_V9PRE)
    disc = M.disclosure(rows, shards=_real_shards())
    assert len(disc["sharealike_only"]) == 18 and disc["copyleft"] == []
    assert disc["sharealike_in_part"] == ["flare22", "msd_task03_liver"]
    assert "ctpelvic1k_pelvic_bones" not in rows and not {"verse_vertebrae", "verse_fracture_grade"} & set(rows)
    for readme in REAL_RC1B_READMES:
        if readme.is_file():
            line = next(x for x in readme.read_text().splitlines() if x.startswith("- ShareAlike: "))
            named = re.findall(r"`([a-z0-9_]+)`", line)
            assert named == disc["sharealike_only"], readme
            assert set(disc["sharealike_only"] + disc["sharealike_in_part"]) - set(named) == {"flare22",
                                                                                              "msd_task03_liver"}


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
    with pytest.raises(SystemExit, match="mmbu_eval.yaml differs .*team_name 'TODO_TEAM_NAME' there, 'T042' here"):
        S.build(exp, out, base="Qwen/Qwen3.5-0.8B", team_name="T042", card=card_inputs, text_only=True)
    with pytest.raises(SystemExit, match=r"mmbu_eval.yaml differs .*\(track 3 there, 2 here\)"):
        S.build(exp, out, base="Qwen/Qwen3.5-0.8B", overrides={"track": 2}, card=card_inputs, text_only=True)
    # a folder built before max_model_len 32,768 (the rc2 packages) needs a full rebuild, not a text-only rewrite
    y = (out / "mmbu_eval.yaml").read_text()
    (out / "mmbu_eval.yaml").write_text(y.replace("max_model_len: 32768\n", "max_model_len: 16384\n"))
    with pytest.raises(SystemExit, match=r"\(max_model_len 16384 there, 32768 here\).*full rebuild \(--force\)"):
        S.build(exp, out, base="Qwen/Qwen3.5-0.8B", card=card_inputs, text_only=True)
    (out / "mmbu_eval.yaml").write_text(y + "\n")
    with pytest.raises(SystemExit, match=r"\(same values, other text\)"):
        S.build(exp, out, base="Qwen/Qwen3.5-0.8B", card=card_inputs, text_only=True)
    (out / "mmbu_eval.yaml").write_text(y)
    with pytest.raises(SystemExit, match="FP32"):
        S.build(exp, out, base="Qwen/Qwen3.5-0.8B", cast_fp32=True, card=card_inputs, text_only=True)
    (out / "LICENSE.base-model").write_text("another licence")
    with pytest.raises(SystemExit, match="LICENSE.base-model"):
        S.build(exp, out, base="Qwen/Qwen3.5-0.8B", card=card_inputs, text_only=True)
    with pytest.raises(SystemExit, match="not a submission folder"):
        S.build(exp, tmp_path / "empty", base="Qwen/Qwen3.5-0.8B", text_only=True)
    with pytest.raises(SystemExit):
        S.main(["--export", str(exp), "--out", str(out), "--base", "b", "--text-only", "--force"])


# 2026-12-18 (user: 'yes, update the cards and re-freeze'): the card and the data list match the corrected final-form
# texts. They state dataset entries against distinct datasets, the known overlap with MMBU (brief rule 6) and where
# the answers come from.
RISK = {"ds_by": "none", "ds_cc0": "possible_source", "ds_ncsa": "nc_hidden_only", "ds_sa": "confirmed_source",
        "ds_custom": "possible_source"}


def _with_risk(inv: Path, risk: dict) -> Path:
    rows = list(csv.DictReader(open(inv, newline="")))
    cols = list(rows[0]) + ["mmbu_source_risk"]
    with open(inv, "w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        for r in rows:
            w.writerow({**r, "mmbu_source_risk": risk.get(r["dataset_id"], "none")})
    return inv


def test_disclosure_counts_sources_and_the_mmbu_overlap(card_inputs):
    rows = M.dataset_rows(card_inputs["meta"])
    d = M.disclosure(rows, card_inputs["inventory"], card_inputs["ledger"], REGISTRY)
    assert d["n_sources"] == 5 and d["mmbu_overlap"] is None       # no mmbu_source_risk column: nothing to state
    d = M.disclosure(rows, _with_risk(card_inputs["inventory"], RISK), card_inputs["ledger"], REGISTRY)
    assert d["mmbu_overlap"] == {"n": 4, "tiers_all": ["B"], "named": []}


def test_disclosure_refuses_an_unknown_mmbu_source_value(card_inputs):
    rows = M.dataset_rows(card_inputs["meta"])
    inv = _with_risk(card_inputs["inventory"], {**RISK, "ds_sa": "maybe"})
    with pytest.raises(SystemExit, match="mmbu_source_risk"):
        M.disclosure(rows, inv, card_inputs["ledger"], REGISTRY)


def test_card_and_data_list_state_entries_overlap_and_answers(card_inputs, monkeypatch):
    monkeypatch.setattr(M, "NAMED_MMBU_SOURCES", (("Example-Source", ("ds_sa",)),))
    rows = M.dataset_rows(card_inputs["meta"])
    d = M.disclosure(rows, _with_risk(card_inputs["inventory"], RISK), card_inputs["ledger"], REGISTRY)
    d["n_sources"] = 3                                             # as if two source pages held two entries each
    d["rows_per_task"] = {"metadata": 2, "ungrounded_classification": 6}
    text = _card(d)
    assert ("- Fine-tuned on 8 examples rendered from the labels and documentation of 5 dataset entries from about 3 "
            "public biomedical image datasets (larger datasets are split into entries, for example by task, organ, "
            "tissue, modality or image channel; this card and TRAINING_DATA.md count entries as datasets).") in text
    assert ("- Overlap with MMBU: by our own mapping, 4 of the 5 dataset entries are or may be source datasets of "
            "MMBU, including every tier B entry and the source named in the MMBU paper or the challenge brief "
            "(Example-Source); the per-entry mapping is available on request.") in text
    assert ("- Answers: the datasets' own labels, except that the 2 image-metadata examples take their answers from "
            "each dataset's documented properties (modality, submodality, specimen, body part, stain, medical "
            "domain), using the MMBU paper's metadata terms where it has one; rationales are fixed template "
            "sentences.") in text
    assert "public benchmark image sets (the public MMBU dev set among them)" in text
    data_list = M.render_dataset_list(d, "x")
    assert data_list.splitlines()[2].startswith("5 dataset entries from about 3 distinct datasets (larger datasets are "
                                                "split into entries, for example by task, organ, tissue, modality or "
                                                "image channel; the table lists entries), 8 training examples.")
    assert ("By our own mapping, 4 of these entries are or may be source datasets of MMBU, including every tier B "
            "entry and the source named in the MMBU paper or the challenge brief (Example-Source); the per-entry "
            "mapping is available on request.") in data_list
    assert "public benchmark image sets (the public MMBU dev set among them)" in data_list


def test_card_without_overlap_or_task_counts_keeps_the_plain_wording(card_inputs):
    rows = M.dataset_rows(card_inputs["meta"])
    d = M.disclosure(rows, card_inputs["inventory"], card_inputs["ledger"], REGISTRY)
    text = _card(d)
    assert ("- Fine-tuned on 8 examples rendered from the labels and documentation of 5 public biomedical image "
            "datasets.") in text
    assert "Overlap with MMBU" not in text and "- Answers:" not in text
    data_list = M.render_dataset_list(d, "x")
    assert data_list.splitlines()[2].startswith("5 datasets, 8 training examples.")
    assert "source datasets of MMBU" not in data_list


def test_task_rows_counts_rows_per_task(tmp_path):
    p = tmp_path / "m.jsonl"
    p.write_text("".join(json.dumps({"dataset_id": "a", "task": t}) + "\n" for t in ("metadata", "metadata", "detection")))
    assert M.task_rows([p]) == {"metadata": 2, "detection": 1}


def test_card_files_carry_the_task_counts_of_the_training_meta(tmp_path, card_inputs):
    disc = S.write_card_files(tmp_path, base="b", track=3, team_name="T", params={"total": 1, "by_component": {}},
                              tied=True, trim=None, base_licence=b"", card=card_inputs)
    assert disc["rows_per_task"] == {"x": 8}


def test_real_v94_disclosure_states_the_overlap_and_the_entry_count(real_rows):
    rows = real_rows(Path("/home/prachh/work/mmbu/sft/v94/full.meta.jsonl"))
    d = M.disclosure(rows, shards=_real_shards())
    assert d["n_datasets"] == 455 and d["n_sources"] == 255
    assert d["mmbu_overlap"] == {"n": 450, "tiers_all": ["B", "C"],
                                 "named": ["Bone-Marrow-Cytomorphology", "BBBC048"]}
