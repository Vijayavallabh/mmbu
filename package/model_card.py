"""Model card (README.md), dataset list (TRAINING_DATA.md) and licence files of a submission folder.

Licence (MMBU_PLAN.md 12.4b item 8; docs/compliance.md section 5): the released models are licensed CC BY-NC-SA 4.0.
The folder ships the CC BY-NC-SA 4.0 legal code as LICENSE (package/licenses/CC-BY-NC-SA-4.0.txt: the plain-text legal
code published at https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.txt, sha256 pinned in LEGAL_CODE_SHA256)
and keeps the base model's Apache-2.0 licence text, byte for byte, as LICENSE.base-model (Apache-2.0 section 4: a copy
of the licence goes with every redistribution of a derivative work).

The model card holds only the base model, the parameter counts, the licence and the data disclosure (compliance
section 10, until results are released): no scores, no dev-set information, no private references (local paths, tokens,
links to private Hugging Face repos: private_references). The data disclosure lists the datasets that are actually in
the training data (the `dataset_id` of every row of the training JSONL's .meta.jsonl), each with
- name and source (docs/training_data_inventory.csv), licence and tier (the licence ledger docs/license_ledger.csv: the
  licence named by its ledger URL, family and link, not our free-text notes on the terms; a tier B dataset under a CC
  BY licence URL reads 'CC BY <version> (used under research-only terms; tier B)': licence_label) and the ledger's full
  attribution text;
- its split phrase (split_phrase), derived from its registry entry (data_engine/registry/datasets/<id>.yaml), never
  from a blanket sentence: whether the source defines an official training split (split.official), what
  split.disclosure adds (the user's rulings of 2026-12-01: cross-validation folds that are all trained on, a paper's
  unpublished split, the count of images outside the published split, evaluation material that the release includes
  without marking it), the holdout
  (adapter_args.holdout_frac, core's default when unset, per part when the entry has parts; 0 = no holdout) and its unit
  (split.group_key), and the entry's training_exclude list, stated for the shard build the training data was assembled
  from (shard_manifests: a list that the build's manifest does not count was added after the build and is stated as
  NOT_APPLIED, as in the training-data inventory; without the shard build, a dataset with a list stops the build);
- for a tier C dataset (approved as an exception: written permission, or a ruling recorded in the ledger), the
  basis of its use from the form of the ledger's permission text (permission_basis: a written permission, or the
  recorded confirmation of an approved exception, which the card does not call a permission).
Only datasets whose ledger row is approved (tier A, B, or C with a stated permission) are listed; any other stops the
build. The full list goes to TRAINING_DATA.md in the same folder, which README.md links relatively. The card's licence
section names the ShareAlike and copyleft training datasets (CC BY-SA, CC BY-SA images under another licence, GPL, and
dataset-specific terms with a share-alike condition: SHAREALIKE_TERMS) with the tension they raise (_sharealike_line;
docs/compliance.md section 5).
A mixture-of-experts model (the Track-3 MoE route) gets its own base, changes and parameter text (moe_card_head; the
active count first, as P, the stored total next to it; packaging-time values marked with fill() until given); its
licence and data sections are the dense ones. A dense model's card is unchanged.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LEGAL_CODE = Path(__file__).resolve().parent / "licenses" / "CC-BY-NC-SA-4.0.txt"
LEGAL_CODE_SHA256 = "e66c269d4819aaab34b49ef5220c4ddab6756f21bb5180761a4eb8561f2b7bbd"
LICENSE_ID = "cc-by-nc-sa-4.0"            # Hugging Face licence identifier
LICENSE_URL = "https://creativecommons.org/licenses/by-nc-sa/4.0/"
BASE_LICENSE_NAME = "LICENSE.base-model"
CARD_NAME = "README.md"
DATA_LIST_NAME = "TRAINING_DATA.md"
DEFAULT_INVENTORY = REPO / "docs" / "training_data_inventory.csv"
FETCH_LISTS = REPO / "data_engine" / "fetch_lists"      # the ids files of the registry's training_exclude lists
DEFAULT_LEDGER = REPO / "docs" / "license_ledger.csv"
DEFAULT_REGISTRY = REPO / "data_engine" / "registry" / "datasets"
# Tier A (docs/compliance.md section 5): CC0, CC BY, MIT, Apache and other attribution-only licences such as ODC-By 1.0
# (the user's decision of 2026-12-02), and the ShareAlike and copyleft licences that the user's decisions of 2026-11-27
# (CC BY-SA) and 2026-12-02 (GPL-3.0-or-later) keep in tier A. All of them permit commercial use, so the text does not
# call them permissive; the card names the ShareAlike and copyleft datasets in its ShareAlike line (_sharealike_line).
# Tier C: a dataset is used under a written permission or under an approved exception (PUBLIC_EXCEPTION, e.g.
# btcv_cervix_organs), so the general tier C texts name both (user decision 2026-12-10, 'Reword the four': this legend,
# the data list's tier C heading TIER_C_HEADING, the card's tier C line and its non-commercial reason).
TIERS = {"A": "CC0, CC BY, ODC-By, MIT, Apache or similar terms that permit commercial use",
         "B": "CC BY-NC, CC BY-NC-SA, or research terms that permit model training",
         "C": "no licence stated, unclear terms, or terms that do not by themselves permit this use, such as no "
              "derivatives or use only with approval; used only with the permission or approved exception listed for "
              "it"}
TIER_C_HEADING = "## Used with permission or an approved exception (tier C)"

# ------------------------------------------------------------------------------------------------ private references
# Hugging Face repos known to be private (an offline list: add every private repo of ours), and our own namespaces:
# a link into them is private unless the repo is listed as public in PUBLIC_OWN_HF_REPOS.
PRIVATE_HF_REPOS = ("jvv7/mmbu-user",)
OWN_HF_NAMESPACES = ("jvv7",)
PUBLIC_OWN_HF_REPOS: tuple[str, ...] = ()
SECRET = re.compile(r"\bhf_[A-Za-z0-9]{20,}")
URL = re.compile(r"\b(?:https?|ftp)://[^\s<>()\[\]`'\"|]+", re.I)
FILE_URL = re.compile(r"\bfile://\S*", re.I)
# local paths outside URLs: home directories, mount points and scratch / data roots, ~/..., Windows drives
LOCAL_PATH = re.compile(r"(?<![\w.~/:-])(?:~/|/(?:home|Users|root|mnt|media|tmp|var|srv|opt|scratch|work|data|raid|"
                        r"nfs|gpfs|lustre|usr|etc|run)/)|\b[A-Za-z]:\\\\?[\w.-]")
HF_LINK = re.compile(r"(?:\bhttps?://)?(?:www\.)?\b(?:huggingface\.co|hf\.co)/(?:(?:datasets|spaces|models)/)?"
                     r"(?P<repo>[\w.-]+/[\w.-]*[\w-])", re.I)


def private_references(text: str) -> list[str]:
    """Everything in text that must not reach a public file: tokens, local paths (file:// URLs, home directories, mount
    points, ~/...), links to private Hugging Face repos (PRIVATE_HF_REPOS, or any repo in OWN_HF_NAMESPACES that is not
    in PUBLIC_OWN_HF_REPOS) and bare mentions of a known private repo id."""
    hits = [m.group(0) for m in SECRET.finditer(text)] + [m.group(0) for m in FILE_URL.finditer(text)]
    hits += [m.group(0) for m in LOCAL_PATH.finditer(URL.sub(" ", text))]
    private = {r.lower() for r in PRIVATE_HF_REPOS}
    own = {n.lower() for n in OWN_HF_NAMESPACES}
    public = {r.lower() for r in PUBLIC_OWN_HF_REPOS}
    for m in HF_LINK.finditer(text):
        repo = m.group("repo").lower()
        if repo in private or (repo.split("/")[0] in own and repo not in public):
            hits.append(m.group(0))
    for r in PRIVATE_HF_REPOS:
        hits += [m.group(0) for m in re.finditer(rf"(?<![\w.-]){re.escape(r)}(?![\w-])", text, re.I)]
    return hits


def assert_public(text: str, what: str) -> None:
    hits = private_references(text)
    if hits:
        raise ValueError(f"{what}: private reference {hits[0]!r} must not be published")


def legal_code() -> bytes:
    """The CC BY-NC-SA 4.0 legal code, verified against the pinned sha256."""
    data = LEGAL_CODE.read_bytes()
    if hashlib.sha256(data).hexdigest() != LEGAL_CODE_SHA256:
        raise SystemExit(f"{LEGAL_CODE} does not match the pinned CC BY-NC-SA 4.0 legal code (sha256)")
    return data


# ------------------------------------------------------------------------------------------------- data disclosure
def dataset_rows(meta_paths: list[Path]) -> Counter:
    """dataset_id -> number of training rows, from the training JSONL's .meta.jsonl file(s)."""
    out: Counter = Counter()
    for p in meta_paths:
        with open(p) as f:
            for line in f:
                if line.strip():
                    out[json.loads(line)["dataset_id"]] += 1
    return out


def task_rows(meta_paths: list[Path]) -> Counter:
    """task -> number of training rows, from the same .meta.jsonl file(s) (the card states the metadata rows)."""
    out: Counter = Counter()
    for p in meta_paths:
        with open(p) as f:
            for line in f:
                if line.strip():
                    out[json.loads(line).get("task", "")] += 1
    return out


# The inventory's mmbu_source_risk values (docs/compliance.md section 4). Every value but 'none' marks a known or
# possible source dataset of MMBU, which brief rule 6 asks to disclose ("including any known overlap with datasets
# contributing to MMBU").
MMBU_RISK_VALUES = ("none", "possible_source", "confirmed_source", "nc_hidden_only")
# Source datasets that the organizers' documents name (docs/mmbu_source_coverage.csv): the MMBU paper names
# Bone-Marrow-Cytomorphology, its only named source dataset; the challenge brief's Fig. 2 caption names BBBC048 as the
# image source. Each name lists the registry entries of that dataset.
NAMED_MMBU_SOURCES = (("Bone-Marrow-Cytomorphology", ("bone_marrow_cytomorphology_mll",)),
                      ("BBBC048", ("bbbc048_brightfield", "bbbc048_darkfield", "bbbc048_fluorescence")))


def _source_key(url: str) -> str:
    return " ".join((url or "").split()).rstrip("/")


def mmbu_overlap(datasets: list[dict]) -> dict | None:
    """The known overlap with MMBU (brief rule 6), from each row's inventory mmbu_source_risk: n entries are or may be
    MMBU sources; tiers_all: the tiers among B and C present in the data whose every entry is one; named: the
    NAMED_MMBU_SOURCES with an entry in the data. None when the inventory has no mmbu_source_risk (nothing to state);
    an empty or unknown value stops the build."""
    if all(r.get("mmbu_source_risk") is None for r in datasets):
        return None
    bad = sorted(r["dataset_id"] for r in datasets if r.get("mmbu_source_risk") not in MMBU_RISK_VALUES)
    if bad:
        raise SystemExit(f"inventory mmbu_source_risk is empty or not one of {MMBU_RISK_VALUES} for: {bad}")
    src = {r["dataset_id"] for r in datasets if r["mmbu_source_risk"] != "none"}
    tiers_all = [t for t in ("B", "C") if any(r["tier"] == t for r in datasets)
                 and all(r["dataset_id"] in src for r in datasets if r["tier"] == t)]
    named = [name for name, ids in NAMED_MMBU_SOURCES if any(i in src for i in ids)]
    return {"n": len(src), "tiers_all": tiers_all, "named": named}


def overlap_clause(ov: dict) -> str:
    """'including every tier B and tier C entry and the sources named in the MMBU paper or the challenge brief (...)'
    as far as it applies ('' if nothing applies)."""
    parts = []
    if ov["tiers_all"]:
        parts.append("every " + " and ".join(f"tier {t}" for t in ov["tiers_all"]) + " entry")
    if ov["named"]:
        noun = "source" if len(ov["named"]) == 1 else "sources"
        parts.append(f"the {noun} named in the MMBU paper or the challenge brief ({', '.join(ov['named'])})")
    return (", including " + " and ".join(parts)) if parts else ""


def load_registry(ids, directory: Path | None = None) -> dict[str, dict]:
    """The registry entries of these dataset ids (data_engine/registry/datasets/<id>.yaml); missing ones are left out."""
    import yaml
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    directory = Path(directory or DEFAULT_REGISTRY)
    out = {}
    for d in ids:
        p = directory / f"{d}.yaml"
        if p.is_file():
            e = yaml.load(p.read_text(), Loader=loader)
            if isinstance(e, dict) and e.get("id") == d:
                out[d] = e
    return out


# The licence pages of the Open Source Initiative and of SPDX, as a licence URL can name them: OSI's current form
# opensource.org/license/<id> (lower case, the version's dots as hyphens: chula_parasite_egg11's
# https://opensource.org/license/mit, https://opensource.org/license/apache-2-0), OSI's former form
# opensource.org/licenses/<SPDX id> (also .../licenses/mit-license[.php]) and SPDX's spdx.org/licenses/<SPDX id>.html.
_OSI_SPDX = r"(?:opensource\.org/licenses?|spdx\.org/licenses)/"


def licence_family(url: str, terms: str = "") -> str:
    """A short licence name from the ledger's licence URL (CC BY 4.0, CC0 1.0, ODC-By 1.0, GPL-3.0, MIT, Apache-2.0,
    ...); dataset-specific terms otherwise. The GNU GPL 3.0 is 'GPL-3.0-or-later' when the URL or the terms say 'or
    later' or '3.0+' (PAPILA: 'GPL 3.0+'); a GPL statement in the terms alone, under another licence URL, does not make
    a row GPL. The Open Data Commons Attribution License is 'ODC-By <version>' (hygd_gon: ODC-By 1.0), attribution-only
    like CC BY: no ShareAlike, copyleft or non-commercial condition (docs/compliance.md section 5, tier A, user decision
    2026-12-02). The other Open Data Commons licences (ODbL, which is ShareAlike, and PDDL) are not read as ODC-By.
    MIT, Apache-2.0 and the GPL 3.0 are read from the OSI's current and former URL forms and from SPDX's (_OSI_SPDX;
    until 2026-12-11 the OSI's current form opensource.org/license/mit read 'dataset-specific terms', so
    chula_parasite_egg11, MIT, was mislabelled), never from a variant's URL (MIT-0, MIT No Attribution, is another
    licence), and from terms that are nothing but the licence's name ('MIT License', 'Apache License 2.0'), never from
    terms that only begin with it."""
    u = (url or "").lower()
    m = re.search(r"creativecommons\.org/(?:licenses|publicdomain)/([a-z-]+)/(\d\.\d)", u)
    if m:
        kind, ver = m.groups()
        return f"CC0 {ver}" if kind == "zero" else f"CC {kind.upper()} {ver}"
    m = (re.search(r"opendatacommons\.org/licenses/by(?:/(\d)[.-](\d))?(?=[/?#]|$)", u)
         or re.search(r"spdx\.org/licenses/odc-by-(\d)\.(\d)\b", u))
    if m:
        return f"ODC-By {m.group(1)}.{m.group(2)}" if m.group(1) else "ODC-By"
    if re.search(rf"(?:gnu\.org/licenses/|{_OSI_SPDX})gpl-3[.-]0", u):
        later = re.search(r"3\.0\s*\+|\bor[- ](?:any[- ])?later\b", f"{u} {terms or ''}", re.I)
        return "GPL-3.0-or-later" if later else "GPL-3.0"
    if ("apache.org/licenses/license-2.0" in u or re.search(rf"{_OSI_SPDX}apache-2[.-]0(?:\.html)?(?=[/?#]|$)", u)
            or re.fullmatch(r"\s*apache(-| license )2\.0\s*", terms or "", re.I)):
        return "Apache-2.0"
    if (re.search(rf"{_OSI_SPDX}mit(?:-license)?(?:\.php|\.html)?(?=[/?#]|$)", u)
            or re.fullmatch(r"\s*mit( license)?\s*", terms or "", re.I)):
        return "MIT"
    return "dataset-specific terms"


# User decision 2026-12-11 ('Add the stricter reading'): a tier B dataset whose ledger licence URL is a CC BY licence
# (any version; not BY-NC, BY-SA or BY-ND) is in tier B only because the ledger applies a stricter non-commercial or
# research-only reading of conflicting statements (e.g. a CC BY 4.0 licence field and a research-only description). Its
# licence label keeps the licence with its version and adds that reading, e.g. 'CC BY 4.0 (used under research-only
# terms; tier B)', linked to the same CC BY page; the README's licence summary counts it under that label. In the v9.2
# and v9.3s training data these are 13 datasets: breakhis, cataracts_step, cataracts_tool, corn_pro_ccm_cells,
# dmid_abnormality, dmid_density, dmid_pathology, dsad, kermany2018_cxr, kermany2018_oct, svia_sperm_impurity,
# ut_endomri_pelvic_organs and v7labs_kermany_lungs.
STRICTER_READING = "used under research-only terms; tier B"


def licence_label(url: str, terms: str = "", tier: str = "") -> str:
    """The licence that a dataset's row of TRAINING_DATA.md shows (linked to the ledger's licence URL) and that the
    README's licence summary counts: licence_family, except that a tier B row whose licence URL is a CC BY licence of
    any version (family 'CC BY <version>') reads '<family> (STRICTER_READING)' (user decision 2026-12-11)."""
    family = licence_family(url, terms)
    if tier == "B" and re.fullmatch(r"CC BY \d\.\d", family):
        return f"{family} ({STRICTER_READING})"
    return family


# --- the split phrase, from the registry entry --------------------------------------------------------------------
NEGATED = re.compile(r"\s*(?:none|no|not|n/a)\b", re.I)          # 'none: ...', 'No official split: ...', 'none defined'
CV_KEY = re.compile(r"(?:cv|fold|cross_val|other_folds|alt$)", re.I)
SPLIT_ARGS = ("split_from", "split_map", "split_lists", "split_csv", "split_table", "split_sheets", "fold_split")
SPLIT_TEXT = {"official": "official training split",
              "none": "no official split",
              "unpublished": "no official split; the paper's split is unpublished",
              "cv_ours": "official cross-validation folds, training folds chosen by us",
              "cv_all": "official cross-validation folds, all used for training (no held-out test split)",
              "cv_all_test": "official cross-validation folds, all used for training (the official test sets are never "
                             "used)"}
UNITS = {"patient_id": "patient", "pid": "patient", "subject_id": "subject", "case_id": "case", "case_roi": "case ROI",
         "video_id": "video", "clip_id": "clip", "slide_id": "slide", "study_id": "study", "specimen_id": "specimen",
         "well_id": "well", "run_id": "run", "near_duplicate_cluster": "near-duplicate image cluster"}
NO_HOLDOUT = "no holdout"
EXCLUSION = "evaluation-overlap exclusion list applied"
# a training_exclude list that the shard build did not apply (no 'training_exclude:<ids_file>:groups' in its manifest)
NOT_APPLIED ="evaluation-overlap exclusion list added after this training data was built (not applied)"
EVAL_OVERLAP = re.compile(r"\b(?:test|testing|validation)\b|_test\b", re.I)    # what a training_exclude reason names
# split.disclosure states what the reading of split.official cannot (the user's rulings of 2026-12-01 on the
# official-split audit):
#   kind              replaces that reading: 'unpublished' (no split, and the paper's own split was never published),
#                     'cv_all' (the only official partition is a set of cross-validation folds with no held-out test
#                     split, and every fold is trained on) or 'cv_all_test' (the training data comes as official
#                     cross-validation folds, every fold is trained on, and the separate official test sets are never used)
#   outside_official  {records, unit}: labelled records that the source's published split does not cover, trained on as
#                     data without an official split (the phrase adds '+ <records> <unit> in no official split')
#   inseparable_eval  evaluation material that the trained release includes without marking it (stated in parentheses)
#   since, ruling     when and why, for people (not part of the phrase)
DISCLOSURE_KEYS = ("kind", "outside_official", "inseparable_eval", "since", "ruling")
DISCLOSURE_KINDS = ("unpublished", "cv_all", "cv_all_test")
OUTSIDE = "in no official split"


def official_test(entry: dict) -> bool:
    """Whether split.official names an official test set (a 'test' value that does not say none)."""
    off = (entry.get("split") or {}).get("official")
    return isinstance(off, dict) and "test" in off and not NEGATED.match(str(off["test"]))


def split_disclosure(entry: dict) -> dict:
    """The entry's split.disclosure ({} when absent), checked: only DISCLOSURE_KEYS; a kind of DISCLOSURE_KINDS, where
    'cv_all' needs a split.official without and 'cv_all_test' one with an official test set; outside_official exactly
    {records: <count above 0>, unit: <noun>}; inseparable_eval a non-empty text."""
    eid = entry.get("id")
    d = (entry.get("split") or {}).get("disclosure") or {}
    if not isinstance(d, dict) or set(d) - set(DISCLOSURE_KEYS):
        raise ValueError(f"{eid}: split.disclosure takes only {', '.join(DISCLOSURE_KEYS)}")
    kind = d.get("kind")
    if kind is not None and kind not in DISCLOSURE_KINDS:
        raise ValueError(f"{eid}: split.disclosure.kind must be one of {', '.join(DISCLOSURE_KINDS)}, not {kind!r}")
    if kind in ("cv_all", "cv_all_test") and (kind == "cv_all_test") != official_test(entry):
        raise ValueError(f"{eid}: split.disclosure.kind {kind}, but split.official names "
                         f"{'an' if official_test(entry) else 'no'} official test set")
    out = d.get("outside_official")
    if out is not None and not (isinstance(out, dict) and set(out) == {"records", "unit"}
                                and type(out["records"]) is int and out["records"] > 0
                                and isinstance(out["unit"], str) and out["unit"].strip()):
        raise ValueError(f"{eid}: split.disclosure.outside_official must be {{records: <count>, unit: <noun>}}")
    ev = d.get("inseparable_eval")
    if ev is not None and not (isinstance(ev, str) and ev.strip()):
        raise ValueError(f"{eid}: split.disclosure.inseparable_eval must be a non-empty text")
    return d


def source_split(entry: dict) -> str:
    """How the source splits its data: split.disclosure.kind when set (DISCLOSURE_KINDS), else read from the registry's
    split.official: 'official' (it defines a training split, and only that split or part of it is used), 'none' (no
    split; the entry's text says none / no official split), 'cv_ours' (only cross-validation folds, and we train on
    folds we chose) or, for only cross-validation folds that the adapter does not read (so every fold is trained on),
    'cv_all' ('cv_all_test' when split.official also names an official test set)."""
    kind = split_disclosure(entry).get("kind")
    if kind:
        return kind
    off = (entry.get("split") or {}).get("official")
    if off is None or isinstance(off, str):
        return "none" if not (off or "").strip() or NEGATED.match(off) else "official"
    if not isinstance(off, dict):
        raise ValueError(f"{entry.get('id')}: split.official must be a string or a mapping")
    if "train" in off:
        train = str(off["train"])
        if NEGATED.match(train):
            return "none"
        cv = any(CV_KEY.match(str(k)) for k in off)
        return "cv_ours" if cv and re.search(r"\bour\b", train, re.I) else "official"
    others = {k: str(v) for k, v in off.items() if k != "test"}
    if others and all(NEGATED.match(v) for v in others.values()):
        return "none"
    if others and all(CV_KEY.match(str(k)) for k in others):
        args = entry.get("adapter_args") or {}
        if any(k in args for k in SPLIT_ARGS):
            return "cv_ours"
        return "cv_all_test" if official_test(entry) else "cv_all"
    return "official"


def holdout_fracs(entry: dict) -> list[float]:
    """The holdout fraction of each part of the entry (adapter_args.holdout_frac, data_engine.adapters.core's default
    when unset; a part's own holdout_frac overrides it), followed by the fraction of each related source entry whose
    train / holdout side a record takes when it copies that source's image (adapter_args.source_holdout_frac, as in
    focus_fetal_heart, and the holdout_frac of each adapter_args.sources mapping, as in fetal_head_biometry). Such a
    record is held out exactly when its source holds the image out, so the entry holds units out although its own
    holdout_frac is 0 ('the units held out from a related dataset' of the 'holdout by <unit>' legend; added 2026-12-02
    in the v9.1 data round, when both entries entered the training data with holdout records in their caches)."""
    from data_engine.adapters.core import DEFAULT_HOLDOUT_FRAC
    args = entry.get("adapter_args") or {}
    base = args.get("holdout_frac", DEFAULT_HOLDOUT_FRAC)
    parts = [p for p in (args.get("parts") or []) if isinstance(p, dict)]
    fracs = [float(p.get("holdout_frac", base)) for p in parts] or [float(base)]
    if args.get("source_holdout_frac") is not None:
        fracs.append(float(args["source_holdout_frac"]))
    sources = args.get("sources")
    if isinstance(sources, dict):
        fracs += [float(s["holdout_frac"]) for _, s in sorted(sources.items())
                  if isinstance(s, dict) and s.get("holdout_frac") is not None]
    return fracs


# Entries whose split.group_key names another unit than the one that the build grouped by. arvaniti_tma_gleason: the
# release has no patient list; the build grouped by spot (TMA 111), row pair (TMA 199) or grid column (TMA 204), as the
# user confirmed on 2026-12-22 (tools/v96/AMENDMENTS.md A5, A8, A9). The registry entry is not changed for it.
HOLDOUT_UNITS = {
    "arvaniti_tma_gleason": "tissue spot, row pair or grid column, depending on the microarray (the release names no "
                            "patients)",
}


def holdout_unit(entry: dict) -> str:
    """The holdout unit: HOLDOUT_UNITS, else from split.group_key ('patient_id' -> 'patient'; a parenthesis is kept)."""
    if entry.get("id") in HOLDOUT_UNITS:
        return HOLDOUT_UNITS[entry["id"]]
    key = str((entry.get("split") or {}).get("group_key") or "group").strip()
    base, sep, rest = key.partition(" (")
    base = base.strip()
    return UNITS.get(base, base.removesuffix("_id").replace("_", " ")) + (f" ({rest}" if sep else "")


def split_phrase(entry: dict, *, applied: bool = True) -> str:
    """'<split>; <holdout>[; evaluation-overlap exclusion list applied]' for TRAINING_DATA.md and the training-data
    inventory, e.g. 'official training split; holdout by patient' or 'no official split; no holdout'. <split> is
    SPLIT_TEXT[source_split(entry)], plus '+ <records> <unit> in no official split' for split.disclosure.outside_official
    ('<records> <unit> in no official split' alone when no official split is used at all) and, in parentheses, the
    evaluation material of split.disclosure.inseparable_eval. A training_exclude list ends the phrase with EXCLUSION, or
    with NOT_APPLIED when applied is False (the shard build did not apply it: build_split_phrase). Evaluation-only
    entries (role msv_ood) are never trained on and have no phrase."""
    if entry.get("role", "train") != "train":
        raise ValueError(f"{entry.get('id')}: role {entry.get('role')!r} is evaluation-only and has no training split")
    fracs = holdout_fracs(entry)
    if all(f >= 1 for f in fracs):
        raise ValueError(f"{entry.get('id')}: holdout_frac {fracs} holds every unit out, yet the entry has training rows")
    d = split_disclosure(entry)
    kind = source_split(entry)
    text = SPLIT_TEXT[kind]
    out = d.get("outside_official")
    if out:
        n = f"{out['records']:,} {' '.join(out['unit'].split())} {OUTSIDE}"
        text = n if kind == "none" else f"{text} + {n}"
    if d.get("inseparable_eval"):
        text += f" ({' '.join(d['inseparable_eval'].split())})"
    parts = [text, NO_HOLDOUT if all(f == 0 for f in fracs) else f"holdout by {holdout_unit(entry)}"]
    te = entry.get("training_exclude")
    if te:
        if not EVAL_OVERLAP.search(str(te.get("reason", ""))):
            raise ValueError(f"{entry.get('id')}: training_exclude without a test-overlap reason; the card describes "
                             "these lists as evaluation-overlap lists")
        parts.append(EXCLUSION if applied else NOT_APPLIED)
    return "; ".join(parts)


# --- the shard build the training data was assembled from ---------------------------------------------------------
def shard_manifests(shards: Path) -> dict[str, dict]:
    """dataset_id -> manifest.json of a shard build (one directory per dataset, as data_engine.build_shards writes them,
    e.g. <work>/v9/shards). Manifests without samples are left out, as the training-data inventory leaves them out."""
    if not Path(shards).is_dir():
        raise SystemExit(f"shard build {shards}: not a directory")
    out = {}
    for d in sorted(Path(shards).iterdir()):
        mf = d / "manifest.json"
        if mf.is_file():
            m = json.loads(mf.read_text())
            if m.get("samples"):
                out[m["dataset_id"]] = m
    return out


def exclusion_applied(entry: dict, manifest: dict) -> bool:
    """Whether the shard build of `manifest` applied the entry's training_exclude list: build_shards.apply_exclusions
    counts every list it applies in the manifest's adapter_stats as 'training_exclude:<ids_file>:groups' (0 when no
    group matched). A list added to the registry after the build is not counted there. False for an entry without a
    list. Limit: the count shows that the list was applied, not that the list has not grown since."""
    te = entry.get("training_exclude")
    return bool(te) and f"training_exclude:{Path(te['ids_file']).name}:groups" in (manifest.get("adapter_stats") or {})


def exclusion_empty(entry: dict) -> bool:
    """Whether the entry's training_exclude list names no unit (uaal_clinical_landmarks: the comparison with the earlier
    versions found nothing to leave out). Such a list removed nothing, so the card does not count its dataset among
    those from which units were removed. A list that is not in FETCH_LISTS counts as not empty."""
    te = entry.get("training_exclude")
    f = FETCH_LISTS / Path(te["ids_file"]).name if te else None
    return f is not None and f.is_file() and json.loads(f.read_text()).get("ids") == []


def build_split_phrase(entry: dict, manifest: dict) -> str:
    """The split phrase of the entry for the shard build of `manifest`: a training_exclude list that the build did not
    apply is stated as NOT_APPLIED. The training-data inventory (tools/training_inventory.py) and the model card
    (disclosure with the shard build) both state it so."""
    return split_phrase(entry, applied=exclusion_applied(entry, manifest))


# --- tier C: the permission basis, from the ledger ------------------------------------------------------------------
_WRITTEN = re.compile(r"(?P<what>Written (?:permission|[\w-]+ approval(?: for [\w -]+?)?)) from (?P<who>.+?), "
                      r"received by the user\b[^.]*?\bon (?P<date>\d{4}-\d{2}-\d{2})")
_CONFIRMED = re.compile(r"User-approved exception to the tier-C 'unclear terms' rule\b.*?\bwith the "
                        r"(?P<who>[\w -]+?)' confirmation\b.*?\bon (?P<date>\d{4}-\d{2}-\d{2})")
# A written permission the user holds and reported, its text not provided to the repository (recorded on the user's
# report, docs/compliance.md section 5). The card reads PUBLIC_PERMISSION for it only for the datasets in
# HELD_BY_USER_WORDING, whose card wording the user approved; another dataset of that form stops the build.
_HELD = re.compile(r"(?P<what>Written permission) from (?P<who>.+?) dated (?P<date>\d{4}-\d{2}-\d{2}), countersigned "
                   r"\(the user's report\), held by the user\b")
# User approval of docs/compliance.md section 5 'RadImageNet-VQA exception' (2026-12-15 11:26 CET): "The model card reads
# 'written permission from the data owner (on file)', where 'on file' means held by the user."
HELD_BY_USER_WORDING = frozenset({"radimagenet_vqa_ct_mri_pathology"})
# A tier C permission is for a non-commercial release when its ledger text says 'non-commercial' or names a CC BY-NC
# licence for the release (e.g. RadImageNet-VQA's 'the public CC BY-NC-SA 4.0 weights of both tracks', 2026-12-15); the
# card's tier C non-commercial sentence needs every tier C permission to say so.
NONCOMMERCIAL_PERMISSION = re.compile(r"non-commercial|\bCC BY-NC\b", re.I)


PUBLIC_PERMISSION = "written permission from the data owner (on file)"
# User decision 2026-12-10: an approved exception to the tier-C 'unclear terms' rule with a recorded confirmation
# (_CONFIRMED) is not a permission from the data owner, so the card does not call it one. The user confirmed this
# wording for the datasets in EXCEPTION_WORDING; another dataset of that form stops the build until the user confirms
# the wording for it too.
PUBLIC_EXCEPTION = "used under an approved exception (on file)"
EXCEPTION_WORDING = frozenset({"btcv_cervix_organs"})


def permission_basis(dataset_id: str, ledger_row: dict) -> str:
    """The public one-line basis of a tier C dataset's use, by the form of the ledger's permission text:
    - a written permission or approval (_WRITTEN) reads PUBLIC_PERMISSION (user decision 2026-12-01);
    - the recorded confirmation of an approved exception (_CONFIRMED) reads PUBLIC_EXCEPTION (user decision 2026-12-10)
      for a dataset in EXCEPTION_WORDING; any other dataset of that form stops the build.
    Neither phrase names the people or organisations that granted a permission or confirmed an exception, nor dates or
    our internal references (user decision 2026-12-01); the ledger's permission text keeps who, what and when. Any
    other form stops the build, so that a human checks it."""
    text = " ".join((ledger_row.get("permission") or "").split())
    if _WRITTEN.match(text):
        return PUBLIC_PERMISSION
    if _HELD.match(text):
        if dataset_id in HELD_BY_USER_WORDING:
            return PUBLIC_PERMISSION
        raise SystemExit(f"{dataset_id}: tier C under a written permission held by the user, but the user has not "
                         f"approved the card's wording {PUBLIC_PERMISSION!r} for it (package.model_card."
                         f"HELD_BY_USER_WORDING)")
    if _CONFIRMED.match(text):
        if dataset_id in EXCEPTION_WORDING:
            return PUBLIC_EXCEPTION
        raise SystemExit(f"{dataset_id}: tier C under an approved exception, but the user has not confirmed the card's "
                         f"exception wording {PUBLIC_EXCEPTION!r} for it (package.model_card.EXCEPTION_WORDING)")
    raise SystemExit(f"{dataset_id}: tier C, but the ledger's permission text states no written permission or "
                     f"recorded confirmation in a form the card can state: {text[:200]!r}")


# --- ShareAlike and copyleft (docs/compliance.md section 5: the user's decisions of 2026-11-27 and 2026-12-02) --------
# The card's ShareAlike line names every training dataset whose ledger licence URL is CC BY-SA, the datasets below, and
# every training dataset whose ledger licence URL is the GNU GPL 3.0 (licence family GPL-*: copyleft like ShareAlike,
# e.g. papila_diagnosis, GPL 3.0+). The datasets below are registered under another licence (the one their ledger row
# applies), but the images they train on are CC BY-SA material of the source named, as their ledger texts state (dataset
# id -> that source, as the card names it):
# - flare22 (research-only terms applied): its CT images are Medical Segmentation Decathlon (MSD) Task07 scans, which
#   MSD releases under CC BY-SA 4.0.
# - msd_task03_liver (CC BY-NC-SA 4.0 applied, tier B): its LiTS scans are used under MSD's CC BY-SA 4.0 re-release, the
#   operative licence for them by the user's decision of 2026-12-02. The LiTS owners state CC BY-NC-SA (their benchmark
#   paper) and CC BY-NC-ND 4.0 (their CodaLab challenge page, not treated as binding for the MSD copy); the ledger row
#   keeps its terms, and the CT-ORG rejection of 2026-10-19 is not revisited.
# tests/test_model_card.py checks every approved ledger row that mentions CC BY-SA or a GNU licence against these rules,
# and every pending row as if it were approved (a pending row may be listed here before its stamp).
# Not listed: ctpelvic1k_pelvic_bones (CC BY-NC-SA 4.0). Its dataset 3 re-annotates MSD Task10 scans (CC BY-SA 4.0), but
# the entry reads only its CLINIC source (adapter_args.sources; the v9 shard records the 61 MSD Task10 masks as unused),
# so none of its training images is CC BY-SA. It belongs here as soon as it reads those cases (the test checks the
# registry).
SHAREALIKE_IN_PART = {
    "flare22": "the Medical Segmentation Decathlon",                   # MSD Task07 scans
    "msd_task03_liver": "the Medical Segmentation Decathlon",          # MSD's CC BY-SA 4.0 re-release of the LiTS scans
}
# Dataset-specific terms with a share-alike condition, which the ShareAlike line names in a sentence of their own (user
# decision 2026-12-11, 'Name OCELOT there'): the ledger licence URL of such terms -> how the card names the terms and
# the licence they grant, under which derivative works are to be shared. Their datasets keep the licence label
# 'dataset-specific terms', linked to the terms.
# - Lunit's OCELOT Terms and Conditions, the licence URL of the 12 ocelot_* datasets (kept by the user's decision of
#   2026-12-03, which treats the condition like the ShareAlike tension of 2026-11-27). Their section 2, as the ledger's
#   licence evidence quotes it: 'The Dataset is licensed under the Creative Commons Attribution-NonCommercial 4.0
#   International License (CC-BY-NC 4.0). This license grants Users the right to share, copy, distribute, and adapt the
#   Dataset for non-commercial purposes, provided that appropriate credit is given to the Dataset creators and Lunit and
#   that any derivative works are shared under the same license.' (The credit and the citation the terms ask for are in
#   the ledger's attribution text, which TRAINING_DATA.md lists.)
SHAREALIKE_TERMS = {
    "https://lunit-io.github.io/research/ocelot_tc": ("Lunit's OCELOT terms", "CC BY-NC 4.0"),
}


def sharealike_terms(url: str) -> tuple[str, str] | None:
    """(how the card names the terms, the licence they grant) when a ledger licence URL is one of SHAREALIKE_TERMS
    (compared without surrounding space, case or a trailing slash); None otherwise."""
    return SHAREALIKE_TERMS.get((url or "").strip().rstrip("/").lower())


# WORD (word_organs): its README licenses the data under GPL-3.0 and, in the same place, limits them to academic research; the ledger applies the stricter reading (research-only, tier B), so
# by its licence label it is not among the GPL data. The card names it next to them only with the user's recorded decision (word_decision; package.submission --word-licence).
WORD = "word_organs"
WORD_TEXT = f"one dataset whose page names GPL-3.0 and also limits the data to research (`{WORD}`)"


def word_decision(doc) -> dict:
    """The user's decision to name WORD in the item on ShareAlike and copyleft licences: {"approved": true, "at": time with its zone, "words": the user's words}; anything else stops."""
    from datetime import datetime
    try:
        at = datetime.fromisoformat(doc["at"])
        ok = doc["approved"] is True and isinstance(doc["words"], str) and len(doc["words"].strip()) >= 2 and at.tzinfo is not None and at <= datetime.now().astimezone()
    except (KeyError, TypeError, ValueError):
        ok = False
    if not ok:
        raise SystemExit("--word-licence needs approved: true, at (with its zone, not in the future) and the user's words")
    return doc


def disclosure(rows_per_dataset: Counter, inventory: Path = DEFAULT_INVENTORY, ledger: Path = DEFAULT_LEDGER,
               registry: dict | Path | None = None, shards: dict | Path | None = None) -> dict:
    """The data disclosure of one model: per dataset its name, licence (family: licence_family; licence: the label the
    card shows, licence_label), tier, source, split phrase, permission (tier C) and attribution, and the summaries by
    tier, licence (by_family; by_licence, which the card states), split and holdout. registry: entries by id, or the
    registry directory (default data_engine/registry/datasets). shards: the shard build the training data was
    assembled from (its directory, or its manifests by dataset id: shard_manifests); every dataset must have a manifest
    with samples there, and each split phrase is stated for that build (build_split_phrase: an exclusion list the build
    did not apply reads NOT_APPLIED, as in the training-data inventory). Without it, a dataset whose registry entry has
    a training_exclude list stops the build, because the card cannot tell whether the list was applied. Every dataset
    must be in the inventory, the ledger and the registry with an approved ledger row of tier A, B or C (C with a
    permission basis)."""
    inv = {r["dataset_id"]: r for r in csv.DictReader(open(inventory, newline=""))}
    led = {r["dataset_id"]: r for r in csv.DictReader(open(ledger, newline=""))}
    reg = registry if isinstance(registry, dict) else load_registry(rows_per_dataset, registry)
    missing = sorted(d for d in rows_per_dataset if d not in inv or d not in led or d not in reg)
    if missing:
        raise SystemExit(f"datasets missing from the inventory, the ledger or the registry: {missing}")
    bad = sorted(d for d in rows_per_dataset if led[d].get("status") != "approved" or led[d].get("tier") not in TIERS)
    if bad:
        raise SystemExit(f"datasets without an approved ledger row (tier A, B, or C with permission): {bad}")
    manifests = shards if shards is None or isinstance(shards, dict) else shard_manifests(shards)
    if manifests is None:
        with_list = sorted(d for d in rows_per_dataset if reg[d].get("training_exclude"))
        if with_list:
            raise SystemExit(f"datasets with an evaluation-overlap exclusion list (registry training_exclude): "
                             f"{with_list}; give the shard build the training data was assembled from (shards, "
                             "package.submission --shards), so that the card states whether the build applied each "
                             "list")
    else:
        absent = sorted(d for d in rows_per_dataset if not (manifests.get(d) or {}).get("samples"))
        if absent:
            raise SystemExit(f"datasets of the training data without a manifest with samples in the shard build "
                             f"{shards if not isinstance(shards, dict) else '(manifests given)'}: {absent}")
    datasets = []
    for d in sorted(rows_per_dataset):
        i, l, e = inv[d], led[d], reg[d]
        sd = split_disclosure(e)
        listed = bool(e.get("training_exclude"))
        applied = manifests is None or exclusion_applied(e, manifests[d])
        row = {"dataset_id": d, "name": i.get("name") or l.get("name") or d, "licence_url": l.get("license_url", ""),
               "family": licence_family(l.get("license_url", ""), l.get("license_terms", "")),
               "licence": licence_label(l.get("license_url", ""), l.get("license_terms", ""), l["tier"]),
               "tier": l["tier"], "source": i.get("source_url") or l.get("source_url", ""),
               "split": split_phrase(e, applied=applied), "source_split": source_split(e),
               "outside": bool(sd.get("outside_official")), "inseparable": bool(sd.get("inseparable_eval")),
               "holdout": not all(f == 0 for f in holdout_fracs(e)),
               "excluded": listed and applied and not exclusion_empty(e),
               "not_applied": listed and not applied,
               "permission": permission_basis(d, l) if l["tier"] == "C" else "",
               "permission_noncommercial": bool(NONCOMMERCIAL_PERMISSION.search(l.get("permission") or "")),
               "mmbu_source_risk": i.get("mmbu_source_risk"),
               "attribution": l.get("attribution_text") or i.get("attribution", ""), "rows": rows_per_dataset[d],
               "generator": l.get("generator") or ""}
        for k in ("name", "licence_url", "source", "attribution", "permission"):
            assert_public(row[k], f"{d} {k}")
        datasets.append(row)
    tier_c = [r for r in datasets if r["tier"] == "C"]
    return {"datasets": datasets, "n_datasets": len(datasets), "n_rows": sum(rows_per_dataset.values()),
            "n_sources": len({_source_key(r["source"]) for r in datasets}),
            "mmbu_overlap": mmbu_overlap(datasets),
            "by_tier": dict(sorted(Counter(r["tier"] for r in datasets).items())),
            "by_family": dict(Counter(r["family"] for r in datasets).most_common()),
            "by_licence": dict(Counter(r["licence"] for r in datasets).most_common()),
            "by_split": dict(Counter(r["source_split"] for r in datasets)),
            "outside": [r["dataset_id"] for r in datasets if r["outside"]],
            "inseparable": [r["dataset_id"] for r in datasets if r["inseparable"]],
            "n_holdout": sum(r["holdout"] for r in datasets),
            "no_holdout": [r["dataset_id"] for r in datasets if not r["holdout"]],
            "n_excluded": sum(r["excluded"] for r in datasets),
            "not_applied": [r["dataset_id"] for r in datasets if r["not_applied"]],
            "tier_c": [r["dataset_id"] for r in tier_c],
            "tier_c_noncommercial": bool(tier_c) and all(r["permission_noncommercial"] for r in tier_c),
            "sharealike_only": [r["dataset_id"] for r in datasets if r["family"].startswith("CC BY-SA")],
            "sharealike_in_part": [r["dataset_id"] for r in datasets if r["dataset_id"] in SHAREALIKE_IN_PART
                                   and not r["family"].startswith("CC BY-SA")],
            "copyleft": [r["dataset_id"] for r in datasets if r["family"].startswith("GPL")],
            "sharealike_terms": [r["dataset_id"] for r in datasets if sharealike_terms(r["licence_url"])]}


# --- X3 and U: wording for readers outside the team (text check of 2026-12-23) -----------------------------------------
# The ledger, the inventory and the registry keep their texts as they were approved; only what a reader sees changes, and only for a
# model with fewer experts per token than its base (package.submission.write_card_files): X2's and rc5's texts are frozen. Each pair
# is (text of the record, text for readers); a record that holds neither stops the build.
READER_NAMES = {
    # 6 of the 15 main classes are nevus subtypes; they hold 9,952 of the 12,345 images (registry needs_human (2)): most images, not most classes
    "derm12345_main_class": ("(the plan's fallback: the main classes are nevus subtypes)", "(most images belong to main classes that are nevus subtypes)"),
    # the archive marks no image's set (registry split.review), so "the paper's training part only" cannot be said
    "bbbc041_malaria": ("(the release paper's training part only)", "(the archive's own training list only)"),
}
READER_SPLITS = {
    "bbbc041_malaria": ("the archive does not mark the paper's time-course holdout, so its own training list was taken as the paper's "
                        "training part;",
                        "images of the paper's time-course holdout may be among the training images, because the archive does not mark "
                        "that holdout; the archive's own training list was taken as the paper's training part;"),
}
# data_engine.harness_view.ViewConfig (max_side 512, native_prob 0, jpeg_prob 0.85) and v9.6a's shards: the longest stored side of its
# 962,509 images is 512, 818,605 of them were encoded as JPEG, the others as PNG. Crops and tiles: the registry's adapter_args.
IMAGES_TEXT = ("before training, images were resized to at most 512 pixels on the longest side, re-encoded (most of them as JPEG) and in "
               "some cases cropped or cut into tiles")


def reader_row(row: dict) -> dict:
    """A dataset's row (dataset_id or id, name, split) with READER_NAMES and READER_SPLITS applied; applying it twice changes nothing."""
    row, d = dict(row), row.get("dataset_id") or row["id"]
    for key, table in (("name", READER_NAMES), ("split", READER_SPLITS)):
        if d in table:
            old, new = table[d]
            if row[key].count(old) + row[key].count(new) != 1:
                raise SystemExit(f"{d}: its {key} holds neither {old!r} nor the text for readers once: {row[key]!r}")
            row[key] = row[key].replace(old, new)
    return row


def reader_fixes(disc: dict, doc: dict) -> dict:
    """The disclosure with the corrections that a file brings for readers (package.submission --reader-fixes): attributions with working notes of ours, a name or a split phrase that says something
    else than what we used. {"entries": {dataset id: {"name" | "split" | "attribution": {"old": the whole text of today, "new": the whole text for readers}}}, "sections": [complete sections for
    the end of TRAINING_DATA.md]}. As with READER_NAMES the ledger, the inventory and the registry keep their texts, and a record that holds neither text stops the build. So does an entry
    that is not in the training data."""
    rows, left = [dict(r) for r in disc["datasets"]], {d: set(x) for d, x in doc["entries"].items()}
    for row in rows:
        for key in sorted(left.pop(row["dataset_id"], ())):
            fix = doc["entries"][row["dataset_id"]][key]
            if key not in ("name", "split", "attribution"):
                raise SystemExit(f"--reader-fixes: {row['dataset_id']}: {key} is not a text of the list that may be corrected")
            if set(fix) != {"old", "new"} or not fix["new"].strip() or _cell(row[key]) not in (fix["old"], fix["new"]) or _cell(fix["new"]) != fix["new"]:
                raise SystemExit(f"--reader-fixes: {row['dataset_id']}: its {key} is not the text that the file corrects: {_cell(row[key])[:120]!r}")
            assert_public(fix["new"], f"{row['dataset_id']} {key}")
            row[key] = fix["new"]
    if left:
        raise SystemExit(f"--reader-fixes: not in the training data: {sorted(left)}")
    for s in doc.get("sections") or []:
        assert_public(s, "a section of --reader-fixes")
        if not re.match(r"## \S", s):
            raise SystemExit(f"--reader-fixes: a section without a heading: {s[:80]!r}")
    return {**disc, "datasets": rows, "sections": [s.strip("\n") for s in doc.get("sections") or []]}


def label_makers_sentence(disc: dict) -> str:
    """That some datasets' own labels come from a model or from text mining, by the ledger's generator column; '' without such data."""
    said = " ".join(r["generator"] for r in disc["datasets"])
    how = [what for rx, what in ((r"segment", "segmentation models"), (r"text-mined|label mining", "text mining")) if re.search(rx, said, re.I)]
    return f"Some datasets' own labels were made or pre-made by {' or '.join(how)}, as their papers describe." if how else ""


def reader_texts(disc: dict) -> dict:
    """The disclosure as X3's and U's texts state it: reader_row for every dataset, and two sentences that render_card and
    render_dataset_list add when they are there."""
    return {**disc, "datasets": [reader_row(r) for r in disc["datasets"]], "label_makers": label_makers_sentence(disc), "images": IMAGES_TEXT}


def _cell(s: str) -> str:
    return " ".join(str(s).split()).replace("|", "\\|")


def _default_share() -> str:
    from data_engine.adapters.core import DEFAULT_HOLDOUT_FRAC
    return f"{DEFAULT_HOLDOUT_FRAC:.0%}"


DEDUP_TEXT = ("every training image was hash-matched against public benchmark image sets (the public MMBU dev set "
              "among them) and against official validation or test images of several training datasets, and a match "
              "removed its whole unit")
ENTRIES_NOTE = "larger datasets are split into entries, for example by task, organ, tissue, modality or image channel"
OVERLAP_TAIL = "the per-entry mapping is available on request"
META_FIELDS = "modality, submodality, specimen, body part, stain, medical domain"


def entries_phrase(disc: dict) -> str:
    """'455 dataset entries from about 255 public biomedical image datasets' when entries share a source (the card and
    the data list count entries as datasets), else 'N public biomedical image datasets'."""
    n, s = disc["n_datasets"], disc.get("n_sources") or disc["n_datasets"]
    if s < n:
        return f"{n} dataset entries from about {s} public biomedical image datasets"
    return f"{n} public biomedical image datasets"
OVERLAP_UNITS = "units that overlap, or probably overlap, official validation or test material"
# The lists hold known or probable overlaps, not every overlap (user decision 2026-12-22: "disclose ISIC 2017")
EXCLUSION_TEXT = ("units on a list of known or probable overlaps with official validation or test material of this or "
                  "another dataset were removed before training")
NOT_APPLIED_HELP = (f"the dataset's list of {OVERLAP_UNITS} of this or another dataset was made after this model's "
                    "training data was built, so it was not applied to that data")
SPLIT_HELP = {
    "official": "the source defines a training split, and only that split (or part of it) was trained on",
    "none": "the source defines no split",
    "unpublished": "the source defines no split, and the split its paper used was never published",
    "cv_ours": "the source defines only cross-validation folds; we trained on some folds and never on the others",
    "cv_all": "the source defines only cross-validation folds and no held-out test split; every fold was trained on",
    "cv_all_test": "the source's training data comes as cross-validation folds, every fold was trained on, and the "
                   "source's separate official test sets were never used"}
OUTSIDE_HELP = (f"'+ <n> <unit> {OUTSIDE}' (or '<n> <unit> {OUTSIDE}' alone): labelled images that the source's "
                "published split does not list; they were trained on as data without an official split")
INSEPARABLE_HELP = ("a parenthesis after the split names evaluation material that the release includes without marking "
                    "it (for example a paper's validation scans inside the released training folder); it could not be "
                    "left out and was trained on")


# Official training sets that hold images which other datasets use for evaluation, as the user approved the disclosure on
# 2026-12-22 (registry-v1 2013c30; evidence and wording: release/text_pass_20261222/CHANGES.md under /home/prachh/work/mmbu,
# e.g. at least 257 trained images of isic2018_task1_2 and 4 of isic2019 are ISIC 2017 validation or test images). Each
# clause stands only if its data is in the training data.
ISIC2017_HOSTS = ("isic2018_task1_2", "isic2019")


def cross_use_sentence(disc: dict) -> str:
    """The sentence on trained images that other datasets use for evaluation; '' without such a dataset. disc["former_tests"]: the
    clause on former test cases that a dataset released as training cases, only for a card whose packaging counts them
    (package.fewer_rows.former_tests)."""
    ids = {r["dataset_id"] for r in disc["datasets"]}
    hosts = [d for d in ISIC2017_HOSTS if d in ids]
    if hosts and len(hosts) != len(ISIC2017_HOSTS):
        raise SystemExit(f"of {ISIC2017_HOSTS} only {hosts} are in the training data: the approved sentence on ISIC 2017 "
                         "images speaks of both; have a wording for this training data approved first")
    parts = []
    if hosts:
        parts.append("official validation or test images of ISIC 2017 in the ISIC 2018 (Tasks 1 and 2) and ISIC 2019 "
                     "training sets (we removed most of the ISIC 2016 test images from these two sets, but not all, and "
                     "some were trained on)")
    if any(d.startswith("isic2016_") for d in ids):
        parts.append("possibly up to three ISIC 2017 validation images in the ISIC 2016 training set")
    if disc.get("former_tests"):
        parts.append(disc["former_tests"])
    if any(d.startswith(("cholec80_", "cholecseg8k")) for d in ids):
        parts.append("Cholec80 training videos that are validation videos of other datasets derived from Cholec80")
    if not parts:
        return ""
    named = parts[0] if len(parts) == 1 else " and ".join(parts) if len(parts) == 2 else \
        ", ".join(parts[:-1]) + ", and " + parts[-1]
    return ("Some official training sets also contain images that other datasets use for evaluation, and we trained on "
            f"some of those: {named}.")


def never_trained_sentence(disc: dict, where: str, more: str = "") -> str:
    """The sentences on official validation and test splits: own_split_sentence, then cross_use_sentence. more: a sentence after the
    latter, for a text that names more such cases in another place (package.later_rounds)."""
    cross = cross_use_sentence(disc)
    return " ".join(filter(None, (own_split_sentence(disc, where), cross, more if cross else "")))


def own_split_sentence(disc: dict, where: str) -> str:
    """That no dataset's own official validation or test split was trained on, with the stated exceptions, each named in
    the split column of `where`: releases that include evaluation material without marking it
    (split.disclosure.inseparable_eval), and datasets whose evaluation-overlap exclusion list was added after the
    training data was built (NOT_APPLIED)."""
    k = len(disc.get("inseparable") or [])
    u = len(disc.get("not_applied") or [])
    if not k and not u:
        return "No dataset's own official validation or test split was trained on."
    inseparable = (f"evaluation material that the release{'' if k == 1 else 's'} of {_n(k)} "
                   f"include{'s' if k == 1 else ''} without marking it")
    late = (f"in {_n(u)}, the {OVERLAP_UNITS}, whose exclusion list{' was' if u == 1 else 's were'} added after this "
            "model's training data was built")
    if k and u:
        tail = f" {inseparable} and, {late}"
    elif k:
        tail = f" {inseparable}"
    else:
        tail = f", {late}"
    return (f"No dataset's own official validation or test split was trained on, except{tail} (named in the split column of "
            f"{where}).")


def render_dataset_list(disc: dict, title: str, note: str | None = None, sections: list[str] | None = None) -> str:
    """note: a paragraph on how the training stages used the examples (moe_data_note). sections: lines for the end (package.later_rounds)."""
    from package.later_rounds import MORE_CASES
    tiers = [t for t in TIERS if t in disc["by_tier"]]
    splits = [k for k in SPLIT_TEXT if k in disc["by_split"]]
    n, s = disc["n_datasets"], disc.get("n_sources") or disc["n_datasets"]
    head = (f"{n} dataset entries from about {s} distinct datasets ({ENTRIES_NOTE}; the table lists entries)"
            if s < n else f"{n} datasets")
    lines = [f"# Training data of {title}", "",
             f"{head}, {disc['n_rows']:,} training examples. {never_trained_sentence(disc, 'the table below', MORE_CASES if sections else '')}", ""]
    ov = disc.get("mmbu_overlap")
    if ov:
        lines += [f"By our own mapping, {ov['n']:,} of these entries are or may be source datasets of MMBU"
                  f"{overlap_clause(ov)}; {OVERLAP_TAIL}.", ""]
    if note:
        lines += [note, ""]
    lines += [
             "How to read the table:",
             "- Tier: " + "; ".join(f"{t} = {TIERS[t]}" for t in tiers) + ".",
             "- Split used: " + "; ".join(f"'{SPLIT_TEXT[k]}': {SPLIT_HELP[k]}" for k in splits) + "."]
    if disc.get("outside"):
        lines.append(f"- {OUTSIDE_HELP}.")
    if disc.get("inseparable"):
        lines.append(f"- In the split column, {INSEPARABLE_HELP}.")
    lines.append(f"- 'holdout by <unit>': whole units (patients, cases, videos, ...) selected by a fixed rule were kept "
                 f"out of training for our internal validation. The rule is a hash of the unit's id that selects about "
                 f"{_default_share()} of the units by default; some datasets use another share, a fixed list, or the "
                 "units held out from a related dataset. The rule may select no unit of a dataset (for example of a "
                 "small one): 'holdout by <unit>' states the rule, not that units were held out. "
                 f"'{NO_HOLDOUT}': the dataset's holdout share is 0, so no unit was kept out.")
    if disc.get("n_excluded"):
        empty = [f"`{r['dataset_id']}`" for r in disc["datasets"] if r["split"].endswith(EXCLUSION) and not r["excluded"]]
        lines.append(f"- '{EXCLUSION}': {EXCLUSION_TEXT}. The lists do not cover every overlap" +
                     (" (see the first paragraph)." if cross_use_sentence(disc) else ".") +
                     (f" For {_and(empty)} the list is empty: the comparison found nothing to remove." if empty else ""))
    if disc.get("not_applied"):
        lines.append(f"- '{NOT_APPLIED}': {NOT_APPLIED_HELP}.")
    lines.append(f"- For every dataset, {DEDUP_TEXT}.")
    if disc.get("images"):
        lines.append(f"- Images: {disc['images']}.")
    lines += ["", "| Dataset | Licence | Tier | Split used | Source |", "|---|---|---|---|---|"]
    for r in disc["datasets"]:
        licence = f"[{r['licence']}]({r['licence_url']})" if r["licence_url"] else r["licence"]
        lines.append(f"| {_cell(r['name'])} (`{r['dataset_id']}`) | {_cell(licence)} | {r['tier']} | "
                     f"{_cell(r['split'])} | {_cell(r['source'])} |")
    permitted = [r for r in disc["datasets"] if r["tier"] == "C"]
    if permitted:
        lines += ["", TIER_C_HEADING, ""]
        lines += [f"- `{r['dataset_id']}`: {_cell(r['permission'])}." for r in permitted]
    attributed = [r for r in disc["datasets"] if r["attribution"].strip()]
    if attributed:
        lines += ["", "## Attribution", ""]
        lines += [f"- `{r['dataset_id']}`: {_cell(r['attribution'])}" for r in attributed]
    lines += sections or []
    for s in disc.get("sections") or []:                                 # reader_fixes
        lines += ["", s]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------------------------ model card
def base_copyright(base_license: str) -> str | None:
    """'Copyright 2026 Alibaba Cloud' from the appendix of the base model's Apache-2.0 licence text, if present."""
    hits = re.findall(r"^\s*(Copyright (?:\(c\) )?\d{4}(?:-\d{4})? [^\n\[\]]+?)\s*$", base_license, re.MULTILINE)
    return hits[-1] if hits else None


def vocabulary_change(trim: dict, tokenizer_ids: int | None = None) -> str:
    """The card's vocabulary sentence: embedding rows and tokenizer ids are different numbers in the base model (its
    embedding matrix has padding rows), so each is named as what it is."""
    rows = f"{trim['source_rows']:,} to {trim['kept']:,} embedding rows"
    if trim.get("source_tokens") and tokenizer_ids:
        return (f"the vocabulary was reduced from {trim['source_tokens']:,} to {tokenizer_ids:,} token ids and the "
                f"embedding matrix from {rows} (tokens the model does not use were removed and the tokenizer was "
                "rebuilt)")
    return f"the embedding matrix was reduced from {rows} (rows of tokens the model does not use were removed and the " \
           "tokenizer was rebuilt)"


# --- partial fine-tuning (train/sft.sh TRAINABLE, train/trainable_args.sh) -------------------------------------------
# A recipe that trains only some weights is stated as such in README.md and MMBU_EVAL.md, and only after
# package.submission (trained_scope) has checked tensor by tensor against the base snapshot that no other tensor differs
# from the base. Per recipe: the names of the weights it trains (train/trainable_args.sh's ms-swift regex; a test keeps
# the two equal) and how the texts name them.
TRAINABLE_SCOPES = {
    "mlp_gate_up": {
        "pattern": re.compile(r"^model\.language_model\.layers\.[0-9]+\.mlp\.(gate_proj|up_proj)\.weight$"),
        "what": "the language model's MLP gate and up projections",
        "weights": "`gate_proj` and `up_proj` weights",
        "tensors": "`mlp.gate_proj.weight` and `mlp.up_proj.weight`",
    },
}


def scope_layers(trained: dict) -> str:
    """Where the trained tensors sit: 'in each of its 32 layers', 'in 30 of its 32 layers' or, when the model's layer
    count is unknown, 'in 32 layers' (trained: package.submission.trained_scope)."""
    n, total = trained["scope_layers"], trained.get("layers_total")
    if not isinstance(total, int):
        return f"in {_n(n, 'layer')}"
    return f"in each of its {total:,} layers" if n == total else f"in {n:,} of its {total:,} layers"


def trained_change(trained: dict, teacher: str | None = None) -> str:
    """The card's 'Changes' item for a recipe that trains only some weights (trained: package.submission.trained_scope,
    whose check against the base snapshot the item states)."""
    s = TRAINABLE_SCOPES[trained["trainable"]]
    method = "supervised fine-tuning" + (", then knowledge distillation; see Training data" if teacher else "")
    return (f"only {s['what']} were fine-tuned: the {s['weights']} {scope_layers(trained)}, "
            f"{trained['scope_params']:,} parameters ({method}); every other weight is the base model's, unchanged "
            "(checked tensor by tensor against the base checkpoint)")


def _n(n: int, noun: str = "dataset") -> str:
    return f"{n:,} {noun}" + ("" if n == 1 else "s")


# ------------------------------------------------------------------------------- mixture-of-experts models (Track 3)
# The Track-3 MoE route (docs/overhaul_addendum_moe_2026-12-20.md, approved by the user on 2026-12-20 09:35 CET): base
# Qwen/Qwen3.6-35B-A3B; run 1 trains every weight but the routed experts (train/sft.sh TRAINABLE=moe_nonrouted); the
# pruned X_P keeps K of the base's routed experts per layer (tools/moe/prune_experts.py), is healed (TRAINABLE=moe_heal)
# and is the uniform average of its heals (package.soup). package.submission.moe_context gathers what the texts state
# (the expert geometry from config.json and the census, the stages, the tensor-by-tensor checks, the packaging-time
# inputs) and the functions below word it; a dense model never reaches them, so its texts are unchanged.
# Parameter lines state the ACTIVE count first, as P, with the stored total next to it: the brief ("where P is the
# submitted model's active parameter count"; "participants must disclose the number of active parameters"), the
# organizers' written answer of 2026-12-20 (docs/office_hours_log.md: P is the active count) and the user's approval of
# the U5 amendment (2026-12-20 20:15 CET, "yes, put the active count first"). Public texts cite the brief and say that
# the organizers confirmed it in writing; they do not quote the Discord message or name anyone.
# A value that only the final package can give (its recount, the number of heals averaged, the tensor checks, the dry
# runs, the dev-set examples) reads fill(...) until it is given. package.validate_submission's PLACEHOLDER pattern
# matches the marker ('FILL IN'), so validate --final fails while one is left (tests/test_submission_moe.py).
FILL = "<<FILL IN AT PACKAGING: {}>>"
P_SOURCE = ('the brief: "P is the submitted model\'s active parameter count"; confirmed in writing by the organizers on '
            "2026-12-20")
# X3 and U (moe['low']), text check of 2026-12-23: the organizers' answer was about what P is (docs/office_hours_log.md, 2026-12-20, Q3),
# not about a number of ours or about how many experts we send a token to, so the text says exactly that.
P_SOURCE_LOW = ('the brief: "P is the submitted model\'s active parameter count"; the organizers confirmed in writing on 2026-12-20 that '
                "P is the active parameter count; the number is our own count")


def p_source(moe: dict) -> str:
    return P_SOURCE_LOW if moe.get("low") else P_SOURCE


def fill(what: str) -> str:
    """A packaging-time value that the text cannot state yet, visibly marked."""
    return FILL.format(what)


# The MoE training recipes (train/sft.sh TRAINABLE, train/trainable_args.sh; a test keeps the regexes equal to the
# script's). The trainer sees the routed experts fused (experts.gate_up_proj [E, 2I, H], experts.down_proj [E, H, I]);
# ms-swift's save under transformers 5.16.1 stores them one tensor per expert (experts.<e>.gate_proj / up_proj /
# down_proj.weight), so the heal's weights in a checkpoint are matched by `pattern`, which covers both layouts.
MOE_SCOPES = {
    "moe_nonrouted": {   # every weight but the routed experts trains (ms-swift freeze_parameters_regex, re.search)
        "frozen_regex": r"\.mlp\.experts\.",
        "frozen": re.compile(r"\.mlp\.experts\."),
    },
    "moe_heal": {        # only these train (ms-swift trainable_parameters_regex after freeze_parameters_ratio 1)
        "train_regex": r"^model\.language_model\.layers\.[0-9]+\.mlp\.(experts\.gate_up_proj|gate\.weight|"
                       r"shared_expert\.(gate_proj|up_proj)\.weight)$",
        "pattern": re.compile(r"^model\.language_model\.layers\.[0-9]+\.mlp\.(experts\.gate_up_proj|"
                              r"experts\.[0-9]+\.(gate_proj|up_proj)\.weight|gate\.weight|"
                              r"shared_expert\.(gate_proj|up_proj)\.weight)$"),
    },
}
# tools/moe/prune_experts.py CRITERIA, as the texts name them
MOE_CRITERIA = {"reap": "REAP", "frequency": "routing frequency", "ean": "expert activation norm (EAN)",
                "reap_modality": "modality-guarded REAP"}
REAP_TEXT = ("REAP: the mean, over the tokens routed to an expert, of its router weight times the norm of its output; "
             "arXiv 2510.13999")


def _and(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def prune_criterion_text(p: dict) -> str:
    """How the kept experts were ranked (tools/moe/prune_experts.py candidate_keeps), for the criterion of p."""
    k, c = p["k"], p["criterion"]
    if c == "reap_modality":
        g = p.get("guard")
        g = f"{g:,}" if isinstance(g, int) else fill("the guard count of select_report.json")
        return (f"the {g} experts with the highest REAP score on answer tokens and the {g} highest on image tokens, "
                f"filled up to {k:,} by the REAP score over all tokens ({REAP_TEXT})")
    if c == "reap":
        return f"the {k:,} experts with the highest REAP score ({REAP_TEXT})"
    if c == "frequency":
        return f"the {k:,} experts that the router chose most often"
    if c == "ean":
        return f"the {k:,} experts with the largest summed output norm"
    raise ValueError(f"unknown pruning criterion {c!r} (one of {', '.join(MOE_CRITERIA)})")


def moe_pruned(moe: dict) -> bool:
    return moe["experts"] < moe["base_experts"]


def moe_intro(base: str, track: int, moe: dict) -> str:
    kept = (f", keeping {moe['experts']:,} of its {moe['base_experts']:,} routed experts per layer" +
            (f" and sending each token to {moe['top_k']:,} of them instead of {moe['base_top_k']:,}" if moe.get("low") else "") + ","
            if moe_pruned(moe) else "")
    if moe.get("later") and moe["layers"] != moe["base_layers"]:
        kept = kept.rstrip(",") + f", and with {moe['layers']} of its {moe['base_layers']} text layers,"
    return (f"A vision-language model for biomedical image understanding, fine-tuned from [{base}]"
            f"(https://huggingface.co/{base}){kept} for the MMBU Challenge, Track {track}.")


def moe_base_line(base: str, moe: dict) -> str:
    same = (f"same architecture, except that every layer keeps {moe['experts']:,} of the base's "
            f"{moe['base_experts']:,} routed experts" if moe_pruned(moe) else "same architecture")
    if moe.get("low"):
        same += f" and that the router sends each token to {moe['top_k']:,} experts instead of {moe['base_top_k']:,}"
    if moe.get("later") and moe["layers"] != moe["base_layers"]:
        same += f", and that the language model has {moe['layers']} of the base's {moe['base_layers']} text layers"
    return f"- Base: `{base}` (Apache-2.0), a mixture-of-experts model; {same}."


def moe_parts(params: dict, moe: dict) -> tuple[str, str]:
    """(how the stored total counts the embeddings, its parts with the language part split into routed experts,
    routers, shared experts and the rest)."""
    comp = params["by_component"]
    lang = comp.get("language", 0)
    rest = lang - moe["routed"] - moe["router"] - moe["shared_params"]
    parts = [f"language {lang:,} (routed experts {moe['routed']:,}, routers {moe['router']:,}, shared experts "
             f"{moe['shared_params']:,}, attention, Gated DeltaNet layers and norms {rest:,})",
             f"embedding {comp.get('embedding', 0):,}"]
    if comp.get("lm_head"):
        parts.append(f"output projection (`lm_head`) {comp['lm_head']:,}")
    parts.append(f"vision {comp.get('vision', 0):,}")
    if comp.get("mtp"):
        parts.append(f"MTP {comp['mtp']:,}")
    tied = bool(moe.get("tied"))
    counted = "tied embedding counted once" if tied else "untied: input embedding and output projection each counted"
    return counted, ", ".join(parts)


def moe_active(moe: dict) -> str:
    """What the active count counts: every stored weight but, per layer, the routed experts a token is not sent to (as
    the brief counts it: every active component, the vision encoder and the whole embedding matrices included)."""
    return (f"every weight except, per layer, the {_n(moe['experts'] - moe['top_k'], 'routed expert')} not chosen for "
            "a token (vision encoder and full embeddings included, as the brief counts them), leaving "
            f"{moe['routed_active']:,} of the {moe['routed']:,} routed-expert parameters")


def moe_planned(moe: dict) -> str:
    return f" {moe['planned']}" if moe.get("planned") else ""


def moe_card_params(params: dict, moe: dict) -> list[str]:
    """The card's Parameters bullets: the active count first, as P, then the stored total (a draft marks both as
    planned)."""
    counted, parts = moe_parts(params, moe)
    return [f"- {params['active']:,} active parameters, the count P of the Track 3 efficiency term ({p_source(moe)}): "
            f"{moe_active(moe)}.{moe_planned(moe)}",
            f"- {params['total']:,} parameters stored in total ({counted}): {parts}.{moe_planned(moe)}"]


def moe_check_text(moe: dict, key: str, word, what: str) -> str:
    """The wording of a tensor-by-tensor check, word(moe['checks'][key]) (package.submission.moe_trained_scope), or a
    fill marker naming the check while the final weights are not there to check."""
    checks = moe.get("checks")
    if not checks or checks.get(key) is None:
        return fill(what)
    return word(checks[key])


def routed_check_words(c: dict) -> str:
    return f"checked: all {c['identical']:,} routed-expert projections equal the base model's, byte for byte"


def start_check_words(c: dict) -> str:
    return (f"checked: in the pruned model, all {c['identical']:,} gate, up and down projections of its "
            f"{c['experts']:,} kept experts equal the base model's experts they were kept from, byte for byte")


def heal_check_words(c: dict, subject: str = "") -> str:
    found = (f"exactly the {c['scope']:,} healed tensors differ" if c["changed"] == c["scope"] else
             f"{c['changed']:,} of the {c['scope']:,} healed tensors differ")
    rows = (", the input embedding and the output projection compared on the rows that the vocabulary reduction kept"
            if c.get("rows") else "")
    return (f"checked tensor by tensor{subject} against the pruned model: {found}, and the other {c['identical']:,} tensors are "
            f"byte-identical to it{rows}")


def moe_heal_check(moe: dict, what: str) -> str:
    """The heal's check: on the final weights or, with moe['low'], on the average of step 5, which came before the change of
    the number of experts per token."""
    if moe.get("low"):
        return moe_check_text(moe, "previous", lambda c: heal_check_words(c, " on the average of step 5"), what)
    return moe_check_text(moe, "heal", heal_check_words, what)


def run_words(r: dict) -> str:
    """Steps, epochs, GPUs, rate and seed of one of the first two trainings (package.fewer_experts.first_trainings: from the runs'
    own records)."""
    own = [f"{_rate(r[k])} for the {what}" for k, what in (("aligner_lr", "projector"), ("vit_lr", "vision encoder")) if r[k]]
    seeds = f"seed {r['seed']}" + ("" if r["data_seed"] == r["seed"] else f", data-order seed {r['data_seed']}")
    return (f"{r['steps']:,} steps ({_n(int(r['epochs']), 'epoch')}) on {_n(r['gpus'], 'GPU')}; the learning rate rose to "
            f"{_rate(r['learning_rate'])}{' (' + ', '.join(own) + ')' if own else ''} in a {100 * r['warmup_ratio']:g}% warm-up and then "
            f"fell along a cosine to 0 ({seeds})")


def _stage_run1(moe: dict) -> str:
    s = moe["stage1"]
    text = ("supervised fine-tuning of every weight except the routed experts (attention and Gated DeltaNet layers, "
            "norms, routers, shared experts, embeddings, output projection, vision encoder and projector: "
            f"{s['trainable']:,} of the base's {s['base_total']:,} parameters without its multi-token-prediction "
            "head); the routed experts stayed the base model's")
    if moe.get("low"):
        text += ". " + run_words(moe["low"]["first"]["stage1"])
    if moe["recipe"] == "moe_nonrouted":
        text += " (" + moe_check_text(
            moe, "routed", routed_check_words, "the tensor-by-tensor check of the routed experts against the base "
            "checkpoint (package.submission --trainable moe_nonrouted --base-dir)") + ")"
    return text


def _stage_prune(moe: dict) -> str:
    p = moe["prune"]
    k, e0 = moe["experts"], moe["base_experts"]
    cands = p.get("candidates")
    chosen = (f"; this criterion was chosen among {len(cands)} ({_and([MOE_CRITERIA[c] for c in cands])}) by the "
              f"lowest answer-token loss on {p['n_sel']:,} other training rows" if cands and p.get("n_sel") else
              " " + fill("how the criterion was chosen (select_report.json: candidates and selection rows)"))
    check = moe_check_text(
        moe, "start", start_check_words, "the tensor-by-tensor check of the pruned model's experts against the base "
        "checkpoint (package.submission --moe-heal-start, --moe-keep, --base-dir)")
    return (f"expert pruning: in every layer, {k:,} of the {e0:,} routed experts were kept and the other {e0 - k:,} "
            "removed together with their router rows; the kept router rows were copied unchanged (no rescaling), and "
            f"the router still sends each token to {moe['base_top_k'] if moe.get('low') else moe['top_k']:,} experts. The kept "
            "experts were chosen per layer "
            f"from routing statistics of {p['n_cal']:,} rows of our own training data passed through the model of "
            f"step 1: {prune_criterion_text(p)}{chosen}. No evaluation data was used. After this step the kept experts "
            f"are still the base model's ({check})")


def _stage_heal(moe: dict) -> str:
    h = moe["heal"]
    of = f" of the pruned model's {h['start_total']:,}" if h.get("start_total") else ""
    check = moe_heal_check(moe, "the tensor-by-tensor check of the final weights against the pruned model "
                           "(package.submission --moe-heal-start)")
    return ("healing: supervised fine-tuning of only the kept experts' gate and up projections, the routers and the "
            f"shared experts' gate and up projections ({h['trainable']:,}{of} parameters); every other weight stayed "
            f"as after step 2 ({check})" + (". " + run_words(moe["low"]["first"]["heal"]) if moe.get("low") else ""))


def _stage_soup(moe: dict) -> str:
    """N, the number of runs averaged (package.submission: --moe-soup-n 1, or for 2 or more the ingredient count of
    the soup's soup_report.json, each ingredient checked as a run of the recipe; check_moe_inputs, soup_checks)."""
    heal = moe["recipe"] == "moe_heal"
    run = "healing run" if heal else "run of step 1"
    share = "share the kept experts of step 2 and " if heal else ""
    n = moe.get("soup_n")
    one = f"the released weights are those of one {run}"
    many = "the released weights are the uniform average of {} such " + ("healing runs" if heal else "runs") + \
           f", which {share}differ only in seed and data order"
    if n is None:
        return fill(f"N, the number of {'healing ' if heal else ''}runs averaged (--moe-soup-n 1; for 2 or more, the "
                    f"soup's soup_report.json, --moe-soup-report): '{one}' (N = 1) or '{many.format('N')}' (N of 2 or "
                    "more)")
    return one if n == 1 else many.format(f"{n:,}")


def _stage_further(moe: dict) -> str:
    """The further training of an average of the healed model and its snapshots (package.submission.continued_training:
    every value from the run's own records)."""
    c = moe["continued"]
    seeds = f"seed {c['seed']}" + ("" if c["data_seed"] == c["seed"] else f", data-order seed {c['data_seed']}")
    rate = re.sub(r"e([+-])0*", r"e\1", f"{c['learning_rate']:g}")
    resumed = "".join(f"; after an interruption it was resumed from its checkpoint at step {n:,}"
                      for n in c["resumed_from"])
    return ("further training: the healed model of step 3 (one healing run) was trained for one more epoch on the same "
            "training examples, supervised as before and without a distillation teacher, with the same parameters "
            f"trained as in step 3: {c['steps']:,} steps on {_n(c['gpus'], 'GPU')} at a constant learning rate of {rate} "
            f"after a {100 * c['warmup_ratio']:g}% warm-up ({seeds}){resumed}. A snapshot of the weights was kept every "
            f"{c['every']:,} steps, {c['n']:,} in all")


def _stage_average(moe: dict) -> str:
    c = moe["continued"]
    return (f"the released weights are the uniform average of the healed model of step 3 and all {c['n']:,} snapshots of "
            f"step 4 (weight 1/{c['n'] + 1} each); no snapshot was scored, chosen or left out")


def _rate(x: float) -> str:
    return re.sub(r"e([+-])0*", r"e\1", f"{x:g}")


def _entries(n: int) -> str:
    return f"{n:,} new dataset {'entry' if n == 1 else 'entries'}"


def _forms(forms: list[str]) -> str:
    return "without and with the factors" if len(forms) == 2 else "with the factors" if forms == ["factor"] else "without factors"


def _stage_fewer(moe: dict) -> str:
    """The change of the number of experts per token (moe['low']: package.fewer_experts.lineage), which trained nothing."""
    w, c = moe["low"], moe["checks"]["change"] if moe.get("checks") else None
    text = (f"fewer experts per token: the router now sends each token to {w['k']:,} experts instead of the base's {w['from_k']:,} "
            f"(`num_experts_per_tok`: {w['k']:,}); nothing was trained in this step")
    if w["factors"]:
        rows = f"{w['n_cal']:,} rows" if w["n_cal"] else fill("the number of training rows behind the factors (--moe-calib-log)")
        text += (f". An average over {w['k']:,} experts is larger in size than one over {w['from_k']:,}, so in every layer the down projections of all "
                 f"kept experts were multiplied by one factor per layer ({min(w['factors']):.3f} to {max(w['factors']):.3f}; after arXiv "
                 f"2612.13386): the factor that brings the output of the {w['k']:,} experts closest to that of the {w['from_k']:,} (least "
                 f"squares), measured on {rows} of our own training data. The factors are part of the stored weights: no new "
                 "parameter and no custom code")
    if c:
        text += (f" (checked: all {c['scaled']:,} down-projection tensors are those of step 5 times their layer's factor, and the "
                 f"other {c['identical']:,} tensors are byte-identical)" if c["scaled"] else
                 f" (checked: all {c['identical']:,} tensors are byte-identical to those of step 5)")
    return text + f". How {w['k']:,} was chosen: see '{HOW_CHOSEN}' {'below' if moe.get('in_card') else 'in ' + CARD_NAME}"


def _stage_again(moe: dict) -> str:
    """X3's training after the change (package.fewer_experts.trained_again: every value from the run's own records)."""
    a, g = moe["low"]["again"], moe["low"]["growth"]
    seeds = f"seed {a['seed']}" + ("" if a["data_seed"] == a["seed"] else f", data-order seed {a['data_seed']}")
    resumed = "".join(f"; after an interruption it was resumed from its checkpoint at step {n:,}" for n in a["resumed_from"])
    return (f"training with {moe['low']['k']:,} experts per token: the model of step 6 was trained further, supervised as before and "
            f"without a distillation teacher, with the same parameters trained as in step 3, on {g['new']:,} training examples: the "
            f"{g['old']:,} of steps 3 and 4 and {g['added']:,} more from {_entries(len(g['entries']))}. {a['steps']:,} steps (about "
            f"{a['epochs']:g} {'epoch' if a['epochs'] == 1 else 'epochs'}) on {_n(a['gpus'], 'GPU')}; the learning rate rose to "
            f"{_rate(a['learning_rate'])} in a {100 * a['warmup_ratio']:g}% warm-up, fell along a half cosine to {_rate(a['low_rate'])} at step {a['low_from']:,} and "
            f"then stayed there ({seeds}){resumed}. Snapshots of the weights were kept every {a['every']:,} steps from step "
            f"{a['at'][0]:,} on, {a['n']:,} in all")


def _stage_average_again(moe: dict) -> str:
    a = moe["low"]["again"]
    c = moe["checks"]["again"] if moe.get("checks") else None
    check = ("" if not c else f" (checked tensor by tensor against the model of step 6: {c['changed']:,} of the {c['scope']:,} trained "
             f"tensors differ, and the other {c['identical']:,} tensors are byte-identical to it" +
             (", the input embedding and the output projection compared on the rows that the vocabulary reduction kept" if c["rows"]
              else "") + ")")
    who = "the model of this step is" if moe.get("superseded") else "the released weights are"
    return (f"{who} the uniform average of these {a['n']:,} snapshots (weight 1/{a['n']} each), without the model "
            f"of step 6; no snapshot was scored, chosen or left out{check}")


def _low_stages(moe: dict) -> list[str]:
    """X3 and U (moe['low']): X2's further epoch and average, the change of the number of experts per token, and for X3 the
    training after it with its own average."""
    w, c = moe["low"], moe["low"]["continued"]
    average = (f"the healed model of step 3 and all {c['n']:,} snapshots of step 4 were averaged uniformly (weight 1/{c['n'] + 1} each); "
               "no snapshot was scored, chosen or left out")
    items = [_stage_further(dict(moe, continued=c)), average, _stage_fewer(moe)]
    if w["again"]:
        return items + [_stage_again(moe), _stage_average_again(moe)]
    c = moe["checks"]["same"] if moe.get("checks") else None
    check = (f" (checked: all {c['identical']:,} tensors of this repository are those of this step, byte for byte"
             + (", in the vocabulary tensors the kept rows" if c["rows"] else "") + ")") if c else ""
    return items[:2] + [f"{items[2]}. The released weights are those of this step; no training followed{check}"]


HOW_CHOSEN = "How this model was chosen"
LAST_TRAINING = 7                          # the number of _stage_again in the card's list of changes
ORDINALS = ("zeroth", "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth")


def moe_choice(moe: dict) -> list[str]:
    """The card's section on the choice of the number of experts per token and of the model itself (only moe['low'])."""
    w, look = moe["low"], moe.get("look")
    several = [f"{k:,} ({_forms(forms)})" for k, forms in sorted(w["compared"].items(), reverse=True)]
    lines = ["## " + HOW_CHOSEN, "",
             f"- Experts per token: {_and(several)} were compared with the base's "
             f"{w['from_k']:,} on our own validation sets, with the model of step 5 and no further training. A rule that we had written "
             "down before any of these answers was scored allowed a smaller number only while the loss of accuracy stayed under fixed "
             f"limits, and gave {w['k']:,} {'with the factors' if w['form'] == 'factor' else 'without factors'}. So a small loss "
             f"of accuracy was accepted for fewer active parameters. None of the settings with fewer than {w['from_k']:,} experts was scored "
             "on the public dev set before the choice. When we set the limits, we knew the results of an earlier model of ours with "
             "fewer experts on our own validation sets, and we took into account how much one expert fewer is worth at the aggregate "
             "dev score of the model of step 5."]
    if look:
        waived = "".join(f"; for one earlier candidate we waived one of these limits (no cut-off reply; it had {x['cut_off']:,} of "
                         f"{x['replies']:,}) after seeing that result and before its dev score" for x in look["waived"])
        d = look["dev_models"]
        counts = (f"; for the datasets added for the last training (change {LAST_TRAINING}) we also looked at how many dev items there are per modality "
                  "and medical domain") if w["again"] else ""
        lines.append(f"- Candidates and the public dev set: over the whole project we scored {d['scored']:,} Track 3 models on the public MMBU dev set "
                     f"(checkpoints and averages, this model included, and {d['copies']:,} {'copy' if d['copies'] == 1 else 'copies'} of a checkpoint "
                     f"with a reduced vocabulary), {d['two_versions']:,} of them on two versions of it and some of them before any test on our own "
                     f"validation sets. We used the aggregate scores to choose between them and to help decide which datasets to add{counts}. In "
                     "the last round of our work each candidate was first tested on our own validation sets, and one that met our own limits "
                     f"there was then scored once on the dev set{waived}. Aggregate dev scores decided whether a candidate replaced the one "
                     f"before it: this model was the {ORDINALS[look['number']]} candidate scored in this way, and it replaced the one before. No "
                     "dev-set item was used for training.")
    else:
        lines.append("- Candidates and the public dev set: " + fill("how many candidates were scored on the public dev set and that "
                     "this one passed (--moe-look-record, after the gate's decision)"))
    return lines + [""]


def moe_final_stages(moe: dict) -> list[str]:
    """The stages after the heal (or after run 1): the runs averaged, or for the healed model's further training
    (moe['continued'], X2) that training and the average with its snapshots; for a model with fewer experts per token
    than the base (moe['low'], X3 and U) _low_stages."""
    if moe.get("low"):
        return _low_stages(moe)
    return [_stage_further(moe), _stage_average(moe)] if moe.get("continued") else [_stage_soup(moe)]


def moe_data_note(moe: dict) -> str | None:
    """TRAINING_DATA.md's sentence on the further training of moe['continued'], or on the stages of moe['low'] (None for any
    other model)."""
    if moe.get("later"):
        return later_words(moe).data_note(moe)
    w = moe.get("low")
    if w and w["again"]:
        g = w["growth"]
        return (f"These are the {g['new']:,} examples of the last training ({CARD_NAME}, change 7). The trainings before it (changes "
                f"1, 3 and 4) used {g['old']:,} of them; the other {g['added']:,}, from {_entries(len(g['entries']))}, were added for the "
                "last training only. No distillation teacher was used.")
    if w:
        return ("The healed model was trained on these examples, and so was the further epoch after it, which added no data and used "
                f"no distillation teacher. The later change to {w['k']:,} experts per token trained nothing ({CARD_NAME}, changes 3 to 6).")
    c = moe.get("continued")
    if not c:
        return None
    return ("The healed model was trained on these examples, and so was the further epoch after it, which added no data "
            f"and used no distillation teacher. The released weights are the uniform average of the healed model and the "
            f"{c['n']:,} snapshots of that epoch ({CARD_NAME}, changes 3 to 5).")


def moe_vocabulary_change(trim: dict, tokenizer_ids: int | None, tied: bool) -> str:
    """The vocabulary sentence of an MoE card: an untied model loses the rows of its input embedding and of its output
    projection."""
    if tied:
        return vocabulary_change(trim, tokenizer_ids)
    rows = f"{trim['source_rows']:,} to {trim['kept']:,} rows"
    ids = (f"the vocabulary was reduced from {trim['source_tokens']:,} to {tokenizer_ids:,} token ids and "
           if trim.get("source_tokens") and tokenizer_ids else "")
    return (f"{ids}the input embedding and the output projection were each reduced from {rows} (tokens the model does "
            "not use were removed and the tokenizer was rebuilt)")


def moe_changes(moe: dict, trim: dict | None, tokenizer_ids: int | None, mtp: bool) -> list[str]:
    """The card's numbered 'Changes': run 1, then for the pruned model the pruning and the heal, the average of the
    runs (or the further training and its average: moe_final_stages), and the packaging (MTP head, vocabulary)."""
    if moe.get("later"):
        from package import fewer_rows
        L, e = later_words(moe), moe["earlier"]
        e = dict(e, in_card=L is fewer_rows)               # MMBU_EVAL.md has the same words and names the card; the card need not name itself
        items = [_stage_run1(e), _stage_prune(e), _stage_heal(e), *_low_stages(e), *L.stages(moe)]
        last = ([] if mtp else ["the multi-token-prediction head of the base checkpoint is not included"]) + [L.vocabulary_change(trim, tokenizer_ids)] * bool(trim)
        return [_cap(x.rstrip(".")) + "." for x in [*items, *(["; ".join(last)] if last else [])]]
    items = [_stage_run1(moe)]
    if moe["recipe"] == "moe_heal":
        items += [_stage_prune(moe), _stage_heal(moe)]
    items += moe_final_stages(moe)
    last = [] if mtp else ["the multi-token-prediction head of the base checkpoint is not included"]
    if trim:
        last.append(moe_vocabulary_change(trim, tokenizer_ids, bool(moe.get("tied"))) + moe_planned(moe))
    if last:
        items.append("; ".join(last))
    return [_cap(x.rstrip(".")) + "." if not x.startswith("<<") else x for x in items]


def moe_card_head(*, base: str, track: int, team_name: str, params: dict, trim: dict | None, moe: dict,
                  tokenizer_ids: int | None) -> list[str]:
    """The card from its title to its Parameters section, for a mixture-of-experts model."""
    changes = moe_changes(moe, trim, tokenizer_ids, bool(params["by_component"].get("mtp")))
    return [f"# MMBU Challenge Track {track} model (team {team_name})", "",
            moe_intro(base, track, moe), "",
            "## Base model", "",
            moe_base_line(base, moe),
            "- Changes, in order:"] + [f"  {i}. {x}" for i, x in enumerate(changes, 1)] + [
            "", "## Parameters", ""] + moe_card_params(params, moe) + _later(moe, "vocabulary_line", trim) + [""] + (
                _later(moe, "choice_lines") if moe.get("later") else moe_choice(moe) if moe.get("low") else [])


def later_words(moe: dict):
    """The module that words what came after X3: package.later_rounds for a model that was developed further, package.fewer_rows for X3 itself, packed again with fewer rows of the
    vocabulary. Both have the same functions."""
    from package import fewer_rows, later_rounds
    return fewer_rows if moe["later"].get("kind") == fewer_rows.KIND else later_rounds


def _later(moe: dict | None, what: str, *a) -> list[str]:
    """The lines of later_words(moe).<what> for a package that came after X3's, else none."""
    if not (moe and moe.get("later")) or None in a:
        return []
    got = getattr(later_words(moe), what)(moe, *a)
    return got if isinstance(got, list) else [got]


def _sharealike_line(disc: dict) -> str | None:
    """The card's ShareAlike line (docs/compliance.md section 5): the training datasets licensed CC BY-SA, those
    registered under another licence whose images are CC BY-SA material (SHAREALIKE_IN_PART) and those licensed
    GPL-3.0 or GPL-3.0-or-later (copyleft), with the tension each licence raises; then, in a sentence per terms, the
    datasets under dataset-specific terms with a share-alike condition (SHAREALIKE_TERMS: Lunit's OCELOT terms, user
    decision 2026-12-11), with the condition as those terms state it and the licence it would call for. The line is
    labelled 'ShareAlike' without GPL data, 'Copyleft' with GPL data only, and 'ShareAlike and copyleft' with both
    (share-alike terms count as ShareAlike). None when the training data holds none of them. Without datasets of
    SHAREALIKE_TERMS the line reads as it did before 2026-12-11."""
    def ids(ds) -> str:
        return ", ".join(f"`{d}`" for d in ds)
    groups = []
    if disc["sharealike_only"]:
        groups.append(f"datasets licensed CC BY-SA ({ids(disc['sharealike_only'])})")
    by_source: dict[str, list[str]] = {}
    for d in disc.get("sharealike_in_part") or []:
        by_source.setdefault(SHAREALIKE_IN_PART[d], []).append(d)
    groups += [f"datasets that contain CC BY-SA images of {src} ({ids(ds)})" for src, ds in by_source.items()]
    sa = bool(groups)
    by_family: dict[str, list[str]] = {}
    fam = {r["dataset_id"]: r["family"] for r in disc["datasets"]}
    for d in disc.get("copyleft") or []:
        by_family.setdefault(fam[d], []).append(d)
    groups += [f"datasets licensed {f} ({ids(ds)})" for f, ds in by_family.items()]
    gpl = bool(by_family)
    if disc.get("word_licence") and WORD in fam:
        groups, gpl = groups + [WORD_TEXT], True
    by_terms: dict[tuple[str, str], list[str]] = {}
    url = {r["dataset_id"]: r["licence_url"] for r in disc["datasets"]}
    for d in disc.get("sharealike_terms") or []:
        by_terms.setdefault(sharealike_terms(url[d]), []).append(d)
    if not groups and not by_terms:
        return None
    sentences = []
    if groups:
        named = groups[0] if len(groups) == 1 else ", ".join(groups[:-1]) + " and " + groups[-1]
        if not gpl:
            tail = ("If model weights were considered adapted material of those datasets, their ShareAlike terms would "
                    "call for a CC BY-SA licence")
        elif not sa:
            tail = ("If model weights were considered a work based on those datasets, their copyleft terms would call "
                    "for a GPL licence")
        else:
            tail = ("If model weights were considered adapted material of those datasets (for the GPL, a work based on "
                    "them), their ShareAlike and copyleft terms would call for a CC BY-SA or GPL licence")
        sentences.append(f"{named} were used for training. {tail}, which the non-commercial terms of other training "
                         "datasets do not permit.")
    for (terms, licence), ds in by_terms.items():
        also = bool(sentences)
        sentences.append(f"{'Datasets' if also else 'datasets'} with a share-alike condition in {terms} ({ids(ds)}) "
                         f"were used for training{' as well' if also else ''}: those terms license the data under "
                         f"{licence} on the condition that any derivative works are shared under the same licence, so "
                         "if model weights were considered a derivative work of those datasets, the condition would "
                         f"call for {licence} rather than this model's CC BY-NC-SA 4.0.")
    label = "ShareAlike" if not gpl else "Copyleft" if not (sa or by_terms) else "ShareAlike and copyleft"
    return f"- {label}: " + " ".join(sentences)


def _splits_line(disc: dict, more: str = "") -> str:
    """The card's split summary. A dataset with images outside its published split (split.disclosure.outside_official)
    is counted in its own clause only, whatever the reading of its split. more: never_trained_sentence's."""
    outside = set(disc.get("outside") or [])
    s = Counter(r["source_split"] for r in disc["datasets"] if r["dataset_id"] not in outside)
    n_off, n_none, n_cv = s["official"], s["none"] + s["unpublished"], s["cv_ours"]
    n_all = s["cv_all"] + s["cv_all_test"]
    clauses = []
    if n_off:
        clauses.append(f"for {_n(n_off)} the source defines an official training split, and only that split (or "
                       "part of it) was trained on")
    if n_none:
        clauses.append(f"for {_n(n_none)} the source defines no official split")
    if n_cv:
        clauses.append(f"for {_n(n_cv)} the source defines only cross-validation folds, of which we trained on "
                       "some")
    if n_all:
        clauses.append(f"for {_n(n_all)} the source's training data comes only as cross-validation folds, all of which "
                       "were trained on")
    if outside:
        clauses.append(f"for {_n(len(outside))} the source's published split leaves some labelled images out, and "
                       f"those images were trained on as data without an official split (counts in {DATA_LIST_NAME})")
    return "- Splits: " + "; ".join(clauses) + ". " + never_trained_sentence(disc, DATA_LIST_NAME, more)


def render_card(*, base: str, track: int, team_name: str, params: dict, tied: bool, trim: dict | None,
                disc: dict | None, teacher: str | None, generators: list[str], base_license: str,
                tokenizer_ids: int | None = None, trained: dict | None = None, moe: dict | None = None) -> str:
    """trained: package.submission.trained_scope for a recipe that trains only some weights (None: all weights).
    moe: package.submission.moe_context of a mixture-of-experts model, whose card from its title to its Parameters
    section is moe_card_head (its stages, the tensor checks, the active count first); None for a dense model, whose
    card is unchanged."""
    if moe is not None and (trained is not None or teacher):
        raise ValueError("a mixture-of-experts card states its own stages (moe): no dense trained scope or "
                         "distillation teacher")
    comp = params["by_component"]
    total = params["total"]
    parts = [f"language {comp.get('language', 0):,}", f"embedding {comp.get('embedding', 0):,}"]
    if comp.get("lm_head"):
        parts.append(f"output projection (`lm_head`) {comp['lm_head']:,}")
    parts.append(f"vision {comp.get('vision', 0):,}")
    if comp.get("mtp"):
        parts.append(f"MTP {comp['mtp']:,}")
    counted = "tied embedding counted once" if tied else "untied: input embedding and output projection each counted"
    changes = [trained_change(trained, teacher) if trained else
               "the weights were fine-tuned (supervised fine-tuning" +
               (", then knowledge distillation; see Training data)" if teacher else ")")]
    if not comp.get("mtp"):
        changes.append("the multi-token-prediction head of the base checkpoint is not included")
    if trim:
        changes.append(vocabulary_change(trim, tokenizer_ids))
    copyright_line = base_copyright(base_license)
    front = ["---", f"license: {LICENSE_ID}", "base_model:", f"- {base}", "base_model_relation: finetune",
             "pipeline_tag: image-text-to-text", "library_name: transformers", "language:", "- en", "---", ""]
    if moe is not None:
        head = moe_card_head(base=base, track=track, team_name=team_name, params=params, trim=trim, moe=moe,
                             tokenizer_ids=tokenizer_ids)
    else:
        head = [
            f"# MMBU Challenge Track {track} model (team {team_name})", "",
            f"A vision-language model for biomedical image understanding, fine-tuned from [{base}]"
            f"(https://huggingface.co/{base}) for the MMBU Challenge, Track {track}.", "",
            "## Base model", "",
            f"- Base: `{base}` (Apache-2.0), same architecture.",
            "- Changes: " + "; ".join(changes) + ".", "",
            "## Parameters", "",
            f"- {total:,} total, {total:,} active (dense; {counted}): {', '.join(parts)}.", ""]
    lines = front + head + [
        "## Licence", "",
        "- This model is licensed under the Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International "
        f"licence (CC BY-NC-SA 4.0; legal code in [`LICENSE`](LICENSE), {LICENSE_URL}). **Non-commercial use only.** "
        "Give appropriate credit, and license adapted versions that you share under CC BY-NC-SA 4.0 as well.",
        f"- The base model `{base}`" + (f" is {copyright_line} and is" if copyright_line else " is") +
        " licensed under the Apache License, Version 2.0; its licence text is kept in "
        f"[`{BASE_LICENSE_NAME}`]({BASE_LICENSE_NAME}). This model is a modified version of it (see Base model above)."]
    if disc is None:
        lines += ["", "## Training data", "", "- TODO: training data disclosure (package.submission --training-meta)."]
        return "\n".join(lines) + "\n"
    tiers = "; ".join(f"tier {t} ({TIERS[t]}): {_n(n)}" for t, n in disc["by_tier"].items())
    fams = ", ".join(f"{f} {n}" for f, n in disc["by_licence"].items())     # as TRAINING_DATA.md labels them
    reasons = []
    if disc["by_tier"].get("B"):
        reasons.append("part of the training data is licensed for non-commercial use only (tier B below)")
    if disc.get("tier_c_noncommercial"):
        reasons.append("the written permissions that we hold for tier C datasets were given for a release under a "
                       "non-commercial licence")
    if reasons:
        lines.append("- Why non-commercial: " + ", and ".join(reasons) + ", so the model is non-commercial too.")
    sharealike = _sharealike_line(disc)
    if sharealike:
        lines.append(sharealike)
    n_no = len(disc["no_holdout"])
    holdout = (f"- Holdout: for {_n(disc['n_holdout'])}, whole patients, cases, videos or other units selected by "
               "our holdout rule were kept out of training for internal validation (the rule may select no unit of a "
               "dataset, for example of a small one)" +
               (f"; {_n(n_no)} {'has' if n_no == 1 else 'have'} no holdout." if n_no else "."))
    entries = entries_phrase(disc)
    note = f" ({ENTRIES_NOTE}; this card and {DATA_LIST_NAME} count entries as datasets)" if "entries" in entries else ""
    lines += ["", "## Training data", "",
              f"- Fine-tuned on {disc['n_rows']:,} {''.join(_later(moe, 'examples_word'))}examples rendered from the labels and documentation of {entries}"
              f"{note}." + "".join(_later(moe, "sizes_sentence"))]
    lines += _later(moe, "repair_lines")
    ov = disc.get("mmbu_overlap")
    if ov:
        lines.append(f"- Overlap with MMBU: by our own mapping, {ov['n']:,} of the {disc['n_datasets']:,} dataset "
                     f"entries are or may be source datasets of MMBU{overlap_clause(ov)}; {OVERLAP_TAIL}.")
    n_meta = (disc.get("rows_per_task") or {}).get("metadata", 0)
    if disc.get("rows_per_task") is not None:
        lines.append("- Answers: the datasets' own labels" +
                     (f", except that the {n_meta:,} image-metadata examples take their answers from each dataset's "
                      f"documented properties ({META_FIELDS}){''.join(_later(moe, 'answers_note'))}, using the MMBU paper's metadata terms where it has one"
                      f"{''.join(_later(moe, 'by_label_note'))}"
                      if n_meta else "") + "; rationales are fixed template sentences." +
                     (" " + disc["label_makers"] if disc.get("label_makers") else ""))
    if disc.get("images"):
        lines.append(f"- Images: {disc['images']}.")
    lines += [_splits_line(disc, "".join(_later(moe, "more_cases"))), holdout]
    see = "; see Splits" if cross_use_sentence(disc) else ""
    excl = [f"for {_n(disc['n_excluded'])}, {EXCLUSION_TEXT} (the lists do not cover every overlap{see})"] \
        if disc["n_excluded"] else []
    u = len(disc.get("not_applied") or [])
    if u:
        excl.append(f"for {_n(u)}, the list of {OVERLAP_UNITS} was made after this model's training data was built, so "
                    f"it was not applied (named in {DATA_LIST_NAME})")
    lines += ["- Exclusions: " + "; ".join(excl + [f"for every dataset, {DEDUP_TEXT}"]) + ".",
              f"- Licence summary by tier: {tiers}. By licence: {fams}."]
    if disc["tier_c"]:
        n_c = len(disc["tier_c"])
        lines.append(f"- {'The tier C dataset is' if n_c == 1 else f'The {n_c:,} tier C datasets are'} used with the "
                     "permission or approved exception listed for each in "
                     f"[`{DATA_LIST_NAME}`]({DATA_LIST_NAME}).")
    lines.append(f"- Every dataset with its licence, tier, split, holdout, source and attribution: "
                 f"[`{DATA_LIST_NAME}`]({DATA_LIST_NAME}).")
    if teacher:
        lines.append(f"- Distillation teacher: {teacher}.")
    for g in generators:
        lines.append(f"- Synthetic text: {g}.")
    text = "\n".join(lines) + "\n"
    assert_public(text, CARD_NAME)
    return text
