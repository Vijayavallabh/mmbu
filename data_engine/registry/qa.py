"""Registry QA beyond schema validation (feat-010): flags for human review before registry v1 is committed.

  uv run python -m data_engine.registry.qa [paths...]

Checks (warnings, not schema errors):
- question.context follows the MMBU full-context rules: no class names, malignancy terms or acronyms
- label targets only reorder/expand/clean the native string; true renames are listed for review (no merges/splits)
- duplicate natives / targets within a dataset
- licence tier consistent with the terms (NC terms cannot be tier A); NC licences tagged nc_hidden_only
  unless the dataset is a confirmed source
- provenance looks like a URL or citation; metadata body_part / specimen present
"""
from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

import yaml

REG = Path(__file__).resolve().parent
MALIGNANCY = {"cancer", "cancerous", "carcinoma", "malignant", "malignancy", "benign", "tumor", "tumour", "neoplasm",
              "neoplastic", "metastasis", "metastatic", "lymphoma", "leukemia", "leukaemia", "melanoma", "sarcoma",
              "adenocarcinoma", "glioma", "glioblastoma", "dysplasia", "abnormal", "disease", "diseased"}
# 'lesion' / 'pathology' are allowed: every ISIC class is a lesion type and 'histopathology' names the modality,
# so neither reveals the answer (the paper's rule targets answer-revealing disease and malignancy terms).
ACRONYM_OK = {"H&E", "HE", "RGB", "3D", "2D", "T1", "T2", "X"}          # stain / sequence names the paper itself uses
NC_PAT = re.compile(r"\bNC\b|non-?commercial|research (purposes )?only|research use only", re.I)


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", s.lower())


ORDINALS = {"first": "1", "second": "2", "third": "3", "fourth": "4", "fifth": "5"}
LATIN = {"clavicula": "clavicle", "vena": "vein", "vertebrae": "vertebra", "costa": "rib", "autochthon": "autochthonous"}


def _tokens(s: str) -> list[str]:
    out = []
    for t in re.findall(r"[a-z]+|[0-9]+", s.lower()):
        t = ORDINALS.get(t, LATIN.get(t, t))
        if t in ("st", "nd", "rd", "th"):
            continue
        if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]
        out.append(t)
    return out


def label_change(native: str, target: str) -> str:
    """identical | reordered | expansion | code_expansion | rename. Only 'rename' needs review (possible
    merge/split/relabel). code_expansion: native is a short documented code such as 'BAS' (basophil)."""
    if _norm(native) == _norm(target):
        return "identical"
    if re.fullmatch(r"[A-Z0-9]{2,5}", native.strip()):
        return "code_expansion"
    n, t = _tokens(native), _tokens(target)
    if sorted(n) == sorted(t):
        return "reordered"
    if set(n) <= set(t):
        return "expansion"
    return "rename"


def check_entry(d: dict, path: str = "<entry>") -> list[str]:
    w = []
    ctx = d["question"]["context"]
    ctx_tokens = re.findall(r"[A-Za-z0-9&+\-]+", ctx)
    low = {t.lower() for t in ctx_tokens}
    bad = sorted(low & MALIGNANCY)
    if bad:
        w.append(f"{path}: context contains disease/malignancy terms {bad}")
    acr = sorted({t for t in ctx_tokens if len(t) >= 2 and t.isupper() and t not in ACRONYM_OK})
    if acr:
        w.append(f"{path}: context contains acronyms {acr}")
    site = str(d["metadata"].get("body_part") or "").lower()
    for lab in d["labels"]:
        for s in {lab["native"], lab["target"]}:
            if s.lower() == site or s.lower() in site.split(" and "):
                continue                       # naming the anatomical site is required by the full-context rule
            if len(_norm(s)) >= 4 and re.search(r"\b" + re.escape(s.lower()) + r"\b", ctx.lower()):
                w.append(f"{path}: context names class {s!r}")
        if label_change(lab["native"], lab["target"]) == "rename":
            w.append(f"{path}: target {lab['target']!r} renames native {lab['native']!r} (review: no merges/splits)")
        prov = str(lab.get("provenance", ""))
        if not (prov.startswith("http") or re.search(r"\(\d{4}\)|et al|doi|arxiv|README|Table|Fig|\.(json|csv|txt|xlsx|pdf|mat)\b|manual",
                                                    prov, re.I)):
            w.append(f"{path}: label {lab['native']!r} provenance is not a URL/citation: {prov[:60]!r}")
    for key in ("native", "target"):
        dup = [k for k, c in Counter(l[key] for l in d["labels"]).items() if c > 1]
        if dup:
            w.append(f"{path}: duplicate label {key}s {dup}")
    lic = d["license"]
    terms = f"{lic.get('terms', '')} {lic.get('evidence', '')}"
    permissive = re.search(r"commercial (or|and) non-?commercial|any (commercial|purpose)", lic.get("terms", ""), re.I)
    is_nc = bool(NC_PAT.search(lic.get("terms", ""))) and not permissive
    if lic.get("tier") == "A" and is_nc:
        w.append(f"{path}: tier A but terms look non-commercial: {lic.get('terms')!r}")
    if is_nc and d["mmbu_source_risk"] not in ("nc_hidden_only", "confirmed_source"):
        w.append(f"{path}: NC licence should be tagged nc_hidden_only (is {d['mmbu_source_risk']})")
    if lic.get("commercial_ok") is True and is_nc:
        w.append(f"{path}: commercial_ok true contradicts NC terms")
    if "no derivative" in terms.lower() or re.search(r"\bND\b", lic.get("terms", "")):
        if lic.get("tier") != "C":
            w.append(f"{path}: no-derivatives terms must be tier C")
    m = d["metadata"]
    for k in ("body_part", "specimen"):
        if not m.get(k):
            w.append(f"{path}: metadata.{k} missing")
    return w


def main(argv: list[str]) -> int:
    paths = [Path(p) for p in argv] or sorted((REG / "datasets").glob("*.yaml"))
    warns = []
    for p in paths:
        warns += check_entry(yaml.safe_load(p.read_text()), p.name)
    for x in warns:
        print(x)
    print(f"registry QA: {len(paths)} file(s), {len(warns)} warning(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
