"""Merge discovery-agent rows into data_engine/registry/candidates.csv (feat-009).

- Dedupe by normalized name / source URL across partitions (union of list memberships and evidence).
- Mark excluded (license/contamination) and credentialed datasets; never drop silently (status column).
- Datasets first released on/after 2026-06-04 (after MMBU curation) -> role 'msv_ood' (held out, not trained).
- Score = (1 + #public lists) * log2(1 + n_classes) * weak-area weight * access weight * task weight.
  Hidden-set weak areas (organizer-published leaderboard aggregates): MRI, CT, oncology, surgery.

  uv run python -m data_engine.registry.merge_candidates --workflow-output <wf .output json> [--out candidates.csv]
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import math
import re
from collections import defaultdict
from datetime import date
from pathlib import Path

from data_engine.guard import ComplianceError, assert_dataset_not_excluded, rules

CUTOFF = date(2026, 6, 4)
OUT_DEFAULT = Path(__file__).resolve().parent / "candidates.csv"
FIELDS = ["key", "name", "aliases", "role", "status", "score", "modality", "submodality", "domain", "body_part",
          "task_types", "n_classes", "n_images", "class_names_sample", "license", "license_url", "access",
          "approx_size_gb", "official_splits", "release_date", "in_public_lists", "source_url", "hf_id",
          "partitions", "evidence_urls", "notes"]


def norm_key(name: str) -> str:
    s = name.lower()
    s = re.sub(r"\(.*?\)", "", s)
    s = re.sub(r"[^a-z0-9]+", "", s)
    return s


def _int(x) -> int:
    m = re.search(r"\d[\d,]*", str(x or ""))
    return int(m.group(0).replace(",", "")) if m else 0


def _date(s: str | None):
    if not s:
        return None
    m = re.match(r"(\d{4})(?:-(\d{1,2}))?(?:-(\d{1,2}))?", s.strip())
    if not m:
        return None
    y, mo, d = int(m.group(1)), int(m.group(2) or 1), int(m.group(3) or 1)
    try:
        return date(y, mo, d)
    except ValueError:
        return date(y, 1, 1)


def weak_weight(r: dict) -> float:
    mod = (r.get("modality") or "").lower()
    dom = (r.get("domain") or "").lower()
    sub = (r.get("submodality") or "").lower()
    w = 1.0
    if "mri" in mod or "magnetic" in mod:
        w *= 1.5
    if mod.startswith("ct") or "computed" in mod:
        w *= 1.3
    if "oncolog" in dom or "tumor" in dom or "cancer" in dom:
        w *= 1.3
    if "surg" in dom or "laparo" in sub:
        w *= 1.2
    return w


def access_weight(a: str) -> float:
    a = (a or "").lower()
    if "credential" in a:
        return 0.0
    if "request" in a:
        return 0.4
    if "competition" in a:
        return 0.5
    if "regist" in a:
        return 0.7
    return 1.0


def task_weight(tasks) -> float:
    t = {str(x).lower() for x in tasks or []}
    w = 1.0
    if any("detect" in x for x in t):
        w += 0.3
    if any("segment" in x for x in t):
        w += 0.3
    return w


def _unescape(v):
    if isinstance(v, str):
        return html.unescape(v)
    if isinstance(v, list):
        return [_unescape(x) for x in v]
    return v


def load_rows(path: Path) -> list[dict]:
    d = json.loads(path.read_text())
    res = d.get("result", d)
    rows = []
    for part in res:
        for r in part.get("rows", []):
            r = {k: _unescape(v) for k, v in r.items()}
            r["_partition"] = part.get("partition", "?")
            rows.append(r)
    return rows


def merge(rows: list[dict]) -> list[dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    url_to_key: dict[str, str] = {}
    for r in rows:
        k = norm_key(r.get("name", ""))
        url = (r.get("source_url") or "").rstrip("/").lower()
        if url and url in url_to_key:
            k = url_to_key[url]
        if url:
            url_to_key.setdefault(url, k)
        groups[k].append(r)
    denied = rules()["forbidden_hf_repos"] + rules()["forbidden_mirrors"]
    out = []
    for k, rs in groups.items():
        base = max(rs, key=lambda r: (_int(r.get("n_classes")), len(r.get("evidence_urls") or [])))
        lists = sorted({x for r in rs for x in (r.get("in_public_lists") or [])})
        ev = sorted({x for r in rs for x in (r.get("evidence_urls") or [])})
        parts = sorted({r["_partition"] for r in rs})
        status, role = "candidate", "train"
        try:
            assert_dataset_not_excluded(base.get("name", ""))
        except ComplianceError:
            status = "excluded"
        hf = base.get("hf_id") or ""
        import fnmatch
        if hf and any(fnmatch.fnmatch(hf, p) for p in denied):
            hf = f"DENYLISTED:{hf}"
        if "credential" in (base.get("access") or "").lower():
            status = "excluded_credentialed"
        rd = _date(base.get("release_date"))
        if rd and rd >= CUTOFF:
            role = "msv_ood"
        n_cls = _int(base.get("n_classes"))
        score = (1 + len(lists)) * math.log2(2 + n_cls) * weak_weight(base) * access_weight(base.get("access")) \
            * task_weight(base.get("task_types"))
        if status != "candidate":
            score = 0.0
        out.append({
            "key": k, "name": base.get("name", ""), "aliases": "; ".join(sorted({r.get("aliases", "") for r in rs if r.get("aliases")})),
            "role": role, "status": status, "score": round(score, 3), "modality": base.get("modality", ""),
            "submodality": base.get("submodality", ""), "domain": base.get("domain", ""), "body_part": base.get("body_part", ""),
            "task_types": ";".join(sorted({str(t) for r in rs for t in (r.get("task_types") or [])})),
            "n_classes": n_cls, "n_images": base.get("n_images", ""), "class_names_sample": base.get("class_names_sample", ""),
            "license": base.get("license", ""), "license_url": base.get("license_url", ""), "access": base.get("access", ""),
            "approx_size_gb": base.get("approx_size_gb", ""), "official_splits": base.get("official_splits", ""),
            "release_date": base.get("release_date", ""), "in_public_lists": ";".join(lists),
            "source_url": base.get("source_url", ""), "hf_id": hf, "partitions": ";".join(parts),
            "evidence_urls": " ".join(ev[:6]), "notes": " | ".join(sorted({r.get("notes", "") for r in rs if r.get("notes")}))[:600],
        })
    out.sort(key=lambda r: (-r["score"], r["key"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workflow-output", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    a = ap.parse_args()
    rows = load_rows(a.workflow_output)
    merged = merge(rows)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(merged)
    by_status = defaultdict(int)
    for r in merged:
        by_status[(r["status"], r["role"])] += 1
    print(f"{len(rows)} raw rows -> {len(merged)} unique datasets -> {a.out}")
    print(dict(by_status))


if __name__ == "__main__":
    main()
