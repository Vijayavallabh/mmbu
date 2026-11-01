"""Build the Duke-Breast-Cancer-MRI series allowlist (fetch_config.yaml duke_breast_mri.tcia.series_allowlist).

  uv run python -m data_engine.fetch_lists.duke_breast_mri_series   # writes duke_breast_mri_series.json beside it

The registry entries (duke_breast_mri_tumor, duke_breast_mri_molecular_subtype) use only the fat-saturated
pre-contrast and first post-contrast dynamic series ('Please select the fat saturated sequences only', dataset page),
so only those two series per patient are fetched (about a third of the 368 GB collection). Per patient, from the TCIA
series metadata (SeriesDescription):
  - 'pre/1st': exactly one non-'Ph' description containing the word 'pre' and exactly one containing '1st pass' (or
    starting with '1st ') -> those two (e.g. 'ax dyn pre' + 'ax dyn 1st pass', 'ax 3d dyn pre' + 'ax 3d dyn 1st pass');
  - 'base/Ph1': otherwise a description 'Ph1/<base>' whose '<base>' series also exists -> '<base>' (pre-contrast) and
    'Ph1/<base>' (e.g. 'ax 3d dyn' + 'Ph1/ax 3d dyn', 'Ax Vibrant MultiPhase' + 'Ph1/Ax Vibrant MultiPhase');
  - otherwise the patient is listed under 'unmatched' and nothing is fetched (duplicate or missing descriptions; the
    adapter can resolve them later from Breast-Cancer-MRI-filepath_filename-mapping.xlsx).
Non-fat-saturated T1 series, later post-contrast phases and SEG objects are never fetched.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

OUT = Path(__file__).with_name("duke_breast_mri_series.json")


def pick(series: list[dict]) -> tuple[dict, dict, str] | None:
    by = defaultdict(list)
    for r in series:
        by[r.get("SeriesDescription") or ""].append(r)
    names = list(by)
    pre = [d for d in names if re.search(r"\bpre\b", d, re.I) and not d.lower().startswith("ph")]
    post = [d for d in names if re.search(r"1st pass|^1st ", d, re.I)]
    if len(pre) == 1 and len(post) == 1 and len(by[pre[0]]) == 1 and len(by[post[0]]) == 1:
        return by[pre[0]][0], by[post[0]][0], "pre/1st"
    for d in names:
        if d.startswith("Ph1/") and d[4:] in by and len(by[d]) == 1 and len(by[d[4:]]) == 1:
            return by[d[4:]][0], by[d][0], "base/Ph1"
    return None


def build(rows: list[dict]) -> dict:
    per = defaultdict(list)
    for r in rows:
        per[r["PatientID"]].append(r)
    keep, unmatched = [], []
    for pid in sorted(per):
        got = pick(per[pid])
        if got is None:
            unmatched.append({"patient": pid, "descriptions": sorted(r.get("SeriesDescription") or "" for r in per[pid])})
            continue
        pre, post, rule = got
        for role, r in (("pre", pre), ("post_1", post)):
            keep.append({"uid": r["SeriesInstanceUID"], "patient": pid, "role": role, "rule": rule,
                         "description": r.get("SeriesDescription"), "bytes": int(float(r.get("FileSize") or 0))})
    return {"collection": "Duke-Breast-Cancer-MRI", "patients": len(per), "patients_kept": len(per) - len(unmatched),
            "series": keep, "unmatched": unmatched,
            "gb": round(sum(s["bytes"] for s in keep) / 1e9, 1)}


def main() -> int:
    from data_engine.fetchers import tcia_series
    res = build(tcia_series("Duke-Breast-Cancer-MRI", None))
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: res[k] for k in ("patients", "patients_kept", "gb")}), "unmatched", len(res["unmatched"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
