"""Build the NSCLC-Radiomics series allowlist (fetch_config.yaml nsclc_radiomics.tcia.series_allowlist).

  uv run python -m data_engine.fetch_lists.nsclc_radiomics_series   # writes nsclc_radiomics_series.json beside it

The registry entries (nsclc_radiomics_structures, nsclc_radiomics_histology) read the planning CT and its RTSTRUCT
(clinical contours) only. The Version 4 manifest also lists one DICOM SEG per patient (421 dcmqi conversions of the same
seven ROIs, 8.24 GB), which the adapter does not read, so only the CT and RTSTRUCT series are fetched: from the NBIA
getSeries metadata, every series of Modality CT or RTSTRUCT. A patient is listed under 'unmatched' (nothing fetched)
unless it has exactly one series of each. The tcia fetcher only narrows the registry manifest with this list (it never
adds series), and the collection has no official test material.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

OUT = Path(__file__).with_name("nsclc_radiomics_series.json")
COLLECTION = "NSCLC-Radiomics"
KEEP = ("CT", "RTSTRUCT")


def build(rows: list[dict]) -> dict:
    """rows: NBIA getSeries rows of the collection -> allowlist {"series": [{"uid", "patient", "role", ...}], ...}."""
    per = defaultdict(lambda: defaultdict(list))
    for r in rows:
        per[r["PatientID"]][r.get("Modality")].append(r)
    keep, unmatched = [], []
    for pid in sorted(per):
        mods = per[pid]
        if any(len(mods.get(m, [])) != 1 for m in KEEP):
            unmatched.append({"patient": pid, "modalities": {m: len(v) for m, v in sorted(mods.items())}})
            continue
        for m in KEEP:
            r = mods[m][0]
            keep.append({"uid": r["SeriesInstanceUID"], "patient": pid, "role": m.lower(),
                         "study": r.get("StudyInstanceUID"), "images": int(r.get("ImageCount") or 0),
                         "bytes": int(float(r.get("FileSize") or 0))})
    return {"collection": COLLECTION, "patients": len(per), "patients_kept": len(per) - len(unmatched),
            "ct_series": sum(s["role"] == "ct" for s in keep), "rtstruct_series": sum(s["role"] == "rtstruct" for s in keep),
            "series": keep, "unmatched": unmatched, "gb": round(sum(s["bytes"] for s in keep) / 1e9, 2)}


def main() -> int:
    from data_engine.fetchers import tcia_series
    res = build(tcia_series(COLLECTION, None))
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: res[k] for k in ("patients", "patients_kept", "ct_series", "rtstruct_series", "gb")}),
          "unmatched", [u["patient"] for u in res["unmatched"]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
