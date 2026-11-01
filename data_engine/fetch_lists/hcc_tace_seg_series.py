"""Build the HCC-TACE-Seg series allowlist (fetch_config.yaml hcc_tace_seg.tcia.series_allowlist).

  uv run python -m data_engine.fetch_lists.hcc_tace_seg_series   # writes hcc_tace_seg_series.json beside it

Only the pre-TACE study of each patient has masks: one DICOM SEG per patient (NBIA Modality SEG, SeriesDescription
'Segmentation', always in the patient's earliest study), drawn on one axial CT series of that study. The post-TACE
studies and the other series of the pre-TACE study have no masks and are never fetched. Two passes, each followed by
`uv run python -m data_engine.download hcc_tace_seg` (the TCIA fetcher skips series that already have a .done marker):
  1. No SEG on disk yet: the list holds the 105 SEG series (NBIA getSeries metadata only).
  2. SEGs on disk: each SEG's ReferencedSeriesSequence (header only, never pixel data) names the CT series it was drawn
     on. A referenced series is added when the NBIA metadata lists it as a CT series of the same patient and study
     (role 'ct'). When a SEG references a series the collection does not hold, every CT series of the SEG's study is
     added instead (role 'ct_unresolved'), so the adapter can resolve the frames by referenced SOP Instance UID or skip
     the patient; such SEGs are listed under 'unresolved'.
The tcia fetcher only narrows the registry manifest with this list (it never adds series).
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

OUT = Path(__file__).with_name("hcc_tace_seg_series.json")
COLLECTION = "HCC-TACE-Seg"
SEG_ROOT = Path("/home/prachh/work/mmbu/raw/hcc_tace_seg/_fetch/tcia")


def seg_references(path: Path) -> dict:
    """Header-only read of one SEG: its patient, study, series and the series / instances it references."""
    import pydicom
    ds = pydicom.dcmread(path, stop_before_pixels=True)
    series = [str(s.SeriesInstanceUID) for s in ds.get("ReferencedSeriesSequence") or []]
    instances = {str(i.ReferencedSOPInstanceUID) for s in ds.get("ReferencedSeriesSequence") or []
                 for i in s.get("ReferencedInstanceSequence") or []}
    frames = set()
    for fr in ds.get("PerFrameFunctionalGroupsSequence") or []:
        for d in fr.get("DerivationImageSequence") or []:
            for src in d.get("SourceImageSequence") or []:
                frames.add(str(src.ReferencedSOPInstanceUID))
    return {"patient": str(ds.PatientID), "study": str(ds.StudyInstanceUID), "seg": str(ds.SeriesInstanceUID),
            "series": series, "n_instances": len(instances), "n_frame_sources": len(frames),
            "frame_sources_outside_listed": len(frames - instances)}


def local_seg_references(root: Path, seg_uids: set[str]) -> dict[str, dict]:
    """{SEG series UID: seg_references} for the SEG series already fetched under root/<PatientID>/<UID>/."""
    out = {}
    for sdir in sorted(p for p in root.glob("*/*") if p.is_dir() and p.name in seg_uids):
        if not (sdir / ".done").exists():
            continue
        files = sorted(sdir.glob("*.dcm"))
        if len(files) == 1:
            out[sdir.name] = seg_references(files[0])
    return out


def _item(r: dict, role: str) -> dict:
    return {"uid": r["SeriesInstanceUID"], "patient": r["PatientID"], "role": role, "study": r["StudyInstanceUID"],
            "description": r.get("SeriesDescription"), "images": int(r.get("ImageCount") or 0),
            "bytes": int(float(r.get("FileSize") or 0))}


def build(rows: list[dict], refs: dict[str, dict]) -> dict:
    """rows: NBIA getSeries rows of the collection; refs: {SEG series UID: seg_references(...)} of the SEGs on disk."""
    by_uid = {r["SeriesInstanceUID"]: r for r in rows}
    segs = sorted((r for r in rows if r.get("Modality") == "SEG"), key=lambda r: (r["PatientID"], r["SeriesInstanceUID"]))
    study_ct = defaultdict(list)
    for r in rows:
        if r.get("Modality") == "CT":
            study_ct[(r["PatientID"], r["StudyInstanceUID"])].append(r)
    keep, unresolved, pending, seen = [], [], [], set()

    def add(r, role):
        if r["SeriesInstanceUID"] not in seen:
            seen.add(r["SeriesInstanceUID"])
            keep.append(_item(r, role))
    for s in segs:
        add(s, "seg")
        ref = refs.get(s["SeriesInstanceUID"])
        if ref is None:
            pending.append(s["PatientID"])
            continue
        if ref["patient"] != s["PatientID"] or ref["study"] != s["StudyInstanceUID"]:
            raise ValueError(f"{s['PatientID']}: SEG header patient/study differ from the NBIA metadata")
        ok = [by_uid[u] for u in ref["series"] if u in by_uid and by_uid[u].get("Modality") == "CT"
              and by_uid[u]["PatientID"] == s["PatientID"] and by_uid[u]["StudyInstanceUID"] == s["StudyInstanceUID"]]
        if ref["series"] and len(ok) == len(ref["series"]):
            for r in ok:
                add(r, "ct")
            continue
        cands = sorted(study_ct[(s["PatientID"], s["StudyInstanceUID"])], key=lambda r: r["SeriesInstanceUID"])
        unresolved.append({"patient": s["PatientID"], "seg": s["SeriesInstanceUID"], "referenced": ref["series"],
                           "fetched_instead": [r["SeriesInstanceUID"] for r in cands]})
        for r in cands:
            add(r, "ct_unresolved")
    return {"collection": COLLECTION, "patients": len({s["PatientID"] for s in segs}),
            "seg_series": len(segs), "ct_series": sum(i["role"] != "seg" for i in keep),
            "series": keep, "unresolved": unresolved, "segs_not_on_disk": pending,
            "gb": round(sum(i["bytes"] for i in keep) / 1e9, 2)}


def main() -> int:
    from data_engine.fetchers import tcia_series
    rows = tcia_series(COLLECTION, None)
    seg_uids = {r["SeriesInstanceUID"] for r in rows if r.get("Modality") == "SEG"}
    res = build(rows, local_seg_references(SEG_ROOT, seg_uids) if SEG_ROOT.is_dir() else {})
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: res[k] for k in ("patients", "seg_series", "ct_series", "gb")}),
          "unresolved", [u["patient"] for u in res["unresolved"]], "segs_not_on_disk", len(res["segs_not_on_disk"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
