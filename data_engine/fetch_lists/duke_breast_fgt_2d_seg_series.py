"""Fetches of the Duke-Breast-Cancer-MRI '2D Breast and FGT MRI Segmentations' (registry duke_breast_mri_breast_fgt_2d).

  uv run python -m data_engine.fetch_lists.duke_breast_fgt_2d_seg_series fetch      # step 1: ID lists, SEG series
  uv run python -m data_engine.fetch_lists.duke_breast_fgt_2d_seg_series allowlist  # step 2a: SEG + cited MR series list
  uv run python -m data_engine.fetch_lists.duke_breast_fgt_2d_seg_series fetch-mr   # step 2b: the listed MR series

Step 1 (done 2026-11-26; ledger approval of registry batch 4 item 6g: an INSPECT-ONLY download of the 23 MB SEG-only
package, so the meaning of the 'Fatty tissue of breast' segment could be decided before any training use). Only these
approved refs of the entry are requested, each through registry.ledger.assert_download_allowed:
  - train_ids.csv and test_ids.csv (TCIA 'Train Ids' / 'Test Ids' rows, a few hundred bytes each): the official subject
    split, needed BEFORE the download so that no test subject's SEG object is fetched;
  - BreastAndFGT_MRI_SEG_only_20220609.tcia (the SEG-only manifest, 127 series) through fetchers.tcia_fetch with
    allow_uids = the SEG series of the 100 official TRAIN subjects (TCIA NBIA series metadata: PatientID per series).
The SEG allowlist is written to duke_breast_fgt_2d_seg_series.json beside this file.

Step 2 (user decision 2026-11-26 after the inspection, recorded in the ledger note: train only 'Mammary Fibroglandular
Tissue', drop 'Fatty tissue of breast', fetch only the MR series the train subjects' SEG objects reference):
  allowlist  reads the header (never the pixel data) of each train SEG on disk: every frame of the FGT segment names its
             source instance (DerivationImageSequence -> SourceImageSequence), and the SEG's ReferencedSeriesSequence
             names the series holding it. The cited series must be an MR series of the same patient and study in the
             NBIA getSeries metadata. Writes duke_breast_fgt_2d_series.json = the 100 train SEG series + the cited MR
             series (fetch_config duke_breast_cancer_mri.tcia.series_allowlist, so any TCIA run of the group, also of the
             368 GB image manifest, can fetch only these series). Series cited only by 'fat' frames are listed, not fetched.
  fetch-mr   the image manifest Duke-Breast-Cancer-MRI_v2_20220609.tcia (approved ref) through fetchers.run_fetcher, i.e.
             the TCIA fetcher with that fetch_config block; refuses to run unless the block names that list.
Never requested: any series of the 27 test subjects, every MR series no train SEG cites, the NRRD copy on Faspex (all 127
subjects; fetch_config duke_breast_cancer_mri.aspera excludes everything) and the filepath mapping (not needed: the SEG
objects reference their source instances). data_engine.download is not used for this entry: it would try every ref of
the entry. Each run is appended to <raw>/download_log.jsonl in data_engine.download's format.
"""
from __future__ import annotations

import csv
import io
import json
import sys
import time
from collections import Counter
from pathlib import Path

ENTRY = "duke_breast_mri_breast_fgt_2d"
COLLECTION = "Duke-Breast-Cancer-MRI"
OUT = Path(__file__).with_name("duke_breast_fgt_2d_seg_series.json")
OUT_ALL = Path(__file__).with_name("duke_breast_fgt_2d_series.json")
SEG_MANIFEST = "BreastAndFGT_MRI_SEG_only_20220609.tcia"
IMAGE_MANIFEST = "Duke-Breast-Cancer-MRI_v2_20220609.tcia"
GROUP = "duke_breast_cancer_mri"
FGT = "Mammary Fibroglandular Tissue"


def read_ids(text: str) -> list[str]:
    """Subject ids of a TCIA id list: one per line; the first line '0' is a header artifact (registry adapter_args)."""
    rows = [r[0].strip() for r in csv.reader(io.StringIO(text)) if r and r[0].strip()]
    if rows and rows[0] == "0":
        rows = rows[1:]
    if not rows or any(not r.startswith("Breast_MRI_") for r in rows):
        raise ValueError(f"unexpected id list: {rows[:3]}")
    return rows


def select(manifest_uids: list[str], series: list[dict], train: list[str], test: list[str]) -> dict:
    """The manifest's SEG series of train subjects; raises when the id lists overlap, a manifest series has no metadata
    or is not SEG, or a train subject has no series."""
    if set(train) & set(test):
        raise ValueError(f"train and test ids overlap: {sorted(set(train) & set(test))[:3]}")
    meta = {r["SeriesInstanceUID"]: r for r in series}
    keep, test_series, other = [], 0, []
    for uid in manifest_uids:
        r = meta.get(uid)
        if r is None or r.get("Modality") != "SEG":
            raise ValueError(f"manifest series {uid} has no SEG metadata in {COLLECTION}")
        pid = r["PatientID"]
        if pid in test:
            test_series += 1
        elif pid in train:
            keep.append({"uid": uid, "patient": pid, "description": r.get("SeriesDescription"),
                         "bytes": int(float(r.get("FileSize") or 0))})
        else:
            other.append(pid)
    missing = sorted(set(train) - {k["patient"] for k in keep})
    if other or missing:
        raise ValueError(f"manifest subjects outside both id lists {other[:3]}; train subjects without a series {missing[:3]}")
    return {"collection": COLLECTION, "manifest": SEG_MANIFEST, "manifest_series": len(manifest_uids),
            "train_subjects": len(train), "test_subjects": len(test), "test_series_excluded": test_series,
            "series": sorted(keep, key=lambda k: k["patient"]), "bytes": sum(k["bytes"] for k in keep)}


def fetch() -> dict:
    from data_engine import fetchers as F
    from data_engine.download import RAW, check_budget, fetch_http, raw_dir
    from data_engine.guard import assert_dataset_not_excluded
    from data_engine.registry.ledger import assert_download_allowed, load_entries
    entry = load_entries()[ENTRY]
    assert_dataset_not_excluded(entry["name"])
    refs = {Path(str(r["ref"])).name: str(r["ref"]) for r in entry["source"]["download"]}
    dest = raw_dir(entry, RAW)
    log = {"dataset_id": ENTRY, "group": dest.name, "files": [], "human_actions": [], "skipped": [], "flags": [],
           "deferred": [], "tool": "data_engine.fetch_lists.duke_breast_fgt_2d_seg_series (inspect-only)"}
    ids = {}
    for name in ("train_ids.csv", "test_ids.csv"):
        url = refs[name]
        assert_download_allowed(ENTRY, url)
        out = dest / "_downloads" / name
        if not out.exists():
            fetch_http(url, out)
        ids[name] = read_ids(out.read_text())
        log["files"].append({"ref": url, "file": name, "bytes": out.stat().st_size, "ids": len(ids[name])})
    url = refs[SEG_MANIFEST]
    assert_download_allowed(ENTRY, url)
    tdest = dest / "_fetch" / "tcia"
    man = tdest / "_manifests" / SEG_MANIFEST
    if not man.exists():
        F._curl(url, man)
    plan = select(F.parse_tcia_manifest(man.read_text()), F.tcia_series(COLLECTION, "SEG"),
                  ids["train_ids.csv"], ids["test_ids.csv"])
    OUT.write_text(json.dumps(plan, indent=1) + "\n")
    allow = {s["uid"] for s in plan["series"]}
    got = F.tcia_fetch(url, tdest, COLLECTION, "SEG", max_bytes=0.1e9, budget=lambda gb: check_budget(gb),
                       allow_uids=allow)
    log["files"].append({"ref": url, "method": "tcia", "items": len(got), "allowlist": OUT.name,
                         "test_series_excluded": plan["test_series_excluded"], "bytes_declared": plan["bytes"],
                         "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
    log["skipped"] += [f"not requested (inspect-only scope): {refs[n]}" for n in refs
                       if n not in ("train_ids.csv", "test_ids.csv", SEG_MANIFEST)]
    with open(dest / "download_log.jsonl", "a") as f:
        f.write(json.dumps(log) + "\n")
    return {k: v for k, v in plan.items() if k != "series"} | {"fetched_series": len(got)}


# ---- step 2: the MR series the train SEG objects cite -----------------------------------------------------------------
def seg_header(path: Path) -> dict:
    """Header-only read of one SEG object (never its pixel data): patient, study, SEG series, the instances each
    ReferencedSeriesSequence item lists, and per frame its segment label and source instances."""
    import pydicom
    ds = pydicom.dcmread(path, stop_before_pixels=True)
    labels = {int(s.SegmentNumber): str(s.get("SegmentLabel", "")).strip() for s in ds.get("SegmentSequence") or []}
    series = {str(s.SeriesInstanceUID): sorted(str(i.ReferencedSOPInstanceUID)
                                               for i in s.get("ReferencedInstanceSequence") or [])
              for s in ds.get("ReferencedSeriesSequence") or []}
    frames = []
    for fr in ds.get("PerFrameFunctionalGroupsSequence") or []:
        seg = int(fr.SegmentIdentificationSequence[0].ReferencedSegmentNumber)
        frames.append({"label": labels.get(seg, ""),
                       "sources": sorted({str(s.ReferencedSOPInstanceUID) for d in fr.get("DerivationImageSequence") or []
                                          for s in d.get("SourceImageSequence") or []})})
    return {"patient": str(ds.get("PatientID", "")), "study": str(ds.get("StudyInstanceUID", "")),
            "seg": str(ds.get("SeriesInstanceUID", "")), "modality": str(ds.get("Modality", "")), "series": series,
            "frames": frames}


def local_seg_headers(root: Path, seg_plan: dict, test: list[str]) -> dict[str, dict]:
    """{SEG series UID: seg_header} for the step-1 SEG series on disk (root/<PatientID>/<UID>/ with a .done marker and
    one .dcm file). A test subject's folder is refused by name, before any file in it is opened."""
    out, te = {}, set(test)
    for s in seg_plan["series"]:
        if s["patient"] in te:
            raise ValueError(f"{s['patient']} is an official test subject")
        sdir = root / s["patient"] / s["uid"]
        files = sorted(sdir.glob("*.dcm")) if (sdir / ".done").exists() else []
        if len(files) == 1:
            out[s["uid"]] = seg_header(files[0])
    return out


def _series_item(r: dict, role: str, **extra) -> dict:
    return {"uid": r["SeriesInstanceUID"], "patient": r["PatientID"], "role": role, "study": r.get("StudyInstanceUID"),
            "description": r.get("SeriesDescription"), "images": int(r.get("ImageCount") or 0),
            "bytes": int(float(r.get("FileSize") or 0)), **extra}


def build_series(seg_plan: dict, headers: dict[str, dict], rows: list[dict], train: list[str], test: list[str]) -> dict:
    """The combined allowlist: each train SEG series of seg_plan (step 1) plus the series its FGT frames cite.
    headers: {SEG series UID: seg_header}; rows: NBIA getSeries rows of the collection. A cited instance must be listed in
    the SEG's ReferencedSeriesSequence, and its series must be an MR series of the SEG's patient and study. Raises when a
    subject is a test subject or on neither list, a train SEG is not on disk, or any reference does not resolve."""
    tr, te = set(train), set(test)
    if tr & te:
        raise ValueError(f"train and test ids overlap: {sorted(tr & te)[:3]}")
    by = {r["SeriesInstanceUID"]: r for r in rows}
    items, frames, fat_only, no_fgt = [], Counter(), [], []
    for s in seg_plan["series"]:
        pid, uid = s["patient"], s["uid"]
        if pid in te or pid not in tr:
            raise ValueError(f"{pid}: SEG {uid} is not a train subject's")
        h, r = headers.get(uid), by.get(uid)
        if h is None:
            raise ValueError(f"{pid}: train SEG {uid} is not on disk")
        if r is None or r.get("Modality") != "SEG" or r.get("PatientID") != pid:
            raise ValueError(f"{pid}: SEG {uid} has no SEG metadata of this patient in {COLLECTION}")
        if (h["modality"], h["patient"], h["seg"], h["study"]) != ("SEG", pid, uid, r.get("StudyInstanceUID")):
            raise ValueError(f"{pid}: SEG {uid} header differs from the NBIA metadata")
        owner = {i: ser for ser, insts in h["series"].items() for i in insts}
        cited: Counter = Counter()
        for f in h["frames"]:
            frames[f["label"] or "?"] += 1
            if f["label"] != FGT:
                continue
            if not f["sources"] or any(i not in owner for i in f["sources"]):
                raise ValueError(f"{pid}: an FGT frame cites no instance, or one outside the ReferencedSeriesSequence")
            cited.update({owner[i] for i in f["sources"]})
        items.append(_series_item(r, "seg"))
        if not cited:
            no_fgt.append(pid)
        for ser in sorted(cited):
            m = by.get(ser)
            if m is None or m.get("Modality") != "MR" or m.get("PatientID") != pid or \
                    m.get("StudyInstanceUID") != h["study"]:
                raise ValueError(f"{pid}: cited series {ser} is not an MR series of this patient and study")
            items.append(_series_item(m, "mr", seg=uid, fgt_frames=cited[ser]))
        fat_only += [{"patient": pid, "series": ser} for ser in sorted(set(h["series"]) - set(cited))]
    mr = [i for i in items if i["role"] == "mr"]
    return {"collection": COLLECTION, "entry": ENTRY,
            "rule": "the 100 official TRAIN subjects' SEG series (step 1) + the MR series their 'Mammary Fibroglandular "
                    "Tissue' frames cite (SourceImageSequence -> ReferencedSeriesSequence; NBIA: MR, same patient and "
                    "study); no series of a test subject, no MR series that no FGT frame cites",
            "train_subjects": len(tr), "test_subjects": len(te), "seg_series": len(items) - len(mr),
            "mr_series": len(mr), "mr_images": sum(i["images"] for i in mr), "mr_bytes": sum(i["bytes"] for i in mr),
            "gb": round(sum(i["bytes"] for i in items) / 1e9, 2), "frames_by_label": dict(sorted(frames.items())),
            "mr_descriptions": dict(Counter(i["description"] for i in mr).most_common()),
            "subjects_without_fgt_frames": no_fgt, "fat_only_series_not_fetched": fat_only,
            "test_patients": sorted(te), "series": items}


def _ids(dest: Path) -> dict[str, list[str]]:
    return {n: read_ids((dest / "_downloads" / n).read_text()) for n in ("train_ids.csv", "test_ids.csv")}


def allowlist() -> dict:
    """Step 2a: build duke_breast_fgt_2d_series.json from the SEG headers on disk and the NBIA metadata (no download)."""
    from data_engine import fetchers as F
    from data_engine.download import RAW, raw_dir
    from data_engine.guard import assert_not_quarantined
    from data_engine.registry.ledger import load_entries
    dest = raw_dir(load_entries()[ENTRY], RAW)
    assert_not_quarantined(dest)
    ids = _ids(dest)
    seg_plan = json.loads(OUT.read_text())
    headers = local_seg_headers(dest / "_fetch" / "tcia", seg_plan, ids["test_ids.csv"])
    doc = build_series(seg_plan, headers, F.tcia_series(COLLECTION, None), ids["train_ids.csv"], ids["test_ids.csv"])
    OUT_ALL.write_text(json.dumps(doc, indent=1) + "\n")
    return {k: v for k, v in doc.items() if k not in ("series", "test_patients", "fat_only_series_not_fetched")}


def check_fetch_config(cfg: dict) -> None:
    """The group's tcia block must name the combined list and no modality filter (the list holds SEG and MR series)."""
    t = (cfg.get(GROUP) or {}).get("tcia") or {}
    if t.get("series_allowlist") != f"fetch_lists/{OUT_ALL.name}" or t.get("modality"):
        raise ValueError(f"fetch_config {GROUP}.tcia must name series_allowlist fetch_lists/{OUT_ALL.name} and no modality")


def fetch_mr() -> dict:
    """Step 2b: the listed series of the image manifest through the TCIA fetcher (fetch_config block), then a check that
    every listed MR series is complete (.done marker, ImageCount files)."""
    from data_engine import fetchers as F
    from data_engine.download import RAW, check_budget, raw_dir
    from data_engine.guard import assert_dataset_not_excluded
    from data_engine.registry.ledger import assert_download_allowed, load_entries
    entry = load_entries()[ENTRY]
    assert_dataset_not_excluded(entry["name"])
    check_fetch_config(F.load_config())
    doc = json.loads(OUT_ALL.read_text())
    refs = {Path(str(r["ref"])).name: str(r["ref"]) for r in entry["source"]["download"]}
    url = refs[IMAGE_MANIFEST]
    assert_download_allowed(ENTRY, url)
    dest = raw_dir(entry, RAW)
    tdest = dest / "_fetch" / "tcia"
    t0 = time.strftime("%Y-%m-%dT%H:%M:%S")
    try:                      # byte cap 1.5 x the list's declared size (run_fetcher); budget: raw cap and /home floor
        res = F.run_fetcher("tcia", url, GROUP, tdest, max(1.0, doc["gb"]), lambda gb: check_budget(gb))
    except F.FetchError as e:                    # some series failed: logged below, a rerun resumes (.done markers)
        res = {"ref": url, "method": "tcia", "error": str(e)[:300]}
    done, short = 0, []
    for i in doc["series"]:
        sdir = tdest / i["patient"] / i["uid"]
        if i["role"] != "mr" or not (sdir / ".done").exists():
            continue
        done += 1
        if len(list(sdir.glob("*.dcm"))) != i["images"]:
            short.append(i["uid"])
    log = {"dataset_id": ENTRY, "group": dest.name, "human_actions": [], "flags": [], "deferred": [],
           "tool": "data_engine.fetch_lists.duke_breast_fgt_2d_seg_series fetch-mr (training approval 2026-11-26: "
                   "FGT label only)",
           "files": [{**res, "allowlist": OUT_ALL.name, "mr_series_listed": doc["mr_series"], "mr_series_done": done,
                      "mr_series_file_count_differs": short, "bytes_declared": doc["mr_bytes"], "started": t0,
                      "time": time.strftime("%Y-%m-%dT%H:%M:%S")}],
           "skipped": [f"not requested (the SEG objects cite their source instances; NRRD copy not needed): {refs[n]}"
                       for n in refs if n not in (IMAGE_MANIFEST, SEG_MANIFEST, "train_ids.csv", "test_ids.csv")]}
    if done != doc["mr_series"] or short:
        log["flags"].append(f"MR series complete {done - len(short)} of {doc['mr_series']} (rerun to resume)")
    with open(dest / "download_log.jsonl", "a") as f:
        f.write(json.dumps(log) + "\n")
    return log["files"][0] | {"flags": log["flags"]}


def main(argv: list[str]) -> int:
    steps = {"fetch": fetch, "allowlist": allowlist, "fetch-mr": fetch_mr}
    if len(argv) != 1 or argv[0] not in steps:
        print(__doc__)
        return 2
    print(json.dumps(steps[argv[0]]()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
