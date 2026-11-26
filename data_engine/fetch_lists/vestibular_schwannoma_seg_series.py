"""Build the Vestibular-Schwannoma-SEG fetch lists (fetch_config.yaml vestibular_schwannoma_seg).

  uv run python -m data_engine.fetch_lists.vestibular_schwannoma_seg_series   # writes both JSON files beside it

Split (user ruling 2026-11-26, registry batch 4 checklist item 4c): the authors' params/split_TCIA.csv (registry ref
https://raw.githubusercontent.com/KCL-BMEIS/VS_Seg/master/params/split_TCIA.csv; 176 training, 20 validation, 46 test)
is the official split. Its case IDs vs_gk_<n> are the TCIA PatientIDs VS-SEG-<nnn>: the authors' converter
(preprocessing/TCIA_data_convert_into_convenient_folder_structure.py) takes case_idx = int(re.findall(r'VS-SEG-(\\d+)',
case)[0]) and names the folders 'vs_gk_' + str(case_idx). The mapped IDs must equal the collection's PatientIDs exactly.

Outputs (names, sizes and split names only; no image, contour or matrix byte is read):
  vestibular_schwannoma_seg_series.json   tcia.series_allowlist: every MR series (ceT1 't1_*', hrT2 't2_*' by
      SeriesDescription) and every RTSTRUCT series of the training and validation patients, from the NBIA getSeries
      metadata. RTDOSE and RTPLAN series and EVERY series of the 46 test patients are never fetched. 'patients' is the
      patient -> split table ('train' | 'val'; test patients listed under 'test_patients' so the adapter can refuse them).
  vestibular_schwannoma_seg_members.json  extract.include_from (with extract.range_members): the members
      contours/vs_gk_<n>_t{1,2}/contours.json and registration_matrices/vs_gk_<n>_t{1,2}/*.tfm of the same patients,
      from the central directories of the two TCIA zips (HTTP range requests on the end records and directories only).
      The test patients' members are never requested.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT_SERIES = HERE / "vestibular_schwannoma_seg_series.json"
OUT_MEMBERS = HERE / "vestibular_schwannoma_seg_members.json"
COLLECTION = "Vestibular-Schwannoma-SEG"
SPLIT_URL = "https://raw.githubusercontent.com/KCL-BMEIS/VS_Seg/master/params/split_TCIA.csv"
ZIPS = ["https://www.cancerimagingarchive.net/wp-content/uploads/Vestibular-Schwannoma-SEG-contours-Mar-2021.zip",
        "https://www.cancerimagingarchive.net/wp-content/uploads/Vestibular-Schwannoma-SEG_matrices-Mar-2021.zip"]
SPLIT_NAMES = {"training": "train", "validation": "val", "test": "test"}
MEMBER_RX = re.compile(r"^(contours|registration_matrices)/vs_gk_(\d+)_t([12])/([^/]+)$")


def patient_id(case: str) -> str:
    """'vs_gk_7' -> 'VS-SEG-007' (the authors' converter: case_idx = int(<digits of VS-SEG-nnn>))."""
    m = re.fullmatch(r"vs_gk_(\d+)", case.strip())
    if not m:
        raise ValueError(f"unexpected case ID {case!r} in split_TCIA.csv")
    return f"VS-SEG-{int(m.group(1)):03d}"


def parse_split(text: str) -> dict[str, str]:
    """split_TCIA.csv text -> {VS-SEG-nnn: train | val | test}; every row must name a known split, once."""
    out: dict[str, str] = {}
    for row in csv.reader(io.StringIO(text)):
        if not row or not row[0].strip():
            continue
        if len(row) != 2 or row[1].strip() not in SPLIT_NAMES:
            raise ValueError(f"unexpected split row {row!r}")
        pid = patient_id(row[0])
        if pid in out:
            raise ValueError(f"{pid} listed twice")
        out[pid] = SPLIT_NAMES[row[1].strip()]
    return out


def mr_role(desc: str | None) -> str:
    d = desc or ""
    if "t1_" in d:                                       # the authors' rule: 't1_' -> ceT1, 't2_' -> hrT2
        return "cet1"
    if "t2_" in d:
        return "hrt2"
    raise ValueError(f"MR series description {desc!r} is neither t1_ nor t2_")


def build(rows: list[dict], split: dict[str, str], listings: dict[str, list[str]]) -> tuple[dict, dict]:
    """rows: NBIA getSeries rows; split: parse_split(); listings: {zip URL: member names} -> (series doc, members doc)."""
    pids = {r["PatientID"] for r in rows}
    if pids != set(split):
        raise ValueError(f"split IDs and collection patients differ: only in CSV {sorted(set(split) - pids)[:5]}, "
                         f"only in TCIA {sorted(pids - set(split))[:5]}")
    keep, roles, skipped = [], defaultdict(Counter), Counter()
    for r in sorted(rows, key=lambda r: (r["PatientID"], r.get("Modality") or "", r["SeriesInstanceUID"])):
        s = split[r["PatientID"]]
        mod = r.get("Modality")
        if s == "test":
            skipped[f"test:{mod}"] += 1                  # never fetched
            continue
        if mod not in ("MR", "RTSTRUCT"):
            skipped[mod] += 1                            # RTDOSE / RTPLAN: not used
            continue
        role = mr_role(r.get("SeriesDescription")) if mod == "MR" else "rtstruct"
        roles[r["PatientID"]][role] += 1
        keep.append({"uid": r["SeriesInstanceUID"], "patient": r["PatientID"], "split": s, "role": role,
                     "description": r.get("SeriesDescription"), "study": r.get("StudyInstanceUID"),
                     "images": int(r.get("ImageCount") or 0), "bytes": int(float(r.get("FileSize") or 0))})
    for pid, c in roles.items():
        if c["cet1"] > 1 or c["hrt2"] > 1 or c["rtstruct"] > 2:
            raise ValueError(f"{pid}: unexpected series counts {dict(c)}")
    used = {p for p, s in split.items() if s != "test"}
    one_mr = sorted(p for p in used if roles[p]["cet1"] + roles[p]["hrt2"] == 1)
    members, mskipped = [], Counter()
    for url, names in listings.items():
        for n in names:
            if n.endswith("/"):
                continue
            m = MEMBER_RX.match(n)
            if not m:
                raise ValueError(f"{url}: unexpected member {n!r}")
            pid = f"VS-SEG-{int(m.group(2)):03d}"
            if pid not in split:
                raise ValueError(f"{url}: member of an unknown patient {n!r}")
            if split[pid] == "test":
                mskipped[f"test:{m.group(1)}"] += 1          # never requested
                continue
            members.append(n)
    series = {"collection": COLLECTION, "split_source": SPLIT_URL,
              "rule": "MR (ceT1 t1_*, hrT2 t2_*) + RTSTRUCT series of split_TCIA.csv training/validation patients; "
                      "no RTDOSE/RTPLAN; no series of a test patient",
              "split_counts": dict(Counter(split.values())), "patients_kept": len(used),
              "series_counts": dict(Counter(s["role"] for s in keep)), "skipped_series": dict(sorted(skipped.items())),
              "patients_with_one_mr": one_mr, "gb": round(sum(s["bytes"] for s in keep) / 1e9, 2),
              "patients": {p: s for p, s in sorted(split.items()) if s != "test"},
              "test_patients": sorted(p for p, s in split.items() if s == "test"), "series": keep}
    member_doc = {"group": "vestibular_schwannoma_seg", "zips": list(listings),
                  "rule": "contours.json and registration matrices of split_TCIA.csv training/validation patients only",
                  "n_members": len(members), "skipped": dict(sorted(mskipped.items())), "members": sorted(members)}
    return series, member_doc


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "mmbu-data-engine"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def zip_listing(url: str) -> list[str]:
    from data_engine.fetchers import _http_size, _pinned_range, _RangeFile
    with zipfile.ZipFile(_RangeFile(_http_size(url), _pinned_range(url))) as z:
        return z.namelist()


def main() -> int:
    from data_engine.fetchers import tcia_series
    raw = _get(SPLIT_URL)
    split = parse_split(raw.decode("utf-8"))
    series, members = build(tcia_series(COLLECTION, None), split, {u: zip_listing(u) for u in ZIPS})
    series["split_sha256"] = hashlib.sha256(raw).hexdigest()
    OUT_SERIES.write_text(json.dumps(series, indent=1) + "\n")
    OUT_MEMBERS.write_text(json.dumps(members, indent=1) + "\n")
    print(json.dumps({k: v for k, v in series.items() if k not in ("series", "patients", "test_patients")}))
    print(json.dumps({k: v for k, v in members.items() if k != "members"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
