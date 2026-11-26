"""Build the ULS23 member list (fetch_config.yaml uls23.extract.include_from) for the three uls23_* entries.

  uv run python -m data_engine.fetch_lists.uls23_members     # writes uls23_members.json beside it

Sources read (names and sizes only, no image or mask bytes):
  - the central directories of the stored inner zips ULS23/novel_data/ULS23_Radboudumc_Bone/images.zip,
    .../ULS23_Radboudumc_Pancreas/images.zip, .../ULS23_DeepLesion3D/images.zip and .../ULS23_DeepLesion3D/categories.zip
    inside the spanned Zenodo archive (data_engine.fetchers.split_zip_view + stored_member_view, HTTP range requests);
  - the label file names of the pinned GitHub commit (GitHub git trees API);
  - for the DeepLesion3D VOIs, DeepLesion's official split as applied by the deeplesion_lesion entry: its member list
    (fetch_lists/deeplesion_lesion_members.json = the key slice of every official TRAINING row of DL_info.csv, sha256
    00a5b491..., none Possibly_noisy) and its compact cache records (patient, DICOM window and spacing of each training
    key slice). DL_info.csv itself was released with the deeplesion_lesion raw files.
Selected:
  inner   per inner zip, the images/<stem>.nii.gz of every VOI that has a label at the pinned commit (require_label);
          for DeepLesion3D only VOIs whose key slice (<patient>_<study>_<series>_<slice>) is an official TRAINING key
          slice, so the VOIs of DeepLesion val/test patients are never requested.
  members the GitHub archive members ULS23-<sha>/annotations/ULS23/novel_data/<subset>/labels/<stem>.nii.gz.zip of those
          VOIs, plus README.md and baseline_model/train_test_split.json. processed_data labels and code are never written.
  dl3d    per selected DeepLesion3D VOI: patient, DICOM window [min, max] HU, pixel/slice spacing of the key slice, and the
          categories.zip folder name (a record field for review; never a label).
"""
from __future__ import annotations

import json
import re
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

OUT = Path(__file__).with_name("uls23_members.json")
SHA = "06a2bffc433418f72d04f7ecbb23b28694c81e6b"
REPO_API = "https://api.github.com/repos/DIAGNijmegen/ULS23"
ZENODO = "https://zenodo.org/api/records/10035161/files/"
PARTS = ["ULS23_Part1.z01", "ULS23_Part1.z02", "ULS23_Part1.z03", "ULS23_Part1.zip"]
SUBSETS = {"ULS23_Radboudumc_Bone": re.compile(r"^bone_\d{5}_lesion_\d{2}$"),
           "ULS23_Radboudumc_Pancreas": re.compile(r"^diag_pancreas_\d{4}_lesion_\d{2}$"),
           "ULS23_DeepLesion3D": re.compile(r"^\d{6}_\d{2}_\d{2}_\d{3,4}_lesion_\d{2}$")}
DL_MEMBERS = Path(__file__).with_name("deeplesion_lesion_members.json")
DL_CACHE = Path("/home/prachh/work/mmbu/compact/deeplesion_lesion/records.jsonl")


def dl_key(stem: str) -> str:
    """'002986_01_01_020_lesion_01' -> DeepLesion key slice member 'Images_png/002986_01_01/020.png'."""
    p = stem.split("_")
    return f"Images_png/{p[0]}_{p[1]}_{p[2]}/{p[3]}.png"


def _gh(path: str):
    req = urllib.request.Request(f"{REPO_API}/{path}", headers={"User-Agent": "mmbu-data-engine",
                                                               "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def github_labels() -> dict[str, set[str]]:
    """Label stems per subset at the pinned commit (tree walk, names only)."""
    tree = _gh(f"git/trees/{SHA}")
    for part in ["annotations", "ULS23", "novel_data"]:
        tree = _gh(f"git/trees/{next(t['sha'] for t in tree['tree'] if t['path'] == part)}")
    out = {}
    for sub, rx in SUBSETS.items():
        sub_tree = _gh(f"git/trees/{next(t['sha'] for t in tree['tree'] if t['path'] == sub)}")
        lab = _gh(f"git/trees/{next(t['sha'] for t in sub_tree['tree'] if t['path'] == 'labels')}")
        if lab.get("truncated"):
            raise RuntimeError(f"{sub}: truncated tree listing")
        stems = set()
        for t in lab["tree"]:
            if not t["path"].endswith(".nii.gz.zip") or not rx.match(t["path"][:-len(".nii.gz.zip")]):
                raise ValueError(f"{sub}: unexpected label file {t['path']!r}")
            stems.add(t["path"][:-len(".nii.gz.zip")])
        out[sub] = stems
    return out


def inner_listings() -> tuple[dict[str, list[str]], dict[str, str]]:
    from data_engine.fetchers import _http_size, _pinned_range, _RangeFile, split_zip_view, stored_member_view
    view, size, _ = split_zip_view([(_pinned_range(ZENODO + p + "/content"), _http_size(ZENODO + p + "/content"))
                                    for p in PARTS])
    names = {}
    for sub in SUBSETS:
        f, n = stored_member_view(view, size, f"ULS23/novel_data/{sub}/images.zip")
        with zipfile.ZipFile(_RangeFile(n, f)) as z:
            names[sub] = [i for i in z.namelist() if not i.endswith("/")]
    f, n = stored_member_view(view, size, "ULS23/novel_data/ULS23_DeepLesion3D/categories.zip")
    with zipfile.ZipFile(_RangeFile(n, f)) as z:
        cats = {}
        for i in z.namelist():
            m = re.match(r"^categories/([^/]+)/(\d{6}_\d{2}_\d{2}_\d{3,4})\.png$", i)
            if m:
                cats[m.group(2)] = m.group(1)
    return names, cats


def build() -> dict:
    labels = github_labels()
    names, cats = inner_listings()
    train_keys = set(json.loads(DL_MEMBERS.read_text())["members"])
    cache = {}
    with open(DL_CACHE) as f:
        for line in f:
            r = json.loads(line)
            cache[r["relpath"]] = {"patient": r["group"], "window": r["ct_window"], "pixel_mm": r.get("pixel_mm"),
                                   "slice_mm": r.get("slice_mm")}
    inner, members, dl3d, counts = {}, [], {}, Counter()
    prefix = f"ULS23-{SHA}"
    for sub, rx in SUBSETS.items():
        sel = []
        for n in names[sub]:
            m = re.match(r"^images/(.+)\.nii\.gz$", n)
            if not m or not rx.match(m.group(1)):
                raise ValueError(f"{sub}: unexpected image member {n!r}")
            stem = m.group(1)
            counts[f"{sub}:vois"] += 1
            if stem not in labels[sub]:
                counts[f"{sub}:no_label"] += 1
                continue
            if sub == "ULS23_DeepLesion3D":
                key = dl_key(stem)
                if key not in train_keys:                 # DeepLesion val/test patient: never requested
                    counts[f"{sub}:not_official_train"] += 1
                    continue
                if key not in cache:
                    raise ValueError(f"{stem}: training key slice missing from the deeplesion_lesion cache")
                dl3d[stem] = {**cache[key], "category": cats.get(stem.rsplit("_lesion_", 1)[0])}
            sel.append(n)
            members.append(f"{prefix}/annotations/ULS23/novel_data/{sub}/labels/{stem}.nii.gz.zip")
        inner[f"ULS23/novel_data/{sub}/images.zip"] = sorted(sel)
        counts[f"{sub}:selected"] = len(sel)
    stray = {s: sorted(labels[s] - {Path(n).name[:-7] for n in names[s]}) for s in SUBSETS}
    if any(stray.values()):
        raise ValueError(f"labels without a VOI: {stray}")
    members += [f"{prefix}/README.md", f"{prefix}/baseline_model/train_test_split.json"]
    return {"group": "uls23", "commit": SHA, "parts": PARTS, "dl_members_sha256_table": json.loads(
                DL_MEMBERS.read_text())["table_sha256"],
            "rule": "labelled VOIs only; DeepLesion3D only VOIs of official-training key slices; their label zips + "
                    "README.md + baseline_model/train_test_split.json",
            "counts": dict(sorted(counts.items())), "n_members": len(members),
            "n_inner": sum(len(v) for v in inner.values()), "members": sorted(members), "inner": inner,
            "dl3d": dict(sorted(dl3d.items()))}


def main() -> int:
    data = build()
    OUT.write_text(json.dumps(data, indent=0) + "\n")
    print(json.dumps({k: v for k, v in data.items() if k not in ("members", "inner", "dl3d")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
