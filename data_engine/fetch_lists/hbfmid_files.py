"""HBFMID: the allow-list of the release files the registry entry hbfmid_fracture uses (hbfmid_files.json, beside this module),
with the size and sha256 that Mendeley Data publishes for each file.

  uv run python -m data_engine.fetch_lists.hbfmid_files     # Mendeley public API metadata only -> hbfmid_files.json
  uv run python -m data_engine.fetch_lists.hbfmid_files --from <dataset.json> <folders.json>   # from saved API answers

Release: Mendeley Data xwfs6xbk47 version 1 (doi:10.17632/xwfs6xbk47.1, CC BY 4.0), 3,080 files in one folder tree, a
Roboflow YOLO export: 'Bone Fractures Detection/{train,valid,test}/{images,labels}/' plus data.yaml and README.roboflow.txt.
The API lists every file with its folder id, size and sha256 (content_details.sha256_hash); folder names come from
/public-api/datasets/<id>/folders/<version>. Nothing else is read.

Listed: 'Bone Fractures Detection/train/images/*.jpg' (1,347), 'train/labels/*.txt' (1,347), data.yaml and
README.roboflow.txt. Never listed: valid/ (128 + 128) and test/ (64 + 64), the official validation and test splits. Counts
other than these, or a training image without its label file, raise.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

OUT = Path(__file__).with_name("hbfmid_files.json")
API = "https://data.mendeley.com/public-api/datasets/xwfs6xbk47"
VERSION = 1
ROOT = "Bone Fractures Detection"
COUNTS = {"train/images": 1347, "train/labels": 1347, "valid/images": 128, "valid/labels": 128, "test/images": 64,
          "test/labels": 64, ".": 2}
DOCS = {"data.yaml", "README.roboflow.txt"}


def folder_paths(folders: list[dict]) -> dict[str, str]:
    """folder id -> path below ROOT ('.' for ROOT itself)."""
    by_id = {f["id"]: f for f in folders}
    roots = [f for f in folders if f.get("name") == ROOT and not f.get("parent_id")]
    if len(roots) != 1:
        raise ValueError(f"expected one top folder {ROOT!r}, found {len(roots)}")
    out = {}
    for fid, f in by_id.items():
        parts, cur = [], f
        while cur.get("parent_id"):
            parts.append(cur["name"])
            cur = by_id[cur["parent_id"]]
        out[fid] = "/".join(reversed(parts)) or "."
    return out


def select(files: list[dict], paths: dict[str, str]) -> tuple[dict, dict]:
    """(path -> (bytes, sha256) of the files used, per-folder counts of the whole listing)."""
    counts: dict[str, int] = {}
    keep = {}
    for f in files:
        sub = paths[f["folder_id"]]
        counts[sub] = counts.get(sub, 0) + 1
        rel = f["filename"] if sub == "." else f"{sub}/{f['filename']}"
        if sub in ("train/images", "train/labels") or (sub == "." and f["filename"] in DOCS):
            cd = f["content_details"]
            keep[f"{ROOT}/{rel}"] = (int(cd["size"]), cd["sha256_hash"])
    if counts != COUNTS:
        raise ValueError(f"folder counts {counts}; expected {COUNTS}")
    stems = lambda d: {Path(k).stem for k in keep if f"/train/{d}/" in k}                  # noqa: E731
    if stems("images") != stems("labels"):
        raise ValueError("training images and label files differ")
    return dict(sorted(keep.items())), counts


def build(saved: list[str] | None = None) -> dict:
    """From the live API, or from saved API answers [<dataset json>, <folders json>] (--from; the committed list was built
    from the answers of 2026-12-04 10:09 UTC, when the API later answered 502 / 503)."""
    import urllib.request

    def get(url: str, attempts: int = 5):
        import time
        for i in range(attempts):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "mmbu-data-engine"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    return json.loads(r.read())
            except OSError:                       # HTTP 5xx answers of the API (502 seen 2026-12-04) and network errors
                if i == attempts - 1:
                    raise
                time.sleep(15 * (i + 1))
    meta = json.loads(Path(saved[0]).read_text()) if saved else get(API)
    if int(meta["version"]) != VERSION or meta["data_licence"]["short_name"] != "CC BY 4.0":
        raise ValueError(f"version {meta['version']}, licence {meta['data_licence'].get('short_name')}")
    paths = folder_paths(json.loads(Path(saved[1]).read_text()) if saved else get(f"{API}/folders/{VERSION}"))
    keep, counts = select(meta["files"], paths)
    listing = "\n".join(sorted(f"{paths[f['folder_id']]}/{f['filename']} {f['content_details']['sha256_hash']}"
                               for f in meta["files"]))
    return {"group": "hbfmid", "source": f"{API} (version {VERSION})", "dataset_bytes": int(meta["size"]),
            "dataset_files": len(meta["files"]), "listing_sha256": hashlib.sha256(listing.encode()).hexdigest(),
            "rule": "train/images, train/labels, data.yaml, README.roboflow.txt; never valid/ or test/",
            "counts": counts, "n_files": len(keep),
            "files": [f"{sha} {size} {path}" for path, (size, sha) in keep.items()]}   # '<sha256> <bytes> <path>' lines


def load(path: Path = OUT) -> dict[str, tuple[int, str]]:
    """path -> (bytes, sha256) from the committed list."""
    out = {}
    for line in json.loads(path.read_text())["files"]:
        sha, size, rel = line.split(" ", 2)
        out[rel] = (int(size), sha)
    return out


def main(argv: list[str] | None = None) -> int:
    argv = list(argv or [])
    data = build(argv[1:3] if argv[:1] == ["--from"] else None)
    OUT.write_text(json.dumps(data, indent=0) + "\n")
    print(f"{OUT.name}: {data['n_files']} files, {data['counts']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
