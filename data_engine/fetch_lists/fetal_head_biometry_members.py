"""Build the fetal head biometry member list (fetch_config.yaml fetal_head_biometry.extract.include_from) for the registry
entry fetal_head_biometry.

  uv run python -m data_engine.fetch_lists.fetal_head_biometry_members     # writes fetal_head_biometry_members.json

Read: the four plane-group zips the coordinator placed in raw/fetal_head_biometry/_downloads/ (download refs of the entry;
the ledger gate and each zip's declared bytes and md5 are checked first): their central directories, and the
annotations.xml of each group's CVAT sub-zip, read in memory (sub-zip bytes -> zipfile), to check its image names. No
image member is written or decoded.
Layout (verified 2026-12-01), per group G in Trans-thalamic, Trans-cerebellum, Trans-ventricular:
  G/G/Patient<5 digits>_Plane3_<i>_of_<n>[_<k>].png    images (FETAL_PLANES_DB file names; 1,565 / 684 / 584)
  G/G-<format>.zip (11 annotation formats) and G/<G>-Pixel-Size.csv
and for the diverse group:
  Diverse Fetal Head Images/Orginal_train_images_to_959_661/<NNN>_[<k>]HC.png    999 images (HC18 training file names)
  Diverse Fetal Head Images/Test-Dataset-<format>.zip (the same 11 formats; no pixel-size CSV)
The diverse group's sub-zips are named 'Test-Dataset-*' by the annotation tool's task name; the release defines no split
(Readme.txt: 'No predefined training and testing splits'; data article: 'The dataset does not include predefined training
and testing splits'), and the CVAT export's annotations.xml lists exactly the 999 images of the
'Orginal_train_images_to_959_661' folder (the HC18 TRAINING set count, data article section 3.1: 'we only utilized the
training subset, which comprised 999 images'). This builder checks that equality and raises otherwise. The adapter
additionally keeps an HC18-named image only when its pixels match an hc18_fetal_head TRAINING image (adapters/custom/
fetal_head_biometry.py), since HC18's official test images reuse the same file names.
Selected: every image of the four groups and the four CVAT sub-zips ('CVAT for images 1.1' XML: Brain ellipses with
centre, radii and rotation; CSP and LV oriented boxes), which the adapter reads. Never written: the other ten annotation
formats of each group (derived exports of the same shapes) and the pixel-size CSVs (not used).
Checks (any failure raises): every member fits one of the patterns above; the image count of each group equals the data
article's Table 2 (1,565 / 684 / 584 / 999); each CVAT XML names exactly its group's images; no image name is in two
groups.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path

OUT = Path(__file__).with_name("fetal_head_biometry_members.json")
ENTRY = "fetal_head_biometry"
DIVERSE = "Diverse Fetal Head Images"
GROUPS = {   # archive -> (group folder, image folder, CVAT sub-zip, expected images, image name pattern)
    "Trans-thalamic.zip": ("Trans-thalamic", "Trans-thalamic/Trans-thalamic", "Trans-thalamic/Trans-thalamic-CVAT.zip", 1565),
    "Trans-cerebellum.zip": ("Trans-cerebellum", "Trans-cerebellum/Trans-cerebellum",
                             "Trans-cerebellum/Trans-cerebellum-CVAT.zip", 684),
    "Trans-ventricular.zip": ("Trans-ventricular", "Trans-ventricular/Trans-ventricular",
                              "Trans-ventricular/Trans-ventricular-CVAT.zip", 584),
    "Diverse Fetal Head Images.zip": (DIVERSE, f"{DIVERSE}/Orginal_train_images_to_959_661",
                                      f"{DIVERSE}/Test-Dataset-CVAT.zip", 999),
}
FPDB_NAME = re.compile(r"^Patient\d{5}_Plane3_\d+_of_\d+(?:_\d+)?\.png$")
HC18_NAME = re.compile(r"^\d{3}_[2-9]?HC\.png$")
SUBZIP = re.compile(r"^[^/]+/[^/]+\.zip$")
PIXEL_CSV = re.compile(r"^Trans-[a-z]+/Trans-[A-Za-z]+-Pixel-Size\.csv$")


def classify(archive: str, name: str) -> str:
    """'dir', 'image', 'cvat', 'other_format' or 'pixel_csv' for one member of one group archive; anything else raises."""
    folder, image_dir, cvat, _ = GROUPS[archive]
    if name.endswith("/"):
        if name.rstrip("/") in (folder, image_dir):
            return "dir"
        raise ValueError(f"{archive}: unexpected folder {name!r}")
    if name.startswith(image_dir + "/") and name.count("/") == image_dir.count("/") + 1:
        base = name.rsplit("/", 1)[1]
        if (HC18_NAME if folder == DIVERSE else FPDB_NAME).match(base):
            return "image"
        raise ValueError(f"{archive}: unexpected image name {name!r}")
    if name == cvat:
        return "cvat"
    if SUBZIP.match(name) and name.startswith(folder + "/"):
        return "other_format"
    if folder != DIVERSE and PIXEL_CSV.match(name) and name.startswith(folder + "/"):
        return "pixel_csv"
    raise ValueError(f"{archive}: unexpected member {name!r}")


def cvat_image_names(xml_bytes: bytes) -> list[str]:
    return [im.get("name") for im in ET.fromstring(xml_bytes).iter("image")]


def select(listings: dict[str, list[str]], cvat_names: dict[str, list[str]]) -> tuple[list[str], dict]:
    """listings {archive: [member names]}, cvat_names {archive: image names in its CVAT XML} -> (sorted members, counts)."""
    if set(listings) != set(GROUPS):
        raise ValueError(f"archives {sorted(listings)} differ from {sorted(GROUPS)}")
    counts: Counter = Counter()
    keep, seen = [], {}
    for archive, names in sorted(listings.items()):
        folder, _, cvat, expected = GROUPS[archive]
        images = []
        for name in names:
            kind = classify(archive, name)
            counts[f"{folder}:{kind}"] += 1
            if kind == "image":
                images.append(name)
                base = name.rsplit("/", 1)[1]
                if base in seen:
                    raise ValueError(f"{base} is in {seen[base]} and {archive}")
                seen[base] = archive
            if kind in ("image", "cvat"):
                keep.append(name)
        if len(images) != expected:
            raise ValueError(f"{archive}: {len(images)} images, expected {expected}")
        if counts[f"{folder}:cvat"] != 1:
            raise ValueError(f"{archive}: CVAT sub-zip {cvat} missing")
        xml_names = cvat_names[archive]
        if len(xml_names) != len(set(xml_names)) or set(xml_names) != {n.rsplit("/", 1)[1] for n in images}:
            raise ValueError(f"{archive}: the CVAT XML does not name exactly the group's {len(images)} images")
    return sorted(keep), dict(sorted(counts.items()))


def archives() -> dict[str, tuple[Path, dict]]:
    from data_engine.download import RAW
    from data_engine.registry.ledger import assert_dataset_approved, load_entries
    entry = load_entries()[ENTRY]
    assert_dataset_approved(ENTRY)
    drop = RAW / (entry["source"].get("download_group") or ENTRY) / "_downloads"
    refs = {r["filename"]: r for r in entry["source"]["download"]}
    missing = sorted(set(GROUPS) - set(refs))
    if missing:
        raise SystemExit(f"{ENTRY}: no download ref for {missing}")
    return {a: (drop / a, refs[a]) for a in GROUPS}


def build() -> dict:
    from data_engine.guard import assert_not_quarantined
    listings, cvat_names, sources = {}, {}, {}
    for archive, (path, ref) in archives().items():
        assert_not_quarantined(path)
        h = hashlib.md5()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        size = path.stat().st_size
        if size != int(ref["bytes"]) or h.hexdigest() != ref["md5"]:
            raise SystemExit(f"{archive}: {size} bytes md5 {h.hexdigest()}, declared {ref['bytes']} / {ref['md5']}")
        with zipfile.ZipFile(path) as z:
            listings[archive] = z.namelist()
            inner = zipfile.ZipFile(io.BytesIO(z.read(GROUPS[archive][2])))
            cvat_names[archive] = cvat_image_names(inner.read("annotations.xml"))
        sources[archive] = {"archive_bytes": size, "archive_md5": h.hexdigest(), "archive_members": len(listings[archive])}
    keep, counts = select(listings, cvat_names)
    return {"entry": ENTRY, "sources": sources,
            "rule": "every image of the four plane groups and each group's CVAT sub-zip (Trans-*/Trans-*-CVAT.zip, "
                    "'Diverse Fetal Head Images/Test-Dataset-CVAT.zip'); never the other ten annotation formats or the "
                    "pixel-size CSVs",
            "counts": counts, "n_members": len(keep),
            "sha256_of_names": hashlib.sha256("\n".join(keep).encode()).hexdigest(), "members": keep}


def main() -> int:
    data = build()
    OUT.write_text(json.dumps(data, indent=0) + "\n")
    print(json.dumps({k: v for k, v in data.items() if k != "members"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
