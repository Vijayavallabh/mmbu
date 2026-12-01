"""African maternal-fetal planes adapter (registry entry african_fetal_planes, download_group african_fetal_planes).

Layout (verified 2026-12-01 on Zenodo_dataset.tar.xz, Zenodo 7540448, md5 as registered): Zenodo_dataset/
African_planes_database.csv and 450 grayscale PNGs Zenodo_dataset/<Center>/patient<NNN>_<CCC>_plane<k>.png in the folders
Algeria (DZA), Egypt (EGY), Ghana (GHA), Malawi (MWI) and Uganda (UGA). The CSV (comma-separated, header
'Patient_num,Plane,Train,Center,Filename') has one row per image: Plane is one of the registry natives ('Fetal abdomen',
'Fetal brain', 'Fetal femur', 'Fetal thorax'), Train '1' (training partition, 217 images of 61 patients) or '0' (testing
partition, 233 images of 66 patients), Filename the image's stem. The file name repeats the patient number, the centre code
and the plane (plane0 abdomen, plane1 brain, plane2 femur, plane3 thorax), so file names must never reach prompts.
Only the CSV and the training images are extracted (fetch_config african_fetal_planes include_from, built from the CSV).

Split: the official patient-level partition of the publication (Train column, split_map). A row's split is decided from
the CSV before its image is opened; testing rows are never read (their images are not on disk). Group = '<Center>:<patient
number>' (patient numbers restart in every centre; no patient has rows in both partitions). The release also files some
examinations twice under two patient numbers (measured 2026-12-01 on the training images: Algeria 7 / 34, Egypt 2 / 23,
Malawi 8 / 19, 12 / 23 and 17 / 26, 16 byte-identical image pairs), so patients whose training images lie within
near_dup_max_dist of each other (1023-bit long hash, longhash_groups; cached in <raw>/_derived/) share one group, named by
its smallest member. Holdout: holdout_frac 0 (217 images: small set, holdout policy of 2026-11-29), so every record trains.
Guards (AdapterError): the header, an unknown Plane / Train / Center value, a file name that disagrees with its row (patient
number, centre code, plane index), a training image missing on disk or an image file without a row, counts different
from expected_counts.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Iterator

from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.longhash_groups import link_pairs, long_hashes
from data_engine.guard import assert_not_quarantined


def _patient_key(group: str) -> tuple[str, int]:
    centre, n = group.split(":")
    return centre, int(n)


def merge_copies(groups: dict[str, str], pairs) -> dict[str, str]:
    """{relpath: group} with the groups of every linked pair (relpath a, relpath b, ...) joined; a joined group is named
    by its smallest member (centre, then patient number)."""
    parent = {g: g for g in groups.values()}

    def find(g: str) -> str:
        while parent[g] != g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g

    for x, y, *_ in pairs:
        gx, gy = find(groups[x]), find(groups[y])
        if gx != gy:
            lo, hi = sorted((gx, gy), key=_patient_key)
            parent[hi] = lo
    return {r: find(g) for r, g in groups.items()}

HEADER = ["Patient_num", "Plane", "Train", "Center", "Filename"]
CENTRES = {"Algeria": "DZA", "Egypt": "EGY", "Ghana": "GHA", "Malawi": "MWI", "Uganda": "UGA"}
NAME = re.compile(r"^patient(?P<n>\d+)_(?P<code>[A-Z]{3})_plane(?P<k>\d)$")


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    planes = {str(k): v for k, v in (a.get("plane_index") or {}).items()}
    root = ctx.raw / a.get("image_root", "Zenodo_dataset")
    with open(ctx.raw / a["table"], newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    if not rows or rows[0] != HEADER:
        raise AdapterError(f"african: unexpected CSV header {rows[0] if rows else None!r}")
    listed, patients, out = set(), {}, []
    for row in rows[1:]:
        if not row:
            continue
        r = dict(zip(HEADER, (v.strip() for v in row)))
        if r["Center"] not in CENTRES or r["Plane"] not in natives or r["Train"] not in (a.get("split_map") or {}):
            raise AdapterError(f"african: unexpected row {row!r}")
        m = NAME.match(r["Filename"])
        if not m or int(m["n"]) != int(r["Patient_num"]) or m["code"] != CENTRES[r["Center"]] \
                or (planes and planes.get(m["k"]) != r["Plane"]):
            raise AdapterError(f"african: file name disagrees with its row: {row!r}")
        rel = f"{root.relative_to(ctx.raw).as_posix()}/{r['Center']}/{r['Filename']}.png"
        listed.add(rel)
        split = ctx.official_split(rel, r)
        group = f"{r['Center']}:{int(r['Patient_num'])}"
        if patients.setdefault(group, split) != split:
            raise AdapterError(f"african: patient {group} has rows in two partitions")
        if not ctx.usable(split):                              # decided from the CSV before any image file is opened
            continue
        img = ctx.raw / rel
        if not img.exists():
            raise AdapterError(f"african: training image {rel} is missing")
        with Image.open(img) as im:
            size = im.size
        out.append(ctx.record(img, rel, split, group_override=group, labels=[r["Plane"]], size=[size[0], size[1]],
                              centre=r["Center"]))
    on_disk = {p.relative_to(ctx.raw).as_posix() for p in root.rglob("*.png")}
    if on_disk - listed:
        raise AdapterError(f"african: {len(on_disk - listed)} image files without a CSV row, e.g. {sorted(on_disk - listed)[:3]}")
    expected = a.get("expected_counts") or {}
    train_patients = sum(v == "train" for v in patients.values())
    if expected.get("train_images") not in (None, len(out)) or expected.get("train_patients") not in (None, train_patients):
        raise AdapterError(f"african: {len(out)} training images of {train_patients} patients, expected {expected}")
    if a.get("near_dup_max_dist") is not None and out:
        bits = long_hashes({r["relpath"]: Path(r["image"]) for r in out}, ctx.raw / "_derived" / "longhash_images.json",
                           workers=int(a.get("workers", 6)))
        pairs = link_pairs(bits, float(a["near_dup_max_dist"]))
        groups = {r["relpath"]: r["group"] for r in out}
        merged = merge_copies(groups, pairs)
        ctx.stats["near_copy_pairs_across_patients"] = sum(groups[x] != groups[y] for x, y, _ in pairs)
        ctx.stats["patients_joined"] = len(set(groups.values())) - len(set(merged.values()))
        for r in out:
            r["group"] = merged[r["relpath"]]
            r["split"] = ctx.assign(r["group"])               # holdout_frac 0: train
    yield from out
