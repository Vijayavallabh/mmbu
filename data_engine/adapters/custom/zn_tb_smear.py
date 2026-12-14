"""Ziehl-Neelsen sputum smear adapter (registry entry zn_tb_sputum_bacilli; download_group zn_tb_smear).

Layout after the stamp: the server requests only the members of fetch_lists/zn_tb_smear_members.json from
Raw_Sputum_Microscopy_Dataset.zip (Mendeley Data 34gymtj5yc version 9) by HTTP range requests (fetch_config zn_tb_smear
include_from + range_members; the archive is never stored) and writes them into <raw>/:
  images/train/sputum_train_<NNNN>.(jpg|png)   the 401 kept training images: the current image of each training stem
                                               (the one whose zip timestamp equals its label file's), minus the 530
                                               whose bytes equal a validation or test image of an earlier version of
                                               the record and the 218 that the Roboflow project's own split excludes
                                               (2026-12-14; zn_tb_smear_training_exclude.json, its project_split);
                                               never a val or test file, never one of the 212 leftover images, never
                                               an excluded image
  labels/train/sputum_train_<NNNN>.txt         their YOLO label files ('class cx cy w h', class 0)

Check, before an image is opened (AdapterError): the files under images/ and labels/ are exactly the listed members, with
their sizes. A leftover image shares its stem with a current one, so the generic yolo adapter would give it the current
image's boxes; it must never be on disk, nor any val, test or excluded file. Registry training_exclude repeats the
excluded stems for the shard build.

Records: the generic yolo adapter (adapter_args names, split_from dir: the train folder; holdout_frac 0). A kept training
image whose label file is empty (1 of the 401) gives no record (keep_empty false): it shows no bacillus.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator

from data_engine.adapters.core import AdapterError, Context, get_adapter
from data_engine.fetch_lists import zn_tb_smear_members
from data_engine.guard import assert_not_quarantined


def on_disk(raw: Path) -> dict[str, int]:
    out = {}
    for top in ("images", "labels"):
        for dirpath, _, files in os.walk(raw / top):
            for name in files:
                p = Path(dirpath, name)
                out[p.relative_to(raw).as_posix()] = p.stat().st_size
    return out


def check_members(raw: Path, listing: dict) -> None:
    want = {}
    for p in listing["pairs"]:
        want[p["image"]], want[p["label"]] = int(p["image_bytes"]), int(p["label_bytes"])
    found = on_disk(raw)
    extra, missing = sorted(set(found) - set(want)), sorted(set(want) - set(found))
    if extra:
        raise AdapterError(f"zn_tb_smear: {len(extra)} file(s) under images/ or labels/ are not listed training members "
                           f"(e.g. {extra[:3]}); a val, test, leftover or excluded file must never be extracted")
    if missing:
        raise AdapterError(f"zn_tb_smear: {len(missing)} listed member(s) missing (e.g. {missing[:3]})")
    bad = sorted(n for n in want if found[n] != want[n])
    if bad:
        raise AdapterError(f"zn_tb_smear: {len(bad)} member(s) differ in size from the central directory (e.g. {bad[:3]})")


def iter_records(ctx: Context) -> Iterator[dict]:
    assert_not_quarantined(ctx.raw)
    a = ctx.args
    listing = zn_tb_smear_members.load(Path(a["member_list"]) if a.get("member_list") else zn_tb_smear_members.OUT)
    check_members(ctx.raw, listing)
    yield from get_adapter("yolo", a, ctx.entry)(ctx)
