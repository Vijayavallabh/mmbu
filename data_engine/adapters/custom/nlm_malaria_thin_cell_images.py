"""NLM-Falciparum-Thin-Cell-Images adapter (registry entry nlm_malaria_thin_cell_images; raw dir of the same name).

Layout (verified 2026-11-26 on the files fetched by data_engine.download): cell_images.zip -> cell_images/Parasitized/ and
cell_images/Uninfected/, 13,779 PNGs each plus one Thumbs.db each (never read). File names are
'<patient id>_IMG_<date>_<time>[a]_cell_<n>.png', e.g. C33P1thinF_IMG_20150619_114756a_cell_179.png. The two mapping files
_downloads/patientid_cellmapping_{parasitized,uninfected}.csv have one row per patient id, 'C100P61ThinF,['<file>', ...],,,'
(the file names of a Python list spread over the comma-separated fields, then padded with empty fields): 151 rows / 13,779
names and 201 rows / 13,779 names, every file of the class folder exactly once, no name in both files, and the prefix
before '_IMG_' of every name equals its row's patient id.
Labels: the class folder (adapter_args.class_folders: registry natives Parasitized, Uninfected). A file missing from its
class's mapping file, a name listed twice, a listed name with no file, a prefix that differs from the row's id or a count
other than adapter_args.expected_counts raises AdapterError.
No official split: every image is official 'train'. Group = the patient token, the match of token_regex at the start of
the patient id (the regex nlm_malaria_thin_pf_smears applies to its patient folders), e.g. C100P61ThinF -> C100P61,
C51AP12thinF -> C51AP12, C167P128ReThinF -> C167P128, C1_thinF -> C1. The 201 ids give 200 tokens: C47P8 was read on two
microscopes (C47P8thinOriginalOlympusCX21, C47P8thin_Original_Motic), which form one group. Each infected patient's normal
cells are in Uninfected, so both classes of a patient share one group. The train/holdout side is core's group hash under
holdout_namespace nlm_malaria_thin_pf_smears: every patient token of that entry's cache (154) is a patient here, and
nlm_malaria_thick_pf hashes its 17 shared Chittagong tokens under the same key, so a patient takes the same side in all
three entries.
Records: one per cell, labels [class], size, patient_id (the mapping file's id).
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Iterator

from PIL import Image

from data_engine.adapters.core import AdapterError, Context

NAME = re.compile(r"'([^'/\\]+?\.png)'")
DEFAULT_TOKEN = r"C\d+A?(?:P\d+)?"


def read_mapping(text: str) -> dict[str, str]:
    """{cell file name: patient id} of one mapping file. Raises AdapterError on a name listed twice."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        if not line.strip(","):
            continue
        pid = line.split(",", 1)[0].strip()
        for name in NAME.findall(line):
            if name in out:
                raise AdapterError(f"nlm malaria cells: {name} is listed twice in a mapping file")
            out[name] = pid
    return out


def patient_token(pid: str, token_regex: str = DEFAULT_TOKEN) -> str:
    m = re.match(token_regex, pid)
    if not m:
        raise AdapterError(f"nlm malaria cells: patient id {pid!r} does not match {token_regex!r}")
    return m.group(0)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    root = ctx.raw / a.get("root", "cell_images")
    folders = a["class_folders"]
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    if set(folders.values()) != natives:
        raise AdapterError(f"nlm malaria cells: class_folders {folders} must map onto the registry natives {sorted(natives)}")
    found = sorted(p.name for p in root.iterdir() if p.is_dir())
    if found != sorted(folders):
        raise AdapterError(f"nlm malaria cells: class folders {found} differ from adapter_args.class_folders")
    expected = {str(k): int(v) for k, v in (a.get("expected_counts") or {}).items()}
    token_regex = a.get("token_regex", DEFAULT_TOKEN)
    ns = a.get("holdout_namespace")
    side = Context({"id": ns}, ctx.raw, ctx.work, a).assign if ns else ctx.assign
    maps = {f: read_mapping((ctx.raw / a["mapping_csvs"][f]).read_text()) for f in sorted(folders)}
    both = set.intersection(*(set(m) for m in maps.values())) if len(maps) > 1 else set()
    if both:
        raise AdapterError(f"nlm malaria cells: {len(both)} names are in both mapping files, e.g. {sorted(both)[:2]}")
    groups: Counter = Counter()
    for folder in sorted(folders):
        native, mapping = folders[folder], maps[folder]
        names = sorted(p.name for p in (root / folder).iterdir() if p.suffix.lower() == ".png")
        ctx.stats["skip:not_png"] += sum(1 for p in (root / folder).iterdir() if p.suffix.lower() != ".png")
        missing, unlisted = sorted(set(names) - set(mapping)), sorted(set(mapping) - set(names))
        if missing or unlisted:
            raise AdapterError(f"nlm malaria cells: {folder}: {len(missing)} files not in its mapping file "
                               f"(e.g. {missing[:2]}), {len(unlisted)} listed names without a file (e.g. {unlisted[:2]})")
        if folder in expected and len(names) != expected[folder]:
            raise AdapterError(f"nlm malaria cells: {folder} holds {len(names)} cells, expected {expected[folder]}")
        for name in names:
            pid = mapping[name]
            if name.split("_IMG_")[0] != pid:
                raise AdapterError(f"nlm malaria cells: {name} is mapped to patient {pid!r}, unlike its name")
            rel = f"{root.name}/{folder}/{name}"
            split = ctx.official_split(rel)
            if not ctx.usable(split):
                continue
            g = patient_token(pid, token_regex)
            path = root / folder / name
            with Image.open(path) as im:
                size = [int(im.size[0]), int(im.size[1])]
            groups[g] += 1
            rec = ctx.record(path, rel, split, labels=[native], size=size, group_override=g, patient_id=pid)
            rec["split"] = side(g)
            yield rec
    want = a.get("expected_groups")
    if want is not None and len(groups) != int(want):
        raise AdapterError(f"nlm malaria cells: {len(groups)} patient groups, expected {want}")
    ctx.stats["patient_groups"] += len(groups)
