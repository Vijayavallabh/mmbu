"""Build the HtHB member list (fetch_config.yaml hthb.extract.include_from) and training table for the registry entries
hthb_lung_alveolus, hthb_prostate_acinus and hthb_spleen_white_pulp (HuBMAP + HPA 'Hacking the Human Body', Zenodo 7545745).

  uv run python -m data_engine.fetch_lists.hthb_members          # AFTER the ledger stamp; writes hthb_members.json

Gate first (archive()): every hthb entry needs an approved ledger row (assert_dataset_approved), and
raw/hthb/_downloads/data.zip must have the registry ref's bytes and md5. Then, in memory only: the zip's central directory
and its member data/minimal_metadata.csv (64,923 bytes; per image tissue_name, antibody_id, patient_id, age, sex,
tmaslide_id, data_type, filename; no masks). NEVER read: any image or annotation member, and
data/extended_metadata_with_rle_gt_masks.csv, which carries the ground truth of the competition's hidden test sets.

Layout (central directory, read 2026-12-01 by HTTP range requests and again from the placed copy): 1,776 members, 12 of
them folders: data/images/<organ>/<filename>.tif and data/annotations/<organ>/<filename>.json for 881 images (kidney 197,
largeintestine 119, lung 178, prostate 209, spleen 178), data/minimal_metadata.csv, data/extended_metadata_with_rle_gt_masks.csv.
Human Protein Atlas images are named <antibody>_<tmaslide>_<A-Z>_<row>_<col>_<organ> (433: kidney 118, largeintestine 76,
lung 63, prostate 111, spleen 65); the HuBMAP tiles have other names (448, e.g. 'VAN0005-RK-8-11-PAS_FFPE_patch_..._kidney').
Split (the organisers' notebook models/baseline_model/Datasplitting_3.ipynb, github.com/cns-iu/ccf-research-kaggle-2022):
data_type 'public' = the competition's public training set (all 351 public HPA images); 'private' (81 HPA images, public
test) and 'hubmap' (448 tiles, public and private test) are test material. Column names: the Croissant metadata of the
organisers' 2025 Kaggle copy of the same data.

Checks (select(); any failure raises): every member is a folder, one of the two CSVs, or an image / annotation of the five
organ folders, and every image has its annotation and vice versa; the metadata has the eight columns, data_type in
{public, private, hubmap}, tissue_name one of the five organs, each row names an image + annotation pair of its organ folder
and no pair twice; every 'public' row is an HPA-named image of its organ; every PUBLIC_WITHOUT_OUTLINE image is a 'public'
row of its organ whose annotation member has the pinned central-directory size and CRC-32; and the public images per organ,
those set aside, equal the paper's Table 1 (kidney 99, large intestine 58, lung 48, prostate 93, spleen 53 = 351).
Recorded, not enforced: donors, sexes and ages per organ against Table 1, the private / hubmap counts, and members without a
metadata row (none in the real archive).
The real metadata (read 2026-12-01, after the stamp): 881 rows, one per image + annotation pair; public kidney 99, large
intestine 58, lung 49, prostate 93, spleen 53; private 19 / 18 / 14 / 18 / 12 and hubmap 79 / 43 / 115 / 98 / 113 (both as
Table 1). The 49th public lung image is the archive's 63rd HPA-named lung image: 38829_81799_A_2_4_lung (patient 2268), whose
annotation (76 bytes, CRC-32 6f24e7d8) is a UTF-8 BOM and one Feature with an empty Polygon, i.e. no outline at all. The
paper's Table 1 (48 public lung images, 188 FTUs) leaves it out; so does this list (PUBLIC_WITHOUT_OUTLINE, recorded as
excluded_without_outline): it would be a training image with no alveolus marked, never a usable record.
Selected (user decision 2026-12-01, docs/manual_downloads_round4_2026-11-30.md section F): the public images of lung, prostate
and spleen, each with its annotation (2 x 194 members). The 157 public kidney and large-intestine images were the external
test set of the HtK paper (doi:10.1038/s42003-023-04848-5) and are excluded (CTPelvic1K precedent); their names are recorded.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path(__file__).with_name("hthb_members.json")
GROUP = "hthb"
ENTRIES = {"lung": "hthb_lung_alveolus", "prostate": "hthb_prostate_acinus", "spleen": "hthb_spleen_white_pulp"}
ORGANS = ("kidney", "largeintestine", "lung", "prostate", "spleen")
KEEP = ("lung", "prostate", "spleen")
ARCHIVE = "data.zip"
MINIMAL = "data/minimal_metadata.csv"
EXTENDED = "data/extended_metadata_with_rle_gt_masks.csv"         # hidden-test ground truth: never read
COLUMNS = ("tissue_name", "antibody_id", "patient_id", "age", "sex", "tmaslide_id", "data_type", "filename")
DATA_TYPES = {"public": "train", "private": "test", "hubmap": "test"}
# doi:10.1038/s41467-023-40291-0 Table 1 ('Public HPA data'; 'Private HPA data'; 'HuBMAP data')
PAPER_PUBLIC = {"kidney": 99, "largeintestine": 58, "lung": 48, "prostate": 93, "spleen": 53}
PAPER_PUBLIC_DONORS_MF = {"kidney": (5, 3), "largeintestine": (3, 4), "lung": (4, 4), "prostate": (8, 0), "spleen": (4, 4)}
PAPER_PUBLIC_AGES = {"kidney": (28, 73), "largeintestine": (47, 84), "lung": (21, 78), "prostate": (37, 76),
                     "spleen": (21, 82)}
PAPER_PRIVATE = {"kidney": 19, "largeintestine": 18, "lung": 14, "prostate": 18, "spleen": 12}
# 'public' rows the paper's Table 1 does not count because their annotation holds no outline: organ -> {stem: (annotation
# bytes, CRC-32)} as the central directory gives them (no member is read; the archive md5 is checked first). Never listed.
PUBLIC_WITHOUT_OUTLINE = {"lung": {"38829_81799_A_2_4_lung": (76, "6f24e7d8")}}   # BOM + one Feature, empty Polygon
PAPER_HUBMAP = {"kidney": 79, "largeintestine": 43, "lung": 115, "prostate": 98, "spleen": 113}
HPA_NAME = re.compile(r"^(?P<antibody>\d+)_(?P<slide>\d+)_[A-Z]_\d+_\d+_(?P<organ>[a-z]+)$")
MEMBER = re.compile(r"^data/(?P<kind>images|annotations)/(?P<organ>[a-z]+)/(?P<stem>[^/]+)\.(?P<ext>tif|json)$")
FOLDERS = {"data/", "data/images/", "data/annotations/"} | {f"data/{k}/{o}/" for k in ("images", "annotations")
                                                            for o in ORGANS}


def image_member(organ: str, stem: str) -> str:
    return f"data/images/{organ}/{stem}.tif"


def annotation_member(organ: str, stem: str) -> str:
    return f"data/annotations/{organ}/{stem}.json"


def pairs_of(names: list[str]) -> set[tuple[str, str]]:
    """{(organ, stem)} of the image / annotation pairs; raises on any member outside the documented layout."""
    images, annotations = set(), set()
    for name in names:
        if name in FOLDERS or name in (MINIMAL, EXTENDED):
            continue
        m = MEMBER.match(name)
        if not m or m["organ"] not in ORGANS or (m["kind"] == "images") != (m["ext"] == "tif"):
            raise ValueError(f"unexpected member {name!r}")
        (images if m["kind"] == "images" else annotations).add((m["organ"], m["stem"]))
    if images != annotations:
        raise ValueError(f"images without annotation {sorted(images - annotations)[:3]}, annotations without image "
                         f"{sorted(annotations - images)[:3]}")
    for required in (MINIMAL, EXTENDED):
        if required not in names:
            raise ValueError(f"{required} missing from the archive")
    return images


def _num(value: str) -> str | None:
    """'2184.0' -> '2184'; '' / 'nan' -> None."""
    v = (value or "").strip()
    if not v or v.lower() == "nan":
        return None
    try:
        f = float(v)
    except ValueError:
        return v
    return str(int(f)) if f.is_integer() else v


def read_minimal(raw: bytes) -> list[dict]:
    """Rows of minimal_metadata.csv with the eight documented columns (extra columns, e.g. a pandas index, ignored)."""
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
    missing = [c for c in COLUMNS if c not in (reader.fieldnames or [])]
    if missing:
        raise ValueError(f"{MINIMAL}: columns {missing} missing (has {reader.fieldnames})")
    return [{c: (row.get(c) or "").strip() for c in COLUMNS} for row in reader]


def _stem(filename: str) -> str:
    return re.sub(r"\.(tif|tiff|json)$", "", filename.strip(), flags=re.I)


def select(names: list[str], rows: list[dict], cd: dict[str, tuple[int, str]]) -> dict:
    """The kept training members and table from the central directory (names; cd: file member -> (bytes, CRC-32 hex)) and
    the minimal metadata rows."""
    pairs = pairs_of(names)
    seen: dict[tuple[str, str], str] = {}
    by_type: dict[str, Counter] = defaultdict(Counter)
    public: dict[str, list[dict]] = defaultdict(list)
    for i, row in enumerate(rows, 2):
        organ, dtype, stem = row["tissue_name"].lower(), row["data_type"].lower(), _stem(row["filename"])
        if dtype not in DATA_TYPES:
            raise ValueError(f"{MINIMAL} line {i}: data_type {row['data_type']!r} not in {sorted(DATA_TYPES)}")
        if organ not in ORGANS:
            raise ValueError(f"{MINIMAL} line {i}: tissue_name {row['tissue_name']!r} not in {ORGANS}")
        if (organ, stem) not in pairs:
            raise ValueError(f"{MINIMAL} line {i}: {organ}/{stem} has no image + annotation pair in the archive")
        if (organ, stem) in seen:
            raise ValueError(f"{MINIMAL} line {i}: {organ}/{stem} listed twice")
        seen[(organ, stem)] = dtype
        by_type[dtype][organ] += 1
        if dtype == "public":
            m = HPA_NAME.match(stem)
            if not m or m["organ"] != organ:
                raise ValueError(f"{MINIMAL} line {i}: public image {stem!r} is not an HPA-named {organ} image")
            public[organ].append({"organ": organ, "stem": stem, "patient_id": _num(row["patient_id"]),
                                  "antibody_id": _num(row["antibody_id"]), "tmaslide_id": _num(row["tmaslide_id"]),
                                  "age": _num(row["age"]), "sex": (row["sex"][:1] or "?").upper()})
    aside: dict[str, list[str]] = {}
    for organ, pinned in sorted(PUBLIC_WITHOUT_OUTLINE.items()):
        for stem, (size, crc) in sorted(pinned.items()):
            if seen.get((organ, stem)) != "public":
                raise ValueError(f"PUBLIC_WITHOUT_OUTLINE: {stem!r} is not a public {organ} image "
                                 f"({seen.get((organ, stem))!r})")
            member = annotation_member(organ, stem)
            if tuple(cd.get(member, ())) != (size, crc):
                raise ValueError(f"PUBLIC_WITHOUT_OUTLINE: {member} is {cd.get(member)} in the central directory, pinned "
                                 f"({size}, {crc!r}): another annotation than the one checked")
            aside.setdefault(organ, []).append(stem)
        public[organ] = [r for r in public[organ] if r["stem"] not in pinned]
    got_public = {o: len(public[o]) for o in ORGANS}
    if got_public != PAPER_PUBLIC:
        raise ValueError(f"public (training) images per organ {got_public} (PUBLIC_WITHOUT_OUTLINE set aside) != paper "
                         f"Table 1 {PAPER_PUBLIC}")
    paper_check = {}
    for organ in ORGANS:
        donors = {}
        for r in public[organ]:
            donors.setdefault(r["patient_id"] or f"image:{r['stem']}", r["sex"])
        ages = [float(r["age"]) for r in public[organ] if re.fullmatch(r"\d+(\.\d+)?", r["age"] or "")]
        mf = (sum(s == "M" for s in donors.values()), sum(s == "F" for s in donors.values()))
        age_range = [min(ages), max(ages)] if ages else None
        paper_check[organ] = {
            "donors_m_f": list(mf), "paper_donors_m_f": list(PAPER_PUBLIC_DONORS_MF[organ]),
            "ages": age_range, "paper_ages": list(PAPER_PUBLIC_AGES[organ]),
            "private": by_type["private"][organ], "paper_private": PAPER_PRIVATE[organ],
            "hubmap": by_type["hubmap"][organ], "paper_hubmap": PAPER_HUBMAP[organ],
            "matches_paper": (mf == PAPER_PUBLIC_DONORS_MF[organ]
                              and age_range == [float(a) for a in PAPER_PUBLIC_AGES[organ]]
                              and by_type["private"][organ] == PAPER_PRIVATE[organ]
                              and by_type["hubmap"][organ] == PAPER_HUBMAP[organ])}
    kept = sorted((r for o in KEEP for r in public[o]), key=lambda r: (r["organ"], r["stem"]))
    members = sorted([image_member(r["organ"], r["stem"]) for r in kept]
                     + [annotation_member(r["organ"], r["stem"]) for r in kept])
    for n in members:                             # belt and braces: only public images of the kept organs
        m = MEMBER.match(n)
        if not m or m["organ"] not in KEEP or seen.get((m["organ"], m["stem"])) != "public":
            raise AssertionError(f"non-training member selected: {n!r}")
    donors = {o: {r["patient_id"] or f"image:{r['stem']}" for r in kept if r["organ"] == o} for o in KEEP}
    return {
        "members": members,
        "images": {f"{r['organ']}/{r['stem']}": {k: r[k] for k in ("organ", "patient_id", "antibody_id", "tmaslide_id")}
                   for r in kept},
        "excluded_training": {o: sorted(r["stem"] for r in public[o]) for o in ORGANS if o not in KEEP},
        "excluded_without_outline": {o: sorted(s) for o, s in aside.items()},
        "counts": {"pairs_in_archive": dict(sorted(Counter(o for o, _ in pairs).items())),
                   "metadata_rows": {t: dict(sorted(c.items())) for t, c in sorted(by_type.items())},
                   "kept_images": dict(sorted(Counter(r["organ"] for r in kept).items())),
                   "kept_donors": {**{o: len(donors[o]) for o in KEEP}, "distinct": len(set().union(*donors.values()))},
                   "kept_members": len(members),
                   "pairs_without_metadata": sorted(f"{o}/{s}" for o, s in pairs - set(seen))},
        "paper_check": paper_check,
    }


def archive() -> tuple[Path, dict]:
    """The placed data.zip and its registry ref, after the ledger gate of every hthb entry."""
    from data_engine.download import RAW
    from data_engine.guard import assert_dataset_not_excluded
    from data_engine.registry.ledger import assert_dataset_approved, load_entries, load_ledger
    ledger, entries = load_ledger(), load_entries()
    refs = []
    for eid in ENTRIES.values():
        entry = entries[eid]
        assert_dataset_not_excluded(entry["name"])
        assert_dataset_approved(eid, ledger, entries)
        if entry["source"].get("download_group") != GROUP:
            raise SystemExit(f"{eid}: download_group is not {GROUP!r}")
        refs += [r for r in entry["source"]["download"] if r.get("filename") == ARCHIVE]
    if not refs or any((r["bytes"], r["md5"]) != (refs[0]["bytes"], refs[0]["md5"]) for r in refs):
        raise SystemExit(f"the hthb entries must declare one {ARCHIVE} ref (bytes, md5)")
    return RAW / GROUP / "_downloads" / ARCHIVE, refs[0]


def build() -> dict:
    from data_engine.guard import assert_not_quarantined
    path, ref = archive()
    assert_not_quarantined(path)
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    size = path.stat().st_size
    if size != int(ref["bytes"]) or h.hexdigest() != ref["md5"]:
        raise SystemExit(f"{ARCHIVE}: {size} bytes md5 {h.hexdigest()}, declared {ref['bytes']} / {ref['md5']}")
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        cd = {i.filename: (i.file_size, f"{i.CRC:08x}") for i in z.infolist() if not i.is_dir()}
        info = z.getinfo(MINIMAL)
        raw = z.read(MINIMAL)                     # the only member read; the extended CSV and all images stay unread
    data = select(names, read_minimal(raw), cd)
    return {"entries": ENTRIES, "group": GROUP,
            "source": {"archive": ARCHIVE, "bytes": size, "md5": h.hexdigest(), "members": len(names),
                       "metadata": {"member": MINIMAL, "bytes": info.file_size, "crc32": f"{info.CRC:08x}",
                                    "sha256": hashlib.sha256(raw).hexdigest()}},
            "rule": "the public (training) images of lung, prostate and spleen with their annotations (minimal_metadata.csv "
                    "data_type 'public'); never the kidney and large-intestine training images (user decision 2026-12-01), "
                    "the 'private' and 'hubmap' test images, or the two metadata CSVs",
            "n_members": len(data["members"]),
            "sha256_of_names": hashlib.sha256("\n".join(data["members"]).encode()).hexdigest(), **data}


def main() -> int:
    data = build()
    OUT.write_text(json.dumps(data, indent=0, sort_keys=False) + "\n")
    print(json.dumps({k: v for k, v in data.items() if k not in ("members", "images", "excluded_training")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
