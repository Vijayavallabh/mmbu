"""RAM-H1200: allow-list builder (data_engine.fetch_lists.ram_h1200_allow) and adapter (data_engine.adapters.custom.ram_h1200)
on synthetic data.

The release keeps validation and test material in their own folders, which are never fetched. The synthetic release still
puts validation / test images on disk and validation / test entries into the training label files, with values that raise
if they are ever used (unknown COCO category, score 9, a third-party centre). So the tests prove that every table is filtered
to the training identifiers first and that no validation or test identifier reaches a record of any mode."""
import copy
import functools
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.fetch_lists import ram_h1200_allow as A
from data_engine.registry.ledger import load_entries as _load_entries

SNAP = "_hf/TokyoTechMagicYang__RAM-H1200-v1"
TRAIN = ["JP_HMCRD_P0001_20200101_0001_L", "JP_SARC_P0002_20200101_0002_R", "JP_SCGH_P0001_20200101_0003_L"]
VAL, TEST = ["JP_HMCRD_P0003_20200101_0004_L"], ["JP_HU2_P0004_20200101_0005_R"]
VALTEST = set(VAL + TEST)
W, H = 30, 40


@functools.lru_cache(maxsize=1)
def load_entries() -> dict:
    return _load_entries()


def _xlsx(path: Path, sheet: str, rows: list[list[str]]) -> None:
    def ref(c, r):
        s = ""
        c += 1
        while c:
            c, k = divmod(c - 1, 26)
            s = chr(65 + k) + s
        return f"{s}{r}"
    body = "".join(f'<row r="{i + 1}">' + "".join(f'<c r="{ref(j, i + 1)}" t="inlineStr"><is><t>{v}</t></is></c>'
                                                  for j, v in enumerate(row)) + "</row>" for i, row in enumerate(rows))
    m = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    r = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/workbook.xml", f'<workbook xmlns="{m}" xmlns:r="{r}"><sheets><sheet name="{sheet}" sheetId="1" '
                                      f'r:id="rId1"/></sheets></workbook>')
        z.writestr("xl/_rels/workbook.xml.rels", '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/'
                                                 'relationships"><Relationship Id="rId1" Target="worksheets/sheet1.xml"/>'
                                                 '</Relationships>')
        z.writestr("xl/worksheets/sheet1.xml", f'<worksheet xmlns="{m}"><sheetData>{body}</sheetData></worksheet>')


def _meta_rows(ids, centre_of=None):
    rows = [["Mapped Image Stem", "StudyID", "Normalized PatientID", "isRA", "Sex", "Age", "Center", "PixelSpacing", "ImageSize", "LR"]]
    for i in ids:
        c = (centre_of or {}).get(i, i.split("_")[1])
        rows.append([i[:-2], "1", str(int(i.split("_")[2][1:])), "1", "F", "50", c, "[0.15, 0.15]", "[1670, 2010]", "LR"])
    return rows


def _rle(mask: np.ndarray) -> dict:
    """Uncompressed COCO RLE (column-major runs, starting with background)."""
    flat = mask.T.ravel().astype(np.uint8)
    runs, cur, n = [], 0, 0
    for v in flat:
        if v == cur:
            n += 1
        else:
            runs.append(n)
            cur, n = v, 1
    runs.append(n)
    return {"size": [int(mask.shape[0]), int(mask.shape[1])], "counts": runs}


def _rect(y0, y1, x0, x1):
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = True
    return m


def _listing():
    f = ["README.md", "Metadata.xlsx"]
    for split, ids in (("train", TRAIN), ("val", VAL), ("test", TEST)):
        f += [f"Segmentation/{split}/{i}.bmp" for i in ids]
        f += [f"SvdH_Scoring/SvdH_BE_Scoring/{split}/{i}/{j}.bmp" for i in ids for j in ("IP", "R")]
        f += [f"SvdH_Scoring/SvdH_JSN_Scoring/{split}/{i}/{j}.bmp" for i in ids for j in ("SC", "STT")]
    return f


# ---- allow-list builder ---------------------------------------------------------------------------------------------------
def _meta(tmp_path, ids, centre_of=None):
    p = tmp_path / "Metadata.xlsx"
    _xlsx(p, A.META_SHEET, _meta_rows(ids, centre_of))
    return A.metadata_rows(p)


def test_allow_select_rule(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "EXPECTED", {"train": 3, "val": 1, "test": 1})
    data = A.select(_listing(), _meta(tmp_path, TRAIN + VAL + TEST))
    assert data["ids"] == sorted(TRAIN) and not set(data["ids"]) & VALTEST
    assert data["counts"]["train_patients"] == 3 and data["third_party_rows"] == 0
    chosen = A.expand(data["ids"], _listing(), ["Segmentation/train/{id}.bmp", "SvdH_Scoring/SvdH_BE_Scoring/train/{id}/*",
                                                "SvdH_Scoring/SvdH_JSN_Scoring/train/{id}/*"])
    assert len(chosen) == 15 and not [f for f in chosen if "/val/" in f or "/test/" in f]


@pytest.mark.parametrize("case", ["folders_differ", "patient_in_two_splits", "foreign_token", "third_party_majority",
                                  "centre_differs", "patient_differs"])
def test_allow_select_refuses(tmp_path, monkeypatch, case):
    monkeypatch.setattr(A, "EXPECTED", {"train": 3, "val": 1, "test": 1})
    files, ids, centre_of = _listing(), TRAIN + VAL + TEST, None
    if case == "folders_differ":
        files = [f for f in files if not f.startswith(f"SvdH_Scoring/SvdH_JSN_Scoring/train/{TRAIN[0]}")]
    elif case == "patient_in_two_splits":
        files = [f.replace("JP_HMCRD_P0003", "JP_HMCRD_P0001") for f in files]
    elif case == "foreign_token":
        files = [f.replace("JP_SARC_P0002", "JP_EXT_P0002") for f in files]
        ids = [i.replace("JP_SARC_P0002", "JP_EXT_P0002") for i in ids]
    elif case == "third_party_majority":
        centre_of = {i: "RADIOPAEDIA" for i in ids[:3]}
    elif case == "centre_differs":
        centre_of = {TRAIN[0]: "SCGH"}
    else:
        meta = _meta(tmp_path, ids)
        meta[TRAIN[1][:-2]]["Normalized PatientID"] = "7"
        with pytest.raises(ValueError):
            A.select(files, meta)
        return
    with pytest.raises(ValueError):
        A.select(files, _meta(tmp_path, ids, centre_of))


# ---- adapter ----------------------------------------------------------------------------------------------------------------
def _release(raw: Path, allow: bool = True, extra_category: str | None = None, centre_of=None) -> Path:
    snap = raw / SNAP
    seg = snap / "Segmentation"
    for split, ids in (("train", TRAIN), ("val", VAL), ("test", TEST)):        # val / test on disk: never listed
        (seg / split).mkdir(parents=True)
        for i in ids:
            Image.fromarray(np.full((H, W), 80, np.uint8)).save(seg / split / f"{i}.bmp")
    cats = load_entries()["ram_h1200_hand_bones"]["adapter_args"]["categories"]
    coco_cats = [{"id": 0, "name": "bone-6U7D-RuyD"}] + [{"id": k + 1, "name": c} for k, c in enumerate(cats)] + \
        [{"id": 90, "name": "SoftTissue"}, {"id": 91, "name": "Ring"}]
    if extra_category:
        coco_cats.append({"id": 92, "name": extra_category})
    cid = {c["name"]: c["id"] for c in coco_cats}
    images, anns = [], []
    for n, i in enumerate(TRAIN + VAL + TEST):
        images.append({"id": n, "file_name": f"{i}.bmp", "width": W, "height": H})
        if i in VALTEST:
            anns.append({"id": len(anns), "image_id": n, "category_id": 999, "segmentation": _rle(_rect(0, 5, 0, 5))})
            continue
        def add(name, m):
            anns.append({"id": len(anns), "image_id": n, "category_id": cid[name], "segmentation": _rle(m)})
        add("SoftTissue", _rect(0, 40, 0, 30))
        add("Radius", _rect(20, 40, 0, 20))                       # large; overlaps Ulna and Scaphoid
        add("Ulna", _rect(30, 40, 15, 30))
        add("Ulna", _rect(5, 7, 25, 27))                          # a second, small piece
        add("Scaphoid", _rect(18, 24, 2, 8))
        add("Sesamoid", _rect(1, 3, 1, 3))
        add("Sesamoid", _rect(1, 4, 10, 13))
        add("Ring", _rect(10, 12, 10, 12))
        if extra_category:
            add(extra_category, _rect(12, 14, 12, 14))
    (seg / "train/_annotations_bone_rle.coco.json").write_text(json.dumps({"images": images, "annotations": anns,
                                                                           "categories": coco_cats}))
    for mode, joints, prefix in (("BE", ["IP", "R"], "BE_"), ("JSN", ["SC", "STT"], "JSN_")):
        d = snap / f"SvdH_Scoring/SvdH_{mode}_Scoring"
        for split, ids in (("train", TRAIN), ("val", VAL), ("test", TEST)):
            for i in ids:
                (d / split / i).mkdir(parents=True)
                for j in joints:
                    Image.fromarray(np.full((10, 10), 100, np.uint8)).save(d / split / i / f"{j}.bmp")
        scores = {f"{i}.bmp": {prefix + j: (k + n) % 3 for k, j in enumerate(joints)} for n, i in enumerate(TRAIN)}
        scores.update({f"{i}.bmp": {prefix + j: 9 for j in joints} for i in VALTEST})            # unusable values
        tag = mode.lower()
        (d / "train" / f"_annotation_{tag}_scores.json").write_text(json.dumps(scores))
        jc = [{"id": k, "name": j} for k, j in enumerate(joints)]
        jimgs, janns = [], []
        for n, i in enumerate(TRAIN + VAL + TEST):
            jimgs.append({"id": n, "file_name": f"{i}.bmp", "width": W, "height": H})
            for k, j in enumerate(joints):
                cat = k if i not in VALTEST else 999
                box = [25.0, 30.0, 10.0, 5.0] if k == 0 else [2.0, 3.0, 4.0, 5.0]
                janns.append({"id": len(janns), "image_id": n, "category_id": cat, "bbox": box})
        (d / "train" / f"_annotations_{tag}_joint_detection.coco.json").write_text(json.dumps(
            {"images": jimgs, "annotations": janns, "categories": jc}))
    vt_centres = {i: "RADIOPAEDIA" for i in VALTEST}                                 # would raise if ever checked
    _xlsx(snap / "Metadata.xlsx", "Sheet1", _meta_rows(TRAIN + VAL + TEST, {**vt_centres, **(centre_of or {})}))
    if allow:
        p = raw / "_fetch/hf/allow_ids.json"
        p.parent.mkdir(parents=True)
        p.write_text(json.dumps({"ids": sorted(TRAIN)}))
    return snap


def _entry(eid: str, **args) -> dict:
    e = copy.deepcopy(load_entries()[eid])
    e["adapter_args"].update(args)
    return e


def _run(entry, raw):
    stats = Counter()
    return list(iter_dataset(entry, raw, raw.parent / "work", stats, source="raw")), stats


VALTEST_GROUPS = {"HMCRD_P0003", "HU2_P0004"}


def _no_valtest(recs):
    """No record of a validation / test identifier or patient."""
    assert recs
    return not any(v in r["relpath"] for r in recs for v in VALTEST) and not any(r["group"] in VALTEST_GROUPS for r in recs)


def test_bones_records(tmp_path):
    raw = tmp_path / "ram_h1200"
    _release(raw)
    recs, stats = _run(_entry("ram_h1200_hand_bones"), raw)
    assert [r["relpath"] for r in recs] == [f"Segmentation/train/{i}.bmp" for i in sorted(TRAIN)]
    assert _no_valtest(recs) and stats["allow_list_checked"] == 1
    assert stats["skipped_category:SoftTissue"] == 3 and stats["skipped_category:Ring"] == 3 and stats["pieces_merged:Ulna"] == 3
    r = next(r for r in recs if r["relpath"].endswith(f"{TRAIN[0]}.bmp"))
    assert r["group"] == "HMCRD_P0001" and r["official_split"] == "train" and r["detection_ok"] is True
    cats = load_entries()["ram_h1200_hand_bones"]["adapter_args"]["categories"]
    lab = np.asarray(Image.open(r["mask"]))
    v = {c: k + 1 for k, c in enumerate(cats)}
    assert lab[35, 17] == v["Ulna"] and lab[20, 4] == v["Scaphoid"] and lab[25, 10] == v["Radius"]   # smaller wins
    assert lab[11, 11] == 0                                    # the Ring is not emitted
    assert sorted(r["mask_labels"]) == sorted(["Radius", "Ulna", "Scaphoid", "Sesamoid"])
    boxes = Counter(r["box_labels"])
    assert boxes == {"Radius": 1, "Ulna": 1, "Scaphoid": 1, "Sesamoid": 2}
    assert r["boxes"][r["box_labels"].index("Ulna")] == [15.0, 30.0, 15.0, 10.0]                    # the larger piece


@pytest.mark.parametrize("case", ["unknown_category", "third_party_centre", "allow_list_differs"])
def test_bones_refuses(tmp_path, case):
    raw = tmp_path / "ram_h1200"
    if case == "unknown_category":
        _release(raw, extra_category="Bone fragment")
    elif case == "third_party_centre":
        _release(raw, centre_of={TRAIN[1]: "RADIOPAEDIA"})
    else:
        _release(raw)
        (raw / "_fetch/hf/allow_ids.json").write_text(json.dumps({"ids": TRAIN[:2]}))
    with pytest.raises(AdapterError):
        _run(_entry("ram_h1200_hand_bones"), raw)


@pytest.mark.parametrize("eid,mode,joints,prefix", [("ram_h1200_erosion_score", "erosion", ["IP", "R"], "BE_"),
                                                    ("ram_h1200_jsn_score", "jsn", ["SC", "STT"], "JSN_")])
def test_score_records(tmp_path, eid, mode, joints, prefix):
    raw = tmp_path / "ram_h1200"
    _release(raw)
    folder = "BE" if mode == "erosion" else "JSN"
    tag = folder.lower()
    entry = _entry(eid, joints=joints, score_prefix=prefix,
                   score_file=f"SvdH_Scoring/SvdH_{folder}_Scoring/train/_annotation_{tag}_scores.json",
                   boxes_file=f"SvdH_Scoring/SvdH_{folder}_Scoring/train/_annotations_{tag}_joint_detection.coco.json")
    recs, stats = _run(entry, raw)
    assert _no_valtest(recs)                                  # validation / test entries hold score 9 and category 999
    crops = [r for r in recs if r.get("joint")]
    whole = [r for r in recs if not r.get("joint")]
    assert len(crops) == 6 and len(whole) == 3
    first = {r["joint"]: r["labels"] for r in crops if TRAIN[0] in r["relpath"]}
    assert first == {joints[0]: ["0"], joints[1]: ["1"]}       # (k + n) % 3 for the first training id (n = 0)
    w = next(r for r in whole if TRAIN[0] in r["relpath"])
    assert w["labels"] == [] and w["box_joints"] == joints and w["box_labels"] == ["0", "1"] and w["detection_ok"] is False
    assert w["boxes"][0] == [25.0, 30.0, 5.0, 5.0] and stats["box_clipped"] == 3             # clipped to the 30 x 40 image


def test_registry_arguments():
    ents = load_entries()
    b = ents["ram_h1200_hand_bones"]
    assert b["adapter_args"]["categories"] == [lab["native"] for lab in b["labels"]]
    assert b["adapter_args"]["multi_instance"] == ["Sesamoid"] and "SoftTissue" in b["adapter_args"]["skip_categories"]
    for eid, n, prefix in (("ram_h1200_erosion_score", 16, "BE_"), ("ram_h1200_jsn_score", 15, "JSN_")):
        a = ents[eid]["adapter_args"]
        assert len(a["joints"]) == n and a["score_prefix"] == prefix
        assert set(a["score_values"].values()) == {lab["native"] for lab in ents[eid]["labels"]}
    for eid in ("ram_h1200_hand_bones", "ram_h1200_erosion_score", "ram_h1200_jsn_score"):
        e = ents[eid]
        assert e["source"]["download_group"] == "ram_h1200" and "training_hold" not in e   # lifted 2026-11-28 (ram_test)
        assert e["training_exclude"]["ids_file"] == "ram_training_exclude.json" and "lifted 2026-11-28" in e["notes"]
        assert e["adapter_args"]["internal_centres"] == ["HMCRD", "SCGH", "SARC", "HU1", "HU2", "HU3"]
        assert e["license"]["tier"] == "B" and e["mmbu_source_risk"] == "nc_hidden_only"
