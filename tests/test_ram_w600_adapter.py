"""RAM-W600 adapter (data_engine.adapters.custom.ram_w600) on a synthetic release.

Validation and test material sits next to the training material, as in the release: shared image folders, val/test folders,
and val/test rows in Metadata.xlsx, JointBE_SvdH_GT.json and Joints.coco.json. Those rows carry values that raise if they are
ever used (score 4, an unknown COCO category), so the tests also prove that every table is filtered to the training
identifiers first. No validation or test identifier may reach a record of either mode."""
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
from data_engine.registry.ledger import load_entries as _load_entries

SNAP = "_hf/TokyoTechMagicYang__RAM-W600"
JOINTS = {"Metacarpal1st": "1st MC", "Trapzium": "Trapz", "Scaphoid": "Sc", "Lunate": "Lu", "DistalRadius": "DR",
          "DistalUlna": "DU"}
SEG = {"train": ["0001_0001_L", "0002_0001_R", "0003_0001_L"], "val": ["0004_0001_L"], "test": ["0005_0001_R"]}
ERO = {"train": ["0001_0001_L", "0003_0001_L", "0006_0001_R"], "val": ["0007_0001_L"], "test": ["0008_0001_R"]}
INST = {"0001": "HMCRD", "0002": "HMCRD", "0003": "TUOMC", "0004": "HMCRD", "0005": "HU", "0006": "HU", "0007": "SCGH",
        "0008": "HMCRD"}
TRAIN_SCORES = {"0001_0001_L": {"Metacarpal1st": "0", "Trapzium": "1", "Scaphoid": "2", "Lunate": "0", "DistalRadius": "3",
                                "DistalUlna": "5"},
                "0003_0001_L": {j: "1" for j in JOINTS},
                "0006_0001_R": {"Metacarpal1st": "1", "Trapzium": "0", "Scaphoid": "2", "Lunate": "0", "DistalRadius": "0",
                                "DistalUlna": "0"}}
VALTEST = set(SEG["val"] + SEG["test"] + ERO["val"] + ERO["test"])
W = H = 40


@functools.lru_cache(maxsize=1)
def load_entries() -> dict:
    return _load_entries()


def _xlsx(path: Path, sheet: str, rows: list[list[str]]) -> None:
    """Minimal workbook with inline strings (the parts the adapter's stdlib reader uses)."""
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


def _release(raw: Path, allow: bool = True) -> Path:
    snap = raw / SNAP
    ids = sorted(set(sum(SEG.values(), []) + sum(ERO.values(), [])))
    (snap / "BoneSegmentation/images").mkdir(parents=True)
    for i in sorted(set(sum(SEG.values(), []))):                      # one shared image folder for every split
        Image.fromarray(np.full((H, W), 90, np.uint8)).save(snap / "BoneSegmentation/images" / f"{i}.bmp")
    for split, lst in SEG.items():
        d = snap / "BoneSegmentation/masks" / split
        d.mkdir(parents=True)
        for i in lst:
            m = np.zeros((14, H, W), np.int8)
            for c in range(14):
                m[c, 2 + c:10 + c, 2:12] = 1                              # overlapping rectangles, all 8 x 10 px
            m[0, :, :] = 0
            m[0, 0:30, 0:30] = 1                                          # channel 0 large, overlaps the small ones
            m[9, 35:37, 35:37] = 1                                        # a second, small component of channel 9
            np.save(d / f"{i}.npy", m)
    for split, lst in ERO.items():
        for i in lst:
            d = snap / "SvdHBEScoreClassification" / split / i
            d.mkdir(parents=True)
            for j in JOINTS:
                Image.fromarray(np.full((12, 12, 3), 120, np.uint8)).save(d / f"{j}.bmp")
    (snap / "JointLocationDetection/images").mkdir(parents=True)
    for i in sorted(set(sum(ERO.values(), []))):
        Image.fromarray(np.full((H, W), 60, np.uint8)).save(snap / "JointLocationDetection/images" / f"{i}.bmp")
    gt = []
    for i in sorted(set(sum(ERO.values(), []))):
        if i in TRAIN_SCORES:
            joints = {j: (0 if INST[i[:4]] == "HU" else int(v)) for j, v in TRAIN_SCORES[i].items()}   # the JSON zeroes HU
        else:
            joints = {j: 4 for j in JOINTS}                               # validation / test: unusable values
        gt.append({"identifier": i, "patient_id": i[:4], "study_id": i[5:9], "hand": i[-1], "joints": joints})
    (snap / "SvdHBEScoreClassification/JointBE_SvdH_GT.json").write_text(json.dumps(gt))
    cats = [{"id": 0, "name": "joint"}] + [{"id": k + 1, "name": j} for k, j in enumerate(sorted(JOINTS))]
    images, anns = [], []
    for n, i in enumerate(sorted(set(sum(ERO.values(), [])))):
        images.append({"id": n, "file_name": f"{i}.bmp", "width": W, "height": H})
        for k, j in enumerate(sorted(JOINTS)):
            cat = k + 1 if i in TRAIN_SCORES else 99                     # validation / test: unknown category
            box = [30.0, 30.0, 12.5, 5.0] if j == "DistalRadius" else [float(2 + 4 * k), 4.0, 5.0, 6.0]
            anns.append({"id": len(anns), "image_id": n, "category_id": cat, "bbox": box})
    (snap / "JointLocationDetection/Joints.coco.json").write_text(json.dumps({"images": images, "annotations": anns,
                                                                               "categories": cats}))
    header = ["Mapped Image Stem", "PatientID", "InstitutionName"] + [f"{p}_{s}" for s in "LR" for p in JOINTS.values()]
    rows = [header]
    for i in ids:
        cells = {f"{p}_{s}": "4" for s in "LR" for p in JOINTS.values()}   # unusable unless overwritten below
        if i in TRAIN_SCORES:
            cells.update({f"{JOINTS[j]}_{i[-1]}": v for j, v in TRAIN_SCORES[i].items()})
        rows.append([i[:9], str(int(i[:4])), INST[i[:4]]] + [cells[h] for h in header[3:]])
    rows.append(["EXT_0001_0001", "EXT_0001", "DHA"] + ["" for _ in header[3:]])
    _xlsx(snap / "Metadata.xlsx", "Filtered", rows)
    if allow:
        p = raw / "_fetch/hf/allow_ids.json"
        p.parent.mkdir(parents=True)
        p.write_text(json.dumps({"ids": sorted(set(SEG["train"]) | set(ERO["train"])), "segmentation_ids": SEG["train"],
                                 "erosion_ids": ERO["train"]}))
    return snap


def _entry(eid: str, **args) -> dict:
    e = copy.deepcopy(load_entries()[eid])
    e["adapter_args"]["cross_task_drop"] = ["0009_0001_L"]
    e["adapter_args"].update(args)
    return e


def _run(entry: dict, raw: Path) -> tuple[list[dict], Counter]:
    stats = Counter()
    return list(iter_dataset(entry, raw, raw.parent / "work", stats, source="raw")), stats


def _ids_in(rec: dict) -> set[str]:
    return {i for i in VALTEST | set(sum(SEG.values(), [])) | set(sum(ERO.values(), [])) if i in rec["relpath"]}


def test_bones_records_only_training_ids_smaller_bone_wins(tmp_path):
    raw = tmp_path / "ram_w600"
    _release(raw)
    recs, stats = _run(_entry("ram_w600_wrist_bones"), raw)
    assert [r["relpath"] for r in recs] == ["BoneSegmentation/images/0001_0001_L.bmp", "BoneSegmentation/images/0002_0001_R.bmp",
                                            "BoneSegmentation/images/0003_0001_L.bmp"]       # 0003 is TUOMC: internal
    assert not [k for k in stats if k.startswith("skip:institution:")] and stats["allow_list_checked"] == 1
    assert not any(_ids_in(r) & VALTEST for r in recs)
    r = recs[0]
    assert r["official_split"] == "train" and r["group"] == "0001" and r["detection_ok"] is True
    channels = load_entries()["ram_w600_wrist_bones"]["adapter_args"]["channels"]
    lab = np.asarray(Image.open(r["mask"]))
    assert lab[5, 5] != 1 and lab[25, 25] == 1                  # channel 0 (largest) loses the shared pixels only
    assert lab[3, 2] == 2                                        # channel 1 keeps its full extent where it overlaps channel 0
    assert sorted(r["mask_labels"]) == sorted(channels) and r["labels"] == r["mask_labels"]
    box = dict(zip(r["box_labels"], r["boxes"]))
    assert box[channels[0]] == [0.0, 0.0, 30.0, 30.0]            # boxes come from the full channel
    assert box[channels[9]] == [2.0, 11.0, 10.0, 8.0]            # largest component only (the 2 x 2 px fragment is ignored)
    assert stats["channels_with_extra_components"] == 3


@pytest.mark.parametrize("eid", ["ram_w600_wrist_bones", "ram_w600_erosion_score"])
def test_tuomc_is_internal_and_unlisted_institutions_are_skipped(tmp_path, eid):
    """TUOMC is RAM-H1200's internal centre HU2 (coordinator decision 2026-11-28), so the registry lists it as internal and
    its hands become records; an institution on neither list (here TUOMC with the earlier list) is skipped and counted."""
    raw = tmp_path / "ram_w600"
    _release(raw)
    assert "TUOMC" in load_entries()[eid]["adapter_args"]["internal_institutions"]
    recs, stats = _run(_entry(eid), raw)
    assert "0003" in {r["group"] for r in recs} and not [k for k in stats if k.startswith("skip:institution:")]
    recs, stats = _run(_entry(eid, internal_institutions=["HMCRD", "SCGH", "HU"]), raw)
    assert "0003" not in {r["group"] for r in recs} and stats["skip:institution:TUOMC"] == 1


@pytest.mark.parametrize("case", ["external_name", "dropped_on_disk", "allow_list_differs", "external_institution"])
def test_bones_refuses_material_that_must_never_be_on_disk(tmp_path, case):
    raw = tmp_path / "ram_w600"
    snap = _release(raw)
    entry = _entry("ram_w600_wrist_bones")
    masks = snap / "BoneSegmentation/masks/train"
    if case == "external_name":
        np.save(masks / "EXT_0001_0001_L.npy", np.zeros((14, H, W), np.int8))
    elif case == "dropped_on_disk":
        entry["adapter_args"]["cross_task_drop"] = ["0002_0001_R"]
    elif case == "allow_list_differs":
        (raw / "_fetch/hf/allow_ids.json").write_text(json.dumps({"segmentation_ids": SEG["train"][:2], "erosion_ids": []}))
    else:
        INST["0002"] = "DHA"
        try:
            _release(tmp_path / "other")
        finally:
            INST["0002"] = "HMCRD"
        raw = tmp_path / "other"
    with pytest.raises(AdapterError):
        _run(entry, raw)


def test_erosion_scores_from_metadata_tables_filtered_first(tmp_path):
    raw = tmp_path / "ram_w600"
    _release(raw)
    recs, stats = _run(_entry("ram_w600_erosion_score"), raw)
    assert not any(_ids_in(r) & VALTEST for r in recs)         # validation / test rows hold score 4 and category 99
    assert {r["relpath"].split("/")[2] if "/train/" in r["relpath"] else Path(r["relpath"]).stem for r in recs} == \
        {"0001_0001_L", "0003_0001_L", "0006_0001_R"}                  # 0003 is TUOMC: internal
    assert not [k for k in stats if k.startswith("skip:institution:")]
    assert stats["json_zero_metadata_nonzero:HU"] == 2 and stats["json_agrees"] == 16   # the JSON agrees on TUOMC hands
    crops = {(Path(r["relpath"]).parent.name, r["joint"]): r["labels"] for r in recs if r.get("joint")}
    assert len(crops) == 18 and crops[("0003_0001_L", "Lunate")] == ["1"]
    assert crops[("0001_0001_L", "DistalUlna")] == ["5"] and crops[("0006_0001_R", "Scaphoid")] == ["2"]   # Metadata.xlsx, not the zeroed JSON
    whole = [r for r in recs if r["relpath"].startswith("JointLocationDetection/")]
    assert len(whole) == 3 and all(r["labels"] == [] and r["detection_ok"] is False and len(r["boxes"]) == 6 for r in whole)
    w = next(r for r in whole if "0001_0001_L" in r["relpath"])
    assert w["box_joints"] == sorted(JOINTS) and w["box_labels"] == [TRAIN_SCORES["0001_0001_L"][j] for j in sorted(JOINTS)]
    assert w["boxes"][w["box_joints"].index("DistalRadius")] == [30.0, 30.0, 10.0, 5.0]   # clipped to the 40 x 40 image
    assert stats["box_clipped"] == 3 and {r["group"] for r in recs} == {"0001", "0003", "0006"}


@pytest.mark.parametrize("case", ["json_disagrees_outside_hu", "score_4_on_a_training_hand"])
def test_erosion_raises_on_inconsistent_training_labels(tmp_path, case):
    raw = tmp_path / "ram_w600"
    snap = _release(raw)
    if case == "json_disagrees_outside_hu":
        p = snap / "SvdHBEScoreClassification/JointBE_SvdH_GT.json"
        gt = json.loads(p.read_text())
        next(e for e in gt if e["identifier"] == "0001_0001_L")["joints"]["Trapzium"] = 2
        p.write_text(json.dumps(gt))
    else:
        TRAIN_SCORES["0001_0001_L"]["Lunate"] = "4"
        try:
            _release(tmp_path / "other")
        finally:
            TRAIN_SCORES["0001_0001_L"]["Lunate"] = "0"
        raw = tmp_path / "other"
    with pytest.raises(AdapterError):
        _run(_entry("ram_w600_erosion_score"), raw)


def test_registry_arguments():
    ents = load_entries()
    b, e = ents["ram_w600_wrist_bones"], ents["ram_w600_erosion_score"]
    ab, ae = b["adapter_args"], e["adapter_args"]
    assert ab["mode"] == "bones" and ae["mode"] == "erosion"
    assert ab["channels"] == [lab["native"] for lab in b["labels"]]
    assert set(ae["score_values"].values()) == {lab["native"] for lab in e["labels"]}
    assert set(ae["label_columns"]) == set(JOINTS) and ae["json_zeroed_institutions"] == ["HU"]
    for a in (ab, ae):
        assert a["internal_institutions"] == ["HMCRD", "SCGH", "HU", "TUOMC"]           # TUOMC reversal, 2026-11-28
        assert a["external_institutions"] == ["DHA", "BTXRD", "FA"]
        assert a["snapshot"] == SNAP and a["allow_list"] == "_fetch/hf/allow_ids.json"
    assert len(ab["cross_task_drop"]) == 68 and len(ae["cross_task_drop"]) == 99
    for x in (b, e):                    # hold lifted 2026-11-28: ram_test installed, drop list + cross-task patients excluded
        assert "training_hold" not in x and "lifted 2026-11-28" in x["notes"] and "ram_test" in x["notes"]
        te = x["training_exclude"]
        assert te["ids_file"] == "ram_training_exclude.json" and te["since"] == "2026-11-28"
