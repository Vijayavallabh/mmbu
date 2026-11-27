"""ARCADE adapter and member list: the train/val-only member selection (no test member can be listed), category mapping
by name, double annotations, byte-identical duplicate frames, near-duplicate groups shared by both objectives, the
split guards decided before any JSON is opened, and the two registry entries."""
import copy
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import arcade as m
from data_engine.fetch_lists import arcade_members as members
from data_engine.registry.ledger import DATASETS

E = {k: yaml.safe_load((DATASETS / f"arcade_{k}.yaml").read_text()) for k in ("syntax", "stenosis")}
ORDER = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "9a", "10", "10a", "11", "12", "12a", "13", "14", "14a", "15",
         "16", "16a", "16b", "16c", "12b", "14b", "stenosis"]          # category ids 1-26 of the release
CID = {n: i + 1 for i, n in enumerate(ORDER)}


# ---- member list ----------------------------------------------------------------------------------------------------
def _names(n_train=1000, n_val=200, n_test=300, extra=()):
    out = []
    for obj in ("syntax", "stenosis"):
        for split, k in (("train", n_train), ("val", n_val), ("test", n_test)):
            out += [f"arcade/{obj}/{split}/", f"arcade/{obj}/{split}/images/",
                    f"arcade/{obj}/{split}/annotations/{split}.json"]
            out += [f"arcade/{obj}/{split}/images/{i}.png" for i in range(1, k + 1)]
    return out + list(extra)


def test_select_keeps_train_and_val_only():
    keep, counts = members.select(_names())
    assert len(keep) == 2 * (1000 + 200 + 2) and not any("/test/" in n for n in keep)
    assert counts["syntax/test/images"] == 300 and counts["stenosis/val/annotations"] == 1
    assert "arcade/syntax/val/annotations/val.json" in keep and "arcade/stenosis/train/images/1000.png" in keep


@pytest.mark.parametrize("bad", [
    ["arcade/syntax/train/images/1.jpg"],                        # unexpected member
    ["arcade/syntax/test/annotations/train.json"],               # annotation JSON in the wrong split folder
    ["arcade/other/train/images/1.png"],
])
def test_select_rejects_layout_drift(bad):
    with pytest.raises(ValueError):
        members.select(_names(extra=bad))


def test_select_rejects_missing_frames():
    names = [n for n in _names() if n != "arcade/stenosis/test/images/17.png"]
    with pytest.raises(ValueError, match="stenosis/test"):
        members.select(names)


def test_committed_member_list_and_fetch_config():
    from data_engine.download import _extract_cfg, include_names, needs_human_resolved
    cfg = _extract_cfg("arcade")
    names = include_names(cfg)
    data = json.loads(members.OUT.read_text())
    assert data["n_members"] == len(names) == 2404 and data["archive_bytes"] == 451573813
    assert not any("/test/" in n for n in names)
    assert all(members.MEMBER.match(n) and members.MEMBER.match(n)["split"] in ("train", "val") for n in names)
    assert cfg["range_members"] is True and cfg["include_from"] == "fetch_lists/arcade_members.json"
    assert not [n for n in names if members.excluded(n, cfg["exclude"])]
    for obj in ("syntax", "stenosis"):                            # the exclude globs cover every test member
        assert members.excluded(f"arcade/{obj}/test/images/1.png", cfg["exclude"])
        assert members.excluded(f"arcade/{obj}/test/annotations/test.json", cfg["exclude"])
    for e in E.values():                                          # both zip refs' needs_human notes are resolved
        assert needs_human_resolved(e["source"]["download"][0]["needs_human"], cfg)


# ---- adapter on a synthetic release ---------------------------------------------------------------------------------
def _png(path: Path, seed: int, base: np.ndarray | None = None, noise: float = 0.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if base is None:
        a = np.clip(rng.normal(128, 50, (64, 64)), 0, 255).astype(np.uint8)
    else:
        a = np.clip(base.astype(np.float32) + rng.normal(0, noise, base.shape), 0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a).save(path)
    return a


def _rect(x0, y0, x1, y1):
    return [x0, y0, x1, y0, x1, y1, x0, y1]


def _json(path: Path, images: list[tuple[int, str]], anns: list[tuple[int, str, list]]) -> None:
    out = {"images": [{"id": i, "file_name": f, "width": 64, "height": 64} for i, f in images],
           "annotations": [{"id": k + 1, "image_id": i, "category_id": CID[c], "segmentation": [p], "area": 1.0,
                            "bbox": [min(p[0::2]), min(p[1::2]), max(p[0::2]) - min(p[0::2]), max(p[1::2]) - min(p[1::2])],
                            "iscrowd": 0} for k, (i, c, p) in enumerate(anns)],
           "categories": [{"id": CID[n], "name": n, "supercategory": ""} for n in ORDER]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))


def make_raw(tmp: Path) -> Path:
    raw = tmp / "raw"
    a = raw / "arcade"
    s = a / "syntax"
    _png(s / "train/images/1.png", 1)
    b2 = _png(s / "train/images/2.png", 2)
    shutil.copyfile(s / "train/images/1.png", s / "train/images/3.png")        # byte-identical copy of frame 1
    _png(s / "train/images/4.png", 4)
    _json(s / "train/annotations/train.json", [(1, "1.png"), (2, "2.png"), (3, "3.png"), (4, "4.png")], [
        (1, "5", _rect(2, 2, 20, 10)), (1, "6", _rect(20, 2, 40, 10)), (1, "6", _rect(20, 2, 40, 10)),   # 6 annotated twice
        (2, "9a", _rect(5, 30, 25, 40)), (2, "14b", _rect(40, 40, 50, 50)), (2, "14b", _rect(52, 40, 60, 50)),
        (3, "5", _rect(2, 2, 20, 10)),                             # the copy lacks segment 6: counts differ
    ])                                                             # frame 4: no annotation
    _png(s / "val/images/1.png", 11)
    _png(s / "val/images/2.png", 12)
    _json(s / "val/annotations/val.json", [(1, "2.png"), (2, "1.png")],      # ids are not the frame numbers
          [(1, "16", _rect(1, 1, 9, 9)), (2, "1", _rect(10, 10, 30, 12))])
    t = a / "stenosis"
    _png(t / "train/images/1.png", 21, base=b2, noise=1.0)        # the same frame as syntax train 2, re-exported
    _png(t / "train/images/2.png", 22)
    _json(t / "train/annotations/train.json", [(1, "1.png"), (2, "2.png")],
          [(1, "stenosis", _rect(8, 8, 14, 20)), (2, "stenosis", _rect(3, 3, 9, 9)), (2, "stenosis", _rect(30, 30, 40, 36))])
    _png(t / "val/images/1.png", 31)
    _json(t / "val/annotations/val.json", [(1, "1.png")], [(1, "stenosis", _rect(4, 4, 12, 12))])
    return raw


def _entry(kind: str, use=("train",)) -> dict:
    e = copy.deepcopy(E[kind])
    e["split"]["use"] = list(use)
    return e


def _run(raw: Path, kind: str, use=("train",)):
    st = Counter()
    recs = list(iter_dataset(_entry(kind, use), raw, raw.parent / "work", st, source="raw"))
    return recs, st


def test_syntax_records(tmp_path):
    raw = make_raw(tmp_path)
    recs, st = _run(raw, "syntax")
    by = {r["frame"]: r for r in recs}
    assert sorted(by) == [1, 2] and {r["official_split"] for r in recs} == {"train"}
    r1, r2 = by[1], by[2]
    assert r1["box_labels"] == ["5", "6"] and r1["detection_ok"] is False      # copy 3 has other instance counts
    assert r1["boxes"][1] == [20.0, 2.0, 20.0, 8.0] and r1["mask_labels"] == ["5", "6"]
    assert r2["box_labels"] == ["9a", "14b", "14b"] and r2.get("detection_ok", True)   # IoU-0 pieces of one segment stay
    assert r2["segments"][0] == {"label": "9a", "segmentation": [_rect(5, 30, 25, 40)]} and r2["size"] == [64, 64]
    assert st["skip_instance:double_annotation"] == 1 and st["skip:duplicate_frame"] == 1
    assert st["duplicate_frame_annotations_differ"] == 1 and st["skip:no_annotations"] == 1
    assert st["skipped_split:val"] == 1 and st["records"] == 2


def test_val_is_tagged_and_matched_by_file_name(tmp_path):
    raw = make_raw(tmp_path)
    recs, _ = _run(raw, "syntax", use=("train", "val"))
    val = {r["frame"]: r for r in recs if r["official_split"] == "val"}
    assert val[2]["box_labels"] == ["16"] and val[1]["box_labels"] == ["1"]       # JSON id 1 = 2.png
    assert all(r["relpath"].startswith("arcade/syntax/val/") for r in val.values())


def test_groups_span_both_objectives(tmp_path):
    raw = make_raw(tmp_path)
    syn, _ = _run(raw, "syntax")
    sten, st = _run(raw, "stenosis")
    s2 = next(r for r in syn if r["frame"] == 2)
    t1 = next(r for r in sten if r["frame"] == 1)
    assert s2["group"] == t1["group"] == "arcade/stenosis/train/images/1.png" and s2["split"] == t1["split"]
    assert next(r for r in syn if r["frame"] == 1)["group"] == "arcade/syntax/train/images/1.png"
    assert [r["box_labels"] for r in sorted(sten, key=lambda r: r["frame"])] == [["stenosis"], ["stenosis", "stenosis"]]
    cache = json.loads((raw / "_derived" / "near_dup_groups.json").read_text())
    assert cache["max_dist"] == 0.33 and len(cache["images"]) == 6       # train frames of both objectives


def test_guards(tmp_path):
    raw = make_raw(tmp_path)
    (raw / "arcade/stenosis/test").mkdir()                       # a test folder on disk: refused before any JSON read
    with pytest.raises(AdapterError, match="test folder"):
        _run(raw, "syntax")
    shutil.rmtree(raw / "arcade/stenosis/test")
    p = raw / "arcade/syntax/train/annotations/train.json"
    d = json.loads(p.read_text())
    d["annotations"].append({**d["annotations"][0], "id": 99, "category_id": CID["stenosis"]})
    p.write_text(json.dumps(d))
    with pytest.raises(AdapterError, match="other objective"):
        _run(raw, "syntax")
    d["annotations"].pop()
    p.write_text(json.dumps(d))
    _png(raw / "arcade/syntax/train/images/5.png", 5)            # a frame without a JSON entry
    with pytest.raises(AdapterError, match="without a JSON entry"):
        _run(raw, "syntax")


def test_drop_double_annotations_keeps_the_first():
    st = Counter()
    inst = [("6", _rect(0, 0, 10, 10)), ("6", _rect(0, 0, 10, 8)), ("6", _rect(20, 20, 30, 30)), ("7", _rect(0, 0, 10, 10))]
    kept = m.drop_double_annotations(inst, 40, 40, 0.5, st)
    assert kept == [inst[0], inst[2], inst[3]] and st["skip_instance:double_annotation"] == 1
    assert m.polygon_box(_rect(3, 4, 13, 9)) == [3.0, 4.0, 10.0, 5.0]


# ---- registry ---------------------------------------------------------------------------------------------------------
def test_registry_entries():
    syn, sten = E["syntax"], E["stenosis"]
    assert {lab["native"] for lab in syn["labels"]} == set(ORDER[:25])
    assert [lab["native"] for lab in sten["labels"]] == ["stenosis"]
    assert syn["split"]["use"] == sten["split"]["use"] == ["train"]       # one clustering for both entries
    for k in ("root", "near_dup_max_dist", "double_iou"):
        assert syn["adapter_args"][k] == sten["adapter_args"][k], k
    assert (syn["adapter_args"]["mode"], sten["adapter_args"]["mode"]) == ("syntax", "stenosis")
    assert "holdout_namespace" not in sten["adapter_args"]
    for e in (syn, sten):
        assert e["source"]["download_group"] == "arcade" and e["metadata"]["submodality"] == "fluoroscopy"
        # the 2026-11-26 hold was lifted on 2026-11-27, once the official test frames were a registered reference set
        assert "training_hold" not in e and "lifted 2026-11-27" in e["notes"] and "arcade_test" in e["notes"]
        from data_engine.decontam.build_reference_hashes import TEST_SPLIT_SETS
        assert TEST_SPLIT_SETS["arcade_test"][:2] == ("images", "arcade_syntax")
        assert not str(e["adapter_args"]["status"]).startswith("PROPOSED")
