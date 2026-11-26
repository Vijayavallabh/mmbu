"""GLENDA adapter (data_engine/adapters/custom/glenda.py): the registry entry agrees with the module, and a tiny synthetic
release (coco.json + colour masks + no-pathology sequences, with a rectangle annotation, a two-category frame, a 2 px
polygon piece, a byte-identical frame pair, a disagreeing mask, a featureless and a repeated no-pathology frame) gives
the expected records, groups and holdout sides, with and without the lapgyn4 holdout_follow link. While the raw download
is on disk, the category names and the two byte-identical pairs are also checked on the real files."""
import copy
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image, ImageDraw

from data_engine.adapters.core import AdapterError, Context, iter_dataset
from data_engine.adapters.custom import glenda as m
from data_engine.download import raw_dir

ENTRY = yaml.safe_load((Path(__file__).resolve().parents[1] /
                        "data_engine/registry/datasets/glenda_endometriosis.yaml").read_text())
NATIVES = sorted(lab["native"] for lab in ENTRY["labels"])
CATS = ["6.1.1.1_Endo-Peritoneum", "6.1.1.2_Endo-Ovar", "6.1.1.3_Endo-TIE", "6.1.1.4_Endo-Uterus"]
COLORS = {"background": (0, 0, 0), CATS[0]: (190, 62, 204), CATS[1]: (93, 89, 254), CATS[2]: (145, 210, 138),
          CATS[3]: (238, 236, 50)}
DATA_KEYS = ("video_case", "unresolved_video_brackets", "merge_cases", "identical_frame_cases", "expected_counts",
             "holdout_follow")
W, H = 64, 36
AOA = "LapGyn4_v1.2/Actions_on_Anatomy"


def _entry(**args) -> dict:
    """The registry entry with its operational args and the synthetic tree's lists (no lapgyn4 link unless given)."""
    e = copy.deepcopy(ENTRY)
    a = {k: v for k, v in e["adapter_args"].items() if k not in DATA_KEYS}
    a.update(video_case={20: 2}, unresolved_video_brackets={25: [2, 3], 45: [3, 5], 70: [6]}, merge_cases=[[2, 3, 5]],
             identical_frame_cases=[[3, 5]], nopath_stride=2)
    e["adapter_args"] = a | args
    return e


def _noise(path: Path, seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.random.default_rng(seed).integers(0, 255, (H, W, 3), dtype=np.uint8)).save(path, "JPEG")


def _flat(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (W, H), (128, 128, 128)).save(path, "JPEG")


PERI = [4, 4, 24, 4, 26, 20, 6, 24]                 # an irregular quadrilateral (fills 0.83 of its bbox)
RECT = [36, 4, 56, 4, 56, 20, 36, 20]               # a box drawn as a polygon
DIE = [34, 22, 60, 20, 58, 34, 40, 33]
TINY = [50, 6, 51, 5, 52, 6, 51, 7]                 # 2 px piece outside DIE's extent (widens the coco bbox)
UTER = [10, 8, 40, 6, 44, 30, 12, 28]

# file name -> [(category, polygons, mask colour category)]; the mask is drawn in the third element's colour
FRAMES = {
    "c_1_v_(video_10.mp4)_f_5.jpg": [(CATS[0], [PERI], CATS[0])],
    "c_1_v_(video_10.mp4)_f_7.jpg": [(CATS[1], [RECT], CATS[1])],
    "c_2_v_(video_20.mp4)_f_3.jpg": [(CATS[0], [PERI], CATS[0]), (CATS[2], [TINY, DIE], CATS[2])],
    "c_3_v_(video_30.mp4)_f_1.jpg": [(CATS[3], [UTER], CATS[3])],
    "c_5_v_(video_50.mp4)_f_4.jpg": [(CATS[3], [UTER], CATS[3])],           # same bytes as case 3's frame
    "c_6_v_(video_60.mp4)_f_2.jpg": [(CATS[0], [PERI], CATS[1])],           # mask in the wrong colour
}


def _tree(raw: Path) -> Path:
    root = raw / m.CLASSES_DIR
    images, anns = [], []
    for i, (name, regions) in enumerate(sorted(FRAMES.items())):
        _noise(root / "frames" / name, i)
        mask = Image.new("RGB", (W, H), COLORS["background"])
        d = ImageDraw.Draw(mask)
        for cat, polys, colour_of in regions:
            for p in polys:
                d.polygon([(p[k], p[k + 1]) for k in range(0, len(p), 2)], fill=COLORS[colour_of], outline=COLORS[colour_of])
            xs = [v for p in polys for v in p[0::2]]
            ys = [v for p in polys for v in p[1::2]]
            anns.append({"id": len(anns), "image_id": i, "category_id": CATS.index(cat) + 1, "segmentation": polys,
                         "bbox": [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)], "iscrowd": 0, "isbbox": False,
                         "area": (max(xs) - min(xs)) * (max(ys) - min(ys))})
        (root / "annots").mkdir(parents=True, exist_ok=True)
        mask.save(root / "annots" / (Path(name).stem + ".png"))
        images.append({"id": i, "width": W, "height": H, "file_name": name, "path": f"frames/{name}"})
    shutil.copyfile(root / "frames" / "c_3_v_(video_30.mp4)_f_1.jpg", root / "frames" / "c_5_v_(video_50.mp4)_f_4.jpg")
    coco = {"images": images, "annotations": anns,
            "categories": [{"id": k + 1, "name": c, "supercategory": c} for k, c in enumerate(CATS)]}
    (root / "coco.json").write_text(json.dumps(coco))
    (root / "labels.txt").write_text("\n".join(COLORS) + "\n")
    (root / "colors.txt").write_text("\n".join(" ".join(map(str, c)) for c in COLORS.values()) + "\n")
    npd = raw / m.NOPATH_DIR
    for f in range(0, 4):
        _noise(npd / "v_20_s_0-4" / f"f_{f}.jpg", 100 + f)
    for f in range(10, 15):
        _noise(npd / "v_25_s_10-15" / f"f_{f}.jpg", 200 + f)
    _flat(npd / "v_25_s_10-15" / "f_12.jpg")                                # featureless
    shutil.copyfile(npd / "v_20_s_0-4" / "f_0.jpg", npd / "v_25_s_10-15" / "f_14.jpg")   # byte-identical repeat
    for f in range(0, 2):
        _noise(npd / "v_45_s_0-2" / f"f_{f}.jpg", 300 + f)
    for f in range(0, 2):
        _flat(npd / "v_70_s_0-2" / f"f_{f}.jpg")                            # loses every sampled frame
    return root


def _lap(case: int, video: int, group: str, split: str, ns_dir: str = AOA) -> dict:
    return {"relpath": f"{ns_dir}/Suturing_Other/c_{case}_v_{video}_f_1.jpg", "group": group, "split": split}


LAP_ENTRY = {"adapter_args": {"case_namespace": {AOA: "aoa"}}}


def _follow(monkeypatch, recs: list[dict], expected: dict | None = None) -> dict:
    monkeypatch.setattr(m, "load_follow", lambda spec: [(LAP_ENTRY, recs)])
    spec = {"entries": ["lapgyn4_actions_on_anatomy"], "shared_namespace": "aoa"}
    return spec | ({"expected": expected} if expected else {})


def test_registry_entry_matches_module():
    a = ENTRY["adapter_args"]
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "glenda"
    assert Path(m.__file__).name == "glenda.py" and ENTRY["split"]["official"].startswith("none")
    assert ENTRY["split"]["use"] == ["train"] and a["split_default"] == "train" and "split_from" not in a
    assert sorted(a["label_values"]) == CATS and sorted(set(a["label_values"].values()) | {a["nopath_label"]}) == NATIVES
    assert len(set(a["label_values"].values())) == 4 and a["nopath_label"] not in a["label_values"].values()
    exp = a["expected_counts"]
    assert sorted(exp["categories"]) == CATS and sum(exp["categories"].values()) == exp["annotations"] == 628
    # the registry lists agree with each other: the brackets give merge_cases, and video_case / brackets cover 20 videos
    res = {int(v): ("case", [c]) for v, c in a["video_case"].items()} | \
          {int(v): ("bracket", list(cs)) for v, cs in a["unresolved_video_brackets"].items()}
    assert len(res) == 20 and m.bracket_merges(res) == sorted(sorted(s) for s in a["merge_cases"])
    f = a["holdout_follow"]
    for eid in f["entries"]:
        e = yaml.safe_load((m.REGISTRY / f"{eid}.yaml").read_text())
        assert e["source"]["download_group"] == "lapgyn4"
    aoa = yaml.safe_load((m.REGISTRY / "lapgyn4_actions_on_anatomy.yaml").read_text())
    assert f["shared_namespace"] in aoa["adapter_args"]["case_namespace"].values()
    x = f["expected"]
    assert x["groups"] == len(x["holdout"]) + x["train_pinned"] + x["hashed"]
    assert a["holdout_cover"] is False


def test_end_to_end_without_follow(tmp_path):
    _tree(tmp_path)
    st = Counter()
    recs = list(iter_dataset(_entry(), tmp_path, stats=st, source="raw"))
    assert st["invalid_records"] == 0
    by = {r["relpath"]: r for r in recs}
    ann = {Path(k).name: v for k, v in by.items() if k.startswith(m.CLASSES_DIR)}
    nop = sorted(k.split("frames/")[1] for k in by if k.startswith(m.NOPATH_DIR))
    assert sorted(ann) == ["c_1_v_(video_10.mp4)_f_5.jpg", "c_1_v_(video_10.mp4)_f_7.jpg",
                           "c_2_v_(video_20.mp4)_f_3.jpg", "c_3_v_(video_30.mp4)_f_1.jpg"]
    assert st["skip:identical_image"] == 2 and st["skip:mask_disagrees"] == 1 and st["mask_check_ok"] == 4
    assert st["mask_disagrees:annotation_off_colour:6.1.1.1_Endo-Peritoneum"] == 1
    assert nop == ["v_20_s_0-4/f_0.jpg", "v_20_s_0-4/f_2.jpg", "v_25_s_10-15/f_10.jpg", "v_45_s_0-2/f_0.jpg"]
    assert st["nopath_sampled"] == 7 and st["skip:nopath_low_content"] == 2
    assert st["nopath_sequence_emptied:v_70_s_0-2"] == 1
    # labels, boxes and segments
    peri = ann["c_1_v_(video_10.mp4)_f_5.jpg"]
    assert peri["labels"] == ["peritoneum"] and peri["box_labels"] == ["peritoneum"] and peri["count"] == 1
    assert peri["boxes"] == [[4.0, 4.0, 22.0, 20.0]] and peri["segments"][0]["label"] == "peritoneum"
    rect = ann["c_1_v_(video_10.mp4)_f_7.jpg"]
    assert rect["labels"] == ["ovary"] and rect["boxes"] == [[36.0, 4.0, 20.0, 16.0]] and rect["segments"] is None
    assert st["rectangle_annotations:ovary"] == 1
    two = ann["c_2_v_(video_20.mp4)_f_3.jpg"]
    assert two["labels"] == ["die", "peritoneum"] and sorted(two["box_labels"]) == ["die", "peritoneum"]
    assert [s["label"] for s in two["segments"]] == ["peritoneum", "die"]          # largest first (364 vs 276 px)
    die = next(s for s in two["segments"] if s["label"] == "die")
    assert die["segmentation"] == [[float(v) for v in DIE]] and st["subpolygons_dropped_small"] == 1
    assert two["boxes"][two["box_labels"].index("die")] == [34.0, 20.0, 26.0, 14.0]    # the kept polygon's extent
    areas = [m.shoelace(s["segmentation"][0]) for s in two["segments"]]
    assert areas == sorted(areas, reverse=True)                         # largest first
    assert ann["c_3_v_(video_30.mp4)_f_1.jpg"]["labels"] == ["uterus"]
    assert st["frames_multi_category"] == 1 and st["annotations:peritoneum"] == 2   # the skipped frames add nothing
    for r in by.values():
        if r["relpath"].startswith(m.NOPATH_DIR):
            assert r["labels"] == ["no pathology"] and not r["boxes"] and r["segments"] is None and r["size"] == [W, H]
    # groups: case 1 alone; 2 + 3 + 5 joined through videos 25 / 45 and the identical frame; video 70 -> case 6
    assert {k.rsplit("/", 2)[-2] + "/" + k.rsplit("/", 1)[-1]: r["group"] for k, r in by.items()} == {
        "frames/c_1_v_(video_10.mp4)_f_5.jpg": "case:1", "frames/c_1_v_(video_10.mp4)_f_7.jpg": "case:1",
        "frames/c_2_v_(video_20.mp4)_f_3.jpg": "case:2", "frames/c_3_v_(video_30.mp4)_f_1.jpg": "case:2",
        "v_20_s_0-4/f_0.jpg": "case:2", "v_20_s_0-4/f_2.jpg": "case:2", "v_25_s_10-15/f_10.jpg": "case:2",
        "v_45_s_0-2/f_0.jpg": "case:2"}
    assert all(r["case"] in (1, 2, 3) for r in recs if "case" in r) and by[f"{m.NOPATH_DIR}/v_45_s_0-2/f_0.jpg"]["video"] == 45
    ctx = Context(_entry(), tmp_path, tmp_path, _entry()["adapter_args"])
    assert all(r["split"] == ctx.assign(r["group"]) and r["official_split"] == "train" for r in recs)
    assert st["groups"] == 3 and st["groups_hashed"] == 3 and st["groups_pinned_holdout"] == 0


def test_recomputed_lists_must_match(tmp_path):
    _tree(tmp_path)
    for k, v in (("video_case", {20: 2, 25: 2}), ("unresolved_video_brackets", {25: [2, 3], 45: [3, 5]}),
                 ("merge_cases", [[2, 3]]), ("identical_frame_cases", [])):
        with pytest.raises(AdapterError, match=k):
            list(iter_dataset(_entry(**{k: v}), tmp_path, source="raw"))
    counts = {"frames": 6, "annotations": 7, "nopath_sequences": 4, "nopath_frames": 13,
              "categories": {CATS[0]: 3, CATS[1]: 1, CATS[2]: 1, CATS[3]: 2}}
    assert list(iter_dataset(_entry(expected_counts=counts), tmp_path, source="raw"))
    with pytest.raises(AdapterError, match="expected_counts"):
        list(iter_dataset(_entry(expected_counts=counts | {"nopath_frames": 14}), tmp_path, source="raw"))


def test_label_space_is_checked(tmp_path):
    root = _tree(tmp_path)
    with pytest.raises(AdapterError, match="label_values"):
        list(iter_dataset(_entry(label_values={CATS[0]: "peritoneum"}), tmp_path, source="raw"))
    coco = json.loads((root / "coco.json").read_text())
    coco["categories"][2]["name"] = "6.1.1.3_Endo-DIE"
    (root / "coco.json").write_text(json.dumps(coco))
    with pytest.raises(AdapterError, match="categories"):
        list(iter_dataset(_entry(), tmp_path, source="raw"))
    coco["categories"][2]["name"] = CATS[2]
    (root / "coco.json").write_text(json.dumps(coco))
    (root / "labels.txt").write_text("background\n" + "\n".join(CATS[:3]) + "\n")
    with pytest.raises(AdapterError, match="labels.txt"):
        list(iter_dataset(_entry(), tmp_path, source="raw"))


def test_layout_is_checked(tmp_path):
    root = _tree(tmp_path)
    (tmp_path / m.NOPATH_DIR / "v_45_s_0-2" / "f_1.jpg").unlink()
    with pytest.raises(AdapterError, match="exactly frames"):
        list(iter_dataset(_entry(), tmp_path, source="raw"))
    _noise(tmp_path / m.NOPATH_DIR / "v_45_s_0-2" / "f_1.jpg", 301)
    _noise(root / "frames" / "c_7_v_(video_70.mp4)_f_1.jpg", 9)                # not in coco.json
    with pytest.raises(AdapterError, match="1 unlisted"):
        list(iter_dataset(_entry(), tmp_path, source="raw"))


def test_resolve_videos():
    assert m.resolve_videos({1: {10, 14}, 2: {20}}, [12, 14, 17, 25, 5]) == {
        5: ("bracket", [1]), 12: ("case", [1]), 14: ("case", [1]), 17: ("bracket", [1, 2]), 25: ("bracket", [2])}
    with pytest.raises(AdapterError, match="not monotonic"):
        m.resolve_videos({1: {10, 50}, 2: {20}}, [30])
    assert m.bracket_merges({7: ("bracket", [1, 2]), 8: ("bracket", [2, 3]), 9: ("case", [5]), 4: ("bracket", [6])}) == [[1, 2, 3]]
    assert m.identical_frame_sets([("a", 1, "x"), ("b", 2, "x"), ("c", 3, "y"), ("d", 3, "z"), ("e", 4, "z")]) == [[1, 2], [3, 4]]


def test_holdout_follow_pins_groups(tmp_path, monkeypatch):
    _tree(tmp_path)
    # aoa:1 = GLENDA case 1 (lapgyn4 train); AoA case 4 (video 40) lies in held-out lapgyn4 group aoa:4 with SA case:9.
    # Video 45 lies between GLENDA cases 3 and 5, but in the combined numbering between AoA case 4 and case 5, so the
    # whole group case:2 follows aoa:4 into the holdout; case 6 has no lapgyn4 link and is hashed.
    recs = [_lap(1, 11, "aoa:1", "train"), _lap(4, 40, "aoa:4", "holdout"),
            _lap(9, 900, "aoa:4", "holdout", "LapGyn4_v1.2/Surgical_Actions")]
    spec = _follow(monkeypatch, recs, {"groups": 3, "holdout": [[2, 3, 5]], "train_pinned": 1, "hashed": 1})
    st = Counter()
    out = list(iter_dataset(_entry(holdout_follow=spec), tmp_path, stats=st, source="raw"))
    sides = {r["group"]: r["split"] for r in out}
    assert sides == {"case:1": "train", "case:2": "holdout"}
    assert st["groups_pinned_holdout"] == 1 and st["groups_pinned_train"] == 1 and st["groups_hashed"] == 1
    # without AoA case 4, video 45 lies between GLENDA cases 3 and 5 only, and case:2 is hashed
    # a Surgical_Actions case 2 (key 'case:2', another numbering) never links to GLENDA case 2, and its video ids stay out
    # of the combined numbering (900 would break the monotony of case 2)
    recs2 = [_lap(1, 11, "aoa:1", "train"), _lap(2, 900, "aoa:9", "holdout", "LapGyn4_v1.2/Surgical_Actions")]
    spec2 = _follow(monkeypatch, recs2, {"groups": 3, "holdout": [], "train_pinned": 1, "hashed": 2})
    out2 = list(iter_dataset(_entry(holdout_follow=spec2), tmp_path, source="raw"))
    ctx = Context(_entry(), tmp_path, tmp_path, _entry()["adapter_args"])
    assert {r["group"]: r["split"] for r in out2} == {"case:1": "train", "case:2": ctx.assign("case:2")}


def test_holdout_follow_conflicts_and_expectations_stop(tmp_path, monkeypatch):
    _tree(tmp_path)
    recs = [_lap(3, 30, "aoa:3", "train"), _lap(4, 40, "aoa:4", "holdout")]       # case:2 group touches both sides
    spec = _follow(monkeypatch, recs)
    with pytest.raises(AdapterError, match="touches lapgyn4 training and held-out groups"):
        list(iter_dataset(_entry(holdout_follow=spec), tmp_path, source="raw"))
    recs = [_lap(1, 11, "aoa:1", "train")]
    spec = _follow(monkeypatch, recs, {"groups": 3, "holdout": [], "train_pinned": 2, "hashed": 1})
    with pytest.raises(AdapterError, match="holdout_follow.expected"):
        list(iter_dataset(_entry(holdout_follow=spec), tmp_path, source="raw"))
    bad = [_lap(1, 11, "aoa:1", "train"), _lap(1, 12, "aoa:2", "train")]           # one key in two lapgyn4 groups
    with pytest.raises(AdapterError, match="lies in groups"):
        list(iter_dataset(_entry(holdout_follow=_follow(monkeypatch, bad)), tmp_path, source="raw"))
    split = [_lap(1, 11, "aoa:1", "train"), _lap(2, 21, "aoa:1", "holdout")]       # one lapgyn4 group on both sides
    with pytest.raises(AdapterError, match="both sides"):
        list(iter_dataset(_entry(holdout_follow=_follow(monkeypatch, split)), tmp_path, source="raw"))
    clash = [_lap(1, 35, "aoa:1", "train")]                                        # AoA video 35 breaks the monotony
    with pytest.raises(AdapterError, match="not monotonic"):
        list(iter_dataset(_entry(holdout_follow=_follow(monkeypatch, clash)), tmp_path, source="raw"))


def test_mask_disagreement_reasons(tmp_path):
    pal = {k: v for k, v in COLORS.items()}
    mask = Image.new("RGB", (W, H), (0, 0, 0))
    ImageDraw.Draw(mask).polygon([(PERI[k], PERI[k + 1]) for k in range(0, 8, 2)], fill=(189, 62, 203))   # soft colour
    mask.save(tmp_path / "a.png")
    assert m.mask_disagreement(tmp_path / "a.png", [(CATS[0], [PERI])], (W, H), pal, 32, 0.75, 16) is None
    assert m.mask_disagreement(tmp_path / "a.png", [(CATS[0], [PERI]), (CATS[3], [UTER])], (W, H), pal, 32, 0.75, 16) \
        == "annotation_off_colour:6.1.1.4_Endo-Uterus"
    assert m.mask_disagreement(tmp_path / "a.png", [(CATS[0], [PERI])], (W + 1, H), pal, 32, 0.75, 16) == "size"
    ImageDraw.Draw(mask).polygon([(RECT[k], RECT[k + 1]) for k in range(0, 8, 2)], fill=COLORS[CATS[1]])
    mask.save(tmp_path / "b.png")
    assert m.mask_disagreement(tmp_path / "b.png", [(CATS[0], [PERI])], (W, H), pal, 32, 0.75, 16) == "category_sets_differ"


REAL = raw_dir(ENTRY)


@pytest.mark.skipif(not (REAL / m.CLASSES_DIR / "coco.json").exists(), reason="GLENDA raw files not on disk")
def test_real_release_names_and_identical_pairs():
    coco = json.loads((REAL / m.CLASSES_DIR / "coco.json").read_text())
    assert sorted(c["name"] for c in coco["categories"]) == sorted(ENTRY["adapter_args"]["label_values"])
    frames = REAL / m.CLASSES_DIR / "frames"
    assert m.file_digest(frames / "c_28_v_(video_903.mp4)_f_1635.jpg") == m.file_digest(frames / "c_29_v_(video_940.mp4)_f_1635.jpg")
    npd = REAL / m.NOPATH_DIR
    for f in (30, 180, 330):
        assert m.file_digest(npd / "v_4761_s_0-354" / f"f_{f}.jpg") == m.file_digest(npd / "v_4770_s_30-361" / f"f_{f}.jpg")
    edges = {f: m.content_stats(npd / "v_5280_s_89-491" / f"f_{f}.jpg")[1] for f in (389, 419, 449)}
    thr = ENTRY["adapter_args"]["nopath_min_edge"]
    assert edges[389] < thr and edges[419] < thr <= edges[449]
