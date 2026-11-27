"""CholecT50 adapter (cholect50_verb / cholect50_target): the frame rule (every action vector shares one non-null verb /
target), per-class strides, black frames, the video guards decided from names before any file is read, JSON drift
checks, the holdout side (VID01 / VID02 forced, the rest hashed under holdout_namespace cholecseg8k), the registry
entries, and the real extraction when it is on disk."""
import copy
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, iter_dataset, raw_available
from data_engine.adapters.custom import cholect50 as m
from data_engine.download import raw_dir
from data_engine.registry.ledger import DATASETS

E = {k: yaml.safe_load((DATASETS / f"cholect50_{k}.yaml").read_text()) for k in ("verb", "target")}

# categories of labels/VIDxx.json (identical in the 12 extracted files), in id order
INSTRUMENTS = ["grasper", "bipolar", "hook", "scissors", "clipper", "irrigator"]
VERBS = ["grasp", "retract", "dissect", "coagulate", "clip", "cut", "aspirate", "irrigate", "pack", "null_verb"]
TARGETS = ["gallbladder", "cystic_plate", "cystic_duct", "cystic_artery", "cystic_pedicle", "blood_vessel", "fluid",
           "abdominal_wall_cavity", "liver", "adhesion", "omentum", "peritoneum", "gut", "specimen_bag", "null_target"]
PHASES = ["preparation", "carlot-triangle-dissection", "clipping-and-cutting", "gallbladder-dissection",
          "gallbladder-packaging", "cleaning-and-coagulation", "gallbladder-extraction"]
TRIPLETS = {12: (0, 0, 13), 17: (0, 1, 0), 19: (0, 1, 8), 29: (1, 3, 8), 60: (2, 2, 0), 78: (4, 4, 3), 94: (0, 9, 14),
            96: (2, 9, 14)}          # ids and (instrument, verb, target) as in label_mapping.txt


def categories() -> dict:
    return {"instrument": {str(i): n for i, n in enumerate(INSTRUMENTS)},
            "verb": {str(i): n for i, n in enumerate(VERBS)},
            "target": {str(i): n for i, n in enumerate(TARGETS)},
            "triplet": {str(t): f"{INSTRUMENTS[i]},{VERBS[v]},{TARGETS[g]}" for t, (i, v, g) in TRIPLETS.items()},
            "phase": {str(i): n for i, n in enumerate(PHASES)}}


def vec(t: int, phase: int = 1) -> list:
    i, v, g = TRIPLETS[t]
    return [t, i, 1.0, -1.0, -1.0, -1.0, -1.0, v, g, 1.0, -1.0, -1.0, -1.0, -1.0, phase]


EMPTY = [-1, -1, 1.0, -1.0, -1.0, -1.0, -1.0, -1, -1, 1.0, -1.0, -1.0, -1.0, -1.0, 6]

# frame -> vectors; 'black' frames are written all zero
VID04 = [[vec(17)],                      # 0  retract / gallbladder
         [vec(17), vec(60)],             # 1  several verbs; target gallbladder
         [vec(94)],                      # 2  null only
         [vec(17), vec(94)],             # 3  null beside an action
         [EMPTY],                        # 4  no action
         [vec(60)],                      # 5  dissect / gallbladder
         [vec(17), vec(19)],             # 6  retract; several targets
         [vec(78)],                      # 7  clip / cystic_artery, but a black frame
         [vec(29, 5)],                   # 8  coagulate / liver
         [vec(12, 4)],                   # 9  grasp / specimen_bag
         [vec(60)],                      # 10 dissect / gallbladder
         [vec(17)]]                      # 11 retract / gallbladder
VID01 = [[vec(78, 2)], [vec(12, 4)], [EMPTY]]
BLACK = {(4, 7)}


def write_video(root: Path, v: int, frames: list, black=frozenset(), doc_edit=None) -> None:
    name = f"VID{v:02d}"
    rng = np.random.default_rng(v)
    (root / "videos" / name).mkdir(parents=True, exist_ok=True)
    (root / "labels").mkdir(parents=True, exist_ok=True)
    for f in range(len(frames)):
        a = np.zeros((18, 32, 3), np.uint8) if (v, f) in black else rng.integers(1, 256, (18, 32, 3), dtype=np.uint8)
        Image.fromarray(a).save(root / "videos" / name / f"{f:06d}.png")
    doc = {"annotations": {str(f): vs for f, vs in enumerate(frames)}, "fps": 1, "licenses": {},
           "info": {"version": 2.0}, "categories": categories(), "num_frames": len(frames), "video": v}
    if doc_edit:
        doc_edit(doc)
    (root / "labels" / f"{name}.json").write_text(json.dumps(doc))


def make_raw(tmp: Path, videos=None) -> Path:
    raw = tmp / "raw"
    root = raw / "CholecT50"
    for v, frames in (videos or {4: VID04, 1: VID01}).items():
        write_video(root, v, frames, BLACK)
    (root / "README.md").write_text("release 2.0")
    return raw


def _entry(kind: str, **args) -> dict:
    e = copy.deepcopy(E[kind])
    stride = {"dissect": 2} if kind == "verb" else {"gallbladder": 2}
    e["adapter_args"].update({"train_videos": [4], "holdout_videos": [1], "class_stride_s": stride, **args})
    return e


def _run(raw: Path, entry: dict):
    st = Counter()
    recs = list(iter_dataset(entry, raw, raw.parent / "work", st, source="raw"))
    return {(r["video"], r["frame"]): r for r in recs}, st


def test_verb_records_rule_strides_black_and_sides(tmp_path):
    raw = make_raw(tmp_path)
    by, st = _run(raw, _entry("verb"))
    assert {k: r["labels"] for k, r in by.items()} == {
        (4, 0): ["retract"], (4, 6): ["retract"], (4, 8): ["coagulate"], (4, 9): ["grasp"], (4, 10): ["dissect"],
        (4, 11): ["retract"], (1, 0): ["clip"], (1, 1): ["grasp"]}           # (4, 5) dissect: stride 2; (4, 7): black
    assert (st["skip:several_verbs"], st["skip:null_verb_only"], st["skip:null_verb_with_other"]) == (1, 1, 1)
    assert (st["skip:no_triplet"], st["skip:stride"], st["skip:black_frame"]) == (2, 1, 1)
    assert st["frames"] == 15 and st["videos"] == 2 and not st.get("invalid_records")
    assert st["class:train:retract"] == 3 and st["class:holdout:clip"] == 1
    r = by[(4, 6)]
    assert r["relpath"] == "CholecT50/videos/VID04/000006.png" and r["image"] == str(raw / r["relpath"])
    assert r["group"] == "video04" and r["split"] == "train" and r["official_split"] == "train"
    assert r["triplets"] == ["grasper,retract,gallbladder", "grasper,retract,liver"] and r["phase"] == PHASES[1]
    assert r["size"] == [32, 18] and r["dataset_id"] == "cholect50_verb"
    assert {(r["group"], r["split"]) for k, r in by.items() if k[0] == 1} == {("video01", "holdout")}
    assert {r["official_split"] for r in by.values()} == {"train"}


def test_target_records_use_the_same_rule(tmp_path):
    raw = make_raw(tmp_path)
    by, st = _run(raw, _entry("target"))
    assert {k: r["labels"] for k, r in by.items()} == {
        (4, 0): ["gallbladder"], (4, 8): ["liver"], (4, 9): ["specimen_bag"], (4, 10): ["gallbladder"],
        (1, 0): ["cystic_artery"], (1, 1): ["specimen_bag"]}                 # gallbladder at odd frames: stride 2
    assert (st["skip:several_targets"], st["skip:null_target_only"], st["skip:null_target_with_other"]) == (1, 1, 1)
    assert (st["skip:stride"], st["skip:black_frame"]) == (3, 1)
    assert by[(4, 0)]["split"] == "train" and by[(1, 0)]["split"] == "holdout"


def test_frame_label_unit():
    cats = categories()
    lab = Context(E["verb"], Path("."), Path("."), E["verb"]["adapter_args"]).map_value
    assert m.frame_label([], cats, "verb", lab) == (None, "no_triplet")
    assert m.frame_label([[17, 0, 1, 0, 1], [19, 0, 1, 8, 1]], cats, "verb", lab) == ("retract", "")
    assert m.frame_label([[17, 0, 1, 0, 1], [60, 2, 2, 0, 1]], cats, "verb", lab) == (None, "several_verbs")
    assert m.frame_label([[94, 0, 9, 14, 1]], cats, "verb", lab) == (None, "null_verb_only")
    assert m.frame_label([[17, 0, 1, 0, 1], [96, 2, 9, 14, 1]], cats, "verb", lab) == (None, "null_verb_with_other")
    tlab = Context(E["target"], Path("."), Path("."), E["target"]["adapter_args"]).map_value
    assert m.frame_label([[17, 0, 1, 0, 1], [60, 2, 2, 0, 1]], cats, "target", tlab) == ("gallbladder", "")


def test_holdout_side_follows_the_namespace(tmp_path):
    raw = make_raw(tmp_path, {18: VID04[:1], 1: VID01[:1]})
    by, _ = _run(raw, _entry("verb", train_videos=[18]))
    assert by[(18, 0)]["split"] == "train" and by[(18, 0)]["group"] == "video18"
    assert by[(1, 0)]["split"] == "holdout"
    e = _entry("verb", train_videos=[18])
    del e["adapter_args"]["holdout_namespace"]      # core's hash keyed by the download group would hold video18 out
    by2, _ = _run(raw, e)
    assert by2[(18, 0)]["split"] == "holdout"


def test_video_plan_guards():
    a = E["verb"]["adapter_args"]
    assert m.video_plan(a) == {**{v: "train" for v in a["train_videos"]}, **{v: "holdout" for v in a["holdout_videos"]}}
    for bad, msg in (({"train_videos": [6]}, "official test or validation"),          # Rendezvous test
                     ({"train_videos": [8]}, "official test or validation"),          # Rendezvous validation
                     ({"train_videos": [22]}, "official test or validation"),         # Cholec80-CVS baseline test
                     ({"train_videos": [43]}, "not a usable training video"),         # above the Cholec80 1-40 policy
                     ({"train_videos": [3]}, "not a usable training video"),          # not a CholecT50 training video
                     ({"train_videos": [1]}, "validation videos of the cholec80"),    # holdout only
                     ({"train_videos": [4], "holdout_videos": [4]}, "listed twice"),
                     ({}, "no train_videos")):
        with pytest.raises(AdapterError, match=msg):
            m.video_plan(bad)
    assert m.USABLE == {1, 2, 4, 13, 15, 18, 23, 25, 27, 31, 36, 40}


@pytest.mark.parametrize("name, msg", [("VID06", "official test or validation material"),
                                       ("VID05", "official test or validation material"),
                                       ("VID13", "not a listed video")])
def test_unlisted_video_on_disk_raises_before_any_file_is_read(tmp_path, name, msg):
    raw = make_raw(tmp_path)
    root = raw / "CholecT50"
    (root / "videos" / name).mkdir()
    (root / "videos" / name / "000000.png").write_bytes(b"not an image")
    (root / "labels" / f"{name}.json").write_text("{ not json")      # parsing it would raise JSONDecodeError instead
    with pytest.raises(AdapterError, match=msg):
        _run(raw, _entry("verb"))


def _rename_target(doc):
    cats = doc["categories"]
    cats["target"]["2"] = "cystic-duct"
    cats["triplet"] = {k: v.replace("cystic_duct", "cystic-duct") for k, v in cats["triplet"].items()}


def _rename_triplet(doc):
    doc["categories"]["triplet"]["17"] = "hook,retract,gallbladder"


@pytest.mark.parametrize("damage, msg", [
    (lambda root: (root / "videos" / "VID04" / "000003.png").unlink(), "holds 11 frames"),
    (lambda root: (root / "videos" / "VID04" / "Thumbs.db").write_bytes(b"x"), "unexpected file"),
    (lambda root: (root / "labels" / ".DS_Store").write_bytes(b"x"), "unexpected entry"),
    (lambda root: (root / "labels" / "VID01.json").unlink(), "lacks videos"),
    (lambda root: write_video(root, 4, VID04, BLACK, lambda d: d.update(video=5)), "expected 4"),
    (lambda root: write_video(root, 4, VID04, BLACK, lambda d: d.update(num_frames=13)), "annotation keys"),
    (lambda root: write_video(root, 4, VID04, BLACK, _rename_target), "do not map onto the registry natives"),
    (lambda root: write_video(root, 4, VID04, BLACK, _rename_triplet), "differs from its ids"),
    (lambda root: write_video(root, 4, VID04[:4] + [[EMPTY, vec(17)]] + VID04[5:], BLACK), "malformed no-action"),
    (lambda root: write_video(root, 4, [[vec(17)[:14]]] + VID04[1:], BLACK), "not 15 values"),
    (lambda root: write_video(root, 4, [[vec(17, 1), vec(60, 2)]] + VID04[1:], BLACK), "several phases"),
])
def test_layout_drift_raises(tmp_path, damage, msg):
    raw = make_raw(tmp_path)
    damage(raw / "CholecT50")
    with pytest.raises(AdapterError, match=msg):
        _run(raw, _entry("target"))


@pytest.mark.parametrize("args, msg", [({"label_values": {"null-verb": None}}, "do not map onto the registry natives"),
                                       ({"label_values": {"null_verb": None, "nul_verb": None}}, "label_values keys"),
                                       ({"class_stride_s": {"dissection": 3}}, "class_stride_s"),
                                       ({"class_stride_s": {"dissect": 0}}, "class_stride_s"),
                                       ({"mode": "instrument"}, "unknown mode")])
def test_bad_adapter_args_raise(tmp_path, args, msg):
    raw = make_raw(tmp_path)
    with pytest.raises(AdapterError, match=msg):
        _run(raw, _entry("verb", **args))


def test_no_usable_split_reads_nothing(tmp_path):
    e = _entry("verb")
    e["split"]["use"] = ["val"]
    by, st = _run(tmp_path / "missing_raw", e)                     # the raw dir is never listed
    assert not by and st["skipped_split:train"] == 1


# ---- registry -------------------------------------------------------------------------------------------------------
def test_registry_entries():
    verb, target = E["verb"], E["target"]
    assert [lab["native"] for lab in verb["labels"]] == ["grasp", "retract", "dissect", "coagulate", "clip", "cut",
                                                         "aspirate", "irrigate", "pack"]
    assert {lab["native"] for lab in verb["labels"]} == set(VERBS) - {"null_verb"}
    assert {lab["native"] for lab in target["labels"]} == set(TARGETS) - {"null_target"}
    assert verb["adapter_args"]["label_values"] == {"null_verb": None}
    assert target["adapter_args"]["label_values"] == {"null_target": None}
    assert (verb["adapter_args"]["mode"], target["adapter_args"]["mode"]) == ("verb", "target")
    for k in ("root", "train_videos", "holdout_videos", "holdout_namespace"):
        assert verb["adapter_args"][k] == target["adapter_args"][k], k
    for e in (verb, target):
        a = e["adapter_args"]
        assert e["adapter"] == "custom" and e["source"]["download_group"] == "cholect50"
        assert e["split"]["use"] == ["train"] and e["split"]["group_key"] == "video_id"
        assert set(a["train_videos"]) | set(a["holdout_videos"]) == m.USABLE
        assert a["holdout_namespace"] == "cholecseg8k" and a["holdout_videos"] == [1, 2]
        assert set(a["class_stride_s"]) <= {lab["native"] for lab in e["labels"]}
        assert a["status"].startswith("WRITTEN 2026-11-27")
        assert e["metadata"]["submodality"] == "laparoscopy" and e["mmbu_source_risk"] == "nc_hidden_only"
        for v in a["train_videos"]:                                # the side cholecseg8k / cholec80_* frames take
            assert Context({"id": "cholecseg8k"}, Path("."), Path("."), a).assign(f"video{v:02d}") == "train"


def test_holdout_matches_the_cholec80_entries():
    c80 = yaml.safe_load((DATASETS / "cholec80_phase.yaml").read_text())["adapter_args"]
    a = E["verb"]["adapter_args"]
    assert set(a["holdout_videos"]) <= set(c80["val_videos"]) == m.CHOLEC80_VAL
    assert set(a["train_videos"]) <= set(c80["train_videos"])
    assert c80["holdout_namespace"] == a["holdout_namespace"]
    assert not m.USABLE & set(c80["test_videos"])


# ---- the real extraction --------------------------------------------------------------------------------------------
RAW = raw_dir(E["verb"])
REAL = RAW / "CholecT50"
FRAMES = {1: 1734, 2: 2840, 4: 1523, 13: 982, 15: 2059, 18: 1943, 23: 1636, 25: 2130, 27: 2085, 31: 3946, 36: 2388,
          40: 2223}


@pytest.mark.skipif(not raw_available(RAW) or not (REAL / "labels").is_dir(), reason="CholecT50 raw not on disk")
def test_real_extraction_layout_and_label_counts():
    plan = m.video_plan(E["verb"]["adapter_args"])
    m.check_disk(REAL, plan)                                       # exactly the 12 usable videos, by name
    labels = {k: Counter() for k in E}
    skips = {k: Counter() for k in E}
    by_video = {k: {} for k in E}
    for v in sorted(plan):
        doc = m.read_labels(REAL / "labels" / f"VID{v:02d}.json", v)
        assert doc["num_frames"] == FRAMES[v]
        assert len(m.frame_files(REAL / "videos" / f"VID{v:02d}", FRAMES[v])) == FRAMES[v]
        cats = doc["categories"]
        assert cats == {**categories(), "triplet": cats["triplet"]} and len(cats["triplet"]) == 100
        for k, e in E.items():
            a = e["adapter_args"]
            ctx = Context(e, RAW, RAW, a)
            m.check_vocabulary(cats, k, {lab["native"] for lab in e["labels"]}, ctx.map_value, a["label_values"])
            for f in range(doc["num_frames"]):
                label, why = m.frame_label(m.parse_frame(doc["annotations"][str(f)], cats, f"VID{v:02d}/{f}"), cats, k,
                                           ctx.map_value)
                if label is None:
                    skips[k][why] += 1
                else:
                    labels[k][label] += 1
                    by_video[k].setdefault(label, set()).add(v)
    assert dict(labels["verb"]) == {"dissect": 3738, "retract": 3056, "grasp": 1080, "coagulate": 209, "cut": 185,
                                    "aspirate": 140, "clip": 113, "pack": 18, "irrigate": 10}
    assert dict(skips["verb"]) == {"no_triplet": 2104, "several_verbs": 12347, "null_verb_only": 550,
                                   "null_verb_with_other": 1939}
    assert dict(labels["target"]) == {"gallbladder": 8986, "liver": 1077, "cystic_duct": 600, "specimen_bag": 598,
                                      "omentum": 323, "cystic_artery": 311, "cystic_plate": 191, "fluid": 140,
                                      "gut": 97, "adhesion": 60, "peritoneum": 29, "cystic_pedicle": 23,
                                      "blood_vessel": 12, "abdominal_wall_cavity": 6}
    assert skips["target"]["several_targets"] == 8443
    assert by_video["target"]["adhesion"] == by_video["target"]["cystic_pedicle"] == {2}    # holdout only
    assert m.probe(REAL / "videos" / "VID01" / "001463.png") == ([854, 480], True)          # blacked-out run 1463-1474
    assert m.probe(REAL / "videos" / "VID01" / "001462.png") == ([854, 480], False)
