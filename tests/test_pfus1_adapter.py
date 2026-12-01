"""PFUS1 (pfus1_pelvic_floor; download_group pfus1): the member-review rules on the release's real names, the hand-drawn
polygon detection (linear interpolation between keyframes in the uncropped frame plus a per-frame integer crop offset),
the adapter on a synthetic release (records only for hand-drawn structures, label maps with the larger structure drawn
first, one box per structure, duplicate folders verified byte for byte and dropped, patient groups, every guard that
raises) and, when the release is on disk, its reviewed layout and duplicate pairs."""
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
from data_engine.adapters.custom import pfus1 as m
from data_engine.download import _excluded, _extract_cfg, raw_dir
from data_engine.registry.ledger import DATASETS

ENTRY = yaml.safe_load((DATASETS / "pfus1_pelvic_floor.yaml").read_text())
NATIVES = [lab["native"] for lab in ENTRY["labels"]]


# ---- member review (fetch_config pfus1.extract) -----------------------------------------------------------------------------
def test_member_rules_keep_the_release_tree():
    cfg = _extract_cfg("pfus1")
    assert cfg["manual_reviewed"] is True
    for n in ("data/readme.txt", "data/P000/frame_000.png", "data/P109/frame_228.json"):
        assert not _excluded(n, cfg["exclude"]), n
    for n in ("data/P001/test/frame_000.png", "data/val/P002/frame_001.json", "__MACOSX/data/._P000", "data/.DS_Store"):
        assert _excluded(n, cfg["exclude"]), n


def test_registry_labels_are_the_release_strings():
    assert NATIVES == ["Pubis", "Urethra", "Vagina", "Anus", "Levator ani muscle", "Rectum", "Uterus", "Bladder"]
    anus = next(lab for lab in ENTRY["labels"] if lab["native"] == "Anus")
    assert "anorectum" not in anus["synonyms"] and "anal canal" in anus["renderings"]
    rectum = next(lab for lab in ENTRY["labels"] if lab["native"] == "Rectum")
    assert "rectal ampulla" in rectum["renderings"]


# ---- hand-drawn polygon detection -------------------------------------------------------------------------------------------
OFFSETS = [(0, 0), (1, 0), (0, 1), (2, 1), (1, 1), (3, 2), (0, 2)]          # per-frame integer crop offsets


def _track(keys: dict[int, list[tuple[float, float]]], n: int) -> np.ndarray:
    """Uncropped vertices per frame: linear between keyframes, still after the last one (CVAT tracks)."""
    ks = sorted(keys)
    out = []
    for f in range(n):
        if f >= ks[-1]:
            out.append(np.asarray(keys[ks[-1]], float))
            continue
        a = max(k for k in ks if k <= f)
        b = min(k for k in ks if k > f)
        t = (f - a) / (b - a)
        out.append((1 - t) * np.asarray(keys[a], float) + t * np.asarray(keys[b], float))
    return np.stack(out)


def _stored(track: np.ndarray) -> np.ndarray:
    return track - np.asarray(OFFSETS[: len(track)], float)[:, None, :]


SQ = [(0, 0), (6, 0), (6, 5), (0, 5)]


def _sq(dx, dy, grow=0.0):
    return [(x + dx + (grow if x else 0), y + dy + (grow if y else 0)) for x, y in SQ]


def test_hand_drawn_frames_are_the_keyframes():
    n = 7
    arr = {
        "A": _stored(_track({0: _sq(0, 0), 3: _sq(3, 0), 6: _sq(3, 4)}, n)),              # direction change at 3, moving to 6
        "B": _stored(_track({0: _sq(10, 0), 6: _sq(10, 0, grow=3)}, n)),                  # grows linearly from 0 to 6
        "C": _stored(_track({0: _sq(20, 0), 2: _sq(22, 1, grow=1)}, n)),                  # still after its keyframe 2
        "D": _stored(_track({0: _sq(30, 0)}, n)),                                         # never moves
        "E": _stored(_track({0: _sq(40, 0), 2: _sq(42, 0), 5: _sq(48, 0), 6: _sq(49, 1)}, n)),   # rigid integer moves
    }
    key = m.hand_drawn(arr)
    # E's keyframes 2 and 5 change its speed; its last step is a rigid integer move, which a crop-offset change alone would
    # give too, so the last frame is not counted as drawn (the conservative side: never an interpolated shape)
    assert key == {"A": [0, 3, 6], "B": [0, 6], "C": [0, 2], "D": [0], "E": [0, 2, 5]}


def test_a_frame_where_most_structures_are_drawn_still_finds_the_interpolated_ones():
    n = 5
    arr = {k: _stored(_track({0: _sq(10 * i, 0), 2: _sq(10 * i + 2, 1, grow=i + 1), 4: _sq(10 * i, 3)}, n)) for i, k in
           enumerate("ABCD")}
    arr["E"] = _stored(_track({0: _sq(50, 0), 4: _sq(50, 0, grow=2)}, n))
    key = m.hand_drawn(arr)
    assert all(key[k] == [0, 2, 4] for k in "ABCD") and key["E"] == [0, 4]


# ---- synthetic release ------------------------------------------------------------------------------------------------------
RECTS = {   # uncropped (x0, y0, x1, y1) per label at frame 0
    "Pubis": (2, 2, 8, 8), "Urethra": (10, 2, 14, 20), "Vagina": (16, 2, 24, 18), "Anus": (26, 2, 32, 12),
    "Levator ani muscle": (34, 2, 40, 10), "Rectum": (26, 14, 36, 24), "Uterus": (40, 30, 55, 48), "Bladder": (8, 24, 50, 45)}


def _poly(r, dx=0.0, dy=0.0, grow=0.0):
    x0, y0, x1, y1 = r
    return [(x0 + dx, y0 + dy), (x1 + dx + grow, y0 + dy), (x1 + dx + grow, y1 + dy + grow), (x0 + dx, y1 + dy + grow)]


KEYS = {    # label -> {keyframe: polygon}; 5 frames
    "Pubis": {0: _poly(RECTS["Pubis"]), 4: _poly(RECTS["Pubis"], dx=1)},               # moving to the last frame
    "Urethra": {0: _poly(RECTS["Urethra"]), 2: _poly(RECTS["Urethra"], dy=2)},         # still after frame 2
    "Vagina": {0: _poly(RECTS["Vagina"]), 4: _poly(RECTS["Vagina"], grow=2)},
    "Anus": {0: _poly(RECTS["Anus"])},
    "Levator ani muscle": {0: _poly(RECTS["Levator ani muscle"]), 1: _poly(RECTS["Levator ani muscle"], dx=1),
                           4: _poly(RECTS["Levator ani muscle"], dx=1, dy=2)},
    "Rectum": {0: _poly(RECTS["Rectum"]), 3: _poly(RECTS["Rectum"], dy=1, grow=1)},
    "Uterus": {0: _poly(RECTS["Uterus"])},
    "Bladder": {0: _poly(RECTS["Bladder"])},
}
EXPECTED_DRAWN = {0: sorted(NATIVES), 1: ["Levator ani muscle"], 2: ["Urethra"], 3: ["Rectum"],
                  4: ["Levator ani muscle", "Pubis", "Vagina"]}


def _folder(raw: Path, name: str, n: int = 5, seed: int = 0, keys=None, order=None, shift=0.0) -> Path:
    d = raw / "data" / name
    d.mkdir(parents=True, exist_ok=True)
    keys = keys or KEYS
    tracks = {lab: _track(k, n) for lab, k in keys.items()}
    rng = np.random.default_rng(seed)
    for f in range(n):
        ox, oy = OFFSETS[f]
        w, h = 62 - ox, 52 - oy                          # the crop changes the frame size
        Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8)).save(d / f"frame_{f:03d}.png")
        items = [{"pol": (tracks[lab][f] - np.array([ox, oy]) + shift).tolist(), "label": lab}
                 for lab in (order or list(keys))]
        (d / f"frame_{f:03d}.json").write_text(json.dumps(items))
    return d


def make_raw(tmp: Path) -> Path:
    raw = tmp / "raw"
    p0 = _folder(raw, "P000", seed=1)
    p1 = _folder(raw, "P001", seed=1, order=list(reversed(NATIVES)), shift=1.0)   # same video, second annotation
    for f in p0.glob("*.png"):
        shutil.copyfile(f, p1 / f.name)
    _folder(raw, "P002", n=3, seed=2, keys={lab: {0: _poly(r)} for lab, r in RECTS.items()})
    _folder(raw, "P003", n=2, seed=3, keys={lab: {0: _poly(r), 1: _poly(r, grow=1)} for lab, r in RECTS.items()})
    (raw / "data" / "readme.txt").write_text("PFUS1")
    return raw


def _entry(**args) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({"expected_folders": 4, "min_area": 4, "duplicate_folders": {"P001": "P000"},
                              "patient_groups": [["P000", "P001", "P002"]], **args})
    return e


def _run(raw: Path, **args):
    st = Counter()
    return list(iter_dataset(_entry(**args), raw, raw.parent / "work", st, source="raw")), st


def test_records_hold_only_the_hand_drawn_structures(tmp_path):
    raw = make_raw(tmp_path)
    recs, st = _run(raw)
    by = {r["relpath"]: r for r in recs}
    p0 = {int(r["relpath"][-7:-4]): r for r in recs if r["folder"] == "P000"}
    assert {f: sorted(r["mask_labels"]) for f, r in p0.items()} == EXPECTED_DRAWN
    assert sorted(r["relpath"] for r in recs if r["folder"] == "P002") == ["data/P002/frame_000.png"]   # still: frame 0 only
    assert sorted(r["relpath"] for r in recs if r["folder"] == "P003") == ["data/P003/frame_000.png", "data/P003/frame_001.png"]
    assert not any(r["folder"] == "P001" for r in recs)
    assert st["skip:duplicate_folder"] == 1 and st["skip:duplicate_folder_frames"] == 5 and st["folders"] == 3
    r = by["data/P000/frame_002.png"]
    assert r["labels"] == r["mask_labels"] == r["box_labels"] == ["Urethra"] and r["mask_values"] == {"2": "Urethra"}
    lm = np.asarray(Image.open(r["mask"]))
    assert set(np.unique(lm)) == {0, 2} and r["size"] == [62, 51] and lm.shape == (51, 62)
    # Urethra at frame 2: uncropped (10, 4)-(14, 22), crop offset (0, 1) -> stored (10, 3)-(14, 21), outline included
    assert r["boxes"] == [[10.0, 3.0, 5.0, 19.0]] and r["official_split"] == "train"
    assert r["image"].endswith("data/P000/frame_002.png") and r["frame_index"] == 2 and r["frames_in_folder"] == 5


def test_label_map_values_order_and_overlap(tmp_path):
    raw = make_raw(tmp_path)
    recs, st = _run(raw)
    r = next(r for r in recs if r["relpath"] == "data/P000/frame_000.png")
    assert r["mask_values"] == {str(i + 1): lab for i, lab in enumerate(NATIVES)}
    assert r["box_labels"] == NATIVES and len(r["boxes"]) == 8 and r["mask_labels"] == r["labels"] == sorted(NATIVES)
    lm = np.asarray(Image.open(r["mask"]))
    ut, bl = NATIVES.index("Uterus") + 1, NATIVES.index("Bladder") + 1
    assert (lm[30:49, 40:56] == ut).all()                 # the smaller uterus is drawn last: its full shape survives
    assert (lm[25:30, 8:51] == bl).all() and (lm[30:46, 8:40] == bl).all()     # row 24 holds the rectum's lower edge
    assert st["overlap_px"] > 0
    box = dict(zip(r["box_labels"], r["boxes"]))
    assert box["Uterus"] == [40.0, 30.0, 16.0, 19.0] and box["Bladder"] == [8.0, 24.0, 43.0, 22.0]


def test_groups_join_the_listed_folders(tmp_path):
    raw = make_raw(tmp_path)
    recs, _ = _run(raw)
    assert {r["folder"]: r["group"] for r in recs} == {"P000": "patient_P000", "P002": "patient_P000", "P003": "patient_P003"}
    for g in {r["group"] for r in recs}:
        assert len({r["split"] for r in recs if r["group"] == g}) == 1


def test_guards_raise(tmp_path):
    raw = make_raw(tmp_path)
    with pytest.raises(AdapterError, match="expected 5"):
        _run(raw, expected_folders=5)
    with pytest.raises(AdapterError, match="missing or dropped"):
        _run(raw, duplicate_folders={"P001": "P009"})
    with pytest.raises(AdapterError, match="two patient_groups"):
        _run(raw, patient_groups=[["P000", "P002"], ["P002", "P003"]])
    img = raw / "data" / "P001" / "frame_003.png"
    a = np.asarray(Image.open(img)).copy()
    a[0, 0, 0] ^= 1
    Image.fromarray(a).save(img)
    with pytest.raises(AdapterError, match="frames differ"):
        _run(raw)


def test_release_format_guards(tmp_path):
    raw = make_raw(tmp_path)
    j = raw / "data" / "P003" / "frame_001.json"
    items = json.loads(j.read_text())
    items[0]["label"] = "Urinary bladder"
    j.write_text(json.dumps(items))
    with pytest.raises(AdapterError, match="labels"):
        _run(raw)
    items[0]["label"] = "Pubis"
    items[0]["pol"] = items[0]["pol"] + [[1.0, 1.0]]
    j.write_text(json.dumps(items))
    with pytest.raises(AdapterError, match="vertex count"):
        _run(raw)
    shutil.rmtree(raw / "data" / "P003")
    (raw / "data" / "Pxyz").mkdir()
    with pytest.raises(AdapterError, match="unexpected folders"):
        _run(raw)


# ---- real data -----------------------------------------------------------------------------------------------------------------
REAL = raw_dir(ENTRY) / "data"


@pytest.mark.skipif(not REAL.is_dir(), reason="PFUS1 release not on disk")
def test_release_layout_and_duplicate_pairs():
    folders = sorted(p.name for p in REAL.iterdir() if p.is_dir())
    assert len(folders) == ENTRY["adapter_args"]["expected_folders"] == 110
    for copy_, kept in ENTRY["adapter_args"]["duplicate_folders"].items():
        a, b = sorted((REAL / copy_).glob("*.png")), sorted((REAL / kept).glob("*.png"))
        assert [p.name for p in a] == [p.name for p in b] and a[0].read_bytes() == b[0].read_bytes()
        assert a[-1].read_bytes() == b[-1].read_bytes()
    pngs, arr = m.read_folder(REAL / "P013", NATIVES)
    key = m.hand_drawn(arr)
    assert len(pngs) == 216 and all(v[0] == 0 for v in key.values())
