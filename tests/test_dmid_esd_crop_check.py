"""The DMID-ESD crop-source check (registry dmid_esd_object_class: training_hold, needs_human (4) and (7);
docs/compliance.md section 4, the DMID-ESD line of 2026-12-06, user approval), on a synthetic release only: the tracing of
every crop to its original (label-file boxes under several conventions, the exact search fallback, crops linked to
byte-identical originals, untraceable crops, and version 2's layer C: nearest-neighbour and rotated resized copies of
placed crops), the twin test (pixel agreement over the overlap, globally or in tiles, against a null of unrelated
placements), the sparse-original rule, the query file, the cutoff check on training images (twin-aware mosaics, twins
neither positives nor negatives, sparse originals outside the recall bar), the builder's crop-match mode (counts only,
training-side output, raw deleted), the whole-image check of the originals through the reference index with every
required set, the training_exclude list that build_shards applies (twin groups and sparse originals dropped), and the
ledger gate that refuses every step before the stamp."""
import base64
import copy
import io
import json
import re
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.decontam import crop_match as cm
from data_engine.decontam import dmid_esd_crop_check as C
from data_engine.decontam.hashing import hash_image
from data_engine.decontam.index import RefIndex
from data_engine.guard import ComplianceError
from data_engine.registry import ledger as L
from tests.test_crop_match import jpeg, texture

REPO = Path(__file__).resolve().parents[1]
ENTRY = yaml.safe_load(C.ENTRY_YAML.read_text())
H, W = 260, 320
NULL_TRIALS = 30                                                                  # the twins step's null, synthetic
# crop id -> (folder, original number, cut window (x0, y0, x1, y1), the label-file box written for it or None)
CROPS = {
    "ero_1": ("erythrocytes", 1, (10, 20, 60, 70), (10, 20, 60, 70)),          # 0-based, exclusive ends
    "spi_1": ("spirochaete", 1, (100, 120, 140, 180), (100, 120, 140, 180)),
    "ero_2": ("erythrocytes", 2, (30, 40, 80, 95), (31, 41, 80, 95)),            # 1-based, inclusive ends
    "spi_2": ("spirochaete", 2, (148, 38, 202, 92), (150, 40, 200, 90)),         # padded by 2 px
    "ero_3": ("erythrocytes", 3, (200, 100, 260, 150), None),                    # no box: the search finds it
    "spi_3": ("spirochaete", 4, (30, 60, 95, 110), None),                        # original without a label file
}
EXTRA_BOX = {3: (5, 5, 30, 30)}                                                  # a box no crop was cut from


def original(n: int) -> Image.Image:
    return texture(H, W, 10 + (4 if n == 5 else n))                             # 5 is a byte copy of 4


def twin_original(n: int) -> Image.Image:
    """As original, except that 3 shares content with 2: a 1.25x zoom of a region overlapping 2's field."""
    if n not in (2, 3):
        return original(n)
    big = texture(2 * H, 2 * W, 12)
    if n == 2:
        return big.crop((0, 0, W, H))
    x0, y0 = W // 3, H // 3
    return big.crop((x0, y0, x0 + round(W / 1.25), y0 + round(H / 1.25))).resize((W, H), Image.LANCZOS)


def voc(n: int, boxes: list[tuple[str, tuple]]) -> str:
    objs = "".join(f"<object><name>{name}</name><pose>Unspecified</pose><bndbox><xmin>{b[0]}</xmin><ymin>{b[1]}</ymin>"
                   f"<xmax>{b[2]}</xmax><ymax>{b[3]}</ymax></bndbox></object>" for name, b in boxes)
    return (f"<annotation><folder>original images</folder><filename>{n}.png</filename><size><width>{W}</width>"
            f"<height>{H}</height><depth>3</depth></size>{objs}</annotation>")


def nn_up(a: np.ndarray, side: int = 256) -> np.ndarray:
    return np.asarray(Image.fromarray(a).resize((side, side), Image.NEAREST))


def resized_copies(arrays: dict[int, np.ndarray]) -> dict[str, tuple[str, Image.Image]]:
    """Layer C's cases: spi_5 = spi_1's window upscaled to 256 px by nearest neighbour, turned upside down, contrast
    x 0.9 + 10; spi_6 = spi_2's window upscaled so, mirrored, rotated by 37 degrees about the centre (bilinear) and
    contrast x 0.8 + 15; ero_5 = a window of an image outside the release, upscaled so (not traceable to the release)."""
    def cut(n, box):
        x0, y0, x1, y1 = box
        return arrays[n][y0:y1, x0:x1]

    def contrast(a, g, b):
        return Image.fromarray(np.clip(np.asarray(a, np.float64) * g + b, 0, 255).round().astype(np.uint8))
    spi5 = contrast(np.flipud(nn_up(cut(1, CROPS["spi_1"][2]))), 0.9, 10)
    rot = Image.fromarray(np.ascontiguousarray(nn_up(cut(2, CROPS["spi_2"][2]))[:, ::-1])).rotate(37, Image.BILINEAR)
    spi6 = contrast(rot, 0.8, 15)
    ero5 = Image.fromarray(nn_up(np.asarray(texture(80, 90, 98))[10:40, 20:60]))
    return {"spi_5": ("spirochaete", spi5), "spi_6": ("spirochaete", spi6), "ero_5": ("erythrocytes", ero5)}


def make_release(tmp: Path, original_fn=original, resized: bool = False) -> tuple[Path, dict]:
    """raw/DMID-ESD with 5 originals (5 = a byte copy of 4), label files for 1-3, masks, readme and 8 crops: 6 cut from
    the originals, ero_4 from an image outside the release and spi_4 uniform; with resized, also resized_copies."""
    raw = tmp / "raw"
    root = raw / "DMID-ESD"
    for d in (C.ORIGINALS_DIR, C.LABELS_DIR, "masks", "sub-images/erythrocytes", "sub-images/spirochaete"):
        (root / d).mkdir(parents=True)
    arrays = {}
    for n in range(1, 6):
        im = original_fn(n) if n != 5 else original_fn(4)
        im.save(root / C.ORIGINALS_DIR / f"{n}.png")
        Image.new("L", (W, H), 0).save(root / "masks" / f"{n}.png")              # never read
        arrays[n] = np.asarray(im)
    for n in (1, 2, 3):
        boxes = [(f, b) for f, k, _, b in CROPS.values() if k == n and b is not None]
        boxes += [("erythrocytes", EXTRA_BOX[n])] if n in EXTRA_BOX else []
        (root / C.LABELS_DIR / f"{n}.xml").write_text(voc(n, boxes))
    for cid, (folder, n, (x0, y0, x1, y1), _) in CROPS.items():
        Image.fromarray(arrays[n][y0:y1, x0:x1]).save(root / "sub-images" / folder / f"{cid}.png")
    texture(80, 90, 99).crop((10, 10, 50, 50)).save(root / "sub-images" / "erythrocytes" / "ero_4.png")
    Image.new("RGB", (30, 30), (40, 40, 40)).save(root / "sub-images" / "spirochaete" / "spi_4.png")
    expected = {"erythrocytes": 4, "spirochaete": 4}
    if resized:
        for cid, (folder, img) in resized_copies(arrays).items():
            img.save(root / "sub-images" / folder / f"{cid}.png")
            expected[folder] += 1
    (root / "readme.docx").write_bytes(b"PK")
    entry = copy.deepcopy(ENTRY)
    entry["adapter_args"]["expected"] = expected
    return raw, entry


def _stamp(monkeypatch, tmp_path) -> None:
    led = copy.deepcopy(L.load_ledger())
    led[C.ENTRY_ID] = dict(led[C.ENTRY_ID], status="approved", approved_by="test", approved_date="2026-12-07")
    monkeypatch.setattr(L, "load_ledger", lambda *a, **k: led)
    monkeypatch.setattr(C, "EXPECTED_ORIGINALS", 5)
    monkeypatch.setenv("MMBU_LOG_DIR", str(tmp_path / "logs"))


@pytest.fixture
def stamped(monkeypatch, tmp_path):
    """The real ledger with the dmid_esd_object_class row stamped (in memory only); 5 originals expected."""
    _stamp(monkeypatch, tmp_path)
    raw, entry = make_release(tmp_path)
    return {"raw": raw, "entry": entry, "state": tmp_path / "state", "tmp": tmp_path}


@pytest.fixture
def stamped_twins(monkeypatch, tmp_path):
    """As stamped, with originals 2 and 3 sharing content (twin_original) and the resized copies of layer C."""
    _stamp(monkeypatch, tmp_path)
    raw, entry = make_release(tmp_path, twin_original, resized=True)
    return {"raw": raw, "entry": entry, "state": tmp_path / "state", "tmp": tmp_path}


# ---- (a) tracing ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("workers", [1, 2])
def test_trace_locates_every_crop_in_its_original(stamped, workers):
    s = stamped
    doc = C.trace(s["raw"], s["state"], workers=workers, entry=s["entry"])
    got = doc["crops"]
    assert got["ero_1"] == {"folder": "erythrocytes", "originals": ["orig_1"], "at": [["orig_1", 10, 20, 50, 50]],
                            "method": "xml_box"}
    assert got["spi_1"]["at"] == [["orig_1", 100, 120, 40, 60]] and got["spi_1"]["method"] == "xml_box"
    assert got["ero_2"]["at"] == [["orig_2", 30, 40, 50, 55]] and got["ero_2"]["method"] == "xml_box"   # 1-based box
    assert got["spi_2"]["at"] == [["orig_2", 148, 38, 54, 54]] and got["spi_2"]["method"] == "xml_box"  # padded box
    assert got["ero_3"] == {"folder": "erythrocytes", "originals": ["orig_3"], "at": [["orig_3", 200, 100, 60, 50]],
                            "method": "search"}
    assert got["spi_3"]["originals"] == ["orig_4", "orig_5"] and got["spi_3"]["method"] == "search"   # byte-identical
    assert doc["untraced"] == ["ero_4", "spi_4"] and doc["version"] == C.CHECK_VERSION
    c = doc["counts"]
    assert (c["crops"], c["originals"], c["label_files"], c["boxes"], c["unparsable"]) == (8, 5, 3, 5, 0)
    assert (c["traced_xml_box"], c["traced_search"], c["untraced"]) == (4, 2, 2)
    assert (c["traced_resized_nn"], c["traced_resized_rot"]) == (0, 0)             # ero_4 is no resized copy either
    assert c["untraced_not_found"] == 1 and c["untraced_degenerate"] == 1 and c["linked_to_several_originals"] == 1
    assert doc["layer_c"]["crops"] == 1 and doc["layer_c"]["untraced"] == 1
    assert doc["label_object_names"] == {"erythrocytes": 3, "spirochaete": 2}
    assert json.loads((s["state"] / C.TRACE).read_text()) == doc


def test_trace_survives_unparsable_label_files(stamped):
    s = stamped
    (s["raw"] / "DMID-ESD" / C.LABELS_DIR / "1.xml").write_text("<annotation><object>")       # broken XML
    doc = C.trace(s["raw"], s["state"], workers=1, entry=s["entry"])
    assert doc["counts"]["unparsable"] == 1 and doc["crops"]["ero_1"]["method"] == "search"     # found all the same
    assert doc["crops"]["ero_1"]["at"] == [["orig_1", 10, 20, 50, 50]] and doc["untraced"] == ["ero_4", "spi_4"]


@pytest.mark.parametrize("workers", [1, 2])
def test_layer_c_traces_resized_copies_to_their_source(stamped_twins, workers):
    s = stamped_twins
    doc = C.trace(s["raw"], s["state"], workers=workers, entry=s["entry"])
    nn, rot = doc["crops"]["spi_5"], doc["crops"]["spi_6"]
    assert nn["method"] == "resized_nn" and nn["sources"] == ["spi_1"] and nn["originals"] == ["orig_1"]
    assert nn["at"] == [["orig_1", 100, 120, 40, 60]]                            # the source's window
    sid, k, ncc, rmse = nn["fit"][0]
    assert k == 5 and ncc >= C.NN_NCC and rmse <= C.NN_RMSE                      # upside down = rot180 + mirror
    assert rot["method"] == "resized_rot" and rot["sources"] == ["spi_2"] and rot["originals"] == ["orig_2"]
    sid, rank, ncc, angle, flip = rot["fit"][0]
    assert ncc >= C.ROT_NCC and flip is True and min(abs(angle - 37), abs(angle - 323)) < 1.0
    assert "ero_5" in doc["untraced"] and "ero_4" in doc["untraced"]             # resized copies of no placed crop
    c = doc["counts"]
    assert (c["traced_resized_nn"], c["traced_resized_rot"], c["untraced"]) == (1, 1, 3)
    lc = doc["layer_c"]
    assert lc["crops"] == 4 and (lc["traced_nn"], lc["traced_rot"], lc["untraced"]) == (1, 1, 2)
    assert [256, 256] in lc["rotation_shapes"]


def test_nearest_neighbour_resize_is_pils():
    rng = np.random.default_rng(0)
    for h, w, hh, ww in ((10, 12, 256, 256), (7, 30, 256, 256), (300, 40, 256, 256), (33, 21, 100, 77)):
        a = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        assert np.array_equal(C.nn_resize(a, (hh, ww)), np.asarray(Image.fromarray(a).resize((ww, hh), Image.NEAREST)))
        assert C.distinct_runs(C.nn_resize(a, (hh, ww)))[0] == min(h, hh)        # repeats only when upscaled
    assert C.distinct_runs(np.zeros((5, 4, 3), np.uint8)) == (1, 1)
    variants = C.dihedral(np.arange(6).reshape(2, 3))
    assert len({v.tobytes() + bytes(v.shape) for _, v in variants}) == 8 and [k for k, _ in variants] == list(range(8))


def test_gain_fit_sees_brightness_and_contrast_only():
    x = np.asarray(texture(40, 50, 3))
    ncc, rmse = C.gain_fit(x, np.clip(x * 0.7 + 30, 0, 255).round())
    assert ncc > 0.999 and rmse < 0.5
    ncc, rmse = C.gain_fit(x, np.asarray(texture(40, 50, 4)))                    # other content: fails both tests
    assert ncc < C.NN_NCC and rmse > 5 * C.NN_RMSE
    assert C.gain_fit(np.ones(10), np.arange(10))[0] == 0.0                     # a constant side: no evidence


def test_rotation_test_finds_angle_and_flip_and_rejects_other_content():
    src = np.asarray(texture(256, 256, 5))
    crop = np.asarray(Image.fromarray(np.ascontiguousarray(src[:, ::-1])).rotate(23, Image.BILINEAR))
    ncc, angle, flip = C.rot_verify(C.grey01(crop), C.grey01(src))
    assert ncc > 0.98 and flip and min(abs(angle - 23), abs(angle - 337)) < 1.0
    assert C.rot_verify(C.grey01(crop), C.grey01(np.asarray(texture(256, 256, 6))))[0] < 0.5
    d0, d1 = C.rot_descriptor(C.grey01(src)), C.rot_descriptor(C.grey01(crop))
    d2 = C.rot_descriptor(C.grey01(np.asarray(texture(256, 256, 6))))
    assert float(d0 @ d1) > 0.95 and float(d0 @ d1) > float(d0 @ d2)             # rotation-invariant ranking


# ---- (a') twins -------------------------------------------------------------------------------------------------------------
def test_pixel_test_global_and_tiles():
    a = C.grey01(np.asarray(texture(H, W, 1)))
    zoom = np.asarray(Image.fromarray(a).crop((40, 30, 40 + 200, 30 + 160)).resize((250, 200), Image.BILINEAR))
    e = C.pixel_evidence(a, zoom, 1.25, -50.0, -37.5)                             # zoom = 1.25 * (a - (40, 30))
    assert e["ncc"] > 0.9 and e["overlap_px"] > C.TWIN_MIN_OVERLAP and abs(e["scale"] - 1.25) < 0.02
    other = C.grey01(np.asarray(texture(H, W, 2)))
    assert C.pixel_evidence(a, other, 1.0, 0.0, 0.0)["ncc"] < 0.2               # unrelated fields
    partial = other.copy()
    partial[:144, :144] = a[:144, :144]                                           # three quarters of the field changed
    e = C.pixel_evidence(a, partial, 1.0, 0.0, 0.0)
    ncc_cut, tile_cut = C.twin_thresholds([(0.2, 20_000, 1), (0.3, 5_000, 0), (0.1, 30_000, 2)])
    assert (ncc_cut, tile_cut) == (0.35, 4)                                       # small overlaps leave the global null
    assert e["ncc"] < ncc_cut and e["tiles"] >= 4 and C.is_twin(e, ncc_cut, tile_cut)
    assert C.twin_thresholds([]) == (C.TWIN_NCC_FLOOR, C.TWIN_TILE_FLOOR)


def test_twin_groups_are_transitive():
    names = [f"orig_{k}" for k in range(1, 8)]
    g = C.twin_groups(names, [("orig_3", "orig_2"), ("orig_5", "orig_3"), ("orig_6", "orig_7")])
    assert g["orig_2"] == g["orig_3"] == g["orig_5"] == "orig_2" and g["orig_6"] == g["orig_7"] == "orig_6"
    assert g["orig_1"] == "orig_1" and g["orig_4"] == "orig_4"


def test_twins_step_finds_content_sharing_and_identical_originals(stamped_twins):
    s = stamped_twins
    C.query(s["raw"], s["state"], workers=1, entry=s["entry"])
    doc = C.twins(s["raw"], s["state"], workers=2, entry=s["entry"], null_trials=NULL_TRIALS)
    assert doc["identical_pairs"] == [["orig_4", "orig_5"]]
    assert doc["verified_pairs"] == [["orig_2", "orig_3"], ["orig_4", "orig_5"]]   # the copies pass the pixel test too
    assert doc["groups"] == [["orig_2", "orig_3"], ["orig_4", "orig_5"]]
    pair = next(p for p in doc["pairs"] if (p["a"], p["b"]) == ("orig_2", "orig_3"))
    zoom = 1.25 if pair["transform_from"] == "orig_2" else 0.8                   # 3 = 1.25 x zoom of 2's field
    assert pair["twin"] and pair["ncc"] > 0.9 and abs(pair["scale"] - zoom) < 0.03
    assert doc["null"]["trials"] == NULL_TRIALS and doc["null"]["ncc_max"] < doc["ncc_cutoff"]
    assert doc["ncc_cutoff"] >= C.TWIN_NCC_FLOOR and doc["tile_cutoff"] >= C.TWIN_TILE_FLOOR
    assert all(not p["twin"] for p in doc["pairs"] if (p["a"], p["b"]) not in (("orig_2", "orig_3"),
                                                                               ("orig_4", "orig_5")))
    assert json.loads((s["state"] / C.TWINS).read_text()) == doc
    q = C.sha256_file(s["state"] / C.QUERY)
    digest = C.read_inputs(s["raw"], s["entry"]).digest()
    group_of, _ = C.load_twins(s["state"] / C.TWINS, digest, q, [f"orig_{k}" for k in range(1, 6)])
    assert group_of["orig_3"] == "orig_2" and group_of["orig_5"] == "orig_4" and group_of["orig_1"] == "orig_1"
    with pytest.raises(SystemExit, match="twins of other inputs"):
        C.load_twins(s["state"] / C.TWINS, "0" * 64, q, list(group_of))


# ---- sparse originals ---------------------------------------------------------------------------------------------------------
def test_sparse_rule_counts_keypoints_that_survive_the_smallest_gated_scale():
    def feats(sigmas):
        n = len(sigmas)
        return cm.Features(np.zeros((n, 2), np.float32), np.asarray(sigmas, np.float32), np.zeros(n, np.uint64), (9, 9))
    edge = C.ROBUST_SIGMA / C.PASS_MIN_SCALE                                      # 3.59 px at scale 0.25
    assert C.robust_keypoints(feats([edge * 0.99, edge * 1.01, 10.0, 1.6])) == 2
    few = feats([10.0] * (C.SPARSE_MIN_ROBUST - 1) + [1.0] * 500)                 # many keypoints, too few robust
    enough = feats([10.0] * C.SPARSE_MIN_ROBUST)
    assert C.sparse_originals({"orig_2": enough, "orig_1": few}) == ["orig_1"]
    assert C.sparse_rule()["min_robust_keypoints"] == 5 * cm.MIN_INLIERS


@pytest.mark.parametrize("problem", ["originals", "odd_original", "crop_count", "crop_name", "label_name"])
def test_inputs_refuse_layout_drift(stamped, problem):
    s = stamped
    root = s["raw"] / "DMID-ESD"
    if problem == "originals":
        (root / C.ORIGINALS_DIR / "5.png").unlink()
    elif problem == "odd_original":
        (root / C.ORIGINALS_DIR / "x.jpg").write_bytes(b"x")
    elif problem == "crop_count":
        (root / "sub-images" / "spirochaete" / "spi_9.png").write_bytes(b"x")
    elif problem == "crop_name":
        (root / "sub-images" / "spirochaete" / "spi_4.png").rename(root / "sub-images" / "spirochaete" / "ero_9.png")
    else:
        (root / C.LABELS_DIR / "notes.txt").write_text("x")
    with pytest.raises(SystemExit):
        C.read_inputs(s["raw"], s["entry"])


def test_box_windows_cover_the_conventions():
    win = C.box_windows((31, 41, 80, 95), W, H)
    assert (30, 40, 80, 95) in win and (31, 41, 80, 95) in win and (31, 41, 81, 96) in win and (27, 37, 84, 99) in win
    assert all(0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H for x0, y0, x1, y1 in win)
    edge = C.box_windows((0, 0, 10, 10), W, H)                                    # clipped at the border
    assert min(x0 for x0, *_ in edge) == 0 and (0, 0, 10, 10) in edge


# ---- (b) query, calibration ---------------------------------------------------------------------------------------------
def test_query_file_is_in_the_builders_format(stamped):
    s = stamped
    res = C.query(s["raw"], s["state"], workers=1, entry=s["entry"])
    z = np.load(s["state"] / C.QUERY, allow_pickle=False)
    assert [str(n) for n in z["names"]] == [f"orig_{k}" for k in range(1, 6)] and str(z["entry"]) == C.ENTRY_ID
    assert (np.diff(z["owner"]) >= 0).all() and len(z["owner"]) == len(z["hash"]) == res["keypoints"] > 0
    assert json.loads(str(z["constants"])) == C.constants() and z["sizes"].tolist() == [[W, H]] * 5
    assert str(z["inputs_sha256"]) == res["inputs_sha256"] == C.read_inputs(s["raw"], s["entry"]).digest()
    feats, meta = C.load_query(s["state"] / C.QUERY)
    assert (feats["orig_4"].hash == feats["orig_5"].hash).all()                 # byte copies: equal features
    from data_engine.decontam.build_reference_hashes import _CQ, _crop_init
    _crop_init(str(s["state"] / C.QUERY))                                        # the builder reads it as it is
    assert _CQ["names"] == list(feats) and len(_CQ["feats"]) == 5


def test_twin_aware_mosaics_never_hold_two_members_of_a_group():
    names = [f"orig_{k}" for k in range(1, 15)]
    group_of = {n: n for n in names}
    group_of.update({"orig_2": "orig_1", "orig_3": "orig_1", "orig_9": "orig_8"})
    specs, used = C.calibration_specs(names, scales=(1.0,), degrade=(), mosaic_size=4, group_of=group_of, seed=5)
    mosaics = [s["group"] for s in specs if not s["outline"]]
    assert sorted((n for m in mosaics for n in m), key=C.name_key) == names == used
    assert all(len({group_of[n] for n in m}) == len(m) for m in mosaics) and all(s["seed"] == 5 for s in specs)
    old, _ = C.calibration_specs(names, scales=(1.0,), degrade=(), mosaic_size=4)          # version 1: plain chunks
    assert [s["group"] for s in old if not s["outline"]][0] != [] and all(s["seed"] == C.SEED for s in old)


def test_summary_keeps_twins_apart_and_sparse_originals_off_the_bar():
    sizes = {f"orig_{k}": (100, 100) for k in range(1, 5)}
    hit, miss = (9, 1.0, 0.0, 0.0), (2, 1.0, 0.0, 0.0)
    res = [{"spec": {"scale": 0.25, "outline": False}, "truth": {"orig_1": (1.0, 0.0, 0.0), "orig_2": (1.0, 0.0, 0.0)},
            "scores": {"orig_1": hit, "orig_2": miss, "orig_3": (12, 1.0, 5.0, 5.0), "orig_4": (7, 1.0, 9.0, 9.0)},
            "twins": ["orig_3"], "identical": []}]
    sm = C.summarise(res, sizes, sparse={"orig_2"})
    st = sm["settings"]["scale 0.25"]
    assert (st["positives"], st["recall"], st["missed"]) == (1, 1.0, 0)                  # orig_2 is sparse
    assert (st["positives_all"], st["recall_all"], st["missed_all"]) == (2, 0.5, 1)
    assert (sm["negative_pairs"], sm["negatives_at_or_above_cutoff"]) == (1, 1)          # orig_4 only
    assert sm["without_twin_rule"]["negatives_at_or_above_cutoff"] == 2                  # orig_3 counted in version 1
    assert sm["twin_pairs"] == {"pairs": 1, "at_or_above_cutoff": 1}


def test_calibration_on_training_images_only(stamped_twins):
    s = stamped_twins
    C.query(s["raw"], s["state"], workers=1, entry=s["entry"])
    C.twins(s["raw"], s["state"], workers=1, entry=s["entry"], null_trials=NULL_TRIALS)
    log = s["tmp"] / "cal.json"
    doc = C.calibrate(s["raw"], s["state"], workers=2, log=log, entry=s["entry"], scales=(1.0, 0.5),
                      degrade=((0.5, "jpeg50"),), mosaic_size=2)
    assert doc["version"] == C.CHECK_VERSION and doc["originals_used"] == 5 and doc["seed"] == C.SEED_V2
    assert doc["twin_groups"] == 2 and doc["sparse"] == {"rule": C.sparse_rule(), "originals": [], "count": 0}
    assert sum(int(k) * v for k, v in doc["mosaic_sizes"].items()) == 5 and doc["references"] % 5 == 0
    sm = doc["summary"]
    assert set(sm["settings"]) == {"scale 1.0", "scale 1.0 outline", "scale 0.5", "scale 0.5 outline",
                                   "scale 0.5 jpeg50"}
    assert all(v["recall"] == 1.0 and v["positives"] == 5 for v in sm["settings"].values())
    assert sm["negatives_at_or_above_cutoff"] == 0 and sm["negative_pairs"] > 0
    assert sm["twin_pairs"]["at_or_above_cutoff"] > 0                                    # twins match each other ...
    assert sm["without_twin_rule"]["negatives_at_or_above_cutoff"] > 0                   # ... version 1 called them FPs
    assert doc["holds"] is True and doc["reasons"] == [] and json.loads(log.read_text()) == doc
    assert doc["twins_sha256"] == C.sha256_file(s["state"] / C.TWINS)
    with pytest.raises(SystemExit, match="reduced calibration"):                  # fewer scales than the pass bar gates
        C.require_calibration(log, s["state"] / C.QUERY, s["state"] / C.TWINS)


def test_verdict_and_calibration_requirements(stamped):
    good = {"cutoff": 6, "negative_pairs": 1000, "negatives_at_or_above_cutoff": 1,
            "settings": {"scale 1.0": {"scale": 1.0, "recall": 1.0}, "scale 0.25": {"scale": 0.25, "recall": 0.96},
                         "scale 0.1": {"scale": 0.1, "recall": 0.2}}}               # below PASS_MIN_SCALE: reported only
    assert C.verdict(good) == (True, [])
    holds, why = C.verdict({**good, "settings": {**good["settings"], "scale 0.25": {"scale": 0.25, "recall": 0.9}}})
    assert not holds and "scale 0.25" in why[0]
    holds, why = C.verdict({**good, "negatives_at_or_above_cutoff": 2})
    assert not holds and "negative pairs" in why[0]
    s = stamped
    C.query(s["raw"], s["state"], workers=1, entry=s["entry"])
    C.twins(s["raw"], s["state"], workers=1, entry=s["entry"], null_trials=NULL_TRIALS)
    q, tw = s["state"] / C.QUERY, s["state"] / C.TWINS
    log = passing_calibration(s["state"], s["tmp"] / "cal.json")
    base = json.loads(log.read_text())
    assert C.require_calibration(log, q, tw)["holds"] is True
    failing = copy.deepcopy(base["summary"])
    failing["negatives_at_or_above_cutoff"] = failing["negative_pairs"]
    for doc, msg in ((None, "no calibration"), ({**base, "holds": False}, "does not hold"),
                     ({**base, "summary": failing}, "does not hold"),                # 'holds' is recomputed
                     ({**base, "query_sha256": "0"}, "another version"), ({**base, "constants": {}}, "another version"),
                     ({**base, "version": 1}, "another version"), ({**base, "twins_sha256": "0"}, "another version"),
                     ({**base, "sparse": {**base["sparse"], "rule": {}}}, "another version"),
                     ({**base, "scales": [1.0, 0.5]}, "reduced"), ({**base, "degrade": []}, "reduced"),
                     ({**base, "seed": 1}, "reduced"),                               # no seed shopping
                     ({**base, "originals": 366, "originals_used": 40}, "reduced"),
                     ({**base, "pass_bar": {**base["pass_bar"], "recall": 0.5}}, "reduced")):
        if doc is None:
            log.unlink(missing_ok=True)
        else:
            log.write_text(json.dumps(doc))
        with pytest.raises(SystemExit, match=msg):
            C.require_calibration(log, q, tw)


# ---- (c) the builder's crop-match mode ------------------------------------------------------------------------------------
def _b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def passing_calibration(state: Path, log: Path) -> Path:
    """A full version-2 calibration log of the current query and twins files whose summary passes the bar (written for
    the steps after it; test_calibration_on_training_images_only runs the real calibration)."""
    feats, _ = C.load_query(state / C.QUERY)
    settings = {C.setting_name({"scale": g, "outline": False}): {"scale": g, "recall": 1.0} for g in C.CAL_SCALES}
    log.write_text(json.dumps({"entry": C.ENTRY_ID, "version": C.CHECK_VERSION,
                               "query_sha256": C.sha256_file(state / C.QUERY),
                               "twins_sha256": C.sha256_file(state / C.TWINS), "constants": C.constants(),
                               "seed": C.SEED_V2, "originals": 5, "originals_used": 5,
                               "sparse": {"rule": C.sparse_rule(), "originals": C.sparse_originals(feats)},
                               "scales": list(C.CAL_SCALES), "degrade": [list(d) for d in C.CAL_DEGRADE],
                               "pass_bar": {"min_scale": C.PASS_MIN_SCALE, "recall": C.PASS_RECALL,
                                            "negative_fraction": C.PASS_NEG_FRAC},
                               "summary": {"cutoff": cm.MIN_INLIERS, "settings": settings, "negative_pairs": 400,
                                           "negatives_at_or_above_cutoff": 0},
                               "holds": True, "reasons": [], "references": 0}))
    return log


def fake_benchmark(monkeypatch, shown_original: int = 2) -> None:
    """A fake reference repository (never a real download): one image showing an original downscaled on a larger
    canvas and one unrelated image."""
    canvas = Image.new("RGB", (420, 320), (0, 0, 0))
    canvas.paste(original(shown_original).resize((W // 2, H // 2), Image.LANCZOS), (130, 90))
    shown, unrelated = jpeg(canvas), jpeg(texture(300, 400, 77))

    def fake_snapshot(repo, repo_type, allow_patterns, local_dir, cache_dir):
        d = Path(local_dir)
        d.mkdir(parents=True)
        rows = [f"0\tq\t{_b64(shown)}", f"1\tq\t{_b64(unrelated)}"]
        (d / "bench.tsv").write_text("index\tquestion\timage\n" + "\n".join(rows) + "\n")
        return str(d)

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot)


def _query_and_twins(s: dict) -> None:
    C.query(s["raw"], s["state"], workers=1, entry=s["entry"])
    C.twins(s["raw"], s["state"], workers=1, entry=s["entry"], null_trials=NULL_TRIALS)


def test_crop_match_keeps_counts_and_training_side_ids_only(stamped, monkeypatch):
    s = stamped
    _query_and_twins(s)
    log = passing_calibration(s["state"], s["tmp"] / "cal.json")
    fake_benchmark(monkeypatch)
    scratch = s["tmp"] / "scratch"
    out = C.crop_match(s["state"], workers=1, calibration=log, scratch_root=scratch)
    assert set(out) == set(C.REQUIRED_SETS)
    assert all(v["images"] == 2 and v["unreadable"] == 0 and v["originals_matched"] == 1 for v in out.values())
    for st in C.REQUIRED_SETS:
        res = json.loads((s["state"] / C.RESULT.format(st)).read_text())
        assert set(res) == {"set", "repo", "date", "entry", "query_sha256", "cutoff", "constants", "files", "images",
                            "unreadable", "unreadable_reasons", "over_pillow_limit", "unprocessable", "best_score",
                            "images_matched", "matched"}                        # nothing benchmark-side
        assert res["matched"] == ["orig_2"] and res["entry"] == C.ENTRY_ID and res["cutoff"] == cm.MIN_INLIERS
        assert sorted(res["best_score"]) == [f"orig_{k}" for k in range(1, 6)]
        assert res["best_score"]["orig_2"] >= cm.MIN_INLIERS > max(v for k, v in res["best_score"].items() if k != "orig_2")
    assert not scratch.exists() or not any(scratch.iterdir())                    # raw benchmark files deleted
    assert "reference_access" in {p.stem for p in (s["tmp"] / "logs").iterdir()}


def test_crop_match_refuses_before_any_download(stamped, monkeypatch):
    s = stamped
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda *a, **k: pytest.fail("downloaded"))
    with pytest.raises(SystemExit, match="no query file"):
        C.crop_match(s["state"], workers=1, calibration=s["tmp"] / "cal.json")
    C.query(s["raw"], s["state"], workers=1, entry=s["entry"])
    with pytest.raises(SystemExit, match="no calibration"):
        C.crop_match(s["state"], workers=1, calibration=s["tmp"] / "cal.json")
    C.twins(s["raw"], s["state"], workers=1, entry=s["entry"], null_trials=NULL_TRIALS)
    log = passing_calibration(s["state"], s["tmp"] / "cal.json")
    log.write_text(json.dumps({**json.loads(log.read_text()), "holds": False, "reasons": ["negatives"]}))
    with pytest.raises(SystemExit, match="does not hold"):
        C.crop_match(s["state"], workers=1, calibration=log)
    log = passing_calibration(s["state"], s["tmp"] / "cal.json")
    (s["state"] / C.TWINS).write_text((s["state"] / C.TWINS).read_text() + " ")      # twins changed after calibrate
    with pytest.raises(SystemExit, match="twins file"):
        C.crop_match(s["state"], workers=1, calibration=log)
    with pytest.raises(SystemExit, match="not a set of this check"):
        C.crop_match(s["state"], workers=1, sets=("ubench",), calibration=log)


def test_section4_line_unlocks_this_check_only():
    from data_engine.decontam import build_reference_hashes as B
    B.require_section4_approval(C.APPROVAL, ("crop-tolerant", C.ENTRY_ID))       # the real docs/compliance.md
    with pytest.raises(ComplianceError):
        B.require_section4_approval(C.APPROVAL, ("crop-tolerant", "lizard"))
    compliance = " ".join((REPO / "docs" / "compliance.md").read_text().split())
    assert "The 366 originals are also hashed whole-image against every reference set, the dev set included" in \
        compliance.split(C.APPROVAL, 1)[1]


# ---- (e) the whole-image check through the reference index --------------------------------------------------------------
def reference_dir(tmp: Path, shown: dict[str, Image.Image]) -> Path:
    """npz files in build_reference_hashes' format: one per set, the given images hashed with every reference variant."""
    d = tmp / "reference_hashes"
    for k, (set_name, img) in enumerate(sorted(shown.items())):
        rows = [(set_name, f"refid{k:011d}", v, ph, dh, lh) for v, ph, dh, lh in hash_image(img, reference=True)]
        RefIndex.from_rows(rows).save(d / f"{set_name}.npz")
    return d


def test_whole_image_check_goes_through_the_reference_index(stamped, monkeypatch):
    s = stamped
    ref = reference_dir(s["tmp"], {"set_a": jpeg(original(3).resize((W // 2, H // 2), Image.LANCZOS)),
                                   "set_b": texture(H, W, 55)})
    loaded = []
    real = RefIndex.load.__func__
    monkeypatch.setattr(RefIndex, "load", classmethod(lambda cls, paths: (loaded.extend(paths), real(cls, paths))[1]))
    doc = C.whole_image(s["raw"], s["state"], ref_dir=ref, required={"set_a", "set_b"}, workers=1, entry=s["entry"])
    assert loaded == sorted(ref.glob("*.npz")) and all(Path(p).parent == ref for p in loaded)
    assert doc["hit"] == ["orig_3"] and doc["unreadable"] == [] and doc["originals_checked"] == 5
    assert doc["counts"] == {"image_hits": 1, "unreadable": 0} and doc["reference_sets"] == ["set_a", "set_b"]
    text = (s["state"] / C.WHOLE).read_text()
    assert "refid" not in text                                                   # no reference id is kept
    with pytest.raises(SystemExit, match="missing"):
        C.whole_image(s["raw"], s["tmp"] / "state2", ref_dir=ref, required={"set_a", "set_b", "set_c"}, workers=1,
                      entry=s["entry"])
    assert not (s["tmp"] / "state2").exists()


def test_every_required_set_including_the_dev_set_is_needed(tmp_path):
    from data_engine.build_shards import required_reference_sets
    from data_engine.decontam.build_reference_hashes import DEV_REVISION_SETS, DEV_SET
    need = required_reference_sets()
    assert DEV_SET in need and set(DEV_REVISION_SETS) <= need and set(C.REQUIRED_SETS) <= need
    with pytest.raises(SystemExit, match=DEV_SET):                               # an empty folder: refused, dev included
        C.reference_files(tmp_path)


# ---- (d) + (e): the training_exclude list ---------------------------------------------------------------------------------
def run_all(s: dict, monkeypatch, shown_original: int = 2) -> dict:
    C.trace(s["raw"], s["state"], workers=1, entry=s["entry"])
    _query_and_twins(s)
    log = passing_calibration(s["state"], s["tmp"] / "cal.json")
    fake_benchmark(monkeypatch, shown_original=shown_original)
    C.crop_match(s["state"], workers=1, calibration=log, scratch_root=s["tmp"] / "scratch")
    ref = reference_dir(s["tmp"], {"set_a": jpeg(original(3)), "set_b": texture(H, W, 55)})
    C.whole_image(s["raw"], s["state"], ref_dir=ref, required={"set_a", "set_b"}, workers=1, entry=s["entry"])
    return {"log": log, "drop": s["tmp"] / "fetch_lists" / "dmid_esd_crop_drop.json", "report": s["tmp"] / "report.json"}


def _apply(s: dict, p: dict, **kw) -> dict:
    return C.apply(s["raw"], s["state"], drop_list=p["drop"], report=p["report"], calibration=p["log"],
                   required={"set_a", "set_b"}, entry=s["entry"], **kw)


def test_apply_writes_the_training_exclude_list_build_shards_applies(stamped, monkeypatch):
    from data_engine import build_shards as BS
    s = stamped
    p = run_all(s, monkeypatch)
    with pytest.raises(SystemExit, match="untraced"):                           # 2 of 8 untraced > MAX_UNTRACED_FRAC
        _apply(s, p)
    assert not p["drop"].exists()
    doc = _apply(s, p, max_untraced_frac=0.5)
    assert doc["ids"] == ["ero_2", "ero_3", "ero_4", "spi_2", "spi_4"] and doc["originals"] == ["orig_2", "orig_3"]
    c = doc["counts"]
    assert c["originals_matched_crop_match"] == {"gmai_val": 1, "gmai_test": 1} and c["originals_matched_whole_image"] == 1
    assert (c["crops"], c["crops_dropped"], c["crops_kept"], c["crops_untraced"],
            c["crops_dropped_with_their_original"]) == (8, 5, 3, 2, 3)
    assert (c["originals_sparse"], c["originals_dropped_as_twins"], c["originals_dropped"]) == (0, 0, 2)
    assert c["crops_kept_by_folder"] == {"erythrocytes": 1, "spirochaete": 2} and doc["version"] == C.CHECK_VERSION
    assert json.loads(p["drop"].read_text()) == doc and doc["pattern"] == C.TRAINING_EXCLUDE_PATTERN
    rep = json.loads(p["report"].read_text())
    assert "ids" not in rep and rep["counts"] == c and rep["calibration"]["holds"] is True
    monkeypatch.setattr(BS, "FETCH_LISTS", p["drop"].parent)                     # build_shards' exclusion with this list
    block = yaml.safe_load(C.registry_block(doc))["training_exclude"]
    assert block["ids_file"] == C.DROP_LIST.name == p["drop"].name and block["pattern"] == C.TRAINING_EXCLUDE_PATTERN
    entry = {"id": C.ENTRY_ID, "training_exclude": block}
    recs = [{"dataset_id": C.ENTRY_ID, "group": f"DMID-ESD/sub-images/{f}/{cid}.png",
             "relpath": f"DMID-ESD/sub-images/{f}/{cid}.png", "image_source": ""}
            for cid, f in [(k, v[0]) for k, v in CROPS.items()] + [("ero_4", "erythrocytes"), ("spi_4", "spirochaete")]]
    kept = BS.apply_exclusions(entry, recs)
    assert sorted(Path(r["relpath"]).stem for r in kept) == ["ero_1", "spi_1", "spi_3"]
    reg = s["tmp"] / "registry" / C.ENTRY_YAML.name                               # --write-registry on a copy of the entry
    reg.parent.mkdir()
    reg.write_text(C.ENTRY_YAML.read_text())
    te = C.write_registry_block(doc, reg, p["drop"])
    after = yaml.safe_load(reg.read_text())
    assert after.pop("training_exclude") == te == block and after == ENTRY            # nothing else changed
    assert L.terms_hash(yaml.safe_load(reg.read_text())) == L.terms_hash(ENTRY) and after["training_hold"]
    comments = [ln for ln in C.ENTRY_YAML.read_text().splitlines() if ln.lstrip().startswith("#")]
    assert comments and all(ln in reg.read_text().splitlines() for ln in comments)  # comments kept (text insertion)
    with pytest.raises(SystemExit, match="already"):
        C.write_registry_block(doc, reg, p["drop"])
    with pytest.raises(SystemExit, match="not the drop list"):
        C.write_registry_block({**doc, "ids": []}, C.ENTRY_YAML, p["drop"])
    assert "training_exclude" not in yaml.safe_load(C.ENTRY_YAML.read_text())     # the real entry is untouched


def test_apply_drops_the_twins_of_a_matching_original(stamped, monkeypatch):
    s = stamped
    p = run_all(s, monkeypatch, shown_original=1)
    for st in C.REQUIRED_SETS:                                                     # a result naming orig_4 alone
        path = s["state"] / C.RESULT.format(st)
        res = json.loads(path.read_text())
        best = {n: 0 for n in res["best_score"]}
        best["orig_4"] = cm.MIN_INLIERS
        path.write_text(json.dumps({**res, "best_score": best, "images_matched": {"orig_4": 1}, "matched": ["orig_4"]}))
    doc = _apply(s, p, max_untraced_frac=0.5)
    assert doc["originals"] == ["orig_3", "orig_4", "orig_5"]                     # orig_5: the byte copy of orig_4
    c = doc["counts"]
    assert (c["originals_dropped_as_twins"], c["originals_dropped_matched_with_twins"]) == (1, 3)
    assert doc["ids"] == ["ero_3", "ero_4", "spi_3", "spi_4"]


def test_apply_drops_sparse_originals(stamped, monkeypatch):
    s = stamped
    monkeypatch.setattr(C, "sparse_originals", lambda feats: ["orig_1"])
    p = run_all(s, monkeypatch)
    doc = _apply(s, p, max_untraced_frac=0.5)
    assert doc["originals"] == ["orig_1", "orig_2", "orig_3"] and doc["counts"]["originals_sparse"] == 1
    assert {"ero_1", "spi_1"} <= set(doc["ids"])
    cal = json.loads(p["log"].read_text())
    p["log"].write_text(json.dumps({**cal, "sparse": {**cal["sparse"], "originals": []}}))
    with pytest.raises(SystemExit, match="sparse originals differ"):
        _apply(s, p, max_untraced_frac=0.5)


@pytest.mark.parametrize("problem", ["no_result", "unreadable", "other_query", "stale_trace", "whole_missing_set",
                                     "calibration_fails", "no_twins", "version1_trace"])
def test_apply_refuses_incomplete_or_stale_outputs(stamped, monkeypatch, problem):
    s = stamped
    p = run_all(s, monkeypatch)
    res = s["state"] / C.RESULT.format("gmai_test")
    if problem == "no_result":
        res.unlink()
    elif problem == "unreadable":
        res.write_text(json.dumps({**json.loads(res.read_text()), "unreadable": 1}))
    elif problem == "other_query":
        res.write_text(json.dumps({**json.loads(res.read_text()), "query_sha256": "0" * 64}))
    elif problem == "stale_trace":
        with open(s["raw"] / "DMID-ESD" / "sub-images" / "spirochaete" / "spi_4.png", "ab") as f:
            f.write(b"\0")                                                       # inputs changed after the trace
    elif problem == "whole_missing_set":
        w = s["state"] / C.WHOLE
        w.write_text(json.dumps({**json.loads(w.read_text()), "reference_sets": ["set_a"]}))
    elif problem == "no_twins":
        (s["state"] / C.TWINS).unlink()
    elif problem == "version1_trace":
        t = s["state"] / C.TRACE
        t.write_text(json.dumps({**json.loads(t.read_text()), "version": 1}))
    else:
        p["log"].write_text(json.dumps({**json.loads(p["log"].read_text()), "holds": False}))
    with pytest.raises(SystemExit):
        _apply(s, p, max_untraced_frac=0.5)
    assert not p["drop"].exists() and not p["report"].exists()


def test_training_exclude_pattern_finds_crop_ids_in_adapter_paths():
    pat = C.TRAINING_EXCLUDE_PATTERN
    assert re.findall(pat, "DMID-ESD/sub-images/erythrocytes/ero_12.png") == ["ero_12"]
    assert re.findall(pat, "DMID-ESD/sub-images/spirochaete/spi_5665.png") == ["spi_5665"]
    assert re.findall(pat, "xero_1 ero_1x spi_2_3 a/ero_7.png") == ["ero_7"]


# ---- the ledger gate and the plan -------------------------------------------------------------------------------------------
def test_every_step_is_refused_before_the_stamp(tmp_path, monkeypatch, capsys):
    led = copy.deepcopy(L.load_ledger())                                         # the state before the stamp, whatever
    led[C.ENTRY_ID] = dict(led[C.ENTRY_ID], status="pending", approved_by="", approved_date="")   # the real row says
    monkeypatch.setattr(L, "load_ledger", lambda *a, **k: led)
    monkeypatch.setattr(C, "read_inputs", lambda *a, **k: pytest.fail("inputs read before the gate"))
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda *a, **k: pytest.fail("downloaded"))
    raw, state = tmp_path / "raw", tmp_path / "state"
    steps = [lambda: C.trace(raw, state, workers=1), lambda: C.query(raw, state, workers=1),
             lambda: C.twins(raw, state, workers=1, null_trials=1),
             lambda: C.calibrate(raw, state, workers=1, log=tmp_path / "cal.json"),
             lambda: C.crop_match(state, workers=1, calibration=tmp_path / "cal.json"),
             lambda: C.whole_image(raw, state, ref_dir=tmp_path, required=set(), workers=1),
             lambda: C.apply(raw, state, drop_list=tmp_path / "d.json", report=tmp_path / "r.json",
                             calibration=tmp_path / "cal.json", required=set())]
    for step in steps:
        with pytest.raises(ComplianceError, match="refused before reading anything"):
            step()
    assert not list(tmp_path.iterdir())                                          # nothing written anywhere
    p = C.plan(raw, state, tmp_path / "cal.json", tmp_path / "d.json")
    assert p["blocked"] and p["next"].startswith("REFUSED") and not any(p["outputs"].values())
    assert C.main(["trace"]) == 2 and "refused: dmid_esd_object_class: refused before reading anything" in \
        capsys.readouterr().err
    assert C.main(["twins"]) == 2 and "ledger row is pending" in capsys.readouterr().err
    assert C.main(["apply"]) == 2 and "ledger row is pending" in capsys.readouterr().err


def test_plan_walks_the_steps(stamped, monkeypatch):
    s = stamped
    p = C.plan(s["raw"], s["state"], s["tmp"] / "cal.json", s["tmp"] / "d.json")
    assert not p["blocked"] and p["next"].endswith("trace") and p["png_on_disk"][C.ORIGINALS_DIR] == 5
    C.trace(s["raw"], s["state"], workers=1, entry=s["entry"])
    C.query(s["raw"], s["state"], workers=1, entry=s["entry"])
    assert C.plan(s["raw"], s["state"], s["tmp"] / "cal.json", s["tmp"] / "d.json")["next"].endswith("twins")
    C.twins(s["raw"], s["state"], workers=1, entry=s["entry"], null_trials=NULL_TRIALS)
    assert C.plan(s["raw"], s["state"], s["tmp"] / "cal.json", s["tmp"] / "d.json")["next"].endswith("calibrate")
    passing_calibration(s["state"], s["tmp"] / "cal.json")
    assert C.plan(s["raw"], s["state"], s["tmp"] / "cal.json", s["tmp"] / "d.json")["next"].endswith("crop-match")


def test_registry_holds_the_entry_until_the_drop_list_is_in_place():
    """The training_hold stays until the check has run: then DROP_LIST exists and the entry's training_exclude names it."""
    if C.DROP_LIST.exists():
        te = ENTRY["training_exclude"]
        assert te["ids_file"] == C.DROP_LIST.name and te["pattern"] == C.TRAINING_EXCLUDE_PATTERN
    else:
        assert ENTRY.get("training_hold") and "training_exclude" not in ENTRY
    assert ENTRY["adapter_args"]["prefixes"] == {"erythrocytes": "ero", "spirochaete": "spi"}
    assert ENTRY["source"]["download_group"] == C.RAW.name and ENTRY["adapter_args"]["root"] == "DMID-ESD"
    assert not C.STATE_DIR.is_relative_to(C.RAW)                                  # the adapter refuses extra top-level entries
    assert C.TRACE != "trace.json" and C.CALIBRATION_LOG.name != "dmid_esd_crop_calibration.json"   # v1 record kept
