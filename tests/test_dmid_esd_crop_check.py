"""The DMID-ESD crop-source check (registry dmid_esd_object_class: training_exclude, needs_human (4) and (7); its
training_hold lifted by the user on 2026-12-14; docs/compliance.md section 4, the DMID-ESD line of 2026-12-06, user
approval), on a synthetic release only: the tracing of
every crop to its original (label-file boxes under several conventions, the exact search fallback, crops linked to
byte-identical originals, untraceable crops, and version 2's layer C: nearest-neighbour and rotated resized copies of
placed crops), the twin test (pixel agreement over the overlap, globally or in tiles, against a null of unrelated
placements), the sparse-original rule, the query file, the cutoff check on training images (twin-aware mosaics, twins
neither positives nor negatives, sparse originals outside the recall bar), the builder's crop-match mode (counts only,
training-side output, raw deleted), the whole-image check of the originals through the reference index with every
required set, the training_exclude list that build_shards applies (twin groups and sparse originals dropped), and the
ledger gate that refuses every step before the stamp. The fix round of 2026-12-11 adds: layer C's id-group cross-check
(an assertion), apply's check of the trace constants, the exhaustive twin scan (an apply-only supplement of the twin
groups: translated, mirrored and turned twins) and the user's approval record that crop-match, whole-image and apply
need. Round 3 (version 3) adds: the dihedral query (8 variants per original) and crop-match through it, the version-3
calibration with a dihedral copy of every gated setting, the matcher-fit twin proposals (calibration fits decided by the
twins step's pixel test, with decoys), the multi-scale dihedral twin scan (coarse to fine; 2-D tiles; its bar from its
own tail), the rotation probe, and the approval record pinning every module that decides a run, checked by the builder's
crop-match mode for any DMID-ESD query too."""
import base64
import copy
import hashlib
import io
import json
import re
import shutil
import subprocess
from collections import Counter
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
    """Layer C's cases, one id-group (spi_5, spi_6) as in the release: spi_5 = spi_1's window upscaled to 256 px by
    nearest neighbour, turned upside down, contrast x 0.9 + 10; spi_6 = spi_1's window upscaled so, mirrored, rotated by
    37 degrees about the centre (bilinear) and contrast x 0.8 + 15; ero_5 = a window of an image outside the release,
    upscaled so (not traceable to the release)."""
    def cut(n, box):
        x0, y0, x1, y1 = box
        return arrays[n][y0:y1, x0:x1]

    def contrast(a, g, b):
        return Image.fromarray(np.clip(np.asarray(a, np.float64) * g + b, 0, 255).round().astype(np.uint8))
    spi5 = contrast(np.flipud(nn_up(cut(1, CROPS["spi_1"][2]))), 0.9, 10)
    rot = Image.fromarray(np.ascontiguousarray(nn_up(cut(1, CROPS["spi_1"][2]))[:, ::-1])).rotate(37, Image.BILINEAR)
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


FAKE_COMMIT = "ab" * 20
SMALL_SCALES, SMALL_DEGRADE = (1.0, 0.5), ((0.5, "jpeg50"),)


def approve(monkeypatch, tmp: Path, **change) -> Path:
    """A decision record approving the running code at FAKE_COMMIT (git replaced by the running files' bytes: every
    APPROVAL_MODULES file pinned), with `change` applied to it; C.APPROVAL_RECORD points at it."""
    files = {p: (C.REPO / p).read_bytes() for p in C.APPROVAL_MODULES}
    doc = {"decision": "approve", "entry": C.ENTRY_ID, "check": C.MODULE_PATH, "check_version": C.CHECK_VERSION,
           "commit": FAKE_COMMIT, "modules": {p: hashlib.sha256(b).hexdigest() for p, b in files.items()},
           "approved_by": "a person", "approved_date": "2026-12-11", "rulings": {k: True for k in C.APPROVAL_RULINGS},
           "note": ""}
    doc.update(change)
    rec = tmp / "decision" / "dmid_esd_crop_check_v3.json"
    rec.parent.mkdir(exist_ok=True)
    rec.write_text(json.dumps(doc))
    monkeypatch.setattr(C, "APPROVAL_RECORD", rec)
    monkeypatch.setattr(C, "_file_at_commit",
                        lambda commit, path=C.MODULE_PATH: files.get(path) if commit == FAKE_COMMIT else None)
    return rec


def _stamp(monkeypatch, tmp_path) -> None:
    led = copy.deepcopy(L.load_ledger())
    led[C.ENTRY_ID] = dict(led[C.ENTRY_ID], status="approved", approved_by="test", approved_date="2026-12-07")
    monkeypatch.setattr(L, "load_ledger", lambda *a, **k: led)
    monkeypatch.setattr(C, "EXPECTED_ORIGINALS", 5)
    monkeypatch.setattr(C, "CAL_SCALES", SMALL_SCALES)                            # a small calibration everywhere
    monkeypatch.setattr(C, "CAL_DEGRADE", SMALL_DEGRADE)
    monkeypatch.setattr(C, "EXPECTED_SET_IMAGES", {st: 2 for st in C.REQUIRED_SETS})   # fake_benchmark's 2 images
    monkeypatch.setenv("MMBU_LOG_DIR", str(tmp_path / "logs"))
    approve(monkeypatch, tmp_path)


@pytest.fixture
def stamped(monkeypatch, tmp_path):
    """The real ledger with the dmid_esd_object_class row stamped (in memory only); 5 originals expected; version 2
    approved (a test decision record)."""
    _stamp(monkeypatch, tmp_path)
    raw, entry = make_release(tmp_path)
    return {"raw": raw, "entry": entry, "state": tmp_path / "state", "tmp": tmp_path}


@pytest.fixture
def stamped_twins(monkeypatch, tmp_path):
    """As stamped, with originals 2 and 3 sharing content (twin_original) and the resized copies of layer C (one
    id-group of two from spi_5)."""
    _stamp(monkeypatch, tmp_path)
    monkeypatch.setattr(C, "RESIZED_FIRST", 5)
    monkeypatch.setattr(C, "RESIZED_GROUP", 2)
    monkeypatch.setattr(C, "RESIZED_GROUPS", 1)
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
    assert doc["untraced"] == ["ero_4", "spi_4"] and doc["version"] == C.TRACE_VERSION == 2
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
    assert rot["method"] == "resized_rot" and rot["sources"] == ["spi_1"] and rot["originals"] == ["orig_1"]
    sid, rank, ncc, angle, flip = rot["fit"][0]
    assert ncc >= C.ROT_NCC and flip is True and min(abs(angle - 37), abs(angle - 323)) < 1.0
    assert "ero_5" in doc["untraced"] and "ero_4" in doc["untraced"]             # resized copies of no placed crop
    c = doc["counts"]
    assert (c["traced_resized_nn"], c["traced_resized_rot"], c["untraced"]) == (1, 1, 3)
    lc = doc["layer_c"]
    assert lc["crops"] == 4 and (lc["traced_nn"], lc["traced_rot"], lc["untraced"]) == (1, 1, 2)
    assert [256, 256] in lc["rotation_shapes"]
    assert doc["resized_group_check"] == {"id_groups": 1, "id_groups_with_layer_c": 1, "layer_c_crops": 2,
                                          "rotation_members": 1, "violations": 0, "first_violations": []}


def test_layer_c_id_group_cross_check_is_an_assertion(stamped_twins, monkeypatch):
    def crop(method, *sources):
        return {"method": method, "sources": list(sources), "originals": ["orig_1"]}
    ok = {"spi_5": crop("resized_nn", "spi_1"), "spi_6": crop("resized_rot", "spi_1"), "spi_1": crop("xml_box")}
    assert C.resized_group_check(ok)["violations"] == 0
    for crops, why in (({**ok, "spi_6": crop("resized_rot", "spi_2")}, "share no source"),     # a mis-linked rotation
                       ({"spi_6": crop("resized_rot", "spi_1")}, "no nearest-neighbour member"),
                       ({**ok, "spi_9": crop("resized_nn", "spi_1")}, "not one of the release's resized crops"),
                       ({**ok, "ero_5": crop("resized_nn", "spi_1")}, "not one of the release's resized crops")):
        got = C.resized_group_check(crops)
        assert got["violations"] == 1 and why in got["first_violations"][0]
    s = stamped_twins                                                             # trace stops on a violation ...
    monkeypatch.setattr(C, "RESIZED_FIRST", 6)
    with pytest.raises(SystemExit, match="id-group cross-check failed"):
        C.trace(s["raw"], s["state"], workers=1, entry=s["entry"])
    assert json.loads((s["state"] / C.TRACE).read_text())["resized_group_check"]["violations"] >= 1   # ... kept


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


# ---- (a'') the exhaustive twin scan ---------------------------------------------------------------------------------------
def scan_original(n: int) -> Image.Image:
    """As original, except that 3 is a mirrored view of a field overlapping 2's at scale 1 (220 x 260 px shared: 20
    tiles), a twin the matcher (no orientation, no mirroring) cannot propose."""
    if n not in (2, 3):
        return original(n)
    big = np.asarray(texture(2 * H, 2 * W, 12))
    if n == 2:
        return Image.fromarray(np.ascontiguousarray(big[:H, :W]))
    return Image.fromarray(np.ascontiguousarray(big[40:40 + H, 60:60 + W][:, ::-1]))


@pytest.fixture
def stamped_scan(monkeypatch, tmp_path):
    """As stamped, with scan_original's originals."""
    _stamp(monkeypatch, tmp_path)
    raw, entry = make_release(tmp_path, scan_original)
    return {"raw": raw, "entry": entry, "state": tmp_path / "state", "tmp": tmp_path}


def test_masked_ncc_and_tile_count_match_their_definitions():
    rng = np.random.default_rng(3)
    a, b = rng.standard_normal((9, 11)), rng.standard_normal((6, 7))
    r, n = C.masked_ncc_map(a, b, 5)
    for i in range(r.shape[0]):
        for j in range(r.shape[1]):
            dy, dx = i - (b.shape[0] - 1), j - (b.shape[1] - 1)
            y0, y1, x0, x1 = max(0, dy), min(a.shape[0], dy + b.shape[0]), max(0, dx), min(a.shape[1], dx + b.shape[1])
            p, q = a[y0:y1, x0:x1].ravel(), b[y0 - dy:y1 - dy, x0 - dx:x1 - dx].ravel()
            assert n[i, j] == p.size
            if p.size < 5:
                assert r[i, j] == -2
            else:
                p, q = p - p.mean(), q - q.mean()
                assert abs(r[i, j] - p @ q / np.sqrt((p @ p) * (q @ q))) < 1e-9
    p = rng.standard_normal((250, 300)) * 0.05
    q = p + rng.standard_normal((250, 300)) * 0.015
    q[:120] = rng.standard_normal((120, 300)) * 0.05                              # part of the field changed
    q[200:, :100] = 0.0                                                           # no structure: never agrees
    assert C.tile_count(p, q) == C.tile_agreement(p, q) > 0


def test_scan_pair_finds_shifted_mirrored_and_turned_fields():
    big = C.grey01(np.asarray(texture(700, 800, 21)))
    a = big[50:310, 40:360]
    pa, ca = C._bandpass(a), C.coarse_bandpass(a)
    for k, (y, x) in ((0, (110, 170)), (1, (90, 130)), (4, (60, 100))):           # identity, mirrored, half turn
        b = np.ascontiguousarray(dict(C.dihedral(big[y:y + 260, x:x + 320]))[k])    # variant k (its own inverse)
        pb = C._bandpass(b)
        recs = {d: C.scan_pair(ca, pa, C.coarse_bandpass(np.ascontiguousarray(w)), dict(C.dihedral(pb))[d])
                for d, w in C.dihedral(b)}
        best = max(recs, key=lambda d: recs[d]["tiles"])
        assert best == k and recs[k]["tiles"] >= C.SCAN_TILE_BAR and (recs[k]["oy"], recs[k]["ox"]) == (y - 50, x - 40)
        assert max(recs[d]["tiles"] for d in recs if d != k) < 3
    other = C.grey01(np.asarray(texture(260, 320, 22)))
    rec = C.scan_pair(ca, pa, C.coarse_bandpass(other), C._bandpass(other))
    assert rec["tiles"] < 3                                                       # unrelated fields


def test_twin_scan_adds_the_twins_the_matcher_cannot_propose(stamped_scan):
    s = stamped_scan
    C.query(s["raw"], s["state"], workers=1, entry=s["entry"])
    tw = C.twins(s["raw"], s["state"], workers=1, entry=s["entry"], null_trials=NULL_TRIALS)
    assert tw["groups"] == [["orig_4", "orig_5"]]                                 # the mirrored twin is not proposed
    doc = C.twin_scan(s["raw"], s["state"], workers=2, entry=s["entry"])
    assert doc["pairs_scanned"] == 10 and doc["variants"] == 8 and doc["constants"] == C.scan_constants()
    assert doc["added_pairs"] == [["orig_2", "orig_3"]] and doc["groups"] == [["orig_2", "orig_3"], ["orig_4", "orig_5"]]
    add = doc["added"][0]
    assert add["variant"] == 1 and add["score"] >= C.SCAN_TILE_BAR and add["tiles"] >= C.SCAN_TILE_BAR
    assert add["refined"]["tiles"] >= C.SCAN_TILE_BAR and add["joins"] == [["orig_2"], ["orig_3"]]
    assert doc["tail"]["pairs_not_in_one_group"] == 9 and doc["tail"]["pairs_at_or_above_bar"] == 1
    assert doc["tail"]["max_score_below_bar"] < C.SCAN_TILE_BAR
    pc = doc["positive_controls"]                                                 # the byte copies: a control at scale 1
    assert pc["pairs_in_one_group"] == 1 and pc["official_pairs_at_scale_1"] == 1
    assert pc["official_pairs_at_scale_1_reaching_bar"] == 1 and pc["pairs"][0]["variant"] == 0
    assert json.loads((s["state"] / C.SCAN).read_text()) == doc
    digest = C.read_inputs(s["raw"], s["entry"]).digest()
    q, t = C.sha256_file(s["state"] / C.QUERY), C.sha256_file(s["state"] / C.TWINS)
    names = [f"orig_{k}" for k in range(1, 6)]
    assert C.load_scan(s["state"] / C.SCAN, digest, q, t, names)[0] == [("orig_2", "orig_3")]
    for bad, msg in (({"constants": {}}, "other constants"), ({"pairs_scanned": 9}, "not all 10"),
                     ({"added_pairs": []}, "not the candidates at or above the bar"),
                     ({"candidates": [{**add, "score": add["score"] + 1}]}, "not its tile counts' maximum")):
        (s["tmp"] / "scan.json").write_text(json.dumps({**doc, **bad}))
        with pytest.raises(SystemExit, match=msg):
            C.load_scan(s["tmp"] / "scan.json", digest, q, t, names)
    with pytest.raises(SystemExit, match="other inputs"):
        C.load_scan(s["state"] / C.SCAN, digest, q, "0" * 64, names)              # another twins file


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


def test_calibration_negatives_take_each_originals_best_dihedral_variant(tmp_path):
    """Version 3's negatives: an original outside the mosaic (and not registered as a twin) that matches the reference
    only mirrored is a negative at its best variant's score, not at its identity score (review 3a's mutant M06)."""
    a = texture(H, W, 21)
    mirrored = Image.fromarray(np.ascontiguousarray(np.asarray(a)[:, ::-1]))
    paths = {}
    for n, im in (("orig_1", a), ("orig_2", mirrored), ("orig_3", texture(H, W, 23))):
        paths[n] = str(tmp_path / f"{n}.png")
        im.save(paths[n])
    queries = [((n, v), cm.Features(xy, sg, hs, tuple(int(x) for x in size)))
               for n in paths for v, (xy, sg, hs, size) in enumerate(C._features_dihedral(paths[n]))]
    own = {n: n for n in paths}                                                  # no twin groups, no identical pairs
    C._cal_init(paths, queries, own, dict(own))
    r = C._calibrate_one({"group": ["orig_1", "orig_3"], "group_id": 0, "scale": 1.0, "outline": False,
                          "quality": C.JPEG_QUALITY, "seed": C.SEED_V3, "k": 0})
    assert r["scores"]["orig_2"][0] >= cm.MIN_INLIERS > r["scores_v0"]["orig_2"]     # found only as variant 1 (mirror)
    assert r["scores"]["orig_2"][0] == max(r["scores"]["orig_2"][0], r["scores_v0"]["orig_2"])
    sm = C.summarise([r], {n: Image.open(p).size for n, p in paths.items()})
    assert (sm["negative_pairs"], sm["negatives_at_or_above_cutoff"]) == (1, 1)
    assert sm["identity_query_only"]["negatives_at_or_above_cutoff"] == 0           # version 2's matching misses it
    assert sm["settings"]["scale 1.0"]["recall"] == 1.0


def test_calibration_on_training_images_only(stamped_twins, monkeypatch):
    s = stamped_twins
    _query_and_twins(s)
    log = s["tmp"] / "cal.json"
    doc = C.calibrate(s["raw"], s["state"], workers=2, log=log, entry=s["entry"], scales=(1.0, 0.5),
                      degrade=((0.5, "jpeg50"),), mosaic_size=2)
    assert doc["version"] == C.CHECK_VERSION == 3 and doc["originals_used"] == 5 and doc["seed"] == C.SEED_V3
    assert doc["twin_groups"] == 2 and doc["sparse"] == {"rule": C.sparse_rule(), "originals": [], "count": 0}
    assert doc["query_variants"] == 8 and doc["dihedral"] == C.dihedral_design()
    n_mosaics = sum(doc["mosaic_sizes"].values())
    assert doc["references"] == n_mosaics * 10 and doc["references_dihedral"] == n_mosaics * 5
    sm = doc["summary"]
    plain = {"scale 1.0", "scale 1.0 outline", "scale 0.5", "scale 0.5 outline", "scale 0.5 jpeg50"}
    assert set(sm["settings"]) == plain | {k + " dihedral" for k in plain}      # every gated setting turned / mirrored
    assert all(v["recall"] == 1.0 and v["positives"] == 5 for v in sm["settings"].values())
    turned = {int(k) for v in sm["settings"].values() for k in v.get("recall_by_variant", {})}
    assert turned and turned <= set(range(1, 8)) and len(turned) >= 3                # the copies use several variants
    assert sm["negatives_at_or_above_cutoff"] == 0 and sm["negative_pairs"] > 0       # best of 8 variants, still clean
    assert sm["identity_query_only"]["negative_pairs"] < sm["negative_pairs"]         # version 2's accounting too
    assert sm["twin_pairs"]["at_or_above_cutoff"] > 0                                    # twins match each other ...
    assert sm["without_twin_rule"]["negatives_at_or_above_cutoff"] > 0                   # ... version 1 called them FPs
    assert doc["holds"] is True and doc["reasons"] == [] and json.loads(log.read_text()) == doc
    assert doc["twins_sha256"] == C.sha256_file(s["state"] / C.TWINS)
    fits = json.loads((s["state"] / C.CAL_FITS).read_text())
    assert doc["fits_sha256"] == C.sha256_file(s["state"] / C.CAL_FITS) and len(fits["references"]) == doc["references"]
    geo = fits["references"][0]["geometry"]
    assert geo["dihedral"] == 0 and len(geo["members"]) in (2, 3) and abs(geo["g"] - 1.0) < 1e-6
    assert any(r["fits"] for r in fits["references"])                               # the twins' fits are proposals
    monkeypatch.setattr(C, "CAL_SCALES", (1.0, 0.5, 0.35))                       # the pass bar gates 0.35 too: reduced
    with pytest.raises(SystemExit, match="reduced calibration"):
        C.require_calibration(log, s["state"] / C.QUERY, s["state"] / C.TWINS)
    monkeypatch.setattr(C, "CAL_SCALES", SMALL_SCALES)
    assert C.require_calibration(log, s["state"] / C.QUERY, s["state"] / C.TWINS)["holds"] is True


def test_dihedral_references_put_each_member_where_the_truth_says(stamped):
    s = stamped
    inp = C.read_inputs(s["raw"], s["entry"])
    names = sorted(inp.originals, key=C.name_key)
    feats = {n: cm.Features(np.zeros((0, 2), np.float32), np.zeros(0, np.float32), np.zeros(0, np.uint64), (W, H))
             for n in names}
    C._cal_init({n: str(inp.originals[n]) for n in names}, [((n, v), feats[n]) for n in names for v in range(8)],
                {n: n for n in names}, {n: n for n in names})
    rgb = {n: C.load_rgb(inp.originals[n]) for n in names}
    for v in range(8):
        spec = {"group": ["orig_1", "orig_2"], "k": v, "scale": 1.0, "outline": False, "quality": 95, "seed": 5,
                "dihedral": v}
        img, truth = C._reference(spec)
        ref = np.asarray(img, np.float64)
        for n, (g, x0, y0) in truth.items():
            want = np.asarray(C.dihedral_one(rgb[n], v), np.float64)
            got = ref[int(round(y0)):int(round(y0)) + want.shape[0], int(round(x0)):int(round(x0)) + want.shape[1]]
            assert got.shape == want.shape and np.abs(got - want).mean() < 3.0     # JPEG q 95 only
    xs = C.dihedral(np.arange(12).reshape(3, 4))
    for v, arr in xs:                                                              # points follow np.rot90 / flips
        for y in range(3):
            for x in range(4):
                px, py, w2, h2 = C.dihedral_point(v, x + 0.5, y + 0.5, 4, 3)
                assert arr[int(py), int(px)] == 4 * y + x and (h2, w2) == arr.shape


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
    _query_and_twins(s)
    q, tw = s["state"] / C.QUERY, s["state"] / C.TWINS
    log = passing_calibration(s["state"], s["tmp"] / "cal.json")
    base = json.loads(log.read_text())
    assert C.require_calibration(log, q, tw)["holds"] is True
    failing = copy.deepcopy(base["summary"])
    failing["negatives_at_or_above_cutoff"] = failing["negative_pairs"]
    for doc, msg in ((None, "no calibration"), ({**base, "holds": False}, "does not hold"),
                     ({**base, "summary": failing}, "does not hold"),                # 'holds' is recomputed
                     ({**base, "query_sha256": "0"}, "another version"), ({**base, "constants": {}}, "another version"),
                     ({**base, "version": 2}, "another version"), ({**base, "twins_sha256": "0"}, "another version"),
                     ({**base, "query_dihedral_sha256": "0"}, "another version"),
                     ({**base, "sparse": {**base["sparse"], "rule": {}}}, "another version"),
                     ({**base, "scales": [1.0]}, "reduced"), ({**base, "degrade": []}, "reduced"),
                     ({**base, "seed": C.SEED_V2}, "reduced"),                       # no seed shopping
                     ({**base, "dihedral": {}}, "reduced"),
                     ({**base, "summary": {**base["summary"], "settings": {
                         k: v for k, v in base["summary"]["settings"].items() if "dihedral" not in k}}}, "reduced"),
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


def passing_calibration(state: Path, log: Path, fits: list | None = None) -> Path:
    """A full version-3 calibration log (of the current settings) of the current query, dihedral query and twins files
    whose summary passes the bar, with a calibration-fits file (no fits unless given); written for the steps after it
    (test_calibration_on_training_images_only runs the real calibration)."""
    feats, _ = C.load_query(state / C.QUERY)
    settings = {C.setting_name({"scale": g, "outline": False}): {"scale": g, "recall": 1.0} for g in C.CAL_SCALES}
    settings.update({C.setting_name({"scale": g, "outline": o, "degrade": d, "dihedral": 1}): {"scale": g, "recall": 1.0}
                     for g, o, d in C.gated_settings()})
    (state / C.CAL_FITS).write_text(json.dumps({"references": fits or []}))
    log.write_text(json.dumps({"entry": C.ENTRY_ID, "version": C.CHECK_VERSION,
                               "query_sha256": C.sha256_file(state / C.QUERY),
                               "query_dihedral_sha256": C.sha256_file(state / C.QUERY_D),
                               "fits_sha256": C.sha256_file(state / C.CAL_FITS), "dihedral": C.dihedral_design(),
                               "twins_sha256": C.sha256_file(state / C.TWINS), "constants": C.constants(),
                               "seed": C.SEED_V3, "originals": 5, "originals_used": 5,
                               "sparse": {"rule": C.sparse_rule(), "originals": C.sparse_originals(feats)},
                               "scales": list(C.CAL_SCALES), "degrade": [list(d) for d in C.CAL_DEGRADE],
                               "pass_bar": {"min_scale": C.PASS_MIN_SCALE, "recall": C.PASS_RECALL,
                                            "negative_fraction": C.PASS_NEG_FRAC},
                               "summary": {"cutoff": cm.MIN_INLIERS, "settings": settings, "negative_pairs": 400,
                                           "negatives_at_or_above_cutoff": 0},
                               "holds": True, "reasons": [], "references": 0}))
    return log


def fake_benchmark(monkeypatch, shown_original: int = 2, original_fn=original) -> None:
    """A fake reference repository (never a real download): one image showing an original downscaled on a larger
    canvas and one unrelated image."""
    canvas = Image.new("RGB", (420, 320), (0, 0, 0))
    canvas.paste(original_fn(shown_original).resize((W // 2, H // 2), Image.LANCZOS), (130, 90))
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
    C.query_dihedral(s["raw"], s["state"], workers=1, entry=s["entry"])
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
        assert res["matched"] == ["orig_2~v0"] and res["entry"] == C.ENTRY_ID and res["cutoff"] == cm.MIN_INLIERS
        assert res["query_sha256"] == C.sha256_file(s["state"] / C.QUERY_D)          # the dihedral query
        assert sorted(res["best_score"]) == sorted(f"orig_{k}~v{v}" for k in range(1, 6) for v in range(8))
        assert res["best_score"]["orig_2~v0"] >= cm.MIN_INLIERS > max(v for k, v in res["best_score"].items()
                                                                        if k != "orig_2~v0")
    assert not scratch.exists() or not any(scratch.iterdir())                    # raw benchmark files deleted
    assert "reference_access" in {p.stem for p in (s["tmp"] / "logs").iterdir()}


def test_crop_match_refuses_before_any_download(stamped, monkeypatch):
    s = stamped
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda *a, **k: pytest.fail("downloaded"))
    with pytest.raises(SystemExit, match="no query file"):
        C.crop_match(s["state"], workers=1, calibration=s["tmp"] / "cal.json")
    C.query(s["raw"], s["state"], workers=1, entry=s["entry"])
    with pytest.raises(SystemExit, match="run query-dihedral first"):
        C.crop_match(s["state"], workers=1, calibration=s["tmp"] / "cal.json")
    C.query_dihedral(s["raw"], s["state"], workers=1, entry=s["entry"])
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
_STATE_CACHE: dict = {}


def run_all(s: dict, monkeypatch, shown_original: int = 2, original_fn=original) -> dict:
    """Every step before apply. trace, query, query-dihedral, twins, twin-scan, the (fake, passing) calibration,
    twin-fits and twin-scan-ms are computed once per release (deterministic inputs) and copied into s['state']; twin-fits
    runs again when the test's calibration differs from the cached one."""
    log = s["tmp"] / "cal.json"
    cached = _STATE_CACHE.get(original_fn.__name__)
    if cached is None:
        C.trace(s["raw"], s["state"], workers=1, entry=s["entry"])
        _query_and_twins(s)
        C.twin_scan(s["raw"], s["state"], workers=1, entry=s["entry"])
        passing_calibration(s["state"], log)
        C.twin_fits(s["raw"], s["state"], workers=1, entry=s["entry"], calibration=log)
        C.twin_scan_ms(s["raw"], s["state"], workers=1, entry=s["entry"])
        keep = s["tmp"] / "cached_pipeline"
        shutil.copytree(s["state"], keep / "state")
        shutil.copy(log, keep / "cal.json")
        _STATE_CACHE[original_fn.__name__] = keep
    else:
        shutil.copytree(cached / "state", s["state"])
        shutil.copy(cached / "cal.json", log)
        passing_calibration(s["state"], log)                                       # this test's settings
        if log.read_bytes() != (cached / "cal.json").read_bytes():
            C.twin_fits(s["raw"], s["state"], workers=1, entry=s["entry"], calibration=log)
    fake_benchmark(monkeypatch, shown_original=shown_original, original_fn=original_fn)
    C.crop_match(s["state"], workers=1, calibration=log, scratch_root=s["tmp"] / "scratch")
    ref = reference_dir(s["tmp"], {"set_a": jpeg(original(3)), "set_b": texture(H, W, 55)})
    C.whole_image(s["raw"], s["state"], ref_dir=ref, required={"set_a", "set_b"}, workers=1, entry=s["entry"])
    return {"log": log, "drop": s["tmp"] / "fetch_lists" / "dmid_esd_crop_drop.json", "report": s["tmp"] / "report.json"}


def _apply(s: dict, p: dict, **kw) -> dict:
    return C.apply(s["raw"], s["state"], drop_list=p["drop"], report=p["report"], calibration=p["log"],
                   required={"set_a", "set_b"}, entry=s["entry"], **kw)


# The entry's training_hold as it stood from 2026-12-05 until the user lifted it on 2026-12-14 (notes, HOLD LIFTED): the
# copy of the entry before the apply run of 2026-12-13 gets it back, since apply --write-registry inserts the
# training_exclude right before it and never lifts it.
HOLD_BEFORE_THE_RUN = """\
training_hold:                       # build_shards refuses an entry with a training_hold; adapter and cache steps are unaffected
  since: "2026-12-05"
  reason: "Crop-tolerant check of the crops' source images against GMAI-MMBench VAL and TEST (license.needs_human (4) and
    (7); user ruling of 2026-12-04 'Keep as tier B'): the 366 original images are the images of the GMAI-MMBench source
    'Bacteria detection with darkfield microscopy', and the 11,062 crops cut from them cannot be matched to a benchmark item
    that shows a whole image by whole-image hashes. The originals are matched scale- and crop-tolerantly (crop_match, the
    reference-hash builder's crop-match mode) under the docs/compliance.md section 4 line of 2026-12-06 (user approval),
    and every crop of a matching original is dropped through a training_exclude list (counts only). The same line has the
    366 originals also hashed whole-image against every reference set, the dev set included; the crops of a matching
    original join that list (needs_human (7e)). Lift this hold (delete the block, record the counts in notes) only when
    both checks have run and their drops are in place."
"""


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
    assert (c["twin_pairs_added_by_scan"], c["twin_pairs_added_by_fits"], c["twin_pairs_added_by_ms_scan"],
            c["originals_dropped_through_the_supplements"]) == (0, 0, 0, 0)
    assert c["originals_matched_crop_match_turned_or_mirrored_only"] == 0
    assert c["crops_kept_by_folder"] == {"erythrocytes": 1, "spirochaete": 2} and doc["version"] == C.CHECK_VERSION
    assert doc["twin_scan_sha256"] == C.sha256_file(s["state"] / C.SCAN)
    assert doc["twin_fits_sha256"] == C.sha256_file(s["state"] / C.FITS)
    assert doc["twin_scan_ms_sha256"] == C.sha256_file(s["state"] / C.SCAN_MS)
    assert doc["query_dihedral_sha256"] == C.sha256_file(s["state"] / C.QUERY_D)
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
    real = C.ENTRY_YAML.read_text()
    lines = real.splitlines(keepends=True)
    if "training_exclude" in ENTRY:                    # the real entry holds the block of the run of 2026-12-13: the copy
        i = next(k for k, ln in enumerate(lines) if ln.startswith("training_exclude:"))   # is the entry before that run
        j = next(k for k, ln in enumerate(lines) if k > i and ln.strip() and ln[0] not in " #")
        lines = lines[:i] + lines[j:]
    if "training_hold" not in ENTRY:                   # lifted on 2026-12-14: before the run the hold stood here
        k = next(k for k, ln in enumerate(lines) if ln.startswith("size_gb:"))
        lines = lines[:k] + HOLD_BEFORE_THE_RUN.splitlines(keepends=True) + lines[k:]
    before = yaml.safe_load("".join(lines))
    assert before["training_hold"]["since"] == "2026-12-05" and "training_exclude" not in before
    assert ({k: v for k, v in before.items() if k != "training_hold"}
            == {k: v for k, v in ENTRY.items() if k not in ("training_exclude", "training_hold")})
    reg.write_text("".join(lines))
    te = C.write_registry_block(doc, reg, p["drop"])
    after = yaml.safe_load(reg.read_text())
    assert after.pop("training_exclude") == te == block and after == before           # nothing else changed
    assert L.terms_hash(yaml.safe_load(reg.read_text())) == L.terms_hash(ENTRY) and after["training_hold"]   # kept: a
    # person lifts it (the user did on 2026-12-14)
    comments = [ln for ln in "".join(lines).splitlines() if ln.lstrip().startswith("#")]
    assert comments and all(ln in reg.read_text().splitlines() for ln in comments)  # comments kept (text insertion)
    with pytest.raises(SystemExit, match="already"):
        C.write_registry_block(doc, reg, p["drop"])
    with pytest.raises(SystemExit, match="not the drop list"):
        C.write_registry_block({**doc, "ids": []}, C.ENTRY_YAML, p["drop"])
    assert C.ENTRY_YAML.read_text() == real                                         # the real entry is untouched


def test_apply_drops_the_twins_of_a_matching_original(stamped, monkeypatch):
    s = stamped
    p = run_all(s, monkeypatch, shown_original=1)
    for st in C.REQUIRED_SETS:                                                     # a result naming orig_4 alone
        path = s["state"] / C.RESULT.format(st)
        res = json.loads(path.read_text())
        best = {n: 0 for n in res["best_score"]}
        best["orig_4~v5"] = cm.MIN_INLIERS                                          # orig_4 turned and mirrored
        path.write_text(json.dumps({**res, "best_score": best, "images_matched": {"orig_4~v5": 1},
                                    "matched": ["orig_4~v5"]}))
    doc = _apply(s, p, max_untraced_frac=0.5)
    assert doc["originals"] == ["orig_3", "orig_4", "orig_5"]                     # orig_5: the byte copy of orig_4
    c = doc["counts"]
    assert (c["originals_dropped_as_twins"], c["originals_dropped_matched_with_twins"]) == (1, 3)
    assert c["originals_matched_crop_match_turned_or_mirrored_only"] == 1
    assert doc["ids"] == ["ero_3", "ero_4", "spi_3", "spi_4"]


def only_matched(s: dict, vname: str) -> None:
    """Rewrite both crop-match results so that vname alone matched."""
    for st in C.REQUIRED_SETS:
        path = s["state"] / C.RESULT.format(st)
        res = json.loads(path.read_text())
        best = {n: 0 for n in res["best_score"]}
        best[vname] = cm.MIN_INLIERS
        path.write_text(json.dumps({**res, "best_score": best, "images_matched": {vname: 1}, "matched": [vname]}))


def test_crop_match_also_finds_a_mirrored_view_of_the_shown_field(stamped_scan, monkeypatch):
    s = stamped_scan
    p = run_all(s, monkeypatch, shown_original=2, original_fn=scan_original)    # the benchmark shows orig_2 ...
    res = json.loads((s["state"] / C.RESULT.format("gmai_test")).read_text())
    assert res["matched"] == ["orig_2~v0", "orig_3~v1"]                           # ... and orig_3 shares it, mirrored
    doc = _apply(s, p, max_untraced_frac=0.5)
    c = doc["counts"]
    assert c["originals_matched_crop_match"] == {"gmai_val": 2, "gmai_test": 2}
    assert c["originals_matched_crop_match_turned_or_mirrored_only"] == 1 and doc["originals"] == ["orig_2", "orig_3"]


def test_apply_drops_the_scan_twins_of_a_matching_original(stamped_scan, monkeypatch):
    s = stamped_scan
    p = run_all(s, monkeypatch, shown_original=2, original_fn=scan_original)    # the benchmark shows orig_2
    only_matched(s, "orig_2~v0")
    doc = _apply(s, p, max_untraced_frac=0.5)
    c = doc["counts"]
    assert c["originals_matched_crop_match"] == {"gmai_val": 1, "gmai_test": 1}
    assert doc["originals"] == ["orig_2", "orig_3"]                               # orig_3: orig_2's mirrored twin
    assert (c["twin_pairs_added_by_scan"], c["originals_dropped_through_the_supplements"],
            c["originals_dropped_as_twins"]) == (1, 1, 1)
    assert {"ero_2", "spi_2", "ero_3"} <= set(doc["ids"])                         # orig_3's crop goes with orig_2's


def test_apply_drops_the_matcher_fit_twins_of_a_matching_original(stamped, monkeypatch):
    """A pair the matcher-fit supplement added (a consistent twin-fits file: the pair judged twin by the pixel test)
    joins the twin groups apply drops (review 3a's mutant M16)."""
    s = stamped
    p = run_all(s, monkeypatch)
    f = s["state"] / C.FITS
    d = json.loads(f.read_text())
    best = {"a": "orig_1", "va": 0, "b": "orig_2", "vb": 3, "ncc": 0.99, "overlap_px": 50_000, "overlap_frac": 0.6,
            "tiles": 99, "scale": 1.0, "tx": 0.0, "ty": 0.0, "twin": True}
    d["pairs"] = d["pairs"] + [{"a": "orig_1", "b": "orig_2", "proposals": 1, "twin": True, "best": best}]
    d["added"] = d["added"] + [{"a": "orig_1", "b": "orig_2", "proposals": 1, "twin_proposals": 1, "best": best}]
    d["added_pairs"] = d["added_pairs"] + [["orig_1", "orig_2"]]
    f.write_text(json.dumps(d))
    only_matched(s, "orig_1~v0")                                                  # crop-match: orig_1 alone
    doc = _apply(s, p, max_untraced_frac=0.5)
    c = doc["counts"]
    assert doc["originals"] == ["orig_1", "orig_2", "orig_3"]                     # orig_3: the whole-image hit
    assert (c["twin_pairs_added_by_fits"], c["originals_dropped_through_the_supplements"],
            c["originals_dropped_as_twins"]) == (1, 1, 1)
    assert {"ero_1", "spi_1", "ero_2", "spi_2"} <= set(doc["ids"])                # orig_2's crops go with orig_1's
    assert doc["twin_fits_sha256"] == C.sha256_file(f)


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
                                     "calibration_fails", "no_twins", "version1_trace", "trace_constants", "id_group",
                                     "no_scan", "scan_constants", "no_approval", "no_dihedral_query", "no_fits",
                                     "fits_tampered", "fits_other_calibration", "no_ms_scan", "ms_bar_tampered",
                                     "ms_added_tampered", "identity_query_result", "image_count"])
def test_apply_refuses_incomplete_or_stale_outputs(stamped, monkeypatch, problem):
    s = stamped
    p = run_all(s, monkeypatch)
    res = s["state"] / C.RESULT.format("gmai_test")
    t = s["state"] / C.TRACE
    if problem == "trace_constants":
        tr = json.loads(t.read_text())
        t.write_text(json.dumps({**tr, "constants": {**tr["constants"], "rot_ncc": 0.9}}))   # a looser layer C
    elif problem == "id_group":
        tr = json.loads(t.read_text())
        tr["crops"]["spi_2"] = {**tr["crops"]["spi_2"], "method": "resized_rot", "sources": ["spi_1"]}
        t.write_text(json.dumps(tr))                                             # layer C outside the id-groups
    elif problem == "no_scan":
        (s["state"] / C.SCAN).unlink()
    elif problem == "scan_constants":
        sc = s["state"] / C.SCAN
        sc.write_text(json.dumps({**json.loads(sc.read_text()), "constants": {"tile_bar": 20}}))
    elif problem == "no_approval":
        C.APPROVAL_RECORD.unlink()
    elif problem == "no_dihedral_query":
        (s["state"] / C.QUERY_D).unlink()
    elif problem == "no_fits":
        (s["state"] / C.FITS).unlink()
    elif problem == "fits_tampered":
        f = s["state"] / C.FITS
        f.write_text(json.dumps({**json.loads(f.read_text()), "added_pairs": [["orig_1", "orig_2"]]}))
    elif problem == "fits_other_calibration":
        f = s["state"] / C.FITS
        f.write_text(json.dumps({**json.loads(f.read_text()), "calibration_sha256": "0" * 64}))
    elif problem == "no_ms_scan":
        (s["state"] / C.SCAN_MS).unlink()
    elif problem == "ms_bar_tampered":
        f = s["state"] / C.SCAN_MS
        d = json.loads(f.read_text())
        d["tail"]["bar"] = {**d["tail"]["bar"], "bar": 99}
        f.write_text(json.dumps(d))
    elif problem == "ms_added_tampered":
        f = s["state"] / C.SCAN_MS
        f.write_text(json.dumps({**json.loads(f.read_text()), "added_pairs": [["orig_1", "orig_3"]]}))
    elif problem == "identity_query_result":                                     # a result of the identity query
        res.write_text(json.dumps({**json.loads(res.read_text()), "query_sha256": C.sha256_file(s["state"] / C.QUERY)}))
    elif problem == "image_count":                                               # fewer images than the hashed revision
        res.write_text(json.dumps({**json.loads(res.read_text()), "images": 1}))
    elif problem == "no_result":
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
             lambda: C.query_dihedral(raw, state, workers=1),
             lambda: C.twins(raw, state, workers=1, null_trials=1),
             lambda: C.calibrate(raw, state, workers=1, log=tmp_path / "cal.json"),
             lambda: C.twin_scan(raw, state, workers=1),
             lambda: C.twin_fits(raw, state, workers=1, calibration=tmp_path / "cal.json"),
             lambda: C.twin_scan_ms(raw, state, workers=1),
             lambda: C.rotation_probe(raw, state, workers=1, log=tmp_path / "probe.json"),
             lambda: C.crop_match(state, workers=1, calibration=tmp_path / "cal.json"),
             lambda: C.whole_image(raw, state, ref_dir=tmp_path, required=set(), workers=1),
             lambda: C.apply(raw, state, drop_list=tmp_path / "d.json", report=tmp_path / "r.json",
                             calibration=tmp_path / "cal.json", required=set())]
    for step in steps:
        with pytest.raises(ComplianceError, match="refused before reading anything"):
            step()
    assert not list(tmp_path.iterdir())                                          # nothing written anywhere
    p = C.plan(raw, state, tmp_path / "cal.json", tmp_path / "d.json")
    assert p["blocked"] and p["next"].startswith("REFUSED")
    assert not any(v for k, v in p["outputs"].items() if k != "approval")        # no step output anywhere
    assert p["outputs"]["approval"] == (not C.approval_problems())               # the user's record (merged
    # 2026-12-13), not a step output: the ledger gate alone refuses every step whether or not the record approves
    assert C.main(["trace"]) == 2 and "refused: dmid_esd_object_class: refused before reading anything" in \
        capsys.readouterr().err
    assert C.main(["twins"]) == 2 and "ledger row is pending" in capsys.readouterr().err
    assert C.main(["apply"]) == 2 and "ledger row is pending" in capsys.readouterr().err


def test_plan_walks_the_steps(stamped, monkeypatch):
    s = stamped

    def nxt() -> str:
        return C.plan(s["raw"], s["state"], s["tmp"] / "cal.json", s["tmp"] / "d.json")["next"]
    p = C.plan(s["raw"], s["state"], s["tmp"] / "cal.json", s["tmp"] / "d.json")
    assert not p["blocked"] and p["next"].endswith("trace") and p["png_on_disk"][C.ORIGINALS_DIR] == 5
    C.trace(s["raw"], s["state"], workers=1, entry=s["entry"])
    C.query(s["raw"], s["state"], workers=1, entry=s["entry"])
    assert nxt().endswith("query-dihedral")
    C.query_dihedral(s["raw"], s["state"], workers=1, entry=s["entry"])
    assert nxt().endswith("twins")
    C.twins(s["raw"], s["state"], workers=1, entry=s["entry"], null_trials=NULL_TRIALS)
    assert nxt().endswith("twin-scan")
    C.twin_scan(s["raw"], s["state"], workers=1, entry=s["entry"])
    assert nxt().endswith("calibrate")
    passing_calibration(s["state"], s["tmp"] / "cal.json")
    assert nxt().endswith("twin-fits")
    C.twin_fits(s["raw"], s["state"], workers=1, entry=s["entry"], calibration=s["tmp"] / "cal.json")
    assert nxt().endswith("twin-scan-ms")
    C.twin_scan_ms(s["raw"], s["state"], workers=1, entry=s["entry"])
    p = C.plan(s["raw"], s["state"], s["tmp"] / "cal.json", s["tmp"] / "d.json")
    assert p["next"].endswith("crop-match") and p["outputs"]["approval"] is True and p["outputs"]["twin_scan_ms"]
    C.APPROVAL_RECORD.unlink()                                                    # no decision record: the user is next
    p = C.plan(s["raw"], s["state"], s["tmp"] / "cal.json", s["tmp"] / "d.json")
    assert p["next"].startswith("the user's approval of version 3") and "approval-template" in p["next"]


# ---- the user's approval of version 3 --------------------------------------------------------------------------------------
@pytest.mark.parametrize("change, why", [
    ({"decision": "reject"}, "decision is not 'approve'"), ({"check_version": 2}, "check_version is not 3"),
    ({"approved_by": " "}, "approved_by is empty"), ({"approved_date": "soon"}, "approved_date is not a date"),
    ({"rulings": {k: True for k in list(C.APPROVAL_RULINGS)[1:]}}, "rulings not set to true"),
    ({"rulings": {k: "yes" for k in C.APPROVAL_RULINGS}}, "rulings not set to true"),
    ({"modules": {C.MODULE_PATH: "0" * 64}}, "modules must pin exactly"),
    ({"modules": {p: "0" * 64 for p in C.APPROVAL_MODULES}}, "is not the running file's sha256"),
    ({"commit": "HEAD"}, "not a git commit id"), ({"commit": "cd" * 20}, "git cannot show")])
def test_crop_match_whole_image_and_apply_need_the_users_approval(stamped, monkeypatch, change, why):
    s = stamped
    assert C.approval_problems() == [] and C.require_approval()["approved_by"] == "a person"
    approve(monkeypatch, s["tmp"], **change)
    assert any(why in p for p in C.approval_problems())
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda *a, **k: pytest.fail("downloaded"))
    monkeypatch.setattr(C, "read_inputs", lambda *a, **k: pytest.fail("inputs read before the approval"))
    for step in (lambda: C.crop_match(s["state"], workers=1, calibration=s["tmp"] / "cal.json"),
                 lambda: C.whole_image(s["raw"], s["state"], ref_dir=s["tmp"], required=set(), workers=1),
                 lambda: C.apply(s["raw"], s["state"], drop_list=s["tmp"] / "d.json", report=s["tmp"] / "r.json",
                                 calibration=s["tmp"] / "cal.json", required=set())):
        with pytest.raises(SystemExit, match="no approval of version 3"):
            step()
    assert not (s["tmp"] / "d.json").exists() and not s["state"].exists()


def test_approval_record_is_checked_against_git(tmp_path):
    """The real git: HEAD's copies of the pinned modules approve only when they are the running files (else this is
    skipped, e.g. with uncommitted changes); a commit git does not know never approves."""
    assert C.APPROVAL_RECORD == REPO / "docs" / "ledger_decisions" / "dmid_esd_crop_check_v3.json"
    assert set(C.APPROVAL_MODULES) == {C.MODULE_PATH, "data_engine/decontam/crop_match.py",
                                       "data_engine/decontam/build_reference_hashes.py",
                                       "data_engine/decontam/hashing.py", "data_engine/decontam/index.py"}
    try:
        head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("no git")
    if any(C._file_at_commit(head, p) != (REPO / p).read_bytes() for p in C.APPROVAL_MODULES):
        pytest.skip("a pinned module differs from HEAD's copy (uncommitted changes)")
    tmpl = C.approval_template()
    assert tmpl["commit"] == head and tmpl["modules"] == C.running_modules()
    assert set(tmpl["rulings"]) == set(C.APPROVAL_RULINGS) and not any(tmpl["rulings"].values())
    rec = tmp_path / "record.json"
    rec.write_text(json.dumps(tmpl))                                              # unfilled: refused
    probs = C.approval_problems(rec)
    assert any("approved_by" in p for p in probs) and any("rulings" in p for p in probs)
    filled = {**tmpl, "approved_by": "a person", "approved_date": "2026-12-11",
              "rulings": {k: True for k in C.APPROVAL_RULINGS}}
    rec.write_text(json.dumps(filled))
    assert C.approval_problems(rec) == []
    rec.write_text(json.dumps({**filled, "commit": "0" * 40}))
    assert any("git cannot show" in p for p in C.approval_problems(rec))


def test_approval_needs_the_named_commits_copies_to_be_the_running_files(stamped, monkeypatch):
    """A record pinning the running files' sha256 does not approve when the commit it names holds other copies of any
    pinned module (git replaced as in approve(); review 3a's mutant M04)."""
    assert C.approval_problems() == []
    files = {p: (C.REPO / p).read_bytes() for p in C.APPROVAL_MODULES}
    for p in C.APPROVAL_MODULES:
        other = {**files, p: files[p] + b"\n# another copy\n"}
        monkeypatch.setattr(C, "_file_at_commit",
                            lambda commit, path=C.MODULE_PATH, o=other: o.get(path) if commit == FAKE_COMMIT else None)
        assert C.approval_problems() == [f"{p} at commit {FAKE_COMMIT} is not the running file"]
        with pytest.raises(SystemExit, match="no approval of version 3"):
            C.require_approval()


def test_the_record_rules_on_the_item_model_and_pins_every_deciding_module():
    """The user's record carries the GMAI-MMBench item model this check assumes (with its source) as a ruling of its
    own, and pins the whole-image check's code too."""
    text = C.APPROVAL_RULINGS["item_model_premise"]
    assert "2408.03361" in text and "SA-Med2D-20M" in text and "crop around single objects" in text
    assert {"data_engine/decontam/hashing.py", "data_engine/decontam/index.py"} <= set(C.APPROVAL_MODULES)
    assert all((C.REPO / p).is_file() for p in C.APPROVAL_MODULES)


def test_expected_image_counts_are_the_hashed_revisions():
    """apply's image counts are those the whole-image rebuild hashed and Lizard's crop-match run read (GMAI-MMBench
    @ a8c7450a)."""
    lizard = json.loads((REPO / "data_engine" / "fetch_lists" / "lizard_crop_drop.json").read_text())
    assert C.EXPECTED_SET_IMAGES == {st: lizard["per_set"][st]["images"] for st in C.REQUIRED_SETS}
    assert C.EXPECTED_SET_IMAGES == {"gmai_val": 4550, "gmai_test": 21281}
    from data_engine.decontam import build_reference_hashes as BR
    src = Path(BR.__file__).read_text()
    assert "gmai_val 4,550 images" in src and "gmai_test 21,281" in src


LIFTED_DROP_LIST_SHA256 = "5d52eec067364a8cec51c8444f1dbb4543c6bd0809eaa4a48eedf349bb412403"   # apply 2026-12-13


def test_registry_lifts_the_hold_only_with_the_drop_list_in_place():
    """The training_hold stayed until the check had run and DROP_LIST was in place with the entry's training_exclude
    naming it. The user lifted it on 2026-12-14 (chat, 04:37 CET; notes, HOLD LIFTED) for exactly the drop list of the
    apply run of 2026-12-13 (sha256 in the report /home/prachh/work/mmbu/logs/dmid_esd_crop_check.json): another drop
    list is another decision."""
    if C.DROP_LIST.exists():
        te = ENTRY["training_exclude"]
        assert te["ids_file"] == C.DROP_LIST.name and te["pattern"] == C.TRAINING_EXCLUDE_PATTERN
        assert "training_hold" not in ENTRY and C.sha256_file(C.DROP_LIST) == LIFTED_DROP_LIST_SHA256
        doc = json.loads(C.DROP_LIST.read_text())
        assert doc["version"] == C.CHECK_VERSION == 3 and doc["date"] == te["since"] == "2026-12-13"
        assert (len(doc["ids"]), doc["counts"]["crops"], len(doc["originals"]), doc["counts"]["originals"]) == (
            5377, 11062, 197, 366)
        lift = " ".join(ENTRY["notes"].split()).split("HOLD LIFTED 2026-12-14", 1)[1]
        assert "2026-12-14 04:37 CET" in lift and f"sha256 {LIFTED_DROP_LIST_SHA256[:8]}..." in lift
    else:
        assert ENTRY.get("training_hold") and "training_exclude" not in ENTRY
    assert ENTRY["adapter_args"]["prefixes"] == {"erythrocytes": "ero", "spirochaete": "spi"}
    assert ENTRY["source"]["download_group"] == C.RAW.name and ENTRY["adapter_args"]["root"] == "DMID-ESD"
    assert not C.STATE_DIR.is_relative_to(C.RAW)                                  # the adapter refuses extra top-level entries
    assert C.TRACE != "trace.json" and C.CALIBRATION_LOG.name != "dmid_esd_crop_calibration.json"   # v1 record kept


# ---- round 3: the dihedral query -------------------------------------------------------------------------------------------
def test_dihedral_query_holds_every_variant_and_variant_0_is_the_query(stamped):
    s = stamped
    C.query(s["raw"], s["state"], workers=1, entry=s["entry"])
    res = C.query_dihedral(s["raw"], s["state"], workers=2, entry=s["entry"])
    assert res["originals"] == 40 and res["variants"] == 8
    z = np.load(s["state"] / C.QUERY_D, allow_pickle=False)
    names = [str(n) for n in z["names"]]
    assert names == [f"orig_{k}~v{v}" for k in range(1, 6) for v in range(8)] and str(z["entry"]) == C.ENTRY_ID
    assert (np.diff(z["owner"]) >= 0).all()
    feats, _ = C.load_query(s["state"] / C.QUERY_D)
    base, _ = C.load_query(s["state"] / C.QUERY)
    for k in range(1, 6):
        assert np.array_equal(feats[f"orig_{k}~v0"].hash, base[f"orig_{k}"].hash)
        assert feats[f"orig_{k}~v2"].size == (H, W) and feats[f"orig_{k}~v1"].size == (W, H)   # quarter turn swaps
    assert C.variant_of("orig_12~v7") == ("orig_12", 7)
    for bad in ("orig_12", "orig_12~v8", "~v1"):
        with pytest.raises(ValueError):
            C.variant_of(bad)
    from data_engine.decontam.build_reference_hashes import _CQ, _crop_init
    _crop_init(str(s["state"] / C.QUERY_D))                                       # the builder reads it as it is
    assert _CQ["names"] == names
    digest = C.read_inputs(s["raw"], s["entry"]).digest()
    np.savez(s["tmp"] / "q.npz", **{**{k: z[k] for k in z.files}, "inputs_sha256": np.asarray("0" * 64)})
    shutil.copy(s["tmp"] / "q.npz", s["state"] / C.QUERY_D)
    with pytest.raises(SystemExit, match="other inputs"):
        C._query_d_for(C.read_inputs(s["raw"], s["entry"]), s["state"])
    assert digest != "0" * 64


# ---- round 3: matcher-fit twin proposals -----------------------------------------------------------------------------
def test_fit_proposals_map_a_reference_fit_onto_the_member():
    geo = {"g": 0.5, "dihedral": 3, "members": {"orig_1": [10.0, 20.0, 110.0, 150.0], "orig_2": [200.0, 20.0, 300.0, 150.0]}}
    got = C.fit_proposals(geo, ["orig_9", 1, 4, 0.25, 30.0, 40.0], (100, 120))     # footprint 25 x 30 inside orig_1
    assert got == [("orig_9", 1, "orig_1", 3, 0.5, 40.0, 40.0, 4)]               # (30 - 10) / 0.5, (40 - 20) / 0.5
    assert C.fit_proposals(geo, ["orig_1", 0, 3, 0.5, 10.0, 20.0], (200, 260)) == []   # an original is no proposal of
    edge = C.fit_proposals(geo, ["orig_9", 0, 3, 0.25, 108.0, 40.0], (100, 120))       # itself; 2 px overlap: too small
    assert edge == []


def no_twin_proposals(monkeypatch) -> None:
    """The twins step proposes nothing (so its groups are the byte-identical originals only)."""
    monkeypatch.setattr(C, "_twin_row", lambda ka: [])


def test_twin_fits_finds_a_twin_the_twins_step_missed(stamped_twins, monkeypatch):
    s = stamped_twins
    no_twin_proposals(monkeypatch)
    _query_and_twins(s)
    tw = json.loads((s["state"] / C.TWINS).read_text())
    assert tw["groups"] == [["orig_4", "orig_5"]]                                   # 2 / 3 not proposed
    C.twin_scan(s["raw"], s["state"], workers=1, entry=s["entry"])
    assert json.loads((s["state"] / C.SCAN).read_text())["added_pairs"] == []      # a zoom: the scale-1 scan misses it
    log = s["tmp"] / "cal.json"
    cal = C.calibrate(s["raw"], s["state"], workers=2, log=log, entry=s["entry"], scales=SMALL_SCALES,
                      degrade=SMALL_DEGRADE, mosaic_size=2)
    assert not cal["holds"]                                       # the missed twins score as false matches there ...
    monkeypatch.setattr(C, "require_calibration", lambda log, *a, **k: json.loads(Path(log).read_text()))
    doc = C.twin_fits(s["raw"], s["state"], workers=2, entry=s["entry"], calibration=log)   # ... which twin-fits finds
    assert doc["added_pairs"] == [["orig_2", "orig_3"]] and doc["groups"] == [["orig_2", "orig_3"], ["orig_4", "orig_5"]]
    best = doc["added"][0]["best"]
    assert C.is_twin(best, doc["ncc_cutoff"], doc["tile_cutoff"]) and best["ncc"] > 0.8
    zoom = 1.25 if best["a"] == "orig_2" else 0.8
    assert best["va"] == best["vb"] or best["source"] == "calibration_v3"           # the variants agree in orientation
    c = doc["counts"]
    assert c["calibration_v2_references"] > 0 and c["calibration_v3_references"] > 0 and c["proposals_checked"] > 0
    assert doc["decoys"]["checked"] == c["proposals_checked"] and doc["decoys"]["judged_twin"] == 0
    assert doc["constants"] == C.fits_constants() and doc["rule"] == C.FITS_RULE and zoom in (0.8, 1.25)
    digest = C.read_inputs(s["raw"], s["entry"]).digest()
    q, t, sc = (C.sha256_file(s["state"] / x) for x in (C.QUERY, C.TWINS, C.SCAN))
    names = [f"orig_{k}" for k in range(1, 6)]
    cut = (tw["ncc_cutoff"], tw["tile_cutoff"])
    assert C.load_fits(s["state"] / C.FITS, digest, q, t, sc, C.sha256_file(log), names, cut)[0] == [("orig_2", "orig_3")]
    for bad, msg in (({"constants": {}}, "other constants"), ({"added_pairs": []}, "not the proposal pairs"),
                     ({"ncc_cutoff": 0.1}, "cutoffs")):
        (s["tmp"] / "fits.json").write_text(json.dumps({**doc, **bad}))
        with pytest.raises(SystemExit, match=msg):
            C.load_fits(s["tmp"] / "fits.json", digest, q, t, sc, C.sha256_file(log), names, cut)
    with pytest.raises(SystemExit, match="other inputs"):
        C.load_fits(s["state"] / C.FITS, digest, q, t, sc, "0" * 64, names, cut)  # another calibration


# ---- round 3: the multi-scale dihedral scan ------------------------------------------------------------------------------
def test_tile_counts_2d_ignore_straight_edges():
    rng = np.random.default_rng(4)
    p = rng.standard_normal((96, 144)) * 0.05
    q = p + rng.standard_normal((96, 144)) * 0.01
    edge = np.zeros((96, 144))
    edge[:, :] = np.where(np.arange(96)[:, None] % 24 < 12, 0.08, -0.08)          # horizontal stripes on both sides
    p[:48, 96:], q[:48, 96:] = edge[:48, 96:], edge[:48, 96:] + rng.standard_normal((48, 48)) * 0.001
    t, t2 = C.tile_counts_2d(p, q)
    assert t == C.tile_count(p, q) == 6 and t2 == 5                                 # the striped tile agrees, not 2-D


def test_ms_bar_sits_above_the_tail():
    tail = Counter({0: 39334, 1: 21116, 2: 4654, 3: 1033, 4: 377, 5: 129, 6: 55, 7: 18, 8: 7, 17: 1, 38: 1})
    b = C.ms_bar(tail)
    assert b["k0"] == 7 and 0.3 < b["rho"] < 0.34 and b["bar"] == 12 and b["expected_chance_at_bar"] <= C.SCAN_MS_ALPHA
    small = C.ms_bar(Counter({0: 8, 1: 2}))
    assert small["rho"] == C.SCAN_MS_RHO_FALLBACK and small["bar"] == C.SCAN_MS_BAR_FLOOR
    heavy = C.ms_bar(Counter({0: 1000, 3: 500, 6: 300, 9: 200, 12: 100}))            # a heavy tail lifts the bar
    assert heavy["bar"] > C.SCAN_MS_BAR_FLOOR and heavy["expected_chance_at_bar"] <= C.SCAN_MS_ALPHA


def _ms_arrays_of(g: np.ndarray) -> dict:
    g = np.asarray(g, np.float32)
    return {"g": g, "bp": C._bandpass(g),
            "c1": {sc: C.coarse_ms(C.resample(g, sc), C.SCAN_MS_FACTOR1, C.SCAN_MS_LP1) for sc in C.SCAN_MS_SCALES},
            "b4": [C.block_mean(np.ascontiguousarray(C.dihedral_one(g, v)), C.SCAN_FACTOR).astype(np.float32)
                   for v in range(8)],
            "c4": [C.coarse_ms(np.ascontiguousarray(C.dihedral_one(g, v)), C.SCAN_FACTOR, C.SCAN_COARSE_LP)
                   for v in range(8)]}


ZOOM = 2.0 ** (3.5 / 8)                    # 1.354: halfway between two grid ratios (1.297 and 1.414)


def zoomed_turned(big: Image.Image, x0: int, y0: int, h: int, w: int, v: int) -> np.ndarray:
    """An h x w view of big's region from (x0, y0) magnified by ZOOM, stored in dihedral variant v's inverse (so that
    variant v of it is the plain view)."""
    view = big.crop((x0, y0, x0 + round(w / ZOOM), y0 + round(h / ZOOM))).resize((w, h), Image.BICUBIC)
    a = np.asarray(view)
    inv = {0: 0, 1: 1, 2: 6, 3: 3, 4: 4, 5: 5, 6: 2, 7: 7}[v]
    return np.ascontiguousarray(C.dihedral_one(a, inv))


def test_ms_pair_finds_a_zoomed_turned_twin_between_grid_ratios():
    big = texture(900, 1000, 31)
    first = np.asarray(big.crop((100, 120, 100 + 560, 120 + 440)))                 # 440 x 560 at magnification 1
    second = zoomed_turned(big, 220, 200, 400, 480, 2)                             # a part of first's field, zoomed
    A, B = _ms_arrays_of(C.grey01(first)), _ms_arrays_of(C.grey01(second))
    scores, best = C.ms_pair(A, B, keep=0)
    assert best["variant"] == 2 and best["score"] >= 15 and abs(best["ratio"] / ZOOM - 1) < 0.05
    assert abs((1 / best["scale"]) / ZOOM - 1) < 0.01                             # refined between the grid ratios
    assert len(scores) == 33 and max(scores) == best["score"]
    other = np.asarray(texture(440, 560, 32))
    s2, b2 = C.ms_pair(A, _ms_arrays_of(C.grey01(other)), keep=0)
    assert max(s2) < 5                                                              # unrelated fields


def ms_original(n: int) -> Image.Image:
    """As original, except that 3 is a part of 2's field magnified by ZOOM (between grid ratios) and turned a quarter:
    a twin neither the matcher (no rotation) nor the scale-1 scan can see."""
    if n not in (2, 3):
        return original(n)
    big = texture(2 * H, 2 * W, 12)
    if n == 2:
        return big.crop((0, 0, W, H))
    return Image.fromarray(zoomed_turned(big, 40, 30, W, H, 2))                    # variant 2's view is H x W


@pytest.fixture
def stamped_ms(monkeypatch, tmp_path):
    _stamp(monkeypatch, tmp_path)
    raw, entry = make_release(tmp_path, ms_original)
    return {"raw": raw, "entry": entry, "state": tmp_path / "state", "tmp": tmp_path}


def test_twin_scan_ms_adds_the_zoomed_turned_twin(stamped_ms, monkeypatch):
    s = stamped_ms
    _query_and_twins(s)
    assert json.loads((s["state"] / C.TWINS).read_text())["groups"] == [["orig_4", "orig_5"]]
    assert C.twin_scan(s["raw"], s["state"], workers=1, entry=s["entry"])["added_pairs"] == []
    doc = C.twin_scan_ms(s["raw"], s["state"], workers=2, entry=s["entry"])
    assert doc["pairs_scanned"] == 10 and doc["constants"] == C.scan_ms_constants() and len(doc["ratios"]) == 33
    assert doc["added_pairs"] == [["orig_2", "orig_3"]]
    add = doc["added"][0]
    assert add["score"] >= doc["tail"]["bar"]["bar"] >= C.SCAN_MS_BAR_FLOOR and add["moving"] in ("first", "second")
    assert doc["groups"] == [["orig_2", "orig_3"], ["orig_4", "orig_5"]]
    assert doc["tail"]["pairs_not_in_one_group"] == 9 and doc["tail"]["max_pooled_score_below_bar"] < 10
    assert len(doc["tail"]["per_ratio"]) == 33 and sum(t["pairs_scanned"] for t in doc["tail"]["per_ratio"]) > 0
    pc = doc["positive_controls"]                                                  # the byte copies, ratio 1
    assert pc["pairs_in_one_group"] == 1 and pc["known_pairs_reaching_bar"] == 1 and pc["pairs"][0]["known_ratio"] == 1
    digest = C.read_inputs(s["raw"], s["entry"]).digest()
    q, t, sc = (C.sha256_file(s["state"] / x) for x in (C.QUERY, C.TWINS, C.SCAN))
    names = [f"orig_{k}" for k in range(1, 6)]
    assert C.load_scan_ms(s["state"] / C.SCAN_MS, digest, q, t, sc, names)[0] == [("orig_2", "orig_3")]
    bad_tail = copy.deepcopy(doc)
    bad_tail["tail"]["pooled_score_hist"] = {"0": 1, "40": 9}                     # a tail the bar did not come from
    for bad, msg in (({"constants": {}}, "other constants"), ({"pairs_scanned": 9}, "not all 10"),
                     ({"added_pairs": []}, "not the candidates at or above the bar"), (bad_tail, "does not follow"),
                     ({"candidates": [{**add, "score": add["score"] + 1}]}, "2-D tile counts' maximum")):
        (s["tmp"] / "ms.json").write_text(json.dumps({**doc, **bad}))
        with pytest.raises(SystemExit, match=msg):
            C.load_scan_ms(s["tmp"] / "ms.json", digest, q, t, sc, names)
    with pytest.raises(SystemExit, match="other inputs"):
        C.load_scan_ms(s["state"] / C.SCAN_MS, digest, q, t, "0" * 64, names)    # another scale-1 scan


def test_apply_drops_the_ms_scan_twins_of_a_matching_original(stamped_ms, monkeypatch):
    s = stamped_ms
    p = run_all(s, monkeypatch, shown_original=2, original_fn=ms_original)       # the benchmark shows orig_2
    only_matched(s, "orig_2~v0")
    doc = _apply(s, p, max_untraced_frac=0.5)
    c = doc["counts"]
    assert doc["originals"] == ["orig_2", "orig_3"] and c["twin_pairs_added_by_ms_scan"] == 1
    assert c["originals_dropped_through_the_supplements"] == 1 and "ero_3" in doc["ids"]


# ---- round 3: the rotation probe (reported, never gated) ------------------------------------------------------------
def test_rotation_probe_reports_recall_per_angle(stamped):
    s = stamped
    C.query(s["raw"], s["state"], workers=1, entry=s["entry"])
    C.query_dihedral(s["raw"], s["state"], workers=1, entry=s["entry"])
    doc = C.rotation_probe(s["raw"], s["state"], workers=2, entry=s["entry"], log=s["tmp"] / "probe.json")
    assert doc["gated"] is False and len(doc["originals"]) == 5 and doc["seed"] == C.PROBE_SEED
    assert set(doc["angles"]) == {str(a) for a in C.PROBE_CONTROLS + C.PROBE_ANGLES}
    assert doc["angles"]["0.0"]["recall"] == 1.0 and doc["angles"]["90.0"]["recall"] == 1.0   # a quarter turn: a variant
    assert doc["angles"]["90.0"]["best_variant_hist"] != {"0": 5}
    assert json.loads((s["tmp"] / "probe.json").read_text()) == doc


# ---- round 3: the builder's crop-match mode refuses a DMID-ESD query without the user's record ------------------------
LIZARD_LINE = "Added 2026-12-01 (user approval): a crop-tolerant check of Lizard's kept source regions"


def _dmid_query(s: dict, entry: str | None = None) -> Path:
    C.query(s["raw"], s["state"], workers=1, entry=s["entry"])
    q = s["state"] / C.QUERY
    if entry is None:
        return q
    z = np.load(q, allow_pickle=False)
    out = s["tmp"] / "relabelled.npz"
    np.savez(out, **{**{k: z[k] for k in z.files}, "entry": np.asarray(entry)})
    return out


@pytest.mark.parametrize("how", ["function", "cli", "relabelled", "crop_match_changed"])
def test_builder_crop_match_refuses_a_dmid_query_without_the_users_record(stamped, monkeypatch, how):
    from data_engine.decontam import build_reference_hashes as BR
    s = stamped
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda *a, **k: pytest.fail("downloaded"))
    if how == "crop_match_changed":                                               # a record of other crop_match code
        real = C.running_modules()
        monkeypatch.setattr(C, "running_modules",
                            lambda: {**real, "data_engine/decontam/crop_match.py": "f" * 64})
    else:
        C.APPROVAL_RECORD.unlink()                                                # no decision record
    q = _dmid_query(s, "lizard" if how == "relabelled" else None)
    quote = LIZARD_LINE if how == "relabelled" else C.APPROVAL                    # Lizard's real section 4 line
    assert C.is_dmid_query("lizard" if how == "relabelled" else C.ENTRY_ID, [f"orig_{k}" for k in range(1, 6)])
    with pytest.raises(ComplianceError, match="DMID-ESD query"):
        if how == "cli":
            BR.main(["--set", "gmai_test", "--crop-match", str(q), "--approval", quote, "--result",
                     str(s["tmp"] / "r.json")])
        else:
            BR.crop_match_hf("gmai_test", q, quote, scratch_root=s["tmp"] / "scratch", workers=1)
    assert not (s["tmp"] / "r.json").exists() and not (s["tmp"] / "scratch").exists()
    assert not C.is_dmid_query("lizard", ["consep_1", "glas_2"])                   # another entry's query is not


def test_a_dmid_query_is_known_by_its_entry_or_by_any_dmid_name():
    """Review 3a's mutant M22 (the dihedral names) and review 3b's mixed query: one DMID-ESD name is enough."""
    assert C.is_dmid_query(C.ENTRY_ID, ["region_1"])
    assert C.is_dmid_query("lizard", ["orig_1~v3", "orig_2~v0"])                  # the dihedral query relabelled
    assert C.is_dmid_query("lizard", ["dpath_1", "orig_7"]) and C.is_dmid_query("lizard", ["dpath_1", "orig_7~v5"])
    assert not C.is_dmid_query("lizard", ["dpath_1", "consep_2", "orig_x", "orig_1~v8", "xorig_1", "orig_1~v"])
    assert not C.is_dmid_query("lizard", [])


@pytest.mark.parametrize("how", ["relabelled_dihedral", "mixed"])
def test_builder_crop_match_refuses_a_relabelled_dihedral_or_mixed_dmid_query(stamped, monkeypatch, how):
    from data_engine.decontam import build_reference_hashes as BR
    s = stamped
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda *a, **k: pytest.fail("downloaded"))
    C.APPROVAL_RECORD.unlink()                                                    # no decision record
    C.query(s["raw"], s["state"], workers=1, entry=s["entry"])
    C.query_dihedral(s["raw"], s["state"], workers=1, entry=s["entry"])
    z = np.load(s["state"] / C.QUERY_D, allow_pickle=False)
    names = [str(n) for n in z["names"]]
    if how == "mixed":                                                            # one DMID-ESD name among others
        names = [n if k == 0 else n.replace("orig_", "dpath_") for k, n in enumerate(names)]
    q = s["tmp"] / f"{how}.npz"
    np.savez(q, **{**{k: z[k] for k in z.files}, "entry": np.asarray("lizard"), "names": np.asarray(names)})
    with pytest.raises(ComplianceError, match="DMID-ESD query"):
        BR.crop_match_hf("gmai_test", q, LIZARD_LINE, scratch_root=s["tmp"] / "scratch", workers=1)
    assert not (s["tmp"] / "scratch").exists()


def test_builder_crop_match_runs_a_dmid_query_with_the_users_record(stamped, monkeypatch):
    from data_engine.decontam import build_reference_hashes as BR
    s = stamped
    fake_benchmark(monkeypatch)
    q = _dmid_query(s)
    res = BR.crop_match_hf("gmai_test", q, C.APPROVAL, scratch_root=s["tmp"] / "scratch", workers=1)
    assert res["matched"] == ["orig_2"] and res["images"] == 2                     # the approval holds: it runs
