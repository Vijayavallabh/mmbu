"""Arvaniti TMA adapter (data_engine/adapters/custom/arvaniti.py; registry arvaniti_tma_gleason): the pure helpers, the
mask encodings, the tile rules, the pairing from the member list, a synthetic release end to end (a training pattern
spot, a benign spot, an unlabelled spot and a listed validation spot that is never opened) and the registry entry's
pins (refs, hosts, TMA roles, labels, ledger row). Synthetic fixtures only: no file of the release is read."""
import copy
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, check_record
from data_engine.adapters.custom import arvaniti as m
from data_engine.registry.ledger import DATASETS, _hosts, load_ledger, terms_hash

E = yaml.safe_load((DATASETS / "arvaniti_tma_gleason.yaml").read_text())
A = E["adapter_args"]
RX = A["spot_regex"]
VALUES = {int(k): v for k, v in A["mask_values"].items()}
COLOURS = {int(k): tuple(v) for k, v in A["mask_colors"].items()}
NATIVES = {lab["native"] for lab in E["labels"]}
PALETTE = [c for i in sorted(COLOURS) for c in COLOURS[i]]


# ---- helpers -------------------------------------------------------------------------------------------------------
def test_spot_of_and_split_of():
    assert m.spot_of("Gleason_masks_train/mask_ZT111_4_A_1_12.png", RX) == ("ZT111_4_A_1_12", "ZT111")
    assert m.spot_of("ZT199_1_B/ZT199_1_B_10_3.jpg", RX) == ("ZT199_1_B_10_3", "ZT199")
    assert m.spot_of("ZT76_39_A_2_2.jpg", RX) == ("ZT76_39_A_2_2", "ZT76")
    for bad in ("readme.txt", "ZT111_4_A.tar.gz", "mask_ZT111.png", "Gleason_masks_train/", "ZT111_4_A_1.png"):
        assert m.spot_of(bad, RX) is None, bad
    assert m.spot_of("x/ZT111_4_A_1_1.jpg", r"(?P<spot>ZT\d+_\d+)") is None        # a regex without the 'tma' group
    assert [m.split_of(t, A) for t in ("ZT111", "ZT199", "ZT204", "ZT76", "ZT80", "ZT999")] == \
        ["train", "train", "train", "val", "test", "unknown"]


def test_grid_partitions_an_axis():
    assert m.grid(1550, 1024, 1280) == [(0, 775), (775, 775)]                      # a 3,100 px spot after scale 2
    assert m.grid(500, 1024, 1280) == [(0, 500)] and m.grid(1500, 1024, 1280) == [(110, 1280)]
    assert m.grid(0, 1024, 1280) == []


IDX = np.array([[0, 1, 2, 3, 4], [4, 3, 2, 1, 0], [0, 0, 1, 1, 2], [3, 3, 4, 4, 0]], np.uint8)


def _p(arr: np.ndarray, palette=PALETTE) -> Image.Image:
    im = Image.fromarray(arr.astype(np.uint8))
    im.putpalette(palette)
    return im


def test_decode_mask_index_palette_and_colour_encodings():
    assert m.decode_mask(Image.fromarray(IDX), VALUES, COLOURS, 80).tolist() == IDX.tolist()            # mode L
    assert m.decode_mask(Image.fromarray(IDX.astype(np.int32)), VALUES, COLOURS, 80).tolist() == IDX.tolist()   # I
    assert m.decode_mask(_p(IDX), VALUES, COLOURS, 80).tolist() == IDX.tolist()                          # mode P
    rgb = np.array([[COLOURS[v] for v in row] for row in IDX], np.uint8)
    assert m.decode_mask(Image.fromarray(rgb), VALUES, COLOURS, 80).tolist() == IDX.tolist()             # exact RGB
    noisy = np.clip(rgb.astype(int) + np.where(rgb > 127, -12, 12), 0, 255).astype(np.uint8)
    assert m.decode_mask(Image.fromarray(noisy), VALUES, COLOURS, 80).tolist() == IDX.tolist()           # within tol
    rgba = np.dstack([rgb, np.full(IDX.shape, 255, np.uint8)])
    assert m.decode_mask(Image.fromarray(rgba), VALUES, COLOURS, 80).tolist() == IDX.tolist()


def test_decode_mask_refuses_other_encodings():
    swapped = list(PALETTE)
    swapped[3:6], swapped[6:9] = PALETTE[6:9], PALETTE[3:6]                         # index 1 yellow, index 2 blue
    with pytest.raises(AdapterError, match="not its own"):
        m.decode_mask(_p(IDX, swapped), VALUES, COLOURS, 80)
    with pytest.raises(AdapterError, match="no colour for index"):
        m.decode_mask(_p(IDX, PALETTE[:9]), VALUES, COLOURS, 80)                  # the palette stops at index 2
    with pytest.raises(AdapterError, match=r"mask values \[7\]"):
        m.decode_mask(Image.fromarray(np.where(IDX == 4, 7, IDX).astype(np.uint8)), VALUES, COLOURS, 80)
    grey = np.full((4, 5, 3), 128, np.uint8)
    with pytest.raises(AdapterError, match="farther than 80"):
        m.decode_mask(Image.fromarray(grey), VALUES, COLOURS, 80)
    with pytest.raises(AdapterError, match="unexpected mask mode F"):
        m.decode_mask(Image.fromarray(IDX.astype(np.float32)), VALUES, COLOURS, 80)


P = m._params({"min_region_area": 16, "tile_label_purity": 0.9, "min_annotated_frac": 0.5, "tissue_gray_max": 220,
               "min_tissue_frac": 0.25}, VALUES)
TISSUE = np.full((32, 32, 3), 150, np.uint8)


def test_tile_fields_pure_pattern_tile_and_specks():
    lm = np.ones((32, 32), np.int64)
    lm[5:8, 5:8] = 3                                     # a 9 px Gleason_5 speck: below min_region_area
    clean, f = m.tile_fields(TISSUE, lm, P, benign_spot=False)
    assert f["labels"] == ["Gleason_3"] and f["mask_labels"] == ["Gleason_3"] and f["mask_values"] == {"1": "Gleason_3"}
    assert clean[6, 6] == 0 and clean[0, 0] == 1 and f["count"] is None and f["boxes"] == []
    assert f["size"] == [32, 32] and f["tissue_frac"] == 1.0


def test_tile_fields_impure_unannotated_benign_and_skipped_tiles():
    lm = np.ones((32, 32), np.int64)
    lm[:, 16:] = 2                                       # 50 / 50: no tile label, two regions
    _, f = m.tile_fields(TISSUE, lm, P, benign_spot=False)
    assert f["labels"] == [] and f["mask_labels"] == ["Gleason_3", "Gleason_4"]
    lm = np.zeros((32, 32), np.int64)
    lm[:10, :10] = 1                                     # 100 of 1,024 tissue px annotated (< min_annotated_frac)
    _, g = m.tile_fields(TISSUE, lm, P, benign_spot=False)
    assert g["labels"] == [] and g["mask_labels"] == ["Gleason_3"]
    clean, b = m.tile_fields(TISSUE, np.zeros((32, 32), np.int64), P, benign_spot=True)
    assert clean is None and b["labels"] == ["Benign"] and b["mask_labels"] == [] and b["mask_values"] is None
    assert m.tile_fields(TISSUE, np.full((32, 32), 4), P, benign_spot=False) is None      # unlabelled only
    assert m.tile_fields(TISSUE, np.zeros((32, 32), np.int64), P, benign_spot=False) is None   # value 0 in a pattern spot
    glass = np.full((32, 32, 3), 240, np.uint8)
    glass[:4] = 150                                      # 12.5% tissue < min_tissue_frac
    assert m.tile_fields(glass, np.ones((32, 32), np.int64), P, benign_spot=False) is None


def test_params_refuse_bad_values():
    with pytest.raises(AdapterError, match="three to Gleason"):
        m._params({}, {0: "Benign", 1: "Gleason_3", 2: "Gleason_4", 3: None, 4: None})
    with pytest.raises(AdapterError, match="one value to 'Benign'"):
        m._params({}, {0: None, 1: "Gleason_3", 2: "Gleason_4", 3: "Gleason_5", 4: None})
    for bad in ({"tile_label_purity": 0.5}, {"min_region_area": 0}, {"min_tissue_frac": 0}, {"scale": 0}):
        with pytest.raises(AdapterError, match="out of range"):
            m._params(bad, VALUES)


# ---- the member list and pairing -------------------------------------------------------------------------------------
MASKS = "Gleason_masks_train.tar.gz"


def _doc(by_archive: dict, complete: bool = True) -> dict:
    into = {a: a.removesuffix(".tar.gz") for a in by_archive}
    return {"complete": complete, "by_archive": by_archive, "into": into}


def test_pair_spots_from_the_list_alone():
    doc = _doc({MASKS: ["Gleason_masks_train/mask_ZT111_4_A_1_1.png", "Gleason_masks_train/mask_ZT199_1_A_2_2.png",
                        "Gleason_masks_train/mask_ZT111_4_A_9_9.png"],
                "ZT111_4_A.tar.gz": ["ZT111_4_A/ZT111_4_A_1_1.jpg", "ZT111_4_A/ZT111_4_A_3_3.jpg"],
                "ZT199_1_A.tar.gz": ["ZT199_1_A_2_2.jpg"]})
    st = Counter()
    pairs = m.pair_spots(doc, A, st)
    assert [p["spot"] for p in pairs] == ["ZT111_4_A_1_1", "ZT199_1_A_2_2"]
    assert pairs[0] == {"spot": "ZT111_4_A_1_1", "tma": "ZT111", "split": "train",
                        "image": "ZT111_4_A/ZT111_4_A/ZT111_4_A_1_1.jpg",
                        "mask": "Gleason_masks_train/Gleason_masks_train/mask_ZT111_4_A_1_1.png"}
    assert pairs[1]["image"] == "ZT199_1_A/ZT199_1_A_2_2.jpg"
    assert st == Counter({"skip:mask_without_image": 1, "skip:image_without_mask": 1})


def test_pair_spots_refuses_ambiguous_spots():
    doc = _doc({MASKS: ["a/mask_ZT111_4_A_1_1.png", "b/mask_ZT111_4_A_1_1.png"], "ZT111_4_A.tar.gz": ["ZT111_4_A_1_1.jpg"]})
    with pytest.raises(AdapterError, match="two members of spot ZT111_4_A_1_1"):
        m.pair_spots(doc, A, Counter())
    rx = r"(?P<tma>ZT\d+)_(?P<spot>\d+_[A-Z]_\d+_\d+)"                     # a spot id without its TMA
    doc = _doc({MASKS: ["mask_ZT111_4_A_1_1.png"], "ZT199_1_A.tar.gz": ["ZT199_4_A_1_1.jpg"]})
    with pytest.raises(AdapterError, match="differs from mask TMA"):
        m.pair_spots(doc, {**A, "spot_regex": rx}, Counter())


# ---- end to end ------------------------------------------------------------------------------------------------------
PATTERN, BENIGN, UNLABELLED, VAL = "ZT111_4_A_1_1", "ZT199_1_A_2_3", "ZT204_6_A_1_2", "ZT76_39_A_1_1"
INTO = {MASKS: "Gleason_masks_train", "ZT111_4_A.tar.gz": "ZT111_4_A", "ZT199_1_A.tar.gz": "ZT199_1_A",
        "ZT204_6_A.tar.gz": "ZT204_6_A", "ZT76_39_A.tar.gz": "ZT76_39_A"}


def _mask_member(spot: str) -> str:
    return f"Gleason_masks_train/mask_{spot}.png"


def _image_member(spot: str) -> str:
    return f"{spot.rsplit('_', 2)[0]}/{spot}.png"


def _save(raw: Path, archive: str, member: str, im: Image.Image | bytes) -> None:
    path = raw / INTO[archive] / member
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(im, bytes):
        path.write_bytes(im)
    else:
        im.save(path)


def _release(tmp: Path) -> tuple[Path, Path]:
    """A synthetic extracted release (64 x 64 px spots; scale 2 and 16 px tiles give 2 x 2 tiles of 16 px) and its
    complete member list."""
    raw = tmp / "raw"
    full = lambda a: np.repeat(np.repeat(a, 2, axis=0), 2, axis=1)       # noqa: E731  (the 0.23 um/px release grid)
    lm = np.full((32, 32), 4, np.uint8)                  # pattern spot at the tile grid
    lm[:16, :16] = 1                                     # tile (0, 0): Gleason_3 ...
    lm[2, 2] = 3                                         # ... with a 1 px Gleason_5 speck
    lm[:16, 16:] = 2                                     # tile (16, 0): Gleason_4
    lm[16:, :8], lm[16:, 8:16] = 1, 3                    # tile (0, 16): Gleason_3 / Gleason_5 half and half
    img = np.full((32, 32, 3), 150, np.uint8)
    img[16:, 16:] = 245                                  # tile (16, 16): glass (skipped)
    _save(raw, MASKS, _mask_member(PATTERN), _p(full(lm)))
    _save(raw, "ZT111_4_A.tar.gz", _image_member(PATTERN), Image.fromarray(full(img)))
    lm = np.zeros((32, 32), np.uint8)                    # benign spot: value 0 on tissue, 4 on glass
    lm[:16, :16] = 4
    img = np.full((32, 32, 3), 160, np.uint8)
    img[:16, :16] = 245
    _save(raw, MASKS, _mask_member(BENIGN), _p(full(lm)))
    _save(raw, "ZT199_1_A.tar.gz", _image_member(BENIGN), Image.fromarray(full(img)))
    _save(raw, MASKS, _mask_member(UNLABELLED), _p(np.full((64, 64), 4, np.uint8)))      # no pattern, no benign value
    _save(raw, "ZT204_6_A.tar.gz", _image_member(UNLABELLED), Image.fromarray(np.full((64, 64, 3), 150, np.uint8)))
    _save(raw, MASKS, _mask_member(VAL), b"not a png: a validation mask is never opened")
    _save(raw, "ZT76_39_A.tar.gz", _image_member(VAL), b"not a png either")
    _save(raw, "ZT111_4_A.tar.gz", _image_member("ZT111_4_A_3_3"), Image.fromarray(np.zeros((64, 64, 3), np.uint8)))
    by = {MASKS: sorted(_mask_member(s) for s in (PATTERN, BENIGN, UNLABELLED, VAL, "ZT111_4_A_9_9")),
          "ZT111_4_A.tar.gz": sorted([_image_member(PATTERN), _image_member("ZT111_4_A_3_3")]),
          "ZT199_1_A.tar.gz": [_image_member(BENIGN)], "ZT204_6_A.tar.gz": [_image_member(UNLABELLED)],
          "ZT76_39_A.tar.gz": [_image_member(VAL)]}        # never listed by the real builder: the guard below is tested
    lists = tmp / "lists"
    (lists / "fetch_lists").mkdir(parents=True)
    (lists / A["members_list"]).write_text(json.dumps({"complete": True, "by_archive": by, "into": INTO}))
    return raw, lists


def _ctx(raw: Path, **over) -> Context:
    args = {**copy.deepcopy(A), "tile": {"size": 16, "max_side": 20}, "min_region_area": 16, "workers": 1,
            "expected_spots": None, **over}      # the release count (Table 1) does not hold for the synthetic spots
    return Context(E, raw, raw.parent / "work", args, Counter())


@pytest.fixture
def release(tmp_path, monkeypatch):
    raw, lists = _release(tmp_path)
    monkeypatch.setattr(m, "LIST_ROOT", lists)
    opened = []
    real_open = Image.open

    def spy(fp, *a, **k):
        opened.append(str(fp))
        return real_open(fp, *a, **k)
    monkeypatch.setattr(Image, "open", spy)
    return raw, lists, opened


def test_iter_records_end_to_end(release):
    raw, _, opened = release
    ctx = _ctx(raw)
    recs = list(m.iter_records(ctx))
    assert not [p for p in opened if "ZT76" in p]                               # the validation spot is never opened
    st = ctx.stats
    assert st["skipped_split:val"] == 1 and st["skip:image_without_mask"] == 1 and st["skip:mask_without_image"] == 1
    assert st["spots_pattern"] == 1 and st["spots_benign"] == 1 and st["skip:spot_unlabelled"] == 1
    assert st["tiles_written"] == 6 and st["skip:tile_without_label_or_region"] == 2
    assert all(check_record(r, NATIVES) == [] for r in recs)
    by_rel = {r["relpath"].split("/")[-1]: r for r in recs}
    assert sorted(by_rel) == sorted([f"{PATTERN}.png#x0_y0", f"{PATTERN}.png#x16_y0", f"{PATTERN}.png#x0_y16",
                                     f"{BENIGN}.png#x16_y0", f"{BENIGN}.png#x0_y16", f"{BENIGN}.png#x16_y16"])
    a, b, c = (by_rel[f"{PATTERN}.png#{k}"] for k in ("x0_y0", "x16_y0", "x0_y16"))
    assert a["labels"] == ["Gleason_3"] and a["mask_labels"] == ["Gleason_3"] and a["mask_values"] == {"1": "Gleason_3"}
    assert b["labels"] == ["Gleason_4"] and b["mask_labels"] == ["Gleason_4"]
    assert c["labels"] == [] and c["mask_labels"] == ["Gleason_3", "Gleason_5"]
    assert a["relpath"] == f"ZT111_4_A/ZT111_4_A/{PATTERN}.png#x0_y0" and a["official_split"] == "train"
    lm = np.asarray(Image.open(a["mask"]))
    assert lm.shape == (16, 16) and set(np.unique(lm).tolist()) == {0, 1} and lm[2, 2] == 0  # the speck is gone
    assert np.asarray(Image.open(c["mask"]))[0].tolist() == [1] * 8 + [3] * 8
    for r in recs:
        with Image.open(r["image"]) as im:
            assert im.size == (16, 16) and im.mode == "RGB"
        assert r["count"] is None and r["boxes"] == [] and r["size"] == [16, 16]
    for spot in (PATTERN, BENIGN):                                              # one group and one side per spot
        mine, g = [r for r in recs if spot in r["relpath"]], m.holdout_group(spot, spot[:5], A["holdout_unit"])
        assert mine and {r["group"] for r in mine} == {g} and {r["split"] for r in mine} == {ctx.assign(g)}
    benign = [r for r in recs if BENIGN in r["relpath"]]
    assert all(r["labels"] == ["Benign"] and r["mask"] is None and r["mask_values"] is None and r["mask_labels"] == []
               for r in benign)
    again = _ctx(raw)
    assert [r["relpath"] for r in m.iter_records(again)] == [r["relpath"] for r in recs]
    assert again.stats["spot_cache_hits"] == 3                                  # per-spot caches reused


def test_iter_records_refusals(release, monkeypatch):
    raw, lists, _ = release
    with pytest.raises(AdapterError, match="differ from adapter_args.expected_spots"):
        list(m.iter_records(_ctx(raw, expected_spots={"ZT111": 227, "ZT199": 176, "ZT204": 105})))
    assert list(m.iter_records(_ctx(raw, expected_spots={"ZT111": 1, "ZT199": 1, "ZT204": 1})))
    with pytest.raises(AdapterError, match="cover exactly the registry natives"):
        list(m.iter_records(_ctx(raw, mask_values={"0": "Benign", "1": "Gleason_3", "2": "Gleason_4", "3": None, "4": None})))
    with pytest.raises(AdapterError, match="mask_colors must give"):
        list(m.iter_records(_ctx(raw, mask_colors={"0": [0, 255, 0]})))
    path = lists / A["members_list"]
    doc = json.loads(path.read_text())
    path.write_text(json.dumps({**doc, "complete": False}))
    with pytest.raises(AdapterError, match="not complete"):
        list(m.iter_records(_ctx(raw)))
    path.write_text(json.dumps({**doc, "into": {MASKS: "Gleason_masks_train"}}))
    with pytest.raises(AdapterError, match="extraction folder"):
        list(m.iter_records(_ctx(raw)))
    path.write_text(json.dumps(doc))
    (raw / "ZT199_1_A" / _image_member(BENIGN)).unlink()
    with pytest.raises(AdapterError, match="not on disk"):
        list(m.iter_records(_ctx(raw)))
    path.unlink()
    with pytest.raises(AdapterError, match="does not exist yet"):
        list(m.iter_records(_ctx(raw)))


def test_iter_records_refuses_a_size_mismatch(release):
    raw, _, _ = release
    Image.fromarray(np.full((62, 64, 3), 150, np.uint8)).save(raw / "ZT111_4_A" / _image_member(PATTERN))
    with pytest.raises(AdapterError, match="differs from its mask"):
        list(m.iter_records(_ctx(raw)))


# ---- the registry entry ----------------------------------------------------------------------------------------------
REFS = [  # Harvard Dataverse native API, doi:10.7910/DVN/OCYCMP version 1.0 (read 2026-12-21): file id, name, bytes, md5
    (3201636, "Gleason_masks_train.tar.gz", 15967776, "c9ed32bd2750417c445e7698ab9a634f"),
    (3201629, "ZT111_4_A.tar.gz", 107348171, "ca85a15a2d4d4a8dac939412bb55316b"),
    (3201630, "ZT111_4_B.tar.gz", 103611989, "cadb2b38804abe116825d69c23a6a464"),
    (3201631, "ZT111_4_C.tar.gz", 112979012, "5bda5b1ae54a2df8e9b4d42c9fa85c7a"),
    (3201632, "ZT199_1_A.tar.gz", 336104776, "254ff137fa9fd3219ec05ac2c5fc9b78"),
    (3201633, "ZT199_1_B.tar.gz", 298373085, "597a9121162418ad4be7b8c878ce1639"),
    (3201634, "ZT204_6_A.tar.gz", 180590931, "7e0fe57dedfb26408d2fb96d72103a83"),
    (3201635, "ZT204_6_B.tar.gz", 173494695, "945b2b9079dd1333caccbd4ca17c41e1")]


def test_registry_refs_are_the_eight_training_files():
    refs = E["source"]["download"]
    got = [(int(r["ref"].rsplit("/", 1)[1]), r["filename"], r["bytes"], r["md5"]) for r in refs]
    assert got == REFS and sum(r[2] for r in REFS) == 1_328_470_435
    assert all(r["method"] == "http" and r["ref"] == f"https://dataverse.harvard.edu/api/access/datafile/{i}"
               for r, (i, *_) in zip(refs, REFS))
    names = " ".join(r["filename"] for r in refs)
    assert not any(k in names for k in ("ZT76", "ZT80", "test", "pathologist"))     # evaluation files are never refs
    assert _hosts(E) == ["dataverse.harvard.edu", "doi.org"] and E["source"]["download_group"] == "arvaniti"
    assert sorted(refs, key=lambda r: float(r["size_gb"]))[0]["filename"] == MASKS    # the downloader takes it first


def test_registry_entry_split_labels_and_licence():
    assert (A["train_tmas"], A["val_tmas"], A["test_tmas"]) == (["ZT111", "ZT199", "ZT204"], ["ZT76"], ["ZT80"])
    assert E["split"]["use"] == ["train"] and E["split"]["group_key"] == "patient_id" and A["holdout_frac"] == 0.08
    assert E.get("role", "train") == "train" and E["mmbu_source_risk"] == "possible_source"
    assert A["members_list"] == "fetch_lists/arvaniti_members.json" and E["adapter"] == "custom"
    assert NATIVES == {"Benign", "Gleason_3", "Gleason_4", "Gleason_5"}
    assert A["mask_values"] == {"0": "Benign", "1": "Gleason_3", "2": "Gleason_4", "3": "Gleason_5", "4": None}
    assert A["mask_colors"] == {"0": [0, 255, 0], "1": [0, 0, 255], "2": [255, 255, 0], "3": [255, 0, 0],
                                "4": [255, 255, 255]}                   # green, blue, yellow, red, white (record text)
    assert {t["type"] for t in E["tasks"]} == {"ungrounded_classification", "grounded_mask"}    # no counting (E8)
    lic = E["license"]
    assert lic["tier"] == "A" and lic["terms"].startswith("CC0 1.0") and lic["permission"] is None
    assert lic["url"] == "https://creativecommons.org/publicdomain/zero/1.0/"
    for quote in ("TMA 80 contains the highest number of cases and was chosen as the test cohort",
                  "Tissue Microarrays 111, 199, 204 were used as training set, TMA 76 as validation set and"):
        assert quote in " ".join(lic["evidence"].split())                       # the TMA roles, quoted (READY)


def test_ledger_row_matches_the_entry():
    row = load_ledger()["arvaniti_tma_gleason"]
    assert row["terms_hash"] == terms_hash(E) and row["tier"] == "A"
    assert row["status"] in ("pending", "approved")                             # agents never stamp
    if row["status"] == "pending":
        assert row["approved_by"] == "" and row["approved_date"] == ""


def test_v8_rule_scale_is_recorded_with_its_reason():
    """READY 9: the coordinator's 0.5 (a TMA's look can predict the class: all benign training spots are in TMA 199)."""
    notes = " ".join(yaml.safe_load((DATASETS / "arvaniti_tma_gleason.yaml").read_text())["notes"].split())
    assert "the v8-rule scale is 0.5" in notes and "all 61 benign training spots are in TMA 199" in notes


def test_holdout_group_units():
    """TMA 199 holds several cores per patient in adjacent rows (split.notes): no row pair is ever divided."""
    u = A["holdout_unit"]
    assert u == {"ZT111": "spot", "ZT199": "row_pair", "ZT204": "column"} and set(u) == set(A["train_tmas"])
    g = lambda s: m.holdout_group(s, s[:5], u)                                                   # noqa: E731
    assert g("ZT111_4_A_1_12") == "ZT111_4_A_1_12"
    assert g("ZT199_1_A_1_1") == g("ZT199_1_A_2_14") == "ZT199_1_A_rows1-2" and g("ZT199_1_B_8_3") == "ZT199_1_B_rows7-8"
    assert g("ZT199_1_A_2_1") != g("ZT199_1_A_3_1") and g("ZT199_1_A_1_1") != g("ZT199_1_B_1_1")
    assert g("ZT204_6_A_1_5") == g("ZT204_6_B_8_5") == "ZT204_6_col5" != g("ZT204_6_A_1_6")
    for bad in (("ZT199_1_A", "ZT199", u), ("ZT199_1_A_0_1", "ZT199", u), ("ZT199_1_A_1_1", "ZT199", {}),
                ("ZT199_1_A_1_1", "ZT199", {"ZT199": "patient"})):
        with pytest.raises(AdapterError):
            m.holdout_group(*bad)


def test_member_list_is_complete_and_training_only():
    """The committed list: Table 1's 508 training spots, no validation or test name, 133 ZT76 masks left out."""
    doc = json.loads((Path(m.__file__).parents[2] / A["members_list"]).read_text())
    names = [n for v in doc["by_archive"].values() for n in v]
    assert doc["complete"] and len(names) == len(set(names)) == doc["n_members"] == 1016
    assert not [n for n in names if "ZT76" in n or "ZT80" in n] and doc["left_out_counts"] == {"val:ZT76": 133}
    pairs = m.pair_spots(doc, A, Counter())
    assert Counter(p["tma"] for p in pairs) == A["expected_spots"] == {"ZT111": 227, "ZT199": 176, "ZT204": 105}
