"""CATCH adapters: registry entries agree with the module; a synthetic slide (tiled TIFF with uncompressed or Aperio
JPEG 2000 tiles) and SlideRunner database give the expected tumour and tissue patches; the split, subtype and parameter
guards raise. While extraction manifests of the real download exist, their records are checked too."""
import copy
import io
import json
import sqlite3
import struct
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, iter_dataset
from data_engine.adapters.custom import catch as m
from data_engine.fetchers import tiff_subset_bytes

REG = Path(__file__).resolve().parents[1] / "data_engine/registry/datasets"
ENTRIES = {k: yaml.safe_load((REG / f"{k}.yaml").read_text()) for k in ("catch_tumor_subtype", "catch_tissue")}
CLASSES = ["Bone", "Cartilage", "Dermis", "Epidermis", "Subcutis", "Inflamm/Necrosis", "Melanoma", "Plasmacytoma",
           "Mast Cell Tumor", "PNST", "SCC", "Trichoblastoma", "Histiocytoma"]


def _entries(**patch):
    e = copy.deepcopy(ENTRIES)
    e["catch_tumor_subtype"]["adapter_args"].update(
        patch=patch.get("tumor_patch", {"size": 64, "downsample": 2, "min_class_frac": 0.9, "boundary_frac": [0.1, 0.9]}),
        caps={"max_per_slide": 6, "max_boundary_per_slide": 3, "max_overlap": 0.5, "attempts": 200})
    e["catch_tissue"]["adapter_args"].update(
        patch={"size": 32, "downsample": 4, "min_class_frac": 0.9, "min_mask_frac": 0.02},
        caps={"per_class_per_slide": 3, "every_polygon_of": ["Bone", "Cartilage"], "max_overlap": 0.5, "attempts": 60})
    for k in e:
        e[k]["adapter_args"].pop("expected_slides", None)          # the synthetic tree has one training slide
    return e


def _slide_image(w=512, h=512) -> np.ndarray:
    a = np.full((h, w, 3), 240, np.uint8)
    a[:, : w // 2] = (120, 40, 160)          # tumour half
    a[:, w // 2:] = (230, 150, 180)          # dermis half
    a[:20] = (90, 60, 120)                   # epidermis strip
    return a


def _tiff(path: Path, a: np.ndarray, tile=32, j2k=False) -> None:
    bo = "<"
    levels = []
    for ds in (1, 4):
        lv = np.ascontiguousarray(a[::ds, ::ds])
        h, w = lv.shape[:2]
        tiles = []
        for ty in range(0, -(-h // tile) * tile, tile):
            for tx in range(0, -(-w // tile) * tile, tile):
                t = np.full((tile, tile, 3), 255, np.uint8)
                part = lv[ty:ty + tile, tx:tx + tile]
                t[:part.shape[0], :part.shape[1]] = part
                if j2k:
                    buf = io.BytesIO()
                    Image.fromarray(t).save(buf, format="JPEG2000", no_jp2=True, irreversible=False)
                    tiles.append(buf.getvalue())
                else:
                    tiles.append(t.tobytes())
        tags = {256: [4, 1, struct.pack("<I", w), None], 257: [4, 1, struct.pack("<I", h), None],
                258: [3, 3, struct.pack("<3H", 8, 8, 8), None], 259: [3, 1, struct.pack("<H", 33005 if j2k else 1), None],
                262: [3, 1, struct.pack("<H", 2), None], 277: [3, 1, struct.pack("<H", 3), None],
                284: [3, 1, struct.pack("<H", 1), None], 322: [3, 1, struct.pack("<H", tile), None],
                323: [3, 1, struct.pack("<H", tile), None]}
        if ds == 1:
            desc = b"Aperio Image Library | MPP = 0.25|\0"
            tags[270] = [2, len(desc), desc, None]
        levels.append((tags, tiles))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(tiff_subset_bytes(bo, levels))


def _db(path: Path, slides: dict) -> None:
    """slides: {filename: (w, h, [(class name, [(x, y), ...]), ...])}"""
    con = sqlite3.connect(path)
    con.executescript("CREATE TABLE Classes(uid INTEGER PRIMARY KEY, name TEXT, color TEXT);"
                      "CREATE TABLE Slides(uid INTEGER PRIMARY KEY, filename TEXT, width INTEGER, height INTEGER, "
                      "directory TEXT, uuid TEXT, exactImageID TEXT);"
                      "CREATE TABLE Annotations(uid INTEGER PRIMARY KEY, slide INTEGER, guid TEXT, lastModified REAL, "
                      "deleted INTEGER DEFAULT 0, type INTEGER, agreedClass INTEGER, description TEXT);"
                      "CREATE TABLE Annotations_coordinates(uid INTEGER PRIMARY KEY, coordinateX INTEGER, "
                      "coordinateY INTEGER, coordinateZ INTEGER DEFAULT 0, slide INTEGER, annoId INTEGER, orderIdx INTEGER);")
    con.executemany("INSERT INTO Classes(uid, name) VALUES (?, ?)", [(i + 1, n) for i, n in enumerate(CLASSES)])
    aid = 0
    for sid, (fn, (w, h, polys)) in enumerate(slides.items(), start=1):
        con.execute("INSERT INTO Slides(uid, filename, width, height) VALUES (?, ?, ?, ?)", (sid, fn, w, h))
        for name, pts in polys:
            aid += 1
            con.execute("INSERT INTO Annotations(uid, slide, type, agreedClass) VALUES (?, ?, 3, ?)",
                        (aid, sid, CLASSES.index(name) + 1))
            con.executemany("INSERT INTO Annotations_coordinates(coordinateX, coordinateY, slide, annoId, orderIdx) "
                            "VALUES (?, ?, ?, ?, ?)", [(x, y, sid, aid, k) for k, (x, y) in enumerate(pts)])
    con.commit()
    con.close()


POLYS = [("Dermis", [(256, 20), (512, 20), (512, 512), (256, 512)]),
         ("Epidermis", [(0, 0), (512, 0), (512, 20), (0, 20)]),
         ("Histiocytoma", [(0, 20), (256, 20), (256, 512), (0, 512)]),
         ("Subcutis", [(100, 300), (160, 300), (160, 360), (100, 360)])]      # a hole in the tumour (later polygon)


def _raw(tmp_path: Path, j2k=False, extra_split=None) -> Path:
    raw = tmp_path / "catch"
    (raw / "_downloads").mkdir(parents=True)
    rows = ["Slide;Dataset;Scanner", "Histiocytoma_01_1.svs;train;ScanScope v1", "Histiocytoma_02_1.svs;val;AT2",
            "Histiocytoma_03_1.svs;test;AT2"]
    (raw / "_downloads" / "datasets.csv").write_text("\n".join(rows) + "\n")
    _db(raw / "CATCH.sqlite", {"Histiocytoma_01_1.svs": (512, 512, POLYS), "Histiocytoma_03_1.svs": (512, 512, POLYS)})
    _tiff(raw / "_fetch/aspera/batch_001/Histiocytoma/Histiocytoma_01_1.svs", _slide_image(), j2k=j2k)
    return raw


def test_registry_entries_match_module():
    for k, e in ENTRIES.items():
        a = e["adapter_args"]
        assert e["adapter"] == "custom" and e["source"]["download_group"] == "catch" and e["split"]["use"] == ["train"]
        assert m.ENTRY_OF_MODE[a["mode"]] == k
        natives = {lab["native"] for lab in e["labels"]}
        assert {v for v in a["label_values"].values() if v} == natives
        assert set(a["label_values"]) == set(CLASSES)
    t, s = ENTRIES["catch_tumor_subtype"]["adapter_args"], ENTRIES["catch_tissue"]["adapter_args"]
    assert set(t["prefix_subtype"].values()) == {lab["native"] for lab in ENTRIES["catch_tumor_subtype"]["labels"]}
    assert set(s["mask_values"].values()) == {lab["native"] for lab in ENTRIES["catch_tissue"]["labels"]}
    assert m.params_hash(m._params(ENTRIES))                         # both entries carry the extraction parameters


@pytest.mark.parametrize("j2k", [False, True])
def test_reader_regions(tmp_path, j2k):
    a = _slide_image()
    p = tmp_path / "s.svs"
    _tiff(p, a, j2k=j2k)
    t = m.TiledTiff(p)
    assert (t.w0, t.h0, t.mpp) == (512, 512, 0.25) and [lv["ds"] for lv in t.levels] == [1.0, 4.0]
    r = t.region(0, 100, 10, 64, 64)
    assert np.abs(r.astype(int) - a[10:74, 100:164].astype(int)).mean() < (1.0 if not j2k else 2.0)
    r = t.region(0, 480, 480, 64, 64)                                 # beyond the border: white
    assert (r[40:, 40:] == 255).all()
    assert t.level_for(4) == 1 and t.level_for(3) == 0
    t.close()


def test_extract_and_records(tmp_path):
    raw = _raw(tmp_path)
    entries = _entries()
    res = m.extract_all(raw, entries, delete=True, workers=1)
    assert res == {"extracted": 1, "errors": {}}
    assert not list((raw / "_fetch").rglob("*.svs"))                  # deleted after extraction
    man = json.loads((raw / "_derived/slides/Histiocytoma_01_1.json").read_text())
    assert man["slide_deleted"] and man["subtype"] == "Histiocytoma" and man["params_hash"] == m.params_hash(m._params(entries))
    cls = [p for p in man["tumor"] if p["kind"] == "class"]
    assert cls and all(p["tumor_frac"] >= 0.9 and p["x"] + p["extent"] <= 512 for p in cls)
    assert all(0.1 <= p["tumor_frac"] <= 0.9 and p["mask"] for p in man["tumor"] if p["kind"] == "boundary")
    assert man["tissue"] and all(set(p["mask_classes"]) <= {"Dermis", "Epidermis", "Subcutis"} for p in man["tissue"])
    with Image.open(raw / cls[0]["image"]) as im:
        assert im.size == (64, 64)
    for k in ("catch_tumor_subtype", "catch_tissue"):
        e = entries[k]
        stats = Counter()
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("data_engine.registry.ledger.load_entries", lambda: entries)
            recs = list(iter_dataset(e, raw, tmp_path / "w", stats, source="raw"))
        assert recs and {r["group"] for r in recs} == {"Histiocytoma_01"} and {r["official_split"] for r in recs} == {"train"}
        assert stats["skipped_split:val"] == 1 and stats["skipped_split:test"] == 1
        if k == "catch_tumor_subtype":
            assert Counter(r["patch_kind"] for r in recs)["class"] == len(cls)
            assert all(r["labels"] == ["Histiocytoma"] for r in recs if r["patch_kind"] == "class")
            assert all(r["mask_labels"] == ["Histiocytoma"] and not r["labels"] for r in recs if r["patch_kind"] == "boundary")
        else:
            assert all(r["mask_labels"] and set(r["mask_values"].values()) == set(r["mask_labels"]) for r in recs)
            assert any(r["labels"] == ["Dermis"] for r in recs)


def test_guards(tmp_path):
    raw = _raw(tmp_path)
    entries = _entries()
    bad = raw / "_fetch/aspera/batch_001/Histiocytoma/Histiocytoma_03_1.svs"         # an official test slide on disk
    _tiff(bad, _slide_image())
    with pytest.raises(AdapterError, match="only official train"):
        m.extract_all(raw, entries, workers=1)
    bad.unlink()
    m.extract_all(raw, entries, workers=1)
    changed = _entries(tumor_patch={"size": 32, "downsample": 2, "min_class_frac": 0.9, "boundary_frac": [0.1, 0.9]})
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("data_engine.registry.ledger.load_entries", lambda: changed)
        with pytest.raises(AdapterError, match="other parameters"):
            list(iter_dataset(changed["catch_tumor_subtype"], raw, tmp_path / "w", Counter(), source="raw"))
    raw2 = _raw(tmp_path / "b")
    con = sqlite3.connect(raw2 / "CATCH.sqlite")
    con.execute("UPDATE Annotations SET agreedClass = ? WHERE agreedClass = ?", (CLASSES.index("SCC") + 1,
                                                                                 CLASSES.index("Histiocytoma") + 1))
    con.commit()
    con.close()
    res = m.extract_all(raw2, entries, workers=1)
    assert "file name says Histiocytoma" in res["errors"]["Histiocytoma_01_1.svs"]


def test_real_manifests_when_present():
    from data_engine.download import raw_dir
    raw = raw_dir(ENTRIES["catch_tumor_subtype"])
    mans = sorted((raw / "_derived" / "slides").glob("*.json")) if (raw / "_derived" / "slides").exists() else []
    if len(mans) != ENTRIES["catch_tumor_subtype"]["adapter_args"]["expected_slides"]:
        pytest.skip("CATCH extraction manifests not on disk")
    table = m.split_table(raw)
    want = m.params_hash(m._params(ENTRIES))
    for p in mans:
        man = json.loads(p.read_text())
        assert table[man["slide"]] == "train" and man["params_hash"] == want and man.get("slide_deleted")
