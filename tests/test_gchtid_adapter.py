"""GCHTID adapter: tile-name parsing, slide mapping (LYM offsets, boundary joins, filler blocks), the H&E-stain test,
copy selection, the stats cache, and an end-to-end run over a tiny synthetic raw tree."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom import gchtid as m

CLASSES = ["ADI", "DEB", "LYM", "MUC", "MUS", "NOR", "STR", "TUM"]
REAL = {"slide_offsets": {"LYM": [[82, 1], [116, 2], [186, 3]]}, "filler_blocks": {"LYM": [296, 297, 298]}}
REGISTRY = Path(__file__).resolve().parents[1] / "data_engine/registry/datasets/gchtid.yaml"


def test_registry_args_match_the_tested_slide_map():
    """The slide-map tests below use REAL; the registry entry must carry the same operational args."""
    e = yaml.safe_load(REGISTRY.read_text())
    a = e["adapter_args"]
    assert e["adapter"] == "custom" and e["source"]["download_group"] == "gchtid"
    assert {k: a[k] for k in REAL} == REAL
    assert (a["tiles_per_block"], a["expected_per_class"], a["boundary_margin"]) == (13, 3887, 1)
    assert sorted(lab["native"] for lab in e["labels"]) == CLASSES
    g = m.slide_groups({c: -(-a["expected_per_class"] // a["tiles_per_block"]) for c in CLASSES},
                       a["slide_offsets"], a["filler_blocks"], a["boundary_margin"])
    assert len(set(g.values())) == 294


def test_parse_tile():
    assert m.parse_tile("ADI/ADI_12.png") == ("ADI", 12)
    assert m.parse_tile("TUM/TUM_3887.png") == ("TUM", 3887)
    for bad in ("ADI/DEB_1.png", "ADI/ADI_0.png", "ADI/ADI_01.png", "ADI/ADI_1.jpg", "ADI_1.png",
                "ADI/sub/ADI_1.png", "adi/adi_1.png", "ADI/ADI_1.png.bak"):
        with pytest.raises(AdapterError):
            m.parse_tile(bad)


def test_block_and_offset():
    assert [m.block_of(n, 13) for n in (1, 13, 14, 26, 27, 3887)] == [0, 0, 1, 1, 2, 298]
    changes = REAL["slide_offsets"]["LYM"]
    assert [m.offset_at(changes, b) for b in (0, 81, 82, 115, 116, 185, 186, 298)] == [0, 0, 1, 1, 2, 2, 3, 3]
    assert m.offset_at([[186, 3], [82, 1], [116, 2]], 120) == 2          # order of the entries does not matter
    assert m.offset_at([], 5) == 0 and m.offset_at(None, 5) == 0


def test_slide_groups_registry_config():
    g = m.slide_groups({c: 299 for c in CLASSES}, REAL["slide_offsets"], REAL["filler_blocks"], margin=1)
    assert g[("ADI", 0)] == g[("LYM", 0)] == "slide_000" and g[("TUM", 298)] == "slide_298"
    assert g[("LYM", 80)] == g[("STR", 80)] == "slide_080"
    # change at block 82 (offset 0 -> 1): LYM blocks 81 and 82 join slides 81, 82 and 83
    assert {g[(c, b)] for c in ("ADI", "TUM") for b in (81, 82, 83)} == {"slide_081"}
    assert g[("LYM", 81)] == g[("LYM", 82)] == "slide_081"
    assert g[("LYM", 83)] == g[("ADI", 84)] == "slide_084"                # LYM block 83 = slide 84
    # changes at 116 (1 -> 2) and 186 (2 -> 3)
    assert g[("LYM", 115)] == g[("LYM", 116)] == g[("NOR", 117)] == "slide_116"
    assert g[("LYM", 117)] == g[("MUC", 119)] == "slide_119"
    assert g[("LYM", 185)] == g[("LYM", 186)] == g[("DEB", 189)] == "slide_187"
    assert g[("LYM", 295)] == g[("MUS", 298)] == "slide_298"
    assert {g[("LYM", b)] for b in (296, 297, 298)} == {"LYM_filler"}
    assert len(set(g.values())) == 299 - 6 + 1                             # three merged triples + the LYM fillers


def test_slide_groups_without_margin_and_bad_configs():
    g = m.slide_groups({c: 299 for c in CLASSES}, REAL["slide_offsets"], REAL["filler_blocks"], margin=0)
    assert g[("ADI", 82)] == "slide_082" and g[("LYM", 82)] == "slide_083" and len(set(g.values())) == 300
    with pytest.raises(AdapterError, match="outside"):                     # LYM 296-298 would map past slide 298
        m.slide_groups({c: 299 for c in CLASSES}, REAL["slide_offsets"], {}, margin=1)
    with pytest.raises(AdapterError, match="common block count"):
        m.slide_groups({"ADI": 299, "DEB": 298}, {}, {}, margin=1)
    with pytest.raises(AdapterError, match="common block count"):
        m.slide_groups({"LYM": 3}, {"LYM": [[1, 1]]}, {}, margin=1)


def _img(rgb, size=(8, 8)):
    return Image.fromarray(np.full((size[1], size[0], 3), rgb, np.uint8))


def test_stained_fraction():
    assert m.stained_fraction(_img((243, 243, 243)), 15) == 0.0             # glass
    assert m.stained_fraction(_img((120, 120, 120)), 15) == 0.0             # grey streak
    assert m.stained_fraction(_img((230, 150, 200)), 15) == 1.0             # eosin pink
    assert m.stained_fraction(_img((80, 60, 150)), 15) == 1.0               # hematoxylin purple
    assert m.stained_fraction(_img((40, 130, 140)), 15) == 0.0              # teal marker ink (green above red)
    assert m.stained_fraction(_img((30, 60, 170)), 15) == 0.0               # blue marker ink
    half = np.full((8, 8, 3), 243, np.uint8)
    half[:, :4] = (230, 150, 200)
    assert m.stained_fraction(Image.fromarray(half), 15) == 0.5
    rgba = Image.fromarray(np.dstack([np.full((8, 8, 3), (230, 150, 200), np.uint8), np.full((8, 8), 255, np.uint8)]))
    assert m.stained_fraction(rgba, 15) == 1.0


def test_select_copies_keeps_the_lowest_number():
    tiles = [("r/X/X_10.png", "X", 10), ("r/X/X_9.png", "X", 9), ("r/X/X_11.png", "X", 11), ("r/X/X_1.png", "X", 1),
             ("r/X/X_2.png", "X", 2), ("r/Y/Y_2.png", "Y", 2)]
    md5 = {"r/X/X_10.png": "a", "r/X/X_9.png": "a", "r/X/X_11.png": "a", "r/X/X_1.png": "b",
           "r/X/X_2.png": "c", "r/Y/Y_2.png": "c"}
    assert m.select_copies(tiles, md5) == {
        "r/X/X_10.png": "skip:identical_copy", "r/X/X_11.png": "skip:identical_copy",
        "r/X/X_2.png": "skip:identical_copy_conflicting_label", "r/Y/Y_2.png": "skip:identical_copy_conflicting_label"}


ENTRY = {"id": "gchtid_test", "source": {"download_group": "gchtid_test"}, "labels": [{"native": "A"}, {"native": "B"}],
         "split": {"use": ["train", "val"]}}
ARGS = {"root": "all_image", "split_default": "train", "expected_per_class": 6, "tiles_per_block": 2,
        "slide_offsets": {"B": [[1, 1]]}, "filler_blocks": {"B": [2]}, "boundary_margin": 0, "stain_chroma": 15,
        "min_stained_fraction": 0.01}


def _tile(path, rgb, seed):
    rng = np.random.default_rng(seed)
    a = np.clip(np.array(rgb)[None, None, :] + rng.integers(-5, 6, (16, 16, 3)), 0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.dstack([a, np.full((16, 16), 255, np.uint8)])).save(path)      # RGBA like the release


def _raw(tmp_path):
    raw = tmp_path / "raw"
    for c in ("A", "B"):
        for n in range(1, 7):
            _tile(raw / "all_image" / c / f"{c}_{n}.png", (230, 150, 200), seed=100 * ord(c) + n)
    (raw / "all_image/A/A_4.png").write_bytes((raw / "all_image/A/A_3.png").read_bytes())      # byte-identical copy
    _tile(raw / "all_image/A/A_5.png", (243, 243, 243), seed=1)                                 # empty glass
    _tile(raw / "all_image/B/B_2.png", (40, 130, 140), seed=2)                                  # marker ink
    return raw


def _run(raw, tmp_path, args=None):
    ctx = Context(ENTRY, raw, tmp_path / "work", {**ARGS, **(args or {})}, Counter())
    return list(m.iter_records(ctx)), ctx


def test_iter_records_end_to_end(tmp_path):
    raw = _raw(tmp_path)
    recs, ctx = _run(raw, tmp_path)
    by = {r["relpath"]: r for r in recs}
    assert sorted(by) == sorted(f"all_image/{c}/{c}_{n}.png"
                                for c, n in [("A", 1), ("A", 2), ("A", 3), ("A", 6), ("B", 1), ("B", 3), ("B", 4),
                                             ("B", 5), ("B", 6)])
    assert ctx.stats["skip:identical_copy"] == 1 and ctx.stats["skip:no_stained_tissue"] == 2
    assert ctx.stats["filler_tiles_kept_in_train"] == 2
    assert all(r["labels"] == [r["relpath"].split("/")[1]] and r["official_split"] == "train" for r in recs)
    assert all(r["size"] == [16, 16] for r in recs)
    groups = {rel: r["group"] for rel, r in by.items()}
    assert groups["all_image/A/A_1.png"] == groups["all_image/B/B_1.png"] == "slide_000"   # block 0 = slide 0
    assert groups["all_image/A/A_3.png"] == "slide_001"                                     # A block 1 = slide 1
    assert groups["all_image/B/B_3.png"] == groups["all_image/A/A_6.png"] == "slide_002"   # B block 1 = slide 2
    assert groups["all_image/B/B_5.png"] == groups["all_image/B/B_6.png"] == "B_filler"
    for r in recs:
        assert r["split"] == ("train" if r["group"].endswith("_filler") else ctx.assign(r["group"]))
    cache = json.loads((raw / "_derived" / "tile_stats.json").read_text())
    assert cache["version"] == m.STATS_VERSION and len(cache["tiles"]) == 12
    assert cache["tiles"]["all_image/A/A_3.png"]["md5"] == cache["tiles"]["all_image/A/A_4.png"]["md5"]


def test_iter_records_reuses_the_stats_cache(tmp_path, monkeypatch):
    raw = _raw(tmp_path)
    first, _ = _run(raw, tmp_path)
    monkeypatch.setattr(m, "stained_fraction", lambda *a: (_ for _ in ()).throw(AssertionError("recomputed")))
    second, _ = _run(raw, tmp_path)
    assert first == second


def test_tile_stats_cache_invalidation(tmp_path):
    raw = tmp_path / "raw"
    _tile(raw / "a.png", (230, 150, 200), seed=1)
    _tile(raw / "b.png", (243, 243, 243), seed=2)
    first = m.tile_stats(raw, ["a.png", "b.png"], 15)
    assert first["a.png"]["stained"] == 1.0 and first["b.png"]["stained"] == 0.0
    assert first["a.png"]["size"] == [16, 16] and first["a.png"]["bytes"] == (raw / "a.png").stat().st_size
    assert m.tile_stats(raw, ["a.png", "b.png"], 200)["a.png"]["stained"] == 0.0     # other chroma_min: recomputed
    Image.fromarray(np.full((20, 20, 3), (230, 150, 200), np.uint8)).save(raw / "b.png")    # new content, new size
    again = m.tile_stats(raw, ["a.png", "b.png"], 15)
    assert again["b.png"]["stained"] == 1.0 and again["b.png"]["size"] == [20, 20]
    assert again["b.png"]["md5"] != first["b.png"]["md5"] and again["a.png"] == first["a.png"]
    m.tile_stats(raw, ["a.png"], 15)                                                  # a tile left the list
    cache = json.loads((raw / "_derived" / "tile_stats.json").read_text())
    assert set(cache["tiles"]) == {"a.png"} and cache["chroma_min"] == 15


@pytest.mark.parametrize("change", ["missing", "gap", "prefix", "unknown_class"])
def test_iter_records_rejects_unexpected_layouts(tmp_path, change):
    raw = _raw(tmp_path)
    if change == "missing":
        (raw / "all_image/A/A_6.png").unlink()
    elif change == "gap":
        (raw / "all_image/A/A_6.png").rename(raw / "all_image/A/A_7.png")
    elif change == "prefix":
        (raw / "all_image/A/A_6.png").rename(raw / "all_image/A/B_6.png")
    else:
        _tile(raw / "all_image/C/C_1.png", (230, 150, 200), seed=3)
    with pytest.raises(AdapterError):
        _run(raw, tmp_path)
