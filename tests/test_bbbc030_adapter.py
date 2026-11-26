"""BBBC030 adapter: 1-px hand-drawn outlines -> filled cell masks (closed outlines, edge arcs closed by the image frame,
1-2 px gaps closed by dilation, stray marks dropped, touching cells), image/ground-truth pairing guards and the registry
entry."""
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image, ImageDraw

from data_engine.adapters.core import AdapterError, Context, iter_dataset
from data_engine.adapters.custom import bbbc030 as m


def _outline(size, ellipses, gaps=(), dots=()) -> np.ndarray:
    im = Image.new("L", size, 0)
    d = ImageDraw.Draw(im)
    for box in ellipses:
        d.ellipse(box, outline=255, width=1)
    a = np.asarray(im).copy()
    for x0, y0, x1, y1 in gaps:                      # erase part of a line
        a[y0:y1, x0:x1] = 0
    for x, y in dots:
        a[y, x] = 255
    return a > 0


def _disk(size, box) -> np.ndarray:
    im = Image.new("L", size, 0)
    ImageDraw.Draw(im).ellipse(box, fill=1, outline=1)
    return np.asarray(im) > 0


FRAC = 0.4          # region limit for the small synthetic fields (cells are 10-20% of them; the adapter default 0.05 is
                    # for the 1376 x 1032 fields, whose largest cell covers 1.3%)


def test_closed_outline_fills_to_the_disk():
    st = Counter()
    mask, cells = m.contour_regions(_outline((120, 100), [(20, 20, 60, 70)]), FRAC, stats=st)
    disk = _disk((120, 100), (20, 20, 60, 70))
    assert cells == 1 and st["outline_closed"] == 1
    assert (mask ^ disk).sum() <= 0.02 * disk.sum()


def test_gap_is_closed_by_dilation_and_only_up_to_max_gap():
    c = _outline((120, 100), [(20, 20, 60, 70)], gaps=[(38, 18, 41, 23)])      # 3 px gap at the top
    st = Counter()
    mask, cells = m.contour_regions(c, FRAC, max_gap=3, stats=st)
    disk = _disk((120, 100), (20, 20, 60, 70))
    assert cells == 1 and sum(v for k, v in st.items() if k.startswith("outline_gap_closed:")) == 1
    assert (mask ^ disk).sum() <= 0.05 * disk.sum()
    st = Counter()
    mask, cells = m.contour_regions(c, FRAC, max_gap=0, stats=st)
    assert cells == 0 and st["outline_unfilled"] == 1 and mask.sum() == c.sum()     # stays an outline


def test_arc_cut_by_the_image_edge_is_closed_by_the_frame():
    c = _outline((120, 100), [(-30, 30, 30, 80)])     # left half of the cell lies outside the field
    st = Counter()
    mask, cells = m.contour_regions(c, FRAC, stats=st)
    disk = _disk((120, 100), (-30, 30, 30, 80))
    assert cells == 1 and st["outline_closed_by_frame"] == 1
    assert (mask ^ disk).sum() <= 0.05 * disk.sum()


def test_the_gap_between_a_closed_outline_and_the_edge_is_not_a_cell():
    # a closed outline touching the left edge at rows 40 and 60 encloses its interior on its own; the pocket between it
    # and the edge (columns 1-2, rows 42-58) must stay background: the frame is used only for lines that enclose nothing
    im = Image.new("L", (120, 100), 0)
    ImageDraw.Draw(im).polygon([(0, 40), (40, 20), (80, 50), (40, 80), (0, 60), (3, 57), (3, 43)], outline=255)
    st = Counter()
    mask, cells = m.contour_regions(np.asarray(im) > 0, FRAC, stats=st)
    assert cells == 1 and st["outline_closed"] == 1 and st["outline_closed_by_frame"] == 0
    assert mask[50, 40] and not mask[50, 1] and not mask[50, 2]
    # and a closed outline near (not touching) every edge: its corner gaps to the frame are never filled
    big = _outline((100, 100), [(2, 2, 97, 97)])
    mask, cells = m.contour_regions(big, 0.05, stats=Counter())
    assert cells == 0 and not mask[50, 50] and not mask[0, 0] and not mask[1, 1]


def test_touching_cells_stray_marks_and_the_background_limit():
    c = _outline((160, 100), [(20, 20, 60, 60), (59, 20, 99, 60)], dots=[(140, 90)])
    st = Counter()
    mask, cells = m.contour_regions(c, FRAC, stats=st)
    assert cells == 2 and st["stray_component"] == 1 and not mask[90, 140]
    assert mask[40, 40] and mask[40, 80] and not mask[5, 5]
    # an enclosed area larger than max_region_frac is the background beyond a line, not a cell
    st = Counter()
    mask, cells = m.contour_regions(_outline((100, 100), [(10, 10, 90, 90)]), 0.05, stats=st)
    assert cells == 0 and not mask[50, 50] and st["outline_region_too_large"] == 1 and st["outline_unfilled"] == 0


def make_raw(tmp: Path, n: int = 3) -> Path:
    raw = tmp / "raw"
    for k in range(1, n + 1):
        stem = f"cho{k:02d}"
        rng = np.random.default_rng(k)
        img = np.clip(110 + rng.normal(0, 3, (100, 160)), 0, 255).astype(np.uint8)
        (raw / "images").mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.stack([img] * 3, -1)).save(raw / "images" / f"{stem}.png")
        gt = _outline((160, 100), [(20 + 5 * k, 20, 60 + 5 * k, 60), (100, 50, 140, 90)])
        (raw / "ground_truth").mkdir(parents=True, exist_ok=True)
        Image.fromarray((gt * 255).astype(np.uint8)).save(raw / "ground_truth" / f"{stem}.png")
        mac = raw / "__MACOSX" / "images"
        mac.mkdir(parents=True, exist_ok=True)
        (mac / f"._{stem}.png").write_bytes(b"\x00\x05\x16\x07")          # AppleDouble, never read
    return raw


def entry(**args) -> dict:
    a = {"label": "cell", "images_root": "images", "masks_root": "ground_truth", "expected_images": 3,
         "max_region_frac": FRAC, "max_gap": 3, "min_component_px": 10, "group_from": "image"}
    a.update(args)
    return {"id": "bbbc030_cho_dic", "adapter": "custom", "adapter_args": a, "source": {"download_group": "bbbc030"},
            "split": {"official": "none", "use": ["train"]}, "labels": [{"native": "cell"}]}


def test_records(tmp_path):
    raw = make_raw(tmp_path)
    st = Counter()
    recs = list(iter_dataset(entry(), raw, tmp_path / "work", st, source="raw"))
    assert len(recs) == 3 and st["images"] == 3 and st["cell_regions"] == 6
    r = recs[0]
    assert r["relpath"] == "images/cho01.png" and r["official_split"] == "train" and r["group"] == "images/cho01.png"
    assert r["labels"] == r["mask_labels"] == ["cell"] and r["mask_values"] == {"1": "cell"} and r["cells"] == 2
    assert r["size"] == [160, 100] and not r["boxes"] and r["count"] is None
    lm = np.asarray(Image.open(r["mask"]))
    assert lm.shape == (100, 160) and set(np.unique(lm)) == {0, 1} and lm[40, 45] == 1 and lm[5, 5] == 0


@pytest.mark.parametrize("breakage", ["unpaired", "count", "size", "label"])
def test_guards(tmp_path, breakage):
    raw = make_raw(tmp_path)
    e = entry()
    if breakage == "unpaired":
        (raw / "ground_truth" / "cho03.png").unlink()
    elif breakage == "count":
        e = entry(expected_images=60)
    elif breakage == "size":
        Image.new("L", (10, 10), 0).save(raw / "ground_truth" / "cho02.png")
    elif breakage == "label":
        e = entry(label="nucleus")
    with pytest.raises(AdapterError):
        list(iter_dataset(e, raw, tmp_path / "w", Counter(), source="raw"))


def test_registry_entry_agrees_with_the_module():
    from data_engine.registry.ledger import DATASETS
    e = yaml.safe_load((DATASETS / "bbbc030_cho_dic.yaml").read_text())
    a = e["adapter_args"]
    assert e["adapter"] == "custom" and e["source"]["download_group"] == "bbbc030"
    assert [lab["native"] for lab in e["labels"]] == [a["label"]] == ["cell"]
    assert a["expected_images"] == 60 and a["images_root"] == "images" and a["masks_root"] == "ground_truth"
    assert [t["type"] for t in e["tasks"]] == ["grounded_mask"]
    assert e["split"]["official"] == "none" and e["split"]["use"] == ["train"] and a["group_from"] == "image"
    assert not str(a["status"]).startswith("PROPOSED")
    ctx = Context(e, Path("/x"), Path("/x"), a)
    assert ctx.official_split("images/cho01.png") == "train"
