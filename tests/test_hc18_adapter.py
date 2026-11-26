"""HC18 adapter: the least-squares ellipse fit (centre, axes, perimeter), the ring -> head mask rule (equal to hole filling
on a closed ring, still filled when the ring leaves the frame), the circumference cross-check against the CSV,
examination groups and layout guards on a synthetic training set, and the registry entry."""
import copy
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image, ImageDraw
from scipy import ndimage

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import hc18 as m
from data_engine.registry.ledger import DATASETS

E = yaml.safe_load((DATASETS / "hc18_fetal_head.yaml").read_text())


def ring(w: int, h: int, box: tuple[float, float, float, float], width: int = 2) -> np.ndarray:
    im = Image.new("L", (w, h), 0)
    ImageDraw.Draw(im).ellipse(box, outline=255, width=width)
    return np.asarray(im) > 127


def test_fit_recovers_the_ellipse():
    r = ring(200, 140, (40, 30, 160, 110))                  # centre (100, 70), outer semi-axes 60 x 40
    q = m.fit_conic(*[a.astype(float) for a in np.nonzero(r)[::-1]])
    cx, cy, a, b = m.conic_axes(q)
    assert abs(cx - 100) < 0.6 and abs(cy - 70) < 0.6 and abs(a - 59.5) < 1.0 and abs(b - 39.5) < 1.0
    assert abs(m.ellipse_perimeter(60, 60) - 2 * np.pi * 60) < 1e-6
    mask, per = m.head_mask(r)
    filled = ndimage.binary_fill_holes(r)
    assert (mask & filled).sum() / (mask | filled).sum() > 0.99 and abs(per - m.ellipse_perimeter(a, b)) < 1e-9


def test_ring_cut_by_the_frame_is_still_filled():
    r = ring(200, 100, (40, 30, 160, 130))                  # the lower part of the ellipse lies outside the frame
    assert not (ndimage.binary_fill_holes(r) & ~r).any()    # hole filling finds no interior
    mask, _ = m.head_mask(r)
    assert 0.25 < mask.mean() < 0.4 and mask[90, 100] and not mask[5, 5]


def _write(raw: Path, stem: str, box, size=(200, 140)) -> float:
    root = raw / "training_set"
    root.mkdir(parents=True, exist_ok=True)
    img = np.random.default_rng(len(stem) + int(stem[:3])).integers(0, 255, size[::-1], dtype=np.uint8)
    Image.fromarray(img).save(root / f"{stem}.png")
    Image.fromarray(ring(*size, box).astype(np.uint8) * 255).save(root / f"{stem}_Annotation.png")
    a, b = (box[2] - box[0]) / 2 - 0.5, (box[3] - box[1]) / 2 - 0.5   # centre line of the 2 px ring
    return m.ellipse_perimeter(a, b)


def make_raw(tmp: Path, hc_scale: float = 1.0) -> Path:
    raw = tmp / "raw"
    rows = ["filename,pixel size(mm),head circumference (mm)"]
    for stem, box in (("000_HC", (40, 30, 160, 110)), ("000_2HC", (50, 20, 150, 120)), ("001_HC", (60, 40, 140, 100))):
        per = _write(raw, stem, box)
        rows.append(f"{stem}.png,0.1,{per * 0.1 * hc_scale:.4f}")
    (raw / "_downloads").mkdir(parents=True)
    (raw / "_downloads" / "training_set_pixel_size_and_HC.csv").write_text("\r\n".join(rows) + "\r\n")
    return raw


def _entry(**args) -> dict:
    e = copy.deepcopy(E)
    e["adapter_args"].update({"max_hc_rel_error": 0.02, "expected_counts": {"train_images": 3, "examinations": 2}})
    e["adapter_args"].update(args)
    return e


def test_records_and_examination_groups(tmp_path):
    raw = make_raw(tmp_path)
    st = Counter()
    recs = list(iter_dataset(_entry(), raw, tmp_path / "work", st, source="raw"))
    assert [r["relpath"] for r in recs] == ["training_set/000_2HC.png", "training_set/000_HC.png", "training_set/001_HC.png"]
    assert [r["group"] for r in recs] == ["000", "000", "001"] and {r["official_split"] for r in recs} == {"train"}
    r = recs[1]
    assert r["mask_values"] == {"1": "HC"} and r["mask_labels"] == ["HC"] and r["box_labels"] == ["HC"]
    assert r["boxes"] == [[40.0, 30.0, 121.0, 81.0]] and r["size"] == [200, 140] and r["pixel_size_mm"] == 0.1
    lm = np.asarray(Image.open(r["mask"]))
    assert set(np.unique(lm)) == {0, 1} and lm[70, 100] == 1 and Path(r["mask"]).parent.name == "masks_ellipse_v1"
    assert st["records"] == 3


def test_guards(tmp_path):
    raw = make_raw(tmp_path, hc_scale=1.1)                    # CSV circumferences 10% off the drawn ellipses
    with pytest.raises(AdapterError, match="fitted circumference"):
        list(iter_dataset(_entry(), raw, tmp_path / "work", Counter(), source="raw"))
    raw = make_raw(tmp_path / "b")
    with pytest.raises(AdapterError, match="expected"):
        list(iter_dataset(_entry(expected_counts={"train_images": 999, "examinations": 806}), raw, tmp_path / "w",
                          Counter(), source="raw"))
    (raw / "training_set" / "001_HC_Annotation.png").unlink()
    with pytest.raises(AdapterError, match="partner"):
        list(iter_dataset(_entry(), raw, tmp_path / "w", Counter(), source="raw"))
    (raw / "training_set" / "notes.txt").write_text("x")
    with pytest.raises(AdapterError, match="unexpected file"):
        list(iter_dataset(_entry(), raw, tmp_path / "w", Counter(), source="raw"))


def test_registry_entry():
    assert [lab["native"] for lab in E["labels"]] == ["HC"] and E["labels"][0]["target"] == "fetal head"
    a = E["adapter_args"]
    assert (a["root"], a["label"], a["max_hc_rel_error"]) == ("training_set", "HC", 0.001)
    assert a["expected_counts"] == {"train_images": 999, "examinations": 806} and "group_from" not in a
    assert not str(a["status"]).startswith("PROPOSED")
    assert E["split"]["use"] == ["train"] and E["split"]["group_key"] == "examination"
    refs = [r["filename"] for r in E["source"]["download"]]
    assert refs == ["training_set.zip", "training_set_pixel_size_and_HC.csv"]   # the test files are never refs
