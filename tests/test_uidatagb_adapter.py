"""UIdataGB adapter and its rotation/flip-aware links on synthetic files (no real data)."""
from collections import Counter

import numpy as np
import pytest
from PIL import Image, ImageFilter

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.registry.ledger import load_entries


def picture(seed):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, (160, 200), np.uint8)).filter(ImageFilter.GaussianBlur(5)).convert("RGB")


def make_entry(eid, counts, calibrated=True):
    entry = dict(load_entries()[eid])
    entry["labels"] = [lab for lab in entry["labels"] if lab["native"] in counts]
    entry["adapter_args"] = {**entry["adapter_args"], "near_dup_calibrated": calibrated, "expected_counts": counts}
    return entry


def run(entry, raw):
    stats = Counter()
    return {r["relpath"]: r for r in iter_dataset(entry, raw, None, stats, source="raw")}, stats


A, B = "1Gallstones", "8Carcinoma"


@pytest.fixture
def raw(tmp_path):
    raw = tmp_path / "uidatagb"
    files = {f"{A}/{A}/a1 (1).jpg": picture(1), f"{A}/{A}/a1 (2).jpg": picture(1).transpose(Image.Transpose.ROTATE_90),
             f"{A}/{A}/a1 (3).jpg": picture(1).transpose(Image.Transpose.FLIP_LEFT_RIGHT),
             f"{A}/{A}/a1 (4).jpg": picture(2), f"{A}/{A}/a2 (1).jpg": picture(3),        # a2 (1) = b1 (1): two labels
             f"{B}/b1 (1).jpg": picture(3), f"{B}/b1 (2).jpg": picture(4)}
    for rel, im in files.items():
        (raw / rel).parent.mkdir(parents=True, exist_ok=True)
        im.save(raw / rel, quality=95)
    return raw


def test_cap_conflict_and_groups(raw):
    recs, stats = run(make_entry("uidatagb", {A: 5, B: 2}), raw)
    assert sorted(recs) == [f"{A}/{A}/a1 (1).jpg", f"{A}/{A}/a1 (2).jpg", f"{A}/{A}/a1 (4).jpg", f"{B}/b1 (2).jpg"]
    assert stats["skip:cluster_cap"] == 1 and stats["skip:cluster_label_conflict"] == 2
    assert len({r["group"] for p, r in recs.items() if "/a1 " in p}) == 1                  # prefix joins two pictures
    assert recs[f"{B}/b1 (2).jpg"]["labels"] == [B] and not stats["invalid_records"]


def test_refuses_uncalibrated_or_changed_release(raw):
    with pytest.raises(AdapterError, match="not calibrated"):
        run(make_entry("uidatagb", {A: 5, B: 2}, calibrated=False), raw)
    with pytest.raises(AdapterError, match="images per class"):
        run(make_entry("uidatagb", {A: 6, B: 2}), raw)
    (raw / "other").mkdir()
    with pytest.raises(AdapterError, match="class folders"):
        run(make_entry("uidatagb", {A: 5, B: 2}), raw)
