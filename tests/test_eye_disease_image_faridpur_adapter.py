"""Faridpur eye disease adapter on synthetic files (no real data)."""
import shutil
from collections import Counter

import numpy as np
import pytest
from PIL import Image
from scipy.ndimage import gaussian_filter

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.registry.ledger import load_entries


def photo(seed):
    g = gaussian_filter(np.random.default_rng(seed).normal(size=(420, 480)), 5)
    g = 130 + 40 * g / g.std()
    return np.repeat(np.clip(g, 40, 255)[..., None], 3, 2).astype(np.uint8)


def setup(tmp_path):
    entry = dict(load_entries()["eye_disease_image_faridpur"])
    entry["adapter_args"] = {**entry["adapter_args"], "expected_counts": {"Glaucoma": 4, "Healthy": 3}}
    raw = tmp_path / "eye_disease_image_faridpur"
    root = raw / "Original Dataset"
    for c in ("Glaucoma", "Healthy"):
        (root / c).mkdir(parents=True)

    def save(name, a):
        Image.fromarray(a).save(root / name, quality=95)
    save("Glaucoma/Glaucoma1.jpg", photo(1)[:400, :460])
    save("Glaucoma/Glaucoma2.jpg", photo(1)[16:416, 16:476])            # the same eye, shifted: one group, both kept
    save("Glaucoma/Glaucoma3.jpg", photo(2)[:400, :460])
    shutil.copy(root / "Glaucoma/Glaucoma3.jpg", root / "Healthy/Healthy1.jpg")      # one file under two classes
    save("Glaucoma/Glaucoma4.jpg", photo(3)[:400, :460])
    save("Healthy/Healthy2.jpg", photo(4)[:400, :460])
    shutil.copy(root / "Healthy/Healthy2.jpg", root / "Healthy/Healthy3.jpg")        # copy inside a class
    return entry, raw


def run(entry, raw):
    stats = Counter()
    return {r["relpath"].split("/")[-1]: r for r in iter_dataset(entry, raw, None, stats, source="raw")}, stats


def test_conflicts_copies_and_groups(tmp_path):
    entry, raw = setup(tmp_path)
    recs, stats = run(entry, raw)
    assert sorted(recs) == ["Glaucoma1.jpg", "Glaucoma2.jpg", "Glaucoma4.jpg", "Healthy2.jpg"]
    assert recs["Glaucoma1.jpg"]["group"] == recs["Glaucoma2.jpg"]["group"] != recs["Glaucoma4.jpg"]["group"]
    assert recs["Healthy2.jpg"]["labels"] == ["Healthy"]
    assert stats["skip:conflicting_label_cluster"] == 2 and stats["skip:duplicate_image"] == 1
    assert run(entry, raw)[0] == recs                                   # from the cached links


def test_wrong_count_raises(tmp_path):
    entry, raw = setup(tmp_path)
    (raw / "Original Dataset/Healthy/Healthy3.jpg").unlink()
    with pytest.raises(AdapterError):
        run(entry, raw)
