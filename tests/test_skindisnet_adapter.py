"""SkinDisNet adapter on synthetic files (no real data)."""
import csv
import shutil
from collections import Counter

import numpy as np
import pytest
from PIL import Image
from scipy.ndimage import gaussian_filter

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.registry.ledger import load_entries

ROWS = [("Eczema (EC)", "P_1", "EC (1)"), ("Eczema (EC)", "P_1", "EC (2)"), ("Eczema (EC)", "P_2", "EC (3)"),
        ("Eczema (EC)", "P_3", "EC (4)"), ("Eczema (EC)", "P_3", "EC (5)"),
        ("Eczema (EC)", "P_5", "EC (6)"), ("Eczema (EC)", "P_6", "EC (7)"),
        ("Scabies (SC)", "P_4", "SC (1)"), ("Scabies (SC)", "P_4", "SC (2)")]


def photo(seed):
    g = gaussian_filter(np.random.default_rng(seed).normal(size=(300, 300)), 4)
    return Image.fromarray(np.repeat(np.clip(130 + 40 * g / g.std(), 0, 255)[..., None], 3, 2).astype(np.uint8))


def setup(tmp_path, rows=ROWS):
    entry = dict(load_entries()["skindisnet"])
    entry["adapter_args"] = {**entry["adapter_args"], "expected_counts": {"Eczema": 7, "Scabies": 2},
                              "unreliable_patients": [5, 6], "extra_links": []}
    raw = tmp_path / "skindisnet"
    root = raw / "Preprocessed"
    for i, (folder, _, name) in enumerate(ROWS):
        (root / folder).mkdir(parents=True, exist_ok=True)
        photo(i).save(root / folder / f"{name}.jpg", quality=95)
    photo(1).crop((50, 40, 300, 290)).save(root / "Eczema (EC)/EC (3).jpg", quality=80)   # P_2: a crop of EC (2) of P_1
    shutil.copy(root / "Eczema (EC)/EC (5).jpg", root / "Scabies (SC)/SC (1).jpg")        # one photograph, two labels
    with open(raw / "SkinDisNet_Metadata.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Folder_name", "Patient_id", "Image_id", "Age", "Sex", "Leision_location", "Diagnosis"])
        w.writerows([d, p, n, "30", "Male", "Hand", d.rsplit(" (", 1)[0]] for d, p, n in rows)
    return entry, raw


def run(entry, raw):
    stats = Counter()
    return {r["relpath"].split("/")[-1][:-4]: r for r in iter_dataset(entry, raw, None, stats, source="raw")}, stats


def test_groups_and_conflicts(tmp_path):
    recs, stats = run(*setup(tmp_path))
    assert sorted(recs) == ["EC (1)", "EC (2)", "EC (3)", "EC (4)", "EC (6)", "EC (7)", "SC (2)"]
    assert recs["EC (1)"]["group"] == recs["EC (2)"]["group"] == recs["EC (3)"]["group"] == "P_1"
    assert recs["EC (4)"]["group"] == recs["SC (2)"]["group"] == "P_3"       # their patients share a photograph
    assert recs["EC (6)"]["group"] == recs["EC (7)"]["group"] == "P_5"       # unreliable patient numbers: one group
    assert recs["SC (2)"]["labels"] == ["Scabies"] and recs["EC (1)"]["official_split"] == "train"
    assert stats["skip:conflicting_label_cluster"] == 2 and not stats["invalid_records"]


def test_extra_links(tmp_path):
    entry, raw = setup(tmp_path)
    a, b, c = (f"Preprocessed/{x}.jpg" for x in ("Eczema (EC)/EC (1)", "Eczema (EC)/EC (4)", "Scabies (SC)/SC (2)"))
    entry["adapter_args"]["extra_links"] = [[a, b]]
    recs, _ = run(entry, raw)
    assert recs["EC (1)"]["group"] == recs["EC (4)"]["group"] == "P_1"       # joined with the whole patient
    entry["adapter_args"]["extra_links"] = [[b, c]]
    recs, stats = run(entry, raw)
    assert "EC (4)" not in recs and "SC (2)" not in recs and stats["skip:conflicting_label_cluster"] == 4
    entry["adapter_args"]["extra_links"] = [[a, "Preprocessed/Eczema (EC)/EC (99).jpg"]]
    with pytest.raises(AdapterError):
        run(entry, raw)


@pytest.mark.parametrize("breakage", ["missing", "augmented", "wrong_label"])
def test_stops_on_a_changed_release(tmp_path, breakage):
    entry, raw = setup(tmp_path)
    if breakage == "missing":
        (raw / "Preprocessed/Eczema (EC)/EC (1).jpg").unlink()
    elif breakage == "augmented":
        (raw / "Augmented").mkdir()
    else:
        t = raw / "SkinDisNet_Metadata.csv"
        t.write_text(t.read_text().replace("Hand,Scabies", "Hand,Eczema", 1))
    with pytest.raises(AdapterError):
        run(entry, raw)
