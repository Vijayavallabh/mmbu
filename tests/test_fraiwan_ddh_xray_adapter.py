"""fraiwan_ddh_xray adapter on a synthetic release: near-duplicate groups, a cluster under two labels is dropped, count guard."""
import copy

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.registry.ledger import DATASETS

ENTRY = yaml.safe_load((DATASETS / "fraiwan_ddh_xray.yaml").read_text())


def _img(seed):
    a = np.random.default_rng(seed).integers(0, 255, (12, 12), dtype=np.uint8)
    return Image.fromarray(a).resize((96, 96), Image.BICUBIC)


@pytest.fixture
def release(tmp_path):
    root = tmp_path / "raw" / ENTRY["adapter_args"]["root"]
    for rel, seed, q in [("DDH/a.jpg", 1, 95), ("DDH/b.jpg", 1, 70), ("DDH/c.jpeg", 2, 95), ("DDH/x.jpg", 5, 95),
                         ("Normal/d.jpg", 3, 95), ("Normal/x.jpg", 5, 80)]:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        _img(seed).save(p, format="JPEG", quality=q)
    e = copy.deepcopy(ENTRY)
    e["adapter_args"]["expected_counts"] = {"DDH": 4, "Normal": 2}
    e["adapter_args"]["extra_links"] = []
    return e, tmp_path / "raw"


def test_groups_and_conflicts(release):
    entry, raw = release
    recs = {r["relpath"].split("331/")[1]: r for r in iter_dataset(entry, raw, source="raw")}
    assert set(recs) == {"DDH/a.jpg", "DDH/b.jpg", "DDH/c.jpeg", "Normal/d.jpg"}      # x.jpg occurs under both labels
    assert recs["DDH/a.jpg"]["group"] == recs["DDH/b.jpg"]["group"]
    assert len({r["group"] for r in recs.values()}) == 3
    assert recs["Normal/d.jpg"]["labels"] == ["Normal"]


def test_extra_links(release):
    entry, raw = release
    entry["adapter_args"]["extra_links"] = [["DDH/a.jpg", "DDH/c.jpeg"]]
    assert len({r["group"] for r in iter_dataset(entry, raw, source="raw")}) == 2
    entry["adapter_args"]["extra_links"] = [["DDH/a.jpg", "DDH/missing.jpg"]]
    with pytest.raises(AdapterError):
        list(iter_dataset(entry, raw, source="raw"))


def test_count_guard(release):
    entry, raw = release
    entry["adapter_args"]["expected_counts"]["DDH"] = 5
    with pytest.raises(AdapterError):
        list(iter_dataset(entry, raw, source="raw"))
