"""IQ-OTH/NCCD lung CT adapter on a synthetic release: labels, near-duplicate groups, conflicting copies, layout guards."""
import copy

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.download import _excluded, _extract_cfg
from data_engine.registry.ledger import DATASETS

ENTRY = yaml.safe_load((DATASETS / "iq_oth_nccd_lung.yaml").read_text())
B, M, N = "Bengin cases", "Malignant cases", "Normal cases"


def _img(path, seed, noise=0):
    rng = np.random.default_rng(seed)
    a = np.asarray(Image.fromarray(rng.integers(0, 256, (8, 8), np.uint8)).resize((128, 128), Image.BICUBIC), np.int16)
    a = np.clip(40 + a // 2 + np.random.default_rng(99).integers(-noise, noise + 1, a.shape), 0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a).save(path, quality=95)


def _release(tmp_path):
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update(expected_counts={B: 2, M: 3, N: 2}, near_dup_tiers=[[0.30, None]])
    root = tmp_path / e["adapter_args"]["root"]
    for f, n, seed, noise in ((B, 1, 1, 0), (B, 2, 2, 0), (M, 1, 3, 0), (M, 2, 3, 3), (M, 3, 4, 0), (N, 1, 5, 0), (N, 2, 2, 0)):
        _img(root / f / f"{f[:-1]} ({n}).jpg", seed, noise)
    return e, root


def test_records_groups_and_conflicts(tmp_path):
    e, _ = _release(tmp_path)
    recs = {r["relpath"].split("/")[-1]: r for r in iter_dataset(e, tmp_path, source="raw")}
    assert sorted(recs) == ["Bengin case (1).jpg", "Malignant case (1).jpg", "Malignant case (2).jpg", "Malignant case (3).jpg",
                            "Normal case (1).jpg"]                      # the image filed as Bengin and Normal is dropped
    assert recs["Bengin case (1).jpg"]["labels"] == [B]
    assert recs["Malignant case (1).jpg"]["group"] == recs["Malignant case (2).jpg"]["group"]
    assert len({r["group"] for r in recs.values()}) == 4


def test_guards(tmp_path):
    e, root = _release(tmp_path)
    (root / "Test cases").mkdir()
    with pytest.raises(AdapterError):
        list(iter_dataset(e, tmp_path, source="raw"))
    (root / "Test cases").rmdir()
    e["adapter_args"]["near_dup_tiers"] = None
    with pytest.raises(AdapterError):
        list(iter_dataset(e, tmp_path, source="raw"))


def test_fetch_rules():
    excl = _extract_cfg("iq_oth_nccd_lung")["exclude"]
    root = ENTRY["adapter_args"]["root"]
    assert _excluded(f"{root}/Test cases/a.jpg", excl) and not _excluded(f"{root}/{B}/Bengin case (1).jpg", excl)
