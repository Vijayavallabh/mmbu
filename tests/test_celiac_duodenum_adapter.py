"""celiac_duodenum adapter on synthetic files: copies, exam times, conflicting labels, layout check."""
import copy

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.registry.ledger import DATASETS

ENTRY = yaml.safe_load((DATASETS / "celiac_duodenum.yaml").read_text())


def _img(path, seed, when=None, quality=95):
    a = np.random.default_rng(seed).integers(0, 255, (40, 40, 3), dtype=np.uint8)
    im, exif = Image.fromarray(a).resize((96, 80), Image.BICUBIC), Image.Exif()
    if when:
        exif[272], exif[306] = "CAM", when
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, "JPEG", quality=quality, exif=exif)


@pytest.fixture
def release(tmp_path):
    root = tmp_path / "raw" / ENTRY["adapter_args"]["root"]
    _img(root / "normal/n1.jpg", 1)
    _img(root / "normal/n2.jpg", 1)                                     # byte copy of n1
    _img(root / "normal/n3.jpg", 2, quality=80)                         # near-copy of c1: two labels, both dropped
    _img(root / "celiac/c1.jpg", 2)
    _img(root / "celiac/b1.JPG", 3, "2024:01:01 10:00:00")
    _img(root / "celiac/b2.JPG", 4, "2024:01:01 10:00:09")              # same exam as b1
    _img(root / "Doubtful/d1.jpg", 5, "2024:01:02 10:00:00")
    e = copy.deepcopy(ENTRY)
    e["adapter_args"]["expected_counts"] = {"normal": 3, "celiac": 3, "Doubtful": 1}
    return e, tmp_path / "raw", root


def test_records(release):
    entry, raw, _ = release
    recs = {r["relpath"].rsplit("/", 1)[1]: r for r in iter_dataset(entry, raw, source="raw")}
    assert set(recs) == {"n1.jpg", "b1.JPG", "b2.JPG", "d1.jpg"}
    assert recs["n1.jpg"]["labels"] == ["normal"] and recs["d1.jpg"]["labels"] == ["Doubtful"]
    assert recs["b1.JPG"]["group"] == recs["b2.JPG"]["group"] != recs["d1.jpg"]["group"]
    assert {r["official_split"] for r in recs.values()} == {"train"}


def test_layout_drift_raises(release):
    entry, raw, root = release
    _img(root / "normal/n4.jpg", 9)
    with pytest.raises(AdapterError):
        list(iter_dataset(entry, raw, source="raw"))
