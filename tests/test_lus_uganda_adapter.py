"""Uganda lung ultrasound adapter on synthetic files (no real data)."""
import pytest
from PIL import Image

from data_engine.adapters.core import AdapterError
from data_engine.download import _wanted
from data_engine.fetchers import load_config
from data_engine.registry.ledger import load_entries
from tests.test_uidatagb_adapter import make_entry, picture, run

COUNTS = {"covid": 2, "other": 1, "healthy": 1}


@pytest.fixture
def raw(tmp_path):
    raw = tmp_path / "lus_uganda"
    for rel, im in {"top/train/covid/a.png": picture(1), "top/train/covid/b.png": picture(1).transpose(Image.Transpose.FLIP_LEFT_RIGHT),
                    "top/train/other/c.png": picture(2), "top/train/healthy/d.png": picture(2)}.items():
        (raw / rel).parent.mkdir(parents=True, exist_ok=True)
        im.save(raw / rel)
    return raw


def test_train_only_clusters_and_conflicts(raw):
    recs, stats = run(make_entry("lus_uganda_diagnosis", COUNTS), raw)
    assert sorted(recs) == ["top/train/covid/a.png", "top/train/covid/b.png"]
    assert len({r["group"] for r in recs.values()}) == 1 and stats["skip:cluster_label_conflict"] == 2


def test_refuses_other_splits_and_uncalibrated(raw):
    with pytest.raises(AdapterError, match="not calibrated"):
        run(make_entry("lus_uganda_diagnosis", COUNTS, calibrated=False), raw)
    (raw / "top/test/covid").mkdir(parents=True)
    (raw / "top/test/covid/x.png").write_bytes(b"never read")
    with pytest.raises(AdapterError, match="only the official training folder"):
        run(make_entry("lus_uganda_diagnosis", COUNTS), raw)


def test_extraction_rules_keep_only_train():
    assert load_entries()["lus_uganda_diagnosis"]["role"] == "msv_ood"
    ex = load_config()["lus_uganda"]["extract"]["exclude"]
    kept = [n for n in ("top/train/covid/a.png", "top/validation/covid/a.png", "top/test/other/a.png", "test/other/a.png", "Validation/x.png",
                        "val/x.png") if _wanted(n, False, ex, None)]
    assert kept == ["top/train/covid/a.png"]
