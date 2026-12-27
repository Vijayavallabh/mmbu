"""Uganda lung ultrasound adapter on synthetic files (no real data)."""
import pytest
from PIL import Image

from data_engine.adapters.core import AdapterError
from data_engine.adapters.custom.lus_uganda import session_links
from data_engine.download import _wanted
from data_engine.fetchers import load_config
from data_engine.registry.ledger import load_entries
from tests.test_uidatagb_adapter import make_entry, picture, run

COUNTS = {"covid": 5, "other": 1, "healthy": 2}
A, B, C, D, E, F, G, H = ("top/train/covid/LT_LAT-10_0_0.png", "top/train/covid/RT_LAT-12_0_0.png", "top/train/covid/RT_POST-12_1_50.png",
                          "top/train/covid/LT_ANT-15_0_0.png", "top/train/covid/LT_POST-15_1_0.png", "top/train/other/LT_ANT-9_0_0.png",
                          "top/train/healthy/1646466936258.png", "top/train/healthy/LT_ANT-20_0_0.png")


def entry(exclude=(), calibrated=True):
    e = make_entry("lus_uganda_diagnosis", COUNTS, calibrated=calibrated)
    e["adapter_args"] = {**e["adapter_args"], "training_exclude": list(exclude)}
    return e


@pytest.fixture
def raw(tmp_path):
    raw = tmp_path / "lus_uganda"
    for rel, im in {A: picture(1), B: picture(1).transpose(Image.Transpose.FLIP_LEFT_RIGHT), C: picture(3), D: picture(4), E: picture(5),
                    F: picture(2), G: picture(2), H: picture(6)}.items():
        (raw / rel).parent.mkdir(parents=True, exist_ok=True)
        im.save(raw / rel)
    return raw


def test_groups_and_conflicts(raw):
    recs, stats = run(entry(), raw)
    assert sorted(recs) == sorted([A, B, C, D, E, H])                                     # F = G: two labels
    assert recs[A]["group"] == recs[B]["group"] == recs[C]["group"]                       # copy A-B, session B-C (110 s)
    assert recs[D]["group"] == recs[E]["group"] != recs[A]["group"] and stats["skip:group_label_conflict"] == 2


def test_session_of_an_evaluation_copy_is_dropped(raw):
    recs, stats = run(entry([D]), raw)
    assert sorted(recs) == sorted([A, B, C, H]) and stats["skip:group_with_eval_copy"] == 2
    with pytest.raises(AdapterError, match="training_exclude names"):
        run(entry(["top/train/covid/missing-1_1_1.png"]), raw)


def test_session_links():
    def pairs(*names):
        return session_links({f"train/{n}": n.split("/")[0] for n in names}, 120)
    assert len(pairs("covid/a-1_0_0.png", "covid/b-1_2_0.png", "covid/c-1_4_1.png")) == 1
    assert not pairs("covid/a-1_0_0.png", "other/b-1_0_1.png")                            # one patient has one label
    assert not pairs("covid/a-1_0_0.png", "covid/image_12-1_0_1.png")                     # two naming styles
    assert len(pairs("covid/1646466936258.png", "covid/1646467843376.png")) == 1          # same date
    with pytest.raises(AdapterError, match="no time"):
        pairs("covid/a.png")


def test_refuses_other_splits_and_uncalibrated(raw):
    with pytest.raises(AdapterError, match="not calibrated"):
        run(entry(calibrated=False), raw)
    (raw / "top/test/covid").mkdir(parents=True)
    (raw / "top/test/covid/x.png").write_bytes(b"never read")
    with pytest.raises(AdapterError, match="only the official training folder"):
        run(entry(), raw)


def test_extraction_rules_keep_only_train():
    assert load_entries()["lus_uganda_diagnosis"]["role"] == "msv_ood"
    ex = load_config()["lus_uganda"]["extract"]["exclude"]
    kept = [n for n in ("top/train/covid/a.png", "top/validation/covid/a.png", "top/test/other/a.png", "test/other/a.png", "Validation/x.png",
                        "val/x.png") if _wanted(n, False, ex, None)]
    assert kept == ["top/train/covid/a.png"]
