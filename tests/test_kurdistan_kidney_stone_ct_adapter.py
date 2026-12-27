"""kurdistan_kidney_stone_ct adapter on a synthetic release: numbers of one examination joined, copies, near copies under
both labels, coloured screen texts and viewer frames dropped, name guards."""
import copy
from collections import Counter

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.registry.ledger import DATASETS

ENTRY = yaml.safe_load((DATASETS / "kurdistan_kidney_stone_ct.yaml").read_text())


def _img(seed, mix=None):
    """A smooth random picture on black (black corners); mix: blend with a second seed for a neighbouring slice."""
    def f(s):
        return np.random.default_rng(s).integers(0, 255, (10, 10)).astype(np.uint8)
    a = f(seed).astype(float) if mix is None else 0.85 * f(seed) + 0.15 * f(mix)
    out = np.zeros((160, 160, 3), dtype=np.uint8)
    out[30:130, 30:130] = np.asarray(Image.fromarray(a.astype(np.uint8)).resize((100, 100), Image.BICUBIC))[..., None]
    return out


def _release(tmp_path, items):
    root = tmp_path / "raw" / ENTRY["adapter_args"]["root"]
    for name, arr in items.items():
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr).save(p, format="PNG")
    e = copy.deepcopy(ENTRY)
    e["adapter_args"]["expected_counts"] = dict(Counter(n.split("/")[0] for n in items))
    return e, tmp_path / "raw"


def test_groups_and_drops(tmp_path):
    text, frame = _img(7), _img(8)
    text[2:8, 2:40] = (40, 80, 160)
    for y in (slice(2, 6), slice(-6, -2)):
        for x in (slice(2, 14), slice(-14, -2)):
            frame[y, x] = 255
    near = _img(1, mix=50)
    e, raw = _release(tmp_path, {
        "Non-Stone/P001_FA_M_NS_I01.jpg": _img(1), "Stone/P009_FA_M_S_I01.jpg": near,           # one examination, two numbers
        "Non-Stone/P002_ME_F_NS_I01.jpg": _img(2), "Non-Stone/P002_ME_F_NS_I02.jpg": _img(2),   # byte copy
        "Non-Stone/P003_RA_F_NS_I01.jpg": _img(3), "Stone/P008_RA_F_S_I01.jpg": _img(3),        # same slice, both labels
        "Stone/P008_RA_F_S_I02.jpg": _img(4), "Stone/P007_FA_F_S_I01.jpg": text, "Non-Stone/P006_FA_F_NS_I01.jpg": frame})
    st = Counter()
    recs = {r["relpath"].split("/")[-1]: r for r in iter_dataset(e, raw, None, st, source="raw")}
    assert set(recs) == {"P001_FA_M_NS_I01.jpg", "P009_FA_M_S_I01.jpg", "P002_ME_F_NS_I01.jpg", "P008_RA_F_S_I02.jpg"}
    assert recs["P001_FA_M_NS_I01.jpg"]["group"] == recs["P009_FA_M_S_I01.jpg"]["group"] == "P001"
    assert recs["P008_RA_F_S_I02.jpg"]["group"] == "P003" and recs["P002_ME_F_NS_I01.jpg"]["group"] == "P002"
    assert recs["P009_FA_M_S_I01.jpg"]["labels"] == ["Stone"] and recs["P001_FA_M_NS_I01.jpg"]["labels"] == ["Non-Stone"]
    assert (st["skip:duplicate_image"], st["skip:conflicting_label"], st["skip:coloured_mark"], st["skip:viewer_frame"]) == (1, 2, 1, 1)


@pytest.mark.parametrize("name", ["Stone/P001_FA_M_NS_I01.jpg", "test/P001_FA_M_S_I01.jpg", "Stone/P001_FA_M_S_I01_CR.jpg"])
def test_name_guards(tmp_path, name):
    e, raw = _release(tmp_path, {name: _img(1)})
    with pytest.raises(AdapterError, match="unexpected file"):
        list(iter_dataset(e, raw, source="raw"))


def test_other_crop_of_the_same_slice(tmp_path):
    """The same slice in another crop: one group; under the other label both are dropped."""
    def crop(seed):
        out = np.zeros((260, 300, 3), dtype=np.uint8)
        out[10:110, 170:270] = _img(seed)[30:130, 30:130]
        return out
    e, raw = _release(tmp_path, {
        "Stone/P151_RA_M_S_I01.jpg": _img(1), "Stone/P190_RA_F_S_I01.jpg": crop(1),
        "Non-Stone/P100_RA_F_NS_I01.jpg": _img(2), "Stone/P160_RA_F_S_I01.jpg": crop(2), "Stone/P160_RA_F_S_I02.jpg": _img(5)})
    e["adapter_args"].update(link_dist=0.01, body_link_dist=0.2)
    st = Counter()
    recs = {r["relpath"].split("/")[-1][:4]: r for r in iter_dataset(e, raw, None, st, source="raw")}
    assert {k: r["group"] for k, r in recs.items()} == {"P151": "P151", "P190": "P151", "P160": "P100"}
    assert st["skip:conflicting_label"] == 2
