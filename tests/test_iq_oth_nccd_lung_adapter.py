"""iq_oth_nccd_lung adapter (also used by fraiwan_vertebrae_xray) on synthetic releases: near-duplicate groups, byte copies,
a cluster under two labels, layout guards."""
import copy
from collections import Counter

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.registry.ledger import DATASETS

IDS = ["iq_oth_nccd_lung", "fraiwan_vertebrae_xray"]


def _save(p, seed, q=95):
    p.parent.mkdir(parents=True, exist_ok=True)
    a = np.random.default_rng(seed).integers(0, 255, (12, 12), dtype=np.uint8)
    Image.fromarray(a).resize((96, 96), Image.BICUBIC).save(p, format="JPEG", quality=q)


@pytest.fixture(params=IDS)
def release(request, tmp_path):
    e = copy.deepcopy(yaml.safe_load((DATASETS / f"{request.param}.yaml").read_text()))
    raw = tmp_path / "raw"
    root = raw / e["adapter_args"]["root"]
    a, b, c = sorted(e["adapter_args"]["expected_counts"])
    for name, seed, q in [(f"{a}/1.jpg", 1, 95), (f"{a}/2.jpg", 1, 70), (f"{a}/3.jpg", 2, 95), (f"{a}/x.jpg", 5, 95),
                          (f"{b}/1.jpg", 3, 95), (f"{b}/copy.jpg", 3, 95), (f"{b}/y.jpg", 5, 80), (f"{c}/1.jpg", 4, 95)]:
        _save(root / name, seed, q)
    (raw / "_downloads").mkdir()
    e["adapter_args"]["expected_counts"] = {a: 4, b: 3, c: 1}
    e["adapter_args"].pop("sequence_link", None)      # tested below
    return e, raw, root, (a, b, c)


def test_groups_copies_and_conflicts(release):
    e, raw, _, (a, b, c) = release
    st = Counter()
    recs = {"/".join(r["relpath"].split("/")[-2:]): r for r in iter_dataset(e, raw, None, st, source="raw")}
    assert set(recs) == {f"{a}/1.jpg", f"{a}/2.jpg", f"{a}/3.jpg", f"{b}/1.jpg", f"{c}/1.jpg"}
    assert recs[f"{a}/1.jpg"]["group"] == recs[f"{a}/2.jpg"]["group"]
    assert len({r["group"] for r in recs.values()}) == 4
    assert all(r["labels"] == [k.split("/")[0]] for k, r in recs.items())
    assert st["skip:duplicate_image"] == 1 and st["skip:conflicting_label_cluster"] == 2 and not st["invalid_records"]


def test_layout_guards(release):
    e, raw, root, (a, _, _) = release
    _save(root / a / "extra.jpg", 9)
    with pytest.raises(AdapterError, match="5 images"):
        list(iter_dataset(e, raw, source="raw"))
    (root / a / "extra.jpg").unlink()
    (root / "test").mkdir()
    with pytest.raises(AdapterError, match="folders"):
        list(iter_dataset(e, raw, source="raw"))


def test_sequence_link_joins_neighbouring_numbers_only(tmp_path):
    e = copy.deepcopy(yaml.safe_load((DATASETS / "iq_oth_nccd_lung.yaml").read_text()))
    root = tmp_path / "raw" / e["adapter_args"]["root"]
    a, b, c = sorted(e["adapter_args"]["expected_counts"])

    def save(rel, seed, mix):                          # one case: a common picture blended with a slice of its own
        f = [np.random.default_rng(s).integers(0, 255, (12, 12)).astype(float) for s in (seed, mix)]
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray((0.5 * f[0] + 0.5 * f[1]).astype(np.uint8)).resize((96, 96), Image.BICUBIC).save(root / rel, quality=95)

    for rel, mix in [(f"{a}/A case (1).jpg", 11), (f"{a}/A case (2).jpg", 12), (f"{a}/A case (40).jpg", 13),
                     (f"{b}/B case (1).jpg", 14), (f"{c}/C case (9).jpg", 15)]:
        save(rel, 1, mix)
    e["adapter_args"].update(expected_counts={a: 3, b: 1, c: 1}, near_dup_tiers=[[0.02, None]], sequence_link=[3, 0.49])
    recs = {r["relpath"].split("/")[-1]: r["group"] for r in iter_dataset(e, tmp_path / "raw", source="raw")}
    assert len(recs) == 5 and recs["A case (1).jpg"] == recs["A case (2).jpg"]
    assert len(set(recs.values())) == 4                # neither the far number nor another class joins, nothing is dropped
