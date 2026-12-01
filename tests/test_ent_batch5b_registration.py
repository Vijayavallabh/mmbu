"""Registry batch 5b, family ENT (registration 2026-11-30, workflow label build:ent_busi): moccia_nbi, fehling_glottis,
bagls_vf and nbi_inframes_ibsu. Registry, ledger and fetch_config only; no data file is read.

The four ledger rows are generated from the YAMLs (terms hash over the licence fields and source.download) and wait for a
person's stamp (tools/stamp_ledger_rows.py; agents never stamp). fehling_glottis was re-registered on 2026-11-30 with the
stricter licence of its release README (CC BY-NC-SA 4.0, tier B; the Zenodo record says CC BY 4.0), which changed its
terms hash. The tests accept 'pending' or a complete approval. The member-review guards were written
before any member name was seen and are checked here on the names the Zenodo descriptions and papers give (FOLD folders and
class folders, the BAGLS-VF image / mask folders) and on names that must never be written (test and validation material,
the BAGLS-VF test zip, Fehling's network weights and code); the member review itself (2026-11-30) set manual_reviewed."""
from functools import lru_cache

import pytest
import yaml

from data_engine.download import _excluded, download_dataset
from data_engine.fetchers import load_config
from data_engine.registry.ledger import DATASETS, load_entries, load_ledger, terms_hash
from data_engine.registry.validate import validate_entry

NEW = {"moccia_nbi": "B", "fehling_glottis": "B", "bagls_vf": "B", "nbi_inframes_ibsu": "B"}
FILES = {
    "moccia_nbi": [("laryngeal dataset.tar", 8809472, "aae9d2ed69a37138268d31763b723d70")],
    "fehling_glottis": [("version_1-1.zip", None, None)],
    "bagls_vf": [("BAGLS-VF_train.zip", 2702706454, "b685a57ec0c00a50f44f9466c93a92bb")],
    "nbi_inframes_ibsu": [("FRAMES.zip", 171473464, "c624858e2dda6070cf2179ace28d8f10"),
                          ("IBSU-1432.zip", 356189816, "cc38ee3fe46255840d8cc07a48f7bb6e")],
}
OS_METADATA = ["__MACOSX/FOLD 1/._x.png", "FOLD 1/.DS_Store", ".DS_Store", "FOLD1/I/Thumbs.db"]


@lru_cache(maxsize=1)
def _state():
    return load_ledger(), load_entries(), load_config()


def _entry(ds_id: str) -> dict:
    return yaml.safe_load((DATASETS / f"{ds_id}.yaml").read_text())


def _excl(group: str) -> list[str]:
    return (_state()[2][group]["extract"])["exclude"]


@pytest.mark.parametrize("ds_id", sorted(NEW))
def test_entries_validate_with_primary_licence_and_manual_route(ds_id):
    e = _entry(ds_id)
    assert validate_entry(e, ds_id) == []
    assert e["source"]["download_group"] == ds_id and "test" not in e["split"]["use"]
    lic = e["license"]
    assert lic["tier"] == NEW[ds_id] and lic["permission"] is None and "2026-11-30" in lic["evidence"]
    assert "api.datacite.org" in lic["evidence"]
    refs = e["source"]["download"]
    assert [(r["filename"], r.get("bytes"), r.get("md5")) for r in refs] == FILES[ds_id]
    assert all(r["method"] == "manual" and r["ref"].startswith("https://zenodo.org/records/") for r in refs)
    assert e["mmbu_source_risk"] == "nc_hidden_only"     # all four are NC (Fehling's own README: CC BY-NC-SA 4.0)


def test_version_and_split_choices():
    f = _entry("fehling_glottis")
    assert "7395763" in f["source"]["url"] and "3603185" not in f["source"]["download"][0]["ref"]
    assert f["split"]["use"] == ["train"] and "15 recordings" in f["split"]["official"]["test"]
    b = _entry("bagls_vf")
    assert b["adapter_args"]["holdout_namespace"] == "bagls" and b["adapter_args"]["holdout_frac"] == 0.08
    assert not any("test" in r["filename"].lower() for r in b["source"]["download"])
    for ds_id in ("moccia_nbi", "nbi_inframes_ibsu"):
        assert _entry(ds_id)["adapter_args"]["holdout_frac"] == 0        # small / overlap-prone (holdout policy 2026-11-29)


@pytest.mark.parametrize("ds_id", sorted(NEW))
def test_ledger_rows_registered_and_unchanged(ds_id):
    row = _state()[0][ds_id]
    assert row["terms_hash"] == terms_hash(_entry(ds_id)) and row["tier"] == NEW[ds_id]
    assert row["status"] in ("pending", "approved")
    if row["status"] == "approved":                                      # a person's stamp, complete
        assert row["approved_by"] and row["approved_date"]
    else:
        assert not row["approved_by"] and not row["approved_date"]


@pytest.mark.parametrize("ds_id", sorted(NEW))
def test_server_never_fetches_them(ds_id, tmp_path):
    log = download_dataset(ds_id, raw_root=tmp_path, dry_run=True)
    assert not log.get("files")


@pytest.mark.parametrize("group", sorted(NEW))
def test_fetch_groups_are_list_first_and_reviewed(group):
    xcfg = _state()[2][group]["extract"]
    assert xcfg["manual_reviewed"] is True                               # set by the member review of 2026-11-30
    for n in OS_METADATA + ["test/x.png", "Test/x.png", "x/test/y.png", "val/x.png", "x/Validation/y.png"]:
        assert _excluded(n, xcfg["exclude"]), f"{group}: {n!r} would be written"


def test_expected_training_names_pass():
    keep = {
        "moccia_nbi": ["laryngeal dataset/FOLD 1/He/1.png", "FOLD 2/Hbv/x.png", "FOLD 3/IPCL/y.bmp", "FOLD 3/Le/z.png"],
        "nbi_inframes_ibsu": ["FRAMES/FOLD1/I/a.png", "FOLD2/B/b.png", "FOLD3/S/c.png", "FOLD3/U/d.png",
                              "IBSU-1432/I/e.png"],
        "bagls_vf": ["BAGLS-VF_train/images/0.png", "BAGLS-VF_train/masks/mask_0.png", "train/images/55749.png"],
        "fehling_glottis": ["version_1-1/data/train/001/0001.png", "dataset/training/rec_001/gt_0001.png"],
    }
    for group, names in keep.items():
        for n in names:
            assert not _excluded(n, _excl(group)), f"{group}: training member {n!r} would be skipped"


def test_never_written_names_are_skipped():
    skip = {
        "bagls_vf": ["BAGLS-VF_test.zip", "BAGLS-VF_test/images/0.png", "test/masks/mask_0.png"],
        "fehling_glottis": ["version_1-1/data/test/001/0001.png", "version_1-1/data/validation/001/0001.png",
                            "version_1-1/model/best_model.h5", "version_1-1/code/train.py", "x/weights.hdf5",
                            "version_1-1/segmentation_results/001.png", "x/predictions/1.png"],
    }
    for group, names in skip.items():
        for n in names:
            assert _excluded(n, _excl(group)), f"{group}: {n!r} would be written"
