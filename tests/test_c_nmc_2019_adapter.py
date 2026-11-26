"""C-NMC 2019 adapter: training folds only, README naming (subject / class tag), subject-disjoint folds, count guards and the
registry entry (incl. the fetch_config receive_dirs that keep the official test folders out)."""
from collections import Counter
from pathlib import Path

import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, iter_dataset
from data_engine.adapters.custom import c_nmc_2019 as m

ROOT = "_fetch/aspera/C-NMC_training_data"
FILES = {"fold_0": {"all": ["UID_11_10_1_all.bmp", "UID_11_10_2_all.bmp"], "hem": ["UID_H10_43_1_hem.bmp"]},
         "fold_1": {"all": ["UID_45_2_1_all.bmp"], "hem": ["UID_H22_5_3_hem.bmp", "UID_H23_1_1_hem.bmp"]},
         "fold_2": {"all": ["UID_7_1_1_all.bmp"], "hem": ["UID_h3_9_9_hem.bmp"]}}     # lowercase h: a quirk of the release


def make_raw(tmp: Path, files=FILES) -> Path:
    raw = tmp / "raw"
    for fold, classes in files.items():
        for cls, names in classes.items():
            d = raw / ROOT / fold / cls
            d.mkdir(parents=True, exist_ok=True)
            for n in names:
                Image.new("RGB", (450, 450), (0, 0, 0)).save(d / n)
    (raw / ROOT / ".DS_Store").write_bytes(b"\x00")
    for fold in files:                                       # receive markers written by fetchers.aspera_fetch
        (raw / ROOT / f"{fold}.aspera_done").write_text('{"folder": "/C-NMC_training_data/%s"}' % fold)
    return raw


def entry(**args) -> dict:
    a = {"root": ROOT, "folds": ["fold_0", "fold_1", "fold_2"], "class_folders": {"all": "all", "hem": "hem"},
         "expected_counts": {"all": 4, "hem": 4}, "expected_subjects": 7, "official_split": "train"}
    a.update(args)
    return {"id": "c_nmc_2019", "adapter": "custom", "adapter_args": a, "source": {},
            "split": {"official": {"train": "x"}, "use": ["train", "val"]},
            "labels": [{"native": "all"}, {"native": "hem"}]}


def test_subject_of():
    assert m.subject_of("UID_11_10_1_all.bmp", "all") == "11"
    assert m.subject_of("UID_H10_43_1_hem.bmp", "hem") == "H10"
    assert m.subject_of("UID_h3_10_1_hem.bmp", "hem") == "H3"                  # 36 files of the release
    for name, folder in (("UID_11_10_1_all.bmp", "hem"), ("UID_H10_43_1_hem.bmp", "all"), ("UID_H10_43_1_all.bmp", "all"),
                         ("UID_h10_43_1_all.bmp", "all"), ("UID_11_10_all.bmp", "all"), ("UID_11_10_1_all.png", "all")):
        with pytest.raises(AdapterError):
            m.subject_of(name, folder)


def test_records(tmp_path):
    raw = make_raw(tmp_path)
    st = Counter()
    recs = list(iter_dataset(entry(), raw, tmp_path / "w", st, source="raw"))
    assert len(recs) == 8 and st["subjects"] == 7
    assert all(r["official_split"] == "train" for r in recs)
    by = {Path(r["relpath"]).name: r for r in recs}
    assert by["UID_11_10_2_all.bmp"]["labels"] == ["all"] and by["UID_11_10_2_all.bmp"]["group"] == "11"
    assert by["UID_H22_5_3_hem.bmp"]["labels"] == ["hem"] and by["UID_H22_5_3_hem.bmp"]["fold"] == "fold_1"
    assert by["UID_h3_9_9_hem.bmp"]["group"] == "H3" and st["lowercase_h_prefix"] == 1
    assert by["UID_7_1_1_all.bmp"]["size"] == [450, 450]
    ctx = Context(entry(), raw, raw, entry()["adapter_args"])
    assert all(r["split"] == ctx.assign(r["group"]) for r in recs)


@pytest.mark.parametrize("breakage", ["subject_in_two_folds", "bad_name", "test_folder", "counts", "subjects", "extra_class"])
def test_guards(tmp_path, breakage):
    files = {f: {c: list(n) for c, n in v.items()} for f, v in FILES.items()}
    e = entry()
    if breakage == "subject_in_two_folds":
        files["fold_2"]["all"].append("UID_11_99_1_all.bmp")
    elif breakage == "bad_name":
        files["fold_0"]["all"].append("UID_12_1_1_hem.bmp")
    elif breakage == "test_folder":
        files["fold_3"] = {"all": ["UID_80_1_1_all.bmp"], "hem": ["UID_H80_1_1_hem.bmp"]}
    elif breakage == "counts":
        e = entry(expected_counts={"all": 7272, "hem": 3389})
    elif breakage == "subjects":
        e = entry(expected_subjects=73)
    raw = make_raw(tmp_path, files)
    if breakage == "extra_class":
        (raw / ROOT / "fold_0" / "blast").mkdir()
    with pytest.raises(AdapterError):
        list(iter_dataset(e, raw, tmp_path / "w", Counter(), source="raw"))


def test_registry_entry_and_fetch_config():
    from data_engine.fetchers import load_config
    from data_engine.registry.ledger import DATASETS
    e = yaml.safe_load((DATASETS / "c_nmc_2019.yaml").read_text())
    a = e["adapter_args"]
    assert e["adapter"] == "custom" and "download_group" not in e["source"]
    assert set(a["class_folders"].values()) == {lab["native"] for lab in e["labels"]} == {"all", "hem"}
    assert a["expected_counts"] == {"all": 7272, "hem": 3389} and a["expected_subjects"] == 73   # README train composition
    assert a["folds"] == ["fold_0", "fold_1", "fold_2"] and a["official_split"] == "train"
    cfg = load_config()["c_nmc_2019"]["aspera"]
    assert cfg["receive_dirs"] == ["/C-NMC_training_data/fold_*"]                # the test folders are never received
    assert not str(a["status"]).startswith("PROPOSED")
