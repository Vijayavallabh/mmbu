"""TCGA-UT adapter (data_engine/adapters/custom/tcga_ut.py): split, sample-code and folder rules on a synthetic tree."""
import csv
import hashlib
import json
from collections import Counter

import pytest

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom import tcga_common as tc
from data_engine.adapters.custom import tcga_lists as tl
from data_engine.adapters.custom import tcga_ut as m

COAD, READ, SKCM = "Colon_adenocarcinoma", "Rectum_adenocarcinoma", "Skin_Cutaneous_Melanoma"
TABLE_COLS = ["path", "case", "patient", "split_internal", "facility", "split_external"]


def test_patient_split_unions_both_test_sets():
    assert m.patient_split("test", "train") == "test" and m.patient_split("train", "test") == "test"
    assert m.patient_split("valid", "test") == "test" and m.patient_split("test", "valid") == "test"
    assert m.patient_split("test", "test") == "test" and m.patient_split("test", None) == "test"


def test_patient_split_trains_only_patients_that_are_train_in_both_protocols():
    assert m.patient_split("train", "train") == "train"
    assert m.patient_split("train", "valid") == "val"            # external validation: cached, never trained
    assert m.patient_split("valid", "train") == "val" and m.patient_split("valid", "valid") == "val"
    for si, se in ((None, None), ("train", None), (None, "train"), ("other", "train"), ("train", "other"), ("", "")):
        assert m.patient_split(si, se) == "unknown", (si, se)


def test_parse_slide_and_sample_skip():
    assert m.parse_slide("TCGA-OR-A5J1-01Z-00-DX1") == ("TCGA-OR-A5J1", 1)
    assert m.parse_slide("TCGA-EE-A2GJ-06A-01-DXA") == ("TCGA-EE-A2GJ", 6)
    for bad in ("TCGA-OR-A5J1", "TCGA-OR-A5J1-01Z-00-TS1", "40.000000", "TCGA-OR-A5J1-01Z-00-DX1.svs"):
        assert m.parse_slide(bad) is None
    assert m.sample_skip(1, "colon") is None and m.sample_skip(11, None) == "normal_sample"
    assert m.sample_skip(6, "colon") == "metastasis_in_site_class" and m.sample_skip(7, "breast") is not None
    assert m.sample_skip(6, None) is None                    # SKCM-like classes (body_part null) keep metastases


def test_read_split_table_one_value_per_patient(tmp_path):
    p = tmp_path / "t.csv"
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(TABLE_COLS)
        w.writerow(["x/a.jpg", "Colon_Rectum_adenocarcinoma", "TCGA-AA-0001", "train", "AA", "test"])
        w.writerow(["x/b.jpg", "Colon_Rectum_adenocarcinoma", "TCGA-AA-0001", "train", "AA", "test"])
    assert m.read_split_table(p) == {"TCGA-AA-0001": ("train", "test", "Colon_Rectum_adenocarcinoma")}
    with open(p, "a", newline="") as f:
        csv.writer(f).writerow(["x/c.jpg", "Colon_Rectum_adenocarcinoma", "TCGA-AA-0001", "valid", "AA", "test"])
    with pytest.raises(AdapterError, match="several split rows"):
        m.read_split_table(p)


# ---- end to end -------------------------------------------------------------------------------------------------------
# patient: (split_internal, split_external, table case) or None when missing from the table
TABLE = {"TCGA-AA-0001": ("train", "train", "Colon_Rectum_adenocarcinoma"),
         "TCGA-AA-0002": ("valid", "train", "Colon_Rectum_adenocarcinoma"),
         "TCGA-AA-0003": ("test", "train", "Colon_Rectum_adenocarcinoma"),
         "TCGA-AA-0004": ("train", "test", "Colon_Rectum_adenocarcinoma"),
         "TCGA-AA-0005": ("train", "train", "Colon_Rectum_adenocarcinoma"),     # on the shared test-patient list
         "TCGA-AA-0007": ("train", "train", "Colon_Rectum_adenocarcinoma"),
         "TCGA-AA-0008": ("train", "train", "Colon_Rectum_adenocarcinoma"),
         "TCGA-EE-0009": ("train", "train", SKCM),
         "TCGA-EE-0010": ("train", "train", "Breast_invasive_carcinoma"),       # folder and table case disagree
         "TCGA-EE-0011": ("train", "valid", SKCM),                              # external validation: val
         "TCGA-AA-0012": ("valid", "valid", "Colon_Rectum_adenocarcinoma"),     # val, but on the shared list
         "TCGA-AA-0013": ("train", "train", "Colon_Rectum_adenocarcinoma"),     # train, but on the concordance list
         "TCGA-AA-0014": ("train", "valid", "Colon_Rectum_adenocarcinoma")}     # val, but on the concordance list
SLIDES = [(COAD, "TCGA-AA-0001-01Z-00-DX1"), (READ, "TCGA-AA-0002-01Z-00-DX1"), (COAD, "TCGA-AA-0003-01Z-00-DX1"),
          (COAD, "TCGA-AA-0004-01Z-00-DX1"), (COAD, "TCGA-AA-0005-01Z-00-DX1"), (COAD, "TCGA-AA-0006-01Z-00-DX1"),
          (COAD, "TCGA-AA-0007-11A-01-DX1"), (COAD, "TCGA-AA-0008-06Z-00-DX1"), (SKCM, "TCGA-EE-0009-06Z-00-DX1"),
          (SKCM, "TCGA-EE-0010-01Z-00-DX1"), (SKCM, "TCGA-EE-0011-01Z-00-DX1"), (COAD, "TCGA-AA-0012-01Z-00-DX1"),
          (COAD, "TCGA-AA-0013-01Z-00-DX1"), (READ, "TCGA-AA-0014-01Z-00-DX1")]


@pytest.fixture
def ctx(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    (raw / "_downloads").mkdir(parents=True)
    with open(raw / "_downloads" / "split.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(TABLE_COLS)
        for p, (si, se, case) in TABLE.items():
            w.writerow([f"{case}/0/{p}-01Z-00-DX1/0_0_500.jpg", case, p, si, p.split("-")[1], se])
    for cls, slide in SLIDES:
        for level in ("0", "5"):
            d = raw / cls / level / slide
            d.mkdir(parents=True)
            for name in ("0_0_500.jpg", "1_9_612.jpg"):
                (d / name).write_bytes(b"jpeg")                 # patches are listed, never opened
    (raw / COAD / "0" / "TCGA-AA-0001-01Z-00-DX1" / "Thumbs.db").write_bytes(b"x")
    (raw / COAD / "0" / "TCGA-AA-0013-01Z-00-DX1" / "Thumbs.db").write_bytes(b"x")   # counted only if the folder is listed
    (raw / COAD / "0" / "TCGA-AA-0001").mkdir()                   # not a slide barcode
    (raw / COAD / "40.000000").mkdir()                            # an empty extra level folder
    lists = tmp_path / "lists"
    lists.mkdir()
    (lists / "list.json").write_text(json.dumps({"patients": ["TCGA-AA-0003", "TCGA-AA-0004", "TCGA-AA-0012"],
                                                 "extra_patients": ["TCGA-AA-0005"]}))
    (lists / "conc.json").write_text(json.dumps({"patients": ["TCGA-AA-0013", "TCGA-AA-0014"]}))
    monkeypatch.setattr(tc, "LIST_DIR", lists)
    monkeypatch.setattr(tl, "LIST_DIR", lists)
    tc._load_list.cache_clear()
    args = {"split_table": "_downloads/split.csv", "level_mpp": {str(i): 0.5 + 0.1 * i for i in range(6)},
            "use_levels": [0, 1, 2, 3, 4, 5], "group_from": r"re:/(?P<g>TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})-\d{2}[A-Z]-\d{2}-DX",
            "holdout_namespace": "tcga", "holdout_frac": 0.08, "test_patients": "list.json",
            "test_patients_sha256": hashlib.sha256((lists / "list.json").read_bytes()).hexdigest(),
            "concordance_patients": "conc.json",
            "concordance_patients_sha256": hashlib.sha256((lists / "conc.json").read_bytes()).hexdigest()}
    entry = {"id": "tcga_ut", "labels": [{"native": n} for n in (COAD, READ, SKCM)], "split": {"use": ["train", "val"]},
             "source": {"download_group": "tcga_ut"},
             "metadata": {"per_class_overrides": {COAD: {"body_part": "colon"}, READ: {"body_part": "rectum"},
                                                  SKCM: {"body_part": None}}}}
    return Context(entry, raw, raw / "work", args, Counter())


def test_iter_records_end_to_end(ctx):
    recs = list(m.iter_records(ctx))
    by_patient = Counter(r["group"] for r in recs)
    assert by_patient == {"TCGA-AA-0001": 4, "TCGA-AA-0002": 4, "TCGA-EE-0009": 4, "TCGA-EE-0010": 4, "TCGA-EE-0011": 4}
    st = ctx.stats
    assert st["skipped_split:test"] == 4 and st["skipped_split:unknown"] == 2            # 0003, 0004 / 0006 (2 levels)
    assert st["skip:tcga_test_patient"] == 4                                              # 0005 (extra), 0012 (val)
    assert st["skip:bcss_concordance_patient"] == 4                                       # 0013 (train), 0014 (val)
    assert st["patients_skipped:bcss_concordance:train"] == 1 and st["patients_skipped:bcss_concordance:val"] == 1
    assert st[f"skip:normal_sample:{COAD}"] == 2 and st[f"skip:metastasis_in_site_class:{COAD}"] == 2
    assert st["skip:unexpected_file"] == 1 and st["skip:unparsed_slide_folder"] == 1     # 0013's folder never listed
    assert st["skip:level_folder:40.000000"] == 1 and st["table_case_differs_from_folder"] == 2
    assert st[f"patients:{COAD}"] == 1 and st[f"patients:{SKCM}"] == 3
    assert {k: v for k, v in st.items() if k.startswith("patients_split:")} == {
        "patients_split:train/train": 3, "patients_split:valid/train": 1, "patients_split:train/valid": 1}
    official = {"TCGA-AA-0001": "train", "TCGA-AA-0002": "val", "TCGA-EE-0009": "train", "TCGA-EE-0010": "train",
                "TCGA-EE-0011": "val"}                  # train only when 'train' in both protocols
    for r in recs:
        cls, level, slide, name = r["relpath"].split("/")
        assert r["labels"] == [cls] and r["image"] == str(ctx.raw / r["relpath"]) and r["size"] is None
        assert r["mpp"] == pytest.approx(0.5 + 0.1 * int(level)) and r["group"] == slide[:12]
        assert r["split"] == tc.holdout(ctx, r["group"])
        assert r["official_split"] == official[r["group"]]
    assert {r["labels"][0] for r in recs if r["group"] == "TCGA-AA-0002"} == {READ}       # COAD/READ kept apart


def test_iter_records_enforces_the_pinned_concordance_list(ctx):
    good = ctx.args["concordance_patients_sha256"]
    ctx.args["concordance_patients_sha256"] = "0" * 64                     # another list than the pinned one
    with pytest.raises(AdapterError, match="sha256"):
        list(m.iter_records(ctx))
    ctx.args["concordance_patients_sha256"] = good
    del ctx.args["concordance_patients_sha256"]                            # dropping the pin must not re-admit them
    with pytest.raises(AdapterError, match="concordance_patients"):
        list(m.iter_records(ctx))
    ctx.args["concordance_patients_sha256"] = good
    assert {r["group"] for r in m.iter_records(ctx)}.isdisjoint({"TCGA-AA-0013", "TCGA-AA-0014"})


def test_iter_records_refuses_bad_configuration(ctx):
    (ctx.raw / "Mystery_class").mkdir()
    with pytest.raises(AdapterError, match="not a registry native"):
        list(m.iter_records(ctx))
    (ctx.raw / "Mystery_class").rmdir()
    ctx.args["use_levels"] = [0, 6]
    with pytest.raises(AdapterError, match="use_levels"):
        list(m.iter_records(ctx))
    ctx.args["use_levels"] = [0]
    del ctx.entry["metadata"]["per_class_overrides"][SKCM]
    with pytest.raises(AdapterError, match="body_part"):
        list(m.iter_records(ctx))
