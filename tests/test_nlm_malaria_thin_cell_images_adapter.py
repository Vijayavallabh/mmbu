"""NLM malaria thin-smear cell adapter: the padded mapping-CSV format, patient tokens (the thin-smear entry's regex, C47P8
merge), the shared holdout namespace, the pairing / count guards and the registry entry."""
from collections import Counter
from pathlib import Path

import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, iter_dataset
from data_engine.adapters.custom import nlm_malaria_thin_cell_images as m

CELLS = {"Parasitized": {"C33P1thinF": ["C33P1thinF_IMG_20150619_114756a_cell_179.png"],
                         "C47P8thinOriginalOlympusCX21": ["C47P8thinOriginalOlympusCX21_IMG_20150821_163450_cell_1.png"],
                         "C47P8thin_Original_Motic": ["C47P8thin_Original_Motic_IMG_20150821_120000_cell_7.png"]},
         "Uninfected": {"C33P1thinF": ["C33P1thinF_IMG_20150619_114756a_cell_12.png"],
                        "C1_thinF": ["C1_thinF_IMG_20150604_104722_cell_9.png", "C1_thinF_IMG_20150604_104722_cell_10.png"],
                        "C167P128ReThinF": ["C167P128ReThinF_IMG_20151201_100000_cell_3.png"]}}
CSV = {"Parasitized": "_downloads/patientid_cellmapping_parasitized.csv",
       "Uninfected": "_downloads/patientid_cellmapping_uninfected.csv"}


def _csv(rows: dict) -> str:
    """The NLM format: id, a Python list spread over comma-separated fields, then padding."""
    return "".join(f"{pid},[{', '.join(repr(n) for n in names)}],,,,\n" for pid, names in rows.items())


def make_raw(tmp: Path, cells=CELLS) -> Path:
    raw = tmp / "raw"
    (raw / "_downloads").mkdir(parents=True)
    for cls, rows in cells.items():
        d = raw / "cell_images" / cls
        d.mkdir(parents=True)
        (d / "Thumbs.db").write_bytes(b"\xd0\xcf\x11\xe0")
        for k, names in enumerate(rows.values()):
            for name in names:
                Image.new("RGB", (40 + k, 50), (200, 120, 120)).save(d / name)
        (raw / CSV[cls]).write_text(_csv(rows))
    return raw


def entry(**args) -> dict:
    a = {"root": "cell_images", "class_folders": {"Parasitized": "Parasitized", "Uninfected": "Uninfected"},
         "mapping_csvs": CSV, "expected_counts": {"Parasitized": 3, "Uninfected": 4}, "expected_groups": 4,
         "token_regex": r"C\d+A?(?:P\d+)?", "holdout_namespace": "nlm_malaria_thin_pf_smears"}
    a.update(args)
    return {"id": "nlm_malaria_thin_cell_images", "adapter": "custom", "adapter_args": a, "source": {},
            "split": {"official": "none", "use": ["train", "val"]},
            "labels": [{"native": "Parasitized"}, {"native": "Uninfected"}]}


def test_read_mapping_and_tokens():
    text = _csv({"C100P61ThinF": ["C100P61ThinF_IMG_1_cell_1.png", "C100P61ThinF_IMG_1_cell_2.png"]}) + ",,,,\n"
    assert m.read_mapping(text) == {"C100P61ThinF_IMG_1_cell_1.png": "C100P61ThinF",
                                    "C100P61ThinF_IMG_1_cell_2.png": "C100P61ThinF"}
    with pytest.raises(AdapterError, match="twice"):
        m.read_mapping(text + _csv({"C9ThinF": ["C100P61ThinF_IMG_1_cell_1.png"]}))
    tok = {pid: m.patient_token(pid) for pid in ("C100P61ThinF", "C51AP12thinF", "C167P128ReThinF", "C37BP2_thinF",
                                                  "C1_thinF", "C47P8thin_Original_Motic", "C173P134NThinF")}
    assert tok == {"C100P61ThinF": "C100P61", "C51AP12thinF": "C51AP12", "C167P128ReThinF": "C167P128",
                   "C37BP2_thinF": "C37", "C1_thinF": "C1", "C47P8thin_Original_Motic": "C47P8",
                   "C173P134NThinF": "C173P134"}
    with pytest.raises(AdapterError):
        m.patient_token("TF10_C65P26")


def test_records_groups_and_shared_holdout(tmp_path):
    raw = make_raw(tmp_path)
    st = Counter()
    recs = list(iter_dataset(entry(), raw, tmp_path / "w", st, source="raw"))
    assert len(recs) == 7 and st["patient_groups"] == 4 and st["skip:not_png"] == 2
    by = {Path(r["relpath"]).name: r for r in recs}
    assert {r["group"] for r in recs} == {"C33P1", "C47P8", "C1", "C167P128"}
    assert by["C47P8thin_Original_Motic_IMG_20150821_120000_cell_7.png"]["group"] == "C47P8"
    assert by["C33P1thinF_IMG_20150619_114756a_cell_12.png"]["labels"] == ["Uninfected"]
    assert by["C33P1thinF_IMG_20150619_114756a_cell_179.png"]["labels"] == ["Parasitized"]
    assert by["C33P1thinF_IMG_20150619_114756a_cell_179.png"]["patient_id"] == "C33P1thinF"
    assert all(r["official_split"] == "train" for r in recs)
    shared = Context({"id": "nlm_malaria_thin_pf_smears"}, raw, raw, {})
    assert all(r["split"] == shared.assign(r["group"]) for r in recs)     # the thin-smear entry's side per patient
    assert by["C1_thinF_IMG_20150604_104722_cell_9.png"]["size"] == [41, 50]


@pytest.mark.parametrize("breakage", ["unlisted_file", "listed_without_file", "prefix", "count", "groups", "both_csvs",
                                      "folders"])
def test_guards(tmp_path, breakage):
    cells = {k: {p: list(v) for p, v in rows.items()} for k, rows in CELLS.items()}
    e = entry()
    raw = make_raw(tmp_path, cells)
    if breakage == "unlisted_file":
        Image.new("RGB", (5, 5)).save(raw / "cell_images/Uninfected/C1_thinF_IMG_20150604_104722_cell_99.png")
    elif breakage == "listed_without_file":
        (raw / "cell_images/Uninfected/C1_thinF_IMG_20150604_104722_cell_9.png").unlink()
    elif breakage == "prefix":
        rows = dict(cells["Uninfected"])
        rows["C2NThinF"] = rows.pop("C1_thinF")
        (raw / CSV["Uninfected"]).write_text(_csv(rows))
    elif breakage == "count":
        e = entry(expected_counts={"Parasitized": 13779, "Uninfected": 13779})
    elif breakage == "groups":
        e = entry(expected_groups=200)
    elif breakage == "both_csvs":
        (raw / CSV["Uninfected"]).write_text(_csv({**cells["Uninfected"], **cells["Parasitized"]}))
    elif breakage == "folders":
        (raw / "cell_images" / "Other").mkdir()
    with pytest.raises(AdapterError):
        list(iter_dataset(e, raw, tmp_path / "w", Counter(), source="raw"))


def test_registry_entry_agrees_with_the_module():
    from data_engine.registry.ledger import DATASETS
    e = yaml.safe_load((DATASETS / "nlm_malaria_thin_cell_images.yaml").read_text())
    a = e["adapter_args"]
    sib = yaml.safe_load((DATASETS / "nlm_malaria_thin_pf_smears.yaml").read_text())
    assert e["adapter"] == "custom" and "download_group" not in e["source"]
    assert set(a["class_folders"].values()) == {lab["native"] for lab in e["labels"]} == {"Parasitized", "Uninfected"}
    assert a["expected_counts"] == {"Parasitized": 13779, "Uninfected": 13779} and a["expected_groups"] == 200
    assert a["holdout_namespace"] == "nlm_malaria_thin_pf_smears" == sib["id"]
    assert sib["adapter_args"]["group_from"].endswith(a["token_regex"] + ")")       # the same patient tokens
    assert "holdout_frac" not in a and "holdout_frac" not in sib["adapter_args"]  # same fraction, so the same sides
    assert e["split"]["official"] == "none" and [t["type"] for t in e["tasks"]] == ["ungrounded_classification"]
    assert not str(a["status"]).startswith("PROPOSED")
