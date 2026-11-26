"""TopCoW adapter: ROI file parsing, the LPS -> RAS ROI crop, split guards decided before any read (a pat_id outside the
training ranges is never opened), the modality filter, records through the core on synthetic LPS cases and the two
registry entries."""
import copy
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import yaml

from data_engine.adapters.core import AdapterError, Context, iter_dataset
from data_engine.adapters.custom import topcow as m
from data_engine.registry.ledger import DATASETS

E = {k: yaml.safe_load((DATASETS / f"topcow_{k}_vessels.yaml").read_text()) for k in ("cta", "mra")}
ROI = "--- ROI Meta Data ---\nSize (Voxels): {} {} {}\nLocation (Voxels): {} {} {}\n"


def test_parse_roi():
    assert m.parse_roi(ROI.format(89, 63, 26, 84, 82, 94)) == ([89, 63, 26], [84, 82, 94])
    with pytest.raises(AdapterError):
        m.parse_roi("Size: 1 2")


def test_roi_to_canonical_flips_lps():
    aff = np.diag([-0.5, -0.5, 0.6, 1.0])                       # LPS storage
    crop = m.roi_to_canonical((100, 80, 50), aff, [10, 20, 5], [5, 10, 20], [0.5, 0.5, 0.6], margin_mm=0.0)
    # stored x 5..14 -> RAS x 85..94; stored y 10..29 -> RAS y 50..69; z unchanged 20..24; squared in mm (20 x 20 px)
    assert (crop["z0"], crop["z1"]) == (20, 24)
    assert crop["y1"] - crop["y0"] == 20 and crop["x1"] - crop["x0"] == 20
    assert crop["x0"] <= 85 and crop["x1"] >= 95 and (crop["y0"], crop["y1"]) == (50, 70)


def _case(raw: Path, mod: str, pid: int) -> None:
    root = raw / "TopCoW2024_Data_Release"
    lab = np.zeros((60, 60, 30), np.uint8)
    img = np.full(lab.shape, -1000 if mod == "ct" else 0, np.int16)
    img[5:55, 5:55] = 40 if mod == "ct" else 100
    lab[20:24, 25:35, 8:20] = 4                     # R-ICA at small stored x = patient's right (LPS)
    lab[36:40, 25:35, 8:20] = 6                     # L-ICA
    lab[28:32, 36:44, 8:20] = 1                     # BA
    img[lab > 0] = 300 if mod == "ct" else 900
    aff = np.diag([-0.5, -0.5, 0.6, 1.0])
    stem = f"topcow_{mod}_{pid:03d}"
    for sub, arr, name in (("imagesTr", img, f"{stem}_0000.nii.gz"), ("cow_seg_labelsTr", lab, f"{stem}.nii.gz")):
        (root / sub).mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(arr, aff), root / sub / name)
    (root / "roi_loc_labelsTr").mkdir(parents=True, exist_ok=True)
    (root / "roi_loc_labelsTr" / f"{stem}.txt").write_text(ROI.format(30, 30, 16, 15, 18, 6))


def test_records_guards_and_shared_groups(tmp_path):
    raw = tmp_path / "raw"
    for mod in ("ct", "mr"):
        _case(raw, mod, 1)
        _case(raw, mod, 2)
    bad = raw / "TopCoW2024_Data_Release" / "imagesTr" / "topcow_ct_095_0000.nii.gz"
    bad.write_bytes(b"pat_id outside the training ranges: never opened")
    out = {}
    for k, mod in (("cta", "ct"), ("mra", "mr")):
        e = copy.deepcopy(E[k])
        e["adapter_args"].update(workers=1, min_area=20, mask_min_px=10, box_min_area=10)
        st = Counter()
        recs = list(iter_dataset(e, raw, tmp_path / f"w{k}", st, source="raw"))
        assert recs and {r["group"] for r in recs} == {"001", "002"}
        assert all(r["relpath"].startswith(f"TopCoW2024_Data_Release/imagesTr/topcow_{mod}_") for r in recs)
        for r in recs:
            # CTA: ica_floor raises the ROI floor (6) to the ICAs' first labelled slice (8); MRA keeps the ROI floor
            assert set(r["mask_labels"]) <= {"BA", "R-ICA", "L-ICA"} and r["roi_crop"]["z0"] == (8 if mod == "ct" else 6)
            assert r["z"] >= r["roi_crop"]["z0"]
            assert ("ct_window" in r) == (mod == "ct") and ("mri_window" in r) == (mod == "mr")
        out[k] = {r["group"]: r["split"] for r in recs}
        if mod == "ct":
            assert st["skipped_split:unknown"] == 1
    assert out["cta"] == out["mra"]                  # both modalities hold out the same patients


def test_registry_entries_agree_with_the_module():
    for k, mod in (("cta", "ct"), ("mra", "mr")):
        e, a = E[k], E[k]["adapter_args"]
        assert e["adapter"] == "custom" and e["source"]["download_group"] == "topcow" and a["modality"] == mod
        assert set(a["mask_values"].values()) == {lab["native"] for lab in e["labels"]} and len(e["labels"]) == 13
        assert a["root"] == "TopCoW2024_Data_Release" and a["label_dir"] == "cow_seg_labelsTr"
        assert a["split_map"] == {"imagesTr": "train", "imagesVal": "val"} and e["split"]["use"] == ["train"]
        assert m.case_split("imagesTr", 91, a) == "unknown" and m.case_split("imagesTr", 131, a) == "train"
        p = m.params(Context(e, Path("/x"), Path("/x"), a))
        assert len(p["lateral_pairs"]) == 5 and p["intensity"] == ("ct" if mod == "ct" else "mri")
