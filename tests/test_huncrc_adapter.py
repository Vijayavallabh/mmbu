"""huncrc_patch (generic csv adapter): the registry entry's adapter_args on a synthetic copy of the HunCRC zoom-2 layout
(zoom_2/NNN_labels.csv next to zoom_2/NNN/<idx>.jpg, patch indices restarting at 0 on every slide)."""
import hashlib
from collections import Counter
from pathlib import Path

import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, iter_dataset
from data_engine.build_shards import eligible
from data_engine.registry.ledger import DATASETS

ENTRY = yaml.safe_load((DATASETS / "huncrc_patch.yaml").read_text())
ARGS = ENTRY["adapter_args"]
# verbatim header of all 200 zoom_2/NNN_labels.csv files (read 2026-10-19)
HEADER = ["burnt_out_pct", "fname", "low_saturation_pct", "topleft_x", "topleft_y", "highgrade_dysplasia", "adenocarcinoma",
          "suspicious_for_invasion", "lymphovascular_invasion", "inflammation", "resection_edge", "tumor_necrosis",
          "artifact", "normal", "n_masks_for_slide", "lowgrade_dysplasia"]
# slides in the MSV holdout (adapter_args.holdout_note): core's group hash of 'huncrc::<slide>' below holdout_frac
HOLDOUT = ["035", "039", "057", "064", "067", "074", "086", "093", "108", "111", "124", "128", "134", "144", "185", "189"]


def test_registry_args_match_the_csv_header_and_natives():
    assert ENTRY["adapter"] == "csv" and ENTRY["source"]["download_group"] == "huncrc"
    natives = [lab["native"] for lab in ENTRY["labels"]]
    assert sorted(ARGS["label_cols"]) == sorted(natives) and len(set(natives)) == 10
    assert set(ARGS["label_cols"]) <= set(HEADER) and ARGS["image_col"] in HEADER
    assert "split_from" not in ARGS and ARGS["split_default"] == "train"     # no official split, nothing to skip
    assert "label_values" not in ARGS                                          # column names are the natives verbatim


def test_group_is_the_slide_folder_never_the_patch_name():
    ctx = Context(ENTRY, Path("/x"), Path("/x"), ARGS)
    assert ctx.group("zoom_2/035/0.jpg") == "035"
    assert ctx.group("zoom_2/200/3604.jpg") == "200"
    for bad in ("0.jpg", "zoom_2/35/0.jpg", "zoom_2/035/0.png", "zoom_1/035/0.jpg"):
        with pytest.raises(AdapterError):
            ctx.group(bad)


def test_holdout_slides_match_the_documented_list():
    ctx = Context(ENTRY, Path("/x"), Path("/x"), ARGS)
    got = [f"{s:03d}" for s in range(1, 201) if ctx.assign(f"{s:03d}") == "holdout"]
    assert got == HOLDOUT
    for s in range(1, 201):                     # the hash is keyed on the download group, not on the entry id
        h = int(hashlib.sha1(f"huncrc::{s:03d}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        assert (h < ARGS["holdout_frac"]) == (f"{s:03d}" in HOLDOUT)
    assert all(s in ARGS["holdout_note"] for s in HOLDOUT)


def _slide(root: Path, sid: str, positives: list[set[str]]) -> None:
    """zoom_2/<sid>/<idx>.jpg and zoom_2/<sid>_labels.csv with one row per patch (class columns 0/1)."""
    (root / "zoom_2" / sid).mkdir(parents=True)
    rows = [",".join(HEADER)]
    for idx, pos in enumerate(positives):
        Image.new("RGB", (8, 8), (200, 120, 160)).save(root / "zoom_2" / sid / f"{idx}.jpg")
        vals = {"burnt_out_pct": "0.1", "fname": f"zoom_2/{sid}/{idx}.jpg", "low_saturation_pct": "0.2",
                "topleft_x": str(1000 + 2048 * idx), "topleft_y": "5000", "n_masks_for_slide": "3"}
        vals.update({k: str(int(k in pos)) for k in ARGS["label_cols"]})
        rows.append(",".join(vals[h] for h in HEADER))
    (root / "zoom_2" / f"{sid}_labels.csv").write_text("\n".join(rows) + "\n")


def test_end_to_end_two_slides_with_restarting_patch_names(tmp_path):
    _slide(tmp_path, "001", [{"normal"}, {"lowgrade_dysplasia"}, {"tumor_necrosis", "adenocarcinoma"}, set()])
    _slide(tmp_path, "035", [{"artifact"}, {"normal"}])
    stats = Counter()
    recs = list(iter_dataset(ENTRY, tmp_path, tmp_path / "work", stats, source="raw"))
    by = {r["relpath"]: r for r in recs}
    assert sorted(by) == ["zoom_2/001/0.jpg", "zoom_2/001/1.jpg", "zoom_2/001/2.jpg", "zoom_2/035/0.jpg",
                          "zoom_2/035/1.jpg"]           # 0.jpg of the two slides stay two records
    assert by["zoom_2/001/0.jpg"]["labels"] == ["normal"] and by["zoom_2/035/1.jpg"]["labels"] == ["normal"]
    assert by["zoom_2/001/1.jpg"]["labels"] == ["lowgrade_dysplasia"]
    assert by["zoom_2/001/2.jpg"]["labels"] == ["adenocarcinoma", "tumor_necrosis"]     # label_cols order
    assert by["zoom_2/035/0.jpg"]["labels"] == ["artifact"]
    assert {r["group"] for r in recs if r["relpath"].startswith("zoom_2/001/")} == {"001"}
    assert {(r["group"], r["split"]) for r in recs} == {("001", "train"), ("035", "holdout")}
    assert all(r["official_split"] == "train" and Path(r["image"]) == tmp_path / r["relpath"] for r in recs)
    # a multi-label patch stays a record but is never an ungrounded item; a row without a class is dropped and counted
    assert [eligible(r, "ungrounded_classification") for r in recs].count(False) == 1
    assert stats["invalid_records"] == 1 and stats["no_annotation"] == 1 and stats["records"] == 5
