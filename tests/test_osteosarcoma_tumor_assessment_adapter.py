"""Osteosarcoma-Tumor-Assessment adapter: the registry entry agrees with the module, a tiny synthetic package tree (label
table with spaced names, per-folder annotation csvs with the release's quirks, misplaced and partial files) gives the
expected records, skips and whole-patient holdout, and the guards raise. While the raw download is on disk, the documented
counts and the Case-4 holdout are also checked on the real files."""
import copy
import csv
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset, raw_available
from data_engine.adapters.custom import osteosarcoma_tumor_assessment as m
from data_engine.download import raw_dir

ENTRY = yaml.safe_load((Path(__file__).resolve().parents[1] /
                        "data_engine/registry/datasets/osteosarcoma_tumor_assessment.yaml").read_text())
NATIVES = sorted(lab["native"] for lab in ENTRY["labels"])
NT, V, NVT, MIX = "Non-Tumor", "Viable", "Non-Viable-Tumor", "viable: non-viable"
KEY = "osteosarcoma_tumor_assessment"
TABLE = "_downloads/ML_Features_1144.csv"
# mapped records per patient on the 2026-11-01 download (registry adapter_args.holdout)
PER_PATIENT = {"P9": {NT: 212, V: 0, NVT: 0}, "Case-48": {NT: 136, V: 202, NVT: 2},
               "Case-3": {NT: 110, V: 3, NVT: 171}, "Case-4": {NT: 78, V: 87, NVT: 90}}
DATA_KEYS = ("expected_tiles", "measured_counts")


def _entry(**args) -> dict:
    """The registry entry with its operational args, minus the counts of the real release, plus overrides (None drops)."""
    e = copy.deepcopy(ENTRY)
    a = {k: v for k, v in e["adapter_args"].items() if k not in DATA_KEYS}
    a.update(args)
    e["adapter_args"] = {k: v for k, v in a.items() if v is not None}
    return e


def _spaced(stem: str) -> str:
    """The label-table spelling of a tile stem ('Case-48-P5-C13-1-2' -> 'Case 48 - P5 C13-1-2')."""
    for pat, rep in ((r"^Case-(\d+)-(P\d+)-(.*)$", r"Case \1 - \2 \3"), (r"^Case-(\d+)-(.*)$", r"Case \1 \2"),
                     (r"^(P\d+)-(.*)$", r"\1 \2")):
        if re.match(pat, stem):
            return re.sub(pat, rep, stem)
    raise ValueError(stem)


def _jpg(path: Path, seed: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.random.default_rng(seed).integers(0, 255, (8, 8, 3), dtype=np.uint8)).save(path, "JPEG")


# (folder, tile stem, table value): every patient's class mix, a mixed tile and a two-patient folder, as in the release
TILES = [
    ("Training-Set-1/set1", "Case-3-A10-100-200", NT), ("Training-Set-1/set1", "Case-3-A10-1500-200", NVT),
    ("Training-Set-1/set1", "Case-3-A12-300-400", V), ("Training-Set-1/set3", "Case-3-A12-900-50", MIX),
    ("Training-Set-1/set3", "Case-4-C21-10-20", NT), ("Training-Set-2/set4", "Case-4-C21-3000-20", V),
    ("Training-Set-2/set4", "Case-4-C22-40-60", NVT), ("Training-Set-2/set4", "Case-4-C22-4000-60", NVT),
    ("Training-Set-2/set9", "Case-48-P5-C13-35786-2519", V), ("Training-Set-2/set9", "Case-48-P5-C20-7234-13196", NT),
    ("Training-Set-2/set9", "Case-48-P5-C20-9712-22991", NVT), ("Training-Set-2/set10", "P9-B11-21394-5645", NT),
    ("Training-Set-2/set10", "P9-B12-500-600", NT),
]


def _tree(raw: Path, tiles=TILES, table_extra=(), csv_extra=None) -> Path:
    """Tiles, one annotation csv per folder (with the release's 'zannotated' row in Training-Set-2 folders and one
    folder's rows listed twice), the label table, fetcher markers and files that must be skipped."""
    root = raw / m.DEFAULT_ROOT
    by_folder: dict[str, list] = {}
    for i, (folder, stem, value) in enumerate(tiles):
        _jpg(root / folder / f"{stem}.jpg", i)
        by_folder.setdefault(folder, []).append((stem, value))
    for folder, items in by_folder.items():
        rows = [f"{_spaced(s)}.jpg,{v}\n" for s, v in items] + list((csv_extra or {}).get(folder, []))
        if folder.startswith("Training-Set-2"):
            rows.append("zannotated,Non-Tumor\n")
        if folder == "Training-Set-2/set9":
            rows = rows * 2
        (root / folder / m.ANNOTATION_CSV).write_text("".join(rows))
        (root / folder / ".aspera_done").write_text("{}")
    (root / ".aspera_done").write_text("{}")
    (root / "Osteosarcoma-UT.sums").write_text("")
    (raw / TABLE).parent.mkdir(parents=True, exist_ok=True)
    with open(raw / TABLE, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\r\n")
        w.writerow(["", "image.name", "X.x", "Blue.count", "classification"])
        for i, (_, stem, value) in enumerate([*tiles, *table_extra], 1):
            w.writerow([i, _spaced(stem), i, 0.5, value])
    return root


def test_registry_entry_matches_module():
    a = ENTRY["adapter_args"]
    assert ENTRY["adapter"] == "custom" and a["root"] == m.DEFAULT_ROOT and a["label_table"] == TABLE
    assert a["annotation_csv"] == m.ANNOTATION_CSV and (a["name_col"], a["label_col"]) == ("image.name", "classification")
    assert ENTRY["split"]["official"] == "none" and ENTRY["split"]["group_key"] == "patient_id"
    assert "holdout_frac" not in a and "split_from" not in a and a["split_default"] == "train"
    assert a["label_values"] == {NT: NT, V: V, NVT: NVT, MIX: None}
    assert {v for v in a["label_values"].values() if v} == set(NATIVES) == {NT, V, NVT}
    assert ENTRY["source"]["download_group"] == KEY and a["expected_tiles"] == 1144
    assert m.patient_order(KEY, PER_PATIENT) == ["P9", "Case-48", "Case-3", "Case-4"]      # the hash order documented
    counts = {g: Counter(c) for g, c in PER_PATIENT.items()}
    assert m.holdout_patients(counts, NATIVES, KEY, a["holdout_patients"], a["holdout_min_per_class"]) == ["Case-4"]
    for k in range(4, 79):                          # the documented threshold range that holds out Case-4
        assert m.holdout_patients(counts, NATIVES, KEY, 1, k) == ["Case-4"]
    assert m.holdout_patients(counts, NATIVES, KEY, 1, 1) == ["Case-48"]
    assert m.holdout_patients(counts, NATIVES, KEY, 1, 3) == ["Case-3"]
    mc = a["measured_counts"]
    assert mc["holdout"] == PER_PATIENT["Case-4"]
    assert mc["train"] == {c: sum(PER_PATIENT[g][c] for g in ("P9", "Case-48", "Case-3")) for c in NATIVES}
    assert {c: mc["train"][c] + mc["holdout"][c] for c in NATIVES} == {NT: 536, V: 292, NVT: 263}   # + 53 mixed = 1,144
    group = re.compile(a["group_from"][3:])
    for stem, g in (("Case-3-A10-17206-19249", "Case-3"), ("Case-48-P5-C13-35786-2519", "Case-48"),
                    ("P9-B11-21394-5645", "P9"), ("Case-4-C21-29849-33988", "Case-4")):
        assert group.search(f"{m.DEFAULT_ROOT}/Training-Set-1/set3/{stem}.jpg")["g"] == g
        assert m.TILE.match(f"{stem}.jpg")["patient"] == g


@pytest.mark.parametrize("name, stem", [
    ("Case 3 A10-10547-25283", "Case-3-A10-10547-25283"), ("Case 48 - P5 C13-35786-2519", "Case-48-P5-C13-35786-2519"),
    ("P9 B11-21394-5645", "P9-B11-21394-5645"), ("Case 48 - P5 C21-23229-19992.jpg", "Case-48-P5-C21-23229-19992"),
    ("  Case  4 C21-1-2 ", "Case-4-C21-1-2"), ("Case-4-C21-1-2.jpg", "Case-4-C21-1-2")])
def test_tile_key(name, stem):
    assert m.tile_key(name) == stem


def test_end_to_end_records_skips_and_holdout(tmp_path):
    root = _tree(tmp_path)
    _jpg(root / "Training-Set-1" / "Case-3-A10-1-1.jpg")              # not in a set folder
    _jpg(root / "Training-Set-1" / "set1" / "extra" / "Case-3-A10-2-2.jpg")
    _jpg(root / "Training-Set-1" / "set1" / "thumbnail.jpg")          # not a tile name
    (root / "Training-Set-1" / "set1" / "Case-3-A10-9-9.jpg").write_bytes(b"")              # interrupted transfer
    (root / "Training-Set-1" / "set1" / "Case-3-A10-8-8.jpg.partial").write_bytes(b"x")     # ignored: not a JPG name
    st = Counter()
    recs = list(iter_dataset(_entry(holdout_min_per_class=1), tmp_path, stats=st, source="raw"))
    assert st["invalid_records"] == 0 and st["skip:unexpected_folder"] == 2 and st["skip:unexpected_name"] == 1
    assert st["skip:empty_file"] == 1 and st[f"skip:label_value:{MIX}"] == 1 and st["table_rows_without_tile"] == 0
    assert st["annotation_names_without_tile"] == 3                   # 'zannotated' in the three Training-Set-2 folders
    assert st["annotation_rows_repeated"] == 4                       # set9 lists its 3 rows and 'zannotated' twice
    assert st["image:RGB:8x8"] == 12 and st["holdout_patient:Case-48"] == 1
    assert len(recs) == 12
    by = {Path(r["relpath"]).stem: r for r in recs}
    for folder, stem, value in TILES:
        if value == MIX:
            assert stem not in by
            continue
        r = by[stem]
        assert r["labels"] == [value] and r["official_split"] == "train" and r["size"] == [8, 8]
        assert r["relpath"] == f"{m.DEFAULT_ROOT}/{folder}/{stem}.jpg" and Path(r["image"]) == tmp_path / r["relpath"]
        assert r["group"] == re.match(r"^(Case-\d+|P\d+)-", stem).group(1)
        # hash order P9, Case-48, Case-3, Case-4: P9 is Non-Tumor only, Case-48 is the first with every class
        assert r["split"] == ("holdout" if r["group"] == "Case-48" else "train")
        assert not (r["boxes"] or r["mask"] or r["mask_labels"])
    assert Counter(r["group"] for r in recs) == {"Case-3": 3, "Case-4": 4, "Case-48": 3, "P9": 2}


def test_no_qualifying_patient_raises_and_zero_trains_all(tmp_path):
    _tree(tmp_path)
    for k in (2, 3):                                 # Case-48 and Case-3 hold 1 record per class, Case-4 1 Non-Tumor
        with pytest.raises(AdapterError, match="can be held out"):
            list(iter_dataset(_entry(holdout_min_per_class=k), tmp_path, source="raw"))
    recs = list(iter_dataset(_entry(holdout_patients=0, holdout_min_per_class=None), tmp_path, source="raw"))
    assert len(recs) == 12 and {r["split"] for r in recs} == {"train"}


def test_holdout_rule_needs_both_sides():
    counts = {"P9": Counter({NT: 5}), "Case-48": Counter({NT: 5, V: 5, NVT: 5}), "Case-3": Counter({NT: 5, V: 5}),
              "Case-4": Counter({NT: 5, V: 5, NVT: 1})}
    # Case-48 holds every class but would leave only 1 Non-Viable-Tumor record for training at a minimum of 2
    with pytest.raises(AdapterError, match="only 0 of 1"):
        m.holdout_patients(counts, NATIVES, KEY, 1, 2)
    assert m.holdout_patients(counts, NATIVES, KEY, 1, 1) == ["Case-48"]
    assert m.holdout_patients(counts, NATIVES, KEY, 0, 99) == []
    with pytest.raises(AdapterError, match="only 1 of 2"):
        m.holdout_patients(counts, NATIVES, KEY, 2, 1)


def test_annotation_disagreement_missing_rows_and_unknown_values(tmp_path):
    tiles = [*TILES, ("Training-Set-1/set1", "Case-3-A14-5-5", "Necrosis")]       # a value outside label_values
    root = _tree(tmp_path, tiles)
    csv1 = root / "Training-Set-1" / "set1" / m.ANNOTATION_CSV
    rows = csv1.read_text().splitlines()
    rows[0] = rows[0].replace(NT, V)                                  # the csv disagrees with the table for one tile
    del rows[1]                                                       # and omits another tile
    csv1.write_text("\n".join(rows) + "\n")
    _jpg(root / "Training-Set-1" / "set1" / "Case-3-A15-7-7.jpg")     # a tile without a table row
    st = Counter()
    recs = list(iter_dataset(_entry(holdout_patients=0, holdout_min_per_class=None), tmp_path, stats=st, source="raw"))
    stems = {Path(r["relpath"]).stem for r in recs}
    assert st["skip:annotation_csv_disagrees"] == 1 and "Case-3-A10-100-200" not in stems
    assert st["annotation_csv_missing_tile"] == 1 and "Case-3-A10-1500-200" in stems      # missing: counted, kept
    assert st["skip:not_in_label_table"] == 1 and "Case-3-A15-7-7" not in stems
    assert st["unknown_label:Necrosis"] == 1 and "Case-3-A14-5-5" not in stems and st["invalid_records"] == 0
    assert len(recs) == 11                                           # 12 mapped tiles minus the disagreeing one
    (root / "Training-Set-2" / "set4" / m.ANNOTATION_CSV).unlink()
    st = Counter()
    recs = list(iter_dataset(_entry(holdout_patients=0, holdout_min_per_class=None), tmp_path, stats=st, source="raw"))
    assert st["annotation_csv_missing:Training-Set-2/set4"] == 1 and len(recs) == 11      # no csv: no cross-check


def test_label_table_rows_without_tile_are_counted(tmp_path):
    _tree(tmp_path, table_extra=[("", "Case-3-A99-1-1", NT)])
    st = Counter()
    list(iter_dataset(_entry(holdout_patients=0, holdout_min_per_class=None), tmp_path, stats=st, source="raw"))
    assert st["table_rows_without_tile"] == 1


@pytest.mark.parametrize("args, match", [
    ({"holdout_frac": 0.12}, "holdout_frac is not used"),
    ({"holdout_patients": None}, "holdout_patients"),
    ({"holdout_min_per_class": None}, "holdout_min_per_class are required"),
    ({"expected_tiles": 14}, r"13 tiles under .*expected 14"),   # the empty file is not a tile
    ({"label_values": {NT: NT, V: V, NVT: V, MIX: None}}, "must map onto exactly the natives"),
    ({"label_table": "_downloads/missing.csv"}, "label table .* is missing"),
    ({"label_col": "class"}, r"no column\(s\) \['class'\]"),
    ({"group_from": None}, "group_from gives"),                     # core would fall back to one group per image
    ({"group_from": "parent"}, "group_from gives"),                 # set folders mix patients
])
def test_guards_raise(tmp_path, args, match):
    _tree(tmp_path)
    (tmp_path / m.DEFAULT_ROOT / "Training-Set-1" / "set1" / "Case-3-A10-9-9.jpg").write_bytes(b"")   # not a tile
    with pytest.raises(AdapterError, match=match):
        list(iter_dataset(_entry(**args), tmp_path, source="raw"))


def test_duplicate_tile_or_table_row_raises(tmp_path):
    _tree(tmp_path, table_extra=[("", "Case-3-A10-100-200", NT)])
    with pytest.raises(AdapterError, match="a repeated image name"):
        list(iter_dataset(_entry(holdout_patients=0, holdout_min_per_class=None), tmp_path, source="raw"))
    other = tmp_path / "b"
    root = _tree(other)
    _jpg(root / "Training-Set-2" / "set1" / "Case-3-A10-100-200.jpg")
    with pytest.raises(AdapterError, match="is in two folders"):
        list(iter_dataset(_entry(holdout_patients=0, holdout_min_per_class=None), other, source="raw"))


def test_documented_counts_on_the_raw_files():
    raw = raw_dir(ENTRY)
    if not raw_available(raw):
        pytest.skip("raw files not on disk (raw released)")
    st = Counter()
    recs = list(iter_dataset(ENTRY, raw, stats=st, source="raw"))
    mc = ENTRY["adapter_args"]["measured_counts"]
    got = {s: dict(Counter(r["labels"][0] for r in recs if r["split"] == s)) for s in ("train", "holdout")}
    assert got == mc and {r["group"] for r in recs if r["split"] == "holdout"} == {"Case-4"}
    assert st[f"skip:label_value:{MIX}"] == 53 and st["image:RGB:1024x1024"] == 1091 and st["invalid_records"] == 0
    assert st["annotation_rows_repeated"] == 250 and st["annotation_names_without_tile"] == 12
    assert st["table_rows_without_tile"] == 0 and not [k for k in st if k.startswith(("skip:annotation", "unknown"))]
    per = {g: dict(Counter(r["labels"][0] for r in recs if r["group"] == g)) for g in PER_PATIENT}
    assert per == {g: {c: n for c, n in v.items() if n} for g, v in PER_PATIENT.items()}
