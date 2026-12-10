"""Tang 2019 amyloid-beta tiles adapter (tang2019_amyloid_plaques): CSV scores to single labels at the authors' 0.99
threshold, per-WSI counts, the refusal of the validation and hold-out folders, row/tile pairing, positive counts and size
guards, the member-list builder's selection rules, the registry entry, the ledger row and the fetch_config guard, on a
synthetic release; a real-data check when the release is on disk."""
import copy
import csv
import fnmatch
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, compact_root, iter_dataset, raw_available
from data_engine.adapters.custom import tang2019_plaques as m
from data_engine.download import raw_dir
from data_engine.fetch_lists import tang2019_members as fl
from data_engine.fetchers import load_config
from data_engine.registry.ledger import DATASETS, LEDGER, terms_hash

E = yaml.safe_load((DATASETS / "tang2019_amyloid_plaques.yaml").read_text())
# WSI -> [(tile name, cored, diffuse, CAA)]
LAYOUT = {
    "NA4009-02_AB": [("NA4009-02_AB_1_2_0.jpg", 1, 0, 0), ("NA4009-02_AB_1_2_1.jpg", 0, 1, 0),
                     ("NA4009-02_AB_3_4_0.jpg", 1, 1, 0), ("neg_NA4009-02_AB_5_5_0.jpg", 0, 0, 0)],
    "NA_4865_02_AB1-40": [("NA_4865_02_AB1-40_7_8_2.jpg", 0, 0, 1), ("NA_4865_02_AB1-40_7_9_0.jpg", 0.5, 1, 0)],
}


def make_raw(tmp: Path, layout=LAYOUT, size=(8, 8), extra_rows=()) -> Path:
    raw = tmp / "raw"
    rows = []
    for wsi, tiles in layout.items():
        for name, c, d, a in tiles:
            p = raw / "tiles" / "train" / wsi / name
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.full((size[1], size[0], 3), 40, np.uint8)).save(p)
            rows.append({"imagename": name, "source": wsi, "cored": c, "diffuse": d, "CAA": a})
    rows += list(extra_rows)
    with open(raw / "tiles" / "train.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["imagename", "source", "cored", "diffuse", "CAA"])
        w.writeheader()
        w.writerows(rows)
    (raw / "download_log.jsonl").write_text("{}\n")
    return raw


def args(**over) -> dict:
    a = {"wsi_tiles": {"NA4009-02_AB": 4, "NA_4865_02_AB1-40": 2}, "expected_positives": {"cored": 2, "diffuse": 3, "CAA": 1},
         "expected_size": [8, 8]}
    a.update(over)
    return a


def run(raw: Path, entry=None, **over):
    e = copy.deepcopy(entry or E)
    e["adapter_args"].update(args(**over))
    stats = Counter()
    return list(iter_dataset(e, raw, raw.parent / "work", stats, source="raw")), stats


def test_single_labels_groups_and_skips(tmp_path):
    recs, st = run(make_raw(tmp_path))
    assert sorted((r["relpath"].split("/")[-1], r["labels"][0]) for r in recs) == [
        ("NA4009-02_AB_1_2_0.jpg", "cored"), ("NA4009-02_AB_1_2_1.jpg", "diffuse"),
        ("NA_4865_02_AB1-40_7_8_2.jpg", "CAA"), ("NA_4865_02_AB1-40_7_9_0.jpg", "diffuse")]   # 0.5 is below 0.99
    assert st["skip:multi_class"] == 1 and st["skip:no_class"] == 1
    assert {r["group"] for r in recs} == {"wsi_NA4009-02_AB", "wsi_NA_4865_02_AB1-40"}


def test_scores_above_one_count_as_present(tmp_path):
    layout = {"NA4009-02_AB": [("NA4009-02_AB_1_2_0.jpg", 1.6, 0, 0)]}
    recs, _ = run(make_raw(tmp_path, layout=layout), wsi_tiles={"NA4009-02_AB": 1}, expected_positives={"cored": 1})
    assert [r["labels"] for r in recs] == [["cored"]]
    assert all(r["official_split"] == "train" and r["size"] == [8, 8] for r in recs)


@pytest.mark.parametrize("problem", ["validation_dir", "holdout_dir", "extra_wsi", "count", "bad_name", "wrong_wsi_prefix",
                                     "row_unknown", "row_twice", "tile_without_row", "positives", "size", "no_csv",
                                     "column_missing", "score_text", "score_range", "classes_arg"])
def test_drift_raises(tmp_path, problem):
    raw = make_raw(tmp_path)
    over, entry = {}, None
    t = raw / "tiles"
    if problem == "validation_dir":
        (t / "validation").mkdir()
    elif problem == "holdout_dir":
        (t / "hold-out").mkdir()
    elif problem == "extra_wsi":
        (t / "train" / "NA9999-02_AB").mkdir()
    elif problem == "count":
        over = {"wsi_tiles": {"NA4009-02_AB": 5, "NA_4865_02_AB1-40": 2}}
    elif problem == "bad_name":
        (t / "train" / "NA4009-02_AB" / "x.png").write_bytes(b"\0")
    elif problem == "wrong_wsi_prefix":
        src = t / "train" / "NA4009-02_AB" / "NA4009-02_AB_1_2_0.jpg"
        src.rename(src.with_name("NA4010-02_AB_1_2_0.jpg"))
    elif problem == "row_unknown":
        raw = make_raw(tmp_path / "b", extra_rows=[{"imagename": "ghost_1_1_1.jpg", "source": "x", "cored": 0, "diffuse": 0,
                                                     "CAA": 0}])
    elif problem == "row_twice":
        raw = make_raw(tmp_path / "b", extra_rows=[{"imagename": "NA4009-02_AB_1_2_0.jpg", "source": "NA4009-02_AB",
                                                     "cored": 1, "diffuse": 0, "CAA": 0}])
    elif problem == "tile_without_row":
        p = t / "train.csv"
        p.write_text("\n".join(x for x in p.read_text().splitlines() if "7_8_2" not in x) + "\n")
        over = {"expected_positives": {}}
    elif problem == "positives":
        over = {"expected_positives": {"cored": 2, "diffuse": 3, "CAA": 2}}
    elif problem == "size":
        over = {"expected_size": [9, 8]}
    elif problem == "no_csv":
        (t / "train.csv").unlink()
    elif problem == "column_missing":
        p = t / "train.csv"
        p.write_text(p.read_text().replace("CAA", "caa", 1))
    elif problem == "score_text":
        p = t / "train.csv"
        p.write_text(p.read_text().replace(",0.5,", ",yes,"))
    elif problem == "score_range":
        p = t / "train.csv"
        p.write_text(p.read_text().replace(",0.5,", ",-0.5,"))
    else:
        over = {"classes": ["cored", "diffuse"]}
    with pytest.raises(AdapterError):
        run(raw, entry, **over)


def test_no_usable_split_reads_nothing(tmp_path, monkeypatch):
    raw = make_raw(tmp_path)
    e = copy.deepcopy(E)
    e["adapter_args"].update(args())
    e["split"]["use"] = ["val"]
    monkeypatch.setattr(m, "scan", lambda *a: pytest.fail("the release was read"))
    assert list(iter_dataset(e, raw, tmp_path / "work", Counter(), source="raw")) == []


def test_member_selection_rules():
    names = ["tiles/", "tiles/train.csv", "tiles/validation.csv", "tiles/hold-out.csv", "tiles/train/",
             "tiles/train/NA1-02_AB/", "tiles/train/NA1-02_AB/NA1-02_AB_1_1_0.jpg", "tiles/train/NA1-02_AB/neg_NA1-02_AB_2_1_0.jpg",
             "tiles/validation/NA9_02/NA9_02_1_1_0.jpg", "tiles/hold-out/NA8-2_AB/NA8-2_AB_3_3_3.jpg"]
    keep, counts = fl.select(names, {"NA1-02_AB": 2})
    assert keep == ["tiles/train.csv", "tiles/train/NA1-02_AB/NA1-02_AB_1_1_0.jpg", "tiles/train/NA1-02_AB/neg_NA1-02_AB_2_1_0.jpg"]
    assert counts["held"] == 4 and counts["tile"] == 2
    with pytest.raises(ValueError):
        fl.select(names, {"NA1-02_AB": 3})                       # per-WSI count drift
    with pytest.raises(ValueError):
        fl.select(names + ["tiles/train/NA1-02_AB/other.png"], {"NA1-02_AB": 2})   # unknown member
    with pytest.raises(ValueError):
        fl.select([n for n in names if n != "tiles/train.csv"], {"NA1-02_AB": 2})


def test_registry_entry():
    a = E["adapter_args"]
    assert E["adapter"] == "custom" and E["source"]["download_group"] == "tang2019_plaques" and E["split"]["use"] == ["train"]
    assert len(a["wsi_tiles"]) == 29 and sum(a["wsi_tiles"].values()) == 61370
    assert a["classes"] == ["cored", "diffuse", "CAA"] and {lab["native"] for lab in E["labels"]} == set(a["classes"])
    assert a["expected_positives"] == {"cored": 2141, "diffuse": 48123, "CAA": 2227} and a["threshold"] == 0.99
    assert all(lab["provenance"] for lab in E["labels"])
    (ref,) = E["source"]["download"]
    assert ref["filename"] == "Tiles.zip" and ref["md5"] == "1420e454def8f09eb945643ba5cfac53" and ref["bytes"] == 3266211240
    lic = E["license"]
    assert lic["tier"] == "A" and lic["terms"].startswith("CC BY 4.0") and lic["permission"] is None
    assert lic["needs_human"].startswith("(0) LEDGER STAMP PENDING") and E["mmbu_source_risk"] == "confirmed_source"


def test_ledger_row_matches_the_registry_and_is_not_agent_stamped():
    with open(LEDGER, newline="") as f:
        row = {r["dataset_id"]: r for r in csv.DictReader(f)}["tang2019_amyloid_plaques"]
    assert row["terms_hash"] == terms_hash(E) and row["tier"] == "A"
    assert row["status"] in {"pending", "approved"}              # approved only by the user's stamp
    assert row["status"] == "pending" or (row["approved_by"] and row["approved_date"])


def test_fetch_config_guard():
    x = load_config()["tang2019_plaques"]["extract"]
    assert x["include_from"] == "fetch_lists/tang2019_members.json" and x["range_members"] is True
    for held in ("tiles/validation/NA_4896_02_AB17-24/a.jpg", "tiles/hold-out/NA4053-02_AB/b.jpg", "tiles/hold-out.csv",
                 "tiles/validation.csv"):
        assert any(fnmatch.fnmatch(held, p) for p in x["exclude"])
    assert not any(fnmatch.fnmatch("tiles/train/NA4009-02_AB/NA4009-02_AB_8_20_6.jpg", p) for p in x["exclude"])


RAW = raw_dir(E)


@pytest.mark.skipif(not raw_available(RAW) or not (RAW / "tiles" / "train").is_dir(), reason="Tang tiles not on disk")
def test_real_layout():
    ctx = Context(E, RAW, RAW.parent / f"{RAW.name}__work", E["adapter_args"])
    tiles, _ = m.scan(ctx)
    assert len(tiles) == 61370


@pytest.mark.skipif(not raw_available(RAW) or not (RAW / "tiles" / "train.csv").is_file(), reason="Tang train.csv not on disk")
def test_real_labels():
    """train.csv against the paper (2026-12-10): 61,370 rows, one per training tile; the positives above 0.99 equal
    Table 2's training row (cored 2,141, diffuse 48,123, CAA 2,227); 50,728 tiles have exactly one class (the records:
    diffuse 47,249, cored 1,624, CAA 1,855), 9,761 none (the 3,462 'neg_' tiles among them) and 881 two or three."""
    a = E["adapter_args"]
    rows = m.read_csv(RAW / "tiles" / "train.csv", [a["name_column"]] + a["classes"])
    names = [Path(r[a["name_column"]]).name for r in rows]
    assert len(rows) == len(set(names)) == 61370 and sum(n.startswith("neg_") for n in names) == 3462
    per = [m.present(r, a["classes"], a["threshold"], f"row {i + 2}") for i, r in enumerate(rows)]
    assert dict(Counter(c for p in per for c in p)) == a["expected_positives"]
    assert Counter(len(p) for p in per) == {0: 9761, 1: 50728, 2: 880, 3: 1}
    assert Counter(p[0] for p in per if len(p) == 1) == {"diffuse": 47249, "cored": 1624, "CAA": 1855}
    assert all(not p for p, n in zip(per, names) if n.startswith("neg_"))


CACHE = compact_root() / "tang2019_amyloid_plaques"


@pytest.mark.skipif(not (CACHE / "manifest.json").is_file(), reason="Tang compact cache not built")
def test_real_cache_counts():
    """Built 2026-12-10 (worktree w1b-micro; YAML notes): 50,728 records (diffuse 47,249, CAA 1,855, cored 1,624) of 28
    of the 29 training WSIs (NA_4865_02_AB1-40 has no single-class tile); 9,761 tiles without a class and 881 with two
    or three are skipped; every record 'train' (the default group-hash holdout picks none of the 29 WSIs: the lowest
    hash, NA4898-02_AB17-24, is 0.101 > 0.08); every tile 256 x 256; compact --verify ok."""
    mf = json.loads((CACHE / "manifest.json").read_text())
    assert mf["records"] == 50728 and mf["splits"] == {"train": 50728} and mf["n_errors"] == 0
    assert (mf["adapter_stats"]["skip:no_class"], mf["adapter_stats"]["skip:multi_class"]) == (9761, 881)
    v = mf["verified"]
    assert v["ok"] is True and v["raw_records"] == v["cache_records"] == 50728 and not v["missing_in_cache"]
    recs = [json.loads(line) for line in open(CACHE / "records.jsonl")]
    assert Counter(r["labels"][0] for r in recs) == {"diffuse": 47249, "CAA": 1855, "cored": 1624}
    assert {r["group"] for r in recs} == {f"wsi_{w}" for w in E["adapter_args"]["wsi_tiles"]} - {"wsi_NA_4865_02_AB1-40"}
    assert {tuple(r["size"]) for r in recs} == {(256, 256)} and {r["official_split"] for r in recs} == {"train"}
    assert all(r["relpath"].startswith("train/") for r in recs)
