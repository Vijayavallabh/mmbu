"""Wong 2022 amyloid-beta consensus adapter (wong2022_amyloid_consensus): fold CSVs pinned by git blob SHA-1, the
consensus-of-two floating-point labels to single labels at 0.99 (values above 1 allowed), repeated images (inside a fold or
across the folds, which share WSIs) recorded once and only when the row is equal in every column but the row index, WSI
and image count guards, disk/fold agreement, size guard, the member-list selection, the registry entry, the ledger row
and the fetch_config guard, on a synthetic release; real-data checks (the folds, the repeated rows read from the source
CSVs, the NA42 count) when the release is on disk."""
import copy
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, compact_root, iter_dataset, raw_available
from data_engine.adapters.custom import wong2022_amyloid as m
from data_engine.download import raw_dir
from data_engine.fetch_lists import wong2022_members as fl
from data_engine.fetchers import load_config
from data_engine.registry.ledger import DATASETS, LEDGER, terms_hash

E = yaml.safe_load((DATASETS / "wong2022_amyloid_consensus.yaml").read_text())
W1, W2 = "NA7UCDtemporalgyri _4G8", "cw13-0"
# fold -> [(imagename, cored, diffuse, CAA)]
FOLDS = {
    0: [(f"{W1}/{W1}_6_11_6.jpg", 1.0, 0.0, 0.0), (f"{W1}/{W1}_6_11_7.jpg", 0.0, 1.7, 0.0)],   # 1.7: summed overlaps
    1: [(f"{W2}/{W2}_1_2_3.jpg", 0.0, 0.0, 1.0)],
    2: [(f"{W2}/{W2}_1_2_4.jpg", 1.0, 1.0, 0.0)],
    3: [(f"{W2}/{W2}_9_9_9.jpg", 0.3, 0.0, 0.0)],
}


def blob(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def make_raw(tmp: Path, folds=FOLDS, size=(8, 8)):
    raw = tmp / "raw"
    (raw / "_downloads").mkdir(parents=True)
    shas = {}
    for k, rows in folds.items():
        name = f"val_fold_{k}_thresholding_2.csv"
        lines = [",username,sourcetile,imagename,cored,diffuse,CAA,negative,flag,notsure,source"]
        for img, c, d, a in rows:
            lines.append(f"0,consensus_of_2,{img[:-6]},{img},{c},{d},{a},0.0,0.0,0.0,{img.split('/')[0]}")
            p = raw / "tile_seg" / "blobs" / img
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.full((size[1], size[0], 3), 90, np.uint8)).save(p)
        data = ("\n".join(lines) + "\n").encode()
        (raw / "_downloads" / name).write_bytes(data)
        shas[name] = blob(data)
    (raw / "download_log.jsonl").write_text("{}\n")
    return raw, shas


def run(raw: Path, shas: dict, entry=None, **over):
    e = copy.deepcopy(entry or E)
    e["adapter_args"].update({"label_files": shas, "expected_wsis": 2, "expected_images": [5, 5], "expected_size": [8, 8]})
    e["adapter_args"].update(over)
    stats = Counter()
    return list(iter_dataset(e, raw, raw.parent / "work", stats, source="raw")), stats


def test_records_labels_groups(tmp_path):
    raw, shas = make_raw(tmp_path)
    recs, st = run(raw, shas)
    assert sorted((r["relpath"], r["labels"][0]) for r in recs) == [
        (f"{W1}/{W1}_6_11_6.jpg", "cored"), (f"{W1}/{W1}_6_11_7.jpg", "diffuse"), (f"{W2}/{W2}_1_2_3.jpg", "CAA")]
    assert st["skip:multi_class"] == 1 and st["skip:no_class"] == 1
    assert {r["group"] for r in recs} == {f"wsi_{W1}", f"wsi_{W2}"}
    assert all(r["official_split"] == "train" and r["size"] == [8, 8] for r in recs)


@pytest.mark.parametrize("problem", ["blob", "missing_csv", "three_folds", "test_file", "twice", "bad_name", "wsis",
                                     "images", "extra_image", "missing_image", "size", "negative_score", "classes"])
def test_drift_raises(tmp_path, problem):
    raw, shas = make_raw(tmp_path)
    over = {}
    if problem == "blob":
        shas = dict(shas, **{"val_fold_0_thresholding_2.csv": "0" * 40})
    elif problem == "missing_csv":
        (raw / "_downloads" / "val_fold_3_thresholding_2.csv").unlink()
    elif problem == "three_folds":
        shas = {k: v for k, v in shas.items() if "fold_3" not in k}
    elif problem == "test_file":
        p = raw / "_downloads" / "val_fold_3_thresholding_2.csv"
        p.rename(p.with_name("entire_test_thresholding_2.csv"))
        shas = {(k if "fold_3" not in k else "entire_test_thresholding_2.csv"): v for k, v in shas.items()}
    elif problem == "twice":                                 # the same image in two folds with other class scores
        raw, shas = make_raw(tmp_path / "b", folds={**FOLDS, 3: [(FOLDS[0][0][0], 0.0, 1.0, 0.0)]})
        over = {"expected_images": [4, 4]}
    elif problem == "bad_name":
        raw, shas = make_raw(tmp_path / "b", folds={**FOLDS, 3: [("noslash.jpg", 1, 0, 0)]})
    elif problem == "wsis":
        over = {"expected_wsis": 3}
    elif problem == "images":
        over = {"expected_images": [6, 9]}
    elif problem == "extra_image":
        Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(raw / "tile_seg" / "blobs" / W2 / f"{W2}_0_0_0.jpg")
    elif problem == "missing_image":
        (raw / "tile_seg" / "blobs" / W2 / f"{W2}_1_2_3.jpg").unlink()
    elif problem == "size":
        over = {"expected_size": [8, 9]}
    elif problem == "negative_score":
        raw, shas = make_raw(tmp_path / "b", folds={**FOLDS, 3: [(f"{W2}/{W2}_9_9_9.jpg", -0.3, 0.0, 0.0)]})
    else:
        over = {"classes": ["cored", "diffuse"]}
    with pytest.raises(AdapterError):
        run(raw, shas, **over)


def test_identical_repeat_across_folds_counts_once(tmp_path):
    """The four files are the validation parts of cross-validation splits that share WSIs (2026-12-07: 4,442 of 8,880
    images in two or three files, equal apart from the row index): a repeat with equal class scores is one record."""
    folds = {**FOLDS, 2: FOLDS[2] + FOLDS[1], 3: FOLDS[3] + FOLDS[1] + [FOLDS[0][1]]}
    raw, shas = make_raw(tmp_path, folds=folds)
    recs, st = run(raw, shas)
    assert sorted(r["relpath"] for r in recs) == sorted(r["relpath"] for r in run(*make_raw(tmp_path / "b"))[0])
    assert st["dup_row_across_folds"] == 3 and not st["dup_row_in_fold"]
    assert sorted(r["relpath"] for r in recs).count(FOLDS[1][0][0]) == 1


def _set_cell(raw: Path, shas: dict, fold: int, line: int, column: int, value: str) -> dict:
    """Set one cell (0-based column, 0-based data line) of a synthetic fold CSV; returns the new pinned blob ids."""
    name = f"val_fold_{fold}_thresholding_2.csv"
    p = raw / "_downloads" / name
    lines = p.read_text().splitlines()
    cells = lines[line + 1].split(",")
    cells[column] = value
    lines[line + 1] = ",".join(cells)
    data = ("\n".join(lines) + "\n").encode()
    p.write_bytes(data)
    return {**shas, name: blob(data)}


# synthetic header ',username,sourcetile,imagename,cored,diffuse,CAA,negative,flag,notsure,source': column 0 is the index
@pytest.mark.parametrize("column,value,ok", [(0, "7", True), (1, "expert_1", False), (2, "other_tile", False),
                                             (7, "1.0", False), (9, "0.5", False), (10, "cw99-9", False)])
def test_a_repeat_must_equal_the_first_row_in_every_column_but_the_index(tmp_path, column, value, ok):
    """The dedup rule read from the source CSVs (2026-12-10, test_real_fold_repeats_are_the_same_rows): a repeated image
    is one record only when its row equals the first row in every column but the unnamed row-index column (the real
    repeats differ there only); a difference in any other column, scored or not, raises."""
    raw, shas = make_raw(tmp_path, folds={**FOLDS, 3: FOLDS[3] + [FOLDS[1][0]]})      # fold 3 line 1 repeats fold 1
    shas = _set_cell(raw, shas, 3, 1, column, value)
    if ok:
        recs, st = run(raw, shas)
        assert st["dup_row_across_folds"] == 1 and not st["dup_row_in_fold"]
        assert sorted(r["relpath"] for r in recs) == sorted(r["relpath"] for r in run(*make_raw(tmp_path / "b"))[0])
    else:
        with pytest.raises(AdapterError, match="different values in"):
            run(raw, shas)


def test_row_differences_ignores_only_the_index_column():
    first = {"": "0", "id": "", "imagename": "a/a_1_1_1.jpg", "cored": "1.0", "source": "a"}
    assert m.row_differences(first, dict(first, **{"": "1999"})) == []
    assert m.row_differences(first, dict(first, cored="1.00", source=" a ")) == ["cored"]      # text, not value, compared
    assert m.row_differences(first, {k: v for k, v in first.items() if k != "source"}) == ["source"]


def test_identical_repeat_inside_a_fold_counts_once(tmp_path):
    raw, shas = make_raw(tmp_path, folds={**FOLDS, 1: FOLDS[1] + FOLDS[1]})
    recs, st = run(raw, shas)
    assert len(recs) == 3 and st["dup_row_in_fold"] == 1
    raw, shas = make_raw(tmp_path / "b", folds={**FOLDS, 1: FOLDS[1] + [(FOLDS[1][0][0], 1.0, 0.0, 0.0)]})
    with pytest.raises(AdapterError):
        run(raw, shas)                                       # same image, other labels


def test_no_usable_split_reads_nothing(tmp_path, monkeypatch):
    raw, shas = make_raw(tmp_path)
    e = copy.deepcopy(E)
    e["adapter_args"]["label_files"] = shas
    e["split"]["use"] = ["val"]
    monkeypatch.setattr(m, "fold_rows", lambda *a: pytest.fail("the release was read"))
    assert list(iter_dataset(e, raw, tmp_path / "work", Counter(), source="raw")) == []


def test_member_selection():
    names = {"tile_seg/blobs/a/a_1_1_1.jpg", "tile_seg/blobs/a/a_1_1_2.jpg", "tile_seg/blobs/b/b_2_2_2.jpg"}
    assert fl.select(["a/a_1_1_1.jpg", "b/b_2_2_2.jpg", "a/a_1_1_1.jpg"], names) == [
        "tile_seg/blobs/a/a_1_1_1.jpg", "tile_seg/blobs/b/b_2_2_2.jpg"]
    with pytest.raises(ValueError):
        fl.select(["a/a_9_9_9.jpg"], names)


def test_registry_entry():
    a = E["adapter_args"]
    assert E["adapter"] == "custom" and E["source"]["download_group"] == "wong2022_amyloid" and E["split"]["use"] == ["train"]
    refs = E["source"]["download"]
    csvs = [r for r in refs if r["filename"].endswith(".csv")]
    assert sorted(r["filename"] for r in csvs) == sorted(a["label_files"]) and len(csvs) == 4
    assert all("2d204362569489b9ab4c861b6cb6c5b819659ada" in r["ref"] and "test" not in r["ref"] for r in csvs)
    (z,) = [r for r in refs if r["filename"] == "tile_seg.zip"]
    assert z["bytes"] == 21515070530 and z["ref"].startswith("https://files.osf.io/")
    assert a["classes"] == ["cored", "diffuse", "CAA"] and {lab["native"] for lab in E["labels"]} == set(a["classes"])
    assert a["expected_wsis"] == 14 and a["expected_images"] == [8880, 8880]            # the four fold CSVs (2026-12-07)
    assert a["threshold"] == 0.99 and all(lab["provenance"] for lab in E["labels"])
    lic = E["license"]
    assert lic["tier"] == "A" and lic["permission"] is None and lic["needs_human"].startswith("(0) LEDGER STAMP PENDING")
    assert E["mmbu_source_risk"] == "confirmed_source"


def test_ledger_row_matches_the_registry_and_is_not_agent_stamped():
    with open(LEDGER, newline="") as f:
        row = {r["dataset_id"]: r for r in csv.DictReader(f)}["wong2022_amyloid_consensus"]
    assert row["terms_hash"] == terms_hash(E) and row["tier"] == "A"
    assert row["status"] in {"pending", "approved"}              # approved only by the user's stamp
    assert row["status"] == "pending" or (row["approved_by"] and row["approved_date"])


def test_fetch_config_guard():
    x = load_config()["wong2022_amyloid"]["extract"]
    assert x["include_from"] == "fetch_lists/wong2022_members.json" and x["range_members"] is True


RAW = raw_dir(E)


@pytest.mark.skipif(not raw_available(RAW) or not (RAW / "tile_seg").is_dir(), reason="Wong images not on disk")
def test_real_folds():
    ctx = Context(E, RAW, RAW.parent / f"{RAW.name}__work", E["adapter_args"])
    rows = m.fold_rows(ctx)
    assert len(rows) == 8880 and len({n.split("/")[0] for n in rows}) == 14
    assert ctx.stats["dup_row_across_folds"] == 14243 - 8880 and not ctx.stats["dup_row_in_fold"]


SHARED_WSIS = {"25-3_UTSW_temporal_6E10": 1701, "cw17-41": 921, "NA49UCDtemporalgyri _4G8": 918,
               "NA46UCDtemporalgyri _4G8": 606, "NA42UCDtemporalgyri _4G8": 296}      # images in two or three fold files
FOLDS_ON_DISK = raw_available(RAW) and all((RAW / "_downloads" / n).is_file() for n in E["adapter_args"]["label_files"])


@pytest.mark.skipif(not FOLDS_ON_DISK, reason="Wong fold CSVs not on disk")
def test_real_fold_repeats_are_the_same_rows():
    """The dedup rule, read from the source CSVs (2026-12-10): the four files hold 14,243 rows naming 8,880 images; 4,438
    images are in one file, 3,521 in two and 921 in three, i.e. the images of the 5 WSIs that the validation parts of
    two or three cross-validation splits share. Each of the 5,363 repeated rows equals the image's first row in every
    column but the unnamed row index, and 3,366 of them differ there. The first repeat is val_fold_2 row 1151 (the row
    that stopped the adapter on registry-v1), an NA49 image also at val_fold_1 row 1999."""
    first, where, files_per_image, index_differs, rows = {}, {}, Counter(), 0, 0
    first_repeat = None
    for name in sorted(E["adapter_args"]["label_files"]):
        with open(RAW / "_downloads" / name, newline="") as f:
            for i, row in enumerate(csv.DictReader(f)):
                rows += 1
                img = row["imagename"]
                files_per_image[img] += 1
                if img in first:
                    assert m.row_differences(first[img], row) == [], (img, name, i + 2)
                    index_differs += first[img][m.INDEX_COLUMN] != row[m.INDEX_COLUMN]
                    first_repeat = first_repeat or (name, i + 2, img, where[img])
                else:
                    first[img], where[img] = row, (name, i + 2)
    assert rows == 14243 and len(first) == 8880 and index_differs == 3366
    assert Counter(files_per_image.values()) == {1: 4438, 2: 3521, 3: 921}
    assert dict(Counter(i.split("/")[0] for i, n in files_per_image.items() if n > 1)) == SHARED_WSIS
    assert first_repeat[:2] == ("val_fold_2_thresholding_2.csv", 1151)
    assert first_repeat[2].startswith("NA49UCDtemporalgyri _4G8/") and first_repeat[3] == ("val_fold_1_thresholding_2.csv", 1999)


@pytest.mark.skipif(not FOLDS_ON_DISK, reason="Wong fold CSVs not on disk")
def test_real_tang_case_slide_na42_is_in_the_training_folds():
    """docs/compliance.md section 4 (user approval 2026-12-06): Wong's training folds name NA42 (296 images, in folds 1
    and 3), so both entries train on Tang case 42 and WSI NA5002_2AB is NOT excluded from tang2019; no fold names the
    Tang hold-out slides NA6 or NA21."""
    ctx = Context(E, RAW, RAW.parent / f"{RAW.name}__work", E["adapter_args"])
    wsis = Counter(img.split("/")[0] for img in m.fold_rows(ctx))
    m.check_tang_overlap(ctx, wsis)
    assert ctx.stats["tang_case_slide:NA42:in_training_folds"] == 1 and wsis["NA42UCDtemporalgyri _4G8"] == 296
    assert not [k for k in ctx.stats if k.startswith("tang_holdout_slide") or k.endswith(":not_in_training_folds")]
    assert not {"NA6", "NA21"} & {s for w in wsis for s in m.SLIDE_ID.findall(w)}


def test_split_disclosure_cv_all_test():
    """The four training folds are all trained on; the phase-one test set and phase two never (ruling 2 of 2026-12-01)."""
    from package.model_card import split_disclosure, split_phrase
    d = split_disclosure(E)
    assert d["kind"] == "cv_all_test" and d["since"] == "2026-12-05" and "four cross-validation folds" in d["ruling"]
    assert split_phrase(E).startswith("official cross-validation folds, all used for training (the official test sets are "
                                      "never used); holdout by ")


# ---- Tang 2019 case overlap (user ruling 2026-12-04, 'Exclude 2 slides + hash') ----------------------------------------
NA6, NA42 = "NA6UCDtemporalgyri _4G8", "NA42UCDtemporalgyri _4G8"


def _folds_with(wsi: str) -> dict:
    return {**FOLDS, 3: [(f"{wsi}/{wsi}_2_3_4.jpg", 1.0, 0.0, 0.0)]}         # a third WSI in fold 3


def test_tang_holdout_slide_in_the_folds_is_dropped_by_training_exclude(tmp_path):
    from data_engine.build_shards import apply_exclusions
    raw, shas = make_raw(tmp_path, folds=_folds_with(NA6))
    recs, st = run(raw, shas, expected_wsis=3)
    assert st["tang_holdout_slide:NA6:in_training_folds_excluded"] == 1
    assert st["tang_case_slide:NA42:not_in_training_folds"] == 1
    assert f"wsi_{NA6}" in {r["group"] for r in recs}
    stats = Counter()
    kept = apply_exclusions(E, [r for r in recs if r["split"] == "train"] + [r for r in recs if r["split"] != "train"], stats)
    assert f"wsi_{NA6}" not in {r["group"] for r in kept} and stats["training_exclude:wong2022_tang_holdout_overlap.json:groups"] == 1
    assert {r["group"] for r in kept} == {r["group"] for r in recs} - {f"wsi_{NA6}"}


@pytest.mark.parametrize("broken", ["no_training_exclude", "pattern", "ids_file"])
def test_tang_holdout_slide_without_its_exclusion_stops_the_build(tmp_path, broken):
    raw, shas = make_raw(tmp_path, folds=_folds_with(NA6))
    e = copy.deepcopy(E)
    if broken == "no_training_exclude":
        del e["training_exclude"]
    elif broken == "pattern":
        e["training_exclude"]["pattern"] = r"(?<![A-Za-z0-9])cw\d+"
    else:
        e["training_exclude"]["ids_file"] = "no_such_list.json"
    with pytest.raises(AdapterError, match="NA6"):
        run(raw, shas, entry=e, expected_wsis=3)


def test_tang_training_case_slide_is_counted(tmp_path):
    raw, shas = make_raw(tmp_path, folds=_folds_with(NA42))
    recs, st = run(raw, shas, expected_wsis=3)
    assert st["tang_case_slide:NA42:in_training_folds"] == 1 and not st["tang_case_slide:NA42:not_in_training_folds"]
    assert f"wsi_{NA42}" in {r["group"] for r in recs}                        # NA42 is not excluded (ruling part c)


def test_tang_overlap_registry():
    import json as _json
    a = E["adapter_args"]["tang_overlap"]
    assert a == {"holdout_slides": ["NA6", "NA21"], "training_case_slides": {"NA42": 42}}
    te = E["training_exclude"]
    ids = _json.loads((m.FETCH_LISTS / te["ids_file"]).read_text())
    assert ids["ids"] == ["NA21", "NA6"] and ids["contained_in"] == ["wong2022_amyloid_consensus"]
    assert te["since"] == "2026-12-04" and "test" in te["reason"]
    for s in a["holdout_slides"]:
        assert m.excluded_slides(E, f"{s}UCDtemporalgyri _4G8") == {s}
    assert m.excluded_slides(E, NA42) == set() and m.excluded_slides(E, "NA60UCDtemporalgyri _4G8") == set()
    from package.model_card import EVAL_OVERLAP
    assert EVAL_OVERLAP.search(te["reason"])                                  # the card's evaluation-overlap wording


def test_tang_candidate_matches_are_recorded_not_excluded():
    """Verifier of 2026-12-06: NA42 / Tang CERAD-like hold-out case 15 and phase-two slide NA28 / Tang training case 26
    are candidate matches, not exclusions; since 2026-12-07 (Tang case-to-WSI map) they are recorded as weak candidates
    (the post-mortem intervals differ), with their Tang WSIs, and a precautionary exclusion is the user's call at the
    stamp. Both entries' needs_human name them, the notes of the hold lift (2026-12-10) record the stamp's answer (no
    precaution), and tang2019's version no longer calls its hold-out tiles 'never fetched' (they are read once for
    tang2019_test)."""
    import json as _json
    o = _json.loads((m.FETCH_LISTS / E["training_exclude"]["ids_file"]).read_text())
    pairs = {(p["wong"], p["tang_case"]): p for p in o["candidates"]["pairs"]}
    assert set(pairs) == {("NA42", 42), ("NA42", 25), ("NA42", 15), ("NA28", 26)}
    assert sorted(o["ids"]) == ["NA21", "NA6"] and E["adapter_args"]["tang_overlap"]["holdout_slides"] == ["NA6", "NA21"]
    assert "76.5 h" in pairs[("NA42", 15)]["disagree"] and "11 h" in pairs[("NA28", 26)]["disagree"]
    assert pairs[("NA28", 26)]["wong_partition"].startswith("phase two")
    assert {k: p["tang_wsi"] for k, p in pairs.items()} == {("NA42", 42): "NA5002_2AB", ("NA42", 25): "NA4133_2_AB",
                                                             ("NA42", 15): "NA4955-02_AB17-24", ("NA28", 26): "NA4229-02_AB"}
    for k in (("NA42", 15), ("NA28", 26)):
        assert pairs[k]["strength"].startswith("weak (post-mortem intervals differ); recorded, not excluded")
        assert "user's call at the stamp" in pairs[k]["if_same_case"]
    T = yaml.safe_load((DATASETS / "tang2019_amyloid_plaques.yaml").read_text())
    for entry in (E, T):
        nh = " ".join(entry["license"]["needs_human"].split())
        d = nh.split("(d) Two weak candidate case matches", 1)[1]
        assert "recorded and NOT excluded, because their post-mortem intervals differ" in d
        assert "case 15 = WSI NA4955-02_AB17-24" in d and "case 26 = WSI NA4229-02_AB" in d and "NA28" in d
        assert "A precautionary exclusion stays the user's call at the stamp" in d and "Question:" not in nh
        assert "none read so far" not in nh and "they stay unread until the user decides" not in nh
        assert "training_hold" not in entry                  # lifted 2026-12-10 (notes)
        lift = " ".join(entry["notes"].split()).split("TRAINING HOLD LIFTED 2026-12-10", 1)[1]
        assert "(3)(d)" in lift and "NA4229-02_AB" in lift and "of 2026-12-07 kept the default" in lift
    assert "training_exclude" not in T                       # nothing excluded from tang2019: NA42 is in Wong's training folds
    v = " ".join(T["version"].split())
    assert "never fetched" not in v.split("tiles/hold-out/")[1] and "reference set tang2019_test" in v


def test_tang_case_wsi_map_is_recorded_with_provenance_and_matches_the_registry():
    """The Tang case-to-WSI map read on 2026-12-06 with the user's approval (two keiserlab/plaquebox-paper CSVs, sha256 and
    repository commit recorded; Supplementary Table 1 cases 1-42 = the CSVs' first 42 rows, 42/42) is in fetch_lists, and
    its WSIs agree with the registry: training cases 42 and 26 are tang2019 training WSIs (wsi_tiles), hold-out case 25 is a
    tiled hold-out WSI of tang2019_test, and the CERAD-like hold-out cases (Dataset 3) are neither."""
    import json as _json
    import re as _re
    from data_engine.fetch_lists.tang2019_test_reference import HOLDOUT_TILES
    mp = _json.loads((m.FETCH_LISTS / "tang2019_case_wsi_map.json").read_text())
    src = mp["sources"]
    for name in ("WSI_CERAD.csv", "CNN_vs_CREAD.csv"):
        s = src[name]
        assert s["url"] == f"https://raw.githubusercontent.com/keiserlab/plaquebox-paper/master/data/CSVs/{name}"
        assert _re.fullmatch(r"[0-9a-f]{64}", s["sha256"]) and s["bytes"] > 0
    assert src["repo_commit"].startswith("36d8c17e799a3d46259b4dbf01d53fc1756ebf21") and "no image data" in src["fetched"]
    assert "42/42 rows" in mp["method"] and "user approval to read the two csvs before the stamp: 2026-12-06" in \
        mp["purpose"].lower()
    t1, t2 = mp["table1_case_to_wsi"], mp["table2_case_to_wsi"]
    assert (t1["42"], t1["26"], t1["25"]) == ("NA5002_2AB (train)", "NA4229-02_AB (train)", "NA4133_2_AB (hold out, tiled)")
    T = yaml.safe_load((DATASETS / "tang2019_amyloid_plaques.yaml").read_text())
    tiles = T["adapter_args"]["wsi_tiles"]
    assert tiles["NA5002_2AB"] == 1340 and "NA4229-02_AB" in tiles and "NA4133_2_AB" in HOLDOUT_TILES
    dataset3 = {w for ws in t2.values() for w in ws}
    assert t2["15"] == ["NA4955-02_AB17-24"] and not dataset3 & (set(tiles) | set(HOLDOUT_TILES))
    o = _json.loads((m.FETCH_LISTS / E["training_exclude"]["ids_file"]).read_text())
    assert "tang2019_case_wsi_map.json" in o["candidates"]["case_wsi_map"] and "42/42" in o["candidates"]["case_wsi_map"]
    assert "Recorded in docs/compliance.md section 4" in o["rule"] and "Proposed for" not in o["rule"]


def test_conditional_na42_exclusion_points_at_wsi_na5002_2ab(tmp_path, monkeypatch):
    """docs/compliance.md section 4 (user approval 2026-12-06): if Wong's training folds do not name NA42, Tang case 42's
    slide is excluded from tang2019 training. The case-to-WSI map identifies it as WSI NA5002_2AB; the overlap JSON, the
    comment that replaced tang2019's hold (lifted 2026-12-10) and both entries' needs_human point the conditional exclusion
    there, and the recorded exclusion, once applied, drops that WSI's record group and nothing else. It was not applied:
    Wong's training folds name NA42 (tang2019 notes of the lift)."""
    import json as _json
    import re as _re
    from data_engine import build_shards as B
    o = _json.loads((m.FETCH_LISTS / E["training_exclude"]["ids_file"]).read_text())
    mp = _json.loads((m.FETCH_LISTS / "tang2019_case_wsi_map.json").read_text())
    ce = o["candidates"]["conditional_exclusion"]
    assert (ce["wong"], ce["tang_case"], ce["tang_wsi"], ce["entry"]) == ("NA42", 42, "NA5002_2AB", "tang2019_amyloid_plaques")
    assert mp["table1_case_to_wsi"]["42"].split()[0] == ce["tang_wsi"] and ce["tang_wsi_training_tiles"] == 1340
    assert "tang_case_slide:NA42:not_in_training_folds" in ce["applies_if"] and "section 4" in ce["rule"]
    assert E["adapter_args"]["tang_overlap"]["training_case_slides"] == {"NA42": 42}      # the count the condition reads
    raw = (DATASETS / "tang2019_amyloid_plaques.yaml").read_text()
    T = yaml.safe_load(raw)
    comment = " ".join(ln[1:].strip() for ln in raw.splitlines() if ln.startswith("#"))
    lifted = " ".join(comment.split()).split("training_hold lifted 2026-12-10 (worktree refsets-1210). The hold", 1)[1]
    assert "not in them: WSI NA5002_2AB excluded here first" in lifted and "training_hold" not in T
    lift = " ".join(T["notes"].split()).split("TRAINING HOLD LIFTED 2026-12-10", 1)[1]
    assert "tang_case_slide:NA42:in_training_folds" in lift
    assert "conditional_exclusion of wong2022_tang_holdout_overlap.json is not applied" in lift
    for entry in (E, T):
        nh = " ".join(entry["license"]["needs_human"].split())
        assert "NA5002_2AB" in nh and "identify it first" not in nh and "once that folder is identified" not in nh
    pattern = _re.search(r"pattern (\S+)\);", ce["then"]).group(1)
    (tmp_path / "na42.json").write_text(_json.dumps({"ids": [ce["tang_wsi"]]}))
    monkeypatch.setattr(B, "FETCH_LISTS", tmp_path)
    t = dict(T, training_exclude={"ids_file": "na42.json", "pattern": pattern})
    recs = [{"group": f"wsi_{w}", "relpath": f"train/{w}/{w}_1_2.jpg_0.jpg", "split": "train"}
            for w in ("NA5002_2AB", "NA5001_2AB", "NA5003_2AB", "NA4229-02_AB")]
    stats = Counter()
    kept = B.apply_exclusions(t, recs, stats)
    assert [r["group"] for r in kept] == ["wsi_NA5001_2AB", "wsi_NA5003_2AB", "wsi_NA4229-02_AB"]
    assert stats["training_exclude:na42.json:groups"] == 1


CACHE = compact_root() / "wong2022_amyloid_consensus"


@pytest.mark.skipif(not (CACHE / "manifest.json").is_file(), reason="Wong compact cache not built")
def test_real_cache_counts():
    """Built 2026-12-10 (worktree w1b-micro; YAML notes): 8,096 records (diffuse 7,771, cored 169, CAA 156) of the 14 WSIs
    the folds name; 376 images without a class and 408 with two or three skipped; the 5,363 repeated rows recorded once;
    the default group-hash holdout (0.08 by WSI) holds out NA26 (438 records), so train 7,658 of 13 WSIs; the manifest
    counts NA42 in the training folds (the count tang2019's training_hold read before its lift of 2026-12-10); every image
    256 x 256; verify ok."""
    mf = json.loads((CACHE / "manifest.json").read_text())
    assert mf["records"] == 8096 and mf["splits"] == {"train": 7658, "holdout": 438} and mf["n_errors"] == 0
    st = mf["adapter_stats"]
    assert st["tang_case_slide:NA42:in_training_folds"] == 1 and "tang_case_slide:NA42:not_in_training_folds" not in st
    assert (st["dup_row_across_folds"], st["skip:no_class"], st["skip:multi_class"]) == (5363, 376, 408)
    assert not [k for k in st if k.startswith("tang_holdout_slide")]
    v = mf["verified"]
    assert v["ok"] is True and v["raw_records"] == v["cache_records"] == 8096 and not v["missing_in_cache"]
    recs = [json.loads(line) for line in open(CACHE / "records.jsonl")]
    assert Counter(r["labels"][0] for r in recs) == {"diffuse": 7771, "cored": 169, "CAA": 156}
    assert Counter((r["split"], r["labels"][0]) for r in recs) == {
        ("train", "diffuse"): 7336, ("train", "cored"): 166, ("train", "CAA"): 156, ("holdout", "diffuse"): 435,
        ("holdout", "cored"): 3}
    assert {r["group"] for r in recs if r["split"] == "holdout"} == {"wsi_NA26UCDtemporalgyri _4G8"}
    assert len({r["group"] for r in recs}) == 14 and Counter(r["group"] for r in recs)["wsi_NA42UCDtemporalgyri _4G8"] == 290
    assert {tuple(r["size"]) for r in recs} == {(256, 256)} and {r["official_split"] for r in recs} == {"train"}
