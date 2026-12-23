"""GastroHUN (gastrohun_stations): the registry entry and its pending ledger row; the adapter on a synthetic release (only
Train rows whose consensus value is a station code become records; Validation and Testing rows are set aside without any
use of their labels; NA and no-agreement rows are dropped; holdout by patient; no boxes and no count, so no counting row
can be made); the refusals (member review not recorded, drift, evaluation material or the whole archive on disk); the
member-list builder (only the split table, the image metadata and the selected Train images; nested archives, repeated
file names and missing images refused; the ledger gate before any request; an end-to-end build on in-memory zips); and
the fetch_config block handed to the integration worktree (every ref deferred while the member list does not exist).
Nothing here touches the network or real data."""
import copy
import csv
import hashlib
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

import pytest
import yaml
from PIL import Image

import data_engine.download  # noqa: F401  (bound to the real ledger gate before any test patches the ledger module)
from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import gastrohun as m
from data_engine.fetch_lists import gastrohun_members as gm
from data_engine.guard import ComplianceError
from data_engine.registry.ledger import DATASETS, load_ledger, terms_hash
from data_engine.registry.qa import check_entry
from data_engine.registry.validate import validate_entry

E = yaml.safe_load((DATASETS / "gastrohun_stations.yaml").read_text())
REVIEWED = {"no_agreement_values": [""]}          # as recorded at the member review of 2026-12-22
HEADER = ["", "num patient", "filename", "FG1 (Team A)", "FG2 (Team A)", "G1 (Team B)", "G2 (Team B)",
          "Complete agreement", "Triple agreement", "set_type"]                    # the file's spellings

# The fetch_config block handed over as scratch/v96_prep/fetch_blocks/gastrohun_stations.yaml (key = download group).
BLOCK = {"extract": {"include_from": "fetch_lists/gastrohun_members.json", "range_members": True, "range_workers": 2,
                     "into_stem": True,
                     "exclude": ["__MACOSX", "*/.DS_Store", ".DS_Store", "*/._*", "Labeled_Sequences*",
                                 "Videoendoscopies*"]}}


# ---- synthetic release ---------------------------------------------------------------------------------------------
def uid(i: int) -> str:
    return f"{i:08x}-3781-4fa9-b8f3-1ece0af92ebd.jpg"


# (patient, file, Complete, set_type): patients 7 and 8 train, 9 validation, 10 testing
ROWS = [("7", uid(1), "G1", "Train"), ("7", uid(2), "A5", "Train"), ("7", uid(3), "OTHERCLASS", "Train"),
        ("7", uid(4), "", "Train"), ("8", uid(5), "P6", "Train"), ("8", uid(6), "L3", "Train"),
        ("9", uid(7), "G2", "Validation"), ("9", uid(8), "", "Validation"), ("10", uid(9), "A1", "Test")]
TRAIN_STATIONS = {uid(1): "G1", uid(2): "A5", uid(5): "P6", uid(6): "L3"}
EXPECTED = {"train_rows": 6, "train_patients": 2, "val_patients": 1, "test_patients": 1, "train_labelled_rows": 5}


def table_text(rows=ROWS, header=HEADER) -> str:
    f = io.StringIO()
    w = csv.writer(f)
    w.writerow(header)
    for p, name, complete, split in rows:
        rec = {"num patient": p, "filename": name, "set_type": split,
               **{h: complete for h in HEADER if "Team" in h or "agreement" in h}}
        w.writerow([rec.get(h, "") for h in header])
    return f.getvalue()


def make_raw(tmp: Path, rows=ROWS, images=None, folder="Labeled Images/Labeled Images/A1") -> Path:
    raw = tmp / "raw"
    t = raw / "official_splits" / "official_splits" / "image_classification.csv"
    t.parent.mkdir(parents=True)
    t.write_text(table_text(rows))
    d = raw / folder
    d.mkdir(parents=True)
    for k, name in enumerate(sorted(TRAIN_STATIONS) if images is None else images):
        Image.new("RGB", (9, 7), (10 * k, 40, 90)).save(d / name, format="JPEG")
    return raw


def entry(**over) -> dict:
    e = copy.deepcopy(E)
    e["adapter_args"].update({**REVIEWED, "expected": EXPECTED, **over})
    return e


def run(raw: Path, e=None):
    stats = Counter()
    return list(iter_dataset(e or entry(), raw, raw.parent / "work", stats, source="raw")), stats


# ---- registry and ledger -------------------------------------------------------------------------------------------
def test_registry_entry():
    assert validate_entry(E, "gastrohun_stations") == []
    assert check_entry(E, "gastrohun_stations.yaml") == []                 # registry QA: no warning
    assert E["adapter"] == "custom" and E["source"]["download_group"] == "gastrohun" == gm.GROUP
    assert E["split"]["use"] == ["train"] and E["split"]["group_key"] == "patient_id"
    assert E.get("role", "train") == "train" and E["mmbu_source_risk"] == "possible_source"
    lic = E["license"]
    assert lic["tier"] == "A" and lic["terms"].startswith("CC BY 4.0") and lic["permission"] is None
    assert lic["needs_human"].startswith("(0) LEDGER STAMP PENDING")
    refs = [(r["method"], r["ref"], r["filename"], r["bytes"], r["md5"]) for r in E["source"]["download"]]
    assert refs == [
        ("http", "https://ndownloader.figshare.com/files/50007975", "official_splits.zip", 416311,
         "b7aeab61da4b1ef85b749af99ffec9e0"),
        ("http", "https://ndownloader.figshare.com/files/50007972", "metadata.zip", 2081802,
         "9e3001f561944b3293b4ef0b10b6499c"),
        ("http", "https://ndownloader.figshare.com/files/50010117", "Labeled Images.zip", 2820524449,
         "0d6b48a36a21388123cc5d0231dbd362")]
    # the 7 Labeled_Sequences and 7 Videoendoscopies archives (figshare files 50007978 ... 50014158) are no refs
    for fid in (50007978, 50007987, 50007990, 50007999, 50008008, 50008014, 50010132, 50009943, 50010063, 50012598,
                50012661, 50013072, 50014107, 50014158):
        assert str(fid) not in json.dumps(E["source"])
    assert terms_hash(E) == "a5adef54bb5a"            # the drafter's provisional hash: the blocks are unchanged


def test_ledger_row_pending_or_human_stamped():
    row = load_ledger()["gastrohun_stations"]
    assert row["terms_hash"] == terms_hash(E) and row["tier"] == "A" and row["status"] in ("pending", "approved")
    assert bool(row["approved_by"]) == bool(row["approved_date"]) == (row["status"] == "approved")
    assert row["host"] == "doi.org ndownloader.figshare.com" and row["split_policy"] == "use=train; group=patient_id"


def test_labels_are_the_22_stations_with_generic_distinct_names():
    from data_engine.render import LATERALITY
    labs = E["labels"]
    assert [lab["native"] for lab in labs] == list(m.STATIONS) and len(m.STATIONS) == 22
    targets = [lab["target"] for lab in labs]
    assert len(set(targets)) == 22 and all(t == t.lower() for t in targets)
    assert all(lab["target"] in lab["renderings"] for lab in labs)
    walls = {"G": "greater curvature", "A": "anterior wall", "L": "lesser curvature", "P": "posterior wall"}
    regions = {"1": "antrum", "2": "lower gastric body", "3": "upper-middle gastric body (anterograde view)",
               "4": "fundus and cardia", "5": "upper-middle gastric body (retroflex view)", "6": "gastric incisura"}
    for lab in labs:
        code = lab["native"]
        assert lab["target"] == f"{walls[code[0]]} of the {regions[code[1]]}"
        assert f"photo {m.STATIONS.index(code) + 1}-{code}" in lab["provenance"]     # the descriptor's photo order
        assert not any(LATERALITY.search(s) for s in [lab["target"], *lab["renderings"], *lab["synonyms"]])
    assert E["tasks"] == [E["tasks"][0]] and E["tasks"][0]["type"] == "ungrounded_classification"
    md = E["metadata"]
    assert (md["modality"], md["submodality"], md["body_part"], md["medical_domain"]) == (
        "endoscopy", "gastroscopy", "stomach", ["gastroenterology"])


def test_no_name_of_one_station_describes_another():
    """Audit follow-up (2026-12-22): without the view, 'anterior wall of the upper-middle gastric body' fits A3 and A5
    (likewise L and P), so A3, L3 and P3 carry the view in every rendering; no string is shared by two stations."""
    import re
    labs = {lab["native"]: lab for lab in E["labels"]}
    owner: dict[str, str] = {}
    for code, lab in labs.items():
        for s in {lab["target"], *lab["renderings"], *lab["synonyms"]}:
            assert owner.setdefault(s, code) == code, s
    for w in "ALP":
        for code in (w + "3", w + "5"):
            assert all(re.search(r"anterograde|retroflex|forward view|SSS station", s)
                       for s in [*labs[code]["renderings"], *labs[code]["synonyms"]]), code
        assert labs[w + "3"]["renderings"] == [labs[w + "3"]["target"]]


def test_registered_adapter_args():
    a = E["adapter_args"]
    assert a["no_agreement_values"] == [""]                  # recorded at the member review of 2026-12-22
    assert a["columns"] == {"patient": "num patient", "image": "filename", "split": "set_type",
                            "label": "Complete agreement"}
    assert a["split_values"] == {"Train": "train", "Validation": "val", "Test": "test"}
    assert a["drop_values"] == ["OTHERCLASS"] and a["holdout_frac"] == 0.08
    assert a["expected"] == {"train_rows": 6165, "train_patients": 270, "val_patients": 58, "test_patients": 59,
                             "train_labelled_rows": 3722}
    assert a["images_root"] == "Labeled Images" and a["split_csv_glob"].startswith("official_splits/")
    assert "_downloads/Labeled Images.zip" in a["never_open"]


# ---- adapter ---------------------------------------------------------------------------------------------------------
def test_refuses_until_the_member_review(tmp_path):
    raw = make_raw(tmp_path)
    with pytest.raises(AdapterError, match="member review"):
        run(raw, entry(no_agreement_values=None))


def test_records_are_train_station_rows_grouped_by_patient(tmp_path):
    raw = make_raw(tmp_path)
    recs, st = run(raw)
    got = {Path(r["image"]).name: r["labels"] for r in recs}
    assert got == {k: [v] for k, v in TRAIN_STATIONS.items()}
    for r in recs:
        assert r["official_split"] == "train" and r["split"] in ("train", "holdout")
        assert r["boxes"] == [] and r["count"] is None and r["mask"] is None        # READY 19: nothing to count
        assert r["relpath"].startswith("Labeled Images/")
    by_patient = {}
    for r in recs:
        by_patient.setdefault(r["group"], set()).add(r["split"])
    assert set(by_patient) == {"patient_7", "patient_8"} and all(len(s) == 1 for s in by_patient.values())
    assert st["table:train:dropped"] == 1 and st["table:train:no_agreement"] == 1 and st["table:rows:val"] == 2
    assert st["station:G1"] == 1 and st["records"] == 4


def test_evaluation_rows_labels_are_never_used(tmp_path):
    rows = [r if r[3] == "Train" else (r[0], r[1], "NOT A LABEL", r[3]) for r in ROWS]
    raw = make_raw(tmp_path, rows=rows)
    recs, st = run(raw)
    assert len(recs) == 4 and not [k for k in st if "NOT A LABEL" in k]


def test_no_usable_split_reads_nothing(tmp_path, monkeypatch):
    raw = make_raw(tmp_path)
    e = entry()
    e["split"]["use"] = ["val"]
    monkeypatch.setattr(m, "training_rows", lambda *a, **k: pytest.fail("the split table was read"))
    assert run(raw, e)[0] == []


def test_paper_spelling_of_na_is_refused(tmp_path):
    """The file spells the unqualified class OTHERCLASS; a value 'NA' would mean a different file."""
    rows = [(r[0], r[1], "NA", r[3]) if r[2] == "OTHERCLASS" else r for r in ROWS]
    with pytest.raises(AdapterError, match="'NA'"):
        run(make_raw(tmp_path, rows=rows))


def test_recorded_review_matches_the_paper_counts():
    rv = json.loads(gm.REVIEW.read_text())
    t = rv["table"]
    assert rv["training_rows_check"] == "passed" and rv["images_archive_nested_archives"] == []
    assert rv["images_archive_suffixes"] == {".jpg": 8834} and t["unknown_set_type_values"] == []
    assert t["set_type_rows"] == {"Train": 6165, "Validation": 1316, "Test": 1353}
    assert t["set_type_patients"] == {"Train": 270, "Validation": 58, "Test": 59}
    c = t["train_value_counts"]["Complete agreement"]
    assert set(c) == {*m.STATIONS, "OTHERCLASS", ""}
    assert sum(c.values()) - c[""] == 3722 and sum(c[s] for s in m.STATIONS) == 3641 and c["OTHERCLASS"] == 81
    assert rv["selected_train_images_with_member"] == 3641


@pytest.mark.parametrize("problem", ["set_type", "label_value", "patient_two_splits", "duplicate_row", "column",
                                     "expected", "eval_image_on_disk", "missing_image", "two_files_one_name",
                                     "archive_on_disk", "video_folder", "natives", "no_table", "two_tables",
                                     "overlap_values"])
def test_drift_raises(tmp_path, problem):
    rows, images, e = list(ROWS), None, entry()
    if problem == "set_type":
        rows[0] = ("7", uid(1), "G1", "Training")
    elif problem == "label_value":
        rows[0] = ("7", uid(1), "G7", "Train")
    elif problem == "patient_two_splits":
        rows[6] = ("8", uid(7), "G2", "Validation")
    elif problem == "duplicate_row":
        rows.append(("8", uid(1), "G1", "Train"))
    elif problem == "expected":
        e = entry(expected={**EXPECTED, "train_rows": 6165})
    elif problem == "eval_image_on_disk":
        images = sorted(TRAIN_STATIONS) + [uid(7)]
    elif problem == "missing_image":
        images = sorted(TRAIN_STATIONS)[1:]
    elif problem == "natives":
        e["labels"] = e["labels"][:-1]
    elif problem == "overlap_values":
        e = entry(no_agreement_values=["OTHERCLASS"])
    raw = make_raw(tmp_path, rows=rows, images=images)
    if problem == "column":
        t = next(raw.glob(E["adapter_args"]["split_csv_glob"]))
        t.write_text(table_text(rows, header=[h if h != "set_type" else "split" for h in HEADER]))
    elif problem == "two_files_one_name":
        d = raw / "Labeled Images" / "Labeled Images" / "G1"
        d.mkdir()
        (d / uid(1)).write_bytes((raw / "Labeled Images" / "Labeled Images" / "A1" / uid(1)).read_bytes())
    elif problem == "archive_on_disk":
        (raw / "_downloads").mkdir()
        (raw / "_downloads" / "Labeled Images.zip").write_bytes(b"PK")
    elif problem == "video_folder":
        (raw / "Videoendoscopies_Group1_Patients_7-103").mkdir()
    elif problem == "no_table":
        next(raw.glob(E["adapter_args"]["split_csv_glob"])).unlink()
    elif problem == "two_tables":
        (raw / "official_splits" / "image_classification.csv").write_text(table_text(rows))
    with pytest.raises(AdapterError):
        run(raw, e)


def test_holdout_is_by_patient_and_keyed_by_the_download_group():
    from data_engine.adapters.core import Context
    ctx = Context(E, Path("/nonexistent"), Path("/nonexistent"), E["adapter_args"])
    split = {p: ctx.assign(f"patient_{p}") for p in range(1, 400)}
    held = sum(s == "holdout" for s in split.values())
    assert 10 <= held <= 60                                  # about 8% of 399 patients
    e2 = copy.deepcopy(E)
    e2["id"] = "other_id"                                    # the key is the download group, not the entry id
    assert all(Context(e2, Path("/x"), Path("/x"), E["adapter_args"]).assign(f"patient_{p}") == split[p]
               for p in range(1, 400))


# ---- member-list builder --------------------------------------------------------------------------------------------
IMAGE_MEMBERS = [f"Labeled Images/{c}/{uid(i)}" for i, c in ((1, "G1"), (2, "A5"), (3, "NA"), (4, "G1"), (5, "P6"),
                                                              (6, "L3"), (7, "G2"), (8, "A3"), (9, "A1"))]


def test_select_images_keeps_only_the_wanted_train_images():
    names = ["Labeled Images/", "__MACOSX/Labeled Images/._x.jpg", "Labeled Images/.DS_Store"] + IMAGE_MEMBERS
    keep, counts = gm.select_images(names, set(TRAIN_STATIONS))
    assert keep == sorted(f"Labeled Images/{c}/{n}" for n, c in TRAIN_STATIONS.items())
    assert counts["images_total"] == 9 and counts["images_selected"] == 4


@pytest.mark.parametrize("problem", ["nested", "repeated_name", "missing"])
def test_select_images_refuses(problem):
    names, wanted = list(IMAGE_MEMBERS), set(TRAIN_STATIONS)
    if problem == "nested":
        names.append("Labeled Images/G1.zip")
    elif problem == "repeated_name":
        names.append(f"Labeled Images/A2/{uid(5)}")
    else:
        wanted.add(uid(99))
    with pytest.raises(ValueError):
        gm.select_images(names, wanted)


def test_one_member_and_assemble():
    assert gm.one_member(["x/", "x/image_classification.csv", "x/sequence_classification.csv",
                          "__MACOSX/x/._image_classification.csv"], gm.SPLIT_TABLE, gm.SPLITS_ZIP) == \
        "x/image_classification.csv"
    with pytest.raises(ValueError):
        gm.one_member(["a/image_classification.csv", "b/image_classification.csv"], gm.SPLIT_TABLE, gm.SPLITS_ZIP)
    archives = {gm.SPLITS_ZIP: ["s/image_classification.csv"], gm.METADATA_ZIP: ["m/gastrohun-image-metadata.json"],
                gm.IMAGES_ZIP: IMAGE_MEMBERS}
    names = gm.assemble("s/image_classification.csv", "m/gastrohun-image-metadata.json", IMAGE_MEMBERS[:2], archives)
    assert names == sorted(["s/image_classification.csv", "m/gastrohun-image-metadata.json", *IMAGE_MEMBERS[:2]])
    archives[gm.METADATA_ZIP] = ["m/gastrohun-image-metadata.json", "s/image_classification.csv"]
    with pytest.raises(ValueError):                          # a listed name in two archives
        gm.assemble("s/image_classification.csv", "m/gastrohun-image-metadata.json", [], archives)


def test_review_never_counts_an_evaluation_label():
    rows = [r if r[3] == "Train" else (r[0], r[1], "EVAL_ONLY", r[3]) for r in ROWS]
    rv = gm.review_table(table_text(rows), {**E["adapter_args"], **REVIEWED})
    assert rv["set_type_rows"] == {"Train": 6, "Validation": 2, "Test": 1}
    assert rv["set_type_patients"] == {"Train": 2, "Validation": 1, "Test": 1}
    assert "EVAL_ONLY" not in json.dumps(rv["train_value_counts"])
    assert rv["train_value_counts"]["Complete agreement"] == {"": 1, "A5": 1, "G1": 1, "L3": 1, "OTHERCLASS": 1, "P6": 1}


def _no_request(*a, **k):
    pytest.fail("a request was made before the ledger gate")


def test_build_calls_the_ledger_gate_before_any_request(monkeypatch):
    calls = []

    def gate(dataset_id, url, *a, **k):
        calls.append((dataset_id, url))
        raise ComplianceError(f"{dataset_id}: ledger row is pending")
    monkeypatch.setattr("data_engine.registry.ledger.assert_download_allowed", gate)
    monkeypatch.setattr("data_engine.fetchers.figshare_file_source", _no_request)
    for review in (False, True):
        with pytest.raises(ComplianceError):
            gm.build(review=review)
    assert calls == [("gastrohun_stations", "https://ndownloader.figshare.com/files/50007975")] * 2


def test_unstamped_row_stops_the_build(monkeypatch):
    if (load_ledger().get("gastrohun_stations") or {}).get("status") == "approved":
        pytest.skip("the row is stamped: the gate lets the build through")
    monkeypatch.setattr("data_engine.fetchers.figshare_file_source", _no_request)
    with pytest.raises(ComplianceError):
        gm.build()


def _zip_bytes(members: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in members.items():
            z.writestr(name, data)
    return buf.getvalue()


def fake_release(monkeypatch, reviewed=True):
    """In-memory zips served through a fake figshare_file_source; the entry's refs carry their sizes and md5s."""
    zips = {gm.SPLITS_ZIP: _zip_bytes({"official_splits/image_classification.csv": table_text(),
                                       "official_splits/sequence_classification.csv": "x"}),
            gm.METADATA_ZIP: _zip_bytes({"metadata/gastrohun-image-metadata.json": "{}",
                                         "metadata/gastrohun-videoendoscopy-metadata.json": "{}"}),
            gm.IMAGES_ZIP: _zip_bytes({n: b"jpeg" for n in IMAGE_MEMBERS})}
    e = entry() if reviewed else entry(no_agreement_values=None)
    by_url = {}
    for ref in e["source"]["download"]:
        data = zips[ref["filename"]]
        ref.update(bytes=len(data), md5=hashlib.md5(data).hexdigest())
        by_url[ref["ref"]] = data
    gate = []
    monkeypatch.setattr("data_engine.registry.ledger.load_entries", lambda *a, **k: {"gastrohun_stations": e})
    monkeypatch.setattr("data_engine.registry.ledger.assert_download_allowed", lambda i, u, *a, **k: gate.append(u))

    def source(url, *a, **k):
        assert gate and len(gate) % 3 == 0, "a request before all three gates of a build passed"
        data = by_url[url]
        return (lambda s, t: data[s:t + 1]), len(data)
    monkeypatch.setattr("data_engine.fetchers.figshare_file_source", source)
    monkeypatch.setattr("data_engine.fetchers.load_config", lambda: {"gastrohun": copy.deepcopy(BLOCK)})
    return e


def test_build_lists_only_the_split_table_image_metadata_and_selected_train_images(monkeypatch):
    fake_release(monkeypatch)
    data = gm.build()
    want = sorted(["official_splits/image_classification.csv", "metadata/gastrohun-image-metadata.json",
                   *[f"Labeled Images/{c}/{n}" for n, c in TRAIN_STATIONS.items()]])
    assert data["members"] == want and data["n_members"] == 6
    assert data["table_counts"]["train:station"] == 4 and data["image_counts"]["images_selected"] == 4
    from data_engine.download import names_sha256
    assert data["sha256_of_names"] == names_sha256(want)
    assert not [n for n in data["members"] if uid(7) in n or uid(8) in n or uid(9) in n]      # no evaluation image


def test_build_refuses_before_the_member_review_and_review_reports(monkeypatch):
    fake_release(monkeypatch, reviewed=False)
    with pytest.raises(SystemExit, match="review"):
        gm.build()
    rv = gm.build(review=True)
    assert rv["split_table_member"] == "official_splits/image_classification.csv"
    assert rv["images_archive_members"] == 9 and rv["images_archive_nested_archives"] == []
    assert rv["table"]["unknown_set_type_values"] == [] and rv["training_rows_check"].startswith("AdapterError")


def test_build_refuses_a_different_file(monkeypatch):
    e = fake_release(monkeypatch)
    e["source"]["download"][2]["bytes"] += 1
    with pytest.raises(SystemExit, match="bytes"):
        gm.build()


@pytest.mark.parametrize("block", [{}, {"extract": {**BLOCK["extract"], "range_members": False}},
                                   {"extract": {**BLOCK["extract"], "into_stem": False}}])
def test_build_refuses_without_the_reviewed_fetch_config_block(monkeypatch, block):
    fake_release(monkeypatch)
    monkeypatch.setattr("data_engine.fetchers.load_config", lambda: {"gastrohun": block})
    monkeypatch.setattr("data_engine.fetchers.figshare_file_source", _no_request)
    with pytest.raises(SystemExit, match="fetch_config"):
        gm.build()


def test_build_refuses_a_listed_member_that_the_extract_rules_exclude(monkeypatch):
    fake_release(monkeypatch)
    blk = copy.deepcopy(BLOCK)
    blk["extract"]["exclude"].append("metadata/*")
    monkeypatch.setattr("data_engine.fetchers.load_config", lambda: {"gastrohun": blk})
    with pytest.raises(SystemExit, match="exclude"):
        gm.build()


# ---- fetch_config --------------------------------------------------------------------------------------------------
def test_downloader_defers_every_ref_until_the_member_list_exists(tmp_path, monkeypatch):
    from data_engine import download as d
    monkeypatch.setattr("data_engine.fetchers.load_config", lambda: {"gastrohun": BLOCK})
    monkeypatch.setattr(d, "include_path", lambda cfg: tmp_path / "not_built.json")
    monkeypatch.setattr(d, "fetch_http", lambda *a, **k: pytest.fail("a file was fetched"))
    monkeypatch.setattr("data_engine.fetchers.remote_zip_members", lambda *a, **k: pytest.fail("a member was fetched"))
    row = {"dataset_id": "gastrohun_stations", "status": "approved", "approved_by": "test", "approved_date": "2026-12-21",
           "terms_hash": terms_hash(E)}                     # in-memory only: the real ledger row stays pending
    log = d.download_dataset("gastrohun_stations", raw_root=tmp_path, ledger={"gastrohun_stations": row},
                             entries={"gastrohun_stations": E})
    assert len(log["deferred"]) == 3 and not log["files"] and not log["flags"]
    assert all("include_from" in x for x in log["deferred"])


def test_fetch_config_block_once_merged():
    from data_engine.download import _extract_cfg
    cfg = _extract_cfg("gastrohun")
    if not cfg:
        pytest.skip("fetch_config block not merged yet (handed over as scratch/v96_prep/fetch_blocks)")
    assert cfg == BLOCK["extract"]
    assert cfg["include_from"] == "fetch_lists/" + gm.OUT.name
