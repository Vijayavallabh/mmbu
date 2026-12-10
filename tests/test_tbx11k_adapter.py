"""TBX11K (tbx11k_cxr_class, tbx11k_tb_area): registry entries, ledger rows, the after-stamp member-list builder (training
images only, chosen by the release's training list; never validation, imgs/test or imgs/extra; the ledger gate comes before
any request) and its range-request config, and the adapter on a synthetic release: the training list decides the records,
folder classes, COCO boxes on TB images, and the list, category, box, validation-image and test-material guards. The
real-data test runs once the members are fetched."""
import copy
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, compact_root, iter_dataset, raw_available
from data_engine.adapters.custom import tbx11k as m
from data_engine.adapters.custom.identical_files import identical_groups, natural_key, sha256_file
from data_engine.download import _excluded, _extract_cfg, raw_dir
from data_engine.fetch_lists import tbx11k_members as tm
from data_engine.guard import ComplianceError
from data_engine.registry.ledger import DATASETS, load_ledger, terms_hash
from data_engine.registry.validate import validate_entry
from package.model_card import split_phrase

IDS = ("tbx11k_cxr_class", "tbx11k_tb_area")
ENTRIES = {i: yaml.safe_load((DATASETS / f"{i}.yaml").read_text()) for i in IDS}


@pytest.mark.parametrize("eid", IDS)
def test_registry_entry(eid):
    e = ENTRIES[eid]
    assert validate_entry(e, eid) == []
    assert e["source"]["download_group"] == "tbx11k" and e["split"]["use"] == ["train"]
    lic = e["license"]
    assert lic["tier"] == "A" and lic["terms"].startswith("CC BY 4.0") and lic["permission"] is None
    assert lic["needs_human"].startswith("(0) LEDGER STAMP PENDING") and "tbx11k_cxr_class + tbx11k_tb_area" in lic["needs_human"]
    (ref,) = e["source"]["download"]
    assert ref["bytes"] == tm.ARCHIVE_BYTES and "1r-oNYTPiPCOUzSjChjCIYTdkjBTugqxR" in ref["ref"]
    assert tm.CD_NAMES_SHA256[:8] in e["version"]
    a = e["adapter_args"]
    assert a["mode"] == {"tbx11k_cxr_class": "class", "tbx11k_tb_area": "tb_area"}[eid]
    assert {"TBX11K/imgs/test", "TBX11K/lists/TBX11K_val.txt", "TBX11K/annotations/json/TBX11K_val.json"} <= set(a["never_open"])
    assert {k: int(v) for k, v in a["expected"].items()} == tm.TRAIN_COUNTS
    assert [lab["native"] for lab in e["labels"]] == (list(m.FOLDERS) if eid.endswith("class") else list(m.BOX_NATIVES))
    # targets are the dataset-native strings (fix of 2026-12-05); the project page's class names are synonyms
    assert all(lab["target"] == lab["native"] for lab in e["labels"])
    readable = {"health": "healthy", "sick": "sick & non-TB", "tb": "TB", "ActiveTuberculosis": "active tuberculosis",
                "ObsoletePulmonaryTuberculosis": "obsolete pulmonary tuberculosis"}
    assert all(readable[lab["native"]] in lab["synonyms"] for lab in e["labels"])
    assert split_phrase(e) == "official training split; holdout by image"


@pytest.mark.parametrize("eid", IDS)
def test_ledger_row_pending_or_human_stamped(eid):
    row = load_ledger()[eid]
    assert row["terms_hash"] == terms_hash(ENTRIES[eid]) and row["tier"] == "A" and row["status"] in ("pending", "approved")
    assert bool(row["approved_by"]) == bool(row["approved_date"]) == (row["status"] == "approved")


# ---- after-stamp member list ---------------------------------------------------------------------------------------------
def archive_names():
    names = ["TBX11K/", "TBX11K/README.md", "TBX11K/TBX11K_CVPR2020.pdf", "TBX11K/lists/TBX11K_train.txt",
             "TBX11K/lists/TBX11K_val.txt", "TBX11K/lists/all_test.txt", "TBX11K/lists/TBX11K_trainval.txt",
             "TBX11K/annotations/json/TBX11K_train.json", "TBX11K/annotations/json/TBX11K_val.json",
             "TBX11K/annotations/json/all_test.json", "TBX11K/annotations/xml/tb0001.xml", "TBX11K/code/make_json_anno.py",
             "TBX11K/imgs/test/unknown_1.png", "TBX11K/imgs/extra/da+db/train/x.png", "TBX11K/imgs/health/"]
    for folder, prefix in tm.FOLDERS.items():
        names += [f"TBX11K/imgs/{folder}/{prefix}{i:04d}.png" for i in range(1, tm.FOLDER_COUNTS[folder] + 1)]
    return names


def train_text(drop=0, extra=()):
    lines = [f"{folder}/{prefix}{i:04d}.png" for folder, prefix in tm.FOLDERS.items()
             for i in range(1, tm.TRAIN_COUNTS[folder] + 1)]
    return "\n".join(lines[drop:] + list(extra)) + "\n"


def test_member_list_is_the_training_list_only():
    keep, counts = tm.select(archive_names(), train_text())
    assert len(keep) == 6600 + 3 and set(tm.DOCS) <= set(keep)
    assert not [n for n in keep if "_val" in n or "/test/" in n or "/extra/" in n or "all_" in n or "trainval" in n]
    assert counts["train:health"] == counts["train:sick"] == 3000 and counts["train:tb"] == 600
    assert counts["skipped:validation_images"] == 1800
    assert "TBX11K/imgs/health/h3001.png" not in keep and "TBX11K/imgs/tb/tb0600.png" in keep   # h3001: a validation image here
    cfg = _extract_cfg("tbx11k")
    assert not [n for n in keep if _excluded(n, cfg["exclude"])]


@pytest.mark.parametrize("problem", ["outside_folder", "repeat", "count", "absent", "odd_member"])
def test_member_list_drift_raises(problem):
    names, text = archive_names(), train_text()
    if problem == "outside_folder":
        text = train_text(extra=["extra/x.png"])
    if problem == "repeat":
        text = train_text(extra=["health/h0001.png"])
    if problem == "count":
        text = train_text(drop=1)
    if problem == "absent":
        text = train_text(drop=1, extra=["health/h9999.png"])
    if problem == "odd_member":
        names = names + ["TBX11K/imgs/tb/odd.jpg"]
    with pytest.raises(ValueError):
        tm.select(names, text)


def test_builder_stops_at_the_ledger_gate_before_any_request(monkeypatch):
    if load_ledger()["tbx11k_cxr_class"]["status"] == "approved":
        pytest.skip("row stamped: the builder may now read the archive")
    import data_engine.fetchers as f

    def no_request(*a, **k):
        raise AssertionError("a request was made before the ledger gate")
    monkeypatch.setattr(f, "_pinned_range", no_request)
    monkeypatch.setattr(f, "_RangeFile", no_request)
    with pytest.raises(ComplianceError):
        tm.build()


def test_member_list_built_after_the_stamp():
    """fetch_lists/tbx11k_members.json, built 2026-12-07 (worktree w1b-xray) after the user's stamp by the ledger-gated
    builder: the 6,600 images of the release's TBX11K_train.txt plus the three documents, and nothing else."""
    d = json.loads(tm.OUT.read_text())
    members = d["members"]
    assert d["archive_bytes"] == tm.ARCHIVE_BYTES and d["archive_members"] == tm.CD_ENTRIES
    assert d["cd_names_sha256"] == tm.CD_NAMES_SHA256 and d["n_members"] == len(members) == 6603
    assert d["sha256_of_names"] == __import__("hashlib").sha256("\n".join(members).encode()).hexdigest()
    assert d["counts"] == {"train:health": 3000, "train:sick": 3000, "train:tb": 600, "docs": 3,
                           "skipped:validation_images": 1800, "skipped:other_files": 4698}
    assert set(tm.DOCS) <= set(members) and len(set(members)) == len(members)
    imgs = [n for n in members if n not in tm.DOCS]
    assert all(tm.IMAGE.match(n) for n in imgs)
    assert Counter(n.split("/")[2] for n in imgs) == tm.TRAIN_COUNTS
    cfg = _extract_cfg("tbx11k")
    assert not [n for n in members if _excluded(n, cfg["exclude"])]
    assert not [n for n in members if "_val" in n or "/test/" in n or "/extra/" in n or "all_" in n or "trainval" in n]


def test_fetch_config_requests_only_listed_members():
    cfg = _extract_cfg("tbx11k")
    assert cfg["range_members"] is True and cfg["include_from"] == "fetch_lists/tbx11k_members.json"
    for name in ("TBX11K/imgs/test/unknown_1.png", "TBX11K/imgs/extra/mc+shenzhen/train/x.png",
                 "TBX11K/annotations/json/all_test.json", "TBX11K/lists/all_test.txt", "TBX11K/lists/TBX11K_val.txt",
                 "TBX11K/annotations/json/TBX11K_val.json", "TBX11K/lists/TBX11K_trainval.txt",
                 "TBX11K/annotations/xml/tb0001.xml", "TBX11K/TBX11K_CVPR2020.pdf"):
        assert _excluded(name, cfg["exclude"]), name


# ---- synthetic release ---------------------------------------------------------------------------------------------------
def make_raw(tmp: Path, boxes=None, extra_list=()) -> Path:
    raw = tmp / "raw"
    base = raw / "TBX11K"
    train = ["health/h1.png", "health/h2.png", "sick/s1.png", "tb/tb1.png", "tb/tb2.png", *extra_list]
    for i, rel in enumerate(train):                    # distinct images: class mode hashes every one (copy rule)
        (base / "imgs" / rel).parent.mkdir(parents=True, exist_ok=True)
        Image.new("L", (64, 64), 30 + 25 * i).save(base / "imgs" / rel)
    (base / "lists").mkdir()
    (base / "lists" / "TBX11K_train.txt").write_text("\n".join(train) + "\n")
    (base / "annotations" / "json").mkdir(parents=True)
    images = [{"id": i, "file_name": r, "width": 64, "height": 64} for i, r in enumerate(train[:5])]
    anns = boxes if boxes is not None else [
        {"id": 1, "image_id": 3, "category_id": 1, "bbox": [5, 5, 10, 12]},
        {"id": 2, "image_id": 3, "category_id": 2, "bbox": [30, 30, 8, 8]},
        {"id": 3, "image_id": 4, "category_id": 2, "bbox": [1, 2, 3, 4]}]
    cats = [{"id": 1, "name": "ActiveTuberculosis"}, {"id": 2, "name": "ObsoletePulmonaryTuberculosis"},
            {"id": 3, "name": "PulmonaryTuberculosis"}]
    (base / "annotations" / "json" / "TBX11K_train.json").write_text(json.dumps({"images": images, "annotations": anns,
                                                                                  "categories": cats}))
    return raw


def run(raw: Path, eid: str, **args):
    e = copy.deepcopy(ENTRIES[eid])
    e["adapter_args"].update({"expected": {"health": 2, "sick": 1, "tb": 2}, **args})
    if "tb_without_box" not in args:
        e["adapter_args"].pop("tb_without_box", None)          # the release's list names a real image
    if eid == "tbx11k_cxr_class":                               # the release's copy lists name real images
        for k, v in (("identical_groups", []), ("header_copies", []), ("expected_kept_counts", None)):
            if k not in args:
                e["adapter_args"][k] = v
    stats = Counter()
    return list(iter_dataset(e, raw, raw.parent / "work", stats, source="raw")), stats


def test_class_records(tmp_path):
    recs, st = run(make_raw(tmp_path), "tbx11k_cxr_class")
    assert sorted((Path(r["relpath"]).name, r["labels"][0]) for r in recs) == [
        ("h1.png", "health"), ("h2.png", "health"), ("s1.png", "sick"), ("tb1.png", "tb"), ("tb2.png", "tb")]


def test_tb_area_records(tmp_path):
    recs, st = run(make_raw(tmp_path), "tbx11k_tb_area")
    by = {Path(r["relpath"]).name: r for r in recs}
    assert sorted(by) == ["tb1.png", "tb2.png"]
    assert by["tb1.png"]["box_labels"] == ["ActiveTuberculosis", "ObsoletePulmonaryTuberculosis"]
    assert by["tb1.png"]["labels"] == ["ActiveTuberculosis", "ObsoletePulmonaryTuberculosis"]
    assert by["tb1.png"]["boxes"][0] == [5.0, 5.0, 10.0, 12.0] and by["tb2.png"]["count"] == 1


@pytest.mark.parametrize("problem", ["count", "test_dir", "val_list", "val_image", "category3", "outside",
                                     "tb_without_box", "box_on_health"])
def test_drift_raises(tmp_path, problem):
    boxes = None
    if problem == "category3":
        boxes = [{"id": 1, "image_id": 3, "category_id": 3, "bbox": [5, 5, 10, 12]},
                 {"id": 2, "image_id": 4, "category_id": 1, "bbox": [5, 5, 10, 12]}]
    if problem == "outside":
        boxes = [{"id": 1, "image_id": 3, "category_id": 1, "bbox": [60, 5, 10, 12]},
                 {"id": 2, "image_id": 4, "category_id": 1, "bbox": [5, 5, 10, 12]}]
    if problem == "tb_without_box":
        boxes = [{"id": 1, "image_id": 3, "category_id": 1, "bbox": [5, 5, 10, 12]}]
    if problem == "box_on_health":
        boxes = [{"id": 1, "image_id": 0, "category_id": 1, "bbox": [5, 5, 10, 12]},
                 {"id": 2, "image_id": 3, "category_id": 1, "bbox": [5, 5, 10, 12]},
                 {"id": 3, "image_id": 4, "category_id": 1, "bbox": [5, 5, 10, 12]}]
    raw = make_raw(tmp_path, boxes)
    if problem == "test_dir":
        (raw / "TBX11K" / "imgs" / "test").mkdir()
    if problem == "val_list":
        (raw / "TBX11K" / "lists" / "TBX11K_val.txt").write_text("tb/tb9.png\n")
    if problem == "val_image":                                         # an image the training list does not name
        Image.new("L", (64, 64), 80).save(raw / "TBX11K" / "imgs" / "tb" / "tb9.png")
    with pytest.raises(AdapterError):
        run(raw, "tbx11k_tb_area", **({"expected": {"health": 3, "sick": 1, "tb": 2}} if problem == "count" else {}))


ONLY_TB1 = [{"id": 1, "image_id": 3, "category_id": 1, "bbox": [5, 5, 10, 12]}]     # tb2.png listed without a box


def test_listed_tb_image_without_box(tmp_path):
    """The release's tb/tb1199.png case (read 2026-12-07): a training TB image that TBX11K_train.json lists without a box
    is skipped in tb_area when adapter_args.tb_without_box names it, and keeps its folder label in class mode."""
    raw = make_raw(tmp_path, ONLY_TB1)
    recs, st = run(raw, "tbx11k_tb_area", tb_without_box=["tb/tb2.png"])
    assert [Path(r["relpath"]).name for r in recs] == ["tb1.png"] and st["skip:tb_without_box"] == 1
    recs, st = run(raw, "tbx11k_cxr_class")
    assert ("tb2.png", "tb") in {(Path(r["relpath"]).name, r["labels"][0]) for r in recs}


@pytest.mark.parametrize("listed", [["tb/tb1.png", "tb/tb2.png"], ["tb/tb9.png"], ["health/h1.png"], []])
def test_tb_without_box_drift_raises(tmp_path, listed):
    """A listed image that has a box, one that is not a training tb image, or an unlisted box-less tb image stops the build."""
    with pytest.raises(AdapterError):
        run(make_raw(tmp_path, ONLY_TB1), "tbx11k_tb_area", tb_without_box=listed)


def test_registry_lists_the_release_box_less_image():
    assert ENTRIES["tbx11k_tb_area"]["adapter_args"]["tb_without_box"] == ["tb/tb1199.png"]
    assert "tb_without_box" not in ENTRIES["tbx11k_cxr_class"]["adapter_args"]      # class labels come from the folders


# ---- copies (adapter docstring 'Copies'; the identical_files rule) ---------------------------------------------------------
def _copies_raw(tmp_path, cross_folder=False) -> Path:
    """make_raw plus three listed sick images: s2.png a byte copy of s1.png (of health/h1.png when cross_folder) and
    s4.png a copy of s3.png (of health/h2.png when cross_folder) whose top 4 rows differ."""
    raw = make_raw(tmp_path, extra_list=["sick/s2.png", "sick/s3.png", "sick/s4.png"])
    imgs = raw / "TBX11K" / "imgs"
    shutil.copyfile(imgs / ("health/h1.png" if cross_folder else "sick/s1.png"), imgs / "sick" / "s2.png")
    a = np.asarray(Image.open(imgs / ("health/h2.png" if cross_folder else "sick/s3.png"))).copy()
    a[:4] = 255
    Image.fromarray(a).save(imgs / "sick" / "s4.png")
    return raw


COPY_ARGS = {"expected": {"health": 2, "sick": 4, "tb": 2}, "identical_groups": [["sick/s1.png", "sick/s2.png"]],
             "header_copies": [["sick/s3.png", "sick/s4.png"]], "header_rows": 4,
             "expected_kept_counts": {"health": 2, "sick": 2, "tb": 2}}


def test_copies_keep_the_first_file(tmp_path):
    recs, st = run(_copies_raw(tmp_path), "tbx11k_cxr_class", **COPY_ARGS)
    assert sorted(Path(r["relpath"]).name for r in recs) == ["h1.png", "h2.png", "s1.png", "s3.png", "tb1.png", "tb2.png"]
    assert (st["drop:identical_copy"], st["drop:header_copy"], st["identical_groups"], st["header_copy_groups"]) == (1, 1, 1, 1)
    recs, st = run(_copies_raw(tmp_path / "b"), "tbx11k_tb_area", expected=COPY_ARGS["expected"])   # tb_area hashes nothing
    assert sorted(Path(r["relpath"]).name for r in recs) == ["tb1.png", "tb2.png"] and not st["identical_groups"]


def test_copies_across_folders_drop_every_member(tmp_path):
    args = dict(COPY_ARGS, identical_groups=[["health/h1.png", "sick/s2.png"]],
                header_copies=[["health/h2.png", "sick/s4.png"]], expected_kept_counts=None)
    recs, st = run(_copies_raw(tmp_path, cross_folder=True), "tbx11k_cxr_class", **args)
    assert sorted(Path(r["relpath"]).name for r in recs) == ["s1.png", "s3.png", "tb1.png", "tb2.png"]
    assert st["drop:identical_label_conflict"] == 2 and st["drop:header_copy_label_conflict"] == 2


@pytest.mark.parametrize("problem", ["unrecorded_copy", "recorded_not_found", "header_differs_below", "header_byte_copy",
                                     "header_outside_list", "header_rows_missing", "kept_counts"])
def test_copy_drift_raises(tmp_path, problem):
    """A byte copy that is not recorded, a recorded group that is no copy, a header copy that differs below header_rows
    (or is a byte copy, or names an unlisted image, or has no header_rows) and wrong kept counts stop the build."""
    args = dict(COPY_ARGS)
    if problem == "unrecorded_copy":
        args["identical_groups"] = []
    if problem == "recorded_not_found":
        args["identical_groups"] = [["sick/s1.png", "sick/s2.png"], ["health/h1.png", "health/h2.png"]]
    if problem == "header_differs_below":
        args["header_rows"] = 2
    if problem == "header_byte_copy":
        args["header_copies"] = [["sick/s3.png", "sick/s4.png"], ["sick/s1.png", "sick/s2.png"]]
    if problem == "header_outside_list":
        args["header_copies"] = [["sick/s3.png", "sick/s9.png"]]
    if problem == "header_rows_missing":
        args["header_rows"] = 0
    if problem == "kept_counts":
        args["expected_kept_counts"] = {"health": 2, "sick": 3, "tb": 2}
    with pytest.raises(AdapterError):
        run(_copies_raw(tmp_path), "tbx11k_cxr_class", **args)


def test_registry_records_the_release_copies():
    """The scan of 2026-12-10: 82 byte-identical pairs and 19 header copies, all sick, disjoint; 101 copies dropped."""
    a = ENTRIES["tbx11k_cxr_class"]["adapter_args"]
    byte, head = a["identical_groups"], a["header_copies"]
    assert len(byte) == 82 and len(head) == 19 and all(len(g) == 2 for g in byte + head) and a["header_rows"] == 32
    keys = [k for g in byte + head for k in g]
    assert len(set(keys)) == len(keys) == 202 and all(m._rel(k) == k and k.startswith("sick/") for k in keys)
    assert all(natural_key(g[0]) < natural_key(g[1]) for g in byte + head)
    assert a["expected_kept_counts"] == {"health": 3000, "sick": 3000 - 82 - 19, "tb": 600}
    assert not {"identical_groups", "header_copies", "expected_kept_counts"} & set(ENTRIES["tbx11k_tb_area"]["adapter_args"])


REAL = raw_dir(ENTRIES["tbx11k_cxr_class"])


@pytest.mark.skipif(not raw_available(REAL) or not (REAL / "TBX11K" / "lists").is_dir(), reason="TBX11K raw not on disk")
def test_real_training_list():
    assert len(m.train_list(REAL / "TBX11K", ENTRIES["tbx11k_cxr_class"]["adapter_args"]["expected"])) == 6600


@pytest.mark.skipif(not raw_available(REAL) or not (REAL / "TBX11K" / "annotations").is_dir(), reason="TBX11K raw not on disk")
def test_real_training_boxes():
    rels = set(m.train_list(REAL / "TBX11K", ENTRIES["tbx11k_tb_area"]["adapter_args"]["expected"]))
    boxes, st = m.train_boxes(REAL / "TBX11K", rels, ENTRIES["tbx11k_tb_area"]["adapter_args"]["tb_without_box"])
    kinds = Counter(" + ".join(sorted({b[1] for b in v})) for v in boxes.values())
    # project page split table (train): active 473, latent 104, active and latent 23; the json has no box on tb1199
    assert kinds == {"ActiveTuberculosis": 473, "ObsoletePulmonaryTuberculosis": 103,
                     "ActiveTuberculosis + ObsoletePulmonaryTuberculosis": 23}
    assert st == {"box:ActiveTuberculosis": 724, "box:ObsoletePulmonaryTuberculosis": 178, "skip:tb_without_box": 1}
    with pytest.raises(AdapterError):                  # without the list, the box-less image stops the build
        m.train_boxes(REAL / "TBX11K", rels)


@pytest.mark.skipif(not raw_available(REAL) or not (REAL / "TBX11K" / "lists").is_dir(), reason="TBX11K raw not on disk")
def test_real_copies():
    """The release's byte-identical training images are exactly the recorded groups, and every recorded header copy is one
    image below row 32 (scan of 2026-12-10); the rule drops the second file of each of the 101 pairs."""
    a = ENTRIES["tbx11k_cxr_class"]["adapter_args"]
    base = REAL / "TBX11K"
    rels = m.train_list(base, a["expected"])
    paths = {r: base / "imgs" / r for r in rels}
    digests = {r: sha256_file(p) for r, p in paths.items()}
    assert {frozenset(g) for g in identical_groups(digests)} == {frozenset(g) for g in a["identical_groups"]}
    drop = m.header_copies(a["header_copies"], a["header_rows"], paths, digests, {r: (r.split("/")[0],) for r in rels})
    assert drop == {g[1]: "header_copy" for g in a["header_copies"]}


def test_build_recorded():
    """Built 2026-12-07 (worktree w1b-xray), class entry rebuilt 2026-12-10 with the copy rule: the counts are recorded and
    agree with the documents (project page split table) less the skipped and dropped images."""
    ac, at = (ENTRIES[i]["adapter_args"] for i in IDS)
    assert ac["status"].startswith("BUILT 2026-12-07") and "REBUILT 2026-12-10" in ac["status"]
    assert at["status"].startswith("BUILT 2026-12-07")
    vc, vt = ac["verified_counts"], at["verified_counts"]
    per = {f: sum(vc[f].values()) for f in m.FOLDERS}
    assert per == ac["expected_kept_counts"] and sum(vc["records"].values()) == 6600 - 101 == sum(per.values())
    assert vc["records"] == vc["groups"] and vt["records"] == vt["groups"] == {"train": 552, "holdout": 47}
    assert vc["tb"] == {"train": vt["records"]["train"] + 1, "holdout": vt["records"]["holdout"]}   # + tb1199 (train)
    assert vt["boxes"] == {"ActiveTuberculosis": 724, "ObsoletePulmonaryTuberculosis": 178}
    assert {k: sum(v.values()) for k, v in vt.items() if k in m.BOX_NATIVES} == {"ActiveTuberculosis": 473 + 23,
                                                                                  "ObsoletePulmonaryTuberculosis": 103 + 23}


def _cache(eid):
    c = compact_root() / eid
    return json.loads((c / "manifest.json").read_text()), [json.loads(line) for line in open(c / "records.jsonl")]


@pytest.mark.skipif(not all((compact_root() / i / "manifest.json").is_file() for i in IDS), reason="TBX11K caches not built")
def test_real_cache_counts():
    (mc, rc), (mt, rt) = _cache("tbx11k_cxr_class"), _cache("tbx11k_tb_area")
    ac, at = (ENTRIES[i]["adapter_args"] for i in IDS)
    for mf, recs, a in ((mc, rc, ac), (mt, rt, at)):
        vc = a["verified_counts"]
        assert mf["records"] == len(recs) == sum(vc["records"].values()) and mf["splits"] == vc["records"]
        assert mf["n_errors"] == 0 and mf["verified"]["ok"] is True and mf["verified"]["missing_in_cache"] == 0
        per = Counter((lab, r["split"]) for r in recs for lab in set(r["labels"]))
        for lab in (m.FOLDERS if a["mode"] == "class" else m.BOX_NATIVES):
            assert {s: n for (k, s), n in per.items() if k == lab} == vc[lab], lab
        groups = {s: {r["group"] for r in recs if r["split"] == s} for s in ("train", "holdout")}
        assert {s: len(g) for s, g in groups.items()} == vc["groups"] and not groups["train"] & groups["holdout"]
    st = mc["adapter_stats"]
    assert (st["drop:identical_copy"], st["drop:header_copy"], st.get("drop:identical_label_conflict", 0)) == (82, 19, 0)
    dropped = {f"TBX11K/imgs/{g[1]}" for g in ac["identical_groups"] + ac["header_copies"]}
    kept = {f"TBX11K/imgs/{g[0]}" for g in ac["identical_groups"] + ac["header_copies"]}
    paths = {r["relpath"] for r in rc}
    assert not dropped & paths and kept <= paths
    by = {r["relpath"]: r for r in rc}
    assert all(by[r["relpath"]]["labels"] == ["tb"] and by[r["relpath"]]["split"] == r["split"] for r in rt)
    assert {p for p, r in by.items() if r["labels"] == ["tb"] and r["split"] == "holdout"} == \
        {r["relpath"] for r in rt if r["split"] == "holdout"}                    # both entries hold out the same images
    assert by["TBX11K/imgs/tb/tb1199.png"]["split"] == "train" and "TBX11K/imgs/tb/tb1199.png" not in {r["relpath"] for r in rt}
    assert sum(len(r["boxes"]) for r in rt) == 902 and all(r["size"] == [512, 512] for r in rt)
