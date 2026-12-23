"""MILK10k (milk10k_diagnosis): the registry entry and its pending ledger row; the adapter on a synthetic release (one-hot
ground truth, the image pairing, linked lesions skipped, lesion groups, record-level submodality, no image opened); the
linked-lesion tool data_engine/fetch_lists/milk10k_linked_lesions.py on synthetic tables, a fake ISIC facet endpoint and
synthetic zips (with the downloader's own extract and download passes); the training_exclude pattern; and the
fetch_config block once it is merged. Synthetic fixtures only; no network, no real data."""
import copy
import csv
import io
import json
import re
import zipfile
from collections import Counter
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest
import yaml

from data_engine import build_shards as B
from data_engine.adapters import core
from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import milk10k as m
from data_engine.download import _excluded, _extract_cfg, extract, include_names
from data_engine.fetch_lists import milk10k_linked_lesions as f
from data_engine.registry.ledger import DATASETS, load_ledger, row_for, terms_hash
from data_engine.registry.validate import validate_entry
from package.model_card import split_phrase

EID = "milk10k_diagnosis"
E = yaml.safe_load((DATASETS / f"{EID}.yaml").read_text())
NATIVES = ["AKIEC", "BCC", "BEN_OTH", "BKL", "DF", "INF", "MAL_OTH", "MEL", "NV", "SCCKA", "VASC"]
TRAIN_URLS = [f"https://isic-archive.s3.amazonaws.com/challenges/milk10k/MILK10k_Training_{n}"
              for n in ("GroundTruth.csv", "Metadata.csv", "Supplement.csv", "Input.zip")]
DERM, CLIN = "dermoscopic", "clinical: close-up"
# lesion -> category; every lesion has one dermoscopic and one clinical close-up image
LESIONS = {"IL_0000001": "BCC", "IL_0000002": "NV", "IL_0000003": "MEL", "IL_0000004": "BEN_OTH", "IL_0000005": "VASC",
           "IL_0000006": "SCCKA"}
LINKED = "IL_0000002"                  # linked by a reference column (an earlier ISIC image)
SHARED = "IL_0000005"                  # linked by its lesion id (public images outside collection 425)
FETCH_BLOCK = {"exclude": ["__MACOSX", "*/.DS_Store", ".DS_Store", "*/._*", "._*", "*/Thumbs.db", "Thumbs.db",
                           "*MILK10k_Test*", "*Benchmark*", "*benchmark*"]}


def images():
    """[(isic_id, lesion, type)] in metadata order."""
    out, k = [], 0
    for les in LESIONS:
        for t in (CLIN, DERM):
            k += 1
            out.append((f"ISIC_{9000000 + k:07d}", les, t))
    return out


def write_csv(path: Path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def gt_rows(lesions=LESIONS, fmt="{:.1f}"):
    return [[les] + [fmt.format(1.0 if c == cat else 0.0) for c in NATIVES] for les, cat in lesions.items()]


def write_tables(raw: Path, gt=None, meta=None, sup=None, prev=None):
    """Ground truth, metadata (with an earlier-ISIC-id column, filled for LINKED) and supplement."""
    write_csv(raw / "_downloads" / "MILK10k_Training_GroundTruth.csv", ["lesion_id"] + NATIVES,
              gt if gt is not None else gt_rows())
    prev = prev if prev is not None else {LINKED: "ISIC_0012345"}
    write_csv(raw / "_downloads" / "MILK10k_Training_Metadata.csv",
              ["lesion_id", "isic_id", "image_type", "age_approx", "sex", "skin_tone_class", "site", "isic_id_previous",
               "MONET_hair"],
              meta if meta is not None else
              [[les, i, t, 55, "male", 3, "trunk", prev.get(les, "") if t == DERM else "", 0.12] for i, les, t in images()])
    write_csv(raw / "_downloads" / "MILK10k_Training_Supplement.csv", ["isic_id", "diagnosis_full", "diagnosis_confirm_type"],
              sup if sup is not None else [[i, "Nevus", "histopathology"] for i, _, _ in images()])


def make_raw(tmp: Path, skip_lesions=(LINKED, SHARED), folder="MILK10k_Training_Input") -> Path:
    raw = tmp / "raw" / "milk10k"
    write_tables(raw)
    d = raw / folder
    d.mkdir(parents=True, exist_ok=True)
    for i, les, _ in images():
        if les not in skip_lesions:                     # linked lesions are never extracted (member list)
            (d / f"{i}.jpg").write_bytes(b"\xff\xd8\xff" + i.encode())     # never opened by the adapter
    (raw / "download_log.jsonl").write_text("{}\n")
    return raw


def args(**over) -> dict:
    return {**E["adapter_args"], "expected_lesions": len(LESIONS), "expected_images": 2 * len(LESIONS), **over}


def entry(**over) -> dict:
    e = copy.deepcopy(E)
    e.pop("training_hold", None)
    e["adapter_args"] = args(**over)
    return e


@pytest.fixture
def lists(tmp_path, monkeypatch):
    d = tmp_path / "fetch_lists"
    d.mkdir()
    monkeypatch.setattr(m, "FETCH_LISTS", d)
    (d / "milk10k_linked_lesions.json").write_text(json.dumps({"ids": [LINKED, SHARED], "count": 2,
                                                               "api": {"summary": {"excluded_lesions": 2}}}))
    return d


def run(raw: Path, **over):
    stats = Counter()
    return list(iter_dataset(entry(**over), raw, raw.parent / "work", stats, source="raw")), stats


# ---- the adapter --------------------------------------------------------------------------------------------------------
def test_records_labels_pairs_and_linked_lesions(tmp_path, lists, monkeypatch):
    raw = make_raw(tmp_path)
    monkeypatch.setattr("PIL.Image.open", lambda *a, **k: pytest.fail("an image was opened"))
    recs, st = run(raw)
    kept = [(i, les, t) for i, les, t in images() if les not in (LINKED, SHARED)]
    assert [Path(r["relpath"]).stem for r in recs] == [i for i, _, _ in kept]
    assert [r["labels"] for r in recs] == [[LESIONS[les]] for _, les, _ in kept]
    assert [r["group"] for r in recs] == [les for _, les, _ in kept]
    assert {r["official_split"] for r in recs} == {"train"} and all(r["count"] is None for r in recs)
    assert st["skip:linked_lesion_image"] == 4 and st["records"] == 8 and st["lesions_linked_skipped"] == 2
    by_type = {t: [r for r in recs if r["image_type"] == t] for t in (DERM, CLIN)}
    assert all(r["metadata_overrides"] == {"submodality": "dermoscopy"} for r in by_type[DERM])
    assert all(r["metadata_overrides"] == {"submodality": "clinical photography"} for r in by_type[CLIN])
    assert by_type[DERM][0]["context_override"].startswith("A dermoscopic image")
    assert by_type[CLIN][0]["context_override"].startswith("A clinical close-up photograph")
    for r in recs:                                      # holdout = the core hash of the lesion under the download group
        assert r["split"] == core.Context(E, raw, raw, {"holdout_frac": 0.08}).assign(r["group"])
    for les in {r["group"] for r in recs}:              # both images of a lesion on one side
        assert len({r["split"] for r in recs if r["group"] == les}) == 1
    assert st["class:BCC"] == 2 and st["image_type:dermoscopic"] == 4


def test_dermoscopic_only_variant(tmp_path, lists):
    recs, st = run(make_raw(tmp_path), use_image_types=[DERM])
    assert {r["image_type"] for r in recs} == {DERM} and len(recs) == 4 and st["skip:image_type_not_used"] == 4
    with pytest.raises(AdapterError, match="use_image_types"):
        run(make_raw(tmp_path), use_image_types=["overview"])


def test_refuses_without_the_linked_lesion_list(tmp_path, lists):
    raw = make_raw(tmp_path)
    (lists / "milk10k_linked_lesions.json").unlink()
    with pytest.raises(AdapterError, match="does not exist yet"):
        run(raw)
    (lists / "milk10k_linked_lesions.json").write_text(json.dumps({"ids": [LINKED], "count": 1, "api": None}))
    with pytest.raises(AdapterError, match="ISIC API step has not run"):
        run(raw)
    (lists / "milk10k_linked_lesions.json").write_text(json.dumps({"ids": [LINKED], "count": 2, "api": {"x": 1}}))
    with pytest.raises(AdapterError, match="'count'"):
        run(raw)


DRIFT = {"no_lesion_col": "no header field for 'lesion'", "missing_category": "category 'VASC' must match exactly one",
         "cell_not_unit": "neither 0 nor 1", "two_positives": "has 2 positive categories",
         "no_positive": "has 0 positive categories", "dup_lesion": "lists lesion 'IL_0000001' twice",
         "lesion_count": "expected 5240", "image_count": "expected 10480", "unknown_type": "image types not in",
         "two_dermoscopic": "exactly one image of each type", "lesion_without_gt": "has no ground-truth row",
         "dup_image": "lists image 'ISIC_9000001' twice", "missing_image": "1 kept training image.s. have no file",
         "dup_stem": "occurs twice", "unlisted_image": "not training-metadata images",
         "stale_linked_id": "not training lesions", "empty_image_types": "image_types is empty"}


@pytest.mark.parametrize("problem", sorted(DRIFT))
def test_drift_raises(tmp_path, lists, problem):
    raw = make_raw(tmp_path)
    over = {}
    gt = raw / "_downloads" / "MILK10k_Training_GroundTruth.csv"
    meta_rows = [[les, i, t, 55, "male", 3, "trunk", "", 0.1] for i, les, t in images()]
    meta_header = ["lesion_id", "isic_id", "image_type", "age_approx", "sex", "skin_tone_class", "site",
                   "isic_id_previous", "MONET_hair"]
    meta = raw / "_downloads" / "MILK10k_Training_Metadata.csv"
    if problem == "no_lesion_col":
        write_csv(gt, ["lesion_ident"] + NATIVES, gt_rows())
    elif problem == "missing_category":
        write_csv(gt, ["lesion_id"] + NATIVES[:-1] + ["VASCULAR"], gt_rows())
    elif problem == "cell_not_unit":
        rows = gt_rows()
        rows[0][2] = "0.7"
        write_csv(gt, ["lesion_id"] + NATIVES, rows)
    elif problem == "two_positives":
        rows = gt_rows()
        rows[0][1] = "1.0"
        write_csv(gt, ["lesion_id"] + NATIVES, rows)
    elif problem == "no_positive":
        rows = gt_rows()
        rows[0][1:] = ["0.0"] * len(NATIVES)
        write_csv(gt, ["lesion_id"] + NATIVES, rows)
    elif problem == "dup_lesion":
        write_csv(gt, ["lesion_id"] + NATIVES, gt_rows() + gt_rows()[:1])
        over = {"expected_lesions": len(LESIONS) + 1}
    elif problem == "lesion_count":
        over = {"expected_lesions": 5240}
    elif problem == "image_count":
        over = {"expected_images": 10480}
    elif problem == "unknown_type":
        meta_rows[0][2] = "clinical: overview"
        write_csv(meta, meta_header, meta_rows)
    elif problem == "two_dermoscopic":
        meta_rows[0][2] = DERM
        write_csv(meta, meta_header, meta_rows)
    elif problem == "lesion_without_gt":
        meta_rows[0][0] = "IL_0000099"
        write_csv(meta, meta_header, meta_rows)
    elif problem == "dup_image":
        meta_rows[1][1] = meta_rows[0][1]
        write_csv(meta, meta_header, meta_rows)
    elif problem == "missing_image":
        next(raw.rglob("ISIC_9000001.jpg")).unlink()
    elif problem == "dup_stem":
        (raw / "other").mkdir()
        (raw / "other" / "ISIC_9000001.png").write_bytes(b"x")
    elif problem == "unlisted_image":
        (raw / "MILK10k_Training_Input" / "ISIC_7777777.jpg").write_bytes(b"x")
    elif problem == "stale_linked_id":
        (lists / "milk10k_linked_lesions.json").write_text(json.dumps({"ids": ["IL_0000999"], "count": 1, "api": {"x": 1}}))
    elif problem == "empty_image_types":
        over = {"image_types": {}}
    with pytest.raises(AdapterError, match=DRIFT[problem]):
        run(raw, **over)


def test_variants_that_pass(tmp_path, lists):
    """Integer cells, an image id with its extension, type spellings that differ in case and punctuation, images in
    lesion folders, and OS metadata or the downloader's folders are not images."""
    raw = make_raw(tmp_path, folder="MILK10k_Training_Input/x")
    write_csv(raw / "_downloads" / "MILK10k_Training_GroundTruth.csv", ["Lesion ID"] + [n.lower() for n in NATIVES],
              gt_rows(fmt="{:.0f}"))
    write_csv(raw / "_downloads" / "MILK10k_Training_Metadata.csv", ["lesion_id", "isic_id", "Image Type"],
              [[les, f"{i}.jpg", "Dermoscopic" if t == DERM else "Clinical close-up"] for i, les, t in images()])
    (raw / "__MACOSX").mkdir()
    (raw / "__MACOSX" / "ISIC_9000001.jpg").write_bytes(b"x")
    (raw / "_downloads" / "ISIC_9000001.jpg").write_bytes(b"x")
    (raw / "MILK10k_Training_Input" / ".DS_Store").write_bytes(b"x")
    recs, _ = run(raw, columns={"lesion": ["lesion_id", "lesion id"], "image": ["isic_id"], "image_type": ["image_type"]})
    assert len(recs) == 8 and all(r["relpath"].startswith("MILK10k_Training_Input/x/") for r in recs)


# ---- the linked-lesion tool ---------------------------------------------------------------------------------------------
class FakeArchive:
    """The ISIC facet endpoint over a synthetic public archive: [{isic_id, lesion_id, collections}]."""

    def __init__(self, extra=()):
        self.images = [{"isic_id": i, "lesion_id": les, "collections": {425}} for i, les, _ in images()]
        self.images += list(extra)
        self.urls = []

    def __call__(self, url: str) -> dict:
        self.urls.append(url)
        u = urlparse(url)
        assert u.scheme == "https" and u.netloc == "api.isic-archive.com" and u.path == "/api/v2/images/facets/"
        q = parse_qs(u.query)
        cols = {int(c) for c in q["collections"][0].split(",")} if "collections" in q else None
        clauses = [c.split(":", 1) for c in q["query"][0].split(" OR ")]
        hits = [im for im in self.images
                if (cols is None or im["collections"] & cols) and any(im.get(k) == v for k, v in clauses)]
        top = Counter(im["lesion_id"] for im in hits).most_common(10)       # the endpoint lists the 10 largest buckets
        top += [(f"IL_99{k:05d}", 0) for k in range(10 - len(top))]         # and pads them with zero-count lesions
        return {"copyright_license": {"meta": {"present_count": len(hits), "missing_count": 0}, "buckets": []},
                "lesion_id": {"meta": {"present_count": len(hits), "missing_count": 0},
                              "buckets": [{"key": k, "doc_count": n} for k, n in top]}}


def archive_with_links():
    return FakeArchive([
        {"isic_id": "ISIC_0012345", "lesion_id": "IL_0500000", "collections": {65}},       # LINKED's earlier image
        {"isic_id": "ISIC_0099999", "lesion_id": SHARED, "collections": {61, 65}},       # SHARED's earlier image: a test
        {"isic_id": "ISIC_0088888", "lesion_id": "IL_0600000", "collections": {61}}])     # unrelated test image


def paths(tmp: Path) -> dict:
    d = tmp / "fl"
    d.mkdir(exist_ok=True)
    return {"linked_out": d / "milk10k_linked_lesions.json", "members_out": d / "milk10k_members.json"}


def test_build_finds_the_reference_column_and_writes_an_empty_member_list(tmp_path):
    raw, p = make_raw(tmp_path), paths(tmp_path)
    out = f.cmd_build(raw, args(), since="2026-12-22", **p)
    data = json.loads(p["linked_out"].read_text())
    assert data["reference_columns"] == ["metadata:isic_id_previous"] and out["n_linked_by_column"] == 1
    assert data["linked_by_column"] == {LINKED: ["ISIC_0012345"]} and data["ids"] == [LINKED] and data["count"] == 1
    assert data["api"] is None and data["pattern"] == f.EXCLUDE_PATTERN and data["n_images"] == 12
    assert set(data["tables"]) == {"MILK10k_Training_GroundTruth.csv", "MILK10k_Training_Metadata.csv",
                                   "MILK10k_Training_Supplement.csv"}
    assert json.loads(p["members_out"].read_text())["members"] == []
    with pytest.raises(SystemExit, match="exists"):
        f.cmd_build(raw, args(), **p)


def test_build_column_rules(tmp_path):
    raw, p = make_raw(tmp_path), paths(tmp_path)
    write_tables(raw, prev={})                           # the reference column holds nothing: no candidate
    with pytest.raises(SystemExit, match="no reference column"):
        f.cmd_build(raw, args(), **p)
    assert f.cmd_build(raw, args(), no_column=True, dry_run=True, **p)["reference_columns"] == []
    assert not p["linked_out"].exists()                  # dry run writes nothing
    write_tables(raw, prev={LINKED: "nan", "IL_0000003": "IL_0400000; ISIC_0012346.jpg"})
    out = f.cmd_build(raw, args(), dry_run=True, **p)
    assert out["reference_columns"] == ["metadata:isic_id_previous"] and out["count"] == 1
    with pytest.raises(SystemExit, match="no field"):
        f.cmd_build(raw, args(), columns=["metadata:previous"], dry_run=True, **p)
    with pytest.raises(SystemExit, match="not ISIC ids"):
        f.cmd_build(raw, args(), columns=["metadata:site"], dry_run=True, **p)
    write_tables(raw, sup=[[i, "Nevus", "ISIC_0077777" if les == "IL_0000006" else ""] for i, les, _ in images()])
    out = f.cmd_build(raw, args(), dry_run=True, **p)   # candidates in both tables: every one is used
    assert out["reference_columns"] == ["metadata:isic_id_previous", "supplement:diagnosis_confirm_type"]
    assert out["count"] == 2


def test_build_refuses_lesion_ids_that_are_not_isic_lesion_ids(tmp_path):
    raw, p = make_raw(tmp_path), paths(tmp_path)
    gt = {("L" + k[3:] if k == "IL_0000006" else k): v for k, v in LESIONS.items()}
    write_csv(raw / "_downloads" / "MILK10k_Training_GroundTruth.csv", ["lesion_id"] + NATIVES, gt_rows(gt))
    write_csv(raw / "_downloads" / "MILK10k_Training_Metadata.csv", ["lesion_id", "isic_id", "image_type"],
              [["L" + les[3:] if les == "IL_0000006" else les, i, t] for i, les, t in images()])
    with pytest.raises(SystemExit, match="not ISIC lesion ids"):
        f.cmd_build(raw, args(), no_column=True, **p)


def test_api_adds_lesions_with_earlier_images_and_counts_the_challenge_collections(tmp_path, lists):
    raw, p = make_raw(tmp_path), paths(tmp_path)
    f.cmd_build(raw, args(), since="2026-12-22", **p)
    fake = archive_with_links()
    summary = f.cmd_api(raw, args(), fetch=fake, linked_out=p["linked_out"], chunk=4)
    data = json.loads(p["linked_out"].read_text())
    api = data["api"]
    assert data["ids"] == [LINKED, SHARED] and data["count"] == 2
    assert api["lesions_with_public_images_outside_milk10k"] == {SHARED: 1}
    assert api["outside_lesions_in"] == {"test_or_validation": [SHARED], "training": [SHARED], "benchmark": []}
    ref = api["references"]["isic_id"]
    assert ref["n"] == 1 and ref["found_public"] == 1 and ref["not_found_public"] == []
    assert ref["test_or_validation"] == [] and ref["training"] == ["ISIC_0012345"] and ref["benchmark"] == []
    assert api["linked_lesions_touching"] == {"test_or_validation": [SHARED], "training": [LINKED, SHARED],
                                              "benchmark": []}
    assert summary["excluded_lesions"] == 2 and summary["touching_test_or_validation"] == 1
    assert summary["requests"] == api["requests"] == len(fake.urls) > 0     # every one a facet count (FakeArchive)
    # the adapter now runs on the list the tool wrote
    (lists / "milk10k_linked_lesions.json").write_text(p["linked_out"].read_text())
    recs, _ = run(raw)
    assert {r["group"] for r in recs} == set(LESIONS) - {LINKED, SHARED}


def test_api_checks_the_lesion_ids_and_the_tables(tmp_path):
    raw, p = make_raw(tmp_path), paths(tmp_path)
    f.cmd_build(raw, args(), **p)
    fake = archive_with_links()
    fake.images = [im for im in fake.images if im["isic_id"] != "ISIC_9000003"]   # one MILK10k image not public in 425
    with pytest.raises(SystemExit, match="not the archive's"):
        f.cmd_api(raw, args(), fetch=fake, linked_out=p["linked_out"], chunk=4)
    write_tables(raw, prev={LINKED: "ISIC_0012399"})
    with pytest.raises(SystemExit, match="changed since"):
        f.cmd_api(raw, args(), fetch=archive_with_links(), linked_out=p["linked_out"])


def test_group_testing_finds_exactly_the_positives():
    fake = FakeArchive([{"isic_id": f"ISIC_{k:07d}", "lesion_id": f"IL_{k:07d}", "collections": {61}}
                        for k in (3, 17, 18, 39)])
    api = f.Api(fake, chunk=8)
    ids = [f"ISIC_{k:07d}" for k in range(40)]
    assert api.positives(ids, "isic_id", [61, 62]) == {f"ISIC_{k:07d}": 1 for k in (3, 17, 18, 39)}
    assert api.positives(ids, "isic_id", [65]) == {}
    assert api.requests < 40                             # fewer requests than one per id
    url = f.facet_url(["ISIC_0000001", "ISIC_0000002"], "isic_id", [62, 61])
    assert url == ("https://api.isic-archive.com/api/v2/images/facets/?collections=61,62&query="
                   "isic_id:ISIC_0000001%20OR%20isic_id:ISIC_0000002")
    assert f.facet_url(["IL_0000001"], "lesion_id", None).endswith("/facets/?query=lesion_id:IL_0000001")


def test_lesion_counts_come_from_complete_buckets():
    extra = [{"isic_id": f"ISIC_{k:07d}", "lesion_id": f"IL_07{k % 25:05d}", "collections": {61}} for k in range(60)]
    fake = FakeArchive(extra)
    api = f.Api(fake)
    ids = [f"IL_07{k:05d}" for k in range(35)]                             # 25..34 have no public image
    want = Counter(im["lesion_id"] for im in extra)
    assert api.lesion_counts(ids) == dict(want) and api.requests == 4
    assert api.positives(ids, "lesion_id", None, {i: 2 for i in ids}) == {k: n for k, n in want.items() if n > 2}

    def cut(url):                                                            # a bucket missing from the response
        d = fake(url)
        d["lesion_id"]["buckets"].pop(0)
        return d
    with pytest.raises(SystemExit, match="do not account"):
        f.Api(cut).lesion_counts(ids)


def test_collections_are_the_fifteen_challenge_splits():
    assert sorted(f.TEST_OR_VALIDATION) == [61, 62, 64, 67, 68, 69, 71, 72, 73]
    assert sorted(f.TRAINING) == [60, 63, 65, 66, 70, 74] and f.BENCHMARK == {424: "MILK10k Benchmark"}
    assert all(("Test" in n or "Validation" in n) for n in f.TEST_OR_VALIDATION.values())
    assert all("Training" in n for n in f.TRAINING.values())


def _zip_bytes(names) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for n in names:
            z.writestr(n, b"\xff\xd8\xff" + n.encode())
    return buf.getvalue()


ZIP_NAMES = [f"MILK10k_Training_Input/{i}.jpg" for i, _, _ in images()] + \
    ["MILK10k_Training_Input/ISIC_7777777.jpg", "MILK10k_Training_Input/LICENSE.txt", "ATTRIBUTION.txt",
     "__MACOSX/MILK10k_Training_Input/._ISIC_9000001.jpg", "MILK10k_Training_Input/.DS_Store", "notes.csv"]


def test_members_lists_only_kept_training_images_and_extract_obeys(tmp_path):
    raw, p = make_raw(tmp_path), paths(tmp_path)
    f.cmd_build(raw, args(), **p)
    with pytest.raises(SystemExit, match="run `api` first"):
        f.cmd_members(raw, args(), **p)
    f.cmd_api(raw, args(), fetch=archive_with_links(), linked_out=p["linked_out"])
    archive = raw / "_downloads" / f.ZIP
    archive.write_bytes(_zip_bytes(ZIP_NAMES))
    out = f.cmd_members(raw, args(), **p)
    listed = json.loads(p["members_out"].read_text())["members"]
    keep = sorted(f"MILK10k_Training_Input/{i}.jpg" for i, les, _ in images() if les not in (LINKED, SHARED))
    assert listed == sorted(keep + ["ATTRIBUTION.txt", "MILK10k_Training_Input/LICENSE.txt"])
    assert out["counts"] == {"members": len(ZIP_NAMES), "listed_images": 8, "listed_docs": 2,
                             "linked_lesion_images_not_listed": 4, "images_not_in_training_metadata_not_listed": 1,
                             "os_metadata": 2, "other_not_listed": 1}
    cfg = {**FETCH_BLOCK, "include_from": str(p["members_out"])}
    dest = tmp_path / "x"
    assert extract(archive, dest, cfg["exclude"], include_names(cfg), {})
    assert sorted(q.relative_to(dest).as_posix() for q in dest.rglob("*") if q.is_file()) == listed
    archive.write_bytes(_zip_bytes([n for n in ZIP_NAMES if "ISIC_9000001" not in n]))
    with pytest.raises(AdapterError, match="no member for 1 kept"):
        f.cmd_members(raw, args(), **p)


def test_post_stamp_passes_with_the_real_downloader(tmp_path, monkeypatch, lists):
    """The three download passes of the tool's docstring, run by data_engine.download on a synthetic release (the HTTP
    fetch replaced; an approved ledger row made for the test only): only training URLs are requested, linked lesions'
    images and stray members are never written, the zip is deleted after its listed members, and the adapter then sees
    only kept images."""
    from data_engine import download as D
    from data_engine import fetchers as FX
    e = copy.deepcopy(E)
    src = tmp_path / "src"
    write_tables(src)
    served = {u: (src / "_downloads" / Path(u).name).read_bytes() for u in TRAIN_URLS[:3]}
    served[TRAIN_URLS[3]] = _zip_bytes(ZIP_NAMES)
    fetched = []

    def fake_fetch(url, out):
        assert url in TRAIN_URLS
        fetched.append(Path(url).name)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(served[url])

    p = paths(tmp_path)
    cfg = tmp_path / "fetch_config.yaml"
    cfg.write_text(yaml.safe_dump({"milk10k": {"extract": {**FETCH_BLOCK, "include_from": str(p["members_out"])}}}))
    monkeypatch.setattr(FX, "CONFIG", cfg)
    monkeypatch.setattr(D, "fetch_http", fake_fetch)
    monkeypatch.setattr(D, "check_budget", lambda *a, **k: None)
    row = {**row_for(e), "status": "approved", "approved_by": "test", "approved_date": "2026-12-22"}
    led, ents = {EID: row}, {EID: e}
    raw = tmp_path / "raw" / "milk10k"
    run_dl = lambda: D.download_dataset(EID, raw_root=tmp_path / "raw", ledger=led, entries=ents)  # noqa: E731

    log = run_dl()                                       # pass 1: the three tables; the zip deferred (no list yet)
    assert sorted(fetched) == sorted(Path(u).name for u in TRAIN_URLS[:3]) and len(log["deferred"]) == 1
    f.cmd_build(raw, args(), since="2026-12-22", **p)
    f.cmd_api(raw, args(), fetch=archive_with_links(), linked_out=p["linked_out"])
    log = run_dl()                                       # pass 2: the zip fetched, nothing written, kept
    assert fetched[-1] == "MILK10k_Training_Input.zip" and (raw / "_downloads" / f.ZIP).exists()
    assert not (raw / "MILK10k_Training_Input").exists()
    f.cmd_members(raw, args(), **p)
    run_dl()                                             # pass 3: listed members written, the zip deleted
    assert not (raw / "_downloads" / f.ZIP).exists() and fetched.count("MILK10k_Training_Input.zip") == 1
    written = sorted(q.relative_to(raw).as_posix() for q in raw.glob("MILK10k_Training_Input/*"))
    assert written == sorted([f"MILK10k_Training_Input/{i}.jpg" for i, les, _ in images() if les not in (LINKED, SHARED)]
                             + ["MILK10k_Training_Input/LICENSE.txt"])
    (lists / "milk10k_linked_lesions.json").write_text(p["linked_out"].read_text())
    e.pop("training_hold", None)
    e["adapter_args"] = args()
    recs = list(iter_dataset(e, raw, tmp_path / "work", Counter(), source="raw"))
    assert len(recs) == 8 and {r["group"] for r in recs} == set(LESIONS) - {LINKED, SHARED}


def test_exclusion_pattern_drops_the_listed_lesions_at_shard_build(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "FETCH_LISTS", tmp_path)
    (tmp_path / "x.json").write_text(json.dumps({"ids": [LINKED]}))
    recs = [{"group": "IL_0000001", "relpath": "MILK10k_Training_Input/ISIC_9000001.jpg"},
            {"group": LINKED, "relpath": "MILK10k_Training_Input/ISIC_9000003.jpg"},
            {"group": LINKED, "relpath": "MILK10k_Training_Input/ISIC_9000004.jpg"}]
    e = {"id": EID, "training_exclude": {"ids_file": "x.json", "pattern": f.EXCLUDE_PATTERN}}
    stats = Counter()
    kept = B.apply_exclusions(e, recs, stats)
    assert [r["group"] for r in kept] == ["IL_0000001"] and stats["training_exclude:records"] == 2
    assert re.findall(f.EXCLUDE_PATTERN, "IL_0000002 MILK10k_Training_Input/ISIC_9000003.jpg") == ["IL_0000002"]


# ---- the registry entry, its ledger row and the fetch_config block ------------------------------------------------------
def test_registry_entry():
    assert validate_entry(E, EID) == []
    assert E["id"] == EID and E.get("role", "train") == "train" and E["mmbu_source_risk"] == "nc_hidden_only"
    lic = E["license"]
    assert (lic["tier"], lic["commercial_ok"], lic["redistribution_ok"], lic["derivatives_ok"]) == ("B", False, True, True)
    assert lic["url"] == "https://creativecommons.org/licenses/by-nc/4.0/" and lic["permission"] is None
    assert [r["ref"] for r in E["source"]["download"]] == TRAIN_URLS
    assert all(r["method"] == "http" for r in E["source"]["download"])
    refs = " ".join(r["ref"] for r in E["source"]["download"])
    assert "Test" not in refs and "Benchmark" not in refs and "dataverse" not in refs
    assert row_for(E)["host"] == "challenge.isic-archive.com isic-archive.s3.amazonaws.com"
    assert [lab["native"] for lab in E["labels"]] == NATIVES
    assert all(lab["provenance"].startswith("https://challenge.isic-archive.com/landing/milk10k/") for lab in E["labels"])
    assert E["split"]["use"] == ["train"] and E["split"]["group_key"] == "lesion_id"
    assert E["adapter_args"]["holdout_frac"] == 0.08 and E["source"]["download_group"] == "milk10k"
    md = E["metadata"]
    assert md["submodality"] is None and md["submodality_note"] and md["modality"] == "optical imaging"
    assert {s["submodality"] for s in E["adapter_args"]["image_types"].values()} == {"dermoscopy", "clinical photography"}


def test_ledger_row():
    """Registered as pending; the stamp (tools/stamp_ledger_rows.py, by the user only) changes only the decision
    columns, so every other column stays equal to the row the YAML generates."""
    row = load_ledger()[EID]
    assert row["terms_hash"] == terms_hash(E) and row["tier"] == "B"
    if row["status"] == "pending":
        assert row["approved_by"] == "" and row["approved_date"] == ""
    else:
        assert row["status"] == "approved" and row["approved_by"] and row["approved_date"]
    decision = {"status", "approved_by", "approved_date", "notes"}
    assert {k: str(v) for k, v in row_for(E).items() if k not in decision} == \
        {k: v for k, v in row.items() if k not in decision}


def test_hold_until_the_linked_lesion_list_is_in_place():
    """The training_hold stays until the linked-lesion list exists; once the hold is lifted, training_exclude names it."""
    listed = (Path(f.__file__).parent / "milk10k_linked_lesions.json").exists()
    if not listed:
        assert E.get("training_hold") and "linked-lesion" in E["training_hold"]["reason"]
        assert "training_exclude" not in E
    if not E.get("training_hold"):
        assert listed and E["training_exclude"]["ids_file"] == "milk10k_linked_lesions.json"
        assert E["training_exclude"]["pattern"] == f.EXCLUDE_PATTERN
    e = copy.deepcopy(E)
    e.pop("training_hold", None)
    assert split_phrase(e).startswith("official training split; holdout by lesion")


def test_committed_lists_exclude_every_linked_lesion_with_both_images():
    linked = json.loads((Path(f.__file__).parent / "milk10k_linked_lesions.json").read_text())
    members = json.loads((Path(f.__file__).parent / "milk10k_members.json").read_text())
    api, ids = linked["api"], set(linked["ids"])
    assert linked["count"] == len(ids) == 985 and linked["n_lesions"] == api["lesions_checked"] == 5240
    assert ids == set(linked["linked_by_column"]) | set(api["lesions_with_public_images_outside_milk10k"])
    touching = {k: len(v) for k, v in api["linked_lesions_touching"].items()}
    assert touching == {"test_or_validation": 126, "training": 859, "benchmark": 0}
    per_lesion = Counter(Path(m).parent.name for m in members["members"] if m.endswith(".jpg"))
    assert not set(per_lesion) & ids and len(per_lesion) == 5240 - 985 and set(per_lesion.values()) == {2}
    assert members["counts"]["linked_lesion_images_not_listed"] == 2 * 985


@pytest.mark.skipif(not _extract_cfg("milk10k"), reason="fetch_config block milk10k not merged yet (handed over at "
                    "scratch/v96_prep/fetch_blocks/milk10k_diagnosis.yaml)")
def test_fetch_config_block():
    cfg = _extract_cfg("milk10k")
    assert cfg["include_from"] == "fetch_lists/milk10k_members.json" and Path(f.MEMBERS_OUT).name == "milk10k_members.json"
    assert sorted(cfg["exclude"]) == sorted(FETCH_BLOCK["exclude"])
    assert not any(k in cfg for k in ("manual_reviewed", "range_members", "into", "into_stem"))


def test_fetch_block_rules_never_drop_a_training_image():
    for name in (f"MILK10k_Training_Input/{i}.jpg" for i, _, _ in images()):
        assert not _excluded(name, FETCH_BLOCK["exclude"])
    for name in ("__MACOSX/a/._b.jpg", "MILK10k_Test_Input/ISIC_1.jpg", "x/MILK10k_Benchmark/ISIC_2.jpg", ".DS_Store"):
        assert _excluded(name, FETCH_BLOCK["exclude"])
