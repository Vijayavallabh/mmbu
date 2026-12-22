"""BBBC041 (bbbc041_malaria): the registry entry and its ledger row, the post-stamp member-list builder
(fetch_lists/bbbc041_members.py: ledger gate first, central directory, documents and annotation files only, the release
paper's time-course holdout) on synthetic archives, and the adapter on a synthetic release (Keras R-CNN schema boxes,
difficult and RBC-overlap handling, the count unit test of E8, the member-review and on-disk guards, near-duplicate
groups). No real data is read: nothing of BBBC041 is on disk before the stamp, and every archive here is made up."""
import copy
import hashlib
import io
import json
import random
import zipfile
from collections import Counter
from pathlib import Path

import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, iter_dataset
from data_engine.adapters.custom import bbbc041 as m
from data_engine.build_shards import class_key, eligible, task_labels
from data_engine.fetch_lists import bbbc041_members as bm
from data_engine.guard import ComplianceError
from data_engine.msv.build_counting import count_answers_question, objects_of
from data_engine.registry.ledger import DATASETS, load_ledger, terms_hash
from data_engine.registry.qa import check_entry
from data_engine.registry.validate import validate_entry
from package.model_card import split_phrase

EID = "bbbc041_malaria"
ENTRY = yaml.safe_load((DATASETS / f"{EID}.yaml").read_text())
NATIVES = {lab["native"] for lab in ENTRY["labels"]}


# ---- registry and ledger --------------------------------------------------------------------------------------------
def test_registry_entry():
    e = ENTRY
    assert validate_entry(e, EID) == [] and check_entry(e, EID) == []
    assert e["adapter"] == "custom" and e["source"]["download_group"] == bm.GROUP == "bbbc041"
    assert e.get("role", "train") == "train" and e["mmbu_source_risk"] == "nc_hidden_only"
    (ref,) = e["source"]["download"]
    assert ref["method"] == "http" and ref["ref"] == bm.URL and ref["filename"] == "malaria.zip"
    assert ref["size_gb"] == bm.PAGE_GB and "bytes" not in ref and "md5" not in ref   # the page publishes neither
    lic = e["license"]
    assert lic["tier"] == "B" and lic["terms"].startswith("CC BY-NC-SA 3.0") and lic["permission"] is None
    assert lic["url"] == "https://creativecommons.org/licenses/by-nc-sa/3.0/" and lic["generator"] is None
    assert (lic["redistribution_ok"], lic["derivatives_ok"], lic["commercial_ok"]) == (True, True, False)
    assert lic["needs_human"].startswith("(0) LEDGER STAMP PENDING")
    assert "(3a)" in lic["needs_human"] and "(3b)" in lic["needs_human"]
    sp = e["split"]
    assert sp["use"] == ["train"] and sp["group_key"] == "near_duplicate_cluster"
    assert "time course" in sp["official"]["train"] and "time-course set" in sp["official"]["test"]
    assert "2026-12-22" in sp["official"]["train"] and "test.json" in sp["official"]["test"]
    d = sp["disclosure"]                                      # the user's ruling on 3a, stated in the model card's phrase
    assert "2026-12-22 11:07:32 CET" in d["ruling"] and "yes to both, train on BBBC041's list" in d["ruling"]
    assert d["since"] == "2026-12-22" and "kind" not in d
    phrase = split_phrase(e)
    assert phrase == (f"official training split ({' '.join(d['inseparable_eval'].split())}); holdout by near-duplicate "
                      "image cluster")
    assert "its own training list was taken as the paper's training part" in phrase and "unpublished" in phrase
    md = e["metadata"]
    assert (md["modality"], md["submodality"], md["specimen"], md["body_part"], md["stain"]) == (
        "light microscopy", "brightfield", "human smear", "blood", "giemsa")
    a = e["adapter_args"]
    assert a["member_list"] == bm.OUT.name and a["member_review"].startswith("2026-12-22") and a["holdout_frac"] == 0.08
    assert {v for v in a["label_values"].values() if v} == NATIVES and a["label_values"]["difficult"] is None
    assert a["rbc_native"] in NATIVES and set(a["infected"]) == {"gametocyte", "ring", "trophozoite", "schizont"}
    assert a["near_dup_max_dist"] == 0.10 and a["check_md5"] is True
    counting = [t for t in e["tasks"] if t["type"] == "counting"]
    assert len(counting) == 1 and (counting[0]["objects"], counting[0]["singular"]) == ("infected cells", "infected cell")
    assert [t["type"] for t in e["tasks"]] == ["grounded_box", "detection", "counting"]
    assert "training_hold" not in e and "POST-STAMP BUILD (2026-12-22" in e["notes"]      # lifted after the checks


def test_ledger_row_pending_or_human_stamped():
    row = load_ledger()[EID]
    assert row["terms_hash"] == terms_hash(ENTRY) and row["tier"] == "B"
    assert row["status"] in ("pending", "approved")
    assert bool(row["approved_by"]) == bool(row["approved_date"]) == (row["status"] == "approved")
    assert row["host"] == "bbbc.broadinstitute.org data.broadinstitute.org"
    assert row["split_policy"] == "use=train; group=near_duplicate_cluster"
    assert row["download_refs"] == f"http:{bm.URL}" and row["mmbu_source_risk"] == "nc_hidden_only"


def test_fetch_config_block_once_integrated():
    from data_engine.download import _excluded, _extract_cfg
    cfg = _extract_cfg(bm.GROUP)
    if not cfg:
        pytest.skip("fetch_config bbbc041 block not integrated yet (handed to the newdata-v96 close)")
    assert cfg["include_from"] == "fetch_lists/bbbc041_members.json" and cfg["range_members"] is True
    for name in ("x/test_labels.json", "x/Test/a.png", "x/validation_labels.json", "x/val/a.png", "x/train_val.json",
                 "x/holdout/a.jpg", "x/hold-out.csv", "x/eval_set.json", "x/dev/a.png", "__MACOSX/x/._a.png",
                 "x/._a.png", "x/.DS_Store"):
        assert _excluded(name, cfg["exclude"]), name
        assert bm.split_mark(name) == "eval" or bm.member_kind(name) == "meta", name
    for name in ("x/train_labels.json", "x/trainset/a.png", "x/images/00ab12cd-34ef.png", "x/README.md"):
        assert not _excluded(name, cfg["exclude"]), name


# ---- synthetic release ------------------------------------------------------------------------------------------------
def _img(seed: int, w: int = 64, h: int = 48, fmt: str = "PNG") -> bytes:
    rnd = random.Random(seed)
    im = Image.new("RGB", (w, h))
    im.putdata([(rnd.randrange(256), rnd.randrange(256), rnd.randrange(256)) for _ in range(w * h)])
    buf = io.BytesIO()
    im.save(buf, fmt)
    return buf.getvalue()


def _obj(cat, r0, c0, r1, c1):
    return {"bounding_box": {"minimum": {"r": r0, "c": c0}, "maximum": {"r": r1, "c": c1}}, "category": cat}


def _row(pathname, data, objects, w=64, h=48):
    return {"image": {"checksum": hashlib.md5(data).hexdigest(), "pathname": pathname,
                      "shape": {"r": h, "c": w, "channels": 3}}, "objects": objects}


def _zip(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for n, b in members.items():
            z.writestr(n, b)
    return buf.getvalue()


OBJS = [_obj("red blood cell", 0, 0, 10, 10), _obj("trophozoite", 20, 20, 30, 32)]


def release_partition():
    """Archive with its own partition: a training and a test annotation file, all images in one folder, a README."""
    imgs = {f"rel/images/img{k:02d}.png": _img(k) for k in range(1, 7)}
    train = [_row(f"/images/img{k:02d}.png", imgs[f"rel/images/img{k:02d}.png"], OBJS) for k in (1, 2, 3, 4)]
    test = [_row(f"/images/img{k:02d}.png", imgs[f"rel/images/img{k:02d}.png"], [_obj("secret", 0, 0, 5, 5)])
            for k in (5, 6)]
    members = {"rel/train_labels.json": json.dumps(train).encode(), "rel/test_labels.json": json.dumps(test).encode(),
               "rel/README.txt": b"Three sets; the test file holds the time course images.\n",
               "__MACOSX/rel/._README.txt": b"junk"}
    members.update(imgs)
    return members


def combined():
    """Archive without a partition: one combined annotation file, images in per-set folders."""
    sets = {"brazil": (1, 2), "thailand": (3, 4), "timecourse": (5, 6)}
    imgs, rows = {}, []
    for folder, ks in sets.items():
        for k in ks:
            name = f"data/{folder}/f{k}.jpg"
            imgs[name] = _img(k, fmt="JPEG")
            objs = OBJS if folder != "timecourse" else [_obj("only_in_holdout", 0, 0, 5, 5)]
            rows.append(_row(f"{folder}/f{k}.jpg", imgs[name], objs))
    members = {"data/labels.json": json.dumps(rows).encode(), "data/LICENSE.txt": b"CC BY-NC-SA 3.0\n"}
    members.update(imgs)
    return members


RULE_COMBINED = {"field": "member", "regex": r"^data/(?P<set>[a-z]+)/", "basis": "member folders name the sets",
                 "map": {"brazil": "brazil", "thailand": "southeast_asia", "timecourse": "time_course"}}


class Source:
    """The HTTP source stand-in over an in-memory archive; records every byte range requested."""

    def __init__(self, data: bytes):
        self.data, self.ranges, self.calls = data, [], 0

    def __call__(self, url):
        assert url == bm.URL
        self.calls += 1

        def fetch(start, end):
            self.ranges.append((start, end))
            return self.data[start:end + 1]
        return fetch, len(self.data)


def _spans(data: bytes, names) -> list[tuple[int, int, str]]:
    """[(first byte, last byte, name)] of the local header + data of each named member."""
    out = []
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for i in z.infolist():
            if i.filename in names:
                hdr = 30 + len(i.filename.encode()) + len(i.extra)
                out.append((i.header_offset, i.header_offset + hdr + i.compress_size - 1, i.filename))
    return out


def _touched(src: Source, data: bytes, names) -> list[str]:
    return sorted({n for a, b, n in _spans(data, names) for s, e in src.ranges if s <= b and e >= a})


@pytest.fixture
def gate(monkeypatch):
    calls = []
    monkeypatch.setattr("data_engine.registry.ledger.assert_download_allowed",
                        lambda dataset_id, url, *a, **k: calls.append((dataset_id, url)))
    monkeypatch.setattr(bm, "size_matches_page", lambda size: True)
    return calls


# ---- member-list builder --------------------------------------------------------------------------------------------
def test_split_marks_and_kinds():
    assert bm.split_mark("rel/train_labels.json") == "train" and bm.split_mark("rel/training.json") == "train"
    for n in ("rel/test_labels.json", "x/Testing/a.png", "x/val.json", "x/validation/a.png", "x/hold-out.csv",
              "x/heldout.json", "x/eval.json", "x/train_val.json", "x/dev/a.png"):
        assert bm.split_mark(n) == "eval", n
    for n in ("x/testis.png", "x/validated.json", "x/images/00ab12cd-34ef-56ab.png", "x/labels.json"):
        assert bm.split_mark(n) is None, n
    assert bm.member_kind("a/README.txt") == "document" and bm.member_kind("a/README") == "document"
    assert bm.member_kind("a/datasheet.pdf") == "document" and bm.member_kind("a/LICENSE.txt") == "document"
    assert bm.member_kind("a/metadata.csv") == "annotation" and bm.member_kind("a/metadata.json") == "annotation"
    assert bm.member_kind("a/b.json") == "annotation" and bm.member_kind("a/b.JPG") == "image"
    assert bm.member_kind("__MACOSX/a/._b.png") == "meta" and bm.member_kind("a/model.h5") == "other"


def test_size_matches_the_page():
    assert bm.size_matches_page(2_260_000_000) and bm.size_matches_page(int(2.26 * 2 ** 30))
    assert not bm.size_matches_page(2_250_000_000) and not bm.size_matches_page(1_000_000)


def test_gate_runs_before_any_request(monkeypatch):
    src = Source(_zip(release_partition()))

    def refuse(*a, **k):
        raise ComplianceError("bbbc041_malaria: ledger row is pending; a human must approve it")
    monkeypatch.setattr("data_engine.registry.ledger.assert_download_allowed", refuse)
    with pytest.raises(ComplianceError):
        bm.build(source=src, paper_check="ruling: test", check_exclude=False)
    with pytest.raises(ComplianceError):
        bm.review(source=src)
    assert src.calls == 0 and src.ranges == []


def test_unstamped_row_stops_the_real_gate():
    if load_ledger()[EID]["status"] == "approved":
        pytest.skip("the row is stamped: the gate lets the build through")
    with pytest.raises(ComplianceError):
        bm.gate()


def test_review_reads_only_the_directory_and_documents(gate, tmp_path):
    data = _zip(release_partition())
    src = Source(data)
    rv = bm.review(source=src, docs_dir=tmp_path / "docs")
    assert gate == [(EID, bm.URL)]
    lay = rv["layout"]
    assert lay["case"] == "release_partition" and lay["split_marked"] == ["rel/test_labels.json", "rel/train_labels.json"]
    assert [d["name"] for d in rv["documents"]] == ["rel/README.txt"] and "time course" in rv["documents"][0]["text"]
    assert (tmp_path / "docs/rel/README.txt").read_bytes().startswith(b"Three sets")
    others = [n for n in release_partition() if n != "rel/README.txt"]
    assert _touched(src, data, others) == []                  # no annotation file, no image, no test file


def test_release_partition_reads_only_the_training_file(gate):
    data = _zip(release_partition())
    src = Source(data)
    out = bm.build(source=src, paper_check="ruling: the user, 2026-12-21, stamp note (3a) yes", check_exclude=False)
    assert out["case"] == "release_partition" and out["annotation_files"] == ["rel/train_labels.json"]
    assert out["images"] == {f"/images/img{k:02d}.png": f"rel/images/img{k:02d}.png" for k in (1, 2, 3, 4)}
    assert out["members"] == sorted(["rel/train_labels.json", "rel/README.txt"] +
                                    [f"rel/images/img{k:02d}.png" for k in (1, 2, 3, 4)])
    assert out["category_counts"] == {"red blood cell": 4, "trophozoite": 4} and out["skip_pathnames"] == []
    assert out["basis"]["paper_check"].startswith("ruling:") and out["basis"]["set_rule"] is None
    assert "rel/test_labels.json" in out["not_listed_files"] and out["unannotated_images"] == 2
    # the test file and the test images were never transferred
    assert _touched(src, data, ["rel/test_labels.json", "rel/images/img05.png", "rel/images/img06.png"]) == []


def test_release_partition_without_a_basis_is_not_ready(gate):
    src = Source(_zip(release_partition()))
    with pytest.raises(bm.NotReady):
        bm.build(source=src, check_exclude=False)
    with pytest.raises(ValueError):
        bm.build(source=src, no_split_ruling="ruling: x", check_exclude=False)
    with pytest.raises(ValueError):                           # a basis must say what it rests on
        bm.build(source=src, paper_check="yes", check_exclude=False)


def test_release_partition_with_a_set_rule_drops_time_course_rows(gate):
    mem = release_partition()
    train = json.loads(mem["rel/train_labels.json"])
    for row in train[2:]:
        row["image"]["pathname"] = row["image"]["pathname"].replace("/images/", "/images/tc_")
    for k in (3, 4):
        mem[f"rel/images/tc_img{k:02d}.png"] = mem.pop(f"rel/images/img{k:02d}.png")
    mem["rel/train_labels.json"] = json.dumps(train).encode()
    rule = {"field": "pathname", "regex": r"/images/(?P<set>tc_)?img", "basis": "test",
            "map": {"tc_": "time_course"}}
    with pytest.raises(ValueError):                           # an unmapped set value stops the build
        bm.build(source=Source(_zip(mem)), set_rule=rule, check_exclude=False)
    rule = {"field": "pathname", "regex": r"/images/(?P<set>tc_|)img", "basis": "test",
            "map": {"tc_": "time_course", "": "brazil"}}
    out = bm.build(source=Source(_zip(mem)), set_rule=rule, check_exclude=False)
    assert sorted(out["images"]) == ["/images/img01.png", "/images/img02.png"]
    assert out["skip_pathnames"] == ["/images/tc_img03.png", "/images/tc_img04.png"]
    assert out["sets"] == {"brazil": 2, "time_course": 2} and "rel/images/tc_img03.png" not in out["members"]


def test_combined_needs_a_set_rule_or_a_ruling(gate):
    data = _zip(combined())
    with pytest.raises(bm.NotReady):
        bm.build(source=Source(data), check_exclude=False)
    with pytest.raises(ValueError):
        bm.build(source=Source(data), paper_check="ruling: x", check_exclude=False)
    src = Source(data)
    out = bm.build(source=src, set_rule=RULE_COMBINED, check_exclude=False)
    assert out["case"] == "combined" and out["annotation_files"] == ["data/labels.json"]
    assert sorted(out["images"].values()) == ["data/brazil/f1.jpg", "data/brazil/f2.jpg", "data/thailand/f3.jpg",
                                              "data/thailand/f4.jpg"]
    assert out["skip_pathnames"] == ["timecourse/f5.jpg", "timecourse/f6.jpg"]
    assert out["sets"] == {"brazil": 2, "southeast_asia": 2, "time_course": 2}
    assert "only_in_holdout" not in out["category_counts"]   # time-course labels are never counted
    assert "data/timecourse/f5.jpg" not in out["members"] and "data/LICENSE.txt" in out["members"]
    assert _touched(src, data, ["data/timecourse/f5.jpg", "data/timecourse/f6.jpg"]) == []


def test_combined_with_the_no_split_ruling_keeps_every_row(gate):
    out = bm.build(source=Source(_zip(combined())), no_split_ruling="ruling: the user, NU3 for BBBC041",
                   check_exclude=False)
    assert len(out["images"]) == 6 and out["skip_pathnames"] == [] and out["sets"] is None
    assert out["basis"]["no_split_ruling"].startswith("ruling:")


def test_listed_member_matching_the_exclude_stops_the_build(gate, monkeypatch):
    monkeypatch.setattr(bm, "config_exclude", lambda: ["*/brazil/*"])
    with pytest.raises(SystemExit):
        bm.build(source=Source(_zip(combined())), set_rule=RULE_COMBINED)


def test_training_row_pointing_at_an_evaluation_image_stops_the_build(gate):
    mem = release_partition()
    mem["rel/test/img09.png"] = _img(9)
    train = json.loads(mem["rel/train_labels.json"]) + [_row("/test/img09.png", mem["rel/test/img09.png"], OBJS)]
    mem["rel/train_labels.json"] = json.dumps(train).encode()
    with pytest.raises(ValueError, match="evaluation-marked"):
        bm.build(source=Source(_zip(mem)), paper_check="ruling: x", check_exclude=False)


def test_resolve():
    imgs = ["a/images/x.png", "a/images/y.png", "b/z.png", "c/z.png"]
    assert bm.resolve(["/images/x.png", "a/images/y.png"], imgs) == {"/images/x.png": "a/images/x.png",
                                                                      "a/images/y.png": "a/images/y.png"}
    with pytest.raises(ValueError):
        bm.resolve(["z.png"], imgs)                           # ambiguous file name
    with pytest.raises(ValueError):
        bm.resolve(["/images/q.png"], imgs)                   # no member
    with pytest.raises(ValueError):
        bm.resolve(["/images/x.png", "x.png"], imgs)          # two pathnames, one member


def test_check_rule_and_basis():
    with pytest.raises(ValueError):
        bm.check_rule({"field": "member", "regex": "x", "map": {"a": "brazil"}, "basis": "b"})   # no 'set' group
    with pytest.raises(ValueError):
        bm.check_rule({**RULE_COMBINED, "map": {"brazil": "elsewhere"}})
    with pytest.raises(ValueError):
        bm.check_rule({**RULE_COMBINED, "field": "size"})
    assert bm.check_basis("document: rel/README.txt: 'the test file holds the time course images'", "x",
                          ("document", "ruling"))
    with pytest.raises(ValueError):
        bm.check_basis("ruling:", "x", ("ruling",))


def test_parse_rows_refuses_other_schemas():
    with pytest.raises(ValueError):
        bm.parse_rows(b'{"images": []}', "x.json")
    with pytest.raises(ValueError):
        bm.parse_rows(json.dumps([{"file": "a.png"}]).encode(), "x.json")


@pytest.mark.skipif(not bm.OUT.is_file(), reason="member list not built yet (after the stamp)")
def test_committed_member_list():
    data = json.loads(bm.OUT.read_text())
    assert data["group"] == bm.GROUP and data["source"] == bm.URL and bm.size_matches_page(data["archive_bytes"])
    assert data["members"] == sorted(set(data["annotation_files"]) | set(data["images"].values()) |
                                     set(data["documents"]))
    assert not any(bm.split_mark(n) == "eval" for n in data["members"])
    basis = data["basis"]
    assert basis["set_rule"] is None and basis["no_split_ruling"] is None
    assert basis["paper_check"].startswith("ruling: user, 2026-12-22 11:07:32 CET")     # question 3a, AMENDMENTS.md
    assert data["case"] == "release_partition" and data["annotation_files"] == ["malaria/training.json"]
    assert len(data["images"]) == data["kept_rows"] == 1208 and data["n_members"] == 1209
    assert data["image_members"] == 1328 and data["unannotated_images"] == 120 and data["skip_pathnames"] == []
    assert "malaria/test.json" not in data["members"] and "malaria/test.json" in data["not_listed_files"]
    assert all(n.startswith("malaria/images/") and n.endswith(".png") for n in data["images"].values())
    # the member review: every category string of the list is mapped, and nothing else is
    assert set(data["category_counts"]) == set(ENTRY["adapter_args"]["label_values"])


# ---- adapter ----------------------------------------------------------------------------------------------------------
def _release_on_disk(tmp_path, monkeypatch, rows_spec, extra_files=None, skip=()):
    """Write images, one annotation file and the member list; returns (raw dir, entry, rows)."""
    raw = tmp_path / "raw"
    lists = tmp_path / "lists"
    lists.mkdir()
    rows, images = [], {}
    for k, (name, objs) in enumerate(rows_spec):
        data = _img(100 + k)
        (raw / "rel/images").mkdir(parents=True, exist_ok=True)
        if name not in skip:
            (raw / f"rel/images/{name}").write_bytes(data)
            images[f"/images/{name}"] = f"rel/images/{name}"
        rows.append(_row(f"/images/{name}", data, objs))
    (raw / "rel/train_labels.json").write_text(json.dumps(rows))
    for rel, b in (extra_files or {}).items():
        (raw / rel).parent.mkdir(parents=True, exist_ok=True)
        (raw / rel).write_bytes(b)
    ml = {"case": "release_partition", "basis": {"paper_check": "ruling: test"}, "annotation_files":
          ["rel/train_labels.json"], "annotation_rows": {"rel/train_labels.json": len(rows)}, "images": images,
          "skip_pathnames": sorted(f"/images/{n}" for n in skip), "documents": []}
    ml["members"] = sorted({"rel/train_labels.json", *images.values()})
    (lists / "bbbc041_members.json").write_text(json.dumps(ml))
    monkeypatch.setattr(m, "FETCH_LISTS", lists)
    entry = copy.deepcopy(ENTRY)
    entry["adapter_args"]["member_review"] = "test: reviewed"
    return raw, entry, rows


def _recs(raw, entry, tmp_path):
    st = Counter()
    recs = list(iter_dataset(entry, raw, tmp_path / "work", st, source="raw"))
    return recs, st


FIELDS = [
    ("a.png", [_obj("red blood cell", 0, 0, 10, 10), _obj("red blood cell", 30, 30, 40, 40), _obj("ring", 12, 12, 20, 22),
               _obj("trophozoite", 25, 2, 35, 12), _obj("leukocyte", 2, 40, 14, 60)]),
    ("b.png", [_obj("red blood cell", 0, 0, 10, 10), _obj("difficult", 20, 20, 30, 30), _obj("schizont", 5, 30, 15, 45)]),
    ("c.png", [_obj("red blood cell", 0, 0, 10, 10), _obj("red blood cell", 20, 20, 30, 30)]),
    ("d.png", [_obj("red blood cell", 0, 0, 12, 12), _obj("gametocyte", 1, 1, 12, 12), _obj("ring", 40, 50, 60, 80)]),
    ("e.png", [_obj("red blood cell", 0, 0, 10, 10), _obj("difficult", 1, 1, 11, 11), _obj("red blood cell", 20, 20, 30, 30)]),
]


def test_records_boxes_labels_count_and_gates(tmp_path, monkeypatch):
    raw, entry, _ = _release_on_disk(tmp_path, monkeypatch, FIELDS)
    recs, st = _recs(raw, entry, tmp_path)
    by = {Path(r["relpath"]).name: r for r in recs}
    assert set(by) == {"a.png", "b.png", "c.png", "d.png", "e.png"} and st["invalid_records"] == 0
    a = by["a.png"]                                           # mixed field: its RBC boxes are dropped
    assert a["box_labels"] == ["ring", "trophozoite", "leukocyte"]
    assert a["boxes"][0] == [12.0, 12.0, 10.0, 8.0]              # x = min.c, y = min.r, w = max.c - min.c
    assert a["boxes"][2] == [40.0, 2.0, 20.0, 12.0]
    assert a["count"] == 2 and a["detection_ok"] and a["official_split"] == "train" and a["size"] == [64, 48]
    b = by["b.png"]                                           # a difficult box: dropped, field uncertain
    assert b["box_labels"] == ["schizont"] and b["count"] is None and not b["detection_ok"]
    c = by["c.png"]                                           # RBCs only: box-grounded only, no detection
    assert c["count"] == 0 and not c["detection_ok"] and c["labels"] == ["RBC"] and len(c["boxes"]) == 2
    d = by["d.png"]
    assert d["box_labels"] == ["gametocyte", "ring"] and d["boxes"][1] == [50.0, 40.0, 14.0, 8.0]   # clipped to 64 px
    e = by["e.png"]                                           # the RBC box doubling the difficult cell is dropped
    assert e["box_labels"] == ["RBC"] and e["boxes"] == [[20.0, 20.0, 10.0, 10.0]] and e["count"] is None
    assert st["drop:difficult"] == 2 and st["drop:rbc_overlap"] == 1 and st["drop:rbc_in_mixed_field"] == 4


def test_count_answers_the_question(tmp_path, monkeypatch):
    """E8 / READY (19): every counting-eligible record's count is the number of the objects the item names (the registry
    counting task names 'infected cells'), and the count is exactly the infected-cell boxes of the record."""
    raw, entry, _ = _release_on_disk(tmp_path, monkeypatch, FIELDS)
    recs, _ = _recs(raw, entry, tmp_path)
    infected = set(entry["adapter_args"]["infected"])
    eligible_recs = [r for r in recs if eligible(r, "counting")]
    assert {Path(r["relpath"]).name for r in eligible_recs} == {"a.png", "d.png"}
    for r in eligible_recs:
        assert count_answers_question(entry, r) and objects_of(entry, r) == "infected cells"
        assert r["count"] == sum(lab in infected for lab in r["box_labels"])
    assert all(r["count"] is None for r in recs if "b.png" in r["relpath"])


def test_detection_never_asks_for_red_blood_cells(tmp_path, monkeypatch):
    raw, entry, _ = _release_on_disk(tmp_path, monkeypatch, FIELDS)
    recs, _ = _recs(raw, entry, tmp_path)
    idx = [r for r in recs if eligible(r, "detection")]
    assert {Path(r["relpath"]).name for r in idx} == {"a.png", "d.png"}
    assert not any("RBC" in r["box_labels"] for r in idx)    # by construction, whatever the class frequencies
    freq = Counter(lab for r in idx for lab in task_labels(r, "detection"))
    assert "RBC" not in {class_key(r, "detection", freq) for r in idx}
    box_idx = [r for r in recs if eligible(r, "grounded_box")]
    gfreq = Counter(lab for r in box_idx for lab in task_labels(r, "grounded_box"))
    keys = {Path(r["relpath"]).name: class_key(r, "grounded_box", gfreq) for r in box_idx}
    assert keys["c.png"] == keys["e.png"] == "RBC" and keys["a.png"] != "RBC" and keys["d.png"] != "RBC"


def test_unknown_category_raises(tmp_path, monkeypatch):
    raw, entry, _ = _release_on_disk(tmp_path, monkeypatch, [("a.png", [_obj("platelet", 0, 0, 5, 5)])])
    with pytest.raises(AdapterError, match="unknown category"):
        _recs(raw, entry, tmp_path)


def test_skipped_rows_are_never_looked_at(tmp_path, monkeypatch):
    """A time-course row on skip_pathnames is skipped before its objects: an unknown category in it raises nothing."""
    spec = FIELDS[:1] + [("tc.png", [_obj("never-mapped", 0, 0, 5, 5)])]
    raw, entry, _ = _release_on_disk(tmp_path, monkeypatch, spec, skip=("tc.png",))
    recs, st = _recs(raw, entry, tmp_path)
    assert [Path(r["relpath"]).name for r in recs] == ["a.png"] and st["skip:holdout_set_row"] == 1


def test_refuses_until_the_member_review(tmp_path, monkeypatch):
    raw, entry, _ = _release_on_disk(tmp_path, monkeypatch, FIELDS)
    entry["adapter_args"]["member_review"] = None
    with pytest.raises(AdapterError, match="member_review"):
        _recs(raw, entry, tmp_path)


def test_refuses_without_the_member_list(tmp_path, monkeypatch):
    raw, entry, _ = _release_on_disk(tmp_path, monkeypatch, FIELDS)
    (m.FETCH_LISTS / "bbbc041_members.json").unlink()
    with pytest.raises(AdapterError, match="not built yet"):
        _recs(raw, entry, tmp_path)


@pytest.mark.parametrize("extra", ["rel/test_labels.json", "rel/images/unlisted.png"])
def test_unlisted_file_on_disk_stops_the_adapter(tmp_path, monkeypatch, extra):
    raw, entry, _ = _release_on_disk(tmp_path, monkeypatch, FIELDS, extra_files={extra: b"x"})
    with pytest.raises(AdapterError, match="not on the member list"):
        _recs(raw, entry, tmp_path)


def test_state_dirs_are_ignored(tmp_path, monkeypatch):
    raw, entry, _ = _release_on_disk(tmp_path, monkeypatch, FIELDS,
                                     extra_files={"_review_docs/rel/README.txt": b"x", "download_log.jsonl": b"{}"})
    recs, _ = _recs(raw, entry, tmp_path)
    assert len(recs) == 5


def test_md5_and_shape_mismatches_are_skipped(tmp_path, monkeypatch):
    raw, entry, rows = _release_on_disk(tmp_path, monkeypatch, FIELDS)
    rows[0]["image"]["checksum"] = "0" * 32
    rows[1]["image"]["shape"]["r"] = 47
    (raw / "rel/train_labels.json").write_text(json.dumps(rows))
    recs, st = _recs(raw, entry, tmp_path)
    assert len(recs) == 3 and st["skip:md5_mismatch"] == 1 and st["skip:shape_mismatch"] == 1


def test_row_neither_kept_nor_skipped_raises(tmp_path, monkeypatch):
    raw, entry, rows = _release_on_disk(tmp_path, monkeypatch, FIELDS)
    rows.append(_row("/images/zz.png", b"x", OBJS))
    (raw / "rel/train_labels.json").write_text(json.dumps(rows))
    ml = json.loads((m.FETCH_LISTS / "bbbc041_members.json").read_text())
    ml["annotation_rows"] = {"rel/train_labels.json": len(rows)}
    (m.FETCH_LISTS / "bbbc041_members.json").write_text(json.dumps(ml))
    with pytest.raises(AdapterError, match="neither kept nor skipped"):
        _recs(raw, entry, tmp_path)


def test_label_values_must_map_to_natives(tmp_path, monkeypatch):
    raw, entry, _ = _release_on_disk(tmp_path, monkeypatch, FIELDS)
    entry["adapter_args"]["label_values"]["red blood cell"] = "red cell"
    with pytest.raises(AdapterError, match="label_values"):
        _recs(raw, entry, tmp_path)


def test_near_duplicate_images_share_a_group(tmp_path, monkeypatch):
    raw, entry, rows = _release_on_disk(tmp_path, monkeypatch, FIELDS)
    copy_bytes = (raw / "rel/images/a.png").read_bytes()
    (raw / "rel/images/c.png").write_bytes(copy_bytes)       # c is a byte copy of a
    rows[2]["image"]["checksum"] = hashlib.md5(copy_bytes).hexdigest()
    (raw / "rel/train_labels.json").write_text(json.dumps(rows))
    recs, _ = _recs(raw, entry, tmp_path)
    g = {Path(r["relpath"]).name: r["group"] for r in recs}
    assert g["a.png"] == g["c.png"] and len({g["a.png"], g["b.png"], g["d.png"], g["e.png"]}) == 4
    assert {r["split"] for r in recs} <= {"train", "holdout"}
    entry["adapter_args"]["group_token"] = r"images/(?P<g>[ab])"
    with pytest.raises(AdapterError, match="group_token"):
        _recs(raw, entry, tmp_path)
    entry["adapter_args"]["group_token"] = r"images/(?P<g>[a-z])"
    recs, _ = _recs(raw, entry, tmp_path)
    assert len({r["group"] for r in recs}) == 4


def test_context_args_come_from_the_registry():
    """The adapter reads only registry adapter_args (no hidden defaults that differ from the YAML)."""
    a = {**ENTRY["adapter_args"], "member_review": None}
    ctx = Context(ENTRY, Path("/nonexistent"), Path("/nonexistent"), a)
    with pytest.raises(AdapterError, match="member_review"):
        list(m.iter_records(ctx))
