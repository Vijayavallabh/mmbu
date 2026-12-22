"""UAAL clinical subset (uaal_clinical_landmarks): the registry entry and its pending ledger row, the download refs (the
earlier versions' archives never reach the generic downloader), the member rules of fetch_lists/uaal_members.py (the v4
include list, the one earlier-version member, the NA-10 comparison, --no-split, --docs, the layout stop of an earlier
version; the ledger gate before any request), the whole-archive fallback for a host that refuses HTTP ranges (--whole,
and the generic whole-file route extracting only the listed members, end to end) and the adapter on
a tiny synthetic release laid out like the paper's (coco_ins_clinical/{annotations,train2017}): category names checked
against the paper, left / right pairs merged (addendum E7), masks only for the mask classes, CVAT RLE masks kept, no count,
refusals for validation material, unknown names, wrong counts and an unset grouping. No real data and no network."""
import copy
import io
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import uaal
from data_engine.build_shards import _ids_in, apply_exclusions, eligible, plan_dataset, MixConfig
from data_engine.download import _extract_cfg, _excluded, download_dataset
from data_engine.fetch_lists import uaal_members as M
from data_engine.guard import ComplianceError
from data_engine.registry.ledger import DATASETS, load_entries, load_ledger, row_for, terms_hash
from data_engine.registry.qa import check_entry
from data_engine.registry.validate import validate_entry
from package.model_card import EXCLUSION, split_phrase

EID = "uaal_clinical_landmarks"
ENTRY = yaml.safe_load((DATASETS / f"{EID}.yaml").read_text())
NATIVES = ["nose", "nostril", "epiglottis", "glottis", "glottic aperture", "vocal fold"]
# the paper's numbering for categories 1-3 (Data Records); the order of 4-8 is not public, so the fixture picks one
CATS = [(1, "right vocal fold"), (2, "left vocal fold"), (3, "glottic aperture"), (4, "right nostril"),
        (5, "left nostril"), (6, "nose"), (7, "epiglottis"), (8, "glottis")]
RLE = {"size": [32, 48], "counts": [100, 20, 1416]}                    # uncompressed RLE (CVAT brush mask), 32 x 48


# ---- registry, ledger, refs ----------------------------------------------------------------------------------------
def test_registry_entry():
    assert validate_entry(ENTRY, EID) == []
    assert check_entry(ENTRY, EID) == []                               # registry QA: no warning
    assert [lab["native"] for lab in ENTRY["labels"]] == NATIVES
    assert [lab["target"] for lab in ENTRY["labels"]] == NATIVES
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "uaal"
    assert ENTRY["split"]["use"] == ["train"] and ENTRY["split"]["group_key"] == "video_id"
    assert ENTRY.get("role", "train") == "train" and ENTRY["mmbu_source_risk"] == "possible_source"
    lic = ENTRY["license"]
    assert lic["tier"] == "A" and lic["terms"].startswith("CC BY 4.0") and lic["permission"] is None
    assert lic["redistribution_ok"] is lic["derivatives_ok"] is lic["commercial_ok"] is True
    assert lic["needs_human"].startswith("(0) LEDGER STAMP PENDING") and f"'{EID} - " in lic["needs_human"]
    assert split_phrase(ENTRY) == "official training split; holdout by video; " + EXCLUSION
    t = [x["type"] for x in ENTRY["tasks"]]
    assert t == ["grounded_box", "grounded_mask", "detection"] and "counting" not in t


def test_empty_exclusion_list_is_wired_and_no_hold_is_left():
    """NA-10: the comparison of 2026-12-22 found nothing to exclude, and the user ruled at 12:21:03 CET that same-named
    images are the same images in v1, v3 and v4, so the 0 exclusions stand and the training_hold is gone."""
    assert "training_hold" not in ENTRY
    assert "2026-12-22 12:21:03 CET" in " ".join(ENTRY["notes"].split())
    te = ENTRY["training_exclude"]
    lst = json.loads((Path(M.HERE) / te["ids_file"]).read_text())
    assert te["ids_file"] == "uaal_training_exclude.json" and lst["ids"] == [] and lst["counts"]["excluded"] == 0
    assert lst["counts"]["current_training_ids"] == 2683
    assert lst["counts"]["v1_training_ids"] == 2686 and lst["counts"]["v3_training_ids"] == 2683
    assert lst["counts"]["not_training_in_v1"] == lst["counts"]["not_training_in_v3"] == 0
    recs = [{"group": "n_AI013", "relpath": f"train2017/n_AI013_{i:04d}.PNG", "image_source": ""} for i in (1, 2)]
    pat = re.compile(te["pattern"])
    assert [_ids_in(r, pat) for r in recs] == [{"n_AI013_0001.PNG"}, {"n_AI013_0002.PNG"}]
    stats = Counter()
    assert apply_exclusions(ENTRY, recs, stats) == recs                # the build reads the list and drops nothing
    assert stats["training_exclude:uaal_training_exclude.json:groups"] == stats["training_exclude:records"] == 0
    assert "training_exclude:uaal_training_exclude.json:groups" in stats


def test_download_refs_are_the_figshare_api_files():
    refs = {r["filename"]: r for r in ENTRY["source"]["download"]}
    assert set(refs) == {"coco_ins_clinical.zip", "coco_ins_clinical_v1.zip", "coco_ins_clinical_v3.zip"}
    want = {"coco_ins_clinical.zip": ("https://ndownloader.figshare.com/files/58388698", 3240235117,
                                      "771ec73c59a1409ac83443c53753d42e", None),
            "coco_ins_clinical_v1.zip": ("https://ndownloader.figshare.com/files/47823952", 3251991632,
                                         "e4483922385e58411705865a6cf4e199", True),
            "coco_ins_clinical_v3.zip": ("https://ndownloader.figshare.com/files/49855845", 3240198966,
                                         "7834a2ab5f0bfd34e2b0c426eb45ee5d", True)}
    for name, (url, size, md5, optional) in want.items():
        r = refs[name]
        assert (r["method"], r["ref"], r["bytes"], r["md5"], r.get("optional")) == ("http", url, size, md5, optional)
    joined = json.dumps(ENTRY["source"]["download"])
    for never in ("58388671", "58388674", "47823964", "zenodo"):       # phantom / visualisation archives, no Zenodo
        assert never not in joined
    assert row_for(ENTRY)["host"] == "doi.org ndownloader.figshare.com"


def test_ledger_row_pending_or_human_stamped():
    row = load_ledger()[EID]
    assert row["terms_hash"] == terms_hash(ENTRY) and row["tier"] == "A" and row["status"] in ("pending", "approved")
    assert bool(row["approved_by"]) == bool(row["approved_date"]) == (row["status"] == "approved")
    assert row["split_policy"] == "use=train; group=video_id"


def test_generic_downloader_skips_the_earlier_archives(tmp_path):
    """With an approved row (simulated here, in memory), the generic route plans only the v4 archive; the v1 and v3
    archives are skipped (optional) and are read only by uaal_members --earlier. Dry run: nothing is requested."""
    entries = load_entries()
    ledger = {EID: {**row_for(entries[EID]), "status": "approved", "approved_by": "test", "approved_date": "2026-12-21"}}
    log = download_dataset(EID, raw_root=tmp_path, ledger=ledger, entries=entries, dry_run=True)
    assert [f["ref"] for f in log["files"]] == ["https://ndownloader.figshare.com/files/58388698"]
    assert all(f.get("dry_run") for f in log["files"])
    assert sorted(log["skipped"]) == ["optional/alternative ref: https://ndownloader.figshare.com/files/47823952",
                                      "optional/alternative ref: https://ndownloader.figshare.com/files/49855845"]
    assert not any(tmp_path.iterdir())


def test_without_the_member_list_nothing_is_requested(tmp_path, monkeypatch):
    """Even with an approved row (simulated in memory) and the handed-over fetch_config block (range route, include
    list), the v4 archive is deferred until uaal_members --list v4 has written the include list: no request is made."""
    from data_engine import download as D, fetchers
    entries = load_entries()
    ledger = {EID: {**row_for(entries[EID]), "status": "approved", "approved_by": "test", "approved_date": "2026-12-21"}}
    block = {"uaal": {"extract": {"include_from": "fetch_lists/_uaal_test_missing.json", "range_members": True}}}
    orig = fetchers.load_config
    monkeypatch.setattr(fetchers, "load_config", lambda *a, **k: {**orig(*a, **k), **block})
    monkeypatch.setattr(D, "fetch_http", lambda *a, **k: pytest.fail("no whole-file request"))
    monkeypatch.setattr(fetchers, "remote_zip_members", lambda *a, **k: pytest.fail("no range request"))
    monkeypatch.setattr(fetchers, "figshare_file_source", lambda *a, **k: pytest.fail("no size request"))
    log = download_dataset(EID, raw_root=tmp_path, ledger=ledger, entries=entries)
    assert not log["files"] and len(log["skipped"]) == 2
    assert log["deferred"] == ["https://ndownloader.figshare.com/files/58388698: extract.include_from "
                               "fetch_lists/_uaal_test_missing.json is not built yet (this group's archives are extracted "
                               "only by that member list)"]
    assert sorted(p.name for p in (tmp_path / "uaal").iterdir()) == ["download_log.jsonl"]


def test_pending_row_refuses_every_request(monkeypatch):
    """Before the stamp the ledger gate refuses, and no request is made (NA-11)."""
    from data_engine import fetchers
    monkeypatch.setattr(fetchers, "figshare_file_source", lambda *a, **k: pytest.fail("no request before the stamp"))
    if load_ledger()[EID]["status"] == "approved":
        pytest.skip("stamped: the gate passes")
    for v in ("v4", "v1", "v3"):
        with pytest.raises(ComplianceError, match="human must approve"):
            M.listing(v)


def test_fetch_config_block_when_integrated():
    """The fetch_config block is added by the integration worktree (it is not in this branch); once it is, it must keep
    the range route on the member list and exclude every validation path."""
    cfg = _extract_cfg("uaal")
    if not cfg:
        pytest.skip("fetch_config uaal not integrated yet")
    assert cfg["include_from"] == "fetch_lists/uaal_members.json" and cfg["range_members"] is True
    assert not cfg.get("into_stem") and not cfg.get("manual_reviewed")
    for name in ("coco_ins_clinical/val2017/0001.png", "coco_ins_clinical/annotations/instances_val2017.json",
                 "coco_ins_clinical/annotation/instances_val2017.json", "coco_ins_phantom/train2017/a.png", "__MACOSX/x",
                 "a/.DS_Store"):
        assert _excluded(name, cfg["exclude"]), name
    for name in ("coco_ins_clinical/train2017/0001.png", "coco_ins_clinical/annotations/instances_train2017.json",
                 "coco_ins_clinical/annotation/instances_train2017.json"):
        assert not _excluded(name, cfg["exclude"]), name


# ---- member rules (names only) -------------------------------------------------------------------------------------
def _names(prefix="coco_ins_clinical/", n_train=3, n_val=2, extra=()):
    out = ([prefix] if prefix else []) + [f"{prefix}annotations/", f"{prefix}annotations/instances_train2017.json",
           f"{prefix}annotations/instances_val2017.json"]
    out += [f"{prefix}train2017/{i:06d}.png" for i in range(n_train)]
    out += [f"{prefix}val2017/{100 + i:06d}.png" for i in range(n_val)]
    out += ["__MACOSX/._x", f"{prefix}.DS_Store", *extra]
    return out


def test_v4_member_list_holds_training_members_only(monkeypatch):
    monkeypatch.setattr(M, "EXPECTED_V4", {"train_images": 3, "val_images": 2})
    names = _names(extra=["coco_ins_clinical/README.txt"])
    sel = M.select_v4(names)
    assert sel["members"] == ["coco_ins_clinical/annotations/instances_train2017.json"] + \
        [f"coco_ins_clinical/train2017/{i:06d}.png" for i in range(3)]
    assert not any("val" in n for n in sel["members"]) and sel["val_images"] == 2
    assert sel["docs"] == ["coco_ins_clinical/README.txt"] and sel["junk"] == 2
    lst = {"url": "u", "size": 10, "names": names, "sizes": {n: 7 for n in names}}
    data = M.member_list(lst)
    assert data["n_members"] == 4 and data["member_bytes"] == 28 and data["sha256_of_names"] == M.names_sha256(sel["members"])
    assert data["counts"]["skipped:val_images"] == 2 and data["train_annotation"].endswith("instances_train2017.json")
    with pytest.raises(ValueError, match="paper's"):
        M.select_v4(_names(n_train=2))                                  # counts other than the paper's stop the list
    monkeypatch.setattr(M, "EXPECTED_V4", {"train_images": 3, "val_images": 2})
    assert M.select_v4(_names(prefix=""))["prefix"] == ""             # members at the archive root


@pytest.mark.parametrize("names,match", [
    (_names(extra=["coco_ins_clinical/test2017/x.png"]), "outside the layout"),
    (_names(extra=["coco_ins_clinical/masks/x.png"]), "outside the layout"),
    (_names() + ["other/train2017/y.png"], "different folders"),
    ([n for n in _names() if "instances_val" not in n], "exactly one training and one validation"),
    (_names(extra=["coco_ins_clinical/annotations/train_old.json"]), "exactly one training and one validation"),
])
def test_layout_refusals(names, match):
    with pytest.raises(ValueError, match=match):
        M.layout(names)


def test_earlier_version_member_is_its_training_annotation_only():
    assert M.select_earlier(_names(n_train=5, n_val=4)) == "coco_ins_clinical/annotations/instances_train2017.json"


V1_NAMES = [n.replace("/train2017/", "/images/train2017/").replace("/val2017/", "/images/val2017/") for n in _names()]
LOCK_NAME = "coco_ins_clinical/annotations/.~lock.instances_val2017.json#"


def test_earlier_version_layouts_accepted_by_the_ruling_of_2026_12_22():
    """v1 has images/ before train2017/ and val2017/, v3 a stray lock file; both are accepted for an earlier version only."""
    want = "coco_ins_clinical/annotations/instances_train2017.json"
    assert M.select_earlier(V1_NAMES) == M.select_earlier(_names(extra=[LOCK_NAME])) == want
    lay = M.layout(V1_NAMES, earlier=True)
    assert (lay["prefix"], len(lay["train_images"]), lay["val_images"]) == ("coco_ins_clinical/", 3, 2)
    assert M.layout(_names(extra=[LOCK_NAME]), earlier=True)["junk"] == 3
    for names, match in ((V1_NAMES, "different folders"), (_names(extra=[LOCK_NAME]), "outside the layout")):
        with pytest.raises(ValueError, match=match):                   # the v4 rule is unchanged
            M.layout(names)


@pytest.mark.parametrize("names,match", [
    ([n.replace("/images/", "/pictures/") for n in V1_NAMES], "different folders"),            # another folder name
    ([n.replace("/images/", "/images/images/") for n in V1_NAMES], "different folders"),       # images/ once only
    (V1_NAMES + ["coco_ins_clinical/train2017/x.png"], "different folders"),                 # with and without images/
    (V1_NAMES + ["coco_ins_clinical/images/test2017/x.png"], "outside the layout"),
    (_names(extra=["coco_ins_clinical/annotations/.~lock.instances_val2017.json"]), "exactly one|outside the layout"),
    (_names(extra=["coco_ins_clinical/annotations/~lock.a.json#"]), "outside the layout"),
    (_names(extra=["coco_ins_clinical/notes.txt"]), "outside the layout"),
    ([n for n in V1_NAMES if "instances_val" not in n], "exactly one training and one validation"),
])
def test_earlier_version_layouts_that_still_stop(names, match):
    with pytest.raises(ValueError, match=match):
        M.select_earlier(names)


def _zip(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        for n, b in members.items():
            z.writestr(n, b)
    return buf.getvalue()


def test_fetch_earlier_requests_no_image_and_no_validation_byte(tmp_path, monkeypatch):
    from data_engine import fetchers
    ann = json.dumps({"images": [{"id": 1, "file_name": "000001.png"}], "annotations": [], "categories": []}).encode()
    members = {"coco_ins_clinical/annotations/instances_train2017.json": ann,
               "coco_ins_clinical/annotations/instances_val2017.json": b"V" * 3000,
               "coco_ins_clinical/train2017/000001.png": b"T" * 4000,
               "coco_ins_clinical/val2017/000002.png": b"W" * 5000}
    blob = _zip(members)
    ranges = []

    def fetch(start, end):
        ranges.append((start, end))
        return blob[start:end + 1]
    monkeypatch.setattr(M, "registered_ref", lambda v, entries=None: {"ref": "https://ndownloader.figshare.com/files/47823952",
                                                                     "bytes": len(blob), "md5": "x", "filename": "v1.zip"})
    import data_engine.registry.ledger as L
    monkeypatch.setattr(L, "assert_download_allowed", lambda *a, **k: None)
    monkeypatch.setattr(fetchers, "figshare_file_source", lambda *a, **k: pytest.fail("the fake fetch is used"))
    line = M.fetch_earlier("v1", group_dir=tmp_path, fetch=fetch, size=len(blob))
    dest = tmp_path / "_earlier_versions" / "v1"
    assert (dest / "coco_ins_clinical/annotations/instances_train2017.json").read_bytes() == ann
    assert line["member"].endswith("instances_train2017.json") and line["route"] == "range_members"
    assert sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file() and not p.name.startswith(".")) \
        == ["coco_ins_clinical/annotations/instances_train2017.json"]
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        spans = fetchers.member_spans(z.infolist(), z.start_dir)
    for n in members:
        if "instances_train" in n:
            continue
        lo, hi = spans[n]
        assert not any(a <= hi and b >= lo for a, b in ranges), n     # no byte of an image or a validation member
    assert json.loads((tmp_path / "download_log.jsonl").read_text().splitlines()[-1])["event"] == "earlier_version_annotation"
    with pytest.raises(SystemExit):
        M.fetch_earlier("v4", group_dir=tmp_path, fetch=fetch, size=len(blob))   # --earlier is for v1 / v3 only


def test_na10_compare(tmp_path):
    im = lambda size=(48, 32), classes=("glottis",): {"size": list(size), "classes": sorted(classes)}
    cur = {"a.png": im(), "b.png": im(), "c.png": im(), "d.png": im(), "e.png": im()}
    res = M.compare(cur, {"v1": {"a.png": im(), "b.png": im(), "e.png": im((64, 48)), "x.png": im()},
                          "v3": {"a.png": im(), "c.png": im(), "e.png": im(), "b.png": im()}})
    assert res["ids"] == ["c.png", "d.png", "e.png"] and res["review"] is False   # e.png: same name, other frame size in v1
    assert res["counts"] == {"current_training_ids": 5, "v1_training_ids": 4, "not_training_in_v1": 2,
                             "same_name_other_size_in_v1": 1, "kept_same_classes_v1": 2, "kept_other_classes_v1": 0,
                             "v3_training_ids": 4, "not_training_in_v3": 1, "same_name_other_size_in_v3": 0,
                             "kept_same_classes_v3": 4, "kept_other_classes_v3": 0, "excluded": 3}
    renumbered = {n: im(classes=("nose",)) for n in cur}                   # same names, other content: names unreliable
    assert M.compare(cur, {"v1": renumbered})["review"] is True
    coco = lambda names: json.dumps({"images": [{"id": i, "file_name": f"train2017/{n}", "width": 48, "height": 32}
                                                for i, n in enumerate(names)],
                                     "annotations": [{"id": i, "image_id": i, "category_id": 8} for i in range(len(names))],
                                     "categories": [{"id": 8, "name": "Glottis"}]})
    (tmp_path / "coco_ins_clinical/annotations").mkdir(parents=True)
    (tmp_path / "coco_ins_clinical/annotations/instances_train2017.json").write_text(coco(["a.png", "b.png"]))
    for v, names in (("v1", ["a.png"]), ("v3", ["a.png", "b.png"])):
        d = tmp_path / "_earlier_versions" / v / "coco_ins_clinical/annotations"
        d.mkdir(parents=True)
        (d / "instances_train2017.json").write_text(coco(names))
        (tmp_path / "_earlier_versions" / v / ".fetch_state.json").write_text("{}")
    members = tmp_path / "m.json"
    members.write_text(json.dumps({"train_annotation": "coco_ins_clinical/annotations/instances_train2017.json"}))
    out = M.compare_files(tmp_path, members)
    assert out["ids"] == ["b.png"] and out["counts"]["excluded"] == 1 and out["review"] is False
    assert M.training_index(tmp_path / "coco_ins_clinical/annotations/instances_train2017.json")["a.png"] == \
        {"size": [48, 32], "classes": ["glottis"]}
    from package.model_card import EVAL_OVERLAP
    assert EVAL_OVERLAP.search(out["what"])                            # the card's evaluation-overlap wording applies


def test_na10_compare_with_a_version_judged_to_have_no_split(tmp_path):
    """--compare --no-split v1: only after --earlier v1 stopped on its layout (stop record present); v1 then adds no
    exclusion and the output names it; without the stop record the comparison refuses."""
    coco = json.dumps({"images": [{"id": i, "file_name": n, "width": 48, "height": 32} for i, n in enumerate(["a.png", "b.png"])],
                       "annotations": [], "categories": []})
    (tmp_path / "coco_ins_clinical/annotations").mkdir(parents=True)
    (tmp_path / "coco_ins_clinical/annotations/instances_train2017.json").write_text(coco)
    d = tmp_path / "_earlier_versions" / "v3" / "coco_ins_clinical/annotations"
    d.mkdir(parents=True)
    (d / "instances_train2017.json").write_text(coco.replace('"b.png"', '"z.png"'))
    members = tmp_path / "m.json"
    members.write_text(json.dumps({"train_annotation": "coco_ins_clinical/annotations/instances_train2017.json"}))
    with pytest.raises(SystemExit, match="layout stop record"):
        M.compare_files(tmp_path, members, no_split=("v1",))
    (tmp_path / "_earlier_versions" / "v1_central_directory.json").write_text("{}")
    out = M.compare_files(tmp_path, members, no_split=("v1",))
    assert out["ids"] == ["b.png"] and out["no_split_versions"] == {"v1": "_earlier_versions/v1_central_directory.json"}
    assert set(out["source"]) == {"v4", "v3"} and "v1_training_ids" not in out["counts"]
    with pytest.raises(SystemExit, match="found 0"):                   # without --no-split v1 is still required
        M.compare_files(tmp_path, members)
    with pytest.raises(SystemExit):
        M.main(["--list", "v4", "--no-split", "v1"])                   # --no-split only with --compare


# ---- the whole-archive fallback (a host that refuses HTTP range requests) and --docs ------------------------------
def _release_zip(n_train=3, n_val=2, val_ann=True, docs=()):
    """A synthetic clinical archive laid out like the paper's (coco_ins_clinical/{annotations,train2017,val2017})."""
    ann = json.dumps({"images": [{"id": i, "file_name": f"{i:06d}.png"} for i in range(n_train)], "annotations": [],
                      "categories": []}).encode()
    members = {"coco_ins_clinical/annotations/instances_train2017.json": ann}
    if val_ann:
        members["coco_ins_clinical/annotations/instances_val2017.json"] = b"V" * 300
    members.update({f"coco_ins_clinical/train2017/{i:06d}.png": b"T" * 400 for i in range(n_train)})
    members.update({f"coco_ins_clinical/val2017/{100 + i:06d}.png": b"W" * 500 for i in range(n_val)})
    members.update({n: b"a document" for n in docs})
    return _zip(members), members


def _md5(b: bytes) -> str:
    import hashlib
    return hashlib.md5(b).hexdigest()


def _whole_env(monkeypatch, blob, md5=None):
    """Mocks for the --whole route: the registered ref of the synthetic archive, the ledger gate, the budget check and
    fetch_http (which writes the synthetic archive), all recorded in call order; any range request fails the test."""
    from data_engine import download as D, fetchers
    import data_engine.registry.ledger as L
    calls = []
    monkeypatch.setattr(M, "registered_ref", lambda v, entries=None: {
        "ref": f"https://ndownloader.figshare.com/files/{v}", "bytes": len(blob), "md5": md5 or _md5(blob),
        "filename": M.FILENAMES[v]})
    monkeypatch.setattr(L, "assert_download_allowed", lambda eid, url, *a, **k: calls.append(("gate", eid)))
    monkeypatch.setattr(D, "check_budget", lambda gb, *a, **k: calls.append(("budget", gb)))

    def fetch_http(url, out):
        calls.append(("fetch_http", url))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(blob)
    monkeypatch.setattr(D, "fetch_http", fetch_http)
    monkeypatch.setattr(fetchers, "figshare_file_source", lambda *a, **k: pytest.fail("no range request on --whole"))
    monkeypatch.setattr(fetchers, "remote_zip_members", lambda *a, **k: pytest.fail("no range request on --whole"))
    return calls


def _files(root: Path) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())


def test_list_v4_whole_keeps_the_archive_for_the_generic_extractor(tmp_path, monkeypatch):
    blob, _ = _release_zip()
    calls = _whole_env(monkeypatch, blob)
    monkeypatch.setattr(M, "EXPECTED_V4", {"train_images": 3, "val_images": 2})
    out = tmp_path / "members.json"
    data = M.list_v4(whole=True, group_dir=tmp_path / "uaal", out_path=out)
    assert [c[0] for c in calls] == ["gate", "budget", "fetch_http"]        # the ledger gate before any request
    assert data["route"] == "whole_archive_kept_for_data_engine.download"
    assert data["members"] == ["coco_ins_clinical/annotations/instances_train2017.json"] + \
        [f"coco_ins_clinical/train2017/{i:06d}.png" for i in range(3)]
    assert json.loads(out.read_text())["members"] == data["members"]
    assert _files(tmp_path / "uaal") == ["_downloads/coco_ins_clinical.zip", "_first_reads/v4.json",
                                         "download_log.jsonl"]          # nothing extracted
    assert (tmp_path / "uaal/_downloads/coco_ins_clinical.zip").read_bytes() == blob
    line = json.loads((tmp_path / "uaal/download_log.jsonl").read_text().splitlines()[-1])
    assert line["route"] == data["route"] and line["archive_md5"] == _md5(blob) and line["n_members"] == 4


def test_first_read_is_saved_before_a_check_can_raise(tmp_path, monkeypatch):
    """One attempt (NA-10): counts other than the paper's stop --list v4, but what the central directory held is already on
    disk, without any validation image name, and a second read never overwrites the first."""
    blob, _ = _release_zip()
    _whole_env(monkeypatch, blob)
    monkeypatch.setattr(M, "EXPECTED_V4", {"train_images": 99, "val_images": 2})
    for k in (1, 2):
        with pytest.raises(ValueError, match="paper's"):
            M.list_v4(whole=True, group_dir=tmp_path, out_path=tmp_path / "members.json")
    assert not (tmp_path / "members.json").exists()
    first = json.loads((tmp_path / "_first_reads/v4.json").read_text())
    assert first["image_folders"] == {"coco_ins_clinical/train2017": 3, "coco_ins_clinical/val2017": 2}
    assert "000100.png" not in json.dumps(first) and (tmp_path / "_first_reads/v4.2.json").is_file()


def test_fetch_whole_deletes_an_archive_with_another_md5(tmp_path, monkeypatch):
    blob, _ = _release_zip()
    _whole_env(monkeypatch, blob, md5="0" * 32)
    with pytest.raises(SystemExit, match="differs from the registered"):
        M.fetch_whole("v4", tmp_path)
    assert _files(tmp_path) == []


def test_whole_route_refuses_before_the_stamp(tmp_path, monkeypatch):
    """The real ledger gate (pending row): no budget check, no request and nothing on disk (NA-11)."""
    from data_engine import download as D
    if load_ledger()[EID]["status"] == "approved":
        pytest.skip("stamped: the gate passes")
    monkeypatch.setattr(D, "fetch_http", lambda *a, **k: pytest.fail("no request before the stamp"))
    monkeypatch.setattr(D, "check_budget", lambda *a, **k: pytest.fail("the gate comes first"))
    for v in ("v4", "v1", "v3"):
        with pytest.raises(ComplianceError, match="human must approve"):
            M.fetch_whole(v, tmp_path)
    with pytest.raises(ComplianceError, match="human must approve"):
        M.fetch_docs(whole=True, group_dir=tmp_path)
    assert not any(tmp_path.iterdir())


def test_listing_local_reads_only_the_registered_size(tmp_path, monkeypatch):
    blob, members = _release_zip()
    _whole_env(monkeypatch, blob)
    p = tmp_path / "copy.zip"
    p.write_bytes(blob + b"\0")
    with pytest.raises(SystemExit, match="registered"):
        M.listing_local("v4", p)
    p.write_bytes(blob)
    lst = M.listing_local("v4", p)
    assert lst["fetch"] is None and lst["size"] == len(blob) and sorted(lst["names"]) == sorted(members)


def test_fetch_earlier_whole_extracts_one_member_and_deletes_the_archive(tmp_path, monkeypatch):
    blob, members = _release_zip(n_train=5, n_val=4)
    calls = _whole_env(monkeypatch, blob)
    line = M.fetch_earlier("v1", whole=True, group_dir=tmp_path)
    ann = "coco_ins_clinical/annotations/instances_train2017.json"
    assert _files(tmp_path) == [f"_earlier_versions/v1/{ann}", "_first_reads/v1.json", "download_log.jsonl"]   # no image, no validation file
    assert (tmp_path / "_earlier_versions/v1" / ann).read_bytes() == members[ann]
    assert line["route"] == "whole" and line["archive_deleted"] is True and line["archive_md5"] == _md5(blob)
    assert [c[0] for c in calls] == ["gate", "budget", "fetch_http"]


@pytest.mark.parametrize("whole", [False, True])
def test_fetch_earlier_without_a_partition_stops_for_a_person(tmp_path, monkeypatch, whole):
    """An earlier version without the train / validation layout: nothing more is requested or extracted, a names
    summary (folders and counts, no validation image name) is left for the review, and a whole archive is deleted."""
    blob, _ = _release_zip(val_ann=False)
    if whole:
        _whole_env(monkeypatch, blob)
        fetch = size = None
    else:
        from data_engine import fetchers
        import data_engine.registry.ledger as L
        monkeypatch.setattr(M, "registered_ref", lambda v, entries=None: {"ref": "https://ndownloader.figshare.com/files/3",
                                                                         "bytes": len(blob), "md5": "x", "filename": "v3.zip"})
        monkeypatch.setattr(L, "assert_download_allowed", lambda *a, **k: None)
        monkeypatch.setattr(fetchers, "remote_zip_members", lambda *a, **k: pytest.fail("no member is requested"))
        fetch, size = (lambda s, e: blob[s:e + 1]), len(blob)
    with pytest.raises(SystemExit, match="exactly one training and one validation.*person reviews"):
        M.fetch_earlier("v3", whole=whole, group_dir=tmp_path, fetch=fetch, size=size)
    assert _files(tmp_path) == ["_earlier_versions/v3_central_directory.json", "_first_reads/v3.json", "download_log.jsonl"]
    review = json.loads((tmp_path / "_earlier_versions/v3_central_directory.json").read_text())
    assert review["image_folders"] == {"coco_ins_clinical/train2017": 3, "coco_ins_clinical/val2017": 2}
    assert review["other_members"] == ["coco_ins_clinical/annotations/instances_train2017.json"]
    assert "000100.png" not in json.dumps(review)                      # no validation image name is written
    line = json.loads((tmp_path / "download_log.jsonl").read_text().splitlines()[-1])
    assert line["event"] == "earlier_version_layout_stop" and line["archive_deleted"] is whole


def test_docs_fetches_only_the_documents_outside_the_validation_folder(tmp_path, monkeypatch):
    from data_engine import fetchers
    import data_engine.registry.ledger as L
    docs = ["coco_ins_clinical/README.txt", "coco_ins_clinical/val2017/readme.md"]
    blob, members = _release_zip(docs=docs)
    ranges = []

    def fetch(start, end):
        ranges.append((start, end))
        return blob[start:end + 1]
    monkeypatch.setattr(M, "registered_ref", lambda v, entries=None: {"ref": "https://ndownloader.figshare.com/files/4",
                                                                     "bytes": len(blob), "md5": "x", "filename": "v4.zip"})
    monkeypatch.setattr(L, "assert_download_allowed", lambda *a, **k: None)
    monkeypatch.setattr(fetchers, "figshare_file_source", lambda *a, **k: pytest.fail("the fake fetch is used"))
    line = M.fetch_docs(group_dir=tmp_path, fetch=fetch, size=len(blob))
    assert line["documents"] == ["coco_ins_clinical/README.txt"] and line["route"] == "range_members"
    assert [f for f in _files(tmp_path) if not f.endswith(".fetch_state.json")] == \
        ["_docs/v4/coco_ins_clinical/README.txt", "download_log.jsonl"]
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        spans = fetchers.member_spans(z.infolist(), z.start_dir)
    for n in members:
        if n != "coco_ins_clinical/README.txt":
            lo, hi = spans[n]
            assert not any(a <= hi and b >= lo for a, b in ranges), n  # no byte of any other member
    blob2, _ = _release_zip()                                           # no documents: nothing beyond the listing
    monkeypatch.setattr(M, "registered_ref", lambda v, entries=None: {"ref": "https://ndownloader.figshare.com/files/4",
                                                                     "bytes": len(blob2), "md5": "x", "filename": "v4.zip"})
    monkeypatch.setattr(fetchers, "remote_zip_members", lambda *a, **k: pytest.fail("no document, no member request"))
    assert M.fetch_docs(group_dir=tmp_path / "b", fetch=lambda s, e: blob2[s:e + 1], size=len(blob2))["documents"] == []


def test_docs_whole_reads_the_local_copy_only(tmp_path, monkeypatch):
    blob, members = _release_zip(docs=["coco_ins_clinical/LICENSE"])
    _whole_env(monkeypatch, blob)
    with pytest.raises(SystemExit, match="is missing"):
        M.fetch_docs(whole=True, group_dir=tmp_path)
    (tmp_path / "_downloads").mkdir()
    (tmp_path / "_downloads/coco_ins_clinical.zip").write_bytes(blob)
    line = M.fetch_docs(whole=True, group_dir=tmp_path)
    assert line["route"] == "whole_local_copy" and line["documents"] == ["coco_ins_clinical/LICENSE"]
    assert (tmp_path / "_docs/v4/coco_ins_clinical/LICENSE").read_bytes() == b"a document"
    assert (tmp_path / "_downloads/coco_ins_clinical.zip").exists()  # still there for data_engine.download


def test_annotation_folder_spelling_of_the_paper_text():
    """The paper's text names the folder 'annotation', its Table 2 'annotations': both pass the layout rule."""
    names = [n.replace("/annotations/", "/annotation/") for n in _names()]
    assert M.layout(names)["train_annotation"] == "coco_ins_clinical/annotation/instances_train2017.json"


def test_generic_whole_route_extracts_only_the_listed_members(tmp_path, monkeypatch):
    """The ranges-refused fallback end to end: uaal_members --list v4 --whole leaves the archive in _downloads and writes
    the include list; data_engine.download (fetch_config uaal.extract with range_members false, the handed-over
    excludes) checks the md5, extracts only the listed members and deletes the archive. The approved row is simulated
    in memory for a synthetic stand-in of the v4 archive; no request is made."""
    from data_engine import download as D, fetchers
    blob, members = _release_zip()
    entries = load_entries()
    e = copy.deepcopy(entries[EID])
    e["source"]["download"][0].update(bytes=len(blob), md5=_md5(blob))
    entries = {**entries, EID: e}
    ledger = {EID: {**row_for(e), "status": "approved", "approved_by": "test", "approved_date": "2026-12-21"}}
    _whole_env(monkeypatch, blob)
    monkeypatch.setattr(M, "EXPECTED_V4", {"train_images": 3, "val_images": 2})
    include = tmp_path / "uaal_members.json"
    M.list_v4(whole=True, group_dir=tmp_path / "uaal", out_path=include)
    exclude = ["*val2017*", "*/val/*", "*instances_val*", "*coco_ins_phantom*", "*annotation visualization*", "*vis_sample*",
               "__MACOSX", "*/.DS_Store", ".DS_Store", "*/._*"]
    block = {"uaal": {"extract": {"include_from": str(include), "range_members": False, "exclude": exclude}}}
    orig = fetchers.load_config
    monkeypatch.setattr(fetchers, "load_config", lambda *a, **k: {**orig(*a, **k), **block})
    monkeypatch.setattr(D, "fetch_http", lambda *a, **k: pytest.fail("the archive is already there"))
    log = D.download_dataset(EID, raw_root=tmp_path, ledger=ledger, entries=entries)
    want = ["coco_ins_clinical/annotations/instances_train2017.json"] + \
        [f"coco_ins_clinical/train2017/{i:06d}.png" for i in range(3)]
    got = [f for f in _files(tmp_path / "uaal") if f.startswith("coco_ins_clinical/")]
    assert got == want and all((tmp_path / "uaal" / f).read_bytes() == members[f] for f in want)
    assert not (tmp_path / "uaal/_downloads/coco_ins_clinical.zip").exists()           # deleted after extraction
    rec = log["files"][0]
    assert rec["extracted"] and rec["archive_deleted"] and rec["members"] == len(members) and rec["written"] == 4
    assert len(log["skipped"]) == 2 and not log["flags"] and not log["deferred"]


# ---- the adapter on a synthetic release ----------------------------------------------------------------------------
def _png(path: Path, w=48, h=32):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.zeros((h, w, 3), np.uint8)).save(path)


def _release(raw: Path, cats=CATS, extra_ann=(), skip_files=()):
    """Three training frames of two videos (names '<video>_<frame>.png'), one annotation file, no validation material."""
    images = [{"id": 1, "file_name": "vid01_0001.png", "width": 48, "height": 32},
              {"id": 2, "file_name": "vid01_0002.png", "width": 48, "height": 32},
              {"id": 3, "file_name": "vid02_0001.png", "width": 48, "height": 32}]
    poly = [[10, 10, 20, 10, 20, 20, 10, 20]]
    anns = [
        {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 10, 10], "segmentation": poly, "iscrowd": 0},
        {"id": 2, "image_id": 1, "category_id": 2, "bbox": [25, 10, 10, 10], "segmentation": poly, "iscrowd": 0},
        {"id": 3, "image_id": 1, "category_id": 3, "bbox": [21, 12, 3, 8], "segmentation": RLE, "iscrowd": 1},
        {"id": 4, "image_id": 1, "category_id": 8, "bbox": [5, 5, 40, 20], "segmentation": [], "iscrowd": 0},
        {"id": 5, "image_id": 2, "category_id": 6, "bbox": [0, 0, 60, 40], "segmentation": [], "iscrowd": 0},
        {"id": 6, "image_id": 2, "category_id": 4, "bbox": [5, 5, 8, 6], "segmentation": poly, "iscrowd": 0},
        {"id": 7, "image_id": 2, "category_id": 5, "bbox": [30, 5, 8, 6], "segmentation": poly, "iscrowd": 0},
        {"id": 8, "image_id": 3, "category_id": 7, "bbox": [10, 2, 20, 0.4], "segmentation": [], "iscrowd": 0},
        {"id": 9, "image_id": 3, "category_id": 7, "bbox": [10, 2, 20, 9], "segmentation": [[1, 1, 2, 1, 2, 2]], "iscrowd": 0},
        *extra_ann]
    root = raw / "coco_ins_clinical"
    (root / "annotations").mkdir(parents=True, exist_ok=True)
    (root / "annotations" / "instances_train2017.json").write_text(json.dumps(
        {"images": images, "annotations": anns, "categories": [{"id": i, "name": n} for i, n in cats]}))
    for im in images:
        if im["file_name"] not in skip_files:
            _png(root / "train2017" / im["file_name"])
    return len(images), len(anns)


def _entry(n_img, n_ann, **args):
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update(expected_images=n_img, expected_annotations=n_ann,
                             group={"by": "video_regex", "pattern": r"^(?P<g>vid\d+)_\d+\.png$"}, **args)
    return e


def _run(entry, raw, tmp_path):
    stats = Counter()
    recs = list(iter_dataset(entry, raw, tmp_path / "work", stats, source="raw"))
    return recs, stats


def test_adapter_records(tmp_path):
    raw = tmp_path / "raw"
    recs, stats = _run(_entry(*_release(raw)), raw, tmp_path)
    assert stats["invalid_records"] == 0 and len(recs) == 3
    by = {Path(r["relpath"]).name: r for r in recs}
    r1, r2, r3 = by["vid01_0001.png"], by["vid01_0002.png"], by["vid02_0001.png"]
    assert r1["box_labels"] == ["vocal fold", "vocal fold", "glottic aperture", "glottis"]      # E7: sides merged
    assert r1["labels"] == ["glottic aperture", "glottis", "vocal fold"]
    assert [s["label"] for s in r1["segments"]] == ["vocal fold", "vocal fold", "glottic aperture"]   # glottis: box only
    assert r1["segments"][2]["segmentation"] == RLE and stats["crowd_rle_kept:glottic aperture"] == 1
    assert r2["box_labels"] == ["nose", "nostril", "nostril"] and r2["boxes"][0] == [0.0, 0.0, 48.0, 32.0]   # clipped
    assert [s["label"] for s in r2["segments"]] == ["nostril", "nostril"]
    assert r3["box_labels"] == ["epiglottis"] and r3["segments"] is None                       # sub-pixel box dropped
    assert stats["drop:small_box"] == 1
    for r in recs:
        assert r["official_split"] == "train" and r["count"] is None and r["size"] == [48, 32]
        assert not any(s in lab for lab in r["box_labels"] for s in ("left", "right"))
        assert r["relpath"].startswith("coco_ins_clinical/train2017/")
    assert {r["group"] for r in recs} == {"vid01", "vid02"} and r1["split"] == r2["split"]      # one video, one side


def test_no_counting_rows(tmp_path):
    """E8 / READY (19): the entry has no counting task and its records carry no count, so no counting row is planned."""
    raw = tmp_path / "raw"
    entry = _entry(*_release(raw))
    recs, _ = _run(entry, raw, tmp_path)
    assert not any(eligible(r, "counting") for r in recs)
    import random
    plan = plan_dataset(entry, recs, MixConfig(), random.Random(0))
    assert plan and not any(kind == "counting" for _, kind, _ in plan)
    assert {kind for _, kind, _ in plan} <= {"grounded_box", "grounded_mask", "detection", "metadata"}


def test_category_names_from_the_paper_only():
    a = ENTRY["adapter_args"]
    abbrev = [(1, "RVF"), (2, "LVF"), (3, "GA"), (4, "RN"), (5, "LN"), (6, "Nose"), (7, "Epiglottis"), (8, "Glottis")]
    got = uaal.category_classes([{"id": i, "name": n} for i, n in abbrev], a["categories"], a["paper_category_ids"])
    assert got == dict(CATS)
    snake = [(i, n.replace(" ", "_").title()) for i, n in CATS]
    assert uaal.category_classes([{"id": i, "name": n} for i, n in snake], a["categories"], a["paper_category_ids"]) == dict(CATS)
    with pytest.raises(AdapterError, match="not in adapter_args.categories"):        # the record's wording is not guessed
        uaal.category_classes([{"id": 3, "name": "glottic slit"}] + [{"id": i, "name": n} for i, n in CATS if i != 3],
                              a["categories"], a["paper_category_ids"])
    with pytest.raises(AdapterError, match="once"):
        uaal.category_classes([{"id": i, "name": n} for i, n in CATS[:7]], a["categories"], a["paper_category_ids"])
    swapped = [(1, "left vocal fold"), (2, "right vocal fold")] + CATS[2:]
    with pytest.raises(AdapterError, match="Data Records"):
        uaal.category_classes([{"id": i, "name": n} for i, n in swapped], a["categories"], a["paper_category_ids"])


@pytest.mark.parametrize("setup,match", [
    (lambda raw: (raw / "coco_ins_clinical" / "val2017").mkdir(parents=True), "never read|validation material"),
    (lambda raw: (raw / "coco_ins_clinical" / "annotations" / "instances_val2017.json").write_text("{}"),
     "never read|validation material"),
    (lambda raw: (raw / "_downloads").mkdir() or (raw / "_downloads" / "coco_ins_phantom.zip").write_bytes(b""), "never read"),
    (lambda raw: _png(raw / "coco_ins_clinical" / "train2017" / "stray.png"), "differs from the annotation"),
])
def test_adapter_refusals(tmp_path, setup, match):
    raw = tmp_path / "raw"
    entry = _entry(*_release(raw))
    setup(raw)
    with pytest.raises(AdapterError, match=match):
        _run(entry, raw, tmp_path)


def test_adapter_refuses_wrong_counts_names_crowd_and_unset_group(tmp_path):
    raw = tmp_path / "raw"
    n_img, n_ann = _release(raw)
    with pytest.raises(AdapterError, match="expected"):
        _run(_entry(n_img, n_ann + 1), raw, tmp_path)
    no_group = _entry(n_img, n_ann)
    no_group["adapter_args"]["group"] = None
    with pytest.raises(AdapterError, match="not set"):
        _run(no_group, raw, tmp_path)
    near = _entry(n_img, n_ann)
    near["adapter_args"]["group"] = {"by": "near_dup", "max_dist": 0.1}
    with pytest.raises(AdapterError, match="near_duplicate_cluster"):  # the disclosure must name the unit used
        _run(near, raw, tmp_path)
    raw2 = tmp_path / "raw2"
    crowd = {"id": 99, "image_id": 3, "category_id": 8, "bbox": [1, 1, 5, 5], "segmentation": RLE, "iscrowd": 1}
    with pytest.raises(AdapterError, match="iscrowd"):                 # a box class has no crowd meaning
        _run(_entry(*_release(raw2, extra_ann=[crowd])), raw2, tmp_path)
    raw3 = tmp_path / "raw3"
    odd = [(1, "right vocal fold"), (2, "left vocal fold"), (3, "glottic aperture"), (4, "right nostril"),
           (5, "left nostril"), (6, "nose"), (7, "epiglottis"), (8, "larynx")]
    with pytest.raises(AdapterError, match="not in adapter_args.categories"):
        _run(_entry(*_release(raw3, cats=odd)), raw3, tmp_path)
    raw4 = tmp_path / "raw4"
    with pytest.raises(AdapterError, match="differs from the annotation"):
        _run(_entry(*_release(raw4, skip_files={"vid02_0001.png"})), raw4, tmp_path)


def test_declared_but_unused_categories(tmp_path):
    """The release's file declares 'Trachea' and 'Channel' without annotations: allowed; one annotation of them stops."""
    cats = CATS + [(9, "Trachea"), (10, "Channel")]
    raw = tmp_path / "raw"
    recs, _ = _run(_entry(*_release(raw, cats=cats)), raw, tmp_path)
    assert len(recs) == 3
    raw2 = tmp_path / "raw2"
    used = {"id": 99, "image_id": 3, "category_id": 9, "bbox": [1, 1, 5, 5], "segmentation": [], "iscrowd": 0}
    with pytest.raises(AdapterError, match="outside the paper's 8"):
        _run(_entry(*_release(raw2, cats=cats, extra_ann=[used])), raw2, tmp_path)


def test_registry_grouping_and_member_review():
    a = ENTRY["adapter_args"]
    assert a["group"]["by"] == "video_regex" and a["holdout_frac"] == 0.08
    for name, g in (("n_AI013_0110.PNG", "n_AI013"), ("pt_AI019_0057.PNG", "pt_AI019")):
        assert uaal.group_of(name, a["group"]) == g
    with pytest.raises(AdapterError, match="no video id"):
        uaal.group_of("0001.png", a["group"])
    file_cats = ["Right vocal fold", "Left vocal fold", "Glottic aperture", "Glottis", "Epiglottis", "Right nostril",
                 "Left nostril", "Nose", "Trachea", "Channel"]          # the names in instances_train2017.json (v4), ids 1-10
    got = uaal.category_classes([{"id": i, "name": n} for i, n in enumerate(file_cats, 1)], a["categories"],
                                a["paper_category_ids"], a["unused_categories"])
    assert got == {i: n.lower() for i, n in enumerate(file_cats[:8], 1)}


def test_near_dup_grouping(tmp_path, monkeypatch):
    """The image-cluster fallback (no video id in the names): union-find over long-hash pairs, as rsna_bone_age."""
    from data_engine.adapters.custom import longhash_groups as LG
    raw = tmp_path / "raw"
    n_img, n_ann = _release(raw)
    entry = _entry(n_img, n_ann)
    entry["adapter_args"]["group"] = {"by": "near_dup", "max_dist": 0.12, "workers": 1}
    entry["split"]["group_key"] = "near_duplicate_cluster"
    bits = {"vid01_0001.png": np.zeros(1023, bool), "vid01_0002.png": np.zeros(1023, bool), "vid02_0001.png": np.ones(1023, bool)}
    monkeypatch.setattr(LG, "long_hashes", lambda paths, cache, workers=1: {r: bits[Path(r).name] for r in paths})
    recs, stats = _run(entry, raw, tmp_path)
    g = {Path(r["relpath"]).name: r["group"] for r in recs}
    assert g["vid01_0001.png"] == g["vid01_0002.png"] != g["vid02_0001.png"] and stats["near_dup_pairs"] == 1
    assert split_phrase(entry) == "official training split; holdout by near-duplicate image cluster; " + EXCLUSION
