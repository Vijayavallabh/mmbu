"""SARS-CoV-2 CT-scan dataset official test images as the reference set sars_cov2_ct_test (docs/compliance.md section 4,
user approval 2026-12-01), on a small synthetic release laid out as data_engine.download leaves it (the adapter tests'
layout, with decodable test images): the selection (exactly the authors' test list, never a training-list image; drift
raises), the copy from the checked release into the reference-only folder (no byte of another file is read; the lists
must be the registered ones, the extraction the logged Kaggle fetch with its archive sha256, the row approved), the
folder lying outside the adapter's paths, the 'images' kind of build_reference_hashes on that layout, the staging entry
point (explicit spec, TEST_SPLIT_SETS untouched), the npz checks, the overlap attribution (which must agree with
build_shards' Deduper), the size-twin positive control, build_shards' record path with this set only, and the registry
entry's training_hold until the set is installed. No real image is read: the release is synthetic."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import data_engine.decontam.build_reference_hashes as B
from data_engine.adapters.core import AdapterError
from data_engine.decontam import stage_sars_cov2_ct_test as S
from data_engine.decontam.hashing import DIHEDRAL
from data_engine.decontam.index import Deduper, RefIndex
from data_engine.fetch_lists import sars_cov2_ct_test_reference as F
from data_engine.guard import ComplianceError
from data_engine.registry.ledger import load_entries, load_ledger, terms_hash
from tests import test_sars_cov2_ct_adapter as A

KREF = "plameneduardo/sarscov2-ctscan-dataset/2"
KAGGLE = {"ref": KREF, "file": "plameneduardo__sarscov2-ctscan-dataset.zip", "bytes": 4321, "sha256": "ab" * 32,
          "members": 9, "archive_deleted": True, "time": "2026-12-01T00:00:00"}
TEST_KEYS = ["COVID/Covid (5).png", "non-COVID/Non-Covid (3).png"]
_REGISTRY: dict = {}


def _registry() -> tuple[dict, dict]:
    """Deep copies of the registry entries and the ledger as on disk, parsed once per test session."""
    if not _REGISTRY:
        _REGISTRY.update(entries=load_entries(), ledger=load_ledger())
    return copy.deepcopy(_REGISTRY["entries"]), copy.deepcopy(_REGISTRY["ledger"])


# ---- the synthetic release ------------------------------------------------------------------------------------------
def _release(tmp_path: Path) -> tuple[Path, dict, dict]:
    """raw/sars_cov2_ct as data_engine.download leaves it: the adapter tests' release (COVID 1..6, non-COVID 1, 3, 4;
    test list Covid (5) and Non-Covid (3), here decodable slices; Covid (6) a byte copy of Covid (5) on the training
    list), the two lists in _downloads/ with their .done markers, kaggle_fetch's marker with the archive sha256 and the
    download_log line of the run. Returns (group, entries, ledger): entries whose list refs are the synthetic lists and a
    ledger whose sars_cov2_ct row is approved for this test only (in memory; the real row is not touched)."""
    def decodable(raw):
        c, n = raw / A.ROOT / "COVID", raw / A.ROOT / "non-COVID"
        A._save(c / "Covid (5).png", A._slice(55))
        (c / "Covid (6).png").write_bytes((c / "Covid (5).png").read_bytes())
        A._save(n / "Non-Covid (3).png", A._slice(133))
    group = A.make_raw(tmp_path, before_lists=decodable).rename(tmp_path / "sars_cov2_ct")
    entry = A._entry()
    files = []
    for ref in entry["source"]["download"]:
        if ref["method"] != "http":
            continue
        path = group / "_downloads" / Path(ref["ref"]).name
        data = path.read_bytes()
        rec = {"ref": ref["ref"], "file": path.name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
               "time": "2026-12-01T00:00:00"}
        ref.update(bytes=rec["bytes"], sha256=rec["sha256"])
        path.with_name(path.name + ".done").write_text(json.dumps(rec))
        files.append(rec)
    (group / A.ROOT / A.m.KAGGLE_MARKER).write_text(json.dumps(KAGGLE))
    files.append({**KAGGLE, "method": "kaggle", "items": 1})
    (group / "download_log.jsonl").write_text(json.dumps({"dataset_id": F.ENTRY, "group": group.name, "files": files,
                                                          "human_actions": [], "skipped": [], "flags": [],
                                                          "deferred": []}) + "\n")
    entries, ledger = _registry()
    entries[F.ENTRY] = entry
    ledger[F.ENTRY] = {**ledger[F.ENTRY], "status": "approved", "approved_by": "synthetic-test",
                       "approved_date": "2000-01-01", "terms_hash": terms_hash(entry)}
    return group, entries, ledger


def _files(root: Path) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())


@pytest.fixture
def opened(monkeypatch):
    """Every file the receiver opens through its module's open(): [(path, mode)]."""
    calls, real = [], open

    def tracked(path, mode="r", *a, **k):
        calls.append((Path(path), mode))
        return real(path, mode, *a, **k)
    monkeypatch.setattr(F, "open", tracked, raising=False)
    return calls


# ---- selection -------------------------------------------------------------------------------------------------------
def test_listing_selects_the_test_list_only(tmp_path):
    group, entries, ledger = _release(tmp_path)
    lst = F.listing(group, ledger, entries)
    assert lst["images"] == TEST_KEYS and lst["counts"] == {"COVID": 1, "non-COVID": 1} and lst["release_files"] == 9
    fetch = group / A.ROOT
    assert lst["sizes"] == {k: (fetch / k).stat().st_size for k in TEST_KEYS}
    assert lst["selected_bytes"] == sum(lst["sizes"].values()) and lst["src_root"] == str(fetch)
    assert lst["raw"]["kaggle"] == {k: KAGGLE[k] for k in ("ref", "file", "bytes", "sha256", "members")}
    for split, name in (("test", "imdsTest_SARS.mat"), ("train", "imdsTrain_SARS.mat")):
        data = (group / "_downloads" / name).read_bytes()
        assert lst["raw"]["lists"][split] == {"file": f"_downloads/{name}", "bytes": len(data),
                                              "sha256": hashlib.sha256(data).hexdigest()}


def test_test_images_refuse_drift():
    table = {"COVID/Covid (5).png": ("test", 10), "non-COVID/Non-Covid (3).png": ("test", 11),
             "COVID/Covid (1).png": ("train", 12)}
    on_disk = set(table)
    assert F.test_images(table, on_disk, {"COVID": 1, "non-COVID": 1}) == TEST_KEYS
    with pytest.raises(ValueError, match="not on disk"):
        F.test_images(table, on_disk - {"COVID/Covid (5).png"}, {"COVID": 1, "non-COVID": 1})
    with pytest.raises(ValueError, match="per class folder"):
        F.test_images(table, on_disk, {"COVID": 2, "non-COVID": 1})
    odd = {**table, "COVID/Covid (07).png": ("test", 13)}
    with pytest.raises(ValueError, match="naming"):
        F.test_images(odd, set(odd), {"COVID": 2, "non-COVID": 1})


@pytest.mark.parametrize("damage,error,reason", [
    ("size", SystemExit, "the authors' test list says"),          # a test image changed after the split
    ("extra_file", AdapterError, "unexpected entry"),              # a file outside the release's naming
    ("stray_root", AdapterError, "differ from"),                   # e.g. an archive left in the extraction root
    ("missing_test", AdapterError, "numbering differs"),           # a test-list file gone from the release
    ("counts", AdapterError, "split list counts"),                 # the lists disagree with expected_list_counts
])
def test_listing_refuses_release_drift(tmp_path, damage, error, reason):
    group, entries, ledger = _release(tmp_path)
    c, n = group / A.ROOT / "COVID", group / A.ROOT / "non-COVID"
    if damage == "size":
        with open(n / "Non-Covid (3).png", "ab") as f:
            f.write(b"\0")
    elif damage == "extra_file":
        (c / "Thumbs.db").write_bytes(b"x")
    elif damage == "stray_root":
        (group / A.ROOT / "plameneduardo__sarscov2-ctscan-dataset.zip").write_bytes(b"PK")
    elif damage == "missing_test":
        (c / "Covid (5).png").unlink()
    else:
        entries[F.ENTRY]["adapter_args"]["expected_list_counts"]["test"]["COVID"] = 2
        ledger[F.ENTRY]["terms_hash"] = terms_hash(entries[F.ENTRY])
    with pytest.raises(error, match=reason):
        F.listing(group, ledger, entries)


# ---- the copy --------------------------------------------------------------------------------------------------------
def test_receive_copies_only_the_test_images(tmp_path, opened):
    group, entries, ledger = _release(tmp_path)
    ref = group / "_reference_only" / F.SET_NAME
    before = [f for f in _files(group) if f != "download_log.jsonl"]
    line = F.receive(ref, group, ledger, entries, check_disk=False)
    fetch = group / A.ROOT
    assert F.images_on_disk(ref) == TEST_KEYS and _files(ref) == TEST_KEYS              # nothing else written there
    assert all((ref / k).read_bytes() == (fetch / k).read_bytes() for k in TEST_KEYS)
    assert [f for f in _files(group) if not f.startswith("_reference_only/") and f != "download_log.jsonl"] == before
    read = sorted(p.relative_to(fetch).as_posix() for p, mode in opened if "r" in mode and p.suffix == ".png")
    assert read == TEST_KEYS                                      # no training-list image is opened, only the test list
    assert {p.name for p, mode in opened if "r" in mode and p.suffix != ".png"} == {"imdsTest_SARS.mat",
                                                                                     "imdsTrain_SARS.mat"}
    assert line["method"] == "reference_only" and line["event"] == "reference_only_copy" and line["approval"] == F.APPROVAL
    assert "user approval 2026-12-01" in line["purpose"] and line["names_count"] == line["images_on_disk"] == 2
    assert line["counts"] == {"COVID": 1, "non-COVID": 1} and line["release_files"] == 9
    assert {f["file"]: f["sha256"] for f in line["files"]} == {k: hashlib.sha256((fetch / k).read_bytes()).hexdigest()
                                                               for k in TEST_KEYS}
    assert line["bytes"] == sum((fetch / k).stat().st_size for k in TEST_KEYS)
    assert line["names_sha256"] == hashlib.sha256("\n".join(TEST_KEYS).encode()).hexdigest()
    assert line["raw"]["kaggle"]["sha256"] == KAGGLE["sha256"]
    logged = [json.loads(x) for x in (group / "download_log.jsonl").read_text().splitlines()]
    assert logged[-1] == line and F.received_line(group) == line and F.received_names(group) == TEST_KEYS
    again = F.receive(ref, group, ledger, entries, check_disk=False)           # rerun: same files, one more line
    assert again["names_count"] == 2 and len((group / "download_log.jsonl").read_text().splitlines()) == 3


def test_copy_image_refuses_every_other_file(tmp_path, opened):
    group, entries, ledger = _release(tmp_path)
    fetch, ref = group / A.ROOT, tmp_path / "ref"
    allowed = {k: (fetch / k).stat().st_size for k in TEST_KEYS}
    others = [k for k in _files(fetch) if k not in TEST_KEYS] + ["COVID/Covid (99).png", "../download_log.jsonl"]
    assert len(others) == 7 + 1 + 2                                # 7 training-list images, the marker, 2 strangers
    for key in others:
        with pytest.raises(ComplianceError, match="refused"):
            F.copy_image(fetch, key, ref, allowed)
    assert not opened and not ref.exists()                         # refused before any byte is read
    with pytest.raises(ValueError, match="the test list says"):    # the bytes read must be the list's size
        F.copy_image(fetch, TEST_KEYS[0], ref, {**allowed, TEST_KEYS[0]: allowed[TEST_KEYS[0]] + 1})
    assert not F.images_on_disk(ref) and not list(ref.rglob("*.part"))


def test_receive_refuses_other_lists_another_extraction_or_an_unapproved_row(tmp_path):
    group, entries, ledger = _release(tmp_path)
    ref = group / "_reference_only" / F.SET_NAME
    with pytest.raises(ComplianceError, match="a human must approve"):   # the real row: pending until a person stamps it
        F.receive(ref, group, {**ledger, F.ENTRY: {**ledger[F.ENTRY], "status": "pending"}}, entries, check_disk=False)
    with pytest.raises(ComplianceError, match="changed"):          # terms hash of the real entry, edited refs
        F.receive(ref, group, ledger, _registry()[0], check_disk=False)
    lst = group / "_downloads" / "imdsTest_SARS.mat"
    data = lst.read_bytes()
    lst.write_bytes(data + b"\0")                                   # not the registered list
    with pytest.raises(SystemExit, match="registered ref"):
        F.receive(ref, group, ledger, entries, check_disk=False)
    lst.write_bytes(data)
    done = lst.with_name(lst.name + ".done")
    marker = done.read_text()
    done.write_text(json.dumps({**json.loads(marker), "sha256": "0" * 64}))
    with pytest.raises(SystemExit, match=r"\.done marker"):
        F.receive(ref, group, ledger, entries, check_disk=False)
    done.write_text(marker)
    log = (group / "download_log.jsonl").read_text()
    line = json.loads(log)
    (group / "download_log.jsonl").write_text(json.dumps({**line, "files": [f for f in line["files"]
                                                                            if f.get("file") != lst.name]}) + "\n")
    with pytest.raises(SystemExit, match="logs these bytes"):
        F.receive(ref, group, ledger, entries, check_disk=False)
    (group / "download_log.jsonl").write_text(json.dumps({**line, "files": [f for f in line["files"]
                                                                            if f.get("method") != "kaggle"]}) + "\n")
    with pytest.raises(SystemExit, match="'kaggle' line"):
        F.receive(ref, group, ledger, entries, check_disk=False)
    (group / "download_log.jsonl").write_text(log)
    kmarker = group / A.ROOT / A.m.KAGGLE_MARKER
    kmarker.write_text(json.dumps({"ref": KREF, "method": "kaggle", "items": 1}))     # a fetch from before 2026-12-01
    with pytest.raises(SystemExit, match="no archive sha256"):
        F.receive(ref, group, ledger, entries, check_disk=False)
    kmarker.write_text(json.dumps(KAGGLE))
    (group / "RAW_RELEASED").write_text("{}")
    with pytest.raises(SystemExit, match="released"):
        F.receive(ref, group, ledger, entries, check_disk=False)
    (group / "RAW_RELEASED").unlink()
    assert not ref.exists()
    assert F.listing(group, ledger, entries)["images"] == TEST_KEYS


def test_registered_lists_are_the_split_datastores():
    entry = _registry()[0][F.ENTRY]
    reg = F.registered_lists(entry)
    assert {s: r["path"] for s, r in reg.items()} == entry["adapter_args"]["split_datastores"]
    assert reg["test"]["bytes"] == 6840 and reg["test"]["sha256"].startswith("f0c3b25c")
    assert reg["train"]["bytes"] == 15764 and reg["train"]["sha256"].startswith("b155af8a")
    assert F.kaggle_ref(entry) == KREF
    two = copy.deepcopy(entry)
    two["source"]["download"].append(dict(two["source"]["download"][-1]))
    with pytest.raises(SystemExit, match="2 http download refs"):
        F.registered_lists(two)
    bare = copy.deepcopy(entry)
    for ref in bare["source"]["download"]:
        ref.pop("sha256", None)
    with pytest.raises(SystemExit, match="no bytes / sha256"):
        F.registered_lists(bare)


def test_received_line_must_match_its_file_list(tmp_path):
    group = tmp_path / "sars_cov2_ct"
    with pytest.raises(SystemExit, match="receive the images first"):
        F.received_names(group)
    files = [{"file": k, "bytes": 1, "sha256": "0"} for k in TEST_KEYS]
    good = {"module": F.MODULE, "event": "reference_only_copy", "files": files, "names_count": 2,
            "names_sha256": F.names_sha256(TEST_KEYS)}
    group.mkdir()
    (group / "download_log.jsonl").write_text(json.dumps(good) + "\n")
    assert F.received_names(group) == TEST_KEYS
    (group / "download_log.jsonl").write_text(json.dumps({**good, "names_count": 3}) + "\n")
    with pytest.raises(SystemExit, match="disagrees"):
        F.received_names(group)


def test_confirm_deleted_refuses_left_files_and_logs(tmp_path):
    group = tmp_path / "sars_cov2_ct"
    ref = group / "_reference_only" / F.SET_NAME
    img = ref / TEST_KEYS[0]
    img.parent.mkdir(parents=True)
    img.write_bytes(b"x")
    with pytest.raises(SystemExit, match="left"):
        F.confirm_deleted(ref, group, entries=())
    img.unlink()
    line = F.confirm_deleted(ref, group, entries=())
    assert line["event"] == "reference_only_deleted" and line["files_left"] == 0 and line["dataset_id"] == F.ENTRY
    events = [json.loads(x)["event"] for x in (group / "download_log.jsonl").read_text().splitlines()]
    assert events == ["reference_only_files_left", "reference_only_deleted"]


# ---- the reference-only folder is outside every adapter path --------------------------------------------------------
def test_reference_only_folder_is_not_an_adapter_path():
    e = _registry()[0][F.ENTRY]
    assert e["source"]["download_group"] == F.GROUP_DIR.name and e["adapter"] == "custom"
    root = F.GROUP_DIR / e["adapter_args"]["root"]                 # the adapter lists only <root>/<class folder>/
    assert not F.REF_DIR.is_relative_to(root) and not root.is_relative_to(F.REF_DIR)
    assert F.REF_DIR.relative_to(F.GROUP_DIR).parts[0] == "_reference_only"
    assert S.SPEC == ("images", "sars_cov2_ct", str(F.REF_DIR), "*/*.png")


def test_adapter_ignores_the_reference_only_folder(tmp_path):
    """Test images received into the reference-only folder do not change the adapter's records (the folder sits beside,
    not below, the extraction root)."""
    raw = A.make_raw(tmp_path)
    before, _ = A._run(raw)
    for k in TEST_KEYS:
        (raw / "_reference_only" / F.SET_NAME / k).parent.mkdir(parents=True, exist_ok=True)
        (raw / "_reference_only" / F.SET_NAME / k).write_bytes((raw / A.ROOT / k).read_bytes())
    after, st = A._run(raw)
    assert sorted(after) == sorted(before) and st["records"] == 5 and st["skipped_split:test"] == 2


# ---- build_reference_hashes 'images' kind and the staging spec ----------------------------------------------------
def _received(tmp_path: Path) -> tuple[Path, Path, dict, dict]:
    group, entries, ledger = _release(tmp_path)
    ref = group / "_reference_only" / F.SET_NAME
    F.receive(ref, group, ledger, entries, check_disk=False)
    return group, ref, entries, ledger


def _staged(tmp_path: Path) -> tuple[Path, Path, Path, dict]:
    group, ref, entries, _ = _received(tmp_path)
    out = tmp_path / "out"
    B.build_test_split_spec(S.SET_NAME, ("images", F.ENTRY, str(ref), F.IMAGE_GLOB), out_dir=out, workers=1)
    return out / f"{S.SET_NAME}.npz", group, ref, entries


def test_images_kind_keys_images_by_their_path(tmp_path):
    group, ref, *_ = _received(tmp_path)
    (ref / "COVID" / "notes.txt").write_text("x")                  # not an image: never hashed
    before = dict(B.TEST_SPLIT_SETS)
    res = B.build_test_split_spec("toy_sars", ("images", F.ENTRY, str(ref), F.IMAGE_GLOB), scratch_root=tmp_path / "s",
                                  out_dir=tmp_path / "out", workers=2)
    assert B.TEST_SPLIT_SETS == before and "toy_sars" not in B.TEST_SPLIT_SETS        # staging never registers a set
    assert res["images"] == res["files"] == 2 and res["unreadable"] == 0
    idx = RefIndex.load([tmp_path / "out" / "toy_sars.npz"])
    assert set(idx.ref_id.tolist()) == {B._opaque("toy_sars", k) for k in TEST_KEYS}


def test_staged_set_checks_and_rehash(tmp_path):
    npz, group, ref, _ = _staged(tmp_path)
    got = S.check_npz(npz, TEST_KEYS)
    assert got["images"] == 2 and got["per_class"] == {"COVID": 1, "non-COVID": 1}
    assert got["variant_rows"]["raw"] == 2 and all(got["variant_rows"][f"raw@{op}"] == 2 for op in DIHEDRAL)
    assert S.rehash_check(npz, ref, TEST_KEYS) == S.rehash_check(npz, ref, TEST_KEYS, workers=2) == \
        {"images_rehashed": 2, "rows_equal": True}
    z = dict(np.load(npz, allow_pickle=False))
    assert all(len(r) == 16 and "png" not in r and "Covid" not in r for r in z["ref_id"].tolist())   # opaque ids only
    drop = (z["variant"] == "raw@fliplr") & (z["ref_id"] == z["ref_id"][0])      # one missing dihedral row
    bad = tmp_path / "bad" / f"{S.SET_NAME}.npz"
    bad.parent.mkdir()
    np.savez_compressed(bad, **{k: v[~drop] for k, v in z.items()})
    with pytest.raises(ValueError, match="missing"):
        S.check_npz(bad, TEST_KEYS)
    with pytest.raises(ValueError, match="missing"):               # 3 ids expected, 2 present
        S.check_npz(npz, TEST_KEYS + ["COVID/Covid (7).png"])
    (ref / TEST_KEYS[0]).unlink()
    with pytest.raises(ValueError, match="on disk"):
        S.rehash_check(npz, ref, TEST_KEYS)


def test_expected_names_come_from_the_logged_copy(tmp_path, monkeypatch):
    """Without explicit names, the stager expects the files of the receiver's last logged copy (they stay known after
    the copies and the raw files are deleted)."""
    group, ref, *_ = _received(tmp_path)
    real = F.received_names
    monkeypatch.setattr(F, "received_names", lambda group_dir=group: real(group_dir))
    assert S.expected_ids() == {B._opaque(S.SET_NAME, k): k.split("/")[0] for k in TEST_KEYS}
    for k in TEST_KEYS:
        (ref / k).unlink()
    assert sorted(S.expected_ids().values()) == ["COVID", "non-COVID"]


def test_build_refuses_the_live_reference_dir():
    with pytest.raises(SystemExit, match="staging only"):
        S.build(B.OUT_DIR)


def test_entry_code_is_the_staged_spec():
    assert eval("{" + S.ENTRY_CODE + "}") == {S.SET_NAME: S.SPEC}                   # noqa: S307 (our own literal)
    assert S.STAGING != B.OUT_DIR and S.SET_NAME not in B.REFERENCE_SETS
    assert B.TEST_SPLIT_SETS.get(S.SET_NAME, S.SPEC) == S.SPEC                      # once installed: the same spec
    assert S.SET_NAME not in B.SET_MATCH_RULES                                      # the standard '*' rule


# ---- overlap: build_shards' rule with attribution, the control, what build_shards keeps ------------------------------
def _candidates(tmp_path: Path) -> list[dict]:
    """A neighbouring-slice stand-in (the COVID test slice 6 grey levels brighter), a flipped copy of the non-COVID test
    slice, a copy of the COVID test slice filed as non-COVID (necessarily a false positive: the classes are different
    patients) and two unrelated slices; one record per image, labels as the adapter yields them."""
    cand = tmp_path / "cand"
    A._save(cand / "near.png", np.clip(A._slice(55).astype(int) + 6, 0, 255).astype(np.uint8))
    A._save(cand / "flip.png", np.ascontiguousarray(A._slice(133)[:, ::-1]))
    A._save(cand / "crossed.png", A._slice(55))
    A._save(cand / "other.png", A._slice(999))
    A._save(cand / "other2.png", A._slice(998))
    labels = {"near.png": "COVID", "flip.png": "non-COVID", "crossed.png": "non-COVID", "other.png": "COVID",
              "other2.png": "non-COVID"}
    return [{"dataset_id": F.ENTRY, "group": f, "image": str(cand / f), "split": "train", "official_split": "train",
             "labels": [lab]} for f, lab in labels.items()]


def test_score_agrees_with_deduper_and_attributes_the_class(tmp_path):
    npz, *_ = _staged(tmp_path)
    recs = _candidates(tmp_path)
    index = RefIndex.load([npz])
    got = S.score(index, recs, workers=1, names=TEST_KEYS)       # staging.score raises if it disagrees with Deduper.hits
    assert got["image_hits"] == got["groups_dropped"] == got["records_dropped"] == 3 and got["records_kept"] == 2
    assert got["hits_on_rotation_flip_rows_only"] == 1
    assert got["hits_by_reference_class"] == {"COVID": 2, "non-COVID": 1}
    assert got["test_images_with_a_copy_below_0.025"] == {"COVID": 1, "non-COVID": 1}
    crossed = S.score(index, [r for r in recs if r["labels"] == ["non-COVID"]], workers=1, names=TEST_KEYS)
    assert crossed["hits_by_reference_class"] == {"COVID": 1, "non-COVID": 1}     # the cross-class hit is visible
    assert {r["group"] for r in Deduper(index).filter(recs)} == {"other.png", "other2.png"}


def test_size_twin_control_holds_the_byte_copy_of_a_test_image(tmp_path):
    npz, group, ref, entries = _staged(tmp_path)
    recs = S.size_twin_records(entries[F.ENTRY], group)
    assert [r["group"] for r in recs] == ["COVID/Covid (6).png"] and recs[0]["labels"] == ["COVID"]
    assert recs[0]["image"] == str(group / A.ROOT / "COVID" / "Covid (6).png")
    got = S.score(RefIndex.load([npz]), recs, workers=1, names=TEST_KEYS)
    assert got["image_hits"] == 1 and got["hits_by_best_distance"] == {"<0.025": 1}
    assert got["test_images_with_a_copy_below_0.025"] == {"COVID": 1, "non-COVID": 0}
    (group / "RAW_RELEASED").write_text("{}")
    assert S.size_twin_records(entries[F.ENTRY], group) == []      # raw released: no control


def test_entry_records_read_the_adapter_when_no_cache(tmp_path, monkeypatch):
    group, entries, _ = _release(tmp_path)
    monkeypatch.setenv("MMBU_COMPACT_ROOT", str(tmp_path / "compact"))
    recs, how = S.entry_records(entries[F.ENTRY], group)
    assert how == "iter_dataset (adapter on raw)" and {r["split"] for r in recs} == {"train"}
    names = {Path(r["relpath"]).name for r in recs}
    assert names == {"Covid (1).png", "Covid (3).png", "Covid (4).png", "Non-Covid (1).png", "Non-Covid (4).png"}
    assert not names & {"Covid (5).png", "Non-Covid (3).png", "Covid (6).png"}   # test list and its size twin
    with pytest.raises(SystemExit, match="no current compact cache"):
        S.entry_records(entries[F.ENTRY], group, source="compact")


def test_training_left_uses_build_shards_path_and_this_set_only(tmp_path):
    npz, *_ = _staged(tmp_path)
    recs = _candidates(tmp_path)
    recs.append({**recs[3], "group": "near.png"})                  # a second slice in the near-duplicate group of near
    recs.append({**recs[4], "group": "val-only", "official_split": "val"})        # not an official training record
    entry = _registry()[0][F.ENTRY]
    entry.pop("training_hold", None)
    got = S.training_left(npz, workers=1, entry=entry, recs=recs)
    assert got["reference_sets"] == ["sars_cov2_ct_test"] and got["training_hold"] is None
    assert got["candidate_variants"] is False and "dedup" not in entry          # the standard check
    assert got["records"] == 7 and got["train_records"] == got["after_apply_exclusions"] == 6
    assert got["image_hits"] == 3 and got["groups_dropped"] == 3 and got["records_dropped"] == 4
    assert got["records_kept"] == got["groups_kept"] == 2                       # the whole group of a hit goes
    held = {**entry, "training_hold": {"since": "2026-12-01"}}
    assert S.training_left(npz, workers=1, entry=held, recs=recs)["training_hold"] == "2026-12-01"
    other = tmp_path / "mmbu_dev.npz"
    other.write_bytes(npz.read_bytes())
    with pytest.raises(SystemExit, match="sars_cov2_ct_test.npz only"):          # never another set's hashes
        S.training_left(other, workers=1, entry=entry, recs=recs)
    with pytest.raises(SystemExit, match="not installed yet"):
        S.training_left(tmp_path / "x" / "sars_cov2_ct_test.npz", workers=1, entry=entry, recs=recs)


def test_chest_ct_entries_are_the_other_chest_ct_training_entries():
    entries = _registry()[0]
    got = S.chest_ct_entries(entries)
    assert F.ENTRY not in got and "msd_task06_lung" in got
    for eid in got:
        m = entries[eid]["metadata"]
        assert m["modality"] == "ct" and m["body_part"] in ("lung", "chest")
        assert entries[eid].get("role", "train") == "train"


def test_summary_records_overlap_counts(tmp_path):
    (tmp_path / "sars_cov2_ct_test.json").write_text(json.dumps({"set": "sars_cov2_ct_test", "rows": 9}))
    one = {"records": 3, "image_hits": 1, "records_dropped": 2, "groups_dropped": 1, "records_kept": 1,
           "hits_by_reference_class": {"COVID": 1}, "nearest_distance": {"0.000-0.025": 1}}
    res = {"sars_cov2_ct": {"records": 3, "read": "iter_dataset (adapter on raw)", "train COVID": one},
           "chest_ct_cache": {"msd_task06_lung": {"records": 0, "read": "no cache"}},
           "size_twin_control": {"files": 1, "records": 1, "image_hits": 1, "groups_dropped": 1}}
    S.record(tmp_path, "overlap", {"counts": S.overlap_counts(res)})
    got = json.loads((tmp_path / "sars_cov2_ct_test.json").read_text())
    assert got["rows"] == 9 and set(got["overlap"]["counts"]) == {"sars_cov2_ct train COVID", "msd_task06_lung",
                                                                    "size_twin control"}
    assert got["overlap"]["counts"]["sars_cov2_ct train COVID"] == {
        "records": 3, "image_hits": 1, "groups_dropped": 1, "records_dropped": 2, "records_kept": 1,
        "hits_by_reference_class": {"COVID": 1}}


# ---- the registry entry -----------------------------------------------------------------------------------------------
def test_entry_trains_only_after_the_set_is_installed():
    """sars_cov2_ct enters training only after the dedup against sars_cov2_ct_test (docs/compliance.md section 4): until
    the set is registered, the entry carries a training_hold, which build_shards refuses."""
    from data_engine.build_shards import MixConfig, build_dataset
    e = _registry()[0][F.ENTRY]
    if S.SET_NAME in B.TEST_SPLIT_SETS:
        pytest.skip("sars_cov2_ct_test is installed: the hold is the coordinator's to lift")
    assert e.get("training_hold") and S.SET_NAME in e["training_hold"]["reason"]
    with pytest.raises(SystemExit, match="training_hold"):
        build_dataset(e, Path("/nonexistent"), Path("/nonexistent"), MixConfig())
    for module in ("sars_cov2_ct_test_reference", "stage_sars_cov2_ct_test"):     # the run order names both steps
        assert module in e["notes"]


def test_staged_or_installed_set_holds_hashes_only():
    """Once staged (or installed), sars_cov2_ct_test holds hashes, opaque ids and variant names of exactly the received
    test images (no file names, no pixels), with every reference variant."""
    for npz in (B.OUT_DIR / "sars_cov2_ct_test.npz", S.STAGING / "sars_cov2_ct_test.npz"):
        if npz.exists():
            break
    else:
        pytest.skip("sars_cov2_ct_test.npz not staged yet")
    got = S.check_npz(npz)
    assert got["images"] == 496 and got["per_class"] == {"COVID": 250, "non-COVID": 246}
    z = np.load(npz, allow_pickle=False)
    assert all(len(r) == 16 and "png" not in r and "Covid" not in r for r in z["ref_id"].tolist())
