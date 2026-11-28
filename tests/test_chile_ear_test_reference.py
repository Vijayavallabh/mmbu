"""Chile ear imagery database official testing images as the reference set chile_ear_test (docs/compliance.md section 4,
user approval 2026-11-28): the member selection (the 160 Datos/Testing frames, never a training member), the copy from
the checked local RAR into the reference-only folder (no other member's data is read out of the archive; the archive must
be the one data_engine.download --local checked), the folder lying outside the adapter root, the 'images' kind of
build_reference_hashes on that layout, the staging entry point (explicit spec, TEST_SPLIT_SETS untouched), the npz checks,
the overlap attribution (which must agree with build_shards' Deduper), the near-duplicate tier count, the linked clusters
the hash rule keeps (the ids file of chile_ear_imagery's registry training_exclude: training group ids only) and that
exclusion on the compact cache (exactly the listed groups go; the training_hold is lifted)."""
import contextlib
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import data_engine.decontam.build_reference_hashes as B
from data_engine.decontam import stage_chile_ear_test as S
from data_engine.decontam.hashing import DIHEDRAL
from data_engine.decontam.index import RefIndex
from data_engine.download import _excluded
from data_engine.fetch_lists import chile_ear_test_reference as F
from data_engine.fetchers import load_config
from data_engine.guard import ComplianceError
from data_engine.registry.ledger import load_entries, load_ledger
from tests.test_arcade_test_reference import texture
from tests.test_download_rar import rar5

TRAIN = "Datos/Training-validation"


# ---- member selection -----------------------------------------------------------------------------------------------
def _names(per_test: int = F.PER_CLASS, per_train: int = 3, extra=()) -> list[str]:
    """File member names laid out like Datos.rar: training and testing frames per class folder."""
    out = []
    for folder, p in F.CLASSES.items():
        out += [f"{TRAIN}/{folder}/{p}{n}.jpg" for n in range(1, per_train + 1)]
        out += [f"Datos/Testing/{folder}/{p}{n}.jpg" for n in range(1, per_test + 1)]
    return out + list(extra)


def test_test_images_are_the_testing_frames_only():
    got = F.test_images(_names())
    assert got == F.member_names() and len(got) == 160
    assert all(F.TEST_IMAGE.match(n) and n.startswith("Datos/Testing/") for n in got)
    assert not [n for n in got if TRAIN in n]
    assert {f: len(F.member_names(f)) for f in F.CLASSES} == {f: 40 for f in F.CLASSES}


@pytest.mark.parametrize("names", [
    [n for n in _names() if not n.endswith("Testing/Normal/n40.jpg")],          # a missing testing frame
    _names(per_test=41),                                                        # an extra testing frame
    _names(extra=["Datos/Testing/Normal/n7.png"]),                              # layout drift in the testing folder
    _names(extra=["Datos/Testing/Otro/x1.jpg"]),                                # an unknown class folder
    _names(extra=["Datos/Testing/Normal/n7.jpg"]),                              # a duplicated member
])
def test_test_images_refuse_layout_drift(names):
    with pytest.raises(ValueError):
        F.test_images(names)


def test_testing_members_are_never_extracted_for_training():
    """fetch_config chile_ear.extract (data_engine.download --local) skips every testing member, so no adapter path holds
    a testing frame; this module is the only reader of the 160 frames."""
    exclude = load_config()["chile_ear"]["extract"]["exclude"]
    assert all(_excluded(n, exclude) for n in F.member_names())


# ---- copy from a synthetic local RAR --------------------------------------------------------------------------------
def _payload(name: str) -> bytes:
    return (name * 5).encode()


def _drop(group: Path, per_test: int = 2) -> bytes:
    """group/_downloads/Datos.rar (stored RAR5) with the .done marker and the 'local' log line that data_engine.download
    --local leaves. Returns the archive bytes."""
    drop = group / "_downloads"
    drop.mkdir(parents=True)
    members = [("Datos", None), ("Datos/Testing", None)] + [(n, _payload(n)) for n in _names(per_test=per_test)]
    data = rar5(members)
    (drop / F.ARCHIVE).write_bytes(data)
    rec = {"file": F.ARCHIVE, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "entries": [F.ENTRY],
           "archive": "rar", "extracted": True}
    (drop / f"{F.ARCHIVE}.done").write_text(json.dumps({**rec, "rules": "x"}))
    (group / "download_log.jsonl").write_text(json.dumps({"dataset_id": F.ENTRY, "group": group.name, "method": "local",
                                                          "files": [rec]}) + "\n")
    return data


def _narrow(monkeypatch, per: int = 2) -> None:
    monkeypatch.setattr(F, "PER_CLASS", per)


def _track(monkeypatch) -> list[str]:
    """Record every member whose data copy_members reads out of the archive (libarchive get_blocks)."""
    import libarchive
    read: list[str] = []
    real = libarchive.file_reader

    class Entry:
        def __init__(self, e):
            self._e = e

        def __getattr__(self, k):
            return getattr(self._e, k)

        def get_blocks(self, *a, **kw):
            read.append(self._e.pathname)
            return self._e.get_blocks(*a, **kw)

    @contextlib.contextmanager
    def reader(path, *a, **kw):
        with real(path, *a, **kw) as arc:
            yield (Entry(e) for e in arc)
    monkeypatch.setattr(libarchive, "file_reader", reader)
    return read


def test_receive_copies_only_the_testing_frames(tmp_path, monkeypatch):
    group = tmp_path / "chile_ear"                 # the group name the registry entry declares
    _drop(group)
    _narrow(monkeypatch)
    read = _track(monkeypatch)
    ref = group / "_reference_only" / "chile_ear_test"
    line = F.receive(ref, group, check_disk=False)
    want = F.member_names()
    assert len(want) == 8 and F.images_on_disk(ref) == want
    assert all((ref / n).read_bytes() == _payload(n) for n in want)
    assert sorted(p.relative_to(ref).as_posix() for p in ref.rglob("*") if p.is_file()) == want   # nothing else written
    assert sorted(read) == want                                                     # no other member's data is read
    assert line["method"] == "reference_only" and line["event"] == "reference_only_copy" and line["approval"] == F.APPROVAL
    assert line["names_count"] == 8 and line["images_on_disk"] == 8 and line["archive"]["selected"] == 8
    assert line["counts"] == {f: 2 for f in F.CLASSES} and line["bytes"] == sum(len(_payload(n)) for n in want)
    assert {f["member"]: f["sha256"] for f in line["files"]} == {n: hashlib.sha256(_payload(n)).hexdigest() for n in want}
    assert line["archive"]["file_members"] == len(_names(per_test=2)) and "2026-11-28" in line["purpose"]
    logged = [json.loads(x) for x in (group / "download_log.jsonl").read_text().splitlines()]
    assert logged[-1]["names_sha256"] == hashlib.sha256("\n".join(want).encode()).hexdigest()


def test_copy_members_refuses_every_other_member(tmp_path, monkeypatch):
    _narrow(monkeypatch)
    for bad in ([f"{TRAIN}/Normal/n1.jpg"], [F.member_names()[0], "Datos/Testing/Normal/n9.jpg"], ["Datos/readme.txt"]):
        with pytest.raises(ComplianceError, match="refused"):              # before the archive is opened (it is absent)
            F.copy_members(tmp_path / "absent.rar", bad, tmp_path / "ref")
    assert not (tmp_path / "ref").exists()


def test_receive_refuses_another_file_or_an_unapproved_entry(tmp_path, monkeypatch):
    group = tmp_path / "chile_ear"
    _drop(group)
    _narrow(monkeypatch)
    ref = group / "_reference_only" / "chile_ear_test"
    log = (group / "download_log.jsonl").read_text()
    (group / "download_log.jsonl").write_text("")                                 # never checked by --local
    with pytest.raises(SystemExit, match="local"):
        F.receive(ref, group, check_disk=False)
    (group / "download_log.jsonl").write_text(log)
    with open(group / "_downloads" / F.ARCHIVE, "ab") as f:                       # replaced after the check
        f.write(b"x")
    with pytest.raises(SystemExit, match="differ"):
        F.receive(ref, group, check_disk=False)
    ledger = load_ledger()
    ledger[F.ENTRY] = {**ledger[F.ENTRY], "status": "pending"}
    with pytest.raises(ComplianceError):
        F.archive_check(group, ledger, load_entries())
    assert not ref.exists()


def test_receive_refuses_a_drifted_archive(tmp_path, monkeypatch):
    group = tmp_path / "chile_ear"
    _drop(group, per_test=3)                        # 3 testing frames per class where 2 are expected
    _narrow(monkeypatch)
    with pytest.raises(ValueError, match="unexpected"):
        F.receive(group / "_reference_only" / "chile_ear_test", group, check_disk=False)


def test_confirm_deleted_refuses_left_files_and_logs(tmp_path):
    group = tmp_path / "chile_ear"
    ref = group / "_reference_only" / "chile_ear_test"
    img = ref / F.member_names()[0]
    img.parent.mkdir(parents=True)
    img.write_bytes(b"x")
    with pytest.raises(SystemExit, match="left"):
        F.confirm_deleted(ref, group, entries=())
    img.unlink()
    line = F.confirm_deleted(ref, group, entries=())
    assert line["event"] == "reference_only_deleted" and line["files_left"] == 0 and line["dataset_id"] == F.ENTRY
    events = [json.loads(x)["event"] for x in (group / "download_log.jsonl").read_text().splitlines()]
    assert events == ["reference_only_files_left", "reference_only_deleted"]


def test_reference_only_folder_is_not_an_adapter_path():
    e = load_entries()[F.ENTRY]
    assert e["source"]["download_group"] == F.GROUP_DIR.name
    assert F.REF_DIR.relative_to(F.GROUP_DIR).parts[0] == "_reference_only"
    assert not F.REF_DIR.is_relative_to(F.GROUP_DIR / "Datos")          # the adapter root (only Training-validation)
    assert S.SPEC == ("images", F.ENTRY, str(F.REF_DIR), F.IMAGE_GLOB)


# ---- build_reference_hashes 'images' kind and the staging spec ---------------------------------------------------
def _ref(ref: Path, monkeypatch, per: int = 2) -> dict[str, Image.Image]:
    """Toy testing folders (per frames per class; the first frame padded, the second with a drawn box), F.PER_CLASS
    narrowed to them. Returns {member name: decoded image}."""
    _narrow(monkeypatch, per)
    out = {}
    for k, name in enumerate(F.member_names()):
        (ref / name).parent.mkdir(parents=True, exist_ok=True)
        texture(70 + k, size=(105, 95), pad=20 if k == 0 else 0, overlay=k == 1).save(ref / name, quality=95,
                                                                                      subsampling=0)
        with Image.open(ref / name) as im:
            out[name] = im.convert("RGB")
    return out


def test_staged_set_checks_and_rehash(tmp_path, monkeypatch):
    ref, out = tmp_path / "ref", tmp_path / "out"
    _ref(ref, monkeypatch)
    (ref / f"{TRAIN}/Normal").mkdir(parents=True)
    texture(5, size=(105, 95)).save(ref / f"{TRAIN}/Normal/n1.jpg")             # outside the glob: never hashed
    before = dict(B.TEST_SPLIT_SETS)
    res = B.build_test_split_spec(S.SET_NAME, ("images", F.ENTRY, str(ref), F.IMAGE_GLOB), out_dir=out, workers=1)
    assert B.TEST_SPLIT_SETS == before and res["images"] == res["files"] == 8      # staging never registers a set
    npz = out / f"{S.SET_NAME}.npz"
    got = S.check_npz(npz)
    assert got["images"] == 8 and got["per_group"] == {"testing": 8} and got["rows"] == res["rows"]
    assert got["variant_rows"]["raw"] == 8 and all(got["variant_rows"][f"raw@{op}"] == 8 for op in DIHEDRAL)
    assert got["images_by_variant_pattern"].get("depad_crop", 0) >= 1
    assert S.rehash_check(npz, ref) == S.rehash_check(npz, ref, workers=2) == {"images_rehashed": 8, "rows_equal": True}
    (ref / F.member_names()[0]).unlink()
    with pytest.raises(ValueError, match="on disk"):
        S.rehash_check(npz, ref)
    _narrow(monkeypatch, 3)
    with pytest.raises(ValueError, match="missing"):                               # 12 ids expected, 8 present
        S.check_npz(npz)


def test_build_refuses_the_live_reference_dir():
    with pytest.raises(SystemExit, match="staging only"):
        S.build(B.OUT_DIR)


def test_entry_code_is_the_staged_spec():
    assert eval("{" + S.ENTRY_CODE + "}") == {S.SET_NAME: S.SPEC}                   # noqa: S307 (our own literal)
    assert S.STAGING != B.OUT_DIR and S.SET_NAME not in B.REFERENCE_SETS
    assert B.TEST_SPLIT_SETS.get(S.SET_NAME, S.SPEC) == S.SPEC                      # once installed: the same spec


def test_score_agrees_with_deduper_and_counts_groups(tmp_path, monkeypatch):
    ref, out = tmp_path / "ref", tmp_path / "out"
    images = _ref(ref, monkeypatch)
    B.build_test_split_spec(S.SET_NAME, ("images", F.ENTRY, str(ref), F.IMAGE_GLOB), out_dir=out, workers=1)
    index = RefIndex.load([out / f"{S.SET_NAME}.npz"])
    cand = tmp_path / "cand"
    cand.mkdir()
    rng = np.random.default_rng(0)
    a = np.asarray(images[F.member_names()[2]].convert("L")).astype(np.float32)
    Image.fromarray(np.clip(a + rng.normal(0, 2, a.shape), 0, 255).astype(np.uint8)).save(cand / "copy.jpg", quality=95)
    images[F.member_names()[3]].transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(cand / "flip.jpg", quality=95)
    texture(999, size=(105, 95)).save(cand / "other.jpg")
    texture(998, size=(105, 95)).save(cand / "other2.jpg")
    recs = [{"dataset_id": F.ENTRY, "group": g, "image": str(cand / f)}
            for f, g in (("copy.jpg", "g1"), ("flip.jpg", "g2"), ("other.jpg", "g2"), ("other2.jpg", "g3"))]
    got = S.score(index, recs, workers=1)
    assert got["image_hits"] == 2 and got["groups_dropped"] == 2 and got["records_dropped"] == 3
    assert got["hits_by_reference_group"] == {"testing": 2} and got["records_kept"] == 1
    assert got["hits_on_rotation_flip_rows_only"] == 1 and sum(got["nearest_distance"].values()) == 4


def test_tier_links_find_frames_of_one_video(tmp_path):
    """A shifted, re-exposed view of a testing frame (as two frames of one otoscopy video) is linked by the adapter's
    tiers; unrelated frames are not."""
    base = np.asarray(texture(11, size=(140, 120)).convert("L"), dtype=np.float32)
    test = tmp_path / "test.jpg"
    Image.fromarray(base[:, :105].astype(np.uint8)).save(test, quality=95)
    near = tmp_path / "near.jpg"
    Image.fromarray(np.clip(base[:, 1:106] * 1.05 + 3, 0, 255).astype(np.uint8)).save(near, quality=90)
    other = tmp_path / "other.jpg"
    texture(12, size=(105, 120)).save(other)
    lt, lr, per_tier = S.tier_links([str(test)], [str(near), str(other)])
    assert lt == {0} and lr == {0} and sum(per_tier.values()) >= 1


# ---- the linked clusters the hash rule keeps: NEARDUP_IDS, the registry training_exclude -------------------------------
G1, G2, G3 = f"{TRAIN}/Normal/n1.jpg", f"{TRAIN}/Normal/n3.jpg", f"{TRAIN}/Earwax plug/e1.jpg"


def test_near_dup_counts_list_the_linked_clusters_the_rule_keeps(tmp_path, monkeypatch):
    """Cluster G1 holds a copy of a testing frame (the hash rule drops it) and an unrelated frame, G2 a frame that only
    the tiers link (tier_links stubbed: the adapter's tiers reach beyond the rule's cutoff), G3 an unrelated frame: the
    kept ids are exactly G2, counted on both holdout sides, and the ids file holds training group ids only."""
    ref, out, raw = tmp_path / "ref", tmp_path / "out", tmp_path / "raw"
    images = _ref(ref, monkeypatch)
    B.build_test_split_spec(S.SET_NAME, ("images", F.ENTRY, str(ref), F.IMAGE_GLOB), out_dir=out, workers=1)
    index = RefIndex.load([out / f"{S.SET_NAME}.npz"])
    frames = {G1: images[F.member_names()[2]], f"{TRAIN}/Normal/n2.jpg": texture(901, size=(105, 95)),
              G2: texture(902, size=(105, 95)), G3: texture(903, size=(105, 95))}
    for rel, im in frames.items():
        (raw / rel).parent.mkdir(parents=True, exist_ok=True)
        im.save(raw / rel, quality=95)
    train = [{"dataset_id": F.ENTRY, "group": rel, "image": str(raw / rel), "relpath": rel} for rel in frames]
    cluster = {G1: G1, f"{TRAIN}/Normal/n2.jpg": G1, G2: G2, G3: G3}
    cache = [{**r, "group": cluster[r["relpath"]], "split": "holdout" if r["relpath"] == G3 else "train"} for r in train]
    monkeypatch.setattr(S, "tier_links", lambda test, tr, tiers=S.NEAR_DUP_TIERS: ({0, 1}, {0, 2}, {"0.3/None": 2}))
    got, kept = S.near_dup_counts(index, ref, cache, workers=1, train=train)
    assert kept == [G2] and got["testing_frames"] == 8 and got["training_frames_linked"] == 2
    assert (got["cache_groups"], got["cache_groups_with_a_linked_frame"], got["of_which_dropped_by_the_rule"],
            got["of_which_kept_by_the_rule"], got["cache_records_in_linked_groups"]) == (3, 2, 1, 1, 3)
    assert S.near_dup_counts(index, tmp_path / "empty", cache, workers=1, train=train)[1] is None    # frames deleted
    assert S.near_dup_counts(index, ref, None, workers=1, train=train)[1] is None                   # no cache
    ids = tmp_path / "ids.json"
    d = S.write_neardup_ids(kept, ids)
    text = ids.read_text()
    assert json.loads(text) == d and d["ids"] == [G2] and d["pattern"] == S.TRAINING_EXCLUDE_PATTERN
    assert "Datos/Testing" not in text and d["set"] == S.SET_NAME and d["entry"] == F.ENTRY
    with pytest.raises(ValueError, match="refused"):                    # a testing member is never written
        S.write_neardup_ids([G2, F.member_names()[0]], tmp_path / "bad.json")
    assert not (tmp_path / "bad.json").exists()


def test_training_exclude_pattern_finds_the_group_of_every_record():
    """build_shards._ids_in with the pattern finds a record's group id (and its own relpath) in group / relpath /
    image_source, for every class folder and prefix; testing paths and mismatched prefixes never match."""
    import re
    from data_engine.build_shards import _ids_in
    pat = re.compile(S.TRAINING_EXCLUDE_PATTERN)
    for folder, p in F.CLASSES.items():
        g, rel = f"{TRAIN}/{folder}/{p}3.jpg", f"{TRAIN}/{folder}/{p}117.jpg"
        assert _ids_in({"group": g, "relpath": rel, "image_source": f"/raw/chile_ear/{rel}"}, pat) == {g, rel}
        assert pat.fullmatch(g) and not pat.search(f"Datos/Testing/{folder}/{p}3.jpg")
    assert not pat.fullmatch(f"{TRAIN}/Normal/o3.jpg") and not pat.fullmatch(f"{TRAIN}/Normal/n0.jpg")


def test_exclusion_check_drops_exactly_the_listed_groups(tmp_path, monkeypatch):
    from data_engine import build_shards as BS
    lists = tmp_path / "fetch_lists"
    lists.mkdir()
    ids = lists / S.NEARDUP_IDS.name
    S.write_neardup_ids([G2], ids)
    monkeypatch.setattr(BS, "FETCH_LISTS", lists)
    entry = {"id": F.ENTRY, "training_exclude": {"ids_file": ids.name, "pattern": S.TRAINING_EXCLUDE_PATTERN}}
    recs = [{"dataset_id": F.ENTRY, "group": g, "relpath": rel, "split": s, "image_source": f"/raw/chile_ear/{rel}"}
            for g, rel, s in ((G2, G2, "train"), (G2, f"{TRAIN}/Normal/n17.jpg", "train"), (G1, G1, "train"),
                              (G3, G3, "holdout"))]
    got = S.exclusion_check(entry, recs, ids)
    assert got == {"ids": 1, "train": {"records": 3, "groups": 2, "records_excluded": 2, "groups_excluded": 1},
                   "holdout": {"records": 1, "groups": 1, "records_excluded": 0, "groups_excluded": 0}}
    S.write_neardup_ids([G2, f"{TRAIN}/Normal/n99.jpg"], ids)             # a listed group that nothing drops
    with pytest.raises(ValueError, match="1 of the 2 listed"):
        S.exclusion_check(entry, recs, ids)
    with pytest.raises(ValueError, match="training_exclude is not"):
        S.exclusion_check({"id": F.ENTRY}, recs, ids)


def test_registry_lifts_the_hold_and_excludes_the_kept_near_duplicate_cluster():
    """chile_ear_imagery's training_hold of 2026-11-27 is lifted (the testing frames are the installed reference set
    chile_ear_test) and its training_exclude drops the one cluster with a frame inside the adapter's near-duplicate tiers
    of a testing frame that the hash rule keeps (2026-11-28); the ids file holds training group ids only."""
    import re
    e = load_entries()[F.ENTRY]
    assert "training_hold" not in e and "lifted 2026-11-28" in e["notes"] and S.SET_NAME in e["notes"]
    te = e["training_exclude"]
    assert (te["ids_file"], te["pattern"], te["since"]) == (S.NEARDUP_IDS.name, S.TRAINING_EXCLUDE_PATTERN, "2026-11-28")
    assert S.SET_NAME in B.TEST_SPLIT_SETS and te["reason"]
    text = S.NEARDUP_IDS.read_text()
    d = json.loads(text)
    assert d["set"] == S.SET_NAME and d["entry"] == F.ENTRY and d["pattern"] == S.TRAINING_EXCLUDE_PATTERN
    assert len(d["ids"]) == 1 and all(re.fullmatch(S.TRAINING_EXCLUDE_PATTERN, g) for g in d["ids"])
    assert "Datos/Testing" not in text


def _cache_present() -> bool:
    from data_engine.adapters.core import compact_root
    return (compact_root() / F.ENTRY / "records.jsonl").exists()


@pytest.mark.skipif(not _cache_present(), reason="chile_ear_imagery compact cache not on this machine")
def test_registry_training_exclude_drops_exactly_the_listed_group_from_the_cache():
    got = S.exclusion_check()                                        # raises unless exactly the listed groups go
    assert got["ids"] == 1 and got["train"]["groups_excluded"] == 1 and got["holdout"]["groups_excluded"] == 0


def test_ear_entries_are_the_other_ear_entries():
    got = S.ear_entries()
    assert F.ENTRY not in got and {"otitismediakpj_diagnosis", "otomatch_eardrum"} <= set(got)
    entries = load_entries()
    assert all(entries[e]["metadata"]["body_part"] == "ear" for e in got)


def test_summary_records_overlap_counts(tmp_path):
    (tmp_path / "chile_ear_test.json").write_text(json.dumps({"set": "chile_ear_test", "rows": 9}))
    one = {"records": 3, "image_hits": 1, "records_dropped": 2, "groups_dropped": 1}
    res = {"training_frames": one,
           "chile_ear_cache": {F.ENTRY: {"records": 3, "read": "records.jsonl", "train": one}},
           "ear_cache": {"otomatch_eardrum": {"records": 0, "read": "no cache"}}}
    S.record(tmp_path, "overlap", {"counts": S.overlap_counts(res)})
    got = json.loads((tmp_path / "chile_ear_test.json").read_text())
    assert got["rows"] == 9 and set(got["overlap"]["counts"]) == {"training frames", f"{F.ENTRY} train",
                                                                    "otomatch_eardrum"}
    assert got["overlap"]["counts"][f"{F.ENTRY} train"] == {"records": 3, "image_hits": 1, "groups_dropped": 1,
                                                             "records_dropped": 2}


def test_staged_or_installed_chile_ear_test_holds_hashes_only():
    """Once staged (or installed), chile_ear_test holds hashes, opaque ids and variant names of exactly the 160 testing
    frames (no file names, no pixels), with every reference variant."""
    for npz in (B.OUT_DIR / "chile_ear_test.npz", S.STAGING / "chile_ear_test.npz"):
        if npz.exists():
            break
    else:
        pytest.skip("chile_ear_test.npz not staged yet")
    got = S.check_npz(npz)
    assert got["images"] == 160 and got["per_group"] == {"testing": 160}
    z = np.load(npz, allow_pickle=False)
    assert all(len(r) == 16 and "jpg" not in r for r in z["ref_id"].tolist())
