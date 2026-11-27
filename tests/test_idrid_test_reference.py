"""IDRiD official testing-set images as the reference set idrid_test (docs/compliance.md section 4, user approval
2026-11-27): the member selection (the 27 + 103 testing images, never a groundtruth mask, a labels CSV or a training
member), the copy from the checked local archives into the reference-only folder (no byte of an unselected member is
read through the archive; the archive must be the one data_engine.download --local checked), the folder lying outside
every adapter path, the 'images' kind of build_reference_hashes (images keyed by their path, part folder included), the
staging entry point (explicit spec, TEST_SPLIT_SETS untouched), the npz checks, the overlap attribution (which must agree
with build_shards' Deduper), the cross-part count from the staged hashes, and the training-only positive control."""
import hashlib
import io
import json
import types
import zipfile
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

import data_engine.decontam.build_reference_hashes as B
from data_engine.decontam import stage_idrid_test as S
from data_engine.decontam.hashing import DIHEDRAL
from data_engine.decontam.index import RefIndex
from data_engine.download import _excluded
from data_engine.fetch_lists import idrid_test_reference as F
from data_engine.fetchers import load_config, member_spans
from data_engine.guard import ComplianceError
from data_engine.registry.ledger import DATASETS, load_entries, load_ledger
from tests.test_arcade_test_reference import texture

TRAIN, TEST = "1. Original Images/a. Training Set", "1. Original Images/b. Testing Set"
SEG, GRD = "A. Segmentation", "B. Disease Grading"


# ---- member selection -----------------------------------------------------------------------------------------------
def _names(part: str, n_test: int | None = None, extra=()) -> list[str]:
    """Member names of a synthetic archive laid out like the real one: training and testing images, groundtruth masks
    of both sets, the labels CSVs and the licence files (directory entries included)."""
    _, _, rng, w = F.PARTS[part]
    test = [f"IDRiD_{n:0{w}d}.jpg" for n in (rng if n_test is None else range(rng.start, rng.start + n_test))]
    train = [f"IDRiD_{n:0{w}d}.jpg" for n in range(1, 4)]
    out = [f"{part}/", f"{part}/LICENSE.txt", f"{part}/CC-BY-4.0.txt", f"{part}/{TRAIN}/", f"{part}/{TEST}/"]
    out += [f"{part}/{TRAIN}/{n}" for n in train] + [f"{part}/{TEST}/{n}" for n in test]
    if part == SEG:
        for s in ("a. Training Set", "b. Testing Set"):
            out += [f"{part}/2. All Segmentation Groundtruths/{s}/1. Microaneurysms/{n[:-4]}_MA.tif" for n in test[:2]]
    else:
        out += [f"{part}/2. Groundtruths/a. IDRiD_Disease Grading_Training Labels.csv",
                f"{part}/2. Groundtruths/b. IDRiD_Disease Grading_Testing Labels.csv"]
    return out + list(extra)


@pytest.mark.parametrize("part", [SEG, GRD])
def test_test_images_are_the_testing_images_only(part):
    got = F.test_images(part, _names(part))
    assert got == F.member_names(part) and len(got) == {SEG: 27, GRD: 103}[part]
    assert all(F.TEST_IMAGE.match(n) and f"/{TEST}/" in n and n.endswith(".jpg") for n in got)
    assert not [n for n in got if "Groundtruth" in n or n.endswith((".csv", ".tif", ".txt")) or "/a. Training" in n]
    assert F.member_names() == sorted(F.member_names(SEG) + F.member_names(GRD)) and len(F.member_names()) == 130


@pytest.mark.parametrize("names", [
    [n for n in _names(GRD) if not n.endswith("IDRiD_103.jpg")],                  # a missing testing image
    _names(GRD, n_test=104),                                                     # an extra testing image
    _names(GRD, extra=[f"{GRD}/{TEST}/IDRiD_007.png"]),                         # layout drift in the testing folder
    _names(GRD, extra=[f"{GRD}/{TEST}/IDRiD_007.jpg"]),                         # a duplicated member
    _names(SEG),                                                                 # the other part's archive
])
def test_test_images_refuse_layout_drift(names):
    with pytest.raises(ValueError):
        F.test_images(GRD, names)


def test_testing_members_are_never_extracted_for_training():
    """fetch_config idrid.extract (data_engine.download --local) skips every testing member, so no adapter path holds a
    testing image; this module is the only reader of the 130 images."""
    exclude = load_config()["idrid"]["extract"]["exclude"]
    assert all(_excluded(n, exclude) for n in F.member_names())
    assert all(_excluded(n, exclude) for p in F.PARTS for n in _names(p) if "Testing" in n)
    assert not any(_excluded(n, exclude) for p in F.PARTS for n in _names(p) if "Training" in n)


# ---- copy from synthetic local archives ---------------------------------------------------------------------------
def _payload(name: str) -> bytes:
    return (name * 7).encode()


def _drop(group: Path) -> dict[str, bytes]:
    """group/_downloads/<part>.zip for both parts, with the .done markers and the 'local' log line that
    data_engine.download --local leaves. Returns {archive: bytes}."""
    drop, out, files = group / "_downloads", {}, []
    drop.mkdir(parents=True)
    for part, (fname, eids, _, _) in F.PARTS.items():
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for n in _names(part):
                z.writestr(n, b"" if n.endswith("/") else _payload(n))
        data = out[fname] = buf.getvalue()
        (drop / fname).write_bytes(data)
        rec = {"file": fname, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "entries": list(eids),
               "archive": "zip", "extracted": True}
        (drop / f"{fname}.done").write_text(json.dumps({**rec, "rules": "x"}))
        files.append(rec)
    (group / "download_log.jsonl").write_text(json.dumps({"dataset_id": "idrid_dr_grading", "group": group.name,
                                                          "method": "local", "files": files}) + "\n")
    return out


class _Tracked(io.FileIO):
    """An archive opened by the receiver: every read through zipfile is recorded (first, last byte)."""
    reads: list = []

    def read(self, n=-1):
        pos = self.tell()
        data = super().read(n)
        if data:
            _Tracked.reads.append((self.name, pos, pos + len(data) - 1))
        return data


def _track(monkeypatch):
    _Tracked.reads = []
    monkeypatch.setattr(F, "zipfile", types.SimpleNamespace(ZipFile=lambda p: zipfile.ZipFile(_Tracked(str(p)))))


def test_receive_copies_only_the_testing_images(tmp_path, monkeypatch):
    group = tmp_path / "idrid"                     # the group name the registry entries declare
    archives = _drop(group)
    ref = group / "_reference_only" / "idrid_test"
    _track(monkeypatch)
    line = F.receive(ref, group, check_disk=False)
    want = F.member_names()
    assert F.images_on_disk(ref) == want and all((ref / n).read_bytes() == _payload(n) for n in want)
    assert sorted(p.relative_to(ref).as_posix() for p in ref.rglob("*") if p.is_file()) == want   # nothing else written
    for fname, data in archives.items():                                          # no byte of another member is read
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            spans = member_spans(z.infolist(), z.start_dir)
        asked = [(lo, hi) for name, lo, hi in _Tracked.reads if Path(name).name == fname]
        assert asked
        for name, (lo, hi) in spans.items():
            if name not in want:
                assert not [(s, e) for s, e in asked if s <= hi and e >= lo], name
    assert line["method"] == "reference_only" and line["event"] == "reference_only_copy"
    assert line["names_count"] == 130 and line["images_on_disk"] == 130 and line["approval"] == F.APPROVAL
    assert line["counts"] == {SEG: 27, GRD: 103} and line["bytes"] == sum(len(_payload(n)) for n in want)
    assert {f["member"]: f["sha256"] for f in line["files"]} == {n: hashlib.sha256(_payload(n)).hexdigest() for n in want}
    assert [a["selected"] for a in line["archives"]] == [27, 103] and "user approval 2026-11-27" in line["purpose"]
    logged = [json.loads(x) for x in (group / "download_log.jsonl").read_text().splitlines()]
    assert logged[-1]["names_sha256"] == line["names_sha256"] == hashlib.sha256("\n".join(want).encode()).hexdigest()
    again = F.receive(ref, group, check_disk=False)                                # rerun: same files, one more line
    assert again["names_count"] == 130 and len((group / "download_log.jsonl").read_text().splitlines()) == 3


def test_copy_member_refuses_every_other_member(tmp_path, monkeypatch):
    group = tmp_path / "idrid"
    _drop(group)
    _track(monkeypatch)
    with F.zipfile.ZipFile(group / "_downloads" / "A. Segmentation.zip") as z:
        _Tracked.reads.clear()
        for name in [n for n in _names(SEG) if not n.endswith("/") and n not in F.member_names()]:
            with pytest.raises(ComplianceError, match="refused"):
                F.copy_member(z, name, tmp_path / "ref")
        assert not _Tracked.reads and not (tmp_path / "ref").exists()            # refused before any byte is read


def test_receive_refuses_another_file_or_an_unapproved_entry(tmp_path):
    group = tmp_path / "idrid"
    _drop(group)
    ref = group / "_reference_only" / "idrid_test"
    log = (group / "download_log.jsonl").read_text()
    (group / "download_log.jsonl").write_text("")                                 # never checked by --local
    with pytest.raises(SystemExit, match="local"):
        F.receive(ref, group, check_disk=False)
    (group / "download_log.jsonl").write_text(log)
    with zipfile.ZipFile(group / "_downloads" / "B. Disease Grading.zip", "a") as z:     # replaced after the check
        z.writestr("B. Disease Grading/extra.txt", b"x")
    with pytest.raises(SystemExit, match="differ"):
        F.receive(ref, group, check_disk=False)
    ledger = load_ledger()
    ledger["idrid_segmentation"] = {**ledger["idrid_segmentation"], "status": "pending"}
    with pytest.raises(ComplianceError):
        F.archive_check(SEG, group, ledger, load_entries())
    assert not ref.exists()


def test_confirm_deleted_refuses_left_files_and_logs(tmp_path):
    group = tmp_path / "idrid"
    ref = group / "_reference_only" / "idrid_test"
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


# ---- the reference-only folder is outside every adapter path -----------------------------------------------------------
def test_reference_only_folder_is_not_an_adapter_path():
    for eid in F.ENTRIES:                  # data_engine/adapters/custom/idrid.py reads only these raw-relative paths
        e = yaml.safe_load((DATASETS / f"{eid}.yaml").read_text())
        args = e["adapter_args"]
        paths = [args[k] for k in ("images", "masks", "label_file") if args.get(k)]
        assert e["source"]["download_group"] == F.GROUP_DIR.name and paths
        for rel in paths:
            assert not F.REF_DIR.is_relative_to(F.GROUP_DIR / str(rel)), (eid, rel)
    assert F.REF_DIR.relative_to(F.GROUP_DIR).parts[0] == "_reference_only"
    assert S.SPEC == ("images", "idrid_segmentation", str(F.REF_DIR), F.IMAGE_GLOB)


# ---- build_reference_hashes 'images' kind and the staging spec ---------------------------------------------------
def _jpeg(path: Path, im: Image.Image, quality: int = 95) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, quality=quality, subsampling=0)          # 4:4:4: a drawn box keeps its saturated colour


def _ref(ref: Path, monkeypatch, per: int = 2) -> dict[str, Image.Image]:
    """Toy testing folders of both parts (per images each; the first grading image padded, the second segmentation
    image with a drawn box), with F.PARTS narrowed to them. Returns {member name: decoded image}."""
    monkeypatch.setattr(F, "PARTS", {p: (a, e, range(r.start, r.start + per), w) for p, (a, e, r, w) in F.PARTS.items()})
    out = {}
    for k, name in enumerate(F.member_names()):
        _jpeg(ref / name, texture(50 + k, size=(144, 96), pad=24 if name == F.member_names(GRD)[0] else 0,
                                  overlay=name == F.member_names(SEG)[1]))
        with Image.open(ref / name) as im:
            out[name] = im.convert("RGB")
    return out


def test_images_kind_keys_images_by_their_path(tmp_path, monkeypatch):
    ref = tmp_path / "ref"
    images = _ref(ref, monkeypatch)
    for extra in (f"{SEG}/2. All Segmentation Groundtruths/b. Testing Set/1. Microaneurysms/IDRiD_55_MA.tif",
                  f"{GRD}/2. Groundtruths/b. IDRiD_Disease Grading_Testing Labels.csv", f"{GRD}/{TEST}/notes.txt"):
        (ref / extra).parent.mkdir(parents=True, exist_ok=True)
        (ref / extra).write_bytes(b"never hashed")
    before = dict(B.TEST_SPLIT_SETS)
    res = B.build_test_split_spec("toy_idrid", ("images", "idrid_segmentation", str(ref), F.IMAGE_GLOB),
                                  scratch_root=tmp_path / "s", out_dir=tmp_path / "out", workers=2)
    assert B.TEST_SPLIT_SETS == before and "toy_idrid" not in B.TEST_SPLIT_SETS     # staging never registers a set
    assert res["images"] == res["files"] == 4 and res["unreadable"] == 0
    idx = RefIndex.load([tmp_path / "out" / "toy_idrid.npz"])
    assert set(idx.ref_id.tolist()) == {B._opaque("toy_idrid", n) for n in images}
    # equal file names in two folders are both hashed when keyed by path (by name, the second would be skipped)
    same = tmp_path / "same"
    for part in (SEG, GRD):
        _jpeg(same / part / TEST / "IDRiD_001.jpg", texture(7 if part == SEG else 8, size=(144, 96)))
    rows, st = B.hash_files("toy_idrid", sorted(same.glob(F.IMAGE_GLOB)), workers=1, root=same)
    assert st["images"] == 2


def test_staged_set_checks_and_rehash(tmp_path, monkeypatch):
    ref, out = tmp_path / "ref", tmp_path / "out"
    _ref(ref, monkeypatch)
    res = B.build_test_split_spec(S.SET_NAME, ("images", "idrid_segmentation", str(ref), F.IMAGE_GLOB), out_dir=out,
                                  workers=1)
    npz = out / f"{S.SET_NAME}.npz"
    got = S.check_npz(npz)
    assert got["images"] == 4 and got["per_part"] == {"segmentation": 2, "grading": 2} and got["rows"] == res["rows"]
    assert got["images_by_variant_pattern"] == {"no_crop": 2, "depad_crop": 1, "no_crop+overlay": 1}
    assert got["variant_rows"]["raw"] == 4 and all(got["variant_rows"][f"raw@{op}"] == 4 for op in DIHEDRAL)
    assert S.rehash_check(npz, ref) == S.rehash_check(npz, ref, workers=2) == {"images_rehashed": 4, "rows_equal": True}
    z = dict(np.load(npz, allow_pickle=False))
    drop = (z["variant"] == "raw@fliplr") & (z["ref_id"] == z["ref_id"][0])      # one missing dihedral row
    bad = tmp_path / "bad" / "idrid_test.npz"
    bad.parent.mkdir()
    np.savez_compressed(bad, **{k: v[~drop] for k, v in z.items()})
    with pytest.raises(ValueError, match="missing"):
        S.check_npz(bad)
    other = {k: v.copy() for k, v in z.items()}
    other["ref_set"] = np.array(["arcade_test"] * len(other["ref_set"]))
    np.savez_compressed(bad, **other)
    with pytest.raises(ValueError, match="ref_set"):
        S.check_npz(bad)
    (ref / F.member_names()[0]).unlink()
    with pytest.raises(ValueError, match="on disk"):
        S.rehash_check(npz, ref)
    monkeypatch.setattr(F, "PARTS", {p: (a, e, range(r.start, r.start + 3), w) for p, (a, e, r, w) in F.PARTS.items()})
    with pytest.raises(ValueError, match="missing"):                               # 6 ids expected, 4 present
        S.check_npz(npz)


def test_build_refuses_the_live_reference_dir():
    with pytest.raises(SystemExit, match="staging only"):
        S.build(B.OUT_DIR)


def test_entry_code_is_the_staged_spec():
    assert eval("{" + S.ENTRY_CODE + "}") == {S.SET_NAME: S.SPEC}                   # noqa: S307 (our own literal)
    assert S.STAGING != B.OUT_DIR and S.SET_NAME not in B.REFERENCE_SETS
    assert B.TEST_SPLIT_SETS.get(S.SET_NAME, S.SPEC) == S.SPEC                      # once installed: the same spec


def test_score_agrees_with_deduper_and_attributes_parts(tmp_path, monkeypatch):
    ref, out = tmp_path / "ref", tmp_path / "out"
    images = _ref(ref, monkeypatch)
    B.build_test_split_spec(S.SET_NAME, ("images", "idrid_segmentation", str(ref), F.IMAGE_GLOB), out_dir=out, workers=1)
    index = RefIndex.load([out / f"{S.SET_NAME}.npz"])
    cand = tmp_path / "cand"
    rng = np.random.default_rng(0)
    a = np.asarray(images[F.member_names(SEG)[0]].convert("L")).astype(np.float32)
    _jpeg(cand / "copy.jpg", Image.fromarray(np.clip(a + rng.normal(0, 2, a.shape), 0, 255).astype(np.uint8)))
    _jpeg(cand / "rot.jpg", images[F.member_names(GRD)[1]].transpose(Image.Transpose.FLIP_LEFT_RIGHT))
    _jpeg(cand / "other.jpg", texture(999, size=(144, 96)))
    _jpeg(cand / "other2.jpg", texture(998, size=(144, 96)))
    recs = [{"dataset_id": "idrid_dr_grading", "group": g, "image": str(cand / f)}
            for f, g in (("copy.jpg", "g1"), ("rot.jpg", "g2"), ("other.jpg", "g2"), ("other2.jpg", "g3"))]
    got = S.score(index, recs, workers=1)
    assert got["image_hits"] == 2 and got["groups_dropped"] == 2 and got["records_dropped"] == 3
    assert got["hits_by_reference_part"] == {"segmentation": 1, "grading": 1} and got["records_kept"] == 1
    assert got["hits_on_rotation_flip_rows_only"] == 1
    assert sum(got["hits_by_best_distance"].values()) == 2 and sum(got["nearest_distance"].values()) == 4


def test_cross_part_counts_images_in_both_testing_sets(tmp_path, monkeypatch):
    ref, out = tmp_path / "ref", tmp_path / "out"
    images = _ref(ref, monkeypatch)
    seg0, grd1 = F.member_names(SEG)[0], F.member_names(GRD)[1]
    _jpeg(ref / grd1, images[seg0])                                       # one photograph in both testing sets
    B.build_test_split_spec(S.SET_NAME, ("images", "idrid_segmentation", str(ref), F.IMAGE_GLOB), out_dir=out, workers=1)
    got = S.cross_part(out / f"{S.SET_NAME}.npz")
    a = got["segmentation testing images vs grading testing rows"]
    b = got["grading testing images vs segmentation testing rows"]
    assert a["candidates"] == b["candidates"] == 2 and a["image_hits"] == b["image_hits"] == 1
    assert a["hits_by_best_distance"] == b["hits_by_best_distance"]                # a JPEG re-encode of a toy image
    assert set(a["hits_by_best_distance"]) <= {"<0.025", "0.025-0.075"}


def _training_raw(group: Path) -> None:
    """Synthetic training folders: segmentation 1 is grading 2 re-encoded (as the real cross-part copies are),
    everything else unrelated."""
    grd = {n: texture(200 + n, size=(288, 192)) for n in (1, 2, 3)}
    for n, im in grd.items():
        _jpeg(group / GRD / TRAIN / f"IDRiD_{n:03d}.jpg", im)
    _jpeg(group / SEG / TRAIN / "IDRiD_01.jpg", grd[2], quality=85)
    _jpeg(group / SEG / TRAIN / "IDRiD_02.jpg", texture(300, size=(288, 192)))


def test_control_finds_the_known_cross_part_copies(tmp_path, monkeypatch):
    group = tmp_path / "raw" / "idrid"
    _training_raw(group)
    monkeypatch.setattr(F, "GROUP_DIR", group)
    monkeypatch.setattr(B, "SCRATCH", tmp_path / "scratch")
    got = S.control(workers=1)
    pix = got["pixel_copies"]
    assert pix["pairs"] == 6 and pix["pairs_within"] == 1 and pix["byte_identical_pairs"] == 0
    assert pix["segmentation_images_with_a_copy"] == pix["grading_images_with_a_copy"] == 1
    nxt = pix["smallest_mads_above_threshold"]
    assert len(nxt) == 3 and nxt == sorted(nxt) and nxt[0] == pix["smallest_mad_above_threshold"] > S.PIXEL_COPY_MAD
    a, b = got["segmentation/train vs grading/train"], got["grading/train vs segmentation/train"]
    assert a["reference_images"] == 3 and b["reference_images"] == 2
    assert a["known_copies"] == a["known_copies_hit"] == b["known_copies"] == b["known_copies_hit"] == 1
    assert a["known_copies_missed"] == b["known_copies_missed"] == 0
    assert a["hits_without_a_pixel_copy"] == b["hits_without_a_pixel_copy"] == 0
    assert a["hits_by_reference_part"] == {"grading": 1} and b["hits_by_reference_part"] == {"segmentation": 1}
    for d in (a, b):                                 # long-hash-only set rules: the copy at every cutoff, nothing else
        assert set(d["long_hash_only_rules"]) == {f"{t:g}" for t in S.SWEEP}
        assert all(v == {"known_copies_hit": 1, "other_hits": 0} for v in d["long_hash_only_rules"].values())
        assert d["known_copy_nearest_max"] < 0.05 < 0.275 < d["other_nearest_min"]
    assert not list((tmp_path / "scratch").iterdir())                            # the pseudo sets are removed


def test_cache_records_fall_back_to_the_records_file(tmp_path, monkeypatch):
    croot = tmp_path / "compact"
    monkeypatch.setenv("MMBU_COMPACT_ROOT", str(croot))
    assert S.cache_split_records("idrid_segmentation") == (None, "no cache")
    d = croot / "idrid_segmentation"
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps({"config_hash": "built-from-another-entry"}))
    (d / "records.jsonl").write_text(json.dumps({"image": "images/0.png", "group": "IDRiD_01", "split": "train"}) + "\n")
    recs, how = S.cache_split_records("idrid_segmentation")
    assert how.startswith("records.jsonl") and recs == [{"dataset_id": "idrid_segmentation", "group": "IDRiD_01",
                                                         "split": "train", "image": str(d / "images" / "0.png")}]


def test_fundus_entries_are_the_other_colour_fundus_entries():
    got = S.fundus_entries()
    assert not set(got) & set(F.ENTRIES) and {"rfmid_v2", "ddr_grading", "paraguay_dr_fundus"} <= set(got)
    entries = load_entries()
    assert all(entries[e]["metadata"]["submodality"] == "fundus photography" for e in got)


def test_summary_records_overlap_counts(tmp_path):
    (tmp_path / "idrid_test.json").write_text(json.dumps({"set": "idrid_test", "rows": 9}))
    one = {"records": 3, "image_hits": 1, "records_dropped": 1, "groups_dropped": 1}
    res = {"training_images": {"segmentation/train": one},
           "idrid_cache": {"idrid_segmentation": {"records": 0, "read": "no cache"}},
           "fundus_cache": {"rfmid_v2": {"records": 3, "read": "iter_dataset (compact)", "holdout": one}}}
    S.record(tmp_path, "overlap", {"counts": S.overlap_counts(res)})
    got = json.loads((tmp_path / "idrid_test.json").read_text())
    assert got["rows"] == 9 and set(got["overlap"]["counts"]) == {"training images segmentation/train",
                                                                    "idrid_segmentation", "rfmid_v2 holdout"}
    assert got["overlap"]["counts"]["rfmid_v2 holdout"] == {"records": 3, "image_hits": 1, "records_dropped": 1}


def test_staged_or_installed_idrid_test_holds_hashes_only():
    """Once staged (or installed), idrid_test holds hashes, opaque ids and variant names of exactly the 130 testing
    images (no file names, no pixels), with every reference variant."""
    for npz in (B.OUT_DIR / "idrid_test.npz", S.STAGING / "idrid_test.npz"):
        if npz.exists():
            break
    else:
        pytest.skip("idrid_test.npz not staged yet")
    got = S.check_npz(npz)
    assert got["images"] == 130 and got["per_part"] == {"segmentation": 27, "grading": 103}
    z = np.load(npz, allow_pickle=False)
    assert all(len(r) == 16 and "jpg" not in r for r in z["ref_id"].tolist())
