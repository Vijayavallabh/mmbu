"""CORN-Pro official test images as the reference set corn_pro_test (docs/compliance.md section 4, user approval
2026-12-01), on a small synthetic CORN-Pro.zip: the member selection (the 2 x 112 test images, never a test or training
mask or a training image; drift raises), the copy from the checked archive into the reference-only folder (no byte of an
unselected member is read through the archive; the archive must be the registered one: registered ref, .done marker,
'local' line and placement md5), the folder lying outside the adapter's paths, the 'images' kind of
build_reference_hashes on that layout (images keyed by their path, subset folder included), the staging entry point
(explicit spec, TEST_SPLIT_SETS untouched), the npz checks, the overlap attribution (which must agree with build_shards'
Deduper), the positive control on the training_exclude copies and build_shards' record path with this set only."""
import copy
import hashlib
import io
import json
import types
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import data_engine.decontam.build_reference_hashes as B
from data_engine.decontam import stage_corn_pro_test as S
from data_engine.decontam.hashing import DIHEDRAL
from data_engine.decontam.index import Deduper, RefIndex
from data_engine.download import _excluded
from data_engine.fetch_lists import corn_pro_test_reference as F
from data_engine.fetchers import load_config, member_spans
from data_engine.guard import ComplianceError
from data_engine.registry.ledger import load_entries, load_ledger, terms_hash
from tests.test_arcade_test_reference import texture

CN, SC = "subsets_for_CNs_and_LCs_seg", "subsets_for_SCs_seg"
LAYOUT = {   # top folder -> (image folder, prefix, mask folders), as in the release
    CN: ("images_CNsLCs", "CORN_Pro(CNs+LCs)_", ("labels_CNs", "labels_LCs")),
    SC: ("images_SCs", "CORN_Pro(SCs)_", ("labels_SCs",)),
}


# ---- member selection -------------------------------------------------------------------------------------------------
def _names(test_numbers=None, extra=(), drop=()) -> list[str]:
    """Member names of a synthetic archive laid out like CORN-Pro.zip: per subset, train and test folders with images and
    masks (directory entries included); training numbers 0001-0003, test numbers F.NUMBERS (or test_numbers)."""
    test_numbers = F.NUMBERS if test_numbers is None else test_numbers
    out = []
    for top, (imgdir, prefix, masks) in LAYOUT.items():
        for split, numbers in (("train", range(1, 4)), ("test", test_numbers)):
            out += [f"{top}/", f"{top}/{split}/"] if split == "train" else [f"{top}/{split}/"]
            for folder in (imgdir,) + masks:
                out.append(f"{top}/{split}/{folder}/")
                out += [f"{top}/{split}/{folder}/{prefix}{n:04d}.png" for n in numbers]
    return [n for n in out if n not in drop] + list(extra)


def _files(names: list[str]) -> list[str]:
    return [n for n in names if not n.endswith("/")]


def test_test_images_are_the_test_images_only():
    got = F.test_images(_files(_names()))
    assert got == F.member_names() and len(got) == 224
    assert F.member_names("CNsLCs") == [f"{CN}/test/images_CNsLCs/CORN_Pro(CNs+LCs)_{n:04d}.png" for n in range(449, 561)]
    assert F.member_names("SCs") == [f"{SC}/test/images_SCs/CORN_Pro(SCs)_{n:04d}.png" for n in range(449, 561)]
    assert all(F.TEST_IMAGE.match(n) and "/test/images_" in n for n in got)
    assert not [n for n in got if "/labels_" in n or "/train/" in n]
    assert {F.subset_of(n) for n in got} == {"CNsLCs", "SCs"}


@pytest.mark.parametrize("names", [
    _names(drop=[f"{SC}/test/images_SCs/CORN_Pro(SCs)_0560.png"]),                 # a missing test image
    _names(test_numbers=range(449, 562)),                                            # an extra test image
    _names(extra=[f"{CN}/test/images_CNsLCs/CORN_Pro(CNs+LCs)_0500.png"]),            # a duplicated member
    _names(extra=[f"{CN}/test/images_CNsLCs/sub/CORN_Pro(CNs+LCs)_0500.png"]),        # layout drift in an image folder
    _names(extra=[f"{SC}/test/images_other/CORN_Pro(SCs)_0600.png"]),                 # a file in an unknown test folder
    _names(extra=[f"{SC}/test/CORN_Pro(SCs)_0449.png"]),                              # a file loose in a test folder
    _names(test_numbers=range(1, 113)),                                              # the training numbers
])
def test_test_images_refuse_layout_drift(names):
    with pytest.raises(ValueError):
        F.test_images(_files(names))


def test_test_members_are_never_extracted_for_training():
    """fetch_config corn_pro.extract (data_engine.download --local) skips every test member, so no adapter path holds a
    test image; this module is the only reader of the 224 images."""
    exclude = load_config()["corn_pro"]["extract"]["exclude"]
    assert all(_excluded(n, exclude) for n in F.member_names())
    assert all(_excluded(n, exclude) for n in _files(_names()) if "/test/" in n)
    assert not any(_excluded(n, exclude) for n in _files(_names()) if "/train/" in n)


# ---- copy from a synthetic archive --------------------------------------------------------------------------------------
def _payload(name: str) -> bytes:
    return (name * 5).encode()


def _drop(tmp_path: Path, md5_line: bool = True) -> tuple[Path, dict, dict, bytes]:
    """tmp/corn_pro/_downloads/CORN-Pro.zip with the .done marker and the two download_log lines the real archive has
    (the placement line with md5, the 'local' line of data_engine.download --local), registry entries whose registered
    ref is the synthetic archive's, and the ledger with the edited entry's terms hash. Returns (group, entries, ledger,
    archive bytes)."""
    group = tmp_path / "corn_pro"                     # the group name the registry entry declares
    drop = group / "_downloads"
    drop.mkdir(parents=True)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for n in _names():
            z.writestr(n, b"" if n.endswith("/") else _payload(n))
    data = buf.getvalue()
    (drop / F.ARCHIVE).write_bytes(data)
    sha, md5 = hashlib.sha256(data).hexdigest(), hashlib.md5(data).hexdigest()
    rec = {"file": F.ARCHIVE, "bytes": len(data), "sha256": sha}
    (drop / f"{F.ARCHIVE}.done").write_text(json.dumps({**rec, "archive": "zip", "extracted": True, "rules": "x"}))
    lines = [{"dataset_id": F.ENTRY, "group": group.name, "method": "hf_mirror_placement",
              "files": [{**rec, "md5": md5 if md5_line else None}]},
             {"dataset_id": F.ENTRY, "group": group.name, "method": "local", "files": [{**rec, "archive": "zip"}]}]
    (group / "download_log.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    entries = copy.deepcopy(load_entries())
    for ref in entries[F.ENTRY]["source"]["download"]:
        if ref.get("filename") == F.ARCHIVE:
            ref.update(bytes=len(data), sha256=sha)
    ledger = copy.deepcopy(load_ledger())
    ledger[F.ENTRY] = {**ledger[F.ENTRY], "terms_hash": terms_hash(entries[F.ENTRY])}
    return group, entries, ledger, data


class _Tracked(io.FileIO):
    """An archive opened by the receiver: every read through zipfile is recorded (first, last byte)."""
    reads: list = []

    def read(self, n=-1):
        pos = self.tell()
        data = super().read(n)
        if data:
            _Tracked.reads.append((pos, pos + len(data) - 1))
        return data


def _track(monkeypatch):
    _Tracked.reads = []
    monkeypatch.setattr(F, "zipfile", types.SimpleNamespace(ZipFile=lambda p: zipfile.ZipFile(_Tracked(str(p)))))


def test_receive_copies_only_the_test_images(tmp_path, monkeypatch):
    group, entries, ledger, data = _drop(tmp_path)
    ref = group / "_reference_only" / "corn_pro_test"
    _track(monkeypatch)
    line = F.receive(ref, group, ledger, entries, check_disk=False)
    want = F.member_names()
    assert F.images_on_disk(ref) == want and all((ref / n).read_bytes() == _payload(n) for n in want)
    assert sorted(p.relative_to(ref).as_posix() for p in ref.rglob("*") if p.is_file()) == want   # nothing else written
    assert sorted(p.relative_to(group).as_posix() for p in group.rglob("*") if p.is_file() and ref not in p.parents) \
        == ["_downloads/CORN-Pro.zip", "_downloads/CORN-Pro.zip.done", "download_log.jsonl"]      # no other raw file
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        spans = member_spans(z.infolist(), z.start_dir)
    assert _Tracked.reads
    for name, (lo, hi) in spans.items():                            # no byte of a mask or a training image is read
        if name not in want:
            assert not [(s, e) for s, e in _Tracked.reads if s <= hi and e >= lo], name
    assert line["method"] == "reference_only" and line["event"] == "reference_only_copy" and line["approval"] == F.APPROVAL
    assert line["names_count"] == line["images_on_disk"] == 224 and line["counts"] == {"CNsLCs": 112, "SCs": 112}
    assert line["bytes"] == sum(len(_payload(n)) for n in want) and "user approval 2026-12-01" in line["purpose"]
    assert {f["member"]: f["sha256"] for f in line["files"]} == {n: hashlib.sha256(_payload(n)).hexdigest() for n in want}
    assert line["archive"]["selected"] == 224 and line["archive"]["md5"] == hashlib.md5(data).hexdigest()
    assert line["archive"]["file_members"] == len(_files(_names()))
    logged = [json.loads(x) for x in (group / "download_log.jsonl").read_text().splitlines()]
    assert logged[-1]["names_sha256"] == line["names_sha256"] == hashlib.sha256("\n".join(want).encode()).hexdigest()
    again = F.receive(ref, group, ledger, entries, check_disk=False)            # rerun: same files, one more line
    assert again["names_count"] == 224 and len((group / "download_log.jsonl").read_text().splitlines()) == 4


def test_copy_member_refuses_every_other_member(tmp_path, monkeypatch):
    group, *_ = _drop(tmp_path)
    _track(monkeypatch)
    with F.zipfile.ZipFile(group / "_downloads" / F.ARCHIVE) as z:
        _Tracked.reads.clear()
        others = [n for n in _files(_names()) if n not in F.member_names()]
        assert len(others) == (3 + 2) * 3 + 3 * 112                  # training images and masks, test masks
        for name in others:
            with pytest.raises(ComplianceError, match="refused"):
                F.copy_member(z, name, tmp_path / "ref")
        assert not _Tracked.reads and not (tmp_path / "ref").exists()            # refused before any byte is read


def test_receive_refuses_another_file_or_an_unapproved_entry(tmp_path):
    group, entries, ledger, data = _drop(tmp_path)
    ref = group / "_reference_only" / "corn_pro_test"
    with pytest.raises(SystemExit, match="registered ref"):          # the real registered ref (the real archive's)
        F.receive(ref, group, load_ledger(), load_entries(), check_disk=False)
    log = (group / "download_log.jsonl").read_text()
    lines = log.splitlines()
    (group / "download_log.jsonl").write_text(lines[0] + "\n")      # never checked by --local
    with pytest.raises(SystemExit, match="'local'"):
        F.receive(ref, group, ledger, entries, check_disk=False)
    (group / "download_log.jsonl").write_text(lines[1] + "\n")      # no placement line with the md5
    with pytest.raises(SystemExit, match="md5"):
        F.receive(ref, group, ledger, entries, check_disk=False)
    (group / "download_log.jsonl").write_text(log)
    marker = group / "_downloads" / f"{F.ARCHIVE}.done"
    done = marker.read_text()
    marker.write_text(json.dumps({**json.loads(done), "sha256": "0" * 64}))
    with pytest.raises(SystemExit, match=r"\.done"):
        F.receive(ref, group, ledger, entries, check_disk=False)
    marker.write_text(done)
    with zipfile.ZipFile(group / "_downloads" / F.ARCHIVE, "a") as z:           # replaced after the checks
        z.writestr("extra.txt", b"x")
    with pytest.raises(SystemExit, match="differ"):
        F.receive(ref, group, ledger, entries, check_disk=False)
    (group / "_downloads" / F.ARCHIVE).write_bytes(data)
    pending = {**ledger, F.ENTRY: {**ledger[F.ENTRY], "status": "pending"}}
    with pytest.raises(ComplianceError):
        F.archive_check(group, pending, entries)
    with pytest.raises(ComplianceError, match="changed"):            # terms hash of the real entry, edited ref
        F.archive_check(group, load_ledger(), entries)
    assert not ref.exists()
    assert F.archive_check(group, ledger, entries)["md5"] == hashlib.md5(data).hexdigest()


def test_archive_check_wants_one_registered_ref_with_bytes_and_sha256():
    entry = load_entries()[F.ENTRY]
    reg = F.registered_ref(entry)
    assert reg["bytes"] == 111926325 and reg["sha256"].startswith("38171be5") and len(reg["sha256"]) == 64
    two = copy.deepcopy(entry)
    two["source"]["download"].append(dict(two["source"]["download"][-1]))
    with pytest.raises(SystemExit, match="2 download refs"):
        F.registered_ref(two)
    bare = copy.deepcopy(entry)
    for ref in bare["source"]["download"]:
        ref.pop("sha256", None)
    with pytest.raises(SystemExit, match="no bytes / sha256"):
        F.registered_ref(bare)


def test_confirm_deleted_refuses_left_files_and_logs(tmp_path):
    group = tmp_path / "corn_pro"
    ref = group / "_reference_only" / "corn_pro_test"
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


# ---- the reference-only folder is outside every adapter path --------------------------------------------------------
def test_reference_only_folder_is_not_an_adapter_path():
    from data_engine.adapters.custom.corn_pro import SUBSETS as TRAIN_SUBSETS
    e = load_entries()[F.ENTRY]
    assert e["source"]["download_group"] == F.GROUP_DIR.name and e["adapter"] == "custom"
    for top, *_ in TRAIN_SUBSETS.values():              # the adapter reads raw/<top>/train and raises on raw/<top>/test
        assert not F.REF_DIR.is_relative_to(F.GROUP_DIR / top)
    assert F.REF_DIR.relative_to(F.GROUP_DIR).parts[0] == "_reference_only"
    assert S.SPEC == ("images", "corn_pro_ccm_cells", str(F.REF_DIR), F.IMAGE_GLOB)


def test_adapter_ignores_the_reference_only_folder(tmp_path):
    """Test images received into the reference-only folder neither trip the adapter's test-folder guard nor change its
    records (the folder sits beside, not below, the subset folders)."""
    from tests import test_corn_pro_adapter as T
    raw = T.make_raw(tmp_path)
    before, _ = T.run(raw, tmp_path)
    for n in F.member_names():
        (raw / "_reference_only" / F.SET_NAME / n).parent.mkdir(parents=True, exist_ok=True)
        (raw / "_reference_only" / F.SET_NAME / n).write_bytes(_payload(n))
    after, _ = T.run(raw, tmp_path)
    assert [r["relpath"] for r in after] == [r["relpath"] for r in before] and len(after) == 4


# ---- build_reference_hashes 'images' kind and the staging spec ----------------------------------------------------
def _ref(ref: Path, monkeypatch, per: int = 2) -> dict[str, Image.Image]:
    """Toy test folders of both subsets (per images each; the first SC image padded, the second CNsLCs image with a
    drawn box; the CNsLCs images JPEG bitstreams under .png names, as the release's CNsLCs training images), with
    F.NUMBERS narrowed to them. Returns {member name: decoded image}."""
    monkeypatch.setattr(F, "NUMBERS", range(449, 449 + per))
    out = {}
    for k, name in enumerate(F.member_names()):
        im = texture(70 + k, size=(128, 128), pad=24 if name == F.member_names("SCs")[0] else 0,
                     overlay=name == F.member_names("CNsLCs")[1])
        (ref / name).parent.mkdir(parents=True, exist_ok=True)
        if F.subset_of(name) == "CNsLCs":
            im.save(ref / name, format="JPEG", quality=95, subsampling=0)
        else:
            im.convert("L").save(ref / name, format="PNG")
        with Image.open(ref / name) as got:
            out[name] = got.convert("RGB")
    return out


def test_images_kind_keys_images_by_their_path(tmp_path, monkeypatch):
    ref = tmp_path / "ref"
    images = _ref(ref, monkeypatch)
    for extra in (f"{CN}/test/labels_LCs/CORN_Pro(CNs+LCs)_0449.png", f"{SC}/test/labels_SCs/CORN_Pro(SCs)_0449.png"):
        (ref / extra).parent.mkdir(parents=True, exist_ok=True)
        texture(1, size=(128, 128)).save(ref / extra)                          # a mask folder: never matched by the glob
    before = dict(B.TEST_SPLIT_SETS)
    res = B.build_test_split_spec("toy_corn", ("images", F.ENTRY, str(ref), F.IMAGE_GLOB), scratch_root=tmp_path / "s",
                                  out_dir=tmp_path / "out", workers=2)
    assert B.TEST_SPLIT_SETS == before and "toy_corn" not in B.TEST_SPLIT_SETS        # staging never registers a set
    assert res["images"] == res["files"] == 4 and res["unreadable"] == 0
    idx = RefIndex.load([tmp_path / "out" / "toy_corn.npz"])
    assert set(idx.ref_id.tolist()) == {B._opaque("toy_corn", n) for n in images}


def test_staged_set_checks_and_rehash(tmp_path, monkeypatch):
    ref, out = tmp_path / "ref", tmp_path / "out"
    _ref(ref, monkeypatch)
    res = B.build_test_split_spec(S.SET_NAME, ("images", F.ENTRY, str(ref), F.IMAGE_GLOB), out_dir=out, workers=1)
    npz = out / f"{S.SET_NAME}.npz"
    got = S.check_npz(npz)
    assert got["images"] == 4 and got["per_group"] == {"test": 4} and got["rows"] == res["rows"]
    assert got["variant_rows"]["raw"] == 4 and all(got["variant_rows"][f"raw@{op}"] == 4 for op in DIHEDRAL)
    assert got["images_by_variant_pattern"].get("depad_crop", 0) >= 1                 # the padded SC image
    assert S.rehash_check(npz, ref) == S.rehash_check(npz, ref, workers=2) == {"images_rehashed": 4, "rows_equal": True}
    z = dict(np.load(npz, allow_pickle=False))
    assert all(len(r) == 16 and "png" not in r for r in z["ref_id"].tolist())       # opaque ids, no names
    drop = (z["variant"] == "raw@fliplr") & (z["ref_id"] == z["ref_id"][0])      # one missing dihedral row
    bad = tmp_path / "bad" / f"{S.SET_NAME}.npz"
    bad.parent.mkdir()
    np.savez_compressed(bad, **{k: v[~drop] for k, v in z.items()})
    with pytest.raises(ValueError, match="missing"):
        S.check_npz(bad)
    (ref / F.member_names()[0]).unlink()
    with pytest.raises(ValueError, match="on disk"):
        S.rehash_check(npz, ref)
    monkeypatch.setattr(F, "NUMBERS", range(449, 452))
    with pytest.raises(ValueError, match="missing"):                               # 6 ids expected, 4 present
        S.check_npz(npz)


def test_build_refuses_the_live_reference_dir():
    with pytest.raises(SystemExit, match="staging only"):
        S.build(B.OUT_DIR)


def test_entry_code_is_the_staged_spec():
    assert eval("{" + S.ENTRY_CODE + "}") == {S.SET_NAME: S.SPEC}                   # noqa: S307 (our own literal)
    assert S.STAGING != B.OUT_DIR and S.SET_NAME not in B.REFERENCE_SETS
    assert B.TEST_SPLIT_SETS.get(S.SET_NAME, S.SPEC) == S.SPEC                      # once installed: the same spec
    assert S.SET_NAME not in B.SET_MATCH_RULES                                      # the standard '*' rule


# ---- overlap: build_shards' rule with attribution, the control, what build_shards keeps ------------------------------------
def _staged(tmp_path, monkeypatch) -> tuple[Path, dict[str, Image.Image]]:
    ref, out = tmp_path / "ref", tmp_path / "out"
    images = _ref(ref, monkeypatch)
    B.build_test_split_spec(S.SET_NAME, ("images", F.ENTRY, str(ref), F.IMAGE_GLOB), out_dir=out, workers=1)
    return out / f"{S.SET_NAME}.npz", images


def _candidates(tmp_path: Path, images: dict[str, Image.Image]) -> list[dict]:
    """A re-encoded copy (JPEG q85 of a CNsLCs test image), a flipped copy of an SC test image, two unrelated images; one
    record per image (group = image), as the corn_pro adapter yields them."""
    cand = tmp_path / "cand"
    cand.mkdir()
    images[F.member_names("CNsLCs")[0]].save(cand / "reenc.png", format="JPEG", quality=85)
    images[F.member_names("SCs")[1]].transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(cand / "flip.png")
    texture(999, size=(128, 128)).save(cand / "other.png")
    texture(998, size=(128, 128)).save(cand / "other2.png")
    return [{"dataset_id": F.ENTRY, "group": f, "image": str(cand / f), "split": "train", "official_split": "train"}
            for f in ("reenc.png", "flip.png", "other.png", "other2.png")]


def test_score_agrees_with_deduper(tmp_path, monkeypatch):
    npz, images = _staged(tmp_path, monkeypatch)
    recs = _candidates(tmp_path, images)
    index = RefIndex.load([npz])
    got = S.score(index, recs, workers=1)                       # staging.score raises if it disagrees with Deduper.hits
    assert got["image_hits"] == got["groups_dropped"] == got["records_dropped"] == 2 and got["records_kept"] == 2
    assert got["hits_by_reference_group"] == {"test": 2} and got["hits_on_rotation_flip_rows_only"] == 1
    assert sum(got["nearest_distance"].values()) == 4
    assert {r["group"] for r in Deduper(index).filter(recs)} == {"other.png", "other2.png"}


def test_control_records_are_the_training_exclude_files(tmp_path, monkeypatch):
    npz, images = _staged(tmp_path, monkeypatch)
    group = tmp_path / "corn_pro"
    entry = copy.deepcopy(load_entries()[F.ENTRY])
    entry["adapter_args"]["training_exclude"] = ["CORN_Pro(SCs)_0002.png", "CORN_Pro(CNs+LCs)_0001.png"]
    sc = group / SC / "train" / "images_SCs" / "CORN_Pro(SCs)_0002.png"
    sc.parent.mkdir(parents=True)
    images[F.member_names("SCs")[0]].convert("L").save(sc, format="PNG")         # a byte-identical-style copy
    recs = S.control_records(entry, group)                                         # the CNsLCs file is not on disk
    assert [r["group"] for r in recs] == ["CORN_Pro(SCs)_0002.png"] and recs[0]["image"] == str(sc)
    got = S.score(RefIndex.load([npz]), recs, workers=1)
    assert got["image_hits"] == 1 and got["hits_by_best_distance"] == {"<0.025": 1}
    assert got["test_images_with_a_copy_below_0.025"] == {"test": 1}


def test_training_left_uses_build_shards_path_and_this_set_only(tmp_path, monkeypatch):
    npz, images = _staged(tmp_path, monkeypatch)
    recs = _candidates(tmp_path, images)
    recs.append({**recs[2], "group": "val-only", "official_split": "val"})        # not an official training record
    entry = copy.deepcopy(load_entries()[F.ENTRY])
    entry.pop("training_hold", None)
    got = S.training_left(npz, workers=1, entry=entry, recs=recs)
    assert got["reference_sets"] == ["corn_pro_test"] and got["training_hold"] is None
    assert got["candidate_variants"] is False and "dedup" not in entry              # CORN-Pro: the standard check
    assert got["records"] == 5 and got["train_records"] == got["after_apply_exclusions"] == 4
    assert got["image_hits"] == got["records_dropped"] == 2 and got["records_kept"] == got["groups_kept"] == 2
    opted = {**entry, "dedup": {"candidate_variants": {"shifts_px": [1], "centre_crop_px": None, "long_t": 0.2,
                                                       "near_exact": False, "provenance": "test"}}}
    got_v = S.training_left(npz, workers=1, entry=opted, recs=recs)               # build_dataset's opt-in path
    assert got_v["candidate_variants"] is True and got_v["records_dropped"] >= 2 and got_v["records_kept"] <= 2
    held = {**entry, "training_hold": {"since": "2026-11-30"}}
    assert S.training_left(npz, workers=1, entry=held, recs=recs)["training_hold"] == "2026-11-30"
    other = tmp_path / "mmbu_dev.npz"
    other.write_bytes(npz.read_bytes())
    with pytest.raises(SystemExit, match="corn_pro_test.npz only"):               # never another set's hashes
        S.training_left(other, workers=1, entry=entry, recs=recs)


def test_confocal_entries_are_the_other_corneal_confocal_entries():
    got = S.confocal_entries()
    assert F.ENTRY not in got and "ccm_seg_nerve_plexus" in got
    entries = load_entries()
    for eid in got:
        m = entries[eid]["metadata"]
        assert (m["modality"], m["submodality"], m["body_part"]) == ("light microscopy", "confocal", "eye")


def test_summary_records_overlap_counts(tmp_path):
    (tmp_path / "corn_pro_test.json").write_text(json.dumps({"set": "corn_pro_test", "rows": 9}))
    one = {"records": 3, "image_hits": 1, "records_dropped": 1, "groups_dropped": 1, "records_kept": 2}
    res = {"corn_pro_cache": {F.ENTRY: {"records": 3, "read": "iter_dataset (compact)", "train": one}},
           "confocal_cache": {"ccm_seg_nerve_plexus": {"records": 0, "read": "no cache"}},
           "training_exclude_control": {"files": 4, "records": 4, "image_hits": 4, "groups_dropped": 4}}
    S.record(tmp_path, "overlap", {"counts": S.overlap_counts(res)})
    got = json.loads((tmp_path / "corn_pro_test.json").read_text())
    assert got["rows"] == 9 and set(got["overlap"]["counts"]) == {f"{F.ENTRY} train", "ccm_seg_nerve_plexus",
                                                                    "training_exclude control"}
    assert got["overlap"]["counts"][f"{F.ENTRY} train"] == {"records": 3, "image_hits": 1, "groups_dropped": 1,
                                                            "records_dropped": 1}


def test_staged_or_installed_corn_pro_test_holds_hashes_only():
    """Once staged (or installed), corn_pro_test holds hashes, opaque ids and variant names of exactly the 224 test
    images (no file names, no pixels), with every reference variant."""
    for npz in (B.OUT_DIR / "corn_pro_test.npz", S.STAGING / "corn_pro_test.npz"):
        if npz.exists():
            break
    else:
        pytest.skip("corn_pro_test.npz not staged yet")
    got = S.check_npz(npz)
    assert got["images"] == 224 and got["per_group"] == {"test": 224}
    z = np.load(npz, allow_pickle=False)
    assert all(len(r) == 16 and "png" not in r and "CORN" not in r for r in z["ref_id"].tolist())
