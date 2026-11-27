"""ARCADE official test frames as the reference set arcade_test (docs/compliance.md section 4, user approval 2026-11-26):
the member selection (the 600 test frames, never test.json or a train / val member), the range fetch into the
reference-only folder (no byte of an unselected member is requested), the folder lying outside every adapter path, the
'images' kind of build_reference_hashes (frames keyed by their path, equal names in both objectives), the staging entry
point (explicit spec, TEST_SPLIT_SETS untouched), the npz checks, and the overlap attribution, which must agree with
build_shards' Deduper."""
import io
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image, ImageDraw
from scipy.ndimage import zoom

import data_engine.decontam.build_reference_hashes as B
from data_engine.decontam import stage_arcade_test as S
from data_engine.decontam.hashing import DIHEDRAL
from data_engine.decontam.index import RefIndex
from data_engine.fetch_lists import arcade_members as members
from data_engine.fetch_lists import arcade_test_reference as F
from data_engine.fetchers import member_spans
from data_engine.registry.ledger import DATASETS
from tests.test_arcade_adapter import _names, _run, make_raw

URL = "https://zenodo.org/records/10390295/files/arcade.zip?download=1"


# ---- member selection -----------------------------------------------------------------------------------------------
def test_test_frames_are_the_600_test_images_only():
    got = F.test_frames(_names())
    assert len(got) == 600 and got == sorted(got)
    assert all(F.TEST_FRAME.match(n) and "/test/images/" in n for n in got)
    assert not [n for n in got if n.endswith(".json") or "/train/" in n or "/val/" in n]
    assert {n.split("/")[1] for n in got} == {"syntax", "stenosis"}


@pytest.mark.parametrize("names", [
    [n for n in _names() if n != "arcade/syntax/test/images/300.png"],          # a missing test frame
    _names(extra=["arcade/syntax/test/images/x.png"]),                          # layout drift
    _names(n_test=301),                                                         # an extra test frame
])
def test_test_frames_refuse_layout_drift(names):
    with pytest.raises(ValueError):
        F.test_frames(names)


# ---- range fetch on a synthetic archive -------------------------------------------------------------------------------
def _payload(name: str) -> bytes:
    return (name * 5).encode()


def _zip() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for n in _names():
            z.writestr(n, b"" if n.endswith("/") else _payload(n))
    return buf.getvalue()


def test_fetch_frames_requests_only_the_test_frames(tmp_path, monkeypatch):
    import data_engine.registry.ledger as ledger
    data = _zip()
    asked, gate = [], []

    def fetch(start: int, end: int) -> bytes:
        asked.append((start, end))
        return data[start:end + 1]

    real_gate = ledger.assert_download_allowed
    monkeypatch.setattr(ledger, "assert_download_allowed", lambda ds, url, *a, **k: (gate.append((ds, url)),
                                                                                        real_gate(ds, url, *a, **k)))
    monkeypatch.setattr(F, "registered_ref", lambda entries=None: (URL, len(data)))   # the real archive is not used
    ref, group = tmp_path / "group" / "_reference_only" / "arcade_test", tmp_path / "group"
    line = F.fetch_frames(ref, group, fetch=fetch, size=len(data), check_disk=False)
    assert gate and set(gate) == {("arcade_syntax", URL)}                         # the real ledger row passed the gate
    want = F.test_frames(_names())
    assert F.frames_on_disk(ref) == want and all((ref / n).read_bytes() == _payload(n) for n in want)
    assert sorted(p.relative_to(ref).as_posix() for p in ref.rglob("*") if p.is_file()) == sorted(want + [F.STATE])
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        spans, start_dir = member_spans(z.infolist(), z.start_dir), z.start_dir
    selected = set(want)
    for name, (lo, hi) in spans.items():                                          # no byte of another member
        if name not in selected:
            assert not [(s, e) for s, e in asked if s <= hi and e >= lo], name
    assert line["event"] == "reference_only_fetch" and line["frames_on_disk"] == 600 and line["files"][0]["fetched"] == 600
    assert line["counts"] == {"stenosis": 300, "syntax": 300} and line["dataset_id"] == "arcade_syntax"
    logged = [json.loads(x) for x in (group / "download_log.jsonl").read_text().splitlines()]
    assert logged[-1]["names_sha256"] == line["names_sha256"]
    asked.clear()
    again = F.fetch_frames(ref, group, fetch=fetch, size=len(data), check_disk=False)       # resumable: nothing anew
    assert again["files"][0]["already"] == 600 and again["files"][0]["fetched"] == 0
    assert asked and min(s for s, _ in asked) >= start_dir                         # only the directory and end records


def test_confirm_deleted_refuses_left_files_and_logs(tmp_path):
    ref, group = tmp_path / "g" / "_reference_only" / "arcade_test", tmp_path / "g"
    (ref / "arcade" / "syntax" / "test" / "images").mkdir(parents=True)
    (ref / "arcade" / "syntax" / "test" / "images" / "1.png").write_bytes(b"x")
    with pytest.raises(SystemExit, match="left"):
        F.confirm_deleted(ref, group, entries=())
    (ref / "arcade" / "syntax" / "test" / "images" / "1.png").unlink()
    line = F.confirm_deleted(ref, group, entries=())
    assert line["event"] == "reference_only_deleted" and line["files_left"] == 0
    events = [json.loads(x)["event"] for x in (group / "download_log.jsonl").read_text().splitlines()]
    assert events == ["reference_only_files_left", "reference_only_deleted"]


# ---- the reference-only folder is outside every adapter path -----------------------------------------------------------
def test_reference_only_folder_is_not_an_adapter_path(tmp_path):
    for kind in ("syntax", "stenosis"):
        e = yaml.safe_load((DATASETS / f"arcade_{kind}.yaml").read_text())
        root = F.GROUP_DIR / e["adapter_args"]["root"]
        assert e["source"]["download_group"] == F.GROUP_DIR.name and not F.REF_DIR.is_relative_to(root)
    assert F.REF_DIR.relative_to(F.GROUP_DIR).parts[0] == "_reference_only"
    assert S.SPEC == ("images", "arcade_syntax", str(F.REF_DIR), F.FRAME_GLOB)
    raw = make_raw(tmp_path)                       # test frames in the reference-only folder: the adapter never sees them
    before = _run(raw, "syntax")[0]
    frame = raw / F.REF_DIR.relative_to(F.GROUP_DIR) / "arcade" / "syntax" / "test" / "images" / "1.png"
    frame.parent.mkdir(parents=True)
    shutil.copyfile(raw / "arcade" / "syntax" / "train" / "images" / "1.png", frame)
    after = _run(raw, "syntax")[0]
    assert [r["relpath"] for r in after] == [r["relpath"] for r in before]
    assert not [r for r in after if "_reference_only" in r["relpath"] or "/test/" in r["relpath"]]


# ---- build_reference_hashes 'images' kind and the staging spec ----------------------------------------------------------
def texture(seed: int, size=(96, 96), pad: int = 0, overlay: bool = False) -> Image.Image:
    """Smooth random grey texture (unrelated across seeds), optionally padded right/bottom with black or with a
    saturated red box drawn on it."""
    rng = np.random.default_rng(seed)
    w, h = size
    a = np.clip(40 + 180 * zoom(rng.random((h // 8 + 1, w // 8 + 1)), 8, order=3)[:h, :w], 0, 255).astype(np.uint8)
    im = Image.fromarray(a).convert("RGB")
    if overlay:
        ImageDraw.Draw(im).rectangle([10, 10, 60, 50], outline=(255, 0, 0), width=2)
    if pad:
        canvas = Image.new("RGB", (w + pad, h + pad))
        canvas.paste(im, (0, 0))
        im = canvas
    return im


def _frames(ref: Path, per: int = 2) -> dict[str, Image.Image]:
    out = {}
    for k, obj in enumerate(S.OBJECTIVES):
        for n in range(1, per + 1):
            name = f"arcade/{obj}/test/images/{n}.png"
            im = texture(10 * k + n, pad=24 if (k, n) == (0, 2) else 0, overlay=(k, n) == (1, 2))
            (ref / name).parent.mkdir(parents=True, exist_ok=True)
            im.save(ref / name)
            out[name] = im
    return out


def test_images_kind_keys_frames_by_their_path(tmp_path):
    ref = tmp_path / "ref"
    frames = _frames(ref)
    (ref / F.STATE).write_text("{}")                                             # not an image: never hashed
    (ref / "arcade" / "syntax" / "test" / "annotations").mkdir(parents=True)
    (ref / "arcade" / "syntax" / "test" / "annotations" / "test.json").write_text("{}")
    before = dict(B.TEST_SPLIT_SETS)
    spec = ("images", "arcade_syntax", str(ref), F.FRAME_GLOB)
    res = B.build_test_split_spec("toy_arcade", spec, scratch_root=tmp_path / "s", out_dir=tmp_path / "out", workers=2)
    assert B.TEST_SPLIT_SETS == before and "toy_arcade" not in B.TEST_SPLIT_SETS   # staging never registers a set
    assert res["images"] == 4 and res["files"] == 4 and res["unreadable"] == 0
    idx = RefIndex.load([tmp_path / "out" / "toy_arcade.npz"])
    assert set(idx.ref_id.tolist()) == {B._opaque("toy_arcade", n) for n in frames}
    # plain frames: raw, depad + 7 dihedral rows of raw; the padded frame adds 7 depad rows; the overlay frame adds
    # nooverlay, depad_nooverlay and the 7 dihedral rows of depad_nooverlay
    assert len(idx) == res["rows"] == 9 + 16 + 9 + 18
    # keyed by name only (no root), equal names in the two objective folders collide: the second copy is skipped
    rows, st = B.hash_files("toy_arcade", sorted(ref.glob(F.FRAME_GLOB)), workers=1)
    assert st["images"] == 2
    with pytest.raises(FileNotFoundError, match="receive"):
        B.build_test_split_spec("toy_arcade", ("images", "arcade_syntax", str(tmp_path / "none"), F.FRAME_GLOB),
                                out_dir=tmp_path / "out", workers=1)


def test_staged_set_checks_and_rehash(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "PER_FOLDER", 2)
    ref, out = tmp_path / "ref", tmp_path / "out"
    _frames(ref)
    res = B.build_test_split_spec(S.SET_NAME, ("images", "arcade_syntax", str(ref), F.FRAME_GLOB), out_dir=out, workers=1)
    npz = out / f"{S.SET_NAME}.npz"
    got = S.check_npz(npz)
    assert got["images"] == 4 and got["per_objective"] == {"syntax": 2, "stenosis": 2} and got["rows"] == res["rows"]
    assert got["images_by_variant_pattern"] == {"no_crop": 2, "depad_crop": 1, "no_crop+overlay": 1}
    assert got["variant_rows"]["raw"] == 4 and all(got["variant_rows"][f"raw@{op}"] == 4 for op in DIHEDRAL)
    assert S.rehash_check(npz, ref) == {"frames_rehashed": 4, "rows_equal": True}
    z = dict(np.load(npz, allow_pickle=False))
    drop = (z["variant"] == "raw@r90") & (z["ref_id"] == z["ref_id"][0])         # one missing dihedral row
    bad = tmp_path / "bad" / "arcade_test.npz"
    bad.parent.mkdir()
    np.savez_compressed(bad, **{k: v[~drop] for k, v in z.items()})
    with pytest.raises(ValueError, match="missing"):
        S.check_npz(bad)
    other = {k: v.copy() for k, v in z.items()}
    other["ref_set"] = np.array(["gmai_test"] * len(other["ref_set"]))
    np.savez_compressed(bad, **other)
    with pytest.raises(ValueError, match="ref_set"):
        S.check_npz(bad)
    monkeypatch.setattr(S, "PER_FOLDER", 3)                                         # 6 ids expected, 4 present
    with pytest.raises(ValueError, match="missing"):
        S.check_npz(npz)


def test_build_refuses_the_live_reference_dir():
    with pytest.raises(SystemExit, match="staging only"):
        S.build(B.OUT_DIR)


def test_entry_code_is_the_staged_spec():
    assert eval("{" + S.ENTRY_CODE + "}") == {S.SET_NAME: S.SPEC}                   # noqa: S307 (our own literal)
    assert S.STAGING != B.OUT_DIR and S.SET_NAME not in B.REFERENCE_SETS


def test_score_agrees_with_deduper_and_attributes_objectives(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "PER_FOLDER", 2)
    ref, out = tmp_path / "ref", tmp_path / "out"
    frames = _frames(ref)
    B.build_test_split_spec(S.SET_NAME, ("images", "arcade_syntax", str(ref), F.FRAME_GLOB), out_dir=out, workers=1)
    index = RefIndex.load([out / f"{S.SET_NAME}.npz"])
    cand = tmp_path / "cand"
    cand.mkdir()
    rng = np.random.default_rng(0)
    a = np.asarray(frames["arcade/syntax/test/images/1.png"].convert("L")).astype(np.float32)
    Image.fromarray(np.clip(a + rng.normal(0, 2, a.shape), 0, 255).astype(np.uint8)).save(cand / "copy.png")   # re-export
    frames["arcade/stenosis/test/images/1.png"].transpose(Image.Transpose.ROTATE_90).save(cand / "rot.png")     # rotated
    texture(999).save(cand / "other.png")
    texture(998).save(cand / "other2.png")
    recs = [{"dataset_id": "arcade_stenosis", "group": g, "image": str(cand / f)}
            for f, g in (("copy.png", "g1"), ("rot.png", "g2"), ("other.png", "g2"), ("other2.png", "g3"))]
    got = S.score(index, recs, workers=1)
    assert got["image_hits"] == 2 and got["groups_dropped"] == 2 and got["records_dropped"] == 3
    assert got["hits_by_reference_objective"] == {"syntax": 1, "stenosis": 1}
    assert got["hits_on_rotation_flip_rows_only"] == 1 and got["records_kept"] == 1
    assert got["test_frames_with_a_copy_below_0.025"]["stenosis"] == 1     # the rotated copy is exact
    assert sum(got["hits_by_best_distance"].values()) == 2
    assert sum(got["nearest_distance"].values()) == 4 and got["nearest_distance_min"] == 0.0
    assert got["nearest_distance"].get("0.000-0.025", 0) >= 1                # the rotated copy (and the re-export)


def _control_raw(group: Path) -> None:
    """Synthetic arcade folders: stenosis/train 1 re-exports syntax/val 1, syntax/train 2 re-exports stenosis/val 2."""
    rng = np.random.default_rng(3)

    def save(rel: str, im: Image.Image) -> None:
        (group / rel).parent.mkdir(parents=True, exist_ok=True)
        im.save(group / rel)

    val = {(o, n): texture(100 + 10 * k + n) for k, o in enumerate(S.OBJECTIVES) for n in (1, 2)}
    for (o, n), im in val.items():
        save(f"arcade/{o}/val/images/{n}.png", im)
    noisy = lambda im: Image.fromarray(np.clip(np.asarray(im.convert("L")).astype(np.float32)    # noqa: E731
                                               + rng.normal(0, 2, im.size[::-1]), 0, 255).astype(np.uint8))
    save("arcade/stenosis/train/images/1.png", noisy(val[("syntax", 1)]))
    save("arcade/stenosis/train/images/2.png", texture(201))
    save("arcade/syntax/train/images/1.png", texture(202))
    save("arcade/syntax/train/images/2.png", noisy(val[("stenosis", 2)]))


def test_control_finds_the_known_cross_objective_copies(tmp_path, monkeypatch):
    group = tmp_path / "raw" / "arcade"
    _control_raw(group)
    monkeypatch.setattr(F, "GROUP_DIR", group)
    monkeypatch.setattr(S, "RAW_ARCADE", group / "arcade")
    monkeypatch.setattr(B, "SCRATCH", tmp_path / "scratch")
    got = S.control(workers=1)
    a, b = got["stenosis/train vs syntax/val"], got["syntax/train vs stenosis/val"]
    assert a["reference_images"] == b["reference_images"] == 2
    assert a["image_hits"] == b["image_hits"] == 1 and a["records"] == b["records"] == 2
    assert a["hits_by_reference_objective"] == {"syntax": 1} and b["hits_by_reference_objective"] == {"stenosis": 1}
    assert not list((tmp_path / "scratch").iterdir())                            # the pseudo sets are removed


def test_sample_draws_from_every_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "PER_FOLDER", 2)
    ref, out = tmp_path / "ref", tmp_path / "out"
    frames = _frames(ref)
    B.build_test_split_spec(S.SET_NAME, ("images", "arcade_syntax", str(ref), F.FRAME_GLOB), out_dir=out, workers=1)
    croot = tmp_path / "compact"
    for name, ims in (("ds_a", [frames["arcade/syntax/test/images/1.png"], texture(301), texture(302)]),
                      ("ds_b", [texture(303)]), ("ds_c.building", [texture(304)])):
        (croot / name / "images").mkdir(parents=True)
        (croot / name / "manifest.json").write_text("{}")
        lines = []
        for k, im in enumerate(ims):
            im.save(croot / name / "images" / f"{k}.png")
            lines.append(json.dumps({"image": f"images/{k}.png", "group": f"g{k}"}))
        (croot / name / "records.jsonl").write_text("\n".join(lines) + "\n")
    monkeypatch.setenv("MMBU_COMPACT_ROOT", str(croot))
    got = S.sample(out / f"{S.SET_NAME}.npz", per=2, workers=1)
    assert got["caches"] == 2 and got["sampled_records"] == 3                     # 2 of ds_a, 1 of ds_b; no .building
    full = S.sample(out / f"{S.SET_NAME}.npz", per=5, workers=1)
    assert full["sampled_records"] == 4 and full["image_hits"] == 1 and full["hits_by_dataset"] == {"ds_a": 1}


def test_summary_records_check_and_overlap_counts(tmp_path):
    (tmp_path / "arcade_test.json").write_text(json.dumps({"set": "arcade_test", "rows": 9}))
    one = {"records": 3, "image_hits": 1, "records_dropped": 2, "groups_dropped": 1}
    res = {"frames": {"syntax/train": one}, "arcade_cache": {"arcade_syntax": {"records": 3, "train": one}},
           "cadica_cache": {"cadica_stenosis_grade": {"records": 3, "holdout": one}}}
    S.record(tmp_path, "overlap", {"counts": S.overlap_counts(res)})
    got = json.loads((tmp_path / "arcade_test.json").read_text())
    assert got["rows"] == 9 and set(got["overlap"]["counts"]) == {"frames syntax/train", "arcade_syntax train",
                                                                    "cadica_stenosis_grade holdout"}
    assert got["overlap"]["counts"]["arcade_syntax train"] == {"records": 3, "image_hits": 1, "records_dropped": 2}


def test_staged_or_installed_arcade_test_holds_hashes_only():
    """Once staged (or installed), arcade_test holds hashes, opaque ids and variant names of exactly the 600 test frames
    (no file names, no pixels), with every reference variant."""
    for npz in (B.OUT_DIR / "arcade_test.npz", S.STAGING / "arcade_test.npz"):
        if npz.exists():
            break
    else:
        pytest.skip("arcade_test.npz not staged yet")
    got = S.check_npz(npz)
    assert got["images"] == 600 and got["per_objective"] == {"syntax": 300, "stenosis": 300}
    z = np.load(npz, allow_pickle=False)
    assert all(len(r) == 16 and "png" not in r for r in z["ref_id"].tolist())
