"""Staging of the reference set tang2019_test (data_engine/decontam/stage_tang2019_test.py; docs/compliance.md section 4,
user approval 2026-12-06): the build only from the whole registered set of received hold-out tiles, the hash-only npz
checks and the exact re-hash, attribution of hits to hold-out WSIs with build_shards' rule, what build_shards keeps with
this set alone, the summary records and the TEST_SPLIT_SETS entry, on synthetic tiles."""
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scipy.ndimage import zoom

import data_engine.decontam.build_reference_hashes as B
from data_engine.decontam import stage_tang2019_test as S
from data_engine.decontam.hashing import DIHEDRAL
from data_engine.decontam.index import Deduper, RefIndex
from data_engine.fetch_lists import tang2019_test_reference as F
from data_engine.registry.ledger import load_entries

W1, W2 = "NA4053-02_AB", "NA4133_2_AB"                 # two of the hold-out WSIs (tang2019_test_reference.HOLDOUT_TILES)


def texture(seed: int, size=(128, 128)) -> Image.Image:
    """Smooth random colour texture (unrelated across seeds)."""
    rng = np.random.default_rng(seed)
    w, h = size
    chans = [np.clip(40 + 180 * zoom(rng.random((h // 8 + 1, w // 8 + 1)), 8, order=3)[:h, :w], 0, 255) for _ in range(3)]
    return Image.fromarray(np.stack(chans, -1).astype(np.uint8))


def _tiles(ref: Path, monkeypatch, per: dict | None = None) -> dict[str, Image.Image]:
    """Synthetic hold-out tiles below ref (tiles/hold-out/<WSI>/<WSI>_<row>_<col>.jpg_<k>.jpg), registered as the whole
    set (adapter_args.reference_test_set patched to their count and digest)."""
    per = per or {W1: 2, W2: 2}
    out, k = {}, 0
    for wsi, n in per.items():
        for i in range(n):
            name = f"tiles/hold-out/{wsi}/{wsi}_{i}_{i + 1}.jpg_{i}.jpg"
            p = ref / name
            p.parent.mkdir(parents=True, exist_ok=True)
            texture(50 + k).save(p, format="JPEG", quality=95)
            with Image.open(p) as im:
                out[name] = im.convert("RGB")
            k += 1
    names = sorted(out)
    reg = {"name": S.SET_NAME, "tiles": len(names), "names_sha256": hashlib.sha256("\n".join(names).encode()).hexdigest()}
    monkeypatch.setattr(F, "registered_set", lambda entries=None: reg)
    return out


def _spec(ref: Path) -> tuple:
    return ("images", F.ENTRY, str(ref), F.TILE_GLOB)


def _staged(tmp_path: Path, monkeypatch) -> tuple[Path, dict[str, Image.Image], Path]:
    ref, out = tmp_path / "ref", tmp_path / "out"
    tiles = _tiles(ref, monkeypatch)
    S.build(out, workers=1, ref_dir=ref, spec=_spec(ref))
    return out / f"{S.SET_NAME}.npz", tiles, ref


def test_build_checks_and_rehash(tmp_path, monkeypatch):
    npz, tiles, ref = _staged(tmp_path, monkeypatch)
    summary = json.loads((npz.parent / f"{S.SET_NAME}.json").read_text())
    assert summary["tiles"] == 4 and summary["tiles_per_wsi"] == {W1: 2, W2: 2} and summary["registry"] == [F.ENTRY]
    assert summary["per_wsi"] == {W1: 2, W2: 2} and summary["test_split_sets_entry"] == S.ENTRY_CODE
    names = S.expected_names(ref)
    assert names == sorted(tiles)
    got = S.check_npz(npz, names)
    assert got["images"] == 4 and got["variant_rows"]["raw"] == 4 and all(got["variant_rows"][f"raw@{op}"] == 4
                                                                          for op in DIHEDRAL)
    assert S.rehash_check(npz, ref, names) == {"tiles_rehashed": 4, "rows_equal": True}
    z = dict(np.load(npz, allow_pickle=False))
    assert all(len(r) == 16 and "jpg" not in r and "NA" not in r for r in z["ref_id"].tolist())   # opaque ids only
    with pytest.raises(ValueError, match="missing"):
        S.check_npz(npz, names + [f"tiles/hold-out/{W2}/{W2}_9_9.jpg_9.jpg"])
    (ref / names[0]).unlink()
    with pytest.raises(ValueError, match="on disk"):
        S.rehash_check(npz, ref, names)


def test_check_and_rehash_read_each_npz_array_once(tmp_path, monkeypatch):
    """staging.load_npz (2026-12-10): check_npz and rehash_check read every array of the staged npz once, not once per
    image (an NpzFile inflates a member on every access, which took hours on the 10,873 real tiles); same results."""
    npz, tiles, ref = _staged(tmp_path, monkeypatch)
    names = S.expected_names(ref)
    with np.load(npz, allow_pickle=False) as f:
        npz_type = type(f)
    real, reads = npz_type.__getitem__, Counter()

    def counting(self, key):
        reads[key] += 1
        return real(self, key)

    monkeypatch.setattr(npz_type, "__getitem__", counting)
    assert S.check_npz(npz, names)["images"] == 4
    assert sorted(reads) == ["dh", "lh", "ph", "ref_id", "ref_set", "variant"] and set(reads.values()) == {1}
    reads.clear()
    assert S.rehash_check(npz, ref, names) == {"tiles_rehashed": 4, "rows_equal": True}
    assert reads and set(reads.values()) == {1}


def test_build_refuses_an_incomplete_set_and_the_live_dir(tmp_path, monkeypatch):
    ref = tmp_path / "ref"
    tiles = _tiles(ref, monkeypatch)
    (ref / sorted(tiles)[-1]).unlink()                                      # one registered tile missing
    with pytest.raises(SystemExit, match="receive them first"):
        S.build(tmp_path / "out", workers=1, ref_dir=ref, spec=_spec(ref))
    assert not (tmp_path / "out").exists()
    _tiles(ref, monkeypatch)
    with pytest.raises(SystemExit, match="staging only"):
        S.build(B.OUT_DIR, workers=1, ref_dir=ref, spec=_spec(ref))


def test_expected_names_fall_back_to_the_listing_after_deletion(tmp_path, monkeypatch):
    ref = tmp_path / "ref"
    tiles = _tiles(ref, monkeypatch)
    assert S.expected_names(ref, listing=lambda: pytest.fail("the listing was read")) == sorted(tiles)
    for name in tiles:
        (ref / name).unlink()
    assert S.expected_names(ref, listing=lambda: {"tiles": sorted(tiles)}) == sorted(tiles)


def _candidates(tmp_path: Path, tiles: dict[str, Image.Image]) -> list[dict]:
    """A re-encoded copy of a W2 tile and a rotated copy of a W1 tile in one Wong-like WSI group, and two unrelated
    tiles in another group."""
    cand = tmp_path / "cand"
    cand.mkdir()
    names = sorted(tiles)
    tiles[names[2]].save(cand / "copy.jpg", format="JPEG", quality=80)
    tiles[names[0]].transpose(Image.Transpose.ROTATE_90).save(cand / "rot.jpg", format="JPEG", quality=95)
    texture(999).save(cand / "other.jpg", format="JPEG", quality=95)
    texture(998).save(cand / "other2.jpg", format="JPEG", quality=95)
    group = {"copy.jpg": "wsi_A", "rot.jpg": "wsi_A", "other.jpg": "wsi_B", "other2.jpg": "wsi_B"}
    return [{"dataset_id": "wong2022_amyloid_consensus", "group": group[f], "image": str(cand / f), "split": "train",
             "official_split": "train", "relpath": f} for f in ("copy.jpg", "rot.jpg", "other.jpg", "other2.jpg")]


def test_score_attributes_hits_to_hold_out_wsis(tmp_path, monkeypatch):
    npz, tiles, _ = _staged(tmp_path, monkeypatch)
    recs = _candidates(tmp_path, tiles)
    index = RefIndex.load([npz])
    got = S.score(index, recs, sorted(tiles), workers=1)          # staging.score raises if it disagrees with Deduper
    assert got["image_hits"] == 2 and got["groups_dropped"] == 1 and got["records_dropped"] == 2
    assert got["records_kept"] == 2 and got["hits_by_reference_wsi"] == {W1: 1, W2: 1}
    assert got["hits_on_rotation_flip_rows_only"] == 1 and sum(got["hits_by_best_distance"].values()) == 2
    assert set(got["test_tiles_with_a_copy_below_0.025"]) == {W1, W2}             # per hold-out WSI (counts only)
    assert {r["group"] for r in Deduper(index).filter(recs)} == {"wsi_B"}


def test_overlap_reads_both_caches_and_counts(tmp_path, monkeypatch):
    npz, tiles, _ = _staged(tmp_path, monkeypatch)
    recs = _candidates(tmp_path, tiles)
    holdout = [dict(r, split="holdout") for r in recs[2:]]
    caches = {F.ENTRY: (None, "no cache"), "wong2022_amyloid_consensus": (recs + holdout, "iter_dataset (compact)")}
    monkeypatch.setattr(S.G, "cache_split_records", lambda eid: caches[eid])
    res = S.overlap(npz, out=tmp_path / "log.json", workers=1, names=sorted(tiles))
    w = res["caches"]["wong2022_amyloid_consensus"]
    assert w["records"] == 6 and w["train"]["image_hits"] == 2 and w["holdout"]["image_hits"] == 0
    assert res["caches"][F.ENTRY] == {"records": 0, "read": "no cache"}
    counts = S.overlap_counts(res)
    assert counts[F.ENTRY] == {"records": 0, "read": "no cache"}
    assert counts["wong2022_amyloid_consensus train"] == {"records": 4, "image_hits": 2, "groups_dropped": 1,
                                                         "records_dropped": 2}
    assert json.loads((tmp_path / "log.json").read_text())["set"] == S.SET_NAME
    S.record(tmp_path, "overlap", {"counts": counts})
    assert json.loads((tmp_path / f"{S.SET_NAME}.json").read_text())["overlap"]["counts"] == counts


def test_training_left_uses_build_shards_path_and_this_set_only(tmp_path, monkeypatch):
    npz, tiles, _ = _staged(tmp_path, monkeypatch)
    recs = _candidates(tmp_path, tiles)
    recs.append({**recs[2], "group": "wsi_C", "official_split": "val"})          # not an official training record
    entry = copy.deepcopy(load_entries()["wong2022_amyloid_consensus"])
    entry.pop("training_hold", None)
    got = S.training_left("wong2022_amyloid_consensus", npz, workers=1, entry=entry, recs=recs)
    assert got["reference_sets"] == ["tang2019_test"] and got["training_hold"] is None
    assert got["records"] == 5 and got["train_records"] == got["after_apply_exclusions"] == 4
    assert got["image_hits"] == 2 and got["records_dropped"] == 2 and got["records_kept"] == got["groups_kept"] + 1 == 2
    excluded = [dict(r, group="wsi_NA6UCDtemporalgyri _4G8") for r in recs[2:4]]   # a training_exclude slide (NA6)
    got = S.training_left("wong2022_amyloid_consensus", npz, workers=1, entry=entry, recs=recs[:4] + excluded)
    assert got["after_apply_exclusions"] == 4 and got["training_exclude"]
    held = {**entry, "training_hold": {"since": "2026-12-05"}}
    assert S.training_left("wong2022_amyloid_consensus", npz, workers=1, entry=held, recs=recs)["training_hold"] == \
        "2026-12-05"
    other = tmp_path / "mmbu_dev.npz"
    other.write_bytes(npz.read_bytes())
    with pytest.raises(SystemExit, match="tang2019_test.npz only"):               # never another set's hashes
        S.training_left("wong2022_amyloid_consensus", other, workers=1, entry=entry, recs=recs)


def test_entry_code_is_the_staged_spec():
    ns: dict = {}
    exec("SETS = {\n" + S.ENTRY_CODE + "\n}", ns)                               # noqa: S102 (our own literal)
    assert ns["SETS"] == {S.SET_NAME: S.SPEC} and S.SPEC == F.SPEC
    assert S.STAGING != B.OUT_DIR and S.SET_NAME not in B.REFERENCE_SETS and S.SET_NAME not in B.SET_MATCH_RULES
    assert B.TEST_SPLIT_SETS.get(S.SET_NAME, S.SPEC) == S.SPEC                      # once installed: the same spec
    assert S.ENTRIES == ("tang2019_amyloid_plaques", "wong2022_amyloid_consensus")


def test_staged_or_installed_tang2019_test_holds_hashes_only():
    """Once staged (or installed), tang2019_test holds hashes, opaque ids and variant names of exactly the 10,873
    hold-out tiles (no file names, no pixels), with every reference variant, ten hold-out WSIs."""
    for npz in (B.OUT_DIR / "tang2019_test.npz", S.STAGING / "tang2019_test.npz"):
        if npz.exists():
            break
    else:
        pytest.skip("tang2019_test.npz not staged yet")
    staged = json.loads((S.STAGING / "tang2019_test.json").read_text()) if (S.STAGING / "tang2019_test.json").exists() \
        else {}
    z = np.load(npz, allow_pickle=False)
    ids = set(z["ref_id"].tolist())
    assert len(ids) == 10873 and set(z["ref_set"].tolist()) == {"tang2019_test"}
    assert all(len(r) == 16 and "jpg" not in r and "NA" not in r for r in ids)
    if staged.get("npz_sha256") and npz.parent == S.STAGING:
        assert staged["tiles"] == 10873 and staged["per_wsi"] == F.HOLDOUT_TILES
