"""The crop-tolerant check of Lizard's kept regions (registry lizard training_hold; needs_human item 3, option (b)):
region reconstruction from release patches, the calibration grouping, the reference-hash builder's crop-match mode
(refused before any download without the section 4 approval line; otherwise hash to hash, training-side output only,
raw files deleted) and the drop list for the registry's training_exclude. Synthetic textures only."""
import base64
import io
import json
import re
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError
from data_engine.adapters.custom import lizard as L
from data_engine.decontam import crop_match as cm
from data_engine.decontam import lizard_crop_check as C
from tests.test_crop_match import BIG, REGION, X0, Y0, jpeg, texture

REPO = Path(__file__).resolve().parents[1]


# ---- regions --------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("h,w", [(700, 600), (635, 760), (300, 1100), (256, 900)])
def test_reconstruct_region_rebuilds_the_release_layout_exactly(h, w):
    region = np.random.default_rng(h * w).integers(0, 256, (h, w, 3), dtype=np.uint8)
    patches = np.stack([region[r:r + 256, c:c + 256] for r, c in L.patch_layout(h, w)])
    got, verified = L.reconstruct_region(patches)
    assert got.shape == (h, w, 3) and np.array_equal(got, region) and verified > 0


def test_reconstruct_region_refuses_a_layout_no_overlap_pins():
    region = np.random.default_rng(1).integers(0, 256, (512, 768, 3), dtype=np.uint8)    # sides multiples of 256
    patches = np.stack([region[r:r + 256, c:c + 256] for r, c in L.patch_layout(512, 768)])
    with pytest.raises(AdapterError, match="not pinned"):
        L.reconstruct_region(patches)


def test_calibration_puts_every_region_in_exactly_one_mosaic():
    names = [f"dpath_{k}" for k in range(1, 70)]
    specs = C.calibration_specs(names)
    one = [s for s in specs if s["kind"] == "mosaic" and s["scale"] == 1.0 and not s["outline"] and not s.get("degrade")]
    members = [n for s in one for n in s["group"]]
    assert sorted(members) == sorted(names) and len(members) == len(set(members))
    assert {len(s["group"]) for s in one} <= {C.MOSAIC_SIZE, C.MOSAIC_SIZE + 1, C.MOSAIC_SIZE + 2, C.MOSAIC_SIZE + 3}
    assert sum(s["kind"] == "tile" for s in specs) == len(names) * len(C.TILE_FRACS) * len(C.TILE_SCALES)


# ---- the builder's crop-match mode ------------------------------------------------------------------------------------
APPROVAL = ("Added 2026-12-01 (user approval): a crop-tolerant check of Lizard's kept source regions against a "
            "reference set's images, local perceptual hashes only.")
OTHER = ("Added 2026-11-28 (user approval): the official validation and test images of another dataset, hashed, "
         "then deleted, with a crop-tolerant check.")                  # a real-looking approval of ANOTHER check


def _query(tmp_path: Path) -> Path:
    feats = {"dpath_1": cm.features(REGION, max_side=None, suppress=False, upsample_below=None),
             "dpath_2": cm.features(texture(500, 600, 7), max_side=None, suppress=False, upsample_below=None)}
    path = tmp_path / "query.npz"
    C.save_query(feats, path)
    return path


def _b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def test_crop_match_mode_refuses_before_any_download_without_the_section4_approval(tmp_path, monkeypatch):
    from data_engine.decontam import build_reference_hashes as BR
    from data_engine.guard import ComplianceError
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda *a, **k: pytest.fail("downloaded before approval"))
    comp = tmp_path / "compliance.md"
    comp.write_text("# C\n## 4. Splits\n- " + OTHER + "\n## 5. Licenses\n- " + APPROVAL + "\n")   # ours in section 5 only
    monkeypatch.setattr(BR, "COMPLIANCE", comp)
    query = _query(tmp_path)
    for quote in (None, "", "crop-tolerant check", APPROVAL, APPROVAL.replace("user approval", "coordinator")):
        with pytest.raises(ComplianceError, match="nothing was downloaded"):
            BR.crop_match_hf("gmai_test", tmp_path / "missing.npz", quote, scratch_root=tmp_path / "s")
    with pytest.raises(ComplianceError, match="lizard"):      # a section 4 approval of another check never unlocks it
        BR.crop_match_hf("gmai_test", query, OTHER, scratch_root=tmp_path / "s")
    assert not (tmp_path / "s").exists()


@pytest.mark.parametrize("workers", [1, 2])
def test_crop_match_mode_matches_hash_to_hash_and_keeps_only_training_side_results(tmp_path, monkeypatch, workers):
    from data_engine.decontam import build_reference_hashes as BR
    monkeypatch.setenv("MMBU_LOG_DIR", str(tmp_path / "logs"))
    comp = tmp_path / "compliance.md"
    cut = APPROVAL.rindex(" ", 0, 70)
    comp.write_text("# C\n## 4. Splits\n- " + APPROVAL[:cut] + "\n  " + APPROVAL[cut + 1:] + "\n## 5. Licenses\n")  # wrapped
    monkeypatch.setattr(BR, "COMPLIANCE", comp)
    query = _query(tmp_path)
    g = 0.2
    shown = jpeg(BIG.resize((round(BIG.width * g), round(BIG.height * g)), Image.LANCZOS))   # dpath_1 inside, downscaled
    unrelated = jpeg(texture(400, 500, 9))
    junk = base64.b64encode(b"\x89PNG" + bytes(200)).decode()                                  # not an image

    def fake_snapshot(repo, repo_type, allow_patterns, local_dir, cache_dir):
        d = Path(local_dir)
        d.mkdir(parents=True)
        rows = [f"0\tq\t{_b64(shown)}", f"1\tq\t{_b64(unrelated)}", "2\tq\t0", f"3\tq\t{junk}"]
        (d / "bench_TEST.tsv").write_text("index\tquestion\timage\n" + "\n".join(rows) + "\n")
        Path(cache_dir).mkdir(parents=True)
        return str(d)

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot)
    res = BR.crop_match_hf("gmai_test", query, APPROVAL, scratch_root=tmp_path / "scratch", workers=workers)
    assert res["matched"] == ["dpath_1"] and res["images"] == 2 and res["unreadable"] == 1 and res["files"] == 1
    assert res["unprocessable"] == 0
    assert res["best_score"]["dpath_1"] >= cm.MIN_INLIERS > res["best_score"]["dpath_2"]
    assert res["images_matched"] == {"dpath_1": 1} and res["cutoff"] == cm.MIN_INLIERS
    assert not (tmp_path / "scratch" / "refcrop_gmai_test").exists()                          # raw files deleted
    assert set(res) == {"set", "repo", "date", "entry", "query_sha256", "cutoff", "constants", "files", "images",
                        "unreadable", "unprocessable", "best_score", "images_matched", "matched"}   # nothing benchmark-side
    assert res["entry"] == "lizard"
    assert "reference_access" in {p.stem for p in (tmp_path / "logs").iterdir()}             # the guard logged it


def test_crop_match_mode_refuses_query_features_of_other_constants(tmp_path, monkeypatch):
    from data_engine.decontam import build_reference_hashes as BR
    comp = tmp_path / "compliance.md"
    comp.write_text("## 4. Splits\n- " + APPROVAL + "\n## 5. Licenses\n")
    monkeypatch.setattr(BR, "COMPLIANCE", comp)
    query = _query(tmp_path)
    monkeypatch.setattr(cm, "HASH_T", cm.HASH_T + 1)
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda *a, **k: pytest.fail("downloaded"))
    with pytest.raises(ValueError, match="other crop_match constants"):
        BR.crop_match_hf("gmai_test", query, APPROVAL, scratch_root=tmp_path / "s", workers=1)


# ---- drop list --------------------------------------------------------------------------------------------------------
def test_apply_merges_the_results_into_a_training_exclude_list(tmp_path, monkeypatch):
    from data_engine import build_shards as BS
    query = _query(tmp_path)
    monkeypatch.setattr(C, "QUERY_NPZ", query)
    sha = C.hashlib_file(query)
    base = {"entry": "lizard", "query_sha256": sha, "cutoff": cm.MIN_INLIERS, "files": 1, "unreadable": 0}
    r1 = {**base, "set": "gmai_val", "images": 10, "best_score": {"dpath_1": 40, "dpath_2": 0}, "matched": ["dpath_1"]}
    r2 = {**base, "set": "gmai_test", "images": 30, "best_score": {"dpath_1": 2, "dpath_2": 3}, "matched": []}
    paths = []
    for k, r in enumerate((r1, r2)):
        paths.append(tmp_path / f"r{k}.json")
        paths[-1].write_text(json.dumps(r))
    out = tmp_path / "lizard_crop_drop.json"
    doc = C.apply(paths, drop_list=out)
    assert doc["ids"] == ["dpath_1"] and doc["regions_checked"] == 2 and doc["cutoff"] == cm.MIN_INLIERS
    assert doc["per_set"] == {"gmai_val": {"images": 10, "unreadable": 0, "regions_matched": 1},
                              "gmai_test": {"images": 30, "unreadable": 0, "regions_matched": 0}}
    assert re.findall(doc["pattern"], "dpath_1 dpath_12-0003 xdpath_3 dpath_123") == ["dpath_1", "dpath_12", "dpath_123"]
    assert re.findall(doc["pattern"], "a/dpath_1-0007_16_32_96_96.jpg") == ["dpath_1"]
    monkeypatch.setattr(BS, "FETCH_LISTS", tmp_path)                    # build_shards' exclusion with this list
    entry = {"id": "lizard", "training_exclude": {"ids_file": out.name, "pattern": doc["pattern"], "since": "2026-12-01",
                                                  "reason": "crop-tolerant check"}}
    recs = [{"group": g, "relpath": f"{g}-0000", "image_source": ""} for g in ("dpath_1", "dpath_1", "dpath_12")]
    assert [r["group"] for r in BS.apply_exclusions(entry, recs)] == ["dpath_12"]
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({**r1, "query_sha256": "0" * 64}))
    with pytest.raises(SystemExit, match="another query file"):
        C.apply([bad], drop_list=out)
    bad.write_text(json.dumps({**r1, "unprocessable": 2}))
    with pytest.raises(SystemExit, match="incomplete"):
        C.apply([bad], drop_list=out)
    bad.write_text(json.dumps({**r1, "entry": "another_entry"}))
    with pytest.raises(SystemExit, match="not lizard"):
        C.apply([bad], drop_list=out)


# ---- registry state -----------------------------------------------------------------------------------------------------
def test_registry_holds_lizard_until_the_drop_list_is_in_place():
    """The training_hold stays until the check has run: then DROP_LIST exists and the entry's training_exclude names it."""
    e = yaml.safe_load((REPO / "data_engine/registry/datasets/lizard.yaml").read_text())
    if C.DROP_LIST.exists():
        te = e["training_exclude"]
        assert te["ids_file"] == C.DROP_LIST.name and te["pattern"] == C.TRAINING_EXCLUDE_PATTERN
    else:
        assert e.get("training_hold") and "training_exclude" not in e
