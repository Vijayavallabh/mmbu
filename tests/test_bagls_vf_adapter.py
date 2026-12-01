"""BAGLS-VF (bagls_vf): the member-review rules (training images and masks kept, test material stopped), the BAGLS link
(every frame a BAGLS training frame of the video its name gives, frame counts per video as in BAGLS), colour snapping, the
glottis-closed / sliver / missing-fold rules, groups merged as in bagls_glottis and the train / holdout side taken under
the bagls namespace (checked against a bagls_glottis cache), and the guards, on a synthetic release; the registry entry,
its ledger row and the committed BAGLS frame map. Real-data tests (skipped without the cache) check counts and that every
video's group and side equal bagls_glottis's."""
import copy
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image, ImageDraw

from data_engine.adapters.core import AdapterError, Context, compact_root, iter_dataset
from data_engine.adapters.custom import bagls_vf as m
from data_engine.download import _excluded, _extract_cfg
from data_engine.registry.ledger import DATASETS, assert_dataset_approved, load_ledger, terms_hash

ENTRY = yaml.safe_load((DATASETS / "bagls_vf.yaml").read_text())
MAP = Path(m.DATA_ENGINE) / ENTRY["adapter_args"]["video_map"]
S = 32
VIDEOS = {86: [0, 1, 2], 399: [3, 4, 5], 7: [6, 7, 8]}          # synthetic BAGLS: video -> training frame numbers


def test_member_rules():
    cfg = _extract_cfg("bagls_vf")
    assert cfg["manual_reviewed"] is True
    for n in ("BAGLS-VF_train/BAGLS_image/ID0_100_img_old_55411.png", "BAGLS-VF_train/BAGLS_mask/mask_ID0_1_img_old_8.png"):
        assert not _excluded(n, cfg["exclude"]), n
    for n in ("BAGLS-VF_test.zip", "BAGLS-VF_test/BAGLS_image/ID27_1_img_old_0.png", "test/x.png",
              "__MACOSX/BAGLS-VF_train/._x.png", "BAGLS-VF_train/.DS_Store"):
        assert _excluded(n, cfg["exclude"]), n


def _mask(glottis: int, sliver=False, no_left=False, odd=False, rgba=False) -> Image.Image:
    im = Image.new("RGBA" if rgba else "RGB", (S, S), (0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rectangle([4, 4, 13, 27], fill=(0, 255, 0))                           # G: right vocal fold, image left
    if not no_left:
        d.rectangle([18, 4, 27, 27], fill=(0, 0, 255))                      # B: left vocal fold, image right
    if sliver:
        d.point([(15, 10)], fill=(255, 0, 0))
    elif glottis:
        d.rectangle([14, 6, 14 + glottis, 25], fill=(250, 10, 0))           # near-red: snaps to red
    if odd:
        d.point([(1, 1), (2, 1)], fill=(200, 200, 200))                     # off-palette (> color_tol from all four): background
    return im


def make_raw(tmp: Path) -> tuple[Path, Path]:
    raw = tmp / "bagls_vf"
    img, msk = raw / "BAGLS-VF_train" / "BAGLS_image", raw / "BAGLS-VF_train" / "BAGLS_mask"
    img.mkdir(parents=True)
    msk.mkdir(parents=True)
    rng = np.random.default_rng(1)
    for v, frames in VIDEOS.items():
        for k, n in enumerate(frames, 1):
            name = f"ID{v}_{k}_img_old_{n}.png"
            Image.fromarray(rng.integers(0, 256, (S, S, 3), dtype=np.uint8)).save(img / name)
            _mask(glottis=k - 1, sliver=(n == 4), no_left=(n == 7), odd=(n == 2), rgba=(n == 8)).save(msk / f"mask_{name}")
    vmap = tmp / "map.json"
    vmap.write_text(json.dumps({"video_of_frame": [v for v, fr in sorted(VIDEOS.items(), key=lambda t: t[1])
                                                   for _ in fr]}))
    return raw, vmap


def _entry(vmap: Path, **over) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({"expected_frames": 9, "video_map": str(vmap), "min_area": 4, "max_per_video": 2,
                              "workers": 2, "holdout_frac": 0.5, **over})
    return e


def test_synthetic_records_link_groups_and_sides(tmp_path, monkeypatch):
    monkeypatch.setenv("MMBU_COMPACT_ROOT", str(tmp_path / "compact"))
    raw, vmap = make_raw(tmp_path)
    st = Counter()
    recs = list(iter_dataset(_entry(vmap), raw, tmp_path / "work", st, source="raw"))
    assert st["bagls_glottis_cache_missing"] == 1 and st["skip:glottis_below_min_area"] == 1
    assert st["skip:vocal_fold_below_min_area"] == 1 and st["odd_mask_px"] == 2 and st["groups"] == 2
    assert {r["group"] for r in recs} == {"video86", "video7"}               # 399 merged into 86
    side = Context({"id": "bagls"}, raw, raw, {"holdout_frac": 0.5})
    for r in recs:
        assert r["split"] == side.assign(r["group"]) and r["official_split"] == "train"
        lab = np.asarray(Image.open(r["mask"]))
        assert set(np.unique(lab).tolist()) <= {0, 1, 2, 3} and lab[1, 1] == 0
        assert set(r["mask_values"].values()) == set(r["labels"])
        assert {"right vocal fold", "left vocal fold"} <= set(r["labels"])
        assert r["boxes"][r["box_labels"].index("right vocal fold")][0] < r["boxes"][r["box_labels"].index("left vocal fold")][0]
    assert all(r["frame"] not in (4, 7) for r in recs)                     # sliver and missing fold never kept
    assert any(r["glottal_area_px"] == 0 and "glottal area" not in r["labels"] for r in recs)


def test_sides_checked_against_bagls_glottis_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("MMBU_COMPACT_ROOT", str(tmp_path / "compact"))
    raw, vmap = make_raw(tmp_path)
    side = Context({"id": "bagls"}, raw, raw, {"holdout_frac": 0.5})
    cache = tmp_path / "compact" / "bagls_glottis"
    cache.mkdir(parents=True)
    good = {86: "video86", 399: "video86", 7: "video7"}
    rows = [{"video_id": v, "group": g, "split": side.assign(g)} for v, g in good.items()]
    (cache / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    st = Counter()
    list(iter_dataset(_entry(vmap), raw, tmp_path / "work", st, source="raw"))
    assert st["bagls_glottis_videos_checked"] == 3
    rows[1]["group"] = "video399"                                           # bagls_glottis would not have merged them
    (cache / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(AdapterError, match="differ from bagls_glottis"):
        list(iter_dataset(_entry(vmap), raw, tmp_path / "work", source="raw"))


def test_bagls_link_guards(tmp_path):
    raw, vmap = make_raw(tmp_path)
    img = raw / "BAGLS-VF_train" / "BAGLS_image"
    msk = raw / "BAGLS-VF_train" / "BAGLS_mask"
    names = sorted(p.name for p in img.iterdir())
    v = json.loads(vmap.read_text())["video_of_frame"]
    with pytest.raises(AdapterError, match="belongs to video"):
        m.check_bagls_link([n.replace("ID7_1", "ID86_9") for n in names], v)
    with pytest.raises(AdapterError, match="not a BAGLS training frame"):
        m.check_bagls_link(names + ["ID7_4_img_old_9.png"], v)
    with pytest.raises(AdapterError, match="appears twice"):
        m.check_bagls_link(names + ["ID7_4_img_old_8.png"], v)
    with pytest.raises(AdapterError, match="frame counts"):
        m.check_bagls_link([n for n in names if "old_8." not in n], v)
    (msk / f"mask_{names[0]}").unlink()
    with pytest.raises(AdapterError, match="masks differ"):
        list(iter_dataset(_entry(vmap), raw, tmp_path / "work", source="raw"))


@pytest.mark.parametrize("where", ["BAGLS-VF_test", "_downloads/BAGLS-VF_test.zip", "extra_folder"])
def test_test_material_and_extra_entries_raise(tmp_path, where):
    raw, vmap = make_raw(tmp_path)
    (raw / where).mkdir(parents=True)
    with pytest.raises(AdapterError):
        list(iter_dataset(_entry(vmap), raw, tmp_path / "work", source="raw"))


def test_registry_entry_ledger_and_frame_map():
    a = ENTRY["adapter_args"]
    assert ENTRY["adapter"] == "custom" and a["root"] == "BAGLS-VF_train" and a["expected_frames"] == 55750
    assert a["mask_values"] == {"1": "glottal area", "2": "right vocal fold", "3": "left vocal fold"}
    assert set(a["mask_values"].values()) == {lab["native"] for lab in ENTRY["labels"]}
    glottis = yaml.safe_load((DATASETS / "bagls_glottis.yaml").read_text())["adapter_args"]
    assert a["holdout_namespace"] == "bagls" and a["holdout_frac"] == glottis["holdout_frac"]
    assert a["group_merge"] == {"video399": "video86"} and "86 and 399" in glottis["status"]
    assert "BAGLS-VF_test.zip" in a["never_open"]
    doc = json.loads(MAP.read_text())
    assert doc["frames"] == len(doc["video_of_frame"]) == 55750 and doc["videos"] == 570
    assert Counter(Counter(doc["video_of_frame"]).values()) == Counter({100: 545, 50: 25})
    row = load_ledger()["bagls_vf"]
    assert row["terms_hash"] == terms_hash(ENTRY) and row["status"] in ("pending", "approved")
    if row["status"] == "approved":                      # a person's stamp (tools/stamp_ledger_rows.py)
        assert_dataset_approved("bagls_vf")
    else:                                                # awaiting it: no approval column is filled
        assert not row["approved_by"] and not row["approved_date"]


@pytest.mark.skipif(not (compact_root() / "bagls_vf" / "records.jsonl").exists(), reason="no compact cache")
def test_real_cache_counts_and_bagls_sides():
    recs = [json.loads(x) for x in (compact_root() / "bagls_vf" / "records.jsonl").read_text().splitlines()]
    assert len(recs) == 5700 and len({r["video_id"] for r in recs}) == 570 and len({r["group"] for r in recs}) == 569
    ref_path = compact_root() / "bagls_glottis" / "records.jsonl"
    if ref_path.exists():
        ref = {}
        for line in ref_path.read_text().splitlines():
            r = json.loads(line)
            ref[r["video_id"]] = (r["group"], r["split"])
        assert all(ref[r["video_id"]] == (r["group"], r["split"]) for r in recs)
