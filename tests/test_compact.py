import json
from collections import Counter

import numpy as np
import pytest
from PIL import Image

import data_engine.adapters.core as core
from data_engine.adapters.core import RAW_RELEASED, AdapterError, iter_dataset
from data_engine.compact import build, compact_record, release_raw, report, verify
from data_engine.render import _region_mask, load_image


def _entry(labels, adapter, args, eid="toy"):
    return {"id": eid, "labels": [{"native": l, "target": l, "provenance": "x"} for l in labels],
            "split": {"use": ["train", "val"], "group_key": "image"}, "adapter": adapter, "adapter_args": args,
            "source": {"download_group": eid}}


@pytest.fixture
def croot(tmp_path, monkeypatch):
    monkeypatch.setenv("MMBU_COMPACT_ROOT", str(tmp_path / "compact"))
    return tmp_path / "compact"


def _photo(path, size):
    rng = np.random.default_rng(size[0])
    a = (rng.random((size[1], size[0], 3)) * 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a).save(path, quality=90)


def test_imagefolder_cache_formats_splits_and_staleness(tmp_path, croot):
    raw = tmp_path / "raw"
    _photo(raw / "train" / "a" / "big.jpg", (2000, 1000))                     # resized -> JPEG q95
    small = raw / "train" / "b" / "small.png"
    small.parent.mkdir(parents=True)
    Image.new("L", (40, 30), 77).save(small)                                 # copied byte-exact
    deep = (np.arange(64 * 48, dtype=np.uint16).reshape(48, 64) * 13)              # 16-bit -> windowed 8-bit L PNG
    (raw / "val" / "a").mkdir(parents=True)
    Image.fromarray(deep).save(raw / "val" / "a" / "deep.png")
    trunc = raw / "train" / "b" / "trunc.jpg"
    _photo(trunc, (300, 200))
    trunc.write_bytes(trunc.read_bytes()[:500])                              # unreadable: counted, not fatal
    (raw / "test" / "a").mkdir(parents=True)
    (raw / "test" / "a" / "t.png").write_bytes(b"official test: never read")
    e = _entry(["a", "b"], "imagefolder", {"split_from": "dir", "holdout_frac": 0.5})
    res = build(e, raw, workers=1)
    assert res["records"] == 3 and res["n_errors"] == 1
    m = json.loads((croot / "toy" / "manifest.json").read_text())
    assert m["adapter_stats"]["skipped_split:test"] == 1 and "trunc.jpg" in m["errors"][0]

    stats = Counter()
    cached = {r["relpath"]: r for r in iter_dataset(e, raw, stats=stats)}
    assert stats["compact_cache"] == 1 and stats["skipped_split:test"] == 1
    fresh = {r["relpath"]: r for r in iter_dataset(e, raw, source="raw")}
    assert {k: (r["split"], r["group"], r["labels"]) for k, r in cached.items()} == \
           {k: (r["split"], r["group"], r["labels"]) for k, r in fresh.items() if "trunc" not in k}
    big = cached["train/a/big.jpg"]
    assert big["size"] == [1280, 640] and Image.open(big["image"]).format == "JPEG"
    sm = cached["train/b/small.png"]
    assert open(sm["image"], "rb").read() == small.read_bytes()
    dp = cached["val/a/deep.png"]
    assert Image.open(dp["image"]).mode == "L"
    assert np.array_equal(np.asarray(load_image(dp["image"])), np.asarray(load_image(raw / "val" / "a" / "deep.png")))

    e2 = _entry(["a", "b"], "imagefolder", {"split_from": "dir", "holdout_frac": 0.2})   # config change -> stale
    stats = Counter()
    assert len(list(iter_dataset(e2, raw, stats=stats))) == 4 and stats["compact_cache_stale"] == 1
    with pytest.raises(AdapterError):
        list(iter_dataset(e2, raw, source="compact"))
    assert build(e, raw, workers=1)["status"] == "up to date"


def test_code_change_prefers_raw_until_raw_is_released(tmp_path, croot, monkeypatch):
    raw = tmp_path / "raw"
    _photo(raw / "a" / "x.jpg", (64, 48))
    e = _entry(["a"], "imagefolder", {})
    build(e, raw, workers=1)
    monkeypatch.setattr(core, "compact_code_hash", lambda entry: "changed")
    stats = Counter()
    recs = list(iter_dataset(e, raw, stats=stats))
    assert stats["compact_cache_code_changed_used_raw"] == 1 and recs[0]["image"].startswith(str(raw))
    (raw / RAW_RELEASED).write_text("released")
    stats = Counter()
    recs = list(iter_dataset(e, raw, stats=stats))
    assert stats["compact_cache_code_changed"] == 1 and recs[0]["image"].startswith(str(croot))


def test_mask_and_boxes_follow_the_resize(tmp_path, croot):
    raw = tmp_path / "raw"
    (raw / "img").mkdir(parents=True)
    (raw / "msk").mkdir()
    _photo(raw / "img" / "s.png", (2560, 1280))                              # PNG source -> PNG at 1280x640
    lm = np.zeros((1280, 2560), np.uint8)
    lm[100:300, 200:600] = 1
    lm[800:1200, 1600:2400] = 2
    Image.fromarray(lm).save(raw / "msk" / "s.png")
    e = _entry(["liver", "lesion"], "image_mask", {"images_root": "img", "masks_root": "msk",
                                                   "mask_values": {1: "liver", 2: "lesion"}, "min_area": 4})
    build(e, raw, workers=1)
    (r,) = list(iter_dataset(e, raw, source="compact"))
    (f,) = list(iter_dataset(e, raw, source="raw"))
    assert r["size"] == [1280, 640] and Image.open(r["image"]).format == "PNG"
    assert np.allclose(np.array(r["boxes"]), np.array(f["boxes"]) / 2.0)
    region = _region_mask(r, {"lesion"}, tuple(r["size"]))
    assert region.shape == (640, 1280) and region[400:600, 800:1200].all() and region.sum() == 200 * 400
    assert r["mask_labels"] == f["mask_labels"] and r["box_labels"] == f["box_labels"]


def test_segments_become_an_instance_map(tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "masks").mkdir()
    src = tmp_path / "cell.png"
    Image.new("RGB", (100, 80), (20, 20, 20)).save(src)
    rec = {"dataset_id": "toy", "image": str(src), "relpath": "cell.png", "split": "train", "group": "g",
           "labels": [], "boxes": [[10, 10, 20, 20], [50, 40, 30, 30]], "box_labels": ["nucleus", "mitosis"],
           "mask": None, "mask_values": None, "mask_labels": [], "count": 2, "size": [100, 80],
           "segments": [{"label": "nucleus", "segmentation": [[10, 10, 30, 10, 30, 30, 10, 30]]},
                        {"label": "mitosis", "segmentation": [[50, 40, 80, 40, 80, 70, 50, 70]]}]}
    out = compact_record(rec, tmp_path)
    assert out["segments"] is None and out["mask_values"] == {"1": "nucleus", "2": "mitosis"}
    assert out["mask_labels"] == ["mitosis", "nucleus"]
    out["mask"] = str(tmp_path / out["mask"])
    assert _region_mask(out, {"mitosis"}, (100, 80))[55, 65] and not _region_mask(out, {"nucleus"}, (100, 80))[55, 65]


def test_report_flags_groups_fully_cached(tmp_path, croot, monkeypatch):
    raw_root = tmp_path / "raw"
    _photo(raw_root / "toy" / "a" / "x.jpg", (64, 48))
    e = _entry(["a"], "imagefolder", {})
    import data_engine.download as dl
    monkeypatch.setattr(dl, "raw_dir", lambda entry, root=None: raw_root / entry["source"]["download_group"])
    assert report({"toy": e}, raw_root)[0]["all_cached"] is False
    build(e, raw_root / "toy", workers=1)
    assert report({"toy": e}, raw_root)[0]["all_cached"] is True


def test_raw_change_and_empty_adapter(tmp_path, croot):
    raw = tmp_path / "raw"
    _photo(raw / "a" / "x.jpg", (64, 48))
    e = _entry(["a"], "imagefolder", {})
    build(e, raw, workers=1)
    _photo(raw / "a" / "y.jpg", (64, 48))                                   # e.g. a deferred download completed
    stats = Counter()
    assert len(list(iter_dataset(e, raw, stats=stats))) == 2 and stats["compact_cache_raw_changed_used_raw"] == 1
    assert build(e, raw, workers=1)["records"] == 2
    assert list(iter_dataset(e, raw, stats=Counter()))[0]["image"].startswith(str(croot))
    empty = tmp_path / "empty"
    (empty / "notes").mkdir(parents=True)
    (empty / "notes" / "readme.txt").write_text("images need a login")
    with pytest.raises(RuntimeError):
        build(_entry(["a"], "imagefolder", {}, eid="nothing"), empty, workers=1)
    assert not (croot / "nothing").exists() and not (croot / "nothing.building").exists()


def test_verify_detects_tampering_and_release_needs_verification(tmp_path, croot, monkeypatch):
    raw_root = tmp_path / "raw"
    raw = raw_root / "toy"
    raw.mkdir(parents=True)
    lm = np.zeros((1200, 1800), np.uint8)
    lm[100:400, 200:700] = 1
    for i in range(3):
        _photo(raw / "img" / f"s{i}.png", (1800, 1200))
        (raw / "msk").mkdir(exist_ok=True)
        Image.fromarray(lm).save(raw / "msk" / f"s{i}.png")
    (raw / "download_log.jsonl").write_text(json.dumps({"deferred": [], "human_actions": []}) + "\n")
    e = _entry(["liver"], "image_mask", {"images_root": "img", "masks_root": "msk", "mask_values": {1: "liver"}})
    import data_engine.download as dl
    monkeypatch.setattr(dl, "raw_dir", lambda entry, root=None: raw_root / entry["source"]["download_group"])
    entries, ledger = {"toy": e}, {"toy": {"status": "approved"}}
    build(e, raw, workers=1)
    assert release_raw("toy", entries, ledger, raw_root)["refused"]                   # not verified yet
    res = verify(e, raw, sample=3)
    assert res["ok"] and res["raw_records"] == res["cache_records"] == 3
    rows = (croot / "toy" / "records.jsonl").read_text().splitlines()
    rec = json.loads(rows[0])
    rec["boxes"] = [[0, 0, 1, 1]]
    (croot / "toy" / "records.jsonl").write_text("\n".join([json.dumps(rec)] + rows[1:]) + "\n")
    bad = verify(e, raw, sample=3)
    assert not bad["ok"] and bad["problems"].get("boxes") == 1
    (croot / "toy" / "records.jsonl").write_text("\n".join(rows) + "\n")
    assert verify(e, raw, sample=3)["ok"]
    info = release_raw("toy", entries, ledger, raw_root)
    assert not info["refused"] and sorted(p.name for p in raw.iterdir()) == ["RAW_RELEASED", "download_log.jsonl"]
    stats = Counter()
    assert len(list(iter_dataset(e, raw, stats=stats))) == 3 and stats["compact_cache"] == 1


def test_release_refuses_deferred_downloads(tmp_path, croot, monkeypatch):
    raw_root = tmp_path / "raw"
    _photo(raw_root / "toy" / "a" / "x.jpg", (64, 48))
    (raw_root / "toy" / "download_log.jsonl").write_text(json.dumps({"deferred": ["big.tcia: budget"]}) + "\n")
    e = _entry(["a"], "imagefolder", {})
    import data_engine.download as dl
    monkeypatch.setattr(dl, "raw_dir", lambda entry, root=None: raw_root / entry["source"]["download_group"])
    build(e, raw_root / "toy", workers=1)
    verify(e, raw_root / "toy")
    info = release_raw("toy", {"toy": e}, {"toy": {"status": "approved"}}, raw_root)
    assert any("deferred" in r for r in info["refused"]) and (raw_root / "toy" / "a" / "x.jpg").exists()
    # a download run that is still going or was killed: its start line is the last line (data_engine.download)
    (raw_root / "toy" / "download_log.jsonl").write_text(
        json.dumps({"deferred": [], "human_actions": [], "event": "end"}) + "\n"
        + json.dumps({"dataset_id": "toy", "group": "toy", "event": "start", "pid": 1, "refs": []}) + "\n")
    info = release_raw("toy", {"toy": e}, {"toy": {"status": "approved"}}, raw_root)
    assert any("no end line" in r for r in info["refused"]) and (raw_root / "toy" / "a" / "x.jpg").exists()


def test_code_hash_tracks_only_the_adapter_code_used(tmp_path, monkeypatch):
    import data_engine.adapters.core as C
    pkg = tmp_path / "data_engine" / "adapters"
    (pkg / "custom").mkdir(parents=True)
    for name in ("core.py", "masks.py", "generic.py"):
        (pkg / name).write_text(f"# {name}\n")
    (pkg / "custom" / "toyset.py").write_text("from data_engine.adapters.core import Context\n")
    (pkg / "custom" / "uses_generic.py").write_text("from data_engine.adapters.generic import walk\n")
    monkeypatch.setattr(C, "__file__", str(pkg / "core.py"))
    custom = {"id": "toyset", "adapter": "custom", "adapter_args": {}, "source": {}}
    custom_g = {"id": "uses_generic", "adapter": "custom", "adapter_args": {}, "source": {}}
    generic = {"id": "g", "adapter": "imagefolder", "adapter_args": {}, "source": {}}
    before = [C.compact_code_hash(e) for e in (custom, custom_g, generic)]
    (pkg / "generic.py").write_text("# generic fix\n")
    after = [C.compact_code_hash(e) for e in (custom, custom_g, generic)]
    assert before[0] == after[0] and before[1] != after[1] and before[2] != after[2]
    (pkg / "custom" / "toyset.py").write_text("from data_engine.adapters.core import Context  # fix\n")
    assert C.compact_code_hash(custom) != after[0]


def test_tiny_boxes_stay_valid_after_downscaling():
    from data_engine.compact import scale_boxes
    out = scale_boxes([[1990.0, 10.0, 1.0, 1.0], [0.0, 0.0, 400.0, 200.0]], 0.64, 0.64, 1280, 640)
    assert out[0][2] == 1.0 and out[0][3] == 1.0 and out[0][0] + out[0][2] <= 1280      # clamped, inside the image
    assert out[1] == [0.0, 0.0, 256.0, 128.0]


def test_release_skips_out_of_scope_entries(tmp_path, croot, monkeypatch):
    raw_root = tmp_path / "raw"
    _photo(raw_root / "toy" / "a" / "x.jpg", (64, 48))
    (raw_root / "toy" / "download_log.jsonl").write_text(json.dumps({"deferred": [], "human_actions": []}) + "\n")
    e = _entry(["a"], "imagefolder", {})
    off = {**_entry(["a"], "imagefolder", {}, eid="toy_val_only"), "source": {"download_group": "toy"}}
    off["split"] = {"use": [], "group_key": "image"}                       # labels only in an official val split
    import data_engine.download as dl
    monkeypatch.setattr(dl, "raw_dir", lambda entry, root=None: raw_root / entry["source"]["download_group"])
    build(e, raw_root / "toy", workers=1)
    verify(e, raw_root / "toy")
    entries, ledger = {"toy": e, "toy_val_only": off}, {"toy": {"status": "approved"}, "toy_val_only": {"status": "approved"}}
    assert report(entries, raw_root, ledger)[0]["all_verified"]
    info = release_raw("toy", entries, ledger, raw_root)
    assert not info["refused"] and info["out_of_scope"] == ["toy_val_only"]
    assert json.loads((raw_root / "toy" / RAW_RELEASED).read_text())["out_of_scope"] == ["toy_val_only"]


def test_release_refuses_a_group_while_an_entry_has_a_training_hold(tmp_path, croot, monkeypatch):
    """A training_hold means a check is still pending, and its inputs can live in the group's raw folder (e.g.
    raw/lizard/_derived/crop_check/query_features.npz, rebuilt from the release), so no entry of the group may be held
    when its raw files are released, whatever the entry's ledger status or scope."""
    raw_root = tmp_path / "raw"
    _photo(raw_root / "toy" / "a" / "x.jpg", (64, 48))
    (raw_root / "toy" / "download_log.jsonl").write_text(json.dumps({"deferred": [], "human_actions": []}) + "\n")
    e = _entry(["a"], "imagefolder", {})
    import data_engine.download as dl
    monkeypatch.setattr(dl, "raw_dir", lambda entry, root=None: raw_root / entry["source"]["download_group"])
    build(e, raw_root / "toy", workers=1)
    assert verify(e, raw_root / "toy")["ok"]
    query = raw_root / "toy" / "_derived" / "crop_check" / "query_features.npz"
    query.parent.mkdir(parents=True)
    query.write_bytes(b"input of a pending check")
    hold = {"since": "2026-12-01", "reason": "crop-tolerant check pending"}
    off = {**_entry(["a"], "imagefolder", {}, eid="toy_val_only"), "source": {"download_group": "toy"}}
    off["split"] = {"use": [], "group_key": "image"}                        # out of scope: no cache, never released for
    for entries, ledger in (({"toy": {**e, "training_hold": hold}}, {"toy": {"status": "approved"}}),
                            ({"toy": e, "toy_val_only": {**off, "training_hold": hold}},
                             {"toy": {"status": "approved"}, "toy_val_only": {"status": "approved"}}),
                            ({"toy": e, "toy_rejected": {**off, "id": "toy_rejected", "training_hold": hold}},
                             {"toy": {"status": "approved"}, "toy_rejected": {"status": "rejected"}})):
        for dry_run in (True, False):
            info = release_raw("toy", entries, ledger, raw_root, dry_run=dry_run)
            assert any("training_hold" in r for r in info["refused"]), info
            assert "freed_gb" not in info
        assert query.read_bytes() == b"input of a pending check" and (raw_root / "toy" / "a" / "x.jpg").exists()
        assert not (raw_root / "toy" / RAW_RELEASED).exists()
    info = release_raw("toy", {"toy": e}, {"toy": {"status": "approved"}}, raw_root)    # hold lifted: released
    assert not info["refused"] and not query.exists() and (raw_root / "toy" / RAW_RELEASED).exists()


def test_usable_cache_follows_iter_dataset(tmp_path, croot, monkeypatch):
    from data_engine.compact import usable_cache
    raw_root = tmp_path / "raw"
    _photo(raw_root / "toy" / "a" / "x.jpg", (64, 48))
    (raw_root / "toy" / "download_log.jsonl").write_text(json.dumps({"deferred": [], "human_actions": []}) + "\n")
    e = _entry(["a"], "imagefolder", {})
    assert not usable_cache(e, raw_root / "toy")                             # no cache yet
    build(e, raw_root / "toy", workers=1)
    assert usable_cache(e, raw_root / "toy")
    mf = croot / "toy" / "manifest.json"
    m = json.loads(mf.read_text())
    mf.write_text(json.dumps({**m, "code_hash": "old"}))                     # adapter code changed since the build
    assert not usable_cache(e, raw_root / "toy")                             # raw present: the adapter runs on raw
    for p in sorted((raw_root / "toy").rglob("*"), reverse=True):
        if p.name != "download_log.jsonl":
            p.unlink() if p.is_file() else p.rmdir()
    (raw_root / "toy" / RAW_RELEASED).write_text("{}")
    assert usable_cache(e, raw_root / "toy")                                 # released: the stale cache is served
    e2 = {**e, "adapter_args": {"something": 1}}
    assert not usable_cache(e2, raw_root / "toy")                            # config changed: unusable
