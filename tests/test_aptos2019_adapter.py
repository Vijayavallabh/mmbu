"""APTOS 2019 adapter (data_engine/adapters/custom/aptos2019.py) on a synthetic release laid out as
fetchers.kaggle_competition_fetch writes it: layout guard (a test file on disk raises before anything is read), label codes
and pinned counts, rows and images matched one to one, identical copies (byte-identical or re-encoded) collapsed or dropped
when their grades differ, near-duplicate groups, exclude_ids and holdout_frac 0 (every record trains). The real cache, when
built, must match adapter_args.verified_counts (numbers only: no image is opened)."""
import copy
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, compact_root, iter_dataset
from data_engine.adapters.custom import aptos2019 as A

ROOT = "_fetch/kaggle/aptos2019-blindness-detection"
REG = Path(__file__).resolve().parents[1] / "data_engine" / "registry" / "datasets" / "aptos2019.yaml"
ENTRY = yaml.safe_load(REG.read_text())


def _fundus(seed: int, size=(320, 240)) -> Image.Image:
    """A dark disc with a smooth random texture: distinct seeds are far apart in the long hash."""
    rng = np.random.default_rng(seed)
    low = rng.random((6, 8))
    tex = np.asarray(Image.fromarray((low * 255).astype(np.uint8)).resize(size, Image.BICUBIC), dtype=np.float32)
    yy, xx = np.mgrid[0:size[1], 0:size[0]]
    disc = ((xx - size[0] / 2) ** 2 + (yy - size[1] / 2) ** 2) < (0.45 * size[1]) ** 2
    rgb = np.stack([tex * 0.9, tex * 0.5, tex * 0.2], -1) * disc[..., None]
    return Image.fromarray(rgb.clip(0, 255).astype(np.uint8))


def _png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


IDS = [f"{n:012x}" for n in (0xa1, 0xb2, 0xc3, 0xd4, 0xe5, 0xf6, 0x107, 0x118)]


def _release(raw: Path, extra: dict | None = None, rows: dict | None = None) -> dict[str, str]:
    """IDS[0..4] distinct; IDS[5] = byte copy of IDS[0] (same grade); IDS[6] = IDS[1] resized (other grade); IDS[7]
    distinct. Returns {id: code}."""
    root = raw / ROOT
    (root / "train_images").mkdir(parents=True)
    codes = {IDS[0]: "0", IDS[1]: "2", IDS[2]: "4", IDS[3]: "1", IDS[4]: "3", IDS[5]: "0", IDS[6]: "3", IDS[7]: "2"}
    codes.update(rows or {})
    imgs = {i: _png(_fundus(k)) for k, i in enumerate(IDS[:5])}
    imgs[IDS[5]] = imgs[IDS[0]]
    imgs[IDS[6]] = _png(_fundus(1).resize((400, 300), Image.LANCZOS))
    imgs[IDS[7]] = _png(_fundus(7))
    for i, data in imgs.items():
        (root / "train_images" / f"{i}.png").write_bytes(data)
    (root / "train.csv").write_text("id_code,diagnosis\n" + "".join(f"{i},{c}\n" for i, c in codes.items()))
    (root / "_files.json").write_text("{}")
    for name, data in (extra or {}).items():
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return codes


def _entry(**args) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"] = {**e["adapter_args"], "expected_counts": None, "workers": 1, **args}
    return e


def _run(e, raw, stats=None):
    return list(iter_dataset(e, raw, raw.parent / "work", stats=stats if stats is not None else Counter(), source="raw"))


def test_copies_conflicts_groups_and_all_train(tmp_path):
    raw = tmp_path / "aptos2019"
    _release(raw)
    st = Counter()
    recs = _run(_entry(), raw, st)
    got = {Path(r["relpath"]).stem: r for r in recs}
    # byte copy IDS[5] collapses onto IDS[0]; IDS[1] / IDS[6] (re-encoded copy, grades 2 vs 3) are both dropped
    assert sorted(got) == sorted([IDS[0], IDS[2], IDS[3], IDS[4], IDS[7]])
    assert st["skip:identical_copy"] == 1 and st["skip:identical_copy_conflicting_grade"] == 2
    assert {r["split"] for r in recs} == {"train"} and all(r["official_split"] == "train" for r in recs)
    assert got[IDS[0]]["labels"] == ["No DR"] and got[IDS[2]]["labels"] == ["Proliferative DR"]
    assert got[IDS[3]]["labels"] == ["Mild"] and got[IDS[4]]["labels"] == ["Severe"] and got[IDS[7]]["labels"] == ["Moderate"]
    assert got[IDS[0]]["group"] == IDS[0] and got[IDS[0]]["size"] == [320, 240]
    assert all(r["relpath"].startswith(f"{ROOT}/train_images/") for r in recs)
    cache = json.loads((raw / "_derived" / "aptos_hashes.json").read_text())
    assert cache["version"] == A.HASH_VERSION and len(cache["images"]) == 8
    st2 = Counter()                                                      # a second run reuses the cached hashes
    assert [r["relpath"] for r in _run(_entry(), raw, st2)] == [r["relpath"] for r in recs]


def test_plan_thresholds_and_report(tmp_path):
    raw = tmp_path / "aptos2019"
    codes = _release(raw)
    root = raw / ROOT
    ids = A.check_layout(root)
    native = A.read_labels(root / "train.csv", ENTRY["adapter_args"]["label_codes"], None)
    hashes = A.image_hashes({i: root / "train_images" / f"{i}.png" for i in ids}, tmp_path / "h.json")
    d = A.distances([hashes[i]["long"] for i in ids])
    k1, k6 = ids.index(IDS[1]), ids.index(IDS[6])
    assert d[k1, k6] <= 0.05 and np.sort(d[k1])[2] > 0.25                # the resized copy is near; others far
    keep, dropped, rep = A.plan(ids, native, hashes, 0.05, 0.18, None)
    assert rep["byte_identical_pairs"] == 1 and rep["copy_clusters"] == 2 and rep["conflicting_copy_clusters"] == [
        sorted([IDS[1], IDS[6]])]
    keep0, dropped0, _ = A.plan(ids, native, hashes, 0.0, 0.0, None)     # only the byte copy is identical at 0.0
    assert IDS[6] in keep0 and IDS[1] in keep0 and dropped0 == {IDS[5]: "identical_copy"}
    assert len(codes) == 8
    keepn, droppedn, repn = A.plan(ids, native, hashes, 0.05, None, None)   # both links off: groups = copy clusters
    assert all(g == i for i, g in keepn.items()) and droppedn == dropped and repn["multi_image_groups"] == 2
    keepl, _, repl = A.plan(ids, native, hashes, 0.0, 1.0, None)         # a long-hash link at 1.0 joins everything
    assert set(keepl.values()) == {min(ids)} and repl["groups"] == 1
    keepv, _, repv = A.plan(ids, native, hashes, 0.0, None, 1.0)         # so does a vessel-hash link at 1.0
    assert set(keepv.values()) == {min(ids)} and repv["groups"] == 1


def test_layout_and_label_guards(tmp_path):
    for extra, msg in (({"test.csv": b"id_code\n"}, "unexpected entries"),
                       ({"test_images/x.png": b"x"}, "unexpected entries"),
                       ({"sample_submission.csv": b"x"}, "unexpected entries"),
                       ({"train_images/notes.txt": b"x"}, "unexpected entry train_images")):
        raw = tmp_path / f"r{len(msg)}{len(extra)}{list(extra)[0].replace('/', '_')}"
        _release(raw, extra=extra)
        with pytest.raises(AdapterError, match=msg):
            _run(_entry(), raw)
    raw = tmp_path / "codes"
    _release(raw, rows={IDS[0]: "5"})
    with pytest.raises(AdapterError, match="not in label_codes"):
        _run(_entry(), raw)
    raw = tmp_path / "missing"
    _release(raw, rows={"0000000000ff": "1"})
    with pytest.raises(AdapterError, match="rows without image"):
        _run(_entry(), raw)
    raw = tmp_path / "counts"
    _release(raw)
    with pytest.raises(AdapterError, match="expected_counts"):
        _run(_entry(expected_counts={"0": 2, "1": 1, "2": 2, "3": 2, "4": 2}), raw)
    assert _run(_entry(expected_counts={"0": 2, "1": 1, "2": 2, "3": 2, "4": 1}), raw)
    with pytest.raises(AdapterError, match="exclude_ids not in the release"):
        _run(_entry(exclude_ids=["0000000000ff"]), raw)
    st = Counter()
    recs = _run(_entry(exclude_ids=[IDS[2]]), raw, st)
    assert st["skip:cross_entry_holdout_copy"] == 1 and IDS[2] not in {Path(r["relpath"]).stem for r in recs}


def test_registry_wiring():
    a = ENTRY["adapter_args"]
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "aptos2019"
    assert a["root"] == ROOT and a["holdout_frac"] == 0 and int(a.get("workers") or 1) <= A.MAX_WORKERS
    assert a["label_codes"] == {"0": "No DR", "1": "Mild", "2": "Moderate", "3": "Severe", "4": "Proliferative DR"}
    assert {lab["native"] for lab in ENTRY["labels"]} == set(a["label_codes"].values())
    assert ENTRY["split"]["use"] == ["train"] and ENTRY["license"]["redistribution_ok"] is False
    ref = ENTRY["source"]["download"][0]
    assert ref["method"] == "kaggle" and ref["ref"] == "competitions/aptos2019-blindness-detection"
    from data_engine.fetchers import load_config
    sel = load_config()["aptos2019"]["kaggle"]["competition_files"]
    assert sel["include"] == ["train.csv", "train_images/*.png"] and sel["expect"] == {"train.csv": 1,
                                                                                       "train_images/*.png": 3662}
    assert int(sel["workers"]) <= 6


@pytest.mark.skipif(not (compact_root() / "aptos2019" / "records.jsonl").is_file(), reason="APTOS 2019 cache not built")
def test_real_cache_matches_verified_counts():
    cache = compact_root() / "aptos2019"
    recs = [json.loads(x) for x in (cache / "records.jsonl").read_text().splitlines()]
    a = ENTRY["adapter_args"]
    vc = a["verified_counts"]
    assert dict(Counter(r["split"] for r in recs)) == vc["records"] == {"train": len(recs)}      # holdout_frac 0
    groups, excluded = defaultdict(set), set(a.get("exclude_ids") or [])
    for r in recs:
        groups[r["split"]].add(r["group"])
        stem = Path(r["relpath"]).stem
        assert r["official_split"] == "train" and r["relpath"] == f"{ROOT}/train_images/{stem}.png"
        assert A.ID.fullmatch(stem) and stem not in excluded and len(r["labels"]) == 1
    assert {k: len(v) for k, v in groups.items()} == vc["groups"]
    for native in a["label_codes"].values():
        assert dict(Counter(r["split"] for r in recs if r["labels"] == [native])) == vc[native]
    stats = json.loads((cache / "manifest.json").read_text())["adapter_stats"]
    assert {k: stats.get(f"skip:{k}", 0) for k in vc["dropped"]} == vc["dropped"]
    assert len(recs) + sum(vc["dropped"].values()) == sum(int(v) for v in a["expected_counts"].values())
