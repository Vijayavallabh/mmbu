"""dev_access revision (2026-12-04): local snapshot vs Hub head, both sides mocked. The local side is a synthetic
snapshot in tmp_path (no quarantined file is read); the remote side is a fake HfApi (no network call)."""
import datetime as dt
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from eval.harness_replica.sanity import dev_access as A

OLD, MID, NEW = "a" * 40, "c" * 40, "b" * 40
T_FETCH = dt.datetime(2026, 10, 4, 0, 51, 8, tzinfo=dt.timezone.utc).timestamp()


def _snapshot(dev: Path, commit: str, n: int = 3, ts: float = T_FETCH) -> Path:
    root = dev / "mmbu-public"
    meta = root / ".cache" / "huggingface" / "download" / "images"
    meta.mkdir(parents=True)
    for i in range(n):
        (meta / f"secret_file_{i}.jpg.metadata").write_text(f"{commit}\n{'e' * 40}\n{ts + i}\n")
    (root / ".cache" / "huggingface" / "download" / "metadata.jsonl.metadata").write_text(f"{commit}\n{'f' * 40}\n{ts}\n")
    (root / "metadata.jsonl").write_text(json.dumps({"question": "SECRET QUESTION", "answer": "SECRET"}) + "\n")
    return root


def _commit(cid: str, day: int, month: int = 11) -> SimpleNamespace:
    return SimpleNamespace(commit_id=cid, created_at=dt.datetime(2026, month, day, 9, 30, tzinfo=dt.timezone.utc),
                           title="SECRET title", message="SECRET message", authors=["someone"])


class FakeApi:
    def __init__(self, commits):
        self.commits, self.calls = commits, []

    def list_repo_commits(self, repo_id, repo_type=None, **kw):
        self.calls.append((repo_id, repo_type, kw))
        return list(self.commits)


@pytest.fixture
def dev(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "DEV", tmp_path)
    return tmp_path


def test_revision_reports_hashes_and_dates_only(dev):
    _snapshot(dev, OLD)
    api = FakeApi([_commit(NEW, 10), _commit(MID, 1), _commit(OLD, 3, month=10)])
    out = A.revision(api)
    assert api.calls == [(A.REPO, "dataset", {})]
    assert out == {"repo": A.REPO,
                   "local": {"commit": OLD, "date": "2026-10-03T09:30:00+00:00", "fetched": "2026-10-04T00:51:10+00:00"},
                   "remote": {"commit": NEW, "date": "2026-11-10T09:30:00+00:00"},
                   "same": False}
    text = json.dumps(out)
    assert "SECRET" not in text and "secret" not in text and "someone" not in text   # no title, message, file or author


def test_revision_same_commit(dev):
    _snapshot(dev, NEW)
    out = A.revision(FakeApi([_commit(NEW, 10), _commit(OLD, 3, month=10)]))
    assert out["same"] is True and out["local"]["commit"] == out["remote"]["commit"] == NEW
    assert out["local"]["date"] == out["remote"]["date"] == "2026-11-10T09:30:00+00:00"


def test_revision_local_commit_not_in_history(dev):
    _snapshot(dev, OLD)
    out = A.revision(FakeApi([_commit(NEW, 10)]))                 # e.g. history squashed on the Hub
    assert out["local"] == {"commit": OLD, "date": None, "fetched": "2026-10-04T00:51:10+00:00"} and not out["same"]


def test_revision_of_mixed_commits_reports_majority_and_others(dev):
    root = _snapshot(dev, OLD, n=4)
    (root / ".cache" / "huggingface" / "download" / "late.png.metadata").write_text(f"{NEW}\n{'e' * 40}\n{T_FETCH + 99}\n")
    r = A.revision_of(root, dev)
    assert r == {"commit": OLD, "fetched": "2026-10-04T00:52:47+00:00", "other_commits": [NEW]}
    out = A.revision(FakeApi([_commit(NEW, 10), _commit(OLD, 3, month=10)]))
    assert out["local"]["other_commits"] == [NEW] and not out["same"]


def test_revision_of_fallbacks_tree_cache_then_cache_ref(dev):
    root = dev / "mmbu-public"
    trees = root / ".cache" / "huggingface" / "trees"
    trees.mkdir(parents=True)
    (trees / f"{MID}.json").write_text("{}")
    (trees / "not-a-commit.json").write_text("{}")
    assert A.revision_of(root, dev)["commit"] == MID
    (trees / f"{MID}.json").unlink()
    ref = dev / ".cache" / A.CACHE_REPO / "refs" / "main"
    ref.parent.mkdir(parents=True)
    ref.write_text(OLD)
    r = A.revision_of(root, dev)
    assert r["commit"] == OLD and r["other_commits"] == [] and r["fetched"]
    ref.write_text("garbage")
    assert A.revision_of(root, dev) == {"commit": None, "fetched": None, "other_commits": []}


def test_revision_without_local_snapshot_is_never_same(dev):
    out = A.revision(FakeApi([]))
    assert out["local"]["commit"] is None and out["remote"] == {"commit": None, "date": None} and out["same"] is False


def test_main_revision_prints_json_and_logs_reference_access(dev, monkeypatch, capsys):
    import huggingface_hub
    _snapshot(dev, OLD)
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda *a, **k: FakeApi([_commit(NEW, 10), _commit(OLD, 3, 10)]))
    assert A.main(["revision"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert set(out) == {"repo", "local", "remote", "same"} and out["remote"]["commit"] == NEW and not out["same"]
    log = Path(os.environ["MMBU_LOG_DIR"]) / "reference_access.log"     # tests/conftest.py: a temporary log dir
    last = log.read_text().splitlines()[-1].split("\t")
    assert last[1:] == ["eval/harness_replica/sanity/dev_access.py", A.REPO, "purpose=reference"]


def test_iso_formats():
    assert A._iso(None) is None
    assert A._iso(0) == "1970-01-01T00:00:00+00:00"
    assert A._iso(dt.datetime(2026, 11, 10, 12, 0)) == "2026-11-10T12:00:00+00:00"            # naive = UTC
    assert A._iso(dt.datetime(2026, 11, 10, 13, 0, tzinfo=dt.timezone(dt.timedelta(hours=1)))) == \
        "2026-11-10T12:00:00+00:00"


# ---- side-by-side fetch, counts and the mmbu_dev build of one snapshot (2026-12-04) -----------------------------------
def test_fetch_in_place_or_side_by_side(dev, monkeypatch):
    import huggingface_hub
    calls = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo, **kw: calls.append((repo, kw)) or str(kw["local_dir"]))
    assert A.fetch() == dev / "mmbu-public"
    assert A.fetch(NEW) == dev / f"mmbu-public@{NEW[:12]}"
    assert [c[1]["revision"] for c in calls] == [None, NEW]
    assert all(c[0] == A.REPO and c[1]["repo_type"] == "dataset" and c[1]["cache_dir"] == dev / ".cache" for c in calls)
    with pytest.raises(ValueError):
        A.fetch("main")                                        # a side-by-side folder is named by a full commit hash
    assert len(calls) == 2
    log = Path(os.environ["MMBU_LOG_DIR"]) / "reference_access.log"
    assert log.read_text().splitlines()[-1].split("\t")[1] == "eval/harness_replica/sanity/dev_access.py"


def test_count_numbers_only(dev, capsys):
    root = _snapshot(dev, OLD)
    (root / "metadata.jsonl").write_text('{"q": 1}\n{"q": 2}\n\n{"q": 3}\n')
    (root / "images").mkdir()
    for n in ("a.png", "b.jpg", "notes.txt"):
        (root / "images" / n).write_bytes(b"x")
    assert A.count() == {"items": 3, "images": 2}               # .cache metadata files are not images
    side = A.snapshot_dir(NEW)
    (side / "images").mkdir(parents=True)
    (side / "images" / "c.png").write_bytes(b"x")
    assert A.count(NEW) == {"items": None, "images": 1}
    assert A.main(["count", NEW]) == 0 and json.loads(capsys.readouterr().out) == {"items": None, "images": 1}


def _png(path: Path, seed: int) -> None:
    import numpy as np
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.random.default_rng(seed).integers(0, 255, (64, 64), dtype=np.uint8)).save(path)


def test_build_dev_one_snapshot_and_refusals(tmp_path, monkeypatch):
    import data_engine.decontam.build_reference_hashes as B
    from data_engine.decontam.index import RefIndex
    q = tmp_path / "quarantine"
    monkeypatch.setattr(B, "DEV_DIR", q)
    old, new = q / "mmbu-public", q / f"mmbu-public@{NEW[:12]}"
    for snap, seeds in ((old, (1, 2)), (new, (3, 4, 5))):
        (snap / ".cache" / "huggingface" / "download").mkdir(parents=True)
        for i, s in enumerate(seeds):
            _png(snap / "images" / f"img_{i}.png", s)               # same names, other pixels in the two snapshots
    with pytest.raises(SystemExit, match="2 dev snapshots"):
        B.build_dev(out_dir=tmp_path, dev_dir=q, workers=1)
    with pytest.raises(SystemExit, match="inside it"):
        B.build_dev(out_dir=tmp_path, dev_dir=tmp_path, workers=1)
    res = B.build_dev(out_dir=tmp_path, dev_dir=new, workers=1)
    assert res["images"] == 3 and res["set"] == "mmbu_dev"
    assert len(set(RefIndex.load([tmp_path / "mmbu_dev.npz"]).ref_id.tolist())) == 3
    with pytest.raises(SystemExit, match="mmbu_dev only"):
        B.main(["--set", "ubench", "--dev-dir", str(new)])
    (tmp_path / "o").mkdir()
    assert B.main(["--set", "mmbu_dev", "--dev-dir", str(old), "--out-dir", str(tmp_path / "o"), "--workers", "1"]) == 0
    assert len(set(RefIndex.load([tmp_path / "o" / "mmbu_dev.npz"]).ref_id.tolist())) == 2


def test_build_dev_revision_set(tmp_path, monkeypatch):
    """A later dev revision is a reference set of its own (DEV_REVISION_SETS, 2026-12-05): hashed from its own
    side-by-side snapshot folder only, under its own set name, and required by every shard build beside mmbu_dev."""
    import data_engine.decontam.build_reference_hashes as B
    from data_engine.build_shards import required_reference_sets
    from data_engine.decontam.index import RefIndex
    name = "mmbu_dev_cf3445eb"
    assert B.DEV_REVISION_SETS[name].startswith("cf3445eb") and len(B.DEV_REVISION_SETS[name]) == 40
    assert {B.DEV_SET, name} <= required_reference_sets()
    q = tmp_path / "quarantine"
    monkeypatch.setattr(B, "DEV_DIR", q)
    old, new = q / "mmbu-public", q / f"mmbu-public@{B.DEV_REVISION_SETS[name][:12]}"
    assert B.dev_revision_dir(name) == new
    for snap, seeds in ((old, (1, 2)), (new, (3, 4, 5))):
        (snap / ".cache" / "huggingface" / "download").mkdir(parents=True)
        for i, s in enumerate(seeds):
            _png(snap / "images" / f"img_{i}.png", s)
    out = tmp_path / "o"
    out.mkdir()
    with pytest.raises(SystemExit, match="mmbu_dev only"):          # a revision set has a fixed folder
        B.main(["--set", name, "--dev-dir", str(old), "--out-dir", str(out)])
    with pytest.raises(SystemExit, match="its own snapshot folder"):
        B.build_dev(out_dir=out, dev_dir=old, workers=1, set_name=name)
    with pytest.raises(SystemExit, match="not the dev set"):
        B.build_dev(out_dir=out, dev_dir=new, workers=1, set_name="mmbu_dev_other")
    assert B.main(["--set", name, "--out-dir", str(out), "--workers", "1"]) == 0
    assert sorted(p.name for p in out.iterdir()) == [f"{name}.npz"]
    idx = RefIndex.load([out / f"{name}.npz"])
    assert set(idx.ref_set.tolist()) == {name} and len(set(idx.ref_id.tolist())) == 3
    assert B.main(["--set", "mmbu_dev", "--dev-dir", str(new), "--out-dir", str(out), "--workers", "1"]) == 0
    dev = RefIndex.load([out / "mmbu_dev.npz"])                     # same images, other set name and opaque ids
    assert sorted(dev.ph.tolist()) == sorted(idx.ph.tolist()) and not set(dev.ref_id.tolist()) & set(idx.ref_id.tolist())
    import shutil
    shutil.rmtree(new)
    with pytest.raises(SystemExit, match="no snapshot folder"):
        B.build_dev(out_dir=out, workers=1, set_name=name)
