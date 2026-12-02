"""The reference-hash builder's whole-image build (hash_files: the hashing step of build_hf, build_test_split_spec and
build_dev) reads images above Pillow's decompression-bomb limit. Pillow refuses to open, and to crop (hashing.depad
crops every reference image), an image of more than 2 x Image.MAX_IMAGE_PIXELS pixels, so the 2026-11-26 builds of
gmai_val and gmai_test each left one image unhashed. The run raises the limit to HASH_MAX_PIXELS (the crop-match run's
limit) for its duration only, in its hashing workers too, restores it afterwards and counts the images that needed it
(over_pillow_limit). Synthetic images only."""
import base64
import io
import multiprocessing
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from data_engine.decontam import build_reference_hashes as BR
from data_engine.decontam.hashing import hash_image

LIMIT = 2000                                       # a test-sized default: Pillow refuses above 2 x LIMIT pixels
RUN_MAX = 10_000                                   # a test-sized HASH_MAX_PIXELS: the run's limit becomes RUN_MAX // 2


def _png(w: int, h: int, seed: int) -> bytes:
    """A blocky random texture without a dark border, so hashing.depad crops it to its full size (Pillow checks that
    crop against the limit as well)."""
    rng = np.random.default_rng(seed)
    a = rng.integers(40, 256, (h // 4 + 1, w // 4 + 1, 3), dtype=np.uint8).repeat(4, 0).repeat(4, 1)[:h, :w]
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(a)).save(buf, "PNG")
    return buf.getvalue()


BIG = _png(72, 60, 1)                              # 4,320 px: above 2 x LIMIT, below RUN_MAX // 2
SMALL = _png(40, 30, 2)                            # 1,200 px: below LIMIT


def _fake_snapshot(repo, repo_type, allow_patterns, local_dir, cache_dir):
    d = Path(local_dir)
    d.mkdir(parents=True)
    rows = [f"0\tq\t{base64.b64encode(BIG).decode()}", f"1\tq\t{base64.b64encode(SMALL).decode()}"]
    (d / "bench_VAL.tsv").write_text("index\tquestion\timage\n" + "\n".join(rows) + "\n")
    return str(d)


def _stored_rows(npz: Path, rid: str) -> list[tuple]:
    z = np.load(npz, allow_pickle=False)
    return [(str(v), int(p), int(d), bytes(lh)) for v, p, d, lh, r in zip(z["variant"], z["ph"], z["dh"], z["lh"],
                                                                         z["ref_id"]) if str(r) == rid]


@pytest.fixture
def run(tmp_path, monkeypatch):
    """build_hf on a fake snapshot holding BIG and SMALL under the test-sized limits; returns (result, npz)."""
    expected = [(v, p, d, bytes(lh)) for v, p, d, lh in hash_image(Image.open(io.BytesIO(BIG)), reference=True)]
    monkeypatch.setenv("MMBU_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setattr("huggingface_hub.snapshot_download", _fake_snapshot)
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", LIMIT)
    monkeypatch.setattr(BR, "HASH_MAX_PIXELS", RUN_MAX)
    with pytest.raises(Image.DecompressionBombError):               # what the run would otherwise meet
        Image.open(io.BytesIO(BIG))

    def go(workers: int) -> tuple[dict, Path]:
        res = BR.build_hf("gmai_val", scratch_root=tmp_path / "scratch", out_dir=tmp_path / "out", workers=workers)
        assert Image.MAX_IMAGE_PIXELS == LIMIT                       # restored after the run
        assert not (tmp_path / "scratch" / "refhash_gmai_val").exists()                  # raw files deleted
        return res, tmp_path / "out" / "gmai_val.npz"
    go.expected = expected
    return go


@pytest.mark.parametrize("workers,context", [(1, None), (2, "fork"), (2, "forkserver")])
def test_whole_image_build_hashes_images_above_pillows_limit(run, monkeypatch, workers, context):
    """Every image is hashed, the one above the limit included, with the rows hash_image gives it; in a worker started
    by fork (inherits the parent's limit) or by forkserver (Pillow's default unless the run sets it)."""
    spy = {}
    if context:
        monkeypatch.setattr("data_engine.adapters.custom.brats2021.mp_context",
                            lambda: multiprocessing.get_context(context))
        real = BR.ProcessPoolExecutor

        def recording(*a, **k):
            spy.update(k)
            return real(*a, **k)
        monkeypatch.setattr(BR, "ProcessPoolExecutor", recording)
    res, npz = run(workers)
    assert res["images"] == 2 and res["unreadable"] == 0 and res["unreadable_reasons"] == {}
    assert res["over_pillow_limit"] == 1 and res["files"] == 1
    assert _stored_rows(npz, BR._opaque("gmai_val", "bench_VAL.tsv:0:0")) == run.expected
    assert len(set(np.load(npz, allow_pickle=False)["ref_id"].tolist())) == 2
    if context:                                                      # the workers start with the run's limit
        assert spy["initializer"] is BR._set_pillow_limit and spy["initargs"] == (RUN_MAX // 2,)


@pytest.mark.parametrize("workers", [1, 2])
def test_an_image_above_the_runs_own_limit_stays_unreadable_with_its_reason(run, monkeypatch, workers):
    monkeypatch.setattr(BR, "HASH_MAX_PIXELS", 2 * LIMIT)            # no higher than the limit in force: nothing raised
    res, npz = run(workers)
    assert res["images"] == 1 and res["unreadable"] == 1 and res["over_pillow_limit"] == 0
    assert res["unreadable_reasons"] == {"DecompressionBombError": 1}                     # why, as a count only
    assert len(set(np.load(npz, allow_pickle=False)["ref_id"].tolist())) == 1


def test_the_limit_is_restored_when_the_run_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", LIMIT)
    monkeypatch.setattr(BR, "HASH_MAX_PIXELS", RUN_MAX)
    seen = []

    def failing(im, reference):
        seen.append(Image.MAX_IMAGE_PIXELS)
        raise RuntimeError("hashing failed")
    monkeypatch.setattr(BR, "hash_image", failing)
    (tmp_path / "a.png").write_bytes(BIG)
    with pytest.raises(RuntimeError, match="hashing failed"):
        BR.hash_files("toy", [tmp_path / "a.png"], workers=1)
    assert seen == [RUN_MAX // 2] and Image.MAX_IMAGE_PIXELS == LIMIT


def test_raised_pillow_limit_is_for_the_block_only(monkeypatch):
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", LIMIT)
    with BR.raised_pillow_limit(RUN_MAX) as before:
        assert before == LIMIT and Image.MAX_IMAGE_PIXELS == RUN_MAX // 2
    assert Image.MAX_IMAGE_PIXELS == LIMIT
    with pytest.raises(KeyError):
        with BR.raised_pillow_limit(RUN_MAX):
            raise KeyError("x")
    assert Image.MAX_IMAGE_PIXELS == LIMIT
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 10 * RUN_MAX)     # a higher limit is kept
    with BR.raised_pillow_limit(RUN_MAX) as before:
        assert before == Image.MAX_IMAGE_PIXELS == 10 * RUN_MAX
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", None)             # no limit stays no limit
    with BR.raised_pillow_limit(RUN_MAX) as before:
        assert before is None and Image.MAX_IMAGE_PIXELS is None
    assert Image.MAX_IMAGE_PIXELS is None


def test_worker_initializer_sets_the_runs_limit(monkeypatch):
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", LIMIT)
    BR._set_pillow_limit(RUN_MAX // 2)
    assert Image.MAX_IMAGE_PIXELS == RUN_MAX // 2


def test_the_whole_image_build_uses_the_crop_match_runs_limit():
    assert BR.HASH_MAX_PIXELS == BR.CROP_MATCH_MAX_PIXELS == 1_000_000_000


def test_cli_workers_reach_every_whole_image_build_and_crop_match_keeps_its_default(tmp_path, monkeypatch):
    got = []

    def fake(kind):
        def build(*args, **kw):
            got.append((kind, args[:1], kw.get("out_dir"), kw.get("workers")))
            return {"set": "x", "images": 1}
        return build
    monkeypatch.setattr(BR, "build_hf", fake("hf"))
    monkeypatch.setattr(BR, "build_test_split", fake("test_split"))
    monkeypatch.setattr(BR, "build_dev", fake("dev"))
    assert BR.main(["--set", "gmai_val", "--out-dir", str(tmp_path), "--workers", "2"]) == 0
    assert BR.main(["--set", "gmai_test", "--out-dir", str(tmp_path)]) == 0
    assert BR.main(["--set", "chestx_det_test", "--out-dir", str(tmp_path), "--workers", "3"]) == 0
    assert BR.main(["--set", "mmbu_dev", "--out-dir", str(tmp_path), "--workers", "1"]) == 0
    assert got == [("hf", ("gmai_val",), tmp_path, 2), ("hf", ("gmai_test",), tmp_path, None),
                   ("test_split", ("chestx_det_test",), tmp_path, 3), ("dev", (), tmp_path, 1)]
    seen = []

    def fake_crop(set_name, query, approval, scratch_root=BR.SCRATCH, workers=BR.CROP_MATCH_WORKERS):
        seen.append(workers)
        return {"set": set_name, "files": 1, "images": 1, "unreadable": 0, "unreadable_reasons": {},
                "over_pillow_limit": 0, "unprocessable": 0, "cutoff": 6, "matched": []}
    monkeypatch.setattr(BR, "crop_match_hf", fake_crop)
    args = ["--set", "gmai_val", "--crop-match", str(tmp_path / "q.npz"), "--result", str(tmp_path / "r.json")]
    assert BR.main(args) == 0 and BR.main(args + ["--workers", "2"]) == 0
    assert seen == [BR.CROP_MATCH_WORKERS, 2]
