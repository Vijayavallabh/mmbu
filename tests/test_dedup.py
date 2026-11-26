"""Dedup calibration on synthetic scans (feat-012).

Positives: a source image vs. its benchmark-style copy (storage resize, drawn box/mask overlay, pad_to_512,
JPEG q60-95); candidates may be at a different resolution than the reference. Hard negatives: different scans
from the same 'scanner' family (same anatomy layout and colour cast, different texture and lesions).
"""
import io
import random
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scipy.ndimage import zoom

from data_engine.decontam.hashing import depad, hash_image, overlay_mask, suppress_overlay
from data_engine.decontam.index import Deduper, RefIndex
from data_engine.overlay import OverlayStyle, draw_boxes, draw_mask, sample_box_style, sample_mask_style
from eval.harness_replica.images import pad_to_512

N = 40


def scan(seed, size=(640, 480), family=0):
    rng, frng = np.random.default_rng(seed), np.random.default_rng(1000 + family)
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy = w / 2 + rng.normal(0, w * .04), h / 2 + rng.normal(0, h * .04)
    rx, ry = w * .3 * (1 + rng.normal(0, .06)), h * .3 * (1 + rng.normal(0, .06))
    organ = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 < 1).astype(np.float32)
    tex = zoom(rng.random((h // 16 + 1, w // 16 + 1)), 16, order=3)[:h, :w]
    fine = zoom(rng.random((h // 4 + 1, w // 4 + 1)), 4, order=1)[:h, :w]
    img = 30 + 110 * organ + 50 * tex + 20 * fine
    for _ in range(rng.integers(1, 4)):
        lx, ly, lr = rng.uniform(cx - rx / 2, cx + rx / 2), rng.uniform(cy - ry / 2, cy + ry / 2), rng.uniform(8, 30)
        img += 60 * (((xx - lx) ** 2 + (yy - ly) ** 2) < lr ** 2)
    base = frng.uniform(0.8, 1.2, 3)
    return Image.fromarray(np.clip(np.stack([img * b for b in base], -1), 0, 255).astype(np.uint8))


def benchmarkify(img, rng):
    w, h = img.size
    s = min(1, 512 / max(w, h)) * rng.uniform(0.6, 1.0)
    im = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
    W, H = im.size
    r = rng.random()
    if r < 0.35:
        x0, y0 = rng.uniform(0, W * .6), rng.uniform(0, H * .6)
        im = draw_boxes(im, [(x0, y0, rng.uniform(20, W * .4), rng.uniform(20, H * .4))], sample_box_style(rng))
    elif r < 0.7:
        yy, xx = np.mgrid[0:H, 0:W]
        rr = int(min(W, H) * rng.uniform(.08, .25))
        m = (yy - int(H * rng.uniform(.3, .7))) ** 2 + (xx - int(W * rng.uniform(.3, .7))) ** 2 < rr ** 2
        im = draw_mask(im, m, sample_mask_style(rng))
    if rng.random() < 0.7:
        im = pad_to_512(im)
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "JPEG", quality=rng.randint(60, 95))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


@pytest.fixture(scope="module")
def setup():
    rng = random.Random(0)
    rows, cands, negs = [], [], []
    for i in range(N):
        src = scan(i, family=i % 3)
        for v, p, d, lh in hash_image(benchmarkify(src, rng), reference=True):
            rows.append(("synthetic_bench", f"ref{i}", v, p, d, lh))
        up = src.resize((int(src.width * 1.6), int(src.height * 1.6)), Image.BICUBIC) if i % 2 else src
        cands.append(hash_image(up)[0])
        negs.append(hash_image(scan(10_000 + i, family=i % 3))[0])
    return RefIndex.from_rows(rows), cands, negs


def _matched_refs(index, hashes):
    ph = np.array([h[1] for h in hashes], dtype=np.uint64)
    dh = np.array([h[2] for h in hashes], dtype=np.uint64)
    lh = np.stack([h[3] for h in hashes])
    return [{str(index.ref_id[j]) for j in m} for m in index.match(ph, dh, lh)]


def test_recall_on_benchmark_style_copies(setup):
    index, cands, _ = setup
    matched = _matched_refs(index, cands)
    recall = np.mean([f"ref{i}" in m for i, m in enumerate(matched)])
    assert recall >= 0.97, recall
    wrong = sum(len(m - {f"ref{i}"}) for i, m in enumerate(matched))
    assert wrong == 0                                     # a positive never matches another scan's reference


def test_no_false_positives_on_same_family_negatives(setup):
    index, _, negs = setup
    assert all(not m for m in _matched_refs(index, negs))


def test_whole_case_drop_and_counts(tmp_path, setup):
    index, _, _ = setup
    src = scan(3, family=0)                              # ref3 is a benchmark copy of this scan
    paths = {}
    for name, im in [("hit", src), ("same_case", scan(500, family=0)), ("other", scan(501, family=1))]:
        paths[name] = tmp_path / f"{name}.png"
        im.save(paths[name])
    recs = [{"dataset_id": "d", "group": "case1", "image": str(paths["hit"])},
            {"dataset_id": "d", "group": "case1", "image": str(paths["same_case"])},
            {"dataset_id": "d", "group": "case2", "image": str(paths["other"])}]
    dd = Deduper(index)
    kept = dd.filter(recs)
    assert [r["group"] for r in kept] == ["case2"]
    assert dd.stats["groups_dropped"] == 1 and dd.stats["records_dropped"] == 2 and dd.stats["image_hits"] == 1


def test_overlay_suppression_and_depad():
    img = scan(7)
    boxed = draw_boxes(img, [(100, 100, 200, 150)], OverlayStyle((0, 255, 0), 3, "outline", 1.0))
    assert overlay_mask(boxed).sum() > 500
    clean = suppress_overlay(boxed)
    assert overlay_mask(clean).sum() < 20
    diff = np.abs(np.asarray(clean, dtype=int) - np.asarray(img, dtype=int)).mean()
    assert diff < 2.0
    padded = pad_to_512(img.resize((300, 200)))
    assert depad(padded).size == (300, 200)


def test_index_save_load_roundtrip(tmp_path, setup):
    index, cands, _ = setup
    p = tmp_path / "ref.npz"
    index.save(p)
    back = RefIndex.load([p])
    assert len(back) == len(index) and (back.lh == index.lh).all() and list(back.ref_set[:2]) == list(index.ref_set[:2])
    assert _matched_refs(back, cands[:5]) == _matched_refs(index, cands[:5])


def test_reference_builder_formats_cleanup_and_guard(tmp_path, monkeypatch):
    import base64
    import zipfile

    import pyarrow as pa
    import pyarrow.parquet as pq

    from data_engine.decontam import build_reference_hashes as BR
    from data_engine.guard import ComplianceError

    monkeypatch.setenv("MMBU_LOG_DIR", str(tmp_path / "logs"))

    def png(seed):
        buf = io.BytesIO()
        scan(seed, size=(160, 120)).save(buf, "PNG")
        return buf.getvalue()

    def fake_snapshot(repo, repo_type, allow_patterns, local_dir, cache_dir):
        d = Path(local_dir)
        d.mkdir(parents=True)
        (d / "bench_TEST.tsv").write_text("index\tquestion\timage\n0\tq\t" + base64.b64encode(png(1)).decode() + "\n1\tq\t0\n")
        pq.write_table(pa.table({"image": [{"bytes": png(2), "path": "a.png"}, {"bytes": png(3), "path": "b.png"}]}),
                       d / "part-0.parquet")
        with zipfile.ZipFile(d / "imgs.zip", "w") as z:
            z.writestr("x/4.png", png(4))
        (d / "5.png").write_bytes(png(5))
        (Path(cache_dir)).mkdir(parents=True)
        return str(d)

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot)
    res = BR.build_hf("gmai_test", scratch_root=tmp_path / "scratch", out_dir=tmp_path / "out")
    assert res["images"] == 5 and res["unreadable"] == 0
    assert not (tmp_path / "scratch" / "refhash_gmai_test").exists()          # raw files deleted
    idx = RefIndex.load([tmp_path / "out" / "gmai_test.npz"])
    assert len(set(idx.ref_id)) == 5 and set(idx.ref_set) == {"gmai_test"}
    stored = np.load(tmp_path / "out" / "gmai_test.npz")
    assert set(stored.files) == {"ph", "dh", "lh", "ref_set", "ref_id", "variant"}   # hashes, opaque ids, variant names
    with pytest.raises(ComplianceError):                                        # only reference-only repos
        BR.assert_allowed_hf_repo("nirschl-lab/acevedo_et_al_2020", purpose="reference")


def test_intensity_remapped_and_inverted_copies_match(setup):
    index, _, _ = setup
    src = np.asarray(scan(5, family=2)).astype(np.float32) / 255           # ref5 is a benchmark copy of this scan
    copies = [src ** 0.6, np.clip((src - 0.25) / 0.5, 0, 1), 1 - src]
    hashes = [hash_image(Image.fromarray((c * 255).round().astype(np.uint8)))[0] for c in copies]
    assert all("ref5" in m for m in _matched_refs(index, hashes))


def test_unreadable_image_is_dropped_not_fatal(tmp_path):
    good = tmp_path / "good.jpg"
    scan(7, size=(96, 96)).convert("RGB").save(good)
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(good.read_bytes()[:400])                      # truncated JPEG
    other = scan(8, size=(96, 96))
    index = RefIndex.from_rows([("bench", "r0", v, p, d, lh) for v, p, d, lh in hash_image(other, reference=True)])
    dd = Deduper(index)
    recs = [{"dataset_id": "x", "group": "g1", "image": str(good)}, {"dataset_id": "x", "group": "g2", "image": str(bad)}]
    kept = dd.filter(recs)
    assert [r["group"] for r in kept] == ["g1"] and dd.stats["unreadable_dropped"] == 1 and dd.stats["groups_dropped"] == 0
