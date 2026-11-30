"""poc_groups on synthetic radiograph-like textures: a shifted re-crop, a crop stretched in x, a left-right mirror, a
re-windowed copy, a single-knee crop of a side-by-side image and copies stretched strongly in y (re-sized to the frame
from a crop 0.7 x as tall, mirrored or not) all link; unrelated images do not; the coarse stage keeps the best coarse zoom
per direction and stage 2 refines around it; the corner-block window maximum equals the gathered window; threaded stages
give the serial scores; the cache is reused while files and settings are unchanged and recomputed otherwise; settings are
validated."""
import json

import numpy as np
import pytest
from PIL import Image

from data_engine.adapters.custom import poc_groups as pg

SPEC = dict(pg.DEFAULTS, min_score=0.4)


def texture(seed: int, w: int, h: int) -> np.ndarray:
    """Multi-scale smooth noise (uint8): broadband structure, as a radiograph has."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((h, w), np.float32)
    for cells, amp in ((3, 1.0), (6, 0.5), (12, 0.25), (24, 0.12), (48, 0.06)):
        small = rng.random((max(2, round(cells * h / w)), cells)).astype(np.float32)
        acc += amp * np.asarray(Image.fromarray(small, "F").resize((w, h), Image.BICUBIC))
    acc -= acc.min()
    return (acc / acc.max() * 255).round().astype(np.uint8)


def save(path, a: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.ascontiguousarray(a)).save(path)
    return path


def frame(a: np.ndarray) -> np.ndarray:
    """Re-sized to the 300 x 162 frame of the release."""
    return np.asarray(Image.fromarray(np.ascontiguousarray(a)).resize((300, 162), Image.BILINEAR))


@pytest.fixture()
def images(tmp_path):
    big = texture(1, 360, 200)
    base = big[20:182, 30:330]                                            # 300 x 162
    left, right = texture(2, 320, 161), texture(3, 320, 161)
    files = {
        "base.png": base,
        "shifted.png": big[28:190, 44:344],                               # re-cropped 14 px right, 8 px down
        "aniso.png": frame(big[20:182, 44:316]),                          # a 272 x 162 crop stretched to the frame (x 1.10)
        "tall.png": frame(base[24:137, :]),                               # a crop 0.7 x as tall stretched to the frame (y 1.43)
        "tall_mirror.png": frame(base[30:143, :])[:, ::-1],               # the same from a shifted crop, mirrored
        "mirror.png": base[:, ::-1],
        "windowed.png": (255 * (base / 255.0) ** 0.6).round().astype(np.uint8),
        "bilateral.png": np.concatenate([left, right], axis=1),           # 640 x 161, two knees side by side
        "single.png": left[0:161, 12:312],                                # a single-knee crop of its left half
        "other1.png": texture(4, 300, 162),
        "other2.png": texture(5, 300, 162),
    }
    return {name: save(tmp_path / "img" / name, a) for name, a in files.items()}


def test_copies_link_and_unrelated_do_not(images, tmp_path):
    got = {(a, b): s for a, b, s in pg.pairs(images, SPEC, tmp_path / "cache.json", workers=1)}
    linked = {frozenset(k) for k in got}
    for name in ("shifted.png", "aniso.png", "tall.png", "tall_mirror.png", "mirror.png", "windowed.png"):
        assert frozenset(("base.png", name)) in linked, name
    assert frozenset(("bilateral.png", "single.png")) in linked
    for other in ("other1.png", "other2.png"):
        assert not [k for k in linked if other in k]
    assert not [k for k in linked if "bilateral.png" in k and "single.png" not in k]


def test_mirror_needs_the_mirror_setting(images, tmp_path):
    spec = dict(SPEC, mirror=False)
    got = {frozenset((a, b)) for a, b, _ in pg.pairs(images, spec, tmp_path / "cache.json", workers=1)}
    assert frozenset(("base.png", "mirror.png")) not in got
    assert frozenset(("base.png", "shifted.png")) in got


def test_tall_copy_needs_the_wide_coarse_grid(images, tmp_path):
    """A copy stretched 1.43 x in y is found only when the coarse grid reaches zoom_y 0.7: on a grid of 0.9-1.1 on both
    axes (the range of a plain scale sweep) it stays below the stage-2 gate or the cutoff."""
    narrow = dict(SPEC, coarse_zoom_x=[0.9, 1.0, 1.1], coarse_zoom_y=[0.9, 1.0, 1.1])
    sub = {k: images[k] for k in ("base.png", "tall.png", "other1.png")}
    assert not [1 for a, b, _ in pg.pairs(sub, narrow, tmp_path / "narrow.json", workers=1) if "tall.png" in (a, b)]
    assert [(a, b) for a, b, _ in pg.pairs(sub, SPEC, tmp_path / "wide.json", workers=1)] == [("base.png", "tall.png")]


def test_stage1_directional_scores_and_top_zoom(images):
    """S is directional and T[i, j] starts with the best coarse zoom of image j against image i's queries: shrinking the
    tall copy back to 0.7 x its height (zoom_y 0.7, mean pad) matches the base."""
    p = pg.params(SPEC)
    pc = pg.coarse(p)
    thumbs = [pg.views(images[n], pc) for n in ("base.png", "base.png", "tall.png", "other1.png")]
    S, T = pg.stage1(thumbs, p, workers=1)
    zs = pg.coarse_zooms(p)
    assert S[0, 1] > 0.99 and S[1, 0] > 0.99 and S[0, 0] == 0 and S[0, 3] < p["candidate_min"]
    assert zs[T[0, 1, 0]] == (1.0, 1.0)
    assert zs[T[0, 2, 0]] == (1.0, 0.7) and S[0, 2] >= p["candidate_min"]
    assert T.shape == (4, 4, p["top_k"]) and len(set(T[0, 2].tolist())) == p["top_k"]


def test_candidates_and_stage2_windows():
    p = pg.params(SPEC)
    S = np.array([[0, 0.5, 0.1], [0.2, 0, 0.1], [0.1, 0.1, 0]], np.float32)
    T = np.zeros((3, 3, p["top_k"]), np.uint8)
    zs = pg.coarse_zooms(p)
    T[0, 1] = [zs.index((1.0, 0.7)), zs.index((1.0, 1.0)), zs.index((1.5, 1.2))]
    cand = pg.candidates(S, T, p)
    assert [(q, r) for q, r, _ in cand] == [(0, 1), (1, 0)]                # the pair passes on its better direction
    z01 = set(cand[0][2])
    assert {(1.0, 0.6), (1.1, 0.8), (0.9, 0.9), (1.6, 1.3), (1.4, 1.1)} <= z01 and (1.0, 0.85) not in z01
    assert len(z01) == 3 * len(pg.window((1.0, 0.7), p)) == 75             # three disjoint windows of 5 x 5 zooms
    assert set(cand[1][2]) == set(pg.window((0.6, 0.5), p))                # T[1, 0] = index 0 three times: one window
    assert min(min(z) for z in pg.window((0.6, 0.3), p)) == pg.MIN_ZOOM


def test_stage2_scores_the_tall_copy_on_full_thumbnails(images):
    p = pg.params(SPEC)
    thumbs = [pg.views(images[n], p) for n in ("base.png", "tall.png")]
    best = pg.stage2(thumbs, [(0, 1, pg.window((1.0, 0.7), p))], p, workers=1)
    miss = pg.stage2(thumbs, [(0, 1, pg.window((1.0, 1.0), p))], p, workers=1)
    assert best[(0, 1)] >= SPEC["min_score"] > miss[(0, 1)]


def test_cache_reused_and_invalidated(images, tmp_path):
    cache = tmp_path / "cache.json"
    first = pg.pairs(images, SPEC, cache, workers=1)
    data = json.loads(cache.read_text())
    assert data["method"] == pg.METHOD and data["stage2_candidates"] >= len(first) and data["stage2_zooms"] > 0
    data["pairs"].append(["other1.png", "other2.png", 0.99])           # a marker only a reused cache returns
    cache.write_text(json.dumps(data))
    assert ("other1.png", "other2.png", 0.99) in pg.pairs(images, SPEC, cache, workers=1)
    assert pg.pairs(images, dict(SPEC, min_score=0.9), cache, workers=1) == \
        [t for t in first + [("other1.png", "other2.png", 0.99)] if t[2] >= 0.9]   # min_score is not in the key
    save(images["other2.png"], texture(6, 300, 162))                     # a changed file: recomputed
    assert ("other1.png", "other2.png", 0.99) not in pg.pairs(images, SPEC, cache, workers=1)


def test_window_max_is_the_wrapped_window():
    """_window_max (the four corner blocks of the surface) equals the maximum over the gathered +-max_shift window."""
    rng = np.random.default_rng(3)
    for m in (0, 1, 5, 15):
        sc = pg._Scorer(dict(width=64, height=32, max_shift=m), 1)
        refs = np.stack([sc.spectrum(rng.random((32, 64)).astype(np.float32)) for _ in range(20)])
        prod = refs * np.conj(sc.spectrum(rng.random((32, 64)).astype(np.float32)))[None]
        surf = sc.fft.irfft2(prod, s=(32, 64))
        assert np.array_equal(sc._window_max(prod), surf[:, sc.sy][:, :, sc.sx].reshape(20, -1).max(1)), m


def test_threads_give_the_serial_scores(images):
    """Both stages in a thread pool give exactly the scores of a serial run."""
    p = pg.params(SPEC)
    names = sorted(images)
    coarse_views = [pg.views(images[n], pg.coarse(p)) for n in names]
    S1, T1 = pg.stage1(coarse_views, p, workers=1)
    S3, T3 = pg.stage1(coarse_views, p, workers=3)
    assert np.array_equal(S1, S3) and np.array_equal(T1, T3)
    cand = pg.candidates(S1, T1, p)
    full_views = [pg.views(images[n], p) for n in names]
    assert cand and pg.stage2(full_views, cand, p, workers=1) == pg.stage2(full_views, cand, p, workers=3)


def test_views_split_wide_images(images):
    p = pg.params(SPEC)
    assert len(pg.views(images["bilateral.png"], p)) == 3 and len(pg.views(images["base.png"], p)) == 1
    assert len(pg.query_views(pg.views(images["base.png"], p), p)) == 2
    assert pg.views(images["base.png"], pg.coarse(p))[0].shape == (p["coarse_height"], p["coarse_width"])


@pytest.mark.parametrize("bad", [{"min_score": 0.2}, {"candidate_min": 1.0}, {"max_shift": 40}, {"coarse_max_shift": 16},
                                 {"coarse_zoom_x": [0.9, 1.1]}, {"coarse_zoom_y": [0.2, 1.0]}, {"top_k": 0},
                                 {"top_k": 81}, {"refine_step": 0}, {"refine_radius": -0.1}])
def test_params_validated(bad):
    with pytest.raises(ValueError):
        pg.params(dict(SPEC, **bad))
