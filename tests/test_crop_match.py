"""Local perceptual hashes (data_engine/decontam/crop_match.py) on synthetic textures: a region is found inside a
larger image shown downscaled and a crop inside the region, both localised; an unrelated texture is not matched; the
window hashes ignore brightness / contrast; windows never leave the image; features round-trip through arrays."""
import io

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from data_engine.decontam import crop_match as cm


def texture(h: int, w: int, seed: int) -> Image.Image:
    """Tissue-like multi-scale texture in pink / purple (no dataset image)."""
    r = np.random.default_rng(seed)
    a = np.zeros((h, w), np.float32)
    for s, amp in ((1.5, 0.5), (4, 1.0), (12, 1.0), (40, 0.8)):
        a += amp * s * ndimage.gaussian_filter(r.standard_normal((h, w)).astype(np.float32), s)
    a = (a - a.min()) / (a.max() - a.min())
    rgb = np.stack([0.9 - 0.5 * a, 0.6 - 0.5 * a, 0.85 - 0.3 * a], -1)
    return Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8))


def jpeg(img: Image.Image, q: int = 85) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=q)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


BIG = texture(1300, 1500, 1)
X0, Y0, RW, RH = 480, 340, 620, 520
REGION = BIG.crop((X0, Y0, X0 + RW, Y0 + RH))
QUERY = cm.features(REGION, max_side=None, suppress=False, upsample_below=None)


def _localised(fit: cm.Fit, g: float, tx: float, ty: float) -> bool:
    cx, cy = RW / 2, RH / 2
    err = np.hypot(fit.scale * cx + fit.shift[0] - (g * cx + tx), fit.scale * cy + fit.shift[1] - (g * cy + ty))
    return abs(fit.scale / g - 1) <= 0.1 and err <= 0.05 * g * max(RW, RH)


def test_region_found_inside_the_larger_image_shown_downscaled_and_marked():
    for g in (0.6, 0.25, 0.12):
        ref = BIG.resize((round(BIG.width * g), round(BIG.height * g)), Image.LANCZOS)
        ImageDraw.Draw(ref).ellipse((X0 * g + 20 * g, Y0 * g + 20 * g, (X0 + 300) * g, (Y0 + 250) * g),
                                    outline=(255, 0, 0), width=3)         # a marked area across the region
        fit = cm.match(QUERY, cm.features(jpeg(ref)))
        assert fit.score >= cm.MIN_INLIERS and _localised(fit, g, X0 * g, Y0 * g), (g, fit)


def test_crop_of_the_region_found_inside_it():
    tile = REGION.crop((100, 80, 100 + 300, 80 + 260)).resize((150, 130), Image.LANCZOS)    # half size
    fit = cm.match(QUERY, cm.features(jpeg(tile)))
    assert fit.score >= cm.MIN_INLIERS and abs(fit.scale - 0.5) < 0.05
    assert abs(fit.shift[0] + 50) < 6 and abs(fit.shift[1] + 40) < 6         # ref = 0.5 * (query - (100, 80))


def test_unrelated_texture_is_not_matched():
    other = texture(1300, 1500, 2)
    for g in (1.0, 0.3):
        ref = jpeg(other.resize((round(other.width * g), round(other.height * g)), Image.LANCZOS))
        assert cm.match(QUERY, cm.features(ref)).score < cm.MIN_INLIERS


def test_window_hashes_ignore_brightness_and_contrast():
    p = np.random.default_rng(3).random((20, cm.SAMPLE, cm.SAMPLE)).astype(np.float32)
    h = cm.window_hashes(p)
    assert h.dtype == np.uint64 and len(set(h.tolist())) == 20
    assert (cm.window_hashes(0.4 * p + 0.3) == h).all()
    assert (h >> np.uint64(63) == 0).all()                                    # 63 bits: the top bit is never set


def test_windows_stay_inside_the_image_and_features_round_trip():
    f = cm.features(REGION, max_side=None, suppress=False, upsample_below=None)
    half = cm.WIN_SIGMAS * f.sigma / 2
    assert len(f) > 100 and (f.xy[:, 0] - half >= -1e-3).all() and (f.xy[:, 1] - half >= -1e-3).all()
    assert (f.xy[:, 0] + half <= RW + 1e-3).all() and (f.xy[:, 1] + half <= RH + 1e-3).all()
    back = cm.Features.from_arrays(f.arrays("q_"), "q_")
    assert back.size == f.size and (back.hash == f.hash).all() and np.allclose(back.xy, f.xy)
    i, j = cm.candidate_pairs(f.hash, f.hash, 0)
    assert len(i) >= len(f) and set(zip(i.tolist(), j.tolist())) >= {(k, k) for k in range(len(f))}
