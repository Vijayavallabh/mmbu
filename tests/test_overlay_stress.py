"""eval.overlay_stress (S7): each variant style changes only the pixels its spec names, rows match records by
build_msv's key, the evidence picks the drawn region, renders are deterministic, and the report math (cost sign, CI
ordering, trigger, flags). Synthetic images only: no dataset file is read and no image is looked at."""
import hashlib
import json
import random

import numpy as np
import pytest
from PIL import Image

from data_engine.harness_view import ViewConfig, storage_resize
from data_engine.overlay import OverlayStyle, _contour, draw_boxes, draw_mask
from data_engine.render import load_image
from eval import overlay_stress as S

SIZE = (96, 80)                                    # (W, H)
BOX = [20.4, 15.7, 40.2, 30.6]                     # [x, y, w, h], float as storage_resize leaves it
IDS = [f"toyset-{i:016x}" for i in range(12)]      # several ids: several per-row thicknesses / control styles


def _texture(size=SIZE, seed=0) -> Image.Image:
    """Mid-grey noise (60..190 per channel): every style colour and the 0.35 cyan blend change every pixel they touch."""
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(60, 191, size=(size[1], size[0], 3), dtype=np.uint8))


def _smooth(size, seed=0) -> Image.Image:
    """Low-frequency texture (blocks of noise, upsampled): JPEG keeps it, so evidence ratios are meaningful."""
    rng = np.random.default_rng(seed)
    small = Image.fromarray(rng.integers(70, 180, size=(size[1] // 16 + 1, size[0] // 16 + 1, 3), dtype=np.uint8))
    return small.resize(size, Image.BICUBIC)


def _changed(a: Image.Image, b: Image.Image) -> np.ndarray:
    return (np.asarray(a).astype(int) != np.asarray(b).astype(int)).any(axis=2)


def _ellipse(size=SIZE, cx=48, cy=40, rx=25, ry=18) -> np.ndarray:
    yy, xx = np.indices((size[1], size[0]))
    return ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1


def _jpeg_roundtrip(img: Image.Image, q: int = 80) -> np.ndarray:
    import io
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=q)
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))


# --- styles: pixels changed only where the spec says -------------------------------------------------------------------
@pytest.mark.parametrize("item_id", IDS)
def test_box_styles_change_only_their_pixels(item_id):
    clean = _texture()
    t = S.stress_thickness(item_id, "box")
    outline, fill = S.box_outline(BOX, SIZE, t), S.box_fill(BOX, SIZE)
    x0, y0, x1, y1 = S.bounds(fill)
    assert (x0, y0, x1, y1) == (20, 15, 59, 45)    # PIL truncates [x, y, x + w - 1, y + h - 1]
    imgs = {v: S.render_variant(clean, "box", BOX, v, item_id) for v in S.VARIANTS}
    # control: the training style (draw_boxes with the row's sampled style), outline pixels only
    img, s7 = imgs["control"]
    st = S.control_style(item_id, "box")
    assert s7["thickness"] == st.thickness and s7["style"] == {"color": list(st.color), "mode": "outline"}
    assert np.array_equal(_changed(img, clean), S.box_outline(BOX, SIZE, st.thickness))
    assert np.array_equal(np.asarray(img), np.asarray(draw_boxes(clean, [BOX], st)))
    # white: exactly the width-t outline, painted white
    img, s7 = imgs["white"]
    ch = _changed(img, clean)
    assert np.array_equal(ch, outline) and (np.asarray(img)[ch] == 255).all() and s7["thickness"] == t
    # dashed: red on the outline AND the checker only, with gaps along every side
    img, s7 = imgs["dashed"]
    d = S.dash_period(SIZE)
    assert d == 4 and s7["style"]["dash_px"] == d
    ch = _changed(img, clean)
    assert np.array_equal(ch, outline & S.checker(SIZE, d))
    assert (np.asarray(img)[ch] == [255, 0, 0]).all()
    for line in (ch[y0, x0:x1 + 1], ch[y1, x0:x1 + 1], ch[y0:y1 + 1, x0], ch[y0:y1 + 1, x1]):
        assert line.any() and not line.all()       # dashes and gaps on each side
    assert ch[y0, x0:x1 + 1].sum() <= (x1 - x0 + 1 + 2 * d) // 2 + d
    # cyanfill: every pixel of the rectangle (boundary included) blended at 0.35, nothing outside, no outline colour
    img, s7 = imgs["cyanfill"]
    ch = _changed(img, clean)
    assert np.array_equal(ch, fill) and s7["thickness"] is None
    a = np.asarray(clean).astype(np.float32)
    expect = ((1 - S.CYAN_ALPHA) * a[fill] + S.CYAN_ALPHA * np.array(S.CYAN, np.float32)).clip(0, 255).astype(np.uint8)
    assert np.array_equal(np.asarray(img)[fill], expect)
    # yellowouter: outline pixels near the four corners only; the middle of every side untouched
    img, s7 = imgs["yellowouter"]
    ch = _changed(img, clean)
    aw, ah = s7["style"]["arm_px"]
    assert (aw, ah) == (max(3, round(0.25 * (x1 - x0 + 1))), max(3, round(0.25 * (y1 - y0 + 1))))
    assert (ch <= outline).all() and ch.sum() < outline.sum() and (np.asarray(img)[ch] == [255, 255, 0]).all()
    ys, xs = np.nonzero(ch)
    near_x = np.minimum(xs - x0, x1 - xs) < aw
    near_y = np.minimum(ys - y0, y1 - ys) < ah
    assert (near_x | near_y).all()
    for (cx, cy) in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):
        assert ch[cy, cx]                           # every corner bracketed
    mx, my = (x0 + x1) // 2, (y0 + y1) // 2
    assert not ch[y0, mx] and not ch[y1, mx] and not ch[my, x0] and not ch[my, x1]
    assert not ch[~fill].any()                      # never outside the rectangle (no box here is thinner than 2t)


@pytest.mark.parametrize("item_id", IDS)
def test_mask_styles_change_only_their_pixels(item_id):
    clean, mask = _texture(), _ellipse()
    t = S.stress_thickness(item_id, "mask")
    contour = _contour(mask, t)
    imgs = {v: S.render_variant(clean, "mask", mask, v, item_id) for v in S.VARIANTS}
    img, s7 = imgs["control"]
    st = S.control_style(item_id, "mask")
    assert np.array_equal(np.asarray(img), np.asarray(draw_mask(clean, mask, st)))
    assert (_changed(img, clean) <= mask).all() and s7["style"]["mode"] == st.mode
    img, _ = imgs["white"]                          # white contour only: interior and outside untouched
    ch = _changed(img, clean)
    assert np.array_equal(ch, contour) and (np.asarray(img)[ch] == 255).all()
    assert not ch[mask & ~contour].any()
    img, s7 = imgs["dashed"]                        # red contour on the checker only, with gaps
    ch = _changed(img, clean)
    assert np.array_equal(ch, contour & S.checker(SIZE, s7["style"]["dash_px"]))
    assert ch.any() and (contour & ~ch).any() and (np.asarray(img)[ch] == [255, 0, 0]).all()
    img, _ = imgs["cyanfill"]                       # fill inside the mask only, no contour colour
    ch = _changed(img, clean)
    assert np.array_equal(ch, mask)
    a = np.asarray(clean).astype(np.float32)
    expect = ((1 - S.CYAN_ALPHA) * a[mask] + S.CYAN_ALPHA * np.array(S.CYAN, np.float32)).clip(0, 255).astype(np.uint8)
    assert np.array_equal(np.asarray(img)[mask], expect)
    img, s7 = imgs["yellowouter"]                   # a band of width k outside the mask; the region itself untouched
    k = max(2, 2 * t)
    assert s7["style"]["band_px"] == k
    ch = _changed(img, clean)
    assert not ch[mask].any() and np.array_equal(np.asarray(img)[mask], np.asarray(clean)[mask])
    from scipy.ndimage import distance_transform_edt
    dist = distance_transform_edt(~mask)
    assert np.array_equal(ch, ~mask & (dist <= k)) and (np.asarray(img)[ch] == [255, 255, 0]).all()
    ring = ~mask & (dist <= 1)                      # the pixels touching the mask are all marked
    assert ring.any() and ch[ring].all() and not ch[dist > k].any()


def test_outer_band_of_a_square_has_width_k():
    m = np.zeros((40, 40), bool)
    m[10:20, 10:20] = True
    band = S.outer_band(m, 3)
    assert band[15, 7:10].all() and not band[15, 6] and band[15, 20:23].all() and not band[15, 23]
    assert not (band & m).any() and not S.outer_band(np.zeros((5, 5), bool), 2).any()


def test_box_geometry_matches_pil_rasterization():
    rng = random.Random(3)
    for _ in range(200):
        w, h = rng.uniform(1, 40), rng.uniform(1, 30)
        box = [rng.uniform(0, 90 - w), rng.uniform(0, 75 - h), w, h]
        b = S.bounds(S.box_fill(box, SIZE))
        x0, y0, x1, y1 = S.rect_xy(box)
        assert b == (int(x0), int(y0), int(x1), int(y1))
        band = S.rect_band(b, (SIZE[1], SIZE[0]))
        assert (S.box_outline(box, SIZE, 1) <= band).all()       # the 1-px outline lies on the band's centre line
    assert not S.drawable([5.0, 5.0, 0.6, 3.0]) and S.drawable([5.0, 5.0, 1.0, 1.0])


# --- rows and records ---------------------------------------------------------------------------------------------------
def test_item_key_is_build_msv_key_and_rows_match_records():
    assert S.item_key("toyset", "imgs/a.png", "box") == hashlib.sha1(b"toyset|imgs/a.png|grounded_box").hexdigest()[:16]
    assert S.item_key("toyset", "imgs/a.png", "mask") == hashlib.sha1(b"toyset|imgs/a.png|grounded_mask").hexdigest()[:16]
    det, seg = "fine-grained classification (from detection) | toyset", "fine-grained classification (from segmentation) | toyset"
    rows = [{"id": f"toyset-{S.item_key('toyset', 'imgs/a.png', 'box')}", "task": det},
            {"id": f"toyset-{S.item_key('toyset', 'imgs/a.png', 'mask')}", "task": seg},
            {"id": f"toyset-{S.item_key('toyset', 'imgs/b.png', 'mask')}", "task": seg},
            {"id": f"toyset-{S.item_key('toyset', 'imgs/zz.png', 'box')}", "task": det}]
    assert [S.row_kind(r) for r in rows] == ["box", "mask", "mask", "box"]
    assert S.row_kind({"task": "classification | toyset"}) is None
    assert S.row_kind({"task": "object detection | toyset"}) is None
    recs = [{"relpath": "imgs/a.png", "n": 1}, {"relpath": "imgs/b.png", "n": 2}, {"relpath": "imgs/b.png", "n": 3},
            {"relpath": "imgs/c.png", "n": 4}]
    m = S.match_records(rows, recs, "toyset")
    assert [r["n"] for r in m[rows[0]["id"]]] == [1] and [r["n"] for r in m[rows[1]["id"]]] == [1]
    assert [r["n"] for r in m[rows[2]["id"]]] == [2, 3]          # a relpath repeated by adapter parts: both records
    assert rows[3]["id"] not in m                                # record not found
    assert S.match_records(rows, recs, "otherset") == {}         # the key includes the entry id


# --- evidence -----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("thick,color,drawn", [(1, (255, 0, 0), 1), (2, (0, 255, 0), 0), (3, (255, 0, 0), 2),
                                               (4, (0, 255, 0), 1)])
def test_box_evidence_picks_the_drawn_box(thick, color, drawn):
    size = (256, 192)
    clean = _smooth(size, seed=thick)
    boxes = [[20.3, 30.2, 60.0, 40.0], [120.7, 40.5, 50.2, 70.0], [60.0, 120.0, 90.0, 50.0]]
    stored = _jpeg_roundtrip(draw_boxes(clean, [boxes[drawn]], OverlayStyle(color, thick, "outline", 1.0)), 75)
    regions = [S.bounds(S.box_fill(b, size)) for b in boxes]
    ev = S.evidence(stored, [np.asarray(clean)], regions, [0, 0, 0], "box")
    assert ev["status"] == "ok" and ev["chosen"] == drawn, ev
    assert ev["best_ratio"] >= S.MIN_RATIO["box"] and ev["sep"] >= S.MIN_SEP and ev["n_candidates"] == 3
    # an identical second candidate cannot be separated; an image without the overlay has no evidence
    ev2 = S.evidence(stored, [np.asarray(clean)], [regions[drawn], regions[drawn]], [0, 0], "box")
    assert ev2["status"] == "ambiguous" and ev2["sep"] == 1.0
    ev3 = S.evidence(_jpeg_roundtrip(clean, 75), [np.asarray(clean)], regions, [0, 0, 0], "box")
    assert ev3["status"] == "low_evidence" and ev3["best_ratio"] < S.MIN_RATIO["box"]


def test_choose_rules():
    assert S.choose([5.0], 2.0) == (0, "", None)
    assert S.choose([1.9], 2.0)[1] == "low_evidence"
    assert S.choose([2.0, 3.0], 2.0)[:2] == (1, "")              # 3 / 2 = 1.5 separates
    assert S.choose([2.1, 3.0], 2.0)[1] == "ambiguous"
    assert S.choose([1.6], 1.5)[0] == 0 and S.choose([1.4], 1.5)[1] == "low_evidence"


def _entry(role=None):
    e = {"id": "toyset", "labels": [{"native": "Nodule", "target": "nodule"}, {"native": "Cyst", "target": "cyst"},
                                    {"native": "Organ A", "target": "organ a"}, {"native": "Organ B", "target": "organ b"},
                                    {"native": "Organ B2", "target": "organ b", "renderings": ["organ b (variant)"]}]}
    if role:
        e["role"] = role
    return e


def _box_case(tmp_path, split="holdout", stored_size=None, drawn=1):
    """A record and its MSV row as build_msv makes them: storage_resize -> draw_boxes -> JPEG."""
    src = tmp_path / "src" / "a.png"
    src.parent.mkdir(parents=True, exist_ok=True)
    _smooth((640, 480), seed=7).save(src)
    rec = {"dataset_id": "toyset", "image": str(src), "relpath": "imgs/a.png", "split": split, "group": "g1",
           "boxes": [[30, 40, 100, 80], [300, 200, 120, 90], [400, 50, 60, 60], [100, 300, 80, 70]],
           "box_labels": ["Nodule", "Nodule", "Cyst", "Nodule"], "mask": None, "mask_labels": []}
    img, sboxes = storage_resize(load_image(src), [tuple(b) for b in rec["boxes"]], ViewConfig(native_prob=0.0),
                                 random.Random(0))
    stored = draw_boxes(img, [sboxes[drawn]], OverlayStyle((255, 0, 0), 2, "outline", 1.0))
    if stored_size:
        stored = stored.resize(stored_size)
    key = S.item_key("toyset", rec["relpath"], "box")
    path = tmp_path / "msv" / "images" / "toyset" / f"{key}.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    stored.save(path, format="JPEG", quality=77)
    row = {"id": f"toyset-{key}", "dataset_id": "toyset", "group": "g1", "msv_split": "id",
           "task": "fine-grained classification (from detection) | toyset", "answer": "nodule", "synonyms": [],
           "options": ["A) nodule", "B) cyst", "C) None of the above"], "question": "Which finding is marked?",
           "image": str(path)}
    return row, rec, sboxes


def test_process_row_rebuilds_the_drawn_box_and_writes_five_deterministic_variants(tmp_path):
    row, rec, sboxes = _box_case(tmp_path, drawn=1)
    res = S.process_row(row, "box", [rec], _entry(), tmp_path / "out")
    assert res["status"] == "built", res
    assert res["region"]["box"] == [round(v, 3) for v in sboxes[1]] and res["evidence"]["n_candidates"] == 3
    assert set(res["rows"]) == set(S.VARIANTS)
    qs = {r["s7"]["jpeg_q"] for r in res["rows"].values()}
    assert qs == {S.jpeg_quality(row["id"])}                     # one JPEG quality for all variants of a row
    for v, r in res["rows"].items():
        assert {k: x for k, x in r.items() if k not in ("image", "s7")} == {k: x for k, x in row.items() if k != "image"}
        assert r["image"] == str(tmp_path / "out" / v / "images" / "toyset" / f"{row['id'].split('-', 1)[1]}.jpg")
        assert list(r["s7"]) == ["variant", "kind", "thickness", "jpeg_q", "style"] and r["s7"]["kind"] == "box"
        with Image.open(r["image"]) as im:
            assert im.size == (512, 384) and im.format == "JPEG"
    again = S.process_row(row, "box", [rec], _entry(), tmp_path / "out2")    # same id -> same bytes
    for v in S.VARIANTS:
        a, b = res["rows"][v]["image"], again["rows"][v]["image"]
        assert open(a, "rb").read() == open(b, "rb").read()
    imgs = {v: open(res["rows"][v]["image"], "rb").read() for v in S.VARIANTS}
    assert len(set(imgs.values())) == len(S.VARIANTS)


def test_process_row_exclusions(tmp_path):
    row, rec, _ = _box_case(tmp_path)
    assert S.process_row(row, "box", [], _entry(), None)["reason"] == "record_not_found"
    train = dict(rec, split="train")
    assert S.process_row(row, "box", [train], _entry(), None)["reason"] == "not_holdout"
    assert S.process_row(row, "box", [train], _entry(role="msv_ood"), None)["status"] == "built"   # OOD: any split
    assert S.process_row(dict(row, answer="tumour"), "box", [rec], _entry(), None)["reason"] == "no_candidate"
    row2, rec2, _ = _box_case(tmp_path / "b", stored_size=(500, 375))
    assert S.process_row(row2, "box", [rec2], _entry(), None)["reason"] == "size_mismatch"
    # the clean image without any overlay as the stored image: no evidence
    src = load_image(rec["image"])
    plain, _ = storage_resize(src, [], ViewConfig(native_prob=0.0), random.Random(0))
    plain.save(row["image"], format="JPEG", quality=80)
    assert S.process_row(row, "box", [rec], _entry(), None)["reason"] == "low_evidence"


def test_process_row_mask_picks_the_drawn_label_among_labels_with_one_answer(tmp_path):
    src = tmp_path / "a.png"
    _smooth((640, 480), seed=11).save(src)
    lm = np.zeros((480, 640), np.uint8)
    lm[60:200, 80:260] = 1                                       # Organ A
    lm[250:420, 300:520] = 2                                     # Organ B
    lm[80:180, 400:600] = 3                                      # Organ B2 (same target as Organ B)
    mpath = tmp_path / "a_mask.png"
    Image.fromarray(lm).save(mpath)
    rec = {"dataset_id": "toyset", "image": str(src), "relpath": "imgs/a.png", "split": "holdout", "group": "g1",
           "boxes": [], "box_labels": [], "mask": str(mpath), "mask_values": {"1": "Organ A", "2": "Organ B",
                                                                               "3": "Organ B2"},
           "mask_labels": ["Organ A", "Organ B", "Organ B2"]}
    from data_engine.render import _region_mask, _resize_mask
    img, _ = storage_resize(load_image(src), [], ViewConfig(native_prob=0.0), random.Random(0))
    m = _resize_mask(_region_mask(rec, {"Organ B2"}, (640, 480)), img.size)
    key = S.item_key("toyset", rec["relpath"], "mask")
    path = tmp_path / f"{key}.jpg"
    draw_mask(img, m, OverlayStyle((255, 0, 0), 2, "fill", 0.3)).save(path, format="JPEG", quality=72)
    row = {"id": f"toyset-{key}", "dataset_id": "toyset", "group": "g1", "msv_split": "id",
           "task": "fine-grained classification (from segmentation) | toyset", "answer": "organ b", "synonyms": [],
           "options": ["A) organ a", "B) organ b", "C) None of the above"], "question": "Which organ is marked?",
           "image": str(path)}
    res = S.process_row(row, "mask", [rec], _entry(), tmp_path / "out")
    assert res["status"] == "built" and res["region"]["label"] == "Organ B2" and res["evidence"]["n_candidates"] == 2
    assert res["evidence"]["sep"] >= S.MIN_SEP and res["evidence"]["best_ratio"] >= S.MIN_RATIO["mask"]
    out = np.asarray(Image.open(res["rows"]["yellowouter"]["image"]).convert("RGB")).astype(int)
    base = np.asarray(img).astype(int)
    assert np.abs(out[m] - base[m]).mean() < 4                    # the marked region itself keeps its pixels (JPEG only)
    assert S.process_row(dict(row, answer="organ c"), "mask", [rec], _entry(), None)["reason"] == "no_candidate"


def test_render_is_deterministic_per_id():
    clean, mask = _texture(), _ellipse()
    for kind, region in (("box", BOX), ("mask", mask)):
        for v in S.VARIANTS:
            a = S.encode_jpeg(S.render_variant(clean, kind, region, v, IDS[3])[0], S.jpeg_quality(IDS[3]))
            b = S.encode_jpeg(S.render_variant(clean, kind, region, v, IDS[3])[0], S.jpeg_quality(IDS[3]))
            assert a == b
    assert S.jpeg_quality(IDS[0]) == random.Random("s7-q|" + IDS[0]).randint(70, 95)
    assert S.stress_thickness(IDS[0], "mask") == random.Random("s7-t|" + IDS[0]).choice([1, 2, 2, 3])
    assert {S.jpeg_quality(i) for i in IDS} != {S.jpeg_quality(IDS[0])}   # varies between rows


# --- report math ----------------------------------------------------------------------------------------------------------
def _scores(pattern: dict[str, list[int]], parsed=None) -> dict:
    return {v: {f"i{j}": (c, True if parsed is None else parsed[j]) for j, c in enumerate(cs)} for v, cs in pattern.items()}


def test_report_cost_sign_ci_trigger_and_flags():
    n = 40                                                       # 20 box rows, then 20 mask rows
    kinds = {f"i{j}": "box" if j < 20 else "mask" for j in range(n)}
    datasets = {f"i{j}": "d1" if j % 2 else "d2" for j in range(n)}
    ctl = [1] * 30 + [0] * 10                                    # control: 20/20 box, 10/20 mask
    white = [0] * 12 + [1] * 8 + ctl[20:]                        # loses 12 box rows: cost 12/40 = 0.30 overall, 0.60 box
    dashed = list(ctl)                                           # cost 0
    cyan = list(ctl[:30]) + [1] * 10                             # better than control: negative cost
    yellow = [0] + ctl[1:]                                       # loses one box row: cost exactly 1/40 = 0.025
    orig = [0, 0] + ctl[2:]                                      # control 2 rows better than the stored images
    sc = _scores({"original": orig, "control": ctl, "white": white, "dashed": dashed, "cyanfill": cyan,
                  "yellowouter": yellow})
    out = S.summarize_run(sc, kinds, datasets, n_boot=2000)
    c = out["cost"]
    assert c["white"]["overall"]["cost"] == 0.3 and c["white"]["box"]["cost"] == 0.6 and c["white"]["mask"]["cost"] == 0
    assert c["dashed"]["overall"]["cost"] == 0 and c["cyanfill"]["overall"]["cost"] == -0.25
    assert c["white"]["overall"]["lost"] == 12 and c["cyanfill"]["overall"]["gained"] == 10
    for cells in list(c.values()) + [out["fidelity"]]:
        for cell in cells.values():
            lo, hi = cell["ci95"]
            assert lo <= cell["cost"] <= hi
    assert c["white"]["box"]["ci95"][0] > 0 and c["cyanfill"]["overall"]["ci95"][1] < 0
    assert out["fidelity"]["overall"]["cost"] == 0.05 and out["fidelity"]["box"]["cost"] == 0.1
    s7 = out["s7"]
    assert s7["tripped"] and s7["tripping_variants"] == ["white"] and s7["max_overall_cost"] == 0.3
    assert [(f["variant"], f["kind"]) for f in s7["flags"]] == [("white", "box")]
    assert out["n_common"] == n and out["variants"]["control"]["acc"] == 0.75
    assert out["variants"]["white"]["by_kind"]["box"] == {"n": 20, "correct": 8, "parse_ok": 20, "acc": 0.4}
    assert out["variants"]["control"]["by_dataset"]["d1"] == [20, 15, 0.75, 20]


def test_trigger_threshold_is_inclusive_and_flags_need_a_positive_ci_lower_bound():
    n = 20
    kinds = {f"i{j}": "box" if j < 10 else "mask" for j in range(n)}
    ds = {f"i{j}": "d" for j in range(n)}
    ctl = [1] * n
    one = [0] + [1] * (n - 1)                                    # cost 1/20 = 0.05 exactly: trips (>=); box cell 0.1
    sc = _scores({"control": ctl, "white": one, "dashed": ctl, "cyanfill": ctl, "yellowouter": ctl})
    s7 = S.summarize_run(sc, kinds, ds, n_boot=2000)["s7"]
    assert s7["tripped"] and s7["tripping_variants"] == ["white"]
    assert s7["flags"] == []                                     # one lost row: the box cell's CI reaches 0
    below = [0] + [1] * 39                                       # 1/40 = 0.025 < 0.05: no trip
    kinds40 = {f"i{j}": "box" for j in range(40)}
    sc = _scores({"control": [1] * 40, "white": below, "dashed": [1] * 40, "cyanfill": [1] * 40,
                  "yellowouter": [1] * 40})
    s7 = S.summarize_run(sc, kinds40, {i: "d" for i in kinds40}, n_boot=2000)["s7"]
    assert not s7["tripped"] and s7["flags"] == [] and s7["max_overall_cost"] == 0.025
    assert S.at_least({"n": 20, "cost_x_n": 1}) and not S.at_least({"n": 21, "cost_x_n": 1})


def test_paired_common_ids_and_parse_counts():
    kinds = {"a": "box", "b": "box", "c": "mask"}
    ds = {"a": "d", "b": "d", "c": "d"}
    sc = {"control": {"a": (1, True), "b": (1, True), "c": (0, False)},
          "white": {"a": (0, True), "c": (0, True)}}                 # 'b' not predicted for white: not paired
    out = S.summarize_run(sc, kinds, ds, n_boot=500)
    assert out["n_common"] == 2 and out["not_common"] == {"control": 1, "white": 0}
    assert out["cost"]["white"]["overall"]["n"] == 2 and out["cost"]["white"]["overall"]["cost"] == 0.5
    assert out["variants"]["control"]["parse_ok"] == 2 and out["variants"]["control"]["parse_rate"] == round(2 / 3, 5)
    assert out["s7"]["tripped"] is None                          # needs all four stress variants


def test_boot_ci_is_seeded():
    d = [1, 0, 0, 1, 1, 0, 1, 1, 0, 0] * 5
    assert S.boot_ci(d, "x", 1000) == S.boot_ci(d, "x", 1000)
    assert S.boot_ci([0] * 30, "x", 1000) == [0.0, 0.0]


def test_score_preds_exact_match_judge_cache_and_pending():
    from eval.harness_replica.official_parse import parse_pass1
    from eval.harness_replica.official_score import VerdictCache, judge_prompt
    from eval.harness_replica.prompts import PASS1_ANSWER_KEY
    item = {"id": "x1", "task": "fine-grained classification (from detection) | toyset", "answer": "nodule",
            "synonyms": ["lung nodule"], "options": ["A) nodule", "B) cyst", "C) None of the above"], "question": "q"}
    items = {"x1": item, "x2": dict(item, id="x2"), "x3": dict(item, id="x3")}
    raw = lambda a: json.dumps({PASS1_ANSWER_KEY: a, "rationale": "r"})        # noqa: E731
    preds = [{"id": "x1", "raw": raw("Lung nodule")}, {"id": "x2", "raw": raw("a small nodule")},
             {"id": "x3", "raw": "no json"}, {"id": "zz", "raw": raw("nodule")}]
    cache, pending = VerdictCache(), {}
    out, missing = S.score_preds(items, preds, cache, pending)
    assert out["x1"] == (1, True) and out["x2"] == (0, True) and out["x3"] == (0, False) and "zz" not in out
    assert missing == 1 and list(pending.values()) == ["x2"]
    cache.by_prompt[judge_prompt(items["x2"], parse_pass1(raw("a small nodule"), PASS1_ANSWER_KEY))] = 1
    out, missing = S.score_preds(items, preds, cache, None)
    assert out["x2"] == (1, True) and missing == 0


# --- build -> pending -> report through a synthetic MSV root (eval.msv derived sets) --------------------------------------
def test_build_pending_report_end_to_end(tmp_path, monkeypatch, capsys):
    import os

    import data_engine.registry.ledger as L
    import eval.msv as M
    import eval.strict_rescore as R
    from eval.harness_replica.prompts import PASS1_ANSWER_KEY
    root = tmp_path / "msv"
    monkeypatch.setattr(M, "MSV_ROOT", root)
    row, rec, sboxes = _box_case(tmp_path / "case")
    cls = {"id": "toyset-c1", "dataset_id": "toyset", "group": "g2", "msv_split": "id", "task": "classification | toyset",
           "answer": "nodule", "options": ["A) nodule", "B) None of the above"], "question": "q", "image": row["image"]}
    lost = dict(row, id="toyset-0000000000000000")               # a grounded row whose record is gone
    lines = "".join(json.dumps(r) + "\n" for r in (cls, row, lost))
    (root / "v1cu").mkdir(parents=True)
    for name in ("items_f.jsonl", "items_f_f2.jsonl"):
        (root / "v1cu" / name).write_text(lines)
    monkeypatch.setattr(L, "load_entries", lambda: {"toyset": _entry()})
    monkeypatch.setattr(L, "load_ledger", lambda: {"toyset": {"status": "approved"}})
    monkeypatch.setattr(S, "dataset_records", lambda entry, raw_root, work_root, stats: ([rec], "compact", None))
    out = tmp_path / "s7"
    umask = os.umask(0o022)
    os.umask(umask)
    rep = S.build(root / "v1cu" / "items_f.jsonl", out, workers=1)        # a raw name is read as its filtered copy
    assert os.umask(umask) == umask                                       # restored
    assert rep["items_source"] == str(root / "v1cu" / "items_f_f2.jsonl")
    assert rep["counts"]["base"] == 2 and rep["counts"]["built"] == 1
    assert rep["counts"]["excluded_by_reason_dataset"] == {"record_not_found": {"toyset": 1}}
    assert rep["input_sha256"] == hashlib.sha256(lines.encode()).hexdigest()
    assert set(rep["style_spec"]) >= set(S.VARIANTS) and rep["per_variant"]["white"]["rows"] == 1
    assert (os.stat(out / "white" / "items.jsonl").st_mode & 0o777) == 0o600
    for v in S.VARIANTS:
        assert M.decide(out / v / "items.jsonl").kind == "derived"         # run_official reads it as a derived set
    ev = [json.loads(x) for x in open(out / "evidence.jsonl")]
    assert [e["status"] for e in ev] == ["built", "excluded"] and "rows" not in ev[0]
    with pytest.raises(SystemExit, match="already holds an S7 build"):
        S.build(root / "v1cu" / "items_f_f2.jsonl", out, workers=1)
    # predictions: control and dashed right (dashed in words the judge must see), white wrong, others right
    ev_root = tmp_path / "eval"
    monkeypatch.setattr(R, "EVAL", ev_root)
    ans = lambda a: json.dumps({PASS1_ANSWER_KEY: a, "rationale": "r"})   # noqa: E731
    said = {"original": "nodule", "control": "nodule", "white": "cyst", "dashed": "a small nodule",
            "cyanfill": "nodule", "yellowouter": "nodule"}
    for v, a in said.items():
        p = S.preds_path("toyrun", v)
        p.parent.mkdir(parents=True)
        p.write_text(json.dumps({"id": row["id"], "raw": ans(a)}) + "\n" + json.dumps({"id": cls["id"], "raw": ans("x")})
                     + "\n")
    pend = tmp_path / "pending.jsonl"
    assert S.main(["pending", "--runs", "toyrun", "--s7", str(out), "--out", str(pend)]) == 0
    reqs = [json.loads(x) for x in open(pend)]
    assert len(reqs) == 2 and {r["id"].split("#")[0] for r in reqs} == {row["id"]}   # 'cyst' and 'a small nodule'
    with pytest.raises(SystemExit, match="2 judge verdicts missing"):
        S.report(["toyrun"], out, [])
    ver = tmp_path / "verdicts.jsonl"
    ver.write_text("".join(json.dumps({"id": r["id"], "verdict": int("small" in r["prompt"])}) + "\n" for r in reqs))
    rep = S.report(["toyrun"], out, [f"{pend},{ver}"], n_boot=200)
    run = rep["runs"]["toyrun"]
    assert run["n_common"] == 1 and run["variants"]["dashed"]["acc"] == 1.0 and run["variants"]["white"]["acc"] == 0.0
    assert run["cost"]["white"]["overall"]["cost"] == 1.0 and run["fidelity"]["overall"]["cost"] == 0.0
    assert run["s7"]["tripped"] and run["s7"]["flags"] == [{"variant": "white", "kind": "box", "cost": 1.0,
                                                          "ci95": [1.0, 1.0], "n": 1}]
    assert "S7 TRIPS" in S.format_report(rep)


def test_dataset_records_prefers_compact_and_cleans_up_a_failed_fallback(tmp_path, monkeypatch):
    from collections import Counter

    import data_engine.adapters.core as C
    calls = []

    def fake(entry, raw, work, stats, source="auto"):
        calls.append(source)
        if source == "compact" and entry["id"] == "has_cache":
            yield {"relpath": "a.png"}
            return
        if source == "compact":
            raise C.AdapterError("no compact cache")
        work.mkdir(parents=True)                                  # the adapter extracts, then fails
        (work / "x.bin").write_bytes(b"x")
        raise RuntimeError("raw files released")
        yield                                                     # noqa: unreachable (generator)
    monkeypatch.setattr(C, "iter_dataset", fake)
    e1 = {"id": "has_cache", "source": {"download_group": "g"}}
    assert S.dataset_records(e1, tmp_path / "raw", tmp_path / "work", Counter()) == ([{"relpath": "a.png"}], "compact",
                                                                                     None)
    e2 = {"id": "no_cache", "source": {"download_group": "g2"}}
    recs, source, work = S.dataset_records(e2, tmp_path / "raw", tmp_path / "work", Counter())
    assert recs == [] and source.startswith("unavailable: RuntimeError") and work is None
    assert not (tmp_path / "work" / "no_cache").exists() and calls == ["compact", "compact", "auto"]
    res = S._dataset_job((e2, [{"id": "no_cache-1", "dataset_id": "no_cache",
                                "task": "fine-grained classification (from detection) | no_cache"}],
                          str(tmp_path / "out"), str(tmp_path / "raw"), str(tmp_path / "work")))
    assert [r["reason"] for r in res["results"]] == ["records_unavailable"]
