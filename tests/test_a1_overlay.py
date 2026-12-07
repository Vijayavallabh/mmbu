"""Arm A1 overlay re-render (data_engine.a1_overlay): synthetic images and records only."""
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import data_engine.render as R
from data_engine import a1_overlay as A
from data_engine import overlay as O
from data_engine.harness_view import ViewConfig
from data_engine.tasks import build as B
from data_engine.tasks import templates as T
from eval.harness_replica.parsers import extract_json, extract_tags, strip_think
from eval.harness_replica.prompts import (DEV_CARD_SYSTEM, JSON_CONTAINERS, SUFFIX_DETECTION, SUFFIX_MULTI,
                                          SUFFIX_SINGLE, TaskKind)

PLAIN = ViewConfig(native_prob=0.0, pad_prob=0.0, pre_resize_prob=0.0, jpeg_prob=0.0)
ENTRY = {"id": "toy", "name": "toy", "mmbu_source_risk": "none",
         "labels": [{"native": n, "target": n, "provenance": "x"} for n in ("polyp", "instrument")],
         "question": {"options_name": "finding", "context": "A white-light endoscopy image of the human colon"},
         "tasks": [{"type": "grounded_box"}, {"type": "grounded_mask"}],
         "metadata": {"medical_domain": ["gastroenterology"], "modality": "endoscopy",
                      "submodality": "white-light endoscopy", "specimen": "homo sapiens", "body_part": "colon",
                      "stain": None, "provenance": "x"}}
IDS = [f"{i:020x}" for i in range(3000)]


def _rec(tmp_path, size=(1024, 768)):
    rs = np.random.default_rng(0)
    img = tmp_path / "raw.png"
    Image.fromarray(rs.integers(40, 200, (size[1], size[0], 3), dtype=np.uint8)).save(img)
    mask = np.zeros(size[::-1], np.uint8)
    mask[100:300, 200:400] = 1
    yy, xx = np.mgrid[:size[1], :size[0]]
    mask[(yy - 550) ** 2 / 60 ** 2 + (xx - 750) ** 2 / 140 ** 2 <= 1] = 2       # an ellipse (irregular contour)
    Image.fromarray(mask).save(tmp_path / "mask.png")
    return {"dataset_id": "toy", "image": str(img), "relpath": "raw.png", "group": "g", "official_split": "train",
            "split": "train", "labels": ["instrument", "polyp"],
            "boxes": [[200, 100, 200, 200], [610.4, 490.6, 279.3, 121.7]],
            "box_labels": ["polyp", "instrument"], "mask": str(tmp_path / "mask.png"),
            "mask_values": {"1": "polyp", "2": "instrument"}, "mask_labels": ["instrument", "polyp"], "count": 2,
            "size": list(size), "segments": None}


def _answer(s):
    body = strip_think(s["messages"][-1]["content"])
    if s["container"] == "tags":
        return extract_tags(body).answer
    if s["container"].startswith("json:"):
        return extract_json(body).answer
    return body.rsplit("Answer:", 1)[1].strip()


# ------------------------------------------------------------------------------------------------- the A1 sampler
def test_a1_styles_never_hold_a_forbidden_element_and_cover_the_spec():
    seen = {k: Counter() for k in ("box", "mask")}
    for sid in IDS:
        for kind in ("box", "mask"):
            s = A.a1_style(kind, sid)
            A.check_style(s)                                     # raises on anything outside A1
            assert tuple(s.color) not in A.FORBIDDEN_COLORS.values()
            assert tuple(s.color) not in {(255, 255, 255), (0, 255, 255), (255, 255, 0)}
            assert not any(w in s.mode for w in ("dash", "dot", "bracket", "corner", "outer", "outside"))
            lo, hi = A.BOX_ALPHA if kind == "box" else A.MASK_ALPHA
            assert lo <= s.alpha <= hi
            assert s.thickness in (A.BOX_THICKNESS if kind == "box" else A.MASK_THICKNESS)
            seen[kind].update([("c", s.color_name), ("m", s.mode), ("t", s.thickness)])
    assert {c for k, c in seen["box"] if k == "c"} == set(A.A1_COLORS) == {"red", "green", "blue", "magenta",
                                                                              "orange", "black", "purple"}
    assert A.A1_COLORS["blue"] == (0, 0, 255) and A.A1_COLORS["orange"] == (255, 128, 0)
    assert A.A1_COLORS["purple"] == (128, 0, 255) and A.A1_COLORS["black"] == (0, 0, 0)
    assert {m for k, m in seen["box"] if k == "m"} == {"outline", "fill", "outline+fill"}
    assert {m for k, m in seen["mask"] if k == "m"} == {"contour", "fill", "contour+fill"}
    assert {t for k, t in seen["box"] if k == "t"} == {1, 2, 3, 4, 6, 8}
    assert {t for k, t in seen["mask"] if k == "t"} == {1, 2, 3, 4, 6}
    n = len(IDS)                                                   # weights (loose: 3,000 draws)
    assert abs(seen["box"][("m", "outline")] / n - 0.4) < 0.04 and abs(seen["box"][("m", "fill")] / n - 0.3) < 0.04
    assert abs(seen["mask"][("m", "contour")] / n - 0.35) < 0.04 and abs(seen["mask"][("m", "fill")] / n - 0.35) < 0.04
    for c in A.A1_COLORS:
        assert abs(seen["box"][("c", c)] / n - 1 / 7) < 0.03


def test_check_style_refuses_holdout_elements():
    good = A.a1_style("box", "x")
    for bad in (A.A1Style("box", "white", (255, 255, 255), "outline", 2, 0.3),
                A.A1Style("box", "cyan", (0, 255, 255), "fill", 2, 0.3),
                A.A1Style("mask", "yellow", (255, 255, 0), "contour", 2, 0.3),
                A.A1Style("box", good.color_name, good.color, "dashed", 2, 0.3),
                A.A1Style("box", good.color_name, good.color, "corner brackets", 2, 0.3),
                A.A1Style("mask", good.color_name, good.color, "outer band", 2, 0.3),
                A.A1Style("box", "blue", (0, 128, 255), "outline", 2, 0.3),        # overlay.PALETTE's blue, not A1's
                A.A1Style("box", good.color_name, good.color, "outline", 5, 0.3),
                A.A1Style("mask", good.color_name, good.color, "fill", 2, 0.7)):
        with pytest.raises(A.A1DrawError):
            A.check_style(bad)
    img = Image.new("RGB", (40, 30), (60, 60, 60))
    with pytest.raises(A.A1DrawError):
        A.draw_a1_boxes(img, [(5, 5, 10, 10)], A.A1Style("box", "white", (255, 255, 255), "outline", 2, 0.3))
    with pytest.raises(A.A1DrawError):
        A.draw_a1_mask(img, np.ones((30, 40), bool), A.a1_style("box", "x"))     # a box style on a mask


def test_draw_consumption_equals_the_original_samplers_for_every_branch():
    """The A1 samplers leave the render generator exactly where overlay.sample_box_style / sample_mask_style leave it,
    over enough seeds that every branch of the original samplers (each colour, thickness and mask mode) occurs."""
    branches = {"box": Counter(), "mask": Counter()}
    for seed in range(4000):
        sid = IDS[seed % len(IDS)]
        box, mask = A.a1_samplers(sid)
        for kind, orig, a1 in (("box", O.sample_box_style, box), ("mask", O.sample_mask_style, mask)):
            r_orig, r_a1 = random.Random(seed), random.Random(seed)
            st = orig(r_orig)
            got = a1(r_a1)
            assert r_a1.getstate() == r_orig.getstate()
            assert r_a1.random() == r_orig.random()
            assert got == A.a1_style(kind, sid)                   # the A1 style, not the original one
            branches[kind].update([("c", st.color), ("t", st.thickness), ("m", st.mode)])
    assert {c for k, c in branches["box"] if k == "c"} == {O.PALETTE[c] for c in O.BOX_COLOR_WEIGHTS}
    assert {c for k, c in branches["mask"] if k == "c"} == {O.PALETTE[c] for c in O.MASK_COLOR_WEIGHTS}
    assert {t for k, t in branches["box"] if k == "t"} == {1, 2, 3, 4}
    assert {t for k, t in branches["mask"] if k == "t"} == {1, 2, 3}
    assert {m for k, m in branches["mask"] if k == "m"} == {"contour", "fill", "contour+fill"}


def test_style_and_description_are_deterministic_by_sample_id():
    for sid in IDS[:200]:
        assert A.a1_style("box", sid) == A.a1_style("grounded_box", sid) == A.a1_style("box", str(sid))
        assert A.a1_style("mask", sid) == A.a1_style("grounded_mask", sid)
        assert A.described(sid) == A.described(sid)
        assert A.a1_style("box", sid) == A._a1_style("box", random.Random("a1-style|" + sid))
        assert A.described(sid) == (random.Random("a1-prompt|" + sid).random() < 0.5)
    assert len({A.a1_style("box", s) for s in IDS[:200]}) > 150     # varies with the id
    share = sum(A.described(s) for s in IDS) / len(IDS)
    assert 0.45 < share < 0.55
    # independent of any other generator state
    random.seed(1)
    a = A.a1_style("mask", "abc")
    random.seed(2)
    assert A.a1_style("mask", "abc") == a


# ------------------------------------------------------------------------------------------------------ drawing
def _changed(a: Image.Image, b: Image.Image) -> np.ndarray:
    return np.any(np.asarray(a.convert("RGB")).astype(int) != np.asarray(b.convert("RGB")).astype(int), axis=2)


def _band(rect: np.ndarray, t: int) -> np.ndarray:
    """Pixels of a filled rectangle within t px (Chebyshev) of its border."""
    ys, xs = np.nonzero(rect)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    yy, xx = np.mgrid[:rect.shape[0], :rect.shape[1]]
    d = np.minimum(np.minimum(yy - y0, y1 - yy), np.minimum(xx - x0, x1 - xx))
    return rect & (d < t)


@pytest.mark.parametrize("box", [(10, 12, 30, 20), (10.6, 12.2, 29.7, 19.9), (3.0, 4.0, 2.0, 2.0),
                                 (50.5, 40.5, 1.0, 1.0), (20, 30, 5, 40), (60.2, 5.7, 17.4, 3.1)])
def test_box_drawing_is_confined_to_the_box(box):
    img = Image.new("RGB", (100, 80), (60, 60, 60))
    rect = A.box_region(img.size, [box])
    ys, xs = np.nonzero(rect)
    side = min(ys.max() - ys.min() + 1, xs.max() - xs.min() + 1)
    ref = _changed(img, O.draw_boxes(img, [box], O.OverlayStyle((255, 0, 0), 1, "outline", 1.0)))
    assert ref.sum() and (side < 2 or not (ref & ~rect).any())   # a 1-px outline leaves only a 1-px box (PIL)
    for color in A.A1_COLOR_ORDER:
        for t in A.BOX_THICKNESS:
            for mode in A.BOX_MODES:
                st = A.A1Style("box", color, A.A1_COLORS[color], mode, t, 0.35)
                out = A.draw_a1_boxes(img, [box], st)
                ch = _changed(img, out)
                arr = np.asarray(out).astype(int)
                assert out.size == img.size
                assert not (ch & ~rect).any()                               # nothing outside the box
                if mode == "outline":
                    assert (ch == _band(rect, t)).all()                     # exactly the inner band of width t
                    assert (arr[ch] == A.A1_COLORS[color]).all()
                    pil = O.draw_boxes(img, [box], st)                      # PIL's own outline of width t
                    if 2 * t <= side:                                       # inside the box: A1 = overlay.draw_boxes
                        assert not (_changed(img, pil) & ~rect).any()
                        assert (np.asarray(out) == np.asarray(pil)).all()
                    else:                                                   # PIL may leave the box; A1 is clipped
                        assert (ch == rect).all()                           # (the band is the whole box)
                elif mode == "fill":
                    assert (ch == rect).all()                               # the whole rectangle, translucent
                    want = (0.65 * 60 + 0.35 * np.array(A.A1_COLORS[color], np.float32)).astype(np.uint8)
                    assert (arr[rect] == want).all()
                else:
                    assert (ch == rect).all()
                    assert (arr[_band(rect, t)] == A.A1_COLORS[color]).all()   # opaque outline over the fill
                    inner = rect & ~_band(rect, t)
                    assert not inner.any() or (arr[inner] != A.A1_COLORS[color]).any() or color == "black"


def test_mask_drawing_is_confined_to_the_mask():
    rs = np.random.default_rng(1)
    img = Image.fromarray(rs.integers(30, 220, (90, 120, 3), dtype=np.uint8))
    yy, xx = np.mgrid[:90, :120]
    mask = ((yy - 45) ** 2 / 30 ** 2 + (xx - 60) ** 2 / 45 ** 2 <= 1) | ((yy > 5) & (yy < 12) & (xx > 3) & (xx < 9))
    for color in A.A1_COLOR_ORDER:
        for t in A.MASK_THICKNESS:
            for mode in A.MASK_MODES:
                st = A.A1Style("mask", color, A.A1_COLORS[color], mode, t, 0.5)
                out = A.draw_a1_mask(img, mask, st)
                ch = _changed(img, out)
                arr = np.asarray(out).astype(int)
                contour = O._contour(mask, t)
                assert (contour <= mask).all()                              # the contour lies inside the mask
                assert not (ch & ~mask).any()                               # nothing outside the mask
                if "contour" in mode:
                    assert (arr[contour] == A.A1_COLORS[color]).all()
                if mode == "contour":
                    assert not (ch & ~contour).any()
                if "fill" in mode:
                    body = mask & ~contour if "contour" in mode else mask
                    want = (0.5 * np.asarray(img).astype(np.float32)[body] + 0.5 * np.array(A.A1_COLORS[color],
                                                                                           np.float32))
                    assert (arr[body] == want.clip(0, 255).astype(np.uint8)).all()


def test_runtime_confinement_check_catches_a_leak(monkeypatch):
    img = Image.new("RGB", (40, 30), (60, 60, 60))
    leaky = lambda im, m, s: Image.new("RGB", im.size, (0, 0, 0))     # noqa: E731 - paints everything
    monkeypatch.setattr(O, "draw_mask", leaky)
    m = np.zeros((30, 40), bool)
    m[5:10, 5:10] = True
    with pytest.raises(A.A1DrawError):
        A.draw_a1_mask(img, m, A.A1Style("mask", "red", (255, 0, 0), "fill", 1, 0.3))


# ---------------------------------------------------------------------------------------------- region phrases
def _stems():
    banks = json.loads((Path(B.__file__).with_name("stems_paraphrased.json")).read_text())["banks"]
    for s in list(T.GROUNDED_STEMS) + list(banks["GROUNDED_STEMS"]):
        yield re.sub(r"(?<!the )(?<!The )\bregion \{region\}", "the region {region}", s)     # tasks.build._stem


def _suffixes(kind):
    tk = TaskKind.SEG_MULTI if kind == "grounded_mask" else TaskKind.SINGLE
    return [SUFFIX_MULTI if kind == "grounded_mask" else SUFFIX_SINGLE] \
        + [jc.instruction(tk) for jc in JSON_CONTAINERS] \
        + ["Give a one-sentence rationale, then 'Answer:' followed by the answer."]


def test_region_phrase_replaced_in_every_stem_and_phrase():
    n = 0
    for kind in A.GROUNDED:
        for phrase in A.REGION_PHRASES[kind]:
            for stem in _stems():
                for ctx in ("", "A white-light endoscopy image of the human colon is provided. "):
                    for suffix in _suffixes(kind):
                        q = ctx + stem.format(opt="finding", region=phrase)
                        content = f"<image>{q}\n\n{suffix}"
                        st = A.a1_style(kind, f"id{n}")
                        new_phrase = A.described_phrase(st)
                        out, old, k = A.replace_region_phrase(content, kind, new_phrase)
                        assert old == phrase and k == 1
                        assert out == f"<image>{ctx}{stem.format(opt='finding', region=new_phrase)}\n\n{suffix}"
                        n += 1
    assert n > 1000


def test_described_phrase_names_colour_and_mode():
    assert A.described_phrase(A.A1Style("box", "blue", (0, 0, 255), "outline", 2, 0.3)) == "outlined in blue"
    assert A.described_phrase(A.A1Style("box", "orange", (255, 128, 0), "fill", 2, 0.3)) == "shaded in orange"
    assert A.described_phrase(A.A1Style("box", "black", (0, 0, 0), "outline+fill", 2, 0.3)) == \
        "outlined and shaded in black"
    assert A.described_phrase(A.A1Style("mask", "purple", (128, 0, 255), "contour", 2, 0.3)) == "outlined in purple"
    assert A.described_phrase(A.A1Style("mask", "green", (0, 255, 0), "contour+fill", 2, 0.3)) == \
        "outlined and shaded in green"
    q = "Which finding is most consistent with the region enclosed by the rectangle?"
    out, old, _ = A.replace_region_phrase(f"<image>{q}\n\n{SUFFIX_SINGLE}", "grounded_box", "outlined in blue")
    assert out.startswith("<image>Which finding is most consistent with the region outlined in blue?\n\n") and \
        old == "enclosed by the rectangle"
    out, _, _ = A.replace_region_phrase("<image>What is the most likely finding of the area shaded in the overlay?",
                                        "grounded_mask", "shaded in orange")
    assert out == "<image>What is the most likely finding of the area shaded in orange?"


def test_no_region_phrase_keeps_the_text_and_answers_never_change():
    content = "<image>Which finding is shown here?\n\n" + SUFFIX_SINGLE
    assert A.replace_region_phrase(content, "grounded_box", "outlined in red") == (content, None, 0)
    # a mask phrase is not a box phrase
    content = "<image>Which finding is most consistent with the region highlighted by the mask?\n\n" + SUFFIX_SINGLE
    assert A.replace_region_phrase(content, "grounded_box", "outlined in red")[1] is None
    # a phrase in the suffix (after the first blank line) is never touched
    content = "<image>Which finding is shown?\n\nmarked with a box"
    assert A.replace_region_phrase(content, "grounded_box", "outlined in red")[1] is None
    # several phrases in the question: the last one (the stem follows the context)
    content = "<image>Images marked with a box are shown. Which finding of the region indicated by the drawn box?"
    out, old, k = A.replace_region_phrase(content, "grounded_box", "shaded in green")
    assert (old, k) == ("indicated by the drawn box", 2) and out.endswith("the region shaded in green?")
    q = "<image>Which finding best describes the region marked with a box?\n\n" + SUFFIX_SINGLE
    msgs = [{"role": "system", "content": DEV_CARD_SYSTEM}, {"role": "user", "content": q},
            {"role": "assistant", "content": "The marked region shows features most consistent with polyp.\n"
                                             "<answer>polyp</answer>"}]
    st = A.A1Style("box", "magenta", (255, 0, 255), "fill", 2, 0.3)
    new, old, _ = A.describe_messages(msgs, "grounded_box", st)
    assert old == "marked with a box"
    assert new[1]["content"].startswith("<image>Which finding best describes the region shaded in magenta?")
    assert new[0] == msgs[0] and new[2] == msgs[2] and msgs[1]["content"].endswith(SUFFIX_SINGLE)
    assert "marked with a box" in msgs[1]["content"]                        # the input is not modified


def test_fixed_texts_hold_no_region_phrase():
    texts = [DEV_CARD_SYSTEM, SUFFIX_SINGLE, SUFFIX_MULTI, SUFFIX_DETECTION, "\n".join(T.RATIONALE_GROUNDED)]
    texts += [jc.instruction(k) for jc in JSON_CONTAINERS for k in TaskKind]
    for t in texts:
        for phrases in A.REGION_PHRASES.values():
            assert not any(p in t for p in phrases)


# --------------------------------------------------------------------------------------------- sample, assembly
def test_apportion_is_proportional_and_sums_to_k():
    sizes = {"a": 18404, "b": 6, "c": 39, "d": 75, "e": 8624, "f": 1}
    q = A.apportion(sizes, 2000)
    assert sum(q.values()) == 2000
    tot = sum(sizes.values())
    assert all(abs(q[d] - 2000 * n / tot) < 1 for d, n in sizes.items())
    assert A.apportion(sizes, 2000) == q and A.apportion({"x": 3, "y": 3}, 3) == {"x": 2, "y": 1}
    with pytest.raises(ValueError):
        A.apportion({"x": 1}, 2)
    o = A.candidate_order("ds", [9, 3, 7, 1, 5])
    assert sorted(o) == [1, 3, 5, 7, 9] and o == A.candidate_order("ds", [1, 3, 5, 7, 9])
    assert o != A.candidate_order("other", [1, 3, 5, 7, 9]) or o != A.candidate_order("x2", [1, 3, 5, 7, 9])


def test_assemble_keeps_line_order_and_every_other_line_byte_identical(tmp_path):
    lines = ['{"messages": [{"role": "user", "content": "<image>é ✓ \\u00e9"}], "images": ["/a/1.jpg"]}\n',
             '{"messages":[],"images":["/a/2.jpg"]}\n',                       # unusual spacing survives
             '{"messages": [{"role": "user", "content": "x"}], "images": ["/a/3.png"]}\n',
             '{"messages": [], "images": ["/a/4.jpg"], "extra": 1.50}\n']
    metas = [json.dumps({"sample_id": f"s{i}", "task": "grounded_box"}) + "\n" for i in range(4)]
    src, srcm = tmp_path / "full.jsonl", tmp_path / "full.meta.jsonl"
    src.write_bytes("".join(lines).encode("utf-8"))
    srcm.write_text("".join(metas))
    rep = {1: ('{"messages": [], "images": ["/b/2.jpg"]}\n', '{"sample_id": "s1", "a1": {}}\n'),
           3: ('{"messages": [], "images": ["/b/4.jpg"]}\n', '{"sample_id": "s3", "a1": {}}\n')}
    out, outm = tmp_path / "o.jsonl", tmp_path / "o.meta.jsonl"
    r = A.assemble(src, srcm, out, outm, rep)
    got, gotm = out.read_bytes().splitlines(keepends=True), outm.read_bytes().splitlines(keepends=True)
    assert len(got) == len(gotm) == 4 and r["rows"] == 4 and r["replaced"] == 2
    for i in range(4):
        if i in rep:
            assert got[i].decode() == rep[i][0] and gotm[i].decode() == rep[i][1]
        else:
            assert got[i] == lines[i].encode("utf-8") and gotm[i] == metas[i].encode()
    assert r["full.jsonl_sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        A.assemble(src, srcm, out, outm, {7: ("x\n", "y\n")})
    srcm.write_text("".join(metas[:3]))
    with pytest.raises(ValueError):
        A.assemble(src, srcm, out, outm, {})


def test_verify_dir_accepts_a_correct_build_and_flags_changes(tmp_path):
    v92, out = tmp_path / "v92", tmp_path / "a1"
    (v92 / "images" / "ds").mkdir(parents=True)
    rows, metas, rep = [], [], {}
    sid = next(s for s in IDS if A.described(s))                       # a described row
    sid2 = next(s for s in IDS if not A.described(s))
    for i, (s, kind) in enumerate([(sid, "grounded_box"), ("u1", "detection"), (sid2, "grounded_mask")]):
        p = v92 / "images" / "ds" / f"{s}.jpg"
        p.write_bytes(f"img{i}".encode())
        q = ("<image>Which finding is most consistent with the region marked with a box?" if kind == "grounded_box" else
             "<image>Which finding is most consistent with the region highlighted by the mask?")
        msg = [{"role": "user", "content": q + "\n\n" + SUFFIX_SINGLE}, {"role": "assistant", "content": "a"}]
        rows.append(json.dumps({"messages": msg, "images": [str(p)]}, ensure_ascii=False) + "\n")
        metas.append(json.dumps({"sample_id": s, "dataset_id": "ds", "task": kind}) + "\n")
    (v92 / "full.jsonl").write_text("".join(rows))
    (v92 / "full.meta.jsonl").write_text("".join(metas))
    (out / "images" / "ds").mkdir(parents=True)
    sums = []
    for i in (0, 2):
        r, m = json.loads(rows[i]), json.loads(metas[i])
        st = A.a1_style(m["task"], m["sample_id"])
        img = out / "images" / "ds" / Path(r["images"][0]).name
        img.write_bytes(b"a1" + bytes([i]))
        sha = hashlib.sha256(img.read_bytes()).hexdigest()
        msgs, old = r["messages"], None
        if A.described(m["sample_id"]):
            msgs, old, _ = A.describe_messages(msgs, m["task"], st)
        m["a1"] = {"style": st.as_meta(), "described": A.described(m["sample_id"]), "phrase_replaced": old is not None,
                   "region_phrase": old, "phrase": A.described_phrase(st) if old else None,
                   "v92_image": r["images"][0], "image_sha256": sha}
        rep[i] = (json.dumps({"messages": msgs, "images": [str(img)]}, ensure_ascii=False) + "\n", json.dumps(m) + "\n")
        sums.append(f"{sha}  {img}\n")
    A.assemble(v92 / "full.jsonl", v92 / "full.meta.jsonl", out / "full.jsonl", out / "full.meta.jsonl", rep)
    (out / "images.sha256").write_text("".join(sums))
    ok = A.verify_dir(out, v92)
    assert ok["problems"] == {} and ok["rows"] == 3 and ok["a1_rows"] == 2 and ok["images"] == 2
    assert "marked with a box" not in (out / "full.jsonl").read_text().splitlines()[0]
    # an unchanged row that changed, an orphan image, a wrong image
    lines = (out / "full.jsonl").read_text().splitlines(keepends=True)
    (out / "full.jsonl").write_text(lines[0] + lines[1].replace('"a"', '"b"') + lines[2])
    (out / "images" / "ds" / "orphan.jpg").write_bytes(b"x")
    bad = A.verify_dir(out, v92)["problems"]
    assert bad.get("unchanged_row_differs") == 1 and bad.get("images_dir_differs_from_rows") == 1


# ------------------------------------------------------------------------------------------------------ replay
def test_exact_replay_changes_only_the_overlay(tmp_path):
    """The unchanged replay is deterministic; the A1 replay of the same job keeps the key, the question, every view
    step and stored size, and changes pixels only inside the drawn box / mask; render's functions are restored."""
    rec = _rec(tmp_path)
    lm = np.asarray(Image.open(rec["mask"]).resize((512, 384), Image.NEAREST))
    regions = {"polyp": {"box": A.box_region((512, 384), [(100, 50, 100, 100)]), "mask": lm == 1},
               "instrument": {"box": A.box_region((512, 384), [(305.2, 245.3, 139.65, 60.85)]), "mask": lm == 2}}
    kinds_seen, n_changed = Counter(), 0
    for seed in range(12):
        for kind in A.GROUNDED:
            for spec in ({}, {"target": "polyp"}, {"target": "instrument"}):
                job = A.Job(rec, kind, spec, seed)
                s0, st0 = A.replay(ENTRY, job, tmp_path / "o0", PLAIN.__dict__)
                s0b, _ = A.replay(ENTRY, job, tmp_path / "o0b", PLAIN.__dict__)
                assert st0 == [] and Path(s0["images"][0]).read_bytes() == Path(s0b["images"][0]).read_bytes()
                s1, st1 = A.replay(ENTRY, job, tmp_path / "o1", PLAIN.__dict__, a1_sample_id=s0["sample_id"])
                assert A.render_is_original()
                assert s1["sample_id"] == s0["sample_id"] and Path(s1["images"][0]).name == Path(s0["images"][0]).name
                assert A._norm(s1) == A._norm(s0)                      # question, answer, view steps, sizes
                want = A.a1_style(kind, s0["sample_id"])
                assert st1 and all(s == want for s in st1)
                target = _answer(s0)
                assert target in ("polyp", "instrument") and (not spec or target == spec["target"])
                region = regions[target]["box" if kind == "grounded_box" else "mask"]
                ch = _changed(Image.open(s0["images"][0]), Image.open(s1["images"][0]))
                assert not (ch & ~region).any()                        # both overlays lie in the one region
                n_changed += bool(ch.any())
                kinds_seen[(kind, target)] += 1
    assert set(kinds_seen) == {(k, t) for k in A.GROUNDED for t in ("polyp", "instrument")}
    assert n_changed >= 0.9 * sum(kinds_seen.values())


def test_replay_with_the_harness_view_keeps_key_and_steps(tmp_path):
    rec = _rec(tmp_path)
    view = ViewConfig(pad_prob=0.4, pre_resize_prob=0.4).__dict__                 # JPEG, pad, pre-resize draws
    for seed in range(16):
        for kind in A.GROUNDED:
            job = A.Job(rec, kind, {}, seed)
            s0, _ = A.replay(ENTRY, job, tmp_path / "o0", view)
            s1, _ = A.replay(ENTRY, job, tmp_path / "o1", view, a1_sample_id=s0["sample_id"])
            assert s1["sample_id"] == s0["sample_id"] and A._norm(s1) == A._norm(s0)
            assert Path(s1["images"][0]).suffix == Path(s0["images"][0]).suffix
            assert Image.open(s1["images"][0]).size == Image.open(s0["images"][0]).size


def test_a1_context_restores_render_after_an_error(tmp_path):
    with pytest.raises(RuntimeError):
        with A.a1_overlay("x"):
            assert not A.render_is_original()
            raise RuntimeError("boom")
    assert A.render_is_original()
    assert R.sample_box_style is O.sample_box_style and R.draw_boxes is O.draw_boxes


def test_align_jobs_skips_failed_jobs_and_checks_render_errors():
    recs = [{"relpath": f"r{i}", "group": f"g{i}"} for i in range(5)]
    jobs = [A.Job(recs[0], "grounded_box", {}, 1), A.Job(recs[1], "grounded_mask", {}, 2),
            A.Job(recs[2], "grounded_box", {}, 3), A.Job(recs[3], "metadata", {}, 4)]
    rows = [{"task": "grounded_box", "source": {"relpath": "r0", "group": "g0"}, "sample_id": "a"},
            {"task": "grounded_box", "source": {"relpath": "r2", "group": "g2"}, "sample_id": "c"},
            {"task": "metadata", "source": {"relpath": "r3", "group": "g3"}, "sample_id": "d"}]
    m, info = A.align_jobs(jobs, rows, {"grounded_mask:ValueError": 1})
    assert m == {"a": 0, "c": 2, "d": 3} and info["ok"]
    assert not A.align_jobs(jobs, rows, {})[1]["ok"]                          # an unexplained missing row
    assert not A.align_jobs(jobs, rows[:2], {"grounded_mask:ValueError": 1})[1]["ok"]


def test_choices_and_spec_are_recorded():
    text = A.choices_text()
    assert all(f"{i}. " in text for i in range(1, 8)) and "uv run" not in text
    assert A.SPEC["commit"].startswith("6912e40") and A.K_DEFAULT == 20000
    assert len(A.render_code_digest()) == 40


def test_precomputed_filter_semantics():
    recs = [{"dataset_id": "d", "group": g, "relpath": f"{g}/{i}"} for g in ("a", "b", "c") for i in range(2)]
    drop = {"records": 6, "bad_groups": ["b"], "unreadable_relpaths": ["c/1"], "candidate_variants": None}
    assert [r["relpath"] for r in A.precomputed_filter(recs, drop)] == ["a/0", "a/1", "c/0"]
    with pytest.raises(ValueError):
        A.precomputed_filter(recs[:5], drop)
    with pytest.raises(ValueError):
        A.precomputed_filter(recs, {**drop, "candidate_variants": {"shifts_px": [1]}})
