import hashlib
import json
import random

import numpy as np
from PIL import Image

from data_engine.contact_sheet import make_sheet
from data_engine.harness_view import ViewConfig
from data_engine.render import load_image, render
from eval.harness_replica.parsers import extract_json, extract_tags, parse_boxes, strip_think

PLAIN = ViewConfig(native_prob=0.0, pad_prob=0.0, pre_resize_prob=0.0, jpeg_prob=0.0)
ENTRY = {"id": "toy", "mmbu_source_risk": "none",
         "labels": [{"native": n, "target": n, "provenance": "x"} for n in ("polyp", "instrument")],
         "question": {"options_name": "finding", "context": "A white-light endoscopy image of the human colon"},
         "metadata": {"medical_domain": ["gastroenterology"], "modality": "endoscopy", "submodality": "white-light endoscopy",
                      "specimen": "homo sapiens", "body_part": "colon", "stain": None, "provenance": "x"}}


def _rec(tmp_path, size=(1024, 768)):
    img = tmp_path / "raw.png"
    Image.new("RGB", size, (60, 60, 60)).save(img)
    mask = np.zeros(size[::-1], np.uint8)
    mask[100:300, 200:400] = 1
    mask[500:600, 600:900] = 2
    Image.fromarray(mask).save(tmp_path / "mask.png")
    return {"dataset_id": "toy", "image": str(img), "relpath": "raw.png", "group": "g", "official_split": "train",
            "split": "train", "labels": ["instrument", "polyp"], "boxes": [[200, 100, 200, 200], [600, 500, 300, 100]],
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


def test_detection_targets_in_stored_frame(tmp_path):
    s = render(ENTRY, _rec(tmp_path), "detection", random.Random(0), tmp_path / "out", PLAIN, {"target": "polyp"})
    assert s["stored_size"] == [512, 384]
    assert parse_boxes(_answer(s)) == [(100, 50, 100, 100)]
    assert Image.open(s["images"][0]).size == (512, 384)


def test_grounded_box_overlay_drawn_at_storage_resolution(tmp_path):
    for seed in range(6):
        s = render(ENTRY, _rec(tmp_path), "grounded_box", random.Random(seed), tmp_path / "out", PLAIN)
        a = np.asarray(Image.open(s["images"][0]).convert("RGB")).astype(int)
        target = _answer(s)
        x, y = (100, 50) if target == "polyp" else (300, 250)
        assert (a[y, x + 5] != 60).any() and (a[y + 20, x + 20] == 60).all()     # outline only
        assert target in ("polyp", "instrument")


def _label_set(answer: str) -> frozenset:
    a = answer.strip()
    if a.startswith("["):
        return frozenset(json.loads(a.replace("'", '"')))
    return frozenset(p.strip() for p in a.split(","))


def test_grounded_mask_outlines_one_class_and_answers_its_label(tmp_path):
    """Organizer reply 2026-12-04 (a mask-grounded item is judged as a single label): every sample of a record with
    two classes outlines one class, the planned one when the task names it, and answers that one label; the overlay
    touches only that class's region (stored frame: polyp x 100-200, y 50-150; instrument x 300-450, y 250-300)."""
    seen = set()
    for seed in range(30):
        for spec in ({}, {"target": "polyp"}, {"target": "instrument"}):
            s = render(ENTRY, _rec(tmp_path), "grounded_mask", random.Random(seed), tmp_path / "out", PLAIN, spec)
            label = _label_set(_answer(s))
            assert len(label) == 1 and label <= {"polyp", "instrument"}
            assert not spec or label == {spec["target"]}
            seen |= label
            changed = np.any(np.asarray(Image.open(s["images"][0]).convert("RGB")).astype(int) != 60, axis=2)
            inside = np.zeros_like(changed)
            x0, y0, x1, y1 = (95, 45, 205, 155) if label == {"polyp"} else (295, 245, 455, 305)
            inside[y0:y1, x0:x1] = True
            assert changed.any() and not (changed & ~inside).any(), (seed, spec, label)
    assert seen == {"polyp", "instrument"}


def _one_class(rec: dict, tmp_path) -> dict:
    """The record with its polyp region only: one mask class."""
    m = np.asarray(Image.open(rec["mask"]))
    Image.fromarray(np.where(m == 1, 1, 0).astype(np.uint8)).save(tmp_path / "mask1.png")
    return dict(rec, labels=["polyp"], box_labels=["polyp"], boxes=rec["boxes"][:1], mask=str(tmp_path / "mask1.png"),
                mask_values={"1": "polyp"}, mask_labels=["polyp"], count=1)


# (record, seed, planned target) -> (sample id, answer, sha1[:12] of the messages, sha1[:12] of the decoded pixels) of
# a grounded_mask render under PLAIN. The sample id is drawn after every other draw of the sample, so it pins the draw
# order: a record with several mask classes still takes the former all-classes draw ('later draws stay unchanged') and a
# one-class record never took it. Every sample here that outlined one class under c37f880 (before the organizer reply of
# 2026-12-04) has the same tuple there (scratch/agents/rule-follow/golden_c37.py); ('two', 0 and 1, no target) were
# label-set samples then and now outline the class drawn for them.
GOLDEN_MASK = {
    ("one", 0, None): ("a2dcf9e4b3d67abb97b2", "polyp", "4ae51988ca50", "4766074da5ba"),
    ("one", 0, "polyp"): ("5f4c0375352b8f36d772", "polyp", "6356e68dc5bb", "7e9eb9ed9abb"),
    ("one", 1, None): ("b01315d5c9d28c3b9335", "polyp", "226322d61e9f", "7ddab41c9b9d"),
    ("one", 1, "polyp"): ("73effa2de1c2fe371c99", "polyp", "76ef8af6be28", "1a9ae6466a36"),
    ("two", 0, None): ("74f86ddd97836e52ef37", "polyp", "43317b011114", "7e9eb9ed9abb"),
    ("two", 0, "polyp"): ("a2dcf9e4b3d67abb97b2", "polyp", "4ae51988ca50", "dec9df5f26bb"),
    ("two", 0, "instrument"): ("a2dcf9e4b3d67abb97b2", "instrument", "fc13e36569e6", "4ccba00cc4fd"),
    ("two", 1, None): ("ee89896b0cf758a46dc5", "instrument", "6a956a894e14", "9d810a4f98a2"),
    ("two", 1, "polyp"): ("d5c13fa73bb5daecb345", "polyp", "e81f5a173390", "4316425fb4e0"),
    ("two", 1, "instrument"): ("d5c13fa73bb5daecb345", "instrument", "2e297f96b2eb", "793667c63b6e"),
}


def test_grounded_mask_golden_renders_keep_the_draw_order(tmp_path):
    recs = {"two": _rec(tmp_path)}
    recs["one"] = _one_class(recs["two"], tmp_path)
    for (name, seed, target), want in GOLDEN_MASK.items():
        s = render(ENTRY, recs[name], "grounded_mask", random.Random(seed), tmp_path / "out", PLAIN,
                   {"target": target} if target else {})
        px = np.asarray(Image.open(s["images"][0]).convert("RGB"))
        got = (s["sample_id"], _answer(s), hashlib.sha1(json.dumps(s["messages"]).encode()).hexdigest()[:12],
               hashlib.sha1(px.tobytes()).hexdigest()[:12])
        assert got == want, (name, seed, target, got)


def test_harness_steps_order_and_written_views(tmp_path):
    cfg = ViewConfig(native_prob=0.0, pad_prob=1.0, pre_resize_prob=1.0, jpeg_prob=1.0)
    s = render(ENTRY, _rec(tmp_path, size=(300, 200)), "metadata", random.Random(1), tmp_path / "out", cfg)
    assert s["images"][0].endswith(".jpg") and s["view_steps"]["pad"] and s["view_steps"]["pre_resize"]
    assert Image.open(s["images"][0]).size == (504, 504)
    assert "stored_jpeg" not in s["view_steps"]
    json.dumps(s)                                                                 # serializable sample
    # JPEG happens at storage geometry: the padded area stays exactly black (no block artifacts bleeding in)
    a = np.asarray(Image.open(s["images"][0]).convert("RGB")).astype(int)
    assert a[400:, 400:].max() <= 2


def test_exact_stored_bytes_when_no_later_step(tmp_path):
    from data_engine.harness_view import harness_steps, new_steps, write_view
    img = Image.new("RGB", (120, 80), (10, 200, 30))
    steps = new_steps(img.size)
    cfg = ViewConfig(native_prob=0.0, pad_prob=0.0, pre_resize_prob=0.0, jpeg_prob=1.0)
    out = harness_steps(img, cfg, random.Random(0), steps)
    stored = steps["stored_jpeg"]
    path = write_view(out, steps, tmp_path / "v")
    assert open(path, "rb").read() == stored
    assert (np.asarray(Image.open(path).convert("RGB")) == np.asarray(out)).all()


def test_load_image_16bit_is_windowed(tmp_path):
    a = (np.linspace(0, 4000, 64 * 64).reshape(64, 64)).astype(np.uint16)
    Image.fromarray(a).save(tmp_path / "x16.png")
    im = np.asarray(load_image(tmp_path / "x16.png"))
    assert im.shape == (64, 64, 3) and im.max() == 255 and im.min() == 0 and len(np.unique(im)) > 200


def test_ungrounded_requires_single_label(tmp_path):
    rec = _rec(tmp_path)
    try:
        render(ENTRY, rec, "ungrounded_classification", random.Random(0), tmp_path / "out", PLAIN)
        raise AssertionError("multi-label record must not yield an ungrounded sample")
    except ValueError:
        pass
    s = render(ENTRY, dict(rec, labels=["polyp"]), "ungrounded_classification", random.Random(0), tmp_path / "out", PLAIN)
    assert _answer(s) == "polyp"


def test_contact_sheet(tmp_path):
    kinds = ["detection", "grounded_box", "grounded_mask", "metadata"]
    samples = [render(ENTRY, _rec(tmp_path), k, random.Random(i), tmp_path / "out", PLAIN, {"target": "polyp"})
               for i, k in enumerate(kinds)]
    out = make_sheet(samples, tmp_path / "sheet.png", cols=2)
    assert Image.open(out).size == (512, 2 * (256 + 64))


def test_whole_scene_masks_never_outline_every_class(tmp_path):
    rec = _rec(tmp_path, size=(64, 48))
    full = np.ones((48, 64), np.uint8)
    full[:, 32:] = 2                                              # two classes tile the whole frame
    Image.fromarray(full).save(tmp_path / "mask.png")
    seen = {_label_set(_answer(render(ENTRY, rec, "grounded_mask", random.Random(seed), tmp_path / "out", PLAIN)))
            for seed in range(20)}
    assert seen == {frozenset({"polyp"}), frozenset({"instrument"})}


def test_size_line_uses_the_stored_size_and_is_off_by_default(tmp_path):
    import dataclasses
    from eval.harness_replica.prompts import size_line
    plain = render(ENTRY, _rec(tmp_path, size=(300, 200)), "detection", random.Random(3), tmp_path / "a", PLAIN, {"target": "polyp"})
    assert "Original image size" not in plain["messages"][-2]["content"] and "size_line" not in plain
    cfg = dataclasses.replace(PLAIN, size_line_prob=1.0, pad_prob=1.0, pre_resize_prob=1.0)
    for kind, spec in (("detection", {"target": "polyp"}), ("metadata", None)):
        s = render(ENTRY, _rec(tmp_path, size=(300, 200)), kind, random.Random(3), tmp_path / "b", cfg, spec)
        user = [m for m in s["messages"] if m["role"] == "user"][0]["content"]
        assert user.startswith("<image>" + size_line(300, 200) + "\n") and s["size_line"]   # stored size, not 512x512
