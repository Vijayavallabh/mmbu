"""EndoVis 2018 Robotic Scene Segmentation adapter (registry endovis2018_rss) on a synthetic release: class map from the
labels.json union, repairs, guards that never open test-range or excluded frames, min-area and box-purity rules,
procedure groups, holdout_frac 0, and the worker pool."""
import json
import threading
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom import endovis2018_rss as m

W, H = 64, 48
BG, SHAFT, KIDNEY, THREAD, PROBE = (0, 0, 0), (0, 255, 0), (255, 55, 0), (187, 155, 25), (12, 255, 141)
CLASSES_A = [{"name": "background-tissue", "color": list(BG), "classid": 0},       # like release 1: no probe class
             {"name": "instrument-shaft", "color": list(SHAFT), "classid": 1},
             {"name": "kidney-parenchyma", "color": list(KIDNEY), "classid": 4},
             {"name": "thread", "color": list(THREAD), "classid": 6}]
CLASSES_B = CLASSES_A + [{"name": "ultrasound-probe", "color": list(PROBE), "classid": 11}]
NAMES = {1: "instrument-shaft", 4: "kidney-parenchyma", 6: "thread", 11: "ultrasound-probe"}


def _box(y0, y1, x0, x1, w=W, h=H):
    a = np.zeros((h, w), bool)
    a[y0:y1, x0:x1] = True
    return a


def _label(path: Path, regions, w=W, h=H) -> Path:
    """RGBA label image (alpha 255, as the release ships them); later regions paint over earlier ones."""
    rgb = np.zeros((h, w, 3), np.uint8)
    for colour, mask in regions:
        rgb[mask] = colour
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.dstack([rgb, np.full((h, w), 255, np.uint8)]), "RGBA").save(path)
    return path


def _frame(path: Path, seed: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.random.default_rng(seed).integers(0, 255, (H, W, 3), dtype=np.uint8)).save(path)
    return path


def _garbage(path: Path) -> None:
    """Not an image: any attempt to open it fails, so a test passes only if the adapter never reads it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"never read")


def _seq(folder: Path, frames: dict) -> None:
    s = int(folder.name.split("_")[1])
    for f, regions in frames.items():
        _label(folder / "labels" / f"frame{f:03d}.png", regions)
        _frame(folder / "left_frames" / f"frame{f:03d}.png", seed=1000 * s + f)


KIDNEY_LOW = _box(24, 48, 0, 64)                                       # 1,536 px
L_THREAD = _box(0, 48, 60, 62) | _box(46, 48, 0, 62)                   # 216 px, its box is the whole left of the frame


@pytest.fixture()
def fake_raw(tmp_path):
    raw = tmp_path / "raw"
    a, b, c = raw / "rel_a", raw / "rel_b", raw / "rel_c"
    for d, classes in ((a, CLASSES_A), (b, CLASSES_B)):
        d.mkdir(parents=True)
        (d / "labels.json").write_text(json.dumps(classes))
    _seq(a / "seq_1", {0: [(KIDNEY, KIDNEY_LOW), (SHAFT, _box(0, 12, 0, 32)), (THREAD, _box(0, 5, 50, 55))],
                       1: [(KIDNEY, KIDNEY_LOW)],                     # repaired: the repair adds a shaft
                       2: [(KIDNEY, KIDNEY_LOW), (THREAD, L_THREAD)],
                       3: []})                                         # all background
    for f in (4, 5, 149):          # two excluded frames and a frame number only a test sequence has: never opened
        _garbage(a / "seq_1" / "labels" / f"frame{f:03d}.png")
        _garbage(a / "seq_1" / "left_frames" / f"frame{f:03d}.png")
    _garbage(a / "seq_1" / "right_frames" / "frame000.png")              # unlabelled stereo partner: never listed
    _seq(a / "seq_2", {0: [(SHAFT, _box(0, 10, 0, 20)), (SHAFT, _box(30, 40, 40, 52))],
                       1: [(KIDNEY, KIDNEY_LOW), ((1, 2, 3), _box(0, 10, 0, 10))]})   # a colour outside labels.json
    _label(a / "seq_2" / "labels" / "frame002.png", [(KIDNEY, _box(0, 12, 0, 32, 32, 24))], 32, 24)
    _frame(a / "seq_2" / "left_frames" / "frame002.png", seed=7)         # label image smaller than the frame
    _label(a / "seq_2" / "labels" / "frame003.png", [(KIDNEY, KIDNEY_LOW)])   # no left frame
    (a / "notes").mkdir()
    (a / "README.txt").write_text("not a folder")
    _garbage(a / "seq_8" / "labels" / "frame000.png")                    # not a listed sequence: never read
    _seq(b / "seq_3", {0: [(PROBE, _box(10, 30, 10, 30))]})
    _seq(c / "seq_4", {0: [(KIDNEY, _box(0, 24, 0, 64))]})               # release without labels.json
    for f in (0, 1, 200):          # a held sequence (and a test-range frame number in it): never opened
        _garbage(c / "seq_6" / "labels" / f"frame{f:03d}.png")
        _garbage(c / "seq_6" / "left_frames" / f"frame{f:03d}.png")
    _garbage(raw / "test_release" / "seq_1" / "labels" / "frame000.png")  # not a listed release: never read
    _label(raw / "repairs" / "seq_1_frame001.png", [(KIDNEY, KIDNEY_LOW), (SHAFT, _box(0, 10, 0, 20))])
    _label(raw / "repairs" / "seq_7_frame000.png", [(KIDNEY, KIDNEY_LOW)])  # sequence not listed: ignored
    return raw


def _entry(**over):
    args = {"releases": ["rel_a", "rel_b", "rel_c"], "sequences": [1, 2, 3, 4, 5, 6], "max_frame": 148,
            "label_files": ["rel_a/labels.json", "rel_b/labels.json"], "class_names": dict(NAMES),
            "repairs_dir": "repairs", "groups": {"seq_3": [3, 4]}, "exclude_frames": {1: [4, 5]},
            "hold_sequences": [6], "min_area": 100, "box_min_area": 100, "box_min_purity": 0.5, "holdout_frac": 0,
            "workers": 1}
    args.update(over)
    entry = {"id": "endovis2018_rss", "labels": [{"native": n} for n in NAMES.values()],
             "split": {"use": ["train", "val"]}, "source": {"download_group": "endovis2018_rss"},
             "adapter_args": args}
    return entry, args


def test_read_palette_unions_label_files_and_rejects_conflicts(tmp_path):
    pa, pb = tmp_path / "a.json", tmp_path / "b.json"
    pa.write_text(json.dumps(CLASSES_A))
    pb.write_text(json.dumps(CLASSES_B))
    pal = m.read_palette([pa, pb])
    assert pal[m.pack(PROBE)] == (11, "ultrasound-probe") and pal[0] == (0, "background-tissue") and len(pal) == 5
    for bad in ([{"name": "thread", "color": list(THREAD), "classid": 7}],          # colour -> another id
                [{"name": "thread", "color": [1, 1, 1], "classid": 6}],             # id -> another colour
                [{"name": "clamps", "color": list(THREAD), "classid": 6}]):         # colour + id -> another name
        pb.write_text(json.dumps(CLASSES_A[:1] + bad))
        with pytest.raises(AdapterError, match="conflicts"):
            m.read_palette([pa, pb])
    pb.write_text(json.dumps([{"name": "thread", "color": [1, 1, 1], "classid": 12}]))
    with pytest.raises(AdapterError, match="two colours"):
        m.read_palette([pa, pb])


def test_check_classes_needs_the_exact_labels_json_classes(tmp_path):
    p = tmp_path / "b.json"
    p.write_text(json.dumps(CLASSES_B))
    pal = m.read_palette([p])
    natives = set(NAMES.values())
    assert m.check_classes(pal, {str(k): v for k, v in NAMES.items()}, natives) == NAMES
    with pytest.raises(AdapterError, match="differ"):
        m.check_classes(pal, {k: v for k, v in NAMES.items() if k != 11}, natives)
    with pytest.raises(AdapterError, match="differ"):
        m.check_classes(pal, {**NAMES, 6: "suturing-thread"}, natives)
    with pytest.raises(AdapterError, match="registry natives"):
        m.check_classes(pal, NAMES, natives | {"clamps"})
    p.write_text(json.dumps([{"name": "background", "color": [0, 0, 0], "classid": 0}] + CLASSES_B[1:]))
    with pytest.raises(AdapterError, match="background-tissue"):
        m.check_classes(m.read_palette([p]), NAMES, natives)


def test_label_map_decodes_rgba_and_reports_unknown_colours(tmp_path):
    pal = {m.pack(BG): (0, "background-tissue"), m.pack(SHAFT): (1, "instrument-shaft")}
    p = _label(tmp_path / "l.png", [(SHAFT, _box(0, 2, 0, 3)), ((9, 9, 9), _box(5, 6, 0, 4))])
    lm, unknown = m.label_map(p, pal)
    assert lm.dtype == np.uint8 and lm.shape == (H, W) and int((lm == 1).sum()) == 6
    assert unknown == {m.pack((9, 9, 9)): 4} and m.colour_name(m.pack((9, 9, 9))) == "9_9_9"


def test_largest_component_and_box_purity():
    lm = np.zeros((20, 20), np.uint8)
    lm[0:3, 0:3] = 1                     # 9 px
    lm[3, 3] = 1                         # diagonal neighbour of (2, 2): joins it under 8-connectivity -> 10 px
    lm[10:14, 10:15] = 1                 # 20 px: the largest
    assert m.largest_component(lm, 1) == (20, (10, 10, 5, 4))
    lm[10:14, 10:15] = 0
    lm[10:12, 10:14] = 1                 # 8 px: now the diagonal pair (10 px) is the largest
    assert m.largest_component(lm, 1) == (10, (0, 0, 4, 4))
    lm[10:14, 10:15] = 1
    assert m.largest_component(lm, 2) == (0, (0, 0, 0, 0))
    lm[10:14, 14] = 4                    # another class inside the box
    assert m.box_purity(lm, 1, (10, 10, 5, 4)) == pytest.approx(16 / 20)
    assert m.box_purity(lm, 3, (0, 0, 2, 2)) == 0.0


def test_frame_ranges_and_group_map_validate_their_specs():
    assert m.frame_ranges({1: [100, 148], "14": ["60", 110]}) == {1: (100, 148), 14: (60, 110)}
    with pytest.raises(AdapterError, match="first > last"):
        m.frame_ranges({1: [5, 4]})
    assert m.group_map({"seq_9": [9, 10]}, [1, 9, 10]) == {1: "seq_1", 9: "seq_9", 10: "seq_9"}
    with pytest.raises(AdapterError, match="named after"):
        m.group_map({"seq_10": [9, 10]}, [9, 10])
    with pytest.raises(AdapterError, match="listed twice"):
        m.group_map({"seq_9": [9, 10], "seq_10": [10, 11]}, [9, 10, 11])
    with pytest.raises(AdapterError, match="not a training sequence"):
        m.group_map({"seq_9": [9, 17]}, [9, 10])


def test_iter_records_end_to_end(fake_raw):
    entry, args = _entry()
    ctx = Context(entry, fake_raw, fake_raw / "work", args)
    recs = list(m.iter_records(ctx))
    assert [r["relpath"] for r in recs] == ["rel_a/seq_1/left_frames/frame000.png", "rel_a/seq_1/left_frames/frame001.png",
                                           "rel_a/seq_1/left_frames/frame002.png", "rel_a/seq_2/left_frames/frame000.png",
                                           "rel_b/seq_3/left_frames/frame000.png", "rel_c/seq_4/left_frames/frame000.png"]
    assert [r["group"] for r in recs] == ["seq_1", "seq_1", "seq_1", "seq_2", "seq_3", "seq_3"]
    assert {r["split"] for r in recs} == {"train"} and {r["official_split"] for r in recs} == {"train"}
    r0, r1, r2, r3, r4, r5 = recs
    # frame 0: the 25 px thread speck is below min_area -> not a label and set to background in the stored map
    assert r0["labels"] == r0["mask_labels"] == ["instrument-shaft", "kidney-parenchyma"]
    assert r0["mask_values"] == {"1": "instrument-shaft", "4": "kidney-parenchyma"}
    assert r0["boxes"] == [[0.0, 0.0, 32.0, 12.0], [0.0, 24.0, 64.0, 24.0]]
    assert r0["box_labels"] == ["instrument-shaft", "kidney-parenchyma"]
    stored = np.asarray(Image.open(r0["mask"]))
    assert stored.dtype == np.uint8 and set(np.unique(stored)) == {0, 1, 4} and int((stored == 1).sum()) == 384
    assert Path(r0["mask"]) == fake_raw / "_derived" / "masks_a100" / "seq_1" / "frame000.png"
    assert r0["image"] == str(fake_raw / "rel_a/seq_1/left_frames/frame000.png") and r0["size"] == [W, H]
    assert r0["count"] is None and r0["detection_ok"] is False and (r0["sequence"], r0["frame"]) == ("seq_1", 0)
    # frame 1: the repair replaces the label image
    assert r1["labels"] == ["instrument-shaft", "kidney-parenchyma"] and r1["mask_source"] == "repairs/seq_1_frame001.png"
    assert r0["mask_source"] == "rel_a/seq_1/labels/frame000.png"
    # frame 2: the L-shaped thread is present, but its box would mostly hold kidney -> no thread box; the kidney's
    # largest component (cut off by the thread's vertical bar) keeps its box
    assert r2["labels"] == ["kidney-parenchyma", "thread"]
    assert r2["boxes"] == [[0.0, 24.0, 60.0, 22.0]] and r2["box_labels"] == ["kidney-parenchyma"]
    # two shaft components: the box of the larger one
    assert r3["labels"] == ["instrument-shaft"] and r3["boxes"] == [[0.0, 0.0, 20.0, 10.0]]
    assert r4["labels"] == ["ultrasound-probe"] and r4["mask_values"] == {"11": "ultrasound-probe"}
    assert r4["boxes"] == [[10.0, 10.0, 20.0, 20.0]]
    assert r5["labels"] == ["kidney-parenchyma"] and r5["sequence"] == "seq_4"
    st = ctx.stats
    assert st["skipped_split:test"] == 2 and st["skip:presumed_kbd2017_test_frame"] == 2   # seq_1 f149, seq_6 f200
    assert st["skip:held_possible_2017_test_clip"] == 2                                     # seq_6 frames 0 and 1
    assert st["label_repaired"] == 1 and st["below_min_area:thread"] == 1 and st["box_skip:impure:thread"] == 1
    assert st["skip:empty_mask"] == 1 and st["unknown_label:colour_1_2_3"] == 1
    assert st["skip:mask_size_mismatch"] == 1 and st["skip:missing_left_frame"] == 1
    assert st["skip:unexpected_folder:rel_a/notes"] == 1 and st["skip:unexpected_sequence:rel_a/seq_8"] == 1
    assert st["skip:unexpected_repair:seq_7_frame000.png"] == 1 and st["skip:sequence_not_on_disk:seq_5"] == 1
    assert st["sequences"] == 4 and st["masks_written"] == 6


def test_holdout_keeps_procedure_groups_together(fake_raw):
    entry, args = _entry(holdout_frac=0.5)
    recs = list(m.iter_records(Context(entry, fake_raw, fake_raw / "work", args)))
    by_group = {}
    for r in recs:
        by_group.setdefault(r["group"], set()).add(r["split"])
    assert all(len(s) == 1 for s in by_group.values())
    assert by_group["seq_3"] == {Context(entry, fake_raw, fake_raw, args).assign("seq_3")}


def test_iter_records_rejects_a_class_map_that_differs_from_labels_json(fake_raw):
    entry, args = _entry(class_names={k: v for k, v in NAMES.items() if k != 6})
    with pytest.raises(AdapterError, match="differ"):
        list(m.iter_records(Context(entry, fake_raw, fake_raw, args)))
    entry, args = _entry(groups={"seq_3": [3, 7]})
    with pytest.raises(AdapterError, match="not a training sequence"):
        list(m.iter_records(Context(entry, fake_raw, fake_raw, args)))
    for over in ({"hold_sequences": [6, 7]}, {"exclude_frames": {9: [0, 1]}}):
        entry, args = _entry(**over)
        with pytest.raises(AdapterError, match="outside adapter_args.sequences"):
            list(m.iter_records(Context(entry, fake_raw, fake_raw, args)))


def test_held_sequences_are_counted_by_name_only(fake_raw):
    entry, args = _entry(hold_sequences=[2, 6])
    ctx = Context(entry, fake_raw, fake_raw, args)
    assert [r["sequence"] for r in m.iter_records(ctx)] == ["seq_1", "seq_1", "seq_1", "seq_3", "seq_4"]
    assert ctx.stats["skip:held_possible_2017_test_clip"] == 6 and ctx.stats["sequences"] == 3   # seq_2 0-3, seq_6 0-1
    assert ctx.stats["skip:missing_left_frame"] == 0 and ctx.stats["unknown_label:colour_1_2_3"] == 0


def test_a_frame_above_max_frame_is_test_and_never_read(fake_raw):
    entry, args = _entry(max_frame=1, exclude_frames={})
    ctx = Context(entry, fake_raw, fake_raw, args)
    recs = list(m.iter_records(ctx))
    assert [(r["sequence"], r["frame"]) for r in recs] == [("seq_1", 0), ("seq_1", 1), ("seq_2", 0), ("seq_3", 0),
                                                           ("seq_4", 0)]
    assert ctx.stats["skipped_split:test"] == 8          # seq_1 frames 2-5 and 149, seq_2 frames 2 and 3, seq_6 200


# Importing numpy / scipy starts native OpenBLAS threads (fork-safe through their atfork handlers), which CPython counts
# when it warns about fork(); mp_context() switches to forkserver only for Python-level threads.
@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")
def test_pool_matches_serial_and_refreshes_stale_masks(fake_raw):
    entry, args = _entry()
    serial = list(m.iter_records(Context(entry, fake_raw, fake_raw / "work", args)))
    stale = Path(serial[0]["mask"])
    Image.fromarray(np.full((H, W), 9, np.uint8)).save(stale)                 # a cached map that no longer matches
    entry2, args2 = _entry(workers=2)
    assert m.mp_context().get_start_method() == "fork"
    ctx = Context(entry2, fake_raw, fake_raw / "work", args2)
    assert list(m.iter_records(ctx)) == serial and ctx.stats["masks_written"] == 1
    assert set(np.unique(np.asarray(Image.open(stale)))) == {0, 1, 4}
    stop = threading.Event()                                                   # another thread runs: forkserver
    t = threading.Thread(target=stop.wait)
    t.start()
    try:
        assert m.mp_context().get_start_method() == "forkserver"
        assert list(m.iter_records(Context(entry2, fake_raw, fake_raw / "work", args2))) == serial
    finally:
        stop.set()
        t.join()


def test_registry_entry_matches_the_adapter():
    from data_engine.registry.ledger import DATASETS
    e = yaml.safe_load((DATASETS / "endovis2018_rss.yaml").read_text())
    a = e["adapter_args"]
    natives = {lab["native"] for lab in e["labels"]}
    assert e["adapter"] == "custom" and e["source"]["download_group"] == "endovis2018_rss"
    assert set(a["class_names"].values()) == natives and len(a["class_names"]) == len(natives) == 11
    assert sorted(int(k) for k in a["class_names"]) == list(range(1, 12))
    assert a["sequences"] == [1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16] and a["max_frame"] == 148
    assert all(p.split("/")[0] in a["releases"] for p in a["label_files"]) and len(a["releases"]) == 4
    groups = m.group_map(a["groups"], a["sequences"])
    assert len(set(groups.values())) == 10
    excluded = m.frame_ranges(a["exclude_frames"])
    assert set(excluded) <= set(a["sequences"]) and all(hi <= a["max_frame"] for _, hi in excluded.values())
    assert sum(hi - lo + 1 for lo, hi in excluded.values()) == 198
    assert a["hold_sequences"] == [3, 4, 5, 6] and not set(a["hold_sequences"]) & set(excluded)
    assert a["holdout_frac"] == 0 and 1 <= a["workers"] <= m.MAX_WORKERS
    assert e["split"]["use"] == ["train", "val"] and e["license"]["redistribution_ok"] is False
