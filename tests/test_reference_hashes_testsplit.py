from pathlib import Path

from PIL import Image

import data_engine.decontam.build_reference_hashes as B
from data_engine.decontam.index import RefIndex


def test_local_test_split_hashes_only_test_images(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    (raw / "images").mkdir(parents=True)
    (raw / "_downloads").mkdir()
    names = ["a_000.png", "b_000.png", "c_000.png"]
    for i, n in enumerate(names):
        Image.new("L", (64, 64), 40 * (i + 1)).save(raw / "images" / n)
    (raw / "_downloads" / "train_val_list.txt").write_text("a_000.png\n")
    (raw / "_downloads" / "table.csv").write_text("Image Index,Finding Labels\n" + "".join(f"{n},No Finding\n" for n in names))
    monkeypatch.setitem(B.TEST_SPLIT_SETS, "toy_test", ("local", str(raw), "images", "_downloads/train_val_list.txt",
                                                        "_downloads/table.csv"))
    res = B.build_test_split("toy_test", scratch_root=tmp_path / "scratch", out_dir=tmp_path / "out")
    assert res["listed"] == 2 and res["images"] == 2                 # b and c only; a is train/val
    assert len(RefIndex.load([tmp_path / "out" / "toy_test.npz"])) > 0


def test_required_sets_include_test_split_sets():
    from data_engine.build_shards import required_reference_sets
    assert {"chestx_det_test", "nih_cxr14_test"} <= required_reference_sets()
