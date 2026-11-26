"""SARAS-MESAD MESAD-Real adapter: the name-only listing check, TSV box parsing, the overlap rule, temporal-block groups
with the neighbour buffer, official val kept as official_split val, byte-exact frame copies from the Drive zip, the
registry entry, and the gdrive file-id parsing the download relies on (fetchers.gdrive_file_id)."""
import io
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, iter_dataset
from data_engine.adapters.custom import saras_mesad as m

LABELS = ["CuttingTissue", "PullingTissue", "SuckingBlood"]


def _jpg(seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    buf = io.BytesIO()
    Image.fromarray(rng.integers(0, 255, (576, 720, 3), dtype=np.uint8)).save(buf, format="JPEG", quality=80)
    return buf.getvalue()


def make_zip(tmp: Path, frames: dict, extra: dict | None = None) -> Path:
    """frames {(split, stem): [(x1, y1, x2, y2, label), ...]} -> <raw>/_fetch/gdrive/mesad-real.zip."""
    raw = tmp / "raw"
    path = raw / m.ARCHIVE
    path.parent.mkdir(parents=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for d in sorted(m.FOLDERS):
            z.writestr(d, b"")
        for k, ((split, stem), boxes) in enumerate(sorted(frames.items())):
            z.writestr(f"mesad-real/{split}/images/{stem}.jpg", _jpg(k))
            z.writestr(f"mesad-real/{split}/annotations/{stem}.bboxes.tsv",
                       "".join(f"{b[0]}\t{b[1]}\t{b[2]}\t{b[3]}\n" for b in boxes))
            z.writestr(f"mesad-real/{split}/annotations/{stem}.bboxes.labels.tsv", "".join(f"{b[4]}\n" for b in boxes))
        for name, data in (extra or {}).items():
            z.writestr(name, data)
    return raw


def frames() -> dict:
    out = {}
    for f in (10, 11, 310, 650, 950):                          # blocks 0, 0, 1, 2, 3 of session real1
        out[("train", f"real1_frame_{f}")] = [(10, 10, 100, 120, "CuttingTissue"), (300, 200, 500, 400, "PullingTissue")]
    out[("train", "real2_frame_5")] = [(0, 0, 200, 200, "SuckingBlood"), (10, 10, 205, 205, "PullingTissue")]   # IoU > 0.5
    out[("val", "real3_frame_7")] = [(50, 60, 720, 576, "SuckingBlood")]
    return out


def entry(**args) -> dict:
    a = {"expected_frames": {"train": 6, "val": 1}, "block_frames": 300, "neighbour_buffer": 1, "overlap_iou": 0.5,
         "max_boxes": 10, "holdout_frac": 0.08}
    a.update(args)
    return {"id": "saras_mesad_real", "adapter": "custom", "adapter_args": a, "source": {"download_group": "saras_mesad"},
            "split": {"official": {"train": "x", "val": "y", "test": "z"}, "use": ["train", "val"]},
            "labels": [{"native": x} for x in LABELS]}


def test_helpers():
    assert m.block_group("real4_frame_1956", 300) == ("real4_b6", "real4", 1956, 6)
    items = m.parse_boxes("257\t286\t559\t528\n", "CuttingTissue\n", (720, 576))
    assert items == [([257.0, 286.0, 302.0, 242.0], "CuttingTissue")]
    with pytest.raises(AdapterError):
        m.parse_boxes("1\t2\t3\t4\n5\t6\t7\t8\n", "CuttingTissue\n", (720, 576))     # row-count mismatch
    with pytest.raises(AdapterError):
        m.parse_boxes("10\t10\t5\t20\n", "CuttingTissue\n", (720, 576))            # degenerate
    with pytest.raises(AdapterError):
        m.parse_boxes("10\t10\t721\t20\n", "CuttingTissue\n", (720, 576))          # outside the frame
    assert m.iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0 and m.iou([0, 0, 10, 10], [20, 20, 5, 5]) == 0.0
    keep, dropped = m.drop_overlaps([([0, 0, 10, 10], "a"), ([1, 1, 10, 10], "b"), ([50, 50, 5, 5], "c")], 0.5)
    assert dropped == 2 and keep == [([50, 50, 5, 5], "c")]


def test_listing_guards():
    good = ["mesad-real/", "mesad-real/train/images/real1_frame_1.jpg", "mesad-real/train/annotations/real1_frame_1.bboxes.tsv",
            "mesad-real/train/annotations/real1_frame_1.bboxes.labels.tsv"]
    assert m.check_listing(good) == {"train": ["real1_frame_1"]}
    with pytest.raises(AdapterError):
        m.check_listing(good + ["mesad-real/test/images/real1_frame_9.jpg"])
    with pytest.raises(AdapterError):
        m.check_listing(good[:-1])                                       # labels file missing
    with pytest.raises(AdapterError):
        m.check_listing(good, {"train": 2})
    val = [g.replace("/train/", "/val/") for g in good[1:]]
    with pytest.raises(AdapterError):                                    # one session in both splits
        m.check_listing(good + val)


def test_records_blocks_buffer_overlap_and_val(tmp_path, monkeypatch):
    raw = make_zip(tmp_path, frames())
    monkeypatch.setattr(Context, "assign", lambda self, g: "holdout" if g == "real1_b2" else "train")
    stats = Counter()
    recs = list(iter_dataset(entry(), raw, tmp_path / "w", stats, source="raw"))
    names = sorted(Path(r["relpath"]).name for r in recs)
    # real1 block 2 held out; blocks 1 and 3 (its neighbours) skipped in train; real2 frame lost both boxes (overlap)
    assert names == ["real1_frame_10.jpg", "real1_frame_11.jpg", "real1_frame_650.jpg", "real3_frame_7.jpg"]
    assert stats["skip:neighbour_buffer"] == 2 and stats["skip:all_boxes_overlap"] == 1 and stats["dropped_box:overlap"] == 2
    by = {Path(r["relpath"]).name: r for r in recs}
    assert by["real1_frame_650.jpg"]["split"] == "holdout" and by["real1_frame_10.jpg"]["group"] == "real1_b0"
    assert by["real3_frame_7.jpg"]["official_split"] == "val" and by["real1_frame_10.jpg"]["official_split"] == "train"
    r = by["real1_frame_10.jpg"]
    assert r["boxes"] == [[10.0, 10.0, 90.0, 110.0], [300.0, 200.0, 200.0, 200.0]]
    assert r["box_labels"] == ["CuttingTissue", "PullingTissue"] and r["labels"] == ["CuttingTissue", "PullingTissue"]
    assert r["detection_ok"] is True and r["count"] is None and r["size"] == [720, 576] and r["session"] == "real1"
    with zipfile.ZipFile(raw / m.ARCHIVE) as z:                          # byte-exact copy of the member
        assert Path(r["image"]).read_bytes() == z.read("mesad-real/train/images/real1_frame_10.jpg")
    assert r["relpath"] == "mesad-real/train/images/real1_frame_10.jpg"


def test_unknown_label_and_test_member_raise(tmp_path):
    f = frames()
    f[("train", "real1_frame_12")] = [(1, 1, 50, 50, "Dancing")]
    raw = make_zip(tmp_path, f)
    with pytest.raises(AdapterError):
        list(iter_dataset(entry(expected_frames={"train": 7, "val": 1}), raw, tmp_path / "w", Counter(), source="raw"))
    raw2 = make_zip(tmp_path / "b", frames(), extra={"mesad-real/test/images/real1_frame_99.jpg": b"x"})
    with pytest.raises(AdapterError):
        list(iter_dataset(entry(), raw2, tmp_path / "w2", Counter(), source="raw"))


def test_gdrive_file_id_forms():
    from data_engine.fetchers import gdrive_file_id
    fid = "1XJcHoLDqy6Ck70e8PADVfuN5SedJ9AIZ"
    assert gdrive_file_id(f"https://drive.google.com/file/d/{fid}/view?usp=sharing") == fid
    assert gdrive_file_id(f"https://drive.google.com/file/d/{fid}") == fid
    assert gdrive_file_id(f"https://drive.usercontent.google.com/download?id={fid}&export=download") == fid
    assert gdrive_file_id(f"https://drive.google.com/uc?id={fid}") == fid and gdrive_file_id(fid) == fid


def test_gdrive_file_source_uses_the_id_of_a_view_link(monkeypatch):
    from data_engine import fetchers as F
    seen = {}
    monkeypatch.setattr(F, "_range_total", lambda url: seen.setdefault("url", url) and 5)
    fetch, size = F.gdrive_file_source("https://drive.google.com/file/d/1XJcHoLDqy6Ck70e8PADVfuN5SedJ9AIZ/view?usp=sharing")
    assert size == 5 and seen["url"] == ("https://drive.usercontent.google.com/download?id=1XJcHoLDqy6Ck70e8PADVfuN5SedJ9AIZ"
                                         "&export=download&confirm=t")


def test_registry_entry_agrees_with_the_module():
    from data_engine.registry.ledger import DATASETS
    e = yaml.safe_load((DATASETS / "saras_mesad_real.yaml").read_text())
    a = e["adapter_args"]
    assert e["adapter"] == "custom" and e["source"]["download_group"] == "saras_mesad"
    assert e["split"]["use"] == ["train", "val"] and e["split"]["group_key"] == "temporal_block"
    assert a["expected_frames"] == {"train": 23366, "val": 2024} and a["block_frames"] == 300
    assert a["neighbour_buffer"] == 1 and a["overlap_iou"] == 0.5 and a["max_boxes"] == 10
    assert a["archive"] == m.ARCHIVE and len(e["labels"]) == 21 and "PROPOSED" not in str(a["status"])
    assert [t["type"] for t in e["tasks"]] == ["detection", "grounded_box"]
    assert [r["method"] for r in e["source"]["download"]] == ["gdrive"]
