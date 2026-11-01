"""DeepLesion adapter: member names, table reading (test rows dropped as read, header and patient-split checks), slice
grouping and drop rules, the 1-based box conversion, the training member list and the committed extraction list
(fetch_lists/deeplesion_lesion_members), HU windowing, and a synthetic end-to-end run (a noisy slice, a val slice and a
context slice sit on disk as unreadable bytes and must never be opened; a test file on disk raises)."""
import re
from collections import Counter

import numpy as np
import pytest
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import deeplesion_lesion as m

HEADER = ",".join(m.CSV_COLUMNS)


def _row(name, split, box, window="-175, 275", size="40, 30", noisy=0, spacing="0.7, 0.7, 5"):
    p, s, se, k = (int(v) for v in m.NAME.match(name).groups())
    q = lambda t: f'"{t}"'                                          # noqa: E731
    return ",".join([name, str(p), str(s), str(se), str(k), q("1, 2, 3, 4, 5, 6, 7, 8"), q(box), q("11.9, 5.1"),
                     q("0.4, 0.3, 0.4"), "-1", str(noisy), q(f"{k - 3}, {k + 3}"), q(spacing), q(size), q(window),
                     "F", "62", str(split)])


def _csv(path, rows, header=HEADER):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(header + "\n" + "\n".join(rows) + "\n")


# ---- table ---------------------------------------------------------------------------------------------------------
def test_member_name_and_value_lists():
    assert m.member_name("000001_01_01_109.png") == "Images_png/000001_01_01/109.png"
    assert m.member_name("000676_01_01_1022.png") == "Images_png/000676_01_01/1022.png"     # 4-digit key slice
    for bad in ("000001_01_01_09.png", "1_01_01_109.png", "000001_01_01_109.jpg", "../000001_01_01_109.png"):
        with pytest.raises(AdapterError, match="File_name"):
            m.member_name(bad)
    assert m.floats("226.169, 90.0204, 241.252, 111.977", 4) == [226.169, 90.0204, 241.252, 111.977]
    with pytest.raises(ValueError):
        m.floats("1, 2, 3", 4)


def test_info_box_moves_one_based_corners_to_the_pixel_edge_frame():
    # DL_info coordinates start from 1 (pixel centres at 1..N): a corner at p sits at p - 0.5 in the 0-based edge frame
    assert m.info_box("4.5, 9.5, 15.5, 20.5") == [4.0, 9.0, 11.0, 11.0]
    assert m.info_box("1, 1, 512, 512") == [0.5, 0.5, 511.0, 511.0]        # pixel centre 1 -> 0.5, width unchanged
    with pytest.raises(ValueError):
        m.info_box("1, 2, 3")


def test_read_table_drops_test_rows_as_read(tmp_path):
    t = tmp_path / "DL_info.csv"
    _csv(t, [_row("000001_01_01_109.png", 3, "1, 1, 5, 5"), _row("000003_01_01_016.png", 1, "1, 1, 5, 5"),
             _row("000004_01_01_020.png", 2, "1, 1, 5, 5"), _row("000003_02_01_030.png", 1, "2, 2, 6, 6")])
    st = Counter()
    rows, patients = m.read_table(t, st)
    assert [r["File_name"] for r in rows] == ["000003_01_01_016.png", "000004_01_01_020.png", "000003_02_01_030.png"]
    assert patients == {1: "test", 3: "train", 4: "val"}
    assert (st["table_rows:test"], st["table_rows:train"], st["table_rows:val"]) == (1, 2, 1)
    _csv(t, [_row("000003_01_01_016.png", 1, "1, 1, 5, 5"), _row("000003_02_01_030.png", 3, "1, 1, 5, 5")])
    with pytest.raises(AdapterError, match="patient 3 occurs in splits"):
        m.read_table(t)
    _csv(t, [_row("000003_01_01_016.png", 1, "1, 1, 5, 5")], header=HEADER.replace("Bounding_boxes", "Boxes"))
    with pytest.raises(AdapterError, match="header"):
        m.read_table(t)


def test_slice_grouping_and_drop_rules():
    a = [_row("000003_01_01_016.png", 1, "1, 1, 5, 5"), _row("000003_01_01_016.png", 1, "8, 8, 20, 20")]
    rows = [dict(zip(m.CSV_COLUMNS, next(__import__("csv").reader([r])))) for r in a]
    sl = m.key_slices(rows)
    assert list(sl) == ["000003_01_01_016.png"] and len(sl["000003_01_01_016.png"]) == 2
    assert m.slice_problem("000003_01_01_016.png", rows) is None
    bad = dict(rows[1], DICOM_windows="-1500, 500")
    with pytest.raises(AdapterError, match="disagree on DICOM_windows"):
        m.key_slices([rows[0], bad])
    assert m.slice_problem("000003_01_01_016.png", [rows[0], dict(rows[1], Possibly_noisy="1")]) == "possibly_noisy"
    assert m.slice_problem("000003_01_01_017.png", rows) == "file_name_differs_from_index_columns"
    assert m.slice_problem("000003_01_01_016.png", [dict(rows[0], DICOM_windows="275, -175")]) == "bad_window"
    assert m.slice_problem("000003_01_01_016.png", [dict(rows[0], Bounding_boxes="1, 2, 3")]) == "unparsed_values"
    assert m.slice_problem("000003_01_01_016.png", [dict(rows[0], Image_size="40.5, 30")]) == "bad_image_size"


def test_train_members_lists_only_usable_training_key_slices():
    import csv
    raw = [_row("000003_01_01_016.png", 1, "1, 1, 5, 5"), _row("000003_01_01_016.png", 1, "8, 8, 20, 20"),
           _row("000005_01_01_052.png", 1, "1, 1, 5, 5", noisy=1), _row("000004_01_01_020.png", 2, "1, 1, 5, 5"),
           _row("000676_01_01_1022.png", 1, "1, 1, 5, 5")]
    rows = [dict(zip(m.CSV_COLUMNS, next(csv.reader([r])))) for r in raw]
    assert m.train_members(rows) == ["Images_png/000003_01_01/016.png", "Images_png/000676_01_01/1022.png"]


# ---- extraction member list (data_engine/fetch_lists/deeplesion_lesion_members.py / .json) ------------------------
def test_member_list_builder_writes_only_training_key_slices(tmp_path):
    import hashlib
    from data_engine.fetch_lists import deeplesion_lesion_members as fl
    t = tmp_path / "DL_info.csv"
    _csv(t, [_row("000001_01_01_109.png", 3, "1, 1, 5, 5"),                       # official test: never listed
             _row("000003_01_01_016.png", 1, "1, 1, 5, 5"), _row("000003_01_01_016.png", 1, "8, 8, 20, 20"),
             _row("000004_01_01_020.png", 2, "1, 1, 5, 5"),                       # official val: not listed
             _row("000005_01_01_052.png", 1, "1, 1, 5, 5", noisy=1)])             # noisy training slice: not listed
    out = fl.build(t)
    assert out["members"] == ["Images_png/000003_01_01/016.png"] and out["n_members"] == 1
    assert out["table_rows"] == {"test": 1, "train": 3, "val": 1}
    assert out["table_sha256"] == hashlib.sha256(t.read_bytes()).hexdigest()


def test_committed_member_list_is_the_training_rule():
    import json
    from pathlib import Path
    data = json.loads((Path(m.__file__).resolve().parents[2] / "fetch_lists" / "deeplesion_lesion_members.json").read_text())
    names = data["members"]
    assert data["group"] == "deeplesion_lesion" and data["n_members"] == len(names) == 22478
    assert names == sorted(set(names))
    assert all(re.fullmatch(r"Images_png/\d{6}_\d{2}_\d{2}/\d{3,4}\.png", n) for n in names)
    assert data["table_rows"] == {"test": 4927, "train": 22919, "val": 4889}
    table = Path(data["table"])                    # the downloaded table, while the raw files are on disk
    if not table.exists():
        pytest.skip("DL_info.csv not on disk (raw released)")
    rows, patients = m.read_table(table)
    assert names == m.train_members(rows)
    assert {patients[int(n.split("/")[1][:6])] for n in names} == {"train"}


# ---- rendering -----------------------------------------------------------------------------------------------------
def test_hu_offset_and_faq_window(tmp_path):
    assert m.to_hu(np.array([0, 32768, 33768], np.uint16)).tolist() == [-32768, 0, 1000]
    hu = np.array([-1000, -175, 50, 275, 1000])
    assert m.window_u8(hu, -175.0, 275.0).tolist() == [0, 0, 128, 255, 255]       # (50 + 175) / 450 * 255 = 127.5
    assert m.window_u8(np.array([-1500, -500, 500]), -1500.0, 500.0).tolist() == [0, 128, 255]
    assert m.render_path(tmp_path, "000003_01_01_016.png", (-175.0, 275.0)) == \
        tmp_path / "000003_01_01" / "016_w-175_275.png"
    assert m.render_path(tmp_path, "000003_01_01_016.png", (-177.5, 307.5)).name == "016_w-177.5_307.5.png"


# ---- synthetic end-to-end ------------------------------------------------------------------------------------------
def _png16(path, hu, size=(40, 30)):
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = size
    a = np.full((h, w), hu + m.HU_OFFSET, np.uint16)
    a[10:20, 5:15] = 100 + m.HU_OFFSET                                # a 'lesion' at 100 HU
    Image.fromarray(a).save(path)


def _toy(tmp_path):
    _csv(tmp_path / "_downloads" / "DL_info.csv", [
        _row("000001_01_01_109.png", 3, "1, 1, 5, 5"),                                      # official test: no file
        _row("000003_01_01_016.png", 1, "4.5, 9.5, 15.5, 20.5"),                           # two lesions, one clipped
        _row("000003_01_01_016.png", 1, "30.25, 2, 42.75, 12"),
        _row("000003_02_01_030.png", 1, "2, 2, 12, 12", window="-1500, 500"),               # lung window
        _row("000005_01_01_052.png", 1, "1, 1, 5, 5", noisy=1),                              # noisy: never opened
        _row("000006_01_01_062.png", 1, "1, 1, 5, 5"),                                      # image missing
        _row("000007_01_01_073.png", 1, "1, 1, 5, 5", size="512, 512"),                     # PNG size differs
        _row("000008_01_01_011.png", 1, "1, 1, 5, 5"),                                      # 8-bit PNG
        _row("000009_01_01_040.png", 2, "1, 1, 5, 5"),                                      # official val
        _row("000010_01_01_015.png", 1, "1, 1, 5, 5"),                                      # all air: no tissue
        _row("000011_01_01_015.png", 1, "1, 1, 5, 5")])                                     # PNG without offset
    _png16(tmp_path / "Images_png" / "000003_01_01" / "016.png", -1000)
    _png16(tmp_path / "Images_png" / "000003_02_01" / "030.png", -500)
    _png16(tmp_path / "Images_png" / "000007_01_01" / "073.png", 0)
    for rel, value in (("000010_01_01/015.png", -1024 + m.HU_OFFSET), ("000011_01_01/015.png", 40)):
        (tmp_path / "Images_png" / rel).parent.mkdir(parents=True)
        Image.fromarray(np.full((30, 40), value, np.uint16)).save(tmp_path / "Images_png" / rel)
    p8 = tmp_path / "Images_png" / "000008_01_01" / "011.png"
    p8.parent.mkdir(parents=True)
    Image.fromarray(np.zeros((30, 40), np.uint8)).save(p8)
    for rel in ("Images_png/000005_01_01/052.png", "Images_png/000009_01_01/040.png",   # noisy and val key slices
                "Images_png/000003_01_01/017.png"):                                     # a context slice
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes(b"must never be opened")


def _entry(extra=None, labels=("lesion",), use=("train",)):
    args = {"module": "data_engine.adapters.custom.deeplesion_lesion", "mode": "lesion", "workers": 1, **(extra or {})}
    return {"id": "toy_deeplesion", "source": {"download_group": "toy_deeplesion"}, "adapter": "custom",
            "labels": [{"native": n, "target": n, "provenance": "x"} for n in labels],
            "split": {"use": list(use), "group_key": "patient_id"}, "adapter_args": args}


def test_end_to_end(tmp_path):
    _toy(tmp_path)
    st = Counter()
    recs = list(iter_dataset(_entry(), tmp_path, stats=st))
    assert [r["relpath"] for r in recs] == ["Images_png/000003_01_01/016.png", "Images_png/000003_02_01/030.png"]
    assert st["invalid_records"] == 0 and st["skipped_split:val"] == 1 and st["table_rows:test"] == 1
    assert st["skip:possibly_noisy"] == 1 and st["skip:missing_image"] == 1
    assert st["skip:size_differs_from_table"] == 1 and st["skip:not_16bit_L"] == 1 and st["skip:no_tissue_hu"] == 2
    assert st["unlisted_files:train"] == 2 and st["unlisted_files:val"] == 1   # noisy and context slice; val slice
    assert st["boxes_clipped"] == 1 and st["lesions_used"] == 3 and st["render:written"] == 2
    a, b = recs
    assert a["boxes"] == [[4.0, 9.0, 11.0, 11.0], [29.75, 1.5, 10.25, 10.0]]      # -0.5 shift; 2nd clipped at x = 40
    assert b["boxes"] == [[1.5, 1.5, 10.0, 10.0]]
    assert a["box_labels"] == ["lesion", "lesion"] and a["labels"] == ["lesion"] and a["count"] is None
    assert a["group"] == "000003" and b["group"] == "000003" and a["split"] == b["split"] in ("train", "holdout")
    assert a["official_split"] == "train" and a["size"] == [40, 30] and a["detection_ok"] is True
    assert a["ct_window"] == [-175.0, 275.0] and b["ct_window"] == [-1500.0, 500.0]
    assert (a["pixel_mm"], a["slice_mm"], a["key_slice"], a["series"]) == (0.7, 5.0, 16, "000003_01_01")
    img = np.asarray(Image.open(a["image"]))
    assert img.dtype == np.uint8 and img.shape == (30, 40)
    assert img[0, 0] == 0 and img[15, 10] == 156                  # -1000 HU -> 0; 100 HU -> 275/450*255 = 155.8
    lung = np.asarray(Image.open(b["image"]))
    assert lung[0, 0] == 128 and lung[15, 10] == 204               # -500 HU and 100 HU in the -1500..500 window
    st2 = Counter()
    again = list(iter_dataset(_entry({"detection_ok": False, "workers": 2}), tmp_path, stats=st2))
    assert st2["render:reused"] == 2 and [r["image"] for r in again] == [r["image"] for r in recs]
    assert all(r["detection_ok"] is False for r in again)


def test_test_material_on_disk_raises_before_any_read(tmp_path):
    _toy(tmp_path)
    t = tmp_path / "Images_png" / "000001_01_01" / "110.png"
    t.parent.mkdir(parents=True)
    t.write_bytes(b"official test slice - must never be opened")
    with pytest.raises(AdapterError, match="official test material on disk"):
        list(iter_dataset(_entry(), tmp_path))
    assert not (tmp_path / "_derived").exists()                    # nothing was rendered


def test_mode_and_label_checks(tmp_path):
    _toy(tmp_path)
    with pytest.raises(AdapterError, match="out of scope"):
        list(iter_dataset(_entry({"mode": "lesion_type"}), tmp_path))
    with pytest.raises(AdapterError, match="single native"):
        list(iter_dataset(_entry(labels=("lesion", "liver")), tmp_path))
