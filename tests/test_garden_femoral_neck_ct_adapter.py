import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, check_record, iter_dataset
from data_engine.adapters.custom import garden_femoral_neck_ct as m

NATIVES = {"Type I", "Type II", "Type III", "Type IV"}
VALUES = {"1": "Type I", "2": "Type II", "3": "Type III", "4": "Type IV"}
CSV_NAME = "_downloads/253bb8fe65_content"
VIEWS = ["axial_original", "coronal_original"]
PROJECTION = {"view": "coronal_original", "series_below": 100}


# ---- synthetic release ---------------------------------------------------------------------------------------------
def pixels(seed, size=(24, 24)):
    return np.random.default_rng(seed).integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)


def write_jpg(path: Path, seed, size=(24, 24)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels(seed, size)).save(path, format="JPEG", quality=90)


def pacs(series, instance, image_id, ext="JPG", wi=None):
    return f"{series}-{instance}_1_{'' if wi is None else f'WI_{wi}_'}{image_id:08X}.{ext}"


A = 0x00100000                                  # exam A (Type IV): axial series 5 + coronal series 603 3,000 ids later
B = 0x00300000                                  # exam B (Type I), 2M ids away
C = 0x00500000                                  # exam C (Type II), coronal only
D = 0x00700000                                  # exam D (Type III): one axial instance stored twice (a copy pair)
E, F = 0x00B00000, 0x00D00000                    # a topogram and a radiograph (projection images)
# (split, view, file name, garden_type, pixel seed or None for 'row only'); every file is written unless seed is None
RELEASE = [
    ("train", "axial_original", pacs(5, 10, A + 10), "4", 1),
    ("val", "axial_original", pacs(5, 11, A + 11), "4", 2),             # consecutive slices split across train/val
    ("train", "axial_original", pacs(5, 12, A + 12, ext="jpg"), "4", 3),
    ("train", "coronal_original", pacs(603, 30, A + 3030), "4", 4),
    ("val", "coronal_original", pacs(603, 31, A + 3031, wi="20230101"), "4", 5),
    ("train", "axial_original", pacs(2, 7, B + 7), "1", 6),
    ("val", "axial_original", pacs(2, 8, B + 9), "1", 7),               # step 2 between instances
    ("train", "coronal_original", pacs(1030, 5, C + 5), "2", 8),
    ("train", "axial_original", pacs(6, 16, D + 32), "3", 9),
    ("val", "axial_original", pacs(6, 16, D + 33), "3", 9),            # identical pixels: a copy, dropped
    ("val", "axial_original", pacs(6, 17, D + 34), "3", 10),
    ("train", "coronal_original", pacs(1, 1, E), "4", 11),              # topogram (series 1): projection, skipped
    ("train", "coronal_original", pacs(3, 1, F), "2", 12),              # radiograph (written large below)
    ("train", "axial_original", "1000001_20230101_6_81.jpg", "", 13),   # dated name with a blank label
    ("train", "axial_occlusion_removed", pacs(5, 10, A + 10), "4", 1),  # unused view
]
UNLABELLED = [("val", "coronal_original", pacs(604, 3, 0x00900000), 14),
              ("train", "axial_original", "7-61_1_00000001_1.JPG", 15)]
TEST_ROWS = [b"img-99999-00001.jpg,4,test,axial_original",
             b"\xd0\xc2\xbd\xa8 (2).JPG,3,test,coronal_original"]          # GBK bytes: never decoded strictly


def write_csv(path: Path, rows, extra_lines=(), header=b"filename,garden_type,split,view_type"):
    lines = [header] + [f"{fn},{gt},{s},{v}".encode() for s, v, fn, gt, _ in rows] + list(extra_lines)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\r\n".join(lines) + b"\r\n")


def write_release(raw: Path, rows=RELEASE, unlabelled=UNLABELLED, test_rows=TEST_ROWS):
    for split, view, fn, _, seed in rows:
        if seed is not None:
            size = (1600, 1200) if fn.startswith("3-1_1_") else (24, 24)
            write_jpg(raw / "classification" / split / view / fn, seed, size)
    for split, view, fn, seed in unlabelled:
        write_jpg(raw / "classification" / split / view / fn, seed)
    for split in ("train", "val"):
        for view in VIEWS:
            (raw / "classification" / split / view).mkdir(parents=True, exist_ok=True)
    (raw / "classification" / "~$lock.xlsx").write_bytes(b"\x00" * 165)
    write_csv(raw / CSV_NAME, rows, test_rows)
    (raw / "download_log.jsonl").write_text("{}\n")
    return raw


def make_args(**over):
    args = {"root": "classification", "labels_csv": CSV_NAME, "label_values": dict(VALUES), "views": list(VIEWS),
            "projection": dict(PROJECTION), "link_gap": 10000, "holdout_frac": 1.0}
    args.update(over)
    return {k: v for k, v in args.items() if v is not None}


def make_entry(args):
    return {"id": "garden_femoral_neck_ct", "adapter": "custom", "role": "msv_ood",
            "labels": [{"native": n} for n in sorted(NATIVES)], "split": {"use": ["train", "val"]},
            "source": {"download_group": "garden_femoral_neck_ct"}, "adapter_args": args}


def run(raw, **over):
    args = make_args(**over)
    ctx = Context(make_entry(args), raw, raw / "work", args)
    return list(m.iter_records(ctx)), ctx.stats


@pytest.fixture()
def fake_raw(tmp_path):
    return write_release(tmp_path / "raw")


# ---- pure helpers --------------------------------------------------------------------------------------------------
def test_parse_name():
    assert m.parse_name("5-101_1_00ABC123.JPG") == m.PacsName(5, 101, 0x00ABC123)
    assert m.parse_name("603-31_1_WI_20230101_0012AB34.jpg") == m.PacsName(603, 31, 0x0012AB34)
    for bad in ("1000001_20230101_6_81.jpg", "7-61_1_00000001_1.JPG", "5-101_1_00abc123.JPG", "5-101_1_00ABC12.JPG",
                "5-101_2_00ABC123.JPG", "5-101_1_00ABC123.png", "123456_00000002.JPG", "img-99999-00001.jpg"):
        assert m.parse_name(bad) is None


def test_arg_validation():
    assert m.label_values({"label_values": {1: "Type I", 2: "Type II", 3: "Type III", 4: "Type IV"}}, NATIVES) == VALUES
    for bad in ({}, {"label_values": {"1": "Type I"}}, {"label_values": {**VALUES, "5": "Type V"}}, {"label_values": "1-4"}):
        with pytest.raises(AdapterError, match="label_values"):
            m.label_values(bad, NATIVES)
    assert m.views({"views": VIEWS}) == VIEWS
    for bad in ({}, {"views": ["axial"]}, {"views": ["axial_original", "axial_original"]}, {"views": "axial_original"}):
        with pytest.raises(AdapterError, match="views"):
            m.views(bad)
    assert m.projection_rule({"projection": PROJECTION}) == ("coronal_original", 100)
    assert m.projection_rule({}) is None
    for bad in ({"view": "coronal", "series_below": 100}, {"view": "coronal_original", "series_below": 0}, "coronal"):
        with pytest.raises(AdapterError, match="projection"):
            m.projection_rule({"projection": bad})
    assert m.link_gap({"link_gap": "10000"}) == 10000
    for bad in ({}, {"link_gap": 0}):
        with pytest.raises(AdapterError, match="link_gap"):
            m.link_gap(bad)


def test_read_rows(tmp_path):
    p = tmp_path / "t.csv"
    write_csv(p, RELEASE[:2], TEST_ROWS)
    rows = m.read_rows(p)
    assert len(rows) == 4 and rows[0] == {"filename": pacs(5, 10, A + 10), "garden_type": "4", "split": "train",
                                          "view_type": "axial_original"}
    assert rows[3]["split"] == "test" and not m._utf8(rows[3]["filename"])          # surrogate escapes, not an error
    p.write_bytes(b"\xef\xbb\xbffilename,garden_type,split,view_type\r\na.jpg,1,train,axial_original\r\n")   # BOM
    assert m.read_rows(p)[0]["filename"] == "a.jpg"
    p.write_bytes(b"filename,label,split,view_type\r\na.jpg,1,train,axial_original\r\n")
    with pytest.raises(AdapterError, match="header"):
        m.read_rows(p)
    p.write_bytes(b"filename,garden_type,split,view_type\r\na.jpg,1,train\r\n")
    with pytest.raises(AdapterError, match="3 fields"):
        m.read_rows(p)
    p.write_bytes(b'filename,garden_type,split,view_type\r\n"a\r\nb.jpg",1,train,axial_original\r\n')
    with pytest.raises(AdapterError, match="rows parsed from"):
        m.read_rows(p)


def test_usable_rows_drop_test_rows_first(tmp_path):
    ctx = Context(make_entry(make_args()), tmp_path, tmp_path, make_args())
    rows = [{"filename": "\udcd0\udcc2.JPG", "garden_type": "x", "split": "test", "view_type": "garbage"},
            {"filename": "a.jpg", "garden_type": "1", "split": "Train", "view_type": "axial_original"},
            {"filename": "b.jpg", "garden_type": "2", "split": "val", "view_type": "3d_projection_original"}]
    assert m.usable_rows(ctx, rows, VIEWS) == [{**rows[1], "split": "train"}]
    assert ctx.stats["skipped_split:test"] == 1 and ctx.stats["table_rows:train"] == 1 and ctx.stats["table_rows:val"] == 1
    with pytest.raises(AdapterError, match="unknown split"):
        m.usable_rows(ctx, [{**rows[1], "split": "holdout"}], VIEWS)
    with pytest.raises(AdapterError, match="not valid UTF-8"):
        m.usable_rows(ctx, [{**rows[0], "split": "val", "view_type": "axial_original"}], VIEWS)
    with pytest.raises(AdapterError, match="unknown view_type"):
        m.usable_rows(ctx, [{**rows[1], "view_type": "axial"}], VIEWS)


def _cand(rel, image_id, label, pix):
    return m.Candidate(rel, Path(rel), "train", "axial_original", m.PacsName(5, 1, image_id), label, pix)


def test_keep_unique_and_exam_groups():
    a, b, c = _cand("t/a", 0x20, "Type III", "p1"), _cand("v/b", 0x21, "Type III", "p1"), _cand("t/c", 0x22, "Type III", "p2")
    st = Counter()
    assert m.keep_unique([b, c, a], st) == [c, a] and st["skip:duplicate_image"] == 1          # the lower image id wins
    with pytest.raises(AdapterError, match="identical pixels under two labels"):
        m.keep_unique([a, _cand("t/x", 0x99, "Type IV", "p1")], Counter())
    d, e = _cand("t/d", 0x22 + 10000, "Type III", "p3"), _cand("t/e", 0x22 + 20001, "Type I", "p4")
    g = m.exam_groups([e, d, c, a], 10000)
    assert g == {"t/a": "exam_00000020", "t/c": "exam_00000020", "t/d": "exam_00000020", "t/e": f"exam_{0x22 + 20001:08X}"}
    assert len(set(m.exam_groups([e, d, c, a], 9999).values())) == 3
    with pytest.raises(AdapterError, match="two labels"):
        m.exam_groups([e, d, c, a], 10001)


# ---- end to end on a synthetic release -----------------------------------------------------------------------------
def test_iter_records(fake_raw):
    recs, st = run(fake_raw)
    assert all(check_record(r, NATIVES) == [] for r in recs)
    by = {r["relpath"]: r for r in recs}
    assert len(by) == len(recs) == 10                       # 15 rows - occlusion twin - blank - 2 projections - 1 copy
    assert Counter(r["labels"][0] for r in recs) == {"Type IV": 5, "Type I": 2, "Type II": 1, "Type III": 2}
    root = "classification"
    a_ax = f"{root}/train/axial_original/{pacs(5, 10, A + 10)}"
    a_co = f"{root}/val/coronal_original/{pacs(603, 31, A + 3031, wi='20230101')}"
    assert by[a_ax]["group"] == by[a_co]["group"] == f"exam_{A + 10:08X}"            # axial + coronal of one exam
    assert {r["group"] for r in recs} == {f"exam_{x:08X}" for x in (A + 10, B + 7, C + 5, D + 32)} and st["groups"] == 4
    assert f"{root}/train/axial_original/{pacs(6, 16, D + 32)}" in by                    # the lower id of the copy pair
    assert f"{root}/val/axial_original/{pacs(6, 16, D + 33)}" not in by
    r = by[a_co]
    assert r["labels"] == ["Type IV"] and r["official_split"] == "val" and r["view"] == "coronal_original"
    assert r["series"] == 603 and r["instance"] == 31 and r["size"] == [24, 24] and r["count"] is None
    assert r["image"] == str(fake_raw / r["relpath"]) and r["boxes"] == [] and r["mask"] is None
    assert r["dataset_id"] == "garden_femoral_neck_ct"
    assert all(rec["split"] == "holdout" for rec in recs)                              # holdout_frac 1.0
    assert Counter(rec["official_split"] for rec in recs) == {"train": 6, "val": 4}
    assert st["table_rows"] == 17 and st["skipped_split:test"] == 2 and st["table_rows:train"] == 10
    assert st["table_rows:val"] == 5 and st["skip:blank_label"] == 1 and st["skip:duplicate_image"] == 1
    assert st["skip:projection:topogram:Type IV"] == 1 and st["skip:projection:radiograph:Type II"] == 1
    assert st["unlabelled_files:coronal_original"] == 1 and st["unlabelled_files:axial_original"] == 1
    assert st["files:train:axial_original"] == 6 and st["files:val:coronal_original"] == 2
    assert st["image:RGB:24x24"] == 11 and "image:RGB:1600x1200" not in st


def test_iter_dataset_runs_the_module_through_the_core(fake_raw, tmp_path, monkeypatch):
    monkeypatch.setenv("MMBU_COMPACT_ROOT", str(tmp_path / "compact"))
    st = Counter()
    recs = list(iter_dataset(make_entry(make_args()), fake_raw, tmp_path / "work", st, source="raw"))
    assert len(recs) == st["records"] == 10 and st["invalid_records"] == 0 and st["split:holdout"] == 10


def test_official_test_material_is_never_opened(fake_raw, monkeypatch):
    """A test folder on disk (never extracted in the real raw dir) and test rows naming it are never read."""
    bad = fake_raw / "classification" / "test" / "axial_original" / pacs(5, 99, A + 99)
    bad.parent.mkdir(parents=True)
    bad.write_bytes(b"not a jpeg")
    rows = RELEASE + [("test", "axial_original", pacs(5, 99, A + 99), "4", None)]
    write_csv(fake_raw / CSV_NAME, rows, TEST_ROWS)
    opened = []
    real_open = m.Image.open

    def spy(fp, *a, **k):
        opened.append(str(fp))
        return real_open(fp, *a, **k)
    monkeypatch.setattr(m.Image, "open", spy)
    recs, st = run(fake_raw)
    assert len(recs) == 10 and st["skipped_split:test"] == 3
    assert opened and not any("/test/" in p for p in opened)
    assert not any("/test/" in r["relpath"] for r in recs)
    projections = [p for p in opened if "/3-1_1_" in p or "/1-1_1_" in p]               # header reads only
    assert len(projections) == 2


def test_guards(fake_raw, tmp_path):
    run(fake_raw)                                                                       # the fixture itself is clean

    def variant(name, rows=RELEASE, **kw):
        return write_release(tmp_path / name, rows, **kw)
    with pytest.raises(AdapterError, match="garden_type '5'"):
        run(variant("v1", RELEASE + [("train", "axial_original", pacs(5, 13, A + 13), "5", 20)]))
    with pytest.raises(AdapterError, match="not on disk"):
        run(variant("v2", RELEASE + [("val", "axial_original", pacs(5, 14, A + 14), "4", None)]))
    with pytest.raises(AdapterError, match="PACS-style name"):
        run(variant("v3", RELEASE + [("train", "axial_original", "1000001_20230101_6_85.jpg", "4", 21)]))
    with pytest.raises(AdapterError, match="listed twice"):
        run(variant("v4", RELEASE + [RELEASE[0]]))
    with pytest.raises(AdapterError, match="identical pixels under two labels"):        # a Type IV slice copied as Type I
        run(variant("v5", RELEASE + [("train", "axial_original", pacs(2, 9, B + 11), "1", 1)]))
    with pytest.raises(AdapterError, match="two labels"):
        run(fake_raw, link_gap=10 ** 9)
    with pytest.raises(AdapterError, match="label table .* is missing"):
        run(fake_raw, labels_csv="_downloads/nope")
    with pytest.raises(AdapterError, match="label table .* is missing"):
        run(fake_raw, labels_csv=None)
    raw = variant("v6")
    (raw / "classification" / "val" / "coronal_original").rename(raw / "classification" / "val" / "coronal_x")
    with pytest.raises(AdapterError, match="not on disk"):
        run(raw)
    raw = variant("v7", [r for r in RELEASE if r[0] == "train" and r[3] == ""])          # only a blank-label row
    with pytest.raises(AdapterError, match="no labelled CT images"):
        run(raw)
    raw = variant("v8")
    multi = raw / "classification" / "train" / "axial_original" / pacs(5, 10, A + 10)
    Image.fromarray(pixels(1)).save(multi.with_suffix(".tif"), format="TIFF", save_all=True,
                                    append_images=[Image.fromarray(pixels(2))])
    multi.with_suffix(".tif").replace(multi)
    with pytest.raises(AdapterError, match="2 frames"):
        run(raw)


def test_projection_rule_can_be_unset(fake_raw):
    recs, st = run(fake_raw, projection=None)
    assert len(recs) == 12 and not any(k.startswith("skip:projection") for k in st)


# ---- registry ------------------------------------------------------------------------------------------------------
def test_registry_entry_agrees_with_the_module():
    from data_engine.registry.ledger import DATASETS
    e = yaml.safe_load((DATASETS / "garden_femoral_neck_ct.yaml").read_text())
    a = e["adapter_args"]
    assert e["role"] == "msv_ood" and e["adapter"] == "custom" and e["source"]["download_group"] == "garden_femoral_neck_ct"
    assert {lab["native"] for lab in e["labels"]} == NATIVES
    assert m.label_values(a, NATIVES) == VALUES
    assert m.views(a) == VIEWS and m.projection_rule(a) == ("coronal_original", 100) and m.link_gap(a) == 10000
    assert a["labels_csv"] == CSV_NAME and a["root"] == "classification" and float(a["holdout_frac"]) == 1.0
    assert "split_from" not in a and "group_from" not in a
    assert e["split"]["use"] == ["train", "val"] and [t["type"] for t in e["tasks"]] == ["ungrounded_classification"]
    assert e["metadata"]["modality"] == "ct"
    assert json.dumps(e).count("classification/test") >= 1                              # the exclusion is documented
