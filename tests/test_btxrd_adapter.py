"""BTXRD (btxrd_bone_tumor): registry entry, ledger row and member rules, and the adapter on a synthetic release: the centre
filter, subtype / normal labels from the summary table, LabelMe rectangles as boxes, pseudo-patient groups and the table,
count, flag and annotation guards. The real-data test runs once the zip is extracted after the stamp."""
import copy
import json
import zipfile
from collections import Counter
from pathlib import Path

import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, compact_root, iter_dataset, raw_available
from data_engine.adapters.custom import btxrd as m
from data_engine.download import _excluded, _extract_cfg, _wanted, raw_dir
from data_engine.registry.ledger import DATASETS, load_ledger, terms_hash
from data_engine.registry.validate import validate_entry
from package.model_card import split_phrase

ENTRY = yaml.safe_load((DATASETS / "btxrd_bone_tumor.yaml").read_text())


def test_registry_entry():
    assert validate_entry(ENTRY, "btxrd_bone_tumor") == []
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "btxrd"
    assert ENTRY["split"]["use"] == ["train"] and ENTRY["split"]["official"].startswith("none")
    lic = ENTRY["license"]
    assert lic["tier"] == "A" and lic["terms"].startswith("CC BY 4.0") and "centre 1" in lic["terms"]
    assert lic["needs_human"].startswith("(0) LEDGER STAMP PENDING") and "'btxrd_bone_tumor - " in lic["needs_human"]
    (ref,) = ENTRY["source"]["download"]
    assert (ref["ref"], ref["bytes"], ref["md5"]) == ("https://ndownloader.figshare.com/files/50653575", 840474929,
                                                      "59132a5036d030580ccade8add8f13df")
    assert sorted(lab["native"] for lab in ENTRY["labels"]) == sorted(m.SUBTYPES + [m.NORMAL])
    a = ENTRY["adapter_args"]
    assert a["centers"] == [1] and a["expected_rows"] == 3746
    assert sum(sum(d.values()) for d in a["expected"].values()) == 3746
    assert split_phrase(ENTRY) == "no official split; holdout by pseudo patient (centre, age, gender, subtype and " \
                                  "anatomical-site flags; the table has no patient id)"


def test_ledger_row_pending_or_human_stamped():
    row = load_ledger()["btxrd_bone_tumor"]
    assert row["terms_hash"] == terms_hash(ENTRY) and row["tier"] == "A" and row["status"] in ("pending", "approved")
    assert bool(row["approved_by"]) == bool(row["approved_date"]) == (row["status"] == "approved")


def test_member_rules():
    cfg = _extract_cfg("btxrd")
    keep = ["BTXRD/dataset.xlsx", "BTXRD/images/IMG000001.jpeg", "BTXRD/Annotations/IMG000001.json"]
    assert all(_wanted(n, False, cfg["exclude"], None) for n in keep)
    for name in ("BTXRD/~$dataset(total).xlsx", "__MACOSX/BTXRD/._x", "BTXRD/.DS_Store", "BTXRD/test/x.jpeg"):
        assert _excluded(name, cfg["exclude"]), name


# ---- synthetic release ---------------------------------------------------------------------------------------------------
HEADER = m.COLUMNS + ["upper limb", "lower limb", "pelvis", "frontal", "lateral", "oblique"]


def _xlsx(path: Path, rows: list[list]) -> None:
    def cell(ref, v):
        return f'<c r="{ref}" t="inlineStr"><is><t>{v}</t></is></c>'
    def col(i):
        s = ""
        i += 1
        while i:
            i, r = divmod(i - 1, 26)
            s = chr(65 + r) + s
        return s
    body = "".join(f'<row r="{k + 1}">' + "".join(cell(f"{col(j)}{k + 1}", v) for j, v in enumerate(r)) + "</row>"
                   for k, r in enumerate(rows))
    ns = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    rel = 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/workbook.xml", f'<workbook {ns} {rel}><sheets><sheet name="Sheet1" sheetId="1" r:id="rId1"/></sheets></workbook>')
        z.writestr("xl/_rels/workbook.xml.rels", '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/'
                   'relationships"><Relationship Id="rId1" Target="worksheets/sheet1.xml" Type="x"/></Relationships>')
        z.writestr("xl/worksheets/sheet1.xml", f"<worksheet {ns}><sheetData>{body}</sheetData></worksheet>")


def _row(iid, center, label=None, site="femur", age=30):
    r = {c: 0 for c in HEADER}
    r.update({"image_id": iid, "center": center, "age": age, "gender": "F", site: 1})
    if label:
        r.update({"tumor": 1, label: 1, ("benign" if label in m.BENIGN else "malignant"): 1})
    return [r[c] for c in HEADER]


ROWS = [("IMG000001.jpeg", 1, None), ("IMG000002.jpeg", 1, "osteosarcoma"), ("IMG000003.jpeg", 1, "osteochondroma"),
        ("IMG000004.jpeg", 2, "osteochondroma"), ("IMG000005.jpeg", 3, None)]


def make_raw(tmp: Path, rows=ROWS, shapes=None) -> Path:
    raw = tmp / "raw"
    base = raw / "BTXRD"
    (base / "images").mkdir(parents=True)
    (base / "Annotations").mkdir()
    for iid, center, lab in rows:
        Image.new("L", (64, 48), 100).save(base / "images" / iid)
        if lab:
            sh = shapes if shapes is not None else [
                {"label": lab, "shape_type": "rectangle", "points": [[10, 5], [30, 25]]},
                {"label": lab, "shape_type": "polygon", "points": [[12, 6], [28, 6], [20, 24]]}]
            (base / "Annotations" / iid.replace(".jpeg", ".json")).write_text(
                json.dumps({"shapes": sh, "imageWidth": 64, "imageHeight": 48}))
    _xlsx(base / "dataset.xlsx", [HEADER] + [_row(i, c, lab) for i, c, lab in rows])
    return raw


def entry(**args) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({"expected_rows": 5, "expected": {"1": {"normal": 1, "benign": 1, "malignant": 1},
                                                               "2": {"benign": 1}, "3": {"normal": 1}},
                              "multi_subtype_skip": [], **args})        # the release's list names a real row
    return e


def run(raw: Path, **args):
    stats = Counter()
    return list(iter_dataset(entry(**args), raw, raw.parent / "work", stats, source="raw")), stats


def test_records_centre_1_only(tmp_path):
    recs, st = run(make_raw(tmp_path))
    by = {Path(r["relpath"]).name: r for r in recs}
    assert sorted(by) == ["IMG000001.jpeg", "IMG000002.jpeg", "IMG000003.jpeg"]
    assert st["skip:center_2"] == 1 and st["skip:center_3"] == 1
    assert by["IMG000001.jpeg"]["labels"] == ["normal"] and by["IMG000001.jpeg"]["boxes"] == []
    r = by["IMG000002.jpeg"]
    assert r["labels"] == ["osteosarcoma"] and r["boxes"] == [[10.0, 5.0, 20.0, 20.0]] and r["box_labels"] == ["osteosarcoma"]
    assert r["detection_ok"] is True and r["group"] == "c1|30|F|osteosarcoma|femur"


@pytest.mark.parametrize("problem", ["flags", "count", "missing_json", "outside", "extra_image"])
def test_drift_raises(tmp_path, problem):
    rows = list(ROWS)
    shapes = None
    if problem == "outside":
        shapes = [{"label": "x", "shape_type": "rectangle", "points": [[50, 5], [90, 25]]}]
    raw = make_raw(tmp_path, rows, shapes)
    base = raw / "BTXRD"
    if problem == "flags":
        hdr = HEADER
        bad = _row("IMG000002.jpeg", 1, "osteosarcoma")
        bad[hdr.index("benign")] = 1
        _xlsx(base / "dataset.xlsx", [hdr] + [bad if r[0] == "IMG000002.jpeg" else r for r in
                                              [_row(i, c, lab) for i, c, lab in rows]])
    if problem == "missing_json":
        (base / "Annotations" / "IMG000003.json").unlink()
    if problem == "extra_image":
        Image.new("L", (4, 4)).save(base / "images" / "IMG000099.jpeg")
    with pytest.raises(AdapterError):
        run(raw, **({"expected": {"1": {"normal": 2}}} if problem == "count" else {}))


def test_unpaired_shapes_mark_detection_incomplete(tmp_path):
    shapes = [{"label": "t", "shape_type": "rectangle", "points": [[10, 5], [30, 25]]},
              {"label": "t", "shape_type": "rectangle", "points": [[35, 5], [50, 25]]},
              {"label": "t", "shape_type": "polygon", "points": [[12, 6], [28, 6], [20, 24]]}]
    recs, st = run(make_raw(tmp_path, shapes=shapes))
    r = [x for x in recs if x["labels"] == ["osteosarcoma"]][0]
    assert r["count"] == 2 and r["detection_ok"] is False and st["rectangles_differ_from_polygons"] == 2


def _multi_raw(tmp: Path, subs=("osteochondroma", "synovial osteochondroma"), benign=1, malignant=0) -> Path:
    """The synthetic release with IMG000003 flagging several subtypes (as the release's IMG001276.jpeg, read 2026-12-07)."""
    raw = make_raw(tmp)
    rows = [_row(i, c, lab) for i, c, lab in ROWS]
    multi = {c: 0 for c in HEADER}
    multi.update({"image_id": "IMG000003.jpeg", "center": 1, "age": 30, "gender": "F", "femur": 1, "tumor": 1,
                  "benign": benign, "malignant": malignant, **{s: 1 for s in subs}})
    rows[2] = [multi[c] for c in HEADER]
    _xlsx(raw / "BTXRD" / "dataset.xlsx", [HEADER] + rows)
    return raw


def test_listed_multi_subtype_row_is_skipped(tmp_path):
    recs, st = run(_multi_raw(tmp_path), multi_subtype_skip=["IMG000003.jpeg"])
    assert sorted(Path(r["relpath"]).name for r in recs) == ["IMG000001.jpeg", "IMG000002.jpeg"]
    assert st["skip:multiple_subtypes"] == 1 and st["skip:center_2"] == 1 and st["skip:center_3"] == 1
    rows = m.read_table(tmp_path / "raw" / "BTXRD", 5, ["IMG000003.jpeg"])
    r = [x for x in rows if x["image_id"] == "IMG000003.jpeg"][0]
    assert r["_label"] is None and r["_kind"] == "benign" and r["_skip"] == "multiple_subtypes"
    assert r["_group"] == "c1|30|F|osteochondroma+synovial osteochondroma|femur"


@pytest.mark.parametrize("problem", ["unlisted", "mixed_groups", "listed_single", "listed_normal", "listed_absent"])
def test_multi_subtype_drift_raises(tmp_path, problem):
    if problem == "unlisted":                          # a multi-subtype row that the registry does not list
        raw, skip = _multi_raw(tmp_path), []
    elif problem == "mixed_groups":                    # a benign and a malignant subtype: inconsistent even when listed
        raw, skip = _multi_raw(tmp_path, ("osteochondroma", "osteosarcoma")), ["IMG000003.jpeg"]
    elif problem == "listed_single":                   # a listed row that flags one subtype only
        raw, skip = make_raw(tmp_path), ["IMG000003.jpeg"]
    elif problem == "listed_normal":                   # a listed normal row
        raw, skip = make_raw(tmp_path), ["IMG000001.jpeg"]
    else:                                              # a listed row that is not in the table
        raw, skip = make_raw(tmp_path), ["IMG009999.jpeg"]
    with pytest.raises(AdapterError):
        run(raw, multi_subtype_skip=skip)


def test_registry_lists_the_release_multi_subtype_row():
    assert ENTRY["adapter_args"]["multi_subtype_skip"] == ["IMG001276.jpeg"]


REAL = raw_dir(ENTRY)


@pytest.mark.skipif(not raw_available(REAL) or not (REAL / "BTXRD" / "dataset.xlsx").is_file(), reason="BTXRD raw not on disk")
def test_real_table():
    rows = m.read_table(REAL / "BTXRD", 3746, ENTRY["adapter_args"]["multi_subtype_skip"])
    assert sum(1 for r in rows if str(r["center"]) == "1") == 2938
    assert [r["image_id"] for r in rows if r.get("_skip")] == ["IMG001276.jpeg"]
    with pytest.raises(AdapterError):                  # without the list, the two-subtype row stops the build
        m.read_table(REAL / "BTXRD", 3746)


def test_build_recorded():
    """Built 2026-12-07 (worktree w1b-xray): centre 1 only, the two-subtype row skipped, counts recorded."""
    a = ENTRY["adapter_args"]
    assert a["status"].startswith("BUILT 2026-12-07")
    vc = a["verified_counts"]
    assert vc["records"] == {"train": 2646, "holdout": 291} and vc["groups"] == {"train": 717, "holdout": 64}
    assert vc["skipped"] == {"center_2": 549, "center_3": 259, "multiple_subtypes": 1}
    per_label = {lab: sum(vc[lab].values()) for lab in m.SUBTYPES + [m.NORMAL]}
    assert sum(per_label.values()) == 2937 == 2938 - 1 and per_label["normal"] == 1593
    # benign / malignant of centre 1 (paper Table 2: 1,110 / 235) minus the skipped benign row
    assert sum(per_label[s] for s in m.BENIGN) == 1109 and sum(per_label[s] for s in m.MALIGNANT) == 235


CACHE = compact_root() / "btxrd_bone_tumor"


@pytest.mark.skipif(not (CACHE / "manifest.json").is_file(), reason="BTXRD compact cache not built")
def test_real_cache_counts():
    mf = json.loads((CACHE / "manifest.json").read_text())
    vc = ENTRY["adapter_args"]["verified_counts"]
    assert mf["records"] == 2937 and mf["splits"] == vc["records"] and mf["n_errors"] == 0
    assert mf["verified"]["ok"] is True and mf["verified"]["missing_in_cache"] == 0
    st = mf["adapter_stats"]
    assert {k.split(":", 1)[1]: v for k, v in st.items() if k.startswith("skip:")} == vc["skipped"]
    assert st["rectangles_differ_from_polygons"] == 4
    recs = [json.loads(line) for line in open(CACHE / "records.jsonl")]
    per = Counter((r["labels"][0], r["split"]) for r in recs)
    for lab in m.SUBTYPES + [m.NORMAL]:
        assert {s: n for (k, s), n in per.items() if k == lab} == vc[lab], lab
    assert {s: len({r["group"] for r in recs if r["split"] == s}) for s in ("train", "holdout")} == vc["groups"]
    assert not {r["group"] for r in recs if r["split"] == "train"} & {r["group"] for r in recs if r["split"] == "holdout"}
    tumour = [r for r in recs if r["labels"] != [m.NORMAL]]
    assert len(tumour) == 1344 and all(r["boxes"] and r["box_labels"] == r["labels"] * len(r["boxes"]) for r in tumour)
    assert sum(len(r["boxes"]) for r in recs) == 1614 and sum(r.get("detection_ok") is False for r in recs) == 4
    assert not [r for r in recs if "IMG001276" in r["relpath"]]                 # the two-subtype row
