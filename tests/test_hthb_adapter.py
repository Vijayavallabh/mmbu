"""HuBMAP + HPA 'Hacking the Human Body' (hthb_lung_alveolus, hthb_prostate_acinus, hthb_spleen_white_pulp): the member-list
builder on a synthetic data.zip (public lung / prostate / spleen only; kidney and large intestine excluded; the test images and
both CSVs never listed; only minimal_metadata.csv read; the paper's counts enforced), the adapter on a synthetic extraction
(the guard against any file outside the list, rings as instances with the organisers' area rule, boxes, groups, counts), the
fetch_config guards checked on the real member-name shapes, the three registry entries and their pending ledger rows. Tests
that need the real list or cache skip until they exist (after the ledger stamp)."""
import copy
import csv
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, compact_root, iter_dataset
from data_engine.adapters.custom import hthb as ad
from data_engine.adapters.masks import segmentation_to_mask
from data_engine.download import _excluded, _extract_cfg
from data_engine.fetch_lists import hthb_members as hm
from data_engine.guard import ComplianceError
from data_engine.registry.ledger import DATASETS, assert_dataset_approved, load_entries, load_ledger, terms_hash

IDS = {"lung": "hthb_lung_alveolus", "prostate": "hthb_prostate_acinus", "spleen": "hthb_spleen_white_pulp"}
ENTRIES = {o: yaml.safe_load((DATASETS / f"{i}.yaml").read_text()) for o, i in IDS.items()}

# ---- a synthetic data.zip -------------------------------------------------------------------------------------------------
PUBLIC = {"kidney": 2, "largeintestine": 1, "lung": 2, "prostate": 3, "spleen": 1}      # stands in for the paper's Table 1


def hpa(organ: str, k: int) -> str:
    return f"{1000 + k}_{5000 + k}_A_{k % 3 + 1}_4_{organ}"


def synthetic_listing():
    """(member names, metadata rows): per organ PUBLIC[o] public HPA images, one private HPA image, one HuBMAP tile; plus
    one HPA-named lung image without a metadata row (as in the real archive)."""
    names = ["data/", "data/images/", "data/annotations/", hm.MINIMAL, hm.EXTENDED]
    rows = []
    for organ in hm.ORGANS:
        names += [f"data/images/{organ}/", f"data/annotations/{organ}/"]
        stems = [(hpa(organ, k), "public") for k in range(PUBLIC[organ])]
        stems += [(hpa(organ, 50), "private"), (f"D071-RLL-17B5-2_0_1323_25_{organ}", "hubmap")]
        for k, (stem, dtype) in enumerate(stems):
            names += [hm.image_member(organ, stem), hm.annotation_member(organ, stem)]
            rows.append({"tissue_name": organ, "antibody_id": "1000.0", "patient_id": f"{100 + k % 2}.0", "age": "45.0",
                         "sex": "Male" if k % 2 else "Female", "tmaslide_id": "5000.0", "data_type": dtype,
                         "filename": stem})
    names += [hm.image_member("lung", hpa("lung", 77)), hm.annotation_member("lung", hpa("lung", 77))]
    return names, rows


def cd_of(names, **over) -> dict:
    """{member: (bytes, crc32)} as the central directory gives them (no member read); over: member -> (bytes, crc32)."""
    return {n: over.get(n, (8, "00000000")) for n in names if not n.endswith("/")}


EMPTY_OUTLINE = (76, "6f24e7d8")        # a UTF-8 BOM and one Feature with an empty Polygon (the real lung annotation)


def minimal_csv(rows) -> bytes:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=[""] + list(hm.COLUMNS))               # pandas-style index column first
    w.writeheader()
    for i, r in enumerate(rows):
        w.writerow({"": i, **r})
    return ("﻿" + buf.getvalue()).encode()


def make_zip(path: Path, names, rows) -> Path:
    with zipfile.ZipFile(path, "w") as z:
        for n in names:
            if n.endswith("/"):
                z.writestr(n, b"")
            elif n == hm.MINIMAL:
                z.writestr(n, minimal_csv(rows))
            elif n == hm.EXTENDED:
                z.writestr(n, b"filename,rle,Usage\nx,1 2,Private\n")
            else:
                z.writestr(n, b"\x00" * 8)
    return path


@pytest.fixture
def paper(monkeypatch):
    monkeypatch.setattr(hm, "PAPER_PUBLIC", dict(PUBLIC))
    monkeypatch.setattr(hm, "PUBLIC_WITHOUT_OUTLINE", {})


def test_builder_selects_public_lung_prostate_spleen_only(paper):
    names, rows = synthetic_listing()
    out = hm.select(names, rows, cd_of(names))
    want = sorted(m for o in hm.KEEP for k in range(PUBLIC[o])
                  for m in (hm.image_member(o, hpa(o, k)), hm.annotation_member(o, hpa(o, k))))
    assert out["members"] == want and len(want) == 2 * (2 + 3 + 1)
    private = {hpa(o, 50) for o in hm.ORGANS}
    assert not any(m.endswith(".csv") or "/kidney/" in m or "/largeintestine/" in m or "D071" in m
                   or Path(m).stem in private for m in out["members"])
    assert out["excluded_training"] == {"kidney": [hpa("kidney", 0), hpa("kidney", 1)],
                                        "largeintestine": [hpa("largeintestine", 0)]}
    assert out["counts"]["kept_images"] == {"lung": 2, "prostate": 3, "spleen": 1}
    assert out["counts"]["kept_donors"] == {"lung": 2, "prostate": 2, "spleen": 1, "distinct": 2}
    assert out["excluded_without_outline"] == {}
    assert out["counts"]["pairs_without_metadata"] == [f"lung/{hpa('lung', 77)}"]
    assert out["images"][f"lung/{hpa('lung', 1)}"] == {"organ": "lung", "patient_id": "101", "antibody_id": "1000",
                                                      "tmaslide_id": "5000"}
    assert set(out["paper_check"]) == set(hm.ORGANS)


@pytest.mark.parametrize("change, match", [
    (lambda n, r: r.__setitem__(0, {**r[0], "data_type": "train"}), "data_type"),
    (lambda n, r: r.__setitem__(0, {**r[0], "tissue_name": "liver"}), "tissue_name"),
    (lambda n, r: r.append(dict(r[0])), "listed twice"),
    (lambda n, r: r.append({**r[0], "filename": "999_9_A_1_4_kidney"}), "no image"),
    (lambda n, r: n.append("data/images/lung/extra_lung.png"), "unexpected member"),
    (lambda n, r: n.remove(hm.annotation_member("spleen", hpa("spleen", 0))), "without annotation"),
    (lambda n, r: [x.update(data_type="public") for x in r if x["filename"].startswith("D071")], "not an HPA-named"),
    (lambda n, r: [x.update(data_type="private") for x in r if x["filename"] == hpa("lung", 0)], "paper Table 1"),
])
def test_builder_refuses(paper, change, match):
    names, rows = synthetic_listing()
    change(names, rows)
    with pytest.raises(ValueError, match=match):
        hm.select(names, rows, cd_of(names))


def test_builder_sets_aside_public_rows_without_outline(paper, monkeypatch):
    """The deposit marks 49 lung images 'public'; the paper's Table 1 counts 48. The 49th, 38829_81799_A_2_4_lung, has an
    annotation holding no outline (76 bytes: a BOM and one Feature with an empty Polygon). It is set aside by name, pinned by
    its central-directory size and CRC, and never listed."""
    names, rows = synthetic_listing()
    stem = hpa("lung", 60)
    names += [hm.image_member("lung", stem), hm.annotation_member("lung", stem)]
    rows.append({**rows[0], "tissue_name": "lung", "data_type": "public", "filename": stem})
    cd = cd_of(names, **{hm.annotation_member("lung", stem): EMPTY_OUTLINE})
    with pytest.raises(ValueError, match="paper Table 1"):                 # 3 public lung rows, the paper says 2
        hm.select(names, rows, cd)
    monkeypatch.setattr(hm, "PUBLIC_WITHOUT_OUTLINE", {"lung": {stem: EMPTY_OUTLINE}})
    out = hm.select(names, rows, cd)
    assert not any(stem in m for m in out["members"]) and len(out["members"]) == 12
    assert out["excluded_without_outline"] == {"lung": [stem]}
    assert out["counts"]["kept_images"] == {"lung": 2, "prostate": 3, "spleen": 1}
    assert out["counts"]["metadata_rows"]["public"]["lung"] == 3
    with pytest.raises(ValueError, match="central directory"):            # another annotation than the pinned one
        hm.select(names, rows, cd_of(names, **{hm.annotation_member("lung", stem): (80, "6f24e7d8")}))
    rows[-1] = {**rows[-1], "data_type": "private"}
    with pytest.raises(ValueError, match="not a public lung image"):
        hm.select(names, rows, cd)


def test_builder_reads_only_the_minimal_metadata(paper, tmp_path, monkeypatch):
    names, rows = synthetic_listing()
    path = make_zip(tmp_path / "data.zip", names, rows)
    md5 = __import__("hashlib").md5(path.read_bytes()).hexdigest()
    monkeypatch.setattr(hm, "archive", lambda: (path, {"bytes": path.stat().st_size, "md5": md5}))
    opened = []
    real_open = zipfile.ZipFile.open

    def spy(self, name, *a, **k):
        opened.append(name.filename if isinstance(name, zipfile.ZipInfo) else name)
        return real_open(self, name, *a, **k)
    monkeypatch.setattr(zipfile.ZipFile, "open", spy)
    data = hm.build()
    assert opened == [hm.MINIMAL]
    assert data["n_members"] == 12 and data["source"]["md5"] == md5 and data["source"]["members"] == len(names)
    monkeypatch.setattr(hm, "archive", lambda: (path, {"bytes": path.stat().st_size, "md5": "0" * 32}))
    with pytest.raises(SystemExit, match="declared"):
        hm.build()


def test_builder_gate_follows_the_ledger():
    """The list is built only after a person stamps all three rows (tools/stamp_ledger_rows.py)."""
    ledger = load_ledger()
    if all(ledger[i]["status"] == "approved" for i in IDS.values()):
        path, ref = hm.archive()
        assert path.name == "data.zip" and ref["md5"] == "e7f8a1131f7e5e37934fc3fb0c65fb33"
    else:
        with pytest.raises(ComplianceError, match="human must approve"):
            hm.archive()


# ---- the adapter on a synthetic extraction --------------------------------------------------------------------------------
def square(x, y, s):
    return [[x, y], [x + s, y], [x + s, y + s], [x, y + s], [x, y]]


ANNOTATIONS = {   # rings per image: one feature with two rings (both instances, the organisers' rule), one below 10 px
    "a": [{"type": "Feature", "id": "PathAnnotationObject", "geometry": {"type": "Polygon",
                                                                         "coordinates": [square(5, 6, 10), square(30, 30, 8)]},
           "properties": {"classification": {"name": "alveolus"}}},
          {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [[[50, 40], [52, 40], [52, 42], [50, 42]]]}}],
    "b": {"type": "FeatureCollection", "features": [{"type": "Feature", "geometry": {   # overhangs by 1 px (<= bound_tol)
        "type": "Polygon", "coordinates": [[[-1, -1], [64, -1], [64, 48], [-1, 48], [-1, -1]]]}}]},
}


def make_raw(tmp: Path, organ="lung", extra=()):
    raw = tmp / "raw"
    images, members = {}, []
    for k, (key, ann) in enumerate(ANNOTATIONS.items()):
        stem = hpa(organ, k)
        img, js = raw / hm.image_member(organ, stem), raw / hm.annotation_member(organ, stem)
        img.parent.mkdir(parents=True, exist_ok=True)
        js.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full((48, 64, 3), 200, np.uint8)).save(img, format="TIFF")
        js.write_bytes(("﻿" + json.dumps(ann)).encode())
        images[f"{organ}/{stem}"] = {"organ": organ, "patient_id": "2184" if k == 0 else None, "antibody_id": "1000",
                                     "tmaslide_id": "5000"}
        members += [hm.image_member(organ, stem), hm.annotation_member(organ, stem)]
    for rel in extra:
        (raw / rel).parent.mkdir(parents=True, exist_ok=True)
        (raw / rel).write_bytes(b"x")
    (raw / "_downloads").mkdir()
    (raw / "_downloads" / "data.zip.members.txt").write_text("# list")
    (raw / "download_log.jsonl").write_text("{}\n")
    lst = tmp / "hthb_members.json"
    lst.write_text(json.dumps({"members": sorted(members), "images": images}))
    return raw, lst


def entry(organ: str, lst: Path, **over):
    e = copy.deepcopy(ENTRIES[organ])
    e["adapter_args"].update({"members_list": str(lst), "expected_images": 2, "expected_instances": 3,
                              "detection_exclude": [], **over})
    return e


def run(raw, tmp, e):
    st = Counter()
    return list(iter_dataset(e, raw, tmp / "w", st, source="raw")), st


def test_adapter_records(tmp_path):
    raw, lst = make_raw(tmp_path)
    recs, st = run(raw, tmp_path, entry("lung", lst))
    assert [r["relpath"] for r in recs] == [hm.image_member("lung", hpa("lung", 0)), hm.image_member("lung", hpa("lung", 1))]
    a, b = recs
    assert a["boxes"] == [[5, 6, 11, 11], [30, 30, 9, 9]] and a["box_labels"] == ["alveolus", "alveolus"]
    assert [s["label"] for s in a["segments"]] == ["alveolus", "alveolus"] and a["mask_labels"] == ["alveolus"]
    assert a["group"] == "hpa_patient_2184" and b["group"] == b["relpath"]          # no patient id: the image
    assert b["boxes"] == [[0, 0, 64, 48]]                                           # clipped to the 64 x 48 image
    assert all(r["size"] == [64, 48] and r["split"] == "train" and r["official_split"] == "train" and r["labels"] == []
               and r["count"] is None and r["detection_ok"] is False for r in recs)
    assert st["rings"] == 4 and st["rings_below_min_area"] == 1 and st["feature_class:alveolus"] == 1
    m = segmentation_to_mask(a["segments"][0]["segmentation"], 64, 48)
    ys, xs = np.nonzero(m)
    assert [xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1] == a["boxes"][0]


def test_compact_turns_the_rings_into_an_instance_map(tmp_path):
    from data_engine.compact import compact_record
    raw, lst = make_raw(tmp_path)
    rec = run(raw, tmp_path, entry("lung", lst))[0][0]
    cache = tmp_path / "cache"
    (cache / "images").mkdir(parents=True)
    (cache / "masks").mkdir()
    out = compact_record(rec, cache, max_side=32)                       # 64 x 48 -> 32 x 24
    lm = np.asarray(Image.open(cache / out["mask"]))
    assert out["size"] == [32, 24] and lm.shape == (24, 32) and out["segments"] is None
    assert out["mask_values"] == {"1": "alveolus", "2": "alveolus"} and set(np.unique(lm)) == {0, 1, 2}
    assert out["boxes"] == [[2.5, 3.0, 5.5, 5.5], [15.0, 15.0, 4.5, 4.5]]


def test_detection_flag_follows_the_entry(tmp_path):
    raw, lst = make_raw(tmp_path, organ="spleen")
    recs, _ = run(raw, tmp_path, entry("spleen", lst, detection=True))       # the mechanism, with detection on
    assert recs and all(r["detection_ok"] is True and r["box_labels"][0] == "white pulp" for r in recs)
    recs, st = run(raw, tmp_path, entry("spleen", lst, detection=True, detection_exclude=[hpa("spleen", 1)]))
    assert [r["detection_ok"] for r in recs] == [True, False] and st["detection_excluded"] == 1
    assert all(r["boxes"] and r["segments"] for r in recs)                  # the grounded tasks keep every core
    praw, plst = make_raw(tmp_path / "p", organ="prostate")
    precs, _ = run(praw, tmp_path / "p", entry("prostate", plst))
    assert precs and not any(r["detection_ok"] for r in precs)          # prostate: detection dropped (tier-A sheets)
    srecs, _ = run(raw, tmp_path / "s", entry("spleen", lst))
    assert srecs and not any(r["detection_ok"] for r in srecs)          # spleen: detection dropped 2026-12-01
    with pytest.raises(AdapterError, match="detection_exclude names"):
        run(raw, tmp_path, entry("spleen", lst, detection=True, detection_exclude=["99_99_A_1_4_spleen"]))
    with pytest.raises(AdapterError, match="detection_exclude needs detection"):
        run(raw, tmp_path, entry("spleen", lst, detection=False, detection_exclude=[hpa("spleen", 1)]))


@pytest.mark.parametrize("extra", [
    ["data/images/lung/D071-RLL-17B5-2_0_1323_25_lung.tif"],            # a HuBMAP test tile
    ["data/images/kidney/1000_5000_A_1_5_kidney.tif"],                  # an excluded training image
    ["data/minimal_metadata.csv"],
    ["data/extended_metadata_with_rle_gt_masks.csv"],
])
def test_adapter_refuses_files_outside_the_list(tmp_path, extra):
    raw, lst = make_raw(tmp_path, extra=extra)
    with pytest.raises(AdapterError, match="not training members"):
        run(raw, tmp_path, entry("lung", lst))


def test_adapter_checks_counts_and_shapes(tmp_path):
    raw, lst = make_raw(tmp_path)
    with pytest.raises(AdapterError, match="expected 3"):
        run(raw, tmp_path, entry("lung", lst, expected_images=3))
    with pytest.raises(AdapterError, match="paper Table 1"):
        run(raw, tmp_path, entry("lung", lst, expected_instances=4))
    with pytest.raises(AdapterError, match="registry natives"):
        run(raw, tmp_path, entry("lung", lst, label="white pulp"))
    with pytest.raises(AdapterError, match="not built yet"):
        run(raw, tmp_path, entry("lung", tmp_path / "missing.json"))
    (raw / hm.annotation_member("lung", hpa("lung", 1))).write_text(json.dumps([{"geometry": {"coordinates": [square(60, 0, 40)]}}]))
    with pytest.raises(AdapterError, match="outside the 64 x 48 image"):
        run(raw, tmp_path, entry("lung", lst))


def test_adapter_clips_a_ring_within_the_registry_tolerance(tmp_path):
    """The real annotations reach at most 10 px beyond their image (prostate 41777_91000_A_2_5); the YAML's bound_tol (16)
    accepts that and the part outside is clipped. 17 px beyond raises."""
    assert all(e["adapter_args"]["bound_tol"] == 16 for e in ENTRIES.values())
    raw, lst = make_raw(tmp_path)
    ann = raw / hm.annotation_member("lung", hpa("lung", 1))
    ann.write_text(json.dumps([{"geometry": {"coordinates": [[[-10, -10], [73, -10], [73, 57], [-10, 57]]]}}]))
    recs, _ = run(raw, tmp_path, entry("lung", lst))
    assert recs[1]["boxes"] == [[0, 0, 64, 48]]
    assert recs[1]["segments"][0]["segmentation"] == [[0.0, 0.0, 63.0, 0.0, 63.0, 47.0, 0.0, 47.0]]
    ann.write_text(json.dumps([{"geometry": {"coordinates": [[[-17, 0], [10, 0], [10, 10], [-17, 10]]]}}]))
    with pytest.raises(AdapterError, match="outside the 64 x 48 image"):
        run(raw, tmp_path, entry("lung", lst))


@pytest.mark.parametrize("ann", [
    [{"type": "Feature", "geometry": {"type": "Polygon", "coordinates": []}}],          # the real 76-byte lung file
    [{"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [[[1, 1], [3, 1], [3, 3], [1, 3]]]}}],   # 4 px
])
def test_adapter_refuses_a_listed_image_without_outline(tmp_path, ann):
    """Every listed image must yield a record: one without an outline of at least min_area px belongs in the builder's
    PUBLIC_WITHOUT_OUTLINE, not in the list."""
    raw, lst = make_raw(tmp_path)
    (raw / hm.annotation_member("lung", hpa("lung", 1))).write_bytes(("\ufeff" + json.dumps(ann)).encode())
    with pytest.raises(AdapterError, match="no outline"):
        run(raw, tmp_path, entry("lung", lst))


@pytest.mark.parametrize("data, match", [
    ([{"geometry": {"type": "MultiPolygon", "coordinates": [[square(0, 0, 5)]]}}], "only Polygon"),
    ([{"geometry": {"type": "Polygon", "coordinates": [[[0, 0], [1, 1]]]}}], "at least 3 points"),
    ([{"geometry": {"type": "Polygon", "coordinates": [[[0, 0], [1, "a"], [2, 2]]]}}], r"not \[x, y\]"),
    ([{"properties": {}}], "no geometry"),
    ({"type": "Feature"}, "list of features"),
])
def test_ring_parsing_refuses(data, match):
    with pytest.raises(AdapterError, match=match):
        ad.parse_rings(data, "x.json")


def test_truncated_area_matches_the_organisers_rule():
    assert ad.truncated_area([(0, 0), (4, 0), (4, 4), (0, 4)]) == 16
    assert ad.truncated_area([(0.9, 0.9), (4.9, 0.9), (4.9, 3.9), (0.9, 3.9)]) == 12      # int() truncates: (0,0)-(4,3)
    inst = ad.instances([[(0, 0), (3, 0), (3, 3), (0, 3)], [(10, 10), (14, 10), (14, 13), (10, 13)]], 64, 48, 10, 2, "x")
    assert [b for _, b in inst] == [[10, 10, 5, 4]]                                     # area 9 < 10 dropped, 12 kept


# ---- fetch_config, registry and ledger --------------------------------------------------------------------------------------
def test_fetch_config_guards():
    cfg = _extract_cfg("hthb")
    assert cfg["manual_reviewed"] is True and cfg["include_from"] == "fetch_lists/hthb_members.json"
    for n in ("data/images/lung/13466_31726_A_3_4_lung.tif", "data/annotations/prostate/62818_166850_A_1_4_prostate.json",
              "data/images/spleen/1506_5387_B_7_4_spleen.tif"):
        assert not _excluded(n, cfg["exclude"]), n
    for n in ("data/images/kidney/10606_32734_A_9_5_kidney.tif", "data/annotations/largeintestine/1_2_A_1_3_largeintestine.json",
              "data/minimal_metadata.csv", "data/extended_metadata_with_rle_gt_masks.csv",
              "data/images/lung/D071-RLL-17B5-2_0_1323_25_lung.tif", "data/annotations/prostate/D063-Sag2-LUT-4_0_0_81_prostate.json",
              "data/images/spleen/163783_patch_0_0_spleen.tif", "data/images/spleen/178799_0_0_31_spleen.tif",
              "data/images/kidney/VAN0005-RK-8-11-PAS_FFPE_patch_1_0_kidney.tif", "data/images/largeintestine/0_A001-C-023_cns_patch_0_0_largeintestine.tif"):
        assert _excluded(n, cfg["exclude"]), n


def test_registry_entries_agree_with_the_module():
    """Detection after the tier-A sheets (2026-12-01): off for all three organs. Lung: alveoli are not all outlined;
    prostate: glands with lumen and epithelium visibly left out; spleen: unoutlined candidate white pulp in more cores than
    the first screen excluded, so completeness cannot be established per core."""
    want = {"lung": ("alveolus", 48, 188, False), "prostate": ("glandular acinus", 93, 1097, False),
            "spleen": ("white pulp", 53, 167, False)}
    assert all("detection_exclude" not in ENTRIES[o]["adapter_args"] for o in ("lung", "prostate", "spleen"))
    refs = []
    for organ, e in ENTRIES.items():
        a, (label, n_img, n_inst, det) = e["adapter_args"], want[organ]
        assert e["id"] == IDS[organ] and e["adapter"] == "custom" and e["source"]["download_group"] == "hthb"
        assert e["split"]["use"] == ["train"] and e["split"]["group_key"] == "patient" and a["holdout_frac"] == 0
        assert (a["organ"], a["label"], a["expected_images"], a["expected_instances"], a["detection"]) == \
               (organ, label, n_img, n_inst, det)
        assert hm.PAPER_PUBLIC[organ] == n_img and [lab["native"] for lab in e["labels"]] == [label]
        assert ("detection" in [t["type"] for t in e["tasks"]]) is det
        assert "counting" not in [t["type"] for t in e["tasks"]] and a["members_list"] == "fetch_lists/hthb_members.json"
        lic = e["license"]
        assert lic["tier"] == "A" and lic["commercial_ok"] is True and lic["terms"].startswith("CC BY 4.0")
        assert hm.ENTRIES[organ] == e["id"]
        refs.append(e["source"]["download"])
    assert all(r == refs[0] for r in refs) and len(refs[0]) == 1
    ref = refs[0][0]
    assert (ref["filename"], ref["bytes"], ref["md5"]) == ("data.zip", 12181450411, "e7f8a1131f7e5e37934fc3fb0c65fb33")
    assert sum(hm.PAPER_PUBLIC[o] for o in hm.KEEP) == 194 and sum(hm.PAPER_PUBLIC.values()) == 351


def test_ledger_rows_are_pending_until_a_person_stamps_them():
    """Ledger approvals are a human gate (2026-12-01): the rows are generated pending; while they are, --local, compact and
    the member-list builder refuse the entries."""
    ledger, entries = load_ledger(), load_entries()
    for eid in IDS.values():
        row = ledger[eid]
        assert row["terms_hash"] == terms_hash(entries[eid]) and row["tier"] == "A"
        assert row["status"] in ("pending", "approved")
        if row["status"] == "approved":
            assert row["approved_by"] and row["approved_date"]
            assert_dataset_approved(eid, ledger, entries)
        else:
            assert not row["approved_by"] and not row["approved_date"]
            with pytest.raises(ComplianceError, match="human must approve"):
                assert_dataset_approved(eid, ledger, entries)


def test_real_member_list_when_built():
    path = hm.OUT
    if not path.is_file():
        pytest.skip("fetch_lists/hthb_members.json is built after the ledger stamp")
    data = json.loads(path.read_text())
    cfg = _extract_cfg("hthb")
    assert data["n_members"] == len(data["members"]) == 388
    assert data["counts"]["kept_images"] == {"lung": 48, "prostate": 93, "spleen": 53}
    assert data["counts"]["metadata_rows"]["public"] == {"kidney": 99, "largeintestine": 58, "lung": 49, "prostate": 93,
                                                         "spleen": 53}
    assert data["counts"]["pairs_without_metadata"] == []
    assert data["excluded_without_outline"] == {"lung": ["38829_81799_A_2_4_lung"]}
    assert not any("38829_81799_A_2_4_lung" in n for n in data["members"])
    assert not any(_excluded(n, cfg["exclude"]) for n in data["members"])
    assert sum(len(v) for v in data["excluded_training"].values()) == 157
    assert data["counts"]["kept_donors"] == {"lung": 8, "prostate": 8, "spleen": 8, "distinct": 24}


def test_real_caches_when_built():
    """The compact caches (built 2026-12-01 after the stamp) against verified_counts and the member list: every listed image
    is one train record, the paper's FTU counts, groups = HPA patients, detection only where the sheets allowed it, and no
    record of an image outside the list (test images, kidney, large intestine, the image without an outline)."""
    lst = json.loads(hm.OUT.read_text()) if hm.OUT.is_file() else None
    for organ, eid in IDS.items():
        path = compact_root() / eid / "records.jsonl"
        if not path.is_file() or lst is None:
            pytest.skip("caches are built after the ledger stamp")
        recs = [json.loads(x) for x in path.read_text().splitlines()]
        a = ENTRIES[organ]["adapter_args"]
        vc = a["verified_counts"]
        assert len(recs) == a["expected_images"] == vc["records"]["train"]
        assert sum(len(r["boxes"]) for r in recs) == a["expected_instances"] == vc["instances"]
        assert all(r["official_split"] == "train" and r["split"] == "train" and r["box_labels"] == [a["label"]] * len(r["boxes"])
                   and r["mask_labels"] == [a["label"]] and r["count"] is None for r in recs)
        want = {f"{organ}/{k.split('/', 1)[1]}" for k, v in lst["images"].items() if v["organ"] == organ}
        assert {f"{organ}/{Path(r['relpath']).stem}" for r in recs} == want
        assert {r["group"] for r in recs} == {f"hpa_patient_{lst['images'][k]['patient_id']}" for k in want}
        assert len({r["group"] for r in recs}) == vc["groups"]
        off = {Path(r["relpath"]).stem for r in recs if not r["detection_ok"]}
        assert sum(r["detection_ok"] for r in recs) == vc["detection_ok"]
        assert off == (set(a.get("detection_exclude", [])) if a["detection"] else {Path(r["relpath"]).stem for r in recs})
        assert not any("38829_81799_A_2_4_lung" in r["relpath"] for r in recs)
