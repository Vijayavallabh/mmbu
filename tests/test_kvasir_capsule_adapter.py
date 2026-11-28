"""Kvasir-Capsule (kvasir_capsule): the member-review rules on the real archive names (14 class archives kept, test /
validation / video names skipped), metadata and fold readers, runs and subsampling, box corners and clipping, the archive
listing guards, the adapter on a synthetic release (labels, two-class frames as box-only records, video groups, rare-class
videos kept in train, cv_fold), the registry entry and its ledger row. Real-data tests (skipped when the release or its
cache is not on disk) check the archive and metadata counts, the empty cross-video copy list and the cache against the
registry's verified counts."""
import copy
import io
import json
import re
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, compact_root, iter_dataset
from data_engine.adapters.custom import kvasir_capsule as m
from data_engine.download import _excluded, _extract_cfg, raw_dir
from data_engine.registry.ledger import DATASETS, assert_dataset_approved, load_ledger

ENTRY = yaml.safe_load((DATASETS / "kvasir_capsule.yaml").read_text())
REAL = raw_dir(ENTRY)
ARGS = ENTRY["adapter_args"]
ARCHIVES = ARGS["archives"]
SPLIT_WORD = re.compile(r"test|valid|(^|[/_ -])val([/_ .-]|$)|video|\.mp4|\.avi", re.I)


# ---- member review (fetch_config kvasir_capsule.extract) ----------------------------------------------------------------
def test_member_rules_keep_the_class_archives_and_skip_split_and_video_names():
    cfg = _extract_cfg("kvasir_capsule")
    assert cfg["manual_reviewed"] is True
    names = [f"labelled_images/{a}" for a in ARCHIVES]          # verbatim member names of the zip (members list 2026-11-28)
    assert len(names) == 14 and not [n for n in names if _excluded(n, cfg["exclude"])]
    for name in ("labelled_images/test/x.jpg", "Test/x.jpg", "labelled_images/val/x.jpg", "val/x.jpg", "Validation/x.jpg",
                 "labelled_videos/a.mp4", "unlabelled_videos/b.avi", "x/Video_1.mp4", "__MACOSX/x", ".DS_Store"):
        assert _excluded(name, cfg["exclude"]), name


# ---- synthetic release -------------------------------------------------------------------------------------------------
V1, V2, V3 = "aaaaaaaaaaaaaaa1", "bbbbbbbbbbbbbbb2", "ccccccccccccccc3"
FOLDER = {v: k for k, v in ARGS["folder_labels"].items()}       # native -> archive folder
ARCH_OF = {f: a for a, f in ARCHIVES.items()}                   # folder -> archive


def _jpeg(seed: int) -> bytes:
    small = np.random.default_rng(seed).integers(0, 256, (6, 6, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(small).resize((64, 64), Image.BICUBIC).save(buf, "JPEG", quality=95)
    return buf.getvalue()


def _frames():
    """[(name, [classes], [(class, box corners or None)])]"""
    out = []
    out += [(f"{V1}_{f}.jpg", ["Normal clean mucosa"], [("Normal clean mucosa", None)]) for f in range(100, 112)]
    out += [(f"{V1}_{f}.jpg", ["Pylorus"], [("Pylorus", None)]) for f in range(200, 204)]
    out += [(f"{V1}_204.jpg", ["Erosion", "Pylorus"], [("Pylorus", None), ("Pylorus", None), ("Erosion", (5, 6, 20, 30))])]
    out += [(f"{V2}_{f}.jpg", ["Normal clean mucosa"], [("Normal clean mucosa", None)]) for f in (10, 11, 12, 13, 14, 20, 21)]
    out += [(f"{V2}_30.jpg", ["Ulcer"], [("Ulcer", (10, 10, 30, 30))]),
            (f"{V2}_31.jpg", ["Ulcer"], [("Ulcer", (40, 50, 70, 64))]),          # reaches past the 64-px frame: clipped
            (f"{V2}_32.jpg", ["Ulcer"], [("Ulcer", (0, 0, 12, 9))])]
    out += [(f"{V3}_40.jpg", ["Erosion"], [("Erosion", (1, 2, 11, 12)), ("Erosion", (30, 30, 40, 44))]),
            (f"{V3}_300.jpg", ["Pylorus"], [("Pylorus", None)])]
    return out


def make_raw(tmp: Path, frames=None, extra_member: str | None = None) -> tuple[Path, dict]:
    frames = frames or _frames()
    raw = tmp / "raw"
    (raw / "labelled_images").mkdir(parents=True)
    (raw / "_downloads").mkdir()
    by_arch = defaultdict(list)
    for k, (name, classes, _) in enumerate(frames):
        data = _jpeg(1000 + k)
        for c in classes:
            by_arch[ARCH_OF[FOLDER[c]]].append((f"{FOLDER[c]}/{name}", data))
    counts = {}
    for arc, folder in ARCHIVES.items():
        with tarfile.open(raw / "labelled_images" / arc, "w:gz") as t:
            d = tarfile.TarInfo(folder)
            d.type = tarfile.DIRTYPE
            t.addfile(d)
            members = by_arch.get(arc, []) + ([(extra_member, b"x")] if extra_member and arc == "polyp.tar.gz" else [])
            for member, data in members:
                ti = tarfile.TarInfo(member)
                ti.size = len(data)
                t.addfile(ti, io.BytesIO(data))
        counts[arc] = len(by_arch.get(arc, []))
    lines = [";".join(m.HEADER)]
    for name, _, rows in frames:
        vid, n = name[:-4].split("_")
        for c, box in rows:
            corners = [""] * 8 if box is None else [box[0], box[1], box[2], box[1], box[2], box[3], box[0], box[3]]
            cat = "Anatomy" if c in ("Pylorus", "Ileocecal valve", "Ampulla of Vater") else "Luminal"
            lines.append(";".join([name, vid, n, cat, c] + [str(x) for x in corners]))
    (raw / "_downloads" / "metadata.csv").write_text("\r\n".join(lines) + "\r\n")
    fold0 = [name for name, _, _ in frames if name.startswith(V1)]
    fold1 = [name for name, _, _ in frames if name.startswith(V2)]
    (raw / "_downloads" / "split_0.csv").write_text("filename,label\n" + "".join(f"{n},x\n" for n in fold0))
    (raw / "_downloads" / "split_1.csv").write_text("filename,label\n" + "".join(f"{n},x\n" for n in fold1 + fold1[:1]))
    (raw / "download_log.jsonl").write_text("{}\n")
    return raw, counts


def _entry(counts: dict, **args) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({"expected_counts": counts, "keep_all_below": 10, "protect_rare_videos": 1,
                              "holdout_frac": 1.0, **args})
    return e


def _run(raw: Path, counts: dict, **args):
    st = Counter()
    recs = list(iter_dataset(_entry(counts, **args), raw, raw.parent / "work", st, source="raw"))
    return {Path(r["relpath"]).name: r for r in recs}, st


# ---- unit pieces -------------------------------------------------------------------------------------------------------
def test_runs_and_select():
    assert m.runs([5, 3, 4, 9, 10, 12]) == [[3, 4, 5], [9, 10], [12]]
    single = {f"{V1}_{f}.jpg": "Normal clean mucosa" for f in list(range(0, 12)) + [20, 21]}
    single.update({f"{V2}_{f}.jpg": "Polyp" for f in (1, 2, 3)})
    keep = m.select(single, stride=5, keep_all_below=5)
    assert keep == {f"{V1}_0.jpg", f"{V1}_5.jpg", f"{V1}_10.jpg", f"{V1}_20.jpg", f"{V2}_1.jpg", f"{V2}_2.jpg", f"{V2}_3.jpg"}


def test_frame_boxes_take_min_max_corners_and_clip():
    rows = [{"x1": "", "finding_class": "Pylorus"},
            {"x1": "10", "y1": "20", "x2": "40", "y2": "20", "x3": "40", "y3": "60", "x4": "10", "y4": "60", "finding_class": "Ulcer"},
            {"x1": "300", "y1": "0", "x2": "349", "y2": "0", "x3": "349", "y3": "336", "x4": "300", "y4": "336",
             "finding_class": "Blood - fresh"},
            {"x1": "336", "y1": "5", "x2": "349", "y2": "5", "x3": "349", "y3": "9", "x4": "336", "y4": "9", "finding_class": "Erosion"}]
    boxes, labels, dropped = m.frame_boxes(rows, 336, 336)
    assert boxes == [[10.0, 20.0, 30.0, 40.0], [300.0, 0.0, 36.0, 336.0]] and labels == ["Ulcer", "Blood - fresh"]
    assert dropped == 1                                                    # wholly outside the frame


def test_read_metadata_rejects_bad_rows(tmp_path):
    good = (";".join(m.HEADER) + "\r\n" + f"{V1}_7.jpg;{V1};7;Luminal;Ulcer;1;2;5;2;5;6;1;6\r\n"
            + f"{V1}_8.jpg;{V1};8;Luminal;Normal clean mucosa;;;;;;;\r\n")      # rows without a box have 12 fields (real file)
    (tmp_path / "ok.csv").write_text(good)
    ok = m.read_metadata(tmp_path / "ok.csv")
    assert list(ok) == [f"{V1}_7.jpg", f"{V1}_8.jpg"] and ok[f"{V1}_8.jpg"][0]["y4"] == ""
    for bad in (f"{V1}_7.jpg;{V2};7;Luminal;Ulcer;;;;;;;;", f"{V1}_7.jpg;{V1};8;Luminal;Ulcer;;;;;;;;",
                f"{V1}_7.jpg;{V1};7;Luminal;;;;;;;;;", f"{V1}_7.jpg;{V1};7;Luminal;Ulcer;1;2;;;;;;",
                f"{V1}_7.jpg;{V1};7;Luminal;Ulcer;;;;;;;;;extra", f"{V1}_07.jpg;{V1};07;Luminal;Ulcer;;;;;;;;"):
        (tmp_path / "bad.csv").write_text(";".join(m.HEADER) + "\r\n" + bad + "\r\n")
        with pytest.raises(AdapterError):
            m.read_metadata(tmp_path / "bad.csv")
    (tmp_path / "hdr.csv").write_text("filename;label\r\n")
    with pytest.raises(AdapterError, match="header"):
        m.read_metadata(tmp_path / "hdr.csv")


def test_read_folds_tolerates_repeats_and_flags_two_folds(tmp_path):
    (tmp_path / "a.csv").write_text("filename,label\nx.jpg,A\ny.jpg,B\n")
    (tmp_path / "b.csv").write_text("filename,label\nz.jpg,A\nz.jpg,A\ny.jpg,B\n")
    assert m.read_folds({0: tmp_path / "a.csv", 1: tmp_path / "b.csv"}) == {"x.jpg": 0, "y.jpg": None, "z.jpg": 1}


# ---- adapter on a synthetic release ----------------------------------------------------------------------------------------
def test_records_subsampling_groups_and_boxes(tmp_path):
    raw, counts = make_raw(tmp_path)
    by, st = _run(raw, counts)
    v1_normal = sorted(n for n in by if n.startswith(V1) and by[n]["labels"] == ["Normal clean mucosa"])
    assert v1_normal == [f"{V1}_100.jpg", f"{V1}_105.jpg", f"{V1}_110.jpg"]              # every 5th frame of the run
    assert sorted(n for n in by if n.startswith(V2) and by[n]["labels"] == ["Normal clean mucosa"]) == \
        [f"{V2}_10.jpg", f"{V2}_20.jpg"]                                                  # one per run
    assert {f"{V1}_{f}.jpg" for f in range(200, 204)} <= set(by)                         # small class: every frame
    two = by[f"{V1}_204.jpg"]
    assert two["labels"] == [] and two["box_labels"] == ["Erosion"] and two["boxes"] == [[5.0, 6.0, 15.0, 24.0]]
    assert two["relpath"] == f"labelled_images/erosion.tar.gz/Erosion/{V1}_204.jpg"     # first archive of the copies
    assert by[f"{V2}_31.jpg"]["boxes"] == [[40.0, 50.0, 24.0, 14.0]]                       # clipped to the 64-px frame
    assert by[f"{V3}_40.jpg"]["labels"] == ["Erosion"] and len(by[f"{V3}_40.jpg"]["boxes"]) == 2
    assert st["conflicting_label_frames"] == 1 and st["near_dup_pairs_cross_video"] == 0
    assert st["skip:subsampled"] == 12 - 3 + 7 - 2 and st["frames"] == 29 and st["archive_members"] == 30
    assert {r["group"] for r in by.values()} == {V1, V2, V3}
    assert all(r["official_split"] == "train" for r in by.values()) and not st.get("invalid_records")
    # holdout_frac 1.0 holds out every group by hash, but V2 (only Ulcer video) and V3 (only single-label Erosion video)
    # hold a class seen in at most protect_rare_videos (1) video, so they stay in train; V1 is held out
    assert {r["split"] for n, r in by.items() if n.startswith(V1)} == {"holdout"}
    assert {r["split"] for n, r in by.items() if not n.startswith(V1)} == {"train"}
    assert by[f"{V1}_100.jpg"]["cv_fold"] == 0 and by[f"{V2}_10.jpg"]["cv_fold"] == 1 and by[f"{V3}_40.jpg"]["cv_fold"] is None
    assert (raw / "_derived" / "frames" / f"{V1}_105.jpg").is_file()
    assert not (raw / "_derived" / "frames" / f"{V1}_101.jpg").exists()                  # subsampled frames never extracted


def test_rerun_reuses_extracted_frames(tmp_path):
    raw, counts = make_raw(tmp_path)
    first, st1 = _run(raw, counts)
    again, st2 = _run(raw, counts)
    assert st1["frames_extracted_now"] == len(first) and st2["frames_extracted_now"] == 0
    assert {n: (r["split"], r["group"], r["labels"], r["boxes"]) for n, r in first.items()} == \
        {n: (r["split"], r["group"], r["labels"], r["boxes"]) for n, r in again.items()}


def test_cross_video_copy_merges_groups_and_drops_conflicting_scene(tmp_path):
    frames = _frames()
    raw, counts = make_raw(tmp_path, frames)
    # replace V3's Pylorus frame and V2's Ulcer frame 30 by copies of V1's Pylorus frame 200 (same bytes in the archives)
    data = None
    rebuilt = {}
    for arc in ARCHIVES:
        with tarfile.open(raw / "labelled_images" / arc, "r:gz") as t:
            rebuilt[arc] = [(mi, t.extractfile(mi).read() if mi.isfile() else None) for mi in t.getmembers()]
            for mi, d in rebuilt[arc]:
                if mi.name.endswith(f"{V1}_200.jpg"):
                    data = d
    for arc, members in rebuilt.items():
        with tarfile.open(raw / "labelled_images" / arc, "w:gz") as t:
            for mi, d in members:
                if mi.isfile() and (mi.name.endswith(f"{V3}_300.jpg") or mi.name.endswith(f"{V2}_30.jpg")):
                    d = data
                    mi.size = len(d)
                t.addfile(mi, io.BytesIO(d) if d is not None else None)
    by, st = _run(raw, counts)
    assert st["near_dup_pairs_cross_video"] == 3 and st["conflicting_label_clusters"] == 1
    assert st["skip:conflicting_label_cluster"] == 3                     # Pylorus 200 / Pylorus 300 / Ulcer 30: one scene
    assert f"{V1}_200.jpg" not in by and f"{V3}_300.jpg" not in by and f"{V2}_30.jpg" not in by
    assert {by[f"{V1}_100.jpg"]["group"], by[f"{V2}_10.jpg"]["group"], by[f"{V3}_40.jpg"]["group"]} == {V1}   # merged


@pytest.mark.parametrize("damage", ["extra_archive", "member_outside_folder", "bad_name", "count", "meta_only",
                                    "folder_class", "unknown_class"])
def test_layout_drift_raises(tmp_path, damage):
    args = {}
    frames = _frames()
    if damage == "member_outside_folder":
        raw, counts = make_raw(tmp_path, frames, extra_member=f"Ulcer/{V1}_999.jpg")
    elif damage == "bad_name":
        raw, counts = make_raw(tmp_path, frames, extra_member="Polyp/frame_1.png")
    else:
        raw, counts = make_raw(tmp_path, frames)
    if damage == "extra_archive":
        (raw / "labelled_images" / "extra.tar.gz").write_bytes(b"")
    elif damage == "count":
        args = {"expected_counts": {**counts, "ulcer.tar.gz": 4}}
    elif damage == "meta_only":
        with open(raw / "_downloads" / "metadata.csv", "a") as fh:
            fh.write(f"{V3}_500.jpg;{V3};500;Luminal;Ulcer;;;;;;;;\r\n")
    elif damage == "folder_class":
        text = (raw / "_downloads" / "metadata.csv").read_text().replace(f"{V3}_300.jpg;{V3};300;Anatomy;Pylorus",
                                                                         f"{V3}_300.jpg;{V3};300;Anatomy;Ileocecal valve")
        (raw / "_downloads" / "metadata.csv").write_text(text)
    elif damage == "unknown_class":
        text = (raw / "_downloads" / "metadata.csv").read_text().replace(f"{V3}_300.jpg;{V3};300;Anatomy;Pylorus",
                                                                         f"{V3}_300.jpg;{V3};300;Anatomy;Stomach")
        (raw / "_downloads" / "metadata.csv").write_text(text)
    with pytest.raises(AdapterError):
        _run(raw, counts, **args)


def test_no_usable_split_reads_nothing(tmp_path):
    e = copy.deepcopy(ENTRY)
    e["split"]["use"] = ["val"]
    st = Counter()
    assert not list(iter_dataset(e, tmp_path / "missing_raw", None, st, source="raw"))
    assert st["skipped_split:train"] == 1


# ---- registry entry and ledger --------------------------------------------------------------------------------------------
def test_registry_entry():
    a = ARGS
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "kvasir_capsule"
    assert ENTRY["split"]["use"] == ["train"] and ENTRY["split"]["official"]["test"] == "none"
    assert ENTRY["split"]["group_key"] == "video_id"
    natives = {lab["native"] for lab in ENTRY["labels"]}
    assert natives == set(a["folder_labels"].values()) and len(natives) == 14
    assert sorted(a["folder_labels"]) == sorted(a["archives"].values())
    assert sum(a["expected_counts"].values()) == 47238 and set(a["expected_counts"]) == set(a["archives"])
    assert a["stride"] == 5 and a["keep_all_below"] == 200 and a["protect_rare_videos"] == 3 and a["holdout_frac"] == 0.08
    assert a["near_dup_tiers"] == [[0.25, 4.0]] and not a["status"].startswith("PROPOSED") and "training_hold" not in ENTRY
    vc = a["verified_counts"]
    assert sum(vc["records"].values()) == 9924
    assert sum(sum(vc[n].values()) for n in natives) + sum(vc["box_only_records"].values()) == 9924
    assert ENTRY["license"]["tier"] == "C" and ENTRY["license"]["permission"] and ENTRY["mmbu_source_risk"] == "nc_hidden_only"
    refs = {r.get("filename"): r for r in ENTRY["source"]["download"]}
    assert refs["kvasir-capsule-labeled-images.zip"]["bytes"] == 546316156 and refs["metadata.csv"]["bytes"] == 4050677
    assert all("1f70ad6eeeae03b53a5f88fe320584f6a99bd5ef" in refs[f]["ref"] for f in ("split_0.csv", "split_1.csv"))
    osf = [r for r in ENTRY["source"]["download"] if r["method"] == "osf"]
    assert len(osf) == 1 and osf[0]["optional"] is True                    # the project (with its videos) is never fetched


def test_ledger_row_is_approved():
    row = load_ledger()["kvasir_capsule"]
    assert row["status"] == "approved" and row["approved_by"] == "Vijayavallabh" and row["approved_date"] == "2026-11-28"
    assert "route change 2026-11-28" in row["notes"]
    assert_dataset_approved("kvasir_capsule")


# ---- real data (skipped when the release or its cache are not on disk) --------------------------------------------------------
MEMBERS_TXT = REAL / "_downloads" / "kvasir-capsule-labeled-images.zip.members.txt"


@pytest.mark.skipif(not MEMBERS_TXT.is_file(), reason="Kvasir-Capsule member list not on disk")
def test_real_member_list_is_the_14_class_archives():
    lines = [x.split("\t") for x in MEMBERS_TXT.read_text().splitlines() if not x.startswith("#")]
    assert sorted(n for k, _, n in lines if k == "keep") == sorted(f"labelled_images/{a}" for a in ARCHIVES)
    assert not [n for k, _, n in lines if k != "keep"] and not [n for _, _, n in lines if SPLIT_WORD.search(n)]


@pytest.mark.skipif(not (REAL / "labelled_images").is_dir() or not (REAL / ARGS["table"]).is_file(),
                    reason="Kvasir-Capsule release not on disk")
def test_real_release_layout_and_counts():
    members = m.list_archives(REAL / "labelled_images", ARCHIVES)
    meta = m.read_metadata(REAL / ARGS["table"])
    assert set(members) == set(meta) and len(meta) == 47229 and sum(len(v) for v in meta.values()) == 47248
    assert dict(Counter(a for locs in members.values() for a, _, _ in locs)) == ARGS["expected_counts"]
    two = sorted(n for n, rows in meta.items() if len({r["finding_class"] for r in rows}) > 1)
    assert len(two) == 9 and all(len(members[n]) == 2 for n in two)
    assert len({r["video_id"] for rows in meta.values() for r in rows}) == 43
    folds = m.read_folds({int(k): REAL / v for k, v in ARGS["fold_tables"].items()})
    assert len(folds) == 47153 and sum(1 for n in meta if n not in folds) == 76 and None not in folds.values()
    files = [p for p in REAL.rglob("*") if p.is_file() and p.relative_to(REAL).parts[0] not in ("_downloads", "_derived")]
    assert sorted(p.name for p in files) == sorted(list(ARCHIVES) + ["download_log.jsonl"])     # no video, no other file


@pytest.mark.skipif(not (REAL / "_derived" / "near_dup_pairs.json").is_file(), reason="Kvasir-Capsule copy check not built")
def test_real_no_copies_across_videos():
    c = json.loads((REAL / "_derived" / "near_dup_pairs.json").read_text())
    assert c["settings"]["tiers"] == [[0.25, 4.0]] and len(c["images"]) == 9924 and c["pairs"] == []


@pytest.mark.skipif(not (compact_root() / "kvasir_capsule" / "records.jsonl").is_file(), reason="Kvasir-Capsule cache not built")
def test_real_cache_matches_verified_counts():
    recs = [json.loads(x) for x in (compact_root() / "kvasir_capsule" / "records.jsonl").read_text().splitlines()]
    vc = ARGS["verified_counts"]
    per, groups, box_only, box_recs = defaultdict(Counter), defaultdict(set), Counter(), Counter()
    split_of_video = defaultdict(set)
    for r in recs:
        groups[r["split"]].add(r["group"])
        split_of_video[r["video_id"]].add(r["split"])
        if r["labels"]:
            per[r["labels"][0]][r["split"]] += 1
        else:
            box_only[r["split"]] += 1
        box_recs[r["split"]] += bool(r["boxes"])
        assert r["official_split"] == "train" and not SPLIT_WORD.search(r["relpath"]) and r["group"] == r["video_id"]
    assert {k: dict(v) for k, v in per.items()} == {k: v for k, v in vc.items()
                                                    if k not in ("records", "groups", "box_only_records", "box_records")}
    assert {k: len(v) for k, v in groups.items()} == vc["groups"] and dict(box_only) == vc["box_only_records"]
    assert {k: v for k, v in box_recs.items() if v} == vc["box_records"]
    assert all(len(s) == 1 for s in split_of_video.values())                             # no video crosses the holdout
    assert groups["holdout"] == {"ad91cf7ca91440aa", "c7084b3556e34619", "3c8d5f0b90d7475d", "495f16498db34d3c"}
    assert {"eb0203196e284797", "5e59c7fdb16c4228"} <= groups["train"]                  # rare-class videos kept in train
