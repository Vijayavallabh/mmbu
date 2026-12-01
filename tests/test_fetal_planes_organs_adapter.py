"""Fetal planes and organs, view-plane entry (fetal_planes_organs_plane): the adapter on a synthetic release (plane from the
archive, byte copies across the YOLO and segmentation exports, near-exact copies, copies across planes dropped, same-exam
groups, colour Doppler overrides, layout guards, the organ entry refused) and the registry / fetch_config / ledger state
(plane labels only; the organ entry fetal_planes_organs_structures stays on a training_hold, user decision 2026-12-01)."""
import copy
import io
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import fetal_planes_organs as m
from data_engine.download import _excluded, _extract_cfg
from data_engine.registry import ledger as L

ENTRY = yaml.safe_load((L.DATASETS / "fetal_planes_organs_plane.yaml").read_text())
HELD = yaml.safe_load((L.DATASETS / "fetal_planes_organs_structures.yaml").read_text())
YOLO, SEG, BL, TC = "3vesselsbladder_format_YOLO-x", "3vesselsbladder_segmentare", "bladder_format_YOLO-x", "transcerebelos"
ARCHIVES = {
    YOLO: {"plane": "3vesselsbladder", "kind": "yolo", "images": 5, "prefixes": ["3vesselsbladder"]},
    SEG: {"plane": "3vesselsbladder", "kind": "segmentare", "images": 2, "prefixes": ["3vesselsbladder"]},
    BL: {"plane": "bladder", "kind": "yolo", "images": 2, "prefixes": ["bladder"]},
    TC: {"plane": "transcerebelos", "kind": "brain", "images": 2, "prefixes": ["transcereb"]},
}


def _frame(seed: int) -> np.ndarray:
    """A textured random grey 256 x 192 frame as RGB (long-hash distance about 0.5 between seeds)."""
    small = np.random.default_rng(seed).integers(0, 256, (24, 32), dtype=np.uint8)
    g = np.asarray(Image.fromarray(small).resize((256, 192), Image.BICUBIC))
    return np.repeat(g[..., None], 3, axis=2)


def _jpeg(a: np.ndarray, q: int = 95) -> bytes:
    b = io.BytesIO()
    Image.fromarray(a).save(b, format="JPEG", quality=q)
    return b.getvalue()


def _put(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def make_raw(tmp: Path) -> Path:
    """Four archive folders as --local extracts them (into_stem):
    YOLO export of the 3VB plane: _1 colour Doppler, _2, an unprefixed renumbered byte copy _3 of _2, _4 = _2 re-encoded
      (near-exact copy), _5 = a same-exam frame of _2 (40 % blend with another frame);
    its segmentation export: byte copies of _2 ('3vesselsbladder_2.jpg' and '3vesselsbladder_2(1).jpg');
    bladder YOLO export: _1, and _2 whose re-encoded copy sits in the transcerebellar zip (a copy across planes);
    transcerebelos: transcereb_1, transcereb_2 (= bladder _2 re-encoded)."""
    raw = tmp / "raw"
    dop = _frame(1)
    dop[10:30, 10:30] = [230, 20, 20]
    dop[40:60, 40:60] = [20, 20, 230]
    two = _jpeg(_frame(2))
    y = raw / YOLO / "format_YOLO"
    _put(y / "images" / "aaaaaaaa-3vesselsbladder_1.jpg", _jpeg(dop))
    _put(y / "images" / "bbbbbbbb-3vesselsbladder_2.jpg", two)
    _put(y / "images" / "3vesselsbladder_3.jpg", two)
    _put(y / "images" / "cccccccc-3vesselsbladder_4.jpg", _jpeg(_frame(2), 60))
    _put(y / "images" / "dddddddd-3vesselsbladder_5.jpg", _jpeg((_frame(2) * 0.6 + _frame(102) * 0.4).astype(np.uint8)))
    _put(y / "classes.txt", b"bladder\nvessels\n")
    _put(y / "notes.json", b'{"categories": [], "info": {"contributor": "Label Studio"}}')
    s = raw / SEG / "3vesselsbladder" / "images"
    _put(s / "3vesselsbladder_2.jpg", two)
    _put(s / "3vesselsbladder_2(1).jpg", two)
    b = raw / BL / "format_YOLO" / "images"
    _put(b / "eeeeeeee-bladder_1.jpg", _jpeg(_frame(3)))
    _put(b / "ffffffff-bladder_2.jpg", _jpeg(_frame(4)))
    t = raw / TC / "Segmentare" / "images"
    _put(t / "transcereb_1.jpg", _jpeg(_frame(5)))
    _put(t / "transcereb_2.jpg", _jpeg(_frame(4), 80))
    _put(raw / "_downloads" / "transcerebelos.zip", b"PK")               # the drop folder is not an archive folder
    _put(raw / "download_log.jsonl", b"{}\n")
    return raw


def _entry(**args) -> dict:
    """The registry entry with the synthetic archives; the synthetic 3VB zip mixes B-mode and Doppler frames, so its
    per-plane submodality card starts empty (test_registry_card_must_match_the_frames sets it)."""
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({"archives": copy.deepcopy(ARCHIVES), **args})
    e["metadata"]["per_class_overrides"] = {}
    return e


def _run(raw: Path, entry: dict | None = None):
    st = Counter()
    recs = list(iter_dataset(entry or _entry(), raw, raw.parent / "work", st, source="raw"))
    return {Path(r["relpath"]).name: r for r in recs}, st


def test_records_copies_conflicts_groups_and_doppler(tmp_path):
    by, st = _run(make_raw(tmp_path))
    assert sorted(by) == ["3vesselsbladder_3.jpg", "aaaaaaaa-3vesselsbladder_1.jpg", "dddddddd-3vesselsbladder_5.jpg",
                          "eeeeeeee-bladder_1.jpg", "transcereb_1.jpg"]
    assert st["images"] == 11 and st["distinct_md5"] == 8
    assert st["skip:byte_copy"] == 3 and st["skip:near_exact_copy"] == 1 and st["skip:conflicting_plane_copy"] == 2
    assert st["conflicting_plane_clusters"] == 1 and st["records"] == 5 and not st.get("invalid_records")
    assert by["3vesselsbladder_3.jpg"]["labels"] == ["3vesselsbladder"] and by["eeeeeeee-bladder_1.jpg"]["labels"] == ["bladder"]
    assert by["transcereb_1.jpg"]["labels"] == ["transcerebelos"] and by["transcereb_1.jpg"]["archive"] == "transcerebelos.zip"
    kept = by["3vesselsbladder_3.jpg"]                      # the YOLO export's copy of frame 2 (four files hold its bytes)
    assert kept["file_copies"] == 4 and kept["relpath"] == f"{YOLO}/format_YOLO/images/3vesselsbladder_3.jpg"
    assert by["dddddddd-3vesselsbladder_5.jpg"]["group"] == kept["group"] == kept["relpath"] and kept["cluster_size"] == 2
    assert by["eeeeeeee-bladder_1.jpg"]["cluster_size"] == 1
    assert {r["split"] for r in by.values()} == {"train"} and {r["official_split"] for r in by.values()} == {"train"}
    dop = by["aaaaaaaa-3vesselsbladder_1.jpg"]
    assert dop["metadata_overrides"] == {"submodality": "color doppler"} and dop["doppler_pixels"] >= 100
    assert dop["context_override"] == ENTRY["adapter_args"]["doppler_context"]
    assert kept["metadata_overrides"] == {"submodality": "b-mode"} and "context_override" not in kept
    assert st["color_doppler:3vesselsbladder"] == 1 and kept["size"] == [256, 192]
    by2, st2 = _run(tmp_path / "raw")                       # cached hashes and counts give the same records
    assert by2 == by and st2["records"] == 5


def test_doppler_pixels_counts_colour_only(tmp_path):
    grey, colour = _frame(7), _frame(7)
    colour[0:10, 0:20] = [240, 30, 30]
    _put(tmp_path / "g.jpg", _jpeg(grey))
    _put(tmp_path / "c.jpg", _jpeg(colour))
    assert m.doppler_pixels(str(tmp_path / "g.jpg")) == 0
    assert m.doppler_pixels(str(tmp_path / "c.jpg")) >= 150


@pytest.mark.parametrize("damage", ["extra_archive", "missing_archive", "organ_labels", "masks", "wrong_prefix", "count",
                                    "unparsed_name", "two_top_folders"])
def test_layout_drift_raises(tmp_path, damage):
    raw = make_raw(tmp_path)
    y = raw / YOLO / "format_YOLO"
    if damage == "extra_archive":
        (raw / "abdomcirc_segmentare" / "abdomcirc" / "images").mkdir(parents=True)
    elif damage == "missing_archive":
        for p in sorted((raw / TC).rglob("*"), reverse=True):
            p.unlink() if p.is_file() else p.rmdir()
        (raw / TC).rmdir()
    elif damage == "organ_labels":
        _put(y / "labels" / "bbbbbbbb-3vesselsbladder_2.txt", b"0 0.5 0.5 0.1 0.1\n")
    elif damage == "masks":
        _put(raw / SEG / "3vesselsbladder" / "masks" / "x.png", b"x")
    elif damage == "wrong_prefix":
        (y / "images" / "dddddddd-3vesselsbladder_5.jpg").rename(y / "images" / "dddddddd-bladder_5.jpg")
    elif damage == "count":
        (y / "images" / "dddddddd-3vesselsbladder_5.jpg").unlink()
    elif damage == "unparsed_name":
        (y / "images" / "dddddddd-3vesselsbladder_5.jpg").rename(y / "images" / "frame.jpg")
    else:
        (raw / YOLO / "format_YOLO-2").mkdir()
    with pytest.raises(AdapterError):
        _run(raw)


def test_only_the_plane_entry_runs(tmp_path):
    raw = make_raw(tmp_path)
    e = _entry()
    e["id"] = "fetal_planes_organs_structures"
    with pytest.raises(AdapterError, match="training_hold"):
        _run(raw, e)
    bad = _entry()
    bad["adapter_args"]["archives"][TC]["plane"] = "Th"          # an organ class is never a plane label
    with pytest.raises(AdapterError, match="not registry natives"):
        _run(raw, bad)


def test_registry_card_must_match_the_frames(tmp_path):
    """The per-plane submodality of the registry card is checked against every kept frame."""
    raw = make_raw(tmp_path)
    ok = _entry()
    ok["metadata"]["per_class_overrides"] = {"bladder": {"submodality": "b-mode"}, "transcerebelos": {"submodality": "b-mode"}}
    by, _ = _run(raw, ok)
    assert len(by) == 5
    mixed = _entry()                                           # the synthetic 3VB plane holds B-mode frames too
    mixed["metadata"]["per_class_overrides"] = {"3vesselsbladder": {"submodality": "color doppler"}}
    with pytest.raises(AdapterError, match="per_class_overrides"):
        _run(raw, mixed)
    entry_wide = _entry()                                      # an entry-wide b-mode would mislabel the Doppler frame
    entry_wide["metadata"]["submodality"] = "b-mode"
    with pytest.raises(AdapterError, match="color doppler"):
        _run(raw, entry_wide)


def test_no_usable_split_reads_nothing(tmp_path):
    e = _entry()
    e["split"]["use"] = ["val"]
    by, st = _run(tmp_path / "missing_raw", e)
    assert not by and st["skipped_split:train"] == 1


def test_extract_rules_keep_images_and_never_write_organ_annotations():
    cfg = _extract_cfg("fetal_planes_organs")
    assert cfg["manual_reviewed"] is True and cfg["into_stem"] is True
    excl = cfg["exclude"]
    for name in ("format_YOLO/images/4439e1d0-3vesselsbladder_603.jpg", "format_YOLO/images/3vesselsbladder_489.jpg",
                 "3vesselsbladder/images/3vesselsbladder_328(1).jpg", "Segmentare 2/images/trasventricular_128.jpg",
                 "Segmentare/images/transtalamic_262.jpg", "format_YOLO-3/classes.txt", "format_YOLO/notes.json",
                 "transventricular.zip", "3vesselsbladder_format_YOLO-20241112T072905Z-001.zip"):
        assert not _excluded(name, excl), name
    for name in ("format_YOLO/labels/06557d70-3vesselsbladder_698.txt", "abdomcirc/masks/abdomcirc_001.png",
                 "abdomcirc/polig/abdomcirc_001.txt", "Segmentare/labels/transcereb_102.txt",
                 "__MACOSX/format_YOLO/images/._x.jpg", "format_YOLO/test/x.jpg", "valid/x.jpg"):
        assert _excluded(name, excl), name


def test_registry_entry_and_hold():
    a = ENTRY["adapter_args"]
    natives = {lab["native"] for lab in ENTRY["labels"]}
    assert ENTRY["adapter"] == "custom" and ENTRY["split"] == {**ENTRY["split"], "official": "none", "use": ["train"],
                                                               "group_key": "near_duplicate_cluster"}
    assert {v["plane"] for v in a["archives"].values()} == natives and len(natives) == 12
    assert {f"{stem}.zip" for stem in a["archives"]} == {r["filename"] for r in ENTRY["source"]["download"]}
    assert sum(v["images"] for v in a["archives"].values()) == a["verified_counts"]["images"] == 6739
    assert sum(a["verified_counts"]["per_plane"].values()) == a["verified_counts"]["records"]["train"] == 3578
    assert a["holdout_frac"] == 0 and a["holdout_namespace"] is None
    assert 0 < a["copy_max_dist"] < a["group_max_dist"] <= 0.30 and a["doppler_min_pixels"] == 100
    assert not a["status"].startswith("PENDING") and "training_hold" not in ENTRY
    assert "grayscale" not in ENTRY["question"]["context"]
    meta = ENTRY["metadata"]                                  # mixed b-mode / Doppler: per plane, never entry-wide
    assert meta["submodality"] is None and meta["submodality_note"]
    sub = {k: v["submodality"] for k, v in meta["per_class_overrides"].items()}
    assert sub.pop("3vesselsbladder") == "color doppler" and set(sub.values()) == {"b-mode"}
    assert set(sub) == {"antepostkidney", "bladder", "longkidney", "transcerebelos", "translamic", "transventricular"}
    # plane labels only (user decision 2026-12-01): the organ entry is held, never stamped, and shares the download group
    assert HELD["training_hold"]["since"] == "2026-12-01" and "plane entry" in HELD["training_hold"]["reason"]
    assert HELD["source"]["download_group"] == ENTRY["source"]["download_group"] == "fetal_planes_organs"
    rows = L.load_ledger()
    assert rows["fetal_planes_organs_structures"]["status"] != "approved"
    # the user's stamp of 2026-12-01 stays valid: licence and download blocks unchanged since approval
    row = rows["fetal_planes_organs_plane"]
    assert row["status"] == "approved" and row["terms_hash"] == L.terms_hash(ENTRY) == "2ed2aaf7f747"
