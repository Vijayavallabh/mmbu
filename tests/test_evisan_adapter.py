"""EVISAN adapter (evisan_sperm) after the completeness audit (user decision 2026-12-01): on a synthetic release (1200 x 936
JPEG frames with Pascal VOC files) it keeps every frame_step-th frame of the kept sequences minus the excluded frames, crops
the border band, keeps the boxes whose centre lies inside the crop (clipped, in crop coordinates), merges both XML names
into 'sperm' and marks the frames detection-complete; the guards (names, file names, sizes, boxes, the audit lists) raise.
Also: the member rules never write the two test videos, the registry entry carries the audit and no training_hold, the
ledger row's decision state, and - when on disk - the real member list, the real frame selection and the compact cache."""
import copy
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, compact_root, iter_dataset
from data_engine.adapters.custom import evisan as ev
from data_engine.download import _excluded, _extract_cfg, raw_dir
from data_engine.registry.ledger import DATASETS, assert_dataset_approved, load_ledger, terms_hash

ENTRY = yaml.safe_load((DATASETS / "evisan_sperm.yaml").read_text())
REAL = raw_dir(ENTRY)
ZIP = "EVISAN – a dataset for multi-sperm detection and tracking algorithm development.zip"
W, H = ev.SIZE


def voc(n: int, objs: list[tuple[str, list[int]]], size=(W, H), filename: str | None = None) -> str:
    body = "".join(f"<object><name>{name}</name><pose>Unspecified</pose><bndbox><xmin>{b[0]}</xmin><ymin>{b[1]}</ymin>"
                   f"<xmax>{b[2]}</xmax><ymax>{b[3]}</ymax></bndbox></object>" for name, b in objs)
    return (f"<annotation><folder>Desktop</folder><filename>{filename or f'{n}.jpg'}</filename><size><width>{size[0]}"
            f"</width><height>{size[1]}</height><depth>3</depth></size><segmented>0</segmented>{body}</annotation>")


def write_frame(raw: Path, n: int, objs: list, size=(W, H), filename: str | None = None, img_size=(W, H)) -> None:
    (raw / "images").mkdir(parents=True, exist_ok=True)
    (raw / "xml_file").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(n)
    Image.fromarray(rng.integers(60, 200, (img_size[1], img_size[0], 3), dtype=np.uint8)).save(raw / "images" / f"{n}.jpg")
    (raw / "xml_file" / f"{n}.xml").write_text(voc(n, objs, size, filename))


INSIDE = ("black", [500, 400, 540, 440])
CUT = ("black", [20, 100, 70, 140])                  # centre x 45 > 40: kept, clipped to x 40..70
OUTSIDE = ("white", [0, 300, 40, 340])               # centre x 20: in the border band, dropped
CORNER = ("black", [1150, 900, 1190, 936])           # centre (1170, 918): dropped


def make_raw(tmp: Path) -> Path:
    raw = tmp / "raw"
    for n in range(1, 31):
        write_frame(raw, n, [INSIDE, CUT, OUTSIDE, CORNER])
    write_frame(raw, 1001, [INSIDE])                 # sequence 2's first frame (not kept unless listed)
    return raw


def entry(**over) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({"sequences": {1: [1, 30]}, "frame_step": 10, "exclude_frames": [11], **over})
    return e


def run(raw: Path, tmp: Path, **over):
    st = Counter()
    return list(iter_dataset(entry(**over), raw, tmp / "w", st, source="raw")), st


def test_records_are_cropped_audited_frames(tmp_path):
    raw = make_raw(tmp_path)
    recs, st = run(raw, tmp_path)
    assert [r["frame"] for r in recs] == [1, 21] and st["frames:excluded"] == 1 and st["frames:sequence 1"] == 2
    b = ENTRY["adapter_args"]["border"]
    for r in recs:
        assert r["relpath"] == f"images/{r['frame']}.jpg" and r["group"] == "sequence 1" and r["sequence"] == 1
        assert r["official_split"] == "train" and r["split"] == "train" and r["detection_ok"] is True
        assert r["labels"] == ["sperm"] and r["box_labels"] == ["sperm", "sperm"] and r["size"] == [W - 2 * b, H - 2 * b]
        assert r["boxes"] == [[500 - b, 400 - b, 40, 40], [0, 100 - b, 70 - b, 40]]     # INSIDE, then CUT clipped
        assert r["crop"] == [b, b, W - 2 * b, H - 2 * b] and r["xml_names"] == {"black": 3, "white": 1}
        want = np.asarray(Image.open(raw / r["relpath"]).convert("RGB"))[b:H - b, b:W - b]
        assert np.array_equal(np.asarray(Image.open(r["image"])), want)
    assert st["boxes"] == 4 and st["boxes:border_dropped"] == 4


def test_kept_frames_rules():
    a = {"sequences": {1: [1, 1000], 2: [1001, 2000]}, "frame_step": 10, "exclude_frames": [21, 1041]}
    kept = ev.kept_frames(a)
    assert len(kept) == 198 and (1, 1) in kept and (2, 1991) in kept and (1, 21) not in kept and (2, 1041) not in kept
    for bad, match in (({"exclude_frames": [22]}, "not frames the step grid"),
                       ({"sequences": {1: [2, 1000]}}, "not inside its 1,000 frames"),
                       ({"sequences": {3: [2001, 3001]}}, "not inside its 1,000 frames"),
                       ({"sequences": {}}, "required")):
        with pytest.raises(AdapterError, match=match):
            ev.kept_frames({**a, **bad})


def test_frame_without_a_box_in_the_crop_is_skipped(tmp_path):
    raw = make_raw(tmp_path)
    write_frame(raw, 21, [OUTSIDE, CORNER])
    recs, st = run(raw, tmp_path)
    assert [r["frame"] for r in recs] == [1] and st["skip:no_box"] == 1


@pytest.mark.parametrize("damage,match", [
    ("name", "names must be"), ("filename", "expected '1.jpg'"), ("xmlsize", "size"), ("jpgsize", "is (1000, 936)"),
    ("degenerate", "degenerate box")])
def test_guards_raise(tmp_path, damage, match):
    raw = make_raw(tmp_path)
    if damage == "name":
        write_frame(raw, 1, [INSIDE, ("grey", [600, 400, 640, 440])])
    elif damage == "filename":
        write_frame(raw, 1, [INSIDE], filename="2.jpg")
    elif damage == "xmlsize":
        write_frame(raw, 1, [INSIDE], size=(1920, 1080))
    elif damage == "jpgsize":
        write_frame(raw, 1, [INSIDE], img_size=(1000, 936))
    else:
        write_frame(raw, 1, [INSIDE, ("black", [600, 400, 600, 440])])
    with pytest.raises(AdapterError, match=re.escape(match)):
        run(raw, tmp_path)


def test_name_map_and_border_guards(tmp_path):
    raw = make_raw(tmp_path)
    with pytest.raises(AdapterError, match="name_map"):
        run(raw, tmp_path, name_map={"black": "sperm", "white": "round cell"})
    with pytest.raises(AdapterError, match="border"):
        run(raw, tmp_path, border=500)


def test_member_rules_never_write_the_test_videos():
    cfg = _extract_cfg("evisan")
    assert cfg["manual_reviewed"] is True
    assert not [n for n in ("images/1.jpg", "xml_file/6000.xml", "readme.txt") if _excluded(n, cfg["exclude"])]
    assert all(_excluded(n, cfg["exclude"]) for n in ("video/test_200x.wmv", "video/test_600x.wmv"))


@pytest.mark.skipif(not (REAL / "_downloads" / f"{ZIP}.members.txt").is_file(), reason="member list not on disk")
def test_real_member_list_matches_the_review():
    rows = [ln.split("\t") for ln in (REAL / "_downloads" / f"{ZIP}.members.txt").read_text().splitlines()
            if not ln.startswith("#")]
    keep = sorted(n for st, _, n in rows if st == "keep")
    skip = sorted(n for st, _, n in rows if st == "skip")
    assert skip == ["video/test_200x.wmv", "video/test_600x.wmv"]
    assert keep == sorted([f"images/{i}.jpg" for i in range(1, 6001)] + [f"xml_file/{i}.xml" for i in range(1, 6001)]
                          + ["readme.txt"])
    assert not [n for n in keep if re.search(r"(?i)test|valid|eval", n)]


def test_registry_entry_carries_the_audit_and_no_hold():
    a = ENTRY["adapter_args"]
    assert "training_hold" not in ENTRY and ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "evisan"
    assert {lab["native"] for lab in ENTRY["labels"]} == {"sperm"} and a["name_map"] == {"black": "sperm", "white": "sperm"}
    assert a["sequences"] == {1: [1, 1000], 2: [1001, 2000]} and a["frame_step"] == 10 and a["border"] == 40
    assert a["holdout_frac"] == 0 and len(a["exclude_frames"]) == 24
    assert len(ev.kept_frames(a)) == 176 == a["verified_counts"]["records"]["train"]
    for s in range(1, 7):                                         # the audit reports on every sequence
        assert f"Sequence {s}" in a["audit"] or f"sequence {s}" in a["audit"]
    assert "200x" in ENTRY["question"]["context"]
    assert all("audit" in t["label_source"] for t in ENTRY["tasks"])
    for item in ("(6) Static objects", "(132, 361)", "(283, 327)", "(7) Every kept frame viewed"):  # second round: the
        assert item in a["audit"]                                 # static tail-less objects decided, every kept frame viewed


def test_context_names_the_specimen_not_the_class():
    from data_engine.registry import qa
    ctx = ENTRY["question"]["context"].lower()
    words = {w.lower() for lab in ENTRY["labels"] for w in [lab["native"], lab["target"], *lab["renderings"], *lab["synonyms"]]}
    assert not [w for w in words if re.search(r"\b" + re.escape(w) + r"\b", ctx)] and not re.search(r"\bsperm", ctx)
    assert "semen" in ctx and ENTRY["metadata"]["body_part"] == "semen"     # as visem_tracking: the specimen, not the class
    assert not [w for w in qa.check_entry(ENTRY, "evisan_sperm.yaml") if "context" in w]


def test_ledger_row_decision_state():
    ref = ENTRY["source"]["download"][0]
    assert ref["filename"] == ZIP and ref["bytes"] == 1049395685 and ref["md5"] == "3be567ec9d67f7a5ee97aee78b414a1e"
    row = load_ledger()["evisan_sperm"]                          # the decision state, not who stamped it or when
    assert row["status"] in ("approved", "pending") and row["tier"] == "A" and row["license_terms"].startswith("CC BY 4.0")
    assert row["terms_hash"] == terms_hash(ENTRY)
    if row["status"] == "approved":
        assert_dataset_approved("evisan_sperm")


@pytest.mark.skipif(not (REAL / "xml_file" / "1.xml").is_file(), reason="release not extracted")
def test_real_kept_frames_hold_only_the_two_names():
    names = Counter()
    for _, n in ev.kept_frames(ENTRY["adapter_args"]):
        names.update(name for name, _ in ev.read_xml(REAL / "xml_file" / f"{n}.xml", n, ENTRY["adapter_args"]["name_map"]))
    assert set(names) <= {"black", "white"} and names["black"] == 1605 and names["white"] == 2


def test_real_cache_matches_verified_counts():
    path = compact_root() / "evisan_sperm" / "records.jsonl"
    if not path.is_file():
        pytest.skip("cache not built")
    recs = [json.loads(x) for x in path.read_text().splitlines()]
    vc = ENTRY["adapter_args"]["verified_counts"]
    assert dict(Counter(r["split"] for r in recs)) == vc["records"]
    assert dict(Counter(r["group"] for r in recs)) == {f"sequence {k}": v for k, v in
                                                       ((1, vc["frames"]["sequence 1"]), (2, vc["frames"]["sequence 2"]))}
    assert sum(len(r["boxes"]) for r in recs) == vc["boxes"]
    assert all(r["detection_ok"] and set(r["box_labels"]) == {"sperm"} and r["official_split"] == "train" for r in recs)
    excluded = set(ENTRY["adapter_args"]["exclude_frames"])
    assert not {int(Path(r["relpath"]).stem) for r in recs} & excluded
