"""Digital Knee X-ray Images adapter on a synthetic release: pairing of the two experts' copies by decoded pixels (names
carry the grade), the agreement rule (cross-expert disagreements, grades that differ between copies inside one archive,
images present in one archive only), near-duplicate clusters (a re-windowed copy, a shifted and re-sized re-crop, a
left-right mirror, a single-knee crop of a side-by-side image and a mirrored copy re-sized to the frame from a crop 0.7 x
as tall), the drop of clusters whose agreed grades differ, one record per one-grade cluster, layout drift, the code hash,
and the registry entry."""
import copy
import pathlib
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, compact_code_hash, iter_dataset
from data_engine.adapters.custom import digital_knee_xray as m
from data_engine.registry.ledger import DATASETS

ENTRY = yaml.safe_load((DATASETS / "digital_knee_xray_kl.yaml").read_text())
FOLDERS = {"0": "0Normal", "1": "1Doubtful", "2": "2Mild", "3": "3Moderate", "4": "4Severe"}
WORDS = {"0": "Normal", "1": "Doubtful", "2": "Mild", "3": "Moderate", "4": "Severe"}


def texture(seed: int, w: int = 300, h: int = 162) -> np.ndarray:
    """Multi-scale smooth noise (uint8, h x w): broadband structure, as a radiograph has (the release's frames are 300 x 162
    for one knee and 640 x 161 for two knees side by side)."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((h, w), np.float32)
    for cells, amp in ((3, 1.0), (6, 0.5), (12, 0.25), (24, 0.12), (48, 0.06)):
        small = rng.random((max(2, round(cells * h / w)), cells)).astype(np.float32)
        acc += amp * np.asarray(Image.fromarray(small, "F").resize((w, h), Image.BICUBIC))
    acc -= acc.min()
    return (acc / acc.max() * 255).round().astype(np.uint8)


def _save(path: Path, a: np.ndarray, mode: str = "RGB") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if mode == "I;16":
        Image.fromarray((a.astype(np.uint16) * 200)).save(path)
    else:
        Image.fromarray(np.stack([a] * 3, -1) if mode == "RGB" else a).save(path)


def _resize(a: np.ndarray, w: int = 300, h: int = 162) -> np.ndarray:
    return np.asarray(Image.fromarray(a).resize((w, h), Image.BILINEAR))


# image id -> (expert I grades of its copies, expert II grades of its copies, pixels, mode)
def make_raw(tmp: Path) -> tuple[Path, dict]:
    raw = tmp / "raw"
    big = texture(9, 360, 200)
    left, right = texture(11, 320, 161), texture(12, 320, 161)
    plan = {
        "a": (["0"], ["0"], texture(1), "RGB"),             # agreed 0
        "b": (["2"], ["2"], texture(2), "I;16"),            # agreed 2, a 16-bit copy
        "c": (["0"], ["1"], texture(3), "RGB"),             # experts disagree
        "d": (["4", "4"], ["4", "4"], texture(4), "RGB"),   # agreed 4, two copies per archive
        "e": (["0", "1"], ["0", "1"], texture(5), "RGB"),   # one archive grades its two copies differently
        "f": (["3"], ["3"], texture(6), "RGB"),             # agreed 3 ...
        "g": (["1"], ["1"], np.clip(texture(6) * 0.6 + 40, 0, 255).astype(np.uint8), "RGB"),   # ... re-windowed, graded 1
        "h": (["1"], ["1"], texture(8), "RGB"),             # agreed 1
        "i": (["2"], ["2"], big[20:182, 30:330], "RGB"),    # agreed 2 ...
        "j": (["2"], ["2"], _resize(big[24:186, 48:320]), "RGB"),   # ... re-cropped 4 px off, 272 px wide, stretched to 300, 2
        "l": (["4"], ["4"], np.concatenate([left, right], axis=1), "RGB"),   # 640 x 161, two knees side by side, 4 ...
        "k": (["3"], ["3"], left[0:161, 12:312], "RGB"),    # ... a single-knee crop of its left half, graded 3
        "n": (["0"], ["0"], texture(13), "RGB"),            # agreed 0 ...
        "o": (["0"], ["0"], np.ascontiguousarray(texture(13)[:, ::-1]), "RGB"),   # ... its left-right mirror, 0
        "p": (["2"], ["2"], texture(14), "RGB"),            # agreed 2 ...
        "q": (["2"], ["2"], np.ascontiguousarray(_resize(texture(14)[24:137, :])[:, ::-1]), "RGB"),   # ... 0.7 x as tall, mirrored, 2
    }
    counters = {e: Counter() for e in ("I", "II")}
    names = {}
    for key, (g1, g2, px, mode) in plan.items():
        for e, grades in (("I", g1), ("II", g2)):
            for g in grades:
                counters[e][g] += 1
                n = counters[e][g] + (10 if e == "II" else 0)          # numbering differs between the archives
                p = raw / f"MedicalExpert-{e}" / f"MedicalExpert-{e}" / FOLDERS[g] / f"{WORDS[g]}G{g} ({n}).png"
                _save(p, px, mode)
                names.setdefault(key, []).append(p.relative_to(raw).as_posix())
    counts = {f"expert_{1 if e == 'I' else 2}": {g: counters[e].get(g, 0) for g in FOLDERS} for e in ("I", "II")}
    return raw, {"counts": counts, "names": names}


def _entry(counts: dict, **args) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({"expected_counts": counts, "workers": 1, "reviewed_drops": {}, **args})   # the real list names real files
    return e


def _run(raw: Path, entry: dict):
    st = Counter()
    recs = list(iter_dataset(entry, raw, raw.parent / "work", st, source="raw"))
    return {r["relpath"]: r for r in recs}, st


def _first(info: dict, key: str) -> str:
    return min(n for n in info["names"][key] if n.startswith("MedicalExpert-I/"))


def test_agreement_rule_pairing_and_clusters(tmp_path):
    raw, info = make_raw(tmp_path)
    by, st = _run(raw, _entry(info["counts"]))
    f = lambda k: _first(info, k)   # noqa: E731
    keep_ij, keep_no, keep_pq = min(f("i"), f("j")), min(f("n"), f("o")), min(f("p"), f("q"))   # first by file name
    assert set(by) == {f("a"), f("b"), f("d"), f("h"), keep_ij, keep_no, keep_pq}   # f/g, l/k: one radiograph, two grades
    assert {r: by[r]["labels"][0] for r in by} == {f("a"): "0", f("b"): "2", f("d"): "4", f("h"): "1", keep_ij: "2",
                                                   keep_no: "0", keep_pq: "2"}
    assert st["drop:experts_disagree:0->1"] == 1 and st["drop:grades_differ_between_copies_in_one_archive"] == 1
    assert st["drop:near_dup_grade_conflict"] == 4 and st["near_dup_conflict_clusters"] == 2
    assert st["near_dup_clusters_reduced"] == 3 and st["drop:near_dup_extra_copy"] == 3 and st["near_dup_clusters"] == 5
    assert st["images"] == 16 and st["files"] == 36 and st["extra_copies_in_archive"] == 4
    assert by[f("d")]["copies_per_archive"] == 2 and by[f("b")]["size"] == [300, 162]
    assert by[keep_ij]["cluster_size"] == by[keep_no]["cluster_size"] == by[keep_pq]["cluster_size"] == 2
    assert by[f("a")]["cluster_size"] == 1
    assert {r["official_split"] for r in by.values()} == {"train"} and not st.get("invalid_records")
    assert all(r["group"] == r["relpath"] for r in by.values())        # each kept record heads its own cluster
    assert st["near_dup_pairs_poc_only"] >= 4                          # shift / crop / mirror / stretch: no long-hash link


def test_reviewed_drops(tmp_path):
    raw, info = make_raw(tmp_path)
    a, b = _first(info, "a"), _first(info, "b")
    by, st = _run(raw, _entry(info["counts"], reviewed_drops={a: "two_grade_copy", b: "same_grade_copy"}))
    assert a not in by and b not in by and len(by) == 5
    assert st["drop:reviewed:two_grade_copy"] == 1 and st["drop:reviewed:same_grade_copy"] == 1
    with pytest.raises(AdapterError):                                   # a stale list (no such agreed image) raises
        _run(raw, _entry(info["counts"], reviewed_drops={"MedicalExpert-I/MedicalExpert-I/0Normal/NormalG0 (999).png": "x"}))


def test_conflicting_near_dups_kept_when_disabled(tmp_path):
    raw, info = make_raw(tmp_path)
    by, st = _run(raw, _entry(info["counts"], drop_conflicting_near_dups=False))
    for x, y, gx, gy in (("f", "g", "3", "1"), ("l", "k", "4", "3")):
        rx, ry = _first(info, x), _first(info, y)
        assert by[rx]["labels"] == [gx] and by[ry]["labels"] == [gy]
        assert by[rx]["group"] == by[ry]["group"] == min(rx, ry) and by[rx]["split"] == by[ry]["split"]
    assert not st.get("drop:near_dup_grade_conflict") and st["near_dup_conflict_clusters"] == 2


def test_one_record_per_cluster_disabled(tmp_path):
    raw, info = make_raw(tmp_path)
    by, st = _run(raw, _entry(info["counts"], one_record_per_cluster=False))
    for x, y in (("i", "j"), ("n", "o"), ("p", "q")):
        rx, ry = _first(info, x), _first(info, y)
        assert by[rx]["group"] == by[ry]["group"] == min(rx, ry) and by[rx]["split"] == by[ry]["split"]
    assert not st.get("drop:near_dup_extra_copy") and len(by) == 10


def test_image_in_one_archive_only_is_dropped(tmp_path):
    raw, info = make_raw(tmp_path)
    extra = raw / "MedicalExpert-I" / "MedicalExpert-I" / "0Normal" / "NormalG0 (99).png"
    _save(extra, texture(42))
    counts = copy.deepcopy(info["counts"])
    counts["expert_1"]["0"] += 1
    by, st = _run(raw, _entry(counts))
    assert st["drop:image_in_one_archive_only"] == 1 and extra.relative_to(raw).as_posix() not in by


@pytest.mark.parametrize("damage", ["extra_folder", "bad_name", "grade_mismatch", "count"])
def test_layout_drift_raises(tmp_path, damage):
    raw, info = make_raw(tmp_path)
    root = raw / "MedicalExpert-II" / "MedicalExpert-II"
    counts = copy.deepcopy(info["counts"])
    if damage == "extra_folder":
        (root / "5Unknown").mkdir()
    elif damage == "bad_name":
        _save(root / "0Normal" / "knee.png", texture(50))
    elif damage == "grade_mismatch":
        _save(root / "2Mild" / "NormalG0 (77).png", texture(51))
    else:
        counts["expert_2"]["4"] += 1
    with pytest.raises(AdapterError):
        _run(raw, _entry(counts))


def test_label_rule_must_be_agreement(tmp_path):
    raw, info = make_raw(tmp_path)
    with pytest.raises(AdapterError, match="agreement"):
        _run(raw, _entry(info["counts"], label_rule="expert_1"))


def test_no_usable_split_reads_nothing(tmp_path):
    e = _entry({})
    e["split"]["use"] = ["val"]
    by, st = _run(tmp_path / "missing_raw", e)
    assert not by and st["skipped_split:train"] == 1


def test_pixel_key_ignores_encoding(tmp_path):
    a = texture(7)
    _save(tmp_path / "x.png", a)
    Image.fromarray(np.stack([a] * 3, -1)).save(tmp_path / "y.png", compress_level=0)
    assert (tmp_path / "x.png").read_bytes() != (tmp_path / "y.png").read_bytes()
    assert m.pixel_key(tmp_path / "x.png") == m.pixel_key(tmp_path / "y.png")


@pytest.mark.parametrize("helper", ["poc_groups.py", "longhash_groups.py", "digital_knee_xray.py"])
def test_code_hash_covers_the_grouping_helpers(monkeypatch, helper):
    """A change in either grouping helper must invalidate the compact cache (core follows data_engine.adapters imports)."""
    before = compact_code_hash(ENTRY)
    orig = pathlib.Path.read_bytes
    monkeypatch.setattr(pathlib.Path, "read_bytes", lambda self: orig(self) + (b"#" if self.name == helper else b""))
    assert compact_code_hash(ENTRY) != before


def test_registry_entry():
    a = ENTRY["adapter_args"]
    assert ENTRY["adapter"] == "custom" and ENTRY["split"]["use"] == ["train"] and ENTRY["split"]["official"] == "none"
    assert set(a["grade_values"]) == set(FOLDERS.values())
    assert {lab["native"] for lab in ENTRY["labels"]} == set(a["grade_values"].values()) == set(FOLDERS)
    assert {e: sum(v.values()) for e, v in a["expected_counts"].items()} == {"expert_1": 1650, "expert_2": 1650}
    assert a["label_rule"] == "agreement" and a["drop_conflicting_near_dups"] and a["one_record_per_cluster"]
    assert 0.3 <= a["poc"]["min_score"] <= 0.5 and a["poc"]["mirror"] and 0 < a["near_dup_max_dist"] <= 0.25
    assert not a["status"].startswith(("PROPOSED", "PENDING"))
    assert len(a["reviewed_drops"]) == 11 and set(a["reviewed_drops"].values()) == {
        "two_grade_copy", "expert_ii_grades_copy_differently", "same_grade_copy"}
