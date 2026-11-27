"""Digital Knee X-ray Images adapter on a synthetic release: pairing of the two experts' copies by decoded pixels (names
carry the grade), the agreement rule (cross-expert disagreements, grades that differ between copies inside one archive,
images present in one archive only), near-duplicate groups and the drop of clusters whose agreed grades differ, layout
drift, and the registry entry."""
import copy
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import digital_knee_xray as m
from data_engine.registry.ledger import DATASETS

ENTRY = yaml.safe_load((DATASETS / "digital_knee_xray_kl.yaml").read_text())
FOLDERS = {"0": "0Normal", "1": "1Doubtful", "2": "2Mild", "3": "3Moderate", "4": "4Severe"}
WORDS = {"0": "Normal", "1": "Doubtful", "2": "Mild", "3": "Moderate", "4": "Severe"}


def _img(seed: int) -> np.ndarray:
    """A smooth random 'radiograph' (64 x 96): low-frequency structure, so contrast variants hash alike."""
    small = np.random.default_rng(seed).integers(0, 256, (6, 8)).astype(np.uint8)
    return np.asarray(Image.fromarray(small).resize((96, 64), Image.BICUBIC))


def _save(path: Path, a: np.ndarray, mode: str = "RGB") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if mode == "I;16":
        Image.fromarray((a.astype(np.uint16) * 200)).save(path)
    else:
        Image.fromarray(np.stack([a] * 3, -1) if mode == "RGB" else a).save(path)


# image id -> (expert I grades of its copies, expert II grades of its copies, pixels)
def make_raw(tmp: Path) -> tuple[Path, dict]:
    raw = tmp / "raw"
    base = {k: _img(k) for k in range(1, 9)}
    plan = {
        "a": (["0"], ["0"], base[1], "RGB"),                 # agreed 0
        "b": (["2"], ["2"], base[2], "I;16"),                # agreed 2, a 16-bit copy
        "c": (["0"], ["1"], base[3], "RGB"),                 # experts disagree
        "d": (["4", "4"], ["4", "4"], base[4], "RGB"),       # agreed 4, two copies per archive
        "e": (["0", "1"], ["0", "1"], base[5], "RGB"),       # one archive grades its two copies differently
        "f": (["3"], ["3"], base[6], "RGB"),                 # agreed 3 ...
        "g": (["1"], ["1"], np.clip(base[6] * 0.6 + 40, 0, 255).astype(np.uint8), "RGB"),   # ... its re-windowed copy, 1
        "h": (["1"], ["1"], base[8], "RGB"),                 # agreed 1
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
    e["adapter_args"].update({"expected_counts": counts, "workers": 1, **args})
    return e


def _run(raw: Path, entry: dict):
    st = Counter()
    recs = list(iter_dataset(entry, raw, raw.parent / "work", st, source="raw"))
    return {r["relpath"]: r for r in recs}, st


def test_agreement_rule_pairing_and_duplicates(tmp_path):
    raw, info = make_raw(tmp_path)
    by, st = _run(raw, _entry(info["counts"]))
    first_i = lambda k: min(n for n in info["names"][k] if n.startswith("MedicalExpert-I/"))   # noqa: E731
    assert set(by) == {first_i(k) for k in ("a", "b", "d", "h")}       # f and g: one radiograph graded 3 and 1
    assert {by[first_i(k)]["labels"][0] for k in ("a", "b", "d", "h")} == {"0", "2", "4", "1"}
    assert st["drop:experts_disagree:0->1"] == 1 and st["drop:grades_differ_between_copies_in_one_archive"] == 1
    assert st["drop:near_dup_grade_conflict"] == 2 and st["near_dup_conflict_clusters"] == 1
    assert st["images"] == 8 and st["files"] == 20 and st["extra_copies_in_archive"] == 4
    assert by[first_i("d")]["copies_per_archive"] == 2 and by[first_i("b")]["size"] == [96, 64]
    assert {r["official_split"] for r in by.values()} == {"train"} and not st.get("invalid_records")
    assert all(r["group"] == r["relpath"] for r in by.values())        # no near-duplicates among the kept records


def test_conflicting_near_dups_kept_when_disabled(tmp_path):
    raw, info = make_raw(tmp_path)
    by, st = _run(raw, _entry(info["counts"], drop_conflicting_near_dups=False))
    f = min(n for n in info["names"]["f"] if n.startswith("MedicalExpert-I/"))
    g = min(n for n in info["names"]["g"] if n.startswith("MedicalExpert-I/"))
    assert by[f]["labels"] == ["3"] and by[g]["labels"] == ["1"]
    assert by[f]["group"] == by[g]["group"] == min(f, g) and by[f]["split"] == by[g]["split"]
    assert not st.get("drop:near_dup_grade_conflict")


def test_image_in_one_archive_only_is_dropped(tmp_path):
    raw, info = make_raw(tmp_path)
    extra = raw / "MedicalExpert-I" / "MedicalExpert-I" / "0Normal" / "NormalG0 (99).png"
    _save(extra, _img(42))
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
        _save(root / "0Normal" / "knee.png", _img(50))
    elif damage == "grade_mismatch":
        _save(root / "2Mild" / "NormalG0 (77).png", _img(51))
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
    a = _img(7)
    _save(tmp_path / "x.png", a)
    Image.fromarray(np.stack([a] * 3, -1)).save(tmp_path / "y.png", compress_level=0)
    assert (tmp_path / "x.png").read_bytes() != (tmp_path / "y.png").read_bytes()
    assert m.pixel_key(tmp_path / "x.png") == m.pixel_key(tmp_path / "y.png")


def test_registry_entry():
    a = ENTRY["adapter_args"]
    assert ENTRY["adapter"] == "custom" and ENTRY["split"]["use"] == ["train"] and ENTRY["split"]["official"] == "none"
    assert set(a["grade_values"]) == set(FOLDERS.values())
    assert {lab["native"] for lab in ENTRY["labels"]} == set(a["grade_values"].values()) == set(FOLDERS)
    assert {e: sum(v.values()) for e, v in a["expected_counts"].items()} == {"expert_1": 1650, "expert_2": 1650}
    assert a["label_rule"] == "agreement" and 0 < a["near_dup_max_dist"] < 0.35 and a["drop_conflicting_near_dups"]
    assert not a["status"].startswith(("PROPOSED", "PENDING"))
