"""PAPILA optic disc / cup adapter (papila_optic_disc, papila_optic_cup; user ruling R15) on synthetic releases: the two
experts' contours are filled as polygons and fused (intersection, union or one expert); the macOS copies are tolerated
only where listed and used only on request; layout and contour drift raise; the records carry papila_diagnosis's patient
groups, so the group-hash holdout holds out the same patients; the registry entries share papila_diagnosis's release."""
import copy
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, iter_dataset
from data_engine.adapters.custom import papila_odoc as m
from data_engine.download import _excluded, _extract_cfg
from data_engine.registry.ledger import DATASETS

DISC = yaml.safe_load((DATASETS / "papila_optic_disc.yaml").read_text())
CUP = yaml.safe_load((DATASETS / "papila_optic_cup.yaml").read_text())
DIAG = yaml.safe_load((DATASETS / "papila_diagnosis.yaml").read_text())
TOP = "PapilaDB-PAPILA-test"
W, H = 60, 40
PATIENTS = [2, 4, 7]
SQUARE = {1: (10, 10, 30, 30), 2: (15, 12, 35, 32)}                       # exp1 / exp2 disc squares (x0, y0, x1, y1)


def square(x0, y0, x1, y1) -> str:
    return "\n".join(f"{x:.3f} {y:.3f}" for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))) + "\n"


def make_raw(tmp: Path, patients=PATIENTS, extra=None) -> Path:
    raw = tmp / "raw"
    img = raw / TOP / "FundusImages"
    con = raw / TOP / "ExpertsSegmentations" / "Contours"
    img.mkdir(parents=True)
    con.mkdir(parents=True)
    for k, n in enumerate(patients):
        for j, eye in enumerate(("OD", "OS")):
            Image.fromarray(np.full((H, W, 3), 20 + 30 * k + 9 * j, np.uint8)).save(img / f"RET{n:03d}{eye}.jpg")
            for s in ("disc", "cup"):
                for e, (x0, y0, x1, y1) in SQUARE.items():
                    shrink = 4 if s == "cup" else 0
                    (con / f"RET{n:03d}{eye}_{s}_exp{e}.txt").write_text(
                        square(x0 + shrink, y0 + shrink, x1 - shrink, y1 - shrink))
    for name, text in (extra or {}).items():
        (con / name).write_text(text)
    return raw


def entry(base=DISC, **over) -> dict:
    e = copy.deepcopy(base)
    # the registry's alternate_contours name real contours (RET062OD ...), absent from the synthetic release: tests
    # that need a copy pass their own
    e["adapter_args"].update({"root": TOP, "expected_patients": len(PATIENTS), "min_mask_area_frac": 0.0,
                              "min_box_side_frac": 0.0, "box_min_area": 1, "alternate_contours": {}, **over})
    return e


def run(raw: Path, base=DISC, **over):
    stats = Counter()
    return list(iter_dataset(entry(base, **over), raw, raw.parent / "work", stats, source="raw")), stats


def area(rec) -> int:
    return int(np.asarray(Image.open(rec["mask"])).sum())


@pytest.mark.parametrize("fusion,box", [("intersection", [15.0, 12.0, 16.0, 19.0]), ("union", [10.0, 10.0, 26.0, 23.0]),
                                        ("exp1", [10.0, 10.0, 21.0, 21.0]), ("exp2", [15.0, 12.0, 21.0, 21.0])])
def test_fusion_of_the_two_experts(tmp_path, fusion, box):
    raw = make_raw(tmp_path)
    recs, st = run(raw, fusion=fusion)
    assert len(recs) == 6 and st["eye:OD"] == 3
    r = recs[0]
    assert r["labels"] == ["disc"] and r["mask_values"] == {"1": "disc"} and r["boxes"] == [box] and r["count"] == 1
    lm = np.asarray(Image.open(r["mask"]))
    assert set(np.unique(lm).tolist()) == {0, 1} and r["size"] == [W, H]


def test_intersection_lies_inside_each_expert_and_union_outside(tmp_path):
    raw = make_raw(tmp_path)
    a = {f: area(run(raw, fusion=f)[0][0]) for f in ("intersection", "exp1", "exp2", "union")}
    assert a["intersection"] < min(a["exp1"], a["exp2"]) <= max(a["exp1"], a["exp2"]) < a["union"]


def test_cup_entry_reads_the_cup_contours(tmp_path):
    raw = make_raw(tmp_path)
    recs, _ = run(raw, base=CUP)
    disc, _ = run(raw)
    assert {r["labels"][0] for r in recs} == {"cup"} and area(recs[0]) < area(disc[0])


def test_groups_are_papila_diagnosis_patients_and_hold_out_the_same_patients(tmp_path):
    raw = make_raw(tmp_path)
    recs, _ = run(raw)
    assert {r["group"] for r in recs} == {f"papila_patient_{n:03d}" for n in PATIENTS}
    work = tmp_path / "w"
    for e in (DISC, CUP):
        ctx_e, ctx_d = Context(entry(e), raw, work, {**entry(e)["adapter_args"]}, Counter()), \
            Context(DIAG, raw, work, dict(DIAG["adapter_args"]), Counter())
        for n in range(2, 294):
            g = f"papila_patient_{n:03d}"
            assert ctx_e.assign(g) == ctx_d.assign(g)


def test_alternate_copies_are_tolerated_where_listed_and_used_on_request(tmp_path):
    alt = {"RET002OD_cup_exp2.txt": "RET002OD_cup_exp2 2.txt"}
    raw = make_raw(tmp_path, extra={"RET002OD_cup_exp2 2.txt": square(20, 18, 24, 22)})
    recs, _ = run(raw, base=CUP, alternate_contours=alt, use_alternate=[], fusion="exp2")
    canonical = {r["relpath"]: area(r) for r in recs}
    recs, _ = run(raw, base=CUP, alternate_contours=alt, use_alternate=["RET002OD_cup_exp2.txt"], fusion="exp2")
    chosen = {r["relpath"]: area(r) for r in recs}
    k = f"{TOP}/FundusImages/RET002OD.jpg"
    assert chosen[k] < canonical[k] and {x: v for x, v in chosen.items() if x != k} == \
        {x: v for x, v in canonical.items() if x != k}
    with pytest.raises(AdapterError, match="unexpected file"):
        run(raw, base=CUP, alternate_contours={}, use_alternate=[])
    with pytest.raises(AdapterError, match="use_alternate"):
        run(raw, base=CUP, alternate_contours=alt, use_alternate=["RET004OD_cup_exp2.txt"])


@pytest.mark.parametrize("problem", ["missing", "one_number", "outside", "two_nodes", "missing_eye", "testdir",
                                     "patients", "fusion", "native"])
def test_drift_raises(tmp_path, problem):
    raw = make_raw(tmp_path)
    con = raw / TOP / "ExpertsSegmentations" / "Contours"
    over, base = {}, DISC
    if problem == "missing":
        (con / "RET004OS_disc_exp1.txt").unlink()
    elif problem == "one_number":
        (con / "RET004OS_disc_exp1.txt").write_text("10\n20 20\n30 30\n")
    elif problem == "outside":
        (con / "RET004OS_disc_exp1.txt").write_text(square(10, 10, W + 5, 30))
    elif problem == "two_nodes":
        (con / "RET004OS_disc_exp1.txt").write_text("10 10\n20 20\n")
    elif problem == "missing_eye":
        (raw / TOP / "FundusImages" / "RET007OS.jpg").unlink()
    elif problem == "testdir":
        (raw / TOP / "test").mkdir()
    elif problem == "patients":
        over["expected_patients"] = 4
    elif problem == "fusion":
        over["fusion"] = "staple"
    else:
        base = copy.deepcopy(DISC)
        base["labels"][0]["native"] = "cup"
    with pytest.raises(AdapterError):
        run(raw, base=base, **over)


def test_no_usable_split_reads_nothing(tmp_path, monkeypatch):
    raw = make_raw(tmp_path)
    e = entry()
    e["split"]["use"] = ["val"]
    monkeypatch.setattr(m, "scan_photos", lambda *a, **k: pytest.fail("the release was listed"))
    assert list(iter_dataset(e, raw, tmp_path / "work", Counter(), source="raw")) == []


def test_fetch_config_extracts_the_contours_and_their_copies():
    exclude = _extract_cfg("papila")["exclude"]
    root = "PapilaDB-PAPILA-17f8fa7746adb20275b5b6a0d99dc9dfe3007e9f/ExpertsSegmentations"
    for name in ("Contours/RET002OD_disc_exp1.txt", "Contours/RET062OD_cup_exp2 2.txt"):
        assert not _excluded(f"{root}/{name}", exclude)
    assert _excluded(f"{root}/ImagesWithContours/RET002OD.jpg", exclude)


@pytest.mark.parametrize("e,s", [(DISC, "disc"), (CUP, "cup")], ids=["disc", "cup"])
def test_registry_entries_share_papila_diagnosis_release_and_holdout(e, s):
    a, d = e["adapter_args"], DIAG["adapter_args"]
    assert e["adapter"] == "custom" and a["module"] == "data_engine.adapters.custom.papila_odoc"
    assert e["source"]["download_group"] == "papila" and e["source"]["download"][0]["ref"] == \
        DIAG["source"]["download"][0]["ref"] and e["source"]["download"][0]["md5"] == DIAG["source"]["download"][0]["md5"]
    for k in ("root", "identical_groups", "holdout_frac", "expected_patients"):
        assert a[k] == d[k], k
    assert a["holdout_frac"] == 0.08 and e["split"]["group_key"] == DIAG["split"]["group_key"] == "patient_id"
    assert e["split"]["disclosure"]["kind"] == DIAG["split"]["disclosure"]["kind"] == "cv_all"
    assert e["license"]["terms"] == DIAG["license"]["terms"] and e["license"]["tier"] == "A"
    assert a["structure"] == s and a["fusion"] == "intersection" and a["use_alternate"] == []
    assert len(a["alternate_contours"]) == 11 and all(v == k[:-4] + " 2.txt" for k, v in a["alternate_contours"].items())
    assert [lab["native"] for lab in e["labels"]] == [s]
    assert {t["type"] for t in e["tasks"]} == {"grounded_mask", "grounded_box", "detection"}
    assert e["license"]["needs_human"].startswith("(0) LEDGER STAMP PENDING") and "Stamp line:" in e["license"]["needs_human"]


# ---- the build of 2026-12-07 (numbers only; no image is shown) ---------------------------------------------------------
@pytest.mark.parametrize("e,s", [(DISC, "disc"), (CUP, "cup")], ids=["disc", "cup"])
def test_build_record_after_the_contour_review(e, s):
    """The member review of 2026-12-07 kept the canonical contours (the 11 macOS copies carry the same nodes with LF line
    ends), and verified_counts holds papila_diagnosis's holdout: 446 train / 42 holdout photographs of 223 / 21 patients."""
    a = e["adapter_args"]
    assert a["status"].startswith("BUILT 2026-12-07") and a["use_alternate"] == []
    vc = a["verified_counts"]
    assert vc["records"] == {"train": 446, "holdout": 42} and vc["groups"] == {"train": 223, "holdout": 21}
    assert vc[s] == vc["records"] and vc["eyes"] == {"OD": 244, "OS": 244}
    boxes = sum(vc["boxes"].values()) + vc.get("small_box", 0)
    assert boxes == 488 and (s == "cup") == ("small_box" in vc)    # one cup (RET105OS) is a mask without a box


def _cache(eid: str) -> Path:
    from data_engine.adapters.core import compact_root
    return compact_root() / eid


@pytest.mark.parametrize("e,s", [(DISC, "disc"), (CUP, "cup")], ids=["disc", "cup"])
def test_real_cache_matches_verified_counts_and_papila_diagnosis_holdout(e, s):
    import json
    from collections import defaultdict
    cache, sib = _cache(e["id"]), _cache(DIAG["id"])
    if not (cache / "records.jsonl").is_file() or not (sib / "records.jsonl").is_file():
        pytest.skip("PAPILA disc / cup cache not built")
    recs = [json.loads(x) for x in (cache / "records.jsonl").read_text().splitlines()]
    vc = e["adapter_args"]["verified_counts"]
    assert dict(Counter(r["split"] for r in recs)) == vc["records"]
    groups = defaultdict(set)
    for r in recs:
        groups[r["split"]].add(r["group"])
    assert {k: len(v) for k, v in groups.items()} == vc["groups"] and not groups["train"] & groups["holdout"]
    assert dict(Counter(r["split"] for r in recs if r["labels"] == [s])) == vc[s]
    assert dict(Counter(r["split"] for r in recs for _ in r["boxes"])) == vc["boxes"]
    assert all(r["mask"] and r["mask_values"] == {"1": s} and r["mask_labels"] == [s] for r in recs)
    assert all(r["box_labels"] == [s] * len(r["boxes"]) and len(r["boxes"]) <= 1 for r in recs)
    assert {r["official_split"] for r in recs} == {"train"}
    diag = {json.loads(x)["relpath"]: json.loads(x) for x in (sib / "records.jsonl").read_text().splitlines()}
    assert {r["relpath"] for r in recs} == set(diag)       # the same 488 photographs
    assert all((r["split"], r["group"]) == (diag[r["relpath"]]["split"], diag[r["relpath"]]["group"]) for r in recs)
    manifest = json.loads((cache / "manifest.json").read_text())
    assert manifest["verified"]["ok"] and manifest["records"] == 488 and manifest["n_errors"] == 0
