"""Lizard (CoNIC patch-level release) adapter: the split recipe re-implementation, window and count rules, the name-only
patch decisions (cohort switches, official test images, PanNuke provenance), records end to end on a synthetic release,
the guards, the reference dedup and source-risk tag through build_shards, and the registry entry / ledger row /
fetch_config / provenance list as committed."""
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import lizard as m
from data_engine.decontam import lizard_crop_check as C

REPO = Path(__file__).resolve().parents[1]
NATIVES = ["neutrophil", "epithelial", "lymphocyte", "plasma", "eosinophil", "connective"]
REAL_SOURCES = {"consep": 16, "crag": 64, "dpath": 69, "glas": 61, "pannuke": 28}


# ---- split recipe ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("counts,draws,seed,want", [     # scikit-learn's own _approximate_mode doctests
    ([4, 2], 3, 0, [2, 1]), ([5, 2], 4, 0, [3, 1]), ([2, 2, 2, 1], 2, 0, [0, 1, 1, 0]), ([2, 2, 2, 1], 2, 42, [1, 1, 0, 0])])
def test_approximate_mode_matches_scikit_learn_doctests(counts, draws, seed, want):
    got = m.approximate_mode(np.array(counts), draws, np.random.RandomState(seed))
    assert got.tolist() == want


def test_conic_split_reproduces_the_pinned_fold0_of_the_real_release():
    """The release's 238 regions are <cohort>_1..n (no gaps, verified 2026-11-30); fold 0 'valid' must equal the 48 names
    scikit-learn 1.5.2 gave on 2026-11-30 (all 10 splits equal to this re-implementation), pinned in the registry."""
    names = [f"{c}_{k}-0000" for c, n in REAL_SOURCES.items() for k in range(1, n + 1)]
    split = m.conic_split(names)
    entry = yaml.safe_load((REPO / "data_engine/registry/datasets/lizard.yaml").read_text())
    pinned = set(entry["adapter_args"]["split_valid_sources"])
    assert {s for s, v in split.items() if v == "val"} == pinned and len(pinned) == 48
    assert Counter(v for v in split.values()) == {"train": 190, "val": 48}
    assert Counter(s.split("_")[0] for s in pinned) == {"consep": 3, "crag": 13, "dpath": 14, "glas": 12, "pannuke": 6}


def test_conic_split_is_by_region_and_deterministic():
    names = [f"{c}_{k}-{i:04d}" for c in ("aa", "bb", "cc") for k in range(1, 9) for i in range(3)]
    a, b = m.conic_split(names, seed=7), m.conic_split(list(reversed(names)), seed=7)
    assert a == b and set(a) == {n.split("-")[0] for n in names}
    assert Counter(a.values()) == {"train": 19, "val": 5}     # floor(0.8 * 24) / ceil(0.2 * 24) regions


# ---- windows and counts ----------------------------------------------------------------------------------------
def _inst(cls, x0, y0, w, h, border=False, mask=None):
    mk = np.ones((h, w), bool) if mask is None else mask
    return m.Inst(cls, x0, y0, x0 + w, y0 + h, mk, int(mk.sum()), border)


def test_boxed_in_window_rules():
    a, b = _inst(1, 10, 10, 10, 10), _inst(1, 40, 40, 10, 10)
    assert m.boxed_in_window([a, b], (0, 0, 64, 64), 0.7, 0.2, 10) == [0, 1]
    assert m.boxed_in_window([a, b], (0, 0, 44, 64), 0.7, 0.2, 10) is None        # b 40 % inside: ambiguous
    assert m.boxed_in_window([a, b], (0, 0, 42, 64), 0.7, 0.2, 10) == [0]         # b 20 % inside: ignored
    assert m.boxed_in_window([a, b], (0, 0, 64, 64), 0.7, 0.2, 1) is None         # more than max_count
    edge = _inst(1, 0, 30, 6, 6, border=True)
    assert m.boxed_in_window([a, edge], (0, 0, 64, 64), 0.7, 0.2, 10) is None     # nucleus cut by the patch border
    assert m.boxed_in_window([a, edge], (8, 8, 20, 20), 0.7, 0.2, 10) == [0]      # ... outside this window
    assert m.boxed_in_window([edge], (8, 8, 20, 20), 0.7, 0.2, 10) is None        # nothing boxed
    assert a.box_in((5, 5, 64, 64)) == [5.0, 5.0, 10.0, 10.0] and a.box_in((15, 0, 64, 64)) == [0.0, 10.0, 5.0, 10.0]


def test_select_windows_is_seeded_complete_and_capped():
    insts = [_inst(3, 16 + 48 * (k % 5), 16 + 48 * (k // 5), 8, 8) for k in range(25)]      # 5 x 5 lattice
    cands = m.candidate_windows(256, [96, 128, 160, 192, 256], 16)
    p = dict(m.BOX_DEFAULTS)
    a = m.select_windows(insts, cands, __import__("random").Random("x"), p)
    b = m.select_windows(insts, cands, __import__("random").Random("x"), p)
    assert a == b and 1 <= len(a) <= p["max_per_patch"]
    for win, boxed in a:
        assert 1 <= len(boxed) <= 10
        assert boxed == m.boxed_in_window(insts, win, 0.7, 0.2, 10)
    assert all(m.window_iou(a[0][0], w) <= 0.3 for w, _ in a[1:])


def test_count_window_ok():
    inside, half, sliver = _inst(4, 50, 50, 10, 10), _inst(4, 10, 50, 10, 10), _inst(4, 10, 80, 7, 10)
    n, ok = m.count_window_ok([inside, half], m.COUNT_WINDOW, 0.5, 10)
    assert (n, ok) == (2, False)                               # 'half' shows 4 of 10 columns (x 16..19)
    assert m.count_window_ok([inside], m.COUNT_WINDOW, 0.5, 10) == (1, True)
    assert m.count_window_ok([sliver], m.COUNT_WINDOW, 0.5, 10) == (1, False)   # 1 column inside: counted, not visible
    assert m.count_window_ok([_inst(4, 0, 0, 5, 5)], m.COUNT_WINDOW, 0.5, 10) == (0, True)


def test_link_groups():
    g = m.link_groups({"glas_10", "glas_53", "glas_2", "dpath_1"}, [["glas_53", "glas_10"]])
    assert g == {"glas_10": "glas_10", "glas_53": "glas_10", "glas_2": "glas_2", "dpath_1": "dpath_1"}
    with pytest.raises(AdapterError):
        m.link_groups({"glas_10"}, [["glas_10", "glas_99"]])


# ---- synthetic release -----------------------------------------------------------------------------------------
COHORT_SOURCES = {"consep": 5, "crag": 5, "dpath": 5, "glas": 5, "pannuke": 5}


def _disk(lab, iid, cls, cx, cy, r):
    yy, xx = np.ogrid[:256, :256]
    d = (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
    lab[d, 0], lab[d, 1] = iid, cls


def _patch_labels(rng: np.random.Generator, k: int) -> np.ndarray:
    lab = np.zeros((256, 256, 2), np.uint16)
    iid = 0
    for _ in range(40):                                        # epithelial / lymphocyte / connective background
        iid += 1
        _disk(lab, iid, int(rng.choice([2, 3, 6])), int(rng.integers(8, 248)), int(rng.integers(8, 248)), 5)
    for j in range(3):                                         # a few neutrophils well inside
        iid += 1
        _disk(lab, iid, 1, 60 + 60 * j, 128, 6)
    iid += 1
    _disk(lab, iid, 5, 128, 2, 6)                              # an eosinophil cut by the patch border
    iid += 1
    _disk(lab, iid, 4, 200, 200, 1)                            # a 5-px plasma speck (< min_area)
    ids = np.unique(lab[..., 0])                               # later disks may hide earlier ones: renumber 1..N
    remap = np.zeros(int(ids.max()) + 1, np.uint16)
    remap[ids[ids > 0]] = np.arange(1, int((ids > 0).sum()) + 1)
    lab[..., 0] = remap[lab[..., 0]]
    return lab


def _counts(lab: np.ndarray) -> list[int]:
    inst, cls = lab[16:240, 16:240, 0], lab[16:240, 16:240, 1]
    return [len(np.unique(inst[(cls == c) & (inst > 0)])) for c in range(1, 7)]


def _release(tmp: Path, extra_names=(), break_counts=False):
    names = [f"{c}_{k}-0000" for c, n in COHORT_SOURCES.items() for k in range(1, n + 1)] + list(extra_names)
    rng = np.random.default_rng(0)
    imgs = rng.integers(0, 255, (len(names), 256, 256, 3), dtype=np.uint8)
    labs = np.stack([_patch_labels(rng, k) for k in range(len(names))])
    root = tmp / "raw" / m.RELEASE
    root.mkdir(parents=True)
    np.save(root / "images.npy", imgs)
    np.save(root / "labels.npy", labs)
    (root / "patch_info.csv").write_text("patch_info\n" + "".join(n + "\n" for n in names))
    rows = [_counts(l) for l in labs]
    if break_counts:
        rows[0][0] += 1
    (root / "counts.csv").write_text(",".join(m.COUNT_COLUMNS) + "\n" + "".join(",".join(map(str, r)) + "\n" for r in rows))
    return tmp / "raw", names, labs


def _entry(lists: Path, names: list[str], **over) -> dict:
    prov = {"patches": {n: {"verdict": "fold1_train_only" if n in ("pannuke_1-0000", "consep_1-0000") else "exclude:unknown_cell"}
                        for n in names if n.split("_")[0] in ("consep", "pannuke")}}
    blob = json.dumps(prov).encode()
    (lists / "prov.json").write_bytes(blob)
    split = m.conic_split([n for n in names if n.split("_")[0] in m.KNOWN_COHORTS])
    link = sorted(s for s, v in split.items() if s.startswith("glas_") and s != "glas_2" and v == "train")[:2]
    a = {"release_check": {"patches": len(names), "sources": {c: n for c, n in COHORT_SOURCES.items()},
                           "patches_per_cohort": {c: n for c, n in COHORT_SOURCES.items()}},
         "class_map": {str(i + 1): n for i, n in enumerate(NATIVES)},
         "split_recipe": {"seed": 5, "n_splits": 10, "train_size": 0.8, "test_size": 0.2, "fold": 0},
         "split_valid_sources": sorted(s for s, v in split.items() if v == "val"),
         "cohorts": {"consep": "exclude", "crag": "exclude", "dpath": "keep", "glas": "keep", "pannuke": "keep"},
         "exclude_sources": ["glas_2"], "pannuke_cohorts": ["consep", "pannuke"], "pannuke_provenance": "prov.json",
         "pannuke_provenance_sha256": hashlib.sha256(blob).hexdigest(), "pannuke_keep_verdicts": ["fold1_train_only"],
         "group_links": [link],
         "min_area": 10, "count_max": 10, "count_min_frac": 0.5, "holdout_frac": 0,
         "source_risk_overrides": {"glas_*": "confirmed_source", "dpath_*": "confirmed_source"}}
    a.update(over)
    return {"id": "lizard", "adapter": "custom", "adapter_args": a, "source": {"download_group": "lizard"},
            "mmbu_source_risk": "confirmed_source",
            "split": {"official": {"train": "x", "val": "y"}, "use": ["train", "val"]},
            "labels": [{"native": n} for n in NATIVES]}


@pytest.fixture()
def lists(tmp_path, monkeypatch):
    d = tmp_path / "lists"
    d.mkdir()
    monkeypatch.setattr(m, "LIST_DIR", d)
    return d


def test_records_end_to_end(tmp_path, lists):
    raw, names, labs = _release(tmp_path)
    e = _entry(lists, names)
    st = Counter()
    recs = list(iter_dataset(e, raw, tmp_path / "w", st, source="raw"))
    split = m.conic_split(names)
    patches = {r["patch"] for r in recs}
    want = {n for n in names if n.split("_")[0] in ("dpath", "glas") and n != "glas_2-0000"} | {"pannuke_1-0000"}
    assert patches == want
    assert st["skip:cohort_excluded:crag"] == 5 and st["skip:cohort_excluded:consep"] == 5
    assert st["skip:official_test_image_of_source"] == 1 and st["skip:pannuke:exclude:unknown_cell"] == 4
    assert all(r["split"] == "train" for r in recs)                         # holdout_frac 0
    assert all(r["official_split"] == split[r["source_image"]] for r in recs)
    link = e["adapter_args"]["group_links"][0]
    assert len(link) == 2 and {r["group"] for r in recs if r["source_image"] in link} == {min(link)}
    assert all(r.get("mmbu_source_risk") == "confirmed_source" for r in recs if r["cohort"] in ("glas", "dpath"))
    assert not any("mmbu_source_risk" in r for r in recs if r["cohort"] not in ("glas", "dpath"))   # pannuke_1: no glob
    kinds = Counter(r["record_kind"] for r in recs)
    assert kinds["mask"] == len(want) and kinds["count"] > 0 and kinds["boxes"] > 0
    for r in recs:
        lab = labs[r["patch_index"]]
        if r["record_kind"] == "mask":
            lm = np.asarray(Image.open(r["mask"]))
            assert lm.shape == (256, 256) and set(np.unique(lm)) <= {0, 1, 2, 3, 5, 6, 255}
            assert (lm[200, 200] == 255)                                    # the 5-px speck is ignored
            assert "plasma" not in r["mask_labels"] and r["mask_values"]["1"] == "neutrophil"
        elif r["record_kind"] == "count":
            c = NATIVES.index(r["count_label"]) + 1
            assert r["count"] == _counts(lab)[c - 1] and 1 <= r["count"] <= 10 and r["boxes"] == []
            assert Image.open(r["image"]).size == (224, 224)
        else:
            assert 1 <= len(r["boxes"]) <= 10 and r["detection_ok"] and set(r["box_labels"]) == set(r["labels"])
            x, y, w, h = r["window"]
            assert Image.open(r["image"]).size == (w, h) and r["size"] == [w, h]
            assert "eosinophil" not in r["labels"] or not (y < 9 and x < 135 and x + w > 121)   # border-cut nucleus
    assert len({r["relpath"] for r in recs}) == len(recs)
    again = list(iter_dataset(e, raw, tmp_path / "w2", Counter(), source="raw"))
    assert [(r["relpath"], r["boxes"], r["count"]) for r in again] == [(r["relpath"], r["boxes"], r["count"]) for r in recs]


def test_official_test_cohort_is_skipped_unread(tmp_path, lists):
    raw, names, _ = _release(tmp_path, extra_names=["tcga_1-0000"])
    e = _entry(lists, names)
    e["adapter_args"]["release_check"]["patches"] = len(names)
    e["adapter_args"]["release_check"]["sources"]["tcga"] = 1
    e["adapter_args"]["release_check"]["patches_per_cohort"]["tcga"] = 1
    st = Counter()
    recs = list(iter_dataset(e, raw, tmp_path / "w", st, source="raw"))
    assert st["skipped_split:test"] == 1 and not any(r["patch"].startswith("tcga") for r in recs)


@pytest.mark.parametrize("breakage", ["sha", "holdout", "verdict", "cohorts", "class_map", "split_pin", "release_check",
                                      "exclude_source", "max_count", "provenance_cover", "risk_override"])
def test_guards(tmp_path, lists, breakage):
    raw, names, _ = _release(tmp_path)
    e = _entry(lists, names)
    a = e["adapter_args"]
    if breakage == "sha":
        a["pannuke_provenance_sha256"] = "0" * 64
    elif breakage == "holdout":
        a["holdout_frac"] = 0.08
    elif breakage == "verdict":
        a["pannuke_keep_verdicts"] = ["fold1_train_only", "exclude:unknown_cell"]
    elif breakage == "cohorts":
        del a["cohorts"]["glas"]
    elif breakage == "class_map":
        a["class_map"] = {**a["class_map"], "1": "epithelial", "2": "neutrophil"}
    elif breakage == "split_pin":
        a["split_valid_sources"] = a["split_valid_sources"][1:]
    elif breakage == "release_check":
        a["release_check"]["sources"]["dpath"] = 6
    elif breakage == "exclude_source":
        a["exclude_sources"] = ["glas_99"]
    elif breakage == "max_count":
        a["box_windows"] = {"max_count": 12}
    elif breakage == "provenance_cover":
        a["pannuke_cohorts"] = ["pannuke"]
    elif breakage == "risk_override":            # a record-level tag the shard samples would never carry
        a["source_risk_overrides"] = {"dpath_*": "nc_hidden_only"}
    with pytest.raises(AdapterError):
        list(iter_dataset(e, raw, tmp_path / "w", Counter(), source="raw"))


def test_counts_table_must_agree_with_the_labels(tmp_path, lists):
    raw, names, _ = _release(tmp_path, break_counts=True)
    e = _entry(lists, names)
    e["adapter_args"]["cohorts"]["consep"] = "keep"
    e["adapter_args"]["pannuke_keep_verdicts"] = ["fold1_train_only"]
    with pytest.raises(AdapterError, match="counts.csv"):
        list(iter_dataset(e, raw, tmp_path / "w", Counter(), source="raw"))


def test_mixed_class_instance_raises():
    inst = np.zeros((256, 256), np.uint16)
    cls = np.zeros((256, 256), np.uint16)
    inst[10:20, 10:20] = 1
    cls[10:20, 10:15], cls[10:20, 15:20] = 2, 3
    with pytest.raises(AdapterError, match="class values"):
        m.instances(inst, cls)
    cls[10:20, 10:20] = 0
    with pytest.raises(AdapterError, match="disagree"):
        m.instances(inst, cls)


def test_reference_dedup_drops_whole_regions_and_samples_carry_the_risk_tag(tmp_path, lists, monkeypatch):
    """Nothing bypasses the reference dedup (docs/compliance.md section 4): the committed entry runs the standard check
    (no dedup / candidate_variants key, role train), build_shards hashes every record image, and a hit on ONE box window
    drops every record of its source region (mask patch, count crop, windows). Every shard sample and the manifest carry
    the entry's mmbu_source_risk, confirmed_source (benchmark source: registry notes, finding 4)."""
    from data_engine.build_shards import MixConfig, build_dataset
    from data_engine.decontam.hashing import hash_image
    from data_engine.decontam.index import Deduper, RefIndex, candidate_variants
    from data_engine.harness_view import ViewConfig
    monkeypatch.setenv("MMBU_COMPACT_ROOT", str(tmp_path / "compact"))          # never the real cache
    real = yaml.safe_load((REPO / "data_engine/registry/datasets/lizard.yaml").read_text())
    assert candidate_variants(real) is None and real.get("role", "train") == "train"
    raw, names, _ = _release(tmp_path)
    e = copy.deepcopy(real)
    e.pop("training_hold", None)        # a held entry is refused (checked below)
    e.pop("training_exclude", None)     # the crop check's region drops (their own test) would hit these synthetic names
    e["adapter_args"] = {**_entry(lists, names)["adapter_args"],
                         "source_risk_overrides": dict(real["adapter_args"]["source_risk_overrides"])}
    recs = [r for r in iter_dataset(e, raw, tmp_path / "w0", Counter(), source="raw") if r["official_split"] == "train"]
    assert recs and all(r["mmbu_source_risk"] == real["mmbu_source_risk"] == "confirmed_source" for r in recs)
    hit = next(r for r in recs if r["record_kind"] == "boxes" and r["cohort"] == "dpath")
    region = [r for r in recs if r["group"] == hit["group"]]
    assert {r["record_kind"] for r in region} >= {"mask", "boxes"} and len({r["image"] for r in region}) > 1
    with Image.open(hit["image"]) as im:
        index = RefIndex.from_rows([("bench", "r0", v, p, d, lh) for v, p, d, lh in hash_image(im, reference=True)])
    cfg = MixConfig(per_class={"grounded_mask": 20, "detection": 20, "grounded_box": 20, "counting": 20}, workers=1)
    hold = real.get("training_hold") or {"since": "2026-12-01", "reason": "a pending check"}
    with pytest.raises(SystemExit, match="training_hold"):      # a training_hold keeps the entry out of every shard build
        build_dataset({**e, "training_hold": hold}, raw, tmp_path / "held", cfg, Deduper(index), ViewConfig(),
                      reference_sets=["bench"])
    man = build_dataset(e, raw, tmp_path / "out", cfg, Deduper(index), ViewConfig(), reference_sets=["bench"])
    rows = [json.loads(line) for p in sorted((tmp_path / "out" / "shards" / "lizard").glob("part-*.jsonl"))
            for line in p.read_text().splitlines()]
    assert man["records_adapted_train"] == len(recs) and man["records_after_dedup"] == len(recs) - len(region)
    assert man["dedup"]["groups_dropped"] == 1 and man["mmbu_source_risk"] == "confirmed_source"
    groups = {r["source"]["group"] for r in rows}
    assert rows and hit["group"] not in groups and len(groups) > 1
    assert all(r["mmbu_source_risk"] == "confirmed_source" for r in rows)


# ---- the committed registry entry, provenance list and fetch config ---------------------------------------------
def test_registry_entry_agrees_with_the_module():
    e = yaml.safe_load((REPO / "data_engine/registry/datasets/lizard.yaml").read_text())
    a = e["adapter_args"]
    assert e["adapter"] == "custom" and e["source"]["download_group"] == "lizard"
    assert [lab["native"] for lab in e["labels"]] == NATIVES == [a["class_map"][str(i)] for i in range(1, 7)]
    assert [t["type"] for t in e["tasks"]] == ["grounded_mask", "detection", "grounded_box", "counting"]
    assert a["cohorts"] == {"consep": "exclude", "crag": "exclude", "dpath": "keep", "glas": "exclude", "pannuke": "exclude"}
    assert "glas_39" in a["exclude_sources"] and a["holdout_frac"] == 0 and a["pannuke_keep_verdicts"] == ["fold1_train_only"]
    assert a["box_windows"]["max_count"] <= 10 and a["count_max"] <= 10 and a["min_area"] >= 1
    assert a["release_check"]["sources"] == REAL_SOURCES and sum(a["release_check"]["patches_per_cohort"].values()) == 4981
    # every cohort is a never-train benchmark source (notes, finding 4): the entry and every record are confirmed_source
    assert e["mmbu_source_risk"] == "confirmed_source"
    assert a["source_risk_overrides"] == {f"{c}_*": "confirmed_source" for c in m.KNOWN_COHORTS}
    nh = e["license"]["needs_human"]
    assert all(s in nh for s in ("GMAI-MMBench", "OmniMedVQA", "CHOOSE BEFORE STAMPING", "training_hold"))
    # needs_human (3) option (b), approved by the user (docs/compliance.md section 4, 2026-12-01): the crop-tolerant check
    # against the benchmark's VAL and TEST images has run, its matching regions are dropped through training_exclude
    # (build_shards.apply_exclusions; test_crop_check_drop_list_is_complete_and_drops_whole_regions), and the training_hold
    # that kept the entry out of every shard build until then is lifted
    assert "training_hold" not in e
    te = e["training_exclude"]
    assert te["ids_file"] == C.DROP_LIST.name == "lizard_crop_drop.json" and te["pattern"] == C.TRAINING_EXCLUDE_PATTERN
    assert te["since"] == "2026-12-01" and "crop-tolerant" in te["reason"] and "section 4" in te["reason"]
    assert a["group_links"] == [["glas_10", "glas_53"]]
    assert not str(a["status"]).startswith(("PENDING", "PROPOSED"))
    manual = [d for d in e["source"]["download"] if d["method"] == "manual"]
    assert [(d["filename"], d["bytes"]) for d in manual] == [("CoNIC Challenge Train-20261130T054819Z-1-001.zip", 20311500),
                                                             ("CoNIC Challenge Train-20261130T054819Z-1-002.zip", 815189880)]
    assert all(len(d["sha256"]) == 64 and "drive.google" not in d["ref"] for d in manual)
    fc = yaml.safe_load((REPO / "data_engine/fetch_config.yaml").read_text())["lizard"]["extract"]
    assert fc["manual_reviewed"] is True and "*test*" in fc["exclude"] and "*/val*" in fc["exclude"]


def test_crop_check_drop_list_is_complete_and_drops_whole_regions():
    """The committed drop list (lizard_crop_check apply after the builder's crop-match runs of 2026-12-01) holds one
    complete result per reference set of the approved check (every image read and processed) for the query file of the
    69 kept dpath regions; its ids are exactly the regions at or above the cutoff, the registry records the counts, and
    build_shards drops exactly the record groups (whole source regions) it names."""
    from data_engine import build_shards as BS
    from data_engine.decontam import crop_match as cm
    e = yaml.safe_load((REPO / "data_engine/registry/datasets/lizard.yaml").read_text())
    doc = json.loads(C.DROP_LIST.read_text())
    assert list(doc["per_set"]) == list(C.REQUIRED_SETS)
    assert all(v["images"] > 0 and v["unreadable"] == 0 for v in doc["per_set"].values())
    regions = [f"dpath_{k}" for k in range(1, 70)]           # the kept cohort: dpath (exclude_sources holds no dpath)
    assert e["adapter_args"]["cohorts"]["dpath"] == "keep" and not any(s.startswith("dpath_") for s in
                                                                       e["adapter_args"]["exclude_sources"])
    assert doc["regions_checked"] == len(regions) == e["adapter_args"]["release_check"]["sources"]["dpath"]
    assert list(doc["best_score"]) == regions and doc["cutoff"] == cm.MIN_INLIERS
    assert doc["ids"] == [n for n in regions if doc["best_score"][n] >= doc["cutoff"]]
    assert doc["pattern"] == C.TRAINING_EXCLUDE_PATTERN == e["training_exclude"]["pattern"]
    # the registry records the run: the query file, the regions matched, every image read
    assert doc["query_sha256"] in e["notes"] and f"{len(doc['ids'])} of the 69" in e["notes"]
    assert all(f"{v['images']:,} images" in e["notes"] for v in doc["per_set"].values()) and "unreadable 0" in e["notes"]
    recs = [{"group": g, "relpath": f"{g}-0003_16_32_96_96.jpg", "image_source": f"CoNIC Challenge Train/{g}-0003"}
            for g in regions]
    stats = Counter()
    kept = BS.apply_exclusions(e, recs, stats)
    assert [r["group"] for r in kept] == [g for g in regions if g not in doc["ids"]]
    assert stats["training_exclude:lizard_crop_drop.json:groups"] == len(doc["ids"])


def test_ledger_row_tracks_the_registry_entry():
    """The row is generated from the YAML and decided only by a human (pending until the user stamps it with
    tools/stamp_ledger_rows.py): every generated column (licence fields, terms_hash, mmbu_source_risk, needs_human, ...)
    must equal the YAML's whatever the decision columns say; no stamp date or author is pinned here."""
    from data_engine.registry.ledger import load_ledger, row_for
    e = yaml.safe_load((REPO / "data_engine/registry/datasets/lizard.yaml").read_text())
    row, want = load_ledger()["lizard"], row_for(e)
    generated = [c for c in want if c not in ("status", "approved_by", "approved_date", "notes")]
    assert {c: row[c] for c in generated} == {c: str(want[c]) for c in generated}
    assert row["tier"] == "B" and row["license_terms"].startswith("CC BY-NC-SA 4.0") and row["commercial_ok"] == "False"
    assert row["mmbu_source_risk"] == "confirmed_source"
    assert row["status"] in ("pending", "approved")
    if row["status"] == "pending":
        assert row["approved_by"] == "" and row["approved_date"] == ""
    else:
        assert row["approved_by"] and row["approved_date"]


def test_pannuke_provenance_list_is_consistent():
    e = yaml.safe_load((REPO / "data_engine/registry/datasets/lizard.yaml").read_text())
    a = e["adapter_args"]
    path = REPO / "data_engine/fetch_lists" / a["pannuke_provenance"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == a["pannuke_provenance_sha256"]
    doc = json.loads(path.read_text())
    patches = doc["patches"]
    assert Counter(n.split("_")[0] for n in patches) == {"consep": 64, "pannuke": 112}
    for name, p in patches.items():
        v = p["verdict"]
        assert v in m.PANNUKE_VERDICTS
        assert (p["unknown_cells"] > 0) == (v == "exclude:unknown_cell")
        if v != "exclude:unknown_cell":
            assert (2 in p["folds"]) == v.startswith(("fold1_fold2", "fold2_only"))
        if v in ("fold1_with_pannuke_colon_holdout", "fold1_train_only"):    # Fold 2 verdicts take precedence
            assert p["folds"] == [1] and bool(p["pannuke_colon_holdout_images"]) == (v == "fold1_with_pannuke_colon_holdout")
    assert Counter(p["verdict"] for p in patches.values())["fold1_train_only"] == 2
    unmatched = [r for r, v in doc["regions"].items() if v["matched_cells"] == 0]
    assert sorted(unmatched) == sorted(f"pannuke_{k}" for k in (4, 7, 10, 12, 15, 16, 22))
