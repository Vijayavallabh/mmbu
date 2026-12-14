"""SPIDER (spider_histai_skin / _colorectal / _thorax / _breast): the registry entries against the public cards (class
tables, Table 1 counts, the pinned parts), the fetch_config tar_stream groups and the ledger rows; the keep-list builder
(schema proposal, strict normalization, count checks, train-only capped round-robin selection, the test-patch refusal,
the three slide_rule values for slides in both splits with their list-level refusals) and the adapter (keep list tied to
the streamed members and to the entry's slide_rule, central and 3 x 3 box records in the slide group, the pixel seam
check of the grid order) on synthetic releases. The user's ruling of 2026-12-14 04:37 CET ('1 A') sets slide_rule
train_only_slides in all four entries. The real-release tests at the end run per organ once its keep list, stream and
compact cache exist (numbers only: no image is viewed)."""
import copy
import hashlib
import inspect
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine import download as DL
from data_engine.adapters.core import AdapterError, compact_config_hash, compact_root, iter_dataset
from data_engine.adapters.custom import spider_histai as A
from data_engine.fetch_lists import spider_histai_lists as S
from data_engine.fetchers import lfs_blob_oid, load_config
from data_engine.guard import ComplianceError
from data_engine.registry.ledger import DATASETS, load_ledger, terms_hash

ORGANS = ("skin", "colorectal", "thorax", "breast")
E = {o: yaml.safe_load((DATASETS / f"spider_histai_{o}.yaml").read_text()) for o in ORGANS}
NCLS = {"skin": 24, "colorectal": 13, "thorax": 14, "breast": 18}
NPARTS = {"skin": 48, "colorectal": 17, "thorax": 11, "breast": 17}
# the releases' slide ids (member reviews of 2026-12-13); the paper's Table 1 says 3,784 for skin and 921 for breast, and
# the user's ruling of 2026-12-14 04:37 CET accepts the releases' counts (every sample and class count matched)
SLIDES = {"skin": 3780, "colorectal": 1719, "thorax": 411, "breast": 875}


# ---- registry, fetch_config, ledger -----------------------------------------------------------------------------------
@pytest.mark.parametrize("o", ORGANS)
def test_entry_matches_the_public_metadata(o):
    e = E[o]
    exp = e["adapter_args"]["expected"]
    natives = [lab["native"] for lab in e["labels"]]
    assert natives == list(exp["classes"]) and len(natives) == NCLS[o]
    assert sum(exp["classes"].values()) == exp["samples"] == exp["train"] + exp["test"]
    assert e["license"]["tier"] == "B" and e["mmbu_source_risk"] == "nc_hidden_only" and e["split"]["use"] == ["train"]
    assert [t["type"] for t in e["tasks"]] == ["ungrounded_classification", "grounded_box"]
    schema = e["adapter_args"]["schema"]                                   # null until the member review confirms it
    assert schema is None or {"class", "slide", "split", "central", "context", "context_layout"} <= set(schema)
    assert set(e["adapter_args"]["views"]) <= set(A.VIEWS)
    assert e["adapter_args"]["module"] == "data_engine.adapters.custom.spider_histai"
    (ref,) = e["source"]["download"]
    assert ref["method"] == "hf" and ref["ref"] == f"histai/SPIDER-{o}" and re.fullmatch(r"[0-9a-f]{40}", ref["revision"])
    parts = ref["parts"]
    assert [p["filename"] for p in parts] == [f"spider-{o}.tar.{k:02d}" for k in range(NPARTS[o])]
    assert all(p["bytes"] == 5 << 30 for p in parts[:-1]) and 0 < parts[-1]["bytes"] <= 5 << 30
    assert all(re.fullmatch(r"[0-9a-f]{40}", p["git_oid"]) for p in parts)
    assert len({p["git_oid"] for p in parts}) == len(parts)
    assert round(sum(p["bytes"] for p in parts) / 1e9, 3) == ref["size_gb"]
    for lab in e["labels"]:
        assert lab["provenance"].startswith(f"https://huggingface.co/datasets/histai/SPIDER-{o} README.md @ ")
        assert S.class_key(lab["native"]) == S.class_key(lab["target"])  # skin keeps 'Mercel' (user, 2026-12-13)
    # the user's ruling (chat, 2026-12-14 04:37 CET, '1 A'): option A in all four entries, and the releases' slide counts
    assert e["adapter_args"]["slide_rule"] == S.slide_rule_of(e["adapter_args"]) == "train_only_slides"
    assert exp["slides"] == SLIDES[o]
    if schema is not None:                                                  # the release's folder, read 2026-12-13
        assert schema["path_prefix"] == f"SPIDER-{o}/images/" and schema["context_layout"] == "dict_row_col"


def test_groups_are_distinct_and_stream_only():
    cfg = load_config()
    assert len({E[o]["source"]["download_group"] for o in ORGANS}) == 4
    for o in ORGANS:
        g = E[o]["source"]["download_group"]
        hcfg = cfg[g]["hf"]
        assert set(hcfg) == {"tar_stream"}                             # no snapshot, allow list or range route
        assert hcfg["tar_stream"]["keep_from"] == E[o]["adapter_args"]["keep_from"]
        # the release's metadata.json in the archive's one top-level folder (tar headers read 2026-12-13: thorax's at
        # the head, breast's, colorectal's and skin's as the last member)
        assert hcfg["tar_stream"]["index_member"] == f"SPIDER-{o}/metadata.json"


def test_ledger_rows_and_the_download_gate(tmp_path):
    ledger = load_ledger()
    for o in ORGANS:
        row = ledger[E[o]["id"]]
        assert row["terms_hash"] == terms_hash(E[o]) and row["tier"] == "B"
        if row["status"] == "approved":                                    # stamped by the user (never by an agent)
            assert row["approved_by"] and row["approved_date"]
            continue
        assert row["status"] == "pending" and not row["approved_by"]
        with pytest.raises(ComplianceError, match="human must approve"):
            DL.download_dataset(E[o]["id"], tmp_path, ledger, {E[o]["id"]: E[o]}, dry_run=True)
    assert not any(tmp_path.iterdir())


# ---- synthetic release ------------------------------------------------------------------------------------------------
PX = 16
SCHEMA = {"samples": "items", "id": "uid", "class": "label", "slide": "slide_id", "split": "split",
          "split_values": {"train": "train", "test": "test"}, "central": "image", "context": "context",
          "context_layout": "row_major_25", "path_prefix": "images/"}


def slide_image(seed: int, tiles: int = 9) -> np.ndarray:
    """A smooth RGB field (low-frequency waves + a gradient): neighbouring tiles continue each other at the seams."""
    n = tiles * PX
    y, x = np.mgrid[0:n, 0:n].astype(np.float32)
    rng = np.random.default_rng(seed)
    out = np.zeros((n, n, 3), np.float32)
    for ch in range(3):
        for _ in range(4):
            fx, fy, ph = rng.uniform(0.01, 0.06), rng.uniform(0.01, 0.06), rng.uniform(0, 6.28)
            out[..., ch] += np.sin(fx * x + fy * y + ph)
        out[..., ch] += (x + 2 * y) / n
    out = (out - out.min()) / (out.max() - out.min()) * 255
    return out.astype(np.uint8)


def release(classes: dict[str, str], slides: dict[str, tuple[str, list[str]]], raw: Path | None = None):
    """metadata (row-major 5 x 5 context) for samples centred on every tile (r, c), 2 <= r, c <= 6, of 9 x 9-tile slides;
    slides = {slide: (split, [class string per sample])}. Writes the tiles when raw is given."""
    items = []
    for si, (slide, (split, labels)) in enumerate(sorted(slides.items())):
        img = slide_image(si)
        centres = [(r, c) for r in range(2, 7) for c in range(2, 7)][:len(labels)]
        for (r, c), lab in zip(centres, labels):
            grid = [f"{slide}/{r + dr}_{c + dc}.png" for dr in range(-2, 3) for dc in range(-2, 3)]
            items.append({"uid": f"{slide}-{r}-{c}", "label": lab, "slide_id": slide, "split": split,
                          "image": grid[12], "context": grid})
        if raw is not None:
            for r in range(9):
                for c in range(9):
                    p = raw / "images" / slide / f"{r}_{c}.png"
                    p.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(img[r * PX:(r + 1) * PX, c * PX:(c + 1) * PX]).save(p)
    return {"version": 1, "items": items}


def entry(o: str = "thorax", **over) -> dict:
    e = copy.deepcopy(E[o])
    e["adapter_args"].update({"schema": dict(SCHEMA), "patch_px": PX, "per_class_cap": 4, "seam_check_n": 20,
                              **over})
    return e


def slides_for(e, n_train=3, n_test=1, per_slide=5):
    natives = [lab["native"] for lab in e["labels"]][:3]
    sl = {}
    for k in range(n_train):
        sl[f"tr{k}"] = ("train", [natives[(k + j) % 3] for j in range(per_slide)])
    for k in range(n_test):
        sl[f"te{k}"] = ("test", [natives[j % 3] for j in range(per_slide)])
    return sl


def expected_of(meta, e):
    c = S.counts(S.normalize(meta, e["adapter_args"]["schema"], [lab["native"] for lab in e["labels"]]))
    return {"samples": c["samples"], "train": c["train"], "test": c["test"], "slides": c["slides"],
            "classes": c["classes"]}


def test_propose_finds_the_fields_and_layouts():
    e = entry()
    meta = release({}, slides_for(e))
    sch = S.propose(meta)
    assert (sch["samples"], sch["class"], sch["slide"], sch["split"], sch["central"], sch["context"]) == \
        ("items", "label", "slide_id", "split", "image", "context")
    assert sch["context_layout"] == "row_major_25" and sch["split_values"] == {"train": "train", "test": "test"}
    rows = [{**r, "context": [r["context"][k:k + 5] for k in range(0, 25, 5)]} for r in meta["items"]]
    assert S.propose(rows)["context_layout"] == "nested_5x5" and S.propose(rows)["samples"] is None
    rows24 = {r["uid"]: {**r, "context": r["context"][:12] + r["context"][13:]} for r in meta["items"]}
    sch24 = S.propose(rows24)
    assert sch24["samples"] == "<dict>" and sch24["context_layout"] == "row_major_24" and sch24["id"] == "uid"
    natives = [lab["native"] for lab in e["labels"]]
    a = S.normalize(meta, {**SCHEMA}, natives)
    b = S.normalize(rows24, {**sch24, "path_prefix": "images/"}, natives)
    assert [s["grid5"] for s in a] == [s["grid5"] for s in sorted(b, key=lambda s: [x["id"] for x in a].index(s["id"]))]


RELEASE_SCHEMA = {"samples": None, "id": None, "class": "class", "slide": "slide_id", "split": "split",
                  "split_values": {"train": "train", "test": "test"}, "central": "image_name", "context": "context_info",
                  "context_layout": "dict_row_col", "path_prefix": "images/"}


def spider_format(meta: dict, prefix: str = "images/") -> list[dict]:
    """The release's own layout (metadata.json of histai/SPIDER-thorax, read 2026-12-13; scripts/spider_dataset.py @
    git blob 271a2a0b): a list of {slide_id, image_name, context_info {'<row>_<col>': file name, the 24 cells around
    the centre}, class, split}, the file names relative to images/."""
    out = []
    for it in meta["items"]:
        grid = [n.removeprefix(prefix) for n in it["context"]]
        out.append({"slide_id": it["slide_id"], "image_name": grid[12],
                    "context_info": {f"{k // 5}_{k % 5}": grid[k] for k in range(25) if k != 12},
                    "class": it["label"], "split": it["split"]})
    return out


def test_the_release_layout_dict_row_col():
    """The release's reader pastes context_info['{i}_{j}'] at x = j, y = i (row i, column j of the 5 x 5 grid) and takes
    the centre from image_name; the records carry no sample id (the id is then the central member name)."""
    e = entry()
    natives = [lab["native"] for lab in e["labels"]]
    meta = release({}, slides_for(e))
    rel = spider_format(meta)
    sch = S.propose(rel)
    assert {k: sch[k] for k in RELEASE_SCHEMA if k not in ("split_values", "path_prefix")} == \
        {k: v for k, v in RELEASE_SCHEMA.items() if k not in ("split_values", "path_prefix")}
    a = S.normalize(meta, SCHEMA, natives)
    b = S.normalize(rel, RELEASE_SCHEMA, natives)
    assert [s["grid5"] for s in a] == [s["grid5"] for s in b] and [s["native"] for s in a] == [s["native"] for s in b]
    assert [s["id"] for s in b] == [s["central"] for s in b] and b[0]["central"].startswith("images/")
    gap = copy.deepcopy(rel)
    del gap[0]["context_info"]["0_0"]                                         # a cell the release does not have
    assert S.normalize(gap, RELEASE_SCHEMA, natives)[0]["grid5"][0][0] is None
    odd = copy.deepcopy(rel)
    odd[0]["context_info"]["5_0"] = "x.png"
    with pytest.raises(S.SchemaError, match="not '<row>_<col>' cells"):
        S.normalize(odd, RELEASE_SCHEMA, natives)
    centre = copy.deepcopy(rel)
    centre[0]["context_info"]["2_2"] = "other.png"
    with pytest.raises(S.SchemaError, match="grid centre"):
        S.normalize(centre, RELEASE_SCHEMA, natives)
    flat = copy.deepcopy(rel)
    flat[0]["context_info"] = list(flat[0]["context_info"].values())
    with pytest.raises(S.SchemaError, match="dict_row_col"):
        S.normalize(flat, RELEASE_SCHEMA, natives)
    e["adapter_args"]["schema"] = dict(RELEASE_SCHEMA)
    e["adapter_args"]["expected"] = expected_of(rel, e)
    doc = S.build(e, rel, "x" * 64)
    assert doc["kept"]["train"] == len(doc["samples"]) and all(s["grid3"][1][1] == s["central"] for s in doc["samples"])


def test_normalize_is_strict():
    e = entry()
    natives = [lab["native"] for lab in e["labels"]]
    meta = release({}, slides_for(e))
    s = S.normalize(meta, SCHEMA, natives)
    assert s[0]["central"].startswith("images/") and s[0]["grid5"][2][2] == s[0]["central"]
    meta2 = copy.deepcopy(meta)
    meta2["items"][0]["label"] = "BRONCHIAL  cartilage"                      # case and spacing folded
    assert S.normalize(meta2, SCHEMA, natives)[0]["native"] == "Bronchial cartilage"
    meta2["items"][1]["label"] = "Tumour of the elbow"
    with pytest.raises(S.SchemaError, match="not registered"):
        S.normalize(meta2, SCHEMA, natives)
    meta3 = copy.deepcopy(meta)
    meta3["items"][0]["split"] = "val"
    with pytest.raises(S.SchemaError, match="split value"):
        S.normalize(meta3, SCHEMA, natives)
    meta4 = copy.deepcopy(meta)
    meta4["items"][0]["context"][12] = "other.png"
    with pytest.raises(S.SchemaError, match="grid centre"):
        S.normalize(meta4, SCHEMA, natives)
    with pytest.raises(S.SchemaError, match="not set"):
        S.normalize(meta, {**SCHEMA, "slide": None}, natives)
    assert S.class_key("Kaposi’s sarcoma") == S.class_key("kaposi's  Sarcoma")


def test_select_keeps_train_only_capped_round_robin_over_slides():
    e = entry()
    natives = [lab["native"] for lab in e["labels"]]
    sl = {f"tr{k}": ("train", [natives[0]] * 5) for k in range(3)}
    sl["te0"] = ("test", [natives[0]] * 5)
    s = S.normalize(release({}, sl), SCHEMA, natives)
    kept = S.select(s, 4)
    assert len(kept) == 4 and all(x["split"] == "train" for x in kept)
    per_slide = Counter(x["slide"] for x in kept)
    assert sorted(per_slide.values()) == [1, 1, 2]                            # spread over all three slides
    assert S.select(s, 100) == S.select(s, 100) and len(S.select(s, 100)) == 15


def test_build_checks_counts_splits_and_test_patches(tmp_path):
    e = entry()
    meta = release({}, slides_for(e))
    e["adapter_args"]["expected"] = expected_of(meta, e)
    doc = S.build(e, meta, "x" * 64)
    assert doc["members"] == sorted(set(doc["members"])) and doc["sha256_of_names"] == DL.names_sha256(doc["members"])
    assert all(s["split"] == "train" for s in doc["samples"])
    assert not set(doc["members"]) & S.test_names(S.normalize(meta, SCHEMA, [lab["native"] for lab in e["labels"]]))
    for s in doc["samples"]:
        assert s["grid3"][1][1] == s["central"] and all(n in doc["members"] for row in s["grid3"] for n in row)
    bad = copy.deepcopy(e)
    bad["adapter_args"]["expected"]["train"] += 1
    with pytest.raises(ValueError, match="train: index"):
        S.build(bad, meta)
    mixed = copy.deepcopy(meta)
    for it in mixed["items"]:
        if it["slide_id"] == "te0":
            it["slide_id"] = "tr0"                                          # a slide in both splits
    e2 = copy.deepcopy(e)
    e2["adapter_args"].pop("slide_rule")                                    # absent = 'refuse' (the stamp line)
    e2["adapter_args"]["expected"] = expected_of(mixed, e2)
    with pytest.raises(ValueError, match="both splits"):
        S.build(e2, mixed)
    e2["adapter_args"]["slide_rule"] = "train_only_slides"                  # option A: tr0 now holds a test sample
    assert "tr0" not in {s["slide"] for s in S.build(e2, mixed)["samples"]}
    leak = copy.deepcopy(meta)
    te = next(it for it in leak["items"] if it["split"] == "test")
    te["context"][0] = doc["samples"][0]["grid3"][0][0].removeprefix("images/")   # a kept neighbour named by a test sample
    with pytest.raises(ValueError, match="test-sample patches"):
        S.build(e, leak)


# ---- slide_rule: the user's ruling on slides in both splits (never set in a registry entry by an agent) --------------
def release_mixed(slides: dict[str, list[tuple[str, str]]]) -> dict:
    """As release(), but every sample carries its own split: slides = {slide: [(split, class string), ...]}, centred on
    the tiles (r, c), 2 <= r, c <= 6, of a 9 x 9-tile slide in row-major order, so the train and test samples of one
    slide share patches where their grids overlap (as on the release's mixed slides)."""
    items = []
    for slide, specs in sorted(slides.items()):
        centres = [(r, c) for r in range(2, 7) for c in range(2, 7)]
        for (r, c), (split, lab) in zip(centres, specs):
            grid = [f"{slide}/{r + dr}_{c + dc}.png" for dr in range(-2, 3) for dc in range(-2, 3)]
            items.append({"uid": f"{slide}-{r}-{c}", "label": lab, "slide_id": slide, "split": split,
                          "image": grid[12], "context": grid})
    return {"version": 1, "items": items}


def mixed_case(rule=None, cap=100):
    """'pure': a train-only slide (5 train samples of class 0); 'mx': one test sample of class 1 at tile (2, 2) and 24
    train samples of class 0 around it (a slide split by class, as most of the release's mixed slides); 'mx2': a train
    sample of class 0 at (2, 2), 11 train samples of class 2 and a test sample of class 0, the SAME class, at (4, 4),
    whose 5 x 5 grid (rows and columns 2-6) overlaps every train sample's 3 x 3 there; 'te': a test-only slide. A train
    sample (r, c) on 'mx' has a 3 x 3 clear of the test sample's 5 x 5 (rows and columns 0-4) iff r == 6 or c == 6: 9
    samples. rule None: no slide_rule key at all (the registry entry's own rule removed), i.e. the default 'refuse'."""
    e = entry(per_class_cap=cap)
    e["adapter_args"].pop("slide_rule", None)
    if rule is not None:
        e["adapter_args"]["slide_rule"] = rule
    n0, n1, n2 = [lab["native"] for lab in e["labels"]][:3]
    meta = release_mixed({"pure": [("train", n0)] * 5,
                          "mx": [("test", n1)] + [("train", n0)] * 24,
                          "mx2": [("train", n0)] + [("train", n2)] * 11 + [("test", n0)],
                          "te": [("test", n2)] * 3})
    e["adapter_args"]["expected"] = expected_of(meta, e)
    return e, meta, S.normalize(meta, SCHEMA, [lab["native"] for lab in e["labels"]])


MX_CLEAR = sorted(f"images/mx/{r}_{c}.png" for r in range(2, 7) for c in range(2, 7) if 6 in (r, c))


def test_slide_rule_values():
    assert S.SLIDE_RULES == ("refuse", "train_only_slides", "no_test_grid_patch")
    assert S.slide_rule_of({}) == S.slide_rule_of({"slide_rule": None}) == "refuse"
    for rule in S.SLIDE_RULES:
        assert S.slide_rule_of({"slide_rule": rule}) == rule
    for bad in ("A", "B", "", "train_only", True, 0):
        with pytest.raises(ValueError, match="slide_rule must be one of"):
            S.slide_rule_of({"slide_rule": bad})
    e, meta, _ = mixed_case("A")
    with pytest.raises(ValueError, match="slide_rule must be one of"):
        S.build(e, meta)


def test_check_refuses_a_slide_in_both_splits_by_default():
    """check()'s slide_rule defaults to 'refuse' (pinned): a caller that names no rule gets the mixed-slide refusal, and
    only an explicit rule lets check() leave such slides to eligible()."""
    assert inspect.signature(S.check).parameters["slide_rule"].default == "refuse"
    e, _, samples = mixed_case()
    exp = e["adapter_args"]["expected"]
    assert S.check(samples, exp) == ["2 slides are in both splits, e.g. ['mx', 'mx2'] (slide_rule 'refuse')"]
    assert S.check(samples, exp, "refuse") == S.check(samples, exp)
    assert S.check(samples, exp, "train_only_slides") == [] == S.check(samples, exp, "no_test_grid_patch")


@pytest.mark.parametrize("rule", [None, "refuse"])
def test_refuse_is_the_default_and_refuses_a_slide_in_both_splits(rule):
    e, meta, samples = mixed_case(rule)
    with pytest.raises(ValueError, match=r"2 slides are in both splits, e.g. \['mx', 'mx2'\] \(slide_rule 'refuse'\)"):
        S.build(e, meta)
    assert sorted(S.eligible(samples, "refuse"), key=lambda s: s["id"]) == \
        sorted((s for s in samples if s["split"] == "train"), key=lambda s: s["id"])


def test_split_summary_counts_the_mixed_slides():
    _, _, samples = mixed_case()
    assert S.split_summary(samples) == {
        "train": 3, "test": 3, "both": 2, "train_only": 1, "test_only": 1, "both_with_disjoint_classes": 1,
        "train_samples_on_both": 24 + 12, "test_samples_on_both": 2, "slide_class_pairs_in_both": 1,
        "train_samples_in_those_pairs": 1}


def test_train_only_slides_keeps_slides_without_a_test_sample():
    e, meta, samples = mixed_case("train_only_slides")
    assert {s["slide"] for s in S.eligible(samples, "train_only_slides")} == {"pure"}
    doc = S.build(e, meta, "x" * 64)
    assert doc["slide_rule"] == "train_only_slides" and doc["split_slides"] == S.split_summary(samples)
    assert doc["eligible"]["train"] == doc["kept"]["train"] == len(doc["samples"]) == 5
    assert {s["slide"] for s in doc["samples"]} == {"pure"} and {s["split"] for s in doc["samples"]} == {"train"}
    assert not set(doc["members"]) & S.test_names(samples) and not S.list_problems(doc, samples, "train_only_slides")
    assert doc["counts"] == S.counts(samples)                               # the index counts, test samples included


def test_no_test_grid_patch_keeps_clear_samples_on_mixed_slides():
    e, meta, samples = mixed_case("no_test_grid_patch")
    doc = S.build(e, meta, "x" * 64)
    assert doc["slide_rule"] == "no_test_grid_patch"
    by_slide = defaultdict(list)
    for s in doc["samples"]:
        by_slide[s["slide"]].append(s["central"])
    assert sorted(by_slide["pure"]) == sorted(f"images/pure/2_{c}.png" for c in range(2, 7))
    assert sorted(by_slide["mx"]) == MX_CLEAR                               # the 9 train samples clear of the test grid
    # mx2: the test sample at (4, 4) covers rows and columns 2-6, so every train sample there touches it
    assert "mx2" not in by_slide and doc["eligible"]["train"] == 5 + 9
    assert not set(doc["members"]) & S.test_names(samples) and not S.list_problems(doc, samples, "no_test_grid_patch")
    tn = S.test_names(samples)
    assert all(not any(n in tn for row in s["grid3"] for n in row) for s in doc["samples"])


def test_options_report_gives_each_rule_in_memory(tmp_path):
    _, _, samples = mixed_case()
    rep = S.options_report(samples, 4)
    n0 = sorted({s["native"] for s in samples if s["slide"] == "pure"})[0]
    assert rep["slides"] == S.split_summary(samples) and rep["per_class_cap"] == 4
    assert rep["refuse"]["eligible_total"] == 5 + 24 + 12 and rep["refuse"]["members_in_test_grids"] > 0
    a, b = rep["train_only_slides"], rep["no_test_grid_patch"]
    assert a["eligible_total"] == 5 and a["kept"][n0] == 4 and a["kept_slides"][n0] == 1
    assert a["fewest_slides"]["slides"] == 0 and a["kept_on_slides_with_test"] == 0  # classes 1 and 2: none left
    assert b["eligible_total"] == 14 and b["kept"][n0] == 4 and b["kept_slides"][n0] == 2   # round-robin: pure and mx
    assert a["members_in_test_grids"] == b["members_in_test_grids"] == 0 and b["kept_on_slides_with_test"] == 2
    assert a["classes_below_cap"] == {k: v for k, v in a["kept"].items() if v < 4}


@pytest.mark.parametrize("rule,why", [("refuse", "listed slides have a test sample"),
                                      ("train_only_slides", "listed slides have a test sample"),
                                      ("no_test_grid_patch", "listed members are test-sample patches")])
def test_a_selection_that_breaks_the_rule_is_refused_on_the_list(rule, why, monkeypatch):
    """Mutants: a builder whose selection ignores the rule (and, for 'refuse', whose index check forgets the slide
    refusal) must still be stopped by the list-level refusals on the list it built."""
    e, meta, _ = mixed_case(rule)
    monkeypatch.setattr(S, "eligible", lambda samples, r: [s for s in samples if s["split"] == "train"])
    if rule == "refuse":
        monkeypatch.setattr(S, "check", lambda samples, expected, slide_rule="refuse": [])
    with pytest.raises(ValueError, match=why):
        S.build(e, meta)


def test_list_problems_on_hand_broken_lists():
    """Mutants of a written list: each breach of a rule is named by list_problems (and build() raises on any)."""
    e, meta, samples = mixed_case("train_only_slides")
    good = S.build(e, meta)
    by_id = {s["id"]: s for s in samples}

    def add(doc, sid):
        doc = copy.deepcopy(doc)
        s = by_id[sid]
        doc["samples"].append({"id": s["id"], "native": s["native"], "slide": s["slide"], "split": s["split"],
                               "central": s["central"], "grid3": S.grid3(s)})
        doc["members"] = sorted(set(doc["members"]) | {n for row in S.grid3(s) for n in row if n})
        return doc
    far = add(good, "mx-6-6")                    # a train sample on a slide with a test sample, its 3 x 3 clear
    assert S.list_problems(far, samples, "train_only_slides") == \
        ["1 listed slides have a test sample, e.g. ['mx'] (slide_rule 'train_only_slides')"]
    assert S.list_problems(far, samples, "refuse") and not S.list_problems(far, samples, "no_test_grid_patch")
    near = add(good, "mx-2-3")                   # its 3 x 3 holds patches of the test sample's 5 x 5 grid
    probs = S.list_problems(near, samples, "no_test_grid_patch")
    assert any("listed members are test-sample patches" in p for p in probs)
    test_sample = add(good, "mx-2-2")
    assert any("non-train samples" in p for p in S.list_problems(test_sample, samples, "no_test_grid_patch"))
    hidden = copy.deepcopy(near)                  # the test patch only in a listed grid, dropped from the members
    hidden["members"] = [m for m in hidden["members"] if m not in S.test_names(samples)]
    probs = S.list_problems(hidden, samples, "no_test_grid_patch")
    assert any("test-sample patches" in p for p in probs) and any("not exactly" in p for p in probs)
    short = copy.deepcopy(good)
    short["members"] = short["members"][1:]
    assert S.list_problems(short, samples, "train_only_slides") == \
        ["the members are not exactly the listed samples' 3 x 3 patches"]


def test_cli_options_prints_and_writes_nothing(tmp_path, monkeypatch, capsys):
    e, meta, _ = mixed_case()
    group = e["source"]["download_group"]
    index = tmp_path / group / "_index" / load_config()[group]["hf"]["tar_stream"]["index_member"]
    index.parent.mkdir(parents=True)
    index.write_text(json.dumps(meta))
    monkeypatch.setattr("data_engine.registry.ledger.load_entries", lambda: {e["id"]: e})
    before = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*"))
    assert S.main(["options", e["id"], "--raw-root", str(tmp_path)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["slide_rule_set"] == "refuse" and set(S.SLIDE_RULES) <= set(out)
    assert out["index_check"]["refuse"] and out["index_check"]["train_only_slides"] == [] == \
        out["index_check"]["no_test_grid_patch"]
    assert out["train_only_slides"]["eligible_total"] == 5 and out["no_test_grid_patch"]["eligible_total"] == 14
    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*")) == before   # no keep.json
    assert S.main(["keep", e["id"], "--raw-root", str(tmp_path)]) == 1                         # 'refuse' refuses
    assert not (tmp_path / group / "_fetch").exists()
    e["adapter_args"]["slide_rule"] = "train_only_slides"
    assert S.main(["keep", e["id"], "--raw-root", str(tmp_path)]) == 0
    doc = json.loads((tmp_path / group / "_fetch" / "keep.json").read_text())
    assert doc["slide_rule"] == "train_only_slides" and doc["eligible"]["train"] == 5
    assert DL.load_keep_list(tmp_path / group / "_fetch" / "keep.json")[1] == doc["sha256_of_names"]
    e["adapter_args"]["slide_rule"] = "B"
    assert S.main(["options", e["id"], "--raw-root", str(tmp_path)]) == 1


@pytest.mark.parametrize("o", ORGANS)
def test_needs_human_2_states_what_the_builder_reads_of_the_test_records(o):
    """Prestamp fix of 2026-12-07 (verifier of 2026-12-06): the builder reads more of a test record than its patch names
    (class string, split value, slide id, sample id), counts the test samples against adapter_args.expected and records
    aggregate counts and the observed class strings in keep.json; needs_human (2) says so, and the behaviour below holds."""
    nh = " ".join(E[o]["license"]["needs_human"].split())
    two = nh.split("(2) Split: ", 1)[1].split("(3) Storage", 1)[0]
    assert "only their patch names are used" not in two and "for that refusal check" not in two
    assert all(s in two for s in (
        f"raw/spider_histai_{o}/_index/", "data_engine/fetch_lists/spider_histai_lists.py",
        "reads each test record as it reads a train record: the class string (an unregistered one stops it), the split "
        "value, the slide id, the sample id and the patch names", "against adapter_args.expected",
        "records in keep.json the aggregate counts (test samples included) and the observed class strings",
        "no test record enters the list's samples or members"))
    e = entry(o)
    natives = [lab["native"] for lab in e["labels"]]
    sl = {"tr0": ("train", [natives[0]] * 3), "te0": ("test", [natives[0], natives[1], natives[1]])}
    meta = release({}, sl)
    e["adapter_args"]["expected"] = expected_of(meta, e)
    doc = S.build(e, meta, "x" * 64)
    assert doc["counts"]["test"] == 3 and doc["counts"]["classes"] == {natives[0]: 4, natives[1]: 2}
    assert doc["class_strings"] == {natives[0]: natives[0], natives[1]: natives[1]}   # natives[1] occurs in test only
    assert {s["split"] for s in doc["samples"]} == {"train"} and not any("te0" in m for m in doc["members"])
    bad = copy.deepcopy(meta)
    next(it for it in bad["items"] if it["split"] == "test")["label"] = "Unregistered tissue"
    with pytest.raises(S.SchemaError, match="not registered"):
        S.build(e, bad)
    wrong = copy.deepcopy(e)
    wrong["adapter_args"]["expected"]["test"] += 1
    with pytest.raises(ValueError, match="test: index 3 vs expected 4"):
        S.build(wrong, meta)


def test_cli_keep_writes_the_list(tmp_path, monkeypatch):
    e = entry()
    meta = release({}, slides_for(e))
    e["adapter_args"]["expected"] = expected_of(meta, e)
    group = e["source"]["download_group"]
    index = tmp_path / group / "_index" / load_config()[group]["hf"]["tar_stream"]["index_member"]
    index.parent.mkdir(parents=True)
    index.write_text(json.dumps(meta))
    monkeypatch.setattr("data_engine.registry.ledger.load_entries", lambda: {e["id"]: e})
    assert S.main(["propose", e["id"], "--raw-root", str(tmp_path)]) == 0
    assert S.main(["keep", e["id"], "--raw-root", str(tmp_path)]) == 0
    keep = tmp_path / group / "_fetch" / "keep.json"
    names, digest = DL.load_keep_list(keep)
    doc = json.loads(keep.read_text())
    assert digest == doc["sha256_of_names"] and doc["index_sha256"] == hashlib.sha256(index.read_bytes()).hexdigest()
    e["adapter_args"]["schema"] = None
    assert S.main(["keep", e["id"], "--raw-root", str(tmp_path)]) == 1


# ---- adapter ----------------------------------------------------------------------------------------------------------
def stage(tmp_path, e, meta=None, transpose=False):
    raw = tmp_path / "raw" / e["source"]["download_group"]
    meta = meta or release({}, slides_for(e), raw)
    e["adapter_args"]["expected"] = expected_of(meta, e)
    doc = S.build(e, meta)
    if transpose:                                                          # a schema that misreads the grid order
        for s in doc["samples"]:
            s["grid3"] = [list(col) for col in zip(*s["grid3"])]
    (raw / "_fetch").mkdir(parents=True, exist_ok=True)
    (raw / "_fetch" / "keep.json").write_text(json.dumps(doc))
    (raw / "_downloads").mkdir(exist_ok=True)
    (raw / "_downloads" / "tar_stream.done").write_text(json.dumps({"names_sha256": doc["sha256_of_names"]}))
    for n in list(raw.joinpath("images").rglob("*.png")):                   # only the listed members are on disk
        if n.relative_to(raw).as_posix() not in doc["members"]:
            n.unlink()
    return raw, doc


def test_adapter_yields_central_and_neighbourhood_records(tmp_path):
    e = entry(jpeg_quality=100)
    raw, doc = stage(tmp_path, e)
    stats = Counter()
    recs = list(iter_dataset(e, raw, tmp_path / "work", stats))
    assert len(recs) == 2 * len(doc["samples"]) and stats["invalid_records"] == 0
    assert stats["seam_check_samples"] > 0 and stats["seam_check_ratio_x1000"] < 850
    by_kind = Counter("box" if r["boxes"] else "central" for r in recs)
    assert by_kind == {"box": len(doc["samples"]), "central": len(doc["samples"])}
    sample_of = {s["central"]: s for s in doc["samples"]}
    for r in recs:
        assert r["official_split"] == "train" and r["group"].startswith("slide:tr")
        if r["boxes"]:
            assert r["boxes"] == [[PX, PX, PX, PX]] and r["size"] == [3 * PX, 3 * PX] and not r["labels"]
            assert r["relpath"].startswith("_derived/ctx3/")
        else:
            assert r["labels"] == [sample_of[r["relpath"]]["native"]] and r["size"] == [PX, PX]
    splits = {}
    for r in recs:                                                          # both records of a sample on one side
        splits.setdefault(r["group"], set()).add(r["split"])
    assert all(len(v) == 1 for v in splits.values())
    s = doc["samples"][0]
    box = next(r for r in recs if r["boxes"] and r["box_labels"] == [s["native"]] and
               Path(r["image"]).name.startswith(hashlib.sha1(s["id"].encode()).hexdigest()[:20]))
    comp = np.asarray(Image.open(box["image"]).convert("RGB")).astype(int)
    want, _ = A.stitch(raw, s["grid3"], PX)
    assert np.abs(comp - want.astype(int)).mean() < 3                         # JPEG q100 of the stitched tiles


def test_adapter_refuses_wrong_grid_order_and_stale_lists(tmp_path):
    e = entry()
    raw, doc = stage(tmp_path / "t", e, transpose=True)
    with pytest.raises(AdapterError, match="grid order"):
        list(iter_dataset(e, raw, tmp_path / "w1"))
    e = entry()
    raw, doc = stage(tmp_path / "s", e)
    (raw / "_downloads" / "tar_stream.done").write_text(json.dumps({"names_sha256": "0" * 64}))
    with pytest.raises(AdapterError, match="not written for this keep list"):
        list(iter_dataset(e, raw, tmp_path / "w2"))
    raw, doc = stage(tmp_path / "u", e)
    doc["samples"][0]["split"] = "test"
    (raw / "_fetch" / "keep.json").write_text(json.dumps(doc))
    with pytest.raises(AdapterError, match="train samples only"):
        list(iter_dataset(e, raw, tmp_path / "w3"))
    raw, doc = stage(tmp_path / "v", e)
    (raw / "_fetch" / "keep.json").unlink()
    with pytest.raises(AdapterError, match="keep list"):
        list(iter_dataset(e, raw, tmp_path / "w4"))


def test_adapter_refuses_a_keep_list_built_under_another_slide_rule(tmp_path):
    """keep.json records the slide_rule it was built under; the adapter yields nothing unless that equals the entry's
    adapter_args.slide_rule now (absent = 'refuse'), so a list built before a ruling changed, by hand or before the
    rule was recorded never reaches the records."""
    e = entry(seam_check_n=0)
    assert e["adapter_args"]["slide_rule"] == "train_only_slides"           # the registry's (the user's ruling)
    raw, doc = stage(tmp_path / "a", e)                                     # no slide in both splits: builds under all
    assert doc["slide_rule"] == "train_only_slides"
    assert len(list(iter_dataset(e, raw, tmp_path / "w0"))) == 2 * len(doc["samples"])
    for other in ("refuse", "no_test_grid_patch", None):
        e2 = copy.deepcopy(e)
        e2["adapter_args"].pop("slide_rule")
        if other is not None:
            e2["adapter_args"]["slide_rule"] = other
        with pytest.raises(AdapterError, match=f"built under slide_rule 'train_only_slides', but adapter_args.slide_rule "
                                               f"is '{other or 'refuse'}'"):
            list(iter_dataset(e2, raw, tmp_path / f"w_{other}"))
    e3 = copy.deepcopy(e)
    e3["adapter_args"]["slide_rule"] = "A"
    with pytest.raises(AdapterError, match="slide_rule must be one of"):
        list(iter_dataset(e3, raw, tmp_path / "w_bad"))
    old = {k: v for k, v in doc.items() if k != "slide_rule"}             # a list that records no rule
    (raw / "_fetch" / "keep.json").write_text(json.dumps(old))
    with pytest.raises(AdapterError, match="built under slide_rule None"):
        list(iter_dataset(e, raw, tmp_path / "w_old"))


def test_missing_neighbours_are_white_and_counted(tmp_path):
    e = entry(seam_check_n=0)
    raw, doc = stage(tmp_path, e)
    s = doc["samples"][0]
    s["grid3"][0][0] = None
    (raw / "_fetch" / "keep.json").write_text(json.dumps(doc))
    stats = Counter()
    recs = list(iter_dataset(e, raw, tmp_path / "work", stats))
    assert stats["ctx3_missing_neighbours"] == 1 and stats["invalid_records"] == 0 and len(recs) == 2 * len(doc["samples"])
    canvas, missing = A.stitch(raw, s["grid3"], PX)
    assert missing == 1 and (canvas[:PX, :PX] == 255).all()
    s["grid3"][1][1] = None
    with pytest.raises(AdapterError, match="central patch"):
        A.stitch(raw, s["grid3"], PX)


# ---- the real releases (numbers only; each test runs once its organ's files exist) ------------------------------------
# Option A at the cap of 1,500 (`spider_histai_lists options`, 2026-12-13, equal in every field to an independent count;
# scratch/w2u_spider/spider_options_numbers.json): (eligible train samples, kept samples, listed members = 3 x 3 patches)
OPTION_A = {"thorax": (36595, 20685, 113386), "breast": (41669, 23745, 155950), "colorectal": (34118, 19500, 140709),
            "skin": (71602, 34579, 264015)}
RAW_TOP = {"download_log.jsonl", "_index", "_review", "_fetch", "_downloads", "_derived"}   # + SPIDER-<organ>/


def real_paths(o):
    group = E[o]["source"]["download_group"]
    raw, tcfg = DL.RAW / group, load_config()[group]["hf"]["tar_stream"]
    return raw, raw / "_index" / tcfg["index_member"], raw / tcfg["keep_from"], raw / "_downloads" / "tar_stream.done"


@pytest.mark.parametrize("o", ORGANS)
def test_real_keep_list_is_option_a(o):
    """The written list: option A as ruled, the index counts equal expected, the option A numbers, train samples only,
    no listed slide with a test sample and no listed patch in a test sample's grid (list_problems on the real index),
    and the same samples a fresh select() gives."""
    raw, index, keep, _ = real_paths(o)
    if not keep.is_file():
        pytest.skip(f"spider_histai_{o}: no keep list yet")
    e, doc = E[o], json.loads(keep.read_text())
    a = e["adapter_args"]
    eligible_n, kept_n, members_n = OPTION_A[o]
    assert doc["entry"] == e["id"] and doc["slide_rule"] == a["slide_rule"] == "train_only_slides"
    assert doc["schema"] == a["schema"] and doc["per_class_cap"] == a["per_class_cap"] == 1500 and doc["context"] == 3
    assert doc["counts"] == {k: a["expected"][k] for k in ("samples", "train", "test", "slides", "classes")}
    assert doc["eligible"]["train"] == eligible_n == doc["eligible"]["samples"]
    assert doc["kept"]["train"] == len(doc["samples"]) == kept_n and doc["kept"]["test"] == 0
    assert len(doc["members"]) == members_n and DL.load_keep_list(keep)[1] == doc["sha256_of_names"]
    assert {s["split"] for s in doc["samples"]} == {"train"}
    blob = index.read_bytes()
    assert hashlib.sha256(blob).hexdigest() == doc["index_sha256"]
    samples = S.normalize(json.loads(blob), a["schema"], [lab["native"] for lab in e["labels"]])
    assert S.list_problems(doc, samples, "train_only_slides") == []
    assert not {s["slide"] for s in doc["samples"]} & {s["slide"] for s in samples if s["split"] == "test"}
    assert doc["split_slides"] == S.split_summary(samples)
    assert [s["id"] for s in S.select(S.eligible(samples, "train_only_slides"), 1500)] == [s["id"] for s in doc["samples"]]


@pytest.mark.parametrize("o", ORGANS)
def test_real_stream_wrote_exactly_the_listed_members(o):
    """The one pass: every part read whole and its streamed sha256 giving the registered git blob id, every listed member
    written and nothing else in the patch folder (one folder, listed without recursion) or the group folder."""
    raw, _, keep, done = real_paths(o)
    if not done.is_file():
        pytest.skip(f"spider_histai_{o}: not streamed yet")
    names, digest = DL.load_keep_list(keep)
    rec = json.loads(done.read_text())
    (ref,) = E[o]["source"]["download"]
    assert rec["method"] == "hf_tar_stream" and rec["revision"] == ref["revision"] and rec["names_sha256"] == digest
    assert rec["missing"] == 0 and rec["written"] == len(names) == OPTION_A[o][2]
    assert rec["bytes_read"] == sum(p["bytes"] for p in ref["parts"]) and len(rec["parts_sha256"]) == len(ref["parts"])
    assert [lfs_blob_oid(sha, p["bytes"]) for sha, p in zip(rec["parts_sha256"], ref["parts"])] == \
        [p["git_oid"] for p in ref["parts"]]
    prefix = E[o]["adapter_args"]["schema"]["path_prefix"]
    assert all(n.startswith(prefix) for n in names)
    assert {prefix + f for f in os.listdir(raw / prefix)} == set(names)
    assert set(os.listdir(raw)) <= RAW_TOP | {prefix.split("/")[0]} and os.listdir(raw / prefix.split("/")[0]) == ["images"]


@pytest.mark.parametrize("o", ORGANS)
def test_real_cache_matches_verified_counts(o):
    """The compact cache against adapter_args.verified_counts: records, samples and slides per split, every class per
    split in both views, every record official 'train', both records of a sample and all samples of a slide on one side,
    the seam check's numbers."""
    e = E[o]
    cache = compact_root() / e["id"]
    if not (cache / "records.jsonl").is_file() or "verified_counts" not in e["adapter_args"]:
        pytest.skip(f"spider_histai_{o}: no compact cache or verified_counts yet")
    vc = e["adapter_args"]["verified_counts"]
    man = json.loads((cache / "manifest.json").read_text())
    assert man["config_hash"] == compact_config_hash(e) and man["n_errors"] == 0 and man["verified"]["ok"] is True
    recs = [json.loads(x) for x in (cache / "records.jsonl").read_text().splitlines()]
    central = [r for r in recs if not r["boxes"]]
    boxed = [r for r in recs if r["boxes"]]
    assert dict(Counter(r["split"] for r in recs)) == vc["records"]
    assert dict(Counter(r["split"] for r in central)) == dict(Counter(r["split"] for r in boxed)) == vc["samples"]
    side = {}
    for r in recs:
        assert side.setdefault(r["group"], r["split"]) == r["split"] and r["group"].startswith("slide:")
    assert dict(Counter(side.values())) == vc["slides"]
    for native in vc["classes"]:
        per = vc["classes"][native]
        assert dict(Counter(r["split"] for r in central if r["labels"] == [native])) == per
        assert dict(Counter(r["split"] for r in boxed if r["box_labels"] == [native])) == per
    assert set(vc["classes"]) == {lab["native"] for lab in e["labels"]}
    assert {r["official_split"] for r in recs} == {"train"}
    assert {tuple(r["size"]) for r in central} == {(224, 224)} and {tuple(r["size"]) for r in boxed} == {(672, 672)}
    assert all(r["boxes"] == [[224, 224, 224, 224]] for r in boxed)
    st = man["adapter_stats"]
    assert st.get("seam_check_samples") == vc["seam_check"]["samples"] and \
        st.get("seam_check_ratio_x1000") == vc["seam_check"]["ratio_x1000"] <= 850
    assert st.get("ctx3_missing_neighbours", 0) == vc["ctx3_missing_neighbours"]
