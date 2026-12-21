"""data_engine.msv.build_counting (plan section 6 M1, decision D3): bank v1, entry selection, count/question agreement,
constant baseline, bucket round robin, copies, items, install guard and scoring."""
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.msv import build_counting as M
from data_engine.msv import check_bank
from data_engine.msv.build_msv import BANK, build_dataset_items
from eval.harness_replica.prompts import TaskKind, route_task
from tests.test_build_shards import _entry, _make_imagefolder
from tests.test_dedup import scan

V0_KEYS = ("classification", "grounded", "region_phrases_box", "region_phrases_mask", "detection", "metadata")
# sha256 of the v0 sections (json.dumps(sort_keys=True)) of question_bank.yaml as locked on 2026-10-11 (file sha256
# a2189502b35bd48fd987793c79c567b885ed4acf4280601e9ff8718611381085): v1 only adds `counting` (decision D3).
V0_SECTIONS_SHA256 = "78517b88cc31c999078c0e2475ed9ddba556f632ef927c5266e3e02918052fec"


# --- question bank v1 -------------------------------------------------------------------------------------------------
def test_bank_v1_adds_only_a_counting_section():
    bank = yaml.safe_load(BANK.read_text())
    assert bank["status"] == "v1" and set(bank) == {"status", "counting", *V0_KEYS}
    v0 = json.dumps({k: bank[k] for k in V0_KEYS}, sort_keys=True)
    assert hashlib.sha256(v0.encode()).hexdigest() == V0_SECTIONS_SHA256
    text = BANK.read_text()
    assert "STATUS: v1" in text and "D3" in text and "byte-identity" in text and "2026-12-19 at 23:38 CET" in text
    assert len(bank["counting"]) >= 15 and len(set(bank["counting"])) == len(bank["counting"])
    for s in bank["counting"]:
        assert s.startswith("{context} ") and "{objects}" in s and s.isascii()
        assert set(__import__("re").findall(r"\{[a-z_]+\}", s)) == {"{context}", "{objects}"}


def test_check_bank_covers_the_counting_section():
    assert check_bank.NEEDS["counting"] == {"{context}", "{objects}"}
    bank = yaml.safe_load(BANK.read_text())
    assert check_bank.check(bank) == []
    bad = dict(bank, counting=["{context} How many {objects} are visible in this image?",      # a training stem
                               "{context} How many cells?",                                     # no {objects}
                               "{context} Count the malignant {objects} on this CT."])         # term and acronym
    problems = check_bank.check(bad)
    assert any("duplicates a training template" in p for p in problems)
    assert any("missing placeholders ['{objects}']" in p for p in problems)
    assert any("disease term or acronym" in p for p in problems)


def test_v0_builders_give_byte_identical_items_with_bank_v1(tmp_path):
    """build_msv reads only the v0 sections, so an MSV set built with bank v1 equals one built with v0 (D3: no rebuild)."""
    raw = tmp_path / "raw" / "toyset"
    _make_imagefolder(raw)
    entry = _entry({"split_from": "dir", "holdout_frac": 0.4}, [{"type": "ungrounded_classification"}],
                   ["class_a", "class_b", "class_c"])
    v1 = yaml.safe_load(BANK.read_text())
    v0 = {k: v for k, v in v1.items() if k != "counting"} | {"status": "v0"}
    out = []
    for name, bank in (("v0", v0), ("v1", v1)):
        items, meta, _ = build_dataset_items(entry, raw, tmp_path / name, bank, random.Random("msv-v0:toyset"), 5, 20)
        assert items and meta
        out.append([(json.dumps({**i, "image": None}, sort_keys=True), Path(i["image"]).read_bytes())
                    for i in items + meta])
    assert out[0] == out[1]


# --- entries ----------------------------------------------------------------------------------------------------------
def _counting_registry():
    def e(i, hold_frac=None, role=None, hold=None, tasks=("counting",)):
        x = {"id": i, "tasks": [{"type": t} for t in tasks], "adapter_args": {}}
        if hold_frac is not None:
            x["adapter_args"]["holdout_frac"] = hold_frac
        if role:
            x["role"] = role
        if hold:
            x["training_hold"] = hold
        return x
    entries = {x["id"]: x for x in [
        e("a_ok"), e("b_nohold", hold_frac=0), e("c_pending"), e("d_untrained"), e("hyperkvasir"),
        e("e_eval", role="msv_ood"), e("f_held", hold={"since": "2026-12-01"}), e("g_nocount", tasks=("detection",)),
        e("h_parts")]}
    entries["h_parts"]["adapter_args"] = {"holdout_frac": 0, "parts": [{"holdout_frac": 0.08}, {}]}
    ledger = {i: {"status": "approved"} for i in entries}
    ledger["c_pending"] = {"status": "pending"}
    rows = {i: 10 for i in entries if i != "d_untrained"}
    return entries, ledger, rows


def test_select_entries_keeps_trained_counting_entries_with_a_holdout_slice():
    entries, ledger, rows = _counting_registry()
    use, why = M.select_entries(entries, ledger, rows)
    assert use == ["a_ok", "h_parts"]
    assert why["b_nohold"] == "holdout_frac 0: no holdout slice" and why["c_pending"] == "ledger pending"
    assert why["d_untrained"].startswith("no rows in the frozen v9.4") and "kvasir_seg" in why["hyperkvasir"]
    assert why["e_eval"] == "role msv_ood" and why["f_held"].startswith("training_hold")
    assert "g_nocount" not in why
    assert M.holdout_frac(entries["h_parts"]) == 0.08 and M.holdout_frac(entries["a_ok"]) == 0.08


@pytest.mark.skipif(not (M.V94_FREEZE_DIR / "FREEZE_MANIFEST.json").is_file(), reason="needs the frozen v9.4 record")
def test_the_real_selection_is_the_plans_52_entries():
    from data_engine.registry.ledger import load_entries, load_ledger
    use, why = M.select_entries(load_entries(), load_ledger(), M.v94_inputs()["rows_per_dataset"])
    assert len(use) == 52 and not set(use) & {"hyperkvasir", *M.EXPECTED_NO_HOLDOUT}
    assert tuple(sorted(i for i, r in why.items() if r.startswith("holdout_frac 0"))) == M.EXPECTED_NO_HOLDOUT
    assert {"kvasir_seg", "kvasir_instrument", "pannuke_breast", "lysto_lymphocyte_count"} <= set(use)
    assert set(use) <= set(M.v94_entries())


def test_v94_inputs_point_at_the_saved_copies_pinned_under_the_live_paths():
    """docs/overhaul_addendum_newdata_2026-12-21.md NA-7 item 3: the ext7 round rewrites the live v9/datasets_v9x.txt
    and v9/drops_v9x.json, so the builder reads read-only copies saved before the round; the v9.4 freeze pinned the
    inputs under their live paths."""
    saved = Path("/home/prachh/work/mmbu/scratch/v96_prep/saved_v94")
    assert M.V94_SAVED_DIR == saved
    assert (M.V94_DATASETS, M.V94_DROPS) == (saved / "datasets_v9x.txt", saved / "drops_v9x.json")
    assert M.V94_PIN_KEYS == {M.V94_DATASETS: Path("/home/prachh/work/mmbu/v9/datasets_v9x.txt"),
                              M.V94_DROPS: Path("/home/prachh/work/mmbu/v9/drops_v9x.json")}


def test_v94_inputs_look_the_pins_up_under_the_live_paths_and_never_read_the_live_files(tmp_path, monkeypatch):
    saved, live, freeze = tmp_path / "saved_v94", tmp_path / "v9", tmp_path / "sft_v94"
    for d in (saved, live, freeze):
        d.mkdir()
    ds, dr = saved / "datasets_v9x.txt", saved / "drops_v9x.json"
    ds.write_text("h_parts\na_ok\n")
    dr.write_text(json.dumps({"a_ok": {"dropped": []}}))
    keys = {ds: live / "datasets_v9x.txt", dr: live / "drops_v9x.json"}
    sha = {str(keys[p]): hashlib.sha256(p.read_bytes()).hexdigest() for p in (ds, dr)}

    def manifest(pins):
        (freeze / "FREEZE_MANIFEST.json").write_text(json.dumps(
            {"rows": 20, "verify": {"frozen_full.jsonl_sha256": "f" * 64},
             "data": {"rows_per_dataset": {"a_ok": 10, "h_parts": 10}, "inputs_sha256": pins}}))
    monkeypatch.setattr(M, "V94_FREEZE_DIR", freeze)
    monkeypatch.setattr(M, "V94_DATASETS", ds)
    monkeypatch.setattr(M, "V94_DROPS", dr)
    monkeypatch.setattr(M, "V94_PIN_KEYS", keys)
    manifest(sha)
    got = M.v94_inputs()
    assert got["inputs_sha256"] == sha and got["rows_per_dataset"] == {"a_ok": 10, "h_parts": 10}
    assert M.v94_entries() == ["a_ok", "h_parts"]
    keys[ds].write_text("a round's new list\n")                 # the live files move on (ext7): nothing reads them
    keys[dr].write_text("{}")
    assert M.v94_inputs()["inputs_sha256"] == sha and M.v94_entries() == ["a_ok", "h_parts"]
    manifest({str(p): sha[str(keys[p])] for p in (ds, dr)})      # pins keyed by the saved paths: not the freeze's keys
    with pytest.raises(SystemExit, match="nothing built"):
        M.v94_inputs()
    manifest(sha)
    dr.write_text("{}")                                          # a saved copy that is not the pinned file
    with pytest.raises(SystemExit, match="nothing built"):
        M.v94_inputs()


@pytest.mark.skipif(not (M.V94_FREEZE_DIR / "FREEZE_MANIFEST.json").is_file(), reason="needs the frozen v9.4 record")
def test_the_real_v94_inputs_are_read_only_copies_of_the_pinned_files():
    pins = json.loads((M.V94_FREEZE_DIR / "FREEZE_MANIFEST.json").read_text())["data"]["inputs_sha256"]
    assert M.v94_inputs()["inputs_sha256"] == {str(k): pins[str(k)] for k in M.V94_PIN_KEYS.values()}
    for p in (M.V94_DATASETS, M.V94_DROPS):
        assert not p.stat().st_mode & 0o222, p                    # saved read-only (0444)


# --- records ----------------------------------------------------------------------------------------------------------
def test_count_must_answer_the_question_the_item_asks():
    named = {"id": "n", "tasks": [{"type": "counting", "objects": "myomas", "singular": "myoma"}]}
    plain = {"id": "p", "tasks": [{"type": "counting"}]}
    assert M.count_answers_question(named, {"count": 3, "box_labels": ["a", "b", "b"]})
    assert M.count_answers_question(plain, {"count": 2, "box_labels": ["a", "b", "b"]})      # the most frequent label
    assert not M.count_answers_question(plain, {"count": 3, "box_labels": ["a", "b", "b"]})  # every class counted
    assert M.count_answers_question(plain, {"count": 4, "box_labels": ["c"] * 4})
    assert not M.count_answers_question(plain, {"count": 5, "box_labels": ["c"] * 4})        # point-only objects
    assert M.count_answers_question(plain, {"count": 7, "labels": ["cell"]})
    assert not M.count_answers_question(plain, {"count": 7, "labels": ["cell", "nucleus"]})
    # the record names its counted class (count_label): valid when the question names that class
    assert M.count_answers_question(plain, {"count": 5, "labels": ["Parasite", "WBC"], "count_label": "Parasite"})
    assert not M.count_answers_question(plain, {"count": 5, "labels": ["WBC", "Parasite"], "count_label": "Parasite"})
    pts = {"count": 1, "box_labels": ["Parasitized", "Uninfected", "Uninfected"], "count_label": "Parasitized"}
    assert not M.count_answers_question(plain, pts)                                  # the question names Uninfected
    assert M.named_label(pts) == "Uninfected" and M.named_label({"labels": ["b", "a"]}) == "b"
    assert not M.count_answers_question(plain, {"count": 2, "labels": []})
    assert M.bucket({"count": 3}) == 3 and M.bucket({"count": 37}) == 10


def test_constant_answer_is_the_modal_training_count_ties_to_the_smaller():
    pool = [{"count": c} for c in (5, 3, 3, 5, 9, 1)]
    assert M.constant_answer(pool) == {"answer": "3", "train_records": 6, "mode_records": 2, "share": 0.3333}
    assert M.constant_answer([]) is None


def _r(i, split, group, count, labels=("x",), relpath=None):
    return {"relpath": relpath or f"r{i:03d}.png", "image": f"/img/r{i:03d}.png", "group": group, "split": split,
            "dataset_id": "toyset", "count": count, "box_labels": list(labels) * count if count else []}


def test_training_pool_applies_the_v94_drop_list_and_refuses_another_record_count():
    entry = {"id": "toyset", "tasks": [{"type": "counting"}]}
    recs = [_r(i, "train", f"g{i}", 1 + i % 4) for i in range(8)] + [_r(100, "holdout", "h", 2)]
    recs[1]["official_split"] = "val"                                          # never training data
    drop = {"records": 7, "bad_groups": ["g2"], "unreadable_relpaths": ["r003.png"], "candidate_variants": None}
    st = Counter()
    pool = M.training_pool(entry, recs, drop, st)
    assert sorted(r["group"] for r in pool) == ["g0", "g4", "g5", "g6", "g7"] and st["train_counting"] == 5
    with pytest.raises(SystemExit, match="the v9.4 dedup pass saw 9"):
        M.training_pool(entry, recs, {**drop, "records": 9}, Counter())


def test_holdout_pool_keeps_holdout_msv_ok_counting_records_that_answer_the_question():
    entry = {"id": "toyset", "tasks": [{"type": "counting"}]}
    recs = [_r(0, "holdout", "a", 3), _r(1, "train", "b", 3), _r(2, "holdout", "c", 0),
            {**_r(3, "holdout", "d", 2), "msv_ok": False}, {**_r(4, "holdout", "e", 2), "box_labels": ["x", "y"]},
            {**_r(5, "holdout", "f", 2), "official_split": "test"}]
    st = Counter()
    assert [r["group"] for r in M.holdout_pool(entry, recs, st)] == ["a"]
    assert st["msv_ok_excluded"] == 1 and st["count_mismatch_excluded"] == 1 and st["official_test_excluded"] == 1


def test_draft_round_robins_buckets_with_group_and_entry_caps():
    pool = [_r(i, "holdout", f"g{i % 3}", 1 + i % 12) for i in range(60)]
    picks = M.draft(pool, random.Random(0), per_entry=15, per_group=2)
    assert len(picks) == 6 and max(Counter(r["group"] for r in picks).values()) == 2      # 3 groups x 2
    pool = [_r(i, "holdout", f"g{i}", 1 + i % 12) for i in range(60)]
    picks = M.draft(pool, random.Random(0), per_entry=15, per_group=2)
    assert len(picks) == 15
    assert [M.bucket(r) for r in picks[:10]] == list(range(1, 11))                   # one per bucket, in numeric order
    assert [M.bucket(r) for r in picks[10:]] == [1, 2, 3, 4, 5]
    assert picks == M.draft(list(reversed(pool)), random.Random(0), per_entry=15, per_group=2)   # input order free
    cluster = {r["image"]: ("same" if i in (0, 12) else r["image"]) for i, r in enumerate(pool)}
    taken = {"same"}                                                                  # taken by an earlier entry
    picks = M.draft(pool, random.Random(0), per_entry=60, per_group=2, cluster=cluster, taken=taken)
    assert not {pool[0]["image"], pool[12]["image"]} & {r["image"] for r in picks} and len(picks) == 58
    assert len(taken) == 59


def test_copies_cluster_across_entries_and_byte_copies_anywhere(tmp_path):
    from data_engine.msv.build_proxy import hash_paths
    paths = []
    for k, (seed, fam) in enumerate([(1, 0), (1, 0), (2, 1), (3, 2), (3, 2)]):
        p = tmp_path / f"i{k}.png"
        img = scan(seed, size=(200, 160), family=fam)
        if k == 1:
            p.write_bytes(Path(paths[0]).read_bytes())                               # a byte copy
        elif k == 4:
            img.resize((180, 144)).save(p)                                           # a resized, re-encoded copy
        else:
            img.save(p)
        paths.append(str(p))
    h = hash_paths(paths, 1)
    owners = ["e1", "e1", "e1", "e1", "e2"]
    c = M.clusters(paths, [h[p][1] for p in paths], owners, [h[p][0] for p in paths])
    assert c[paths[0]] == c[paths[1]] == paths[0]                                    # byte copy inside one entry
    assert c[paths[3]] == c[paths[4]] == paths[3] and c[paths[2]] == paths[2]        # near copy across entries
    c2 = M.clusters(paths, [h[p][1] for p in paths], ["e1"] * 5, [h[p][0] for p in paths])
    assert c2[paths[4]] == paths[4]                                                  # near copy inside an entry: apart


def test_render_item_is_an_open_ended_counting_item(tmp_path):
    p = tmp_path / "x.png"
    scan(5, size=(300, 240)).save(p)
    entry = {"id": "toyset", "tasks": [{"type": "counting"}], "question": {"context": "A synthetic scan of a phantom."},
             "labels": [{"native": "spot", "target": "bright spot"}]}
    rec = {"relpath": "a/x.png", "image": str(p), "group": "g1", "count": 4, "box_labels": ["spot"] * 4}
    bank = yaml.safe_load(BANK.read_text())
    it = M.render_item(entry, rec, bank, random.Random(0), tmp_path / "images")
    key = hashlib.sha1(b"toyset|a/x.png|counting").hexdigest()[:16]
    assert it["id"] == f"toyset-{key}" and it["task"] == "counting | toyset" and it["answer"] == "4"
    assert it["options"] == [] and it["synonyms"] == [] and it["count_bucket"] == 4 and it["msv_split"] == "id"
    assert it["objects"] == "bright spots" and "bright spots" in it["question"] and "{" not in it["question"]
    assert it["question"].startswith("A synthetic scan of a phantom. ")
    assert route_task(it["task"]) is TaskKind.SINGLE and Image.open(it["image"]).format == "JPEG"
    named = dict(entry, tasks=[{"type": "counting", "objects": "phantom spots", "singular": "phantom spot"}])
    assert M.render_item(named, rec, bank, random.Random(0), tmp_path / "i2")["objects"] == "phantom spots"


# --- install guard, records snapshot ----------------------------------------------------------------------------------
def _fake_build(tmp_path, rows=2):
    b = tmp_path / "build"
    (b / "images" / "toyset").mkdir(parents=True)
    items = []
    for k in range(rows):
        img = b / "images" / "toyset" / f"k{k}.jpg"
        scan(k, size=(64, 48)).save(img, format="JPEG")
        items.append({"id": f"toyset-{k}", "dataset_id": "toyset", "group": f"g{k}", "task": "counting | toyset",
                      "answer": str(k + 1), "options": [], "question": "q", "image": str(img), "count_bucket": k + 1,
                      "constant_answer": "1", "constant_correct": k == 0})
    (b / "items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))
    (b / "manifest.json").write_text(json.dumps({"set": M.SET_NAME, "rules": {"constant_baseline": "mode"},
                                                 "constant_baseline": {"toyset": {"answer": "1"}},
                                                 "constant_baseline_accuracy": 0.5}))
    (b / "verify.json").write_text(json.dumps({"clean": True, "unreadable": 0}))
    return b, items


def _fake_filter(drop_first=False):
    def run(files, report, check):
        rep = {}
        for f in files:
            lines = [x for x in Path(f).read_text().splitlines() if x.strip()]
            kept = lines[1:] if drop_first else lines
            if not check:
                Path(f).with_name(Path(f).stem + "_f2.jsonl").write_text("".join(x + "\n" for x in kept))
            rep[str(f)] = {"items": len(lines), "kept": len(kept), "dropped": len(lines) - len(kept)}
        Path(report).write_text(json.dumps(rep))
        return 0
    return run


def test_install_copies_filters_and_records_that_no_other_file_changed(tmp_path, monkeypatch):
    root = tmp_path / "msv"
    (root / "other").mkdir(parents=True)
    (root / "other" / "items.jsonl").write_text('{"id": "o1"}\n')
    (root / "other" / "items_f2.jsonl").write_text('{"id": "o1"}\n')
    (root / "other" / "manifest.json").write_text("{}\n")
    b, items = _fake_build(tmp_path)
    monkeypatch.setattr(M, "_filter", _fake_filter())
    assert M.install(b, root, 1) == 0
    dest = root / M.SET_NAME
    rows = [json.loads(x) for x in (dest / "items_f2.jsonl").read_text().splitlines()]
    assert [r["id"] for r in rows] == [i["id"] for i in items] and all(r["image"].startswith(str(dest)) for r in rows)
    man = json.loads((dest / "manifest.json").read_text())
    assert man["installed"]["other_files_changed"] == [] and man["installed"]["other_files"] == 3
    assert json.loads((dest / "constant_baseline.json").read_text())["items"]["toyset-0"]["constant_correct"]
    assert not any(p.suffix == ".jsonl" and "constant" in p.name for p in dest.iterdir())   # never an item file
    with pytest.raises(SystemExit, match="exists"):
        M.install(b, root, 1)
    snap = M.record_files(root, skip=M.SET_NAME)
    assert set(snap) == {"other/items.jsonl", "other/items_f2.jsonl", "other/manifest.json"}


def test_install_refuses_when_the_filter_check_drops_rows_or_verify_is_not_clean(tmp_path, monkeypatch):
    root = tmp_path / "msv"
    root.mkdir()
    b, _ = _fake_build(tmp_path)
    monkeypatch.setattr(M, "_filter", _fake_filter(drop_first=True))
    assert M.install(b, root, 1) == 1 and not (root / M.SET_NAME).exists()        # nothing left for the closure
    (b / "verify.json").write_text(json.dumps({"clean": False}))
    with pytest.raises(SystemExit, match="not clean"):
        M.install(b, root, 1)


# --- scoring ----------------------------------------------------------------------------------------------------------
def _boot_reference(d, n_boot, seed):
    """proxy_score.boot (scratch/coordinator/proxy_score.py), restated."""
    rng = random.Random(seed)
    n = len(d)
    m = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return [round(m[int(0.025 * n_boot)], 5), round(m[int(0.975 * n_boot) - 1], 5)]


def test_paired_boot_is_the_proxy_score_bootstrap():
    d = [1, 0, 0, -1, 1, 1, 0, 1] * 20
    assert M.paired_boot(d, 4000, 0) == _boot_reference(d, 4000, 0)
    assert M.paired_boot(d, 500, 3) == _boot_reference(d, 500, 3)


def test_score_gives_exact_integer_correctness_validity_and_paired_difference(tmp_path, monkeypatch):
    root = tmp_path / "msv"
    dest = root / M.SET_NAME
    dest.mkdir(parents=True)
    items = [{"id": f"i{k}", "dataset_id": "toyset", "group": f"g{k}", "task": "counting | toyset", "answer": str(k % 5),
              "options": [], "question": "q", "image": "x.jpg"} for k in range(40)]
    for name in ("items.jsonl", "items_f2.jsonl"):
        (dest / name).write_text("".join(json.dumps(i) + "\n" for i in items))
    const = {i["id"]: {"dataset_id": "toyset", "answer": i["answer"], "constant_answer": "0",
                       "constant_correct": i["answer"] == "0"} for i in items}
    (dest / "constant_baseline.json").write_text(json.dumps({"items": const}))
    c = "json:final_answer_rationale"

    def preds(f, good):
        rows = []
        for i in items:
            ans = i["answer"] if good(i) else "99"
            rows.append({"id": i["id"], "raw": json.dumps({"final_answer": int(ans), "rationale": "r"}), "container": c})
        rows[-1]["raw"] = '{"final_answer": "3 cells", "rationale": "r"}'                 # not a bare integer: wrong
        f.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return f
    a = preds(tmp_path / "a.jsonl", lambda i: True)
    bb = preds(tmp_path / "b.jsonl", lambda i: int(i["id"][1:]) % 2 == 0)
    rep = M.score(a, bb, root, n_boot=400)
    assert rep["items"] == 40 and rep["missing"] == 0 and rep["accuracy"] == 39 / 40
    assert rep["constant_accuracy"] == 8 / 40 and rep["validity"]["pass_report_only"] and rep["validity"]["ci95"][0] > 0
    assert rep["vs"]["accuracy"] == 20 / 40 and rep["vs"]["diff"] == pytest.approx(19 / 40)
    # report only, with the V95 gate's seeds (validity Random(5), the paired difference Random(4)): one rule decides
    assert rep["decides"].startswith("nothing") and rep["complete"] and rep["vs"]["complete"]
    assert rep["validity"]["seed"] == 5 and rep["vs"]["seed"] == 4 and "pass" not in rep["validity"]
    a_ok = {i["id"]: int(i is not items[-1]) for i in items}               # run a: right but on the last item
    d = [a_ok[i["id"]] - int(i["answer"] == "0") for i in sorted(items, key=lambda r: r["id"])]
    assert rep["validity"]["ci95"] == M.paired_boot(d, 400, 5)
    assert M.item_correct({i["id"]: i for i in items}, [])["i3"] == 0                    # no prediction: wrong


def _installed(tmp_path, ds="bbbc005_cells"):
    root = tmp_path / "msv"
    dest = root / M.SET_NAME
    (dest / "images").mkdir(parents=True)
    (root / "other").mkdir()
    other = [{"id": "o1", "dataset_id": ds, "group": "C1_s01", "task": "classification | x", "answer": "a"}]
    for name in ("items.jsonl", "items_f2.jsonl"):
        (root / "other" / name).write_text("".join(json.dumps(r) + "\n" for r in other))
    rows = [{"id": f"m{k}", "dataset_id": ds, "group": f"C{k}_s02", "task": f"counting | {ds}", "answer": str(k + 1),
             "options": [], "question": "q", "image": str(dest / "images" / f"{k}.jpg")} for k in range(3)]
    for name in ("items.jsonl", "items_f2.jsonl"):
        (dest / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    (dest / "manifest.json").write_text(json.dumps({"set": M.SET_NAME}) + "\n")
    b = tmp_path / "build"
    b.mkdir()
    snap = M.record_files(root, skip=M.SET_NAME)
    (b / "install_snapshot.json").write_text(json.dumps({"before": snap, "after_other": snap}))
    return root, b


def test_accept_checks_closure_leaks_and_the_other_files(tmp_path):
    root, b = _installed(tmp_path)
    assert M.accept(b, root, 1) == 0
    man = json.loads((root / M.SET_NAME / "manifest.json").read_text())
    assert man["acceptance"]["ok"] and man["acceptance"]["close_dry_run"]["files_to_change"] == []
    assert man["acceptance"]["shared_with_other_sets"] == {}
    (root / "other" / "items_f2.jsonl").write_text("")                   # another set changed after the install
    assert M.accept(b, root, 1) == 1
    rep = json.loads((b / "acceptance.json").read_text())
    assert rep["other_files_changed_since_install_snapshot"] == ["other/items_f2.jsonl"] and not rep["ok"]


def test_proof_appends_to_the_manifest(tmp_path, monkeypatch):
    root, _ = _installed(tmp_path)
    seen = {}

    def fake(items, workers, frozen, image_lists, cache_dir):
        seen.update(n=len(items), frozen=frozen, lists=image_lists)
        return {"clean": True, "training_hits": 0}
    monkeypatch.setattr(M, "image_check", fake)
    ext = tmp_path / "ext.jsonl"
    assert M.proof(root, 1, 1, [], [ext], tmp_path / "cache") == 0 and seen == {"n": 3, "frozen": [], "lists": [ext]}
    man = json.loads((root / M.SET_NAME / "manifest.json").read_text())
    assert man["proof"][0]["images_jsonl"] == [str(ext)] and man["proof"][0]["clean"]
    monkeypatch.setattr(M, "image_check", lambda *a: {"clean": False, "training_hits": 1})
    assert M.proof(root, 1, 1, [], [], tmp_path / "cache") == 1
    assert len(json.loads((root / M.SET_NAME / "manifest.json").read_text())["proof"]) == 2
