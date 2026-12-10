"""data_engine.msv.build_proxy: entry selection, draft order, row rules, single-concept masks, hash-clean pools."""
import random
from collections import Counter

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import iter_dataset
from data_engine.msv import build_proxy as P
from data_engine.msv.build_msv import BANK
from eval.harness_replica.prompts import TaskKind, route_task
from eval.msv import Sources
from tests.test_build_shards import _entry, _make_imagefolder
from tests.test_dedup import scan


def _toy_registry():
    def e(i, group=None, role=None, tasks=("ungrounded_classification",), hold=None):
        x = {"id": i, "source": {"download_group": group or i}, "tasks": [{"type": t} for t in tasks]}
        if role:
            x["role"] = role
        if hold:
            x["training_hold"] = hold
        return x
    entries = {x["id"]: x for x in [
        e("a_v91", "g1"), e("b_sibling", "g1"), e("c_new"), e("d_pending"), e("e_hold", hold={"since": "2026-12-01"}),
        e("f_ood", role="msv_ood", tasks=("grounded_mask", "detection")), e("g_nocache"), e("h_count", tasks=("counting",)),
        e("i_linked"), e("j_role", role="reference")]}
    ledger = {i: {"status": "approved"} for i in entries}
    ledger["d_pending"] = {"status": "pending"}
    src = Sources(namespace={i: (x["source"]["download_group"]) for i, x in entries.items()}, prefixed={}, mapped={},
                  problems=(), unfollowed={"i_linked": {"a_v91": "holdout_mirror"}})
    state = lambda i: "missing" if i == "g_nocache" else "verified (10 records, 0 errors, 0.00 GB)"   # noqa: E731
    return entries, ledger, src, state


def test_select_entries_keeps_only_unseen_sources_with_reasons():
    entries, ledger, src, state = _toy_registry()
    use, why = P.select_entries(entries, ledger, ["a_v91"], state, src)
    assert use == ["c_new", "f_ood"]
    assert "a_v91" not in why                                       # a v9.1 entry is neither used nor listed
    assert why["b_sibling"].startswith("shares its source with v9.1 entries (a_v91")
    assert why["d_pending"] == "ledger pending" and why["e_hold"].startswith("training_hold")
    assert why["g_nocache"] == "compact cache missing" and why["h_count"] == "no MSV task type"
    assert why["i_linked"].startswith("tied to v9.1 entries") and why["j_role"] == "role reference"


def _rec(i, split, group, label, kind="ungrounded_classification"):
    r = {"relpath": f"r{i}.png", "image": f"/x/r{i}.png", "group": group, "split": split, "dataset_id": "toyset"}
    if kind == "ungrounded_classification":
        r["labels"] = [label]
    else:
        r.update(boxes=[[1, 1, 5, 5]], box_labels=[label])
    return r


def test_draft_round_robin_over_tasks_and_classes_with_group_cap():
    cells = {"ungrounded_classification": {"A": [_rec(i, "train", f"g{i % 2}", "A") for i in range(20)],
                                           "B": [_rec(100 + i, "train", f"h{i}", "B") for i in range(20)]},
             "detection": {"X": [_rec(200 + i, "train", f"k{i}", "X", "detection") for i in range(3)]}}
    picks = P.draft(cells, max_per_group=3)
    per = Counter((k, c) for k, c, _ in picks)
    assert per[("ungrounded_classification", "A")] == 6                 # two groups of A, 3 each
    assert per[("detection", "X")] == 3 and per[("ungrounded_classification", "B")] == 20
    first = picks[:6]                                                      # round robin: tasks alternate, classes rotate
    assert [k for k, _, _ in first] == ["ungrounded_classification", "detection"] * 3
    assert [c for k, c, _ in first if k == "ungrounded_classification"] == ["A", "B", "A"]
    assert len(P.draft(cells, 3, limit=5)) == 5
    used = Counter((k, r["group"]) for k, _, r in picks)
    assert max(used.values()) <= 3


def test_holdout_records_come_first():
    pool = [_rec(i, "train" if i % 3 else "holdout", f"g{i}", "A") for i in range(12)]
    order = P.holdout_first(pool, random.Random(0))
    assert [r["split"] for r in order] == ["holdout"] * 4 + ["train"] * 8


def _clean(entry, raw):
    return [{**r, "dataset_id": entry["id"]} for r in iter_dataset(entry, raw)]


def test_assemble_rows_rules_cap_and_holdout_preference(tmp_path):
    raw = tmp_path / "raw" / "toyset"
    _make_imagefolder(raw)
    entry = _entry({"split_from": "dir", "holdout_frac": 0.3}, [{"type": "ungrounded_classification"}],
                   ["class_a", "class_b", "class_c"])
    recs = _clean(entry, raw)
    bank = yaml.safe_load(BANK.read_text())
    items, meta, stats = P.assemble(entry, recs, bank, tmp_path / "out", per_dataset=12, max_per_group=1, meta_n=5)
    assert len(items) == 12 and len(meta) == 5
    assert all(i["msv_split"] == "ood" and i["proxy_rule"] in ("holdout", "train_split") for i in items)
    hold = Counter(r["labels"][0] for r in recs if r["split"] == "holdout")
    for cls in ("class_a", "class_b", "class_c"):              # per class: every holdout record before any train record
        got = [i for i in items if i["answer"] == cls.replace("_", " ")]
        n_hold = sum(i["proxy_rule"] == "holdout" for i in got)
        assert n_hold == min(hold[cls], len(got))
    train_rows = [i for i in items if i["proxy_rule"] == "train_split"]
    assert train_rows and all("later data round trains toyset" in i["unseen_until"] for i in train_rows)
    assert Counter(i["answer"] for i in items)["class c"] == 2           # class balance: class_c has only 2 records
    for i in items:
        assert route_task(i["task"]) == TaskKind.SINGLE and Image.open(i["image"]).format == "JPEG"
        assert i["options"][-1].endswith("None of the above") and "{" not in i["question"]
    assert all(m["metadata_gt"]["modality"] == "ct" and m["proxy_rule"] for m in meta)
    entry["role"] = "msv_ood"
    ood, _, _ = P.assemble(entry, recs, bank, tmp_path / "out2", per_dataset=12, max_per_group=1, meta_n=0)
    assert {i["proxy_rule"] for i in ood} == {"msv_ood"} and all("never trained" in i["unseen_until"] for i in ood)


def test_rows_record_whether_data_round_v92_trains_their_entry(tmp_path, monkeypatch):
    raw = tmp_path / "raw" / "toyset"
    _make_imagefolder(raw)
    entry = _entry({"split_from": "dir", "holdout_frac": 0.3}, [{"type": "ungrounded_classification"}],
                   ["class_a", "class_b", "class_c"])
    recs = _clean(entry, raw)
    bank = yaml.safe_load(BANK.read_text())
    items, meta, _ = P.assemble(entry, recs, bank, tmp_path / "o1", per_dataset=12, max_per_group=1, meta_n=3)
    assert {i["v92_status"] for i in items + meta} == {"unseen"}
    monkeypatch.setattr(P, "V92_ADDED", frozenset({"toyset"}))
    items, meta, _ = P.assemble(entry, recs, bank, tmp_path / "o2", per_dataset=12, max_per_group=1, meta_n=3)
    assert {(i["proxy_rule"], i["v92_status"]) for i in items} == {("holdout", "source_seen"), ("train_split", "seen")}
    assert all("v9.2" in i["unseen_until"] for i in items + meta)
    c = P.counts(items, meta, {"toyset": entry})
    assert set(c["per_v92_status"]) == {"source_seen", "seen"} and sum(c["per_v92_status_pass2"].values()) == 3
    entry["role"] = "msv_ood"
    ood, _, _ = P.assemble(entry, recs, bank, tmp_path / "o3", per_dataset=6, max_per_group=1, meta_n=0)
    assert {i["v92_status"] for i in ood} == {"unseen"}


def test_v92_list_is_the_rounds_new_entries_outside_v91():
    assert len(P.V92_ADDED) == 21 and not P.V92_ADDED & set(P.v91_entries())
    reg = P.Path(P.__file__).resolve().parents[1] / "registry" / "datasets"
    assert not [d for d in P.V92_ADDED if not (reg / f"{d}.yaml").is_file()]
    if P.V92_LIST.is_file():                                   # the round's own list, where this machine has it
        assert set(P.v91_entries(P.V92_LIST)) == set(P.V92_ADDED)


def _mask_set(raw, n=16):
    (raw / "img").mkdir(parents=True)
    (raw / "msk").mkdir(parents=True)
    for i in range(n):
        scan(300 + i, size=(256, 192)).save(raw / "img" / f"s{i}.png")
        m = np.zeros((192, 256), np.uint8)
        m[20:60, 30:90] = 1
        m[100:150, 120:200] = 2
        Image.fromarray(m).save(raw / "msk" / f"s{i}.png")


def test_mask_items_outline_one_concept_and_answer_one_label(tmp_path):
    raw = tmp_path / "raw" / "toyset"
    _mask_set(raw)
    entry = _entry({"images_root": "img", "masks_root": "msk", "mask_values": {1: "liver", 2: "lesion_x"}, "min_area": 4,
                    "holdout_frac": 0.5}, [{"type": "detection"}, {"type": "grounded_mask"}], ["liver", "lesion_x"])
    entry["adapter"] = "image_mask"
    bank = yaml.safe_load(BANK.read_text())
    items, _, stats = P.assemble(entry, _clean(entry, raw), bank, tmp_path / "out", per_dataset=40, max_per_group=3,
                                 meta_n=0)
    seg = [i for i in items if route_task(i["task"]) == TaskKind.SEG_MULTI]
    det = [i for i in items if route_task(i["task"]) == TaskKind.DETECTION]
    # every record holds both classes, so each is balanced on its rarest label (build_shards.class_key; tie: name)
    assert seg and {i["answer"] for i in seg} == {"lesion x"}                    # one label, never a label set
    from eval.msv import label_set_item
    assert not any(label_set_item(i) for i in seg)                              # the MSV gate keeps every one
    assert det and all(i["gt_boxes"] == [[120, 100, 80, 50]] for i in det)
    assert abs(len(seg) - len(det)) <= 1                                         # tasks share the cap evenly


def test_clean_records_drops_hit_groups_unreadable_and_holdout_copies_of_training_images(tmp_path):
    raw = tmp_path / "raw" / "toyset"
    _make_imagefolder(raw)
    entry = _entry({"split_from": "dir", "holdout_frac": 0.3}, [{"type": "ungrounded_classification"}],
                   ["class_a", "class_b", "class_c"])
    recs = _clean(entry, raw)
    hold = [r for r in recs if r["split"] == "holdout"]
    train = [r for r in recs if r["split"] == "train"]
    Image.open(train[0]["image"]).save(hold[0]["image"])           # a training image leaked into the holdout
    hashed = P.hash_paths([r["image"] for r in recs], workers=1)
    hashed[train[1]["image"]] = (None, None)                       # unreadable
    shas = {hashed[r["image"]][0] for r in recs} - {None}
    hits = {s: (False, False) for s in shas}
    hits[hashed[train[2]["image"]][0]] = (True, False)             # reference hit
    hits[hashed[train[3]["image"]][0]] = (False, True)             # v9.1 training hit
    st = Counter()
    keep = P.clean_records(entry, recs, hashed, hits, st)
    gone = {train[1]["relpath"], train[2]["relpath"], train[3]["relpath"], hold[0]["relpath"]}
    assert {r["relpath"] for r in keep} == {r["relpath"] for r in recs} - gone
    assert st["unreadable"] == 1 and st["groups_dropped_ref_or_v91"] == 2
    assert st["holdout_groups_dropped_own_training_copy"] == 1
    entry["role"] = "msv_ood"                                      # evaluation-only: no own-training check
    keep2 = P.clean_records(entry, recs, hashed, hits, Counter())
    assert hold[0]["relpath"] in {r["relpath"] for r in keep2}


def test_hash_cache_round_trip(tmp_path):
    p = tmp_path / "a.png"
    scan(1, size=(96, 80)).save(p)
    sha, h = P.hash_paths([str(p)], workers=1)[str(p)]
    back = P._dec(P._enc(h))
    assert sha and back[1] == h[1] and back[2] == h[2] and np.array_equal(back[3], h[3])
    assert len(back[4]) == len(h[4])


def test_check_set_oversamples_large_entries(monkeypatch):
    entry = {"id": "big", "tasks": [{"type": "ungrounded_classification"}]}
    recs = [_rec(i, "train", f"g{i % 100}", "AB"[i % 2]) for i in range(1000)]
    assert P.check_set(entry, recs) is recs
    monkeypatch.setattr(P, "FULL_CHECK_MAX", 100)
    sub = P.check_set(entry, recs)
    assert P.PER_DATASET * P.OVERSAMPLE <= len(sub) < len(recs)


@pytest.mark.parametrize("n,p,se", [(2500, 0.07, 0.51), (2800, 0.05, 0.412)])
def test_counts_report_binomial_se(n, p, se):
    entries = {"d": {"metadata": {"modality": "ct"}, "source": {"download_group": "g"}}}
    items = [{"dataset_id": "d", "group": f"g{i}", "task": "classification | d", "proxy_rule": "holdout"}
             for i in range(n)]
    c = P.counts(items, [], entries)
    assert c["binomial_se_points"][str(p)] == pytest.approx(se, abs=0.002)
    assert c["items_for_se_0.5pt"]["0.07"] == 2604 and c["per_modality"] == {"ct": n}


def test_rule_text_names_the_rows_and_partial_checks():
    tr = {"id": "t"}
    assert P.rule_text(tr, Counter({"rule:train_split": 9, "checked": 9, "usable_records": 9})).startswith(
        "no holdout slice: training-split records only (9 rows")
    assert P.rule_text(tr, Counter({"split:holdout": 5, "rule:holdout": 5})) == "holdout slice only (5 rows)"
    mixed = P.rule_text(tr, Counter({"split:holdout": 5, "rule:holdout": 3, "rule:train_split": 7, "checked": 300,
                                     "usable_records": 80000}))
    assert "holdout slice first (3 rows)" in mixed and "(7 rows, unseen by v9.1-lineage models only)" in mixed
    assert "the 300 drafted candidates of 80000 records" in mixed
    assert P.rule_text({"id": "o", "role": "msv_ood"}, Counter()).startswith("role msv_ood")


def test_v91_list_is_the_frozen_v91_training_list():
    """v9/datasets_v9x.txt gains every later extension, so the builder reads the frozen v9.1 list (410 registry entries;
    comment lines ignored); extension 4's entries, which this proxy is made of, are not in it."""
    v91 = P.v91_entries()
    assert len(v91) == 410 == len(set(v91)) and P.V91_LIST.parent == P.Path(P.__file__).resolve().parent
    reg = P.Path(P.__file__).resolve().parents[1] / "registry" / "datasets"
    assert not [d for d in v91 if not (reg / f"{d}.yaml").is_file()]
    assert not {"hygd_gon", "octa500_disease", "chaksu_glaucoma", "bbbc005_focus", "pcst_texture_scale"} & set(v91)
    assert {"acdc_diagnosis", "riva_pap_smear_cells"} <= set(v91)


def test_v91_info_reads_the_verify_file_only_while_it_is_v91s(tmp_path, monkeypatch):
    import json
    (tmp_path / "list.txt").write_text("# frozen\na\nb\n")
    monkeypatch.setattr(P, "V91_LIST", tmp_path / "list.txt")
    monkeypatch.setattr(P.v91_entries, "__defaults__", (tmp_path / "list.txt",))
    monkeypatch.setattr(P, "V91_VERIFY", tmp_path / "verify.json")
    monkeypatch.setattr(P, "V91_FREEZE", tmp_path / "freeze.json")
    (tmp_path / "freeze.json").write_text(json.dumps({"rows": 7, "verify": {"frozen_full.jsonl_sha256": "abc"}}))
    (tmp_path / "verify.json").write_text(json.dumps({"per_dataset": {"a": {"rows": 3}, "b": {"rows": 4}}}))
    info = P.v91_info()
    assert info["verify"] == {"entries_with_rows": 2, "rows": 7} and info["freeze_rows"] == 7
    assert info["entries"] == 2 and info["frozen_full_sha256"] == "abc"
    (tmp_path / "verify.json").write_text(json.dumps({"per_dataset": {"a": {"rows": 3}, "b": {"rows": 4},
                                                                      "c_later": {"rows": 9}}}))
    assert "a later round's file" in P.v91_info()["verify"]["note"]


def test_v91_training_index_refuses_other_signatures(tmp_path, monkeypatch):
    """The v9.1 training index is the content the v9.1 MSV round matched against (V91_INDEX_KEY): a later round that
    re-signs a v9.1 entry under the same file names stops the build instead of matching against other images."""
    import hashlib
    import json
    rng = np.random.default_rng(0)
    (tmp_path / "list.txt").write_text("# frozen\nb\na\n")
    plan, sigs = {"chunk": 2, "datasets": {}}, tmp_path / "sigs"
    sigs.mkdir()
    packed = []
    for ds, n in (("a", 3), ("b", 1), ("c_later", 2)):
        plan["datasets"][ds] = {"n": n, "digest": f"d_{ds}"}
        for s in range(0, n, 2):
            k = min(2, n - s)
            lh = rng.integers(0, 256, (k, 128), dtype=np.uint8)
            np.savez(sigs / f"{ds}.{s:08d}.npz", ds_digest=np.array(f"d_{ds}"), ok=np.ones(k, bool),
                     ph=rng.integers(0, 2 ** 63, k, dtype=np.uint64), dh=rng.integers(0, 2 ** 63, k, dtype=np.uint64),
                     lh=lh)
            if ds != "c_later":
                packed.append(lh)
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    key = hashlib.sha1(np.ascontiguousarray(np.concatenate(packed)).tobytes()).hexdigest()[:20]
    for name, val in (("V91_LIST", tmp_path / "list.txt"), ("V91_PLAN", tmp_path / "plan.json"), ("V91_SIGS", sigs),
                      ("V91_SIGNS", tmp_path / "none"), ("V91_INDEX_KEY", key), ("V91_INDEX_ROWS", 4)):
        monkeypatch.setattr(P, name, val)
    monkeypatch.setattr(P.v91_entries, "__defaults__", (tmp_path / "list.txt",))
    idx, info = P.v91_training_index()
    assert len(idx) == 4 and info["entries"] == 2 and info["content_key"] == key and info["signs"] == "private"
    np.savez(sigs / "b.00000000.npz", ds_digest=np.array("d_b"), ok=np.ones(1, bool), ph=np.zeros(1, np.uint64),
             dh=np.zeros(1, np.uint64), lh=np.zeros((1, 128), np.uint8))          # b re-signed by a later round
    with pytest.raises(SystemExit, match="not v9.1's"):
        P.v91_training_index()


# --- unseen_v92 (rule S3'), drop, proof inputs, sharing disclosures -------------------------------------------------
def test_v92_training_list_is_the_frozen_sft_v92_entries():
    """unseen_v92 avoids the 427 entries with rows in sft/v92: v9.1's list plus extension 4, without the four v9x
    entries whose every group the reference dedup dropped (no training row)."""
    v92, v91 = P.v91_entries(P.V92_TRAIN_LIST), P.v91_entries()
    assert len(v92) == 427 == len(set(v92)) and P.V92_TRAIN_LIST.parent == P.Path(P.__file__).resolve().parent
    zero = {"cholec80_cvs_critical_view", "empiar_11759", "kather2016_crc_textures", "osteosarcoma_tumor_assessment"}
    assert set(v92) == (set(v91) | P.V92_ADDED) - zero
    assert not {"rxrx1_cell_type", "leon_ncct_stroke", "exodisc_anatomy", "shiraz_petct_lung"} & set(v92)
    assert P.training_entries(P.SETS["unseen_v92"]) == v92 and P.training_entries(P.SETS["unseen_v91"]) == v91
    assert P.SETS["unseen_v92"].per_dataset > P.SETS["unseen_v91"].per_dataset == P.PER_DATASET
    assert P.v91_info()["list"] == "data_engine/msv/v91_entries.txt"            # the repository copy, not a checkout's
    assert P.v92_info()["list"] == "data_engine/msv/v92_entries.txt"
    assert P.v92_info()["list_sha256"] == P._sha256(P.V92_TRAIN_LIST)


def test_v92_lineage_texts_and_selection_label():
    entries, ledger, src, state = _toy_registry()
    use, why = P.select_entries(entries, ledger, ["a_v91"], state, src, label="v9.2")
    assert use == ["c_new", "f_ood"] and why["b_sibling"].startswith("shares its source with v9.2 entries (a_v91")
    e = {"id": "t"}
    assert P.unseen_until(e, "train_split", "v9.2").endswith("(unseen by v9.1- and v9.2-lineage models: neither "
                                                             "trains the entry)")
    assert P.unseen_until(e, "holdout", "v9.2").startswith("source seen once a later data round trains t")
    assert P.unseen_until(e, "msv_ood", "v9.2") == "never trained (role msv_ood)"
    assert "v9.1-lineage models only" in P.unseen_until(e, "train_split")          # unseen_v91's rows keep their text
    st = Counter({"rule:train_split": 3, "checked": 3, "usable_records": 3})
    assert "neither trains the entry" in P.rule_text(e, st, "v9.2") and "v9.1-lineage models only" in P.rule_text(e, st)


def test_frozen_index_hashes_the_training_images_once_and_refuses_another_full_jsonl(tmp_path):
    import json
    freeze = tmp_path / "sft" / "vx"
    (freeze / "images" / "entry_a").mkdir(parents=True)
    paths = []
    for i in range(3):
        p = freeze / "images" / "entry_a" / f"{i}.png"
        scan(i + 1, size=(96, 80)).save(p)
        paths.append(str(p))
    full = freeze / "full.jsonl"
    full.write_text("".join(json.dumps({"images": [p]}) + "\n" for p in paths + paths[:1]))
    (freeze / "FREEZE_MANIFEST.json").write_text(json.dumps({"rows": 4, "verify": {
        "frozen_full.jsonl_sha256": P._sha256(full)}}))
    idx, info = P.frozen_index(freeze, tmp_path / "cache", workers=1)
    assert len(idx) == 3 and info["images"] == 3 and info["unreadable"] == 0 and set(idx.ref_id) == {"entry_a"}
    assert P.Path(info["cache"]).is_file()
    again, _ = P.frozen_index(freeze, tmp_path / "cache", workers=1)            # read back from the cache
    assert np.array_equal(again.lh, idx.lh) and np.array_equal(again.ph, idx.ph)
    assert P.match_hits(idx, [P._hash_file(paths[0])[2]]) == [True]             # a training image matches itself
    full.write_text(full.read_text() + json.dumps({"images": []}) + "\n")
    with pytest.raises(SystemExit, match="not the frozen"):
        P.frozen_index(freeze, tmp_path / "cache", workers=1)


def _write_rows(path, rows):
    import json
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_drop_removes_whole_groups_from_raw_and_filtered_files_only_under_the_lock(tmp_path):
    import json
    from eval.msv import Pair, pair_dropped, root_lock
    root, ps = tmp_path / "msv", P.SETS["unseen_v91"]
    d = root / ps.name
    rows = [{"id": f"x-{i}", "dataset_id": "x", "group": str(i % 3), "image": "/i.jpg"} for i in range(6)]
    meta = [{"id": f"x-{i}-meta", "dataset_id": "x", "group": str(i), "image": "/i.jpg"} for i in range(3)]
    _write_rows(d / "items.jsonl", rows)
    _write_rows(d / "items_f2.jsonl", [r for r in rows if r["group"] != "2"])     # the reference filter dropped group 2
    _write_rows(d / "metadata_items.jsonl", meta)
    _write_rows(d / "metadata_items_f2.jsonl", meta)
    (d / "manifest.json").write_text("{}")
    (root / ".msv.lock").touch()
    before = (d / "items_f2.jsonl").read_bytes()
    with pytest.raises(SystemExit, match="lock is free"):
        P.drop_groups(root, ps, [("x", "1")], "test")
    assert (d / "items_f2.jsonl").read_bytes() == before
    with root_lock(root):
        assert P.drop_groups(root, ps, [("x", 1)], "near-cutoff training match") == 0
    ids = lambda n: [json.loads(x)["id"] for x in (d / n).read_text().splitlines()]       # noqa: E731
    assert ids("items.jsonl") == ["x-0", "x-2", "x-3", "x-5"] and ids("items_f2.jsonl") == ["x-0", "x-3"]
    assert ids("metadata_items.jsonl") == ids("metadata_items_f2.jsonl") == ["x-0-meta", "x-2-meta"]
    assert (d / "items_f2.jsonl").read_bytes() == b"".join(x for x in before.splitlines(keepends=True)
                                                           if b'"group": "1"' not in x)
    removed = json.loads((d / "manifest.json").read_text())["removed"][0]
    assert removed["groups"] == [["x", "1"]] and removed["rows"]["items.jsonl"] == ["x-1", "x-4"]
    assert removed["rows"]["metadata_items_f2.jsonl"] == ["x-1-meta"] and removed["reason"].startswith("near-cutoff")
    pair = Pair(ps.name, d / "items.jsonl", d / "items_f2.jsonl")
    assert pair_dropped(pair) == {("x", "2")}                     # the filter's drop stays visible, group 1 is not one


def test_drop_reaches_an_ordinary_msv_set_directory(tmp_path):
    """2026-12-07 (new_v9_ext4, freiburg_specular_gradability group 71887): `drop --set <name>` also removes whole groups
    from an ordinary MSV set directory (built by v9/msv_v9.py, not a proxy set): every raw / filtered pair of that set
    loses the rows, the removal is recorded in its manifest.json, other sets and image files are untouched, and a set
    without a manifest or with an item file outside a pair is refused (no copy of a dropped row may stay)."""
    import json
    from eval.msv import Pair, pair_dropped, root_lock
    root = tmp_path / "msv"
    d, other = root / "new_x_ext4", root / "new_x_ext3"
    rows = [{"id": f"f-{i}", "dataset_id": "f", "group": str(i % 3), "image": f"/img/{i}.jpg"} for i in range(6)]
    meta = [{"id": f"f-{i}-meta", "dataset_id": "f", "group": str(i), "image": "/img/m.jpg"} for i in range(3)]
    for s in (d, other):
        _write_rows(s / "items.jsonl", rows)
        _write_rows(s / "items_f2.jsonl", [r for r in rows if r["group"] != "2"])   # the reference filter dropped group 2
        _write_rows(s / "metadata_items.jsonl", meta)
        _write_rows(s / "metadata_items_f2.jsonl", meta)
        (s / "manifest.json").write_text(json.dumps({"builder": "v9/msv_v9.py", "n_items": 6}))
    (d / "images").mkdir()
    (d / "images" / "x.jsonl").write_text("not an item file\n")      # image folders are never item files
    (root / ".msv.lock").touch()
    before = {p.name: p.read_bytes() for p in other.iterdir()}
    with pytest.raises(SystemExit, match="lock is free"):
        P.drop_groups(root, "new_x_ext4", [("f", "1")], "test")
    with root_lock(root):
        assert P.main(["drop", "--set", "new_x_ext4", "--root", str(root), "--group", "f", "1",
                       "--reason", "matches frozen training images near the long-hash cutoff"]) == 0
    ids = lambda n: [json.loads(x)["id"] for x in (d / n).read_text().splitlines()]       # noqa: E731
    assert ids("items.jsonl") == ["f-0", "f-2", "f-3", "f-5"] and ids("items_f2.jsonl") == ["f-0", "f-3"]
    assert ids("metadata_items.jsonl") == ids("metadata_items_f2.jsonl") == ["f-0-meta", "f-2-meta"]
    man = json.loads((d / "manifest.json").read_text())
    assert man["builder"] == "v9/msv_v9.py" and man["n_items"] == 6                # the build record is kept as it was
    (removed,) = man["removed"]
    assert removed["groups"] == [["f", "1"]] and removed["reason"].startswith("matches frozen training images")
    assert removed["rows"] == {"items.jsonl": ["f-1", "f-4"], "items_f2.jsonl": ["f-1", "f-4"],
                               "metadata_items.jsonl": ["f-1-meta"], "metadata_items_f2.jsonl": ["f-1-meta"]}
    assert pair_dropped(Pair("new_x_ext4", d / "items.jsonl", d / "items_f2.jsonl")) == {("f", "2")}
    assert {p.name: p.read_bytes() for p in other.iterdir()} == before                  # other sets keep their rows
    assert (d / "images" / "x.jsonl").read_text() == "not an item file\n"
    _write_rows(other / "items_det.jsonl", rows)                                      # a raw file without a filtered copy
    (root / "no_manifest").mkdir()
    _write_rows(root / "no_manifest" / "items.jsonl", rows)
    _write_rows(root / "no_manifest" / "items_f2.jsonl", rows)
    with root_lock(root):
        for name, why in (("new_x_ext3", "raw / filtered pair"), ("no_manifest", "no manifest.json"),
                          ("work", "not an MSV set directory"), ("../msv", "not an MSV set directory"),
                          ("missing", "not an MSV set directory")):
            with pytest.raises(SystemExit, match=why):
                P.drop_groups(root, name, [("f", "0")], "test")
    assert ids("items.jsonl") == ["f-0", "f-2", "f-3", "f-5"]
    with pytest.raises(SystemExit):
        P.main(["summarize", "--set", "new_x_ext4", "--root", str(root)])              # only drop takes such a set


def test_drop_rewrites_named_unpaired_raw_files_of_an_ordinary_set(tmp_path):
    """2026-12-10 (v1cu, cholecseg8k video24): v1cu holds items_hard.jsonl, the pre-filter source of the pair
    items_hard_f.jsonl / items_hard_f_f2.jsonl, with no filtered copy of its own. drop still refuses a set with an
    unpaired item file, unless the operator names every such raw file with --unpaired; a named file loses the same rows
    as the pairs (no copy of a dropped row stays), kept lines stay byte for byte, the manifest records it, and a name
    that is not an unpaired raw item file of the set (a pair's file, a filtered file, a missing or nested name) is
    refused before anything is written. A proxy set takes no --unpaired."""
    import json
    from eval.msv import root_lock
    root = tmp_path / "msv"
    d = root / "v1x"
    rows = [{"id": f"c-{i}", "dataset_id": "c", "group": f"video{i % 3}", "image": f"/img/{i}.jpg"} for i in range(6)]
    meta = [{"id": f"c-{i}-meta", "dataset_id": "c", "group": f"video{i}", "image": "/img/m.jpg"} for i in range(3)]
    _write_rows(d / "items.jsonl", rows)
    _write_rows(d / "items_f2.jsonl", rows)
    _write_rows(d / "items_hard.jsonl", rows)                                         # unpaired: no items_hard_f2.jsonl
    _write_rows(d / "items_hard_f.jsonl", rows[:5])                                   # an older filter's output
    _write_rows(d / "items_hard_f_f2.jsonl", rows[:5])
    _write_rows(d / "metadata_items.jsonl", meta)
    _write_rows(d / "metadata_items_f2.jsonl", meta)
    (d / "manifest.json").write_text(json.dumps({"n_items": 6}))
    _write_rows(root / "other" / "items.jsonl", rows)                                 # another set keeps its rows
    (root / "other" / "manifest.json").write_text("{}")
    (root / ".msv.lock").touch()
    snap = lambda s: {p.name: p.read_bytes() for p in (root / s).iterdir() if p.is_file()}   # noqa: E731
    before, other = snap("v1x"), snap("other")
    cmd = ["drop", "--set", "v1x", "--root", str(root), "--group", "c", "video1", "--reason", "official test video"]
    with root_lock(root):
        with pytest.raises(SystemExit, match="raw / filtered pair"):                    # not named: refused as before
            P.main(cmd)
        for bad in ("items_hard_f.jsonl", "items_hard_f_f2.jsonl", "items_f2.jsonl", "manifest.json", "missing.jsonl",
                    "../v1x/items_hard.jsonl", "other/items.jsonl"):
            with pytest.raises(SystemExit, match="--unpaired"):
                P.main(cmd + ["--unpaired", bad])
        with pytest.raises(SystemExit, match="--unpaired"):
            P.drop_groups(root, P.SETS["unseen_v91"], [("c", "video1")], "test", unpaired=["items_hard.jsonl"])
        assert snap("v1x") == before                                                  # every refusal wrote nothing
        assert P.main(cmd + ["--unpaired", "items_hard.jsonl"]) == 0
    with pytest.raises(SystemExit, match="lock is free"):
        P.drop_groups(root, "v1x", [("c", "video0")], "test", unpaired=["items_hard.jsonl"])
    after = snap("v1x")
    for name in ("items.jsonl", "items_f2.jsonl", "items_hard.jsonl", "items_hard_f.jsonl", "items_hard_f_f2.jsonl",
                 "metadata_items.jsonl", "metadata_items_f2.jsonl"):
        assert after[name] == b"".join(x for x in before[name].splitlines(keepends=True) if b'"video1"' not in x)
    man = json.loads(after["manifest.json"])
    (removed,) = man["removed"]
    assert man["n_items"] == 6 and removed["groups"] == [["c", "video1"]]
    assert removed["unpaired"] == ["items_hard.jsonl"] and "never scored" in removed["how"]
    assert removed["rows"] == {"items.jsonl": ["c-1", "c-4"], "items_f2.jsonl": ["c-1", "c-4"],
                               "items_hard.jsonl": ["c-1", "c-4"], "items_hard_f.jsonl": ["c-1", "c-4"],
                               "items_hard_f_f2.jsonl": ["c-1", "c-4"], "metadata_items.jsonl": ["c-1-meta"],
                               "metadata_items_f2.jsonl": ["c-1-meta"]}
    assert snap("other") == other


def test_shared_rows_and_disclosures(tmp_path):
    root = tmp_path / "msv"
    o = [{"id": "o-1", "dataset_id": "o", "group": "1"}, {"id": "o-2", "dataset_id": "o", "group": "2"}]
    for s, rows in (("ood_v1", o), ("ood_v2", [{"id": "w-1", "dataset_id": "w", "group": "1"}]),
                    ("new_x", [{"id": "n-9", "dataset_id": "n", "group": "9"}])):
        _write_rows(root / s / "items.jsonl", rows)
        _write_rows(root / s / "items_f2.jsonl", rows)
    task = "classification | o"
    items = [{"id": "o-1", "dataset_id": "o", "group": "1", "proxy_rule": "msv_ood", "task": task, "answer": "a",
              "options": ["A) a", "B) None of the above"]},
             {"id": "o-3", "dataset_id": "o", "group": "2", "proxy_rule": "msv_ood", "task": task, "answer": "b",
              "options": ["A) c", "B) b", "C) None of the above"]},
             {"id": "t-1", "dataset_id": "t", "group": "1", "proxy_rule": "holdout", "task": task, "answer": "b",
              "options": ["A) a", "B) b"]}]
    meta = [{"id": "w-1", "dataset_id": "w", "group": "1", "proxy_rule": "msv_ood"}]
    sh = P.shared_with_sets(root, "unseen_vx", items, meta)
    assert sh["ood_v1"] == {"pass1_ids": 1, "pass2_ids": 0, "groups": 2, "entries": ["o"]}
    assert sh["ood_v2"] == {"pass1_ids": 0, "pass2_ids": 1, "groups": 1, "entries": ["w"]}
    assert sh["ood_v1+ood_v2"] == {"pass1_ids": 1, "pass2_ids": 1, "groups": 3, "entries": ["o", "w"]}
    assert "new_x" not in sh
    entries = {d: {"metadata": {"modality": "ct"}, "source": {"download_group": d}} for d in "otw"}
    c = P.counts(items, meta, entries)
    assert c["two_option_items_answer_A"] == 1 and c["two_option_items_by_dataset"] == {"o": 1, "t": 1}
    text = P.disclosures({"shared_with_other_sets": sh, "filtered": c}, items + meta)
    assert text["msv_ood_entries"].startswith("the 2 msv_ood entries (o, w) are the entries of ood_v1/ood_v2: 1 Pass-1 "
                                              "items and 1 Pass-2 items")
    assert "ood_v1: 1 / 0 / 2; ood_v2: 0 / 1 / 1" in text["msv_ood_entries"] and "shared_rows" not in text
    assert text["two_option_items"].startswith("1 two-option items always answer 'A)'")


def test_class_shares_cap_each_class_at_its_equal_share_of_the_quota():
    cells = {"ungrounded_classification": {"A": [_rec(i, "train", f"a{i}", "A") for i in range(50)],
                                           "B": [_rec(100 + i, "train", f"b{i}", "B") for i in range(5)],
                                           "C": [_rec(200 + i, "train", f"c{i}", "C") for i in range(50)]}}
    shares = P.class_shares(cells, 60)
    assert shares == {"ungrounded_classification": 20}
    assert Counter(c for _, c, _ in P.draft(cells, 3, None, shares)) == {"A": 20, "B": 5, "C": 20}
    assert Counter(c for _, c, _ in P.draft(cells, 3, 60)) == {"A": 28, "B": 5, "C": 27}   # unseen_v91: big classes fill
    two = {**cells, "detection": {"A": [_rec(300 + i, "train", f"d{i}", "A", "detection") for i in range(40)]}}
    assert P.class_shares(two, 60) == {"ungrounded_classification": 10, "detection": 30}
    assert P.SETS["unseen_v92"].class_share and not P.SETS["unseen_v91"].class_share
