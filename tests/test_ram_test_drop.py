"""The committed RAM drop list (data_engine/registry/ram_test_drop.json, written by data_engine/decontam/stage_ram_test.py
crop while the ram_test reference images were on disk) against the five RAM registry entries (ram_w600_* and
ram_h1200_*, registered on the RAM builder's branch): every entry of the list is a registry entry of its release, the
dropped groups follow the entries' patient grouping, and the training_exclude patterns of the list find exactly the
dropped groups in the entries' compact caches (when present)."""
import json
import re

import pytest

from data_engine.decontam import stage_ram_test as S
from data_engine.fetch_lists import ram_test_reference as F
from data_engine.registry.ledger import load_entries


def _drop() -> dict:
    return json.loads(S.DROP_LIST.read_text())


def test_drop_list_entries_are_the_ram_registry_entries():
    entries, d = load_entries(), _drop()
    assert set(d["entries"]) == set(F.ENTRIES)
    for eid, e in d["entries"].items():
        reg = entries[eid]
        rel = F.RELEASES[e["release"]]
        assert eid in rel["entries"] and reg["source"]["download_group"] == rel["group"]
        assert reg["split"]["group_key"] == "patient_id"
        hf = [r for r in reg["source"]["download"] if r.get("method") == "hf"]
        assert hf and all(r["ref"] == rel["repo"] and r["revision"] == rel["revision"] for r in hf)


def test_dropped_groups_follow_each_release_grouping():
    d = _drop()
    for eid, e in d["entries"].items():
        pat = {"RAM-W600": r"\d{4}", "RAM-H1200-v1": r"[A-Z0-9]+_P\d{4}"}[e["release"]]
        assert all(re.fullmatch(pat, g) for g in e["groups"]), eid
    w = {g for e in d["entries"].values() if e["release"] == "RAM-W600" for g in e["groups"]}
    h = {g for e in d["entries"].values() if e["release"] == "RAM-H1200-v1" for g in e["groups"]}
    assert w | h <= set(d["ids"])                       # ids also hold matched groups without a record today


def test_training_exclude_patterns_find_the_dropped_groups_in_the_caches():
    from data_engine.build_shards import _ids_in
    from data_engine.decontam.staging import cache_split_records
    d, ids = _drop(), set(_drop()["ids"])
    seen = 0
    for eid, e in d["entries"].items():
        recs, _ = cache_split_records(eid)
        if recs is None:
            continue
        seen += 1
        pat = re.compile(d["training_exclude_patterns"][e["release"]])
        hit = {r["group"] for r in recs if _ids_in(r, pat) & ids}
        assert hit == set(e["groups"]), eid
        assert set(e["records"]) <= {r["relpath"] for r in recs if r["group"] in hit}, eid
    if not seen:
        pytest.skip("no RAM compact cache on this machine")
