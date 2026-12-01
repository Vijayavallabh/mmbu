"""HPA composite dedup (registry hpa_public_subcellular notes 'Composite dedup plan'): the composite mode of
data_engine/fetch_lists/hpa_public_images.py (exact composite pattern, training fields only, the ledger gate before every
request, the dedup-only folder, the log outside the raw dir), data_engine/decontam/hpa_composite_dedup.py (hashing
exactly as Deduper hashes a training image, whole-gene drops on a hit and single-field drops for a missing or unreadable
composite through build_shards' Deduper rule, the drop list outside git with training ids only, the guarded deletion and
its confirmation), the adapter that applies the pinned drop list (data_engine/adapters/custom/hpa_public.py), plus the
registry wiring (hold lifted, adapter_args.composite_dedup) and the committed lists."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import hpa_public as A
from data_engine.decontam import hpa_composite_dedup as D
from data_engine.decontam.hashing import hash_image
from data_engine.decontam.index import Deduper, RefIndex, _hash_one, open_image
from data_engine.fetch_lists import hpa_public_images as fl
from data_engine.guard import ComplianceError
from tests.test_hpa_public_adapter import KEPT, NATIVES, entry as adapter_entry, make_raw
from tests.test_hpa_public_images import JPEG, FakeHost, gate_recording

TRAIN = ["1/101_A2_1", "1/101_A2_2", "2/102_B3_1"]
GENES = {"1/101_A2_1": "ENSG00000000001", "1/101_A2_2": "ENSG00000000001", "2/102_B3_1": "ENSG00000000002"}


def _h(gene: str) -> float:
    return int(hashlib.sha1(f"hpa_public::{gene}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def split_entry() -> dict:
    """The synthetic adapter entry with a holdout_frac that puts some of its genes on each side."""
    e = adapter_entry()
    hs = sorted(_h(f"ENSG0000000000{i}") for i in (1, 2, 3, 4))
    e["adapter_args"]["holdout_frac"] = (hs[1] + hs[2]) / 2
    return e


def channel_list(raw: Path) -> dict:
    return {"fields": list(KEPT), "tables": {n: {"bytes": (raw / n).stat().st_size, "sha256": "x"}
                                             for n in ("subcell_image_umap_features.tsv", "subcellular_location.tsv")}}


def plan_of(field_gene: dict) -> dict:
    return {"entry": fl.ENTRY, "host": fl.HOST, "kind": "composites", "field_gene": dict(field_gene),
            "tables": {}}


# ---- composite mode of the list fetcher -------------------------------------------------------------------------------
def test_composite_url_pattern_accepts_only_listed_training_composites():
    url = fl.composite_url("1/101_A2_1")
    assert url == "https://images.proteinatlas.org/1/101_A2_1_blue_red_green.jpg"
    assert fl.check_composite_url(url, set(TRAIN)) == "1/101_A2_1"
    assert fl.composite_out_path(Path("/r"), url) == Path("/r/_dedup_only/composites/1/101_A2_1_blue_red_green.jpg")
    for bad in ("https://images.proteinatlas.org/1/101_A2_1_green.jpg",            # channel files: channel mode only
                "https://images.proteinatlas.org/1/101_A2_1_blue.jpg",
                "https://images.proteinatlas.org/1/101_A2_1_red.jpg",
                "https://images.proteinatlas.org/1/101_A2_1_red_green.jpg",
                "https://images.proteinatlas.org/1/101_A2_1_blue_red_green.tif",
                "https://images.proteinatlas.org/1/if_selected.jpg",
                "http://images.proteinatlas.org/1/101_A2_1_blue_red_green.jpg",
                "https://images.proteinatlas.org.example.com/1/101_A2_1_blue_red_green.jpg",
                "https://images.proteinatlas.org/9/909_A1_1_blue_red_green.jpg",     # not listed (e.g. a holdout field)
                "https://images.proteinatlas.org/1/101_A2_1_blue_red_green.jpg?x=1",
                "https://images.proteinatlas.org/../1/101_A2_1_blue_red_green.jpg"):
        with pytest.raises(ValueError):
            fl.check_composite_url(bad, set(TRAIN))
    with pytest.raises(ValueError):                                       # and the channel mode refuses composites
        fl.check_url(url, set(TRAIN))


def test_composite_fetch_gates_every_request_and_logs_outside_raw(tmp_path):
    raw, state = tmp_path / "raw", tmp_path / "state"
    raw.mkdir()
    events = []
    host = FakeHost(events=events, status={fl.composite_url(TRAIN[2]): 404})
    urls = fl.composite_urls_of(TRAIN)
    res = fl.fetch_all(urls, set(TRAIN), raw, gate_recording(events), get=host, interval=0.0, sleep=lambda s: None,
                       check=fl.check_composite_url, out_path=fl.composite_out_path, log_path=state / fl.COMPOSITE_LOG,
                       est_bytes_per_url=fl.EST_BYTES_PER_COMPOSITE)
    assert res["fetched_now"] == 2 and res["missing_404"] == 1 and res["fetch_log"] == str(state / fl.COMPOSITE_LOG)
    gated = set()
    for kind, url in events:
        if kind == "gate":
            gated.add(url)
        else:
            assert url in gated
    on_disk = sorted(p.relative_to(raw).as_posix() for p in raw.rglob("*") if p.is_file())
    assert on_disk == [f"_dedup_only/composites/{f}_blue_red_green.jpg" for f in TRAIN[:2]]
    log = [json.loads(x) for x in (state / fl.COMPOSITE_LOG).read_text().splitlines()]
    assert sorted(r["status"] for r in log) == ["missing", "ok", "ok"]
    host2 = FakeHost()
    with pytest.raises(ValueError):                                       # an unlisted URL stops the run unrequested
        fl.fetch_all(urls + ["https://images.proteinatlas.org/9/909_A1_1_blue_red_green.jpg"], set(TRAIN), raw,
                     gate_recording([]), get=host2, interval=0.0, check=fl.check_composite_url,
                     out_path=fl.composite_out_path, log_path=state / fl.COMPOSITE_LOG)
    assert host2.calls == []
    with pytest.raises(fl.RefusedRun):                                    # a gate refusal requests nothing
        fl.fetch_all(urls, set(TRAIN), tmp_path / "raw2", gate_recording([], refuse=set(urls)), get=host2,
                     interval=0.0, workers=1, check=fl.check_composite_url, out_path=fl.composite_out_path,
                     log_path=state / "x.jsonl")
    assert host2.calls == []


def test_build_composite_list_keeps_training_fields_only(tmp_path):
    raw = make_raw(tmp_path)
    e = split_entry()
    ctx = fl.holdout_context(e, raw)
    plan = fl.build_composite_list(e, raw, channel_list(raw), cache_relpaths=None)
    from data_engine.adapters.custom import hpa_public as A
    fields = A.load_selection(raw, e["adapter_args"], set(NATIVES), Counter())
    train = [f for f in fields if ctx.assign(f.gene) == "train"]
    assert 0 < len(train) < len(fields)
    assert plan["field_gene"] == {f.prefix: f.gene for f in train}
    assert plan["holdout"]["holdout_fields_never_listed"] == len(fields) - len(train)
    assert plan["counts"]["fields"] == len(train) and plan["kind"] == "composites"
    assert fl.build_composite_list(e, raw, channel_list(raw), {f"images/{f.prefix}" for f in train})["field_gene"]
    with pytest.raises(ValueError, match="compact cache"):
        fl.build_composite_list(e, raw, channel_list(raw), {f"images/{f.prefix}" for f in fields})
    short = channel_list(raw)
    short["fields"] = short["fields"][1:]
    with pytest.raises(ValueError, match="not on the channel list"):
        fl.build_composite_list(e, raw, short, cache_relpaths=None)
    fl.write_composite_list(plan, tmp_path / "c.json")
    assert fl.load_composite_list(tmp_path / "c.json")["field_gene"] == plan["field_gene"]
    fl.check_training_only(plan, e, raw)
    e2 = adapter_entry()
    e2["adapter_args"]["holdout_frac"] = 1.0                              # every gene becomes holdout: refused
    with pytest.raises(ValueError, match="holdout fields now"):
        fl.check_training_only(plan, e2, raw)


def test_fetch_composites_end_to_end_logs_one_summary_line(tmp_path):
    raw = make_raw(tmp_path)
    e = split_entry()
    plan = fl.build_composite_list(e, raw, channel_list(raw), cache_relpaths=None)
    lst = tmp_path / "c.json"
    fl.write_composite_list(plan, lst)
    events, host = [], FakeHost()
    res = fl.fetch_composites(e, raw, gate=gate_recording(events), get=host, interval=0.0, state_dir=tmp_path / "s",
                              list_path=lst, sleep=lambda s: None)
    assert res["fetched_now"] == len(plan["field_gene"]) == len(host.calls)
    line = json.loads((raw / "download_log.jsonl").read_text().splitlines()[-1])
    assert line["event"] == "dedup_only_fetch" and line["files"][0]["kind"] == "composites"
    assert line["files"][0]["list"] == f"data_engine/fetch_lists/{fl.COMPOSITE_OUT.name}"
    assert line["deferred"] == [] and line["human_actions"] == [] and "deleted after hashing" in line["files"][0]["purpose"]
    assert all(fl.COMPOSITE_RE.match(u) for u in host.calls)


# ---- dedup module -------------------------------------------------------------------------------------------------
def _composite(path: Path, seed: int, size: int = 96) -> None:
    """A smooth random RGB field (independent structure per seed, so two seeds never match)."""
    rng = np.random.default_rng(100 + seed)
    small = rng.integers(0, 255, (12, 12, 3), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(small).resize((size, size), Image.BICUBIC).save(path, quality=95)


def staged(tmp_path, missing=(), unreadable=(), pending=()):
    """raw with composites of TRAIN, a fetch log with their sha256 (an HTTP 404 record for `missing`, no record and no
    file for `pending`), and the plan."""
    raw, state = tmp_path / "raw", tmp_path / "state"
    raw.mkdir()
    state.mkdir()
    plan = plan_of(GENES)
    with open(state / fl.COMPOSITE_LOG, "w") as f:
        for i, fld in enumerate(TRAIN):
            p = D.composite_path(raw, fld)
            if fld in pending:
                continue
            if fld in missing:
                f.write(json.dumps({"url": fl.composite_url(fld), "status": "missing", "error": "HTTP 404"}) + "\n")
                continue
            _composite(p, i)
            if fld in unreadable:
                p.write_bytes(b"\xff\xd8 broken")
            f.write(json.dumps({"url": fl.composite_url(fld), "status": "ok",
                                "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}) + "\n")
    return raw, state, plan


def test_hash_composites_like_deduper_in_batches(tmp_path):
    raw, state, plan = staged(tmp_path, missing=[TRAIN[1]], pending=[TRAIN[2]])
    got = D.hash_composites(raw, plan, state, workers=1)
    assert (got["listed"], got["hashed_now"], got["ok"], got["missing"], got["pending"]) == (3, 1, 1, 1, 1)
    s = D.load_sigs(state / D.SIGS, plan)
    assert list(s["relpath"]) == [f"images/{f}" for f in TRAIN] and list(s["group"]) == [GENES[f] for f in TRAIN]
    assert list(s["status"]) == ["ok", "missing", "pending"] and fl.covered_fields(plan, state) == set(TRAIN[:2])
    with pytest.raises(ValueError, match="not hashed yet"):                # no match while a field is pending
        D.match(raw, plan, s, _index_of([Image.new("RGB", (32, 32))]))
    _composite(D.composite_path(raw, TRAIN[2]), 2)                         # a later batch: no fetch-log record yet
    with pytest.raises(ValueError, match="fetch log"):
        D.hash_composites(raw, plan, state, workers=1)
    with open(state / fl.COMPOSITE_LOG, "a") as f:
        f.write(json.dumps({"url": fl.composite_url(TRAIN[2]), "status": "ok",
                            "sha256": hashlib.sha256(D.composite_path(raw, TRAIN[2]).read_bytes()).hexdigest()}) + "\n")
    D.composite_path(raw, TRAIN[0]).unlink()                               # hashed earlier: not needed again
    got = D.hash_composites(raw, plan, state, workers=1)
    assert (got["hashed_now"], got["ok"], got["pending"]) == (1, 2, 0)
    s = D.load_sigs(state / D.SIGS, plan)
    hs = D.candidate_hashes_of(s)
    assert hs[1] is None and list(s["status"]) == ["ok", "missing", "ok"]
    _composite(D.composite_path(raw, TRAIN[0]), 0)                         # same pixels as the first batch
    for i in (0, 2):                                                       # exactly Deduper's per-image hashing
        ref = _hash_one((open_image, str(D.composite_path(raw, TRAIN[i]))))
        assert hs[i][1:3] == ref[1:3] and np.array_equal(hs[i][3], ref[3])
        assert [v[1:3] for v in hs[i][4]] == [v[1:3] for v in ref[4]]
    with pytest.raises(ValueError, match="another composite list"):
        D.load_sigs(state / D.SIGS, plan_of({**GENES, "3/103_C1_1": "ENSG00000000003"}))


def test_fetch_composites_skips_fields_the_signatures_cover(tmp_path):
    raw = make_raw(tmp_path)
    e = split_entry()
    plan = fl.build_composite_list(e, raw, channel_list(raw), cache_relpaths=None)
    lst, state = tmp_path / "c.json", tmp_path / "s"
    fl.write_composite_list(plan, lst)
    first = list(plan["field_gene"])[:1]
    host = FakeHost(status={fl.composite_url(f): 404 for f in first})
    fl.fetch_composites(e, raw, gate=lambda u: None, get=host, interval=0.0, state_dir=state, list_path=lst,
                        sleep=lambda s: None)
    got = D.hash_composites(raw, plan, state, workers=1)                   # FakeHost bodies decode as unreadable
    assert got["missing"] == 1 and got["pending"] == 0
    D.delete_composites(raw, plan, state)
    assert not (raw / fl.COMPOSITE_DIR).exists()
    host2 = FakeHost()
    res = fl.fetch_composites(e, raw, gate=lambda u: None, get=host2, interval=0.0, state_dir=state, list_path=lst,
                              sleep=lambda s: None)
    assert host2.calls == [] and res["covered_by_signatures"] == len(plan["field_gene"]) and res["urls"] == 0


def _index_of(images: list[Image.Image]) -> RefIndex:
    rows = []
    for k, im in enumerate(images):
        for name, ph, dh, lh in hash_image(im, reference=True):
            rows.append(("toyset", f"ref{k}", name, ph, dh, lh))
    return RefIndex.from_rows(rows)


def test_match_drops_whole_genes_and_counts_only(tmp_path):
    raw, state, plan = staged(tmp_path)
    D.hash_composites(raw, plan, state, workers=1)
    sigs = D.load_sigs(state / D.SIGS, plan)
    # reference: a rotated copy of field 1's composite (gene 1); gene 2's composite matches nothing
    rot = Image.open(D.composite_path(raw, TRAIN[1])).convert("RGB").transpose(Image.Transpose.ROTATE_90)
    other = Image.fromarray(np.random.default_rng(9).integers(0, 255, (96, 96, 3), dtype=np.uint8))
    index = _index_of([rot, other])
    got = D.match(raw, plan, sigs, index)
    assert got["genes"] == ["ENSG00000000001"] and got["fields"] == []
    c = got["counts"]
    assert (c["image_hits"], c["image_hits_only_dihedral_rows"], c["genes_dropped"], c["fields_dropped_with_their_gene"],
            c["fields_dropped_alone"], c["records_dropped"], c["records_kept"]) == (1, 1, 1, 2, 0, 2, 1)
    recs = [{"dataset_id": D.ENTRY, "group": GENES[f], "image": str(D.composite_path(raw, f)), "relpath": f"images/{f}"}
            for f in TRAIN]
    kept = Deduper(index).filter(recs)                                    # the same decision as build_shards' Deduper
    assert {r["group"] for r in kept} == {"ENSG00000000002"}
    assert "toyset" not in json.dumps(got) and "ref0" not in json.dumps(got)


def test_missing_or_unreadable_composite_drops_its_field_only(tmp_path):
    raw, state, plan = staged(tmp_path, missing=[TRAIN[1]], unreadable=[TRAIN[2]])
    D.hash_composites(raw, plan, state, workers=1)
    sigs = D.load_sigs(state / D.SIGS, plan)
    other = Image.fromarray(np.random.default_rng(9).integers(0, 255, (96, 96, 3), dtype=np.uint8))
    got = D.match(raw, plan, sigs, _index_of([other]))
    assert got["genes"] == [] and got["fields"] == [TRAIN[1], TRAIN[2]]   # gene 1 keeps its other field
    c = got["counts"]
    assert (c["composites_missing"], c["composites_unreadable"], c["image_hits"], c["records_dropped"]) == (1, 1, 0, 2)
    recs = [{"dataset_id": D.ENTRY, "group": GENES[f], "image": str(D.composite_path(raw, f)), "relpath": f"images/{f}"}
            for f in TRAIN]
    assert [r["relpath"] for r in Deduper(_index_of([other])).filter(recs)] == [f"images/{TRAIN[0]}"]  # same rule
    # a field whose gene has a hit is dropped with the gene, not listed alone
    ref = Image.open(D.composite_path(raw, TRAIN[0])).convert("RGB")
    got = D.match(raw, plan, sigs, _index_of([ref]))
    assert got["genes"] == ["ENSG00000000001"] and got["fields"] == [TRAIN[2]]


def test_write_drop_list_training_ids_only_and_pin(tmp_path):
    plan = plan_of(GENES)
    path = tmp_path / "state" / D.DROP_LIST
    pin = D.write_drop_list({"genes": ["ENSG00000000001"], "fields": [TRAIN[2]]}, plan, path)
    assert pin == {"drop_list": D.DROP_LIST, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}   # no count
    d = json.loads(path.read_text())
    assert (d["genes"], d["fields"], d["list_sha256"]) == (["ENSG00000000001"], [TRAIN[2]], D.list_digest(plan))
    for bad in ({"genes": ["ENSG00000000009"], "fields": []},             # not a listed training gene
                {"genes": ["toyset:ref0"], "fields": []},
                {"genes": [], "fields": ["9/909_A1_1"]},                    # not a listed training field
                {"genes": ["ENSG00000000001"], "fields": [TRAIN[0]]}):      # field of a gene dropped whole
        with pytest.raises(ValueError, match="refused"):
            D.write_drop_list(bad, plan, tmp_path / "bad.json")
    text = path.read_text()
    assert "reference_hashes" not in text and ".npz" not in text and "toyset" not in text


def _all_train_entry(state: Path, pin: dict | None) -> dict:
    e = adapter_entry()
    e["adapter_args"]["holdout_frac"] = 0.0                               # every synthetic gene on the train side
    if pin is not None:
        e["adapter_args"]["composite_dedup"] = {**pin, "dir": str(state)}
    return e


def test_adapter_applies_the_pinned_drop_list(tmp_path):
    raw = make_raw(tmp_path)
    state = tmp_path / "state"
    gene1 = "ENSG00000000001"                                              # fields 1/10_A1_1 and 1/10_A1_2
    plan = plan_of({"1/10_A1_1": gene1, "1/10_A1_2": gene1, "2/11_B2_1": "ENSG00000000002",
                    "3/12_C3_1": "ENSG00000000003", "4/13_D4_1": "ENSG00000000004"})
    pin = D.write_drop_list({"genes": [gene1], "fields": ["3/12_C3_1"]}, plan, state / D.DROP_LIST)
    stats = Counter()
    recs = list(iter_dataset(_all_train_entry(state, pin), raw, tmp_path / "w", stats, source="raw"))
    assert [r["relpath"] for r in recs] == ["images/2/11_B2_1", "images/4/13_D4_1"]
    assert stats["skip:composite_dedup_gene_group"] == 2 and stats["skip:composite_dedup_field"] == 1
    assert [r["relpath"] for r in iter_dataset(_all_train_entry(state, None), raw, tmp_path / "w", Counter(),
                                                 source="raw")] == [f"images/{p}" for p in KEPT]
    assert D.check_registry(_all_train_entry(state, pin), plan, records=recs, state_dir=state)["train_kept"] == 2
    with pytest.raises(ValueError, match="differ"):
        D.check_registry(_all_train_entry(state, pin), plan, records=recs[:1], state_dir=state)


def test_adapter_refuses_a_missing_changed_or_stale_drop_list(tmp_path):
    raw = make_raw(tmp_path)
    state = tmp_path / "state"
    plan = plan_of({p: f"ENSG0000000000{i}" for i, p in enumerate(KEPT, start=1)})
    pin = D.write_drop_list({"genes": [], "fields": ["2/11_B2_1"]}, plan, state / D.DROP_LIST)

    def run(e):
        return list(iter_dataset(e, raw, tmp_path / "w", Counter(), source="raw"))

    assert len(run(_all_train_entry(state, pin))) == len(KEPT) - 1
    for bad, msg in (({**pin, "sha256": "0" * 64}, "sha256"), ({**pin, "fields": 1}, "exactly the keys"),
                     ({**pin, "drop_list": "../x.json"}, "plain file name"), ({**pin, "extra": 1}, "exactly the keys")):
        with pytest.raises(AdapterError, match=msg):
            run(_all_train_entry(state, bad))
    with pytest.raises(AdapterError, match="exactly the keys"):           # the sha256 alone is not enough either
        run(_all_train_entry(state, {"sha256": pin["sha256"]}))
    with pytest.raises(AdapterError, match="missing"):
        run(_all_train_entry(tmp_path / "elsewhere", pin))

    def pinned(name: str, d: dict) -> dict:
        p = state / name
        p.write_text(json.dumps(d))
        return {"drop_list": name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}

    with pytest.raises(AdapterError, match="stale"):                      # a field outside the selection
        run(_all_train_entry(state, pinned("stale.json", {"entry": D.ENTRY, "genes": [], "fields": ["9/99_A1_1"]})))
    with pytest.raises(AdapterError, match="sorted and unique"):
        run(_all_train_entry(state, pinned("unsorted.json", {"entry": D.ENTRY, "genes": [],
                                                             "fields": ["2/11_B2_1", "1/10_A1_1"]})))
    with pytest.raises(AdapterError, match="sorted and unique"):
        run(_all_train_entry(state, pinned("dup.json", {"entry": D.ENTRY, "genes": [],
                                                        "fields": ["2/11_B2_1", "2/11_B2_1"]})))
    with pytest.raises(AdapterError, match="not an hpa_public_subcellular"):
        run(_all_train_entry(state, pinned("other.json", {"entry": "x", "genes": [], "fields": []})))
    with pytest.raises(AdapterError, match="Ensembl"):
        run(_all_train_entry(state, pinned("bad_gene.json", {"entry": D.ENTRY, "genes": ["TP53"], "fields": []})))
    fields = A.load_selection(raw, adapter_entry()["adapter_args"], set(NATIVES), Counter())
    for drop in (A.CompositeDrop(frozenset({"ENSG00000000002"}), frozenset()),
                 A.CompositeDrop(frozenset(), frozenset({"2/11_B2_1"}))):
        with pytest.raises(AdapterError, match="holdout side"):    # the composite dedup never covers holdout ids
            A.check_composite_drop(drop, fields, lambda g: "holdout" if g == "ENSG00000000002" else "train")
        A.check_composite_drop(drop, fields, lambda g: "train")


def test_state_dirs_agree():
    assert fl.STATE_DIR == A.COMPOSITE_DEDUP_DIR and D.DROP_LIST == "composite_drop.json"


def test_delete_only_hashed_composites_then_confirm(tmp_path, monkeypatch):
    raw, state, plan = staged(tmp_path, pending=[TRAIN[2]])
    keep = raw / "images" / "1" / "101_A2_1_green.jpg"
    keep.parent.mkdir(parents=True)
    keep.write_bytes(JPEG)
    with pytest.raises(FileNotFoundError):                                # no signatures yet: nothing deleted
        D.delete_composites(raw, plan, state)
    D.hash_composites(raw, plan, state, workers=1)
    later = D.composite_path(raw, TRAIN[2])                                # arrived after the hash run: pending
    _composite(later, 2)
    part = D.composite_path(raw, "3/103_C1_1").with_name("103_C1_1_blue_red_green.jpg.part")
    odd = raw / fl.COMPOSITE_DIR / "notes.txt"
    odd.write_text("x")
    with pytest.raises(ValueError, match="unexpected"):
        D.delete_composites(raw, plan, state)
    assert all(D.composite_path(raw, f).exists() for f in TRAIN)
    odd.unlink()
    D.composite_path(raw, TRAIN[0]).write_bytes(JPEG)                      # bytes changed since hashing
    with pytest.raises(ValueError, match="changed since hashing"):
        D.delete_composites(raw, plan, state)
    _composite(D.composite_path(raw, TRAIN[0]), 0)
    part.parent.mkdir(parents=True, exist_ok=True)
    part.write_bytes(b"\xff\xd8")                                          # not a listed field: refused
    with pytest.raises(ValueError, match="unexpected"):
        D.delete_composites(raw, plan, state)
    part.unlink()
    stale = later.with_name(later.name + ".part")                          # an interrupted request of a listed field
    stale.write_bytes(b"\xff\xd8")
    line = D.delete_composites(raw, plan, state)
    assert (line["files_deleted"], line["files_kept_pending"]) == (3, 1) and later.exists() and not stale.exists()
    assert not D.composite_path(raw, TRAIN[0]).exists() and keep.exists()
    with open(state / fl.COMPOSITE_LOG, "a") as f:
        f.write(json.dumps({"url": fl.composite_url(TRAIN[2]), "status": "ok",
                            "sha256": hashlib.sha256(later.read_bytes()).hexdigest()}) + "\n")
    assert D.hash_composites(raw, plan, state, workers=1)["pending"] == 0
    line = D.delete_composites(raw, plan, state)
    assert line["files_deleted"] == 1 and not (raw / "_dedup_only").exists() and keep.exists()
    monkeypatch.setenv("MMBU_COMPACT_ROOT", str(tmp_path / "compact"))
    from data_engine.adapters.core import raw_fingerprint
    (tmp_path / "compact" / D.ENTRY).mkdir(parents=True)
    (tmp_path / "compact" / D.ENTRY / "manifest.json").write_text(json.dumps({"raw_fingerprint": raw_fingerprint(raw)}))
    got = D.confirm_deleted(raw)
    assert got["event"] == "dedup_only_confirmed_deleted" and got["compact_raw_fingerprint_match"] is True
    D.composite_path(raw, TRAIN[0]).parent.mkdir(parents=True)
    D.composite_path(raw, TRAIN[0]).write_bytes(JPEG)
    with pytest.raises(SystemExit, match="left"):
        D.confirm_deleted(raw)
    events = [json.loads(x)["event"] for x in (raw / "download_log.jsonl").read_text().splitlines()]
    assert events == ["dedup_only_deleted", "dedup_only_deleted", "dedup_only_confirmed_deleted",
                      "dedup_only_files_left"]


def test_reference_files_require_every_set(tmp_path):
    (tmp_path / "a.npz").write_bytes(b"")
    with pytest.raises(SystemExit, match="missing"):
        D.reference_files(tmp_path, required={"a", "b"})
    assert [p.name for p in D.reference_files(tmp_path, required={"a"})] == ["a.npz"]


# ---- committed lists and registry ---------------------------------------------------------------------------------
def test_committed_composite_list_agrees_with_registry_and_gate():
    from data_engine.adapters.core import Context
    from data_engine.registry.ledger import DATASETS, assert_download_allowed
    e = yaml.safe_load((DATASETS / "hpa_public_subcellular.yaml").read_text())
    plan = fl.load_composite_list()
    chan = fl.load_list()
    assert plan["counts"]["fields"] == len(plan["field_gene"]) == 9055 and plan["counts"]["genes"] == 1693
    assert set(plan["field_gene"]) <= set(chan["fields"]) and plan["tables"] == chan["tables"]
    assert plan["holdout"]["train_fields"] + plan["holdout"]["holdout_fields_never_listed"] == len(chan["fields"])
    ctx = Context(e, Path("/nonexistent"), Path("/nonexistent"), dict(e["adapter_args"]))
    assert {ctx.assign(g) for g in plan["field_gene"].values()} == {"train"}    # no holdout field is listed
    assert all(fl.GENE_ID.match(g) for g in plan["field_gene"].values())
    urls = fl.composite_urls_of(plan["field_gene"])
    assert all(fl.check_composite_url(u, set(plan["field_gene"])) for u in urls)
    assert_download_allowed(fl.ENTRY, urls[0])                             # approved, terms unchanged, host listed
    with pytest.raises(ComplianceError):
        assert_download_allowed(fl.ENTRY, "https://example.org/1/101_A2_1_blue_red_green.jpg")


def test_registry_lifts_the_hold_and_pins_the_drop_list():
    from data_engine.registry.ledger import load_entries
    e = load_entries()[D.ENTRY]
    assert "training_hold" not in e and "Training hold of 2026-11-27 lifted 2026-11-30" in e["notes"]
    assert "training_exclude" not in e                                     # the adapter applies the drop list
    spec = e["adapter_args"]["composite_dedup"]
    assert set(spec) == A.COMPOSITE_DEDUP_KEYS == {"drop_list", "sha256"}   # no hit count in the registry
    assert spec["drop_list"] == D.DROP_LIST and len(spec["sha256"]) == 64 and int(spec["sha256"], 16) >= 0
    assert "not run and nothing fetched yet" not in e["notes"]


def _drop_list_present() -> bool:
    return (A.COMPOSITE_DEDUP_DIR / D.DROP_LIST).is_file()


@pytest.mark.skipif(not _drop_list_present(), reason="composite drop list not on this machine (kept outside git)")
def test_drop_list_on_disk_matches_the_registry_pin_and_the_cache():
    from data_engine.registry.ledger import load_entries
    got = D.check_registry(load_entries()[D.ENTRY], fl.load_composite_list())   # also checks the cache when present
    assert got["train_kept"] + got["fields_dropped_alone"] <= 9055
    if got["cache_checked"]:
        assert got["cache_train"] == got["train_kept"] and got["cache_holdout"] == 724
