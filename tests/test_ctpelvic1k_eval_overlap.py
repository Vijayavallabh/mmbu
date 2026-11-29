"""CTPelvic1K official validation / test cases excluded from the entries that hold the same scans (docs/compliance.md
section 4, amended 2026-11-29): the builder data_engine.fetch_lists.ctpelvic1k_eval_overlap on synthetic inputs, the
committed list, the registry wiring (training_exclude of msd_task10_colon, kits23_segmentation and kits23_histology), and,
while the compact caches are on disk, the rebuilt list and the groups build_shards.apply_exclusions drops from each cache."""
import copy
import json
import re
from collections import Counter

import pytest
import yaml

from data_engine import build_shards as B
from data_engine.adapters.core import compact_config_hash, compact_root, iter_dataset
from data_engine.download import _extract_cfg, raw_dir
from data_engine.fetch_lists import ctpelvic1k_eval_overlap as M
from data_engine.registry.ledger import load_entries

DOC = json.loads(M.OUT.read_text())
CTP = yaml.safe_load(M.CTP_YAML.read_text())
E = load_entries()
CACHED = all((compact_root() / e / "records.jsonl").is_file() for e in M.ENTRIES)
needs_caches = pytest.mark.skipif(not CACHED, reason="compact caches of msd_task10_colon / kits23_* / btcv_cervix_organs not on disk")
KITS_TEST_RANGE = ["case_00214", "case_00276", "case_00294", "case_00298"]
# one record per entry in its cache layout (group / relpath / image_source as the adapters write them)
LAYOUT = {
    "msd_task10_colon": {
        "group": "Task10_Colon/imagesTr/colon_{n}.nii.gz", "relpath": "Task10_Colon/imagesTr/colon_{n}.nii.gz#axial51",
        "image_source": "/w/raw/msd_task10_colon/_derived/slices/Task10_Colon_imagesTr_colon_{n}.nii.gz_axi0051.png"},
    "kits23": {
        "group": "case_{n}", "relpath": "_hf/neheller__KiTS-Challenge-Imaging/images/case_{n}.nii.gz#axial117",
        "image_source": "/w/raw/kits23/_derived/slices/case_{n}/case_{n}_axi0117_c50_w350.png"},
    "btcv_cervix": {
        "group": "{n}", "relpath": "RawData/Training/img/{n}-Image.nii.gz#axial47",
        "image_source": "/w/raw/btcv_cervix/_derived/slices/{n}/{n}_axi0047.png"},
}


def _rec(part: str, cid: str) -> dict:
    n = cid.rsplit("_", 1)[-1]
    return {k: v.format(n=n) for k, v in LAYOUT[part].items()}


# ---- builder on synthetic inputs ------------------------------------------------------------------------------------
TOY_EXCL = ["*CTPelvic1K_dataset5_*", "__MACOSX", "*CLINIC_0001*", "*colon_001*", "*colon_002*", "*colon_003*",
            "*case_00016*", "*case_00214*", "*case_00246*"]
TOY_CTP = {"adapter_args": {
    "train_cases": {"clinic": ["CLINIC_0003"], "msd_task10": ["colon_008"], "kits19": ["case_00014"]},
    "excluded_training_cases": {"msd_imagesTs": 1, "kits19_test": ["case_00246"]}}}
TOY_CACHES = {"msd_task10_colon": {"colon_001", "colon_002", "colon_008"},
              "kits23_segmentation": {"case_00014", "case_00016", "case_00214", "case_00246"},
              "kits23_histology": {"case_00016"}}
TOY_VT = {"CLINIC": 1, "colon": 2, "case": 2}


def test_build_on_synthetic_inputs():
    """MSD part = colon globs in the msd cache (colon_003, outside it, is an imagesTs case); kits23 part = case globs minus
    the listed CTPelvic1K training case, both KiTS19 ranges; CLINIC ids and the other sub-datasets' globs are ignored."""
    doc = M.build(TOY_EXCL, TOY_CTP, TOY_CACHES, TOY_VT)
    assert doc["parts"] == {"msd_task10_colon": ["colon_001", "colon_002"], "kits23": ["case_00016", "case_00214"],
                            "btcv_cervix": []}
    assert doc["ids"] == ["case_00016", "case_00214", "colon_001", "colon_002"]
    assert doc["contained_in"] == {"msd_task10_colon": 2, "kits23_segmentation": 2, "kits23_histology": 1,
                                   "btcv_cervix_organs": 0}
    c = doc["counts"]
    assert c["fetch_config_globs"] == {"CLINIC": 1, "colon": 3, "case": 3}
    assert (c["colon_in_msd_imagesTr"], c["colon_in_msd_imagesTs"]) == (2, 0)
    assert (c["case_in_kits19_training_range"], c["case_in_kits19_test_range"]) == (1, 1)
    assert doc["pending"] == {} and doc["source"]["split_file_read"].startswith("CERVIX part only")
    cervix = M.build(TOY_EXCL, TOY_CTP, {**TOY_CACHES, "btcv_cervix_organs": {"0763890", "0507688"}}, TOY_VT)
    assert cervix["parts"]["btcv_cervix"] == ["0763890"] and cervix["contained_in"]["btcv_cervix_organs"] == 1
    assert json.loads(M.render(doc)) == doc


@pytest.mark.parametrize("change, match", [
    (lambda x, c, k: x.append("*colon_008*"), "written CTPelvic1K training case is globbed"),
    (lambda x, c, k: x.remove("*colon_003*"), "colon globs"),
    (lambda x, c, k: x.remove("*CLINIC_0001*"), "CLINIC globs"),
    (lambda x, c, k: x.remove("*case_00246*"), "case globs"),
    (lambda x, c, k: c["adapter_args"]["excluded_training_cases"].update(kits19_test=["case_00016"]), "training range"),
    (lambda x, c, k: k["msd_task10_colon"].discard("colon_008"), "not an imagesTr case"),
    (lambda x, c, k: k["msd_task10_colon"].add("colon_003"), "outside the msd_task10_colon cache"),
    (lambda x, c, k: x.append("*colon_002*"), "duplicate colon globs"),
])
def test_build_refuses_inconsistent_inputs(change, match):
    excl, ctp, caches = list(TOY_EXCL), copy.deepcopy(TOY_CTP), copy.deepcopy(TOY_CACHES)
    change(excl, ctp, caches)
    with pytest.raises(ValueError, match=match):
        M.build(excl, ctp, caches, TOY_VT)


def test_cache_ids_reads_one_id_per_group(tmp_path):
    cache = tmp_path / "kits23_segmentation"
    cache.mkdir()
    (cache / "manifest.json").write_text("{}")
    (cache / "records.jsonl").write_text("".join(json.dumps(_rec("kits23", c)) + "\n" for c in ("case_00016", "case_00300")))
    assert M.cache_ids("kits23_segmentation", "kits23", tmp_path) == {"case_00016", "case_00300"}
    (cache / "records.jsonl").write_text(json.dumps({"group": "case_00016/case_00017"}) + "\n")
    with pytest.raises(ValueError, match="holds 2"):
        M.cache_ids("kits23_segmentation", "kits23", tmp_path)
    with pytest.raises(FileNotFoundError):
        M.cache_ids("kits23_histology", "kits23", tmp_path)


# ---- the committed list -------------------------------------------------------------------------------------------
def test_committed_list():
    """41 MSD Task10 imagesTr cases; 18 KiTS19 cases (14 in KiTS19's training range, the count docs/compliance.md section 4
    names, plus the 4 KiTS19 test-range cases KiTS23 trains on); 11 BTCV-Cervix training subjects among the 17 CERVIX
    validation / test cases; ids = the union of the parts."""
    parts = DOC["parts"]
    assert set(parts) == {"msd_task10_colon", "kits23", "btcv_cervix"}
    assert DOC["ids"] == sorted({i for ids in parts.values() for i in ids})
    assert len(parts["msd_task10_colon"]) == 41 and all(re.fullmatch(r"colon_\d{3}", i) for i in parts["msd_task10_colon"])
    kits = parts["kits23"]
    assert len(kits) == 18 and all(re.fullmatch(r"case_\d{5}", i) for i in kits)
    assert len([c for c in kits if int(c[5:]) <= 209]) == 14 and [c for c in kits if int(c[5:]) > 209] == KITS_TEST_RANGE
    assert parts["btcv_cervix"] == ["0763890", "1411226", "2477092", "2609008", "3388252", "3463338", "5458334", "5502532",
                                    "5664630", "8745574", "9570942"] and DOC["pending"] == {}
    assert set(parts["btcv_cervix"]) <= set(M.CERVIX_VAL_TEST) and len(M.CERVIX_VAL_TEST) == 17
    assert DOC["contained_in"] == {"msd_task10_colon": 41, "kits23_segmentation": 18, "kits23_histology": 17,
                                   "btcv_cervix_organs": 11}
    split = DOC["source"]["split_file"]
    assert split["name"] == "splits_final.pkl" and split["sha256"].startswith("c34453c2")
    assert "c34453c2" in M.CTP_YAML.read_text()                          # the prefix the registry entry records
    assert "section 4" in DOC["rule"] and "2026-11-29" in DOC["rule"]
    assert set(DOC["other_sub_datasets"]) == {"1 ABDOMEN", "2 COLONOG", "6 CLINIC", "7 CLINIC-metal"}


def test_no_entry_holds_abdomen_or_colonography_scans():
    """Tripwire for other_sub_datasets: CTPelvic1K's sub-datasets 1 (BTCV abdomen) and 2 (TCIA CT Colonography) need no
    part while no other registry entry names those sources. A new one must get its CTPelvic1K validation / test cases
    excluded (docs/compliance.md section 4) before this list is widened."""
    names = re.compile(r"colonograph|ACRIN.?6664|beyond the cranial vault|\bBTCV\b|syn3193805", re.I)
    allowed = {"ctpelvic1k_pelvic_bones", "btcv_cervix_organs"}      # the latter: the cervix part only (wired)
    hits = {p.stem for p in M.CTP_YAML.parent.glob("*.yaml") if names.search(p.read_text())}
    assert hits <= allowed, hits - allowed


def test_committed_list_against_the_repository_inputs():
    """Every listed id is a never-written CTPelvic1K case of fetch_config (a validation / test glob), none is a CTPelvic1K
    training case (written, or a source-test training case), and the colon / case globs that the list leaves out are exactly
    the CTPelvic1K training cases among them plus the validation / test cases no entry holds (MSD imagesTs)."""
    g = M.glob_ids(_extract_cfg(M.FETCH_GROUP)["exclude"])
    args = CTP["adapter_args"]
    train = {c for v in args["train_cases"].values() for c in v}
    held = set(args["excluded_training_cases"]["kits19_test"])
    assert set(DOC["parts"]["msd_task10_colon"]) <= set(g["colon"]) and set(DOC["parts"]["kits23"]) <= set(g["case"])
    assert not set(DOC["ids"]) & (train | held)
    assert set(g["case"]) - set(DOC["parts"]["kits23"]) == held
    assert len(set(g["colon"]) - set(DOC["parts"]["msd_task10_colon"])) == 32 + 21


# ---- registry wiring ----------------------------------------------------------------------------------------------
def test_registry_wiring():
    for eid, part in M.ENTRIES.items():
        te = E[eid].get("training_exclude")
        assert te, eid
        assert te["ids_file"] == M.OUT.name and te["since"] == "2026-11-29" and te["pattern"] == M.PATTERNS[part], eid
        assert "section 4" in te["reason"] and "ctpelvic1k_eval_overlap" in te["reason"], eid
        assert str(DOC["contained_in"][eid]) in te["reason"], eid
        assert "training_exclude" not in (E[eid].get("adapter_args") or {}), eid   # outside the compact config hash
    named = {eid for eid, e in E.items() if (e.get("training_exclude") or {}).get("ids_file") == M.OUT.name}
    part_of = {**M.ENTRIES, "btcv_cervix_organs": "btcv_cervix"}
    assert named <= set(part_of), named - set(part_of)
    for eid in named:                                                    # a wired entry never names an empty part
        assert DOC["parts"][part_of[eid]], f"{eid} names an empty part"


def test_patterns_find_only_their_own_ids():
    """Each part's pattern matches its own ids, nothing in another part's ids, never a digit-extended id (nor, for the
    prefixed ids, one glued to a letter), and in the entry's record layout exactly the record's own case id."""
    ids = {"msd_task10_colon": DOC["parts"]["msd_task10_colon"], "kits23": DOC["parts"]["kits23"],
           "btcv_cervix": DOC["parts"]["btcv_cervix"] or ["0507688", "9570942"]}    # BTCV-Cervix subject numbers
    for part, pat in M.PATTERNS.items():
        rx = re.compile(pat)
        assert all(rx.fullmatch(i) for i in ids[part]), part
        assert not any(rx.search(i) for p, v in ids.items() if p != part for i in v), part
        for i in ids[part]:
            assert not rx.search(i + "0") and not rx.search("0" + i), (part, i)
            assert part == "btcv_cervix" or not rx.search("x" + i), (part, i)
    for part in LAYOUT:
        rx = re.compile(M.PATTERNS[part])
        for cid in DOC["parts"][part]:
            assert B._ids_in(_rec(part, cid), rx) == {cid}


KEEP = {"msd_task10_colon": "colon_008", "kits23": "case_00014",      # CTPelvic1K training cases: never listed
        "btcv_cervix": "0507688"}


def test_apply_exclusions_drops_listed_cases_only():
    """With the real entries and the committed list: a listed case drops with every record of its group, an unlisted
    case stays."""
    for eid, part in M.ENTRIES.items():
        listed, keep = DOC["parts"][part][0], KEEP[part]
        assert keep not in DOC["ids"]
        recs = [_rec(part, listed), {**_rec(part, listed), "relpath": "x#axial9"}, _rec(part, keep)]
        st = Counter()
        kept = B.apply_exclusions(E[eid], recs, st)
        assert [r["group"] for r in kept] == [_rec(part, keep)["group"]], eid
        assert st[f"training_exclude:{M.OUT.name}:groups"] == 1 and st["training_exclude:records"] == 2, eid


# ---- real files -----------------------------------------------------------------------------------------------------
MEMBERS = {k: raw_dir(CTP) / "_downloads" / f"CTPelvic1K_dataset{k}_mask_mappingback.tar.gz.members.txt" for k in (3, 4)}


@pytest.mark.skipif(not all(p.is_file() for p in MEMBERS.values()), reason="CTPelvic1K member lists not on disk")
def test_globs_equal_the_skipped_archive_members():
    """The member lists of the dataset 3 / 4 mask archives (written by data_engine.download --local, 2026-11-28; one row per
    CTPelvic1K case of the sub-dataset): the skipped rows are exactly the fetch_config colon / case globs and the kept rows
    the registry train_cases, so the globs are the whole sub-dataset minus its written training cases."""
    g = M.glob_ids(_extract_cfg(M.FETCH_GROUP)["exclude"])
    train = CTP["adapter_args"]["train_cases"]
    for k, kind, rx, key, n in ((3, "colon", r"colon_\d{3}", "msd_task10", 155), (4, "case", r"case_\d{5}", "kits19", 44)):
        rows = [ln.split("\t") for ln in MEMBERS[k].read_text().splitlines() if not ln.startswith("#")]
        ids = {flag: {re.search(rx, m).group(0) for f, _, m in rows if f == flag} for flag in ("keep", "skip")}
        assert len(rows) == n and ids["skip"] == set(g[kind]) and ids["keep"] == set(train[key]), k


# ---- real caches ----------------------------------------------------------------------------------------------------
@needs_caches
def test_rebuild_equals_committed_file(capsys):
    assert M.render(M.load()) == M.OUT.read_text()
    assert M.main(["--check"]) == 0
    assert json.loads(capsys.readouterr().out)["equal"] is True


@needs_caches
@pytest.mark.parametrize("eid", sorted(M.ENTRIES))
def test_apply_exclusions_on_compact_cache(eid):
    """build_shards.apply_exclusions on the entry's compact cache (read through iter_dataset, source='compact', which also
    proves that the cache still matches the entry's compact config): exactly the listed cases' groups drop, and in every
    record the pattern finds only the record's own case id."""
    entry, part = E[eid], M.ENTRIES[eid]
    man = json.loads((compact_root() / eid / "manifest.json").read_text())
    assert man["config_hash"] == compact_config_hash(entry)
    recs = list(iter_dataset(entry, raw_dir(entry), source="compact"))
    rx = re.compile(entry["training_exclude"]["pattern"])
    own = {r["group"]: rx.findall(r["group"]) for r in recs}
    assert all(len(v) == 1 for v in own.values())
    for r in recs:
        assert B._ids_in(r, rx) == {own[r["group"]][0]}, r["relpath"]
    st = Counter()
    kept = B.apply_exclusions(entry, recs, st)
    dropped = {own[g][0] for g in {r["group"] for r in recs} - {r["group"] for r in kept}}
    assert dropped == set(DOC["parts"][part]) & {v[0] for v in own.values()}
    assert len(dropped) == DOC["contained_in"][eid] == st[f"training_exclude:{M.OUT.name}:groups"]
    assert st["training_exclude:records"] == len(recs) - len(kept) > 0
