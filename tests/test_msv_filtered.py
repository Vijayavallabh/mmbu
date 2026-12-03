"""MSV selection hygiene (eval.msv; docs/compliance.md sections 1 and 4): every MSV scorer, runner and report reads an
MSV set only as its filtered file (<stem>_f2.jsonl, made by msv_filter.py against the reference hash sets) or as a set
derived from one, and refuses a set without it; a case dropped from one filtered file is dropped as a SOURCE SAMPLE from
every filtered file and from every dataset built from the same source (group closure; the identity is the data engine's
holdout key, read from the registry); close replaces a file only while it still has the bytes it read (compare and
swap); an item file without provenance is read only for a declared non-selection use, and every shell caller states
its use. Everything lives under tmp_path (a synthetic registry and MSV root); the real registry is only read. No GPU:
the runners' model loaders are replaced and must never be reached. The mutation check at the end runs the closure
scenario against mutated copies of eval/msv/__init__.py (in memory) and requires each to fail."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest
import yaml

import eval.msv as M
from data_engine.guard import ComplianceError

REPO = Path(__file__).resolve().parents[1]
REAL_REGISTRY = REPO / "data_engine" / "registry" / "datasets"
ITEMS = [{"id": "c1", "dataset_id": "toy", "group": "g1", "task": "classification | toy", "answer": "PDR",
          "synonyms": [], "options": ["A) PDR", "B) NPDR"], "question": "Which grade?", "image": "/nonexistent/1.png"},
         {"id": "c2", "dataset_id": "toy", "group": "g2", "task": "classification | toy", "answer": "NPDR",
          "synonyms": [], "options": ["A) PDR", "B) NPDR"], "question": "Which grade?", "image": "/nonexistent/2.png"}]
META = [{"id": "m1", "dataset_id": "toy", "group": "g1", "image": "/nonexistent/1.png", "question": "q",
         "metadata_gt": {"modality": "mri"}},
        {"id": "m2", "dataset_id": "toy", "group": "g2", "image": "/nonexistent/2.png", "question": "q",
         "metadata_gt": {"modality": "ct"}}]
CLS, DET = "classification | toy", "object detection | toy"


def _entry(i: str, group: str | None = None, **adapter_args) -> dict:
    e: dict = {"id": i}
    if group:
        e["source"] = {"download_group": group}
    if adapter_args:
        e["adapter_args"] = adapter_args
    return e


# A registry in the shape of the real one: the toy sets, three label spaces of one sperm-image source (download group
# 'sperm', like the four mhsma_* entries) and an unrelated set whose group strings happen to be the same ('lab2'), a
# FLARE22-like entry whose cases are scans of another entry ('flare' -> 'msd', adapter_args.holdout_from), and
# fetal-like entries that name a source entry's patient as '<namespace>:<patient>' (adapter_args.sources /
# source_entries).
TEST_ENTRIES = [
    _entry("toy", "toyset"), _entry("toy2"),
    _entry("sperm_head", "sperm"), _entry("sperm_tail", "sperm"), _entry("sperm_acrosome", "sperm"),
    _entry("lab2", "lab2"),
    _entry("msd", "msd", group_from="image"),
    _entry("flare", "flare", holdout_from={"entry": "msd", "image": "Task07/imagesTr/{case}.nii.gz",
                                            "cases": {"F_0002": "p_004", "F_0043": "p_300"}}),
    _entry("fpdb_plane", "fpdb"),
    _entry("fhb", "fhb", sources={"fpdb": {"holdout_namespace": "fpdb"}, "hc": {"holdout_namespace": "hc"}}),
    _entry("focus", "focus", holdout_namespace="fpdb", source_entries=["fpdb_plane"]),
]


def _write_registry(d: Path) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    for e in TEST_ENTRIES:
        (d / f"{e['id']}.yaml").write_text(yaml.safe_dump(e, sort_keys=False))
    return d


@pytest.fixture(autouse=True)
def registry(tmp_path, monkeypatch):
    """Every test reads the synthetic registry unless it points eval.msv at the real one itself."""
    reg = _write_registry(tmp_path / "registry")
    monkeypatch.setattr(M, "REGISTRY", reg)
    return reg


def _write(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def _ids(path: Path) -> list[str]:
    return [json.loads(line)["id"] for line in path.read_text().splitlines() if line.strip()]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def root(tmp_path, monkeypatch):
    """A synthetic MSV root: 'kept' has a raw file and its filtered copy (c2's group matched a reference set and was
    dropped), 'old' has a raw file only, 'meta' a raw metadata file with its filtered copy (m2's group dropped too)."""
    r = tmp_path / "msv"
    _write(r / "kept" / "items.jsonl", ITEMS)
    _write(r / "kept" / "items_f2.jsonl", ITEMS[:1])
    _write(r / "old" / "items.jsonl", ITEMS)
    _write(r / "meta" / "metadata_items.jsonl", META)
    _write(r / "meta" / "metadata_items_f2.jsonl", META[:1])
    monkeypatch.setattr(M, "MSV_ROOT", r)
    return r


# --- the resolver -----------------------------------------------------------------------------------------------------
def test_resolve_reads_filtered_files_and_refuses_sets_without_one(root, tmp_path, capsys):
    assert M.resolve(root / "kept" / "items_f2.jsonl") == root / "kept" / "items_f2.jsonl"
    assert M.resolve(root / "kept" / "items.jsonl") == root / "kept" / "items_f2.jsonl"         # raw -> its copy
    assert "filtered copy" in capsys.readouterr().err
    assert M.filtered_name(root / "new_v5.jsonl").name == "new_v5_f2.jsonl"
    assert M.filtered_name(root / "v1cu" / "items_f.jsonl").name == "items_f_f2.jsonl"
    with pytest.raises(M.UnfilteredMSVError, match="without its filtered file items_f2.jsonl") as e:
        M.resolve(root / "old" / "items.jsonl")
    assert isinstance(e.value, ComplianceError)                       # a compliance refusal: never caught and ignored
    with pytest.raises(M.UnfilteredMSVError, match="no such filtered file"):
        M.resolve(root / "kept" / "gone_f2.jsonl")
    with pytest.raises(M.UnfilteredMSVError):                          # relative spellings and links resolve too
        M.resolve(root / "kept" / ".." / "old" / "items.jsonl")
    assert [r["id"] for r in M.read_items(root / "kept" / "items.jsonl")] == ["c1"]


def test_files_without_provenance_need_a_declared_non_selection_use(root, tmp_path, capsys):
    """Outside the MSV root an item file has no provenance unless msv_source.json records its filtered source: it may
    be an old copy that still holds dropped items (compat/vllm_matrix_2026-11-26/items, eval/prune_ffn_smoke), so it is
    read only for a compat or smoke run, and a filtered-looking name proves nothing there."""
    smoke = _write(tmp_path / "smoke" / "items.jsonl", ITEMS)          # c2's group was dropped by the filter
    with pytest.raises(M.UnfilteredMSVError, match="without provenance") as e:
        M.resolve(smoke)
    assert isinstance(e.value, ComplianceError) and M.decide(smoke).code == "unrecorded"
    assert M.resolve(smoke, non_selection="smoke") == smoke and M.decide(smoke, non_selection="compat").kind == \
        "unrecorded"
    assert "not for any selection" in capsys.readouterr().err
    assert [r["id"] for r in M.read_items(smoke, non_selection="compat")] == ["c1", "c2"]
    with pytest.raises(ValueError, match="non_selection"):
        M.decide(smoke, non_selection="selection")
    copy = _write(tmp_path / "copy" / "items_f2.jsonl", ITEMS)         # a filtered name outside the root: no record
    with pytest.raises(M.UnfilteredMSVError, match="without provenance"):
        M.resolve(copy)
    with pytest.raises(M.UnfilteredMSVError, match="without its filtered file"):   # the flag never opens raw MSV files
        M.resolve(root / "old" / "items.jsonl", non_selection="smoke")
    assert M.resolve(root / "kept" / "items.jsonl", non_selection="smoke") == root / "kept" / "items_f2.jsonl"


def test_derived_sets_need_an_unchanged_filtered_source(root, tmp_path):
    src = root / "kept" / "items_f2.jsonl"
    d = tmp_path / "probe"
    _write(d / "items_both.jsonl", ITEMS[:1])
    with pytest.raises(M.UnfilteredMSVError, match="without provenance"):            # no record, outside the root
        M.resolve(d / "items_both.jsonl")
    with pytest.raises(M.UnfilteredMSVError, match="no msv_source.json record"):
        M.require_derived(d / "items_both.jsonl")
    with pytest.raises(M.UnfilteredMSVError, match="not an existing filtered MSV file"):
        M.write_provenance(d, {"items_both.jsonl": root / "kept" / "items.jsonl"}, "test")
    outside = _write(tmp_path / "elsewhere" / "items_f2.jsonl", ITEMS[:1])           # filtered name, not under the root
    with pytest.raises(M.UnfilteredMSVError, match="not an existing filtered MSV file"):
        M.write_provenance(d, {"items_both.jsonl": outside}, "test")
    hand = _write(tmp_path / "hand" / "items.jsonl", ITEMS[:1])                       # a record written by hand
    (hand.parent / "msv_source.json").write_text(json.dumps({"files": {"items.jsonl": {
        "source": str(outside), "source_sha256": _sha(outside), "builder": "by hand"}}}))
    with pytest.raises(M.UnfilteredMSVError, match="which is not a filtered MSV file under"):
        M.resolve(hand)
    M.write_provenance(d, {"items_both.jsonl": src}, "test")
    M.write_provenance(d, {"items_orig.jsonl": src}, "test")                            # records are merged
    rec = json.loads((d / "msv_source.json").read_text())["files"]
    assert set(rec) == {"items_both.jsonl", "items_orig.jsonl"} and rec["items_both.jsonl"]["source"] == str(src)
    assert M.require_derived(d / "items_both.jsonl") == src and M.decide(d / "items_both.jsonl").kind == "derived"
    under = root / "devsize" / "x_299"                                                   # a derived set under the root
    _write(under / "items.jsonl", ITEMS[:1])
    with pytest.raises(M.UnfilteredMSVError, match="without its filtered file"):
        M.resolve(under / "items.jsonl")
    M.write_provenance(under, {"items.jsonl": src}, "test")
    assert M.resolve(under / "items.jsonl") == under / "items.jsonl"
    _write(src, [])                                                                       # the source is re-filtered
    for p in (d / "items_both.jsonl", under / "items.jsonl"):
        with pytest.raises(M.UnfilteredMSVError, match="changed after the set was built"):
            M.resolve(p)


def test_inventory_lists_every_set_file_and_what_scorers_read(root, capsys):
    _write(root / "v0" / "panel" / "preds_x.jsonl", [{"id": "c1", "raw": "x"}])          # panel predictions: skipped
    rows = {r["file"]: r for r in M.inventory(root)}
    assert set(rows) == {"kept/items.jsonl", "kept/items_f2.jsonl", "old/items.jsonl", "meta/metadata_items.jsonl",
                         "meta/metadata_items_f2.jsonl"}
    assert rows["kept/items.jsonl"] == {"set": "kept", "file": "kept/items.jsonl", "items": 2, "unique_ids": 2,
                                        "kind": "raw", "scorers_read": "kept/items_f2.jsonl", "scorers_read_items": 1}
    assert rows["kept/items_f2.jsonl"]["scorers_read"] == "kept/items_f2.jsonl"
    assert rows["old/items.jsonl"]["scorers_read"] is None and "without its filtered file" in rows["old/items.jsonl"][
        "refused"]
    assert M.main(["inventory", "--root", str(root)]) == 0
    out = capsys.readouterr().out
    assert "REFUSED (no filtered file)" in out and "5 item files in 3 sets; sets with a refused file: 1" in out


def test_cli_resolve_prints_the_filtered_file_or_refuses(root, tmp_path, capsys):
    assert M.main(["resolve", str(root / "kept" / "items.jsonl")]) == 0
    assert capsys.readouterr().out.strip() == str(root / "kept" / "items_f2.jsonl")
    assert M.main(["resolve", str(root / "kept" / "items.jsonl"), str(root / "old" / "items.jsonl")]) == 1
    cap = capsys.readouterr()
    assert cap.out.strip() == str(root / "kept" / "items_f2.jsonl") and "REFUSED" in cap.err
    smoke = _write(tmp_path / "smoke" / "items.jsonl", ITEMS)
    assert M.main(["resolve", str(smoke)]) == 1 and "without provenance" in capsys.readouterr().err
    assert M.main(["resolve", "--non-selection", "smoke", str(smoke)]) == 0
    assert capsys.readouterr().out.strip() == str(smoke)


# --- group closure ----------------------------------------------------------------------------------------------------
def _line(row: dict) -> str:
    """A line as an older writer may have formatted it (no spaces, raw UTF-8): kept lines must stay byte for byte."""
    return json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"


def _row(i: str, group: str, ds: str = "toy", **kw) -> dict:
    return {"id": i, "dataset_id": ds, "group": group, "image": f"/nonexistent/{i}.png", "question": "Grad II–III?",
            **kw}


def _put(r: Path, rows: dict) -> None:
    for rel, rs in rows.items():
        (r / rel).parent.mkdir(parents=True, exist_ok=True)
        (r / rel).write_text("".join(_line(x) for x in rs), encoding="utf-8")


def _closure_root(r: Path) -> None:
    """Two sets as msv_filter.py leaves them. In 'v1cu' an image of case g2 matched in items.jsonl, so items_f2 dropped
    g2's rows of both tasks, but metadata_items_f2 (filtered on its own: other images; metadata rows carry no task) kept
    m2 (a cross-file leak). Case g3 lost its detection row for an unreadable image (i3b): a partial drop, not a group
    drop, although no detection row of g3 is left. 'other' holds case g2 of the same dataset in its own filtered file
    (a cross-set leak) and g3's detection item o3 (kept); 'new_v5' is a set in the root itself."""
    _put(r, {"v1cu/items.jsonl": [_row("i1", "g1", task=CLS), _row("i2", "g2", task=CLS), _row("i2d", "g2", task=DET),
                                  _row("i3", "g3", task=CLS), _row("i3b", "g3", task=DET)],
             "v1cu/items_f2.jsonl": [_row("i1", "g1", task=CLS), _row("i3", "g3", task=CLS)],
             "v1cu/metadata_items.jsonl": [_row("m1", "g1"), _row("m2", "g2"), _row("m3", "g3")],
             "v1cu/metadata_items_f2.jsonl": [_row("m1", "g1"), _row("m2", "g2"), _row("m3", "g3")],
             "other/items.jsonl": [_row("o1", "g2", task=CLS), _row("o3", "g3", task=DET), _row("o4", "g4", task=CLS)],
             "other/items_f2.jsonl": [_row("o1", "g2", task=CLS), _row("o3", "g3", task=DET),
                                      _row("o4", "g4", task=CLS)],
             "new_v5.jsonl": [_row("n1", "g7", "toy2"), _row("n2", "g8", "toy2")],
             "new_v5_f2.jsonl": [_row("n1", "g7", "toy2")]})


def _sibling_root(r: Path) -> None:
    """Sibling datasets of one source, as msv_filter.py leaves them (it drops a group only under the matched item's
    dataset id). 'sib': one sperm image s7 in three label spaces (the MHSMA case of new_v9_ext2): its acrosome item
    matched in items.jsonl, its head metadata item in metadata_items.jsonl, and its tail metadata item mt stayed; lab2
    l1 is an unrelated image whose group string is also 's7'. 'ct': flare case F_0002 is msd scan p_004, whose item
    matched; the flare item of F_0043 (= msd p_300) matched (the FLARE22 / MSD Task07 case of v1cu). 'fetal': fhb and
    focus name the fpdb_plane patient 899 as 'fpdb:899'; the fpdb_plane item of 899 matched; 'hc:899' is another
    source's case."""
    p4, p300, p5 = (f"Task07/imagesTr/{c}.nii.gz" for c in ("p_004", "p_300", "p_005"))
    a1, h1, x1, l1 = (_row("a1", "s7", "sperm_acrosome", task=CLS), _row("h1", "s7", "sperm_head", task=CLS),
                      _row("x1", "s9", "sperm_head", task=CLS), _row("l1", "s7", "lab2", task=CLS))
    mh, mt, mx = _row("mh", "s7", "sperm_head"), _row("mt", "s7", "sperm_tail"), _row("mx", "s9", "sperm_tail")
    c4, f2a, f2b, f43 = (_row("c4", p4, "msd"), _row("f2a", "F_0002", "flare"),
                         _row("f2b", "F_0002", "flare", task=DET), _row("f43", "F_0043", "flare"))
    c300, c5 = _row("c300", p300, "msd"), _row("c5", p5, "msd")
    p1, p2 = _row("p1", "899", "fpdb_plane"), _row("p2", "900", "fpdb_plane")
    b1, b2, q1, q2 = (_row("b1", "fpdb:899", "fhb"), _row("b2", "hc:899", "fhb"), _row("q1", "fpdb:899", "focus"),
                      _row("q2", "focus:001", "focus"))
    _put(r, {"sib/items.jsonl": [a1, h1, x1, l1], "sib/items_f2.jsonl": [h1, x1, l1],
             "sib/metadata_items.jsonl": [mh, mt, mx], "sib/metadata_items_f2.jsonl": [mt, mx],
             "ct/items.jsonl": [c4, f2a, f2b, f43, c300, c5], "ct/items_f2.jsonl": [f2a, f2b, c300, c5],
             "fetal/items.jsonl": [p1, p2, b1, b2, q1, q2], "fetal/items_f2.jsonl": [p2, b1, b2, q1, q2]})


SIBLINGS_AFTER = {"sib/items_f2.jsonl": ["x1", "l1"], "sib/metadata_items_f2.jsonl": ["mx"],
                  "ct/items_f2.jsonl": ["c5"], "fetal/items_f2.jsonl": ["p2", "b2", "q2"]}


def _scored(r: Path) -> list[Path]:
    out = sorted(r.rglob("*_f2.jsonl"))
    for rec in r.rglob("msv_source.json"):
        out += [rec.parent / name for name in json.loads(rec.read_text())["files"] if (rec.parent / name).is_file()]
    return out


def _independent_leaks(r: Path, reg: Path) -> int:
    """Rows of the scored files under r (every *_f2.jsonl and every file an msv_source.json lists) whose source
    identity is that of a (dataset_id, group) that some <stem>.jsonl lost entirely in its <stem>_f2.jsonl: computed
    here from the files and the registry YAML alone, without eval.msv."""
    ents = {e["id"]: e for e in (yaml.safe_load(p.read_text()) for p in reg.glob("*.yaml"))}

    def ident(d, g):
        a = ents.get(d, {}).get("adapter_args") or {}
        hf = a.get("holdout_from")
        if hf and g in hf["cases"]:                         # the other entry groups by image (relpath) here
            return ident(hf["entry"], hf["image"].format(case=hf["cases"][g]))
        pre = {v["holdout_namespace"] for v in (a.get("sources") or {}).values()}
        if a.get("source_entries"):
            pre.add(a["holdout_namespace"])
        for ns in pre:
            if str(g).startswith(ns + ":"):
                return (ns, str(g)[len(ns) + 1:])
        return (a.get("holdout_namespace") or (ents.get(d, {}).get("source") or {}).get("download_group") or d, g)

    def rows(p):
        return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    dropped = set()
    for f in r.rglob("*_f2.jsonl"):
        raw = f.with_name(f.name[: -len("_f2.jsonl")] + ".jsonl")
        if raw.is_file():
            kept = {(y["dataset_id"], y["group"]) for y in rows(f)}
            dropped |= {ident(x["dataset_id"], x["group"]) for x in rows(raw)
                        if (x["dataset_id"], x["group"]) not in kept}
    return sum(1 for f in _scored(r) for x in rows(f) if ident(x["dataset_id"], x["group"]) in dropped)


def test_a_group_dropped_in_one_file_is_dropped_from_every_filtered_file(tmp_path, monkeypatch, capsys, registry):
    r = tmp_path / "msv"
    _closure_root(r)
    monkeypatch.setattr(M, "MSV_ROOT", r)
    meta_f2, other_f2 = r / "v1cu" / "metadata_items_f2.jsonl", r / "other" / "items_f2.jsonl"
    os.chmod(meta_f2, 0o640)
    raw_sha = {p: _sha(p) for p in r.rglob("*.jsonl") if not p.name.endswith("_f2.jsonl")}
    # before: the leaky files are refused, with the reason
    with pytest.raises(M.UnfilteredMSVError,
                       match=r"holds 1 rows of 1 source samples \{'toy': 1\}.*set\(s\) v1cu\)\. .*close"):
        M.resolve(r / "v1cu" / "metadata_items.jsonl")                              # raw name -> the leaky copy
    assert M.decide(other_f2).code == "closure"                                       # cross-set
    assert M.resolve(r / "v1cu" / "items_f2.jsonl") == r / "v1cu" / "items_f2.jsonl"  # g3's partial drop is no leak
    assert {x["file"]: x["refused_code"] for x in M.inventory(r) if x["scorers_read"] is None} == {
        "v1cu/metadata_items.jsonl": "closure", "v1cu/metadata_items_f2.jsonl": "closure",
        "other/items.jsonl": "closure", "other/items_f2.jsonl": "closure"}
    rep = M.leaks(r)
    assert not rep["ok"] and rep["leak_rows"] == 2 == _independent_leaks(r, registry)
    assert (rep["cross_file_leak_rows"], rep["cross_set_leak_rows"], rep["sibling_leak_rows"]) == (1, 1, 0)
    assert rep["dropped_groups"] == 2 == rep["dropped_samples"] and rep["dropped_by_set"] == {"v1cu": 1, "new_v5": 1}
    assert rep["unknown_datasets"] == {} and rep["registry_problems"] == []
    sp = rep["spans"]
    assert sp["samples_in_several_sets"] == 2 and sp["dropped_samples_in_other_sets_scored_files"] == 1
    # a dry run writes nothing
    before = {p: _sha(p) for p in r.rglob("*.jsonl")}
    dry = M.close(r, dry_run=True)
    assert dry["files_changed"] == 2 and {p: _sha(p) for p in r.rglob("*.jsonl")} == before
    # close: rows before and after per file, kept lines byte for byte, mode kept, raw files untouched
    kept_lines = [ln for ln in meta_f2.read_text(encoding="utf-8").splitlines(keepends=True) if '"m2"' not in ln]
    rep = M.close(r)
    files = {f["file"]: f for f in rep["files"]}
    assert (files["v1cu/metadata_items_f2.jsonl"]["rows_before"], files["v1cu/metadata_items_f2.jsonl"]["rows_after"],
            files["v1cu/metadata_items_f2.jsonl"]["removed_cross_file"]) == (3, 2, 1)
    assert (files["other/items_f2.jsonl"]["rows_after"], files["other/items_f2.jsonl"]["removed_cross_set"]) == (2, 1)
    assert not files["v1cu/items_f2.jsonl"]["written"] and not files["new_v5_f2.jsonl"]["removed"]
    assert (rep["rows_before"], rep["rows_after"], rep["leaks_after"], rep["leaks_ok"]) == (9, 7, 0, True)
    assert meta_f2.read_text(encoding="utf-8").splitlines(keepends=True) == kept_lines
    assert _ids(meta_f2) == ["m1", "m3"] and _ids(other_f2) == ["o3", "o4"]
    assert _ids(r / "v1cu" / "items_f2.jsonl") == ["i1", "i3"]                   # g3 (partial drop) stays everywhere
    assert (os.stat(meta_f2).st_mode & 0o777) == 0o640 and not list(r.rglob("*.tmp"))
    assert {p: _sha(p) for p in raw_sha} == raw_sha
    assert _independent_leaks(r, registry) == 0 and M.leaks(r)["ok"]
    assert M.resolve(r / "v1cu" / "metadata_items.jsonl") == meta_f2 and M.resolve(other_f2) == other_f2
    # idempotent
    after = {p: _sha(p) for p in r.rglob("*.jsonl")}
    assert M.close(r)["files_changed"] == 0 and {p: _sha(p) for p in r.rglob("*.jsonl")} == after
    out = M.format_close(rep)
    assert "v1cu/metadata_items_f2.jsonl" in out and "-1 (1 / 0; 0) {'toy': 1}" in out and "-1 (0 / 1; 0)" in out


def test_a_case_is_dropped_from_every_dataset_built_from_its_source(tmp_path, monkeypatch, registry):
    """A sibling dataset of the same source (same download group, a holdout_from scan, a source entry's patient named
    '<namespace>:<patient>') loses the case too; an equal group string of another source does not."""
    r = tmp_path / "msv"
    _sibling_root(r)
    monkeypatch.setattr(M, "MSV_ROOT", r)
    src = M.sources()
    assert src.identity("sperm_tail", "s7") == src.identity("sperm_head", "s7") == ("sperm", "s7")
    assert src.identity("lab2", "s7") == ("lab2", "s7")
    assert src.identity("flare", "F_0002") == src.identity("msd", "Task07/imagesTr/p_004.nii.gz") == (
        "msd", "Task07/imagesTr/p_004.nii.gz")
    assert src.identity("fhb", "fpdb:899") == src.identity("focus", "fpdb:899") == src.identity("fpdb_plane", "899")
    assert src.identity("fhb", "hc:899") == ("hc", "899")
    assert src.identity("focus", "focus:001") == ("fpdb", "focus:001")
    for f in SIBLINGS_AFTER:
        assert M.decide(r / f).code == "closure", f
    with pytest.raises(M.UnfilteredMSVError, match=r"holds 1 rows of 1 source samples \{'sperm_tail': 1\}.*1 of them "
                                                   r"through a sibling dataset built from the same source"):
        M.resolve(r / "sib" / "metadata_items_f2.jsonl")
    rep = M.leaks(r)
    assert not rep["ok"] and rep["leak_rows"] == 7 == _independent_leaks(r, registry)
    assert rep["sibling_leak_rows"] == 6 and rep["dropped_groups"] == 5 and rep["dropped_samples"] == 4
    several = {tuple(x["source"]): x for x in rep["dropped_samples_in_several_datasets"]}
    assert several[("sperm", "s7")]["datasets"] == ["sperm_acrosome", "sperm_head", "sperm_tail"]
    assert several[("sperm", "s7")]["dropped_as"] == ["sperm_acrosome:s7", "sperm_head:s7"]
    rep = M.close(r)
    assert rep["leaks_ok"] and _independent_leaks(r, registry) == 0
    assert {f: _ids(r / f) for f in SIBLINGS_AFTER} == SIBLINGS_AFTER
    files = {f["file"]: f for f in rep["files"]}
    assert files["ct/items_f2.jsonl"]["removed_by_dataset"] == {"flare": 2, "msd": 1}
    assert files["ct/items_f2.jsonl"]["removed_sibling"] == 3 and files["sib/items_f2.jsonl"]["removed_sibling"] == 0
    for f in SIBLINGS_AFTER:
        assert M.resolve(r / f) == r / f
    assert M.close(r)["files_changed"] == 0


def test_the_source_identity_is_the_holdout_key_of_the_real_registry(monkeypatch):
    """On the real registry: the MHSMA, FLARE22 / MSD Task07 and fetal sibling rows that leaked into scored files on
    2026-12-03 share their dropped case's identity; equal strings of unrelated sources do not; and for every entry
    whose adapter keeps core's own key, core.Context.assign puts a group on the side that sha1('<namespace>::<group>')
    gives, i.e. the namespace is the key the data engine holds patients out by."""
    from data_engine.adapters.core import Context
    monkeypatch.setattr(M, "REGISTRY", REAL_REGISTRY)
    src = M.sources()
    assert src.problems == ()
    ident = src.identity
    g = "_downloads/x_128_train.npy#0358"
    assert ident("mhsma_tail", g) == ident("mhsma_head", g) == ident("mhsma_acrosome", g) == ("mhsma", g)
    assert ident("flare22", "FLARE22_Tr_0002") == ident("msd_task07_pancreas",
                                                        "Task07_Pancreas/imagesTr/pancreas_004.nii.gz")
    assert ident("flare22", "FLARE22_Tr_0043") == ident("msd_task07_pancreas",
                                                        "Task07_Pancreas/imagesTr/pancreas_300.nii.gz")
    assert ident("fetal_head_biometry", "fetal_planes_db:899") == ident("focus_fetal_heart", "fetal_planes_db:899") \
        == ident("fetal_planes_db_plane", "899")
    assert ident("fetal_head_biometry", "hc18:018") == ident("hc18_fetal_head", "018")
    assert ident("isic2019", "ISIC_0000001") == ident("isic2018_task3", "ISIC_0000001")
    assert ident("amos22_ct", "patient-01acbca8b29a") == ident("amos22_mri", "patient-01acbca8b29a")
    assert ident("totalsegmentator_ct", "s0653") != ident("totalsegmentator_mri", "s0653")
    assert ident("huncrc_patch", "111") != ident("nih_chestxray14", "111")
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    groups = [f"case-{i:04d}" for i in range(40)]
    checked = 0
    for p in sorted(REAL_REGISTRY.glob("*.yaml")):
        e = yaml.load(p.read_text(), Loader=loader)
        if (e.get("adapter_args") or {}).get("holdout_namespace"):
            continue                                           # custom adapters hash under that namespace themselves
        ctx = Context(e, Path("."), Path("."), {"holdout_frac": 0.5})
        ns = src.namespace[e["id"]]
        for grp in groups:
            h = int(hashlib.sha1(f"{ns}::{grp}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
            assert ctx.assign(grp) == ("holdout" if h < 0.5 else "train"), (e["id"], grp)
        checked += 1
    assert checked > 200


def test_group_of_is_cores_group():
    """eval.msv restates core.Context.group for a file without a table row (holdout_from scans), so that it needs no
    image libraries: both give the same group for every spec, and for every holdout_from case of the real registry."""
    from data_engine.adapters.core import AdapterError, Context
    rel = "Task07_Pancreas/imagesTr/pancreas_004.nii.gz"
    for args in ({}, {"group_from": "image"}, {"group_from": "parent"},
                 {"group_from": r"re:(?P<g>pancreas_\d+)"}, {"group_from": r"re:imagesTr/[a-z]+"}):
        assert M.group_of({"adapter_args": args}, rel) == Context({"id": "x"}, Path("."), Path("."), args).group(rel)
    with pytest.raises(ValueError, match="did not match"):
        M.group_of({"adapter_args": {"group_from": r"re:(?P<g>liver_\d+)"}}, rel)
    with pytest.raises(AdapterError):
        Context({"id": "x"}, Path("."), Path("."), {"group_from": r"re:(?P<g>liver_\d+)"}).group(rel)
    with pytest.raises(ValueError, match="needs a table row"):
        M.group_of({"adapter_args": {"group_from": "col:patient"}}, rel)
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    ents = {e["id"]: e for e in (yaml.load(p.read_text(), Loader=loader) for p in REAL_REGISTRY.glob("*.yaml"))}
    n = 0
    for e in ents.values():
        hf = (e.get("adapter_args") or {}).get("holdout_from")
        if hf:
            other = ents[hf["entry"]]
            ctx = Context(other, Path("."), Path("."), dict(other.get("adapter_args") or {}))
            for case in hf["cases"].values():
                img = hf["image"].format(case=case)
                assert M.group_of(other, img) == ctx.group(img)
                n += 1
    assert n >= 50


def test_eval_msv_needs_no_image_libraries(tmp_path, registry):
    """The compat environments have no scipy (and a runner may have no numpy or Pillow at hand), and every runner reads
    its items through eval.msv: the source identity, the closure, close and leaks run with those imports blocked."""
    r = tmp_path / "msv"
    _sibling_root(r)
    code = f"""
import sys
from pathlib import Path
for name in ("numpy", "scipy", "PIL", "torch", "data_engine.adapters", "data_engine.adapters.core"):
    sys.modules[name] = None
import eval.msv as M
src = M.sources()
assert src.problems == () and len(src.mapped["flare22"][1]) == 50, src.problems
M.REGISTRY = Path({str(registry)!r})
M.MSV_ROOT = Path({str(r)!r})
assert M.decide({str(r / "sib" / "metadata_items_f2.jsonl")!r}).code == "closure"
assert M.close({str(r)!r})["leaks_ok"] and M.leaks({str(r)!r})["ok"]
print("NO-IMAGE-LIBS-OK")
"""
    res = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True)
    assert res.returncode == 0 and "NO-IMAGE-LIBS-OK" in res.stdout, res.stderr


def test_leaks_fails_for_a_dataset_the_registry_lacks(tmp_path, monkeypatch, registry, capsys):
    r = tmp_path / "msv"
    _closure_root(r)
    M.close(r)
    assert M.leaks(r)["ok"]
    _put(r, {"other/items.jsonl": [_row("o1", "g2", task=CLS), _row("o3", "g3", task=DET), _row("o4", "g4", task=CLS),
                                   _row("u1", "g1", "unregistered")],
             "other/items_f2.jsonl": [_row("o3", "g3", task=DET), _row("o4", "g4", task=CLS),
                                      _row("u1", "g1", "unregistered")]})
    rep = M.leaks(r)
    assert not rep["ok"] and rep["leak_rows"] == 0 and rep["unknown_datasets"] == {"unregistered": 2}
    assert M.main(["leaks", "--root", str(r)]) == 1
    assert "siblings cannot be followed): {'unregistered': 2}" in capsys.readouterr().out
    assert M.main(["leaks", "--root", str(r), "--registry", str(REAL_REGISTRY)]) == 1     # the real one lacks toy
    assert M.REGISTRY == registry                                                         # --registry is per call


def test_leaks_counts_a_derived_set_that_holds_a_dropped_sample(tmp_path, monkeypatch):
    """A derived set under the root is scored as it is, so the proof counts its rows: one whose record still matches
    its clean source but whose own rows hold a dropped case (built by hand, or from an older version) fails it."""
    r = tmp_path / "msv"
    _closure_root(r)
    monkeypatch.setattr(M, "MSV_ROOT", r)
    M.close(r)
    src = r / "v1cu" / "items_f2.jsonl"
    d = r / "devsize" / "v1cu_f2_299"
    _write(d / "items.jsonl", [_row("i1@px299", "g1", task=CLS)])
    M.write_provenance(d, {"items.jsonl": src}, "test")
    rep = M.leaks(r)
    assert rep["ok"] and {f["file"]: f["kind"] for f in rep["files"]}["devsize/v1cu_f2_299/items.jsonl"] == "derived"
    _write(d / "items.jsonl", [_row("i1@px299", "g1", task=CLS), _row("i2@px299", "g2", task=CLS)])
    rep = M.leaks(r)
    leak = {f["file"]: f for f in rep["files"]}["devsize/v1cu_f2_299/items.jsonl"]
    assert not rep["ok"] and rep["leak_rows"] == 1 == leak["leak_rows"] == leak["cross_file_rows"]
    with pytest.raises(M.UnfilteredMSVError, match="holds 1 rows of source samples that the closure drops"):
        M.resolve(d / "items.jsonl")
    src.write_bytes(src.read_bytes() + b"\n")                   # the source changes (same rows): the set is stale
    rep = M.leaks(r)
    assert rep["ok"] and rep["stale_derived_files"] == ["devsize/v1cu_f2_299/items.jsonl"]


def test_close_refuses_inconsistent_pairs(tmp_path, monkeypatch, registry):
    """A filtered file holding a row its raw file lacks means the raw file changed after filtering: the groups read off
    the pair are not the filter's, so close refuses and writes nothing."""
    r = tmp_path / "msv"
    _closure_root(r)
    monkeypatch.setattr(M, "MSV_ROOT", r)
    _write(r / "other" / "items.jsonl", [_row("o4", "g4", task=CLS)])                  # o1, o3 now only in the f2 file
    before = {p: _sha(p) for p in r.rglob("*.jsonl")}
    with pytest.raises(M.UnfilteredMSVError, match="inconsistent raw/filtered pairs"):
        M.close(r)
    assert {p: _sha(p) for p in r.rglob("*.jsonl")} == before
    rep = M.leaks(r)
    assert not rep["ok"] and rep["inconsistent_pairs"][0]["rows_not_in_raw"] == 2


def test_close_never_undoes_a_write_made_while_it_runs(tmp_path, monkeypatch):
    """A filtered file rewritten after close read it (a filter run writing at the same time) is not replaced."""
    r = tmp_path / "msv"
    _closure_root(r)
    meta_f2 = r / "v1cu" / "metadata_items_f2.jsonl"
    real = M.shutil.copymode

    def copymode_then_concurrent_write(src, dst):           # runs between close's read and its replace
        if Path(src) == meta_f2:
            _concurrent_write(r, meta_f2)
        real(src, dst)
    monkeypatch.setattr(M.shutil, "copymode", copymode_then_concurrent_write)
    with pytest.raises(M.UnfilteredMSVError, match="changed while close was running"):
        M.close(r)
    assert _ids(meta_f2) == ["m1", "m2", "m3", "m9"] and not list(r.rglob("*.tmp"))   # the write survives
    monkeypatch.setattr(M.shutil, "copymode", real)
    assert M.close(r)["leaks_ok"] and _ids(meta_f2) == ["m1", "m3", "m9"]


def _concurrent_write(r: Path, target: Path) -> None:
    for p in (r / "v1cu" / "metadata_items.jsonl", target):     # as a filter run would: a kept row m9, raw and filtered
        with open(p, "a", encoding="utf-8") as f:
            f.write(_line(_row("m9", "g9")))


@pytest.mark.parametrize("when", ["after the read, while close parses", "just before close hashes the file"])
def test_close_replaces_a_file_only_while_it_has_the_bytes_close_read(when, tmp_path, monkeypatch):
    """Compare and swap: close takes the hash of the very bytes it parses, before computing anything, and replaces a
    file only if its sha256 is still that hash. A write landing at any point after the read (here: while the bytes are
    parsed, or inside the hash check itself, the window bca8ca2 left open by hashing after parsing) is never lost, and
    the next close keeps the new row."""
    r = tmp_path / "msv"
    _closure_root(r)
    meta_f2 = r / "v1cu" / "metadata_items_f2.jsonl"
    original = meta_f2.read_bytes()
    state = {"done": False}
    real_parse, real_sha = M._parse, M.sha256

    def parse(data):
        if data == original and not state["done"]:
            state["done"] = True
            _concurrent_write(r, meta_f2)
        return real_parse(data)

    def sha(p):
        if Path(p) == meta_f2 and not state["done"]:
            state["done"] = True
            _concurrent_write(r, meta_f2)
        return real_sha(p)
    if when.startswith("after"):
        monkeypatch.setattr(M, "_parse", parse)
    else:
        monkeypatch.setattr(M, "sha256", sha)
    with pytest.raises(M.UnfilteredMSVError, match="changed while close was running"):
        M.close(r)
    assert state["done"] and _ids(meta_f2) == ["m1", "m2", "m3", "m9"] and not list(r.rglob("*.tmp"))
    monkeypatch.setattr(M, "_parse", real_parse)
    monkeypatch.setattr(M, "sha256", real_sha)
    rep = M.close(r)
    assert rep["leaks_ok"] and _ids(meta_f2) == ["m1", "m3", "m9"] and rep["dropped_groups"] == 2   # g9 is no drop


def test_a_derived_set_follows_its_source_through_the_closure(tmp_path, monkeypatch):
    r = tmp_path / "msv"
    _closure_root(r)
    monkeypatch.setattr(M, "MSV_ROOT", r)
    src = r / "v1cu" / "items_f2.jsonl"
    probe = tmp_path / "probe"
    _write(probe / "items_both.jsonl", [_row("i1", "g1"), _row("i3", "g3")])
    M.write_provenance(probe, {"items_both.jsonl": src}, "test")                        # a clean source
    with pytest.raises(M.UnfilteredMSVError, match="not an existing filtered MSV file"):   # a leaky source
        M.write_provenance(probe, {"meta.jsonl": r / "v1cu" / "metadata_items_f2.jsonl"}, "test")
    assert M.resolve(probe / "items_both.jsonl") == probe / "items_both.jsonl"
    # another file of the set drops case g1 (re-filtered): the unchanged source now holds a dropped source sample
    _write(r / "v1cu" / "metadata_items_f2.jsonl", [_row("m3", "g3")])
    with pytest.raises(M.UnfilteredMSVError, match="built from a filtered file that holds source samples dropped"):
        M.resolve(probe / "items_both.jsonl")
    M.close(r)                                                                            # the source changes
    with pytest.raises(M.UnfilteredMSVError, match="changed after the set was built"):
        M.resolve(probe / "items_both.jsonl")
    M.write_provenance(probe, {"items_both.jsonl": src}, "test")                        # re-recorded, rows kept
    with pytest.raises(M.UnfilteredMSVError, match="holds 1 rows of source samples that the closure drops"):
        M.resolve(probe / "items_both.jsonl")
    _write(probe / "items_both.jsonl", [_row("i3", "g3")])                               # rebuilt
    assert M.resolve(probe / "items_both.jsonl") == probe / "items_both.jsonl"


def test_leaks_and_close_command_lines(tmp_path, monkeypatch, capsys, registry):
    r = tmp_path / "msv"
    _closure_root(r)
    out = tmp_path / "leaks.json"
    assert M.main(["leaks", "--root", str(r), "--json", str(out)]) == 1
    text = capsys.readouterr().out
    assert "MSV-LEAKS-FOUND" in text and "cross-file 1, cross-set 1; through a sibling dataset 0" in text
    assert json.loads(out.read_text())["leak_rows"] == 2
    before = {p: _sha(p) for p in r.rglob("*.jsonl")}
    assert M.main(["close", "--root", str(r), "--dry-run"]) == 0
    assert "2 to change; rows 9 -> 7" in capsys.readouterr().out and {p: _sha(p) for p in r.rglob("*.jsonl")} == before
    assert M.main(["close", "--root", str(r), "--json", str(tmp_path / "close.json")]) == 0
    assert "2 changed; rows 9 -> 7" in capsys.readouterr().out
    assert json.loads((tmp_path / "close.json").read_text())["leaks_ok"] is True
    assert M.main(["leaks", "--root", str(r)]) == 0 and "MSV-LEAKS-OK" in capsys.readouterr().out
    rc = subprocess.run([sys.executable, "-m", "eval.msv", "leaks", "--root", str(r), "--registry", str(registry)],
                        cwd=REPO, capture_output=True, text=True)
    assert rc.returncode == 0 and "MSV-LEAKS-OK" in rc.stdout


# --- scorers, runners and reports -------------------------------------------------------------------------------------
def test_score_pilot_and_metadata_reports_read_only_filtered_items(root, tmp_path, capsys):
    from eval import metadata_eval, pilot_report
    from eval.harness_replica import score as S
    preds = _write(tmp_path / "preds.jsonl", [{"id": "c1", "raw": "<answer>PDR</answer>"},
                                              {"id": "c2", "raw": "<answer>NPDR</answer>"}])
    S.main(["--items", str(root / "kept" / "items.jsonl"), "--preds", str(preds)])
    rep = json.loads(capsys.readouterr().out)
    assert rep["n"] == 1 and rep["not_in_items"] == 1 and "non_selection" not in rep   # c2 dropped: not scored
    pilot_report.main(["--items", str(root / "kept" / "items.jsonl"), "--run", f"a={preds}"])
    assert json.loads(capsys.readouterr().out)["runs"]["a"]["n"] == 1
    mp = _write(tmp_path / "mpreds.jsonl", [{"id": "m1", "raw": '{"modality": "mri"}'},
                                            {"id": "m2", "raw": '{"modality": "ct"}'}])
    assert metadata_eval.score(root / "meta" / "metadata_items.jsonl", mp)["n"] == 1
    for call in (lambda: S.main(["--items", str(root / "old" / "items.jsonl"), "--preds", str(preds)]),
                 lambda: pilot_report.main(["--items", str(root / "old" / "items.jsonl"), "--run", f"a={preds}"]),
                 lambda: metadata_eval.score(root / "old" / "items.jsonl", mp)):
        with pytest.raises(M.UnfilteredMSVError):
            call()


def test_scoring_a_copy_without_provenance_needs_the_non_selection_flag(root, tmp_path, monkeypatch, capsys):
    """The 2026-11-26 compat picks and the prune smoke items are MSV copies outside the root that still hold items
    the filter dropped (here c2 / m2): every scorer and runner refuses them unless --non-selection compat|smoke is
    given, and the scorers then mark the report."""
    from eval import metadata_eval, pilot_report
    from eval.harness_replica import run_official as R
    from eval.harness_replica import run_vllm as V
    from eval.harness_replica import score as S
    from package import dry_run as D
    copy = _write(tmp_path / "compat" / "items" / "p1_20.jsonl", ITEMS)
    meta = _write(tmp_path / "compat" / "items" / "p2_20.jsonl", META)
    preds = _write(tmp_path / "preds.jsonl", [{"id": "c1", "raw": "<answer>PDR</answer>"},
                                              {"id": "c2", "raw": "<answer>NPDR</answer>"}])
    mp = _write(tmp_path / "mpreds.jsonl", [{"id": "m1", "raw": '{"modality": "mri"}'},
                                            {"id": "m2", "raw": '{"modality": "ct"}'}])
    for call in (lambda: S.main(["--items", str(copy), "--preds", str(preds)]),
                 lambda: pilot_report.main(["--items", str(copy), "--run", f"a={preds}"]),
                 lambda: metadata_eval.main(["score", "--items", str(meta), "--preds", str(mp)])):
        with pytest.raises(M.UnfilteredMSVError, match="without provenance"):
            call()
    S.main(["--items", str(copy), "--preds", str(preds), "--non-selection", "compat"])
    rep = json.loads(capsys.readouterr().out)
    assert rep["n"] == 2 and rep["non_selection"] == "compat"
    pilot_report.main(["--items", str(copy), "--run", f"a={preds}", "--non-selection", "smoke"])
    assert json.loads(capsys.readouterr().out)["non_selection"] == "smoke"
    metadata_eval.main(["score", "--items", str(meta), "--preds", str(mp), "--non-selection", "smoke"])
    out = capsys.readouterr().out
    assert json.loads(out[out.index("{"):])["non_selection"] == "smoke"

    class Reached(Exception):
        pass

    def model(*a, **k):
        raise Reached
    monkeypatch.setattr(R, "load_llm", model)
    monkeypatch.setitem(sys.modules, "vllm", None)                    # importing vLLM fails: the model stage
    for mod, argv in ((R, ["run_official", "--model", "x", "--items", str(copy), "--out", str(tmp_path / "p.jsonl")]),
                      (V, ["run_vllm", "--model", "x", "--items", str(copy), "--out", str(tmp_path / "v.jsonl")])):
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(M.UnfilteredMSVError, match="without provenance"):
            mod.main()
        monkeypatch.setattr(sys, "argv", argv + ["--non-selection", "compat"])
        with pytest.raises((Reached, ImportError)):                     # read; stopped where the model would load
            mod.main()
    with pytest.raises(M.UnfilteredMSVError):
        metadata_eval.run("x", meta, tmp_path / "m.jsonl")
    with pytest.raises(ImportError):
        metadata_eval.run("x", meta, tmp_path / "m.jsonl", non_selection="smoke")
    seen = []
    monkeypatch.setattr(D, "run", lambda *a, **k: seen.append(a[1:3]) or dict.fromkeys(
        ("timing", "memory_mib", "engine_memory", "resources", "parse", "sequential", "truncated", "deviations",
         "images")))
    base = ["--repo", str(tmp_path), "--out", str(tmp_path / "o"), "--gpu-index", "0", "--p1", str(copy), "--p2",
            str(meta)]
    with pytest.raises(M.UnfilteredMSVError):
        D.main(base)
    assert D.main(base + ["--non-selection", "compat"]) == 0 and seen == [(copy, meta)]


def test_strict_rescore_scores_filtered_files_and_refuses_a_set_without_one(root, tmp_path, monkeypatch, capsys):
    from eval import strict_rescore as SR
    ev = tmp_path / "eval"
    _write(ev / "runA" / "p1" / "preds.jsonl", [{"id": "c1", "raw": "<answer>PDR</answer>"},
                                                {"id": "c2", "raw": "<answer>NPDR</answer>"}])
    _write(ev / "runA" / "p2" / "preds.jsonl", [{"id": "m1", "raw": "{}"}, {"id": "m2", "raw": "{}"}])
    monkeypatch.setattr(SR, "EVAL", ev)
    monkeypatch.setattr(SR, "PASS1_RUNS", [("kept", "p1", root / "kept" / "items.jsonl")])
    monkeypatch.setattr(SR, "PASS2_RUNS", [("meta", "p2", root / "meta" / "metadata_items.jsonl")])
    out = tmp_path / "report.json"
    assert SR.main(["--models", "runA", "--out", str(out), "--pending", str(tmp_path / "pending.jsonl")]) == 0
    rep = json.loads(out.read_text())
    assert rep["items_files"] == {"kept": str(root / "kept" / "items_f2.jsonl"),
                                  "meta": str(root / "meta" / "metadata_items_f2.jsonl")}
    a = rep["models"]["runA"]
    assert a["kept"]["n"] == 1 and a["kept"]["items"].endswith("items_f2.jsonl") and a["meta"]["n"] == 1
    monkeypatch.setattr(SR, "PASS1_RUNS", SR.PASS1_RUNS + [("old", "p1", root / "old" / "items.jsonl")])
    out.unlink()
    with pytest.raises(M.UnfilteredMSVError):
        SR.main(["--models", "runA", "--out", str(out), "--pending", str(tmp_path / "pending.jsonl")])
    assert not out.exists()                                            # refused before anything is written


def test_panel_and_dry_run_refuse_sets_without_a_filtered_file(root, tmp_path, monkeypatch):
    from eval.panel.run_panel import correct_map
    from package import dry_run as D
    preds = _write(tmp_path / "preds_m.jsonl", [{"id": "c1", "raw": "<answer>PDR</answer>"},
                                                {"id": "c2", "raw": "<answer>PDR</answer>"}])
    assert correct_map(root / "kept" / "items.jsonl", preds, {}) == {"c1": True}     # c2: not in the filtered file
    with pytest.raises(M.UnfilteredMSVError):
        correct_map(root / "old" / "items.jsonl", preds, {})
    seen = []
    monkeypatch.setattr(D, "run", lambda *a, **k: seen.append(a[1:3]) or dict.fromkeys(
        ("timing", "memory_mib", "engine_memory", "resources", "parse", "sequential", "truncated", "deviations",
         "images")))
    base = ["--repo", str(tmp_path), "--out", str(tmp_path / "o"), "--gpu-index", "0"]
    assert D.main(base + ["--p1", str(root / "kept" / "items.jsonl"), "--p2",
                          str(root / "meta" / "metadata_items.jsonl")]) == 0
    assert seen == [(root / "kept" / "items_f2.jsonl", root / "meta" / "metadata_items_f2.jsonl")]
    with pytest.raises(M.UnfilteredMSVError):
        D.main(base + ["--p1", str(root / "old" / "items.jsonl"), "--p2", str(root / "meta" / "metadata_items.jsonl")])
    assert len(seen) == 1                                              # run() never reached


def test_runners_refuse_before_loading_a_model(root, tmp_path, monkeypatch):
    """run_official and run_vllm read their item files (filtered only) before any model loads."""
    from eval.harness_replica import run_official as R
    from eval.harness_replica import run_vllm as V

    def no_model(*a, **k):
        raise AssertionError("the model must not load for a refused set")
    monkeypatch.setattr(R, "load_llm", no_model)
    for argv in (["--items", str(root / "old" / "items.jsonl"), "--out", str(tmp_path / "p.jsonl")],
                 ["--meta-items", str(root / "old" / "items.jsonl"), "--meta-out", str(tmp_path / "m.jsonl")]):
        monkeypatch.setattr(sys, "argv", ["run_official", "--model", "x", *argv])
        with pytest.raises(M.UnfilteredMSVError):
            R.main()
    monkeypatch.setitem(sys.modules, "vllm", None)                    # importing vLLM would fail the test
    monkeypatch.setattr(sys, "argv", ["run_vllm", "--model", "x", "--items", str(root / "old" / "items.jsonl"),
                                      "--out", str(tmp_path / "v.jsonl")])
    with pytest.raises(M.UnfilteredMSVError):
        V.main()
    for rel, n in (("eval/harness_replica/run_hf.py", 1), ("eval/harness_replica/run_hf_official.py", 2)):  # GPU envs
        text = (REPO / rel).read_text()
        assert text.count("non_selection=a.non_selection)") == n and "add_non_selection_arg(ap)" in text, rel
        assert "json.loads(l) for l in open(a." not in text, rel


def test_rotation_probe_prepares_from_filtered_files_only(root, tmp_path, monkeypatch):
    from PIL import Image

    from eval import rotation_probe as RP
    v1 = root / "v1cu"
    img = tmp_path / "img.png"
    Image.new("RGB", (8, 6)).save(img)
    rows = [dict(ITEMS[0], id="ct-1", dataset_id="ctset", image=str(img))]
    _write(v1 / "items.jsonl", rows)
    _write(v1 / "metadata_items.jsonl", [dict(META[0], dataset_id="ctset", metadata_gt={"modality": "ct"})])
    monkeypatch.setattr(RP, "MSV", v1)
    monkeypatch.setattr(RP, "EVAL", tmp_path / "eval")               # the verdict cache never reads the real eval tree
    (tmp_path / "eval").mkdir()
    out = tmp_path / "probe"
    with pytest.raises(M.UnfilteredMSVError):                          # no metadata_items_f2 / items_f2 yet
        RP.prepare(v1 / "items.jsonl", out)
    _write(v1 / "metadata_items_f2.jsonl", [dict(META[0], dataset_id="ctset", metadata_gt={"modality": "ct"})])
    with pytest.raises(M.UnfilteredMSVError):
        RP.prepare(v1 / "items.jsonl", out)
    _write(v1 / "items_f2.jsonl", rows)
    assert RP.default_items() == v1 / "items_f2.jsonl"
    summary = RP.prepare(v1 / "items.jsonl", out)                     # the raw name is read as its filtered copy
    assert summary["items_file"] == str(v1 / "items_f2.jsonl") and summary["kept"] == 1
    for name in RP.PREPARED:
        assert M.require_derived(out / name) == v1 / "items_f2.jsonl"
    _write(out / "preds.jsonl", [])
    assert RP.score(out, [], 10, None)["items_source"] == str(v1 / "items_f2.jsonl")
    (out / "msv_source.json").unlink()                                 # a probe prepared before 2026-12-03
    with pytest.raises(M.UnfilteredMSVError, match="msv_source.json"):
        RP.score(out, [], 10, None)


def _pick_code() -> str:
    comp = (REPO / "package" / "compat_official.sh").read_text()
    return comp.split("cat > \"$OUT/_tools/pick.py\" <<'PYEOF'\n", 1)[1].split("\nPYEOF", 1)[0]


def test_compat_picks_record_their_filtered_source(root, tmp_path, monkeypatch):
    """package/compat_official.sh's pick.py reads the filtered file and records it, so the picks are a derived set (a
    dry run reads them without a flag); a source without provenance is refused before anything is written."""
    out = tmp_path / "compat" / "items"
    out.mkdir(parents=True)
    for src, n, dst in ((root / "kept" / "items.jsonl", 5, out / "p1.jsonl"),
                        (root / "meta" / "metadata_items.jsonl", 5, out / "p2.jsonl")):
        monkeypatch.setattr(sys, "argv", ["pick.py", str(src), str(n), str(dst)])
        exec(compile(_pick_code(), "pick.py", "exec"), {"__name__": "__main__"})
    assert _ids(out / "p1.jsonl") == ["c1"] and _ids(out / "p2.jsonl") == ["m1"]
    rec = json.loads((out / "msv_source.json").read_text())["files"]
    assert rec["p1.jsonl"]["source"] == str(root / "kept" / "items_f2.jsonl")
    assert rec["p2.jsonl"]["builder"] == "package/compat_official.sh pick.py"
    assert M.decide(out / "p1.jsonl").kind == "derived" and M.resolve(out / "p2.jsonl") == out / "p2.jsonl"
    smoke = _write(tmp_path / "smoke" / "items.jsonl", ITEMS)
    monkeypatch.setattr(sys, "argv", ["pick.py", str(smoke), "5", str(out / "p3.jsonl")])
    with pytest.raises(M.UnfilteredMSVError, match="without provenance"):
        exec(compile(_pick_code(), "pick.py", "exec"), {"__name__": "__main__"})
    assert not (out / "p3.jsonl").exists()


# --- shell entry points and direct readers ----------------------------------------------------------------------------
def test_eval_scripts_name_only_filtered_msv_files():
    """eval_official.sh (the v9 rounds' evaluation) runs the filtered v1cu and MSV-OOD files and stops before any GPU
    work when one is missing; the other entry points default to filtered files and check them first."""
    off = (REPO / "eval" / "eval_official.sh").read_text()
    for f in ("$M/v1cu/items_f_f2.jsonl", "$M/v1cu/metadata_items_f2.jsonl", "$M/ood_v1/items_f2.jsonl",
              "$M/ood_v1/metadata_items_f2.jsonl"):
        assert f in off, f
    assert "items_f.jsonl" not in off and "/metadata_items.jsonl" not in off and "ood_v1/items.jsonl" not in off
    assert off.index("eval.msv resolve") < off.index("eval.harness_replica.run_official")
    ck = (REPO / "eval" / "eval_checkpoint.sh").read_text()
    assert "msv/v1cu/items_f_f2.jsonl" in ck and ck.index("eval.msv resolve") < ck.index("package.export")
    assert "eval.msv resolve" in (REPO / "eval" / "robustness.sh").read_text()
    comp = (REPO / "package" / "compat_official.sh").read_text()
    assert "v1cu/items_f_f2.jsonl}" in comp and "v1cu/metadata_items_f2.jsonl}" in comp
    assert "from eval.msv import decide, require_derived, resolve, write_provenance" in comp
    assert 'SETS=${DEVSIZE_SETS:-v1cu_f2}' in (REPO / "eval" / "eval_devsize.sh").read_text()
    for s in ("eval_official.sh", "eval_checkpoint.sh", "robustness.sh", "eval_devsize.sh"):
        assert subprocess.run(["bash", "-n", str(REPO / "eval" / s)], capture_output=True).returncode == 0, s
    for s in ("compat_official.sh", "compat_matrix.sh"):
        assert subprocess.run(["bash", "-n", str(REPO / "package" / s)]).returncode == 0, s


# a run of a module that reads MSV item files through eval.msv: `python -m <module>`, the scripts' gpu/cpu wrappers
# around it, or compat_matrix.sh's `python -m $mod`
CALL = re.compile(r"(?:\bpython -m|(?<![\w$-])(?:gpu|cpu))\s+(?:\$mod\b|eval\.harness_replica\."
                  r"(?:run_hf_official|run_hf|run_official|run_vllm|score)\b|eval\.metadata_eval\b|"
                  r"eval\.pilot_report\b|package\.dry_run\b|eval\.msv resolve\b)")
NON_SELECTION_SCRIPTS = {"package/compat_matrix.sh": "compat"}       # scripts whose results select nothing


def _shell_calls(text: str) -> list[str]:
    """Logical lines (backslash continuations joined) that run a module reading MSV item files through eval.msv."""
    lines = text.replace("\\\n", " ").splitlines()
    return [ln for ln in lines if not ln.lstrip().startswith("#") and CALL.search(ln)]


def test_every_shell_caller_of_an_msv_reader_states_its_use():
    """Every shell script that runs an MSV runner, scorer or report: a non-selection script (the compat matrix, whose
    default items are a smoke copy without MSV provenance) passes --non-selection on every such call; a selection script
    (eval_official, eval_checkpoint, robustness, eval_devsize, ...) never passes it and defaults only to MSV files."""
    found = {}
    for top in ("eval", "package", "train", "tools", "data_engine"):
        for p in sorted((REPO / top).rglob("*.sh")):
            calls = _shell_calls(p.read_text())
            if calls:
                found[p.relative_to(REPO).as_posix()] = calls
    assert set(found) == set(NON_SELECTION_SCRIPTS) | {"eval/eval_checkpoint.sh", "eval/robustness.sh",
                                                       "eval/eval_official.sh", "eval/eval_devsize.sh"}, sorted(found)
    assert len(found["package/compat_matrix.sh"]) == 3 and len(found["eval/eval_official.sh"]) == 3, found
    for rel, calls in found.items():
        text = (REPO / rel).read_text()
        if rel in NON_SELECTION_SCRIPTS:
            assert f'NS="--non-selection {NON_SELECTION_SCRIPTS[rel]}"' in text, rel
            for ln in calls:
                assert re.search(r"\$NS\b", ln), (rel, ln)
            assert "python3" not in text, rel                      # uv only
            continue
        assert "--non-selection" not in text and "$NS" not in text, rel
        for default in re.findall(r"/home/prachh/work/mmbu/[^\s\"'}]*\.jsonl", text):
            assert default.startswith(f"{M.MSV_ROOT}/") and M.is_filtered(default), (rel, default)


FAKE_UV = r"""#!/bin/bash
# a stand-in for uv (tests/test_msv_filtered.py): record the call, then run its python part with the test's interpreter
printf '%s\n' "$*" >> "$UV_LOG"
while [ $# -gt 0 ] && [ "$1" != python ]; do shift; done
shift
case " $* " in
  *" -m eval.harness_replica.run_hf "*|*" -m eval.harness_replica.run_vllm "*) exec "$REAL_PY" "$FAKE_RUNNER" "$@" ;;
esac
exec "$REAL_PY" "$@"
"""

FAKE_RUNNER = r'''"""Run a runner as `python -m <module> args` with its model libraries missing: arguments are parsed
and the item file is read through eval.msv exactly as in the GPU env, and the run stops where the model would load;
then one prediction per item is written. Exit 3: the item file was refused."""
import json
import os
import runpy
import sys
import types

sys.path.insert(0, os.getcwd())                       # the repo root (package/compat_matrix.sh cd's there)
mod, args = sys.argv[2], sys.argv[3:]
sys.modules["torch"] = types.ModuleType("torch")      # run_hf imports torch at module level
for name in ("transformers", "vllm", "qwen_vl_utils"):
    sys.modules[name] = None                          # the model stage: ImportError
from eval.msv import UnfilteredMSVError               # noqa: E402

sys.argv = [mod, *args]
try:
    runpy.run_module(mod, run_name="__main__", alter_sys=True)
except UnfilteredMSVError as e:
    print(f"REFUSED {e}", file=sys.stderr)
    sys.exit(3)
except ImportError:
    pass                                              # read; the model would load here
else:
    sys.exit(4)
items, out = args[args.index("--items") + 1], args[args.index("--out") + 1]
with open(items) as f, open(out, "w") as w:
    for line in f:
        if line.strip():
            w.write(json.dumps({"id": json.loads(line)["id"], "raw": "<answer>PDR</answer>"}) + "\n")
'''


def _compat_env(tmp_path: Path) -> tuple[dict, Path, Path]:
    fake = tmp_path / "bin" / "uv"
    fake.parent.mkdir(exist_ok=True)
    fake.write_text(FAKE_UV)
    fake.chmod(0o755)
    runner = tmp_path / "fake_runner.py"
    runner.write_text(FAKE_RUNNER)
    log = tmp_path / "uv.log"
    env = {k: v for k, v in os.environ.items() if k not in ("ONLY", "OUT", "VIRTUAL_ENV")}
    env.update(PATH=f"{fake.parent}:{os.environ['PATH']}", UV_LOG=str(log), REAL_PY=sys.executable,
               FAKE_RUNNER=str(runner), OUT=str(tmp_path / "out"), HF_TOKEN="test-token", CUDA_VISIBLE_DEVICES="")
    return env, runner, log


def test_compat_matrix_runs_every_engine_on_items_without_provenance(tmp_path):
    """package/compat_matrix.sh (regression of bca8ca2: every row FAILED) on its kind of default items, a smoke copy
    outside the MSV root that still holds an item the filter dropped: the real runners (argument parsing and the
    eval.msv read, with the model libraries missing) and the real scorer run for every environment row, each with
    --non-selection compat, and every row reports a parse rate. Nothing GPU-side runs: uv is replaced by a recorder."""
    items = _write(tmp_path / "smoke" / "items.jsonl", ITEMS)
    env, runner, log = _compat_env(tmp_path)
    script = str(REPO / "package" / "compat_matrix.sh")
    res = subprocess.run(["bash", script, str(tmp_path / "model"), "0", str(items)], env=env, capture_output=True,
                         text=True, timeout=900)
    assert res.returncode == 0, res.stdout + res.stderr
    rows = [ln for ln in res.stdout.splitlines() if " rc=" in ln]
    assert len(rows) == 7 and all("rc=0" in ln and "parse=1.000" in ln for ln in rows), res.stdout
    calls = log.read_text().splitlines()
    runs = [c for c in calls if "-m eval.harness_replica.run_" in c]
    scores = [c for c in calls if "-m eval.harness_replica.score" in c]
    assert len(runs) == 7 and len(scores) == 7 and sum("run_hf " in c for c in runs) == 3
    assert all("--non-selection compat" in c for c in runs + scores)
    assert calls[0].endswith(f"-m eval.msv resolve --non-selection compat {items}")      # checked once, first
    assert not any(" python3 " in f" {c} " for c in calls)
    for tag in ("train_H", "compat-vllm030_V_gdnauto"):
        assert _ids(tmp_path / "out" / f"preds_{tag}.jsonl") == ["c1", "c2"]
    # the harness exercises the real gate: without the flag the same runner refuses the items
    r = subprocess.run([sys.executable, str(runner), "-m", "eval.harness_replica.run_vllm", "--model", "x", "--items",
                        str(items), "--out", str(tmp_path / "x.jsonl")], cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 3 and "without provenance" in r.stderr
    # a raw MSV name without its filtered copy (never on disk: only stat calls touch the real root) stops the script
    # before any environment runs
    log.unlink()
    raw = str(M.MSV_ROOT / "x_no_such_set" / "items.jsonl")
    res = subprocess.run(["bash", script, str(tmp_path / "model"), "0", raw], env=env, capture_output=True, text=True,
                         timeout=300)
    assert res.returncode == 1 and "REFUSED" in res.stdout and "without its filtered file" in res.stderr
    assert [c for c in log.read_text().splitlines() if "eval.msv resolve" not in c] == []


SIGNAL = re.compile(r"""add_argument\(["']--(items|p1|p2|meta-items|msv)["']|/home/prachh/work/mmbu/msv\b""")


def test_every_msv_item_reader_goes_through_eval_msv_or_is_a_listed_direct_reader():
    """A module that takes an item file (--items, --p1, --p2, --meta-items, --msv) or names the MSV root either reads
    through eval.msv or is one of the listed direct readers (which score nothing) or writers; the module docstring
    says what each direct reader reads and why that is not selection."""
    found = {}
    for top in ("eval", "package", "train", "tools", "data_engine"):
        for p in sorted((REPO / top).rglob("*")):
            if p.suffix in (".py", ".sh") and p.is_file():
                text = p.read_text(errors="replace")
                if SIGNAL.search(text):
                    found[p.relative_to(REPO).as_posix()] = "eval.msv" in text
    direct = {rel for rel, through in found.items() if not through}
    assert direct == set(M.DIRECT_READERS) | set(M.WRITERS), direct
    for rel in M.DIRECT_READERS:
        assert f"  - {rel} `" in M.__doc__, rel
    assert "compat_driver.py" in M.__doc__ and "data_engine/msv/build_msv.py writes" in M.__doc__
    assert {"eval/harness_replica/score.py", "eval/strict_rescore.py", "package/dry_run.py"} <= {
        rel for rel, through in found.items() if through}


def test_module_entry_point():
    """python -m eval.msv resolve (the shell scripts' check) exits 1 on a refusal (a path under the real MSV root that
    never exists: only stat calls touch it)."""
    missing = str(M.MSV_ROOT / "x_no_such_set" / "items.jsonl")
    r = subprocess.run([sys.executable, "-m", "eval.msv", "resolve", missing], cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 1 and "REFUSED" in r.stderr and "without its filtered file" in r.stderr


# --- mutation check ---------------------------------------------------------------------------------------------------
def _scenario_failures(mod, tmp: Path, reg: Path) -> list[str]:
    """Run the closure, sibling, compare-and-swap, derived-set and provenance scenario against an eval.msv module;
    return the names of the checks it fails."""
    mod.REGISTRY = reg
    r = tmp / "msv"
    _closure_root(r)
    _sibling_root(r)
    mod.MSV_ROOT = r
    copy = _write(tmp / "copy" / "items.jsonl", ITEMS)
    _write(r / "old" / "items.jsonl", ITEMS)                              # a set without a filtered file
    meta_f2, other_f2 = r / "v1cu" / "metadata_items_f2.jsonl", r / "other" / "items_f2.jsonl"
    kept = [ln for ln in meta_f2.read_text(encoding="utf-8").splitlines(keepends=True) if '"m2"' not in ln]
    failed: list[str] = []

    def run(checks: dict) -> None:
        for name, check in checks.items():
            try:
                ok = check()
            except Exception:                                              # noqa: BLE001
                ok = False
            if not ok:
                failed.append(name)

    before = {p: _sha(p) for p in r.rglob("*.jsonl")}
    run({
        "refuses the cross-file leak": lambda: mod.decide(meta_f2).read is None,
        "refuses the raw name of a leaky file": lambda: mod.decide(r / "v1cu" / "metadata_items.jsonl").read is None,
        "refuses the cross-set leak": lambda: mod.decide(other_f2).read is None,
        "refuses the sibling leak": lambda: mod.decide(r / "sib" / "metadata_items_f2.jsonl").read is None,
        "reads the clean file": lambda: mod.decide(r / "v1cu" / "items_f2.jsonl").read == r / "v1cu" / "items_f2.jsonl",
        "refuses a copy without provenance": lambda: mod.decide(copy).read is None,
        "reads the copy for a smoke run": lambda: mod.decide(copy, non_selection="smoke").read == copy,
        "the flag never opens a raw MSV file": lambda: mod.decide(r / "old" / "items.jsonl",
                                                                  non_selection="smoke").read is None,
        "the proof sees every leak": lambda: mod.leaks(r)["leak_rows"] == 9 == _independent_leaks(r, reg),
        "both kinds of pair are read (root-level set included)": lambda: mod.leaks(r)["dropped_groups"] == 7,
        "a dry run writes nothing": lambda: (mod.close(r, dry_run=True)["files_changed"] == 6
                                             and {p: _sha(p) for p in r.rglob("*.jsonl")} == before),
    })
    # a write landing while close parses the bytes it read: never lost
    original, state, real_parse = meta_f2.read_bytes(), {"done": False}, mod._parse

    def parse(data):
        if data == original and not state["done"]:
            state["done"] = True
            _concurrent_write(r, meta_f2)
        return real_parse(data)
    mod._parse = parse
    try:
        mod.close(r)
    except Exception:                                                      # noqa: BLE001
        pass
    mod._parse = real_parse
    run({"close never loses a concurrent write": lambda: state["done"] and "m9" in _ids(meta_f2)})
    for p in (r / "v1cu" / "metadata_items.jsonl", meta_f2):              # take the concurrent write back out
        p.write_text("".join(ln for ln in p.read_text(encoding="utf-8").splitlines(keepends=True) if '"m9"' not in ln),
                     encoding="utf-8")
    try:
        mod.close(r)
    except Exception:                                                      # noqa: BLE001
        failed.append("close runs")
    run({
        "no leak after close": lambda: _independent_leaks(r, reg) == 0,
        "cross-file group dropped": lambda: _ids(meta_f2) == ["m1", "m3"],
        "cross-set group dropped": lambda: _ids(other_f2) == ["o3", "o4"],
        "partial drop keeps its group": lambda: _ids(r / "v1cu" / "items_f2.jsonl") == ["i1", "i3"],
        "siblings of the source dropped, other sources kept": lambda: all(_ids(r / f) == v
                                                                          for f, v in SIBLINGS_AFTER.items()),
        "kept lines byte for byte": lambda: meta_f2.read_text(encoding="utf-8").splitlines(keepends=True) == kept,
        "reads the closed file": lambda: mod.decide(meta_f2).read == meta_f2,
        "the proof holds after close": lambda: mod.leaks(r)["ok"],
    })
    # a re-filtered file drops case g3: the next read sees it at once (no stale closure)
    _put(r, {"other/items_f2.jsonl": [_row("o4", "g4", task=CLS)]})
    run({"a new drop is seen at once": lambda: mod.decide(r / "v1cu" / "items_f2.jsonl").read is None})
    _put(r, {"other/items_f2.jsonl": [_row("o3", "g3", task=DET), _row("o4", "g4", task=CLS)]})
    # a derived set under the root: its rows are scored as they are, so the proof and the read check them
    d = r / "devsize" / "x_299"
    _write(d / "items.jsonl", [_row("i1@px299", "g1", task=CLS), _row("i2@px299", "g2", task=CLS)])
    (d / "msv_source.json").write_text(json.dumps({"files": {"items.jsonl": {
        "source": str(r / "v1cu" / "items_f2.jsonl"), "source_sha256": _sha(r / "v1cu" / "items_f2.jsonl"),
        "builder": "test"}}}))
    run({"the proof counts a leaking derived set": lambda: (not mod.leaks(r)["ok"]
                                                            and mod.leaks(r)["leak_rows"] == 1),
         "a derived set's own rows are checked": lambda: mod.decide(d / "items.jsonl").read is None})
    (d / "items.jsonl").unlink()
    _put(r, {"other/items.jsonl": [_row("o1", "g2", task=CLS), _row("o3", "g3", task=DET), _row("o4", "g4", task=CLS),
                                   _row("u1", "g1", "nobody")],
             "other/items_f2.jsonl": [_row("o3", "g3", task=DET), _row("o4", "g4", task=CLS),
                                      _row("u1", "g1", "nobody")]})
    run({"the proof fails for a dataset the registry lacks": lambda: not mod.leaks(r)["ok"]})
    return failed


MUTANTS = {   # name: (code in eval/msv/__init__.py, its mutation)
    "closure limited to the file's own pair (msv_filter.py's behaviour)":
        ("    return set(cl.dropped)\n",
         "    return {cl.sources.identity(*k) for pr in cl.pairs if pr.filtered.resolve() == Path(path).resolve()\n"
         "            for k in pair_dropped(pr)}\n"),
    "closure limited to the file's own set":
        ("    return set(cl.dropped)\n",
         "    return {k for k, s in cl.dropped.items() if set_of(path, cl.root) in s}\n"),
    "read-time closure check skipped":
        ("    held = held_dropped(f, root)\n    if held:\n        return Decision(kind, None, _closure_refusal",
         "    held = []\n    if held:\n        return Decision(kind, None, _closure_refusal"),
    "a raw name read without the closure check":
        ("        if f.is_file():\n            return _read_filtered(f, \"raw\", root)\n",
         "        if f.is_file():\n            return Decision(\"raw\", f)\n"),
    "a partial drop counted as a group drop":
        ("    return ({group_key(row) for _, row in read(pair.raw)}\n"
         "            - {group_key(row) for _, row in read(pair.filtered)})",
         "    kept = {row.get('id') for _, row in read(pair.filtered)}\n"
         "    return {group_key(row) for _, row in read(pair.raw) if row.get('id') not in kept}"),
    "dropped groups computed the wrong way round":
        ("    return ({group_key(row) for _, row in read(pair.raw)}\n"
         "            - {group_key(row) for _, row in read(pair.filtered)})",
         "    return ({group_key(row) for _, row in read(pair.filtered)}\n"
         "            - {group_key(row) for _, row in read(pair.raw)})"),
    "the group key includes the task (verifier mutant, bca8ca2)":
        ('    return (row.get("dataset_id"), row.get("group"))\n',
         '    return (row.get("dataset_id"), row.get("group"), row.get("task"))\n'),
    "the source identity includes the task":
        ('        return self.sources.identity(row.get("dataset_id"), row.get("group"))\n',
         '        return self.sources.identity(row.get("dataset_id"), row.get("group")) + (row.get("task"),)\n'),
    "the source identity is the per-dataset key (siblings not followed)":
        ("        return (self.namespace.get(dataset_id, dataset_id), group)\n",
         "        return (dataset_id, group)\n"),
    "the source identity is the group string alone":
        ("        return (self.namespace.get(dataset_id, dataset_id), group)\n",
         "        return (None, group)\n"),
    "holdout_from scans not followed":
        ("            if other is not None and group in other[1] and _hops < 8:\n",
         "            if False:\n"),
    "source-prefixed groups not followed":
        ("            for ns in self.prefixed.get(dataset_id, ()):\n",
         "            for ns in ():\n"),
    "root-level sets are not pairs":
        ("        if f in have:\n            out.append(Pair(",
         "        if f in have and p.parent != r:\n            out.append(Pair("),
    "the closure cache never invalidated":
        ("    if hit is None or hit[0] != fp or hit[1].sources is not src:\n",
         "    if hit is None:\n"),
    "leaks() ignores derived sets (verifier mutant, bca8ca2)":
        ("        entry = provenance(p)\n        if entry is not None:\n",
         "        entry = None\n        if entry is not None:\n"),
    "a derived set's own rows unchecked":
        ("    own = held_dropped(path, root)\n", "    own = []\n"),
    "an item file without provenance read as it is":
        ('    return Decision("unrecorded", None, (', '    return Decision("unrecorded", p, ('),
    "the flag opens a raw MSV file":
        ("    inside = under_root(p, root)\n",
         "    inside = under_root(p, root)\n"
         "    if non_selection is not None and not is_filtered(p):\n"
         "        return Decision(\"unrecorded\", p, \"flag\")\n"),
    "a dataset the registry lacks passes the proof":
        ('        "ok": total == 0 and not problems and not unknown and not src.problems,\n',
         '        "ok": total == 0 and not problems,\n'),
    "close re-serializes the kept rows":
        ("        keep = [t for t, _, k in lines if k not in keys]",
         "        keep = [(json.dumps(row) + '\\n').encode() for _, row, k in lines if k not in keys]"),
    "close writes during a dry run":
        ("        if gone and not dry_run:\n", "        if gone:\n"),
    "close hashes the file after parsing it (the race of bca8ca2)":
        ("        before = hashlib.sha256(snap[f]).hexdigest()\n", "        before = sha256(f)\n"),
    "close without the compare-and-swap check":
        ("            if now != before:", "            if False:"),
}


def _variant(source: str, monkeypatch, name: str):
    mod = types.ModuleType(name)
    mod.__file__ = str(REPO / "eval" / "msv" / "__init__.py")
    monkeypatch.setitem(sys.modules, name, mod)                       # dataclasses look their module up
    exec(compile(source, mod.__file__, "exec"), mod.__dict__)
    return mod


def test_the_scenario_passes_on_eval_msv(tmp_path, monkeypatch, registry):
    src = (REPO / "eval" / "msv" / "__init__.py").read_text()
    assert _scenario_failures(_variant(src, monkeypatch, "msv_unmutated"), tmp_path, registry) == []


@pytest.mark.parametrize("name", list(MUTANTS))
def test_every_mutant_is_killed(name, tmp_path, monkeypatch, registry):
    """Mutation check: each mutation of eval/msv/__init__.py (applied in memory to a copy) must fail the scenario."""
    src = (REPO / "eval" / "msv" / "__init__.py").read_text()
    old, new = MUTANTS[name]
    assert src.count(old) == 1, f"mutation target not found once: {old!r}"
    failed = _scenario_failures(_variant(src.replace(old, new), monkeypatch, "msv_mutant"), tmp_path, registry)
    assert failed, f"mutant survived: {name}"
