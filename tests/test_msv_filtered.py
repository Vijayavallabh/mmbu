"""MSV selection hygiene (eval.msv; docs/compliance.md sections 1 and 4): every MSV scorer, runner and report reads an
MSV set only as its filtered file (<stem>_f2.jsonl, made by msv_filter.py against the reference hash sets) or as a set
derived from one, and refuses a set without it; a group (patient or case) dropped from one filtered file is dropped
from every filtered file (group closure), and an item file without provenance is read only for a declared
non-selection use. Everything lives under tmp_path; the MSV root is pointed there where a test needs 'under the root'
behaviour. No GPU: the runners' model loaders are replaced and must never be reached. The mutation check at the end
runs the closure scenario against mutated copies of eval/msv/__init__.py (in memory) and requires each to fail."""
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

import eval.msv as M
from data_engine.guard import ComplianceError

REPO = Path(__file__).resolve().parents[1]
ITEMS = [{"id": "c1", "dataset_id": "toy", "group": "g1", "task": "classification | toy", "answer": "PDR",
          "synonyms": [], "options": ["A) PDR", "B) NPDR"], "question": "Which grade?", "image": "/nonexistent/1.png"},
         {"id": "c2", "dataset_id": "toy", "group": "g2", "task": "classification | toy", "answer": "NPDR",
          "synonyms": [], "options": ["A) PDR", "B) NPDR"], "question": "Which grade?", "image": "/nonexistent/2.png"}]
META = [{"id": "m1", "dataset_id": "toy", "group": "g1", "image": "/nonexistent/1.png", "question": "q",
         "metadata_gt": {"modality": "mri"}},
        {"id": "m2", "dataset_id": "toy", "group": "g2", "image": "/nonexistent/2.png", "question": "q",
         "metadata_gt": {"modality": "ct"}}]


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


def _closure_root(r: Path) -> None:
    """Two sets as msv_filter.py leaves them. In 'v1cu' an image of case g2 matched in items.jsonl, so items_f2 dropped
    g2's rows, but metadata_items_f2 (filtered on its own: other images) kept m2 (a cross-file leak). Case g3 lost one
    row for an unreadable image (i3b): a partial drop, not a group drop. 'other' holds case g2 of the same dataset in
    its own filtered file (a cross-set leak); 'new_v5' is a set in the root itself."""
    rows = {"v1cu/items.jsonl": [_row("i1", "g1"), _row("i2", "g2"), _row("i3", "g3"), _row("i3b", "g3")],
            "v1cu/items_f2.jsonl": [_row("i1", "g1"), _row("i3", "g3")],
            "v1cu/metadata_items.jsonl": [_row("m1", "g1"), _row("m2", "g2"), _row("m3", "g3")],
            "v1cu/metadata_items_f2.jsonl": [_row("m1", "g1"), _row("m2", "g2"), _row("m3", "g3")],
            "other/items.jsonl": [_row("o1", "g2"), _row("o4", "g4")],
            "other/items_f2.jsonl": [_row("o1", "g2"), _row("o4", "g4")],
            "new_v5.jsonl": [_row("n1", "g7", "toy2"), _row("n2", "g8", "toy2")],
            "new_v5_f2.jsonl": [_row("n1", "g7", "toy2")]}
    for rel, rs in rows.items():
        (r / rel).parent.mkdir(parents=True, exist_ok=True)
        (r / rel).write_text("".join(_line(x) for x in rs), encoding="utf-8")


def _independent_leaks(r: Path) -> int:
    """Rows of every *_f2.jsonl under r whose (dataset_id, group) some <stem>.jsonl lost entirely in its
    <stem>_f2.jsonl: computed here from the files alone, without eval.msv."""
    def keys(p):
        return {(x["dataset_id"], x["group"]) for x in map(json.loads, p.read_text().splitlines()) if x}
    dropped = set()
    for f in r.rglob("*_f2.jsonl"):
        raw = f.with_name(f.name[: -len("_f2.jsonl")] + ".jsonl")
        if raw.is_file():
            dropped |= keys(raw) - keys(f)
    return sum(1 for f in r.rglob("*_f2.jsonl") for x in map(json.loads, f.read_text().splitlines())
               if (x["dataset_id"], x["group"]) in dropped)


def test_a_group_dropped_in_one_file_is_dropped_from_every_filtered_file(tmp_path, monkeypatch, capsys):
    r = tmp_path / "msv"
    _closure_root(r)
    monkeypatch.setattr(M, "MSV_ROOT", r)
    meta_f2, other_f2 = r / "v1cu" / "metadata_items_f2.jsonl", r / "other" / "items_f2.jsonl"
    os.chmod(meta_f2, 0o640)
    raw_sha = {p: _sha(p) for p in r.rglob("*.jsonl") if not p.name.endswith("_f2.jsonl")}
    # before: the leaky files are refused, with the reason
    with pytest.raises(M.UnfilteredMSVError, match=r"holds 1 rows of 1 groups \{'toy': 1\}.*set\(s\) v1cu.*close"):
        M.resolve(r / "v1cu" / "metadata_items.jsonl")                              # raw name -> the leaky copy
    assert M.decide(other_f2).code == "closure"                                       # cross-set
    assert M.resolve(r / "v1cu" / "items_f2.jsonl") == r / "v1cu" / "items_f2.jsonl"  # g3's partial drop is no leak
    assert {x["file"]: x["refused_code"] for x in M.inventory(r) if x["scorers_read"] is None} == {
        "v1cu/metadata_items.jsonl": "closure", "v1cu/metadata_items_f2.jsonl": "closure",
        "other/items.jsonl": "closure", "other/items_f2.jsonl": "closure"}
    rep = M.leaks(r)
    assert not rep["ok"] and rep["leak_rows"] == 2 == _independent_leaks(r)
    assert (rep["cross_file_leak_rows"], rep["cross_set_leak_rows"]) == (1, 1)
    assert rep["dropped_groups"] == 2 and rep["dropped_by_set"] == {"v1cu": 1, "new_v5": 1}
    sp = rep["spans"]
    assert sp["groups_in_several_sets"] == 1 and sp["dropped_groups_in_other_sets_scored_files"] == 1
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
    assert (files["other/items_f2.jsonl"]["rows_after"], files["other/items_f2.jsonl"]["removed_cross_set"]) == (1, 1)
    assert not files["v1cu/items_f2.jsonl"]["written"] and not files["new_v5_f2.jsonl"]["removed"]
    assert (rep["rows_before"], rep["rows_after"], rep["leaks_after"], rep["leaks_ok"]) == (8, 6, 0, True)
    assert meta_f2.read_text(encoding="utf-8").splitlines(keepends=True) == kept_lines
    assert _ids(meta_f2) == ["m1", "m3"] and _ids(other_f2) == ["o4"] and _ids(r / "v1cu" / "items_f2.jsonl") == [
        "i1", "i3"]
    assert (os.stat(meta_f2).st_mode & 0o777) == 0o640 and not list(r.rglob("*.tmp"))
    assert {p: _sha(p) for p in raw_sha} == raw_sha
    assert _independent_leaks(r) == 0 and M.leaks(r)["ok"]
    assert M.resolve(r / "v1cu" / "metadata_items.jsonl") == meta_f2 and M.resolve(other_f2) == other_f2
    # idempotent
    after = {p: _sha(p) for p in r.rglob("*.jsonl")}
    assert M.close(r)["files_changed"] == 0 and {p: _sha(p) for p in r.rglob("*.jsonl")} == after
    out = M.format_close(rep)
    assert "v1cu/metadata_items_f2.jsonl" in out and "-1 (1 / 0) {'toy': 1}" in out and "-1 (0 / 1)" in out


def test_close_refuses_inconsistent_pairs(tmp_path, monkeypatch):
    """A filtered file holding a row its raw file lacks means the raw file changed after filtering: the groups read off
    the pair are not the filter's, so close refuses and writes nothing."""
    r = tmp_path / "msv"
    _closure_root(r)
    monkeypatch.setattr(M, "MSV_ROOT", r)
    _write(r / "other" / "items.jsonl", [_row("o4", "g4")])                             # o1 now only in the f2 file
    before = {p: _sha(p) for p in r.rglob("*.jsonl")}
    with pytest.raises(M.UnfilteredMSVError, match="inconsistent raw/filtered pairs"):
        M.close(r)
    assert {p: _sha(p) for p in r.rglob("*.jsonl")} == before
    rep = M.leaks(r)
    assert not rep["ok"] and rep["inconsistent_pairs"][0]["rows_not_in_raw"] == 1


def test_close_never_undoes_a_write_made_while_it_runs(tmp_path, monkeypatch):
    """A filtered file rewritten after close read it (a filter run writing at the same time) is not replaced."""
    r = tmp_path / "msv"
    _closure_root(r)
    meta_f2 = r / "v1cu" / "metadata_items_f2.jsonl"
    real = M.shutil.copymode

    def copymode_then_concurrent_write(src, dst):           # runs between close's read and its replace
        if Path(src) == meta_f2:
            for p in (r / "v1cu" / "metadata_items.jsonl", meta_f2):     # as a filter run would: raw and filtered
                with open(p, "a", encoding="utf-8") as f:
                    f.write(_line(_row("m9", "g9")))
        real(src, dst)
    monkeypatch.setattr(M.shutil, "copymode", copymode_then_concurrent_write)
    with pytest.raises(M.UnfilteredMSVError, match="changed while close was running"):
        M.close(r)
    assert _ids(meta_f2) == ["m1", "m2", "m3", "m9"] and not list(r.rglob("*.tmp"))   # the write survives
    monkeypatch.setattr(M.shutil, "copymode", real)
    assert M.close(r)["leaks_ok"] and _ids(meta_f2) == ["m1", "m3", "m9"]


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
    # another file of the set drops case g1 (re-filtered): the unchanged source now holds a dropped group
    _write(r / "v1cu" / "metadata_items_f2.jsonl", [_row("m3", "g3")])
    with pytest.raises(M.UnfilteredMSVError, match="built from a filtered file that holds groups dropped elsewhere"):
        M.resolve(probe / "items_both.jsonl")
    M.close(r)                                                                            # the source changes
    with pytest.raises(M.UnfilteredMSVError, match="changed after the set was built"):
        M.resolve(probe / "items_both.jsonl")
    M.write_provenance(probe, {"items_both.jsonl": src}, "test")                        # re-recorded, rows kept
    with pytest.raises(M.UnfilteredMSVError, match="holds 1 rows of groups that the closure drops"):
        M.resolve(probe / "items_both.jsonl")
    _write(probe / "items_both.jsonl", [_row("i3", "g3")])                               # rebuilt
    assert M.resolve(probe / "items_both.jsonl") == probe / "items_both.jsonl"


def test_leaks_and_close_command_lines(tmp_path, monkeypatch, capsys):
    r = tmp_path / "msv"
    _closure_root(r)
    out = tmp_path / "leaks.json"
    assert M.main(["leaks", "--root", str(r), "--json", str(out)]) == 1
    text = capsys.readouterr().out
    assert "MSV-LEAKS-FOUND" in text and "cross-file 1, cross-set 1" in text
    assert json.loads(out.read_text())["leak_rows"] == 2
    before = {p: _sha(p) for p in r.rglob("*.jsonl")}
    assert M.main(["close", "--root", str(r), "--dry-run"]) == 0
    assert "2 to change; rows 8 -> 6" in capsys.readouterr().out and {p: _sha(p) for p in r.rglob("*.jsonl")} == before
    assert M.main(["close", "--root", str(r), "--json", str(tmp_path / "close.json")]) == 0
    assert "2 changed; rows 8 -> 6" in capsys.readouterr().out
    assert json.loads((tmp_path / "close.json").read_text())["leaks_ok"] is True
    assert M.main(["leaks", "--root", str(r)]) == 0 and "MSV-LEAKS-OK" in capsys.readouterr().out
    rc = subprocess.run([sys.executable, "-m", "eval.msv", "leaks", "--root", str(r)], cwd=REPO, capture_output=True,
                        text=True)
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
    assert subprocess.run(["bash", "-n", str(REPO / "package" / "compat_official.sh")]).returncode == 0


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
def _scenario_failures(mod, tmp: Path) -> list[str]:
    """Run the closure and provenance scenario against an eval.msv module; return the names of the checks it fails."""
    r = tmp / "msv"
    _closure_root(r)
    mod.MSV_ROOT = r
    copy = _write(tmp / "copy" / "items.jsonl", ITEMS)
    meta_f2, other_f2 = r / "v1cu" / "metadata_items_f2.jsonl", r / "other" / "items_f2.jsonl"
    kept = [ln for ln in meta_f2.read_text(encoding="utf-8").splitlines(keepends=True) if '"m2"' not in ln]
    checks = {
        "refuses the cross-file leak": lambda: mod.decide(meta_f2).read is None,
        "refuses the cross-set leak": lambda: mod.decide(other_f2).read is None,
        "reads the clean file": lambda: mod.decide(r / "v1cu" / "items_f2.jsonl").read == r / "v1cu" / "items_f2.jsonl",
        "refuses a copy without provenance": lambda: mod.decide(copy).read is None,
        "reads the copy for a smoke run": lambda: mod.decide(copy, non_selection="smoke").read == copy,
    }
    failed = []
    for name, check in checks.items():
        try:
            ok = check()
        except Exception:
            ok = False
        if not ok:
            failed.append(name)
    try:
        mod.close(r)
    except Exception:
        failed.append("close runs")
    after = {
        "no leak after close": lambda: _independent_leaks(r) == 0,
        "cross-file group dropped": lambda: _ids(meta_f2) == ["m1", "m3"],
        "cross-set group dropped": lambda: _ids(other_f2) == ["o4"],
        "partial drop keeps its group": lambda: _ids(r / "v1cu" / "items_f2.jsonl") == ["i1", "i3"],
        "kept lines byte for byte": lambda: meta_f2.read_text(encoding="utf-8").splitlines(keepends=True) == kept,
        "reads the closed file": lambda: mod.decide(meta_f2).read == meta_f2,
    }
    for name, check in after.items():
        try:
            ok = check()
        except Exception:
            ok = False
        if not ok:
            failed.append(name)
    return failed


MUTANTS = {   # name: (code in eval/msv/__init__.py, its mutation)
    "closure limited to the file's own pair (msv_filter.py's behaviour)":
        ("    return set(cl.dropped)\n",
         "    return {k for pr in cl.pairs if pr.filtered.resolve() == Path(path).resolve()\n"
         "            for k in pair_dropped(pr)}\n"),
    "closure limited to the file's own set":
        ("    return set(cl.dropped)\n",
         "    return {k for k, s in cl.dropped.items() if set_of(path, cl.root) in s}\n"),
    "read-time closure check skipped":
        ("    held = held_dropped(f, root)\n    if held:\n        return Decision(kind, None, _closure_refusal",
         "    held = []\n    if held:\n        return Decision(kind, None, _closure_refusal"),
    "a partial drop counted as a group drop":
        ("    return ({group_key(row) for _, row in _lines(pair.raw)}\n"
         "            - {group_key(row) for _, row in _lines(pair.filtered)})",
         "    kept = {row.get('id') for _, row in _lines(pair.filtered)}\n"
         "    return {group_key(row) for _, row in _lines(pair.raw) if row.get('id') not in kept}"),
    "an item file without provenance read as it is":
        ('    return Decision("unrecorded", None, (', '    return Decision("unrecorded", p, ('),
    "close re-serializes the kept rows":
        ("        keep = [t for t, row in lines if group_key(row) not in keys]",
         "        keep = [json.dumps(row) + '\\n' for t, row in lines if group_key(row) not in keys]"),
}


def _variant(source: str, monkeypatch, name: str):
    mod = types.ModuleType(name)
    mod.__file__ = str(REPO / "eval" / "msv" / "__init__.py")
    monkeypatch.setitem(sys.modules, name, mod)                       # dataclasses look their module up
    exec(compile(source, mod.__file__, "exec"), mod.__dict__)
    return mod


def test_the_scenario_passes_on_eval_msv(tmp_path, monkeypatch):
    src = (REPO / "eval" / "msv" / "__init__.py").read_text()
    assert _scenario_failures(_variant(src, monkeypatch, "msv_unmutated"), tmp_path) == []


@pytest.mark.parametrize("name", list(MUTANTS))
def test_every_mutant_is_killed(name, tmp_path, monkeypatch):
    """Mutation check: each mutation of eval/msv/__init__.py (applied in memory to a copy) must fail the scenario."""
    src = (REPO / "eval" / "msv" / "__init__.py").read_text()
    old, new = MUTANTS[name]
    assert src.count(old) == 1, f"mutation target not found once: {old!r}"
    failed = _scenario_failures(_variant(src.replace(old, new), monkeypatch, "msv_mutant"), tmp_path)
    assert failed, f"mutant survived: {name}"
