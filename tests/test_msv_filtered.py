"""MSV selection hygiene (eval.msv; docs/compliance.md section 1): every MSV scorer, runner and report reads an MSV set
only as its filtered file (<stem>_f2.jsonl, made by msv_filter.py against the reference hash sets) or as a set derived
from one, and refuses a set without it. Everything lives under tmp_path; the MSV root is pointed there where a test
needs 'under the root' behaviour. No GPU: the runners' model loaders are replaced and must never be reached."""
from __future__ import annotations

import json
import subprocess
import sys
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


@pytest.fixture
def root(tmp_path, monkeypatch):
    """A synthetic MSV root: 'kept' has a raw file and its filtered copy (c2's group matched a reference set and was
    dropped), 'old' has a raw file only, 'meta' a raw metadata file with its filtered copy."""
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
    smoke = _write(tmp_path / "smoke" / "items.jsonl", ITEMS)          # outside the root: not an MSV set
    assert M.resolve(smoke) == smoke and M.decide(smoke).kind == "other"
    assert [r["id"] for r in M.read_items(root / "kept" / "items.jsonl")] == ["c1"]


def test_derived_sets_need_an_unchanged_filtered_source(root, tmp_path):
    src = root / "kept" / "items_f2.jsonl"
    d = tmp_path / "probe"
    _write(d / "items_both.jsonl", ITEMS[:1])
    assert M.resolve(d / "items_both.jsonl") == d / "items_both.jsonl"                   # no record, outside the root
    with pytest.raises(M.UnfilteredMSVError, match="no msv_source.json record"):
        M.require_derived(d / "items_both.jsonl")
    with pytest.raises(M.UnfilteredMSVError, match="not an existing filtered MSV file"):
        M.write_provenance(d, {"items_both.jsonl": root / "kept" / "items.jsonl"}, "test")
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


def test_cli_resolve_prints_the_filtered_file_or_refuses(root, capsys):
    assert M.main(["resolve", str(root / "kept" / "items.jsonl")]) == 0
    assert capsys.readouterr().out.strip() == str(root / "kept" / "items_f2.jsonl")
    assert M.main(["resolve", str(root / "kept" / "items.jsonl"), str(root / "old" / "items.jsonl")]) == 1
    cap = capsys.readouterr()
    assert cap.out.strip() == str(root / "kept" / "items_f2.jsonl") and "REFUSED" in cap.err


# --- scorers and reports ----------------------------------------------------------------------------------------------
def test_score_pilot_and_metadata_reports_read_only_filtered_items(root, tmp_path, capsys):
    from eval import metadata_eval, pilot_report
    from eval.harness_replica import score as S
    preds = _write(tmp_path / "preds.jsonl", [{"id": "c1", "raw": "<answer>PDR</answer>"},
                                              {"id": "c2", "raw": "<answer>NPDR</answer>"}])
    S.main(["--items", str(root / "kept" / "items.jsonl"), "--preds", str(preds)])
    rep = json.loads(capsys.readouterr().out)
    assert rep["n"] == 1 and rep["not_in_items"] == 1                   # c2 is not in the filtered file: not scored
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
    for rel in ("eval/harness_replica/run_hf.py", "eval/harness_replica/run_hf_official.py"):   # GPU-env modules
        text = (REPO / rel).read_text()
        assert "from eval.msv import read_items" in text and "json.loads(l) for l in open(a." not in text, rel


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


# --- shell entry points -----------------------------------------------------------------------------------------------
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
    assert "from eval.msv import resolve" in comp
    assert 'SETS=${DEVSIZE_SETS:-v1cu_f2}' in (REPO / "eval" / "eval_devsize.sh").read_text()
    for s in ("eval_official.sh", "eval_checkpoint.sh", "robustness.sh", "eval_devsize.sh"):
        assert subprocess.run(["bash", "-n", str(REPO / "eval" / s)], capture_output=True).returncode == 0, s


def test_module_entry_point():
    """python -m eval.msv resolve (the shell scripts' check) exits 1 on a refusal (a path under the real MSV root that
    never exists: only stat calls touch it)."""
    missing = str(M.MSV_ROOT / "x_no_such_set" / "items.jsonl")
    r = subprocess.run([sys.executable, "-m", "eval.msv", "resolve", missing], cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 1 and "REFUSED" in r.stderr and "without its filtered file" in r.stderr
