"""Release-candidate identity check (package/identity_check.py): file/tensor comparison and greedy-run comparison."""
from __future__ import annotations

import json
import shutil
import struct
from pathlib import Path

import numpy as np

from package import identity_check as I


def _write_st(path: Path, tensors: dict):
    dt = {np.dtype("float32"): "F32", np.dtype("float16"): "F16"}
    header, blobs, off = {}, [], 0
    for name, arr in tensors.items():
        b = arr.tobytes()
        header[name] = {"dtype": dt[arr.dtype], "shape": list(arr.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    raw = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        for b in blobs:
            f.write(b)


def _folder(d: Path) -> Path:
    d.mkdir(parents=True)
    _write_st(d / "model-00001-of-00002.safetensors", {"a.weight": np.arange(6, dtype=np.float16).reshape(2, 3),
                                                       "layers.0.linear_attn.A_log": np.array([0.5, -1.0], np.float32)})
    _write_st(d / "model-00002-of-00002.safetensors", {"lm_head.weight": np.ones((2, 3), np.float16)})
    (d / "config.json").write_text(json.dumps({"tie_word_embeddings": False}, indent=2))
    (d / "generation_config.json").write_text(json.dumps({"bos_token_id": 1, "eos_token_id": [2, 1], "pad_token_id": 1}))
    (d / "tokenizer.json").write_text("{}")
    (d / "chat_template.jinja").write_text("{{ messages }}")
    return d


def test_byte_identical_copy_passes_and_reformatted_json_is_accepted(tmp_path):
    exp = _folder(tmp_path / "export")
    sub = tmp_path / "sub"
    shutil.copytree(exp, sub)
    g = json.loads((sub / "generation_config.json").read_text())
    (sub / "generation_config.json").write_text(json.dumps(g, indent=2) + "\n")      # the builder's rewrite
    (sub / "mmbu_eval.yaml").write_text("track: 2\n")                                 # submission-only files are ignored
    r = I.compare_files(exp, sub)
    assert r["ok"] and r["weights_byte_identical"] and "tensors" not in r
    assert r["files"]["generation_config.json"] == "same JSON content (formatting differs)"
    assert r["files"]["config.json"] == "byte-identical"
    r = I.compare_files(exp, sub, tensors=True)
    assert r["ok"] and r["tensors"]["identical"] == 3 and not r["tensors"]["different"]


def test_changed_tensor_and_changed_file_are_reported(tmp_path):
    exp = _folder(tmp_path / "export")
    sub = tmp_path / "sub"
    shutil.copytree(exp, sub)
    _write_st(sub / "model-00002-of-00002.safetensors", {"lm_head.weight": np.full((2, 3), 2, np.float16)})
    (sub / "chat_template.jinja").write_text("{{ other }}")
    r = I.compare_files(exp, sub)
    assert not r["ok"] and not r["weights_ok"] and not r["files_ok"]
    assert not r["shards"]["model-00002-of-00002.safetensors"]["identical"]
    assert r["shards"]["model-00001-of-00002.safetensors"]["identical"]
    assert [d["name"] for d in r["tensors"]["different"]] == ["lm_head.weight"]
    assert r["files"]["chat_template.jinja"] == "different"


def test_resharded_but_identical_tensors_pass(tmp_path):
    exp = _folder(tmp_path / "export")
    sub = tmp_path / "sub"
    sub.mkdir()
    for n in ("config.json", "generation_config.json", "tokenizer.json", "chat_template.jinja"):
        shutil.copyfile(exp / n, sub / n)
    _write_st(sub / "model.safetensors", {"a.weight": np.arange(6, dtype=np.float16).reshape(2, 3),
                                          "layers.0.linear_attn.A_log": np.array([0.5, -1.0], np.float32),
                                          "lm_head.weight": np.ones((2, 3), np.float16)})
    r = I.compare_files(exp, sub)
    assert not r["weights_byte_identical"] and r["weights_ok"] and r["ok"]


def test_missing_file_in_submission_fails(tmp_path):
    exp = _folder(tmp_path / "export")
    sub = tmp_path / "sub"
    shutil.copytree(exp, sub)
    (sub / "tokenizer.json").unlink()
    r = I.compare_files(exp, sub)
    assert not r["ok"] and r["files"]["tokenizer.json"] == "only in the export"


def _row(i, p, ids, raw=None, top=None):
    return {"id": i, "pass": p, "raw": raw if raw is not None else " ".join(map(str, ids)), "ids": ids,
            "top": top or [[[t, -0.1], [t + 1, -2.0]] for t in ids], "finish_reason": "stop"}


def test_compare_runs_counts_and_divergence_margins():
    a = [_row("x", 1, [1, 2, 3]), _row("y", 1, [4, 5, 6], top=[[[4, -0.1], [9, -0.2]], [[5, -0.30], [7, -0.31]],
                                                                  [[6, -0.1], [8, -3.0]]]),
         _row("z", 2, [7, 8])]
    b = [_row("x", 1, [1, 2, 3]), _row("y", 1, [4, 7, 6], top=[[[4, -0.1], [9, -0.2]], [[7, -0.29], [5, -0.31]],
                                                                  [[6, -0.1], [8, -3.0]]]),
         _row("z", 2, [7, 8])]
    r = I.compare_runs(a, b)
    assert r["passes"] == {"1": {"compared": 2, "identical_ids": 1, "identical_text": 1},
                           "2": {"compared": 1, "identical_ids": 1, "identical_text": 1}}
    assert r["n_divergences"] == 1 and not r["ok"]
    d = r["divergences"][0]
    assert (d["id"], d["pass"], d["step"], d["a_token"], d["b_token"]) == ("y", 1, 1, 5, 7)
    assert d["a_margin"] == 0.01 and d["b_margin"] == 0.02


def test_compare_runs_same_id_in_both_passes_and_missing_rows():
    a = [_row("x", 1, [1]), _row("x", 2, [2]), _row("w", 2, [3])]
    b = [_row("x", 1, [1]), _row("x", 2, [2])]
    r = I.compare_runs(a, b)
    assert r["passes"]["1"]["identical_ids"] == 1 and r["passes"]["2"]["identical_ids"] == 1
    assert r["missing_in_b"] == ["2:w"] and not r["ok"]
    assert I.compare_runs(a[:2], b)["ok"]


def test_compare_runs_prefix_divergence_is_reported_at_the_shorter_length():
    r = I.compare_runs([_row("x", 1, [1, 2])], [_row("x", 1, [1, 2, 3])])
    d = r["divergences"][0]
    assert d["step"] == 2 and d["a_token"] is None and d["b_token"] == 3


def test_stage_links_each_folder_under_one_path_and_refuses_real_files(tmp_path):
    a, b = _folder(tmp_path / "a"), _folder(tmp_path / "b")
    (b / "mmbu_eval.yaml").write_text("track: 2\n")
    st = tmp_path / "stage"
    p = I.stage(a, st)
    assert p == st / "model" and all(x.is_symlink() for x in p.iterdir())
    assert {x.name for x in p.iterdir()} == {x.name for x in a.iterdir()}
    assert (p / "config.json").resolve() == (a / "config.json").resolve()
    p2 = I.stage(b, st)
    assert p2 == p and (p / "mmbu_eval.yaml").resolve() == (b / "mmbu_eval.yaml").resolve()
    assert (p / "config.json").resolve() == (b / "config.json").resolve()
    (p / "stray.txt").write_text("x")
    import pytest
    with pytest.raises(SystemExit):
        I.stage(a, st)
    assert (p / "stray.txt").exists()


# --- trimmed package against the untrimmed export (--remap, token-id spaces) ------------------------------------------
def _remap(path: Path, keep, source_rows=None) -> Path:
    doc = {"source": "/x/export", "new_vocab_size": len(keep), "keep": keep}
    if source_rows is not None:
        doc["source_rows"] = source_rows
    path.write_text(json.dumps(doc))
    return path


def test_config_vocab_size_reads_text_config_first(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"vocab_size": 9, "text_config": {"vocab_size": 4}}))
    assert I.config_vocab_size(tmp_path) == 4
    (tmp_path / "config.json").write_text(json.dumps({"vocab_size": 9}))
    assert I.config_vocab_size(tmp_path) == 9
    assert I.config_vocab_size(tmp_path / "missing") is None


def test_load_remap_checks_the_model_vocab_size_and_the_source_rows(tmp_path):
    import pytest
    p = _remap(tmp_path / "vocab_remap.json", [0, 1, 3, 5], source_rows=6)
    assert I.load_remap(p, 4) == ([0, 1, 3, 5], 6)
    assert I.load_remap(_remap(tmp_path / "r2.json", [0, 2, 7]), 3) == ([0, 2, 7], 8)    # rows from the ids
    for bad in ((p, 5), (p, None), (_remap(tmp_path / "r3.json", [0, 9], source_rows=6), 2)):
        with pytest.raises(SystemExit):
            I.load_remap(*bad)
    (tmp_path / "r4.json").write_text(json.dumps({"source_rows": 6}))
    with pytest.raises(SystemExit):
        I.load_remap(tmp_path / "r4.json", 4)


def test_to_source_ids_maps_reply_and_top_k():
    keep = [0, 1, 3, 5]
    ids, top = I.to_source_ids([0, 2, 3], [[[0, -0.1], [2, -2.0]], [[2, -0.2]], [[3, -0.3], [1, -1.0]]], keep)
    assert ids == [0, 3, 5] and top == [[[0, -0.1], [3, -2.0]], [[3, -0.2]], [[5, -0.3], [1, -1.0]]]
    assert I.to_source_ids([2], [[[2, -0.1]]], None) == ([2], [[[2, -0.1]]])


def test_run_refuses_a_remap_of_another_trim_before_loading_vllm(tmp_path):
    import pytest
    m = tmp_path / "pkg"
    m.mkdir()
    (m / "config.json").write_text(json.dumps({"text_config": {"vocab_size": 3}}))
    with pytest.raises(SystemExit, match="another trim"):
        I.run(m, tmp_path / "mmbu_eval.yaml", None, None, tmp_path / "out.jsonl", None,
              remap=_remap(tmp_path / "vocab_remap.json", [0, 1, 3, 5], source_rows=6))
    assert not (tmp_path / "out.jsonl").exists()


def _run_files(d: Path, name: str, rows: list[dict], space) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    out = d / f"{name}.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    if space != "no record":
        (d / f"{name}.run.json").write_text(json.dumps({"token_id_space": space}))
    return out


def test_compare_refuses_runs_recorded_in_different_token_id_spaces(tmp_path):
    import pytest
    rows = [_row("x", 1, [1, 2, 3])]
    a = _run_files(tmp_path, "export", rows, 248320)
    b = _run_files(tmp_path, "repo_unmapped", rows, 127961)
    with pytest.raises(SystemExit, match="different vocabularies"):
        I.main(["compare", "--a", str(a), "--b", str(b), "--out", str(tmp_path / "c0.json")])
    assert not (tmp_path / "c0.json").exists()
    b2 = _run_files(tmp_path, "repo_remapped", rows, 248320)
    assert I.main(["compare", "--a", str(a), "--b", str(b2), "--out", str(tmp_path / "c.json")]) == 0
    res = json.loads((tmp_path / "c.json").read_text())
    assert res["ok"] and res["token_id_space"] == {"a": 248320, "b": 248320, "checked": True}
    b3 = _run_files(tmp_path / "old", "repo", rows, "no record")                     # older runs: unchecked
    assert I.main(["compare", "--a", str(a), "--b", str(b3), "--out", str(tmp_path / "c3.json")]) == 0
    assert json.loads((tmp_path / "c3.json").read_text())["token_id_space"] == {"a": 248320, "b": None,
                                                                              "checked": False}
