"""Dev-size MSV gate (eval.devsize): low-resolution item sets built from synthetic MSV items, and their strict scoring.
No GPU, no real MSV or eval files: every set, prediction and judge file lives under tmp_path."""
from __future__ import annotations

import hashlib
import io
import json
import random
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

import data_engine.guard as guard
import eval.rotation_probe as RP
from data_engine.guard import ComplianceError
from eval import devsize as DS
from eval.harness_replica.official_parse import parse_pass1
from eval.harness_replica.official_score import judge_prompt
from eval.harness_replica.prompts import PASS1_ANSWER_KEY

REPO = Path(__file__).resolve().parents[1]
GREY, WHITE = (90, 90, 90), (255, 255, 255)
MODALITY = {"chestx_det": "x-ray", "acdc_structures": "mri", "pannuke_lung": "light microscopy",
            "nct_crc_he_100k": "light microscopy", "figshare_brain_tumor_cheng": "mri"}


def _jpeg(path: Path, size, rect=None, quality=90):
    img = Image.new("RGB", size, GREY)
    if rect:
        x, y, w, h = rect
        ImageDraw.Draw(img).rectangle([x, y, x + w - 1, y + h - 1], fill=WHITE)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="JPEG", quality=quality)


def _item(src: Path, i: int, ds: str, task: str, size, rect=None, **kw) -> dict:
    p = src / "images" / ds / f"{i:02d}.jpg"
    _jpeg(p, size, rect)
    it = {"id": f"{ds}-{i:02d}", "dataset_id": ds, "group": f"case{i % 4}", "msv_split": "id",
          "task": f"{task} | {ds}", "answer": kw.pop("answer", "pneumonia"),
          "options": kw.pop("options", ["A) pneumonia", "B) normal", "C) None of the above"]),
          "question": kw.pop("question", "A frontal chest radiograph. Which finding is shown?"), "image": str(p)}
    it.update(kw)
    return it


def _write_items(path: Path, items: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in items))
    return path


@pytest.fixture
def msv(tmp_path, monkeypatch):
    """Synthetic MSV Pass-1 items: 512 px items of every task kind (one with its box target drawn in white), natively
    small items (256 and 224 px), one just above 299 px, and texts that state a pixel size. Written as a filtered file
    (items_f2.jsonl) under the MSV root (pointed at tmp_path/msv): dev-size sets are built only from filtered MSV files
    (eval.msv)."""
    import eval.msv as MSVF
    src = tmp_path / "msv"
    monkeypatch.setattr(MSVF, "MSV_ROOT", src)
    items = [
        _item(src, 0, "chestx_det", "object detection", (512, 384), rect=(100, 50, 160, 120), answer="", options=[],
              question="Locate the nodule.", gt_boxes=[[100, 50, 160, 120], [300, 200, 40, 30]]),
        _item(src, 1, "chestx_det", "classification", (512, 512), synonyms=["lung infection"]),
        _item(src, 2, "acdc_structures", "fine-grained classification (from detection)", (288, 512),
              answer="left ventricle", options=["A) left ventricle", "B) myocardium", "C) None of the above"]),
        _item(src, 3, "acdc_structures", "fine-grained classification (from segmentation)", (512, 410),
              answer="myocardium",                    # one label per mask item (organizer reply 2026-12-04)
              options=["A) myocardium", "B) right ventricle", "C) left ventricle", "D) None of the above"]),
        _item(src, 4, "pannuke_lung", "classification", (256, 256), answer="neoplastic",
              options=["A) neoplastic", "B) inflammatory", "C) None of the above"],
              question="A 256 x 256 pixel patch of lung tissue. Which cell type is marked?"),
        _item(src, 5, "nct_crc_he_100k", "classification", (224, 224), answer="tumor epithelium",
              options=["A) tumor epithelium", "B) stroma", "C) None of the above"],
              question="A 224 x 224 pixel tile of colorectal tissue. Which tissue class?"),
        _item(src, 6, "figshare_brain_tumor_cheng", "classification", (512, 512), answer="glioma",
              options=["A) glioma", "B) meningioma", "C) None of the above"],
              question="A brain MRI with 512 x 512 pixels. Which tumor type?"),
        _item(src, 7, "chestx_det", "object detection", (300, 200), rect=(10, 20, 30, 40), answer="", options=[],
              question="Locate the effusion.", gt_boxes=[[10, 20, 30, 40]]),
    ]
    return _write_items(src / "items_f2.jsonl", items), items


def _rows(root: Path, name: str, px: int) -> list[dict]:
    with open(DS.set_dir(root, name, px) / "items.jsonl") as f:
        return [json.loads(line) for line in f]


def _snapshot(d: Path) -> dict[str, str]:
    return {p.relative_to(d).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(d.rglob("*")) if p.is_file()}


# --- geometry, ids ----------------------------------------------------------------------------------------------------
def test_capped_size_hits_the_cap_exactly_and_keeps_the_aspect():
    assert DS.capped_size(512, 512, 299) == (299, 299)
    assert DS.capped_size(512, 384, 299) == (299, 224)
    assert DS.capped_size(288, 512, 224) == (126, 224)
    assert DS.capped_size(300, 200, 299) == (299, 199)
    assert DS.capped_size(4000, 3, 299) == (299, 1)
    assert DS.capped_size(299, 120, 299) is None and DS.capped_size(256, 256, 299) is None
    for w in range(300, 1300, 7):
        for h in (1, 17, 299, 512, w):
            nw, nh = DS.capped_size(w, h, 299)
            short = min(w, h) * 299 / max(w, h)                    # the exact short side; stored rounded, at least 1
            assert max(nw, nh) == 299 and (nw >= nh) == (w >= h)
            assert abs(min(nw, nh) - short) <= 0.5 or (min(nw, nh) == 1 and short < 1)


def test_base_id_round_trip():
    assert DS.devsize_id("chestx_det-0a1b", 299) == "chestx_det-0a1b@px299"
    assert DS.base_of("chestx_det-0a1b@px299") == "chestx_det-0a1b"
    assert DS.base_of("chestx_det-0a1b") == "chestx_det-0a1b" and DS.base_of("a@pxb") == "a@pxb"


def test_boxes_are_scaled_exactly_onto_the_resized_pixels(msv, tmp_path):
    f, _ = msv
    DS.build_set(f, "syn", 299, tmp_path / "ds")
    rows = {r["devsize"]["base_id"]: r for r in _rows(tmp_path / "ds", "syn", 299)}
    det = rows["chestx_det-00"]
    assert det["devsize"]["size"] == [299, 224] and det["devsize"]["resized"]
    sx, sy = 299 / 512, 224 / 384
    assert det["devsize"]["scale"] == [sx, sy]
    assert det["gt_boxes"] == [[100 * sx, 50 * sy, 160 * sx, 120 * sy], [300 * sx, 200 * sy, 40 * sx, 30 * sy]]
    # the white rectangle drawn at the first box sits where the scaled box says (half-intensity edges, JPEG ringing)
    with Image.open(det["image"]) as im:
        arr = np.asarray(im.convert("L"), dtype=float)
    ys, xs = np.nonzero(arr > (GREY[0] + WHITE[0]) / 2)
    x, y, w, h = det["gt_boxes"][0]
    assert abs(xs.min() - x) <= 1.5 and abs(ys.min() - y) <= 1.5
    assert abs(xs.max() + 1 - (x + w)) <= 1.5 and abs(ys.max() + 1 - (y + h)) <= 1.5
    odd = rows["chestx_det-07"]                         # 300 x 200 -> 299 x 199: per-axis factors differ
    sx, sy = 299 / 300, 199 / 200
    assert odd["devsize"]["size"] == [299, 199] and odd["devsize"]["scale"] == [sx, sy]
    assert odd["gt_boxes"] == [[10 * sx, 20 * sy, 30 * sx, 40 * sy]]


def test_ids_texts_and_judge_prompts_are_kept(msv, tmp_path):
    f, items = msv
    DS.build_set(f, "syn", 224, tmp_path / "ds")
    rows = _rows(tmp_path / "ds", "syn", 224)
    assert [r["id"] for r in rows] == [it["id"] + "@px224" for it in items]       # input order, suffixed ids
    for it, r in zip(items, rows):
        assert DS.base_of(r["id"]) == it["id"] == r["devsize"]["base_id"]
        assert {k: r.get(k) for k in DS.TEXT_FIELDS} == {k: it.get(k) for k in DS.TEXT_FIELDS}
        assert r["devsize"]["modality"] == MODALITY[it["dataset_id"]] and r["devsize"]["px"] == 224
        assert r["devsize"]["orig_image"] == it["image"]
        p1 = parse_pass1(json.dumps({"final_answer": "some answer", "rationale": "r"}), PASS1_ANSWER_KEY)
        assert judge_prompt(r, p1) == judge_prompt(it, p1)                     # cached verdicts carry over


def test_resized_images_are_quality_75_jpegs(msv, tmp_path):
    f, _ = msv
    ref75, ref90 = io.BytesIO(), io.BytesIO()
    Image.new("RGB", (8, 8)).save(ref75, format="JPEG", quality=75)
    Image.new("RGB", (8, 8)).save(ref90, format="JPEG", quality=90)
    q75, q90 = Image.open(ref75).quantization, Image.open(ref90).quantization
    assert q75 != q90                                                          # the check can tell qualities apart
    for px in (299, 224):
        DS.build_set(f, "syn", px, tmp_path / "ds")
        resized = [r for r in _rows(tmp_path / "ds", "syn", px) if r["devsize"]["resized"]]
        assert resized
        for r in resized:
            with Image.open(r["image"]) as im:
                assert im.format == "JPEG" and im.quantization == q75 and max(im.size) == px
            assert r["devsize"]["jpeg_quality"] == 75 and r["image"].endswith(".jpg")


def test_no_image_above_the_cap_is_left_unchanged(msv, tmp_path):
    f, items = msv
    root = tmp_path / "ds"
    expect = {299: (6, 2), 224: (7, 1)}                 # (resized, kept): 256 and 224 px natives stay at 299 px
    for px in (299, 224):
        man = DS.build_set(f, "syn", px, root)
        assert (man["n_resized"], man["n_kept"]) == expect[px] and man["n_items"] == len(items)
        assert man["longest_side"]["max"] == px and man["orig_longest_side"]["max"] == 512
        for it, r in zip(items, _rows(root, "syn", px)):
            with Image.open(it["image"]) as a, Image.open(r["image"]) as b:
                (w, h), size = a.size, b.size
            assert DS.set_dir(root, "syn", px) in Path(r["image"]).parents            # never the original file
            same = Path(r["image"]).read_bytes() == Path(it["image"]).read_bytes()
            if max(w, h) > px:
                assert r["devsize"]["resized"] and max(size) == px and not same
            else:
                assert not r["devsize"]["resized"] and same and list(size) == [w, h] == r["devsize"]["size"]
                assert r.get("gt_boxes") == it.get("gt_boxes")
        assert DS.verify_set(DS.set_dir(root, "syn", px))["n_problems"] == 0
    # an all-512 px source keeps nothing
    big = [_item(f.parent / "big", i, "chestx_det", "classification", s) for i, s in
           enumerate([(512, 512), (512, 300), (300, 512)])]
    for px in (299, 224):
        man = DS.build_set(_write_items(f.parent / "big" / "items_f2.jsonl", big), "big", px, root)
        assert man["n_kept"] == 0 and man["longest_side"]["min"] == px == man["longest_side"]["max"]
    # a 512 px item put back unchanged (bytes and record) is caught by verify
    d = DS.set_dir(root, "syn", 299)
    rows = _rows(root, "syn", 299)
    victim = next(r for r in rows if r["devsize"]["base_id"] == "chestx_det-01")
    shutil.copyfile(victim["devsize"]["orig_image"], victim["image"])
    victim["devsize"].update(resized=False, size=[512, 512], scale=[1.0, 1.0], jpeg_quality=None,
                             sha256=hashlib.sha256(Path(victim["image"]).read_bytes()).hexdigest())
    _write_items(d / "items.jsonl", rows)
    res = DS.verify_set(d)
    assert any("chestx_det-01" in p and "left unchanged" in p for p in res["problems"])
    assert any("items_sha256" in p for p in res["problems"])


def test_rebuild_is_byte_identical(msv, tmp_path):
    f, items = msv
    root = tmp_path / "ds"
    DS.build_set(f, "syn", 299, root)
    first = _snapshot(DS.set_dir(root, "syn", 299))
    assert len(first) == len(items) + 3                       # images + items.jsonl + manifest + msv_source.json
    with pytest.raises(FileExistsError):
        DS.build_set(f, "syn", 299, root)
    DS.build_set(f, "syn", 299, root, force=True)
    assert _snapshot(DS.set_dir(root, "syn", 299)) == first
    assert sorted(p.name for p in root.iterdir()) == ["syn_299"]               # no temporary or old copies left


def test_texts_stating_a_pixel_size_are_flagged(msv, tmp_path):
    f, _ = msv
    flags = {}
    for px in (299, 224):
        DS.build_set(f, "syn", px, tmp_path / "ds")
        flags[px] = {r["devsize"]["base_id"] for r in _rows(tmp_path / "ds", "syn", px)
                     if r["devsize"]["text_states_size"]}
    assert flags[299] == {"figshare_brain_tumor_cheng-06"}                     # PanNuke and NCT-CRC kept at 299
    assert flags[224] == {"figshare_brain_tumor_cheng-06", "pannuke_lung-04"}  # NCT-CRC is already 224 px
    assert DS.states_other_size("A 256 x 256 pixel patch", (224, 224))
    assert not DS.states_other_size("A 256 x 256 pixel patch", (256, 256))
    assert not DS.states_other_size("Give [x, y, width, height] in pixel coordinates.", (224, 224))


def test_firewall_and_storage_guards(msv, tmp_path, monkeypatch):
    f, _ = msv
    q = tmp_path / "quarantine"                         # a stand-in quarantine: the real one is never even stat'ed
    real = guard.rules()
    monkeypatch.setattr(guard, "rules", lambda: {**real, "quarantined_paths": [str(q)]})
    bad = _write_items(f.parent / "bad_f2.jsonl", [{"id": "x-1", "dataset_id": "x", "group": "g", "msv_split": "id",
                                                 "task": "classification | x", "answer": "a", "options": [],
                                                 "question": "q", "image": f"{q}/images/0.jpg"}])
    with pytest.raises(ComplianceError):
        DS.build_set(bad, "bad", 299, tmp_path / "ds")
    with pytest.raises(ComplianceError):
        DS.build_set(q / "items.jsonl", "bad", 299, tmp_path / "ds")
    assert not (tmp_path / "ds").exists()
    with pytest.raises(ValueError):
        DS.build_set(f, "syn", 299, REPO / "outputs")                          # never inside the repository
    assert not (REPO / "outputs" / "syn_299").exists()


# --- scoring ----------------------------------------------------------------------------------------------------------
def _raw(answer) -> str:
    return json.dumps({"final_answer": answer, "rationale": "r"})


def _preds(path: Path, rows: list[tuple[str, str]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"id": i, "raw": raw, "n_tokens": 5, "truncated": False, "opened_think": False,
                                        "container": "json:final_answer_rationale"}) + "\n" for i, raw in rows))
    return path


def _right(item: dict) -> str:
    return _raw(item["gt_boxes"][0] if item["task"].startswith("object detection") else item["answer"])


def _run_preds(items: list[dict], suffix: str, override: dict[str, str]) -> list[tuple[str, str]]:
    return [(it["id"] + suffix, override.get(it["id"], _right(it))) for it in items]


@pytest.fixture
def built(msv, tmp_path, monkeypatch):
    """Both dev-size sets of the synthetic items, and an empty eval tree that the verdict cache is confined to."""
    f, items = msv
    root, ev = tmp_path / "ds", tmp_path / "eval"
    ev.mkdir()
    monkeypatch.setattr(RP, "EVAL", ev)
    sets = {}
    for px in (299, 224):
        DS.build_set(f, "syn", px, root)
        sets[px] = {r["devsize"]["base_id"]: r for r in _rows(root, "syn", px)}
    return f, items, sets, root, ev


def test_score_size_effect_breakdowns_and_pending_judge_loop(built):
    _, items, sets, root, ev = built
    far = _raw([400, 300, 20, 20])
    _preds(ev / "A" / "devsize" / "syn_orig" / "preds.jsonl", _run_preds(items, "", {}))
    _preds(ev / "A" / "devsize" / "syn_299" / "preds.jsonl",
           [(r["id"], _right(r)) for r in sets[299].values() if r["devsize"]["base_id"] not in
            ("chestx_det-00", "figshare_brain_tumor_cheng-06")]
           + [("chestx_det-00@px299", far), ("figshare_brain_tumor_cheng-06@px299", _raw("a glial tumour"))])
    _preds(ev / "A" / "devsize" / "syn_224" / "preds.jsonl",
           [(r["id"], far if r["task"].startswith("object detection") else _right(r)) for r in sets[224].values()])
    rep = DS.score("A", ["syn"], [299, 224], root=root, eval_root=ev, n_boot=200)
    s = rep["sets"]["syn"]
    a = s["runs"]["A"]
    assert s["n_items"] == 8 and s["missing_predictions"] == [] and a["orig"]["acc"] == 1.0
    c = a["299"]
    assert (c["acc"], c["pending"], c["n_resized"], c["n_kept"], c["parse_fail"]) == (0.75, 1, 6, 2, 0)
    assert rep["pending_judge_prompts"] == 1
    assert c["vs_orig"]["all"]["delta"] == -0.25 and c["vs_orig"]["all"]["n"] == 8
    assert c["vs_orig"]["resized"]["delta"] == round(-2 / 6, 4) and c["vs_orig"]["kept_flips"] == 0
    lo, hi = c["vs_orig"]["all"]["ci95"]
    assert lo <= -0.25 <= hi <= 0
    assert c["by_task"]["object detection"] | {"ci95": None} == {"n": 2, "acc_orig": 1.0, "acc_px": 0.5,
                                                                  "delta": -0.5, "ci95": None, "n_resized": 2}
    assert set(c["by_modality"]) == {"x-ray", "mri", "light microscopy"}
    assert c["by_dataset"]["figshare_brain_tumor_cheng"]["acc_px"] == 0.0
    assert a["224"]["acc"] == 0.75 and a["224"]["vs_orig"]["resized"]["delta"] == round(-2 / 7, 4)
    pending = [json.loads(line) for line in open(ev / "A" / "devsize" / "pending.jsonl")]
    assert len(pending) == 1 and pending[0]["id"].startswith("figshare_brain_tumor_cheng-06@px299#")
    report_txt = (ev / "A" / "devsize" / "report.txt").read_text()
    assert "== syn: 8 items" in report_txt and "object detection" in report_txt
    saved = json.loads((ev / "A" / "devsize" / "report.json").read_text())
    assert saved["sets"]["syn"]["runs"]["A"]["299"]["acc"] == 0.75
    # judge the pending prompt as eval/eval_devsize.sh does: a NEW requests/verdicts pair under devsize/judge/
    j = ev / "A" / "devsize" / "judge"
    j.mkdir()
    shutil.copyfile(ev / "A" / "devsize" / "pending.jsonl", j / "j1_requests.jsonl")
    (j / "j1_verdicts.jsonl").write_text(json.dumps({"id": pending[0]["id"], "verdict": 1}) + "\n")
    rep = DS.score("A", ["syn"], [299, 224], root=root, eval_root=ev, n_boot=200)
    assert rep["pending_judge_prompts"] == 0 and rep["sets"]["syn"]["runs"]["A"]["299"]["acc"] == 0.875
    assert (ev / "A" / "devsize" / "pending.jsonl").read_text() == ""


def test_score_against_another_run_and_interaction(built):
    _, items, sets, root, ev = built
    for run, wrong in (("A", {"chestx_det-00"}), ("B", {"chestx_det-01"})):
        _preds(ev / run / "devsize" / "syn_orig" / "preds.jsonl",
               _run_preds(items, "", {"chestx_det-01": _raw("normal")} if run == "B" else {}))
        _preds(ev / run / "devsize" / "syn_299" / "preds.jsonl",
               [(r["id"], _raw("normal") if r["devsize"]["base_id"] in wrong and not r["task"].startswith("object")
                 else _raw([400, 300, 20, 20]) if r["devsize"]["base_id"] in wrong else _right(r))
                for r in sets[299].values()])
    _preds(ev / "A" / "devsize" / "syn_224" / "preds.jsonl", [(r["id"], _right(r)) for r in sets[224].values()])
    rep = DS.score("A", ["syn"], [299, 224], vs="B", root=root, eval_root=ev, n_boot=200)
    s = rep["sets"]["syn"]
    assert s["missing_predictions"] == ["B 224 px"]
    v = s["vs"]
    assert v["orig"]["all"] | {"ci95": None} == {"n": 8, "acc_vs": 0.875, "acc_run": 1.0, "delta": 0.125, "ci95": None}
    assert v["299"]["all"]["delta"] == 0.0 and v["299"]["all"]["acc_run"] == 0.875
    assert v["interaction_299"]["all"] | {"ci95": None} == {"n": 8, "effect_vs": 0.0, "effect_run": -0.125,
                                                             "delta": -0.125, "ci95": None}
    assert "224" not in v and "interaction_224" not in v
    assert (ev / "A" / "devsize" / "report_vs_B.json").is_file()
    assert "interaction 299 px" in (ev / "A" / "devsize" / "report_vs_B.txt").read_text()


def test_a_runs_own_strict_verdicts_win_over_other_runs(built):
    """Two judge batches can judge one prompt differently; the scored run's own eval_official.sh strict pair decides,
    so original-size accuracy reproduces its strict report. A run without its own verdict gets the pooled one."""
    _, items, sets, root, ev = built
    glioma = items[6]
    prompt = judge_prompt(glioma, parse_pass1(_raw("a glial tumour"), PASS1_ANSWER_KEY))
    for run, verdict in (("A", 1), ("Z", 0)):           # Z sorts after A, so the pooled cache holds Z's 0
        d = ev / run / "strict"
        d.mkdir(parents=True)
        (d / "pending.jsonl").write_text(json.dumps({"id": "q#0", "prompt": prompt}) + "\n")
        (d / "verdicts.jsonl").write_text(json.dumps({"id": "q#0", "verdict": verdict}) + "\n")
    for run in ("A", "B"):
        _preds(ev / run / "devsize" / "syn_orig" / "preds.jsonl",
               _run_preds(items, "", {glioma["id"]: _raw("a glial tumour")}))
        _preds(DS.px_preds(run, "syn", 299, ev), [(r["id"], _right(r)) for r in sets[299].values()])
    acc = {run: DS.score(run, ["syn"], [299], root=root, eval_root=ev, n_boot=50)["sets"]["syn"]["runs"][run]["orig"]
           for run in ("A", "B")}
    assert (acc["A"]["acc"], acc["A"]["pending"]) == (1.0, 0) and (acc["B"]["acc"], acc["B"]["pending"]) == (0.875, 0)


def test_stale_or_incomplete_predictions_are_refused(built):
    _, items, sets, root, ev = built
    p = _preds(ev / "A" / "devsize" / "syn_299" / "preds.jsonl", [(r["id"], _right(r)) for r in sets[299].values()])
    (p.parent / "items.sha256").write_text("0" * 64 + "\n")
    with pytest.raises(SystemExit, match="another version"):
        DS.score("A", ["syn"], [299], root=root, eval_root=ev, n_boot=50)
    (p.parent / "items.sha256").write_text(
        hashlib.sha256((DS.set_dir(root, "syn", 299) / "items.jsonl").read_bytes()).hexdigest() + "\n")
    rep = DS.score("A", ["syn"], [299], root=root, eval_root=ev, n_boot=50)
    assert rep["sets"]["syn"]["runs"]["A"]["299"]["items_check"] == "verified"
    _preds(p, [(r["id"], _right(r)) for r in list(sets[299].values())[:-1]])
    with pytest.raises(SystemExit, match="items without a prediction"):
        DS.score("A", ["syn"], [299], root=root, eval_root=ev, n_boot=50)


def test_plan_lists_missing_jobs_and_reuses_official_predictions(built, monkeypatch):
    f, items, sets, root, ev = built
    jobs = DS.plan("A", ["syn"], [299, 224], root, ev)
    assert jobs == [(str(f), str(ev / "A" / "devsize" / "syn_orig" / "preds.jsonl"))] + [
        (str(DS.set_dir(root, "syn", px) / "items.jsonl"), str(DS.px_preds("A", "syn", px, ev))) for px in (299, 224)]
    monkeypatch.setitem(DS.OFFICIAL_ORIG, "syn", "official_syn")
    _preds(ev / "A" / "official_syn" / "preds.jsonl", _run_preds(items, "", {}))
    _preds(DS.px_preds("A", "syn", 299, ev), [(r["id"], _right(r)) for r in sets[299].values()])
    assert DS.plan("A", ["syn"], [299, 224], root, ev) == [jobs[2]]
    assert DS.orig_preds("A", "syn", ev) == ev / "A" / "official_syn" / "preds.jsonl"
    with pytest.raises(SystemExit, match="not built"):
        DS.plan("A", ["syn"], [256], root, ev)


def test_cli_build_verify_plan(msv, tmp_path, capsys):
    f, _ = msv
    root, ev = tmp_path / "ds", tmp_path / "eval"
    assert DS.main(["build", "--items", str(f), "--name", "syn", "--px", "256", "--root", str(root)]) == 0
    assert json.loads(capsys.readouterr().out.splitlines()[0])["n_resized"] == 6
    assert DS.main(["verify", "--sets", "syn", "--px", "256", "--root", str(root)]) == 0
    assert json.loads(capsys.readouterr().out)["n_problems"] == 0
    assert DS.main(["plan", "--run", "A", "--sets", "syn", "--px", "256", "--root", str(root),
                    "--eval-root", str(ev)]) == 0
    assert [line.split("\t")[1] for line in capsys.readouterr().out.splitlines()] == [
        str(ev / "A" / "devsize" / "syn_orig" / "preds.jsonl"), str(ev / "A" / "devsize" / "syn_256" / "preds.jsonl")]


def test_sets_come_only_from_filtered_msv_files(msv, tmp_path, monkeypatch):
    """eval.msv (docs/compliance.md section 1): a raw MSV file is read as its <stem>_f2.jsonl copy and a file without
    one is refused; every set records its filtered source (msv_source.json), and verify, plan and score refuse a set
    without that record (as built before 2026-12-03) or whose source changed after the build."""
    import eval.msv as MSVF
    f, items = msv
    root, ev = tmp_path / "ds", tmp_path / "eval"
    ev.mkdir()
    extra = _item(f.parent, 9, "chestx_det", "classification", (512, 512))         # an item the filter dropped
    raw = _write_items(f.with_name("items.jsonl"), items + [extra])
    man = DS.build_set(raw, "syn", 299, root)
    assert man["source_items"] == str(f) and man["n_items"] == len(items)
    rec = json.loads((DS.set_dir(root, "syn", 299) / "msv_source.json").read_text())["files"]["items.jsonl"]
    assert rec["source"] == str(f) and rec["builder"] == "eval.devsize.build_set"
    assert DS.SETS[DS.DEFAULT_SET].name == "items_f_f2.jsonl" and all(MSVF.is_filtered(p) for p in DS.SETS.values())
    (tmp_path / "lone").mkdir()
    lone = _write_items(tmp_path / "lone" / "items.jsonl", items)
    with pytest.raises(MSVF.UnfilteredMSVError, match="without provenance"):    # outside the root, no record
        DS.build_set(lone, "lone", 299, root)
    with pytest.raises(MSVF.UnfilteredMSVError, match="only from a filtered MSV file"):   # a derived set is not one
        DS.build_set(DS.set_dir(root, "syn", 299) / "items.jsonl", "again", 299, root)
    monkeypatch.setattr(MSVF, "MSV_ROOT", tmp_path)                      # under the MSV root: refused by resolve
    with pytest.raises(MSVF.UnfilteredMSVError, match="without its filtered file"):
        DS.build_set(lone, "lone", 299, root)
    assert not DS.set_dir(root, "lone", 299).exists() and not DS.set_dir(root, "again", 299).exists()
    (DS.set_dir(root, "syn", 299) / "msv_source.json").unlink()
    for call in (lambda: DS.verify_set(DS.set_dir(root, "syn", 299)), lambda: DS.plan("A", ["syn"], [299], root, ev),
                 lambda: DS.score("A", ["syn"], [299], root=root, eval_root=ev, n_boot=10)):
        with pytest.raises(MSVF.UnfilteredMSVError, match="msv_source.json"):
            call()
    assert not (ev / "A").exists()                                       # score refused before writing anything
    DS.build_set(f, "syn", 299, root, force=True)
    assert DS.verify_set(DS.set_dir(root, "syn", 299))["n_problems"] == 0
    _write_items(f, items[:-1])                                          # the source is re-filtered
    with pytest.raises(MSVF.UnfilteredMSVError, match="changed after the set was built"):
        DS.plan("A", ["syn"], [299], root, ev)


def test_original_size_predictions_may_hold_items_the_filter_dropped(built):
    """eval_official.sh runs before 2026-12-03 predicted v1cu items_f, a superset of items_f_f2: the original-size
    predictions of dropped items are left out (counted), every set item still needs one; px predictions stay exact."""
    _, items, sets, root, ev = built
    _preds(ev / "A" / "devsize" / "syn_orig" / "preds.jsonl", _run_preds(items, "", {}) + [("gone-99", _raw("x"))])
    _preds(ev / "A" / "devsize" / "syn_299" / "preds.jsonl", [(r["id"], _right(r)) for r in sets[299].values()])
    rep = DS.score("A", ["syn"], [299], root=root, eval_root=ev, n_boot=20)
    orig = rep["sets"]["syn"]["runs"]["A"]["orig"]
    assert orig["n"] == len(items) and orig["not_in_items"] == 1 and orig["acc"] == 1.0
    _preds(ev / "A" / "devsize" / "syn_299" / "preds.jsonl",
           [(r["id"], _right(r)) for r in sets[299].values()] + [("gone-99@px299", _raw("x"))])
    with pytest.raises(SystemExit, match="unknown ids"):
        DS.score("A", ["syn"], [299], root=root, eval_root=ev, n_boot=20)


def test_cluster_bootstrap_matches_the_rotation_probe():
    rng = random.Random(3)
    groups = [f"g{rng.randrange(40)}" for _ in range(300)]
    x = [int(rng.random() < 0.6) for _ in groups]
    y = [int(rng.random() < 0.5) for _ in groups]
    lo, hi = DS.cluster_ci(x, y, groups, n_boot=4000, seed=1)
    plo, phi = RP.paired_bootstrap(x, y, groups, n=4000, seed=1)
    assert lo < (sum(y) - sum(x)) / len(x) < hi
    assert abs(lo - plo) < 0.02 and abs(hi - phi) < 0.02
    assert DS.cluster_ci(x, x, groups, n_boot=500) == (0.0, 0.0)
    assert DS.cluster_ci(x, y, groups, n_boot=500, seed=7) == DS.cluster_ci(x, y, groups, n_boot=500, seed=7)


def test_gpu_script_is_valid_and_never_touches_the_dev_set():
    script = REPO / "eval" / "eval_devsize.sh"
    assert subprocess.run(["bash", "-n", str(script)], capture_output=True).returncode == 0
    text = script.read_text()
    assert "eval.harness_replica.run_official" in text and "eval.judge.run_local_judge" in text
    assert "eval.devsize plan" in text and "eval.devsize score" in text
    assert "sanity" not in text.replace("no sanity step", "") and "dev_score" not in text
    usage = subprocess.run(["bash", str(script)], capture_output=True, text=True)
    assert usage.returncode == 2 and "usage" in usage.stdout
