"""Tests of tools/moe/probe_t2.py and tools/moe/probe_t2.sh (the Track-2 stock probe, bases addendum section 3.3).
Synthetic inputs only: no model, no GPU, no MSV item, prediction or dev file is read; the one real read is the stock
Qwen3.5-9B chat template (to check that the flip reproduces M8's non-thinking template), skipped if it is absent."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
from fractions import Fraction
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
PROBE = REPO / "tools" / "moe" / "probe_t2.py"
SH = REPO / "tools" / "moe" / "probe_t2.sh"


def _load():
    spec = importlib.util.spec_from_file_location("probe_t2_under_test", PROBE)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


p = _load()

STOCK_TAIL = ("{%- if add_generation_prompt %}\n"
              "    {{- '<|im_start|>assistant\\n' }}\n" + p.THINK_DEFAULT_ON + "{%- endif %}")
STOCK = "{%- for message in messages %}{{- message.content }}{%- endfor %}\n" + STOCK_TAIL


# --- the subsample ------------------------------------------------------------------------------------------------------
def test_allocate_is_proportional_with_largest_remainders():
    q = p.allocate({"a": 10, "b": 20, "c": 30}, 6)
    assert q == {"a": 1, "b": 2, "c": 3}
    q = p.allocate({"a": 1, "b": 1, "c": 1}, 2)          # equal remainders: ties by stratum key
    assert q == {"a": 1, "b": 1, "c": 0}
    q = p.allocate({"x": 7, "y": 3}, 5)                   # 3.5 / 1.5: the larger remainder first, then by key
    assert sum(q.values()) == 5 and q == {"x": 4, "y": 1}
    with pytest.raises(p.Refused):
        p.allocate({"a": 2}, 3)


def _rows(n=200):
    return [{"id": f"r{j:04d}", "mod": ["mri", "ct", "x-ray"][j % 3], "task": ["cls", "det"][j % 2]} for j in range(n)]


def test_draw_subsample_is_fixed_by_the_seed_and_stratified():
    rows = _rows()
    key = lambda r: (r["mod"], r["task"])                 # noqa: E731
    idx, table = p.draw_subsample(rows, key, n=60, seed=42)
    assert idx == sorted(idx) and len(idx) == 60 == len(set(idx))
    assert idx == p.draw_subsample(rows, key, n=60, seed=42)[0]
    assert idx != p.draw_subsample(rows, key, n=60, seed=43)[0]
    assert sum(v[1] for v in table.values()) == 60
    for name, (size, drawn) in table.items():
        got = sum(1 for i in idx if " x ".join(key(rows[i])) == name)
        assert got == drawn and drawn in (size * 60 // 200, size * 60 // 200 + 1)
    # row order of the input does not change which ids are drawn (each stratum is sorted by id first)
    shuffled = list(reversed(rows))
    ids = sorted(rows[i]["id"] for i in idx)
    ids2 = sorted(shuffled[i]["id"] for i in p.draw_subsample(shuffled, key, n=60, seed=42)[0])
    assert ids == ids2


def test_dataset_modality_takes_the_first_metadata_row_of_each_dataset():
    meta = [{"dataset_id": "a", "metadata_gt": {"modality": "ct"}}, {"dataset_id": "a", "metadata_gt": {"modality": "mri"}},
            {"dataset_id": "b", "metadata_gt": {}}]
    assert p.dataset_modality(meta) == {"a": "ct", "b": "unknown"}


# --- the non-thinking template --------------------------------------------------------------------------------------------
def test_nonthinking_template_flips_only_the_default():
    from package.submission import template_relation, thinking_default
    out = p.nonthinking_template(STOCK)
    assert p.THINK_DEFAULT_OFF in out and p.THINK_DEFAULT_ON not in out
    assert out.replace(p.THINK_DEFAULT_OFF, p.THINK_DEFAULT_ON) == STOCK
    assert thinking_default(STOCK) == "thinking" and thinking_default(out) == "non-thinking"
    assert template_relation(out, STOCK) == "thinking_default_only"


@pytest.mark.parametrize("bad", ["no block at all", STOCK + "\n" + STOCK_TAIL, p.nonthinking_template(STOCK)])
def test_nonthinking_template_refuses_other_templates(bad):
    with pytest.raises(p.Refused):
        p.nonthinking_template(bad)


def test_flip_of_the_stock_9b_template_is_m8s_template():
    f = p.Q9_SNAP / "chat_template.jinja"
    if not f.is_file():
        pytest.skip("stock Qwen3.5-9B snapshot not on this machine")
    assert p.sha256_text(p.nonthinking_template(f.read_text())) == p.NONTHINK_9B_SHA256


def _snapshot(tmp_path, with_tc_template: bool) -> Path:
    s = tmp_path / ("snap_tc" if with_tc_template else "snap")
    s.mkdir()
    (s / "config.json").write_text("{}")
    (s / "model.safetensors").write_bytes(b"x")
    (s / "chat_template.jinja").write_text(STOCK)
    tc = {"eos_token": "<|im_end|>"}
    if with_tc_template:
        tc["chat_template"] = STOCK
    (s / "tokenizer_config.json").write_text(json.dumps(tc))
    (s / ".gitattributes").write_text("")
    return s


@pytest.mark.parametrize("with_tc_template", [False, True])
def test_build_nonthinking_folder(tmp_path, with_tc_template):
    s = _snapshot(tmp_path, with_tc_template)
    d = tmp_path / "out" / "nothink"
    info = p.build_nonthinking_folder(s, d)
    assert (d / "chat_template.jinja").read_text() == p.nonthinking_template(STOCK)
    assert os.path.islink(d / "config.json") and os.readlink(d / "config.json") == str((s / "config.json").resolve())
    assert not (d / ".gitattributes").exists()
    tc = json.loads((d / "tokenizer_config.json").read_text())
    assert tc.get("chat_template") == (p.nonthinking_template(STOCK) if with_tc_template else None)
    assert info["tokenizer_config_patched"] is with_tc_template
    assert p.build_nonthinking_folder(s, d)["template_sha256"] == info["template_sha256"]   # idempotent
    (d / "chat_template.jinja").write_text(STOCK)
    with pytest.raises(p.Refused):
        p.build_nonthinking_folder(s, d)
    with pytest.raises(p.Refused):
        p.build_nonthinking_folder(s, tmp_path / "other", expect_sha256="0" * 64)


# --- stages and outputs --------------------------------------------------------------------------------------------------
def test_stage_args_follow_the_section():
    seen_models = set()
    for st in p.STAGES:
        a = p.stage_args(st)
        for k in ("out", "meta_out"):
            if a.get(k):
                assert a[k].startswith(str(p.ROOT) + "/")            # never under eval/ or eval_v95
        seen_models.add(a["model"])
        assert "non_selection" not in a                             # every set is an MSV file or a derived MSV set
        if st == "load":
            assert a["gpu_mem"] == 0.92 and a["items"].startswith(str(p.LOADTEST)) and a["rows"] == [12, 6]
            continue
        assert a["gpu_mem"] == (0.92 if st.startswith("q36") else 0.85)
        assert a["model"] == str(p.model_dir(st.split("_")[0], a["arm"]))
        if st.endswith("_proxy"):
            assert a["items"].endswith("unseen_v92/items.jsonl") and a["meta_items"].endswith("metadata_items.jsonl")
            assert a["rows"] == [2053, 224]
        else:
            assert a["items"] == str(p.SUB_FILE) and a["meta_items"] is None and a["rows"] == [1500, None]
    assert str(p.Q36_SNAP) in seen_models and str(p.Q9_SNAP) in seen_models
    with pytest.raises(p.Refused):
        p.stage_args("q9_think_proxy")                              # the 9B's proxy predictions are M8's
    assert p.pred_files("q9", "d", "proxy")[0] == p.M8_ROOT / "stock_qwen35_9b_think" / "official_unseen_v92" / "preds.jsonl"
    assert p.pred_files("q9", "n", "proxy")[1] == (p.M8_ROOT / "stock_qwen35_9b_nothink" / "official_unseen_v92_meta"
                                                   / "preds.jsonl")


def test_complete_counts_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(p, "RUNS_ROOT", tmp_path / "runs")
    monkeypatch.setattr(p, "SUB_FILE", tmp_path / "sub.jsonl")
    a = p.stage_args("q36_think_sub")
    out = Path(a["out"])
    out.parent.mkdir(parents=True)
    out.write_text("{}\n" * 1499)
    assert not p.complete("q36_think_sub")
    out.write_text("{}\n" * 1500 + "\n")
    assert p.complete("q36_think_sub")
    a = p.stage_args("q36_nothink_proxy")
    Path(a["out"]).parent.mkdir(parents=True)
    Path(a["out"]).write_text("{}\n" * 2053)
    assert not p.complete("q36_nothink_proxy")                     # Pass 2 missing
    Path(a["meta_out"]).parent.mkdir(parents=True)
    Path(a["meta_out"]).write_text("{}\n" * 224)
    assert p.complete("q36_nothink_proxy")


def _side(n, ones, prefix):
    return {"_c": {(f"{prefix}{j}", 0): int(j < ones) for j in range(n)}}


def test_pooled_and_screen_input_are_item_weighted_and_exact():
    runs = {"q36": {}, "q9": {}}
    for m, (a_p, a_s, b_p, b_s) in {"q36": (500, 600, 400, 300), "q9": (450, 500, 420, 310)}.items():
        runs[m]["d"] = {"pooled": p.pooled([_side(2053, a_p, "p"), _side(1500, a_s, "s")])}
        runs[m]["n"] = {"pooled": p.pooled([_side(2053, b_p, "p"), _side(1500, b_s, "s")])}
    s = p.screen_input(runs)
    assert s["d"]["dTb"] == Fraction(500 + 600 - 450 - 500, 3553)
    assert s["n"]["dTb"] == Fraction(400 + 300 - 420 - 310, 3553)
    assert s["d"]["dTb_exact"] == "150/3553" and s["n"]["n"] == 3553
    runs["q9"]["n"] = {"pooled": p.pooled([_side(2053, 1, "p")])}
    with pytest.raises(p.Refused):
        p.screen_input(runs)


def test_cache_retries_a_pair_file_being_written(monkeypatch, tmp_path):
    class Refused(Exception):
        pass
    calls = []

    class FakeV:
        @staticmethod
        def global_pairs():
            return []

        @staticmethod
        def Cache(pairs):
            calls.append(pairs)
            if len(calls) == 1:
                raise Refused("judge pair file /x/verdicts.jsonl: line 3 is not JSON (a truncated or unfinished file?)")
            return "cache"
    monkeypatch.setattr(p, "v95", lambda: FakeV)
    monkeypatch.setattr(p, "JUDGE_ROOT", tmp_path)
    assert p.cache(tries=3, wait_s=0) == "cache" and len(calls) == 2
    calls.clear()

    def always(pairs):
        raise Refused("judge pair file /x: line 1 is not JSON")
    FakeV.Cache = staticmethod(always)
    with pytest.raises(Refused):
        p.cache(tries=2, wait_s=0)


def test_to_json_drops_private_keys():
    assert p.to_json({"a": Fraction(1, 3), "_c": {1: 2}}) == {"a": round(1 / 3, 6)}


# --- the shell job --------------------------------------------------------------------------------------------------------
def test_shell_syntax_and_guards():
    assert subprocess.run(["bash", "-n", str(SH)]).returncode == 0
    env = {**os.environ, "PROBE_T2_TEST": "1"}
    r = subprocess.run(["bash", "-c", f"source {SH}; gpu_ok 0 && gpu_ok 2 && gpu_ok 7 && ! gpu_ok 1 && ! gpu_ok 3 && "
                                      "! gpu_ok 6 && echo ok"],
                       env=env, capture_output=True, text=True)
    assert r.stdout.strip() == "ok"
    base = {k: v for k, v in os.environ.items() if k not in ("GPU", "DEADLINE", "PROBE_T2_TEST")}
    for extra, msg in (({"GPU": "4", "DEADLINE": "2099-01-01T00:00:00+01:00"}, "must be one of 0, 2, 7"),
                       ({"GPU": "1", "DEADLINE": "2099-01-01T00:00:00+01:00"}, "must be one of 0, 2, 7"),
                       ({"GPU": "0"}, "DEADLINE is required"),
                       ({"GPU": "0", "DEADLINE": "2020-01-01T00:00:00+01:00"}, "less than"),
                       ({"GPU": "0", "DEADLINE": "2099-01-01T00:00:00+01:00"}, "in no slot")):
        r = subprocess.run(["bash", str(SH), "run"], env={**base, **extra}, capture_output=True, text=True, timeout=60)
        assert r.returncode == 2 and msg in r.stdout, (extra, r.stdout, r.stderr)
    script = f"""source {SH}
now=$(date +%s)
SLOTS="0 $(date -d @$((now - 3600)) -Is) $(date -d @$((now + 7200)) -Is) R1_ended"
GPU=0; DEADLINE=$(date -d @$((now + 3600)) -Is); STAGES=bogus; CL=/dev/null
main_run"""
    r = subprocess.run(["bash", "-c", script], env=env,
                       capture_output=True, text=True)
    assert r.returncode == 2 and "unknown stage" in r.stdout, (r.stdout, r.stderr)
    r = subprocess.run(["bash", str(SH)], env=base, capture_output=True, text=True)
    assert r.returncode == 2 and "usage" in r.stdout


@pytest.mark.parametrize("gpu,deadline,slot", [
    ("0", "2026-12-20T19:40:00+01:00", "2026-12-20T18:38:00+01:00 gpu0_scored"),    # the Sunday gap
    ("0", "2026-12-20T19:35:00+01:00", "2026-12-20T18:38:00+01:00 gpu0_scored"),
    ("0", "2026-12-20T19:41:00+01:00", None),                                        # past the gap's hard stop
    ("0", "2026-12-20T18:50:00+01:00", None),                                        # less than MIN_LEFT after 18:38
    ("0", "2026-12-21T08:00:00+01:00", "2026-12-21T04:00:00+01:00 R1_ended"),        # Monday, before C1's packaging
    ("0", "2026-12-21T08:00:01+01:00", None),
    ("0", "2026-12-21T02:00:00+01:00", None),                                        # v9.5 run 1's time
    ("2", "2026-12-21T08:15:00+01:00", "2026-12-21T04:40:00+01:00 R2_ended"),        # before G5 or X
    ("2", "2026-12-21T08:16:00+01:00", None),
    ("2", "2026-12-20T19:35:00+01:00", None),                                        # GPU 2 has no Sunday slot
    ("7", "2026-12-21T08:15:00+01:00", "2026-12-21T04:40:00+01:00 R3_ended"),
    ("7", "2026-12-21T09:00:00+01:00", None),
])
def test_slot_pick_bounds_the_deadline_by_the_slots_hard_stop(gpu, deadline, slot):
    script = f"""source {SH}
if slot_pick {gpu} $(date -d {deadline} +%s); then echo "$(date -d @$SLOT_START -Is) $SLOT_AFTER"; else echo none; fi"""
    r = subprocess.run(["bash", "-c", script], env={**os.environ, "PROBE_T2_TEST": "1", "TZ": "Europe/Paris"},
                       capture_output=True, text=True)
    assert r.stdout.strip() == (slot or "none"), (r.stdout, r.stderr)


def test_a_slot_opens_only_after_its_plan_stage_ended(tmp_path):
    """Read-only checks of chain_v95b's markers and the V95 eval job's records; gpu_acquire waits while the slot is
    closed and gives up at MIN_LEFT before the deadline."""
    st, gate, t3log = tmp_path / "st", tmp_path / "gate", tmp_path / "t3.log"
    st.mkdir()
    script = f"""source {SH}
V95B_ST={st}; EVAL_GATE={gate}; T3_EVAL_LOG={t3log}; CL={tmp_path}/probe.log; LK={tmp_path}/lk; V95LK={tmp_path}/v95
SLOT_START=0
for a in R1_ended R2_ended R3_ended gpu0_scored bogus; do SLOT_AFTER=$a; slot_open && echo "$a:open" || echo "$a:closed"; done
touch {st}/R2_ended; SLOT_AFTER=R2_ended; slot_open && echo R2:open
mkdir -p {gate}/M1 {gate}/M8_stock_qwen35_9b; echo x > {gate}/M1/validity.json; echo x > {gate}/M8_stock_qwen35_9b/m8.json
SLOT_AFTER=gpu0_scored; slot_open && echo g0a:open || echo g0a:closed
echo "... F1 scored ..." > {t3log}; slot_open && echo g0b:open
rm -f {t3log}; touch {st}/GPU0_FREE_FOR_V95; slot_open && echo g0c:open
SLOT_START=$(( $(date +%s) + 3600 )); slot_open && echo early:open || echo early:closed
used() {{ echo 0; }}; sleep() {{ command sleep 0.2; }}; GPU=2; MIN_LEFT=5; DL=$(( $(date +%s) + 7 ))
gpu_acquire waiting && echo ACQ || echo NOT-STARTED
DL=$(( $(date +%s) + 7 )); wait_slot && echo SLOT || echo NO-SLOT
SLOT_START=0; DL=$(( $(date +%s) + 7 )); wait_slot && echo SLOT || echo NO-SLOT
"""
    r = subprocess.run(["bash", "-c", script], env={**os.environ, "PROBE_T2_TEST": "1"}, capture_output=True, text=True,
                       timeout=60)
    assert r.stdout.split() == ["R1_ended:closed", "R2_ended:closed", "R3_ended:closed", "gpu0_scored:closed",
                                "bogus:closed", "R2:open", "g0a:closed", "g0b:open", "g0c:open", "early:closed",
                                "NOT-STARTED", "NO-SLOT", "SLOT"], (r.stdout, r.stderr)
    log = (tmp_path / "probe.log").read_text()
    assert "not open yet" in log and "less than" in log


def test_gpu_acquire_respects_the_v95_lock_and_the_deadline(tmp_path):
    """gpu_acquire takes an empty GPU only while the V95 eval job's lock of that GPU is free (opened read-only), and
    gives up once less than MIN_LEFT seconds remain. nvidia-smi and sleep are stubbed; no GPU is touched."""
    v95 = tmp_path / "v95locks"
    v95.mkdir()
    (v95 / "gpu0.lock").write_text("")
    before = (v95 / "gpu0.lock").stat().st_mtime_ns
    script = f"""
source {SH}
LK={tmp_path}/lk; V95LK={v95}; GPU=0; CL={tmp_path}/probe.log; MIN_LEFT=5
V95B_ST={tmp_path}; SLOT_START=0; SLOT_AFTER=R1_ended; touch {tmp_path}/R1_ended
used() {{ echo 0; }}
sleep() {{ command sleep 0.2; }}
DL=$(( $(date +%s) + 3600 ))
gpu_acquire first && echo FIRST-OK; release_gpu
( exec 7<"{v95}/gpu0.lock"; flock 7; command sleep 6 ) &
command sleep 0.5
DL=$(( $(date +%s) + 7 ))
gpu_acquire second && echo SECOND-OK || echo SECOND-REFUSED
wait
"""
    env = {**os.environ, "PROBE_T2_TEST": "1"}
    r = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, timeout=60)
    assert r.stdout.split() == ["FIRST-OK", "SECOND-REFUSED"], (r.stdout, r.stderr)
    assert (v95 / "gpu0.lock").stat().st_mtime_ns == before                     # never written
    assert "less than" in (tmp_path / "probe.log").read_text()


def test_stage_lock_is_exclusive(tmp_path):
    script = f"""
source {SH}
ROOT={tmp_path}
stage_lock q36_think_sub && echo A-OK
( stage_lock q36_think_sub && echo B-OK || echo B-SKIPS )
"""
    r = subprocess.run(["bash", "-c", script], env={**os.environ, "PROBE_T2_TEST": "1"}, capture_output=True, text=True)
    assert r.stdout.split() == ["A-OK", "B-SKIPS"], (r.stdout, r.stderr)


def test_shell_is_a_selection_style_msv_caller():
    """tests/test_msv_filtered.py's shell-caller scan sees probe_t2.sh's run_official call, and the script meets that
    test's rule for a selection script: no --non-selection anywhere, and no item-file default outside the filtered MSV
    files (its item files come from probe_t2.py: MSV files and derived MSV sets with provenance)."""
    spec = importlib.util.spec_from_file_location("msv_filtered_rules", REPO / "tests" / "test_msv_filtered.py")
    t = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t)
    text = SH.read_text()
    assert len(t._shell_calls(text)) == 1
    assert "--non-selection" not in text and "$NS" not in text
    assert not [d for d in t.re.findall(r"/home/prachh/work/mmbu/[^\s\"'}]*\.jsonl", text)
                if not (d.startswith(f"{t.M.MSV_ROOT}/") and t.M.is_filtered(d))]


def test_shell_stage_list_matches_python():
    txt = SH.read_text()
    line = next(x for x in txt.splitlines() if x.startswith("ALL_STAGES="))
    assert line.split("=", 1)[1].strip('"').split() == list(p.STAGES)
