"""tools/t2_27b: the wrapper, the gate and the scoring job of the Track-2 27B, on stubs and made-up data only (no GPU, no model, no
dev file, nothing of ours is written)."""
from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
import time
import types
from fractions import Fraction as F
from pathlib import Path

import pytest

from tools.t2_27b import engine27 as e
from tools.t2_27b import gate27 as g
from tools.t2_27b import score27 as s

GOOD = {"approved": ["LA-1", "LA-2", "LA-3", "LA-5"], "at": "2026-12-22T17:00:00+01:00", "words": "yes to all", "s2_lead": [0.005, 0],
        "truncated_max": 5, "gpus_3_6": True}
T0 = dt.datetime(2026, 12, 23, 8, 0, tzinfo=g.CET)


# --- the wrapper -------------------------------------------------------------------------------------------------------------------
class Tok:
    def __init__(self, tail=e.OFF_TAIL, head=""):
        self.tail, self.head = tail, head

    def apply_chat_template(self, msgs, **kw):
        return f"{self.head}<|im_start|>user\n{msgs[0]['content']}<|im_end|>\n<|im_start|>assistant\n{self.tail}"


@pytest.fixture
def vllm(monkeypatch):
    m = types.ModuleType("vllm")
    m.calls, m.__version__, m.tok, m.triton = [], "0.19.1", Tok(), True

    class LLM:
        def __init__(self, **kw):
            if "gdn_prefill_backend" in kw and not m.triton:
                raise TypeError("gdn_prefill_backend")
            m.calls.append(kw)

        def get_tokenizer(self):
            return m.tok
    m.LLM = LLM
    monkeypatch.setitem(sys.modules, "vllm", m)
    return m


@pytest.mark.parametrize("triton", [True, False])
def test_wrapper_changes_exactly_three_settings(vllm, monkeypatch, tmp_path, triton):
    from eval import gpu_mem
    from eval.harness_replica import run_official as ro
    monkeypatch.setattr(gpu_mem, "fit_gpu_mem", lambda x, **k: x)
    vllm.triton = triton
    ro.load_llm("/m", 0.89)
    plain = vllm.calls.pop()
    e.install(tmp_path / "r.json", "off")
    ro.load_llm("/m", 0.89)
    got = vllm.calls.pop()
    extra = {"max_num_seqs": 256, "compilation_config": {"max_cudagraph_capture_size": 256}}
    assert got == {**plain, **extra} and got["gpu_memory_utilization"] == 0.89
    rec = json.loads((tmp_path / "r.json").read_text())
    assert rec["thinking"] == "off" and rec["model"] == "/m" and rec["engine"]["max_num_seqs"] == 256


def test_wrapper_refuses_a_smaller_share_and_a_wrong_mode(vllm, monkeypatch, tmp_path):
    from eval import gpu_mem
    from eval.harness_replica import run_official as ro
    e.install(tmp_path / "r.json", "off")
    monkeypatch.setattr(gpu_mem, "fit_gpu_mem", lambda x, **k: 0.87)
    with pytest.raises(SystemExit, match="no room"):
        ro.load_llm("/m", 0.89)
    monkeypatch.setattr(gpu_mem, "fit_gpu_mem", lambda x, **k: x)
    vllm.tok = Tok(head="<|im_start|>system\nReasoning effort is set to xhigh<|im_end|>\n")      # the export's own template
    with pytest.raises(SystemExit, match="xhigh"):
        ro.load_llm("/m", 0.89)
    vllm.tok = Tok(tail=e.ON_TAIL)
    with pytest.raises(SystemExit, match="not off"):
        ro.load_llm("/m", 0.89)
    assert not (tmp_path / "r.json").exists()
    assert e.mode_problem(vllm.tok, "on") is None and e.mode_problem(Tok(), "on")


def test_wrapper_command_line(vllm, monkeypatch, tmp_path):
    from eval.harness_replica import run_official as ro
    from eval.harness_replica.sanity import dev_score as ds
    seen = []
    monkeypatch.setattr(ro, "main", lambda: seen.append(sys.argv[1:]))
    monkeypatch.setattr(ds, "main", lambda a: seen.append(a) or 0)
    monkeypatch.setattr(sys, "argv", ["x"])
    base = ["--thinking", "on", "--record", str(tmp_path / "r")]
    assert e.main([*base, "run_official", "--model", "m", "--items", "i"]) == 0
    assert seen.pop() == ["--model", "m", "--items", "i", "--gpu-mem", "0.89"]
    assert e.main([*base, "dev_score", "--snapshot", "c", "infer", "--model", "m", "--passes", "1", "2"]) == 0
    assert seen.pop()[-2:] == ["--gpu-mem", "0.89"]
    assert e.main(["dev_score", "--snapshot", "c", "judge", "--run", "r"]) == 0 and "--gpu-mem" not in seen.pop()
    for bad in ([*base, "run_official", "--gpu-mem", "0.9"], ["run_official", "--model", "m"], [*base, "dev_score", "infer"],
                [*base, "dev_score", "--snapshot", "c", "infer", "--limit", "5"],
                [*base, "--rehearsal-root", str(tmp_path), "dev_score", "infer"]):
        with pytest.raises(SystemExit, match="refused"):
            e.main(bad)
    assert not seen


# --- the approval --------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def repo(monkeypatch, tmp_path):
    """A small repository whose registry-v1 holds the real addendum; approve(line) records an approval and returns the commit."""
    real = subprocess.run(["git", "-C", str(g.GITREPO), "show", f"ad78442:{g.DOC}"], capture_output=True, text=True)
    if real.returncode:
        pytest.skip("the addendum's commit is not here")
    r = tmp_path / "repo"
    (r / "docs").mkdir(parents=True)

    def git(*a):
        return subprocess.run(["git", "-C", str(r), "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True, capture_output=True,
                              text=True, env={**os.environ, "GIT_COMMITTER_DATE": "2026-12-22T17:10:00+01:00"}).stdout.strip()

    def commit(text):
        (r / g.DOC).write_text(text)
        git("add", ".")
        git("commit", "-qm", "x", "--allow-empty")
        return git("rev-parse", "HEAD")
    git("init", "-q", "-b", g.REF)
    base = real.stdout
    commit(base)
    monkeypatch.setattr(g, "GITREPO", r)
    monkeypatch.setattr(g, "now", lambda: T0)

    def approve(d, text=base, decision=g.PASS2_DECISION["recorded_as"].replace("1.000 bar", "1.000\n    bar")):
        text = text.rstrip() + ("" if decision is None else f"\n- {decision}")
        return commit(text + ("" if d is None else f"\n- GATE27: {json.dumps(d)}") + "\n")
    approve.base, approve.git, approve.commit = base, git, commit
    return approve


def test_refuses_without_a_recorded_approval(repo):
    for c in ("TO_FILL", "", "ad78442"):
        with pytest.raises(g.Refused, match="not recorded"):
            g.rules(P={"RULES_COMMIT": c})
    with pytest.raises(g.Refused, match="not on"):
        g.rules(P={"RULES_COMMIT": "0" * 40})
    with pytest.raises(g.Refused, match="no GATE27 line"):
        g.rules(P={"RULES_COMMIT": repo(None)})


def test_the_shipped_pins_are_not_armed_or_name_a_commit():
    c = g.pins()["RULES_COMMIT"]
    assert c == "TO_FILL" or len(c) == 40


def test_refuses_without_the_decision_on_truncated_pass2_replies(repo):
    with pytest.raises(g.Refused, match="READING 4"):
        g.rules(P={"RULES_COMMIT": repo(GOOD, decision=None)})
    c = repo(GOOD)
    assert g.rules(P={"RULES_COMMIT": c})["pass2_truncated"] == g.PASS2_DECISION
    repo(GOOD, decision=None)                                             # taken back later
    with pytest.raises(g.Refused, match="READING 4"):
        g.rules(P={"RULES_COMMIT": c})


def test_approval_settings(repo):
    R = g.rules(P={"RULES_COMMIT": repo(GOOD)})
    assert R["s2_lead"] == {"d": F(1, 200), "n": 0} and R["truncated_max"] == 5 and R["gpus_3_6"] is True
    R = g.rules(P={"RULES_COMMIT": repo({**GOOD, "s2_lead": [0.010, 0.010], "truncated_max": 0, "gpus_3_6": False})})
    assert R["s2_lead"] == {"d": F(1, 100), "n": F(1, 100)} and R["truncated_max"] == 0 and R["gpus_3_6"] is False


@pytest.mark.parametrize("change", [{"s2_lead": [0.005, 0.010]}, {"s2_lead": [0.0, 0]}, {"truncated_max": 6}, {"truncated_max": True},
                                    {"gpus_3_6": "yes"}, {"words": " "}, {"approved": ["LA-1", "LA-2"]}, {"extra": 1},
                                    {"at": "2026-12-22T15:00:00+01:00"}, {"at": "2026-12-22T23:00:00+01:00"}])
def test_approval_line_must_be_exact(repo, change):
    with pytest.raises(g.Refused):
        g.rules(P={"RULES_COMMIT": repo({**GOOD, **change})})


def test_partial_yes_and_changed_texts(repo):
    c = repo({**GOOD, "approved": ["LA-1", "LA-2", "LA-3"]})
    assert g.rules(P={"RULES_COMMIT": c})["approved"]
    with pytest.raises(g.Refused, match="LA-5"):
        g.rules(("LA-1", "LA-2", "LA-3", "LA-5"), {"RULES_COMMIT": c})
    with pytest.raises(g.Refused, match="text of LA-2"):
        g.rules(P={"RULES_COMMIT": repo(GOOD, repo.base.replace("at most 5 truncated replies in all", "at most 9 truncated replies"))})
    c = repo(GOOD)
    repo({**GOOD, "truncated_max": 0})                                    # the approval changed later
    with pytest.raises(g.Refused, match="changed"):
        g.rules(P={"RULES_COMMIT": c})
    two = repo.commit(repo.base + f"- {g.PASS2_DECISION['recorded_as']}\n"
                      + f"- GATE27: {json.dumps(GOOD)}\n- GATE27: {json.dumps(GOOD)}\n")
    with pytest.raises(g.Refused, match="2 GATE27"):
        g.rules(P={"RULES_COMMIT": two})


# --- LA-1 ---------------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def cand(monkeypatch, tmp_path):
    """27B-a's files as chain27 leaves them, made up."""
    ch, ck, base = tmp_path / "chain27", tmp_path / "ckpt", tmp_path / "base"
    for n, v in (("CHAIN", ch), ("CKPT", ck), ("SNAP27", base)):
        monkeypatch.setattr(g, n, v)
    out, exp = ck / g.RUN, ck / g.RUN / "export"
    v = out / "v0-20261222-140516"
    for d in (ch / "state", exp, v / f"checkpoint-{g.STEPS}", base):
        d.mkdir(parents=True)
    (ch / "DONE").write_text(f"DONE 2026-12-23T06:40:00+01:00: {g.RUN} trained (2 epochs) and exported: {exp}, checked\n")
    (ch / "state" / "attempt_1").write_text("attempt 1 2026-12-22T14:05:16+01:00\n")
    (ch / "state" / "env_used").write_text("x")
    monkeypatch.setattr(g, "ENV_USED_SHA", g.sha256_file(ch / "state" / "env_used"))
    (ch / "state" / "CODE_INFO").write_text(f"commit {g.CHAIN_CODE}\n")
    (v / "logging.jsonl").write_text('{"loss": 1}\n{"train_runtime": 1, "global_step/max_steps": "8100/8100"}\n')
    for d in (base, exp):
        for n in ("tokenizer.json", "preprocessor_config.json", "config.json"):
            (d / n).write_text(n)
        (d / "tokenizer_config.json").write_text('{"chat_template": "old", "a": 1}')
        (d / "chat_template.jinja").write_text("stock")
    (exp / "model-1.safetensors").write_text("w")
    (exp / "model.safetensors.index.json").write_text('{"weight_map": {"a": "model-1.safetensors"}}')
    (out / "export_verify.json").write_text(json.dumps({"ok": True, "problems": [], **g.SHAPE, "export": str(exp) + ".partial",
                                                        "checkpoint": str(v / f"checkpoint-{g.STEPS}"), "base": str(base)}))
    return types.SimpleNamespace(ch=ch, out=out, exp=exp, v=v, ver=out / "export_verify.json")


def test_la1_accepts_the_finished_run_and_one_resume(cand):
    assert g.la1()["checkpoint"].endswith("checkpoint-8100")
    (cand.ch / "state" / "attempt_2").write_text("attempt 2\n")
    assert g.la1()["attempts"] == ["attempt_1", "attempt_2"]


def _edit(f, **kw):
    f.write_text(json.dumps({**json.loads(f.read_text()), **kw}))


@pytest.mark.parametrize("harm", [
    lambda c: (c.ch / "DONE").unlink(), lambda c: (c.ch / "FAILED").touch(), lambda c: (c.ch / "state" / "attempt_3").touch(),
    lambda c: (c.ch / "state" / "attempt_1").write_text("attempt 1 2026-12-23T01:00\n"),
    lambda c: [(c.out / f"v{i}-x").mkdir() for i in (1, 2)],
    lambda c: _edit(c.ver, ok=False), lambda c: _edit(c.ver, trained_changed=127),
    lambda c: _edit(c.ver, checkpoint=str(c.v / "checkpoint-8000")), lambda c: _edit(c.ver, export=str(c.out / "export_step8000")),
    lambda c: (c.v / "logging.jsonl").write_text('{"train_runtime": 1, "global_step/max_steps": "8000/8100"}\n'),
    lambda c: (c.exp / "model-2.safetensors").write_text("x"), lambda c: (c.exp / "tokenizer.json").write_text("other"),
    lambda c: os.utime(c.exp / "model-1.safetensors", (time.time() + 99,) * 2), lambda c: (c.ch / "state" / "env_used").write_text("y")])
def test_la1_refuses_anything_else(cand, harm):
    harm(cand)
    with pytest.raises(g.Refused):
        g.la1()


def test_serving_folder(cand, tmp_path):
    d = tmp_path / "served"
    g.serving_folder(cand.exp, d, g.off_template())
    assert (d / "chat_template.jinja").read_text() == g.ONE_LINE + "stock"
    assert json.loads((d / "tokenizer_config.json").read_text()) == {"a": 1}
    assert (d / "model-1.safetensors").resolve() == cand.exp / "model-1.safetensors"
    g.serving_folder(cand.exp, d, g.off_template())                       # the same again is fine
    (d / "chat_template.jinja").write_text("other")
    with pytest.raises(g.Refused):
        g.serving_folder(cand.exp, d, g.off_template())


# --- LA-2 ---------------------------------------------------------------------------------------------------------------------------
def side(name, n1, n2, ok1=None, ok2=None, trunc=0, grader=0, cut2=0, lost2=0):
    """trunc: truncated replies of both passes; cut2: those of Pass 2; lost2: those of Pass 2 that do not parse."""
    return {"set": name, "n1": n1, "ok1": n1 if ok1 is None else ok1, "n2": n2, "ok2": n2 if ok2 is None else ok2, "truncated": trunc,
            "p2_truncated": cut2, "p2_truncated_unparsed": lost2, "grader_guard": grader, "grader_compliance": 0}


def fmt(trunc_max=5, m1=None, ext5=None, **msv):
    X = {"msv_id": side("msv_id", 6702, 2586, **msv), "new_v9_ext5": side("new_v9_ext5", 789, 249, **(ext5 or {})),
         "new_v9_ext6": side("new_v9_ext6", 1080, 174), "unseen_v92": side("unseen_v92", 2053, 224)}
    return g.format_bar(X, m1 or side("m1", 347, 0), trunc_max)


def test_format_bar():
    assert fmt()["passed"] and fmt(trunc=5)["passed"] and not fmt(trunc=6)["passed"]
    assert fmt(trunc_max=0)["passed"] and not fmt(trunc_max=0, trunc=1)["passed"]
    assert not fmt(trunc=3, m1=side("m1", 347, 0, trunc=3))["passed"]     # the counting slice's replies count (READING 5)
    assert not fmt(grader=1)["passed"] and not fmt(ok2=2585)["passed"]
    assert fmt(ok1=6702 - 20)["passed"] and not fmt(ok1=6702 - 21)["passed"]          # 0.997 of MSV-ID alone is stricter here
    with pytest.raises(g.Refused, match="replies"):
        fmt(m1=side("m1", 346, 0))


def cut(n, lost=None, p1=0, uncut_bad=0, n2=2586):
    """n truncated Pass-2 replies, of which `lost` do not parse, p1 truncated Pass-1 replies, uncut_bad whole Pass-2 replies unparsed."""
    lost = n if lost is None else lost
    return {"trunc": n + p1, "cut2": n, "lost2": lost, "ok2": n2 - lost - uncut_bad}


def test_truncated_pass2_replies_count_within_the_five():
    """READING 4, the user's decision of 2026-12-22 19:59:07, on both sides."""
    r = fmt(**cut(5))
    assert r["passed"] and r["parse_pass2"]["passed"] and r["truncated"]["passed"]
    r = fmt(**cut(6))
    assert not r["passed"] and r["parse_pass2"]["passed"] and not r["truncated"]["passed"]      # the limit fails, not the parse bar
    r = fmt(**cut(0, uncut_bad=1))
    assert not r["passed"] and not r["parse_pass2"]["passed"] and r["truncated"]["passed"]
    assert not fmt(**cut(4, uncut_bad=1))["passed"]                       # the cut ones excuse no other reply
    assert not fmt(**cut(1, lost=0, uncut_bad=1))["passed"]               # a cut one that parses excuses none either
    assert fmt(**cut(5, lost=2))["passed"] and not fmt(**cut(6, lost=0))["passed"]
    assert not fmt(trunc_max=0, **cut(1))["passed"]


def test_truncated_replies_of_both_passes_share_the_five():
    assert fmt(**cut(3, p1=2))["passed"] and not fmt(**cut(3, p1=3))["passed"]
    assert fmt(m1=side("m1", 347, 0, trunc=2), **cut(3))["passed"] and not fmt(m1=side("m1", 347, 0, trunc=3), **cut(3))["passed"]
    assert fmt(ok1=6702 - 20, **cut(3, p1=2))["passed"]                   # Pass 1 as before: cut or not, unparsed counts
    r = fmt(ok1=6702 - 21, **cut(3, p1=2))
    assert not r["parse_pass1"]["passed"] and r["parse_pass2"]["passed"] and r["truncated"]["passed"] and not r["passed"]


def test_pass2_bar_on_msv_id_alone_and_on_all_five_sets():
    new = {"n2": 249}
    assert fmt(ext5=cut(5, **new))["passed"] and not fmt(ext5=cut(6, **new))["passed"]
    assert fmt(ext5=cut(2, **new), **cut(3))["passed"] and not fmt(ext5=cut(3, **new), **cut(3))["passed"]
    r = fmt(ext5=cut(0, uncut_bad=1, **new), **cut(2))                    # MSV-ID alone holds, all five sets do not
    w = r["parse_pass2"]["not_truncated"]
    assert w["msv_id"] == [2584, 2584] and w["all_sets"] == [3230, 3231] and not r["parse_pass2"]["passed"] and not r["passed"]
    r = fmt(ext5=cut(2, **new), **cut(0, uncut_bad=1))                    # MSV-ID alone does not hold
    assert r["parse_pass2"]["not_truncated"]["msv_id"] == [2585, 2586] and not r["passed"]


def test_the_record_lists_the_truncated_pass2_replies_and_the_decision():
    p = json.loads(json.dumps(g.v95().to_json(fmt(ext5=cut(1, n2=249), **cut(3, lost=2, p1=1)))))["parse_pass2"]
    assert p["truncated"]["total"] == 4 and p["truncated"]["per_set"]["msv_id"] == 3 and p["truncated"]["per_set"]["new_v9_ext5"] == 1
    assert p["truncated_and_not_parsed"]["total"] == 3 and p["truncated_and_not_parsed"]["per_set"]["msv_id"] == 2
    assert p["msv_id"] == [2584, 2586] and p["all_sets"] == [3230, 3233]
    assert p["decision"]["user_words"] == "yes to all three, disclose ISIC 2017 and upload the texts"
    assert p["decision"]["at"] == "2026-12-22T19:59:07+01:00" and g.DOC in p["decision"]["source"]


def test_truncated_pass2_replies_are_counted_from_the_stored_replies(monkeypatch, tmp_path):
    """From preds.jsonl through the real parser to the bar."""
    from eval.harness_replica.official_parse import parse_pass2
    V, gt = g.v95(), {"modality": "CT"}
    good, bad = '{"predicted_metadata": {"modality": "CT"}}', '{"predicted_metadata": {"modality": "CT", "notes": "the the the'
    assert parse_pass2(good, list(gt), False).status == "ok" and parse_pass2(bad, list(gt), False).status != "ok"
    f = tmp_path / "preds.jsonl"
    monkeypatch.setattr(V, "pred_paths", lambda *a: (None, f))
    monkeypatch.setattr(V, "items", lambda s: ([], [{"id": str(i), "metadata_gt": gt} for i in range(10)]))

    def count(rows, ok2):
        f.write_text("".join(json.dumps({"id": str(i), "raw": raw, "truncated": t, "opened_think": False}) + "\n"
                             for i, (raw, t) in enumerate(rows)))
        return g.pass2_cut("msv_id", ok2)
    assert count([(good, False)] * 7 + [(bad, True)] * 2 + [(good, True)], 8) == {"p2_truncated": 3, "p2_truncated_unparsed": 2}
    assert count([(good, False)] * 9 + [(bad, False)], 9) == {"p2_truncated": 0, "p2_truncated_unparsed": 0}
    with pytest.raises(g.Refused, match="two counts"):
        count([(good, False)] * 9 + [(bad, True)], 10)


def test_accuracy_bars_pass_exactly_at_the_bar(monkeypatch):
    V = g.v95()
    monkeypatch.setattr(V, "paired", lambda d, rng, how: {"diff": sum(d, F(0)) / len(d), "n": len(d)})

    def vec(n, bad):
        return {(str(i), 0): int(i >= bad) for i in range(n)}
    keep = {"p1": set(vec(1000, 0)), "p2": set(vec(1000, 0)), "excluded": {}}
    one = {**side("x", 1, 0), "p1": vec(1000, 0), "p2": vec(1000, 0), "run": "rc5"}
    rc5 = {"msv": one, "new": {"p1": vec(1000, 0)}, "proxy": one}
    monkeypatch.setattr(g, "format_bar", lambda *a: {"passed": True})

    def run(a, b, new, proxy):
        X = {"msv_id": {**one, "p1": vec(1000, a), "p2": vec(1000, b)}, "unseen_v92": {**one, "p1": vec(1000, proxy)}}
        return {k: v["passed"] for k, v in g.bars({"X": X, "rc5": rc5, "new": vec(1000, new), "m1": None}, keep, list(vec(1000, 0)),
                                                  5).items()}
    assert run(10, 10, 20, 10) == {"msv_id": True, "msv_new": True, "proxy": True, "format": True}
    assert not run(11, 0, 0, 0)["msv_id"] and not run(0, 11, 0, 0)["msv_id"]
    assert not run(0, 0, 21, 0)["msv_new"] and not run(0, 0, 0, 11)["proxy"]


# --- LA-3 and the decision -------------------------------------------------------------------------------------------------------------
def agg(run, model, T, C=None, mal=0, vllm="0.19.1", think=False, n=g.DEV_N):
    og = g.v95().og()
    a = {"run": run + g.DEV_TAG, "model": str(model), "dev_snapshot": og.DEV_SNAPSHOT, "field_judge_version": og.FACT_JUDGE_VERSION,
         "n_items": n, "settings": {"vllm": vllm, "opened_think": {"1": think}, "pass1_container": "c", "pass1_answer_key": "k",
                                    "max_new_tokens": 4096, "max_model_len": 16384},
         "pass1": {"n": n, "unjudged": 0, "accuracy_strict": T, "status_counts": {"ok": n - mal}}}
    if C is not None:
        a.update(base_score_C_source=og.DEV_C_SOURCE, pass2={"n": n, "judge": {"field_credit_strict": C}})
    return a


@pytest.fixture
def look(monkeypatch, tmp_path, repo):
    """A finished look on made-up aggregates; w.decide(...) runs the gate's final."""
    names = dict(GATE_DIR="gate", DEV_SCORES="scores", CKPT="ckpt", MODELS="models", RECORDS="engine", CHAIN_B="chain27b")
    for k, v in names.items():
        monkeypatch.setattr(g, k, tmp_path / v)
        (tmp_path / v).mkdir()
    monkeypatch.setattr(g, "SERVED", tmp_path / "models" / "served")
    monkeypatch.setattr(g, "DEV_ACCESS_LOG", tmp_path / "dev_access.log")
    monkeypatch.setattr(g, "RC5_AGG", tmp_path / "scores" / f"{g.RC5}{g.DEV_TAG}.json")
    monkeypatch.setattr(g, "check_code", lambda: {"commit": "c0de", "eval_tree": g.EVAL_TREE})
    monkeypatch.setattr(g, "begun", lambda R: {"weights_sha256": {}})
    P = {"RULES_COMMIT": repo(GOOD), "VLLM_VERSION": "0.19.1"}
    monkeypatch.setattr(g, "pins", lambda: P)
    t = [dt.datetime.now(g.CET)]                                          # file times are real; the clock is the 23rd
    monkeypatch.setattr(g, "CUTOFF", T0 + dt.timedelta(days=999))
    w = types.SimpleNamespace(P=P, repo=repo, tmp=tmp_path, lines=[])

    def setup(T=0.50, C=0.60, rc5=(0.48, 0.60), base=0.40, base9=0.40, mal=5, rc5_mal=0, line=GOOD):
        P["RULES_COMMIT"] = repo(line)
        g.RC5_AGG.write_text(json.dumps(agg(g.RC5, g.CKPT / g.RC5 / "export", *rc5, mal=rc5_mal)))
        P["RC5_AGG_SHA256"] = g.sha256_file(g.RC5_AGG)
        for run, (model, th, passes) in g.look_runs().items():
            t_ = T if run == g.RUN else base if "27b" in run else base9
            (g.DEV_SCORES / f"{run}{g.DEV_TAG}.json").write_text(
                json.dumps(agg(run, model, t_, C if 2 in passes else None, mal if run == g.RUN else 0, think=th == "on")))
            (g.RECORDS / f"dev_{run}.json").write_text(json.dumps({
                "model": str(model), "thinking": th, "vllm": "0.19.1", "wrapper_sha256": g.sha256_file(Path(e.__file__)),
                "engine": {**e.SETTINGS, "max_model_len": 16384, "dtype": "bfloat16", "seed": 0}}))
        pre = {"status": "LOOK_AUTHORIZED", "rules": g.rules(P=P), "code": {"commit": "c0de"}}
        (g.GATE_DIR / "prelook.json").write_text(json.dumps(g.v95().to_json(pre)))
        sha = g.sha256_file(g.GATE_DIR / "prelook.json")
        stamp = t[0].strftime("%Y-%m-%dT%H:%M:%S")
        ends = " ".join(f"sha256[{r}]={g.sha256_file(g.DEV_SCORES / f'{r}{g.DEV_TAG}.json')}" for r in g.look_runs())
        ids = f"prelook_sha256={sha} eval_tree={g.EVAL_TREE} code=c0de"
        w.lines = [f"{stamp}\t{g.LOOK_CALLER}\tT2-27B-LOOK-START run={g.RUN} {ids}",
                   f"{stamp}\t{g.LOOK_CALLER}\tT2-27B-LOOK-END run={g.RUN} rc=0 {ends}"]
        w.ids, w.stamp = ids, stamp

    def decide(lines=None):
        g.DEV_ACCESS_LOG.write_text("\n".join(w.lines if lines is None else lines) + "\n")
        rec, rc = g.final()
        return rec["status"], rc, rec
    w.setup, w.decide = setup, decide
    return w


def lead(T, C, base, T9, C9, base9):
    return g.s2(F(str(T)), F(str(C)), F(str(base))) - g.s2(F(str(T9)), F(str(C9)), F(str(base9)))


def test_final_adopts_and_records_once(look):
    look.setup()
    st, rc, rec = look.decide()
    assert (st, rc) == ("ADOPTED", 0)
    d = json.loads((g.GATE_DIR / "final.json").read_text())
    assert d["T_base"]["Qwen3.8-27B"] == {"d": 0.4, "n": 0.4} and d["dev"][g.RUN]["T"] == 0.5
    with pytest.raises(g.Refused, match="once"):
        look.decide()


@pytest.mark.parametrize("kw,ok", [({}, True), ({"T": 0.4811}, False), ({"mal": 6}, False), ({"mal": 5}, True),
                                   ({"T": 0.4811, "rc5": (0.4811, 0.6)}, False), ({"base": 0.45}, False)])
def test_final_bars(look, kw, ok):
    look.setup(**kw)
    assert look.decide()[0] == ("ADOPTED" if ok else "NOT_ADOPTED")


def test_the_older_leads_are_stricter(look):
    # S2 lead of about 0.0079 in both modes: enough for the proposed bars, not for Dec 20's
    kw = {"T": 0.4927, "C": 0.6}
    assert F(5, 1000) < lead(0.4927, 0.6, 0.40, 0.48, 0.6, 0.40) < F(1, 100)
    look.setup(**kw)
    assert look.decide()[0] == "ADOPTED"
    (g.GATE_DIR / "final.json").unlink()
    look.setup(**kw, line={**GOOD, "s2_lead": [0.010, 0.010]})
    assert look.decide()[0] == "NOT_ADOPTED"


def test_s2_bar_is_exact_at_the_lead():
    X, R, b = {"T": F(1, 2), "C": F(1, 2)}, {"T": F(49, 100), "C": F(1, 2)}, {"d": F(2, 5), "n": F(2, 5)}
    d = g.s2(X["T"], X["C"], b["d"]) - g.s2(R["T"], R["C"], b["d"])
    assert g.s2_bar(X, R, b, b, {"d": d, "n": d})["passed"]
    assert not g.s2_bar(X, R, b, b, {"d": d + F(1, 10**9), "n": d})["passed"]
    assert not g.s2_bar(X, R, b, b, {"d": d, "n": d + F(1, 10**9)})["passed"]


def test_final_refuses_a_look_that_is_not_one_look(look):
    look.setup()
    a, b = look.lines
    resumed = [a, f"{look.stamp}\t{g.LOOK_CALLER}\tT2-27B-LOOK-RESUME run={g.RUN} {look.ids}", b]
    for lines in ([a], [b], [a, a, b], [a, b, b], [b, a], [a.replace("code=c0de", "code=0"), b], [a, b.replace("rc=0", "rc=1")],
                  [a, b.replace("sha256[t2b_stock_qwen38_27b_think]=", "sha256[t2b_stock_qwen38_27b_think]=0")]):
        with pytest.raises(g.Refused):
            look.decide(lines)
    assert look.decide(resumed)[2]["look"]["resumed"] == 1


def test_final_refuses_a_changed_or_wrong_aggregate(look):
    look.setup()
    look.P["RC5_AGG_SHA256"] = "0" * 64
    with pytest.raises(g.Refused, match="pinned"):
        look.decide()
    look.setup()
    f = g.RECORDS / f"dev_{g.STOCK9['n']}.json"
    d = json.loads(f.read_text())
    d["engine"]["max_num_seqs"] = 128
    f.write_text(json.dumps(d))
    with pytest.raises(g.Refused, match="wrapper settings"):
        look.decide()
    look.setup()
    monkey = json.loads((g.DEV_SCORES / f"{g.RUN}{g.DEV_TAG}.json").read_text())
    monkey["pass1"]["unjudged"] = 1
    (g.DEV_SCORES / f"{g.RUN}{g.DEV_TAG}.json").write_text(json.dumps(monkey))
    with pytest.raises(g.Refused, match="END line"):
        look.decide()


def test_final_after_the_cutoff_abandons(look, monkeypatch):
    look.setup()
    monkeypatch.setattr(g, "CUTOFF", T0)
    assert look.decide()[:2] == ("ABANDONED", 10)


def test_equal_to_rc5():
    og = g.v95().og()
    a = agg(g.RC5, "m", 0.5, 0.5)
    proto = {"field_judge_version": og.FACT_JUDGE_VERSION, "pass1_container": "c", "pass1_answer_key": "k", "max_new_tokens": 4096,
             "max_model_len": 16384}
    assert g.equal_to_rc5(a, "0.19.1", proto, og.DEV_SNAPSHOT) == []
    assert g.equal_to_rc5(a, "0.20.0", proto, og.DEV_SNAPSHOT) == ["vLLM"]
    assert g.equal_to_rc5(a, "0.19.1", {**proto, "field_judge_version": {}}, og.DEV_SNAPSHOT) == ["judge version"]
    assert g.equal_to_rc5(a, "0.19.1", proto, "other") == ["dev revision"]
    assert "vLLM" in g.equal_to_rc5({**a, "settings": {}}, "0.19.1", proto, og.DEV_SNAPSHOT)


def test_check_record_names_settings_and_prints_no_number(look, monkeypatch, capsys):
    look.setup(rc5=(0.4321, 0.6789))
    og = g.v95().og()
    proto = {"field_judge_version": og.FACT_JUDGE_VERSION, "pass1_container": "c", "pass1_answer_key": "k", "max_new_tokens": 4096,
             "max_model_len": 16384}
    monkeypatch.setattr(g, "protocol", lambda: proto)
    monkeypatch.setattr(g, "installed_vllm", lambda: "0.19.1")
    assert g.main(["check-record"]) == 0
    monkeypatch.setattr(g, "installed_vllm", lambda: "0.20.0")
    assert g.main(["check-record"]) == 2
    look.P["RC5_AGG_SHA256"] = "0" * 64
    assert g.main(["check-record"]) == 2
    out = "".join(capsys.readouterr())
    assert "vLLM" in out and "4321" not in out and "6789" not in out


# --- LA-5 ----------------------------------------------------------------------------------------------------------------------------
def n2(look, T, C, status="ADOPTED"):
    f = g.DEV_SCORES / f"{g.N2_RUN}{g.DEV_TAG}.json"
    f.write_text(json.dumps(agg(g.N2_RUN, g.CKPT / g.N2_RUN / "export", T, C)))
    r = look.tmp / "n2_final.json"
    r.write_text(json.dumps({"candidate": "N2", "status": status, "dev": {g.N2_RUN: {"sha256": g.sha256_file(f)}}}))
    return r


@pytest.mark.parametrize("T,C,status,ships", [(0.48, 0.6, "ADOPTED", "27B-a"), (0.499, 0.6, "ADOPTED", "N2"), (0.55, 0.6, "ADOPTED", "N2"),
                                              (0.55, 0.6, "NOT_ADOPTED", "27B-a")])
def test_compare_n2(look, T, C, status, ships):
    look.setup()
    look.decide()
    rec, rc = g.compare_n2("none", n2(look, T, C, status))
    assert rec["ships"] == ships and rc == (0 if ships == "27B-a" else 10)
    with pytest.raises(g.Refused, match="once"):
        g.compare_n2("none", n2(look, T, C, status))


def test_compare_n2_refusals_and_27b_b(look):
    look.setup()
    with pytest.raises(g.Refused):
        g.compare_n2("none", n2(look, 0.48, 0.6))                         # 27B-a is not decided
    look.decide()
    with pytest.raises(g.Refused, match="not decided"):
        g.compare_n2("none", n2(look, 0.48, 0.6, "LOOK_AUTHORIZED"))
    r = n2(look, 0.48, 0.6)
    (g.DEV_SCORES / f"{g.N2_RUN}{g.DEV_TAG}.json").write_text("{}")
    with pytest.raises(g.Refused, match="aggregate"):
        g.compare_n2("none", r)
    (g.CHAIN_B / "state").mkdir()
    (g.CHAIN_B / "state" / "attempt_1").touch()
    with pytest.raises(g.Refused, match="27B-b"):
        g.compare_n2("none", n2(look, 0.48, 0.6))
    f, fb = look.tmp / "b.json", look.tmp / "fb.json"
    f.write_text("{}")
    fb.write_text(json.dumps({"status": "ADOPTED", "run": "sft_t2_27b_v96a_mlp", "dev": {
        "sft_t2_27b_v96a_mlp": {"file": str(f), "sha256": g.sha256_file(f), "T": 0.52, "C": 0.6}}}))
    assert g.compare_n2(str(fb), n2(look, 0.499, 0.6))[0]["ships"] == "27B-b"


# --- the job --------------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def job(monkeypatch, tmp_path):
    for k, v in dict(STATE="state", LOG_DIR="logs", STOP="STOP", LOAN="loan", TRAIN_LOCK="chain/state/TRAINING.lock", CODE="").items():
        monkeypatch.setattr(s, k, tmp_path / v)
    monkeypatch.setattr(g, "CHAIN", tmp_path / "chain")
    monkeypatch.setattr(g, "CHAIN_B", tmp_path / "chain27b")
    monkeypatch.setattr(s, "GPU_LOCKS", tmp_path / "locks")
    monkeypatch.setattr(s, "GPU0_LOCKS", [tmp_path / "other" / "gpu0.lock", tmp_path / "absent" / "gpu0.lock"])
    monkeypatch.setattr(s, "POLL", 0.05)
    monkeypatch.setattr(s, "EMPTY_GAP", 0)
    monkeypatch.setattr(s, "GRACE", 1)
    monkeypatch.setattr(s, "command", lambda a: ["bash", "-c", a[0]])
    monkeypatch.setattr(g, "now", lambda: T0)
    mem = {i: (1553, [77]) for i in s.LOANED} | {0: (4, [])}
    monkeypatch.setattr(s, "gpu_state", lambda i: mem[i])
    monkeypatch.setattr(s, "reservation", lambda: 77)
    (tmp_path / "chain" / "state").mkdir(parents=True)
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "gpu0.lock").touch()
    s.TRAIN_LOCK.touch()
    return types.SimpleNamespace(mem=mem, tmp=tmp_path, free=lambda: (tmp_path / "chain/state/gpus_free").touch())


def step(job, name, cmd, **kw):
    return s.Step(name, [cmd], job.tmp / f"{name}.log", **kw)


def test_steps_run_in_order_one_per_gpu_and_resume(job):
    out = job.tmp / "out"
    steps = [step(job, "a", f"echo a$CUDA_VISIBLE_DEVICES >> {out}"), step(job, "b", f"echo b >> {out}", after=("a",)),
             step(job, "c", f"echo secret; echo c$CUDA_VISIBLE_DEVICES >> {out}", after=("b",), gpu=False, quiet=True)]
    s.run_steps(steps, s.Gpus([0]))
    assert out.read_text().split() == ["a0", "b", "c"] and "secret" not in (job.tmp / "c.log").read_text()
    s.run_steps(steps, s.Gpus([0]))
    assert out.read_text().split() == ["a0", "b", "c"]


def test_a_step_is_retried_once(job):
    flag = job.tmp / "flag"
    s.run_steps([step(job, "x", f"[ -e {flag} ] || {{ touch {flag}; exit 1; }}")], s.Gpus([0]))
    with pytest.raises(RuntimeError, match="twice"):
        s.run_steps([step(job, "y", f"echo y >> {flag}; exit 1")], s.Gpus([0]))
    assert flag.read_text().split() == ["y", "y"]
    assert not (s.STATE / "y.done").exists()


def test_stop_ends_only_our_steps(job):
    pid = job.tmp / "pid"
    other = subprocess.Popen(["sleep", "60"])
    try:
        with pytest.raises(s.Stopped):
            s.run_steps([step(job, "long", f"sleep 60 & echo $! > {pid}; touch {s.STOP}; wait")], s.Gpus([0]))
        child = Path(f"/proc/{pid.read_text().strip()}/stat")             # the step's own child process ends with it
        assert other.poll() is None and (not child.exists() or child.read_text().split()[2] == "Z")
        assert not (s.STATE / "long.done").exists()
    finally:
        other.kill()


def test_loaned_gpus_need_every_condition(job, monkeypatch):
    G = s.Gpus([3, 4, 5, 6])
    with pytest.raises(s.Stopped, match="not over"):
        G.acquire()
    job.free()
    with pytest.raises(s.Stopped, match="TRAINING.lock"):
        G.acquire()
    H = s.Gpus([3, 4, 5, 6], hold=True)
    H.acquire()                                                           # --hold takes the lock itself
    assert s.lock_held(s.TRAIN_LOCK) and G.problem() is None
    with pytest.raises(s.Stopped, match="another job"):
        G.acquire()
    H.release()
    assert not s.lock_held(s.TRAIN_LOCK)
    job.mem[4] = (30000, [77, 99])
    with pytest.raises(s.Stopped, match="GPU 4"):
        s.Gpus([3, 4], hold=True).acquire()
    monkeypatch.setattr(s, "reservation", lambda: None)
    assert "reservation" in G.problem()
    monkeypatch.setattr(g, "now", lambda: s.END_LOAN)
    assert "clock" in G.problem() and s.Gpus([0]).problem() is None
    with pytest.raises(g.Refused, match="did not give"):
        G.permitted({"gpus_3_6": False})
    s.Gpus([0]).permitted({"gpus_3_6": False})
    for ids in ([0, 3], [1], [], [3, 3], [7]):
        with pytest.raises(g.Refused):
            s.Gpus(ids)


def test_no_look_on_the_loaned_gpus_that_the_hold_would_cut_off(job, monkeypatch):
    """hold36.sh lets go of GPUs 3-6 on Wed 17:00 if 27B-b was not launched: a look must end before that"""
    job.free()
    hold = s.take(s.TRAIN_LOCK)                                           # the hold job's
    G, at = s.Gpus([3, 4, 5, 6]), lambda h, m=0: dt.datetime(2026, 12, 23, h, m, tzinfo=g.CET)
    monkeypatch.setattr(s, "record_status", lambda p: {"prelook": "LOOK_AUTHORIZED"}.get(p))
    monkeypatch.setattr(g, "DEV_ACCESS_LOG", job.tmp / "access.log")
    monkeypatch.setattr(s, "gate", lambda *a: (_ for _ in ()).throw(RuntimeError("the look goes on")))
    assert G.deadline() == at(17) and s.Gpus([0]).deadline() == g.CUTOFF
    monkeypatch.setattr(g, "now", lambda: at(14, 31))
    with pytest.raises(g.Refused, match="2.5 h left on these GPUs"):
        s.look(G)
    monkeypatch.setattr(g, "now", lambda: at(14, 30))
    with pytest.raises(RuntimeError, match="goes on"):
        s.look(G)
    monkeypatch.setattr(g, "now", lambda: at(17))
    assert "clock" in G.problem()
    (g.CHAIN_B / "state").mkdir(parents=True)
    (g.CHAIN_B / "state" / "attempt_1").touch()                           # launched: the hold stays until the loan's end
    assert G.deadline() == s.END_LOAN and G.problem() is None
    (g.CHAIN_B / "state" / "attempt_1").unlink()
    H = s.Gpus([3, 4, 5, 6], hold=True)
    H.hold_loan()
    assert H.deadline() == at(17)                                         # --hold, but the lock is the hold job's
    hold.close()
    H.hold_loan()
    assert H.deadline() == s.END_LOAN
    H.release()


def test_gpu0_respects_the_older_locks(job):
    theirs = s.take(job.tmp / "other" / "gpu0.lock")
    G = s.Gpus([0])
    with pytest.raises(s.Stopped, match="another job"):
        G.acquire()
    G.release()
    theirs.close()
    G.acquire()
    assert not (job.tmp / "absent").exists()                              # another job's lock file is never created
    G.release()


def test_run_refuses_without_approval(job, monkeypatch, capsys):
    monkeypatch.setattr(g, "pins", lambda: {"RULES_COMMIT": "TO_FILL"})
    monkeypatch.setattr(s, "run_steps", lambda *a: pytest.fail("a step was started"))
    for ph in ("own", "look", "all"):
        assert s.main(["run", "--phase", ph, "--gpus", "0"]) == 2
    assert "not recorded" in capsys.readouterr().out


def test_look_needs_authorization_time_and_ends_with_sums(job, monkeypatch):
    for k in ("GATE_DIR", "DEV_SCORES"):
        monkeypatch.setattr(g, k, job.tmp / k)
        (job.tmp / k).mkdir()
    monkeypatch.setattr(g, "DEV_ACCESS_LOG", job.tmp / "access.log")
    monkeypatch.setattr(g, "pins", lambda: {"JUDGE_SNAPSHOT": "/j"})
    ran, calls = [], []

    def gate(*a):
        calls.append(a[0])
        if a[0] == "final":
            (g.GATE_DIR / "final.json").write_text('{"status": "ADOPTED"}')
        return 0, {"started": "START" in (g.DEV_ACCESS_LOG.read_text() if g.DEV_ACCESS_LOG.exists() else ""), "prelook_sha256": "p",
                   "eval_tree": "t", "code": "c"}
    monkeypatch.setattr(s, "gate", gate)

    def run(steps, gpus):
        ran.append([x.name for x in steps])
        if len(ran) == 1:
            raise s.Stopped("test")
        for r in g.look_runs():
            (g.DEV_SCORES / f"{r}{g.DEV_TAG}.json").write_text(r)
    monkeypatch.setattr(s, "run_steps", run)
    with pytest.raises(g.Refused, match="authorized"):
        s.look(s.Gpus([0]))
    (g.GATE_DIR / "prelook.json").write_text('{"status": "LOOK_AUTHORIZED"}')
    monkeypatch.setattr(g, "now", lambda: g.CUTOFF - dt.timedelta(hours=3))
    with pytest.raises(g.Refused, match="h left"):
        s.look(s.Gpus([0]))
    assert not calls and not g.DEV_ACCESS_LOG.exists()
    monkeypatch.setattr(g, "now", lambda: T0)
    with pytest.raises(s.Stopped):
        s.look(s.Gpus([0]))
    assert s.look(s.Gpus([0])) == 0 and calls == ["look-check", "look-check", "final"]
    L = [x for _, x in g.look_lines()]
    assert [x.split()[0].rsplit("-", 1)[1] for x in L] == ["START", "RESUME", "END"]
    assert g.field(L[-1], f"sha256[{g.RUN}]") == g.sha256_file(g.DEV_SCORES / f"{g.RUN}{g.DEV_TAG}.json")
    assert s.look(s.Gpus([0])) == 0 and len(ran) == 2                     # decided: nothing runs again


def test_look_steps_cover_la3(monkeypatch):
    monkeypatch.setattr(g, "pins", lambda: {"JUDGE_SNAPSHOT": "/j"})
    st = {x.name: x for x in s.look_steps()}
    assert sum(n.startswith("look_infer") for n in st) == 5 and [n for n in st if "judge_meta" in n] == [f"look_judge_meta_{g.RUN}"]
    for r, (m, th, ps) in g.look_runs().items():
        a = st[f"look_infer_{r}"].args
        assert a[1] == "tools.t2_27b.engine27" and a[a.index("--thinking") + 1] == th and str(m) in a
        assert a[a.index("--passes") + 1:] == [str(p) for p in ps] and st[f"look_score_{r}"].quiet
        assert st[f"look_judge_{r}"].args[1] == "eval.harness_replica.sanity.dev_score"       # the judge is not wrapped
    assert g.look_runs()[g.RUN][0] == g.SERVED != g.CKPT / g.RUN / "export"


def test_deploy_and_the_code_check(monkeypatch, tmp_path):
    """The archive of a commit is the code; any edit in it is refused. In a small repository of its own."""
    r = tmp_path / "main"
    for f in ("eval/a.py", "tools/t2_27b/gate27.py", "envs/train/env.sh"):
        (r / f).parent.mkdir(parents=True, exist_ok=True)
        (r / f).write_text(f)

    def git(*a):
        return subprocess.run(["git", "-C", str(r), "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True, capture_output=True,
                              text=True).stdout.strip()
    git("init", "-q")
    git("add", ".")
    git("commit", "-qm", "x")
    j = tmp_path / "j"
    j.mkdir()
    for m, k, v in ((g, "GITREPO", r), (s, "MAIN", r), (g, "J27", j), (g, "GATE_DIR", j / "gate"), (g, "REPO", j / "code"),
                    (g, "EVAL_TREE", git("rev-parse", "HEAD:eval")), (g, "CODE_PATHS", ("eval", "tools/t2_27b", "envs/train/env.sh"))):
        monkeypatch.setattr(m, k, v)
    with pytest.raises(g.Refused, match="not the archived code"):
        g.check_code()
    assert s.deploy("HEAD") == 0 and g.check_code()["commit"] == git("rev-parse", "HEAD")
    (j / "code" / "eval" / "extra.py").touch()
    with pytest.raises(g.Refused, match="extra.py"):
        g.check_code()
    (j / "code" / "eval" / "extra.py").unlink()
    (j / "code" / "tools/t2_27b/gate27.py").write_text("edited")
    with pytest.raises(g.Refused, match="gate27.py"):
        g.check_code()
    git("commit", "-qm", "y", "--allow-empty")
    assert s.deploy("HEAD") == 0 and g.check_code()                       # before scoring: replaced, the old one is kept
    (j / "gate").mkdir()
    (j / "gate" / "begin.json").touch()
    git("commit", "-qm", "z", "--allow-empty")
    with pytest.raises(g.Refused, match="has begun"):
        s.deploy("HEAD")


def test_children_get_no_tokens(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "x")
    env = s.child_env(3)
    assert "HF_TOKEN" not in env and env["CUDA_VISIBLE_DEVICES"] == "3" and s.child_env(None)["CUDA_VISIBLE_DEVICES"] == ""
