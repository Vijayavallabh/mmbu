"""eval/harness_replica/sanity/dev_examples.py: the three dev-set examples of a package's MMBU_EVAL.md. A synthetic dev
snapshot in tmp_path stands in for the quarantine (no quarantined file is read), with a synthetic package folder and a
fake runner instead of vLLM (no GPU): the selection rule (no detection items, three task types, stable replies only,
fewest tokens first, the fixed hash order), the output document and its refusals, and the document's use by
package.submission --dev-examples, after which validate_submission --final passes."""
from __future__ import annotations

import json
import stat

import pytest
from PIL import Image

from eval.harness_replica.prompts import pass1_messages
from eval.harness_replica.run_official import with_image
from eval.harness_replica.sanity import dev_access as A
from eval.harness_replica.sanity import dev_examples as X
from eval.harness_replica.sanity import dev_score as D
from package import submission as S
from package.validate_submission import validate
from tests.test_model_card import REGISTRY, _meta, _tables
from tests.test_submission import TEMPLATE, _dry, _export

SHA = "cf3445ebef3544cb974ee48926554502da9efa38"
TAG = "@" + SHA[:12]
TASKS = {"c": "classification | tumour type", "k": "counting | cells",
         "s": "classification | fine-grained (from segmentation) | organ",
         "d": "classification | fine-grained (from detection) | lesion", "o": "object detection | polyp"}
GROUP = {"c": "classification", "k": "counting", "s": "fine-grained (from segmentation)",
         "d": "fine-grained (from detection)", "o": "object detection"}
VERSIONS = {"vllm": "0.32.0", "transformers": "5.19.0", "torch": "2.13.0", "tokenizers": "0.23.3",
            "flashinfer-python": "0.7.0.post1"}


def _record(uid: str, kind: str, **kw) -> dict:
    rec = {"unique_id": uid, "task": TASKS[kind], "question": f"What does image {uid} show?", "answer": "gold-not-read",
           "options": "", "file_name": f"images/{uid}.png", "metadata_modality": "x-ray imaging",
           "metadata_submodality": "", "metadata_specimen": "", "metadata_body_part": "chest", "metadata_stain": "",
           "metadata_medical_domain": "['Radiology']"}
    rec.update(kw)
    return rec


@pytest.fixture
def dev(tmp_path, monkeypatch):
    """A side-by-side snapshot TAG in a fake quarantine: 4 classification, 3 counting, 3 + 3 fine-grained and 3
    detection items, each with its own image size (the fake runner tells the items apart by it)."""
    q = tmp_path / "quarantine"
    monkeypatch.setattr(A, "DEV", q)
    monkeypatch.setattr(D, "DEV", q)
    monkeypatch.setattr(D, "ROOT", q / "mmbu-public")          # restored after the test (generate switches it)
    root = q / ("mmbu-public" + TAG)
    (root / "images").mkdir(parents=True)
    recs = [_record(f"{k}{i}", k) for k, n in (("c", 4), ("k", 3), ("s", 3), ("d", 3), ("o", 3)) for i in range(n)]
    (root / "metadata.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    sizes = {}
    for i, r in enumerate(recs):
        size = (16 + i, 12)
        Image.new("RGB", size, (i, 2 * i, 3)).save(root / r["file_name"])
        sizes[size] = r["unique_id"]
    return {"q": q, "root": root, "records": recs, "sizes": sizes}


class FakeRunner:
    """vLLM stand-in: a reply per item (found by its image size) and pass, with `tokens[uid]` generated tokens; the
    batched reply differs for uids in unstable1 / unstable2 (Pass 1 / Pass 2), finish_reason is 'length' for uids in
    truncated, and replies[(uid, pass)] overrides a reply's text."""

    def __init__(self, sizes, tokens=None, unstable1=(), unstable2=(), truncated=(), replies=None):
        self.sizes, self.tokens = sizes, dict(tokens or {})
        self.unstable1, self.unstable2, self.truncated = set(unstable1), set(unstable2), set(truncated)
        self.replies, self.calls, self.seen = dict(replies or {}), [], []

    def _reply(self, conv, batched: bool) -> X.Reply:
        uid = self.sizes[conv[-1]["content"][0]["image_pil"].size]
        p = 1 if conv[0]["role"] == "system" else 2
        self.seen.append((uid, p, batched))
        text = self.replies.get((uid, p), json.dumps({"final_answer": f"answer {uid}", "rationale": "r"}) if p == 1
                                else json.dumps({"predicted_metadata": {"modality": "x-ray imaging"},
                                                 "perception_rationale": "r"}))
        if batched and uid in (self.unstable1 if p == 1 else self.unstable2):
            text += " "
        return X.Reply(text, self.tokens.get(uid, 30) + p, "length" if uid in self.truncated else "stop")

    def batch(self, convs):
        self.calls.append(("batch", len(convs)))
        return [self._reply(c, True) for c in convs]

    def one(self, conv):
        self.calls.append(("one", 1))
        return self._reply(conv, False)

    def info(self):
        return {"versions": dict(VERSIONS), "gpu": "NVIDIA H100 80GB HBM3", "engine_args": {"seed": 0},
                "chat_kwargs": {"chat_template_kwargs": {"enable_thinking": False}}, "deviations": [],
                "sampling": {"temperature": 0.0, "max_tokens": 4096, "n": 1, "seed": 0}, "env": {}}

    def close(self):
        self.calls.append(("close", 0))


@pytest.fixture
def package(tmp_path):
    exp = _export(tmp_path / "export")
    out = tmp_path / "release" / "pkg"
    rep = S.build(exp, out, base="Qwen/Qwen3.5-0.8B", team_name="Mithrl")
    assert rep["ok"], rep["errors"]
    return exp, out


def _out(tmp_path):
    return tmp_path / "release" / "pkg_work" / "dev_examples.json"


# ---- the selection rule ----------------------------------------------------------------------------------------------
def test_rule_no_detection_three_types_stable_only_fewest_tokens(dev, package, tmp_path):
    _, pkg = package
    # c3 is the shortest classification item but unstable in Pass 1, k0 the shortest counting item but truncated; c1 and
    # c2 tie, so the hash order decides; detection items would be shortest of all but are never probed
    tokens = {"c0": 30, "c1": 12, "c2": 12, "c3": 5, "k0": 8, "k1": 20, "k2": 25, "s0": 40, "s1": 50, "s2": 45,
              "d0": 15, "d1": 16, "d2": 17, "o0": 1, "o1": 1, "o2": 1}
    run = FakeRunner(dev["sizes"], tokens, unstable1={"c3"}, truncated={"k0"})
    doc = X.generate(pkg, SHA, _out(tmp_path), runner=run)
    tie = min(("c1", "c2"), key=X.order_key)
    assert [e["dev_item_id"] for e in doc["examples"]] == [tie, "d0", "k1"]
    assert [e["task_type"] for e in doc["examples"]] == ["classification", "fine-grained (from detection)", "counting"]
    assert not [u for u, *_ in run.seen if u.startswith("o")]                              # detection never probed
    assert run.calls[:2] == [("batch", 13), ("batch", 13)] and run.calls[2:] == [("one", 1)] * 26
    assert {(u, p) for u, p, b in run.seen if b} == {(u, p) for u, p, b in run.seen if not b}  # each request twice
    sel = doc["selection"]
    assert sel["probed"] == {"items": 13, "by_task_type": {"classification": 4, "counting": 3,
                                                           "fine-grained (from detection)": 3,
                                                           "fine-grained (from segmentation)": 3}}
    assert sel["stable"]["items"] == 11 and sel["batched_equals_one_at_a_time"] == {"pass1": "12/13", "pass2": "13/13"}
    assert sel["ended_on_stop"] == "12/13"


def test_probe_takes_the_first_items_of_each_type_in_the_hash_order(dev, package, tmp_path, monkeypatch):
    _, pkg = package
    monkeypatch.setattr(X, "PROBE_PER_TYPE", 2)
    run = FakeRunner(dev["sizes"])
    X.generate(pkg, SHA, _out(tmp_path), runner=run)
    probed = {u for u, *_ in run.seen}
    for kind, n in (("c", 4), ("k", 3), ("s", 3), ("d", 3)):
        assert probed & {f"{kind}{i}" for i in range(n)} == set(sorted((f"{kind}{i}" for i in range(n)),
                                                                       key=X.order_key)[:2])
    assert run.calls[0] == ("batch", 8)


def test_fewer_than_three_stable_task_types_fill_from_the_shortest_stable_items(dev, package, tmp_path):
    _, pkg = package
    others = {f"{k}{i}" for k in "ksd" for i in range(3)}
    tokens = {"c0": 9, "c1": 7, "c2": 30, "c3": 7}
    doc = X.generate(pkg, SHA, _out(tmp_path), runner=FakeRunner(dev["sizes"], tokens, unstable2=others))
    first = min(("c1", "c3"), key=X.order_key)
    second = ({"c1", "c3"} - {first}).pop()
    assert [e["dev_item_id"] for e in doc["examples"]] == [first, second, "c0"]


def test_fewer_than_three_stable_items_write_nothing(dev, package, tmp_path):
    _, pkg = package
    unstable = {r["unique_id"] for r in dev["records"]} - {"c0", "k0"}
    with pytest.raises(SystemExit, match="only 2 of 13 probed dev items are stable"):
        X.generate(pkg, SHA, _out(tmp_path), runner=FakeRunner(dev["sizes"], unstable1=unstable))
    assert not _out(tmp_path).exists()


def test_unpublishable_texts_are_left_out(dev, package, tmp_path):
    """Items whose request would put a placeholder or private-reference string into MMBU_EVAL.md never enter the pool
    (even one that only JSON escaping makes: a tab before 'odo' shows as '\\todo'), and replies holding one are not
    stable."""
    _, pkg = package
    recs = dev["records"]
    recs[0]["question"] = "Is the TODO marker visible?"
    recs[1]["question"] = "Compare with /home/someone/scan.png"
    recs[2]["question"] = "Is there an\todontogenic cyst?"
    (dev["root"] / "metadata.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    run = FakeRunner(dev["sizes"], replies={("k0", 1): '{"final_answer": "TBD"}'})
    doc = X.generate(pkg, SHA, _out(tmp_path), runner=run)
    assert not {"c0", "c1", "c2"} & {u for u, *_ in run.seen}
    assert "k0" in {u for u, *_ in run.seen} and "k0" not in [e["dev_item_id"] for e in doc["examples"]]
    assert doc["selection"]["stable"]["items"] == 9


# ---- the output document ---------------------------------------------------------------------------------------------
def test_document_records_requests_replies_and_provenance(dev, package, tmp_path):
    _, pkg = package
    out = _out(tmp_path)
    doc = X.generate(pkg, SHA, out, runner=FakeRunner(dev["sizes"], {"c1": 1, "k1": 2, "d1": 3}))
    assert json.loads(out.read_text()) == doc and stat.S_IMODE(out.stat().st_mode) == 0o600
    assert doc["schema"] == X.SCHEMA == S.DEV_EXAMPLES_SCHEMA and S.dev_examples_problems(doc) == []
    assert doc["weights_sha256"] == S.weights_sha256(pkg) and list(doc["weights_sha256"]) == ["model.safetensors"]
    assert doc["yaml"]["team_name"] == "Mithrl" and doc["yaml"]["max_new_tokens"] == 4096
    assert doc["dev_snapshot"] == {"commit": SHA, "copy": "mmbu-public" + TAG}
    assert doc["runner"]["versions"] == VERSIONS
    sel = doc["selection"]
    assert sel["rule"] == X.RULE and len(sel["rule_sha256"]) == 64 and sel["summary"] == X.SUMMARY
    assert sel["probe_per_type"] == 16 and sel["excluded_task_types"] == ["object detection"]
    e = doc["examples"][0]
    assert (e["dev_item_id"], e["task_type"], e["image_file_name"]) == ("c1", "classification", "c1.png")
    rec = next(r for r in dev["records"] if r["unique_id"] == "c1")
    p1 = e["pass1"]["messages"]
    assert p1[0] == pass1_messages(rec["question"], rec["task"])[0] and p1[0]["role"] == "system"
    assert p1[1]["content"][0] == {"type": "image", "image": "c1.png"}                 # the image first, by file name
    assert p1[1]["content"][1]["text"].startswith(rec["question"])
    p2 = e["pass2"]
    assert p2["fields"] == ["modality", "body part", "medical domain"] and p2["messages"][0]["role"] == "user"
    assert "Requested metadata fields for this example: modality, body part, medical domain" in \
        p2["messages"][0]["content"][1]["text"]
    assert e["pass1"]["reply"] == json.dumps({"final_answer": "answer c1", "rationale": "r"})
    assert (e["pass1"]["n_tokens"], e["pass2"]["n_tokens"], e["pass2"]["finish_reason"]) == (2, 3, "stop")
    text = out.read_text()
    assert "gold-not-read" not in text and str(dev["root"]) not in text      # no gold answer, no quarantine path


def test_request_record_is_with_image_with_the_file_named():
    msgs = pass1_messages("Q?", "classification | x")
    built = with_image(msgs, "IMAGE")
    rec = X.request_record(msgs, "f.png")
    assert rec[:-1] == built[:-1] and rec[-1]["role"] == built[-1]["role"]
    assert rec[-1]["content"] == [{"type": "image", "image": "f.png"}, built[-1]["content"][1]]
    assert isinstance(msgs[-1]["content"], str) and msgs[-1]["content"].startswith("Q?\n\n")   # input not modified


class _LLM:
    """vllm.LLM stand-in for VllmRunner's calls: chat(), reset_prefix_cache() and llm_engine.reset_encoder_cache()
    (refuse: the prefix reset returns False, as vLLM does while requests hold blocks; without_resets: neither call
    exists)."""

    def __init__(self, refuse: bool = False, without_resets: bool = False):
        self.log, self.refuse = [], refuse
        if without_resets:
            self.reset_prefix_cache = None                    # calling it fails, as on an engine without the call
        else:
            self.llm_engine = type("Engine", (), {"reset_encoder_cache": lambda _: self.log.append("encoder")})()

    def reset_prefix_cache(self):
        self.log.append("prefix")
        return not self.refuse

    def chat(self, convs, sp, use_tqdm=True, **kw):
        self.log.append(("chat", len(convs), sp, use_tqdm, kw))
        return [type("Out", (), {"outputs": [type("C", (), {"text": f"r{i}", "token_ids": [7] * (i + 1),
                                                             "finish_reason": "stop"})()]})() for i in range(len(convs))]


def test_vllm_runner_empties_the_prefix_and_encoder_caches_before_every_call():
    from collections import Counter
    r = X.VllmRunner.__new__(X.VllmRunner)                    # no engine: the calls go to the stand-in
    r.llm, r.sp, r.chat_kw, r.resets = _LLM(), "SP", {"chat_template_kwargs": {"enable_thinking": False}}, Counter()
    assert r.batch([["a"], ["b"]]) == [X.Reply("r0", 1, "stop"), X.Reply("r1", 2, "stop")]
    assert r.one(["c"]) == X.Reply("r0", 1, "stop")
    chat = ("SP", False, r.chat_kw)
    assert r.llm.log == ["prefix", "encoder", ("chat", 2, *chat), "prefix", "encoder", ("chat", 1, *chat)]
    assert r.resets == {"prefix_cache: emptied": 2, "encoder_cache: emptied": 2}
    r.llm, r.resets = _LLM(refuse=True), Counter()
    r.one(["c"])
    assert r.resets == {"prefix_cache: refused": 1, "encoder_cache: emptied": 1}
    r.llm, r.resets = _LLM(without_resets=True), Counter()
    r.one(["c"])
    assert r.resets == {"prefix_cache: unavailable": 1, "encoder_cache: unavailable": 1}
    assert r.llm.log == [("chat", 1, *chat)]


def test_refusals(dev, package, tmp_path):
    exp, pkg = package
    run = FakeRunner(dev["sizes"])
    with pytest.raises(SystemExit, match="inside the package folder"):
        X.generate(pkg, SHA, pkg / "dev_examples.json", runner=run)
    with pytest.raises(SystemExit, match="inside the dev quarantine"):
        X.generate(pkg, SHA, dev["q"] / "dev_examples.json", runner=run)
    with pytest.raises(SystemExit, match="40-hex"):
        X.generate(pkg, SHA[:12], _out(tmp_path), runner=run)
    yml = (pkg / "mmbu_eval.yaml").read_text()
    (pkg / "mmbu_eval.yaml").write_text(yml.replace("runner: vllm", "runner: transformers").replace(
        "transformers_version: null", 'transformers_version: "5.19.0"'))
    with pytest.raises(SystemExit, match="vLLM runner only"):
        X.generate(pkg, SHA, _out(tmp_path), runner=run)
    (pkg / "mmbu_eval.yaml").write_text(yml.replace("max_new_tokens: 4096", "max_new_tokens: 9000"))
    with pytest.raises(SystemExit, match="fails package.validate_submission"):
        X.generate(pkg, SHA, _out(tmp_path), runner=run)
    assert not run.calls and not _out(tmp_path).exists()


def test_cli_prints_no_dev_string(dev, package, tmp_path, monkeypatch, capsys):
    _, pkg = package
    runners = []
    monkeypatch.setattr(X, "VllmRunner", lambda repo, y, gpu_mem=None: runners.append(FakeRunner(dev["sizes"]))
                        or runners[-1])
    assert X.main(["--repo", str(pkg), "--snapshot", SHA, "--out", str(_out(tmp_path))]) == 0
    printed = capsys.readouterr().out
    s = json.loads(printed)
    assert set(s) == {"out", "examples", "task_types", "probed", "stable", "batched_equals_one_at_a_time",
                      "dev_snapshot", "weights_sha256", "vllm"}
    assert s["examples"] == 3 and s["probed"] == 13 and s["vllm"] == "0.32.0" and s["out"] == str(_out(tmp_path))
    assert "What does image" not in printed and "answer " not in printed and "images/" not in printed
    assert runners[0].calls[-1] == ("close", 0)                     # the engine is shut down after the probe


# ---- into the package: MMBU_EVAL.md and validate --final -------------------------------------------------------------
def _base(tmp_path, exp):
    base = tmp_path / "base"
    base.mkdir()
    (base / "chat_template.jinja").write_text(TEMPLATE)
    for n in ("preprocessor_config.json", "config.json", "LICENSE"):
        (base / n).write_bytes((exp / n).read_bytes())
    return base


def _card(tmp_path):
    inv, led = _tables(tmp_path / "tables")
    meta = _meta(tmp_path / "full.meta.jsonl", {"ds_by": 3, "ds_cc0": 1})
    return {"meta": [meta], "inventory": inv, "ledger": led, "registry": REGISTRY}


def test_round_trip_fills_mmbu_eval_and_final_validation_passes(dev, tmp_path):
    exp = _export(tmp_path / "export")
    pkg = tmp_path / "release" / "pkg"
    kw = {"base": "Qwen/Qwen3.5-0.8B", "team_name": "Mithrl", "base_dir": _base(tmp_path, exp), "card": _card(tmp_path)}
    assert S.build(exp, pkg, **kw)["ok"]
    doc = X.generate(pkg, SHA, _out(tmp_path), runner=FakeRunner(dev["sizes"]))
    assert not validate(pkg, final=True)["ok"]                                        # still TODO in MMBU_EVAL.md
    rep = S.build(exp, pkg, runtime=_dry(versions=dict(VERSIONS)), text_only=True, dev_examples=doc, **kw)
    assert rep["ok"], rep["errors"]
    final = validate(pkg, final=True)
    assert final["ok"], final["errors"]
    md = (pkg / "MMBU_EVAL.md").read_text()
    assert "TODO" not in md and "Official evaluation image: not tested" in md
    section = md.split("## Dev-set examples with exact expected outputs", 1)[1]
    for e in doc["examples"]:
        assert f", dev item `{e['dev_item_id']}`\n" in section and f"`{e['image_file_name']}`" in section
        for key in ("pass1", "pass2"):
            assert "```json\n" + S.request_json(e[key]["messages"]) + "\n```" in section
            assert "```\n" + e[key]["reply"] + "\n```" in section
