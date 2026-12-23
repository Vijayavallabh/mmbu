"""Tests of the N2/N3 packaging chains (tools/v96/package_n2.sh, package_n3.sh, make_package_chain.sh, tools/v96/pkg/) in
their TEST mode: fake exports, data, decisions and Hub under /home/prachh/work/tmp; no GPU, no training, no dev data, no
Hub. package.submission, validate, param_count, the checks and the freeze run for real on tiny weights. The chains run
from a throwaway clone of this repository that stands for the newdata-v96 worktree."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import yaml

from package import model_card as M
from package import submission as S
from tests.test_submission import TEMPLATE, _base_for, _dry, _export, _mlp_tensors, _scope, _write_st

REPO = Path(__file__).resolve().parents[1]
TMP = Path("/home/prachh/work/tmp/claude-1004/v96_stage2")
TOOLS = Path("/home/prachh/work/mmbu/scratch/rc6_t3/weights_check_v94.py")
pytestmark = pytest.mark.skipif(not TOOLS.is_file() or not TMP.parent.parent.is_dir(), reason="the reviewed tools are not on this machine")
NOW = "2026-12-25T10:00:00+01:00"
OLD = {"acdc_diagnosis": 2, "bbbc048_darkfield": 1, "isic2019": 1, "isic2018_task1_2": 1, "isic2016_task1_3": 1, "cholec80_phase": 1}
NEW = {"zz_new_a": 4, "zz_new_b": 1}
NAME = {"n2": "rc7_t2_9b_v96a_mlp", "n3": "rc7_t3_08b_n3_ascii"}
RUN = {"n2": "sft_t2_9b_v96a_mlp", "n3": "soup_t3_08b_n3"}
PREV = {"n2": "rc5_t2_9b_v94_mlp", "n3": "rc6_t3_08b_f1_ascii"}
SNAP = {"n2": "models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        "n3": "models--Qwen--Qwen3.5-0.8B/snapshots/2fc06364715b967f1860aea9cf38778875588b17"}
STEPS = {"n2": 8, "n3": 9}


def stubs():
    os.environ["V96_TEST"] = "1"
    sys.path.insert(0, str(REPO / "tools/v96/pkg"))
    try:
        import stubs as m
    finally:
        sys.path.pop(0)
        del os.environ["V96_TEST"]
    return m


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def put(p: Path, doc) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(doc if isinstance(doc, str) else json.dumps(doc))
    return p


def git(repo: Path, *args: str) -> str:
    who = ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false"]
    return subprocess.run(["git", "-C", str(repo), *who, *args], check=True, capture_output=True, text=True).stdout.strip()


def bf16(path: Path, embed_rows: int, bump: int = 0) -> None:
    """A tiny 0.8B-like weight file: BF16 but for the two stock FP32 tensors; embedding row i is filled with i + 1."""
    t = {"model.language_model.embed_tokens.weight": np.repeat(np.arange(1, embed_rows + 1, dtype=np.uint16)[:, None], 4, 1) + bump,
         "model.language_model.layers.0.linear_attn.A_log": np.array([0.5, -1.25, 3.0], np.float32),
         "model.language_model.layers.0.linear_attn.norm.weight": np.ones(4, np.float32),
         "model.language_model.layers.0.mlp.weight": np.full((4, 4), 7 + bump, np.uint16),
         "model.visual.patch.weight": np.ones((2, 2), np.uint16)}
    head, blobs, off = {}, [], 0
    for n, a in t.items():
        b = a.tobytes()
        head[n] = {"dtype": "BF16" if a.dtype == np.uint16 else "F32", "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    raw = json.dumps(head).encode()
    path.write_bytes(len(raw).to_bytes(8, "little") + raw + b"".join(blobs))


def trim(d: Path, source: Path, rows: int, bump: int = 0) -> Path:
    _export(d, vocab=rows)
    bf16(d / "model.safetensors", rows, bump)
    put(d / "vocab_remap.json", {"keep": list(range(rows)), "new_vocab_size": rows, "source_rows": 20, "source": str(source)})
    put(d / "trim_report.json", {
        "source": str(source), "margin": "ascii", "margin_ranges": ["U+0020-U+007E printable ASCII"], "kept": rows,
        "source_rows": 20, "source_tokens": 12, "reasons": {},
        "corpus": {"distinct_tokens": 1, "by_source": {}, "sft": [], "msv_exclude": [], "msv_files": []},
        "proofs": {"ok": True, "params": {"source": {"total": 107}, "trimmed": {"total": 27 + 4 * rows}}}})
    return d


def meta(p: Path, counts: dict) -> None:
    put(p, "".join(json.dumps({"sample_id": f"{d}{k}", "dataset_id": d, "task": "metadata" if k == 0 else "x"}) + "\n"
                   for d, n in counts.items() for k in range(n)))


def new_entries(nd: Path, w: Path) -> None:
    """Two made-up entries of the round in the clone's registry, ledger, inventory and shard build: one with an
    earlier-version exclusion list, one without an official split."""
    entries = {"zz_new_a": {"split": {"official": {"train": "train/"}, "use": ["train"], "group_key": "patient_id"},
                            "training_exclude": {"ids_file": "zz_new_a_earlier.json", "pattern": "x", "since": "2026-12-22",
                                                 "reason": "an earlier version of the release used them for validation or test"}},
               "zz_new_b": {"split": {"official": "none", "use": ["train"], "group_key": "video_id"}}}
    put(nd / "data_engine/fetch_lists/zz_new_a_earlier.json", {"ids": ["a1", "a2", "a3"]})
    for d in OLD | NEW:
        put(w / f"v9/shards/{d}/manifest.json", {"dataset_id": d, "samples": 5, "adapter_stats":
                                                {"training_exclude:zz_new_a_earlier.json:groups": 3,
                                                 "training_exclude:isic2016_test_candidates.json:groups": 1}})
    for d, e in entries.items():
        e |= {"id": d, "adapter_args": {}}
        put(nd / f"data_engine/registry/datasets/{d}.yaml", yaml.safe_dump(e))
        phrase = M.build_split_phrase(e, json.loads((w / f"v9/shards/{d}/manifest.json").read_text()))
        for f, row in (("docs/training_data_inventory.csv", {"name": f"Dataset {d}", "mmbu_source_risk": "possible_source",
                                                             "split_used_for_training": phrase}),
                       ("docs/license_ledger.csv", {"name": f"Dataset {d}", "license_url": "https://creativecommons.org/licenses/by/4.0/",
                                                    "license_terms": "CC BY 4.0", "tier": "A", "status": "approved",
                                                    "attribution_text": f"Authors of {d}"})):
            with open(nd / f, newline="") as fh:
                cols = next(csv.reader(fh))
            with open(nd / f, "a", newline="") as fh:
                csv.DictWriter(fh, cols, lineterminator="\n").writerow({"dataset_id": d, "source_url": f"https://example.org/{d}", **row})


def freeze_entry(d: Path, params: int) -> dict:
    return {"dir": str(d), "run": "old", "params": params,
            "files": {p.name: {"sha256": sha(p), "bytes": p.stat().st_size} for p in d.iterdir()}}


class Root:
    """A complete TEST root for one candidate; the chain is deployed by make_package_chain.sh and pinned."""

    def __init__(self, cand: str, n_runs: int = 4, ood: str = "ABSENT"):
        TMP.mkdir(parents=True, exist_ok=True)
        self.paths(cand, Path(tempfile.mkdtemp(prefix=f"package_{cand}_", dir=TMP)))
        (self.w / "ckpt").mkdir(parents=True)
        subprocess.run(["git", "clone", "-q", "--shared", str(REPO), str(self.nd)], check=True, capture_output=True)
        shutil.copytree(REPO / "tools/v96", self.nd / "tools/v96", dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
        put(self.nd / "tools/v96/n_gate.py", "import sys; print(sys.argv)\n")      # the gate is another component
        new_entries(self.nd, self.w)
        git(self.nd, "checkout", "-q", "-B", "newdata-v96")
        git(self.nd, "add", "-A")
        git(self.nd, "commit", "-qm", "round")
        meta(self.w / "sft/v94/full.meta.jsonl", OLD)
        a = self.w / "sft/v96a"
        meta(a / "full.meta.jsonl", OLD | NEW)
        put(a / "full.jsonl", "{}\n")
        man = put(a / "FREEZE_MANIFEST.json", {"verify": {"frozen_full.meta.jsonl_sha256": sha(a / "full.meta.jsonl")}})
        self.round = self.w / "scratch/v96_prep/round"
        put(self.round / "V96A_VERIFIED.json", {"verdict": "PASS", "minimum_wave_ok": True, "manifest_sha256": sha(man), "rows": sum((OLD | NEW).values()),
                                                "new_rows": 5, "d_sha": sha(a / "full.jsonl"), "ready_ids": sorted(NEW)})
        exp = self.w / f"ckpt/{RUN[cand]}/export"
        base = self.r / "hub" / SNAP[cand]
        (self.n3 if cand == "n3" else self.n2)(exp, base, n_runs)
        other = self.rel / "other_track"
        put(other / "f.txt", "x")
        t, o = ("track3", "track2") if cand == "n3" else ("track2", "track3")
        put(self.rel / "FREEZE_FINAL_20261221.json", {
            "kind": "mmbu_final_freeze", "frozen_at": "2026-12-21T10:39:12+01:00", "basis": "old", "gates": {"g": 1},
            "packages": {t: freeze_entry(self.rel / PREV[cand], self.prev_params), o: freeze_entry(other, 1)}})
        put(self.r / "hub/head.json", stubs().head_of(self.rel / PREV[cand]))
        self.deploy_out = self.sh("bash", str(self.nd / "tools/v96/make_package_chain.sh"), cand)
        assert self.deploy_out.returncode == 0, self.deploy_out.stderr
        pins = dict(x.split("=", 1) for x in self.deploy_out.stdout.splitlines())
        self.pin(**pins, V96A_FREEZE_MANIFEST=f"{sha(man)}  {man}", OOD_V3=ood)
        put(self.w / "eval_moe/gate/X/final.json", {"status": "PASSED" if cand == "n2" else "NOT_PASSED", "test": True})  # X never stops N2
        self.adopt(bars={"secret_accuracy": 0.987654})

    def adopt(self, **more) -> None:
        """The gate's two records: the prelook with the sha256 of the decided weights, and the final that names it."""
        w = {"model.safetensors": sha(self.w / f"ckpt/{RUN[self.cand]}/export/model.safetensors")}
        pre = put(self.gate / "prelook.json", {"status": "LOOK_AUTHORIZED", "test": True, "weights": {
            "runs": {RUN["n2"]: w} if self.cand == "n2" else {}, "soups": {RUN["n3"]: {"safetensors": w}} if self.cand == "n3" else {}}})
        put(self.gate / "final.json", {"status": "ADOPTED", "test": True, "prelook_sha256": sha(pre), **more})

    def paths(self, cand: str, root: Path) -> None:
        self.cand, self.r = cand, root
        self.w, self.nd = self.r, self.r / "nd"
        self.rel, self.state = self.w / "release", self.w / f"scratch/coordinator/package_{cand}/chain_state"
        self.chain = self.state.parent / f"package_{cand}.sh"
        self.pkg, self.work = self.rel / NAME[cand], self.rel / f"{NAME[cand]}_work"
        self.gate = self.w / f"eval_v96/gate/{cand.upper()}"
        self.logf = self.w / f"logs/package_{cand}.log"

    def previous(self, exp: Path, base: Path, track: int, **kw) -> None:
        """The current candidate's package, built with the real builder from the v9.4 rows, and its dev examples."""
        out, st = self.rel / PREV[self.cand], stubs()
        y = {**S.YAML_DEFAULTS, "team_name": "Mithrl", "track": track}
        rep = S.build(exp, out, base="Qwen/x", team_name="Mithrl", overrides={"track": track}, base_dir=base, runtime=_dry(versions=st.VERSIONS),
                      card={"meta": [self.w / "sft/v94/full.meta.jsonl"], "shards": self.w / "v9/shards"},
                      dev_examples=st.dev_doc(S.weights_sha256(exp), y), **kw)
        assert rep["ok"], rep["errors"]
        self.prev_params = rep["params"]["total"]
        name = PREV["n3"] if self.cand == "n3" else "rc4_t2_9b_v94_mlp"
        put(self.rel / f"{name}_work/dev_examples.json", st.dev_doc(S.weights_sha256(exp), y))

    def base(self, base: Path, exp: Path) -> None:
        base.mkdir(parents=True, exist_ok=True)
        put(base / "chat_template.jinja", TEMPLATE)
        for n in ("preprocessor_config.json", "config.json", "LICENSE", "generation_config.json"):
            shutil.copy(exp / n, base / n)

    def n3(self, exp: Path, base: Path, n_runs: int) -> None:
        runs = ["sft_t3_08b_v96a"] + [f"sft_t3_08b_v96a_d{k}" for k in range(2, n_runs + 1)]
        _export(exp, vocab=20)
        bf16(exp / "model.safetensors", 20)
        put(exp / "soup_report.json", {"verify_ok": True, "soup_safetensors_sha256": {"model.safetensors": sha(exp / "model.safetensors")},
                                       "ingredients": [{"export": str(self.w / f"ckpt/{r}/export")} for r in runs]})
        self.base(base, exp)
        trim(self.r / "stub_trim", exp, 13)                       # one more kept row than rc6
        self.previous(trim(self.rel / "trim/soup_t3_08b_f1_ascii", self.w / "ckpt/old/export", 12, bump=1), base, 3)

    def n2(self, exp: Path, base: Path, _) -> None:
        def make(d: Path, scale: int) -> Path:
            t = {n: (a * scale if "down" not in n else a) for n, a in _mlp_tensors(range(32)).items()}
            _export(d, extra_tensors=t)
            c = json.loads((d / "config.json").read_text())
            c["text_config"] |= {"num_hidden_layers": 32, "layer_types": ["full_attention"] * 32}
            put(d / "config.json", c)
            put(d / "export_report.json", {"ok": True, "problems": []})
            return d
        old = make(self.w / "ckpt/old/export", 3)
        _base_for(old, base, _scope(range(32)))
        self.base(base, old)
        self.previous(old, base, 2, trainable="mlp_gate_up")
        make(exp, 5)

    def pin(self, **kv) -> None:
        f = self.nd / "tools/v96/PINS.txt"
        t = f.read_text()
        for k, v in kv.items():
            t, n = re.subn(rf"^{k}=.*$", lambda m: f"{k}={v}", t, flags=re.M)
            assert n == 1, k
        f.write_text(t)
        git(self.nd, "commit", "-qam", "pins")                    # PINS.txt changes after CODE_COMMIT, as it will for real
        put(self.round / "V96_PINS_CHECKED.txt", f"{sha(f)}  PASS  /x/report\n")

    def sh(self, *cmd, now=NOW, **env):
        e = {k: v for k, v in os.environ.items() if not k.startswith("V96_") and k not in ("VIRTUAL_ENV", "HF_TOKEN")}
        e |= {"V96_TEST": "1", "V96_TEST_ROOT": str(self.r), "V96_TEST_NOW": now, "TMPDIR": "/home/prachh/work/tmp",
              "UV_PROJECT_ENVIRONMENT": sys.prefix, "DEV_EXAMPLES_OK": "1"}
        return subprocess.run(cmd, env={**e, **{k: v for k, v in env.items() if v is not None}}, capture_output=True, text=True)

    def run(self, **env):
        return self.sh("bash", str(self.chain), **env)

    def reset(self, **more) -> None:
        for d in (self.state, self.pkg, self.work, self.rel / "trim/soup_t3_08b_n3_ascii", self.r / "hooks", self.r / "fail"):
            subprocess.run(["chmod", "-R", "u+w", str(d)], capture_output=True)
            shutil.rmtree(d, ignore_errors=True)
        for f in (*self.rel.glob("FREEZE_FINAL_*_n?.json"), self.r / "clock", self.r / "gpu_runs.txt", self.logf, self.gate / "prelook.json"):
            f.unlink(missing_ok=True)
        self.adopt(**more)

    def log(self) -> str:
        return self.logf.read_text()

    def marker(self, name: str) -> str:
        f = self.state / name
        return f.read_text() if f.exists() else ""

    def close(self) -> None:
        subprocess.run(["chmod", "-R", "u+w", str(self.r)], capture_output=True)
        shutil.rmtree(self.r, ignore_errors=True)


@pytest.fixture(scope="module")
def n2():
    r = Root("n2")
    yield r
    r.close()


@pytest.fixture(scope="module")
def n3():
    r = Root("n3", n_runs=7, ood="0" * 64 + "  /x/ood_v3/items_f2.jsonl")
    yield r
    r.close()


@pytest.fixture(params=["n2", "n3"])
def done(request):
    """The whole chain, once per candidate, with a part that fails once on the way."""
    r = request.getfixturevalue(request.param)
    if not hasattr(r, "full"):
        r.reset(bars={"secret_accuracy": 0.987654})
        put(r.r / "fail/large_images", "1")
        put(r.r / "busy", "2")
        r.full = r.run()
        r.full_log = r.log()
    return r


def test_the_whole_chain_packages_freezes_and_prints_the_upload(done):
    r, track = done, "track2" if done.cand == "n2" else "track3"
    assert r.full.returncode == 0, r.full.stdout[-3000:] + r.full.stderr[-2000:]
    assert len(list(r.state.glob("*.done"))) == STEPS[r.cand] and r.marker("DONE")
    assert (r.state / "4_gpu_resumed").exists() and r.marker("4_gpu.attempts") == "2\n"
    runs = (r.r / "gpu_runs.txt").read_text().split("\n")
    assert sum(x.startswith("dryrun_default ") for x in runs) == 1           # a finished part is not run again
    assert all(x.endswith("gpu=7") for x in runs if x)                       # GPU 2 is busy: the next in packaging order
    printed = [x for x in r.full_log.splitlines() if "UPLOAD (TEST, printed, not run)" in x]
    assert len(printed) == 1 and f"--repo jvv7/mithrl-mmbu-{track} --dir {r.pkg} --parent-commit" in printed[0]
    assert "secret_accuracy" not in r.full_log and "0.987654" not in r.full_log
    v = json.loads((r.work / "validate_final.json").read_text())
    assert v["ok"] and v["errors"] == []
    assert not any(p.stat().st_mode & 0o222 for p in [r.pkg, *r.pkg.iterdir()])


def test_the_freeze_keeps_earlier_entries_and_the_other_track(done):
    r = done
    f = r.rel / f"FREEZE_FINAL_20261225_{r.cand}.json"
    doc, old = json.loads(f.read_text()), json.loads((r.rel / "FREEZE_FINAL_20261221.json").read_text())
    t, o = ("track2", "track3") if r.cand == "n2" else ("track3", "track2")
    assert f.stat().st_mode & 0o777 == 0o444 and doc["test"] is True and doc["supersedes"] == "FREEZE_FINAL_20261221.json"
    assert doc["packages"][o] == old["packages"][o]
    prev = doc["packages"][f"previous_{t}_{PREV[r.cand][:3]}"]
    assert prev.pop("matches") == f"FREEZE_FINAL_20261221.json packages.{t}" and prev == old["packages"][t]
    new = doc["packages"][t]
    assert new["dir"] == str(r.pkg) and new["files"] == {p.name: {"sha256": sha(p), "bytes": p.stat().st_size} for p in r.pkg.iterdir()}
    assert "user's" in doc["basis"] and new["dataset_entries"] == 8 and new["training_rows"] == 12
    if r.cand == "n3":
        assert len(new["soup_ingredients"]) == 7 and new["params"] == old["packages"][t]["params"] + 4   # one more row


def test_the_na9_disclosures(done):
    r = done
    card, data, form = ((d / n).read_text() for d, n in ((r.pkg, "README.md"), (r.pkg, "TRAINING_DATA.md"), (r.work, "form_numbers.md")))
    for t in (card, data):
        assert t.count("`zz_new_a` (CC BY 4.0; official training split; holdout by patient; evaluation-overlap exclusion list "
                       "applied; 4 training examples; 3 training ids left out because an earlier version of the release used them for "
                       "validation or test)") == 1
        assert "`zz_new_b` (CC BY 4.0; no official split; holdout by video; 1 training example)" in t
    assert "also added 2 public datasets of image types" in form and "fine-tuning on 12 examples" in form
    assert ("uniform average of seven such fine-tuning runs" in form) == (r.cand == "n3")


@pytest.mark.parametrize("k", [1, 2])
def test_the_disclosures_with_one_new_source_or_entry(tmp_path, k):
    from tools.v96.pkg import disclosures as D
    text = D.text_c(k)
    assert ("also added 1 public dataset of image types" in text) == (k == 1) and ("added 2 public datasets of" in text) == (k == 2)
    assert text.endswith("held-out items of the new data." if k == 1 else "held-out items of the new datasets.")
    entries = [{"id": f"zz_{i}", "licence": "CC BY 4.0", "split": "official training split", "rows": k,
                "excluded_earlier_version": k, "left_out": D.plain(None, {}, k)[1]} for i in range(k)]
    (tmp_path / "facts.json").write_text(json.dumps({"new_entries": entries, "new_rows": k * k}))
    (tmp_path / "README.md").write_text("# m\n\n## Training data\n\n- x\n")
    (tmp_path / "TRAINING_DATA.md").write_text("# t\n\n" + "".join(f"(`{e['id']}`)\n" for e in entries) + "\n## A\n")
    assert D.main(["apply", "--facts", str(tmp_path / "facts.json"), "--package", str(tmp_path)]) == 0
    card, data = ((tmp_path / n).read_text() for n in ("README.md", "TRAINING_DATA.md"))
    one = ("1 training example; 1 training id left out because an earlier version of the release used it for validation or test)")
    two = ("2 training examples; 2 training ids left out because an earlier version of the release used them for validation or test)")
    for t in (card, data):
        assert t.count({1: one, 2: two}[k]) == k
    assert f"{D.MARK} {'1 dataset entry' if k == 1 else '2 dataset entries'}: " in card
    assert ("\n1 dataset entry, 1 training example.\n" if k == 1 else "\n2 dataset entries, 4 training examples.\n") in data


def test_the_cross_use_sentence_and_the_text_c_change(done):
    """NU16 (a) and the user's decision of 2026-12-22 ("disclose ISIC 2017"): the same approved sentence in the card, in
    TRAINING_DATA.md and in Text B (N2) or Text A (N3); it takes the place of the sentence on ISIC 2016 only."""
    form = (done.work / "form_numbers.md").read_text()
    assert form.startswith(f"Numbers for Text {'B' if done.cand == 'n2' else 'A'} ")
    line, = (x[2:] for x in form.splitlines() if x.startswith("- ") and "ISIC 2017" in x)
    assert line.startswith("Some official training sets also contain images that other datasets use for evaluation") and "Cholec80" in line
    for f in ("README.md", "TRAINING_DATA.md"):
        text = (done.pkg / f).read_text()
        assert text.count(line) == 1 and "No dataset's own official validation or test split was trained on" in text
    assert "Open, for the coordinator" not in form and "353" not in form
    assert "'averaging three runs' becomes 'averaging several runs'" in form
    assert "they also counted in the aggregate dev scores" in (done.pkg / "MMBU_EVAL.md").read_text()


# ---- what each new entry's exclusion list left out (AMENDMENTS.md A9), on the registry's own entries and lists
V96A = ("arvaniti_tma_gleason", "bbbc041_malaria", "derm12345_main_class", "gastrohun_stations", "kromp_blastocyst_expansion",
        "kromp_blastocyst_icm", "kromp_blastocyst_te", "milk10k_diagnosis", "uaal_clinical_landmarks")
KROMP = ("5 training images left out: 4 because they are copies of images that an earlier version of the release holds outside its "
         "training list, 1 because the training list names it twice with different grades")
LEFT_OUT = {
    "derm12345_main_class": (15, "15 training ids left out because they are not training ids of version 1.0 of the release and may be "
                                 "test images there"),
    "kromp_blastocyst_expansion": (4, KROMP), "kromp_blastocyst_icm": (4, KROMP), "kromp_blastocyst_te": (4, KROMP),
    "milk10k_diagnosis": (0, "985 of 5,240 training lesions left out, with both their images, because the ISIC Archive also holds "
                             "public images of the lesion outside MILK10k (126 of them in a validation or test collection of an "
                             "ISIC challenge of 2016 to 2020)"),
    "uaal_clinical_landmarks": (0, "the exclusion list is empty: all 2,683 training images of the release are also training images of "
                                   "its versions 1 and 3")}


def real_entry(d: str) -> tuple[dict, dict]:
    e = yaml.safe_load((REPO / f"data_engine/registry/datasets/{d}.yaml").read_text())
    te = e.get("training_exclude")
    return e, {"adapter_stats": {f"training_exclude:{te['ids_file']}:groups": 0} if te else {}}


@pytest.mark.parametrize("d", V96A)
def test_what_each_real_new_entry_left_out_is_stated_as_it_is(monkeypatch, d):
    from tools.v96.pkg import disclosures as D
    monkeypatch.chdir(REPO)
    assert D.left_out(*real_entry(d)) == LEFT_OUT.get(d, (0, ""))


@pytest.mark.parametrize("d", sorted(LEFT_OUT))
def test_a_changed_wording_number_or_list_stops(monkeypatch, tmp_path, d):
    from tools.v96.pkg import disclosures as D
    monkeypatch.chdir(REPO)
    e, m = real_entry(d)
    te = e["training_exclude"]
    doc = json.loads((REPO / D.LISTS / te["ids_file"]).read_text())
    for reason in ("", "noisy labels", "overlap with a lesion of an earlier version", te["reason"] + " And more.", "X " + te["reason"]):
        with pytest.raises(SystemExit, match="no rule knows"):
            D.left_out(e | {"training_exclude": te | {"reason": reason}}, m)
    with pytest.raises(SystemExit, match="did not apply"):
        D.left_out(e, {"adapter_stats": {}})
    monkeypatch.setattr(D, "LISTS", str(tmp_path))
    put(tmp_path / te["ids_file"], doc | {"ids": [*doc["ids"], "one more"]})
    with pytest.raises(SystemExit, match="do not agree"):
        D.left_out(e, m)
    if doc["ids"]:
        put(tmp_path / te["ids_file"], doc | {"ids": []})
        with pytest.raises(SystemExit, match="but the list is empty"):
            D.left_out(e, m)


def test_a_finished_chain_does_nothing_more_and_a_lost_verify_marker_is_enough_to_verify_again(done):
    r = done
    assert r.run().returncode == 0 and "DONE already" in r.log()
    (r.state / "DONE").unlink()
    (r.state / "9_verify.done").unlink()
    out = r.run(now="2026-12-28T10:00:00+01:00")                              # verifying is allowed after UPLOAD_LATEST
    assert out.returncode == 0 and r.log().count("UPLOAD (TEST") == 1, out.stdout[-1500:]


def again(r: Root, *steps: str) -> None:
    """Forget these steps of a finished chain; the head holds the previous package again."""
    for f in [r.state / "DONE", r.state / "STOPPED", *(x for s in steps for x in r.state.glob(f"{s}*"))]:
        f.unlink(missing_ok=True)
    put(r.r / "hub/head.json", stubs().head_of(r.rel / PREV[r.cand]))


def test_the_upload_respects_the_cutoff_is_never_repeated_by_itself_and_needs_the_frozen_bytes(done):
    r = done
    (r.r / "clock").unlink(missing_ok=True)
    again(r, "8_upload", "9_verify")
    n = r.log().count("UPLOAD (TEST")
    out = r.run(now="2026-12-27T11:45:00+01:00")
    assert out.returncode == 2 and "no upload was started" in r.marker("STOPPED") and r.marker("8_upload.attempts") == "0\n"
    assert r.run(now="2026-12-27T12:00:00+01:00").returncode == 2 and r.log().count("UPLOAD (TEST") == n
    put(r.r / "fail/upload", "1")
    assert r.run().returncode == 1 and r.marker("FAILED").startswith("8_upload ") and "did not land" in r.marker("FAILED")
    assert r.run().returncode == 1 and r.log().count("UPLOAD (TEST") == n + 1
    head = json.loads((r.r / "hub/head.json").read_text())
    put(r.r / "hub/head.json", head | {"files": head["files"] | {"left.safetensors": {"lfs": None, "blob_id": "1"}}})
    assert r.run(RESUME="1").returncode == 1 and "never deletes" in r.marker("FAILED")
    again(r, "8_upload", "9_verify", "FAILED")
    f = r.pkg / "mmbu_eval.yaml"
    f.chmod(0o600)
    data = f.read_bytes()
    f.write_bytes(data + b"\n")
    assert r.run().returncode == 1 and "not the frozen one" in r.marker("FAILED")
    f.write_bytes(data)
    f.chmod(0o400)
    again(r, "8_upload", "9_verify", "FAILED")
    assert r.run().returncode == 0 and r.log().count("UPLOAD (TEST") == n + 2


def test_a_freeze_is_never_written_over_a_changed_candidate(done):
    r = done
    mine = r.rel / f"FREEZE_FINAL_20261225_{r.cand}.json"
    saved = mine.read_text()
    again(r, "7_freeze", "8_upload", "9_verify")
    assert r.run(STOP_BEFORE="8_upload").returncode == 5 and "exists and matches" in r.log() and mine.read_text() == saved
    mine.unlink()
    doc = json.loads((r.rel / "FREEZE_FINAL_20261221.json").read_text())
    t = "track2" if r.cand == "n2" else "track3"
    doc["packages"][t]["dir"] = str(r.rel / "other_track")
    put(r.rel / "FREEZE_FINAL_20261224_x.json", doc | {"frozen_at": "2026-12-24T10:00:00+01:00"})
    again(r, "7_freeze")
    assert r.run().returncode == 1 and "the candidate changed" in r.marker("FAILED") and not mine.exists()
    (r.rel / "FREEZE_FINAL_20261224_x.json").unlink()


def test_the_freeze_needs_the_weights_that_the_gate_decided_on(done):
    r = done
    mine = r.rel / f"FREEZE_FINAL_20261225_{r.cand}.json"
    pre, fin = r.gate / "prelook.json", r.gate / "final.json"
    old = pre.read_text(), fin.read_text()
    good = sha(r.w / f"ckpt/{RUN[r.cand]}/export/model.safetensors")
    mine.unlink(missing_ok=True)
    try:
        for name_it, needle in ((True, "not the ones that the gate decided on"), (False, "is not the prelook that")):
            again(r, "7_freeze", "8_upload", "9_verify", "FAILED")
            pre.write_text(old[0].replace(good, "0" * 64))
            put(fin, json.loads(old[1]) | ({"prelook_sha256": sha(pre)} if name_it else {}))
            assert r.run().returncode == 1 and needle in r.marker("FAILED") and not mine.exists()
    finally:
        pre.write_text(old[0])
        fin.write_text(old[1])
    again(r, "7_freeze", "FAILED")
    assert r.run(STOP_BEFORE="8_upload").returncode == 5 and mine.exists()           # the decided weights are frozen


def test_only_a_real_decision_skips(n2):
    for rec, name in (({"status": "NOT_ADOPTED", "test": True}, "final"), ({"status": "ABANDONED", "test": True}, "prelook")):
        n2.reset()
        (n2.gate / "final.json").unlink()
        put(n2.gate / f"{name}.json", rec)
        assert n2.run().returncode == 0 and rec["status"] in n2.marker("SKIPPED") and not n2.pkg.exists()
    for name, text in (("final", "{broken"), ("prelook", '{"status": "LOOK_AUTHORIZED", "test": true}'), ("prelook", '{"status": "ADOPTED"}')):
        n2.reset()
        (n2.gate / "final.json").unlink()
        put(n2.gate / f"{name}.json", text)
        out = n2.run(now="2026-12-27T11:50:00+01:00")
        assert out.returncode == 2 and "no decision by UPLOAD_LATEST" in n2.marker("STOPPED") and not n2.marker("SKIPPED"), out.stdout


def test_stops_that_can_be_resumed(n2):
    n2.reset()
    assert n2.run(STOP_BEFORE="1_preflight").returncode == 5
    put(n2.state / "STOP", "")
    assert n2.run().returncode == 4 and n2.marker("STOPPED")
    (n2.state / "STOP").unlink()
    # the dev examples need the coordinator's word; the stop costs no attempt
    out = n2.sh("env", "-u", "DEV_EXAMPLES_OK", "bash", str(n2.chain))
    assert out.returncode == 2 and "DEV_EXAMPLES_OK=1" in n2.marker("STOPPED") and n2.marker("5_dev_examples.attempts") == "0\n"
    assert "dev_examples" not in (n2.r / "gpu_runs.txt").read_text()
    # a failed dev access is not repeated by itself; RESUME=1 gives it one more attempt, once
    put(n2.r / "fail/dev_examples", "2")
    assert n2.run().returncode == 1 and n2.marker("FAILED").startswith("5_dev_examples ")
    assert n2.run().returncode == 1 and n2.run(RESUME="1").returncode == 1
    out = n2.run(RESUME="1")
    assert out.returncode == 1 and "re-armed once already" in out.stdout
    assert (n2.r / "gpu_runs.txt").read_text().count("dev_examples") == 2


def test_a_second_failure_ends_the_step_and_x_passed_mid_run_stops_n3(n3):
    n3.reset()
    put(n3.r / "fail/trim", "2")
    out = n3.run()
    assert out.returncode == 1 and n3.marker("FAILED").startswith("2_trim ") and n3.marker("2_trim.attempts") == "2\n", out.stdout[-2000:]
    x = n3.w / "eval_moe/gate/X/final.json"
    put(n3.r / "hooks/dryrun_default.sh", f"echo '{{\"status\": \"PASSED\", \"test\": true}}' > {x}\n")
    try:
        out = n3.run(RESUME="1")
        assert out.returncode == 2 and "X is PASSED" in n3.marker("STOPPED"), out.stdout[-2000:]
        assert (n3.r / "gpu_runs.txt").read_text().split() == ["dryrun_default", "gpu=7"] and not n3.marker("4_gpu.done")
        x.unlink()
        assert n3.run().returncode == 2 and "no readable decision" in n3.marker("STOPPED")
    finally:
        put(x, {"status": "NOT_PASSED", "test": True})


def test_the_soup_must_be_the_reported_one_of_four_to_seven_runs(n3):
    f = n3.w / "ckpt/soup_t3_08b_n3/export/soup_report.json"
    full = json.loads(f.read_text())
    try:
        for n, rc, needle in ((4, 5, "STOP_BEFORE"), (3, 1, "not 4 to 7")):
            n3.reset()
            put(f, full | {"ingredients": full["ingredients"][:n]})
            out = n3.run(STOP_BEFORE="2_trim")
            assert out.returncode == rc and needle in n3.marker("FAILED") + n3.marker("STOPPED"), out.stdout[-800:]
        n3.reset()
        put(f, full | {"soup_safetensors_sha256": {"model.safetensors": "0" * 64}})
        assert n3.run().returncode == 1 and "does not describe" in n3.marker("FAILED")
    finally:
        put(f, full)


def preflight(r: Root, needle: str, rc: int = 1, **env) -> None:
    out = r.run(STOP_BEFORE="3_build", **env)
    said = r.marker("FAILED") + r.marker("STOPPED") + out.stderr
    assert out.returncode == rc and needle in said, (out.returncode, said, out.stdout[-800:])


def test_preflight_refuses(n2):
    head = n2.r / "hub/head.json"
    good = head.read_text()
    prev = stubs().head_of(n2.rel / PREV["n2"])
    try:
        for change, needle in (({"exists": False}, "never creates a repo"), ({"private": False}, "is not private"),
                               ({"files": prev["files"] | {"old.bin": {"lfs": None, "blob_id": "1"}}}, 'lacks: ["old.bin"]')):
            n2.reset()
            put(head, prev | change)
            preflight(n2, needle)
        put(head, prev)
        n2.reset()
        checked = n2.round / "V96_PINS_CHECKED.txt"
        text = checked.read_text()
        put(checked, text.replace("PASS", "FAIL"))
        preflight(n2, "V96_PINS_CHECKED")
        n2.reset()
        put(checked, text + text.replace("PASS", "FAIL"))         # the last line of a sha256 counts
        preflight(n2, "V96_PINS_CHECKED")
        put(checked, text)
        n2.reset()
        put(n2.nd / "package/extra.py", "")
        preflight(n2, "uncommitted changes", rc=2)
        (n2.nd / "package/extra.py").unlink()
        n2.reset()
        put(n2.w / "ckpt/sft_t2_9b_v96a_mlp/export/export_report.json", {"ok": False, "problems": ["x"]})
        preflight(n2, "export_report.json is not ok")
    finally:
        put(head, good)
        put(n2.w / "ckpt/sft_t2_9b_v96a_mlp/export/export_report.json", {"ok": True, "problems": []})


def test_changed_helpers_foreign_roots_and_test_variables_are_refused(n2, tmp_path):
    n2.reset()
    assert n2.sh("bash", str(REPO / "tools/v96/package_n2.sh")).returncode == 2                  # not deployed
    assert "leaves the TEST root" in n2.sh("bash", "-c", f"mv {n2.w}/logs {n2.w}/l; ln -s /home/prachh/work/tmp {n2.w}/logs; bash {n2.chain}; "
                                           f"s=$?; rm {n2.w}/logs; mv {n2.w}/l {n2.w}/logs; exit $s").stderr
    assert "must be a folder under" in n2.run(V96_TEST_ROOT="/home/prachh/v").stderr
    assert "without V96_TEST=1" in n2.run(V96_TEST="0").stderr
    assert n2.sh("bash", str(n2.nd / "tools/v96/make_package_chain.sh"), "n2").returncode == 2    # never replaced
    f = n2.chain.parent / "pkg/hub.py"
    data = f.read_bytes()
    f.chmod(0o600)
    f.write_bytes(data + b"\n")
    try:
        out = n2.run()
        assert out.returncode == 2 and "hub.py is not the deployed one" in out.stderr
    finally:
        f.write_bytes(data)
        f.chmod(0o400)


def test_the_gpu_functions_are_the_shared_ones():
    shared = (REPO / "tools/v96/v96_gpu.sh").read_text()
    assert shared[shared.index("v96_x_state() {"):] in (REPO / "tools/v96/pkg/lib.sh").read_text()


def test_waiting_sleeps_drop_the_lock_and_the_limit_is_around_python_itself(tmp_path):
    lib = REPO / "tools/v96/pkg/lib.sh"
    waits = [x for x in lib.read_text().splitlines() if re.search(r"(?<!command )\bsleep (\d{3}|\$w)\b", x)]
    assert len(waits) == 4 and all(re.search(r"sleep \S+ 8>&-", x) for x in waits)
    put(tmp_path / "uv", '#!/bin/bash\necho "$@"\n').chmod(0o755)
    out = subprocess.run(["bash", "-c", f"source {lib}; ND={tmp_path}; PATH={tmp_path}:$PATH; net 600 hub.py head"], capture_output=True, text=True)
    assert out.stdout.strip() == "run --no-sync timeout --foreground -k 60 600 python hub.py head", out.stderr


def test_hub_never_creates_deletes_or_publishes():
    code = (REPO / "tools/v96/pkg/hub.py").read_text().split('"""', 2)[2]
    assert not re.search(r"create_repo|delete_|update_repo|private\s*=\s*False", code)


def test_reply_scan_stops_on_grader_strings_and_only_warns_on_truncation(tmp_path):
    def scan(raw: str, truncated: bool = False):
        for f in ("preds_p1", "preds_p2", "preds_seq_p1", "preds_seq_p2"):
            put(tmp_path / f"dryrun_default/{f}.jsonl", json.dumps({"raw": raw, "truncated": truncated}) + "\n")
        put(tmp_path / "large_images/large_images.json", {"single": [{"reply": "{}"}]})
        return subprocess.run([sys.executable, str(REPO / "tools/v96/pkg/checks.py"), "replies", "--work", str(tmp_path)],
                              capture_output=True, text=True)
    assert scan('{"a": 1}').returncode == 0
    r = scan('{"a": ', truncated=True)
    assert r.returncode == 0 and "WARNING: 8" in r.stdout
    for bad in ("TRUE ANSWER", "```json", "</think>", "the judge"):
        assert scan(json.dumps({"a": bad})).returncode == 1
