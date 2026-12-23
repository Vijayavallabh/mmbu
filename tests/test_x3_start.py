"""X3's start folder (train/x3_start.py) on the toy model: only K changes, and with the factor only the routed experts' down_proj."""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_x2_avg import make_x  # noqa: E402

from train import x2_avg as x2  # noqa: E402
from train import x3_start as st  # noqa: E402


@pytest.fixture
def toy(tmp_path):
    x = make_x(tmp_path)[2]
    n = st.n_layers(x)
    (tmp_path / "alpha.json").write_text(json.dumps({"1": [0.7 + 0.01 * i for i in range(n)]}))

    def run(cmd, form, out="start", k=1, **kw):
        return st.main([cmd, "--x2", str(x), "--x2-verify", str(x.parent / "export_verify.json"), "--k", str(k), "--form", form, "--out", str(tmp_path / out),
                        "--alpha", str(tmp_path / "alpha.json"), "--from-k", "2", *[q for f, v in kw.items() for q in (f"--{f.replace('_', '-')}", str(v))]])
    return x, tmp_path, run


@pytest.mark.parametrize("form", ["plain", "factor"])
def test_only_k_and_the_factor_change(toy, form):
    x, root, run = toy
    assert run("make", form) == 0
    v = json.loads((root / "start_verify.json").read_text())
    assert v["ok"] and (v["k"], v["form"], v["export_final"]) == (1, form, str(root / "start"))
    a, b = x2.tensors_of(x), x2.tensors_of(root / "start")
    al = json.loads((root / "alpha.json").read_text())["1"]
    changed = [n for n in a if x2._bytes(a[n]) != x2._bytes(b[n])]
    assert changed == ([] if form == "plain" else [n for n in a if st.DOWN.match(n)]) and not any("shared" in n for n in changed)
    for n in changed:
        p, q = x2.bf16(x2._bytes(a[n])), x2.bf16(x2._bytes(b[n]))
        assert np.allclose(q, p * al[int(st.DOWN.match(n).group(1))], rtol=2 ** -8)
    ca, cb = (json.loads((d / "config.json").read_text()) for d in (x, root / "start"))
    assert ca["text_config"].pop("num_experts_per_tok") == 2 and cb["text_config"].pop("num_experts_per_tok") == 1 and ca == cb
    assert not (root / "start/soup_report.json").exists() and set(v["tensors"]["sha256"]) == {p.name for p in (root / "start").iterdir()}
    assert run("check", form, same_as=root / "start") == 0
    with pytest.raises(FileExistsError):
        run("make", form)


@pytest.mark.parametrize("what,why", [("tensor", "tensors are not X2's"), ("down", "tensors are not X2's"), ("config", "config.json differs"), ("file", "files differ"), ("extra", "the files are not"),
                                      ("x2", "its own verification"), ("form", "tensors are not X2's"), ("same", "not the model that Test A scored")])
def test_the_check_sees_any_other_change(toy, capsys, what, why):
    x, root, run = toy
    assert run("make", "factor") == 0
    d = root / "start"
    f = d / "model.safetensors"
    if what in ("tensor", "down"):
        n = "model.language_model.layers.1.mlp.shared_expert.gate_proj.weight" if what == "tensor" else next(q for q in x2.tensors_of(d) if st.DOWN.match(q))
        t, raw = x2.tensors_of(d)[n], bytearray(f.read_bytes())
        raw[t[3]] ^= 3
        f.write_bytes(raw)
    elif what == "config":
        (d / "config.json").write_text((d / "config.json").read_text() + " ")
    elif what == "file":
        (d / "LICENSE").write_text("{}")
    elif what == "extra":
        (d / "x.txt").write_text("")
    elif what == "x2":
        (x / "LICENSE").write_text("{}")
        shutil.copy(x / "LICENSE", d)
    kw = {"same_as": x} if what == "same" else {}
    capsys.readouterr()
    assert run("check", "plain" if what == "form" else "factor", **kw) == 1 and why in capsys.readouterr().out


def test_bf16_rounding_is_torchs():
    v = np.array([1.0, 1.00390625, 1.01171875, -3.3e-5, 0.0, 7e-39, 123.4], dtype=np.float32)
    u = (v.view(np.uint32) >> 16).astype("<u2").tobytes()
    for f in (0.7034, 0.5, 0.99609375):
        p = x2.bf16(u) * np.float32(f)
        got = x2.bf16(st.scaled(u, f)).astype(np.float64)
        cand = (p.view(np.uint32) >> 16)[:, None] + np.array([0, 1], dtype=np.uint32)       # the two BF16 neighbours
        near = np.abs((cand << 16).view(np.float32).astype(np.float64) - p[:, None].astype(np.float64)).min(1)
        assert (np.abs(got - p) == near).all()
