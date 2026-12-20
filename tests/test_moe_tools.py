"""Task B3 of the Track-3 MoE build (docs/overhaul_addendum_moe_2026-12-20.md 2.3 step 4, 1.5 D-1/D-2, 3, 4; E7, E10):
tools/moe/moe_checks.py, d1_delete_checkpoint.sh, gpus36.sh (+ gpu_reserve.py) and make_chain_moe.sh with the chain it
generates (which exports with task B1's tools/moe/export_run.sh; a stub of it with the same interface here).

Everything runs in tmp on tiny synthetic models (2 layers, hidden 8, experts of width 4) and stubs: a fake nvidia-smi
and df on PATH, a fake chipwork tools/gpu_model.sh with a fake vLLM server (a sleeping process with a child "worker"),
a fake reservation, a stub train/sft.sh, package/export.py and tools/moe/export_run.sh in a throw-away git repository
with a moe-route branch.
No GPU, no training, no real server or harvest loop is touched; the real scratch/coordinator/chain_v95a/chain_v95a.sh
and chain_v95b.sh are only read (the verbatim helpers), and those tests skip where they are absent.

  uv run pytest -q tests/test_moe_tools.py
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import shutil
import signal
import stat
import struct
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
MOE = REPO / "tools" / "moe"
sys.path.insert(0, str(REPO))
from package.safetensors_io import DTYPE_BYTES, numel, write_filtered  # noqa: E402
from tools.moe import moe_checks as mc  # noqa: E402

V95A = Path("/home/prachh/work/mmbu/scratch/coordinator/chain_v95a/chain_v95a.sh")
V95B = Path("/home/prachh/work/mmbu/scratch/coordinator/chain_v95b/chain_v95b.sh")
needs_chains = pytest.mark.skipif(not (V95A.exists() and V95B.exists()), reason="needs chain_v95a.sh and chain_v95b.sh")
LAYERS, HIDDEN, INTER, TOPK, SHARED, VOCAB = 2, 8, 4, 2, 4, 16
BASE_E = 96


# ---------------------------------------------------------------------------------------------------- tiny models

def tiny_spec(experts: int, layout: str = "fused", mtp: bool = False) -> dict:
    t = {"model.language_model.embed_tokens.weight": ("BF16", [VOCAB, HIDDEN]),
         "lm_head.weight": ("BF16", [VOCAB, HIDDEN]), "model.language_model.norm.weight": ("BF16", [HIDDEN]),
         "model.visual.merger.linear_fc1.weight": ("BF16", [HIDDEN, HIDDEN])}
    for i in range(LAYERS):
        p = f"model.language_model.layers.{i}."
        t[p + "input_layernorm.weight"] = ("BF16", [HIDDEN])
        t[p + "linear_attn.A_log"] = ("BF16", [2])
        t[p + "linear_attn.norm.weight"] = ("BF16", [4])
        t[p + "mlp.gate.weight"] = ("BF16", [experts, HIDDEN])
        if layout == "fused":
            t[p + "mlp.experts.gate_up_proj"] = ("BF16", [experts, 2 * INTER, HIDDEN])
            t[p + "mlp.experts.down_proj"] = ("BF16", [experts, HIDDEN, INTER])
        else:
            for e in range(experts):
                t[p + f"mlp.experts.{e}.gate_proj.weight"] = ("BF16", [INTER, HIDDEN])
                t[p + f"mlp.experts.{e}.up_proj.weight"] = ("BF16", [INTER, HIDDEN])
                t[p + f"mlp.experts.{e}.down_proj.weight"] = ("BF16", [HIDDEN, INTER])
        for q in ("gate_proj", "up_proj"):
            t[p + f"mlp.shared_expert.{q}.weight"] = ("BF16", [SHARED, HIDDEN])
        t[p + "mlp.shared_expert.down_proj.weight"] = ("BF16", [HIDDEN, SHARED])
        t[p + "mlp.shared_expert_gate.weight"] = ("BF16", [1, HIDDEN])
    if mtp:
        t["mtp.fc.weight"] = ("BF16", [HIDDEN, 2 * HIDDEN])
    return t


def spec_total(spec: dict) -> int:
    return sum(numel(s) for _, s in spec.values())


TINY = mc.Geometry(LAYERS, HIDDEN, INTER, TOPK, SHARED, BASE_E, spec_total(tiny_spec(BASE_E)))
TINY_ARG = ",".join(str(x) for x in (LAYERS, HIDDEN, INTER, TOPK, SHARED, BASE_E, TINY.base_total))


def write_st(path: Path, tensors: dict[str, tuple[str, list, bytes]]) -> None:
    header, off, blobs = {}, 0, []
    for n in sorted(tensors):
        dt, sh, b = tensors[n]
        header[n] = {"dtype": dt, "shape": sh, "data_offsets": [off, off + len(b)]}
        off += len(b)
        blobs.append(b)
    raw = json.dumps(header).encode()
    raw += b" " * ((8 - len(raw) % 8) % 8)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"".join(blobs))


def tiny_config(experts: int) -> dict:
    return {"architectures": ["Qwen3_5MoeForConditionalGeneration"], "model_type": "qwen3_5_moe",
            "text_config": {"num_experts": experts, "num_experts_per_tok": TOPK, "num_hidden_layers": LAYERS,
                            "hidden_size": HIDDEN, "moe_intermediate_size": INTER,
                            "shared_expert_intermediate_size": SHARED, "vocab_size": VOCAB}}


def make_model(d: Path, experts: int = 72, layout: str = "fused", mtp: bool = False, shards: int = 2, seed: int = 0,
               tokenizer: bool = True) -> dict:
    """A tiny Qwen3_5Moe-shaped model directory; returns {name: bytes}."""
    d.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    spec = tiny_spec(experts, layout, mtp)
    data = {n: (dt, sh, rng.randbytes(numel(sh) * DTYPE_BYTES[dt])) for n, (dt, sh) in spec.items()}
    names = sorted(data)
    if shards == 1:
        write_st(d / "model.safetensors", data)
    else:
        wm = {}
        for k in range(shards):
            part = {n: data[n] for i, n in enumerate(names) if i % shards == k}
            fn = f"model-{k + 1:05d}-of-{shards:05d}.safetensors"
            write_st(d / fn, part)
            wm.update(dict.fromkeys(part, fn))
        (d / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}))
    (d / "config.json").write_text(json.dumps(tiny_config(experts)))
    if tokenizer:
        for f in mc.TOKENIZER_FILES:
            (d / f).write_text("{}")
    return {n: v[2] for n, v in data.items()}


def make_export(ck: Path, out: Path) -> None:
    """What package.export does to the tensors: a byte-exact copy (here one file), MTP dropped, config copied."""
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in ck.glob("*.safetensors") if p.name != mc.OVERRIDES)
    write_filtered(files, out / "model.safetensors", lambda n: not n.startswith("mtp."))
    shutil.copyfile(ck / "config.json", out / "config.json")
    (out / "export_report.json").write_text(json.dumps({"ok": True}))


def flip_byte(d: Path, name: str) -> None:
    files, _ = mc.model_files(d)
    t, _ = mc.tensors(files)
    fp, s = t[name][2], t[name][3]
    b = bytearray(fp.read_bytes())
    b[s] ^= 0xFF
    fp.write_bytes(bytes(b))


# ---------------------------------------------------------------------------------------------------- moe_checks

def test_real_geometry_counts_match_the_addendum():
    g = mc.QWEN36
    assert g.per_expert_layer == 3_145_728
    assert g.total(256) == 35_107_181_936 and g.total(72) == 11_939_550_576            # addendum 2.3 step 3
    assert g.active(g.total(72), 72) == 3_886_486_896                                  # MS1's untrimmed active count
    assert g.active(g.total(256), 256) == 3_901_560_176


def test_rounds_to_bf16():
    import array
    f = array.array("f", [1.0, 1.00390625, 1.01171875, -2.5])          # exact, tie to even (down), tie to even (up)
    b = array.array("H", [0x3F80, 0x3F80, 0x3F82, 0xC020])
    assert mc.rounds_to_bf16(f.tobytes(), b.tobytes())
    b2 = array.array("H", [0x3F80, 0x3F81, 0x3F82, 0xC020])
    assert not mc.rounds_to_bf16(f.tobytes(), b2.tobytes())


@pytest.mark.parametrize("layout", ["fused", "per_expert"])
def test_check_dir_accepts_both_layouts(tmp_path, layout):
    make_model(tmp_path / "m", 72, layout)
    r = mc.check_dir(tmp_path / "m", 72, require_tokenizer=True, geo=TINY)
    assert r["ok"], r["problems"]
    assert r["expert_layout"] == {layout: LAYERS} and r["total"] == TINY.total(72)


@pytest.mark.parametrize("bad, want", [
    (dict(experts=64), "num_experts = 64"),
    (dict(mtp=True), "mtp.* tensors"),
    (dict(tokenizer=False), "missing tokenizer.json"),
])
def test_check_dir_problems(tmp_path, bad, want):
    kw = dict(experts=72, mtp=False, tokenizer=True) | bad
    make_model(tmp_path / "m", kw["experts"], mtp=kw["mtp"], tokenizer=kw["tokenizer"])
    r = mc.check_dir(tmp_path / "m", 72, require_tokenizer=True, geo=TINY)
    assert not r["ok"] and any(want in p for p in r["problems"]), r["problems"]


def test_check_dir_stray_file_and_total(tmp_path):
    make_model(tmp_path / "m", 72)
    shutil.copyfile(tmp_path / "m" / "model-00001-of-00002.safetensors", tmp_path / "m" / "extra.safetensors")
    r = mc.check_dir(tmp_path / "m", 72, geo=TINY)
    assert any("outside the index" in p for p in r["problems"])
    (tmp_path / "m" / "extra.safetensors").unlink()
    r = mc.check_dir(tmp_path / "m", 72, total=123, geo=TINY)
    assert any("parameter total" in p for p in r["problems"])


def test_verify_export_byte_identical(tmp_path):
    make_model(tmp_path / "ck", 72, "per_expert")
    make_export(tmp_path / "ck", tmp_path / "ex")
    r = mc.verify_export(tmp_path / "ck", tmp_path / "ex", 72, geo=TINY)
    assert r["ok"], r["problems"]
    assert r["byte_identical"] == r["tensors"] == len(tiny_spec(72, "per_expert"))
    assert len(r["tensor_sha256"]) == r["tensors"]


def test_verify_export_catches_differences(tmp_path):
    make_model(tmp_path / "ck", 72)
    make_export(tmp_path / "ck", tmp_path / "ex")
    flip_byte(tmp_path / "ex", "model.language_model.layers.1.mlp.experts.gate_up_proj")
    r = mc.verify_export(tmp_path / "ck", tmp_path / "ex", 72, geo=TINY)
    assert not r["ok"] and any("differ in bytes" in p for p in r["problems"])
    # a tensor missing from the export
    make_export(tmp_path / "ck", tmp_path / "ex2")
    files, _ = mc.model_files(tmp_path / "ex2")
    write_filtered(files, tmp_path / "ex2" / "m2.safetensors", lambda n: n != "lm_head.weight")
    (tmp_path / "ex2" / "model.safetensors").unlink()
    (tmp_path / "ex2" / "m2.safetensors").rename(tmp_path / "ex2" / "model.safetensors")
    r = mc.verify_export(tmp_path / "ck", tmp_path / "ex2", 72, geo=TINY)
    assert any("missing from the export" in p for p in r["problems"])
    # another expert count in the export's config
    make_export(tmp_path / "ck", tmp_path / "ex3")
    (tmp_path / "ex3" / "config.json").write_text(json.dumps(tiny_config(64)))
    r = mc.verify_export(tmp_path / "ck", tmp_path / "ex3", 72, geo=TINY)
    assert any("num_experts" in p for p in r["problems"])


def test_verify_export_f32_from_overrides(tmp_path):
    """An export that ships FP32 masters (fp32_overrides.safetensors) of BF16-saved tensors passes; other F32 fails."""
    import array
    data = make_model(tmp_path / "ck", 72, shards=1)
    name = "model.language_model.layers.0.linear_attn.A_log"
    f32 = array.array("f", [0.1, -3.7])
    bf = bytearray()
    for u in array.array("I", f32.tobytes()):
        bf += struct.pack("<H", ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF)
    # the checkpoint holds the rounded BF16 values and the F32 masters in fp32_overrides.safetensors
    tens = {n: ("BF16", list(tiny_spec(72)[n][1]), b) for n, b in data.items()}
    tens[name] = ("BF16", [2], bytes(bf))
    write_st(tmp_path / "ck" / "model.safetensors", tens)
    write_st(tmp_path / "ck" / mc.OVERRIDES, {name: ("F32", [2], f32.tobytes())})
    ex = tmp_path / "ex"
    ex.mkdir()
    shutil.copyfile(tmp_path / "ck" / "config.json", ex / "config.json")
    tens_ex = dict(tens)
    tens_ex[name] = ("F32", [2], f32.tobytes())
    write_st(ex / "model.safetensors", tens_ex)
    r = mc.verify_export(tmp_path / "ck", ex, 72, geo=TINY)
    assert r["ok"], r["problems"]
    assert r["f32_in_export"][name]["source"] == "fp32_overrides"
    tens_ex[name] = ("F32", [2], array.array("f", [0.2, -3.7]).tobytes())
    write_st(ex / "model.safetensors", tens_ex)
    r = mc.verify_export(tmp_path / "ck", ex, 72, geo=TINY)
    assert not r["ok"] and any("neither the checkpoint's FP32 master" in p for p in r["problems"])


def test_moe_checks_cli(tmp_path):
    make_model(tmp_path / "ck", 72)
    make_export(tmp_path / "ck", tmp_path / "ex")
    out = tmp_path / "v.json"
    rc = mc.main(["verify-export", "--checkpoint", str(tmp_path / "ck"), "--export", str(tmp_path / "ex"),
                  "--experts", "72", "--out", str(out), "--geometry", TINY_ARG])
    assert rc == 0 and json.loads(out.read_text())["ok"] is True
    assert mc.main(["check-dir", str(tmp_path / "ex"), "--experts", "256", "--geometry", TINY_ARG]) == 1


# ---------------------------------------------------------------------------------------------------- fakes

FAKE_NVSMI = r"""#!/bin/bash
# fake nvidia-smi: GPUs 0-7 (uuid GPU-<i>); compute apps from $FAKE_NV/apps lines "<gpu> <pid> <MiB>", live pids only
A=$FAKE_NV/apps
live() { [ -f "$A" ] && while read -r g p m; do [ -n "$p" ] && kill -0 "$p" 2>/dev/null && echo "$g $p $m"; done < "$A"; }
mem() { ex=$(cat "$FAKE_NV/extra_$1" 2>/dev/null || echo 0); live | awk -v g="$1" -v ex="$ex" '$1==g {s+=$3} END {print s+ex}'; }
[ -f "$FAKE_NV/broken" ] && exit 9
case "$*" in
  *--query-gpu=index,uuid*) for i in 0 1 2 3 4 5 6 7; do echo "$i, GPU-$i"; done ;;
  *--query-compute-apps=gpu_uuid,pid*) live | while read -r g p m; do echo "GPU-$g, $p"; done ;;
  *--query-gpu=index,memory.used*) for i in 0 1 2 3 4 5 6 7; do echo "$i, $(mem $i)"; done ;;
  *-i*--query-gpu=memory.used*) set -- $*; while [ "$1" != -i ]; do shift; done; mem "$2" ;;
  *) echo "fake nvidia-smi $*" ;;
esac
"""
FAKE_DF = r"""#!/bin/bash
case "$*" in
  *-B1*) printf '       Avail\n%s\n' "${FAKE_DF_B1:-2000000000000}" ;;
  *-BG*) printf ' Avail\n%sG\n' "${FAKE_DF_G:-1800}" ;;
  *) exec /usr/bin/df "$@" ;;
esac
"""
FAKE_RESERVE = r"""#!/bin/bash
# fake tools/moe/gpu_reserve.py: --pidfile F --gib 1 --expect 4 --mmbu-moe-reservation
echo $$ > "$2"
if [ -f "$FAKE_NV/harvest_race" ]; then ( cd "$FAKE_CHIP" && tools/gpu_model.sh start > /dev/null 2>&1 ); fi
for g in 3 4 5 6; do echo "$g $$ 1550" >> "$FAKE_NV/apps"; done
echo "reserved 4 GPUs (fake)"
trap 'exit 0' TERM INT
while :; do sleep 0.2; done
"""
FAKE_SERVER = r"""#!/bin/bash
# fake vLLM server: a child "worker" on GPUs 3-6, ready after FAKE_READY_S
( exec sleep 100000 ) &
w=$!
for g in 3 4 5 6; do echo "$g $w 70000" >> "$FAKE_NV/apps"; done
if [ -f "$FAKE_NV/stubborn" ]; then trap '' TERM INT; else trap 'kill $w 2>/dev/null; exit 0' TERM INT; fi
sleep "${FAKE_READY_S:-1}"; touch "$FAKE_GM_RUN/ready.$$"
while :; do sleep 0.2; done
"""
FAKE_GM = r"""#!/bin/bash
# fake chipwork tools/gpu_model.sh (start / status / stop as the real one, on fake GPUs)
RUN=$FAKE_GM_RUN
echo "$(date +%s) $*" >> "$RUN/calls"
case "${1:-status}" in
  start)
    if [ -f "$RUN/pid" ] && kill -0 "$(cat "$RUN/pid")" 2>/dev/null; then echo "already running"; exit 0; fi
    n=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2<1024 && $1>2' | wc -l)
    [ "$n" -ge 4 ] || { echo "need 4 idle GPUs, have $n"; exit 1; }
    nohup setsid bash "$FAKE_DIR/fake_server.sh" > "$RUN/server.log" 2>&1 < /dev/null &
    echo $! > "$RUN/pid"; echo $! >> "$RUN/all_pids"; echo "${2:-qwen3-235b}" > "$RUN/model"; echo "starting" ;;
  status)
    if [ -f "$RUN/pid" ] && kill -0 "$(cat "$RUN/pid")" 2>/dev/null; then
      if [ -f "$RUN/ready.$(cat "$RUN/pid")" ]; then echo "ready: $(cat "$RUN/model") on :8011"; else echo "loading: $(cat "$RUN/model")"; fi
    else echo "stopped"; fi ;;
  stop)
    [ -f "$RUN/pid" ] || { echo "not running"; exit 0; }
    PID=$(cat "$RUN/pid"); kill "$PID" 2>/dev/null
    for _ in $(seq 1 50); do kill -0 "$PID" 2>/dev/null || break; sleep 0.1; done
    rm -f "$RUN/pid"; echo "stopped (GPUs freed)" ;;
esac
"""


def _exe(p: Path, text: str) -> Path:
    p.write_text(text)
    p.chmod(0o755)
    return p


@pytest.fixture
def fakes(tmp_path):
    f = tmp_path / "fakes"
    (f / "bin").mkdir(parents=True)
    (f / "nv").mkdir()
    (f / "gm_run").mkdir()
    (f / "chip" / "tools").mkdir(parents=True)
    (f / "state").mkdir()
    _exe(f / "bin" / "nvidia-smi", FAKE_NVSMI)
    _exe(f / "bin" / "df", FAKE_DF)
    _exe(f / "fake_reserve.sh", FAKE_RESERVE)
    _exe(f / "fake_server.sh", FAKE_SERVER)
    _exe(f / "chip" / "tools" / "gpu_model.sh", FAKE_GM)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GPUS36_", "MAKE_MOE_X_", "D1_X_"))}
    env.update(PATH=f"{f / 'bin'}:{os.environ['PATH']}", FAKE_NV=str(f / "nv"), FAKE_GM_RUN=str(f / "gm_run"),
               FAKE_DIR=str(f), FAKE_CHIP=str(f / "chip"), FAKE_READY_S="1", CUDA_VISIBLE_DEVICES="",
               TMPDIR=str(tmp_path))
    env.pop("VIRTUAL_ENV", None)
    yield {"dir": f, "env": env}
    kill_all(f)


def kill_all(f: Path) -> None:
    """Every fake process a test started: the fake servers (all_pids), workers and reservations (apps), with their
    process groups (they run in their own sessions)."""
    pids = set()
    for src in (f / "nv" / "apps", f / "gm_run" / "all_pids"):
        if src.exists():
            pids |= {int(line.split()[-2 if src.name == "apps" else 0]) for line in src.read_text().splitlines()
                     if line.strip()}
    for pf in [f / "gm_run" / "pid", f / "state" / "reservation.pid", f / "state" / "release_at.pid"]:
        if pf.exists() and pf.read_text().strip().isdigit():
            pids.add(int(pf.read_text()))
    for p in pids:
        for kill in (os.killpg, os.kill):
            try:
                kill(p, signal.SIGKILL)
            except OSError:
                pass


def start_bg(cmd: list[str], env: dict) -> subprocess.Popen:
    """A background process in its own session; stop it with stop_bg (its whole process group)."""
    return subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            start_new_session=True)


def stop_bg(p: subprocess.Popen) -> None:
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except OSError:
        pass
    p.wait(timeout=10)


def register(fakes, gpu: int, pid: int, mib: int = 30000) -> None:
    with open(fakes["dir"] / "nv" / "apps", "a") as fh:
        fh.write(f"{gpu} {pid} {mib}\n")


def wait_for(pred, timeout=10.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if pred():
            return True
        time.sleep(0.1)
    return False


# ---------------------------------------------------------------------------------------------------- gpus36.sh

def gpus36(fakes, *args, timeout=60, **extra):
    env = dict(fakes["env"])
    f = fakes["dir"]
    env.update(GPUS36_TEST="1", GPUS36_X_STATE=str(f / "state"), GPUS36_X_CHIPWORK=str(f / "chip"),
               GPUS36_X_GM_RUN=str(f / "gm_run"), GPUS36_X_MOE_LOCK=str(f / "MOE_TRAINING.lock"),
               GPUS36_X_RESERVE=str(f / "fake_reserve.sh"), GPUS36_X_TAKE_WAIT_S="8", GPUS36_X_RES_WAIT_S="8",
               GPUS36_X_RELEASE_WAIT_S="2", GPUS36_X_START_WAIT_S="8", GPUS36_X_POLL_S="1")
    env.update(extra)
    return subprocess.run(["bash", str(MOE / "gpus36.sh"), *args], env=env, capture_output=True, text=True,
                          timeout=timeout)


def gm_call(fakes, *args):
    return subprocess.run(["bash", "tools/gpu_model.sh", *args], cwd=fakes["dir"] / "chip", env=fakes["env"],
                          capture_output=True, text=True, timeout=30).stdout


def res_pid(fakes) -> int | None:
    p = fakes["dir"] / "state" / "reservation.pid"
    return int(p.read_text()) if p.exists() and p.read_text().strip() else None


def alive(pid) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except (OSError, TypeError):
        return False


def test_gpus36_parses():
    for s in ("gpus36.sh", "d1_delete_checkpoint.sh", "make_chain_moe.sh"):
        assert subprocess.run(["bash", "-n", str(MOE / s)]).returncode == 0, s


def test_gpus36_refuses_test_overrides_outside_test_mode(fakes):
    env = dict(fakes["env"], GPUS36_X_STATE="/tmp/x")
    r = subprocess.run(["bash", str(MOE / "gpus36.sh"), "status"], env=env, capture_output=True, text=True)
    assert r.returncode == 2 and "for tests" in r.stdout


def test_take_stops_the_server_and_holds_gpus(fakes):
    gm_call(fakes, "start")
    assert wait_for(lambda: gm_call(fakes, "status").startswith("ready"))
    server = int((fakes["dir"] / "gm_run" / "pid").read_text())
    r = gpus36(fakes, "take", "heal42 in 3 h")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "TAKEN: our reservation pid" in r.stdout
    assert not alive(server) and gm_call(fakes, "status").startswith("stopped")
    rp = res_pid(fakes)
    assert rp and alive(rp)
    spec = list((fakes["dir"] / "state").glob("server_spec_*.txt"))
    assert len(spec) == 1 and str(server) in spec[0].read_text()
    calls = (fakes["dir"] / "gm_run" / "calls").read_text()
    assert " stop" in calls and " start" in calls.splitlines()[0]
    # idempotent, and status shows it
    r = gpus36(fakes, "take")
    assert r.returncode == 0 and "already held" in r.stdout
    s = gpus36(fakes, "status")
    assert "our reservation on each of GPUs 3-6: yes" in s.stdout and f"pid {rp}" in s.stdout


def test_take_refuses_foreign_processes(fakes):
    other = start_bg(["sleep", "300"], fakes["env"])
    try:
        register(fakes, 4, other.pid)
        r = gpus36(fakes, "take")
        assert r.returncode == 2 and "are neither the user's gpu_model.sh server" in r.stdout
        assert res_pid(fakes) is None and alive(other.pid)
    finally:
        stop_bg(other)


def test_take_refuses_after_u3s_latest_release(fakes):
    r = gpus36(fakes, "take", GPUS36_X_NOW=str(int(time.mktime((2026, 12, 23, 18, 0, 1, 0, 0, -1)))))
    assert r.returncode == 2 and "U3's latest release" in r.stdout


def test_take_stops_a_server_that_comes_back_in_the_race(fakes):
    gm_call(fakes, "start")
    assert wait_for(lambda: gm_call(fakes, "status").startswith("ready"))
    (fakes["dir"] / "nv" / "harvest_race").touch()        # the fake reservation starts the server as it comes up
    r = gpus36(fakes, "take")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "came back before our reservation" in r.stdout
    assert gm_call(fakes, "status").startswith("stopped")
    assert alive(res_pid(fakes))


def test_take_fails_when_gpus_do_not_empty(fakes):
    (fakes["dir"] / "nv" / "stubborn").touch()          # the server ignores the stop
    gm_call(fakes, "start")
    assert wait_for(lambda: gm_call(fakes, "status").startswith("ready"))
    r = gpus36(fakes, "take", GPUS36_X_TAKE_WAIT_S="3")
    assert r.returncode == 3 and "not empty" in r.stdout and "nothing of ours was started" in r.stdout
    assert res_pid(fakes) is None


def test_release_restarts_the_users_server(fakes):
    gm_call(fakes, "start")
    assert wait_for(lambda: gm_call(fakes, "status").startswith("ready"))
    r = gpus36(fakes, "take")
    assert r.returncode == 0, r.stdout
    taken = (fakes["dir"] / "state" / "taken.env").read_text()
    assert "STOPPED_SERVER=1" in taken and "SERVER_MODEL=qwen3-235b" in taken
    rp = res_pid(fakes)
    r = gpus36(fakes, "release")
    assert r.returncode == 0, r.stdout + r.stderr
    assert not alive(rp)
    assert "starting it: cd" in r.stdout and "SERVER READY: ready: qwen3-235b" in r.stdout
    assert gm_call(fakes, "status").startswith("ready")


def test_release_restarts_only_what_take_stopped(fakes):
    """The verifier's minor finding: release starts the model take stopped (here qwen3.5-35b), and nothing when take
    found no server running."""
    gm_call(fakes, "start", "qwen3.5-35b")
    assert wait_for(lambda: gm_call(fakes, "status").startswith("ready"))
    assert gpus36(fakes, "take").returncode == 0
    r = gpus36(fakes, "release")
    assert r.returncode == 0 and "start qwen3.5-35b" in r.stdout and "SERVER READY: ready: qwen3.5-35b" in r.stdout
    assert gm_call(fakes, "stop")
    assert wait_for(lambda: gm_call(fakes, "status").startswith("stopped"))
    assert gpus36(fakes, "take").returncode == 0                                    # no server running now
    assert "STOPPED_SERVER=0" in (fakes["dir"] / "state" / "taken.env").read_text()
    n_calls = len((fakes["dir"] / "gm_run" / "calls").read_text().splitlines())
    r = gpus36(fakes, "release")
    assert r.returncode == 0 and "none is restarted" in r.stdout
    calls = (fakes["dir"] / "gm_run" / "calls").read_text().splitlines()[n_calls:]
    assert not [c for c in calls if " start" in c], calls
    assert gm_call(fakes, "status").startswith("stopped")


def test_take_starts_the_release_at_watcher_and_a_manual_release_stops_it(fakes):
    assert gpus36(fakes, "take").returncode == 0
    wp_file = fakes["dir"] / "state" / "release_at.pid"
    assert wait_for(lambda: wp_file.exists() and wp_file.read_text().strip().isdigit())
    wp = int(wp_file.read_text())
    assert wait_for(lambda: alive(wp) and b"release-at" in Path(f"/proc/{wp}/cmdline").read_bytes())
    assert b"2026-12-23T18:00:00+01:00" in Path(f"/proc/{wp}/cmdline").read_bytes()
    copy = fakes["dir"] / "state" / "release_at_gpus36.sh"                          # it runs a private copy
    assert str(copy).encode() in Path(f"/proc/{wp}/cmdline").read_bytes()
    assert copy.read_bytes() == (MOE / "gpus36.sh").read_bytes() and stat.S_IMODE(copy.stat().st_mode) == 0o500
    r = gpus36(fakes, "take")                                                       # held: no second watcher
    assert r.returncode == 0 and f"watcher pid {wp} is running" in r.stdout and int(wp_file.read_text()) == wp
    assert "release-at watcher: pid" in gpus36(fakes, "status").stdout
    r = gpus36(fakes, "release")
    assert r.returncode == 0 and f"stopped the release-at watcher pid {wp}" in r.stdout
    assert wait_for(lambda: not alive(wp)) and not wp_file.exists()


def test_the_watcher_releases_at_its_time_and_retries_while_refused(fakes):
    gm_call(fakes, "start")
    assert wait_for(lambda: gm_call(fakes, "status").startswith("ready"))
    assert gpus36(fakes, "take").returncode == 0
    wp = int((fakes["dir"] / "state" / "release_at.pid").read_text())
    for kill in (os.killpg, os.kill):                                               # the real-time watcher of take
        try:
            kill(wp, signal.SIGKILL)
        except OSError:
            pass
    assert wait_for(lambda: not alive(wp))
    rp = res_pid(fakes)
    lock = fakes["dir"] / "MOE_TRAINING.lock"
    holder = start_bg(["flock", str(lock), "sleep", "4"], fakes["env"])            # a stage holds the lock for 4 s
    assert wait_for(lambda: lock.exists())
    at = time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(time.time() + 2))
    r = gpus36(fakes, "release-at", at, GPUS36_X_RETRY_S="1", timeout=90)
    holder.wait(timeout=30)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "RELEASE REFUSED: an MoE training stage holds" in r.stdout and "retrying in" in r.stdout
    assert "RELEASE-AT: release done (exit 0)" in r.stdout and not alive(rp)
    assert gm_call(fakes, "status").startswith("ready")
    r = gpus36(fakes, "release-at", time.strftime("%Y-%m-%dT%H:%M:%S%z"), timeout=30)
    assert r.returncode == 0 and "nothing to release" in r.stdout                   # no reservation: does nothing


def test_take_race_failure_leaves_nothing_of_ours_running(fakes):
    (fakes["dir"] / "nv" / "harvest_race").touch()        # the server comes back as the reservation starts ...
    (fakes["dir"] / "nv" / "stubborn").touch()            # ... and ignores the stop
    r = gpus36(fakes, "take", GPUS36_X_TAKE_WAIT_S="3")
    assert r.returncode == 3 and "nothing of ours is left running" in r.stdout, r.stdout
    rp = res_pid(fakes)
    assert rp is None or wait_for(lambda: not alive(rp))


def test_release_waits_for_the_harvest_loop(fakes):
    gm_call(fakes, "start")
    assert wait_for(lambda: gm_call(fakes, "status").startswith("ready"))
    r = gpus36(fakes, "take")
    assert r.returncode == 0
    # the harvest loop restarts the server by itself shortly after the release
    helper = start_bg(["bash", "-c", f"sleep 3; cd {fakes['dir'] / 'chip'} && tools/gpu_model.sh start"], fakes["env"])
    r = gpus36(fakes, "release", GPUS36_X_RELEASE_WAIT_S="20")
    helper.wait(timeout=30)
    assert r.returncode == 0 and "SERVER READY" in r.stdout and "starting it" not in r.stdout


def test_release_refuses_while_an_moe_job_runs(fakes):
    assert gpus36(fakes, "take").returncode == 0
    rp = res_pid(fakes)
    job = start_bg(["sleep", "300"], fakes["env"])
    try:
        register(fakes, 3, job.pid)
        r = gpus36(fakes, "release")
        assert r.returncode == 2 and "other than our reservation" in r.stdout and alive(rp)
    finally:
        stop_bg(job)
    lock = fakes["dir"] / "MOE_TRAINING.lock"
    holder = start_bg(["flock", str(lock), "sleep", "300"], fakes["env"])
    try:
        assert wait_for(lambda: lock.exists())
        time.sleep(0.3)
        r = gpus36(fakes, "release")
        assert r.returncode == 2 and "holds" in r.stdout and alive(rp)
    finally:
        stop_bg(holder)


def test_reservation_does_not_keep_the_gpus36_lock(fakes):
    assert gpus36(fakes, "take").returncode == 0
    lock = fakes["dir"] / "state" / "gpus36.lock"
    r = subprocess.run(["flock", "-n", str(lock), "true"])
    assert r.returncode == 0                      # the detached reservation did not inherit fd 8


def test_gpu_reserve_refuses_without_marker():
    src = (MOE / "gpu_reserve.py").read_text()
    assert "--mmbu-moe-reservation" in src and "os.getpid()" in src
    r = subprocess.run([sys.executable, str(MOE / "gpu_reserve.py"), "--pidfile", "/nonexistent/x"],
                       capture_output=True, text=True, env={"PATH": os.environ["PATH"], "CUDA_VISIBLE_DEVICES": ""})
    assert r.returncode != 0 and "--mmbu-moe-reservation must be given" in r.stderr


# ---------------------------------------------------------------------------------------------------- export, D-1

STUB_EXPORT = '''"""stub package.export for tests/test_moe_tools.py: byte-exact copy into one file, config, report ok"""
import argparse
import json
import shutil
from pathlib import Path

from package.safetensors_io import write_filtered

ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--sibling", required=True)
ap.add_argument("--track", type=int, choices=[2, 3], default=None)
ap.add_argument("--base", default=None)
ap.add_argument("--moe-over-12b-answers", dest="moe_answers", default=None)
a = ap.parse_args()
ck, out = Path(a.checkpoint), Path(a.out)
out.mkdir(parents=True, exist_ok=True)
files = sorted(p for p in ck.glob("*.safetensors") if p.name != "fp32_overrides.safetensors")
write_filtered(files, out / "model.safetensors", lambda n: not n.startswith("mtp."))
shutil.copyfile(ck / "config.json", out / "config.json")
ok = Path(a.out).name != "fail_export"
(out / "export_report.json").write_text(json.dumps({"ok": ok, "args": vars(a)}))
print(json.dumps({"ok": ok}))
'''
STUB_SFT = r'''#!/bin/bash
# stub train/sft.sh for tests/test_moe_tools.py. It carries the strings tools/moe/make_chain_moe.sh checks:
# MAX_STEPS=${8:--1} "${@:9}" ${MODEL_TYPE:+--model_type "$MODEL_TYPE"} SAVE_STEPS=${SAVE_STEPS:-1000}
# --packing true --padding_free true --max_length 16384 --seed "${SEED:-42}" --data_seed "${DATA_SEED:-42}"
# "${TRAINABLE_ARGS[@]}" --learning_rate "$LR"
set -eo pipefail
cd "$(dirname "$0")/.."
source train/trainable_args.sh
echo "$*" > "$STUB_OUT/sft_args.txt"
if [ -n "${STUB_FAIL:-}" ]; then   # a failed stage: a checkpoint at step 5, no final summary
  V=$STUB_C/$4/v0-20261221-020000
  mkdir -p "$V/checkpoint-5/global_step5"
  cp "$1"/*.safetensors "$1"/config.json "$V/checkpoint-5/"
  for s in 1 2 3 4 5; do   # ms-swift's step lines: 3 s a step, 4 s for the 4th (the measured step time a resume uses)
    echo "{\"loss\": 0.9, \"grad_norm\": 1.5, \"global_step/max_steps\": \"$s/10\", \"elapsed_time\": \"$((s * 3 + (s >= 4)))s\"}" >> "$V/logging.jsonl"
  done
  exit 1
fi
env | grep -E '^(SEED|DATA_SEED|TRAINABLE|SAVE_STEPS|MODEL_TYPE|CUDA_VISIBLE_DEVICES|HF_HUB_OFFLINE)=' | sort > "$STUB_OUT/sft_env.txt"
printf '%s\n' "${TRAINABLE_ARGS[@]}" > "$STUB_OUT/trainable_args.txt"
V=$STUB_C/$4/v0-20261221-020000
mkdir -p "$V/checkpoint-10/global_step10"
cp "$1"/*.safetensors "$1"/config.json "$V/checkpoint-10/"
[ -f "$1/model.safetensors.index.json" ] && cp "$1/model.safetensors.index.json" "$V/checkpoint-10/"
echo '{"global_step": 10}' > "$V/checkpoint-10/trainer_state.json"; echo global_step10 > "$V/checkpoint-10/latest"
for s in 5 10; do echo "{\"loss\": 0.9, \"grad_norm\": 1.5, \"global_step/max_steps\": \"$s/10\"}" >> "$V/logging.jsonl"; done
echo '{"train_runtime": 12.0, "train_loss": 0.8, "global_step/max_steps": "10/10"}' >> "$V/logging.jsonl"
exit 1   # as the fp32_from_zero epilogue fails on Qwen3.6's BF16 GDN tensors
'''


STUB_EXPORT_RUN = r'''#!/bin/bash
# stub of task B1's tools/moe/export_run.sh for tests/test_moe_tools.py, with the interface the generator checks:
# CK=${1:-  OUT=${2:-  SIB=${3:-  EXPECT_EXPERTS EXPECT_TOPK EXPECT_TOTAL EXPECT_ACTIVE  LOG=${EXPORT_LOG:-
# VJ=${OUT}_verify.json  EXPORT-VERIFIED  mv "$PART" "$OUT"
set -euo pipefail
cd "$(dirname "$0")/../.."
CK=${1:-/none}; OUT=${2:-/none}; SIB=${3:-Qwen/Qwen3.6-35B-A3B}
LOG=${EXPORT_LOG:-/dev/null}; PART=$OUT.partial; VJ=${OUT}_verify.json
log() { echo "$(date -Is) $*" | tee -a "$LOG"; }
echo "$EXPECT_EXPERTS $EXPECT_TOPK $EXPECT_TOTAL $EXPECT_ACTIVE $SIB $CK" > "$STUB_OUT/export_expect.txt"
[ -e "$OUT" ] && { log "ABORT: $OUT exists"; exit 1; }
uv run --no-sync python -m package.export --checkpoint "$CK" --out "$PART" --sibling "$SIB" >> "$LOG" 2>&1
uv run --no-sync python -m tools.moe.moe_checks verify-export --checkpoint "$CK" --export "$PART" \
  --experts "$EXPECT_EXPERTS" --total "$EXPECT_TOTAL" --out "$VJ" ${MOE_CHECKS_GEOMETRY:+--geometry "$MOE_CHECKS_GEOMETRY"} >> "$LOG" 2>&1
mv "$PART" "$OUT"
log "EXPORT-VERIFIED: $OUT (report $VJ)"
'''


def make_code_repo(root: Path) -> tuple[Path, str]:
    """A throw-away git repository with a moe-route branch: the real tools/moe scripts, moe_checks, trainable_args,
    safetensors_io and pyproject/uv.lock, with a stub package/export.py and train/sft.sh."""
    repo = root / "repo"
    for rel in ("train/trainable_args.sh", "envs/train/env.sh", "envs/train/pyproject.toml", "tools/__init__.py",
                "tools/moe/__init__.py", "tools/moe/moe_checks.py",
                "tools/moe/d1_delete_checkpoint.sh", "tools/moe/gpus36.sh", "tools/moe/gpu_reserve.py",
                "package/__init__.py", "package/safetensors_io.py", "pyproject.toml", "uv.lock"):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / rel, repo / rel)
    (repo / "package" / "export.py").write_text(STUB_EXPORT)
    _exe(repo / "train" / "sft.sh", STUB_SFT)
    _exe(repo / "tools" / "moe" / "export_run.sh", STUB_EXPORT_RUN)
    (repo / "tools" / "moe" / "verify_export.py").write_text('"""stub of task B1\'s verify_export.py"""\n')
    git(root, "init", "-q", "-b", "moe-route", str(repo))
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "run 1 code")
    run1 = git(repo, "rev-parse", "HEAD")
    (repo / "docs.md").write_text("later\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "B1-B3")
    return repo, run1


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                           "-c", "commit.gpgsign=false", *args], check=True, capture_output=True, text=True).stdout.strip()


def d1(tmp_path, fakes, *args, geo=True):
    env = dict(fakes["env"], D1_TEST="1", D1_X_W=str(tmp_path / "w"))
    if geo:
        env["D1_X_GEOMETRY"] = TINY_ARG
    return subprocess.run(["bash", str(MOE / "d1_delete_checkpoint.sh"), *args], env=env, capture_output=True,
                          text=True, timeout=120)


def make_run(tmp_path, run="sft_t3_q36moe72_v94_heal", export=True):
    rd = tmp_path / "w" / "ckpt" / run
    ck = rd / "v0-1" / "checkpoint-10"
    make_model(ck, 72, "per_expert")
    (ck / "global_step10").mkdir()
    (ck / "global_step10" / "zero_pp_rank_0_mp_rank_00_optim_states.pt").write_bytes(b"x" * 100)
    for f, v in (("trainer_state.json", "{}"), ("args.json", "{}"), ("latest", "global_step10")):
        (ck / f).write_text(v)
    (rd / "v0-1" / "logging.jsonl").write_text("{}\n")
    os.symlink("checkpoint-10", rd / "v0-1" / "last-checkpoint")
    if export:
        make_export(ck, rd / "export")
        (rd / "export_verify.json").write_text(json.dumps({"ok": True}))     # tools/moe/verify_export.py's record
    return rd, ck


def test_d1_deletes_only_after_a_fresh_verification(tmp_path, fakes):
    rd, ck = make_run(tmp_path)
    r = d1(tmp_path, fakes, rd.name, "--confirm", rd.name)
    assert r.returncode == 0, r.stdout + r.stderr
    assert not ck.exists() and not (rd / "v0-1" / "last-checkpoint").exists()
    assert (rd / "v0-1" / "logging.jsonl").exists() and (rd / "export" / "model.safetensors").exists()
    assert sorted(p.name for p in (rd / "d1_kept").iterdir()) == ["args.json", "config.json", "latest",
                                                                  "trainer_state.json"]
    rec = (tmp_path / "w" / "scratch" / "coordinator" / "moe" / "d1_deletions.log").read_text()
    assert f"D-1 {rd.name}: deleted {ck}" in rec and (rd / "D1_DELETED").exists()
    assert json.loads((rd / "d1_verify.json").read_text())["ok"] is True
    assert sorted(p.name for p in (rd / "export").iterdir()) == ["config.json", "export_report.json", "model.safetensors"]


@pytest.mark.parametrize("case", ["confirm", "name", "no_export_ok", "no_verify_ok", "partial", "differs", "busy",
                                  "busy_export_run"])
def test_d1_refusals_delete_nothing(tmp_path, fakes, case):
    run = "sft_t3_q36moe72_v94_heal" if case != "name" else "sft_t3_08b_v95"
    rd, ck = make_run(tmp_path, run)
    args = [run, "--confirm", run]
    holder = None
    if case == "confirm":
        args = [run, "--confirm", run + "x"]
    elif case == "no_export_ok":
        (rd / "export" / "export_report.json").write_text(json.dumps({"ok": False}))
    elif case == "no_verify_ok":
        (rd / "export_verify.json").unlink()
    elif case == "partial":
        (rd / "export.partial").mkdir()
    elif case == "differs":
        flip_byte(rd / "export", "model.language_model.layers.0.mlp.experts.3.up_proj.weight")
    elif case == "busy":
        holder = start_bg(["bash", "-c", f"exec -a 'python -m package.export --checkpoint {ck}/' sleep 300"],
                          fakes["env"])
        time.sleep(0.3)
    elif case == "busy_export_run":
        holder = start_bg(["bash", "-c", f"exec -a 'bash tools/moe/export_run.sh {ck} {rd}/export' sleep 300"],
                          fakes["env"])
        time.sleep(0.3)
    try:
        r = d1(tmp_path, fakes, *args)
    finally:
        if holder:
            stop_bg(holder)
    assert r.returncode != 0 and ck.exists() and (ck / "global_step10").exists(), r.stdout
    assert not (rd / "D1_DELETED").exists()


def test_d1_refuses_unknown_expert_counts_outside_tests(tmp_path, fakes):
    rd, ck = make_run(tmp_path)
    (rd / "export" / "config.json").write_text(json.dumps(tiny_config(64)))
    r = d1(tmp_path, fakes, rd.name, "--confirm", rd.name, geo=False)
    assert r.returncode == 2 and "not 72 (X_P) or 256 (X_U)" in r.stdout and ck.exists()


# ---------------------------------------------------------------------------------------------------- the generator

REV = "345d467b117d1fd5eda9b879a5988de9ae5f47a7"
RUN1_EXPORT_LOG = (   # tools/moe/export_run.sh's lines as run 1's export wrote them (148 s from start to verified)
    "2026-12-20T10:13:54+01:00 export_run start: checkpoint /c/sft_t3_q36moe_v94_nr/v0-1/checkpoint-10124 -> "
    "/c/sft_t3_q36moe_v94_nr/export (sibling Qwen/Qwen3.6-35B-A3B; repo /r at 16e93b6)\n"
    "2026-12-20T10:13:54+01:00 1/2 package.export\n"
    "2026-12-20T10:14:58+01:00 2/2 tools/moe/verify_export (sibling dir /s)\n"
    "2026-12-20T10:16:22+01:00 EXPORT-VERIFIED: /c/sft_t3_q36moe_v94_nr/export (report /c/v.json); the checkpoint "
    "/c/x is untouched\n")


@pytest.fixture
def world(tmp_path, fakes):
    w = tmp_path / "w"
    for d in ("ckpt", "logs", "scratch/coordinator/moe/user_vllm", "sft/v94", "eval_moe/prune_k72/ms1"):
        (w / d).mkdir(parents=True)
    rows = "".join(json.dumps({"messages": [], "i": i}) + "\n" for i in range(3))
    (w / "sft" / "v94" / "full.jsonl").write_text(rows)
    (w / "sft" / "v94" / "V94_TRAIN_GO").write_text("3\n")
    sha = hashlib.sha256(rows.encode()).hexdigest()
    hub = w / "hub" / "models--Qwen--Qwen3.6-35B-A3B"
    (hub / "refs").mkdir(parents=True)
    (hub / "refs" / "main").write_text(REV)
    make_model(hub / "snapshots" / REV, 256, shards=2, tokenizer=True)
    pd = w / "ckpt" / "q36moe72_xp_base"
    make_model(pd, 72)
    ms1 = w / "eval_moe" / "prune_k72" / "ms1" / "ms1_report.json"
    ms1.write_text(json.dumps({"ok": True, "checks": {"static": True, "transformers_load": True}}))
    (w / "logs" / "export_sft_t3_q36moe_v94_nr.log").write_text(RUN1_EXPORT_LOG)    # run 1's measured export, 148 s
    repo, run1 = make_code_repo(tmp_path)
    env = dict(fakes["env"])
    env.update(MAKE_CHAIN_MOE_TEST="1", MAKE_MOE_X_W=str(w), MAKE_MOE_X_REPO=str(repo), MAKE_MOE_X_PYPROJ=str(REPO),
               MAKE_MOE_X_HUB=str(w / "hub"), MAKE_MOE_X_TRAIN_VENV=str(tmp_path / "no_train_venv"),
               MAKE_MOE_X_RUN1_CODE=run1, MAKE_MOE_X_D_ROWS="3", MAKE_MOE_X_D_SHA=sha, MAKE_MOE_X_SKIP_SYNC="1",
               MAKE_MOE_X_GEOMETRY=TINY_ARG, MAKE_MOE_X_TOTAL=str(TINY.total(72)),
               MAKE_MOE_X_ACTIVE=str(TINY.active(TINY.total(72), 72)), MAKE_MOE_X_POLL_S="1",
               MAKE_MOE_X_CONFIRM_S="1", MAKE_MOE_X_NOW=str(int(time.mktime((2026, 12, 20, 16, 0, 0, 0, 0, -1)))),
               COMMIT=git(repo, "rev-parse", "HEAD"))
    for k in ("KIND", "SEED", "PRUNED_DIR", "MS1_RECORD", "MS1_OK", "XU_BASIS", "XU_OK", "EXPORT_ARGS", "SAVE_STEPS",
              "LATEST_START", "RECIPE_DIFF_OK"):
        env.pop(k, None)
    return {"w": w, "repo": repo, "run1": run1, "pd": pd, "ms1": ms1, "env": env, "tmp": tmp_path, "fakes": fakes}


HEAL = {"KIND": "heal", "SEED": "42", "MS1_OK": "MS1 passed (test)"}


def make(world, **kw):
    env = dict(world["env"])
    if kw.get("KIND", "heal") == "heal" and "PRUNED_DIR" not in kw:
        env.update(PRUNED_DIR=str(world["pd"]), MS1_RECORD=str(world["ms1"]))
    env.update({k: v for k, v in kw.items() if v is not None})
    env = {k: v for k, v in env.items() if v is not None}
    return subprocess.run(["bash", str(MOE / "make_chain_moe.sh")], env=env, capture_output=True, text=True,
                          timeout=180)


def chain_of(world, tag) -> Path:
    return world["w"] / "scratch" / "coordinator" / "moe" / f"chain_moe_{tag}" / f"chain_moe_{tag}.sh"


@needs_chains
def test_generates_the_heal42_chain(world):
    r = make(world, **HEAL)
    assert r.returncode == 0, r.stdout + r.stderr
    g = chain_of(world, "heal42")
    assert stat.S_IMODE(g.stat().st_mode) == 0o400
    assert subprocess.run(["bash", "-n", str(g)]).returncode == 0
    t = g.read_text()
    pd = world["pd"]
    for want in (f"MODEL={pd}", "R=sft_t3_q36moe72_v94_heal", "PEAK_GB=218", "E10_GIB=640",
                 "export SEED=42 DATA_SEED=42 TRAINABLE=moe_heal SAVE_STEPS=1000 MODEL_TYPE=qwen3_5_moe",
                 'exec train/sft.sh "$MODEL" 3,4,5,6 "$D" "$R" 2 1e-5 zero3 -1 --router_aux_loss_coef 0.001',
                 f"export EXPECT_EXPERTS=72 EXPECT_TOPK=8 EXPECT_TOTAL={TINY.total(72)} "
                 f"EXPECT_ACTIVE={TINY.active(TINY.total(72), 72)} EXPORT_LOG=",
                 'exec tools/moe/export_run.sh "$ck" "$C/$R/export" Qwen/Qwen3.6-35B-A3B )',
                 "HF_HUB_OFFLINE=1", "K2: heal seed 42 must be running by Mon 2026-12-21 12:00 CET"):
        assert want in t, want
    k2 = int(time.mktime((2026, 12, 21, 12, 0, 0, 0, 0, -1)))
    assert f"LATEST_START={k2}" in t
    pins = (g.parent / "PINS").read_text()
    assert "TRAINABLE=moe_heal" in pins and f"MODEL_DIR={pd}" in pins and "CHAIN_SHA256=" in pins
    assert (g.parent / "code" / "tools" / "moe" / "export_run.sh").exists()
    assert (g.parent / "CODE_COMMIT").read_text().strip() == world["env"]["COMMIT"]
    # the verbatim helpers are chain_v95a's and chain_v95b's own text
    for fn in ("log() {", "note_fail() {", "free_gb() {", "data_ok() {", "losses_ok() {"):
        line = next(x for x in t.splitlines() if x.startswith(fn))
        assert line in V95A.read_text() or line in V95B.read_text()


@needs_chains
@pytest.mark.parametrize("over, want", [
    ({"MAKE_MOE_X_NOW": str(int(time.mktime((2026, 12, 21, 12, 0, 1, 0, 0, -1))))}, "has passed"),
    ({"MS1_OK": None}, "MS1_OK"),
    ({"MS1_OK": "two\nlines"}, "MS1_OK"),
    ({"SEED": "7"}, "KIND=heal SEED=42|2|3"),
    ({"SAVE_STEPS": "2000"}, "SAVE_STEPS must be 500..1125"),
    ({"EXPORT_ARGS": "--sibling Qwen/Qwen3.6-35B-A3B --track 3"}, "EXPORT_ARGS is gone"),
    ({"COMMIT": None}, "set COMMIT"),
    ({"MAKE_MOE_X_D_SHA": "0" * 64}, "sha256 of"),
    ({"LATEST_START": "2026-12-21T13:00:00+01:00"}, "may only be earlier"),
])
def test_heal42_refusals(world, over, want):
    env_over = dict(HEAL)
    env_over.update(over)
    if over.get("COMMIT", "x") is None:
        world["env"].pop("COMMIT")
        env_over.pop("COMMIT")
    if "MS1_OK" in over and over["MS1_OK"] is None:
        env_over.pop("MS1_OK")
    r = make(world, **env_over)
    assert r.returncode != 0 and want in r.stdout, r.stdout + r.stderr
    assert not chain_of(world, "heal42").parent.exists()


@needs_chains
def test_heal42_refuses_a_failed_or_late_ms1_and_a_wrong_pruned_base(world):
    world["ms1"].write_text(json.dumps({"ok": False, "checks": {"static": True, "vllm": False}}))
    r = make(world, **HEAL)
    assert r.returncode != 0 and "does not record a pass" in r.stdout
    world["ms1"].write_text(json.dumps({"ok": True, "checks": {"static": True}}))
    k1_after = time.mktime((2026, 12, 21, 6, 0, 5, 0, 0, -1))
    os.utime(world["ms1"], (k1_after, k1_after))
    r = make(world, **HEAL)
    assert r.returncode != 0 and "after K1" in r.stdout
    os.utime(world["ms1"], None)
    bad = world["w"] / "ckpt" / "q36moe64"
    make_model(bad, 64)
    r = make(world, PRUNED_DIR=str(bad), MS1_RECORD=str(world["ms1"]), **HEAL)
    assert r.returncode != 0 and "not a 72-expert" in r.stdout, r.stdout
    r = make(world, PRUNED_DIR="/tmp/elsewhere", MS1_RECORD=str(world["ms1"]), **HEAL)
    assert r.returncode != 0 and "must be under" in r.stdout


@needs_chains
def test_refuses_a_commit_off_moe_route_or_without_the_mode_or_with_a_recipe_diff(world):
    repo = world["repo"]
    git(repo, "checkout", "-q", "-b", "other", world["run1"])
    (repo / "x.md").write_text("x\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "off route")
    r = make(world, COMMIT=git(repo, "rev-parse", "HEAD"), **HEAL)
    assert r.returncode != 0 and "not on branch moe-route" in r.stdout
    git(repo, "checkout", "-q", "moe-route")
    t = (repo / "train" / "trainable_args.sh").read_text().replace("  moe_heal)", "  moe_heal_old)")
    (repo / "train" / "trainable_args.sh").write_text(t)
    git(repo, "commit", "-q", "-am", "no moe_heal")
    r = make(world, COMMIT=git(repo, "rev-parse", "HEAD"), **HEAL)
    assert r.returncode != 0 and "has no TRAINABLE=moe_heal" in r.stdout
    git(repo, "revert", "--no-edit", "HEAD")
    with open(repo / "train" / "sft.sh", "a") as fh:
        fh.write("# changed\n")
    git(repo, "commit", "-q", "-am", "sft.sh changed")
    head = git(repo, "rev-parse", "HEAD")
    r = make(world, COMMIT=head, **HEAL)
    assert r.returncode != 0 and "RECIPE_DIFF_OK" in r.stdout
    r = make(world, COMMIT=head, RECIPE_DIFF_OK="reviewed: comment only", **HEAL)
    assert r.returncode == 0, r.stdout
    assert "accepted: reviewed: comment only" in chain_of(world, "heal42").read_text()


@needs_chains
def test_refuses_an_existing_run_or_chain(world):
    (world["w"] / "ckpt" / "sft_t3_q36moe72_v94_heal").mkdir()
    r = make(world, **HEAL)
    assert r.returncode != 0 and "exists" in r.stdout


@needs_chains
def test_later_heals_share_heal42s_keep_set(world):
    r = make(world, KIND="heal", SEED="2", MS1_OK="x")
    assert r.returncode != 0 and "chain_moe_heal42/PINS is missing" in r.stdout
    assert make(world, **HEAL).returncode == 0
    other = world["w"] / "ckpt" / "q36moe72_other"
    make_model(other, 72, seed=5)
    r = make(world, KIND="heal", SEED="2", MS1_OK="x", PRUNED_DIR=str(other), MS1_RECORD=str(world["ms1"]))
    assert r.returncode != 0 and "not heal seed 42's pruned base" in r.stdout
    r = make(world, KIND="heal", SEED="2", MS1_OK="x")
    assert r.returncode == 0, r.stdout
    t = chain_of(world, "heal2").read_text()
    k3 = int(time.mktime((2026, 12, 22, 12, 0, 0, 0, 0, -1)))
    assert "R=sft_t3_q36moe72_v94_heal_d2" in t and "export SEED=2 DATA_SEED=2 TRAINABLE=moe_heal" in t
    assert f"LATEST_START={k3 - 10 * 3600}" in t


@needs_chains
def test_xu_seed_chains(world):
    at15 = str(int(time.mktime((2026, 12, 20, 15, 0, 0, 0, 0, -1))))
    r = make(world, KIND="xu", SEED="3", XU_BASIS="gapfill", XU_OK="calibration code not ready")
    assert r.returncode != 0 and "only X_U seed 2 may fill the gap" in r.stdout
    r = make(world, KIND="xu", SEED="2", XU_BASIS="written", XU_OK="answers filed")
    assert r.returncode != 0 and "office_hours_log" in r.stdout
    r = make(world, KIND="xu", SEED="2", XU_BASIS="gapfill", XU_OK="x", SAVE_STEPS="900")
    assert r.returncode != 0 and "SAVE_STEPS 1000" in r.stdout
    (world["w"] / "hub" / "models--Qwen--Qwen3.6-35B-A3B" / "refs" / "main").write_text("0" * 40)
    r = make(world, KIND="xu", SEED="2", XU_BASIS="gapfill", XU_OK="x", MAKE_MOE_X_NOW=at15)
    assert r.returncode != 0 and "refs/main" in r.stdout
    (world["w"] / "hub" / "models--Qwen--Qwen3.6-35B-A3B" / "refs" / "main").write_text(REV)
    r = make(world, KIND="xu", SEED="2", XU_BASIS="gapfill", XU_OK="calibration code not ready at 16:00")
    assert r.returncode != 0 and "has passed" in r.stdout and "MS1 by K1" in r.stdout   # K1 - 14 h = Sun 16:00
    r = make(world, KIND="xu", SEED="2", XU_BASIS="gapfill", XU_OK="calibration code not ready at 15:00",
             MAKE_MOE_X_NOW=at15)
    assert r.returncode == 0, r.stdout + r.stderr
    t = chain_of(world, "xu2").read_text()
    k1 = int(time.mktime((2026, 12, 21, 6, 0, 0, 0, 0, -1)))
    for want in ("MODEL=Qwen/Qwen3.6-35B-A3B", "R=sft_t3_q36moe_v94_nr_d2", "PEAK_GB=339",
                 "export SEED=2 DATA_SEED=2 TRAINABLE=moe_nonrouted SAVE_STEPS=1000 \\",
                 'exec train/sft.sh "$MODEL" 3,4,5,6 "$D" "$R" 2 2e-5 zero3 -1 --router_aux_loss_coef 0.001',
                 "export EXPECT_EXPERTS=256 EXPECT_TOPK=8 EXPECT_TOTAL=35107181936 EXPECT_ACTIVE=3901560176 EXPORT_LOG=",
                 f"LATEST_START={k1 - 14 * 3600}", f"REFS_WANT={REV}"):
        assert want in t, want
    assert "MODEL_TYPE=" not in t.split("( cd \"$CODE\" && export ")[1].split("\n")[0]   # run 1 passed none


RULE_STATUS_TEMPLATE_COMMIT = "27852b7715e5b67a1cf02e0eddf1aa91959a7ae6"   # feat-031: RULE_STATUS.txt first committed


@needs_chains
def test_xu_written_basis_needs_q1_to_q3_yes_in_rule_status_at_commit(world):
    ok = "Q1-Q3 filed: docs/office_hours_log.md rows of 2026-12-22"
    r = make(world, KIND="xu", SEED="2", XU_BASIS="written", XU_OK=ok)
    assert r.returncode != 0 and "does not say Q1=yes" in r.stdout, r.stdout
    assert not chain_of(world, "xu2").parent.exists()                                   # nothing left behind
    repo = world["repo"]
    # the template (every question unanswered): the file itself now holds the answers filed on 2026-12-20
    rs = subprocess.run(["git", "-C", str(REPO), "show", f"{RULE_STATUS_TEMPLATE_COMMIT}:tools/moe/RULE_STATUS.txt"],
                        check=True, capture_output=True, text=True).stdout
    assert rs.count("=unanswered") == 3
    (repo / "tools" / "moe" / "RULE_STATUS.txt").write_text(rs.replace("Q1=unanswered", "Q1=yes")
                                                            .replace("Q2=unanswered", "Q2=yes"))
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "answers")
    r = make(world, KIND="xu", SEED="2", XU_BASIS="written", XU_OK=ok, COMMIT=git(repo, "rev-parse", "HEAD"))
    assert r.returncode != 0 and "does not say Q3=yes" in r.stdout
    (repo / "tools" / "moe" / "RULE_STATUS.txt").write_text(rs.replace("Q1=unanswered", "Q1=yes")
                                                            .replace("Q2=unanswered", "Q2=yes")
                                                            .replace("Q3=unanswered", "Q3=yes"))
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "answers 2")
    r = make(world, KIND="xu", SEED="2", XU_BASIS="written", XU_OK=ok, COMMIT=git(repo, "rev-parse", "HEAD"))
    assert r.returncode == 0, r.stdout + r.stderr


@needs_chains
def test_refuses_a_snapshot_that_carries_the_train_venv(world):
    repo = world["repo"]
    os.symlink("/nonexistent/venv", repo / "envs" / "train" / ".venv")
    git(repo, "add", "-f", "envs/train/.venv")
    git(repo, "commit", "-q", "-m", "a committed venv link")
    r = make(world, COMMIT=git(repo, "rev-parse", "HEAD"), **HEAL)
    assert r.returncode != 0 and "differ from run 1's code" in r.stdout              # envs/train/ changed: first guard
    r = make(world, COMMIT=git(repo, "rev-parse", "HEAD"), RECIPE_DIFF_OK="test of the second guard", **HEAL)
    assert r.returncode != 0 and "carries envs/train/.venv" in r.stdout
    assert not chain_of(world, "heal42").parent.exists()


def test_gitignore_ignores_the_worktree_train_venv_link():
    r = subprocess.run(["git", "-C", str(REPO), "check-ignore", "-q", "envs/train/.venv"])
    assert r.returncode == 0                                       # the symlink (not a directory) is ignored too


@needs_chains
def test_one_resume_of_a_failed_stage(world):
    """The standing rule 'one resume per failed stage': the failed heal 42 is resumed once from its last checkpoint,
    with the same guards, recipe and export; a second resume is refused."""
    w, fk = world["w"], world["fakes"]
    r = make(world, RESUME="1", **HEAL)
    assert r.returncode != 0 and "only a generated stage is resumed" in r.stdout
    assert make(world, **HEAL).returncode == 0
    g = chain_of(world, "heal42")
    os.symlink(REPO / ".venv", g.parent / "code" / ".venv")
    out = world["tmp"] / "stub_out"
    out.mkdir()
    resv = w / "scratch/coordinator/moe/user_vllm/reservation.pid"
    res = start_bg(["bash", str(fk["dir"] / "fake_reserve.sh"), "--pidfile", str(resv), "--mmbu-moe-reservation"],
                   fk["env"])
    try:
        assert wait_for(lambda: resv.exists())
        env = dict(fk["env"], STUB_OUT=str(out), STUB_C=str(w / "ckpt"), MOE_CHECKS_GEOMETRY=TINY_ARG)
        r = subprocess.run(["bash", str(g)], env=dict(env, STUB_FAIL="1"), capture_output=True, text=True,
                           timeout=240)
        assert r.returncode == 1 and (w / "ckpt" / "chain_moe_heal42.FAILED").exists()
        ck5 = w / "ckpt" / "sft_t3_q36moe72_v94_heal" / "v0-20261221-020000" / "checkpoint-5"
        assert ck5.is_dir() and (g.parent / "state" / "launched").exists()
        r = make(world, RESUME="1", COMMIT="0" * 40, **HEAL)
        assert r.returncode != 0 and "a code fix is a new stage" in r.stdout
        r = make(world, RESUME="1", **HEAL)
        assert r.returncode == 0, r.stdout + r.stderr
        rg = g.parent / "chain_moe_heal42_resume.sh"
        assert stat.S_IMODE(rg.stat().st_mode) == 0o400 and f"RESUME_FROM={ck5}" in rg.read_text()
        # its first attempt ended before K2 (the stub fails at once): heal 42 must be running again by K2
        assert f"LATEST_START={K2_EP}" in rg.read_text() and "5 steps left x 4.00 s/step" in rg.read_text()
        assert f"RESUME_FROM={ck5}" in (g.parent / "PINS_resume").read_text()
        assert make(world, RESUME="1", **HEAL).returncode != 0                          # once
        r = subprocess.run(["bash", str(rg)], env=env, capture_output=True, text=True, timeout=240)
    finally:
        stop_bg(res)
    log = (w / "logs" / "chain_moe_heal42.log").read_text()
    assert r.returncode == 0, log + r.stdout + r.stderr
    assert "the one RESUME of the failed stage" in log and "CHAIN-MOE-heal42-DONE" in log
    args = (out / "sft_args.txt").read_text().split()
    assert args[-2:] == ["--resume_from_checkpoint", str(ck5)] and args[:4] == [str(world["pd"]), "3,4,5,6",
                                                                                str(w / "sft/v94/full.jsonl"),
                                                                                "sft_t3_q36moe72_v94_heal"]
    assert (w / "ckpt" / "chain_moe_heal42.DONE").exists() and (w / "ckpt" / "chain_moe_heal42.FAILED.before_resume").exists()
    assert not (w / "ckpt" / "chain_moe_heal42.FAILED").exists() and (g.parent / "state" / "resumed").exists()
    assert (w / "logs" / "sft_sft_t3_q36moe72_v94_heal.outer.before_resume.log").exists()
    assert json.loads((w / "ckpt" / "sft_t3_q36moe72_v94_heal" / "export_verify.json").read_text())["ok"] is True
    r = make(world, RESUME="1", **HEAL)
    assert r.returncode != 0 and "refused: RESUME=1" in r.stdout                        # done: nothing to resume


# --- the one resume, sized by the stage's own measurements (the re-check's must-fix 1) ---------------------------------
def ep(day: int, hh: int, mm: int = 0, ss: int = 0) -> int:
    return int(time.mktime((2026, 12, day, hh, mm, ss, 0, 0, -1)))


K1_EP, K2_EP, K3_EP = ep(21, 6), ep(21, 12), ep(22, 12)


def rates(n: int, slow_at: int) -> list[int]:
    """n logged intervals (s/step): 100 in the first (outside the last 200 when n > 200: ignored), 7 at slow_at (the
    slowest of the last 200), 3 otherwise."""
    out = [100] + [3] * (n - 1)
    out[slow_at] = 7
    return out


RATES = rates(249, 200)                 # step lines 10 .. 2,500


def swift_time(s: int) -> str:   # ms-swift's elapsed_time ('45s', '30m 36s', '1h 1m 57s', '1d 2h 3m 4s')
    d, r = divmod(s, 86400)
    h, r = divmod(r, 3600)
    m, r = divmod(r, 60)
    return (f"{d}d {h}h {m}m {r}s" if d else f"{h}h {m}m {r}s" if h else f"{m}m {r}s" if m else f"{r}s")


def step_log(rates, every=10, max_steps=10124) -> str:
    """logging.jsonl step lines every `every` steps from step `every` (45 s), then rates[i] s/step for interval i."""
    el, rows = 45, []
    for i in range(len(rates) + 1):
        el += rates[i - 1] * every if i else 0
        rows.append({"loss": 0.9, "grad_norm": 1.2, "global_step/max_steps": f"{(i + 1) * every}/{max_steps}",
                     "elapsed_time": swift_time(el), "train_speed(s/it)": 3.0})
    return "".join(json.dumps(r) + "\n" for r in rows)


def chain_lines(tag: str, run: str, launch: int, end: int | None) -> str:
    """The chain's lines (its template's log() and note_fail()) of a training attempt that failed at `end`."""
    iso = lambda e: time.strftime("%Y-%m-%dT%H:%M:%S+01:00", time.localtime(e))   # noqa: E731  (CET)
    out = (f"{iso(launch)} {tag}: launching {run} on GPUs 3,4,5,6 (nvidia-smi: 3:1MiB ; /home free 800 GiB)\n"
           f"{iso(launch)} {tag}: train/sft.sh pid 1 (log /l/sft_{run}.log)\n")
    if end is not None:
        out += (f"{iso(end)} {tag}: train/sft.sh exit 1 (its fp32_from_zero epilogue may fail; training is judged below)\n"
                f"{iso(end)} FAIL: {tag}: training of {run} did not complete: no final summary\n"
                f"{iso(end)} CHAIN-MOE-{tag}-FAILED\n")
    return out


def failed_stage(world, tag: str, run: str, step: int, logging: str, lines: str) -> None:
    """A generated stage as its chain leaves a failed training (no chain is run here): state/launched, the FAILED
    marker, the last checkpoint at `step` with its version folder's logging.jsonl, and the chain log."""
    (chain_of(world, tag).parent / "state" / "launched").touch()
    (world["w"] / "ckpt" / f"chain_moe_{tag}.FAILED").write_text(f"{tag} chain FAILED: test\n")
    vd = world["w"] / "ckpt" / run / "v0-20261221-080000"
    (vd / f"checkpoint-{step}").mkdir(parents=True)
    (vd / "logging.jsonl").write_text(logging)
    (world["w"] / "logs" / f"chain_moe_{tag}.log").write_text(lines)


def resume_latest(world, tag: str) -> int:
    t = (chain_of(world, tag).parent / f"chain_moe_{tag}_resume.sh").read_text()
    return int(re.search(r"^LATEST_START=(\d+)$", t, re.M).group(1))


H42 = "sft_t3_q36moe72_v94_heal"
NEED_2000 = 8124 * 7 + 148 + 3600      # from checkpoint-2000: 8,124 steps x 7 s + run 1's 148 s export + 1 h = 60,616 s


@needs_chains
@pytest.mark.parametrize("launch, end, now, want", [
    # the re-check's probe: launched Mon 08:00, failed 10:30 (before K2): a resume after K2 is refused
    (ep(21, 8), ep(21, 10, 30), ep(21, 15, 5), "refused"),
    # the same failure, resumed before K2: it must launch by K2 (heal 42 running at K2)
    (ep(21, 8), ep(21, 10, 30), ep(21, 11), K2_EP),
    # first attempt running at K2, failed at 13:00: the resume may launch after K2, if it can export by K3
    (ep(21, 8), ep(21, 13), ep(21, 15, 5), K3_EP - NEED_2000),
    (ep(21, 8), ep(21, 13), K3_EP - NEED_2000, "refused"),                       # too late to export by K3
    # an end exactly at K2 is not running at K2; one second later is
    (ep(21, 8), K2_EP, ep(21, 12, 30), "refused"),
    (ep(21, 8), K2_EP + 1, ep(21, 12, 30), K3_EP - NEED_2000),
])
def test_heal42_resume_follows_k2_and_k3(world, launch, end, now, want):
    assert make(world, **HEAL).returncode == 0
    failed_stage(world, "heal42", H42, 2000, step_log(RATES), chain_lines("heal42", H42, launch, end))
    r = make(world, RESUME="1", MAKE_MOE_X_NOW=str(now), **HEAL)
    if want == "refused":
        assert r.returncode != 0 and "has passed" in r.stdout, r.stdout + r.stderr
        assert not (chain_of(world, "heal42").parent / "chain_moe_heal42_resume.sh").exists()
        return
    assert r.returncode == 0, r.stdout + r.stderr
    assert resume_latest(world, "heal42") == want
    pins = (chain_of(world, "heal42").parent / "PINS_resume").read_text()
    assert ("8124 steps left x 7.00 s/step (the slowest of the last 200 logged intervals" in pins
            and "+ 148 s export" in pins and f"= {NEED_2000} s" in pins), pins
    assert ("was running at K2" in pins) == (end > K2_EP) and ("LATEST_REASON=K2:" in pins) == (want == K2_EP)


@needs_chains
def test_later_slot_resume_is_sized_to_export_by_k3(world):
    """Slot 2 (heal 2): the steps left x the slowest of the last 200 intervals + the slowest measured MoE export + 1 h
    must end before K3; K2 plays no part."""
    assert make(world, **HEAL).returncode == 0
    assert make(world, KIND="heal", SEED="2", MS1_OK="x").returncode == 0
    run = "sft_t3_q36moe72_v94_heal_d2"
    # sorted around run 1's 148 s (the slowest of the three): 100 s and 120 s from the rerun's start (130 s and 150 s from
    # the first start, which a verified export after a rerun does not measure)
    for log, verified in ((f"export_{H42}.log", "20:02:10"), ("export_sft_t3_q36moe_v94_nr_d2.log", "20:02:30")):
        (world["w"] / "logs" / log).write_text(
            "2026-12-21T20:00:00+01:00 export_run start: checkpoint /c/x -> /c/y (sibling s)\n"
            "2026-12-21T20:00:30+01:00 export_run start: checkpoint /c/x -> /c/y (sibling s; the rerun)\n"
            f"2026-12-21T{verified}+01:00 EXPORT-VERIFIED: /c/y (report /c/y.json)\n")
    failed_stage(world, "heal2", run, 2000, step_log(rates(949, 900)), chain_lines("heal2", run, ep(22, 0), ep(22, 1)))
    r = make(world, KIND="heal", SEED="2", MS1_OK="x", RESUME="1", MAKE_MOE_X_NOW=str(ep(22, 1, 30)))
    assert r.returncode != 0 and "has passed" in r.stdout          # K3 - (8,124 x 7 + 148 + 3,600) = Mon 21 19:09:44
    (world["w"] / "ckpt" / run / "v0-20261221-080000" / "checkpoint-9000").mkdir()   # the last one: 1,124 steps left
    need = 1124 * 7 + 148 + 3600
    r = make(world, KIND="heal", SEED="2", MS1_OK="x", RESUME="1", MAKE_MOE_X_NOW=str(ep(22, 1, 30)))
    assert r.returncode == 0, r.stdout + r.stderr
    pins = (chain_of(world, "heal2").parent / "PINS_resume").read_text()
    assert resume_latest(world, "heal2") == K3_EP - need and "+ 148 s export (the slowest measured, logs/export_sft_t3_" \
        "q36moe_v94_nr.log)" in pins and "K2" not in pins.split("LATEST_REASON=")[1].split("\n")[0], pins


@needs_chains
def test_gap_filler_resume_keeps_k1_and_k2_free(world):
    at15 = str(ep(20, 15))
    assert make(world, KIND="xu", SEED="2", XU_BASIS="gapfill", XU_OK="calibration code not ready",
                MAKE_MOE_X_NOW=at15).returncode == 0
    run = "sft_t3_q36moe_v94_nr_d2"
    failed_stage(world, "xu2", run, 10000, step_log(rates(1011, 900)), chain_lines("xu2", run, ep(20, 15), ep(20, 20)))
    need = 124 * 7 + 148 + 3600
    r = make(world, KIND="xu", SEED="2", XU_BASIS="gapfill", XU_OK="x", RESUME="1", MAKE_MOE_X_NOW=str(ep(20, 21)))
    assert r.returncode == 0, r.stdout + r.stderr
    assert resume_latest(world, "xu2") == K1_EP - 4 * 3600 - need               # X_P built (4 h) by K1 after it
    assert "gap-filler (addendum 3)" in (chain_of(world, "xu2").parent / "PINS_resume").read_text()


@needs_chains
@pytest.mark.parametrize("case, want", [
    ("no_export", "no measured MoE export"),
    ("one_step", "fewer than two logged steps"),
    ("no_elapsed", "fewer than two logged steps"),
    ("time_back", "go back"),
    ("no_end_line", "no end line"),
    ("bad_elapsed", "elapsed_time"),
])
def test_resume_refuses_without_its_measurements(world, case, want):
    assert make(world, **HEAL).returncode == 0
    log, end = step_log(RATES), ep(21, 13)
    if case == "no_export":
        (world["w"] / "logs" / "export_sft_t3_q36moe_v94_nr.log").write_text(RUN1_EXPORT_LOG.split("\n")[0] + "\n")
    elif case == "one_step":
        log = log.splitlines()[0] + "\n"
    elif case == "no_elapsed":
        log = "".join(json.dumps({k: x for k, x in json.loads(r).items() if k != "elapsed_time"}) + "\n"
                      for r in log.splitlines())
    elif case == "time_back":
        rows = log.splitlines()
        log = "\n".join(rows[:5] + [rows[3]] + rows[5:]) + "\n"
    elif case == "no_end_line":
        end = None
    elif case == "bad_elapsed":
        log = log.replace('"elapsed_time": "45s"', '"elapsed_time": "45 seconds"')
    failed_stage(world, "heal42", H42, 2000, log, chain_lines("heal42", H42, ep(21, 8), end))
    r = make(world, RESUME="1", MAKE_MOE_X_NOW=str(ep(21, 15, 5)), **HEAL)
    assert r.returncode != 0 and "refused: RESUME=1" in r.stdout and want in r.stdout, r.stdout + r.stderr
    assert not (chain_of(world, "heal42").parent / "chain_moe_heal42_resume.sh").exists()


def test_refuses_test_overrides_outside_test_mode(world):
    env = dict(world["env"], MAKE_CHAIN_MOE_TEST="0", **HEAL)
    r = subprocess.run(["bash", str(MOE / "make_chain_moe.sh")], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode != 0 and "for tests/test_moe_tools.py only" in r.stdout


def test_real_sft_sh_has_what_the_generator_checks():
    src = (MOE / "make_chain_moe.sh").read_text()
    i = src.index("for want in 'MAX_STEPS")
    block = src[i:src.index("; do", i)]
    sft = (REPO / "train" / "sft.sh").read_text()
    wants = ["MAX_STEPS=${8:--1}", '"${@:9}"', '${MODEL_TYPE:+--model_type "$MODEL_TYPE"}', "SAVE_STEPS=${SAVE_STEPS:-1000}",
             "--packing true --padding_free true --max_length 16384", '--seed "${SEED:-42}" --data_seed "${DATA_SEED:-42}"',
             "source train/trainable_args.sh", '"${TRAINABLE_ARGS[@]}" --learning_rate "$LR"']
    for w in wants:
        assert w in sft and w in block, w


# ---------------------------------------------------------------------------------------------------- the chain

def source_chain(world, g: Path, script: str, **env_extra) -> subprocess.CompletedProcess:
    env = dict(world["fakes"]["env"], MOE_CHAIN_TEST="1", **env_extra)
    return subprocess.run(["bash", "-c", f"source {g}; {script}"], env=env, capture_output=True, text=True, timeout=60)


@needs_chains
def test_chain_functions(world):
    assert make(world, **HEAL).returncode == 0
    g = chain_of(world, "heal42")
    ep = lambda *t: int(time.mktime((2026, 12, *t, 0, 0, -1)))   # noqa: E731  (day, hour, minute, second)
    want = {ep(20, 13, 59, 59): 450, ep(20, 14, 0, 0): 380, ep(21, 0, 0, 0): 280, ep(21, 11, 59, 59): 280,
            ep(21, 12, 0, 0): 185, ep(22, 0, 0, 0): 95, ep(22, 8, 0, 0): 40}
    for t, r in want.items():
        assert source_chain(world, g, f"plan_reserve_gb {t}").stdout.strip() == str(r)
    # D-2 at Mon 21 02:00 (reserve 280): 798 GB is the least free space that passes for a heal (798 - 218 - 280 = 300)
    mon2 = str(ep(21, 2, 0, 0))
    ok = source_chain(world, g, "d2_check", MOE_CHAIN_TEST_NOW=mon2, FAKE_DF_B1="798000000000", FAKE_DF_G="743")
    assert ok.returncode == 0 and "D-2 margin 0 GB" in ok.stdout, ok.stdout
    no = source_chain(world, g, "d2_check", MOE_CHAIN_TEST_NOW=mon2, FAKE_DF_B1="797999999999", FAKE_DF_G="743")
    assert no.returncode == 1 and "< 300" in no.stdout
    e10 = source_chain(world, g, "d2_check", MOE_CHAIN_TEST_NOW=str(ep(22, 9, 0, 0)), FAKE_DF_B1="600000000000",
                       FAKE_DF_G="639")
    assert e10.returncode == 1 and "E10(ii)" in e10.stdout
    # D-1: another MoE checkpoint blocks the launch
    assert source_chain(world, g, "other_moe").returncode == 0
    (world["w"] / "ckpt" / "sft_t3_q36moe72_v94_heal" / "v0-x" / "checkpoint-5").mkdir(parents=True)
    assert source_chain(world, g, "other_moe").returncode == 0           # this run's own (a resume starts from it)
    (world["w"] / "ckpt" / "sft_t2_q36moe_v94_nr" / "v0-x" / "checkpoint-100").mkdir(parents=True)
    assert source_chain(world, g, "other_moe").returncode == 0           # Track 2's X: the lock and D-2 guard it
    (world["w"] / "ckpt" / "sft_t3_q36moe_v94_nr" / "v0-x" / "checkpoint-10124").mkdir(parents=True)
    r = source_chain(world, g, "other_moe")
    assert r.returncode == 1 and "checkpoint-10124" in r.stdout
    # GPUs 3-6: our reservation only
    r = source_chain(world, g, "gpus36_ready")
    assert r.returncode == 1 and "reservation is not running" in r.stdout
    fk = world["fakes"]
    res = start_bg(["bash", str(fk["dir"] / "fake_reserve.sh"), "--pidfile",
                    str(world["w"] / "scratch/coordinator/moe/user_vllm/reservation.pid"), "--mmbu-moe-reservation"],
                   fk["env"])
    try:
        assert wait_for(lambda: (world["w"] / "scratch/coordinator/moe/user_vllm/reservation.pid").exists())
        assert wait_for(lambda: source_chain(world, g, "gpus36_ready").returncode == 0)
        other = start_bg(["sleep", "300"], fk["env"])
        register(fk, 6, other.pid)
        r = source_chain(world, g, "gpus36_ready")
        assert r.returncode == 1 and f"6:{other.pid}" in r.stdout
        stop_bg(other)
        assert wait_for(lambda: source_chain(world, g, "gpus36_ready").returncode == 0)
        (fk["dir"] / "nv" / "extra_5").write_text("40000")                # memory with no listed process (V3)
        r = source_chain(world, g, "gpus36_ready")
        assert r.returncode == 1 and "2,048 MiB" in r.stdout and "5:41550MiB" in r.stdout
        (fk["dir"] / "nv" / "extra_5").unlink()
        (fk["dir"] / "nv" / "broken").touch()
        r = source_chain(world, g, "gpus36_ready")
        assert r.returncode == 1 and "nvidia-smi" in r.stdout          # fails closed
        (fk["dir"] / "nv" / "broken").unlink()
    finally:
        stop_bg(res)
    # the model as pinned
    assert source_chain(world, g, "model_ok").returncode == 0
    cfg = json.loads((world["pd"] / "config.json").read_text())
    cfg["note"] = "changed"
    (world["pd"] / "config.json").write_text(json.dumps(cfg))
    r = source_chain(world, g, "model_ok")
    assert r.returncode == 1 and "config.json sha256" in r.stdout


@needs_chains
def test_chain_runs_one_heal_stage_end_to_end(world):
    """The whole chain with stubs: it waits for the lock, the reservation-only GPUs, D-1 and D-2, launches the stub
    sft.sh with the heal recipe, judges the run by its logging.jsonl, exports with export_run.sh (stub) and verifies."""
    w, fk = world["w"], world["fakes"]
    assert make(world, **HEAL).returncode == 0
    g = chain_of(world, "heal42")
    os.symlink(REPO / ".venv", g.parent / "code" / ".venv")
    out = world["tmp"] / "stub_out"
    out.mkdir()
    res = start_bg(["bash", str(fk["dir"] / "fake_reserve.sh"), "--pidfile",
                    str(w / "scratch/coordinator/moe/user_vllm/reservation.pid"), "--mmbu-moe-reservation"], fk["env"])
    try:
        assert wait_for(lambda: (w / "scratch/coordinator/moe/user_vllm/reservation.pid").exists())
        env = dict(fk["env"], STUB_OUT=str(out), STUB_C=str(w / "ckpt"), MOE_CHECKS_GEOMETRY=TINY_ARG)
        r = subprocess.run(["bash", str(g)], env=env, capture_output=True, text=True, timeout=240)
    finally:
        stop_bg(res)
    log = (w / "logs" / "chain_moe_heal42.log").read_text()
    assert r.returncode == 0, log + r.stdout + r.stderr
    assert "MOE-heal42-EXPORTED" in log and "CHAIN-MOE-heal42-DONE" in log and "train/sft.sh exit 1" in log
    st = g.parent / "state"
    assert (st / "launched").exists() and (st / "trained").exists() and (st / "exported").exists()
    done = (w / "ckpt" / "chain_moe_heal42.DONE").read_text()
    assert "d1_delete_checkpoint.sh sft_t3_q36moe72_v94_heal --confirm sft_t3_q36moe72_v94_heal" in done
    rd = w / "ckpt" / "sft_t3_q36moe72_v94_heal"
    assert json.loads((rd / "export_verify.json").read_text())["ok"] is True
    assert not (rd / "export.partial").exists() and (rd / "export" / "config.json").exists()
    # the moe gate's READING 11 reads '<ISO time> EXPORT-VERIFIED: ' from logs/export_<run>.log
    import re
    xl = (w / "logs" / "export_sft_t3_q36moe72_v94_heal.log").read_text().splitlines()
    assert any(re.match(r"^\S+ EXPORT-VERIFIED: ", x) for x in xl)
    exp = (out / "export_expect.txt").read_text().split()
    assert exp[:5] == ["72", "8", str(TINY.total(72)), str(TINY.active(TINY.total(72), 72)), "Qwen/Qwen3.6-35B-A3B"]
    assert exp[5].endswith("/sft_t3_q36moe72_v94_heal/v0-20261221-020000/checkpoint-10")
    assert (rd / "v0-20261221-020000" / "checkpoint-10").exists()          # nothing deleted by the chain
    assert (out / "sft_args.txt").read_text().split() == [
        str(world["pd"]), "3,4,5,6", str(w / "sft/v94/full.jsonl"), "sft_t3_q36moe72_v94_heal", "2", "1e-5", "zero3",
        "-1", "--router_aux_loss_coef", "0.001"]
    envs = (out / "sft_env.txt").read_text().splitlines()
    for kv in ("SEED=42", "DATA_SEED=42", "TRAINABLE=moe_heal", "SAVE_STEPS=1000", "MODEL_TYPE=qwen3_5_moe",
               "CUDA_VISIBLE_DEVICES=", "HF_HUB_OFFLINE=1"):
        assert kv in envs, kv
    assert (out / "trainable_args.txt").read_text().splitlines()[-1].startswith(r"^model\.language_model\.layers")
    lock = w / "scratch" / "coordinator" / "moe" / "MOE_TRAINING.lock"
    assert subprocess.run(["flock", "-n", str(lock), "true"]).returncode == 0        # released at the end


@needs_chains
def test_chain_waits_and_gives_up_at_its_latest_start(world):
    w, fk = world["w"], world["fakes"]
    soon = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time() + 6))
    assert make(world, LATEST_START=soon, MAKE_MOE_X_NOW=str(int(time.time())), **HEAL).returncode == 0
    g = chain_of(world, "heal42")
    r = subprocess.run(["bash", str(g)], env=dict(fk["env"]), capture_output=True, text=True, timeout=120)
    log = (w / "logs" / "chain_moe_heal42.log").read_text()
    assert r.returncode == 1 and "not launched by its latest start" in log and "reservation is not running" in log
    assert not (g.parent / "state" / "launched").exists() and not (w / "ckpt" / "sft_t3_q36moe72_v94_heal").exists()
    assert (w / "ckpt" / "chain_moe_heal42.FAILED").exists()


@needs_chains
def test_a_second_chain_waits_for_the_moe_lock(world):
    w, fk = world["w"], world["fakes"]
    soon = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time() + 5))
    assert make(world, LATEST_START=soon, MAKE_MOE_X_NOW=str(int(time.time())), **HEAL).returncode == 0
    g = chain_of(world, "heal42")
    lock = w / "scratch" / "coordinator" / "moe" / "MOE_TRAINING.lock"
    holder = start_bg(["flock", str(lock), "sleep", "300"], fk["env"])
    try:
        time.sleep(0.3)
        r = subprocess.run(["bash", str(g)], env=dict(fk["env"]), capture_output=True, text=True, timeout=120)
    finally:
        stop_bg(holder)
    log = (w / "logs" / "chain_moe_heal42.log").read_text()
    assert r.returncode == 1 and "is held by another stage" in log


@needs_chains
def test_refuses_when_export_run_changes_its_interface(world):
    repo = world["repo"]
    f = repo / "tools" / "moe" / "export_run.sh"
    f.write_text(f.read_text().replace("EXPECT_ACTIVE", "EXPECT_ACT"))
    git(repo, "commit", "-q", "-am", "B1 renamed a variable")
    r = make(world, COMMIT=git(repo, "rev-parse", "HEAD"), **HEAL)
    assert r.returncode != 0 and "interface changed" in r.stdout
    assert not chain_of(world, "heal42").parent.exists()
