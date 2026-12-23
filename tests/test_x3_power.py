"""X3's power control (train/x3_power.sh, x3_guard.sh) on dummy processes: it slows only this run's ranks and always leaves them running."""
import os
import signal
import subprocess
import time
from pathlib import Path

import pytest

TRAIN = Path(__file__).resolve().parents[1] / "train"
RUN = "smoke_x3_powertest"


def stat(p):
    return Path(f"/proc/{p.pid}/stat").read_text().rsplit(")", 1)[1].split()[0]


def until(fn, s=15):
    end = time.time() + s
    while time.time() < end:
        if fn():
            return True
        time.sleep(0.05)
    return False


@pytest.fixture
def world(tmp_path):
    def dummy(out):
        return subprocess.Popen(["bash", "-c", f'exec -a "python sft.py --output_dir /x/ckpt/{out} --end 1" sleep 90'])
    ranks, other = [dummy(RUN), dummy(RUN)], dummy(RUN + "_2")
    procs = [*ranks, other]
    time.sleep(0.2)
    (tmp_path / "stubs").write_text('pids() { cat "$POWER_DIR/apps"; }\nbrake() { cat "$POWER_DIR/brake"; }\nwatts() { cat "$POWER_DIR/watts"; }\n')
    (tmp_path / "apps").write_text("".join(f"{p.pid}\n" for p in procs))
    (tmp_path / "brake").write_text("0\n")
    (tmp_path / "watts").write_text("3000\n")
    env = {**os.environ, "POWER_TEST": "1", "POWER_DIR": str(tmp_path), "POWER_STUBS": str(tmp_path / "stubs"), "RUNNAME": RUN, "GPUS": "0,1,2,7", "WIN": "2", "CYC": "2", "TICK": "1",
           "MAX": "1", "STEP": "0.3"}

    def start(name, **kw):
        procs.append(subprocess.Popen([str(TRAIN / name)], env={**env, **kw}, start_new_session=True))
        return procs[-1]
    yield tmp_path, ranks, other, start
    for p in procs:
        for s in (signal.SIGCONT, signal.SIGKILL):
            try:
                p.send_signal(s)
            except ProcessLookupError:
                pass
        p.wait()


def test_over_the_limit_only_this_runs_ranks_are_slowed_and_off_lets_them_run(world):
    d, ranks, other, start = world
    (d / "watts").write_text("5600\n")                        # (5600 - 4300) / 2600 = 50 points
    p = start("x3_power.sh")
    assert until(lambda: all(stat(r) == "T" for r in ranks)) and stat(other) != "T"
    assert until(lambda: "share 100 -> 50 %" in (d / "x3_power.log").read_text())
    assert (d / "pids").read_text().split() == [str(r.pid) for r in sorted(ranks, key=lambda r: str(r.pid))]
    assert start("x3_power.sh").wait(5) == 1                   # one at a time
    (d / "OFF").write_text("")
    assert p.wait(10) == 0 and all(stat(r) != "T" for r in ranks) and not (d / "beat").exists()


def test_under_the_limit_nothing_is_stopped_and_it_ends_with_the_ranks(world):
    d, ranks, _, start = world
    p = start("x3_power.sh")
    end = time.time() + 5
    while time.time() < end:
        assert all(stat(r) != "T" for r in ranks)
        time.sleep(0.05)
    for r in ranks:
        r.kill(), r.wait()
    assert p.wait(10) == 0 and "the ranks are gone" in (d / "x3_power.log").read_text()


def test_the_guard_continues_the_ranks_if_the_control_dies(world):
    d, ranks, _, start = world
    (d / "brake").write_text("0\n")
    p = start("x3_power.sh", START="10", MIN_SHARE="10", UP="0", CYC="10", WIN="10")
    g = start("x3_guard.sh")
    assert until(lambda: all(stat(r) == "T" for r in ranks))
    p.kill(), p.wait()
    assert until(lambda: all(stat(r) != "T" for r in ranks)) and "guard: continued" in (d / "x3_power.log").read_text()
    assert start("x3_guard.sh").wait(5) == 0 and g.poll() is None         # one at a time
    for r in ranks:
        r.kill(), r.wait()
    assert g.wait(10) == 0


def test_without_ranks_it_does_nothing(world):
    d, _, other, start = world
    (d / "apps").write_text(f"{other.pid}\n")
    assert start("x3_power.sh").wait(5) == 0 and "nothing to do" in (d / "x3_power.log").read_text() and stat(other) != "T"
