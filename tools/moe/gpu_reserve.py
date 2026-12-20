"""Hold a little memory on each visible GPU so the user's harvest loop sees GPUs 3-6 busy while they are lent to the
Track-3 MoE route (E7 with U3, docs/overhaul_addendum_bases_2026-12-20.md; approved 2026-12-20 09:35 CET).

Started only by tools/moe/gpus36.sh take (CUDA_VISIBLE_DEVICES=3,4,5,6, training env): it allocates --gib GiB on each
visible GPU (plus the CUDA context, about 0.5 GiB: about 1.55 GB per GPU, above the harvest loop's 1024 MiB "idle"
threshold), writes its own pid to --pidfile (the pid nvidia-smi lists), prints "reserved N GPUs" and sleeps until
SIGTERM or SIGINT. On exit it frees the memory and removes the pidfile if it still names this process.
--mmbu-moe-reservation is a marker that gpus36.sh and the MoE chains look for in /proc/<pid>/cmdline before they treat
the pid as ours (and before gpus36.sh release signals it).

  CUDA_VISIBLE_DEVICES=3,4,5,6 uv run --project envs/train --no-sync python tools/moe/gpu_reserve.py \\
      --pidfile <state>/reservation.pid --gib 1 --expect 4 --mmbu-moe-reservation
"""
from __future__ import annotations

import argparse
import os
import signal
import sys
import time


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pidfile", required=True)
    ap.add_argument("--gib", type=float, default=1.0)
    ap.add_argument("--expect", type=int, default=4, help="the number of visible GPUs required")
    ap.add_argument("--mmbu-moe-reservation", action="store_true", help="marker for gpus36.sh and the MoE chains")
    a = ap.parse_args()
    if not a.mmbu_moe_reservation:
        sys.exit("refused: --mmbu-moe-reservation must be given (it marks the process as the MoE route's reservation)")
    if not 0.25 <= a.gib <= 4:
        sys.exit("refused: --gib must be 0.25..4")
    import torch

    n = torch.cuda.device_count()
    if n != a.expect:
        sys.exit(f"refused: {n} visible GPUs, expected {a.expect} (CUDA_VISIBLE_DEVICES="
                 f"{os.environ.get('CUDA_VISIBLE_DEVICES')!r})")
    held = []
    for i in range(n):
        held.append(torch.empty(int(a.gib * (1 << 30)), dtype=torch.uint8, device=f"cuda:{i}"))
        torch.cuda.synchronize(i)
    stop: list[int] = []

    def on_signal(signum, _frame):
        stop.append(signum)

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    tmp = a.pidfile + ".tmp"
    with open(tmp, "w") as f:
        f.write(f"{os.getpid()}\n")
    os.replace(tmp, a.pidfile)
    print(f"reserved {n} GPUs ({a.gib} GiB each, pid {os.getpid()}, "
          f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')})", flush=True)
    while not stop:
        time.sleep(2)          # a signal sets `stop`; the loop sees it within 2 s (no pause() race)
    del held
    try:
        with open(a.pidfile) as f:
            mine = f.read().strip() == str(os.getpid())
        if mine:
            os.unlink(a.pidfile)
    except OSError:
        pass
    print(f"released (signal {stop[0]})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
