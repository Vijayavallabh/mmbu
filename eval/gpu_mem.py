"""Size vLLM's gpu_memory_utilization to the memory actually free on a shared GPU.

The node's GPUs are shared with other jobs whose footprint changes from minute to minute, and vLLM refuses to start
when free memory is below utilization x total (a judge run failed that way on 2026-10-24 with 63.6 of 79.2 GiB free).
Callers pass the utilization they would like; this returns the smaller of that and what fits, minus a margin.
"""
from __future__ import annotations


def fit_gpu_mem(requested: float, margin_gib: float = 2.0, floor: float = 0.30, mem_get_info=None) -> float:
    """min(requested, (free - margin) / total) on the current CUDA device; SystemExit below `floor`."""
    if mem_get_info is None:
        import torch
        mem_get_info = torch.cuda.mem_get_info
    free, total = mem_get_info()
    fit = (free - margin_gib * 2**30) / total
    if fit < floor:
        raise SystemExit(f"only {free / 2**30:.1f} of {total / 2**30:.1f} GiB free on this GPU; "
                         f"need at least {floor:.0%} of it plus {margin_gib} GiB")
    return round(min(requested, fit), 3)
