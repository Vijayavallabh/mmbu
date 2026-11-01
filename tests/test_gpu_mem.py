import pytest

from eval.gpu_mem import fit_gpu_mem

GIB = 2**30


def test_requested_when_it_fits():
    assert fit_gpu_mem(0.85, mem_get_info=lambda: (79 * GIB, 80 * GIB)) == 0.85


def test_shrinks_to_free_memory_minus_margin():
    # the 2026-10-24 failure: 63.61 of 79.18 GiB free, 0.85 requested
    got = fit_gpu_mem(0.85, mem_get_info=lambda: (63.61 * GIB, 79.18 * GIB))
    assert got == round((63.61 - 2.0) / 79.18, 3)
    assert got * 79.18 <= 63.61 - 2.0 + 1e-6


def test_refuses_below_floor():
    with pytest.raises(SystemExit):
        fit_gpu_mem(0.85, floor=0.55, mem_get_info=lambda: (30 * GIB, 80 * GIB))
