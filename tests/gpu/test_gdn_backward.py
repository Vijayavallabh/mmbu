"""Gated DeltaNet kernel gradients are correct on this GPU/toolchain (feat-005/006).

Triton 3.6 (pinned by torch 2.10) miscomputes FLA's gated chunk_bwd_dqkwg on Hopper (fla #640); FLA must
route it to TileLang (envs/train has tilelang[nvcc]; source envs/train/env.sh for CUDA_HOME). Compares FLA
chunk_gated_delta_rule forward+backward (bf16) against FLA's float32 naive recurrent reference, with and
without packed cu_seqlens.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("fla")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA GPU")

REL_TOL = 3e-2


def _inputs(T: int, H: int = 4, K: int = 64, V: int = 64, seed: int = 0):
    g_ = torch.Generator(device="cuda").manual_seed(seed)
    def r(*s):
        return torch.randn(*s, device="cuda", generator=g_)
    q = torch.nn.functional.normalize(r(1, T, H, K), dim=-1)
    k = torch.nn.functional.normalize(r(1, T, H, K), dim=-1)
    v = r(1, T, H, V)
    g = torch.nn.functional.logsigmoid(r(1, T, H) + 2.0)          # log decay in (-inf, 0)
    beta = torch.sigmoid(r(1, T, H))
    do = r(1, T, H, V)
    return q, k, v, g, beta, do


def _rel(a, b):
    return ((a.float() - b.float()).norm() / (b.float().norm() + 1e-6)).item()


def _grads(fn, tensors, do):
    leaves = [t.detach().clone().requires_grad_(True) for t in tensors]
    o = fn(*leaves)
    (o * do).sum().backward()
    return o.detach(), [l.grad.detach() for l in leaves]


def _naive(q, k, v, g, beta):
    from fla.ops.gated_delta_rule.naive import naive_recurrent_gated_delta_rule
    o, _ = naive_recurrent_gated_delta_rule(q.float(), k.float(), v.float(), beta.float(), g.float())
    return o


@pytest.mark.parametrize("cu_seqlens", [None, [0, 37, 100, 128]])
def test_chunk_gated_delta_rule_matches_reference(cu_seqlens):
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    T = 128
    q, k, v, g, beta, do = _inputs(T)
    cu = None if cu_seqlens is None else torch.tensor(cu_seqlens, device="cuda", dtype=torch.long)

    def fla_fn(q_, k_, v_, g_, b_):
        o, _ = chunk_gated_delta_rule(q_.bfloat16(), k_.bfloat16(), v_.bfloat16(), g_, b_.bfloat16(), cu_seqlens=cu)
        return o.float()

    def ref_fn(q_, k_, v_, g_, b_):
        if cu is None:
            return _naive(q_, k_, v_, g_, b_)
        outs = [_naive(q_[:, s:e], k_[:, s:e], v_[:, s:e], g_[:, s:e], b_[:, s:e]) for s, e in zip(cu_seqlens[:-1], cu_seqlens[1:])]
        return torch.cat(outs, dim=1)

    o1, g1 = _grads(fla_fn, (q, k, v, g, beta), do)
    o2, g2 = _grads(ref_fn, (q, k, v, g, beta), do)
    assert _rel(o1, o2) < REL_TOL, f"forward rel err {_rel(o1, o2):.4f}"
    for name, a, b in zip("q k v g beta".split(), g1, g2):
        assert _rel(a, b) < REL_TOL, f"d{name} rel err {_rel(a, b):.4f} (cu_seqlens={cu_seqlens})"
