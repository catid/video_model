"""Reference (pure PyTorch, any device/dtype) routed-expert SwiGLU computation.

Semantics shared with the fused CUDA op in ``expert_ops.py``::

    out[s] = sum_j gate[s, j] * FFN_{idx[s, j]}(x[s])
    FFN_e(v) = W2_e @ (silu(W1g_e @ v) * (W1u_e @ v))

Weights follow nn.Linear ``[out, in]`` convention, stacked per expert:
    w1: [E, 2F, D_in]   rows [0:F] = gate proj, rows [F:2F] = up proj
    w2: [E, D_out, F]
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _act(h, act):
    if act == 0:
        f = h.shape[-1] // 2
        return F.silu(h[..., :f]) * h[..., f:]
    return torch.relu(h).square()


def expert_ffn_reference(x, idx, gate, w1, w2, act=0):
    s, k = idx.shape
    e = w1.shape[0]
    d_out = w2.shape[1]
    out = x.new_zeros(s, d_out, dtype=torch.promote_types(x.dtype, gate.dtype))
    flat = idx.reshape(-1).long()
    rows = torch.arange(s, device=x.device).repeat_interleave(k)
    gflat = gate.reshape(-1)
    for ex in range(e):
        m_ex = flat == ex
        if not bool(m_ex.any()):
            continue
        m_nz = m_ex & (gflat != 0)
        if bool(m_nz.any()):
            r = rows[m_nz]
            a = _act(x[r] @ w1[ex].t(), act)
            o = a @ w2[ex].t()
            out = out.index_add(0, r, o.to(out.dtype) * gflat[m_nz].unsqueeze(-1).to(out.dtype))
        if torch.is_grad_enabled() and gate.requires_grad:
            # Preserve exact analytical dgate = dot(dy, y_e) at gate == 0 for finite experts while
            # strictly isolating non-finite inactive weights from out, dX, dW, and dgate.
            m_z = m_ex & (gflat == 0)
            if bool(m_z.any()):
                r_z = rows[m_z]
                with torch.no_grad():
                    a_z = _act(x[r_z] @ w1[ex].t(), act)
                    o_z = a_z @ w2[ex].t()
                    o_z_fin = torch.where(torch.isfinite(o_z), o_z, torch.zeros_like(o_z))
                out = out.index_add(0, r_z, o_z_fin.to(out.dtype) * gflat[m_z].unsqueeze(-1).to(out.dtype))
    if torch.is_grad_enabled():  # keep the graph connected even if every slot is a sentinel / no expert used
        out = out + (x[:0].sum() + gate[:0].sum() + w1[:0].sum() + w2[:0].sum()).to(out.dtype)
    return out.to(x.dtype)


def expert_swiglu_reference(x, idx, gate, w1, w2):
    return expert_ffn_reference(x, idx, gate, w1, w2, 0)


def expert_relu2_reference(x, idx, gate, w1, w2):
    return expert_ffn_reference(x, idx, gate, w1, w2, 1)


def expert_ffn_dense_reference(x, idx, gate, w1, w2, act=0):
    """Fully dense (every expert on every row) masked reference — independent cross-check."""
    s, k = idx.shape
    e = w1.shape[0]
    h = torch.einsum("sd,efd->esf", x, w1)
    a = _act(h, act)
    o = torch.einsum("esf,eof->eso", a, w2)  # [E, S, Dout]
    comb = torch.zeros(s, e, dtype=gate.dtype, device=x.device)
    comb.scatter_add_(1, idx.long(), gate)
    return torch.einsum("se,eso->so", comb.to(o.dtype), o).to(x.dtype)


def expert_swiglu_dense_reference(x, idx, gate, w1, w2):
    return expert_ffn_dense_reference(x, idx, gate, w1, w2, 0)
