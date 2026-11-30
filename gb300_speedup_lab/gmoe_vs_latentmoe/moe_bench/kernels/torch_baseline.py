"""Pure-PyTorch composite baseline of the routed-expert op (torchtitan-style: argsort + grouped_mm + autograd).

Same math as ``moe_sm103::expert_swiglu`` but every intermediate (Xs, H, A, O, weighted O) is materialized and
saved by autograd, and combine uses ``index_add_`` (atomics, nondeterministic).  Used as the eager and
``torch.compile`` baselines in the kernel benchmarks.
"""
import torch
import torch.nn.functional as F


def expert_swiglu_torch(x, idx, gate, w1, w2):
    s, k = idx.shape
    e = w1.shape[0]
    flat = idx.reshape(-1).long()
    perm = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat, minlength=e)
    offs = torch.cumsum(counts, 0).to(torch.int32)
    src = perm // k
    xs = x[src]
    h = F.grouped_mm(xs, w1.transpose(1, 2), offs=offs)
    f = h.shape[1] // 2
    a = F.silu(h[:, :f]) * h[:, f:]
    o = F.grouped_mm(a, w2.transpose(1, 2), offs=offs)
    o = o * gate.reshape(-1)[perm].unsqueeze(-1).to(o.dtype)
    out = torch.zeros(s, o.shape[1], device=x.device, dtype=torch.float32)
    out.index_add_(0, src, o.float())
    return out.to(x.dtype)
