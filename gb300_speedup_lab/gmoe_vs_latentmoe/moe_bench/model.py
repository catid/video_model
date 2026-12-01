"""Plain GPT decoder backbone shared by every arm (Dense / FG / LatentMoE / GMoE).

pre-RMSNorm, RoPE, GQA attention via SDPA (flash/cuDNN), untied embeddings, SwiGLU FFNs.
Layers ``< first_moe_layer`` use a dense SwiGLU FFN, the rest use the configured MoE FFN.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers.moe_layers import GroupedMoE, LatentMoE, SwiGLUMLP


@dataclass
class ModelConfig:
    vocab_size: int = 50304
    d_model: int = 768
    n_layers: int = 12
    n_heads: int = 6
    n_kv_heads: int = 2
    head_dim: int = 128
    seq_len: int = 2048
    rope_base: float = 10000.0
    dense_ffn: int = 2048            # FFN width of dense layers (and of Dense arm everywhere)
    first_moe_layer: int = 1         # layers [0, first_moe_layer) are dense
    moe: str = "none"                # none | fg | latent | gmoe
    # MoE common
    num_experts: int = 64            # per group for gmoe (N'), total for fg/latent
    top_k: int = 4                   # per group for gmoe (k')
    expert_ffn: int = 256            # d_e
    shared_ffn: int = 512            # shared expert width (0 = none)
    latent_alpha: int = 4            # LatentMoE: l = d/alpha ; experts/topk already scaled in config
    groups: int = 4                  # GMoE G
    score: str = "softmax"
    norm_topk: bool = False
    aux_coef: float = 1e-3           # gamma_base (GMoE divides by sqrt(G) internally)
    bias_rate: float = 1e-3          # aux-loss-free bias update rate
    bias_clip_rel: float = 0.0       # >0: clamp |bias| <= bias_clip_rel / experts_per_router (diagnostic)
    bias_mode: str = "sign"          # sign | prop (proportional on load fractions; scale-free)
    routed_scale: float = 1.0        # LongCat-Flash Eq. 4 gamma on routed gates (e.g. N/k); 1.0 = off
    router_zloss: float = 0.0        # ST-MoE router z-loss coef (e.g. 1e-3); 0 = off
    gmoe_forward_scale: bool = True
    gmoe_norm_mode: str = "global"   # global (paper) | per_group (diagnostic)
    gmoe_norm_affine: bool = True    # learnable inner-RMSNorm gain (paper unspecified); False = frozen gamma=1
    gmoe_router_input: str = "proj"  # proj (paper: routers read z~_g) | x (sqrt(G)*RMSNorm(x_g)) | proj_detach
    init_std: float = 0.02
    tie_embeddings: bool = False
    shared_gate: bool = False
    act: str = "swiglu"              # swiglu | relu2 (experts, shared expert and dense FFNs)
    latent_norm: bool = False        # LatentMoE alignment control arm (SPEC 7.1)
    latent_scale: float = 1.0        # e.g. sqrt(alpha) with latent_norm=True
    latent_norm_affine: bool = True  # False = frozen latent-norm gain (symmetric to gmoe_norm_affine)
    # Init notes (not specified by either paper): LatentMoE W_down ~ N(0, 1/d), W_up ~ N(0, 1/l) (variance
    # preserving, same rule as GMoE W_merge ~ N(0, 1/d)); GMoE W_proj ~ N(0, 1/d) (forward-invariant via RMSNorm).

    def to_dict(self):
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


def _rope_cache(seq, dim, base, device):
    inv = 1.0 / (base ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
    t = torch.arange(seq, device=device, dtype=torch.float32)
    fr = torch.outer(t, inv)
    return fr.cos(), fr.sin()


def _apply_rope(x, cos, sin):  # x [B, H, T, D]
    x1, x2 = x[..., ::2], x[..., 1::2]
    c, s = cos[None, None].to(x.dtype), sin[None, None].to(x.dtype)
    out = torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)
    return out.flatten(-2)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.h, self.kv, self.hd = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        self.qkv = nn.Linear(cfg.d_model, (self.h + 2 * self.kv) * self.hd, bias=False)
        self.o = nn.Linear(self.h * self.hd, cfg.d_model, bias=False)

    def forward(self, x, cos, sin, cache=None, pos=0):
        b, t, _ = x.shape
        qkv = self.qkv(x).view(b, t, self.h + 2 * self.kv, self.hd)
        q, k, v = qkv.split([self.h, self.kv, self.kv], dim=2)
        q, k, v = (z.transpose(1, 2) for z in (q, k, v))
        q = _apply_rope(F.rms_norm(q, (self.hd,)), cos[pos:pos + t], sin[pos:pos + t])
        k = _apply_rope(F.rms_norm(k, (self.hd,)), cos[pos:pos + t], sin[pos:pos + t])
        causal = True
        if cache is not None:  # inference KV cache: (k_cache, v_cache) [B, kv, Tmax, hd]; pos is a python int
            kc, vc = cache
            kc[:, :, pos:pos + t] = k
            vc[:, :, pos:pos + t] = v
            k, v = kc[:, :, :pos + t], vc[:, :, :pos + t]
            causal = t > 1
            if causal and pos > 0:
                raise NotImplementedError("chunked prefill with existing cache")
        y = F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=self.kv != self.h)
        return self.o(y.transpose(1, 2).reshape(b, t, self.h * self.hd))


def build_ffn(cfg: ModelConfig, layer: int) -> nn.Module:
    if cfg.moe == "none" or layer < cfg.first_moe_layer:
        return SwiGLUMLP(cfg.d_model, cfg.dense_ffn, init_std=cfg.init_std, act=cfg.act)
    common = dict(top_k=cfg.top_k, expert_ffn=cfg.expert_ffn, shared_ffn=cfg.shared_ffn, score=cfg.score,
                  norm_topk=cfg.norm_topk, bias_rate=cfg.bias_rate, init_std=cfg.init_std, act=cfg.act)
    if cfg.moe == "fg":
        return LatentMoE(cfg.d_model, cfg.d_model, cfg.num_experts, aux_coef=cfg.aux_coef,
                         shared_gate=cfg.shared_gate, **common)
    if cfg.moe == "latent":
        return LatentMoE(cfg.d_model, cfg.d_model // cfg.latent_alpha, cfg.num_experts, aux_coef=cfg.aux_coef,
                         shared_gate=cfg.shared_gate, latent_norm=cfg.latent_norm,
                         latent_scale=cfg.latent_scale, latent_norm_affine=cfg.latent_norm_affine, **common)
    if cfg.moe == "gmoe":
        return GroupedMoE(cfg.d_model, cfg.groups, cfg.num_experts, aux_coef_base=cfg.aux_coef,
                          forward_scale=cfg.gmoe_forward_scale, norm_mode=cfg.gmoe_norm_mode,
                          norm_affine=cfg.gmoe_norm_affine, router_input=cfg.gmoe_router_input, **common)
    raise ValueError(cfg.moe)


class Block(nn.Module):
    def __init__(self, cfg, layer):
        super().__init__()
        self.n1, self.n2 = RMSNorm(cfg.d_model), RMSNorm(cfg.d_model)
        self.attn = Attention(cfg)
        self.ffn = build_ffn(cfg, layer)

    def forward(self, x, cos, sin, cache=None, pos=0):
        x = x + self.attn(self.n1(x), cos, sin, cache, pos)
        return x + self.ffn(self.n2(x))


class GPT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg, i) for i in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        nn.init.normal_(self.emb.weight, std=cfg.init_std)
        nn.init.normal_(self.head.weight, std=cfg.init_std)
        out_std = cfg.init_std / math.sqrt(2 * cfg.n_layers)
        for blk in self.blocks:
            nn.init.normal_(blk.attn.qkv.weight, std=cfg.init_std)
            nn.init.normal_(blk.attn.o.weight, std=out_std)
            f = blk.ffn
            if isinstance(f, SwiGLUMLP):
                nn.init.normal_(f.fc2.weight, std=out_std)
            else:
                nn.init.normal_(f.experts.w2, std=out_std)
                if f.shared is not None:
                    nn.init.normal_(f.shared.fc2.weight, std=out_std)
        if cfg.tie_embeddings:
            self.head.weight = self.emb.weight
        self._apply_bias_clip()
        self.register_buffer("rope_cos", torch.empty(0), persistent=False)
        self.register_buffer("rope_sin", torch.empty(0), persistent=False)

    def _apply_bias_clip(self):
        if self.cfg.bias_mode not in ("sign", "prop"):
            raise ValueError(f"bias_mode must be 'sign' or 'prop', got {self.cfg.bias_mode!r}")
        rs, zl = self.cfg.routed_scale, self.cfg.router_zloss
        if isinstance(rs, bool) or not (rs > 0 and math.isfinite(rs)):
            raise ValueError(f"routed_scale must be a positive finite float, got {self.cfg.routed_scale!r}")
        if isinstance(zl, bool) or not (zl >= 0 and math.isfinite(zl)):
            raise ValueError(f"router_zloss must be a finite float >= 0, got {self.cfg.router_zloss!r}")
        for m in self.moe_layers():
            n = m.n if isinstance(m, GroupedMoE) else m.num_experts
            m.bias_clip = self.cfg.bias_clip_rel / n if self.cfg.bias_clip_rel > 0 else 0.0
            m.bias_mode = self.cfg.bias_mode
            m.routed_scale = float(self.cfg.routed_scale)
            m.zloss_coef = float(self.cfg.router_zloss)

    def moe_layers(self):
        return [b.ffn for b in self.blocks if isinstance(b.ffn, (LatentMoE, GroupedMoE))]

    def _rope(self, t, device):
        if self.rope_cos.numel() == 0 or self.rope_cos.shape[0] < t or self.rope_cos.device != device:
            c, s = _rope_cache(max(t, self.cfg.seq_len), self.cfg.head_dim, self.cfg.rope_base, device)
            self.rope_cos, self.rope_sin = c, s
        return self.rope_cos, self.rope_sin

    def make_cache(self, batch, max_len, device, dtype=torch.bfloat16):
        c = self.cfg
        return [(torch.zeros(batch, c.n_kv_heads, max_len, c.head_dim, device=device, dtype=dtype),
                 torch.zeros(batch, c.n_kv_heads, max_len, c.head_dim, device=device, dtype=dtype))
                for _ in range(c.n_layers)]

    def forward(self, idx, targets=None, caches=None, pos=0):
        cos, sin = self._rope(pos + idx.shape[1], idx.device)
        x = self.emb(idx)
        for i, blk in enumerate(self.blocks):
            x = blk(x, cos, sin, None if caches is None else caches[i], pos)
        logits = self.head(self.norm(x))
        if targets is None:
            return logits
        loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1))
        return logits, loss

    def aux_loss(self):
        auxes = [m.aux_loss for m in self.moe_layers() if m.aux_loss is not None]
        return torch.stack(auxes).sum() if auxes else None

    @torch.no_grad()
    def update_moe_bias(self):
        for m in self.moe_layers():
            m.update_bias()


def count_params(model: GPT) -> dict:
    """Total vs active (per-token) parameter counts. Embedding excluded from 'active_nonemb'."""
    cfg = model.cfg
    total = sum(p.numel() for p in model.parameters())
    emb = model.emb.weight.numel()
    head = model.head.weight.numel() if not cfg.tie_embeddings else 0
    active = total
    for m in model.moe_layers():
        e = m.experts
        per_expert = e.w1[0].numel() + e.w2[0].numel()
        n_active = m.top_k * (m.groups if isinstance(m, GroupedMoE) else 1)
        active -= (e.num_experts - n_active) * per_expert
    return dict(total=total, active=active, total_nonemb=total - emb - head, active_nonemb=active - emb - head,
                embedding=emb, head=head)
