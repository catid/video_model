"""Drop-in MoE FFN modules: ``LatentMoE`` (NVIDIA, arXiv:2601.18089-style / catid/big_train_test)
and ``GroupedMoE`` (GMoE, arXiv:2611.36205), sharing one fused routed-expert kernel stack.

Both modules map ``[..., d_model] -> [..., d_model]`` and expose after each forward:
    ``self.aux_loss``      scalar fp32 (already multiplied by the configured coefficient)
    ``self.last_counts``   per-expert assignment counts (LatentMoE ``[N]``, GMoE ``[G, N]``)
Call ``update_bias()`` after the optimizer step to apply aux-loss-free bias balancing.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..kernels.expert_ops import ACTS, expert_ffn
from .routing import (expert_counts, grouped_topk_route, load_balance_aux_loss, topk_route,
                      update_lossfree_bias, update_lossfree_bias_prop)


def _atleast_fp32(t):
    return t.float() if t.dtype in (torch.float16, torch.bfloat16) else t


class SwiGLUMLP(nn.Module):
    """Dense FFN (shared expert / dense layers): SwiGLU (default) or ReLU^2."""

    def __init__(self, d_in: int, ffn: int, d_out: int | None = None, init_std: float = 0.02,
                 out_std: float | None = None, act: str = "swiglu"):
        super().__init__()
        d_out = d_in if d_out is None else d_out
        self.act = act
        self.fc1 = nn.Linear(d_in, (2 if act == "swiglu" else 1) * ffn, bias=False)
        self.fc2 = nn.Linear(ffn, d_out, bias=False)
        nn.init.normal_(self.fc1.weight, std=init_std)
        nn.init.normal_(self.fc2.weight, std=init_std if out_std is None else out_std)

    def forward(self, x):
        if self.act == "swiglu":
            g, u = self.fc1(x).chunk(2, dim=-1)
            return self.fc2(F.silu(g) * u)
        return self.fc2(torch.relu(self.fc1(x)).square())


class RoutedExperts(nn.Module):
    """``E`` SwiGLU / ReLU^2 experts stored as stacked ``[E, out, in]`` tensors (grouped-GEMM layout)."""

    def __init__(self, num_experts: int, d_in: int, ffn: int, d_out: int, init_std: float,
                 out_std: float, act: str = "swiglu"):
        super().__init__()
        self.num_experts, self.d_in, self.ffn, self.d_out = num_experts, d_in, ffn, d_out
        self.act = act
        self.w1 = nn.Parameter(torch.empty(num_experts, (2 if act == "swiglu" else 1) * ffn, d_in))
        self.w2 = nn.Parameter(torch.empty(num_experts, d_out, ffn))
        nn.init.normal_(self.w1, std=init_std)
        nn.init.normal_(self.w2, std=out_std)

    def forward(self, x, idx, gate):
        w1, w2 = self.w1, self.w2
        if x.is_cuda and torch.is_autocast_enabled("cuda"):
            dt = torch.get_autocast_dtype("cuda")
            x, w1, w2 = x.to(dt), w1.to(dt), w2.to(dt)
        elif w1.dtype != x.dtype:
            w1, w2 = w1.to(x.dtype), w2.to(x.dtype)
        return expert_ffn(x, idx, gate, w1, w2, ACTS[self.act])


class _MoEBase(nn.Module):
    collect_stats = False  # set True (e.g. on log steps) to record router sharpness diagnostics

    @torch.no_grad()
    def _router_stats(self, probs):
        if self.collect_stats:
            p = probs.detach().float().reshape(-1, probs.shape[-1])
            self.last_pmax = p.max(-1).values.mean()
            self.last_entropy = -(p * p.clamp_min(1e-20).log()).sum(-1).mean()
            self.last_bias_absmax = self.route_bias.abs().max()

    def _finish_routing_stats(self, probs, idx_local, n, counts, logits=None):
        self.last_counts = counts.detach()
        if self.training and self.aux_coef > 0:
            self.aux_loss = self.aux_coef * probs
        else:
            self.aux_loss = probs.new_zeros(())
        if self.training and self.zloss_coef > 0 and logits is not None and logits.numel() > 0:
            # ST-MoE router z-loss: coef * mean over (token[, group]) of logsumexp(logits)^2 (FP32 logits)
            self.aux_loss = self.aux_loss + self.zloss_coef * torch.logsumexp(logits.float(), -1).pow(2).mean()

    bias_clip = 0.0  # >0: clamp |route_bias| <= bias_clip after each update (diagnostic, 0 = off)
    routed_scale = 1.0  # LongCat-Flash Eq. 4 variance compensation: MoE(x) = gamma * sum_i g_i E_i(x)
    zloss_coef = 0.0  # ST-MoE router z-loss coefficient (0 = off)
    bias_mode = "sign"  # "sign" (DeepSeek/Wang et al.) | "prop" (proportional on load fractions)

    @torch.no_grad()
    def update_bias(self):
        if self.bias_rate > 0 and getattr(self, "last_counts", None) is not None:
            if self.bias_mode == "prop":
                update_lossfree_bias_prop(self.route_bias, self.last_counts, self.bias_rate)
            else:
                update_lossfree_bias(self.route_bias, self.last_counts, self.bias_rate)
            if self.bias_clip > 0:
                self.route_bias.clamp_(-self.bias_clip, self.bias_clip)


class LatentMoE(_MoEBase):
    """Routed experts operate in a shared latent space of width ``latent_dim``.

    out = W_up( sum_i g_i FFN_i( W_down x ) ) + shared(x);   routing computed from full-width x.
    ``latent_dim == d_model`` with ``down/up`` disabled reduces to fine-grained MoE.
    """

    def __init__(self, d_model: int, latent_dim: int, num_experts: int, top_k: int, expert_ffn: int,
                 shared_ffn: int = 0, score: str = "softmax", norm_topk: bool = False,
                 aux_coef: float = 1e-3, bias_rate: float = 0.0, init_std: float = 0.02,
                 out_std: float | None = None, shared_gate: bool = False, latent_norm: bool = False,
                 latent_scale: float = 1.0, act: str = "swiglu", latent_norm_affine: bool = True):
        super().__init__()
        out_std = init_std if out_std is None else out_std
        self.d_model, self.latent_dim = d_model, latent_dim
        # Optional GMoE-style alignment control (SPEC 7.1): RMSNorm(W_down x) * latent_scale (e.g. sqrt(alpha)).
        self.latent_norm = nn.RMSNorm(latent_dim, eps=1e-6) if (latent_norm and latent_dim != d_model) else None
        if self.latent_norm is not None and not latent_norm_affine:  # frozen gamma=1
            self.latent_norm.weight.requires_grad_(False)
        self.latent_scale = float(latent_scale)
        self.num_experts, self.top_k = num_experts, top_k
        self.score, self.norm_topk = score, norm_topk
        self.aux_coef, self.bias_rate = aux_coef, bias_rate
        self.router = nn.Linear(d_model, num_experts, bias=False)
        nn.init.normal_(self.router.weight, std=init_std)
        self.has_latent = latent_dim != d_model
        if self.has_latent:
            self.down = nn.Linear(d_model, latent_dim, bias=False)
            self.up = nn.Linear(latent_dim, d_model, bias=False)
            nn.init.normal_(self.down.weight, std=d_model ** -0.5)
            nn.init.normal_(self.up.weight, std=latent_dim ** -0.5)
        self.experts = RoutedExperts(num_experts, latent_dim, expert_ffn, latent_dim, init_std, out_std, act)
        self.shared = SwiGLUMLP(d_model, shared_ffn, init_std=init_std, out_std=out_std, act=act) \
            if shared_ffn > 0 else None
        self.shared_gate = nn.Linear(d_model, 1, bias=True) if (shared_gate and self.shared is not None) else None
        if self.shared_gate is not None:
            nn.init.zeros_(self.shared_gate.weight)
            nn.init.zeros_(self.shared_gate.bias)
        self.register_buffer("route_bias", torch.zeros(num_experts), persistent=True)
        self.aux_loss = None
        self.last_counts = None

    def forward(self, x):
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        with torch.amp.autocast(x.device.type, enabled=False):  # FP32 router even under BF16 autocast
            logits = F.linear(flat.float(), self.router.weight.float())
        idx, gate, probs = topk_route(logits, self.top_k, self.route_bias,
                                      self.score, self.norm_topk)
        if self.routed_scale != 1.0:
            gate = gate * self.routed_scale
        lat = self.down(flat) if self.has_latent else flat
        lat_pre_rms = None
        if self.latent_norm is not None:
            ldt = lat.dtype
            with torch.amp.autocast(x.device.type, enabled=False):
                lf = _atleast_fp32(lat)
                lat = F.rms_norm(lf, (self.latent_dim,), self.latent_norm.weight.to(lf.dtype),
                                 self.latent_norm.eps).to(ldt)
        if self.latent_scale != 1.0:
            lat = lat * self.latent_scale
        if self.collect_stats:
            with torch.no_grad():
                self.last_latent_rms = lat.detach().float().pow(2).mean().sqrt()  # expert-input RMS
        y = self.experts(lat, idx, gate)
        y = self.up(y) if self.has_latent else y
        if self.shared is not None:
            sh = self.shared(flat)
            if self.shared_gate is not None:
                with torch.amp.autocast(x.device.type, enabled=False):
                    sgate = torch.sigmoid(F.linear(flat.float(), self.shared_gate.weight.float(),
                                                   self.shared_gate.bias.float()))
                sh = sh * sgate.to(sh.dtype)
            y = y + sh
        counts = expert_counts(idx, self.num_experts)
        aux = load_balance_aux_loss(probs, idx, self.num_experts) if (self.training and self.aux_coef > 0) else probs.new_zeros(())
        self._router_stats(probs)
        self._finish_routing_stats(aux, idx, self.num_experts, counts, logits)
        return y.reshape(shape)


class GroupedMoE(_MoEBase):
    """Grouped Mixture-of-Experts (arXiv:2611.36205, Sec. 4).

    z = RMSNorm(W_proj x) split into G chunks of d/G;  z~_g = sqrt(G) z_g  (forward scaling)
    y_g = sum_{i in TopK(R_g(z~_g) + b_g)} R_g(z~_g)_i FFN_{g,i}(z~_g)
    out = W_merge [y_1; ...; y_G] + shared(x)
    Training-aligned parameterization: baseline init/LR for router & expert gate/up, W_merge ~ N(0, 1/d),
    aux coefficient gamma_base / sqrt(G).
    """

    def __init__(self, d_model: int, groups: int, experts_per_group: int, top_k: int, expert_ffn: int,
                 shared_ffn: int = 0, score: str = "softmax", norm_topk: bool = False,
                 aux_coef_base: float = 1e-3, bias_rate: float = 0.0, init_std: float = 0.02,
                 out_std: float | None = None, forward_scale: bool = True, inner_norm: bool = True,
                 merge_init: bool = True, recalibrate_aux: bool = True, act: str = "swiglu",
                 norm_mode: str = "global", norm_affine: bool = True, router_input: str = "proj"):
        super().__init__()
        if d_model % groups:
            raise ValueError("d_model must be divisible by groups")
        out_std = init_std if out_std is None else out_std
        self.d_model, self.groups, self.n = d_model, groups, experts_per_group
        self.d_sub = d_model // groups
        self.top_k, self.score, self.norm_topk = top_k, score, norm_topk
        self.aux_coef = aux_coef_base / math.sqrt(groups) if recalibrate_aux else aux_coef_base
        self.bias_rate = bias_rate
        self.scale = math.sqrt(groups) if forward_scale else 1.0
        self.proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.proj.weight, std=d_model ** -0.5)
        self.inner_norm = nn.RMSNorm(d_model, eps=1e-6) if inner_norm else None
        if self.inner_norm is not None and not norm_affine:  # frozen gamma=1: z~_g RMS pinned at sqrt(G)
            self.inner_norm.weight.requires_grad_(False)
        if norm_mode not in ("global", "per_group"):
            raise ValueError(norm_mode)
        self.norm_mode = norm_mode  # "per_group": RMS over each d/G chunk (diagnostic variant, not the paper)
        if router_input not in ("proj", "x", "proj_detach"):
            raise ValueError(router_input)
        # "x": routers read sqrt(G)*RMSNorm(x_g) (raw input slices) while experts still read z~_g (diagnostic, Astra #1197)
        # "proj_detach": routers read z~_g.detach(), so W_proj / inner gain learn only through the experts (#1335)
        self.router_input = router_input
        self.router_w = nn.Parameter(torch.empty(groups, experts_per_group, self.d_sub))
        nn.init.normal_(self.router_w, std=init_std)
        self.experts = RoutedExperts(groups * experts_per_group, self.d_sub, expert_ffn, self.d_sub,
                                     init_std, out_std, act)
        self.merge = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.merge.weight, std=(d_model ** -0.5) if merge_init else init_std)
        self.shared = SwiGLUMLP(d_model, shared_ffn, init_std=init_std, out_std=out_std, act=act) \
            if shared_ffn > 0 else None
        self.register_buffer("route_bias", torch.zeros(groups, experts_per_group), persistent=True)
        self.aux_loss = None
        self.last_counts = None

    def forward(self, x):
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        t = flat.shape[0]
        z = self.proj(flat)
        zdt = z.dtype
        if self.inner_norm is not None:
            with torch.amp.autocast(x.device.type, enabled=False):  # FP32 (FP64 kept) norm -> FP32 router input
                zf = _atleast_fp32(z)
                if self.norm_mode == "global":
                    z = F.rms_norm(zf, (self.d_model,), self.inner_norm.weight.to(zf.dtype), self.inner_norm.eps)
                else:
                    zc = F.rms_norm(zf.view(-1, self.groups, self.d_sub), (self.d_sub,), eps=self.inner_norm.eps)
                    z = zc.view(-1, self.d_model) * self.inner_norm.weight.to(zf.dtype)
        z = z * self.scale
        zg = z.reshape(t, self.groups, self.d_sub)
        with torch.amp.autocast(x.device.type, enabled=False):  # FP32 per-group routers
            if self.router_input == "x":
                xf = _atleast_fp32(flat)
                rin = F.rms_norm(xf.view(t, self.groups, self.d_sub), (self.d_sub,), eps=1e-6) * self.scale
            elif self.router_input == "proj_detach":
                rin = zg.detach()
            else:
                rin = zg
            logits = torch.einsum("tgd,gnd->tgn", rin.float(), self.router_w.float())
        fidx, gate, probs = grouped_topk_route(logits, self.top_k,
                                               self.route_bias,
                                               self.score, self.norm_topk)
        if self.routed_scale != 1.0:
            gate = gate * self.routed_scale
        y = self.experts(zg.reshape(t * self.groups, self.d_sub).to(zdt), fidx, gate)  # [T*G, d_sub]
        y = self.merge(y.reshape(t, self.d_model))
        if self.shared is not None:
            y = y + self.shared(flat)
        counts = expert_counts(fidx, self.groups * self.n).view(self.groups, self.n)
        if self.training and self.aux_coef > 0 and t > 0:
            # sum_g N' sum_i f_i^g P_i^g  with f = counts/T (sum_i f_i^g = k'), P = mean_t probs
            aux = self.n * ((counts.float() / max(t, 1)) * probs.float().mean(0)).sum()
        else:
            aux = probs.new_zeros(())
        self._router_stats(probs)
        if self.collect_stats:
            with torch.no_grad():
                self.last_pmax_groups = probs.detach().float().max(-1).values.mean(0)  # [G]
                self.last_zrms_groups = zg.detach().float().pow(2).mean((0, 2)).sqrt()  # [G], target sqrt(G)
        self._finish_routing_stats(aux, None, self.n, counts, logits)
        return y.reshape(shape)
