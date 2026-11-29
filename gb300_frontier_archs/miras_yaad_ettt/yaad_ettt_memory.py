"""MIRAS-Yaad + ETTT Dual Fast-Weight Test-Time Memory (`YaadETTTMemoryBlock`).

Implements Pillar 1 of Generation 7 Frontier Video Architectures (`Gen7-B`,
`docs/gen7_frontier_video_archs.md §2`, `docs/gen7_implementation_blueprint.md §2.2`,
`docs/gen7_optimizer_spec.md §3.2`, `docs/gen7_recipe_spec.md §2.2 R7-3A`):

  - **Exact `4 x d_model^2` Tier-1 Linear Parity:** Separate bias-free `wq, wk, wv, wo`
    `nn.Linear` projections (`100%` `MXFP8` & single-block `NorOKLS(2048)` compatible!).
  - **Dual `O(1)` Fast-Weight SwiGLU Banks (`W_RAM || W_DRM`):**
      * `4` RAM heads (`256x256` `[W_up, W_gate, W_down]` = `0.786M`) + `4` DRM heads
        (`256x256` `[W_up, W_gate, W_down]` = `0.786M`) = `1.573M` fast-weight init params/layer
        (`2 * 4 * 256 = 2048` exact zero-projection channel match at `d_model=2048`).
      * Pure batched BF16 Tensor-Core `torch.bmm` for SwiGLU forward, exact analytical SwiGLU
        backward, and 3-step inner `Muon NS-3` orthogonalization, paired with FP32 recurrent
        state, Huber residual clipping, Fisher elastic pull, and Frobenius norm preservation.
  - **MIRAS-Yaad Huber-Clipped Residual + Inner `Muon NS-3` + `ETTT` Prompt Anchor:**
      * `t = 0`: Imprints ground-truth `(K_0, V_0)` (+ unrotated `n_prefix=8` prompt anchors)
        with foreground-elevated `gamma_0(i) = 1 + softplus(gamma_0_scale) * M_0(i)` (`vis_0 = 1`
        pinned) to form `W_anchor = W_1` and detached diagonal Fisher salience
        `F_0 = clamp(g_0^2 / mean(g_0^2), 0.1, 2.0)`.
      * `t >= 1`: Reads `o_t = M_{W_t}(q_t)` causally, then updates `W_t -> W_{t+1}` via
        Huber-clipped residual -> analytical SwiGLU grad -> `NS_3` -> visibility-gated step
        -> ETTT Fisher-anchored elastic pull `- lambda_el * F_0 * (W_t - W_anchor)` (low
        `lambda_el_ram ~ 0.05` on RAM, strong `lambda_el_drm ~ 0.35` on DRM, strictly bounded
        `lambda_el * F_0 < 0.90` for unconditional contraction!) -> Frobenius norm preservation
        `||W_{t+1}||_F == ||W^(0)||_F`.
  - **Strict Optimizer Hygiene (`docs/gen7_optimizer_spec.md §3.2`):**
      * Exposes `yaad_param_group_tags` (aliased as `gdn2_param_group_tags` for zero-edit
        `partition_vos_model` discovery!): routes `wq, wk, wv, wo` to `matrix_params`
        (`NorOKLS`), and strictly tags ALL `fast_w*` init templates & inner gates with
        `_no_weight_decay=True` (and `_lr_scale=0.5`), guaranteeing `aux_no_wd` (`C-AdamW`,
        `wd=0.0`, `cautious=False`, `cautious_wd=False`) — NEVER `NorMuon` or nonzero WD!
  - **Blackwell & Training Guards:** Zero `.amax(dim=(-2,-1))`, zero `sqrt(0)` NaN, zero
    persistent scratch, supports `T=8` & `T=16` & streaming state carry (`init_state` /
    `return_state=True`), odd-aspect variable-res eval (`eval_eager_guard`), `R7-3A`
    visibility teacher-forcing (`yaad_vis_override`, `yaad_vis_tf_alpha`), and
    `DDP(find_unused_parameters=False)` (`100%` finite non-None grads).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from second_opt.vos.attention_3d import _RoPECacheMixin, apply_3d_rope_pytorch


# =============================================================================
# 1. Exact Mathematical Primitives: Yaad Huber, SwiGLU Analytical Bwd, Muon NS-3
# =============================================================================


@dataclass
class YaadMemoryState:
    """Constant `O(1)` recurrent fast-weight memory state for streaming long-horizon VOS.

    Holds FP32 `[B, H_tot, D, D]` current weights `W_cur`, frozen `t=0` prompt anchor
    `W_anchor`, and detached diagonal Fisher salience `F_0 in [0.1, 2.0]` for all 3 SwiGLU
    matrices (`up`, `gate`, `down`).
    """

    w_up: torch.Tensor
    w_gate: torch.Tensor
    w_down: torch.Tensor
    anchor_up: torch.Tensor
    anchor_gate: torch.Tensor
    anchor_down: torch.Tensor
    fisher_up: torch.Tensor
    fisher_gate: torch.Tensor
    fisher_down: torch.Tensor


def _inv_sigmoid(y: float) -> float:
    y_c = min(max(float(y), 1e-5), 1.0 - 1e-5)
    return math.log(y_c / (1.0 - y_c))


def _inv_softplus(y: float) -> float:
    y_c = max(float(y), 1e-5)
    if y_c > 20.0:
        return y_c
    return math.log(math.expm1(y_c))


def _init_orthogonal_heads_(param: nn.Parameter, gain: float = 1.0) -> None:
    """Initialize 3D `[H, D, D]` fast-weight parameter with per-head orthogonal matrices.

    Guarantees exact singular values `sigma_i == gain` and `||W_h||_F == gain * sqrt(D)`
    so SwiGLU fast-weight outputs stay `O(1)` across all head dims `D in {16..256}`.
    """
    if param.device.type == "meta":
        return
    with torch.no_grad():
        H, D1, D2 = param.shape
        for h in range(H):
            mat = torch.empty((D1, D2), device="cpu", dtype=torch.float32)
            nn.init.orthogonal_(mat, gain=float(gain))
            param[h].copy_(mat.to(device=param.device, dtype=param.dtype))


def _acc_dtype(t: torch.Tensor) -> torch.dtype:
    """High-precision accumulation dtype: FP32 for BF16/FP16/FP32, FP64 preserved for FP64 gradcheck."""
    return torch.float64 if t.dtype == torch.float64 else torch.float32


def _rms_norm_unit(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Parameter-free unit-RMS normalization along last dim (preserves `O(1)` SwiGLU scale)."""
    xf = x.to(dtype=_acc_dtype(x))
    rstd = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + float(eps))
    return (xf * rstd).to(dtype=x.dtype)


def yaad_huber_residual(
    pred: torch.Tensor,
    target: torch.Tensor,
    delta: torch.Tensor,
    *,
    mode: Literal["pseudo", "hard"] = "pseudo",
) -> torch.Tensor:
    """Compute MIRAS-Yaad Huber-clipped residual derivative `dH_delta(pred - target)/d(pred)` in FP32/FP64.

    Args:
        pred: `[BH, N, D]` predicted value from fast-weight SwiGLU memory.
        target: `[BH, N, D]` target value `V_t`.
        delta: `[BH, 1, 1]` positive Huber threshold `delta > 0`.
        mode:
            - `"pseudo"` (default): smooth Pseudo-Huber derivative
              `g = (r / hypot(r, delta)) * delta` — IEEE-754 overflow-proof up to `1e38`,
              strictly bounded `|g| <= delta`, matches `r` for `|r| << delta`, and provides
              smooth non-zero outer BPTT gradients into both `r` and `delta` everywhere.
            - `"hard"`: exact piecewise Huber derivative `clamp(r, -delta, +delta)`.
    """
    adt = _acc_dtype(pred)
    r = pred.to(dtype=adt) - target.to(dtype=adt)
    d = delta.to(dtype=adt).clamp_min(1e-4)
    if mode == "hard":
        return torch.minimum(torch.maximum(r, -d), d)
    if mode == "pseudo":
        # Overflow-proof: |r / hypot(r, d)| <= 1.0 for ALL finite r, even r = 1e30!
        denom = torch.hypot(r, d).clamp_min(1e-6)
        return (r / denom) * d
    raise ValueError(f"Unknown huber mode={mode!r}; expected 'pseudo' or 'hard'")


def swiglu_fast_forward(
    x: torch.Tensor,
    w_up: torch.Tensor,
    w_gate: torch.Tensor,
    w_down: torch.Tensor,
) -> torch.Tensor:
    """Batched SwiGLU fast-weight forward: `M_W(X) = ((X W_up) * SiLU(X W_gate)) W_down`.

    All inputs share batched head dim `BH`:
      - `x`: `[BH, N, D]`
      - `w_up, w_gate, w_down`: `[BH, D, D]`
    Uses a single fused `[BH, N, D] @ [BH, D, 2D]` GEMM to halve HBM reads of `x`.
    Returns `y: [BH, N, D]` in `x.dtype`.
    """
    w_ug = torch.cat((w_up, w_gate), dim=-1)  # [BH, D, 2D]
    u, g = torch.bmm(x, w_ug).chunk(2, dim=-1)
    h = u * F.silu(g)
    return torch.bmm(h, w_down)


def swiglu_huber_analytical_grad(
    k: torch.Tensor,
    v: torch.Tensor,
    pi: torch.Tensor,
    w_up: torch.Tensor,
    w_gate: torch.Tensor,
    w_down: torch.Tensor,
    delta: torch.Tensor,
    *,
    huber_mode: Literal["pseudo", "hard"] = "pseudo",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact analytical inner gradient of weighted Huber loss wrt `(W_up, W_gate, W_down)`.

    Loss: `L(W) = sum_{i,j} pi_i * H_delta(M_W(k_i)_j - v_{i,j})` (with `sum_i pi_i = 1`).
    Uses fused 2D-wide `[W_up, W_gate]` and `[dU, dG]` batched Tensor-Core GEMMs to halve
    `K` HBM reads and kernel launches (zero double-autograd overhead, clean outer BPTT grads!).
    """
    work_dtype = k.dtype
    adt = _acc_dtype(k)
    w_ug = torch.cat((w_up, w_gate), dim=-1)  # [BH, D, 2D]
    u, g = torch.bmm(k, w_ug).chunk(2, dim=-1)
    g_acc = g.to(dtype=adt)
    sig_g = torch.sigmoid(g_acc)
    s = (g_acc * sig_g).to(dtype=work_dtype)
    h = u * s
    y = torch.bmm(h, w_down)

    # MIRAS-Yaad Huber-clipped residual derivative weighted by pi_t
    g_huber = yaad_huber_residual(y, v, delta, mode=huber_mode)
    dy = (pi.to(dtype=adt) * g_huber).to(dtype=work_dtype)

    # Exact analytical SwiGLU backward via fused batched Tensor-Core bmm
    dw_down = torch.bmm(h.transpose(-1, -2), dy)
    dh = torch.bmm(dy, w_down.transpose(-1, -2))
    du = dh * s
    ds_acc = dh.to(dtype=adt) * u.to(dtype=adt)
    dg = (ds_acc * sig_g * (1.0 + g_acc * (1.0 - sig_g))).to(dtype=work_dtype)

    dug = torch.cat((du, dg), dim=-1)  # [BH, N, 2D]
    dw_up, dw_gate = torch.bmm(k.transpose(-1, -2), dug).chunk(2, dim=-1)
    return dw_up, dw_gate, dw_down


def newton_schulz_3_batched(
    g_stacked: torch.Tensor,
    *,
    steps: int = 3,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Zero-safe 3-step Jordan-Quintic Newton-Schulz orthogonalization on `[M, D, D]` matrices.

    Computes `X_0 = G / sqrt(||G||_F^2 + eps)` in FP32/FP64 (putting `eps` *inside* `sqrt` so
    outer backward at `G == 0` is strictly `0.0` with zero NaN!), then runs `steps` iterations
    of `X <- a X + (b A + c A^2) X`, `A = X X^T` (`a=3.4445, b=-4.7750, c=2.0315`) in
    `g_stacked.dtype` (BF16 Tensor Cores on CUDA, FP32/FP64 on CPU/gradcheck).
    """
    work_dtype = g_stacked.dtype
    adt = _acc_dtype(g_stacked)
    g_acc = g_stacked.to(dtype=adt)
    # Put eps INSIDE sqrt so d(sqrt(x + eps))/dx at x=0 is finite (ZERO 0/0 NaN in backward!)
    frob = torch.sqrt(g_acc.square().sum(dim=(-2, -1), keepdim=True) + float(eps))
    x = (g_acc / frob).to(dtype=work_dtype)

    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(int(steps)):
        a_mat = torch.bmm(x, x.transpose(-1, -2))
        b_mat = b * a_mat + c * torch.bmm(a_mat, a_mat)
        x = a * x + torch.bmm(b_mat, x)
    return x


def _frobenius_preserve(
    w_tilde: torch.Tensor,
    norm_target: torch.Tensor,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Preserve exact per-head Frobenius norm `||W_{t+1}||_F == ||W^(0)||_F` in FP32/FP64."""
    cur_norm = torch.sqrt(w_tilde.square().sum(dim=(-2, -1), keepdim=True) + float(eps))
    return w_tilde * (norm_target / cur_norm)


def _compute_diagonal_fisher(
    g_up: torch.Tensor,
    g_gate: torch.Tensor,
    g_down: torch.Tensor,
    *,
    f_min: float = 0.1,
    f_max: float = 2.0,
    detach: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ETTT diagonal Fisher salience `F_0 in [0.1, 2.0]` from `t=0` grads."""
    adt = _acc_dtype(g_up)
    out: list[torch.Tensor] = []
    for g in (g_up, g_gate, g_down):
        g_src = g.detach() if detach else g
        g_sq = g_src.to(dtype=adt).square()
        g_mean = g_sq.mean(dim=(-2, -1), keepdim=True)
        # On degenerate zero-residual inputs (`g_mean <= 1e-12`), keep uniform `F_0 = 1.0`.
        ratio = (g_sq / g_mean.clamp_min(1e-12)).clamp(float(f_min), float(f_max))
        f0 = torch.where(g_mean > 1e-12, ratio, torch.ones_like(g_sq))
        out.append(f0)
    return out[0], out[1], out[2]


def _yaad_t0_step(
    w_all: torch.Tensor,
    norm0_3bh: torch.Tensor,
    q_0: torch.Tensor,
    k_0: torch.Tensor,
    v_0: torch.Tensor,
    pi_0: torch.Tensor,
    eta_0_3bh: torch.Tensor,
    delta_h: torch.Tensor,
    ns_steps: int,
    huber_mode: Literal["pseudo", "hard"],
    detach_fisher: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stateless pure-PyTorch `t=0` prompt imprinting + Fisher salience + query step (`fullgraph=True` safe)."""
    work_dtype = q_0.dtype
    adt = _acc_dtype(q_0)
    w_up_w, w_gate_w, w_down_w = w_all.to(dtype=work_dtype).chunk(3, dim=0)

    g_up, g_gate, g_down = swiglu_huber_analytical_grad(
        k_0, v_0, pi_0, w_up_w, w_gate_w, w_down_w, delta_h, huber_mode=huber_mode
    )
    f0_up, f0_gate, f0_down = _compute_diagonal_fisher(
        g_up, g_gate, g_down, detach=detach_fisher
    )
    f0_all = torch.cat((f0_up, f0_gate, f0_down), dim=0)

    g_cat = torch.cat((g_up, g_gate, g_down), dim=0)
    u_cat = newton_schulz_3_batched(g_cat, steps=ns_steps).to(dtype=adt)
    w_next = _frobenius_preserve(w_all - eta_0_3bh * u_cat, norm0_3bh)

    wu0, wg0, wd0 = w_next.to(dtype=work_dtype).chunk(3, dim=0)
    o_0 = swiglu_fast_forward(q_0, wu0, wg0, wd0)
    return o_0, w_next, f0_all


def _yaad_online_step(
    w_all: torch.Tensor,
    w_anc_all: torch.Tensor,
    f0_all: torch.Tensor,
    norm0_3bh: torch.Tensor,
    lam_el_3bh: torch.Tensor,
    q_t: torch.Tensor,
    k_t: torch.Tensor,
    v_t: torch.Tensor,
    pi_t: torch.Tensor,
    step_t_3bh: torch.Tensor,
    delta_h: torch.Tensor,
    ns_steps: int,
    huber_mode: Literal["pseudo", "hard"],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stateless pure-PyTorch `t>=1` causal query + Yaad Huber + NS-3 + ETTT elastic step (`fullgraph=True` safe).

    Shape-independent of clip length `T` and decoupled from `FP8Linear` (`wq/wk/wv/wo`):
    compiling once reuses the exact same fused Inductor kernels across BOTH `T=8` and `T=16`
    and triggers ZERO recompiles on `FP8 -> BF16` cooldown or `eval_eager_guard`!
    """
    work_dtype = q_t.dtype
    adt = _acc_dtype(q_t)
    w_up_w, w_gate_w, w_down_w = w_all.to(dtype=work_dtype).chunk(3, dim=0)

    o_t = swiglu_fast_forward(q_t, w_up_w, w_gate_w, w_down_w)

    g_up, g_gate, g_down = swiglu_huber_analytical_grad(
        k_t, v_t, pi_t, w_up_w, w_gate_w, w_down_w, delta_h, huber_mode=huber_mode
    )
    g_cat = torch.cat((g_up, g_gate, g_down), dim=0)
    u_cat = newton_schulz_3_batched(g_cat, steps=ns_steps).to(dtype=adt)

    w_next = _frobenius_preserve(
        w_all - step_t_3bh * u_cat - lam_el_3bh * f0_all * (w_all - w_anc_all),
        norm0_3bh,
    )
    return o_t, w_next


_COMPILED_YAAD_STEP_CACHE: dict[tuple[str, bool], tuple[Any, Any]] = {}


def compile_yaad_inner_steps(
    model: nn.Module,
    *,
    mode: str = "default",
    fullgraph: bool = True,
) -> int:
    """Compile ONLY the pure-PyTorch single-frame Yaad inner steps across all `YaadETTTMemoryBlock`s.

    Shares ONE compiled `(_yaad_t0_step, _yaad_online_step)` pair across all Yaad layers,
    keeping `FP8Linear` (`wq/wk/wv/wo`) 100% eager (0 recompiles on `FP8->BF16` cooldown,
    0 recompiles across `T=8 -> T=16`, and 0 recompiles inside `eval_eager_guard`).
    """
    key = (str(mode), bool(fullgraph))
    pair = _COMPILED_YAAD_STEP_CACHE.get(key)
    if pair is None:
        c_t0 = torch.compile(_yaad_t0_step, mode=mode, fullgraph=fullgraph, dynamic=False)
        c_on = torch.compile(_yaad_online_step, mode=mode, fullgraph=fullgraph, dynamic=False)
        pair = (c_t0, c_on)
        _COMPILED_YAAD_STEP_CACHE[key] = pair
    c_t0, c_on = pair

    count = 0
    for mod in model.modules():
        orig = getattr(mod, "_orig_mod", mod)
        if isinstance(orig, YaadETTTMemoryBlock):
            orig._t0_step_fn = c_t0
            orig._online_step_fn = c_on
            count += 1
    return count


# =============================================================================
# 2. YaadETTTMemoryBlock (Dual 4x256 SwiGLU Fast-Weight Mixer)
# =============================================================================


class YaadETTTMemoryBlock(nn.Module, _RoPECacheMixin):
    """MIRAS-Yaad + ETTT Dual Fast-Weight Test-Time Memory Video Mixer (`Gen7-B`).

    Drop-in peer to `FrameChunkGatedDeltaNet2`, `FlashAttention3D`, & `HyenaND3D`:
      - Exact `4 x d_model^2` bias-free Tier-1 projections (`wq, wk, wv, wo`) -> `100%`
        `MXFP8` & single-block `NorOKLS(2048)` compatible!
      - Dual `O(1)` fast-weight SwiGLU banks (`W_RAM`: `yaad_heads` heads, low `lambda_el ~ 0.05`;
        `W_DRM`: `yaad_heads` heads, strong `lambda_el ~ 0.35`) with `2 * yaad_heads * head_dim
        == d_model` (`2 * 4 * 256 = 2048` at full scale -> exact `1.573M` fast weights/layer!).
      - Accepts 5D `[B, T, H, W, C]` or 3D `[B, R + T*H*W, C]` with `grid_thw=(T,H,W)` and
        `n_prefix_tokens=R` (unrotated prompt-anchors & registers seed `W_anchor` at `t=0`
        and read `W_final` after the clip without polluting `t >= 1` spatial updates!).
      - Implements `yaad_param_group_tags` (aliased as `gdn2_param_group_tags`) so stock
        unmodified `partition_vos_model` + `hyb_norokls_normuon_v3` automatically route
        `wq/wk/wv/wo` to `NorOKLS` and ALL `fast_w*` / inner gates to `aux_no_wd`
        (`C-AdamW`, `wd=0.0`, `cautious=False`, `lr_scale=0.5`)!
    """

    def __init__(
        self,
        d_model: int,
        *,
        yaad_heads: int = 4,
        yaad_head_dim: int | None = None,
        ns_steps: int = 3,
        huber_mode: Literal["pseudo", "hard"] = "pseudo",
        eta_max: float = 0.25,
        lambda_el_max: float = 0.45,
        init_eta_ram: float = 0.06,
        init_eta_drm: float = 0.04,
        init_delta_huber: float = 0.50,
        init_lambda_el_ram: float = 0.05,
        init_lambda_el_drm: float = 0.35,
        init_gamma_0: float = 3.0,
        inner_lr_scale: float = 0.5,
        use_2d_rope: bool = True,
        rope_theta: float = 10000.0,
        default_grid_thw: tuple[int, int, int] | None = (8, 32, 32),
        fov_norm_rope: bool = True,
        rope_ref_hw: tuple[int, int] | None = None,
        pin_t0_vis: bool = True,
        detach_fisher: bool = True,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.yaad_heads = int(yaad_heads)
        self.total_heads = 2 * self.yaad_heads  # [0..H-1] = W_RAM, [H..2H-1] = W_DRM
        if yaad_head_dim is None:
            if self.d_model % self.total_heads != 0:
                raise ValueError(
                    f"d_model={self.d_model} must be divisible by 2*yaad_heads={self.total_heads}"
                )
            yaad_head_dim = self.d_model // self.total_heads
        self.head_dim = int(yaad_head_dim)
        self.d_attn = self.total_heads * self.head_dim
        if self.d_attn != self.d_model:
            raise ValueError(
                f"Expected 2*yaad_heads*head_dim == d_model ({self.d_model}), got {self.d_attn}"
            )
        if self.head_dim % 2 != 0:
            raise ValueError(f"yaad_head_dim must be even for 2D RoPE, got {self.head_dim}")

        self.ns_steps = int(ns_steps)
        self.huber_mode: Literal["pseudo", "hard"] = huber_mode
        self.eta_max = float(eta_max)
        self.lambda_el_max = float(lambda_el_max)
        self.inner_lr_scale = float(inner_lr_scale)
        self.use_2d_rope = bool(use_2d_rope)
        self.pin_t0_vis = bool(pin_t0_vis)
        self.detach_fisher = bool(detach_fisher)
        self.rms_norm_eps = float(rms_norm_eps)
        self._t0_step_fn: Any = _yaad_t0_step
        self._online_step_fn: Any = _yaad_online_step

        # 1. Exact 4 x d_model^2 Tier-1 static projections (MXFP8 & NorOKLS(2048) parity!)
        self.wq = nn.Linear(self.d_model, self.d_model, bias=False)
        self.wk = nn.Linear(self.d_model, self.d_model, bias=False)
        self.wv = nn.Linear(self.d_model, self.d_model, bias=False)
        self.wo = nn.Linear(self.d_model, self.d_model, bias=False)

        # 2. Dual O(1) SwiGLU Meta-Init Fast-Weight Banks (`W_RAM || W_DRM`)
        #    At d_model=2048: 4 heads x (256, 256) x 3 = 0.786M per bank -> 1.573M/layer!
        H = self.yaad_heads
        D = self.head_dim
        self.fast_w_ram_up_init = nn.Parameter(torch.empty(H, D, D))
        self.fast_w_ram_gate_init = nn.Parameter(torch.empty(H, D, D))
        self.fast_w_ram_down_init = nn.Parameter(torch.empty(H, D, D))
        self.fast_w_drm_up_init = nn.Parameter(torch.empty(H, D, D))
        self.fast_w_drm_gate_init = nn.Parameter(torch.empty(H, D, D))
        self.fast_w_drm_down_init = nn.Parameter(torch.empty(H, D, D))
        for p_fw in (
            self.fast_w_ram_up_init,
            self.fast_w_ram_gate_init,
            self.fast_w_ram_down_init,
            self.fast_w_drm_up_init,
            self.fast_w_drm_gate_init,
            self.fast_w_drm_down_init,
        ):
            _init_orthogonal_heads_(p_fw, gain=1.0)
            self._tag_inner_param(p_fw, lr_scale=self.inner_lr_scale)

        # 3. Inner Test-Time Update Step Size `eta_t` (per head, bounded in (0, eta_max))
        self.eta_proj = nn.Linear(self.d_model, self.total_heads, bias=True)
        nn.init.zeros_(self.eta_proj.weight)
        with torch.no_grad():
            self.eta_proj.bias[:H].fill_(_inv_sigmoid(init_eta_ram / self.eta_max))
            self.eta_proj.bias[H:].fill_(_inv_sigmoid(init_eta_drm / self.eta_max))
        self._tag_inner_param(self.eta_proj.weight, lr_scale=self.inner_lr_scale)
        self._tag_inner_param(self.eta_proj.bias, lr_scale=self.inner_lr_scale)

        # 4. Yaad Huber Residual Clip Threshold `delta = 0.05 + softplus(delta_huber)`
        delta_init_raw = _inv_softplus(max(1e-3, float(init_delta_huber) - 0.05))
        self.delta_huber = nn.Parameter(torch.full((self.total_heads,), delta_init_raw))
        self._tag_inner_param(self.delta_huber, lr_scale=self.inner_lr_scale)

        # 5. ETTT Fisher-Anchored Elastic Pull `lambda_el = lambda_el_max * sigmoid(raw)`
        #    Guaranteed `lambda_el * F_0 < 0.45 * 2.0 = 0.90 < 1.0` -> unconditional contraction!
        lam_init = torch.empty((self.total_heads,), dtype=torch.float32)
        lam_init[:H].fill_(_inv_sigmoid(init_lambda_el_ram / self.lambda_el_max))
        lam_init[H:].fill_(_inv_sigmoid(init_lambda_el_drm / self.lambda_el_max))
        self.lambda_el = nn.Parameter(lam_init)
        self._tag_inner_param(self.lambda_el, lr_scale=self.inner_lr_scale)

        # 6. Prompt-Imprinting Foreground Elevation `gamma_0 = 1 + softplus(gamma_0_scale) * M_0`
        self.gamma_0_scale = nn.Parameter(
            torch.full((self.total_heads,), _inv_softplus(float(init_gamma_0)))
        )
        self._tag_inner_param(self.gamma_0_scale, lr_scale=self.inner_lr_scale)

        # 7. Frame Visibility Gate `v_t` (`t=0` pinned to 1.0; R7-3A teacher-forcing blend hook)
        self.vis_proj = nn.Linear(self.d_model, 1, bias=True)
        nn.init.zeros_(self.vis_proj.weight)
        nn.init.constant_(self.vis_proj.bias, 2.2)  # sigmoid(2.2) ~= 0.90 initial visible prior
        self._tag_inner_param(self.vis_proj.weight, lr_scale=self.inner_lr_scale)
        self._tag_inner_param(self.vis_proj.bias, lr_scale=self.inner_lr_scale)

        # 8. Distractor-Resolving Write Gate `drm_gate_t` (modulates W_DRM updates on t >= 1)
        self.drm_gate_proj = nn.Linear(self.d_model, H, bias=True)
        nn.init.zeros_(self.drm_gate_proj.weight)
        nn.init.zeros_(self.drm_gate_proj.bias)  # sigmoid(0) = 0.50
        self._tag_inner_param(self.drm_gate_proj.weight, lr_scale=self.inner_lr_scale)
        self._tag_inner_param(self.drm_gate_proj.bias, lr_scale=self.inner_lr_scale)

        # 9. Per-Token Online Write Salience `pi_t = softmax(salience_proj(x_t))`
        self.salience_proj = nn.Linear(self.d_model, self.total_heads, bias=False)
        nn.init.zeros_(self.salience_proj.weight)
        self._tag_inner_param(self.salience_proj.weight, lr_scale=self.inner_lr_scale)

        # 10. Dual-Bank Readout Fusion Gate (`dam_gate`, biased +1.0 RAM / -1.0 DRM!)
        self.dam_gate_proj = nn.Linear(self.d_model, self.total_heads, bias=True)
        nn.init.zeros_(self.dam_gate_proj.weight)
        with torch.no_grad():
            self.dam_gate_proj.bias[:H].fill_(1.0)
            self.dam_gate_proj.bias[H:].fill_(-1.0)
        self._tag_inner_param(self.dam_gate_proj.weight, lr_scale=self.inner_lr_scale)
        self._tag_inner_param(self.dam_gate_proj.bias, lr_scale=self.inner_lr_scale)

        # 11. Per-head output RMSNorm & intra-token value skip (Mamba-2 / GDN2 style)
        self.o_norm_w = nn.Parameter(torch.ones(self.head_dim))
        self.o_norm_w._no_weight_decay = True  # type: ignore[attr-defined]
        self.d_skip = nn.Parameter(torch.full((self.total_heads,), 0.5))
        self.d_skip._no_weight_decay = True  # type: ignore[attr-defined]

        # 12. Shift-Invariant 2D-Spatial-RoPE (`fov_norm_rope=True`, orthogonal -> exact RMS!)
        if self.use_2d_rope:
            self._init_rope_cache(
                self.head_dim,
                None,
                rope_theta,
                None,
                default_grid_thw,
                temporal_rope=False,
                rope_mode="2d_spatial",
                fov_norm_rope=fov_norm_rope,
                rope_ref_hw=rope_ref_hw,
            )
        else:
            self.rope_dims = (0, 0, 0)
            self._rope_tables = {}
            self._default_grid_thw = None
            self._fov_norm_rope = bool(fov_norm_rope)
            self._rope_ref_hw = (
                (int(rope_ref_hw[0]), int(rope_ref_hw[1]))
                if rope_ref_hw is not None
                else (
                    (int(default_grid_thw[1]), int(default_grid_thw[2]))
                    if default_grid_thw is not None
                    else None
                )
            )

    @staticmethod
    def _tag_inner_param(p: nn.Parameter, *, lr_scale: float | None = None) -> None:
        """Strictly tag inner fast-weight/gate params for `aux_no_wd` (`wd=0.0, cautious=False`)."""
        p._no_weight_decay = True  # type: ignore[attr-defined]
        p._cautious = False  # type: ignore[attr-defined]
        if lr_scale is not None:
            p._lr_scale = float(lr_scale)  # type: ignore[attr-defined]

    def _head_rms_norm(self, x: torch.Tensor) -> torch.Tensor:
        adt = _acc_dtype(x)
        xf = x.to(dtype=adt)
        rstd = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.rms_norm_eps)
        return (xf * rstd * self.o_norm_w.to(dtype=adt)).to(dtype=x.dtype)

    def _stack_fast_inits(
        self, acc_dtype: torch.dtype = torch.float32
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Concatenate RAM + DRM meta-init templates into `[H_tot, D, D]` `acc_dtype` tensors."""
        w_up0 = torch.cat([self.fast_w_ram_up_init, self.fast_w_drm_up_init], dim=0).to(dtype=acc_dtype)
        w_gate0 = torch.cat([self.fast_w_ram_gate_init, self.fast_w_drm_gate_init], dim=0).to(dtype=acc_dtype)
        w_down0 = torch.cat([self.fast_w_ram_down_init, self.fast_w_drm_down_init], dim=0).to(dtype=acc_dtype)
        return w_up0, w_gate0, w_down0

    def _downsample_prompt_mask(
        self,
        prompt_mask: torch.Tensor | None,
        B: int,
        Hp: int,
        Wp: int,
        device: torch.device,
        acc_dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Tiny-object-preserving `[B, Hp*Wp]` mask in `[0, 1]` (1px prompt -> exact 1.0!)."""
        if prompt_mask is None:
            return torch.zeros((B, Hp * Wp), device=device, dtype=acc_dtype)
        pm = prompt_mask.to(dtype=acc_dtype)
        if pm.ndim == 3:
            pm = pm.unsqueeze(1)
        elif pm.ndim == 2:
            pm = pm.unsqueeze(0).unsqueeze(0)
        if pm.shape[-2:] != (Hp, Wp):
            # Adaptive max-pool preserves 1px foreground prompts at 512^2 -> 32^2 & odd-aspect val!
            pm = F.adaptive_max_pool2d(pm, (Hp, Wp))
        return pm.reshape(B, Hp * Wp).clamp(0.0, 1.0)

    def _forward_from_qkv(
        self,
        x_flat: torch.Tensor,
        q_flat: torch.Tensor,
        k_flat: torch.Tensor,
        v_flat: torch.Tensor,
        *,
        B: int,
        L: int,
        thw: tuple[int, int, int],
        is_5d: bool,
        n_prefix_tokens: int = 0,
        prompt_mask: torch.Tensor | None = None,
        yaad_vis_override: torch.Tensor | None = None,
        yaad_vis_tf_alpha: float = 0.0,
        init_state: YaadMemoryState | None = None,
        return_state: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, YaadMemoryState]:
        """Execute post-QKV dual fast-weight Yaad-ETTT recurrence (shared by eager & P0-K3 MXFP8)."""
        T, Hp, Wp = thw
        N = Hp * Wp
        R = int(n_prefix_tokens)
        H_tot = self.total_heads
        H_bank = self.yaad_heads
        D = self.head_dim
        BH = B * H_tot
        work_dtype = v_flat.dtype
        adt = _acc_dtype(v_flat)

        q_all = q_flat.view(B, L, H_tot, D)
        k_all = k_flat.view(B, L, H_tot, D)
        v_all = v_flat.view(B, L, H_tot, D)

        if R > 0:
            q_pre_raw = q_all[:, :R]
            k_pre_raw = k_all[:, :R]
            v_pre = v_all[:, :R]
            q_sp_raw = q_all[:, R:]
            k_sp_raw = k_all[:, R:]
            v_sp = v_all[:, R:]
            x_sp = x_flat[:, R:].view(B, T, N, self.d_model)
        else:
            q_pre_raw = k_pre_raw = v_pre = None
            q_sp_raw, k_sp_raw, v_sp = q_all, k_all, v_all
            x_sp = x_flat.view(B, T, N, self.d_model)

        # 1. Unit-RMS normalize Q/K + orthogonal 2D-Spatial-RoPE (preserves exact O(1) SwiGLU scale!)
        q_sp = _rms_norm_unit(q_sp_raw, eps=self.rms_norm_eps)
        k_sp = _rms_norm_unit(k_sp_raw, eps=self.rms_norm_eps)
        if self.use_2d_rope:
            cos, sin = self._get_rope(thw, x_flat.device, t_offset=0)
            q_sp = apply_3d_rope_pytorch(q_sp, cos.to(dtype=adt), sin.to(dtype=adt))
            k_sp = apply_3d_rope_pytorch(k_sp, cos.to(dtype=adt), sin.to(dtype=adt))

        # Reshape to [T, BH, N, D] for contiguous per-frame batched bmm
        q_frames = q_sp.view(B, T, N, H_tot, D).permute(1, 0, 3, 2, 4).reshape(T, BH, N, D).contiguous()
        k_frames = k_sp.view(B, T, N, H_tot, D).permute(1, 0, 3, 2, 4).reshape(T, BH, N, D).contiguous()
        v_frames = v_sp.view(B, T, N, H_tot, D).permute(1, 0, 3, 2, 4).reshape(T, BH, N, D).contiguous()

        if R > 0:
            assert q_pre_raw is not None and k_pre_raw is not None and v_pre is not None
            q_pre = _rms_norm_unit(q_pre_raw, eps=self.rms_norm_eps).permute(0, 2, 1, 3).reshape(BH, R, D).contiguous()
            k_pre = _rms_norm_unit(k_pre_raw, eps=self.rms_norm_eps).permute(0, 2, 1, 3).reshape(BH, R, D).contiguous()
            v_pre_bh = v_pre.permute(0, 2, 1, 3).reshape(BH, R, D).contiguous()
        else:
            q_pre = k_pre = v_pre_bh = None

        # 2. Precompute all frame-level & token-level gates ONCE outside the T-loop
        x_pool = x_sp.mean(dim=2)  # [B, T, d_model]
        eta_all = self.eta_max * torch.sigmoid(self.eta_proj(x_pool).to(dtype=adt))  # [B, T, H_tot]

        # Frame visibility gate `v_t`: ALWAYS compute vis_pred so vis_proj stays in DDP graph!
        vis_pred = torch.sigmoid(self.vis_proj(x_pool).to(dtype=adt)).squeeze(-1)  # [B, T]
        if yaad_vis_override is not None:
            ov = yaad_vis_override.to(dtype=adt).reshape(B, T).clamp(0.0, 1.0)
            alpha = float(yaad_vis_tf_alpha)
            if alpha <= 0.0:
                # Direct hard override (e.g. unit tests / explicit override) with 0.0*vis_pred DDP anchor
                vis = ov + 0.0 * vis_pred
            else:
                alpha_c = min(max(alpha, 0.0), 1.0)
                vis = (1.0 - alpha_c) * vis_pred + alpha_c * ov
        else:
            vis = vis_pred
        if self.pin_t0_vis and T > 0:
            if T > 1:
                vis = torch.cat([torch.ones((B, 1), device=vis.device, dtype=adt), vis[:, 1:]], dim=1)
            else:
                vis = torch.ones((B, 1), device=vis.device, dtype=adt) + 0.0 * vis_pred

        # Bank-specific write modulation: RAM uses `vis`, DRM uses `vis * drm_gate`
        drm_gate = torch.sigmoid(self.drm_gate_proj(x_pool).to(dtype=adt))  # [B, T, H_bank]
        ram_mod = vis.unsqueeze(-1).expand(B, T, H_bank)
        drm_mod = vis.unsqueeze(-1) * drm_gate
        step_scale_all = eta_all * torch.cat([ram_mod, drm_mod], dim=-1)  # [B, T, H_tot]

        # Per-token salience for t >= 1 (computed once on contiguous x_flat)
        sal_all = self.salience_proj(x_flat)  # [B, L, H_tot]
        sal_sp = (sal_all[:, R:] if R > 0 else sal_all).view(B, T, N, H_tot).to(dtype=adt)
        pi_online = torch.softmax(sal_sp, dim=2).permute(1, 0, 3, 2).reshape(T, BH, N, 1)  # [T, BH, N, 1]

        # Per-head positive Huber threshold & bounded contractive ETTT elastic pull
        delta_h = (0.05 + F.softplus(self.delta_huber.to(dtype=adt))).view(1, H_tot, 1, 1).expand(B, H_tot, 1, 1).reshape(BH, 1, 1)
        lam_el = (self.lambda_el_max * torch.sigmoid(self.lambda_el.to(dtype=adt))).view(1, H_tot, 1, 1).expand(B, H_tot, 1, 1).reshape(BH, 1, 1)

        # 3. Meta-init fast weights & exact Frobenius norm targets stacked into single [3*BH, D, D] state!
        w_up0_h, w_gate0_h, w_down0_h = self._stack_fast_inits(acc_dtype=adt)  # [H_tot, D, D]
        w0_3h = torch.stack((w_up0_h, w_gate0_h, w_down0_h), dim=0)            # [3, H_tot, D, D]
        norm0_3bh = (
            torch.sqrt(w0_3h.square().sum(dim=(-2, -1), keepdim=True) + 1e-12)
            .unsqueeze(1)
            .expand(3, B, H_tot, 1, 1)
            .reshape(3 * BH, 1, 1)
        )
        lam_el_3bh = lam_el.repeat(3, 1, 1)

        if init_state is not None:
            w_all = torch.cat(
                (
                    init_state.w_up.to(dtype=adt).reshape(BH, D, D),
                    init_state.w_gate.to(dtype=adt).reshape(BH, D, D),
                    init_state.w_down.to(dtype=adt).reshape(BH, D, D),
                ),
                dim=0,
            )
            w_anc_all: torch.Tensor | None = torch.cat(
                (
                    init_state.anchor_up.to(dtype=adt).reshape(BH, D, D),
                    init_state.anchor_gate.to(dtype=adt).reshape(BH, D, D),
                    init_state.anchor_down.to(dtype=adt).reshape(BH, D, D),
                ),
                dim=0,
            )
            f0_all: torch.Tensor | None = torch.cat(
                (
                    init_state.fisher_up.to(dtype=adt).reshape(BH, D, D),
                    init_state.fisher_gate.to(dtype=adt).reshape(BH, D, D),
                    init_state.fisher_down.to(dtype=adt).reshape(BH, D, D),
                ),
                dim=0,
            )
            has_anchor = True
        else:
            w_all = w0_3h.unsqueeze(1).expand(3, B, H_tot, D, D).reshape(3 * BH, D, D)
            w_anc_all = None
            f0_all = None
            has_anchor = False

        # Precompute `t=0` foreground-elevated prompt-imprint weights `pi_0`
        m0_sp = self._downsample_prompt_mask(prompt_mask, B, Hp, Wp, x_flat.device, acc_dtype=adt)  # [B, N]
        gamma0_s = F.softplus(self.gamma_0_scale.to(dtype=adt)).view(1, H_tot, 1)  # [1, H_tot, 1]
        gamma0_sp = 1.0 + gamma0_s * m0_sp.unsqueeze(1)  # [B, H_tot, N]
        if R > 0:
            gamma0_pre = (1.0 + 0.5 * gamma0_s).expand(B, H_tot, R)
            gamma0_cat = torch.cat([gamma0_pre, gamma0_sp], dim=-1)  # [B, H_tot, R + N]
        else:
            gamma0_cat = gamma0_sp + 0.0 * gamma0_s  # Keep gamma_0_scale in DDP graph even if M_0==0
        pi_0 = (gamma0_cat / gamma0_cat.sum(dim=-1, keepdim=True).clamp_min(1e-6)).reshape(BH, -1, 1)

        # 4. Sequential O(1)-State Test-Time Memory Loop over frames t = 0 .. T-1
        out_frames: list[torch.Tensor] = []
        t0_fn = self._t0_step_fn
        online_fn = self._online_step_fn

        for t in range(T):
            if t == 0 and not has_anchor:
                # ---- t = 0: Prompt Imprinting -> W_anchor = W_1 & Diagonal Fisher F_0 ----
                if R > 0:
                    assert k_pre is not None and v_pre_bh is not None
                    k_0 = torch.cat([k_pre, k_frames[0]], dim=1)
                    v_0 = torch.cat([v_pre_bh, v_frames[0]], dim=1)
                else:
                    k_0 = k_frames[0]
                    v_0 = v_frames[0]

                eta_0_3bh = eta_all[:, 0, :].reshape(BH, 1, 1).repeat(3, 1, 1)
                o_t, w_all, f0_all = t0_fn(
                    w_all,
                    norm0_3bh,
                    q_frames[0],
                    k_0,
                    v_0,
                    pi_0,
                    eta_0_3bh,
                    delta_h,
                    self.ns_steps,
                    self.huber_mode,
                    self.detach_fisher,
                )
                # Lock W_anchor = W_1 (zero-copy distinct tensor view so `w_all is w_anc_all` is always
                # False on t=1..T-1 -> prevents Dynamo alias specialization recompile between t=1 and t=2!)
                w_anc_all = w_all.view_as(w_all)
                has_anchor = True
                out_frames.append(o_t)
            else:
                # ---- t >= 1 (or streaming continuation): Causal Query -> Yaad + NS-3 + ETTT ----
                if (t == T - 1) and (R == 0) and (not return_state):
                    w_up_w, w_gate_w, w_down_w = w_all.to(dtype=work_dtype).chunk(3, dim=0)
                    out_frames.append(swiglu_fast_forward(q_frames[t], w_up_w, w_gate_w, w_down_w))
                    continue

                step_t_3bh = step_scale_all[:, t, :].reshape(BH, 1, 1).repeat(3, 1, 1)
                assert w_anc_all is not None and f0_all is not None
                o_t, w_all = online_fn(
                    w_all,
                    w_anc_all,
                    f0_all,
                    norm0_3bh,
                    lam_el_3bh,
                    q_frames[t],
                    k_frames[t],
                    v_frames[t],
                    pi_online[t],
                    step_t_3bh,
                    delta_h,
                    self.ns_steps,
                    self.huber_mode,
                )
                out_frames.append(o_t)

        # 5. Stack spatial readouts + prefix readout + DAM gate fusion + skip + Head RMSNorm
        o_sp_t = torch.stack(out_frames, dim=0).view(T, B, H_tot, N, D).permute(1, 0, 3, 2, 4).reshape(B, T * N, H_tot, D)
        if R > 0:
            assert q_pre is not None and v_pre is not None
            wu_f, wg_f, wd_f = w_all.to(dtype=work_dtype).chunk(3, dim=0)
            o_pre_bh = swiglu_fast_forward(q_pre, wu_f, wg_f, wd_f)
            o_pre_4d = o_pre_bh.view(B, H_tot, R, D).permute(0, 2, 1, 3)  # [B, R, H_tot, D]
            o_mem_all = torch.cat([o_pre_4d, o_sp_t], dim=1)             # [B, L, H_tot, D]
        else:
            o_mem_all = o_sp_t

        # DAM bank readout gate (RAM bias +1.0, DRM bias -1.0; smooth 2*sigmoid in (0, 2))
        dam_w = (2.0 * torch.sigmoid(self.dam_gate_proj(x_flat).to(dtype=adt))).unsqueeze(-1)  # [B, L, H_tot, 1]
        skip_s = self.d_skip.to(dtype=adt).view(1, 1, H_tot, 1)
        o_fused = self._head_rms_norm(
            dam_w * o_mem_all.to(dtype=adt) + skip_s * v_all.to(dtype=adt)
        ).to(dtype=work_dtype)

        # Edge-case DDP safety for T == 1 (keeps t>=1-only params attached with exact 0.0 weight)
        if T == 1:
            zero_anchor = (
                0.0 * lam_el.sum()
                + 0.0 * drm_gate.sum()
                + 0.0 * sal_sp.sum()
                + 0.0 * vis_pred.sum()
            ).to(dtype=work_dtype)
            o_fused = o_fused + zero_anchor

        o_flat = o_fused.reshape(B, L, self.d_model)
        out = self.wo(o_flat)
        if is_5d:
            out = out.view(B, T, Hp, Wp, self.d_model)

        if return_state:
            assert w_anc_all is not None and f0_all is not None
            w_up, w_gate, w_down = w_all.chunk(3, dim=0)
            w_anc_up, w_anc_gate, w_anc_down = w_anc_all.chunk(3, dim=0)
            f0_up, f0_gate, f0_down = f0_all.chunk(3, dim=0)
            state = YaadMemoryState(
                w_up=w_up.view(B, H_tot, D, D),
                w_gate=w_gate.view(B, H_tot, D, D),
                w_down=w_down.view(B, H_tot, D, D),
                anchor_up=w_anc_up.view(B, H_tot, D, D),
                anchor_gate=w_anc_gate.view(B, H_tot, D, D),
                anchor_down=w_anc_down.view(B, H_tot, D, D),
                fisher_up=f0_up.view(B, H_tot, D, D),
                fisher_gate=f0_gate.view(B, H_tot, D, D),
                fisher_down=f0_down.view(B, H_tot, D, D),
            )
            return out, state
        return out

    def forward(
        self,
        x: torch.Tensor,
        *,
        grid_thw: tuple[int, int, int] | None = None,
        n_prefix_tokens: int = 0,
        prompt_mask: torch.Tensor | None = None,
        yaad_vis_override: torch.Tensor | None = None,
        yaad_vis_tf_alpha: float = 0.0,
        init_state: YaadMemoryState | None = None,
        return_state: bool = False,
        # Unused compatibility kwargs
        conditioning: torch.Tensor | None = None,
        v0_resid: torch.Tensor | None = None,
        v_resid_lambda: torch.Tensor | float | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, YaadMemoryState]:
        del conditioning, v0_resid, v_resid_lambda
        is_5d = x.ndim == 5
        R = int(n_prefix_tokens)
        if is_5d:
            B, T, Hp, Wp, C_in = x.shape
            L = T * Hp * Wp
            x_flat = x.reshape(B, L, C_in)
            thw = (T, Hp, Wp)
            R = 0
        elif x.ndim == 3:
            B, L, C_in = x.shape
            if grid_thw is None:
                raise ValueError("grid_thw=(T, H, W) is required for 3D input [B, L, C]")
            T, Hp, Wp = int(grid_thw[0]), int(grid_thw[1]), int(grid_thw[2])
            if L != R + T * Hp * Wp:
                raise ValueError(f"L={L} != n_prefix_tokens={R} + T*H*W={T*Hp*Wp}")
            x_flat = x
            thw = (T, Hp, Wp)
        else:
            raise ValueError(f"Expected 5D [B, T, H, W, C] or 3D [B, L, C], got {tuple(x.shape)}")
        if C_in != self.d_model:
            raise ValueError(f"Expected C_in={self.d_model}, got {C_in}")

        q_flat = self.wq(x_flat)
        k_flat = self.wk(x_flat)
        v_flat = self.wv(x_flat)
        return self._forward_from_qkv(
            x_flat,
            q_flat,
            k_flat,
            v_flat,
            B=B,
            L=L,
            thw=thw,
            is_5d=is_5d,
            n_prefix_tokens=R,
            prompt_mask=prompt_mask,
            yaad_vis_override=yaad_vis_override,
            yaad_vis_tf_alpha=yaad_vis_tf_alpha,
            init_state=init_state,
            return_state=return_state,
        )

    def yaad_param_group_tags(self, prefix: str = "") -> dict[str, Any]:
        """Exact 100% parameter routing contract (`docs/gen7_optimizer_spec.md §3.2`).

        - `matrix_params`: exact `4 x d_model^2` Tier-1 projections (`wq, wk, wv, wo`) -> `NorOKLS`.
        - `aux_no_wd`: ALL `fast_w*` meta-inits + inner step/Huber/elastic/vis/DRM/salience/DAM/norm/skip
          parameters (`_no_weight_decay=True`, `wd=0.0`, `cautious=False`, `cautious_wd=False`).
        - `aux_decay`: strictly empty `[]` so ZERO inner Yaad params ever receive WD or NorMuon!
        """
        p = f"{prefix}." if prefix else ""
        matrix_params: list[tuple[str, nn.Parameter, nn.Linear]] = [
            (f"{p}wq.weight", self.wq.weight, self.wq),
            (f"{p}wk.weight", self.wk.weight, self.wk),
            (f"{p}wv.weight", self.wv.weight, self.wv),
            (f"{p}wo.weight", self.wo.weight, self.wo),
        ]
        aux_no_wd: list[tuple[str, nn.Parameter]] = [
            (f"{p}fast_w_ram_up_init", self.fast_w_ram_up_init),
            (f"{p}fast_w_ram_gate_init", self.fast_w_ram_gate_init),
            (f"{p}fast_w_ram_down_init", self.fast_w_ram_down_init),
            (f"{p}fast_w_drm_up_init", self.fast_w_drm_up_init),
            (f"{p}fast_w_drm_gate_init", self.fast_w_drm_gate_init),
            (f"{p}fast_w_drm_down_init", self.fast_w_drm_down_init),
            (f"{p}eta_proj.weight", self.eta_proj.weight),
            (f"{p}eta_proj.bias", self.eta_proj.bias),
            (f"{p}delta_huber", self.delta_huber),
            (f"{p}lambda_el", self.lambda_el),
            (f"{p}gamma_0_scale", self.gamma_0_scale),
            (f"{p}vis_proj.weight", self.vis_proj.weight),
            (f"{p}vis_proj.bias", self.vis_proj.bias),
            (f"{p}drm_gate_proj.weight", self.drm_gate_proj.weight),
            (f"{p}drm_gate_proj.bias", self.drm_gate_proj.bias),
            (f"{p}salience_proj.weight", self.salience_proj.weight),
            (f"{p}dam_gate_proj.weight", self.dam_gate_proj.weight),
            (f"{p}dam_gate_proj.bias", self.dam_gate_proj.bias),
            (f"{p}o_norm_w", self.o_norm_w),
            (f"{p}d_skip", self.d_skip),
        ]
        return {
            "matrix_params": matrix_params,
            "aux_no_wd": aux_no_wd,
            "aux_decay": [],
        }

    # Duck-typed alias discovered automatically by stock unmodified `partition_vos_model`!
    gdn2_param_group_tags = yaad_param_group_tags

    def extra_repr(self) -> str:
        return (
            f"d_model={self.d_model}, banks=2 (RAM+DRM), yaad_heads={self.yaad_heads}/bank, "
            f"head_dim={self.head_dim}, ns_steps={self.ns_steps}, huber={self.huber_mode!r}, "
            f"use_2d_rope={self.use_2d_rope}"
        )


# =============================================================================
# 3. Optimizer Hygiene Auditor (Verifies Zero WD / Cautious / NorMuon Leaks!)
# =============================================================================


def audit_yaad_param_routing(optimizer: Any, model: nn.Module) -> dict[str, Any]:
    """Assert EVERY `YaadETTTMemoryBlock` `fast_w*` & inner gate param is strictly in `aux_no_wd`.

    Specifically inspects the live constructed `HybridOptimizer` (`hyb_norokls_normuon_v3` or
    any `second_opt` optimizer) and verifies:
      1. `wq, wk, wv, wo` of every `YaadETTTMemoryBlock` are in `matrix_opt` (`NorOKLS`).
      2. ZERO `fast_w*` or inner gate/Huber/elastic/DAM/norm/skip params appear in
         `matrix_opt` (`NorOKLS`/`NorMuon`) or `aux_conv_normuon` (`NorMuon`).
      3. EVERY `fast_w*` and inner gate/Huber/elastic/DAM/norm/skip param appears in the
         auxiliary AdamW / C-AdamW optimizer with **`weight_decay == 0.0`** AND
         **`cautious == False`** AND **`cautious_wd == False`**!
    """
    vos = model.module if hasattr(model, "module") else model
    if hasattr(vos, "_orig_mod"):
        vos = vos._orig_mod

    yaad_tier1_ids: dict[int, str] = {}
    yaad_inner_ids: dict[int, str] = {}
    for mod_name, mod in vos.named_modules():
        orig = getattr(mod, "_orig_mod", mod)
        if isinstance(orig, YaadETTTMemoryBlock):
            tags = orig.yaad_param_group_tags(prefix=mod_name)
            for pname, p, _lin in tags["matrix_params"]:
                yaad_tier1_ids[id(p)] = pname
            for pname, p in tags["aux_no_wd"]:
                yaad_inner_ids[id(p)] = pname

    if not yaad_inner_ids:
        raise AssertionError("No YaadETTTMemoryBlock modules found in model!")

    # Map every param id inside optimizer -> (owner_kind, group_dict)
    param_routing: dict[int, tuple[str, dict[str, Any]]] = {}

    def _collect_opt(opt_obj: Any, kind: str) -> None:
        if opt_obj is None:
            return
        if hasattr(opt_obj, "sub_optimizers"):
            for sub in opt_obj.sub_optimizers:
                _collect_opt(sub, f"{kind}:{type(sub).__name__}")
            return
        if hasattr(opt_obj, "attn_opt") or hasattr(opt_obj, "mlp_opt"):
            _collect_opt(getattr(opt_obj, "attn_opt", None), f"{kind}:attn")
            _collect_opt(getattr(opt_obj, "mlp_opt", None), f"{kind}:mlp")
            return
        for g in getattr(opt_obj, "param_groups", []):
            for p in g.get("params", []):
                param_routing[id(p)] = (f"{kind}:{type(opt_obj).__name__}", g)

    _collect_opt(getattr(optimizer, "matrix_opt", None), "matrix")
    _collect_opt(getattr(optimizer, "aux_opt", None), "aux")
    if not param_routing:
        _collect_opt(optimizer, "opt")

    # 1. Verify Tier-1 wq/wk/wv/wo routed to matrix_opt
    for pid, pname in yaad_tier1_ids.items():
        if pid not in param_routing:
            raise AssertionError(f"Yaad Tier-1 param missing from optimizer: {pname}")
        owner, _g = param_routing[pid]
        if not owner.startswith("matrix"):
            raise AssertionError(f"Yaad Tier-1 param {pname} misrouted to {owner!r} (expected matrix)")

    # 2. Verify EVERY fast_w* & inner gate param is strictly wd=0.0, cautious=False, non-Muon!
    inner_lrs: dict[str, float] = {}
    for pid, pname in yaad_inner_ids.items():
        if pid not in param_routing:
            raise AssertionError(f"Yaad inner param missing from optimizer: {pname}")
        owner, g = param_routing[pid]
        if "Muon" in owner or "OKLS" in owner or owner.startswith("matrix"):
            raise AssertionError(
                f"CRITICAL ROUTING LEAK: Yaad inner param {pname} entered matrix/Muon optimizer {owner!r}!"
            )
        wd = float(g.get("weight_decay", 0.0))
        if wd != 0.0:
            raise AssertionError(
                f"CRITICAL WD LEAK: Yaad inner param {pname} has weight_decay={wd} (MUST be 0.0)!"
            )
        if bool(g.get("cautious", False)):
            raise AssertionError(
                f"CRITICAL CAUTIOUS LEAK: Yaad inner param {pname} has cautious=True (MUST be False)!"
            )
        if bool(g.get("cautious_wd", False)):
            raise AssertionError(
                f"CRITICAL CAUTIOUS_WD LEAK: Yaad inner param {pname} has cautious_wd=True (MUST be False)!"
            )
        inner_lrs[pname] = float(g.get("lr", 0.0))

    return {
        "n_yaad_tier1_params": len(yaad_tier1_ids),
        "n_yaad_inner_params": len(yaad_inner_ids),
        "all_inner_wd_zero": True,
        "all_inner_cautious_false": True,
        "zero_muon_leaks": True,
        "inner_lrs_unique": sorted(set(inner_lrs.values())),
    }


__all__ = [
    "YaadETTTMemoryBlock",
    "YaadMemoryState",
    "audit_yaad_param_routing",
    "compile_yaad_inner_steps",
    "newton_schulz_3_batched",
    "swiglu_fast_forward",
    "swiglu_huber_analytical_grad",
    "yaad_huber_residual",
]
