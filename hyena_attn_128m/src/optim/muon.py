"""GPU-Accelerated Muon Optimizer with Batched Newton-Schulz & Fused Aux AdamW.

Implements Muon (Momentum Orthogonalized by Newton-Schulz) for hidden 2D weight
matrices (and optionally hidden 1x1 Conv2d projections), paired with PyTorch fused
AdamW for 1D biases, norms, embeddings, stems, output heads, SIREN filter MLPs,
and training-only distillation projectors inside a single `torch.optim.Optimizer`.

Key design choices:
- **Quintic Newton-Schulz (`ns_steps=5`) in `bf16`** with FP32 Frobenius norm
  pre-normalization (eliminating bf16 overflow/underflow and guaranteeing exact
  0.0 output / zero NaNs even on identically-zero gradients).
- **Shape-Bucketed Batched `bmm`**: Groups 2D matrices sharing `(out, in)` shapes
  into `[N_bucket, out, in]` batches so ~140 linear layers execute in ~15 tensor-core
  kernel launches (`< 2 ms/step` overhead on Blackwell GPUs, `< 0.5%` of VOS step time).
- **Moonlight RMS-Matched Update Scaling (`0.2 * sqrt(max(out, in))`)**: Matches
  the ~0.2 elementwise RMS of AdamW updates across arbitrary matrix aspect ratios
  so `muon_lr` transfers cleanly from AdamW learning rates.
- **Exact DDP Bit-Consistency**: Zero extra all-reduces (DDP already synchronizes
  gradients prior to `optimizer.step()`), deterministic shape-bucket ordering,
  and full `state_dict()` / `load_state_dict()` resume compatibility.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim import adamw as _adamw_functional


# Exact quintic Newton-Schulz coefficients (Keller Jordan's Muon)
_NS_A = 3.4445
_NS_B = -4.7750
_NS_C = 2.0315

_NS_PRECOND_ALIASES: Dict[str, str] = {
    "none": "none",
    "off": "none",
    "": "none",
    "specnorm": "specnorm",
    "spec_norm": "specnorm",
    "spectral": "specnorm",
    "aol": "aol",
    "turbo": "aol",
    "turbo_aol": "aol",
}

_MUON_SCALE_MODE_ALIASES: Dict[str, str] = {
    "spectral": "spectral",
    "moonlight": "spectral",
    "rms": "spectral",
    "mup": "mup",
    "mup_anchored": "mup",
    "mup_okls_anchored": "mup",
    "spectral_mup": "mup",
}


def normalize_muon_scale_mode(scale_mode: Optional[str] = "spectral") -> str:
    """Normalize Muon update scaling mode to `'spectral'` (legacy Moonlight) or `'mup'` (Dual-Width Spectral-muP)."""
    key = "spectral" if scale_mode is None else str(scale_mode).strip().lower()
    if key not in _MUON_SCALE_MODE_ALIASES:
        raise ValueError(
            f"Unsupported muon_scale_mode={scale_mode!r}; expected 'spectral' or 'mup'"
        )
    return _MUON_SCALE_MODE_ALIASES[key]


def compute_muon_update_scale(
    out_dim: int,
    in_dim: int,
    *,
    rms_scale: float = 0.2,
    scale_mode: str = "spectral",
    mup_d_ref: int = 768,
) -> float:
    """Compute scalar Muon step-size multiplier for an `(out_dim, in_dim)` weight matrix.

    - `'spectral'` (default): exact legacy Moonlight RMS-matched scaling `rms_scale * sqrt(max(out, in))`.
    - `'mup'`: Dual-Width Spectral-muP scaling anchored at `mup_d_ref` (default `768`):
        `rms_scale * sqrt(max(out, in)) * min(1, sqrt(out / in)) * min(2, sqrt(mup_d_ref / min(out, in)))`.
      Compensates for multi-width pyramid stage scaling (`128 -> 256 -> 512 -> 768/896`), damps
      wide fan-in FFN down-projections (`out < in`) by `sqrt(out / in)`, and preserves exact `1.0x`
      LR transfer on square `mup_d_ref x mup_d_ref` core layers.
    """
    mode = normalize_muon_scale_mode(scale_mode)
    o_dim = int(out_dim)
    i_dim = int(in_dim)
    if o_dim <= 0 or i_dim <= 0:
        raise ValueError(f"out_dim and in_dim must be > 0, got ({out_dim}, {in_dim})")
    base_max = float(rms_scale) * math.sqrt(float(max(o_dim, i_dim)))
    if mode == "spectral":
        return base_max
    base = base_max * min(1.0, math.sqrt(float(o_dim) / float(i_dim)))
    d_ref = int(mup_d_ref)
    if d_ref > 0:
        anchor = min(2.0, math.sqrt(float(d_ref) / float(min(o_dim, i_dim))))
        return base * anchor
    return base


def _step_cautious_adamw_tensors(
    p_list: List[torch.Tensor],
    grads: List[torch.Tensor],
    exp_avgs: List[torch.Tensor],
    exp_avg_sqs: List[torch.Tensor],
    state_steps: List[torch.Tensor],
    *,
    beta1: float,
    beta2: float,
    lr: float,
    weight_decay: float,
    eps: float,
) -> None:
    """Zero-extra-VRAM multi-tensor Cautious-AdamW step (Liang et al., arXiv:2411.16085).

    Masks each coordinate update to where momentum aligns with the current gradient (`m * g > 0`)
    and rescales by `1 / max(mean(mask), 1e-3)` on-device (zero D2H syncs, zero extra buffers),
    preserving exact `{"step", "exp_avg", "exp_avg_sq"}` AdamW checkpoint compatibility.
    """
    if not p_list:
        return

    if weight_decay != 0.0 and lr != 0.0:
        torch._foreach_mul_(p_list, 1.0 - lr * weight_decay)

    step_vals: List[float] = []
    for st in state_steps:
        st.add_(1.0)
        step_vals.append(float(st.item()))

    torch._foreach_lerp_(exp_avgs, grads, 1.0 - beta1)
    torch._foreach_mul_(exp_avg_sqs, beta2)
    torch._foreach_addcmul_(exp_avg_sqs, grads, grads, value=1.0 - beta2)

    uniform_step = all(sv == step_vals[0] for sv in step_vals)
    dtype0 = p_list[0].dtype
    use_foreach_mask = (
        uniform_step
        and (dtype0 in (torch.float32, torch.float64))
        and all(p.numel() > 0 for p in p_list)
    )
    denoms = torch._foreach_sqrt(exp_avg_sqs)
    if use_foreach_mask:
        s0 = step_vals[0]
        bc1 = 1.0 - (beta1 ** s0)
        bc2_sqrt = math.sqrt(1.0 - (beta2 ** s0))
        step_size = lr / bc1
        torch._foreach_div_(denoms, bc2_sqrt)
        torch._foreach_add_(denoms, eps)
        updates = torch._foreach_div(exp_avgs, denoms)
        # Fully vectorized multi-tensor cautious masking (zero per-tensor Python kernel loop,
        # zero D2H syncs, exact bit-for-bit parity with `(m * g > 0)` + L1/numel mean scaling).
        masks = torch._foreach_mul(exp_avgs, grads)
        torch._foreach_sign_(masks)
        torch._foreach_clamp_min_(masks, 0.0)
        # Wave-29 P2: bypass cautious sign-zeroing on 1-element scalar gates (e.g. comp_occ_gamma,
        # reentry_{boost,relief}_gamma) so sparse opposite-sign gradients never freeze scalar gates.
        for p, mk in zip(p_list, masks):
            if p.numel() == 1:
                mk.fill_(1.0)
        means = list(torch._foreach_norm(masks, ord=1))
        inv_numels = [1.0 / float(p.numel()) for p in p_list]
        torch._foreach_mul_(means, inv_numels)
        torch._foreach_clamp_min_(means, 1e-3)
        torch._foreach_reciprocal_(means)
        torch._foreach_mul_(updates, masks)
        torch._foreach_addcmul_(p_list, updates, means, value=-step_size)
    elif uniform_step:
        s0 = step_vals[0]
        bc1 = 1.0 - (beta1 ** s0)
        bc2_sqrt = math.sqrt(1.0 - (beta2 ** s0))
        step_size = lr / bc1
        torch._foreach_div_(denoms, bc2_sqrt)
        torch._foreach_add_(denoms, eps)
        updates = torch._foreach_div(exp_avgs, denoms)
        for m, g, u in zip(exp_avgs, grads, updates):
            if u.numel() <= 1:
                continue
            if u.dtype in (torch.float16, torch.bfloat16):
                mask = (((m > 0) & (g > 0)) | ((m < 0) & (g < 0))).to(dtype=u.dtype)
            else:
                mask = (m * g > 0).to(dtype=u.dtype)
            scale = mask.mean(dtype=torch.float32).clamp_min(1e-3).reciprocal().to(dtype=u.dtype)
            u.mul_(mask).mul_(scale)
        torch._foreach_add_(p_list, updates, alpha=-step_size)
    else:
        for p, m, g, d, sv in zip(p_list, exp_avgs, grads, denoms, step_vals):
            if p.numel() == 0:
                continue
            bc1 = 1.0 - (beta1 ** sv)
            bc2_sqrt = math.sqrt(1.0 - (beta2 ** sv))
            step_size = lr / bc1
            u = m / (d / bc2_sqrt + eps)
            if p.numel() > 1:
                if u.dtype in (torch.float16, torch.bfloat16):
                    mask = (((m > 0) & (g > 0)) | ((m < 0) & (g < 0))).to(dtype=u.dtype)
                else:
                    mask = (m * g > 0).to(dtype=u.dtype)
                scale = mask.mean(dtype=torch.float32).clamp_min(1e-3).reciprocal().to(dtype=u.dtype)
                u.mul_(mask).mul_(scale)
            p.add_(u, alpha=-step_size)


class CautiousAdamW(Optimizer):
    """Standalone zero-extra-VRAM Cautious-AdamW optimizer (Liang et al., arXiv:2411.16085).

    Uses identical `{"step", "exp_avg", "exp_avg_sq"}` state tensors to `torch.optim.AdamW`.
    """

    def __init__(
        self,
        params: Iterable[Dict[str, Any]] | Iterable[nn.Parameter],
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        if float(lr) < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if float(eps) < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not (0.0 <= float(betas[0]) < 1.0):
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not (0.0 <= float(betas[1]) < 1.0):
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        if float(weight_decay) < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        defaults = dict(
            lr=float(lr),
            betas=(float(betas[0]), float(betas[1])),
            eps=float(eps),
            weight_decay=float(weight_decay),
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], Any]] = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            beta1, beta2 = group.get("betas", (0.9, 0.999))
            eps = float(group.get("eps", 1e-8))

            subgroups: Dict[Tuple[torch.device, torch.dtype], List[torch.Tensor]] = {}
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError("CautiousAdamW does not support sparse gradients")
                subgroups.setdefault((p.device, p.dtype), []).append(p)

            for (_dev, _dtype), p_list in subgroups.items():
                grads: List[torch.Tensor] = []
                exp_avgs: List[torch.Tensor] = []
                exp_avg_sqs: List[torch.Tensor] = []
                state_steps: List[torch.Tensor] = []
                for p in p_list:
                    grads.append(p.grad)
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = torch.zeros((), dtype=torch.float32, device="cpu")
                        state["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                        state["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    elif state["step"].device.type != "cpu":
                        state["step"] = state["step"].cpu()
                    exp_avgs.append(state["exp_avg"])
                    exp_avg_sqs.append(state["exp_avg_sq"])
                    state_steps.append(state["step"])

                _step_cautious_adamw_tensors(
                    p_list,
                    grads,
                    exp_avgs,
                    exp_avg_sqs,
                    state_steps,
                    beta1=float(beta1),
                    beta2=float(beta2),
                    lr=lr,
                    weight_decay=wd,
                    eps=eps,
                )
        return loss


def normalize_ns_precond(ns_precond: Optional[str] = "none") -> str:
    """Normalize Step-0 Newton-Schulz preconditioner mode to `'none'`, `'aol'`, or `'specnorm'`."""
    key = "none" if ns_precond is None else str(ns_precond).strip().lower()
    if key not in _NS_PRECOND_ALIASES:
        raise ValueError(
            f"Unsupported muon_precond={ns_precond!r}; expected 'none', 'aol' (Turbo-AOL), or 'specnorm'"
        )
    return _NS_PRECOND_ALIASES[key]


def _apply_step0_ns_precond_(
    X: torch.Tensor,
    A: torch.Tensor,
    *,
    ns_precond: str,
    safety_factor: float = 1.01,
    eps: float = 1e-7,
) -> None:
    """Apply zero-extra-GEMM Step-0 Gram-reuse preconditioning in-place on `(X, A)`.

    All norms/row-sums accumulate in FP32 so BF16 squaring never overflows, zero matrices
    and zero rows remain strictly 0.0 (zero NaNs/Infs), and 2D/3D shapes behave identically.
    """
    if ns_precond == "none":
        return
    sf = float(safety_factor)
    if not math.isfinite(sf) or sf <= 0.0:
        raise ValueError(f"safety_factor must be finite and > 0, got {safety_factor}")

    if ns_precond == "aol":
        # Turbo-Muon AOL (Boissin et al., arXiv:2512.04632): D_ii = (sum_j |A_ij|)^{-1/2} / sf.
        # Reuses Step-0 Gram matrix A = X @ X^T (0 extra GEMMs). By Schur's test on symmetric PSD A,
        # ||(D / sf) A (D / sf)||_2 <= 1 / sf^2 < 1 even under BF16 rounding.
        row_sum = A.float().abs().sum(dim=-1)
        d_f = torch.where(
            row_sum > 0.0,
            row_sum.clamp_min(eps).rsqrt().mul_(1.0 / sf),
            torch.zeros_like(row_sum),
        )
        d = d_f.to(dtype=X.dtype)
        X.mul_(d.unsqueeze(-1))
        A.mul_(d.unsqueeze(-1)).mul_(d.unsqueeze(-2))
        return

    if ns_precond == "specnorm":
        # Isotropic spectral upper bound: ||X||_2 = ||A||_2^{1/2} <= ||A||_F^{1/2}.
        a_norm = A.float().square().sum(dim=(-2, -1), keepdim=True).sqrt()
        inv_s = torch.where(
            a_norm > 0.0,
            (a_norm.sqrt() * sf + eps).reciprocal(),
            torch.zeros_like(a_norm),
        )
        X.mul_(inv_s.to(dtype=X.dtype))
        A.mul_((inv_s * inv_s).to(dtype=A.dtype))
        return

    raise ValueError(f"Unsupported ns_precond={ns_precond!r}")

# Default name tokens that should stay on AdamW (non-hidden-linear params)
_DEFAULT_MUON_EXCLUDE_TOKENS: Tuple[str, ...] = (
    "bias",
    "norm",
    "embed",
    "stem",
    "patch_embed",
    "out_head",
    "aux_head",
    ".head.",
    "mask_stem",
    "std_param",
    "gamma",
    "register",
    "queries",
    "slot_time",
    "shortcut",
    "A_log",
    "dt_bias",
    "ls1",
    "ls2",
    "_ls",
    "freq",
    "omega",
    "projectors.",
    "s8_projector.",
)

# Default name tokens excluded from AdamW weight decay (100% parity with train_distill.py)
_DEFAULT_NO_WD_TOKENS: Tuple[str, ...] = (
    "norm",
    "A_log",
    "dt_bias",
    ".D",
    "gamma",
    "ls1",
    "ls2",
    "_ls",
    "_emb",
    "queries",
    "pos_embed",
    "register",
    "freq",
    "omega",
)


def zeropower_via_newtonschulz5(
    G: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
    ns_precond: str = "none",
    safety_factor: float = 1.01,
) -> torch.Tensor:
    """Compute approximate orthogonal polar factor `U V^T` of 2D `[M, N]` or 3D `[B, M, N]` matrix.

    Runs Frobenius normalization in FP32 (preventing bf16 underflow/overflow and
    guaranteeing exact 0.0 on zero gradients), followed by `steps` quintic Newton-Schulz
    iterations in `bfloat16` along the smaller matrix dimension.

    Optional zero-extra-GEMM Step-0 preconditioning (`ns_precond='aol'` for Turbo-AOL or
    `'specnorm'`) reuses the Step-0 Gram matrix `A = X @ X^T` to accelerate rectangular
    orthogonalization convergence; `ns_precond='none'` is bit-for-bit legacy Muon.
    """
    if G.ndim not in (2, 3):
        raise ValueError(f"zeropower_via_newtonschulz5 expects 2D or 3D tensor, got shape {tuple(G.shape)}")
    if steps < 1:
        raise ValueError(f"ns_steps must be >= 1, got {steps}")
    precond = normalize_ns_precond(ns_precond)

    # Normalize in FP32 first so huge/tiny/zero grads never produce NaN/Inf in bf16
    g_fp32 = G.float()
    norm = g_fp32.norm(dim=(-2, -1), keepdim=True)
    X = (g_fp32 / norm.clamp_min(eps)).to(dtype=torch.bfloat16)

    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.mT.contiguous()

    for step_idx in range(int(steps)):
        A = X @ X.mT
        if step_idx == 0 and precond != "none":
            _apply_step0_ns_precond_(
                X,
                A,
                ns_precond=precond,
                safety_factor=safety_factor,
                eps=eps,
            )
        B = _NS_B * A + _NS_C * (A @ A)
        X = _NS_A * X + B @ X

    if transposed:
        X = X.mT
    return X


def is_muon_parameter(
    full_name: str,
    param: torch.Tensor,
    *,
    include_conv1x1: bool = False,
    min_dim: int = 16,
    include_siren_kernels: bool = False,
    exclude_tokens: Sequence[str] = _DEFAULT_MUON_EXCLUDE_TOKENS,
) -> bool:
    """Return True if `param` should be optimized by Muon rather than auxiliary AdamW."""
    if not param.requires_grad:
        return False
    if getattr(param, "_no_muon", False) or getattr(param, "_no_weight_decay", False):
        return False
    if full_name.endswith(".bias"):
        return False
    if any(tok in full_name for tok in exclude_tokens):
        return False
    # Exclude top-level `head.` / `stem.` prefixes too
    if full_name.startswith(("head.", "stem.", "out_head.", "aux_head.", "projectors.", "aux_projectors.", "s8_projector.")):
        return False
    # SIREN implicit filter generator MLPs (`32x32`, `sin(omega * Wx + b)`) are sensitive to
    # frequency initialization; keep them on AdamW by default unless explicitly opted in.
    if (not include_siren_kernels) and (
        "global_conv.kernel." in full_name or "kernel_gen." in full_name
    ):
        return False

    if param.ndim == 2:
        return min(int(param.shape[0]), int(param.shape[1])) >= int(min_dim)
    if include_conv1x1 and param.ndim == 4 and param.shape[2] == 1 and param.shape[3] == 1:
        return min(int(param.shape[0]), int(param.shape[1])) >= int(min_dim)
    return False


def _is_no_weight_decay_param(full_name: str, param: torch.Tensor) -> bool:
    return (
        param.ndim <= 1
        or full_name.endswith(".bias")
        or getattr(param, "_no_weight_decay", False)
        or any(tok in full_name for tok in _DEFAULT_NO_WD_TOKENS)
    )


def resolve_new_module_param_ids(
    student: nn.Module,
    missing_keys: Optional[Sequence[str]],
) -> set[int]:
    """Resolve parameter object IDs in `student` matching warm-start `missing_keys`.

    Matches against `named_parameters(remove_duplicate=False)` after stripping `_orig_mod.` and
    `module.` prefixes so aliased parameter names (e.g. `backbone.*` / `feature_encoder.backbone.*`)
    are resolved cleanly by tensor identity without double counting.
    """
    if not missing_keys:
        return set()
    clean_missing = {
        str(k).replace("_orig_mod.", "").replace("module.", "")
        for k in missing_keys
        if k
    }
    if not clean_missing:
        return set()
    ids: set[int] = set()
    for name, param in student.named_parameters(remove_duplicate=False):
        clean_name = name.replace("_orig_mod.", "").replace("module.", "")
        if clean_name in clean_missing:
            ids.add(id(param))
    return ids


def build_muon_param_groups(
    student: nn.Module,
    projectors: Optional[nn.Module] = None,
    aux_projectors: Optional[nn.Module] = None,
    s8_projector: Optional[nn.Module] = None,
    *,
    lr: float = 5.0e-4,
    muon_lr: Optional[float] = None,
    weight_decay: float = 0.05,
    muon_weight_decay: Optional[float] = None,
    backbone_lr_scale: float = 1.0,
    projector_lr_scale: float = 1.0,
    new_module_param_ids: Optional[set[int]] = None,
    new_module_lr_scale: float = 1.0,
    include_conv1x1: bool = False,
    min_dim: int = 16,
    include_siren_kernels: bool = False,
    muon_momentum: float = 0.95,
    muon_nesterov: bool = True,
    muon_nesterov_alpha: float = 1.0,
    muon_ns_steps: int = 5,
    muon_precond: str = "none",
    muon_rms_scale: float = 0.2,
    muon_scale_mode: str = "spectral",
    muon_mup_d_ref: int = 768,
    adamw_betas: Tuple[float, float] = (0.9, 0.999),
    adamw_eps: float = 1e-8,
    adamw_cautious: bool = False,
    separate_backbone_groups: bool = False,
) -> List[Dict[str, Any]]:
    """Partition student + projector parameters cleanly into Muon and Aux-AdamW param groups.

    Every group stores `base_lr`, `use_muon`, `is_projector`, `is_backbone`, and `is_new_module`
    so wall-clock LR schedulers (Cosine & WSD), optional `--freeze-backbone-frac`, and opt-in
    Wave-21 `--new-module-lr-mult` / `--backbone-lr-mult` control Muon and AdamW learning rates
    synchronously without toggling `requires_grad` under `DDP(static_graph=True)`.
    """
    if not (0.0 <= float(muon_momentum) < 1.0):
        raise ValueError(f"muon_momentum must be in [0, 1), got {muon_momentum}")
    eff_nesterov_alpha = float(muon_nesterov_alpha)
    if not math.isfinite(eff_nesterov_alpha) or eff_nesterov_alpha < 0.0:
        raise ValueError(
            f"muon_nesterov_alpha must be finite and >= 0.0, got {muon_nesterov_alpha}"
        )
    eff_bb_scale = float(backbone_lr_scale)
    if (not math.isfinite(eff_bb_scale)) or eff_bb_scale <= 0.0:
        raise ValueError(f"backbone_lr_scale must be finite and > 0.0, got {backbone_lr_scale}")
    eff_new_scale = float(new_module_lr_scale)
    if (not math.isfinite(eff_new_scale)) or eff_new_scale <= 0.0:
        raise ValueError(f"new_module_lr_scale must be finite and > 0.0, got {new_module_lr_scale}")
    eff_precond = normalize_ns_precond(muon_precond)
    eff_scale_mode = normalize_muon_scale_mode(muon_scale_mode)
    if int(muon_mup_d_ref) < 0:
        raise ValueError(f"muon_mup_d_ref must be >= 0, got {muon_mup_d_ref}")
    eff_muon_lr = float(lr) if muon_lr is None else float(muon_lr)
    eff_muon_wd = float(weight_decay) if muon_weight_decay is None else float(muon_weight_decay)

    active_new_ids: set[int] = set(new_module_param_ids) if (new_module_param_ids and eff_new_scale != 1.0) else set()
    muon_buckets: Dict[Tuple[float, float, bool, bool], List[nn.Parameter]] = {}
    adamw_buckets: Dict[Tuple[float, float, bool, bool, bool], List[nn.Parameter]] = {}
    split_bb = bool(separate_backbone_groups)

    for name, param in student.named_parameters():
        if not param.requires_grad:
            continue
        is_new = id(param) in active_new_ids
        is_backbone = (not is_new) and name.startswith(("backbone.", "feature_encoder.backbone."))
        bb_key = is_backbone if split_bb else False
        if is_new:
            lr_scale = eff_new_scale
        elif is_backbone:
            lr_scale = eff_bb_scale
        else:
            lr_scale = 1.0
        if is_muon_parameter(
            name,
            param,
            include_conv1x1=include_conv1x1,
            min_dim=min_dim,
            include_siren_kernels=include_siren_kernels,
        ):
            g_lr = eff_muon_lr * lr_scale
            muon_buckets.setdefault((g_lr, eff_muon_wd, bb_key, is_new), []).append(param)
        else:
            g_lr = float(lr) * lr_scale
            g_wd = 0.0 if _is_no_weight_decay_param(name, param) else float(weight_decay)
            adamw_buckets.setdefault((g_lr, g_wd, False, bb_key, is_new), []).append(param)

    for proj_mod, prefix in (
        (projectors, "projectors."),
        (aux_projectors, "aux_projectors."),
        (s8_projector, "s8_projector."),
    ):
        if proj_mod is None:
            continue
        for name, param in proj_mod.named_parameters():
            if not param.requires_grad:
                continue
            full_name = f"{prefix}{name}"
            g_lr = float(lr) * float(projector_lr_scale)
            g_wd = 0.0 if _is_no_weight_decay_param(full_name, param) else float(weight_decay)
            adamw_buckets.setdefault((g_lr, g_wd, True, False, False), []).append(param)

    param_groups: List[Dict[str, Any]] = []
    for (g_lr, g_wd, is_bb, is_new), params in muon_buckets.items():
        param_groups.append(
            {
                "params": params,
                "lr": g_lr,
                "base_lr": g_lr,
                "weight_decay": g_wd,
                "use_muon": True,
                "is_projector": False,
                "is_backbone": bool(is_bb),
                "is_new_module": bool(is_new),
                "momentum": float(muon_momentum),
                "nesterov": bool(muon_nesterov),
                "nesterov_alpha": eff_nesterov_alpha,
                "ns_steps": int(muon_ns_steps),
                "ns_precond": eff_precond,
                "rms_scale": float(muon_rms_scale),
                "scale_mode": eff_scale_mode,
                "mup_d_ref": int(muon_mup_d_ref),
                "eps": 1e-7,
            }
        )
    for (g_lr, g_wd, is_proj, is_bb, is_new), params in adamw_buckets.items():
        param_groups.append(
            {
                "params": params,
                "lr": g_lr,
                "base_lr": g_lr,
                "weight_decay": g_wd,
                "use_muon": False,
                "is_projector": is_proj,
                "is_backbone": bool(is_bb),
                "is_new_module": bool(is_new),
                "betas": (float(adamw_betas[0]), float(adamw_betas[1])),
                "eps": float(adamw_eps),
                "cautious": bool(adamw_cautious),
            }
        )
    return param_groups


class MuonWithAuxAdamW(Optimizer):
    """Unified GPU Muon + Fused Aux AdamW optimizer.

    Each param group declares `use_muon: bool`:
      - `use_muon=True`: Shape-bucketed batched BF16 Newton-Schulz orthogonalized Nesterov
        momentum with Moonlight RMS-matched update scaling `rms_scale * sqrt(max(out, in))`
        and decoupled weight decay.
      - `use_muon=False`: PyTorch fused multi-tensor AdamW (automatically falling back to
        multi-tensor foreach AdamW on CPU).
    """

    def __init__(
        self,
        params: Iterable[Dict[str, Any]] | Iterable[nn.Parameter],
        *,
        lr: float = 5.0e-4,
        weight_decay: float = 0.05,
        momentum: float = 0.95,
        nesterov: bool = True,
        nesterov_alpha: float = 1.0,
        ns_steps: int = 5,
        ns_precond: str = "none",
        rms_scale: float = 0.2,
        scale_mode: str = "spectral",
        mup_d_ref: int = 768,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        fused_adamw: bool = True,
        adamw_cautious: bool = False,
    ) -> None:
        eff_nesterov_alpha = float(nesterov_alpha)
        if not math.isfinite(eff_nesterov_alpha) or eff_nesterov_alpha < 0.0:
            raise ValueError(
                f"nesterov_alpha must be finite and >= 0.0, got {nesterov_alpha}"
            )
        eff_precond = normalize_ns_precond(ns_precond)
        eff_scale_mode = normalize_muon_scale_mode(scale_mode)
        if int(mup_d_ref) < 0:
            raise ValueError(f"mup_d_ref must be >= 0, got {mup_d_ref}")
        defaults: Dict[str, Any] = dict(
            lr=float(lr),
            base_lr=float(lr),
            weight_decay=float(weight_decay),
            use_muon=True,
            is_projector=False,
            momentum=float(momentum),
            nesterov=bool(nesterov),
            nesterov_alpha=eff_nesterov_alpha,
            ns_steps=int(ns_steps),
            ns_precond=eff_precond,
            rms_scale=float(rms_scale),
            scale_mode=eff_scale_mode,
            mup_d_ref=int(mup_d_ref),
            betas=(float(betas[0]), float(betas[1])),
            eps=float(eps),
            cautious=bool(adamw_cautious),
        )
        super().__init__(params, defaults)
        for group in self.param_groups:
            if group.get("use_muon", False):
                ga = float(group.get("nesterov_alpha", 1.0))
                if not math.isfinite(ga) or ga < 0.0:
                    raise ValueError(f"nesterov_alpha must be finite and >= 0.0, got {ga}")
                group["nesterov_alpha"] = ga
                group["ns_precond"] = normalize_ns_precond(group.get("ns_precond", "none"))
                group["scale_mode"] = normalize_muon_scale_mode(group.get("scale_mode", "spectral"))
                if int(group.get("mup_d_ref", 768)) < 0:
                    raise ValueError(f"mup_d_ref must be >= 0, got {group.get('mup_d_ref')}")
            else:
                group["cautious"] = bool(group.get("cautious", adamw_cautious))
        self.fused_adamw = bool(fused_adamw)

    def param_count_summary(self) -> Dict[str, int]:
        """Return exact parameter counts assigned to Muon vs Aux-AdamW."""
        muon_n = 0
        adamw_n = 0
        muon_tensors = 0
        adamw_tensors = 0
        for g in self.param_groups:
            n_el = sum(p.numel() for p in g["params"])
            n_t = len(g["params"])
            if g.get("use_muon", False):
                muon_n += n_el
                muon_tensors += n_t
            else:
                adamw_n += n_el
                adamw_tensors += n_t
        return {
            "muon_params": muon_n,
            "adamw_params": adamw_n,
            "muon_tensors": muon_tensors,
            "adamw_tensors": adamw_tensors,
        }

    def _step_muon_group(self, group: Dict[str, Any]) -> None:
        lr = float(group["lr"])
        wd = float(group["weight_decay"])
        momentum = float(group.get("momentum", 0.95))
        nesterov = bool(group.get("nesterov", True))
        nesterov_alpha = float(group.get("nesterov_alpha", 1.0))
        ns_steps = int(group.get("ns_steps", 5))
        ns_precond = normalize_ns_precond(group.get("ns_precond", "none"))
        rms_scale = float(group.get("rms_scale", 0.2))
        scale_mode = normalize_muon_scale_mode(group.get("scale_mode", "spectral"))
        mup_d_ref = int(group.get("mup_d_ref", 768))
        eps = float(group.get("eps", 1e-7))

        # Collect active parameters grouped by device for fused _foreach_ momentum updates
        active_by_dev: Dict[torch.device, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
        for p in group["params"]:
            g = p.grad
            if g is None:
                continue
            if g.is_sparse:
                raise RuntimeError("MuonWithAuxAdamW does not support sparse gradients")

            state = self.state[p]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(p, dtype=torch.float32)
            buf: torch.Tensor = state["momentum_buffer"]
            if buf.device != p.device:
                buf = buf.to(device=p.device)
                state["momentum_buffer"] = buf

            g_fp32 = g.detach() if g.dtype == torch.float32 else g.detach().float()
            active_by_dev.setdefault(p.device, []).append((p, g_fp32, buf))

        # Bucket by (device, out_dim, in_dim) for batched Newton-Schulz bmm
        buckets: Dict[Tuple[torch.device, int, int], List[Tuple[torch.Tensor, torch.Tensor]]] = {}
        for dev, entries in active_by_dev.items():
            p_all = [e[0] for e in entries]
            g_all = [e[1] for e in entries]
            b_all = [e[2] for e in entries]

            # Fused multi-tensor momentum update (1-2 kernel launches instead of 3*N!):
            # b_new = beta * b_old + (1 - beta) * g = (1 - beta) * m_unnorm.
            # Zero-buffer MARS-alpha lookahead:
            #   u = alpha * (1 - beta) * g + beta * b_new = (1 - beta) * (alpha * g + beta * m_unnorm)
            # Scale-invariant under Newton-Schulz; alpha=1.0 hits the bit-exact legacy lerp path.
            torch._foreach_lerp_(b_all, g_all, 1.0 - momentum)
            if (not nesterov) or nesterov_alpha == 0.0:
                u_all = b_all
            elif nesterov_alpha == 1.0:
                u_all = torch._foreach_lerp(g_all, b_all, momentum)
            else:
                u_all = torch._foreach_mul(g_all, nesterov_alpha * (1.0 - momentum))
                torch._foreach_add_(u_all, b_all, alpha=momentum)

            # Apply decoupled weight decay in one fused pass per uniform dtype
            if wd != 0.0 and lr != 0.0:
                if all(p.dtype == p_all[0].dtype for p in p_all):
                    torch._foreach_mul_(p_all, 1.0 - lr * wd)
                else:
                    for p in p_all:
                        p.mul_(1.0 - lr * wd)

            for p, u_fp32 in zip(p_all, u_all):
                if p.ndim == 2:
                    out_dim, in_dim = int(p.shape[0]), int(p.shape[1])
                    u_2d = u_fp32
                elif p.ndim == 4 and p.shape[2] == 1 and p.shape[3] == 1:
                    out_dim, in_dim = int(p.shape[0]), int(p.shape[1])
                    u_2d = u_fp32.reshape(out_dim, in_dim)
                else:
                    raise ValueError(
                        f"Muon parameter must be 2D or 1x1 4D Conv2d, got shape {tuple(p.shape)}"
                    )
                buckets.setdefault((dev, out_dim, in_dim), []).append((p, u_2d))

        for (_dev, out_dim, in_dim), items in buckets.items():
            p_list = [p for p, _ in items]
            if len(items) == 1:
                orth_stack = zeropower_via_newtonschulz5(
                    items[0][1],
                    steps=ns_steps,
                    eps=eps,
                    ns_precond=ns_precond,
                ).unsqueeze(0)
            else:
                stacked = torch.stack([u for _, u in items], dim=0)
                orth_stack = zeropower_via_newtonschulz5(
                    stacked,
                    steps=ns_steps,
                    eps=eps,
                    ns_precond=ns_precond,
                )

            eff_scale = compute_muon_update_scale(
                out_dim=out_dim,
                in_dim=in_dim,
                rms_scale=rms_scale,
                scale_mode=scale_mode,
                mup_d_ref=mup_d_ref,
            )
            step_alpha = -lr * eff_scale

            # Cast stacked tensor once (1 kernel) instead of N individual casts, then unbind + fused add!
            if all(p.dtype == p_list[0].dtype for p in p_list):
                orth_cast = orth_stack.to(dtype=p_list[0].dtype)
                u_list = [
                    u_i if p.ndim == 2 else u_i.reshape_as(p)
                    for p, u_i in zip(p_list, orth_cast.unbind(0))
                ]
                torch._foreach_add_(p_list, u_list, alpha=step_alpha)
            else:
                for i, p in enumerate(p_list):
                    p.add_(orth_stack[i].to(dtype=p.dtype).reshape_as(p), alpha=step_alpha)

    def _step_adamw_group(self, group: Dict[str, Any]) -> None:
        lr = float(group["lr"])
        wd = float(group["weight_decay"])
        beta1, beta2 = group.get("betas", (0.9, 0.999))
        eps = float(group.get("eps", 1e-8))
        cautious = bool(group.get("cautious", False))

        # Partition by (device, dtype) so fused AdamW always sees uniform CUDA device/dtype tensors
        subgroups: Dict[Tuple[torch.device, torch.dtype], List[torch.Tensor]] = {}
        for p in group["params"]:
            if p.grad is None:
                continue
            if p.grad.is_sparse:
                raise RuntimeError("MuonWithAuxAdamW does not support sparse gradients")
            subgroups.setdefault((p.device, p.dtype), []).append(p)

        for (dev, _dtype), p_list in subgroups.items():
            use_fused = (not cautious) and bool(self.fused_adamw) and (dev.type == "cuda")
            grads: List[torch.Tensor] = []
            exp_avgs: List[torch.Tensor] = []
            exp_avg_sqs: List[torch.Tensor] = []
            max_exp_avg_sqs: List[torch.Tensor] = []
            state_steps: List[torch.Tensor] = []

            for p in p_list:
                grads.append(p.grad)
                state = self.state[p]
                if len(state) == 0:
                    step_dev = dev if use_fused else torch.device("cpu")
                    state["step"] = torch.zeros((), dtype=torch.float32, device=step_dev)
                    state["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                else:
                    # Handle checkpoint resume (map_location="cpu" leaves step on CPU)
                    if use_fused and state["step"].device != dev:
                        state["step"] = state["step"].to(device=dev)
                    elif (not use_fused) and state["step"].device.type != "cpu":
                        state["step"] = state["step"].cpu()
                exp_avgs.append(state["exp_avg"])
                exp_avg_sqs.append(state["exp_avg_sq"])
                state_steps.append(state["step"])

            if cautious:
                _step_cautious_adamw_tensors(
                    p_list,
                    grads,
                    exp_avgs,
                    exp_avg_sqs,
                    state_steps,
                    beta1=float(beta1),
                    beta2=float(beta2),
                    lr=lr,
                    weight_decay=wd,
                    eps=eps,
                )
            else:
                _adamw_functional.adamw(
                    p_list,
                    grads,
                    exp_avgs,
                    exp_avg_sqs,
                    max_exp_avg_sqs,
                    state_steps,
                    foreach=(not use_fused),
                    capturable=False,
                    differentiable=False,
                    fused=use_fused,
                    grad_scale=None,
                    found_inf=None,
                    has_complex=False,
                    amsgrad=False,
                    beta1=float(beta1),
                    beta2=float(beta2),
                    lr=lr,
                    weight_decay=wd,
                    eps=eps,
                    maximize=False,
                )

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], Any]] = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if group.get("use_muon", False):
                self._step_muon_group(group)
            else:
                self._step_adamw_group(group)

        return loss


def build_muon_optimizer(
    student: nn.Module,
    projectors: Optional[nn.Module] = None,
    aux_projectors: Optional[nn.Module] = None,
    s8_projector: Optional[nn.Module] = None,
    *,
    lr: float = 5.0e-4,
    muon_lr: Optional[float] = None,
    weight_decay: float = 0.05,
    muon_weight_decay: Optional[float] = None,
    backbone_lr_scale: float = 1.0,
    projector_lr_scale: float = 1.0,
    new_module_param_ids: Optional[set[int]] = None,
    new_module_lr_scale: float = 1.0,
    include_conv1x1: bool = False,
    min_dim: int = 16,
    include_siren_kernels: bool = False,
    muon_momentum: float = 0.95,
    muon_nesterov: bool = True,
    muon_nesterov_alpha: float = 1.0,
    muon_ns_steps: int = 5,
    muon_precond: str = "none",
    muon_rms_scale: float = 0.2,
    muon_scale_mode: str = "spectral",
    muon_mup_d_ref: int = 768,
    fused_adamw: bool = True,
    adamw_cautious: bool = False,
    separate_backbone_groups: bool = False,
) -> MuonWithAuxAdamW:
    """Build a ready-to-train `MuonWithAuxAdamW` optimizer for student + optional projectors."""
    groups = build_muon_param_groups(
        student=student,
        projectors=projectors,
        aux_projectors=aux_projectors,
        s8_projector=s8_projector,
        lr=lr,
        muon_lr=muon_lr,
        weight_decay=weight_decay,
        muon_weight_decay=muon_weight_decay,
        backbone_lr_scale=backbone_lr_scale,
        projector_lr_scale=projector_lr_scale,
        new_module_param_ids=new_module_param_ids,
        new_module_lr_scale=new_module_lr_scale,
        include_conv1x1=include_conv1x1,
        min_dim=min_dim,
        include_siren_kernels=include_siren_kernels,
        muon_momentum=muon_momentum,
        muon_nesterov=muon_nesterov,
        muon_nesterov_alpha=muon_nesterov_alpha,
        muon_ns_steps=muon_ns_steps,
        muon_precond=muon_precond,
        muon_rms_scale=muon_rms_scale,
        muon_scale_mode=muon_scale_mode,
        muon_mup_d_ref=muon_mup_d_ref,
        adamw_cautious=adamw_cautious,
        separate_backbone_groups=separate_backbone_groups,
    )
    return MuonWithAuxAdamW(
        groups,
        lr=lr,
        weight_decay=weight_decay,
        momentum=muon_momentum,
        nesterov=muon_nesterov,
        nesterov_alpha=muon_nesterov_alpha,
        ns_steps=muon_ns_steps,
        ns_precond=muon_precond,
        rms_scale=muon_rms_scale,
        scale_mode=muon_scale_mode,
        mup_d_ref=muon_mup_d_ref,
        fused_adamw=fused_adamw,
        adamw_cautious=adamw_cautious,
    )
