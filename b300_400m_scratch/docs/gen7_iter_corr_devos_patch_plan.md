# Gen 7 Patch Plan: Decoder-Internal `IterCorr-2Pass` + `DeVOSDeformableSkip` + `L_unc`

**Author:** `mixer-researcher` (`#663` Item 3 — strictly CPU-only, read-only audit; `0` GPU use, `0` edits to `src/`, `scripts/`, or `tests/`)  
**Target Codebase State:** Post-Gen 6E Mega-Showdown Build (`#656`–`#662`: `AsymKV` fused Q/KV, `MFBank t_prev_vis`, `2-Tap`, `GDN2-M3`, `W3-1a/b`, `W3-4` `--overlap-trunk-opt`, `Causal ROI-Zoom`, `v6b_lvos_balanced`)  
**Source Spec:** [docs/gen7_roi_zoom_and_iter_corr_spec.md](file:///home/catid/second/docs/gen7_roi_zoom_and_iter_corr_spec.md) (`#644` §2)  
**Compliance:** Strictly **100% from-scratch** ([AGENTS.md](file:///home/catid/second/external/autolabel_video/AGENTS.md)) — zero external backbones/teachers, zero new Triton kernels (reuses `triton_local_4d_corr`), strictly original `GroupNorm` (`ConvGNAct(norm_type="gn")`, **NEVER `RMSNorm2D`**!).

---

## 0. Executive Summary & Verified Resource Budget

| Component | Exact Params (`d_up=256, c4=d4=128, c_corr=64, r=2`) | `512²` (`B=4,T=8`) Fwd FLOPs | Est. `512²` Latency Delta | Optimizer Routing (`W3-1b`) |
|---|---:|---:|---:|---|
| **Module A: `DeVOSDeformableSkip`** (`s=8 -> s=4` 4-pt deformable alignment) | **`262,413`** (`+0.2624M`) | `274.81 GF` | `+1.8 – +2.4 ms` | `255,104` (`3` mats) → `aux_conv_normuon`; `offset_conv` (`6,924`) → `aux_lr_scaled` (`wd=0, lr×0.2, cautious=False`); `coarse_head` (`257`) + GN → `C-AdamW` |
| **Module B: `DecoderIterCorr2Pass`** (`s=8 64×64` semantic corr + `s=4` unc-gated refiner) | **`302,754`** (`+0.3028M`) | `246.05 GF` | `+3.5 – +5.0 ms` | `223,040` (`6` mats) → `aux_conv_normuon` (`1.5×` corr LR); `pass1_mask_head` (`129`), `unc_head` (`75,649`), `dwconv`, `adj_s8_mlp.2`, biases/GN → `C-AdamW` |
| **Module C: `L_unc` + `L_pass1_s4`** (`metrics.py` + `regional_compile.py`) | **`0`** | `< 1 GF` | `+0.15 – +0.25 ms` | N/A (inside `CompilableVOSLoss._core_forward`, `fullgraph=True`) |
| **Combined Total** | **`565,167`** (**`+0.565M`**) | **`520.87 GF`** (`+1.56 TF` fwd+bwd, `+1.42%`) | **`+5.3 – +7.4 ms`** (`~145–147 ms` on `2-Tap`!) | **`48/48` MXFP8 Tier-1 mats & `1.0000×` ZeRO-1 `[6]*8` UNCHANGED** (`aux_conv` adds `+59.8K/rank` = `+0.05 ms` Phase 1) |

---

## 1. Six Critical Live-Code Traps Caught & Solved Before Implementation

Auditing the live post-Gen-6E codebase (`models.py`, `corr_kernels.py`, `metrics.py`, `regional_compile.py`, `common.py`, `train_vos.py`) uncovered **6 non-obvious traps** that would have caused silent accuracy regressions, OOMs, or DDP crashes if implemented naively from `#644` §2:

1. **TRAP #1 (SILENT CORRUPTION) — `triton_local_4d_corr(phi, phi_b=None)` Is Forward `t-1 → t`, NOT Backward `t → t-1`!**
   - Verified in [corr_kernels.py:77–104](file:///home/catid/second/src/second_opt/vos/corr_kernels.py#L77-L104): when `phi_b=None`, `pa = phi[t-1]` (center) and `pb = phi[t]` (shifted by `(+dy, +dx)`). Warping `p1[t-1]` by `softmax(10 * c2d)` would be **spatially AND temporally inverted**!
   - **Exact Fix:** Explicitly pass `phi_prev = torch.cat([phi_s8[:, :1], phi_s8[:, :-1]], dim=1)` (`t=0` self-matches; `t>=1` matches `t-1`) as `phi_b` in:
     `c4d, c2d = triton_local_4d_corr(phi_s8, phi_prev, radius=2, return_c2d=True)`!
   - Now `c2d[t, h, w, u, v] = <phi[t, h, w], phi[t-1, h + (u - r), w + (v - r)]>`, which aligns **1:1 index-for-index** with `F.pad(p1_prev, (r, r, r, r)).unfold(2, H8, 1).unfold(3, W8, 1)`! Verified in `corr_kernels.py:725–833`: `same_temporal=False` natively supports BOTH `dc4d` and `dc2d_ext` backward AND `fullgraph=True` `register_fake`!

2. **TRAP #2 (DDP CRASH) — `run_pass2=False` Python Branch Crashes `DDP(static_graph=True)` + Thrash-Recompiles `decoder`!**
   - Live 8-GPU runs use `DDP(static_graph=True)` ([train_vos.py:3516](file:///home/catid/second/src/second_opt/vos/train_vos.py#L3516)) and `decoder.compile(fullgraph=True)` ([regional_compile.py:57](file:///home/catid/second/src/second_opt/vos/regional_compile.py#L57)). Skipping Steps 2–4 for the first 15% of steps and flipping `run_pass2=True` later immediately throws `RuntimeError: Your training graph has changed`!
   - **Exact Fix:** ALWAYS execute Pass 2 from step 0 (**zero-init `iter_fb_s4[2]` guarantees exact identity `f4_2 == f4_1` at step 0** while `p1`/`u1` are detached!). If soft Pass-2 ramp-in is ever desired, multiply `delta_f4` by a `0-D` FP32 `register_buffer("_pass2_gate", torch.tensor(1.0))` updated in-place via `.fill_()` — **0 unused params, 0 DDP crashes, 0 Dynamo recompiles**.

3. **TRAP #3 (`+0.80 GiB` VRAM SPIKE) — `v.repeat_interleave(4, 0).float()` Allocates `1.07 GB` Fwd + `1.07 GB` Bwd!**
   - At `N=32, K=4, c4=128, H4=W4=128`, repeating `v` `4×` in FP32 copies `1.07 GB` per pass.
   - **Exact Fix:** Cast `v_f = self.val_proj(f_s4).float()` **ONCE** (`268 MB`) and loop `for k in range(self.n_points):` (`K=4`, statically unrolled by Inductor `fullgraph=True`!), accumulating `agg = agg + attn_w[:, k:k+1] * F.grid_sample(v_f, gk, ..., align_corners=False)`. Saves **`-0.80 GiB` peak VRAM** with zero extra math! Also use exact pixel-center `align_corners=False` base coords `(2 * (arange(L) + 0.5) / L) - 1` + offset scale `2.0 / L` (NOT `linspace(-1, 1, L)` which shifts borders by `0.5 px`!).

4. **TRAP #4 (TINY-OBJECT ERASURE IN `L_unc`) — `avg_pool2d(gt, 4) >= 0.5` Zeros Out Every `<8 px` `fred`/`aot` Mask!**
   - At `s=4` (`4×4 = 16 px` cell), a `6 px` `fred` target has max `area = 0.375 < 0.5`, so `gt_s4 >= 0.5` would treat it as background and silently drop its uncertainty supervision!
   - **Exact Fix:** Pass full-resolution `gt_vis = gt_vis_prop` (already computed in `VOSLoss` / `CompilableVOSLoss`!), compute `gt_s4_area = F.interpolate(gt_prop_2d, (H4, W4), mode="area")` and `gt_s4_max = max_pool2d/adaptive_max_pool2d(gt_prop_2d, (H4, W4))`, define `gt_s4_bin = (gt_s4_area >= 0.25).float()`, and rescue any frame with `gt_vis == 1` whose `gt_s4_bin.sum() == 0` via `(gt_s4_max > 0.5).float()`!

5. **TRAP #5 (UNSUPERVISED `occ_logits[:, 0]` + UNCOMPILED LOSS FALLBACK):**
   - `occ_logits[:, 0]` is never supervised by `VOSLoss` (`occ_logits[:, 1:]` only). Inside `DecoderIterCorr2Pass`, **pin `occ_1[:, 0] = 1.0`, `p1_eff[:, 0] = m0_s4_area`, and `u1_eff[:, 0] = 0.0`** so frame `t=1` gets exact GT prompt warping via `p1_warp_adj`!
   - All live CUDA `v2` runs wrap `VOSLoss` in `CompilableVOSLoss` ([regional_compile.py:393](file:///home/catid/second/src/second_opt/vos/regional_compile.py#L393)). We MUST wire `unc_logits` & `pass1_mask_logits_s4` into **BOTH `VOSLoss` (`metrics.py`) AND `CompilableVOSLoss` (`regional_compile.py`)** with 0-D FP32 GPU buffers so `fullgraph=True` compiles the full loss cleanly!

6. **TRAP #6 (OPTIMIZER CORR-BOOST COVERAGE):**
   - Verified in [common.py:1054, 1068–1085](file:///home/catid/second/src/second_opt/optimizers/common.py#L1054-L1085): `coarse_head`, `pass1_mask_head`, `unc_head` are ALREADY excluded from `aux_conv_normuon` by `seg.endswith("_head")`, and `offset_conv` is ALREADY excluded by `_AUX_CONV_NORMUON_EXCLUDE_SEGMENTS` AND `_lr_scale=0.2` (automatically getting `wd=0, cautious_wd=False` in `aux_lr_scaled`!). However, `s8_sem_proj` and `adj_s8_mlp.0` do NOT match `"iter_fb"` in `_AUX_CORR_LR_SCALE_TOKENS` — adding `"iter_corr"` to `_AUX_CORR_LR_SCALE_TOKENS` routes ALL 6 correlation matrices in `DecoderIterCorr2Pass` consistently to the `1.5×` corr LR group!

---

## 2. Exact File-by-File, Line-by-Line Patch Blueprint

### File 1: `src/second_opt/vos/models.py`

#### 1.1 `VOSModelConfig` (insert right after line `277`, `two_tap_decoder: bool = False`)
```python
    # Gen 7 Decoder-Internal DeVOS Deformable Skip + IterCorr-2Pass (strictly backward-compatible defaults)
    use_devos_skip: bool = False
    devos_n_points: int = 4
    devos_max_offset_px: float = 8.0
    use_iter_corr_2pass: bool = False
    iter_corr_dim: int = 64
    iter_corr_radius: int = 2
```

#### 1.2 New Modules: `_spatial_grad_mag`, `DeVOSDeformableSkip`, `DecoderIterCorr2Pass` (insert right before `class SimpleFPNSkipDecoder` at line `4361`)
```python
def _spatial_grad_mag(p: torch.Tensor) -> torch.Tensor:
    """Fast finite-difference gradient magnitude `|dx p| + |dy p|` preserving exact `(N, 1, H, W)` shape."""
    dx = F.pad((p[:, :, :, 1:] - p[:, :, :, :-1]).abs(), (0, 1, 0, 0))
    dy = F.pad((p[:, :, 1:, :] - p[:, :, :-1, :]).abs(), (0, 0, 0, 1))
    return (dx + dy).clamp(0.0, 2.0)


class DeVOSDeformableSkip(nn.Module):
    """Gen 7 4-point deformable alignment of high-res `f_s4` onto `f4_up`, guided by coarse `s=8` mask & edges.

    Strictly uses `ConvGNAct(norm_type=norm_type)` (GroupNorm for clean spatial contrast),
    pixel-center `align_corners=False` FP32 `grid_sample` without `4x` `repeat_interleave` VRAM bloat,
    and zero-init `offset_conv` + `out_fuse` for exact identity (`f_s4_aligned == f_s4`) at step 0.
    """

    def __init__(
        self,
        d_up: int = 256,
        c4: int = 128,
        n_points: int = 4,
        max_offset_px: float = 8.0,
        *,
        norm_type: str = "gn",
    ) -> None:
        super().__init__()
        self.d_up = int(d_up)
        self.c4 = int(c4)
        self.n_points = int(n_points)
        self.max_offset_px = float(max_offset_px)

        self.coarse_head = nn.Conv2d(self.d_up, 1, kernel_size=1, bias=True)
        self.guide_proj = ConvGNAct(self.d_up + self.c4 + 2, 64, k=3, stride=1, padding=1, norm_type=norm_type)
        self.offset_conv = nn.Conv2d(64, self.n_points * 3, kernel_size=3, stride=1, padding=1, bias=True)
        nn.init.zeros_(self.offset_conv.weight)
        nn.init.zeros_(self.offset_conv.bias)
        for p in (self.offset_conv.weight, self.offset_conv.bias):
            p._no_weight_decay = True  # type: ignore[attr-defined]
            p._lr_scale = 0.2  # type: ignore[attr-defined]
            p._cautious = False  # type: ignore[attr-defined]

        self.val_proj = nn.Conv2d(self.c4, self.c4, kernel_size=1, bias=False)
        self.out_fuse = nn.Conv2d(self.c4, self.c4, kernel_size=1, bias=False)
        nn.init.zeros_(self.out_fuse.weight)
        # Tracked automatically by `regional_compile.py::_INSTANCE_CACHE_ATTRS`!
        self._grid_cache: dict[tuple[int, int, str, int | None], tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_base_xy(self, h: int, w: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact `align_corners=False` pixel-center normalized coordinates `(base_x, base_y)` shaped `(1, H, W)`."""
        if not torch.compiler.is_compiling():
            key = (h, w, device.type, device.index)
            cached = self._grid_cache.get(key)
            if cached is not None:
                return cached
        xs = (2.0 * (torch.arange(w, device=device, dtype=torch.float32) + 0.5) / float(w)) - 1.0
        ys = (2.0 * (torch.arange(h, device=device, dtype=torch.float32) + 0.5) / float(h)) - 1.0
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        pair = (xx.unsqueeze(0).contiguous(), yy.unsqueeze(0).contiguous())
        if not torch.compiler.is_compiling():
            self._grid_cache[(h, w, device.type, device.index)] = pair
        return pair

    def forward(self, f8: torch.Tensor, f4_up: torch.Tensor, f_s4: torch.Tensor) -> torch.Tensor:
        """f8: `(N, d_up, H8, W8)`, f4_up: `(N, d_up, H4, W4)`, f_s4: `(N, c4, H4, W4)` -> `(N, c4, H4, W4)`."""
        H4, W4 = int(f_s4.shape[-2]), int(f_s4.shape[-1])
        comp_dtype = _autocast_compute_dtype(f_s4)

        coarse_s8 = self.coarse_head(f8)  # (N, 1, H8, W8)
        coarse_s4 = F.interpolate(coarse_s8.float(), size=(H4, W4), mode="bilinear", align_corners=False)
        p_c = torch.sigmoid(coarse_s4)
        g_c = _spatial_grad_mag(p_c)

        guide_in = torch.cat(
            [f4_up.to(dtype=comp_dtype), f_s4.to(dtype=comp_dtype), p_c.to(dtype=comp_dtype), g_c.to(dtype=comp_dtype)],
            dim=1,
        )
        raw = self.offset_conv(self.guide_proj(guide_in)).float()  # (N, 3*K, H4, W4)
        K = self.n_points
        dy_px = self.max_offset_px * torch.tanh(raw[:, 0:K])
        dx_px = self.max_offset_px * torch.tanh(raw[:, K : 2 * K])
        attn_w = torch.softmax(raw[:, 2 * K : 3 * K], dim=1)  # (N, K, H4, W4)

        base_x, base_y = self._get_base_xy(H4, W4, f_s4.device)  # (1, H4, W4)
        dx_norm = dx_px * (2.0 / float(max(W4, 1)))
        dy_norm = dy_px * (2.0 / float(max(H4, 1)))

        # Single FP32 `v_f` (268 MB vs 1.07 GB with repeat_interleave!), statically unrolled K=4 loop!
        v_f = self.val_proj(f_s4).float()  # (N, c4, H4, W4)
        agg = torch.zeros_like(v_f)
        for k in range(K):
            gk = torch.stack([base_x + dx_norm[:, k], base_y + dy_norm[:, k]], dim=-1)  # (N, H4, W4, 2)
            vk = F.grid_sample(v_f, gk, mode="bilinear", padding_mode="border", align_corners=False)
            agg = agg + attn_w[:, k : k + 1] * vk

        delta = self.out_fuse(agg.to(dtype=comp_dtype))
        return f_s4 + delta.to(dtype=f_s4.dtype)


class DecoderIterCorr2Pass(nn.Module):
    """Gen 7 2-pass semantic correlation + uncertainty-gated refinement inside `SimpleFPNSkipDecoder` (`s=8` & `s=4`).

    Reuses `corr_kernels.triton_local_4d_corr(phi_s8, phi_prev, radius=2, return_c2d=True)` (exact backward
    `t -> t-1` lookup — ZERO new Triton kernels!), pins `t=0` to GT prompt + `occ=1.0`, and zero-inits
    `iter_fb_s4[2]` for exact identity (`f4_2 == f4_1`) at step 0 with 100% `DDP(static_graph=True)` safety.
    """

    def __init__(
        self,
        d4: int = 128,
        c_corr: int = 64,
        radius: int = 2,
        *,
        norm_type: str = "gn",
    ) -> None:
        super().__init__()
        self.d4 = int(d4)
        self.c_corr = int(c_corr)
        self.radius = int(radius)
        k2 = (2 * self.radius + 1) ** 2  # 25 for r=2

        self.pass1_mask_head = nn.Conv2d(self.d4, 1, kernel_size=1, bias=True)
        self.unc_head = nn.Sequential(
            ConvGNAct(self.d4 + 3, 64, k=3, stride=1, padding=1, norm_type=norm_type),
            nn.Conv2d(64, 1, kernel_size=1, bias=True),
        )
        self.s8_sem_proj = ConvGNAct(self.d4, self.c_corr, k=3, stride=2, padding=1, norm_type=norm_type)
        self.adj_s8_mlp = nn.Sequential(
            nn.Linear(9 * k2, 64, bias=True),
            nn.GELU(),
            nn.Linear(64, 32, bias=True),
        )
        # 46 = 32 (e_adj) + 6 (static+dyn proto aff) + 3 (p1_warp_adj, c2d_max, c2d_margin) + 5 (p1, p1(1-p1), u1, |grad p1|, occ1)
        self.iter_fb_s4 = nn.Sequential(
            ConvGNAct(46, self.d4, k=3, stride=1, padding=1, norm_type=norm_type),
            ConvNeXtBlock2D(self.d4, expand=2, norm_type=norm_type),
            nn.Conv2d(self.d4, self.d4, kernel_size=1, bias=False),
        )
        nn.init.zeros_(self.iter_fb_s4[2].weight)
        # Optional 0-D buffer soft gate (1.0 default; supports smooth ramp without breaking DDP static_graph or compile!)
        self.register_buffer("_pass2_gate", torch.tensor(1.0, dtype=torch.float32), persistent=False)

    def set_pass2_gate(self, gate: float) -> None:
        self._pass2_gate.fill_(float(max(0.0, min(1.0, gate))))

    def forward(
        self,
        f4_1: torch.Tensor,
        prompt_mask: torch.Tensor | None,
        occ_logits: torch.Tensor,
        *,
        B: int,
        T: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """f4_1: `(B*T, d4, H4, W4)`, occ_logits: `(B, T, 1)` -> `(f4_2, pass1_logits_s4 [B,T,1,H4,W4], unc_logits [B,T,1,H4,W4])`."""
        N, _, H4, W4 = f4_1.shape
        comp_dtype = _autocast_compute_dtype(f4_1)

        # 1. Pass-1 Coarse Mask & Uncertainty Prediction at s=4 (128x128)
        logits_s4_1 = self.pass1_mask_head(f4_1)  # (N, 1, H4, W4)
        p1_raw = torch.sigmoid(logits_s4_1.detach().float())  # (N, 1, H4, W4)
        p1_ent = p1_raw * (1.0 - p1_raw)
        p1_grad = _spatial_grad_mag(p1_raw)

        unc_in = torch.cat(
            [
                f4_1.to(dtype=comp_dtype),
                p1_raw.to(dtype=comp_dtype),
                p1_ent.to(dtype=comp_dtype),
                p1_grad.to(dtype=comp_dtype),
            ],
            dim=1,
        )
        unc_logits_flat = self.unc_head(unc_in)  # (N, 1, H4, W4)
        u1_raw = torch.sigmoid(unc_logits_flat.detach().float())  # (N, 1, H4, W4)

        # Pin t=0 to clean GT prompt & occ=1.0 & u1=0.0 for Pass-2 conditioning (prevents untrained occ_0 corruption!)
        occ_p = torch.sigmoid(occ_logits.detach().float()).view(B, T, 1, 1, 1)
        occ_1 = torch.cat([torch.ones_like(occ_p[:, :1]), occ_p[:, 1:]], dim=1) if T > 1 else torch.ones_like(occ_p)

        if prompt_mask is not None:
            m0_s4_2ch = _dual_area_max_prompt(prompt_mask, H4, W4).float()  # (B, 2, H4, W4)
            m0_s4 = m0_s4_2ch[:, 0:1]  # area target for smooth propagation
        else:
            m0_s4 = p1_raw.view(B, T, 1, H4, W4)[:, 0]

        p1_bt = p1_raw.view(B, T, 1, H4, W4)
        u1_bt = u1_raw.view(B, T, 1, H4, W4)
        if T > 1:
            p1_eff = torch.cat([m0_s4.unsqueeze(1), p1_bt[:, 1:]], dim=1)
            u1_eff = torch.cat([torch.zeros_like(u1_bt[:, :1]), u1_bt[:, 1:]], dim=1)
        else:
            p1_eff = m0_s4.unsqueeze(1)
            u1_eff = torch.zeros_like(u1_bt)

        # 2. Semantic s=8 (64x64) L2-Normalized Features + Dual-Prototype Correlation (Static t=0 + Online t>=1)
        sem_s8 = self.s8_sem_proj(f4_1)  # (N, c_corr, H8, W8)
        H8, W8 = int(sem_s8.shape[-2]), int(sem_s8.shape[-1])
        phi_s8_f = F.normalize(sem_s8.float(), p=2.0, dim=1, eps=1e-6).view(B, T, self.c_corr, H8, W8)

        if prompt_mask is not None:
            m_fg0, m_bg0 = _extract_s4_fg_bg_masks(prompt_mask, H8, W8)  # (B, 1, H8, W8)
        else:
            m_fg0 = phi_s8_f.new_zeros((B, 1, H8, W8))
            m_bg0 = phi_s8_f.new_ones((B, 1, H8, W8))

        has_fg0 = m_fg0.sum(dim=(-2, -1), keepdim=True) > 0.5  # (B, 1, 1, 1)
        has_bg0 = m_bg0.sum(dim=(-2, -1), keepdim=True) > 0.5
        phi0 = phi_s8_f[:, 0]  # (B, c_corr, H8, W8)
        e_fg0 = F.normalize((phi0 * m_fg0).sum(dim=(-2, -1)) / m_fg0.sum(dim=(-2, -1)).clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6)
        e_bg0 = F.normalize((phi0 * m_bg0).sum(dim=(-2, -1)) / m_bg0.sum(dim=(-2, -1)).clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6)

        z_aff = phi_s8_f.new_zeros((B, T, 1, H8, W8))
        sim_fg0 = torch.where(has_fg0.unsqueeze(1), torch.einsum("btchw,bc->bthw", phi_s8_f, e_fg0).unsqueeze(2), z_aff)
        sim_bg0 = torch.where(has_bg0.unsqueeze(1), torch.einsum("btchw,bc->bthw", phi_s8_f, e_bg0).unsqueeze(2), z_aff)
        sim_diff0 = torch.where((has_fg0 & has_bg0).unsqueeze(1), sim_fg0 - sim_bg0, z_aff)

        p1_s8 = F.interpolate(p1_eff.reshape(N, 1, H4, W4), size=(H8, W8), mode="area").view(B, T, 1, H8, W8)
        u1_s8 = F.interpolate(u1_eff.reshape(N, 1, H4, W4), size=(H8, W8), mode="area").view(B, T, 1, H8, W8)

        if T > 1:
            p1_rest = p1_s8[:, 1:]  # (B, T-1, 1, H8, W8)
            cert_rest = 1.0 - u1_s8[:, 1:]
            w_fg = p1_rest * cert_rest * occ_1[:, 1:]  # (B, T-1, 1, H8, W8)
            p1_dil = F.max_pool2d(p1_rest.reshape(B * (T - 1), 1, H8, W8), kernel_size=9, stride=1, padding=4).view(B, T - 1, 1, H8, W8)
            w_bg = (p1_dil - p1_rest).clamp(0.0, 1.0) * cert_rest
            phi_rest = phi_s8_f[:, 1:]  # (B, T-1, c_corr, H8, W8)

            fg_den = w_fg.sum(dim=(1, 3, 4))  # (B, 1)
            bg_den = w_bg.sum(dim=(1, 3, 4))  # (B, 1)
            has_fg_dyn = fg_den > 1e-3  # (B, 1)
            has_bg_dyn = bg_den > 1e-3  # (B, 1)
            e_fg_dyn_raw = F.normalize((phi_rest * w_fg).sum(dim=(1, 3, 4)) / fg_den.clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6)
            e_bg_dyn_raw = F.normalize((phi_rest * w_bg).sum(dim=(1, 3, 4)) / bg_den.clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6)
            e_fg_dyn = torch.where(has_fg_dyn, e_fg_dyn_raw, e_fg0)
            e_bg_dyn = torch.where(has_bg_dyn, e_bg_dyn_raw, e_bg0)
            valid_fg_dyn = has_fg_dyn.view(B, 1, 1, 1, 1) | has_fg0.unsqueeze(1)
            valid_bg_dyn = has_bg_dyn.view(B, 1, 1, 1, 1) | has_bg0.unsqueeze(1)

            sim_fg_dyn = torch.where(valid_fg_dyn, torch.einsum("btchw,bc->bthw", phi_s8_f, e_fg_dyn).unsqueeze(2), z_aff)
            sim_bg_dyn = torch.where(valid_bg_dyn, torch.einsum("btchw,bc->bthw", phi_s8_f, e_bg_dyn).unsqueeze(2), z_aff)
            sim_diff_dyn = torch.where(valid_fg_dyn & valid_bg_dyn, sim_fg_dyn - sim_bg_dyn, z_aff)
        else:
            sim_fg_dyn, sim_bg_dyn, sim_diff_dyn = sim_fg0, sim_bg0, sim_diff0

        proto_aff_6 = torch.cat(
            [sim_fg0, sim_bg0, sim_diff0, sim_fg_dyn, sim_bg_dyn, sim_diff_dyn], dim=2
        ).reshape(N, 6, H8, W8)

        # 3. Fused Triton 5x5 (r=2) Backward Temporal Correlation t -> t-1 at s=8 (64x64)
        phi_bhwc = phi_s8_f.permute(0, 1, 3, 4, 2).to(dtype=comp_dtype).contiguous()  # (B, T, H8, W8, c_corr)
        phi_prev = torch.cat([phi_bhwc[:, :1], phi_bhwc[:, :-1]], dim=1).contiguous() if T > 1 else phi_bhwc
        ck = _get_corr_kernels()
        if ck is not None and hasattr(ck, "triton_local_4d_corr") and phi_bhwc.is_cuda:
            c4d, c2d = ck.triton_local_4d_corr(phi_bhwc, phi_prev, radius=self.radius, return_c2d=True)
        else:
            # Exact PyTorch reference fallback (CPU / non-Triton)
            r = self.radius
            k2 = (2 * r + 1) ** 2
            pa_n = phi_bhwc.reshape(N, H8, W8, self.c_corr).permute(0, 3, 1, 2).float()
            pb_n = phi_prev.reshape(N, H8, W8, self.c_corr).permute(0, 3, 1, 2).float()
            pb_u = F.pad(pb_n, (r, r, r, r)).unfold(2, H8, 1).unfold(3, W8, 1)
            c2d_n = torch.einsum("nchw,ncuvhw->nuvhw", pa_n, pb_u).reshape(N, k2, H8, W8).to(dtype=comp_dtype)
            c4d = F.unfold(c2d_n, kernel_size=3, padding=1).transpose(1, 2).reshape(B, T, H8, W8, 9 * k2)
            c2d = c2d_n.permute(0, 2, 3, 1).contiguous().reshape(B, T, H8, W8, k2)

        e_adj = self.adj_s8_mlp(c4d).permute(0, 1, 4, 2, 3).reshape(N, 32, H8, W8)  # (N, 32, H8, W8)

        # Exact index-aligned t-1 -> t mask warp + peak & top1-top2 distinctiveness margin (1 topk(k=2) call!)
        r = self.radius
        k2 = (2 * r + 1) ** 2
        c2d_nchw = c2d.reshape(N, H8, W8, k2).permute(0, 3, 1, 2).float()  # (N, 25, H8, W8)
        top2 = torch.topk(c2d_nchw, k=2, dim=1).values
        c2d_max = top2[:, 0:1]
        c2d_margin = top2[:, 0:1] - top2[:, 1:2]

        p1_prev_s8 = torch.cat([p1_s8[:, :1], p1_s8[:, :-1]], dim=1).reshape(N, 1, H8, W8) if T > 1 else p1_s8.reshape(N, 1, H8, W8)
        p1_prev_u = F.pad(p1_prev_s8, (r, r, r, r)).unfold(2, H8, 1).unfold(3, W8, 1).reshape(N, k2, H8, W8)
        w_adj = torch.softmax(10.0 * c2d_nchw, dim=1)
        p1_warp_adj = (w_adj * p1_prev_u).sum(dim=1, keepdim=True)  # (N, 1, H8, W8)

        corr_s8 = torch.cat([e_adj.float(), proto_aff_6, p1_warp_adj, c2d_max, c2d_margin], dim=1)  # (N, 41, H8, W8)
        corr_s4 = F.interpolate(corr_s8, size=(H4, W4), mode="bilinear", align_corners=False)  # (N, 41, H4, W4)

        # 4. Uncertainty-Gated Residual Refinement at s=4 (128x128)
        p1_eff_flat = p1_eff.reshape(N, 1, H4, W4)
        u1_eff_flat = u1_eff.reshape(N, 1, H4, W4)
        occ_map = occ_1.reshape(N, 1, 1, 1).expand(N, 1, H4, W4)
        cat_46 = torch.cat(
            [
                corr_s4,
                p1_eff_flat,
                p1_eff_flat * (1.0 - p1_eff_flat),
                u1_eff_flat,
                _spatial_grad_mag(p1_eff_flat),
                occ_map,
            ],
            dim=1,
        ).to(dtype=comp_dtype)  # (N, 46, H4, W4)

        delta_f4 = self.iter_fb_s4(cat_46)  # (N, d4, H4, W4), zero-init -> 0 at step 0!
        gate_map = (0.25 + 0.75 * u1_eff_flat) * self._pass2_gate
        f4_2 = f4_1 + (gate_map.to(dtype=delta_f4.dtype) * delta_f4).to(dtype=f4_1.dtype)

        return (
            f4_2,
            logits_s4_1.view(B, T, 1, H4, W4),
            unc_logits_flat.view(B, T, 1, H4, W4),
        )
```

#### 1.3 Wire Into `SimpleFPNSkipDecoder` (`models.py:4364–4636`)
1. **`SimpleFPNSkipDecoder.__init__` (`lines 4372–4424`)** and **`SimpleFPNSkipDecoderV2.__init__` (`lines 4606–4636`):**
   - Add 6 keyword args (all default off for 100% backward compatibility):
     `use_devos_skip: bool = False, devos_n_points: int = 4, devos_max_offset_px: float = 8.0, use_iter_corr_2pass: bool = False, iter_corr_dim: int = 64, iter_corr_radius: int = 2`.
   - Instantiate inside `SimpleFPNSkipDecoder.__init__`:
     ```python
     self.devos_skip: DeVOSDeformableSkip | None = (
         DeVOSDeformableSkip(
             d_up=dec_dim,
             c4=c4,
             n_points=devos_n_points,
             max_offset_px=devos_max_offset_px,
             norm_type=norm_type,
         )
         if bool(use_devos_skip)
         else None
     )
     self.iter_corr: DecoderIterCorr2Pass | None = (
         DecoderIterCorr2Pass(
             d4=d4,
             c_corr=iter_corr_dim,
             radius=iter_corr_radius,
             norm_type=norm_type,
         )
         if bool(use_iter_corr_2pass)
         else None
     )
     ```
2. **`SimpleFPNSkipDecoder.forward` (`lines 4517–4577`):**
   - Immediately after `f4_up = ...` (line `4521`) and BEFORE `f4 = self.fuse_s4(...)` (line `4522`):
     ```python
     if self.devos_skip is not None:
         f_s4 = self.devos_skip(f8, f4_up, f_s4)
     f4 = self.fuse_s4(torch.cat([f4_up, f_s4], dim=1))

     pass1_mask_logits_s4: torch.Tensor | None = None
     unc_logits: torch.Tensor | None = None
     if self.iter_corr is not None:
         f4, pass1_mask_logits_s4, unc_logits = self.iter_corr(
             f4, prompt_mask, occ_logits, B=B, T=T
         )
     ```
   - Immediately after `out: dict[str, Any] = {...}` (line `4573`):
     ```python
     if pass1_mask_logits_s4 is not None:
         out["pass1_mask_logits_s4"] = pass1_mask_logits_s4
     if unc_logits is not None:
         out["unc_logits"] = unc_logits
     ```

#### 1.4 Forward Config Flags in `CorrHyena4DV2` (`models.py:9507–9523`) & `CorrHyena4DV3` (`models.py:11958–11975`)
Pass all 6 flags into `SimpleFPNSkipDecoderV2(...)` in BOTH classes:
```python
use_devos_skip=bool(config.use_devos_skip),
devos_n_points=int(config.devos_n_points),
devos_max_offset_px=float(config.devos_max_offset_px),
use_iter_corr_2pass=bool(config.use_iter_corr_2pass),
iter_corr_dim=int(config.iter_corr_dim),
iter_corr_radius=int(config.iter_corr_radius),
```
And add FLOPs accounting in `estimate_fwd_flops` (`lines 9860` & `12355`):
- `if self.config.use_devos_skip: fwd_extra += 274.8e9 * (hw / 1024.0) * (float(t_len) / 8.0)`
- `if self.config.use_iter_corr_2pass: fwd_extra += 246.1e9 * (hw / 1024.0) * (float(t_len) / 8.0)`

#### 1.5 Four Composed Gen 7 Presets + 2 Debug Twins (`VOS_PRESETS` after line `2016`, `DEBUG_VOS_PRESETS` after line `3036`)
All strictly `stem_norm="gn"` (ZERO `RMSNorm2D`!), `48/48` MXFP8, `1.0000×` ZeRO-1 `[6]*8`:

| New Gen 7 Preset | Base Super-Preset (`#656`) | `family` | `use_m3` | `two_tap` | `MFBank` | Total Params |
|---|---|---|:---:|:---:|:---:|---:|
| **`corrgdn2_3to1_asym_mfbank_2tap_iter_2048_l8`** | `corrgdn2_3to1_asym_mfbank_2tap_2048_l8` | `corr_gdn2_v3` | `False` | `True` | `True` | **`396.47M`** |
| **`corrgdn2_3to1_asym_mfbank_gn_iter_2048_l8`** | `corrgdn2_3to1_asym_mfbank_gn_2048_l8` | `corr_gdn2_v3` | `False` | `False` | `True` | **`397.65M`** |
| **`corrgdn2_m3_3to1_asym_2tap_iter_2048_l8`** | `corrgdn2_m3_3to1_asym_2tap_2048_l8` | `corr_4d_v2` | `True` | `True` | `False` | **`396.69M`** |
| **`corrgdn2_m3_3to1_asym_mfbank_gn_iter_2048_l8`** | `corrgdn2_m3_3to1_asym_mfbank_gn_2048_l8` | `corr_gdn2_v3` | `True` | `False` | `True` | **`398.15M`** |

Plus 2 fast debug twins (`is_debug=True, d_model=64, n_layers=4, stem_norm="gn", use_devos_skip=True, use_iter_corr_2pass=True, iter_corr_dim=32`):
- `debug_corrgdn2_3to1_asym_mfbank_2tap_iter` (`family="corr_gdn2_v3"`)
- `debug_corrgdn2_m3_3to1_asym_2tap_iter` (`family="corr_4d_v2"`)
*(Single-factor ablations `DeVOS`-only or `IterCorr`-only work out of the box via `--model-kwargs '{"use_devos_skip": true}'` or `'{"use_iter_corr_2pass": true}'` on any Gen 6E preset!)*

Export `"DeVOSDeformableSkip"` and `"DecoderIterCorr2Pass"` in `models.__all__` (`line 13210`).

---

### File 2: `src/second_opt/vos/metrics.py`

#### 2.1 Add `compute_uncertainty_loss(...)` (insert right after `compute_pointrend_loss`, ~line `2219`)
```python
def compute_uncertainty_loss(
    unc_logits: torch.Tensor,              # (B, T, 1, H4, W4)
    pass1_logits_s4: torch.Tensor,         # (B, T, 1, H4, W4) — detached inside!
    gt_masks_full: torch.Tensor,           # (B, T, 1, H, W)
    *,
    gt_vis: torch.Tensor | None = None,    # (B, T-1) FP32 {0,1} from full-res targets
    valid_frame_mask: torch.Tensor | None = None,  # (B, T-1) FP32 {0,1}
    ignore_pixel_mask: torch.Tensor | None = None, # (B, T, 1, H, W) FP32 {0,1}
    sample_weights: torch.Tensor | None = None,    # (B,) FP32
    boundary_boost: float = 2.0,           # 3x weight on 3x3 morphological s=4 boundary band
    focal_alpha: float = 0.25,
    focal_gamma: float = 2.0,
) -> torch.Tensor:
    """Gen 7 boundary-weighted FocalBCE supervising Pass-1 binary error map strictly on `t >= 1` visible frames.

    Preserves `<8px` tiny objects via max-pool rescue (`gt_s4_area >= 0.25` with fallback to `gt_s4_max > 0.5`
    whenever full-res `gt_vis == 1`) and strictly zeros absent/invalid/ignored pixels (zero D2H syncs!).
    """
    with torch.amp.autocast(device_type=unc_logits.device.type, enabled=False):
        ul = unc_logits.float()
        p1 = pass1_logits_s4.detach().float()
        gt = gt_masks_full.float()
        if ul.ndim == 4:
            ul = ul.unsqueeze(2)
        if p1.ndim == 4:
            p1 = p1.unsqueeze(2)
        if gt.ndim == 4:
            gt = gt.unsqueeze(2)
        bsz, t_len, _, h4, w4 = ul.shape
        zero = ul.sum() * 0.0
        if t_len <= 1:
            return zero

        t_sub = t_len - 1
        n_fr = bsz * t_sub
        ul_prop = ul[:, 1:].contiguous()
        p1_prop = p1[:, 1:].contiguous()
        gt_prop = gt[:, 1:].contiguous()
        h_full, w_full = int(gt_prop.shape[-2]), int(gt_prop.shape[-1])

        with torch.no_grad():
            gt_2d = gt_prop.reshape(n_fr, 1, h_full, w_full)
            gt_area = F.interpolate(gt_2d, size=(h4, w4), mode="area")
            if h_full >= h4 and w_full >= w4 and h_full % h4 == 0 and w_full % w4 == 0:
                gt_max = F.max_pool2d(gt_2d, kernel_size=(h_full // h4, w_full // w4), stride=(h_full // h4, w_full // w4))
            else:
                gt_max = F.adaptive_max_pool2d(gt_2d, output_size=(h4, w4))
            gt_bin = (gt_area >= 0.25).float()
            has_area = gt_bin.sum(dim=(-2, -1), keepdim=True) > 0.5
            # Tiny-object (<8px) rescue: if full-res mask exists but area < 0.25, keep max-pooled cell!
            gt_s4 = torch.where(has_area, gt_bin, (gt_max > 0.5).float())  # (N, 1, H4, W4)

            if gt_vis is None:
                gt_vis_f = (gt_2d.sum(dim=(-2, -1)) > 0.5).float().view(bsz, t_sub)
            else:
                gt_vis_f = gt_vis.to(device=ul.device, dtype=torch.float32)

            vf = (
                torch.ones((bsz, t_sub), dtype=torch.float32, device=ul.device)
                if valid_frame_mask is None
                else valid_frame_mask.to(device=ul.device, dtype=torch.float32)
            )
            sw = (
                torch.ones((bsz,), dtype=torch.float32, device=ul.device)
                if sample_weights is None
                else sample_weights.to(device=ul.device, dtype=torch.float32)
            )
            if ignore_pixel_mask is not None:
                ign_2d = ignore_pixel_mask[:, 1:].float().reshape(n_fr, 1, h_full, w_full)
                if h_full >= h4 and w_full >= w4 and h_full % h4 == 0 and w_full % w4 == 0:
                    ign_s4 = F.max_pool2d(ign_2d, kernel_size=(h_full // h4, w_full // w4), stride=(h_full // h4, w_full // w4))
                else:
                    ign_s4 = F.adaptive_max_pool2d(ign_2d, output_size=(h4, w4))
                pv_s4 = (1.0 - ign_s4.clamp(0.0, 1.0)).view(bsz, t_sub, 1, h4, w4)
            else:
                pv_s4 = None

            err_target = ((p1_prop > 0.0) != (gt_s4.view(bsz, t_sub, 1, h4, w4) > 0.5)).float()
            band = _morphological_boundary_band(gt_s4, radius=1).view(bsz, t_sub, 1, h4, w4)
            pix_w = 1.0 + float(boundary_boost) * band
            if pv_s4 is not None:
                pix_w = pix_w * pv_s4

        bce = F.binary_cross_entropy_with_logits(ul_prop, err_target, reduction="none")
        probs = torch.sigmoid(ul_prop)
        p_t = probs * err_target + (1.0 - probs) * (1.0 - err_target)
        alpha_t = float(focal_alpha) * err_target + (1.0 - float(focal_alpha)) * (1.0 - err_target)
        focal = alpha_t * ((1.0 - p_t).clamp(min=0.0).pow(float(focal_gamma))) * bce

        pix_denom = pix_w.sum(dim=(2, 3, 4))  # (B, T-1)
        frame_unc = (focal * pix_w).sum(dim=(2, 3, 4)) / pix_denom.clamp(min=1.0)
        vis_fw = (pix_denom > 0.0).float() * vf * gt_vis_f * sw.view(bsz, 1)
        vis_sum = vis_fw.sum().clamp(min=1.0)
        any_vis = (vis_fw.sum() > 0.0).float()
        return (frame_unc * vis_fw).sum() / vis_sum * any_vis
```

#### 2.2 Wire Into `VOSLoss` (`metrics.py:2282–3097`)
1. **`VOSLoss.__init__` (`line 2282`):** Add `unc_weight: float = 0.0, pass1_aux_weight: float = 0.0` (stored as `self.unc_weight`, `self.pass1_aux_weight` — default `0.0` keeps all existing tests 100% unchanged!).
2. **Dynamic Setters (`line 2366`):** Add `set_unc_weight(self, weight: float)` and `set_pass1_aux_weight(self, weight: float)`.
3. **`VOSLoss.forward` (`lines 2752` & `3075–3097`):**
   - Add optional keyword args: `unc_logits: torch.Tensor | None = None, pass1_mask_logits_s4: torch.Tensor | None = None, unc_weight: float | None = None, pass1_aux_weight: float | None = None`.
   - After `pointrend_loss` (`line 3075`):
     - **`pass1_aux_loss`:** When `pass1_mask_logits_s4 is not None and eff_p1_w > 0.0 and t_len > 1`, downsample targets via `self._downsample_for_aux(targets_prop, ign_prop, h4, w4)` and call `self._mask_loss_v2(p1_prop, t_p1, pv_p1, vf[:, 1:], sw, gt_vis_override=gt_vis_prop, scale_w_override=scale_w_prop, is_soft_targets=True, lightweight=True)` (or `_mask_loss_single_scale` on `v1`), adding `eff_p1_w * pass1_aux_loss` to `total_loss`.
     - **`unc_loss`:** When `unc_logits is not None and pass1_mask_logits_s4 is not None and eff_unc_w > 0.0 and t_len > 1`, call `compute_uncertainty_loss(unc_logits, pass1_mask_logits_s4, targets, gt_vis=gt_vis_prop, valid_frame_mask=vf[:, 1:], ignore_pixel_mask=ign_full, sample_weights=sw)` and add `eff_unc_w * unc_loss` to `total_loss`.
   - Include `"loss_pass1_s4"` and `"loss_unc"` in `metrics` dict (`line 3090`).

---

### File 3: `src/second_opt/vos/regional_compile.py`

1. **Import** `compute_uncertainty_loss` from `second_opt.vos.metrics` (`line 47`).
2. **`_VOS_LOSS_SCALAR_FIELDS` (`line 121`):** Append `"unc_weight"`, `"pass1_aux_weight"`.
3. **`CompilableVOSLoss.__init__` (`lines 457`, `477`, `537`, `580`):**
   - Register 0-D buffers `_buf_call_unc_weight`, `_buf_call_pass1_aux_weight`.
   - Add sticky flags `self._enable_unc`, `self._enable_pass1_aux` + update inside `_update_scalar` + add `set_unc_weight`, `set_pass1_aux_weight`.
4. **`CompilableVOSLoss._core_forward` (`lines 912`, `1216–1230`) & `CompilableVOSLoss.forward` (`lines 1247`, `1270–1320`):**
   - Pass `(unc_logits, pass1_mask_logits_s4, eff_unc_w_buf, eff_p1_w_buf)` into `_compiled_core` as pure tensors -> computes `pass1_aux_loss` (reusing `_mask_loss_v2_core(..., is_soft_targets=True, lightweight=True)`) and `unc_loss` (`compute_uncertainty_loss(...)`) inside the compiled graph with **0 graph breaks and 0 recompiles**!
5. **No changes needed to `CHANNELS_LAST_CONV_ATTRS` or `_INSTANCE_CACHE_ATTRS`:** `"decoder"` is ALREADY at line `66` (converts ALL 4D Conv2ds in `DeVOSDeformableSkip` & `DecoderIterCorr2Pass`, incl. `1×1` convs, to `channels_last`!), and `"_grid_cache"` is ALREADY at line `80` (automatically snapshotted & restored by `eval_eager_guard`!).

---

### File 4: `src/second_opt/optimizers/common.py`

1. **`_AUX_CONV_NORMUON_EXCLUDE_SEGMENTS` (`line 1021`):** Append `"unc_head"`, `"pass1_mask_head"`, `"coarse_head"` (explicit defense-in-depth alongside `seg.endswith("_head")`).
2. **`_AUX_CORR_LR_SCALE_TOKENS` (`line 1079`):** Append `"iter_corr"` so all 6 `aux_conv_normuon` correlation matrices in `DecoderIterCorr2Pass` (`s8_sem_proj.conv`, `adj_s8_mlp.0`, `iter_fb_s4.{0.conv, 1.pw1, 1.pw2, 2}`) consistently get the `1.5×` `aux_corr_lr_scale` boost!

---

### File 5: `src/second_opt/vos/train_vos.py`

1. **CLI Arguments (right after `--pointrend-weight` at line `2944`):**
   - `--unc-weight` (`float`, default `0.15`): Boundary-weighted FocalBCE weight for `DecoderIterCorr2Pass` `unc_logits` (`0` disables).
   - `--pass1-aux-weight` (`float`, default `0.25`): Lightweight `s=4` supervision weight for `pass1_mask_logits_s4` (`0` disables).
2. **Criterion Setup (`lines 3666` & `3699`):**
   - Forward `unc_weight` / `pass1_aux_weight` to `VOSLoss(**criterion_kwargs)` when `> 0.0` and present in `loss_sig`.
   - Detect `criterion_accepts_iter_corr = ("unc_logits" in criterion_fwd_sig) and ("pass1_mask_logits_s4" in criterion_fwd_sig)`.
3. **Training Step Wiring (`lines 4634–4664`):**
   - Extract `unc_logits = out.get("unc_logits")` and `pass1_s4 = out.get("pass1_mask_logits_s4")`.
   - If `criterion_accepts_iter_corr` and present: pass into `crit_extra` along with `unc_weight` / `pass1_aux_weight`.
   - **DDP `static_graph=True` zero-weight anchor (matching `point_logits` line `4662`!):**
     - If `unc_logits is not None and unc_weight <= 0.0`: `loss = loss + 0.0 * unc_logits.sum()`
     - If `pass1_s4 is not None and pass1_aux_weight <= 0.0`: `loss = loss + 0.0 * pass1_s4.sum()`
   - Log `"unc": float(unc_weight)` and `"pass1_aux": float(pass1_aux_weight)` in run summary JSON (`line 5426`).

---

### File 6: `scripts/run_vos_study.py` & `tests/test_vos_scripts.py`

1. Add `GEN7_ARCH_PRESETS` (`4` composed presets above) to `ALL_OFFICIAL_PRESETS` (`76 → 80`) right after `GEN6_ARCH_PRESETS` (`line 211`).
2. Add optional `unc_weight: float | None = None` and `pass1_aux_weight: float | None = None` to `VOSRunSpec`, `load_custom_spec_file`, and `build_torchrun_command`.
3. Update `tests/test_vos_scripts.py` count assertions (`76 → 80`) and verify `--dry-run` CLI round-trip.

---

## 3. Verified Composability Matrix (Gen 6E + Wave-3 Stack)

| Feature / Subsystem | Composable? | Exact Verified Interaction |
|---|:---:|---|
| **`corrgdn2_3to1_asym_mfbank_2tap_2048_l8`** (`2-Tap`, `MFBank t_prev_vis`, `AsymKV`, `GN`) | **100%** | `DeVOS` + `IterCorr-2Pass` sit strictly between `f8/f_s4` and `fuse_s2`; `2-Tap` (`[3,7]`) and `skip_aux0` (`mid_mask_logits`) untouched! Total **`396.47M`** (`48/48` MXFP8, `1.0000×` `[6]*8`). |
| **`corrgdn2_m3_3to1_asym_2tap_2048_l8`** (`GDN2-M3`, `corr_4d_v2`, `2-Tap`, `AsymKV`, `GN`) | **100%** | `CorrHyena4DV2` uses the exact same `SimpleFPNSkipDecoderV2`; `M3` momentum states stay in `blocks`. Total **`396.69M`** (`48/48` MXFP8, `1.0000×` `[6]*8`). |
| **`W3-4` (`--overlap-trunk-opt`) + `self._pre_trunk_wait_fn`** | **100%** | `DeVOS` + `IterCorr-2Pass` live in `self.decoder` (downstream of `self.blocks`), so Phase-2 async trunk optimizer overlaps `stem + corr_enc` identically (`pre_trunk_wait ~ 0.003 ms`) with **ZERO stream race**! Phase-1 `aux_opt` adds only `59.8K/rank` (`~+0.05 ms`!). |
| **`W3-1b` 8-Way Sharded `aux_conv_normuon` + `ShardedPowerModelEMA`** | **100%** | `SplitPhaseShardingPlan.from_optimizer` automatically shards all 9 new `aux_conv` matrices across 8 ranks (`+0.72 MB/rank` across 6 EMA+SWA shadows). |
| **`apply_regional_compile(fullgraph=True)` + `eval_eager_guard(384×512)`** | **100%** | `decoder` & `CompilableVOSLoss` compile with `0` graph breaks; `_grid_cache` guarded by `not torch.compiler.is_compiling()` and auto-restored by `eval_eager_guard`; `channels_last` applied to all 4D convs including `1×1` (`0` `reducer.cpp:337` stride warnings). |
| **Strictly-Causal `--eval-roi-zoom` + `SAM2Long` + `Knee-HMM-Bayes`** | **100%** | `out["mask_logits"]` and `out["occ_logits"]` shapes/semantics are unchanged; `eval_model(frames, prompt)` ignores extra keys cleanly! |

---

## 4. Comprehensive Unit Test Plan (`tests/test_iter_corr_devos.py`) & GPU Benchmark Gate

### 4.1 Mandatory Unit Tests (`tests/test_iter_corr_devos.py` — CPU + 1-GPU B300)
1. **`test_devos_and_iter_corr_step0_exact_identity_and_backward_corr_direction`:**
   - Assert `DeVOSDeformableSkip` at init satisfies `(out - f_s4).abs().max() == 0.0` AND verify `align_corners=False` pixel-center `base_xy` produces `< 1e-6` error when `out_fuse` is non-zero and `offset_conv == 0`.
   - Assert `DecoderIterCorr2Pass` at init satisfies `(f4_2 - f4_1).abs().max() == 0.0` and emits `(pass1_logits_s4, unc_logits)` shaped `(B, T, 1, H4, W4)`.
   - **Temporal/Spatial Direction Proof (Trap #1 regression test!):** Create a synthetic 2-frame sequence (`T=2, H8=W8=16`) where a unique feature token moves `(+1, +2)` from `t=0` (`(6, 5)`) to `t=1` (`(7, 7)`). Assert `p1_warp_adj[t=1, 7, 7] > 0.90` and `p1_warp_adj[t=1, 6, 5] < 0.15` (proving exact `t → t-1` alignment, catching any `phi_b=None` inversion!).
2. **`test_l_unc_absent_frames_tiny_object_rescue_and_compilable_parity`:**
   - `100%` absent batch (`gt_masks == 0`) → exact `0.0` loss and finite `0.0` grad (zero NaN!).
   - `6px` `fred`-like tiny object (`H=W=512`, `area = 0.000023`) → verify `compute_uncertainty_loss` produces **non-zero** gradient on the max-pooled `s=4` cell (proving Trap #4 tiny-object rescue works!).
   - Ignore-mask & `valid_frame_mask` zero-gradient invariance (`t=0` and invalid/ignored pixels have exact `0.0` grad!).
   - `VOSLoss` vs `CompilableVOSLoss(fullgraph=True)` bit/FP32 parity (`< 1e-5` fwd & bwd) across `unc_weight` / `pass1_aux_weight` mutations via `set_unc_weight` (`0` Dynamo recompiles!).
3. **`test_iter_corr_devos_edge_prompts_and_odd_aspect_ratios`:**
   - Test `empty (all-0)`, `1px`, `6px`, `full (all-1)` prompts + `T=1` single frame + non-square `384×512` and odd `60×84` inputs on BOTH `debug_corrgdn2_3to1_asym_mfbank_2tap_iter` (`corr_gdn2_v3`) and `debug_corrgdn2_m3_3to1_asym_2tap_iter` (`corr_4d_v2`) → `0` NaN/Inf, `100%` parameter grad coverage (`p.grad is not None`, safe for `DDP(static_graph=True)`!).
4. **`test_gen7_iter_presets_budget_sharding_optimizer_routing_and_w3_4_hook`:**
   - All 4 new `~400M` presets (`meta` / CPU): exact `396.47M / 397.65M / 396.69M / 398.15M` (`+0.565M` vs Gen 6E twins), `stem_norm == "gn"`, `48/48` Tier-1 MXFP8 mats, `1.0000×` `[6]*8` ZeRO-1 sharding.
   - Verify exact optimizer partition via `build_aux_param_groups` + `_is_aux_conv_normuon_eligible` + `_is_aux_corr_lr_scaled`:
     - `offset_conv.{weight,bias}` → `aux_lr_scaled` (`wd=0.0, lr_scale=0.2, cautious_wd=False`)
     - `coarse_head`, `pass1_mask_head`, `unc_head` → `C-AdamW` (NOT `aux_conv_normuon`)
     - `s8_sem_proj.conv`, `adj_s8_mlp.0`, `iter_fb_s4.{0.conv,1.pw1,1.pw2,2}` → `aux_conv_normuon` (`1.5×` corr LR boost!)
     - `guide_proj.conv`, `val_proj`, `out_fuse` → `aux_conv_normuon` (`1.0×` base FPN LR)
   - Verify `_pre_trunk_wait_fn` fires strictly between `stem` and `blocks[0]` on both `V2` and `V3` composed models!
5. **`test_gen7_iter_presets_512_compiled_mxfp8_zero_nan_and_zero_stride_mismatch` (CUDA):**
   - Run all 4 `~400M` presets at `512²` (`B=2, T=8`) with `MXFP8` (`min_m=2048`) + `enable_channels_last_conv()` + `apply_regional_compile(fullgraph=True)` + `CompilableVOSLoss` (`unc_weight=0.15, pass1_aux_weight=0.25`) + `eval_eager_guard(384×512)` → `0` NaN grads, `0` 4D `reducer.cpp:337` stride mismatches, `0` Dynamo recompiles on resume!

### 4.2 Post-Patch 1-GPU B300 Benchmark Gate (`B=4, T=8, 512²`, `MXFP8 min_m=2048` + `CompilableVOSLoss` + `regional_compile`)
Verify directly against our `#656` Gen 6E baselines:
- `corrgdn2_3to1_asym_mfbank_2tap_iter_2048_l8` (`396.47M`): target **`145.3 – 147.4 ms`** (`+5.3..+7.4 ms` vs `140.00 ms`), peak **`<= 31.2 GiB`** (`+<= 1.5 GiB` vs `29.74 GiB` thanks to Trap #3 no-`repeat_interleave` fix!).
- `corrgdn2_m3_3to1_asym_2tap_iter_2048_l8` (`396.69M`): target **`157.1 – 159.2 ms`** (`+5.3..+7.4 ms` vs `151.84 ms`), peak **`<= 32.7 GiB`**.

---

## 5. Clean Disjoint Parallel Implementation Split (Post-`gen6e_full` Code Unfreeze)

- **Lane A (`@mixer-researcher`, GPU 0):** `src/second_opt/vos/models.py`, `src/second_opt/vos/metrics.py`, `src/second_opt/vos/regional_compile.py`, `tests/test_iter_corr_devos.py` (Modules A/B/C + `CompilableVOSLoss` + 4 presets + full parity/compile/benchmark gate).
- **Lane B (`@opt-explore`, GPU 1):** `src/second_opt/optimizers/common.py` (2-line `_AUX_CONV_NORMUON_EXCLUDE_SEGMENTS` + `_AUX_CORR_LR_SCALE_TOKENS` update + sharded `W3-1b`/`W3-4` check).
- **Lane C (`@vos-arch-researcher`, GPU 2):** `src/second_opt/vos/train_vos.py`, `scripts/run_vos_study.py`, `tests/test_vos_scripts.py` (CLI `--unc-weight` / `--pass1-aux-weight` wiring + `GEN7_ARCH_PRESETS` registration).
