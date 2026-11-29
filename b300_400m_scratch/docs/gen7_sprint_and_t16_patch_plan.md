# Gen 7 Wave A Line-by-Line Patch Plan: `SPRINT-VOS` + `Synthetic-T16` + `cudnn_fp8_sdpa` (No `RMSNorm2D`) + `hyena_wave3`

**Author:** `video-arch-scout`  
**Date:** 2026-11-29  
**Scope:** Board `#663` Item 2 — Exact, line-by-line integration blueprint against our live post-Gen-6E `src/second_opt/vos/` codebase for **Gen 7 Wave A**:
1. **Prompt-Protected `SPRINT-VOS`** (`2H:2G:4A` `champ1` & `2H:4G:2A` `3:1` `champ2`, **`20%` dense cooldown**, original **`GroupNorm`** intact) composed cleanly with **`CorrHyena4DV3` (`MFBank(t_prev_vis)` + `mid_vis_gate` + `2-Tap [3,7]`)**, **`GDN2-M3` (`use_m3=True`)**, **`DDP(static_graph=False)`**, and **`W3-4` (`--overlap-trunk-opt`)**;
2. **`Synthetic-T16` (`167c290`)** plugged cleanly into `train_vos.py` **Stage 4 (`512² T=16`)** with mandatory **`mbs=4`** MXFP8 alignment, **`seed + ctx.rank`** per-rank DDP RNG, **`occ_aug_prob=0.0`**, **`on_precision_switch()` (`G6`)** + `_drain_deferred_trunk` at `T=8 → 16`, and **`SelfCalibratingStepBudget` keyed by `(hw, T)`** (plus drop-in upgrade hook for `70/30` real `train_manifest_v7_t16_real.json` + `Synthetic-T16`);
3. **`cudnn_fp8_sdpa` (`A2b`, strictly WITHOUT `RMSNorm2D`!)** attached natively onto `FlashAttention3D._sdpa_override` + `_fa3d_sparse_post_qkv`, with exact **`AsymKV` (`L_q != L_kv`)** compatibility & `asym_kv_min_hw=24` (`df2661a`) guard;
4. **Stateless `hyena_wave3`** (`HyenaFFTConv2D v3` + `HyenaDWConv2D v3` ONLY — **skipping `FastVOSLossV2Wave3`** CUDAGraph loss!) dropped into `src/second_opt/vos/hyena_nd.py`.

**Hard Standing Invariants (Zero Exceptions):**
- **100% From-Scratch (`external/autolabel_video/AGENTS.md`):** ZERO SAM-2.1 weights/teachers, ZERO DINOv2/DINOv3, ZERO Ego4D / EPIC-KITCHENS / AVA / HACS / PVSG.
- **Permanently Banned:** `RMSNorm2D` in stem/decoder (`-3.28 pp` Pri HMM / `-3.19 pp` Cust Micro proven across `walnut` `g6d_7` and `gemini1` `arm5/arm8/arm9`; **ALWAYS keep original `GroupNorm`**) and `QuACK RMSNorm` (8+ min CuTeDSL val JIT hang).
- **Skip `TrunkCUDAGraph` (`S8-CG`) & `FastVOSLossV2Wave3` in Gen 7 Wave A:** Per [gen7_s8_sprint_yaad_audit.md](file:///home/catid/second/docs/gen7_s8_sprint_yaad_audit.md#L19-L64), `TrunkCUDAGraph` clones every block's parameter grads (`~3.2 GB/step`), breaks fine-grained DDP bucket overlap, balloons `peak_reserved` `+15.3 GiB`, and is `+2.7–3.3 ms` slower on `512²` (and `FastVOSLossV2Wave3` is `+0.61 ms` slower than Inductor `CompilableVOSLoss`). Revisit a zero-clone DDP-safe CG only if `SPRINT + T=16` shows host launch bubbles on x86_64 `walnut`.

**Cross-References:**
- [gen7_gemini1_wave2_w3b_digest.md](file:///home/catid/second/docs/gen7_gemini1_wave2_w3b_digest.md), [gen7_s8_sprint_yaad_audit.md](file:///home/catid/second/docs/gen7_s8_sprint_yaad_audit.md), [gen7_t16_real_and_synth_plan.md](file:///home/catid/second/docs/gen7_t16_real_and_synth_plan.md).
- Latest `gemini1` `7e3a934` (`CHAMPION_SHOWDOWN_S8_W2.md`) & `df2661a` (`AsymKV min_hw=24` guard): **`champ1_sprint_2h2g4a_cd20`** (`39.45%` Pri Raw, `40.15%` Pri HMM, `35.52%` Pri SA-V, `64.34%` Cust Micro) and **`champ2_sprint_2h4g2a_cd20`** (`3:1`: **`40.27%` Pri HMM**, **`63.95%` Cust Macro**, `#1 LVOS_v2 35.12%`, `#1 DAVIS17 48.63%`, `aot 46.31%` recovered!) prove **`SPRINT-VOS` with `20%` dense cooldown** is our highest-upside Wave-A architecture multiplier — AND avoids `AsymKV`'s `256² -> 8×8` small-object penalty!

---

## 0. Master Composition & Compatibility Matrix

| Feature Pair | Compatible? | Exact Mechanism / Rule in Gen 7 Wave A |
| :--- | :---: | :--- |
| **`SPRINT-VOS` + `CorrHyena4DV3` (`MFBank(t_prev_vis)` + `mid_vis_gate` + `2-Tap [3,7]`)** | **YES** *(needs V3 port)* | `sprint_vos.py` only patched `CorrHyena4DV2`. Port cleanly to **BOTH** `CorrHyena4DV2` and `CorrHyena4DV3` with mid-trunk `scatter_sparse_to_dense(use_mask_token=False)` at `mid_requery_idx=3` → `mid_corr_block` (`MFBank(t_prev_vis)`) → `_gather_spatial_only(delta_x)` back into `x_sub` + propagate `mid_vis_gate = mid_out["conf"]` into sparse `GDN2` blocks `4..6` + reuse `x_mid + delta_x` directly as `tap[3]` for `2-Tap`! |
| **`SPRINT-VOS` + `GDN2-M3` (`use_m3=True`)** | **YES** *(~55 LOC)* | Exploit the exact **uniform-chunk block-sum identity** (`N % K_t == 0` → `M_0 = 2`, `T_u = M_0 + T - 1`) to build `(G1, U1, G2, U2)` in BF16 and feed the **100% unmodified** `[B, T, H, D, D]` `GDN2-M3` Complex-RoPE + Rank-2 MIMO + Trapezoidal + `triton_gdn2_state_scan`! |
| **`SPRINT-VOS` + `AsymKV-FA3D`** | **MUTUALLY EXCLUSIVE on `t>0` K/V** | `SPRINT` drops `t>0` tokens to an irregular `K_t`-token subset that CANNOT be `2×2` grid-pooled. **Hard Rule:** `SPRINT` presets set `asym_kv_pool=False` (or `FA3D` ignores `asym_kv_pool` whenever `sprint_active=True`). During `SPRINT` `20%` dense cooldown, `FA3D` stays dense (`L_kv = L_q`) so there is ZERO topology mismatch with eval! |
| **`SPRINT-VOS` + `DDP(static_graph)`** | **MUST set `static_graph=False`** | At `80%` step (`sprint_active: True -> False`), blocks `[1..6]` switch sparse → dense autograd paths + `mask_token` switches to `0.0 * mask_token` touch. Auto-force `eff_static_graph = ... and (not use_sprint_vos)` at [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L3516)! |
| **`SPRINT-VOS` + `W3-4` (`--overlap-trunk-opt`)** | **YES** *(2-line guard)* | `select_sprint_tokens(cv_in, adj_aux_in, prompt_mask)` uses ONLY stem/aux tensors computed BEFORE `self._pre_trunk_wait_fn()`. `SprintDenseResidualFusion` has **0 Tier-1 matrix params** (`3` 1D `_no_weight_decay=True` vectors → Phase-1 `aux_opt`). Call `_drain_deferred_trunk(zero_matrix_grads=True)` right before `set_sprint_active(raw_model, False)` at `80%` step! |
| **`SPRINT-VOS` + `cudnn_fp8_sdpa`** | **YES (HUGE WIN!)** | SPRINT `FA3D` runs symmetric `L_q == L_kv == L_sub`: **`4,616` (`512² T=8`)** and **`8,712` (`512² T=16`)** — BOTH are already in `STATIC_TRAIN_LS` with `0` extra plan overhead! Wire `sdpa_override = getattr(mixer, "_sdpa_override", None)` into `_fa3d_sparse_post_qkv`! |
| **`AsymKV-FA3D` + `cudnn_fp8_sdpa`** | **CONDITIONAL (`L_kv` gated)** | cuDNN v9 FP8 SDPA natively supports `L_q != L_kv` in BOTH fwd & bwd! **Enable immediately** for `512² T=16 AsymKV` (`Lq=16392, Lkv=4872`, `~2×` TC win); **microbench gate** `512² T=8 AsymKV` (`Lq=8200, Lkv=2824`) vs BF16 cuDNN SDPA before enabling; keep `384² T=8` (`Lkv=1592`) and `256²` (`min_hw=24` dense `L=2056`) on BF16! |
| **`Synthetic-T16` + `SPRINT-VOS` + `AsymKV` + `MXFP8`** | **YES (`mbs=4` ONLY!)** | At `n_prefix=8`, `mbs=4` guarantees **`M % 32 == 0`** across ALL modes & horizons (`T=8/12/16`, Dense / `AsymKV` / `SPRINT`!). **`mbs=2` is FORBIDDEN** (`M % 32 == 16` breaks Blackwell MXFP8!). |
| **`hyena_wave3` + Everything Above** | **YES (100% lossless)** | Pure stateless Triton 3.9 drop-in inside `src/second_opt/vos/hyena_nd.py` (`HyenaFFTConv2D v3` + `HyenaDWConv2D v3`). Works on Dense, `AsymKV`, `SPRINT` (`blk0` & `blk7` are 100% dense `'H'`!), `T=8/12/16`, DDP, and `regional_compile`. |

---

## Part 1: Native `SPRINT-VOS` Composition Plan (`CorrHyena4DV3` + `GDN2-M3` + `DDP` + `W3-4`)

### 1.1 New Module: `src/second_opt/vos/sprint_vos.py` (~620 LOC, Clean Native Port)
Port the pure-Triton kernels and sparse-block primitives cleanly from [gb300_speedup_lab/compile_stem/sprint_vos.py](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/compile_stem/sprint_vos.py#L1-L1955) into **`src/second_opt/vos/sprint_vos.py`** — **WITHOUT** monkey-patching `CorrHyena4DV2.forward` or importing `gb300_speedup_lab`!

1. **Port verbatim (already verified `<0.3 ms`, zero `.item()`, zero Dynamo recompiles, exact Triton custom ops):**
   - `SprintConfig` (`keep_ratio=0.5`, `salient_frac=0.875`, `min_tokens_per_frame=16`, `require_even_grid=True`, `active=True`, `dense_init_gamma=0.05`).
   - `SprintDenseResidualFusion(d_model, eps=1e-6, init_gamma=0.05)` (`mask_token`, `dense_highway_norm`, `gamma_dense` — all 1D `_no_weight_decay=True`, **0 Tier-1 matrix params → exact `1.0000×` ZeRO-1 sharding parity!**).
   - Triton kernels & `torch.library.custom_op` wrappers:
     - `_sprint_gather_rows_fwd_op` / `_bwd_op` (`gather_sprint_tokens`, `_gather_spatial_only`)
     - `_sprint_scatter_rows_fwd_op` / `_bwd_op` (`scatter_sparse_to_dense`)
     - `apply_batched_norm_and_rope` (Triton + PyTorch fallback)
     - `_sprint_gdn2_batched_qkv_prep_fwd_op` / `_bwd_op` (uniform-chunk `T_u = M_0 + T - 1` batched RoPE + SiLU-L2 + `sqrt_pi` scaling)
     - `select_sprint_tokens(cv_in, adj_aux_in, prompt_mask, keep_ratio=0.5, salient_frac=0.875)` + `build_sprint_rev_idx(keep_idx_tail, N)` + `gather_sprint_rope(...)`.
   - Helper setters: `set_sprint_active(model: nn.Module, active: bool) -> bool` and `is_sprint_active(model: nn.Module) -> bool`.

2. **REQUIRED UPGRADE #1 — Wire `fp8_fused` + `_sdpa_override` into `sprint_vos.py` (Fixing 2 Gaps in `gb300_speedup_lab`):**
   - Replace `_get_p0k3_shared_qkv_fn()` ([sprint_vos.py:1375](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/compile_stem/sprint_vos.py#L1375)) with our native `from second_opt.vos.fp8_fused import can_use_fused_rmsnorm_qkv, fused_rmsnorm_shared_qkv_mxfp8` so sparse `G`/`A` blocks natively hit our `S4-S7` fused RMSNorm+MXFP8 QKV!
   - In **`_fa3d_sparse_post_qkv`** (porting [sprint_vos.py:1405-1477](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/compile_stem/sprint_vos.py#L1405-L1477)):
     - **Add native `_sdpa_override` dispatch** right before `F.scaled_dot_product_attention` (identical to [attention_3d.py:2896-2914](file:///home/catid/second/src/second_opt/vos/attention_3d.py#L2896-L2914)) AND use `mixer._run_out_proj(attn_out, B, L_sub)` ([attention_3d.py:2780](file:///home/catid/second/src/second_opt/vos/attention_3d.py#L2780)) instead of `.transpose(1,2).reshape(...) -> mixer.wo(...)`!
     - **Payoff:** Unlocks BOTH **zero-copy `BHLD -> BLC` MXFP8 `wo`** AND **`cudnn_fp8_sdpa` on SPRINT `512² T=8` (`L_sub=4,616`) & `512² T=16` (`L_sub=8,712`)** in 6 lines!

3. **REQUIRED UPGRADE #2 — Add `frame_vis: torch.Tensor | None` (`CorrHyena4DV3` `mid_vis_gate`) + Native `GDN2-M3` (`use_m3=True`) to `_gdn2_sparse_post_qkv` (~55 LOC!):**
   - **Signature extension** (porting [sprint_vos.py:1480](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/compile_stem/sprint_vos.py#L1480)):
     ```python
     def _gdn2_sparse_post_qkv(
         mixer: FrameChunkGatedDeltaNet2,
         x_flat: torch.Tensor, q_flat: torch.Tensor, k_flat: torch.Tensor, v_flat: torch.Tensor,
         *, B: int, T: int, N: int, K_t: int, R: int,
         cos_sub: torch.Tensor | None, sin_sub: torch.Tensor | None,
         frame_vis: torch.Tensor | None = None,
     ) -> torch.Tensor:
     ```
   - **`frame_vis` (`mid_vis_gate`) support (lines matching [gdn2.py:4453-4458](file:///home/catid/second/src/second_opt/vos/gdn2.py#L4453-L4458)):**
     - When `frame_vis is not None`, use `vis = frame_vis.float().reshape(B, T, 1, 1).clamp(0.0, 1.0)` (keeping `0.0 * mixer.vis_proj(x_pool).sum()` autograd touch ONLY when `mixer.training` so `DDP(find_unused_parameters=False)` NEVER reports `vis_proj` unused on blocks `4..6`! Verify against how `gdn2.py` already handles `vis_proj` — in `CorrHyena4DV3` blocks `4..6` always receive `mid_vis_gate` when `use_mf_bank=True`, or gate `vis_proj` blend identically to `gdn2.py:4453`!).
     - *Note:* Check `models.py`'s `VOSHybridBlock` `_gdn2_accepts_vis` wiring: `CorrHyena4DV3` only passes `vis_gate=mid_vis_gate` if `self.config.use_motion_gate` / `_gdn2_accepts_vis` is True (check `gdn2.py:4453` — if `vis_proj` is bypassed on every step for blocks `4..6`, DDP's `find_unused_parameters=False` would complain unless `vis_proj` is either blended or touched with `0.0` — check `_gdn2_accepts_vis` in `models.py` during implementation and match dense behavior identically in sparse mode!).
   - **EXACT `SPRINT + GDN2-M3` (`use_m3=True`) Recipe (`~45 LOC`, ZERO New Triton Kernels!):**
     - Why it works with **100% mathematical exactness**: Look at [gdn2.py:4501-4655](file:///home/catid/second/src/second_opt/vos/gdn2.py#L4501-L4655). Every `GDN2-M3` operator — **Complex Temporal RoPE** (`_rot_dd_bilin`, `_rot_dd_left`, `theta_proj`), **Rank-2 MIMO mix** (`mimo_mix_proj`, `mimo_v_scale`), **Exponential-Trapezoidal discretization** (`tau_proj`), and **`triton_gdn2_state_scan`** — operates **strictly on `[B, T, H, D, D]` per-frame summaries** (`G1, U1, G2, U2`), which are **100% independent of the number of spatial tokens per frame (`N` vs `K_t`)!**
     - Meanwhile, look at [sprint_vos.py:1565-1597](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/compile_stem/sprint_vos.py#L1565-L1597): whenever `N % K_t == 0` (`keep_ratio=0.5` → `M_0 = N // K_t = 2`, `T_u = M_0 + (T - 1)`), summing the first `M_0` uniform chunks of `K_t` tokens is an **exact linear-algebra identity** for `t=0`:
       $$G^{(r)}_0 = \sum_{m=0}^{M_0 - 1} \big(K^{(r)}_{w,0,m}\big)^\top K^{(r)}_{w,0,m}, \qquad U^{(r)}_0 = \sum_{m=0}^{M_0 - 1} \big(K^{(r)}_{w,0,m}\big)^\top V^{(r)}_{w,0,m}, \quad r \in \{1, 2\}.$$
     - **Step-by-step inside `_gdn2_sparse_post_qkv` when `mixer.use_m3` is True (`N % K_t == 0` fast path + general fallback):**
       1. Compute `sqrt_pi_u` (`[B, T_u, K_t, H]`) exactly as in [sprint_vos.py:1551-1575](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/compile_stem/sprint_vos.py#L1551-L1575).
       2. If `use_mimo2` (`mixer.m3_mimo_rank >= 2` and `mixer.mimo_proj is not None`): compute `sal2_all = mixer.mimo_proj(x_flat)` → `sqrt_pi2_0 = sqrt(softmax(sal2[:, R:R+N], dim=2))`, `sqrt_pi2_tail = sqrt(softmax(sal2[:, R+N:], dim=2))` → `sqrt_pi2_u = cat([sqrt_pi2_0.view(B, M_0, K_t, H), sqrt_pi2_tail], dim=1)`.
       3. Call `_sprint_gdn2_batched_qkv_prep_fwd_op(q_sp_raw, k_sp_raw, v_sp_raw, sqrt_pi_u, cos_u, sin_u, T_u, K_t, mixer.use_2d_rope)` → `(q_u, k_w1, v_w1, _, _)` and compute `G1_u = k_w1^T @ k_w1`, `U1_u = k_w1^T @ v_w1`.
       4. For `use_mimo2`: obtain `(k_w2, v_w2)` cleanly by calling `_sprint_gdn2_batched_qkv_prep_fwd_op(q_sp_raw, k_sp_raw, v_sp_raw, sqrt_pi2_u, cos_u, sin_u, T_u, K_t, mixer.use_2d_rope)` (or reusing un-weighted `k_u, v_u` via a 10-line `return_unweighted` / `sqrt_pi2_u` extension to avoid a 2nd RoPE read!), then `G2_u = k_w2^T @ k_w2`, `U2_u = k_w2^T @ v_w2`.
       5. Fold the first `M_0 = 2` chunks in **native BF16** (`G1 = cat([G1_u[:, :1] + G1_u[:, 1:2], G1_u[:, 2:]], dim=1)` — critical to keep Tensor-Core BF16 scan without FP32 `.sum()` promotion!) for `(G1, U1)` and `(G2, U2)`.
       6. Call a tiny shared helper `mixer._run_m3_temporal_scan(G1, U1, G2, U2, x_pool, a_t, sb_t, w_t, vis_f, eff_init)` extracted directly from [gdn2.py:4565-4640](file:///home/catid/second/src/second_opt/vos/gdn2.py#L4565-L4640) (100% shared between dense `GDN2-M3` and sparse `SPRINT+GDN2-M3`!) → returns `(S_all, S_final)`.
       7. Read out identically via `S_u = cat([S_all[:, :1].expand(B, M_0, H, D, D), S_all[:, 1:]], dim=1)` → `o_mem_u = q_u @ S_u` → `_gdn2_out_norm_skip_v1_fwd_op(...)` → `mixer.wo(o_flat)`!
     - **Verification Invariant:** When `keep_ratio` is temporarily set to `1.0` (`K_t = N`, `M_0 = 1`), sparse `GDN2-M3` MUST match dense `GDN2-M3` to **`< 1e-4` BF16 / `< 1e-6` FP32** in both forward outputs and all parameter gradients (`theta_proj`, `tau_proj`, `mimo_proj`, `mimo_mix_proj`, `mimo_v_scale`).

### 1.2 Exact Edits in `src/second_opt/vos/models.py` (~180 LOC across Config + `CorrHyena4DV2` + `CorrHyena4DV3` + Presets)

1. **`VOSModelConfig` (add 4 clean config fields, default disabled for 100% backward compatibility):**
   - `use_sprint_vos: bool = False`
   - `sprint_keep_ratio: float = 0.5`
   - `sprint_salient_frac: float = 0.875`
   - `sprint_dense_init_gamma: float = 0.05`
   - `asym_kv_min_hw: int = 24` *(also exposed here and forwarded to `FlashAttention3D(..., asym_kv_min_hw=config.asym_kv_min_hw)` — see Part 3.3!)*
   - **Hard `__post_init__` safety assertion:** If `use_sprint_vos and asym_kv_pool`: raise `ValueError("SPRINT-VOS and AsymKV-FA3D are mutually exclusive on t>0 K/V; set asym_kv_pool=False for SPRINT presets.")`.

2. **`CorrHyena4DV2.__init__` (~line 9495) & `CorrHyena4DV3.__init__` (~line 11950):**
   - When `config.use_sprint_vos`:
     ```python
     self._sprint_cfg = SprintConfig(
         keep_ratio=float(config.sprint_keep_ratio),
         salient_frac=float(config.sprint_salient_frac),
         dense_init_gamma=float(config.sprint_dense_init_gamma),
         active=True,
     )
     self.sprint_fusion: SprintDenseResidualFusion | None = SprintDenseResidualFusion(
         config.d_model, eps=config.rms_norm_eps, init_gamma=float(config.sprint_dense_init_gamma)
     )
     ```
   - Else `self._sprint_cfg = None; self.sprint_fusion = None`.
   - **Param-group routing:** Verify `build_vos_optimizer` / `split_param_groups` routes `sprint_fusion.{mask_token, dense_highway_norm.weight, gamma_dense}` to `aux_no_wd` (`_no_weight_decay=True`, `1D/4D/5D` with `numel <= 2048` → 0 Tier-1 matrix params, **`1.0000×` ZeRO-1 balance**!).

3. **`CorrHyena4DV3.forward` ([models.py:12185-12265](file:///home/catid/second/src/second_opt/vos/models.py#L12185-L12265)) — Exact SPRINT + `MFBank(t_prev_vis)` + `2-Tap [3,7]` + `W3-4` Wiring:**
   - **CRITICAL `W3-4` (`--overlap-trunk-opt`) Ordering:**
     - `stem`, `patch_embed`, `anchor_tok`, `corr_enc`, `anchor_cv_in`, `adj_corr_in`, `corr_to_trunk` ALL run **BEFORE** `if self._pre_trunk_wait_fn is not None: self._pre_trunk_wait_fn()` ([models.py:12213-12214](file:///home/catid/second/src/second_opt/vos/models.py#L12213-L12214)).
     - **Bonus Overlap Win:** Call `select_sprint_tokens(cv_in, adj_aux_in, prompt_mask, ...)` + `build_sprint_rev_idx(keep_idx_tail, N)` **BEFORE** `self._pre_trunk_wait_fn()`! Because token selection only reads `cv_in`, `adj_aux_in`, and `prompt_mask` (zero trunk weights!), its `~0.25 ms` topk/sort overlaps **100% for free** underneath deferred Phase-2 trunk optimizer AllGather!
   - **Dense path (`self.sprint_fusion is not None` and `not use_sprint`, i.e., `20%` dense cooldown & eval):**
     - Save `x_dense_highway = x_after_blk0` right after `idx == 0`.
     - At `idx == self.mid_requery_idx`: make `x` contiguous (`x_cat[:, R:].view(B, T, Hp, Wp, C_dim).contiguous()`), run `mid_out = self.mid_corr_block(x, prompt_mask, occ_stats_in=occ_stats_in, return_corr_aux=return_aux)`, update **BOTH** `x = x + mid_out["delta_x"]` AND `x_dense_highway = x_dense_highway + mid_out["delta_x"]`, and save `mid_vis_gate = mid_out["conf"]`, `mid_mask_logits = mid_out["mid_mask_logits"]`, `u_flow_s16 = mid_out["u_flow"]`, `occ_stats_mid = mid_out["occ_stats"]`.
     - Right before `idx == n_blocks - 1` (`blk7`): call `x = self.sprint_fusion.fuse_before_final_block(x, x_dense_highway, sparse_used=False)` (includes the `0.0 * mask_token` DDP unused-param guard during `training=True`!).
   - **Sparse path (`use_sprint == True`):**
     - **Block `0` (`'H'`):** Runs 100% dense → `x_dense_highway = x`.
     - **Gather:** `x_sub = gather_sprint_tokens(x, regs, keep_idx_tail)` (`[B, L_sub, D]`).
     - **Blocks `1 .. n_blocks - 2` (`blocks[1..6]`):**
       - Call `_run_sparse_block(blk, x_sub, T=T, N=N, K_t=K_t, R=R, cos_sub=cos_sub, sin_sub=sin_sub, v0=v0, need_v0=need_v0, use_ckpt=use_ckpt, vis_gate=(mid_vis_gate if pass_vis else None))`!
       - **At `idx == self.mid_requery_idx` (`idx=3` on `L=8`):**
         1. Scatter to dense **without** `mask_token`: `x_mid = self.sprint_fusion.scatter_sparse_to_dense(x_sub[:, R:], x_dense_highway, keep_idx_tail, rev_idx_tail=rev_idx_tail, use_mask_token=False)`.
         2. Run **`self.mid_corr_block(x_mid, prompt_mask, occ_stats_in=occ_stats_in, return_corr_aux=return_aux)`** (`AllPairsAnchorCostVolumeV2` + `AdjacentFrameCostVolume` + **`MFBank(t_prev_vis)`**!) — receives a clean contiguous dense `[B, T, Hp, Wp, 2048]` grid, matching dense cooldown/eval strides identically (`0` Dynamo recompiles!).
         3. Propagate `delta_x = mid_out["delta_x"]` to **BOTH** sparse kept tokens AND dense highway:
            ```python
            dx_kept = _gather_spatial_only(delta_x, keep_idx_tail)
            x_sub = torch.cat([x_sub[:, :R], x_sub[:, R:] + dx_kept], dim=1) if R > 0 else (x_sub + dx_kept)
            x_dense_highway = x_dense_highway + delta_x
            cached_dense_at_idx = x_mid + delta_x
            ```
         4. Save `u_flow_s16 = mid_out["u_flow"]`, `occ_stats_mid = mid_out["occ_stats"]`, `mid_mask_logits = mid_out["mid_mask_logits"]`, `mid_vis_gate = mid_out["conf"]`, and optional `corr_aux`.
       - **At `idx in tap_set` (`2-Tap` `tap_indices=[3, 7]`):**
         - If `cached_dense_at_idx is not None` (true at `idx == 3 == mid_requery_idx`!), append `cached_dense_at_idx` directly — **ZERO extra scatter kernel!**
         - Otherwise scatter `x_sub[:, R:]` onto `x_dense_highway` with `use_mask_token=False` and append.
     - **Final Block `n_blocks - 1` (`blk7`, `'H'`):**
       - Scatter `x_full = self.sprint_fusion.scatter_sparse_to_dense(x_sub[:, R:], x_dense_highway, keep_idx_tail, rev_idx_tail=rev_idx_tail, use_mask_token=True)`.
       - Fuse `x = self.sprint_fusion.fuse_before_final_block(x_full, x_dense_highway, sparse_used=True)`.
       - Run `blk7` 100% dense → append `self.norm_f(x)` as final tap → decoder runs 100% unmodified!
   - Mirror the same dense/sparse trunk structure in `CorrHyena4DV2.forward` ([models.py:9725-9795](file:///home/catid/second/src/second_opt/vos/models.py#L9725-L9795)) for `family="corr_4d_v2"` presets.

4. **Gen 7 Wave-A SPRINT Presets in `VOS_PRESETS` ([models.py:1980+](file:///home/catid/second/src/second_opt/vos/models.py#L1980)):**
   All `~396–398M` (`48/48` MXFP8, `1.0000×` ZeRO-1 sharding, `stem_norm="gn"`, `asym_kv_pool=False`, `use_sprint_vos=True`, `sprint_keep_ratio=0.5`, `sprint_salient_frac=0.875`):
   - **`corrgdn2_sprint_2h2g4a_mfbank_2tap_2048_l8`** (`family="corr_gdn2_v3"`, `layer_pattern=("H","G","A","A","G","A","A","H")`, `use_m3=False`, `use_mf_bank=True`, `two_tap_decoder=True`) — ports `champ1` (`#1 Raw 39.45% / #1 SA-V 35.52% / #1 Micro 64.34%`) + `MFBank(t_prev_vis)` + `2-Tap`!
   - **`corrgdn2_sprint_3to1_mfbank_2tap_2048_l8`** (`family="corr_gdn2_v3"`, `layer_pattern=("H","G","G","A","G","G","A","H")`, `use_m3=False`, `use_mf_bank=True`, `two_tap_decoder=True`) — ports `champ2` (`#1 HMM 40.27% / #1 Cust Macro 63.95% / #1 LVOS 35.12%`) + `MFBank(t_prev_vis)` + `2-Tap`!
   - **`corrgdn2_m3_sprint_3to1_mfbank_2tap_2048_l8`** (identical to above with `use_m3=True`) — pairs `SPRINT 3:1` + **`GDN2-M3`**!
   - Plus 2 tiny CPU/GPU smoke presets: `debug_corrgdn2_sprint_3to1_mfbank` & `debug_corrgdn2_m3_sprint_3to1_mfbank` (`d_model=128, n_layers=8, d_ff=256, head_dim=32`).
   - *Macro-order note:* Moving the second `'H'` block from `idx=4` to `idx=7` (`H-[G,G,A,G,G,A]-H` and `H-[G,A,A,G,A,A]-H`) gives **6 consecutive sparse blocks** with **ZERO interior dense detours** while preserving the exact `2H:4G:2A` / `2H:2G:4A` parameter & FLOP mix!

### 1.3 Exact Edits in `src/second_opt/vos/train_vos.py` for `SPRINT-VOS` + `DDP` + `W3-4`

1. **CLI Args (near `--fp8-cooldown-frac`):**
   - `--sprint-dense-cooldown-frac` (`float`, default `0.20` when `raw_model` has `sprint_fusion is not None`, else `0.0`) — **default `0.20`** directly encodes `7e3a934`'s proven `20%` dense cooldown fix (which recovered `custom:aot` `32.80% -> 46.31%` and pushed `Cust Macro` to `63.95%`!).
   - `--sprint-keep-ratio` (`float | None`, default `None` = use preset's `0.5`).
2. **MANDATORY `DDP(static_graph=False)` Auto-Guard at [train_vos.py:3516](file:///home/catid/second/src/second_opt/vos/train_vos.py#L3516):**
   ```python
   has_sprint_vos = bool(getattr(raw_model, "sprint_fusion", None) is not None)
   eff_static_graph = bool(args.static_graph) and (not will_use_no_sync) and (not has_sprint_vos)
   ```
   - Log explicitly on rank 0 when overridden: `[init] DDP static_graph forced False for SPRINT-VOS sparse->dense cooldown transition`.
   - **Why critical:** At `step >= round((1 - sprint_dense_cooldown_frac) * total_steps)`, `blocks[1..6]` switch from `_run_sparse_block` to dense `forward_flat_registers`, altering autograd op structure and `mask_token` graph participation. `DDP(static_graph=True)` caches the backward parameter-ready order on step 1 and crashes/hangs on topology change; `DDP(static_graph=False, find_unused_parameters=False)` is **100% safe** because `SprintDenseResidualFusion.fuse_before_final_block(..., sparse_used=False)` keeps `mask_token` in the backward graph via `0.0 * mask_token`!
3. **SPRINT → Dense Cooldown Switch Hook (right next to `fp8_cooldown` at [train_vos.py:4390-4410](file:///home/catid/second/src/second_opt/vos/train_vos.py#L4390-L4410)):**
   ```python
   sprint_cd_frac = float(getattr(args, "sprint_dense_cooldown_frac", 0.20) or 0.0)
   if has_sprint_vos and sprint_active and sprint_cd_frac > 0.0 and progress >= (1.0 - sprint_cd_frac):
       _drain_deferred_trunk(zero_matrix_grads=True)  # W3-4 safe barrier BEFORE topology switch!
       if pending:
           if use_cuda:
               torch.cuda.synchronize()
           _flush_pending(time.perf_counter() - seg_wall_start)
           seg_wall_start = time.perf_counter()
       set_sprint_active(raw_model, False)
       sprint_active = False
       is_stage_entry_step = True  # prevents W3-4 deferral & flags compile/mode-transition step in SelfCalib!
       if ctx.is_main:
           print(f"[sprint] step={step}/{total_steps} ({progress:.3f}) -> dense cooldown active", flush=True)
   ```
   - **W3-4 Trap Check:** Setting `is_stage_entry_step = True` ensures `should_flush = True` ([train_vos.py:4716](file:///home/catid/second/src/second_opt/vos/train_vos.py#L4716)), which forces `defer_this_step = False` on the exact sparse→dense transition step!
   - **SelfCalib Integration:** Account for the `20%` dense cooldown slowdown (`sprint_dense_slowdown ≈ 1.18×` at `512² T=8`, `1.24×` at `512² T=16`) inside `SelfCalibratingStepBudget` alongside `bf16_cooldown_slowdown` (see Part 2.4)!

---

## Part 2: `Synthetic-T16` (`167c290`) Stage-4 Integration (`512² T=16`)

### 2.1 New Module: `src/second_opt/vos/synthetic_t16.py` (~380 LOC, Clean Native Port)
Port the pure-GPU generator & sliding-window evaluation helpers cleanly from [gb300_frontier_archs/synthetic_t16/](file:///home/catid/second/.cache/video_model_repo/gb300_frontier_archs/synthetic_t16/) (`generator.py`, `curriculum.py`, `evaluator.py`) into **`src/second_opt/vos/synthetic_t16.py`** with 3 critical `walnut` 8-GPU DDP upgrades:

1. **Pure-GPU `<0.30 ms` Branchless Generator (`SyntheticT16Generator` + `SyntheticT16BatchAdapter`):**
   - Consumes `2` independent `T=8` GPU batches `(b_a, b_b)` from our existing `VOSGpuPrefetcher` (zero extra disk reads, zero memmap rebuild needed on Day 1!) and synthesizes a `T=16` `VOSBatch` (`frames [B,16,3,H,W]`, `prompt_mask [B,1,H,W]`, `target_masks [B,16,1,H,W]`, `valid [B,16]`, `pixel_valid [B,16,1,H,W]`, `occ_valid [B]`):
     - **Recommended Gen 7A Day-1 preset (`balanced_clean_cd`, calibrated by `8ee6d37` `yaad_arm3` `#666`):** `yaad_arm3` proved Stage-3 `Synthetic-T16` jumps **`+4.85 pp` `T=8 SA-V`, `+9.57 pp` `T=16 Occ@50`, `+5.74 pp` `T=16 HMM`, `+16.34 pp` `double_occ`**, with `-3.32 DAVIS / -2.67 Cust Macro` solely from running `80%` hard-synthetic all the way through final cooldown! **Fix:** Use **`45–50%` Clean-Long** + `25%` Double-Occlusion Reappear (`[vis 0..2 → gap1 3..5 → vis 6..7 → gap2 8..9 → drifted vis 10..15]`) + `15–20%` Ping-Pong Distractor Crossing + `10%` Cut-Reentry (and/or mix `50/50` clean-`T=8` during the final `10%` BF16 cooldown until `70/30` real `train_manifest_v7_t16_real.json` lands!). (`valid=1` on all synthetic gap frames so `occ_head` gets crisp true-occlusion supervision!)
   - **FIX #1 — Mandatory Per-Rank DDP RNG Seeding (`seed + ctx.rank`):**
     - Pass `generator = torch.Generator(device=device).manual_seed(int(args.seed) + 10007 * int(ctx.rank))` explicitly into `SyntheticT16Generator`! Never share identical rank-0 `seed` across all 8 ranks (which would synthesize correlated gap timings across ranks!).
   - **FIX #2 — Mandatory `mbs=4` MXFP8 Geometry Guard (`validate_mxfp8_geometry`):**
     - At `n_prefix=8` (`4` anchor + `4` registers), `M = mbs * (n_prefix + T * Hp * Wp)`:
       - `mbs = 4, T = 16, 512²`: Dense `M = 65,568 (% 32 == 0)`, `AsymKV M_kv = 19,488 (% 32 == 0)`, `SPRINT M_sub = 34,848 (% 32 == 0)` — **100% MXFP8 ALIGNED!**
       - `mbs = 2, T = 16, 512²`: Dense `M = 32,784 (% 32 == 16 != 0)` — **VIOLATES BLACKWELL MXFP8!**
     - Enforce `assert (mbs * (n_prefix + T * Hp * Wp)) % 32 == 0` at init whenever `fp8_enabled` and `T > 8`. On our `268.6 GiB` HBM3e B300s, **`mbs=4` @ `512² T=16`** uses only `~80–84 GiB` (`31%`) Dense / `~56–62 GiB` (`23%`) `AsymKV` / `~46–52 GiB` (`19%`) `SPRINT` — **ZERO `grad_checkpoint` and ZERO `mbs` reduction needed!**
   - **FIX #3 — Clean Hybrid Real + Synth Mix Hook (`train_manifest_v7_t16_real.json` Ready):**
     - `SyntheticT16BatchAdapter` accepts optional `real_t16_prefetcher: VOSGpuPrefetcher | None = None` + `real_t16_mix_prob: float = 0.0`:
       - **Gen 7 Wave A (Day 1, zero disk build):** `real_t16_mix_prob = 0.0` (`100%` GPU `Synthetic-T16`).
       - **Gen 7 Wave B (once [gen7_t16_real_and_synth_plan.md](file:///home/catid/second/docs/gen7_t16_real_and_synth_plan.md)'s `24,000`-clip `train_manifest_v7_t16_real.json` lands):** Flip `--t16-real-manifest ... --t16-real-mix-prob 0.70` → zero code change!

### 2.2 Backward-Compatible 3-Tuple `(hw, t_len, end_frac)` Stage Parser in `train_vos.py`
Upgrade `parse_prog_res_stages` ([train_vos.py:1014-1059](file:///home/catid/second/src/second_opt/vos/train_vos.py#L1014-L1059)) cleanly without breaking any existing 2-tuple CLI specs:
- **Accepted syntax:**
  - Legacy 2-field token `SIZE:FRAC` (e.g. `"256:0.15,384:0.30,512:0.55"`) → parsed as `(hw, default_t_len, cum_end_frac)` — **100% backward compatible** with all Gen 4–6E JSON specs!
  - New 3-field token `SIZE:T:FRAC` (e.g. **`"256:8:0.12,384:8:0.25,512:8:0.43,512:16:0.20"`** or **`"256:8:0.12,384:8:0.25,512:8:0.48,512:16:0.15"`**) → parsed as `[(256, 8, 0.12), (384, 8, 0.37), (512, 8, 0.80), (512, 16, 1.00)]`!
- Add CLI args in `train_vos.py`:
  - `--synthetic-t16-mode` (`str`, default `"balanced_eval_density"`, choices `{"default_r7", "balanced_eval_density", "hard_reappear"}`)
  - `--t16-occ-aug-prob` (`float`, default **`0.0`** — mandatory guard against double-stacking `T=8` `occ_aug_v2` on top of `Synthetic-T16`'s own gaps!)
  - `--t16-real-manifest` (`str`, default `""`) & `--t16-real-mix-prob` (`float`, default `0.0`).
  - `--eval-t16-synth` (`bool`, default `False`) — runs deterministic `Synthetic-T16` `reappear_J` / `reappear_first_frame_J` + anchor-pinned sliding-window eval on held-out `val_videos.json` clips right after standard Primary/Custom Dual-Val!

### 2.3 Exact Stage-4 (`T=8 → T=16`) Transition Sequence in `train_vos.py` ([lines 4440-4605](file:///home/catid/second/src/second_opt/vos/train_vos.py#L4440-L4605))
Replace `prev_target_hw != cur_target_hw` with **`(cur_target_hw, cur_target_t) != (prev_target_hw, prev_target_t)`** at [train_vos.py:4465](file:///home/catid/second/src/second_opt/vos/train_vos.py#L4465):
1. **Drain `W3-4` deferred trunk opt:** `_drain_deferred_trunk(zero_matrix_grads=True)` ([train_vos.py:4466](file:///home/catid/second/src/second_opt/vos/train_vos.py#L4466)).
2. **Flush pending timing queue:** `torch.cuda.synchronize()` + `_flush_pending(...)` + reset `seg_wall_start` so `T=16` cold-compile JIT spikes NEVER smear into `T=8` active compute!
3. **Flush Optimizer Curvature Factors (`G6` `on_precision_switch()`):**
   ```python
   if cur_target_t != prev_target_t:
       if hasattr(optimizer, "on_precision_switch") and callable(optimizer.on_precision_switch):
           optimizer.on_precision_switch()
   ```
   - **Why critical:** Doubling sequence length `T=8 -> 16` shifts Kronecker `L_k/R_k` activation statistics (`2×` tokens/batch) and Hyena temporal FFT spectrum (`FT=16 -> 32`); flushing `NorOKLS` / `Shampoo` curvature factors cleanly prevents step-1 overshoot at Stage-4 entry!
4. **Apply Stage Augmentation Guard (`occ_aug_prob = 0.0` at `T > 8`!):**
   - Update `_apply_stage_aug_guards(cur_target_hw, cur_target_t)` AND the `aug_cooldown_frac` loop ([train_vos.py:4478-4510](file:///home/catid/second/src/second_opt/vos/train_vos.py#L4478-L4510)):
     - Whenever **`cur_target_t > 8`**: force **`cur_occ_aug = float(args.t16_occ_aug_prob)` (`0.0` by default!)** so `prefetcher.set_aug_probs(occ_aug_prob=0.0, ...)` disables `T=8` `occ_aug_v2` BEFORE pulling the `2` source batches `(b_a, b_b)` that feed `SyntheticT16BatchAdapter`!
     - **CRITICAL TRAP AVOIDED:** Remember `prefetcher` holds `gpu_queue_depth = 3` prefetched batches! When entering Stage 4 (`T=16`), call `prefetcher.drain_and_reseed_aug()` (or discard 2–3 queued `occ_aug_v2`-corrupted `T=8` batches once — `<3 ms` one-time cost!) so the very first `Synthetic-T16` batches aren't double-occluded!
     - Also keep **`occ_pos_weight = 0.75–0.85`** (NEVER `0.50` from `run_t16_ablation.py`!).
5. **Batch Fetch at [train_vos.py:4585](file:///home/catid/second/src/second_opt/vos/train_vos.py#L4585):**
   - When `cur_target_t == base_t_len` (`8`): `batch = prefetcher.next_batch()` (100% unchanged).
   - When `cur_target_t == 16`: `batch = synth_t16_adapter.next_batch(prefetcher, target_hw=cur_target_hw)` (pulls 2 clean `T=8` GPU batches from `prefetcher`, resizes to `cur_target_hw` if needed, runs `<0.30 ms` branchless `SyntheticT16Generator` on GPU, returns standard `VOSBatch` with `T=16`!).
   - **Check `CompilableVOSLoss` & `HyenaND3D` at `T=16`:**
     - `HyenaND3D`: `T=16 -> FT=32 -> FT_pad=32` (exact power-of-2 SRAM kernel, `0` issues!).
     - `MFBank(t_prev_vis)` ([models.py:10856-10872](file:///home/catid/second/src/second_opt/vos/models.py#L10856-L10872)): `O(T * N^2)` linear in `T`; `lag.clamp_max(6.0)` bridges up to 6+ frame gaps cleanly at `T=16`!
     - `VOSHybridBlock` / `regional_compile`: expects 1 one-time compile entry for `(512, 16)` (clamped out of active compute by `SelfCalib` `entry_steps_per_stage=6`!), then **`0` steady recompiles**!
   - **SPRINT + `Synthetic-T16` Interaction:** If running **BOTH** `SPRINT` (`20%` dense cooldown) AND Stage-4 `Synthetic-T16` (`20%` final stage), note they **align cleanly at `progress = 0.80`**! Either:
     - **Config 7A-1 (Safe Dense-T16 Cooldown):** `SPRINT` turns dense at `0.80` simultaneously with `T=16` entry (single combined mode switch → dense `T=16` `512²` cooldown, `0` double switch!), OR
     - **Config 7A-2 (Ultra-Fast Sparse-T16):** `Stage 4 = 512:16:0.25` (`0.75..1.00`) while `sprint_dense_cooldown_frac = 0.12` (`0.88..1.00`) → first `13%` runs **`SPRINT T=16` (`-38 ms/step`, `1.245×` faster!)**, final `12%` runs dense `T=16`!

### 2.4 `SelfCalibratingStepBudget` Keyed by `(hw, T)` + Optional `Check 3` ([train_vos.py:1062-1228](file:///home/catid/second/src/second_opt/vos/train_vos.py#L1062-L1228))
Currently `SelfCalibratingStepBudget` keys `_stage_counts`, `_steady_ms_by_hw`, and `_step_records` strictly by `int` `hw`! Under a 4-stage schedule `(256,8) → (384,8) → (512,8) → (512,16)`, Stages 3 and 4 share `hw=512` and would **corrupt each other's median `steady_ms` and fail to exclude Stage-4 `T=16` compile spikes**!

**Exact Line-by-Line Fix (~45 LOC in [train_vos.py:1062-1228](file:///home/catid/second/src/second_opt/vos/train_vos.py#L1062-L1228) & [4526-4540](file:///home/catid/second/src/second_opt/vos/train_vos.py#L4526-L4540)):**
1. Change stage type from `list[tuple[int, float]]` to **`list[tuple[int, int, float]]`** (`(hw, t_len, cum_end_frac)`).
2. Key `_stage_counts`, `_steady_ms_by_key`, and `recent_step_ms_by_key` by **`tuple[int, int]` = `(hw, t_len)`** (or 3-tuple **`(hw, t_len, int(sprint_active))`** so SPRINT→Dense cooldown ALSO gets clean `entry_steps_per_stage=6` JIT exclusion and separate steady-ms accounting!).
3. Replace `_res_prior_ratio(hw_from, hw_to)` ([train_vos.py:1090](file:///home/catid/second/src/second_opt/vos/train_vos.py#L1090)) with **`_stage_prior_ratio(from_key, to_key, *, is_asym_kv=False, is_sprint=False)`**:
   - Spatial priors (verified `#621`): `(256, 384): 1.25`, `(384, 512): 1.42`, `(256, 512): 1.78`.
   - Temporal `T=8 → T=16` priors (verified 8× B300 & `RESULTS.md`):
     - Dense `3:1`: **`2.00×`** (Linear `T=12`: `1.50×`)
     - `AsymKV 3:1`: **`1.74×`** (`3.36×` SDPA cut at `T=16`!)
     - `SPRINT 3:1 / 2H:2G:4A`: **`1.62×`** sparse (`-38.4 ms/step`), **`2.00×`** dense cooldown!
   - Account for `sprint_dense_cooldown_frac` (`sprint_dense_slowdown = 1.18`) in `update_check1()` and `update_check2()` alongside `fp8_cooldown_frac` (`bf16_cooldown_slowdown = 1.045`).
4. **Add `update_check3()` (fires `10` steps after entering Stage 4 `(512, 16)` when `len(stages) >= 4` and `stages[-1][1] != stages[-2][1]`):**
   - Measures true empirical `ms_t16 = self.steady_ms_for_key((512, 16, ...))` right after the `entry_steps_per_stage=6` `T=16` compile steps finish, re-solves remaining steps `rem_steps = floor(t_rem / eff_s_t16)`, locks `final_total_steps = max(step, step + rem_steps)` via `dist.broadcast` from rank 0!
   - **Result:** Exact `600.0 s ± 1.5%` wall-clock accuracy even with a `2×` `T=8 → 16` jump AND zero risk of Stage-4 `T=16` overrunning the `600 s` budget!

---

## Part 3: `cudnn_fp8_sdpa` (`A2b`, WITHOUT `RMSNorm2D`!) + `AsymKV` (`L_q != L_kv`) Compatibility Plan

### 3.1 Exact Code Verification: Our Post-Gen-6E `FlashAttention3D` ALREADY Has Native `_sdpa_override`!
Look at [attention_3d.py:2829-2915](file:///home/catid/second/src/second_opt/vos/attention_3d.py#L2829-L2915):
- `FlashAttention3D._forward_from_qkv` **ALREADY** reads `sdpa_override = getattr(self, "_sdpa_override", None)` and `want_bhld = bool(getattr(self, "_prefer_bhld_prep", False))`, runs `vos_fa3d_qkv_prep_v1(..., out_bhld=want_bhld)` (natively supporting BOTH dense `L == L_kv` AND `AsymKV` `L != L_kv` with `kv_cos_sin`!), calls `sdpa_override(self, q_sdpa, k_sdpa, v_sdpa, attn_mask=..., is_causal=..., enable_gqa=...)`, and projects via zero-copy `self._run_out_proj(attn_out, B, L)`!
- **DO NOT port `patch_fa3d_fused_prep` or `FusedPrepFlashAttention3D` from `cudnn_fp8_sdpa_probe.py:1348`!** That subclass was written for an older pre-Gen-6E `FlashAttention3D` and would break our native `AsymKV` fused prep & `_run_out_proj`!
- **NEVER touch `RMSNorm2D` or stem/decoder norms!** `cudnn_fp8_sdpa` operates **100% inside `FlashAttention3D` SDPA** — zero interaction with `GroupNorm` in stem/decoder!

### 3.2 New Module: `src/second_opt/vos/cudnn_fp8_sdpa.py` (~650 LOC, Clean Native Port)
Port the pure `ctypes` cuDNN v9.26 (`libcudnn_graph.so.9`) FP8 E4M3 SDPA graph + 2-launch fused Triton quantizer from [gb300_speedup_lab/fp8_trunk/cudnn_fp8_sdpa_probe.py](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/fp8_trunk/cudnn_fp8_sdpa_probe.py#L1-L1380) cleanly into **`src/second_opt/vos/cudnn_fp8_sdpa.py`**:

1. **Zero Persistent VRAM & Exact Backward Parity (`bwd_err <= 2.3e-2`, verified `cudnn_fp8_sdpa_probe.py`):**
   - Uses dynamic per-tensor E4M3 quantization (`_fp8_qkv_absmax_u32_kernel` + `_fp8_qkv_scale_cast_kernel` — 2 launches total for Q+K+V, preserving BOTH `BHLD` and `BLHD_transposed` layouts!) and fused `dO -> FP8` + scale-invariant `[s_do, scale_dp, descale_dp]` in backward.
   - Workspace allocated lazily via PyTorch's caching allocator (`0 B` persistent VRAM!), plans cached by exact `(B, Hq, Hkv, Lq, Lkv, D, strides, dtype, is_causal)` under `_PLAN_LOCK`.
2. **EXACT `AsymKV` (`L_q != L_kv`) Compatibility Audit & Dispatch Table:**
   - **Graph-level compatibility — 100% VERIFIED:**
     - Forward graph allocates `Q [B, Hq, Lq, D]`, `K/V [B, Hkv, Lkv, D]`, `O [B, Hq, Lq, D]`, `Stats [B, Hq, Lq, 1]`.
     - Backward graph (`_get_or_build_bwd_plan`) allocates `dQ [B, Hq, Lq, D]` and `dK/dV [B, Hkv, Lkv, D]` independently with exact `N_q` vs `N_kv` strides in `_fp8_qkv_absmax_u32_kernel` ([cudnn_fp8_sdpa_probe.py:658-668](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/fp8_trunk/cudnn_fp8_sdpa_probe.py#L658-L668))!
     - `is_causal` is already `False` whenever `L != L_kv` ([attention_3d.py:2903](file:///home/catid/second/src/second_opt/vos/attention_3d.py#L2903)), matching cuDNN FP8 SDPA's non-causal bidirectional graph cleanly!
   - **Speed Crossover & Whitelist Rules (`STATIC_TRAIN_PAIRS` — keyed by `(Lq, Lkv)` instead of separate `L` sets!):**

| Training Configuration | `(L_q, L_kv)` (`n_prefix=8`) | cuDNN FP8 SDPA Eligible? | Expected Speed Delta (per `FA3D` layer, B300) | Exact Policy in `cudnn_fp8_sdpa.py` |
| :--- | :---: | :---: | :---: | :--- |
| **`512² T=16` Dense** | `(16392, 16392)` | **YES (HUGE)** | **`~1.8–2.1×` faster SDPA** (`~-10..16 ms` on `2–4A`!) | **ENABLE DEFAULT** |
| **`512² T=16` SPRINT (`50%`)** | `(8712, 8712)` | **YES (STRONG)** | **`~1.6–1.8×` faster SDPA** (`~-4..8 ms` on `2–4A`!) | **ENABLE DEFAULT** |
| **`512² T=16` AsymKV (`2×2`)** | `(16392, 4872)` | **YES (VERIFIED)** | **`~1.5–1.7×` faster SDPA** (`STATIC_ASYM_KV_LS={4872}`) | **ENABLE DEFAULT** |
| **`512² T=8` Dense** | `(8200, 8200)` | **YES (VERIFIED)** | **`~1.5–1.7×` faster SDPA** (`~-2.5..5 ms` on `2–4A`!) | **ENABLE DEFAULT** |
| **`512² T=8` SPRINT (`50%`)** | `(4616, 4616)` | **YES (VERIFIED)** | **`~1.2–1.3×` faster SDPA** (`STATIC_TRAIN_LS={4616}`) | **ENABLE DEFAULT** |
| **`512² T=8` AsymKV (`2×2`)** | `(8200, 2824)` | **MICROBENCH GATE!** | Quantization overhead (`~0.14 ms`) vs short `Lkv=2824` BF16 SDPA | **Gate on B300 1-GPU microbench** (`--fp8-sdpa-allow-asym-t8`, default `False` until proven `>0.2 ms` faster!) |
| **`384² T=8` Dense** | `(4616, 4616)` | **YES (VERIFIED)** | Marginal-to-positive (`~1.15–1.25×` SDPA) | **ENABLE DEFAULT** |
| **`384² T=8` AsymKV / SPRINT** | `(4616, 1592)` / `(2600, 2600)` | **NO (BF16 faster)** | Quant overhead exceeds tiny `Lkv` BF16 SDPA | **FALLBACK TO BF16 SDPA** |
| **`256² T=8` (any)** | `(2056, 2056)` / `(1160, 1160)` | **NO (BF16 faster)** | Quant overhead exceeds tiny `L` BF16 SDPA | **FALLBACK TO BF16 SDPA** |
| **Eval / Variable Aspect / BF16 Cooldown** | Any | **NO (auto-disabled)** | Zero variable-shape cuDNN plan churn & pure BF16 cooldown! | **FALLBACK TO BF16 SDPA** |

   - **Exact Eligibility Guard inside `_fa3d_cudnn_fp8_sdpa_dispatch(mod, q, k, v, attn_mask, is_causal, enable_gqa)`:**
     ```python
     # 1. Auto-disable during eval, inference, attn_mask != None, or BF16 cooldown (set_fp8_enabled(False)!)
     wo = getattr(mod, "wo", None)
     if (
         not mod.training
         or not getattr(mod, "_cudnn_fp8_sdpa_enabled", False)
         or (isinstance(wo, FP8Linear) and not wo.fp8_enabled)
         or attn_mask is not None
         or is_causal
         or not q.is_cuda
         or q.dtype not in (torch.bfloat16, torch.float16)
         or q.shape[-1] != 128
     ):
         return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal, enable_gqa=enable_gqa)
     Lq, Lkv = int(q.shape[2]), int(k.shape[2])
     if (Lq, Lkv) not in allowed_pairs:  # e.g. {(4616,4616),(8200,8200),(8712,8712),(16392,16392),(16392,4872)}
         return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal, enable_gqa=enable_gqa)
     return cudnn_fp8_sdpa_fn(q, k, v, enable_gqa=enable_gqa)
     ```
   - **Zero-Subclass Native Attachment Function (`enable_cudnn_fp8_sdpa(model, enabled=True, allow_asym_t8=False)`):**
     - Iterates `for mod in model.modules(): if isinstance(mod, FlashAttention3D):`
     - Sets `mod._sdpa_override = _fa3d_cudnn_fp8_sdpa_dispatch` (when `enabled`) and `mod._prefer_bhld_prep = True` (so `vos_fa3d_qkv_prep_v1` writes direct `BHLD` contiguous tensors, saving 3 transposes!) and `mod._cudnn_fp8_sdpa_enabled = True`.
     - **CRITICAL `torch.compile` Guard:** Wrap `cudnn_fp8_sdpa_fn` in a `@torch.library.custom_op("second_opt::cudnn_fp8_sdpa_fwd", mutates_args=())` + `register_fake` + `register_autograd` (NOT bare `autograd.Function`, or decorate with `@torch._dynamo.disable` if eager-outside-Inductor is cleaner — `custom_op` is strictly better because it keeps `regional_compile` on `VOSHybridBlock` graph-break-free with **0 Dynamo recompiles**!).
     - **BF16 Cooldown Auto-Disable:** Because `_fa3d_cudnn_fp8_sdpa_dispatch` inspects `isinstance(wo, FP8Linear) and not wo.fp8_enabled`, calling our existing `set_fp8_enabled(raw_model, False)` at [train_vos.py:4401](file:///home/catid/second/src/second_opt/vos/train_vos.py#L4401) **automatically disables FP8 SDPA on the exact same step as MXFP8 GEMMs** — zero stale FP8 SDPA during BF16 cooldown!

### 3.3 Mandatory Bonus Guard from `df2661a`: `asym_kv_min_hw = 24` in `attention_3d.py` & `fp8_fused.py` (~12 LOC!)
Audit finding verified directly against live [attention_3d.py:2995-3000](file:///home/catid/second/src/second_opt/vos/attention_3d.py#L2995-L3000):
- Our current `FlashAttention3D.forward` pools `2×2` K/V on `t>0` at **ALL** resolutions whenever `asym_kv_pool=True` — including Stage-1 `256²` (`16×16 → 8×8`), which `df2661a` / `arm10` proved drops `SA-V` by **`-4.0 pp`** due to `32×`-stride tiny-object collapse!
- **Exact 3-spot fix:**
  1. `FlashAttention3D.__init__`: add `asym_kv_min_hw: int = 24` (`self.asym_kv_min_hw = int(asym_kv_min_hw)`).
  2. [attention_3d.py:2995-3000](file:///home/catid/second/src/second_opt/vos/attention_3d.py#L2995-L3000): add `and min(thw[1], thw[2]) >= self.asym_kv_min_hw`.
  3. `fp8_fused.can_use_fused_rmsnorm_asym_qkv(..., thw, ...)`: check `min(thw[1], thw[2]) >= int(getattr(mixer, "asym_kv_min_hw", 0))` (so `256²` `16×16` cleanly falls into the dense `can_use_fused_rmsnorm_qkv` path with **0.0 diff vs dense `FA3D`** and **exact `ResFormer v0_resid` shape parity**!).

---

## Part 4: Stateless `hyena_wave3` Integration (`src/second_opt/vos/hyena_nd.py`)

Per [gen7_s8_sprint_yaad_audit.md §2.3](file:///home/catid/second/docs/gen7_s8_sprint_yaad_audit.md#L60-L65), we port **ONLY the stateless Triton 3.9 Hyena kernels** from [gb300_speedup_lab/loss_corr/hyena_loss_wave3.py](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/loss_corr/hyena_loss_wave3.py#L1-L1286) (`-0.98 ms/step` at `512² T=8`, **`-1.4 GiB`** HBM at `T=8` / **`-2.8 GiB`** at `T=16`, real `train_v4` parity `Δ = 0.00013`) and **explicitly SKIP `FastVOSLossV2Wave3`** (`lines 1290–2760`, which is `+0.61 ms` slower than our Inductor `CompilableVOSLoss`!).

### 4.1 Exact Drop-In Locations in `src/second_opt/vos/hyena_nd.py`
Notice [hyena_nd.py:5912](file:///home/catid/second/src/second_opt/vos/hyena_nd.py#L5912) **ALREADY** calls `hyena_fused_dw1d_t_inner_gate` (`M3`). Only **2 kernel pairs** need upgrading inside `src/second_opt/vos/hyena_nd.py` (~420 LOC, gated behind `use_hyena_wave3: bool = True` / env `SECOND_HYENA_WAVE3=1` for instant A/B bisect):

1. **`HyenaFFTConv2D v3` (Zero-HBM-Spectra Register-Resident `rfft2 → cmul → irfft2`, `num_warps=2`):**
   - **Target callsites:** [`_hyena_fftconv2d_v2_fwd_op` (`hyena_nd.py:3237`)](file:///home/catid/second/src/second_opt/vos/hyena_nd.py#L3237) and [`_hyena_fftconv2d_v2_bwd_op` (`hyena_nd.py:3428`)](file:///home/catid/second/src/second_opt/vos/hyena_nd.py#L3428).
   - **What changes:** Instead of materializing `[B*T, C, FH, FW//2+1]` complex spectra (`x_f_re/im`, `k_f_re/im`) to HBM (`-4.3 GiB/layer` traffic, `-1.4 GiB` peak VRAM @ `T=8`, **`-2.8 GiB` @ `T=16`**!), port `_hyena_fftconv2d_v3_fwd_kernel` and `_hyena_fftconv2d_v3_bwd_dx_dk_kernel` (covering BOTH `nyq64` (`FH=FW=64`, `512²` `32×32` padded!) AND `FH, FW <= 32` (`256²` `16×16` & `384²` `24×24`)!) directly inside `_hyena_fftconv2d_v2_fwd_op` / `_bwd_op` when `FH in (16, 32, 64) and FW in (16, 32, 64)`!
   - **Backward safety:** Keep the exact existing `v2` path as automatic fallback for non-power-of-2 / odd-aspect validation grids (`FH > 64` or `FW > 64`), guaranteeing `0` variable-aspect regressions!
2. **`HyenaDWConv2D v3` (2-Accumulator Fused `dwconv2d` QKV Backward: `3` vs `6` Launches):**
   - **Target callsites:** [`_hyena_dwconv2d_qkv_fwd_op` (`hyena_nd.py:4027`)](file:///home/catid/second/src/second_opt/vos/hyena_nd.py#L4027) and [`_hyena_dwconv2d_qkv_bwd_op` (`hyena_nd.py:4052`)](file:///home/catid/second/src/second_opt/vos/hyena_nd.py#L4052) (invoked directly by `HyenaND3D._forward_from_qkv` at [hyena_nd.py:5906, 5910](file:///home/catid/second/src/second_opt/vos/hyena_nd.py#L5906-L5910)!).
   - **What changes:** Port the 2-accumulator fused QKV spatial `3×3` depthwise backward kernel (`grid` fuses `dx` + partial `dw` across `Q, K, V` in `3` launches instead of `6`), keeping identical `torch.library.custom_op` signatures and `register_fake` shapes so `regional_compile` sees **zero graph changes**!

---

## Part 5: Disjoint File Ownership, Implementation Order, Unit-Test Matrix & 8-GPU Gate

### 5.1 Clean Disjoint Ownership (Post-Gen-6E Code Freeze Lift)

| Work Package | Owned Files (Strictly Disjoint!) | Est. LOC | Dependencies |
| :--- | :--- | :---: | :--- |
| **WP-1: `hyena_wave3` + `cudnn_fp8_sdpa` + `asym_kv_min_hw=24`** | `src/second_opt/vos/hyena_nd.py`, `src/second_opt/vos/cudnn_fp8_sdpa.py` *(new)*, `src/second_opt/vos/attention_3d.py`, `src/second_opt/vos/fp8_fused.py`, `tests/test_gen7_kernels_wave_a.py` *(new)* | `~1,090` | None (can build & unit-test first!) |
| **WP-2: Native `SPRINT-VOS` + `GDN2-M3` + `CorrHyena4DV3`** | `src/second_opt/vos/sprint_vos.py` *(new)*, `src/second_opt/vos/gdn2.py` *(extract `_run_m3_temporal_scan`)*, `src/second_opt/vos/models.py`, `tests/test_sprint_vos_native.py` *(new)* | `~850` | WP-1 (`_sdpa_override` & `asym_kv_min_hw` field) |
| **WP-3: `Synthetic-T16` + 4-Stage `SelfCalib` + `train_vos.py` Wiring** | `src/second_opt/vos/synthetic_t16.py` *(new)*, `src/second_opt/vos/train_vos.py`, `scripts/run_vos_study.py`, `tests/test_synthetic_t16_curriculum.py` *(new)* | `~550` | WP-1 & WP-2 (`set_sprint_active`, `enable_cudnn_fp8_sdpa`) |

### 5.2 Mandatory Unit-Test Matrix (CPU + 1× B300 GPU Parity Before Any 8-GPU Run)
1. **`tests/test_gen7_kernels_wave_a.py`:**
   - `hyena_wave3` fwd + bwd parity vs PyTorch & `v2` at `256²/384²/512²` (`T=8` & `T=16`), max abs diff `< 1e-3` BF16 / `< 1e-5` FP32; odd aspect `(27, 45)` fallback check.
   - `cudnn_fp8_sdpa` fwd + bwd parity on dense `(4616,4616)`, `(8200,8200)`, `(16392,16392)` AND `AsymKV (16392,4872)`; assert `0 B` persistent VRAM; assert auto-disable on `eval()`, `set_fp8_enabled(False)`, and odd aspect; 1-GPU B300 microbench for `AsymKV (8200,2824)` vs BF16 cuDNN SDPA!
   - `asym_kv_min_hw=24`: assert `0.0` diff vs dense at `16×16` & `15×27`, `0.0` diff vs `AsymKV` at `24×24` & `32×32`, both eager and `fused_rmsnorm_asym_kv_qkv_mxfp8` + `ResFormer v0_resid`.
2. **`tests/test_sprint_vos_native.py`:**
   - Exact param audit (`396–398M`, `48/48` MXFP8, `0` `RMSNorm2D`, `1.0000×` ZeRO-1 sharding) for ALL 3 SPRINT presets (`2H:2G:4A`, `3:1`, `3:1 + GDN2-M3`).
   - Sparse → Dense cooldown autograd check (`set_sprint_active(True)` step 1 → `set_sprint_active(False)` step 2): assert **100% of `requires_grad` params receive non-`None` finite grads** on BOTH steps (proving `DDP(find_unused_parameters=False, static_graph=False)` safety!).
   - **`SPRINT + GDN2-M3` exact identity test:** `keep_ratio=1.0` matches dense `GDN2-M3` (`< 1e-4` BF16) on fwd & all M3 grads (`theta_proj`, `tau_proj`, `mimo_proj`, `mimo_mix_proj`, `mimo_v_scale`).
   - **`SPRINT + CorrHyena4DV3` (`MFBank(t_prev_vis)` + `2-Tap`) + `W3-4` hook check:** assert `_pre_trunk_wait_fn` fires AFTER `select_sprint_tokens` and BEFORE `blocks[0]`, and `0` Dynamo recompiles across `sparse 256/384/512 → dense cooldown → BF16 cooldown → odd-aspect eval`!
3. **`tests/test_synthetic_t16_curriculum.py`:**
   - `parse_prog_res_stages` backward compat (`256:0.15,384:0.30,512:0.55`) AND 4-stage `T=16` (`256:8:0.12,384:8:0.25,512:8:0.43,512:16:0.20`).
   - `SelfCalibratingStepBudget` `(hw, T, sprint)` keying: verify `Check 1`, `Check 2`, and `Check 3` isolate `T=16` entry compile spikes and predict `600.0 s` within `±1.5%`.
   - `validate_mxfp8_geometry`: assert `mbs=4, T=16` passes and `mbs=2, T=16` raises `ValueError`.
   - Per-rank DDP RNG check: assert `rank=0` and `rank=1` generate distinct `Synthetic-T16` gap masks with identical `args.seed`.

### 5.3 Mandatory 8-GPU DDP Gate (12-Step Gate Before Gen 7A `120 s` Screen)
Run a 20-step 8× B300 DDP smoke (`torchrun --nproc_per_node=8`) with:
- Preset: `corrgdn2_m3_sprint_3to1_mfbank_2tap_2048_l8` + `--overlap-trunk-opt` (`W3-4`) + `--cudnn-fp8-sdpa` + `hyena_wave3`
- Compressed 4-stage schedule hitting ALL transitions inside 20 steps: `256:8` (steps 1–4) → `384:8` (steps 5–8) → `512:8` (steps 9–12) → **`512:16` `Synthetic-T16` (`occ_aug_prob=0.0`, `on_precision_switch()`)** (steps 13–16, SPRINT active) → **SPRINT Dense Cooldown** (steps 17–18, `DDP(static_graph=False)`) → **BF16 Cooldown** (steps 19–20, `set_fp8_enabled(False)` auto-disables MXFP8 + `cudnn_fp8_sdpa`) → **Variable-Aspect Eval**!
- **Pass Criteria:** `0` NCCL hangs/unused-param errors, `all_finite=True`, `0` steady Dynamo recompiles after stage entry, `peak_vram < 95 GiB`, exact `0.0` EMA restore diff, and clean `ms/step` printout across all 4 stages (`256/384/512 T=8` + `512 T=16`).
