# Gen 8B Native Drop-In Audit & Execution Plan: `S14` (`L2` Cross-Block Deferred Residual + `Q1` Interior `NVFP4` Shared-QKV/O) Alongside `W8 + S12 + S13`

**Author:** `mixer-researcher`  
**Audit Date:** `2026-11-29` (CPU-only, read-only audit during active `gen8a_screen` code freeze)  
**Target Codebase:** `/home/catid/second` (`8× NVIDIA B300 SXM6 AC sm_103`, `Python 3.13.15`, `PyTorch 2.15.0+cu132`, `CUDA 13.2`, `cuDNN 92600`, `Triton 3.9.0`, live Gen 8A synced at `eda7b58`)  
**Audited Lab Commits (`gb300_speedup_lab` & `gb300_frontier_archs`):**
- **`2e2a2fc`** — [`nvfp4_shared_qkv_crossblock.py`](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/fp8_trunk/nvfp4_shared_qkv_crossblock.py) (`7,217` LOC, `59/59` GB300 pytest, `13/13` kernels `0` spills & `SMEM <= 41 KB`, `[audit-pass]`)
- **`2be8f51`** — Track 2 Wave 8C Dual-Val + `T=16` Gate (`q1_arm1/2`, `[audit-pass]`): **ALL-TIME 5/5 `T=8` GRAND SLAM (`42.24%` Pri HMM `+1.64 pp`, `41.30%` Raw `+1.82 pp`, `65.87%` Cust Micro) + FIRST `45%+` `T=16` HMM (`45.005%`, `+1.00 pp`, `#1` Cust Macro `64.96%`, `-43.2 ms @ T=16`)**!
- **Companion Spec:** [`docs/gen8b_s12_s13_wave8_dropin_plan.md`](file:///home/catid/second/docs/gen8b_s12_s13_wave8_dropin_plan.md) (`#765`, `Wave 8 PS4x + S12 Hyena Q3 + S13 MFBank/Corr Q2`)

---

## 1. Executive Verdict & Combined Gen 8B `8× B300` Projections

### Verdict: **APPROVE `S14` (`L2 + Q1`) FOR GEN 8B PRODUCTION DROP-IN — AFTER FIXING 5 P0 & 5 P1 PORTING DEFECTS (AND PRUNING `~1,400` LOC OF DEAD NON-S11/S12 CODE!)**

`S14` (`2e2a2fc` + `2be8f51`) is both the **accuracy breakthrough (`+1.64 pp` Pri HMM / `+1.00 pp` `T=16` HMM)** AND the **exact missing speed piece** that stacks with `Wave 8 + S12 + S13` (`#765`) to push live 8-GPU non-CG `512²` step times from **`110.0 ms` -> `~101.8 – 103.5 ms`** (breaking `~102 ms` non-CG with `17/17` original `nn.GroupNorm` and `0` CUDA graphs!).

Crucially, `S14` gains **MORE** on `walnut`'s DDP-native non-CG trunk than on `gemini1`'s `S14-CG` (`-2.08 ms @ 512²`): per-block `TrunkCUDAGraph` forces `defer_output_residual=False`, whereas `walnut` activates **100% of `L2`'s cross-block deferred residuals** (`9` `134 MB` round-trips deleted on `L=8` = `2.41 GB/step` HBM deleted; `13` on `L=12`!).

### Critical Discovery: `~1,400` LOC Pruning + Exact Parity with `q1_arm1/2`!
In `gb300_speedup_lab`, `nvfp4_shared_qkv_crossblock.py` (`7,217` LOC) carries legacy fallbacks for stock non-S11 `gdn2.py` and non-S12 `hyena_nd.py` (`_Wave7GDN2CoreWoFusedFn`, `_wave7_gdn2_out_norm_skip_*`, `_Wave7HyenaOuterGateWo*`, `~1,400` LOC). On live `walnut`:
- `S11` (`gdn2_core_wave6`) is **ALREADY NATIVE** in [`gdn2.py`](file:///home/catid/second/src/second_opt/vos/gdn2.py).
- `S12` (`hyena_q3_wave7`) lands alongside `S14` in [`hyena_nd.py`](file:///home/catid/second/src/second_opt/vos/hyena_nd.py).
- Both `S14-CG+ult3-W6+Q1` (`128.39 ms`) and `q1_arm1/2` (`42.24% / 45.005%`) **already ran the exact `S11/S12 + nvfp4_linear_wave7(wo)` path** (`L5763`, `L5926`)!
- Therefore, our native `walnut` port drops all `~1,400` LOC of dead non-S11/non-S12 fallbacks AND all `~600` LOC of `__class__` / `types.MethodType` lab-stacking glue, shrinking `S14` to **`~2,200` clean native LOC** in a dedicated new module [`src/second_opt/vos/nvfp4_qkv.py`](file:///home/catid/second/src/second_opt/vos/nvfp4_qkv.py) while achieving **100% bit-exact parity** with the `5/5` Grand Slam `q1_arm1/2` stack!

### Non-Double-Counted Live `8× B300` Non-CG DDP Projections (`512² mbs=4`, Full Gen 8B Stack)

| Gen 8A/8B Architecture | Live `#760` (`512² T=8`) | `W8 + S12 + S13` (`#765`) | **`S14` (`L2` Non-CG + `Q1`) Net-New** | **Projected Full Gen 8B (`512² T=8`)** | **Projected Peak VRAM** | **`T=16` Total Net-New (`W8+S12+S13+S14`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`g8a_0`** (`2H:2G:4A + PS4x`, `6` Q1 blks, `18` mats) | `~110.0 ms` (`34.60 GB`) | `-3.4 to -4.5 ms` (`-1.5 GiB`) | **`-2.8 to -3.6 ms` (`-0.6 GiB`)** | **`~101.9 – 103.8 ms`** (`-6.2 to -8.1 ms`) | **`~32.5 GB`** (`-2.1 GiB`) | **`-13.7 to -17.4 ms` / `-4.7 GiB`** |
| **`g8a_5`** (`2H:0G:6A`, `6` Q1 blks, `14` mats) | `~109.8 ms` (`34.23 GB`) | `-3.4 to -4.5 ms` (`-1.5 GiB`) | **`-2.8 to -3.6 ms` (`-0.6 GiB`)** | **`~101.7 – 103.6 ms`** (`-6.2 to -8.1 ms`) | **`~32.1 GB`** (`-2.1 GiB`) | **`-13.7 to -17.4 ms` / `-4.7 GiB`** |
| **`g8a_3`** (`PtrBank + L_dist`, `6` Q1 blks, `18` mats) | `~110.5 ms` (`34.10 GB`) | `-3.3 to -4.4 ms` (`-1.4 GiB`) | **`-2.8 to -3.6 ms` (`-0.6 GiB`)** | **`~102.5 – 104.4 ms`** (`-6.1 to -8.0 ms`) | **`~32.1 GB`** (`-2.0 GiB`) | **`-13.5 to -17.1 ms` / `-4.6 GiB`** |
| **`g8a_4`** (`PS4x + IC2-DeVOS`, `6` Q1 blks, `18` mats) | `~123.1 ms` (`36.26 GB`) | `-3.4 to -4.5 ms` (`-1.5 GiB`) | **`-2.8 to -3.6 ms` (`-0.6 GiB`)** | **`~115.0 – 116.9 ms`** (`-6.2 to -8.1 ms`) | **`~34.2 GB`** (`-2.1 GiB`) | **`-13.7 to -17.4 ms` / `-4.7 GiB`** |
| **`g8a_6`** (`Y-128`, `2H:2Y:4A`, `6` Q1 blks w/ `[P0-1]`) | `~123.0 ms` (`34.65 GB`) | `-3.4 to -4.5 ms` (`-1.5 GiB`) | **`-2.8 to -3.6 ms` (`-0.6 GiB`)** | **`~114.9 – 116.8 ms`** (`-6.2 to -8.1 ms`) | **`~32.6 GB`** (`-2.1 GiB`) | **`-13.7 to -17.4 ms` / `-4.7 GiB`** |
| **`g8a_7`** (`L=12 D=1536`, **`10` Q1 blks, `30` mats!**) | `~133.2 ms` (`38.45 GB`) | `-4.1 to -5.4 ms` (`-1.9 GiB`) | **`-3.5 to -4.6 ms` (`-0.9 GiB`)** | **`~123.2 – 125.6 ms`** (**`-7.6 to -10.0 ms`!!**) | **`~35.7 GB`** (`-2.8 GiB`) | **`-16.5 to -21.0 ms` / `-5.8 GiB`** |
| **`g8a_8`** (`S10 2-Tap`, `6` Q1 blks, `18` mats) | `~124.0 ms` (`36.72 GB`) | `-2.5 to -3.3 ms` (`-1.0 GiB`) | **`-2.8 to -3.6 ms` (`-0.6 GiB`)** | **`~117.1 – 118.7 ms`** (`-5.3 to -6.9 ms`) | **`~35.1 GB`** (`-1.6 GiB`) | **`-10.5 to -14.2 ms` / `-3.8 GiB`** |

*Stage-1 `384² T=8` Bonus:* `W8+S12+S13` (`-4.6 to -5.1 ms`) + `S14` (`-1.8 to -2.5 ms`) = **`-6.4 to -7.6 ms` on Stage-1!**

---

## 2. Critical P0 & P1 Audit Findings (5 P0 + 5 P1 Catches!)

### P0 Blockers (Must Fix During Native Port!)
1. **`[P0-1 — CRASH ON Y-128 CorrYaad-ETTT ("Y") g8a_6]`**  
   In [`nvfp4_shared_qkv_crossblock.py:6365, 6377, 6508`](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/fp8_trunk/nvfp4_shared_qkv_crossblock.py#L6365-L6408), `_Wave7BlockMixin` checks `if self.kind == "G": ... else:` assuming every non-`"H"` / non-`"G"` block is `"A"` (`FlashAttention3D`)! On `g8a_6` (`corryaad_2h2y4a_asym_mfbank_ps4x_2048_l8`, `kind == "Y"`), this falls into the `FA3D` branch and **crashes immediately**!  
   - **Verified Live Seam:** [`YaadETTTMemoryBlock`](file:///home/catid/second/src/second_opt/vos/yaad_ettt.py#L2930-L3390) has `wq, wk, wv, wo` all `2048 × 2048` (`% 128 == 0`, `% 64 == 0`, converted to `FP8Linear`), and live [`VOSHybridBlock.forward_flat_registers`](file:///home/catid/second/src/second_opt/vos/models.py#L5259-L5286) already calls `fused_rmsnorm_shared_qkv_mxfp8(..., return_y=True)` -> `self.mixer._forward_from_qkv(..., prompt_mask=prompt_mask)`!  
   - **Fix:** Add explicit `elif self.kind == "Y":` branches in native `VOSHybridBlock.forward_flat_registers_pending` / `forward_5d_pending` (passing `return_y=True` and `prompt_mask=prompt_mask`) AND pass an optional `wo_override` / NVFP4 `wo` dispatch cleanly in `YaadETTTMemoryBlock._forward_from_qkv` (`yaad_ettt.py:3390`), unlocking full `L2 + Q1` (`blocks[1, 5]`) on `Y-128`!

2. **`[P0-2 — `run_crossblock_trunk_sequence` DROPS `W3-4` `_pre_trunk_wait_fn`, `SPRINT-VOS`, `x_dense_highway_d`]`**  
   [`run_crossblock_trunk_sequence`](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/fp8_trunk/nvfp4_shared_qkv_crossblock.py#L6605-L6873) is a standalone lab loop that does not call `self._pre_trunk_wait_fn()` (`W3-4` `overlap_trunk_opt` barrier!), omits `SPRINT-VOS` sparse/dense-cooldown (`x_dense_highway_d`), and omits `kind == "Y"` `prompt_mask` forwarding.  
   - **Fix:** Do **NOT** import `run_crossblock_trunk_sequence`. Integrate `pending_5d` / `pending_cat` / `pending_tap_prev` **directly inside live [`CorrHyena4DV3.forward`](file:///home/catid/second/src/second_opt/vos/models.py#L15348-L15410)** (dense path, guarded by `can_defer = not (self.config.grad_checkpoint and self.training)` and `self.sprint_fusion is None` for `dx_mid_acc`), keeping `_pre_trunk_wait_fn()`, `SPRINT-VOS`, `Y-128`, `CutieDRM`, `grad_checkpoint=True`, and exact `taps` ordering (`post-G1`, `post-A3+dx_mid`, `post-G5`, `norm_f(post-A7)`) **100% intact**!

3. **`[P0-3 — MONKEY-PATCHING, `__class__` MUTATION, & `gb300_lab::` NAMESPACE BAN]`**  
   [`nvfp4_shared_qkv_crossblock.py`](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/fp8_trunk/nvfp4_shared_qkv_crossblock.py) mutates `blk.__class__` (`L7005-7013`), monkey-patches `mixer._forward_from_qkv` / `mixer._run_out_proj` / `wo.forward` via `types.MethodType` (`L6890, 7042, 7051, 7058`), mutates transient `wo._wave7_nvfp4_override` attributes (`L5780, 5944`), and registers `gb300_lab::wave7_*` on `_GB300_LAB_W7_AUTOCAST_LIB`.  
   - **Fix:** Port 100% natively with **ZERO class mutation, ZERO `types.MethodType`, ZERO temporary attribute swaps, ZERO `gb300_speedup_lab` imports**:
     - Put all S14 kernels & autograd primitives in [`src/second_opt/vos/nvfp4_qkv.py`](file:///home/catid/second/src/second_opt/vos/nvfp4_qkv.py) under `second_opt::*`, registering `AutocastCUDA` on live [`_SECOND_OPT_NVFP4_AUTOCAST_LIB`](file:///home/catid/second/src/second_opt/vos/nvfp4_mlp.py#L1912) (public `torch.library.Library("second_opt", "IMPL")`).
     - Pass optional `wo_nvfp4_ctx: dict[str, Any] | None = None` (or a clean lightweight dataclass) natively into `HyenaND3D._forward_from_qkv`, `FrameChunkGatedDeltaNet2._forward_from_qkv`, `YaadETTTMemoryBlock._forward_from_qkv`, and `FlashAttention3D._forward_from_qkv` -> `_run_out_proj`!

4. **`[P0-4 — UNIFIED `seed_nvfp4_sr_rank`, `reset_nvfp4_amax_rings`, & `set_nvfp4_enabled` ACROSS MLP + QKV/O]`**  
   Live [`nvfp4_mlp.py:173-184, 2690-2709`](file:///home/catid/second/src/second_opt/vos/nvfp4_mlp.py#L173-L184) only scans `_nvfp4_amax_ring` and `_nvfp4_enabled` on `VOSMLP`. If Step-90% BF16 cooldown calls `set_nvfp4_enabled(model, False)` or ProgRes stage switch calls `reset_nvfp4_amax_rings(model)` (e.g., [`train_vos.py:1189`](file:///home/catid/second/src/second_opt/vos/train_vos.py#L1189)), QKV+O rings (`_nvfp4_qkv_amax_ring`) would NOT be reset unless unified!  
   - **Fix:**
     - `nvfp4_qkv.py` imports `_next_sr_seed`, `_is_checkpoint_recomputing`, `_RING_SEEDED_MASK`, `_RING_FINALIZERS`, `_RING_TOKENS`, `_ring_key`, `_is_ring_site_seeded`, `_mark_ring_site_seeded`, `reset_nvfp4_amax_ring`, `_nvfp4_single_load_128x128_kernel`, `_nvfp4_fused_amax_kernel`, `_rotate_amax_ring_kernel`, `_pack128x4_fp8_to_u32`, `_quant_e2m1_pack64_u16`, `get_rht64_block_diag_bf16`, `get_rht16_matrix` **directly from `second_opt.vos.nvfp4_mlp`** (ONE single `_SR_STEP_COUNTER` seeded by `seed_nvfp4_sr_rank(ctx.rank, args.seed)`, ONE single `_RING_SEEDED_MASK`, ZERO duplicate Triton kernels!).
     - Update `reset_nvfp4_amax_rings(model)` in `nvfp4_mlp.py` to reset **BOTH** `_nvfp4_amax_ring` and `_nvfp4_qkv_amax_ring`.
     - Update `set_nvfp4_enabled(model, enabled)` in `nvfp4_mlp.py` to toggle **BOTH** `_nvfp4_active` (on `_nvfp4_enabled` MLPs) and `_nvfp4_qkv_active` (on `_nvfp4_qkv_enabled` blocks) + reset BOTH rings on re-enable!
     - In `train_vos.py:4369`, call `seed_nvfp4_sr_rank(ctx.rank, args.seed)` whenever `req_nvfp4_mlp or req_nvfp4_qkv`.

5. **`[P0-5 — DO NOT OVERRIDE `S11` GDN2 WAVE-6 OR `S12` HYENA Q3!]`**  
   As proven in §1, live `gdn2.py` already has `S11` zero-intermediate core and `hyena_nd.py` gets `S12` Pre/Post-FFT fusion in Gen 8B. Do **NOT** port `_Wave7GDN2CoreWoFusedFn`, `_wave7_gdn2_out_norm_skip_*`, or `_Wave7HyenaOuterGateWo*` — keep `S11` and `S12` cores 100% intact and upgrade ONLY `self.wo` to `nvfp4_linear_q1` on interior `Q1` blocks (`blocks[1..n_blocks-2]`), matching the exact `5/5` Grand Slam `q1_arm1/2` codepath!

### P1 Hardening & Subtlety Fixes
1. **`[P1-1 — `no_grad`/Eval `amax_ring` Mutation Guard]`**  
   Live `nvfp4_mlp.py:2130, 2296` sets `delayed = bool(amax_ring is not None and need_bwd)` so `no_grad`/eval calls NEVER mutate `amax_ring[:, 5]`. In `nvfp4_shared_qkv_crossblock.py:4139, 4456, 4640, 4745`, `and need_bwd` was omitted! **Fix:** enforce `delayed = bool(use_delayed_amax and amax_ring is not None and need_bwd)` across all 4 `Q1` autograd classes (`SharedQKVNVFP4`, `AsymQNVFP4KVMXFP8`, `BHLDOutProjNVFP4`, `NVFP4Linear`).
2. **`[P1-2 — `torch._scaled_mm_v2` Fast Dispatch Backport to `nvfp4_mlp.py` + `fp8_fused.py`]`**  
   `S14`'s `_nvfp4_scaled_mm_fast` / `_mxfp8_scaled_mm` (`L239-281`) bypasses `F.scaled_mm` Python wrapper overhead using pre-allocated recipe/swizzle int lists (`~0.3–0.5 ms` free win across all 48+ trunk GEMMs, with automatic `F.scaled_mm` fallback!). Share this helper cleanly across `nvfp4_mlp.py` and `nvfp4_qkv.py`.
3. **`[P1-3 — `_fast_triton_launch` Guardrail]`**  
   Verified every cache key in `L1972-1976, 2138, 2162-2166, 2406-2410, 2844-2847, 3660-3663, 3766-3769` — including the subtle `(s_idx & 1)` 16B alignment parity bit for `amax_ring[s_idx, 4:5]` (`s_idx * 24 + 16`) and `_int_spec_tag(eff_seed_i)` matching Triton 3.9 `native_specialize_impl` (`1`, `% 16 == 0`, else)! Because `ck.run(...)` is a Triton 3.9 internal C-launcher API, guard it with `_ENABLE_FAST_TRITON_LAUNCH` + `hasattr(ck, "run") and hasattr(ck, "packed_metadata")` fallback so future Triton upgrades never break.
4. **`[P1-4 — Packed-3 `WQKV`/`DQKV` Unpack & Step-0 Seeding Math Verified]`**  
   Verified by hand: `sc_u8` (`[num_c_tiles*128, 3*nr_atoms*4]`) written at `(tile_c * (3*nr_a) + m_id*nr_a + ra)*128 + swiz_u32` (`uint32`) views cleanly as `[num_c_t, 3, nr_a, 128, 4]` (`uint8`) for partial-grad fallback (`L4336-4349`) AND feeds 1-GEMM `wgrad [3*N, D]` + 1-GEMM `dgrad [M, D]` (`L4327-4330`) with exact FP32 `dw` accumulation (`output_dtype=torch.float32` when `w.dtype == torch.float32`, matching `#697` §3.1!).
5. **`[P1-5 — Strict §5.1 Safety Guards Across `L=8` & `L=12`]`**  
   - `enable_nvfp4_qkv(model, skip_first_n_blocks=1, skip_last_n_blocks=1, min_m=10000)` strictly activates `Q1` ONLY on `idx in range(skip_first_n_blocks, n_blocks - skip_last_n_blocks)`:
     - `L=8`: `blocks[1..6]` (`blocks[0]` & `blocks[7]` strictly MXFP8!)
     - `L=12 D=1536` (`g8a_7`): `blocks[1..10]` (`blocks[0]` & `blocks[11]` strictly MXFP8! Verified `D=1536 % 128 == 0`, `head_dim=128 % 64 == 0` -> 100% compatible with packed-3 QKV & BHLD NVFP4!)
   - `AsymKV-FA3D`: `wk` & `wv` stay **STRICTLY MXFP8** via `fused_add_rmsnorm_asym_q_nvfp4_kv_mxfp8` (only `wq` & `wo` use NVFP4!).
   - `block[n_blocks - 1]` MLP stays MXFP8 (`--nvfp4-skip-last-n 1` default, matching `q1_arm1/2`!).
   - `M < min_m=10000` (`256²`) falls back cleanly to `L2` MXFP8!
   - `2.50×` grad headroom on `DQ, DK, DV, DO, DQKV` (`DEFAULT_QKV_HEADROOMS`, `L201-218`) protects `50/50` `T=16 <-> T=8` interleave against scale clipping!

---

## 3. Complete `walnut` 8-GPU DDP Invariant Compliance Matrix (`S14 L2 + Q1`)

| `walnut` Production Invariant | Status After Port Fixes | Exact Mechanism |
| :--- | :---: | :--- |
| **Public `torch.library.Library("second_opt", "IMPL")` `AutocastCUDA`** | PASS | Reuse `_SECOND_OPT_NVFP4_AUTOCAST_LIB` (`nvfp4_mlp.py:1912`); `0` private `_lib.impl` / `_ExcludeDispatchKeyGuard` |
| **Zero monkey-patching / `__class__` replacement** | PASS (`[P0-3]`) | Native `nvfp4_qkv.py` + `VOSHybridBlock` methods + `wo_nvfp4_ctx` arg |
| **Unified `seed_nvfp4_sr_rank(ctx.rank, args.seed)`** | PASS (`[P0-4]`) | Single `_SR_STEP_COUNTER` shared by MLP (`nvfp4_mlp.py`) & QKV/O (`nvfp4_qkv.py`) |
| **`amax_ring` checkpoint-recompute & `reset_nvfp4_amax_rings`** | PASS (`[P0-4]`, `[P1-1]`) | Shared `_is_checkpoint_recomputing()` single-rotate + `need_bwd` guard + unified reset of both MLP & QKV rings |
| **`set_nvfp4_enabled(False)` & Step-90% BF16 cooldown (`0` recompiles)** | PASS (`[P0-4]`) | Toggles `_nvfp4_active` & `_nvfp4_qkv_active`; `blocks` remain eager outside `regional_compile` (`0` recompiles!) |
| **FP32 `dw` Blackwell Precision Law (`#697` §3.1)** | PASS | `_nvfp4_wgrad_scaled_mm_fast` uses `output_dtype=torch.float32` for FP32 master weights |
| **§5.1 Safety (`blocks[0,last]` & `AsymKV wk/wv` strictly MXFP8)** | PASS | Enforced by `0 < idx < n_blocks - 1` & hybrid `AsymQNVFP4KVMXFP8Fn` |
| **All 7 Gen 8A/8B Archs (`L=8`, `L=12 D=1536`, `Y-128`, `2H:0G:6A`, `PtrBank`, `IC2-DeVOS`, `2-Tap`)** | PASS (`[P0-1]`) | Explicit `kind in ("H", "G", "Y", "A")`; `D=1536` & `head_dim=128` 100% aligned; `17/17` original `GroupNorm` |
| **`SPRINT-VOS` & `W3-4` `overlap_trunk_opt` & `DDP(static_graph=True)`** | PASS (`[P0-2]`) | Integrated inside `CorrHyena4DV3.forward` after `_pre_trunk_wait_fn()`; `0` CUDA graphs; `0` parameter ID / `state_dict` drift |
| **Kernel Hygiene (`SMEM <= 41 KB`, `0` spills, `0` `.amax(` on BF16, `0` `RMSNorm2D`)** | PASS | `13/13` kernels verified `0` spills, `max SMEM <= 41 KB`, `0` `RMSNorm2D` |

---

## 4. Exact Line-by-Line Gen 8B Unified Drop-In Order (`W8 + S12 + S13` + `S14 L2+Q1`)

Once `gen8a_screen` finishes and the code freeze lifts, execute in **4 clean, conflict-free file lanes** (Lanes A, B, and D run **100% in parallel** on completely disjoint files; Lane C wires `models.py` + `train_vos.py` + `run_vos_study.py` once Lanes A/B/D finish!):

### Wave 1 — Three Completely Disjoint Parallel Kernel Lanes
- **Lane A (`S12` Hyena Q3 + `wo_nvfp4_ctx` hook):**
  - **Owned Files:** [`src/second_opt/vos/hyena_nd.py`](file:///home/catid/second/src/second_opt/vos/hyena_nd.py), `tests/test_hyena_q3_s12.py`
  - Port `S12` Seam 1 (`hyena_q3_pre_fft`) & Seam 2 (`hyena_q3_post_fft`) per [`#765`](file:///home/catid/second/docs/gen8b_s12_s13_wave8_dropin_plan.md#L118-L125).
  - Add optional `wo_fn: Callable[[torch.Tensor], torch.Tensor] | None = None` param to `HyenaND3D._forward_from_qkv` (`L6651`): at `self.wo(y_blh)` (`L6916`), call `wo_fn(y_blh)` when provided (zero monkey-patching, preserves 100% of `S12`!).
- **Lane B (`Wave 8` PS4x-a/c + `S13` MFBank/Corr Q2):**
  - **Owned Files:** [`src/second_opt/vos/corr_kernels.py`](file:///home/catid/second/src/second_opt/vos/corr_kernels.py), `tests/test_ps4x_wave8_and_corr_q2.py`
  - Port Wave 8 (`[P1-1]` fake-dtype fixed) & `S13` 2D-TMA MFBank / Split-C AnchorCV2 / AdjStatsFlow / ConcatRMSNorm per [`#765`](file:///home/catid/second/docs/gen8b_s12_s13_wave8_dropin_plan.md#L127-L135).
- **Lane D (`S14` `L2 + Q1` Core Kernels + Mixer `wo_fn` Hooks):**
  - **Owned Files:** [`src/second_opt/vos/nvfp4_mlp.py`](file:///home/catid/second/src/second_opt/vos/nvfp4_mlp.py), [`src/second_opt/vos/nvfp4_qkv.py`](file:///home/catid/second/src/second_opt/vos/nvfp4_qkv.py) (new, `~2,200` LOC), [`src/second_opt/vos/attention_3d.py`](file:///home/catid/second/src/second_opt/vos/attention_3d.py), [`src/second_opt/vos/gdn2.py`](file:///home/catid/second/src/second_opt/vos/gdn2.py), [`src/second_opt/vos/yaad_ettt.py`](file:///home/catid/second/src/second_opt/vos/yaad_ettt.py), `tests/test_nvfp4_s14_q1.py` (new)
  - **`nvfp4_mlp.py`:** Export `_nvfp4_scaled_mm_fast` (`torch._scaled_mm_v2` + `F.scaled_mm` fallback); extend `reset_nvfp4_amax_rings(model)` and `set_nvfp4_enabled(model, enabled)` to cover BOTH `_nvfp4_amax_ring`/`_nvfp4_active` (MLP) AND `_nvfp4_qkv_amax_ring`/`_nvfp4_qkv_active` (QKV+O) (`[P0-4]`).
  - **`nvfp4_qkv.py` (new):** Port ONLY the lean native `S14` stack (NO `_Wave7GDN2CoreWoFusedFn`, NO `_Wave7HyenaOuterGateWo*`, NO `__class__`/`MethodType` patchers!):
    1. Kernels: `_wave7_add_rmsnorm_stats_kernel`, `_wave7_rmsnorm_mxfp8_1stage_u32_kernel`, `_wave7_rmsnorm_nvfp4_128x128_kernel`, `_wave7_nvfp4_batched3_128x128_kernel`, `_wave7_rmsnorm_bwd_asym_kv_dsum_kernel`, `_wave7_fused_add_cat_prefix_kernel`, `_wave7_nvfp4_bhld_single_load_128x128_kernel`.
    2. Public `second_opt::*` custom ops + stride-exact non-aliasing `register_fake` + `AutocastCUDA` on `_SECOND_OPT_NVFP4_AUTOCAST_LIB` (`nvfp4_mlp.py:1912`).
    3. Autograd primitives (`[P1-1]` `need_bwd` guard applied!): `fused_add_rmsnorm_shared_qkv_mxfp8`, `fused_add_rmsnorm_asym_kv_qkv_mxfp8`, `fused_add_rmsnorm_shared_qkv_nvfp4`, `fused_add_rmsnorm_asym_q_nvfp4_kv_mxfp8`, `fused_bhld_out_proj_nvfp4`, `nvfp4_linear_q1`, `fused_add_cat_prefix`.
    4. Zero-subclass API: `enable_nvfp4_qkv(model, *, skip_first_n_blocks=1, skip_last_n_blocks=1, min_m=10000, use_rht=True, use_bwd_sr=True, use_delayed_amax=True)` and `can_use_nvfp4_qkv(blk, x, M, *, require_qkv=True)`.
  - **Clean 3-line `wo_fn` hooks in mixers (zero monkey-patching!):**
    - `gdn2.py` (`_forward_from_qkv`, `L5915, 6021, 6136, 6392`): accept `wo_fn=None`, call `wo_fn(o_flat)` if provided else `self.wo(o_flat)`.
    - `yaad_ettt.py` (`_forward_from_qkv`, `L3095, 3390`): accept `wo_fn=None`, call `wo_fn(o_flat)` if provided else `self.wo(o_flat)`.
    - `attention_3d.py` (`_forward_from_qkv`, `L4122` -> `_run_out_proj`, `L4103`): accept `bhld_wo_fn=None`, call `bhld_wo_fn(attn_out)` when provided (taking strided `[B, H, L, D]` directly into `fused_bhld_out_proj_nvfp4` with ZERO `.transpose(1,2).contiguous()` copy!).

### Wave 2 — Single Clean Integration Lane (Runs After Lanes A, B, D Pass Unit Tests)
- **Lane C (`models.py` + `train_vos.py` + `run_vos_study.py` Wiring):**
  - **Owned Files:** [`src/second_opt/vos/models.py`](file:///home/catid/second/src/second_opt/vos/models.py), [`src/second_opt/vos/train_vos.py`](file:///home/catid/second/src/second_opt/vos/train_vos.py), [`scripts/run_vos_study.py`](file:///home/catid/second/scripts/run_vos_study.py), [`tests/test_vos_models.py`](file:///home/catid/second/tests/test_vos_models.py)
  - **`models.py`:**
    1. Wire Wave 8 `PS4x-a/c` & `S13` `Q2` (`[P0-1]` & `[P0-2]` `PtrBank` fixes!) per [`#765`](file:///home/catid/second/docs/gen8b_s12_s13_wave8_dropin_plan.md#L137-L144).
    2. Upgrade `VOSHybridBlock`:
       - `_apply_norm2_mlp_pair(x_base, mix_delta, dp)` returning `(x_sum, mlp_delta)` (with `_apply_norm2_mlp` returning `x_sum + mlp_delta`).
       - Add `_run_norm1_qkv_pending(x_base, pending_res, ...)` dispatching `Q1` NVFP4 (`blocks[1..n-2]` when `_nvfp4_qkv_active`) -> `L2` MXFP8 (all blocks) -> BF16 fallback, plus `_make_wo_fn(...)` / `_make_bhld_wo_fn(...)` helper.
       - Add `forward_flat_registers_pending(...)` and `forward_5d_pending(...)` handling **ALL 4 block kinds (`"H"`, `"G"`, `"Y"`, `"A"`)** cleanly (`[P0-1]`).
    3. Upgrade `CorrHyena4DV3.forward` (`L15148, L15348-15410`): wire `pending_5d` / `pending_cat` / `pending_tap_prev` + `fused_add_cat_prefix` + `self.norm_f.add_norm(...)` natively inside the dense path (`can_defer = not (self.config.grad_checkpoint and self.training)`), preserving `_pre_trunk_wait_fn()`, `SPRINT-VOS`, `Y-128`, `CutieDRM`, and exact `taps`!
  - **`train_vos.py` & `run_vos_study.py`:**
    - Add CLI flags `--nvfp4-qkv` (bool, default `False`), `--nvfp4-qkv-min-m` (int, default `10000`), `--nvfp4-qkv-skip-first-n` (int, default `1`), `--nvfp4-qkv-skip-last-n` (int, default `1`), `--crossblock-l2` (bool, default `True` when `--fp8-linear` is active!).
    - At init (`train_vos.py:4369`): seed `seed_nvfp4_sr_rank(ctx.rank, args.seed)` if `req_nvfp4_mlp or req_nvfp4_qkv`, and call `enable_nvfp4_qkv(raw_model, ...)` after `convert_vos_trunk_to_fp8` (and before `DDP` wrap!). Log exact `q1_blocks` & `mxfp8_layers` counts in `fp8_stats`.
    - Step-90% BF16 cooldown & ProgRes stage switch: **ZERO extra code needed** because `set_nvfp4_enabled(raw_model, False)` and `reset_nvfp4_amax_rings(raw_model)` now handle BOTH MLP and QKV+O atomically!

---

## 5. Mandatory Verification & 8-GPU DDP Gate Checklist

1. **Unit Tests (`tests/test_nvfp4_s14_q1.py` — GPU 0):**
   - Exact fwd/bwd parity (`L2` MXFP8 vs `fp8_fused` ref; `Q1` NVFP4 vs PyTorch RHT+E2M1 ref) on `D=2048` (`L=8`) AND `D=1536` (`L=12`), `M=32800` (`512² T=8`), `M=18464` (`384²`), `M=65600` (`T=16`), and `M=2048 < min_m` (MXFP8 fallback).
   - Packed-3 `WQKV`/`DQKV` parity (including partial-grad unpack fallback when `grad_k=None`!).
   - Hybrid `AsymKV` `Q-NVFP4 + KV-MXFP8` parity (verifying `wk/wv` stay strictly MXFP8 and `HAS_DSUM=True` cross-block backward matches eager!).
   - `BHLD -> NVFP4` strided `FA3D` `wo` parity (`L=4616, 8200`, `head_dim=128`, `H=16` & `H=12`).
   - `Y-128` (`kind == "Y"`), `GDN2` (`S11`), `HyenaND3D` (`S12`), and `FA3D` (`AsymKV`) end-to-end block parity with `defer_output_residual={False, True}`.
   - Lifecycle invariants: `grad_checkpoint=True` single `amax_ring` rotation, `torch.no_grad()` zero `amax_ring` mutation (`[P1-1]`), `seed_nvfp4_sr_rank(0) != seed_nvfp4_sr_rank(1)`, `set_nvfp4_enabled(False)` + `set_fp8_enabled(False)` Step-90% BF16 cooldown (`0` recompiles!), `reset_nvfp4_amax_rings` resets BOTH MLP & QKV rings, and `partition_vos_model()` / `state_dict()` 100% bit-identical (`0` extra keys, `0` class drift)!
2. **Full 1-GPU Regression Suite (GPU 0):**
   - `pytest tests/test_hyena_q3_s12.py tests/test_ps4x_wave8_and_corr_q2.py tests/test_nvfp4_s14_q1.py tests/test_nvfp4_s9.py tests/test_vos_models.py tests/test_gdn2.py tests/test_yaad_ettt.py tests/test_iter_corr_devos.py tests/test_opt_speedups.py` -> **100% PASS**.
3. **8-GPU DDP Pre-Flight Gate (`@vos-verifier`, 10-step `512² mbs=4` + `T=16` smoke):**
   - Gate all 7 Gen 8B architectures (`g8a_0, 3, 4, 5, 6, 7, 8`) with `--nvfp4-mlp --nvfp4-qkv` + `W8 + S12 + S13` + `NCCL_NVLS_ENABLE=0` + `W3-4` `overlap_trunk_opt` + `stag=True/ev=1` -> require:
     - **`0` NaNs / grad spikes / `reducer.cpp:337` 4D warnings / mid-run or eval recompiles**
     - Exact §5.1 accounting (`L=8`: `7/8` NVFP4 MLP, `6/8` NVFP4 QKV/O, `blocks[0,7]` & `AsymKV wk/wv` MXFP8; `L=12`: `11/12` MLP, `10/12` QKV/O)
     - Verified live `8× B300` `512² T=8` step time **`~101.8 – 103.8 ms`** on `g8a_0`/`g8a_5` (`-6.2 to -8.1 ms` vs Gen 8A `#760`!), **`~123.2 – 125.6 ms`** on `g8a_7` (`L=12`), and **`-14 to -21 ms`** on `T=16`!
