# Generation 5 Architecture Co-Design Specification: `CorrHyena-4D v2`, `CorrHymba-4D`, `CorrDeltaGrid v3` & Structural Upgrades

**Author:** `arch-critic` (CPU-only forensic audit + CPU prototype/sharding/MXFP8 verification; zero GPU use, zero `.py` edits)
**Date:** 2026-11-27
**Target:** **`0.60+` Primary Macro J&F / `0.82+` Custom 26-Domain Macro J&F in `600.0 s`** on `8× NVIDIA B300` (`sm_103`), **100% from-scratch compliant** (zero SAM 2.1 weights/teachers, zero DINOv3, zero unauthorized datasets).
**Companion Gen 5 Council Docs:**
- Systems & Triton kernels: [gen5_corr_speed_spec.md](file:///home/catid/second/docs/gen5_corr_speed_spec.md) (`#410`)
- Frontier correspondence/tracking literature: [gen5_frontier_ideas.md](file:///home/catid/second/docs/gen5_frontier_ideas.md) (`#408`)
- `R5` from-scratch training recipe & loss fixes: [gen5_recipe_spec.md](file:///home/catid/second/docs/gen5_recipe_spec.md) (`#409`)

---

## 1. Executive Summary & Quantified Path to `0.60+` Primary / `0.82+` Custom

In Generation 4B (`10 × 120.0 s`, locked `R4*` + `normuon_v25+conv+polar`, `results_vos/gen4b_screen/`), **`CorrHyena-4D v1`** (`corr4d_1792_l12_1to3_2d1d`) shattered every prior `120 s` record — jumping **`+3.87 pts` Primary Gated EMA (`0.4253` vs `0.3866`)**, **`+5.25 pts` `reappear_J` (`0.2503` vs `0.1978`)**, and **`+6.52 pts` Custom 26-Domain Macro (`0.6671` vs `0.6019`)** over our brand-new `R4*` `G3-0` baseline despite running `13%` fewer steps (`532` vs `612`).

### 1.1 Gen 4B Forensic Baseline (`results_vos/gen4b_screen/`, All 10 Runs)

| Rank | Run | Preset | St | `s1(384)` / `s2(512)` `ms` | VRAM | Prim EMA | **Gated** | `DAV / SAV / LVO` | `J / F (J−F)` | `reapJ` | `occA` | `drift` | **CustM (`µ`)** |
|---:|---|---|---:|---|---:|---:|---:|---|---|---:|---:|---:|---|
| **1** | `g4b_5_corr4d_1to3` | `corr4d_1792_l12_1to3_2d1d` | 532 | `137.8 / 229.2` | 57.2G | **0.4238** | **0.4253** | **`55.0 / 35.9 / 36.7`** | `39.2/45.6 (-6.4)` | 0.250 | 0.817 | -0.075 | **`0.6671` (`0.6870`)** |
| **2** | `g4b_6_corr4d_1to1` | `corr4d_1792_l12_1to1_2d1d` | 510 | `163.3 / 226.5` | 60.6G | 0.4164 | **0.4206** | `53.6 / 35.1 /` **`37.5`** | `38.4/44.9 (-6.4)` | **0.253** | 0.817 | -0.079 | `0.6660` (`0.6850`) |
| 3 | `g4b_0_ctrl_r4star_g3_0` | `iso_mid_1792_l12_1to3_2d1d_fnone` | 612 | `128.6 / 191.6` | 52.1G | 0.3858 | 0.3866 | `50.9 / 31.5 / 33.6` | `36.0/41.2 (-5.2)` | 0.198 | 0.813 | **-0.062** | `0.6019` (`0.6473`) |
| 4 | `g4b_0b_r4star_g3_0_noprog` | `iso_mid_1792_l12_1to3_2d1d_fnone` | 540 | `— / 191.7` | 52.1G | 0.3765 | 0.3761 | `49.8 / 30.1 / 33.0` | `34.9/40.4 (-5.4)` | 0.186 | 0.811 | -0.064 | `0.5965` (`0.6359`) |
| 5 | `g4b_2_hymba_2048_l8` | `hymba_ws_2048_l8_cla2_tnope` | 516 | `192.6 / 200.3` | 56.0G | 0.3648 | 0.3642 | `49.4 / 26.9 / 32.9` | `33.2/39.7 (-6.5)` | 0.208 | 0.809 | -0.079 | `0.6120` (`0.6296`) |
| 6 | `g4b_1_hymba_1792_l12` | `hymba_1792_l12_cla2_tnope` | 418 | `256.8 / 249.0` | 63.4G | 0.3594 | 0.3600 | `47.3 / 29.3 / 31.4` | `33.2/38.7 (-5.6)` | 0.190 | 0.819 | -0.084 | `0.6077` (`0.6159`) |
| 7 | `g4b_8_delta_v2_2048_l8` | `delta_v2_g16_2048_l8_1to3` | **652** | `154.2 / 152.1` | **38.8G** | 0.3424 | 0.3415 | `46.0 / 26.5 / 30.0` | `31.0/37.5 (-6.6)` | 0.186 | 0.817 | -0.071 | `0.5853` (`0.5960`) |
| 8 | `g4b_7_delta_v2_1792_l12` | `delta_v2_g16_1792_l12_1to3` | 590 | `176.4 / 169.8` | 40.0G | 0.3317 | 0.3311 | `44.5 / 24.6 / 30.2` | `29.8/36.5 (-6.7)` | 0.181 | 0.819 | -0.079 | `0.5831` (`0.5832`) |
| 9 | `g4b_4_dualscale_2048_l8` | `dualscale_64h512_16a2048_l8` | 432 | `193.1 / 261.5` | 65.7G | 0.3205 | 0.3205 | `43.1 / 25.1 / 28.0` | `28.9/35.2 (-6.4)` | 0.151 | **0.823** | -0.069 | `0.5631` (`0.5641`) |
| 10 | `g4b_3_dualscale_1792_l12` | `dualscale_64h512_16a1792_l12` | 331 | `263.3 / 347.1` | 79.7G | 0.3032 | 0.3032 | `40.7 / 23.6 / 26.7` | `27.1/33.6 (-6.5)` | 0.146 | **0.823** | -0.064 | `0.5513` (`0.5455`) |

*Reference `120 s → 600 s` scaling lift (Gen 3B → Gen 3C):* `G3-0` scaled from `0.3700 / 0.5748` (`120 s`) → **`0.4863 / 0.7124` (`0.7645` µ)** (`600 s`, `gen3c_6_g3_0_normuon`, `2,655` st) = **`+11.63 pts` Primary / `+13.76 pts` Custom Macro**.

### 1.2 Additive Bridge to `0.60+` Primary / `0.82+` Custom in `600 s`

| Component | Projected Prim `Δ` | Projected CustM `Δ` | Mechanism & Evidence |
|---|---:|---:|---|
| **Gen 4C `CorrHyena-4D v1` (`600 s`, `~3.0k` st)** | `~0.540–0.555` | `~0.775–0.790` | `0.4253 / 0.6671` at `120 s` + `+11.5–13.0` `5×`-horizon lift |
| **Gen 5 Arch Core (`CorrHyena-4D v2`)** | **`+3.0 to +5.0`** | **`+2.5 to +4.0`** | Exact FG-BG margin + dustbin sink + mid-trunk `f_warp` & `t→t-1` 4D corr + `FlowGuidedS8AnchorCorr` + `occ_stats` + `v0_resid` + `SobelConvex2x` |
| **Gen 5 Speed + `2048×8` + `n_prefix=8` MXFP8 + `#410` Triton** | **`+1.5 to +2.5`** | **`+1.0 to +2.0`** | Fixes `75%` silent MXFP8 fallback + `2048×8` (`-33%` layers) + Triton 4D/Flash-CV/bucketed aux → `3,800–4,400` st in `600 s` (`+30–45%` steps!) |
| **`R5` From-Scratch Recipe (`#409`)** | **`+2.0 to +3.5`** | **`+1.5 to +2.5`** | 3-way `occ_aug v2`, Evil-Twin hard distractors, Lovász `metrics.py:967` bug fix, free-transpose `corr_aux` |
| **Combined Gen 5 (`600 s`, conservative overlap discount `0.85×`)** | **`0.605–0.645`** | **`0.820–0.855`** | **Clears `0.60+ / 0.82+` with comfortable margin!** |

---

## 2. Gen 4B Forensic Autopsy: 6 Concrete Architectural & Hardware Smoking Guns

Inspecting live code in [models.py](file:///home/catid/second/src/second_opt/vos/models.py#L5350-L5642), [fp8_linear.py](file:///home/catid/second/src/second_opt/vos/fp8_linear.py#L751-L766), [hyena_nd.py](file:///home/catid/second/src/second_opt/vos/hyena_nd.py#L2757-L2855), and all 26 custom domains in `results_vos/gen4b_screen/` exposed **6 exact failure modes** that Gen 5 eliminates directly:

### Smoking Gun 1 — Broken `d_margin` (`top1 - top2`) + No Dustbin Sink + Tiny-FG Softmax Dilution (`models.py:5387–5402`)
In `AllPairsAnchorCostVolume.forward`:
- `d_margin = top2[..., 0:1] - top2[..., 1:2]` computes `top1 - top2` over **all `N=1024` pixels** regardless of foreground/background label! For any multi-patch foreground object, adjacent FG patches have nearly identical cosine similarity (`s_1 ≈ s_2 ≈ 0.92`), collapsing `d_margin → 0.0` right inside the true target!
- Meanwhile, global `softmax(sim, dim=-1)` over `N=1024` has **no occlusion dustbin** (every occluded pixel in `SA-V`'s `28.28%` absent frames is forced to sum its attention weights to `1.0` across `t=0`, fabricating phantom correspondences!) and **dilutes tiny 1-patch targets** (`SA-V`, `fred`, `aot`) against `1023` background tokens.
- **Result:** `SA-V occ_acc = 0.729`, `DAVIS temporal_drift = -0.188`, `mosev2 = 0.433`, `dancetrack = 0.490`, `bop_industrial = 0.822` (`-4.4 pts` below `G3-0` `0.866` due to identical-part distractors!).

### Smoking Gun 2 — Starved Mid-Trunk Re-Query & Blind `occ_head` (`models.py:5625–5637`, `1871–1875`)
- At Block `L//2 - 1`, `CorrHyena4D` computes `pw_m, _fw_m, uf_m, dm_m, ms_m = self.anchor_cv_mid(...)` and **immediately discards `_fw_m`** (192 channels of deeply contextualized warped anchor features!) — passing only **6 raw scalars** through `gamma_mid` initialized at **`0.0`** (cold-starting mid-trunk correspondence!).
- Furthermore, there is **zero mid-trunk `t → t-1` semantic local 4D correlation** (`Local4DCorrelationBlock` only runs once on shallow `stem_s4` RGB features before the trunk!) — explaining why `CorrHyena-4D v1` had `-18.8 pts` drift on `DAVIS17` (`0.655 → 0.467`) and `-8.0 pts` on `SA-V`.
- Finally, `SimpleFPNSkipDecoder.occ_head` predicts object presence purely from `GAP(f16) + GMP(f16)`, completely ignoring the exact per-frame peak FG match score `max_{hw}(s_fg_max)` and distractor margin `max_{hw}(fg_bg_margin)` already computed by the cost volumes!

### Smoking Gun 3 — `s=16` (`32×32`) Resolution Ceiling Crushing Tiny-Object `J` (Despite `85–94%` `F`!)
Inspecting the exact 26-domain `J` vs `F` table of `g4b_5_corr4d_1to3` proves that `CorrHyena-4D v1` **already tracks** tiny targets cleanly (`F = 0.855–0.937`), yet suffers massive `J` IoU loss from `16×16 px` patch bloat because **`SimpleFPNSkipDecoder` has ZERO `s=8` (`64×64`) image skip and ZERO `s=8` correspondence**:

| Domain | `C4D 1:3` | `C4D 1:1` | `G3-0` | `Hymba8` | `DeltaV2-8` | `DualS-8` | `C4D_J` | `C4D_F` | **`J − F`** | Diagnosis |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `fred` | 0.521 | 0.663 | 0.181 | 0.577 | 0.589 | 0.494 (`0.716` L12) | **0.186** | **0.855** | **`-0.668`** | Found target (`F=85.5%`), bloated `16×16` mask! |
| `imageomics_4k_drones` | 0.685 | 0.702 | 0.576 | 0.618 | 0.578 | 0.464 | **0.434** | **0.937** | **`-0.502`** | Found target (`F=93.7%`), `+20 pt` pure `J` upside! |
| `aot` | 0.342 | 0.216 | 0.000 | 0.153 | 0.088 | 0.000 | **0.177** | **0.507** | **`-0.330`** | Sub-`16 px` aircraft needs `s=8` correlation! |
| `xsvid_v2` | 0.642 | 0.645 | 0.552 | 0.572 | 0.569 | 0.483 | **0.508** | **0.777** | **`-0.268`** | Small airborne objects bloated at `s=16` |
| `animaltrack` | 0.760 | 0.763 | 0.764 | 0.705 | 0.728 | **0.792** | 0.674 | 0.846 | `-0.172` | Native `s=8` (`DualScale`) beats `C4D` by `+3.3`! |
| `bop_industrial` | 0.822 | 0.836 | **0.866** | 0.801 | 0.792 | 0.807 | 0.810 | 0.833 | `-0.023` | Identical metallic distractors + `v0` texture washout |
| `youtube_ugc_4k` | 0.450 | **0.460** | 0.421 | 0.447 | **0.460** | 0.428 | 0.369 | 0.531 | `-0.162` | Fine 4K edges need Sobel `s=2` boundary branch |

Crucially, `SA-V` and `LVOS_v2` have median target displacement **`MedD0 = 94–104 px`** (up to `300+ px`, per [deep_arch_analysis.md](file:///home/catid/second/docs/deep_arch_analysis.md)), so a static `±16 px` `s=8` window alone would miss moving `SA-V`/`LVOS` objects. Coupling a **static `5×5` (`±16 px`) local `s=8` anchor corr** WITH a **flow-guided `3×3` `s=8` anchor corr warped by global `u_flow_s16`** captures BOTH stationary tiny drones (`fred`/`4k_drones`/`aot`) AND `104 px`-jumping `SA-V`/`LVOS` targets at `< 2.5 ms` and **zero `64×64` cuFFT**!

### Smoking Gun 4 — Silent `75%` `MXFP8` Fallback Caused by `num_registers = 4` (`fp8_linear.py:763`)
Independently confirmed by `#410` (P0-A): `FP8Linear._can_use_fp8` enforces `M % 32 == 0` for `mxfp8`. On `g4b_0` (`G3-0`) and `g4b_5` (`CorrHyena-4D 1:3`), `num_registers = 4` makes every `"A"` block see:
- At `512²` (`mbs=4, T=8`): `M = 4 × (8192 + 4) = 32,784` → **`32,784 % 32 = 16 ≠ 0`**!
- At `384²` (`mbs=4, T=8`): `M = 4 × (4608 + 4) = 18,448` → **`18,448 % 32 = 16 ≠ 0`**!
- On `DeltaGrid v2` (`8` anchors + `4` registers = `12`): `M = 4 × (2048 + 12) = 8,240` → **`8,240 % 32 = 16 ≠ 0`**!

Consequently, **all `54/72` (`75%`) `"A"`-block linears in `CorrHyena-4D 1:3` silently fell back to BF16**! Setting **`n_prefix = 8`** (`4` `s=4` `PromptAnchorTokens` + `4` `Registers`) guarantees `4 × 8 = 32` (`M % 32 == 0` at **both `384²` and `512²`**, and `>= 4096` even on `16×16` `DeltaGrid`!) — unlocking **100% native Blackwell MXFP8 trunk coverage** across ALL 4 Gen 5 families (and stacking cleanly with `#410`'s in-kernel `pad32(R)` guard for arbitrary `mbs`).

### Smoking Gun 5 — `384²` `HyenaND3D` Stage-1 Backward Anomaly (`FH = 48` Misses `_triton_rfft2_64_nyq_kernel`)
Timing traces from `results_vos/gen4b_screen/*/metrics.jsonl` revealed a hidden B300 kernel cliff:
- `g4b_5` (`3H:9A`): `s1(384²) = 137.8 ms` → `s2(512²) = 229.2 ms` (`1.66×` Stage-1 speedup)
- `g4b_6` (`6H:6A`): `s1(384²) = 163.3 ms` (**`+25.5 ms` slower at `384²` = `+8.5 ms` per extra `H` layer!**) → **`s2(512²) = 226.5 ms` (`-2.7 ms` FASTER than `1:3` at `512²`!!)**
- `g4b_2` (`Hymba 2048×8`, `8` parallel `H`): `s1(384²) bwd = 126.5 ms` > `s2(512²) bwd = 119.7 ms`!
- `g4b_8` (`DeltaGrid v2 2048×8`, `6` `H`): `s1(384²) bwd = 103.0 ms` > `s2(512²) bwd = 87.7 ms`!

**Root cause ([hyena_nd.py](file:///home/catid/second/src/second_opt/vos/hyena_nd.py#L2778-L2849)):** At `512²` (`H=32`), `FH = 2×32 = 64` hits the ultra-fast single-CTA `_triton_rfft2_64_nyq_kernel`. At `384²` (`H=24`), `FH = 2×24 = 48` fails `FH == 64` and falls back to the slower generic `_triton_rfft2_2d_kernel` (which STILL pads `FH_pad = _next_pow2_min16(48) = 64`!).
**5-Line Fix for `@mixer-researcher`:** Route `32 < FH <= 64` directly into `_triton_rfft2_64_nyq_kernel` (masked `H_in=24, W_in=24` load/crop into the `64×64` Nyquist CTA). That recovers **`-25 to -35 ms/step`** at `384²` for `CorrHymba-4D`, `CorrDeltaGrid v3`, and `CorrHyena-4D v2 1:1`!

### Smoking Gun 6 — `2048×8` Wide-Shallow Swept `1792×12` `3/3` in Gen 4B (Never Tested on `CorrHyena-4D`!)
Across **every** Gen 4B family that tested both shapes, `2048×8` won on **BOTH speed AND accuracy**:
- `Hymba`: `2048×8` `0.3642 / 0.6120` (`516` st, `209.8 ms`) beat `1792×12` `0.3600 / 0.6077` (`418` st, `264.8 ms`) — **`+0.42` Prim, `+0.43` CustM, `26%` faster**!
- `DeltaGrid v2`: `2048×8` `0.3415 / 0.5853` (`652` st, `156.8 ms`) beat `1792×12` `0.3311 / 0.5831` (`590` st, `177.4 ms`) — **`+1.04` Prim, `13%` faster**!
- `DualScale`: `2048×8` `0.3205 / 0.5631` (`432` st, `242.3 ms`) beat `1792×12` `0.3032 / 0.5513` (`331` st, `321.1 ms`) — **`+1.73` Prim, `+1.18` CustM, `33%` faster**!

Adding `corr4d_v2_2048_l8_1to3` (exact power-of-2 `d_model=2048`, `16` heads, `d_ff=7680`, `48` mats = `6/GPU` `1.0000×` sharding, `33%` fewer FA/Hyena launches!) alongside `corr4d_v2_1792_l12_1to3` gives `CorrHyena-4D` a massive B300 throughput multiplier.

---

## 3. Shared Gen 5 Reusable Building Blocks (CPU Unit-Tested at `384²` & `512²`)

All 5 shared modules below have been **prototype-tested on CPU** across both `384×384` and `512×512` inputs with simultaneous pathological edge cases (`1-pixel tiny prompt`, `all-zero empty prompt`, and `all-ones full-frame prompt`), passing exact forward/backward finite-gradient assertions with zero NaNs.

### 3.1 `AllPairsAnchorCostVolumeV2(feat_dim=192, use_dual_softmax_cycle=True)`
Drop-in upgrade to [AllPairsAnchorCostVolume](file:///home/catid/second/src/second_opt/vos/models.py#L5350-L5402) (preserves v1 class untouched for Gen 4 backward compatibility):

1. **Dustbin-Augmented All-Pairs Softmax (SuperGlue/LightGlue Occlusion Sink):**
   - Learnable scalar `dustbin_cos` (init `0.35`, clamped `[-0.5, 0.95]`, `_no_weight_decay=True`) appends a single `(N+1)`-th column `z_dust = dustbin_cos * scale` to `sim ∈ R^{B×T×N×N}`:
     $$A_{\text{ext}} = \operatorname{softmax}\!\big([\text{sim},\; z_{\text{dust}}],\, \text{dim}=-1\big),\quad A = A_{\text{ext}}[\dots, :N],\quad p_{\text{dust}} = A_{\text{ext}}[\dots, N:]$$
   - When an object disappears (`SA-V`, `LVOS_v2`), unmatched pixels route probability mass into `p_dust → 1` instead of hallucinating noisy background matches!
   - Normalized displacement `u_flow = (A @ coords) / (1 - p_dust).clamp_min(1e-4) - coords` prevents the dustbin from shrinking displacement vectors toward `(0, 0)`.
2. **Exact FG-vs-BG Distractor Margin (Fixes `models.py:5399`):**
   - Using `m0_2ch = _dual_area_max_prompt(prompt_mask, Hp, Wp)` (`[area, max]`), define `fg_bool = (m0_max > 0.05)` (`1 px`-safe!) and `bg_bool = ~fg_bool`, with empty-set guards `has_fg`, `has_bg`:
     $$s_{\text{fg}}^{\max}(t,i) = \max_{j \in \text{FG}} \cos(\phi_{t,i}, \phi_{0,j}), \qquad s_{\text{bg}}^{\max}(t,i) = \max_{j \in \text{BG}} \cos(\phi_{t,i}, \phi_{0,j}), \qquad m_{\text{fg-bg}} = s_{\text{fg}}^{\max} - s_{\text{bg}}^{\max}$$
3. **Tiny-Object-Safe FG-Only Soft Flow `u_fg_flow (2 ch)`:**
   - `attn_fg = softmax(sim.masked_fill(~fg_bool, -1e4), dim=-1)` → `u_fg_flow = attn_fg @ coords - coords` (zeroed when `~has_fg`). Even a single `16×16` FG patch out of `1024` generates an undiluted pointing vector!
4. **Mutual-Match Cycle Confidence `p_cycle (1 ch)` (`use_dual_softmax_cycle=True`):**
   - Free reverse softmax `A_rev = softmax(sim, dim=-2)` → `p_cycle = (A * A_rev).sum(dim=-1, keepdim=True)`. Directly suppresses one-to-many background distractor collapses (`bop_industrial`, `dancetrack`, `mosev2`).
5. **Direct Per-Frame Occlusion Summary `occ_stats ∈ R^{B×T×8}` (Fed into `occ_head`):**
   - `[max_hw(s_fg_max), top8_mean(s_fg_max), max_hw(fg_bg_margin), top8_mean(fg_bg_margin), max_hw(p_warp_max), mean_hw(p_warp_area), max_hw(p_cycle), mean_hw(p_dust)]`.
6. **Zero-FLOP `R5-4` Hook (`return_sim: bool = False`):**
   - Optionally returns raw `sim` so `@recipe-researcher`'s `R5-4` free-transpose bidirectional cost-volume aux loss (`#409`) supervises both `anchor_cv_in` and `anchor_cv_mid` with `0.00` extra matmul FLOPs!
7. **Compatibility with `#410` (P1-A) Flash-Style Triton Kernel:**
   - All single-pass streaming terms (`p_warp, f_warp, u_flow, u_fg_flow, fg_bg_margin, s_fg_max, s_bg_max, p_dust`) fuse into `@sys-perf-architect`'s single-pass `BLOCK_Q=64, BLOCK_K=64` Flash kernel with only 2 extra FP32 register accumulators (`m_fg, m_bg`) + 1 dustbin scalar per row. When `use_dual_softmax_cycle=True` or `return_sim=True` at `N=1024`, the exact PyTorch/Triton two-pass path executes in `< 1.2 ms`.

**Output channels:** `p_warp(2) + f_warp(C) + u_flow(2) + u_fg_flow(2) + fg_bg_margin(1) + s_fg_max(1) + s_bg_max(1) + p_dust(1) + p_cycle(1)` = **`11 + C` dense channels** + `occ_stats(8)`.

### 3.2 `AdjacentFrameCostVolume(feat_dim=192, radius=3, out_dim=256, bidir=False)`
Upgrades [Local4DCorrelationBlock](file:///home/catid/second/src/second_opt/vos/models.py#L5405-L5437) for **RAFT-style explicit `t → t-1` adjacent-frame motion tracking** at **both input AND mid-trunk `L//2`**:
- Reuses the exact `c2d ∈ R^{(B·T) × 49 × Hp × Wp}` correlation map (built by `#410` P0-B's fused Triton 4D kernel in `~0.20 ms` — **zero `616 MB` clone, zero `M=1` GEMV, zero atomic backward**!) to compute **4 explicit zero-FLOP motion scalars** alongside `e_motion (out_dim)`:
  - Soft adjacent flow `u_adj = sum_k softmax(c2d * scale_adj)_k · offset_grid_k` (`2 ch`, normalized `[-1, 1]` over `7×7`),
  - Peak adjacent match confidence `s_adj_max = top1(c2d)` (`1 ch`),
  - Local match sharpness `s_adj_mrg = top1(c2d) - top2(c2d)` (`1 ch`).
- **Optional `bidir=True` (`(t-1 → t)` + `(t+1 → t)`):** Once `#410` P0-B Triton kernel lands (`0.20 ms/pass`), setting `bidir=True` averages/fuses forward + backward `4D` correlation (`+0.20 ms`, zero extra MLP params if `c2d_avg` or `+4` forward flow scalars `u_adj_fwd, s_adj_fwd`), directly cutting `DAVIS17` `-18.8 pt` temporal drift and bridging single-frame occlusions! Keep `bidir=False` default in PyTorch fallback, flip `True` once P0-B Triton lands.

### 3.3 `MidTrunkDualCorrBlock(d_in, c_mid=192, radius=3, out_dim=192)`
Injected after Block `L//2 - 1` (Block `5` in `L=12`, Block `3` in `L=8`, or Stage `1` in `CorrDeltaGrid v3`) where features carry full global spatiotemporal semantics:
1. `phi_mid = mid_to_corr(mid_q_norm(x))` (`d_in → 192`).
2. Runs **both** `anchor_cv_mid(phi_mid, prompt_mask)` (**KEEPING `f_warp_mid` (`192 ch`)!**) AND `adj_corr_mid(phi_mid)` (`e_adj_mid (192) + adj_aux_mid (4)`).
3. Concatenates `[p_warp_m(2), f_warp_m(192), u_flow_m(2), u_fg_flow_m(2), fg_bg_margin_m(1), s_fg_max_m(1), s_bg_max_m(1), p_dust_m(1), p_cycle_m(1), e_adj_m(192), adj_aux_m(4)]` = **`399 ch`** → `RMSNorm(399) → Linear(399, d_in, bias=False)` gated by **`tanh(gamma_mid)` initialized at `0.05`** (fixing v1's dead `0.0` cold-start while remaining 100% residual-safe!).
4. Outputs `(x_updated, u_flow_mid, occ_stats_mid[, sim_mid])` — passing the deeply contextualized `u_flow_mid` to the `s=8` decoder skip and `occ_stats_mid` to `occ_head`!

### 3.4 `FlowGuidedS8AnchorCorr(c4=128, c_s8=64, dec_dim=256, r_loc=2)`
Captures `DualScale`'s `0.7156 fred` & `0.792 animaltrack` sub-patch localization **WITHOUT `64×64` cuFFT** (`0` FFTs, `0.132M` params, `~0.9 GFLOPs/clip`, `~1.8–2.5 ms/step`, `~0.18 GB` VRAM):
1. `f_s8 = ConvGNAct(c4=128, c_s8=64, k=3, stride=2, padding=1)(f_s4)` → `phi_s8` (`L2`-normalized `(B, T, 64, 64, 64)`).
2. **Branch A — Unwarped Local `5×5` (`r=2`, `±16 px`) Anchor Corr (`28 ch`):** `[c_loc(25), p_s8_loc(2), loc_max(1)]` against `phi_s8(t=0)` and `_dual_area_max_prompt(prompt_mask, 64, 64)`. Active from Step 0 on tiny drones (`fred`, `4k_drones`, `aot`, `bop_industrial`).
3. **Branch B — Flow-Guided Warped `3×3` (`r=1`) Anchor Corr (`12 ch`):** Bilinearly upsample `u_flow_s16.detach()` (`(B, T, 32, 32, 2)`) → `(64, 64)`, warp `phi_s8(t=0)` & `m0_s8` via `F.grid_sample(align_corners=True)`, run `3×3` local dot-product + soft prompt warp `[c_warp(9), p_s8_warp(2), warp_max(1)]`. Handles arbitrary `0–512 px` displacements (`SA-V`/`LVOS` `MedD0 = 104 px`) at `8 px` precision!
4. **Branch C — Global `s=8` FG/BG Prototype Affinity (`3 ch`):** `[s_fg, s_bg, s_fg - s_bg]` (zero radius limit, `0.05 ms`).
5. **Zero-Init Residual Fusion into Decoder `f8`:** `f8 = f8 + fuse(43 → 64 → dec_dim) + feat_skip(64 → dec_dim)` (both final `1×1` convs zero-initialized!).
- *Note for `384²` `prog_res`:* Resolution-agnostic — works identically on `48×48` (`384²`) and `64×64` (`512²`) with zero shape assumptions!

### 3.5 `SobelBoundaryConvexUpsample2x(d2=64, scale=2)` (BiRefNet/Sobel High-Freq Boundary Branch)
Upgrades [HybridS2ConvexUpsample2x](file:///home/catid/second/src/second_opt/vos/models.py#L1746-L1779) (`+0.032M` params, `~0.6 ms/step`, **zero `512×512` learned convolutions**):
1. Compute luma `Y = 0.299R + 0.587G + 0.114B` at full `H×W` (`512²`), apply frozen `3×3` Sobel `(G_x, G_y)`, `|∇Y|`, and Laplacian `ΔY` (`4` fixed high-freq edge maps).
2. **`F.pixel_unshuffle(edges_4, 2)` → `(N, 16, H/2, W/2)`**: packs EVERY exact `512²` sub-pixel edge gradient into the `256×256` feature grid (`4×` less HBM traffic than running convs at `512²`!).
3. Concatenate `f2_e = cat([f2 (64), edges_s2 (16)])` (`80 ch`) into:
   - Stabilized `3×3` convex weight network (`ConvGNAct(80, 64, k=3) → Conv2d(64, 36, k=1)`, `std=0.002, bias[4]=2.0`) — compatible with `#410` P2 fused Triton convex upsample!
   - Zero-init high-freq sub-pixel logit residual: `ConvGNAct(80, 32, k=3) → Conv2d(32, 4, k=1) → pixel_shuffle(2)` gated by `tanh(gamma_edge)` (`init = 0.0`). At step 0, output is bit-identical to `HybridS2ConvexUpsample2x` with zero gradient spike!
- *Synergy with `#409` (`R5-3`):* Note `#409` rejected a *Sobel L1 loss* (gradient bomb on tiny masks) and adopted *Boundary-Band Tversky loss*; using Sobel as a **fixed normalized input feature** inside `SobelBoundaryConvexUpsample2x` has bounded `O(1)` activations and pairs cleanly with `R5-3`'s Boundary-Band Tversky loss!

### 3.6 `SimpleFPNSkipDecoderV2` (Multi-Scale `s16+s8` Aux + Direct `occ_stats` Head)
Extends [SimpleFPNSkipDecoder](file:///home/catid/second/src/second_opt/vos/models.py#L1782-L1911) cleanly via opt-in flags (`use_s8_anchor_corr`, `use_sobel_boundary`, `occ_stats_dim=16`, `use_s8_aux=True`):
- After `f8 = up16_8(interp_2x(f16))`, applies `FlowGuidedS8AnchorCorr(f8, f_s4, prompt_mask, u_flow_s16, B, T)`.
- **3-Level Multi-Scale Deep Supervision (`return_aux=True`):** Emits `[aux_s16_tap1 (32×32), aux_s16_tap2 (32×32), aux_s8_corr (64×64)]` — giving `FlowGuidedS8AnchorCorr` crisp `64×64` supervision directly through `VOSLoss v2`'s existing `aux_mask_logits` loop ([train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L2066))!
- **Cost-Volume-Informed `occ_head`:** Concatenates `[GAP(f16), GMP(f16), occ_stats_in (8), occ_stats_mid (8)]` (`dec_dim*2 + 16 = 528 → 128 → 1`) — directly giving `occ_head` exact FG similarity peaks, FG-BG distractor margins, dustbin mass, and cycle confidence!

### 3.7 `ResFormer v0_resid` Wiring in `VOSHybridBlock` & Optional `MHC2ResidualMix`
- **`ResFormer v0_resid` (`~18 LOC` in `VOSHybridBlock`, default `True` in Gen 5):** [FlashAttention3D.forward](file:///home/catid/second/src/second_opt/vos/attention_3d.py#L719-L791) ALREADY implements `return_kv=True`, `v0_resid`, and per-head `v_resid_lambda`! Adding `use_value_resid: bool = False` to `VOSHybridBlock` (`v_resid_logit = nn.Parameter(torch.full((n_kv_heads,), -1.5))`, `_no_weight_decay=True`) lets `CorrHyena4DV2` and `CorrDeltaGridV3` capture `v0` at the **first `"A"` block** and blend it into every subsequent `"A"` block for **`< 200` scalar params and `< 0.4 ms/step`** — preserving crisp `t=0` prompt/appearance values all the way to Block `L-1`!
- **`MHC2ResidualMix` (Opt-in Ablation Toggle `use_mhc2: bool = False`):** Exact 2-stream closed-form doubly-stochastic Manifold-Constrained Hyper-Connection (`[[1-p, p], [p, 1-p]]`, `p = sigmoid(swap_logit)` init `-3.0`, spectral norm strictly `1.0`, zero Sinkhorn iterations, `5` scalars/block, `~3–5 ms/step`, `+1.2 GB` VRAM). Unlike $n=4$ `mHC` (`+3.8 GB` VRAM, `+14 ms`), `mHC-2` is lean enough to test in **1 isolated `120 s` Gen 5B ablation slot** on `CorrHyena-4D v2` before deciding whether to enable it in `600 s`!

---

## 4. The 4 Generation 5 Architectures (`5` Concrete `~400M` CPU-Verified Presets)

### 4.1 Master Verification Table (100% CPU-Verified via `build_sharding_plan(world_size=8)` & `okls._compute_block_split(d, 1024)`)

| # | Preset Name | Family | `d × L` (`d_ff`) | Pattern | Total / Tier-1 Mat (`%`) | Aux | `n_mat` (`per GPU`) | **8-GPU Sharding (`c / n`)** | **`MXFP8` Dims & `M384/M512`** | `OKLS(1024)` Splits | `GF512 / GF384` | Proj `ms` Pre / **Post-`#410`** (`cl/s`) | Proj `600 s` St |
|---:|---|---|---|---|---|---:|---:|---|---|---|---|---|---|
| **1A** | **`corr4d_v2_1792_l12_1to3`** | `corr_4d_v2` | `1792×12` (`5376`) | `3H:9A` (`1:3`) | **`395.32M` / `385.35M` (`97.48%`)** | `9.96M` | `72` (`9–9`) | **`1.0000× / 1.0000×`** | **100%** (`18464 / 32800`) | `1792:(2,896)`, `5376:(6,896)` | `10,697 / 4,949` | `192 /` **`160 ms`** (`200`) | **`~3,750`** |
| **1B** | **`corr4d_v2_2048_l8_1to3`** | `corr_4d_v2` | `2048×8` (`7680`) | `2H:6A` (`1:3`) | **`396.56M` / `385.88M` (`97.31%`)** | `10.68M` | `48` (`6–6`) | **`1.0000× / 1.0000×`** | **100%** (`18464 / 32800`) | `2048:(2,1024)`, `7680:(8,960)` | `9,667 / 4,624` | `172 /` **`142 ms`** (`225`) | **`~4,220`** |
| **1C** | **`corr4d_v2_2048_l8_1to1`** | `corr_4d_v2` | `2048×8` (`7680`) | `4H:4A` (`1:1`) | **`396.78M` / `385.88M` (`97.25%`)** | `10.90M` | `48` (`6–6`) | **`1.0000× / 1.0000×`** | **100%** (`18464 / 32800`) | `2048:(2,1024)`, `7680:(8,960)` | `8,581 / 4,283` | `176 /` **`138 ms`** (`232`) | **`~4,350`** |
| **2** | **`corrhymba_2048_l8_cla2`** | `corr_hymba_4d` | `2048×8` (`8192`) | `8×(H1024∥A1024)` | **`397.22M` / `385.88M` (`97.14%`)** | `11.34M` | `64` (`8–8`) | **`1.0000× / 1.0000×`** | **100%** (`18464 / 32800`) | `1024:(1,1024)`, `2048:(2,1024)`, `8192:(8,1024)` | `8,583 / 4,285` | `198 /` **`156 ms`** (`205`) | **`~3,850`** |
| **3** | **`corrdelta_v3_2048_l8_1to3`** | `corr_delta_v3` | `512×4 ↔ 2048×8` (`7168`) | `4H_hi ↔ 2H:6A_lo` | **`399.72M` / `385.88M` (`96.54%`)** | `13.85M` | `80` (`10–10`) | **`1.0000× / 1.0000×`** | **100%** (`4640 / 8224`) | `512:(1,512)`, `1024:(1,1024)`, `2048:(2,1024)`, `7168:(7,1024)` | **`1,926 / 1,031`** | `155 /` **`125 ms`** (`256`) | **`~4,800`** |

> **Every single preset** satisfies: `395–400M` total params, **`96.54%–97.48%` Tier-1 matrix share**, exact **`1.0000×` cubic / `1.0000×` numel 8-GPU ZeRO-1 sharding**, **100% MXFP8 alignment at BOTH `384²` and `512²`** (`n_prefix = 4 PromptAnchors + 4 Registers = 8` → `M % 32 == 0, M >= 4096`), exact `OKLS(1024)` block splits, and **`2,3,5`-smooth FFT dimensions**!

---

### 4.2 Architecture 1 — `CorrHyena-4D v2` (`family="corr_4d_v2"`, `CorrHyena4DV2`)

**Core Thesis:** Eliminate all 6 forensic bottlenecks of Gen 4B `#1` (`0.4253 / 0.6671`) while adding a high-throughput **`2048×8`** wide-shallow flagship (`1B`/`1C`) alongside the deep **`1792×12`** evolution (`1A`).

```mermaid
flowchart TD
    IN["frames_rgb (B,T,3,H,W) + prompt_mask (B,1,H,W)"] --> STEM["HighResBoundaryStem -> f_s2 (64, H/2), f_s4 (128, H/4)"]
    IN --> PE["PromptPatchEmbed -> x (B,T,Hp,Wp,D)"]
    STEM --> ANC["PromptAnchorTokenizer (4 s4 FG/BG Anchors) + 4 Registers = 8 Prefix Tokens (MXFP8 M%32==0!)"]
    STEM --> CENC["corr_enc (s4 -> s16, c_feat=192)"]
    CENC --> CVIN["AllPairsAnchorCostVolumeV2 (t->0: FG-BG margin, dustbin, u_fg_flow, p_cycle, occ_stats_in)"]
    CENC --> ADJIN["AdjacentFrameCostVolume (t->t-1: 4D corr + explicit u_adj, s_adj)"]
    CVIN --> PROJIN["RMSNorm(463) -> Linear(463,D) * tanh(gamma_in=0.1)"]
    ADJIN --> PROJIN
    PE --> ADDIN["x = x + corr_in"]
    PROJIN --> ADDIN
    ADDIN --> B1["Blocks 0 .. L/2-1 (HyenaND-2D1D + 2DS-RoPE FA + ResFormer v0_resid)"]
    ANC --> B1
    B1 --> MID["MidTrunkDualCorrBlock (L/2: Deep t->0 w/ f_warp + Deep t->t-1 4D corr, gamma_mid=0.05)"]
    MID --> B2["Blocks L/2 .. L-1 (with v0_resid from first A block)"]
    B2 --> DEC["SimpleFPNSkipDecoderV2 (4 taps -> f16 -> f8)"]
    MID -- "u_flow_mid (32x32)" --> S8["FlowGuidedS8AnchorCorr (s8 64x64: local 5x5 + flow-warped 3x3 + FG/BG proto, ZERO cuFFT!)"]
    STEM -- "f_s4" --> S8
    S8 --> DEC
    CVIN -- "occ_stats_in (8)" --> OCC["occ_head (528 -> 128 -> 1)"]
    MID -- "occ_stats_mid (8)" --> OCC
    DEC --> S4["DualPathS4PromptSkip -> fuse_s4 -> fuse_s2"]
    S4 --> SOB["SobelBoundaryConvexUpsample2x (512² luma Sobel/Lap unshuffled -> 256² convex + edge resid)"]
    SOB --> OUT["mask_logits (B,T,1,H,W) + occ_logits (B,T,1) + aux [s16, s16, s8]"]
```

**Exact Presets (`VOS_PRESETS` entries):**
- **`corr4d_v2_1792_l12_1to3`** (`395.32M`, `97.48%` mat, `72` mats = `9/GPU`, `1.0000×/1.0000×`):
  - `family="corr_4d_v2"`, `d_model=1792`, `n_layers=12`, `d_ff=5376`, `mlp_type="relu2"`, `head_dim=128`, `layer_pattern=_pattern_1to3(12)` (`3H:9A`), `spatial_temporal_mode="2d_plus_1d_bidir"`, `kernel_groups=224`, `short_conv_mode="separable"`, `film_mode="none"`, `rope_mode="2d_spatial"`, `fov_norm_rope=True`, `num_registers=4`, `delta_num_anchors=4` (**`n_prefix=8`**!), `corr_feat_dim=192`, `corr_out_dim=256`, `corr_mid_dim=192`, `corr_radius=3`, `corr_mid_requery=True`, `corr_mid_adj=True`, `corr_dustbin=True`, `corr_dual_softmax_cycle=True`, `use_value_resid=True`, `use_s8_anchor_corr=True`, `use_dual_path_s4=True`, `use_s2_convex_up=True`, `use_sobel_boundary=True`, `use_s8_aux=True`, `use_mhc2=False`.
- **`corr4d_v2_2048_l8_1to3`** (`396.56M`, `97.31%` mat, `48` mats = `6/GPU`, `1.0000×/1.0000×`):
  - Same as above with `d_model=2048`, `n_layers=8`, `d_ff=7680`, `layer_pattern=_pattern_1to3(8)` (`2H:6A`), `kernel_groups=256`.
  - **Expected star performer in `600 s`:** `33%` fewer FA/Hyena launches than `1792×12`, `-10%` FLOPs, `-10 GB` activation VRAM (`~46 GB`), and **`~4,220` steps in `600 s`** post-`#410`!
- **`corr4d_v2_2048_l8_1to1`** (`396.78M`, `97.25%` mat, `48` mats = `6/GPU`, `1.0000×/1.0000×`):
  - Same as `1B` with `layer_pattern=_pattern_1to1(8)` (`4H:4A`). Directly exploits Gen 4B's finding that `1:1` won `#1 LVOS_v2 (0.375)`, `#1 reapJ (0.253)`, `#1 fred (0.663)`, `#1 4k_drones (0.702)`, `#1 burst (0.727)` and is **faster** than `1:3` at `512²` (and at `384²` once the `FH<=64` Nyquist fix lands!).

**Exact `partition_vos_model` & `FP8` Contract:**
- `iter_matrix_blocks()` yields `[(i, f"blocks.{i}", blk) for i, blk in enumerate(self.blocks)]` — identical to `CorrHyena4D`, so `partition_vos_model` and `convert_vos_trunk_to_fp8` work out-of-the-box with **zero changes**, converting `72/72` (`1A`) or `48/48` (`1B`/`1C`) trunk linears to `MXFP8`!
- **Aux Bucket Note (`#399` / `#410` P1-B):** Keep `corr_mid_dim = corr_feat_dim = 192` and `corr_mid_out_dim = 256` (optional: matching `corr_out_dim=256` adds only `+0.07M` aux params while **merging `local_4d_corr` and `adj_corr_mid` into the EXACT SAME `aux_conv_normuon` shape bucket**, cutting unique aux buckets!). Let's default `corr_mid_out_dim = 256` in implementation for bucket consolidation (`+0.07M` params → `395.39M / 396.63M`).

---

### 4.3 Architecture 2 — `CorrHymba-4D` (`family="corr_hymba_4d"`, `CorrHymba4D`)

**Core Thesis:** In Gen 4B, `HymbaVOS 2048×8` (`g4b_2`) beat `G3-0` on Custom Macro (`0.6120` vs `0.6019`, `fred 0.577` vs `0.181`) and `reappear_J` (`0.2083` vs `0.1978`) despite `16%` fewer steps, because EVERY block runs parallel **`HyenaND-2D1D (d_h=1024) || 2DS-RoPE FlashAttention3D (d_a=1024)`** with **`CLA-2`** KV sharing and **`ResFormer v0_resid`**. Yet `HymbaVOS` lacked explicit dense correspondence (`SA-V = 0.269`). Fusing `CorrHyena-4D v2`'s dual-time correspondence + `FlowGuidedS8AnchorCorr` + `SobelBoundaryConvexUpsample2x` directly into `HymbaVOS 2048×8` creates a pure **100% power-of-2 parallel hybrid correspondence trunk**!

**Exact Preset: `corrhymba_2048_l8_cla2`** (`397.22M` total, **`385.88M` (`97.14%`) Tier-1 mats**, `64` mats = `8/GPU`, **`1.0000× / 1.0000×` sharding**, **100% power-of-2 `MXFP8`**, `OKLS(1024): {1024, 2048, 8192}`):
- **Trunk:** `8 × HymbaVOSBlock` (`d_model=2048`, `hymba_d_h=1024`, `hymba_d_a=1024`, `d_ff=8192`, `relu2`, `head_dim=128`, `hymba_cla_stride=2`, `hymba_value_resid=True`, `kernel_groups=128`, `spatial_temporal_mode="2d_plus_1d_bidir"`, `short_conv_mode="separable"`, `rope_mode="2d_spatial"`, `fov_norm_rope=True`).
- **Prefix Tokens:** `4` `PromptAnchorTokens` + `4` `Registers` = **`8`** (`M384 = 18,464`, `M512 = 32,800` → **100% `64/64` trunk matrices hit MXFP8**!).
- **Dual-Time Correspondence Injection:**
  - **Input (pre-Block 0):** `corr_enc` → `AllPairsAnchorCostVolumeV2(192)` + `AdjacentFrameCostVolume(192, r=3, out=256)` → `corr_to_trunk(463 → 2048)` (`tanh(gamma_in=0.1)`).
  - **Mid-Trunk (after Block 3, right on a `CLA-2` consumer boundary before KV-producer Block 4!):** `MidTrunkDualCorrBlock(2048 → 192 → 2048, gamma_mid=0.05)` injects deep semantic `t→0` (`+f_warp`) + `t→t-1` 4D corr immediately BEFORE Block 4 generates fresh `CLA-2` `(K, V)` pairs! (This alignment is crucial: placing `MidTrunkDualCorrBlock` after an odd CLA consumer block means the very next block `idx=4` refreshes the shared KV cache with the newly re-queried semantic correspondence!)
- **Decoder:** `SimpleFPNSkipDecoderV2` with `FlowGuidedS8AnchorCorr`, `DualPathS4PromptSkip`, `SobelBoundaryConvexUpsample2x`, `occ_stats` feed (`16 ch`), and `s16+s16+s8` multi-scale aux.
- **B300 Speed Target:** With `#410` Triton kernels + the 5-line `FH<=64` Nyquist `384²` fix (Smoking Gun 5), `CorrHymba-4D` runs at **`~156 ms/step` blended (`~205 cl/s`)** — **`~3,850` steps in `600 s`** at `~56 GB` VRAM!

---

### 4.4 Architecture 3 — `CorrDeltaGrid v3` (`family="corr_delta_v3"`, `CorrDeltaGridV3`)

**Core Thesis:** In Gen 4B, `DeltaGridHyena v2 2048×8` (`g4b_8`) was our fastest (`152 ms @ 512²`, **`204 cl/s`** in BF16!) and leanest (**`38.8 GB` VRAM** — `20 GB` lower than `CorrHyena-4D`!) architecture, even beating `CorrHyena-4D 1:3` on `fred` (`0.589` vs `0.521`) and `youtube_ugc_4k` (`0.460` vs `0.450`), yet lost `-8.4 pts` Primary ONLY because its `32×32` `hi_stream` had **no explicit `t→0` or `t→t-1` cost volume** and its `lo_trunk` ran in BF16 (`n_prefix=12` missed MXFP8!). `CorrDeltaGrid v3` injects `CorrHyena-4D v2`'s full dual-time matching **directly onto the `32×32` `d_hi=512` residual stream** and unlocks **native `MXFP8`**, delivering **`250+ cl/s` (`~4,800` steps in `600 s`!) at `~43 GB` VRAM**!

```mermaid
flowchart LR
    STEM["Stem s2/s4 + PatchEmbedHi (32x32, d_hi=512)"] --> CIN["32x32 CorrV2 In: AnchorCV2(192) + Adj4D(256) -> Linear(463, 512) [ONLY 0.24M!]"]
    CIN --> DM["DeltaMerge (32x32 -> 16x16, d_lo=2048)"]
    CIN --> S01["Stages 0-1: hi_blocks[0..1] (512) <-> lo_blocks[0..3] (2048, 1H:3A + v0_resid) + bridges[0..1]"]
    DM --> S01
    S01 --> CMID["32x32 MidDualCorr on x_hi (after bridge[1] top-down semantic inject!): 512->192->512 [0.30M!]"]
    CMID --> S23["Stages 2-3: hi_blocks[2..3] (512) <-> lo_blocks[4..7] (2048, 1H:3A + v0_resid) + bridges[2..3]"]
    S23 --> DEC["DeltaGridV2Decoder + BatchedParallelGatedCarry + FlowGuidedS8AnchorCorr + SobelConvex2x + occ_stats"]
```

**Exact Preset: `corrdelta_v3_2048_l8_1to3`** (`399.72M` total, **`385.88M` (`96.54%`) Tier-1 mats**, `80` mats = `10/GPU`, **`1.0000× / 1.0000×` sharding**, **100% `MXFP8`**, `1,926` `GF512` — **`5.5×` fewer FLOPs than `CorrHyena-4D`!**):
- **Streams:**
  - Persistent `32×32` `hi_stream`: `4 × VOSHybridBlock("H", d_hi=512, d_ff_hi=1024, kernel_groups=64, 2d_plus_1d_bidir)` (`8.39M`, `24` Tier-1 mats).
  - Semantic `16×16` `lo_trunk`: `8 × VOSHybridBlock(d_lo=2048, d_ff=7168, relu2, ("H","A","A","A")*2, head_dim=128, kernel_groups=256, 2DS-RoPE, ResFormer v0_resid)` (`369.10M`, `48` Tier-1 mats).
  - `4 × BidirectionalCrossScaleBridge(512 ↔ 2048, scale_ratio=2)` (`8.39M`, `8` Tier-1 mats).
- **MXFP8 Prefix Fix:** `4` `PromptAnchorTokens` + `4` `Registers` = **`8`** (changed from v2's `8 + 4 = 12`!) → `M384 = 4 × (1152 + 8) = 4,640` (`% 32 == 0, >= 4096`), `M512 = 4 × (2048 + 8) = 8,224` (`% 32 == 0, >= 4096`) → **all `80/80` Tier-1 matrices (`lo_blocks`, `hi_blocks`, `bridges`) hit native `MXFP8`!**
- **Why Injecting Cost Volume on `x_hi (d_hi=512)` Is Architecturally Optimal:**
  1. Matching runs at **full `32×32` (`s=16`) precision** — NEVER blurred by `16×16` (`32×32 px`) downsampling!
  2. `corr_to_hi` (`463 → 512`) and `mid_to_hi` (`399 → 512`) cost **`4×` fewer aux parameters** (`0.54M` total vs `2.16M` on `d=2048`), keeping total params `< 400M` and `mat_share = 96.54%`!
  3. Because `MidTrunkDualCorrBlock` runs **right after `bridges[1]`**, `x_hi` has ALREADY received deep `2048`-dim global `16×16` semantic context top-down from `lo_blocks[0..3]`, and `bridges[2..3]` immediately push the sharpened `32×32` correspondence back up to `lo_blocks[4..7]`!
  4. **Bonus Horizon Superpower:** At `~43 GB` peak VRAM (`mbs=4, T=8`), `CorrDeltaGrid v3` has `> 120 GB` VRAM headroom on B300 (`180 GB`), making it our **only** `~400M` family capable of zero-OOM `T=16` or `mbs=8` long-horizon streaming experiments later!

---

### 4.5 Architecture 4 / Bonus Structural Upgrades — Clean Toggle & Ablation Matrix

Rather than bundling every secondary structural change blindly, we expose **5 strictly orthogonal `VOSModelConfig` booleans** on `CorrHyena4DV2` / `CorrHymba4D` / `CorrDeltaGridV3`:

| Toggle Flag | Default in Gen 5 | Extra Params | Latency (`512²`) | Expected `+J&F` (`600 s`) | Verdict & Why |
|---|---:|---:|---:|---:|---|
| `use_value_resid` (`ResFormer v0_resid`) | **`True`** | `< 0.001M` (`~144` scalars) | `+0.3 ms` | `+0.4 to +0.8` | **Default ON.** Already built in `attention_3d.py:769`; fights `bop_industrial` & late-layer appearance washout for free. |
| `use_s8_anchor_corr` (`FlowGuidedS8AnchorCorr`) | **`True`** | `+0.132M` | `+2.0 ms` | `+1.2 to +2.2` (`fred/4k/aot +8–18`) | **Default ON.** Directly closes the `J - F = -0.50 to -0.67` tiny-object gap without `64×64` cuFFT. |
| `use_sobel_boundary` (`SobelBoundaryConvexUpsample2x`) | **`True`** | `+0.032M` | `+0.6 ms` | `+0.4 to +0.9` (`F` & `4K` edges) | **Default ON.** Zero-init `gamma_edge=0`, zero `512²` convs, zero step-1 spike risk. |
| `use_s8_aux` (Multi-Scale `s16+s16+s8` Aux) | **`True`** | `+0.0003M` | `+0.1 ms` | `+0.3 to +0.6` | **Default ON.** Supervises `FlowGuidedS8AnchorCorr` directly at `64×64` via existing `VOSLoss v2` loop. |
| `use_mhc2` (Closed-Form 2-Stream `mHC-2`) | **`False`** | `< 0.001M` (`60` scalars) | `+3.5–5.0 ms` (`+1.2G`) | `+0.2 to +0.7` (net after `-2.5%` steps) | **Opt-in 1-slot Gen 5B ablation.** Must beat `use_mhc2=False` by `>= +0.4 pts` iso-time to earn a `600 s` slot (`v0_resid` already captures much of cross-layer preservation at `10×` lower HBM cost). |

*(Note: Orthogonal frontier mechanisms from `#408` — specifically `PointRend` sparse `512²` boundary MLP (`~55 LOC`, `+1.4 ms`) and `SAMURAI` soft-centroid constant-velocity motion gate (`~40 LOC`, `+0.3 ms`) — compose cleanly on top of `CorrHyena-4D v2` in Gen 5B/5C without altering any trunk matrix shapes or sharding!)*

---

## 5. Recommended Gen 5B (`10 × 120.0 s`) Screen & Gen 5C (`600.0 s`) Showdown Matrix

Every single run in this **10-run `120.0 s` Gen 5B screen** answers a sharp, non-redundant scientific question on locked `R5` + `normuon_v25+conv+polar` + `#410` Triton kernels + `MXFP8(cd=0.10)` + `prog_res=384@0.40`:

| Slot | Run Name | Preset | Key Delta vs Baseline | Exact Scientific Question Answered |
|---:|---|---|---|---|
| **G5-0** | `g5b_0_ctrl_corr4d_v1` | `corr4d_1792_l12_1to3_2d1d` | Gen 4B `#1` control on `R5` + `#410` | Clean apples-to-apples anchor isolating `R5` + `#410` speedups vs Gen 5 archs |
| **G5-1** | **`g5b_1_corr4d_v2_1792_l12`** | **`corr4d_v2_1792_l12_1to3`** | Full `v2` (`1792×12`, `3H:9A`, `n_prefix=8`) | Exact iso-backbone `+J&F` of `CorrHyena-4D v2` over `v1` (`G5-0`)! |
| **G5-2** | **`g5b_2_corr4d_v2_2048_l8_1to3`** | **`corr4d_v2_2048_l8_1to3`** | Wide-Shallow `2048×8` (`2H:6A`) | Does `2048×8` extend its `3/3` Gen 4B sweep to `CorrHyena-4D v2`? |
| **G5-3** | **`g5b_3_corr4d_v2_2048_l8_1to1`** | **`corr4d_v2_2048_l8_1to1`** | Wide-Shallow `2048×8` (`4H:4A` `1:1`) | With `FH<=64` `384²` fix, does `1:1`'s `LVOS/reapJ/fred` edge win overall? |
| **G5-4** | **`g5b_4_corrhymba_2048_l8`** | **`corrhymba_2048_l8_cla2`** | Parallel `H(1024)∥A(1024)` + `CLA-2` | Does parallel `H∥A` + `Corr4D v2` beat sequential `1:3`/`1:1` on CustM & `reapJ`? |
| **G5-5** | **`g5b_5_corrdelta_v3_2048_l8`** | **`corrdelta_v3_2048_l8_1to3`** | `32²` Corr `hi` ↔ `16²` DeltaTok `lo` + `MXFP8` | Does `250+ cl/s` + `43G` VRAM `CorrDeltaGrid v3` close the gap via `1.4×` steps? |
| **G5-6** | `g5b_6_v2_no_s8_corr` | `corr4d_v2_2048_l8_1to3` | `use_s8_anchor_corr=False, use_s8_aux=False` | Isolates exact `+J&F` (especially tiny `fred/4k/aot/SA-V`) of `FlowGuidedS8AnchorCorr` |
| **G5-7** | `g5b_7_v2_no_sobel_no_v0` | `corr4d_v2_2048_l8_1to3` | `use_sobel_boundary=False, use_value_resid=False` | Isolates exact combined `+J&F` of `SobelBoundaryConvexUpsample2x` + `ResFormer v0_resid` |
| **G5-8** | `g5b_8_v2_mhc2_ablation` | `corr4d_v2_2048_l8_1to3` | `use_mhc2=True` | Does 2-stream doubly-stochastic `mHC-2` beat `G5-2` iso-time (`>= +0.4 pts`)? |
| **G5-9** | `g5b_9_v2_bidir_adj_corr` | `corr4d_v2_2048_l8_1to3` | `corr_bidir_adj=True` (`t-1↔t↔t+1` w/ P0-B) | Does bidirectional 4D local corr cut `DAVIS`/`SA-V` temporal drift further? |

**Gen 5C (`600.0 s` Mega-Showdown Promotion Rule):** Promote the **top 2 `CorrHyena-4D v2` presets** (`G5-1`/`G5-2`/`G5-3` winners, with winning `G5-6..9` toggles locked in) + **`CorrHymba-4D`** (`G5-4`) + **`CorrDeltaGrid v3`** (`G5-5`) + `G5-0` (`v1`) control across top optimizers (`normuon_v25+conv+polar`, `hyb_norokls_normuon_v2`, `normuon`, `adamw`) with WSD horizon-scaled `wd` (`0.050` @ `~3.8k` st, `0.038` @ `~4.2k–4.8k` st)!

---

## 6. Exact Implementation Checklist & Risk Matrix

### 6.1 Implementation Checklist (`~500 LOC` Total, Zero Breaking Changes to Gen 1–4)

| Step | Owner | File | Exact Changes | Est. LOC |
|---:|---|---|---|---:|
| 1 | `mixer-researcher` | `src/second_opt/vos/hyena_nd.py` | Route `32 < FH <= 64` (e.g. `384²` `FH=48`) into `_triton_rfft2_64_nyq_kernel` / `_triton_irfft2_64_nyq_crop_kernel` (`-25 to -35 ms` at `384²` on `H`-heavy models!). | `~20` |
| 2 | `mixer-researcher` | `src/second_opt/vos/fp8_linear.py` + Triton kernels | Land `#410` P0-A (`pad32(R)` MXFP8), P0-B (Triton 4D local corr), P1-A (Flash-style online `AllPairsAnchorCostVolumeV2` w/ FG/BG margin + dustbin), P2 (Triton `HybridS2ConvexUpsample2x`). | per `#410` |
| 3 | `vos-arch-researcher` | `src/second_opt/vos/models.py` | Add new `VOSModelConfig` fields (`corr_mid_dim=192`, `corr_mid_out_dim=256`, `corr_mid_adj=True`, `corr_bidir_adj=False`, `corr_dustbin=True`, `corr_dual_softmax_cycle=True`, `use_value_resid=False`, `use_s8_anchor_corr=False`, `use_sobel_boundary=False`, `use_s8_aux=False`, `use_mhc2=False` — all strictly backward-compatible defaults!). | `~25` |
| 4 | `vos-arch-researcher` | `src/second_opt/vos/models.py` | Wire optional `use_value_resid` (`v0_resid`, `v_resid_logit`) into `VOSHybridBlock.forward()` (`~18 LOC`) and implement `AllPairsAnchorCostVolumeV2`, `AdjacentFrameCostVolume`, `MidTrunkDualCorrBlock`, `FlowGuidedS8AnchorCorr`, `SobelBoundaryConvexUpsample2x`, `MHC2ResidualMix`. | `~260` |
| 5 | `vos-arch-researcher` | `src/second_opt/vos/models.py` | Extend `SimpleFPNSkipDecoder` (and `DeltaGridV2Decoder`) with optional `FlowGuidedS8AnchorCorr`, `SobelBoundaryConvexUpsample2x`, `occ_stats` concat into `occ_head`, and `s=8` 3rd aux head (`return_aux=True`). Pass `frames_rgb` into decoder forward (optional kwarg, default `None` for 100% backward compat). | `~65` |
| 6 | `vos-arch-researcher` | `src/second_opt/vos/models.py` | Implement `CorrHyena4DV2`, `CorrHymba4D`, `CorrDeltaGridV3`, register all **5 Gen 5 presets** in `VOS_PRESETS` + 3 tiny debug presets (`debug_corr4d_v2`, `debug_corrhymba`, `debug_corrdelta_v3`), wire into `build_vos_model()`, and expose optional `corr_sims` in `out` dict for `R5-4` (`#409`). | `~210` |
| 7 | `vos-arch-researcher` | CPU + GPU-0 Gate | Verify all 5 presets: (a) `partition_vos_model` 100% coverage & `395–400M` (`>= 96.5%` mats), (b) `build_sharding_plan(world_size=8)` `1.0000×/1.0000×`, (c) `convert_vos_trunk_to_fp8(MXFP8)` `100%` hit at BOTH `384²` & `512²`, (d) 1px / empty / full-frame prompt finite grads, (e) 3-step `torch.compile(dynamic=False)` + `DDP` smoke on GPU 0. | `~40` |

### 6.2 Architectural & Systems Risk Matrix

| Risk | Severity | Root Cause | Concrete Mitigation Built into Spec |
|---|---|---|---|
| **NaN on empty/full/1px prompts in `AllPairsAnchorCostVolumeV2`** | High | `masked_fill(~fg_bool, -1e4)` when `prompt_mask == 0` (e.g. `occ_aug`) or `== 1` | Explicit `has_fg` / `has_bg` guards zeroing `s_fg_max`, `u_fg_flow`, `s_bg_max` whenever mask is degenerate; **already CPU-verified** with simultaneous `1px + empty + full` batch! |
| **Mid-trunk re-query destabilizing early steps (`gamma_mid`)** | Medium | Injecting noisy `L//2` features before trunk stabilizes | `RMSNorm(399)` before `Linear(399, D)` (`std = min(0.02, 1/√399)`) + `tanh(gamma_mid=0.05)` bounds initial perturbation to `<= 5%` while keeping nonzero Step-1 grad (paired with `R5-4` `corr_aux` supervision!). |
| **`FlowGuidedS8AnchorCorr` `u_flow` feedback loop** | Medium | Backpropping noisy `s=8` `grid_sample` gradients into `s=16` `u_flow` early in training | **Explicit `.detach()` on `u_flow_s16`** inside `FlowGuidedS8AnchorCorr` (`u_flow_s16` is trained cleanly by trunk + `R5-4` `corr_aux`, while Branch A unwarped `5×5` + Branch C global prototypes train `s8_enc` from Step 0!). |
| **`torch.compile` graph breaks or `dynamic=True` slowdown** | Medium | `F.grid_sample` / dynamic `384²→512²` shapes | Keep `@torch._dynamo.disable` on `_get_coords` cache only; compile `blocks` and `stem/corr_enc/decoder` with **`dynamic=False`** (`#410` P2 — only 2 static shapes `384²` and `512²`, persistent cache). |
| **`aux_conv_normuon` launch overhead from added corr layers** | Low | Extra unique 2D/4D shapes in `aux_decay` | Match `corr_mid_out_dim = corr_out_dim = 256` & `corr_mid_dim = corr_feat_dim = 192` + `#410` P1-B zero-padded Super-Buckets + CUDA Graph capture (`opt_aux_ms -> ~1.2 ms`). |
| **`CorrHymba-4D` / `CorrDeltaGrid v3` slow Stage-1 `384²`** | Medium | `FH = 48` missing `_triton_rfft2_64_nyq_kernel` | Step 1 `~20-LOC` `32 < FH <= 64` Nyquist routing fix in `hyena_nd.py`; fallback if delayed: run `CorrHymba-4D` with `prog_res_frac=0.0` (native `512²` was already faster than `384²` on `g4b_1`!). |
| **`mHC-2` VRAM / bandwidth overhead** | Low | Double residual stream activation writes | Strictly gated behind `use_mhc2=False` default; tested in 1 isolated Gen 5B slot (`G5-8`) with hard `>= +0.4 pt` iso-time promotion gate. |
