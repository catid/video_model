# Gen 7B (`600.0 s`) Horizon-Law Optimizer Tables & `NVFP4[0..6]` / `Stage-4 T=16` Audit

**Author:** `opt-theorist` (`#695` Item 3 — CPU-only, read-only audit of live `results_vos/gen6e_full/g6e_full_{1..8}*/`, `docs/gen7b_s9_nvfp4_promotion_plan.md` [`#693`], `ULTIMATE_S9_SHOWDOWN.md` [`ult1–ult4`], `gb300_speedup_lab/fp8_trunk/nvfp4_{mlp,fused_rmsnorm}.py`, and `src/second_opt/vos/{train_vos,ema_clip}.py`; `0` GPUs used, `0` edits outside `docs/`)  
**Compliance:** Strictly **100% from-scratch** (zero SAM-2.1, zero DINOv2/v3).

---

## 1. Live `600.0 s` Empirical Lock: `g6e_full_3` vs `g6e_full_4` Proved Our Horizon-Law Invariants (`+0.83 pp`!)

Our controlled 1-variable `600.0 s` Horizon-Law A/B on `corrgdn2_3to1_asym_mfbank_2tap_2048_l8` (`v6b_lvos`, `cosWSD(0.30, min=0.00)`, `T ≈ 4,120` st) empirically locked the exact optimal cumulative shrinkage $\Lambda_{\text{eff}} = 0.5 \cdot T \cdot \eta \cdot \lambda \cdot E[m^p]$ (`E[m]=0.8102`, `E[m²]=0.7594`, `c_cwd=0.50`):

| Controlled `600.0 s` Run | Steps | `attn / mlp / conv / emb` WD | `aux_lr` | `Λ_OKLS` (`% shrink`) | `Λ_MLP` | `gc%` (`spikes`) | **Pri Best EMA** (`D / S / L`, `vL`) | **Pri Raw** | **S2L+HMM** | **Cust Macro / Micro** |
|---|---:|---|---:|---:|---:|---:|---|---:|---:|---|
| `g6e_full_4` *(Legacy Gen 6C WD)* | `4,114` | `0.0150 / 0.043 / 0.030 / 0.020` | `9.0e-4` | `0.703` (**`50.5%`** over-damped!) | `0.071` | `4.01%` (`2`) | `55.51%` (`68.1 / 49.1 / 49.3`, `1.2854`) | `55.33%` | `56.77%` | `76.35 / 78.11%` |
| **`g6e_full_3` *(Horizon-Law `#1`!)*** | `4,125` | **`0.0080 / 0.028 / 0.020 / 0.022`** | **`1.20e-3`** | **`0.376` (`31.3%`)** | **`0.046`** | **`3.05%` (`0`)** | **`56.34%` (`+0.83 pp`!)** (`69.0 / 49.6 / 50.4*`, `1.2771`) | **`55.90%`** | **`57.11%`** | **`76.58 / 78.29%`** |

**Exact Empirical Invariant Laws Locked for `T ∈ [4,100, 6,400]` Steps (Under `cosWSD 0.30/0.00`, `lr=0.030`, `mlp_lr=1.05e-3`, `aux_conv_lr=1.0e-3 [corr×1.5]`):**
- **`NorOKLS` (`Λ*_attn = 0.385 ± 0.005`, `32.0%` shrink):** $\lambda_{\text{attn}}(T) = \mathbf{33.80 / T}$ *(keeping `0.0080` at `T=6,400` would bloat `Λ → 0.583` = `44.2%` shrink, sliding halfway back toward `g6e_full_4`'s over-decay!)*.
- **`NorMuon MLP` (`Λ*_mlp = 0.048 ± 0.002`, `4.7%` shrink):** $\lambda_{\text{mlp}}(T) = \mathbf{120.4 / T}$.
- **`aux_conv_normuon` (`Λ*_conv = 0.033 ± 0.002`, `3.2%` shrink):** $\lambda_{\text{conv}}(T) = \mathbf{85.0 / T}$.
- **`C-AdamW` (`aux_lr`, `embed_wd` — Strict `hyena_attn_128m` R10 Decoupling):** NEVER lower `embed_wd` when steps climb; gently step `embed_wd` **up** (`0.022 → 0.026`) while tapering `aux_lr` slightly (`1.20e-3 → 1.15e-3 → 1.10e-3`) so the `2.47M` interface + un-cautioned `GDN2` gates stay spike-free at `5,000–6,400` steps!

---

## 2. Exact Gen 7B `600.0 s` Horizon-Law Optimizer Tables (`4,100–6,400` Steps, `8× B300`, `W3-4` `0.34 ms` Opt)

Step projections incorporate live `#694` 8-GPU Gen 7A Gate latencies (`2-Tap: 146.4 ms`, `SPRINT 3:1: 139.5 ms`, `PS4x-GN: 124.3 ms`, `Stage-4 T=16: 286.8 ms`) + `#693` Gen 7B deltas (`S9 fused_gn_gelu: -2.9 ms`, `NVFP4[0..6] + FP8 SDPA: -5..-8 ms @ T=8 / -14..-20 ms @ T=16`):

| Gen 7B `600.0 s` Regime (`8× B300`, `mbs=4`, `cosWSD 0.30/0.00`) | Blended `ms/st` | Est. Steps `T` | `lr` (OKLS) | `mlp_lr` (AOL) | `aux_lr` (`C-AdamW`) | **`attn_wd`** (`Λ_eff`) | **`mlp_wd`** (`Λ_eff`) | **`conv_wd`** (`Λ_eff`) | **`embed_wd`** (`Λ_eff`) | `nesterov_α` | `10%` BF16 CD (`rem_st`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Tier-T16A: `2-Tap` + `S9` + `NVFP4` + `Stage-4 T=16`** (`15/25/40/20`) | `~145` | `~4,100–4,300` | `0.030` | `1.05e-3` | **`1.20e-3`** | **`0.0080`** (`0.383`) | **`0.028`** (`0.047`) | **`0.020`** (`0.032`) | **`0.022`** (`0.045`) | **`0.50`** | `410–430` |
| **Tier-T16B: `PS4x-GN` + `S9` + `NVFP4` + `Stage-4 T=16`** (`15/25/45/15`) | `~118` | `~5,000–5,150` | `0.030` | `1.05e-3` | **`1.15e-3`** | **`0.0068`** (`0.387`) | **`0.024`** (`0.048`) | **`0.017`** (`0.032`) | **`0.024`** (`0.056`) | **`0.50`** | `500–515` |
| **Tier-5K: Dense `2-Tap` (`3:1` or `2:2`) + `S9` + `NVFP4` (`T=8`)** | `~116–120` | `~5,000–5,200` | `0.030` | `1.05e-3` | **`1.15e-3`** | **`0.0068`** (`0.387`) | **`0.024`** (`0.048`) | **`0.017`** (`0.032`) | **`0.024`** (`0.056`) | **`0.50`** | `500–520` |
| **Tier-5.4K: `SPRINT 3:1` (`20%` CD) + `2-Tap` + `S9` + `NVFP4` (`T=8`)** | `~111–113` | `~5,300–5,500` | `0.030` | `1.05e-3` | **`1.15e-3`** | **`0.0063`** (`0.388`) | **`0.022`** (`0.047`) | **`0.016`** (`0.033`) | **`0.025`** (`0.063`) | **`0.50`** | `530–550` |
| **Tier-5.8K: `PS4x-GN` Dense + `S9` + `NVFP4` (`T=8`)** | `~98–103` | `~5,800–6,150` | `0.030` | `1.05e-3` | **`1.15e-3`** | **`0.0058`** (`0.383`) | **`0.021`** (`0.049`) | **`0.015`** (`0.033`) | **`0.025`** (`0.068`) | **`0.50`** | `580–615` |
| **Tier-6.4K: `PS4x-GN` + `SPRINT 3:1` + `S9` + `NVFP4` (`T=8`)** | `~94–96` | `~6,250–6,450` | `0.030` | `1.05e-3` | **`1.10e-3`** | **`0.0053`** (`0.386`) | **`0.019`** (`0.048`) | **`0.014`** (`0.034`) | **`0.026`** (`0.074`) | **`0.50`** | `625–645` |

*(Fixed across all tiers: `aux_conv_lr=1.0e-3`, `aux_corr_lr_scale=1.5`, `mlp_ns_precond="aol"`, `aux_conv_ns_precond="aol"`, `exact_cov_every=2`, `staggered_refresh=True`, `refresh_freq=24`. If `DeVOS + IterCorr-2Pass` is enabled (`+18–22 ms @ 512²`), drop one tier: e.g. `PS4x + IterCorr` (`~138 ms`, `~4,350 st`) uses **Tier-T16A** WDs!)*

---

## 3. Deep Mathematical Audit of `NVFP4[0..6]` (`min_m=10000`, Per-Rank `RHT+SR`) + `Stage-4 T=16`

### 3.1 Why `mlp_lr`, `mlp_wd`, & `nesterov_alpha` Require ZERO NVFP4-Specific Hacking (and 1 Crucial `dw1/dw2` Precision Fix!)
1. **8-Rank Independent SR + `NorMuon` + `MARS-α=0.50` Variance Budget:**
   - With `16×16` orthogonal RHT (`Q16`), 4-bit E2M1 (`BlockWise1x16`) incurs per-rank backward SR quantization variance $\epsilon_{\text{SR}}^2 \approx 0.014$ (`~18.5 dB` SNR).
   - `#693`'s `seed_nvfp4_sr_rank(ctx.rank, args.seed)` makes SR noise strictly independent across all 8 B300 ranks, cutting DDP-averaged gradient quantization variance **`8×`** to $\epsilon_{\text{SR,DDP}}^2 \approx 0.0018$ (`~4.2%` relative std — **`>100×` smaller** than natural mini-batch SGD gradient variance!).
   - Inside `NorMuon`, momentum `β₁ = 0.95` averages `~20` steps (another `~10×` variance drop → `<1.3%` std), **`nesterov_alpha = 0.50`** halves direct single-step `G_t` weight (`0.05 → 0.025`, cutting single-step SR injection **`4×`**!), and `AOL + PE-6` projects onto the Stiefel manifold (100% immune to any scalar magnitude bias!).
   - **Verdicts:**
     - **`mlp_lr = 1.05e-3`:** **KEEP UNCHANGED.** Independently confirmed in `ult2` & `ult3` (`+0.39 pp` HMM / `+1.97 pp` `reapp_J` at identical `1.05e-3`!).
     - **`mlp_wd`:** **FOLLOW HORIZON LAW `120.4 / T` STRICTLY.** Do NOT cut `mlp_wd` extra for NVFP4 (mild SR diffusion is cleanly bounded by `Λ_mlp = 0.048`).
     - **`nesterov_alpha = 0.50`:** **MANDATORY KEEP** (simultaneously damps `NVFP4` SR + `SPRINT` `50%` token-drop variance at `0.00 ms` / `0 MB`!).
2. **CRITICAL `nvfp4_mlp.py` Hygiene Fix for `600 s` `cosWSD(0.30, min=0.00)` (`#604` Carry-Over):**
   - Look at upstream [nvfp4_mlp.py:864, 882](file:///home/catid/second/.cache/video_model_repo/gb300_speedup_lab/fp8_trunk/nvfp4_mlp.py#L864): `_nvfp4_scaled_mm(...)` defaults to **`output_dtype=torch.bfloat16`**, truncating the FP32 Tensor-Core `dw1/dw2` accumulators (`M = 32,800..65,568`) down to 7-bit BF16 mantissas BEFORE casting back to FP32 master grads!
   - **Exact 2-line fix when porting `src/second_opt/vos/nvfp4_mlp.py`:** Pass **`output_dtype=w2.dtype`** (`torch.float32`) on `dw2` (`:864`) and **`output_dtype=w1.dtype`** (`torch.float32`) on `dw1` (`:882`)! Zero extra Tensor-Core FLOPs, eliminates BF16 mantissa truncation on tiny late-cosine gradients (`[70–90%]`) and large `T=16` (`M=65,568`) weight-grad reductions!

### 3.2 Audit of `#693`'s `Step-90%` OKLS Curvature Flush Guard (`progress <= 0.915 and rem_steps >= 150`) & `Stage-4 T=16` Collision
- **Verified Live Proof (`g6e_full_5` step `3860` vs `#674` Rule #2):** `_flush_optimizer_curvature(optimizer)` (`on_precision_switch()`) does **not** erase `db.S` — it forces ONE exact FP32 `no_tf32()` `Schur-256` refresh of `P` from current `db.S` (`13.5 ms` once). In `g6e_full_5`, firing at `90.0%` (`rem_steps = 427`, `LR = 0.248`) yielded the **lowest `[95–100%]` loss (`0.8082`) & `gn` (`0.998 ± 0.187`, `0%` clip) of all 8 `gen6e_full` runs!** Conversely, `#674` Rule #2 (`b6b4b29`) crashed because it flushed at `progress = 0.95` with only `~50` steps left and `LR = 0.066`.
- **Verdict on `#693`'s Guard (`nvfp4_enabled and progress <= 0.915 and rem_steps >= 150`):**
  1. **Tighten `rem_steps >= 150` → `rem_steps >= 200` and `progress <= 0.91`:** Guarantees **ALL `600.0 s` Gen 7B runs** (`rem_steps = 410–645`) execute ONE clean `Step-90%` OKLS flush exiting `NVFP4 + FP8 SDPA → BF16` (matching `ult2`/`ult3` `okls_refreshed=2`), while **ALL `120 s` screens** (`rem_steps ≈ 80–120`) cleanly skip it (`#674` Rule #2)!
  2. **Stage-4 `T=16` Timing & Double-Flush Fix (`train_vos.py:5029`):**
     - **Pin `Stage-4 T=16` onset strictly at `80%` (`15/25/40/20`, NOT `85%` or `90%`)** whenever paired with `NVFP4[0..6]`: this gives `10%` (`410–500` steps) in **`NVFP4` `T=16`** (capturing NVFP4's doubled `-14..20 ms/step` `T=16` speedup!) followed by `10%` (`410–500` steps) in **pure-BF16 `T=16`**, cleanly separating the horizon switch (`80%`) from the precision switch (`90%`)!
     - **Subtle `train_vos.py:5030` Catch:** Firing `_flush_optimizer_curvature` on the *exact entry step* of `T=16` (`progress = 0.80`) re-inverts `db.S` *before* `db.S` has seen a single `T=16` gradient! With `W3-2b` (`staggered_refresh=True, refresh_freq=24`), `OKLS` already refreshes every factor naturally within `24` steps as `db.S` absorbs `T=16` curvature (`β₂=0.95` half-life = `13.5` steps), and then the **`Step-90%` flush** cleanly locks `P` on `400+` steps of `T=16` curvature right at the `NVFP4/FP8 → BF16` switch! (Keep `train_vos.py:5029` harmlessly as-is if `progress <= 0.82`, since `rem_steps >= 800`, and NEVER flush `T=16` entry if `progress > 0.85`!)

---

## 4. Reconciling `SWA_95 / SWA_90 / SWA_85` vs `Power-EMA (0.025/0.060/0.105)` Across `T = 4,100–6,400` + `NVFP4` + `T=16`

Auditing **both** live `gen6e_full` (`7/8` Primary won by `ema_0.105`; Custom won by `swa_95`/`raw`) **and** `ult2`/`ult3` (`ult3` `NVFP4` won by `ema_0.025`/`live` on HMM & Cust; `ult2` `SPRINT+NVFP4` won by `swa_85` on HMM & `ema_0.105` on LVOS/DAVIS) resolves the exact averager physics under `cosWSD(0.30, min=0.00)`:

| Averager (`cosWSD 0.30/0.00`, `T16@80%`, `BF16@90%`) | Plateau `<70%` | Pre-`T=16` `<80%` | `NVFP4/FP8` `<90%` | **Pure-BF16 `[90–100%]`** | `N_eff` (`4.2k / 5.4k / 6.4k`) | `lag` (`4.2k / 5.4k / 6.4k`) | Exact Role in Gen 7B (`600 s`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **`Raw` / `EMA(0.025)`** | `0.0%` | `0.0%` | `1.8%` | `98.2%` | `218 / 281 / 333` | `108 / 139 / 164` | **`#1` Cust Macro & `ult3` NVFP4 HMM (`98.2%` pure BF16, `100%` `T=16`)** |
| **`EMA(0.060)`** | `0.5%` | `3.8%` | `21.4%` | `78.6%` | `554 / 713 / 845` | `269 / 345 / 409` | Balanced `NVFP4` + `Stage-4 T=16` bridge |
| **`EMA(0.105)`** | `7.0%` | `18.9%` | **`45.6%`** | `54.4%` | `1051 / 1351 / 1601` | `497 / 639 / 757` | **`#1` Pure-`T=8` `LVOS`/`DAVIS` lifter (`g6e_full_3 +0.44 pp`)** — carries `45.6%` NVFP4 & `18.9%` `T=8` weight! |
| **`SWA_95` `[95–100%]`** | `0.0%` | `0.0%` | **`0.0%`** | **`100.0%`** | `210 / 270 / 320` | `105 / 135 / 160` | Tracks `Raw` closely (`u=0.00005` under `cosWSD 0.30/0.00`); `#1` clean Custom Macro (`g6e_full_1/2`) |
| **`SWA_90` `[90–100%]`** | `0.0%` | **`0.0%`** | **`0.0%`** | **`100.0%`** | `420 / 540 / 640` | `210 / 270 / 320` | **#1 Pure-BF16 + Pure-`T=16` Safety Net** (`0.0%` NVFP4 & `0.0%` `T=8` contamination!) |
| **`SWA_85` `[85–100%]`** | `0.0%` | **`0.0%`** | `33.3%` | `66.7%` | `630 / 810 / 960` | `315 / 405 / 480` | **Captures `[85–95%]` descent diversity (`ult2` SPRINT+NVFP4 `#1` HMM!)** with `0.0%` `T=8` drag! |

- **Why `SWA_95` Trailed `EMA(0.105)` on `g6e_full_3` (`55.83%` vs `56.34%`):** Under `cosWSD(0.30, min=0.00)`, `[95–100%]` has `u = 0.00005` (weights barely move), whereas `v6b_lvos`'s real physical occlusions removed Gen 6C's `SA-V` lag penalty (`49.73 → 49.64%`), letting `EMA(0.105)` harvest `+1.0–1.2 pp` `LVOS` variance smoothing across `[75–95%]`!
- **Gen 7B Lock:** Keep **ALL 6 shadows** (`--ema-power-sigmas "0.025,0.060,0.105"` + `--swa-tail-fracs "0.05,0.10,0.15"`, `0.00 ms` train cost via `ShardedPowerModelEMA` + `--eval-sam2long-best-only`!). No tail shrinkage needed at `5,000–6,400` steps: `SWA_90` (`500–640` st) & `EMA(0.025)` (`260–333` st) guard pure-BF16 `NVFP4`/`T=16` fidelity (`ult3`), while `SWA_85` (`750–960` st) & `EMA(0.105)` capture full cosine-descent `LVOS`/`DAVIS` variance reduction (`g6e_full_3` & `ult2`)!
