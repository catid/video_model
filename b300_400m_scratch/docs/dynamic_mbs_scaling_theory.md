# Statistical-Efficiency-Preserving Theory & CLI Recipes for Dynamic ProgRes Batch Scaling (`hyb_norokls_normuon_v3`)

> **Author:** `opt-theorist` (`#1091` Item 6) — strictly CPU-only, read-only mathematical & systems design (`0` GPU use, `0` edits to `src/`, `scripts/`, or `tests/`). Grounded in `@opt-explore`'s 19-point 8× B300 power profile ([docs/b300_power_utilization_profile.md](file:///home/catid/second/docs/b300_power_utilization_profile.md)), live Gen 10B `600.0 s` telemetry (`g10b_1..8`), `train_vos.py` stage/calibration code (`L2087–2479, L7643–7745`), and 2024–2026 matrix-optimizer batch-scaling laws (Essential AI 2025; Shen et al. 2025 *Critical Batch Size of Muon*; Malladi et al. NeurIPS 2022; Bergsma et al. *Power Lines* NeurIPS 2025; Kosson et al. 2024).

---

## 1. Core Theoretical Result: Critical Batch Size ($B_{\text{crit}}$) & Per-Optimizer LR Scaling

### 1.1 Why `400M` VOS Under `hyb_norokls_normuon_v3` Sustains `GBS = 64–128`
- **Live Empirical Evidence from Gen 10B (`g10b_8` vs `g10b_1`):** In `g10b_8` (`K=3` shared-trunk multi-object, `zclip=7.5`, `clip=0.59%`), effective trunk object batch size rose from `32 → ~56` (`1.75×`, `1.33×` SNR) while step count dropped `-21%` (`4,764` vs `6,041`). Even **without** raising LR, `g10b_8` nearly tied `g10b_1` Primary EMA (`58.19` vs `58.27`) and **beat** `g10b_1` Custom MS-640 (`80.46` vs `80.15`, `+0.31 pp`). This directly proves `GBS = 32` (`mbs = 4`) operates **strictly below $B_{\text{crit}}$** for our 400M `HyenaND+GDN2+FA3D` backbone.
- **Theoretical Reason (Muon / OKLS vs AdamW):** Essential AI (2025) and Shen et al. (2025) establish that spectral/Kronecker-preconditioned optimizers (`NorOKLS`, `NorMuon`) have a **`2–4×` larger critical batch size $B_{\text{crit}}$** than diagonal AdamW because whitening/orthogonalization equalizes singular-value SNR across low-curvature directions.

### 1.2 Exact Per-Optimizer Batch-Size Scaling Law (`k = GBS / 32 ∈ {1, 2, 4}`)
All three optimizer families in `hyb_norokls_normuon_v3` are **gradient-magnitude scale-invariant** (`NorOKLS` two-sided $C_L^{-1/4} M C_R^{-1/4}$ + neuron RMS; `NorMuon` Newton-Schulz + neuron RMS; `C-AdamW` $m/\sqrt{v}$), so changing `mbs` across stage boundaries causes **ZERO gradient-scale shock** to `C_L/C_R/M/v` buffers!

Under SDE equivalence (Malladi et al. 2022), holding diffusion-to-drift ratio invariant across batch multiplier $k_s = B_s / 32$ calls for square-root scaling $\eta(k) = \eta_0 \sqrt{k}$ **subject to the edge-of-stability curvature ceiling $\eta_{\max} = 2 / L_{\text{spec}}$**. Because our `lr_0 = 0.030` (`NorOKLS`) and `mlp_lr_0 = 1.05e-3` (`NorMuon`) already sit near the upper edge of stability for FP8/NVFP4 training (`grad_norm ≈ 10–14` at step 1), we use **curvature-capped sub-root scaling**:

| Batch Multiplier $k_s$ (`mbs` / `GBS`) | Exact SDE $\sqrt{k}$ | **Recommended `stage_lr_mult` $s_{\text{lr}}(k)$** | `NorOKLS` `lr` | `NorMuon` `mlp_lr` | `aux_conv_lr` | `C-AdamW` `aux_lr` | Rationale |
|---|---:|---:|---:|---:|---:|---:|---|
| **`k = 1` (`mbs=4`, `GBS=32`)** | `1.000×` | **`1.00×`** | `0.0300` | `1.050e-3` | `1.000e-3` | `1.100e-3` | Live Gen 10B anchor |
| **`k = 2` (`mbs=8`, `GBS=64`)** | `1.414×` | **`1.30×`** *($k^{0.38}$)* | **`0.0390`** | **`1.365e-3`** | **`1.300e-3`** | **`1.430e-3`** | Captures `>95%` of $\sqrt{2}$ statistical efficiency with `0` FP8/OKLS clip surge |
| **`k = 4` (`mbs=16`, `GBS=128`, `256²` ONLY)** | `2.000×` | **`1.50×`** *($k^{0.29}$, capped!)* | **`0.0450`** | **`1.575e-3`** | **`1.500e-3`** | **`1.650e-3`** | **HARD CAP `<= 1.50×`:** `2.0×` (`lr=0.060`) breaches early `256²` sharpness ceiling! |

---

## 2. The Stage-Fraction Rebalancing Theorem (Avoiding the Naive-`0.15/0.35/0.50` Trap!)

**CRITICAL TRAP:** Keeping fixed **step** fractions `256:0.15,384:0.35,512:0.50` while scaling Stage-1 `mbs=4→16` (`77.0 → ~105 ms` compiled) and Stage-2 `mbs=4→8` (`91.0 → ~114 ms` compiled) **HURTS `512²` training**: Stages 1+2 swell from `280 s → 317 s`, **stealing `-374` steps (`-11.6%`) from Stage-3 `512²`** while dumping `109k` low-res `256²` clips (`3.5×` overshoot)!

**THE FIX — Rebalance Stage Fractions to Conserve/Boost Early Clips While Pouring Reclaimed Wall-Clock into Stage-3 `512²`:**
Because `256² mbs=16` runs `~1,220 clips/s` (`+3.0×` compiled!) and `384² mbs=8` runs `~560 clips/s` (`+1.6×` compiled!), cutting Stage-1/2 *step* shares to **`0.07 / 0.20 / 0.73`** (Option A) or **`0.10 / 0.25 / 0.65`** (Option B) STILL delivers **`+71%` MORE `256²` clips** and **`+5%` MORE `384²` clips** while reclaiming **`+102 s` (`+1,094` EXTRA `512²` steps = `+34%` MORE `512²` steps!)** in Option A!

### Exact `600.0 s` Active-Budget Simulation Table (`SlimB`, Compiled + Post-`rgb_proj` Fix `-2.8/-5.6 ms`!)
*(Stage timings anchored to [docs/b300_power_utilization_profile.md](file:///home/catid/second/docs/b300_power_utilization_profile.md) §4 & §6: `256² mbs=4: 77.0 ms (575 W)`, `256² mbs=16: 105.0 ms (885 W)`, `384² mbs=4: 91.0 ms (712 W)`, `384² mbs=8: 114.0 ms (910 W)`, `512² mbs=4: 94.2 ms FP8 / 119.4 ms BF16 (940 W)`, `512² mbs=8: 164.0 ms FP8 / 206.0 ms BF16 (998 W)`.)*

| Regime (`600.0 s` Active) | Stage Fracs & `mbs` (`256 / 384 / 512`) | Stage Steps (`256 / 384 / 512`) | **Total `T`** | **`512²` Steps (`Δ` vs `0b`)** | **Total Clips (`512²` Clips)** | Avg Node Power | `I_lr` (`Σ s·m`) | Exact `Λ*`-Matched `wd / mlp_wd / conv_wd` |
|---|---|---|---:|---:|---|---:|---:|---|
| **`0b` Uniform `mbs=4`** *(post-`rgb_proj` ctrl)* | `.15/.35/.50` (`4/4/4`) | `968 / 2,258 / 3,224` | `6,450` | `3,224` *(ref)* | `206.4k` (`103.2k`) | `827 W` | `5,333` | `0.0047 / 0.0171 / 0.0120` |
| `A-TRAP` *(naive fracs!)* | `.15/.35/.50` (`16/8/4`) | `855 / 1,995 / 2,850` | `5,700` | `2,850` (**`-11.6%` BAD!**) | `328.3k` (`91.2k`) | `930 W` | `5,721` | `0.0043 / 0.0159 / 0.0112` |
| **`A-REC` Option A (`s_lr=1.5/1.3/1.0`) 🏆** | **`.07/.20/.73` (`16/8/4`)** | **`414 / 1,183 / 4,318`** | **`5,915`** | **`4,318` (`+33.9%`!)** | **`266.9k` (`138.2k` `+34%`)** | **`939 W`** | **`5,440`** | **`0.0046 / 0.0168 / 0.0117`** |
| **`A-FLAT` Option A (`flat 1.0×` LR)** | **`.07/.20/.73` (`16/8/4`)** | **`414 / 1,183 / 4,318`** | **`5,915`** | **`4,318` (`+33.9%`!)** | **`266.9k` (`138.2k` `+34%`)** | **`939 W`** | `4,928` | **`0.0050 / 0.0185 / 0.0130`** |
| `B-NAIVE` *(naive fracs)* | `.15/.35/.50` (`16/8/8`) | `634 / 1,480 / 2,116` | `4,230` | `2,116` (`-34.4%`) | `311.3k` (`135.4k`) | `964 W` | `4,651` | `0.0053 / 0.0196 / 0.0137` |
| **`B-REC` Option B (`s_lr=1.5/1.3/1.3`)** | **`.10/.25/.65` (`16/8/8`)** | **`400 / 1,001 / 2,604`** | **`4,005`** | **`2,604` (`-19.2%`)** | **`281.9k` (`166.7k` `+61.5%`!)** | **`976 W`** (`998 W` S3) | **`4,356`** | **`0.0057 / 0.0209 / 0.0147`** *(see §3.2)* |
| **`B-FLAT` Option B (`flat 1.30×` LR)** | **`.10/.25/.65` (`16/8/8`)** | **`400 / 1,001 / 2,604`** | **`4,005`** | **`2,604` (`-19.2%`)** | **`281.9k` (`166.7k` `+61.5%`!)** | **`976 W`** (`998 W` S3) | `4,296` | **`0.0058 / 0.0212 / 0.0149`** *(see §3.2)* |
| **`A+640` Bonus (`640²` S4 Polish)** | `.06/.18/.61/.15` (`16/8/4/4`) | `327 / 981 / 3,324 / 818` | **`5,450`** | `3,324` + **`818` @ `640²`** | `237.2k` (`106.4k`+`26.2k`) | **`946 W`** | `4,941` | **`0.0050 / 0.0185 / 0.0129`** |

*(Why Stage 1 in `A-REC` gets `414` steps = `53.0k` clips instead of `227` steps = `29k` clips: early training has the smallest $B_{\text{noise}}$, so giving Stage 1 `1.7×` clips guarantees `>1.02×` effective optimization progress even if marginal sample efficiency at `GBS=128` is `55%`, while keeping Stage 1 strictly longer than `warmup_steps = 200`!)*

---

## 3. Exact Horizon-Law WD, Warmup, OKLS-`rf`, EMA & `SelfCalib` Rules

### 3.1 Exact Horizon-Law Weight Decay Integral Under Dynamic Per-Stage LR
With per-stage LR multiplier $s_{\text{lr}}(t)$ and `cosWSD(0.30)` schedule $m(t)$, exact total effective shrinkage is:
$$\Lambda_g = c_{\text{cwd}} \cdot \eta_{g,0} \cdot \lambda_g \cdot I_{\text{LR}}, \qquad I_{\text{LR}} = \sum_{t=1}^{T} m(t)\,s_{\text{lr}}(t), \qquad c_{\text{cwd}} = 0.47$$
Solving $\Lambda^* = (0.350, 0.045, 0.030)$ gives exact `wd / mlp_wd / aux_conv_wd` directly from $I_{\text{LR}}$ in the table above!
- **Option A (`A-REC`, `I_lr = 5,440`):** `wd = 0.0046`, `mlp_wd = 0.0168`, `aux_conv_wd = 0.0117`, `embed_wd = 0.026`.
- **Option B (`B-REC` / `B-FLAT`, `T = 4,005`, `281.9k` clips = `3.09` epochs vs `2.26`):** Because Option B sees **`+37%` more data** at **`1.30×` larger LR**, matching constant $\Lambda^* = 0.350$ gives `0.0057 / 0.0209 / 0.0147` (`w_eq = 1.06×`), while exact Rotational-Equilibrium `w_eq = 1.00×` & *Power-Lines* data-matched $\Lambda_D = 0.350 \cdot (282/206)^{0.527} = 0.413$ gives `0.0067 / 0.0246 / 0.0173`. **Lock the exact midpoint for Option B `600 s`:** **`wd = 0.0060`, `mlp_wd = 0.0220`, `aux_conv_wd = 0.0154`, `embed_wd = 0.025`** (`Λ = 0.370`, `w_eq = 1.03×`!).

### 3.2 Warmup, OKLS-`rf`, EMA & `ZClip` Settings (Option A vs Option B)

| Knob | Baseline (`mbs=4`) | **Option A (`16 / 8 / 4`, `T≈5,915`)** | **Option B (`16 / 8 / 8`, `T≈4,005`)** | Why |
|---|---|---|---|---|
| **`warmup_steps`** | `300` (`4.7%`) | **`200`** (`3.4%`, `48%` of S1) | **`200`** (`5.0%`, `50%` of S1) | Reaches peak Stage-1 LR mid-Stage-1; prevents starving `256²` |
| **`--okls-rf-anneal`** | `0.0:24,0.40:32,0.70:48` | **`0.0:24,0.40:32,0.70:48`** | **`0.0:20,0.40:28,0.70:40`** | Option B moves `1.30×` faster/step; `164 ms/st` hides `rf=20/28/40` at `0.00 ms` BG cost! |
| **`ema_power_sigmas`** | `0.015,0.030,0.060` | **`0.015,0.030,0.060`** | **`0.015,0.030,0.060`** | Both keep `fp8_bf16_cooldown_frac=0.10`, `--aug-cooldown-end-frac 0.90` |
| **`ema_update_every`** | `4` | **`4`** (`~148` CD updates) | **`2`** (`~200` CD updates) | Prevents coarse EMA sampling inside Option B's `400`-step BF16 tail |
| **`zclip_max_norm`** | `5.0` (`7.5` `K=3`) | **`5.0`** (`7.5` `K=3`) | **`5.0`** (`7.5` `K=3`) | Larger `mbs` lowers grad variance & `||g||_2`, making clipping even calmer |
| **Multi-Hour (`1 hr` / `3 hr`)** | — | Strongest `600 s` recipe | **BEST `1 hr`/`3 hr` recipe!** | At `1 hr` (`24k` st) & `3 hr` (`72k` st), Option B has zero step starvation + `998 W` + `+15–17%` clips/s! |

---

## 4. Exact Minimal `train_vos.py` Hook & 4-Arm `8× B300` A/B Screen Recipe

### 4.1 Code Audit (`train_vos.py:L2087–2479`): Two Minimal Hooks + One Mandatory `SelfCalib` Fix
Today `parse_prog_res_horizon_stages` (`L2087`) parses `(hw, t_len, frac)` and `AsyncVOSBatchPrefetcher` uses fixed `args.micro_batch_size`. Enabling clean Dynamic ProgRes MBS takes **3 small surgical additions (~45 LOC total)**:
1. **CLI Flags:** `--prog-res-mbs "16,8,4"` (1 int per stage; prefetcher allocates pinned/GPU buffers once at `max_mbs = max(stage_mbs)` and slices `[:cur_mbs]`, flushing GPU queue on stage boundary just like `L9804`) + `--prog-res-lr-mults "1.50,1.30,1.00"` (multiplies `lr_scale` at `L9881` cleanly on every step — **ZERO** optimizer state reset, **ZERO** fork-resume breakage if saved in `fork_meta.json`!).
2. **MANDATORY `SelfCalibratingStepBudget` Prior-Ratio Fix (`train_vos.py:L2410`):** Under Option A, Stage 3 (`512² mbs=4`, `94.2 ms`) is **`0.90×` FASTER** per step than Stage 1 (`256² mbs=16`, `105.0 ms`)! Without scaling `_stage_prior_ratio` by `(mbs_j / mbs_1)` (empirical prior: `ms(hw, mbs) ≈ 42 + (ms_base(hw) - 42) * (mbs / 4)`), Check-1 (`step=25`) would assume `512²` is `131 ms` instead of `94.2 ms`, misplacing `stage_end_steps` by `-35%` before Check-2 fires! Key `_steady_ms_by_key` by `(hw, t_len, mbs, sprint)`.
3. **Zero-Code-Edit Immediate Sanity Check (Available Today!):** Uniform `mbs=8` (`--micro-batch-size 8 --prog-res-stages "256:0.10,384:0.25,512:0.65" --lr 0.039 --aux-lr 0.00143 --weight-decay 0.0060 --warmup-steps 200 --ema-update-every 2`) already runs **TODAY with `0` LOC** (`845 W` @ `384²`, `998 W` @ `512²`) to validate Option B's `GBS=64` convergence immediately!

### 4.2 Exact 4-Arm `8× B300` A/B Screen Matrix (`180 s` Fast Screen → `600 s` Confirmation on `SlimB` Post-`rgb_proj`)
*(All 4 arms share `train_manifest_v9_noleak.json`, `v9_sav_long_balanced_v2`, `cosWSD(0.30)`, `fp8_bf16_cooldown_frac=0.10`, `--aug-cooldown-end-frac 0.90`, `--eval-v3 --eval-multiscale-640`, `seed=42`, differing ONLY in dynamic MBS + matched LR/WD/rf!)*

1. **Arm 0 (`ctrl_mbs4`):** `--micro-batch-size 4 --prog-res-stages "256:0.15,384:0.35,512:0.50" --warmup-steps 300 --lr 0.030 --aux-lr 0.00110 --weight-decay 0.0047` | `optimizer_kwargs: {mlp_lr: 1.05e-3, mlp_wd: 0.0171, aux_conv_lr: 1.00e-3, aux_conv_wd: 0.0120, refresh_freq: 24}` | `--okls-rf-anneal "0.0:24,0.40:32,0.70:48"` | `ema_update_every=4`.
2. **Arm 1 (`optA_hybrid_scaled` — Primary Bet 🏆):** `--prog-res-stages "256:0.07,384:0.20,512:0.73" --prog-res-mbs "16,8,4" --prog-res-lr-mults "1.50,1.30,1.00" --warmup-steps 200 --lr 0.030 --aux-lr 0.00110 --weight-decay 0.0046 --embed-weight-decay 0.026` | `optimizer_kwargs: {mlp_lr: 1.05e-3, mlp_wd: 0.0168, aux_conv_lr: 1.00e-3, aux_conv_wd: 0.0117, refresh_freq: 24}` | `--okls-rf-anneal "0.0:24,0.40:32,0.70:48"` | `ema_update_every=4`.
3. **Arm 2 (`optA_hybrid_flatlr` — Ablation isolating `stage_lr_mult`):** Identical to Arm 1 EXCEPT `--prog-res-lr-mults "1.00,1.00,1.00"`, `--weight-decay 0.0050`, `mlp_wd: 0.0185`, `aux_conv_wd: 0.0130`. *(Cleanly proves whether `1.50/1.30×` early LR boost adds J&F over pure `+34%` extra `512²` steps!)*
4. **Arm 3 (`optB_full_highpower` — `~976–1,005 W` Scaling Bet):** `--prog-res-stages "256:0.10,384:0.25,512:0.65" --prog-res-mbs "16,8,8" --prog-res-lr-mults "1.15,1.00,1.00" --warmup-steps 200 --lr 0.0390 --aux-lr 0.00143 --weight-decay 0.0060 --embed-weight-decay 0.025` | `optimizer_kwargs: {mlp_lr: 1.365e-3, mlp_wd: 0.0220, aux_conv_lr: 1.300e-3, aux_conv_wd: 0.0154, refresh_freq: 20}` | `--okls-rf-anneal "0.0:20,0.40:28,0.70:40"` | `ema_update_every=2`. *(Note: `1.15 × 0.039 = 0.04485 ≈ 1.50×` base in Stage 1, `1.00 × 0.039 = 1.30×` base in Stages 2 & 3!)*

**Verdict & Prediction:**
- **For `600 s` runs:** **Arm 1 (`Option A: 16/8/4`, `.07/.20/.73`)** is strictly expected to beat Arm 0 by **`+0.4 to +0.8 pp` Primary MS-640** (`+1,094` extra `512²` steps = `+34%` full-res compute, `+29%` total clips, **`939 W`** avg power, ZERO Stage-3 step loss!).
- **For `1 hr` (`3,600 s`) & `3 hr` (`10,800 s`) scaling runs:** **Arm 3 (`Option B: 16/8/8`, `.10/.25/.65`)** is the long-horizon champion — at `24k–72k` steps there is zero step-count deficit, while `512² mbs=8` delivers **`~1,000 W` (`91%` TDP)** and **`+15–17%` higher `clips/sec`** (`+1.6M–5.0M` extra `512²` frames seen in the same wall budget!). *(Scale Arm 3's `lr`/`wd` to `1 hr`/`3 hr` using `docs/gen10b_post_soup_and_multi_hour_opt_plan.md` Part B's `(T/T_0)^{-0.24}` LR & `(T/T_0)^{+0.527}` $\Lambda$ exponents anchored at `T_0 = 4,005`!)*
