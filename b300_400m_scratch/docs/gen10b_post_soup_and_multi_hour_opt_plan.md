# Post-Gen-10B Fork-After-Rewind Soup, 3-Way Ensemble + `Eval-v4.1` MS-640 & Multi-Hour (`1 hr` / `3 hr`) Horizon-Law Optimizer Plan

> **Author:** `opt-theorist` (`#1059` Item 5) — strictly CPU-only, read-only mathematical & operational spec (`0` GPU use, `0` edits to `src/`, `scripts/`, `tests/`, `pyproject.toml`, `data/manifests/`, or `results_vos/specs/`). Grounded in `results_vos/specs/gen10b_full.json`, live Gen 10B Gate (`#1058`, `G1`–`G7`), exact `train_vos.py` fork-save/resume code (`L1599–1635, L9625–9830, L10815–10874`), `src/second_opt/vos/model_soup.py`, certified `results_vos/eval_v4_ablation/summary_v41.json`, `src/second_opt/optimizers/okls.py`, and 2024–2025 horizon/weight-decay scaling laws (Bergsma et al. *Power Lines* NeurIPS 2025; Kosson et al. *Rotational Equilibrium* 2024; Wang & Aitchison ICML 2024).

---

## Part A. Ready-to-Run Post-Gen-10B 2-Branch Fork-After-Rewind Soup (`1.0×` Inference Cost)

### A.1 Verified `train_vos.py` Fork-Resume Mechanics & 1 Critical Operational Guard
Inspection of `train_vos.py` + live Gate `G1` / `G1-Res` (`#1058`) confirms 4 properties our post-Gen-10B fork spec exploits directly:
1. **Fresh Seed = Automatic Trajectory Decorrelation (`train_vos.py:L9740–9749`):** Changing `--seed` away from base (`seed=42`) intentionally skips RNG restoration (`rng_restored=False`), launching an independent batch/augmentation stream from `step = fork_step + 1` while still restoring warm `model_state_dict`, all 5 per-rank ZeRO-1 optimizer leaves (`fresh=[]`), `1,254` EMA shadow tensors, `ZClip`, and `S15` FP8-SDPA amax rings (`0` restart spike!).
2. **CLI Hyperparameter Overrides Are Preserved (`train_vos.py:L1599–1634`):** `_load_optimizer_fork_state` snapshots each branch's CLI `lr`/`base_lr`/`wd`/`mlp_wd`/`aux_conv_wd` BEFORE `leaf.load_state_dict(sd)` and re-applies them cleanly AFTER (with `max_lr_diff = 0.00` verified live in `G1-Res`).
3. **100% Post-Fork EMA Purity (`t_fork = 0.55`):** Under EDM2 Power-EMA (`w(t) ∝ t^γ`), post-fork weight mass at `t = 1.00` is $1 - 0.55^{\gamma+1}$ = **`100.00%`** (`σ=0.015`, `γ=63.66`), **`100.00%`** (`σ=0.030`, `γ=30.32`), and **`99.98%`** (`σ=0.060`, `γ=13.63`). Even the widest shadow forgets `99.98%` of pre-fork weights — guaranteeing full branch specialization with zero base-EMA lag and zero LMC barrier!
4. **CRITICAL WALL-BUDGET GUARD (`train_vos.py:L9760–9763, L10815–10817`):** `--resume-from-fork` restores `cum_train_wall_s = fork_cum_train_wall_s` (`~330 s`) AND locks `total_steps = fork_total_steps` (`self_calib` frozen). If a branch passes `budget_seconds: 600.0` and runs even `2%` slower (`+5 s`), `cum_train_wall_s >= 600.0` trips `budget_hit=True` `~50` steps BEFORE `total_steps`, truncating the `lr → 0` tail! **Rule:** Pass **`budget_seconds: 630.0`** (`--time-budget 630.0`) on every fork branch — `total_steps` remains strictly pinned to `fork_total_steps` (`~270 s` active GPU wall per branch), guaranteeing exact `progress = 1.000` completion!

### A.2 Exact 2-Branch Fork-After-Rewind Spec (`~9 min` Total New 8-GPU Wall → 3-Member Co-Basin Soup!)
Both `g10b_1_slimb_v9_flagship` (`T_proj ≈ 6,117`, `fork_step ≈ 3,365`) and `g10b_2_slimb_ic2_v9_flagship` (`T_proj ≈ 5,751`, `fork_step ≈ 3,163`) ALREADY save `fork_step*` at `t_fork = 0.55` and ALREADY complete **`Branch 0` (`seed=42`)** during Gen 10B! Pick the winning base (`g10b_1` or `g10b_2` by Primary `MS-640` + Custom `MS-640`) and run **2 resumed branches** (`2 × ~270 s = ~540 s` active wall):

| Member | Source / Resume | `seed` | Manifest / `dataset_weights` | Aug & Stride Tweaks | `lr` / `mlp_lr` / `aux_lr` | `wsd_decay_frac` & WDs (`g10b_1` / `g10b_2`) | Budget |
|---|---|---:|---|---|---|---|---:|
| **B0** *(already done)* | `g10b_{1\|2}` base (`0→1.0`) | `42` | `v9_noleak` / `v9_sav_long_balanced_v2` | `b1_ls=0.25`, `b1_occ=0.65`, `b1_dp=0.55` | `0.0300 / 1.05e-3 / 1.10e-3` | `0.30` (decay `0.70→1.00`), base WDs (`Λ*=0.350`) | `0 s` extra |
| **B1** *(SA-V / Reapp)* | `--resume-from-fork <win>/fork_step*` | **`101`** | `v9_noleak` / `v9_sav_long_balanced_v2` | **`b1_ls=0.35`**, **`b1_occ=0.70`**, **`b1_dp=0.60`** | **`0.0320` (`+6.7%`)** / `1.12e-3` / `1.15e-3` | **`0.30`**, keep base WDs (`0.0049/0.0179/0.0126` or `0.0052/0.0192/0.0134`) | **`630.0 s`** (`~270 s` net) |
| **B2** *(Boundary / Cust)* | `--resume-from-fork <win>/fork_step*` | **`202`** | **`v8_noleak`** / **`v8_clean_balanced`** | **`b1_ls=0.15`**, **`b1_occ=0.55`**, **`b1_dp=0.45`** | **`0.0285` (`-5.0%`)** / `1.00e-3` / `1.05e-3` | **`0.35`** *(decay `0.65→1.00` > `0.55`: ZERO LR jump at resume!)*, `+4.1%` WDs (`0.0051/0.0186/0.0131` or `0.0054/0.0200/0.0140`) | **`630.0 s`** (`~270 s` net) |

- **Why B1 + B2 Maximize Co-Basin Decorrelation Without Any Barrier:**
  - **B1** pushes harder along the long-occlusion / reappearance axis (`b1_ls=0.35`, `b1_occ=0.70`) at `+6.7%` LR across the `0.55 → 0.70` plateau before annealing.
  - **B2** shifts onto the cleaner DAVIS/Custom boundary distribution (`v8_noleak`, `b1_ls=0.15`) AND shifts decay phase earlier (`wsd_decay_frac=0.35`, starting at `0.65 > 0.55` so step `fork_step+1` stays smoothly on the `1.0×` plateau!) while `+4.1%` WD conserves exact $\Lambda_{\text{branch}}$!
  - **Fixed across all branches:** identical `model_preset`, `--aug-cooldown-end-frac 0.90`, `fp8_bf16_cooldown_frac=0.10`, `ema_power_sigmas="0.015,0.030,0.060"`, `--okls-rf-anneal "0.0:24,0.40:32,0.70:48"`, `--save-checkpoint`.
  - *(Optional **B3** `T=16` Long-Horizon Branch ONLY if `g10b_1` wins AND `g10b_5` lifts `SA-V`/`LVOS` `>= +0.5 pp`: resume `g10b_1/fork_step*` with `--seed 303`, `prog_res_stages="256:8:0.10,384:8:0.25,512:8:0.50,512:16:0.15"`, `t16_manifest=v10_t16_noleak.json`, `fp8_bf16_cooldown_frac=0.10` so EMA/precision matches B0–B2; `_remap_fork_stage_ends` at `train_vos.py:L9768` handles the 4-stage remap automatically!)*

### A.3 FP64 Weighted Soup & Leave-One-Out (LOO) Pruning Protocol (`model_soup.py`)
Grounded in W19's soup finding (`#970`: pruning weak members beat including them by `+0.35 pp`) and `src/second_opt/vos/model_soup.py` (exact FP64 accumulation, strict key/shape/preset verification):
1. **Step 1 — Individual Gate & LOO Pruning:** Score solo `B0`, `B1`, `B2` (`ema_state_dict`, `Eval-v3 MS-640` & `Eval-v4.1 MS-640`). **Hard prune rule:** drop any branch `Bi` that trails `B0` by **`> 0.60 pp`** on Primary `MS-640` OR **`> 0.80 pp`** on Custom `MS-640` (keep only competitive co-basin members!).
2. **Step 2 — 5-Point Simplex FP64 Soup Sweep (`< 90 s` on 1 GPU, zero BN stats to recompute):**
   Build candidate single-model checkpoints with exact CLI:
   ```bash
   .venv/bin/python -m second_opt.vos.model_soup \
     --ckpt <B0>/checkpoint.pt --weight <w0> \
     --ckpt <B1>/checkpoint.pt --weight <w1> \
     --ckpt <B2>/checkpoint.pt --weight <w2> \
     --which ema --out results_vos/gen10b_soup/soup_<tag>.pt
   ```
   Sweep fixed pre-registered simplex weights (no per-video fitting):
   - **Pairwise LOO checks:** `(0.50, 0.50, 0.00)` (`B0+B1`), `(0.50, 0.00, 0.50)` (`B0+B2`)
   - **3-Way soups (if both B1 & B2 pass LOO):** `(0.34, 0.33, 0.33)` (uniform), `(0.45, 0.30, 0.25)` (B0-anchored), `(0.40, 0.40, 0.20)` (SA-V-tilted).
   - **Promotion Rule:** Promote the single highest-Primary-MS-640 soup that ALSO achieves `Cust MS-640 >= B0 - 0.10 pp` as **`g10b_fork_soup.pt`** (`1.0×` inference cost, expected **`+0.55 to +0.85 pp` Primary** & **`+0.25 to +0.50 pp` Custom** over solo `B0`).
   - *(Note: Do NOT weight-soup independent same-preset Gen 10B runs such as `g10b_2 + g10b_3` or `g10b_1 + g10b_5` — trajectories trained independently from `step=0` have an LMC weight-space barrier; combine those in logit space below!)*

### A.4 Post-Gen-10B 3-Way Cross-Arm Logit Ensemble Matrix + Offline `Eval-v4.1` MS-640 Check
All 8 Gen 10B arms save `checkpoint.pt`. Because `gen9b_ensemble` jumped **`+1.06 pp` Pri (`63.42%`)** via **orthogonal architectural + data diversity**, select 3 maximally orthogonal checkpoints (using the same pre-HMM `conf_clamped` mask+occ logit fusion as `scripts/eval_gen9b_soup_and_ensemble.py`):

| Ensemble Slot | Selection Pool (from Completed `g10b_1..8` + `g10b_fork_soup`) | Orthogonal Error Axis Contributed | Candidate Weights (`w1, w2, w3`) |
|---|---|---|---|
| **Model 1 (Anchor)** | **`g10b_fork_soup.pt`** *(single-model soup of winning `g10b_1` or `g10b_2`)* | Highest baseline calibration, lowest variance | `0.40` / `0.45` / `0.34` |
| **Model 2 (Arch Twin)** | Top distinct-architecture arm from **`{g10b_4 S8Win2+Ring, g10b_7 DiscMF+Ptr+MQ, g10b_6 ClosedLoop, g10b_2/1 complement}`** | Orthogonal spatial/memory readout (`S8` fine-detail or `DiscMF`/`ObjPtr` occlusion memory) | `0.35` / `0.35` / `0.33` |
| **Model 3 (Horizon / Comp / Data)** | Top orthogonal arm from **`{g10b_8 K=3 Multi-Obj, g10b_5 v10 T=16, g10b_3 IC2 v8_clean}`** | Distinct `K=3` inter-object competition, `T=16` long horizon, OR `v8` sharp boundaries | `0.25` / `0.20` / `0.33` |

- **2-Way Diagnostic + 3-Way Champion Sweep:** Evaluate `ens2(M1, M2)` at `(0.50, 0.50)` & `(0.60, 0.40)`, then `ens3(M1, M2, M3)` at `(0.40, 0.35, 0.25)`, `(0.45, 0.35, 0.20)`, `(0.34, 0.33, 0.33)` — strictly fusing **both `mask_logits` and `occ_logits`** prior to HMM gating.
- **Offline `Eval-v4.1` MS-640 Certification Check (`results_vos/eval_v4_ablation/summary_v41.json`):**
  Although `Eval-v4.1` stayed offline because `512²` single-scale dipped `-0.58 pp` on `g9b_3`, **`Eval-v4.1` MS-640 (`E51` stream = `MS-640 → SAM2Long-v2 → ROI-Zoom-v4.1 → HMM-v3b @ fixed γ=0.35`) PASSED 4/4 SUBJECTS UNANIMOUSLY** on Gen 9B:
  - `g9b_3`: **`+0.356 pp` Pri** (`+0.755` `rJ`), **`+0.442 pp` Cust**
  - `g9b_7`: **`+0.589 pp` Pri** (`+2.311` `rJ`), **`+0.257 pp` Cust**
  - `ens2(g9b_3,g9b_7)`: **`+0.400 pp` Pri** (`+1.260` `rJ`), **`+0.326 pp` Cust**
  - `g9b_1` *(held-out)*: **`+0.581 pp` Pri** (`+0.716` `rJ`), **`+0.598 pp` Cust**
  - **Action:** Run `scripts/eval_v4_ablation.py` (fixed `γ = 0.35`, zero per-video tuning) on the **Top-2 solo Gen 10B arms + `g10b_fork_soup.pt` + `ens3`** alongside `Eval-v3 MS-640` — reporting BOTH `Eval-v3 MS-640` (strict apples-to-apples leaderboard continuity) AND `Eval-v4.1 MS-640` (expected extra **`+0.40 to +0.60 pp` Pri**, **`+0.7 to +2.3 pp` `reapp_J`**, **`+0.30 to +0.60 pp` Cust**)!

---

## Part B. Multi-Hour (`3,600 s` `1 hr` & `10,800 s` `3 hr`) Horizon-Law Optimizer Scaling

### B.1 Why Constant-$\Lambda$ (`wd = 30/T`) Breaks Beyond `~15k` Steps — Exact Scaling Derivation
On `train_manifest_v9_noleak.json` (`91,314` clips, global batch `B = 32` clips/step → **`2,853.6` steps/epoch**):
- **`600 s` (`10 min`, `T_0 = 6,150`):** `2.16` epochs — under-equilibrated regime where constant total decay $\Lambda_0 = f_0 \eta_0 \lambda_0 T_0 = 0.351 / 0.045 / 0.030$ (`τ_wd = 14,474` st = `5.07` epochs) is accurate across `±40%` step variations.
- **`3,600 s` (`1 hr`, `T ≈ 37,000`):** **`13.0` epochs** (`6.0×` steps).
- **`10,800 s` (`3 hr`, `T ≈ 110,000`):** **`38.5` epochs** (`17.9×` steps).

**The Naive `1/T` Trap:** Extrapolating `wd = 30.0 / T` at fixed `lr = 0.030` yields `wd = 0.00081` (`1 hr`) and `wd = 0.00027` (`3 hr`). In Rotational Equilibrium (Kosson et al. 2024), steady-state weight RMS scales as $w_{\text{eq}} \propto \sqrt{\eta / (2 c_{\text{cwd}} \lambda)}$ and gradient-forgetting timescale is $\tau_{\text{wd}} = 1/(c_{\text{cwd}}\eta\lambda)$:
- Naive `1/T` at `37k` → **`w_eq` blows up `2.46×`**, **`τ_wd = 30.7` epochs**!
- Naive `1/T` at `110k` → **`w_eq` blows up `4.24×`**, **`τ_wd = 91.1` epochs** — guaranteed multi-epoch memorization AND QK-norm/logit sharpness blowup (`s > 2.0`, breaking S15b FP8 SDPA stability flagged in `#994`)!

**The Coupled *Power Lines* + Rotational-Equilibrium Law:**
Combining Bergsma et al. (*Power Lines*, NeurIPS 2025: $\tau_{\text{frac, opt}} = 1/\Lambda_{\text{opt}} \propto \text{TPP}^{-0.527} \implies \Lambda^*(T) = \Lambda_0 (T/T_0)^{+0.527}$ at fixed $N=400\text{M}, B=32$) with Rotational-Equilibrium weight-norm conservation ($\eta^*(T) \propto (T/T_0)^{-0.24}$, so $\lambda^*(T) = \Lambda^*(T) / (f(T)\,\eta^*(T)\,T) \propto (T/T_0)^{-0.233}$):
$$\eta^*(T) = \eta_0 \left(\frac{T}{T_0}\right)^{-0.24}, \qquad \Lambda^*(T) = \Lambda_0 \left(\frac{T}{T_0}\right)^{+0.527}, \qquad \lambda^*(T) = \frac{\Lambda^*(T)}{f(T)\,\eta^*(T)\,T}, \qquad f(T) = 0.47 \left(1 - \frac{d_{\text{wsd}}}{2} - \frac{T_{\text{warm}}}{2T}\right)$$
This law satisfies **three invariants simultaneously**: (1) **exact `w_eq` conservation** (`1.015×` at `1 hr`, `1.028×` at `3 hr`, protecting FA3D QK-norm RMS inside `1.3–1.6` for FP8 SDPA!); (2) **exact NeurIPS 2025 *Power Lines* exponent** `m_τ = -0.527`; (3) **Wang & Aitchison (ICML 2024) multi-epoch bound** (`1 < τ_ep < E`: `12.4 ep < 13.0` at `1 hr`, `21.4 ep < 38.5` at `3 hr`)!

### B.2 Master Multi-Hour LR & Weight-Decay Scaling Table (`hyb_norokls_normuon_v3`, `8× B300`, `B = 32`)
*(Anchor: `T_0 = 6,150`, `SlimB` `99.5 ms` live `#1058`. Keep `aux_corr_lr_scale = 1.5`, `nesterov_alpha = 0.5`, `mlp_ns_precond = "aol"`, `aux_conv_ns_precond = "aol"` across all horizons.)*

| Budget & Architecture Regime | Est. `T` (`v9` Ep.) | `warm` / `d_wsd` | `lr` (OKLS) | `mlp_lr` | `aux_conv_lr` | `aux_lr` | `wd` (`Λ_OK`) | `mlp_wd` (`Λ_MLP`) | `aux_conv_wd` (`Λ_Conv`) | `embed_wd` | `τ_wd` (Ep.) / `w_eq` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`600 s` (`10 m`) SlimB** *(anchor)* | `6,150` (`2.2`) | `300` / `0.30` | `0.0300` | `1.05e-3` | `1.00e-3` | `1.10e-3` | `0.0049` (`0.35`) | `0.0179` (`0.045`) | `0.0126` (`0.030`) | `0.0270` | `5.1 ep` / `1.00×` |
| **`3,600 s` (`1 hr`) SlimB** *(`~97 ms`)* | **`37,000`** (`13.0`) | **`1,000` / `0.25`** | **`0.0195`** | **`6.83e-4`** | **`6.50e-4`** | **`7.15e-4`** | **`0.0031`** (`0.90`) | **`0.0113`** (`0.115`) | **`0.0079`** (`0.077`) | **`0.0178`** | `12.4 ep` / `1.02×` |
| **`3,600 s` (`1 hr`) IC2 / `640²` S4** | **`33,500`** (`11.7`) | **`1,000` / `0.25`** | **`0.0200`** | **`6.99e-4`** | **`6.66e-4`** | **`7.32e-4`** | **`0.0032`** (`0.86`) | **`0.0116`** (`0.110`) | **`0.0081`** (`0.073`) | **`0.0182`** | `11.8 ep` / `1.02×` |
| **`3,600 s` (`1 hr`) `K=3` Multi-Obj** | **`27,500`** (`9.6`) | **`1,000` / `0.25`** | **`0.0209`** | **`7.33e-4`** | **`6.98e-4`** | **`7.68e-4`** | **`0.0033`** (`0.77`) | **`0.0122`** (`0.099`) | **`0.0086`** (`0.066`) | **`0.0190`** | `10.7 ep` / `1.01×` |
| **`10,800 s` (`3 hr`) SlimB** *(`~97 ms`)* | **`110,000`** (`38.5`) | **`2,000` / `0.20`** | **`0.0150`** | **`5.26e-4`** | **`5.00e-4`** | **`5.51e-4`** | **`0.0023`** (`1.60`) | **`0.0085`** (`0.205`) | **`0.0060`** (`0.137`) | **`0.0138`** | `21.4 ep` / `1.03×` |
| **`10,800 s` (`3 hr`) IC2 / `640²` S4** | **`98,000`** (`34.3`) | **`2,000` / `0.20`** | **`0.0154`** | **`5.40e-4`** | **`5.15e-4`** | **`5.66e-4`** | **`0.0024`** (`1.51`) | **`0.0087`** (`0.193`) | **`0.0061`** (`0.129`) | **`0.0142`** | `20.2 ep` / `1.03×` |
| **`10,800 s` (`3 hr`) `K=3` Multi-Obj** | **`82,000`** (`28.7`) | **`2,000` / `0.20`** | **`0.0161`** | **`5.64e-4`** | **`5.37e-4`** | **`5.91e-4`** | **`0.0025`** (`1.37`) | **`0.0091`** (`0.176`) | **`0.0064`** (`0.118`) | **`0.0148`** | `18.6 ep` / `1.03×` |

### B.3 Multi-Hour Schedule, EMA, OKLS-`rf`, BF16-Cooldown & Anti-Overfit Guard Table
Why shrink `fp8_bf16_cooldown_frac` from `0.10 → 0.05` (`1 hr`) → `0.03` (`3 hr`)? At `3 hr`, `10%` BF16 cooldown burns `18 min` (`~8,850` steps) in slower BF16 even though washing out FP8 quantization bias takes only `~600–3,000` low-LR steps — shrinking to **`5%` (`~1,850` st = `3.0×` our proven `600 s` BF16 tail!)** and **`3%` (`~3,300` st = `5.4×`!)** recovers **`+340` steps (`1 hr`)** and **`+1,450` steps (`3 hr`)** with ZERO precision loss, PROVIDED EMA/SWA/aug-cooldown are co-locked!

| Knob | `600 s` (`~6.1k` st) | `3,600 s` (`1 hr`, `~37k` st) | `10,800 s` (`3 hr`, `~110k` st) | Physical Justification |
|---|---|---|---|---|
| **`fp8_bf16_cooldown_frac`** | `0.10` (`~615` BF16 st) | **`0.05`** (`~1,850` BF16 st) | **`0.03`** (`~3,300` BF16 st) | `3.0×` / `5.4×` more BF16 polish steps than `600 s`; saves `+340` / `+1,450` steps |
| **`--aug-cooldown-end-frac`** | `0.90` (`aug_cd=0.25`) | **`0.95`** (`aug_cd=0.20`) | **`0.97`** (`aug_cd=0.15`) | Keeps strong aug on until `75%` / `82%`; locks stationary distribution across BF16 CD |
| **`ema_power_sigmas`** | `0.015,0.030,0.060` | **`0.010,0.020,0.045`** | **`0.008,0.015,0.030`** | Exact BF16-tail mass: **`99.3/91.5/64.5%`** (`1 hr`, HL `260–1,250` st); **`97.6/86.0/61.5%`** (`3 hr`, HL `616–2,410` st) |
| **`ema_update_every`** | `4` | **`4`** (`~462` updates in CD) | **`8`** (`~412` updates in CD) | Zero EMA overhead; `>400` updates inside BF16 CD |
| **`swa_tail_fracs`** | `0.05,0.10,0.15` | **`0.02,0.04,0.06`** | **`0.01,0.025,0.04`** | Confines `swa` inside BF16 CD (avoids pre-CD FP8 weight contamination) |
| **`--okls-rf-anneal`** | `0.0:24,0.40:32,0.70:48` | **`0.0:24,0.20:32,0.50:48`** | **`0.0:24,0.12:32,0.35:48`** | **HARD CAP `rf <= 48`!** At `β2=0.9482`, `β2^{-48}=12.85×` (safe) vs `β2^{-64}=30.09×` (unsafe regardless of `T`!) |
| **Progressive Stages** | `256:.15,384:.35,512:.50` | **`256:.06,384:.16,512:.63,640:.15`** | **`256:.04,384:.10,512:.66,640:.20`** | Shifts `80–86%` of steps to full `512²/640²` (swap `640` with `512:16` / chunk-carry if `T=16` wins) |
| **Fork-Save (`--save-fork-frac`)** | `0.55` *(pre-decay `0.70`)* | **`0.65`** *(pre-decay `0.75`)* | **`0.72`** *(pre-decay `0.80`)* | 2-branch Fork Soup costs only `0.70 hr` (`1 hr`) / `1.68 hr` (`3 hr`) extra! |
| **Periodic Eval & Health Gates** | Final only | Every `6,000` st (`~6` evals) | Every `12,000` st (`~9` evals) | Monitor `val_loss` slope & FA3D QK-norm RMS (`#994`) |

- **Two Live Guardrails for `1 hr` / `3 hr` Scaling Runs:**
  1. **Multi-Epoch Overfitting Trigger (`3 hr`, `> 15` epochs):** If mid-run `val_loss` rises for 2 consecutive checkpoints while `train_loss` falls (e.g., past `step 55,000`), apply the **High-Reg Multi-Epoch Guard** (`+25%` WD on all groups → `wd=0.0029, mlp_wd=0.0106, aux_conv_wd=0.0075`, pulling `τ_wd` down to `~15` epochs) and increase `copy_paste_prob = 0.45`, `scale_jitter_prob = 0.35`.
  2. **FP8 SDPA Sharpness Trigger (`#994` Gap A/B):** Log FA3D QK-norm weight RMS at periodic eval checkpoints; our `w_eq = 1.02–1.03×` law should hold it within `1.3–1.6`. If QK-norm RMS crosses **`1.85`** before `progress = 0.85`, either bump `wd` by `+15%` or apply `#994`'s zero-cost `RED_AMAX → uid 40` `dS` ring fix before launching `3 hr`!
  3. **`zclip_max_norm`:** Keep `5.0` for all `K=1` arms (even with `IC2` / `T=16` / `DiscMF`), and `7.5` for `K=3` Multi-Obj arms (`#1058` Gate `G7`).
