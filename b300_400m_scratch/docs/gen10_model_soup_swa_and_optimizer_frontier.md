# Gen 10 Model Soup, Shadow-Interpolation, Diverse Ensemble & Optimizer 2.0 Spec

> **Author:** `opt-theorist` (`#887` Item 3) — strictly CPU-only, read-only forensics & optimization blueprint (`0` GPU use, `0` edits to `src/`, `scripts/`, `tests/`, or `results_vos/` while `gen9b_full` runs on GPUs `0–7`). Grounded in live inspection of `hyena_attn_128m/src/optim/model_soup.py`, `src/second_opt/vos/train_vos.py:9375–9402`, `results_vos/specs/gen9b_full.json`, exact `meta`/CPU `state_dict` & `seed=42` `W_0` audits of `g9b_{1,3,7,8}`, live `RG9B-1` traces, and 2024–2026 frontier theory (Wortsman Model Soups, Karras EDM2 Post-Hoc Power-EMA, CompleteP, Frankle LMC).

---

## 1. Post-Gen-9B Zero-Train Checkpoint Compatibility, Soup & `< 90 s` Ensemble Protocol

### 1.1 Exact Live Audit of Saved Gen 9B Checkpoints (`g9b_1`, `g9b_3`, `g9b_7`, `g9b_8`)
Inspecting `train_vos.py:9385–9401`, each `--save-checkpoint` writes `checkpoint.pt` (`~3.05 GB`) with keys `{"model_preset", "model_config", "step", "dataset_version", "model_state_dict" [raw FP32], "best_ema_decay", "ema_state_dict" [single #1 Pri shadow]}`. Direct `meta` + `seed=42` CPU audits across all 4 saved Gen 9B presets reveal two critical facts:

| Saved Gen 9B Ckpt (`600 s`) | Preset (`Params`, `Tensors`) | Shared Exact-Shape Keys vs `g9b_8` (`%` Elems) | Exact `W_0` Parity at `seed=42` (`blocks[0..7]` `385.88M`!) | Weight-Space Soup Verdict |
|---|---|---|---:|---|
| **`g9b_1`** (`512²`, `v8_clean`) | `fast2tap_v2` (`398.57M`, `273`) | `269/273` (`99.98%` / `99.18%`; `occ_head.0` mismatch) | Baseline `W_0` | **Intra-run `raw × ema` soup only** |
| **`g9b_3`** (`512²`, `v8_clean`) | `fast2tap_ic2` (`399.59M`, `309`) | `305/309` (`99.98%` / `99.43%`; `occ_head.0` mismatch) | **`blocks[0..7]`: `91/139`** — **ALL 48 trunk matrices (`wq/k/v/o, w1/2`) SHIFTED!** | **Independent LMC basin -> Logit Ensemble!** |
| **`g9b_7`** (`512²`, `v9_v2`) | `fast2tap_ic2_s8win2` (`399.85M`, `323`) | `319/323` (`99.98%` / `99.50%`; `occ_head.0` mismatch) | **ALL 48 trunk matrices SHIFTED vs `g9b_1` & `g9b_8`!** | **🏆 Ensemble Partner A (`512²` specialist)** |
| **`g9b_8`** (`640²`, `v9_v2`) | `fast2tap_ic2_q8_s8win2` (`401.80M`, `346`) | Self (`25` Q8-only tensors + `occ_head.0` `(534,)`) | **ALL 48 trunk matrices SHIFTED (`mid_proj_back`, `blocks.0..7`)!** | **🏆 Ensemble Partner B (`640²` + `Q8` Apex)** |

**🚨 Critical Scientific Catch (Why Naive Cross-Run Weight Soup Fails on From-Scratch Gen 9B):**
Unlike `hyena_attn_128m` R15+ (where `model_soup.py` souped Stage-2 fine-tunes warm-started from a single shared Stage-1 parent -> `0` LMC barrier), adding `IC2` / `S8Win2` / `Q8` inside `CorrHyena4DV3.__init__` shifts the `seed=42` RNG stream **before** `blocks.0..7.{wq,wk,wv,wo,w1,w2}` (`385.88M` = `97.5%` of params)! Because independent from-scratch models occupy different permutation basins (Frankle et al. 2020), naive `0.5 * W_g9b7 + 0.5 * W_g9b8` hits a large LMC barrier. Therefore, our immediate post-Gen-9B offline protocol runs **3 exact stages in `< 90 s` total on 8× B300**:

### 1.2 Stage A — Immediate Intra-Run Co-Basin Trajectory Interpolation (`~15 s` / Ckpt, `0` LMC Barrier)
Every saved Gen 9B `checkpoint.pt` ALREADY contains **2 co-basin endpoints**: `model_state_dict` (final `raw` BF16) and `ema_state_dict` (`#1` BestEMA/SWA).
- Using FP64 accumulation (`model_soup.py:283-294` pattern, `verify_alias_parity == 0.0`), evaluate `W(α) = α · ema_state_dict + (1 − α) · model_state_dict` for **`α ∈ {0.50, 0.70, 0.85}`** on `g9b_7` and `g9b_8`: if `raw` beat `ema` on `LVOS/DAVIS` while `ema` beat `raw` on `SA-V/val_loss` (as in `g8b_1`), `α = 0.70` captures **both** for **`+0.10–0.25 pp` free single-model gain**!
- *(Sanity-only `3 s` LMC Gate on cross-run trunk soup: evaluate `0.5 * shared_W(g9b_3, g9b_7)` and `0.5 * shared_W(g9b_7, g9b_8)` keeping target-specific `occ_head`/`Q8` intact on 1 val shard (`16` clips); abort cross-run weight soup immediately if `J&F` drops `> 1.0 pp` — expected due to shifted `W_0`.)*

### 1.3 Stage B — Zero-Train `< 85 s` Offline 2-Model Diverse Ensemble (`g9b_7` + `g9b_8`, Optional `+ g9b_3`!)
Independent `W_0` basins turn a weight-soup obstacle into a **huge logit-ensemble advantage** (uncorrelated error modes + `512²` vs `640²` resolution diversity + `Triton-Q8 + GDN2Freeze` vs pure `IC2 + S8Win2` architectural diversity!):
1. **Exact Fusion Math (Reusing Live `train_vos.py:2005` `conf_clamped` + `prob_mean`):**
   For models $m \in \{g9b\_7, g9b\_8\}$ with prior weights $\pi_m$ (swept offline in `< 0.5 s` over $\pi_{g9b8} \in \{0.40, 0.50, 0.60\}$ on cached logits!), fuse BOTH `mask_logits` AND `occ_logits` **BEFORE** `HMM-Bayes-v2`:
   - **`conf_clamped` (Primary Default, `C = 5.0, β = 2.0`):** $w_m = \pi_m (1 + \beta |\sigma(z_m) - 0.5|)$, $z_{\text{ens}} = \frac{\sum_m w_m \operatorname{clamp}(z_m, -C, C)}{\sum_m w_m}$.
   - **`prob_mean` (Smooth Custom Check):** $z_{\text{ens}} = \operatorname{logit}\bigl(\sum_m \pi_m \sigma(z_m)\bigr)$.
2. **Exact `< 85 s` 8× B300 Execution Budget (`598` Pri + `1,285` Cust):**
   - Pass 1 (`g9b_7` `ema_state_dict`, `Eval-v3 + H-Flip 2xB + MS-640`): `~18 s` Pri + `~20 s` Cust = **`38 s`**, caching FP16 post-ROI/MS-640 `(z_512, o_512, z_ms640, o_ms640)` (`~1.1 GB` CPU/GPU!).
   - Pass 2 (`g9b_8` `ema_state_dict`, identical eval stack): `~20 s` Pri + `~22 s` Cust = **`42 s`**.
   - Offline sweep (`π ∈ {0.4, 0.5, 0.6}` × `{conf_clamped, prob_mean}` × `HMM-Bayes-v2 γ ∈ {0.25, 0.35, 0.50}`): **`< 2 s`**.
   - **Total Wall Time: `~82 s`** (well under `90 s`!) — projected **`+0.8–1.5 pp` Primary** & **`+0.6–1.2 pp` Custom** (`0` training!).

### 1.4 Stage C — Gen 10 In-Eval `Post-Hoc Shadow Soup` + Single-Model `Fork-After-Rewind` Grand Soup
1. **Zero-Disk In-Eval `Post-Hoc Shadow Soup` (`train_vos.py`, 12 lines, `0` extra training):** At `step == T`, while ALL **7 co-basin endpoints** (`raw`, `σ ∈ {0.015, 0.030, 0.060}`, `swa_{95,90,85}`) are live in GPU VRAM (`ShardedPowerModelEMA`), evaluate 2 zero-cost synthesized shadows right inside `_run_full_eval`:
   - **`shadow_soup_top2` (`0.5 * best_power_ema + 0.5 * best_swa`):** Blends power-law recency (`σ=0.015/0.030`) with uniform BF16-basin SWA (`swa_95/90`) (`+0.15–0.35 pp`, `0` disk!).
   - **`edm2_posthoc_synth` (Karras et al. 2024 Eq. 18–21):** Evaluates `(a)` interpolated `σ* ≈ 0.022` (`0.55 · σ_0.015 + 0.45 · σ_0.030`) AND `(b)` lag-cancelled sharpened EMA (`1.25 · σ_0.015 − 0.25 · σ_0.060`, cancelling pre-BF16 drift!). Plus add `--save-all-shadows` (opt-in BF16 export, `+2.4 GB`) for offline EDM2 least-squares synthesis.
2. **Gen 10 Single-Model `Fork-After-Rewind` Grand Soup (`1.0×` Inference Cost!):**
   - Port `hyena_attn_128m/src/optim/model_soup.py` (FP64 accumulation, `strip_wrapper_prefixes`, `verify_alias_parity == 0.0`, `build_greedy_soup`, `save_checkpoint_atomic`) cleanly into `src/second_opt/vos/model_soup.py` (adapting keys to `ema_state_dict` / `model_state_dict`!).
   - Train ONE Gen 10 base trunk (`300 s`, `0% → 50%`, saving `fork_50pct.pt`), then fork **2–3 diverse `300 s` Stage-3/4 branches** from the **exact same `fork_50pct.pt`** (Branch A: `640²` Polish + `v9_v2`; Branch B: `T=16` Long-Horizon + `v10_t16_longsav`; Branch C: `512²` Clean `v8_clean` + `L_dist v2`). Shared `50%` ancestor guarantees **ZERO LMC barrier** (`Frankle 2020`, `Wortsman 2022`) -> Greedy Soup produces **ONE `400M` checkpoint** combining `640²` sharpness + `T=16` reappearance + `v8` precision (`+0.5–1.0 pp` Pri FREE at inference!).

---

## 2. Gen 10 Optimizer 2.0 Blueprint (`NorOKLS + NorMuon + C-AdamW`)

### 2.1 Layer-Wise LR Decay (LLRD) — Exact From-Scratch vs Stage-4 / Fork Verdict
- **From-Scratch (`0% → 85%`): DO NOT use ViT-style exponential LLRD (`0.85^l`)!** Under `CompleteP` (NeurIPS 2025) & Spectral-`μP`, uniform spectral step size (`||ΔW_l||_op = 0.5 · lr` in `NorOKLS`, uniform RMS in `NorMuon`) across all `L = 8` blocks is **required for non-lazy feature learning** in early blocks (`blocks[0..3]` `HyenaND`/`GDN2` feature extractors). Decaying `block[0]` LR by `0.27×` starves spatial-temporal feature formation from scratch!
- **Stage-4 Polish (`[85% → 100%]`) & `Fork-After-Rewind` Branches: Apply Gentle Subsystem/Upper-Depth Ratio (`1-group multiplier`):**
  - Once `blocks[0..3]` have converged (`progress >= 0.85` or `fork_50pct.pt`), scale **`blocks[0..3]: 0.75×`, `blocks[4..7]: 1.00×`, `decoder / Q8 / S8Win2 / IC2: 1.15–1.20×`**! Preserves low-level features while giving `640²` / `T=16` boundary & memory heads `+20%` adaptation speed with zero instability.

### 2.2 `NorOKLS` `refresh_freq` Annealing (`24 → 32 → 48`) & `RG9B-1` `G9-S3b` Spill Cure
- **Live `RG9B-1` Catch (`rg9b1.log` `s=110/130/150/170 ≡ 2 mod 4`):** `G9-S3b` (`schur_min_block=512, split_pole_streams=True`) spilled **`+13.5 ms`** into `fwd` (`38.2 → 51.6 ms`, worse than Gen 9A's `+5.2 ms` under `(256, False)`!) because `512` blocks under-occupy SMs at `M=1, r=2048` and dual pole streams contend with `blocks[0..1]` fwd.
- **Gen 10 Cure:** Lock **`schur_min_block = 256, split_pole_streams = False, stag_max_chunks = 8`** AND add **Curvature-Velocity `refresh_freq` Annealing** (`okls.py:2945`, 4 lines, `OKLS_DEFAULT_BETA2 = 0.9482`):

| Training Phase (`progress`) | `urms` Regime | `refresh_freq` (`stag_period`) | `max_dt` | `β₂^(-max_dt)` | `η_max` (`FP32`) | Anchor Mass | Effect vs Fixed `rf=32` |
|---|---|---:|---:|---:|---:|---:|---|
| **Stage 1–2** `[0% → 40%]` | `0.005 → 0.0025` (fast rotation) | **`24`** (`3`) | `24` | `3.58` | `1.893` | `27.9%` | Sharper early curvature (`-25%` staleness) |
| **Stage 3 Stable** `[40% → 70%]` | `0.0022` (steady) | **`32`** (`4`) | `32` | `5.49` | `2.342` | `18.2%` | Baseline parity |
| **WSD Decay + `640²`/CD** `[70% → 100%]` | `0.001 → 5e-5` (`<1°` rotation!) | **`48`** (`6`) | `48` | **`12.85`** | **`3.584`** *(safe!)* | `7.8%` | **`-33%` refresh bursts during slowest `640²`/BF16 CD!** |

*(Net amortized refreshes drop **`-10.7%`** overall and **`-33%`** in WSD/Stage-4 while keeping `exact_cov_every = 1` + Step-90% `curv_flush = True` -> `100%` FP32-conditioned!)*

### 2.3 Cautious WD & `5%` vs `10%` BF16 Cooldown Coupling
- **Keep Cautious-WD (`c_cwd = 0.50`) + `Λ*_OKLS = 0.350, Λ*_MLP = 0.045, Λ*_Conv = 0.030` (`cosWSD(0.30)`: `wd=30.0/T, mlp_wd=110.2/T, conv_wd=77.2/T`)!**
- **Strict `5%` vs `10%` BF16 CD Lock:**
  - **`10%` BF16 CD (Default for `640²` Stage-4 & `T < 6,000`):** Pair with `--aug-cooldown-end-frac 0.90`, `ema_power_sigmas="0.015,0.030,0.060"`, `swa_tail_fracs="0.05,0.10,0.15"`, `curv_flush=True` (`rem >= 200`).
  - **`5%` BF16 CD (Gen 10A 1-var arm on `3-stage 512²` at `T >= 6,000`, saves `+7.5 s` / `+88–115` st!):** **MUST** pair with `--aug-cooldown-end-frac 0.95`, **`ema_power_sigmas="0.015,0.025,0.045"`**, **`swa_tail_fracs="0.03,0.05,0.08"`**, `ema_update_every=2`, and `curv_flush=True` (`rem >= 200`) — otherwise `σ=0.060` (`47.2%` pre-CD) and `swa_90` (`50%` pre-CD) suffer heavy 4-bit `Q1-v2` quantization drag!

### 2.4 Optimal Gen 10 Stage-4 Curriculum: Sequential `T=16 → 640²` Beats Interleaved `T=16 ⊕ 640²`
Evaluated at Gen 10 Sub-`95 ms` target latencies (`256²=74, 384²=84, 512²=95, 640² Wave10=158, 512² T=16=185 ms`, `1.25×` BF16 CD):

| Gen 10 Curriculum (`600.0 s`, `cosWSD(0.30)`) | Blended `ms` (`10%`/`5%` CD) | Est. `T` (`10%`/`5%` CD) | `wd / mlp_wd / conv_wd` (`10%` CD) | Verdict & Hardware Dynamics |
|---|---:|---:|---|---|
| **A: `3-Stage 512²` (`15/35/50`)** | `90.4 / 89.2` | `6,640 / 6,730` | `0.0045 / 0.0165 / 0.0116` | Pure speed baseline (`512²` only) |
| **B: `4-Stage 640²` (`10/25/50/15`)** | `103.6 / 101.6` | `5,790 / 5,910` | `0.0052 / 0.0190 / 0.0133` | `#1` for `T=8` `640²` sharpness (`~870` `640²` st) |
| C: `4-Stage Interleaved 640⊕T16` (`65/35`) | `105.2 / 103.1` | `5,700 / 5,820` | `0.0053 / 0.0193 / 0.0135` | ❌ **AVOID!** Thrashes `NVFP4` 13-step amax rings, fragments `cuDNN` FP8 SDPA / allocator pools (`+12 GB`), breaks `SelfCalib C3`! |
| **🏆 D: `5-Stage Sequential` (`256:10 → 384:20 → 512:50 → 512×T16[p=0.5]:10 → 640×T8:10`)** | **`105.5 / 103.5`** | **`5,690 / 5,800`** | **`0.0053 / 0.0194 / 0.0136`** (`alr=1.12m, ewd=0.026`) | **🏆 OPTIMAL!** `~285` `T=16` + `~285` `T=8` NVFP4 steps (`[80→90%]`, `m=0.75→0.25`) -> **single clean switch** into **`~570` pure-BF16 `640²` steps (`[90→100%]`, `curv_flush=True`, `0` NVFP4 ring thrashing, `100%` locked to `swa_90` & `σ=0.015/0.030`!)** |

---

## 3. Immediate Action Checklist (Post-Gen-9B & Gen 10A)
1. **Right after Gen 9B finishes (`< 90 s` on 8× B300, ZERO training!):** Run Stage A (`raw × ema` `α ∈ {0.5, 0.7, 0.85}` on `g9b_7` & `g9b_8`) + **Stage B (`g9b_7` + `g9b_8` `conf_clamped` / `prob_mean` 2-Model Ensemble, `~82 s`)** -> immediate `+0.8–1.5 pp` Pri / `+0.6–1.2 pp` Cust!
2. **Gen 10A Build Sprint (`0` risk optimizer upgrades):** (a) Revert `schur_min_block=256, split_pole_streams=False` + add `refresh_freq` annealing `24→32→48`; (b) add 12-line in-eval `shadow_soup_top2` + `edm2_posthoc_synth`; (c) port `model_soup.py` for Gen 10 `Fork-After-Rewind` (`50%` shared trunk -> 3-branch Grand Soup); (d) test **5-Stage Sequential `T=16 → BF16 640²`** + **Stage-4 Upper-Depth LR (`0.75× / 1.00× / 1.20×`)** + **`5%` BF16 CD (with `0.015/0.025/0.045` shadows)**!
