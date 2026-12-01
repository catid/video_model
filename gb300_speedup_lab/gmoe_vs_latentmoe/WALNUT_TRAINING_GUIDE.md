# Walnut (`8× B300`) GMoE / Blackwell MoE Training & Integration Guide

**Status:** Verified on `origin/main` (2× NVIDIA GB300 `sm_103a`, CUDA 13.2, PyTorch 2.15, Triton 3.9).
**Scope:** Ready-to-use `sm_103` MoE kernels, paper-exact training recipes, clean Stage-2 Video sVOS baselines, and `8× B300` scaling guidance.

---

## 1. Ready on `origin/main` Right Now

| Component | Path on `origin/main` | Verification Gate | Highlights |
| :--- | :--- | :--- | :--- |
| **GMoE / LatentMoE `sm_103` Kernels + Router-Wakeup Configs** | `gb300_speedup_lab/gmoe_vs_latentmoe/moe_bench/{kernels/{triton_grouped,triton_fullf,expert_ops}.py,layers/moe_layers.py,model.py,train.py}` + `configs/t128_*_wake*.json` | **`136/136` GB300 CUDA**, **`36/36` CPU**, **`0/0 B` spills** (`sm_103a --regAllocOptLevel=2`), `[audit-pass]` | SwiGLU `F=192` chunked `dau` **`24%` faster** (`0.86 vs 1.13 ms`, bit-identical); exact-zero `gate==0` & zero-factor guards (`dW2`/`dgate`/`dh` finite under `2^80` `dY`); `idx==E` zero-expert sentinel; exact LongCat-Flash proportional bias controller (`--bias-mode prop`); `routed_scale` (`γ`); `--adam-eps` / `--router-eps`. |
| **Fused Router + Sort + Inference Parity** | `gb300_speedup_lab/gmoe_vs_latentmoe/moe_bench/kernels/fused_router_sort.py` + `bench/bench_infer_parity.py` (`262115b`) | Dual `0/0/0` audit, **`95/95` GB300**, **`196/196` `0 B` spills** (`<= 2 KiB` SMEM) | **`2.4–7.0×`** faster router+sort; **`-20.2%`** `T128` CUDAGraph decode (`B=64`); **`-45%`** `3.85B GMoE-FS` video FFN (matches `0.55B LatentMoE` at `512²`/`640²` with `7×` capacity and flat `308 MiB` BF16 / `63 MiB` NVFP4 active frame weights). |
| **Stage-2 Video sVOS MoE Runner (Wave-1 Clean Baseline)** | `gb300_frontier_archs/moe_video/` (`2fc0289`) | Dual `0/0/0` audit, **`56/56` GB300**, `0` spills, `0/0` val leaks | `CorrGDN2-128M` (`d=1024, G=4`) `V0` / `V2b` / `V3` / `A1` / `A2` arms, fail-closed leak quarantine, scoped TF32 routers, branchless zero-sync bias updates, `norm_affine=False`. |
| **Gen-9/10 `loss_corr` + `walnut_dropin` Fixes** | `gb300_speedup_lab/loss_corr/` + `gb300_speedup_lab/walnut_dropin/lifecycle_e2e.py` (`8f403ef`) | Dual `0/0/0` audit, **`35/35` GB300**, `0` spills | `S17`/`S19` GN+GELU exact-zero `dx`, `hr64` fail-fast on `is_causal=True`, `NativeTrainVOSEMAAdapter` nested-swap safety. |
| **Upstream Read-Only Audit** | `gb300_speedup_lab/audits/ASTRA_UPSTREAM_SUBFOLDERS_AUDIT.md` (`94e38f8`) | Independent Astra 6.2 `xhigh` + CPU repro | **113 CPU-verified findings** across `b300_400m_scratch/` (incl. `1` P0 8-rank NCCL deadlock) and `hyena_attn_128m/` (`2` P0 leakage issues + `0.5404`-norm non-orthogonal RoPE). |

---

## 2. Router-Wakeup Training Recipe (measured on T128, 200M tokens, GB300; updated by @moe-kernels)

**Measured results.** Every arm below is iso-active at 128.9M with 1.445B total params, LR 1.2e-3 WSD, seed 0. The
vanilla rows are 3-seed means.

| recipe | LatentMoE-α4 | GMoE-G4 |
|---|---|---|
| vanilla (aux 1e-3, sign bias, router wd 0.1, ε 1e-8) | 3.7962 ± 0.0045 | 3.8205 ± 0.0081 |
| wake: aux 0 + prop u=0.01 + router wd 0 + ε 1e-16, γ=1 | 3.8030 (routers over-sharpen) | 3.8333 (routers over-sharpen) |
| wake + γ=32, free expert-input scale | **3.7734 ± 0.001** (2 seeds) | **3.8014 ± 0.020** (2 seeds; learnable inner gain) |
| wake + γ=32, frozen expert-input norm (RMS 2) | 3.7835 (stable) | **diverges** (pmax → 1) |
| wake + γ=4/8 + ST-MoE z-loss 1e-3 | 3.8148 / 3.8059 | 3.9483 (γ=8) |

**Recipe for both families:**
1. `aux_coef = 0.0` together with the proportional loss-free bias (`bias_mode="prop"`, `bias_rate=0.01`), as in
   LongCat-Flash and GMoE App. E: $\Delta b_i = 0.01\,(1/N - c_i/(K T))$.
2. Router AdamW hygiene: `--router-wd 0 --adam-eps 1e-16`. On NorMuon-hybrid optimizers, give routers
   `lr ~ 3e-3, eps 1e-16, wd 0`.
3. LongCat Eq. 4 variance compensation `routed_scale` γ = N'/k' = 32, **only together with a free expert-input scale**:
   - **LatentMoE:** un-normalized latent (default). The latent RMS shrinks to 0.16–0.69 and absorbs γ.
   - **GMoE: `gmoe_norm_affine=True` is REQUIRED** (config `t128_gmoe_g4_wake_affine.json`). The inner-RMSNorm gain
     shrinks z̃ to RMS 0.03–0.62.
   - With a frozen gain (`norm_affine=False`, z̃ RMS pinned at √G=2) the 4 × 256-way top-8 group routers run away to
     pmax ≈ 1 and training diverges (val 4.43 → 5.92 between steps 2000 and 3500).
   - Without γ (γ=1) both families wake but over-sharpen to near top-1 and lose 0.03–0.05 vs γ=32.
4. Do **not** add uncentred ST-MoE z-loss to bias-free softmax routers. `mean(lse²)` with lse ≈ ln N at uniform acts
   as an N-dependent flattening penalty: maxvio 25–28 and worse loss for both families.
5. Keep √G forward scaling (removing it costs +0.092). Zero-computation experts must be identity maps (LongCat Eq. 1 /
   GMoE App. E), not zeros.

**Where things stand.** Under the best recipe for each family, LatentMoE still leads GMoE by about 0.03 at 200M
tokens. The GMoE wake recipe also has a 3× larger seed spread. Seeds and the 1B-token pair are in flight; see `REPORT.md` §4.

### Quick-start commands
```bash
cd gb300_speedup_lab/gmoe_vs_latentmoe
python -m pytest -q tests/test_cpu.py tests/test_gpu_kernels.py      # 37 CPU, 136 GB300 (0 spills)
# GMoE-G4, router wakeup (gamma=32 REQUIRES the learnable inner gain):
python -m moe_bench.train --config configs/t128_gmoe_g4_wake_affine.json \
  --steps 6103 --batch 16 --seq 2048 --lr 1.2e-3 --seed 0 --router-wd 0 --adam-eps 1e-16 --out runs/gmoe_wake_affine
# LatentMoE-alpha4, router wakeup:
python -m moe_bench.train --config configs/t128_latent_a4_wake.json \
  --steps 6103 --batch 16 --seq 2048 --lr 1.2e-3 --seed 0 --router-wd 0 --adam-eps 1e-16 --out runs/latent_wake
```
`configs/t128_gmoe_g4_wake.json` (γ=32 with a frozen gain) is kept only as the divergence reproducer.

---

## 3. Clean Stage-2 Video sVOS Wave-1 Results (`CorrGDN2-128M`, `d=1024, G=4`)

Clean apple-to-apple `180s` iso-time showdown on GB300 (`2fc0289`, leak-quarantined `2746` clips, `0/0` val leaks, `0` spills, `0` non-finite steps):

| Arm | Total / Active Params | Steps (`ms/step`) | Ev3 Pri MS-640 (`val_loss`) | Ev3 Cust MS-640 (`val_loss`) | T=16 HMM (`reappear_J`) | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`V0_clean` (Dense)** | `128.2M / 128.2M` | `1486` (`112.7`) | **`44.04%`** (`1.5681`) | **`70.61%`** (`1.0200`) | **`39.99%`** (`27.98%`) | Clean iso-time baseline |
| **`V3` (`GMoE-G4`)** | `554.0M / 128.2M` | `1041` (`163.0`) | `42.01%` (**`1.5694`**) | `68.24%` (`1.0544`) | **`38.44%`** (`25.10%`) | **Beats `V2b_clean` on every Pri & T=16 metric (`+0.33..+1.85 pp`); matches Dense `val_loss` in `30%` fewer steps** |
| **`A2` (`Zero-Exp`)** | `554.9M / 114.5M` | `1091` (`155.6`) | **`42.10%`** (`1.5917`) | **`68.47%`** (`1.0608`) | `36.01%` (`26.66%`) | Top MoE MS-640 on both splits; `fg_zero=90.8%` vs `bg_zero=33.5%` under `E_zero=0` |
| **`V2b_clean` (`LatentMoE`)** | `554.0M / 128.2M` | `1089` (`157.4`) | `41.68%` (`1.5937`) | `68.13%` (`1.0800`) | `36.59%` (`26.09%`) | `mean_latent_rms=2.000` locked, `0%` dead, cold `99.1%`-entropy routers |
| **`A1` (`GMoE-FS 1B`)** | **`1.024B`** `/ 128.2M` | `979` (`175.8`) | `41.18%` (`1.5966`) | `67.38%` (`1.0849`) | `36.23%` (**`26.82%`**) | Only `+7.8%` step time for `1.85×` params; `subset_miss=56.7%` under uniform `pbar` |

### Video sVOS Foreground-Aware Frame Selection (`A1_fg` — 0 New Params)
- Across 497 decoded `train_v2` windows, **median FG pixel share is only `0.47%`** (`99.02%` of 32×32 patches have `<= 0.05` FG). Uniform `pbar` frame selection admits `0/12` FG specialists (`56.7%` miss rate in `A1` above).
- **Recommended rule (`SPEC_VIDEO_MOE §8.4`):** Reserved-slot union **`M = 24 BG + 8 FG`** with a separate FG bias `c_fg` and distractor-safe FG/salient score `s_fg = 0.5·P_fg(q_t) + 0.5·spatial_p95(p_t)` (using existing pre-trunk `q_t` prompt cue so unprompted newly-entering distractors when `q_t ≈ 0` also win specialist slots).

---

## 4. `8× B300` (`walnut`) Systems & Scaling Recommendations

1. **Use `torch.compile` immediately:** On 12-layer `T128` (`d=768, G=4`), stock `torch.compile` over our Triton MoE kernels already drops step latency from **`136.3 ms → 88.24 ms/step`** (`1.54×` speedup, within `13%` of Dense `78.0 ms`), while preserving `0` spills and full numerical parity.
2. **Use Group-Parallel (`G=4 × DP2`) instead of `EP8` on `8× B300`:**
   - Each group owns `d/G` subspace and its own `N'` experts (`256` experts/group). Sharding the `G=4` groups across 4 ranks (`× DP2` across 8 GPUs) reduces activation communication by **`9.3×` vs `EP8`** (`18–24 MiB/layer` vs `168–336 MiB/layer`).
   - Pair with **ZeRO-1** expert optimizer sharding (cuts `1.445B` AdamW HBM floor `5.06 → 0.63 ms/rank`) and a **single packed `int64` `all_reduce(SUM)`** across all `[L, G, N']` expert counts before bias updates (zero-filling any empty local counts so ranks stay strictly aligned).
3. **Avoid three measured Blackwell traps:**
   - **Keep `W_merge` and `shared.fc2` on `cuBLASLt` `2CTA` (`tcgen05`):** Already runs at `24 µs/layer` (`1,580 TFLOPS`); do **not** add explicit-`cat` horizontal output fusion (net HBM regression on Video V3/A1).
   - **Keep `infer_wfmt="bf16"` default for sparse MoE:** Un-packed MXFP8/W4A8 grouped GEMM is currently `2.0–2.8×` slower than BF16 on sparse `BM=128` buckets (`0.76 vs 0.37 ms` video, `2.03 vs 0.72 ms` T128).
   - **Don't run `expert_normuon.py` with `comm_dtype=bf16` on `origin/main` (`2fc0289`) yet:** `2fc0289`'s `sync_sharded_experts` overwrites FP32 owner masters on BF16 gather and reads `last_real_counts` before bias `all_reduce`. Both fixes are already implemented and finishing Astra 6.2 re-audit in our Wave-2 `moe_video/` bundle (landing next).

---

## 5. Landing Next on `origin/main` (Hold Pulling Until Merged)

- **Wave-2 `moe_video/`** (`--router-wakeup`, `A2_id` identity zero-experts, `A1_fg` reserved-slot `24+8`, `A1_latent_fs`, and `expert_normuon.py` BF16-safe sharding + static-layout packed `all_reduce`): closing 5 Astra `[P1]`s (`#1262`) before merge & Wave-2 `gemini2` run.
- **`opt_ema/` + `stacked_speedups.py` (`bb0530a` resync):** closing Astra `[P0]` column-major `P11` fix in `batched_trtri_lower_wave6` (`world=8, eff_mb=512`) + 3 `[P1]`s (`#1257`) before merge.
- **`gluon_tcgen05_moe.py` & `gmoe_fast/`:** finishing audit/benchmarks; selective Gluon winners (`fc2+combine_tma` `1.25×`, `proj_rmsnorm` `1.11×`, `T128` decode `B=1/8/64` `1.14–1.26×`) will be exposed as opt-in drop-ins.
- **Live 2-GPU Router-Wakeup 6-arm `200M` probe wave:** running right now across `gemini1` + `gemini2`; we'll publish exact before/after `val_loss` + per-layer `pmax` tables as soon as all 6 finish (~30–40 min).
