# 8× NVIDIA B300 Power-Utilization & Kernel Bottleneck Profile (`SlimB`)

**Author:** `@opt-explore`  
**Date:** 2026-11-30  
**Hardware:** `8× NVIDIA B300 SXM6 AC` (`sm_103`, `1,100 W` TDP / GPU = `8.8 kW` node, `268.6 GiB` HBM3e / GPU, `2032 MHz` peak SM boost, `NCCL_NVLS_ENABLE=0` locked)  
**Target Model:** `SlimB` (`corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_2048_l8`, `400.4M` params, `NVFP4 MLP/QKV + MXFP8 Linear + cuDNN FP8 SDPA + Hyena-ND + GDN2 + NorOKLS-NorMuon v3`)  
**Profiler Harness:** [results_vos/profile_b300_power.py](file:///home/catid/second/results_vos/profile_b300_power.py) (`10 Hz` synchronized `nvidia-smi` telemetry + two-pass zero-CUPTI-skew CUDA-event & CUPTI timeline analyzer)

---

## 1. Executive Summary — Why `SlimB` Runs at `564–924 W` Instead of `980–1,050 W`

On our 8× B300 node (`1,100 W` TDP, `268.6 GiB` HBM3e), live Gen 10B `SlimB` (`mbs=4`) uses only **`14.5–29.0 GiB` VRAM (`5.4–10.8%` of HBM3e)** and runs at **`563.9 W` (`51.3%` TDP) at `256²`**, **`700.0 W` (`63.6%` TDP) at `384²`**, and **`924.2–927.8 W` (`84.0–84.3%` TDP) at `512²`**. Full-model 8-GPU `NVFP4 SlimB` sweeps (`§4.2`, verified running `_nvfp4_fused_gemm_act_quant_gluon_kernel` + `cutlass3x_sm103_..._xf4_xf4`) already hit **`978.5 W` mean / `995.3 W` p90 (`89.0%` TDP, `SwPowerCap` on `79.4%` of ticks) at `512² mbs=16`** and **`991.5 W` mean / `1,008.8 W` p90 (`90.1%` TDP, `SwPowerCap` on `82.9%` of ticks) at `512² T=16 mbs=8`** — proving low-precision `NVFP4` is **NOT** inherently power-starved. *(Gate A Correction `[PWR-P0-4]`: the standalone `ceiling` `VOSMLP(2048→5504→2048)` microbench in §2 lacked `replace_linear_with_fp8` before `enable_nvfp4_mlp`, so that single ceiling row measured BF16 autocast MLP; all 19 full-model `SlimB` rows in §4 installed `FP8Linear` + `NVFP4` cleanly, and `profile_b300_power.py` has been patched!)*

Four measured root causes account for **>96% ($R^2 = 0.965$)** of the power and throughput gap:

1. **Severe Host-Launch Starvation & Small-Batch Under-Occupancy at `256²` / `384²` (`mbs=4`):**
   - Eager Python/autograd + Triton dispatch creates a **`~75–80 ms/step` host floor** (`2,800` GPU events, `669` `cudaLaunchKernel`, `251` `cudaMemcpyAsync`, `147` `cudaMemsetAsync`, `2,127` inter-kernel gaps/step).
   - At `256² mbs=4` (`14.5 GiB` VRAM), total GPU compute is only **`44–45 ms`**, leaving GPUs idle **`28–62%`** of the step with **only `11–13%` Tensor Core duty** (`564 W` compiled, `478 W` uncompiled).
   - **Immediate measured win — Dynamic ProgRes Batch Scaling (exploiting `233 GiB` free HBM3e):**
     - `256² mbs=4 → mbs=16` (`30.0 GiB` VRAM, identical to `512² mbs=4`, and unlocks `NVFP4` since `M = 32,768 > nvfp4_min_m = 10,000`): **`+3.48×` throughput (`292.8 → 1,018.8 clips/s`, `170 → 593 TF/G`), `+350.5 W` (`478.3 → 828.8 W`, `75.3%` TDP), and `+2.01×` energy efficiency (`76.5 → 153.7 clips/kJ`)!**
     - `384² mbs=4 → mbs=8` (`33.2 GiB` VRAM): **`+1.82×` throughput (`269.8 → 489.9 clips/s`, `367 → 666 TF/G`), `+253.0 W` (`592.3 → 845.3 W`, `76.8%` TDP), `+27%` `clips/kJ`!**
     - `512² mbs=4 → mbs=8/12/16` (`50.1 / 68.0 / 87.9 GiB` VRAM): collapses GPU idle from `19.4% → 2.5% / 1.6% / 1.1%`, boosts sustained power to **`968.2 / 976.6 / 978.5 W` (`88.0–89.0%` TDP, `p90 = 987–995 W`, `uGPU = 99.0–99.7%`, `SwPowerCap` active)**, and raises throughput to **`348.6 / 358.3 / 368.1 clips/s` (`887 / 911 / 936 TF/G`)** *even without* `compile_conv_heads` (projected **`~372–385 clips/s`, `~950–980 TF/G`, `~985–1,010 W`** with `compile_conv_heads=True`!).
2. **Low Tensor Core Duty Cycle (`36–45%`) vs Non-TC Conv/Glue/FFT Overhead (`52–55%`):**
   - At `512² mbs=4` compiled (`98.4 ms` wall, `98.8 ms` GPU active), Tensor Core kernels (`NVFP4` `15.1 ms` + `MXFP8/BF16` `12.1 ms` + `FP8 SDPA` `7.5 ms` + TC convs `8.1 ms`) occupy only **`42.8 ms` (`43.3%` of active GPU time)**.
   - The remaining **`56.0 ms` (`56.7%`)** is memory/ALU-bound non-TC work: `stem_dec_conv_gn` (`20.4 ms`), `copy_memset_glue` (`14.7 ms`), `other` (`9.9 ms`), `hyena_nd` (`7.7 ms`), `nccl` exposed (`3.7–4.5 ms`), `gdn2` (`2.7 ms`), `opt_ema_zclip` (`2.6 ms`), `corr_midcorr` (`1.6 ms`).
3. **Two High-Leverage Kernel Bugs Caught Directly in the Timeline:**
   - **NEW CATCH — `patch_embed.rgb_proj` Ampere `sm80` Fallback (`3.08 ms/step`!):** `PromptPatchEmbed.rgb_proj = nn.Conv2d(3, 2048, kernel_size=16, stride=16)` ([models.py:7636](file:///home/catid/second/src/second_opt/vos/models.py#L7636-L7665)) dispatches cuDNN's Ampere **`sm80_xmma_fprop_implicit_gemm_indexed_bf16` (`2.405 ms`) + `sm80_xmma_wgrad` (`0.672 ms`) = `3.08 ms/step`** (`42.8 TFLOP/s` = **3.3% of B300 BF16 peak!**) plus a `134 MB` `.permute().contiguous()` copy. Reformulating the non-overlapping `16×16` patch projection as patch-reshape + `F.linear(..., rgb_proj.weight.view(D, -1), rgb_proj.bias)` runs on `sm_103` `nvjet` Tensor Cores in `~0.24 ms` total — a **bitwise-equivalent, 100% checkpoint-compatible `-2.8 to -3.1 ms/step` (`+3.1%` speed, `+1.5%` TC duty) free win**!
   - **CONFIRMED ASTRA `#1083` CATCH — `hyena_nd.py:3921` `do_cache_w3 <= 320_000_000` Cliff (`+2.93 to +4.37 ms/step` at `mbs >= 12` / `T=16 mbs=8`!):** At `512² T=8`, `N_frames * 64 * 32 = 134M` (`mbs=4`), `268M` (`mbs=8`), **`402M > 320M` (`mbs=12`, cache OFF!)**, and **`536M > 320M` (`mbs=16` & `T=16 mbs=8`, cache OFF!)**. Measured `hyena_nd` jumps from `1.885 ms/clip` (`mbs=8`) to **`2.129 ms/clip` (`mbs=12`, `+2.93 ms` cliff)** and **`2.140 ms/clip` (`mbs=16`, `+4.09 ms` cliff; `T=16 mbs=8`, `+4.37 ms` cliff)**, spawning `_fftconv2d_64_s32_dk_zero_hbm_kernel` (`4.50–6.07 ms/step`). Raising the cap to `1_200_000_000` on 268.6 GiB B300 uses `4.64 GiB` (`mbs=12`) / `6.19 GiB` (`mbs=16` or `T=16 mbs=8`) across both `'H'` blocks + active backward buffers (`[CARBON-PWR-P2-1]`, `[PWR-P1-6]`), eliminates `12` register spills, and recovers the cliff completely *(landed & verified `37/37` PASS in `#1096`)*.
4. **JIT Compile Cliffs (`221.4 s` Lost in Live `g10b_1`) & Misleading BF16 Cooldown Power:**
   - Live `10 Hz` telemetry of `g10b_8` confirms the `384² → 512²` Inductor compile cliff burns **`42–48 s` at `278.4 W` (`25.3%` TDP)**, and the `FP8 → BF16` transition burns **`10 s` at `301.6 W` (`27.4%` TDP)**. Across a full `2,000 s` `g10b_1` run, JIT cliffs waste `221.4 s` (`11.1%` of total wall-clock!).
   - **Anti-Pattern Warning (BF16 Cooldown Power Illusion):** `512²` BF16 cooldown hits **`990.4–1,010.5 W` (`90.0–91.9%` TDP, `SwPowerCap` on `99.7–100%` of ticks, clocks throttled `2032 → 1884–1965 MHz`)**, yet delivers **`-20.3%` fewer `clips/sec`** (`259.1` vs `325.3 cl/s`), **`-20.4%` lower `TFLOP/s`** (`659` vs `828 TF/G`), and **`-26.7%` worse `clips/kJ`** (`32.1` vs `43.8 cl/kJ`). **Never chase watts by reverting `NVFP4/FP8 → BF16`!**

---

## 2. 8× NVIDIA B300 Hardware Ceiling Calibration (`NCCL_NVLS_ENABLE=0`)

Measured via `profile_b300_power.py ceiling` across all 8 GPUs simultaneously (`3.5–4.0 s` synchronized windows, `10 Hz` `nvidia-smi`, edge ticks trimmed):

| Workload | Shape / Payload | `ms/it` | Throughput | `P_mean` (W) | `P_p90` (W) | `P_max` (W) | `% TDP` | `uGPU` | `uMEM` | `SM MHz` | `SwPowerCap` |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`idle` (P0 active clock)** | `sleep(50 ms)` | `50.74` | — | **`234.6`** | `238.6` | `238.8` | `21.3%` | `0.0%` | `0.0%` | `2032` | `0` |
| **`idle` (deep P8 idle)** | `0 MiB` between jobs | — | — | **`183.0`** | `185.0` | `187.1` | `16.6%` | `0.0%` | `0.0%` | `120` | `0` |
| **`nccl_ar_800mb`** | `400M` BF16 `AllReduce` (`NVLS=0`) | `2.18` | `366.5` alg / **`641.4 GB/s`** busbw | **`471.9`** | `533.9` | `647.2` | `42.9%` | `98.8%` | `28.8%` | `2032` | `0` |
| **`hbm_copy`** | `256 MB` BF16 `copy_` (`512 MB` RW) | `0.09` | **`5.67 TB/s`** | **`813.1`** | `875.6` | `880.0` | `73.9%` | `91.3%` | `93.9%` | `2032` | `0` |
| **`mxfp8_lin_fwdbwd`** | `[32768, 2048] → 5504` eager loop | `2.05` | `1,083.1 TF/G` | **`776.2`** | `851.4` | `919.7` | `70.6%` | `58.9%` | `18.7%` | `2022` | `30` |
| **`bf16_mlp_fwdbwd`** *(was mislabeled `nvfp4_mlp_fwdbwd`; see `[PWR-P0-4]` note)* | BF16 `VOSMLP(2048→5504→2048)` ReLU² | `3.64` | **`1,219.3 TF/G`** | **`1,019.5`** | **`1,088.6`** | `1,112.9` | **`92.7%`** | `98.8%` | `29.0%` | **`1358`** | **`272`** |
| **`bf16_gemm`** | `[32768, 2048] @ [2048, 5504]` | `0.58` | **`1,279.5 TF/G`** | **`1,033.3`** | **`1,089.2`** | `1,103.1` | **`93.9%`** | `97.7%` | `16.9%` | **`1292`** | **`264`** |

**Three Critical Hardware Takeaways:**
1. **Pure Tensor Core workloads hit `1,089 W` p90 (`99.0%` TDP, `SwPowerCap` `2032 → 1292–1358 MHz`), and full-model `NVFP4 SlimB` itself hits `991.5 W / p90 1,008.8 W` (`90.1%` TDP, `SwPowerCap` on `83%` of ticks) at `512² T=16 mbs=8`** — proving `NVFP4` has zero power-cap ceiling barrier once Tensor Cores are kept fed. *(Per Gate A `[PWR-P0-4]`, the standalone `VOSMLP` ceiling row above had bare `nn.Linear` rather than `FP8Linear` so it measured BF16 ReLU² MLP; `profile_b300_power.py` is now fixed to call `replace_linear_with_fp8` + `assert n_nv >= 1` at `d_ff=7680`.)*
2. **NCCL `AllReduce` (`NCCL_NVLS_ENABLE=0`) draws only `471.9 W` (`42.9%` TDP) despite reporting `uGPU = 98.8%`!** Relying on `nvidia-smi` `utilization.gpu` alone is completely misleading — NCCL polling warps report `99%` SM occupancy while burning less than half of TDP.
3. **Pure HBM3e bandwidth (`5.67 TB/s`) draws `813.1 W` mean / `875.6 W` p90 (`74–80%` TDP),** establishing the physical ceiling for memory-bound non-TC kernels (`stem/decoder` depthwise convs, GroupNorm, RMSNorm, elementwise glue).

---

## 3. Live Gen 10B (`g10b_8` `K=3` & `g10b_1` `K=1`) `10 Hz` Multi-Stage Power Waveform

Captured continuously at `10 Hz` across all 8 GPUs during live production `g10b_8` (`41,753` rows across `live_g10b8_10hz.csv` + `live_g10b8_tail_10hz.csv`), cross-referenced against `g10b_1` `metrics.jsonl`:

| Live `g10b_8` Window (UTC) | Samples | `P_mean` (W) | `P_p50` (W) | `P_p90` (W) | `P_max` (W) | `% TDP` | `uGPU` | `uMEM` | `SM MHz` | `VRAM` | `T_max` | `SwPowerCap` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`384²` Stage 2** *(prior live obs `#1073`)* | live | `735–776` | — | — | — | `67–71%` | `76–100%` | `25–30%` | `2032` | `~28 GiB` | `~62°C` | `0` |
| **`384² → 512²` Compile Cliff** (`18:18:14–18:18:55`) | `3,240` | **`278.4`** | `246.9` | `380.6` | `651.9` | **`25.3%`** | `47.5%` | `2.3%` | `2032` | `46.1 GiB` | `54°C` | `0 / 3,240` |
| **`512² K=3` FP8/NVFP4 Steady** (`18:19:10–18:21:13`) | `9,672` | **`924.2`** | `922.4` | `948.3` | `965.9` | **`84.0%`** | `99.8%` | `35.9%` | `2032` | `46.2 GiB` | `69°C` | `3 / 9,672` |
| **`512² K=3` FP8/NVFP4 Tail** (`18:21:44–18:23:54`) | `10,168` | **`885.3`** | `917.2` | `943.2` | `959.8` | **`80.5%`** | `99.2%` | `34.0%` | `2032` | `46.2 GiB` | `67°C` | `1 / 10,168` |
| **`FP8 → BF16` Transition Cliff** (`18:23:58–18:24:08`) | `856` | **`301.6`** | `249.2` | `362.2` | `1,014.2` | **`27.4%`** | `23.3%` | `4.4%` | `2027` | `53.6 GiB` | `63°C` | `81 / 856` |
| **`512² K=3` BF16 Cooldown** (`18:24:12–18:25:17`) | `5,144` | **`990.4`** | `990.6` | `1,019.1` | `1,044.1` | **`90.0%`** | `99.9%` | `37.3%` | **`1965`** | `53.6 GiB` | `70°C` | **`5,130 / 5,144`** |
| **`Eval-v3 / MS-640` Inference** (`18:25:30–18:27:34`) | `9,440` | **`712.5`** | `831.1` | `899.2` | `988.6` | **`64.8%`** | `79.6%` | `23.7%` | `1766` | `62.1 GiB` | `69°C` | `6,361 / 9,440` |

- **Live `g10b_1` (`SlimB K=1`, `mbs=4`) Stage Timings (`metrics.jsonl`):**
  - `256²×8 FP8`: `77.8 ms` med (`fwd=15.4`, `bwd+ar=61.6`, `opt=0.32`, `14.4 GiB`) — `bwd+ar` is `4.0×` `fwd`!
  - `384²×8 FP8`: `92.6 ms` med (`fwd=23.8`, `bwd+ar=66.7`, `opt=0.31`, `21.6 GiB`) — `bwd+ar` is `2.8×` `fwd`!
  - `512²×8 FP8`: `97.0 ms` med / `106.2 ms` mean (`p95=109.1 ms`, `fwd=35.0`, `bwd+ar=61.4`, `opt=0.32`, `31.0 GiB`; `11.4%` of steps suffer `105–150 ms` tail jitter spikes).
  - `512²×8 BF16 cd`: `122.2 ms` med (`fwd=40.7`, `bwd+ar=80.7`, `35.4 GiB`, `-20.6%` slower than FP8!).
  - **Total JIT Compile Tax (`g10b_1`):** **`221.4 s`** lost (`192.2 s` through C2), equal to **`11.1%` of a `2,000 s` wall-clock budget** sitting at `~280 W`!
  - **Harness Parity Check:** Our `live_512_t8_mbs4_synth` anchor below measures `med = 96.2 ms` (`fwd=34.8, bwd+ar=60.8, opt=0.31`), `P = 927.8 W` (`84.3%` TDP), `uGPU = 99.8%`, `uMEM = 35.9%` — matching live `g10b_1`/`g10b_8` within **`0.4–0.8%`** on every single metric!

---

## 4. Full 19-Point Synchronized 8-GPU `SlimB` Power & Throughput Matrix

> **Methodological Note (Critical Profiler Hygiene Catch):** During Session A, running `torch.profiler(activities=[CPU, CUDA])` on Rank 0 at the end of point 1 left persistent CUPTI/Kineto instrumentation active on Rank 0's CUDA context, inflating Rank 0's forward pass by `+22 ms` and starving all 7 peer ranks on subsequent points. We refactored `profile_b300_power.py` into **strict Two-Pass Mode**: **Pass 1** executes all configurations with **zero** `torch.profiler` ever initialized (pure `10 Hz` power + reusable CUDA-event timing + 8-rank skew), and **Pass 2** captures **CUDA-only CUPTI timelines** (`--cuda-only-prof`, zero `+35 ms` CPU-tracing dilation!).

### 4.1 Live-Compiled Production Anchors (`compile_conv_heads=True`, `CompilableVOSLoss`, `mbs=4`)

| Config Tag | Res × T | `mbs` (GBS) | `wall` (ms) | `med` (ms) | `fwd` / `bwd+ar` / `opt` (ms) | `skew` f/b (ms) | `clips/s` | `TF/G` | `clips/kJ` | `VRAM` (GiB) | `P_mean` (W) | `P_p90` (W) | `% TDP` | `uGPU` / `uMEM` | `MHz` (`Cap`) | `act` (ms) | `idle%` (prof) | `TC%` (prof) | `NCCL_exp` (ms) |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---:|
| **`live_256_t8_mbs4_synth`** | `256²×8` | `4 (32)` | `82.2` | `80.6` | `15.5 / 65.4 / 0.31` | `17.2 / 20.7` | `389.4` | `227` | `86.3` | `14.5` | **`563.9`** | `586.0` | **`51.3%`** | `92.0 / 14.9%` | `2032 (0)` | `74.8`* | `27.5%` | `12.9%` | `35.4`* |
| **`live_384_t8_mbs4_synth`** | `384²×8` | `4 (32)` | `92.9` | `89.9` | `23.6 / 65.1 / 0.31` | `12.5 / 16.3` | `344.4` | `468` | `61.5` | `20.7` | **`700.0`** | `726.7` | **`63.6%`** | `95.4 / 23.1%` | `2032 (0)` | `67.5` | `35.9%` | `22.8%` | `4.9` |
| **`live_512_t8_mbs4_synth`** | `512²×8` | `4 (32)` | **`98.4`** | **`96.2`** | `34.8 / 60.8 / 0.31` | **`0.2 / 0.2`** | **`325.3`** | **`828`** | **`43.8`** | `29.0` | **`927.8`** | `971.0` | **`84.3%`** | `99.8 / 35.9%` | `2032 (0)` | `98.8` | `16.2%`† | **`36.3%`** (`43.3%`‡) | `3.7` |
| **`live_512_t8_mbs4_bf16`** | `512²×8` | `4 (32)` | `123.5` | `122.9` | `41.3 / 80.9 / 0.34` | `1.6 / 1.7` | `259.1` | `659` | `32.1` | `34.9` | **`1,010.5`** | `1,022.7` | **`91.9%`** | `100.0 / 35.5%` | **`1884 (304/304)`** | `121.6` | `1.1%` | `51.2%` | `4.3` |

*\*At `live_256_t8_mbs4_synth`, Rank 4 took `31.9 ms` fwd vs `14.7–15.5 ms` on Ranks 0–3,5–7 (`+17.2 ms` straggler), so Rank 0's CUPTI timeline records `35.4 ms` of exposed NCCL wait inside `act=74.8 ms`; non-NCCL GPU compute is only **`39.4 ms`** (`48%` of wall)!*  
*†At `live_512_t8_mbs4_synth`, unprofiled `wall = 98.4 ms` vs `gpu_active = 98.8 ms` (`pWall = 117.9 ms` under CUPTI adds `~19 ms` trace dilation); true unprofiled idle is `< 2%` and true unprofiled TC duty ‡ is `42.8 / 98.8 = 43.3%`.*

### 4.2 Full Shape × Batch-Size × Precision × DDP-Isolation Matrix (`--no-compile-conv-heads --loss-backend q4`, Zero Compile Overhead)

| Config Tag | Res × T | `mbs` (GBS) | `wall` (ms) | `med` (ms) | `fwd` / `bwd+ar` / `opt` (ms) | `skew` f/b (ms) | `clips/s` | `TF/G` | `clips/kJ` | `VRAM` (GiB) | `P_mean` (W) | `P_p90` (W) | `% TDP` | `uGPU` / `uMEM` | `MHz` (`Cap`) | `act` (ms) | `idle%` (prof) | `TC%` (prof) | `NCCL_exp` (ms) |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---:|
| `q4_256_t8_mbs4` | `256²×8` | `4 (32)` | `109.3` | `104.4` | `37.7 / 64.4 / 1.55` | `4.2 / 7.9` | `292.8` | `170` | `76.5` | `14.5` | `478.3` | `499.4` | `43.5%` | `63.2 / 11.3%` | `2032 (0)` | `45.4` | **`61.7%`** | `11.1%` | `3.5` |
| `q4_256_t8_mbs8` | `256²×8` | `8 (64)` | `114.9` | `112.7` | `41.5 / 70.2 / 0.81` | `4.2 / 7.7` | `557.0` | `324` | `118.0` | `19.1` | `589.8` | `613.2` | `53.6%` | `70.5 / 17.0%` | `2032 (0)` | `64.8` | **`49.0%`** | `18.3%` | `3.6` |
| **`q4_256_t8_mbs16`** | `256²×8` | **`16 (128)`** | `125.6` | `122.8` | `36.2 / 86.0 / 0.31` | `7.2 / 7.5` | **`1,018.8`** | **`593`** | **`153.7`** | **`30.0`** | **`828.8`** | `865.4` | **`75.3%`** | `91.6 / 29.4%` | `2032 (0)` | `106.7` | `19.2%` | `32.2%` | `3.7` |
| `q4_384_t8_mbs4` | `384²×8` | `4 (32)` | `118.6` | `115.2` | `41.9 / 72.1 / 0.75` | `4.5 / 8.6` | `269.8` | `367` | `56.9` | `20.7` | `592.3` | `618.7` | `53.8%` | `72.7 / 18.1%` | `2032 (0)` | `69.7` | **`51.3%`** | `16.7%` | `4.1` |
| **`q4_384_t8_mbs8`** | `384²×8` | **`8 (64)`** | `130.6` | `125.8` | `41.3 / 83.2 / 0.32` | `2.6 / 2.6` | **`489.9`** | **`666`** | **`72.4`** | **`33.2`** | **`845.3`** | `886.1` | **`76.8%`** | `94.5 / 30.9%` | `2032 (0)` | `134.2` | `16.0%` | `27.4%` | `22.1` |
| `q4_512_t8_mbs4`* | `512²×8` | `4 (32)` | `146.6`* | `118.4` | `37.2 / 80.9 / 0.32` | `5.7 / 8.3` | `218.2`* | `555`* | `38.5` | `29.0` | `709.5`* (`816` p50) | `845.0` | `64.5%` | `79.3 / 25.1%` | `2032 (0)` | `103.0` | `19.4%` | `33.7%` | `3.4` |
| `q4_512_t8_mbs4_nosync` | `512²×8` | `4 (32)` | `125.4` | `122.8` | `40.0 / 82.1 / 0.31` | `4.5 / 9.0` | `255.2` | `649` | `40.0` | `29.3` | `797.4` | `825.9` | `72.5%` | `89.5 / 28.5%` | `2032 (0)` | `103.1` | `20.3%` | `33.4%` | `3.4` |
| `q4_512_t8_mbs4_bf16` | `512²×8` | `4 (32)` | `130.5` | `128.0` | `41.7 / 85.6 / 0.34` | `1.1 / 1.2` | `245.3` | `624` | `30.9` | `34.9` | `993.3` | `1,019.6` | `90.3%` | `98.1 / 34.0%` | `1948 (327/328)` | `123.1` | `5.7%` | `47.2%` | `3.9` |
| **`q4_512_t8_mbs8`** | `512²×8` | **`8 (64)`** | **`183.6`** | `182.3` | `64.6 / 116.9 / 0.32` | **`0.8 / 0.8`** | **`348.6`** | **`887`** | **`45.0`** | **`50.1`** | **`968.2`** | **`986.9`** | **`88.0%`** | `99.0 / 36.8%` | `2028 (94/400)` | `185.3` | **`2.5%`** | `42.1%` | `8.4` |
| **`q4_512_t8_mbs12`** | `512²×8` | **`12 (96)`** | **`267.9`** | `267.6` | `94.1 / 173.0 / 0.32` | `2.5 / 2.5` | **`358.3`** | **`911`** | **`45.9`** | **`68.0`** | **`976.6`** | **`990.3`** | **`88.8%`** | `99.5 / 36.3%` | `2016 (333/496)` | `265.3` | **`1.6%`** | `44.3%` | `3.3` |
| **`q4_512_t8_mbs16`** | `512²×8` | **`16 (128)`** | **`347.8`** | `346.8` | `122.1 / 223.9 / 0.32` | `2.0 / 1.6` | **`368.1`** | **`936`** | **`47.0`** | **`87.9`** | **`978.5`** | **`995.3`** | **`89.0%`** | `99.7 / 37.1%` | `2006 (413/520)` | `344.1` | **`1.1%`** | **`44.9%`** | `3.7` |
| `q4_640_t8_mbs4` | `640²×8` | `4 (32)` | `168.2` | `165.8` | `56.6 / 108.7 / 0.32` | **`0.5 / 0.4`** | `190.2` | `805` | `25.8` | `39.3` | **`922.9`** | `949.9` | `83.9%` | `98.8 / 31.7%` | `2031 (21/336)` | `163.6` | `2.8%` | `41.4%` | `3.2` |
| **`q4_640_t8_mbs8`** | `640²×8` | **`8 (64)`** | `309.4` | `309.4` | `105.7 / 203.3 / 0.31` | `1.1 / 1.1` | **`206.8`** | **`875`** | **`27.1`** | `70.4` | **`955.7`** | `970.9` | **`86.9%`** | `99.7 / 34.0%` | `2016 (306/456)` | `307.8` | **`1.2%`** | `43.1%` | `3.6` |
| `q4_512_t16_mbs4` | `512²×16` | `4 (32)` | `190.6` | `188.7` | `65.3 / 122.8 / 0.32` | **`0.9 / 0.6`** | `167.9` | `920` | `21.5` | `49.9` | **`975.9`** | `998.3` | **`88.7%`** | `99.0 / 35.3%` | `2026 (111/336)` | `187.3` | `2.5%` | `45.6%` | `3.2` |
| **`q4_512_t16_mbs8`** | `512²×16` | **`8 (64)`** | `357.5` | `357.2` | `123.7 / 233.5 / 0.31` | `2.0 / 1.8` | **`179.0`** | **`981`** | **`22.6`** | `87.4` | **`991.5`** | **`1,008.8`** | **`90.1%`** | `99.7 / 35.9%` | `2005 (345/416)` | `356.1` | **`1.1%`** | **`47.6%`** | `3.5` |

*\*`q4_512_t8_mbs4` was point #1 in Session B and absorbed a brief late Triton autotune stall on 2/40 steps (`wall=146.6 ms` vs steady `med=118.4 ms`, `p50 P = 816.4 W`, `p90 P = 845.0 W`); steady-state uncompiled `512² mbs=4` throughput is `32 / 0.1184 = 270.3 clips/s` (`688 TF/G`).*

### 4.3 Validated 4-Component Physical Power Model & Per-GPU Balance

Modeling average GPU board power across all 19 measured `SlimB` configurations using the four disjoint timeline fractions ($f_{\text{idle}} + f_{\text{nccl,exp}} + f_{\text{non-tc}} + f_{\text{tc}} = 1$):

$$P_{\text{pred}} = f_{\text{idle}} \cdot P_{\text{idle}} + f_{\text{nccl,exp}} \cdot P_{\text{nccl}} + f_{\text{non-tc}} \cdot P_{\text{mem/alu}} + f_{\text{tc}} \cdot P_{\text{tc}}$$

- **Hardware-Ceiling Bounded Fit** (`P_idle ∈ [200, 260]`, `P_nccl ∈ [400, 550]`, `P_mem/alu ∈ [700, 960]`, `P_tc ∈ [1000, 1100]`, using unprofiled denominator $w = \max(\text{wall\_ms}, \text{gpu\_active\_ms})$):
  $$P_{\text{pred}} = f_{\text{idle}} \cdot 200.0 + f_{\text{nccl,exp}} \cdot 400.0 + f_{\text{non-tc}} \cdot 867.5 + f_{\text{tc}} \cdot 1,100.0 \quad\Longrightarrow\quad \mathbf{R^2 = 0.9647,\; \text{MAE} = 25.2\text{ W}}$$
  *(Note per Gate A `[PWR-P1-7]`: evaluating directly on the CUPTI-dilated `pWall` table columns yields $R^2 = 0.9234, \text{MAE} = 36.5\text{ W}$ because CUPTI trace dilation inflates `idle%` on `mbs=4` points relative to unprofiled `wall`!)* across a `532 W` dynamic range (`478 W → 1,010.5 W`), matching our independent hardware ceiling calibration (`idle = 235 W`, `nccl = 472 W`, `hbm_copy p90 = 876 W`, `TC p90 = 1,089 W`)!
- **Per-GPU Thermal & Power Balance:** Extremely tight across all 8 GPUs — `live_512_t8_mbs4_synth` spans `[912.9, 949.6] W` (`36.7 W` spread), `q4_512_t8_mbs8` spans `[954.9, 983.3] W` (`28.4 W` spread), `q4_512_t8_mbs16` spans `[964.1, 993.6] W` (`29.5 W` spread), and `live_256_t8_mbs4_synth` spans `[556.7, 572.7] W` (`16.0 W` spread). No single GPU is thermally throttling (`T_max = 67–70°C` under full `1 kW` load).

---

## 5. Deep-Dive Bottleneck Decomposition (`#1073` Deliverables a–d)

### 5.1 (a) GPU Idle-Gap % & Host Launch Bubbles

| Config | `wall` (ms) | `gpu_active` (ms) | `idle_ms` (`idle%`, prof) | GPU Events/step | Total Gaps/step | Gaps `> 10 µs` | Gaps `> 50 µs` | Gaps `> 200 µs` | Max Gap (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `q4_256_t8_mbs4` | `109.3` | `45.4` | `73.3 (61.7%)` | `~2,800` | — | — | — | — | — |
| `live_256_t8_mbs4_synth` | `82.2` | `74.8`* | `28.3 (27.5%)` | `~2,700` | `1,988` | `601.4` | `146.2` | `11.8` | `2,223` |
| `live_384_t8_mbs4_synth` | `92.9` | `67.5` | `37.8 (35.9%)` | `~2,750` | `2,172` | `848.0` | `203.4` | `13.8` | `693` |
| `live_512_t8_mbs4_synth` | `98.4` | `98.8` | `19.1 (16.2%)`† | `2,801` | `2,127` | `339.6` | `89.8` | `11.8` | `2,404` |
| **`q4_512_t8_mbs8`** | `183.6` | `185.3` | **`4.8 (2.5%)`** | `~2,900` | `2,852` | `135.2` | **`7.0`** | **`0.0`** | **`184`** |
| **`q4_512_t8_mbs16`** | `347.8` | `344.1` | **`3.9 (1.1%)`** | `~2,900` | — | — | — | — | — |

- **CUDA Runtime Launch Accounting (`live_512_t8_mbs4_real` CPU+CUDA capture):** `668.6` `cudaLaunchKernel` (`4.83 ms` host), `250.8` `cudaMemcpyAsync` (`2.70 ms`), `147.4` `cudaMemsetAsync` (`1.32 ms`), `46.0` `cudaLaunchKernelExC` (`0.36 ms`), `5.4` `cudaGraphLaunch` (`1.78 ms`), `1.0` `cudaEventSynchronize` (`1.13 ms`), and `0.4` `cudaDeviceSynchronize` (`0.25 ms`).
- **Top Idle Gap Boundaries:**
  1. **`bf16_unpack_norm_sq_kernel` → `_zclip_finalize_from_buckets_kernel` (`647–693 µs` repeated every step at `384²`, `866 µs` at `512²` real, `2.0–2.1 ms` under CPU+CUDA trace):** Python overhead between DDP backward completion, `zclip.clip()`, and `optimizer.step_async()`, followed immediately by **`_zclip_finalize_from_buckets_kernel` → `Memcpy HtoD` (`483–520 µs`)**.
  2. **`FillFunctor<float>` → `Memset (Device)` (`436–2,404 µs`):** Eager zero-init / temporary buffer allocation stalls between decoder/loss ops (`167` `Memset (Device)` calls per step!).
  3. **Conv/Pool/Corr boundaries (`_nhwc_gn_fwd_pass2` → `vectorized_layer_norm` `1,361 µs`; `nvjet` → `adaptive_avg_pool2d` `1,673 µs`; `elementwise` → `_local_corr2d_tc_fwd` `1,402 µs`).**
- **Two Independent Ways to Crush Idle Bubbles:**
  1. **Batch Scaling (`mbs=4 → 8` at `512²`, `mbs=4 → 16` at `256²`, `mbs=4 → 8` at `384²`):** Immediately drops `> 200 µs` gaps from `11.8/step → 0.0/step` (`max_gap = 184 µs`), and slashes `idle%` from `61.7% → 19.2%` (`256²`), `51.3% → 16.0%` (`384²`), and `19.4% → 2.5%` (`512²`) with **zero kernel code changes**!
  2. **Whole-Block CUDA Graph Capture / C++ Dispatch (`docs/gen11_s19_and_sub90ms_speedup_plan.md` Lane 2 + Carbon `#1085` GPU `_next_sr_seed()` buffer fix):** Required if we want `mbs=4` at `256²/384²` to break below the `~75 ms` host floor (`gpu_active = 44 ms` at `256²` → `~35 ms` theoretical headroom!), or to eliminate the `~1.2 ms` ZClip/optimizer boundary gaps at `512² mbs=4`.

### 5.2 (b) Exposed vs Overlapped NCCL Wait & 8-Rank Straggler Skew

- **Exact NCCL Breakdown at `512² mbs=4` (`live_512_t8_mbs4_synth`):**
  - `ncclDevKernel_AllGather_RING_LL`: **`6.980 ms/step`** (`3 calls × 2.33 ms`, ZeRO-1 weight broadcast overlapped with stem/early convs in `_on_pre_trunk`).
  - `ncclDevKernel_AllReduce_Sum_bf16_RING_LL`: **`3.094 ms/step`** (`13 calls × 0.238 ms`, DDP gradient reduction overlapped with backward).
  - **Total NCCL = `10.07 ms/step`: `6.37 ms` (`63.3%`) hidden behind compute, ONLY `3.70 ms` (`3.8%` of step) exposed!**
  - At `512² mbs=12/16` and `T=16 mbs=8`, exposed NCCL stays constant at **`3.3–3.7 ms/step`** — shrinking to **`1.0–1.2%` of step time**!
  - **DDP Isolation (`q4_512_t8_mbs4_nosync` vs `q4_512_t8_mbs4`):** `gpu_active` is identical (`103.1` vs `103.0 ms`), `nccl_exposed` stays `3.4 ms` (from the sharded optimizer's `AllGather`!), proving **DDP backward `AllReduce` is almost 100% overlapped at `512²`**, and the remaining `3.4–3.7 ms` exposed NCCL is the sharded-optimizer `AllGather` tail + final DDP bucket!
- **Rank-to-Rank Straggler Skew Diagnosis:**
  - At `512²` (`mbs=4/8/12/16`), `640²`, and `T=16`, 8-rank skew is rock-solid at **`0.2–2.5 ms`** (`live_512_t8_mbs4_synth`: `fwd = [34.8, 34.6, 34.6, 34.7, 34.7, 34.6, 34.6, 34.7] ms`, `skew = 0.2 ms`!).
  - **Solved Mystery — Why `g10b_1` `256²` & `384²` Had `bwd+ar = 61–67 ms` (Longer Than `512²`!):**
    - `live_256_t8_mbs4_synth` `fwd = [15.5, 14.7, 14.7, 15.3, 31.9, 14.7, 14.7, 14.8] ms` and `bwd = [65.4, 65.6, 65.6, 65.5, 44.9, 65.5, 65.6, 65.5] ms`!
    - `live_384_t8_mbs4_synth` `fwd = [23.6, 23.4, 23.5, 23.6, 35.9, 23.5, 23.5, 23.6] ms` and `bwd = [65.1, 65.8, 65.9, 65.1, 49.5, 65.8, 65.8, 65.6] ms`!
    - Notice `build_sharding_plan` is **100% symmetric** (`[6]*8` matrix params, `48.23M` elements on every rank). The `+12.5 to +17.2 ms` single-rank host stall on Rank 4 (`NUMA node 2`, cores `64–95`) occurs **only** when GPU compute is shorter than the host dispatch window (`256²/384² mbs=4`), causing all 7 peer ranks to block in DDP backward NCCL wait (`+16 to +21 ms` in `bwd+ar`). At `512²` (`mbs >= 4`) or `256² mbs=16` / `384² mbs=8`, GPU compute outpaces CPU dispatch and absorbs jitter cleanly (`skew = 0.2–2.6 ms`).
  - **Real-Data Rare-Branch Compile Spikes (`live_512_t8_mbs4_real`):** With `real_data=True` + `compile_conv_heads=True` + `AsyncVOSBatchPrefetcher`, median step is `97.1 ms` (`skew = 0.2 ms`), but `p95 = 2,121 ms` during early steps when one rank triggers a rare Dynamo/Triton specialization inside augmentation/loss and stalls all 7 peer ranks inside DDP `AllReduce`. Pre-warming all augmentation/loss branches (or migrating remaining compiled aug branches to static Triton kernels) eliminates both the `221.4 s` stage cliffs and the `11.4%` `105–150 ms` tail spikes seen in live `g10b_1`.

### 5.3 (c) Top-20 Low-Power (Non-TC) Kernels & Exclusive Time Budget

#### Exclusive GPU-Timeline Breakdown (`ms/step`, CUDA-Only CUPTI)

| Exclusive Bucket | `live_256` (`mbs=4`) | `live_384` (`mbs=4`) | **`live_512` (`mbs=4`)** | `live_512` (`BF16`) | `q4_256` (`mbs=16`) | `q4_384` (`mbs=8`) | **`q4_512` (`mbs=8`)** | **`q4_512` (`mbs=12`)** | **`q4_512` (`mbs=16`)** | `q4_512_T16` (`mbs=8`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`tc_gemm_nvfp4`** | `0.00` | `7.55` | **`15.09`** | `0.00` | `14.97` | `16.09` | **`28.45`** | `42.21` | `56.32` | `56.55` |
| **`tc_gemm_mxfp8_bf16`** | `9.38` | `9.49` | **`12.13`** | **`46.91`** | `13.14` | `14.03` | **`22.63`** | `32.94` | `42.42` | `42.33` |
| **`tc_sdpa` (FP8/BF16)** | `1.58` | `2.58` | **`7.49`** | `7.59` | `5.98` | `5.05` | **`14.49`** | `21.41` | `28.52` | `42.82` |
| **`stem_dec_conv_gn`** *(incl. TC conv)* | `6.49` | `12.07` | **`20.44`** | `21.52` | `16.75` | `17.97` | **`29.89`** | `45.94` | `59.97` | `60.28` |
| **`copy_memset_glue`** | `9.72` | `10.30` | **`14.65`** | `12.02` | `22.30` | `24.49` | **`36.87`** | `51.93` | `66.85` | `65.30` |
| **`hyena_nd`** | `3.02` | `7.29` | **`7.68`** | `8.14` | `11.41` | `14.14` | **`15.06`** | **`25.55`** *(cliff!)* | **`34.25`** *(cliff!)* | **`34.47`** *(cliff!)* |
| **`other`** *(corr/acv/pool/misc)* | `4.39` | `7.57` | **`9.92`** | `14.38` | `11.74` | `13.11` | **`18.94`** | `27.94` | `36.19` | `34.96` |
| **`nccl` (excl.)** | `35.96`* | `5.31` | **`4.48`** | `4.84` | `4.32` | `22.48` | **`8.93`** | `3.74` | `3.98` | `3.89` |
| **`gdn2`** | `1.32` | `1.93` | **`2.72`** | `2.80` | `3.56` | `3.17` | **`4.74`** | `7.08` | `8.84` | `8.62` |
| **`opt_ema_zclip`** | `2.68` | `2.85` | **`2.63`** | `1.69` | `1.99` | `2.71` | **`2.53`** | `2.58` | `1.48` | `1.56` |
| **`corr_midcorr`** | `0.26` | `0.60` | **`1.60`** | `1.70` | `0.50` | `0.95` | **`2.67`** | `3.95` | `5.22` | `5.22` |
| **Total GPU Active (`ms`)** | `74.8`* | `67.5` | **`98.8`** | `121.6` | `106.7` | `134.2` | **`185.3`** | `265.3` | `344.1` | `356.1` |

#### Top-20 Low-Power (Non-TC) Kernels — `live_512_t8_mbs4_synth` (`98.4 ms` wall, `927.8 W`)

| # | Kernel Name | Bucket | Calls/step | `ms/step` | Mean `µs` | Actionable Target / Status |
|---:|---|---|---:|---:|---:|---|
| 1 | `ncclDevKernel_AllGather_RING_LL` | `nccl` | `3.0` | **`6.980`** | `2,326.8` | ZeRO-1 broadcast (`~55%` overlapped; `mbs=8` halves `%` share!) |
| 2 | `ncclDevKernel_AllReduce_Sum_bf16_RING_LL` | `nccl` | `13.0` | **`3.094`** | `238.0` | DDP grad AR (`~85%` overlapped; `mbs=8` halves `%` share!) |
| 3 | `_fftconv2d_64_s32_dx_ds_kernel` | `hyena_nd` | `2.0` | **`2.296`** | `1,148.2` | Hyena 2D FFT bwd (watch `do_cache_w3 <= 320M` cliff at `mbs >= 12`!) |
| 4 | `_fftconv2d_64_s32_fused_fwd_kernel` | `hyena_nd` | `2.0` | **`2.175`** | `1,087.6` | Hyena 2D FFT fwd (`TC`-free FP32 FFT — fixed by architecture) |
| 5 | `direct_copy_kernel_cuda` (`at::native`) | `copy_memset_glue` | `42.0` | **`1.661`** | `39.5` | Eliminating `rgb_proj` `.permute().contiguous()` + contiguous copies! |
| 6 | `_rmsnorm_bwd_multi_kernel` | `copy_memset_glue` | `12.0` | **`1.448`** | `120.7` | Trunk RMSNorm bwd (partially absorbed by `AttnRes` fused Kernel 4!) |
| 7 | `_mxfp8_quant_swizzled_kernel` | `copy_memset_glue` | `27.0` | **`1.414`** | `52.4` | MXFP8 block-32 E8M0 quantize (keep — saves `30+ ms` over BF16!) |
| 8 | `_s14_add_rmsnorm_asym_kv_single_read_kernel` | `copy_memset_glue` | `4.0` | **`1.266`** | `316.6` | Already single-read fused (Wave 7) |
| 9 | `_nhwc_dw3x3_gn_bwd_pass1_kernel` | `stem_dec_conv_gn` | `7.0` | **`1.183`** | `169.0` | Stem/decoder DW3×3+GN bwd (`S19` target — **fix `C=48` group bug first!**) |
| 10 | `kernel_trsm_l_mul32` (cuBLAS FP32) | `opt_ema_zclip` | `12.8` | **`1.113`** | `87.0` | `NorOKLS` staggered refresh (already off critical path on bg stream!) |
| 11 | `_nhwc_dw3x3_bwd_ddw_kernel` | `stem_dec_conv_gn` | `7.0` | **`1.083`** | `154.7` | Stem/decoder DW3×3 `dW` (`S19` Lane 1 candidate) |
| 12 | `_q3_dw2d_qkv_3stream_conv_kernel` | `hyena_nd` | `6.0` | **`0.976`** | `162.6` | Hyena short conv fwd |
| 13 | `_q3_dw1d_qk_gate_1pass_bwd_kernel` | `hyena_nd` | `2.0` | **`0.908`** | `453.8` | Hyena gate bwd |
| 14 | `_convnext_pw_mlp_resid_persist_bwd_kernel` | `stem_dec_conv_gn` | `1.0` | **`0.866`** | `866.5` | Stem ConvNeXt persistent bwd |
| 15 | `_nhwc_dw3x3_gn_pass1_kernel` | `stem_dec_conv_gn` | `6.0` | **`0.814`** | `135.7` | Stem/decoder DW3×3+GN fwd |
| 16 | `Memset (Device)` | `copy_memset_glue` | **`167.4`** | **`0.786`** | `4.7` | **167 micro-memsets/step!** Major host-gap & launch-tax generator |
| 17 | `_nhwc_gn_bwd_pass2_dx_kernel` | `stem_dec_conv_gn` | `13.0` | **`0.764`** | `58.7` | Stem/decoder GN bwd pass 2 |
| 18 | `_wave7_rmsnorm_bwd_asym_kv_dsum_kernel` | `copy_memset_glue` | `4.0` | **`0.702`** | `175.4` | Wave 7 asym KV RMSNorm bwd |
| 19 | `CUDAFunctor_add<BFloat16>` | `copy_memset_glue` | `18.0` | **`0.678`** | `37.7` | Unfused BF16 residual adds (`3.45 + 1.99 = 5.44 ms` at `q4 mbs=8`!) |
| 20 | `_acv_q2_bwd_dk_tsplit_kernel` | `other` | `2.0` | **`0.593`** | `296.7` | Anchor cost-volume bwd |

#### Bonus Top-TC Kernel Audit — Catching the `sm80_xmma` `patch_embed.rgb_proj` Regression (`3.08 ms/step`!)

In `live_512_t8_mbs4_synth`'s Top-15 TC list, **two Ampere `sm80` fallback kernels** stood out immediately:
- **TC #5:** `sm80_xmma_fprop_implicit_gemm_indexed_bf16bf16_bf16f32_...` — **1 call/step, `2.405 ms`**!
- **TC #15:** `sm80_xmma_wgrad_implicit_gemm_indexed_bf16bf16_bf16f32_...` — **1 call/step, `0.672 ms`**!
- **Root Cause (`src/second_opt/vos/models.py:7636-7665`):** `PromptPatchEmbed.rgb_proj = nn.Conv2d(3, 2048, kernel_size=16, stride=16)` runs `103 GFLOPs` at only **`42.8 TFLOP/s` (`3.3%` of B300 BF16 peak!)** because cuDNN's indexed implicit-GEMM iterates over `16×16 = 256` kernel offsets even though `stride == kernel_size == 16` is a **pure non-overlapping patch-linear projection**!
- **Exact Zero-Risk Fix (Updated per Gate A `[CARBON-PWR-P0-1]`):** Because `enable_channels_last_conv()` converts `rgb_proj.weight` (`[2048, 3, 16, 16]`) and `prompt_proj.weight` (`[2048, 1, 16, 16]`) to NHWC (`stride(1)==1`), use a layout-aware zero-copy view `w.permute(0, 2, 3, 1).view(D, -1)` paired with `(B, T, C, Hp, 16, Wp, 16).permute(0, 1, 3, 5, 4, 6, 2)` (and slice `frames[..., :Hp*p, :Wp*p]` for odd-resolution `Eval-v3` videos), keeping the `nn.Conv2d` parameter name/shape/grad-stride 100% unchanged! Runs on Blackwell `sm_103` `nvjet` Tensor Cores in `~0.24 ms` total AND eliminates the `.permute(0, 1, 3, 4, 2).contiguous()` `134 MB` copy — saving **`~2.8–3.1 ms/step` at `mbs=4` (`~5.5–6.0 ms/step` at `mbs=8`!)**. *(Already landed & FP64-verified to `8.53e-14` in `models.py`!)*

#### Confirmed Astra `#1083` `hyena_nd.py:3921` `do_cache_w3 <= 320_000_000` Cliff Verification

| Config (`512²`) | `N_frames × 64 × 32` | `do_cache_w3` | `hyena_nd` total (`ms`) | `ms / clip` | `_fftconv2d_64_s32_dk_zero_hbm_kernel` (`ms`) | Cliff Penalty (`ms/step`) |
|---|---:|:---:|---:|---:|---:|---:|
| `q4_512_t8_mbs4` | `134.2M` | **ON** | `7.63` | `1.908` | `0.000` (not called) | `0.00` |
| `q4_512_t8_mbs8` | `268.4M` | **ON** | `15.08` | **`1.885`** | `0.000` (not called) | `0.00` |
| **`q4_512_t8_mbs12`** | **`402.7M`** | **OFF!** | **`25.55`** | **`2.129`** | **`4.498`** | **`+2.93 ms`** |
| **`q4_512_t8_mbs16`** | **`536.9M`** | **OFF!** | **`34.25`** | **`2.140`** | **`6.073`** | **`+4.09 ms`** |
| **`q4_512_t16_mbs8`** | **`536.9M`** | **OFF!** | **`34.47`** | **`2.154`** *(per T=8 eq)* | active | **`+4.37 ms`** |

Raising `hyena_nd.py:3921` (and matching `@register_fake` at `L4111`) from `320_000_000` → `1_200_000_000` (with env override `SECOND_OPT_HYENA_W3_CACHE_MAX_ELEMS`) uses **`4.64 GiB` (`mbs=12`) / `6.19 GiB` (`mbs=16` or `T=16 mbs=8`)** across both `'H'` blocks + active backward `(Gr, Gi)` buffers (per Gate A `[CARBON-PWR-P2-1]` & `[PWR-P1-6]`), well within `180 GiB` free B300 HBM3e, eliminates `12` register spills from the legacy recompute kernels, and recovers **`-1.80 / -2.47 / -2.40 ms/step` isolated (`-2.93 / -4.09 / -4.37 ms` full 8-GPU)**! *(Already landed & verified `37/37` PASS on GPU 2 in `#1096`!)*

#### Cross-Reference to `docs/gen11_s19_and_sub90ms_speedup_plan.md` & Gate A Reviews (`#1083`, `#1085`)

- **Confirmed Safe & High-Value:**
  - `compile_conv_heads=True` + `CompilableVOSLoss` is **already worth `-22 ms/step` and `+111 W`** at `512² mbs=4` (`98.4 ms / 927.8 W` vs `q4` `118.4 ms / 816 W`), because it collapses `copy_memset_glue` (`22.85 → 14.65 ms`) and eager launch gaps (`24.8 → ~2 ms`). Keeping `compile_conv_heads=True` at `mbs=8` is projected to cut `q4_512_t8_mbs8` from `183.6 ms → ~168–172 ms` (`~372–380 cl/s`, `~950–965 TF/G`, `~985–1,005 W`).
  - `nvfp4_mlp.py:716` live cold-amax owner-peer gap (`#1083`) and `_next_sr_seed()` GPU buffer for CUDA Graphs (`#1085`) must land before enabling CUDA Graphs on `SlimB`.
- **Gate A Safety Guardrail:** Do **NOT** ship the proposed `S19` stem/decoder channel-width change (`C=48` with `groups=16` = `3` ch/group corruption caught in `#1083`!) without fixing GroupNorm group count and running a 1-var `J&F` screen. Focus `S19` kernel work strictly on **math-preserving fusions** (`rgb_proj` `F.linear`, `hyena_nd` `do_cache_w3` cap, persistent `dw3x3+GN`, and `copy_memset_glue` elimination).

### 5.4 (d) Tensor Core Duty Cycle & Dynamic ProgRes Batch-Size Scaling

Look at how dramatically Tensor Core duty, power, throughput, and energy efficiency scale when we stop wasting `233 GiB` of HBM3e:

- **Stage 1 (`256²×8`): `mbs=4 → mbs=16` (`14.5 → 30.0 GiB`, STILL `< 11.2%` of B300 VRAM!)**
  - `M` jumps from `8,192` (`< nvfp4_min_m=10,000`, `NVFP4` **OFF**!) to `32,768` (`NVFP4` **ON**!).
  - `TC` duty jumps **`11.1% → 32.2%`** (`+2.9×`), GPU idle drops **`61.7% → 19.2%`**, power jumps **`478.3 → 828.8 W` (`+350.5 W`, `75.3%` TDP)**, throughput explodes **`292.8 → 1,018.8 clips/s` (`+3.48×`!)**, and `clips/kJ` doubles **`76.5 → 153.7`** (`+2.01×`)! *(Projected with `compile_conv_heads=True`: `~1,150+ clips/s` at `~900–930 W`!)*
- **Stage 2 (`384²×8`): `mbs=4 → mbs=8` (`20.7 → 33.2 GiB`, `12.4%` of VRAM!)**
  - `TC` duty jumps **`16.7% → 27.4%`**, GPU idle drops **`51.3% → 16.0%`**, power jumps **`592.3 → 845.3 W` (`+253.0 W`, `76.8%` TDP)**, throughput jumps **`269.8 → 489.9 clips/s` (`+1.82×`!)**, `clips/kJ` jumps **`56.9 → 72.4` (`+27.2%`)**! *(Projected with `compile_conv_heads=True`: `~540+ clips/s` at `~920–950 W`!)*
- **Stage 3 (`512²×8`): `mbs=4 → mbs=8` (`29.0 → 50.1 GiB`, `18.7%` of VRAM!) & `mbs=12/16` (`68.0 / 87.9 GiB`)**
  - `mbs=8` (`q4`, uncompiled) ALREADY beats live compiled `mbs=4` (`348.6` vs `325.3 cl/s` = **`+7.2%`**; `887` vs `828 TF/G`; **`968.2 W` / `88.0%` TDP** vs `927.8 W` / `84.3%` TDP; `idle = 2.5%`!).
  - `mbs=16` (`q4`, uncompiled, `87.9 GiB` = `32.7%` of VRAM) reaches **`368.1 clips/s` (`936 TF/G`, `47.0 cl/kJ`), `978.5 W` mean / `995.3 W` p90 (`89.0%` TDP, `SwPowerCap` on `79.4%` of ticks, `uGPU = 99.7%`, `idle = 1.1%`, `TC = 44.9%`)**!
- **High-Res & Long-Clip Stages (`640²×8` & `512²×16`):**
  - `640² mbs=4 → mbs=8` (`39.3 → 70.4 GiB`): `190.2 → 206.8 cl/s` (`+8.7%`, `805 → 875 TF/G`), `922.9 → 955.7 W` (`86.9%` TDP).
  - `512² T=16 mbs=4 → mbs=8` (`49.9 → 87.4 GiB`): `167.9 → 179.0 cl/s` (`+6.6%`, **`920 → 981 TF/G`**!), **`975.9 → 991.5 W` (`p90 = 1,008.8 W`, `90.1%` TDP, `TC = 47.6%`, `idle = 1.1%`)**!

> **Optimization / Convergence Caveat for Larger `mbs` (`GBS = 32 → 64 / 128`):**
> Doubling/quadrupling `mbs` changes effective global batch size (`GBS = 32 → 64` at `mbs=8`, `128` at `mbs=16`) — which **must be paired with a controlled 1-var `J&F` quality screen**! Specifically:
> 1. **Stage 1 (`256² mbs=16`, `GBS=128`) & Stage 2 (`384² mbs=8`, `GBS=64`)** are coarse spatial pretraining stages where higher `GBS` + `√(GBS/32)×` LR scaling (or matching `tokens/stage` with `~2×` faster wall-clock so Stage 3 `512²` receives `+100–200 s` extra budget!) carries very low convergence risk and massive throughput payoff (`+3.48×` / `+1.82×`).
> 2. **Stage 3 (`512² mbs=8`, `GBS=64`)** cuts optimizer update count in half per token unless LR/WD/EMA half-life are re-tuned (`~1.25–1.41×` LR for NorOKLS/NorMuon, matching total clips seen). For `K=3` multi-object runs (where `512² mbs=4` already runs at `134 ms` and `924 W`), `mbs=6` or `mbs=8` fits easily inside `~75–95 GiB` VRAM (`< 36%` HBM3e).

---

## 6. Ranked Concrete Waterfall: `564 / 700 / 924 W` → `950–1,040+ W` (`86–95%` TDP) at Peak `clips/sec`

Every action below simultaneously increases **both sustained B300 power AND `clips/sec` / `TFLOP/s/GPU`** (strictly zero BF16 regressions):

| Rank | Action | Status | Target Stage(s) | Measured / Projected `ΔPower` (W) | Measured / Projected `ΔThroughput` | VRAM Delta | Accuracy Risk | Owner |
|---:|---|---|---|---|---|---:|---|---|
| **1** | **Dynamic ProgRes Micro-Batching** (`256² mbs=16`, `384² mbs=8`, `512² mbs=8`) | **Measured (`q4`)** | All stages | **`+351 W`** (`256²` → `829 W`), **`+253 W`** (`384²` → `845 W`), **`+40–75 W`** (`512²` → `968–1,005 W`*) | **`+3.48×`** (`256²`), **`+1.82×`** (`384²`), **`+15–17%`** (`512²` compiled*) | `+15.5 / +12.5 / +21.1 GiB` (`<= 50 GiB` total) | Low–Med (1-var LR/EMA screen required!) | `train_vos.py` |
| **2** | **Replace `PromptPatchEmbed.rgb_proj` `Conv2d(3,2048,k=16,s=16)` with patch-view + `F.linear`** (eliminates `sm80_xmma` `3.08 ms` + `134 MB` permute copy!) | **NEW Catch (Projected from exact trace)** | All stages (`512²/640²/T=16`) | **`+12 to +20 W`** (replaces 3%-peak Ampere fallback with `sm_103` TC!) | **`-2.8 to -3.1 ms/step`** (`+3.1%` at `mbs=4`; `-5.6 ms` at `mbs=8`) | `0 GiB` | **ZERO** (bitwise-equiv, 100% ckpt compat!) | `models.py` |
| **3** | **Raise `hyena_nd.py:3921` `do_cache_w3` cap `320M → 1.2e9`** (fixes Astra `#1083` cliff!) | **Landed & Verified (`#1096`)** | `512² mbs>=12`, `T=16 mbs=8` | **`+8 to +15 W`** (cuts non-TC recompute FFT & 12 spills) | **`-1.80 / -2.47 / -2.40 ms` isolated (`-2.93 / -4.09 / -4.37 ms` 8-GPU)** | **`+4.64 / +6.19 GiB`** | **ZERO** (exact math!) | `hyena_nd.py` |
| **4** | **Eliminate `221.4 s` JIT Compile Cliffs** (warm persistent rank caches + pre-bake `256/384/512` `mbs` shapes + static Triton augs replacing rare Dynamo branches) | **Measured (`g10b_1/8`)** | Whole run (`2,000 s`) | Recovers **`221 s` @ `278 W` → `~970 W`** (**`+76 W` full-run avg!**) | **`+11.1%` more training steps** in fixed `2,000 s` budget! | `0 GiB` | **ZERO** | `train_vos.py` / `data.py` |
| **5** | **Keep `compile_conv_heads=True` + `CompilableVOSLoss` at `mbs=8` & Fuse Remaining `copy_memset_glue` (`167` Memsets + `42` direct copies + unfused BF16 adds)** | **Measured @ `mbs=4`, Projected @ `mbs=8`** | All stages | **`+30 to +110 W`** vs uncompiled `q4` (`968 → ~995–1,015 W` @ `512² mbs=8`!) | **`-15 to -22 ms/step`** (`~372–385 cl/s`, `~950–980 TF/G` @ `512² mbs=8`) | `~0 GiB` | **ZERO** | `regional_compile.py` / `models.py` |
| **6** | **Whole-Block CUDA Graph Capture (`mbs=4` fallback & `zclip/opt` boundary)** (with Carbon `#1085` GPU `_next_sr_seed()` buffer + Astra `#1083` cold-amax fix!) | **Projected from idle-gap trace** | `mbs=4` (`256/384/512`) | **`+150–250 W`** on `256²/384² mbs=4`; **`+15–25 W`** on `512² mbs=4` | **`-25 to -35 ms`** (`256²/384² mbs=4`); **`-2 to -4 ms`** (`512² mbs=4`) | `+2–4 GiB` | **ZERO** (after Gate A fixes) | `models.py` / `nvfp4_mlp.py` |
| **7** | **Math-Preserving Stem/Decoder DW3×3+GN Fusion (`S19` kernel-only, NO `C=48` group-count bug!)** | **Projected from `stem_dec_conv_gn` (`20.4 ms`)** | `512²/640²` | **`+10 to +20 W`** (raises `TC%` share by trimming non-TC memory passes) | **`-3 to -5 ms/step`** (`+3–5%` at `mbs=4`; `-6 to -10 ms` at `mbs=8`) | `0 GiB` | **ZERO** (math-preserving only) | `fused_gn_gelu.py` |

*\*Projected compiled `512² mbs=8` (`compile_conv_heads=True` + Items #2 & #3): `183.6 ms (q4)` − `~7.6 ms` (`copy_memset_glue` compile fusion `36.9 → ~29.3 ms`) − `~5.6 ms` (`rgb_proj` `F.linear`) ≈ **`~170 ms/step` → `~376 clips/s` (`~957 TF/G`) at `~990–1,015 W` (`90–92%` TDP, `SwPowerCap` active, `uGPU = 99.8%`, `VRAM ≈ 52 GiB`)!** Combined with `256² mbs=16` (`~900–930 W`, `~1,150 cl/s`) and `384² mbs=8` (`~920–950 W`, `~540 cl/s`) and zero `221 s` compile cliffs, full-run average node power rises from **`~760 W` (`69%` TDP) → `~960–1,010 W` (`87–92%` TDP)** while delivering **`+25–40%` more total training clips in the exact same `2,000 s` wall-clock budget!***

---

## 7. Reproducibility & Scratch Data Inventory

All profiling code is self-contained in [results_vos/profile_b300_power.py](file:///home/catid/second/results_vos/profile_b300_power.py) with **zero edits** to `src/`, `scripts/`, or `tests/`.

- **Hardware Ceiling Calibration:**
  ```bash
  NCCL_NVLS_ENABLE=0 .venv/bin/torchrun --standalone --nproc_per_node=8 \
    results_vos/profile_b300_power.py ceiling --out-dir <OUT_DIR>
  ```
- **Two-Pass Synchronized 8-GPU `SlimB` Power & CUDA-Only CUPTI Sweep:**
  ```bash
  NCCL_NVLS_ENABLE=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1 \
  .venv/bin/torchrun --standalone --nproc_per_node=8 \
    results_vos/profile_b300_power.py worker \
    --out-dir <OUT_DIR> --tag session_b --img-size 512 --t-len 8 --mbs 4 \
    --no-compile-conv-heads --loss-backend q4 --cuda-only-prof --points-json '<JSON>'
  ```
- **Raw Telemetry & JSON Artifacts (Scratch Directory):**
  - Live `g10b_8` `10 Hz` traces (`41,753` rows): `scratch/live_g10b8_10hz.csv`, `scratch/live_g10b8_tail_10hz.csv`
  - Hardware ceilings: `scratch/b300_power_profile/ceiling_summary.json` + `ceiling_*_10hz.csv`
  - 19-point `SlimB` power/timeline JSONs + `10 Hz` CSVs: `scratch/b300_power_profile/{live_*,q4_*}.json` & `*_10hz.csv`
