# Gen 9 Forensic #1 (`Q1` `g8b_1` vs `g8b_2`), Forensic #2 (`28.8/268.6 GB` Checkpointing & Recompute), & Sub-`85 ms` Live 8-GPU `512²` Blueprint

> **Author:** `sys-perf-architect` | **Scope:** Strictly CPU-only, read-only forensic audit (`0` GPU use, `0` edits outside `docs/`).  
> **Live Ground Truth:** Completed `600.0 s` `8× NVIDIA B300 SXM6 AC` (`sm_103`, `268.6 GiB` HBM3e, NV18 `1,800 GB/s` bidir) production runs [`g8b_1_ult3_ps4x_s14_flagship`](file:///home/catid/second/results_vos/gen8b_full/g8b_1_ult3_ps4x_s14_flagship/summary.json) (`Q1` ON, `5,394` st) & [`g8b_2_ult3_ps4x_q1_off_ab`](file:///home/catid/second/results_vos/gen8b_full/g8b_2_ult3_ps4x_q1_off_ab/summary.json) (`Q1` OFF, `5,511` st), live `/proc/{pid}/task/*/schedstat` across all 8 ranks, `#787` 1-GPU solo ABCCBA profiles, and `gb300_speedup_lab` S14 phase benchmarks.  
> **Companion Spec:** Builds directly on [docs/gen9_sub95ms_8gpu_roadmap.md](file:///home/catid/second/docs/gen9_sub95ms_8gpu_roadmap.md) (`#794`), pushing from **`91–94.5 ms` → Sub-`85 ms` (`~84.5 ms`, `~7,910` steps / `600.0 s`)** with **`100%` from-scratch**, **ZERO `RMSNorm2D`**, and **ZERO `TrunkCUDAGraph`**.

---

## 1. Forensic #1: Complete Resolution of the `Q1` (`nvfp4_qkv`) Speed & VRAM "Anomaly" (`g8b_1` vs `g8b_2`)

### 1.1 Headline Verdict: **NO `Q1` Speed or VRAM Regression at `512²` — `Q1` Actually *Wins* `-2.09 ms` AND `-0.38 GB`!**

Now that **`g8b_2` (`Q1` OFF) has completed**, the live apples-to-apples comparison proves the apparent `+4.56 GB` VRAM & `+3–4 ms` penalty observed mid-run (`#795`) was a **100% apples-to-oranges snapshot artifact** comparing `g8b_1`'s **completed** summary (which included `g8b_1`'s final `10%` BF16 cooldown peak **`33.76 GB`** and `146.15 ms` BF16 steps!) against `g8b_2`'s **pre-cooldown** step-3,200 log (`29.17 GB`, `111.43 ms` logged non-refresh!). Once `g8b_2` crossed step `4,960` into BF16 cooldown, **`g8b_2` hit the EXACT same `33.76 GB` allocated VRAM (`37.71 GB` reserved) to two decimal places!**

| Apples-to-Apples Metric (`8× B300`, `600.0 s`) | **`g8b_1` (`Q1` ON, `nvfp4_qkv=True`)** | **`g8b_2` (`Q1` OFF, `MXFP8` QKV/O)** | **Exact Δ (`Q1 ON − Q1 OFF`)** |
|---|---:|---:|---:|
| **Completed Steps (`256 / 384 / 512`)** | `5,394` (`631 / 1,473 / 3,290`) | `5,511` (`689 / 1,607 / 3,215`) | `-117` total (**`+75` MORE `512²` steps!**) |
| **Total Wall / JIT Cold Wall / Active Wall** | `644.9 s` / `36.1 s` / `608.8 s` | `678.3 s` / `61.8 s` / `616.5 s` | **`-33.4 s` wall (`-25.7 s` JIT)** |
| **`512²` FP TRUE 10-Step Wall (`s=2150..4700`)** | **`116.43 ms`** | `118.52 ms` | **`-2.09 ms` FASTER (`Q1` WINS!)** |
| **`512²` FP Logged Non-Refresh (`fwd / bwd / opt`)** | **`109.15 ms`** (`37.98 / 66.98 / 3.83`) | `111.43 ms` (`38.89 / 68.34 / 3.85`) | **`-2.28 ms` (`-0.91` fwd, `-1.36` bwd)** |
| **`512²` FP Logged Refresh (`m30==20`)** | **`117.28 ms`** (`fwd=46.16`) | `119.60 ms` (`fwd=47.03`) | **`-2.32 ms` FASTER** |
| **`summary.json` All-Step `p50` (`fwd / bwd / tot`)** | **`38.00 / 75.39 / 114.09 ms`** | `38.86 / 76.65 / 116.23 ms` | **`-2.14 ms` `p50` (`-0.86` fwd, `-1.26` bwd)** |
| **`512²` FP Peak VRAM (Alloc / Res)** | **`28.79 / 31.30 GB`** | `29.17 / 31.67 GB` | **`-0.38 GB` LOWER (`Q1` WINS!)** |
| **`512²` BF16 CD Peak VRAM (`steps 90..100%`)** | **`33.76 / 37.73 GB`** | **`33.76 / 37.71 GB`** | **`0.00 GB` IDENTICAL!** |
| **`summary.json` `data_ms mean / p95`** | `0.743 / 5.891 ms` (`4.0 s` lost) | **`2.173 / 7.105 ms`** (`12.0 s` lost!) | `g8b_2` hit `3×` worse `800 MHz` `data_ms` |
| **Primary `Raw / EMA / Comp / TTA+Comp`** | **`56.36% / 56.27% / 58.64%`** / `59.54%` | `55.89% / 55.89% / 58.50%` / **`59.74%`** | **`Q1` ON `+0.47/+0.38/+0.14 pp`**; `-0.20` TTA |
| **Custom `EMA Macro / Micro / Comp / TTA+Comp`** | `77.20% / 79.07% / 80.07% / 80.67%` | **`77.40% / 79.27% / 80.09% / 80.92%`** | `Q1` OFF `+0.20/+0.20/+0.02/+0.25 pp` |

### 1.2 Why `g8b_2` Projected `+117` More Total Steps — AND the Wild `256²/384²` `22 ms` Straggler Discovery!
Look at the astonishing per-stage `fwd / bwd / data` split between `g8b_1` and `g8b_2` at `256²` (where **`M=8,192 < 10,000` forces `Q1` OFF on BOTH runs**, so their math is 100% identical!) and `384²`:
- **`s1_256` (`s=40..610`):**
  - `g8b_1` Rank 0: `data=0.00`, `fwd=15.92`, **`bwd=73.51`** (`sum=95.1`, `10st_wall=90.20`, `C1 ms_s1=95.7 ms → 4,208` → `631` `256²` + `1,473` `384²` st)
  - `g8b_2` Rank 0: **`data=6.21`**, **`fwd=29.33`**, **`bwd=51.30` (`-22.21 ms`!!)** (`10st_wall=88.56`, `C1 ms_s1=87.7 ms → 4,591` → `689` `256²` + `1,607` `384²` st)
- **`s2_384` (`s=670..2050`):**
  - `g8b_1` Rank 0: `data=0.00`, `fwd=27.75`, **`bwd=67.70`** (`10st_wall=100.02`)
  - `g8b_2` Rank 0: **`data=2.58`**, **`fwd=33.06`**, **`bwd=55.41` (`-12.29 ms`!!)** (`10st_wall=96.62`)
- **What This Proves (Massive Bonus Finding!):**
  1. Because `g8b_2`'s `C1` sampled `ms_s1 = 87.7 ms` (vs `g8b_1`'s `95.7 ms`), `g8b_2` allocated **`+192` more cheap `256²/384²` steps** and **`75` *fewer* `512²` steps** (`3,215` vs `3,290`), explaining the entire `+117` total step count difference despite being `+2.09 ms` *slower* at `512²`!
  2. **Even bigger:** On `g8b_1`, Rank 0 finished `data=0.0 + fwd=15.9` first and **sat waiting `+22.2 ms` inside DDP `bwd` AllReduce (`73.51 ms`)** for a straggler rank hitting `data=6.2 + fwd=29.3`; on `g8b_2`, Rank 0 *was* the straggler (live `/proc/schedstat` on `g8b_2` Rank 0: `CPU 0` had `python run=258.4s` + `pt_autograd_0 run=293.1s`, **`81,216` involuntary preemptions (`nvcsw`)** — `3.5×` worse than Rank 1's `23,514`!), so Rank 0 sailed through `bwd` in **`51.30 ms` (`256²`)** and **`55.41 ms` (`384²`)**!
  3. **Implication:** True un-skewed GPU compute at `256²` is **`15.9 + 51.3 = 67.2 ms`** (`23.0 ms` below live `90.2 ms`!) and at `384²` is **`27.8 + 55.4 = 83.2 ms`** (`16.8 ms` below live `100.0 ms`!) — `F1c` split-core pinning + `3.9 GHz` prefetcher recovers **16–23 ms/step** on Stages 1–2 alone!

### 1.3 How to Make `Q1` (`nvfp4_qkv.py`) *Even Faster* (`-2.1 ms → -3.5 ms`!) — `Q1-v2`
Auditing [nvfp4_qkv.py:3350–3960](file:///home/catid/second/src/second_opt/vos/nvfp4_qkv.py#L3350-L3960) explains why `#787` saw `-0.575 ms/blk` on `G` and `-0.535 ms/blk` on `H`, but only `-0.161 ms/blk` on `AsymKV-FA3D` (`A`), and exposes **two clean lossless fusions**:
1. **1-GEMM Packed `[M, 6144]` Shared-QKV Forward (`-0.4 to -0.6 ms`):** [nvfp4_qkv.py:3488–3490](file:///home/catid/second/src/second_opt/vos/nvfp4_qkv.py#L3488-L3490) already packs `WQ, WK, WV` via `_exec_nvfp4_batched3_delayed`, yet still launches **3 separate** `_nvfp4_scaled_mm_fast` `[M, 2048]` GEMMs in `forward()` (whereas `backward()` already runs 1 packed `[6144, 2048]` wgrad + 1 packed `[M, 2048]` dgrad!). Concatenating `w_row_all` along `N` into `[6144, D//2]` runs **1 fused `[M, 6144]` `tcgen05` NVFP4 GEMM** (`q, k, v = qkv.chunk(3, dim=-1)`), cutting `6 → 2` launches and improving SM wave fill!
2. **Packed `[M_kv, 4096]` AsymKV MXFP8 + Single-Read Norm (`-0.6 to -1.0 ms` across all 4 `A` blocks!):** In [nvfp4_qkv.py:3841–3884](file:///home/catid/second/src/second_opt/vos/nvfp4_qkv.py#L3841-L3884), `_asym_kv_pool_mxfp8_quant_v1` re-reads `x_eff [32768, 2048]` (`134 MB`) in a *second* full HBM pass right after `_exec_rmsnorm_nvfp4_quant` already read `x_eff`, and runs `2` separate `wk`/`wv` MXFP8 GEMMs in fwd + `4` in bwd! Packing `[wk; wv]` into `1` `[4096, 2048]` MXFP8 GEMM (`1` fwd + `2` bwd) + optionally keeping `A`-block `wq` in MXFP8 if `g8b_2`'s `+0.25 pp` Cust TTA edge holds (`Q1` on `G/H` packed-3 only) delivers **`-1.0 to -1.6 ms`** cleanly!

---

## 2. Forensic #2: `28.8 GB / 268.6 GB` HBM3e — Complete Activation Checkpointing & Hidden Manual-Recompute Audit

### 2.1 PyTorch `grad_checkpoint` Is Already `OFF` (`False`)!
Auditing every call site across [train_vos.py:3930](file:///home/catid/second/src/second_opt/vos/train_vos.py#L3930), [models.py:198](file:///home/catid/second/src/second_opt/vos/models.py#L198), and [gen8b_full.json](file:///home/catid/second/results_vos/specs/gen8b_full.json) confirms **`grad_checkpoint = False` across 100% of `g8b_1..8`** (verified directly in `g8b_1/summary.json`: `model_config.grad_checkpoint = False`). Thus, there is **zero** `torch.utils.checkpoint` recomputation to disable!

**Exact `28.79 GB` (`10.7%` of `268.6 GB` HBM3e) Memory Breakdown on Live `g8b_1` (`512² mbs=4 T=8`):**
- FP32 master weights (`395.73M × 4 B`): **`1.58 GB`**
- FP32 DDP gradient buckets (`395.73M × 4 B`): **`1.58 GB`**
- ZeRO-1 sharded `NorOKLS + NorMuon + CautiousAdamW` + `ShardedPowerModelEMA` + `SWA` + NCCL comm buffers: **`~4.6 GB`**
- Full un-checkpointed activations (`S14 L2` deferred residuals + `NVFP4` `0.5 B/el` & `MXFP8` `1 B/el` saved column tensors + `PS4x` decoder): **`~21.0 GB`** (rises `+5.0 GB` to **`33.76 GB`** during BF16 cooldown because BF16 activations are `2–4×` larger!).

### 2.2 Why Is `bwd+ar = 67.0–75.4 ms` (`1.76×–1.98×` `fwd = 38.0 ms`) Without `grad_checkpoint`?
1. **Fundamental Linear/Attention FLOP Ratio:** Every GEMM runs `2` GEMMs in `bwd` (`dX` + `dW`) vs `1` in `fwd` (`2.0×`); cuDNN `sm_100` FlashAttention runs `5` GEMM-equivalents in `bwd` vs `2` in `fwd` (`diag_a_fa3d.json`: `fwd = 1.093 ms`, `bwd = 3.468 ms` = **`3.17×`**!).
2. **8-GPU Systems Overhead Concentrated 100% in `bwd+ar`:** Unlogged `_copy_stream` surge (**`+8.4 ms`**), DDP AllReduce + `25×` Python hooks (**`+5.0 ms`**), and `F1b` `CPU 0` `pt_autograd_r` saturation (**`+4.5 ms`**) all land exclusively inside `bwd_allreduce_ms`!

### 2.3 Hidden Manual Recomputation & Free-`239 GB` HBM3e Trade-Off Audit

| Module / File | Manual Recompute Found Today? | Cost to Cache in HBM3e | **Exact Speedup Reclaimed** | Verdict |
|---|---|---:|---:|---|
| **`GDN2` `gdn2_core_wave6`** ([gdn2.py:3121, 3259, 4961, 5050, 5087, 5390–5397](file:///home/catid/second/src/second_opt/vos/gdn2.py#L5390-L5397)) | **YES!** Recomputes `q_f` (`_gdn2_q_recompute_fwd_kernel`), `kw_f` (`_gdn2_k_recompute_fwd_kernel`), AND **`o_mem = torch.matmul(q_f, sr_g)`** inside `bwd`! | **`+0.80 GB`** (`2 blks × 3 × 134 MB`) | **`-0.8 to -1.3 ms`** (`0` math change!) | **DO IMMEDIATELY (`B3`)!** (`0.3%` of `239 GB` free!) |
| **`HyenaND3D` Factorized `2D+1D`** ([hyena_nd.py:2177, 3715](file:///home/catid/second/src/second_opt/vos/hyena_nd.py#L2177)) | **No** (`save_cache=True` caches `(X_re, X_im, K_re, K_im)` in `v3` FFT; `S12` Q3 saves `z_bhl, inv_ql2, rstd`). | `0 GB` | `0.0 ms` | Already optimal! |
| **`FlashAttention3D` `cuDNN` SDPA** ([attention_3d.py:1566–1577](file:///home/catid/second/src/second_opt/vos/attention_3d.py#L1566-L1577)) | Recomputes `P = softmax(QK^T)` in SRAM (standard FlashAttn). Materializing `4 × 2.95 GB = 11.8 GB` HBM is *slower* than SRAM recompute (`11.8 GB / 5 TB/s = 2.4 ms` read+write). | `+11.8 GB` *(worse)* | *Slower* | Keep FlashAttn; **re-verify `allow_asym_t8=True vs False` (`10 s` gate)** since `attention_3d.py:1567` comment flags `(8200,2824)` crossover vs `gen7b` `-2.2 ms`! |
| **`NVFP4`/`MXFP8` `ctx.save_for_backward`** ([nvfp4_mlp.py:2232](file:///home/catid/second/src/second_opt/vos/nvfp4_mlp.py#L2232), [nvfp4_qkv.py:3509](file:///home/catid/second/src/second_opt/vos/nvfp4_qkv.py#L3509)) | Already saves `h_pre`, `x_col_t`, `w_col_t`, `a_col_t` (NO weight/act re-quant in `bwd`!). **ONLY** `nvfp4_mlp.py` misses `_fast_triton_launch` (`42` `@custom_op` launches/st!). | `0 GB` | **`-0.8 to -1.2 ms`** (`B1`) | **DO IMMEDIATELY (`B1`)!** |
| **`AsyncVOSBatchPrefetcher` Ring Buffers** ([data.py:2868](file:///home/catid/second/src/second_opt/vos/data.py#L2868)) | Allocates/frees `~300 MB/step` dynamic `512²` aug buffers on `_copy_stream` (`CachingAllocator` lock contention!). | **`+1.2 GB`** (`4` static slots) | Part of `A2` (`-5.5..-7.2 ms`) | **DO IMMEDIATELY (`A2`)!** |
| **Free HBM3e Headroom (`640²` / `T=16` / `mbs=8`)** | At `mbs=4`, `512²` uses `28.8 GB` (`10.7%`), `640²` uses `~48–51 GB` (`19%`), `T=16` uses `~55 GB` (`20%`), **`mbs=8` (`bs_global=64`) uses `~52 GB` (`19%`)** — zero need for `grad_checkpoint=True` on ANY Gen 9 config! | `+20–26 GB` | `mbs=8`: `-15–18%` ms/clip *(halves opt steps; LR-gated A/B!)* | Keep `grad_checkpoint=False` for `512²`, `640²`, & `T=16`! |

---

## 3. Complete Millisecond Anatomy of `g8b_1` (`116.43 ms`) & `g8b_2` (`118.52 ms`) at `512²`

Decomposing live `g8b_1` (`116.43 ms` TRUE wall = **`91.73 ms` `#787` solo floor** + **`24.70 ms` live 8-GPU gap**; `g8b_2` = `93.83 ms` solo + `24.69 ms` gap!):

| Component (`g8b_1`, `512² mbs=4 T=8`) | `fwd` (`ms`) | `bwd+ar` (`ms`) | `opt/data` (`ms`) | **Total (`ms`)** | Share | Source / Primary Gen 9 Lever |
|---|---:|---:|---:|---:|---:|---|
| **Trunk `2× HyenaND3D` (`blocks[0,4]`)** | `~7.2` | `~15.5` | — | **`22.68`** | `19.5%` | `#787` ABCCBA (`11.606 + 11.071 ms`): `B1`, `B2` (`1-GEMM [M,6144]`), `C1` |
| **Trunk `2× GDN2` (`blocks[2,6]`)** | `~4.4` | `~9.5` | — | **`13.91`** | `11.9%` | `#787` ABCCBA (`2 × 6.956 ms`): `B1`, `B2`, **`B3` (cache `q_f/kw_f/o_mem`, `-1.0 ms`)** |
| **Trunk `4× AsymKV-FA3D` (`blocks[1,3,5,7]`)** | `~9.1` | `~19.7` | — | **`28.84`** | `24.8%` | `#787` ABCCBA (`3×7.169 + 7.330 ms`): `B1`, `B2` (`1-GEMM [M_kv,4096]`), `B5` (`asym_t8`), `C1` |
| **Stem + `patch_embed` + `corr_enc` + `in_corr`** | `~5.5` | `~5.5` | — | **`~11.00`** | `9.4%` | `bench_s14_cg`: `B5` (fused `ConvGNAct+GELU` + zero-cat stem/corr) |
| **`MidCorr` + `MFBank` (`S13` 2D-TMA)** | `~1.8` | `~2.7` | — | **`~4.50`** | `3.9%` | `S13` already 2D-TMA; clean! |
| **Decoder (`SimpleFPN + W8 PS4x`)** | `~3.0` | `~4.5` | — | **`~7.50`** | `6.4%` | `B5` (fuse `tap_fuse`/`up16_8`/`fuse_s4` zero-cat + `DWConv7x7+GN`) |
| **`CompilableVOSLoss v2` (base, no `L_dist`)** | `~2.3` | `~1.0` | — | **`~3.30`** | `2.8%` | **`B4` (`FusedVOSLossV2` Triton, `-1.8..-2.8 ms` incl. `L_dist`!)** |
| **SUBTOTAL: Solo 1-GPU Floor (`#787`)** | **`~33.3`** | **`~58.4`** | **`0.0`** | **`91.73`** | **`78.8%`** | *(`g8b_2` Q1 OFF = `93.83 ms`, `+2.10 ms`)* |
| **Live 8-GPU Gap — Tier A1–A5 (`#794` §2)** | `+4.7` *(+1.36 ref)* | **`+17.0`** *(+8.4 unlog + 5.0 DDP + 4.5 CPU0 − ...)* | `+1.6` *(opt/data)* | **`+24.70`** | **`21.2%`** | **`A1`–`A5` recovers `-13.5 to -18.0 ms` with `0` math change!** |
| **TOTAL LIVE 8-GPU `g8b_1` (`512²` TRUE Wall)** | **`38.0`** *(+1.36)* | **`75.4`** *(67.0 log)* | **`1.6`** *(avg)* | **`116.43`** | **`100.0%`** | *Exact live match (`g8b_2` = `118.52 ms`)!* |

---

## 4. Ranked Sub-`85 ms` Live 8-GPU `512²` Roadmap (Exact Non-Overlapping Waterfall)

Starting from **TRUE live 8-GPU `g8b_1` `116.43 ms`** (`5,394` steps / `600 s`):

| Rank | ID | Optimization | Tier / Math Impact | `512²` Gain (`ms`) | `256²` / `384²` Gain | Cumul. Live `512²` (`ms`) |
|---:|---|---|---|---:|---:|---:|
| — | — | **Live `g8b_1` `512²` TRUE 10-Step Wall** | Baseline | — | `90.2 / 100.0` | **`116.43`** |
| **1** | **`A2`** | **Cure Unlogged `bwd` `+8.4 ms` Surge:** gate `_copy_stream` aug on `ev_bwd_done` + pre-allocated uint8→BF16 ring (`+1.2 GB`) + 1-step launch depth cap | **Tier A** (`0` math) | **`-5.5 to -7.2`** | `-0.2 / -2.5` | `109.2 – 110.9` |
| **2** | **`A1`** | **`F1c` Split-Core Affinity:** `main→cpus[0]`, `pt_autograd_r→cpus[1]`, `prefetcher→cpus[2]` (all `3.9 GHz` after Step-1 `.backward()`, curing `99.7%` `CPU 0` collision!) | **Tier A** (`0` math) | **`-3.8 to -4.6`** | **`-14.0 / -10.0`** | `104.6 – 107.1` |
| **3** | **`A5`** | **Zero-Read DDP-Hook `ZClip`** (L2 `norm²` inside BF16 hook, `-0.6 ms`) + **C++/Triton BF16 hook** (kills `25×` GIL callbacks) + **`NCCL_NVLS=1` gate / `bucket_cap_mb={64,128}`** | **Tier A** (`0` math) | **`-2.0 to -3.4`** | `-2.0 / -2.5` | `101.2 – 105.1` |
| **4** | **`B4`** | **Hybrid Triton `FusedVOSLossV2` + Single-Pass Fused `L_dist`** (upgrades `loss_kernels.py`; collapses `L_dist`'s `+1.10 ms → +0.08 ms`, zero `.float()/.contiguous()` copies!) | **Tier B** (`0` math) | **`-1.8 to -2.8`** | `-0.4 / -1.0` | `98.4 – 103.3` |
| **5** | **`B1`** | **Backport `torch._scaled_mm_v2` (40 sites: `fp8_fused` `31`, `fp8_linear` `6`, `attention_3d` `3`) + `_fast_triton_launch` to `nvfp4_mlp.py` (`42` launches/st!)** | **Tier B** (`0` math) | **`-1.6 to -2.4`** | **`-3.5 / -2.0`** | `96.0 – 101.7` |
| **6** | **`A3`** | **OKLS Staggered Refresh `n_chunks=8`** (`1` factor/refresh, `rf=32`, 2-stream poles → `0.00 ms` `fwd` spill!) | **Tier A** (`0` math) | **`-1.2 to -1.4`** | `-1.6 / -1.6` | `94.6 – 100.5` |
| **7** | **`A4`** | **Decouple `is_log_step` from `should_flush`** (`pending_max=50`, `2%` sync!) + `gpu_queue_depth=4` + `POSIX_FADV_WILLNEED` (`data_ms 0.74→0.02 ms`) | **Tier A** (`0` math) | **`-1.0 to -1.4`** | `-1.5 / -1.0` | `93.2 – 99.5` |
| **8** | **`B5`** | **Fused Stem/PS4x `ConvGNAct+GELU`/zero-cat + Triton `gpu_vos_augment` + cuDNN 9.26 `allow_asym_t8` re-check** | **Tier B** (`0` math) | **`-1.2 to -2.2`** | `-0.5 / -0.9` | `91.0 – 98.3` |
| **9** | **`B2`** | **`Q1-v2` Fused 1-GEMM `[M,6144]` Shared-QKV fwd + 1-GEMM `[M_kv,4096]` AsymKV + single-read AsymKV norm** | **Tier B** (`0` math) | **`-1.0 to -1.6`** | `-0.8 / -1.0` | `89.4 – 97.3` |
| **10** | **`B3`** | **Cache `GDN2` `(q_f, kw_f, o_mem)` (`+0.80 GB` of `239 GB` free HBM3e)** — deletes 4–6 Triton recompute kernels + 2 matmuls in `bwd`! | **Tier B** (`0` math) | **`-0.8 to -1.3`** | `-0.3 / -0.6` | **`88.1 – 96.5`** *(**`~90.0 ms` pure lossless = `7,442` st!**)* |
| **11** | **`C1`** | **`NVFP4 S14-Plus`:** `block[7]` MLP (`skip_last_n=0`) + `min_m=8000` (`256²` `-4..-6 ms`) + `u32` swizzled scales in `fp8_fused.py` | **Tier C** *(A/B gate)* | **`-1.2 to -2.2`** | **`-5.0 / -1.5`** | `85.9 – 95.3` |
| **12** | **`C2`** | **Per-Bucket FP8-E4M3 DDP AllReduce Compression** (`396 MB` vs `792 MB` NVLink wire!) + **`5%` BF16 CD trim** (`+7.5 s` active!) | **Tier C** *(A/B gate)* | **`-0.8 to -1.6`** | `-0.8 / -0.8` | **`84.3 – 94.5`** *(**Target `84.5 ms` = `7,910` st; Stretch `81.5 ms` = `8,276` st!**)* |

> **600.0 s Iso-Time Step-Count Payoff (`15/35/50` ProgRes, `5%` BF16 CD, `active_s = 598.0 s`):**
> - **Current Live `g8b_1` (`90.2 / 100.0 / 116.4`, `10%` CD):** `109.4 ms` weighted → **`5,394` actual steps**
> - **Tier A+B Pure Lossless (`58 / 73 / 90.0`, `5%` CD):** `80.35 ms` weighted → **`7,442` steps (`+38.0%` more steps, ZERO math change!!)**
> - **Tier A+B+C Target (`54 / 69 / 84.5`, `5%` CD):** `75.60 ms` weighted → **`7,910` steps (`+46.6%` more steps — BREAKING `85 ms`!)**
> - **Tier A+B+C Stretch (`51 / 65 / 81.5`, `5%` CD):** `72.25 ms` weighted → **`8,276` steps (`+53.4%` more steps!)**

---

## 5. Exact Line-by-Line Gen 9A Build Sprint Patch Spec (Zero-Math First Wave: `116.4 → ~90 ms`!)

Execute in **3 disjoint parallel lanes** immediately after `gen8b_full` finishes (zero file conflicts!):

### Lane 1 — `train_vos.py` + `data.py` + `ema_clip.py` + `okls.py` (Tier A: `-13.5 to -18.0 ms`, `0` math change!)
1. **[train_vos.py:1144–1160, 6142–6144](file:///home/catid/second/src/second_opt/vos/train_vos.py#L1144-L1160) (`A1` `F1c` Split-Core):** Remove pre-step-1 `_pin_main_thread_single_core(pinned_cpus)`. Add one-shot `_pin_rank_threads_f1c(pinned_cpus, ctx.local_rank, prefetcher)` invoked immediately after `step == 1` `scaled_loss.backward()`:
   - Main thread `threading.get_native_id()` → `{cpus[0]}`.
   - `/proc/self/task/*/comm` matching `f"pt_autograd_{ctx.local_rank}"` (and any `pt_autograd_*`) → `{cpus[1]}`.
   - `prefetcher._thread.native_id` → `{cpus[2]}` (prevents `800 MHz` `powersave` throttling!).
   - Remaining threads stay on `cpus[3:]`.
2. **[data.py:2450, 2835–2988](file:///home/catid/second/src/second_opt/vos/data.py#L2835-L2988) + [train_vos.py:6645](file:///home/catid/second/src/second_opt/vos/train_vos.py#L6645) (`A2` + `A4`):**
   - Pass `ev_bwd_done: torch.cuda.Event` (recorded right after `b1.record()` in `train_vos.py:6645`) into `prefetcher.set_bwd_done_event(ev_bwd_done)`: keep DMA `slot.*.to(device, non_blocking=True)` un-gated, then call `self._copy_stream.wait_event(ev_bwd_done)` right before `compiled_fn(...)` so `gpu_vos_augment` never collides with `bwd + 25× DDP AllReduce`!
   - Pre-allocate `4` static GPU aug ring buffers (`gpu_queue_depth = 4`, keep `frames_in` uint8→BF16 inside `_compiled_aug_core`, eliminating the `100.7 MB` FP32 copy at [data.py:2868](file:///home/catid/second/src/second_opt/vos/data.py#L2868)!).
   - Add `os.posix_fadvise(fd, off, nbytes, os.POSIX_FADV_WILLNEED)` 8 clips ahead in `VOSShardHandle`.
   - Keep a 2-slot ring of `ev_step_done` in `train_vos.py` and call `ev_step_done_prev2.synchronize()` at step start (bounds CPU launch lead to `≤ 1` step with `0.00 ms` GPU bubble!).
3. **[train_vos.py:5891, 6669–6687](file:///home/catid/second/src/second_opt/vos/train_vos.py#L6669-L6687) (`A4`):** Set `pending_max = 50` on `600 s` runs (`20` on `120 s`), remove `is_log_step` from `should_flush` so buffered log rows flush cleanly every `50` steps (`2%` sync rate instead of `10%`), and fix `SelfCalib C2` to use median of `10` non-refresh steps + `fp8_bf16_cooldown_frac = 0.05` (`active_s ∈ [595, 602] s`).
4. **[okls.py:1400, 2124–2176](file:///home/catid/second/src/second_opt/optimizers/okls.py#L1400) (`A3`):** Change `n_chunks = min(4, ...)` → `min(8, total_count)` (`1` factor/refresh), default `refresh_freq = 32` (`stag_period = 4`), and split the 6 poles across `plan.refresh_streams[:2]` → `0.00 ms` `fwd` spill!
5. **[train_vos.py:5107](file:///home/catid/second/src/second_opt/vos/train_vos.py#L5107) + [ema_clip.py:1400–1470](file:///home/catid/second/src/second_opt/vos/ema_clip.py#L1400-L1470) (`A5`):** Register a fused Triton BF16-cast + `bucket_norm_sq` DDP comm hook (accumulating `sum(g^2)` into `zclip._total_sq_buf` while each `32/64 MB` bucket is hot in L2, replacing the synchronous `1.58 GB` FP32 `FusedGPUZClip` scan!). Run 30-step 8-GPU gate on `NCCL_NVLS_ENABLE=1` + `bucket_cap_mb ∈ {32, 64, 128}`.

### Lane 2 — `fp8_linear.py` + `fp8_fused.py` + `nvfp4_mlp.py` + `nvfp4_qkv.py` + `attention_3d.py` + `gdn2.py` (Tier B1–B3: `-3.4 to -5.3 ms`, `0` math change!)
1. **[fp8_linear.py](file:///home/catid/second/src/second_opt/vos/fp8_linear.py) (`6` sites), [fp8_fused.py](file:///home/catid/second/src/second_opt/vos/fp8_fused.py) (`31` sites), [attention_3d.py](file:///home/catid/second/src/second_opt/vos/attention_3d.py) (`3` sites) (`B1`):** Share `_mxfp8_scaled_mm_v2` from `fp8_linear.py` replacing all 40 `F.scaled_mm` calls (`bit-identical`).
2. **[nvfp4_mlp.py:2185–2370](file:///home/catid/second/src/second_opt/vos/nvfp4_mlp.py#L2185-L2370) (`B1`):** Wire `_use_eager_fastpath` + `_fast_triton_launch` (already proven in `nvfp4_qkv.py:2630–2725`) across all `42` per-step MLP Triton launches!
3. **[nvfp4_qkv.py:3488–3490, 3841–3884](file:///home/catid/second/src/second_opt/vos/nvfp4_qkv.py#L3488-L3490) (`B2`):** Fuse `SharedQKVNVFP4` forward into **1 packed `[M, 6144]` NVFP4 GEMM** and pack `AsymKV` `[wk; wv]` into **1 `[M_kv, 4096]` MXFP8 GEMM**.
4. **[gdn2.py:5300–5415](file:///home/catid/second/src/second_opt/vos/gdn2.py#L5300-L5415) (`B3`):** Add `cache_fwd_intermediates: bool = True` (auto-disabled when `grad_checkpoint=True`) to `_gdn2_core_wave6` saving `(q_f, kw_f, o_mem)` (`+0.80 GB` total) and skipping `_gdn2_q_recompute_fwd_kernel`, `_gdn2_k_recompute_fwd_kernel`, and backward `torch.matmul(q_f, sr_g)`!

### Lane 3 — `loss_kernels.py` + `regional_compile.py` + `models.py` (Tier B4–B5: `-3.0 to -5.0 ms`, `0` math change!)
1. **[loss_kernels.py:3342–3980](file:///home/catid/second/src/second_opt/vos/loss_kernels.py#L3342-L3980) (`B4`):** Fuse `L_dist` (boundary-guarded sibling suppression) directly into `_vos_pass1_stats_band_hist_kernel` + `_vos_bwd_kernel` (`+0.08 ms` vs `+1.10 ms`!), add `unc_loss` + `pass1_s4_loss` 0-D buffer hooks, and enable `--fused-vos-loss-v2` by default under `--compile-regions` (`max_abs_diff < 1e-4` parity gate vs `CompilableVOSLoss`!).
2. **[models.py](file:///home/catid/second/src/second_opt/vos/models.py) (`B5` + Tier 2):** Wire `forward_zero_cat` on `fuse_s4` / `fuse_s2` + `triton_sobel_convex_up2x` (for `2-Tap`) + `Conv2d(25, 64, k=3)` replacing `59 MB` `c4d + Linear(225, 64)` (for `IC2`).

### Mandatory Gen 9A 8-GPU Acceptance Gate (`~2 min` total on GPUs `0–7`)
1. **30-Step 8-GPU `256/384/512` Telemetry Gate (`g8b_1` config):**
   - `/proc/{pid}/task/*/schedstat`: `wait_on_cpu_q < 0.05 s` & `nvcsw < 500` on BOTH `python` and `pt_autograd_r` across all 8 ranks!
   - `all_bwd_p50 − log_bwd ≤ 0.5 ms` (down from `+8.40 ms`!).
   - `m30==20` `fwd` refresh spike `≤ 0.5 ms` (down from `+8.14 ms`!).
   - `data_ms p95 < 0.05 ms` (down from `5.89–7.11 ms`!).
   - **Target Wall:** **`≤ 92.0 ms`** lossless (`Tier A+B`) / **`≤ 85.0 ms`** with `Tier C` (`C1+C2`) at `512²`, **`≤ 60 ms`** at `256²`, `0` `reducer.cpp:337` warnings, `0` recompiles, `0` NaNs, exact step-10 loss parity (`±1e-4` for Tier A+B)!
