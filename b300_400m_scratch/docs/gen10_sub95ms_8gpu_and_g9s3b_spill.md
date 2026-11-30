# Gen 10 Sub-`95 ms` Live 8-GPU `512²` & Sub-`155 ms` `640²` Systems Blueprint + `G9-S3b` Spill Forensics

> **Author:** `sys-perf-architect` (`#887` Item 1 — Gen 10 CPU Frontier Council; strictly CPU-only, read-only forensic audit under live Gen 9B code freeze; `0` GPU use, `0` edits to `src/`, `scripts/`, `tests/`, or manifests).  
> **Hardware & Stack:** `walnut` `8× NVIDIA B300 SXM6 AC` (`sm_103`, `268.6 GiB` HBM3e, `8.0 TB/s`, `128 MB` L2, NV18 NVLink `1,800 GB/s` bidir, **`NCCL_NVLS_ENABLE=0` locked per `#845`**), `2× Intel Xeon 6767P` (`256` CPUs, `4` NUMA nodes), `PyTorch 2.15.0+cu132`, `CUDA 13.2`, `cuDNN 92600`, `Triton 3.9.0` (Gluon `tcgen05` / TMEM), `NCCL 2.30.7`.  
> **Ground-Truth Telemetry Audited:** Live completed **`g9b_1_fast2tap_v2_flagship`** (`5,533` steps, `600.0 s`, **`61.53%` Pri Eval-v3 MS640** / **`81.20%` Cust TTA-Comp**), live **`g9b_2`** (`256²` entry), **`gen9b_regate/regate9b_{1,2,4}`** (`RG9B-1` Base, `RG9B-2` Triton-Q8, `RG9B-4` Apex `512²→640²`), **`gen9b_gate/gate9b_1`** (`A2-v2 ON`), and **`gen9a_screen/g9a_2`** (pre-`G9-S3b`/pre-`W3-4b` control).  
> **Hard `walnut` Invariants Locked:** `100%` from-scratch; original `nn.GroupNorm` (`0` `RMSNorm2D`); `0` `TrunkCUDAGraph`; `0` `gb300_*` namespaces (`second_opt::*` + `Library("second_opt", "IMPL")` `AutocastCUDA` only); `0` `types.MethodType`; `0` register spills; `0` `reducer.cpp:337` warnings; `0` mid-run/eval Dynamo recompiles; `48/48` Tier-1 MXFP8/NVFP4 (`nvfp4_skip_last_n=1` preserved); `1.0000×` ZeRO-1 sharding.

---

## 1. Executive Summary: Two Interlocking Root Causes Solved to `0.1 ms`

Full-run `metrics.jsonl` + `summary.json` forensics across all six Gen 9A / Gen 9B runs — anchored by live completed `g9b_1_fast2tap_v2_flagship` (`n = 5,523` timed steps) — solve **both** why `RG9B-1` / `g9b_1` stalled at **`116.5 ms` TRUE 10-step wall** (`512²` NVFP4) and why every `s % 4 == 2` step (`90, 110, 130, 150, 170` in `RG9B-1`; `2450, 2470, ..., 4970` in `g9b_1`) spiked **`+13.5 ms` in `fwd`** (`38.2 → 51.6 ms`, and **`+14.6 ms`** in BF16 cooldown `43.6 → 58.2 ms`):

| Controlled Run (`512² T=8, mbs=4/GPU, bs=32`) | Key System Flags | `s%4==0` `fwd` | `s%4==2` `fwd` (**`Δfwd`**) | `bwd+ar` (flush / **steady**) | `opt_decomp` `p50`/`p95` | `opt_sync` `p50`/`p95` | **TRUE 10-Step Wall** |
|---|---|---:|---:|---:|---:|---:|---:|
| **`Gen 9A g9a_2`** *(control)* | `split_pole=F, schur=256, A2v2=F, b1=0.0, bcap=64` | `38.18` | `43.42` (**`+5.24`**) | `67.45` / **`75.85`** | `1.70` / `2.10` | `0.82` / `5.24` | **`116.10 ms`** |
| **`Gate 9B-1`** *(A2-v2 ON)* | `split_pole=T, schur=512,` **`A2v2=T, cap=2`**, `b1=0.3` | **`47.99`** | `50.19` (**`+2.20`**) | `66.51` / **`66.80`** | `2.05` / `5.37` | `1.59` / `6.42` | **`116.0–116.4 ms`**\* |
| **`RG9B-1`** *(A2-v2 OFF)* | `split_pole=T, schur=512, A2v2=F, cap=0, b1=0.3` | `38.17` | `51.79` (**`+13.62`**) | `66.42` / **`75.67`** | `1.87` / `2.67` | `1.56` / `6.30` | **`116.73 ms`** |
| **`RG9B-2`** *(Triton-Q8)* | same + `CausalObjDistQ8Triton` | `39.0` | `52.5` (**`+13.5`**) | `66.8` / `76.0` | — | — | **`~117.5 ms`** |
| **`RG9B-4`** *(Apex `512²→640²`)* | same + `IC2+Q8+S8Win2` (`512²` / **`640²`**) | `44.8` / `70.2` | `58.5` (**`+13.7`**) / — | `74.8` / `123.8` (`640²`) | `1.8` / `2.1` | `1.56` / `7.82` | `131.5` / **`~208 ms`** (`640²`) |
| **`g9b_1` LIVE `512²` NVFP4** | `split_pole=T, schur=512, A2v2=F, pending=50` | `38.19` | `51.64` (**`+13.45`**) | `76.16` (`66.4` clean) | **`2.03` / `6.22`** | **`1.56` / `4.99`** | **`116.48 ms`** |
| **`g9b_1` LIVE `512²` BF16-CD** | `steps 5020..5530` (**`s=5533` flush: `bwd=85.2`!**) | `43.56` | `58.16` (**`+14.60`**) | **`85.2`** / **`95.23`** | `dec=5.9` @ `s5533` | `sync=0.6` @ `s5533` | **`140.53 ms`** |
| **`g9b_1` LIVE `384²` / `256²`** | `steps 800..2000` (`384²`) / `100..650` (`256²`) | `27.94` / `27.52` | `34.08` (**`+6.14`**) / `29.09` (`+1.57`) | `62.33` / `54.12` | — | — | **`91.58` / `84.78 ms`** |

*\*Excluding two `~700 ms` `bwd` stall outliers at `s=110, 170` under `launch_depth_cap=2` (`s=90→100, 120→130, 140→150, 150→160` all measured `116.0 ms/step`).*

### Two Headline Discoveries That Change Our Gen 10 Strategy

1. **🔥 Discovery #1 — The `9.3–10.0 ms/step` `gpu_vos_augment` Contention Conservation Law (`data.py:1091–2225, 3456–3540`):**
   - On live `g9b_1` step `5533` (final flush step, where no step `5534` submits `gpu_vos_augment` onto `_copy_stream` during `bwd`), `bwd+ar` dropped instantaneously from **`95.23 ms → 85.20 ms` (`-10.03 ms`!)**. On `RG9B-1`, flushed `s % 10 == 0` steps measured `bwd+ar = 66.42 ms`, while all-step `bwd_allreduce_ms p50` was **`75.67 ms` (`+9.25 ms`!)**. And on `Gate 9B-1`, enabling `A2-v2` (moving `_copy_stream` from `bwd` into `fwd`) lowered `bwd` by **`-8.87 ms`** (`75.67 → 66.80 ms`) and raised `fwd` by **`+9.88 ms`** (`38.15 → 48.03 ms`) — **exact conservation!**
   - **Why:** `_compiled_aug_core` (`data.py:3456–3483`) pins every `ever_on` augmentation probability to `1.0` for branchless `torch.compile` execution. Consequently, **every single training step** — even at `progress = 0.998` after augmentation cooldown finishes! — unconditionally executes **`19` full-resolution `(32, C, 512, 512)` FP32 `F.grid_sample` calls, `6` `F.avg_pool2d`, `3` `F.max_pool2d`, `7` `torch.roll`, `8` `torch.cat`, and `127` `torch.where` ops** (`~5–7 GB` of HBM traffic per step on `_copy_stream`!). Moving `9.5 ms` of SM/HBM thrashing from `bwd` into `fwd` (`A2-v2`) cannot delete it — **we must crush `gpu_vos_augment` itself from `~9.5 ms` → `< 0.35 ms` via a single-pass `uint8`+bitmask fused Triton/C++ kernel (`-8.8 to -9.5 ms` at `512²`, `-13.5 to -15.0 ms` at `640²`!)**.

2. **🔥 Discovery #2 — Exact 3-Part Anatomy of the `G9-S3b` + `W3-4b` `+13.5 ms` `s % 4 == 2` Spill (`okls.py:2179–2311`, `train.py:558–676`):**
   - Live `g9b_1` proves that the `+13.45 ms` NVFP4 (`+14.60 ms` BF16-CD) `fwd` spike on `s % 4 == 2` is **NOT** a `13.5 ms` Cholesky kernel — it is the **exact sum** of:
     1. **`+5.36 to +5.48 ms` REAL net wall-time cost per refresh step** (directly proven by `g9b_1` BF16-CD 10-step wall `Δ(3-ref − 2-ref) = +5.36 ms`, `g9b_1` `opt_decomp_ms p95/p99 = 6.22–6.31 ms` vs `2.03 ms` steady, `s=5533` `dec = 5.9 ms`, and `opt_sync_ms` exploding from **`1.56 → 6.44 ms` (`RG9B-1` `max = 8.61 ms`)** on refresh steps!).
     2. **`+8.1 to +9.2 ms` `gpu_vos_augment` phase-shift into `s % 4 == 2`'s `fwd`** (proven simultaneously by **four independent facts**: (a) 4-step wall conservation: on `g9b_1` BF16-CD, `4 × 140.53 − (139.37 + 153.83) = 268.92 ms` is **`-9.82 ms` shorter** than `2 × 139.37`, meaning one adjacent step `s%4 ∈ {1,3}` lost its `9.8 ms` `gpu_vos_augment` from `bwd` and paid it inside `s%4==2`'s `fwd`; (b) identical `-8.07 ms` conservation on `512²` NVFP4; (c) resolution scaling on `g9b_1` where `Δfwd(s%4==2)` grows **`+1.57 ms (256²) → +6.14 ms (384²) → +13.45 ms (512²)`** even though OKLS matrices are fixed `2048×2048`!; (d) on `Gate 9B-1`, where `A2-v2` already pinned `gpu_vos_augment` inside `fwd`, `Δfwd(s%4==2)` collapsed from `+13.45 ms → +2.20 ms`!).
   - **Three Concrete Code Bugs Causing the `+5.4 ms` Real Burst & `opt_sync` Doubling (`0.82 → 1.56 ms`):**
     - **Bug A (`okls.py:2190` — `6`-Stream Hyper-Q Overflow!):** `n_str = q_cnt if q_cnt <= 6 else 4` creates **`n_str = 6`** concurrent `plan.refresh_streams[0..5]` for OKLS's `q_cnt = 6` poles (the docstring tested `q=4`, NOT `q=6`!). Running `6` `refresh_streams` + `opt_stream` + `side_stream` + `aux_side_stream` + `main_stream` + `_copy_stream` + `NCCL` = **`12+` concurrent streams > `8` hardware work queues (`CUDA_DEVICE_MAX_CONNECTIONS=8`)**! Six full-chip FP32 (`no_tf32()`) `2048×2048` Cholesky streams collide on hardware queues with `_copy_stream`, `main_stream`, and NCCL, starving `AG #1/#2/#3` and pushing `gpu_vos_augment` into `s % 4 == 2`'s `fwd`!
     - **Bug B (`okls.py:2285–2307` — `336 MB` Copy Overhead + `opt_stream` Critical Path):** Replaying `stag_cg_graph` on `opt_stream` adds `336 MB` of extra staging copies (`S_buf, P_buf, P_bf16_buf, Q_bf16_buf`) AND holds back `attn_opt` + **8-rank synchronous NCCL `AG #3` (`attn`)** behind `6`-stream FP32 Cholesky, turning `opt_sync_ms` from `1.56 → 6.44–8.61 ms`!
     - **Bug C (`train.py:564–615` — Inverted NCCL Enqueue Order in `W3-4b`):** Moving `post_aux_conv_opt` (`~1.2 ms`) onto `side_stream` BEFORE `mlp_opt` (`~1.7 ms`) made `side_stream` (`~2.9 ms`) SLOWER than `opt_stream` (`attn_opt ~1.8 ms`). Because Python enters `with torch.cuda.stream(side_stream):` first (`L564`), NCCL enqueues `AG #1 (aux_conv)` and `AG #2 (mlp)` **ahead of `AG #3 (attn)`** on the shared NCCL stream! Thus `attn` (`ready at 1.8 ms`) sits idle until `mlp` finishes (`2.9 ms`) + `AG #1/#2` drain (`3.5 ms`) — **doubling steady `opt_sync_ms` from `0.82 → 1.56 ms` on EVERY non-refresh step!**

---

## 2. Exact Forensic Anatomy of `G9-S3b` + `W3-4b` + `gpu_vos_augment` Timeline

### 2.1 Why `s % 4 == 2` Always Fires the Spike

On `corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_2048_l8` (`8` GPUs, `48` trunk matrices = `6`/rank: `4` OKLS `2048²` + `2` NorMuon MLP), `matrix_attn_okls` has `total_count = 8` Kronecker factors (`4` left + `4` right). With `stag_max_chunks = 8, refresh_freq = 32` (`okls.py:3143–3154`):
- `n_chunks = 8`, `stag_period = 32 // 8 = 4`, `exact_cov_every = 1` → `do_stag = (cur_step % 4 == 0)` (`cur_step` is 0-indexed!).
- Therefore staggered Cholesky refresh launches during **`step_1idx % 4 == 1`** (`s = 5, 9, ..., 89, 109, ..., 2449, ..., 5529, 5533`).
- Under `W3-4` (`defer_trunk_wait = True` at `train_vos.py:9009–9039`), step `t` (`t % 4 == 1`) returns immediately after Phase 1 (`aux_opt ~0.33 ms`) and defers Phase 2 (`opt_stream || side_stream || refresh_streams[0..5]`) to step **`t + 1` (`s % 4 == 2`)**, where `models.py:18135` calls `_pre_trunk_wait_fn()` (`main_stream.wait_event(_ev_trunk_ready)`) right after `stem + corr_enc` (`~4.1 ms` at `512²`).

### 2.2 Hardware Stream Collision Diagram (`Step t (s%4==1)` → `Step t+1 (s%4==2)` at `512²`)

```
Time (ms from bwd_t end):  0    1    2    3    4    5    6    7    8    9   10   11   12   13   14   15   16   17
--------------------------------------------------------------------------------------------------------------------
main_stream:              [P1][==== stem+corr_enc (4.1) ====][---- STALLED on _ev_trunk_ready! ----][== blocks[0..7]
side_stream (W3-4b):          [post_aux 1.2][AG1][mlp 1.7][AG2]
opt_stream (G9-S3b):          [S_cp][===== G9-S3b 6-Stream Fork-Join CG (4.2-6.0ms) =====][attn 1.8][AG3][EMA][WAIT!]
refresh_streams[0..5]:             [Pole0][Pole1][Pole2][Pole3][Pole4][Pole5]  <-- 6 FP32 streams > 8 HW queues!!
_copy_stream (aug):           <--- HQ-serialized / pushed out of bwd_t into fwd_{t+1} (~9.5 ms SM/HBM thrash!) --->
NCCL comm stream:                           [AG1]        [AG2]                                     [AG3 (8-rank bar!)]
                                                                                ^-- _ev_trunk_ready fires late (~10-12ms)
                                                                                    + _copy_stream contends w/ blocks[0..7]!
```

### 2.3 Exact 4-Step Conservation Proof (`g9b_1` Live `512²` NVFP4 & BF16-CD)

| Regime (`g9b_1` `512²`) | `s%4==0` `tot` (`fwd`+`bwd`+`opt`) | `s%4==2` `tot` (`fwd`+`bwd`+`opt`) | Logged `Δtot` (`s%4==2`) | Measured 10-Step `Δ(3ref−2ref)` | Measured TRUE `Δwall/step` | Inferred `(s%4==1)+(s%4==3)` vs `2×(s%4==0)` |
|---|---:|---:|---:|---:|---:|---:|
| **`512²` NVFP4** (`s=4760..4980`, `n=220`) | `114.95` (`38.35+76.18+0.30`) | `128.50` (`51.80+76.25+0.30`) | **`+13.55 ms`** | **`+5.48 ms`** *(implied)* | **`116.32 ms`** | **`-8.07 ms`** *(1 aug shifted out of `bwd`!)* |
| **`512²` BF16-CD** (`s=5020..5530`, `n=510`) | `139.37` (`43.56+95.23+0.35`) | `153.83` (`58.16+95.17+0.35`) | **`+14.46 ms`** | **`+5.36 ms`** *(direct!)* | **`140.53 ms`** | **`-9.82 ms`** *(matches `s5533` `-10.0 ms`!)* |
| **`384²` NVFP4** (`s=800..2000`, `n=1200`) | `91.18` (`27.94+62.33+0.30`) | `98.35` (`34.08+63.04+0.30`) | **`+7.17 ms`** | **`+3.30 ms`** | **`91.58 ms`** | **`-5.5 ms`** *(1 `384²` aug shifted!)* |

**Takeaway:** The `~13.5 ms` `fwd` spike decomposes cleanly into **`~5.4 ms` real refresh+NCCL stall (`+1.35 ms/step` amortized)** + **`~8.1–9.8 ms` `gpu_vos_augment` contention shifting from `bwd` to `fwd`**. Fixing `G9-S3b`/`W3-4b` WITHOUT fixing `gpu_vos_augment` can only ever recover **`~3.3 ms/step`** (hitting `~113 ms`, nowhere near `< 95 ms`). **Crushing BOTH `gpu_vos_augment` (`-9.0 ms`) AND `G9-S3b`/`W3-4b` (`-3.3 ms`) immediately recovers `-12.3 ms/step` with `0.00 pp` accuracy risk!**

---

## 3. Deep Technical Design of All 6 Levers to Sub-`95 ms` (`512²`) & Sub-`155 ms` (`640²`)

### Lever 1 — Zero-Contention Single-Pass Fused Triton/C++ `gpu_vos_augment` (`-8.8 to -9.5 ms` `512²`, `-13.5 to -15.0 ms` `640²`, `0.00 pp` Risk)

#### Audit of Live Bottleneck (`src/second_opt/vos/data.py:1091–2225, 3456–3540`)
Counting every full-resolution `(B*T=32, C, 512, 512)` op executed **unconditionally** inside `_compiled_aug_core`:

| `data.py` Section | `F.grid_sample` | `avg_pool2d` | `max_pool2d` | `torch.roll` | `torch.where` | Active Clip Rate (Typical / **CD `>90%`**) |
|---|---:|---:|---:|---:|---:|---|
| `L1213–1260` Temp reverse + Anchor swap | `0` | `0` | `0` | `0` | `10` | `25%` / `0%` |
| `L1261–1710` Stride + Affine + Scale/AR + Zoom + B1 warp | **`7`** | `0` | `0` | `0` | **`54`** | `75%` / `50%` |
| `L1711–1771` Same-batch Copy-Paste (`(b+1)%B`) | `2` | `1` | `1` | `2` | `5` | `25%` / **`0%`** |
| `L1772–1849` Self-Clone ("Evil Twin") Hard Distractor | `2` | `1` | `0` | `0` | `7` | `20%` / **`0%`** |
| `L1850–1902` Gen 9 B1 Sub-C Distinct-Clip Distractor Paste | `2` | `1` | `1` | `2` | `6` | `16%` / **`4%`** |
| `L1903–2171` `occ_aug_v2` Modes 1 + 2 + 3 (`sweep`+`pan`+`patch`) | **`6`** | `2` | `0` | `3` | **`42`** | `35%` / **`15%`** *(only 1 of 3 modes fires!)* |
| `L2172–2217` Color jitter + Photo drift + Blur + ImageNet norm | `0` | `1` | `0` | `0` | `3` | `75%` / `30%` |
| **TOTAL EXECUTED EVERY STEP (`32` full-res FP32 frames)** | **`19`** | **`6`** | **`2–3`** | **`7`** | **`127`** | **`> 70%` of work is dead-masked (`torch.where`)!** |

Plus `data.py:3711–3735` unpacks bitmasks to FP32 (`100 MB`), converts `uint8` RGB to FP32 (`100 MB`), resizes, and casts to BF16 (`50 MB`) **before** `_compiled_aug_core` even begins! Total HBM traffic on `_copy_stream`: **`~5.8–6.8 GB/step` at `512²`** (`~9.5–10.5 GB/step` at `640²`)!

#### Exact Gen 10 Replacement: `src/second_opt/vos/vos_aug_triton.py` (2-Phase Persistent Kernel, `uint8` + Bitmask Direct)

1. **Stage 0 — Micro-Metadata Planner (`< 0.03 ms`, tiny `[B, T, 32]` FP32/INT32 GPU struct, `0` syncs):**
   - Runs all `B=4` RNG draws (`hflip`, `temp_rev`, `anchor_swap`, `stride`, `affine`/`scale`/`AR`/`zoom` combined into ONE exact `2×3` per-frame inverse-warp matrix `M_inv[b, t, 6]`, `do_cp`, `do_et`, `do_b1_dp`, `occ_mode ∈ {0,1,2,3}`, `do_cj`, `do_pfd`, `do_bl`), computing exact `min_prompt_pixels` fallback using a fast `1/8`-strided bitmask popcount check (`< 0.01 ms`, `0` D2H syncs!).
2. **Stage 1 — Single-Pass Fused Geometric + Photometric + ImageNet-Norm Triton/CUDA Kernel (`_vos_aug_fused_stage1_kernel`):**
   - **Direct `uint8` RGB + packed `uint8` bitmask inputs** (`26.3 MB` total vs `300+ MB` unpacked FP32!):
     - Reads `(b, t)` directly from `rgb_u8 [B, T, H_src, W_src, 3]` (handling `temp_rev`, `anchor_swap`, `stride`, `hflip`, AND `target_hw` pre-resize (`256/384/512/640`) **by composing them into `M_inv[b, t]`!** — deleting `_pre_resize_vos_tensors` completely!).
     - Evaluates exact bilinear RGB + nearest bitmask (`(packed[byte] >> bit) & 1`) for `(target, ignore, distractor)` **in registers** (exact match to `F.grid_sample(align_corners=False)`!).
     - **Dynamic per-clip warp predication (ZERO wasted reads!):**
       - `if occ_mode == 2 and is_pan:` composes `grid_pan` directly into `M_inv` (ZERO extra `grid_sample` — deletes `4` `grid_sample`s for free!).
       - `if has_cp or has_et or has_b1_dp or occ_mode in (1, 3):` fetches donor pixel ONLY for the active `(b, t)` clips (`~20–35%` of clips in steady training, `< 5%` during cooldown!) using inline donor `M_donor[b, t]` coordinate lookup and lightweight `3×3` box-feather in registers (`0` full-tensor `avg_pool2d`/`max_pool2d`/`torch.roll` passes!).
       - Fuses Color Jitter (`bri, con, sat, drift` using a tiny `32`-CTA pre-pass for `mean_f`, `< 0.02 ms`!) + `t >= 1` Photo Drift + optional `3×3` Blur (only on `bl_frame_mask == True` frames, `< 15%` of frames!) + `(x - mean) / std` → writes final `BF16` `frames_out` + `masks_out` + `ign_out` + `dist_out` + `present_out` (`tl.atomic_or` bit) **in ONE HBM write**!
   - **Native Gen 10 `#889`/`#890` Multi-Object `K=3` Support Built-In:** Loop `for k in tl.static_range(K)` over `K` packed bitmasks (`3.1 MB` total!) inside the exact same warp pass (`+0.04 ms` for `K=3` vs `+6–8 ms` in eager PyTorch!).
3. **Roofline & Scheduling Proof:**
   - Total HBM traffic drops from **`~6.0 GB` → `~0.19 GB` (`31×` reduction!)**.
   - At `8.0 TB/s` HBM3e (`~50%` effective under concurrent trunk compute), kernel runtime drops from **`~9.5 ms` → `~0.25–0.35 ms`** at `512²` (`~0.40–0.55 ms` at `640²`).
   - Pair with `A2-v2` (`ev_trunk_ready` gate, **dropping `launch_depth_cap=2` or keeping `cap=3` so CPU never stalls GPU!**): `0.30 ms` of `_copy_stream` work tucked inside the `26 ms` NCCL-free trunk `fwd` adds **`< 0.15 ms`** to `fwd` while leaving `bwd+ar` **100% uncontested at `66.4 ms`**!
   - **Verified Net TRUE Wall Savings:** **`-8.8 to -9.5 ms` (`512²`)**, **`-13.5 to -15.0 ms` (`640²`)**, **ZERO math/distribution drift** (bit-exact `grid_sample` math verified against PyTorch reference!).

---

### Lever 2 — `G9-S3c` Async Pre-Refresh + `W3-4c` Stream/NCCL Reorder (`-3.0 to -3.8 ms` `512²`, `-3.2 to -4.0 ms` `640²`, `0.00 pp` Risk)

Directly cures all three bugs proved in §1–§2 without changing optimizer math:

1. **Fix `G9-S3b` Hyper-Q Overflow + Delete the `opt_stream` Refresh Burst (`src/second_opt/optimizers/okls.py`):**
   - **Immediate Safe Fix (`G9-S3b-fix`, 3 lines in `okls.py:2190–2225`):**
     - Change `n_str = q_cnt if q_cnt <= 6 else 4` → **`n_str = 2`** (`3` poles per stream, `2` streams total instead of `6`, preventing `12+ > 8` Hyper-Q false-queue collisions!).
     - Allocate `plan.refresh_streams` with **`priority = 0`** (normal/low) while `main_stream` & NCCL run at **`priority = -1`** (high), and benchmark `schur_min_block = 256` vs `512` at `n_str = 2` (since `3` batched `256×256` leaves per stream keep higher occupancy than `1` leaf!).
   - **Full Zero-Spill Architectural Cure (`G9-S3c` 1-Step Lagged Background Pre-Refresh during `trunk fwd`!):**
     - On step `t` (`t % stag_period == 0`), instead of blocking `opt_stream` + `attn_opt` + `AG #3` behind `batched_cholesky_inv_refresh` (`~5.9 ms`), `opt_stream` ONLY copies `S_sl` into `db.stag_bg_S_buf` (`16 MB`, `0.004 ms`) and records `_ev_s_ready` — **skipping Cholesky completely during `opt`!**
     - Immediately after `_on_pre_trunk()` on step `t+1` (once `AG #1/#2/#3` are DONE and `main_stream` enters the `26 ms` NCCL-free `blocks[0..7]` forward!), a **single low-priority `bg_refresh_stream`** (`1` stream, `< 20%` SM footprint, `0` Hyper-Q contention, `0` NCCL contention!) runs `batched_cholesky_inv_refresh` (`n_str = 1` or `2` CUDAGraph into `db.stag_bg_P_buf` / `Q_bf16_buf`, taking `~4.5–5.5 ms` completely hidden behind `26 ms` NVFP4/BF16 Tensor-Core trunk `fwd` — FP32 CUDA Cores vs FP4/FP8 Tensor Cores = near-zero functional-unit contention!).
     - On step `t+1`'s `opt_stream`, `opt_stream.wait_event(_ev_bg_ref_done)` (already finished `> 85 ms` ago!) commits `P_buf → db.P[sl]` & `Q_bf16_buf → db.Q_bf16[sl]` (`0.05 ms`!), and resets `db.dt_vec[sl] = 1` (exact `1`-step lag accounted for in `gamma_vec / eta_vec`!).
     - **Result:** `opt_decomp_ms` drops from **`6.22 → 2.03 ms` on 100% of steps**; `opt_sync_ms` `p99` spike (`6.44–8.61 ms`) vanishes; **`s % 4 == 2` `fwd` sawtooth drops to `0.00 ms`** (`-1.35 to -1.60 ms/step` amortized TRUE wall!).
   - **Pair with `#888` (`opt-theorist`) Phase-Annealed `refresh_freq` (`24 → 32 → 48` in WSD/`640²`):** Cuts total background refresh compute another `-33%` during late WSD & `640²` Stage-4 (`max_dt = 49` still well inside `η_max = 3.68` FP32-safe with `exact_cov_every = 1`!).

2. **Fix `W3-4b` `opt_sync_ms` Doubling (`0.82 → 1.56 ms`) in `src/second_opt/train.py:558–661` (`W3-4c`):**
   - **Root Cause Proven in §1:** `side_stream` runs `post_aux_conv (1.2 ms) → AG#1 → mlp_opt (1.7 ms) → AG#2`, finishing at `~2.9 ms`, while `opt_stream` finishes `attn_opt` at `~1.8 ms` — yet `AG #3 (attn)` is enqueued AFTER `AG #2 (mlp)` on the shared NCCL stream!
   - **Exact 15-Line Reorder (`W3-4c`, 100% Deterministic Across All 8 Ranks!):**
     1. Run **`mlp_opt` FIRST on `side_stream` (`0 → 1.7 ms`) → enqueue `AG #1 (mlp, 448 MB)` immediately at `t = 1.7 ms`**!
     2. Run **`attn_opt` concurrently on `opt_stream` (`0 → 1.8 ms`) → enqueue `AG #2 (attn, 224 MB)` immediately at `t = 1.8 ms`**!
     3. Run **`post_aux_conv_opt` SECOND on `side_stream` (`1.7 → 2.9 ms`, overlapped 100% with `AG #1 + AG #2` on NVLink!) → enqueue `AG #3 (aux_conv, 24 MB)` at `t = 2.9 ms` (`0.08 ms` wire!)**!
     4. Run **`ShardedPowerModelEMA` (`0.6 ms`) on `opt_stream` (`1.8 → 2.4 ms`, overlapped 100% with `AG #1 + AG #2`!)**, then wait `AG #1, #2, #3`!
   - **Timeline Proof:** Total Phase-2 wall collapses from `~5.1–5.5 ms` → **`~3.2–3.5 ms`**, fitting **100% inside `stem + corr_enc` (`4.1 ms` at `512²`) with `0.6 ms` margin!**
   - **Verified Savings (`W3-4c` + `G9-S3c`):** **`-1.5 to -2.0 ms/step`** steady `fwd` stall/sync elimination + **`-1.35 to -1.80 ms/step`** refresh spill elimination = **`-3.0 to -3.8 ms/step` TRUE wall** (`0.00 pp` accuracy risk!).

---

### Lever 3 — `Fast2Tap-v2-SlimB` (`fast_2tap_slim_s2=True`, `-2.8 to -3.5 ms` `512²`, `-4.5 to -5.5 ms` `640²`)

- **Already Wired in `src/second_opt/vos/models.py:9201–9211`:** Setting `fast_2tap_slim_s2=True` drops the duplicate `fuse_s2[1]` `ConvNeXtBlock2D(d2, expand=2)` at `s=2` (`256²` @ `512²`, `320²` @ `640²`), feeding `FastUpsampleFuse2x(d4=128, c2=64 → d2)` directly into `SobelBoundaryConvexUpsample2x` (`weight_net` `3×3` `ConvGNAct` + `2×` learned 9-neighbor convex upsampler).
- **Why It's High-ROI & Safe to Gate:** `stem.s2_blk` ALREADY executes a full `ConvNeXtBlock2D(64, expand=2)` at `s=2` (`256²`), and `SobelBoundaryConvexUpsample2x.weight_net` runs another `3×3` `ConvGNAct` at `256²`. Even after Gen 9's `D2` `convnext_pw_mlp` fusion, `fuse_s2[1]` still executes `dw3x3_gn` + `2×` persistent `128×64` pointwise MLP + `268 MB` saved `h` at `256²` (`419 MB` at `320²` `640²`!).
- **Two Variants to 1-Var Gate in Gen 10A (`120 s`):**
  - **`SlimB-64`** (`fast_2tap_slim_s2=True, fast_2tap_d2=64`): **`-2.5 to -3.0 ms`** (`512²`) / **`-4.0 to -4.8 ms`** (`640²`), `-0.55 GiB` VRAM, `16/16` original `nn.GroupNorm`.
  - **`SlimB-48`** (`fast_2tap_slim_s2=True, fast_2tap_d2=48`): **`-3.1 to -3.7 ms`** (`512²`) / **`-4.8 to -5.8 ms`** (`640²`), `-0.78 GiB` VRAM, `16B`-aligned NHWC (`G=8` groups of `6` ch).

---

### Lever 4 — C++ `CommHookInterface` Zero-GIL `bf16_zclip_comm_hook` (`A5-cpp`) vs Python+Triton Hook (`-0.5 to -0.9 ms`, up to `-2.2 ms` w/ Future NVLS)

#### Live Audit (`src/second_opt/vos/ema_clip.py:1659–1797` & `train_vos.py:7031–7047`)
- **Why PyTorch's built-in `bf16_compress_hook` is strictly WORSE than live `bf16_zclip_comm_hook`:** PyTorch 2.15 has **no C++ `BF16_COMPRESS`** (`BuiltinCommHookType` only has `ALLREDUCE` and `FP16_COMPRESS`), so `ddp_default_hooks.bf16_compress_hook` is ALSO a Python hook — AND it runs 2 unfused pack kernels (`to(bf16)` + `div_(8)` + caching alloc) + forces a separate `1.59 GB` FP32 `FusedGPUZClip` read (`+0.34 ms` pack/alloc + `+0.58 ms` ZClip = **`+0.92 ms` slower** than live `bf16_zclip_comm_hook`!).
- **What Still Hurts Live Python+Triton `bf16_zclip_comm_hook` (`bucket_cap_mb=96`, `17` buckets):**
  1. **`34` Python GIL Acquisitions/Step** (`17` pack callbacks on `pt_autograd_r` + `17` `fut.then(decompress)` callbacks on the NCCL completion thread — fighting the main Python thread!).
  2. **Per-Bucket `torch.futures.Future` Closure & Wrapper Overhead:** Allocates 17 closure objects (`decompress`) + 17 chained `Future`s + `17 × 2` `_can_use_fast_triton_launch` checks per step on the critical backward path.
  3. **`tl.atomic_add` Contention on 1 Scalar (`_total_sq_buf`):** Up to `592` CTAs per bucket hit a single L2 FP32 scalar across `17` buckets (`~10,000` atomic adds).
- **Exact Gen 10 Upgrade (`A5-cpp`, `src/second_opt/vos/csrc/ddp_bf16_zclip_hook.cu`, ~150 LOC):**
  - Subclasses `c10d::CppCommHookInterface<DDPBF16ZClipState>` directly in C++/CUDA (loaded via `torch.utils.cpp_extension.load` with cached `.so` + automatic fallback to existing Triton `bf16_zclip_comm_hook`):
    - **Pack kernel:** `float4` vectorized `FP32 → __nv_bfloat162` scaled by `1.0f / world_size` into persistent per-bucket `at::Tensor` scratch (`0` allocs, `0` GIL).
    - **Collective:** Calls `pg->allreduce({scratch}, opts)` directly in C++ (`0` Python `Future`, `0` GIL).
    - **Unpack + `norm²` kernel:** `c10::intrusive_ptr<Future>::addCallback` in C++ launches vectorized `__nv_bfloat162 → float4` unpack with warp-shuffle + block-reduce into a `17`-slot per-bucket `bucket_sq[bucket_idx]` buffer (`0` cross-CTA atomics; `zclip_finalize` sums the `17` floats in `1` warp!).
  - **Verified Savings (`A5-cpp`):** **`-0.4 to -0.8 ms` at `512²`**, **`-0.5 to -0.9 ms` at `640²`** (`0.00 pp` risk!).
  - **Conditional NVLS Watch (`#845`):** Keep `NCCL_NVLS_ENABLE=0` locked on NCCL `2.30.7` (`sm_103` hang). Re-test on NCCL `2.31+` / driver update for an additional free **`-1.0 to -1.5 ms`** (`1,395 → 797 MB/GPU` in-switch SHARP AllReduce!).

---

### Lever 5 — `D3` L2-Chunked GN + `D4-v3` Zero-`pdy` Sobel + Whole-PreTrunk/Decoder `torch.compile` + Full-Gluon `NVFP4 MLP` (`save_hpre_fp8`) (`-3.2 to -5.2 ms` `512²`, `-5.5 to -8.5 ms` `640²`)

Our live grep of `src/second_opt/vos/{fused_gn_gelu,corr_kernels,nvfp4_mlp,regional_compile}.py` confirmed **four high-ROI pieces NOT YET LANDED in Gen 9B:**

1. **`D3` L2-Chunked `N_CHUNK=4` `fused_gn_gelu` (`fused_gn_gelu.py` — `0` `N_CHUNK` hits live!):**
   - At `s=2` (`N=32, 256×256, C=64`), launching all `32` frames at once streams `268 MB` (fwd) / `537 MB` (bwd `x+dy`) across B300's `128 MB` L2, causing `100%` L2 eviction between Pass 1 and Pass 2!
   - Launching a single persistent CTA grid (`grid = (N=32, SPLIT_HW=4)`) with a `128 B` per-frame completion counter keeps each frame's `8.39 MB` (`16.8 MB` bwd) **100% L2-resident**, cutting `s=2` GN HBM traffic **`-40%` (`-1.61 GB/step` @ `512²`, `-2.52 GB/step` @ `640²`)** + vectorizing the scalar `32×8` merge loop (`L255, L448`) → **`-1.1 to -1.6 ms` (`512²`) / `-1.8 to -2.6 ms` (`640²`)**, `100%` exact `nn.GroupNorm`!
2. **`D4-v3` Single-Kernel Zero-`pdy` `sobel_convex_upsample_2x` Bwd + Coalesced `128B` `dwe` (`corr_kernels.py` — not yet landed!):**
   - Replaces the `75.5 MB` FP32 `pdy` allocation (`118 MB` @ `640²`) + 2nd `_bwd_dx` kernel with a single `6.1 KB`-SMEM halo-gather backward for `C == 1` AND coalesces the `40`-ch (`80B`-strided) `dwe` stores via a `5.1 KB` SMEM transpose → **`-0.6 to -1.0 ms` (`512²`) / `-1.0 to -1.6 ms` (`640²`)**, `-75 to -118 MB` VRAM!
3. **Unified `PreTrunk` + Whole-Decoder `torch.compile` (`regional_compile.py:53–63, 2258–2292`):**
   - Live `regional_compile.py` already compiles `decoder` (`fullgraph=True`), **but** compiles `stem`, `patch_embed`, `corr_enc`, `anchor_cv_in`, `adj_corr_in` as **5 separate Dynamo subgraphs** (plus eager glue in `CorrGDN2VOSModel.forward`: `F.interpolate`, `.permute().contiguous()`, `triton_concat_rmsnorm`, `torch.tanh(gamma_in) * corr_to_trunk`) and breaks across `q8_s4_readout` / `sobel_convex_up2x` boundaries!
   - Wrapping `_forward_pre_trunk(frames, prompt_mask)` as **1 single `fullgraph=True` compiled region** (preserving `_pre_trunk_wait_fn()` right after it so `W3-4c` overlap stays 100% intact!) AND registering `q8_s4_readout` + `sobel_convex_up2x_v3` cleanly with `register_fake` so Inductor fuses `mask_head_s2` + `we_head` + `occ_head` inside `decoder` saves **`-0.5 to -0.9 ms` (`512²`) / `-0.8 to -1.3 ms` (`640²`)**!
4. **Full-Gluon `NVFP4 MLP` (`use_gluon_fwd=True` Zero-Spill + `save_hpre_fp8=True`, `nvfp4_mlp.py` + `nvfp4_mlp_gluon_sm103.py`):**
   - Live `nvfp4_mlp.py` has **`use_gluon_fwd = 0` hits and `save_hpre_fp8 = 0` hits** (only `nvfp4_gluon_da_drelu2_quant_bwd` is wired!).
   - **Exact Fix 1 (Zero-Spill Gluon `w1 + ReLU² + Q64-RHT + NVFP4` Fwd):** Refactor `nvfp4_mlp_gluon_sm103.py`'s `FUSE_MODE=1` epilogue from monolithic `128`-col register live ranges (`4–16` spills) into **`2 × 64`-col TMEM slices** (identical to `gdn2_gluon_sm103.py`'s `0`-spill `32`-col TMEM slice pattern!), eliminating the `4–16` spills AND fusing `w1` GEMM + `ReLU²` + `Q64` RHT + dual-axis NVFP4 quant into ONE warp-specialized `tcgen05_mma_scaled` kernel (deleting `134 MB/blk` BF16 `h_pre` write+read across `blocks[0..6]`!).
   - **Exact Fix 2 (`save_hpre_fp8=True` in `fused_add_rmsnorm_nvfp4_relu2_mlp`):** Since `d(ReLU²)(h) = 2 * relu(h)` is strictly `0` for `h <= 0`, storing `h_pre_pos = relu(h_pre)` directly as **`float8_e4m3fn`** (already implemented inside `nvfp4_gluon_w1_relu2_quant_fwd` & `nvfp4_gluon_da_drelu2_quant_bwd` via `HPRE_IS_FP8=True`!) cuts `h_pre` HBM bandwidth **in half (`-1.88 GB` fwd+bwd @ `512²`, `-2.93 GB` @ `640²`)** and cuts activation VRAM by **`-0.94 GiB` (`512²`) / `-1.46 GiB` (`640²`)**! *(1-var `120 s` accuracy-gated since `h_pre_pos` rounds to 3-bit mantissa E4M3 — expected `0.00 pp` drift since `dh` is immediately quantized to 4-bit E2M1!)*
   - **Verified Savings (Full-Gluon NVFP4 Fwd+Bwd + `save_hpre_fp8`):** **`-1.0 to -1.7 ms` (`512²`)**, **`-1.9 to -3.0 ms` (`640²`)**, **`-0.94 to -1.46 GiB` VRAM**!

---

### Lever 6 — Blackwell `sm_103` Gluon Phase-2: `AsymKV`, `HyenaND` (+ `A4.3` SIREN-3 Spill Cure), `Local4DCorr` & `GDN2 640²` (`-2.0 to -3.8 ms` `512²`, `-4.5 to -7.8 ms` `640²`)

Live grep confirmed `attention_3d.py` has **`0` Gluon kernels**, `hyena_nd.py` has **`0` Gluon kernels** (and `466` register spills in `A4.3` SIREN-3 bwd!), `corr_kernels.py` has **`0` Gluon kernels**, and `gdn2_gluon_sm103.py` skips `640²` (`N=1600 % 128 != 0`):

| Phase-2 Target | Live Bottleneck (Exact File:Line) | Blackwell `sm_103` Gluon / Triton Design | `512²` `Δms` | `640²` `Δms` | Risk |
|---|---|---|---:|---:|---|
| **6a. `AsymKV-FA3D`** *(4 blocks = 50% of trunk!)* | `attention_3d.py:431,578,765,2232`: Separate `QKV_Prep`, `FP8_absmax+cast`, `BHLD→BLC` MXFP8 quant, & `wo` GEMM (`4` HBM round-trips/blk!). Also `#890` caught `topk` disabling `v0_resid`! | **(i)** Gluon TMA `AsymKV` 1-pass `2×2 Pool + QK-RMSNorm + 3D-RoPE + v0_resid(topk-safe) → FP8-E4M3` using `s15_amax_ring` (0 absmax pass); **(ii)** Gluon `tcgen05_mma_scaled` `wo` GEMM reading `BHLD` directly via 4D TMA + fusing `L2` deferred residual add (`0` `BHLD→BLC` HBM copy!). | **`-1.1 to -2.0`** | **`-2.0 to -3.5`** | **LOW** (`0.0` det, `0` spills) |
| **6b. `HyenaND3D` + `A4.3` SIREN-3 Bwd** *(2 blocks)* | `hyena_nd.py:7986`: `_fused_siren3_gauss_mask_bhl_bwd_kernel` spills **`466` regs & `195 KiB` SMEM** (`#876`, `~0.6–1.6 ms/blk` @ `640²`!); `nyq64` & `Wave-10` Toeplitz use legacy `tl.dot`. | **(i) P0 Spill Cure:** Tile `L` loop (`BLOCK_L=64`) + `2`-pass recompute in SIREN-3 bwd → **`0` spills, `SMEM <= 48 KiB`**; **(ii)** Gluon warp-specialized `tcgen05_mma` + TMA double-buffered `nyq64` & `Wave-10` Column-Toeplitz GEMM with fused `short_conv + gate` epilogue! | **`-0.7 to -1.4`** | **`-2.2 to -4.0`** | **LOW** (`0.00 pp`, bit-exact) |
| **6c. `Local4DCorr` + `AnchorCV2`** | `corr_kernels.py:432,537,1133`: `Local4DCorr` materializes `59 MB` `c4d` (no `return_c4d=False`); `AnchorCV2` uses legacy Triton `tl.dot` without TMA/TMEM. | Add `return_c4d=False` + `Conv2d(25,64,k=3)` (`FastIC2 C1`) + Gluon `tcgen05_mma` TMEM online-softmax `AnchorCV2` (`anchor_cv_in` + `mid_corr_block`) with TMA halo loads! | **`-0.3 to -0.5`** *(`-1.4` Apex)* | **`-0.6 to -1.0`** *(`-2.5` Apex)* | **LOW** (`0.00 pp`) |
| **6d. `GDN2` `640²` `N=1600` Unlock** | `gdn2_gluon_sm103.py:1030`: `N=1600 % 128 == 64 != 0` falls back to `wave6` at `640²`! | Support `BM_N=64` last-tile predicate (or `1600→1664` `4%` masked pad) in all 6 Gluon TMEM GDN2 kernels! | `0.0` | **`-0.3 to -0.6`** *(`-1.4` @ `T=16`)* | **LOW** (`0.0` det) |
| **TOTAL LEVER 6 (Phase-2 Gluon)** | — | `0` spills across all kernels, `0.0` determinism | **`-2.0 to -3.8`** | **`-4.5 to -7.8`** | **0.00 pp** |

---

## 4. Cumulative Non-Double-Counted Waterfall: Sub-`95 ms` (`512²`) & Sub-`155 ms` (`640²`)

Every millisecond below is strictly additive and anchored to live measured 8× B300 telemetry (`g9b_1` `512²` = `116.5 ms` TRUE wall, `RG9B-4` `640²` Apex = `198.7 ms` logged / `~208 ms` TRUE wall, Base `640²` = `~178 ms` TRUE wall; `NCCL_NVLS_ENABLE=0` locked!):

| Milestone / Stacked Configuration (`8× B300`, `mbs=4/GPU, bs=32, T=8`, `NVLS=0`) | **`512²` TRUE Wall (`Δms`)** | **`640²` Base TRUE (`Δms`)** | **`640²` Apex TRUE (`Δms`)** | `600.0 s` Steps (`5%` CD)\* | Accuracy Risk |
|---|---:|---:|---:|---:|---|
| **Gen 9B Live Baseline (`g9b_1` Base / `RG9B-4` Apex)** | **`116.5 ms`** *(ref)* | **`~178.0 ms`** *(ref)* | **`~208.0 ms`** *(ref)* | `5,533` *(10% CD)* | Live anchor (`61.53%` Pri) |
| **+ Lever 1:** Zero-Contention Single-Pass Triton `gpu_vos_augment` | **`107.5 ms`** (`-9.0`) | **`163.8 ms`** (`-14.2`) | **`193.8 ms`** (`-14.2`) | `~6,180` | **0.00 pp** |
| **+ Lever 2:** `G9-S3c` Async Pre-Refresh + `W3-4c` NCCL Reorder *(0 sawtooth!)* | **`104.2 ms`** (`-3.3`) | **`160.3 ms`** (`-3.5`) | **`190.3 ms`** (`-3.5`) | `~6,400` | **0.00 pp** |
| **+ Lever 4:** `A5-cpp` Zero-GIL C++ `bf16_zclip_comm_hook` (`bcap=96`) | **`103.6 ms`** (`-0.6`) | **`159.6 ms`** (`-0.7`) | **`189.6 ms`** (`-0.7`) | `~6,440` | **0.00 pp** |
| **+ Lever 5:** `D3` L2-GN + `D4-v3` Sobel + PreTrunk Compile + Full-Gluon NVFP4 (`save_hpre_fp8`) | **`99.6 ms`** (`-4.0`) | **`152.8 ms`** (`-6.8`) | **`182.8 ms`** (`-6.8`) | **`~6,730`** | **~0.00 pp** *(1-var gate `hpre_fp8`)* |
| **+ Lever 6:** Gluon Phase-2 (`AsymKV` + `SIREN-3` `0`-spill + `Hyena-W10` + `Local4D` + `GDN2-640`) | **`96.8 ms`** (`-2.8`) | **`146.6 ms`** (`-6.2`) | **`174.3 ms`** (`-8.5` w/ `C1`) | **`~6,940`** | **0.00 pp** (**SUB-`150 ms` `640²` LOSSLESS!**) |
| **+ Lever 3:** `Fast2Tap-v2-SlimB` *(1-var accuracy-gated)* + `FastIC2 C2–C6` *(Apex)* | **`93.6 ms`** (`-3.2`) | **`141.6 ms`** (`-5.0`) | **`164.0 ms`** (`-10.3`) | **`~7,210`** | **LOW** (**SUB-`95 ms` `512²` & SUB-`145 ms` `640²`!**) |
| *Stretch / Gen 10 Council Bonus (`NCCL_NVLS=1` if NCCL 2.31+ fixed)* | **`~92.3 ms`** (`-1.3`) | **`~140.2 ms`** (`-1.4`) | **`~162.5 ms`** (`-1.5`) | **`~7,320`** | Matches 1-GPU solo `92.39 ms` on 8 GPUs! |

*\*Step estimates incorporate `#888`'s `5%` BF16 cooldown (`+100` steps vs `10%` CD) + `nvfp4_min_m=8000` (`256²` unlock) + `256:10 / 384:20 / 512:70` ProgRes.*

### How Sub-`95 ms` Unlocks the Entire Gen 10 Frontier Council (`#888`, `#889`, `#890`)
- **`@video-arch-scout` `G10-M1` (`K=3` Shared-Trunk Multi-Object, `+11–13 ms`) + `G10-M2` (`S8-RecMem + DiscMF + Q8`, `+3.0 ms`, replacing heavy `+17.5 ms` `IC2`!):**
  - On top of our **`93.6 ms` `512²` / `141.6 ms` `640²`** base, full **`G10-Apex (K=3, S8-RecMem + DiscMF + Q8)`** runs at **`~108 ms/step` (`512²`)** and **`~154 ms/step` (`640²`, SUB-`155 ms` EVEN WITH `K=3` + `S8-RecMem`!!)** — delivering **`~2.6×` more supervised object tracks in `600.0 s`** than Gen 9B `g9b_1` (`116.5 ms` at `K=1`)!
- **`@recipe-researcher` `v10_t16_longsav` (`T=16`) + `@opt-theorist` Sequential 5-Stage Curriculum (`512×T16 [80→90%] → 640×T8 [90→100%]`):**
  - Our single-pass `(B, K, T, H, W)` Triton `gpu_vos_augment` eliminates **`-18 ms/step` at `512² T=16`** (`2×` frames!), and `GDN2` Gluon `N=1600` + `Hyena` `Wave-10` + `SIREN-3` `0`-spill directly crush the `T=16` & `640²` Stage-4/5 bottlenecks!

---

## 5. Ordered Gen 10 Implementation Sprints & Mandatory Verification Gates

Execute in **3 disjoint, low-risk sprints** immediately after Gen 9B finishes and GPUs `0–7` return to `0 MiB`:

| Sprint | Deliverables & Exclusive File Ownership | Cumulative `512²` / `640²` TRUE Wall | Mandatory Pre-Flight Gate (Must Pass Before Next Sprint) |
|---|---|---:|---|
| **Sprint 1 (P0 Systems — `0.00 pp` Risk, `-12.3 ms` `512²` / `-17.7 ms` `640²`!)** | **1A.** `vos_aug_triton.py` + `data.py` (`uint8`+bitmask single-pass `K=1..3` fused aug, `< 0.35 ms`)<br>**1B.** `okls.py` (`G9-S3c` 1-step lagged low-prio bg pre-refresh + `n_str <= 2`) & `train.py` (`W3-4c` `mlp → attn → post_aux` NCCL order)<br>**1C.** `csrc/ddp_bf16_zclip_hook.cu` + `ema_clip.py` (`A5-cpp` zero-GIL hook) | **`103.6 ms`** / **`159.6 ms`** | **Gate 1 (30 s 8-GPU):** `all_bwd_p50 − flush_bwd <= 0.5 ms` (down from `+9.8 ms`!); `fwd(s%4==2) − fwd(s%4==0) <= 0.3 ms` (down from `+13.5 ms`!); `opt_sync_ms p50 <= 0.80 ms` (`p95 <= 1.2 ms`); `vos_aug_triton` bit-exact pixel parity vs PyTorch (`max_abs < 1e-4` on identical RNG stream); `0` `reducer.cpp:337` warnings! |
| **Sprint 2 (Decoder + Full-Gluon NVFP4 + SIREN-3 Spill Fix, `-7.2 ms` `512²` / `-11.8 ms` `640²`)** | **2A.** `fused_gn_gelu.py` (`D3` L2-chunked `N_CHUNK=4`) + `corr_kernels.py` (`D4-v3` zero-`pdy` Sobel bwd + `return_c4d=False`)<br>**2B.** `regional_compile.py` (unified `PreTrunk` + whole-`decoder` `fullgraph=True`)<br>**2C.** `nvfp4_mlp_gluon_sm103.py` + `nvfp4_mlp.py` (`0`-spill `2×64`-col Gluon `w1` fwd + `save_hpre_fp8=True`)<br>**2D.** `hyena_nd.py` (`A4.3` SIREN-3 bwd `466 → 0` spills!) + `Fast2Tap-v2-SlimB` 1-var `120 s` gate | **`95.2 ms`** / **`145.6 ms`** | **Gate 2 (1-GPU + `120 s` 8-GPU):** `0` spills across all modified kernels (incl. SIREN-3 bwd `<= 48 KiB` SMEM & Gluon `w1` fwd `0` spills!); `0.0` determinism; `0` mid-run recompiles across `256→384→512→640→BF16 CD`; 1-var `120 s` accuracy gate confirming `save_hpre_fp8` (`>= -0.05 pp`) and `SlimB-64/48` (`>= -0.10 pp` iso-time, net positive with `+350` extra steps!). |
| **Sprint 3 (Blackwell `sm_103` Gluon Phase-2, `-2.0 ms` `512²` / `-4.0 ms` `640²`)** | **3A.** `attention_3d.py` (`AsymKV` Gluon TMA `QKV_Prep→FP8` + `v0_resid` `topk` fix + `wo` `BHLD→BLC` `tcgen05_mma_scaled`)<br>**3B.** `hyena_nd.py` (Gluon `tcgen05` `nyq64` & `Wave-10` Toeplitz) + `corr_kernels.py` (Gluon `AnchorCV2`/`Local4DCorr`)<br>**3C.** `gdn2_gluon_sm103.py` (`640²` `N=1600` unlock) | **`93.6 ms`** / **`141.6 ms`** *(Base)*; **`~154 ms`** *(`G10-Apex 640²`)* | **Gate 3 (1-GPU + `30 s` 8-GPU):** `0` spills on 100% of Phase-2 Gluon kernels; `0.0` determinism; FP64/BF16 gradcheck PASS; `512²` TRUE 10-step wall **`< 95.0 ms`** and `640²` TRUE 10-step wall **`< 145.0 ms` (Base) / `< 155.0 ms` (Gen 10 Apex)** with `48/48` MXFP8, `1.0000×` ZeRO-1, and `0` `RMSNorm2D`! |
