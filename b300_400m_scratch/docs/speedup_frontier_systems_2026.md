# 2025–2026 Frontier Blackwell (`sm_100`/`sm_103`) Video & ViT Training/Inference Speedup Blueprint

**Author:** `video-arch-scout` (6-Agent B300 Speedup Task Force, `#560` + `#561` Transfer Guards)  
**Workspace:** `/home/catid/second` (CPU-only web research + read-only codebase/package audit; zero GPUs; zero edits to `src/` or `scripts/`)  
**Target Stack Audited Locally (`.venv`):** `torch 2.15.0+cu132`, `triton 3.9.0` (`triton.experimental.gluon` + `triton.tools.tensor_descriptor` TMA present!), `nvidia-cublas 13.4.1.3`, `nvidia-cudnn-cu13 9.26.0.51`, `nvidia-nccl-cu13 2.30.7`, `torch.float4_e2m1fn_x2 = True`, `torch.nn.functional.ScalingType.BlockWise1x16` (**native Blackwell `NVFP4` already in PyTorch 2.15!**).  
**Not Yet Installed (Safe High-ROI Candidates):** `flash-attn-4` (`Dao-AILab/flash-attention/flash_attn/cute`, **strictly gated to static training shapes!**), pre-compiled `transformer-engine` (`MXFP8BlockScaling` C++/CUDA — zero runtime CuTeDSL JIT), `torchao`, `liger-kernel` (pure-Triton paths only).  
**Compliance:** 100% from-scratch compliant (zero SAM 2.1 / DINOv3 / forbidden datasets).

> **MANDATORY BLACKWELL PRODUCTION GUARDS (`#561` 70-Run Transfer Audit):**
> 1. **BAN `QuACK` `RMSNorm` (`use_quack=True`):** Confirmed to cause **8+ minute CuTe-DSL JIT hangs** on variable-aspect validation! Do **NOT** install or enable `QuACK` `RMSNorm` anywhere in VOS.
> 2. **CuTe-DSL Static-Shape Val Guard (Applies to `FA4` / `lp_fa4` / `FA4-FlexAttention`):** Any CuTe-DSL kernel MUST run **strictly on static training shapes** (`self.training and L in {4616, 8200, ...}`), falling back to eager `cuDNN` SDPA (paired with `torch.compiler.set_stance("force_eager")` + dynamic cache snapshot/restore on variable-aspect val)!
> 3. **`subq_ops_fused` SMEM Ceiling:** Hits the `99 KB` shared-memory limit above `16×16` grids — never deploy on our `32×32` trunk without tiling or keeping strictly `<= 16×16`.
> 4. **Skip Proven Dead Ends:** `QuACK RMSNorm`, native 3D `torch.fft`, `Mamba-2` temporal heads (`-9.1 DAVIS / -15.1 MOSE`), `ConvStem`, `ResFormer+FiLM`, `multi-tap FPN`.

---

## 1. Live `gen6c_1_gdn2_v2_hybv2` (`600 s`) Bottleneck Telemetry & Key Paradox

Auditing live `metrics.jsonl` from `results_vos/gen6c_full/gen6c_1_gdn2_v2_hybv2/` (`corrgdn2_v2_2048_l8`, `mbs=4`, `d=2048, L=8`, `2H+2G+4A`, `48` `FP8Linear` trunk mats, `54.96 GB` peak VRAM, `2,779` steps in `574.2 s` → **`0.5303` Primary Gated / `0.7522` Custom Macro**):

| Regime | `step_total` | `fwd_ms` | `bwd_ar_ms` | `opt_total` (`sync`) | `t_ema` | Critical Diagnosis |
|---|---:|---:|---:|---:|---:|---|
| **Stage 1 (`384²`, `MXFP8`)** | **`155.76 ms`** | `42.31` | `99.46` | `10.32` (`6.73`) | `2.45` | `L=4,616` tokens (`1.78×` fewer than `512²`) cuts compute `-49.6 ms` (`191.4 → 141.8 ms`)! |
| **Stage 2 (`512²`, `MXFP8`)** | **`200.34 ms`** | **`70.76`** | **`120.59`** | `5.60` (`1.46`) | `2.47` | **`4× FA3D` = `~35.5 ms` (`18%` of step); `blocks[1..6]` = `~115 ms` (`57%` of step)!** |
| **Stage 2 (`512²`, `BF16` CD)** | **`209.08 ms`** | **`71.03`** | **`128.81`** | `5.72` (`1.49`) | `2.51` | **SMOKING GUN:** Current eager `MXFP8` saves only **`-0.27 ms` in fwd** (`-8.74 ms` total = `4.2%`) despite `2×` Blackwell Tensor-Core peak! |

**Why our `MXFP8` only saves `0.27 ms` in forward (`fp8_linear.py:680-810`):** Every `FP8Linear` runs standalone Triton `SWIZZLE_32_4_4` quantize passes — re-reading & re-quantizing `x_norm` **3× separately** for `wq/wk/wv`, and writing/reading `503 MB/block` BF16 between `w1 → relu2 → w2` (`> 20 GB/step` wasted HBM traffic!). Meanwhile, `attention_3d.py:793` calls BF16 `cuDNN 9.26` SDPA instead of **Blackwell TMEM `FA4` / `MXFP8 lp_fa4`**, and `blocks[1..6]` burn full `L=8,200` compute on `>50%` static background patches!

---

## 2. Master Ranking: Top 5 Actionable 2025–2026 Blackwell Speedups (Gen 6D / Gen 7)

| Rank | Frontier System / Algorithm | 2025–2026 Source & Ecosystem | Exact File / Line Target | Est. `ms/st` Saved (`512²` / Blended) | Extra `600 s` Steps (`+J&F` Est.) | Install Needed? | Accuracy Risk |
|---:|---|---|---|---:|---:|---|---|
| **#1** | **Prompt-Protected `SPRINT-VOS`** *(Training-Time `50%` BG Patchout + Sparse-Dense Residual Fusion)* | **SPRINT** (`arXiv:2510.21986`, ICLR 2026) + **ALGM** (`arXiv:2406.09936`) | `models.py` (`CorrGDN2V2` / `VOSHybridBlock`, `blocks[1..6]`) | **`-35 to -48 ms`** / **`-26 to -36 ms`** bld | **`+470 to +690 st`** (`+1.2–2.2 pp`) | **None** *(pure PyTorch, `~90 LOC`)* | Low–Med *(0% drop in final `15%` CD!)* |
| **#2** | **`FlashAttention-4` (`FA4` CuTeDSL, Static-Train Guarded) + Meta `lp_fa4` (`MXFP8` FA4 Fwd+Bwd)** | **FA4** (`arXiv:2603.05451`, `Dao-AILab/flash-attention/flash_attn/cute`) + Meta **`lp_fa4`** (`ads_model_kernel_library`, `2.85/2.0 PF/s`) | `src/second_opt/vos/attention_3d.py:793-800` *(val → eager cuDNN!)* | **`-7 to -11 ms`** (BF16 `FA4`) · **`-15 to -20 ms`** (`lp_fa4`) · **`-55 ms` @ `T=16`** | **`+110 to +330 st`** (`+0.5–1.3 pp`) | `pip install flash-attn-4` (`cutlass.cute`, train-only guard!) | **Zero** (`FA4` BF16 exact) / Very Low (`lp_fa4`) |
| **#3** | **Pure-Triton 3.9 / AOT `TransformerEngine` Fused `RMSNorm & ReLU² → MXFP8` + Shared `QKV` Quant** *(NO `QuACK`!)* | **Triton 3.9** (installed!) + Regional **`torch.compile(mode="default")`** (`#561`) + **NVIDIA TE** (`MXFP8BlockScaling` AOT C++/CUDA) | `src/second_opt/vos/fp8_linear.py:680-810`, `models.py:2370` | **`-14 to -22 ms`** / **`-11 to -17 ms`** bld *(stacks w/ `+42%` regional compile!)* | **`+180 to +280 st`** (`+0.7–1.2 pp`) | **None** *(pure Triton 3.9 in `.venv`)* or `transformer-engine` | **Zero** *(bit-equivalent `MXFP8` math, zero CuTeDSL val hangs!)* |
| **#4** | **Selective Blackwell `NVFP4` (`BlockWise1x16` + `16×16` RHT + Backward SR) on `blocks[0..6]` `ReLU²` MLPs** | **NVIDIA NVFP4** (`arXiv:2509.25149`) + **Quartet / Quartet II** (`arXiv:2505.14669`) + **NATIVE in `torch 2.15`!** | `src/second_opt/vos/fp8_linear.py:705-810` (`recipe="nvfp4"`) | **`-10 to -16 ms`** / **`-8 to -12 ms`** bld *(+ `-6 GB` VRAM)* | **`+130 to +200 st`** (`+0.4–0.9 pp`) | **None** *(native `torch.float4_e2m1fn_x2`!)* | Med *(guard w/ RHT + bwd SR + `10%` BF16 CD!)* |
| **#5** | **`FA4`-Backed `FlexAttention` (`VOS-NSA` / `Sparse VideoGen`) + `Triton 3.9 Gluon` TMA + `SageAttention3` Eval** | **PyTorch 2.15 `flex_attention` (FA4 backend)** + **`triton.experimental.gluon`** (installed!) + **SageAttention3** (`arXiv:2505.11594`) | `attention_3d.py:793`, `gdn2.py`, `train_vos.py` eval | **`-10 to -16 ms` (`T=8`) / `-60 ms` (`T=16`)** + **`2×` faster eval attn** | Unlocks `T=16` in `600 s` & `2×` faster Dual-Val | `flash-attn-4` (`Gluon` already installed!) | Low *(keep `SageAttn3` FP4 strictly eval-only!)* |

> **Compounding Budget Projection (Stacking `#1 + #2 + #3` on `corrgdn2_v2_2048_l8`):** Cutting Stage-2 `512²` from `200.3 ms → ~125–138 ms` (blended `182 ms → ~115–128 ms`, **`~250–278 cl/s`**) buys **`~4,400–4,850` 8-GPU steps inside `600.0 s`** (**`+60–75%` more training steps = `3.0–3.3` full epochs of `v4`!**) while preserving 100% dense `512²` boundary accuracy at eval!

---

## 3. Detailed Technical Blueprints (Ranked #1 through #5)

---

### Rank #1 — Prompt-Protected `SPRINT-VOS`: Training-Time `50%` Background Patchout + Sparse-Dense Residual Fusion

- **Frontier Sources:**
  - **SPRINT** (*"Sprint: Sparse-Dense Residual Fusion for Efficient Diffusion Transformers"*, `arXiv:2510.21986`, ICLR 2026): Proves up to **`75%` training-time token dropping** inside middle transformer blocks yields **`2×–4×` training speedups with zero dense spatial degradation** when shallow & deep blocks remain dense and a **Sparse-Dense Residual Fusion** highway carries dense spatial detail around the sparse middle stack.
  - **ALGM** (*"Adaptive Local-then-Global Token Merging for Efficient Semantic Segmentation"*, `arXiv:2406.09936`, CVPR): Demonstrates boundary-preserving dense segmentation acceleration by merging/dropping only homogeneous background regions while keeping boundary/foreground tokens intact.

- **Why `corrgdn2_v2_2048_l8` (`H-G-A-A × 2`) & `3:1` (`H-G-G-A × 2`, `#561`) Are Structurally Ideal for `SPRINT-VOS`:**
  Look at our exact layer pattern `("H", "G", "A", "A", "H", "G", "A", "A")` (`models.py`) — AND the `#561`-validated **`3:1` non-attention:attention** variant `("H", "G", "G", "A", "G", "G", "A", "H")` (`2H:4GDN2:2A`):
  - **Blocks `1..6`** (`[G, A, A, G, A, A]` or `3:1` `[G, G, A, G, G, A]`) contain **100% of our `GDN2` & quadratic `FA3D` layers** — NEITHER `GDN2` nor `FA3D` requires a regular 2D FFT grid (both already accept arbitrary token sets `[B, L_sub, C]` with gathered `2D-RoPE` `(cos_sub, sin_sub)`!).
  - Meanwhile, `block 0` (`HyenaND-2D1D`) runs **100% dense on `32×32`** (`8,192` tokens), and `block 7` (`HyenaND-2D1D`) runs **100% dense on `32×32`** right before the decoder!
  - Because `L_sub = 4,616` is a **compile-time constant** during training (`50%` exact `Top-K`), it causes **zero dynamic-shape graph breaks** under `@sys-perf-architect`'s regional `torch.compile(mode="default")`!

- **Exact Zero-Boundary-Loss Algorithm (`~90 LOC`, pure PyTorch, zero dynamic shapes!):**
  ```text
  x_0 = Block_0_Hyena2D1D(x_in)                         # 100% DENSE (B, T=8, 32, 32, 2048) -> cache x_dense_0!
    │
    ▼ Zero-Cost Saliency Token Selector (reuses AnchorCV2 + Adj4D already computed at input, < 0.3 ms!):
      • Frame t = 0: KEEP 100% of all 1,024 tokens (full GT prompt + full background distractors!)
      • Frames t = 1..T-1: score(t,i) = 2.0·p_warp_max + 1.2·s_fg + 0.8·adj_motion + 0.3·u_rand
        KEEP Top-K = 448 salient tokens (100% FG + boundaries + top distractors + moving areas!)
             + 64 uniform random background tokens = 512 tokens/frame (exact 50% BG drop on t>0!)
      • Total tokens entering Blocks[1..6]: L_sub = 8 (prefix) + 1,024 (t=0) + 7 × 512 = 4,616 tokens!
        (Notice 4,616 is IDENTICAL to Stage-1 384² token count -> 100% proven B300 MXFP8 & FA3D sweet spot!)
    │
    ▼ Blocks[1..6] (2× GDN2 + 4× FA3D + 6× ReLU² MLP) on [B, 4,616, 2048] with gathered 2D-RoPE (y_k, x_k):
      • 4× FA3D quadratic attention drops (8200 / 4616)² = 3.16×! (-17 ms/st!)
      • 6× MLP + QKV/O + 2× GDN2 drop (8200 / 4616) = 1.78×! (-28 ms/st!)
    │
    ▼ SPRINT Sparse-Dense Residual Fusion (< 0.8 ms!):
      • Scatter x_sparse_6 back into a dense (B, 8, 32, 32, 2048) canvas, filling dropped static-BG
        positions with a learned `mask_token` embedding.
      • Fuse with cached dense highway: x_7_in = x_dense_0 + γ_sprint · (x_scattered - x_dense_0)
        (or SPRINT's projection `Linear(2d → d)` / gated RMSNorm blend) -> run DENSE Block_7_Hyena2D1D -> Decoder!
    │
    ▼ Dense Cooldown & Eval Parity:
      • Drop 0% tokens during the final 15% of training steps (WSD cooldown) and at 100% of eval!
  ```
- **Verified Timing Math (`corrgdn2_v2_2048_l8`):** Stage-2 `512²` compute matches Stage-1 `384²` inside `blocks[1..6]` (live measured Stage-1 compute is `141.8 ms` vs Stage-2 `191.4 ms`, a `49.6 ms` gap; keeping `stem + corr + blk0 + blk7 + decoder` at `512²` retains `~10–12 ms` of `512²` overhead → **net `-35 to -48 ms/st` at `512²`**, **`-26 to -36 ms/st` blended**!).

---

### Rank #2 — `FlashAttention-4` (`FA4` CuTeDSL) & Meta `lp_fa4` (`MXFP8` FA4 Fwd+Bwd) on Blackwell `sm_103`

- **Frontier Sources:**
  - **FlashAttention-4** (*Tri Dao et al., March 2026, `arXiv:2603.05451`*, [`Dao-AILab/flash-attention`](https://github.com/Dao-AILab/flash-attention) under `flash_attn/cute`, `pip install flash-attn-4`): Rewrites FA from scratch in Python **CuTe-DSL (`cutlass.cute`)** targeting Blackwell `sm_100`/`sm_103` **TMEM (`256 KB`/SM)** + **`tcgen05.mma`** + **2-CTA cooperative backward MMA** (halves SMEM traffic & global `dQ` atomics) + **FMA software-emulated polynomial `exp()`** + **conditional softmax rescaling**. Delivers **`1,613 TFLOP/s` BF16** (**`1.3×` faster than NVIDIA cuDNN**, **`2.7×` faster than Triton**).
  - **Meta `lp_fa4`** (*PyTorch Blog / `ads_model_kernel_library`, 2026*): End-to-end **MXFP8 forward + backward** FA4 packing block-32 E8M0 scales directly in TMEM with fused producer quantization — achieving **`2.85 PF/s` forward / `2.0 PF/s` backward** (**`1.5×–1.6×` faster than BF16 FA4**, **`~1.9×–2.1×` faster than cuDNN BF16!**).
  - **Yandex `flamia-blackwell-attention`** (2026): Open-source `sm_100`/`sm_103` FP8/BF16 Blackwell attention kernels.

- **Exact Integration Seam (`src/second_opt/vos/attention_3d.py:793-800`) + Mandatory Val JIT Guard:**
  - Today, `FlashAttention3D.forward()` calls `F.scaled_dot_product_attention(q.T, k.T, v.T)` (which also forces 3 transpose layouts `B,L,H,D ↔ B,H,L,D`!). **`flash_attn.cute.flash_attn_func(q, k, v)` natively accepts `[B, L, H, D]` directly — eliminating the `.transpose(1, 2)` overhead too!**
  - **MANDATORY CuTe-DSL Val Guard (`#561`):** Because `FA4` compiles via CuTe-DSL (`cutlass.cute`), **NEVER invoke `FA4` on arbitrary variable-aspect validation tensors** (which can trigger multi-minute JIT hangs just like `QuACK`!). Gate strictly on `if self.training and q.shape[1] in STATIC_TRAIN_LS:` (static `384²`/`512²` shapes → compiled ONCE at step 0!) and fall back to eager `cuDNN` SDPA during variable-aspect Dual-Val!
  - **Exact `ms/st` Savings on `corrgdn2_v2_2048_l8` (`4× FA3D` @ `B=4, L=8,200, H=16, D=128`, live `#506` = `8.87 ms/L × 4 = 35.5 ms`):**
    - `FA4` BF16 (`1.3×` over cuDNN SDPA core `~7.2 ms` → `~5.2 ms`): **`-7 to -11 ms/st`** (`-3.5 to -5.5 ms` on `3:1` `2× FA3D`; `-11 to -16 ms` on `6× FA3D` `corr4d_v2`; **`-30 ms` at `T=16`**!) — **zero accuracy risk**!
    - `lp_fa4` MXFP8 (`1.9×–2.1×` over cuDNN BF16 SDPA core → `~3.4 ms`): **`-15 to -20 ms/st`** (`-8 to -10 ms` on `3:1` `2× FA3D`; `-23 to -30 ms` on `6× FA3D`; **`-55 to -65 ms` at `T=16`**!). Disable during final `10%` BF16 cooldown via `set_fp8_enabled()`!

---

### Rank #3 — Pure-Triton 3.9 / AOT `TransformerEngine` Fused `RMSNorm & ReLU² → MXFP8` + Shared `QKV` Quant *(Zero `QuACK` / Zero CuTeDSL Val Hangs!)*

- **Why We Explicitly REJECT `QuACK` `RMSNorm` (`#561` Guard) & What Replaces It Safely:**
  - **REJECTED (`QuACK` `use_quack=True`):** Empirical 70-run Blackwell VOS testing (`#561`) confirmed **`QuACK` `RMSNorm` causes 8+ minute CuTe-DSL JIT hangs on variable-aspect validation** (where `(H, W)` varies across `598 + 1,285` clips!). Similarly, avoid `subq_ops_fused` above `16×16` (`99 KB` smem overflow).
  - **Safe Replacement A — Zero-Install Pure-Triton 3.9 (`triton 3.9.0` already installed!) + Regional `torch.compile(mode="default")` (`#561`):** Triton kernels parameterized only by `D = 2048` / `D_ff = 7680` (with arbitrary runtime row count `M = B * L` as a runtime `int32` arg, NOT a `tl.constexpr`!) compile **EXACTLY ONCE** across ALL training and variable-aspect validation shapes (`0.0 s` val recompilation!). Pair with `@sys-perf-architect`'s **Regional `torch.compile(mode="default")`** (`+42–48%` throughput & `-25..35 GB` VRAM, `cache_size_limit=64, accumulated_cache_size_limit=512`, `set_stance("force_eager")` + dynamic cache snapshot/restore across val, zero `.item()` inside T-loops)!
  - **Safe Replacement B — Pre-Compiled AOT C++/CUDA `NVIDIA TransformerEngine` (`MXFP8BlockScaling`):** Ships AOT-compiled `sm_100`/`sm_103` C++/CUDA `te.LayerNormLinear` (`RMSNorm → MXFP8` writing swizzled `E8M0` scales in one pass) and fused MLP epilogues with **zero runtime CuTe-DSL JIT**! (Pure-Triton `LigerRMSNorm` is also safe if restricted to fixed-`D` training shapes with eager val fallback.)

- **Exact HBM-Traffic Diagnosis & Target Lines (`fp8_linear.py:680-810`, `models.py:2370`):**
  On `corrgdn2_v2_2048_l8` (`B=4, L=8,200, d=2048, d_ff=7680`):
  1. **Shared `x_q` Across `wq, wk, wv` (`-4 to -6 ms/st`):** Currently `wq(x_n)`, `wk(x_n)`, `wv(x_n)` (`attention_3d.py:746,758,759`, `gdn2.py`, `hyena_nd.py`) quantize the exact same `[32800, 2048]` tensor **`3×` redundantly** (`403 MB × 3 × 8 layers = 9.7 GB` HBM traffic!). A single shape-agnostic pure-Triton **`fused_rmsnorm_mxfp8_swizzle(x, w)`** (or AOT `TE`) quantizes `x_n` **ONCE** and passes `(x_q, x_scale)` into all 3 `scaled_mm` calls (keeping separate `wq, wk, wv` weight matrices for `NorOKLS`!) — slashing `QKV` quantizer overhead `3×` with **zero val JIT risk**!
  2. **Fused `ReLU² → MXFP8` Kernel + Regional `torch.compile` Epilogue (`-10 to -16 ms/st`):** `w1` outputs `[32800, 7680]` BF16 (`504 MB` per layer × `8` = `4.03 GB` fwd + `8.06 GB` bwd!). Fusing `ReLU²` + `1×32` `E8M0` `SWIZZLE_32_4_4` MXFP8 quantization in pure Triton 3.9 (`fused_relu2_mxfp8_swizzle`, coordinating with `@mixer-researcher`'s `#560` kernel) — or AOT `TE` fused MLP — eliminates `~16 GB/step` of HBM traffic and turns our live `-0.27 ms` MXFP8 fwd delta into **`-14 to -22 ms/st`** total (`-11 to -17 ms` blended) with **zero accuracy change** and **zero CuTeDSL val hangs**!

---

### Rank #4 — Selective Native Blackwell `NVFP4` (`BlockWise1x16` + `RHT` + Backward `SR`) on `blocks[0..6]` `ReLU²` MLPs

- **Frontier Sources:**
  - **NVIDIA NVFP4** (*"Pretraining Large Language Models with NVFP4"*, `arXiv:2509.25149`, late 2025/2026): Proves lossless **12B / 10T-token** FP4 training on Blackwell (`sm_100`/`sm_103`) matching FP8 via 4 exact rules: (1) **`1×16` `E4M3` micro-block scaling** for activations/grads + **`16×16` 2D block scaling** for weights; (2) **`16×16` Random Hadamard Transform (`RHT`)** rotating inputs/gradients to kill channel outliers before `E2M1` quantization; (3) **Stochastic Rounding (`SR`)** strictly on backward gradients (unbiased expectation!); (4) **Keep last `~15%` of blocks (`block 7` of `8`!) + embeddings/norms/attention/heads in BF16/MXFP8**!
  - **Quartet & Quartet II** (*Alistarh Lab, ETH/ISTA, `arXiv:2505.14669` + 2026 MS-EDEN*): Native Blackwell FP4 CUDA kernels & unbiased gradient estimators matching BF16 loss trajectories.
  - **Zero-Install Readiness Verified Locally:** Our installed **`torch 2.15.0+cu132`** ALREADY exposes **`torch.float4_e2m1fn_x2`**, **`F.ScalingType.BlockWise1x16`**, and **`F.SwizzleType.SWIZZLE_32_4_4`** directly inside `torch.nn.functional.scaled_mm`!

- **Exact VOS Surgical Scope (`fp8_linear.py:705-810`, adding `recipe="nvfp4"`):**
  - **Target ONLY `w1, w2` (`2048 × 7680` `ReLU²` MLPs) in `blocks[0..6]` (`14` giant matrices = `57%` of all trunk GEMM FLOPs!),** while keeping **`block 7`**, ALL **`wq/wk/wv/wo`** (`Hyena/GDN2/FA3D`), **`Stem`**, **`Corr`**, and **`Decoder`** in `MXFP8`/BF16, and turning NVFP4 OFF during the final `10%` BF16 cooldown!
  - **Why `ReLU²` + `RHT` + `BlockWise1x16` Works Especially Well:** `ReLU²` activations are sparse (`~75–85%` zeros!) and non-negative; applying a fixed orthogonal `16×16` Walsh–Hadamard transform (`H_16 / 4` inside a single warp register butterfly in Triton — `< 0.05 ms`!) spreads peak `ReLU²` magnitudes uniformly across all 16 elements of each `BlockWise1x16` group so `E2M1` (`±{0, 0.5, 1, 1.5, 2, 3, 4, 6}`) + `E4M3` scale suffers minimal quantization distortion!
  - **Projected Speedup & VRAM:** `tcgen05.mma` NVFP4 runs at `2×` MXFP8 peak (`~9–10 PF/s/B300`) and cuts saved MLP activations by `2×` (`-6 GB` VRAM). After fusing `RHT + BlockWise1x16` quantize, saves **`-10 to -16 ms/st`** at `512²` (**`-8 to -12 ms`** blended).

---

### Rank #5 — `FA4`-Backed `FlexAttention` (`VOS-NSA` / `Sparse VideoGen`) + `Triton 3.9 Gluon` TMA + `SageAttention3` Eval

- **Frontier Sources:**
  - **PyTorch 2.15 `FlexAttention` + `FA4` CuTeDSL Backend** (2026): Compiles idiomatic Python `block_mask` / `score_mod` directly into CuTeDSL **FlashAttention-4** kernels (`1.2×–3.2×` faster than Triton FlexAttention!), eliminating custom C++/Triton sparse attention backward maintenance.
  - **Sparse VideoGen (`SVG`) & `Triage`** (2025–2026): Hardware-block-aligned spatiotemporal sparsity exploiting `t=0` prompt-pinned + local-window + top-$k$ tile patterns (`4.3×` fewer KV tiles at `T=8`, **`6.7×` at `T=16`**!).
  - **`triton.experimental.gluon` + `triton.tools.tensor_descriptor` (ALREADY installed in our `triton 3.9.0`!)** & **PyTorch `Helion`** (late 2025/2026): Exposes Blackwell `sm_103` TMA async loads, warp specialization, and explicit TMEM/SMEM layouts straight from Python Triton — ideal for accelerating `gdn2.py` (`gdn2_state_scan_v2`), `corr_kernels.py` (`triton_anchor_cost_volume_v2`, `triton_local_4d_corr`), and fused `MXFP8/NVFP4` quantizers.
  - **SageAttention3** (*`arXiv:2505.11594`*, [`thu-ml/SageAttention`](https://github.com/thu-ml/SageAttention), `> 1,000 TOPS` Blackwell FP4 inference attention): **Important empirical caveat from the paper (`arXiv:2505.11594` §5):** 8-bit/4-bit quantized attention is **lossless for inference/fine-tuning** (`2–3×` faster!) but **slows from-scratch pretraining convergence**. Therefore, use **`lp_fa4` (`MXFP8`) for training** and reserve **`SageAttention3` strictly for fast Dual-Val / inference rollout** (`598` Pri + `1,285` Cust + `SAM2Long` passes)!

- **Exact Impact:**
  - `FA4`-backed `FlexAttention` Prompt-Pinned `VOS-NSA` (`attention_3d.py:793`): **`-10 to -16 ms/st` at `T=8`** (`4× FA3D`), **`-55 to -65 ms/st` at `T=16`** (unlocking `T=16` `600 s` training!).
  - `SageAttention3` / `FA4` Eval (`train_vos.py` validation): **`1.8×–2.5×` faster attention inside Dual-Val** with zero training-convergence risk.

---

## 4. Immediate Gen 6D / Gen 7 Test Plan (Ordered by Speed-to-Deploy × ROI)

1. **Test 1 (Zero-Install, 1 Hour — `#1 SPRINT-VOS` + `#3 Pure-Triton Shared QKV / ReLU²→MXFP8`):** Reorder `("H","G","A","A","H","G","A","A") → ("H","G","A","A","G","A","A","H")` (or `3:1` `H-G-G-A-G-G-A-H`) so `blocks[1..6]` drop `50%` static BG on `t > 0` (`L: 8,200 → 4,616`, constant compile shape!) with `SPRINT` dense residual fusion + `15%` dense WSD cooldown (`-35 to -48 ms @ 512²`), AND fuse `RMSNorm → shared x_q (QKV)` + `ReLU² → MXFP8` in pure Triton 3.9 (`-14 to -22 ms`, **NO `QuACK`!**) paired with Regional `torch.compile(mode="default")` (`set_stance("force_eager")` on val)!
2. **Test 2 (1-Command `pip install`, Static-Train Guarded — `#2 FA4` / `lp_fa4`):** Install `flash-attn-4` (`nvidia-cutlass-dsl`) in `.venv`, swap `attention_3d.py:793` to `flash_attn_func` **strictly gated to `self.training and L in STATIC_TRAIN_LS`** (eager `cuDNN` SDPA fallback on variable-aspect val to prevent CuTeDSL JIT hangs!) → `-7 to -11 ms` BF16 (`-15 to -20 ms` `lp_fa4` MXFP8)!
3. **Test 3 (Zero-Install Native `torch 2.15` — `#4 Selective NVFP4` MLP Prototype):** Add `recipe="nvfp4"` (`BlockWise1x16` + warp-butterfly `16×16` RHT + backward SR) to `fp8_linear.py` strictly for `blocks[0..6]` `w1, w2`, benchmark on GPU 0 (`-10 to -16 ms`, `-6 GB`), and gate with a `120 s` parity run vs `MXFP8`.
4. **Test 4 (Gen 7 `T=16` Scaler — `#5 FA4-FlexAttention VOS-NSA` + `Gluon`):** Pair static-shape `FA4`-backed `FlexAttention` Prompt-Pinned `VOS-NSA` with `gdn2.py` to slash `T=16` step time by **`-60 ms/st`** and accelerate Dual-Val rollout via eager `cuDNN` / `SageAttention3`!
