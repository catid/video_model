# Gen 12 `GMoE-G4` (`D=2048`, `~1.5B–3.5B` Total / `~400M` Active) Integration Plan for `walnut` (`8× B300`)

> [!IMPORTANT]
> **Scope, Policy & Provenance Boundary (`#1142`)**:
> - **100% From-Scratch Policy**: Strictly NO SAM 2 / 2.1, NO DINOv2 / v3, NO SigLIP weights or teachers; NO banned datasets.
> - **Source Snapshot**: Read-only inspection of `catid/video_model` `origin/main` commit **`bd54035`** (`gb300_speedup_lab/gmoe_vs_latentmoe/{WALNUT_TRAINING_GUIDE.md, configs/t128_*_wake*.json, moe_bench/{kernels,layers,model,train}.py}`).
> - **Strict Pull Allowlist vs Held-Back Modules**:
>   - **✅ SAFE TO PULL NOW (`bd54035`, `136/136` GB300 CUDA, `36/36` CPU, `0/0 B` spills, `[audit-pass]`)**: `moe_bench/kernels/{triton_grouped,triton_fullf,expert_ops,fused_router_sort,topk_select}.py`, `moe_bench/layers/{moe_layers,routing}.py`, and `configs/t128_*_wake*.json` recipes.
>   - **🛑 DO NOT PULL YET (Held Back for GB300 Wave-2 Audits)**: `expert_normuon.py` (`2fc0289` overwrites FP32 owner masters on BF16 gather and reads counts before `all_reduce`), `opt_ema/` + `stacked_speedups.py` (`bb0530a` closing Astra P0 in `batched_trtri_lower_wave6`), `gmoe_fast/`, `gluon_tcgen05_moe.py`, and Wave-2 `moe_video/` (`A2_id` / `A1_fg` / `A1_latent_fs` closing 5 Astra P1s).
> - **Unmeasured at `400M` Active on `walnut`**: GB300 Stage-2 Wave-1 (`V3 GMoE-G4`, `A2`, `A1`) ran at `128M` active (`d=1024`) with cold `99.1%`-entropy routers (`aux_coef=1e-3`, `routed_scale=1.0`, `aux_lr=9e-4`) before router wakeup. Every Gen 12 `walnut` arm below MUST pass clean 1-variable `120 s` gate + `600 s` full ablations against Dense `SlimB+IC2` (`398.76M`).

---

## 1. Exact `G=4` Geometry for `SlimB+IC2` (`D=2048, L=8`, Iso-Active `~400M`)

Live `walnut` flagship `corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_ic2_2048_l8` ([models.py:3694-3749, 6842](file:///home/catid/second/src/second_opt/vos/models.py#L3694-L3749)) has **`398.76M` total parameters**:
- **Dense FFN (`VOSMLP`, `d_ff=7680` ReLU²)**: `2 × 2048 × 7680 = 31.457M/layer` × `8` layers = **`251.66M`** (`63.1%` of model!).
- **Non-FFN (`stem + 8×(H/G/A mixers + norms) + mid_corr + IC2 decoder`)**: **`147.10M`** (fixed across every 1-var FFN-swap arm).

### 1.1 `GroupedMoE` (`G=4`, `d_g = D / 4 = 512`) Block Math & Non-Negotiable Invariants

Directly matching `arXiv:2611.36205` + `bd54035` (`moe_layers.py:183-277`, `WALNUT_TRAINING_GUIDE.md §2`):

$$z = \sqrt{G} \cdot \mathrm{RMSNorm}_{\text{frozen}}(W_{\text{proj}} x), \quad z = [z_1; z_2; z_3; z_4], \quad z_g \in \mathbb{R}^{512}, \;\; \sqrt{G} = 2.0$$
$$\ell_g = \mathrm{FP32}(z_g W_{\text{router}, g}^\top) \in \mathbb{R}^{N_{\text{slots}}}, \quad p_g = \mathrm{softmax}(\ell_g), \quad S_g = \mathrm{TopK}_{k'}(p_g + b_g)$$
$$y_g = \gamma \sum_{i \in S_g,\; i < N_{\text{real}}} p_{g,i}\, E_{g,i}(z_g) \;+\; \gamma \Big(\sum_{i \in S_g,\; i \ge N_{\text{real}}} p_{g,i}\Big)\, z_g$$
$$\mathrm{GMoE}(x) = W_{\text{merge}}[y_1; y_2; y_3; y_4] + \mathrm{SharedFFN}(x)$$

**Six Non-Negotiable Router-Wakeup & Stability Invariants** *(skipping ANY one stalls routers at `~99%` entropy!)*:
1. **`G = 4`, `d_g = 512`, Frozen `RMSNorm · √G` (`norm_affine=False`)**: Free affine $\gamma$ collapses early-layer subspace norms; freezing `inner_norm.weight = 1.0` (`requires_grad=False`) pins `RMS(z̃_g) = 2.000`. Note `d_g = 512` sits well above GMoE's narrow-subspace floor (`d_sub = 192` at `d=768`), giving `walnut`'s `D=2048` trunk strong headroom.
2. **`score = "softmax"`, `norm_topk = False`, LongCat Eq. 4 Variance Compensation `routed_scale = γ = N_slots / k'`**: Without $\gamma$, $\sum_{i \in S_g} p_{g,i} \approx k'/N'$ causes `16×–32×` step-0 gate dilution (`RMS(y_routed) << RMS(y_shared)`). Setting `γ = N_slots / k'` restores routed residual authority and amplifies task router gradients identically across arms.
3. **`aux_coef = 0.0` + LongCat-Flash Proportional Bias Controller (`bias_mode="prop"`, `bias_rate = 0.01`)**:
   $$\Delta b_{g,i} = 0.01 \cdot \left(\frac{K_e / k'}{N_{\text{real}}} - \frac{c_{g,i}}{k' \cdot T_{\text{global}}}\right) \;\;\text{for } i < N_{\text{real}}, \qquad \Delta b_{g,i} = 0 \;\;\text{for zero-experts } i \ge N_{\text{real}}$$
   *(When `N_zero == 0`, $K_e = k'$ so target load fraction simplifies to $1 / N'$.)* Keeping `aux_coef = 1e-3` drove $\|g_{\text{aux}}\|/\|g_{\text{task}}\| = 1.1\text{–}30.4$ (`45–304×` too large), drowning task gradients; `aux_coef=0.0` + proportional bias cuts `maxvio` `6–9×` and $|b|_{\max}$ `8–9×` without bang-bang oscillation.
4. **Zero-Computation Experts MUST Be Identity Mappings $E_i(z) = z$ (NOT $\mathbf{0}$!)**:
   - Setting $E_{\text{zero}}(z) = \mathbf{0}$ yields $\partial \mathcal{L} / \partial g_{\text{zero}} \equiv 0$, causing GB300 Stage-2 `A2` FG/boundary patches to dump `90.8%` of routed weight into dead zeros.
   - Using $E_{\text{zero}}(z) = z$ (`y_g += (gamma * gate_zero_sum) * z_g` before `W_merge`, `0` expert GEMM FLOPs, mapping all zero-expert indices to `idx == E` sentinel in `expert_ops.py`!) gives non-zero task gradients on zero-expert gates while acting as a true residual bypass for easy background patches!
5. **FP32 Router & Inner RMSNorm Under BF16 Autocast + `W_merge` Init**: Run `inner_norm` and `einsum("tgd,gnd->tgn", rin.float(), router_w.float())` inside `torch.amp.autocast("cuda", enabled=False)` (`moe_layers.py:240,249`). Initialize `W_proj` and `W_merge` with `std = D**-0.5` (`0.0221`), `router_w` with `std = 0.02`, and `experts.w2` / `shared.fc2` with depth-scaled `out_std = 0.02 / sqrt(2 * L)`.
6. **Kernel Width Sweet Spot (`F ∈ {192, 256}` SwiGLU, `infer_wfmt="bf16"`)**: `bd54035`'s `triton_fullf.py` (`FULL_F_DAU=True`, `<= 512` TMEM columns on `sm_103`) requires `F <= 256` and delivers **`24%` faster SwiGLU `F=192` `dau`** (`0.86 vs 1.13 ms`, `0/0 B` spills) with in-register `dgate` reduction. Keep sparse routed experts in **BF16** (do NOT apply `nvfp4_mlp` or un-packed MXFP8 grouped GEMM, which GB300 measured `2.0–2.8×` slower than BF16 on `BM=128` buckets!). Keep `W_merge` and `shared.fc2` on **`cuBLASLt 2CTA`** (`~24 µs/layer`, `1,580 TFLOPS`; do NOT add explicit-`cat` horizontal output fusion).

### 1.2 Concrete Iso-Active (`~400M`) Candidate Ladder (`D=2048, L=8, G=4, d_g=512`)

Every arm below replaces ONLY `blocks[0..7].mlp` (`VOSMLP`, `31.46M/layer`) with `GroupedMoE` (`W_proj + W_merge = 8.39M/layer` + `router` + `shared` + `routed`), matching Dense `SlimB+IC2`'s `398.76M` active budget within `±1%`:

| Arm | Variant (`act`, `F`) | `N_real + N_zero` | `k'` (`K_e`) | `γ = N/k'` | `I_s` (Shared) | FFN Active / Layer | **Total / Active Params** | Expert Total (`8L`) | Routed / Shared Act | Role |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Ctrl** | Dense `SlimB+IC2` (`ReLU²`, `d_ff=7680`) | `—` | `—` | `—` | `7680` | `31.46M` | **`398.8M / 398.8M`** | `0` | `—` | Exact 1-var anchor |
| **G12-A** | **Entry `GMoE-G4-1.5B`** (`SwiGLU`, `F=192`) | `128 + 0` | `8` (`8`) | **`16.0`** | `2176` | `31.46M` | **`1.53B / 398.8M`** | `1.21B` | `0.71×` | **#1 Primary 1-var drop-in** (`F=192` fast `dau`, DDP+ZeRO-1 `6.19 GiB`!) |
| **G12-B** | **`GMoE-G4-2.7B`** (`SwiGLU`, `F=192`) | `256 + 0` | `8` (`8`) | **`32.0`** | `2176` | `31.72M` | **`2.74B / 400.9M`** | `2.42B` | `0.71×` | Matches `t128_gmoe_g4_wake.json` (`N'=256, k'=8, F=192, γ=32`) |
| **G12-C** | **`GMoE-G4-3.5B`** (`SwiGLU`, `F=256`) | `256 + 0` | `8` (`8`) | **`32.0`** | `1664` | `31.72M` | **`3.52B / 400.9M`** | `3.22B` | `1.23×` | High-capacity routed-dominant (`F=256` max TMEM full-F!) |
| **G12-D** | **`GMoE-G4-IdZero-1.9B`** (`SwiGLU`, `F=256`) | `128 + 64` | `8` (`5.33`) | **`24.0`** | `2048` | `29.75M` avg (`33.9M` max) | **`1.93B / 385.1M` avg** | `1.61B` | `0.67×` avg (`1.00×` FG) | Dynamic BG-skip via **identity** zero-experts $E_{\text{zero}}(z)=z$ |
| **G12-E** | **`GMoE-G4-FS-3.5B`** (`SwiGLU`, `F=256`, `M=24+8`) | `256 + 0` | `8` (`8`) | **`32.0`** | `1664` | `31.72M` | **`3.52B / 400.9M`** | `3.22B` | `1.23×` | **Video `A1_fg` (`24 BG + 8 FG`)** — `8×` lower streaming frame weight read! |

### 1.3 `SlimB+IC2` + `AttnRes` (`Gen 11`) Drop-In Compatibility
- **Standard `SlimB+IC2` (`models.py:8758-8785`)**: Replace `self.mlp = VOSMLP(...)` with `self.mlp = VideoGroupedMoE(...)` (subclassing/wrapping `GroupedMoE` to accept `[B, L_tok, D]` or `[B, T, H_p, W_p, D]`). Because `can_use_fused_add_rmsnorm_nvfp4_mlp` checks `isinstance(mlp, VOSMLP)`, `GMoE` automatically skips NVFP4 patching and preserves BF16 expert execution cleanly.
- **`AttnRes` (`models.py:22083-22136`)**: In `_ar_run_mlp_delta`, gate the fused NVFP4 path at `L22108` with `elif hasattr(sess, "phase2_merge_mlp") and isinstance(orig_blk.mlp, VOSMLP):`. `GMoE` then falls cleanly into the existing `else:` branch (`sess.phase2_merge(...)` → `orig_blk.forward_mlp_delta_normed(h_norm)`), requiring **zero changes to `attnres_triton.py`**!
- **`torch.compile` Readiness**: GB300 verified `torch.compile` over `triton_grouped` / `triton_fullf` / `expert_ops` (`moe_sm103` custom ops) cuts 12-layer `T128` step time from **`136.3 → 88.24 ms`** (`1.54×`, within **`13%` of Dense `78.0 ms`**) with `0` spills and full parity. On `walnut` (`compile=False` trunk with compiled heads), wrap `GroupedMoE.forward` in a regional `@torch.compile(fullgraph=False)` (or compile per-block FFN) after verifying zero graph breaks across `expert_ops` + `fused_router_sort`!

---

## 2. Hybrid `OKLS/NorMuon + CautiousAdamW` Optimizer Integration

### 2.1 Critical Live Partitioning Catch in `partition_generic_model` ([common.py:761-905](file:///home/catid/second/src/second_opt/optimizers/common.py#L761-L905))

Inspecting live `partition_generic_model` (`common.py:857-890`) reveals a crucial interaction with 3D MoE tensors:
- **2D weights** (`W_proj [2048, 2048]`, `W_merge [2048, 2048]`, `shared.{fc1,fc2}`): `isinstance(owner_mod, nn.Linear) and p.ndim == 2` → routed automatically to `matrix_params` → **`hyb_norokls_normuon_v3` NorMuon (AOL/SpecNorm+PE-6, `mlp_lr=1.05e-3`, `mlp_wd=0.0179`)**! *(Check `_is_normuon_matrix_spec` role matching so `proj`, `merge`, `shared.fc1`, `shared.fc2` all land in the `mlp` NorMuon bucket, NOT the 2-sided `attn` OKLS bucket where `lr=0.030` would be `28×` too high!)*
- **3D weights** (`router_w [G, N_slots, d_g]`, `experts.w1 [E, 2F, d_g]`, `experts.w2 [E, d_g, F]`): Because `p.ndim == 3`, `partition_generic_model` falls through to **line 890 (`embedding_params`)**, which routes them into `aux_opt` (`CautiousAdamW`) with `aux_lr = 1.1e-3`, `embed_weight_decay = 0.026`, and default `eps = 1e-8`!
  - **Without explicit router + expert grouping, routers would get starved at `1.1e-3` with `wd=0.026` and `eps=1e-8` — directly reproducing GB300's cold-router bug!**

### 2.2 Clean 4-Part Parameter Grouping Spec (Zero Held-Back Dependencies)

| Parameter Tensor(s) | Shape | Optimizer & Sharding | Exact Hyperparameters | Required Plumbing (`~30 LOC`) |
|---|---|---|---|---|
| **Mixers (`H/G/A`), `mid_corr`, `decoder`** | 2D / 4D | Existing `hyb_norokls_normuon_v3` (unchanged!) | `lr=0.030` OKLS / `aux_conv_lr=1.0e-3` | None |
| **`GMoE.{proj, merge, shared.fc1, shared.fc2}`** | 2D `nn.Linear` | Existing **`NorMuon` (`mlp` bucket, 8-way ZeRO-1)** | `mlp_lr=1.05e-3`, `mlp_wd=0.0179`, `mlp_ns_precond="aol"` | Add `proj`/`merge`/`fc1`/`fc2` under `.mlp.` to `_is_normuon_matrix_spec` |
| **`GMoE.router_w`** (`0.26–0.52M/L`) | 3D `[G, N_slots, 512]` | **Dedicated `AdamW` / `CautiousAdamW` router group** | **`lr = 3.0e-3`**, **`eps = 1e-16`**, **`weight_decay = 0.0`**, **`cautious = False`** *(standard AdamW for unbiased softmax logit updates!)* | Tag `router_w._no_weight_decay = True`, `router_w._lr_scale = router_lr / aux_lr`, `router_w._eps = 1e-16`, `router_w._cautious = False`; extend `build_aux_param_groups` ([common.py:963-1002](file:///home/catid/second/src/second_opt/optimizers/common.py#L963-L1002)) to bucket by `(tag, eff_lr, eff_wd, eff_eps, eff_cautious)`! |
| **`GMoE.experts.{w1, w2}`** (`1.21–3.22B`) | 3D `[E, 2F, 512]`, `[E, 512, F]` | **Phase 1 (Gen 12A): 8-way ZeRO-1 Sharded `CautiousAdamW`** *(Phase 2 post-Wave-2: opt-in BF16-safe `expert_normuon`)* | `lr = 1.0e-3–1.2e-3`, `wd = 0.015–0.02`, `eps = 1e-8`, `betas = (0.9, 0.95)` | Shard expert slices `e_start:e_end` along dim `0` across 8 ranks (exact `E % 8 == 0` since `4 × 128 = 512` and `4 × 256 = 1024`!), FP32 master + `m, v` owned only on `1/8` experts/rank (`1.5 B/param`), BF16 `all_gather` back after step! |
| **`GMoE.inner_norm.weight`** | 1D `[2048]` | Frozen (`requires_grad=False`, `1.0`) | `—` | Excluded automatically (`trainable_only=True`) |

> [!WARNING]
> **Check `CautiousAdamW._try_fast_flat_step` ([common.py:1993-2150](file:///home/catid/second/src/second_opt/optimizers/common.py#L1993-L2150))**: `CautiousAdamW` already reads per-group `float(group["eps"])` (`L2106, 2145, 2225`) and `bool(group.get("cautious", True))` (`L2011`), so `eps = 1e-16` and `cautious = False` on the router group work natively inside the unified 1-CUDAGraph flat step once `build_aux_param_groups` forwards `"eps"` and `"cautious"` onto the bucket dict (and `group_flags` at `L2008` stays valid!). Also ensure `set_lr_scale` (`train_vos.py:1612`) scales the router group's `base_lr = 3.0e-3` cleanly during WSD warmup/decay, and verify `router_w._apply()` preserves custom attributes across `.to()` (just like `MultiObjIDBank` at `models.py:7533`).

---

## 3. `8× B300` Parallelization Trade-Off: Group-Parallel (`G=4 × DP2`) vs DDP + ZeRO-1

Measured `walnut` hardware baseline (`#1116`, `NCCL_NVLS_ENABLE=0`, `8× B300 SXM6 AC`): **`268.6 GiB` HBM3e/GPU**, **`400.8 GB/s` 8-GPU NVLink busbw** (`0.279 ms` for `64 MB` BF16 allreduce). Live Gen 10B `SlimB+IC2` uses only `~40–55 GiB/GPU` (`> 210 GiB` HBM3e headroom!).

At `512² T=8 mbs=4`, each rank feeds `T_tok = 4 × 8 × 1024 + 4 × 4 = 32,784` tokens/layer into `GroupedMoE` (`65,568` at `mbs=8`).

### 3.1 Exact Quantitative Comparison (`8× B300`, `L=8, D=2048, G=4, d_g=512`)

| Dimension | **Strategy A: DDP-Replicated Experts + 8-Way ZeRO-1** | **Strategy B: Group-Parallel (`G=4 × DP2`) + DP2 ZeRO-1** | **Naive `EP8` (Avoid!)** |
|---|---|---|---|
| **Fwd/Bwd Activation Comm / Layer** | **`0.00 MiB`** (`0` all-to-all!) | **`25.2 MiB/dir`** at `mbs=4` (`3/4 × [32784, 512]` BF16, **static-shape `all_to_all`**, `0` metadata / `0` drops) → **`~2.1 ms/step`** total (`8L` fwd+bwd) | `168–336 MiB/layer` (`9.3×` worse than `GP4`, dynamic split sync!) |
| **Tokens / Expert / Rank (`mbs=4`)** | `N'=128`: **`2,049`** (`16` `BM=128` tiles)<br>`N'=256`: **`1,024`** (`8` tiles) — already TC-saturated! | `N'=128`: **`8,196`** (`64` tiles)<br>`N'=256`: **`4,098`** (`32` tiles) — `4×` higher GEMM intensity! | `256` (`N'=128`) / `128` (`N'=256`) — severely starved! |
| **Expert HBM / Rank** (`w_bf16 + g_bf16 + ZeRO1 fp32 m,v,master`) | `G12-A (1.53B)`: **`6.19 GiB`**<br>`G12-B (2.74B)`: **`12.38 GiB`**<br>`G12-C (3.52B)`: **`16.50 GiB`** *(all `< 7%` of `268.6 GiB`!)* | `G12-A (1.53B)`: **`2.81 GiB`**<br>`G12-B (2.74B)`: **`5.62 GiB`**<br>`G12-C (3.52B)`: **`7.50 GiB`** | `2.81–7.50 GiB` |
| **Expert Weight/Grad Comm / Step** (`400.8 GB/s` busbw, BF16 RS+AG) | `1.53B` (`2.42 GB`): `~11.3 ms` raw (**`~3–5 ms` exposed** under `overlap_trunk_opt`)<br>`3.52B` (`6.44 GB`): `~30.1 ms` raw (**`~12–16 ms` exposed**) | **`4×` smaller** (`DP2` on `1/4` experts!):<br>`1.53B` (`0.60 GB`): `~1.5 ms` raw (**`~0.3 ms` exposed**)<br>`3.52B` (`1.61 GB`): `~4.0 ms` raw (**`~1.0 ms` exposed**) | Same as `GP4` |
| **Total Net Comm Overhead / Step** | **`~3–5 ms`** (`1.53B`) → **`~12–16 ms`** (`3.52B`) | **`~2.4 ms`** (`1.53B`) → **`~3.1 ms`** (`3.52B`) | `> 20 ms` |
| **Engineering & Infra Complexity** | **LOW** — uses existing 8-GPU DDP, `ddp_bf16_zclip_hook`, `sharded_ema`, single-file ckpts, and `GMoE-FS` with `0` custom dist autograd! | **MEDIUM-HIGH** — needs 2 process groups (`gp_pg`, `dp_pg`), custom `AllToAll` autograd, group-aware EMA/checkpoint gather, and `ddp_bf16_zclip_hook` split for DP2 expert buckets | HIGH |

### 3.2 Phased Recommendation for `walnut`
1. **Gen 12A (`1.53B` `G12-A` & `1.93B` `G12-D`, `600 s` 1-var validation) → Use DDP + 8-Way ZeRO-1 Expert Sharding!**
   - `268.6 GiB` HBM3e absorbs `6.19 GiB` effortlessly, `mbs=4` already gives `2,049` tokens/expert (`16` `BM=128` tiles), and overlapped RS/AG adds only `~3–5 ms/step` with **zero** changes to DDP hooks, EMA, or checkpointing. Lets us prove genuine iso-time VOS quality gain over Dense `SlimB+IC2` (`398.8M`) first!
2. **Gen 12B (`3.52B` `G12-C` / `G12-E`, `6B+`, or `T=16 mbs=2`) → Upgrade to Group-Parallel (`G=4 × DP2`)!**
   - Once expert params cross `~2.5B` (or `T=16 mbs=2` cuts DDP per-rank tokens/expert below `512`), `GP4 × DP2` saves **`~9–13 ms/step`** vs DDP + ZeRO-1 while keeping `all_to_all` strictly static-shape (`[4, T_tok, 512]`, `0` D2H syncs, CUDA-Graph safe!).

### 3.3 Single Packed `int64` `all_reduce(SUM)` for Load-Balance Counts (`~0.02 ms/step`)
- **Do NOT loop `dist.all_reduce` per layer** (`moe_bench/train.py:237` calls `L` separate collectives!).
- Allocate ONE persistent scratch buffer `packed_counts: torch.Tensor` of shape **`[L, G, N_slots]`** (`int64`, only `8 × 4 × 256 × 8 B = 64 KiB`!).
- Across `grad_accum` micro-steps, accumulate `packed_counts[l].add_(layer.last_counts)` (zero-initializing `packed_counts.zero_()` before each step so any skipped/empty micro-batch stays strictly zero-filled and deadlock-free across all 8 ranks!).
- Right after optimizer step (before bias update), execute **one single `dist.all_reduce(packed_counts, op=dist.ReduceOp.SUM)`** (on `WORLD` for DDP, or on `dp_pg` for each rank's owned group `g` under `GP4 × DP2`), then slice `packed_counts[l]` into `layer.update_bias_prop(counts)` — guarantees **bit-identical `route_bias` across all 8 ranks** in `~0.02 ms`!
- **Hardware traps avoided**: Keep `W_merge` and `shared.fc2` on native `cuBLASLt 2CTA` (`nn.Linear`, `24 µs/layer`); keep `infer_wfmt="bf16"` for routed experts; do NOT enable `fused_router_sort` BF16-lossy paths without FP32 softmax + `int64` count accumulation (already guaranteed by `bd54035`'s `fused_router_sort.py`).

---

## 4. Video FG-Aware Frame Selection (`A1_fg`, `0` New Params) & Wave-1 vs Wave-2 Boundary

### 4.1 Why Standard Uniform Frame Selection (`A1`) Fails on Video VOS
- In VOS, objects are tiny: GB300 measured **median FG pixel share = `0.47%`** across 497 decoded `train_v2` windows (`99.02%` of `32×32` patches have `<= 0.05` FG).
- Uniform frame-average selection `pbar = mean_{p}(p_t[p])` averages out rare FG/boundary specialists (`0/12` FG specialists admitted, **`56.7%` subset miss rate** in GB300's `A1` `GMoE-FS 1B`!).

### 4.2 Exact `A1_fg` Reserved-Slot Rule (`M = 24 BG + 8 FG = 32` Active Experts / Frame / Group)

For `G12-E` (`N'=256`, `k'=8`, selecting `M=32` active experts per frame/group → **`8×` smaller streaming per-frame expert weight read**, matching `0.55B` streaming latency with `3.52B` total capacity!):

1. **Per-frame token probabilities**: From FP32 per-group router logits `logits [B, T, P, G, N']` (`P = H_p · W_p = 1024` at `512²`, excluding registers `R=4` which route via the union subset), compute `p_t = softmax(logits, dim=-1)` (`[B*T, P, G, N']`).
2. **Stage 1 — `24` Background / Scene Slots**:
   $$\bar{p}_{\text{bg}}[t, g, e] = \frac{1}{P}\sum_{p=1}^{P} p_t[t, p, g, e], \qquad \mathcal{M}_{\text{bg}}(t, g) = \mathrm{TopK}_{24}\!\big(\bar{p}_{\text{bg}}[t, g] + b_{\text{bg}}[g]\big)$$
3. **Stage 2 — Distractor-Safe `8` Foreground / Salient Specialist Slots (`0` New Params)**:
   - Construct per-patch FG probability cue `P_fg(q_t) ∈ [0, 1]^P` strictly from **already-existing pre-trunk / mid-trunk signals** (zero new parameters, zero extra convs!):
     - On **`t = 0`** (all layers `L0..L7`): downsampled binary `prompt_mask` at `s16` (`P = 32×32`).
     - On **`t >= 1`**, layers **`L4..L7`** (post-`mid_corr_block`, [models.py:22163-22167](file:///home/catid/second/src/second_opt/vos/models.py#L22163-L22167)): `sigmoid(mid_mask_logits)` (or `mid_salience_map` when present).
     - On **`t >= 1`**, layers **`L0..L3`** (pre-`mid_corr_block`): `0` (unless `TrunkMaskFeedbackV2` / previous-frame streaming mask prior is active).
   - Compute per-expert spatial 95th percentile across patches `spatial_p95(p_t)[t, g, e] = quantile_p(p_t[t, :, g, e], 0.95)` (implemented branchlessly via `topk` at index `k_95 = max(1, int(0.05 * P))` — **exact, zero host sync, `torch.compile`-safe!**).
   - Combine into the distractor-safe FG/salient expert score:
     $$s_{\text{fg}}[t, g, e] = 0.5 \cdot \frac{\sum_p P_{\text{fg}}(q_t[p])\, p_t[t, p, g, e]}{\max(\sum_p P_{\text{fg}}(q_t[p]),\, 10^{-4})} \;+\; 0.5 \cdot \mathrm{spatial\_p95}_p\big(p_t[t, :, g, e]\big)$$
     - **Why this works even for unprompted newly-entering distractors & `L0..L3`**: Whenever `q_t ≈ 0` (either an unprompted distractor entering the frame or `L0..L3` at `t >= 1`), the `0.5 · spatial_p95(p_t)` term still captures any specialist firing strongly on `<= 5%` of spatial patches (`~51` patches at `512²`)!
   - Mask out `M_bg` (`score[M_bg] = -inf`) and pick the disjoint top-8 remaining experts using a separate non-trainable FG proportional bias buffer `c_fg [G, N']`:
     $$\mathcal{M}_{\text{fg}}(t, g) = \mathrm{TopK}_{8}\!\Big(\mathrm{mask}(\mathcal{M}_{\text{bg}} \to -\infty,\; s_{\text{fg}}[t, g] + c_{\text{fg}}[g])\Big)$$
4. **Stage 3 — Token Top-`k'` Routing Restricted to $\mathcal{M} = \mathcal{M}_{\text{bg}} \cup \mathcal{M}_{\text{fg}}$ (`|M| = 32`)**:
   - Each token picks top-`k'` (`k'=8`) strictly inside its frame's `32`-expert subset (`fused_router_sort.py` already supports frame-level subsetting via `active_experts [F, G, M]`!), using **full-vocabulary softmax `p_t` probabilities** scaled by `γ = N'/k'` (never re-normalizing over `M`!).
   - Pack `[L, G, N']` `bg_frame_counts` and `fg_frame_counts` into the same single `int64` `all_reduce(SUM)` (`+64 KiB`) to update `b_bg` and `c_fg` identically across all 8 ranks!

### 4.3 Clean Dependency Boundary: What Ships in `bd54035` vs Waits for GB300 Wave-2

| Capability | Status in `bd54035` (`origin/main`) | Action for `walnut` Gen 12 |
|---|---|---|
| `triton_grouped.py`, `triton_fullf.py` (`F=192` 24% faster SwiGLU `dau`, `0/0 B` spills), `expert_ops.py` (`gate==0` & `2^80` guards, `idx==E` sentinel), `fused_router_sort.py` (`2.4–7.0×` faster router+sort) | **✅ VERIFIED & MERGED** (`136/136` CUDA, `[audit-pass]`) | **Vendor directly** into `src/second_opt/vos/gmoe_kernels/` for Gen 12A (`G12-A / B / C`)! |
| `GroupedMoE` + `routed_scale` + `bias_mode="prop"` + `norm_affine=False` (`moe_layers.py`, `routing.py`) | **✅ VERIFIED & MERGED** | Wrap into `VideoGroupedMoE` for `SlimB+IC2` + `AttnRes` |
| Identity Zero-Experts `A2_id` ($E_{\text{zero}}(z)=z$) & `A1_fg` (`24+8` reserved-slot frame selection) | **⏳ WAITING ON WAVE-2 `moe_video/` MERGE** (`#1262` closing 5 Astra P1s) | Either pull clean once GB300 merges Wave-2 `moe_video/`, OR implement the exact 35-line `A2_id` (`y_g += gamma * g_zero_sum * z_g`) + `A1_fg` (`§4.2`) directly atop `bd54035`'s `idx==E` sentinel & `fused_router_sort.py` |
| Per-Expert 3D NorMuon (`expert_normuon.py`), `opt_ema/` + `stacked_speedups.py`, `gmoe_fast/`, `gluon_tcgen05_moe.py` | **🛑 HELD BACK — DO NOT PULL** (`2fc0289` has BF16 master overwrite; `bb0530a` has Astra P0) | **Wait for GB300 audited merges**; use 8-way ZeRO-1 `CautiousAdamW` on 3D experts + live `walnut` `hyb_norokls_normuon_v3` on 2D params for Gen 12A! |

---

## 5. Phased Clean 1-Var Gen 12 Rollout Plan (`8× B300`, Zero Confound)

1. **Pre-Flight Unit & Microbench Gate (1× B300, `< 5 min`)**:
   - Port `bd54035` `moe_bench/kernels/*` + `VideoGroupedMoE` + `build_aux_param_groups` (`_eps`/`_cautious` tags) + packed `int64` `all_reduce`.
   - Verify: (a) `0/0 B` spills across all Triton kernels at `512² T=8 mbs=4` (`D=2048, G=4, F=192/256`); (b) FP64 `gradcheck` on `GroupedMoE` + identity zero-experts; (c) step-0 `RMS(z̃_g) == 2.000 ± 0.01`, `RMS(y_routed) / RMS(y_shared) ∈ [0.6, 1.5]`; (d) router-wakeup smoke test (`100` steps) confirming `pmax` rises off `1/N'` across ALL 8 layers `L0..L7` (not stuck at `99%` entropy!) and `maxvio < 0.25`; (e) 8-rank bit-exact `route_bias` equality after packed `all_reduce`.
2. **Gen 12A — `120 s` 4-Arm 1-Var Screen (DDP + 8-Way ZeRO-1, identical `SlimB+IC2` + Gen 11 winner recipe, `seed=42`)**:
   - `g12a_0_ctrl`: Dense `SlimB+IC2` (`398.8M`, exact anchor)
   - `g12a_1_gmoe_1p5b`: **`G12-A`** (`G=4, N'=128, k'=8, F=192, I_s=2176, γ=16, aux=0, prop u=0.01`, `1.53B / 398.8M`) — pure 1-var FFN swap!
   - `g12a_2_gmoe_2p7b`: **`G12-B`** (`N'=256, k'=8, F=192, I_s=2176, γ=32`, `2.74B / 400.9M`) — capacity scaling at identical active FLOPs!
   - `g12a_3_gmoe_idzero`: **`G12-D`** (`N_r=128 + N_z=64` identity zero-experts, `F=256, γ=24`, `1.93B / 385.1M` avg) — tests dynamic BG compute savings!
   - **Pass criterion**: Positive iso-time `val_loss` / `J&F` trend with router entropy dropping cleanly across `L0..L7`, `0%` dead experts, and step latency within `<= 1.18×` of Dense `SlimB+IC2`.
3. **Gen 12B — `600 s` Full Confirmation + `GP4 × DP2` & `A1_fg` Streaming Scaling**:
   - Scale winning `G12` arm(s) to **`600 s`** (`+` full 325-video streaming eval on `DAVIS-17`, `LVOS v2`, `SA-V`), and compare **`G12-C` (`3.52B`, `GP4 × DP2`)** vs **`G12-E` (`3.52B`, `A1_fg` `24 BG + 8 FG`)** — measuring exact streaming `ms/frame` and `JF_reappear@{1,5,10}` gain from `8.8×` total FFN capacity at constant `~400M` active compute!
