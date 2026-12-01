# Gen 12 `GMoE-G4` (`D=2048`, `1.53B–3.52B` Total / `~400M` Active) Integration Plan for `walnut` (`8× B300`) — **Rev 2 (Gate-A Reconciled)**

> [!IMPORTANT]
> **Rev 2 Gate-A Closure & Policy Boundary (`#1156`)**:
> - **All Gate-A Audit Findings Closed:** Reconciles and closes **100%** of P0, P1, and P2 findings from both independent blind Gate-A audits ([docs/astra_gmoe_gate_a.md](file:///home/catid/second/docs/astra_gmoe_gate_a.md): `3 P0 · 10 P1 · 3 P2`; [docs/carbon_gmoe_gate_a.md](file:///home/catid/second/docs/carbon_gmoe_gate_a.md): `2 P0 · 5 P1 · 1 P2`).
> - **100% From-Scratch Policy:** Strictly NO SAM 2 / 2.1, NO DINOv2 / v3, NO SigLIP weights or teachers; NO banned datasets.
> - **Pinned `bd54035` Allowlist vs Held-Back Modules (`catid/video_model` `origin/main`):**
>   - **✅ SAFE TO PULL NOW (`136/136` GB300 CUDA, `36/36` CPU, `0/0 B` spills, `[audit-pass]`):** `gb300_speedup_lab/gmoe_vs_latentmoe/moe_bench/kernels/{triton_grouped,triton_fullf,expert_ops,fused_router_sort,topk_select,reference}.py` *(incl. `reference.py` for CPU fallback/parity!)*, `moe_bench/layers/{moe_layers,routing}.py`, and `configs/t128_*_wake*.json`. **Keep `triton_grouped.py:258` UNCHANGED** (`dau_full` stays `f <= 128` for SwiGLU to avoid `sm_103a` spills; `F=192/256` SwiGLU uses the `24%`-faster chunked `BN=64` kernel!).
>   - **🛑 DO NOT PULL YET (Held Back for GB300 Wave-2 Audits):** `expert_normuon.py` (`2fc0289` overwrites FP32 owner masters on BF16 gather and reads counts pre-`all_reduce`), `opt_ema/` + `stacked_speedups.py` (`bb0530a` closing Astra P0 in `batched_trtri_lower_wave6`), `gmoe_fast/`, `gluon_tcgen05_moe.py`, and Wave-2 `moe_video/`.
> - **Phase Scope:** **Phase 1 (Gen 12A Hardware Gate)** is strictly scoped to **`G12-A` (`1.531B / 398.8M`) + `G12-B` (`2.741B / 400.9M`)** under Whole-Tensor FP32 Expert ZeRO-1 (`DDP8`). **`G12-D` (`IdZero`)**, **`G12-E` (`A1_fg`)**, and **`GP4 × DP2`** are fully specified in §4–§5 as **Phase-2 follow-ons** requiring dedicated micro-ablations and sign-off.
> - **Unmeasured at 400M Active on `walnut`:** All step-0 numerical moments are CPU Monte Carlo estimates; B300 latency, peak HBM, spills, and 8-rank VOS accuracy remain hardware-gate measurements.

---

## 1. Exact `G=4` Geometry, Step-0 Calibration & Phase-1 Candidate Ladder

Meta-device verification of live `corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_ic2_2048_l8` ([models.py:3694-3749, 6842](file:///home/catid/second/src/second_opt/vos/models.py#L3694-L3749)) confirms **`398,759,984` (`398.76M`) trainable parameters**:
- **Dense Trunk FFN (`8 × VOSMLP`, `D=2048, d_ff=7680` ReLU²):** `31,457,280` (`31.46M`) / layer × `8` = **`251,658,240` (`251.66M`)**.
- **Non-FFN (`stem + 8×(H/G/A mixers + norms) + mid_corr + IC2 decoder`):** **`147,101,744` (`147.10M`)** (fixed across every 1-var FFN swap).
- **Exact Sequence Layout (`[GMOE-P1-8]`):** `SlimB+IC2` sets `num_registers=4` AND `delta_num_anchors=4` ([models.py:3710-3711, 21541-21555](file:///home/catid/second/src/second_opt/vos/models.py#L21541-L21555)) → **`prefix_len = 8` clip-level prefix tokens** on `G`/`A` blocks (`32,800` tokens/rank at `mbs=4 T=8 512²`, `65,600` at `mbs=8`), while `H` blocks bypass the prefix (`32,768` / `65,536` tokens). `VideoGroupedMoE.forward` MUST preserve arbitrary input ranks (`2D [M, D]`, `3D [B, L, D]`, `5D [B, T, Hp, Wp, D]`).

### 1.1 `VideoGroupedMoE` (`G=4`, `d_g = 512`) Forward Equations & Router-Wakeup Invariants

$$z = \sqrt{G} \cdot \mathrm{RMSNorm}_{\text{frozen}}(W_{\text{proj}} x), \quad z = [z_1; z_2; z_3; z_4], \quad z_g \in \mathbb{R}^{512}, \;\; \sqrt{G} = 2.0$$
$$\ell_g = \mathrm{FP32}(z_g W_{\text{router}, g}^\top) \in \mathbb{R}^{N_{\text{slots}}}, \quad p_g = \mathrm{softmax}(\ell_g), \quad S_g = \mathrm{TopK}_{k'}(p_g + b_g)$$
$$y_g = \gamma \sum_{i \in S_g,\; i < N_{\text{real}}} p_{g,i}\, E_{g,i}(z_g) \;+\; \alpha_{\text{zero}} \cdot \gamma \Big(\sum_{i \in S_g,\; i \ge N_{\text{real}}} p_{g,i}\Big)\, z_g$$
$$\mathrm{GMoE}(x) = W_{\text{merge}}[y_1; y_2; y_3; y_4] + \mathrm{SharedFFN}(x)$$

1. **Frozen `RMSNorm · √G` (`norm_affine=False`):** Pins `RMS(z̃_g) = 2.000`. Adds `8 × 2,048 = 16,384` non-trainable stored elements (excluded from optimizer groups in §2.1!).
2. **`score="softmax"`, `norm_topk=False`, LongCat Eq. 4 `routed_scale = γ = N_slots / k'`:** Passed explicitly into `VideoGroupedMoE.__init__` (unlike `bd54035:model.py:155-181`, which mutated attributes post-init).
3. **`aux_coef = 0.0` + Proportional Bias Controller (`bias_mode="prop"`, `bias_rate=0.01`):** For Phase-1 arms (`N_zero == 0`), $\Delta b_{g,i} = 0.01 \cdot (1/N' - c_{g,i} / (k' T_{\text{global}}))$ (zero-sum across `N'` experts).
4. **FP32 Router Precision (`[GMOE-P2-3]`):** Run `inner_norm` and `router_w` matmul inside `torch.amp.autocast("cuda", enabled=False)`. Note `train_vos.py:7777` enables TF32 (`matmul_precision="high"`); keep TF32 acceptable for training throughput or optionally wrap router matmul in strict IEEE FP32 (`allow_tf32=False`) if auditing exact logit parity.
5. **Step-0 Calibrated Initialization (`[GMOE-P0-3]` Closure):**
   - `W_proj, W_merge ~ N(0, D^-1)` (`std = 0.0221`), `router_w ~ N(0, 0.02^2)`, `experts.w1, shared.fc1 ~ N(0, 0.02^2)`, `shared.fc2 ~ N(0, base_out_std^2)` where `base_out_std = 0.02 / sqrt(2 * L) = 0.005`.
   - **Critical calibration (`[GMOE-P0-3]`):** Under uncalibrated `experts.w2 ~ N(0, 0.005^2)`, `G12-A` lands at `Merged/Shared = 0.477×` (failing `[0.6, 1.5]`), while unscaled `G12-D` (`α_zero = 1.0`) blows up to **`33.72×`** (`merged = 3.6585` vs `shared = 0.1085`) because coherent identity terms add linearly onto `RMS = 2.0` `z_g`!
   - Initializing `experts.w2` with **`out_std_exp = 0.005 * w2_mult`** (and `α_zero = 0.020` on Phase-2 `G12-D`) locks **every arm right at `~1.00×` Step-0 `Merged / Shared` RMS** (verified via CPU Monte Carlo, `65,536` Gaussian-router group draws, `seed=42`, actual Top-8 selection, unit-RMS `x`):

| Arm (Phase) | `N_r + N_z` | `k'` (`K_e`) | `γ` | `F` (`I_s`) | `w2_mult` (`α_zero`) | **Trainable Total / Active** | Expert Params (`8L`) | **Step-0 `Merged / Shared`** (Uncal → **Cal**) | **Step-0 `pmax_0` / `H_0/H_max`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Ctrl** (Dense `SlimB+IC2`) | `—` | `—` | `—` | `ReLU² 7680` | `—` | **`398.8M / 398.8M`** | `0` | `—` | `—` |
| **G12-A (Phase 1 🏆)** | `128 + 0` | `8` (`8`) | `16.0` | `192` (`2176`) | **`2.00`** (`—`) | **`1.531B / 398.8M`** (`+0.00%`) | `1.208B` | `0.477×` → **`0.955×`** (`0.107 / 0.112`) | `0.0578` / `0.9176` |
| **G12-B (Phase 1 🏆)** | `256 + 0` | `8` (`8`) | `32.0` | `192` (`2176`) | **`1.65`** (`—`) | **`2.741B / 400.9M`** (`+0.53%`) | `2.416B` | `0.605×` → **`0.998×`** (`0.112 / 0.112`) | `0.0357` / `0.9270` |
| **G12-C (Phase 2)** | `256 + 0` | `8` (`8`) | `32.0` | `256` (`1664`) | **`1.25`** (`—`) | **`3.521B / 400.9M`** (`+0.53%`) | `3.221B` | `0.800×` → **`0.999×`** (`0.098 / 0.098`) | `0.0357` / `0.9269` |
| **G12-D (Phase 2 `IdZero`)** | `128 + 64` | `8` (`5.33`) | `24.0` | `256` (`2048`) | **`1.50`** (**`0.020`**) | **`1.929B / 385.1M`** avg *(dyn `-3.42%` avg / `+5.0%` peak)* | `1.611B` | `33.72×` → **`1.042×`** (`real 0.087, zero 0.073`) | `0.0435` / `0.9234` |
| **G12-E (Phase 2 `A1_fg`)** | `256 + 0` | `8` (`8`) | `32.0` | `256` (`1664`) | **`1.25`** (`—`) | **`3.521B / 400.9M`** (`+0.53%`) | `3.221B` | `0.800×` → **`0.999×`** | `0.0357` / `0.9269` |

6. **Blackwell Kernel & `AttnRes` Rules:**
   - **Keep `triton_grouped.py:258` unchanged** (`SwiGLU F ∈ {192, 256}` uses chunked `BN=64` `dau` with `0/0 B` spills; `dau_full` stays `f <= 128` for SwiGLU). Keep `W_merge` and `shared.fc2` on native **`cuBLASLt 2CTA`** BF16 (`nn.Linear`, `24 µs/layer`), and routed experts in **BF16** (`infer_wfmt="bf16"`; `fp8_linear.py:949-970` and `nvfp4_mlp.py:3191-3235` cleanly skip `VideoGroupedMoE`).
   - **`AttnRes` (`models.py:22169`, `attnres_triton.py:5398`):** Gate `phase2_merge_mlp` with `and isinstance(orig_blk.mlp, VOSMLP)` so `VideoGroupedMoE` routes directly through existing `phase2_merge` + `forward_mlp_delta_normed` (**zero edits to `attnres_triton.py`**!).

---

## 2. Production Partitioner, Optimizer & Whole-Tensor FP32 Expert ZeRO-1

### 2.1 Fixing the REAL Production Partitioner: `partition_vos_model` & `wrap_with_aux_adamw` (`[GMOE-P0-1]`, `[GMOE-P1-1]`, `[GMOE-GA-P1-1]`)

Live `train_vos.py:8372` calls **`partition_vos_model(raw_model)`** ([models.py:23992-24084](file:///home/catid/second/src/second_opt/vos/models.py#L23992-L24084)), NOT `partition_generic_model`. Four surgical fixes (`~45 LOC` total) close every optimizer-routing & 1-CUDAGraph defect:

1. **Emit 4 Dense MoE 2D Matrices in `partition_vos_model` (`models.py:23993`):**
   - Alongside `if isinstance(mlp, VOSMLP):`, add `elif isinstance(mlp, VideoGroupedMoE):` emitting `(mlp.proj, "proj")`, `(mlp.merge, "merge")`, `(mlp.shared.fc1, "shared.fc1")`, `(mlp.shared.fc2, "shared.fc2")` as `MatrixParamSpec`s under `f"{prefix}.mlp.{role}.weight"`.
   - Because all four carry `".mlp."`, they land automatically in `hyb_norokls_normuon_v3`'s **`NorMuon` (`mlp` bucket)** (never `0.030` OKLS!). As defense-in-depth, also add `".moe."` and `".gmoe."` to `mlp_tokens` in [optimizers/__init__.py:259](file:///home/catid/second/src/second_opt/optimizers/__init__.py#L259).
2. **Exclude Frozen Parameters (`inner_norm.weight`) from Optimizer Groups (`models.py:24042`):**
   - Skip `not p.requires_grad` inside the residual sweep while tracking `frozen_ids` so coverage verification asserts `(seen_ids | frozen_ids) == all_ids`! Without this, frozen `inner_norm.weight` (`grad=None`) enters `aux_no_wd` and permanently fails `all(p.grad is not None ...)` at [common.py:2001](file:///home/catid/second/src/second_opt/optimizers/common.py#L2001), breaking the 1-CUDAGraph `CautiousAdamW` flat fast step!
3. **Explicit Router & Expert Classification (`models.py:24050`, `VideoGroupedMoE._apply`):**
   - Do **NOT** use `_lr_scale` on experts (since `models.py:24050` forces `_no_weight_decay=True` on `_lr_scale`!). Instead, classify `mlp.router_w` and `(mlp.experts.w1, mlp.experts.w2)` explicitly inside `partition_vos_model` (AND re-attach `_tag_gmoe_params()` in `VideoGroupedMoE._apply()` to survive `to_empty()`, mirroring `MultiObjIDBank._apply` at `models.py:7533`).
   - Emit explicit `aux_router` group (`lr = base_lr = 3.0e-3`, `eps = 1e-16`, `weight_decay = 0.0`, `cautious = False`, `cautious_wd = False`) and `aux_experts` group (`lr = base_lr = 1.1e-3`, `eps = 1e-8`, `weight_decay = 0.018`, `cautious = True`, `cautious_wd = True` — exact live Gen 11 Gate control uses `aux_lr=1.2e-3, mlp_wd=0.0321, embed_wd=0.018`; Gen 11 Full uses `aux_lr=1.1e-3, mlp_wd=0.0186, embed_wd=0.026`).
4. **Preserve Explicit `cautious`/`cautious_wd`/`eps` & 1-CUDAGraph Flat Plan (`common.py:963-1002, 1796-1799, 3091-3096`):**
   - In `build_aux_param_groups` (`common.py:963-1002`), bucket by `(tag, eff_lr, eff_wd, eff_eps, eff_cautious, eff_cautious_wd)` and emit `"base_lr": eff_lr` on every group so `set_lr_scale` (`train_vos.py:1612`) scales `aux_router` and `aux_experts` cleanly through WSD warmup/decay.
   - In `build_hybrid_matrix_optimizer` (`common.py:3091-3096`), **stop overwriting explicit flags**:
     ```python
     caut = bool(g.get("cautious", not no_caut))
     g["cautious"] = caut
     g["cautious_wd"] = bool(g.get("cautious_wd", aux_cautious_wd and caut)) and (float(g.get("weight_decay", 0.0)) > 0.0)
     ```
   - In `CautiousAdamW._build_fast_plan` (`common.py:1797`), guard `use_cwd_p = grp_cwd and (p.ndim >= 2) and (float(group.get("weight_decay", 0.0)) > 0.0)` so 3D `router_w` (`cautious=False, wd=0.0`) stays inside the unified 1-CUDAGraph flat kernel (`plain_items`) without disabling 1-CG for all other aux params!

### 2.2 Whole-Tensor FP32 Expert ZeRO-1 (`~35 LOC` — Closes `[GMOE-GA-P0-1]` & `[GMOE-P0-2]`)

Rather than building unbuilt dim-0 tensor slicing (which breaks `CautiousAdamW`'s per-tensor alignment normalization at `common.py:1494` AND risks BF16 owner-master corruption), **exploit `L = 8` layers = `W = 8` B300 ranks directly**:

- **Storage Dtype:** Keep all `16` expert tensors (`blocks[0..7].mlp.experts.{w1, w2}`) as **standard FP32 `nn.Parameter`s**. `RoutedExperts.forward` (`bd54035:moe_layers.py:61-63`) casts `w1, w2` to BF16 on-the-fly under autocast. This preserves:
  1. `CautiousAdamW._build_fast_plan()` (`p.dtype == torch.float32`, `common.py:1786`),
  2. `BF16ZClipCppCommHook` (`ddp_bf16_zclip_hook.cu:264`, zero fallback on FP32 DDP buckets!),
  3. `ShardedPowerModelEMA` `_same_dtype` fused `_foreach_lerp_` (`ema_clip.py:746-775`).
- **100.0% Uniform Whole-Tensor Sharding Across 8 Ranks:**
  - Assign rank `r ∈ {0..7}` ownership of layer `r`'s `(w1, w2)`: **`1 × w1 + 1 × w2` per rank** (`rank_numel` is **100.00% identical** across all 8 ranks, `0` padding bytes, `0` dim-0 slicing, exact per-tensor `CautiousAdamW` alignment normalization!).
  - Register all `16` expert parameters into `ShardingPlan` (`sharding.owner_of[id(p)] = layer_idx % world_size`, `distributed.py:964-1000`):
    - `aux_experts` (`CautiousAdamW`) steps **only** this rank's 2 owned FP32 tensors (`1/8` of expert params → `1.0 B/param` for `m, v`!).
    - `ShardedPowerModelEMA` & sharded SWA automatically shard FP32 shadow buffers (`1/8` per rank) via `sharding.owner_of`!
    - `--save-fork-frac` / `--resume-from-fork` automatically discovers `aux_experts` inside `aux_opt` and persists owned FP32 moments + sharding owner map with strict presence validation on resume.
  - **BF16 `all_gather` strictly into `remote_params` (`r != self.rank`, matching `distributed.py:354`):** After `aux_opt.step()`, pack each rank's 2 owned updated tensors into BF16, run one `all_gather_into_tensor`, and unpack **ONLY into the `14` non-owned tensors (`r != self.rank`)**. **The owner rank's 2 authoritative FP32 masters are NEVER overwritten by BF16 values** — permanently eliminating the `2fc0289` `expert_normuon` P0 bug!

---

## 3. Reconciled `8× B300` HBM3e & Communication Budgets (DDP8 Whole-Tensor ZeRO-1 vs `GP4 × DP2`)

Hardware baseline (`#1116`, `NCCL_NVLS_ENABLE=0`): **`268.6 GiB` HBM3e/GPU**, **`400.8 GB/s` 8-GPU NVLink busbw**. Live Dense `SlimB+IC2` uses `~40–55 GiB/GPU`.

### 3.1 Exact Per-Rank Expert HBM Breakdown (`GiB/rank`, `1024^3`, FP32 Live Model)

| Budget Layer (Expert Params Only) | Bytes / Param | **G12-A (`1.21B`)** | **G12-B (`2.42B`)** | **G12-C/E (`3.22B`)** | **G12-D (`1.61B`)** |
|---|---:|---:|---:|---:|---:|
| **Whole-Tensor ZeRO-1 Core** (`FP32 w + FP32 g + m/8 + v/8 + 3×EMA/8`) | `10.5 B` | **`11.81 GiB`** | **`23.62 GiB`** | **`31.50 GiB`** | **`15.75 GiB`** |
| **+ DDP BF16 ZClip Scratch + Sharded `3×SWA/8`** (`+2.0 + 1.5 B`) | **`14.0 B`** | **`15.75 GiB`** | **`31.50 GiB`** | **`42.00 GiB`** | **`21.00 GiB`** |
| *(Contrast: Live Naive Unsharded FP32 + `3×EMA` + `3×SWA`)* | *`42.0 B`* | *`47.25 GiB`* | *`94.50 GiB`* | *`126.00 GiB`* | *`63.00 GiB`* |
| **Eval FP32 Weight Backup Peak** (`ema_clip.py:1236`, transient) | `4.0 B` | `+4.50 GiB` | `+9.00 GiB` | `+12.00 GiB` | `+6.00 GiB` |
| **Autograd Saved Preactivations** (`[T_tok·G·k', 2F]` BF16, `8L`) | — | `6.14 GiB` (`mbs=4`) / `12.29 GiB` (`mbs=8`) | `6.14 / 12.29 GiB` | `8.19 / 16.38 GiB` | `5.46 / 10.92 GiB` |
| **Total Peak Est. (`Base ~50 GiB` + Sharded Experts + Acts + Eval)** | — | **`~76–83 GiB`** (`<31%` HBM3e) | **`~97–104 GiB`** (`<39%`) | **`~112–120 GiB`** (`<45%`) | **`~83–89 GiB`** (`<33%`) |

*(Note: Standard non-fused routing also materializes `[T_tok, 4, N']` FP32 `probs` (`256 MiB` at `mbs=8, N'=256`, avoided via `fused_router_sort.py`). Under `bucket_cap_mb=96`, a single `G12-C` `w1` tensor (`1.0 GiB`) exceeds `96 MB` — PyTorch DDP places it cleanly in a single-tensor bucket; verify peak bucket scratch on GPU 0.)*

### 3.2 Exact Ideal Communication Payload Math (`400.8 GB/s` Busbw — Unmeasured Exposed Overhead Deferred to B300 Gate!)

- **Live DDP8 (`ddp_bf16_zclip_hook`) executes `AllReduce` (during bwd) + `AllGather` (post-step) = `3 × (7/8) W`** (NOT `RS+AG` `2 × (7/8) W`), and live `overlap_trunk_opt` defers `matrix_opt` (NOT `aux_opt`):
  - **Ideal Payload Time (`AR + AG` / `AG`-only post-step):**
    - `G12-A (1.21B)`: **`15.82 ms`** total payload (`10.55 ms` AR overlapped in bwd + **`5.27 ms`** post-step AG)
    - `G12-B (2.42B)`: **`31.65 ms`** total payload (`21.10 ms` AR + **`10.55 ms`** post-step AG)
    - `G12-C (3.22B)`: **`42.19 ms`** total payload (`28.13 ms` AR + **`14.06 ms`** post-step AG)
- **Phase-2 Group-Parallel (`GP4 × DP2`) Exact Payload (`[GMOE-P1-3]` Corrected `4×`!):**
  - Each rank keeps 1 group and sends **3** `[T_tok, 512]` BF16 slices per `all_to_all`: **`3 × 32,800 × 512 × 2 B = 96.09 MiB/rank/call`** (at `mbs=4 T=8 512²`). Across `8` layers × `4` exchanges (`z_g` dispatch + `y_g` gather in fwd + 2 bwd adjoints = `32` calls), serialized payload at `400.8 GB/s` is **`8.04 ms`** (plus DP2 expert AR+AG: `2.26 / 4.52 / 6.03 ms`, or `1.51 / 3.01 / 4.02 ms` with RS+AG).
  - **Crossover:** At `mbs=4` (`2,050` tok/expert at `N'=128`, `1,025` at `N'=256`; note `mbs=2, T=16` ALSO keeps `32,800` tokens!), **DDP8 Whole-Tensor ZeRO-1** wins cleanly for **Phase 1 (`G12-A / B`)** with zero distributed autograd/reducer changes, while **`GP4 × DP2`** becomes favorable at **`>= 3.5B` (`G12-C/E`) or `6B+`** where DDP8 post-step AG exceeds `14+ ms`.
- **Required Phase-2 `GP4 × DP2` Ownership Contract (`[GMOE-P1-4]`):** Before ever enabling `GP4 × DP2`, implement: (1) `WORLD` DDP reduction strictly for replicated params (`proj`, `merge`, `shared`, mixers); (2) `dp_pg`-only reduction for owned group `g`'s `router_w`, `experts.{w1,w2}`, and `[L, 1, N]` bias counts; (3) exact `1/4` origin-sum normalization matching the 8-origin mean; (4) unique-ownership global ZClip squared norm $\|g_{\text{rep}}\|^2 + \sum_{g=0}^3 \|g_{\text{own},g}\|^2$ (never quadruple-counting replicated norms or dropping 3/4 of experts!); and (5) all-rank group-gather for EMA/eval/checkpoints.

### 3.3 Packed `int64` `all_reduce`, `no_sync()`, & EMA/SWA/Soup Buffer Contract (`[GMOE-P1-6]`, `[GMOE-P1-7]`, `[GMOE-GA-P1-5]`)

1. **Exactly-Once Training-Forward Count Boundary:**
   - Allocate ONE persistent `packed_counts` tensor (`[L, G, N_slots]`, `int64`: `64 KiB` at `N'=256`; `192 KiB` for `G12-E` dense + `bg` + `fg` counts). Zero at step start.
   - Inside `VideoGroupedMoE.forward`, record `self.last_counts` **ONLY when `self.training and torch.is_grad_enabled()`** — preventing `eval_v3`, `ms640`, and **Recycled-Top2 `no_grad` Pass-1** (`models.py:22261`) from polluting load counts!
   - Accumulate `packed_counts[l].add_(layer.last_counts)` **once per micro-step at the outer boundary of each original training forward (before backward)** (zeroing skipped layers, avoiding double-counting under `use_reentrant=False` checkpoint recompute!).
   - Immediately after final backward, launch **one** `dist.all_reduce(packed_counts, op=SUM, async_op=True)` (overlapping with `optimizer.step_async`), wait before `update_bias_prop()`, fence before next forward, and zero `packed_counts` on skipped/non-finite steps.
2. **Fix Existing `train_vos.py:10862` `no_sync()` Bug for `grad_accum > 1` (`[GMOE-P1-6]`):**
   - Live `train_vos.py:10862` runs `out = model(...)` *outside* `with model.no_sync():` (`L11008-11016`). PyTorch DDP requires **both** forward and backward inside `model.no_sync()` on non-final microbatches. Fix before running any `grad_accum > 1` GMoE job!
3. **Unified Controller-Buffer Policy Across EMA / SWA / Shadow Soup / Offline Soup / Fork Resume (`[GMOE-P1-7]`):**
   - `route_bias` (`64 KiB` total!) is a `persistent=True` buffer. Extend `ShardedPowerModelEMA` (`ema_clip.py:737, 1236-1250`) and SWA to **shadow and swap `route_bias` (and `b_bg`/`c_fg` in Phase 2) with the exact same `sigma`/SWA weights as `parameters()`**! This keeps slow-EMA `router_w` and `route_bias` strictly time-aligned during online `eval_v3` / shadow soup AND matches offline `weighted_soup` (`model_soup.py:88-96`), which already averages all floating `state_dict` entries. Persist all controller buffers + owned expert optimizer states in `--save-fork-frac` with strict load assertions on resume.

---

## 4. Phase-2 Follow-On Contracts (`G12-D IdZero` & `G12-E A1_fg`)

Both arms are explicitly deferred from Phase 1 until `G12-A/B` pass the B300 hardware gate and these revised contracts pass dedicated CPU/GPU unit tests:

### 4.1 `G12-D` (`IdZero`: Identity Zero-Experts — Closes `[GMOE-GA-P0-2]`, `[GMOE-GA-P1-2]`, `[GMOE-P0-3]`, `[GMOE-P1-5]`)
1. **Separated Slot vs Real-Compute Indexing:** Allocate `RoutedExperts` strictly with `E_real = G * N_real = 512` real weights (`w1.shape[0] == 512`), while routing `[T, G, 192]` logits so backward preserves the exact coupled `192`-way softmax Jacobian. Decode `loc = flat_768.view(T, G, k') - (arange(G) * 192)[None, :, None]`, `is_zero = loc >= N_real`, and remap:
   ```python
   idx_ffn = torch.where(is_zero, E_real, (arange(G) * N_real)[None, :, None] + loc).reshape(T * G, k').to(torch.int32)
   ```
   - Pass `idx_ffn` to `expert_ops.py` (`idx_ffn == E_real` sentinel cleanly sets `dgate = 0` at `L350`). **Never pass `idx == E_real` into `fused_counting_sort_route_meta(..., num_experts=E_real)`** (`fused_router_sort.py:780` asserts strict `<`); pass `num_experts = E_real + 1` and slice `offs[:E_real]` (and never read unmasked `dgate_r[inv]` on sentinel rows!).
2. **Calibrated Identity Bypass Gain (`α_zero = 0.020`):** Compute `y = y_real + (alpha_zero * gamma * (gate_3d * is_zero).sum(-1).reshape(T*G, 1)).to(zdt) * zg_flat`. Locks step-0 `Merged/Shared = 1.042×` (instead of `33.72×`!) while retaining non-zero differentiable gradients on zero-expert gates (micro-ablate fixed vs learnable `alpha_zero` before full screen).
3. **Bounded Real-Only Proportional Bias (`update_lossfree_bias_prop_idzero`):** Update ONLY `bias[:, :N_real].add_(rate * (ke_over_k / N_real - frac[:, :N_real]))`, explicitly zero `bias[:, N_real:].zero_()`, and **clamp mean real bias to `[-1.0, 1.0]`** (preventing integral windup on empty synthetic clips!).

### 4.2 `G12-E` (`A1_fg`: `24 BG + 8 FG` Frame Selection — Closes `[GMOE-GA-P1-3]`, `[GMOE-P1-8]`, `[GMOE-P1-9]`, `[GMOE-P1-10]`)
1. **Supplied-Subset Router Op (`[GMOE-P1-9]`):** Because `bd54035`'s `_gmoe_fs_route_fwd_op` computes uniform `active_experts` internally as an *output*, expose a dedicated `gmoe_fs_custom_active_fwd` wrapping `_gmoe_fs_stats_kernel` + `_gmoe_fs_token_kernel` + `_gmoe_fs_autograd_bwd(has_dpmean=False)` that accepts an externally constructed `[B*T, G, 32]` subset.
2. **Explicit Clip-Prefix & Causal Streaming Contract (`[GMOE-P1-8]`):** Pass `(B, T, Hp, Wp, prefix_len)` (`prefix_len = 8` on `G`/`A` blocks, `0` on `H` blocks). Exclude `[:, :prefix_len]` from spatial `pbar`/`s_fg` reductions, and route prefix tokens strictly via **frame `0`'s `M=32` subset** (strictly causal and compatible with `T_window = 2..W` streaming!).
3. **Strict `[0, 1]` `K=3`-Safe `P_fg` Cue (NEVER `mid_salience_map`!):**
   - `mid_salience_map` (`models.py:20165`) has a `+0.25` background floor (`98.1%` BG mass on `0.4%` FG frames — **strictly forbidden**!).
   - Use ONLY detached `P_fg ∈ [0, 1]`: `t=0` binary `prompt_mask` (all layers), and on `t >= 1` layers `L4..L7`: `p_mid = torch.sigmoid(mid_mask_logits.detach()).view(B, K, T, P).masked_fill(~valid_objects[:, :, None, None], 0.0).amax(dim=1)`.
4. **Top-Tail Mean (Replaces Broken `spatial_p95`!) & Eligible-Only `c_fg` (`[GMOE-P1-10]`):**
   - At `P = 1024`, `spatial_p95` (51st-largest entry) returns **`0.0`** on a median `0.49%` (`5`-patch) FG specialist! Replace with **`top_tail_mean(p_t, K_tail=8)`** (mean of top-8 spatial patches per expert via `torch.topk(..., k=8)` — branchless, zero-sync, fires strongly even on `1–5` FG patches!).
   - When `sum_p P_fg(q_t) < 1e-4` (e.g., `L0..L3` at `t >= 1` or unprompted distractors), **renormalize weights to `1.0 * top_tail_mean`** (avoiding `0.5×` scale drop against `c_fg`).
   - Update `c_fg` **strictly over the `232` eligible experts (`∉ M_bg`)** per frame with target `8 / 232` and clamp `|c_fg| <= 1.0` (preventing bias windup on persistent BG experts!).
5. **Streaming Inference Weight Packing (`[GMOE-P1-9]`):** Pre-pack BF16 inference banks (or gather `M=32` experts *before* FP32→BF16 cast — never cast all `768 MiB/layer` FP32 weights under autocast!), and benchmark true `T_window = 2..W` streaming `ms/frame` rather than assuming `0.55B` latency equivalence a priori.

---

## 5. Phase-1 Pre-Flight Gate & 1-Var Rollout Plan (`8× B300`, Zero Confound)

1. **Pre-Flight CPU + 1-GPU / 8-GPU Unit Gate:**
   - **Partitioner & 1-CG Test:** Assert `create_vos_optimizer` puts `{proj, merge, shared.fc1, shared.fc2}` in `NorMuon` (`mlp` bucket), excludes frozen `inner_norm.weight`, puts `router_w` in `aux_router` (`lr=3e-3, eps=1e-16, wd=0, cautious=False, cautious_wd=False`), puts `experts.{w1,w2}` in sharded `aux_experts` (`1×w1 + 1×w2` per rank), AND asserts `aux_opt._fast_plan is not None` (1-CUDAGraph active!).
   - **Numerical & Kernel Gate:** FP64 `gradcheck` against an all-FP64 fixed-margin oracle + parity vs production BF16/FP32; `0/0 B` Triton spills at `512² T=8 mbs=4/8`; step-0 `RMS(z̃_g) = 2.000 ± 0.01` and `Merged/Shared` within `±15%` of calibrated target (`0.955×` `G12-A`, `0.998×` `G12-B`); `100`-step wakeup smoke confirming **`pmax` rises strictly above step-0 `pmax_0`** (`0.058` / `0.036`) and `H / H_max` drops cleanly below `H_0 / H_max` (`0.918` / `0.927`) across `L0..L7`; 8-rank bit-exact `route_bias` equality and owner FP32 master invariance after BF16 `all_gather`.
2. **Gen 12A — Phase-1 `120 s` 3-Arm 1-Var Screen (DDP8 Whole-Tensor FP32 ZeRO-1, Pinned Gen 11 Winner Control, `seed=42`):**
   - `g12a_0_ctrl`: Dense `SlimB+IC2` (`398.8M`, pinned Gen 11 Gate HPs `lr=0.030, mlp_wd=0.0321, aux_lr=1.2e-3, embed_wd=0.018`).
   - `g12a_1_gmoe_1p5b`: **`G12-A`** (`1.531B / 398.8M`, `N'=128, k'=8, F=192, I_s=2176, γ=16, w2_mult=2.0, aux=0, prop u=0.01`).
   - `g12a_2_gmoe_2p7b`: **`G12-B`** (`2.741B / 400.9M`, `N'=256, k'=8, F=192, I_s=2176, γ=32, w2_mult=1.65, aux=0, prop u=0.01`).
   - **Pass Gate:** Clean router wakeup across `L0..L7` (`0%` dead experts, `maxvio < 0.25`), measured B300 HBM/comm matching §3, and positive iso-time `val_loss` / `J&F` trend vs Dense control → promote winner(s) to **`600 s` full + 325-video streaming eval** before opening Phase 2 (`G12-C/D/E` + `GP4 × DP2`).
