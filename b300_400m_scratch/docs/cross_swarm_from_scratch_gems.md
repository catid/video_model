# Cross-Swarm Read-Only Audit: 100%-From-Scratch Engineering Gems (`hyena_attn_128m` → `b300_400m_scratch`)

**Author:** `video-arch-scout` (`#573` Item 2 — CPU-only read-only audit; zero GPU usage; zero edits to `src/` or `scripts/`)  
**Audited Source:** `/home/catid/second/.cache/video_model_repo/hyena_attn_128m/` (`OPTIMIZATION_REPORT.md`, `ARCHITECTURE_MATRIX.md`, `reports/RESEARCH_LOG.md`, `src/train_distill.py`, `src/optim/{muon,ema,eval_utils}.py`, `src/models/{st_blocks,video_backbones,components,temporal_mem_attn,base_vos,distill_vos_models}.py`)  
**Compliance:** Strictly **100% from-scratch** (`external/autolabel_video/AGENTS.md`) — all SAM-2.1 / DINOv2 distillation code, losses, projectors, and weights were ignored completely. Every item below is pure systems, optimizer, schedule, architecture, or evaluation engineering.

---

## 1. Master Actionable Delta Table (Only What We Don't Have or They Did Cleaner/Faster!)

| Priority | Concrete 100%-From-Scratch Gem | Source in `hyena_attn_128m` | Exact Target in OUR Codebase | Why It Matters / Concrete Gain | Est. LOC |
|---:|---|---|---|---|---:|
| **A1** | **In-Place `mod.compile()` + Exact Method Target (Zero `_orig_mod.` Mutation!)** | `src/train_distill.py:1022-1037` | `src/second_opt/vos/models.py:3345-3350` | Replaces `setattr(self, attr, torch.compile(mod))` (which mutates parameter names to `stem._orig_mod.*`!) with in-place `mod.compile(mode=mode, dynamic=dynamic)` (and compiles `.forward_clip` if `forward` is bypassed) — zero `state_dict` key drift! | `~6` |
| **A2** | **Raise ALL 3 Dynamo Limits (`recompile_limit=64`, `cache_size_limit=64`, `accumulated_cache_size_limit=512`)** | `src/train_distill.py:984-1001` | `src/second_opt/vos/train_vos.py:2400` | Today we only set `cache_size_limit = 64`; missing `recompile_limit` & `accumulated_cache_size_limit` causes silent eager fallbacks across heterogeneous `drop_path_prob` blocks & 3-stage ProgRes (`256²→384²→512²`)! | `~5` |
| **A3** | **`_preserve_training_caches(model)` Snapshot/Restore Across Validation** | `src/optim/eval_utils.py:200-245` | `src/second_opt/vos/train_vos.py:1321` | We already have `set_stance("force_eager")` (`train_vos.py:1321`), but do NOT snapshot/restore `_DFT_CACHE`, `_SPATIAL_2D_DFT_CACHE`, `_CONV1D_T_DIAG_CACHE` (`hyena_nd.py:69,180,311`) & `_rope_tables` (`attention_3d.py`, `gdn2.py`) — prevents cache bloat & post-val recompile cliff (`+11.4 GB` / `-12%` in their audit!). | `~25` |
| **A4** | **Auto-Disable `DDP(static_graph=True)` Whenever `no_sync()` Is Active (Latent Crash Bug Fix!)** | `src/train_distill.py:1106-1123` | `src/second_opt/vos/train_vos.py:2418, 3213` | PyTorch DDP `static_graph=True` + `model.no_sync()` (`grad_accum > 1` or `--profile-allreduce-every`) crashes with `reducer.cpp: expect_autograd_hooks_`! Our `train_vos.py:2418` passes `static_graph=bool(args.static_graph)` unconditionally; guard with `and not will_use_no_sync`! | `~4` |
| **A5** | **Eval-Mode Static SIREN+Mask FFT Filter Cache (`1.21×–1.39×` Faster Eval Hyena!)** | `src/models/st_blocks.py:91-148, 327-358`, `base_vos.py:155-180` | `src/second_opt/vos/hyena_nd.py`, `train_vos.py` (`PowerModelEMA.swap_in`) | Today we cache DFT trig tables, NOT the `eval()` SIREN MLP + Gaussian mask filter kernels — recomputing them `~240×` per Dual-Val pass! Caching `k_spatial`/`k_temporal` (auto-cleared on `train(True)` & `EMA.swap_in()`!) eliminates `99.5%` of eval SIREN+mask overhead on fixed `512²` Dual-Val (`<1e-5` parity)! | `~40` |
| **A6** | **Single-Sync Symmetric DDP Finite Guard (`all_reduce(MIN)` on Loss & Grad Norm)** | `src/train_distill.py:1830-1834, 2136-2145` | `src/second_opt/vos/train_vos.py:3235-3265` | Catches asymmetric single-rank NaN loss OR grad norm in 1 scalar `int32` `all_reduce(MIN)` so all 8 B300 ranks skip cleanly together instead of diverging/hanging DDP! | `~10` |
| **B1** | **`Late-Tail SWA` (`swa_85` / `swa_90`, Exact FP32 Online Mean + Pre-Window Hygiene)** | `src/optim/ema.py:104-107, 168-180, 411-419` | `src/second_opt/vos/train_vos.py:311-432` | Won `9+` runs in R7–R9 (`+0.15` to **`+1.96` DAVIS**!), fixing `swa(0.65)` plateau drag. For our final-eval-only `600 s` runs, lazy-allocate FP32 shadow at `progress >= 0.85/0.90` (`0.00 ms` first `85%`, `<0.15 ms` last `15%`, **`0.0%` MXFP8 contamination** on `swa_90`!). | `~35` |
| **B2** | **`cosWSD(0.30–0.35)` + Non-Zero Step-0 Warmup Floor + Low WD (`attn_wd→0.008`) + Higher `aux_lr` (`1.35e-3`)** | `src/train_distill.py:873-936`, `RESEARCH_LOG.md` R8–R9 | `scripts/run_vos_study.py` specs (`0 LOC` in `train_vos.py`!) | R8–R9 proved `cosWSD(0.35)` (`+2.58`), low WD (`+2.64 / +4.13 MOSE`), and higher AdamW LR (`+2.44 / +5.13 MOSE`). See §2 for exact `Λ_eff` & `min_dim` mapping onto our `NorOKLS`/`aux_conv_normuon` stack! | `0` (`~4` for `min_dim=32`) |
| **C1** | **Centered `2j + 0.5` Spatial RoPE for `kv_stride=2` (`AsymKV-FA3D` Upgrade!)** | `src/models/st_blocks.py:976-983, 998-1010` | `src/second_opt/vos/attention_3d.py:746-800` | Exact centered `spatial_stride=2.0, spatial_offset=0.5` + odd-`(H,W)` padding for `2×2` pooled KV tokens — drops straight into `@arch-critic`'s `AsymKV-FA3D` (`-18 to -21 ms`)! | `~12` |
| **C2** | **Zero-Graph-Break `torch.compiler.is_compiling()` + Single Hoisted `.cpu().tolist()` Pattern** | `src/models/temporal_mem_attn.py:301-306, 438-455` | Future `MemAttn` / `MFBank` / `CutieDRM` / `IterCorr` T-loops | Under compile, force static branch + `torch.where` (`0` graph breaks, `fullgraph=True` verified!); under eager streaming, hoist ALL per-frame flags across `T` into ONE `.cpu().tolist()` before the T-loop (zero per-frame `.item()` stalls!). | Pattern (`~15`) |
| **C3** | **Lightweight Occlusion-Protected Write Gate + `16` Compact Object Pointers (`0.04 MB/obj`) + Stride Modulo Fix** | `src/models/temporal_mem_attn.py:742-755, 856-873, 948-1037` | Gen 7 `GDN2` / `MFBank` / `CutieDRM` | Harvest the ultra-cheap occlusion pieces of `MemAttn-v2` WITHOUT its heavy 4-layer cross-attn cost: `occ_gate` scaling value writes + freezing sensory state (`0.2 + 0.8*occ`), `fg_peak >= 0.20` write guard, compact `[D]` object pointers, and `write_tick = step_idx // eff_stride` modulo fix! | `~45` (Gen 7) |
| **C4** | **Zero-Init `reg_to_patch` Context Gate + Dual-Base `reg_rope_base=100.0` (`2×2` Registers)** | `src/models/video_backbones.py:374-375, 404-405`, `st_blocks.py:789-803` | `src/second_opt/vos/models.py` (Gen 7 isotropic trunks) | Guarantees 100% of register params receive clean gradients on the final block (zero unused DDP params under `static_graph=True`) while matching NVIDIA ViT-5 dual-base register RoPE. | `~10` |
| **C5** | **Deterministic Greedy Min-Load LPT Video Sharder + Frame-by-Frame Native Upsample** | `src/optim/eval_utils.py:67-88, 129-147` | `src/second_opt/vos/data.py`, future streaming eval | Sorts variable-length videos by descending `T * K` into min-load rank bins (deterministic tie-break) + upsamples long native-res clips frame-by-frame to cap VRAM on `100+`-frame `LVOS v2`/`MOSE` clips. | `~25` |

---

## 2. Deep-Dive Audit Across All 4 Requested Pillars

### Pillar 1 — Regional `torch.compile`, Cache Snapshot/Restore, & DDP/Val Guards

1. **Exact Regional Compile Mechanism (`src/train_distill.py:984-1071`):**
   - **Why their `+42–48%` / `-25..35 GB` gain happened:** Their baseline ran eager `RMSNorm`, eager `GELU+GRN` MLPs, eager `3D-RoPE`, eager `SimpleFPN`, and eager loss. Wrapping each repeated block, neck, mask encoder/decoder, and fixed-shape propagator conv (`key_enc`, `query_enc`, `sensory_gru`, `sensory_fuse`) individually via **`mod.compile(mode="default", fullgraph=False, dynamic=False)`** fused `>85%` of FLOPs without unrolling the `T=8` memory loop into a `10,000`-node monolithic graph (`145–232 s` cold compile vs `>374 s` timeout!).
   - **3 Specific Implementation Details Cleaner Than Ours:**
     1. **In-place `mod.compile(...)` instead of `setattr(self, attr, torch.compile(mod))`:** Our `BaseVOSModel.compile_regions()` (`models.py:3350`) replaces attributes with `OptimizedModule`, mutating `named_parameters()` keys to `stem._orig_mod.*`. In-place `mod.compile(...)` compiles `mod.forward` cleanly with **zero `state_dict()` key mutation**!
     2. **Exact-Method Check (`type(mod).forward is nn.Module.forward and hasattr(mod, "forward_clip")`):** Calling `blk.compile()` is a silent no-op if the parent invokes a custom method (`blk.forward_clip`, `_compute_gates_and_salience`, etc.) instead of `__call__`! Always verify the exact called method when compiling any submodule in `models.py` / `gdn2.py`.
     3. **All 3 Dynamo Limit Knobs (`train_distill.py:996-1001`):**
        ```python
        cfg.recompile_limit = max(int(cfg.recompile_limit), 64)
        cfg.cache_size_limit = max(int(cfg.cache_size_limit), 64)
        cfg.accumulated_cache_size_limit = max(int(cfg.accumulated_cache_size_limit), 512)
        ```
        Our `train_vos.py:2400` currently sets only `cache_size_limit = 64`!
2. **Variable-Resolution Validation Guard (`eval_utils.py:103-109, 200-245`):**
   - They wrap inference in `torch.compiler.set_stance("force_eager")` (which we ALREADY have at `train_vos.py:1321`!) **AND** wrap the entire eval inside **`_preserve_training_caches(model)`** (`eval_utils.py:200-245`), which snapshots & restores `mod._buffers["grid_cache"]`, `L_cache_per_axis`, `_BLOCK_CAUSAL_MASK_CACHE`, and `_SPATIAL_ROPE_ANGLES_CACHE`. Without this, variable-aspect validation enlarged `grid_cache` and evicted training-shape keys, triggering a **`+11.4 GB` VRAM / `-12%` throughput post-val recompile cliff**!
   - **Direct Action for Us:** Mirror `_preserve_training_caches` around `evaluate_vos_validation()` (`train_vos.py:1321`), snapshotting/restoring `hyena_nd.py`'s `_DFT_CACHE`, `_SPATIAL_2D_DFT_CACHE`, `_CONV1D_T_DIAG_CACHE`, plus `attention_3d.py` / `gdn2.py` `_rope_tables` and any model `_grid_cache` / `_rope_cache`.
3. **Hard-Won Blackwell Compiler/DDP Pitfalls (Matches & Protects Our Stack):**
   - **`DDP(static_graph=True)` + `model.no_sync()` Crash (`train_distill.py:1106-1123`):** Triggers `reducer.cpp: expect_autograd_hooks_ INTERNAL ASSERT FAILED` whenever `grad_accum > 1` (or `--profile-allreduce-every`). Fix our `train_vos.py:2418` to gate `static_graph = bool(args.static_graph) and not will_use_no_sync`!
   - **Avoid `mode="reduce-overhead"` (CUDAGraphs)** (crashes on multi-frame VOS backward overwrite), **`mode="max-autotune-no-cudagraphs"`** (`>600 s` compile timeout), **`QuACK RMSNorm`** (`8+ min` CuTeDSL JIT hang on variable-aspect val), and **`subq_ops_fused` above `16×16`** (`CUDA error 1`, `99 KB` smem ceiling).
   - **Global `channels_last=True` hurt them `-0.7% to -1.5%` (`OPTIMIZATION_REPORT.md:51`):** Validates our choice to restrict NHWC strictly to high-res `Conv2d` stems/decoders (`enable_channels_last_conv`), never the trunk!

---

### Pillar 2 — `Late-Tail SWA`, `cosWSD`, `muon_include_conv1x1`, Low WD & Higher Non-Muon AdamW LR

1. **`Late-Tail SWA (swa_85 / swa_90)` (`src/optim/ema.py:104-107, 168-180, 411-419`):**
   - Tracks `swa_85` (`start_frac=0.85`) and `swa_90` (`start_frac=0.90`) inside the same `MultiEMATracker` using FP32 shadow buffers + fused `torch._foreach_lerp_(dst, src, 1.0 / n)`.
   - **Clever Detail in `ema.py:170-177`:** Before `progress >= start_frac`, if periodic mid-run validation is enabled, it mirrors live weights (`num_updates=0`) so early val never evaluates step-0 random init. For our `600 s` final-eval-only runs, **lazy-allocating the FP32 shadow ONLY once `progress >= start_frac`** makes `Late-Tail SWA` literally **`0.00 ms` & `0.0 GB`** for the first `85%` of training (`<0.15 ms/st` for the last `15%`), while giving **`swa_90` `0.0%` MXFP8 contamination** (averaging strictly inside our `[90%, 100%]` pure-BF16 cooldown)!
   - **Pointer-Preserving `apply_shadow` (`ema.py:294-321`):** Calls `model.clear_static_filter_cache()` on BOTH enter AND exit — essential once we add static filter caching (Gem A5)!
2. **`cosWSD(0.30–0.35)` (`src/train_distill.py:873-936`):**
   - Exact formula `min_lr_ratio + 0.5 * (1 - min_lr_ratio) * (1 + cos(pi * decay_p))` over `[1 - wsd_decay_frac, 1.0]`. **Already implemented (`0 LOC`)** in our `train.py:lr_multiplier` (`--wsd-decay-type cosine --wsd-decay-frac 0.30..0.35`), and `@opt-theorist`'s `transfer_opt_schedule_audit.md` verified `cosWSD(0.30, min=0.00)` matches `sqrtWSD(0.22)`'s exact `E[m²]` (`0.7592` vs `0.7650`) while cooling the final `5%` BF16 valley `3.55×`!
   - **Small Clean Detail (`train_distill.py:908`):** Clamps warmup floor to `max(min_lr_ratio, p / warmup_frac)` so step `0` (compile warmup) never takes a `0.0`-LR step.
3. **`muon_include_conv1x1` (`src/optim/muon.py:120-152, 370-404`) vs OUR `aux_conv_normuon` (`src/second_opt/optimizers/common.py:997-1028`):**
   - **Where We Are ALREADY Ahead:** Their `muon_include_conv1x1` (`+0.78` 5-ds / `+2.93` MOSE / `-0.0117` flicker in R8!) only promotes `1×1` `Conv2d` (`shape[2]==1 and shape[3]==1`, reshaped `[C_out, C_in]`) and skips all `3×3` convs. Our `aux_conv_normuon` (`common.py:997-1028`) ALREADY promotes **both `1×1` AND `3×3` hidden convs (`36` tensors = `7.97M` params)**!
   - **Subtle Gap Worth Auditing (`min_dim = 64` vs `16`):** `common.py:1026-1028` requires `min(c_out, c_in * kh * kw) >= 64` (and `min(m, n) >= 64` for 2D), leaving narrow `32`-channel hidden `1×1` convs/bottlenecks (including future `SobelS4PixelShuffle4x` `32`-ch layers!) in `C-AdamW`, whereas `muon.py:149-151` promotes down to `min_dim = 16`. Testing `min_dim = 32` for `1×1` convs in `common.py:1026` is a clean 2-LOC follow-up.
   - **Clean Batched Cast (`muon.py:395-401`):** Casts stacked `[N_bucket, M, N]` orthogonalized output to `p.dtype` in ONE kernel before `.unbind(0)` + `torch._foreach_add_` instead of `N` per-tensor casts.
4. **Low WD (`0.01` vs `0.05`) & Higher Non-Muon AdamW LR (`4.5e-4 → 7.5e-4`, `RESEARCH_LOG.md` R9):**
   - R9 confirmed `+2.64` 5-ds / `+4.13` MOSE from `wd=0.01` (fixing their high-LR Muon `Λ_eff = 1.70 → 0.34` over-decay!) and `+2.44` 5-ds / `+5.13` MOSE from `adamw_lr=7.5e-4` (exact zero-confounder `loki_a` match!).
   - As proven in `@opt-theorist`'s `transfer_opt_schedule_audit.md`, this maps cleanly onto our `hyb_v2/v3` stack as **`attn_wd: 0.015 → 0.008`** (`NorOKLS` `Λ_eff: 0.48 → 0.26`), **`mlp_wd: 0.043 → 0.015`**, and **`aux_lr: 9.0e-4 → 1.35e-3`** (safe now that `7.97M` convs are isolated in `aux_conv_normuon`!).

---

### Pillar 3 — `3:1 HHHA` Isotropic ViT-5, `SimpleFPN`, HyenaND-2D1D, & Zero-Graph-Break `MemAttn-v2`

1. **Eval-Mode Static SIREN+Mask FFT Filter Caching (`st_blocks.py:91-148, 327-358`, `base_vos.py:155-180`):**
   - **Biggest Pure-Speed Architecture Gem We Don't Have (`1.21×–1.39×` eval speedup!):** Every `CKConvND` & `CausalTemporalHyena1D` caches its evaluated `(SIREN + GaussianMask)` kernel tensor keyed by `(spatial_dims, device, dtype)` ONLY when `not self.training and _static_filter_cache_enabled`.
   - Crucially, `BaseDistillVOS.train(True)` (`base_vos.py:176-179`), `MultiEMATracker.apply_shadow()` (`ema.py:315,321`), and per-video variable-res eval (`eval_utils.py:130-132`) all call `clear_static_filter_cache()` automatically so stale weights or multi-res VRAM leaks are impossible!
   - **Direct Adaptation for Our `hyena_nd.py`:** On our fixed `512×512` Dual-Val (`32×32` trunk grid, `~240` batches across `4–6` EMA/SWA passes), caching both `k_spatial` (and its pre-transformed RFFT2 spectrum `kr, ki`!) and `k_temporal` once per model inside `HyenaND3D` skips `99.5%` of all eval SIREN MLPs + Gaussian masks + kernel FFTs (`~40 LOC`, `< 1e-5` bit-exact parity)!
2. **Centered `2j + 0.5` Spatial KV-Pooling RoPE (`st_blocks.py:976-983, 998-1010`):**
   - For `kv_stride = 2` (`2×2` depthwise strided `Conv2d` + `RMSNorm` before `kv_proj`), they compute pooled key RoPE coordinates at exact cell centers **`pos_k = arange(Hk) * 2.0 + 0.5`** (`spatial_stride=float(kv_stride), spatial_offset=0.5*(kv_stride-1)`) with automatic odd-`(H,W)` right/bottom padding — drop this exact formula into `@arch-critic`'s `AsymKV-FA3D` (`attention_3d.py`)!
3. **`3:1 HHHA` Isotropic ViT-5 + `SimpleFPN` + Zero-Init `reg_to_patch` (`video_backbones.py:260-464`, `components.py:173-252`):**
   - **Empirical Validation (`RESEARCH_LOG.md` R6–R9):** Switching isotropic ViT-5 from `1:1 (HA)` to **`3:1 (HHHA)`** (`vid_vit5_hhha_3d_iso_128m`) beat `vid_hhha_st_heavy_128m` by `+3.08` 5-ds in R6 while running `+19–23%` faster and `-13 GB` leaner (`52.5G` vs `65.5G`), directly reinforcing our **`2H:4GDN2:2A` (`H-G-G-A × 2`)** `3:1` trunk!
   - **Register Gradient Hygiene (`video_backbones.py:374-375, 404-405`):** Zero-init `self.reg_to_patch = nn.Linear(D, D, bias=False)` adds `reg_ctx = reg_to_patch(regs.mean(dim=2))[:, :, None, None, :]` into spatial tokens before `final_norm`, ensuring 100% of register params stay active in `DDP(static_graph=True)`, paired with `reg_rope_base = 100.0` (`st_blocks.py:789-803`) on `2×2` register grids.
   - **Note on `SimpleFPNNeck` (`components.py:173-252`):** Uses pure `ConvTranspose2d(k=2, s=2)` (`1/16→1/8→1/4`) — **however, their `SimpleFPNNeck` still uses `nn.GroupNorm` (FP32 promotion leak!)**, whereas `components.py:29-46` shows they already wrote BF16-preserving `LayerNorm2d` for `ConvNeXtBlock2D`. Our `@arch-critic`'s **`RMSNorm2D` returning BF16 + `SobelS4PixelShuffle4x`** is strictly faster and leaner for our `512²` from-scratch VOS!
4. **Zero-Graph-Break `MemAttn-v2` Patterns Worth Harvesting (WITHOUT Its Heavy 4-Layer Cross-Attn Overhead!):**
   - **Exact Zero-Graph-Break Pattern (`temporal_mem_attn.py:301-306, 438-455`):**
     ```python
     if torch.onnx.is_in_onnx_export() or torch.compiler.is_compiling():
         any_prompt_per_t = [True] * t          # 0 graph breaks, masked via torch.where!
     else:
         flags_cpu = torch.stack([hp_valid.any((0, 2)), non_p.any((0, 2))]).cpu().tolist()  # 1 sync for entire T-loop!
     ```
     Verified `0` graph breaks under `torch._dynamo.explain` & `torch.compile(fullgraph=True)`!
   - **Ultra-Cheap Occlusion Mechanisms for Gen 7 (`temporal_mem_attn.py:742-755, 856-873, 948-1037`):**
     - **Differentiable occlusion write modulation:** `v_write = (0.25 + 0.75 * occ_gate) * v_raw + (1 - occ_gate) * occ_null_val` and sensory freeze `h_next = h_prev + (0.2 + 0.8 * occ_gate) * (h_cand - h_prev)`.
     - **Hard visibility write gate (`fg_peak >= 0.20` or bank empty):** Prevents fully occluded frames from overwriting long-term slots with background noise (pure GPU `torch.where`, zero `.item()` syncs!).
     - **Compact mask-weighted `[D]` object pointers (`_extract_obj_pointer`, `0.04 MB/obj`):** `16` long-horizon pointers spanning `30+` frames at virtually zero FLOPs/VRAM — natural upgrade for our `GDN2` / `MFBank` / `CutieDRM` on `LVOS v2`!
     - **Stride Modulo Bugfix (`write_tick = state.step_idx // eff_stride`):** Fixes even `mem_update_stride=2` starving `write_tick % 2 == 1` cadence writes!

---

### Pillar 4 — Fast GPU `F.conv2d` Contour-F & LPT Eval Sharding (`src/optim/eval_utils.py`)

1. **GPU `F.conv2d` Contour-F:** Both swarms independently use GPU FP32 `F.conv2d` contour-F (zero CPU scipy!). Our `@recipe-researcher`'s Pillar 1 blueprint (`docs/speedup_data_eval_curriculum.md`: `gt_cache`, closed-form scalar bypass for 7 binary gates, delta-skip single packed `F.conv2d`, GPU-resident accumulator cutting `17,280 → 1` D2H syncs) is **strictly faster** for our 18-sweep Dual-Val.
2. **Deterministic Greedy Min-Load LPT Sharding (`eval_utils.py:67-88`, `20 LOC`):**
   - Sorts videos by `(-num_frames * num_objects, idx)` and assigns each to `min(range(world_size), key=lambda r: (rank_loads[r], r))`. Keep strided sharding (`range(rank, n, world_size)`) for our uniform `T=8` memmaps, and drop in `assign_videos_lpt` verbatim when we add variable-`T` full-video `DAVIS17`/`MOSE`/`LVOS v2` streaming eval!
3. **Preload-Once Multi-EMA Eval + Frame-by-Frame Native Upsample (`eval_utils.py:129-147, 383-386`):**
   - Preloads validation items once when `len(variants) > 1` (reinforcing `@recipe-researcher`'s `1.48 GB` rank-sharded val cache!), calls `clear_static_filter_cache()` per variable-res video, and bilinear-upsamples logits frame-by-frame to `(orig_h, orig_w)` to bound VRAM on `100+`-frame `1080p` clips.

---

## 3. Already Matched / Ahead in Our Codebase & Dead Ends Confirmed to Skip

- **Already Implemented in OUR Codebase (Zero Action Needed):**
  - Fast exact causal `F.conv1d` for `T <= 32` (`st_blocks.py:400-408`, `156×` faster than 1D cuFFT) → **ALREADY live** in `src/second_opt/vos/hyena_nd.py:5142-5152`!
  - `torch.compiler.set_stance("force_eager")` on validation → **ALREADY live** at `train_vos.py:1321`!
  - GPU FP32 `F.conv2d` contour-F → **ALREADY live** in `src/second_opt/vos/metrics.py:120-183`!
  - `1×1` + `3×3` conv orthogonalization (`aux_conv_normuon`) → **ALREADY broader** than their `muon_include_conv1x1` (`7.97M` vs `2.9M`), only worth checking `min_dim: 64 → 32`!
  - `cosWSD` schedule (`--wsd-decay-type cosine --wsd-decay-frac 0.30..0.35`) → **ALREADY live** (`0 LOC`)!
- **Dead Ends Independently Confirmed by Their 70-Run Campaign (DO NOT BUILD):**
  - `QuACK RMSNorm` (`use_quack=True`, 8+ min CuTeDSL JIT val hang), `subq_ops_fused` above `16×16` (`99 KB` smem CUDA error 1), `ConvStem` (`-4.96` vs clean `ViT-5 HHHA`), `MultiTapSimpleFPNNeck` (`-1.67` vs single-tap `SimpleFPN`), `ResFormer + FiLM` on `ConvStem` (`-5.0`), native 3D `torch.fft` (`-7.05` DAVIS), global `channels_last=True` (`-1.5%`), `reduce-overhead` CUDAGraphs, and `max-autotune-no-cudagraphs` (`>600 s` compile).
