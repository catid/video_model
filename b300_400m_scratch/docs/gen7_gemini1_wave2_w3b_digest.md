# `gemini1` Track 1 (Wave 3) & Track 2 (W1–W3B) Forensic Digest & `walnut` Drop-In Ranking

**Author:** `video-arch-scout` (`#641` Item 1 — CPU-only read-only audit; zero GPUs; zero edits to `src/`, `scripts/`, `tests/`, or `results_vos/`)  
**Audited Repo Snapshot:** `/home/catid/second/.cache/video_model_repo/` up to `e816af9` — specifically `2d1f9bc` (`DeltaTokCUDAGraph` + `sprint_champion_showdown.py`), `167c290` (`synthetic_t16/`), `89c1fcf` (`miras_yaad_ettt/`), `fe2d087` (`arm7..arm9` bisect), `3d0fb89` (`TrunkCUDAGraph` + `hyena_loss_wave3.py`), `fcd1b4d` (`DELTATOK_SPRINT_SHOWDOWN.md`), `2435222` (`cudnn_fp8_sdpa` + `nvfp4_fused_rmsnorm`), and `gb300_speedup_lab/RESULTS.md`.  
**Compliance:** Strictly **100% from-scratch** (`external/autolabel_video/AGENTS.md`) — zero SAM 2.1, zero DINOv2/v3, zero Ego4D/EPIC/AVA/HACS.

---

## 1. Executive Synthesis: Live Measured Results vs. Newly Landed Unbenchmarked Code

Separating **Dual-Val-proven results on `1× GB300`** from **unit-tested code landed in `167c290` / `2d1f9bc` / `89c1fcf` awaiting Dual-Val**:

### 1A. Proven `180 s` Iso-Time Dual-Val Winners (`598` Primary + `1,285` Custom, S7 Lossless, `0` Recompiles)

| Arm (`gb300_frontier_archs/`) | Steps (`180 s`) | `384² / 512²` ms | Peak VRAM | Best Pri Raw (`Δ`) | Pri `Occ@50` | Best Pri `HMM` (`Δ`) | Cust Macro / Micro (`Δ`) | `SA-V` / `LVOS` / `reapJ` | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `arm0_ctrl` *(Dense `2H:2G:4A`, orig `GN`)* | `1,200` | `120.1 / 171.8` | `54.08G` | `37.89%` (`—`) | `38.98%` | `39.23%` (`—`) | `62.81 / 63.31%` | `32.6 / 33.8 / 21.5` | Anchor |
| **`arm9_asymkv_only`** *(`AsymKV-FA3D` + orig `GN`!)* | `1,197` | `125.4 / 169.2` | `53.85G` | **`38.67%` (`+0.77`)** | **`39.79%` (#1)** | **`40.03%` (`+0.80`, #1!)** | **`63.13 / 63.57%`** (`+0.31/+0.26`) | `33.5 / 34.4 / 21.5` | **#1 SINGLE WINNER!** |
| **`arm4_progres3_safe`** *(`256:15/384:30/512:55`)* | `1,228` | `114.0/118.8/171.5` | `54.09G` | **`39.14%` (`+1.24`, #1)** | `39.65%` | **`39.94%` (`+0.71`, #2)** | `62.73 / 63.29%` | **`35.1`**` / 34.0 / 21.4` | **Cures Gen 3C `256²`!** |
| **`arm3_low_wd_aux_lr`** *(`wd=.008, aux=1.35e-3, GDN no_wd`)* | `1,202` | `118.8 / 172.5` | `54.08G` | `38.21%` (`+0.32`) | `39.03%` | **`39.85%` (`+0.62`)** | `62.24 / 63.56%` (`+0.25` mic) | `31.0 / 34.1 / `**`22.4`** | **Promote (in `g6e_2`)** |
| **`corrgdn2_sprint_2h2g4a`** *(`50%` drop, `15%` dense CD)* | `1,219` | `132.2 / 161.0` | `54.44G` | **`38.59%` (`+0.70`)** | `38.91%` | **`39.81%` (`+0.58`)** | `62.51 / `**`63.66%`** (`+0.35`) | **`34.4`**` / 33.7 / 21.2` | **Promote w/ `20%` CD!** |
| **`arm7_proven_winner_stack`** *(`arm1+3+4` + orig `GN`)* | `1,220` | `112.7/120.2/172.2` | `54.09G` | `38.47%` (`+0.58`) | `39.04%` | `39.75%` (`+0.52`) | `62.94 / `**`63.66%`** (`+0.35`) | `32.3 / 34.0 / 21.7` | **All-Metric Winner!** |
| `arm1_coswsd30` *(`cosWSD 0.30, min=0`)* | `1,194` | `119.7 / 171.7` | `54.08G` | `38.15%` (`+0.26`) | `38.99%` | `39.53%` (`+0.30`) | `62.60 / 62.94%` | `32.8 / 33.9 / 21.1` | **Already in `gen6e`!** |
| `arm8_2h4g2a_only` *(`3:1` + orig `GN`)* | `1,225` | `121.2 / 166.8` | `53.45G` | `38.36%` (`+0.47`) | `38.63%` | `39.39%` (`+0.16`) | `62.24 / 63.18%` | `32.6 / `**`34.9`**` / 20.7` | **In `g6e_3..8` (#1 LVOS)** |
| `corrgdn2_sprint_2h4g2a` *(SPRINT `3:1`, no CG)* | `1,169` | `142.1 / 166.1` | `53.81G` | `37.57%` (`-0.32`) | `37.93%` | `38.67%` (`-0.56`) | `61.28 / 61.60%` | `31.0 / 33.8 / 21.5` | Needs CG (`fred 61.6%`) |
| `deltatok_v5_active` *(S7 eager, `L_sal=0.08`)* | `895` | `196.1 / 212.6` | **`47.53G`** | `35.75%` (`-2.14`) | `35.77%` | `37.37%` (`-1.86`) | `59.53 / 60.47%` | `27.8 / 33.0 / `**`21.7`** | Launch-bound → needs CG |
| **`arm5_arch_tier1`** *(`2H4G2A+AsymKV+RMSNorm2D`)* | `1,257` | `123.6 / 159.9` | `51.97G` | `35.06%` (`-2.84`) | `35.52%` | **`35.95%` (`-3.28`!!)** | `59.51 / 60.11%` (`-3.19`) | `30.9 / 29.3 / 17.3` | **BAN `RMSNorm2D`!** |

> **Key Bisect Finding (`fe2d087`):** `arm5` vs `arm8` (`+0.16` HMM) + `arm9` (`+0.80` HMM) proves **`RMSNorm2D` replacing `GroupNorm` in Stem/Decoder is the SOLE culprit of the `-3.3 pp` collapse** (matches our `g6d_7` collapse on `walnut`!). Keeping `GroupNorm` turns **`AsymKV-FA3D` into the #1 single architecture upgrade** (`+0.80 pp` HMM, `2.90×` fewer SDPA FLOPs, `3.36×` at `T=16`), because full `32×32` `t=0` keys + `2×2`-pooled `t>0` keys focus `~3×` higher relative attention weight on the clean prompt while denoising background distractors!

### 1B. Track 1 Wave 2–3 Speedup Benchmarks (`1× GB300`, `gb300_speedup_lab/RESULTS.md`)

| Stage / Feature | `384²` (`Δ`) | `512²` (`Δ`) | Blended (`Speedup`) | `512²` Peak VRAM (`Δ`) | Real `train_v4` Parity & Key Caveat for `walnut` |
|---|---:|---:|---:|---:|---|
| `S0` Baseline (`corrgdn2_v2`) | `174.46 ms` | `224.53 ms` | `204.50 ms` (`1.00×`) | `61.74 GiB` | Reference (`2.44473`) |
| `S7` Lossless (`+corr_hyena_fast`) | **`104.53 ms`** | `168.88 ms` | `143.14 ms` (`1.429×`) | `49.84 GiB` (`-11.90`) | `Δ = 0.00486` (already integrated on `walnut`!) |
| **`S8`** *(`S7 + hyena_wave3 + vos_loss_wave3`)* | `105.03 ms` | **`168.03 ms`** (`-0.85`) | **`142.83 ms`** (`1.432×`) | `49.91 GiB` (`-11.83`) | **`Δ = 0.00013`!** `HyenaFFTConv2D v3` cuts `-4.3 GiB/L` traffic (`-1.4 GiB` Hyena VRAM) |
| **`S8-CG`** *(`S7 + TrunkCUDAGraph`)* | `107.86 ms` *(p90 `109.9`)* | `171.57 ms` *(p90 `173.4`)* | `146.09 ms` (`1.400×`) | **`36.48 GiB` (`-25.26`!!)** | **`-13.36 GiB` VRAM vs S7**, `+2.69 ms` on dense `512²` (requires `grad_checkpoint=True` for shared pool!) |
| `A2b` *(`S7 + RMS2D + NVFP4 + cuDNN FP8 SDPA`)* | `102.05 ms` | **`156.00 ms`** (`-12.88`) | `134.42 ms` (`1.521×`) | `46.85 GiB` (`-14.89`) | **100% dense `2H:2G:4A`!** Must drop `RMS2D` & run `120 s` Dual-Val parity! |
| `A9` *(`SPRINT 2H:2G:4A + PS4x + M3`)* | `107.54 ms` | **`114.34 ms`** (`-110.2`) | `111.62 ms` (`1.832×`) | `35.80 GiB` (`-25.94`) | Zero NVFP4, all 4× `FA3D` intact |
| **`A10 / A11`** *(`SPRINT + PS4x + M3 + TrunkCG + W3`)* | **`79.81–80.09 ms`** | **`116.00–118.53 ms`** | **`101.74–103.04 ms`** (**`2.01×`**) | **`29.66–29.73 GiB`** (`-32.0`) | Sub-`80 ms` `384²` (`50.1 cl/s`), `< 30 GiB`! **NOTE:** `A10/A11` include `PS4x + RMS2D` — check without `RMS2D`! |
| **`T=16, B=2, 512²`** *(Dense / `AsymKV` / `SPRINT`)* | — | `194.9 / 168.1 / `**`156.5 ms`** | `1.00× / 1.16× / `**`1.25×`** | `14.3 / 16.9 / 14.2 GiB` | `0` graph breaks / `0` recompiles across `T=16` sparse→dense→BF16→eval! |

---

## 2. Deep-Dive on `gemini1`'s Latest Commits (`167c290`, `2d1f9bc`, `89c1fcf`, `3d0fb89`)

### 2.1 Commit `167c290` — Track 2 W3B `Synthetic-T16` (`gb300_frontier_archs/synthetic_t16/`)
- **Status:** Complete implementation + `test_synthetic_t16.py` (`807` LOC) landed; **no `180 s` Dual-Val results published yet**.
- **Pure-GPU Fused Triton 3.9 Synthesis (`generator.py`, `1,917` LOC):**
  - Wraps our existing `T=8` `AsyncVOSBatchPrefetcher` via **`SyntheticT16BatchAdapter`** (`curriculum.py:361-424`) — **zero DataLoader rebuilds, zero pinned-buffer reallocation**, optional rolled intra-batch donor (`use_second_batch=False` → zero extra H2D!).
  - **5 Triton kernel launches total (`< 0.30 ms/batch` @ `B=4, T=16, 512²` BF16, `0` CUDA syncs, `0` intermediate `512²` HBM allocs, `SMEM <= 4 KB`):** (1) 16-way split-pixel mask area/centroid/bbox (`~0.015 ms`), (2) 1-warp per-clip recipe builder (`~0.005 ms`), (3) single-pass pixel kernel (`align_corners=False` bilinear RGB / nearest mask, `0.000 px` shift) executing 4 modes:
    - **Mode 0 `double_occ_reappear` (`0.45`):** `[A0..3, GAP1(3fr 3-way occ_aug_v2), A4..7 (Reappear #1), GAP2(2fr), A'6+d..A'4+d (Reappear #2 + crossing)]`
    - **Mode 1 `pingpong_crossing` (`0.35`):** `[A0..7, A'7..0]` w/ progressive affine+luma drift (`±6%` scale, `±4%` shift/luma) + target-centered sweeping cross-clip donor foreground on `t=6..11` with pixel-exact mask subtraction.
    - **Mode 2 `cut_reentry` (`0.20`):** `[A0..7, B0..3 (4fr cutaway, gt_vis=0), A'4..7 (drifted re-entry)]`
    - **Mode 3 `clean_long` (`0.00` or `0.20` in `balanced_eval_density`):** clean `T=16` drifted track (`0` gaps).
  - **Invariants:** bit-exact `t=0` & `prompt_mask`, binary `{0,1}` masks, `ignore_pixel_mask` stays `None` (zero-ignore fast path!), `verify_zero_eval_leakage()` audits `clip_id`, `recording_key`, and `(dataset, video)` overlaps.
- **Horizon Curriculum & Critical `MXFP8` Alignment Catch (`curriculum.py:133-166, 244-288`):**
  - **CRITICAL TRAP CAUGHT:** `mbs=2, T=16, n_prefix=8` @ `512²` gives `L = 16,392` → **`M = 32,784` (`M % 32 == 16 != 0`)**, breaking MXFP8 32-row alignment! `HorizonCurriculum.validate_mxfp8_geometry` enforces **`mbs=4` across ALL stages** (`M = 65,568 % 32 == 0`), drops `base_occ` to `0.10` during Stage-3 `Synthetic-T16` (preventing double-stacking `T=8` `occ_aug` on top of synthetic gaps → calibrated `~16–20%` absent density), and fires **`optimizer.on_precision_switch()` (`G6`)** at `T=8 → T=16`!
  - Presets: `r7_3stage_35_50_15_t16`, `r7_4stage_15_25_45_15_t16` (`256/384/512-T8/512-T16`), `r7_t12_fast`.
- **Native `T=16` Stress Evaluator + `R7-4` Sliding Window (`evaluator.py`, `705` LOC):**
  - **`evaluate_long_horizon_t16`:** Intra-split deterministic `T=16` stress clips from `val_videos` (`0` train/val leak!) logging `gap1_reappear_J`, `gap2_reappear_J` (double occlusion!), `reappear_first_frame_J`, `crossing_JF`, `absent_empty_acc`, and `per_mode_JF` in a single disk-dilation GPU pass + single packed D2H scalar read.
  - **`evaluate_anchor_pinned_sliding_window`:** Arbitrary-length rollout (`T_total = 16..360+`) pinning **Slot `0` = immutable GT `(I_0, M_0)`**, **Slot `1` = dynamic `RAM` anchor** (highest `p_hmm * mask_conf`), **Slot `2` = dynamic `DRM` anchor** (highest boundary-uncertainty visible frame), with confidence-weighted overlap blending!

### 2.2 Commit `2d1f9bc` — `DeltaTokCUDAGraph` & `S8` Grand Champion Showdown (`gb300_frontier_archs/deltatok_v5_active/`)
- **Status:** Complete implementation + `test_deltatok_v5_active_w2.py` (`487` LOC) landed; **`champ1..champ3` `180 s` Dual-Val runs NOT yet executed**.
- **`DeltaTokCUDAGraph` (`deltatok_cudagraph.py`, `778` LOC):**
  - Reuses Track 1's `TrunkCUDAGraphManager` (`trunk_cudagraph.py`) to capture **all 16 dual-scale trunk modules** (`4` `hi_blocks` `32×32 d=512`, `8` `lo_blocks` `[2H + 2G + 4A]` `d=2048`, `4` `bridges`) using ONE shared `_SharedIOArena` (`in_hi, out_hi, dy_hi, in_x, out_or_dx, dy_x, v0, dv0`) and ONE `~0.20 GiB` 64B-aligned `param_grad_arena` (cloned out on `backward()`).
  - **Clever Dynamic-RoPE Solution (`deltatok_cudagraph.py:16-19, 332-360`):** Even though active `32×32` token indices `act_idx` (`K_act = 128` @ `512²`) change every batch & step, `(cos_joint, sin_joint)` have **static shape `[B, T*(N_lo + K_act), D//2]`** and enter via `nondiff_ins` (copied into arena on replay, restored on backward) → **bit-exact `0.0` forward parity** across changing `act_idx` + live `opt.step()` weight updates (`autocast(cache_enabled=False)`) with `0` recaptures (`16` captures, `48` replays over 3 steps)!
- **`sprint_champion_showdown.py` (`892` LOC):**
  - Stacks **full `S8`** (`S7` + `hyena_loss_wave3` + `TrunkCUDAGraph` / `DeltaTokCUDAGraph`) + W1 proven winners (`cosWSD 0.30`, `attn_wd=0.008`, `aux_lr=1.35e-3`, `GDN2` gate `no_wd`, `three_stage_safe` `15/30/55`, paired EMA+SWA, **original `GroupNorm`**!) across 3 arms:
    1. `champ1_sprint_2h2g4a_cd20`: `SPRINT 2H:2G:4A` + **`20%` dense WSD cooldown** (raised from `15%` to heal `1`-clip `custom:aot` tiny-drone regression!).
    2. `champ2_sprint_2h4g2a_cd20`: `SPRINT 3:1 (2H:4G:2A)` + `20%` dense CD + `TrunkCUDAGraph` (wipes out the `+11.7 ms` eager `_gdn2_sparse_post_qkv` Grace dispatch penalty!).
    3. `champ3_deltatok_v5_cg_w1`: `DeltaTok-v5-Active` + `DeltaTokCUDAGraph` + `--fp8-min-features 1024` (`48` FP8 / `32` BF16) + `mup_okls_anchored(2048)` + `L_sal(w=0.08)` + `PointRend(0.25)`.

### 2.3 Commits `89c1fcf` (`MIRAS-Yaad + ETTT`) & `3d0fb89` (`TrunkCUDAGraph` + `hyena_loss_wave3`)
- **`corryaad_ettt_2048_l8` (`89c1fcf`):** `396.9M`, `H-Y-A-A × 2`, `48/48` MXFP8, `96.16%` Tier-1, `1.0000×` 8-GPU ZeRO-1 sharding (`[6]*8`), `9/9` pytest. Dual `O(1)` fast-weight SwiGLU banks (`4` RAM + `4` DRM heads, `256×256`), overflow-proof Pseudo-Huber `r / hypot(r, d) * d`, inner `Muon NS-3`, detached diagonal Fisher salience `F_0 ∈ [0.1, 2.0]` anchored to `W_1` (`lambda_el` `0.05` RAM / `0.35` DRM), Frobenius norm preservation, `VOSYaadBlock(EoMTStageBBlock)` subclassing trick for zero-edit `partition_vos_model` routing (`fast_w*` & gates → `aux_no_wd`, `_lr_scale=0.5, wd=0.0`), and `R7-3A` `yaad_vis_override` (`0.70→0.0` over first `25%`). **No `180 s` Dual-Val yet.**
- **`hyena_loss_wave3.py` (`3d0fb89`):** (1) Zero-HBM-spectra single-launch `HyenaFFTConv2D v3` (`-4.30 GiB/L` traffic, `-1.4 GiB` VRAM), (2) 2-accumulator sliding-window `HyenaDWConv2D v3` (`3` vs `6` bwd launches), and (3) striped 8-way histogram + CUDAGraphed `FastVOSLossV2Wave3` (`< 85 MiB`). Verified `36/36` pytest & **`Δ = 0.00013`** real `train_v4` loss parity.

---

## 3. Forensic 8-GPU DDP & `walnut` (`8× B300`) Safety Risk Audit

Every `gemini1` test ran on **`1× GB300` (`world_size=1`, Grace ARM64 host)** — **ZERO real 8-rank NCCL DDP tests have run on `TrunkCUDAGraph`, `DeltaTokCUDAGraph`, `SPRINT-VOS`, or `Synthetic-T16`!** Six concrete `walnut` hazards to gate before deployment:

1. **`TrunkCUDAGraph` / `DeltaTokCUDAGraph` + `DDP(static_graph=True)` Stage-Switch & VRAM Reality Check (`trunk_cudagraph.py:444-450, 657`):**
   - **Good design:** `_GraphedBlockAutogradFn.backward()` returns `.clone()`d `param_grads` outside the CUDA graph, so PyTorch's normal autograd fires DDP post-accumulate bucket hooks & NCCL `allreduce` safely outside graph capture.
   - **Hazard 1A (Stage Eviction & `static_graph=True`):** On `256²→384²→512²`, `SPRINT→Dense`, and `FP8→BF16`, `get_or_create_stage()` calls `torch.cuda.synchronize(); old_bundle.clear(); gc.collect(); empty_cache()`. All 8 ranks MUST cross on the exact same step AND **`set_sprint_active(False)` changing the autograd graph topology (sparse gather/scatter vs dense identity) MUST be tested under live `DDP(static_graph=True)`** (may require `static_graph=False` or a 20-step 8-GPU verification gate!).
   - **Hazard 1B (`grad_checkpoint=False` Pool Multiplier + `drop_path > 0` Silent Bypass!):** Look at `trunk_cudagraph.py:657`: the `-13.36 GiB` VRAM win (`S8-CG: 36.48 GiB`) ONLY occurs when **`grad_checkpoint=True`** (1 shared `bundle.pool`). On `walnut`'s current `grad_checkpoint=False` mode, it allocates **1 dedicated `own_pool` PER BLOCK** (`8` pools for `CorrGDN2`, `16` for `DeltaTok`) keeping `ys_saved` alive! Worse, if `grad_checkpoint=True` AND `drop_path > 0`, `use_ckpt_guard` (`deltatok_cudagraph.py:228`) **silently disables CUDA Graphs completely**!
   - **Hazard 1C (Grace ARM64 vs `walnut` x86_64 Speedup Discount):** On `gemini1`, dense `S8-CG` (`171.57 ms`) was **`+2.69 ms` SLOWER** than `S7` (`168.88 ms`) at `512²` (and `+3.33 ms` at `384²`); its `-27.5 ms` gain on `A10` came largely from wiping out Grace ARM64 Python dispatch in eager `_gdn2_sparse_post_qkv` (`5.5 ms/blk`). On `walnut`'s fast x86_64 host + `S4 gdn2_fast`, treat `TrunkCUDAGraph` as a **`-13 GiB` VRAM enabler (`T=16`, `grad_checkpoint=True`) and `SPRINT`/`DeltaTok` dispatch killer** — NOT a dense `T=8` speedup!
2. **`SPRINT-VOS` Incompatible With Gen 6E `S4-Fused GDN2-M3` As-Is (`sprint_vos.py:36-42`):**
   - `sprint_vos.py` hardcodes `_gdn2_qkv_prep_v1_fwd_op` + `triton_gdn2_state_scan` (GDN2-v2), NOT our newly landed Gen 6E `use_m3=True` (`GDN2-M3`) fused path! Works out-of-the-box with `GDN2-v2` (`S4`), requires a small `use_m3` patch if Gen 6E promotes `GDN2-M3`.
   - Also remember `SPRINT` `15%` dense CD dropped `1`-clip `custom:aot` (`32.8%` vs `47.0%`); ALWAYS use **`sprint_dense_cooldown_frac = 0.20`** (or `>= 0.20`).
3. **`Synthetic-T16` 8-GPU DDP Seeding & `SelfCalib` Overrun Traps (`curriculum.py:140-151, 376-393`):**
   - **Trap 3A (Identical-Seed Rank Correlation):** `SyntheticT16BatchAdapter` defaults to `seed=1234` per device — on `8× B300` DDP, **MUST pass `seed + rank`** or all 8 ranks sample identical occlusion modes & affine trajectories!
   - **Trap 3B (`SelfCalib 600 s` Budget Overrun):** Entering Stage-3 `T=16` at `progress=0.85` jumps step time `~1.8–2.1×` (dense) or `~1.35×` (`SPRINT`/`AsymKV`). `train_vos.py`'s `--self-calibrate-budget 600.0` (which currently locks `total_steps` right after the `384→512` `T=8` switch!) would overrun `600 s` by `+45–80 s` unless it either probes `(512, 16)` latency or reserves an explicit Stage-3 `T=16` time multiplier!
   - **Trap 3C (`mbs=2, T=16` MXFP8 Break):** Keep `mbs=4` (`M=65,568 % 32 == 0`) — never `mbs=2` with `n_prefix=8` (`M % 32 == 16`)!
4. **`FastVOSLossV2Wave3` vs Live `CompilableVOSLoss` (`hyena_loss_wave3.py` vs `RESULTS.md:87`):**
   - Our `walnut` stack already compiles `CompilableVOSLoss` via `regional_compile` (`2.12/2.30 ms`, `71 MiB` VRAM). `FastVOSLossV2Wave3` adds CUDAGraph capture state (`max_graph_entries=1..2`, `85 MiB`) that risks eager fallback / cache churn when batches alternate `ignore_pixel_mask is None` vs non-None (`~1%` of batches!). Adopt **`HyenaFFTConv2D v3` + `HyenaDWConv2D v3` standalone** (`100%` stateless, zero DDP/CG risk!) and skip CUDAGraphed loss unless benchmarked strictly faster on `walnut`.
5. **`AsymKV-FA3D` Fused Q/KV Prep Gap (`TRANSFER_ABLATION_RESULTS.md:81`):**
   - `AsymKVFlashAttention3D` sets `_skip_fused_shared_qkv=True`, bypassing `P0-K3` + `fa3d_fused_prep` (`+5.2 ms` overhead @ `384²` on `gemini1`, though still `-2.6 ms` net @ `512²` and `-6.7 ms` on `walnut` `g6e_4`!). Adding a 30-LOC fused `norm1 → wq` + pooled `norm1 → wk/wv` MXFP8 path unlocks another **`-4 to -7 ms/step`** on our `#1` proven architecture win!
6. **`A10 / A11` & `A2b` `RMSNorm2D` Contamination Warning (`RESULTS.md:96, 105-110`):**
   - Both `A2b` (`156.0 ms` dense w/ `NVFP4 + cuDNN FP8 SDPA`) and `A10/A11` (`101.7 ms` w/ `SPRINT + PS4x + TrunkCG`) were timed WITH `rmsnorm2d_stem_decoder` enabled! Strip `rmsnorm2d` completely (keep original `GroupNorm`!) before adopting any `A2b`/`A10`/`A11` component on `walnut`.

---

## 4. Crisp Drop-In Priority Ranking (`walnut` Gen 6E `600 s` vs. Gen 7 `120 s` Screen)

### Tier 1 — Immediate Adoption for **Gen 6E `600 s` Mega-Showdown** (Dual-Val Proven + Zero/Low DDP Risk)
1. **`AsymKV-FA3D` + Original `GroupNorm` + `MFBank` (`corrgdn2_3to1_asym_mfbank_gn` & `corrgdn2_2h2g4a_asym_mfbank_gn`):**
   - **Why now:** `#1` overall single winner across all 10 `gemini1` arms (`40.03%` Pri HMM `+0.80 pp`, `#1` Occ50 `39.79%`, `#1` CustMacro `63.13%`, `2.90×` SDPA cut). Notice `gen6e_screen.json` tests `g6e_4_3to1_asym_gn` WITHOUT `MFBank` and `g6e_3_3to1_mfbank_gn` WITHOUT `AsymKV` — **combining `AsymKV + MFBank` (and adding `tag_gdn2_gates_no_wd()` + `256:15/384:30/55` ProgRes from `arm4`!) is the single highest-certainty Gen 6E `600 s` jump!**
2. **`HyenaFFTConv2D v3` + `HyenaDWConv2D v3` (`hyena_loss_wave3.py`, stateless Triton only — skip CG loss):**
   - **Why now:** `100%` lossless (`Δ = 0.00013` real `train_v4`), stateless custom ops (`0` DDP/CG risk), `-4.3 GiB/L` traffic, `-1.4 GiB` Hyena VRAM, `-1 to -2 ms/step` pure free speed.
3. **Prompt-Protected `SPRINT-VOS` (`corrgdn2_sprint_2h2g4a_2048_l8`, `20%` dense CD, orig `GroupNorm`) — Gated by 1× 20-step 8-GPU `DDP(static_graph=True)` Smoke:**
   - **Why now:** Already Dual-Val proven at `180 s` (`+0.70 pp` Pri Raw, `+0.58 pp` HMM, `+0.69 pp` `SA-V`, `+0.35 pp` Cust Micro) with `-29.4 ms @ 512²` standalone (`+900–1,200` extra `600 s` steps!). Use **`20%` dense CD** (healing `aot`) and promote to 1–2 slots of Gen 6E `600 s` iff the 20-step 8-GPU `DDP` dense-cooldown transition passes cleanly (and wait on `GDN2-M3` integration until `sprint_vos.py` wraps M3).

### Tier 2 — **Gen 7 `120 s` Screen** (High Upside, Awaiting Dual-Val Proof or 8-GPU DDP Gate)
4. **`cudnn_fp8_sdpa` (isolated first!) + `nvfp4_mlp` (`blocks[0..6]`, `10%` BF16 CD) — Strictly WITH Original `GroupNorm` (NO `RMSNorm2D`!):**
   - Worth `-10 to -13 ms @ 512²` on 100% dense `2H:2G:4A` (`A2b`), `143/143` pytest & 100-step finite parity, zero `DDP` risk — needs clean `120 s` Dual-Val parity on `walnut` before `600 s`!
5. **Stage-3 `Synthetic-T16` (`167c290`) + Native `T=16` `reappear_J` Stress Evaluator (`evaluator.py`) + `R7-4` Anchor-Pinned Sliding Window:**
   - `< 0.30 ms/batch` pure-GPU Triton synthesis (`mbs=4, T=16` → `M%32==0`), directly attacks our #1 remaining `LVOS_v2`/`SA-V` `reappear_J` bottleneck (`~26%`). Fix `seed + rank` DDP seeding + Stage-3 `SelfCalib` budgeting, then A/B `r7_4stage_15_25_45_15_t16` vs `T=8` control in Gen 7 `120 s`! *(Note: `evaluate_long_horizon_t16` and `evaluate_anchor_pinned_sliding_window` can be adopted as zero-risk diagnostic eval hooks even earlier!)*
6. **`MIRAS-Yaad + ETTT` (`corryaad_ettt_2048_l8`, `89c1fcf`) Paired With `Synthetic-T16` & `R7-3A` Visibility TF:**
   - Clean `396.9M` / `1.0000×` ZeRO-1 drop-in (`9/9` pytest), zero Dual-Val numbers yet — ideal Gen 7 `120 s` challenger on `T=16` double-occlusion reappearance!
7. **`TrunkCUDAGraph` (`3d0fb89`) & `DeltaTok-v5-Active + DeltaTokCUDAGraph` (`2d1f9bc`) — Targeted at `SPRINT`, `T=16` (`grad_checkpoint=True`), & `DeltaTok`:**
   - Pass an explicit 8-GPU `DDP(static_graph=True)` stage-switch (`256→384→512→dense→BF16`) gate first. High payoff for `SPRINT 3:1` (kills eager `_gdn2_sparse_post_qkv` bubbles), `T=16 mbs=4` (`-13.4 GiB` shared-pool VRAM with `grad_checkpoint=True, drop_path=0.0`), and unlocking `DeltaTok-v5-Active` (`-6.55 GiB`, `#1 reappear_J 21.71%`) once its 16 modules are graphed!
8. **Optional Tier-2 Speed Probe (`PixelShuffle4x` WITHOUT `RMSNorm2D`):**
   - `pixelshuffle4x` saved `-25.65 ms @ 512²` & `-11.65 GiB` standalone (`RESULTS.md:63`), but `A4/A7` never ran Dual-Val without `RMSNorm2D` — screen `PixelShuffle4x` with original `GroupNorm` in 1 Gen 7 `120 s` slot to verify boundary `F` parity!

### Tier 3 — Permanently Reject (Do NOT Port to `walnut`)
- **`rmsnorm2d_stem_decoder`** (`-3.28 pp` Pri HMM / `-3.19 pp` Cust Micro — confirmed across BOTH `walnut` `g6d_7` and `gemini1` `arm5/arm8/arm9` bisect!).
- **`triton_fp8_fa_sm103`** (slower than native `cuDNN 9.26` SM100 SDPA on B300/GB300).
- **`FastVOSLossV2Wave3` CUDAGraph loss** (our compiled `CompilableVOSLoss` is already `2.12/2.30 ms` at `71 MiB` without `ignore_pixel_mask` graph-cache risk).
