# Independent Cross-Family Kernel & Subproblem Audit (`sm_103a` Blackwell / `Flagship v3` / `B4_v3`)

**Auditor:** `@carbon-kernel-audit` (Gemini 4 Carbon High — 100% Blind Cross-Family Verification)  
**Target Codebase:** `/home/catid/second` (Strict Code Freeze & Zero GPU Execution; live 8× B300 running `flagship_v3_p2d_b4_1024_selfkd_v257`)  
**Scope:** Blackwell `sm_103a` kernels (`sm103_speedups/*`), 3D Attention (`G23-B` `1024²` FP8-SDPA, `U5`, S15 rings, AsymKV), Hyena (`hyena_nd.py`, Gluon pre-FFT, `fft2d`, seams), GMoE (`gmoe/*`, `g8`/`g13`/`g14`), Norm/Stem/ACV/IC2 kernels, Losses (`loss_kernels_q4_gen20d.py`, `ws2_losses.py`, `pre_mem_vis.py`), Forensic `occ_prob` vs `absFP` shift (`Flagship v3` vs `A6`), `self_kd.py` (live `B4_v3` `every_n=2`), `vos_aug_triton.py`, `synthetic_t16.py` (VOST/VIPSeg `supervise_frame_mask` & `ignore_packed`), `model_soup.py`, `train_vos.py`, and Optimizers/DDP (`okls.py`, `muon.py`, `ema_clip.py`, `ddp_bf16_zclip_hook.cu`, `g13`/`g14`/`g16`).

---

## 1. Executive Summary

### 1.1 Ground-Truth Active Execution Path (`B4_v3` @ `1024:16`, 8× B300)
From `results_vos/specs/flagship_v3_p2d_b4_1024_selfkd_v257.json` and `src/second_opt/vos/train_vos.py:13065-13436`, the live `B4_v3` run operates with:
- **Geometry & Batching:** `1024×1024`, `T=16` (`75%`) interleaved with `T=8` (`25%`), `micro_batch_size=2`, `grad_accum=2`, `world_size=8` (`32` clips = `512` frames/step at `T=16`), `N = 4096` stride-16 tokens/frame (`R = B*T*N*G*k' = 2*16*4096*4*4 = 2,097,152` routed expert tokens/microbatch!).
- **Compilation & Fast Stack:** `compile=False` (trunk runs eager + `sm103_speedups`; `compile_conv_heads=True` compiles only conv stem/decoder heads), `walnut_fast_stack_v1=True` (18-feature stack + `G16-B` zero-init), `fp8_linear=False`, `nvfp4_mlp=False`, `nvfp4_qkv=False`, `fp8_sdpa=True`, `fp8_bf16_cooldown_frac=0.021` (`U5` pure-BF16 final 2.1% cooldown).
- **Optimizer & DDP:** `hyb_norokls_normuon_v3` (8-way ZeRO-1 `SplitPhaseShardingPlan`, dual-stream `NorMuon` `mlp_opt` || `NorOKLS` `attn_opt` with `bg_staggered_refresh=True`, `post_aux_conv_opt` super-bucket `NorMuon`, `post_aux_expert_opt` sharded `CautiousAdamW`), `G14DetBF16ZClipCppHookState` + `FusedGPUZClip` (`zmax=2.5, alpha=0.97`).
- **WS2 + WS3 Self-KD:** `mem_corrupt_prob=0.25`, `scale_norm_dustbin=True`, `s4_occ_iou_head=True`, `distractor_compete_weight=0.10`, `temp_consist_weight=0.05`, `temp_consist_occ_weight=0.0`, and online frozen-teacher `Soup3(B1+B2+B3)` Born-Again Self-KD (`weight=0.15`, `teacher_dtype=fp32`, `every_n=2`, `anneal_end_frac=0.75`).

### 1.2 Severity-Ranked Verifiable Bugs (`P0 / P1 / P2`)

> **Zero `P0` silent weight/gradient NaN or crash bugs** exist on the active `B4_v3` execution path (`G16-B` scratch zero-init, `G14-A` deterministic DDP C++ hook, `G13-A` deterministic Muon/ZClip norms, and `U5` cooldown guards are properly active). However, **7 `P1` bugs** (silent `sm_103a` fallback cliffs, 8-GPU ZeRO-1 fallback regressions, supervision corruption on VOST/VIPSeg & Synthetic-T16, live `B4_v3` absent `occ_kd` miscalibration, and unsynced DDP loss denominators) and **5 `P2` bugs** were verified.

| ID | Sev | File : Lines | Subsystem | Summary & Quantified Impact |
| :--- | :---: | :--- | :--- | :--- |
| **BUG-1** | **P1** | `sm103_speedups/acv_q2_sm103.py:49, 599-600` | ACV `tcgen05` | `MAX_SM103_TRANSIENT_BYTES = 1 GiB` rejects `1024:16` (`2.0 GiB` fwd, `4.0 GiB` bwd even at `B=1` bwd), silently falling back to 5-pass Triton `corr_kernels` (`568–1000 B` reg spills, `10×` `q@k^T` recomputes; **+35–55 ms/step** lost). |
| **BUG-2** | **P1** | `sm103_speedups/g14_opt_step_sm103.py:285-287, 341-362, 532-555` | `NorMuon` SYRK/Poly | `syrk_supported` requires `K * nc * (nc+1) >= _num_sms` (`148`), tuned for 1-GPU unsharded `K=8,4`. Under 8-GPU ZeRO-1 (`K=1,2` → `72, 144 < 148`), **100% of buckets miss Gluon** AND fall back to 14-kernel FP32 `_poly_exact_fallback` instead of `slot.original()` 2D-TMA Triton (**+1.5–3.0 ms/step** + ~200 extra CUDAGraph nodes). |
| **BUG-3** | **P1** | `loss_kernels_q4_gen20d.py:1184-1224, 5252-5289, 11021-11042`; `ws2_losses.py:545-556, 673` | Losses (VOST / VIPSeg) | `GUARD_OCC_HAS_VP` and `distractor_compete` only check `valid_cnt > 0`. On partial-void frames (`fg == 0, 0 < valid < HW`) where the target hides inside `255` void regions, they set `gt_vis=0, fw_occ=1, emp_fw=1` (contradicting `pre_mem_vis.py:206` & `self_kd.py:995`), injecting **false-absent supervision**. |
| **BUG-4** | **P1** | `synthetic_t16.py:425-482, 1351-1373` | Synthetic-T16 Supervision | `_propagate_synth_supervise_mask` hardcodes `[sup_a[:,0], False×14, sup_a[:,-1]]`. In Mode 0 (`45%` of clips), `t=15` is **unsupervised** intermediate source frame `sa=4` while true endpoint `sa=7` at `t=10` and synthetic gaps `t=4..6, 11..12` are zeroed; also wipes sparse intermediate VOST/VIPSeg flags. |
| **BUG-5** | **P1** | `sm103_speedups/g14_gmoe_bwd_sm103.py:443`; `g8_gmoe_gather_opt.py:451, 859`; `gmoe_bf16_align128_bwd_dw.py:297-338` | GMoE Bwd (`G14`/`G8`) | Hardcodes `check_active_nonfinite=True` on `refine_zero_gate_dgate_` despite `_g8_dswiglu_inplace_kernel` already propagating non-finites: launches `16.78M` 1-row CTAs/step (`7,088` waves, 87.5% idle threads) reading `17.2 GB` random `dout` for 0 zero-gate rows (**+9–13 ms/step** waste). |
| **BUG-6** | **P1** | `self_kd.py:1049-1054, 1153-1166` | Live `B4_v3` Self-KD | Two-sided absent `kl_occ` (`occ_abs_max=0.35`) penalizes student whenever `p_student < p_teacher` on known GT-absent frames (`3.5×` stronger upward gradient `-0.0135` than VFL's downward push `+0.0039` at `p_s=0.03, p_t=0.12`), actively locking in `Soup3`'s `+0.030..+0.039` absent `occ_prob` upward bias. |
| **BUG-7** | **P1** | `train_vos.py:4095-4130, 18711` | `S4OccIoUHead` DDP Loss | `_compute_k1_mem_quality_loss` (`--pred-iou-loss-weight 0.15`) divides by rank-local `vis_w.sum()` without `dist.all_reduce`, giving ranks with 1 visible frame up to `30×` higher `pred_iou` gradient weight than ranks with 30 visible frames at `mbs=2`. |
| **BUG-8** | **P2** | `self_kd.py:811-813`; `ema_clip.py:571-599` | Self-KD `every_n=2` + ZClip | `compute_self_kd_weight` returns unscaled `w` (`0.15`) every 2nd step (halving effective KD weight to `0.075`) while feeding alternating `L_gt` vs `L_gt + 0.15 L_kd` norm oscillations into a single `FusedGPUZClip` `(mu, var)` tracker, asymmetrically clipping KD steps. |
| **BUG-9** | **P2** | `csrc/ddp_bf16_zclip_hook.cu:31, 334-340` | Standalone C++ DDP Hook | Unpatched `A5-cpp` hook (`--no-walnut-fast-stack-v1`) caps `kMaxBucketSlots = 64` and aliases all buckets `b_idx >= 63` onto `slot = 63` via cross-stream `atomicAdd` (+ multi-CTA `atomicAdd` per bucket), breaking run-to-run ZClip determinism. (Bypassed in `B4_v3` by `G14DetBF16ZClipCppHookState`). |
| **BUG-10** | **P2** | `sm103_speedups/g11_sdpa_bprop_sm103.py:70-71, 134-155` | cuDNN SDPA Bprop | Hardcodes cuDNN internal `ENGINE_GLOBAL_INDEX = 5` (`STAGES=2`); if rejected for `1024:16` shapes or minor cuDNN updates, silently falls back to `1+ GiB` non-deterministic `atomicAdd` default workspace. |
| **BUG-11** | **P2** | `sm103_speedups/hyena_a_to_h_and_seam_fusions.py:2502, 2589, 2926` | Hyena Seam-2 Grid Guard | Checks `_bc_grid` on `_nvsubq_conv1d_t_btcs_to_bcts_fwd_kernel` when `is_btchw=True` even when `causal_temporal=True` dispatches `_q3_conv1d_t_bhl_fwd_kernel` (`NoneType` subscript crash if `B*C > 65535`). |
| **BUG-12** | **P2** | `model_soup.py:30-45, 177` | Model Soup Guard | `validate_soup_donor_configs` omits parameter-free forward-altering keys (`use_v_rmsnorm`, `gmoe_stabilize_v2`, `gmoe_yg_softcap_c`, `gmoe_routed_scale`, `gmoe_router_logit_softcap`, `mfbank_inward_logit_scale`), permitting silent corruption under donor-0 metadata. |

### 1.3 Top Ranked `1024:16` Speed (`ms/step`), VRAM (`GiB`), & Accuracy Optimizations

| Rank | Lever | File : Lines | Est. `1024:16` Impact |
| :---: | :--- | :--- | :--- |
| **OPT-1** | **Chunk `acv_q2_sm103` along independent frame axis `T` (`t_chunk=8` fwd / `4` bwd)** to stay `<= 1.0 GiB` and keep `tcgen05` active at `1024:16` | `acv_q2_sm103.py:599-600, 995-1160` | **-35 to -55 ms/step**, `<= 1.0 GiB` transient HBM |
| **OPT-2** | **Disable redundant `check_active_nonfinite=True` on `G14`/`G8`** + fuse `gate_r`/`dgate` gather/scatter into `_g8_dswiglu_inplace_kernel` / `g14` combine-bwd | `g14_gmoe_bwd_sm103.py:431-457`; `g8_gmoe_gather_opt.py:451` | **-9 to -13 ms/step**, `-17.2 GB/step` random HBM reads, `-128` launches/step |
| **OPT-3** | **Fuse `yg_softcap_c` (`z / sqrt(1 + (z/c)^2)`) into `_g8_combine_kernel` epilogue** & eliminate duplicate `z_exp = z * (1/scale_g)` under `--no-compile` | `gmoe/layers.py:975-986`; `g8_gmoe_gather_opt.py:209-236` | **-8 to -12 ms/step**, **-1.5 to -2.0 GiB/layer VRAM** (`-52 GiB/step` HBM traffic) |
| **OPT-4** | **Fused Triton `self_kd` Mask-KL fwd/bwd kernel + `--self-kd-teacher-dtype bf16`** (eliminating 21 `[2,15,1,1024,1024]` FP32 eager intermediates + duplicate teacher FP32+`_w_bf16` weights) | `self_kd.py:715, 749-750, 1089-1148` | **-4 to -7 ms/KD-step**, **-2.9 to -3.8 GiB persistent VRAM**, **-2.1 GiB peak transient VRAM** |
| **OPT-5** | **Route GMoE `fc2` (`d_ff=384 -> d_g=512`) via CUTLASS `F.grouped_mm` or `d_out=512` persistent Gluon** (`--gmoe-use-gluon-fc2-combine-tma` is currently a dead no-op due to `d <= 256`) | `gmoe/layers.py:540-565`; `g8_gmoe_gather_opt.py:186, 1203` | **-4 to -7 ms/step** (`R/E = 8,193` tokens/expert at `1024:16`) |
| **OPT-6** | **Fuse `_apply_v_rmsnorm` into S15 FA3D QKV prep / rotary-cast kernel** (eliminating eager FP32 `vf` saved autograd tensor across 4 `'A'` layers under `--no-compile`) | `attention_3d.py:6827-6832, 7628, 8079` | **-4 to -6 ms/step**, **-1.18 GiB saved-activation VRAM**, `-104` launches/step |
| **OPT-7** | **Unblock W3-4 `overlap_trunk_opt` for `grad_accum > 1` (`grad_accum=2`)** + launch OKLS `bg_staggered_refresh` ahead of `self_kd.forward_teacher` | `train_vos.py:15574, 15626-15634, 18448` | **-3 to -5 ms/step** (currently disabled at `1024:16` by `int(args.grad_accum) == 1` gate) |
| **OPT-8** | **Batch the 7–8 per-microbatch DDP loss-denominator `dist.all_reduce` calls into 1–2 packed tensor collectives** | `train_vos.py:18572-18741`; `loss_kernels_q4_gen20d.py:6534, 9963, 10286` | **-2 to -5 ms/step** (`-12 to -14` synchronous cross-rank NCCL barriers/step) |
| **OPT-9** | **Fix `g14_opt_step_sm103` 8-GPU ZeRO-1 fallback (`slot.original()` + allow `grid0 = min(n_tiles, n_sms)` for `K=1,2, R=2048`)** | `g14_opt_step_sm103.py:286, 540, 554` | **-1.5 to -3.0 ms/step**, `-130 MB` CUDAGraph pool VRAM |
| **OPT-10** | **Absent-Frame `occ_prob` Calibration Fix** (proper-scoring BCE/Brier or `gamma_neg=0` on `occ_head`, corrupt-aware `q_vfl = max(0.35, IoU)`, decoupled absent `occ` margin, one-sided absent `occ_kd`, and zero-retrain logit shift `Δo = -0.45`) | `loss_kernels_q4_gen20d.py:524-536, 716-722`; `models.py:20104`; `self_kd.py:1153` | Restores `clean_abs_occ` (`0.094 -> 0.047`), recovers **+0.3% to +0.5% `hmm_v3b` / `occ_gated` J&F** |

---

## 2. Forensic Investigation: Why `Flagship v3` Shifted Absent-Frame `occ_prob` UP `+0.036..+0.047` vs `A6` Even Though Raw `absFP` Dropped

### 2.1 Exact Empirical Verification from `results_vos/**/per_frame.jsonl` (`1024²`, `w16`, `none`)
Aggregating every GT-absent frame (`gt_visible == False`) across all three streaming benchmarks (`SA-V val`, `LVOS-v2 val`, `DAVIS17 val`) confirms the exact numerical divergence between `A6` (`flagship_cleanroom_18h_a6_1024_native_v205`) and `Flagship v3` (`B1_v3`, `Soup2 = B1+B2`, `Soup3 = B1+B2+B3`):

| Benchmark (`gt_visible == False`) | Metric | `A6` (v205) | `B1_v3` | `Soup2 (B1+B2)` | `Soup3 (B1+B2+B3)` | Shift `Soup2 - A6` | Shift `Soup3 - A6` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SA-V val** (`n = 8,542` abs frames) | Raw `independent` `absent_FP` | `0.2321` | `0.2300` | `0.2215` | **`0.2085`** | `-0.0106` (better) | **`-0.0236`** (better) |
| | **`mean(occ_prob)` on all absent frames** | **`0.1449`** | `0.2021` | **`0.1808`** | **`0.1749`** | **`+0.0359`** (worse) | **`+0.0300`** (worse) |
| | **`clean_abs_occ` (`pred_area == 0`!)** | **`0.0470`** | `0.0885` | **`0.0757`** | **`0.0731`** | **`+0.0287` (`1.61×`)** | **`+0.0261` (`1.56×`)** |
| | `hmm_v3b_independent` `absent_FP` | **`0.1112`** | `0.1536` | `0.1306` | `0.1285` | `+0.0194` (worse) | `+0.0173` (worse) |
| **LVOS-v2 val** (`n = 7,784` abs frames) | Raw `independent` `absent_FP` | `0.3798` | `0.3749` | `0.3686` | **`0.3560`** | `-0.0112` (better) | **`-0.0238`** (better) |
| | **`mean(occ_prob)` on all absent frames** | **`0.2319`** | `0.2935` | **`0.2788`** | **`0.2713`** | **`+0.0469`** (worse) | **`+0.0394`** (worse) |
| | **`clean_abs_occ` (`pred_area == 0`!)** | **`0.0649`** | `0.1049` | **`0.0946`** | **`0.0931`** | **`+0.0297` (`1.46×`)** | **`+0.0282` (`1.43×`)** |
| | `hmm_v3b_independent` `absent_FP` | **`0.2058`** | `0.2496` | `0.2392` | `0.2298` | `+0.0334` (worse) | `+0.0240` (worse) |
| **DAVIS17 val** (`n = 54` abs frames) | Raw `independent` `absent_FP` | `0.1667` | `0.1296` | **`0.0741`** | `0.1111` | **`-0.0926`** (better) | `-0.0556` (better) |
| | **`mean(occ_prob)` on all absent frames** | **`0.0782`** | `0.1255` | **`0.1115`** | **`0.1074`** | **`+0.0333`** (worse) | **`+0.0292`** (worse) |

**Smoking-Gun Observation (`clean_abs_occ` where `pred_area == 0`):**  
Even on absent frames where the mask decoder predicts **zero foreground pixels (`pred_area == 0`)**, `occ_prob = sigmoid(occ_logit)` jumped by **1.46× to 1.88×** (`0.0470 -> 0.0757..0.0885` on SA-V; `0.0649 -> 0.0946..0.1049` on LVOS-v2). Because `occ_prob` shifted upward across the entire negative baseline, downstream Bayesian/HMM and `occ_gated` post-processors degraded: `hmm_v3b_independent` `absent_FP` **increased** (`0.2058 -> 0.2392` on LVOS-v2, `0.1112 -> 0.1306` on SA-V), and `occ_gated_ema_jf` on LVOS-v2 flipped from a **`+0.391%` gain** in `A6` (`0.7058 -> 0.7097`) to a **`-0.066%` loss** in `B1_v3` (`0.7660 -> 0.7653`). Moreover, `B3`'s forensic intervention (`temp_consist_occ_weight: 0.03 -> 0.0`, `sav_long: 0.34 -> 0.45`, `empty_max_logit_weight: 0.30 -> 0.35`, `joint_empty_weight: 0.15 -> 0.18`) only pulled `Soup3` down by `-0.006..-0.008`, leaving **`+0.030..+0.039` (`~82%` of the upward shift) completely intact**.

---

### 2.2 Exact Four-Mechanism Mathematical Root Cause

#### Mechanism 1 (Primary Driver of Baseline Shift): WS2 `--mem-corrupt-prob 0.25` + `occ_vfl_floor = 0.80` Train–Test Exposure Mismatch
- **Code Anchors:** `src/second_opt/vos/models.py:11161-11188, 20104-20118` (`_corrupt_mfbank_memory`), `src/second_opt/vos/loss_kernels_q4_gen20d.py:716-722` (`OCC_MODE == 1`), `results_vos/specs/flagship_cleanroom_18h_a6_1024_native_v205.json` (`mem_corrupt_prob = 0.0`) vs all `Flagship v3` specs (`mem_corrupt_prob = 0.25`).
- **Mechanism:** In `A6`, memory bank readout (`mf_bank`) during training is always clean: weak `mf_bank` correlation + low `vis_pre` reliably signals target occlusion/absence (`gt_vis = 0`). In `Flagship v3`, on `25%` of clips (`mem_corrupt_prob = 0.25`), `_corrupt_mfbank_memory` corrupts **GT-visible frames (`gt_vis = 1`)** by:
  1. Replacing causal pointer slots with stale frames (`12.5%`, `models.py:11167-11172`),
  2. Zeroing `w_prev` or `w_best` via multiplicative slot dropout (`6.25%` each, `models.py:11175-11186`), and
  3. Injecting `m_mem` logit noise and distractor blobs (`models.py:11113-11160`).
- **Why `occ_prob` Inflates While Mask `absFP` Drops:** Under heavy memory corruption on a GT-visible frame (`gt_vis = 1`), `mf_bank` readout features fall into the **exact low-correlation feature regime of a genuinely absent/occluded test frame**. Even when the student's predicted mask overlaps poorly with GT (`IoU -> 0`), `loss_kernels_q4_gen20d.py:717` computes the VFL target:
  $$q_{\text{vfl}} = \text{OCC\_VFL\_FLOOR} + (1 - \text{OCC\_VFL\_FLOOR}) \cdot \text{IoU} = 0.80 + 0.20 \cdot \text{IoU} \ge 0.80$$
  forcing `occ_head` (`models.py:12548`) and `S4OccIoUHead` (`models.py:12233`, pooled directly over `corr_feat`!) to predict $p_o \ge 0.80$ **even when memory correlation is near-zero**. At inference (`mem_corrupt = 0`), true absent frames land in that low-correlation regime and inherit elevated `occ_logits`.

#### Mechanism 2 (Why Raw `absFP` Dropped While `occ_prob` Rose): Mask-Only Absent Suppression (`--scale-norm-dustbin` + WS2 `distractor_compete`) Starves `joint_empty`'s Gradient to `occ_logits`
- **Code Anchors:** `src/second_opt/vos/models.py:17586, 20130` (`--scale-norm-dustbin`), `src/second_opt/vos/ws2_losses.py:410, 669-677` (`compute_distractor_compete_loss`), `src/second_opt/vos/loss_kernels_q4_gen20d.py:524-536` (`_joint_empty_hinge_grad`).
- **Mechanism:** `Flagship v3` introduced two powerful absent-frame **mask-logit** suppressors that `A6` lacked:
  1. `--scale-norm-dustbin`: at `1024²` (`N = 4096` vs `N_{\text{ref}} = 1024` at `512²`), adds $+\ln(4096/1024) = +\ln(4) = +1.386$ to the correlation dustbin logit (`4×` stronger background correlation sink), plus `empty_max_logit_weight` raised `0.30 -> 0.35`.
  2. `compute_distractor_compete_loss` (`ws2_losses.py:669-677`): penalizes `F.softplus(softcap(z_dist_peak) + 1.0)` on **spatial mask logits `logits` (`z`) only** — `occ_logits` is never passed to `compute_distractor_compete_loss`!
- **The Paradoxical AND-Gate Gradient Starvation:** Together, `--scale-norm-dustbin` + `distractor_compete` + `empty_max_logit` crush spatial peak mask logits `top_z` on absent frames (e.g., from $z \approx +1.0$ down to $z \approx -3.0$), directly lowering raw pixel-level `absent_FP` (`> 0` mask pixels). **However, crushing `top_z` turns OFF `joint_empty`'s gradient to `occ_logits`!** In `loss_kernels_q4_gen20d.py:524-536`:
  $$z_{\text{joint}} = -\ln(e^{-z} + e^{-o} + e^{-z-o}) = \operatorname{logit}\big(\sigma(z)\sigma(o)\big), \qquad \frac{\partial \ell_{\text{jemp}}}{\partial o} = w_{\text{jemp}} \cdot \sigma(z_{\text{joint}} + 1.0) \cdot \frac{e^{-o} + e^{-z-o}}{e^{-z} + e^{-o} + e^{-z-o}}$$
  - When mask peak is borderline ($z = +1.0$, $\sigma(z) = 0.731$) and $o = 0.0$ ($p_o = 0.50$): $z_{\text{joint}} = -0.552$, $\frac{\partial \ell_{\text{jemp}}}{\partial o} = 0.610 \times 0.634 = \mathbf{0.387}$.
  - Once mask peak is suppressed ($z = -3.0$, $\sigma(z) = 0.0474$) at the **exact same miscalibrated** $o = 0.0$ ($p_o = 0.50$): $z_{\text{joint}} = -3.714$, $r_o = 0.488$, $\sigma(z_{\text{joint}} + 1.0) = 0.0622$, so $\frac{\partial \ell_{\text{jemp}}}{\partial o} = \mathbf{0.0303}$ (**a `12.8×` collapse in downward gradient on `occ_logits`!**).
  - Thus, `B3` raising `empty_max_logit_weight: 0.30 -> 0.35` pushed `top_z` even lower, further **weakening** `joint_empty`'s downward pull on `occ_logits`!

#### Mechanism 3 (Improper Scoring Rule Magnification): `occ_mode="vfl"` (`gamma_neg = 0.5, floor = 0.80`) Is Not a Proper Scoring Rule
- **Code Anchors:** `src/second_opt/vos/loss_kernels_q4_gen20d.py:716-722`, `results_vos/specs/*.json` (`occ_mode="vfl"`, `occ_vfl_floor=0.8`, `occ_focal_gamma_neg=0.5`), plus dataset/aug prior shift in `P1/B1/B2` (`VIPSeg 10% + VOST 4.5..6% + OVIS 4% = 18.5..20.5%` near-zero-absent domains added, `sav_long` cut `0.50 -> 0.34` in `P1/B1/B2`, `occ_cooldown_floor: 0.15 -> 0.12/0.10`, plus **BUG-3** VOST/VIPSeg partial-void noise).
- **Closed-Form Stationary Point Proof:** Look at `loss_kernels_q4_gen20d.py:717-722`:
  $$\nabla_o \ell_{\text{pos}} = q_{\text{vfl}}(p_o - q_{\text{vfl}}) \quad (\text{ZERO focal damping on positives!}), \qquad \nabla_o \ell_{\text{neg}} = p_o^{\gamma_{\text{neg}}} \big(p_o - \gamma_{\text{neg}} p_o(1-p_o)\ln(1-p_o)\big) \approx (1 + \gamma_{\text{neg}}) p_o^{1 + \gamma_{\text{neg}}}$$
  For $\gamma_{\text{neg}} = 0.5$ and small $p_o \in [0.04, 0.09]$, $\nabla_o \ell_{\text{neg}} \approx 1.5 p_o^{1.5}$ (**`2.2× to 3.3×` weaker than standard BCE's $p_o$!**), while positives pull upward with full linear weight $q_{\text{vfl}}(p_o - q_{\text{vfl}}) \approx -0.64$. Setting expected gradient to zero for true conditional visibility posterior $\pi = P(g_v = 1 \mid x) \ll 1$:
  $$1.5 (1 - \pi) (p_o^*)^{1.5} \approx \pi q_{\text{vfl}}(q_{\text{vfl}} - p_o^*) \implies p_o^* \approx \left(\frac{q_{\text{vfl}}^2 \, \pi}{1.5(1 - \pi)}\right)^{2/3}$$
  - At $\pi = 0.015$ (clean `A6` low-ambiguity absent feature regime, $q_{\text{vfl}} \approx 0.85$): $p_o^* \approx (0.0073)^{2/3} = \mathbf{0.038}$ (matching `A6` `clean_abs_occ = 0.047`).
  - At $\pi = 0.050$ (modest ambiguity from Mechanism 1 `mem_corrupt=0.25` + `P1/B1/B2` higher visible prior): a proper scoring rule (BCE) predicts $\pi = \mathbf{0.050}$, whereas VFL ($\gamma_{\text{neg}}=0.5$) inflates $p_o^*$ to $(0.0253)^{2/3} = \mathbf{0.086}$ (**`+0.036` pure improper-scoring distortion**, matching `B1_v3` `clean_abs_occ = 0.0885`!).

#### Mechanism 4: Transition Boundary Inertia (`temp_consist_occ = 0.03` in `P1/B1/B2`) & Two-Sided Absent `occ_kd` in Live `B4_v3`
- **Code Anchors:** `src/second_opt/vos/ws2_losses.py:395-403` (`temp_consist_occ`), `src/second_opt/vos/self_kd.py:1049-1054, 1153-1166` (`occ_kd` — see **BUG-6**).
- In `P1/B1/B2`, `temp_consist_occ_weight = 0.03` penalized `(p_occ[t] - p_occ[t-1])^2` gated ONLY on `same_vis` without detaching `t-1`, creating transition inertia (`~+0.006..+0.008`, which `B3` fixed by setting `temp_consist_occ_weight = 0.0`).
- However, in live `B4_v3`, `self_kd.py` distills from `Soup3` (`mean(occ_prob) = 0.175` SA-V / `0.271` LVOS-v2) using **symmetric two-sided KL** on absent frames up to `occ_abs_max = 0.35`, actively pulling `B4_v3`'s absent `occ_logits` **upward** toward `Soup3`'s miscalibrated floor (see **BUG-6** below).

---

## 3. Detailed Verifiable Bugs (`file:line` + Trigger + Minimal Patch)

### BUG-1 [P1]: Silent `1024:16` Fallback Cliff in `acv_q2_sm103.py` (`1 GiB` Transient Cap Rejects `1024:16` Fwd & Bwd — `+35..55 ms/step`)
- **Location:** `src/second_opt/vos/sm103_speedups/acv_q2_sm103.py:49, 535-604`
- **Code & Exact Trigger:**
  At `line 49`, `MAX_SM103_TRANSIENT_BYTES = 1024 * 1024 * 1024` (`1.0 GiB`). In `_can_use_sm103_acv` (`lines 599-600`):
  ```python
  mult = 2 if is_backward else 1
  if B * mult * T * N * N * 4 > MAX_SM103_TRANSIENT_BYTES:
      return False
  ```
  In Stage-3 (`1024:16`, `B = 2, T = 16, N = 64 * 64 = 4096`):
  - **Forward (`mult = 1`):** `2 * 1 * 16 * 4096 * 4096 * 4 = 2,147,483,648 B = 2.0 GiB > 1.0 GiB` → **`False`!**
  - **Backward (`mult = 2`):** `2 * 2 * 16 * 4096 * 4096 * 4 = 4,294,967,296 B = 4.0 GiB > 1.0 GiB` → **`False`!** (Even at `B = 1` or `T = 8, B = 2` backward, `2.0 GiB > 1.0 GiB` → **`False`!**)
  When `_can_use_sm103_acv` returns `False`, execution silently falls back (`lines 1126-1148`) to `second_opt.vos.corr_kernels` (`acv_cost_volume_triton`), which runs 5 separate Triton passes with **`568–1,000 B` of register spills per thread** and recomputes `q @ k^T` ~10× across forward + backward (`+35–55 ms/step` penalty at `1024:16`).
- **Minimal Patch:** Every `(b, t)` slice in ACV is completely independent (`q, k` have shape `[B, T, N, C]` and `S` is `[B*T, N, N]`). Loop in chunks of `t_chunk = max(1, MAX_SM103_TRANSIENT_BYTES // (B * mult * N * N * 4))` (`t_chunk = 8` in fwd → `M = B * 8 * 4096 = 65,536`; `t_chunk = 4` in bwd → `M = 32,768`, both saturating `tcgen05` `128×128` CTAs at 100% occupancy while capping transient `S` / `[S; dA]` strictly `<= 1.0 GiB`):
  ```python
  # acv_q2_sm103.py:599-600 — check single-frame slice fit instead of unchunked B*T:
  if N * N * 4 * mult > MAX_SM103_TRANSIENT_BYTES:
      return False
  # In sm103_acv_fwd / sm103_acv_bwd: slice bt_step = max(1, MAX_SM103_TRANSIENT_BYTES // (mult * N * N * 4))
  # over flattened BT = B * T, reusing a single preallocated [bt_step * mult, N, N] fp32 scratch buffer.
  ```

---

### BUG-2 [P1]: `g14_opt_step_sm103.py` Misses 100% of 8-GPU ZeRO-1 `NorMuon` Buckets and Regresses Below Unpatched 2D-TMA Triton (`+1.5..3.0 ms/step`)
- **Location:** `src/second_opt/vos/sm103_speedups/g14_opt_step_sm103.py:26, 38, 285-287, 341-362, 532-555`
- **Code & Exact Trigger:**
  1. Unsharded 1-GPU matrix counts in `corrgdn2_..._gmoe_a_2048_l8` are `(8, 2048, 7680)`, `(4, 2048, 4352)`, `(4, 2048, 2176)` (`16` matrices total across 4 dense MLPs + 4 shared FFNs). Under **8-GPU ZeRO-1 sharding** (`shard_optimizer=True`, `optimizers/__init__.py:352`), each rank owns **`K = 1` or `K = 2`** matrices per canonical bucket (and `K = 1..2, R = 512..1024` in `post_aux_conv_opt`).
  2. `syrk_supported` (`lines 285-287`) enforces:
     ```python
     nc = R // _BN  # _BN = 256 -> nc = 8 for R = 2048 -> nc * (nc + 1) = 72
     if K * nc * (nc + 1) < _num_sms(X.device):
         return False
     ```
     On B300 (`_num_sms = 148` / `160`), `K = 1 -> 72 < 148` and `K = 2 -> 144 < 148`: **`syrk_supported` returns `False` on 100% of buckets in 8-GPU DDP!**
  3. Worse, despite lines `26, 38, 286` stating *"fallbacks always call the recorded original"* (`muon.py`'s 1-launch Blackwell 2D-TMA upper-triangle `_batched_syrk_bf16_2dtma_kernel` / `_batched_ns_poly_bf16_2dtma_kernel`), `_syrk_impl` (`line 540`) and `_poly_impl` (`line 554`) call `_syrk_exact_fallback` and `_poly_exact_fallback` (`lines 341-362`)!
  4. Across `6` Polar-Express steps per bucket, `_poly_exact_fallback` captures full-square `torch.bmm(A, A^T, out_dtype=fp32)` (`2×` upper-tri FLOPs), `torch.eye(2048, dtype=fp32)`, and `~13` full-matrix FP32 elementwise/transpose/cast/copy kernels per NS step (`~84` kernels/bucket instead of `6`!) into `NorMuon`'s CUDAGraph.
- **Minimal Patch:**
  1. In `_syrk_impl` (`line 540`) and `_poly_impl` (`line 554`), delegate non-aliased fallbacks to `slot.original()` (matching `_bias_impl` at `line 563`):
     ```python
     if out is None or not _tensors_overlap(X, out):
         return slot.original()(X, out=out, use_tma=use_tma, block_size=block_size,
                                block_k=block_k, num_stages=num_stages, num_warps=num_warps)
     return _syrk_exact_fallback(X, out=out)
     ```
  2. In `syrk_supported` (`line 286`), lower the tile threshold from `_num_sms(X.device)` to `72` (since `_launch_syrk` at `line 305` already launches `grid0 = min(n_tiles, _num_sms(X.device))`, cleanly running 1 wave of `72` or `144` warp-specialized `tcgen05` CTAs for `K=1, 2` at `R=2048`!).

---

### BUG-3 [P1]: False Absent Supervision on VOST / VIPSeg Partial-Void (`255`) Frames in `loss_kernels_q4_gen20d.py` & `ws2_losses.py`
- **Location:** `src/second_opt/vos/loss_kernels_q4_gen20d.py:1184-1224, 5252-5289, 11021-11042` and `src/second_opt/vos/ws2_losses.py:545-556, 673` (contrast with `src/second_opt/vos/pre_mem_vis.py:206-207` and `src/second_opt/vos/self_kd.py:995-997`).
- **Code & Exact Trigger:**
  1. In `vos_aug_triton.py:930-954`, out-of-bounds affine/crop pixels return `0` (not `1`) for `ignore_packed`, so `ign == 1` (`valid_cnt < HW`) occurs **strictly** on genuine dataset `255` void/ignore regions (VOST `ignore_region` during object transformations/breakup; VIPSeg `255` void pixels).
  2. Both `pre_mem_vis.py:206-207` and `self_kd.py:995-997` recognize that when `fg_cnt == 0` (`gt_vis == False`) and `valid_cnt < HW` (`any_void`), the target object's visibility is **unknown** (it may lie inside the `255` void mask!) and gate out visibility supervision via `not_void_unknown = gt_vis | (valid_cnt >= float(HW))`.
  3. In contrast, `loss_kernels_q4_gen20d.py:1184-1208` (`_vos_q4_stats_merged_kernel`, and `5252-5276`, `11021-11042`) only checks `has_vp = (s1 > 0.0)` (`100%`-void frames!):
     ```python
     gt_vis = tl.where(s0 > 0.0, 1.0, 0.0)
     has_vp = tl.where(s1 > 0.0, 1.0, 0.0) if GUARD_OCC_HAS_VP else 1.0
     emp_fw = (1.0 - gt_vis) * has_vp * frame_sup
     fw_occ = has_vp * frame_sup
     ```
     And `ws2_losses.py:554, 673` (`compute_distractor_compete_loss`) sets `absent = (~gt_visible) & has_valid` where `has_valid = (~ign).any()`.
  4. **Trigger:** On any VOST transformation frame or VIPSeg partial-void frame where the target object is covered by `255` void pixels while background pixels remain valid (`s0 == 0, 0 < s1 < HW`), `q4_gen20d` and `ws2_losses` set `gt_vis = 0, fw_occ = 1, emp_fw = 1, absent = True` — falsely supervising `occ_head`, `S4OccIoUHead`, `empty_max_logit`, `joint_empty`, and `distractor_compete` to predict **absent** on a visible/transforming object!
- **Minimal Patch:** Align `q4_gen20d` and `ws2_losses` with `pre_mem_vis.py` / `self_kd.py` by gating absent-frame (`gt_vis == 0`) supervision on `no_void = (s1 >= float(HW) - 0.5)` (or `(float(HW) - s1) < 16.0` to tolerate 1-pixel morphological boundary ignore):
  ```python
  # loss_kernels_q4_gen20d.py:1192-1208 (and 5260-5276, 11029-11042):
  known_abs = (s1 >= (HW_f - 0.5)) if GUARD_OCC_HAS_VP else (s1 > 0.0)
  emp_fw = (1.0 - gt_vis) * tl.where(known_abs, 1.0, 0.0) * frame_sup
  fw_occ = tl.where(s0 > 0.0, has_vp, tl.where(known_abs, 1.0, 0.0)) * frame_sup
  # ws2_losses.py:554:
  has_no_void = valid_f.sum(dim=(-2, -1)) >= float(H * W - 0.5)  # use (~gt_visible) & has_no_void for absent
  ```

---

### BUG-4 [P1]: `synthetic_t16.py` `_propagate_synth_supervise_mask` Misaligns Source Frame Indices Across Modes 0–3
- **Location:** `src/second_opt/vos/synthetic_t16.py:425-482, 1351-1373`
- **Code & Exact Trigger:**
  `_propagate_synth_supervise_mask` (`lines 1351-1373`) checks `has_endpoint_only = bool((~sup_a[:, 1:-1]).any().item())` and writes:
  ```python
  sup_out[:, 1:-1] = torch.where(ep_col, torch.zeros_like(sup_out[:, 1:-1]), sup_out[:, 1:-1])
  sup_out[:, -1] = torch.where(ep_mask, sup_a[:, -1], sup_out[:, -1])
  ```
  Compare this against `_synth_t16_build_recipe_kernel` (`lines 425-482`, `T_in = 8 -> T_out = 16`):
  1. **Mode 0 (`45%` of synthetic clips, `lines 433-444`):** `t = 10` comes from `sa = 7` (the actual supervised endpoint of `batch_a`!), `t = 4..6` and `t = 11..12` are **known synthetic occlusion gaps** (`occ_f = 1` -> GT mask is deterministically empty even for endpoint-only clips!), and **`t = 15` comes from `sa = 19 - 15 = 4` (an UNSUPERVISED intermediate frame of `batch_a` with empty/unannotated mask!)**. `_propagate_synth_supervise_mask` copies `sup_a[:, 7] = True` onto `t = 15` (training on unannotated `A[4]`'s all-zero mask as if the target vanished!), while zeroing supervision on the true annotated endpoint `t = 10` (`A[7]`) and on the known synthetic gaps `t = 4..6, 11..12`!
  2. **Modes 1 & 3 (`40%` of clips, `lines 445-456, 469-482`):** `A[7]` lands at `t = 7` or `t = 8` (zeroed!), while `t = 15` comes from `sa = 0` (`A[0]`, already supervised, not `A[7]`).
  3. **General Sparse Supervision (VOST / VIPSeg sparse frame annotations):** Any clip with at least one unsupervised middle frame triggers `ep_mask = True`, wiping out **all** valid supervised middle frames (`t = 1..14`) and assigning `sup_a[:, -1]` to whichever `sa` landed at `t = 15`.
- **Minimal Patch:** Propagate `sup_out[b, t]` directly inside `_synth_t16_build_recipe_kernel` (and gather by `sa` in `_synthesize_pytorch_ref`) using the exact per-frame recipe `(sa, occ_f)`:
  ```python
  # Inside _synth_t16_build_recipe_kernel (for each output frame t with source sa and gap flag occ_f):
  # Synthetic occlusion gaps (occ_f != 0) have deterministically empty target masks (valid GT absent);
  # non-gap frames inherit the exact source frame's supervision flag sup_a[b, sa]:
  sup_t = True if (occ_f != 0) else tl.load(SupA_ptr + b * T_in + sa)
  tl.store(SupOut_ptr + b * 16 + t, sup_t)
  ```

---

### BUG-5 [P1]: Redundant `check_active_nonfinite=True` Full-`dout` Scan in `g14_gmoe_bwd_sm103.py` & `g8_gmoe_gather_opt.py` (`+9..13 ms/step`)
- **Location:** `src/second_opt/vos/sm103_speedups/g14_gmoe_bwd_sm103.py:443`, `src/second_opt/vos/sm103_speedups/g8_gmoe_gather_opt.py:451, 859`, and `src/second_opt/vos/sm103_speedups/gmoe_bf16_align128_bwd_dw.py:297-338, 653-661`
- **Code & Exact Trigger:**
  In `gmoe_bf16_align128_bwd_dw.py:303-307`, `_zero_gate_exact_dgate_kernel`'s own docstring notes that `CHECK_ACTIVE_NONFINITE=False` is designed for `G8`/`G14` because `_g8_dswiglu_inplace_kernel` **already** multiplies active `dout_scaled` by `gate_r` (`dy_r = dy_u * gate_r`), propagating any `Inf`/`NaN` in `dout` into `dgate_r` without dividing by `gate_r`! Only `gate_r == 0.0` rows (`0 * Inf = NaN` suppressed if skipped) could ever need `refine_zero_gate_dgate_`.
  Yet `g14_gmoe_bwd_sm103.py:443` and `g8_gmoe_gather_opt.py:451, 859` hardcode `check_active_nonfinite=True`!
  - At `1024:16` (`R = 2,097,152`, padded `M_pad = 2,097,408`): `_zero_gate_exact_dgate_kernel` launches **`grid = (2,097,408,)` 1-row CTAs with `num_warps=4` (`128` threads/CTA)** per GMoE layer!
  - Across `4` GMoE layers × `2` microbatches = **`16,779,264` CTAs/step (`~7,088` full GPU waves/step!)**, where `CHECK_ACTIVE_NONFINITE=True` forces every single row (`gate_r != 0`) to do a random `src[row]` gather of `512` BF16 elements of `dout` (**`17.18 GB/step` of random HBM reads**), and in the `gate_r != 0` branch (`lines 322-327`) only lanes `0..15` (`offs_n < 16`) touch `dout` while **112 of 128 threads (87.5%) sit completely idle**!
  - Furthermore, under `B4_v3`'s router (`softcap = 3.5` + `sigmoid` + `norm_topk` + `routed_scale = 3.0`), `gate_r` is bounded strictly inside `(0.24, 7.76)` — **`gate_r == 0.0` occurs on literally `0` rows**!
- **Minimal Patch:**
  1. Immediately change `check_active_nonfinite=True` → `check_active_nonfinite=False` at `g14_gmoe_bwd_sm103.py:443` and `g8_gmoe_gather_opt.py:451, 859` (so active finite/non-finite rows already handled by `_g8_dswiglu_inplace_kernel` early-exit immediately after reading scalar `gate_r`!).
  2. Tile `_zero_gate_exact_dgate_kernel` to `BLOCK_R = 64` rows/CTA (`grid = (cdiv(M_pad, 64),) = 32,772` CTAs instead of `2,097,408` CTAs — a **`64×` CTA reduction**!).

---

### BUG-6 [P1]: Two-Sided Absent-Frame `occ_kd` in Live `B4_v3` (`self_kd.py`) Pulls Student `occ_prob` Upward Toward Miscalibrated Teacher
- **Location:** `src/second_opt/vos/self_kd.py:1049-1054, 1153-1166`
- **Code & Exact Trigger:**
  In `compute_born_again_self_kd_loss`, absent frames (`~gt_vis`) are gated at `occ_abs_max = 0.35` (`line 1051`: `abs_agree = (~gt_vis) & (p_to_all <= float(occ_abs_max))`) and trained with **symmetric two-sided binary KL** at `T_o = 1.5` (`lines 1156-1161`):
  $$\frac{\partial \mathcal{L}_{\text{occ\_kd}}}{\partial z_s} = w_{\text{kd}} \cdot w_{\text{occ}} \cdot T_o \cdot \big(\sigma(z_s / T_o) - \sigma(z_t / T_o)\big)$$
  In `B4_v3`, the teacher is `Soup3` (`clean_abs_occ = 0.073..0.093`, overall absent `mean(occ_prob) = 0.175..0.271`, so the vast majority of absent frames satisfy `p_t <= 0.35`!). Whenever the student predicts a **better-calibrated** absent probability (e.g. $p_s = 0.03, z_s = -3.48$) than `Soup3` ($p_t = 0.12, z_t = -1.99$), `occ_kd` applies an **upward** gradient on $z_s$:
  - Upward KD pull: $0.15 \times 0.5 \times 1.5 \times (\sigma(-2.32) - \sigma(-1.33)) = 0.1125 \times (0.0895 - 0.2092) = \mathbf{-0.0135}$ (pushes $z_s$ **UP**!).
  - Downward GT VFL push (`loss_kernels_q4_gen20d.py:721`, $\gamma_{\text{neg}}=0.5$): $0.5 \times 0.03^{0.5} \times (0.03 + 0.0147) = \mathbf{+0.0039}$.
  **`occ_kd` pulls absent `occ_logits` UP `3.5×` harder than GT VFL pushes them down!**
- **Minimal Patch:** On known GT-absent frames (`~gt_vis`), `occ_kd` must be **one-sided** (only penalize the student when `z_so_all > t_occ_safe`, never pull `z_so_all` *up* on a GT-absent frame!) and tighten `occ_abs_max` from `0.35` → `0.12`:
  ```python
  # self_kd.py:1154:
  occ_one_sided_ok = gt_vis | (z_so_all > t_occ_safe)
  occ_term_gate = occ_frame_gate & occ_one_sided_ok
  ```

---

### BUG-7 [P1]: Unsynced DDP Denominator in `_compute_k1_mem_quality_loss` (`train_vos.py`) Biases `S4OccIoUHead` Multi-Rank Gradients up to `30×`
- **Location:** `src/second_opt/vos/train_vos.py:4095-4130, 18711`
- **Code & Exact Trigger:**
  Active in all `Flagship v3` runs (`--s4-occ-iou-head --pred-iou-loss-weight 0.15`). While main mask/occ losses (`sync_ddp_denoms=True`), `pre_mem_vis.py:217-219`, and `ws2_losses.py:674-675` synchronize visible/absent frame counts via `dist.all_reduce`, `_compute_k1_mem_quality_loss` (`lines 4127-4129`) divides strictly by the **rank-local** visible frame count:
  ```python
  denom = vis_w.sum().clamp_min(1.0)
  loss_iou = (F.smooth_l1_loss(pred_iou, target_iou, reduction="none", beta=0.05) * vis_w).sum() / denom
  ```
  At `1024:16` (`mbs = 2`, `15` non-ref frames/clip = `30` frames/rank), a rank sampling 2 heavily occluded clips (`vis_w.sum() = 1`) weights its single frame **`30×` more heavily** in DDP's averaged gradient than a rank with `30` visible frames (`vis_w.sum() = 30`).
- **Minimal Patch:** Pass `sync_ddp=sync_loss_denoms_ddp` and `all_reduce` `denom = vis_w.sum()` across `dist.group.WORLD` (`denom = (denom / world_size).clamp_min(1.0)`), or pack `vis_w.sum()` into the batched per-microbatch loss-denominator `all_reduce` (**OPT-8**).

---

### BUG-8 [P2]: `self_kd.py` `every_n=2` Uncompensated Effective Weight + Alternating-Norm Distortion of `FusedGPUZClip` `(mu, var)`
- **Location:** `src/second_opt/vos/self_kd.py:800-820` and `src/second_opt/vos/ema_clip.py:571-599, 654-682`
- **Trigger & Impact:** In `B4_v3` (`--self-kd-weight 0.15 --self-kd-every-n 2`), `compute_self_kd_weight` (`lines 811-813`) returns `(w, True)` on odd steps and `(0.0, False)` on even steps without `× every_n` scaling (halving expected KD gradient contribution to `0.075`). Simultaneously, `FusedGPUZClip` updates a **single** `(mu, var)` log-norm EMA (`alpha=0.97`) across alternating `L_gt` and `L_gt + 0.15 L_kd` steps: step-to-step norm toggling inflates `var` while keeping `mu` midway between the two regimes, biasing clip events onto KD steps.
- **Minimal Patch:** Add `--self-kd-compensate-every-n` (or document `w_eff = w / every_n`) and maintain separate `(mu_kd, var_kd)` vs `(mu_base, var_base)` slots (or normalize `log_gn` by `(1 + w_kd)` before ZClip EMA update).

---

### BUG-9 [P2]: Slot-63 Bucket Collision & Multi-CTA `atomicAdd` Non-Determinism in Standalone `csrc/ddp_bf16_zclip_hook.cu`
- **Location:** `src/second_opt/vos/csrc/ddp_bf16_zclip_hook.cu:31, 334-340`
- **Trigger & Impact:** When `--cpp-ddp-zclip-hook` is used **without** `--walnut-fast-stack-v1` (note: live `B4_v3` enables `--walnut-fast-stack-v1`, which replaces this hook with `G14DetBF16ZClipCppHookState` in `g14_det_ddp_cpp_and_okls_sm103.py` and asserts `is_g14_deterministic` at `train_vos.py:13357`), `kMaxBucketSlots = 64` clamps every bucket `b_idx >= 63` onto `slot = 63` (`const int64_t slot = (b_idx >= 0 && b_idx < kMaxBucketSlots) ? b_idx : (kMaxBucketSlots - 1)`), causing concurrent cross-bucket `atomicAdd(bucket_sq_slot, bsum)` races (plus intra-bucket multi-CTA `atomicAdd` order jitter) whenever `bucket_cap_mb <= 25` produces `> 64` buckets on the 1.53B-param GMoE model.
- **Minimal Patch:** Raise `kMaxBucketSlots` to `256` (matching `_zclip_finalize_from_buckets_kernel` `MAX_BUCKETS=256`) or port `G14-A`'s two-pass deterministic CTA scratch reduction directly into `ddp_bf16_zclip_hook.cu`.

---

### BUG-10 [P2]: Hardcoded cuDNN `ENGINE_GLOBAL_INDEX = 5` & Silent Non-Deterministic `1+ GiB` Fallback in `g11_sdpa_bprop_sm103.py`
- **Location:** `src/second_opt/vos/sm103_speedups/g11_sdpa_bprop_sm103.py:70-71, 105-155`
- **Trigger & Impact:** `_make_plan` hardcodes cuDNN internal `ENGINE_GLOBAL_INDEX = 5` with knob `STAGES = 2`. If cuDNN rejects engine `5` at `1024:16` (`s_q = 4096, s_kv = 12288` in `G23-B` AsymKV!) or renumbers engines across minor cuDNN releases, `plan_for` returns `0`, silently falling back (`lines 134-155`) to PyTorch's default cuDNN heuristic plan (`> 1 GiB` workspace + non-deterministic `atomicAdd` `dQ`/`dK`/`dV` reduction).
- **Minimal Patch:** Query cuDNN `BEHAVIOR_NOTES` for deterministic engines dynamically via `cudnnBackendGetAttribute(..., CUDNN_ATTR_ENGINECFG_ENGINE, ...)` when engine `5` fails `finalize()`, logging a one-time rank-0 warning if deterministic engine selection is unavailable.

---

### BUG-11 [P2]: Wrong Kernel Checked in `_bc_grid` Guard in `hyena_a_to_h_and_seam_fusions.py` (`_impl_seam2_nvfp4_quant_fwd`)
- **Location:** `src/second_opt/vos/sm103_speedups/hyena_a_to_h_and_seam_fusions.py:2491-2503, 2589, 2915-2926`
- **Trigger & Impact:** When `is_btchw=True` and `causal_temporal=True`, `_impl_seam2_nvfp4_quant_fwd` validates `_bc_grid(c1d_fn, 1, B * C)` on `c1d_fn = _nvsubq_conv1d_t_btcs_to_bcts_fwd_kernel`, then at `line 2589` actually launches `_q3_conv1d_t_bhl_fwd_kernel[_bc_grid(_q3_conv1d_t_bhl_fwd_kernel, ...)]` — if `B * C > 65535` (`_CUDA_MAX_GRID_YZ`) and `_q3_conv1d_t_bhl_fwd_kernel` lacks `BC_ON_X`, `_bc_grid` returns `None` and crashes with `TypeError: 'NoneType' object is not subscriptable` instead of falling back cleanly.
- **Minimal Patch:** Set `c1d_fn = _so_hnd._q3_conv1d_t_bhl_fwd_kernel if causal_temporal else (_so_nvsubq._nvsubq_conv1d_t_btcs_to_bcts_fwd_kernel if is_btchw else _so_nvsubq._nvsubq_conv1d_t_bcts_fwd_kernel)` at `lines 2491` and `2916`.

---

### BUG-12 [P2]: Missing Forward-Altering Architecture Keys in `model_soup.py` (`validate_soup_donor_configs`)
- **Location:** `src/second_opt/vos/model_soup.py:30-45, 177`
- **Trigger & Impact:** `CRITICAL_MODEL_CONFIG_KEYS` omits parameter-free forward-altering `model_config` fields (`use_v_rmsnorm`, `gmoe_stabilize_v2`, `gmoe_yg_softcap_c`, `gmoe_routed_scale`, `gmoe_router_logit_softcap`, `mfbank_inward_logit_scale`, `scale_norm_dustbin`). Donors differing in any of these flags have identical `state_dict` tensor shapes (`validate_compatible_state_dicts` passes!) and silently average incompatible weights under `donors[0]`'s metadata (`line 177`). (Verified safe for `Soup2`/`Soup3`/`B4_v3`, which share identical configs, but hazardous for cross-ablation soups).
- **Minimal Patch:** Append `("use_v_rmsnorm", "gmoe_stabilize_v2", "gmoe_yg_softcap_c", "gmoe_routed_scale", "gmoe_router_logit_softcap", "mfbank_inward_logit_scale", "scale_norm_dustbin", "s4_occ_scale_norm")` to `CRITICAL_MODEL_CONFIG_KEYS`.

---

## 4. Concrete, Non-Trivial Optimization Opportunities (`1024:16` `ms/step`, VRAM, & Calibration)

### OPT-1 (`-35 to -55 ms/step`, `<= 1.0 GiB` Transient HBM): `T`-Chunked `tcgen05` ACV at `1024:16` (`acv_q2_sm103.py:599-600`)
- **Why Non-Trivial:** Restores `sm_103a` `tcgen05` warp-specialized MMA + online-softmax fusion across both forward and backward at `1024:16` (`B=2, T=16, N=4096`), eliminating the silent `corr_kernels` fallback (`568–1000 B` register spills + `10×` `q@k^T` recomputes). See **BUG-1** for exact `bt_step` chunking implementation.

### OPT-2 (`-9 to -13 ms/step`, `-17.2 GB/step` Random HBM): Disable Redundant `check_active_nonfinite=True` + Fuse `G14` `gate_r`/`dgate` Gather/Scatter (`g14_gmoe_bwd_sm103.py:431-457`)
- **Part A (`1`-line immediate win, `~7–10 ms/step`):** Pass `check_active_nonfinite=False` + `BLOCK_R=64` in `g14_gmoe_bwd_sm103.py:443` and `g8_gmoe_gather_opt.py:451, 859` (see **BUG-5**).
- **Part B (`~2–3 ms/step` + `-128` launches/step):** In `g14_bwd_v2_impl` (`lines 431-457`), `gate_r = gate_flat.index_select(0, inv)` and `dgate_flat.index_copy_(0, inv, dgate_r)` + `.view_as().to()` + `_zero_fill_unrouted_rows_` launch 16 separate PyTorch kernels per GMoE layer (`128`/step). Passing `gate_flat` + `inv` directly into `_g8_dswiglu_inplace_kernel` (reading `gate_flat[inv[r]]` and writing `dgate_flat[inv[r]] = dgate_r`) eliminates both `[R]` temporary buffers and all 16 indexing/cast launches per layer.

### OPT-3 (`-8 to -12 ms/step`, `-1.5 to -2.0 GiB/layer` VRAM): Fuse `yg_softcap_c` Into `_g8_combine_kernel` Epilogue (`gmoe/layers.py:975-986`, `g8_gmoe_gather_opt.py:209-236`)
- **Why Active & Huge in `B4_v3`:** `B4_v3` runs `compile=False`, `gmoe_stabilize_v2=True`, `gmoe_routed_scale=3.0` (`scale_g = 2.0`), `gmoe_yg_softcap_c=12.0`. At `1024:16`, `[B*T*N, D] = [131072, 2048]` (`268.4M` elements = `512 MiB` BF16 / `1.0 GiB` FP32). Currently `gmoe/layers.py:975-986` runs **6 eager full-tensor ops per GMoE layer**:
  1. `_g8_combine_kernel` multiplies by `scale_g = 2.0` (`g8_gmoe_gather_opt.py:232`), then `layers.py:975` immediately allocates a duplicate `[131072, 2048]` BF16 tensor `z_exp = z * (1.0 / self.scale_g)` just to undo `scale_g` for telemetry!
  2. `zf = z.float()` (`1.0 GiB` FP32) -> `zf * zf` (`1.0 GiB`) -> `mul_(inv_c2)` -> `add_(1.0)` -> `rsqrt()` (`1.0 GiB` saved for bwd) -> `(zf * r).to(z.dtype)` (`512 MiB`), plus 6 backward launches (`~52 GiB/step` HBM traffic across 4 GMoE layers × 2 microbatches!).
- **Implementation:** Pass `YG_SOFTCAP_INV_C2 = 1.0 / (c * c)` into `_g8_combine_kernel` (`g8_gmoe_gather_opt.py:232`), applying `acc = acc * tl.rsqrt(1.0 + acc * acc * inv_c2)` in FP32 registers before storing `z` (and computing telemetry norm in-kernel or only on `log_every` steps), and apply the 1-line analytical Jacobian $\frac{\partial}{\partial u}\frac{u}{\sqrt{1 + u^2/c^2}} = (1 - \tilde{z}^2/c^2)^{3/2} \cdot dy$ inside `g14` combine-backward (`_g14_dx_s_dgate_from_saved_y_kernel`).

### OPT-4 (`-4 to -7 ms/KD-step`, `-2.9 to -3.8 GiB` Persistent VRAM, `-2.1 GiB` Peak Transient VRAM): Fused Triton `self_kd` Mask-KL Kernel + `--self-kd-teacher-dtype bf16` (`self_kd.py:715, 749-750, 1089-1148`)
- **Persistent VRAM Win (`-2.9 to -3.8 GiB/GPU`):** `B4_v3` sets `--self-kd-teacher-dtype fp32` (`1.53B` params × `4 B` = `6.12 GiB`) **and** `load_frozen_self_kd_teacher` (`self_kd.py:749-750`) calls `refresh_bf16_shadows_from_weights(teacher)`, allocating **both** FP32 `.weight` and duplicate BF16 `._w_bf16` GMoE expert shadows on a permanently frozen `.eval()` teacher whose forward runs under `torch.amp.autocast("cuda", dtype=torch.bfloat16)` (`line 898`)! Storing the frozen teacher in `bf16` (keeping only norm/router FP32 buffers if desired) halves teacher storage with bit-identical BF16 autocast GEMMs.
- **Speed & Transient VRAM Win (`-4 to -7 ms/KD-step`, `-2.1 GiB` transient):** `self_kd.py:1089-1148` runs eager PyTorch over full `[2, 15, 1, 1024, 1024]` (`31.46M` pixels = `125.8 MiB` per FP32 tensor), materializing **~21 full-resolution FP32 intermediates** (`z_sm, z_tm, p_t_raw, margin_t, z_s_t, z_t_t, p_t_t, log_p_t, log_1mp_t, log_p_s, log_1mp_s, kl_pix, pix_w, ...`, `~2.1 GiB` peak transient HBM + `~35` launches/microbatch). A single 2-pass Triton kernel (Pass 1: read BF16/FP32 `z_s, z_t`, `ign`, `frame_gate` → accumulate `[BT]` `kl_sum` and `w_sum` in registers; Pass 2 backward: write `dz_s = (T * (sigmoid(z_s/T) - sigmoid(z_t/T))) * pix_w / denom`) cuts HBM traffic by **`> 15×`**.

### OPT-5 (`-4 to -7 ms/step`): Enable CUTLASS `F.grouped_mm` or `d_out=512` Persistent Gluon for GMoE `fc2` (`gmoe/layers.py:540-565`, `g8_gmoe_gather_opt.py:186, 1203`)
- **Why `--gmoe-use-gluon-fc2-combine-tma` Is Currently a Dead No-Op in `B4_v3`:** `B4_v3` explicitly passes `"gmoe_use_gluon_fc2_combine_tma": true` (`spec:148`), **but** `gluon_dims_ok` (`gmoe/layers.py:548-557` and `gluon_tcgen05_moe.py`) restricts `d_in <= 256` and `d_out <= 256`! Because `Flagship v3` uses `d_ff = 384` and `d_g = 512`, `gluon_dims_ok` is `False`: forward `fc2` silently falls back to Triton `grouped_mm_nt` (`triton_grouped.py`), while `fc1` already enjoys `G13` persistent warp-specialized Gluon `tcgen05` (`g13_gmoe_fc1_gluon_sm103.py`).
- **Implementation:** At `1024:16`, average expert load is `R / E = 2,097,152 / 256 = 8,192` tokens/expert (`M >> K, N`). Extending the `G13` persistent `128×256` warp-specialized Gluon template (`2` N-tiles of `256` per expert row block for `d_out = 512, d_in = 384`, `3` K-steps of `128`!) or dispatching `torch.nn.functional.grouped_mm` (cuBLAS/CUTLASS `sm_103a` `tcgen05` grouped GEMM) on `fc2` fwd + `dact` bwd recovers `4–7 ms/step`.

### OPT-6 (`-4 to -6 ms/step`, `-1.18 GiB` Saved VRAM): Fuse `_apply_v_rmsnorm` Into S15 FA3D QKV Prep (`attention_3d.py:6827-6832, 7628, 8079`)
- **Root Cause:** `--use-v-rmsnorm` (`spec:280`) calls eager `_apply_v_rmsnorm`:
  ```python
  def _apply_v_rmsnorm(v: torch.Tensor, eps: float) -> torch.Tensor:
      vf = v.float()
      return (vf * torch.rsqrt(vf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(v.dtype)
  ```
  Under `--no-compile`, across `4` `'A'` layers (`[2, 16, 4096, 16, 128]` local `V` + `[2, 16, 12288, 16, 128]` AsymKV `V`), this launches `13` eager aten kernels/layer (`104`/step) and saves FP32 `vf` + `rsqrt` (`~1.18 GiB` saved autograd tensors!) across backward. Fusing parameter-free `head_dim=128` RMSNorm into S15 QKV split/pack (saving only `[B, T, S, H]` FP32 `rstd`, `16 MiB` total!) saves `1.18 GiB` VRAM and `4–6 ms/step`.

### OPT-7 (`-3 to -5 ms/step`): Enable W3-4 `--overlap-trunk-opt` for `grad_accum > 1` + Overlap OKLS BG Cholesky With `forward_teacher` (`train_vos.py:15574, 15626-15634, 18448`)
- **Root Cause:** `B4_v3` requests `"overlap_trunk_opt": true` (`spec:28`), **but** `train_vos.py:15574` disables it whenever `int(args.grad_accum) != 1` (`grad_accum = 2` in `B4_v3`!).
- **Implementation:** Defer `wait_trunk_ready` only after the final accumulation step (`micro_step == ga_int - 1`) and call `_drain_deferred_trunk(zero_matrix_grads=True)` right before `micro_step == 0` of step `s + 1`. Because `micro_step == 0` runs GPU Triton augs **and** (on odd steps) `self_kd.forward_teacher` (which touches **zero** student parameters or gradients!), the entire `NorOKLS` + `NorMuon` trunk update + ZeRO-1 BF16 `all_gather` + OKLS `launch_pending_bg_refresh` overlaps 100% behind augs + `forward_teacher`!

### OPT-8 (`-2 to -5 ms/step`): Pack the 7–8 Per-Microbatch DDP Loss-Denominator `all_reduce` Calls Into 1–2 Tensor Collectives (`train_vos.py:18572-18741`, `loss_kernels_q4_gen20d.py:6534, 9963, 10286`)
- **Root Cause:** With `sync_ddp_denoms=True` and `grad_accum=2`, each optimizer step executes **14–16 separate 1-to-4-element `dist.all_reduce` barriers** (`q4_gen20d` main pass, `pass1_aux`, `vis_pre_head`, `corr_aux` × layers, `distractor_compete`, plus **BUG-7** `pred_iou`). Any 1–2 ms GMoE load-imbalance straggler across 8 GPUs stalls all 8 ranks repeatedly between forward and backward. Packing `[vis_cnt, abs_cnt, vp_denom, dc_denom, iou_denom]` into a single `[8]` FP32 buffer before backward cuts 10–12 NCCL round-trips/step.

### OPT-9 (`-1.5 to -3.0 ms/step`): Fix `g14_opt_step_sm103.py` 8-GPU ZeRO-1 Fallback (See **BUG-2**)

### OPT-10 (`+0.3% to +0.5%` `hmm_v3b` / `occ_gated` J&F): Absent-Frame `occ_prob` Calibration Fixes
1. **Zero-Retrain Eval Fix (Immediate for `Soup3` & `B4_v3`):** Apply a constant prior-odds logit offset $\Delta o \in [-0.50, -0.35]$ to `occ_logits` before `sigmoid` inside `hmm_v3b` / `occ_gated` (`p_occ_cal = sigmoid(occ_logit - 0.45)` shifts `0.093 -> 0.061` and `0.073 -> 0.048` while moving `0.95 -> 0.924`, recovering `A6`'s clean absent baseline without hurting visible recall).
2. **Next-Run Training Fix:** (a) Set `occ_focal_gamma_neg = 0.0` (proper-scoring BCE on negatives in `loss_kernels_q4_gen20d.py:721`), (b) scale `occ_vfl_floor` down to `0.35` on `mem_corrupt_active` frames (`models.py:20104`), (c) add a mask-independent absent hinge `0.05 * softplus(occ_logit + 2.0)` on known-absent non-void frames (decoupled from `top_z` so `scale_norm_dustbin` cannot starve `d/do`), and (d) apply **BUG-6**'s one-sided absent `occ_kd` gate.

---

## 5. Subsystem-by-Subsystem Audit Coverage Ledger

| Subsystem & Audited Files | Verdict & Key Technical Notes |
| :--- | :--- |
| **3D Attention (`G23-B`, `U5`, S15, AsymKV)**<br>`attention_3d.py`, `g11_sdpa_bprop_sm103.py` | **Sound (0 `P0`, 1 `P2` BUG-10, 1 Opt OPT-6).** Verified `G23-B` `1024²` FP8-SDPA dispatch, AsymKV (`s_q=4096, s_kv=12288`) causal/reference masking, `U5` pure-BF16 final `2.1%` cooldown transition (`on_precision_switch` + `_flush_optimizer_curvature` cleanly resets S15 32-slot amax history rings and OKLS preconditioners at `train_vos.py:17941, 18045`). Fuse eager `_apply_v_rmsnorm` (**OPT-6**). |
| **Hyena-ND, Gluon Pre-FFT, `fft2d`, Seams**<br>`hyena_nd.py`, `g12_hyena_prefft_gluon_sm103.py`, `hyena_tc_fft64_shortconv_sm103.py`, `hyena_a_to_h_and_seam_fusions.py`, `hyena_fft2d_cuda.cu` | **Sound (0 `P0`, 1 `P2` BUG-11).** Verified `G12` persistent warp-specialized Gluon pre-FFT + `fft2d` Stockham/TC `64²`(`128²` padded R2C/C2R) exactness, `hyena_paper_init_fix=True`, eval filter cache invalidation on EMA swap (`train_vos.py:14828-14835`), and Seam-1/2/3 boundary handling. Fix `_bc_grid` kernel target in Seam-2 (**BUG-11**). |
| **GMoE Routing, Top-K, Grouped GEMM & `sm103`**<br>`gmoe/{layers,routing,topk_select,expert_ops,fused_router_sort,gluon_tcgen05_moe,triton_grouped}.py`, `g13_gmoe_fc1_gluon_sm103.py`, `g14_gmoe_bwd_sm103.py`, `g14_gmoe_wgrad_gather_v2_sm103.py`, `g8_gmoe_gather_opt.py`, `gmoe_bf16_align128_bwd_dw.py` | **1 `P1` Perf Bug (BUG-5) + 2 Major Opts (OPT-2, OPT-3, OPT-5).** Verified `G=4, E/G=64, k'=4` fused softcap-3.5 + sigmoid + top-4 + counting sort determinism, `G13` persistent `tcgen05` `fc1`, `G14` `wgrad` gather v2 (`128B`-aligned `dW`), and `G14-B` exact proportional route-bias update (`--ema-keep-live-route-bias`). Fix `check_active_nonfinite=True` (**BUG-5**), fuse `yg_softcap_c` (**OPT-3**), and unblock `fc2` `d_out=512` (**OPT-5**). |
| **Norms, Stem, ACV & IC2 Kernels**<br>`fused_gn_gelu.py`, `g8_rmsnorm_sm103.py`, `g8_gn_sm103.py`, `stem_tma_dw3x3_gn_sm103.py`, `acv_q2_sm103.py`, `ic2_fused_proto_margin_sm103.py` | **1 Major `P1` Perf Cliff (BUG-1 / OPT-1).** `g8_rmsnorm`, `g8_gn`, `fused_gn_gelu`, `stem_tma_dw3x3_gn_sm103`, and `ic2_fused_proto_margin_sm103` are mathematically exact and well-guarded at `1024:16`. `acv_q2_sm103` hits `MAX_SM103_TRANSIENT_BYTES = 1 GiB` at `1024:16` and silently falls back (**BUG-1**). |
| **Losses (`q4_gen20d`, `ws2_losses`, `pre_mem_vis`)**<br>`loss_kernels_q4_gen20d.py`, `ws2_losses.py`, `pre_mem_vis.py` | **1 `P1` Supervision Bug (BUG-3) + Forensic `occ_prob` Solution (Section 2 / OPT-10).** Verified merged stats/OHEM/Tversky/Lovasz/Boundary-Tversky/Joint-Empty/VFL kernels. Fix partial-void (`255`) false-absent supervision on VOST/VIPSeg (**BUG-3**) and VFL + `mem_corrupt` + `joint_empty` `d/do` starvation (**Section 2**). |
| **WS3 Born-Again Self-KD (Live `B4_v3`)**<br>`self_kd.py` | **1 `P1` Calibration Bug (BUG-6), 1 `P2` Bug (BUG-8), 1 Major Opt (OPT-4).** Clean-memory teacher vs corrupted-memory student hygiene (`use_teacher_mode()` disabling `mem_corrupt` & `drop_path`, separate RNG, void-unknown guard) is solid. Fix two-sided absent `occ_kd` (**BUG-6**), `every_n=2` ZClip interaction (**BUG-8**), and fuse Mask-KL + `bf16` teacher storage (**OPT-4**). |
| **GPU Triton Augs & `synthetic_t16.py`**<br>`vos_aug_triton.py`, `synthetic_t16.py`, `data.py` | **1 `P1` Supervision Bug (BUG-4).** Verified bit-packed `masks_packed` & `ignore_packed` nearest-neighbor sampling (`OOB -> 0` for ignore, `0` for mask; bilinear image AA downscale; Philox rank/step seeding; Stage-0 secondary prefetcher guard `[CARBON-GB-P1-5]`). Fix `_propagate_synth_supervise_mask` frame index misalignment (**BUG-4**). |
| **`model_soup.py` & `train_vos.py`**<br>`model_soup.py`, `train_vos.py` | **1 `P1` DDP Bug (BUG-7), 1 `P2` Bug (BUG-12), 2 Opts (OPT-7, OPT-8).** Verified `P0-1/2/3` & `U5` lifecycle, `_static_head_anchor_params` NaN-safe DDP static-graph anchor, fork-resume state restoration, and EDM2 archive synthesis. Sync `_compute_k1_mem_quality_loss` denom (**BUG-7**), unblock `overlap_trunk_opt` at `grad_accum=2` (**OPT-7**), and pack DDP loss `all_reduce`s (**OPT-8**). |
| **Optimizers (`OKLS`, `NorMuon`) & DDP/ZClip**<br>`optimizers/{okls,muon,common,__init__}.py`, `ema_clip.py`, `ddp_bf16_zclip_hook.cu`, `g13_det_muon_zclip_sm103.py`, `g14_det_ddp_cpp_and_okls_sm103.py`, `g14_opt_step_sm103.py`, `g16_muon_scratch_and_edm2_disk_archive.py` | **1 `P1` Perf Regression Bug (BUG-2 / OPT-9), 1 `P2` Latent Hook Bug (BUG-9).** `NorOKLS` (`it_cancels`, `staggered_refresh`, `bg_staggered_refresh`, 2D-TMA SYRK, CUDAGraph pointer rings), `SplitPhaseShardingPlan` BF16 `send_buf` writeback, `G16-B` zero-at-birth plan scratch proxy, and `G14-A` deterministic C++ DDP hook are mathematically sound. Fix `g14_opt_step_sm103` 8-GPU ZeRO-1 fallback (**BUG-2**). |
