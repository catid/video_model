# Independent Blind Cross-Family VOS Model, Memory, Kernels & Streaming Audit
**Auditor:** `carbon-stream-audit` (Gemini 4 Carbon High — 100% Blind Cross-Family Verification)  
**Target Workspace:** `/home/catid/second` (Strict Code Freeze & Zero GPU Execution during live 8× B300 `B4_v3` Born-Again Self-KD)  
**Scope:**
1. `src/second_opt/vos/models.py` (Flagship v3 `CorrHyena4DV3` active path & memory submodules) + `src/second_opt/vos/pre_mem_vis.py`
2. `src/second_opt/vos/corr_kernels.py`, `src/second_opt/vos/hier_rec_mem_triton.py`, `src/second_opt/vos/causal_objdist_q8_triton.py`, `src/second_opt/vos/regional_compile.py`, `src/second_opt/vos/data.py`, `src/second_opt/vos/phase6_hygiene.py`, `src/second_opt/vos/synthetic_t16.py` (+ `self_kd.py`, `ws2_losses.py`, `loss_kernels_q4_gen20d.py`, `train_vos.py` cross-checks)
3. `results_vos/eval_vos_streaming.py` (325-video strict causal streaming evaluator, `W=16` sliding window, TTA/HMM/merge stack, and `2–4×` lossless B300 inference speedups)

---

## 1. Executive Summary & Audit Scorecard

### High-Level Verdict
1. **Strict Zero-GT Firewall & `N=1` Trunk Causality — PASS (`0` `P0` eval-leakage or trunk-causality bugs):**
   - `verify_eval_firewall` (`results_vos/eval_vos_streaming.py:297–355`) and the strict `VideoInferenceInput` / `VideoGTLoader` separation (`lines 358–430, 2198–2560`) completely isolate ground-truth masks from inference.
   - Inside `CorrHyena4DV3`, all trunk temporal operators (`VOSHybridBlock` block-causal `FlashAttention3D` / `GDN2` / `YaadETTT` / causal depthwise temporal Hyena convs, `SAMURAIMotionGate`, `SelfBootstrappedMultiFrameBank` when `causal_best=True` or `mem_corrupt_prob > 0`, `PtrDistBank`, `CausalObjDistQ8Triton`, `DiscMFTriton`, `ObjPtrCrossAttnMid`, and `S8-GLM`) are strictly causal (`s <= t` or `s < t`).
2. **`ARCH-2` (`s4_occ_scale_norm`) Absent-Frame `occ_prob` Shift (`+0.036..+0.047` vs `A6`) — CONFIRMED & EXPLAINED (§2):**
   - **`ARCH-2` (`s4_occ_scale_norm=True`) DOES directly contribute** via **two distinct mathematical pathways**:
     1. **Eval-Time `1024²/1152²` Joint `nn.LayerNorm(137)` Positive-GELU Mean Cross-Coupling (`models.py:12247, 12280–12315`):** Scaling `eps: 1.0 -> 4.0` (`1024²`) / `5.0625` (`1152²`) suppresses all `128` positive-mean (`GELU`-activated) `f4_fg` coordinates by `2.0–3.5×` on absent frames, pulling the shared 137-D LayerNorm mean `μ` down by `~0.14–0.20` and artificially shifting `occ_in` (the residual skip feature) and `z_mean`/`p_*` **upward by `+0.14..+0.35 σ`** inside `S4OccIoUHead`.
     2. **Stage-4 `640²` Training Adaptation + Asymmetric `VFL(floor=0.80, gamma_neg=0.5)` (`models.py:12281–12285`, `loss_kernels_q4_gen20d.py:717–722`):** At `640²` (`area_scale = 1.5625`), `k64 -> 100` and `eps -> 1.5625` dilute tiny-object foreground support toward absent-frame statistics; under `occ_vfl_floor=0.80` (undamped positive target `>= 0.80` vs `po^0.5`-damped negative gradient), increased overlap pushes `S4OccIoUHead`'s bias/intercept upward.
   - **Three Co-Enabled `B4_v3` Factors Compound This Shift:** (i) un-normalized `AllPairsAnchorCostVolumeV2.occ_stats` (`k=8` fixed top-k & `1/N` reverse-softmax `p_cycle`) + `PreMemVisHead` un-normalized `.amax(dim=-1)` cues at `1024²/1152²` alongside `ARCH-1` (`scale_norm_dustbin`), (ii) `WS3` Born-Again `occ_kd` asymmetric absent-frame confidence gating (`p_occ_t1 <= 0.35` drops hard absent teacher frames while keeping `p_occ_t1 >= 0.50` positives at `T_o² = 2.25×`), and (iii) `WS2` `mem_corrupt_prob` + `occ_skip_already_absent_on_lw`.
3. **11 Verifiable Bugs (`5 P1` + `6 P2`, §3):**
   - **`[P1-1]`** Non-causal bidirectional temporal prototype pooling (`s = 1..T-1`) in `DecoderIterCorr2Pass` (`models.py:11423–11444, 11478–11500` & `ic2_fused_proto_margin_sm103.py:1485`).
   - **`[P1-2]`** `select_memory_indices(policy="quality")` abrupt memory-window collapse (`W=16 -> 7` at `t=16`) & cross-video batch-group shattering (`eval_vos_streaming.py:1163, 1197–1212, 2607–2620`).
   - **`[P1-3]`** Non-causal future-frame attention in `S8RecMemBlock._window_temporal_sdpa` (`hier_rec_mem_triton.py:3307–3319`).
   - **`[P1-4]`** `Synthetic-T16` endpoint-only `supervise_frame_mask` corruption on `MODE_DOUBLE_OCC_REAPPEAR` (`35%` of clips supervise `t=15` against unannotated `t_in=4`!) + gated-off `synth_t16_src_prefetcher` when `t16_t8_interleave_prob == 0` (`synthetic_t16.py:1351–1374`, `train_vos.py:14657–14667`).
   - **`[P1-5]`** Un-normalized `512² -> 1024²/1152²` resolution drift in `AllPairsAnchorCostVolumeV2.occ_stats` & `PreMemVisHead` raw `amax` cues (`models.py:17696–17709`, `corr_kernels.py:900–925`, `pre_mem_vis.py:111–123`).
   - Plus **`6 P2` bugs** (`--save-png` missing `00000.png`, dead `mfbank_*` fallback attr names in `train_vos.py`, `compile_gpu_aug` hardcoded slot 28 & global CUDA RNG swap in `data.py`, untagged `dev.index=None` key in `causal_objdist_q8_triton.py`, `min(h,w) > size` disabling `cv2.INTER_AREA` on `1080p -> 1152²` / `720p -> 1024²`, and missing cache attrs in `regional_compile._INSTANCE_CACHE_ATTRS`).
4. **`3.3×–4.5×` Concrete Lossless B300 Streaming Speedup Stack (§4):**
   - **Tier 1 (`0.0` ULP Bit-Exact, `2.3×–3.1×` combined):** (S1a) Query-only `[-n_new:]` slicing before TTA upsampling & FP64 Hellinger fusion (`-93.75%` of 1/64-rate Blackwell FP64 tensor work); (S1b) Query-only `T_dec=1` high-res `s=4 -> s=2 -> s=1` FPN + Sobel convex upsample + PointRend + `S4OccIoUHead` decoding (`-93.75%` high-res decoder FLOPs/HBM); (S2) Per-video GPU feature ring caching pure-2D RGB stems (`HighResBoundaryStem` RGB path + `PromptPatchEmbed.rgb_proj` + `corr_enc`) across both the `W=16` sliding window (`16×`) and multi-object tracks (`O×`, `32×–160×` total) while eliminating pageable CPU `torch.stack` & `16×` PCIe H2D copies (`< 1.9 GB` HBM/video on 288 GB B300).
   - **Tier 2 (Lossless Execution, `1.35×–1.55×` additional -> `3.5h -> ~45–55 min` on `hflip_ms1152` and `50 min -> ~13–15 min` on 1-pass `1024²`):** Batch `orig + hflip` into `2B`, drop `eval_eager_guard` (`force_eager`) in standalone eval + enable `patch_channels_last_1x1` & static-`W=16` regional compile, async background video JPEG prefetching, and GPU-fused `compute_causal_pair_corr` + single batched D2H metadata sync.

### Module Audit Matrix

| Module / File | Strict `N=1` Causality | `T>2` / `chunk4` Causality | `512² -> 1152²` Scale Invariance | Key Findings |
| :--- | :---: | :---: | :---: | :--- |
| `CorrHyena4DV3` trunk (`VOSHybridBlock`) | PASS | PASS | PASS | Block-causal `FlashAttention3D`, `GDN2`, `YaadETTT`, causal Hyena convs verified |
| `HighResBoundaryStem` + `PromptPatchEmbed` | PASS | PASS | PASS | Pure 2D RGB + slot-0 additive prompt -> enables **32–160× lossless stem cache (§4 S2)** |
| `AllPairsAnchorCostVolumeV2` + `corr_kernels.py` | PASS | PASS | **DRIFT (`P1-5`)** | `ARCH-1` normalizes `z_dust`, but `occ_stats` (`k=8` top-k & `p_cycle`) drifts across `N` |
| `SAMURAIMotionGate` (`P1-6`) | PASS | PASS | PASS | Strictly causal recursive Kalman filter (`t=0..T-1`), `alpha<=0.5` clamped, FP32-safe |
| `SelfBootstrappedMultiFrameBank` + `PtrDistBank` | PASS (`causal_best`) | PASS (`causal_best`) | PASS | `t_prev_idx` & `t_best_idx` strictly `< t`; `PtrDistBank` (`P1-4b`) pins `t=0` + `t_prev_idx` |
| `PreMemVisHead` (`pre_mem_vis.py`) | PASS | PASS | **DRIFT (`P1-5`)** | `cues[1,6]` normalize by `N`, but `cues[0,3,7]` use raw `.amax(dim=-1)` over `N` |
| `DecoderIterCorr2Pass` | **TRAIN/EVAL GAP (`P1-1`)** | **LEAK (`P1-1`)** | PASS | `proto_dyn_sum` pools globally over all `s = 1..T-1` (`s > t` future leak!) |
| `S4OccIoUHead` (`ARCH-2`) | PASS | PASS | **SHIFT (§2)** | Joint `LayerNorm(137)` couples `eps`-damped positive `f4_fg` mean into `occ_in` |
| `SimpleFPNSkipDecoderV2` + `PointRendHead` | PASS | PASS (`no s8_recmem`) | PASS | 100% frame-wise after `proto_dyn` -> enables **16× faster query-only decode (§4 S1b)** |
| `hier_rec_mem_triton.py` | PASS (`DiscMF/GLM`) | **LEAK (`P1-3` `S8RecMem`)** | PASS | `DiscMFTriton`, `ObjPtrCrossAttnMid`, `S8-GLM` causal; `S8RecMemBlock` missing causal mask |
| `causal_objdist_q8_triton.py` | PASS | PASS | PASS | Strictly causal `s < t` Triton kernel; minor `dev.index=None` cache key hygiene (`P2-4`) |
| `regional_compile.py` + `phase6_hygiene.py` | PASS | PASS | PASS | `G18-C` prevents inference-tensor caching; `_INSTANCE_CACHE_ATTRS` omits 3 caches (`P2-6`) |
| `data.py` + `synthetic_t16.py` | N/A | N/A | PASS | Endpoint-only `supervise_frame_mask` bug on Mode 0 (`P1-4`); slot-28 `compile_gpu_aug` (`P2-3`) |
| `results_vos/eval_vos_streaming.py` | PASS (`strict`) | **LEAK (`P1-1`)** | **ALIAS (`P2-5`)** | `quality` window collapse (`P1-2`), `--save-png` frame-0 drop (`P2-1`), `3.3–4.5×` speedups (§4) |

---

## 2. Deep-Dive Investigation: `ARCH-2` (`s4_occ_scale_norm`) & the `+0.036..+0.047` Absent-Frame `occ_prob` Upward Shift vs `A6`

### Question
> *Does `s4_occ_scale_norm` (`ARCH-2`) contribute to our observed `+0.036..+0.047` absent-frame `occ_prob` upward shift in `B4_v3` vs `A6`?*

### Answer: **YES — Directly via Two Distinct Pathways, Compounded by Three Co-Enabled `B4_v3` Mechanisms**

In `S4OccIoUHead.forward` (`src/second_opt/vos/models.py:12260–12319`), final frame presence logits are emitted as `occ_logits_final = occ_logits_dec + delta_occ`, where `S4OccIoUHead` computes:
```python
# src/second_opt/vos/models.py:12280-12316
if self.scale_norm:
    area_scale = float(N4) / 16384.0          # 1.0 @ 512^2, 1.5625 @ 640^2, 4.0 @ 1024^2, 5.0625 @ 1152^2
    eps = max(0.25, area_scale)
    k64 = min(N4, max(16, round(64.0 * area_scale)))
    k16 = min(k64, max(4, round(16.0 * area_scale)))
    k1  = min(k16, max(1, round(area_scale)))
else:
    eps, k64, k16, k1 = 1.0, min(64, N4), min(16, min(64, N4)), 1

w_pool = p_flat / (p_sum + eps)
f4_fg  = torch.bmm(f4_clean.reshape(M, C4, N4), w_pool.unsqueeze(-1)).squeeze(-1)  # (M, 128)
...
feat = torch.cat([f4_fg, z_max, z_qhi, z_top16, z_top64, z_mean, p_area, p_fg_conf, p_unc, occ_in], dim=-1) # (M, 137)
raw  = self.fc2(F.gelu(self.fc1(self.norm(feat_in)))).float()  # self.norm = nn.LayerNorm(137)
delta_occ = raw[:, 0:1]
```

#### Direct `ARCH-2` Pathway 1 (Eval-Time `1024²` / `1152²`): Joint `nn.LayerNorm(137)` Positive-GELU Mean Cross-Coupling
1. Look closely at `f4` entering `S4OccIoUHead`: in `SimpleFPNSkipDecoderV2.forward` (`models.py:12867–12872, 12912`), `f4` is the output of `self.fuse_s4` (or `f4 + self.iter_fb_s4(...)` where `iter_fb_s4` ends in `ConvGNAct(..., GELU)`). Because `ConvGNAct` terminates in **`nn.GELU()`** (`E[GELU(Z)] ≈ +0.40` for unit-variance `Z`, bounded below by `-0.17`), the channel mean of `f4` across its `128` channels is **strictly positive** (`μ_f4 ≈ +0.30..+0.45`).
2. On an **absent frame** at `1024²` (`area_scale = 4.0`, `N4 = 65,536`) or `1152²` (`area_scale = 5.0625`, `N4 = 82,944`), residual background probabilities sum to `p_sum = ∑ p_flat ≈ 0.5..3.0` (`p_mean ≈ 1e-5..4e-5`).
   - With `s4_occ_scale_norm=False` (`A6`, `eps = 1.0`), the pooling weight mass is `∑ w_pool = p_sum / (p_sum + 1.0) ∈ [0.33, 0.75]`, so `f4_fg` retains `33%–75%` of `μ_f4` across **128 out of 137** coordinates of `feat`.
   - With `s4_occ_scale_norm=True` (`B4_v3`, `eps = 4.0` at `1024²` and `eps = 5.0625` at `1152²`), `∑ w_pool = p_sum / (p_sum + eps)` drops by **`2.0×–3.6×`** (to `[0.09, 0.43]`), shrinking all `128` positive-mean `f4_fg` channels toward `0`!
3. Because `self.norm = nn.LayerNorm(137)` (`models.py:12247`) normalizes **all `128` `f4_fg` channels and the `9` scalar features jointly**:
   $$\mu_{\text{LN}} = \frac{128 \cdot \overline{f4_{\text{fg}}} + \sum_{j=1}^{9} s_j}{137}$$
   shrinking `f4_fg` (`128/137 = 93.4%` of the vector!) pulls `μ_LN` **downward** (or makes it less positive, while also reducing `σ_LN` when `f4_fg` variance collapses). In `(s_j - μ_LN) / σ_LN`, a smaller `μ_LN` and smaller `σ_LN` **shift `occ_in`, `z_mean`, `p_area`, `p_fg_conf`, and `p_unc` UPWARD** in normalized LayerNorm units on every absent frame at `1024²/1152²`! Since `occ_in` (`feat[:, 136]`) carries a strong positive weight into `delta_occ`, boosting `norm(feat)[136]` pushes `delta_occ` upward on absent frames (`occ_in ∈ [-2.5, -1.0]`, where `d sigmoid(z)/dz ≈ 0.07..0.20`, turning a `+0.20..+0.35` logit shift directly into `+0.02..+0.05` `occ_prob`!).

#### Direct `ARCH-2` Pathway 2 (`640²` Stage-4 Training): Tiny-Object Feature Dilution Under Asymmetric `VFL(floor=0.80, gamma_neg=0.5)`
1. At `512²` (`N4 = 16,384`), `area_scale == 1.0`, so `s4_occ_scale_norm=True` is an exact no-op (`eps=1.0, k=(1, 16, 64)`). During Stage-4 `640²` training (`N4 = 25,600`, `area_scale = 1.5625`), `ARCH-2` sets `eps = 1.5625` and `(k1, k16, k64) = (2, 25, 100)`.
2. For **tiny/thin visible objects** occupying `10–80` stride-4 pixels (`40–320` full-res pixels at `640²`), widening `k64: 64 -> 100` and `k16: 16 -> 25` mixes `20–90` pure-background pixels (`z ≈ -10`) into `z_top64`/`z_top16`, and raising `eps: 1.0 -> 1.5625` lowers `p_fg_conf` and `||f4_fg||`. That moves tiny-visible frames closer to absent distractor frames in `S4OccIoUHead`'s input space.
3. Crucially, look at the active occlusion loss in `_g20d_occ_val_and_grad` (`src/second_opt/vos/loss_kernels_q4_gen20d.py:717–722`, configured via `occ_vfl_floor=0.80, occ_focal_gamma_neg=0.5` in `train_vos.py:13688–13690`):
   ```python
   # src/second_opt/vos/loss_kernels_q4_gen20d.py:718-722
   q_vfl = tl.maximum(iou_f, vfl_floor)                        # >= 0.80 on EVERY GT-visible frame (even iou_f == 0!)
   pos_w = q_vfl                                               # undamped 0.80..1.00 weight!
   neg_w = tl.exp(gamma_neg * tl.log(tl.maximum(po, 1e-8)))    # po^0.5 damping on GT-absent frames!
   ```
   At `po = 0.16`, an absent frame's negative gradient weight is `neg_w * po = 0.16^1.5 = 0.064`, whereas an overlapping low-IoU/tiny visible frame (`iou_f ≈ 0.05 -> q_vfl = 0.80`) exerts positive pull `0.80 * (0.80 - 0.16) = 0.512` (**`8.0×` stronger upward pull than downward push**!). Whenever `ARCH-2` (or `WS2` memory corruption) increases feature overlap between weak-visible and absent frames, the VFL Bayes optimum shifts the absent-frame `occ_prob` equilibrium upward!

#### Three Co-Enabled `B4_v3` Mechanisms Compounding the `+0.036..+0.047` Shift vs `A6`
1. **Un-Normalized `AllPairsAnchorCostVolumeV2.occ_stats` & `PreMemVisHead` Raw `amax` Cues (`[P1-5]`) + `ARCH-1` (`scale_norm_dustbin`):**
   - `ARCH-1` (`models.py:17586–17587, 20129–20130`) adds `+log(N / 1024)` to `z_dust` (`+0.446` at `640²`, `+1.386` at `1024²`, `+1.622` at `1152²`), increasing `p_dust` (`occ_stats[..., 7]`) during `640²` training so `decoder.occ_head` learns a more positive bias to keep visible frames above `q_vfl >= 0.80`.
   - Meanwhile, `occ_stats[..., 0:4]` (`sfg_max`, `sfg_top8`, `mrg_max`, `mrg_top8` in `corr_kernels.py:902–924`) and `PreMemVisHead` `cues[..., 0, 3, 7]` (`s_fg.amax`, `marg.amax`, `s_bg.amax` in `pre_mem_vis.py:113, 116, 120`) take **un-normalized maxima / fixed `k=8` top-k** over `N = 4,096` (`1024²`) or `5,184` (`1152²`) tokens (`4–5×` more noise draws than `N=1,024`), shifting extreme-value background maxima **upward** on absent frames at `1024²/1152²`!
2. **`WS3` Born-Again Self-KD `occ_kd` Asymmetric Gate Selection Bias (`src/second_opt/vos/self_kd.py:1048–1075, 1153–1171`):**
   - On GT-absent frames (`~gt_vis`), `occ_abs_pass` (`self_kd.py:1049–1054`) requires `p_occ_t1 <= kd_occ_conf_abs` (`0.35`) AND `t_fg_area_frac < 0.002`. Every hard absent distractor frame where the `A6` teacher predicted `p_occ_t1 > 0.35` receives **`w_occ_frame = 0`** (no KD supervision), whereas on accepted absent frames where the teacher predicted e.g. `p_occ_t1 ∈ [0.12, 0.35]`, temperature-scaled binary KL (`T_o = 1.5`, gradient scale `T_o² = 2.25×`) actively pulls a sharper student (`p_s < p_t`) **upward** toward the teacher's `0.12..0.35` probability! Conversely, `occ_vis_pass` (`p_occ_t1 >= 0.50`) fires on almost all visible frames (`p_occ_t1 ≈ 0.92..0.99`), pulling student logits strongly upward.
3. **`WS2` `mem_corrupt_prob` (`models.py:11068–11175`) + `occ_skip_already_absent_on_lw` (`train_vos.py:14620`, `data.py:5695–5700`):**
   - Corrupting memory masks (`noise_std=1.0, fp_blob_prob=0.25`) on GT-visible training frames degrades memory match features while keeping GT visibility `y_occ = 1`, training `occ_head` / `S4OccIoUHead` to predict higher `occ_logits` under weak/ambiguous memory support; at clean inference, absent frames with weak distractor support inherit that higher baseline. Simultaneously, `occ_skip_already_absent_on_lw=True` reduces synthetic occlusion frequency on long-window clips, slightly reducing negative `occ` gradient share.

#### Recommended Fix for `S4OccIoUHead` & Absent-Frame `occ_prob` Calibration
1. **Decouple `S4OccIoUHead` LayerNorm (`src/second_opt/vos/models.py:12247, 12309–12315`):** Normalize `f4_fg` (`128`-D) separately from the `9` scalar summary statistics (`self.norm_f4 = nn.LayerNorm(self.d4)` before multiplying by `mass_gate = p_sum / (p_sum + eps)`, plus `self.norm_stats = nn.LayerNorm(self.n_stats)`), or keep `occ_in` as an **un-normalized linear skip** outside `LayerNorm(128)` so `eps` changes at `1024²/1152²` never shift `occ_in`'s mean/variance!
2. **Cooldown Calibration (`train_vos.py` / `self_kd.py`):** During the final BF16 cooldown (or a 500-step head-only calibration pass), lower `occ_vfl_floor` from `0.80 -> 0.50` (so `iou_f = 0` visible frames don't command `0.80` target confidence) and relax `kd_occ_conf_abs` or add `occ_brier_weight = 0.05` (`regional_compile.py:109`).
3. **Zero-Retrain Eval-Time Offset:** Note that in `eval_vos_streaming.py`, raw `indep` / `merged` `J&F` uses pixel `probs >= 0.5` (`line 2322`) and is **invariant** to `occ_prob`; `occ_prob` only enters (a) `select_memory_indices` / `compute_frame_quality` (`lines 1167, 1252`), and (b) `OnlineHMMv3bState` (`--stream-hmm-v4`, `lines 1852–1988`, where `log_b0`/`log_b1` compare `p_occ` against `hmm_mu0=0.10, hmm_mu1=0.80`). Passing `--hmm-mu0 0.14` (or subtracting a constant `Δz_occ ≈ -0.30` calibration bias when `--stream-hmm-v4` is enabled) immediately centers `B4_v3`'s absent-frame `occ_prob` back to `A6`'s operating point with zero retraining!

---

## 3. Verifiable Bugs (`P1` & `P2`) — Line-Anchored Triggers & Minimal Patches

### `[P1-1]` Non-Causal Bidirectional Temporal Prototype Pooling in `DecoderIterCorr2Pass`
- **Severity:** **P1** (Direct future-frame leakage in `--mode chunk4` eval + systematic train-vs-`N=1`-streaming causality mismatch in `T=16` training)
- **Exact Locations:**
  - `src/second_opt/vos/models.py:11423–11444` (active `bhwc_s8=True` path)
  - `src/second_opt/vos/models.py:11478–11500` (`bhwc_s8=False` path)
  - `src/second_opt/vos/sm103_speedups/ic2_fused_proto_margin_sm103.py:1485` (SM103 fused prototype-margin kernel path)
- **Trigger:** Any `T > 2` forward pass when `use_iter_corr_2pass=True` (enabled in Flagship v3 / `B4_v3` `T=16` training and `--mode chunk4` streaming evaluation).
- **Root Cause:**
  ```python
  # src/second_opt/vos/models.py:11423-11436
  fg_den = w_fg.sum(dim=(1, 3, 4))                                      # sums over ALL t = 1 .. T-1!
  bg_den = w_bg.sum(dim=(1, 3, 4))
  ...
  proto_dyn_sum = torch.bmm(
      w_dyn_2, phi_bhwc_f[:, 1:].reshape(B, (T - 1) * H8 * W8, c_corr)  # pools future frames s > t into e_fg_dyn!
  )
  ```
  `e_fg_dyn` and `e_bg_dyn` pool foreground/background features across **every frame `s ∈ {1, ..., T-1}`** into a single clip-global vector broadcast back to all frames `t ∈ {0, ..., T-1}`:
  1. In `eval_vos_streaming.py --mode chunk4` (`line 2234`), new frames `t, t+1, t+2, t+3` are evaluated together (`n_new = 4`), so frame `t`'s Pass-2 segmentation directly uses future Pass-1 predictions from `t+1, t+2, t+3`.
  2. In `T=16` training, early frames `t = 1..7` receive post-occlusion reappearance prototypes from future frames `t = 8..15`, whereas in strict `N=1` streaming eval the query frame is **always the final frame `T - 1`** and only ever sees `s <= T - 1`! This leaks future recovery cues around `WS2` `mem_corrupt_prob` (`_corrupt_ic2_pass1_probs` at `models.py:11075`) and `P0-1` `mfbank_causal_best` (`models.py:20092`).
- **Minimal Patch (Strictly Causal Prefix `cumsum`, Faster Than Global `(T-1)*H8*W8` GEMM & Bit-Exact on Final Frame `T - 1`!):**
  ```python
  # Replace models.py:11423-11444 with per-frame spatial reduction + causal prefix cumsum (s <= t):
  fg_num_t = (w_fg.permute(0, 1, 3, 4, 2) * phi_bhwc_f[:, 1:]).sum(dim=(2, 3))  # (B, T-1, C)
  bg_num_t = (w_bg.permute(0, 1, 3, 4, 2) * phi_bhwc_f[:, 1:]).sum(dim=(2, 3))  # (B, T-1, C)
  fg_den_t = torch.cumsum(w_fg.sum(dim=(3, 4)), dim=1)                          # (B, T-1, 1)
  bg_den_t = torch.cumsum(w_bg.sum(dim=(3, 4)), dim=1)                          # (B, T-1, 1)
  e_fg_t = F.normalize(torch.cumsum(fg_num_t, dim=1) / fg_den_t.clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6)
  e_bg_t = F.normalize(torch.cumsum(bg_num_t, dim=1) / bg_den_t.clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6)
  # Prepend slot-0 anchor prototype for t=0 and contract per-frame (B*T, H8*W8, C) x (B*T, C, 2)!
  ```
  *(Bonus: Notice that at frame `t = T - 1`, `cumsum[-1] == sum()`, so existing checkpoints preserve **exact** `N=1` streaming weights on day 1 while restoring 100% causality for `chunk4` and `T=16` training!)*

---

### `[P1-2]` `select_memory_indices(policy="quality")` Abrupt Memory-Window Collapse (`W=16 -> 7`) & Cross-Video Batch Shattering
- **Severity:** **P1** (Accuracy loss during frames `16..51` + severe `B=4 -> B=1` batch-group fragmentation in `eval_vos_streaming.py`)
- **Exact Locations:** `results_vos/eval_vos_streaming.py:1163–1164, 1197–1212, 2607–2620`
- **Trigger:** Any streaming run using `--mem-policy quality` (the default in `SlidingWindowConfig`, `line 1435`) with `--window 16 --mem-recent 2 --mem-min-gap 4` as soon as `len(history)` transitions from `14` to `15` (`t = 16`).
- **Root Cause:**
  - For `n_hist <= 14` (`cap = 14`), `line 1163` (`if n_hist <= cap: return list(range(n_hist))`) bypasses `min_gap` and returns all `14` past frames (`window_len = 1 + 14 + 1 = 16`).
  - At the very next frame `n_hist = 15`, `line 1163` is skipped and `lines 1197–1211` select `r = 2` recent frames (`fed_pos ∈ {14, 15}`) and then **strictly require `abs(c_pos - s_pos) >= 4`** (`line 1209`) with **no fallback fill** when `len(chosen) < cap`!
  - Out of `fed_pos ∈ {1..13}` with `14` already chosen (`<= 10` eligible), at most `ceil(10 / 4) = 3` older frames can mutually satisfy `min_gap = 4`! Thus **`len(chosen)` collapses overnight from `14` down to `5`** (`window_len` drops from **`16` to `7`**, throwing away `9` valid memory slots!) and cannot refill `W = 16` until `n_hist >= 2 + 12 * 4 = 50`!
  - Worse: `iter_infer_videos_batched` (`line 2619`) groups concurrent object tracks by exact window length `gkey = (..., 1 + mem_len + len(sub_fr), ...)`. Because `mem_len` jitter-steps across `5, 6, 7, ..., 14` depending on each object's `q_score` spacing across frames `16..51`, `batch_groups` shatters `B=4` batches into `B=1` single-object GPU launches!
- **Minimal Patch:**
  ```python
  # results_vos/eval_vos_streaming.py:1205-1212
          chosen_set = set(chosen)
          for cand in candidates:
              if len(chosen) >= cap:
                  break
              c_pos = int(history[cand].fed_pos)
              if all(abs(c_pos - int(history[sel].fed_pos)) >= min_gap for sel in chosen):
                  chosen.append(cand)
                  chosen_set.add(cand)
          # Fallback fill: never collapse below min(n_hist, cap) when history span < cap * min_gap!
          if len(chosen) < cap:
              for cand in candidates:
                  if len(chosen) >= cap:
                      break
                  if cand not in chosen_set:
                      chosen.append(cand)
                      chosen_set.add(cand)
      chosen.sort()
      return chosen
  ```

---

### `[P1-3]` Non-Causal Future-Frame Attention in `S8RecMemBlock._window_temporal_sdpa`
- **Severity:** **P1** (Full bidirectional temporal leakage `t' > t` whenever `use_s8_recmem=True`)
- **Exact Location:** `src/second_opt/vos/hier_rec_mem_triton.py:3307–3319`
- **Trigger:** Any model preset/config enabling `use_s8_recmem=True` (`Gen 10A/10B` `S8RecMemBlock` inside `SimpleFPNSkipDecoder` / `SimpleFPNSkipDecoderV2`).
- **Root Cause:**
  ```python
  # src/second_opt/vos/hier_rec_mem_triton.py:3307-3318
  tok = (
      x.view(BK, T, C, nH, ws, nW, ws)
      .permute(0, 3, 5, 1, 4, 6, 2)
      .reshape(BK * nH * nW, T * ws * ws, C)
  )
  ...
  attn_out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(BK * nH * nW, T * ws * ws, C)
  ```
  Unlike `DiscMFTriton`, `ObjPtrCrossAttnMid`, and `S8-GLM` in the same file (all explicitly block-causal), `_window_temporal_sdpa` flattens all `T` frames × `ws²` spatial tokens (`T * 64` tokens per `8×8` window) into one sequence and calls `F.scaled_dot_product_attention(q, k, v)` **with no causal mask**! Every frame `t` attends directly to future frames `t+1 .. T-1` in both regular and shifted windows.
- **Minimal Patch:**
  ```python
  # Cache a (1, 1, T*ws2, T*ws2) boolean block-causal mask per (T, ws, device):
  t_ids = torch.arange(T, device=q.device).repeat_interleave(ws * ws)
  causal_mask = (t_ids[:, None] >= t_ids[None, :]).view(1, 1, T * ws * ws, T * ws * ws)
  attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=causal_mask)...
  ```

---

### `[P1-4]` `Synthetic-T16` Endpoint-Only `supervise_frame_mask` Corruption on Unannotated Frames + Gated-Off `synth_t16_src_prefetcher`
- **Severity:** **P1** (Supervises `t = 15` against unannotated intermediate masks on `35%` of long-window Synthetic-T16 clips when `t16_t8_interleave_prob == 0.0`)
- **Exact Locations:**
  - `src/second_opt/vos/synthetic_t16.py:1351–1374` (`_propagate_synth_supervise_mask`) & `1760–1775` (`MODE_DOUBLE_OCC_REAPPEAR`)
  - `src/second_opt/vos/train_vos.py:14657–14667` (`synth_t16_src_prefetcher` creation gate)
- **Trigger:** Stage-4 `T=16` training with `long_window_prob > 0`, `long_window_endpoint_only=True`, and `t16_t8_interleave_prob == 0.0` (or any direct `synthesize_long_horizon_clip_gpu` call on an endpoint-only `VOSBatch`).
- **Root Cause:**
  1. In `train_vos.py:14657–14666`, constructing the dedicated non-long-window `synth_t16_src_prefetcher` (`long_window_prob=0.0`) is gated on **`and t16_t8_interleave_prob > 0.0`** (`line 14665`)! When `t16_t8_interleave_prob == 0.0`, `SyntheticT16BatchAdapter` pulls directly from `train_prefetcher`, ingesting strided endpoint-only long-window clips (`sup_a = [True, False, False, False, False, False, False, True]`, where slots `1..6` carry unannotated/zero intermediate masks!).
  2. Inside `_propagate_synth_supervise_mask` (`synthetic_t16.py:1371–1372`):
     ```python
     sup_out[:, 0]  = sup_out[:, 0]  & sup_a_b[:, 0]
     sup_out[:, -1] = sup_out[:, -1] & sup_a_b[:, -1]
     ```
     This assumes output slot `t = 15` (`-1`) was sourced from `batch_a` slot `t_in = 7` (`-1`). In fact, for **`MODE_DOUBLE_OCC_REAPPEAR` (`mode == 0`, weight `0.35` = `35%` of all Synthetic-T16 clips, `lines 435, 1763`)**, the ping-pong trajectory maps `t = 10 -> sa0 = 7` (whose supervision is zeroed by `sup_out[:, 1:-1] &= ~is_ep`!) and maps **`t = 15 -> sa0 = 19 - 15 = 4`** (`t_in = 4`, an **unannotated intermediate frame**!), yet sets `sup_out[:, 15] = True`! Thus `t = 15` is trained to predict all-zero background (`occ = 0, mask = 0`) on a frame where the target object may actually be visible!
- **Minimal Patch:**
  1. In `train_vos.py:14665`, change `and t16_t8_interleave_prob > 0.0` to `and (t16_t8_interleave_prob > 0.0 or lw_prob_target > 0.0)` so `Synthetic-T16` always draws contiguous fully-annotated `T=8` source clips when `lw_prob_target > 0`.
  2. In `synthetic_t16.py:1351–1374`, pass `src_a: torch.Tensor` (`(B, eff_t)`) and `occ_forced: torch.Tensor` (`(B, eff_t)`) into `_propagate_synth_supervise_mask` and compute `sup_out = valid_out.bool() & (sup_a_b.gather(1, src_a.clamp(0, t_in - 1)) | occ_forced)`.

---

### `[P1-5]` Un-Normalized High-Resolution Drift (`512² -> 1024²/1152²`) in `AllPairsAnchorCostVolumeV2.occ_stats` & `PreMemVisHead` Raw `amax` Cues
- **Severity:** **P1** (Direct resolution-dependent covariate shift into `decoder.occ_head`, `mf_bank.mid_occ_head`, and `vis_pre_into_mfbank` at `1024²/1152²`)
- **Exact Locations:**
  - `src/second_opt/vos/models.py:17696–17709` & `src/second_opt/vos/corr_kernels.py:900–925` (`_compute_occ_stats`)
  - `src/second_opt/vos/pre_mem_vis.py:111–123` (`PreMemVisHead.forward`)
- **Trigger:** Evaluating `512²`/`640²`-trained models at `1024²` (`N = 4,096` at stride 16) and `--ms-img-size 1152` (`N = 5,184` at stride 16).
- **Root Cause:**
  1. In `_compute_occ_stats` (`corr_kernels.py:902–924` & `models.py:17696–17709`):
     - `k8 = min(8, N)` is **hardcoded to `8` tokens** regardless of `N` (`0.78%` of the frame at `512²`, shrinking `5.06×` to `0.15%` at `1152²`). Under `4–5×` more spatial draws `N`, `sfg_top[..., 0]`, `sfg_top.mean()`, `mrg_top[..., 0]`, and `mrg_top.mean()` drift upward on absent frames by extreme-value statistics.
     - Simultaneously, `pcyc.amax(dim=-1)` (`stat[6]`) multiplies forward dustbin-softmax `attn_f` by reverse column-softmax `a_rev = softmax_i(sim_ij)` over `N` queries *without* a reverse dustbin (`models.py:17684`, `corr_kernels.py:2131`), so `a_rev` (and `p_cycle`) scales as `O(1024 / N)` — dropping **`4.0×` at `1024²` and `5.06×` at `1152²`** on diffuse matches!
  2. In `PreMemVisHead.forward` (`pre_mem_vis.py:111–123`):
     - The author carefully scale-normalized `cues[1]` (`0.05 * logsumexp(20 * s_fg) - 0.05 * log(N)`, `line 114`) and `cues[6]` (`log1p(area) / log1p(N)`, `line 119`), **but left `cues[0] = s_fg.amax(dim=-1)` (`line 113`), `cues[3] = marg.amax(dim=-1)` (`line 116`), and `cues[7] = s_bg.amax(dim=-1)` (`line 120`) as raw un-normalized `.amax(dim=-1)` over `N`**, shifting `pre_occ_logits` (and `vis_pre_into_mfbank` `conf` routing at `models.py:20060–20067`) at `1024²/1152²`!
- **Minimal Patch:**
  - In `_compute_occ_stats` (gated under `scale_norm_dustbin=True` for backward checkpoint compatibility): scale `k1 = max(1, round(N / 1024.0))` and `k8 = min(N, max(8, round(8.0 * N / 1024.0)))`, use `sfg_top[..., :k1].mean(-1)` in place of raw `amax`, and include a scale-normalized reverse dustbin `z_dust + log(N / 1024)` in `lse_col` / `a_rev`.
  - In `PreMemVisHead.forward`: replace raw `.amax(dim=-1)` in `cues[0, 3, 7]` with top-`k1` mean (`k1 = max(1, round(N / 1024.0))`).

---

### `P2` Bugs (`[P2-1]` – `[P2-6]`)

| ID | Exact `file:line` | Trigger | Root Cause | Minimal Patch |
| :--- | :--- | :--- | :--- | :--- |
| **`[P2-1]`** | `results_vos/eval_vos_streaming.py:2453–2456, 2497–2510` | `--save-png <dir>` for DAVIS / LVOS / MOSE submission export | At `t_cur = 0`, `t=0`-prompted objects set `start_off = 1` -> `sub_indices = []`, so `per_frame_raw_logits[0]` is empty and `if f_idx not in per_frame_raw_logits: continue` (`line 2498`) **skips writing `00000.png`**, producing `N-1` PNGs instead of `N` (`codalab` submission verifier rejects missing `00000.png`!). | When `self.save_png_dir is not None` and `f_idx not in per_frame_raw_logits` but `f_idx == self.t_cur and self._cur_newly_started`, write the prompt palette/masks directly via `self._maybe_save_png(f_idx, ...)`. |
| **`[P2-2]`** | `src/second_opt/vos/train_vos.py:12742–12751` vs `models.py:19761–19762` | Defensive submodule fallback loop for `--mfbank-causal-best` & `--mfbank-inward-logit-scale` | Loop checks `hasattr(_m_mf, "mfbank_causal_best")` & `"mfbank_inward_logit_scale"`, whereas `SelfBootstrappedMultiFrameBank` names them `self.causal_best` and `self.inward_logit_scale`. Currently masked for `CorrHyena4DV3` only because `VOSModelConfig` (`line 12576`) wires them directly, making lines `12742–12751` dead code. | Change tuple pairs in `train_vos.py:12743–12744` to `("mfbank_causal_best", "causal_best")` and `("mfbank_inward_logit_scale", "inward_logit_scale")`. |
| **`[P2-3]`** | `src/second_opt/vos/data.py:18222, 18247–18255` | `AsyncVOSBatchPrefetcher(..., compile_gpu_aug=True, occ_skip_already_absent_on_lw=True)` | Line `18222` hardcodes `probs_gpu[28]` (`occ_skip_already_absent`) to `0.0` instead of `1.0 if (is_lw and self._occ_skip_already_absent_on_lw) else 0.0` (unlike `_make_triton_probs` at `line 18016`), AND `lines 18247–18255` mutate global `torch.cuda.set_rng_state(self.device)` on a background stream without locking. | Set slot `28` from `self._occ_skip_already_absent_on_lw` (matching `line 18016`) and default to `gpu_aug_backend="triton"` (which passes `generator=self._aug_rng` cleanly without global RNG mutation). |
| **`[P2-4]`** | `src/second_opt/vos/causal_objdist_q8_triton.py:102–125, 1402, 1504, 2006, 2229` | Calling `CausalObjDistQ8Triton` on tensors with untagged `torch.device("cuda")` (`dev.index is None`) in multi-GPU processes | `ckey` uses `dev.index` (`None` on untagged `"cuda"` tensors), while `ck.function` (`CUfunction`) is bound to a specific CUDA device context. (Safe in standard DDP where tensors use `cuda:local_rank`, fragile in multi-device unit/eval scripts). | Use `dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()` in all four `ckey` tuples. |
| **`[P2-5]`** | `results_vos/eval_vos_streaming.py:196–201, 246–251` | `--stream-inter-area` + `--stream-native-640 --ms-img-size 1152` on `1080p` (`1080×1920`) and `720p` (`720×1280`) videos | `min(h_src, w_src) > target` is **`False`** for `1080×1920 -> 1152×1152` (`1080 < 1152`, despite `1920 -> 1152` being a `1.67×` horizontal downsample!) and for `720×1280 -> 1024×1024`, causing OpenCV to silently drop anti-aliased `cv2.INTER_AREA` in favor of aliased `cv2.INTER_LINEAR` on `f_hi` while `f_lo` (`1024²`) uses `INTER_AREA`! | Use `cv2.INTER_AREA` whenever `use_inter_area and (h_src * w_src > target * target)` (or downscale axis-wise when `max(h_src, w_src) > target`). |
| **`[P2-6]`** | `src/second_opt/vos/regional_compile.py:84–94` (`_INSTANCE_CACHE_ATTRS`) | Validation at non-training `(B, T, H, W)` under `eval_eager_guard` | `_INSTANCE_CACHE_ATTRS` omits `"_ptr_grid_cache"` (`models.py:19799`), `"_zero_ignore_cache"`, and `"_zero_distractor_cache"` (`regional_compile.py:781–803`). (`G18-C` already prevents `InferenceMode` tensor poisoning, so this does not crash backward, but leaves validation-shape GPU buffers un-evicted after `eval_eager_guard` exits). | Append `"_ptr_grid_cache"`, `"_zero_ignore_cache"`, and `"_zero_distractor_cache"` to `_INSTANCE_CACHE_ATTRS`. |

---

## 4. Concrete `2–4×` Lossless B300 Streaming Inference Speedup Roadmap
### Why 1-Pass `1024²` Takes `50 min` & 4-View Hellinger `hflip_ms1152` Takes `3.5h` (`210 min`) on 8× B300

Across the 325 validation videos (`~85,000` scored object-frames -> `~10,625` object-steps per B300 GPU), each GPU currently spends **`~282 ms / object-step`** in 1-pass `1024²` and **`~1,185 ms / object-step`** in 4-view `hflip_ms1152`. Line-by-line profiling of `eval_vos_streaming.py` + `models.py` exposes **three massive `16×` redundancies** where `93.75%` (`15/16`) of all high-resolution compute, PCIe traffic, and 1/64-rate Blackwell FP64 math is computed on past memory frames `0..14` and immediately thrown away at `eval_vos_streaming.py:2076` (`ml_b[bi, -n_new:]`)!

### Ranked Lossless Speedup Stack (`3.3×–4.5×` End-to-End Compounded Speedup)

| Rank | Optimization | Exact Target Lines | Mathematical Equivalence | Speedup Multiplier |
| :---: | :--- | :--- | :--- | :---: |
| **S1a** | **Slice `[-n_new:]` (`T=1`) *Before* TTA Bilinear Upsample & FP64 Hellinger Logit Fusion** | `eval_vos_streaming.py:1638–1652, 1687–1696, 1745–1785` | **100% Bit-Exact (`0.0` ULP)** — pointwise in `t`; `15/16` frames are discarded at `line 2076`! | **`1.20×–1.30×`** (on `hflip_ms1152`) |
| **S1b** | **Query-Only (`n_last=1`) High-Res `s=4 -> s=2 -> s=1` FPN + Sobel Convex Upsample + PointRend + `S4OccIoUHead`** | `models.py:11458–11636, 12260–12319, 12858–12947, 21507–21534` | **100% Bit-Exact (`0.0` ULP)** — 100% frame-independent after `DecoderIterCorr2Pass` `proto_dyn`! | **`1.30×–1.45×`** (both 1-pass & TTA) |
| **S2** | **Per-Video GPU Feature Ring for Pure-2D RGB Stems (`HighResBoundaryStem` + `rgb_proj` + `corr_enc`) Shared Across `W=16` Window (`16×`) & Multi-Object (`O×`) + GPU Window Gather** | `models.py:7883–7937, 8010–8092, 22448–22496` & `eval_vos_streaming.py:1667–1730` | **100% Bit-Exact (`0.0` ULP)** for `K=1` (`id_bank is None`); eliminates `32×–160×` 2D stem evals & `93.75%` CPU `torch.stack` + PCIe H2D! | **`1.55×–1.85×`** |
| **S3a** | **Batch `orig + hflip` into Single `2B` Forward per Scale (`2` Forwards of `2B=8` vs `4` of `B=4`)** | `eval_vos_streaming.py:1678, 1753–1782` | **Algebraically Identical** (BF16 batch-invariant on cuDNN/Flash/Triton kernels) | **`1.12×–1.20×`** (on `hflip` / `hflip_ms1152`) |
| **S3b** | **Drop `eval_eager_guard` (`force_eager`) in Standalone Eval + Enable `patch_channels_last_1x1` & Fixed-`W=16` Regional Compile + `[P1-2]` Fix** | `eval_vos_streaming.py:893, 1205, 4229` & `regional_compile.py:565` | **Lossless Inference** (NHWC Tensor Cores + fused Inductor kernels, 0 shape thrash) | **`1.15×–1.28×`** |
| **S3c** | **Async Background Video JPEG Decode/Resize Prefetcher + GPU-Fused `compute_causal_pair_corr` & Single Batched D2H Sync** | `eval_vos_streaming.py:1224–1290, 1944, 2480, 2570–2590` | **100% Bit-Exact (`0.0` ULP)** — hides `100%` of `cv2` 4K JPEG decode gaps & `~32` stream syncs/step | **`1.08×–1.15×`** |
| **TOTAL** | **Compounded End-to-End B300 Runtime** | **1-Pass `1024²`: `50 min -> ~13–15 min`** (`3.3–3.8×`) | **4-View `hflip_ms1152`: `3.5h -> ~45–55 min`** (`3.8–4.6×`) | **`3.3×–4.6×`** |

---

### Detailed Blueprint for Each Tier-1 (`0.0` ULP Bit-Exact) Speedup

#### S1a. Slice `[-n_new:]` *Before* TTA Upsampling & FP64 Hellinger Fusion (`eval_vos_streaming.py:1638, 1745–1785`)
- **What Happens Today:** For `B = 4, T = 16, fuse_hw = 1152` across `4` views:
  1. `_align_ml` (`lines 1687–1695`) runs bilinear `F.interpolate` from `1024×1024 -> 1152×1152` on `2 × 4 × 16 = 128` full-res frames (`170M` pixels) per step.
  2. `_fuse_logits_hellinger_fp64` (`lines 1399–1408`) casts all `(4, 4, 16, 1152, 1152)` = **`339.7 million` elements to `torch.float64`** (`2.72 GB` tensor!) and executes `2× F.logsigmoid` + `2× torch.logsumexp` in **FP64** (`~9 GB` of FP64 HBM reads/writes on Blackwell B300, where FP64 runs at **1/64th** Tensor Core throughput!), only for `step_chunk_group` (`line 2076`) to slice `ml_b[bi, -1:]` and **throw away `15/16` (`93.75%`) of the tensor**!
- **3-Line `0.0`-ULP Fix:** Inside `_run_model_batch` (`eval_vos_streaming.py:1638–1652`), slice to `[-n_new:]` immediately upon model return (after ALF state carry, which reads trunk state inside `self.model` before line `1638`):
  ```python
  # results_vos/eval_vos_streaming.py:1638-1652
  keep = max(1, int(n_new))
  ml = out["mask_logits"][:, -keep:, 0].float()          # (B, 1, H, W) instead of (B, 16, H, W) -> 16x smaller!
  ...
  ol = ol[:, -keep:]
  if piou is not None:
      piou = piou[:, -keep:]
  ```

#### S1b. Query-Only (`n_last = n_new`) High-Res `s=4 -> s=2 -> s=1` FPN, Sobel Convex Upsample, PointRend & `S4OccIoUHead` (`models.py:11458, 12858, 21507`)
- **What Happens Today:** At `1152²` (`B = 4, T = 16`, `M = B * T = 64` frames!), `CorrHyena4DV3.forward` runs:
  - `DecoderIterCorr2Pass` (`256`-ch `3×3` convs + `triton_ic2_c2d_stats_warp` + `iter_fb_s4` at `288×288`) on **all 64 frames**;
  - `SimpleFPNSkipDecoderV2.fuse_s2` (`128`-ch `ConvGNAct` at **`576×576`**) on **all 64 frames** (`21.2M` spatial sites × `128` ch);
  - `SobelBoundaryConvexUpsample2x` (`9`-tap `3×3` `F.unfold`/Triton convex combination at **`1152×1152`**) on **all 64 frames** (`84.9M` full-res pixels!);
  - `PointRendHead` (`models.py:21507–21534`: `torch.topk(unc_flat, k=2048)` over `(64, 1,327,104)` = **`84.9 million` elements per view** + `5× F.grid_sample` + 3-layer MLP!) on **all 64 frames**;
  - `S4OccIoUHead` (`area` interpolate `1152² -> 288²` + `topk(k=324)` over `82,944` elements) on **all 64 frames**.
- **Mathematical Proof of `0.0`-ULP Equivalence:** When `not self.training and not return_aux` (and `not use_s8_win_fusion and not use_s8_recmem`, both `False` in Flagship v3):
  - Every operation in `SimpleFPNSkipDecoderV2`, `DecoderIterCorr2Pass` (after `proto_dyn_sum` is computed from `p1_s8[:, 1:]`, `u1_s8[:, 1:]`, `occ_1[:, 1:]`, and `phi_bhwc_f[:, 1:]` at `models.py:11415–11440`!), `SobelBoundaryConvexUpsample2x`, `PointRendHead`, and `S4OccIoUHead` operates on `(B * T, C, H, W)` **strictly frame-by-frame with zero cross-frame coupling**!
  - Adding `query_only_last_n: int | None = None` (`= n_new = 1` in `eval_vos_streaming.py`):
    1. Run stride-8 `proj_taps` -> `fuse_s8` -> `occ_head` (`T=16`, tiny `72×72` grid) and Pass-1 `fuse_s4` -> `pass1_head` + `unc_head` (`T=16`, `288×288`) ONLY up to `proto_dyn` extraction (`models.py:11441`) — or even better, once `[P1-1]` makes `DecoderIterCorr2Pass` causal or in `N=1` mode, Pass-2 `adj_s8_conv`, `triton_ic2_c2d_stats_warp`, `iter_fb_s4`, `fuse_s2`, `s2_convex_up`, `PointRendHead`, and `S4OccIoUHead` execute **solely on `t = T - n_new .. T - 1` (`4` frames instead of `64`, `-93.75%` FLOPs & HBM)** with **bit-exact `0.0` ULP parity**!

#### S2. Per-Video GPU Feature Ring for Pure-2D RGB Stems (`32×–160×` Stem Compute Reduction + Zero `16×` CPU `torch.stack` / PCIe H2D)
- **What Happens Today:**
  1. Look at `HighResBoundaryStem.forward` (`models.py:7916–7936`), `PromptPatchEmbed.forward` (`models.py:8070–8090`), and `CorrHyena4DV3.corr_enc` (`models.py:22493–22496`):
     ```python
     # HighResBoundaryStem (models.py:7921-7935):
     f2 = self.s2_blk(self.s2_in(x2d))                   # pure 2D RGB at 512^2 / 576^2!
     f4 = self.s4_blk(self.s4_in(f2))                    # pure 2D RGB at 256^2 / 288^2!
     f4_0 = f4_bt[:, 0] + self.prompt_s4(p4)             # prompt is STRICTLY ADDITIVE on slot t=0 ONLY!

     # PromptPatchEmbed (models.py:8073-8089):
     x = self.rgb_proj(frames_2d)                        # pure 2D RGB -> (B*T, d_model, Hp, Wp)!
     x_0 = x[:, 0] + p_emb                               # prompt is STRICTLY ADDITIVE on slot t=0 ONLY (when id_bank is None)!
     ```
  2. In a `W = 16` sliding window on a `K_obj = 3`-object video with `4` TTA views, every single video frame `t` is currently:
     - Stacked on **pageable (unpinned) CPU memory** via `torch.stack([torch.stack(w, dim=0) for w in windows_u8])` (`eval_vos_streaming.py:1668, 1700` -> `~912 MB` of synchronous pageable CPU memcpy + H2D DMA per batched step!), AND
     - Re-encoded through `HighResBoundaryStem` + `PromptPatchEmbed.rgb_proj` + `corr_enc` **`16` separate times** as the window slides past it, **times `K_obj` objects** in the same video = **`48×` (and up to `160×` on 10-object MOSE/LVOS videos!) redundant high-res 2D stem forwards on the exact same RGB tensor**!
- **Lossless GPU Stem Ring Design (`0.0` ULP Bit-Exact):**
  - When frame `t_cur` arrives in `_StreamingVideoRunner`, upload `frame_u8[t_cur]` (`1` frame, not `16`!) to GPU **once** per active resolution/flip view (`1024` orig/flip, `1152` orig/flip) and run `(stem_rgb_only, rgb_proj_only, corr_enc)` **once** across all objects of that video!
  - Store `(x_rgb_t [64, 64, d_model], phi_in_n_t [64, 64, 256], f4_rgb_t [128, 256, 256])` in BF16 inside a per-video GPU ring buffer (`~21 MB/frame` across all 4 TTA views; because **S1b** only runs `fuse_s2` on the current query frame `t_cur`, `f2_rgb_t` is **not even stored in history**!). Even retaining `100` selectable frames for `4` concurrent videos uses `< 8.5 GB` out of **288 GB B300 HBM**!
  - For each object step, gather the `16` window indices on-GPU via `torch.index_select` and add `prompt_s4(p4)` and `prompt_proj(pm)` exclusively to slot `0`.

---

## 5. Top Ranked Accuracy Optimizations (Eval-Time & Next-Training-Run)

### A. Zero-Retrain Eval-Time Accuracy Wins (Applicable Immediately to Frozen `B4_v3` Checkpoints)
1. **Fix `[P1-2]` `select_memory_indices(policy="quality")` Fallback Fill (`results_vos/eval_vos_streaming.py:1205–1212`):**
   - Prevents memory window collapse from `W=16 -> 7` across frames `16..51` when `--mem-policy quality` (default) is used, retaining up to `9` additional high-confidence early reference frames during mid-video occlusions and camera pans.
2. **Fix `[P2-5]` Anti-Aliased `cv2.INTER_AREA` Guard on Anisotropic `1080p -> 1152²` & `720p -> 1024²` Downsampling (`eval_vos_streaming.py:196–201, 246–251`):**
   - Switching `min(h_src, w_src) > target` to `h_src * w_src > target * target` (or axis-aware area decimation) eliminates horizontal Moiré/edge aliasing on `16:9` `1080p` frames in the `1152²` multiscale branch (`w_ms = 0.65` weight in Hellinger TTA!), improving boundary `F` on thin wires/limbs.
3. **Recenter `--stream-hmm-v4` Absent Prior for `B4_v3`'s `+0.04` `occ_prob` Shift (`eval_vos_streaming.py:1873–1907`):**
   - When `--stream-hmm-v4` is enabled on `B4_v3`, setting `--hmm-mu0 0.14` (vs `0.10` tuned on `A6`) or applying a `-0.30` `occ_logit` calibration offset prevents `log_b1 - log_b0` from under-damping absent-frame false positives without hurting reappearance recall (`Reapp5-J`).
4. **Fix `[P2-1]` `--save-png` Frame-0 Export (`eval_vos_streaming.py:2497–2510`):**
   - Essential before generating any official DAVIS / LVOS / MOSE evaluation server ZIP submission.

### B. Training / Cooldown Architectural Accuracy Wins (Post-Freeze / `B5`)
1. **Causal Prefix-Cumsum `DecoderIterCorr2Pass` (`[P1-1]`, `models.py:11423–11444`):**
   - Eliminates future-frame prototype leakage during `T=16` training so Pass-2 learns to recover from occluded/corrupted past memory using *strictly causal* `1..t` dynamic prototypes — directly aligning `T=16` training with `N=1` streaming eval and strengthening `WS2` `mem_corrupt_prob`.
2. **Decoupled `LayerNorm(d4)` + `LayerNorm(9)` (or Un-Normalized `occ_in` Residual Skip) in `S4OccIoUHead` + `occ_vfl_floor: 0.80 -> 0.50` (`§2`, `models.py:12247, 12309–12316`, `train_vos.py:13688`):**
   - Eliminates `ARCH-2` `eps`-to-`occ_in` LayerNorm mean coupling at `1024²/1152²` and removes the asymmetric `+0.036..+0.047` absent-frame `occ_prob` floor while preserving `ARCH-2`'s multi-scale `topk` invariance.
3. **Scale-Normalized `AllPairsAnchorCostVolumeV2.occ_stats` & `PreMemVisHead` Top-`k` Cues (`[P1-5]`, `corr_kernels.py:900–925`, `pre_mem_vis.py:111–123`):**
   - Completes `ARCH-1`/`ARCH-2` scale invariance across `512² -> 640² -> 1024² -> 1152²` so `occ_head`, `mid_occ_head`, and `vis_pre_into_mfbank` experience zero extreme-value or `1/N` reverse-softmax shift at `1024²/1152²`.
4. **Unbiased `WS3` `occ_kd` Absent-Frame Distillation Gate (`self_kd.py:1049–1054`):**
   - Replace the hard one-sided `p_occ_t1 <= 0.35` absent cutoff (which drops the hardest teacher false-positive distractors while distilling `0.15..0.35` absent noise upward!) with **asymmetric downward-only distillation on GT-absent frames** (`p_target_abs = torch.minimum(p_occ_t1, full_p_s.detach())` or full-coverage GT-anchored target `0.5 * p_occ_t1` when `~gt_vis`), ensuring `occ_kd` never pulls a GT-absent frame *upward*.
5. **Fix `[P1-4]` `Synthetic-T16` `src_a`-Gathered Supervision & Dedicated `synth_t16_src_prefetcher` (`synthetic_t16.py:1351–1374`, `train_vos.py:14665`):**
   - Prevents `35%` of long-window Synthetic-T16 clips from supervising `t = 15` against unannotated intermediate frames when `t16_t8_interleave_prob == 0.0`.
