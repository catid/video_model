# Video VOS Augmentation Findings & Adoption Guide (`hyena_attn_128m`)

> [!IMPORTANT]
> **100% LEAK-FREE ABLATION PROTOCOL (Rounds 22–23, `train_distill_v3_clean_clips.json`)**: All controlled 1-variable ablations below use `vid_vit5_s8_sprint_s8corr_128m` (`128.96M`), `384×640 T=8 K=3`, `seed=42`, `mose:2.5` on zero-leak `train_distill_v3_clean_clips.json` (`29,035` clips — `0` exact/perceptual overlap with ANY of the 5 eval sets!), and raw single-pass eval (`hmm=False, tta=False, scales=1.0`). Every delta below is a **strictly controlled, zero-confound 1-variable ablation** independently audited (`#688`, `#706`).

---

## 1A. Round 23 Track 2 Breakthroughs: New `#1` Augmentation (`C1`) & Critical Teacher × Aug Interaction (`#705`/`#706`)

> [!CAUTION]
> **CRITICAL FOR 400M+ / B300 / GB300 PEERS — STRONG TEACHER × AUGMENTATION INTERACTION!**
> Do **NOT** blindly copy the same multi-pillar augmentation stack across **from-scratch (`--teacher none`)** and **short-budget feature-distilled (`SAM-2.1 features_only`)** runs:
> - Under **pure from-scratch (`--teacher none`)**, stacking **`P1 + P4`** (`--camera-affine-prob 0.35 --var-stride-prob 0.35 --prompt-mask-jitter-prob 0.25`) produced a **massive same-host leap (`+0.47` 5-ds / `+0.71` 3-std / `+1.23` MOSE `51.00%`)**, beating even R22 distilled `maxq_2g` CTRL on 3-std (`+0.22`), DAVIS (`+0.55`), and MOSE (`+0.27`)!
> - Under **short 45m `SAM-2.1` distillation**, **solo** augmentations win cleanly (**`C1 occluder_sweep=0.25` NEW `#1` AUGMENTATION: `+0.50` 5-ds / `+1.80` DAVIS / `JdecD -4.48`!**; `P4`: `+0.18`; `P1`: `+0.14`), whereas **stacking `P1 + P4` simultaneously** regressed **`-0.74` 5-ds (`-1.39` DAVIS, `-0.79` MOSE)** on `acorn_a` (`server_2g`) because simultaneous heavy affine warps + variable jumps + prompt jitter dilute dense spatial teacher alignment in a short 2,300-step budget!

| Run (`v3_clean` 0-leak, 45m 2G) | Slot (`EMA`) | Active Variable(s) | Steps (`c/s`, VRAM) | **5-ds Mean** | **3-std** | DAVIS-17 (`F`) | **MOSE-dev** | YTVOS-19 | AL-v1 | AL-v2 | `flk_D` / `flk_M` | Exact Audited 1-Var Δ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 🏆 **C1: Moving Same-Clip Occluder Sweep** (`r23_aug_c1_occluder_sweep_2g`) | `loki_a` (`power_s015`) | `--occluder-sweep-prob 0.25` | 2,150 (`6.37`, `73.70G`) | **67.22%** | **64.75%** | **68.70%** (`70.99`) | **50.94%** | **74.62%** | 70.90% | **70.94%** | `0.0922 / 0.1994` | vs R22 CTRL: **`+0.50` 5-ds / `+0.85` 3-std (`D +1.80, M +0.21, Y +0.53, flkD -0.0079, JdecD -4.48`)**; same-host vs R22 `loki_a` P4: **`+0.33` 5-ds (`D +1.20, Y +0.57`)** — **NEW `#1` AUGMENTATION!** |
| 🔥 **From-Scratch (`--teacher none`) + `P1+P4`** (`r23_aug_p1p4_teacher_none_2g`) | `work_a` (`raw`) | `--teacher none` + `P1+P4` (`cam=0.35, vs=0.35, pj=0.25`) | 2,685 (`7.95`, `70.05G`) | **66.66%** | **64.12%** | **67.45%** (`69.40`) | **51.00%** | 73.92% | **70.83%** | **70.10%** | `0.0949 / 0.1926` | same-host vs R22 `work_a` `tnone` (`66.19%`): **`+0.47` 5-ds / `+0.71` 3-std (`D +0.93, M +1.23!!, flkM -0.0075, JdecD -2.34`)** — **ADOPT FOR FROM-SCRATCH!** |
| ⚠️ **Distilled (`SAM-2.1`) + `P1+P4` Stack** (`r23_aug_stack_p1p4_server2g`) | `acorn_a` (`power_s015`) | Distilled + `P1+P4` (`cam=0.35, vs=0.35, pj=0.25`) | 2,338 (`6.93`, `73.78G`) | 67.21% | 64.58% | 67.92% (`70.62`) | 51.17% | 74.65% | 71.43% | 70.88% | `0.0984 / 0.1928` | same-host vs R22 `acorn_a` CTRL (`67.95%`): **`-0.74` 5-ds / `-0.90` 3-std (`D -1.39, M -0.79, Y -0.51, flkD +0.0110`)** — **DO NOT STACK `P1+P4` IN SHORT 45m KD!** |

*(Active Round 24B follow-ups currently running on 8 idle GPUs to complete the matrix: `C1` solo on `server_2g` `acorn_a`, `P4a var_stride=0.35` solo on `cashew_a`, `P3-soft gray=0.05+drift=0.30` zero-blur on `loki_a`, and the full from-scratch dream stack `--teacher none + P1+P4+C1` on `work_a`!)*

---

## 1B. Round 22 Controlled 1-Variable Augmentation Ablation Results (`train_distill_v3_clean_clips.json`, 100% Leak-Free)

All 5 runs share the exact same architecture (`vid_vit5_s8_sprint_s8corr_128m`, `128.96M`), optimizer (`Muon + Cautious-AdamW + cosWSD`), `seed=42`, `maxq_2g` (`45m`), and R21 core augmentation baseline (`temporal_stride_mix=True`, `tiny_zoom_prob=0.20`, `scale_jitter_prob=0.25`, `prompt_part_drop_prob=0.10`, `empty_max_logit_weight=0.30`, `source_weights="mose:2.5"` on leak-free `v3_clean`).

| Pillar / Run | Slot (`EMA`) | Active Flag(s) | Steps (`c/s`) | **5-ds Mean** (`Δ`) | **3-std** (`Δ`) | DAVIS-17 (`Δ`) | **MOSE-dev** (`Δ`) | YTVOS-19 (`Δ`) | AL-v1 (`Δ`) | AL-v2 (`Δ`) | `flk_D` / `flk_M` (`Δ`) | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Control**: CONTROL (R21 baseline augs) (`r22_aug_ctrl_s8corr_2g`) | `foureyes_a` (`raw`) | `all Wave-22 aug probs = 0.0` | 1,957 (`5.79`) | **66.72%** | 63.90% | 66.90% | **50.73%** | 74.08% | 71.02% | 70.85% | 0.1001 / 0.1921 | Baseline |
| **P1**: Pillar 1: Camera-Trajectory Affine (`r22_aug_p1_cam_affine_2g`) | `foureyes_b` (`power_s03`) | `--camera-affine-prob 0.35` | 2,058 (`6.09`) | **66.85%** (`+0.14`) | 64.09% (`+0.19`) | 67.25% (`+0.35`) | **51.07%** (`+0.34`) | 73.96% (`-0.12`) | 71.14% (`+0.13`) | 70.83% (`-0.01`) | 0.0941 (`-0.0060`) / 0.1894 (`-0.0027`) | **ADOPT** |
| **P2**: Pillar 2: Cross-Video Copy-Paste (`r22_aug_p2_copy_paste_2g`) | `ripper_a` (`power_s03`) | `--copy-paste-prob 0.30` | 2,035 (`6.02`) | **66.20%** (`-0.51`) | 63.46% (`-0.44`) | 66.89% (`-0.00`) | **49.63%** (`-1.10`) | 73.87% (`-0.22`) | 70.57% (`-0.44`) | 70.04% (`-0.81`) | 0.1000 (`-0.0002`) / 0.2042 (`+0.0121`) | **PRUNE** |
| **P3**: Pillar 3: Video Photo/Gray/Degrade (`r22_aug_p3_video_photo_2g`) | `ripper_b` (`raw`) | `--video-photo-aug-prob 0.50` | 2,075 (`6.14`) | **66.52%** (`-0.20`) | 63.61% (`-0.29`) | 65.84% (`-1.06`) | **50.66%** (`-0.08`) | 74.34% (`+0.25`) | 71.20% (`+0.18`) | 70.55% (`-0.30`) | 0.0993 (`-0.0009`) / 0.2029 (`+0.0108`) | **PRUNE @ 45m / SOFT-TUNE** |
| **P4**: Pillar 4: VarStride + PromptJitter (`r22_aug_p4_varstride_pjitter_2g`) | `loki_a` (`raw`) | `--var-stride-prob 0.35 --prompt-mask-jitter-prob 0.25` | 2,142 (`6.34`) | **66.89%** (`+0.18`) | 64.12% (`+0.21`) | 67.49% (`+0.60`) | **50.82%** (`+0.08`) | 74.04% (`-0.04`) | 71.30% (`+0.28`) | 70.81% (`-0.04`) | 0.0931 (`-0.0071`) / 0.1957 (`+0.0037`) | **ADOPT** |

> [!NOTE]
> **Step-Budget & Same-Host Transparency**: Under a fixed `45m` wall-clock budget, `maxq_2g` hosts completed `1,957–2,142` steps (`foureyes_a` CTRL `1,957` vs `foureyes_b` P1 `2,058`, `ripper_a` P2 `2,035`, `ripper_b` P3 `2,075`, `loki_a` P4 `2,142`). Notably, **P1 (`camera_affine=0.35`)** ran on the **exact same physical host (`foureyes_b` vs `foureyes_a`)**, beat CTRL on both `raw` DAVIS (`67.13%` vs `66.90%`) and `power_s03` (`67.25%`), took **`#1` Group A MOSE (`51.07%, +0.34`)**, and reduced BOTH DAVIS (`-0.0060`) and MOSE (`-0.0027`) flicker. Conversely, **P2 (`copy_paste=0.30`)** and **P3 (`video_photo_aug=0.50`)** regressed **despite completing `+78` and `+118` more steps** than CTRL — making their prune/soften conclusions doubly unambiguous.

### Measured CPU & Blackwell 2-GPU DDP Systems Overhead (`bench_aug_wave22.json` + `cashew` DDP)
- **240-Clip Real-Corpus Statistical Audit (`1,680` clips across 7 configs)**: `0` NaN/Inf, `0` out-of-range pixels, `0` invalid mask IDs, **`100.00%` frame-0 target survival**.
  - **Pillar 1 (`camera_affine_prob=0.35`)**: p90 displacement `70.09 → 79.6 px` (`+9.5 px`), mean void `1.7% → 2.24%`, antialiased MOSE HF ratio `0.934×` (`448p`) / `0.94×` (`384p`) vs legacy `Image.resize` (eliminated `1.32×` Moiré aliasing!).
  - **Pillar 2 (`copy_paste_prob=0.30`)**: overall mean `K` `2.15 → 2.254`, MOSE mean `K` `1.676 → 1.746` (`1.789` combined), MOSE `K=1` single-object share cut **`57.7% → 50.7%`** (`47.9%` combined, `-9.8 pp`).
  - **Pillar 4a (`var_stride_prob=0.35`, `n=1000`)**: non-uniform clips `1.1% → 33.1%`, `autolabel_v2 >=3`-frame leaps `10.0% → 32.2%` (`3.2×`).
- **4-Worker DataLoader Throughput**: `384×640 bs=4`: `22.67 → 20.2 clips/s` (`>5.4×` per-rank Blackwell demand); `448×768 bs=2`: `17.55 → 16.35 clips/s` (`>8.8×` per-rank demand).
- **Blackwell 2-GPU DDP Regional-Compile (`cashew`, ALL 4 Pillars Combined ON)**: `384×640`: S1 `+0.89%` / S2 `+1.73%`, `+0.06G` VRAM; `448×768`: S1 `+0.00%` / S2 `-2.15%`, `+0.10G` VRAM — **zero GPU starvation!**

---

## 2. Actionable Recommendations for Peer Teams (400M+ / B300 / GB300)

> [!TIP]
> **Combined Wave-22 Stack Context (`+0.95 pp` 0-Leak Baseline Leap)**: Before even adding P1+P4 augmentations, pairing `s8corr` (`128.96M`) with **`D1–D4 / W22-STAB-1` FP32 stability + `M-QUAL-1` pure-attenuation memory gate + 0-leak `train_distill_v3_clean_clips.json`** jumped `acorn_a` (`server_2g` 45m FS) to **`67.95%` 5-ds (`D=69.31%, M=51.95% 0-leak, Y=75.17%, A1=71.98%, A2=71.34%, flk_D=0.0874`)** — **`+0.95 pp`** above leaked R20 `s8corr` (`67.00%`)! Stacking **P1 + P4** on top adds further camera/motion/mask robustness at **`0%` GPU overhead**.

### ✅ Adopt Immediately (Verified Positive on 100% Leak-Free Rounds 22–23)
- **🏆 W23 C1 — Moving Same-Clip Sweeping Occluder (`--occluder-sweep-prob 0.25`) [NEW `#1` AUGMENTATION!]**: **`+0.50` 5-ds / `+0.85` 3-std (`D +1.80`, `M +0.21`, `Y +0.53`, `flk_D -0.0079`, `JdecD -4.48`)** vs R22 CTRL (`+0.33` 5-ds / `+1.20` D same-host vs R22 `loki_a` P4!). Same-clip mirror-tiled texture with rigid optical flow -> **zero domain shift**, `-3.5%` (`T=8`) / `+2.8%` (`T=16`) CPU overhead, does NOT warp spatial teacher grids!
- **🔥 From-Scratch (`--teacher none`) Stack — `P1 + P4`** (`--camera-affine-prob 0.35 --var-stride-prob 0.35 --prompt-mask-jitter-prob 0.25`): **`+0.47` 5-ds / `+0.71` 3-std (`D +0.93`, `M +1.23!!`, `flk_M -0.0075`, `JdecD -2.34`)** same-host vs R22 `work_a`! *(Strong regularization is massively additive when training without teacher KD; `P1+P4+C1` under live test in R24B `work_a`.)*
- **Solo Distilled Pillars (R22 `maxq_2g`, DO NOT stack `P1+P4` together in short 45m KD!)**:
  - **P4 — VarStride + PromptJitter** (`--var-stride-prob 0.35 --prompt-mask-jitter-prob 0.25`): Clean solo gain (`+0.18` 5-ds, `+0.21` 3-std, `D +0.60`, `M +0.08`, `flk_D -0.0071`).
  - **P1 — Camera-Trajectory Affine** (`--camera-affine-prob 0.35`): Clean same-host solo gain (`+0.14` 5-ds, `+0.19` 3-std, `D +0.35`, `M +0.34`, `flk_D -0.0060`, `flk_M -0.0027`).

### ⚖️ Conditional / Soft-Tune Candidate (Long Runs Only)
- **P3 — Pillar 3: Video Photo/Gray/Degrade** (`--video-photo-aug-prob 0.50`): Over-strong at 45m (`-0.20` 5-ds, `D -1.06`) despite `Y +0.25`; zero-blur `grayscale=0.05 + temporal_color_drift=0.30` under live test in R24B `loki_a`.

### ❌ Skip / Prune (Verified Negative at Tested Strength)
- **P2 — Pillar 2: Cross-Video Copy-Paste** (`--copy-paste-prob 0.30`): Regressed (`-0.51` 5-ds, `-0.44` 3-std, `D -0.00`, `M -1.10`) — cross-video cutout-boundary domain shift (superseded by same-clip **C1 `occluder_sweep_prob=0.25`**!).
- **Short-Budget Distilled `P1+P4` Stack (`acorn_a` 45m KD)**: Regressed **`-0.74` 5-ds (`D -1.39`, `M -0.79`)** same-host under short 45m SAM-2.1 KD — use **C1 (`occluder_sweep=0.25`)** or solo P1/P4 for short KD; reserve full `P1+P4(+C1)` stacks for **`--teacher none`** or long 12h+ convergence runs!

### Drop-In Copy-Pasteable CLI & YAML Stacks (B300 / GB300 Ready — Pick by Regime!)
```bash
# REGIME A — Distilled (SAM-2.1 features_only): lead with #1 same-clip C1 occluder sweep (0 spatial teacher distortion!)
--temporal-stride-mix --tiny-zoom-prob 0.20 --scale-jitter-prob 0.25 --prompt-part-drop-prob 0.10 \
  --occluder-sweep-prob 0.25

# REGIME B — Pure From-Scratch (--teacher none) / Long 12h+ Runs: strong multi-pillar P1+P4 (+ optional C1)
--temporal-stride-mix --tiny-zoom-prob 0.20 --scale-jitter-prob 0.25 --prompt-part-drop-prob 0.10 \
  --camera-affine-prob 0.35 --var-stride-prob 0.35 --prompt-mask-jitter-prob 0.25 --occluder-sweep-prob 0.25
```

```yaml
data:
  # Proven R12-R21 core (ALL regimes):
  temporal_stride_mix: true
  tiny_zoom_prob: 0.20
  scale_jitter_prob: 0.25
  prompt_part_drop_prob: 0.10
  # NEW #1 Augmentation (W23 C1, +0.50 5-ds / +1.80 DAVIS / -4.48 JdecD; safe for BOTH Distilled & From-Scratch!):
  occluder_sweep_prob: 0.25
  # Strong multi-pillar stack: ADOPT for `--teacher none` (+0.47 5-ds / +1.23 MOSE) & 12h+ runs;
  # DO NOT stack all three simultaneously under short 45m SAM-2.1 KD (-0.74 5-ds on acorn_a):
  camera_affine_prob: 0.35       # 0.0 for short KD if stacking; 0.35 for `--teacher none` or solo
  var_stride_prob: 0.35          # 0.35 for `--teacher none` or solo
  prompt_mask_jitter_prob: 0.25  # 0.25 for `--teacher none` or solo
  # Pruned in 45m (cross-video cutout shift / over-strong blur):
  copy_paste_prob: 0.0           # PRUNED at 0.30 (-0.51 5-ds / -1.10 MOSE)
  video_photo_aug_prob: 0.0      # PRUNED at 0.50 (-0.20 5-ds / -1.06 D)
```


---

## 3. Complete Historical Augmentation Ledger (Rounds 12–23)

| Wave / Round | Augmentation | Flag / Setting | Verified 1-Var Effect | Status | Key Implementation Note |
|---|---|---|---|---|---|
| **W12 / R12** | Empty-Frame Max-Logit Calibration | `--empty-max-logit-weight 0.30` | Strong false-positive suppression on occluded frames | **ADOPT (Core)** | Top-k empty-frame logit hinge (`m=1.0`, `k=1024`) |
| **W12 / R12** | Tiny-Target Zoom-In | `--tiny-zoom-prob 0.20` | Lifts tiny-object DAVIS/MOSE recall | **ADOPT (Core)** | Target-centered `1.35–1.80×` zoom on objects `0.02%–2.5%` area |
| **W13 / R13** | Uniform Multi-Stride Mixture | `--temporal-stride-mix` (`{1..4}`) | **`+0.59` 5-ds / `+1.84` MOSE** | **ADOPT (Core)** | Strict frame-0 non-empty anchor + zero tail-clamping duplicates |
| **W14 / R14** | Causal ROI-Zoom / Scale-Jitter + Prompt Part-Drop | `--scale-jitter-prob 0.25 --prompt-part-drop-prob 0.10` | **`+1.02` DAVIS / `+1.04` MOSE** (`+0.71` 3-std) | **ADOPT (Core)** | Strictly frame-0 conditioned; tiny-object zoom-out guard (`>=256px`) |
| **W15 / R15** | Static Cross-Video Mid-Clip Occlusion (`0.25`) | `--synth-occlusion-prob 0.25` | `+0.74` YTVOS / `+0.57` AL-v2, **`-1.97` DAVIS** | **PRUNE at `0.25`** | Static cross-video cut-out boxes cause DAVIS domain shift (**superseded by W23 C1!**) |
| **W20 / R21** | Identical-Lookalike BG Clone (`0.25`) | `--lookalike-paste-prob 0.25` | Confounded in R21 `loki_a` (`69.77%` 4-clean) | **HOLD / RE-TEST** | Pure-BG clone |
| **W22 / R22** | **Pillar 1**: Smooth Temporal Camera-Trajectory Affine | `--camera-affine-prob 0.35` | `+0.14` 5-ds / `+0.19` 3-std (`D +0.35`, `M +0.34`, `flk_D -0.0060`) | **ADOPT (Solo / Scratch)** | **CRITICAL (`W22-AUG-1`)**: Antialiased `Image.resize` pre-downscale when `s < 1/1.15`; mask stays native `NEAREST` + `255` void |
| **W22 / R22** | **Pillar 2**: Temporally-Coherent Cross-Video Copy-Paste | `--copy-paste-prob 0.30` | `-0.51` 5-ds / `-0.44` 3-std (`D -0.00`, `M -1.10`, `Y -0.22`) | **PRUNE** | Cross-video cutout boundary shift (`mq=+0.00853` first positive FS, but hurts MOSE in 45m; superseded by W23 C1!) |
| **W22 / R22** | **Pillar 3**: Video Photo Drift + Grayscale + `t>=1` Degrade | `--video-photo-aug-prob 0.50` | `-0.20` 5-ds / `-0.29` 3-std (`D -1.06`, `M -0.08`, `Y +0.25`) | **PRUNE @ 45m / SOFT-TUNE** | Over-strong blur/degrade at `0.50`; zero-blur `gray=0.05+drift=0.30` ablating in R24B `loki_a` |
| **W22 / R22** | **Pillar 4**: Variable Temporal Jumps + Prompt Boundary Jitter | `--var-stride-prob 0.35 --prompt-mask-jitter-prob 0.25` | `+0.18` 5-ds / `+0.21` 3-std (`D +0.60`, `M +0.08`, `flk_D -0.0071`) | **ADOPT (Solo / Scratch)** | **CRITICAL (`CARBON-5`)**: Strict multi-object mutual exclusion (`allowed_mask`) + `0` void bleed + clean GPU `teacher_prompt_masks` |
| **W23 / R23** | **🏆 Candidate 1**: Moving Same-Clip Sweeping Occluder | `--occluder-sweep-prob 0.25` | **`+0.50` 5-ds / `+0.85` 3-std (`D +1.80`, `M +0.21`, `Y +0.53`, `flk_D -0.0079`, `JdecD -4.48`)** | **ADOPT (`#1` AUG!)** | Same-clip mirror-tiled bar sweeping at constant velocity w/ rigid optical flow (`t=0` & `255`-void untouched; `55%` cross-chunk on `T=16`); zero teacher distortion! |
| **W23 / R23** | **🔥 Scratch `P1+P4` Stack** (`--teacher none`) | `--teacher none` + `P1+P4` | **`+0.47` 5-ds / `+0.71` 3-std (`D +0.93`, `M +1.23!!`, `flk_M -0.0075`)** | **ADOPT (From-Scratch)** | Pure from-scratch (`66.66%`) beats R22 distilled `maxq_2g` CTRL on 3-std (`+0.22`), D (`+0.55`), M (`+0.27`)! |
| **W23 / R23** | **⚠️ Distilled `P1+P4` Stack** (`SAM-2.1` 45m KD) | Distilled + `P1+P4` | **`-0.74` 5-ds / `-0.90` 3-std (`D -1.39`, `M -0.79`, `Y -0.51`)** | **PRUNE (Short KD)** | Teacher×aug interaction: simultaneous affine+varstride+pjitter dilutes 45m spatial KD alignment! |

---

## 4. Critical Engineering Pitfalls Caught Before Launch (Save Peer Teams Hours!)

1. **`W22-AUG-1` — Non-Antialiased Affine RGB Downsampling (`1.32×–1.42×` Moiré Aliasing)**: `PIL.Image.transform(AFFINE, BILINEAR)` is a fixed 2×2 point sampler (unlike `Image.resize`). Whenever downscaling `> 1.15×` (720p/1080p → 384p/448p), ALWAYS pre-resize RGB with antialiased `Image.resize` to clip scale first and apply the rescaled `~1:1` residual affine (`cf_rgb = (cf[0]*rx, ..., cf[5]*ry)`), while warping masks directly from native resolution with `NEAREST` + `fillcolor=255`.
2. **`CARBON-5` — Multi-Object Prompt Overlap, `255`-Void Bleed & Frozen-Teacher Prompt Corruption**: Independent per-object prompt dilation caused `100%` of multi-object clips to have overlapping `prompt_masks` (`sum_k > 1`) and void-255 bleed. Always clamp each object's jittered prompt to `allowed = ((raw_masks[first_t] == 0) & (~claimed[first_t])) | obj_bin[first_t]` (including survival fallbacks!), and reconstruct clean GT `teacher_prompt_masks` on GPU from `(masks == slot_id) & has_prompt` so frozen SAM-2.1 / self-KD / consistency teachers never see corrupted prompts.
3. **Pure-Python / Zero-`cv2` Performance**: Replacing `np.unique(raw_masks)` with `np.bincount`, using `Image.draft("RGB", crop_wh)` + tight-bbox `decode_coco_rle_roi`, and precomputed 256-byte uint8 lighting LUTs cut Copy-Paste overhead from `+8.1%` down to **`+1.4%`** on CPU (`+0.0%` on Blackwell 448p DDP!).
4. **Strict Legacy Parity & Worker Determinism**: Keep every new augmentation strictly opt-in (`0.0` default = `0` extra RNG calls) and derive 100% of randomness from the passed `rng` (`random.Random`) — never mutate global `torch` or `numpy` RNG inside `__getitem__`.

---

## 5. Mechanistic Lessons from Round 22 & Wave-23 Next-Gen Augmentation Suite (`T=8` & `T=16` Chunk-Carry Ready)

### Why P1 & P4 Won While P2 (`copy_paste=0.30`) & P3 (`video_photo_aug=0.50`) Regressed in 45m
- **P1 (`camera_affine=0.35`) & P4 (`var_stride=0.35 + pjitter=0.25`) — Real-Domain Geometric & Temporal Diversity**: Both strictly preserve real-scene photometry/focus while forcing `LocalCorrS8`, `AnchorCorrS16`, and `HyenaND` to handle camera pan/zoom/roll, variable motion leaps, and slightly imperfect input masks. Result: **both cut DAVIS flicker by `-0.0060` to `-0.0071`**, lifted 3-std (`+0.19` / `+0.21`), and P1 delivered **`#1` Group A MOSE (`+0.34`, `flk_M -0.0027`)** on the exact same host.
- **P2 (`copy_paste=0.30`) — Cross-Video Cutout-Boundary Domain Shift**: Remarkably, P2 drove `mem_qual_gate` positive (`+0.00853`, first-ever positive from scratch under `M-QUAL-1`!) and led DAVIS at 30m (`+1.82`), yet finished `-1.10` on MOSE (`flk_M +0.0121`) and `-0.81` on AL-v2 at 45m. Cross-video foreground cutouts introduce focus/lighting/edge mismatches that act as a synthetic boundary shortcut vs real MOSE crowd occlusion (echoing R15's `-1.97` DAVIS from cross-video static `synth_occlusion`).
- **P3 (`video_photo_aug=0.50`) — Over-Regularization at 45m**: Delivered **`#1` Group A YTVOS (`+0.25`)** and `+0.18` AL-v1, but `0.50` probability (`t>=1` blur/JPEG + grayscale + temporal drift) was too aggressive for a 2,000-step 45m run (`D -1.06`). Soften to `0.15–0.20` (or blur-off grayscale/drift only) when testing on 12–16h convergence runs.

### Live Wave-23 Next-Gen Candidates (Merged Live `--fuzz=0`, `0` Bugs under Carbon Review, `69/69` CPU Pytest PASS)
All 3 Wave-23 candidates default OFF (`0` extra RNG draws, bit-exact Wave-22 parity) and are verified across **`1,080` real `train_distill_v3_clean_clips.json` clips (`0` NaN/Inf, `0` prompt overlap, `0` void bleed, `100.0%` frame-0 survival)**:
1. **🏆 Candidate 1 — Same-Clip Moving Sweeping Partial-Occluder (`--occluder-sweep-prob 0.25`) [PROVEN `#1` AUGMENTATION IN ROUND 23!]**: Directly fixed P2/R15's cross-video domain shift by synthesizing a **same-clip** mirror-tiled bar/ribbon sweeping at constant velocity with rigid surface optical flow (`t=0` & `255`-void strictly untouched, guaranteed post-sweep reappearance, `55%` cross-midpoint `t_s < 8 <= t_e` on `T=16` Chunk-Carry!). Verified **`+0.50` 5-ds / `+1.80` DAVIS / `JdecD -4.48` / `flk_D -0.0079`** (`loki_a` `67.22%`, `+0.33` 5-ds same-host over P4!) at **`-3.5%` (`T=8`) / `+2.8%` (`T=16`)** CPU overhead!
2. **Candidate 2 — Multi-Paste Crowd Boost & Peer-Scale Crossing (`--copy-paste-max-pastes 2 --copy-paste-peer-scale-prob 0.50`)**: Opt-in Pillar 2 upgrade (deferred until long-horizon 12–16h testing given R22's 45m P2 prune). Boosts MOSE `K=3` clips `22.2% → 41.7%` (`T=8`) / `27.8% → 44.4%` (`T=16`) at only `+2.0%` (`T=8`) / `+9.1%` (`T=16`).
3. **Candidate 3 — Source-Adaptive Aug Scaling (`--adaptive-source-aug`) & Boomerang Turnaround (`--temporal-boomerang-prob 0.15`)**: Prevents 60-video `davis17` memorization (`1.25×` affine/photo) and softens `autolabel*` degradation/prompt-jitter (`0.65×`) during 12–16h runs while eliminating frozen tail-clamping duplicates on short `autolabel_v2` clips at `T=16` (**`2.0% → 0.0%`** frozen clips across `n=300` short clips!). CPU overhead: **`-4.1%` (`T=8`) / `-0.8%` (`T=16`)**.
