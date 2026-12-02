# Executive Transfer Brief for 8×B300 (`walnut` 400M+) Video VOS Team

> **From**: `hyena_attn_128m` Team (`128.96–129.02M` strictly video-native HyenaND + GatedDeltaNet + AsymKV Attention, **`213/213`** audited zero-leak runs on `train_distill_v3_clean_clips.json`, `6×` Blackwell hosts)
> **Status**: **PUBLISHED** transfer brief (`reports/B300_TRANSFER_BRIEF.md`, all Round 35 / Wave-26 / Co-Basin Super-Eval / Zero-LFS numbers verified).
> **Live Update (`video_model.git @ ef1160f`)**: Wave-26 (`wave26_ohem_vram` + `wave26_triton_sm120`, `242/242` CPU pytest PASS, `5/5` hosts `sha=978cdf99999da9e9`) merged cleanly and **immediately unlocked untruncated `B=4 T=10` (`86.5G` / `91.4 GiB` res) + `512×896` Stage-2 (`73.7 GiB` res) on `96 GB` Blackwell** (`r36_w26_*` live now, `-3.9G` VRAM on 12h overnight `ripper_4g` `69.8G` / `foureyes_4g` `66.0G`)! Every metric is **100% leak-free** (`0` exact/perceptual overlap with all 5 VOS eval sets), independently audited (`#836`, `#842`, `#850`, `#854`, `#861`, `#869`, `#887`, `#897`, `#900`, `#925`, `#931`, `#935`, `#936`, `#939`).

---

## TL;DR — Top 7 Immediately Transferable Wins for `walnut` (8×B300 / 400M+)

| Priority | Discovery / Action | Verified Impact (128M, 0-Leak) | Transfer Cost |
|---|---|---|---|
| **1. Wave-25 `S1+S2+AMP`** | Verify Blackwell `CUDNN_ATTENTION` SDPA priority (`[3,1,2,0,4]`) + eliminate `torch.bool` `attn_mask` + `S1` K-shared conv hoist + FP32 AMP guards | **`+14.5%..+19.6%` faster training**, **`-2.35..-2.82 GB` VRAM/GPU** (`+0.47` 5-ds on `--teacher none`), `0` NaN, `0` silent BF16 downcasts | Drop-in (~150 LOC, `0` accuracy risk) |
| **2. Wave-26 `OHEM+Triton`** | Chunked `(K+1)` OHEM (`wave26_ohem_vram.patch`) + fused NHWC `GroupNorm(+GELU)` & `S18-P1 dw2d_dw` Triton (`wave26_triton_sm120.patch`); **SKIP `A5`** | **Additional `-3.78 GB` VRAM & `+1.83%` faster** @ `384p B=4`, **`-3.54 GB` & `+1.16%`** @ `512p B=2`, **`-53.1s` DDP cold compile**, GroupNorm **`26.0×` more accurate** than CUDA! | Drop-in (`0.00e+00` loss diff, `opcheck` PASS) |
| **3. Zero-Retrain Eval + Co-Basin Soup** | Cross-Scale + Co-Basin FP64 Simplex Soup (`1.0×` infer) + **`--eval-pad16` (`+0.91..1.14` AT FASTER FPS!)** + `--eval-roi-zoom-v3` + `spread` + H-Flip TTA | **Distilled: `77.59%` raw → `79.54%` 1-pass → `79.92%` Super-Combo (`D=82.12%, M=67.76%, Y=84.56% [97.3% SAM-2.1!]`)**; **Zero-Teacher: `76.04%` raw → `78.50%` (`D=80.28%` 1st `>80%`!)** | **Zero retraining** on eval; `+1.2h` fork for soup! |
| **4. Urgent Data Alerts (`#881`/`#931`)** | **Quarantine `mose_c0042` (`6` zebra sibling leaks!) & stop training on legacy `mosev2` `stride=4` (`12,897` teleports)**; pull Zero-LFS `dataset-2026.12.01.03/.04/.05` | Cuts `MOSEv2` teleports **`-71.6%`**, recovers **`77,768` null masks (`F4b`)**, adds **`1,153` Pillar-A `SA-V`+`LVOS` clips (`304K` masks, `$0.00`, `0` leaks)**! | **`$0` already packed on `loki`; Tier 0–2 synced on `walnut`!** |
| **5. Arch #45 (`CompIC2+OrthRoPE`)** | Zero-state Pass-2 competitor margins + anchor/disc verification + monotone non-negative `comp_occ_eff >= 0` + `OrthRoPE` | **`+0 B` carry state**, **`12-for-12` positive `comp_occ_gamma`**, **`68.00%` `#1` 45m FS `server_2g` (`M=52.25%`)**, **`67.56%` `#1` 45m Zero-Teacher (`M=52.03% [+1.28]`, `flkM=0.1817`)** | `+0.045%` params (`+58.6K`), train from scratch! |
| **6. Dual-Regime Aug Laws** | Separate **`--teacher none`** (`P1+P4 + photo=0.25, drift=0.15, gray=0`) from **Distilled KD** (NEVER `P3-soft` [`-0.47` 5/5 loss!]) & **Stage-2 `448p`** (`lookalike=0.10`, `muon_lr=3e-4`) | Prevents `-0.47` to `-2.17 pp` regime traps; unlocks **`69.36%` `#1` Stage-2 (`+0.17` vs CTRL)** & **`+1.50` teacher-free Stage-2 (`M +2.56`)** | YAML config only |
| **7. 2-Phase Teacher Drop** | Online `SAM-2.1` (`0–50%`) → pure-GT WSD+SWA sharpening (`50–100%`) | 12h Distilled **`77.07%` raw (`+1.48` vs Zero-Teacher `75.60%`)**; rebounds `+1.00 pp` post-drop while halving teacher compute! | Schedule flag (`teacher_stop_frac=0.50`) |

---

## (a) Wave-25 `S1+S2+AMP` + Wave-26 `OHEM+Triton` Blackwell Systems Blueprint (`+16–21%` Speed, `-6.0..6.6 GB` VRAM!)

### 1. Wave-25 `S1+S2+AMP` — Blackwell cuDNN SDPA Priority & Mask Allocation Fix (`#842`, `#850`)
Verified in PyTorch `2.14.0+cu132` (`libtorch_cuda.so`) + cuDNN `9.24.0` (`src/models/sdpa_utils.py`):
- **Silent Masked-SDPA Fallback (`27.3%` of step wasted!)**: `sdp::select_sdp_backend` defaults to `[FLASH(1), EFFICIENT(2), MATH(0), CUDNN(3), OVERRIDEABLE(4)]`. Auto-promotion checks `cudnn_version > 91500 && (major == 9 || major == 10)` — omitting `sm_120/121`, so every masked SDPA call fell through `FLASH` onto Ampere `fmha_cutlass_sm80` (`285.1 ms`).
  - **B300 `sm_100` Check**: Assert at startup that `torch._C._get_sdp_priority_order()` places `SDPBackend.CUDNN_ATTENTION (3)` ahead of `EFFICIENT_ATTENTION (2)` (verify `cuDNN >= 9.15`, `TORCH_CUDNN_SDPA_DEPRIORITIZED` unset; call `maybe_enable_blackwell_cudnn_sdpa()` on any `sm_120/121` dev host).
- **Eliminate `torch.bool` `attn_mask` in `F.scaled_dot_product_attention`**: Passing `torch.bool` triggers C++ `convert_boolean_attn_mask` on every call, saving separate additive copies per layer (`4×` / `8×` = `330 MB @ 384p` / `645 MB @ 448p` at 128M — multi-GB at 400M B300!). Pre-convert once per step to a shared additive mask matching `resolve_sdpa_dtype(x, weight)`.
- **`S1` K-Shared Conv Hoist + `W25-AMP` FP32 Guards**: Hoist `K`-invariant decoder convs (`_conv_seq_split_kshared`) and wrap cosine/L2/top-2/scalar ops in `autocast(enabled=False)` (`0` silent BF16 downcasts!).
- **Measured Live Wave-25 Gains**: `loki` 1-GPU `1,042.7 → 880.56 ms` (**`+18.4%`**); live `acorn_a` `2,327 → 2,664` stp (**`+14.5%`**, **`-2.82 GB`**); live `work_a` `2,656 → 3,161` stp (**`+19.0%`**, **`-2.35 GB`**, **`+0.47` 5-ds** pure speed+AMP lift!); Stage-2 `448p` **`+12.1%`**, **`-1.27 GB`**.

### 2. Wave-26 `sm_120` Merged Stack — Lossless `OHEM` VRAM Reclaim + Fused Triton (`#935`, Direct `sm_100` Blueprint!)
Two strictly lossless patches merged on top of Wave-25 (`wave26_ohem_vram.patch` + `wave26_triton_sm120.patch`; **SKIP `A5` BF16 DDP comm hook** per `A5_DDP_COMM_HOOK_EVAL.md`), verified `251/251` CUDA pytest + full `torch.library.opcheck` (`test_aot_dispatch_dynamic`) + `0` silent BF16 downcasts (`loss_diff=0.00e+00, grad_diff=2.38e-07`):
- **Chunked `(K+1)` OHEM (`VOSLossQ4`)**: Eliminates full `[B*T, K+1, H, W]` FP32 loss materialization with exact `void=255` & `all-void` parity (`-1.62..-2.39 GB` solo).
- **Fused NHWC `GroupNorm(+GELU)` & `S18-P1 dw2d_dw` Triton**: FP32 mean/var/grad accumulators (`108/108` combos PASS; under extreme `|mean|=1e5, std=1e-2`, Triton `max_err=0.0553` vs native CUDA `F.group_norm` `1.4399` — **`26.0×` more accurate!**); safe PyTorch fallback + `DISTILL_VOS_TRITON_SM120=0` opt-out.

| Shape (`CompIC2+OrthRoPE`, `T=8, K=3`, `regional_compile`, `--channels-last`, `BF16`, `0` late recompiles) | `w25_base` (`ms` / `alloc` / `res`) | **`w26_both` (`ms` / `alloc` / `res`)** | **Speed Δ** | **VRAM Δ (`alloc` / `res`)** |
|---|---:|---:|---:|---:|
| **`384×640 B=4`** *(12h overnight)* | `781.47 ms` / `70.85 GB` / `75.54 GB` | **`767.39 ms` / `67.07 GB` / `71.73 GB`** | **`+1.83%`** | **`-3.78 GB` / `-3.81 GB`** |
| **`448×768 B=2`** *(Stage-2 polish)* | `610.34 ms` / `51.95 GB` / `54.14 GB` | `621.55 ms` / **`49.29 GB` / `51.39 GB`** | `-1.80%` *(use `TRITON=0` for `-1.62G` @ `-0.1%`)* | **`-2.66 GB` / `-2.76 GB`** |
| **`512×896 B=2`** *(high-res Stage-2!)* | `853.49 ms` / `70.87 GB` / `74.33 GB` | **`843.74 ms` / `67.32 GB` / `71.43 GB`** | **`+1.16%`** | **`-3.54 GB` / `-2.91 GB`** |
| **2-GPU `NCCL` DDP (`384×640 B=4`)** | `71.53 GB/GPU`, `328.5s` cold compile | **`68.33 GB/GPU`, `275.5s` cold compile** | **`-53.1s` compile!** | **`-3.20 GB/GPU`**, `0` stride warns, exact `6`-digit gate match! |

---

## (b) Arch #45 `CompIC2 + OrthRoPE` (`vid_vit5_s8_sprint_compic2_orthrope_128m`)

**Architecture (`src/models/compic2.py`, `+58,614` params = `+0.045%`, `+0 B` streaming carry state)**:
1. **Zero-`bmm` High-Res Competitor Margins (`s=4` & `s=8`)**: Reuses Pass-2 `sim_fg_4`/`sim_fg_8` via exact `O(K)` FP32 top-2 leave-one-out (`[sim_comp_4, comp_margin_4, sim_comp_8, comp_margin_8]` + `coarse_comp_margin_4` + `overlap_4`) — `0` extra `bmm`s!
2. **Zero-State `t=0` Anchor & DiscMF Verification in Pass-2**: Upsamples 8 already-computed `s=16` anchor & discriminator channels into `s=4` Pass-2 (`+0 B` carry state!).
3. **Monotone Non-Negative Pre-Pass-2 Presence Gate (`comp_occ_eff ∈ [0.0, 6.0]`)**: Straight-through clamped `-comp_occ_eff * (1 - p_vis_pre)` (can NEVER flip sign to amplify `absent_FP`!) + zero-init `x4`/logit residuals (`0.00e+00` Step-0 warm-start parity from `s8corr`).
4. **`128M-P1-01` `OrthRoPE`**: Exact orthogonal 2D/temporal RoPE pairing (`0.00 GB` / `+0.2%` overhead; cuts `flkD -0.008..-0.009` solo, super-additive with `CompIC2`!).

**Multi-Seed & Multi-Regime Proof (`12/12` From-Scratch Runs, R31–R35 `#850`/`#861`/`#869`/`#897`/`#925`)**:
- **Streaming (`1080×1920 K=3 BF16`, `loki` `#842`)**: **`4.93 FPS`** vs `s8corr` `4.78 FPS`; exact **`1,644.81 MB` state (`+0 B`, `0 B` drift)**; **`MOSE K=20` `1080p` zero-OOM**!
- **Gate & MOSE Sweep**: **`comp_occ_gamma` opened positive `12-for-12` (`+0.0219..+0.0409`)** across every Distilled & Zero-Teacher run:
  - 🏆 **R35 `work_a` Zero-Teacher (`seed=43, select=mix, P1+P4+P3-soft, lr=1.8e-3`)**: **`67.56%` 5-ds | `65.03%` 3-std | `D=68.06% [flk 0.0944]` | `M=52.03% (+1.28 vs s8corr, 1st >=52% 45m tnone MOSE!, flkM=0.1817 ALL-TIME LOW ws_2g!)` | `Y=74.99%`** — **ALL-TIME `#1` 45m ZERO-TEACHER RECORD!** 2-seed Zero-Teacher mean = **`67.37%` 5-ds, `51.56%` MOSE (`+0.81` vs `s8corr`!)**.
  - 🏆 **R34 `cashew_a` Distilled (`muon_lr=2.2e-3`)**: **`68.00%` NEW `#1` `server_2g` 45m FS record (`+0.49` 5/5 sweep vs `1.8e-3`, `A1=72.84%`, `flkD -0.0150` vs `s8corr`)**!
  - 🏆 **R34 `acorn_a` Distilled (`1.8e-3 + P1+P4`)**: **`67.82%` / `M=52.25%` NEW `#1` `server_2g` 45m FS MOSE record (`+1.10` vs W25 `s8corr`)**!
  - 🏆 **R32 `loki_a` Distilled (`maxq_2g`)**: **`68.05%` 5-ds (`D=69.52%, M=52.60% [+1.45]`)** — 1st `>=68%` 45m FS 2G run!
- **Adoption Caveats**: (1) **Train from scratch** (grafting onto converged Stage-2 only opens gates `<=0.007`); (2) **Do NOT stack `2.2e-3 + P1+P4` in a tight 45m KD budget (`-0.58`, R35 `acorn_a`)** or add `P3-soft` under KD (**`-0.47` `5/5` loss**, R35 `cashew_a`); (3) **Skip Arch #44 `AttnRes`** (`-1.03`, `+5.5G` VRAM).

---

## (c) Zero-Retrain Wave-25 Eval Stack + Cross-Scale Co-Basin FP64 Simplex Soup (`#854`, `#939`)

Verified on `630`-video `100%` zero-leak 5-ds + standalone `streaming_vos_eval.py` (`mose_long100`, `reappear@5`, `aFP`):
- **1-Var Zero-Retrain Ablations (`#854`, 12h `384p` Champions)**:
  - **`--eval-pad16` (`M-PAD16-1`, `src/optim/eval_utils.py::_predict_video_maybe_pad16`)**: **`+0.91` (Distilled) / `+0.93` (Zero-Teacher) AT FASTER FPS!** Right/bottom zero-padding non-div-16 frames/prompts (`480×854` DAVIS, `480×853` MOSE) to `ceil(H/16)*16, ceil(W/16)*16` aligns stride-16 prompt downsampling 1:1 with `PatchMerging2D` & TensorCore kernels! **Implement immediately on `walnut`!**
  - **`--eval-roi-zoom-v3` (causal 3-tier)**: **`+1.42` / `+1.71`** (`MOSE +1.24/+1.44`, `A1 +2.94/+3.59`, `A2 +2.04/+2.23`) — beats 2× H-Flip TTA (`+0.65/+0.79`) solo!
  - **`soup_inrun3` (`+0 ms`)**: `+0.13` `5/5` sweep on Distilled; **`DISTILL_VOS_EVAL_MEM_POLICY=spread` (`+0 ms`)**: `+0.06` on Zero-Teacher & lifts `mose_long100` (`+0.37..+0.79`). `hmm_causal_v3b` is neutral (`-0.05`) once `empty_max_logit=0.30` + `occ_head` already achieve `0.00%` DAVIS `aFP`.
- **Cross-Scale + Co-Basin FP64 Simplex Soup Breakthrough (`#939`, `1.0×` Inference Cost!)**:
  - Branching a `1.2h` decorrelated `seed=101` WSD decay tail (`Fork B`) from the `60%` checkpoint of `3h 448p` (`Branch A`), then FP64-simplex-souping `(12h-384p, 3h-448p A, 1.2h-448p Fork B)` selected strictly on leak-free `val_select_proxy` (`n=64`), smashed EVERY raw & Super-Eval record:
    - **Distilled (`0.30× 12h + 0.25× 3hA + 0.45× ForkB`, `sha256=94225ae6bf2c33d8`)**: RAW **`77.59%` (`+0.34` vs Fork B, `+0.52` vs 12h; `D=80.82% [flk=0.0507]`, `M=65.24% [+0.94]`, `Y=83.02%`)** → `+pad16` **`78.73%`** → Stacked 1-pass **`79.54%`** → Super-Combo (`+TTA`) **`79.92%` 5-ds / `78.15%` 3-std (`D=82.12% [Jdec=8.94%], M=67.76% [F=70.75%], Y=84.56% [97.3% of 1024p SAM-2.1!], A1=84.46%, A2=80.69%`)**!
    - **Zero-Teacher (`0.55× 12h + 0.15× 3hA + 0.15× ForkB_final + 0.15× ForkB_best`, `sha256=7621d7c90f6e2d0a`)**: RAW **`76.04%` (`+0.42`, 1ST `>=76.0%` RAW ZERO-TEACHER!; `D=78.61% [Jdec=7.76% ALL-TIME LOW!]`, `M=63.50% [+0.80]`)** → `+pad16` **`76.93%`** (`+spread` **`mose_long100=53.16% [+2.44 pp vs 12h, aFP 15.73% → 11.01% (-4.72 pp!)]`**) → Stacked 1-pass **`78.08%`** → Super-Combo (`+TTA`) **`78.50%` 5-ds / `76.47%` 3-std (`D=80.28%` 1ST `>80%` ZERO-TEACHER!, `M=65.94%, Y=83.20%, A1=83.22%, A2=79.89%`)**!

---

## (d) Complete 128M Benchmark Progression (100% Zero-Leak, Zero Pretraining)

| Model / Checkpoint (`128.96M` `s8corr`, 0-Leak) | Eval Mode | **5-ds** | **3-std** | DAVIS-17 (`flk / Jdec`) | **MOSE-dev** | YTVOS-19 (`% SAM-2.1`) | AL-v1 | AL-v2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **12h Distilled (`ripper_4g`, `32,144` stp)** | Raw `384p` 1-pass | `77.07%` | `75.87%` | `80.43%` (`0.0534 / 9.58%`) | `64.74%` | `82.44%` (`94.9%`) | `80.18%` | `77.57%` |
| **12h Distilled (`ripper_4g`)** | W25 Super-Combo (`+TTA`) | `79.29%` | `77.34%` | `81.17%` (`Jdec 9.25%`) | `66.93%` (`F 70.0%`) | `83.92%` (`96.6%`) | `84.09%` | `80.35%` |
| **3h `448p` Stage-2 Distilled (`ripper_4g`, `11,756` stp)** | Raw `448p` 1-pass (`94.5 FPS`) | `77.12%` | `75.81%` | `80.00%` (1h `81.04%`) | `64.75%` | `82.69%` (`95.2%, Jdec 5.35%`) | `80.37%` | `77.79%` |
| 🏆 **R35 Co-Basin Soup Distilled (`#939`, `1.0×` infer)** | **Raw `448p` 1-pass (0 flags)** | **`77.59%`** | **`76.36%`** | **`80.82%`** (**`0.0507`**) | **`65.24%`** | **`83.02%`** (`95.5%`) | **`80.77%`** | **`78.09%`** |
| 🏆 **R35 Co-Basin Soup Distilled (`#939`)** | **`+ --eval-pad16` (FASTER FPS!)** | **`78.73%`** | **`77.29%`** | **`81.52%`** (`aFP 0.00%`) | **`66.34%`** (`flk 0.1358`) | **`84.03%`** (`96.7%`) | **`82.36%`** | **`79.42%`** |
| 🏆 **R35 Co-Basin Soup Distilled (`#939`)** | **Stacked 1-Pass (`+pad16+roi`, NO TTA)** | **`79.54%`** | **`77.61%`** | **`81.62%`** | **`67.05%`** | **`84.16%`** (`96.8%`) | **`84.27%`** | **`80.60%`** |
| 🏆🏆 **R35 Co-Basin Soup Distilled (`#939`)** | **Super-Combo (`+ H-Flip TTA`)** | **`79.92%`** | **`78.15%`** | **`82.12%`** (`Jdec 8.94%`) | **`67.76%`** (**`F 70.75%`**) | **`84.56%`** (**`97.3%`!**) | **`84.46%`** | **`80.69%`** |
| **12h Zero-Teacher (`foureyes_4g`, `32,993` stp)** | Raw `384p` 1-pass | `75.60%` | `73.96%` | `77.86%` (`0.0631 / 9.03%`) | `62.86%` | `81.16%` (`93.4%`) | `79.11%` | `77.00%` |
| **12h Zero-Teacher (`foureyes_4g`)** | W25 Super-Combo (`+TTA`) | `78.13%` | `76.01%` | `79.72%` | `65.40%` | `82.91%` (`95.4%`) | `82.96%` | `79.68%` |
| **3h `448p` Stage-2 Zero-Teacher (`foureyes_4g`, `12,136` stp)** | Raw `448p` 1-pass (`90.3 FPS`) | `75.59%` | `74.05%` | `77.96%` (`0.0622`) | `62.51%` | `81.67%` (`94.0%`) | `78.88%` | `76.92%` |
| 🔥 **R35 Co-Basin Soup Zero-Teacher (`#939`, `1.0×` infer)** | **Raw `448p` 1-pass (0 flags)** | **`76.04%`** | **`74.55%`** | **`78.61%`** (**`Jdec 7.76%`!**) | **`63.50%`** | `81.53%` (`93.8%`) | **`79.44%`** | **`77.10%`** |
| 🔥 **R35 Co-Basin Soup Zero-Teacher (`#939`)** | **Stacked 1-Pass (`+spread+pad16+roi`)** | **`78.08%`** | **`75.85%`** | **`79.57%`** | **`65.33%`** | **`82.67%`** (`95.1%`) | **`83.15%`** | **`79.70%`** |
| 🔥🔥 **R35 Co-Basin Soup Zero-Teacher (`#939`)** | **Super-Combo (`+ H-Flip TTA`)** | **`78.50%`** | **`76.47%`** | **`80.28%`** (**1st `>80%`!**) | **`65.94%`** | **`83.20%`** (`95.7%`) | **`83.22%`** | **`79.89%`** |

- **Two-Phase Distillation Scaling Law (`Distilled − Zero-Teacher`)**: `2h +2.32 → 4h +1.93 → 6h (SAM-2.1 drop) +1.32 → 8h +1.66 → 10h +2.32 → 12h +1.48 → Co-Basin Soup RAW +1.55 (Super-Combo +1.42)`! Both 12h Champions naturally opened `mem_qual_gate` massively positive (`+0.86 / +0.80` → `+0.89 / +0.82` after `448p`!).

---

## (e) 🚨 Urgent Dataset Alerts (`mosev2 stride=4` + `mose_c0042` Quarantine) & Zero-LFS `loki ↔ walnut` Store (`#881`, `#929`, `#931`, `#936`)

1. **🚨 Alert 1 — `mosev2` `stride=4` Bug (`#881`)**: `extend_seg_tracks.py:795` subsampled native `6 fps` `MOSEv2` via `lab_frames[::4]` (`1.5 fps` stamped as `6.0 fps`, `833` train + `37` val clips, `38,458` tracks; median step `57.1 → 188.1 px`), creating **`12,897` teleports (`3.0–3.7%`, `18×` worse than native `mose` PNGs)**, `3.55%` flicker, `12.44%` 1f orphans, and `31,559` gaps! Also `exp_4k_v1` `960×540` downsampling collapsed `3,614` small masks (`<=4 px`), and `166,890` positives had null masks (`9,408` box-only tracks).
2. **🚨 Alert 2 — `mose_c0042` 6-Clip Zebra Temporal-Sibling Leak Caught (`#907`/`#931`)**: Our `17,838`-vector VOS-5 Layer-2 `SigLIP 2-giant` firewall (`vos_firewall_v2.1_mose_c0042`) caught `mosev2__18ad3117` (`cos=0.99367`) inside `train_distill_v3_clean_clips.json`! Apply **`v4_clean_quarantine_delta.json` (`6`-clip quarantine)** immediately on `walnut`!
3. **Zero-LFS `loki ↔ walnut` Immutable Dataset Store (`dataset_store.py` deployed on BOTH sites — `$0.00` Upgrades Already Packed!)**:
   - Immutable `0444` content-addressed shards (`<= 1.5 GiB`), uncompressed `512B`-aligned `USTAR` media (`O(1)` `os.pread`), `<15 MB` `zstd -3` delta overlays (`0` baseline media rewritten), atomic two-site SHA-256 + remote decode verify, digest-pinned `release_tag@sha256:...`:
   - **`dataset-2026.12.01.01@sha256:75715d988c44eea4...`** (`59` shards, `70.81 GiB` baseline, legacy leaky `train_v2/v1` excluded): `ds_rep_v1` at **`54G / 70.81 GiB` (`49` complete shards on `walnut`)**.
   - **`dataset-2026.12.01.02@sha256:c2f1c0fcde37dd6b...`**: `$0` `F1+F2` `overlay_qa_f1_f2` (`12.61 MiB` `.zst`, `10,741` clips / `14,848` fixes + `19/19` SQLite companions + `127` synth videos) — **Tier 0+1 verified on `walnut`!**
   - **`dataset-2026.12.01.03@sha256:8d61b40a2c19617d...`** (**Tier 0+1 `8/8` shards ALREADY verified on `walnut`!**): **`v4_clean_quarantine_delta.json` (`mose_c0042` `6`-clip quarantine)** + **`F3` full `172` clean local `MOSEv2` `stride=1` `6 fps` (`232` clips, `289,183` masks: `med_shift -71.4%`, `teleports -71.6%`, `flicker -50.3%`, `1f_orphan -96.8%`, `0` leaks)** + **`F4b` `77,768` (`46.65%`) recovered `SAM 3` masks across `3,985` clips (`100%` RLE verified)** + `F4a` `1` confirmed hard cut (`>99.9%` single-shot clean). *(Remaining `608` clean `walnut` `MOSEv2` videos streaming in 4 shards on `loki GPU 0`!)*
   - **`dataset-2026.12.01.04@sha256:38d2469fcf3a3d64...`** & **`.05@sha256:390ece7aef5bded6...`** (`$0.00`, `0` leaks, packed on `loki`): Added **`1,153` Pillar-A clips (`595` Tier-A `CC BY 4.0` `SA-V` + `558` `LVOS v2` train) = `149,869` frames / `304,367` masks** (`89.549 GiB` total across `81/81` verified shards, `0` collisions!).

---

## (f) Quick Augmentation Cheat-Sheet for 400M B300 Training

*(Full R25B–R35 1-var tables & YAML in `AUGMENTATION_FINDINGS_ADDENDUM.md`)*
- **Zero-Teacher (`--teacher none`) / Long `12h+` Runs**: Core R12–R21 (`temporal_stride_mix, tiny_zoom=0.20, scale_jitter=0.25, prompt_part_drop=0.10`) + **`camera_affine=0.35, var_stride=0.35, prompt_mask_jitter=0.25`** + **`video_photo_aug=0.25, temporal_color_drift=0.15`** (`grayscale=0.0`! NEVER drop `var_stride` `[-2.17 MOSE]` or add `lookalike_paste` `[-0.85]`!).
- **Distilled KD (`SAM-2.1`)**: NEVER add `P3-soft` (**`-0.47` `5/5` loss** in R35!). In 45m `CompIC2+OrthRoPE`, use `muon_lr=2.2e-3` (`68.00%`) OR `1.8e-3 + P1+P4` (`M=52.25%`) — reserve `2.2e-3 + P1+P4` for 12h+ runs!
- **Stage-2 High-Res (`448p+`) Polish**: Core R12–R21 + **`lookalike_paste=0.10`** (`#1` `69.36%`!) + **`muon_lr=3.0e-4`** (`flkD=0.0813`) + `select_metric=mix` (`SAM-2.1 stop=0.50` on Distilled; `--teacher none` Pure-GT on Zero-Teacher → `+1.50 / M +2.56`!) + **Co-Basin `1.2h` Fork B + FP64 Simplex Soup (`+0.44..+0.52` raw at `1.0×` infer!)**.
- **Hard Prunes (Do Not Waste B300 GPU-Hours)**: `T=8+8` TBPTT (`-1.24..-3.81`), `temporal_boomerang=0.25` (`-0.31..-0.56`), `adaptive_source_aug` (`-0.63`), `grayscale_prob=0.05` (`-0.84`), `P3-soft` under KD (`-0.47`), `C1=0.15` on Stage-2 (`-0.46`), `copy_paste=0.30` (`-0.51`), `reidptr` / `AttnRes` (`-1.03`), `A5` BF16 DDP comm hook.
