# Pro6k (`hyena_attn_128m`) → `walnut` (400M B300) Transfer Spec: Augmentations, Precision & Streaming Metrics

> [!IMPORTANT]
> **100% From-Scratch & Attribution Policy**:
> - `walnut` runs strictly **100% from-scratch** (NO SAM 2 / 2.1, NO DINOv2 / v3, NO SigLIP weights or teachers; NO banned datasets).
> - All Pro6k numbers below are **measured on 128M (`vid_vit5_s8_sprint_s8corr_128m`, `384×640 T=8 K=3`, 2× RTX PRO 6000, 45m, 0-leak `v3_clean`)** from `.cache/video_model_repo` commits `078bac8` (Wave-22 / Round-22) and `36cbe67` (Wave-23 peer export). **Group A/B (`AUGMENTATION_FINDINGS.md`) used Pro6k's teacher-assisted training**, while **Group C (`r22_pilot_teacher_none_s8corr_2g`)** ran `--teacher none` (pure from-scratch). Wave-23 **Moving Occluder Sweep** (`36cbe67`) is CPU-audited (`69/69` pytest, `1,080` real clips) with **zero GPU training runs yet** on either Pro6k or `walnut`.
> - **Every transfer item below is UNMEASURED at 400M from-scratch on `walnut`** and MUST pass a clean 1-variable `walnut` ablation before adoption.
> - **Scope boundary**: Full line-by-line `src/second_opt/vos/` `autocast(bf16)` `bmm`/`matmul` auditing is owned by `@carbon-bug-check` (`docs/autocast_bf16_bmm_audit.md`). Section 1.2 summarizes Pro6k's precision fixes (`D1–D4`, `W22-STAB-1`, `M-QUAL-1`) and flags one live `M-QUAL-1` formula delta in `hier_rec_mem_triton.py:2416`.

---

## 1. Audited Pro6k (`078bac8` + `36cbe67`) Takeaways & Transfer Matrix

### 1.1 Augmentation Verdicts (`hyena_attn_128m/reports/AUGMENTATION_FINDINGS.md`)

All 5 Group A runs shared identical `maxq_2g` (`45m`), `seed=42`, `128.96M` `s8corr`, `384×640 T=8 K=3`, 0-leak `train_distill_v3_clean_clips.json`, and R21 core baseline (`temporal_stride_mix`, `tiny_zoom=0.20`, `scale_jitter=0.25`, `prompt_part_drop=0.10`, `empty_max_logit=0.30`).

| Pro6k Item (Commit) | Setting | Pro6k 128M Measured Delta (vs `66.72%` 5-ds CTRL) | Live `walnut` Status (`gen10b_full.json`) | `walnut` Transfer Action |
|---|---|---|---|---|
| **P1: Camera-Trajectory Affine** (`078bac8`) | `--camera-affine-prob 0.35` + **antialiased pre-resize** (`>1.15×` downscale) | **`+0.14`** 5-ds, **`+0.19`** 3-std (`D +0.35`, `M +0.34`, `flk_D -0.0060`, `flk_M -0.0027`, same-host `foureyes`) | **ABSENT**: `affine_prob=0.75` is clip-constant; `b1_longstride` (`0.25`) is jagged per-frame jumps; `_sample_rgb_bilinear_dev` has **no downscale AA** | **1-var test** smooth camera trajectory (`§3.1`) AND inline 2×2 AA downscale prefilter (`§3.1`) |
| **P2: Cross-Video Copy-Paste** (`078bac8`) | `--copy-paste-prob 0.30` | **`-0.51`** 5-ds, **`-0.44`** 3-std (`D -0.00`, **`M -1.10`**, `A2 -0.81`, `flk_M +0.0121`) despite `+78` steps → **PRUNED** | **ACTIVE at `0.35`** (`copy_paste_prob=0.35` in `gen10b_full.json`, separate from `b1_dist_paste_prob=0.55` & `K=3` `b1_mo_paste_prob=0.45`) | **Immediate 0-code 1-var test**: `copy_paste_prob: 0.35 → 0.0` (keep `b1_dist_paste` & `b1_mo_paste` intact, `§3.2`) |
| **P3: Video Photo/Gray/Degrade** (`078bac8`) | `--video-photo-aug-prob 0.50` | **`-0.20`** 5-ds (`D -1.06`, `Y +0.25`) → **PRUNED @ 45m** | Already **OFF** (`frame_photo_drift_prob=0.0`, `frame_blur_prob=0.0`) | **Keep OFF** for 600s runs (defer soft `0.15` to multi-hour runs only) |
| **P4: VarStride + PromptJitter** (`078bac8`) | `--var-stride-prob 0.35 --prompt-mask-jitter-prob 0.25` | **`+0.18`** 5-ds, **`+0.21`** 3-std (`D +0.60`, `M +0.08`, `A1 +0.28`, `flk_D -0.0071`) → **ADOPTED** | `prompt_jitter_prob=0.25` (`rad=3`) already **ON**; `temporal_stride_prob=0.0` (`monotonic` wired in `vos_aug_triton.py:529`) is **OFF** | **Immediate 0-code 1-var test**: `temporal_stride_prob: 0.0 → 0.30` (`--temporal-stride-mode monotonic`, `§3.3`) |
| **Wave-23 C1: Moving Occluder Sweep** (`36cbe67`) | `--occluder-sweep-prob 0.25` | **UNMEASURED on GPU** (CPU-verified `69/69` pytest, `1,080` real clips; fixes cross-video domain shift of P2 & R15 `-1.97` DAVIS) | **ABSENT**: `occ_aug_v2` (`0.20`) + `b1_occ` (`0.65`) use cross-clip M1, pan/swap M2, or static M3 box | **Fuse into `vos_aug_triton.py` (`§2`, `~0.00 ms`)** and run clean 1-var tests (`§3.3`) |
| **`--teacher none` Pilot** (`078bac8`) | Pure scratch (`work_a`, `45m 2G`) | `66.19%` 5-ds @ `7.86 c/s` (`+35%` faster vs distilled `maxq_2g`, `0` NaN, `0` recompiles) | `walnut` is already 100% from-scratch | Confirms stability stack (`D1–D4 + M-QUAL-1`) works cleanly without any teacher |

### 1.2 Precision & Stability Takeaways (`D1–D4`, `W22-STAB-1`, `M-QUAL-1`)

In Round 22 (`078bac8`), combining `D1–D4 + W22-STAB-1 + M-QUAL-1` on 0-leak `v3_clean` lifted Pro6k `acorn_a` (`server_2g` 45m) by `+0.95 pp` 5-ds (`67.95%`, `D=69.31%`, `M=51.95%` 0-leak) with `0` NaN across `156/156` runs:

1. **`D1–D4 + W22-STAB-1` FP32 Autocast Guards** *(cross-reference `@carbon-bug-check`'s `docs/autocast_bf16_bmm_audit.md` for `walnut`'s exact line audit)*:
   - **`D1`**: Wrap cosine-similarity `bmm` before `* logit_scale` in `torch.amp.autocast("cuda", enabled=False)` (`temporal_mem_attn.py:1341,1380,1958`) — otherwise `bf16` autocast silently rounds `bmm` inputs/outputs before scaling.
   - **`D2`**: Keep GDN2-WY summaries and WY recurrence strictly FP32 (`st_blocks.py:1811,1912`).
   - **`D3`**: Keep recurrent matrix state `S [B, H, D, D]` permanently FP32 (`st_blocks.py:1577,1759,1950`, `+0.2 MB/block`).
   - **`D4`**: Use FP32 two-pass centered weighted mean/variance instead of `E[z^2] - mu^2` to prevent `bf16` catastrophic cancellation (`temporal_mem_attn.py:2401,2665`).
   - **`W22-STAB-1`**: Guard fast-weight discriminator (`DiscMF` Huber/ETTT imprinting/scoring) and salience-pooling `bmm`/`matmul` inside `autocast(enabled=False)` (`temporal_mem_attn.py:2557,2677,2713,3499,3541`).
2. **HIGH-VALUE LIVE GAP — `M-QUAL-1` Pure Monotone Attenuation (`hier_rec_mem_triton.py:2416`)**:
   - Live [hier_rec_mem_triton.py](file:///home/catid/second/src/second_opt/vos/hier_rec_mem_triton.py#L2408-L2419) already includes Wave-19's leaky straight-through non-negative gate `gate_s` (`#970/#971`), **but line 2416 still uses the old symmetric formula**:
     ```python
     # CURRENT walnut live (hier_rec_mem_triton.py:2416) — amplifies high-q frames up to 1.5x!
     write_scale = (1.0 + gate_s * (q_score - 0.5)).clamp(0.1, 1.5)
     ```
   - Pro6k Wave-22 **`M-QUAL-1`** (`hyena_attn_128m/src/models/temporal_mem_attn.py:5621-5623`) replaced this with **pure monotone attenuation**:
     ```python
     # Pro6k M-QUAL-1 — never amplifies noisy predictions above 1.0x clean GT prompt writes!
     write_scale = (1.0 - gate_s * (1.0 - q_score)).clamp_min(0.2)
     ```
   - **Why it matters**: (a) Predicted frames NEVER amplify above `1.0×` clean `t=0` GT memory norms; (b) omitting `.clamp_max(1.0)` preserves a non-zero subgradient `-(1 - q_score)` at `gate_s == 0` while keeping exact `write_scale == 1.0` Step-0 warm-start identity; (c) broke Pro6k's `17/18` negative-gate absorbing trap (`7/8` R22 runs climbed back toward/above `0`, including first-ever positive `mem_qual_gate = +0.00853`). **Action**: 1-line 1-var test (`R7` in `§3.3`) on `g10b_7` / Gen 11 `MemQualityHead` presets.

---

## 2. Implementation-Ready Triton Fusion Spec: Moving Occluder Sweep Inside `vos_aug_triton.py`

### 2.1 Algorithm & Invariants Ported from Pro6k (`vos_dataset.py:2058-2294`)

Synthesizes a **same-clip** non-target textured bar/ribbon sweeping at constant velocity across an active frame-0 target over frames `t ∈ [t_s, t_e]` (`1 <= t_s < t_e <= T - 2`):

- **Zero cross-video domain shift**: Texture comes strictly from same-clip non-target pixels (mirror-tiled seamlessly + subtle tone offset `gain ∈ [0.84, 1.16]`, `bias ∈ [-12/255, +12/255]`), avoiding the focus/lighting cutout boundary artifacts that caused P2 (`-1.10` MOSE) and R15 static cross-video occlusion (`-1.97` DAVIS).
- **Rigid surface optical flow**: The ribbon's surface texture translates rigidly by `(shift_x, shift_y) = (bcx_t - bcx_{t_s}, bcy_t - bcy_{t_s})`, giving `LocalCorr` / `S8Win2` physically consistent foreground-occluder motion.
- **Hard invariants**:
  1. `occluder_sweep_prob == 0.0` ⇒ **0** perturbations to existing RNG draws (exact bit-for-bit parity).
  2. Frame `t = 0` RGB and masks are **100% untouched**.
  3. `ignore` (`255`-void) pixels are **100% preserved** (neither RGB nor `ign_out` modified where `ign_bit != 0`).
  4. **Guaranteed post-sweep reappearance**: Target slot `k_sw` has `>= 1` visible frame strictly after `t_e` (`max_{t > t_e} area >= 12` out-px equiv) AND `max_{t ∈ [t_s, t_e]} area >= 16`.
  5. **Long-clip chunk-boundary bias (`T >= 12`)**: Window length `L ∈ [2, min(4, T-2)]` for `T < 12`, `L ∈ [3, min(6, T-3)]` for `T >= 12`, with `55%` priority for sweeps straddling `T // 2` (`t_s < T // 2 <= t_e`) to train cross-chunk re-acquisition on `T=16` clips.
  6. **Multi-object (`K=1..3`) fidelity**: Clears `m_bits` across ALL object slots `k ∈ 0..K-1` under the sweeping bar, clears `dist_bit` under the bar, and automatically updates `pix_cnt` → `present_out` / `obj_valid_out`.

### 2.2 Zero-Allocation Fusion into [vos_aug_triton.py](file:///home/catid/second/src/second_opt/vos/vos_aug_triton.py) (`~0.00 ms` Overhead, `0` Spills, `0 B` SMEM, `0` D2H Syncs)

Because `vos_aug_triton.py` already splits Stage 1 into a clean-frame fast path (`_vos_aug_base_warp_kernel`, `~80–95%` of frames) and a dedicated overlay/box kernel (`_vos_aug_overlay_warp_kernel`, `0` spills, `0 B` SMEM) backed by a 16-float `occ_box [B, T, 16]` buffer AND already ships analytical mirror-tiling (`_reflect_coord_dev`, [L1491](file:///home/catid/second/src/second_opt/vos/vos_aug_triton.py#L1491-L1497)), Moving Occluder Sweep fuses with **ZERO extra kernels, ZERO extra buffers, and ZERO extra pointer arguments**.

#### Step A — Constants, `probs_32`, and Isolated RNG Slots ([L46-L166](file:///home/catid/second/src/second_opt/vos/vos_aug_triton.py#L46-L166), [data.py:L1141-L1165](file:///home/catid/second/src/second_opt/vos/data.py#L1141-L1165))
1. **Flags (`int32 flags[B, T]`, bits `0..7` used; bits `8..30` free)**:
   ```python
   FLAG_OCC_SWEEP        = 1 << 8   # Active moving occluder sweep on (b, t)
   FLAG_OCC_SWEEP_TEX_T0 = 1 << 9   # 1 => sample same-clip texture from t=0; 0 => from current t
   FLAG_OCC_SWEEP_FLIP_X = 1 << 10  # Horizontal flip of mirror-tiled patch
   FLAG_OCC_SWEEP_FLIP_Y = 1 << 11  # Vertical flip of mirror-tiled patch
   # Plus matching _C_FLAG_OCC_SWEEP* = tl.constexpr(...) mirrors!
   ```
2. **Probability tensor (`probs_24 → probs_32`, backward-compatible zero-pad when `n_pr == 24`)**:
   - `_AUG_PROB_TENSOR_LEN = 32` (`data.py:1165`), `sc.probs_32` (`vos_aug_triton.py:132,166,2921`):
     - Slot `24`: `occluder_sweep_prob` (default `0.0`)
     - Slot `25`: `camera_affine_prob` (default `0.0`, §3.1)
     - Slot `26`: `aa_downscale_prefilter` (`0.0` off / `1.0` on, §3.1)
3. **Isolated RNG slots (`N_CLIP_RAND: 64 → 80`, [L66](file:///home/catid/second/src/second_opt/vos/vos_aug_triton.py#L66))**:
   - Keep `rc + 0..63` **100% unchanged** so `occluder_sweep_prob=0.0` is bit-for-bit identical!
   - Allocate `rc + 64..79` exclusively for sweep (`u_sw_fire=64, u_k=65, u_L=66, u_cross=67, u_ts=68, u_horiz=69, u_tilt=70, u_w=71, u_fin=72, u_len=73, u_dir=74, u_amp=75, u_tex=76, u_fx=77, u_fy=78, u_tone=79`, deriving `tone_bias` via fractional hash `(u_tone * 7.1317) % 1.0`, matching `L1441`).

#### Step B — Exact `occ_box [B, T, 16]` Layout for `FLAG_OCC_SWEEP` (Zero Extra Tensor Memory!)
When `FLAG_OCC_SWEEP` is set on `(b, t)` (`FLAG_OCC_BOX` is mutually exclusive on that frame), pack all 16 `float32` scalars cleanly with **zero sign-encoding hacks**:

| `ob[idx]` | Field | Range / Meaning |
|---|---|---|
| `0..3` | `aabb_y0, aabb_y1, aabb_x0, aabb_x1` | Exact output-pixel AABB of the strip (`[0, H_o-1] × [0, W_o-1]`); Stage-1 tile-culls `~75–85%` of tiles in 4 scalar compares |
| `4, 5` | `bcx_t, bcy_t` | Strip center `(x, y)` at frame `t` in output pixels |
| `6, 7` | `nx, ny` | Unit sweep normal (`cos(tilt), sin(tilt)` for horiz sweep; `-sin, cos` for vert) |
| `8, 9` | `half_w, half_len` | Half width (`px`) and half length (`px`; `1e6` for full-frame infinite strip) |
| `10, 11` | `shift_x, shift_y` | Rigid optical-flow offset `(bcx_t - bcx_{t_s}, bcy_t - bcy_{t_s})` (`px`) |
| `12, 13` | `tx0, ty0` | Origin `(x, y)` of best non-target same-clip texture patch of size `tex_w = max(32, W_o // 2)`, `tex_h = max(32, H_o // 2)` |
| `14, 15` | `tone_gain, tone_bias` | Depth-separation affine LUT `gain ∈ [0.84, 1.16]`, `bias ∈ [-12/255, +12/255]` |

**Key zero-argument trick for `m_base(b, t_tex)`**: Restrict `t_tex ∈ {0, t}` (`50/50` via `FLAG_OCC_SWEEP_TEX_T0`). Because `Occ M2` only modifies `m_eff[b, t]` when `do_occ_clip == 1` (mutually exclusive with `do_sweep == 1`) and NEVER touches `t = 0`, **`m_eff[b, t_tex]` is ALWAYS `m_base[b, t_tex]` and `src_b[b, t_tex] == b`!** Stage-1 loads the texture frame's inverse warp directly from `m_eff_ptr + (b * T + t_tex) * 6` with **zero extra kernel pointer args**.

#### Step C — Stage-0B Planner Logic (`_finalize_overlays_and_photo_kernel`, [L1250-L1392](file:///home/catid/second/src/second_opt/vos/vos_aug_triton.py#L1250-L1392))
1. **Priority / Mutual-Exclusion Contract with `occ_aug_v2` & `b1_occ_prob`**:
   - Roll `do_sweep_cand = (p_sweep > 0.0) & (T >= 4) & (tl.load(rc + 64) < p_sweep)` **BEFORE** Section 5 (`Synthetic Occlusion`).
   - Only fire `do_sweep = 1` if a valid `(k_sw, t_s, t_e)` window passes both presence (`>= 16` out-px) and post-sweep reappearance (`>= 12` out-px) checks using already-computed `stats_i` (`[B, K, T, 7]`).
   - If `do_sweep == 1`, **gate `do_occ_clip = 0`** for that clip!
   - **Why sweep-first priority**: (a) Guarantees an exact calibrated sweep rate `≈ p_sweep` even on `b1_longstride` clips (where `b1_occ_prob=0.65` would otherwise starve sweep by `65%`); (b) guarantees a clip is NEVER double-occluded by both `Occ M1/M2/M3` and `Sweep` into an unlearnable all-empty clip!
2. **Zero-Sync Target & Window Selection (`O(T)` scalar loop, `0` pixel reads)**:
   - Scale threshold `px_scale = (H_s * W_s) / max(1, H_o * W_o)`: `min_t0_src = 24 * px_scale`, `max_t0_src = 0.55 * H_s * W_s`, `min_sw_src = 16 * px_scale`, `min_reapp_src = 12 * px_scale`.
   - Select valid `k_sw ∈ 0..K-1` (starting at `floor(rc[65] * K) % K` wrapping around) with `obj_valid_pre[b, k] == 1` and `min_t0_src <= area_src(t=0) <= max_t0_src`.
   - Pick `L ∈ [win_lo, win_hi]` (`[2, min(4, T-2)]` if `T < 12` else `[3, min(6, T-3)]`).
   - Scan `t_s ∈ 1 .. T - 1 - L` (`t_e = t_s + L - 1`): check `max_area_in_win >= min_sw_src` and `max_area_after_win >= min_reapp_src`. Use deterministic reservoir selection weighted by `(t_s < T//2 <= t_e)` (`55%` cross-midpoint priority when `T >= 12` and any cross window exists).
   - Project `stats_i[b, k_sw, t_src[b, t]]` at `t_s..t_e` through `m_base[b, t]` via `_fwd_transform_bbox_dev` to get `(cy_s, cx_s)`, `(cy_e, cx_e)`, and median/mean `(bw, bh)` across visible frames in `[t_s, t_e]` (fallback to nearest visible frame in `[t_s, t_e]`).
   - Compute `horiz_sweep = rc[69] < 0.75`, `tilt_rad = (2*rc[70] - 1) * (22 * pi / 180)`, `(nx, ny)`, `strip_w = clamp(tgt_span * (0.45 + rc[71]*0.60), max(8, 0.04*axis_len), min(0.38*axis_len, max(16, 1.35*tgt_span)))`, `half_w = 0.5 * strip_w`, `half_len = max(24, (0.75 + rc[73]*0.70)*ortho_span)` if `rc[72] < 0.35` else `1e6`, `sweep_amp = (0.38 + rc[75]*0.34) * (0.5*tgt_span + half_w)`, anti-co-moving `dir_sign` flip (`vos_dataset.py:2189-2191`), and exact per-frame `(bcx_t, bcy_t)`.
3. **Zero-Pixel-Read Non-Target Texture Patch Selection (`O(1)` bbox overlap!)**:
   - Compute union FG output-space bbox `[fg_y0, fg_y1, fg_x0, fg_x1]` across valid `k ∈ 0..K-1` at `t_tex` directly from `stats_i` + `_fwd_transform_bbox_dev` (`0` image reads!).
   - Evaluate exact rectangle intersection area between `[fg_y0..fg_x1]` and 4 corner `(tex_h × tex_w)` candidates `{(0,0), (0, W_o-tex_w), (H_o-tex_h, 0), (H_o-tex_h, W_o-tex_w)}` (plus mid-edges if needed); pick `(tx0, ty0)` minimizing overlap!
4. **Exact AABB Calculation**:
   - For finite ribbon (`half_len < 1e5`): half-extents `hx = |nx|*half_w + |ny|*half_len`, `hy = |ny|*half_w + |nx|*half_len` → `aabb = [clamp(bcy - hy), clamp(bcy + hy), clamp(bcx - hx), clamp(bcx + hx)]`.
   - For full-frame bar (`half_len >= 1e5`): if `|nx| > 0.5` (vertical-ish bar), `aabb_y = [0, H_o-1]` and `aabb_x` spans `bcx ± (half_w + |ny|*H_o) / max(|nx|, 1e-3)` clamped to `[0, W_o-1]`; symmetric for `|ny| >= 0.5`.

#### Step D — Stage-1 Kernel Integration ([L1722](file:///home/catid/second/src/second_opt/vos/vos_aug_triton.py#L1722), [L1902](file:///home/catid/second/src/second_opt/vos/vos_aug_triton.py#L1902), [L2066-L2111](file:///home/catid/second/src/second_opt/vos/vos_aug_triton.py#L2066-L2111))
1. **Disjoint frame routing** (exact single-write guarantee):
   - `_vos_aug_base_warp_kernel` (L1722):
     ```python
     if (n_ov > 0) | ((fl & (_C_FLAG_OCC_BOX | _C_FLAG_OCC_SWEEP)) != 0):
         return
     ```
   - `_vos_aug_overlay_warp_kernel` (L1902):
     ```python
     if (n_ov <= 0) & ((fl & (_C_FLAG_OCC_BOX | _C_FLAG_OCC_SWEEP)) == 0):
         return
     ```
2. **Overlay kernel `elif (fl & _C_FLAG_OCC_SWEEP) != 0:` branch** (placed right after L2110, mutually exclusive with `_C_FLAG_OCC_BOX` ⇒ **0 extra live registers!**):
   ```python
   elif (fl & _C_FLAG_OCC_SWEEP) != 0:
       ob = occ_box_ptr + bt * _C_OCC_BOX_STRIDE
       by0 = tl.load(ob + 0); by1 = tl.load(ob + 1)
       bx0 = tl.load(ob + 2); bx1 = tl.load(ob + 3)
       if (
           (y_tmax_f >= by0 - 2.0) & (y_tmin_f <= by1 + 2.0)
           & (x_tmax_f >= bx0 - 2.0) & (x_tmin_f <= bx1 + 2.0)
       ):
           y_f = yo.to(tl.float32); x_f = xo.to(tl.float32)
           bcx = tl.load(ob + 4); bcy = tl.load(ob + 5)
           nx_s = tl.load(ob + 6); ny_s = tl.load(ob + 7)
           hw_s = tl.load(ob + 8); hl_s = tl.load(ob + 9)
           dx_g = x_f - bcx; dy_g = y_f - bcy
           abs_dn = tl.abs(dx_g * nx_s + dy_g * ny_s)
           abs_dt = tl.abs(-dx_g * ny_s + dy_g * nx_s)
           in_strip = (abs_dn <= hw_s) & (abs_dt <= hl_s)
           if HAS_IGN:
               in_strip = in_strip & (ign_bit == 0)  # Strictly preserve 255-void RGB & mask!
           if tl.max(in_strip.to(tl.int32)) > 0:
               # Smooth 1.5-px analytical rim feather (0 loops, 0 spills, exact outside=0.0!)
               en = tl.minimum(tl.maximum(hw_s - abs_dn, 0.0), 1.5) * (1.0 / 1.5)
               et = tl.minimum(tl.maximum(hl_s - abs_dt, 0.0), 1.5) * (1.0 / 1.5)
               a_sw = tl.where(in_strip, 0.35 + 0.65 * tl.minimum(en, et), 0.0)

               sh_x = tl.load(ob + 10); sh_y = tl.load(ob + 11)
               tx0 = tl.load(ob + 12); ty0 = tl.load(ob + 13)
               t_gain = tl.load(ob + 14); t_bias = tl.load(ob + 15)
               tex_w = tl.maximum(32.0, (W_o // 2).to(tl.float32))
               tex_h = tl.maximum(32.0, (H_o // 2).to(tl.float32))
               fx = tl.where((fl & _C_FLAG_OCC_SWEEP_FLIP_X) != 0, -1.0, 1.0)
               fy = tl.where((fl & _C_FLAG_OCC_SWEEP_FLIP_Y) != 0, -1.0, 1.0)

               # Rigid optical-flow lookup + analytical seamless mirror-tiling!
               lx = _reflect_coord_dev((x_f - sh_x) * fx, tex_w)
               ly = _reflect_coord_dev((y_f - sh_y) * fy, tex_h)
               tux = (tx0 + lx + 0.5) * inv_wo2 - 1.0
               tuy = (ty0 + ly + 0.5) * inv_ho2 - 1.0

               tex_bt = tl.where((fl & _C_FLAG_OCC_SWEEP_TEX_T0) != 0, b * T, bt)
               tex_st = tl.load(t_src_ptr + tex_bt)
               tm = m_eff_ptr + tex_bt * 6
               tsx = tl.load(tm + 0) * tux + tl.load(tm + 1) * tuy + tl.load(tm + 2)
               tsy = tl.load(tm + 3) * tux + tl.load(tm + 4) * tuy + tl.load(tm + 5)
               pr, pg, pbl = _sample_rgb_bilinear_dev(
                   rgb_u8_ptr + b * rgb_sb + tex_st * rgb_st, tsx, tsy, H_s, W_s, rgb_sh, rgb_sw, 2
               )
               pr = tl.minimum(tl.maximum(pr * t_gain + t_bias, 0.0), 1.0)
               pg = tl.minimum(tl.maximum(pg * t_gain + t_bias, 0.0), 1.0)
               pbl = tl.minimum(tl.maximum(pbl * t_gain + t_bias, 0.0), 1.0)

               r = r * (1.0 - a_sw) + pr * a_sw
               g = g * (1.0 - a_sw) + pg * a_sw
               bl = bl * (1.0 - a_sw) + pbl * a_sw
               m_bits = tl.where(in_strip, 0, m_bits)
               if WRITE_DIST:
                   dist_bit = tl.where(in_strip, 0, dist_bit)
   ```
3. **Why `0` Spills & `~0.00 ms` Overhead**:
   - `_vos_aug_base_warp_kernel` is untouched (`~0.09 ms`).
   - `_vos_aug_overlay_warp_kernel` executes `FLAG_OCC_SWEEP` only on `~25% × (3/8) ≈ 9.4%` of frames, AABB-culls `~75%` of tiles, and uses an analytical `1.5 px` rim distance (avoiding `Occ M3`'s 5-tap separable loop) with one `_sample_rgb_bilinear_dev` call. Expected delta on `B=4 T=8 512²` B300: **`< 0.015 ms`**, **`n_spills == 0`**, **`shared_bytes == 0`**.
   - Stage-1 footer ([L2151-L2162](file:///home/catid/second/src/second_opt/vos/vos_aug_triton.py#L2151-L2162)) and `_post_stage1_finalize_kernel` ([L3175](file:///home/catid/second/src/second_opt/vos/vos_aug_triton.py#L3175)) automatically recompute exact per-`(b, t, k)` `pix_cnt`, `present_k`, and `obj_valid_out_k` with zero modifications!

#### Step E — Mandatory Unit Tests (`tests/test_vos_aug_triton.py`)
1. `occluder_sweep_prob=0.0` produces **bit-identical** outputs (`max_abs_diff == 0.0`) against pre-patch outputs for fixed `torch.Generator` seed.
2. `t = 0` RGB and `masks_out[:, 0]` are **100% identical** with `occluder_sweep_prob=1.0` vs `0.0`.
3. `ignore` mask pixels (`ign_out == 1`) have **0.000** RGB change and **0** mask flips even when the sweep traverses an ignore stripe.
4. Every swept clip has `>= 1` post-sweep visible frame (`t > t_e`) with `present_out[b, t, k_sw] == True`.
5. `K=1` matches padded `K=3` (`obj_valid=[True, False, False]`) bit-for-bit; `K=3` multi-object clips clear all occluded slots and keep `present_out` / `obj_valid_out` exact.
6. `inspect_vos_aug_triton_spills_and_smem()` confirms `n_spills == 0` and `shared_bytes == 0` across all 17 kernels at `(512², T=8)`, `(512², T=16)`, and `(640², T=8)` for `K ∈ {1, 3}`, plus latency delta `< 0.03 ms`.

---

## 3. Antialiased `camera_affine`, Paste Disambiguation & Clean 1-Var Test Matrix

### 3.1 Audit of `vos_aug_triton.py`: Downscale Aliasing (`W22-AUG-1`) & Missing Smooth Camera Affine (`P1`)

1. **Downscale Aliasing Exists in Live `vos_aug_triton.py`!**
   - `_sample_rgb_bilinear_dev` ([L1501-L1578](file:///home/catid/second/src/second_opt/vos/vos_aug_triton.py#L1501-L1578)) is a fixed 2×2 point bilinear sampler on `rgb_u8 [H_s, W_s]` (`512×512`).
   - Under `gen10b_full.json`'s `prog_res_stages="256:0.15,384:0.35,512:0.50"`, the first **50%** of training downscales `512² → 256²` (`2.0×`) or `512² → 384²` (`1.33×`). Combined with `tiny_zoom_prob=0.15` (`scale ∈ [0.35, 0.55]`), `scale_jitter_prob=0.25` (`scale_lo=0.70`), or `b1_longstride` (`s_b1 ∈ [0.55, 1.85]`), the effective source-pixel stride per output pixel `J_step = max((W_s/W_o)*hypot(m00, m10), (H_s/H_o)*hypot(m01, m11))` reaches **`1.33×` to `5.7×`** — well above Pro6k's `1.15×` Moiré threshold (`W22-AUG-1`, where non-AA bilinear produced `1.32×–1.42×` HF aliasing!).
   - **Zero-Buffer Triton Fix (`aa_downscale_prefilter`, slot `26`)**: Add a per-frame flag `FLAG_AA_DOWNSCALE = 1 << 12` set in `_resolve_mbase_kernel` whenever `probs[26] > 0.5` AND `J_step > 1.20`. In Stage-1 (`_vos_aug_base_warp_kernel` + `_vos_aug_overlay_warp_kernel`), when `FLAG_AA_DOWNSCALE` is set (frame-uniform branch ⇒ **0 warp divergence**!), average 4 bilinear taps at subpixel offsets `(ux ± 0.25*inv_wo2, uy ± 0.25*inv_ho2)` (exact 2×2 supersampled box-bilinear filter!).
   - **Cost**: At `512²` full-res (second 50% of training), `~75%` of frames have `J_step <= 1.20` ⇒ **`0.00 ms` cost** on normal frames, and `< +0.05 ms` on `256²`/`384²` or zoom-out frames (0 extra HBM buffers, 0 B SMEM).
2. **Smooth Temporal Camera-Trajectory Affine (`P1`) Is Currently Missing**:
   - In `_plan_geo_meta_kernel` ([L593-L744](file:///home/catid/second/src/second_opt/vos/vos_aug_triton.py#L593-L744)), `affine_prob` (`0.75`) is **clip-constant** (`b00..b12` identical across `t=0..T-1`), while `b1_longstride_prob` (`0.25`) applies **i.i.d. jagged per-frame jumps** (`±12°` rot, `0.55–1.85×` scale, random walk/teleport). Neither produces smooth continuous camera pan/zoom/roll/shear.
   - **Zero-Cost Stage-0B Fusion (`camera_affine_prob`, slot `25`)**: Inside `_plan_geo_meta_kernel` ([L703](file:///home/catid/second/src/second_opt/vos/vos_aug_triton.py#L703)), when `do_b1 == 0` and `rc_cam < p_cam` (`0.35`), replace the `t`-loop's constant `b00..b12` with Pro6k's smooth quadratic trajectory `tau_t = u_t + curve * u_t * (1 - u_t)` (`curve ∈ [-0.35, 0.35]`, `pan ∈ ±12%`, `zoom_drift ∈ ±12%`, `roll_drift ∈ ±6°`, mild shear `±4°`). Stage-0B-2 (`_verify_t0_warp_kernel`) automatically enforces `t=0` target survival and Stage-1 already applies per-frame `m_eff[b, t]` ⇒ **`0.000 ms` GPU overhead!**

### 3.2 Critical Disambiguation of `walnut`'s Three Copy-Paste Paths

Before testing Pro6k's P2 negative result (`-0.51` 5-ds / `-1.10` MOSE), distinguish all three overlay paste slots in [vos_aug_triton.py:L1140-L1249](file:///home/catid/second/src/second_opt/vos/vos_aug_triton.py#L1140-L1249) and [gen10b_full.json](file:///home/catid/second/results_vos/specs/gen10b_full.json):

| Overlay Slot (`vos_aug_triton.py`) | Flag (`gen10b_full.json`) | Effective Fire Rate | Behavior | Pro6k Equivalence |
|---|---|---|---|---|
| **Slot A1 — Generic Copy-Paste** (`L1150-1177`) | `copy_paste_prob = 0.35` (slot `5`) | `35%` of all `K=1` clips (`19%` on `K=3` when `do_mo_paste==0`) | Pastes donor `(b+1)%B` `k=0` at static random offset/scale across `t=0..T-1`, clears host mask (`t>=1`), marks `distractor` (`--b1-paste-to-distractor`) | **EXACT match to Pro6k P2 (`copy_paste=0.30`, `-1.10` MOSE!)** — **ABLATE FIRST!** |
| **Slot A2 — Multi-Obj Paste** (`L1141-1177`) | `--b1-mo-paste-prob 0.45` (`g10b_8` `K=3`, slot `22`) | `45%` when a free slot `k ∈ 1..K-1` exists | Promotes donor into a **new tracked target slot `free_k`** (`OV_FLAG_IS_MO_PASTE`) | Needed for `K=3` crowd density — **KEEP UNTOUCHED** in R1! |
| **Slot C — B1 Distractor Paste** (`L1220-1248`) | `--b1-dist-paste-prob 0.55` + `--b1-paste-to-distractor` (slot `21`) | `13.75%` (`0.25` B1 × `0.55`) | `50%` pop-in (`t>=1`), per-frame randomized motion, explicit distractor-head supervision | Separate from Slot A1 — **KEEP UNTOUCHED** in R1; only ablate in Wave 2 if R1 wins! |

### 3.3 Clean 1-Variable Ablation Matrix for `walnut` (`8× B300`, Zero-Confound)

Run on identical flagship preset (Gen 10B/11 baseline), `train_manifest_v9_noleak.json`, `seed=42`, `120 s` screen (then `600 s` confirmation + full streaming eval on winners). **Each arm changes strictly ONE variable vs `R0`**:

| Slot | Arm Name | Exact 1-Var Delta vs `R0` | Code Needed? | Target Error Mode / Hypothesis |
|---|---|---|---|---|
| **R0** | `ctrl_g10b_base` | Baseline (`copy_paste=0.35`, `occ_aug=0.20`, `occ_v2=True`, `b1_occ=0.65`, `b1_dp=0.55`, `ts=0.0`, `sweep=0.0`, `cam_aff=0.0`, `aa=False`) | None | Zero-confound anchor |
| **R1** | `prune_copypaste_0` | **`copy_paste_prob: 0.35 → 0.0`** *(keep `b1_dist_paste=0.55` & `b1_mo_paste`)* | **0 lines (READY NOW)** | Tests Pro6k P2 (`-0.51` 5-ds / `-1.10` MOSE) directly at 400M scratch! |
| **R2** | `occluder_sweep_025` | **`occluder_sweep_prob: 0.0 → 0.25`** *(sweep-first mutually exclusive w/ `occ_v2` & `b1_occ`)* | `§2` Triton fusion | Tests same-clip moving partial-occluder reappearance (`SA-V`, `LVOS`, `JF_reappear@{1,5,10}`) |
| **R3** | `sweep_replaces_occ` | **`occluder_sweep_prob: 0.0 → 0.25` + `occ_aug_prob: 0.20 → 0.0`** *(keep `b1_occ=0.65`)* | `§2` Triton fusion | Clean swap: does same-clip sweep dominate cross-clip `occ_aug_v2` on non-B1 clips? |
| **R4** | `cam_affine_035` | **`camera_affine_prob: 0.0 → 0.35`** *(smooth pan/zoom/roll/shear, excl. `do_b1`)* | `§3.1` Stage-0B (`~25` LOC) | Tests Pro6k P1 (`+0.14` 5-ds, `+0.34` MOSE, lower flicker) |
| **R5** | `triton_aa_downscale` | **`aa_downscale_prefilter: False → True`** *(2×2 supersampled bilinear when `J_step > 1.20`)* | `§3.1` Stage-1 (`~20` LOC) | Eliminates `256²`/`384²` ProgRes & zoom-out Moiré aliasing (`W22-AUG-1`) |
| **R6** | `var_stride_mono_030` | **`temporal_stride_prob: 0.0 → 0.30`** *(existing `--temporal-stride-mode monotonic`)* | **0 lines (READY NOW)** | Tests Pro6k P4a (`+0.18` 5-ds, `+0.60` DAVIS) on top of already-active `prompt_jitter=0.25` |
| **R7** | `mqual1_monotone` | **`MemQualityHead` `write_scale = (1 - gate_s*(1 - q)).clamp_min(0.2)`** *(on MQ preset)* | **1 line (`hier_rec_mem_triton.py:2416`)** | Tests Pro6k `M-QUAL-1` pure attenuation & gate opening |

> [!TIP]
> **Fastest Zero-Code Signal**: `R1` (`copy_paste_prob=0.0`) and `R6` (`temporal_stride_prob=0.30`) require **zero code edits** and can slot directly into the next 1-var screen alongside `R7` (1 line), while `§2` Moving Occluder Sweep + `§3.1` AA/camera-affine land in `vos_aug_triton.py` with full unit tests.

---

## 4. Exact Streaming Metric Alignment: `results_vos/eval_vos_streaming.py` vs Pro6k `streaming_vos_eval.py`

### 4.1 Side-by-Side Mathematical Diff

Comparing [eval_vos_streaming.py](file:///home/catid/second/results_vos/eval_vos_streaming.py#L1777-L2084) against Pro6k's [streaming_vos_eval.py](file:///home/catid/second/.cache/video_model_repo/hyena_attn_128m/src/optim/streaming_vos_eval.py#L229-L328) reveals **four exact mathematical differences** that must be aligned for 1:1 cross-swarm comparison:

| Metric | Pro6k `streaming_vos_eval.py` (L229–328) | Live `walnut` `eval_vos_streaming.py` (L1777–2084) | Exact Gap / Bias |
|---|---|---|---|
| **Reappearance** | `JF_reappear@{1,5,10}`: uses **`0.5*(J+F)`**; finds transitions `events = nonzero(present & ~prev_present)` (`prev_present[0]=True`); takes contiguous slice **`jf[e : min(e + N, len(jf))].mean()`**; **event-weighted** across all `(object, event)` pairs (`L260-267, 301-304`) | `reapp_J` (all post-first-absence visible frames, **`J` only**), `reapp_J_at_5` (first `<=5` *consecutive visible* frames after each absence, **`J` only**, **frame-pooled** `sum/n`, `L1808-1822, 2072-2075`) | Missing `F` component, missing `@1` & `@10`, frame-weighted vs event-weighted, and stops early on re-disappearance inside window `N` |
| **Long-Horizon Decay Slope** | `decay_slope_per_100f`: **pooled OLS slope** of per-frame `J&F` vs `age = frame_idx - prompt_frame_idx` across all evaluated frames of all objects, times `100.0` (`np.polyfit(ages, jfs, 1)[0] * 100.0`; `None` if `N < 2` or `var(ages) == 0`, `L258, 318-328`) | **MISSING** (only `decay_frame_buckets` `1_30 / 31_100 / 101_plus` and `decay_time_buckets_s`) | No continuous slope metric |
| **Absent FP Rate** | `absent_fp_rate`: fraction of GT-absent frames where `pred_area / (H*W) >= 0.001` (`0.1%` area threshold, frame-weighted, `L270, 308`) | `absent_FP`: fraction of GT-absent frames where `pred_area > 0` (**`>= 1 px`** threshold, frame-weighted, `L1812, 2076`) | `walnut` is strictly harsher (`1 px` vs `0.1%` area ≈ `409 px` at `480×854`) |
| **Age-Binned J&F** | `JF_by_age`: bins `1-25, 26-50, 51-100, 101-200, 201-inf` on `age = t - first`, **per-object mean averaged over objects** (`L39, 273-277, 312-316`) | `decay_frame_buckets`: bins `1_30, 31_100, 101_plus` on `scored_off = pos + 1`, **frame-pooled** (`L91-95, 2042-2052`) | Different bin edges, frame-pooled vs object-mean, and sparse-eval offset vs dense age |

> [!NOTE]
> **Protocol alignment check**: Pro6k sets `exclude_last_frame=True` on `davis17` (`start_t = first + 1`, `end_t = T - 1`, standard DAVIS-2017 semi-supervised protocol) and `False` on `mose`/`ytvos`/`autolabel`. Verify `eval_frame_indices` in `eval_vos_streaming.py` matches DAVIS-2017's last-frame exclusion when comparing DAVIS-17 directly against Pro6k. On sparse-annotated datasets (`SA-V` 6 fps annotations on 24 fps video), record BOTH `decay_slope_per_100f` (dense frame age `f_idx - prompt_frame_idx`, exact match to Pro6k on dense streams) and `decay_slope_per_100_evalf` (scored-offset `pos + 1`) so sparse frame stride cannot distort cross-dataset slopes.

### 4.2 Drop-In Patch Spec for `results_vos/eval_vos_streaming.py` (Backward-Compatible + Shard-Merge Safe)

Preserve ALL existing `walnut` keys (`reapp_J`, `reapp_J_at_5`, `absent_FP`, `decay_frame_buckets`, `decay_time_buckets_s`) untouched, and add exact Pro6k parity fields in two places:

#### 1. Inside `_score_mask_track(...)` ([L1777-L1886](file:///home/catid/second/results_vos/eval_vos_streaming.py#L1777-L1886))
Compute directly from already-evaluated `j_all`, `f_all`, `gt_vis`, `pred_areas`, and `scored_frame_indices` (**zero extra mask decoding, `< 0.1 ms` CPU**):

```python
# --- Pro6k streaming_vos_eval_v1 exact parity metrics ---
jf_all = 0.5 * (j_all.astype(np.float64) + f_all.astype(np.float64))
present = np.asarray(gt_vis, dtype=bool)
ages = np.asarray(scored_frame_indices, dtype=np.float64) - float(prompt_frame_idx)

# 1) Event-weighted JF_reappear@{1,5,10} (exact match to streaming_vos_eval.py:L260-267)
prev_present = np.concatenate([[True], present[:-1]]) if n > 0 else np.zeros((0,), dtype=bool)
reappear_events = np.nonzero(present & ~prev_present)[0]
reappear_jf_scores: dict[str, list[float]] = {f"JF_reappear@{w}": [] for w in (1, 5, 10)}
for e in reappear_events.tolist():
    for w in (1, 5, 10):
        seg = jf_all[e : min(e + w, n)]
        if seg.size > 0:
            reappear_jf_scores[f"JF_reappear@{w}"].append(float(seg.mean()))

# 2) Chan's numerically exact 5-scalar OLS sufficient stats for pooled decay_slope_per_100f
#    (bit-exact to np.polyfit(ages, jfs, 1)[0]*100.0 with ZERO shard JSON array bloat!)
if n > 0:
    ols_mx = float(ages.mean())
    ols_my = float(jf_all.mean())
    dx = ages - ols_mx
    dy = jf_all - ols_my
    ols_m2x = float(np.dot(dx, dx))
    ols_cxy = float(np.dot(dx, dy))
else:
    ols_mx = ols_my = ols_m2x = ols_cxy = 0.0

# 3) Pro6k absent_fp_rate (0.1% image-area threshold) & per-object JF_by_age bins
hw_f = float(max(1, int(orig_hw[0]) * int(orig_hw[1])))
absent_fp_0p1pct_sum = int(((~present) & ((pred_areas.astype(np.float64) / hw_f) >= 0.001)).sum())
pro6k_age_bins: dict[str, float | None] = {}
for lo, hi in ((1, 25), (26, 50), (51, 100), (101, 200), (201, None)):
    key = f"{lo}-{hi if hi is not None else 'inf'}"
    m = (ages >= lo) & ((ages <= hi) if hi is not None else True)
    pro6k_age_bins[key] = float(jf_all[m].mean()) if m.any() else None
```

Store these compact keys inside each object's `summary` dict (`L1869-1885`):
- `"num_reappear_events": int(reappear_events.size)`
- `"reappear_jf_scores": reappear_jf_scores` *(tiny list of floats — 0–10 entries per object!)*
- `"ols_stats": [n, ols_mx, ols_my, ols_m2x, ols_cxy]` *(5 float64 scalars — exact across `merge_shard_outputs`!)*
- `"absent_fp_0p1pct_sum": absent_fp_0p1pct_sum`
- `"jf_by_age": pro6k_age_bins`

#### 2. Inside `_aggregate_track_group(...)` ([L2021-L2084](file:///home/catid/second/results_vos/eval_vos_streaming.py#L2021-L2084))
Combine across all valid objects (automatically works identically for single-process AND multi-GPU `merge_shard_outputs`!):

```python
# 1) Pro6k event-weighted JF_reappear@{1,5,10}
num_reappear_events = int(sum(int(t.get("num_reappear_events", 0)) for t in valid))
num_reappearing_objects = int(sum(1 for t in valid if int(t.get("num_reappear_events", 0)) > 0))
jf_reapp_out: dict[str, float | None] = {}
for w in (1, 5, 10):
    key = f"JF_reappear@{w}"
    vals = [v for t in valid for v in t.get("reappear_jf_scores", {}).get(key, [])]
    jf_reapp_out[key] = float(np.mean(vals)) if vals else None

# 2) Exact parallel Chan merge -> pooled decay_slope_per_100f (exact to <1e-13 vs np.polyfit!)
tot_n, mx, my, m2x, cxy = 0, 0.0, 0.0, 0.0, 0.0
for t in valid:
    st = t.get("ols_stats")
    if not st or int(st[0]) <= 0:
        continue
    nb, mxb, myb, m2xb, cxyb = int(st[0]), float(st[1]), float(st[2]), float(st[3]), float(st[4])
    if tot_n == 0:
        tot_n, mx, my, m2x, cxy = nb, mxb, myb, m2xb, cxyb
    else:
        n_new = tot_n + nb
        dx = mxb - mx
        dy = myb - my
        w_ab = (float(tot_n) * float(nb)) / float(n_new)
        mx = mx + dx * (float(nb) / float(n_new))
        my = my + dy * (float(nb) / float(n_new))
        m2x = m2x + m2xb + dx * dx * w_ab
        cxy = cxy + cxyb + dx * dy * w_ab
        tot_n = n_new
decay_slope_per_100f = (100.0 * (cxy / m2x)) if (tot_n >= 2 and m2x > 0.0) else None

# 3) Pro6k 0.1% absent_fp_rate + object-mean JF_by_age
abs_fp_0p1_sum = int(sum(int(t.get("absent_fp_0p1pct_sum", 0)) for t in valid))
absent_fp_rate_0p1pct = (float(abs_fp_0p1_sum) / float(absent_n)) if absent_n > 0 else None
jf_by_age: dict[str, float | None] = {}
for k in ("1-25", "26-50", "51-100", "101-200", "201-inf"):
    vals = [t["jf_by_age"][k] for t in valid if t.get("jf_by_age", {}).get(k) is not None]
    jf_by_age[k] = float(np.mean(vals)) if vals else None
```

Add to the returned dict at [L2066-L2083](file:///home/catid/second/results_vos/eval_vos_streaming.py#L2066-L2083):
```python
"JF_reappear@1": jf_reapp_out["JF_reappear@1"],
"JF_reappear@5": jf_reapp_out["JF_reappear@5"],
"JF_reappear@10": jf_reapp_out["JF_reappear@10"],
"num_reappear_events": num_reappear_events,
"num_reappearing_objects": num_reappearing_objects,
"decay_slope_per_100f": decay_slope_per_100f,
"absent_fp_rate_0p1pct": absent_fp_rate_0p1pct,
"JF_by_age": jf_by_age,
```

#### 3. Unit Parity Verification Test (CPU, `< 0.1 s`)
On synthetic multi-object tracks covering (a) `0` disappearances (`JF_reappear@{1,5,10} == None`), (b) single-frame disappearance + 1-frame reappearance at video end (`@1 == @5 == @10`), (c) multiple disappearances within 10 frames (verifying contiguous slice vs `consec_vis_after_abs`), (d) `1`-frame constant-age edge case (`decay_slope_per_100f == None`), and (e) multi-shard split merge: assert `abs(walnut_val - pro6k_val) < 1e-12` against `hyena_attn_128m/src/optim/streaming_vos_eval.py`'s `compute_extended_object_metrics` + `aggregate_extended_metrics`!
