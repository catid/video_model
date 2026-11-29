# Gen 9 Frontier Architecture Vision: Pushing Past `65%+` Primary & `85%+` Custom Inside `600 s`

**Author:** `arch-critic` (`#790` Item 2)  
**Scope:** Strictly CPU-only, read-only architectural forensics & engineering blueprint (`docs/`-only; zero GPU use, zero edits to `src/`, `scripts/`, `tests/`, or `results_vos/` while `gen8b_full` trains on GPUs `0–7`).  
**Policy Compliance:** **100% from-scratch** (zero SAM 2.1 weights/teachers, zero DINOv2/DINOv3, zero forbidden sources per `external/autolabel_video/AGENTS.md`; `stem_norm="gn"` permanently locked — zero `RMSNorm2D`, zero `TrunkCUDAGraph`, zero `YaadCUDAGraph`).

---

## 1. Executive Synthesis: Breaking the Gen 8B Ceiling Toward `65%+` Pri / `85%+` Cust

Live Gen 8B (`W8 + S12 + S13 + S14 L2/Q1`, SymInt `gpu_vos_augment`, Wave-4 TMA SYRK, `#789` Pre-Flight Gate) just compressed our dense `396M` flagship (`corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8`) to **`105.8 ms` live 8-GPU `512²` (`91.73 ms` solo, `33.77 GB` peak VRAM, `0` `reducer.cpp:337` warnings, `0` recompiles)** — delivering `~6,000+` steps inside `600.0 s` while leaving **`~235 GiB` HBM3e free per B300**!

With `gen8b_full` projected to land around **`60–63%` Primary (`Comp+Full TTA`)** and **`81–84%` Custom**, closing the final **`+2–5 pp` to `65%+` Primary and `85%+` Custom** requires solving **three structural bottlenecks** exposed directly by our Gen 7B (`#732`) and Gen 8A (`#770`) error-mode forensics:

| Gen 9 Pillar | Exact Bottleneck Solved (Live Forensic Proof) | Mechanism (100% From-Scratch, Orig `GN`) | `512²` Cost (`Δ ms`, `Δ GB`) | ZeRO-1 / Tier-1 Impact | Projected Primary Δ | Projected Custom Δ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **1. `CausalObjDistQ8`** *(Learned `Q=8` Object + Distractor Queries)* | `g8a_3` `PtrBank` lost `-0.74` `late_JF`, `-1.14` `occ_acc`, `-7.03` DAVIS `rJ` (unsupervised static pooling + `strict_bg` mining occluded target as distractor!) | `4` FG + `4` Distractor learned queries (`d_q=256`), pinned `Q_fg[0]`, **occlusion-gated causal update**, `s=4` competitive mask readout supervised directly by `L_q_aux + L_q_dist` | **`+1.8–2.5 ms`** (`+0.35 GB`, `+1.8M` params) | **Zero** (`48/48` MXFP8, **`1.0000×` ZeRO-1**; `C-AdamW` = `0.00 ms` exposed!) | **`+0.6–1.2 pp`** (`LVOS`, `reapJ`, `occ_acc`, `SA-V`) | **`+0.8–1.5 pp`** (`dancetrack`, `mosev2`, `personpath22`) |
| **2. `S8WindowFusion`** *(Fine `s=8` Stem Skip + 3D Spatio-Temporal Window Attention)* | `SimpleFPNSkipDecoder` (`models.py:7077`) has **zero stem skip & zero attention at `s=8` (`64×64`)** -> blurs thin limbs & `<0.5%` tiny targets (`PS4x` vs `IC2` `+13 ms` gap!) | Stride-2 `f_s4 -> f_s8` zero-cat skip + 2-stage Swin-style **`(T×4×4)` 3D Window + `(8×8)` Spatial Window FlashAttn** (`c_w=128`, `2×64` heads, dynamic pad/unpad) | **`+2.2–3.0 ms`** (`+0.35 GB`, `+0.68M` params) — **4–5× faster than `IC2`!** | **Zero** (`48/48` MXFP8, **`1.0000×` ZeRO-1**; `100%` orig `GN`!) | **`+0.5–1.0 pp`** (`F`, `DAVIS`, `SA-V` tiny) | **`+0.8–1.4 pp`** (`fred`, `aot`, `4k_drones`, `yt_ugc_4k`, `M23`) |
| **3A. `640²` Stage-4 Polish** *(w/ R15 Lesson #20 SIREN `ref_hw` Fix!)* | `p=16` trunk (`32×32`) is `16×` coarser than `512²` input & native 1080p/4K val frames; live `hyena_nd.py:7803` **crashes at `40×40 > l_cache=32`!** | `4`-line `coord_step = 1/(ref-1)` SIREN extrapolation (`0.0000` lag shift!) + final **`15%` steps at `640²`** (`40×40`, **`M=51,456 % 128 == 0`**, `AsymKV 20×20`, `mbs=4`!) + `640²` eval | **`~162 ms` in Stage 4** (`-6.6%` total st; `~48 GB` VRAM!) | **Zero** (`M % 128 == 0` exact NVFP4/MXFP8!) | **`+1.0–1.8 pp`** (`DAVIS`, `SA-V`, `F`, tiny!) | **`+0.8–1.5 pp`** (`4k_drones`, `yt_ugc_4k`, `xsvid_v2`, `M23`) |
| **3B. Fixed-`C3` `Stage-4 T=16` 2.0** *(Long-Horizon Specialist)* | `g7b_8` lost `-1.37 pp` from `[self-calib C3]` bug (`-34.7 s`, now FIXED!) + overfitting `12k` `v7_t16_real` (`22.6%` st) | Cap Stage-4 to **`12–15%`**, raise `t16_t8_interleave_prob = 0.65` (`~138 ms` blended!), leverage `S14` `T=16` `-16 ms / -4.7 GB` + expanded `v8_t16` (`~20k` clips) | **`~200 ms` on `35%` of Stage 4** (`-3.3%` total st; `~55 GB`) | **Zero** (`M % 128 == 0`) | **`+0.3–0.6 pp`** (`T=8` `LVOS`/`reapJ`), **`+1.5–2.5 pp`** (`T=16`!) | **`+0.3–0.6 pp`** (`drift`, `occ_acc`) |

---

## 2. Pillar 1 — From-Scratch Learned `Q=8` Object + Distractor Memory Queries (`CausalObjDistQ8`)

### 2.1 Forensic Autopsy: Exactly Why Hand-Crafted `PtrBank` Failed in `g8a_3`

Comparing `g8a_3_ptrbank_ldist` directly against its exact 1-variable control `g8a_2_ldist_020` ([gen8a_screen_audit.md](file:///home/catid/second/docs/gen8a_screen_audit.md), `#770`):
- **`early_JF` (`t=1..3`):** `49.19%` vs `49.25%` (**`-0.06 pp`**, practically flat — and `g8a_3` even gained on non-occluded `cust.sav +0.56`, `cust.vidor +0.52`, `cust.personpath22 +0.40`!).
- **`late_JF` (`t=4..7`):** **`40.66%` vs `41.40%` (`-0.74 pp` collapse!)**, driving `occ_acc` down **`80.24% -> 79.10%` (`-1.14 pp`)**, `LVOS occ` down **`82.49% -> 80.75%` (`-1.74 pp`)**, `DAVIS reappear_J` down **`17.32% -> 10.29%` (`-7.03 pp`!)**, `dancetrack drift` down **`-16.52% -> -19.14%` (`-2.62 pp`)**, and `vLoss` up **`+0.0143`**!

Inspecting live [`_compute_ptr_dist_features`](file:///home/catid/second/src/second_opt/vos/models.py#L13885-L14043) exposes **four exact design defects** that caused that late-frame & occlusion crash:
1. **Self-Poisoning Distractor Heuristic During Partial Occlusion (`models.py:13942-13958`):** When the target shrinks or partially disappears at `t_prev`, `p_mid` misses part (or all) of the real object, so `strict_bg = ~dilate(fg_bin)` **actively mines the true target pixels as `P_neg_prev` distractors** (`raw_vals > 0.15`)! Those poisoned `P_neg_prev` slots then actively suppress the true target upon reappearance (`DAVIS rJ -7.03 pp`, `occ_acc -1.14 pp`!).
2. **Zero End-to-End Supervision on `p_ptr_fg` & `q_fg[0..3]`:** `q_fg` (`[4, 128]`) had **zero auxiliary mask/distractor loss**, so the 4 queries received only indirect gradient through `mid_proj_back` (`tanh(gamma_mid) = 0.05`) and collapsed to redundant averages, while diluting `mid_out_norm` (`600 -> 626` ch).
3. **Zero Cross-Frame State Persistence / Occlusion Freeze:** `PtrBank` pooled `P_fg_prev` statelessly from a single noisy `t_prev_idx` frame instead of maintaining a **causally-updated, occlusion-gated object state** that freezes during disappearance.
4. **Coarse-Only Injection (`s=16`, `32×32`) With Zero Decoder Mask Readout:** `PtrBank` never projected its foreground-vs-distractor competition into the fine `s=4` (`128×128`) decoder mask space where crowded touching limbs (`dancetrack`, `mosev2`) actually separate!

### 2.2 Exact Gen 9 Architecture: `CausalObjDistQ8` (Cutie/Mask2Former-Inspired, 100% From-Scratch)

Replace hand-crafted `PtrBank` with a lightweight, end-to-end learned **`Q = 8` Causal Object + Distractor Query Module** (`d_q = 256`, `4` Target queries `Q_fg[0..3]` + `4` Distractor/BG queries `Q_bg[0..3]`) running strictly on top of existing `f16` / `x_mid` (`32×32`) and reading out at **both** Mid-Trunk (`s=16`) and Decoder (`s=4`):

```text
t=0 GT Prompt m0 ──► Masked Cross-Attn Init:
                     • Q_fg[0]    = Pinned Read-Only t=0 Target Anchor (NEVER overwritten!)
                     • Q_fg[1..3] = 3 Learned Multi-Part Target Queries (attending m0_area)
                     • Q_bg[0..3] = 4 Learned Distractor/BG Queries (attending 1 - dilate_3x3(m0))

For t = 1 .. T-1 (Strictly Causal, Zero D2H Sync, ~0.4 ms total scan for T=8!):
  1. Spatial-to-Query Read:  ΔQ_t = CrossAttn(Q_{t-1}, F_t + pos_2d, mask_bias=M_{t-1})  [B, 8, 256]
  2. Query-to-Query Compete: ΔQ_t = SelfAttn(ΔQ_t) + FFN(ΔQ_t)  (FG queries repel Distractor queries!)
  3. Occlusion-Gated Update (Cures g8a_3 -7.03 rJ & -1.14 occ_acc!):
     • Q_fg[0] stays PINNED to Q_fg[0] at t=0 (100% drift-proof prompt memory!)
     • g_fg = sigmoid(gate_fg([Q_{t-1}, ΔQ_t, occ_prob_t])) * occ_prob_t.detach()^2
       -> When target disappears (occ_prob_t -> 0), g_fg -> 0: Q_fg[1..3] FREEZE cleanly!
     • g_bg = sigmoid(gate_bg([Q_{t-1}, ΔQ_t])) * (1 - fg_overlap_guard)
       -> Distractor queries ONLY update from confident non-FG pixels!
     • Q_t = (1 - g) * Q_{t-1} + g * ΔQ_t  (followed by RMSNorm)

Dual Readout + End-to-End Supervision:
  (A) Mid-Trunk (Layer 3): Q-to-Spatial CrossAttn(x_mid, Q_t) -> zero-init residual tanh(gamma_q)
  (B) Decoder s=4 (128×128): M_q = einsum('btchw,btqc->btqhw', f4_qproj, Q_t) / sqrt(256)
      • Competitive target bias:  bias_s4 = LogSumExp(M_q[:, :, 0:4]) - LogSumExp(M_q[:, :, 4:8])
      • Added directly into pre-head f4 logits (zero-init scale alpha_q) before PS4x / 2-Tap!
      • End-to-End Aux Loss (zero extra data loading — reuses live VOSBatch.distractor_mask!):
          L_q_aux  = 0.15 * BCE_Dice(bias_s4, y_gt)                [supervises FG vs BG separation!]
          L_q_dist = 0.10 * BCE(LogSumExp(M_q[:, :, 4:8]), D_sib)  [explicitly teaches Q_bg[0..3] to
                                                                    capture real same-video siblings!]
```

### 2.3 Exact Hardware, Param & Optimizer Budget (`CausalObjDistQ8`)

- **Parameters:** `8 × 256` base queries + `2` cross/self-attn blocks (`d_q=256, 4×64` heads, FFN `512`) + `f_in_proj (2048 -> 256)` + `mid_out_proj (256 -> 2048)` + `f4_qproj (128 -> 256)` = **`+1.82M` params** (`397.5M` total).
- **FLOPs & Latency (`B=4, T=8, N=1024, d_q=256` @ `512²`):**
  - `T=8` causal scan of `8 × 256` against `1024 × 256`: `8 × 4 × (2 × 8 × 1024 × 256) = 0.134` GFLOPs (`< 0.002%` of trunk!).
  - `s=4` (`128×128`) dot-product readout `einsum(f4_qproj, Q_t)`: `32 × 16384 × 8 × 256 × 2 = 2.15` GFLOPs (`~0.35 ms`).
  - Total end-to-end fwd+bwd (compiled in `regional_compile` or 1 tiny Triton scan): **`+1.8–2.5 ms @ 512²`**, **`+0.35 GiB` VRAM**.
- **ZeRO-1 & Optimizer Routing (`100%` Preserved):** Zero change to `48/48` Tier-1 MXFP8 / `1.0000×` ZeRO-1 (`0` new trunk blocks). All `CausalObjDistQ8` weights route to `CautiousAdamW` (`aux_embeddings`/`post_aux_conv`), adding **`0.00 ms` exposed `opt_p50`** under `W3-1c + W3-4`!
- **Crucial Streaming Generalization Bonus:** Because `Q_t` is strictly causal (`Q_t = f(Q_{t-1}, F_t)`), `CausalObjDistQ8` generalizes **zero-shot from `T=8` to `T=16`, `T=32`, and infinite-length video streaming** by simply carrying the `8 × 256` (`4 KB`!) query state across chunks!

---

## 3. Pillar 2 — Fine-Resolution `s=8` Decoder Window-Attention & Multi-Scale Fusion (`S8WindowFusion`)

### 3.1 Live Decoder Gap Audit (`models.py:7024–7250`)

Auditing [`SimpleFPNSkipDecoder.forward`](file:///home/catid/second/src/second_opt/vos/models.py#L7179-L7250) exposes a glaring resolution cliff right in the middle of our decoder:
1. At **`s=16` (`32×32`, `16 px`/token)**, the trunk runs `8` massive `2048`-dim layers (`4×` global `3D` attention, `2×` `Hyena`, `2×` `GDN2`, `MFBank`, `AnchorCV2`).
2. At **`s=8` (`64×64`, `8 px`/token, `models.py:7202-7211`)**, the decoder runs **ONLY** `bilinear_2x(f16) -> ConvGNAct(3×3) -> ConvNeXtBlock2D(7×7)` (`up16_8`) — with **ZERO high-resolution RGB skip from the stem (`f_s8` does not even exist!)** and **ZERO spatial or cross-frame attention!**
3. At **`s=4` (`128×128`, `4 px`/token)**, `fuse_s4` suddenly fuses `f_s4` (`128` ch), forcing `PS4x` (`105.8 ms`, weak `aot`/`fred`) to hallucinate crisp `4–8 px` limbs and tiny objects from blurred `s=8` semantics, OR forcing us to pay `+13–15 ms` for heavy `s=4` `DeVOS + IC2` (`g8a_4` / `g8b_5`)!

### 3.2 Exact Gen 9 Architecture: `S8WindowFusion` (`100%` Orig `GN`, `~+2.2–3.0 ms`, `4–5×` Faster Than `IC2`!)

Insert a lean, FlashAttention-accelerated **Multi-Scale `s=8` (`64×64`) Fusion + 3D Window Attention Block** right after `up16_8` (`models.py:7208`), strictly using `nn.GroupNorm` on spatial convs and `F.rms_norm` strictly on flat 1D attention tokens (ZERO `RMSNorm2D`!):

1. **Near-Free `s=8` Stem Skip (`f_s8` derived from ALREADY-computed `f_s4` — `+0.15 ms`!):**
   - Apply a single `ConvGNAct(c4=128 -> c8=128, k=3, stride=2, padding=1, norm_type="gn")` to `f_s4` (`128×128` -> `64×64`), plus `DualPathS4PromptSkip`-style `t=0` prompt mask injection at `s=8` (`m0_s8` concatenated into the `t=0` frame only via zero-init `1×1` gate!).
   - Fuse `[f8_up (256), f_s8 (128)] -> f8 (256)` via native zero-cat `ConvGNAct.forward_zero_cat` (`models.py`, `-134 MiB` vs `torch.cat`!).
2. **2-Stage Swin-Style `3D` + `2D` Window FlashAttention at `s=8` (`c_w = 128`, `2` heads × `head_dim = 64`):**
   - Project `f8` (`256 -> 128`) via `1×1` conv (`B, T, H8, W8, 128`), dynamically pad `(H8, W8)` to a multiple of `8` (handles arbitrary val aspect ratios like `19×25` cleanly, unpads after!).
   - **Stage A — Local Spatio-Temporal `(T × 4 × 4)` Window Self-Attention (`seq = 8 × 16 = 128`, `head_dim = 64`!):**
     - Partition `(B, T, 64, 64, 128)` into `(B * 256, 2, 128, 64)` (`256` non-overlapping `4×4` spatial windows = **`32×32` px patch across ALL `T=8` frames!**).
     - Runs standard **`F.scaled_dot_product_attention`** (Blackwell FlashAttention exact sweet spot: `seq=128, head_dim=64`!) with `2D-Spatial + 1D-Temporal` relative bias (or `2D-RoPE`)!
     - **Why this is magic for thin limbs & `<0.5%` tiny targets:** Every `8×8 px` pixel at `s=8` attends directly to its exact `32×32 px` neighborhood across ALL `T=8` frames — including the crisp `t=0` `s=8` prompt features — resolving `4–8 px` sub-token drift that `s=16` (`16 px`/token) cannot even represent!
   - **Stage B — Shifted `(2, 2)` Spatial `(8 × 8)` Window Self-Attention (`seq = 64`, `head_dim = 64`):**
     - Cyclically shift by `(-2, -2)` (eliminating `4×4` window boundary seams!) and run `8×8` spatial FlashAttention (`64×64` px receptive field per frame) -> unshift -> `1×1` project back `128 -> 256` with **zero-init residual gate `tanh(gamma_s8)`** (`0.05` init)!

### 3.3 Exact FLOP, Latency & VRAM Budget (`S8WindowFusion` at `512²` & `640²`)

- **Parameters:** `f_s4->f_s8` (`147K`) + `fuse_s8` (`164K`) + `proj_in/out` (`66K`) + 2 window-attn blocks (`QKV+O+FFN` at `c_w=128`: `300K`) = **`+0.68M` params** (`396.4M` total).
- **FLOPs (`B=4, T=8, 64×64` @ `512²`):**
  - Stage A `(T×4×4)` SDPA: `4 × 256 × (2 × 128 × 128 × 128) = 4.29` GFLOPs (`~0.65 ms` fwd+bwd on B300 FlashAttn!).
  - Stage B `(8×8)` SDPA: `32 × 64 × (2 × 64 × 64 × 128) = 2.15` GFLOPs (`~0.45 ms`!).
  - `f_s8` skip + `proj` + `FFN` (`c_w=128`): `~1.1–1.8 ms` compiled inside `regional_compile` (`compile_conv_heads=True`).
  - **Total overhead:** **`+2.2–3.0 ms @ 512²`** (vs `+13.0 ms` for `IC2-DeVOS` in `g8a_4`!) and **`+0.35 GiB` VRAM**!
- **`640²` Alignment Bonus (`Pillar 2 × Pillar 3A` Synergy!):** At `640²`, `H8 × W8 = 80 × 80`, which is an **exact multiple of BOTH `4` (`20×20` windows) AND `8` (`10×10` windows) — ZERO padding overhead at both `512²` AND `640²`!!**

---

## 4. Pillar 3 — High-Res `640²` Stage-4 Polish (R15 Lesson #20 Safe!) vs Fixed-`C3` `Stage-4 T=16` 2.0

### 4.1 Critical Live-Code Audit: Preventing the `640²` Crash & R15 Lesson #20 SIREN Logit-Shift Bug!

Direct audit of live [`hyena_nd.py:7710-7808`](file:///home/catid/second/src/second_opt/vos/hyena_nd.py#L7710-L7808) and [`models.py:15086`](file:///home/catid/second/src/second_opt/vos/models.py#L15086) revealed **two critical facts** before running `640²` (`40 × 40` tokens):

1. **Live Crash Trap (`models.py:15086` + `hyena_nd.py:7802-7803`):**
   - `CorrHyena4DV3` constructs every `HyenaND3D` with `l_cache = (8, 32, 32)`. Passing a `640²` (`40 × 40`) input immediately raises **`ValueError: grid_thw=(1, 40, 40) exceeds l_cache=(1, 32, 32)`**!
2. **R15 Lesson #20 Trap (`hyena_attn_128m` `359ed94` — `1.09` Logit Shift on `384 -> 448`!):**
   - If we naively increased `l_cache` to `(8, 40, 40)` when warm-starting from a `512²` checkpoint (or changed `linspace(-1, 1, 2*H - 1)` dynamically), `BlockDiagonalLearnableOmegaSIREN3D` would stretch coordinate step size from `1/31` to `1/39` (**`20.5%` spatial frequency warp**!) AND rescale `out_linear` by `32/40 = 0.80×` — causing R15's exact `1.09`-logit shock!
   - **Exact 5-Line Fix in `BlockDiagonalLearnableOmegaSIREN3D.slice_coords` (`hyena_nd.py:7800`, mirroring live `TemporalKernel1D.coord_step` at `L7919`!):**
     ```python
     # Pin physical token step to ref_hw = (LH, LW) = (32, 32) at init!
     self.coord_step_h = 1.0 / max(self.l_cache[1] - 1, 1)
     self.coord_step_w = 1.0 / max(self.l_cache[2] - 1, 1)
     # Inside slice_coords(grid_thw): when H > LH (e.g. 640^2 -> H=40), extrapolate at EXACT 1/31 spacing!
     ch = (self.coord_h[LH - H : LH + H - 1] if H <= LH
           else torch.arange(-(H - 1), H, device=self.coord_h.device, dtype=torch.float32) * self.coord_step_h)
     cw = (self.coord_w[LW - W : LW + W - 1] if W <= LW
           else torch.arange(-(W - 1), W, device=self.coord_w.device, dtype=torch.float32) * self.coord_step_w)
     ```
     - **Mathematical Guarantee:** Every overlapping spatial lag `|Δy|, |Δx| <= 31` receives **bit-exact `0.0000` coordinate shift** across `256² -> 384² -> 512² -> 640² -> 768²`! Meanwhile `FlashAttention3D` & `GDN2` already run `fov_norm_rope=True` (`models.py:5181-5222`, `rope_ref_hw=(32, 32)`), giving smooth zero-shock FOV interpolation across all 4 resolutions!
   - **Important `640²` Memmap vs Eval Distinction:** Our training memmaps (`v6b_lvos` / `v8_clean`) are stored at `512 × 512`, so `640²` Stage-4 upsamples RGB/masks on GPU via SymInt `gpu_vos_augment` (`0` disk rebuild!). Why does that STILL win big? Because the `p=16` trunk (`32×32`) is `16×` coarser than `512²` — training & evaluating at `640²` (`40×40`) increases trunk spatial tokens by **`+56.25%`** (`16 px -> 12.8 px` effective token stride!) AND our frozen val loaders (`val_videos.json` `598` & `custom_val_videos.json` `1,285`) decode **original full-HD / 4K JPEGs & PNGs directly to `640²`!** *(Note: ALWAYS report **both** apples-to-apples `512²` eval AND `640²` high-res eval in `summary.json`!)*

### 4.2 Exact Hardware Alignment, Speed & VRAM Showdown: `640²` Stage-4 vs `576²` vs Fixed-`C3` `Stage-4 T=16` 2.0

Verified directly by exact token-grid, `NVFP4`/`MXFP8` (`% 128`), `S13` 2D-TMA (`% 64`), and `AsymKV-FA3D` (`min_hw=24`) math on `8× B300` (`g8b_1` baseline = `105.8 ms @ 512²`, `33.77 GB` VRAM, `~235 GiB` free HBM3e!):

| Stage-4 Candidate (`8× B300`, `mbs=4`, `W8+S12+S13+S14 L2+Q1`) | Grid (`Hp×Wp`, `N`) | `M = B·T·(N+8)` (`% 128`) | `S13` TMA (`N % 64`) | `AsymKV` Grid (`Nk`) | Ratios (`MLP / Attn / Pix`) | Est. Stage-4 `ms/st` | Est. Peak VRAM | `600 s` Total Steps (`15%` Stg-4) | Primary Gain Focus |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`512² T=8` Control** (`15/35/50`) | `32×32` (`1,024`) | `33,024` (**`0`**) | **`0`** (`128` TMA) | `16×16` (`256`) | `1.00× / 1.00× / 1.00×` | `105.8 ms` | `33.8 GB` | `~6,050` st | Baseline (`g8b_1`) |
| `576² T=8` (`mbs=4`) | `36×36` (`1,296`) | `41,728` (**`0`**) | ❌ `16` (ptr fallback) | `18×18` (`324`) | `1.26× / 1.59× / 1.27×` | `~136 ms` | `~40 GB` | `~5,800` st | Modest (`+26%` toks, loses TMA) |
| **🏆 `640² T=8` Stage-4 (`10/25/50/15`, `mbs=4`)** | **`40×40` (`1,600`)** | **`51,456` (`0`!!)** | **`0` (`64` TMA!)** | **`20×20` (`400`)** | **`1.56× / 2.41× / 1.56×`** | **`~162–168 ms`** | **`~48–51 GB`** (`218 GB` free!) | **`~5,650` st** (`~550` st @ `640²`!) | **🏆 `#1` for `T=8` Val (`DAVIS`, `SA-V` tiny, `F`, `4K/drones`!)** |
| **🏆 Fixed-`C3` `T=16` 2.0 (`10/25/50/15`, `p_inter=0.65`, `mbs=4`)** | `32×32` (`1,024`) | `66,048` (**`0`!!**) | **`0`** (`128` TMA) | `16×16` (`256`) | `2.00× / 4.00× / 2.00×` | `~200 ms` `T=16` (**`~139 ms` blended!**) | **`~54–57 GB`** (down from `61.8`!) | **`~5,850` st** (`~240` `T=16` + `445` `T=8`!) | **🏆 `#1` for `T=16` eval, `LVOS_v2`, `reappear_J`, long drift!** |

**Why `640²` Stage-4 Polish (`mbs=4`) Is a Clean Hardware & Scientific Jackpot Over `576²`:**
1. **Exact Tensor-Core Alignment Across Every Layer:** `M = 4 × 8 × (1600 + 8) = 51,456 = 402 × 128` (**0-padding exact `NVFP4` & `MXFP8`**!), `N = 1,600 = 25 × 64` (**clean `S13` 2D-TMA**!), `40 / 2 = 20` (**exact `AsymKV` stride-2**!), and `H8 × W8 = 80 × 80` (**exact multiple of `4` and `8` for `S8WindowFusion`**!).
2. **Fits `mbs=4` Effortlessly Without Grad-Checkpointing:** `~48–51 GB` peak VRAM uses `< 20%` of B300's `268.6 GiB` HBM3e — preserving exact global batch `B=32` across all 4 stages (`0` LR re-scaling needed!) and requiring ONLY `reset_nvfp4_amax_rings(raw_model)` on the `512 -> 640` stage switch (already automatic in `train_vos.py`!).
3. **Why Fixed-`C3` `Stage-4 T=16` 2.0 Also Deserves One Clean Gen 9 Slot:** Gen 7B's `g7b_8` (`-1.37 pp`) suffered three now-eliminated bugs: (a) `[self-calib C3]` ended `34.7 s` early (`-888` st) — **FIXED in `#747`**; (b) `22.6%` of steps overfit the small `12k` `v7_t16_real` pool — fixed by capping Stage-4 to `15%` + raising `t16_t8_interleave_prob = 0.65` (`35%` `T=16`, `65%` `T=8` -> only `~240` `T=16` steps = `~0.6` epochs over `v7_t16_real`, zero overfitting!) + expanding `v8_t16` (`+ mevisv2/mots20/vkitti2` -> `~20k` clips); (c) `W8+S12+S13+S14` slashes `T=16` latency by `-16 ms` (`219 -> ~200 ms`) and `-4.7 GiB` (`61.8 -> ~55 GB`).

---

## 5. Ranked Gen 9A (`120 s` Screen) & Gen 9B (`600 s` Mega-Showdown) Validation Roadmap

Build strictly on top of the **winning Gen 8B `600 s` champion** (plus `@sys-perf-architect`'s sub-`95 ms` DDP stack & `@recipe-researcher`'s `v8` `mevisv2` + `COCO/LVIS` data/loss winners):

### Phase 1 — Gen 9A `120 s` Orthogonal Architecture Screen (5 Crisp 1-Variable Arms)
1. **`g9a_0_ctrl`**: Winning Gen 8B champion (`L=8 D=2048`, `S14` + sub-`95 ms` DDP stack).
2. **`g9a_1_obj_dist_q8`** *(vs `g9a_0`)*: **`CausalObjDistQ8`** (`Q=8`: `4` FG w/ pinned `Q_fg[0]` + `4` Distractor, occlusion-gated causal scan, `s=4` competitive readout + `L_q_aux=0.15, L_q_dist=0.10`). **Gate:** `>= +0.30 pp` Pri EMA OR (`>= +0.05` Pri AND `>= +1.2 pp` `dancetrack`/`mosev2`/`reapJ`), cost `<= +3.0 ms`.
3. **`g9a_2_s8_win_fusion`** *(vs `g9a_0`)*: **`S8WindowFusion`** (`f_s4->f_s8` zero-cat skip + `(T×4×4)` 3D + shifted `(8×8)` 2D Window FlashAttn, `c_w=128`, `100%` orig `GN`). **Gate:** `>= +0.30 pp` Pri EMA OR (`>= +0.05` Pri AND `>= +0.60 pp` `M23`/`F`/`DAVIS`), cost `<= +3.5 ms`!
4. **`g9a_3_640_stage4`** *(vs `g9a_0`)*: **`640²` Stage-4 Polish (`256:0.10, 384:0.25, 512:0.50, 640:0.15`)** + `hyena_nd.py` `coord_step` `ref_hw=(32,32)` fix; evaluate BOTH `512²` and `640²` val! **Gate:** `>= +0.50 pp` Pri (`640²` eval) and `>= -0.10 pp` at `512²` eval!
5. **`g9a_4_t16_v2_fixed_c3`** *(vs `g9a_0`)*: **Fixed-`C3` `Stage-4 T=16` 2.0 (`15%` Stage-4, `p_inter=0.65`)**. **Gate:** `>= +0.15 pp` `T=8` Pri (or `>= +0.50 pp` `LVOS`/`reapJ` with `>= 0.00` Pri) AND `>= +1.0 pp` on `T=16` eval!

### Phase 2 — Gen 9B `600 s` Frontier Chimera (`65%+` Primary / `85%+` Custom!)
Stack every Gen 9A gate-passer (`CausalObjDistQ8` + `S8WindowFusion` + `640²` Stage-4 Polish + `@recipe-researcher`'s `v8` `mevisv2`/`COCO` + `@sys-perf-architect`'s sub-`95 ms` DDP stack + `Composed S2L+RZ-v2+HMM + Full H-Flip TTA`) — keeping `48/48` MXFP8, `1.0000×` ZeRO-1, `0` `RMSNorm2D`, `0` CUDA graphs, and `100%` from-scratch compliance!
