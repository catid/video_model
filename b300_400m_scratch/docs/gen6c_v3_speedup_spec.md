# Gen 6C Systems & Kernel Speedup Spec: Eliminating the `corr4d_v3` (+24.5 ms), `MVANetROIRefiner` (+8.6 ms), and `GDN2` Overhead on 8× NVIDIA B300

> **Author:** `sys-perf-architect` (CPU-only static code, FLOP, stride & HBM audit — zero GPU runs, zero code edits)  
> **Target Hardware:** 8× NVIDIA B300 (`sm_103`, `268.6 GiB` HBM3e, `~8 TB/s` peak / `~5.5 TB/s` sustained HBM, `148` SMs, `~1,400 TFLOPS` BF16 TC / `~2,800 TFLOPS` MXFP8 TC)  
> **Target Shape (Training Flagship):** `B=4, T=8` (`BT=32`), `H=W=512`, patch stride `16` (`Hp=Wp=32`, `N=1,024`), `s4` (`H4=W4=128`, `N4=16,384`), `s2` (`H2=W2=256`), `MXFP8` `48/48` trunk GEMMs  
> **Baselines (`#511` Gen 6 Gate, `8× B300`, `512² MXFP8`):**
> - `corr4d_v2_2048_l8_1to3` (`nos8`, `hyb_v2`): **`220.4 ms min / 233.0 ms p50`**, `opt 5.69 min / 6.22 p50`, `55.32 GB`
> - `corr4d_v3_2048_l8_1to3` (`MFBank + Mot + CutieDRM + PointRend`): **`244.9 ms min / 263.0 ms p50`** (**`+24.5 ms min / +30.0 ms p50`**, `+2.63 GB` → `57.95 GB`)
> - `corr4d_v3_2048_l8_roi` (`+MVANetROIRefiner`): **`253.5 ms min / 266.0 ms p50`** (**`+8.6 ms min`** over `v3`, `+0.42 GB` → `58.37 GB`)
> - `corrgdn2_v3_2048_l8` (`2H:2GDN2:4A` + full `v3`): **`232.5 ms min / 243.4 ms p50`** (**`-12.4 ms min / -19.6 ms p50` faster than `corr4d_v3`!**)

---

## Executive Summary

### 1. Exact Attribution of the `+24.5 ms` (`+30.0 ms p50`) `corr4d_v3` Delta & `+8.6 ms` ROI Delta

Every trunk GEMM on `corr4d_v3` and `corrgdn2_v3` is already **100% MXFP8 (`48/48` matrices)**. The `+24.5 ms` `v3` slowdown is **not compute-bound** — the four new `v3` modules add `< 220 GF` (`< 0.16 ms` of B300 BF16 Tensor Core math!), yet they trigger **`> 8.0 GB` of unnecessary eager HBM traffic** (non-contiguous `2049`-stride softmax clones, `268 MB` `s4` intermediates, `537 MB` `torch.where` masked `amax` temporaries) and **`~190` tiny Python/CUDA micro-kernel launches** per step.

| Component (`file:lines`) | Added FLOPs (fwd+bwd) | Eager HBM Traffic (fwd+bwd) | Est. Current Cost (`ms/st`) | Extra Peak VRAM | Primary Bottleneck |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1. `SelfBootstrappedMultiFrameBank`** (`models.py:9196-9337`) | `103.1 GF` (`0.07 ms`) | **`~4.28 GB`** | **`7.0–9.0 ms`** | `+0.80 GB` | Materialized `[32,1024,2048]` `cos_sim` + odd-`2049` `cat` + 2× non-contiguous `bmm` clones (`268 MB`) + 2× `where/amax` (`537 MB`) |
| **2a. `CutieDRMSlotModule.compute_s4_competition`** (`models.py:9704-9713`) | `116.0 GF` (`0.08 ms`) | **`~3.24 GB`** | **`5.0–7.0 ms`** | `+0.80 GB` | Materializes `e_raw` (`268.4 MB`) + `F.normalize` (`268.4 MB`) + `bmm` + full bwd at `128×128` just to emit a `1.0 MB` scalar map |
| **2b. `2× CutieDRMLayer` + `SAMURAIMotionGate`** (`models.py:9091-9702`) | `~32.4 GF` (`0.02 ms`) | `~0.45 GB` | **`4.0–5.5 ms`** | `+0.40 GB` | `~90` tiny CUDA launches on `(32,16,256)`/`(32,1024,256)` + `7`-step Python `for t in range(1, T)` scalar loop (`~70` tiny ops) |
| **3a. `PointRendHead`** (`models.py:9716-9860`) | `~8.4 GF` (`0.01 ms`) | `~0.30 GB` | **`3.0–4.5 ms`** | `+0.20 GB` | `6×` separate `F.grid_sample` (`3072` cand + `5× 1024` pts) + `torch.cat` (`197` unaligned ch) + `2×` atomic `grid_sample_backward` |
| **Misc (`MidTrunkV3` `600→2048` BF16 + `aux_conv_normuon` `+18` tensors + DDP)** | `~60 GF` (`0.04 ms`) | `~0.25 GB` | **`1.5–2.5 ms`** | `+0.43 GB` | `mid_proj_back (600→2048)` non-32-aligned BF16 (`~0.18 ms`), `opt_aux` `1.40→2.33 ms` (mostly hidden), `+2.4M` DDP allreduce |
| **Sum: `corr4d_v3` vs `corr4d_v2_nos8`** | `~320 GF` | **`~8.52 GB`** | **`20.5–28.5 ms`** | **`+2.63 GB`** | Matches observed **`+24.5 ms min / +30.0 ms p50`** (`#511`) |
| **3b. `MVANetROIRefiner`** (`models.py:9862-10012`, optional ROI model) | `~145 GF` (`0.10 ms`) | **`~1.65 GB`** + **atomic storm** | **`7.5–9.5 ms`** | **`+0.42 GB`** | Eager `[32,1024,1024]` `cos/softmax/where` (`~3.5–4.5 ms`) + **`grid_sample_backward` `256×–1,024×` atomic collision storm (`512² → 32²`, `~3.5–4.5 ms`)** |

### 2. Ranked Priority List (Ordered by `ms/st` Saved per Implementation Effort)

All optimizations below are **100% mathematically equivalent (zero accuracy regression)** unless explicitly tagged `[Optional Ablation]`.

| Priority | Target & Fix Name | Exact File / Lines | Est. LOC | Est. Savings (`ms/st`) | Peak VRAM Saved | Applies If Gen 6B Winner Includes |
| :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| **P0-1** | **ROI Anchor CV Reuse:** drop-in `triton_anchor_cost_volume_v2` in `MVANetROIRefiner` | `models.py:9979-9995` | **`~8 LOC`** | **`-3.0 to -3.5 ms`** | `-0.30 GB` | `MVANetROIRefiner` (`v3_roi`) |
| **P0-2** | **Regional Compile:** `torch.compile(dynamic=False)` on `cutie_drm` layers + `motion_gate` | `models.py:9091-9702`, `10280+` | **`~4–10 LOC`** | **`-2.5 to -4.0 ms`** | `-0.10 GB` | `CutieDRM` / `SAMURAIMotionGate` |
| **P0-3** | **Fused Flash `triton_mf_bank_flash_v1`:** zero-copy indirect `[t_prev, t_best]` Flash matching + inline `z_dust` + analytic `dw_prev/dw_best` | `corr_kernels.py` + `models.py:9283-9329` | `~180 LOC` | **`-6.0 to -7.8 ms`** | **`-0.80 GB`** | `SelfBootstrappedMultiFrameBank` |
| **P0-4** | **Fused `triton_drm_s4_competition_v1`:** fuse `f4_proj (128→256)` + L2-norm + `q_s` dot + `amax/softplus` (zero `268 MB` buffer!) | `corr_kernels.py` + `models.py:9704-9713` | `~140 LOC` (`~85` lite) | **`-4.2 to -5.5 ms`** (`-2.5–3.5` lite) | **`-0.75 GB`** | `CutieDRM` (`compute_s4_competition`) |
| **P1-1** | **Zero-Atomic `triton_roi_inverse_splat_v1`:** register affine `inv_grid` + inverted zero-atomic ROI backward | `corr_kernels.py` + `models.py:10000-10011` | `~85 LOC` | **`-3.0 to -4.0 ms`** | `-0.10 GB` | `MVANetROIRefiner` (`v3_roi`) |
| **P1-2** | **Fused 5-Tensor `triton_pointrend_sample_v1`:** single bilinear gather (`f2, f4, rgb, sobel, coarse`), `f2/f4`-only bwd | `corr_kernels.py` + `models.py:9758-9794` | `~110 LOC` | **`-2.0 to -3.0 ms`** | `-0.08 GB` | `PointRendHead` |
| **P2-1** | **`GDN2` Kernel Retiling (`gdn2.py`):** 2D `(BLOCK_N=4, BLOCK_H=4)` `qkv_prep` & `out_norm_skip` + `BLOCK_N=16` scan bwd + compiled gate/salience prologue | `gdn2.py:100-548, 789-1091, 1358-1381` | `~110 LOC` | **`-2.0 to -3.5 ms` @ `T=8`** **`(-5.0 to -8.5 ms` @ `T=16`!)** | `-0.05 GB` | `FrameChunkGatedDeltaNet2` (`corrgdn2_v3`, especially `T=12/16`) |
| **Opt** | **`[Optional Ablation]` `s4 → s8` Competition Downscale:** run `compute_s4_competition` at `64×64` + bilinear upsample to `128×128` | `models.py:9704-9713` | `~10 LOC` | **`-4.5 to -6.0 ms`** | `-0.80 GB` | Only if Gen 6B confirms `s8` parity |

### 3. Projected Post-Fusion Step Times (8× B300, `512² MXFP8`)

| Candidate Architecture | Gen 6 Gate (`#511`) `min / p50` | After P0+P1 (+P2 for GDN2) `min / p50` | Net Speedup | Extra Steps in `600 s` | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`corr4d_v3` (full)** | `244.9 / 263.0 ms` | **`~225–230 / ~240–246 ms`** | **`-14.7 to -20.3 ms` (`+7–9%`)** | `+160–210` steps | `~56.2 GB` (`-1.7 GB`) |
| **`corr4d_v3_roi` (full + ROI)** | `253.5 / 266.0 ms` | **`~227–233 / ~242–248 ms`** | **`-20.7 to -27.8 ms` (`+10–12%`)** | `+220–290` steps | `~56.3 GB` (`-2.1 GB`) |
| **`corrgdn2_v3` (`2H:2GDN2:4A` + v3)** | `232.5 / 243.4 ms` | **`~209–216 / ~220–227 ms`** | **`-16.7 to -23.8 ms` (`+8–11%`)** | **`+200–275` steps** | `~55.9 GB` (`-1.8 GB`) |

> **Headline:** After applying P0+P1+P2, **`corrgdn2_v3` (`~209–216 ms min / ~220–227 ms p50`) runs FASTER than `corr4d_v2_nos8` (`220.4 min / 233.0 p50`)** while retaining ALL four Gen 6 v3 architectural upgrades!

---

## §1. `SelfBootstrappedMultiFrameBank` (`models.py:9196-9337`) — Save `6.0–7.8 ms/st` & `0.80 GB` (P0-3)

### 1.1 Exact Root-Cause Forensic Audit

At `B=4, T=8` (`BT=32`), `N=1,024`, `2N=2,048`, `c_mf=128`:
1. **Redundant FP32 normalization + 3 full bank gather/cat copies (`models.py:9249, 9288-9299`):**
   - `phi_mid_n` (`models.py:9415`) is sliced `[:128]` and re-normalized in FP32 (`16.8 MB` read+write). (Note: re-normalizing the 128-ch slice IS mathematically required because the 256-ch vector has unit norm, not its first 128 channels — so keep the normalization, **but do it in BF16/fused or keep the 16.8 MB cheap** while eliminating the downstream `k_prev`/`k_best`/`k_bank` copies!)
   - `torch.gather(phi_mf_d, 1, idx_k_prev)` (`8.4 MB`), `torch.gather(phi_mf_d, 1, idx_k_best)` (`8.4 MB`), and `torch.cat([k_prev, k_best], dim=2)` (`16.8 MB`) materialize `33.6 MB` of redundant key copies (plus `m_prev`, `m_best`, `m_bank`).
2. **ODD `2049` Softmax Stride & Double Non-Contiguous `torch.bmm` Clones (`models.py:9303-9313`) — THE SMOKING GUN:**
   - `cos_sim = torch.bmm(q_bt, k_bank.transpose(1, 2))` materializes `[32, 1024, 2048]` BF16 = **`134.2 MB`** (saved for backward!).
   - `cos_sim * scale` allocates another **`134.2 MB`**.
   - `torch.cat([cos_sim * scale, dust_col], dim=-1)` allocates **`[32, 1024, 2049]` (`134.3 MB`)** with **odd innermost dimension `2049`**, breaking 16-byte vectorized loads inside cuDNN/ATen softmax!
   - `attn = attn_ext[..., :2048]` is **STRICTLY NON-CONTIGUOUS** (CPU-verified: `stride = (2049*1024, 2049, 1)`, `is_contiguous() == False`!). Both `torch.bmm(attn, m_bank_d)` (line `9312`) and `torch.bmm(attn, k_bank)` (line `9313`) require strided-batch contiguous rows, forcing PyTorch/cuBLAS to allocate and copy **`2 × 134.2 MB = 268.4 MB`** of contiguous clones (and repeat during backward)!
3. **2× Full-Tensor Masked `amax` (`models.py:9321-9322`):**
   - `torch.where(fg_b, cos_sim, neg_two).amax(dim=-1)` and `torch.where(fg_b, neg_two, cos_sim).amax(dim=-1)` allocate **TWO more `134.2 MB` buffers** (`268.4 MB` fwd + `268.4 MB` bwd masks = **`536.8 MB`** HBM traffic!).
4. **Total Traffic vs Compute:** Eager forward+backward moves **`~4.28 GB`** across HBM for only `103.1 GF` (`0.074 ms` Tensor Core time!) — **`51×` wasted memory traffic**.

### 1.2 Exact Kernel Design: `triton_mf_bank_flash_v1` (`src/second_opt/vos/corr_kernels.py`, `~180 LOC`)

Clone the already-proven `_anchor_cv_v2_fwd_fused_fw_kernel` / `_anchor_cv_v2_bwd_dq_kernel` / `_anchor_cv_v2_bwd_dk_kernel` skeleton (`corr_kernels.py:1026-1450`), with **four exact adaptations** for `SelfBootstrappedMultiFrameBank`:

1. **Zero `k_bank` / `m_bank` Gather Copies (Indirect Two-Half K-Loop):**
   - Pass **`phi_mf_d [B, T, N, C]`** (`C = 128`, exact power of 2!), **`m_mem [B, T, N, 2]`** (FP32, detached), **`t_prev_idx [B, T]`** (`int32`), **`t_best_idx [B, T]`** (`int32`), **`w_prev [B, T]`** (`fp32`), **`w_best [B, T]`** (`fp32`), `scale [1]`, `z_dust [1]`.
   - Grid: **`(cdiv(N, BLOCK_Q), B * T)`** with `BLOCK_Q = 64, BLOCK_K = 64, C = 128` (`num_warps=4, num_stages=3`; `16 × 32 = 512` CTAs = `3.46` full waves on B300's `148` SMs!).
   - Inside each CTA `(pid_q, bt)` where `b = bt // T, t = bt % T`:
     - Load `q_tile [64, 128]` ONCE into registers/SRAM.
     - Load scalar indices `tp = t_prev_idx[b, t]`, `tb = t_best_idx[b, t]`, and weights `wp = w_prev[b, t]`, `wb = w_best[b, t]`.
     - **Online dustbin softmax initialization (ZERO `2049` cat!):**
       ```python
       m_i = tl.full((BLOCK_Q,), z_dust_val, dtype=tl.float32)
       l_i = tl.full((BLOCK_Q,), 1.0, dtype=tl.float32)  # exp(z_dust - z_dust) = 1.0!
       acc_fw = tl.zeros((BLOCK_Q, 128), dtype=tl.float32)
       acc_pw_prev = tl.zeros((BLOCK_Q, 2), dtype=tl.float32)  # unweighted by w_prev!
       acc_pw_best = tl.zeros((BLOCK_Q, 2), dtype=tl.float32)  # unweighted by w_best!
       s_fg = tl.full((BLOCK_Q,), -2.0, dtype=tl.float32)
       s_bg = tl.full((BLOCK_Q,), -2.0, dtype=tl.float32)
       idx_fg = tl.full((BLOCK_Q,), -1, dtype=tl.int32)
       idx_bg = tl.full((BLOCK_Q,), -1, dtype=tl.int32)
       ```
     - Run two consecutive `N`-loops (`half = 0` using `t_ref = tp, w_h = wp, base_j = 0`, then `half = 1` using `t_ref = tb, w_h = wb, base_j = N`):
       - Load `k_tile = phi_mf_d[b, t_ref, k_offs, :]` (`[64, 128]` BF16) — **100% coalesced, zero gather/cat!**
       - `cos = tl.dot(q_tile, tl.trans(k_tile), input_precision=PREC)` (`[64, 64]` FP32).
       - `logits = cos * scale`.
       - Standard Flash online softmax update (`m_new = max(m_i, rowmax(logits))`, `alpha = exp(m_i - m_new)`, `p = exp(logits - m_new)`, rescale `l_i, acc_fw, acc_pw_prev, acc_pw_best`, accumulate `acc_fw += p @ k_tile`, and accumulate into `acc_pw_prev` for `half == 0` or `acc_pw_best` for `half == 1` using raw `m_raw = m_mem[b, t_ref, k_offs, 0:2]`).
       - Inline FG/BG argmax: `fg_k = (m_raw[:, 1] * w_h) > 0.05`. Update `(s_fg, idx_fg)` and `(s_bg, idx_bg)` with exact tie-safe index `base_j + k_offs` (`0..2N-1`).
     - Epilogue:
       - `inv_l = 1.0 / l_i`, `lse = m_i + tl.log(l_i)`, `p_dust = tl.exp(z_dust_val - lse)`.
       - Store `f_warp_mf = (acc_fw * inv_l[:, None]).to(BF16)`, `p_warp_prev = acc_pw_prev * inv_l[:, None]`, `p_warp_best = acc_pw_best * inv_l[:, None]`, `p_dust`, `s_fg`, `s_bg`, `lse`, `idx_fg`, `idx_bg`.
     - Outside the kernel (1 line):
       ```python
       p_warp_mf = w_prev_bt * p_warp_prev + w_best_bt * p_warp_best  # exact grad path into mid_occ_head!
       ```

2. **CRITICAL Autograd Correctness Detail — Exact `mid_occ_head` Gradient (`dw_prev`, `dw_best`) & Zero-Atomic `d_phi_mf`:**
   - Look closely at `models.py:9283-9297`: `m_mem` is detached, **but `w_prev = conf[t_prev]^2` and `w_best = conf[t_best]^2` MUST receive exact gradients to train `self.mid_occ_head`!**
   - Because `p_warp_mf = w_prev * p_warp_prev + w_best * p_warp_best` is computed outside (or saved as `p_warp_prev, p_warp_best` of `0.52 MB` each!), autograd gives **`dw_prev` and `dw_best` automatically with zero extra backward kernel work**, AND inside the backward kernel, the upstream gradient into `p_warp_prev` is `d_pw_prev = d_p_warp_mf * w_prev` and `d_pw_best = d_p_warp_mf * w_best`!
   - **Saved state for backward:** ONLY `(lse [B,T,N] fp32, idx_fg [B,T,N] i32, idx_bg [B,T,N] i32)` = **`0.39 MB`** (vs **`> 536 MB`** eager saved activations!).
   - **Backward (`2` zero-atomic Triton kernels + `2` `scatter_add_` on `8.4 MB`):**
     - `D_row[i] = sum_c (d_fw[i,c] * fw[i,c]) + sum_{m=0..1} (d_pw_prev[i,m] * pw_prev[i,m] + d_pw_best[i,m] * pw_best[i,m]) + d_pdust[i] * pdust[i]`.
     - **Kernel B1 (`_mf_bank_bwd_dq`):** Grid `(cdiv(N, 64), B * T)` — loops `half ∈ {0, 1}` over `k_tile`, recomputes `A = exp(cos * scale - lse)`, accumulates `dq [B, T, N, 128]`, partial `d_scale`, `d_zdust`, PLUS adds hard-max gradient `d_s_fg[i] * k[idx_fg[i]]` and `d_s_bg[i] * k[idx_bg[i]]` directly into `dq[i]` (exact match to `amax` backward!).
     - **Kernel B2 (`_mf_bank_bwd_dk`):** Grid `(cdiv(N, 64), 2 * B * T)` (`half = pid_y // (B*T)`!) — each CTA owns ONE contiguous `[64, 128]` key tile of EITHER `dk_prev[b, t]` (`half=0`) OR `dk_best[b, t]` (`half=1`), loops over `q_tile [64, 128]`, and writes **`dk_prev [B, T, N, 128]`** (`8.4 MB`) & **`dk_best [B, T, N, 128]`** (`8.4 MB`) with **ZERO ATOMICS**! (Also injects `d_s_fg`/`d_s_bg` whenever `idx_fg[q] == base_j + k` or `idx_bg[q] == base_j + k` — zero atomics!)
     - Final reduction in PyTorch (`< 0.03 ms` on `8.4 MB`):
       ```python
       d_phi = dq.clone()
       d_phi.scatter_add_(1, t_prev_idx.view(B, T, 1, 1).expand_as(dk_prev), dk_prev)
       d_phi.scatter_add_(1, t_best_idx.view(B, T, 1, 1).expand_as(dk_best), dk_best)
       ```
     - **Why `dk_prev`/`dk_best` + `scatter_add_` beats atomic writes into `d_phi`:** Multiple frames `t = 1..7` frequently pick the SAME `t_best = 0`, which would create `8×` FP32 atomic contention if written directly; writing contiguous `8.4 MB` buffers + 2 `scatter_add_` calls takes `< 0.03 ms` and is 100% deterministic!

- **Expected Performance:** HBM traffic drops **`4.28 GB → 0.084 GB` (`51×` reduction)**; runtime drops **`~7.0–9.0 ms → ~0.9–1.2 ms`** (**`-6.0 to -7.8 ms/st`**, **`-0.80 GB` VRAM**).

---

## §2. `CutieDRMSlotModule` (`compute_s4_competition` + `CutieDRMLayer`) & `SAMURAIMotionGate` (`models.py:9091-9714`) — Save `6.7–9.5 ms/st` & `0.85 GB` (P0-2 & P0-4)

### 2.1 Exact Root-Cause Forensic Audit

`CutieDRMSlotModule` splits cleanly into **two completely different bottlenecks**:

#### Bottleneck 2A: `compute_s4_competition` (`models.py:9704-9713`) — **`~5.0–7.0 ms`**, `+0.80 GB` VRAM!
```python
e_raw = self.f4_proj(f4)                                       # (32, 256, 128, 128) = 268.4 MB NHWC!
e_flat = F.normalize(e_raw, p=2.0, dim=1, eps=1e-6).flatten(2) # writes another 268.4 MB!
q_s = F.normalize(slots.reshape(BT, 16, 256), p=2.0, dim=-1)   # tiny (0.26 MB)
sim = (torch.bmm(q_s, e_flat) * 6.0).view(BT, 16, 128, 128)    # 16.8 MB
y_ram = sim[:, :8].amax(dim=1, keepdim=True)
y_drm = sim[:, 8:].amax(dim=1, keepdim=True)
return torch.tanh(self.gamma_slot) * (y_ram - F.softplus(y_drm))  # 1.0 MB!
```
- **Verified Stride Nuance:** On a `channels_last` `[32, 256, 128, 128]` tensor `e_raw`, `.flatten(2)` returns a **zero-copy col-major view** (`stride=(256*16384, 1, 256)` — no clone!). So the bottleneck is **NOT** a transpose copy — it is **materializing TWO `268.4 MB` tensors (`e_raw` and `e_flat`) in HBM across forward AND backward (`~3.24 GB` total HBM traffic!)** just to output a **`1.0 MB`** scalar map `[32, 1, 128, 128]`!
  - Forward HBM: `f4_proj` (`134 r + 268 w`) + `F.normalize` (`268 r + 268 w`, internal FP32 norm) + `bmm` (`268 r + 17 w`) + `amax/softplus/scale` (`~85`) = **`~1.29 GB`**.
  - Backward HBM: `bmm` bwd (`17 r + 268 w`) + `F.normalize` bwd (`537 r + 268 w`) + `f4_proj` bwd (`d_f4`: `268 r + 134 w`; `d_W`: `268 r + 134 r`) = **`~1.95 GB`**.
  - **Total: `~3.24 GB`** for only `116 GF` (`0.08 ms` TC compute)!

#### Bottleneck 2B: `2× CutieDRMLayer` (`models.py:9474-9580`) + `SAMURAIMotionGate` (`models.py:9091-9195`) — **`~4.0–5.5 ms`** Launch Overhead!
- `2` `CutieDRMLayer`s execute `~90` sequential tiny PyTorch/CUDA kernels on `(32, 16, 256)` and `(32, 1024, 256)` (`6× RMSNorm`, `14× 256×256 Linear`, `2× SDPA`, explicit `[32, 4, 16, 1024]` bias `matmul+softmax+matmul` in `s2p`, `ReLU²` MLP) — only `~32 GF` fwd+bwd (`0.02 ms` compute!), completely **CPU-dispatch & launch-latency bound**.
- `SAMURAIMotionGate` (`models.py:9163-9178`) runs a **7-iteration Python `for t in range(1, T)` loop** executing `~10` tiny `(4, 2)` tensor ops per step (`~70` tiny launches = **`~1.0–1.5 ms`** pure Python/launch overhead!).

### 2.2 Fix 2A (P0-4, Zero Accuracy Change): Fused Triton `triton_drm_s4_competition_v1` (`~140 LOC`, `-4.2 to -5.5 ms`, `-0.75 GB`)

Fuse the **ENTIRE** `compute_s4_competition` pipeline — **`f4_proj (128→256)` + `L2-normalize` + `dot(q_s [16, 256]) * 6.0` + `y_ram = amax[:8]` + `y_drm = amax[8:]` + `tanh(gamma) * (y_ram - softplus(y_drm))`** — into ONE Triton forward kernel and ONE backward pass, **NEVER materializing the `268.4 MB` `e_raw` or `e_flat` buffers in HBM!**

- **Input Layout Check:** `f4` is `[BT, 128, 128, 128]` in **`channels_last` (NHWC)** (`stride=(128*16384, 1, 128*128, 128)` -> contiguous `[BT, N4=16384, 128]`!). `W = self.f4_proj.weight.view(256, 128)` (`64 KB`, **fits entirely in L1/SRAM!**). `q_s_n = F.normalize(slots, dim=-1)` (`[BT, 16, 256]`, `0.26 MB`).
- **Forward Kernel (`_drm_s4_comp_fwd_kernel`):**
  - Grid: **`(cdiv(N4, BLOCK_P=64), BT)`** = `(256, 32) = 8,192` CTAs (`55` waves on B300!).
  - Each CTA loads:
    - `x = f4[bt, p_offs, :]` (`[64, 128]` BF16, 100% coalesced `256B` rows!).
    - `W0 = W[0:128, :]` (`[128, 128]` BF16) and `W1 = W[128:256, :]` (`[128, 128]` BF16) — hot in L2 cache (`64 KB` shared across all `8,192` CTAs!).
    - `q0 = q_s_n[bt, :, 0:128]` (`[16, 128]` BF16) and `q1 = q_s_n[bt, :, 128:256]` (`[16, 128]` BF16).
  - Compute in registers/TC:
    - `e0 = tl.dot(x, tl.trans(W0))` (`[64, 128]` FP32), `e1 = tl.dot(x, tl.trans(W1))` (`[64, 128]` FP32).
    - `inv_norm = 1.0 / tl.maximum(tl.sqrt(tl.sum(e0*e0, 1) + tl.sum(e1*e1, 1)), 1e-6)` (`[64]` FP32).
    - `e0_n = (e0 * inv_norm[:, None]).to(BF16)`, `e1_n = (e1 * inv_norm[:, None]).to(BF16)`.
    - `sim = (tl.dot(e0_n, tl.trans(q0)) + tl.dot(e1_n, tl.trans(q1))) * 6.0` (`[64, 16]` FP32 — note `16` is native Tensor Core tile width!).
    - Split `sim` into `sim[:, 0:8]` (`ram`) and `sim[:, 8:16]` (`drm`), compute `y_ram, idx_ram` and `y_drm, idx_drm`, `sp_drm = softplus(y_drm)`, `out = tanh(gamma) * (y_ram - sp_drm)`.
  - Store ONLY: `out [BT, 1, H4, W4]` (`1.0 MB` BF16) + tiny backward state `inv_norm [BT, N4]` (`2.1 MB` FP32), `y_ram, y_drm` (`2.1 MB` BF16), `idx_ram, idx_drm` (`1.0 MB` uint8) = **`6.2 MB` total (vs `537 MB` eager!)**.
- **Backward (`_drm_s4_comp_bwd_kernel`, ZERO `268 MB` buffer!):**
  - Recomputes `e0, e1` (`64×128×256` TC dot — `< 0.04 ms`!) inside the same `(256, 32)` grid!
  - Since ONLY 2 of the 16 slots (`idx_ram[p]` and `idx_drm[p]`) receive gradient at each pixel `p`:
    - `g_ram = d_out * tanh(gamma) * 6.0`, `g_drm = -d_out * tanh(gamma) * sigmoid(y_drm) * 6.0`.
    - `d_e_n[p, :] = g_ram * q_s_n[bt, idx_ram[p], :] + g_drm * q_s_n[bt, 8 + idx_drm[p], :]` (NO `[64, 16] @ [16, 256]` matmul needed — just 2 indexed vector loads!).
    - Exact L2-norm Jacobian in registers: `proj = sum(d_e_n * e_n, axis=1)`, `d_e = inv_norm[:, None] * (d_e_n - proj[:, None] * e_n)`.
    - `d_f4 = tl.dot(d_e0, W0) + tl.dot(d_e1, W1)` → store directly to `d_f4 [BT, N4, 128]` (100% coalesced NHWC, ZERO atomics!).
    - **Exact `d_q_s_n [BT, 16, 256]` & `d_W [256, 128]`:**
      - `d_q_s_n`: accumulate per-CTA `[16, 256]` (or tile-reduce over `N4` by writing `[BT, 16, 256]` via `tl.atomic_add` ONLY once per CTA (`256` CTAs per `(bt)` -> negligible contention on `16×256` in L2!) OR `32`-way partial reduction).
      - `d_W`: accumulate `tl.dot(tl.trans(d_e0), x)` (`[128, 128]`) & `tl.dot(tl.trans(d_e1), x)` (`[128, 128]`) into a small partial buffer `[NUM_SM_GROUPS=64, 256, 128]` (`4.2 MB` FP32, zero contention!) and `.sum(0)` in PyTorch (`< 0.02 ms`).
  - **Total HBM traffic drops `3.24 GB → 0.54 GB` (`6.0×` reduction)** → saves **`-4.2 to -5.5 ms/st` & `-0.75 GB` VRAM**!
- **2A-Lite Fallback (`~85 LOC`, `-2.5 to -3.5 ms`, `-0.50 GB`):** If pressed for time, keep `e_raw = self.f4_proj(f4)` and fuse ONLY `L2-norm(e_raw) + dot(q_s) + amax + softplus + tanh(gamma)` — skips `d_W` handling completely while still eliminating `e_flat` (`268 MB`) + `sim` (`17 MB`) + `F.normalize` backward (`805 MB`).

### 2.3 Fix 2B (`[Optional Ablation]`, `~10 LOC`, `-4.5 to -6.0 ms`, `-0.80 GB`)
Run `compute_s4_competition` on `s8` (`f8 [BT, 256, 64, 64]`, `4×` fewer pixels → `67 MB` instead of `268 MB`, and `f8` is ALREADY `256`-ch so `f4_proj` isn't even needed!) and `F.interpolate(..., size=(H4, W4), mode="bilinear", align_corners=False)` on the 1-channel `[BT, 1, 64, 64]` output. **Note:** Fix 2A is strictly preferred for Gen 6C because it preserves exact `128×128` resolution parity with Gen 6B checkpoints; Fix 2B is only an optional ablation if `s4` detail proves unnecessary.

### 2.4 Fix 2C (P0-2 — Highest ROI per LOC): Selective Regional `torch.compile` on `cutie_drm` + `motion_gate` (`~4–10 LOC`, `-2.5 to -4.0 ms`)

Both `CutieDRMSlotModule.forward` (lines `9655-9702`, pure PyTorch ops on static `(32, 16, 256)` & `(32, 1024, 256)`) and `SAMURAIMotionGate.forward` (lines `9122-9195`, pure PyTorch ops with static `T=8`) contain **zero custom Triton ops** and see only **2 static shapes** (`384²` warmup, `512²` main).
- **Exact Recipe (in `CorrHyena4DV3.__init__` or `train_vos.py` right after model creation, BEFORE DDP wrap):**
  ```python
  torch._dynamo.config.cache_size_limit = 64
  if self.cutie_drm is not None:
      # Compile ONLY the 2x CutieDRMLayer slot interaction (NOT compute_s4_competition if Triton-fused!)
      for i in range(len(self.cutie_drm.layers)):
          self.cutie_drm.layers[i] = torch.compile(self.cutie_drm.layers[i], mode="default", dynamic=False)
  if self.motion_gate is not None:
      self.motion_gate = torch.compile(self.motion_gate, mode="default", dynamic=False)
  ```
- **Why compile `cutie_drm.layers[i]` (rather than the whole `cutie_drm`)?**
  1. Keeps `compute_s4_competition` cleanly outside Dynamo so it calls `triton_drm_s4_competition_v1` directly with zero graph-break risk.
  2. Each `CutieDRMLayer` collapses `~45` micro-kernels (`6` RMSNorms + `s2p`/`t`/`p2s` + explicit `[32, 4, 16, 1024]` bias softmax + `ReLU²` MLP) into `~6` fused Inductor Triton kernels!
  3. `SAMURAIMotionGate` completely unrolls and fuses the `7`-iteration Python `for t in range(1, T)` Kalman-update loop into `2–3` kernels (`~1.2 ms → ~0.15 ms`)!
  4. Cold compile overhead is `< 4 s` (amortized to `~0.5 s` via `TORCHINDUCTOR_CACHE_DIR`), and `mode="default"` avoids CUDA-Graph DDP pool issues (`optimize_ddp=False` safe).
- **Savings:** **`-2.5 to -4.0 ms/st`** in **~6 LOC**!

---

## §3. `PointRendHead` (`models.py:9716-9860`) & `MVANetROIRefiner` (`models.py:9862-10012`)

### 3.1 `PointRendHead` — Save `2.0–3.0 ms/st` (P1-2)

#### Exact Forensic Audit (`models.py:9758-9839`)
At `B=4, T=8` (`N_bt=32`), `n_pts_train=1,024`, `n_over=3,072`, `H=W=512`:
1. **6 separate `F.grid_sample` launches:**
   - Line `9821`: `cand_c = F.grid_sample(coarse_det, cand_xy)` (`32 × 3,072` pts, `no_grad`).
   - Lines `9770-9782`: **5 separate `F.grid_sample` calls** at the exact same `pts_xy` (`32 × 1,024`) on `f2 [32, 64, 256, 256]`, `f4 [32, 128, 128, 128]`, `rgb_bt [32, 3, 512, 512]`, `sobel_mag [32, 1, 512, 512]`, and `coarse_det [32, 1, 512, 512]`.
2. **Unaligned `torch.cat` (`197` channels, line `9783-9792`):** Copies all 5 outputs into `[32, 197, 1024]` (`197 % 8 != 0`, preventing Tensor Core alignment on the first `Conv1d(197, 192, 1)`!).
3. **2× Separate Atomic `grid_sample_backward` Passes:** PyTorch launches `grid_sample_2d_backward_kernel` independently on `f2` and `f4` (even though `rgb`, `sobel_mag`, `coarse_det` require NO gradients!).

#### Exact Fix 3A: `triton_pointrend_sample_v1` (`~110 LOC`, `-2.0 to -3.0 ms/st`)
- **Single Fused Forward Kernel (`_pointrend_sample_fwd_kernel`):**
  - Grid: **`(cdiv(K, BLOCK_K=32), N_bt)`** = `(32, 32) = 1,024` CTAs (`K=1,024` train, `K=2,048` eval).
  - Each CTA loads `pts_xy[n, k_offs, 0:2]` (`[32, 2]` FP32) ONCE, computes exact `align_corners=False` bilinear indices & 4 weights `(w00, w01, w10, w11)` for all three resolutions `(H2, W2)`, `(H4, W4)`, and `(H, W)` in registers, and gathers:
    - `f2` (`64` ch, NHWC-aware strides `(s_n, s_c, s_h, s_w)` — 100% coalesced `128B` loads per bilinear corner!)
    - `f4` (`128` ch, NHWC-aware strides — 100% coalesced `256B` loads!)
    - `rgb` (`3` ch), `sobel_mag` (`1` ch, optional), `coarse_det` (`1` ch)
  - Stores directly into **`feats_out [N_bt, K, 197]`** (or `[N_bt, 197, K]` — better yet, **transpose `self.mlp` to `nn.Linear(197, 192)` on `[N_bt * K, 197]` or pad `feats_out` to `200` (`% 8 == 0`) with 3 zero cols** so `Conv1d`/`Linear` hits fast BF16 Tensor Cores! Note: keeping `[N_bt, 197, K]` keeps 100% checkpoint weight compatibility with `nn.Conv1d(197, 192, 1)`!) + **`coarse_pt [N_bt, 1, K]`** FP32.
  - **Eliminates:** 4 `grid_sample` launches + `torch.cat` copy + 4 dtype casts!
- **Single Fused Backward Kernel (`_pointrend_sample_bwd_kernel`):**
  - Scatters `d_feats[:, 0:64, :]` → `d_f2` (`[32, 64, 256, 256]`) and `d_feats[:, 64:192, :]` → `d_f4` (`[32, 128, 128, 128]`) in **ONE launch** (skipping `rgb`, `sobel`, `coarse_det` completely!). Since `K=1,024` points are spread over `65,536` (`f2`) and `16,384` (`f4`) pixels (`< 0.06` hits/pixel!), atomic contention is near zero (`< 0.15 ms`!).
- **Bonus (`2 LOC`):** `torch.compile(self.pointrend_head.mlp, mode="default", dynamic=False)` fuses `Conv1d + GELU + Conv1d + GELU + Conv1d` (`~0.4 ms` saved).

---

### 3.2 `MVANetROIRefiner` (`models.py:9862-10012`) — Save **`6.0–7.5 ms/st`** & `0.40 GB` (P0-1 + P1-1!)

`MVANetROIRefiner` added **`+8.6 ms min`** in `#511` (`253.5` vs `244.9 ms`). Our forensic audit uncovered **TWO massive, trivially fixable bottlenecks** that together explain **`~85%`** of its entire cost:

#### Smoking Gun 3B-1 (P0-1 — **8 LOC Instant Win!**): Eager `[32, 1024, 1024]` Cross-Attention (`models.py:9979-9995`, **`~3.5–4.5 ms`**, `+0.30 GB`)
- Lines `9982-9995` materialize `cos [4, 8, 1024, 1024]` (`67.1 MB`), `attn` (`67.1 MB`), and `2× torch.where` (`134.2 MB`) → **`~1.34 GB`** fwd+bwd HBM traffic!
- **Exact Drop-In Fix (`8 LOC` — reuses our ALREADY-TESTED `triton_anchor_cost_volume_v2`, `corr_kernels.py:1980`!):**
  - Checked `corr_kernels.py:1621-1635`: `c_roi = 192 <= 256` IS ALREADY natively supported by `_anchor_cv_v2_fwd_fused_fw_kernel` (`C_PAD=256, BLOCK_Q=32, BLOCK_K=32, num_stages=2`)!
  - Checked autograd alias safety: `k0_n = q_n[:, 0]` is a PyTorch view of `q_n`; PyTorch autograd automatically sums `dq[:, 0] + dk` into `q_n.grad` with zero extra work!
  - Checked `fg_thresh` parity: `m0_roi_2ch = [m0_roi_area, (m0_roi_area > 0.05)]`; passing `fg_thresh=0.5` sets `fg_bool = (m0_2ch[..., 1] > 0.5)` — **100% bit-exact** with `models.py:9989`!
  - **Exact 8-line replacement for `models.py:9981-9995`:**
    ```python
    scale = self.logit_scale.float().exp().clamp(max=40.0)
    cv = triton_anchor_cost_volume_v2(
        q_n, q_n[:, 0], m0_roi_2ch, z_dust=None, logit_scale=scale,
        grid_hw=(R, R), compute_f_warp=True, use_dual_softmax_cycle=False, fg_thresh=0.5,
    )
    f_warp_roi = cv["f_warp"].transpose(-1, -2).reshape(N_bt, self.c_roi, R, R)
    p_warp_roi = cv["p_warp"].transpose(-1, -2).reshape(N_bt, 2, R, R)
    s_fg = cv["s_fg_max"].transpose(-1, -2).reshape(N_bt, 1, R, R)
    s_bg = cv["s_bg_max"].transpose(-1, -2).reshape(N_bt, 1, R, R)
    ```
  - **Savings:** **`-3.0 to -3.5 ms/st`** & **`-0.30 GB` VRAM** in **8 LOC**!

#### Smoking Gun 3B-2 (P1-1): The `grid_sample_backward` **`256×–1,024×` Atomic Collision Storm** (`models.py:10000-10011`, **`~3.5–4.5 ms`**, `+0.10 GB`)
```python
inv_x = (bx.unsqueeze(0) - cx) / half_bt.clamp_min(1e-4)  # 16.8 MB
inv_y = (by.unsqueeze(0) - cy) / half_bt.clamp_min(1e-4)  # 16.8 MB
inv_grid = torch.stack([inv_x, inv_y], dim=-1)             # 33.6 MB!
delta_full = F.grid_sample(delta_crop, inv_grid, mode="bilinear", padding_mode="zeros", align_corners=False)  # 16.8 MB!
return coarse_logits + tanh(gamma_roi) * occ_gate * delta_full  # +33.6 MB r+w!
```
- **Why this single call burns `~3.5–4.5 ms`:**
  1. Forward allocates **`~84 MB`** (`inv_x`, `inv_y`, `inv_grid`, `delta_full`) just to evaluate a 3-scalar affine map `(cx, cy, half_bt)`!
  2. **BACKWARD CATASTROPHE:** `delta_crop` is `[32, 1, 32, 32]` (`1,024` pixels/frame) while `inv_grid` is `[32, 512, 512, 2]` (`262,144` pixels/frame)! PyTorch's generic `grid_sample_2d_backward_kernel` launches **`8.4M` threads**, and every thread inside the ROI issues **4 FP32 `atomicAdd`s** into the same tiny `32×32` buffer! At `half = 0.50` (`256×256` full-res ROI), **`256` full-res pixels map onto EVERY SINGLE ROI pixel (`× 4` bilinear taps = up to `1,024` serialized atomic collisions per pixel!)**.

#### Exact Fix 3B-2: `triton_roi_inverse_splat_v1` (`~85 LOC`, `-3.0 to -4.0 ms/st`, `-0.10 GB`)
Exploit the fact that `inv_grid` is **pure per-frame separable affine `(cx, cy, half_bt)`** (zero gradient needed wrt `cx, cy, half_bt` since `p_s4` is detached in lines `9924-9930`!):
- **Forward Kernel (`_roi_inv_splat_fwd_kernel`, ZERO `inv_grid` allocation!):**
  - Grid: **`(cdiv(W, 64), cdiv(H, 16), N_bt)`** = `(8, 32, 32) = 8,192` CTAs.
  - Each CTA loads the entire `[32, 32]` `delta_crop[n]` (`2 KB` BF16 — fits in L1!), plus scalars `(cx[n], cy[n], half[n], eff_gate[n] = tanh(gamma_roi) * occ_gate[n])`.
  - Computes `inv_x = (bx - cx) / half`, `inv_y = (by - cy) / half` in registers, maps to exact `align_corners=False` pixel coords `u = (inv_x + 1) * 0.5 * R - 0.5`, `v = (inv_y + 1) * 0.5 * R - 0.5`, evaluates zero-padded bilinear interpolation from `delta_crop[n]` in L1, and writes **`out = coarse + eff_gate * val`** directly in ONE fused pass (`33.6 MB` total HBM instead of `134 MB`!).
- **Backward Kernel (`_roi_inv_splat_bwd_kernel`, ZERO ATOMICS!!):**
  - **Invert the loop!** Grid: **`(R * R // 64, N_bt)`** or **`(R, R, N_bt)`? Better:** Grid **`(16, N_bt)` = `512` CTAs** (each CTA handles an `8×8` tile of ROI pixels `(ry, rx)`, or 1 CTA per `(n, ry)` row = `1,024` CTAs = `6.9` waves on B300!).
  - For each ROI pixel `(ry, rx)` (`0..31`), its bilinear support in normalized ROI space is strictly `u ∈ (rx - 1, rx + 1)` and `v ∈ (ry - 1, ry + 1)`!
  - Inverting `u = ((bx - cx)/half + 1) * 0.5 * R - 0.5` analytically yields the **exact full-res bounding box**:
    $$x \in \left[\lceil x_{\text{lo}}(rx) \rceil,\; \lfloor x_{\text{hi}}(rx) \rfloor\right], \qquad y \in \left[\lceil y_{\text{lo}}(ry) \rceil,\; \lfloor y_{\text{hi}}(ry) \rfloor\right]$$
    which has width **at most `32` pixels** (at `half=0.50`, `16` pixels stride → `[-1, +1]` tent width = `32` pixels; at `half=0.125`, only `8` pixels!).
  - Each ROI pixel simply loops over its exact `[y_lo..y_hi] × [x_lo..x_hi]` patch in `d_out[n]`, multiplies by separable tent weights `max(0, 1 - |u(x) - rx|) * max(0, 1 - |v(y) - ry|)` (checking `-1 <= inv_x <= 1`? Note: `padding_mode="zeros"` in `align_corners=False` has exact linear support `u ∈ (-1, R)` — for boundary pixels `rx=0` or `rx=R-1`, clamp only the valid pixel range `[0, W-1]` where `w_x > 0`!), reduces in FP32 registers, multiplies by `eff_gate[n]`, and stores **`d_delta_crop[n, 0, ry, rx]` with ZERO ATOMICS!!**
  - `d_coarse = d_out` (zero-copy identity!) and `d_gamma_roi = (d_delta_crop_unscaled * delta_crop).sum()` (or `(d_out * occ_gate * delta_full).sum()` folded right into the `1,024`-CTA backward via a `32`-element partial sum: `d_gamma = sum(d_delta_crop_no_gate * delta_crop) * occ_gate * (1 - tanh(gamma)^2)` — **ZERO extra full-res pass for `d_gamma_roi`!**).
- **Combined `MVANetROIRefiner` Speedup:** **`-6.0 to -7.5 ms/st`** (`+8.6 ms` tax slashed to **`~1.1–2.6 ms`**!).

---

## §4. `FrameChunkGatedDeltaNet2` (`src/second_opt/vos/gdn2.py`) — Audit at `T=8` and `T=12/16` Unlock (P2-1)

### 4.1 Reality Check: `gdn2.py` Is ALREADY Heavily Fused (and `-12.4 ms` Faster Than `corr4d_v3`!)

Before tuning `gdn2.py`, ground expectations in exact math (`2` GDN2 layers, `B=4, H=16, D=128, N=1,024`):
- `gdn2.py` ALREADY has **3 custom Triton fwd+bwd kernel pairs** (`_gdn2_qkv_prep_v1`, `_gdn2_state_scan_v2`, `_gdn2_out_norm_skip_v2`) plus MXFP8 `qkv_proj`/`out_proj` (`48/48` trunk MXFP8) and native cuBLASLt batched GEMMs for `G = K_w^T K_w`, `U = K_w^T V_w`, `O = Q_f @ S_all`.
- That is why `corrgdn2_v3` (`232.5 min / 243.4 p50`) ALREADY beats `corr4d_v3` (`244.9 min / 263.0 p50`) by **`-12.4 ms min / -19.6 ms p50`** in `#511`!
- Across `2` GDN2 layers at `T=8`, the entire non-projection GDN2 body is only `322 GF` (`0.23 ms` TC) and `~4.5 GB` HBM (`~5–7 ms` total). **Therefore, `gdn2.py` alone cannot yield `5–10 ms` at `T=8`** — the `16–24 ms` win on `corrgdn2_v3` comes from **`-14.7 to -20.3 ms` on `v3` modules (§1–§3) PLUS `-2.0 to -3.5 ms` on `gdn2.py` at `T=8` (`-5.0 to -8.5 ms` at `T=16`!)**.

### 4.2 Exact Remaining Bottlenecks & Targeted Fixes in `gdn2.py`

#### Fix 4A (`~75 LOC`, `-1.2 to -2.2 ms @ T=8`, `-3.0 to -5.0 ms @ T=16`): 2D-Tiled `_gdn2_qkv_prep` & `_gdn2_out_norm_skip` (`gdn2.py:100-290, 435-548`)
- **Bottleneck:** Both `_gdn2_qkv_prep_{fwd,bwd}_kernel` and `_gdn2_out_norm_skip_{fwd,bwd}_kernel` launch **`grid = (B * T * N,) = (32,768,)` CTAs** (`65,536` at `T=16`), where each CTA handles **1 single token `n` across all `H=16` heads**:
  ```python
  out_base = ((b * T64 + t) * H64 + h_offs[:, None]) * (N64 * D64) + n * D64  # gdn2.py:136, 227, 469
  ```
  - While each individual head's `128`-element BF16 row is `256 B` (coalesced), consecutive rows in `h_offs = 0..15` are **`N * D * 2 = 256 KB` apart**! Across 3 outputs (`q_out, kw_out, vw_out`), EVERY tiny CTA scatters `48` `256B` writes across **`12 MB` of address space** (`48` separate L2 partitions / TLB pages!), causing heavy L2 write-combining thrash on `403 MB` (`T=8`) / `805 MB` (`T=16`) of QKV tensors!
  - Furthermore, `_gdn2_out_norm_skip_bwd` (`gdn2.py:486`) does the exact same `32,768`-CTA strided scatter into `dom_ptr` and atomic/partial reductions for `dw` and `dds`.
- **Exact Fix (2D `(BLOCK_N_TOK=4, BLOCK_H=4)` Transpose-Friendly Tile):**
  - Change grid from `(B * T * N,)` (`32,768` CTAs) to **`(cdiv(N, BLOCK_N_TOK=4), cdiv(H, BLOCK_H=4), B * T)`** (`256 × 4 × 32 = 32,768`, or **`BLOCK_N_TOK=8, BLOCK_H=4` → `128 × 4 × 32 = 16,384` CTAs**!).
  - Each CTA processes **`8` consecutive tokens × `4` consecutive heads** (`32` rows × `128` dims = `8 KB` BF16):
    - **Input loads** from `[B, R+T*N, H, D]`: touches only `4` contiguous heads per token (`1 KB` contiguous bursts!).
    - **Output stores** to `[B, T, H, N, D]`: writes **`8` consecutive tokens (`2 KB` contiguous bursts!)** per head × only **`4` heads** (instead of 16!) → **`4×` fewer L2 partitions touched per CTA** and **`2×` fewer CTAs** (`4×` at `T=16`), eliminating L2 set-associativity thrashing!
  - Apply the exact same `(BLOCK_N_TOK=8, BLOCK_H=4)` tiling to `_gdn2_qkv_prep_bwd`, `_gdn2_out_norm_skip_fwd`, and `_gdn2_out_norm_skip_bwd`.

#### Fix 4B (`~25 LOC`, `-0.4 to -0.8 ms @ T=8`, `-1.2 to -2.0 ms @ T=16`): `BLOCK_N = 16` Occupancy Tuning in `_gdn2_state_scan_{fwd,bwd}_d128_kernel` (`gdn2.py:661-905, 1007, 1056`)
- **Bottleneck:** Currently `BLOCK_N = min(32, D) = 32` → `grid = (128 // 32, B * H) = (4, 64) = 256` CTAs.
  - On B300's **`148` SMs**, `256` CTAs = **`1.73` waves** → **27% of SMs sit idle during wave 2** (tail quantization!).
  - In `_gdn2_state_scan_bwd_d128_kernel` (lines `810-901`), each CTA simultaneously holds `dC0, dC1, dS0, dS1, Sp0, Sp1, S_dec0, S_dec1, X0, X1, P0, P1, GX0, GX1, GtP0, GtP1` (`[64, 32]` FP32 tiles) + `4× [64, 64]` `G` tiles — severe register pressure limiting residency to `1` CTA/SM!
- **Exact Fix:** Change `BLOCK_N = 16` for `D == 128` (`grid = (8, 64) = 512` CTAs = **`3.46` waves**, cutting wave tail loss from `27%` to `< 10%` AND **halving per-CTA tile registers** for `2×` warp occupancy!).
- **Honest Note on `dG = -torch.matmul(P, X.transpose(-1, -2))` (`gdn2.py:1088`):** `P` and `X` are only `16.8 MB` each at `T=8` (`33.6 MB` at `T=16`), so the cuBLASLt batched GEMM takes only `~0.08 ms` (`~0.16 ms` at `T=16`). Do **NOT** risk accuracy or register spills trying to fold `dG` into the scan kernel — `BLOCK_N=16` gives cleaner latency hiding with zero risk!

#### Fix 4C (`~10 LOC`, `-0.4 to -0.6 ms @ T=8`, `-0.8 to -1.2 ms @ T=16`): Verdict on `torch.compile` on `gdn2`
- **DO NOT `torch.compile` the entire `FrameChunkGatedDeltaNet2.forward`:**
  - Its 3 heavy stages are ALREADY `@torch.library.custom_op`s (`gdn2_qkv_prep_v1`, `gdn2_state_scan_v2`, `gdn2_out_norm_skip_v2`) + 3 cuBLASLt GEMMs (`G, U, O`), and `self._get_rope` (`gdn2.py:1392`) + `if R > 0:` branches create graph breaks or compile overhead for `< 0.3 ms` gain.
- **DO compile ONLY the tiny gate + salience prologue (`gdn2.py:1358-1381`):**
  - Extract lines `1358-1381` (`x_pool`, `gate_down/up`, `a_t, sb_base, w_base, vis`, `softmax(sal_logits, dim=2) -> sqrt(pi)`) into a helper `_compute_gates_and_salience(...)` wrapped in `@torch.compile(mode="default", dynamic=False)`.
  - Fuses `~15` tiny eager elementwise kernels AND eliminates the `[4, 8, 1024, 16]` FP32 `pi` intermediate between `softmax` and `sqrt` (`4.2 MB` at `T=8`, `8.4 MB` at `T=16`)!

### 4.3 Unlocking `T=12` / `T=16` Clips with `GDN2`

| Clip Length `T` | `FA3D` Tokens `L = T·1024` | `4× FA3D` Attn Cost (Quadratic $\mathcal{O}(T^2)$) | `2× GDN2` Non-Proj Cost (Linear $\mathcal{O}(T)$) | `2× GDN2` After Fix 4A–4C | Extra VRAM (`2× GDN2`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`T = 8`** (Gen 6 baseline) | `8,192` | `~18 ms` | `~6.0 ms` | **`~3.5–4.0 ms`** (`-2.0–3.5 ms`) | `+0.9 GB` |
| **`T = 12`** (`+50%` frames) | `12,288` | `~37 ms` (`2.25×`) | `~9.0 ms` | **`~5.2–6.0 ms`** (`-3.5–5.5 ms`) | `+1.35 GB` |
| **`T = 16`** (`2×` frames) | `16,384` | **`~64 ms` (`4.0×`!)** | `~12.0 ms` | **`~7.0–8.0 ms`** (**`-5.0–8.5 ms`**) | `+1.80 GB` |

- **Architectural Takeaway for `T=12/16`:** Because B300 has `268.6 GiB` HBM3e (`~58 GB` used at `T=8`, `~112 GB` at `T=16` — zero OOM risk!), the **only** wall at `T=12/16` is `FA3D`'s quadratic $\mathcal{O}(T^2)$ scaling (`+46 ms` for `4` FA3D layers at `T=16`). Swapping `2H:2GDN2:4A` → **`2H:4GDN2:2A`** at `T=16` slashes `FA3D` quadratic attention in HALF (`~-25 to -32 ms`), and Fixes 4A–4C make `4` GDN2 layers cost only `~14–16 ms` at `T=16`!

---

## §5. Gen 6B-Gated Build Checklist & GPU-0 Acceptance Gates for `@mixer-researcher`

Do **NOT** implement kernels for modules that lose Gen 6B! Wait for `@vos-arch-researcher`'s Gen 6B scoreboard, then execute ONLY the matching row below (`< 30 min` total engineering before Gen 6C `600 s`):

| If Gen 6B Winner Is... | Exact Kernel / Compile Subset to Build | Total Est. LOC | Total Projected Savings | Target `512²` Step Time (`min / p50`) |
| :--- | :--- | :---: | :---: | :---: |
| **`corr4d_v3` (full)** | `P0-2` (`compile cutie_drm.layers + motion_gate`) → `P0-3` (`triton_mf_bank_flash_v1`) → `P0-4` (`triton_drm_s4_competition_v1`) → `P1-2` (`triton_pointrend_sample_v1`) | `~440 LOC` | **`-14.7 to -20.3 ms`** | **`~225–230 / ~240–246 ms`** |
| **`corr4d_v3_roi`** | All above **PLUS** `P0-1` (**`8 LOC`!** `triton_anchor_cost_volume_v2` in ROI) + `P1-1` (`triton_roi_inverse_splat_v1`) | `~530 LOC` | **`-20.7 to -27.8 ms`** | **`~227–233 / ~242–248 ms`** |
| **`corrgdn2_v3`** | `P0-2` + `P0-3` + `P0-4` + `P1-2` + `P2-1` (`gdn2.py` 2D tile + `BLOCK_N=16` + compiled gate prologue) | `~550 LOC` | **`-16.7 to -23.8 ms`** | **`~209–216 / ~220–227 ms`** |
| **`v2_nos8 + PointRend` (or partial `v3`)** | Build ONLY the winning module(s) (`P1-2` for PointRend, `P0-3` for MFBank, `P0-2 + P0-4` for CutieDRM, `P0-1 + P1-1` for ROI) | `10–200 LOC` | Exact module delta | **`~218–224 / ~230–236 ms`** |

### Mandatory GPU-0 Micro-Benchmark & Parity Gates (Before Launching Gen 6C `600 s`)

Run each new kernel through a `5`-second single-GPU (`GPU 0`) verification harness at exact flagship shape (`B=4, T=8, H=W=512`, BF16 inputs, FP32 grads):

1. **Forward & Backward Numerical Parity (vs eager PyTorch reference):**
   - Forward outputs: `max_abs <= 1e-2` (BF16) / `<= 1e-3` (FP32), `cos_sim >= 0.9998`.
   - Backward gradients (`d_phi_mf`, **`d_w_prev` / `d_w_best` into `mid_occ_head`!**, `d_f4`, `d_W_f4`, `d_slots`, `d_gamma_slot`, `d_f2`, `d_delta_crop`, `d_gamma_roi`): **`cos_sim >= 0.9990`** AND verify **non-zero finite gradients on every parameter** (specifically assert `mid_occ_head.weight.grad.norm() > 0` after `triton_mf_bank_flash_v1`!).
   - Edge cases: empty `t=0` prompt mask (`has_fg == False`), full `t=0` prompt mask (`has_bg == False`), `T=1` single-frame clip, `384²` AND `512²` shapes (`torch.compile` cache hits cleanly with zero recompiles after step 2!).
2. **Isolated Module Micro-Benchmark Gates (fwd+bwd, `30` warmup + `100` timed iters, `GPU 0`):**
   - `SelfBootstrappedMultiFrameBank`: eager `~7.5 ms` → fused **`<= 1.4 ms`** (`>= 5×` speedup, `>= -0.75 GB` VRAM).
   - `CutieDRMSlotModule.compute_s4_competition`: eager `~5.5 ms` → fused **`<= 1.2 ms`** (`>= 4.5×` speedup, `>= -0.70 GB` VRAM).
   - `2× CutieDRMLayer` + `SAMURAIMotionGate` (regional `torch.compile`): eager `~4.5 ms` → compiled **`<= 1.5 ms`** (`>= 3×` speedup).
   - `PointRendHead`: eager `~3.5 ms` → fused **`<= 1.3 ms`** (`>= 2.5×` speedup).
   - `MVANetROIRefiner`: eager `~8.6 ms` → fused (`P0-1 + P1-1`) **`<= 2.2 ms`** (`>= 3.9×` speedup, `>= -0.35 GB` VRAM).
   - `FrameChunkGatedDeltaNet2` (`2` layers, `P2-1`): verify `>= 2.0 ms` saved at `T=8` and `>= 5.0 ms` saved at `T=16`.
3. **End-to-End 8× B300 `25`-Step Smoke Gate:**
   - Verify `step_ms` drop matches the sum of micro-benchmark wins within `±15%`, peak VRAM drops by `>= 1.5 GB`, `train_loss` at step `25` matches eager baseline within `±0.005`, and zero `NaN`/`Inf` grads across `384² → 512²` transition!
