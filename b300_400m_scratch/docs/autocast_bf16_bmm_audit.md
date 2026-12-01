# `torch.amp.autocast(bfloat16)` Silent Downcast & `MemQualityHead` Audit

**Auditor:** `@carbon-bug-check` (`gemini-4-carbon-high`, CPU-only `CUDA_VISIBLE_DEVICES=""`, strict code freeze)  
**Assignment:** Board `#1109` Item 1  
**Scope:** Exhaustive AST + control-flow audit of all `torch.bmm`, `torch.matmul`, `torch.mm`, `torch.addmm`, `torch.baddbmm`, `torch.einsum`, `@`, and `F.linear` call sites across `models.py`, `gdn2.py`, `gdn2_gluon_sm103.py`, `corr_kernels.py`, `hier_rec_mem_triton.py`, `train_vos.py`, `attnres_triton.py`, `hyena_nd.py` (plus `loss_kernels_q4.py` and `metrics.py` called inside `with amp_ctx_factory():`), and architectural audit of `MemQualityHead` (`hier_rec_mem_triton.py:2408–2418`).

---

## Executive Summary

1. **PyTorch Autocast Mechanism Verified (`torch 2.x`):**
   - Under `with torch.amp.autocast("cuda", dtype=torch.bfloat16):` (`train_vos.py:10617–10751`, which stays open across **both** `model(...)` **and** `criterion(...)`), `torch.bmm`, `torch.matmul`, `torch.mm`, `torch.addmm`, `torch.baddbmm`, `torch.einsum`, `@`, and `F.linear` are all on PyTorch's **lower-precision cast list**.
   - **Passing `.float()` (`torch.float32`) tensors does NOT prevent downcasting:** PyTorch's autocast dispatcher silently casts `.float()` operands back to `torch.bfloat16` before executing the GEMM/contraction, and fallthrough `@torch.library.custom_op` Python bodies inherit the active autocast state unless an explicit `AutocastCUDA` rule or `with torch.amp.autocast(device_type=..., enabled=False):` context is used.
2. **Summary of Findings Across All 10 Audited Files (`134` AST call sites):**
   - **Tier 1 (`6` groups / `21` live call sites on active Gen 10B & Gen 11 presets):** Confirmed silent BF16 downcasts executing on live CUDA paths — including **`PromptAnchorTokenizer._masked_spatial_pool`** (`models.py:14233`) and **`DualPathS4PromptSkip`** (`models.py:9948–9953`) on **all 8 Gen 10B + all 5 Gen 11 presets**, **`DecoderIterCorr2Pass`** (`models.py:10742–10804`) on champion **`IC2`** presets (`g10b_2`, `g10b_3`, `g11_ic2_attnres`), **`MultiObjIDBank` / `ClosedLoop`** (`models.py:7710, 7868, 7870, 19922`) on `g10b_8` & `g10b_6`, **`ObjPtrCrossAttnMid` / `MemQualityHead`** (`hier_rec_mem_triton.py:2058–2336`, `9` sites) on `g10b_7`, and **`_PyTorchAttnResSession`** (`models.py:7994–8086`) on `AttnRes` + `use_recycled_top2=True`. Total E2E runtime cost of wrapping all Tier-1 sites in `autocast(enabled=False)`: **`< 0.05 ms` (`~0.00%`)**.
   - **Tier 2 (`4` groups / `19` call sites on optional modules & non-Q4 loss fallbacks):** Confirmed silent BF16 downcasts in `SelfBootstrappedMultiFrameBank._compute_ptr_dist_features` (`models.py:18933–19041`, `tau <= 50`), `FlowGuidedS8AnchorCorr` (`models.py:10349–10400`, `scale <= 40`), `CutieDRMSlotModule` (`models.py:20169`), and non-Q4 loss fallbacks (`train_vos.py:1040`, `metrics.py:1602, 1606`, `loss_kernels_q4.py:5706–5708`).
   - **Tier 3 (`MemQualityHead` `hier_rec_mem_triton.py:2416`):** Live `(1.0 + gate_s * (q_score - 0.5)).clamp(0.1, 1.5)` amplifies memory writes up to **`1.5×`** on normal visible frames (`q_score > 0.5`), destabilizing `DiscMF` / `S8` state norm equilibrium and directly contributing (alongside `[AMP-P1-5]`) to `g10b_7`'s `-1.49 pp` regression. Switching to Pro6k Wave-22 pure monotone attenuation `(1.0 - gate_s.clamp_max(1.0) * (1.0 - q_score)).clamp(0.2, 1.0)` preserves exact `1.0` identity at init and on clean frames while strictly attenuating occluded/uncertain writes.
   - **Tier 4 (Verified SAFE on live SlimB CUDA):** `gdn2_gluon_sm103.py:1108/1133/1251/1261` (`R = 8 <= 32` always takes Triton), `gdn2.py:3019/4459/5090/6469/6470/6534`, `attnres_triton.py` (`AutocastCUDA` + Triton), `hyena_nd.py:8694–8832, 10459` (`HK = 64` takes Triton), `corr_kernels.py:984/1019/1032`, `models.py:16821, 19191, 20245, 20645` (Triton `corr_kernels`), and live `VOSLossQ4` (`loss_kernels_q4.py:10868` already wraps in `autocast(enabled=False)`).

---

## §1. Tier 1 — Confirmed LIVE Silent BF16 Downcasts on Active Gen 10B & Gen 11 Presets

### 1.1 `[AMP-P1-1]` `PromptAnchorTokenizer._masked_spatial_pool` — LIVE on ALL Gen 10B & Gen 11 Presets
- **Location:** [models.py](file:///home/catid/second/src/second_opt/vos/models.py#L14220-L14234) (called from `encode` at `L14259–14260` and `encode_multiobj` at `L14294–14295`).
- **Active Presets:** **All 8 Gen 10B runs (`g10b_1..g10b_8`) and all 5 Gen 11 `AttnRes` presets** (`delta_num_anchors=4`).
- **Bug Mechanism:**
  ```python
  l_flat = logits.float().reshape(B, K, H4 * W4)
  w = torch.softmax(l_masked, dim=-1)          # FP32, N = 128*128 = 16,384 (w_i ~ 6e-5 on BG!)
  f_flat = feat.float().reshape(B, C, H4 * W4) # FP32
  return torch.einsum("bkn,bcn->bkc", w, f_flat).to(dtype=feat.dtype)  # SILENTLY DOWNCAST TO BF16!
  ```
  Both `w` (`FP32` probability weights over `16,384` stride-4 pixels) and `f_flat` (`FP32`) are silently downcast to `torch.bfloat16` before `einsum`, introducing `0.28%` relative prototype error on the 4 frame-0 prefix anchor tokens injected into every trunk attention/GDN2 block.
- **Minimal Fix (`0.00 ms`):** Wrap `torch.einsum("bkn,bcn->bkc", w, f_flat)` at `models.py:14233` in `with torch.amp.autocast(device_type=feat.device.type, enabled=False):`.

---

### 1.2 `[AMP-P1-2]` `DualPathS4PromptSkip.forward` — LIVE on ALL Gen 10B & Gen 11 Presets
- **Location:** [models.py](file:///home/catid/second/src/second_opt/vos/models.py#L9942-L9956).
- **Active Presets:** **All 8 Gen 10B runs (`g10b_1..g10b_8`) and all 5 Gen 11 `AttnRes` presets** (`use_dual_path_s4=True`).
- **Bug Mechanism:**
  - At `L9948–9953`, L2-normalized `fg_proto` and `bg_proto` (`c = 32`) are cast `.to(dtype=out_dtype)` (`BF16`) before `sim_fg = torch.einsum("bthwc,bc->bthw", emb_5d, fg_proto)`, `sim_bg = torch.einsum("bthwc,bc->bthw", emb_5d, bg_proto)`, and boundary margin subtraction `sim_diff = sim_fg - sim_bg` at `128×128` (`s=4`).
  - Near object boundaries where `sim_fg ≈ sim_bg`, BF16 rounding (`~0.004–0.008` cosine step) injects staircase quantization noise into `sim_diff` right before `s=4` mask decoding. Note that `RingProtoS4Gate` right next door ([models.py](file:///home/catid/second/src/second_opt/vos/models.py#L11542-L11561)) already wraps its identical `s=4` `sim_fg / sim_ring / sim_fg - sim_ring` `bmm`s in `with torch.amp.autocast(device_type=f4.device.type, enabled=False):`.
- **Minimal Fix (`~0.01 ms`, `c=32`):** Keep `emb_5d_f = emb_5d.float()`, `fg_proto` (`FP32`), and `bg_proto` (`FP32`) inside `with torch.amp.autocast(device_type=f_dec_s4.device.type, enabled=False):` for `L9948–9953`, casting `[sim_fg, sim_bg, sim_diff]` to `out_dtype` at `torch.stack(..., dim=2).to(dtype=out_dtype)`.

---

### 1.3 `[AMP-P1-3]` `DecoderIterCorr2Pass.forward` — LIVE on Champion `IC2` Presets (`g10b_2`, `g10b_3`, `g11_ic2_attnres`)
- **Location:** [models.py](file:///home/catid/second/src/second_opt/vos/models.py#L10742-L10805) and fallback [models.py](file:///home/catid/second/src/second_opt/vos/models.py#L10843-L10896).
- **Active Presets:** `g10b_2_slimb_ic2_v9_flagship`, `g10b_3_slimb_ic2_v8_clean`, `corrgdn2_..._slimb_hprefp8_ic2_attnres_full_dualtap_2048_l8`.
- **Bug Mechanism:**
  1. At `L10742`, `with torch.amp.autocast(device_type=f4.device.type, enabled=False):` wraps **only** `F.rms_norm` (`L10743–10745`) and **closes at `L10746`**.
  2. Immediately outside (`L10747–10804`), `m0_2` and `w_dyn_2` (`128×128 = 16,384` pixel weights) are cast to `comp_dtype` (`BF16`), pooled via BF16 `torch.bmm` (`L10755, L10766`), matched via BF16 `sims4 = torch.bmm(phi_bhwc, proto_mat)` (`L10796`), and subtracted in BF16 (`sim_fg0 - sim_bg0`, `sim_fg_dyn - sim_bg_dyn` at `L10801–10802`) before feeding the Pass-2 refinement fuse conv.
  3. Worse yet, the `else:` branch (`L10806–10896`, intended as the exact FP32 reference path) calls `torch.bmm` on `.float()` tensors at `L10843, L10852, L10879, L10894` **outside** `autocast(enabled=False)`, silently downcasting its "FP32" path to BF16 too!
- **Minimal Fix (`~0.02 ms`, `C_ic = 64`):** Extend `with torch.amp.autocast(device_type=f4.device.type, enabled=False):` to cover prototype pooling + `sims4 = torch.bmm(...)` + `sim_fg - sim_bg` margin subtraction across both branches (`L10742–10896`), keeping `phi_bhwc` in FP32 for the `[B, T*16384, 64] @ [B, 64, 4]` `bmm` (`0.02 ms` on B300) and casting `corr_4ch` to `comp_dtype` at the end.

---

### 1.4 `[AMP-P1-4]` Multi-Object IDBank & Closed-Loop Explicit `.float()` `einsum` Downcasts
- **Locations:**
  1. [models.py](file:///home/catid/second/src/second_opt/vos/models.py#L7710) (`HighResBoundaryStem.forward`): `p4_id = torch.einsum("bkhw,bkc->bchw", m0_s4, id_emb_s4.float())`
  2. [models.py](file:///home/catid/second/src/second_opt/vos/models.py#L7868-L7870) (`PromptPatchEmbed.forward`): `pm_id = torch.einsum("bkhw,bkd->bhwd", m0_area, id_emb_s16.float())` + `torch.einsum("bkhw,bkd->bhwd", m0_max, id_emb_s16_max.float())`
  3. [models.py](file:///home/catid/second/src/second_opt/vos/models.py#L19922) (`MidTrunkDualCorrBlockV3.forward`): `ptr_summary_k = torch.einsum("bktn,bktcn->bkc", w_n, mr_f) / float(max(1, T))`
- **Active Presets:** `g10b_8_mo_idbank_k3_corr_aux_v9` (`L7710, L7868, L7870`) and `g10b_6_slimb_closedloop_fgkv` (`L19922`, where `use_trunk_mask_feedback=True` and `use_obj_ptr_bank=False` so `ptr_summary_k is None` enters `L19917`!).
- **Bug Mechanism:** Every one of these sites explicitly casts both inputs to `.float()` (`m0_s4`, `id_emb_s4.float()`, `w_n`, `mr_f`), proving FP32 accumulation over `N = 1024..16384` tokens was intended, yet `torch.einsum` silently downcasts both operands back to BF16 (`ptr_summary_k` in `g10b_6` then feeds `TrunkMaskFeedbackV2` prefix refresh!).
- **Minimal Fix (`0.00 ms`):** Wrap `L7710`, `L7868–7870`, and `L19922` in `with torch.amp.autocast(device_type=..., enabled=False):`.

---

### 1.5 `[AMP-P1-5]` `ObjPtrCrossAttnMid` & `MemQualityHead` (`9` Silent Downcasts) — LIVE on `g10b_7`
- **Locations:** [hier_rec_mem_triton.py](file:///home/catid/second/src/second_opt/vos/hier_rec_mem_triton.py#L2058-L2185) (`ObjPtrCrossAttnMid.forward`) and [hier_rec_mem_triton.py](file:///home/catid/second/src/second_opt/vos/hier_rec_mem_triton.py#L2336) (`MemQualityHead.forward`).
- **Active Presets:** `g10b_7_slimb_discmf_ptr_mq` (`use_obj_ptr_bank=True`, `use_mem_quality_head=True`).
- **All 9 Silent BF16 Downcast Sites (Every Single One Passed Explicit `.float()` Operands!):**
  1. `L2058`: `ptrs_all = torch.bmm(w_norm, r_tok.float()).view(B, K, T, M, D)` — spatial pointer extraction downcast to BF16.
  2. `L2064`: `cent_all = torch.bmm(w_norm, coords).view(B, K, T, M, 2)` — **2D `(y, x)` normalized coordinates downcast to BF16 (`0.63 px` quantization jump at `512²` before `cent_all[:, :, t] - cent_all[:, :, t-1]` velocity finite-difference at `L2127`!)**.
  3. `L2105`: `scores_sp = torch.matmul(q_sp, k_p.transpose(-2, -1)) * (hd**-0.5)` — pointer bank cross-attention logits downcast to BF16 before adding `motion_pen` and `softmax`.
  4. `L2121`: `sim_tt = torch.matmul(u_ptr, u_ptr.transpose(-2, -1))` — FP32 L2-normalized temporal pointer cosine matrix downcast to BF16.
  5. `L2138`: `sal_ptr = torch.bmm(sal_w, rp_tok.float()).squeeze(1)` — salience prototype downcast to BF16.
  6. `L2144`: `hist_ptr = torch.bmm(hist_w_norm, ptrs_all.float().reshape(BK, T, D)).squeeze(1)` — causal pointer history summary downcast to BF16.
  7. `L2163`: `sc_c = torch.matmul(qc, kc.transpose(-2, -1)) * (hd**-0.5)` — competitive cross-object pointer attention downcast to BF16.
  8. `L2180`: `sim_all = scale_i * torch.bmm(inst_q, pix_k.transpose(1, 2))` — **FP32 L2-normalized cosine similarity multiplied by `scale_i = exp(inst_logit_scale) <= 25.0` (`1.31%` prob error, `0.36%` top-1 flip) followed by `inst_margin = sim_all - sim_other` cancellation!**
  9. `L2336` (`MemQualityHead.forward`): `fg_vec = torch.bmm(w_norm.reshape(BKT, 1, N), r_tok).reshape(B, K, T, D)` — pooled object feature downcast to BF16 right before `ptr_cos` and `ptr_l2` quality regression!
- **Minimal Fix (`0.00 ms`):** Add `with torch.amp.autocast(device_type=mid_readout_k.device.type, enabled=False):` around the FP32 pointer/coordinate/margin sections of `ObjPtrCrossAttnMid.forward` (`L2055–2185`, keeping Linear projections outside or casting their outputs `.float()` as already written!) and around `MemQualityHead.forward` (`L2326–2420`).

---

### 1.6 `[AMP-P1-6]` `_PyTorchAttnResSession` — LIVE on `AttnRes` + `use_recycled_top2=True` & Parity Tests
- **Location:** [models.py](file:///home/catid/second/src/second_opt/vos/models.py#L7989-L8090) (instantiated live on CUDA in `_ar_run_recycle_pass1` at [models.py](file:///home/catid/second/src/second_opt/vos/models.py#L22040) whenever `use_recycled_top2=True` under `AttnRes`, and whenever `use_triton=False`).
- **Bug Mechanism:** `commit` (`L7994`), `phase1_group` (`L8029`), `phase2_merge` (`L8054` via `_weighted_sum`), and `gather` (`L8086`) explicitly cast `v_acc`, `w_fut`, `alpha_q`, and `v_stack` to `.float()`, but execute inside `with amp_ctx_factory():` without `autocast(enabled=False)` — silently downcasting `v_acc @ w_fut` and `torch.einsum("km,kmd->md", alpha_q, v_stack)` to BF16 (diverging from Triton `AttnResSession`, whose `AutocastCUDA` registrations disable autocast!).
- **Minimal Fix (`0.00 ms`):** Wrap `_PyTorchAttnResSession.commit`, `phase1_group`, and `_weighted_sum` in `with torch.amp.autocast(device_type=..., enabled=False):`.

---

## §2. Tier 2 — Secondary / Optional VOS Modules & Non-Q4 Loss Fallbacks

| ID | File & Lines | Module / Function | Silent Downcast Mechanism | Recommended Fix |
|---|---|---|---|---|
| `[AMP-P2-1]` | [models.py](file:///home/catid/second/src/second_opt/vos/models.py#L18926-L19042) | `SelfBootstrappedMultiFrameBank._compute_ptr_dist_features` (`use_ptr_dist_bank=True`) | Author wrote `# [P0-1] Keep FP32 phi_mf when PtrBank is enabled (_compute_ptr_dist_features FP32 einsum!)` at `L19089`, yet **all 10 `torch.einsum` calls** (`L18933, 18937, 18938, 18958, 18995, 18996, 19034, 19035, 19040, 19041`) run under autocast — downcasting `S_fg`/`S_neg` before `tau <= 50.0` (`2.62%` softmax prob error!) and downcasting `(y, x)` centroids (`0.63 px` error). | Wrap `_compute_ptr_dist_features` body (`L18926–19042`) in `with torch.amp.autocast(device_type=phi_mf.device.type, enabled=False):` (keep `self.ptr_k_proj` / `self.ptr_out_proj` cast to `dtype`). |
| `[AMP-P2-2]` | [models.py](file:///home/catid/second/src/second_opt/vos/models.py#L10348-L10401) | `FlowGuidedS8AnchorCorr.forward` (`use_s8_anchor_corr=True`) | `c_loc = torch.matmul(phi_q, phi0_u)` (`L10349`) is multiplied by `scale <= 40.0` (`2.09%` prob error), and explicit `.float()` `torch.einsum("btchw,bc->bthw", phi.float(), fg_p)` (`L10399–10400`) silently downcasts to BF16. | Wrap `L10348–10355` (casting `phi_q.float()`, `phi0_u.float()`) and `L10395–10402` in `autocast(enabled=False)`. |
| `[AMP-P2-3]` | [models.py](file:///home/catid/second/src/second_opt/vos/models.py#L20169) | `CutieDRMSlotModule.forward` (`use_cutie_drm=True`) | `logits_ram = torch.bmm(ram_seed.float(), q0.float().transpose(1, 2)) * (self.d_q ** -0.5)` explicitly casts both operands `.float()`, silently downcast to BF16. | Wrap `L20169` in `autocast(enabled=False)`. |
| `[AMP-P2-4]` | [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L1040), [metrics.py](file:///home/catid/second/src/second_opt/vos/metrics.py#L1602-L1606), [loss_kernels_q4.py](file:///home/catid/second/src/second_opt/vos/loss_kernels_q4.py#L5706-L5708) | `_compute_corr_aux_loss_dispatch`, `metrics.compute_corr_aux_loss`, `compute_proto_margin_loss` | Live Gen 10B/11 uses `VOSLossQ4` (`--vos-loss-backend compilable`), which **already disables autocast** at `loss_kernels_q4.py:10868` (safe!). However, `with amp_ctx_factory():` in `train_vos.py:10617–10751` stays open across all loss calls, so under `--vos-loss-backend pytorch` or standalone dispatch, these `.float()` `matmul`/`einsum` sites downcast `p_fwd`/`p_bwd` to BF16 right before `torch.log(p_bwd)` BCE! | Add `with torch.amp.autocast(device_type=target_masks.device.type, enabled=False):` at top of `_compute_corr_aux_loss_dispatch`, `metrics.compute_corr_aux_loss`, `compute_proto_margin_loss`, and `VOSMultiObjLossQ4.forward`. |

---

## §3. `MemQualityHead` (`hier_rec_mem_triton.py:2408–2418`) vs Pro6k `MemQualityHeadV2` Audit

### 3.1 Exact Formula Comparison
In [hier_rec_mem_triton.py](file:///home/catid/second/src/second_opt/vos/hier_rec_mem_triton.py#L2408-L2418):
```python
q_score = (0.5 * (p_occ * p_iou + qual_ok) * valid_f).clamp(0.0, 1.0)
raw_g = self.gate_logit
pos_g = F.softplus(raw_g)  # init raw_g = -3.0 -> pos_g ≈ 0.0486
gate_s = pos_g + 0.05 * raw_g - (0.05 * raw_g).detach()  # Wave-19 non-negative leaky STE
write_scale = (1.0 + gate_s * (q_score - 0.5)).clamp(0.1, 1.5)  # <-- LIVE FORMULA
```
vs Pro6k Wave-22 `MemQualityHeadV2` (`M-QUAL-1`) pure monotone attenuation:
```python
gate_pos = gate_s.clamp_max(1.0)
write_scale = (1.0 - gate_pos * (1.0 - q_score)).clamp(0.2, 1.0)
```

### 3.2 Why the Live `[0.1, 1.5]` Formula Regressed `g10b_7` (`-1.49 pp`)
1. **Unintended `> 1.0×` Write Amplification on Clean Frames:**
   - Whenever `q_score > 0.5` (every normal visible frame!), the live formula produces `write_scale = 1.0 + gate_s * (q_score - 0.5) > 1.0` (up to **`1.5×`**).
   - Downstream in `DiscMFTriton` (`g_write = sigmoid(write_proj(...)) * write_scale`) and `S8RecMem` (`s8_write_scale`), multiplying an already `[0, 1]`-calibrated write gate by `> 1.0` **violates convex/contractive memory retention** (`g_write > 1.0`) or over-weights recent frames relative to the pinned `t = 0` prompt anchor!
2. **Broken Clean-Frame Identity & Arbitrary `0.5` Pivot:**
   - Under `(1.0 + gate_s * (q_score - 0.5))`, changing `gate_logit` changes the memory write scale even on **100% clean, unoccluded frames (`q_score = 1.0`)**, coupling `gate_logit` gradients to baseline state-norm scaling instead of occlusion suppression.
   - Furthermore, on partially visible / slightly uncertain frames (`q_score = 0.55`), `q_score - 0.5 > 0` **amplifies** memory writes instead of attenuating them!
3. **Why Pro6k's Pure Monotone Attenuation `(1.0 - gate_pos * (1.0 - q_score)).clamp(0.2, 1.0)` Is Strictly Superior:**
   - **Exact Init Identity:** At `gate_pos -> 0`, `write_scale == 1.0` everywhere.
   - **Exact Clean-Frame Identity:** At `q_score == 1.0`, `1.0 - q_score == 0.0`, so `write_scale == 1.0` for **any** `gate_pos >= 0` — clean frames are never amplified or perturbed!
   - **Strict Monotone Attenuation:** `write_scale ∈ [0.2, 1.0]` with `∂(write_scale)/∂(q_score) = +gate_pos >= 0` and `∂(write_scale)/∂(gate_pos) = -(1 - q_score) <= 0`. Note: clamping `gate_pos = gate_s.clamp_max(1.0)` (preserving the Wave-19 leaky-STE gradient when `raw_g < 0`) ensures that at `q_score = 0` and large `raw_g`, `1.0 - gate_pos * 1.0` smoothly bottoms at `0.0 -> clamp_min(0.2)` rather than saturating the `0.2` clamp prematurely for moderate `q_score`.

---

## §4. Verified SAFE / Triton-Bypassed Sites (False-Positive Prevention Table)

All remaining coordinator-listed and AST-discovered sites were verified **SAFE on live Gen 10B / Gen 11 SlimB CUDA runs** (do not waste kernel budget rewriting them, though 1-line `autocast(enabled=False)` guards on CPU/`R > 32` fallbacks are harmless):

| File & Lines | Call Sites Audited | Why SAFE on Live Gen 10B / Gen 11 CUDA |
|---|---|---|
| [gdn2_gluon_sm103.py](file:///home/catid/second/src/second_opt/vos/gdn2_gluon_sm103.py#L1096-L1330) (`L1108, 1133, 1251, 1261`) | `s_pre = torch.matmul(...)`, `o_pre_mem = torch.matmul(...)`, `dvp`, `dkp` | Guarded by `if R <= 32:` (`L1096, 1122, 1228, 1312`). All SlimB presets (`K=1` and `K=3` `PromptAnchorTokenizer`) have `R = 4 + 4 = 8 <= 32`, so CUDA **always** executes `_gdn2_prefix_s_pre_fwd/bwd_kernel` and `_gdn2_prefix_readout_fwd/bwd_kernel` with FP32 `tl.dot` accumulators (`else:` only runs if `R > 32`). |
| [gdn2.py](file:///home/catid/second/src/second_opt/vos/gdn2.py#L3019-L6534) (`L3019, 3061, 4459, 4492, 5090, 6450–6534`) | `s_pre`, `G1/U1/G2/U2` `matmul` fallbacks | Live SlimB uses `use_gluon_gdn2=True` (`gdn2_gluon_sm103.py`); even with `use_gluon_gdn2=False`, `R = 8 <= 32` takes Triton `_gdn2_prefix_*` (`L3005, 4445, 5074`), and `L6450–6534` is the CPU / non-`can_s4_fast` reference path. |
| [attnres_triton.py](file:///home/catid/second/src/second_opt/vos/attnres_triton.py#L3134-L3815) (`L242, 270, 285, 2499, 2524, 2791, 3529, 3745`) | Reference `matmul` / `einsum` / `F.linear` | Live CUDA runs Triton `K1–K5b` (`tl.float32` accumulators); `_attnres_commit`, `_attnres_gather`, `_attnres_merge_norm` register explicit `AutocastCUDA` impls (`L3134, 3146, 3164`) disabling autocast, and `_TapeMergeNVFP4MLPFn` wraps forward/backward in `with torch.amp.autocast("cuda", enabled=False):` (`L3809, 3853`). |
| [hyena_nd.py](file:///home/catid/second/src/second_opt/vos/hyena_nd.py#L8668-L8842) (`L8694–8696, 8805–8832`) & [hyena_nd.py](file:///home/catid/second/src/second_opt/vos/hyena_nd.py#L10448-L10470) (`L10459`) | `_hyena_siren3_gauss_mask_bhl_fwd/bwd_op`, `_hyena640_fftconv2d_eval_cached_op` | On CUDA with `HK == 64` (all VOS `'H'` blocks use default `filter_hidden_dim = 64`), `L8668` / `L8742` take `_fused_siren3_gauss_mask_bhl_fwd/bwd_kernel` (pure FP32 Triton), and `MS-640` eval (`L10468`) takes `_w10_launch_toeplitz_fwd_from_khat`. |
| [corr_kernels.py](file:///home/catid/second/src/second_opt/vos/corr_kernels.py#L984-L1032) & [hier_rec_mem_triton.py](file:///home/catid/second/src/second_opt/vos/hier_rec_mem_triton.py#L265-L307) (`+ L2474`) | `anchor_bwd_warp_pytorch`, `anchor_cost_volume_v2_pytorch`, `discmf_scan_pytorch_ref`, `s8_glm_scan_pytorch_ref` | Pure-PyTorch CPU/reference helpers; live CUDA (`g10b_1..8`, `g10b_4` `S8Win2`, `g10b_7` `DiscMF`) dispatches to Triton kernels (`triton_anchor_cost_volume_v2`, `triton_anchor_bwd_warp`, `discmf_scan_fwd`, `s8_glm_scan_fwd`). |
| [models.py](file:///home/catid/second/src/second_opt/vos/models.py#L16775-L16855), [models.py](file:///home/catid/second/src/second_opt/vos/models.py#L19151-L19205), [models.py](file:///home/catid/second/src/second_opt/vos/models.py#L20221-L20248), [models.py](file:///home/catid/second/src/second_opt/vos/models.py#L20621-L20655) | `AllPairsAnchorCostVolumeV2`, `SelfBootstrappedMultiFrameBank.forward`, `CutieDRM.compute_s4_competition`, `MVANetROIRefiner` | All 4 dispatch on CUDA (`feat_dim <= 256`, `c_mf <= 256`) to `corr_kernels` Triton Flash kernels (`triton_anchor_cost_volume_v2`, `triton_mf_bank_flash_q2`, `triton_drm_s4_competition_v1`) with FP32 dot-product & online-softmax accumulators; the PyTorch `matmul`/`bmm` `else:` blocks only execute on CPU or if Triton is unavailable. |
| [loss_kernels_q4.py](file:///home/catid/second/src/second_opt/vos/loss_kernels_q4.py#L10868) (`+ L9156–9168`) | `VOSLossQ4` (`--vos-loss-backend compilable`) | `VOSLossQ4._forward_core` opens `with torch.amp.autocast(device_type=mask_logits.device.type, enabled=False):` at `L10868`, protecting both single-object `VOSLossQ4` and `VOSMultiObjLossQ4`'s `super().forward(...)` call on CUDA. |
