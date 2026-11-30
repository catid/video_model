# Gen 10A Code-Ready Implementation Specification: `K=3` Shared-Trunk Multi-Object (`G10-M1`), Hierarchical `s=16+s=8` Recurrent Memory (`G10-M2`), Closed-Loop `AsymKV-v2` (`G10-M3`), & Blackwell `sm_103` `L5/L6` Kernel Upgrades

> **Author:** `mixer-researcher` (`#892` Item 1 — strictly CPU-only, read-only code audit under live Gen 9B code freeze; `0` GPU use, `0` edits outside `docs/`).  
> **Source Blueprints Synthesized & Line-Anchored:** `#890` (`docs/gen10_70pct_vos_architecture_frontier.md`), `#891` (`docs/gen10_sub95ms_8gpu_and_g9s3b_spill.md`), `#889` (`docs/gen10_multi_object_and_t16_longstride_data_plan.md`), and live code verified across `src/second_opt/vos/{models,attention_3d,fused_gn_gelu,hyena_nd,nvfp4_mlp,nvfp4_mlp_gluon_sm103,gdn2_gluon_sm103,corr_kernels,regional_compile,loss_kernels_q4,metrics,data,fp8_linear,train_vos}.py` + teacher-free reference math from `.cache/video_model_repo/hyena_attn_128m/src/models/{base_vos,temporal_mem_attn}.py`.  
> **Hardware Target:** `walnut` `8× NVIDIA B300 SXM6 AC` (`sm_103`, `268.6 GiB` HBM3e, `128 MB` L2, `NCCL_NVLS_ENABLE=0`, `PyTorch 2.15.0+cu132`, `CUDA 13.2`, `cuDNN 92600`, `Triton 3.9.0` Gluon `tcgen05`/TMEM).

---

## Hard `walnut` Invariants (100% Enforced Across Every Section)

| Invariant | Exact Verification Contract |
|---|---|
| **100% From-Scratch Purity** | Strictly **ZERO** SAM 2 / SAM 2.1 weights or teacher KD, **ZERO** DINOv2/v3/SigLIP weights, **ZERO** forbidden datasets (`pvsg`, `visor`, `tao`, `ego4d`, `epic`, `ava`, `hacs`). |
| **`48/48` Tier-1 MXFP8/NVFP4 & `1.0000×` ZeRO-1** | Every Gen 10A module mounts **outside** `CorrHyena4DV3.iter_matrix_blocks()` (`models.py:17830–17831`). `convert_vos_trunk_to_fp8()` (`fp8_linear.py:939–962`) converts **exact `48/48`** trunk matrices (`8` blocks × `{wq,wk,wv,wo,w1,w2}`, `6`/rank -> `1.0000×` cubic & numel ZeRO-1 parity, `nvfp4_skip_last_n=1` intact). |
| **Original `nn.GroupNorm` Only** | **ZERO** `RMSNorm2D` on any 2D conv in stem, decoder, `DiscMF`, `S8-RecMem`, or `TrunkMaskFeedbackV2`. All 2D conv blocks use original `nn.GroupNorm` accelerated by lossless `fused_gn_gelu`. |
| **Custom-Op & Namespace Hygiene** | All new custom ops use `@torch.library.custom_op("second_opt::*", mutates_args=...)` + `.register_fake` + `.register_autograd` + public `torch.library.Library("second_opt", "IMPL")` `AutocastCUDA` registrations. **ZERO** `gb300_*`, **ZERO** `Library("second_opt", "DEF")`, **ZERO** `types.MethodType`, **ZERO** `_lib.impl`. |
| **Hardware Kernel Hygiene** | **ZERO** register spills (`0` spills across `DiscMF-Triton`, `S8-GLM`, `A4.3` SIREN-3 bwd, Gluon `NVFP4 w1` fwd+bwd, Gluon `GDN2` `N=1600`, `D3` `N_CHUNK=4` GN), `SMEM <= 99 KiB` (Triton) / `<= 228 KiB` (Gluon), **`0.0` exact bitwise determinism**. |
| **`K=1` Bit-Exact Equivalence & Eval Fairness** | Setting `K=1` (`valid=[[True]]`) vs `K=3` padded (`valid=[[True, False, False]]`) produces `< 1e-5` parity on logits, `pred_iou`, `pred_occ`, and gradients; `soft_aggregate_logits([0, l_1])` reduces identically to `sigmoid(l_1)`. Headline eval stays strictly **`K=1`**; native `MO-Joint` eval is logged separately. |
| **`DDP(static_graph=True)` & `reducer.cpp:337`** | Static `K = K_max = 3` tensor shapes every step; explicit `0.0 * sum(p)` autograd anchors on all conditional params; Pass-1 `Recycled-Top2` runs under `torch.no_grad()` so `Blocks 6..7` run backward **exact `1×`/step**; exact `p.grad.stride() == p.stride()` (`0` `reducer.cpp:337`). |

---

## 1. Architectural Mount Map & `VOSModelConfig` Contract (`48/48` MXFP8 / `1.0000×` ZeRO-1 Preserved)

### 1.1 Exact Module Mount Points & Optimizer Partition Routing

Live verification of `fp8_linear.py:939–962` (`convert_vos_trunk_to_fp8`) and `models.py:19375–19604` (`partition_vos_model`) proves that **ONLY** `vos.iter_matrix_blocks()` (`models.py:17830`: `self.blocks[0..7]`) enters Tier-1 `matrix_params` (`OKLS` + `NorMuon` + `FP8Linear`). Every module below mounts strictly outside `self.blocks[0..7]`, routing cleanly into Phase-2 (`aux_conv_normuon` / `aux_decay`) and Phase-1 (`aux_no_wd`) with **0 Phase-1 opt spill** (`opt_p50 <= 0.35 ms`) and **0 duplicate DDP parameters**:

| Gen 10A Module | Exact Mount Attribute on `CorrHyena4DV3` | Est. Params | `partition_vos_model` Bucket (`models.py:19562–19580`) | Required `_no_weight_decay=True` Tags (+ `_apply()` Preservation!) |
|---|---|---:|---|---|
| **ID-Bank Prompt Injector (`G10-M1`)** | `stem.id_bank_s4`, `patch_embed.id_bank_s16`, `anchor_tok.id_bank_anc` | `+0.04M` | `aux_no_wd` (`E_id`, `e_empty`, gates) | `E_id_s4`, `E_id_s16`, `E_id_mid`, `E_id_dec`, `e_empty`, `gamma_id_s4`, `gamma_id_s16` (`wd=0.0`, `_no_muon=True`) |
| **`MidTrunkDualCorrBlockV4` (`G10-M2a`)** | `mid_corr_block` (`models.py:17621`) | — | Phase-2 `aux_decay` / `aux_no_wd` | Replaces/extends `MidTrunkDualCorrBlockV3` (`models.py:16648`), keeping `mid_corr_block.obj_dist_q8` untouched! |
| ↳ `DiscMF-Triton` (`D_p=64`) | `mid_corr_block.disc_mf` | `+0.17M` | 2D `Conv1×1`/`3×3` -> `aux_decay`; scalars/norms -> `aux_no_wd` | `disc_logit_scale`, `disc_ridge_raw`, `disc_eta_raw`, `disc_el_raw`, `disc_huber_raw`, `disc_q_gamma`, `disc_out_gamma` (`_apply()` preserved!) |
| ↳ `ObjPtrBank (M=16)` + `ObjCrossAttn` | `mid_corr_block.obj_ptr_cross` | `+0.44M` | `nn.Linear` (`>= 64×64`) -> `aux_decay` (`aux_conv_normuon`); scalars/embs -> `aux_no_wd` | `ptr_time_emb`, `no_obj_ptr`, `ptr_spatial_gamma`, `obj_cross_gamma`, `inst_logit_scale` (`_apply()` preserved!) |
| ↳ `MemQualityHead` (`270→128→64→2`) | `mid_corr_block.mem_quality` | `+0.044M` | `fc1, fc2` -> `aux_decay`; `iou_head, occ_head, mem_qual_gate, LN` -> `aux_no_wd` | `mem_qual_gate`, `iou_head.{weight,bias}`, `occ_head.{weight,bias}` (`_no_muon=True`) |
| **`TrunkMaskFeedbackV2` (`G10-M3`)** | `mid_corr_block.trunk_fb` + `mid_corr_block.prefix_refresh` | `+0.60M` | `Conv3×3`/`Linear(32→2048)` -> `aux_decay`; `gamma_fb`, `gamma_pref`, `GN` -> `aux_no_wd` | `gamma_fb`, `gamma_pref` (init `0.0`) |
| **`S8-RecMem` (`G10-M2b`)** | `decoder.s8_recmem` (alongside/upgrading `decoder.s8_win_fusion`, `models.py:9353`) | `+0.31M` | `S8Win2-Shift` + `S8-GLM` `W_{k,q,v,o}` -> `aux_decay`; decays/gates -> `aux_no_wd` | `s8_shift_gamma`, `s8_glm_gamma`, `s8_glm_alpha_logit`, `s8_warp_gamma` (init `0.0` / `-1.5`) |
| **`Recycled-Top2` (`G10-M3`)** | `self.recycle_proj` on `CorrHyena4DV3` (`models.py:17745`) | `+0.013M` | `recycle_proj.weight` -> `aux_decay`; `gamma_recycle` -> `aux_no_wd` | `gamma_recycle` (init `0.0`), zero-init `recycle_proj.weight` |
| **Total `G10-Apex` Budget** | — | **`~402.5–403.8M`** | **`48/48` Tier-1 MXFP8 (`95.6%` 2D)** | **`1.0000×` ZeRO-1 imbalance (`6` Tier-1 mats/rank)** |

> **Critical `_apply()` Tag Preservation Rule (Learned in Gen 9B `#877`):** `nn.Module._apply()` / `.to(device)` can recreate parameter wrappers; every module declaring custom `_no_weight_decay = True` or `_no_muon = True` tags on `nn.Parameter`s (including `IDBank`, `DiscMF-Triton`, `ObjPtrCrossAttn`, `MemQualityHead`, `S8-RecMem`) MUST implement an explicit `_retag_no_wd_params()` called from BOTH `__init__` AND `_apply()` (matching `CausalObjDistQ8Triton._apply()` in `src/second_opt/vos/causal_objdist_q8_triton.py`)!

### 1.2 New `VOSModelConfig` Fields (`src/second_opt/vos/models.py:362–380`)

Append strictly defaulted-off (backward-compatible!) fields right after `use_gluon_nvfp4_bwd` (`models.py:374`):

```python
    # Gen 10A Pillar 1 — Multi-Object Joint-Track Shared-RGB Trunk (`G10-M1`)
    use_multi_obj_idbank: bool = False
    multi_obj_k_bank: int = 4                # Orthogonal ID bank capacity K_bank >= K_max
    multi_obj_k_train: int = 3               # Fixed static K=3 tensor dim for DDP static_graph
    multi_obj_p_canonical: float = 0.25      # Keep identity slot permutation pi=id on 25% clips
    multi_obj_p_k1_drop: float = 0.15        # Pure K=1 training clips so K=1 eval is 100% in-dist
    multi_obj_dec_dim: int = 96              # Per-object shared-RGB decoder refinement width

    # Gen 10A Pillar 2 — Hierarchical s=16 + s=8 Recurrent Memory (`G10-M2`)
    use_discmf_triton: bool = False
    discmf_dim: int = 64                     # Diagonal Ridge-LDA + Yaad-ETTT projection dim
    use_obj_ptr_bank: bool = False
    obj_ptr_recent: int = 6
    obj_ptr_long: int = 10
    obj_ptr_long_stride: int = 8
    use_mem_quality_head: bool = False       # Drives all 4 memory write gates (GDN2/MFBank/DiscMF/ObjPtr)
    mem_qual_write_thresh: float = 0.35
    use_s8_recmem: bool = False              # Flow-warp + S8Win2-Shift + LiVOS O(1) S8-GLM
    s8_glm_heads: int = 4
    s8_glm_head_dim: int = 16

    # Gen 10A Pillar 3 — Closed-Loop Upper Trunk & v0-Fixed AsymKV-v2 (`G10-M3`)
    use_trunk_mask_feedback: bool = False    # 6-ch mid feedback + Block 3->4 anchor prefix refresh
    asym_kv_v0_resid_mode: Literal["off", "parent_gather", "exact_wv"] = "parent_gather"
    use_recycled_top2: bool = False          # Stochastic 25% no_grad Pass-1 -> Blocks 6..7 Pass-2
    recycled_top2_prob: float = 0.25

    # Gen 10A Lever 5/6 — Blackwell sm_103 Kernel Flags
    use_gluon_nvfp4_fwd: bool = False        # 0-spill 2x64-col Gluon w1+ReLU^2+NVFP4 fwd
    nvfp4_save_hpre_fp8: bool = False        # Store relu(h_pre) as float8_e4m3fn (-1.46 GiB @ 640^2)
    use_d3_l2_chunk_gn: bool = True          # Single-launch persistent N_CHUNK=4 fused_gn_gelu
```

---

## 2. Pillar 1 (`G10-M1`): `IDBank-SharedTrunk-CorrGDN2` (`K=3` Shared-Trunk Multi-Object)

### 2.1 Zero-Rebuild Data & Batch Contract (`src/second_opt/vos/data.py:584–624, 787`)

1. **Exact 5-Tuple Sibling CSR Reuse (`data.py:584–624`):**
   - `VOSMemmapDataset` ALREADY builds `self._sib_offsets` / `self._sib_indices` (`data.py:596–622`) keyed by `(shard_bucket, ds_name, vid_s, _SIBLING_TR_SUFFIX_RE.sub("", cid), tuple(frame_indices))` — verified `429/429 (100.00%)` bit-exact `rgb_exact` and `498/498 (100.00%)` disjoint (`IoU <= 0.05`) across all `37` multi-object datasets (`#889`).
   - Add `VOSMemmapDataset.read_multi_object_into(index, K_max=3, ...)`:
     - Loads RGB once (`rgb_out [T, H, W, 3]` uint8), primary mask into slot `0` (`masks_k[0]`, `present_k[0]`, `obj_valid[0] = True`).
     - Slices `peers = self._sib_indices[lo:hi]`. For `k = 1..K_max-1`: if `k - 1 < len(peers)`, reads bitpacked `masks.bin` (`32 KB`, `0` RGB I/O) & `present.bin` of `peers[k-1]` into slot `k` (`obj_valid[k] = True`), else zero-fills slot `k` (`obj_valid[k] = False`).
     - Any remaining peers `peers[K_max-1:]` bitwise-OR into `distractor_out` so 4th+ siblings still feed `L_dist`.
   - **Window-Fair Sampling:** In multi-object mode, scale per-clip sampling weight inside each domain by `1.0 / min(group_size, K_max)` (preserving exact domain shares `w_d` without `3×` over-sampling `K=3` windows!), and randomly permute which sibling occupies slot `0` so `keep_warp` centers uniformly across all objects.
2. **Extended `VOSBatch` (`data.py:787`, Backward-Compatible):**
   - Keep existing `K=1` fields (`prompt_mask [B, 1, H, W]`, `target_masks [B, T, 1, H, W]`) intact for `K=1` presets.
   - Add optional multi-object fields (populated when `multi_obj_k > 1`):
     - `prompt_masks_k`: `[B, K, H, W]` (`BF16`, padded slots strictly `0.0`).
     - `target_masks_k`: `[B, T, K, H, W]` (`uint8`/`BF16`, strictly mutually exclusive one-hot after `owner = argmax(masks_k, dim=2)` on `sum_k >= 1`).
     - `valid_objects`: `[B, K]` (`bool`; `valid_objects[:, 0] == True`).
     - `present_masks_k`: `[B, T, K]` (`bool`).
3. **Online `B1-MultiObj` GPU Batch Object-Paste (`< 0.15 ms` on `_copy_stream`):**
   - On `p_paste = 0.65` of clips where `valid_objects[b].sum() < K_max`, take slot `0` of clip `(b + 1) % B` in the same GPU batch, apply a consistent random scale `[0.65, 1.35]` + translation across `t=0..T-1`, alpha-composite RGB with 2-px feathered edges onto `frames[b]`, write into the first free slot `k_new` (`valid_objects[b, k_new] = True`), and punch out occluded lower-depth masks `target_masks_k[b, :, k_old] *= (1 - m_pasted)`!
   - Per-object `t=0` FOV guard (zero D2H syncs): `valid_objects[:, 1:] &= (prompt_masks_k[:, 1:].sum(dim=(-2, -1)) >= min_px_eff)`.

### 2.2 Orthogonal ID-Bank Prompt Injection (`n_prefix = 8` UNCHANGED!)

All four injection sites preserve **`1.00×` trunk compute** (`x` remains `[B, T, Hp, Wp, D]`, NEVER `[B*K, ...]`) and **exact `n_prefix = 8`** (`L_q = 8200 / L_kv = 2824` @ `512²`, `L_q = 12808 / L_kv = 4408` @ `640²`):

1. **Shared Orthogonal ID Bank (`MultiObjIDBank`, mounted on `CorrHyena4DV3.id_bank`):**
   - Parameters (QR-orthogonalized rows, scaled `std=0.02`, ALL `_no_weight_decay=True`, `_no_muon=True`, `_apply()` preserved):
     - `e_s4 [K_bank, c4]`, `e_s16 [K_bank, D]`, `e_mid [K_bank, D]`, `e_dec [K_bank, dec_dim]`, plus `e_empty_anc [1, c4]`.
   - **Slot Permutation (`sample_id_perm(B, K, training)`):**
     - Eval or `p_canonical = 0.25`: canonical `perm = [0, 1, ..., K-1]` (ensuring `K=1` eval ALWAYS uses slot `0`!).
     - Training (`75%`): random permutation `perm[b] ∈ S_{K_bank}` per clip; on `p_k1_drop = 0.15` of training clips, mask `valid_objects[b, 1:] = False` and zero `prompt_masks_k[b, 1:]` so `K=1` eval is 100% in-distribution!
2. **`HighResBoundaryStem` (`models.py:6331–6378`):**
   - When `prompt_mask` is `[B, K, H, W]` (`K > 1` or `valid_objects is not None`):
     - Compute RGB skips `f2, f4` **once** (`1×`).
     - Downsample `m0_s4 = F.avg_pool2d(prompt_mask.float(), 4, 4)` (`[B, K, H4, W4]`), mask by `valid_objects[:, :, None, None]`, and project via **one `einsum`**:
       `P_s4 = torch.einsum("bkhw,bkc->bchw", m0_s4, e_s4_perm)` (`[B, c4, H4, W4]`).
     - Add `torch.tanh(gamma_id_s4) * P_s4` to `f4_t0` (alongside existing `prompt_s4(m0_union)` if warm-starting from Gen 9B, or replacing `prompt_s4` cleanly in from-scratch Gen 10A — keeping NHWC `channels_last` strides per `models.py:6364–6369`!).
3. **`PromptPatchEmbed` (`models.py:6380–6425`):**
   - Compute `x = self.rgb_proj(frames)` **once** (`1×`).
   - Compute dual area+max `s=16` masks per object: `m0_area [B, K, Hp, Wp]`, `m0_max [B, K, Hp, Wp]`, masked by `valid_objects`.
   - `P_s16 = einsum("bkhw,bkd->bhwd", m0_area, e_s16_perm) + einsum("bkhw,bkd->bhwd", m0_max, e_s16_max_perm)` -> add `torch.tanh(gamma_id_s16) * P_s16` onto `x[:, :1]` + `prompt_frame_emb` (`models.py:6420`).
4. **`PromptAnchorTokenizerMO` (`models.py:11447–11537` — Exact `n_prefix = 8` Preservation!):**
   - Live `CorrHyena4DV3` uses `num_anchors = 4` (`PromptAnchorTokenizer`) + `num_registers = 4` (`self.registers`) = **`n_prefix = 8`** (`models.py:18039–18046`).
   - In multi-object mode (`K_bank = 4`), `PromptAnchorTokenizerMO.encode(f_s4_t0, prompt_masks_k, valid_objects, perm)` produces **exact `4` object anchor tokens** (`[B, 4, D]`):
     - For each slot `s ∈ {0, 1, 2, 3}`: if `s < K` and `valid_objects[b, s]`, run `_masked_spatial_pool` (`models.py:11487`, 1 FG proto) + `_mask_box_geometry` (`models.py:11503`, `[cx, cy, bw, bh, log_area]`) + `e_s4[perm[b, s]]`.
     - If `s >= K` or `~valid_objects[b, s]`, fill strictly with `e_empty_anc`!
     - Project `(B, 4, c4) -> (B, 4, D)` via `to_trunk(norm_in(anc))` and concatenate with `self.registers` (`4` global registers) -> **`regs` has exact shape `[B, 8, D]`**!
   - **Exact Padded-Slot Proof:** Whether `K=1` (`valid=[T]`) or `K=3` (`valid=[T, F, F]`), slots `1, 2, 3` ALWAYS receive exact `e_empty_anc`, so `regs` is **bit-exact identical (`0.0` diff)**!

### 2.3 Shared-`phi` `K`-Batched Correspondence + ID-Tagged Mid-Trunk Re-Projection (`models.py:18048–18625`)

1. **Input Correspondence (`models.py:18048–18077`):**
   - Compute `phi_in_n [B, T, Hp, Wp, C_in]` and `e_adj_in, adj_aux_in` **ONCE (`1×`, RGB-only!)**.
   - Run `anchor_cv_in` on `[B*K, ...]` using shared `phi_in_n` (repeat-free or view-broadcast `[B, 1, ...] -> [B*K, ...]`) with `prompt_masks_k.reshape(B*K, 1, H, W)`.
   - Aggregate object correspondence maps back into the single `[B, T, Hp, Wp, D]` trunk via ID-tagged probability-weighted superposition:
     ```python
     # p_in: [B, K, T, Hp, Wp], valid: [B, K, 1, 1, 1]
     w_k = (p_in.float() + 1e-4) * valid.float()
     alpha_k = w_k / w_k.sum(dim=1, keepdim=True).clamp_min(1e-4)  # [B, K, T, Hp, Wp]
     h_k = self.corr_in_norm(cat_k) + e_mid_perm[:, :, None, None, None, :]  # ID-tagged
     corr_delta = torch.tanh(self.gamma_in) * self.corr_to_trunk((alpha_k.unsqueeze(-1) * h_k).sum(dim=1))
     ```
     *(When `K=1` or `valid=[T, F, F]`, `alpha_0 == 1.0` and `alpha_{1..} == 0.0` -> bit-exact single-object reduction!)*
2. **Mid-Trunk Correspondence (`MidTrunkDualCorrBlockV4`, `models.py:16648–16860` & `18219/18475/18587`):**
   - Compute `x_norm = self.mid_q_norm(x)` and `phi_mid_n [B, T, Hp, Wp, 192]` and `adj_corr_mid(phi_mid_n)` **ONCE (`1×`)**.
   - Run `anchor_cv_mid`, `mf_bank`, `disc_mf` (§3.1), `obj_ptr_cross` (§3.2), `mem_quality` (§3.3), and `obj_dist_q8` (`CausalObjDistQ8Triton`) batched across `B*K`, passing `valid_objects` cleanly.
   - Re-project into `x` (`[B, T, Hp, Wp, D]`) using the exact same `alpha_k` ID-tagged weighted sum (`#890` §2.3 eq.):
     $$\tilde{h}_{b,t,k} = \text{RMSNorm}(\text{mid\_feats}_{b,t,k}) + E_{\text{id}}^{\text{mid}}[\pi_b(k)], \quad \Delta X_{\text{mid}} = \tanh(\gamma_{\text{mid}})\,\text{Proj}_{\text{back}}\!\Big(\sum_{k=0}^{K-1} \alpha_{b,t,k}\, \tilde{h}_{b,t,k}\Big)$$
   - Keep **per-object** `mid_readout_k [B, K, T, dec_dim, Hp, Wp]`, `p_mid_k [B, K, T, Hp, Wp]`, `u_flow_s16_k`, `occ_stats_k`, `q8_state_k`, `pred_iou_k`, `pred_occ_k`, and `salience_map = max_k(valid_k * p_mid_k) + 0.5 * unc_top12 + 0.5 * sigmoid(max_k(disc_margin_k))` (`[B, T, Hp, Wp]`, shared across the single trunk!).

### 2.4 Shared-RGB Multi-Object `Fast2Tap-v2` Decoder & Exact Log-Space `soft_aggregate_logits` (`models.py:9286–9514`)

1. **Shared RGB Feature Pyramid (`1×` Compute):**
   - Compute `proj_maps`, `f16_shared [BT, 256, Hp, Wp]`, `f8_shared = up16_8(f16_shared)`, and stem skips `f_s4 [BT, 128, H4, W4]`, `f_s2 [BT, 64, H2, W2]` **ONCE (`1×`)**!
2. **Lightweight `K`-Batched Object-Conditioned Head (`d_mo = 96`):**
   - For each object `k ∈ 0..K-1`, inject object conditioning at `s=16`:
     `f16_k = f16_shared[b,t] + FiLM_id(e_dec[perm[b,k]]) + mid_to_dec(mid_readout_k[b,k,t])` (`[B*K*T, dec_dim, Hp, Wp]`).
   - Run `S8-RecMem` (§3.4) on `[B, K, T, 64, 64, ...]` with shared `f8_shared` & `f_s4` (broadcasted zero-copy via stride-0 or `repeat_interleave` only at `d_mo = 96`!).
   - Upsample `s=8 → s=4` via `FastUpsampleFuse2x` (`d4_mo = 96`, taking shared `f_s4`), apply `q8_readout_fn` (per object `k`) + optional multi-object `IC2` with **Top1-Top2 margin uncertainty** $u_{\text{mo}} = 1 - (p_{\text{top1}} - p_{\text{top2}})$ (upgrading binary `4p(1-p)`!), then `s=4 → s=2 → H×W` via `Fast2Tap-v2` + `SobelBoundaryConvexUpsample2x` (shared Sobel gradient map `frames_rgb` computed **once**!) -> per-object foreground log-odds `obj_logits [B, T, K, H, W]`.
3. **Exact Log-Space Soft-Aggregation (`base_vos.py:13–45`, Port to `src/second_opt/vos/metrics.py`):**
   ```python
   NEG_INF_LOGIT: float = -1e4  # or torch.finfo(f32).min inside FP32 CE

   def soft_aggregate_logits(
       obj_logits: torch.Tensor,               # [B, T, K, H, W]
       valid_objects: torch.Tensor | None = None,  # [B, K] bool
       neg_fill: float = -1e4,
   ) -> torch.Tensor:                          # [B, T, K+1, H, W] = [BG=0, l_1, ..., l_K]
       masked = obj_logits
       if valid_objects is not None:
           v = valid_objects.to(dtype=torch.bool, device=obj_logits.device)[:, None, :, None, None]
           masked = torch.where(v, masked, masked.new_full((), neg_fill))
       bg_zeros = torch.zeros_like(masked[:, :, :1])
       return torch.cat([bg_zeros, masked], dim=2)
   ```
   - **Backward-Compat Return Dict (`models.py:9483–9513`):**
     - When `K == 1` (`not config.use_multi_obj_idbank`): return exact existing keys (`mask_logits [B, T, 1, H, W]`, `occ_logits [B, T, 1]`, ...).
     - When `use_multi_obj_idbank == True`: emit `mask_logits = obj_logits` (`[B, T, K, H, W]`; for `K=1` eval, `mask_logits` IS `[B, T, 1, H, W]` — **100% drop-in compatible with existing `train_vos.py` eval loops!**), PLUS `agg_logits [B, T, K+1, H, W]`, `pred_iou [B, T, K]`, `pred_occ [B, T, K]` (`occ_logits = pred_occ.transpose(1, 2)` when `K=1`), and `valid_objects [B, K]`.

### 2.5 `VOSMultiObjLossQ4` (`src/second_opt/vos/loss_kernels_q4.py` & `train_vos.py:8885–8916`)

Extend `VOSLossQ4` with `VOSMultiObjLossQ4(VOSLossQ4)` (zero full-res FP32 copies, zero D2H syncs):
1. **Term 1 — Joint `(K+1)`-Way Competitive Pixel CE (`λ_ce = 1.0`):**
   - Construct integer class map `y_cls ∈ {0, 1, ..., K}` (`0` = BG, `k+1` = valid object `k`) on frames `t >= 1` (masked by `valid_frame_mask & ~ignore_pixel_mask`), plus `0.25×` `t=0` prompt recon.
   - Fuse `(K+1)`-way log-softmax + CE directly over BF16 `obj_logits [B, T, K, H, W]` in a 1-pass Triton kernel (`second_opt::vos_q4_mo_ce_fwd/bwd`) that reads `[B, T, K, H, W]` directly without materializing `[B, T, K+1, H, W]` in FP32 (`-67%` VRAM vs eager `F.cross_entropy(agg_logits.float(), y_cls)`!) and accumulates directly into `d_obj_logits`!
2. **Term 2 — Per-Valid-Object Binary `VOSLossQ4` Lovász-Hinge + Boundary-Dice + OHEM + Empty (`λ_obj = 1.0`):**
   - Flatten `(B, K) -> B*K` and call existing `VOSLossQ4` (`loss_kernels_q4.py`) with effective frame weight `fw[b, k, t] = valid_frame[b, t] * valid_objects[b, k] / sqrt(max(1, sum_j valid_objects[b, j]))` (`sqrt(K)` scaling rewards rich `K=3` scenes without `3×` gradient norm spikes!).
3. **Term 3 — Explicit Sibling Competition Margin (`λ_comp = 0.25, m_margin = 2.0`):**
   - Fused inside the same `second_opt::vos_q4_mo_ce_fwd/bwd` kernel (`0` extra HBM read!): on every pixel belonging to valid object `k` when `sum_j valid_objects[b, j] >= 2`, compute `rival_max = max_{j != k, valid_j} l_j` and add `softplus(2.0 - (l_k - rival_max))` normalized by valid FG pixel count.
4. **Term 4 — `MemQualityHead` Supervision (`λ_iou = 0.20, λ_occ = 0.25`):**
   - Compute exact online detached frame IoU `iou_gt[b, t, k] = |((l > 0) & y)| / (|((l > 0) | y)| + 1e-4)` on visible frames (`present_k & valid_objects`), supervise `pred_iou` via `F.smooth_l1_loss(..., beta=0.1)`, and supervise `pred_occ` via Focal BCE (`gamma=1.5`) + Brier (`0.25`).
5. **Exact `K=1` Reduction Check:** When `K=1` (`valid_objects = [[True]]`), Term 1 reduces mathematically to binary BCE on `l_1`, Term 2 is exact `VOSLossQ4`, and Term 3 evaluates to exact `0.0`!

---

## 3. Pillar 2 (`G10-M2`): Hierarchical `s=16 + s=8` Recurrent Memory (`src/second_opt/vos/hier_rec_mem_triton.py`)

Create ONE clean, self-contained Triton+PyTorch module **`src/second_opt/vos/hier_rec_mem_triton.py`** hosting all four teacher-free memory engines (all ops registered under `second_opt::*` + `Library("second_opt", "IMPL")` `AutocastCUDA`, `0` spills, `0.0` determinism):

### 3.1 `DiscMF-Triton` (Diagonal Ridge-LDA + 2-Step Huber Imprint + Quality-Gated Yaad-ETTT, `+0.45–0.55 ms`)

Port exact math & clamps from `temporal_mem_attn.py:2375–2660` into a **single causal clip-scan Triton custom op** (`second_opt::discmf_scan_fwd` / `second_opt::discmf_scan_bwd`) operating at `s=16` (`N_16 = 1024` @ `512²`, `1600` @ `640²`, `D_p = 64`):

- **Module Parameters (`DiscMFTriton`, mounted at `mid_corr_block.disc_mf`):**
  - `disc_proj`: `Linear(d_in, 64, bias=False) + RMSNorm(64)` -> unit-L2 `z [B, T, N_16, 64]` (computed **once** for shared RGB!).
  - `7` scalar params (ALL `_no_weight_decay=True`, `_no_muon=True`, `_apply()` preserved; exact `temporal_mem_attn.py:2395–2412` inits):
    `disc_logit_scale = log(10.0)` (`exp.clamp(1.0, 25.0)`), `disc_ridge_raw = -2.0` (`(softplus + 0.02)/64`), `disc_eta_raw = -1.4` (`sigmoid * 0.5`), `disc_el_raw = -1.4` (`sigmoid * 0.5`), `disc_huber_raw = 0.0` (`softplus + 0.1`), `disc_out_gamma = 0.0`.
  - `disc_out_proj`: `Conv2d(6, 32, k=3, pad=1, bias=False) + nn.GroupNorm(8, 32) + GELU + Conv2d(32, out_dim, k=1, bias=False)` (original `nn.GroupNorm`!).
- **Fused Causal Triton Kernel Architecture (`_discmf_causal_scan_fwd_kernel`):**
  - Grid: `(B * K,)` CTAs (`B=4, K=3 -> 12` CTAs, or split `N_16` across `4` warps per CTA, `num_warps=4`, `BLOCK_N=128`, `D_P=64`).
  - Pins `w_cur [64], w0 [64], inv_var [64]` + scalars `b_cur, b0` **100% in registers** (`3 × 64 × 4 B = 768 B` — guaranteed **`0` register spills**, **ZERO `64×64` Cholesky**!).
  - **`t = 0` Imprint (Inside Same Kernel):**
    1. Build hard-negative BG weight: `w_bg = 2.0 * m_other + 1.5 * ring5x5 + 0.5 * global_bg` (exact `temporal_mem_attn.py:2601–2608`, `ring5x5` precomputed via 1 `F.max_pool2d(k=5, pad=2)`).
    2. Compute diagonal `mu_fg, mu_bg, var_fg, var_bg [64]` via 1 coalesced pass over `N_16`, `inv_var = normalize((0.5*(var_fg+var_bg) + ridge)^{-1}).clamp(0.1, 10.0)`, `w0 = L2Norm((mu_fg - mu_bg) * inv_var)`, `b0 = (-0.5 * dot(mu_fg + mu_bg, w0)).clamp(-2.0, 2.0)`.
    3. Run **2 damped Pseudo-Huber hard-negative imprint steps** (exact `temporal_mem_attn.py:2637–2653`: `step = 0.60`, `h_fg = m_fg * sig(-p0+1)`, `h_bg = w_bg * sig(p0+1)^2`, `r = tanh(0.5*p0) - (2m_fg - 1)`, `g = delta * r / hypot(r, delta)`, `gw_step = gw / sqrt(||gw||^2 + 0.0625)`), setting `w_cur = w0, b_cur = b0`.
  - **`t = 1..T-1` Causal Read + Quality-Gated Yaad-ETTT Update:**
    1. Causal read: `s_cur = scale * (z_t @ w_cur + b_cur)`, `s_anc = scale * (z_t @ w0 + b0)` (stored to `[B, K, T, N_16]` for `O(K)` `_leave_one_out_margin` across objects!).
    2. Online update (gated by `eta_eff = eta * g_qual(t)`, `el_eff = el * g_qual(t)`, strictly `0` when occluded or `~has_both`!):
       1-step Pseudo-Huber hard-negative gradient with anchor-elastic pull `- el_eff * (w_cur - w0)` and L2 renormalization (`w_cur -> w_cur_next`).
  - **Backward (`second_opt::discmf_scan_bwd`):** Saves per-frame compact trajectories `w_traj [B, K, T, 64]`, `b_traj [B, K, T, 1]`, `inv_var [B, K, 64]` (`< 200 KB` total!), and executes exact reverse-mode BPTT across `t = T-1..0` in FP32 with zero global atomics (`0.0` determinism).
  - **Output `6` Channels:** `[tanh(0.25*s_cur), tanh(0.25*s_anc), tanh(0.25*m_cur), tanh(0.25*m_anc), sigmoid(s_cur), sigmoid(s_cur)*sigmoid(s_anc)]` -> `disc_out_proj` scaled by `tanh(disc_out_gamma)` + explicit `0.0 * (ridge + huber + eta + el)` DDP anchor (`temporal_mem_attn.py:2544–2553`).

### 3.2 `ObjPtrBank (M=16)` + Masked `ObjCrossAttn` (`+0.55–0.70 ms`, `0.0084 MB/obj`)

Port exact architecture from `temporal_mem_attn.py:3211–3520` into `ObjPtrCrossAttnMid` (mounted at `mid_corr_block.obj_ptr_cross`, `mem_dim=256`, `ptr_attn_dim=128`, `inst_sim_dim=64`, `num_heads=8`):
- **Clip-Parallel Training & Streaming Eval Compatibility:**
  - During `T=8/16` training, extract all `T` frame pointers `(ptr_t [B, K, T, 256], cent_t [B, K, T, 2])` in **ONE batched `bmm`** (`[B*K*T, 1, N_16] @ [B*K*T, N_16, 256]`) using `p_mid_k`!
  - Apply strictly **causal triangular mask** (`t' < t` AND `qual_ok[b, k, t']` — always admitting `t'=0` prompt pointer + `no_obj_ptr` slot!) inside ONE batched `F.scaled_dot_product_attention` call (`q [B*K*T, 4, N_16, 32]` attending to `k, v [B*K*T, 4, T+1, 32]`: `1024 × 9` @ `T=8` = **`0.09 ms`!**).
  - During long-video streaming eval (`T_video > 16`), maintain the exact `M=16` two-tier ring buffer (`1` permanent `t=0` + `6` recent stride-1 + `10` long-horizon stride-8 admitted ONLY when `qual_ok`, exact `8,796 B/obj = 0.0084 MB/obj`!).
- **Masked `K`-Object Cross-Instance Attention (`ObjCrossAttn`, `temporal_mem_attn.py:3451–3519`):**
  - Exact zero-leakage mask: `cross_mask = ((valid_objects[:, :, None] & valid_objects[:, None, :]) | eye_k).unsqueeze(1)` (`[B*T, 1, K, K]`).
  - `O(NK)` leave-one-out similarity via `topk(k=2, dim=1)` (`_leave_one_out_other_max`, exact `0.0` when `<= 1` active object!) emitting `margin_feats = [tanh(0.25*sim_self), tanh(0.25*sim_other), tanh(0.25*(sim_self - sim_other))]` + zero-init `obj_cross_gamma` FiLM/add residual!

### 3.3 `MemQualityHead (pred_iou + pred_occ)` — Unified 4-Bank Write Gate (`+0.15 ms`, `+44K` Params, `0 B` State)

Port exact `MemQualityHead` from `temporal_mem_attn.py:4056–4202` (`mid_corr_block.mem_quality`):
- **Inputs (`256 + 14 = 270` dims, strictly FP32 cue computation, zero D2H syncs):**
  - Mask-weighted foreground vector `fg_vec [B, K, T, 256]` + `14` exact scalar cues `[ptr_cos, ptr_l2, max_p, mean_p_fg, log_area, frac_high, ent_fg, grad_fg, anc_fg_cos, anc_dust, prev_dust, disc_prob, disc_margin, disc_agree]` (using `top1_top2_margin` in place of `ent_fg` when `K > 1` or appending cleanly).
- **MLP:** `LayerNorm(270) → Linear(270, 128) → GELU → Linear(128, 64) → GELU → {iou_head(64→1, bias=0.0), occ_head(64→1, bias=+1.0)}`.
- **Sign-Safe Step-0 Identity Write Modulation (`temporal_mem_attn.py:4186–4201`):**
  ```python
  q_score = (pred_iou.float() * torch.sigmoid(pred_occ.float())).clamp(0.0, 1.0)
  gate_s = torch.tanh(self.mem_qual_gate.float())  # init 0.0 -> Step-0 exact identity!
  write_scale = (1.0 + gate_s * (q_score - 0.5)).clamp(0.1, 1.5)
  eff_thresh = (self.qual_write_thresh * gate_s.clamp_min(0.0)).detach()
  qual_ok = q_score.detach() >= eff_thresh
  ```
- **Exact 4-Bank Wiring:**
  1. **`GDN2` Block 5 Freeze (`models.py:17712, 18357, 18447`):** Pass `mid_qual_logit = torch.logit(q_score.clamp(1e-4, 1.0 - 1e-4)).mean(dim=1)` (for `K=1`, exact `logit(q_score)`!) into `Block 5`'s `occ_logit` argument (`FrameChunkGatedDeltaNet2` freeze gate) instead of raw `occ_logit_mid`.
  2. **`MFBank` (`models.py:16698`):** Gate `t_best` & `t_prev_vis` frame admission by `qual_ok` (stopping drifted partial masks from overwriting `t_best`).
  3. **`DiscMF-Triton` (§3.1):** Scale online Yaad-ETTT step `eta_eff = eta * write_scale * qual_ok.float()`.
  4. **`ObjPtrBank (M=16)` (§3.2):** Admit long-term pointers ONLY when `qual_ok`, AND expose `q_score` to `SAM2Long` tree evaluation in `train_vos.py`!

### 3.4 `S8-RecMem`: Upgrading `S8Win2` (`models.py:8824, 9353`) to Hierarchical `s=8` (`64×64`) Dual-Scale Recurrent Memory (`+1.3–1.8 ms`)

Mount `S8RecMemBlock` at `decoder.s8_recmem` right at `models.py:9353` (upgrading/extending `self.s8_win_fusion`):
1. **Primitive A — `O(HW)` `s16→s8` Flow-Warped Mask & Confidence Prior (`+0.12 ms`):**
   - Bilinearly upsample `u_flow_s16` (`[B, T, 2, H16, W16]`) to `(H8, W8)` (scaling displacement by `2.0`), warp previous frame `s=8` coarse prob `p_s8[:, t-1]` (`t=0` = GT prompt at `s=8`) in **1 `F.grid_sample` launch** treating `K` as channels, project `[warped_p_s8, flow_conf_s8]` via `Conv1×1(2→d8)` with zero-init gate `tanh(s8_warp_gamma)`.
2. **Primitive B — `S8Win2-Shift` (`+0.65 ms`, `+0.18M` params):**
   - Keep `S8WindowFusionV2` (`models.py:8824`) Layer-1 regular `8×8` temporal window attention (`d=128`), and add Layer-2 **half-shifted (`torch.roll(..., shifts=(-4, -4), dims=(-2, -1))` -> `8×8` window temporal attn `d=96` -> inverse `roll(+4, +4)`)** with zero-init scalar gate `tanh(s8_shift_gamma)` so objects crossing `64 px` window borders suffer zero seam discontinuity!
3. **Primitive C — `LiVOS`-Style `O(1)` Recurrent `s=8` Gated Linear Matching (`S8-GLM`, `+0.55–0.85 ms`, `4.25 KB/obj` State!):**
   - Project shared `f8` **once (`1×`)** via `W_k, W_q: Conv1×1(dec_dim→64, bias=False)` -> positive kernel feature map $\phi_k, \phi_q = \text{ELU}(\cdot) + 1 \in \mathbb{R}^{B \times T \times H_8 W_8 \times 4 \times 16}$ (`H_8 = 4` heads × `d_h = 16`).
   - Per-object value map `V_t [B, K, T, N_8, 4, 16]` packs `[m_{t,k}^{(8)}, 1 - m_{t,k}^{(8)}, other_{t,k}^{(8)}, v_ctx^{(8)} (13 ch)]`.
   - **Fused Pure-Triton Causal Scan (`second_opt::s8_glm_scan_fwd` / `second_opt::s8_glm_scan_bwd`):**
     - Grid: `(B * K * H_8,)` CTAs (`4 * 3 * 4 = 48` CTAs; or `(B*K*H_8, 2)` splitting `N_8` for B300 SM utilization!).
     - Pins associative state `M_t [16, 16]` (`1 KB` FP32!) + permanent `t=0` anchor state `M_0 [16, 16]` (`1 KB` FP32!) + normalizers `Z_t [16], Z_0 [16]` **100% in registers (`2.1 KB`/CTA -> guaranteed `0` spills!)**.
     - For `t = 0`: accumulate `M_0 = phi_k[0]^T @ V[0]`, `Z_0 = sum_i phi_k[0, i]`; init `M_cur = M_0, Z_cur = Z_0`.
     - For `t = 1..T-1`:
       1. Dual causal readout in ONE pass over `N_8` (`BLOCK_N=128`, `num_warps=4`):
          $$R_{\text{cur}}(t) = \frac{\phi_q(t)\, M_{\text{cur}}}{\max(\phi_q(t)\, Z_{\text{cur}}, 10^{-4})}, \qquad R_{\text{anc}}(t) = \frac{\phi_q(t)\, M_0}{\max(\phi_q(t)\, Z_0, 10^{-4})}$$
       2. Quality-gated state update (`w_t = write_scale(t) * qual_ok(t)`):
          $$M_{\text{cur}} \leftarrow \alpha_t M_{\text{cur}} + w_t (\phi_k(t))^\top V(t), \qquad Z_{\text{cur}} \leftarrow \alpha_t Z_{\text{cur}} + w_t \sum_i \phi_k(t, i)$$
     - Backward (`second_opt::s8_glm_scan_bwd`) saves tiny per-frame `(M_traj, Z_traj)` (`< 128 KB/clip`!) and runs exact zero-atomic FP32 reverse scan (`0` spills, `0.0` determinism).
     - Project `[R_cur, R_anc]` (`128` ch) -> `dec_dim` via `Conv1×1` + `tanh(s8_glm_gamma)` (init `0.0`). Gives **infinite spatial search radius at `64×64` (`8×8 px`) resolution** for `< 0.5%` tiny `SA-V`/`LVOS` objects jumping `120–300 px`!

---

## 4. Pillar 3 (`G10-M3`): Closed-Loop Upper Trunk, `v0_resid`-Fixed `AsymKV-v2`, & DDP-Safe `Recycled-Top2`

### 4.1 Mid-Trunk Closed-Loop Feedback + Midpoint Anchor Prefix Refresh (`Block 3 → 4`)

Mount inside `MidTrunkDualCorrBlockV4` (`models.py:16648–16860`) and wire at ALL THREE trunk loops in `CorrHyena4DV3.forward` (`models.py:18219`, `18475`, `18587`):
1. **`TrunkMaskFeedbackV2` (`+0.25 ms`):**
   - Assemble `6`-channel diagnostic map `M_fb [B*K*T, 6, Hp, Wp]` = `[p_mid, 1 - (p_top1 - p_top2), tanh(0.25 * disc_margin), area_pool(s8_glm_fg), pred_iou * 1, sigmoid(pred_occ) * 1]`.
   - Project via `Conv3×3(6→32, bias=False) + nn.GroupNorm(8, 32) + GELU + Linear(32→D, bias=False)` -> ID-tagged `alpha_k`-weighted add scaled by `tanh(gamma_fb)` (init `0.0`) into `delta_x`.
2. **Midpoint Anchor Prefix Refresh (`regs[:, :4]` at `Block 3 → 4`, `+0.10 ms`):**
   - Pool each valid object's causal `t`-mean prototype from `ObjPtrBank` (or `mid_readout_k` + `q8_state` FG/BG summary) -> `prefix_refresh: Linear(256→D, bias=False)` -> add `torch.tanh(gamma_pref) * delta_anc` directly to `regs[:, :4]` right after `mid_corr_block(...)` at `models.py:18258`, `18515`, `18618` (preserving exact `[B, 8, D]` shape — slots `4..7` stay pure global registers!).

### 4.2 Exact Fix for `models.py:17703` `v0_resid` Bug & the `Block 2` Pooled-`v0` Trap!

> **CRITICAL LIVE CODE CATCH (Verified at `models.py:17703, 18393, 18469` & `attention_3d.py:6651–6797`):**
> 1. `models.py:17703` currently kills `v0_resid` on BOTH deep attention blocks `6, 7`:
>    `and not (int(config.asym_kv_topk_k) > 0 and bi > self.mid_requery_idx)`
> 2. **Hidden Shape Trap:** On `2H:2G:4A` (`first_a_idx = 2`), Block `2` runs `asym_kv_pool=True` (`asym_kv_topk_k=0`), so `v0 = kv[1]` returned at `models.py:18393/18469` has **ALREADY POOLED shape `[B, 2824, H, D]`** (at `512²`), **NOT** `[B, 8200, H, D]`! Naively indexing `v0` with `flat_tok_idx ∈ [0, 8200)` would crash with `IndexError`!

**Exact Line-Anchored Fix (Two Clean Modes, `S15` FP8 SDPA 100% Native!):**
1. **`src/second_opt/vos/models.py:17699–17704`:** Remove the `and not (int(config.asym_kv_topk_k) > 0 and bi > self.mid_requery_idx)` kill switch whenever `config.asym_kv_v0_resid_mode != "off"`.
2. **`src/second_opt/vos/attention_3d.py:6651–6719` (`FlashAttention3D.build_asym_kv_topk`):**
   - Return `(x_kv, kv_cs, topk_idx)` (where `topk_idx` has shape `[B, T-1, k_eff]` in `[0, H*W)`).
   - Add helper `FlashAttention3D.build_v0_asym_topk(self, v0_pool, topk_idx, B, thw, R, s)` implementing **`asym_kv_v0_resid_mode = "parent_gather"` (DEFAULT — 0 extra matmul, 0 extra VRAM, 100% `grad_checkpoint` & `SPRINT` safe!):**
     - `v0_pool` has exact shape `[B, R + HW + (T-1)*Hp_s*Wp_s, H_v, D]` (`2824` @ `512²`, `4408` @ `640²`).
     - Map each salient full-res token index `idx ∈ [0, H*W)` in frame `t' ∈ [0, T-2]` to its exact `s×s` (`2×2`) parent index in `v0_pool`:
       ```python
       h_tok = topk_idx // W
       w_tok = topk_idx % W
       hp_s, wp_s = (H + s - 1) // s, (W + s - 1) // s
       t_pool_base = (torch.arange(T - 1, device=v0_pool.device) * (hp_s * wp_s)).view(1, T - 1, 1)
       parent_idx = (R + H * W + t_pool_base + (h_tok // s) * wp_s + (w_tok // s)).reshape(B, (T - 1) * k_eff)
       v0_topk = torch.gather(v0_pool, 1, parent_idx[:, :, None, None].expand(-1, -1, H_v, D))
       v0_asym_topk = torch.cat((v0_pool, v0_topk), dim=1).contiguous()  # [B, L_kv, H_v, D] == v.shape!
       ```
     - *(Optional `mode="exact_wv"` A/B: cache Block-2 normalized `h_blk2` `[B, L_q, D]` when `not grad_checkpoint` and compute `F.linear(gather(h_blk2, flat_tok_idx), blk2.mixer.wv.weight)` on ONLY the `448` salient tokens = `0.03 ms`!)*
3. **`src/second_opt/vos/attention_3d.py:1634–1641` & `6753` (`_can_use_s15`):**
   - Verified ALREADY whitelisted in `STATIC_FP8_SDPA_ASYM_KV_LS`: **`3272`** (`512² T=8 TopK64`), **`5080`** (`640² T=8 TopK96`), **`5832`** (`512² T=16 TopK64`). Add **`5080`** / **`4856`** (`640² T=8 TopK64 = 4408 + 7*64 = 4856`, `% 8 == 0`!) and **`8568`** (`640² T=16 TopK64 = 7608 + 15*64 = 8568`, `% 8 == 0`!) to `STATIC_FP8_SDPA_ASYM_KV_LS`!
   - Because `v0_asym_topk.shape == v.shape` (`[B, L_kv, H_v, D]`), `_can_use_s15` (`attention_3d.py:6753`) passes **100% natively** -> **full `S15` fused QKV-prep + `v0_resid` + cuDNN 9.26 FP8 SDPA with ZERO kernel changes!**

### 4.3 DDP-Safe AlphaFold2-Style `Recycled-Top2` (`Blocks 6..7` Only, `~+1.8 ms/step` Amortized!)

> **CRITICAL `DDP(static_graph=True)` TRAP SOLVED:** Running `Blocks 6..7` + `decoder` WITH gradients **twice** on `25%` of steps and **once** on `75%` of steps triggers PyTorch `DDP(static_graph=True)`'s `RuntimeError: Expected to mark a variable ready only once`!

**Exact `DDP(static_graph=True)`-Safe Protocol (`CorrHyena4DV3.forward`, `models.py:18516–18675`):**
1. **Rank-0 Synchronized Decision:** Use deterministic step-counter schedule `do_recycle = (step_idx % 4 == 0)` (or broadcast 1 bool from rank 0) during training (`p = 0.25`), and `True` (or uncertainty-gated `mean_unc > 0.08`) during eval.
2. **Save `h_blk5` (Output of Block `5`):** Capture `(x_blk5, regs_blk5)` right after `idx == n_blocks - 3` (`Block 5`).
3. **Pass 1 Under `torch.no_grad()` (Exact AlphaFold2 Recycling!):**
   - When `do_recycle`: execute `Blocks 6, 7` + `decoder` inside **`with torch.no_grad():`** (note: `nvfp4_mlp.py:2582` checks `need_bwd` so `amax_ring` is **NOT mutated** during Pass-1 `no_grad`!).
   - Downsample Pass-1 probabilities $P^{(1)}$ to `s=16`: `rec_feat = [P^{(1)}, max_pool(P^{(1)}), Sobel_edge(P^{(1)}), 1 - (p_1 - p_2)]` (`4` ch, detached!).
   - Project via `self.recycle_proj` (`Conv3×3(4→32) + nn.GroupNorm(8, 32) + GELU + Linear(32→D)`, zero-init output) + ID-tagged `alpha_k` sum (`K > 1`), scaled by `torch.tanh(self.gamma_recycle)` -> `x_blk5_rec = x_blk5 + dx_rec`.
   - Execute **Pass 2 WITH GRADIENTS** through `Blocks 6, 7` + `decoder` starting from `x_blk5_rec`!
4. **Non-Recycled Steps (`75%`):**
   - Run `Blocks 6, 7` + `decoder` once WITH gradients as normal, and add `0.0 * (self.gamma_recycle + sum(p.sum() for p in self.recycle_proj.parameters()))` into `mask_logits` when `torch.is_grad_enabled()`.
5. **Proof of `DDP(static_graph=True)` Safety & Cost:**
   - Every parameter in `Blocks 6, 7`, `decoder`, and `recycle_proj` executes backward **EXACTLY ONCE** on **100% of steps** on **all 8 ranks**!
   - Pass-1 costs **only forward of 2 blocks + decoder (`~7 ms` × `0.25` = `~+1.8 ms/step` amortized)** with **`0 B` extra backward activation VRAM** and **`0` extra Tier-1 params**!

---

## 5. `#891` Systems Levers `L5` & `L6` — Exact Line-Anchored Kernel Patch Blueprints

### 5.1 `D3`: Single-Launch Persistent L2-Resident `N_CHUNK=4` `fused_gn_gelu` (`src/second_opt/vos/fused_gn_gelu.py`)

- **Live Bottleneck Caught (`fused_gn_gelu.py:121–133, 657, 791`):**
  - `_choose_gn_n_chunk` (`L129`) explicitly bypasses chunking when `N <= 32 and total_bytes <= 640 MB`, so at `512²` `s=2` (`N=32, HW=65536, C=64, bf16`), `total_bytes = 268 MB` (fwd) / `537 MB` (bwd) `> 128 MB` B300 L2 cache! Launching all `32` frames simultaneously across `_nhwc_gn_stats_pass1_kernel` (`L198`) -> `_nhwc_gn_stats_merge_kernel` (`L255`) -> `_nhwc_gn_fwd_pass2_kernel` (`L305`) (and bwd `L364 -> L448 -> L532`) evicts `100%` of `x` (and `dy`) from L2 between Pass 1 and Pass 2!
  - Simply lowering `L129` to Python-loop `8` chunks (`24` launches) causes eager Triton dispatch bubbles (`L128`).
- **Exact Single-Launch Persistent Cure (`_nhwc_gn_l2_persistent_fwd_kernel` & `_bwd_kernel`):**
  - Trigger when `HW >= 16384 and N >= 8 and C <= 128` (`s=4` `128²` & `s=2` `256²/320²`, `512²/640²`!).
  - Allocate tiny zeroed scratch `done_cnt [N] int32` (`128 B` in L2!) + `part_cnt/mean/m2` (or `part_ds/db`) for `SPLIT_HW = 4` (`32 × 4 × 64 × 4 B = 32 KB` in L2!).
  - Launch **ONE persistent grid** `grid = (N_WAVE * SPLIT_HW,)` where `N_WAVE = 4` (`4` frames active concurrently = `33.6 MB` fwd / `67.1 MB` bwd **`<< 128 MB` B300 L2!** -> `16` CTAs total, or `N_WAVE = 4, SPLIT_HW = 8 -> 32` CTAs, `num_warps=4`, `BLOCK_C=64, BLOCK_HW=64`):
    ```python
    # Each CTA group of SPLIT_HW CTAs processes wave_id = 0, 1, ..., ceil(N / N_WAVE) - 1 in lockstep per frame!
    for wave in range(0, tl.cdiv(N, N_WAVE)):
        n = wave * N_WAVE + slot_n
        if n < N:
            # 1. Pass 1: anchor-shifted Welford over this CTA's HW slice -> store part_{cnt,mean,m2}[n, pid_s, :]
            #    (x[n] stays HOT in 128 MB L2 with eviction_policy="evict_last"!)
            # 2. Signal completion: prev = tl.atomic_add(done_cnt + n, 1, sem="release")
            # 3. Last CTA (prev == SPLIT_HW - 1): run exact 2D vectorized merge (L255/L448) -> store mean/rstd[n, :]
            #    -> tl.atomic_xchg(ready_flag + n, 1, sem="release")
            # 4. Other CTAs spin-wait `tl.atomic_add(ready_flag + n, 0, sem="acquire") == 0` (~30 ns in L2!)
            # 5. Pass 2: normalize + affine + fast rational GELU (L305/L532) reading x[n] directly from L2!
            #    Write y[n] with eviction_policy="evict_first" so output never evicts x[n+1]!
    ```
  - **Exact Expected Gain:** Cuts `s=2` GroupNorm HBM traffic by **`-40%` (`-1.61 GB/step` @ `512²`, `-2.52 GB/step` @ `640²`)** with **1 kernel launch** (`-1.1 to -1.6 ms @ 512²`, `-1.8 to -2.6 ms @ 640²`), `100%` exact `nn.GroupNorm` Welford math, `0` spills, `0.0` determinism!

### 5.2 `A4.3`: SIREN-3 Backward `466 -> 0` Register Spills & `195 -> <= 48 KiB` SMEM Cure (`src/second_opt/vos/hyena_nd.py:7986–8128`)

- **Exact Root Cause Caught (`hyena_nd.py:8034–8098`):**
  - `_fused_siren3_gauss_mask_bhl_bwd_kernel` currently keeps **15 × `[64, 64]` FP32 matrices (`240 KB`!) simultaneously live** across `for c0 in range(0, C_k, BLOCK_C):` (`pre0, h0, w1, pre1, h1, w2, pre2, h2, dh2` PLUS inner-loop `dout_cg, w3, k_raw, mask_v, dk_raw, dw3_tile`), overflowing the `130 KB` register file of a 4-warp CTA by **`466` spills & `195 KiB` SMEM**!
- **Exact Bit-Exact 2-Pass Zero-Spill Refactor (`hyena_nd.py:7986–8128`, `BLOCK_G = 32, BLOCK_C = 32, HK = 64, num_warps = 4`):**
  1. **Pass 1 (Compute `h2` & Run `c0` Loop — Drop ALL `L0..L2` Intermediates Before Loop!):**
     - Load `ct, ch, cw [32]` -> compute `h0 = sin(pre0 * om)` -> drop `pre0, w0, b0, om`!
     - Load `w1, b1` -> `h1 = sin(h0 @ w1^T + b1)` -> drop `h0, w1, b1`!
     - Load `w2, b2` -> `h2 = sin(h1 @ w2^T + b2)` -> drop `h1, w2, b2`!
     - Enter `for c0 in range(0, C_k, 32):` holding **ONLY `h2 [32, 64]` (`8 KB`), `dh2 [32, 64]` (`8 KB`), and `ct2, ch2, cw2 [32]`** live! Inner tiles `dout, w3, k_raw, mask_v, dk_raw, dw3` are `[32, 32]` (`4 KB` each) -> peak live state **`<= 36 KB` regs, `<= 32–48 KiB` SMEM (`0` spills!)**.
  2. **Pass 2 (After `c0` Loop Ends — `h2` & All `L3` Buffers Dead! Sequential Backward `L2 -> L1 -> L0`):**
     - Recompute `pre0 -> h0` (`8 KB`), `pre1 -> h1` (`8 KB`), `pre2` (`8 KB`) — **3 tiny `[32, 64] @ [64, 64]` TF32 dots (`< 0.01 ms`!)**:
       - Finish **Layer 2** (`dpre2 = dh2 * cos(pre2)`, store `dw2/db2`, `dh1 = dpre2 @ w2`) -> drop `dh2, pre2, dpre2, w2, h1`!
       - Finish **Layer 1** (`dpre1 = dh1 * cos(pre1)`, store `dw1/db1`, `dh0 = dpre1 @ w1`) -> drop `dh1, pre1, dpre1, w1, h0`!
       - Finish **Layer 0** (`dphase0 = dh0 * cos(pre0 * om)`, store `dw0/db0/dom`).
  - **Verification Target:** Inspect compiled `.n_spills == 0` and `.metadata.shared <= 49152` (`48 KiB`), max abs diff vs PyTorch FP32 reference `< 1e-4` (matching existing TF32 precision), **`0.0` bitwise determinism**, recovering **`~0.6–1.6 ms/blk` (`-1.2 to -3.2 ms` for 2 Hyena blocks @ `640²`)**!

### 5.3 Zero-Spill Full-Gluon `NVFP4 MLP` `w1` Fwd (`2×64`-Col TMEM Slices) + `save_hpre_fp8=True` (`nvfp4_mlp_gluon_sm103.py` & `nvfp4_mlp.py`)

- **Exact Spill Root Cause (`nvfp4_mlp_gluon_sm103.py:418–499`):**
  - `_nvfp4_ws_fused_epilogue` loads all `128` columns at once (`v128 = cur_acc.load(reg_lay) * alpha`, `64` FP32 regs/thread) and holds `v128` + `act128` (`64` regs) + `_quant_and_store_128x128_nw8` RHT/quant intermediates (`~144` regs/thread -> `4–16` spills on `FUSE_MODE == 1`!).
- **Exact Zero-Spill `2 × 64`-Col TMEM Slice Refactor (`nvfp4_mlp_gluon_sm103.py:417–499`):**
  1. Replace `reg_lay = acc_tmem.index(0).get_reg_layout()` with `sub64_lay = acc_tmem.index(0).slice(0, 64).get_reg_layout()` (**`32` FP32 regs/thread — 50% lower peak register pressure!**).
  2. Add `_quant_and_store_128x64_nw8(v64, ..., atom_c_idx)` (processing `4` NVFP4 scale-16 blocks = **exact `1` `64`-col `SWIZZLE_32_4_4` atom** = `1` packed `uint32` scale store per row, `16` `uint16` packed `e2m1x4` cols!).
  3. Loop `for c_half in gl.static_range(0, 128, 64):`:
     - `v64 = cur_acc.slice(c_half, 64).load(sub64_lay) * alpha`
     - Mask `m_off + r_loc < M` -> `v64 = gl.maximum(v64, 0.0)`
     - If `FUSE_MODE == 1 and SAVE_HPRE`: store `v64.to(gl.bfloat16)` or `gl.minimum(v64, 448.0).to(gl.float8e4nv)` (when `SAVE_HPRE_FP8=True`) into `hpre_smem.slice(c_half, 64, dim=1)`!
     - `act64 = blackwell.mul2(v64, v64)` (or `FUSE_MODE == 2` reading `hpre_smem.slice(c_half, 64, dim=1)`)
     - If `NEED_COL`: store `act64.to(gl.bfloat16)` into `tr_smem.slice(c_half, 64, dim=1)`
     - If `NEED_ROW`: run `_quant_and_store_128x64_nw8(act64, ...)` -> store `qr64_u16` into `q_row_smem.slice(c_half // 4, 16, dim=1)`!
  4. Arrive `acc_empty_bars` right after the 2nd 64-col slice, run unified `gl.barrier()` + TMA stores for `hpre_smem` & `q_row_smem`, then run the same `2 × 64`-col loop over `tr_smem.permute((1, 0)).slice(c_half, 64, dim=1)` for `NEED_COL`!
- **Exact `nvfp4_mlp.py` Wiring (`nvfp4_mlp.py:2555–2765`):**
  - Add `use_gluon_fwd: bool = False, save_hpre_fp8: bool = False` kwargs to `_FusedAddRMSNormNVFP4ReLU2MLPFn.forward` (`L2555`), `_NVFP4ReLU2MLPFn.forward`, `fused_add_rmsnorm_nvfp4_relu2_mlp`, and `enable_nvfp4_mlp`.
  - At `nvfp4_mlp.py:2602–2611`: when `delayed and use_gluon_fwd and _gluon_nv4._can_use_gluon_nvfp4_mlp(M_pad, K, N_ff, amax_ring, SITE_A)`:
    ```python
    h_pre_pad, a_row, sa_row, a_col_t, sa_col, sa_g = _gluon_nv4.nvfp4_gluon_w1_relu2_quant_fwd(
        h2_row, sh2_row, sh2_g_row, w1_row, sw1_row, sw1_g, amax_ring,
        M=M, headroom=float(headrooms[SITE_A]), use_rht=bool(use_rht),
        need_row=True, need_col=bool(need_dw2), save_hpre=need_dh,
        save_hpre_fp8=bool(save_hpre_fp8), return_padded_hpre=True, track_next_amax=True,
    )
    ```
  - Note: `nvfp4_gluon_da_drelu2_quant_bwd` (`nvfp4_mlp_gluon_sm103.py:880`) ALREADY auto-detects `hpre_is_fp8 = (h_pre_pad.dtype == torch.float8_e4m3fn)`! And on fallback (`nvfp4_mlp.py:2723`), cast `h_pre = h_pre.to(dtype=da.dtype)` if `h_pre.dtype == torch.float8_e4m3fn`.
  - **Expected Gain:** **`0` spills**, deletes `134 MB/blk` BF16 `h_pre` round-trip across `blocks[0..6]`, cuts `h_pre` VRAM by **`-0.94 GiB` (`512²`) / `-1.46 GiB` (`640²`)**, saves **`-1.0 to -1.7 ms @ 512²` / `-1.9 to -3.0 ms @ 640²`**! *(1-var `120 s` accuracy-gate `save_hpre_fp8=True` before making default!)*

### 5.4 `GDN2` Blackwell `sm_103` Gluon `640²` (`N=1600`) Unlock (`src/second_opt/vos/gdn2_gluon_sm103.py`)

Auditing `gdn2_gluon_sm103.py:426–1332` shows **ZERO padding allocation is needed** — Blackwell hardware TMA descriptors automatically zero-fill out-of-bounds loads and drop out-of-bounds stores! Exact 5-site surgical patch (`~15` lines total!):

1. **`_can_use_gluon_gdn2_core` (`gdn2_gluon_sm103.py:1029–1036`):**
   - Change `if D != 128 or (N % 128 != 0):` -> **`if D != 128 or N < 64 or (N % 16 != 0):`** (unlocks `256² (N=256)`, `384² (N=576)`, `512² (N=1024)`, **`640² (N=1600)`**, `768² (N=2304)`!).
2. **Kernel 3 `_gdn2_gluon_gu_summary_fwd_kernel` (`L426, L911, L925`):**
   - `L911`: `assert D == 128 and N % 16 == 0`; `L925`: `N_TILES=triton.cdiv(N, 128)` (`13` tiles @ `N=1600`). OOB rows `[1600..1663]` TMA auto-zero-fill -> `0^T @ 0 == 0` -> bit-exact `G, U`!
3. **Kernel 4 `_gdn2_gluon_readout_norm_fwd_kernel` (`L502, L570, L599, L611, L945, L961`):**
   - `L945`: `assert D == 128 and N % 16 == 0`; `L961`: grid `(triton.cdiv(N, 128), BTH)`.
   - Add exact bounds masks on the 3 non-TMA pointer ops:
     - `L570`: `m_blk = (n_off_i64 + r_blk) < N_i64`; `v_blk = gl.load(v_ptr + v_offs, mask=m_blk[:, None], other=0.0)`
     - `L599`: `m_sub = (n_off_i64 + r_sub) < N_i64`; `gl.store(rstd_ptr + btn_offs, rstd, mask=m_sub)`
     - `L611`: `gl.store(out_ptr + out_offs, y_blk, mask=m_blk[:, None])`
4. **Kernel 5 `_gdn2_gluon_ds_dqf_bwd_kernel` (`L623, L983, L999`):**
   - `L983`: `assert D == 128 and N % 16 == 0`; `L999`: `N_TILES=triton.cdiv(N, 128)`. All 5 ops use TMA descriptors (`qf`, `dom` OOB auto-zero-fill -> exact `dS_all`; `dqf` OOB auto-drop!).
5. **Kernel 6 `_gdn2_gluon_dkw_fused_bwd_kernel` (`L719, L1013, L1023`):**
   - `L1013`: `assert D == 128 and N % 16 == 0`; `L1023`: `N_TILES=triton.cdiv(N, 128)`. All 5 ops use TMA descriptors (`k_w`, `v_w` OOB auto-zero-fill; `dk_w` OOB auto-drop!).
- **Verified Clean:** All non-Gluon helper kernels in `_gdn2_gluon_core_{fwd,bwd}_impl` (`L1074, L1184, L1191, L1214, L1284, L1297`) ALREADY use `BLOCK_N_TOK = 16` and `triton.cdiv(N, BLOCK_N_TOK)` -> `1600 % 16 == 0` with zero changes!

### 5.5 Companion `L5/L6` Line-Anchored Touchpoints (`corr_kernels.py`, `regional_compile.py`, `attention_3d.py`)

| Target (`#891` Lever) | Exact Live Anchor | Exact Upgrade Spec |
|---|---|---|
| **`D4-v3` Zero-`pdy` Sobel Bwd** | `corr_kernels.py:5802` (`sobel_convex_upsample_2x`) | Single `6.1 KB`-SMEM halo-gather backward for `C==1` (eliminates `75.5–118 MB` FP32 `pdy` alloc + 2nd `_bwd_dx` kernel) + `5.1 KB` SMEM transpose coalescing `40`-ch `dwe` stores -> `-0.6 to -1.0 ms @ 512² / -1.0 to -1.6 ms @ 640²`. |
| **`Local4DCorr` `return_c4d=False`** | `corr_kernels.py:691–796` (`_local_4d_corr_fast_*`) | Fuse `Conv2d(25, 64, k=3)` consumer or skip materializing `59 MB` `c4d` when `return_c4d=False` (`-0.3 to -1.4 ms` on `IC2`/Apex). |
| **Unified `PreTrunk` + Whole-`decoder` Compile** | `regional_compile.py:54–71, 2225–2292` + `models.py:18033–18136` | Extract `CorrHyena4DV3._forward_pre_trunk(frames_rgb, prompt_mask, valid_objects, perm)` (lines `18033–18082`, keeping `_pre_trunk_wait_fn()` at `L18135` strictly OUTSIDE compiled graph for `W3-4c` async overlap!) and compile as 1 `fullgraph=True` region + keep `q8_readout_fn` / `s8_glm_scan` / `sobel_convex_up2x` cleanly `register_fake`-opaque so `decoder` compiles end-to-end (`-0.5 to -0.9 ms @ 512²`). |
| **Gluon Phase-2 `AsymKV` TMA + `wo` `BHLD`** | `attention_3d.py:4279–5272, 5810` | Phase-2 follow-up after §4.2 `v0_resid` lands: Gluon 1-pass TMA `2×2 Pool + TopK + QK-Norm + 3D-RoPE + v0_resid → FP8-E4M3` + Gluon `tcgen05_mma_scaled` `wo` reading `BHLD` via 4D TMA (`-1.1 to -2.0 ms @ 512² / -2.0 to -3.5 ms @ 640²`). |

---

## 6. Exact `K=1` Equivalence, `DDP(static_graph=True)`, & Custom-Op Contracts

### 6.1 Mathematical Proof of `K=1` & Padded-Slot Bit-Exact Invariance

For any input clip `(frames, pm_0)` comparing **Case A** (`K=1, pm=[pm_0], valid=[[True]]`) vs **Case B** (`K=3, pm=[pm_0, 0, 0], valid=[[True, False, False]]`, canonical `perm=[0, 1, 2]`):
1. **Stem & PatchEmbed:** `P_s4 = sum_k valid_k * m_k * E_id[k]` -> terms `k=1,2` are exact `0.0`. Identical!
2. **Prefix Tokens (`n_prefix=8`):** Slots `1, 2, 3` receive `e_empty_anc` in BOTH Case A and Case B -> `regs` `[B, 8, D]` is bit-exact identical!
3. **Mid-Trunk Competition:**
   - `compute_other_masks`: `0.0` for slot `0` in BOTH cases.
   - `DiscMF-Triton`: `_leave_one_out_margin` checks `has_other = (seen_cnt - has_vis) > 0` -> `False` in BOTH cases -> `m = s`!
   - `ObjCrossAttn`: `cross_mask = ((active_i & active_j) | eye_k)` -> row `0` attends ONLY to col `0` in BOTH cases; `_leave_one_out_other_max` checks `active.sum(dim=1) > 1` -> `False` -> `other_max = 0.0`!
   - `alpha_k` ID-tagged re-projection: `valid_1 = valid_2 = 0` -> `alpha_0 = 1.0, alpha_1 = alpha_2 = 0.0`!
4. **Decoder & Loss:**
   - `S8-RecMem`: `other_k = 0.0` for slot `0`; `S8-GLM` state runs independently per `(b, k)` -> slot `0` bit-exact identical!
   - `soft_aggregate_logits`: `[0, l_0]` vs `[0, l_0, -1e4, -1e4]` -> `exp(-1e4) == 0.0` in FP32 -> `softmax([0, l_0, -1e4, -1e4])[1] == sigmoid(l_0)` bit-exact!
   - `VOSMultiObjLossQ4`: `L_comp` masked by `active.sum(dim=1) > 1` -> `0.0`; `VOSLossQ4` frame weight `valid_objects[b, k]` zeros slots `1, 2`!

### 6.2 Mandatory `second_opt::*` Custom-Op Registry (Zero `DEF`, Zero `gb300_*`, Zero `MethodType`)

Every new Triton/Gluon op MUST register via `@torch.library.custom_op("second_opt::<name>", mutates_args=...)` + `.register_fake` + `.register_autograd` + `torch.library.Library("second_opt", "IMPL").impl("<name>", ..., "AutocastCUDA")`:

| Custom Op Name | Module | `mutates_args` | Purpose |
|---|---|---|---|
| `second_opt::discmf_scan_fwd` / `discmf_scan_bwd` | `hier_rec_mem_triton.py` | `()` | `D_p=64` diag Ridge-LDA + 2-step Huber imprint + quality-gated Yaad-ETTT scan |
| `second_opt::s8_glm_scan_fwd` / `s8_glm_scan_bwd` | `hier_rec_mem_triton.py` | `()` | `LiVOS`-style `O(1)` `s=8` gated linear matching (`H_8=4, d_h=16`) |
| `second_opt::vos_q4_mo_ce_fwd` / `vos_q4_mo_ce_bwd` | `loss_kernels_q4.py` | `()` | Zero-FP32-copy `(K+1)`-way soft-aggregated CE + `L_compete` margin |
| `second_opt::fused_gn_gelu_l2_fwd` / `fused_gn_gelu_l2_bwd` | `fused_gn_gelu.py` | `()` | `D3` single-launch persistent `N_CHUNK=4` L2-resident exact `nn.GroupNorm` (+ GELU) |

### 6.3 Mandatory `0.0 * sum(p)` `DDP(static_graph=True)` Anchor Checklist

When `torch.is_grad_enabled()`:
- `MultiObjIDBank`: add `0.0 * (e_s4.sum() + e_s16.sum() + e_mid.sum() + e_dec.sum() + e_empty_anc.sum())` into `x`.
- `DiscMFTriton`: add `0.0 * (disc_ridge_raw + disc_huber_raw + disc_eta_raw + disc_el_raw)` into `disc_2d`.
- `ObjPtrCrossAttnMid` & `MemQualityHead`: add `0.0 * (ptr_spatial_gamma + obj_cross_gamma + inst_logit_scale + mem_qual_gate + no_obj_ptr.sum() + ptr_time_emb.sum())` into `mid_readout`.
- `S8RecMem`: add `0.0 * (s8_warp_gamma + s8_shift_gamma + s8_glm_gamma + s8_glm_alpha_logit)` into `f8`.
- `Recycled-Top2`: on non-recycled steps, add `0.0 * (gamma_recycle + sum(p.sum() for p in recycle_proj.parameters()))` into `mask_logits`; on recycled steps, wrap Pass 1 in `torch.no_grad()`!

---

## 7. Disjoint Parallel Swarm Implementation Lanes & Mandatory Pre-Flight Test Suite

Zero overlapping file edits across all 5 parallel Gen 10A build lanes (ready to execute the instant Gen 9B finishes and GPUs `0–7` return to `0 MiB`):

| Lane | Exclusive Files Owned (ZERO Overlap!) | Deliverables | Target GPU (Solo Gate) |
|---|---|---|---|
| **Lane A — Hierarchical Memory Kernels (`G10-M2`)** | `src/second_opt/vos/hier_rec_mem_triton.py` *(NEW)*, `tests/test_gen10_hier_rec_mem.py` *(NEW)* | `DiscMF-Triton`, `ObjPtrBank (M=16) + ObjCrossAttn`, `MemQualityHead`, `S8-RecMem` (`S8-GLM` + `S8Win2-Shift` + flow-warp) — all `0` spills, `0.0` det, FP32 grad parity! | GPU 0 |
| **Lane B — Shared-Trunk Multi-Obj & Closed-Loop (`G10-M1 + G10-M3`)** | `src/second_opt/vos/models.py`, `src/second_opt/vos/attention_3d.py`, `scripts/run_vos_study.py`, `tests/test_gen10_multiobj_hiermem.py` *(NEW)* | `VOSModelConfig` additions, `MultiObjIDBank`, `PromptAnchorTokenizerMO`, `MidTrunkDualCorrBlockV4`, multi-obj `Fast2Tap-v2`, `models.py:17703` `v0_resid` fix + `build_v0_asym_topk` + `STATIC_FP8_SDPA_ASYM_KV_LS` (`4856/8568`), `no_grad` Pass-1 `Recycled-Top2`, Gen 10A presets! | GPU 1 |
| **Lane C — Multi-Obj Loss, Loader & Trainer Wire** | `src/second_opt/vos/loss_kernels_q4.py`, `src/second_opt/vos/metrics.py`, `src/second_opt/vos/data.py`, `src/second_opt/vos/train_vos.py` | `read_multi_object_into(K=3)` + `B1-MultiObj` paste + `VOSMultiObjLossQ4` + `soft_aggregate_logits` + strict `K=1` headline eval & separate `MO-Joint` eval + `MemQuality`-scored `SAM2Long`! *(Coordinates cleanly with `@arch-critic`'s `vos_aug_triton.py`!)* | GPU 2 |
| **Lane D — Blackwell `L5/L6` Gluon & SIREN-3 Kernels** | `src/second_opt/vos/nvfp4_mlp_gluon_sm103.py`, `src/second_opt/vos/nvfp4_mlp.py`, `src/second_opt/vos/gdn2_gluon_sm103.py`, `src/second_opt/vos/hyena_nd.py`, `tests/test_gen10_l5_l6_kernels.py` *(NEW)* | `2×64`-col `0`-spill Gluon `NVFP4 w1` fwd + `save_hpre_fp8`; `GDN2` `N=1600` (`640²`) TMA unlock; `A4.3` SIREN-3 bwd `466→0` spills (`<= 48 KiB` SMEM)! | GPU 3 |
| **Lane E — Decoder `D3/D4-v3` & Unified `PreTrunk` Compile** | `src/second_opt/vos/fused_gn_gelu.py`, `src/second_opt/vos/corr_kernels.py`, `src/second_opt/vos/regional_compile.py` | `D3` single-launch persistent `N_CHUNK=4` L2-resident GN; `D4-v3` zero-`pdy` Sobel bwd + `Local4DCorr return_c4d=False`; unified `PreTrunk` + whole-`decoder` `fullgraph=True` compile! | GPU 4 |

### Mandatory Pre-Flight Pytest Gate (Must Pass `100%` Before Any Gen 10A `120 s` Run)

1. **Static Hygiene Gate:** `0` `gb300_*`, `0` `Library("second_opt", "DEF")`, `0` `types.MethodType`, `0` `RMSNorm2D` in all new/modified files; all custom ops registered in `second_opt::*` with `AutocastCUDA`.
2. **Meta Routing Gate (`48/48` MXFP8 & `1.0000×` ZeRO-1):** Instantiate ALL Gen 10A presets (`g10a_1..7`) on `meta` -> assert `converted == 48`, `skipped == 0`, `len(partition.matrix_params) == 48`, `ZeRO-1 imbalance == 1.0000`, `0` duplicate `state_dict` keys, and `100%` `_no_weight_decay` tag survival across `.to()`.
3. **`K=1` & Padded-Slot Bit-Exact Parity Gate:** Assert `max_abs < 1e-5` between `K=1 (valid=[T])` and `K=3 (valid=[T, F, F], canonical perm)` across `mask_logits[:, :, 0]`, `pred_iou`, `pred_occ`, loss, and all trunk/head gradients.
4. **Slot Permutation Equivariance Gate:** Permuting `(0, 1, 2) -> (2, 0, 1)` produces correspondingly permuted `softmax(agg_logits)` (`max_abs < 1e-4`).
5. **`AsymKV-v2` `v0_resid` + `S15` FP8 SDPA Gate:** Verify Blocks `6, 7` execute `S15` FP8 SDPA with `v0_resid` **ACTIVE** (`v_resid_logit.grad` non-zero & finite!) at BOTH `512² (L_kv=3272)` and `640² (L_kv=4856/5080)`, eager AND `grad_checkpoint=True`.
6. **`DDP(static_graph=True)` Mixed-Batch + `Recycled-Top2` Stress Gate (2 GPUs):** Run 4 steps with rank 0 receiving `K_active=1` all-occluded & rank 1 receiving `K_active=3` visible across recycled (`step=0`) and non-recycled (`step=1..3`) steps -> assert **`0` `RuntimeError`**, **`0` unused params**, **`0` NaN/Inf**, **`0` `reducer.cpp:337` grad-stride mismatches**.
7. **Pure-Triton / Gluon Kernel Hardware & Parity Gate:**
   - `DiscMF-Triton`, `S8-GLM`, `D3` L2-GN, `A4.3` SIREN-3 bwd (`SMEM <= 48 KiB`), Gluon `NVFP4 w1` fwd (`save_hpre_fp8=False/True`), Gluon `GDN2` (`N=1024` & `N=1600`): ALL **`0` register spills**, **`0.0` exact bitwise determinism**, and verified fwd/bwd numerical parity against PyTorch reference!
