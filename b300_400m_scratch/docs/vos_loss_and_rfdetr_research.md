# VOS Loss Function, Missing-Label Robustness & RF-DETR-Seg Research Report

> **Author:** `vos-loss-researcher` (`gemini-4-carbon-high`, board `#1283`), synthesized by `coordinator` (2026-12-03).
> **Scope:** Line-verified audit of our live VOS loss stack (`src/second_opt/vos/{metrics.py, loss_kernels_q4.py, regional_compile.py, train_vos.py}`), RF-DETR & RF-DETR-Seg loss analysis, Positive-Unlabeled / missing-label segmentation literature & engineering blog synthesis, and ranked `Gen 20D` fused `VOSLossQ4` loss-tuning experiments.

---

## 1. Live VOS Loss Stack Audit — 4 Critical Discoveries

1. **`focal_weight=2.0`, `bce_weight=1.0`, and `dice_weight=1.0` are 100% DEAD NO-OPS on Primary Masks in `loss_version="v2"`!**
   - `_mask_loss_v2` (`metrics.py:2702-2958`), `CompilableVOSLoss._mask_loss_v2_core` (`regional_compile.py:862-1115`), and `VOSLossQ4` (`loss_kernels_q4.py:10410-10419, 10535-10544`) **never read `focal_weight`, `focal_gamma`, `focal_alpha`, `bce_weight`, or `dice_weight`** — those execute only in `loss_version="v1"`.
   - Focal modulation currently runs **only** on secondary heads: `occ_logits` (`w=0.50`, `occ_focal_gamma=1.5`, `occ_pos_weight=0.75`), `unc_logits` (`w=0.15`, FocalBCE `alpha=0.25, gamma=2.0`), and `distractor_loss` (`w=0.0 -> 0.15 -> 0.05`, `p^1.0 * softplus(z + 0.5)`).
2. **Backend Routing Surprise:** Live `K=1` runs `CompilableVOSLoss` (`--vos-loss-backend compilable`), which materializes dense FP32 `[N_frames, H*W]` tensors and calls `torch.topk(..., k=91750, sorted=True)` (`regional_compile.py:980-1011`), rather than our strided-BF16 SMEM-histogram `VOSLossQ4` (`--vos-loss-backend q4`).
3. **4-Way Absent-Frame Pile-Up (Root Cause of `empty_w=0.40` `LVOS reapp_J` Collapse `-2.0..-3.5 pp`):**
   On any frame with `gt_vis == 0` (including `false_absent` frames where a visible target was dropped by an annotator/tracker), **four separate hard-negative terms fire simultaneously** on the exact same high-logit pixels:
   - `ohem_bce` (`w=1.0`, `top_frac=0.35->0.15`) **does NOT skip absent frames** (weights by `fw`, not `vis_fw`), mining 100% of a `false_absent` target with unbounded slope `sigmoid(z) -> 1`.
   - `empty_max_logit` (`w=0.40->0.20`) mines the top-1024 highest logits with unbounded `softplus(z + 1.0)`.
   - `joint_empty` (`w=0.15`, never cooled down) mines those exact same top-1024 pixels.
   - `occ_loss` (`w=0.50`, `occ_pos_weight=0.75 < 1.0`, `occ_focal_gamma=1.5`) multiplies absent negatives by `p_occ^1.5` — maximally amplifying negative gradients precisely when the model is 95%+ confident the target is visible on a `false_absent` miss!
4. **Visible-Frame Double Hard-Mining & Confirmed Bugs:**
   - Both `OHEM (0.35->0.15)` and `Lovász` (`w=0.45`, `lovasz_error_ordered=True`, 4096 hardest FN + 8192 hardest FP) concentrate 100% of gradient onto highest-error pixels (amplifying contour jitter & carved part-whole holes while giving 85% of pixels exact `0.0` BCE grad).
   - **Rank-local `vis_fw_sum` DDP bias (`metrics.py:2771`, `regional_compile.py:932`, `loss_kernels_q4.py:2199-2233`):** dividing by per-rank `vis_fw_sum` creates up to `41x` per-frame gradient skew across ranks and self-cancels `scale_w`.
   - **100%-`void_255` `occ_head` leak (`loss_kernels_q4.py:1258`, `regional_compile.py:1619`):** fully-ignored valid frames (`has_vp=0, gt_vis=0`) still push `occ_logits -> -inf`.

---

## 2. RF-DETR & RF-DETR-Seg Loss Deep Dive

**Sources:** Robinson et al. (ICLR 2026, https://arxiv.org/abs/2511.09554), Chen et al. (*LW-DETR*, https://arxiv.org/abs/2406.03459), `roboflow/rf-detr` (`src/rfdetr/models/lwdetr.py`, `src/rfdetr/models/heads/segmentation.py`), Roboflow engineering blogs (https://blog.roboflow.com/rf-detr-seg/, https://blog.roboflow.com/missing-vs-null-annotations/).

- **Composite Loss** (supervised at every decoder layer + encoder two-stage proposals, normalized by **DDP `all_reduce`-synced `num_masks`**):
  $$\mathcal{L}_{\text{RF-DETR-Seg}} = 1.0\,\mathcal{L}_{\text{IA-BCE}} + 5.0\,\mathcal{L}_{\text{L1}} + 2.0\,\mathcal{L}_{\text{GIoU}} + 5.0\,\mathcal{L}_{\text{mask\_ce}} + 5.0\,\mathcal{L}_{\text{mask\_dice}}$$
- **IoU-Aware BCE (`IA-BCE`, `alpha=0.25, gamma=2.0`) & `Varifocal Loss (VFL)`:** Matched positives use soft detached target $t = \text{clamp}(p^\alpha u^{1-\alpha}, \min=0.01)$ (coupling classification confidence to geometric IoU $u$); unmatched negatives get focal suppression $p^\gamma (-\log(1-p))$.
- **PointRend Uncertainty Sampling (`segmentation.py`):** Evaluates `1:1` `SigmoidCE + Dice` on sampled continuous points (`oversample_ratio=3.0, importance_sample_ratio=0.75`): **75% highest-uncertainty points (`-|z|`, closest to `p=0.5` contour)** + 25% uniform random points.

### Transfer Matrix to Prompted sVOS
| RF-DETR-Seg Mechanism | Prompted sVOS Verdict | Rationale |
|---|---|---|
| **Global DDP `all_reduce` Denominator Sync** | **P0 Direct Transfer** | Fixes rank-local `vis_fw_sum` gradient skew (`41x`) & preserves `scale_w`. |
| **`IA-BCE` / `VFL` IoU-Coupled Target → `occ_logits`** | **High-ROI Transfer** | Aligns `occ_head` directly with mask quality & `HMM-v3b` (`p_hmm^gamma * p_mask`); suppresses high-`p_occ` FPs when spatial mask drifted onto a distractor. |
| **Uncertainty (`-|z|`) vs Error (`+z`) Sampling** | **High-ROI Transfer** | Mines ambiguous `p≈0.5` contours instead of amplifying missing-label (`GT=0, p=0.99`) outliers. |
| **Layerwise `1:1` Smooth Focal/CE + Dice** | **Direct Transfer** | Applies cleanly across `pass1_mask_logits_s4`, final `mask_logits`, and future `Query/Mask K=2` iterations. |
| **Hungarian Matching / Class-Negative Softening** | **Does Not Transfer** | In prompted sVOS, unrelated unlabeled objects are true distractors for prompt $k$ and must remain suppressed. |

---

## 3. Missing-Label / Positive-Unlabeled Segmentation Synthesis

- **Within visible frames (`gt_vis == 1`):** Suppressing spatial background FPs (`>5 px` away) is essential so distractors and mask bloat don't collapse J&F. Missing-label noise concentrates at **boundaries and carved nested parts** (`void_255` + recall-tilted Tversky `alpha=0.35, beta=0.65` + smooth Asymmetric Focal `ASL` instead of hard-cutoff OHEM).
- **On allegedly-absent frames (`gt_vis == 0`):** This is where harsh FP penalties hurt most whenever a dataset has dropped/missed frames (`false_absent`). Bounded / soft-capped negative losses (inspired by **GCE** Zhang & Sabuncu NeurIPS 2018 https://arxiv.org/abs/1805.07836 and **ASL** Ridnik et al. ICCV 2021 https://arxiv.org/abs/2009.14119) apply full gradient to moderate distractor bleed ($z \in [-2, +2.5]$) while saturating gradient toward `0` on extreme high-confidence disagreements ($z > +4.5$).
- **Key References:** SAM 2 (`20:1:1:1` Focal+Dice+IoU+Occ, https://arxiv.org/abs/2408.00714), Mask2Former (https://arxiv.org/abs/2112.01527), ASL (https://arxiv.org/abs/2009.14119), PolyLoss (https://arxiv.org/abs/2204.12511), GCE (https://arxiv.org/abs/1805.07836), SCE (https://arxiv.org/abs/1908.06112), Focal-Tversky (`(1-T)^1.33`, https://arxiv.org/abs/1810.07842), SegLossOdyssey (https://arxiv.org/abs/2005.13449), Cleanlab Seg Noise Blog (https://cleanlab.ai/blog/detecting-annotation-errors-in-semantic-segmentation-data/).

---

## 4. Ranked `Gen 20D` Loss Hyperparameter Tuning Matrix (Fused `VOSLossQ4`, `<= 0 ms` Overhead)

| Exp | Priority | Hypothesis & Fused `VOSLossQ4` Change | Sweep Space |
|---|---|---|---|
| **L0** | **P0 Hygiene** | All-reduce detached `[vis_fw_sum, fw_sum, fw_occ_sum]` across DDP ranks; gate `fw_occ` by `has_vp` (fix 100%-`void_255` `occ` leak); benchmark `--vos-loss-backend q4` vs `compilable` on `K=1`. | `backend in {compilable, q4}` + global denom fix |
| **L1** | **Rank #1 (Highest ROI)** | **Cure Absent-Frame Pile-Up:** gate `OHEM` on `vis_fw` (`ohem_visible_only=True`); replace unbounded `softplus(z+m)` in `empty_max_logit` & `joint_empty` with **Smooth Soft-Cap `tau * tanh(softplus(z+m)/tau)`**; cool down `joint_empty` (`0.15 -> 0.075`); decouple `occ_focal_gamma_neg=0.5` (`gamma_pos=1.5`). | `ohem_vis_only={F, T}`, `tau={inf, 3.5, 2.5}`, `empty_w={0.30, 0.38}`, `occ_gn={1.5, 0.5}` |
| **L2** | **Rank #2** | **Activate Real Pixel Asymmetric Poly-Focal (`ASL + Poly-1`) in `v2`:** `-y*alpha*(1-p)^gp*log(p) - (1-y)*(1-alpha)*pm^gn*log(1-pm) + eps1*(1-pt)` (`pm=max(p-m,0)`) fused in-register in `_q4_pass1` + `_q4_pixel_bwd` (faster than OHEM when `ohem_w=0`!). | Pure ASL (`ohem=0, focal_w={8,12,16}, alpha={0.25,0.35}, (gp,gn)={(2,2),(1,2),(1,3)}, m={0,0.03}, eps1={0,0.5}`) vs Hybrid (`ohem=0.4 + focal=6.0`) |
| **L3** | **Rank #3** | **RF-DETR `IA-BCE` / `VFL` Mask-IoU Coupling on `occ_logits`:** zero-extra-pass using existing `meta[f, 2..4]` (`tp,fp,fn` -> `iou_f`); soft target `t_occ = clamp(p_occ^0.25 * iou_f^0.75, min=0.25)` or `VFL q = clamp(0.3 + 0.7*iou_f, 0.3, 1.0)` + `occ_pos_weight: 0.75 -> 1.0`. | `occ_mode={focal_bce, ia_bce, vfl}` × `occ_pos_weight={0.75, 1.0}` |
| **L4** | **Rank #4** | **Interior vs Boundary FP/FN Split + Uncertainty-Ordered Lovász + Focal-Tversky:** region `(alpha=0.35, beta=0.65)` vs boundary `(0.50, 0.50)` at `bd_w=0.20`; Focal-Tversky `(1-T)^1.33`; uncertainty-ordered Lovász (`lovasz_error_ordered=False`, `-|z|`). | `region (0.4,0.6)/(0.35,0.65)`, `bd_w={0.10,0.20}`, `tv_gamma={1.0,1.33}`, `lovasz_err={T,F}` |
| **L5** | **Rank #5** | **RF-DETR-Seg `3:1` Uncertainty Point-Sampled Mask Loss:** `N=4096` pts/frame (`oversample=3.0, importance=0.75` on `-|z|`) across `mask_logits` & `pass1_mask_logits_s4` (`0` inference cost). | `pt_w={0.0, 0.20, 0.35}` × `pass1_w={0.25, 0.35}` |
