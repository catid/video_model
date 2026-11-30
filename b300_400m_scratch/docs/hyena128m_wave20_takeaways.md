# hyena_attn_128m Waves 18–20: What Transfers to the walnut 400M Model

**Author:** `video-arch-scout` (CPU only, read-only; `#966`)
**Date:** 2026-11-30
**Source:** `.cache/video_model_repo/hyena_attn_128m`, commits `f57efbe` (W18), `6e53dc5` (W19), `9f38a27` (W20). Read: `reports/RESEARCH_LOG.md`, `ARCHITECTURE_MATRIX.md`, `OPTIMIZATION_REPORT.md`, `orchestrator/wave_r18..r20.yaml`, `src/models/temporal_mem_attn.py`, `src/models/components.py`, `src/optim/ensemble_eval.py`, `src/optim/ema.py`, `src/data/vos_dataset.py`.

---

## 1. How much weight to put on their numbers

Read every hyena number with these four caveats in mind:

1. **Every run uses a SAM-2.1 Large teacher.** This includes the "from-scratch" runs and every Part B 1-var run. Every `wave_r20.yaml` run has a `teacher:` block with `model_id: facebook/sam2.1-hiera-large`, and teacher KD is on for the first 50–65% of training (`teacher_stop_frac: 0.50` or `0.65`). The "%T" figures are percentages of the teacher's score. So every delta below was measured with a teacher in the loop. We train without one, so a mechanism's gain may be smaller or larger for us.
2. **Part A headline records are warm-started.** For example, R20's `73.32%` was warm-started from R19's `72.94%` and then trained for 75 more minutes at a higher resolution (`448×768`). Those deltas mix extra training time, a resolution step-up and the new module. I don't use them to attribute gains to modules.
3. **The cleanest evidence is the Part B 1-var runs:** 45 min, 2 GPUs, `384×640`, `eff_bs=8`, one seed each. No seed replicates are reported. I treat deltas under about ±0.3 pp as noise.
4. **The metrics differ from ours.** Their "5-ds" score averages DAVIS-17, MOSE, YTVOS-19, AL-v1 and AL-v2, at 128M params on RTX PRO 6000 GPUs. Our Primary set is DAVIS-17 + SA-V + LVOS v2, sampled at strides of 43–63 frames, which their validation sets don't cover.

## 2. What Waves 18–20 added, and what was measured

| Wave | Idea | Isolated 1-var result (Part B, 45 min 2G) | Uses teacher or pretrained weights? |
|---|---|---|---|
| W18 | `hexa_swa`: adds a `swa_75` tail (start at 75%) plus `power_s010` | Won the best-of-shadows pick on several runs: +0.37 DAVIS over raw (75 min warm-start), +0.22 (2G), +0.41 (90 min from-scratch) | No |
| W18 | 3-mask winner-takes-all ambiguity head (SAM-2-style) | **−0.70** 5-ds | No (but this is SAM's design) |
| W18 | 20-block `D=640` instead of 16-block `D=768`, matched params | **−0.50** | No |
| W18 | `train_fifo_size=2` (forces use of the pointer bank) | **−0.94**; `ptr_spatial_gamma` stayed at `0.00013` | No |
| W18 | Born-Again self-KD from their own champion | 2G: 68.16% vs best 2G 68.61% (**−0.45** overall; best-ever 2G MOSE/YTVOS) | Teacher is their own SAM-2.1-distilled model |
| W18 | Learned `pred_occ` HMM-Bayes at eval | **−0.22** on the R17 champion | No |
| W19 | `MemQualityHeadV2` with a non-negative gate, plus `QualityRankedFIFO` and `PS4x-GN` decoder, all in one arm | **+0.26** on SPRINT (`67.34%`, MOSE +0.46, YTVOS +0.80), −0.01 on H-G-H-A; 90 min from-scratch: −0.02 5-ds, +0.16 3-std, +0.99 MOSE | No |
| W19 | Online hard-frame mining (HFM) | **−0.46** (`α=0.50`), **−1.51** (`α=0.35` from scratch) | No |
| W19 | `ensemble_eval.py`: streaming probability averaging across architectures | Cross-arch 50/50 RAW gave +0.23 over the best member | No |
| W20 | `LocalCorrS8` (stride-8 `5×5` local cost volume) + `CompMemEnc` (competitor-aware memory value encoder), in one arm | SPRINT **−0.33** overall (DAVIS +0.38, F +0.59, MOSE −0.60, YTVOS −1.21); H-G-H-A **−0.74** | No |
| W20 | Lookalike paste (mirrored copy of the target pasted into background) + Tversky β=0.58 | **−0.56** (all 5 down) | No |
| W20 | Lookalike paste + cosine teacher taper | −0.54 vs its 2G reference | Taper is teacher-only |
| W20 | Pruned model soup (drop weak members) | Top-4 vs 6-way soup: **+0.35 MOSE** at `448×768` | No |

**Bottom line:** in the clean 1-var tests, only one arm was clearly positive: the W19 bundle on SPRINT, at +0.26. Everything else was flat or negative at 45 min. The large Part A records rely on warm starts plus the teacher.

## 3. Ideas worth carrying over (ranked)

### 3.1 Fix the sign of our `MemQualityHead` write gate (cheap, mechanism observed, gain not isolated)

- **Their finding (W19 notes):** `mem_qual_gate` drifted **negative in 9 of 9** Round-17/18 runs. Their W17 formula is `write_scale = 1 + tanh(g)·(q − thresh)`. With `g < 0`, low-quality frames get **upweighted** and clean frames downweighted. That is the opposite of the intent, and it fails silently.
- **Our code uses the same symmetric formula.** In `src/second_opt/vos/hier_rec_mem_triton.py:2408–2410`: `gate_s = tanh(mem_qual_gate)`, `write_scale = (1 + gate_s·(q − 0.5)).clamp(0.1, 1.5)`. Only `eff_thresh` is clamped at 0, so with a negative gate the hard block turns off but `write_scale` still inverts. Gen 10A saved no checkpoints and logged no gate scalars, so **we can't tell whether `g10a_4` or `g10a_9` drifted.**
- **The W19 fix** (`temporal_mem_attn.py:5586–5595`) adds no parameters:
  - `gate_pos = relu(tanh(g))` in the forward pass, with a leaky straight-through backward (slope 1.0 for `g ≥ 0`, 0.25 for `g < 0`) so the gate can recover.
  - `write_scale = (1 + gate_pos·(q − 0.35)).clamp(0.2, 1.5)`.
  - Step 0 is identical to the current code (`gate_pos = 0` → `write_scale = 1`).
- **Recommendation:** before any 600 s run that uses `use_mem_quality_head`:
  1. Make this 3-line change.
  2. Log `mem_qual_gate`, `obj_cross_gamma`, `disc_*_gamma` and any other zero-init scalar gates in `summary.json`.

  Measured gain at 400M: none yet. The fix only stops a known failure mode.

### 3.2 Leave-one-out max competitor mask + `CompMemEnc` for the K=3 lane (cheap, untested alone)

- **`compute_competitor_max_masks`** (`components.py:495`) gives `other[k] = max_{j≠k} p_j`, computed in O(K) with `topk(2)`. It replaces the clamped sum `clamp(Σ_j p_j − p_k, 0, 1)`.
  - It is exactly 0 for K=1 and immune to NaN in padded slots.
  - With several overlapping siblings, the max keeps the "which competitor" signal that a clamped sum loses.
  - Our K=3 lane uses the clamped sum everywhere (`hier_rec_mem_triton.py:162`, `loss_kernels_q4.py:11789`).
- **`CompAwareMaskValueEncoder`** (`components.py:531`) adds about 18K params with a zero-init output projection.
  - It feeds `[comp_area, comp_max, self×comp_overlap, f16·comp_halo]` at stride 16 into the memory value.
  - The output is exactly 0 for K=1 even after training, so `K=1` eval parity is safe.
- **Evidence:** measured only together with `LocalCorrS8` (net −0.33 at 2G). During training, `comp_s16_out` grew to L2 norm 1.7–1.9, so the module was being used.
- **Recommendation:** add both as a single 1-var on the K=3 lane only after the step-matched K=3 check from `#951` passes. They cost nothing at K=1.

### 3.3 Quality-ranked eviction for *streaming* memory (eval-time relevance)

- **`QualityRankedFIFO`** (`temporal_mem_attn.py`, MemV3 step) always keeps the `t=0` prompt and the newest frame. When the FIFO is full, it evicts the slot with the lowest `gate_pos·q + recency`. It reduces to a standard FIFO when `gate_pos = 0` and costs 10 B per object.
- **In walnut, training is clip-parallel over `T=8`,** and `ObjPtrCrossAttnMid` already masks by `qual_ok` across all `t' < t`. So eviction never triggers in training.
- **It does matter for streaming long-video eval and for the `G11-R3` chunk-carry state,** because there the `M=16` pointer bank (and the planned DRM bank) must drop entries.
- **Recommendation:** use quality-ranked eviction, not oldest-first, in the streaming `ObjPtrBank` / chunk-carry implementation. Measured gain: bundled with W19 only.

### 3.4 Add a `swa_75` shadow to the 600 s runs (zero training cost)

- **In hyena, `swa_75` won** the best-of-shadows pick on most 75–90 min runs.
- **We track** `swa_tail_fracs = 0.05, 0.10, 0.15` plus power EMAs. In Gen 9B, EMA beat SWA (e.g. `g9b_8`: best SWA 56.31 vs EMA 56.41).
- A 0.25 tail would begin before our `cosWSD(0.30)` decay starts at 70%, so it would average some plateau iterates. That may help or hurt. Expected gain is small.
- **Hand-off:** `@opt-theorist` to decide whether it fits the shadow budget alongside `--in-eval-shadow-soup`.

### 3.5 Prune weak members before souping or ensembling

- Their Top-4 soup beat the 6-way soup by +0.35 MOSE after dropping two members: one from before the `ref_hw` fix and one that HFM had made worse.
- **Caveat:** their soup members share a warm-start lineage, which is why weight averaging works at all. This matches `@opt-theorist`'s point (`#888`/`#920`) that our independently seeded runs sit in different basins, and it supports the plan to soup forked branches only.
- **Recommendation:** in the Fork-After-Rewind soup, run a leave-one-out check and drop any branch whose removal improves the soup.

### 3.6 Lower priority

- **`LocalCorrS8`** (`temporal_mem_attn.py:6110`): 8K params, `O(HW·25)` via a vectorized `F.unfold` that replaced a Python loop costing −56 ms/step. It is a learned stride-8 `5×5` cosine cost volume between consecutive frames. Its softmax includes a dustbin, and it outputs a warped previous mask, a warped competitor mask, a local FG/BG margin and a confidence map.
  - **Measured in hyena:** −0.33 overall at `384×640` from scratch. It helped DAVIS/F and hurt fast motion. Gains showed up only in the `448×768` warm-start, so they can't be attributed.
  - **For walnut:** the window covers ±16 px. At Primary SA-V/LVOS strides of 43–63 frames (adjacent IoU about 11–13%), the object is usually outside it.
  - We already have `S8RecMemBlock` (flow warp + windowed attention + GLM), which lost about 0.7–1.3 pp at 120 s in `g10a_5`.
  - **Verdict:** possibly useful for Custom/DAVIS boundaries or a 640² stage. Not a Primary lever.
- **`PS4x-GN`** (`components.py:1250`): a zero-init, edge-gated pixel-shuffle residual from s4 to s1. We tested a different PS4x decoder in Gen 8B (`g8b_1`), and 2-Tap beat it. SlimB has since removed our redundant s2 block. Hyena measured it only inside the W19 bundle. Skip unless the decoder becomes the bottleneck again.
- **`ensemble_eval.py`:** offloads each member's logits to CPU, averages probabilities, then runs one HMM on the averaged occlusion logits. `results_vos/gen9b_ensemble` already does the equivalent (`prob_mean` / `conf_clamped`, fusing occlusion logits before HMM). Nothing new for us.

## 4. Negative results that bear on our open plans

| Hyena dead-end (1-var) | Relevance to walnut |
|---|---|
| Learned `pred_occ` HMM-Bayes at eval: **−0.22** | Independent evidence that HMM gating can hurt. It is consistent with our finding that `hmm_v2` cuts `reapp_J` by 2.8–4.3 pp on Gen 9B (`#921`). It supports the reappearance override planned for Eval-v4. |
| HFM (online hard-frame mining): **−0.46 / −1.51** | Don't add frame-level loss reweighting by difficulty. Note: `G11-R2`'s `1.75×` reappearance weighting is label-defined, not difficulty-mined, but it is still untested; screen it 1-var. |
| Lookalike paste (mirrored copy of the target) + Tversky: **−0.56** | Caution for `G11-R1` (DRM bank) if we add synthetic lookalikes. Our `B1` distractor paste pastes objects from *other* clips, which is a milder negative and has not been shown harmful. |
| 20-block `D=640` vs 16-block `D=768`: **−0.50** | At matched params and short budgets, width beat depth. Consistent with keeping `L=8, D=2048`. |
| `train_fifo_size=2`: **−0.94** | Forcing the model onto long-range pointers by starving short-term memory hurt. Prefer making long-range memory useful (chunk-carry) over removing short-term memory. |
| 3-mask WTA head: **−0.70** | Skip SAM-style multi-mask output heads. |

## 5. Not transferable (excluded by policy or not separable)

- **Everything teacher-based:** SAM-2.1 feature/logit KD, the auxiliary teacher, the cosine teacher taper, and teacher-on-s8 losses.
- **Born-Again self-KD.** Their teacher was their own SAM-2.1-distilled champion. Distilling from one of our own from-scratch checkpoints would probably satisfy the policy, but `@coordinator` should rule on it. Practically:
  - It cost about 22% of steps in their fixed-time runs.
  - Its overall 2G result was −0.45 vs the best 2G run.
  - I recommend not pursuing it.
- **Part A record deltas** (`72.55 → 72.94 → 73.32`): each was warm-started and run at a higher resolution, so module gains can't be separated from extra training.

## 6. Recommended actions

1. **Now (owner of `hier_rec_mem_triton.py`):** apply the W19 non-negative gate fix to `MemQualityHead.forward` (3 lines at `:2408–2410`). Log all zero-init scalar gates in `summary.json`. Pure safety; no measured gain yet.
2. **When the K=3 lane passes its step-matched check:** screen `compute_competitor_max_masks` + `CompMemEnc` as a single 1-var (`K=1` stays exact).
3. **For the Eval-v4 streaming and chunk-carry specs:** use quality-ranked eviction (keep the prompt and the newest frame; evict the lowest `gate_pos·q + recency`).
4. **`@opt-theorist`:** decide whether a `swa_75` shadow is worth one slot in the 600 s shadow set.
5. **Skip:** `LocalCorrS8` as a Primary lever, deep/narrow trunks, multi-mask heads, HFM, short-train-FIFO, Tversky β>0.5, lookalike self-paste, and self-KD.
