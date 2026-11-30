# Streaming Full-Video Evaluation — Design (`scripts/eval_vos_streaming.py`, not yet written)

**Author:** `recipe-researcher` · **Status:** design only (board `#996` item 3) · **Inputs audited on 2026-11-30, CPU only.**

## 0. Bottom Line

- **Three official validation sets are on disk with dense ground truth, and they are exactly the videos behind our frozen Primary Val:** DAVIS-17 val (30 videos, 61 objects), LVOS v2 val (140 videos, 239 objects), SA-V val (155 videos, 293 objects). Streaming eval needs no new data selection: it is the same 325 recording keys as `val_videos.json`, at full length.
- **MOSE, MOSEv2 and YouTube-VOS cannot be scored offline.** MOSE/MOSEv2 `valid` ships first-frame masks only (server-scored), and YouTube-VOS is not on disk. Custom Val is not usable either: its clips are short auto-labelled snippets (max frame index 94), with no full-video GT.
- **Our checkpoints have no cross-call memory.** `CorrHyena4DV3.forward(frames, prompt)` re-encodes each window and takes a mask only at slot 0. So streaming means sliding windows: the pinned prompt frame, plus a few selected past frames, plus the new frame(s). There is no state carry-over.
- **Cost (estimate, not measured):** ~139k frame-objects in total. Strict-online mode needs one 8-frame forward per frame-object, about 25 min on 1 GPU without TTA (≈3 min on 8 GPUs) at an assumed ~10 ms per window.
- **Comparisons to published numbers are only valid under each benchmark's official protocol.** That means multi-object merging, the official resolution and frame subset, and the official toolkit. None of the official toolkits are on disk, and DAVIS 480p isn't either (§7).

## 1. Audit: Full-Length Validation Data on Disk

| Set | Location (`/home/catid/video_data/extracted/`) | Videos | Objects | Frames | GT | Scoreable offline? |
|---|---|---:|---:|---|---|---|
| DAVIS-17 val | `davis2017/DAVIS/{JPEGImages,Annotations}/Full-Resolution`, list `ImageSets/2017/val.txt` | 30 | 61 (all at frame 0) | 34–104 per video (median 67), 1,999 total | every frame, palette PNG | **yes** (Full-Resolution only; official 480p release not on disk) |
| LVOS v2 val | `lvos_v2/valid/valid/{JPEGImages,Annotations,meta.json}` | 140 | 239 | 115–2,140 per video (median 360), 66,056 total | every extracted frame (`meta.json` gives per-object `frame_range`) | **yes** |
| SA-V val | `sav/sav_val/{JPEGImages_24fps,Annotations_6fps}`, list `sav_val.txt` | 155 | 293 | 53–921 at 24 fps (median 405) | 6 fps, one dir per object (31,967 annotated frame-objects) | **yes** |
| MOSE valid | `mose/valid` | 311 | — | — | first frame only | no (server) |
| MOSEv2 valid | `mosev2/valid` | 433 | — | — | first frame only | no (server) |
| YouTube-VOS | — | — | — | — | — | not on disk |
| Custom Val | `data/vos_cache/custom_val_frozen` | 1,285 clips | — | max frame index 94 | auto-labelled snippets | no full-video GT |

Cross-checks against the frozen manifests:
- `val_videos.json` covers exactly these splits: DAVIS 30, LVOS 140, SA-V 155. `val_blocklist.json` lists the same counts.
- LVOS (239) and SA-V (293) track counts match the object counts above.
- **DAVIS has 66 manifest tracks against 61 first-frame objects.** The extra 5 are `india` tracks 4–8, which are absent from frame 0's annotation. The official DAVIS semi-supervised protocol only scores first-frame objects, so the official-comparable mode must drop those 5. Check why they exist before using the internal mode.
- **The current T=8 val clips are sparse.** Median gap between sampled frames: DAVIS 10 frames, SA-V 63 (24 fps frames), LVOS 43. Dense streaming feeds 1-frame gaps between the newest frames, which is a distribution shift. §3.3 handles this; it must be measured.

## 2. Model Facts the Design Relies On (live code)

- `CorrHyena4DV3.forward(frames_rgb: (B, T, 3, H, W), prompt_mask: (B, K, H, W) or (B, 1, H, W), *, return_aux=False, valid_objects=None, id_perm=None)` (`models.py:20308`) returns `mask_logits (B, T, 1, H, W)` and `occ_logits`. The prompt applies to slot 0 only. Gen 9B / Gen 10 checkpoints are K=1, 512² square input (`scale_mode="resize_square"`).
- **No state crosses calls.** `ObjPtrCrossAttnMid.init_stream_state` / `ObjPtrStreamState` exist (`hier_rec_mem_triton.py:1886–2000`), but they are not plumbed through `CorrHyena4DV3.forward`. GDN2's `init_state`/`return_state` is forward-only and unused at the model level. Chunk-carry is the Gen 11 spec (`docs/gen11_drm_bank_reid_slot_and_chunk_carry_spec.md` §3), not live code.
- **The trunk is bidirectional inside a window** (`spatial_temporal_mode="2d_plus_1d_bidir"`, `causal_temporal=False`). So a window must contain no frame later than the newest frame being predicted.
- Window lengths `T' ∈ {2, …, 8}` already run in eval: SAM2Long Pass-2, ROI-Zoom chunk 1, and the Eval-v4.1 2-frame mini-tubes all use them. Whether accuracy holds at short `T'` is unmeasured (§8, item 2).

## 3. Streaming Algorithm

### 3.1 Unit of Work

One object of one video. Each object runs independently: K=1, one prompt. For DAVIS and LVOS, merge afterwards for official-comparable scores (§4.2).

- Prompt frame `p` = the object's first annotated frame. DAVIS: frame 0. LVOS: `frame_range.start`. SA-V: the first annotated frame of that object's directory.
- Frames before `p` are neither predicted nor scored for that object.
- **Fed frames.** DAVIS: every frame. LVOS: every extracted frame. SA-V: the 6 fps annotated frames by default; `--sav-fps 24` feeds every frame and scores only the 6 fps ones.

### 3.2 Window Composition (window length `W = 8`, or 16 for T=16-trained arms)

```
window(t) = [ frame p (prompt mask, pinned)        # slot 0, always
            , memory frames M(t)  (|M| = W - 1 - N) # chosen from already-predicted frames < t
            , new frames t .. t+N-1 ]               # predictions are taken for these only
```

All frames are in increasing time order, as in training (monotonic strides). Two modes:

| Mode | `N` | Causality | Use |
|---|---:|---|---|
| `strict` (headline) | 1 | frame `t` sees only frames `<= t` | online number; comparable to causal published methods |
| `chunk4` | 4 | lookahead up to 3 frames | semi-online; label it as such, never mix with `strict` |

Early frames: when fewer than `W - 1 - N` past frames exist, the window is shorter (`T' < W`). Do not pad with duplicates.

### 3.3 Memory Selection `M(t)` (deterministic, causal)

For each predicted frame `s`, store quality `q_s = sigmoid(occ_s) · fg_conf_s`, where `fg_conf` is the mean probability over pixels `>= 0.5`. `q_s = 0` if the predicted area is `< 4 px` or outside `[0.25×, 4×]` the prompt area.

1. Always include the `r = 2` most recent predicted frames (motion continuity).
2. Fill the remaining slots with the highest-`q` older frames, subject to a minimum gap of `g = 4` fed frames between chosen frames. Break ties toward more recent frames.
3. Sort the chosen frames by time.

This is quality-ranked eviction with a pinned prompt, the transferable part of hyena W19's QualityRankedFIFO (`#970`). Memory frames enter as **RGB only**. Their predicted masks are not fed back, because the API takes a mask at slot 0 only.

**Re-anchoring is off by default:** feeding a predicted mask as the slot-0 prompt is what SAM2Long Pass-2 does, and the Eval-v4 forensics (`docs/gen10b_eval_v4_zero_leak_spec.md` §2.2) show that dropping the t=0 GT anchor causes drift. `--reanchor` may be added later as an ablation only.

Sparse-gap mitigation (to be measured, §8 item 3): the default above mixes 2 small-gap frames with long-range memory, which resembles the training mix (small strides plus long-stride B1). The alternative `--mem-policy spread` uses evenly spaced history and no recent frames.

### 3.4 Per-Frame Output

- `mask_logits` for the new frame(s) are resized from 512² to the native `(orig_h, orig_w)` with bilinear interpolation on logits, then thresholded at 0, the same as eval today.
- The occlusion probability is kept per frame.
- Optional, as separate keys: forward-only HMM-v2 or Std-HMM over the stream's occlusion logits. Both are causal. Raw is the headline, since HMM-v2 has cut `reapp_J` before (spec §5–6).
- **SAM2Long is not allowed.** It uses future frames.
- TTA: `--tta hflip` doubles cost. `--ms640` adds a 640² pass. Report each as separate keys.

### 3.5 Multi-Object Merge (DAVIS, LVOS)

Per pixel: `label = argmax_k p_k` if `max_k p_k >= 0.5`, else background. Report both:
- `independent`: per-object J&F on unmerged masks. This is our internal metric, consistent with K=1 training.
- `merged`: J&F on merged palette masks. This is what official toolkits score.

SA-V objects are stored per object and may overlap, so score them independently, as the official SA-V protocol does (verify against `sav_evaluator`, §7).

## 4. Metrics

All per-frame J and F come from `second_opt.vos.metrics.compute_vos_frame_jf_torch` at native resolution (`bound_th=0.008`, the DAVIS tolerance). Aggregation: the mean over scored frames per object, then the mean over objects per dataset; this matches DAVIS-style averaging. The J&F of the three datasets is reported per dataset and as a macro mean.

| Metric | Definition |
|---|---|
| `J&F` | mean of J and F over scored frames after the prompt frame |
| `reapp_J` | J on frames where GT is visible and GT was absent at least once since the prompt. This is the same rule as `VOSMetricAccumulator` (`metrics.py:820`, `seen_absent`). Also `reapp_J@5`: only the first 5 visible frames after each absence. |
| `absent_FP` | fraction of GT-absent frames where predicted area `> 0` |
| `flicker` | mean of `1 − IoU(pred_{t-1}, pred_t)` over consecutive scored pairs where GT is visible in both and `IoU(gt_{t-1}, gt_t) >= 0.9` (lower is better). A separate number, `flicker_gt`, is the same quantity on GT, as the floor. |
| decay buckets | `J&F` over scored-frame index since the prompt: `[1..30]`, `[31..100]`, `[101+]`. Per dataset. DAVIS contributes at most 4 frames to `[101+]` (max 104 frames), so the long bucket is effectively LVOS + SA-V. LVOS and SA-V also report buckets in seconds. |

## 5. Zero-Leak and Causality Contract

1. **Video set:** only recording keys in `val_videos.json`, with SHA-256 verified at start. The script never opens `test_videos.json`. It asserts that no evaluated key is in a `*/test` split of `val_blocklist.json`.
2. **GT access is split by construction.** `infer_video()` receives the JPEG paths and only the prompt mask of each object. `score_video()` runs afterwards on the saved predictions and the GT. No other GT read is possible inside inference.
3. **Strict mode:** every input that decides frame `t` comes from frames `<= t`: the window contents, the memory choice (from `q_s` with `s < t`), and any HMM state.
4. **One config for all videos.** No per-video or per-dataset branching, fixed threshold 0.5, no tuning on these videos. Hyperparameters (`r`, `g`, `W`, `N`) are fixed before the first scored run. Any later change is reported as a new config, not a replacement.
5. **Tests (`tests/test_eval_vos_streaming.py`):**
   - With a causal dummy model, corrupting frames `> t` leaves predictions `<= t` bit-identical in strict mode.
   - `infer_video` cannot reach GT beyond the prompt (pass a GT loader that raises on access).
   - Memory selection is deterministic and only uses past frames.
   - Merging round-trips for disjoint masks.
   - DAVIS `india` keeps 3 objects in official mode.

## 6. Cost (estimate; measure on DAVIS before planning around it)

Frame-objects after the prompt: DAVIS ≈ 4.1k, LVOS ≈ 102.6k (from `meta.json` `frame_nums`), SA-V ≈ 32.0k at 6 fps. Total ≈ **139k**.

- `strict`: one window forward per frame-object, ≈ 139k forwards. At an assumed ~10 ms per 8-frame window (bf16, eager, 512²; inferred from training fwd times, not measured) that is ≈ 23 min on 1 GPU, ≈ 3 min on 8 GPUs sharded by video. `hflip` doubles it, and `ms640` adds roughly 1.5–2×.
- `chunk4`: about ¼ of `strict`.
- Disk: storing native-resolution PNG predictions for all objects is about 139k files. Make it optional (`--save-png`); per-frame metrics go to JSONL.

## 7. Prerequisites for Comparing With Published Numbers (coordinator decision)

1. **Official toolkits:** `davis2017-evaluation`, the SA-V `sav_evaluator`, and the LVOS evaluation scripts. None is on disk, and fetching them needs network access. Until they are run, our numbers are internal and must not be put next to published tables.
2. **DAVIS 480p:** the official benchmark scores at 480p, and only Full-Resolution is on disk. Resizing Full-Resolution images and masks to 854×480 is an approximation; F is resolution-sensitive.
3. **Protocol details to confirm against each toolkit:**
   - which frames are scored (first frame and/or last frame excluded or not)
   - how late-appearing objects are handled
   - SA-V 6 fps scoring
4. **Context for any comparison:** published methods are mostly pretrained on large external data. Ours is from scratch at 512² square input. State both alongside any side-by-side table.

## 8. Open Items to Measure First (cheap, DAVIS only, ~1 GPU-min each)

1. **Sanity check:** the strict-mode J&F on DAVIS should land near our sparse-clip DAVIS J&F (~70–75% for Gen 9B with TTA). A large gap in either direction means a bug or a real sparse-vs-dense effect, and must be explained before LVOS/SA-V runs.
2. **Window length:** whether `T' < 8` at stream start costs accuracy. Compare frames 1–6 under short windows vs a `T'=8` window built with frame-0 duplicates, as a diagnostic only.
3. **Memory policy:** `recent2 + quality` (default) vs `spread`, and `r ∈ {1, 2, 3}`. Fix the choice on DAVIS only, then freeze it before LVOS/SA-V.
4. **`strict` vs `chunk4`:** quantify the lookahead benefit so the two are never confused.

## 9. Proposed CLI and Outputs

```
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/eval_vos_streaming.py \
  --ckpt results_vos/<run>/checkpoint.pt --which ema \
  --datasets davis2017,lvos_v2,sav --mode strict --window 8 \
  --mem-recent 2 --mem-min-gap 4 --mem-policy quality \
  --tta none --sav-fps 6 --protocol internal|official \
  --shard 0/8 --out results_vos/streaming/<run>/
```

Outputs:
- `per_frame.jsonl`: one row per frame-object, with J, F, visibility, predicted area, `q` and the memory set used.
- `summary.json`: per dataset, `independent` and `merged` J&F, `reapp_J`, `reapp_J@5`, `absent_FP`, `flicker`, decay buckets, and the config hash.
- Optional PNGs.

Reuse:
- `second_opt.vos.model_soup.load_checkpoint_state_dict` for strict EMA loading
- the existing frame-level metric kernels
- nothing from `train_vos.py`'s eval path except `_compute_causal_adj_frame_corr` (if HMM-v2 keys are on)
