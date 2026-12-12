# Track 3 — Flagship v3 model, memory kernels, streaming evaluation and object-bank audit

**Audit verdict — keep the frozen streaming benchmark intact, proceed with a revised T-Bank-1, and block the proposed graft implementation until its optimizer, causality and checkpoint contracts are corrected.**

I completed the audit using read-only source inspection, CPU-side arithmetic, checkpoint metadata inspection and analysis of the saved evaluation and training records. I did not execute CUDA commands, import the training stack, modify repository files or consult the excluded audit documents.

The distinction between defects affecting the current flagship and defects in disabled experimental modules is important throughout this report. Throughput recommendations are analytical estimates pending hardware profiling.

---

# 1. Executive summary

## 1.1 Findings by severity

| Severity | Count | Disposition |
|---|---:|---|
| **P0** | **0** | No demonstrated catastrophic defect invalidating the archived flagship results |
| **P1** | **5** | Material correctness defects or implementation blockers, principally in experimental memory paths and grafting |
| **P2** | **11** | Numerical, behavioral, evaluation-integrity and configuration defects |
| **P3** | **4** | Reporting, reproducibility and maintenance defects |

These counts cover the concrete code findings in Section 2. Section 4 separately addresses unimplemented design flaws, unsupported estimates and experimental confounds.

## 1.2 Top five highest-ROI findings

| Rank | Finding | Recommended action |
|---|---|---|
| **1** | Streaming performs substantial full-window work whose outputs are discarded, including FP64 Hellinger fusion and high-resolution decoder work. | Implement suffix-only inference after the last necessary temporal interaction. Cache independently reusable pre-trunk features. |
| **2** | Carbon's `graft_opt` proposal omits optimizer traversal, execution, scheduling, clipping and freeze-state requirements. Its donor matrix counts and checkpoint paths are incorrect. | Implement and validate a complete additive optimizer and fork contract before starting any bank screen. |
| **3** | The absent-frame `occ_prob` shift is real, but `s4_occ_scale_norm` is only one of several changes. The greatest shift occurs on frames whose selected memory differs from A6. | Run fixed-window ARCH-1/ARCH-2/causal-best ablations before changing HMM thresholds. |
| **4** | `S8RecMemBlock` consumes the wrong flow coordinates and reference frame. Its temporal attention is bidirectional. Its recurrence differs materially from Carbon's proposed GDN. | Do not transplant this block into T-Bank-2 unchanged. |
| **5** | T-Bank-1's decoder-quality-gated writes create a sequential dependency inside an otherwise parallel 16-frame forward. The proposed negative mining can permanently encode the true object as a distractor. | Start with detached incoming state, immutable prompt prototypes, reversible negative admission and precisely defined write timing. |

## 1.3 Reference notation

The following abbreviations identify exact repository files throughout the audit.

| ID | File |
|---|---|
| `M` | `src/second_opt/vos/models.py` |
| `C` | `src/second_opt/vos/corr_kernels.py` |
| `H` | `src/second_opt/vos/hier_rec_mem_triton.py` |
| `Q` | `src/second_opt/vos/causal_objdist_q8_triton.py` |
| `R` | `src/second_opt/vos/regional_compile.py` |
| `P` | `src/second_opt/vos/pre_mem_vis.py` |
| `T` | `src/second_opt/vos/train_vos.py` |
| `E` | `results_vos/eval_vos_streaming.py` |
| `D` | `docs/objbank_teacher_student_designs.md` |
| `S` | `.cache/video_model_repo/hyena_attn_128m/src/models/temporal_mem_attn.py` |
| `U` | `.cache/video_model_repo/hyena_attn_128m/src/models/mem_policy.py` |

Artifact abbreviations refer to these directories.

- **F** — `results_vos/flagship_v3_p1_plateau_f14h/flagship_v3_p1_plateau_f14h`
- **B** — `results_vos/flagship_v3_p2a_b1_1024_native/flagship_v3_p2a_b1_1024_native`
- **S3** — `results_vos/streaming_flagship_v3/soup3_b1_b2_b3_w16_none_1024sq_p6c_v4`
- **T2** — `results_vos/streaming_flagship_v3/soup_b1_b2_w16_hellinger_hflip_ms1152_1024sq_p6c_v4`
- **T3** — `results_vos/streaming_flagship_v3/soup3_b1_b2_b3_w16_hellinger_hflip_ms1152_1024sq_p6c_v4`
- **A6** — `results_vos/streaming_flagship_12p5h/flagship_a6_1024_native_v205_w16_none_1024sq_p6c_v4`

## 1.4 What is actually running

The authoritative model configuration is `B/fork_step179817/fork_meta.json:10-272`, cross-checked against the stored checkpoint metadata.

| Component | Actual configuration |
|---|---|
| Trunk | `CorrHyena4DV3`, 2048 channels, 8 blocks, HHAAHHAA |
| Temporal mixing | `2d_plus_1d_bidir`, `causal_temporal=false` |
| Registers | Four learned registers plus four prompt anchors |
| GMoE | L4–L7, four groups, 64 experts/group, top-4/group, expert FFN 384 |
| Input and midpoint correlation | 192 channels, radius 3, dual-softmax cycle enabled |
| MFBank | 128 channels, causal-best enabled |
| PreMemVis | Enabled, routed into MFBank |
| Motion gate | Enabled, adaptive jump suppression disabled |
| Decoder | Fast2Tap-v2, decoder width 256, S2 width 48 |
| IC2 | Enabled, fast path, radius 2, 64-channel semantic correlation |
| Occ/IoU | Occ-v2 plus S4OccIoUHead |
| ARCH-1 / ARCH-2 | Both enabled |
| Training memory corruption | Base probability 0.25 |
| PtrDist / Cutie / ObjPtr / DiscMF / Q8 / S8RecMem | **Disabled** |
| Multi-object ID bank | Disabled |

The recorded model size is **964.64M parameters**. Subtracting inactive routed expert weights gives approximately **398.41M active parameters** under the nominal top-4 routing assumption.

The donor has **56 optimized 2D matrices totaling 347.08M parameters**, with reported sharding imbalance `c=1.13x`, `n=1.11x`.

Evidence: `F/stdout.log:20-23`, `B/stdout.log:35-43`, `src/second_opt/vos/gmoe/layers.py:403-404,691-701`.

Carbon's repeated `48/48`, `1.0000×` claims are stale.

---

# 2. Confirmed bugs and active-path audit

## 2.1 P0 — Frozen benchmark integrity

### No demonstrated P0 future leak in `strict_causal_n1`

The flagship contains bidirectional temporal operations. The evaluator obtains strict causality by constructing a window containing no future RGB observations and consuming only its newest output.

For a prompt at frame \(p\) and prediction at \(t\), the input is

\[
[p,\;m_1,\ldots,m_{\le14},\;t],
\qquad p<m_i<t.
\]

The relevant implementation is:

- `E:1889-1929` constructs the window.
- `E:2234` assigns `chunk_n=1` in strict mode.
- `E:2409-2459` activates objects at their actual prompt times.
- `E:2063-2089` selects only the last `n_new` predictions.
- `E:1943-1988` appends predictions to history after inference.
- `E:4233-4235,4281` separates inference inputs from GT scoring.

I independently checked the saved frame records across all six available comparison runs.

| Audit property | Result per run |
|---|---:|
| Object-frame prediction records | 138,190 |
| DAVIS | 3,923 |
| LVOS | 102,593 |
| SA-V | 31,674 |
| Unsorted memory selections | 0 |
| Duplicate memory indices within a selection | 0 |
| Selected memory frames at or after the current frame | 0 |
| Full 16-frame windows | 129,889 |
| Total RGB frame appearances | 2,148,776 |

The evaluator preloads video RGB and establishes prompt metadata before inference. Those operations alone do not establish information leakage. The model receives the selected causal observations.

**Qualification.** This result validates logged selection causality and source-level data flow. A full numerical prefix-invariance test of the model would require running inference, which I did not perform.

---

## 2.2 P1 findings

### P1-1 — S8 recurrent memory warps the wrong frame with the wrong coordinate system

**Status:** Confirmed, disabled in the flagship, blocks T-Bank-2 reuse.

**Evidence:** `M:17531-17544,17661-17664,20754-20760,21003-21006,24017,24094,12755-12771`, `H:3337-3365`.

`AllPairsAnchorCostVolumeV2` defines coordinates with

```python
ys = torch.linspace(-1.0, 1.0, Hp)
xs = torch.linspace(-1.0, 1.0, Wp)
coords = torch.stack([yy, xx], dim=-1)
```

Its output flow is approximately

\[
u_t(i)=\mathbb E_{j\in \text{prompt}}[c_j\mid i,\text{non-dust}]-c_i.
\]

The tensor has shape `[BK,T,H16,W16,2]`.

Its semantics are:

- Components ordered `(dy, dx)`.
- Normalized coordinates.
- Correspondence to the original prompt frame.

`H:3337-3365` instead constructs the preceding predicted mask and interprets this flow as stride-16 pixel displacement in `(dx,dy)` order.

```python
flow_s8 = F.interpolate(flow_4d, ...) * 2.0
dx_norm = flow_s8[:, 0] * (2.0 / W8)
dy_norm = flow_s8[:, 1] * (2.0 / H8)
```

There are three independent mismatches.

At 1024², an anchor displacement of `(0.5,0)` produces an approximately `0.015625` normalized horizontal displacement. The intended displacement is approximately `0.4921875` vertically when converted to the pixel-center coordinate convention.

Even correcting the axis and scale leaves the reference-frame mismatch.

**Minimal patch**

Choose one explicit contract.

1. For anchor correspondence, sample the pinned prompt mask and convert the normalized `(dy,dx)` coordinates for `align_corners=False`.
2. For preceding-frame correspondence, compute current-query-to-previous-key flow with the local correlation operator, reorder it and convert its displacement units exactly once.

Do not directly substitute the existing `adj_aux` tensor. `M:17809-17835` and `C:456-463` show that the default adjacent volume uses the opposite query/key orientation.

**Required regression tests:** Single-axis one-pixel translation, 16-pixel translation, non-square grids, stationary objects and a sequence where the prompt and preceding masks occupy different locations.

---

### P1-2 — CutieDRMSlotModule leaks future frames within a clip and can initialize distractors from foreground pixels

**Status:** Confirmed, disabled, blocks T-Bank-4 reuse.

**Evidence:** `M:21076-21100,21112-21128,21203-21244`.

Carbon correctly identified the unrestricted temporal attention.

```python
sl_seq = sl_bt.view(B, T * K, C)
sl_seq = sl_seq + self._mh_attn(...)
```

For `T=16` and 16 slots per frame, each query sees all 256 slots. An early-frame slot can attend to observations from later frames.

**Additional defect in Carbon's proposed fix.** The attention helper implements

```python
logits = torch.matmul(q, k.transpose(-1, -2)) * sc + attn_bias.to(dtype=q.dtype)
```

Passing Carbon's boolean lower-triangular mask directly into this helper adds `1` to permitted logits and `0` to forbidden logits. Future attention remains possible.

Use an additive mask.

```python
frame = torch.arange(T, device=x.device).repeat_interleave(n_slots)
allow = frame[:, None] >= frame[None, :]
bias = torch.zeros(
    (T * n_slots, T * n_slots),
    dtype=x.dtype,
    device=x.device,
)
bias.masked_fill_(~allow, float("-inf"))
```

Same-frame slot interaction remains permitted.

**Additional foreground contamination**

At `M:21229-21242`:

```python
valid_bg_mine = has_fg & has_bg
sim_bg = torch.where(valid_bg_mine & m0_fg, -2.0, sim_bg)
```

When the prompt fills every stride-16 cell, `has_bg=False` and no foreground locations are excluded. The negative bank is populated with true foreground prototypes.

When fewer than eight background candidates exist, unconditional top-k can also fill remaining slots with invalid locations.

**Patch:** Explicit per-slot validity, masked selection, invalid-token suppression in both read directions and a neutral fallback for empty banks.

Carbon's statement that this breaks current strict N=1 evaluation is too broad. The active model disables Cutie, and strict evaluation exposes no future observations to the latest query. The leak matters for clip supervision, state reuse and any attempt to claim equivalence between cached and clip-parallel execution.

---

### P1-3 — S8RecMemBlock contains unrestricted temporal attention and spatial wraparound

**Status:** Confirmed, disabled, blocks a causal interpretation of T-Bank-2.

**Evidence:** `H:3282-3328,3424-3452,3489-3494`.

The window path reshapes tokens to

\[
[BK\,n_Hn_W,\;T\,w_s^2,\;C].
\]

For eight-pixel windows and 16 frames, attention length is 1,024.

`H:3318` calls:

```python
F.scaled_dot_product_attention(q, k, v)
```

There is no temporal mask. There is also no spatial seam mask after the shifted window's `torch.roll`, and padded spatial cells are included.

Consequences:

- Earlier frames can consume future features.
- Opposite image boundaries can communicate through the rolled window.
- Artificial padding influences attention on non-divisible grids.
- The main window branch enters the residual without a scalar gate.

`H:3237` zero-initializes the main output projection, so the initial residual is zero. These issues become effective after training opens the projection.

**Patch**

For clip-parallel execution, construct a block mask combining:

- `source_time <= query_time`
- matching pre-roll spatial regions
- valid unpadded key positions

For a streaming implementation, prefer an explicit stateful last-frame query against cached bounded history.

The recurrent GLM component alone does not make this composite decoder causal.

---

### P1-4 — Grafting with `requires_grad=False` can break parameter partitioning and subsequent DDP unfreezing

**Status:** Confirmed implementation blocker for Carbon's schedule.

**Evidence:** `M:24895-24927,25012-25045,25050-25072,25108-25136`, `T:13279-13321`.

Several matrix-registration paths call `_claim()` without checking `requires_grad`.

For example:

```python
if isinstance(lin, nn.Linear) and _claim(lin.weight):
    matrix_params.append(...)
```

The final enumeration independently executes

```python
if not p.requires_grad:
    frozen_ids.add(id(p))
    continue
```

Then:

```python
overlap = seen_ids & frozen_ids
if overlap or ...:
    raise AssertionError(...)
```

Freezing an already claimed dense MLP weight before partitioning can produce `frozen_overlap`.

The alternative of freezing before constructing DDP and subsequently enabling gradients is also unsafe. Parameters excluded from DDP reducer registration do not automatically acquire the required reduction hooks.

The two actual donors additionally have different DDP behavior.

| Donor | Static graph | Microbatch | Gradient accumulation |
|---|---:|---:|---:|
| F, 512 | True | 4 | 1 |
| B, 1024 | False | 2 | 2 |

Evidence: `F/summary.json:485-493`, `B/summary.json:437-445`, `T:13279-13282`.

**Patch**

For the first graft implementation:

- Preserve donor parameter registration and partition order.
- Construct DDP with all eventually trainable parameters.
- Implement an explicit optimizer update mask by phase.
- Skip frozen parameter updates, momentum evolution, weight decay and router-bias updates.
- Keep hooks and gradient participation stable.

This approach preserves the simplest correctness contract. It does not provide the claimed frozen-trunk backward savings.

For genuine frozen-trunk acceleration, construct dedicated training phases with appropriate DDP wrapping, optimizer state migration and recompilation at the boundary.

---

### P1-5 — Streaming scoring can silently exclude missing predictions and accept incomplete benchmark coverage

**Status:** Confirmed evaluator-integrity defect. No demonstrated corruption of the six audited runs.

**Evidence:** `E:410-428,3088-3092,3412-3466`.

The evaluator constructs its scoring domain as

```python
scored_indices = [
    i for i in result.eval_frame_indices
    if i > p_idx and i in result.indep_masks_packed[oid]
]
```

A missing prediction disappears from the denominator. An implementation regression that disproportionately loses difficult frames can improve the reported score.

The GT loader also converts missing annotations to empty masks. That behavior conflates missing data with confirmed absence.

The shard merger checks shard IDs and duplicate objects, but has no complete expected object-frame membership check.

**CPU verification of the current datasets**

- All LVOS JPEG frames had matching annotation files.
- All 239 LVOS metadata end frames matched the final frame.
- Across all 293 SA-V objects, I found no missing per-object annotation stems relative to their video annotation union.
- The archived evaluations contain the expected 138,190 prediction records.

**Minimal patch**

```python
expected = {i for i in result.eval_frame_indices if i > p_idx}
actual = set(result.indep_masks_packed[oid])

if actual != expected:
    raise RuntimeError(
        f"{oid=} missing={sorted(expected - actual)} "
        f"unexpected={sorted(actual - expected)}"
    )
```

Apply equivalent checks to merged and HMM tracks when enabled. Require the merged object manifest and counts to match the intended evaluation cohort before publishing a summary.

---

## 2.3 P2 findings

### P2-1 — Enabling memory corruption after construction can raise `KeyError`

**Evidence:** `M:11289-11305,19764-19809,13204-13210`.

Both the IC2 and MFBank constructors establish an ordinary attribute when initial corruption probability is zero.

```python
self._mem_corrupt_prob_buf = None
```

The setter subsequently attempts:

```python
self.register_buffer("_mem_corrupt_prob_buf", ...)
```

PyTorch rejects registration under an existing non-buffer attribute. The local implementation confirms this at `.venv/lib/python3.13/site-packages/torch/nn/modules/module.py:528-573`.

The live `.25` configuration starts with a registered buffer, so this failure does not explain the current run.

**Patch:** Always register the scalar FP32 nonpersistent buffer during initialization. Update its value in place.

Also distinguish a statically enabled corruption branch from the effective probability. Returning the probability to zero currently leaves `_mem_corrupt_enabled=True`, which can still change causal-best policy at `M:20092` when `causal_best=False`.

---

### P2-2 — PtrDist confidence weighting collapses under normalization

**Evidence:** `M:19862-19895,19903-19912,19938-19980`.

The foreground pooling score includes

\[
w_i=\max(p_i,0.1p_i^{\max})c^2.
\]

The token distribution is

\[
\alpha_i=\mathrm{softmax}_i(a_i+\log(\max(w_i,10^{-4}))).
\]

When the floor is inactive, \(2\log c\) is a constant across all spatial positions and cancels exactly.

At \(c\le0.01\), all weights are floored, even for a perfect foreground pixel. The mask contribution disappears entirely, while validity still depends on `p_max > .05`.

A low-confidence slot can therefore become a globally pooled appearance vector and remain valid.

Additional issues:

- `t_prev_idx=0` duplicates the pinned foreground and distractor groups.
- Duplicate tokens change probability mass relative to the dustbin.
- The purported NMS subtracts `0.5` from non-peaks. It does not exclude them.
- Padding when `K_neg>N` repeats a valid index without separate validity.

**Patch**

Normalize the spatial distribution with mask-only weights. Apply confidence to slot admission or to the final slot-attention logits.

```python
slot_valid = has_fg & (conf >= min_conf)
slot_prior = 2.0 * conf.clamp_min(1e-6).log()
slot_logits = cosine * tau + slot_prior[..., None]
```

Suppress duplicate source timestamps and use explicit candidate validity.

---

### P2-3 — MFBank mask dropout retains the dropped reference's features and attention mass

**Evidence:** `M:11161-11219,20104-20122,20163-20198`, `C:7399-7427,7466-7505,8350-8358`.

The corruption implementation zeroes the mask weight. Both reference frames still contribute feature keys, feature values and softmax normalization.

For a dropped reference:

- Its foreground mask weight becomes zero.
- Its feature attention remains active.
- Its tokens become background candidates in the foreground/background maximum calculation.

Example with equal logits, two identical references and negligible dust:

- One dropped mask reduces the weighted foreground warp approximately by half.
- Both feature contributions remain.
- A true foreground match can enter the background maximum.

This behavior is appropriate for missing-mask simulation. It is insufficient for simulating a missing memory reference or forcing reliance on a persistent bank.

**Patch:** Define distinct corruption types for stale indices, mask degradation, missing masks and absent KV slots. For true slot dropout, remove keys from the denominator and extrema and implement the corresponding backward masking.

At base probability `.25`, selected reference staleness is sampled at `.125` per reference and mask-weight dropout at `.0625` per reference, before accounting for no-op stale replacements.

Carbon's assumption of a uniform 25% missing-memory event is inaccurate.

---

### P2-4 — Anchor flow has a BF16 cancellation defect in the fallback path

**Evidence:** `M:17648-17664`, `C:8601-8613,9454-9464`.

The fallback computes FP32 attention, then converts dust probability to the output dtype before computing non-dust mass.

```python
p_dust = attn_ext[..., N:].to(dtype=dtype)
inv_non_dust = 1.0 / (1.0 - p_dust.float()).clamp_min(1e-4)
```

For example, \(p_{\text{dust}}=0.999\) rounds to `1.0` in BF16. A true remaining mass near \(10^{-3}\) becomes a denominator of \(10^{-4}\), potentially amplifying the displacement estimate approximately tenfold.

The Triton Q2 path maintains FP32 dust probability, avoiding this specific early conversion. It still derives a small residual mass by subtraction and floors it at `1e-4`.

**Patch:** Retain the non-dust mass and coordinate numerator in FP32. Ideally, calculate the conditional spatial expectation directly.

```python
mass = attn_f.sum(dim=-1, keepdim=True)
xy = torch.matmul(attn_f, coords.float())
flow = xy / mass.clamp_min(1e-8) - coords.float()
```

Define a low-evidence fallback for extremely small mass.

For the production kernel, fuse a separately accumulated non-dust normalization into the existing online reduction and update the backward consistently.

---

### P2-5 — Local correlation permits out-of-image zero scores to win top-k and consume softmax mass

**Evidence:** `C:101-108,5527-5554,9564-9591`, `M:11523-11577`; fast local correlation in `src/second_opt/vos/fused_gn_gelu.py:6731-6755`.

Out-of-range feature positions are zero-padded. Downstream max and softmax use all \(K^2\) offset scores.

At the image corner with radius two:

- Nine offsets are spatially valid.
- Sixteen offsets are outside the image.
- A valid correlation of `-0.1` loses to a padded score of `0`.

For uniformly zero scores and a preceding mask equal to one at every valid location, the IC2 warp at that corner is only \(9/25=0.36\).

This can weaken tracking as objects enter or leave the field of view.

**Patch:** Maintain zero-padding for the convolutional cost-volume representation if desired. Mask geometrically invalid offsets before top-k, motion expectation and mask-warp normalization.

Mirror that validity mask in the backward kernel. This is an accuracy-changing experiment and should receive a separate evaluation identifier.

---

### P2-6 — S8 GLM's T=1 fallback backward has no differentiable outputs

**Evidence:** `H:2595-2619,2925-2932,3107-3136,3166-3175`.

For `T=1`, the Python reference initializes two lists of constant zero tensors and skips the recurrence loop.

The custom backward subsequently executes:

```python
torch.autograd.grad(
    (rc, ra), (pq_, pk_, v_, wg_, al_),
    ...,
    allow_unused=True,
)
```

`allow_unused=True` permits disconnected inputs. It does not make constant outputs differentiable.

**Patch:** Return zero gradients explicitly for `T<=1`, matching the mathematical derivative of the current reference.

This edge case becomes particularly relevant if the block is adapted into a one-frame streaming API.

---

### P2-7 — Q8's zero-write gate does not preserve its mutable query state

**Evidence:** `Q:438-456,553-580,880-905`.

The mutable foreground gate is proportional to \(p_{\mathrm{occ}}^2\). Even when the gate is zero:

\[
u_t=q_{t-1},
\qquad
q_t=\mathrm{RMSNorm}(u_t)\odot w_{\mathrm{norm}}.
\]

Repeated learned affine normalization changes the stored vector.

With norm weights `(1,2)`, the ratio of the second component to the first doubles on each zero-write update, ignoring rounding. The pinned query is treated separately.

**Patch:** If the desired contract is exact preservation during an absent interval, apply the update mask after normalization.

```python
q_candidate = rms_affine(u)
q_next = torch.where(write_valid, q_candidate, q_prev)
```

Alternatively introduce an explicitly bounded interpolation between previous state and normalized candidate.

Q8 is disabled in the current flagship. This defect matters for future long-horizon reuse.

---

### P2-8 — Q8 registered fallback violates the custom-op output alias contract

**Evidence:** `Q:1447-1473,1725-1732,1939-1949`.

The registered fallback returns:

```python
return qs, zero_f, zero_s, zero_s, zero_f
```

Two pairs of outputs alias each other. Its fake implementation creates independent tensors.

The local PyTorch contract explicitly forbids aliased custom-op outputs at `.venv/lib/python3.13/site-packages/torch/_library/utils.py:416-418`.

**Patch:** Allocate independent placeholders or clone the repeated outputs.

The public Python wrapper normally bypasses this registered fallback. Direct operator execution and compilation tests remain affected.

There is also a differentiation-contract discrepancy. The public reference differentiates ordinary tensor arguments, while `Q:1693-1706` detaches spatial biases, visibility and overlap in the registered backward. The main module deliberately detaches much of this evidence. Document that contract and reject unsupported differentiable inputs or add the missing gradients.

---

### P2-9 — MultiObjIDBank fails for excessive K and can drop every valid object

**Evidence:** `M:7817-7838,22435-22445`.

Training constructs:

```python
canon = torch.arange(K) % self.k_bank
rand_perm = torch.argsort(scores, dim=-1)[:, :K]
perm = torch.where(keep_canon, canon, rand_perm)
```

For `K=10`, `k_bank=8`, the canonical tensor has ten entries, while the random tensor has eight. The operation is shape-incompatible.

Evaluation wraps IDs modulo eight, causing collisions.

This directly affects the proposed K8 evaluator. The frozen benchmark contains:

| Video | Objects | Artifact evidence |
|---|---:|---|
| `HYSm91eM` | 10 | `S3/shard_0_of_8.objects.json:3524-6659` |
| `P7Ql6wAB` | 10 | `S3/shard_5_of_8.objects.json:3165-6672` |
| `sav_024246` | 9 | `S3/shard_5_of_8.objects.json:17919-19513` |

The K1-drop implementation also keeps only slot zero. If validity is `[False,True,...]`, dropping to K1 can leave no valid object.

**Patch:** Enforce bank capacity, choose a valid object for K1 dropout and maintain a stable object-to-slot assignment across frames. Provide explicit overflow handling for K exceeding capacity.

Randomized ID assignment is augmentation. It does not mathematically establish permutation equivariance.

---

### P2-10 — Native multiscale resizing has inconsistent flag handling and silent batch fallback

**Evidence:** `E:187-201,242-251,1697-1729,1915-1928,2049-2054`.

The base path respects `use_inter_area`. The native high-resolution path independently selects:

```python
cv2.INTER_AREA
if native_hi_size <= 640 or min(h_src, w_src) > native_hi_size
else cv2.INTER_LINEAR
```

Thus:

- The high-resolution branch ignores `use_inter_area` when both dimensions shrink.
- Legacy sizes at or below 640 force area interpolation.
- The two branches have different resizing semantics for equivalent settings.

Additionally, missing native-resolution data for one member of a batched group causes the entire group to revert to resizing the base-resolution tensor.

**Patch:** Centralize interpolation selection, preserve the frozen legacy policy under an explicit compatibility mode and reject incomplete native input when native TTA is required.

For the archived 1152 run, both native input and area flags were enabled. I found no evidence that it inadvertently ran at 640.

---

### P2-11 — Evaluator nonfinite handling and late prompts can produce invalid confidence or labels

**Evidence:** `E:1227-1240,1278-1282,2126-2137,2337-2346,2389-2398`.

Two relevant failure modes:

**Nonfinite confidence**

Python's expression

```python
max(-40.0, min(40.0, float("nan")))
```

evaluates to `40.0`. A NaN visibility logit can therefore become approximately certain presence.

A NaN mask logit also produces invalid probability behavior downstream.

**Late-prompt ownership**

The log-odds merger clamps probabilities to `[1e-6,1-1e-6]`. An existing object's saturated prediction and a newly prompted object's exact foreground probability may become equal after clamping. Lowest-ID tie-breaking can then override a fresh prompt.

The frozen LVOS data contains genuine late prompts, including objects introduced at frames 86, 240 and 283.

**Patch:** Fail explicitly on nonfinite model outputs during benchmark evaluation. Restore authoritative prompt ownership on newly annotated foreground pixels after merging, with a documented conflict rule.

Changing prompt ownership is an evaluation-policy change and should be versioned.

---

## 2.4 P3 findings

| ID | Evidence | Finding and fix |
|---|---|---|
| P3-1 | `E:2941-2957,3010-3018` | Legacy `is_reapp` remains true on all subsequent visible frames following an absence. Distinguish `ever_reappeared`, `reentry_event` and `within_reentry_window`. |
| P3-2 | `E:1243-1252` | Two different constant-color scalar images can become identical zero vectors after mean centering and return Pearson correlation 1. Compare uncentered inputs in the degenerate case. |
| P3-3 | `R:84-94,353-373`, `M:19799,19818-19831` | `_ptr_grid_cache` is missing from the regional eval cache snapshot registry. Add it, plus the loss caches at `R:625-626` when those modules are included. |
| P3-4 | `E:3396,4164-4207,4068` | Summary prose hardcodes 512², while configuration hashes omit batching details and checkpoint content identity. Record effective resolution, backend, batch limits, code version and checkpoint digest. |

---

## 2.5 ARCH-1 — `scale_norm_dustbin`

**Verdict: the logarithmic correction is mathematically justified. I found no reversed-sign bug.**

Evidence: `M:17572-17587,20123-20130,20556-20580,21794-21799`; `C:7421-7431,7488-7505,8565-8605`.

The normal dust probability is

\[
p_d=\frac{\exp(z_d)}
{\exp(z_d)+\sum_{j=1}^{N}\exp(z_j)}.
\]

For duplicated spatial evidence under resolution scaling, the correction

\[
z'_d=z_d+\log\frac{N}{1024}
\]

maintains the original dust odds.

| Resolution | S16 tokens | Added dust logit |
|---|---:|---:|
| 512² | 1,024 | 0 |
| 1024² | 4,096 | 1.386294 |
| 1152² | 5,184 | 1.621860 |

MFBank uses \(2N\) keys at both resolutions. Its reference denominator also doubles, so the same correction is appropriate.

### Important caveats

1. Spatial descriptors at higher resolution are not exact replicas.
2. Extreme-value statistics remain resolution-dependent.
3. The top-eight occupancy summaries are not corrected by ARCH-1.
4. Confidence-weighted keys and duplicate reference choices alter effective evidence.

`M:17689-17709` still takes maxima and top-eight means. These can drift independently of corrected dust probability.

### Checkpoint evidence

I inspected the checkpoint's scalar storages without deserializing model code.

| Learned parameter | A6 EMA | Soup3 |
|---|---:|---:|
| Input anchor `logit_scale` | 3.73968 | 3.74243 |
| Input anchor `dustbin_cos` | 0.69615 | 0.68478 |
| Mid anchor `dustbin_cos` | −0.49943 | −0.48257 |
| MFBank `logit_scale` | 3.70513 | 3.75220 |
| MFBank `dustbin_cos` | 0.71197 | 0.70264 |

At native 1024, the resulting approximate effective input-anchor dust logit changes from `29.30` to `30.28`. The MFBank effective dust logit changes from `28.95` to `31.33`.

That is a substantial change in correspondence competition. It deserves an isolated ablation alongside ARCH-2.

---

## 2.6 ARCH-2 — Can S4 scale normalization explain the absent-frame shift?

**Verdict: plausible contributor, insufficient evidence for a primary causal attribution.**

### Recomputed telemetry

I calculated mean `occ_prob` on frames with `gt_visible=false` directly from each archived `per_frame.jsonl`, using all 138,190 rows of each run.

| Checkpoint, one pass | DAVIS absent | LVOS absent | SA-V absent |
|---|---:|---:|---:|
| A6 | .07818 | .23190 | .14488 |
| B1 | .12554 | .29352 | .20211 |
| Soup2 | .11154 | .27880 | .18081 |
| Soup3 | .10739 | .27132 | .17490 |
| **Soup2 minus A6** | **+.03337** | **+.04690** | **+.03593** |
| **Soup3 minus A6** | **+.02921** | **+.03943** | **+.03002** |

The user's reported shift is correct for Soup2.

The following additional comparison is particularly informative. I paired predictions by dataset, video, object and frame, and split them according to whether the selected memory indices matched A6 exactly.

| Comparison | Dataset | Same memory | Different memory |
|---|---|---:|---:|
| Soup2 minus A6 | LVOS | +.02445, n=2,419 | +.05703, n=5,365 |
| Soup2 minus A6 | SA-V | +.01616, n=3,330 | +.04856, n=5,212 |
| Soup3 minus A6 | LVOS | +.02060, n=2,534 | +.04851, n=5,250 |
| Soup3 minus A6 | SA-V | +.01231, n=3,347 | +.04143, n=5,195 |

The shift persists with identical RGB windows. It is considerably greater when memory selection differs. This split is observational and subject to selection bias.

### Exact S4 computation

`M:12269-12318` downsamples detached final mask logits to stride four using area interpolation, performs FP32 pooling, and forms `[BK*T,137]` inputs for a 128-channel S4 feature map.

The head concatenates:

- 128 pooled feature channels.
- Maximum or averaged highest logits.
- High quantile.
- Top-16 and top-64 averages.
- Mean logit.
- Foreground area.
- Foreground confidence.
- Uncertainty.
- Existing occupancy logit.

Its effective constants are:

| Resolution | N4 | Pool epsilon | k64 | k16 | k1 |
|---|---:|---:|---:|---:|---:|
| 512² | 16,384 | 1 | 64 | 16 | 1 |
| 1024² | 65,536 | 4 | 256 | 64 | 4 |
| 1152² | 82,944 | 5.0625 | 324 | 81 | 5 |

Replicating every 512² S4 sample four times preserves these statistics at 1024², aside from floating-point behavior.

For actual sparse absent-frame hallucinations, increasing epsilon reduces the feature pooling amplitude, while averaging more high logits generally reduces extreme isolated evidence.

The direction of the resulting occupancy change is learned through normalization, a linear layer, GELU and a second linear layer. There is no guaranteed positive shift.

`M:12924-12946` additionally casts the FP32 occupancy residual to the existing occupancy-logit dtype before addition. Measure the effect of retaining an FP32 sum as an accuracy experiment.

### Other confounding changes

The A6 checkpoint stored `mfbank_causal_best=False` and lacks the new ARCH-1 and ARCH-2 fields. The effective defaults are false at `M:504-505`.

Soup3 enables all three changes. Both use PreMemVis.

The occupancy objective is also relevant. `B/stdout.log:35` confirms Varifocal occupancy training with floor `.8`. The corresponding target at `src/second_opt/vos/loss_kernels_q4_gen20d.py:716-722` is

\[
q_{\mathrm{visible}}=0.8+0.2\,\mathrm{IoU}.
\]

This objective does not establish calibrated unconditional presence probabilities.

### Recommended attribution experiment

Run the following with one checkpoint and exactly replayed memory selections.

| Variant | ARCH-1 | ARCH-2 | Causal best |
|---|---|---|---|
| Control | On | On | On |
| A | Off | On | On |
| B | On | Off | On |
| C | Off | Off | On |
| D | On | On | Off |

Record separately:

- Pre-memory visibility logit.
- Midpoint MFBank confidence.
- Input and mid anchor dust.
- MFBank dust.
- Base occupancy logit.
- S4 occupancy residual.
- Final occupancy probability.
- HMM posterior and actual suppression reason.

Repeat the promising variants with closed-loop memory selection. This separates direct head effects from the feedback loop.

**I would not disable ARCH-2 globally based on the current evidence.**

---

## 2.7 Additional active-path conclusions

### PreMemVisHead and `vis_pre_into_mfbank`

`P:91-135`, `M:20769-20795,20058-20073,21023-21027`.

PreMemVis uses normalized prompt foreground/background prototypes, spatial similarity summaries and global pooled trunk features. It emits FP32 `[BK,T,1]` logits.

Routing replaces the legacy MFBank confidence when the new logit is finite.

The legacy confidence head receives an explicit zero-gradient anchor during normal finite execution. Consequently, it should not be assumed to remain a trained, interchangeable fallback.

`P:249-261` masks void supervision but preserves a nonfinite logit on an otherwise valid target. That behavior can surface a training failure despite the MFBank's downstream fallback. Explicitly count these events.

### MFBank's two sources are frequently conceptually redundant

`M:20076-20097` selects a recent confidence-adjusted source and the highest-confidence source independently.

Both can select the same frame, including the prompt. The bank therefore represents **up to two distinct temporal observations**.

A useful architecture experiment is to require source diversity unless only one reliable frame exists. Recalibrate dust competition if invalidating duplicate references.

### PtrDist P1-4b corruption

I verified the intended previous-slot corruption fix.

`M:20206-20229` passes corrupted masks and the actual previous-slot keep mask. `M:19888-19890,19929-19931` applies that validity mask to both foreground and distractor slots.

The alleged clean-previous-mask bypass is absent from this path.

### SAMURAI inward clamp

The backward sign at `M:19709-19715` is correct under gradient descent.

- At the lower bound, negative gradient permits upward motion.
- At the upper bound, positive gradient permits downward motion.

The learned motion state uses a confidence-weighted centroid and variance recurrence at `M:19654-19695`. Increasing absence generally broadens uncertainty. The velocity extrapolation is suppressed when the preceding visibility approaches zero.

I also inspected the learned motion scalars. Soup3 has `log_sigma_base≈−0.1278` and `log_sigma_reappear≈0.2545`, corresponding to approximately `.880` and `1.290` in normalized coordinate units.

These are relatively broad spatial scales.

Most importantly, the live model appends `[exp(log_g), ny, nx]` as features at `M:20814-20830`. The direct `log_g` attention bias is consumed by the disabled Cutie path at `M:24040-24041`.

Carbon's proposed change to the standalone `log_g` output would have no direct effect on the active flagship.

### DecoderIterCorr2Pass

`M:11336-11373,11414-11449,11523-11581,11600-11620`.

The active IC2 path includes global semantic prototypes aggregated over all propagation frames, local stride-eight correlation and uncertainty-aware refinement.

It is not exclusively local.

Its dynamic prototype includes the current query itself and subsequent frames when used for early-frame clip outputs. This is valid for the flagship's final-only strict inference policy. It precludes claiming that the full parallel decoder is equivalent to a sequentially cached decoder.

The local kernel backward at `C:5628-5634` correctly implements the softmax-warp derivative for the declared zero-padded operator.

### Evaluation-mode corruption

`E:891-900,1634-1637`, `M:11362,20104`.

The model is explicitly moved into evaluation mode. Both corruption branches require `self.training`.

**Memory corruption is disabled in the audited evaluation path.** It cannot directly account for stochastic evaluation drift.

---

# 3. Ranked optimization opportunities — O1 to O10

## 3.1 Why 1024² takes approximately 50 minutes

The observed schedule is much more expensive than the summary's `total_forwards` suggests.

| Quantity | One pass |
|---|---:|
| Scored object steps | 138,190 |
| Unique active video-frame positions | 83,616 |
| Full T16 windows | 129,889 |
| RGB frame appearances | 2,148,776 |
| Mean RGB appearances per prediction | 15.549 |
| Aggregate shard wall time | 23,567.407 s |
| Slowest shard | 2,982.873 s |
| Wall-clock time | **49.71 min** |

Evidence: `S3/summary.json:24-51`, `E:2592-2631`.

`E:2631` increments `n_forwards` once per object output, even when several objects share a single GPU invocation.

Using the saved shard object records, their prompt times, sequence lengths and the evaluator's sorted rolling scheduling algorithm, I reconstructed the following **conditional** call counts.

| Video pool | Maximum batch objects | Estimated model calls | Mean objects/call |
|---:|---:|---:|---:|
| 4 | 4 | 46,196 | 2.99 |
| 4 | 8 | 29,265 | 4.72 |
| 8 | 4 | 42,787 | 3.23 |
| 8 | 8 | 28,066 | 4.92 |

For the requested `--max-batch-objs 4` and four-video pool, there are approximately 25,552 four-object calls and 9,547 singleton calls.

The code defaults to eight objects at `E:4068`. The archived summary omits the actual batch cap. The four-object figures are reconstructed under the requested assumption.

### Dominant architectural cost

At 1024:

\[
N_{16}=4096,\quad TN_{16}=65536.
\]

For an object window, input and midpoint anchor correspondence each compare roughly \(16\times4096^2\) token pairs. MFBank compares twice that many.

Together these represent approximately **1.074 billion correlation pairs per full object window**, before the four trunk attention blocks, Hyena layers, routed experts and high-resolution decoder.

The model also processes the same history repeatedly because each new observation changes the bidirectional context.

## 3.2 Why Hellinger TTA takes approximately 3.7 hours

| Run | Wall time | HMM macro J&F |
|---|---:|---:|
| Soup3 one pass | 49.71 min | 81.6995% |
| Soup2 Hellinger | 224.33 min | 82.0475% |
| Soup3 Hellinger | 223.74 min | 82.0326% |

Evidence: `S3/summary.json:48-63`, `T2/summary.json:41-65`, `T3/summary.json:41-65`.

The four-view workload is:

1. 1024 original.
2. 1024 horizontal flip.
3. Native 1152 original.
4. Native 1152 horizontal flip.

The pixel-weighted multiplier is

\[
2+2(1152/1024)^2=4.53125.
\]

The measured Soup3 ratio is

\[
13424.449/2982.873=4.501.
\]

The quadratic spatial-attention component has a theoretical scaling factor of approximately `5.204×`.

The measured ratio is consistent with model execution dominating the workload. It provides little evidence that FP64 fusion alone explains the runtime.

### Hellinger correctness

`E:1361-1408` implements the correct binary normalized square-root probability barycenter:

\[
\ell_{\mathrm{hell}}=
2\left[
\operatorname{LSE}_v(\log w_v+\tfrac12\log\sigma(z_v))
-
\operatorname{LSE}_v(\log w_v+\tfrac12\log\sigma(-z_v))
\right].
\]

The archived `.65` multiscale weight yields `.175,.175,.325,.325`.

`E:1736-1794` correctly reverses flips, aligns logits to the maximum native grid and computes arithmetic weighted IoU separately.

`E:1411-1427,1745,1946-1954,2223,2261-2268,2427-2435` correctly resolve the explicit 1152 size and corresponding prompt area.

No material mathematical error was found in the active Hellinger equation.

One endpoint caveat remains. A zero-weight high-resolution view can still change `fuse_hw`, creating a resampling difference even though its probability weight is zero. Choose the target grid from positive-weight views.

---

## 3.3 Optimization ranking

### O1 — Perform TTA fusion only on newly requested outputs

**Priority:** Immediate.  
**Risk:** Low.  
**Evidence:** `E:1637-1652,1685-1695,1745-1794,2075-2079`.

The evaluator currently converts and fuses all 16 mask outputs, then discards 15.

For batch four, four views and a 1152² fusion grid, the FP64 mask stack alone occupies

\[
4\times4\times16\times1152^2\times8
=2.53125\ \mathrm{GiB}.
\]

Keeping one output requires **162 MiB**. This saves 93.75% of that stack, including corresponding reductions in intermediate work.

**Minimal implementation**

```python
ml = out["mask_logits"][:, -n_new:, 0].float()
ol = out["occ_logits"][:, -n_new:, 0].float()

if pred_iou is not None:
    pred_iou = pred_iou[:, -n_new:, 0].float()
```

Update `_align_ml()` to reshape using the returned temporal dimension rather than input-window length.

Keep the original FP64 fusion operation and view order.

**Expected result:** A 16× reduction in full-window fusion work for steady-state strict evaluation. The end-to-end speedup depends on its measured runtime fraction.

---

### O2 — Decode only the requested temporal suffix after IC2 temporal pooling

**Priority:** Highest architectural inference optimization.  
**Risk:** Moderate.

Evidence: `M:11414-11449,11523-11581,11600-11620,12826-12946`.

Keep the full temporal operations needed for dynamic prototypes and the current query.

Then restrict the following to the latest requested positions:

- Local correlation query, retaining its predecessor.
- IC2 refinement convolution.
- S2 fusion.
- Sobel and convex upsampling.
- Final mask generation.
- S4 occupancy and IoU correction.

For the local correlation of the latest query, slice the already paired current and preceding features. Reconstructing a singleton sequence and invoking the existing `T=1` semantics would incorrectly self-correlate.

At 1024, a BF16 `[4,16,48,512,512]` S2 decoder tensor costs **1.5 GiB**. A last-frame equivalent costs 96 MiB.

Preserve the complete first-pass prototype computation. Restricting its temporal reduction changes the model.

---

### O3 — Cache frame-independent RGB stem and pre-trunk representations

**Priority:** High.  
**Risk:** Moderate.

Evidence: `M:7866-7937,8010-8092,22443-22552`.

The safe reuse boundary includes:

- RGB-only S2 stem outputs.
- RGB-only S4 outputs before prompt injection.
- RGB patch embeddings before role-dependent additions.
- Independently computed correlation descriptors.
- Prompt-conditioned anchor correlations for an identical prompt and frame.
- Adjacent correlations for an identical ordered pair.

I simulated bounded per-object LRU caches using the exact S3 memory selections.

| Cache | 32 entries | 64 entries |
|---|---:|---:|
| Frame/anchor reuse | **60.24%** | **69.52%** |
| Ordered adjacent-pair reuse | **40.85%** | **43.38%** |

The 32-entry frame cache recorded 1,294,497 hits over 2,148,776 appearances.

At 1024, a single BF16 RGB stem output takes approximately:

- S2, 64 channels — 32 MiB.
- S4, 128 channels — 16 MiB.

A 32-frame combined cache is approximately 1.5 GiB per independent stream before metadata and allocator overhead.

Share RGB-only features across objects of the same video. Use bounded capacity and separate view/resolution keys.

**Do not cache L0–L3 outputs across arbitrary windows.** Bidirectional temporal mixing and contextual attention invalidate that reuse.

---

### O4 — Eliminate repeated CPU stacking and redundant host-to-device transfers

**Priority:** High.  
**Risk:** Low to moderate.

Evidence: `E:1667-1676,1698-1715,1910-1929`.

The evaluator repeatedly stacks CPU-resident uint8 frame lists for every object window.

The one-pass archive contains approximately **6.15 TiB** of logical uint8 RGB input appearances across the eight shards, before normalization or repeated allocation.

Use:

- Shared per-video frame storage.
- Bounded device-resident uint8 frame rings.
- Index gathers for selected windows.
- Prompt transfer once per object and resolution.
- Persistent pinned transfer buffers.
- Asynchronous copying of newly arriving frames.

Maintain the original FP32 conversion and normalization order for parity.

The highest-value savings occur on long LVOS videos and simultaneous objects using overlapping history.

---

### O5 — Remove per-object host synchronization from quality and HMM updates

**Priority:** High.  
**Risk:** Moderate for bit-identical parity.

Evidence: `E:1227-1240,1278-1282,1943-1967,2089,2480-2482`.

Current hot-path operations include:

- Occupancy `.cpu()`.
- IoU `.cpu()`.
- Foreground count `.item()`.
- Dynamic boolean selection for foreground mean.
- Peak probability `.item()`.
- Another area `.item()`.
- Repeated occupancy transfers.

Compute the necessary statistics once per batch and transfer a compact `[B,n_new,n_stats]` tensor.

The frozen spread policy uses occupancy for nudging. It does not require foreground quality scores for actual memory selection. Preserve quality reporting, but permit deferred calculation where it cannot influence inference.

Retain the existing mathematical aggregation and test rounding around every threshold.

---

### O6 — Compute image-pair correlation once per video frame

**Priority:** High for CPU overhead.  
**Risk:** Low.

Evidence: `E:1243-1252,2480-2482`.

Every object computes FP64 Pearson correlation for the same pair of RGB frames.

The archived S3 workload contains 138,190 object steps across 83,616 distinct active video-frame positions. Shared calculation can eliminate approximately **39.5%** of duplicate pair computations under identical predecessor conditions.

Cache:

```text
(video, previous_frame_idx, current_frame_idx, resolution)
```

Compute the original FP64 formula once. Preserve the actual predecessor key around late prompts and irregular input sampling.

This computation can also overlap with the next GPU invocation.

---

### O7 — Overlap video loading, mask packing and scoring

**Priority:** Medium-high.  
**Risk:** Low.

Evidence: `E:138-158,2323-2398,2570-2591,4239-4305`.

The evaluator already overlaps some CPU scoring and uses a packed-mask equality shortcut at `E:2881-2895`.

Remaining serialization includes:

- Synchronous video creation and preload during pool refill.
- Multiple device-to-host packed mask transfers for raw, merged, HMM and HMM-merged predictions.
- Repeated GPU tensor creation for object lookup tables and scale vectors.
- Waiting on bounded pending scoring consumers.

Recommended changes:

1. Prefetch the next video without delaying active runners.
2. Batch packed-mask transfers across output variants.
3. Use event-tracked pinned output buffers.
4. Reuse object-ID lookup tables.
5. Retain exact packed equality and the existing CPU boundary calculation.

---

### O8 — Eliminate repeated memory-policy reconstruction and improve batch utilization

**Priority:** Medium.  
**Risk:** Low for policy caching, higher for rebatching.

Evidence: `E:1074-1133,1160-1177,1897-1908,2606-2626`.

The scheduler computes memory selection to determine group shape, followed by another selection inside `_prepare_window`.

For spread, the chosen count is known from history length and capacity.

For `two_timescale`, the selection currently replays the bank from the beginning for every query. This is quadratic in video duration.

Maintain the same ordered keyframe/FIFO state incrementally and update it once per committed observation.

Benchmark the existing batch cap against eight, with numerical checks. The conditional call reconstruction suggests up to a 36.7% reduction in model invocations when moving from four to eight at fixed video pool size. Actual computation per object remains substantial.

The existing shard balance is already good. Improving only eight-way load balancing has limited potential.

---

### O9 — Optimize the active GMoE inference and MFBank backward kernels

**Priority:** High engineering value, higher implementation effort.

#### GMoE inference

The active expert dimensions are important.

`src/second_opt/vos/gmoe/layers.py:537-574` requires

```python
self.d_in <= 256 and self.d_out <= 256 and self.d_ff <= 256
```

for the Gluon specialized paths.

The flagship's group width is 512 and expert FFN width is 384.

Consequently, enabling `use_gluon_infer_resident` alone cannot activate the existing specialized path for the flagship dimensions.

Optimize the actual `expert_ffn` fallback for the `[512,384,512]` expert geometry, including sorted route reuse and avoiding unnecessary intermediate tensors.

The evaluator already refreshes BF16 shadows at `E:895-900`. Do not duplicate that optimization.

#### MFBank backward

`C:7591-7663` recomputes attention over both reference banks to calculate the softmax row correction:

\[
D_i=\sum_j P_{ij}\,\mathrm dP_{ij}.
\]

For linear readouts this can instead derive from previously saved outputs and corresponding upstream derivatives:

\[
D_i=
\langle \mathrm dF_i,F_i\rangle+
\langle \mathrm dP_{0,i},P_{0,i}\rangle+
\langle \mathrm dP_{1,i},P_{1,i}\rangle+
\mathrm dp_{d,i}p_{d,i}.
\]

Preserving FP32 pre-cast accumulations is important. Computing the correction from rounded BF16 features changes gradients.

This optimization needs reference gradient tests for duplicate source indices, dust saturation, absent foreground and corrupted reference slots.

---

### O10 — Capture stable inference regions and restructure the S8 scan for future use

**Priority:** Medium, conditional on profiling.

`E:4229` enters `eval_eager_guard`. `R:361-373` explicitly enforces eager evaluation for variable-aspect workloads.

The frozen square benchmark has a highly concentrated shape distribution. A separate inference backend can target steady-state combinations of:

- `T=16`
- object batch 1–4
- resolution 1024 or 1152
- fixed view transform
- fixed prompt and output buffer layouts

Capture only verified regions. Retain eager handling of short warm-up windows.

For future S8 memory, `H:2936-2950` performs multiple full tensor permutations and launches one program per `B*K*H`.

At `B=2,K=1,H=4`, this gives eight programs performing large spatial scans. Consider decomposing the execution into tiled spatial reductions, compact temporal state updates and parallel spatial readouts.

This optimization is irrelevant to present inference until S8 memory is enabled.

---

## 3.4 Can these deliver a genuinely lossless 2–4× speedup?

**A 2× target is worth pursuing. A guaranteed 2–4× claim is currently unsupported.**

A 2× speedup requires removing 50% of total wall time. A 4× speedup requires removing 75%.

The principal obstacle is full-window contextual trunk execution. Exact feature caching ends before that contextual computation.

I recommend three measured implementation stages.

| Stage | Changes | Acceptance test |
|---|---|---|
| A | O1, O4, O5, O6, O7, policy caching | Identical frame selection, packed masks and all aggregate metrics |
| B | O2 and O3 | Same checks plus intermediate tensor comparisons |
| C | Optimized expert kernels, capture and rebatching | Full 325-video replay with exact mask and metadata comparisons |

Use the following as the lossless contract:

- Identical selected memory indices.
- Identical raw and HMM packed masks.
- Identical independently scored and merged outputs.
- Identical reappearance-event membership.
- Identical J, F and all reported aggregate metrics.
- Explicit accounting of any floating-point differences, including values close to decision thresholds.

`W_rgb=4`, an architectural memory bank, approximate Hellinger arithmetic and changing HMM behavior belong in separate accuracy-changing experiments.

---

# 4. Adversarial verdict on Carbon's object-bank and grafting blueprint

## 4.1 Review of the four headline code catches

| Carbon catch | Verdict | Required correction |
|---|---|---|
| Cutie future leak | **Verified** | Use additive blocking or native boolean SDPA semantics. Fix invalid negative mining and inherited temporal dependencies. |
| Dedicated `graft_opt` | **Correct underlying concern, incomplete implementation** | Register the entire optimization lifecycle, preserve donor partition and validate state identity. |
| 128M CUDA-graph breakers | **Verified with qualifications** | Dynamic hints are conditional. Additional host synchronizations, Python branches and recurrent-state ownership also require changes. |
| Wave-29 Zero-Conv | **Verified mechanism** | Actual Wave-29 code retains positive scalar gates and a custom activation. Exact gradient opening requires nonzero downstream signal. |

---

## 4.2 Carbon's empirical baseline contains several incorrect numbers

Evidence: `D:35-52`, `S3/summary.json:61-63,495-576,664-745,750-914`, `T2/summary.json:63-65,665-741`.

### Corrected official-view telemetry

All values below are percentages.

| Metric | Soup3 raw | Soup3 HMM-v4 | Soup2 Hellinger HMM-v4 |
|---|---:|---:|---:|
| Macro J&F | 81.176 | 81.700 | 82.047 |
| DAVIS | 89.727 | 89.815 | 89.989 |
| LVOS | 78.324 | 78.675 | 79.104 |
| LVOS age 1–25 | 91.361 | 91.618 | 91.889 |
| LVOS age 26–50 | 86.221 | 86.430 | 86.257 |
| LVOS age 51–100 | 83.499 | 83.949 | 84.125 |
| LVOS age 101–200 | 77.767 | 77.877 | 78.213 |
| LVOS age 201+ | 73.432 | 73.853 | 74.646 |
| LVOS reapp@1 | 48.754 | 44.678 | 45.745 |
| LVOS reapp@5 | 60.144 | 59.051 | 60.681 |
| LVOS reapp@10 | 64.247 | 63.797 | 64.965 |
| LVOS absent FP | 36.331 | 23.279 | 21.981 |
| SA-V | 75.476 | 76.608 | 77.049 |
| SA-V reapp@1 | 43.480 | 37.679 | 38.212 |
| SA-V absent FP | 20.850 | 12.854 | 12.480 |

Carbon's LVOS absence denominator of 6,796 is incorrect. The archived result contains **7,784** absent frames.

The raw LVOS `>=0.1%` absent false-positive rate is **16.110%**, rather than 18.1%.

### The HMM tradeoff is genuine

On Soup3, HMM-v4 changes:

| Metric | Change |
|---|---:|
| LVOS reapp@1 | −4.077 pp |
| SA-V reapp@1 | −5.800 pp |
| LVOS absent FP | −13.052 pp |
| SA-V absent FP | −7.996 pp |
| Overall macro | +0.524 pp |

The affected event counts are 696 LVOS and 719 SA-V.

The HMM improves overall performance while hurting first-frame reappearance. That supports placing additional research effort into visibility and recovery.

### The causal diagnosis is overstated

`D:62-64` claims that `p_occ<.88` directly causes the HMM to zero the frame.

Actual implementation at `E:1259-1327`:

\[
u=\operatorname{clip}((c_{\mathrm{adj}}-.55)/.35,0,1)
\]

\[
p_{\mathrm{stay,abs}}=.50+.44u.
\]

Reappearance evidence can be established by any of:

- `occ >= .52`.
- `occ >= .40`, peak `>= .72`, at least four foreground pixels.
- `occ >= .18`, peak `>= .88`, at least four foreground pixels.

The implementation also contains a prior floor, jump handling, peak protection, continuous knee suppression and a second native-resolution speckle rule at `E:2370-2379`.

The `.88` threshold is a mask-peak threshold in one branch.

On the actual Soup3 event frames:

| Dataset | Reappearance events | `occ >= .52` | HMM posterior `< .48` |
|---|---:|---:|---:|
| LVOS | 696 | 481 | 194 |
| SA-V | 719 | 378 | 325 |

Instrument the suppression decisions individually before attributing the entire loss to one gate.

### Reappearance and decay metric interpretation

`E:3011-3018,3278-3297` confirms:

- `reapp@1` measures the first visible event frame.
- `reapp@5` and `@10` are averages over subsequent windows, truncated at the end of the video.
- Age buckets average over eligible objects.
- The 201+ age bucket includes 217 LVOS objects, compared with 239 in the earliest bucket.

Therefore the 17.77-point early-to-late gap includes cohort changes. It does not directly measure the within-object effect of memory decay.

### Gen10B retrospective correction

`D:71-79` attributes the historical result to `81.86%` versus `83.35%`, and reports `111.9` versus `97.9 ms`.

The live `results_vos/gen10b_full/gen10b_full_summary.json:396-421,844-869` reports:

| Recorded field | g10b_1 | g10b_7 |
|---|---:|---:|
| Completed steps | 6,041 | 5,236 |
| Reported step time | 125.267 ms | 117.331 ms |
| Best J&F | 58.2687% | 56.7767% |
| Train wall time | 810.9568 s | 661.9929 s |

The `−805` steps and `−1.492 pp` differences are real in these records. The cited absolute scores and runtime explanation are not supported by this artifact.

The historical comparison combines several architectural changes. It cannot identify pointer starvation or DiscMF capacity as the causal explanation by itself.

---

## 4.3 `stream_spread_v2` and `two_timescale` affect the object-bank proposal

### Spread-v2 can deliberately eject the immediate predecessor

`E:1024-1071` first constructs a recency-biased sequence ending at the latest history position. It then nudges **any** slot below `.15` occupancy toward unused candidates above `.45`.

That includes the latest slot.

In S3 I found:

- **10,758** full windows without `t-1`.
- **1,923** later windows in which the first propagation frame was selected again.
- **229 of 696** LVOS reappearance events lacking `t-1` despite a full window.
- **309 of 719** SA-V reappearance events lacking `t-1` despite a full window.

A concrete example is `S3/per_frame.jsonl:792`. For frame 51, memory ends at frames 48 and 49. Frame 50 is absent.

The existing policy is causal. Its consequences matter because `AdjacentFrameCostVolume` treats adjacent positions in the **selected sequence** as neighbors.

The local radius remains `3×16 = 48` input pixels at both 512 and 1024. Carbon's claim of ±96 pixels at native 1024 is incorrect.

**Recommended ablation:** Pin the actual preceding frame, reserve one slot for the latest trustworthy visible frame and perform spread nudging only on the remaining slots. Record true timestamp differences for every correspondence.

### Two-timescale does not enforce its advertised hard minimum gap

`E:1098-1133` initializes the bank as consecutive history slots.

For capacity 14, the default keyframe count is six.

If the initial pinned candidates have high confidence and subsequent candidates have lower confidence, the initial six adjacent keyframes can stay indefinitely. `mem_min_gap` governs promotion decisions, not a global postcondition.

Carbon's requirement that these slots always satisfy a gap of six needs a different initialization and repair policy.

The student implementation at `U:158-183` has analogous replacement semantics.

---

## 4.4 Log-odds merge is a valid implemented heuristic with a meaningful failure mode

Evidence: `E:2113-2137`.

The current rule is

\[
P_0=\prod_k(1-p_k),
\]

\[
P_k=(1-P_0)
\operatorname{softmax}_k\left(\frac{\operatorname{logit}(p_k)}{.85}\right).
\]

This matches its documented equation.

For two independently suppressed probabilities of `.45`:

\[
P_0=.3025,\qquad P_1=P_2=.34875.
\]

The merger assigns a foreground object even though both individual probabilities are below `.5`.

This can resurrect uncertain predictions after HMM suppression. It is a property of the aggregation assumption.

A learned mutual-exclusion head at `M:12947-12953` currently uses a background logit of zero with per-object logits. Its decision rule differs from the frozen product-background merge.

Do not silently replace one with the other when evaluating T-Bank-3. Report both the independent and merged views.

---

# 4.5 T-Bank-1 — DAM-Ptr16, parts, negatives and presence

**Verdict: best primary research candidate after substantial corrections.**

### A. Exact state size

Carbon's tensor list at `D:171-175` requires the following storage per object.

| State | Bytes |
|---|---:|
| 16×128 BF16 foreground pointers | 4,096 |
| Foreground centroids | 128 |
| Foreground timestamps | 64 |
| Foreground quality | 64 |
| Foreground validity | 16 |
| Four 128D FP32 parts | 2,048 |
| Part validity | 4 |
| Twelve 128D FP32 negatives | 6,144 |
| Negative quality | 48 |
| Negative validity | 12 |
| Absence counter | 4 |
| **Total** | **12,628** |

That is **12.33 KiB/object**, or 404,096 bytes for `B=2,K=16`.

It excludes alignment, ring pointers, negative timestamps, provisional negatives, double buffering and any projected KV cache.

The bank is indeed small. Its training activations merit more scrutiny than its stored state.

### B. The proposed write schedule creates a dependency cycle

At `D:181-196`, frame \(t\) reads \(\Sigma_{t-1}\) at the L3→L4 boundary. Its write decision uses S4 predictions generated after L7 and mask decoding.

Hence:

\[
x^{L3}_t
\rightarrow \text{read}(\Sigma_{t-1})
\rightarrow x^{L7}_t
\rightarrow \hat m_t,\hat q_t
\rightarrow \Sigma_t
\rightarrow \text{read}_{t+1}.
\]

The current trunk and IC2 process a whole clip together.

It is impossible to implement the exact desired sequential feedback in a single unchanged parallel T16 forward.

**Recommended first version**

1. Read a detached snapshot of the incoming bank throughout a training chunk.
2. Generate candidate writes from completed decoder predictions.
3. Resolve writes in chronological order after the forward.
4. Carry the resulting detached bank into the next chunk.
5. Use the same delayed-write semantics during corresponding evaluation experiments.

An alternative is a lightweight causal pre-memory writer producing independently supervised proposals before the midpoint. Its accepted entries can be scanned within a chunk. Decoder-confirmed quality arrives later.

These are different algorithms and require separate controls.

### C. The proposed positive write gate is excessively restrictive for reappearance

Carbon's write confidence is

\[
q_t=\hat{\mathrm{IoU}}_t\,p_t^{\mathrm{pres}}\,p_t^{\mathrm{pre}}.
\]

The threshold is `.55`, alongside `p_pres>=.65` and a margin requirement.

At `p_pres=.65` and `p_pre=.80`, even a perfect predicted IoU gives `.52`. The gate cannot open.

I evaluated a relaxed necessary condition using the archived Soup3 predictions, treating the current occupancy probability as the proposed initial presence probability.

```text
occ_prob >= .65
pred_iou * occ_prob >= .55
```

This assumes the missing PreMemVis factor equals its maximum possible value of one and ignores the margin criterion.

| Ground-truth condition | LVOS | SA-V |
|---|---:|---:|
| All reappearance events | 696 | 719 |
| Pass relaxed necessary condition | 351 | 250 |
| Maximum admitted fraction | **50.4%** | **34.8%** |
| Absent frames passing relaxed condition | 964 | 511 |

The full gate can only admit fewer of these events. These figures are proxy bounds for the proposed initial Soup3-based implementation, not observed T-Bank behavior.

Further, `T:4108-4111` trains predicted IoU on valid visible propagation frames. Its absence behavior is not calibrated by that loss.

**Patch:** Separate long-term positive admission, provisional reentry and ordinary recent-memory writes. A low-confidence reacquisition should be able to produce a provisional candidate without permanently modifying the positive bank.

### D. False-negative mining can poison the bank

`D:194-196` treats `p_pres<.25` as confirmed absence and writes high-positive-affinity clusters into the negative bank.

This is precisely the condition encountered when the model misses a true reappearance.

A false absence prediction can create this feedback loop:

1. The genuine target reappears.
2. It matches a stored part.
3. The presence head remains uncertain.
4. The target becomes a DRM negative.
5. The part-versus-negative margin collapses.
6. Recovery becomes harder on future frames.

**Correction**

Use a provisional negative queue with:

- Separate expiration times.
- Independent confirmation across observations.
- A maximum similarity threshold against immutable positive anchors.
- Spatial consistency checks.
- Cancel-on-reacquisition behavior.
- A bounded initial contribution to the negative margin.

Training with `gt_vis==0` only for negative admission creates an inference mismatch. Ground truth is useful for supervising an admission classifier and measuring contamination, while the actual writer should consume deployable observations.

### E. The proposed NoPE representation is not position-independent

`D:179` projects already contextualized L3 tokens.

The trunk uses spatial positional information and temporal context. Removing explicit position additions in the new projection does not remove existing spatial and temporal information.

Principal-axis quadrants also suffer from:

- Eigenvector sign ambiguity.
- Near-circular masks with unstable eigenvectors.
- Axis swaps.
- Horizontal-flip correspondence ambiguity.
- Tiny or empty part regions.

Use immutable prompt part descriptors, temporal matching over permutations or a soft assignment mechanism, confidence-gated updates and explicit empty-region handling.

### F. Re-entry trigger mathematics

`D:185` contains

\[
\sigma\left(4\left(\frac{\min(a,6)}3-1\right)\right)
\sigma(\operatorname{TopKMean}(\Delta)-.5).
\]

At exactly three missing frames, the age component equals `.5`.

At zero margin the matching component is approximately `.3775`. Even at a mature absence age it can create significant relief without positive evidence.

The temperature \(\tau\) in the margin definition also determines the meaning of the `.5` and `.08` thresholds. It is unspecified.

The margin definition needs finite behavior when either positive or negative banks are empty. Otherwise a maximum over an entirely invalid set can produce `-inf` or an undefined subtraction.

The cached student implementation already demonstrates safe validity handling at `S:8235-8244`.

### G. The proposed presence multiplication breaks exact graft identity

`D:190` proposes

\[
P_{\mathrm{final}}=p_{\mathrm{pres}}\sigma(\ell_{\mathrm{mask}}).
\]

At initialization, for a pixel with mask probability `.8` and presence `.6`, the output becomes `.48`. An existing positive pixel has become negative despite a zero-initialized presence residual.

Moreover, the frozen evaluator already applies HMM suppression.

**Patch:** Preserve the existing mask and occupancy outputs at initialization. Add a zero-initialized occupancy-logit residual and train the independent presence representation with an auxiliary objective. Evaluate probability multiplication and HMM replacement as separate, calibrated postprocessing experiments.

### H. VRAM and latency estimates

`D:205-207` predicts `+5.82M`, `+24ms` and `+.38GB` at 1024.

For `B=2,T=16,N=4096`, a single projected `[B,T,N,128]` tensor occupies:

- BF16 — 32 MiB.
- FP32 — 64 MiB.

A two-head 28-key FP32 attention score tensor occupies approximately 28 MiB.

The proposed state is tiny. Multiple projected activations, normalized FP32 features, additional hidden states, saved backward tensors and optimizer states can easily exceed the stated isolated allocation.

Most importantly, a full-width added `[2,16,4096,2048]` BF16 residual is **512 MiB** by itself.

Use a fused residual addition or narrow intermediate projection and measure peak live allocation. The stated `.38GB` is not established.

---

# 4.6 T-Bank-2 — CompIC2 and S8 associative memory

**Verdict: promising decoder-only control. The proposed reuse assumptions require correction.**

### Existing code does not implement the claimed GatedDeltaNet

`D:139,216,228` describes a chunkwise WY GatedDeltaNet and ConvGRU.

`H:2567-2619,2690-2733,3455-3479` implements normalized positive-feature linear memory:

\[
M_t=\alpha M_{t-1}+w_tK_t^\top V_t,
\]

\[
Z_t=\alpha Z_{t-1}+w_t\sum_i k_{t,i},
\]

\[
r_t=\frac{q_tM_{t-1}}{q_tZ_{t-1}}.
\]

It uses ELU+1 queries and keys, an anchor read and a mutable read.

There is no corresponding delta-rule erasure term, WY representation or recurrent ConvGRU in the block.

The existing scan also:

- Initializes state from the prompt.
- Omits the final write because it serves only intra-clip reads.
- Decays previous memory even when `w_gate=0`.
- Does not return a deployable final carry state.

A streaming bank needs an explicit final update and a state-returning interface.

### Carbon's proposed matrix equation has a covariance mismatch

`D:222` uses

\[
M_t=\alpha M_{t-1}(I-\beta\bar k\bar k^\top)
+\beta\sum_i w_i v_i k_i^\top.
\]

The erasure depends on a single mean key. The additive update depends on all individual keys.

Consider two equal-weight observations \(k_1=-k_2\). Their mean is zero, so erasure vanishes even though both keys span a meaningful occupied direction.

A coherent normalized batch update is

\[
G_t=\frac{\sum_i w_i k_i k_i^\top}{\epsilon+\sum_i w_i},
\qquad
A_t=\frac{\sum_i w_i v_i k_i^\top}{\epsilon+\sum_i w_i},
\]

\[
M_t=\alpha_tM_{t-1}(I-\beta_tG_t)+\beta_tA_t.
\]

Use normalized keys, bounded write strength and explicit identity updates on rejected writes.

This is a proposed algorithm requiring its own reference implementation and convergence tests.

### Additional decoder mismatch

`D:224` upsamples stride-eight output by four, producing stride two. The existing decoder already performs IC2 and a learned high-resolution reconstruction at `M:12826-12922`.

For identity grafting, add the new residual to the actual pretrained output at a defined resolution. Replacing the pretrained pass-two pathway with a zero residual on pass one changes the initial checkpoint prediction.

**Recommended A2:** Begin with the corrected CompIC2 competitor and anchor-verification residual. Introduce the associative scan only after that control is established.

---

# 4.7 T-Bank-3 — Shared-trunk multiplex

**Verdict: worthwhile separate architectural track. Carbon's expected aggregate speedup is mathematically optimistic.**

The benchmark has 138,190 object steps and 83,616 distinct active video-frame positions.

Even an ideal unlimited-object shared trunk executing once per active video frame gives

\[
138190/83616=1.653\times
\]

as the reduction in object-level trunk workload.

Carbon's estimate of approximately 58,400 shared steps and a 2.37× aggregate reduction is incompatible with the saved frame records.

The achievable wall-clock gain from sharing alone will also depend on existing batching and the per-object decoder.

### Existing trunk sharing

The live architecture already has significant shared-trunk support:

- `M:22435-22539` selects IDs, constructs per-object evidence and combines it into the shared trunk.
- `M:20748-20767` expands midpoint features across objects.
- `M:20964-20975` combines per-object deltas.
- `M:12660-12718` demultiplexes decoder features.

A new contribution should be measured against this existing path.

### Critical memory scaling

At `B=1,K=8,T=16,1024²`, the following materialized BF16 tensors would occupy:

| Tensor | Storage |
|---|---:|
| `[1,8,16,4096,2048]` midpoint features | 2 GiB |
| `[1,8,16,256,128,128]` S8 features | 1 GiB |
| `[1,8,16,48,512,512]` S2 features | 3 GiB |

Single-call K8 inference is not free. Implement object tiling, shared projections and compact object-specific residuals.

### Other required fixes

- Stable slot assignment over changing active-object sets.
- No future access to late prompt masks.
- Explicit shared-window selection when objects have different historical selections.
- No independent-object equivalence claim when windows are combined.
- Benchmark SA-V independent masks separately from exclusive palette datasets.
- Preserve a genuine K1 baseline.

`D:242` references a distractor loss at the wrong location. It is defined at `src/second_opt/vos/ws2_losses.py:410`.

More importantly, `T:18602` currently enters the WS2 temporal/distractor loss branch only when `not use_mo_step`.

The proposed multi-object training requires explicit new loss wiring.

---

# 4.8 T-Bank-4 — Causal Cutie and beam hypotheses

**Verdict: lowest immediate priority.**

Carbon's claimed compression from a `d=2048`, `+96M` slot module is incorrect.

`M:21146-21185` defaults to:

- Model width 2048.
- Slot width 256.
- Eight RAM and eight DRM slots.
- Two slot layers.
- Four heads.

`B/fork_step179817/fork_meta.json:138-143` confirms these exact settings.

Counting the current linear projections, layer norms, seeds and gates yields about **3.19M parameters** for this module at the specified configuration.

There are additional architecture concerns.

1. The midpoint residual uses `gamma_drm=.05` and a randomly initialized `from_q`. Enabling the module is not an exact identity graft.
2. The per-slot attention mask must be additive, as discussed in P1-2.
3. Cached consolidated history changes the contextual representations of historical frames.
4. Forking only slot state does not preserve equivalent inference if the branch also affects trunk or decoder predictions.
5. Four-frame branch pruning cannot retroactively revise already emitted predictions in a strict causal benchmark.

The claimed `<11%` ambiguity rate and latency costs need measured branch-trigger histograms.

---

# 4.9 Student CUDA-graph audit

## Carbon's first catch — variable FIFO size

**Verified, with an important qualification.**

`S:389-424` varies KV length according to `max_active_fifo_hint`.

However:

- When the hint is `None`, the full ring is already used.
- `S:459-463` uses static clip bounds under compilation, and returns `None` for a supplied existing state.
- `S:474-495` converts device flags to CPU lists in eager clip execution.

Variable KV shape is a real problem for a dynamically hinted captured pipeline. Six captures are not an inherent requirement of every current execution path.

## Carbon's second catch — Python step-index baking

**Verified.**

`S:67,622,678`, `U:125,221-234`.

Python uses:

```python
cur_step = int(prev_mem_state.step_idx)
```

That integer controls timestamp creation, stride decisions and retention behavior. A captured fixed launch can repeatedly use the original host-side value.

Moving the counter into a device tensor is necessary.

### Additional blockers missing from the blueprint

| Location | Problem |
|---|---|
| `S:475,481` | `.cpu().tolist()` executes host synchronization |
| `S:572,629` | `.any().item()` controls Python branching without hints |
| `S:622,1239,7175` | Python modulo controls whether a write executes |
| `S:1249` | Python write-tick arithmetic |
| `S:6934,7182` | S8Corr's prompt and non-prompt host decisions |
| `S:7296-7314` | Newly constructed recurrent state requires explicit persistent-buffer ownership |
| `U:252-259` | No-write handling returns a dataclass state with separately updated metadata |
| `U:298-320` | Gathered state must be committed to buffers consumed on the next replay |

A device counter alone does not solve these issues.

### Correct static inference contract

- Fixed `[B,Kpad,...]` state allocation.
- Device-resident frame timestamps and per-object prompt timestamps.
- Fixed launch topology for prompt, propagation and rejected writes.
- Device boolean masks controlling state updates.
- In-place copy-back into stable input buffers or explicitly managed state-buffer pairs.
- Dummy valid sink for empty attention rows.
- Output suppression for invalid/unseen objects.
- Explicit per-video reset.
- Independent clocks for video streams entering and leaving a rolling batch.

`torch.where(valid, 0, -1e4)` produces a uniform distribution when every location is invalid. A safe dummy key plus output validity masking is required.

**Validation:** Compare eager and captured state tensors after every step over 1,000+ frames, including late prompts, missing observations, rejected writes, ring wraparound, K padding and asynchronous resets.

The blueprint's already-verified graph and FPS claims at `D:457-460` are unsubstantiated by the inspected implementation.

---

## 4.10 Student candidate review

| Candidate | Verdict | Main correction |
|---|---|---|
| **S-Bank-1** | Strong accuracy baseline | Explicit pointer attention balancing, honest KV accounting, capture-safe state |
| **S-Bank-2** | Strongest speed challenger | Normalize matrix write statistics and guarantee exact freezing |
| **S-Bank-3** | Useful multi-object mode | Include K-dependent queries, output masks and decoder costs |
| **S-Bank-4** | Exploratory | Resolve weight dimensions, sensory storage and update stability |

### S-Bank-1

`D:284-295`.

At 1024, the spatial ring contains \(7\times4096=28672\) spatial tokens plus 24 pointers.

One BF16 K/V pair costs:

\[
2\times28696\times256\times2
=28.02\ \mathrm{MiB}.
\]

Two separate projected-layer KV copies require approximately 56.05 MiB.

But `S:135-136,239-240` projects K and V per attention layer from the supplied memory. The design must specify whether it stores raw memory, layer-projected memory or both.

The pointer tokens contribute just

\[
24/28696=.0836\%
\]

of token positions at 1024. At equal logits their attention mass is correspondingly tiny.

Explicit role embeddings do not guarantee meaningful pointer utilization.

Use a separate pointer normalization group, a learned log-prior offset or a parallel small pointer read. Measure pointer attention mass and the effect of removing pointers after training.

### S-Bank-2

`D:302-308`.

The listed matrices contain:

\[
8(32)^2+4(16)^2=9216
\]

elements, or exactly 18 KiB in BF16.

That part of the state estimate is correct.

The proposed update uses an unnormalized \(K^\top K\). With thousands of spatial keys, its largest eigenvalue can easily exceed one. A bounded scalar gate does not ensure a contracting recurrence.

Normalize by effective write mass or an explicit spectral bound.

Also, \(\beta=0\) alone gives \(S_t=\alpha S_{t-1}\). A value such as `.99` leaves only approximately 13.4% of state magnitude after 200 rejected observations.

Use an exact branchless state-preservation operation on rejected writes.

The bank is constant in elapsed video length. Its pinned spatial anchor and per-frame readout remain resolution-dependent.

### S-Bank-3

`D:312-319`.

Seven frames containing 16 summary tokens each give 112 tokens per object. The compression ratio is correctly approximately 256× in token count at native 1024.

However, the proposal still has:

- K-dependent summary state.
- K-dependent pointer queries.
- K-dependent high-resolution masks.
- Potentially quadratic cross-object interaction.

The claimed near-constant complexity in K applies only to shared components.

The proposed `0.14MB` state is plausible for compact summaries with limited metadata. It cannot represent the full S8Corr propagation state without additional accounting.

### S-Bank-4

`D:29,323-325`.

The overview describes a \(64\times64\) fast-weight matrix. The detailed design describes a two-layer 64→32→output MLP with 2,080 weights.

That weight count implies a scalar output:

\[
64\times32+32\times1=2080.
\]

The two descriptions implement different functions.

The claimed `.24MB` full-state budget is inconsistent with ordinary spatial memory representations. At 512, three stride-eight BF16 maps with only 16 channels already cost

\[
3\times64^2\times16\times2=384\ \mathrm{KiB}.
\]

This excludes the anchored descriptor, momentum, fast weights and mask metadata.

Require an explicit channel/layout/quantization specification before accepting this candidate's memory or throughput estimates.

---

# 4.11 Fast grafting and ZeRO-1 — required implementation corrections

## A. Donor paths

`D:356-357` references nonexistent monolithic fork paths.

The actual donors are:

```text
results_vos/flagship_v3_p1_plateau_f14h/
  flagship_v3_p1_plateau_f14h/
    fork_step170900/
      fork_manifest.json
      gens/g170900_eb6080853581/
        model.pt
        fork_meta.json
        rank0.pt ... rank7.pt
```

```text
results_vos/flagship_v3_p2a_b1_1024_native/
  flagship_v3_p2a_b1_1024_native/
    fork_step179817/
      fork_manifest.json
      gens/g179817_30b7a22887bd/
        model.pt
        fork_meta.json
        rank0.pt ... rank7.pt
```

Evidence: both `fork_manifest.json:1-17`, `F/stdout.log:17152-17154`, `B/stdout.log:970`.

The native fork is an intermediate plateau donor. Soup3's evaluated checkpoint is step 187700. The 81.70% measurement cannot be assigned automatically to either fork.

## B. Strict model load

`T:16749-16788` validates generation identity before using `strict=True`.

The additive-load concept is appropriate, but Carbon's suggested prefixes do not match live names.

Actual parent paths include:

```text
mid_corr_block.mf_bank.
decoder.s4_occ_iou_head.
```

Evidence: `M:20569-20586,12572-12573`.

**Critical additional issue:** Activating the existing PtrDist implementation widens the MF output by 26 channels at `M:19811-19816`.

The original midpoint width is

\[
(192+11)+(256+4)+(128+6)+3=600.
\]

Enabling PtrDist raises it to 626.

`M:20620-20627` then changes two pretrained tensors:

```text
mid_out_norm.weight     [600]       -> [626]
mid_proj_back.weight    [2048,600]  -> [2048,626]
```

`strict=False` does not permit matching keys with incompatible tensor shapes.

Even zero-extending the projection would change RMS normalization statistics.

**Recommended implementation:** Preserve the 600-channel path and add a parallel residual branch after the existing midpoint result at `M:20827-20830`.

For model loading, enforce:

```python
missing = set(live_state) - set(donor_state)
unexpected = set(donor_state) - set(live_state)

assert missing == declared_new_keys
assert not unexpected

for name in donor_state:
    assert donor_state[name].shape == live_state[name].shape
```

Require exact declared key membership. Broad prefix acceptance alone permits unintended missing donor parameters.

---

## C. `graft_opt` requires much more than an extra attribute

`T:2226-2266` traverses a fixed list of child optimizer attributes. `graft_opt` is absent.

`T:2887-2930` also rebuilds wrapper group references.

`T:2975-3012` loads optimizer leaves and treats unknown current paths as fresh.

`src/second_opt/train.py:210-243,270-307,340-428` implements the live hybrid optimizer's parameter groups, clipping, zeroing, asynchronous stepping and persistence.

The actual B donor resumed six loaded leaves at `B/stdout.log:43`.

```text
matrix_opt.attn_opt
matrix_opt.mlp_opt
aux_opt.post_aux_conv_opt
aux_opt.sub0
aux_opt.sub1
aux_opt.sub3
```

A dedicated new leaf is a good strategy, subject to all of the following.

| Integration point | Required implementation |
|---|---|
| Partition | Claim graft parameters exclusively before ordinary auxiliary fallback |
| Optimizer construction | Independent AdamW groups with explicit weight-decay classification |
| Traversal | Add the child to every discovery and refresh path |
| Fork save | Persist graft moments and parameter manifest |
| Fork load | Permit exactly the intended new leaf to be fresh |
| Group exposure | Include the live graft dictionaries in `param_groups` |
| Zero gradients | Support ordinary, auxiliary-only and deferred zeroing |
| Clipping | Include graft gradients in the intended clipping policy |
| Step | Execute graft updates in synchronous and asynchronous paths |
| Nonfinite behavior | Skip all associated updates consistently on rejected steps |
| EMA | Update graft EMA after corresponding optimizer writes complete |
| Scheduling | Preserve independent donor and graft LR multipliers |

A direct AdamW child typically has path `graft_opt`. A wrapper containing `.optimizer` can produce `graft_opt.optimizer`. The concrete topology determines the path.

### Positional identity matters more than matching group lengths

A saved optimizer's positional state can load successfully into an equal-length but reordered parameter group.

For every existing rank-local leaf, preserve and validate:

```text
leaf path
group index
ordered canonical parameter names
parameter shapes
parameter dtypes
rank ownership
optimizer implementation
```

The existing uniform-leaf check detects path inconsistencies. It does not establish all those identities.

Adding parameters to one auxiliary optimizer does not inherently reshard every existing ZeRO matrix. The consequence depends on which partitioner receives the new parameters.

### Recommended first implementation

Use a small replicated graft AdamW optimizer after DDP gradient reduction. Preserve the donor's matrix and auxiliary optimizers intact.

This simplifies the new state while avoiding the risk of changing the routing and ownership of existing optimizer leaves.

Explicitly integrate it before the appropriate EMA update. `T:18930-18947` shows that EMA can already run inside `step_async`.

---

## D. EMA and schedule handling

`T:16824-16839` confirms `--fork-reset-ema` exists and resets EMA, SWA, GMoE shadows and the EDM2 archive.

Carbon's recommendation is reasonable for additive graft initialization.

However, the live training schedule uses absolute step counts and global progress.

At `T:3928-3952`, retargeting requires a compatible plateau WSD fork and protects against already-entered decay.

The proposed schedules imply:

| Stage | Fork step | Added steps | New absolute total |
|---|---:|---:|---:|
| A | 170,900 | 18,000 | 188,900 |
| B | 179,817 | 8,500 | 188,317 |

A desired 3,500-step Stage-A cooldown corresponds to roughly `3500/188900=.01853` of the absolute total if using the existing total-relative schedule.

A 1,500-step Stage-B cooldown corresponds to `.00797`.

Simply putting the fraction of additional steps into the global scheduler can place the schedule at the wrong point.

Also audit the other progress-based cooldowns, data-stage transitions and optimizer-specific schedules.

### Router freeze is latched

`T:17979-17984` sets `gmoe_bias_frozen_latched=True`. The later update at `T:18981-18991` respects that latch.

Carbon proposes freeze → unfreeze → freeze.

Reusing this one-way latch for the initial phase can permanently disable router adaptation.

Introduce separate state:

```python
freeze_now = temporary_graft_freeze or permanent_cooldown_freeze
```

Only permanent cooldown should set the irreversible latch.

### Differential learning rates

The native optimizer has materially different initial learning rates:

- Attention matrix `.0095`.
- MLP matrix `.00034`.
- Auxiliary `.00047`.
- Router `.00006`.
- Expert `.00072`.

Evidence: `B/stdout.log:38`, `B/summary.json:274-296,444-445,618-620`.

Applying a common `4.5e-5` rate does not preserve a `.15×` donor learning-rate relationship.

Scale each donor group's own base rate. Give the graft its own warm-up and cooldown.

---

## E. Budget reality check

I calculated medians from training records marked `event=train`, split by actual frames per clip.

| Donor | T | Median forward | Median backward + all-reduce | Median step |
|---|---:|---:|---:|---:|
| F, later training | 16 | 96.94 ms | 201.85 ms | 302.68 ms |
| F, later training | 8 | 102.52 ms | 198.26 ms | 309.01 ms |
| B | 16 | 453.76 ms | 1065.78 ms | 1535.69 ms |
| B | 8 | 431.19 ms | 964.03 ms | 1410.17 ms |

Evidence: `F/metrics.jsonl:16001-17091`, `B/metrics.jsonl:1-1680`.

The different T8/T16 microbatch configurations explain why step time is not proportional to temporal length.

At measured native T16 speed, 8,500 steps take approximately

\[
8500\times1.53569/3600=3.63\text{ hours}.
\]

That excludes added architecture, Self-KD, evaluation and checkpoint overhead.

Carbon's 3.2-hour target requires average steps below 1,355 ms, approximately 12% faster than the measured native baseline.

`B/summary.json:770-771` records peak allocated/reserved memory of approximately 162.27/167.24 GB.

There may be sufficient memory headroom for a small bank, but the proposed native schedule and peak allocation need a measured benchmark.

---

# 4.12 Wave-29 Zero-Conv — verified mechanism and missing safeguards

The relevant code exists at:

`.cache/video_model_repo/hyena_attn_128m/src/models/compic2.py:193-225,608-648`.

The actual implementation:

- Initializes the second convolution's weights and bias to zero.
- Retains positive boost and relief gates of `.5` and `.25`.
- Uses a monotone nonnegative straight-through activation.
- Conditions the effect on visibility age and prior observation.

For a new residual

\[
y=x+W_{\mathrm{out}}h_\theta(x),
\qquad W_{\mathrm{out}}=0,
\]

the initial gradients satisfy

\[
\nabla_{W_{\mathrm{out}}}L=g^\top h_\theta,
\qquad
\nabla_\theta L=0.
\]

Carbon is correct that a single zero output projection avoids the ordinary double-zero saddle.

The claim that \(h_\theta\ne0\) guarantees a nonzero output gradient is too strong. Gradient cancellation, hard gates, zero upstream gradients and disconnected losses remain possible.

Necessary checks:

- Exact zero initial residual.
- Finite hidden features. `0 × NaN` remains NaN.
- Nonzero output-projection gradient on examples with valid supervision.
- Opening of upstream learning after the first applied update.
- No new changes to pretrained normalization denominators.
- No unintended changes to RNG order or dropout.
- Identical initial mask, occupancy, router choices and base losses under matched conditions.

The historical Wave-29 report at `.cache/video_model_repo/hyena_attn_128m/reports/DISTILL_REPORT.md:1028-1038` includes a reentry experiment. That evidence does not independently establish successful transfer of the proposed teacher bank.

---

# 4.13 Three-chunk carry — autograd, data ordering and train/test mismatch

`D:199-202,391-393,424-432`.

The design estimates only detached state storage. A correct implementation requires a sampler and execution contract.

### Required training invariants

1. **Stream identity.** Carry must be keyed by recording, object, augmentation instance, rank and microbatch stream.
2. **Original prompt.** Continuation chunks must preserve the object's original prompt. New GT masks at every chunk boundary would create artificial re-prompting.
3. **Absolute timestamps.** Spread sampling creates nonuniform gaps. Use actual frame positions.
4. **Detached ownership.** Stored state must be detached and independent of tensors still needed by backward.
5. **Functional updates.** Avoid modifying an incoming state tensor in place while autograd retains it.
6. **Per-rank ownership.** Do not use ordinary DDP-synchronized model buffers as a cross-video state store.
7. **Consistent recurrent ordering.** Prefetching and accumulation must not overwrite the wrong stream.
8. **Checkpoint resume.** Save carry and sampler progress together or reset both at a formally defined boundary.
9. **Invalid-step handling.** Define whether a rejected optimization step also rejects its recurrent state.
10. **Recomputation safety.** Activation checkpoint replay and no-grad auxiliary passes must not commit state twice.

`detach()` alone shares storage with its source. Use new storage for carried state where the existing storage may be overwritten before backward.

### Detached state can starve the writer

If the bank writes only detached vectors and a later chunk consumes those vectors, the later task loss cannot train the earlier writer through that boundary.

The writer needs its own current-chunk learning signal:

- Prompt/reappearance contrastive supervision.
- Positive versus distractor ranking.
- Admission prediction.
- Current-frame prototype consistency.
- Explicit read/write usefulness objectives.

### `W_rgb=4` is a separate inference regime

The flagship was trained with a mixture of temporal lengths. The actual fork metadata includes:

- Long-window sampling probability `.35`.
- Minimum window extent 32.
- T8 interleave probability `.25`.

Evidence: `F/fork_step170900/fork_meta.json:392-407`.

It has no established training contract for replacing twelve RGB observations with persistent pointers.

Shrinking the window changes:

- Bidirectional temporal features.
- Attention normalization and temporal interactions.
- MFBank candidate distributions.
- IC2's global dynamic prototypes.
- Occupancy calibration.
- Motion recurrence.
- The first half of the trunk.

The proposed cached L0–L3 representations are also context-dependent.

**Recommendation:** Train W4 explicitly as a separate sampled mode after the W16 bank is working. Use matched causal W16 teacher targets and identical object trajectories.

Carbon's `3.4×` speed estimate is a plausible performance target for a changed model. Its accuracy-retention claim remains unverified.

---

# 4.14 Bank-aligned Self-KD review

`D:329-344`, `src/second_opt/vos/self_kd.py:15-23,96-100,341-342,1061-1066,1173`.

The existing Self-KD path provides helpful infrastructure but differs from the proposed objective.

### Problems to resolve

**1. Clean teacher causality**

A clean dense teacher processing frames after the student's current prediction supplies privileged future information.

Such supervision may be a legitimate separate offline-distillation experiment. It cannot be described as strictly causal teacher supervision.

Use causal prefix endpoints corresponding to each student observation.

**2. Mask supervision threshold**

The existing implementation uses a soft-IoU ramp from `.35` to `.70`. Carbon proposes a hard `.45` cutoff.

That is a loss change requiring a controlled comparison.

**3. Presence calibration**

The pretrained teacher's occupancy output mixes visibility and quality supervision. It should not automatically become a calibrated target for unconditional presence KL.

**4. Gram matrix correspondence**

Carbon proposes matching four parts and four negatives, producing an 8×8 Gram matrix.

S-Bank-1's description allocates only three non-prompt NoPE parts. The slot assignments and mined negatives also differ between teacher and student.

Before comparing Gram matrices, define:

- Corresponding semantic slots.
- A matching assignment.
- Valid pair masks.
- Normalization by the actual number of valid pairs.
- Finite behavior when the ROI or negative set is empty.

Gram geometry is invariant to orthogonal basis changes. It does not solve arbitrary slot permutations.

Soup3 contains no persistent DRM state. It cannot directly provide those teacher targets without an additional validated extraction mechanism.

**5. Readout dimensions**

The existing `self_kd.py` hook captures `taps[-1]` at the decoder boundary. For the examined teacher, that is a trunk-width representation, nominally 2048 channels.

A generic `256→256` mapping does not align it without an additional teacher-side projection or a different decoder tap.

**6. Student frame drops**

A student taking steps at gaps of 2, 4 and 8 needs timestamps and age-dependent decay reflecting those actual gaps. Advancing a device counter by one at each received observation does not reproduce teacher elapsed time.

---

# 4.15 Probe48 — currently underspecified and statistically unsafe as a promotion gate

Evidence: `D:408-416,435-438,466-468`.

### Corrected DAVIS workload

The six specified videos contribute:

| Video | Objects | Scored object frames |
|---|---:|---:|
| pigs | 3 | 234 |
| india | 3 | 240 |
| gold-fish | 5 | 385 |
| lab-coat | 5 | 230 |
| bike-packing | 2 | 136 |
| dogs-jump | 3 | 195 |
| **Total** | **21** | **1,420** |

The document predicts approximately 2,100.

I found 56 eligible LVOS videos under the stated length/event conditions and 109 SA-V videos with at least two aggregate events. The document does not specify enough tie-breaking and sampling rules to select a reproducible subset from those candidates.

### Calibration regression is underdetermined

The available one-pass v3 evaluation directories contain B1, Soup2 and Soup3. I found no corresponding standalone B2/B3 full-streaming result directories there.

Even with five highly correlated checkpoints:

- Three dataset coefficients plus an intercept consume four degrees of freedom.
- Soup2 and Soup3 are correlated with their constituent checkpoints.
- A high in-sample \(R^2\) provides little generalization evidence.

An affine fit with four observations and four free parameters can interpolate the observations exactly.

### Correct Probe48 implementation

`E:4117-4127` is the appropriate insertion point, immediately after frozen dataset discovery and before shard partitioning.

`E:3720` lies in the self-test section.

The implementation should:

1. Validate the full frozen manifest and evaluation firewall.
2. Filter by explicit dataset-qualified recording keys.
3. Validate exactly 48 distinct selected videos.
4. Record expected object counts and scored-frame counts.
5. Record the canonical subset SHA-256.
6. Partition only the selected tasks.
7. Publish paired changes relative to a fixed control.

I recommend selecting the probe by independently defined length, object-count, visibility and occlusion strata. Reserve a separate set of videos or model families for validating ranking reliability.

Use paired bootstrap resampling at the video level. Require full 325-video evaluations for promotion decisions.

### Promotion gates need mathematical corrections

At an 81.7% baseline:

- Retaining 99.6% allows a `.3268 pp` drop.
- An absolute `.30 pp` limit is stricter.
- The average Soup3 HMM absent FP is approximately 18.07%.
- A 3-point absolute reduction corresponds to approximately 16.6% relative improvement.

Carbon's alternative formulations are close but not identical.

Choose explicit absolute thresholds and define whether they apply to filtered, unfiltered or both evaluation views.

---

# 4.16 Revised experimental recommendation

## Phase 0 — Establish reproducible fork and evaluation infrastructure

Before training a bank:

- Exact donor-load parity.
- Ordered optimizer identity validation.
- Independent graft optimizer.
- Temporary router freeze implementation.
- Stable DDP behavior.
- Carry data-loader contract.
- Fixed Probe48 manifest.
- Additional visibility and bank diagnostics.

The claim at `D:466` that all of this fits comfortably into fewer than 120 lines is unrealistic for a fully tested implementation.

## Phase 1 — Teacher accuracy screens

| Priority | Candidate | Purpose |
|---|---|---|
| A0 | Identical donor continuation with matched sequential sampling | Isolate the effect of the data and schedule |
| A1a | Immutable prompt part descriptors with a zero-output residual | Establish whether global part matching helps |
| A1b | A1a plus positive-only temporal bank | Measure persistent positive-memory value |
| A1c | A1b plus provisional, reversible negatives | Measure distractor rejection without permanent poisoning |
| A1d | A1c plus independently supervised presence residual | Separate visibility gains from bank gains |
| A2 | Decoder-only anchor verification and competitor margin | Compare a simpler downstream graft |
| A1+2 | Best verified combination | Test interaction after both individual effects are known |

Use equal sample budgets for architecture comparisons and separately report equal-time results.

Carbon's proposed A0 disables chunk carry while the experimental arms use it. A matched sequential sampler in A0 is essential even if it stores no state.

## Phase 2 — A superior low-risk bank variant to include

I would add a **prompt-anchored positive bank with provisional distractors and explicit uncertainty**.

Its state consists of:

- An immutable original prompt descriptor.
- Four immutable or slowly updated part descriptors.
- A small recent positive FIFO.
- A diversity-ranked long-term positive set.
- Short-lived negative candidates.
- Confirmed negative descriptors with aging and reversible deletion.

The admission rule should measure three independent properties:

1. Agreement with the immutable prompt or an established identity prototype.
2. Reliability of the current segmentation.
3. Novelty relative to already stored descriptors.

For negatives, require repeated evidence that the candidate belongs to a competing region. Never promote an isolated high-affinity missed reappearance immediately into permanent DRM.

The principal advantage is recoverability after a bad prediction. A long-lived bank needs a mechanism to undo a mistaken write.

## Phase 3 — Native-resolution and student promotion

My recommended ordering is:

1. Corrected **T-Bank-1**.
2. Simplified **T-Bank-2** decoder-only control.
3. **S-Bank-1** fixed spatial-plus-pointer baseline.
4. **S-Bank-2** normalized associative-state challenger.
5. **T-Bank-3/S-Bank-3** multi-object deployments.
6. Causal Cutie and S-Bank-4 exploratory work.

---

# Final assessment

| Question | Conclusion |
|---|---|
| Is the frozen strict evaluator demonstrably leaking future frames? | **No evidence of a leak** in the audited active path. |
| Is ARCH-1 mathematically backwards? | **No.** The log-token correction has the correct sign. |
| Could ARCH-2 contribute to the absent-frame shift? | **Yes.** The shift is confirmed, and causal attribution requires fixed-window controls. |
| Is PtrDist P1-4b using clean previous masks despite corruption? | **No.** The corrected mask and validity paths are present. Its confidence normalization still needs work. |
| Is the inward motion clamp reversed? | **No.** Its gradient signs are correct. |
| Is Hellinger fusion mathematically wrong? | **No material error found** in the active equation. It performs avoidable full-window work. |
| Can 2–4× lossless speedup be promised? | **No.** There are substantial exact-work-reduction opportunities, but the unchanged contextual trunk limits the achievable gain. |
| Should Carbon's graft plan launch unchanged? | **No.** Optimizer lifecycle, identity preservation, freeze phases and recurrent ordering are unresolved. |
| Best next architecture | **Corrected T-Bank-1 with immutable anchors, reversible negatives and explicitly defined carry semantics.** |

The most important empirical result is that the visibility shift, memory-selection feedback and HMM recovery penalty coexist. Solving only one of them is unlikely to establish the proposed long-horizon gains. The strongest next experiment is a controlled separation of those mechanisms, supported by the corrected graft infrastructure and a faster, numerically verified evaluator.