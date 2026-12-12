# Bug & Optimization Audit — Track 2

**Scope:** Loss kernels, WS2, GPU augmentation, native and synthetic T=16, OKLS/NorMuon, deterministic DDP, Born-Again Self-KD, EMA/SWA/EDM2, and the Flagship v3 training stack.

**Audit method:** Independent source inspection, CPU-only analysis of existing training logs, checkpoint metadata, packed dataset files, and frozen streaming predictions. I ran no CUDA commands, imported no GPU frameworks, modified no repository files, and avoided the excluded audit reports.

All source references below are relative to `/home/catid/second/src/second_opt/vos/`, unless otherwise specified. `Q4` denotes `loss_kernels_q4_gen20d.py`. `speedups/` denotes `sm103_speedups/`. Optimizer references use `../optimizers/`.

---

# 1. Executive Summary

## 1.1 Findings

| Severity | Count | Assessment |
|---|---:|---|
| **P0** | **0** | No demonstrated catastrophic failure requiring intervention in live B4 |
| **P1** | **5** | Incorrect supervision, sampling, or distributed gradient weighting |
| **P2** | **7** | Conditional correctness, numerical robustness, checkpoint compatibility, or observability defects |
| **P3** | **1** | Misleading validation reporting |
| **Optimization** | **10** | Ranked opportunities with estimated impact and implementation risk |

The counts include confirmed implementation defects with conditional triggers. I distinguish those from calibration hypotheses throughout.

### Live B4 recommendation

**Continue the current B4 run.** I found no evidence of a teacher-state loading failure, broken KD schedule, mismatched active DDP collectives, or an incorrect EMA origin that warrants interrupting production.

There are three material qualifications.

- B4 can inherit an upward visibility-calibration bias from Soup3 through its **absent-frame KD objective**.
- The primary T=8 sampling pool is operating under an infeasible repeat budget that substantially changes its requested dataset distribution.
- The existing KD telemetry systematically samples KD-enabled steps and cannot establish the actual global gate acceptance rate.

These affect interpretation of the resulting checkpoint and the design of subsequent experiments.

## 1.2 Top five bugs

| Rank | Finding | Severity | Primary evidence |
|---|---|---|---|
| 1 | Mixed long-window augmentation can turn the target's own image into a supervised negative | P1 | `data.py:18080-18109`, `vos_aug_triton.py:1692,1966-1994` |
| 2 | Forked training budgets include completed stages, overriding intended domain sampling | P1 | `train_vos.py:12020-12049`, `phase6_hygiene.py:1412-1431` |
| 3 | Flash correlation auxiliary ignores source-token validity inside softmax | P1 | `train_vos.py:1734-1747`, `metrics.py:1675-1729` |
| 4 | K=1 S4 IoU supervision uses rank-local normalization despite synchronized loss configuration | P1 | `train_vos.py:4095-4111,18707-18720` |
| 5 | WS2 clamps distributed denominators in the wrong order | P1 | `ws2_losses.py:391,402,676` |

## 1.3 Top five optimizations

| Rank | Opportunity | Estimated savings |
|---|---|---:|
| O1 | Distill one of two accumulation microbatches, or reduce teacher cadence | 105–145 ms/step averaged across B4 |
| O2 | Lower-resolution teacher with full-resolution student | 65–120 ms/step averaged across B4 |
| O3 | Apply missing teacher-specific inference optimizations | 15–45 ms/step averaged across B4 |
| O4 | Fuse KD statistics, gating, KL and backward | 8–25 ms per active step, substantial temporary VRAM |
| O5 | Chunk the ACV-Q2 fast path to support native 1024:T16 | 5–25 ms/step if faster than the existing fallback |

These are engineering estimates. O1–O3 overlap substantially and must not be added together.

## 1.4 Most important forensic result

I matched **138,190 identical object-frame keys** across A6, B1, Soup2 and Soup3.

The upward visibility shift survives restriction to absent frames where **both A6 and Soup2 predicted completely empty masks**.

| Dataset | Both-empty frames | A6 mean `occ_prob` | Soup2 mean | Change |
|---|---:|---:|---:|---:|
| DAVIS | 43 | 0.05144 | 0.09142 | **+0.03998** |
| LVOS | 3,963 | 0.05628 | 0.08541 | **+0.02913** |
| SA-V | 5,962 | 0.04092 | 0.06708 | **+0.02616** |

There is a genuine conditional calibration shift. Changes in the population of raw false positives explain another substantial part of the aggregate result.

**`temp_consist_occ_weight=0.03` cannot directly supervise an absent frame upward through the implemented temporal consistency loss.** Its GT-visible-pair gate excludes those frames. Section 3 explains the more plausible mechanisms, including a concrete B4 KD gradient reversal.

---

# 2. Confirmed Bugs — P0 → P1 → P2

## 2.1 P0 — No confirmed production-critical failure

I explicitly checked the following suspected failure modes.

| Suspected failure | Finding |
|---|---|
| Soup3 accidentally loaded raw weights | Teacher requests EMA and the loader refuses fallback. Actual Soup3 contains an EMA-derived soup |
| Teacher participates in student DDP | Frozen separate model, invoked under `no_grad()` |
| Teacher receives corrupted memory | Teacher configuration disables memory corruption and enters evaluation mode |
| `schedule_basis=run` immediately anneals KD away | Correctly uses the remaining 7,883-step run |
| KD cadence produces mismatched rank collectives | Step-derived cadence is rank-independent under the live configuration |
| `static_graph=True` breaks alternating KD | Effective static graph is disabled for gradient accumulation |
| B4 loses B1 EMA origin | Actual fork carries `ema_step_offset=170900` |
| Pure-BF16 training prevents FP8-SDPA cooldown | Independent SDPA cooldown branch exists and was exercised by B3 |
| G14 deterministic DDP hook lazily initializes shared norm scratch | Live C++ implementation preallocates the buffer |
| Native packed masks are decoded with reversed bit order | Native Triton sampling uses little-endian bit extraction |

These checks establish the source-level behavior and, where indicated, corroborating runtime evidence. GPU numerical equivalence remains untested under the CPU-only constraint.

---

## 2.2 P1-1 — Mixed long-window batches can create false-negative training images

**Confidence: High. Reachable in the B4 recipe.**

### Evidence

- `data.py:14278-14283` — independent per-sample long-window selection.
- `data.py:18068-18109` — physically splits ordinary and long-window samples into separate augmentation calls.
- `vos_aug_triton.py:1692` — selects the next batch row as donor, falling back to the same row for `B=1`.
- `vos_aug_triton.py:1704,1774` — ordinary copy-paste and B1 distractor paste require `B>1`.
- `vos_aug_triton.py:1822-1857` — occlusion augmentation can still execute for `B=1`.
- `vos_aug_triton.py:1928-1994` — unavailable or rejected pan falls back to cutaway.
- `vos_aug_triton.py:2353-2364,2475-2515,2649-2666` — samples donor RGB while clearing masks.

### Root cause

Live B4 uses a T=16 microbatch of two.

A mixed batch becomes:

```text
Original batch       [ordinary, long-window]
Ordinary subbatch    [ordinary]      B=1
Long-window subbatch [long-window]   B=1
```

The augmentation kernel computes:

```python
donor_b = tl.where(B > 1, (b + 1) % B, b)
```

For a singleton cutaway, the donor is the target clip itself. At `vos_aug_triton.py:1966-1979`, the linear transform is negated for singleton batches, producing a flipped/rotated version of that same source image.

The kernel subsequently sets `_C_FLAG_ZERO_MASKS`.

Consequently, the RGB can still contain the recognizable target while the generated annotation declares it absent.

The clean-pan checks at `:1939-1947` do not prevent this. They determine whether the pan is usable. A failed pan reaches the problematic fallback.

### Impact

With independently eligible samples and `p_lw=0.35`, the probability of a mixed two-sample batch is:

\[
2(0.35)(0.65)=45.5\%.
\]

This is the probability of entering the mixed-batch regime under those assumptions. Actual false-negative incidence is lower and depends on long-window eligibility, augmentation RNG, video content and transformations.

There is a second effect. `B>1` donor-dependent distractor augmentation silently disappears in both singleton subbatches.

A B4 teacher receives the same augmented RGB and prompt. A valid teacher detection in this falsely negative sample can be rejected by the GT-agreement gate, leaving the erroneous hard supervision intact.

### Minimal patch

For the immediate correctness fix:

```python
# Cutaway fallback
if do_pan_eff:
    apply_clean_pan()
elif B > 1:
    apply_donor_cutaway()
else:
    keep_original_frame_and_labels()
```

Apply equivalent protection to every self-donor synthetic disappearance path.

The preferred implementation preserves the original batch and passes per-row long-window flags to the augmentation kernel.

**Regression test:** Force mixed `B=2`, failed pan, a centered asymmetric foreground target and deterministic augmentation RNG. Assert that a transformed copy of the target cannot become supervised empty merely because its subbatch contains one row.

---

## 2.3 P1-2 — Forked training budgets override the configured sampling distribution

**Confidence: High. Confirmed in live B4 initialization logs.**

### Evidence

- `train_vos.py:4186-4211,4231-4248` — computes clip-budget shares from full progressive stages.
- `train_vos.py:12020-12049` — uses those shares before fork restoration.
- `train_vos.py:12108-12127,12287-12303,14493-14511` — constructs shared quota pools.
- `phase6_hygiene.py:1412-1431,1537-1544` — infeasible-budget fallback normalizes by repeat capacities.
- `data.py:6895-6935,6998-7004,7748-7765` — converts those probabilities into actual domain scheduling priorities.
- `results_vos/specs/flagship_v3_p2d_b4_1024_selfkd_v257.json:7,112-119,153-164`.
- `results_vos/flagship_v3_p2d_b4_1024_selfkd_v257/flagship_v3_p2d_b4_1024_selfkd_v257/stdout.log:5,38-43`.

### Root cause

The spec requests:

```text
total_budget_clips = 13,500,000
domain_repeat_limit = 100
```

The primary manifest receives a calculated budget of approximately 8.473 million clips.

Its actual capacity is:

\[
58,415 \times 100 = 5,841,500.
\]

The B4 log explicitly reports an infeasibility factor of approximately 1.45.

The fallback computes:

\[
p_d=\frac{N_dR_d}{\sum_jN_jR_j}.
\]

With a common repeat limit, the resulting distribution is proportional to dataset size.

### Actual primary-pool distortion

Derived from `data/manifests/train_manifest_v17_t8_native1024_v257_hd3d.json:4-23`.

| Domain | Requested B4 | Infeasible fallback | Change |
|---|---:|---:|---:|
| `sav_long` | 45.00% | **20.54%** | −24.46 pp |
| `pillar_c_3d` | 4.00% | **25.86%** | +21.86 pp |
| `lvos_v2` | 12.00% | 5.14% | −6.86 pp |
| `vipseg` | 3.00% | 8.56% | +5.56 pp |
| `vost` | 2.00% | 3.42% | +1.42 pp |
| `lvis_pseudo` | 1.00% | 5.82% | +4.82 pp |

These are primary T=8 pool probabilities. Long-window replacement, the separate T=16 pool and actual sampling receipts determine the final mixed distribution.

B1 exhibited the same failure mode with a 5.0915-million capacity against the same approximately 8.473-million requested primary budget.

**Evidence:** `results_vos/flagship_v3_p2a_b1_1024_native/flagship_v3_p2a_b1_1024_native/stdout.log:5-18`.

### Why this matters

B4 has only 7,883 optimizer steps remaining.

Its expected consumption is approximately:

\[
7883 \times [0.75(32)+0.25(64)] =315,320\text{ clips}.
\]

The exact count varies with the T=8/T=16 interleave RNG.

Using the entire historical progressive schedule to determine a newly introduced manifest's sampling distribution can overwhelm the intended B3/B4 calibration correction.

### Minimal patch

Resolve the fork's actual remaining schedule before constructing quota pools.

```python
remaining_stage_slots = intersect_stages_with_remaining_run(
    stages, fork_step, total_steps
)

remaining_budget = expected_global_clip_draws(
    remaining_stage_slots,
    world_size,
    grad_accum,
    interleave_prob,
)
```

For continuing manifests, subtract previously committed per-domain consumption from remaining caps. For newly introduced manifests, initialize their own remaining-run budgets.

Also record the effective probabilities and actual per-domain draw counts in the training summary.

---

## 2.4 P1-3 — Flash correlation auxiliary permits gradient leakage through ignored tokens

**Confidence: High. Relevant to VOST/VIPSeg.**

### Evidence

- `models.py:17590-17607,17635-17644`.
- `train_vos.py:1734-1747,18519-18524`.
- `corr_kernels.py:3508-3551`.
- `Q4:9972-9982,10438-10445`.
- `metrics.py:1586-1600,1654-1710,1711-1733`.

### Root cause

The dense correlation reference implementation correctly excludes ignored keys and queries before normalization.

The optimized path supplies already-normalized `p_fwd` and `p_bwd` maps.

The backward warp is constructed from the raw target:

```python
yt_ds = F.interpolate(target_masks.float(), size=(hp, wp), mode="area")
p_bwd = triton_anchor_bwd_warp(q, k, yt_ds, scale, lse_col=lse_col)
```

The enrichment function receives no `ignore_pixel_mask`.

For native 1024, a stride-16 correlation stage has:

```text
q       [2,16,4096,C]
k       [2,4096,C]
yt_ds   [2,16,4096]
lse_col [2,16,4096]
```

The reverse probability for anchor token \(j\) is effectively:

\[
p_j=\frac{\sum_i \exp(s_{ij})y_i}
          {\sum_i \exp(s_{ij})}.
\]

An ignored query with \(y_i=0\) still enters the denominator.

The resulting difference is substantial in the simplest example:

```text
One valid foreground query
One equally scored ignored query

Correct masked probability   1.0
Current unmasked probability 0.5
```

`metrics.py:1724-1729` masks destination tokens during the loss evaluation. This cannot recover the missing source-token exclusion.

### Impact

- Ignored regions can change losses on valid correlation destinations.
- Ignored source locations can receive gradients through normalization.
- The optimized and dense correlation loss paths implement different objectives.
- This can affect the shared correspondence features used by memory and visibility estimation.

The current recipe uses `corr_aux_weight=0.1 → 0.03`.

### Minimal patch

Supply token-validity tensors to the correlation auxiliary kernels.

```python
valid0 = ~ignore_s16[:, :1]
validt = ~ignore_s16[:, 1:]
```

Exclude invalid keys in forward normalization and invalid queries in reverse normalization.

Recompute masked log-sum-exp where required. The existing unmasked `lse_col` cannot be reused for this purpose.

A conservative interim solution is to exclude affected directions for frames containing ignored source tokens while keeping the collective sequence identical on every rank.

---

## 2.5 P1-4 — K=1 S4 IoU loss has incorrect distributed weighting

**Confidence: High. Active on B4.**

### Evidence

- `models.py:12924-12946,24117-24120`.
- `train_vos.py:13884-13885,18504-18516,18707-18720`.
- `train_vos.py:4095-4111,4113-4132`.
- `Q4:10647-10676`.

The standalone K=1 supervision path computes a per-rank mean:

```python
vis_scale64 = vis_w_raw64.amax()
vis_w = vis_w_raw64 / vis_scale64

loss_iou = (iou_elem * vis_w).sum() / vis_w.sum()
```

The sample-weight renormalization cancels within the local mean.

DDP then averages eight different rank-local objectives.

### Counterexample

| Rank | Visible frames | Per-frame error |
|---|---:|---:|
| Rank 0 | 1 | 1.0 |
| Rank 1 | 30 | 0.0 |

With two ranks, the implementation gives a loss contribution of 0.5.

The weighted global mean is:

\[
1/31=0.03226.
\]

The high-error rank is overrepresented by **15.5×** in this example.

### Impact

The S4 quality head shares learned features with the visibility residual. B4 uses `--pred-iou-loss-weight 0.15`.

The separate `pred_occ` branch has the same normalization pattern when present.

### Minimal patch

Use raw positive finite weights, an unconditional packed FP64 denominator reduction, and the same normalization contract as the primary loss.

```python
dens = torch.stack([vis_w64.sum(), base_w64.sum()]).detach()
dist.all_reduce(dens)

loss_iou = local_iou_num / (dens[0].clamp_min(1.0) / world_size)
loss_occ = local_occ_num / (dens[1].clamp_min(1.0) / world_size)
```

Preserve zero anchors on globally inactive terms.

The preferred implementation adds these denominators to the existing Q4 auxiliary reduction pack.

---

## 2.6 P1-5 — WS2 distributed denominator floor is misplaced

**Confidence: Certain. Triggered by sparse global supervision.**

### Evidence

`ws2_losses.py:20-49,349-360,391,402,585-591,676`.

The three affected reductions use:

```python
eff_denom = (global_denom / world_size).clamp_min(1.0)
```

The primary loss and KD use the opposite order:

- `Q4:2043-2048,2356-2366`
- `self_kd.py:1246-1251`
- `pre_mem_vis.py:330-332`

### Mathematical error

For local numerators \(N_r\), global denominator \(D\), and eight ranks, DDP produces:

\[
L_{\mathrm{current}}=\frac{\sum_rN_r}{\max(D,8)}.
\]

The intended globally floored objective is:

\[
L_{\mathrm{intended}}=\frac{\sum_rN_r}{\max(D,1)}.
\]

| Global denominator | Current gradient relative to intended |
|---:|---:|
| 0 | Zero |
| 1 | **12.5%** |
| 2 | 25% |
| 4 | 50% |
| 8+ | 100% |

Temporal pair weights are fractional and can become sparse on high-motion or partially supervised clips.

The distractor denominator includes all usable frames, so that branch is generally less exposed in the current full-size run.

### Minimal patch

Replace all three occurrences with:

```python
eff_denom = global_denom.clamp_min(1.0) / float(ddp_ws)
```

If exact normalization of sub-unit fractional mass is desired, use a documented small positive floor consistently across the loss family.

---

## 2.7 P2-1 — Generic soup creation drops compatibility-critical metadata

**Confidence: Certain. Actual production soups inspected separately.**

### Evidence

- `model_soup.py:30-37` — limited compatibility fields.
- `model_soup.py:175-186` — copies only preset and model configuration.
- `model_soup.py:200-205` — exports the same state under raw and EMA keys.
- `self_kd.py:566-574,585-595` — missing RGB metadata is accepted.
- `train_vos.py:10929-10935` — legacy RGB fallback.
- `results_vos/eval_vos_streaming.py:831-850,946-956`.

### Root cause

The supported compatibility tuple contains reference geometry and several modeling flags. The outer metadata filter omits:

- `rgb_norm`
- `router_rev`
- `tf32_mode`
- `step`
- optional G3/G5 reconstruction configuration
- export provenance and selected EMA information

The CLI also creates an EMA key when the requested input selection was raw.

A later strict EMA lookup can therefore succeed on a raw-derived soup.

### Actual live checkpoint verification

I inspected the serialized metadata of both production soups through their ZIP/pickle opcode streams without deserializing model tensors.

| Field | Soup2 | Soup3 |
|---|---|---|
| Reference image size | 512 | 512 |
| `fov_norm_rope` | True | True |
| `scale_norm_dustbin` | True | True |
| `s4_occ_scale_norm` | True | True |
| `rgb_norm` | `minus1_1` | `minus1_1` |
| `router_rev` | `g5_bitexact_v2` | `g5_bitexact_v2` |
| Step | 187700 | 187700 |
| Source selection | EMA | EMA |
| Weights | ½, ½ | ⅓, ⅓, ⅓ |

Both production soup checkpoints intentionally alias the exported raw and EMA dictionary. The provenance declares EMA-derived sources.

For Soup3, the checkpoint's `checkpoint/data.pkl` metadata offsets are 270 for reference size, 6089–6118 for scale flags, 6147–6183 for RGB/router metadata and 56299–56351 for weights and selection.

**The generic CLI defect does not explain the live Soup2/Soup3 calibration anomaly.**

### Minimal patch

Validate and preserve the outer metadata explicitly.

```python
COMPAT_META = (
    "rgb_norm", "router_rev", "tf32_mode",
    "g3_qm_cfg", "g5_alf_slim_cfg",
)
```

Reject conflicting donors. Record missing legacy fields through an explicit compatibility policy. Preserve source selection in `soup_meta` and distinguish an exported inference alias from separately averaged raw and EMA states.

---

## 2.8 P2-2 — Fully ignored valid frames can regain supervision after augmentation

**Confidence: High. Conditional on fully ignored source frames.**

`vos_aug_triton.py:438-460` marks fully ignored valid slots using the value `3`, encoding `valid | all_ignore`.

The occlusion logic correctly distinguishes `v_tt == 1` at `:1833-1838`.

The finalizer at `:3061-3066` uses:

```python
vo = tl.load(valid_tmp_ptr + b * T + t) != 0
```

That treats `3` as valid.

Out-of-bounds samples return zero ignore bits at `:930-936`. Overlay and synthetic occlusion paths also clear ignore bits at `:2751-2764,2805-2810`.

A completely unknown source frame can consequently acquire valid background locations and become eligible for negative visibility supervision.

### Minimal patch

```python
v = tl.load(valid_tmp_ptr + b * T + t)
vo = v == 1
```

Alternatively, propagate a separate `all_ignore_src` flag and restore the full ignore plane after warping.

My packed-data scan found no fully ignored slot among the valid absent VOST/VIPSeg propagation slots examined in the v257 manifests. The defect remains relevant to other data, future manifests and malformed metadata.

---

## 2.9 P2-3 — Synthetic T=16 supervision is inferred from clip type instead of source indices

**Confidence: High. Dormant in live B4.**

`synthetic_t16.py:1351-1373` treats any unsupervised interior input frame as evidence that the entire sample is endpoint-only.

It subsequently applies `sup_a[:, -1]` to the synthetic final frame.

The generated source indices differ by mode:

| Synthetic mode | Final source frame, zero-based |
|---|---:|
| Gap/crossing | 4 |
| Ping-pong | 0 |
| Cut/reentry | 7 |
| Clean reverse | 0 |

See `synthetic_t16.py:425-475,533-535,598-601,1763-1793`.

The GPU recipe already stores the actual source index in `op_i32_ptr`, yet the supervision helper does not receive it.

There is a related invalid-frame risk at `:586-589`, where forced-occlusion output slots become valid regardless of source validity.

### Minimal patch

Gather source supervision according to the actual recipe, then apply endpoint restrictions separately.

```python
sup_out = valid_out & sup_a.gather(1, src_a_t)
sup_out &= output_endpoint_policy
```

Synthetic clean negatives require their own explicit validity rule.

Live B4 bypasses synthesis through `synthetic_t16.py:2401-2416` because `t16_real_mix_prob=1.0`.

---

## 2.10 P2-4 — KD agreement gate can accept severely nonfinite teacher output

**Confidence: Certain. Conditional numerical robustness defect.**

`self_kd.py:1026-1054,1061-1078`.

The teacher finite mask is used to construct both the prediction and GT inputs to the soft-IoU calculation:

```python
pix_ok_t = pix_ok & t_mask_fin
y_v = torch.where(pix_ok_t, y_bin, 0)
```

Consequences:

- Nonfinite teacher pixels covering GT foreground disappear from the IoU union.
- Absent agreement requires only one finite teacher pixel.
- An almost entirely NaN teacher mask can pass the absent occupancy gate if its remaining finite pixel is background and its occupancy prediction is low.

### Minimal patch

```python
teacher_coverage_ok = (t_mask_fin | ~pix_ok).flatten(3).all(-1)

gt_union_mask = torch.where(pix_ok, y_bin, 0.0)
occ_t_agrees_abs &= teacher_coverage_ok
vis_gate_mask &= teacher_coverage_ok
```

For a less strict policy, require a high finite-coverage fraction plus complete finite coverage of GT foreground.

Record rejection counters for nonfinite mask and visibility outputs separately.

---

## 2.11 P2-5 — KD telemetry is cadence-aliased and rank-local

**Confidence: Certain. Confirmed in B4 logs.**

### Evidence

- `train_vos.py:18236` — logging schedule.
- `self_kd.py:1081-1084` — local gate fractions.
- `train_vos.py:18742-18756` — averages local microbatch ratios.
- `train_vos.py:16034-16047,19097` — stores those ratios in the output record.

B4 begins at step 179818 and applies KD on even steps. Metrics are logged every ten steps.

Consequently, the existing sampled metrics overwhelmingly describe KD-enabled steps. The trace cannot directly show the average cost of alternating KD.

The reported acceptance fractions also average:

\[
\frac{1}{2}\left(\frac{A_0}{E_0}+\frac{A_1}{E_1}\right)
\]

on the emitting rank. They do not represent the global fraction:

\[
\frac{\sum_{r,m} A_{r,m}}{\sum_{r,m} E_{r,m}}.
\]

An empty eligible microbatch can distort the reported fraction substantially.

### Minimal patch

Accumulate raw counts throughout the logging window:

```text
teacher_calls
kd_enabled_steps
eligible_visible / accepted_visible
eligible_absent / accepted_absent
teacher_nonfinite
negative_occ_kd_upward
negative_occ_kd_downward
```

Reduce the packed counts once per logging interval and divide afterward.

Record independent teacher-forward, KD-loss, student-forward and backward event times.

This is especially important before concluding that a reported `kd_occ_gate=1.0` means every eligible absent example across eight ranks passed.

---

## 2.12 P2-6 — OKLS rejected factor refreshes incorrectly reset factor age

**Confidence: High. Conditional on numerical rejection.**

### Evidence

`../optimizers/okls.py:2463-2481,2805-2819,2871-2885,2982-2998,3914-3923`.

The guarded commit preserves previous factors when a candidate factor is nonfinite.

The host-side age update then resets every slice entry:

```python
n_rej = self._guarded_refresh_commit_(...)
self._add_refresh_rejects_(db.device, n_rej)

for idx in range(start, stop):
    db.dt_vec[idx] = 0
```

The old factor remains active, yet its age becomes zero.

The next update derives:

\[
\gamma_d=(1-\beta_2)\beta_2^{-d},
\qquad
\eta_d=\beta_2^{-d/2}.
\]

See `../optimizers/okls.py:3195-3199,3493-3497,3914-3923`.

As an illustrative example, for \(\beta_2=0.99\) and a rejected 40-step-old factor, resetting the age changes the scale relative to the correct age by approximately 18% for \(\eta\) and 33% for \(\gamma\).

### Minimal patch

Return or retain a device-side accepted-slice mask from guarded commit.

```python
age = torch.where(accepted, 0, previous_age)
```

Alternatively, schedule an immediate retry for rejected slices and retain their age until successful.

Expose `refresh_reject_count()` from `okls.py:2414-2423` in periodic telemetry.

No existing production evidence establishes that B4 has encountered such a rejection.

---

## 2.13 P2-7 — G13 Python deterministic DDP hook has a lazy initialization race

**Confidence: High. The production G14 C++ path already addresses it.**

`speedups/g13_det_muon_zclip_sm103.py:596-599,687-700,719-724`.

The overflow buffer is allocated with `torch.zeros()` inside asynchronous DDP completion callbacks.

Sibling callback streams can write their bucket norm while the initial zero-fill on another stream remains outstanding.

Additional fragility exists at `:590-606`, where accessing `uses_bucket_sq_buf` performs an overflow fold without a once-per-step latch.

The G14 implementation explicitly addresses both issues:

- `speedups/g14_det_ddp_cpp_and_okls_sm103.py:245-249` — eager initialization.
- `:256-265` — reset.
- `:269-277` — once-per-step overflow fold.

The live B4 log confirms `G14DetBF16ZClipCppHookState`.

### Minimal patch

Backport the G14 preallocation and fold latch to G13. Test a bucket rebuild that crosses the 63-bucket boundary and repeated state inspection after finalization.

---

## 2.14 P3-1 — Validation occupancy sweeps report fixed-threshold occupancy accuracy

**Confidence: Certain. Confirmed against B3 output.**

`train_vos.py:7468-7471,7490-7511,8362-8391,9087-9105`.

The gate changes J&F predictions at each sweep threshold. The occupancy confusion matrix continues using `occ_logits > 0`, corresponding to probability 0.5.

`metrics.py:815-818` computes the resulting occupancy counts.

From `results_vos/flagship_v3_p2c_b3_1024_native_sav_occ/flagship_v3_p2c_b3_1024_native_sav_occ/summary.json:906-1190`:

| Gate threshold | J&F | Reported `occ_acc` |
|---:|---:|---:|
| 0.50 | 0.761468 | 0.875060 |
| 0.60 | 0.760292 | 0.875060 |
| 0.65 | 0.758299 | 0.875060 |
| 0.70 | 0.754728 | 0.875060 |
| 0.75 | 0.748923 | 0.875060 |

The sweep remains usable for J&F selection. It is misleading for threshold-specific calibration analysis.

### Minimal patch

Pass `vg_th` into the threshold-specific occupancy accumulator. Retain the fixed-head result under `raw_occ_acc_at_0p5`.

This issue belongs to in-training validation. It does not explain the independently computed streaming benchmark anomaly.

---

# 3. Deep Forensic Note — Visibility Calibration, Packed Ignore Masks and B4 KD

## 3.1 Exact benchmark reconstruction

The matched artifacts are located under `results_vos/`:

| Alias | Directory |
|---|---|
| A6 | `streaming_flagship_12p5h/flagship_a6_1024_native_v205_w16_none_1024sq_p6c_v4/` |
| B1 | `streaming_flagship_v3/b1_v3_w16_none_1024sq_p6c_v4/` |
| Soup2 | `streaming_flagship_v3/soup_b1_b2_w16_none_1024sq_p6c_v4/` |
| Soup3 | `streaming_flagship_v3/soup3_b1_b2_b3_w16_none_1024sq_p6c_v4/` |

For every run, I compared `per_frame.jsonl:1-138190`, joining on:

```text
(dataset, video_id, object_id, frame_idx)
```

All four runs had exactly 138,190 unique matching keys. The absent GT sets matched.

The benchmark configurations and manifest hash are recorded in each `summary.json:9-45`. Raw and HMM independent results are recorded at `:79-80,248-249,420-421,589-590,761-762,847-848`.

The available directory contains B1, Soup2 and Soup3 one-pass artifacts. I found no separate B2 one-pass streaming artifact to analyze independently.

### Raw predictions and occupancy calibration

| Dataset | Run | Raw absent FP | Mean absent `occ_prob` | `p_hmm<0.22` | HMM absent FP |
|---|---|---:|---:|---:|---:|
| DAVIS | A6 | 16.67% | 0.07817 | 96.30% | 1.85% |
| | B1 | 14.81% | 0.12554 | 88.89% | 3.70% |
| | Soup2 | 7.41% | 0.11154 | 90.74% | 1.85% |
| | Soup3 | 11.11% | 0.10739 | 88.89% | 1.85% |
| LVOS | A6 | 37.98% | 0.23190 | 73.78% | 20.58% |
| | B1 | 39.52% | 0.29352 | 66.05% | 25.27% |
| | Soup2 | 36.86% | 0.27880 | 68.05% | 23.92% |
| | Soup3 | 35.60% | 0.27132 | 69.07% | 22.98% |
| SA-V | A6 | 23.21% | 0.14488 | 84.76% | 11.12% |
| | B1 | 24.70% | 0.20211 | 76.69% | 14.51% |
| | Soup2 | 22.15% | 0.18081 | 79.86% | 13.06% |
| | Soup3 | 20.85% | 0.17490 | 80.55% | 12.85% |

**Three conclusions follow directly.**

1. Visibility inflation is already strongest in B1, preceding soup averaging.
2. Soup2 and Soup3 improve the inflated calibration relative to B1.
3. Soup3 still trails A6 on HMM absent suppression despite substantially better raw segmentation on LVOS and SA-V.

DAVIS contains only 54 absent object-frames across four object tracks. Its percentages have considerably higher sampling uncertainty.

---

## 3.2 Exact decomposition of the A6 → Soup2 shift

I partitioned the absent-frame population by whether each model produced a nonempty raw prediction.

The entries below are signed contributions to the total mean visibility shift.

| Prediction transition | DAVIS | LVOS | SA-V |
|---|---:|---:|---:|
| Both empty | +0.03184 | +0.01483 | +0.01826 |
| A6 FP → Soup2 empty | −0.00188 | −0.01904 | −0.01244 |
| A6 empty → Soup2 FP | +0.00503 | +0.03838 | +0.02401 |
| Both FP | −0.00162 | +0.01273 | +0.00611 |
| **Total** | **+0.03337** | **+0.04690** | **+0.03593** |

### LVOS

Soup2 fixes 952 raw false positives and introduces 865 new ones.

The old false positives that disappear have A6 mean visibility 0.28875. The newly introduced Soup2 false positives have mean visibility **0.44992**.

On 2,004 persistent false positives, visibility rises from 0.60715 to 0.65659.

### SA-V

Soup2 fixes 688 false positives and introduces 597.

The corrected A6 errors have mean visibility 0.30449. Newly introduced Soup2 errors have mean visibility **0.45126**.

On 1,295 persistent false positives, visibility rises from 0.55580 to 0.59608.

### Interpretation

Soup2 eliminates many low-confidence erroneous masks. Its remaining and newly introduced mistakes tend to receive stronger visibility confidence.

The increase on mutually empty frames independently demonstrates a higher background confidence floor.

### Concrete matched examples

All three examples have zero raw predicted foreground area in both runs.

| Source line in both A6 and Soup2 `per_frame.jsonl` | Object and frame | A6 | Soup2 |
|---|---|---:|---:|
| `:52444` | DAVIS `india`, object 2, frame 52 | 0.044681 | 0.213377 |
| `:74906` | LVOS `SRRojucs`, object 1, frame 517 | 0.217338 | **0.622459** |
| `:116892` | SA-V `sav_017304`, object 4, frame 27 | 0.020332 | **0.562177** |

This matters because a visibility head can remain confidently positive even when its segmentation head outputs an entirely empty binary mask.

---

## 3.3 The HMM suppression failure is measurable

`results_vos/eval_vos_streaming.py:1227,1278-1312` establishes that `occ_prob` means the probability that the object is **visible**.

The HMM updates its posterior using:

\[
p_t =
\frac{\pi_t e_t}
{\pi_t e_t+(1-\pi_t)(1-e_t)},
\qquad e_t=\sigma(o_t).
\]

Equivalently:

\[
\operatorname{logit}(p_t)=
\operatorname{logit}(\pi_t)+o_t.
\]

The v4 continuous hard-empty decision at `:1314-1326` requires:

```python
empty_cont = (p_hmm < 0.22) and (p_peak < 0.88)
is_empty = (empty_jump or empty_cont) and not is_reapp
```

Additional suppression comes from the knee scaling and speckle rule at `:2364-2379`.

Therefore, the low-posterior count is a useful diagnostic proxy. It does not exactly equal the number of masks hard-zeroed.

### Raw false positives that still qualify for the low-posterior branch

| Dataset | A6 raw FP | Soup2 raw FP | A6 FP with `p_hmm<.22` | Soup2 FP with `p_hmm<.22` |
|---|---:|---:|---:|---:|
| DAVIS | 9 | 4 | 7 | 1 |
| LVOS | 2,956 | 2,869 | **1,021** | **661** |
| SA-V | 1,983 | 1,892 | **797** | **489** |

LVOS loses 360 potentially suppressible false positives while improving its raw count by 87.

SA-V loses 308 potentially suppressible false positives while improving raw count by 91.

That explains the apparent contradiction at the benchmark-output level.

### CPU-only counterfactual

Using the saved six-decimal probabilities, I reconstructed a one-step counterfactual that retains Soup2's inferred posterior prior and substitutes A6's emission:

\[
\widetilde p_t =
\sigma\left(
\operatorname{logit}(p_t^{S2})
-\operatorname{logit}(e_t^{S2})
+\operatorname{logit}(e_t^{A6})
\right).
\]

| Dataset | A6 below .22 | Soup2 below .22 | Soup2 prior + A6 emission |
|---|---:|---:|---:|
| DAVIS | 52 | 49 | 51 |
| LVOS | 5,743 | 5,297 | **5,569** |
| SA-V | 7,240 | 6,822 | **7,113** |

The instantaneous emission substitution recovers approximately 61% of the LVOS deficit and 70% of the SA-V deficit in low-posterior counts.

This is a diagnostic decomposition. A true causal rerun must update the history, reappearance evidence and subsequent priors.

### Memory-selection feedback

The frozen protocol also enables spread-v2 memory selection.

`results_vos/eval_vos_streaming.py:1044-1056,1167-1168,1968-1987` uses historical visibility probabilities to adjust which past frames enter the model.

I therefore repeated the mutually empty analysis while requiring identical recorded `mem_indices`.

| Dataset | Matching-memory empty pairs | A6 | Soup2 |
|---|---:|---:|---:|
| DAVIS | 25 | 0.04868 | 0.08688 |
| LVOS | 1,075 | 0.02862 | 0.05161 |
| SA-V | 2,459 | 0.02232 | 0.03747 |

The shift persists under this restriction. Memory selection can amplify it, but memory-index differences alone cannot explain the result.

---

## 3.4 WS2 temporal consistency — direct causation ruled out

`ws2_losses.py:63-85,181-210,230-265,331-344,395-403`.

For the live native T=16 configuration:

```text
Mask logits         [2,16,1,1024,1024]
Propagation logits  [2,15,1,1024,1024]
Adjacent pairs      [2,14]
Visibility logits   [2,15]
```

The frame weights include validity, supervision and sample weights.

The GT visibility gate requires both neighboring propagation frames to contain valid foreground:

```python
pair_vis = (
    gt_vis[:, :-1]
    & gt_vis[:, 1:]
    & valid_left
    & valid_right
    & sample_active
)
```

The stability weight is:

\[
g=\operatorname{clamp}\left(
\frac{\operatorname{IoU}_{GT}-0.50}{0.85-0.50},0,1
\right).
\]

Then:

\[
L_{\text{temp-occ}} =
\frac{\sum w_{ij}(p_i-p_j)^2}{D}.
\]

The derivative with respect to a participating visibility logit is:

\[
\frac{\partial L}{\partial o_i}
=\frac{2w_{ij}}D(p_i-p_j)p_i(1-p_i).
\]

For a truly absent GT frame, \(w_{ij}=0\).

| Adjacent GT pair | Direct temporal occupancy gradient |
|---|---|
| Visible → visible, sufficiently stable | Active |
| Visible → absent | Zero |
| Absent → visible | Zero |
| Absent → absent | Zero |
| Unsupervised endpoint/interior | Zero |
| Fully ignored frame | Zero |

Therefore, the `.03` coefficient cannot directly smooth positive visibility onto an absent GT frame through this implementation.

Indirect effects remain possible through shared parameters and the predominance of stable visible examples.

B1 and B2 enable `.03` at their respective specs `:318-319`. B3 and B4 disable it at the same locations. B3 also changes dataset weights and empty-loss settings, preventing a clean causal attribution.

### Mask temporal consistency

`ws2_losses.py:275-325,365-392` uses pooled mask probabilities, a GT motion guard, static ROI and Charbonnier penalty.

At 1024, the spatial reduction is 4×, yielding a 256² grid.

The implementation excludes invalid pair pixels and genuine GT transitions. The confirmed denominator defect in P1-5 is the main distributed correctness problem I found.

---

## 3.5 Distractor competition can improve masks without improving occupancy

`ws2_losses.py:540-585,605-675`.

The competition branch:

1. Removes ignored, invalid and nonfinite pixels.
2. Excludes GT foreground and its guard region.
3. Takes one maximum per 4×4 cell.
4. Selects the top 24 cells.
5. Computes a temperature-scaled log-mean-exp peak.

The default margins and weighting come from `train_vos.py:10399-10431`.

The visible reference is detached:

```python
z_fg_safe = torch.where(y_fg_fin, z_prop.detach(), 0)
```

For absent frames:

\[
L_{\mathrm{dist,abs}}=
1.5\operatorname{softplus}
\left(4.5\tanh(z_{\mathrm{peak}}/4.5)+1\right).
\]

There is no visibility logit input.

The Q4 distractor top-512 configuration is a separate term. B4 enables the two terms simultaneously through `train_vos.py:18628-18647` and its loss configuration.

**Expected consequence:** The segmentation head can become better at suppressing distractor pixels while the visibility head remains overconfident. This is consistent with the measured mutually empty conditional shift.

---

## 3.6 Q4 Gen20D — numerical and gradient audit

### Main-path tensor contract

| Quantity | Native T=16 per microbatch |
|---|---|
| Frames | `[2,16,3,1024,1024]`, BF16 |
| Target masks | `[2,16,1,1024,1024]`, FP32 |
| Ignore mask | `[2,16,1,1024,1024]`, bool when present |
| Distractor mask | Same spatial shape, bool |
| Propagation frames | 30 |
| Propagation pixels | 31,457,280 |
| Packed global denominators | Three FP32 values |
| Main scalar loss | FP32 |

See `train_vos.py:11523-11526`, `vos_aug_triton.py:3963-3967`, `Q4:6288,6522-6536,8848-8858,9752-9780`.

### Visibility and frontier ramp

At `Q4:1181-1223`:

\[
v_f = \mathbb{1}[\text{valid pixel count}>0]\cdot vf_f
\]

\[
y_{\rm vis}=\mathbb{1}[\text{valid foreground sum}>0.5].
\]

The causal frontier multiplier is:

\[
r_t=0.55+0.9\frac{t}{T_{\rm sub}-1}.
\]

For 15 propagation frames:

- First propagation frame: 0.55.
- Middle propagation frame: 1.00.
- Last propagation frame: 1.45.

The mean is one. The final frame receives 2.64× the first propagation frame's weight.

The mask visible, empty and occupancy reductions inherit this weighting. WS2 and KD have separate objectives and denominators.

### VFL occupancy gradient

`Q4:694-722,2130-2139,2463-2474` implements the positive target:

\[
q=0.8+0.2\operatorname{IoU}_{soft}.
\]

The positive gradient is:

\[
g_+=w_{\rm pos}q(p-q).
\]

The negative gradient with \(\gamma_{\rm neg}=0.5\) is:

\[
g_-=\alpha p^{0.5}
\left[p+0.5(1-p)\operatorname{softplus}(o)\right].
\]

For finite logits and positive weights, the negative derivative is nonnegative. Gradient descent pushes the visibility logit downward.

**There is no sign inversion in this VFL implementation.** The `.8` floor applies to positive targets. It does not apply an `.8` target to absent frames.

A6 already used VFL, the same floor, negative gamma and empty softcap.

Evidence: `results_vos/specs/flagship_cleanroom_18h_a6_1024_native_v205.json:165-175`.

### Joint-empty loss creates a real coupling mechanism

`Q4:513-556,1901-1915,2096-2105,2435-2448`.

The joint positive score is:

\[
x_j=-\log(e^{-z}+e^{-o}+e^{-z-o})+m.
\]

The loss applies softplus and the configured smooth cap.

Its occupancy derivative includes:

\[
\frac{\partial x_j}{\partial o}
=\frac{e^{-o}+e^{-z-o}}
       {e^{-z}+e^{-o}+e^{-z-o}}.
\]

All finite factors preserve the correct gradient direction.

However, as the mask logits become strongly negative, the softplus derivative approaches zero. The visibility penalty supplied by joint-empty decreases with it.

This gives a concrete mechanism through which improved mask suppression can reduce a source of negative occupancy supervision.

The denominator is all usable frames, so a reduction in the training absent-frame frequency also reduces the total empty-loss contribution.

### OHEM, masking and histogram selection

`Q4:895-975,1240-1267,1275-1293,1865-1899,2380-2385,2910-2935`.

I found the following behavior:

- Ignored logits and GT values are zeroed before the main sigmoid computation.
- Visible-only OHEM is enforced through the frame selection and gradient coefficients.
- Histogram tie mass is fractionally distributed.
- Empty top-K uses a fixed spatial K bounded by `HW`.
- The reference path uses the same fixed-K convention at `:5460-5494,5932-5962`.
- The occupancy backward output explicitly zeroes the prompt frame at `:2477-2485`.
- Lovász scatter indexes the propagation view using explicit batch/time strides at `:2980-3007`.

I found no demonstrated native B4 indexing failure in these paths.

There are two relevant edge semantics.

**Fixed-K dilution.** If only \(V<K\) pixels remain valid, the empty loss is diluted by approximately \(V/K\). This is consistent with the existing reference implementation. A valid-pixel-normalized variant deserves an ablation for heavily ignored frames.

**Boundary treatment.** `loss_kernels_q4.py:624-636,687-693` substitutes zero for ignored neighboring target values before erosion. Ignored holes inside foreground can create artificial boundary emphasis in neighboring valid pixels. An ignore-aware morphological implementation should use neutral extrema for ignored samples or suppress boundary supervision in the void halo.

Neither edge behavior establishes the observed global calibration shift.

---

## 3.7 S4 visibility scaling and pre-memory visibility

### Actual A6 and v3 configuration difference

The serialized A6 checkpoint uses reference image size 1024. The production v3 soups use reference image size 512 and enable both scale-normalization flags.

`models.py:12268-12312,12922-12936`.

At native 1024:

```text
S4 feature grid      256 × 256
S4 token count       65,536
Reference S4 tokens  16,384
Area scale           4
```

| Statistic | Unnormalized | Scale-normalized |
|---|---:|---:|
| Pooling epsilon | 1 | 4 |
| Main top-K | 64 | 256 |
| Secondary top-K | 16 | 64 |
| Peak averaging | 1 | 4 |

The S4 head consumes detached downsampled mask logits, pooled feature statistics, predicted area, foreground confidence, uncertainty and the detached base occupancy logit.

Its learned residual is added to the original occupancy head.

```python
occ_logits = occ_logits + delta_occ_s4
```

Broader top-K pooling generally lowers the raw peak statistic. The sign of the learned residual depends on the trained MLP.

It is therefore insufficient to infer the direction of calibration drift from the `scale_norm` toggle alone.

### Dustbin scaling

At `models.py:17586-17587,20129-20130`, stride-16 native-resolution normalization adds:

\[
\log(4096/1024)=\log4\approx1.3863
\]

to the applicable dustbin logit.

This changes correspondence probability allocation, which can change both downstream segmentation and visibility features.

### Pre-memory visibility

`pre_mem_vis.py:100-124` constructs normalized prompt-prototype cues.

`models.py:20769-20789,20058-20085` passes the preliminary visibility prediction into the memory bank.

The implementation:

- Uses a finite fallback to the self-confidence head.
- Pins prompt-frame confidence to one.
- Uses detached confidence for previous-frame ranking.
- Restricts the selection to earlier time indices.

The pre-memory prediction is a distinct learned signal. Its effect on final visibility operates through memory and shared features.

### Recommended diagnostic

For one frozen checkpoint, record per-frame:

```text
base_occ_logit
delta_occ_s4
final_occ_logit
pre_occ_logit
dustbin probability
S4 top-1/top-4/top-16/top-64/top-256
predicted mask area
HMM prior, posterior, peak and reappearance decision
```

First compare the base and residual contributions on the previously identified mutually empty frames.

That experiment can isolate whether the offset originates primarily in the main head, S4 residual, memory inputs or a combination.

---

## 3.8 VOST/VIPSeg `ignore_packed` pipeline

### Data path

`data.py:1845-1857,2024-2029,2059-2063`.

The native format contains:

```text
ignore_idx.bin     int32[N_clips]
ignore_masks.bin   uint8[N_ignore,T,H,ceil(W/8)]
```

An ignore index below zero means no packed ignore row.

At 1024:

```text
Packed plane       1024 × 128 bytes
Bytes per frame    131,072
Bytes per T16 row  2,097,152
```

A raw pixel with class value 255 is represented through a bit in the packed ignore plane. A packed byte equal to `0xff` indicates eight ignored pixel positions.

### Warp semantics

`vos_aug_triton.py:730-746,930-936,2296-2302,2475-2520,2654-2666`.

The mask and ignore paths use the same transformed coordinates.

Native-resolution nearest sampling performs:

```python
nx = rint(ix)
ny = rint(iy)
byte = packed[ny, nx >> 3]
bit = (byte >> (nx & 7)) & 1
```

A spatial-downsample path uses a 2×2 OR footprint.

The aspect crop derives an aspect-ratio correction from the original video dimensions, clamps the ratio to `[0.5,2.0]`, and applies an exponent between 0.5 and 1.

I found no evidence that the native packed ignore mask is accidentally bilinearly interpolated or decoded with reversed bits.

### Unknown-void metadata

At `data.py:3837-3848`, unknown source-frame indices are mapped into local clip positions.

Both standard and strided readers clear validity, presence and foreground for these slots:

- `data.py:4205-4213`
- `data.py:4231-4242`

The `VOSBatch` path relies primarily on that earlier invalidation. A separate raw unknown-void tensor is generally unavailable later.

### CPU packed-data scan

I read the existing `valid.bin`, `present.bin`, `ignore_idx.bin` and applicable packed ignore planes. I restricted the count to valid absent propagation slots.

Sources include:

- `data/manifests/train_manifest_v17_t16_native1024_v257_hd3d.json:4-23,1723,1772`
- `data/manifests/train_manifest_v17_t8_native1024_v257_hd3d.json:4-23`
- Corresponding v221 manifests used by B1/B2.

| Manifest | Dataset | Valid absent slots | With partial ignore | Fraction |
|---|---|---:|---:|---:|
| T=16 | VOST | 32 | 30 | **93.75%** |
| T=16 | VIPSeg | 5,951 | 4,561 | **76.64%** |
| T=8 | VOST | 3 | 1 | 33.33% |
| T=8 | VIPSeg | 551 | 454 | **82.40%** |

These are sampled clip-frame slots before GPU augmentation. Repeated source frames can appear in multiple clips.

Two concrete T=16 examples:

| Shard | Local clip | Slot | Ignore bits | Foreground bits |
|---|---:|---:|---:|---:|
| `v217_tierb_q/vost_t16_sh007` | 24 | 14 | 218 | 0 |
| `v217_tierb_q/vipseg_t16_sh000` | 3 | 8 | 448 | 0 |

Their metadata begins at the respective shard `meta.json:828` and `meta.json:114`, underneath `/home/catid/video_data/memmap_v17_native1024_t16/`.

Both examples declare `occlusion_supervision_valid=true`.

### The significant inconsistency

| Frame condition | Main Q4 occupancy | Pre-memory visibility | KD occupancy |
|---|---|---|---|
| Visible, no ignore | Positive | Positive | Confidence-gated |
| Visible, partial ignore | Positive | Positive | Confidence-gated |
| Absent, no ignore | Negative | Negative | Confidence-gated |
| **Absent, partial ignore** | **Negative** | **Excluded** | **Excluded** |
| Fully ignored | Excluded with guard | Excluded | Excluded |
| Explicitly invalid | Excluded | Excluded | Excluded |

Evidence:

- `Q4:1183-1193,1219-1223`
- `pre_mem_vis.py:200-215`
- `self_kd.py:980-1007,1071-1078`

The main head considers any surviving valid pixel sufficient to supervise absence.

Pre-memory visibility and KD require all pixels to be valid whenever GT foreground is absent.

This is a real policy divergence on thousands of native training slots. Whether an individual partial-ignore absence is genuinely unknown depends on the annotation semantics.

Treating every ignored pixel as invalidating the entire absence label would discard many examples explicitly marked as suitable for occlusion supervision.

### Recommended correction

Introduce a shared annotation contract:

```python
visibility_known = (
    valid_frame
    & supervised_frame
    & ~unknown_void
    & has_valid_pixel
    & (
        visible_gt
        | explicit_absence_known
        | all_pixels_valid
    )
)
```

Use it consistently for main occupancy, joint-empty, pre-memory occupancy, standalone occupancy and KD eligibility.

Maintain independently valid segmentation pixels wherever the annotation permits them.

### Dataset frequency shift

The packed GT data also reveals a substantial variation in natural absence frequency.

| T=16 domain | Valid propagation absence |
|---|---:|
| `sav_long` | 25.23% |
| `burst` | 19.30% |
| `mose` | 10.70% |
| VIPSeg | 4.37% |
| OVIS | 2.38% |
| VOST | **0.057%** |

An illustrative weighted average of domain absence rates, using the requested recipe weights, changes from:

- A6 v205: **11.84%**
- B1/B2 v221: **10.94%**
- B4 v257: **13.97%**

These are pre-augmentation estimates using requested weights. They exclude sampler-cap distortion, long-window substitution, synthetic occlusion and effective post-warp eligibility.

Across the full T=16 manifests with uniform clip-frame sampling, the corresponding measured absence rates are 11.18%, 10.05% and 9.13%.

The distinction is material because of P1-2.

### Forensic conclusion on the anomaly

The strongest supported explanation combines:

1. Reduced negative exposure in significant parts of v3's data mixture.
2. Different eligibility of partially ignored negative examples across visibility heads.
3. More effective direct mask suppression through distractor supervision.
4. Reduced joint-empty occupancy gradients when mask logits are already suppressed.
5. Changed visibility features from S4 normalization, dustbin normalization and reference geometry.
6. Visibility-sensitive memory selection and recursive HMM feedback.

The stored predictions establish the calibration shift and its decomposition. They cannot uniquely identify one training coefficient as the cause. That requires controlled ablations.

---

## 3.9 B4 Born-Again Self-KD — full integration audit

### Actual teacher

`self_kd.py:550-598,616-645,689-720,747-763`.

The live log confirms:

| Property | Actual B4 |
|---|---|
| Teacher | Soup3 |
| Source | EMA |
| Parameters | 964,641,807 |
| Stored weights | FP32 |
| RGB normalization | `minus1_1` |
| Route-bias keys | 4 |
| Maximum absolute route bias | 0.884481 |
| Teacher step | 187700 |
| Teacher FP8-SDPA | Disabled |
| Teacher mode | Evaluation |
| Teacher memory corruption | Disabled |

Evidence: B4 `stdout.log:36-37`.

A detail worth emphasizing: **FP32 teacher weights coexist with BF16 autocast.**

`self_kd.py:451-458` invokes the teacher under the same AMP context factory defined at `train_vos.py:15518-15521`.

Consequently, simply changing `teacher_dtype` to BF16 will primarily affect parameter storage and casting traffic. A 2× arithmetic speedup from that change is unlikely.

### Tensor and execution contract

`train_vos.py:18278-18297,18350-18379,18429-18475,18723-18765`.

| Property | T=16 step | Interleaved T=8 step |
|---|---:|---:|
| Per-rank microbatch | 2 | 4 |
| Input frames | `[2,16,3,1024,1024]` | `[4,8,3,1024,1024]` |
| Mask logits | `[2,16,1,1024,1024]` | `[4,8,1,1024,1024]` |
| Occupancy logits | `[2,16,1]` | `[4,8,1]` |
| Propagation frames per microbatch | 30 | 28 |
| Accumulation | 2 | 2 |
| Global clips/step | 32 | 64 |
| Global frames/step | 512 | 512 |
| Active teacher calls per rank | 2 | 2 |

Teacher inference occurs before student inference, outside the student GMoE auxiliary-loss scope.

The teacher consumes the same augmented frames and prompt. It has clean internal memory behavior, while the student may receive memory corruption.

### Actual schedule

`self_kd.py:811-845,862-878`, `train_vos.py:17872,18306-18343`.

B4 has:

```text
Fork             179817
First step       179818
Final step       187700
Remaining steps  7883
```

Define:

\[
i=\mathrm{step}-179818,\qquad r=i/7883.
\]

KD is active when \(i\) is even and the scheduled weight is positive.

| Milestone | Step |
|---|---:|
| First active KD | 179818 |
| Last full-weight active KD | 182576 |
| First cosine-decayed active KD | 182578 |
| FP8-SDPA shutdown | 183760 |
| Last positive-weight active KD | 185730 |
| Teacher eligible for retirement | 185731 |
| GMoE bias/router freeze | 186763 |
| Training end | 187700 |

There are **2,957 KD-active optimizer steps**, yielding 5,914 teacher calls per GPU.

The average effective KD coefficient across the complete remaining run is approximately **0.04126**, including skipped steps and cosine annealing.

The code does not compensate for skipped steps by multiplying the coefficient by two. During the plateau, the time-averaged coefficient is therefore 0.075.

With `schedule_basis=global`, the first resumed progress would already exceed 0.75 and disable KD. The selected `run` basis is correct for B4.

A future same-experiment restart should persist a distinct `kd_schedule_origin_step` if continuation of the original KD schedule is intended. The present implementation derives its origin from the current fork.

### DDP and zero-anchor safety

`train_vos.py:13280-13283`:

```python
will_use_no_sync = grad_accum > 1 or profile_allreduce_every > 0
eff_static_graph = args.static_graph and not will_use_no_sync ...
```

B4 has `grad_accum=2`, giving effective `static_graph=False`.

The first microbatch executes under `no_sync()`. The second performs the DDP gradient synchronization.

KD:

- Detaches teacher tensors.
- Uses FP32 logits outside AMP.
- Accumulates statistics and denominators in FP64.
- Executes one fixed three-element denominator reduction per active microbatch.
- Includes zero anchors for inactive terms.

Evidence: `self_kd.py:923-944,1222-1267`, `phase6_hygiene.py:1708-1739`.

At eight ranks, denominator normalization uses:

\[
L_r=N_r/(D_{\mathrm{global}}/8)
\]

with the configured global floor.

The DDP hook divides the accumulated FP32 gradient by eight before BF16 reduction.

This is consistent with the intended average across ranks.

One mathematical distinction remains: averaging two separately normalized global microbatch losses differs from globally normalizing all eligible frames across both microbatches. This matters most when KD acceptance varies substantially between microbatches. It is a possible objective refinement, not a DDP deadlock.

### KD mask and visibility gates

`self_kd.py:94-104,1026-1084,1092-1148,1153-1171`.

| Gate | Condition |
|---|---|
| Mask KD | GT visible |
| Teacher visibility for visible GT | ≥0.50 |
| Teacher soft-IoU ramp | 0.35 → 0.70 |
| Pixel agreement | ≥0.25 |
| ROI | GT foreground or teacher probability between 0.15 and 0.85 |
| ROI/background blend | 50/50 when both exist |
| Absent occupancy KD | Teacher visibility ≤0.35 |
| Absent teacher mask area | Strictly below 0.002 |
| Partial-ignore absent | Excluded |
| Feature KD | Disabled |

At 1024², the absent mask-area gate allows up to **2,097 positive pixels** on a fully valid frame.

Visibility KD on visible GT does not require the teacher mask to pass the IoU ramp. That is an independent head-agreement policy.

### Critical calibration risk — accepted absent KD can push visibility upward

The implemented occupancy KL has derivative:

\[
\frac{\partial L_{\rm KD}}{\partial o_s}
=T_o
\left[
\sigma(o_s/T_o)-\sigma(o_t/T_o)
\right].
\]

B4 uses:

```text
T_occ         1.5
KD weight     0.15
KD occ weight 0.5
```

Consider an absent frame with an empty teacher mask.

```text
Student visibility  0.05
Teacher visibility  0.30
```

The teacher passes the current absent gate.

The weighted KD derivative before denominator normalization is approximately:

\[
0.15(0.5)(1.5)
\left[\sigma(\operatorname{logit}(.05)/1.5)
-\sigma(\operatorname{logit}(.30)/1.5)\right]
=-0.02692.
\]

Using the configured negative VFL formula, default occupancy weight 0.5 and unit alpha, the hard-negative derivative at student probability 0.05 is approximately:

\[
+0.00831.
\]

The accepted KD term can therefore be more than three times as large in the opposite direction before differences in frame weights, normalization and joint-empty contributions.

This is a **real gradient-level mechanism** capable of raising absent-frame visibility during B4.

It does not retrospectively explain B1 or Soup2, which predate this KD run.

### Recommended B4 successor ablation

Use one-sided occupancy KD on known-negative frames:

```python
allow_abs_kd = occ_abs_pass & (
    teacher_occ_logits.detach() <= student_occ_logits.detach()
)

occ_gate = occ_vis_pass | allow_abs_kd
```

A second candidate uses a capped negative target:

```python
p_teacher_abs = p_teacher_abs.clamp_max(0.10)
```

The first is preferable for an initial ablation because it preserves useful teacher suppression without artificially forcing all accepted negatives toward one chosen probability.

Log the weighted mass of upward and downward absent KD gradients separately.

I would preserve the current B4 checkpoint as the baseline and compare subsequent candidates using the frozen protocol.

---

## 3.10 Flagship v3 scheduling and EMA/SWA/EDM2

The actual B1 fork metadata is available at:

`results_vos/flagship_v3_p2a_b1_1024_native/flagship_v3_p2a_b1_1024_native/fork_step179817/fork_meta.json:4-14,271-272,318-334`.

### P0-1 — Reference image geometry

`train_vos.py:2696-2741,12511-12533`.

The geometry resolver consumes the explicit 512 reference size and parent metadata independently of the physical 1024 training input.

The fork contains `img_size=512`, `t_len=8`, and both normalization flags enabled.

**Assessment:** Correct on the inspected production path.

### P0-2 — Pure-BF16 GMoE bias and router freeze

`train_vos.py:2744-2753,3955-3984,17901-17914,17968-17984,18980-18991`.

The explicit `.995` threshold takes priority.

The router LR is zeroed after ordinary LR scaling. The route-bias update also receives the freeze state.

B3 provides runtime confirmation:

| B3 step | Router update norm | Maximum route-bias magnitude |
|---:|---:|---:|
| 186760 | 0.000481 | 0.889489 |
| 186770 | 0.000000 | 0.889527 |
| 186780 | 0.000000 | 0.889527 |

Evidence: B3 `metrics.jsonl:695-697`.

**Assessment:** Correctly exercised in the predecessor run.

### P0-3 — EMA origin and windowing

`train_vos.py:2669-2678,16824-16874,18924-18938,19029-19035,19325-19327`.

B1 reset EMA at 170900. B4 inherits that origin.

\[
\mathrm{EMA\ span}=187700-170900=16800.
\]

B4's first local EMA step is 8918.

The expected archive and SWA timeline is:

| Event | Global step |
|---|---:|
| EDM2 58% | 180644 |
| EDM2 68% | 182324 |
| SWA 68% starts | 182325 |
| EDM2 77% | 183836 |
| SWA 80% starts | 184341 |
| EDM2 85% | 185180 |
| SWA 90% starts | 186021 |
| EDM2 92% | 186356 |
| EDM2 96% | 187028 |
| Terminal archive | 187700 |

The one-step distinction follows from using step-start progress for SWA and completed-step progress for archive capture.

`ema_clip.py:1270-1288,1600-1612,1614-1632,1646-1702` handles update cadence, producer-stream synchronization and actual snapshot step resolution.

The selected archive dates align with the four-step EMA update cadence.

**Assessment:** I found no B4 stale pre-reset EMA leakage.

### P1-3 — Augmentation cooldown retargeting

`train_vos.py:16340-16454,17265-17308,18132-18169`.

The configured cooldown is global progress 0.955 through 0.990.

B4 resumes at progress 0.958002. Its remaining augmentation multiplier is approximately 0.914225.

The initial expected probabilities are:

| Augmentation | Plateau | B4 resume |
|---|---:|---:|
| T16 occurrence augmentation | 0.22 | 0.20971 |
| Aspect crop | 0.30 | 0.27427 |
| Memory corruption | 0.25 | 0.22856 |

The `_aug_cd_was_active` latch restores plateau values when retargeting moves a run back outside cooldown.

Native T16 and mono-T16 chronology explicitly remain forward-only at `train_vos.py:16472-16479`.

**Assessment:** The principal cooldown-replay logic is sound. The mixed-batch donor defect remains independent of that logic.

### U5 — Independent FP8-SDPA cooldown

`train_vos.py:17948-17964`.

The independent branch covers the live combination:

```text
fp8_linear = false
fp8_sdpa = true
fp8_bf16_cooldown_frac = 0.021
```

B3 `stdout.log:469` confirms shutdown at step 183760.

B4 KD continues until 185730, including approximately 1,971 optimizer steps of overlap with the BF16-attention period.

The final quarter of B4 is teacher-free. The complete BF16-attention phase is longer than that final quarter.

---

## 3.11 Optimizer, DDP ZClip and refresh assessment

### OKLS

The live recipe requests:

```text
exact_cov_every       1
staggered_refresh     true
background refresh    true
max_refresh_streams   2
refresh schedule      20 → 28 → 40
```

Evidence: B4 spec `:211-231,276-277` and `stdout.log:42-43`.

The critical synchronization chain is present:

| Operation | Reference |
|---|---|
| Snapshot curvature | `../optimizers/okls.py:2951-2956` |
| Record pending target | `:2956-2963` |
| Background stream waits for source | `:3026-3028` |
| Record completion | `:3096` |
| Main stream waits before commit | `:3890-3899` |

I found no demonstrated normal-path race between the background factor computation and the consuming optimizer stream.

The rejected-refresh age bug remains a distinct conditional issue.

A defensible additional assertion would check that a pending result's recorded `target_step` matches the consuming step before commit.

### NorMuon

`../optimizers/muon.py:2907-2958,3397-3412,3441-3458,3578-3586`.

The inspected update preserves:

- FP32 momentum accumulation.
- Generalized Nesterov coefficient.
- Bias-corrected row/column second moments.
- RMS normalization followed by Frobenius-norm restoration.
- Distinct step accounting for heterogeneous fallback buckets.

`speedups/g13_det_muon_zclip_sm103.py:76-87` agrees with the fallback Nesterov math:

\[
m_t=\mu m_{t-1}+g_t,\qquad
u_t=\alpha g_t+\mu m_t.
\]

B4 uses \(\alpha=0.5\).

The G14 SYRK path checks BF16 dtype, alignment, dimensions, aliasing and indexing limits at `speedups/g14_opt_step_sm103.py:271-289,378-389`.

I found no demonstrated arithmetic error in the normal production NorMuon path.

### ZClip

The live G14 hook:

- Scales gradients by \(1/8\).
- Compresses to BF16.
- Performs a SUM collective.
- Expands to FP32.
- Accumulates deterministic squared-norm partials.

Evidence: `speedups/g14_det_ddp_cpp_and_okls_sm103.py:310-356`.

The resulting norm measures the reduced compressed gradient. It does not reconstruct an uncompressed FP32 all-reduce norm.

One important operational distinction concerns nonfinite handling.

`ema_clip.py:687-691` freezes ZClip statistics and outputs zero clip scale on a nonfinite norm. The momentum kernel at `speedups/g13_det_muon_zclip_sm103.py:76-86` still evolves previous momentum.

A zero clip coefficient therefore does **not** imply a transactional optimizer-step skip. Weight decay, state updates and EMA behavior must be considered separately.

If the intended policy is complete nonfinite-step rejection, implement one rank-consistent update predicate covering all optimizers and EMA updates. I found no evidence of a live B4 nonfinite event requiring such handling.

### G16

`speedups/g16_muon_scratch_and_edm2_disk_archive.py:99-107` zero-initializes allocations made by selected plan builders.

It should remain a plan-construction hygiene mechanism. Repeatedly zeroing scratch during steady-state steps would waste bandwidth and could interfere with intentional buffer reuse.

---

# 4. Ranked Optimization Opportunities — O1 → O10

## 4.1 Measured baseline

I compared the same 49 logged optimizer steps from 179900 through 180380 in:

- `results_vos/flagship_v3_p2d_b4_1024_selfkd_v257/flagship_v3_p2d_b4_1024_selfkd_v257/metrics.jsonl:9-57`
- `results_vos/flagship_v3_p2c_b3_1024_native_sav_occ/flagship_v3_p2c_b3_1024_native_sav_occ/metrics.jsonl:9-57`

I classified T=8 versus T=16 from recorded frame and clip throughput.

### Native T=16 median times

| Metric | B3 | B4, KD active | Difference |
|---|---:|---:|---:|
| Forward | 444.05 ms | 1,023.43 ms | **+579.38 ms** |
| Backward + all-reduce | 1,057.53 ms | 1,055.70 ms | −1.83 ms |
| Optimizer | 10.14 ms | 10.19 ms | +0.05 ms |
| Optimizer sync | 7.10 ms | 7.40 ms | +0.30 ms |
| Total | 1,518.31 ms | 2,096.65 ms | **+578.34 ms** |

The T=8 forward difference is approximately 538 ms.

The 480-step wall-clock comparison is:

| Run | Average wall time |
|---|---:|
| B3 | 1,482.0 ms/step |
| B4 | 1,765.0 ms/step |
| Difference | **283.0 ms/step** |

This agrees with alternating approximately 560–580 ms of additional work.

`train_vos.py:15923-15926,18437-18454,18767-18769` shows that the forward timer includes the teacher, student, training losses and both accumulation microbatches.

**The observed roughly 550 ms increment is the cost of the complete active optimizer-step KD path.** It contains two teacher calls and the KD computation. The implied incremental per-microbatch cost is roughly 270–290 ms.

The two runs differ in data, RNG and minor workload composition. These comparisons are measured real-run deltas, not isolated kernel benchmarks.

---

## O1 — Reduce teacher microbatch count or cadence

**Priority: Highest · Risk: Medium**

**Files:** `train_vos.py:18306-18315,18350,18448-18454,18723-18765`, `self_kd.py:811-845`.

B4 currently distills both accumulation microbatches on every active step.

One teacher call per active optimizer step halves teacher compute.

```python
selected_micro = (kd_active_step_index % grad_accum)

use_kd_micro = (
    use_self_kd_step
    and micro_step == selected_micro
)
```

Every rank must make the same selection.

If preserving expected KD strength is required, compensate for the reduced sampling frequency after accounting for accumulation scaling. Validate gradient variance separately.

| Variant | Relative teacher workload | Estimated whole-run savings |
|---|---:|---:|
| Current | 100% | — |
| One of two accumulation microbatches | 50% | 105–110 ms/step |
| `every_n=4` | 50% | 105–110 ms/step |
| `every_n=6` | 33% | 140–145 ms/step |

This is the cleanest route to **2–3× lower teacher workload** without modifying teacher geometry or model arithmetic. It changes which samples receive KD.

---

## O2 — Lower-resolution teacher, retain full-resolution student

**Priority: Very high · Risk: Medium–high**

**Files:** `self_kd.py:451-458,957-970`, `models.py:12268-12312`.

The KD loss already handles resized teacher masks using bilinear interpolation.

A teacher-only input resize can therefore be introduced in `forward_teacher()`.

| Teacher resolution | Relative spatial tokens | Relative quadratic attention work |
|---|---:|---:|
| 1024 | 1.000 | 1.000 |
| 896 | 0.766 | 0.586 |
| 768 | 0.563 | 0.316 |
| 704 | 0.473 | 0.223 |

A 768 teacher is the most reasonable first experiment.

Implementation requirements:

- Resize the same augmented RGB with antialiasing.
- Preserve tiny prompt objects through conservative resizing.
- Keep the teacher reference geometry at 512.
- Compute KD gates against the full-resolution GT.
- Record gate acceptance and visibility calibration by object area.

**Estimated impact:** 175–320 ms per active optimizer step, approximately 65–120 ms/step across the complete run.

The main accuracy risk is loss of tiny-object evidence, changing teacher reliability precisely where the gate is most sensitive.

---

## O3 — Optimize the frozen teacher's actual inference path

**Priority: Very high · Risk: Low–medium with parity tests**

**Files:**

- `train_vos.py:13065-13076,13184-13221,13851-13861`
- `self_kd.py:616-645,694-720,747-763`
- `gmoe/layers.py:427-472`

The student receives instance-specific SM103 patches. The teacher is constructed later.

Global monkey patches may apply automatically, while model-instance transformations need separate dispatch verification.

Priorities:

1. Apply compatible channels-last conversion to the teacher.
2. Verify the seven stem-instance patches and IC2 fast path on the teacher.
3. Persist frozen expert shadows and compatible low-precision weight representations.
4. Remove inference-time auxiliary work whose outputs are discarded.
5. Add teacher-specific dispatch counters and forward timings.

Keep route-bias buffers, sensitive normalization and controller state in FP32 where required.

The teacher's 964,641,807 FP32 parameter values occupy approximately 3.59 GiB. BF16 storage for the complete parameter set would save a theoretical 1.80 GiB before accounting for existing shadows and exclusions.

**Estimated impact:** 40–120 ms per active optimizer step, roughly 15–45 ms/step across B4.

I would not promise a 2× forward speedup from converting parameter storage alone. The teacher already uses BF16 autocast.

---

## O4 — Fuse Self-KD statistics, gate construction, KL and backward

**Priority: High · Risk: Medium**

**Files:** `self_kd.py:923-928,980-1039,1092-1148,1153-1171,1222-1267`.

At T=16, one full propagation tensor contains 31,457,280 elements.

| Temporary dtype | Size |
|---|---:|
| Boolean | 30 MiB |
| BF16 | 60 MiB |
| FP32 | 120 MiB |
| FP64 | 240 MiB |

The KD implementation creates numerous full-resolution temporary tensors for teacher probabilities, valid masks, intersection, union, agreement, entropy, BCE and ROI/background statistics.

### Proposed implementation

**Pass 1:** Tiled frame statistics.

- GT foreground area.
- Teacher intersection and union.
- Teacher hard foreground count.
- Validity and finite coverage.
- ROI/background candidate counts.

**Pass 2:** Fused weighted KL and saved tile statistics.

**Backward:** Recompute the sigmoid and apply:

\[
\frac{\partial L}{\partial z_s}
=T\left[\sigma(z_s/T)-\sigma(z_t/T)\right].
\]

Retain FP64 for final frame/global reductions. Avoid materializing full-resolution FP64 pixel maps.

**Estimated impact:** 8–25 ms per active optimizer step and approximately 0.8–2.5 GiB lower transient allocations, depending on allocator reuse and autograd lifetime.

A parity suite should include all-empty, all-ignored, partial-ignore, all-nonfinite, low-positive-mass and all-global-gates-zero cases.

---

## O5 — Make ACV-Q2 usable at native 1024:T16

**Priority: High · Risk: Medium–high**

**Files:** `speedups/acv_q2_sm103.py:49,535-602,802-820,933-950`.

The fast-path eligibility check caps transient FP32 score storage at 1 GiB.

For native 1024, stride 16:

\[
B T N^2 \times4
=2\times16\times4096^2\times4
=2\text{ GiB}.
\]

The backward condition can require twice that amount when feature warp is enabled.

Thus, a full native T=16 correlation workload of this shape exceeds the SM103 dense fast-path limit.

The initialization report showing `acv_q2=True` establishes that the dispatcher is installed. It does not establish that the 1024 workload passes its eligibility test.

### Proposed implementation

Chunk over batch-time rows:

```text
Forward     ≤16 frame rows per 1 GiB score budget
Backward    ≤8 frame rows when two FP32 planes are needed
```

Keep normalization complete over the key/query dimensions.

Alternatively, improve the existing flash path with tiled auxiliary validity handling from P1-3.

**Estimated impact:** 5–25 ms/step if the chunked implementation outperforms the existing fallback. This is the most hardware-dependent estimate in the ranking.

Avoid simply increasing the workspace ceiling. B4 already reported approximately 166.2 GiB peak allocation during the sampled interval.

---

## O6 — Share Q4 and WS2 validity, morphology and ranking work

**Priority: High · Risk: Medium**

**Files:**

- `Q4:950-975,1240-1267,6403-6464,6522-6536,9762-9780`
- `ws2_losses.py:230-265,275-325,540-585,605-644`
- `train_vos.py:18572-18647`

Several loss components independently reconstruct:

- Valid pixels.
- Binary foreground.
- Ignored regions.
- Foreground area.
- Distractor guard regions.
- Pooled masks.
- Per-frame supervision flags.

### Proposed changes

- Preserve bool/uint8 ignore masks through the main CUDA path.
- Produce compact per-frame metadata during Q4's first pass.
- Reuse pooled GT and validity maps in WS2.
- Skip OHEM histogram accumulation on frames known to be absent when visible-only mode is active.
- Consolidate independent auxiliary scalar all-reduces into fixed-layout packs where dependency ordering permits.

The existing main three-value denominator pack is already efficient.

**Estimated impact:** 4–15 ms/step and approximately 0.4–1.3 GiB lower temporary allocations.

Maintain the existing foreground guard, exact tie weighting, dynamic loss multipliers and globally empty behavior.

---

## O7 — Fuse IC2 cues and tune the 1024 stem/ConvNeXt paths

**Priority: Medium–high · Risk: Medium**

**Files:**

- `speedups/ic2_fused_proto_margin_sm103.py:1436-1466,1480-1490,1533-1560`
- `speedups/stem_tma_dw3x3_gn_sm103.py:128-156,1646-1719`
- `speedups/convnext_pw_mlp_resid_sm103.py:422-446,551-577,674-690`

The IC2 implementation separately materializes several probability, entropy, spatial-gradient and concatenated cue maps.

At T=16, the S4 grid contains:

\[
32 \times 256 \times 256=2,097,152
\]

values per cue channel.

A 41-channel BF16 upsampled S4 tensor alone occupies approximately 164 MiB.

### Proposed changes

- Fuse probability, entropy, spatial-gradient and cue packing.
- Fuse area reduction for `p1_s8` and `u1_s8`.
- Fuse the 41-channel expansion into its consuming projection where practical.
- Preserve the prompt override and corruption ordering.
- Benchmark stem L2 chunk size specifically at native 1024.
- Remove avoidable NCHW/NHWC conversion in the PW-MLP fast path.

The two spatial-gradient computations can differ when memory corruption is enabled. Reuse must respect that dependency.

**Estimated impact:** 3–12 ms/step, approximately 100–400 MiB fewer intermediate writes and allocations.

---

## O8 — Eliminate augmentation subbatch splits and pixelwise atomics

**Priority: Medium · Risk: Low–medium**

**Files:**

- `data.py:18080-18128`
- `vos_aug_triton.py:2493-2509,2915-2930,3963-3970`

The mixed long-window code performs index selection, multiple augmentation launches and scatter reconstruction.

The simple augmentation path also performs per-positive-pixel atomic additions into a frame counter.

### Proposed changes

- Keep the full batch resident through augmentation.
- Pass per-row chronological and occlusion flags.
- Maintain a full-batch donor permutation.
- Reduce foreground counts inside each program and issue one atomic per tile.
- Use a fused output RGB normalization path for `minus1_1` where compatible.

**Estimated impact:** 0–5 ms/step exposed wall time, with a larger reduction in augmentation-stream contention and temporary copies.

The sampled B4 `data_ms` values are approximately 0.005 ms because prefetching hides most of the data wait. The correctness improvement from P1-1 is the stronger justification.

---

## O9 — Optimize exposed optimizer synchronization and fallback behavior

**Priority: Medium · Risk: Medium**

**Files:**

- `../train.py:634-643,663-708,955-960`
- `train_vos.py:18871-18899,18924-18942`
- `../optimizers/muon.py:2944-2949,2977,3466`
- `speedups/g14_opt_step_sm103.py:271-306,378-389`
- `speedups/g14_det_ddp_cpp_and_okls_sm103.py:310-356`

The reported approximately 7.3 ms `opt_sync` is composed of packing and wait-event measurements. Some work already overlaps the MLP, attention and auxiliary optimizer streams.

It should not be treated as 7.3 ms of fully recoverable wall time.

### Proposed changes

1. Separate exposed all-gather tail from overlapped communication.
2. Count per-group direct send-buffer packing successes.
3. Keep the split-phase attention/MLP all-gathers.
4. Increase overlap across non-flush steps where dependency analysis permits.
5. Remove fallback `.item()` synchronizations in cautious/update-normalization paths.
6. Record OKLS queue completion and rejection statistics.
7. Correct the observed 1×1 convolution gradient/bucket stride mismatch.

The B4 warning at `stdout.log:44-46` reports:

```text
Gradient     [128,128,1,1], strides [128,1,1,1]
DDP bucket   [128,128,1,1], strides [128,1,128,128]
```

This individual tensor is small. The important question is how frequently similar layout copies occur across the full graph.

**Estimated impact:** 1–4 ms/step. The entire measured synchronization component is below 0.5% of the ordinary approximately 1.5-second optimizer step.

Teacher and model-forward optimization deserve priority.

---

## O10 — Reduce native-resolution final evaluation and archive overhead

**Priority: Medium · Risk: Low for caching, medium for candidate pruning**

**Files:**

- `train_vos.py:1091-1114,7200-7227,7292-7332,7451-7464,8322-8339`
- `train_vos.py:15002-15020,15109-15121,15165-15218,15241-15337`
- `metrics.py:99-165,195-263`
- `ema_clip.py:1634-1666`

B3 measured:

| Evaluation | Wall time |
|---|---:|
| Main validation | 113.40 s |
| Extra validation | 220.67 s |
| Combined | **334.07 s** |

Evidence: B3 `stdout.log:865-866`.

The implementation already uses packed sweeps, per-batch GT caching, and best-only expensive evaluation modes.

Remaining opportunities include:

- Retain GT boundary caches across checkpoint candidates.
- Cache resized validation inputs and prompts across candidate swaps when memory permits.
- Reuse native-scale scored masks for compatible gate sweeps.
- Batch archive transfers into pinned contiguous buffers.
- Avoid an extra CPU clone after independent device-to-host copies.
- Evaluate a calibrated shortlist of EDM2 synthesis candidates before full evaluation.

For this config, there are three power-EMA sigmas, three SWA windows, six EDM2 synthesis pairs and optional shadow soup candidates.

`val_img_size=1024` controls model-forward resolution. When the validation dataset's stored GT is lower resolution, the code resizes predictions back to the GT lattice. This metric remains different from native-video strict causal streaming evaluation.

**Estimated impact:**

| Change | Estimated savings per combined final evaluation |
|---|---:|
| Exact input and GT cache reuse | 8–25 s |
| Batched archive transfers and candidate swap improvements | 3–12 s |
| Validated candidate pruning | 35–100 s |

Keep the complete candidate sweep for final acceptance until a reduced selection procedure demonstrates reliable agreement.

---

# Final assessment

The primary anomaly is a measurable change in the relationship between segmentation confidence and visibility confidence.

Soup2 and Soup3 reduce many ordinary mask false positives while retaining more confident hard mistakes and a higher visibility floor on mutually empty frames. That combination removes a substantial fraction of HMM suppression opportunities.

For the next training iteration, my recommended order is:

1. **Correct the singleton cutaway and fork-budget distribution defects.**
2. **Unify annotation-driven visibility eligibility across Q4, pre-memory visibility and KD.**
3. **Correct distributed WS2 and K=1 quality-head normalization.**
4. **Compare one-sided absent KD against the current symmetric KL.**
5. **Instrument base visibility, S4 residual, memory selection and HMM emissions separately.**
6. **Reduce teacher workload using accumulation-aware sampling before pursuing smaller optimizer savings.**

A held-out calibration experiment should optimize absent suppression jointly with visible recall and reappearance recovery. A blanket negative visibility offset risks suppressing legitimate reappearances.

The strongest evidence from this audit supports fixing supervision consistency and measuring conditional calibration before changing the HMM's hard threshold.

**Verification boundary:** The benchmark reconstruction, packed-data counts, checkpoint metadata, schedule arithmetic and logged performance comparisons were completed CPU-only. GPU kernel parity, measured optimization gains and single-variable causal training ablations remain unverified. No live training state or repository files were changed.