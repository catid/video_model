# Bug & Blackwell `sm_103a` Optimization Audit — Track 1

**Scope:** Flagship v3 H4-K4, G23-B FP8-SDPA, U5 BF16 cooldown, GMoE-StabV2, HyenaND, fused norms, and the Walnut fast stack.

**Audit method:** Strictly read-only, CPU-only source inspection, existing training metrics, cached compiler PTX inspection, and isolated CPU arithmetic/control-flow tests. I made no repository changes, invoked no CUDA APIs, and did not read the excluded audit documents.

---

# 1. Executive summary

## 1.1 Findings

| Severity | Count | Assessment |
|---|---:|---|
| **P0** | **0** | No confirmed catastrophic corruption in the live H4-K4 configuration |
| **P1** | **4** | Two unsafe tensor contracts, silent causal-attention violation, stale routing metadata |
| **P2** | **7** | Gradient-reference discrepancy, auxiliary loss normalization, S15 replay/restore, patch lifecycle |
| **P3** | **2** | Dispatch observability and reference-routing reproducibility |
| **Optimizations** | **10** | Ranked below with estimated savings and implementation risks |

The most important distinction is between defects reachable through the supported APIs and defects demonstrated in the current training configuration. I found no evidence that the ongoing B300 training is producing corrupted tensors at `1024:16`.

I did find a **reproducible finite-input gradient discrepancy** in the accelerated GMoE implementation, a checkpoint-recomputation inconsistency in S15, and an unusually expensive backward validation kernel operating across every routed row.

## 1.2 Top five priorities

| Priority | Finding | Expected impact at `1024:16` |
|---:|---|---|
| 1 | Replace the per-route, 16-element-at-a-time G4 finite-gradient scan | **10–40 ms/step** estimated |
| 2 | Fuse GMoE `yg_softcap` forward and backward | **8–23 ms/step**, approximately **4 GiB** saved activation storage |
| 3 | Fuse G14 `dAu` production with dSwiGLU | **4–12 ms/step**, eliminates **48 GiB/step** of intermediate traffic |
| 4 | Address extreme expert-load skew in G14 weight gradients | **0–18 ms/step** estimated, workload dependent |
| 5 | Establish an explicit GMoE gradient-precision contract | Eliminates ambiguity around finite gradient mismatches and enables safer optimization |

For memory-constrained configurations, selective recomputation of the dense FFN activations, Hyena spatial QKV and routed FC1 outputs offers substantially more memory than attention padding or normalization workspace tuning.

## 1.3 Measured operating point

I independently parsed the existing training metrics.

For compact line references, the following aliases are used throughout.

- `V/` = `src/second_opt/vos/`
- `S/` = `src/second_opt/vos/sm103_speedups/`
- `M/` = `src/second_opt/vos/gmoe/`
- `B1/` = `results_vos/flagship_v3_p2a_b1_1024_native/flagship_v3_p2a_b1_1024_native/`
- `B4/` = `results_vos/flagship_v3_p2d_b4_1024_selfkd_v257/flagship_v3_p2d_b4_1024_selfkd_v257/`

### Existing run medians

| Configuration | Logged samples | Step | Forward | Backward + AR | Peak allocated |
|---|---:|---:|---:|---:|---:|
| B1 `1024:16`, FP8-SDPA | 978 | **1530.8 ms** | 451.3 ms | 1063.0 ms | 160.93 GiB |
| B1 `1024:8`, FP8-SDPA | 307 | 1405.2 ms | 427.3 ms | 959.9 ms | 160.93 GiB |
| B1 `1024:16`, BF16 cooldown | 273 | **1679.2 ms** | 494.2 ms | 1168.0 ms | 162.24 GiB |
| B1 `1024:8`, BF16 cooldown | 122 | 1491.5 ms | 449.7 ms | 1025.4 ms | 162.24 GiB |
| B4 `1024:16`, logged Self-KD | 62 | 2096.8 ms | 1023.4 ms | 1056.1 ms | 166.16 GiB |
| B4 `1024:8`, logged Self-KD | 14 | 1926.2 ms | 958.8 ms | 951.3 ms | 166.19 GiB |

Evidence: `B1/metrics.jsonl:1-1680`, `B1/stdout.log:80,1365,1372`, `B4/metrics.jsonl:1-76`, `B4/stdout.log:36-43,78-81`, `V/train_vos.py:15849,16022`.

These independently derived medians are close to the supplied 1522/1667 ms figures. The training-phase difference is **148.4 ms/step**, of which approximately 105 ms is in backward plus all-reduce. This is observational evidence. Other training conditions also change during cooldown.

Two important qualifications:

- The logged memory is a high-water measurement in GiB.
- Self-KD runs every second step. The ten-step logging cadence samples the teacher-active parity in the observed B4 interval. Its logged median therefore overstates the average cost across all steps. See `V/self_kd.py:807-817`.

## 1.4 Exact live tensor contracts

The run configuration confirms BF16 linears, four grouped MoE layers, 384-wide routed FFNs, 2176-wide shared FFNs, 7680-wide dense FFNs, and a 512 reference resolution.

Evidence: `B1/summary.json:9-50,100,114-121,153-155,175-181,224-257,299-310,383-387,438-439,613-632,674-695`.

### Attention geometry

With eight prefix tokens, patch size 16 and spatial stride-2 AsymKV pooling,

\[
L_Q=8+T HW,\qquad
L_{KV}=8+HW+(T-1)\lceil H/2\rceil\lceil W/2\rceil.
\]

| Shape | Grid | \(L_Q\) | \(L_{KV}\) | \(L_Q\bmod128\) | \(L_{KV}\bmod128\) |
|---|---|---:|---:|---:|---:|
| 512:8 | 32² | 8,200 | 2,824 | 8 | 8 |
| 512:16 | 32² | 16,392 | 4,872 | 8 | 8 |
| 1024:8 | 64² | 32,776 | 11,272 | 8 | 8 |
| 1024:16 | 64² | 65,544 | 19,464 | 8 | 8 |
| 1024:24 | 64² | 98,312 | 27,656 | 8 | 8 |
| 1024:32 | 64² | 131,080 | 35,848 | 8 | 8 |
| 1152:16 | 72² | 82,952 | 24,632 | 8 | 56 |

Evidence: `V/attention_3d.py:1686-1713,5759-5789,7251-7280,7839-7888`, `V/models.py:21766-21775,22471-22484`.

For `1024:16`, B=2, H=16 heads, D=128, the normal BLHD physical layout is:

| Tensor | Logical shape | Element strides | Dtype | Size |
|---|---|---|---|---:|
| Q | `[2,16,65544,128]` | `(134234112,128,2048,1)` | BF16 | 512.06 MiB |
| K, V each | `[2,16,19464,128]` | `(39862272,128,2048,1)` | BF16 | 152.06 MiB |
| Quantized Q | same | same | E4M3FN | 256.03 MiB |
| Quantized K, V each | same | same | E4M3FN | 76.03 MiB |
| O | Q shape | Q strides | BF16 | 512.06 MiB |
| Statistics | `[2,16,65544,1]` | `(1048704,65544,1,1)` | FP32 | 8.00 MiB |

Evidence: `V/attention_3d.py:2166-2184,2222-2254,4391-4419,4706-4721,7624-7629`.

### Grouped MoE geometry

An important distinction is that the H and A blocks do not always send the same number of tokens into their FFNs.

`hyena_registers_in_mlp=false` excludes prefix tokens from the 5D H-block FFN. The A-block FFN processes the concatenated sequence.

Evidence: `B1/summary.json:243-257`, `V/models.py:9623,9757-9772`, `S/hyena_a_to_h_and_seam_fusions.py:4618-4657,4715-4755,4781-4810`.

| Quantity | H4/H5 | A6/A7 |
|---|---:|---:|
| Token rows \(M\) | 131,072 | 131,088 |
| Group rows \(S=4M\) | 524,288 | 524,352 |
| Routed rows \(R=4S\) | 2,097,152 | 2,097,408 |
| Mean routed rows per expert | 8,192 | 8,193 |
| Static 128-row tile-map capacity | 16,640 | 16,642 |

The live tensor layout is:

| Tensor | Shape | Dtype | Element strides |
|---|---|---|---|
| Normalized expert input | `[S,512]` | BF16 | `(512,1)` |
| Router logits | `[M,4,64]` | FP32 | `(256,64,1)` |
| Expert IDs | `[S,4]` | INT32 | `(4,1)` |
| Gates | `[S,4]` | FP32 | `(4,1)` |
| Sorted source, slot, inverse | `[R]` | INT32 | `(1,)` |
| Inclusive expert offsets | `[256]` | INT32 | `(1,)` |
| W1 | `[256,768,512]` | BF16 compute | `(393216,512,1)` |
| W2 | `[256,512,384]` | BF16 compute | `(196608,384,1)` |
| H | `[R,768]` | BF16 | `(768,1)` |
| A, Aw | `[R,384]` | BF16 | `(384,1)` |
| O, dXs | `[R,512]` | BF16 | `(512,1)` |
| dAu | `[R,384]` | FP32 | `(384,1)` |
| dH | `[R,768]` | BF16 | `(768,1)` |

The FP32 dAu and BF16 dH buffers alias the same allocation.

Evidence: `M/layers.py:678-691,849-850,884-934,974-1004`, `S/g8_gmoe_gather_opt.py:641-660,897-952`, `S/g14_gmoe_bwd_sm103.py:386-402`.

---

# 2. Confirmed bugs

## P0 — No confirmed live catastrophic defect

I specifically checked the following suspected failures.

- Signed 32-bit overflow at the 65,544-token attention length.
- G13 TMEM accumulator reuse before all epilogue warps finish reading.
- G14 starting MMA before accumulator zero initialization completes.
- Empty expert bins causing unwritten weight-gradient tiles.
- S15 delayed-amax atomic reduction nondeterminism.
- FP8-SDPA remaining active for the frozen teacher.
- U5 inadvertently disabling GMoE or Hyena acceleration.

None was demonstrated under the stated live contract.

The detailed checks supporting these conclusions appear in Section 4.

---

## P1-1 — AsymKV pooling can read beyond a 5D input when a prefix is supplied

**Status:** Confirmed source defect. Dormant in the normal concatenated-prefix trunk.

**Locations**

- `V/attention_3d.py:7781-7799`
- `V/attention_3d.py:7847-7857,7884-7888`
- `V/attention_3d.py:5766-5789`
- `V/attention_3d.py:4190-4229`

### Trigger

A caller supplies a spatial tensor and independently supplies a nonzero prefix count.

```python
x.shape = (2, 16, 64, 64, 2048)
n_prefix_tokens = 8
```

The 5D branch flattens this to:

```text
[2, 65536, 2048]
```

The pooling implementation assumes the input contains:

```text
[2, 65544, 2048]
```

Unlike the 3D branch, the 5D branch does not validate this relationship.

### Root cause and impact

The pooling kernel uses:

```python
f_base = b * Lin64 + nc64 + t_rel * HW64
```

where `nc64 = R + HW = 4104`.

The final pooling window can therefore read through token 65,543 of a 65,536-token sample. Its load masks validate spatial coordinates and output indices, without validating the computed input row against `L_in`.

For BF16, the overrun is:

\[
8 \times 2048 \times 2 = 32768\ \text{bytes}.
\]

The first sample can consume the start of the next sample. The final sample can read past the allocation.

### Minimal patch

Reject nonzero prefixes on an exclusively spatial 5D tensor and validate the standalone pooling operator.

```python
if x.ndim == 5 and n_prefix_tokens != 0:
    raise ValueError("5D attention input cannot contain prefix tokens")
```

At `attention_3d.py:5766`, before allocation or launch:

```python
if R < 0 or L_in != R + T * H * W:
    raise ValueError("AsymKV input length does not match grid")
```

Apply the corresponding output-length validation at `:5820-5828`.

**Cost:** Negligible shape checks. No device synchronization required.

---

## P1-2 — Public FP8-SDPA interfaces insufficiently validate K/V dimensions

**Status:** Confirmed unsafe input contract. Normal model projections satisfy it.

**Locations**

- `V/attention_3d.py:2592-2608`
- `V/attention_3d.py:2177-2181`
- `V/attention_3d.py:4635-4644`
- `V/attention_3d.py:3490-3508,3527-3528`
- `V/attention_3d.py:5521-5557,7463-7465`

### Trigger

For example, a direct S15 call receives:

```text
Q = [2,65544,16,128]
K = [2,19464,16,64]
V = [2,19464,16,64]
```

The S15 implementation extracts D from Q and discards the final dimension of K:

```python
B, L_q, H, D = qc.shape
_, L_kv, H_kv, _ = kc.shape
if H != H_kv or D != 128:
    raise ValueError(...)
```

The Triton kernel then uses Q's D when calculating K/V addresses.

The unfused public FP8 path similarly checks Q's D and equality of K/V shapes, without requiring `K.shape[-1] == D`.

### Impact

With D=64 K/V, the S15 implementation may index approximately twice the available K/V storage.

The unfused implementation constructs a cuDNN descriptor with a 128-wide last dimension over a differently sized physical tensor. Depending on stride validation, this can cause plan failure, incorrect indexing, or invalid memory access.

The live model's `.view(..., self.head_dim)` at `:7624-7626` protects the normal route.

### Minimal patch

Add a shared validator before entering either custom operator.

```python
if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
    raise ValueError("Expected rank-four Q, K, V")

if q.device != k.device or q.device != v.device:
    raise ValueError("Q, K, V must share a device")

if k.shape != v.shape or q.shape[-1] != 128 or k.shape[-1] != 128:
    raise ValueError("FP8 SDPA requires matching D=128")
```

Additionally verify matching batch and head dimensions using the appropriate BLHD or BHLD convention, plus `v0.shape == v.shape` when present.

**Cost:** Negligible.

---

## P1-3 — Asymmetric attention silently discards `is_causal=True`

**Status:** Confirmed semantic violation. The current bidirectional training setup does not request causal SDPA.

**Locations**

- `V/attention_3d.py:7631-7637`
- `V/attention_3d.py:7749-7756`
- `V/attention_3d.py:7816-7824`
- `V/attention_3d.py:7839-7857`
- `V/models.py:9566-9589`

### Root cause

The effective causal flag is calculated as:

```python
eff_causal = causal_flag and attn_mask is None and (L == L_kv)
```

AsymKV eligibility does not exclude causal requests.

At the live 1024:16 geometry,

```text
L     = 65544
L_kv  = 19464
```

Consequently, a requested causal attention operation becomes an unmasked operation. It can even pass the S15 noncausal eligibility check.

### Impact

Earlier queries may attend to future frames.

This matters for future causal training, cached streaming attention, and external KV users. The existing strict streaming evaluation limits future information through window construction, so this finding alone does not establish leakage in the reported streaming metrics.

### Minimal patch

Disable asymmetric pooling for causal requests unless an explicit temporal mask is provided.

```python
causal = self.is_causal if is_causal is None else bool(is_causal)

use_asym = use_asym and not (causal and attn_mask is None)
```

Protect already-projected and external-KV paths independently.

```python
if causal and attn_mask is None and L != L_kv:
    raise ValueError("Unequal-length causal attention requires a mask")
```

For an optimized causal AsymKV implementation, derive visibility from the source frame represented by each pooled token.

**Impact:** Prevents silent temporal leakage. Zero cost to the current noncausal training path.

---

## P1-4 — Native expert operations accept stale presorted routing metadata

**Status:** Confirmed. The accelerated G8 route has stronger validation.

**Locations**

- `M/expert_ops.py:456-491`
- `M/expert_ops.py:715-721,741-749`
- `M/expert_ops.py:1030-1049`
- `M/layers.py:923-934`
- `S/g8_gmoe_gather_opt.py:959-1047,1178-1185`

### Root cause

The native expert implementation accepts route metadata after checking tensor types, devices and lengths. It does not establish that:

- The metadata corresponds to the current `idx`.
- Expert offsets are monotonic and bounded.
- Sorted source and slot values form the expected permutation.
- Inverse indices refer to the correct active positions.
- The expert buckets agree with the current expert IDs.

### Reproduction by construction

Two calls can have identical `[524352,4]` route shapes with different expert selections.

Passing the first call's `route` into the second call causes the second input to be gathered using the previous permutation and projected using the previous expert buckets.

The new gates can then be combined with the wrong expert outputs without a shape error.

### Impact

Potential silent inference corruption or incorrect training gradients when externally supplied metadata is stale.

The ordinary `VideoGroupedMoE.forward` builds matching metadata immediately, so I found no evidence that the live teacher is affected.

### Minimal patch

Factor the verified internal one-shot route protocol from G8 into a shared GMoE helper.

```python
has_route, src, slot, inv, offs = verified_route(
    route, idx_orig, s, k, e, x.device
)
```

For untrusted metadata, rebuild from the current `idx` using `_route_meta_full`. Preserve the internal one-shot fast path to avoid host synchronization.

**Cost:** Zero incremental device synchronization for internally generated routes. External invalid routes pay one routing reconstruction.

---

## P2-1 — GMoE `dgate` and weight gradients differ from the literal BF16 PyTorch reference

**Status:** Confirmed numerical discrepancy on finite inputs. **Live path.**

**Locations**

- `M/reference.py:18-22,25-42`
- `S/g8_gmoe_gather_opt.py:103-144,185-206,224-235`
- `S/g14_gmoe_bwd_sm103.py:386-402,442-459`
- `S/g14_gmoe_wgrad_gather_v2_sm103.py:154-169,615-650`
- `S/gmoe_bf16_align128_bwd_dw.py:314-337`

This is the most important numerical finding.

### Forward and backward equations

The fast forward computes a BF16 expert output:

\[
O_e=\operatorname{BF16}(A_eW_2^\top).
\]

The literal gate gradient implied by the reference's rounded forward output is:

\[
d g_e^{ref}=\langle dY,O_e\rangle.
\]

The accelerated implementation computes:

\[
d g_e^{fast}=\langle dY W_2,A_e\rangle,
\]

with FP32 accumulation for dAu and BF16 activation values.

The expressions are algebraically equivalent in real arithmetic. BF16 rounding breaks that equivalence.

### CPU-verified counterexample

Embed the following values into two channels of a 384-wide routed activation:

```text
A  = [1, 1]
W2 = [[1, 1/256],
      [1, 0]]
dY = [1, -1]
```

Rounding the expert output to BF16 gives:

```text
O = [1, 1]
```

Therefore:

```text
Reference dgate = 0
Fast dgate      = 0.00390625
```

I verified the BF16 rounding using CPU integer bit manipulation.

The G4 refinement does not correct this case because it exits immediately for active routes with finite dY.

### Weight-gradient discrepancy

The fast implementation forms:

\[
A_w=\operatorname{BF16}(A\cdot g),
\quad
dW_2=dY^\top A_w.
\]

A conventional BF16 autograd implementation instead rounds the gate-scaled upstream gradient before the matrix multiplication.

For an exactly representable activation `1.0078125`, gate `0.75` and unit upstream derivative, the two unrounded product contributions are:

```text
Fast contribution       0.757812500
Alternative contribution 0.755859375
```

The difference can survive accumulation over many rows.

### Recommendation and minimal correction

The existing G14 path is deliberately designed to match the G8 arithmetic. Its agreement with G8 is compatible with the discrepancy above.

Define the intended numerical reference explicitly.

If literal forward-output gate-gradient parity is required, save or recompute the actual rounded FC2 result and calculate:

```python
dgate_r = sum_fp32(dout[src] * o_bf16)
```

For full BF16-autograd parity, form the gate-scaled BF16 upstream derivative before W2 backward and dW2.

Retaining O costs about **2 GiB per routed layer**, or approximately **8 GiB** across four live layers. Recomputing it trades that storage for additional FC2 work.

**Recommendation:** Preserve the existing arithmetic during performance optimization until an accuracy A/B establishes a reason to change it. Add independent gate-gradient and FP32-master-gradient tests.

---

## P2-2 — The fused auxiliary load-balancing loss is four times the reference

**Status:** Confirmed. Dormant because `gmoe_aux_coef=0.0`.

**Locations**

- `M/fused_router_sort.py:405-410,1039-1043,1623-1626,1681-1692`
- `M/routing.py:100-107`
- `M/layers.py:898-916,944-950`
- `B1/summary.json:230-231`

### Root cause

The fused implementation uses:

```python
counts.to(pmean.dtype) / float(t)
```

The reference uses:

```python
counts / counts.sum(dim=-1, keepdim=True)
```

With four selected experts for every group row,

\[
\sum_i c_{gi}=4T.
\]

Therefore:

\[
L_{\rm fused}=4L_{\rm reference}.
\]

The same factor applies to its differentiable probability-mean contribution.

### Minimal patch

```python
def _aux(counts, pmean, t, coef, n):
    if coef <= 0.0 or t == 0:
        return pmean.new_zeros(())

    total = counts.sum(dim=-1, keepdim=True).clamp_min(1)
    freq = counts.to(pmean.dtype) / total.to(pmean.dtype)
    return coef * float(n) * (freq * pmean).sum()
```

Update the documentation at `M/fused_router_sort.py:1632-1636`.

**Impact:** Restores reference scale for auxiliary-load experiments. Current z-loss-only training is unaffected.

---

## P2-3 — Cold S15 checkpoint recomputation can use different quantization scales

**Status:** Confirmed control-flow inconsistency. Dormant with current `grad_checkpoint=false`.

**Locations**

- `V/attention_3d.py:3081-3085,3285-3302`
- `V/attention_3d.py:4677-4695,4706-4747,4776-4778`
- `V/attention_3d.py:5390-5397,5430-5445`
- `V/models.py:8105-8131,8186-8206`
- `V/nvfp4_mlp.py:455-470`

### Trigger

Enable non-reentrant activation checkpointing and execute an attention block with a newly initialized or reset S15 ring.

### First forward

```text
qkv_seeded           = False
use_delayed_fast     = False
seed_ring_from_exact = True
```

The original forward quantizes using an exact current amax, initializes the ring and sets the seeded mask.

### Recomputed forward

```text
qkv_seeded           = True
recomp               = True
rotate_ring          = False
use_delayed_fast     = True
```

The recomputation now uses the delayed quantization branch.

Default headrooms are `(1.25, 1.25, 1.35, 2.50)` for Q, K, V and dO.

For an amax of one, Q's exact scale is `1/448`. The delayed scale is `1.25/448`. The resulting FP8 values need not represent the same dequantized numbers.

The existing checkpoint helper saves NVFP4 ring state. It does not include the S15 ring or its seeded mask.

### Minimal patch

Use the existing checkpoint replay infrastructure to record:

```python
(
    s15_was_seeded,
    effective_qkv_scales,
    effective_ring_snapshot,
)
```

During recomputation:

```python
use_delayed_fast = replay.was_seeded
rotate_ring = False
update_next = False
seed_ring_from_exact = False
```

Restore the effective QKV scales for the original invocation, while preserving the live ring after recomputation.

A simpler safe interim choice is exact S15 scaling for both passes of checkpointed attention.

**Impact:** Fixes forward/backward replay inconsistency after initialization, resolution changes and ring resets. Especially relevant if checkpointing is introduced to recover VRAM.

---

## P2-4 — S15 fork restoration can report success after restoring zero modules

**Status:** Confirmed. Relevant to fork and resume workflows.

**Locations**

- `V/attention_3d.py:5664-5699,5702-5753`
- `V/train_vos.py:3114-3134,16883,16928,17840`
- `V/attention_3d.py:4991-5006`

### Root cause

The exported state contains:

```text
version
ds_delayed_scale
modules[name].amax_ring
modules[name].seeded_mask
modules[name].ds_ring
```

Restoration ignores the schema version and saved delayed-dS mode. Module-name misses and shape mismatches are skipped.

The training wrapper then does:

```python
fn(m_unwrapped, state)
return True
```

It discards the number of modules restored.

Consequently, `s15=True` in the fork log can mean zero, one, or all four attention modules were restored.

A malformed dS tensor can also leave an existing dS ring unchanged.

### Impact

A resumed run can silently use fresh histories, stale dS state or a different delayed-dS policy. This compromises exact continuation and potentially changes early resumed gradients.

The B1 transition explicitly resets four rings at `B1/stdout.log:45`, which mitigates this issue for that resolution transition.

### Minimal patch

Validate schema and mode before mutating state, then check the actual restored count.

```python
if state.get("version") != 1:
    raise ValueError("Unsupported S15 state schema")

if state["ds_delayed_scale"] != _S15_DS_DELAYED_SCALE:
    raise ValueError("S15 delayed-dS policy mismatch")
```

In the training wrapper:

```python
restored = int(fn(m_unwrapped, state))
expected = len(state.get("modules", {}))

if restored != expected or restored == 0:
    warnings.warn(f"S15 restored {restored}/{expected} modules")
    return False

return True
```

For an exact-resume mode, validate the expected destination modules as well and reject partial restoration atomically.

**Cost:** Startup only.

---

## P2-5 — Fast-stack uninstall is not exception-safe and can release another handle's features

**Status:** CPU-reproduced using the actual registry functions with mocked patch operations.

**Locations**

- `S/g13_walnut_fast_stack_v1.py:976-997`
- `S/g13_walnut_fast_stack_v1.py:1063-1093,1096-1115`
- `S/g13_walnut_fast_stack_v1.py:1182-1192,1268-1271`
- `S/g13_walnut_fast_stack_v1.py:674-679`

### Root cause

`_release()` decrements or removes the reference and deletes its options before `_reconcile()` completes.

`WalnutFastStackHandle.uninstall()` clears `self.held` only after the complete loop succeeds.

### CPU reproduction

Two handles share G14 backward. Only handle A owns G14 optimizer acceleration.

```text
Initial refs:
    g14_opt_step = 1
    g14_gmoe_bwd = 2
```

Uninstall A:

1. G14 backward goes from two references to one.
2. G14 optimizer goes from one reference to zero.
3. Its unpatch function raises.
4. A still contains both feature names in `held`.

Retrying A's uninstall produces:

```text
g14_opt_step = 0
g14_gmoe_bwd = 0
```

Handle B still believes it owns G14 backward.

The CPU test reproduced this exact registry state.

### Minimal patch

Remove each feature from `held` immediately after successful release.

```python
def uninstall(self):
    with _LOCK:
        while self.held:
            name = self.held[-1]
            _release(self.model, name, self.optimizer, self.config)
            self.held.pop()
```

Make `_release` transactional around reconciliation, restoring reference counts, options and external/failed markers on failure, followed by reconciliation to the previous desired state.

Also protect `_g14a_patch`:

```python
refs = m.install_g14_det_ddp_cpp_and_okls()
try:
    if optimizer is not None:
        m.zero_init_okls_staging_buffers(optimizer)
except BaseException:
    m.uninstall_g14_det_ddp_cpp_and_okls()
    raise
```

The latter matters because installation increments the underlying reference count before optional staging initialization. See `S/g14_det_ddp_cpp_and_okls_sm103.py:759-775,855-858`.

**Impact:** Prevents cross-handle acceleration loss and inconsistent process state after teardown or installation exceptions. No steady-state training overhead.

---

## P2-6 — Buried G8 RMSNorm and GN wrappers remain active after the last uninstall

**Status:** Confirmed for wrapper stacking with a later foreign wrapper.

**Locations**

- `S/g8_rmsnorm_sm103.py:470-517,531-563`
- `S/g8_gn_sm103.py:1054-1085,1092-1124,1163-1208`
- `S/g11_kernel_opt_sm103.py:603-612`

### Root cause

Both implementations retain their original-function references when another wrapper sits above them.

Their hot wrappers, however, do not test whether their reference count is zero before selecting accelerated kernels.

For example, after a later wrapper captures an RMSNorm function, the final G8 uninstall preserves `_ORIG`. The captured G8 function still dispatches to `g8_rmsnorm_fwd_raw` for a valid `[131088,2048]` BF16 tensor.

GN behaves similarly through `_UpLauncher` and `_UpP2Launcher`.

G11 already implements a suitable pass-through state for this situation.

### Minimal patch

At each RMSNorm drop-in:

```python
if _REF[0] == 0:
    return _ORIG["fwd"](x, weight, eps)
```

Use the corresponding original entry for the other three paths.

At the beginning of the G8 GN launcher closures:

```python
if _STATE["refs"] == 0:
    return self.orig[grid](*args, **kw)
```

Retain the original function while buried.

**Impact:** Restores accurate uninstall semantics for embedding, repeated benchmark runs and mixed wrapper ownership.

The normal B1 double acquisition of GN and RMSNorm appears balanced. The issue requires a buried wrapper or an equivalent captured reference.

---

## P2-7 — Training teardown leaves process-wide acceleration installed

**Status:** Confirmed lifecycle asymmetry. Relevant when training/evaluation jobs reuse Python processes.

**Locations**

- `V/train_vos.py:13065-13076,20397-20448`
- `S/__init__.py:76-119,122-172`
- `S/hyena_tc_fft64_shortconv_sm103.py:531-579`

### Root cause

The training setup installs the loss-correlation and trunk packs before the latest stack.

The final cleanup explicitly releases the stack, G16, G8 RMSNorm/GN, G8 trunk and G5. It does not symmetrically release both earlier packs.

For example, the Toeplitz installation replaces a module-global callable and stores active dispatcher closures. Its lifetime is independent of the student model.

### Impact

A subsequent model or benchmark in the same interpreter may execute global optimizations even if its configuration disables them.

The directly model-bound G1, G4 and G8 methods have a different ownership lifetime and should also be explicitly released when models are retained.

### Minimal patch

Track ownership of individual pack installations and reverse owned installations during `finally`.

```python
# After releasing dependent fast-stack features.
if trunk_pack_owned:
    _safe_cleanup(
        "trunk_pack",
        lambda: unpatch_sm103_trunk_pack(raw_model),
    )

if loss_corr_pack_owned:
    _safe_cleanup(
        "loss_corr_pack",
        lambda: unpatch_sm103_loss_corr_pack(raw_model),
    )
```

The ownership checks are important because an idempotent pack installer can encounter an existing externally installed wrapper.

**Impact:** Reliable same-process benchmarking and training restart behavior. No per-step cost.

---

## P3-1 — FP8-SDPA installation telemetry does not establish kernel execution

**Locations**

- `V/train_vos.py:12961-12994,16144`
- `V/attention_3d.py:3020-3046,7439-7476`
- `S/g11_sdpa_bprop_sm103.py:103-129,217`
- `B1/stdout.log:24`

The enable function returns the number of attention modules configured. The training wrapper discards it and assigns:

```python
_fp8_sdpa_enabled_n = 1
```

The resulting `applied_hooks=1` means that an enable call completed. It provides no per-layer execution evidence.

Similarly, the G11 plan wrapper may leave the default cuDNN plan active after an unsuccessful knob selection.

**Fix:** Preserve the actual count and maintain host-side dispatch counters keyed by layer, `(B,Lq,Lkv,D)`, phase, dtype and fallback reason. Report G11's selected plan workspace and knob result alongside those counters.

This can be implemented without device synchronization.

---

## P3-2 — CPU reference top-k ties can select different experts

**Locations**

- `M/routing.py:35-39,75-84`
- `M/topk_select.py:34-40,43-53`
- `M/fused_router_sort.py:400-413`

The fused route deliberately selects the lowest expert ID on a tie. The CPU reference uses `torch.topk`, which does not guarantee the same tie ordering.

A uniform `[M,4,64]` tensor can therefore select different expert sets in CPU and accelerated reference tests.

**Fix:**

```python
return torch.argsort(
    sel, dim=-1, descending=True, stable=True
)[..., :k].to(torch.int32)
```

Apply consistent NaN handling as well.

**Impact:** Better reproducibility for independent reference tests, zero-logit initialization and bias-only routing checks.

---

# 3. Ranked optimization opportunities

## Estimation methodology

The following numbers are **engineering estimates**, not new B300 benchmarks.

I used the exact allocated tensor sizes, number of full-tensor passes, GA=2, four H and four A blocks, actual routing geometry, cached compiler output and the existing run timings. For large streaming operations, I used a sensitivity range of approximately 3–6 TB/s effective bandwidth. Compute-bound and load-skew estimates have wider uncertainty.

Savings overlap. Summing all optimistic upper bounds would substantially overstate the opportunity.

Positive numbers denote estimated time or memory saved. Negative time savings denote a deliberate recomputation cost.

| Rank | Optimization | Estimated ms/step saved | Peak memory opportunity | Risk |
|---|---|---:|---:|---|
| **O1** | Vectorize G4 finite-gradient validation | **10–40** | Approximately neutral | Low |
| **O2** | Fuse `yg_softcap` forward/backward | **8–23** | **~4 GiB** | Medium |
| **O3** | Fuse G14 dAu and dSwiGLU | **4–12** | Mostly traffic savings | Medium-high |
| **O4** | Skew-aware G14 weight gradients | **0–18** | Small additional scratch | Medium-high |
| **O5** | Fuse attention V RMSNorm and value-residual preparation | **3–9** | **1.2–1.8 GiB** | Medium |
| **O6** | Dense ReLU² and shared SwiGLU activation optimization | **2–8** | **7.5–9.6 GiB** with rematerialization | Medium |
| **O7** | Compact route metadata and simplify FC2/combine | **2–7** | 0.1–2 GiB depending on design | Medium |
| **O8** | Dedicated frozen-teacher expert forward | **5–20 on KD steps** | 2–5 GiB transient | Medium |
| **O9** | Selective Hyena and routed FC1 recomputation | **−12 to −45** | **6–18 GiB** | Low-medium |
| **O10** | Native 1152² Hyena and streaming path | 0 on ordinary 1024 training | **Several GiB at 1152 eval** | High |

## O1 — Remove the per-route scalar finite-gradient scan

**Highest-priority performance investigation.**

**Locations**

- `S/g14_gmoe_bwd_sm103.py:442-445`
- `S/gmoe_bf16_align128_bwd_dw.py:314-337,644-659`

The accelerated backward unconditionally invokes:

```python
refine_zero_gate_dgate_(
    ...,
    check_active_nonfinite=True,
)
```

The BF16 launch uses:

```text
Grid     = R
BLOCK_D  = 16
BLOCK_F  = 128
Warps    = 4
```

Every active routed row scans `Dout=512` in 32 iterations.

### Exact workload

At the H4-K4 operating point:

\[
R_{\rm step} =
2(2\cdot2097152+2\cdot2097408)
=16,778,240.
\]

Therefore, the normal finite path executes approximately:

- **16.78 million CTAs per optimizer step**.
- **536.9 million 16-element scan iterations**.
- **17.18 GB** of logical BF16 dY reads.
- Four redundant examinations of every source derivative vector.

This is eight kernel launches with millions of CTAs, rather than millions of independent host launches.

The cached PTX confirms the narrow scan loop, 16-element increment and reduction.

` .cache/triton_r0/ZV3WAW2URSZGQGP4OIHT2BVRFEMZRHDEK6U4HHS7JI6VLNN4PX6A/_g4_zero_gate_exact_dgate_kernel.ptx:94-137`

### Proposed implementation

**Stage A:** Compute one finite flag per source row.

```text
Grid        = ceil(S / 8)
CTA         = 4 warps
Rows/CTA    = 8
Columns     = 512
Access      = 16-byte BF16 vector loads
Output      = uint8[S]
```

Each source vector is examined once.

**Stage B:** Process route flags in batches.

```text
bad_route = (gate_r == 0) or bad_src[src[r]]
```

Use a 128- or 256-route program on the common path. Invoke the expensive exact projection only for exceptional rows.

A device-side compact exception queue or persistent fallback kernel can preserve capture compatibility without `.item()` synchronization.

The strongest implementation would generate the source finite flag in the kernel producing the routed-output derivative.

### Expected impact

- **10–40 ms/step** screening estimate.
- Approximately 75% reduction in logical finite-validation reads.
- More than an order-of-magnitude reduction in normal-path program count.
- Less than 1 MiB additional source flags per layer.

**Safety requirement:** Preserve the existing zero-gate nonfinite isolation and active `0 × Inf` semantics. Simply disabling the check changes the numerical contract.

---

## O2 — Fuse GMoE-StabV2 output softcap

**Locations**

- `M/layers.py:974-986`
- `M/layers.py:1003-1004`
- `B1/summary.json:250-255`

The current implementation performs:

```python
yg_g_f = _atleast_fp32(yg_g)
yg = yg_g * torch.rsqrt(
    1.0 + yg_g_f.pow(2).mean(dim=-1, keepdim=True) * inv_c2
).to(yg.dtype)
```

It operates on `[524288,512]` or `[524352,512]`.

A full FP32 copy of either tensor occupies approximately **1 GiB**. The square, reduction, scaling and backward expressions generate further memory traffic.

The explicit FP32 input to `pow(2)` also provides a straightforward saved-activation target.

### Proposed kernel

One program processes one 512-wide group row or a small batch of rows.

\[
m=\frac{1}{512}\sum_i x_i^2,\qquad
s=(1+m/144)^{-1/2},\qquad y_i=x_i s.
\]

Save the BF16 input and one FP32 inverse scale per group row.

The mathematical backward is:

\[
d x_i=s\,d y_i -
\frac{s^3x_i}{512\cdot144}\sum_j d y_jx_j.
\]

Implement the original BF16 cast boundaries explicitly, including the gradient through the rounded scale. The formula alone does not guarantee bitwise agreement with eager autograd.

Recommended initial layout:

```text
BLOCK_D     = 512
Rows/CTA    = 2–4
Warps       = 4
Load/store  = vectorized BF16
Reduction   = FP32, fixed order
```

The next step is to incorporate this normalization into G8 combine so that the unscaled expert output does not need another full read.

### Expected impact

- **8–23 ms/step**.
- Approximately **4 GiB lower saved activation storage** across the four GMoE layers.
- Additional reduction in transient FP32 buffers.

This is a strong candidate because it improves both throughput and memory without changing model capacity.

---

## O3 — Fuse G14 dAu generation with dSwiGLU

**Locations**

- `S/g14_gmoe_bwd_sm103.py:185-219,305,386-402`
- `S/g8_gmoe_gather_opt.py:103-144,153-183,239-241`

The current path computes FP32 dAu into the memory later used by BF16 dH.

```text
dAu [R,384] FP32   ~3 GiB
dH  [R,768] BF16   ~3 GiB
Aw  [R,384] BF16   ~1.5 GiB
dgp [R,6] FP32     ~48 MiB
```

The alias is already a good memory optimization.

The remaining opportunity is that dAu is written to global memory and immediately read by the dSwiGLU kernel.

Across eight GMoE backward invocations:

\[
2\times3\ {\rm GiB}\times8\approx48\ {\rm GiB/step}.
\]

### Proposed kernel design

Extend the G14 warp-specialized epilogue to:

1. Load a 128-column FP32 accumulator segment from TMEM.
2. Load the matching BF16 H-gate and H-up columns.
3. Compute the existing G8 sigmoid, dH, Aw and 64-column dgate partials.
4. Store dH and Aw directly.
5. Retain a fixed-order final dgate reduction.

With F=384, the epilogue processes three 128-column segments. Avoid simultaneously materializing all 384 FP32 values in registers.

### Blackwell constraint

The representative cached G14 dAu variant uses **217,356 bytes of shared memory and 16 warps**:

`.cache/triton_r0/W23N6QSWNBEFBMD55NI725W2FJ4SX3SJLE5FHR6OWTACQH46V23A/_g14_dau32_kernel.json:1`

The existing epilogue is already resource-intensive.

Keep activation loads in register fragments, reuse layout-conversion scratch, and compare `EPN=16/32`. A large additional SMEM tile is unlikely to fit comfortably.

### Expected impact

- **4–12 ms/step**.
- Approximately **48 GiB/step** eliminated intermediate traffic.
- Minimal peak-memory reduction because dAu already aliases dH.

Do not move the TMEM-free signal ahead of the final accumulator reads.

---

## O4 — Improve G14 weight-gradient scheduling under extreme routing skew

**Locations**

- `S/g14_gmoe_wgrad_gather_v2_sm103.py:92-113,228-247,373-375,402-405,419-423,470-490`
- `M/layers.py:1267-1278`
- `B1/metrics.jsonl:1-1285`

The observed median `gmoe_maxvio` during the FP8 phase is approximately **14.999**.

The metric is:

\[
\frac{\max(c)-\operatorname{mean}(c)}
{\operatorname{mean}(c)}.
\]

With 64 experts and top-4 selection, the theoretical maximum is 15.

That means at least one measured group is frequently close to selecting a particular expert for every token.

| Metric | Balanced | Observed worst-group equivalent |
|---|---:|---:|
| Rows per expert per rank/microbatch, assuming similar local skew | 8,192 | Up to approximately 131,072 |
| 64-row MMA chunks | 128 | Approximately 2,048 |

The maximum is measured from packed global counts. It does not prove every rank has identical skew.

### Existing scheduling

The G14 configuration is:

```text
BK=64, NSUB=12, KS=4, NM=auto
```

The four largest experts receive single 128-column direct blocks. Other experts use three direct blocks per CTA.

I independently enumerated the grid logic.

| Gradient | CTAs | Distinct 128×128 output tiles |
|---|---:|---:|
| dW2 `[256,512,384]` | 1,056 | 3,072 |
| dW1 `[256,768,512]` | 2,112 | 6,144 |

All output tiles were covered exactly once.

The existing scheduling splits output columns. It leaves the expert's row-reduction dimension serial within each CTA.

### Proposed design

First try a bit-preserving version.

- Replace the fixed top-four special schedule with count-sensitive selection among `NM=1,2,3`.
- Prioritize CTAs using estimated MMA count and memory traffic.
- Give additional heavily loaded experts the single-direct-block schedule.
- Skip unnecessary operand loading for exactly empty experts while explicitly storing positive FP32 zeros.

Second, evaluate deterministic split-K only for the largest experts.

```text
condition      rows_e >= 32768 or 65536
splits         2 or 4
accumulation   FP32 partial output matrices
reduction      fixed-order separate kernel
```

Four experts with four splits need roughly 36 MiB of combined W1/W2 partial storage before reuse.

Split-K changes the accumulation order, so deterministic execution alone does not guarantee existing bitwise parity.

### Expected impact

- **0–18 ms/step**.
- Small additional scratch for the split-K variant.
- High dependence on actual per-rank routing histograms.

The telemetry warrants investigation before changing route bias or model behavior.

---

## O5 — Fuse attention V RMSNorm into QKV preparation

**Locations**

- `V/attention_3d.py:6827-6832,7624-7629`
- `V/attention_3d.py:3527-3557`
- `V/attention_3d.py:4711-4718,5430-5445`
- `S/hyena_a_to_h_and_seam_fusions.py:4563,4809-4810`

V normalization remains a separate eager FP32 calculation:

```python
vf = v.float()
rstd = torch.rsqrt(vf.square().mean(dim=-1, keepdim=True) + eps)
return (vf * rstd).to(orig_dtype)
```

At 1024:16:

```text
V             [2,19464,16,128]
BF16 V        152.06 MiB
FP32 V        304.13 MiB
Number heads  622,848 rows
```

The four attention blocks can therefore retain approximately 1.19 GiB of FP32 V storage alone.

L2 also requests K and V outputs for value-residual reuse. The G1 trunk consumes `kv[1]` to set `v0`. Storing K solely to satisfy this tuple API creates avoidable work.

### Proposed design

Inside the existing S15 K/V tile branch:

```text
load raw V
compute FP32 RMS over 128 channels
round normalized V to BF16
apply existing value residual in FP32
quantize V to E4M3FN
```

Store one FP32 V inverse RMS statistic per head. Preserve the BF16 normalized value as required by the value-residual contract.

Backward can apply:

\[
dV=r\left(dY-\widehat{V}\,
\operatorname{mean}(dY\widehat{V})\right).
\]

Add an internal `return_v_only` configuration for L2, while preserving the public `return_kv` API.

### Expected impact

- **3–9 ms/step**.
- Approximately **1.2–1.8 GiB** activation-memory opportunity.
- Additional benefit to BF16 cooldown and teacher inference if the same fusion is implemented in the BF16 preparation kernel.

---

## O6 — Optimize BF16 dense ReLU² and shared GMoE SwiGLU activation storage

**Locations**

- `V/models.py:7694-7707,7728-7735,9110-9134`
- `src/second_opt/model.py:382-398,886-916,1529-1536`
- `M/layers.py:312-318,325-368`
- `M/expert_ops.py:1116-1126,1163-1168`
- `S/g13_kernel_opt_sm103.py:853-876`
- `S/g5_elem_memcpy_fusions.py:368-388`

The installed G13 dense kernel acceleration targets NVFP4. The live dense FFN uses BF16 linears and ReLU².

The shared GMoE path already has a native fused SwiGLU activation. The G5 log's `swiglu=False` is therefore not sufficient evidence of an unfused activation.

### Dense activation storage

For a representative H block:

\[
131072\times7680\times2=1.875\ {\rm GiB}.
\]

Across four dense layers, preactivation H occupies approximately **7.5 GiB**. ReLU² produces an equally large activation used by the second linear.

For the four shared GMoE paths, the `[M,2176]` activation contributes another approximately **2.125 GiB**.

### Proposed design

Implement a BF16-specific fused FFN autograd operation.

- Preserve the BF16 rounding of FC1 output.
- Apply ReLU² or SwiGLU in the FC1 epilogue.
- Save the preactivation needed for activation backward.
- Rematerialize the postactivation for FC2 weight-gradient computation.
- Fuse the activation derivative into the FC2 input-gradient epilogue.

A lower-complexity memory-first version can rematerialize only the postactivation with existing Triton kernels.

Avoid reconstructing the ReLU² derivative from `sqrt(output)` if exact BF16 agreement is required.

### Expected impact

- **2–8 ms/step** potential from eliminating activation round trips, subject to GEMM efficiency.
- **7.5–9.6 GiB** saved forward activation storage with postactivation rematerialization.
- The memory-first version may cost several milliseconds if implemented without the epilogue fusion.

---

## O7 — Compact routing metadata and reduce FC2/combine overhead

**Locations**

- `M/fused_router_sort.py:156-245,398-435,1039-1047,1683-1695`
- `M/layers.py:887-909,923-934`
- `S/g8_gmoe_gather_opt.py:185-206,209-235,306-320,647-659`
- `S/g14_gmoe_bwd_sm103.py:429-434,451-457`

### Opportunity A — Avoid redundant probability statistics

Training always requests router statistics because route-bias updates require counts.

The fused implementation consequently produces probability means even though the live auxiliary coefficient is zero.

Separate:

```text
need_counts
need_probability_mean
need_lse
need_sort
```

For Flagship v3 training:

```text
counts             yes
probability mean   no when aux_coef=0
LSE                yes
sorted metadata    yes
```

For frozen inference without returning auxiliary losses, skip LSE and training statistics.

### Opportunity B — Reuse the permutation

The counting sort already builds a permutation. G14 backward reconstructs another long permutation from `src` and `slot` using multiple casts, clamps, multiplication, addition and gathering.

At the current R, an INT64 permutation alone occupies approximately 16 MiB per layer.

A single Triton operation can produce `gate_r` directly using validated INT32 routing metadata. The inverse scatter can similarly combine validation and conversion into one kernel.

### Opportunity C — Specialize FC2 for 512×384

The live G8 kernel uses:

```text
BM=128, BN=128, BK=32
12 K iterations
4 output-column tiles
```

Compare a persistent warp-specialized implementation with `BK=64`, six K iterations and staged TMA weights.

The current forward output `[R,512]` occupies approximately 2 GiB. A complete FC2/combine fusion requires care because expert-order output production and source-order reduction have different memory-access patterns.

An intermediate improvement is to write directly in source-slot order and reduce four contiguous slots using fixed-order FP32 accumulation.

Avoid replacing this with unordered FP32 atomic accumulation.

### Expected impact

- **2–7 ms/step**.
- Modest metadata memory savings.
- Up to approximately 2 GiB transient memory per layer if the FC2 intermediate is ultimately removed.

---

## O8 — Dedicated forward-only expert and trunk execution for Self-KD

**Locations**

- `V/self_kd.py:426-451,610-630,747-776,807-817`
- `V/train_vos.py:18443-18475`
- `M/layers.py:536-574`
- `M/expert_ops.py:662-672,741-749`
- `S/g13_gmoe_fc1_gluon_sm103.py:315-326,522-531`
- `B4/stdout.log:36-43,78-81`

The frozen teacher correctly disables FP8-SDPA and refreshes BF16 expert weight shadows.

It is a separately constructed model. The student's instance-patched G8 expert forward does not automatically transfer to it.

For this 512/384 expert shape, the generic Gluon FC2-resident path is excluded by the `<=256` dimension guard.

The native fallback materializes:

| Teacher expert intermediate | Approximate size |
|---|---:|
| Gathered X `[R,512]` | 2 GiB |
| H `[R,768]` | 3 GiB |
| A `[R,384]` | 1.5 GiB |
| O `[R,512]` | 2 GiB |

These four tensors can coexist within the native expert operation.

### Proposed design

Create a forward-only G13 expert entry point.

- Use gathered FC1, reusing the existing 128-row tile map.
- Suppress H stores entirely.
- Return A directly from the FC1 epilogue.
- Execute FC2 using the optimized 512×384 kernel.
- Skip auxiliary routing outputs that are not externally requested.
- Continue reusing refreshed BF16 weight shadows.

The current `supported()` guard explicitly rejects `save_h=False`, so a dedicated specialization is required.

Keep the teacher on BF16 attention for the existing Self-KD experiment. Using FP8 for the teacher would change the target distribution.

### Expected impact

- **5–20 ms per teacher-active step** as an initial estimate.
- Approximately **2.5–10 ms averaged over every-two-step KD cadence**.
- **2–5 GiB lower transient teacher memory** within an expert invocation.

The B4 forward median is substantially higher than B1's, but most of this represents a complete additional teacher forward. It should not all be counted as recoverable overhead.

---

## O9 — Recover 6–18 GiB with selective recomputation

### O9-A — Hyena spatial QKV

**Locations**

- `S/hyena_a_to_h_and_seam_fusions.py:1344-1359,1444-1446,1469-1472`
- `S/hyena_a_to_h_and_seam_fusions.py:2019-2045,5218-5248`
- `B1/stdout.log:28`

The live G1 seam saves three spatial-convolution outputs per H block.

```text
Each tensor = [2,16,64,64,2048] BF16
Each tensor = 512 MiB
Per H layer = 1.5 GiB
Four layers = 6 GiB
```

The implementation already supports recomputation through:

```python
set_hyena_seam1_save_qkv_spatial(model, False)
```

The saved and recompute paths converge at the backward implementation.

**Estimated impact:** Approximately **6 GiB less activation storage**, with **5–18 ms/step** additional computation.

This is the lowest-complexity memory lever in the audited trunk.

### O9-B — Routed H rematerialization

**Locations**

- `S/g8_gmoe_gather_opt.py:652-660,897-914`
- `S/g13_gmoe_fc1_gluon_sm103.py:197-223,522-531`
- `S/g14_gmoe_bwd_sm103.py:386-402`

Each routed H occupies approximately 3 GiB.

Across four layers, this represents **12 GiB** of saved activation storage.

A dedicated backward-entry FC1 replay kernel could reconstruct H from saved X, W1, the stable source permutation and the original tile map.

A full replay across all four layers and two microbatches adds approximately:

\[
2 \times 16,778,240 \times 768 \times 512
=13.19\ {\rm TFLOP/step}.
\]

This excludes gathering and output traffic.

**Estimated impact:** Up to **12 GiB** lower forward activation storage, with approximately **10–30 ms/step** additional cost.

Start with selective rematerialization of one or two routed layers.

### Combined recommendation

I would use these in the following order when memory becomes limiting.

1. Fused softcap and V normalization.
2. Dense FFN postactivation rematerialization.
3. Existing G1 spatial-QKV recomputation.
4. Selective routed H rematerialization.

At the current approximately 162 GiB allocation on 275 GiB devices, pure recomputation is a secondary priority unless the released memory enables a more efficient batch or temporal configuration.

---

## O10 — Optimize the 1152² Hyena fallback and true streaming workload

**Locations**

- `S/hyena_nvsubq_sm103.py:381-387,420-457`
- `V/hyena_nd.py:9293-9314,10366-10400`
- `V/hyena_nd.py:12013-12071,12083-12114`
- `results_vos/eval_vos_streaming.py:1894-1912,1948`
- `results_vos/streaming_flagship_v3/soup3_b1_b2_b3_w16_hellinger_hflip_ms1152_1024sq_p6c_v4/summary.json:24-48`

### The 1152² performance cliff

At 1024²:

```text
Grid                 64×64
Spatial filter       127×127
Owned FFT tile       128×128
```

At 1152²:

```text
Grid                 72×72
Spatial filter       143×143
Owned FFT required   256×256
Owned FFT supported  <=128×128
```

The Wave-10 Toeplitz selector also rejects `H>64` or `W>64`.

The implementation therefore takes the FP32 cuFFT fallback under the normal enabled configuration.

For a single 16-frame evaluation window, B=1:

```text
Input                [1,2048,16,72,72]
Complex spectrum     [1,2048,16,144,73]
```

The fallback allocates:

| Buffer | Estimated size |
|---|---:|
| Complex FP32 input spectrum | 2.566 GiB |
| Complex FP32 output spectrum | 2.566 GiB |
| FP32 inverse transform output | 2.531 GiB |
| Combined | **7.664 GiB** |

This excludes input casts, filters and cuFFT workspace.

### Proposed design

1. Extend the cached filter representation to include the 144×73 complex spectrum for the 72×72 case.
2. Implement a tiled separable 144-point FFT using mixed-radix decomposition.
3. Fuse frequency multiplication into the transform pipeline.
4. Fuse the final spatial crop, shortcut and BF16 conversion.
5. Benchmark a BW-oriented Toeplitz extension for H/W up to 72 before committing to a new FFT implementation.

A naive expansion to 256² would waste substantial work. A 144² transform uses only 31.6% of the 256² area.

### True T=1 streaming

There is also an important workload distinction.

The strict streaming loop evaluates:

```text
[prompt frame, selected historical frames, new frame]
```

At `window_size=16`, one incoming frame can cause a 16-frame model forward.

The streaming results explicitly record `strict_causal_n1`, `window_size=16` and a 1152 multiscale branch.

A genuine single-frame invocation has:

```text
1024²  Q=K=4104
1152²  Q=K=5192
```

For such a call, the large-route native grouped-MM threshold at 1024² is still met:

\[
R/E=4104\times16/256=256.5.
\]

This is directly on the dispatch threshold in `M/expert_ops.py:662-672`. A single-frame-specific grouped expert schedule deserves separate tuning.

### Expected impact

- **No ordinary 1024:16 training improvement** from the 1152-only work.
- Several GiB of transient evaluation memory reduction.
- Approximately **5–25 ms per 1152 W16 forward** as a preliminary engineering target.
- True-T=1 tuning should be evaluated in microseconds per kernel and end-to-end milliseconds per frame.

Exact recurrent reuse across historical frames would require a stronger architectural change because the current Hyena temporal mode and attention are bidirectional within the selected window.

---

# 4. Silent-fallback and contract verification matrix

## 4.1 End-to-end dispatch matrix

**Eligible** means that the inspected source guards accept the stated tensor geometry under the supplied software and hardware assumptions. Runtime execution of every individual kernel was not measured in this audit.

| Workload | Q / KV | S15 FP8-SDPA | Hyena spatial | GMoE | Important qualification |
|---|---|---|---|---|---|
| **512:8 train** | 8200 / 2824 | Eligible with `allow_asym_t8` | G11 Toeplitz eligible through owned dispatch | G13/G8/G14 eligible | KV=2824 is injected by enable logic |
| **512:16 train** | 16392 / 4872 | Eligible | G11 Toeplitz eligible | G13/G8/G14 eligible | Native base allowlists include both lengths |
| **1024:8 train** | 32776 / 11272 | Eligible | Owned FFT128 eligible | G13/G8/G14 eligible | Interleaved training actually concatenates to B=4 |
| **1024:16 train** | 65544 / 19464 | Eligible | Owned FFT128 eligible | G13/G8/G14 eligible | G11 Toeplitz shape guard rejects 64² |
| **1024:24 train** | 98312 / 27656 | Eligible | Owned FFT128 eligible | Visible fast kernels support geometry | H indexing exceeds signed INT32 element range |
| **1024:32 train** | 131080 / 35848 | Eligible | Owned FFT128 eligible | Visible fast kernels support geometry | Additional native grouped-MM validation warranted |
| **1024:16 U5** | 65544 / 19464 | Disabled | Unchanged | Unchanged | PyTorch BF16 SDPA backend selection remains dynamic |
| **1024 W16 eval** | 65544 / 19464 | Disabled by eval | Cached owned FFT128 eligible | Native grouped-MM on unpatched model | No training-only G8 instance override by default |
| **1152 W16 eval** | 82952 / 24632 | Disabled | FP32 cuFFT fallback | Native grouped-MM | Significant Hyena memory/performance cliff |
| **1024 true T=1 eval** | 4104 / 4104 | Disabled | Cached FFT128 eligible | Native grouped-MM threshold just met | No AsymKV pooling |
| **1152 true T=1 eval** | 5192 / 5192 | Disabled | FP32 cuFFT fallback | Native grouped-MM | No AsymKV pooling |
| **Frozen teacher** | Matches student input | Explicitly disabled | Eval-cache path | Native BF16 shadows + grouped-MM | Shares applicable process-global wrappers only |

### Evidence

- FP8 eligibility: `V/attention_3d.py:1686-1713,2941-2989,2993-3046,7439-7476`.
- Hyena dispatch: `S/hyena_nvsubq_sm103.py:381-457`, `S/g11_kernel_opt_sm103.py:332-360,603-626`.
- GMoE dispatch: `M/layers.py:536-574`, `S/g8_gmoe_gather_opt.py:1195-1236`, `S/g14_gmoe_bwd_sm103.py:405-445`.
- U5: `V/train_vos.py:16264-16283,17116-17125,17948-17964`.
- Teacher: `V/self_kd.py:747-776`.
- Streaming: `results_vos/eval_vos_streaming.py:839-900,1607-1637,1894-1912`.

### Important 1024:8 correction

The interleave operation uses:

```python
t8_interleave_mult = cur_target_t // clip_t
```

and concatenates that number of batches.

At the 16-frame stage, a T8 interleave therefore runs B=4 when the T16 microbatch is two.

Evidence: `V/train_vos.py:18278-18298,18353-18362`, `B1/summary.json:438-439,640`.

Its A-block routed count is:

\[
4\times32776\times16=2,097,664.
\]

This is slightly larger than the T16 A-block route count.

The attention allowlist does not depend on B, so this does not invalidate the FP8 shape guard.

---

## 4.2 S15 and G23-B verification

### Static lengths

The four requested 1024² training lengths and their pooled KV lengths are present.

`V/attention_3d.py:1694-1697,1710-1713`.

The 512:8 pooled KV length is intentionally handled separately:

```python
STATIC_FP8_SDPA_ASYM_KV_LS | ({2824} if eff_allow_t8 else set())
```

`V/attention_3d.py:3011-3016`.

I verified membership using CPU AST extraction of the actual source constants.

There is no missing 1024:8 or 1024:16 allowlist entry.

### Delayed-amax rings

The primary ring is `[4,6] INT32`:

```text
Sites     Q, K, V, dO
Slots     hist0, hist1, hist2, hist3, current_max, next_amax
```

The dS history is a separate six-element INT32 ring.

Evidence: `V/attention_3d.py:3081-3102,3113-3121,3259-3282,4991-5006`.

The positive FP32 maxima are bitcast to INT32 and reduced using `atomic_max`. For finite, nonnegative values, this preserves numerical ordering and avoids floating-point summation-order nondeterminism.

The implementation filters invalid values and uses headroom.

`V/attention_3d.py:3438-3456,3517-3525,3545-3557`.

The dS estimator is:

\[
a_{dS}=\max\left(
a_{dO}a_V\cdot\text{sm\_scale}\cdot0.25,\;
1.25\max(a_{dS,\mathrm{history}})
\right).
\]

`V/attention_3d.py:3749-3771,4982-4995,5086-5089`.

**Residual numerical risk:** T8 and T16 interleaving shares attention-module histories. The stage-transition reset does not create a separate ring per interleaved geometry. A scale-distribution shift could cause clipping or reduced precision.

I found no saturation telemetry establishing the magnitude. Add sampled BF16-to-FP8 saturation counters before considering shape-specific histories.

### AsymKV RoPE and FoV scaling

The spatial reference is 32².

`V/models.py:21745-21749,8924-8926`, `B1/summary.json:10-24,386-387`.

The implementation correctly calculates average-pool cell centers before FoV mapping.

For the 64² grid:

\[
x_j=(2j+0.5)\frac{31}{63}.
\]

At 72²:

\[
x_j=(2j+0.5)\frac{31}{71}.
\]

The first frame retains the full-resolution spatial coordinates. Prefix tokens receive identity rotation.

Evidence: `V/attention_3d.py:6536-6559,7038-7079,3406-3411,3477-3479`.

The temporal RoPE component is disabled by the live `2d_spatial` configuration.

**Conclusion:** No confirmed FoV scaling error for the even 32², 64² and 72² grids.

### Backward padding and `%128`

At 1024:16:

```text
Q length     65544
KV length    19464
Q tiles      ceil(65544/32) = 2049
KV tiles     ceil(19464/32) = 609
Head groups  4
B × groups   8
```

The backward reduction uses:

```text
Q partial rows     1024
K partial rows      512
V-lambda rows       128
```

`V/attention_3d.py:5128-5143`.

The Triton prep kernels mask their final tiles and calculate sequence addresses in INT64.

The cuDNN descriptors use exact physical lengths and strides. They are not manually padded to multiples of 128.

Padding both lengths to the next multiple of 128 yields:

```text
Q padded     65664
KV padded    19584
```

This adds approximately **0.801%** attention score elements.

I would not implement KV zero-padding without an exact valid-length mask. Zero K and zero V still change the softmax denominator.

A safe experiment would first test Q-only padding with cropped outputs and zero padded dO, while excluding padded rows from any auxiliary statistics. The current source and run timings do not establish this as a profitable optimization.

### G11 workspace

`S/g11_sdpa_bprop_sm103.py:30-37,64-99,103-129` selects engine global index 5 and attempts `STAGES=2`.

The alternate plan is accepted when its workspace is no larger than the original.

The existing source comments cite an earlier B=8, Q=16392, KV=4872 workspace reduction from 1033 MiB to 16 MiB. That is useful historical evidence, but it does not establish the 1024:16 plan workspace.

The current native implementation allocates workspace through the caching allocator and retains a 16-byte amax sink.

`V/attention_3d.py:1778-1790`.

The G11 installer also retires cached backward plans until process exit, avoiding immediate descriptor destruction during reconfiguration.

`S/g11_sdpa_bprop_sm103.py:166-214`.

**Conclusion:** G11 installation is confirmed by the logs. Actual `STAGES=2` selection at 1024:16 remains unverified.

---

## 4.3 Integer indexing, TMA and synchronization verification

### INT32 boundary analysis

The most important storage boundary is the routed activation rather than Q length alone.

| Shape, B=2 | Routed rows \(R\) | \(R\times768\) elements | Signed INT32 element indexing |
|---|---:|---:|---|
| 512:8 | 262,400 | 201,523,200 | Fits |
| 512:16 | 524,544 | 402,849,792 | Fits |
| 1024:8 | 1,048,832 | 805,502,976 | Fits |
| 1024:16 | 2,097,408 | 1,610,809,344 | Fits |
| 1024:24 | 3,145,984 | 2,416,115,712 | **Exceeds** |
| 1024:32 | 4,194,560 | 3,221,422,080 | **Exceeds** |
| 1152:16 | 2,654,464 | 2,038,628,352 | Fits narrowly |

At 1024:16, the BF16 byte offset of H already exceeds signed INT32. This is safe only if addressing is widened before byte scaling.

The reviewed fast kernels explicitly widen their critical addresses:

- G13 FC1 stores: `S/g13_gmoe_fc1_gluon_sm103.py:201-205`.
- G8 FC2 stores: `S/g8_gmoe_gather_opt.py:203-206`.
- G8 dSwiGLU input rows: `S/g8_gmoe_gather_opt.py:161-175`.
- G14 gathered operands: `S/g14_gmoe_wgrad_gather_v2_sm103.py:154-168`.
- G14 weight-gradient stores: `S/g14_gmoe_wgrad_gather_v2_sm103.py:277-290`.
- S15 Q/K addresses: `V/attention_3d.py:3417-3422,3448-3452,4023-4032`.
- Router sorting: `M/fused_router_sort.py:156-245`.

The attention graph's virtual score tensor is larger still. At 1024:16:

\[
16\times65544\times19464=20,411,974,656
\]

elements per batch.

Those virtual strides use `ctypes.c_int64`, and the score tensor is virtual in the fused backend graph.

`V/attention_3d.py:1984-2003,2222-2235`.

**Conclusion:** No confirmed live INT32 overflow in the inspected implementation. Native library kernels beyond these source-level wrappers remain dependent on their runtime implementation.

### TMA alignment

The critical BF16 row strides are:

```text
X                512 elements = 1024 bytes
W1 row           512 elements = 1024 bytes
W2 row           384 elements = 768 bytes
H row            768 elements = 1536 bytes
A row            384 elements = 768 bytes
```

All are multiples of 16 and 128 bytes.

The G14 eligibility check for dW2 uses `h[:, :384]` as a shape probe. This is a noncontiguous view with stride `(768,1)`.

It still satisfies `_tma2d_ok`, which requires last-dimension unit stride and aligned row stride.

`S/g14_gmoe_bwd_sm103.py:435-437`, `S/g14_gmoe_wgrad_gather_v2_sm103.py:494-496,512-546`.

There is no hidden fallback caused solely by that probe.

### Empty experts

G14 uses a full-chunk count followed by an unconditional masked tail.

Even when an expert has zero rows:

- TMEM accumulators are initialized to zero.
- Both operands receive zero-filled tail rows.
- The output tile is stored once.

Evidence: `S/g14_gmoe_wgrad_gather_v2_sm103.py:158-169,201-213,230-245,269-290`.

The static tile map also initializes padding entries to `-1` and starts to zero.

`M/triton_grouped.py:40-78`.

The CPU tile enumeration found no missing or duplicate dW output tile.

### Cached `sm_103a` compiler evidence

The existing Triton cache provided useful evidence about synchronization and resource pressure.

| Kernel variant | Shared memory | Warps | Relevant PTX |
|---|---:|---:|---|
| G13 gathered FC1 | 222,484 B | 20 | `RBKJ…FLVA`, lines 792–795 |
| G14 dAu | 217,356 B | 16 | `W23N…V23A`, lines 758–761 |
| G14 wgrad, NM=3 | 209,280 B | 12 | `WNBB…XCRA`, lines 500–505 |

Exact locations:

- `.cache/triton_r0/RBKJOSCSN6LIE5IASC7VWR3RUPZL7XGG6F3MXMV4OAKRXM7JFLVA/_g13_gmoe_fc1_kernel.ptx:6,781-795`
- `.cache/triton_r0/W23N6QSWNBEFBMD55NI725W2FJ4SX3SJLE5FHR6OWTACQH46V23A/_g14_dau32_kernel.ptx:6,752-761`
- `.cache/triton_r0/WNBBSWJFEUD5P4PIXYCCXB3ETVS4KBURZJIOP4NW6XXFF7ONXCRA/_g14_wgrad_kernel.ptx:6,500-505`

The corresponding `.json:1` files provide target and shared-memory metadata.

The representative G13 epilogue emits:

```ptx
tcgen05.wait::ld.sync.aligned;
bar.sync 0, 512;
@%p386 mbarrier.arrive.shared::cta.b64 _, [%r881];
```

The representative G14 weight-gradient epilogue emits:

```ptx
tcgen05.wait::st.sync.aligned;
bar.sync 0, 128;
```

before signaling initialization completion.

These instructions resolve the apparent source-level synchronization concerns around:

- `S/g13_gmoe_fc1_gluon_sm103.py:208-214`
- `S/g14_gmoe_wgrad_gather_v2_sm103.py:269-272`

The cached variants establish compiler behavior for those compiled configurations. They do not establish that a particular variant was dispatched in every production iteration.

---

## 4.4 GMoE-StabV2 routing and numerical verification

### Router forward and backward

The active per-group normalization is eligible despite `norm_affine=false`. The inner norm retains its weight tensor and freezes its gradient.

`M/layers.py:686-688`, `S/g12_kernel_opt_sm103.py:253-281,314-359`.

G12 uses:

```text
G = 4
D = 512
GC = 2048
scale_g = sqrt(4) = 2
```

It rounds the normalized activation to BF16 before applying the BF16 affine weight.

The router receives the scaled activation. The expert input is subsequently scaled by `1/2`.

`S/g12_kernel_opt_sm103.py:64-80,328-337`, `M/layers.py:974-976`.

The main fused router GEMM uses `tf32x3` forward and TF32 backward:

`M/fused_router_sort.py:267-272,291-300,331-336`.

This is an explicit precision asymmetry. It is a reasonable separate accuracy A/B candidate if router sensitivity becomes a concern.

### Selection and normalization

With the 3.5 logit softcap, finite sigmoid probabilities lie approximately within:

\[
[0.02931,0.97069].
\]

The selected denominator is consequently at least approximately 0.117 under the normal four-route configuration.

The difference between the fused `1e-20` normalization floor and reference `1e-9` does not affect this bounded operating point.

The fused backward correctly computes the selected-score normalization correction:

\[
\frac{\partial L}{\partial p_i}
=
\frac{d g_i-\sum_j d g_jg_j}{\sum_jp_j}.
\]

`M/fused_router_sort.py:400-430,506-526`.

Selection uses bias-added scores, while returned gates use unbiased sigmoid values. I found no erroneous differentiation through the discrete selection bias.

### Route bias, bmax and freeze

The observed FP8-phase statistics are:

| Statistic | Median |
|---|---:|
| `gmoe_maxvio` | 14.999 |
| `gmoe_dead_pct` | 28.81% |
| `gmoe_bmax` | 0.883 |

The recorded maximum bmax is approximately 0.9, consistent with the configured clip.

The proportional update is:

\[
b_i\leftarrow
\operatorname{clip}_{[-0.9,0.9]}
\left[
b_i+0.18\,s_{\rm LR}
\left(\frac1{64}-\frac{c_i}{\sum_j c_j}\right)
\right].
\]

The G14 replacement uses `tl.div_rn` and disables floating-point fusion for the bias update.

`M/routing.py:164-183`, `S/g14_opt_step_sm103.py:405-420,557-573`.

The count path correctly:

1. Clears packed counts at step start.
2. Accumulates once per microbatch.
3. Reduces a packed INT64 count and failure flag.
4. Waits for all-reduce completion.
5. Suppresses globally invalid updates.
6. Applies the freeze decision.

`V/train_vos.py:18345-18350,18487-18495,18855-18866,18974-18991`.

U5 and bias freezing occur at different points.

| Event | Step |
|---|---:|
| FP8-SDPA → BF16 | 183,760 |
| Explicit 0.995 bias freeze threshold | 186,763 |
| Final step | 187,700 |

The freeze calculation uses `(step-1)/total_steps`.

`V/train_vos.py:17878,17948-17984`, `B1/summary.json:372-384`.

The measured bmax becomes exactly `0.8782909512519836` in the logged interval beginning at step 186770.

`B1/metrics.jsonl:1586-1680`.

**Conclusion:** The late freeze works as configured. High bmax and extreme load skew justify further optimization and training diagnostics, but they do not establish a broken update.

### Z-loss

The centered z-loss is active:

\[
0.0003\,\operatorname{mean}
\left(\operatorname{LSE}(z)-\log64\right)^2.
\]

The fused sigmoid selection path separately computes the required log-sum-exp.

`M/fused_router_sort.py:389-395`, `M/layers.py:909-922`.

The training loop averages layer contributions and includes them in the differentiable loss.

`V/train_vos.py:18487-18502,18721-18722`.

The first B1 metric records approximately `1.18e-6`.

The console displays `z=0.0000` because of decimal formatting. This is not evidence that the gradient is missing.

---

## 4.5 HyenaND and seam verification

### Actual 1024² path

The spatial convolution receives:

```text
Input Q/K/V        [2,16,64,64,2048] BF16
Physical strides   (134217728,8388608,131072,2048,1)

Z                  [2,16,2048,64,64] BF16
Physical strides   (134217728,8388608,4096,64,1)

Spatial filter     [1,256,127,127]
Kernel group size  8
```

Evidence: `V/hyena_nd.py:11448-11453,12009-12087`, `S/hyena_a_to_h_and_seam_fusions.py:1339-1359,1385-1402,3928-3990`.

The normal 1024² path is eligible for **owned FFT128**.

Three similarly named accelerations can be misleading:

| Acceleration | Eligibility at 64² |
|---|---|
| Older Toeplitz FFT64 shortconv | Rejected by W/H guard |
| G11 optimized Toeplitz | Rejected by `HW<=1024`, `W<=32` |
| G1's Gluon FFT64 branch | Requires H=W=32 |
| Owned FFT128 | Eligible with the extension, dtype, SMEM and shared-kernel requirements |

Evidence: `S/hyena_tc_fft64_shortconv_sm103.py:435-455`, `S/g11_kernel_opt_sm103.py:332-360`, `S/hyena_a_to_h_and_seam_fusions.py:4093-4124`, `S/hyena_nvsubq_sm103.py:420-457`.

Installing the FFT64 and G11 patches does not mean that 1024 training uses those kernels.

### G12 temporal shortconv backward

The optimized G12 kernel has:

```text
RS=2
WS=8
WC=2
16 spatial positions × 128 channels
16 warps per CTA
Grid=(256,16,2)
```

The per-batch offset bound is:

\[
TSC=16\times4096\times2048=134217728<2^{31}.
\]

`S/g12_hyena_prefft_gluon_sm103.py:84-115,197-223,230-256`.

The batch base is explicitly widened to INT64. The terminal writes are correctly guarded for the temporal shift, including the separate causal flush case.

The source reports 126 registers and no spills for its audited configuration. I would avoid increasing the temporal unroll or channel tile without fresh compiler evidence.

### Atomic reductions

The owned CUDA backward shortcut reduction uses an atomic only for its film-batched branch:

`S/hyena_fft2d_cuda.cu:1264-1277`.

The live configuration has `film_mode="none"` and a shared filter batch of one.

No active floating-point atomic issue was established at this site.

### Evaluation cache

`V/hyena_nd.py:11589-11599,11894-11900,12013-12071,12459-12475`.

The filter cache is guarded by evaluation mode, disabled gradients, absent conditioning and device/dtype/geometry keys.

Manual in-place weight replacement requires cache invalidation, as documented in the implementation. The frozen teacher is separately loaded and its weights are fixed, so the ordinary teacher lifecycle is compatible with this cache.

---

## 4.6 RMSNorm, GroupNorm and fast-stack wiring

### RMSNorm

`S/g8_rmsnorm_sm103.py:58-76,95-112,172-178`.

The active width 2048 selects four warps. Large backward row counts select 32 rows per program.

For residual addition, the implementation rounds the residual sum before normalizing it:

```python
s_round = (x + r).to(s_ptr.dtype.element_ty)
```

Maintaining this order is important for BF16 parity.

The G8 backward partitions weight-gradient accumulation into partial reductions. I did not identify an unordered active FP32 atomic reduction in this path.

### Decoder GroupNorm

The active decoder dimensions are determined by:

`B1/summary.json:48-50,175-177`, `V/models.py:7227-7230,7408-7437,12473-12478,12519-12525,22053-22081`.

At B=2, T=16:

| Decoder stage | NHWC output | Groups | Channels/group | BF16 output |
|---|---|---:|---:|---:|
| S4 | `[32,256,256,128]` | 32 | 4 | 512 MiB |
| S2 | `[32,512,512,48]` | 16 | 3 | 768 MiB |

Logical NCHW channels-last strides:

```text
S4 = (8388608,1,32768,128)
S2 = (12582912,1,24576,48)
```

The PS2 inputs contain `4*C` channels at half the output resolution.

The mapping is:

\[
p=4\left(\lfloor y/2\rfloor W_{\rm lo}+
\lfloor x/2\rfloor\right)
+2(y\bmod2)+(x\bmod2).
\]

The scalar address is `p*C+c`. This agrees with the `(2,2,C)` folded-channel convention of the model's explicit fallback.

`V/models.py:7514-7521`, `S/g8_gn_sm103.py:986-1020`.

I enumerated every spatial location for both grids on CPU and found a bijection.

### Silent GN fallbacks

The current dispatch selects:

| Stage | BLOCK_C | BLOCK_HW | G8 pass-2 forward |
|---|---:|---:|---|
| S4 | 128 | 32 | **Falls back to original fused kernel** |
| S2 | 64 | 64 | Eligible for G8 specialization |

`V/fused_gn_gelu.py:71-91,3625-3632,3659-3677`, `S/g8_gn_sm103.py:1106-1118`.

The S4 fallback is deliberate and should be distinguished from an unfused PyTorch GroupNorm fallback.

Both stages use the chunk-size heuristic in `V/fused_gn_gelu.py:165-176`. With 32 frames and the live skip operands, the heuristic resolves to 16-frame chunks. Forward and backward therefore execute multiple stats, reduction and application passes.

A further tuning candidate is a dedicated `C=128, C_per_G=4` PS2 pass-2 kernel using two channel slices per CTA and pipelined loads. I would allocate a **1–4 ms/step exploratory budget** within the broader memory-fusion work, without assuming S4's currently guarded G8 variant is profitable.

### Fast-stack ownership and interactions

The live log establishes:

```text
Held features       18
Installed           15
External             3
```

The external features are G4 backward, G5 elementwise and G8 routed experts.

`B1/stdout.log:27-34`.

The following wiring is correct under ordinary setup and teardown:

- External model-bound features remain owned by their original installers.
- G8 GN and RMSNorm use process-wide references.
- G12 router normalization wraps the model's existing router.
- G13 and G14 expert implementations are process-level drop-ins.
- G14 backward selects its accelerated path according to actual dtype, alignment and FP32 master-gradient eligibility.
- G11 operates at the FP8 plan-builder level.
- U5 changes attention flags and leaves the other accelerations installed.
- The separately constructed frozen teacher does not inherit student instance-level patches.

Evidence: `S/g13_walnut_fast_stack_v1.py:742-859,930-943,976-1029`, `V/train_vos.py:13065-13198`, `V/self_kd.py:747-776`.

One subtlety is that `g8_trunk_bw=false` in the standalone training summary does not mean the stack lacks that feature. The standalone installer is skipped when the aggregate stack is requested.

`V/train_vos.py:13167-13198`, `S/g13_walnut_fast_stack_v1.py:778-787`.

The G12 padding feature also cannot fix attention sequence alignment. Its eligibility is based on `nn.Linear.in_features % 8`.

`S/g12_kernel_opt_sm103.py:367-383`.

All principal trunk widths already satisfy that requirement.

---

# 5. Recommended implementation and validation order

## Phase A — Correctness and observability

Before adopting new kernel arithmetic:

1. Add strict validation of attention shapes, prefixes, masks and routing metadata.
2. Fix auxiliary loss normalization.
3. Fix S15 cold checkpoint replay and fork restoration reporting.
4. Make stack release transactional and buried wrappers inert.
5. Add per-shape attention dispatch, G11 plan and G13/G14 dispatch counters.
6. Establish explicit GMoE gradient-precision tests using independently computed references.

These changes can preserve the existing training arithmetic apart from deliberately corrected exceptional cases.

## Phase B — Highest-confidence performance work

| Sequence | Candidate | Acceptance criterion |
|---:|---|---|
| 1 | G4 finite-check redesign | Identical finite and nonfinite behavior, lower backward time |
| 2 | GMoE output softcap | BF16 output and gradient parity, measurable activation reduction |
| 3 | V RMSNorm fusion | Preserve value-residual and pooling contracts |
| 4 | Routing metadata compaction | Identical selected IDs, gates, counts and inverse permutation |
| 5 | G14 fused epilogue | No additional synchronization defect or spilling regression |

## Phase C — Larger architectural kernel experiments

- Skew-aware G14 scheduling.
- Dedicated frozen-teacher expert forward.
- Dense BF16 FFN epilogue fusion and activation rematerialization.
- Native 72² Hyena acceleration.

### Required regression cases

For future isolated GPU validation, the highest-value cases are:

```text
Attention:
    512:8 and 512:16
    1024:8 B=2 and B=4
    1024:16, 24, 32
    1152:16
    Cold ring, warm ring, reset and checkpoint replay
    U5 before/after fork
    Causal unequal-length request

GMoE:
    Empty experts
    Expert counts 1, 63, 64, 65, 127, 128, 129
    One expert chosen by every token
    Uniform tied router logits
    Zero gates
    NaN/Inf isolated inactive routes
    FP32 master weights with BF16 shadows
    Stale presorted metadata

Lifecycle:
    Two independently held stack handles
    Interleaved uninstall
    Injected unpatch failure and retry
    Frozen teacher evaluation
    Return to training after evaluation
```

## Bottom line

The existing implementation already contains substantial Blackwell-specific optimization. In particular, the G13/G14 TMEM scheduling, G14 gathered weight gradients, S15 direct FP8 preparation and 1024² owned Hyena FFT path are well matched to the operating point.

The strongest remaining opportunities are **GMoE backward validation, high-volume FP32 activation temporaries, intermediate dAu traffic, and load-skew-aware scheduling**.

My initial planning target would be **25–60 ms/step of additional throughput improvement** on the regular 1024:16 training path, with approximately **5–10 GiB** of activation-memory opportunity before more aggressive recomputation. Selective recomputation can raise the memory opportunity into the **15–25 GiB** range at a throughput cost.

I would not claim a further 150 ms/step speedup from these source findings alone. Establishing that magnitude requires isolated kernel timing and dispatch measurements. The existing training logs already demonstrate approximately that much total phase separation between FP8-SDPA and BF16 cooldown, making preservation and verification of the current attention acceleration especially important.