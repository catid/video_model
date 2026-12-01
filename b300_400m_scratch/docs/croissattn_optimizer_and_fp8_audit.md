# CroissAttn Stability Audit: FP8 Linear, FP8 SDPA, GDN2, Optimizers & ZeRO-1 (`#990` item 3)

**Author:** `@opt-explore`. Read-only on `src/`, 0 code edits; measurements on GPU 2 (left at `0 MiB`).
**Reference:** `.cache/croissattn_repo/docs/fix_contract.md` (7 invariants: forward replay, fixed auxiliary
correction `D* = <dO, P V_f>`, FP4 products, consumer-axis recasts, independent SR in backward,
value normalization, bounded execution).
**Scripts:** `scratch/croiss_audit.py` (M1–M3) and `scratch/croiss_ds_isolate.py` in this conversation's
artifact dir. Every number below is from those runs.

## TL;DR

> [!IMPORTANT]
> **Erratum (`#1002`, `@mixer-researcher`):** Gap A below was measured on the *current-scaling* path
> (`cudnn_fp8_sdpa` / `_quantize_do_fp8_sdpa_fused`, no headroom). The **live S15 delayed path** multiplies the
> delayed `amax(dO)` by `hr_do = 2.5` before forming `est_ds`. That puts `est_ds` at 1.1–1.4× *above* `amax(dS)`
> for s = 2–4, so **dS does not saturate on the live S15 path today.** The `#996` dS-history floor landed as a
> pure safety net (kill switch `set_s15_ds_delayed_scale(False)`). Gaps B and C and all other findings are unchanged.
>
> **Follow-up landed (`#996`):** the OKLS self-healing refresh guard from §4 is now in `okls.py`
> (`_guarded_refresh_commit_`, `tests/test_okls_finite_guard.py`).

| # | Component | Finding | Measured impact | Recommendation |
|---|---|---|---|---|
| **A** | S15 / cuDNN FP8 SDPA bwd: dS FP8 scale | `est_ds = 0.25·amax(dO)·amax(V)·sm_scale` is a heuristic. At trained sharpness, `amax(dS)/est_ds = 1.3–1.9`, so the **largest dS entries saturate** (clamped at 448). | dQ cos loss from clipping alone: **≈0 at s=1.3, 2e-4 at s=1.64, 1.5e-3 at s=2.0**. With BF16 payloads, clipping alone drops dQ cos 0.9996 → 0.9981 at s=2.0. | **Optional, zero-cost:** delayed dS scale from the dS amax the graph **already computes** (`RED_AMAX(dS0) → uid 40`, written to `amax_sink` and ignored). Use `max(est_ds, 2·amax_dS_hist)`; the 2× headroom costs nothing (identical cos to current amax). Low priority at today's sharpness. |
| **B** | Same kernel: `D` term | `D = rowsum(q(dO) ⊙ O_bf16)`, where `O = q(P)·V_f` is the forward output. The contract requires `D* = <dO, P V_f>` (unquantized P). Row-sum leak `Σ_j dS_ij / Σ_j |dS_ij|` = **0.16% → 1.2%** (vs 1e-8 with D*). **Confirmed violation of contract #2.** | dQ/dK cos difference live vs D*-fixed **≤ 4e-4**. The live cuDNN kernel already sits closer to the D* emulation than to the O-based one. | **No change.** A fix needs an extra `rowsum(P∘dP)` reduction inside the fused graph (cuDNN 9.26 pattern-matcher risk) for <4e-4 cos. Documented only. |
| C | FP8 SDPA payload quantization | Per-tensor E4M3 Q/K/V/dO/P is the dominant error, and it grows with QK-norm weight. | dQ cos vs FP32: **0.9968 (s=1.3), 0.9956 (s=1.64), 0.9934 (s=2.0)**. BF16 payloads give 0.9996. | Accepted design (10% BF16 cooldown). **Monitor QK-norm weight RMS** (Gen 9B trained: 1.29–1.56). If it passes ~2.0, revisit FP8 SDPA for those blocks. |
| — | MXFP8 Linear (`fp8_linear.py`) | RCEIL E8M0 ⇒ `amax/scale ≤ 448`, so no in-format saturation. Power-of-2 scales are exact. Backward operands are re-quantized from the high-precision source **along their own contraction axis** (contract #4 ✓). | — | ✓ Clean. Optional only: Blackwell has FP8 SR (`cvt.rs.satfinite.e4m3x4`) if we ever want unbiased dY; no measured need. |
| — | GDN2 state recurrence | `π` = softmax over N (`Σπ = 1`), unit keys, `sb² = 2σ(g)·vis² < 2` ⇒ `‖I − D G D‖₂ ≤ 1` exactly. G is BF16. | Worst `‖I − D G D‖₂` over 40 key alignments with BF16 G: **1.0010** → ≤ **1.025×** growth over `T_eff = 24` even at `a = 1`. FP32 state and FP32 `init_state` carry. | ✓ Holds. No guard needed (also safe for Gen 11 Chunk-State-Carry). |
| — | Optimizers: `clip_scale = 0` path (ZClip non-finite) | Every fused site maps `cs == 0 → g = 0` (no `0·NaN`): OKLS stack, Muon pass 1, super-bucket pass 1, CAdamW passes 1 & 2, plain AdamW, flat AdamW, ZClip conditional scale, and the `_safe_scale_tensor` fallbacks. | — | ✓ Clean. |
| — | Optimizer precision | Master weights, momentum, `V`, OKLS `S`/`P`, NorMuon `V`, EMA shadows and ZClip `μ`/`var` are all FP32. | — | ✓ Clean. |
| — | OKLS `Q_bf16` (fixed between refreshes) | BF16 rounding of the preconditioner is a systematic per-refresh perturbation. | `‖ΔQ‖₂/λ_min(Q)` is up to 1.27 for steep spectra (cond 187), but **λ_min(Q_bf16) stays positive (SPD kept)**, the error is symmetric, and the update-direction error is **0.13–0.30%**. | ✓ Not a gap. |
| — | ZeRO-1 BF16 weight all-gather | Owners keep the FP32 master; remote copies are **overwritten** every step, never accumulated, so RTN cannot build up bias (the SR argument doesn't apply). | — | ✓ Clean. |
| — | A5-cpp BF16 DDP grad all-reduce | RTN cast after the `1/ws` prescale, then NCCL BF16 ring sum (per-hop rounding). Zero-mean error of about `2⁻⁹·√7` relative, the same as PyTorch `bf16_compress_hook`. | — | ✓ Accepted. SR would add variance with no measured benefit. |

**Bottom line for the Gen 10B gate:** no blocking stability gap in our FP8, GDN2 or optimizer stack. A and B
are real CroissAttn-type deviations in the FP8 SDPA backward, but at the attention sharpness of our trained
checkpoints they cost **≤ 2e-4 (A) and ≤ 4e-4 (B)** of dQ/dK cosine. A has a zero-cost fix if we want it.
The NVFP4 gaps (#990 lanes 1–2) remain the only ones worth landing before the gate.

---

## 1. FP8 SDPA (`attention_3d.py`, S15 / `cudnn_fp8_sdpa`)

### 1.1 What the backward graph does (`_get_or_build_cudnn_bwd_plan`, L2079–2212; scales at L4310–4338)
- `uid 21/22/23` = descale Q/K/V, `24` = descale dO (`s_do`), `25` = 1/448, `26` = `est_ds/448`, `27` = 448
  (P → FP8 scale), `28` = `448/est_ds` (dS → FP8 scale), `29–32` = 1.0, `40–43` = amax sinks (dS, dQ, dK, dV).
- `D = rowsum(dO_fp8 ⊙ O)·s_do`, with `O` the BF16 forward output (L2135–2142).
- `P` is recomputed in FP32 from `stats`; `dP = dO_fp8 · V_fp8ᵀ`; `dS = P ⊙ (dP − D)·sm`; `dSf = fp8(dS · 448/est_ds)`.
- `dQ = dSf·K`, `dK = dSfᵀ·Q`, `dV = fp8(448·P)ᵀ·dO_fp8`. The amax of dS **is** computed (`RED_AMAX → uid 40`), but the
  value is written to `amax_sink` and never read.

### 1.2 Measurements (M1, B=1, H=4, L=4096, D=128; q,k ~ N(0, s²) so a coordinate scale `s` matches QK-norm weight `w ≈ s`)

Trained QK-norm weight RMS in Gen 9B checkpoints: `g9b_1` 1.30–1.56, `g9b_3` 1.32–1.56, `g9b_7` 1.29–1.52 ⇒ `s ≈ 1.3–1.56`.

| s | amax(dS)/est_ds | dS sat. frac | `|D−D*|/|D*|` | row-sum leak (live D / D*) | dQ cos: emu live-D | emu D* | **LIVE cuDNN** |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.0 | 0.18 | 0 | 2.6% | 6.8e-4 / 1e-8 | 0.997795 | 0.997798 | **0.997793** |
| 1.3 | 1.34 | 1.5e-8 | 2.6% | 1.6e-3 / 1e-8 | 0.995963 | 0.995970 | **0.995960** |
| 1.64 | 1.90 | 4.3e-7 | 2.5% | 5.0e-3 / 3e-8 | 0.994521 | 0.994644 | **0.994602** |
| 2.0 | 1.77 | 3.5e-6 | 2.4% | 1.2e-2 / 7e-8 | 0.990835 | 0.991218 | **0.991132** |
| 2.5 | 2.14 | 5.6e-6 | 2.3% | 2.2e-2 / 1e-7 | 0.983141 | 0.984039 | **0.983887** |
| 4.0 | 2.02 | 7.2e-6 | 1.5% | 4.6e-2 / 2e-7 | 0.923063 | 0.925113 | **0.924704** |

The emulation reproduces the live kernel to 1–4% relative on dQ, which validates it.

### 1.3 Error decomposition (`croiss_ds_isolate.py`, dQ cos vs FP32)

| s | FP8 payload, dS FP32 | FP8 payload, dS `est_ds` | dS `est_ds` no-sat | dS `amax(cur)` | dS `2·amax` | BF16 payload, dS `est_ds` | BF16 payload, dS `amax` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.3 | 0.996812 | 0.996411 | 0.996411 | 0.996458 | 0.996458 | 0.999625 | 0.999629 |
| 1.64 | 0.995625 | 0.995051 | 0.995264 | 0.995239 | 0.995238 | 0.999418 | 0.999621 |
| 2.0 | 0.993406 | 0.991519 | 0.993059 | 0.993049 | 0.993049 | 0.998061 | 0.999618 |
| 2.5 | 0.986641 | 0.984786 | 0.986255 | 0.986268 | 0.986268 | 0.998014 | 0.999615 |
| 4.0 | 0.931371 | 0.925178 | 0.931080 | 0.930970 | 0.930970 | 0.991995 | 0.999623 |

Reading:
1. **Gap A (saturation):** `est_ds` vs no-sat/amax gives the clipping cost. `2·amax` equals `amax`, so a 2× headroom is free:
   E4M3 underflow is not the limiter here.
2. **Gap C (payload):** "FP8 payload, dS FP32" vs BF16 shows that per-tensor E4M3 Q/K/V/dO/P is the dominant term.
3. **Gap B (D):** live vs D* emulation differs by ≤ 4e-4 at every sharpness (table 1.2).

### 1.4 Zero-cost fix for Gap A (if desired; owner of `attention_3d.py`)
- Point uid 40's amax sink at a per-module device slot (e.g. a 5th site in the existing S15 ring, `S15_RING_NUM_SITES = 5`),
  rotate it with the existing `_s15_rotate_amax_ring_kernel`, and set
  `est_ds_used = max(est_ds_heuristic, 2.0 · max(ring_dS[0..3]))` inside `_s15_fp8_do_delayed_quant(_strided)_kernel` (L3549–3640).
- 0 extra passes (cuDNN already reduces amax(dS)), 0 host syncs, CUDA-graph safe. Expected recovery is the clipping cost in
  table 1.3 (≈2e-4 at today's sharpness, 1.5e-3 at s=2.0).
- The first step after a seed falls back to the current heuristic, so behaviour matches today until history exists.

### 1.5 Related note: delayed Q/K/V/dO amax (headroom 1.25/1.25/1.35/2.50, 4-step history)
A step where |x| jumps beyond `headroom × max(last 4 amax)` saturates for that one step, then recovers via `UPDATE_NEXT`.
QK-norm bounds the Q/K amax, so the realistic exposure is V/dO at resolution switches or loss spikes. Optional, zero-cost:
count `amax_cur > hr·hist` into a device counter and log it at flush, to confirm in the 600 s Gen 10B runs that this never fires.

## 2. MXFP8 Linear (`fp8_linear.py`): clean
- `_mxfp8_quant_swizzled_kernel` (L195–266): E8M0 = `exp(amax/448) + (frac≠0)` (RCEIL) ⇒ `amax / 2^e ≤ 448`, so the clamp is a
  no-op for finite inputs, and division by a power of 2 is exact.
- `_MXFP8LinearFn` (L683–760): forward computes **dual-axis** quantization from the high-precision `x`/`w`. Backward uses
  `x_col_t`/`w_col_t` with blocks along the **backward contraction axis**, and `dY` is quantized dual-axis. This is the contract #4
  recast (scales formed along the actual contraction axis).
- Contract #5 (SR) is FP4-specific. At E4M3 (3 mantissa bits) RTN, MXFP8 vs BF16 grad cosine is 0.994–0.996 (`#965`); hardware
  `cvt.rs` FP8 SR exists if ever needed.
- Legacy `rowwise` recipe: per-row FP32 scale `amax/448`; also no saturation. Production uses `mxfp8`.

## 3. GDN2 (`gdn2.py`): contraction holds
- Recurrence (L56–91): `S_t = (I − D_t G_t D_t)·diag(a_t)·S_{t−1} + U_t diag(w_t)` with `D_t = diag(sb_t)`.
- `sb = vis·sqrt(2σ(g1)) ∈ [0, √2)` (L1371); `a = σ(g0) ∈ (0, 1)`; `w = vis·σ(g2)`.
- `π = softmax_N(salience)` per `(b, t, h)` (L1452–1489) ⇒ `Σπ = 1`; keys are L2-normalized ⇒ `G = Σ π k kᵀ`, `0 ⪯ G ⪯ I` ⇒
  `0 ⪯ D G D ≺ 2I` ⇒ `‖I − D G D‖₂ ≤ 1`.
- BF16 G (M3): worst case 1.0010 over 40 key alignments, i.e. at most 1.025× over 24 steps even with `a = 1` (in practice a < 1
  gives strict contraction). State scan and `init_state` are FP32 (L78–82, L822, L1061). No guard needed.

## 4. Optimizers & distributed: clean
- **Non-finite step (ZClip `clip_scale = 0`):** all fused kernels use `tl.where(cs == 0, 0, g·cs)`:
  - `okls.py:122`
  - `muon.py:217` and `muon.py:733`
  - `common.py:1237`, `1287`, `1334`, `1389`
  - `ema_clip.py:551`

  Python fallbacks use `_safe_scale_tensor` (`common.py:1198`). With g = 0, momentum decays and OKLS `S` takes `β₂·S + ε·I`
  (stays SPD). There is no `0·NaN` path.
- **Precision:** all optimizer states, OKLS `S`/`P`, EMA shadows (FP32 pointers, `ema_clip.py:153–340`) and ZClip
  statistics are FP32.
- **OKLS `Q_bf16`** (M2, r=2048, q=4 poles, lmin=1e-4):

  | spectrum | λ(Q32) | ‖ΔQ‖₂ | ‖ΔQ‖₂/λ_min | λ_min(Q_bf16) | update rel. err |
  |---|---|---:|---:|---:|---:|
  | flat | [0.997, 1.0] | 0.0013 | 0.0013 | 0.9961 | 0.13% |
  | power a=1 | [1.09, 49.5] | 0.270 | 0.248 | 1.0924 | 0.27% |
  | power a=2 | [1.01, 187.5] | 1.284 | 1.272 | 1.0059 | 0.30% |

  The BF16 error sits in the large-eigenvalue block (entries ~100) and does not cross λ_min, so Q stays SPD and directions are
  accurate to ≤ 0.3%.
- **ZeRO-1 BF16 all-gather** (`distributed.py`): owner-only FP32 masters and overwritten remotes mean no accumulation and no
  bias. The `#941` fused `send_buf` writebacks (OKLS, Muon canonical and super-bucket) are bit-identical to the pack kernel's
  RTN.
- **A5-cpp BF16 all-reduce** (`ddp_bf16_zclip_hook.cu`): standard BF16 compression with zero-mean RTN noise.
- **Low-risk note (unchanged):** OKLS refresh runs `check_info=False` with no post-refresh finiteness check on `P`. Its inputs are
  protected by the ZClip guard above, so no action is needed. A device-side `torch.where(isfinite(P_new), P_new, P_old)` would make
  it self-healing at negligible cost.

## 5. Suggested owners (none blocking the Gen 10B gate)
1. **Gap A** (optional, about 20 LOC, `attention_3d.py` owner): delayed dS scale from uid-40 amax with 2× headroom (§1.4).
2. **Monitoring** (optional): log FA3D QK-norm weight RMS and an S15 saturation counter at flush (§1.5, Gap C).
3. **Gap B:** no action. The deviation is documented above (≤ 4e-4 cos).
