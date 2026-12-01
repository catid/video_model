# Workstream B Report: GMoE (arXiv:2611.36205) vs LatentMoE on Blackwell sm_103

_Status: DRAFT. Pilot results are filled in from `bench/analyze_runs.py` as runs complete._

## TL;DR
- **Kernels.** I built one deterministic, fused routed-expert engine, `moe_sm103::expert_ffn_{fwd,bwd}`, that
  serves FG, LatentMoE and GMoE, with both SwiGLU and ReLU² activations.
  - It is required, not just faster: PyTorch's `torch._grouped_mm` refuses ≥1024 groups, and T128 LatentMoE-α4 and
    GMoE-G4 both have E=1024. `torch._scaled_grouped_mm` crashes on sm_103.
  - All validation passes: 120+ GPU tests, fp64 gradcheck, 0 spills, SMEM ≤ 99 KiB, bitwise determinism.
- **Training speed (T128, 32k tok/step, GB300).** GMoE-G4 and LatentMoE-α4 run at the same speed (~139 ms/step,
  ~235k tok/s). Dense-128M runs at 77 ms (423k tok/s). The MoE models have 11.2× total params (1.445B) at an
  iso-active 128.9M.
- **Learning (iso-step / iso-FLOP / iso-time):** see §4 (pending the 200M-token pilot).

## 1. Architectures (exact, see `/dev/shm/moe_2611_36205/SPEC.md`)
| | FG | LatentMoE-α4 | GMoE-G4 |
|---|---|---|---|
| experts / active per layer | 256 / 8 | 1024 / 32 (ℓ = d/4 = 192) | 4×256 / 4×8 (d_sub = 192) |
| expert input width | 768 | 192 (shared latent) | 192 (group slice) |
| router | 1 × softmax over 256 (from x) | 1 × softmax over 1024 (from x) | 4 × softmax over 256 (from √G·RMSNorm(W_proj x) slices) |
| projections | — | W_down d→ℓ, W_up ℓ→d | W_proj d→d (+RMSNorm, √G), W_merge d→d (N(0,1/d)) |
| shared expert I_s (iso-active) | 960 | 576 | 448 |
| aux γ (paper f-normalization) | 1e-3 | 1e-3 | 1e-3/√G |
| loss-free bias rate u | 1e-4 | 2.5e-5 | 1e-4 (per group) |

The backbone is identical across arms: d=768, L=12, 6q/2kv heads×128, tied embeddings, vocab 50304, ctx 2048,
and all 12 FFNs are MoE. Every MoE arm has 128.9M active params, 1.445B total, and ≈0.258 GFLOP/token forward.

## 2. Kernel engine (`moe_bench/kernels/`)
(See README for the full design.) The core design points:
- device-only sort plus a tile map, so there is no host sync;
- fused gather → fc1 → act;
- the SonicMoE backward, so `O` is never stored;
- K-grouped wgrad that gathers rows in-kernel;
- deterministic FP32 combine, with no atomics;
- a Triton top-k selection.

**Per-kernel at the T128 GMoE shape** (R = 1,048,576 routed rows, E=1024, D=F=192):

| kernel | ms | GB/s | TFLOPS |
|---|---|---|---|
| fc1 gather+SwiGLU | 0.57 | 2830 | 272 |
| fc2 rows | 0.28 | 2910 | 280 |
| combine fwd | 0.18 | 2480 | – |
| dau + dSwiGLU + dgate (full-F) | 0.99 | 2450 | 79 |
| wgrad dW2 / dW1 | 0.26 / 0.43 | 3130 / 2810 | 300 / 360 |
| dgrad fc1 rows | 0.37 | 3270 | 419 |
| combine bwd | 0.16 | 2810 | – |
| tile map | 0.02 | – | – |

**Expert-op fwd+bwd vs PyTorch** (T = 32,768 tokens):

| shape | ours | torch eager | torch.compile |
|---|---|---|---|
| GMoE-G4 / LatentMoE-α4 (E=1024) | 4.0 ms | ✗ (≥1024 groups) | ✗ |
| LatentMoE-α2 (E=512) | 2.83 ms | 6.47 ms | 2.46 ms |
| FG (E=256, D=768) | 2.35 ms | 5.13 ms | 2.09 ms |

**Full T128 step:** 168 → 139 ms for GMoE (and 173 → 139 ms for LatentMoE) after TF32 routers and the Triton top-k.
The remaining MoE overhead over Dense is ≈ 63 ms/step. By component:

| component | ms/step |
|---|---|
| routed experts | 42 |
| router / top-k / sort / stats (GMoE vs LatentMoE) | 16 vs 23 |
| GMoE proj / norm / merge | 8.5 |
| optimizer over 1.445B params | 9.7 |

Measured by @gluon-moe-kernels (#925).

## 3. Routing-balance finding (important for any softmax-router MoE)
The aux-loss-free bias rate u=1e-3 (DeepSeek's value, designed for sigmoid scores ~0.5) oscillates under softmax
scores ~1/N. Two symptoms showed it:
- maxvio stayed at 10–20 throughout training;
- the relative step size is 4× larger for LatentMoE-α4's 1024-way router than for GMoE's 256-way routers, which
  makes it a fairness confound.

A 50M-token sweep picked **u = 1e-4·256/N_router**:

| arm | u | val loss | maxvio |
|---|---|---|---|
| FG | 1e-3 | 4.358 | 11.1 |
| FG | 1e-4 | 4.361 | 1.8 |
| GMoE | 1e-3 | 4.441 | 20 |
| GMoE | 1e-4 | **4.414** | 1.3 |
| GMoE | 1e-5 | 4.421 | 0.4 |
| LatentMoE | 1e-3 | 4.446 | 16 |
| LatentMoE | 2.5e-5 | **4.389** | – |
| LatentMoE | 2.5e-6 | 4.417 | 0.8 |

Raising γ to 1e-2 hurts: FG goes to 4.583.

## 4. Does GMoE learn faster than LatentMoE? (T128, 200M tokens, LR 1.2e-3 WSD)

**Short answer: no, not at this scale.** At d=768 with 128.9M active / 1.445B total params and up to 200M tokens,
GMoE-G4 trails vanilla LatentMoE-α4 by about 0.01 nats. It trails LatentMoE-α4 with the same RMSNorm·√α alignment by
about 0.03 nats, and FG by about 0.04 nats. The gap holds at every checkpoint, not just at the end. GMoE and
LatentMoE run at the same step time (136.7 vs 135.7 ms on one GB300), so the iso-step, iso-FLOP and iso-wall-clock
rankings agree. Every MoE arm except the no-√G ablation beats Dense-128M at iso-step.

### 4.1 Seed-0 results (200M tokens, `pilot_code_v2`/`v3`/`v4` frozen snapshots, sha256 lists in /dev/shm)
| arm | val loss | Δ vs GMoE-G4 | notes |
|---|---|---|---|
| FG (256 / top-8, d_in=768) | **3.7713** | −0.040 | strongest arm at this horizon |
| LatentMoE-α4-aligned, frozen gain, router wd 0 | 3.7786 | −0.033 | RMSNorm(W_down x)·√α with γ=1 |
| LatentMoE-α4-aligned | 3.7817 | −0.030 | |
| LatentMoE-α4-aligned, router wd 0 | 3.7860 | −0.026 | |
| LatentMoE-α4, router wd 0 | 3.7997 | −0.012 | |
| LatentMoE-α4, LongCat-Flash proportional bias (μ=0.01) | 3.7952 | −0.017 | maxvio 0.85, \|b\|max 0.005 |
| LatentMoE-α4 (vanilla, published) | 3.8008 | −0.011 | |
| GMoE-G4, frozen inner-norm gain, router wd 0 | 3.8053 | −0.006 | best GMoE |
| **GMoE-G4 (paper-faithful)** | **3.8117** | 0 | |
| GMoE-G4, router wd 0 | 3.8127 | +0.001 | |
| GMoE-G4, per-group RMSNorm, frozen gain | 3.8120 | +0.000 | z̃ RMS pinned at √G=2 per group; layers 2–3 still flat |
| ↳ same, routers read √G·RMSNorm(x_g) (W_proj bypass, Astra #1197) | 3.8068 | −0.005 | L2/L3 pmax ×2–2.5, maxvio 1.8 (vs 3.4); experts still read z̃ |
| GMoE-G4, frozen gain, router wd 0, paper shared expert I_s=576 | 3.8187 | +0.007 | paper protocol, +2.7% active params |
| GMoE-G4, LongCat-Flash proportional bias (μ=0.01) | 3.8179 | +0.006 | maxvio 0.57 (sign rule: 3.8–5.4), \|b\|max 0.025; L4/L5 routers wake up, L2/L3 stay flat |
| LatentMoE-α4, router wd 0, router LR×2 | 3.8163 | +0.005 | a higher router LR hurts |
| GMoE-G4, frozen gain, router wd 0, router LR×2 | 3.8331 | +0.021 | a higher router LR hurts |
| Dense-128M | 3.8511 | +0.039 | 1.75× faster per step |
| GMoE-G4 without √G | 3.9040 | +0.092 | confirms the paper's §3.2 forward scaling |

**Matched-step curves (val loss):**

| step | GMoE | GMoE-fixgain | LatentMoE | LatentMoE-aligned | FG |
|---|---|---|---|---|---|
| 1000 | 4.786 | 4.793 | 4.763 | 4.750 | 4.740 |
| 2000 | 4.413 | 4.416 | 4.397 | 4.381 | 4.363 |
| 3500 | 4.177 | 4.177 | 4.156 | 4.140 | 4.130 |
| 6103 | 3.812 | 3.805 | 3.801 | 3.782 | 3.771 |

### 4.2 Diagnosis (with @moe-scout)
- **The router is weak in GMoE layers 2–3.** Router pmax stays near uniform (0.007–0.01, against 1/256 = 0.004), so
  expert selection is driven by the loss-free bias rather than by the token. The paper predicts slower router/W1
  updates of about G^{1/2−α}, i.e. 0.5× in the early, coherent regime. It compares at ≥110B tokens, and this
  horizon is the worst case for GMoE.
- **The learnable inner-RMSNorm gain collapses to 0.2–0.5.** This undoes the √G alignment, and the paper does not
  say whether the gain is learnable. Freezing it gives −0.006. With the gain frozen, W_proj instead redistributes
  energy across groups (per-group RMS 0.8–3.7), because the norm is global (paper Eq. 3).
- **Ruled out:**
  - router weight decay: ±0.001 for both families;
  - router LR ×2: hurts both;
  - init: W_merge/W_proj are variance-preserving or scale-erased.
  - paper-protocol shared expert I_s=576: +0.013 vs the matched fixgain arm;
  - per-group RMSNorm with frozen gain (a deviation, analogous to per-head QK-norm): no change, and layers 2–3 stay flat;
  - loss-free-bias capture: the LongCat-Flash proportional controller cuts maxvio ~8× and |b| ~8×, yet L2/L3 stay flat.
    Flat early-layer routers are a learning-dynamics effect, not a controller artifact. With the proportional
    controller on both families the gap is unchanged: GMoE 3.8179 vs LatentMoE 3.7952 (+0.023).
- **The gap is closing with tokens** (@moe-scout, #1141). GMoE − LatentMoE val gap: +0.047 at step 500, +0.016 at
  2000, +0.023 at 4000, +0.011 at the end (fixgain: +0.0045). It shrinks fastest during the LR decay. Over the same
  span GMoE − FG goes +0.057 → +0.040 while LatentMoE − FG grows +0.009 → +0.030. The 1B-token wave tests this directly.
- **Still running:** s2 seeds for LatentMoE; 1B-token GMoE / LatentMoE / FG
  and a matched-wall-clock Dense run.

### 4.3 Seeds
| arm | s0 | s1 | s2 | mean ± sd |
|---|---|---|---|---|
| GMoE-G4 | 3.8117 | 3.8223 | 3.8276 | 3.8205 ± 0.008 |
| LatentMoE-α4 | 3.8008 | 3.7960 | 3.7919 | 3.7962 ± 0.0045 |
| LatentMoE-α4-aligned | 3.7817 | 3.7883 | _pending_ | |

### 4.3b Router-wakeup recipe (Carbon #1223, LongCat-Flash / GMoE App. E)
These runs change four things together: aux=0, the proportional bias controller (u=0.01), AdamW ε=1e-16 and router
wd=0. Where noted they also apply LongCat Eq. 4 variance compensation γ = N'/k' = 32 to the routed gates, identically
for every arm. Code: `pilot_code_v6`.

| arm | γ | val loss | notes |
|---|---|---|---|
| LatentMoE-α4 wake | 32 | **3.7726** | −0.024 vs vanilla LatentMoE; ties FG (3.7713). Routers stay soft (pmax 0.016–0.075) |
| GMoE-G4 wake (frozen gain) | 32 | diverged | val 4.430 @2000 → 5.915 @3500. Per-group routers collapse to pmax ≈ 1, maxvio 11; stopped at step 3925 |
| GMoE-G4 wake (frozen gain) | 1 | 3.8333 | +0.013 vs vanilla GMoE. Routers over-sharpen (pmax 0.42–0.997), maxvio 15, \|b\| saturates ≈ 1 |
| LatentMoE-α4 wake | 1 | 3.8030 | +0.007 vs vanilla. Routers over-sharpen (pmax 0.34–0.89, entropy 2.15) |
| GMoE / LatentMoE / FG wake + z-loss 1e-3 | 4, 8 | _running_ | ST-MoE router z-loss to bound logit growth (moe-scout #1278) |

**Reading.** Dropping aux and router wd does wake every router layer in both families, but without a logit bound the
routers collapse toward top-1. γ=32 keeps LatentMoE's 1024-way router soft, because the un-normalized latent can shrink
(latent RMS 0.16–0.69). GMoE's frozen √G-normalized expert input cannot shrink, so γ·g blows up. Under every matched
recipe so far, LatentMoE leads GMoE by 0.023–0.030.

### 4.4 Iso-wall-clock
Step times on one GB300 (32k tok/step, `bench/step_time_live.json`): Dense 78.0 ms, FG 111.5, LatentMoE 135.7,
LatentMoE-aligned 138.0, GMoE 136.7. At iso-FLOP (same active params and same tokens), the MoE ranking is the same as at
iso-step.
**Iso-time:** Dense-128M given the same 850 s wall-clock budget as one 200M-token MoE run sees 351M tokens and
reaches **3.7104**. That beats every MoE arm (best: FG at 3.7713). On one GB300 at this scale and horizon, the routed
compute overhead (≈ 1.75× step time) outweighs the MoE sample-efficiency gain (≈ 0.05–0.08 nats at iso-step).

## 5. Inference latency (CUDA graphs, current training kernels; not yet a fused decode path)
| arm | prefill 2k | decode B=1 | B=8 | B=64 | B=256 |
|---|---|---|---|---|---|
| Dense-128M | 7.7 ms | 0.79 ms | 0.97 | 1.14 | 1.64 |
| FG | 18.7 | 1.67 | 2.00 | 3.11 | 3.81 |
| LatentMoE-α4 | 18.8 | 2.08 | 2.88 | 3.88 | 5.42 |
| GMoE-G4 | 22.0 | 2.01 | 2.71 | 3.51 | 5.03 |

B=1 decode is dominated by launch overhead: about 25 kernels per MoE layer. Closing the gap to Dense needs a fused
router→gather-GEMV→combine decode kernel, which @gluon-moe-kernels is building as Pillar 3.

## 6. Reproduce / 8× B300
See `README.md` and `run_pilot.sh` (phases `lrsweep`, `arms`, `isotime`).
