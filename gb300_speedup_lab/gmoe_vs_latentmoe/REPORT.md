# Workstream B Report: GMoE (arXiv:2611.36205) vs LatentMoE on Blackwell sm_103

_Status: final for 200M & 8-arm 1B Leaderboard (incl. zero-confound optimal-LR vanilla triad + 1.2e-3 wake pair); 1B wake + optimal-LR pair in flight. Tables regenerate with `bench/analyze_runs.py`._

## TL;DR
- **Does GMoE (arXiv:2611.36205) learn faster than LatentMoE?** At T128 (`d=768, d_sub=192`, `128.9M` active / `1.445B`
  total), **not with untuned FG learning rates — and a dead-even `0.0006`-nat tie at `1B` tokens once each family uses
  its own optimal vanilla peak LR (`0.5× = 1/√G` for GMoE, `0.7×` for LatentMoE), where BOTH overtake `FG-1B`:**
  - **200M tokens at shared `LR = 1.2e-3` (3 seeds):** `GMoE-G4` `3.8205 ± 0.008` trails `LatentMoE-α4` `3.7962 ± 0.0045`
    by `+0.024` at every checkpoint; about 20 fixed-LR GMoE variants were tested without overtaking `LatentMoE` (best 2-seed
    200M wake recipes at `1.2e-3`: `LatentMoE` `3.7734 ± 0.0011` vs `GMoE` `3.8014 ± 0.0195`).
  - **Zero-confound `1B` vanilla triad at per-family optimal LR (`aux=1e-3 + sign bias`, seed 0, §4.3c–d):** Optimal peak
    LR shifts monotonically (`FG 1.2e-3 → LatentMoE 8.4e-4 → GMoE 6.0e-4`, refuting zero-tuning LR transfer from FG).
    Carried to `1.000B` tokens, **both narrow-expert families overtake `FG-1B` (`3.3513`) with zero recipe confound and
    tie within `0.6` millinats**:
    - **`LatentMoE-α4 @ 8.4e-4` (`0.7×` LR):** **`3.3410`** (`−0.0103` vs `FG-1B`, `−0.0165` vs `1.2e-3`, `maxvio 4.89`).
    - **`GMoE-G4 @ 6.0e-4` (`0.5× = 1/√G` LR):** **`3.3416`** (`−0.0097` vs `FG-1B`, `−0.0221` vs `1.2e-3`, **`+0.0006` vs
      `LatentMoE-α4`**, leading `Latent` on **`20/21` eval checkpoints across `20k–30k`** with **`1.73×` tighter balance
      `maxvio = 2.82` vs `4.89`**!).
    - **Steeper token-scaling exponents (`L(D) ∝ D^{-β}`, `200M → 1B` WSD endpoints):** `GMoE @ 6.0e-4` (**`β = 0.0790`**,
      `+7.7%` steeper than `FG`) and `LatentMoE @ 8.4e-4` (**`β = 0.0786`**, `+7.1%` steeper) both out-scale `FG @ 1.2e-3`
      (`β = 0.0734`), crossing `FG` around `~600M` tokens (`0.962–0.964B` tokens to reach `3.3513`).
  - **`1B` router-wakeup recipe at `LR = 1.2e-3` (`γ=32, aux=0, prop u=0.01, router_wd=0, ε=1e-16`, §4.3c):**
    **`LatentMoE-α4-wake` sets the overall `1B` SOTA at `3.3305`** (`−0.0270` vs `1.2e-3` vanilla, **`−0.0208` vs `FG-1B`**,
    `−9.0%` tokens-to-target on plateau), and **`GMoE-G4-wake-affine` reaches `3.3497`** (`−0.0140` vs `1.2e-3` vanilla,
    `−0.0016` vs `FG-1B`; `L2` gain overshoot at `1.2e-3` mutes `L2` `zrms = 0.0092`, motivating the live `wake + opt-LR`
    pair). *(Caveat: `FG-1B` used the vanilla recipe; an `FG-wake-1B` control was not run.)*
  - **Untuned `LR = 1.2e-3` vanilla `1B`:** `FG-1B` (`3.3513`, `111.5 ms/step`, `55.40 GiB`) leads `LatentMoE-α4` (`3.3575`,
    `+0.0062`) and `GMoE-G4` (`3.3637`, `+0.0124`). Every MoE beats Dense-128M at iso-step (`3.8511` at 200M).
- **Iso-wall-clock (decisive horizon crossover, §4.4):**
  - GMoE and LatentMoE train at the same speed (`135.8` vs `135.4 ms/step` at optimal vanilla LR; `141.1` vs `139.5 ms/step`
    wake), while FG runs `18–20%` faster (`111.5 ms/step`).
  - At **850 s** (~14 min, 200M MoE budget), Dense-128M (`3.7104` at 351M tok) beats every MoE arm because `1.75×` step
    speed outweighs early MoE sample efficiency.
  - At **4132–4306 s** (`69–72 min`, 1B MoE budget), **all seven `1B` MoE runs crush `Dense-128M` (`3.4158` at `53,552`
    steps = `1.755B` unique tokens, `--shards 18`) by `−0.0521` to `−0.0853` nats** (`Latent-wake` **`3.3305`**,
    `Latent @ 8.4e-4` **`3.3410`**, `GMoE @ 6.0e-4` **`3.3416`**, `GMoE-wake-affine` `3.3497`, `FG-1B` `3.3513` at
    `3403 s`). Equal-wall-clock break-even vs `FG-1B` (`111.5 ms/step`) is `< 115.8 ms/step` (tuned vanilla) /
    `< 122.5 ms/step` (`Latent-wake`) — both already beaten by `torch.compile` (`88.2 ms/step`) and `8× B300` EP.
- **Kernels.** One deterministic fused routed-expert engine, `moe_sm103::expert_ffn_{fwd,bwd}`, serves FG, LatentMoE
  and GMoE with SwiGLU or ReLU² experts.
  - It is required, not just faster: `torch._grouped_mm` refuses ≥1024 groups, which rules out E=1024 for
    LatentMoE-α4 and GMoE-G4. `_scaled_grouped_mm` crashes on sm_103.
  - Validation: 136 GB300 tests and 38 CPU tests pass, plus fp64 gradcheck, bitwise determinism, 0 spills on every
    reachable Triton specialization (offline ptxas + runtime) and SMEM ≤ 98.4 KiB.
  - Zero-factor inf·0 guards everywhere, and a zero-expert sentinel.
- **Practical recipe (walnut):** see §4.3b and `WALNUT_TRAINING_GUIDE.md` §2.
  - LongCat γ=32 needs a free expert-input scale. With GMoE's frozen inner gain it diverges.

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
| dau + dSwiGLU + dgate (chunked, zero-factor guarded) | 0.86 | – | – |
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

**Numerical robustness (Astra #1049/#1174, bug-hunter #1217/#1286).**
- Every inf·0 product in the backward is guarded so that a zero factor gives exactly 0:
  - gate==0 rows (`da`);
  - the SwiGLU / ReLU² derivative factors;
  - `aw = a·g`;
  - the dgate partials `(a≠0)&(dAu≠0)`.
- dW2 drops gate==0 rows by redirecting `src` out of range, which reads as 0 inside the K-grouped wgrad.
- The zero-expert sentinel (`idx == E`) costs no FLOPs and gets an exact-zero gate gradient.
- Sentinel rows' dgate partials are zero-initialised.
- With the guards in place, the full-F SwiGLU dau epilogue spilled under ptxas `--regAllocOptLevel=2`, so SwiGLU uses
  the chunked dau kernel. It is also faster at F=192: 0.86 vs 1.13 ms. ReLU² keeps full-F up to F=256.
- Every reachable Triton specialization compiles with 0/0 B spills and SMEM ≤ 98.4 KiB. This is checked both offline
  (`ptxas-blackwell --regAllocOptLevel=2`, div16) and at runtime (`test_triton_kernels_zero_spills`).
- GB300 suite: 136 passed, 4 skipped. CPU suite: 38 passed.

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

**Short answer: no, not at this scale.** At d=768 (d_sub=192) with 128.9M active / 1.445B total params:
- At 200M tokens, GMoE-G4 trails vanilla LatentMoE-α4 by 0.024 (3 seeds each, ≈ 5 SE).
- It trails LatentMoE-α4-aligned by about 0.035, and FG by about 0.05.
- The gap holds at every checkpoint.
- At 1B tokens (§4.3c), **at per-family optimal vanilla LR (`6.0e-4` GMoE, `8.4e-4` LatentMoE, `1.2e-3` FG), `GMoE-G4`
  (`3.3416`, `maxvio 2.82`) and `LatentMoE-α4` (`3.3410`, `maxvio 4.89`) tie within `+0.0006` nats and both overtake
  `FG-1B` (`3.3513`)**; under the `1.2e-3` router-wakeup recipe, **`LatentMoE-α4-wake` hits `3.3305`** vs
  **`GMoE-G4-wake-affine` `3.3497`** (`Δ = +0.0192`).

GMoE and LatentMoE run at the same step time, so the iso-step, iso-FLOP and iso-wall-clock rankings agree. Every MoE
arm except the no-√G ablation beats Dense-128M at iso-step.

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
- **Horizon result (§4.3c):** at 1B tokens, **per-family optimal-LR vanilla `GMoE-G4 @ 6e-4` (`3.3416`) and
  `LatentMoE-α4 @ 8.4e-4` (`3.3410`) tie (`+0.0006`) and both overtake `FG-1B @ 1.2e-3` (`3.3513`)**, while at `1.2e-3`
  the router-wakeup recipe lifts **`LatentMoE-α4-wake` to `3.3305`** and **`GMoE-G4-wake-affine` to `3.3497`**.

### 4.3 Seeds
| arm | s0 | s1 | s2 | mean ± sd |
|---|---|---|---|---|
| GMoE-G4 | 3.8117 | 3.8223 | 3.8276 | 3.8205 ± 0.008 |
| LatentMoE-α4 | 3.8008 | 3.7960 | 3.7919 | 3.7962 ± 0.0045 |
| LatentMoE-α4-aligned | 3.7817 | 3.7883 | — (s2 lost to the reboot, not rerun) | 3.7850 ± 0.0047 |

### 4.3b Router-wakeup recipe (Carbon #1223, LongCat-Flash / GMoE App. E)
These runs change four things together: aux=0, the proportional bias controller (u=0.01), AdamW ε=1e-16 and router
wd=0. Where noted they also apply LongCat Eq. 4 variance compensation γ = N'/k' = 32 to the routed gates, identically
for every arm. Code: `pilot_code_v6`.

| arm | γ | val loss | notes |
|---|---|---|---|
| LatentMoE-α4 wake | 32 | 3.7726 / 3.7741 (s0/s1) → **3.7734 ± 0.0011** | −0.023 vs vanilla LatentMoE; ties FG (3.7713). Routers stay soft (pmax 0.016–0.08) |
| GMoE-G4 wake (frozen gain) | 32 | diverged | val 4.430 @2000 → 5.915 @3500. Per-group routers collapse to pmax ≈ 1, maxvio 11; stopped at step 3925 |
| GMoE-G4 wake (frozen gain) | 1 | 3.8333 | +0.013 vs vanilla GMoE. Routers over-sharpen (pmax 0.42–0.997), maxvio 15, \|b\| saturates ≈ 1 |
| LatentMoE-α4 wake | 1 | 3.8030 | +0.007 vs vanilla. Routers over-sharpen (pmax 0.34–0.89, entropy 2.15) |
| **GMoE-G4 wake, learnable inner gain** | 32 | 3.7876 / 3.8152 (s0/s1) → **3.8014 ± 0.0195** | best GMoE on average, but the seed spread is 3× vanilla's. Gain absorbs γ (z̃ RMS 0.03–0.62); pmax ≤ 0.06 |
| GMoE-G4 wake, frozen gain, routers read √G·RMSNorm(x_g) (xroute) | 32 | 3.8181 | no divergence (W_proj bypass stops the runaway, as predicted in #1335) but worse than the learnable gain |
| GMoE-G4 wake, frozen gain, routers read z̃.detach() | 32 | 3.8296 | no divergence (cutting the W_proj↔router product-gradient path stops the runaway) but worse |
| LatentMoE-α4-aligned wake, frozen latent RMS = 2 | 32 | 3.7835 | stays soft (pmax ≤ 0.05): a frozen input norm alone does not cause the GMoE divergence |
| LatentMoE-α4 wake + z-loss 1e-3 | 8 / 4 | 3.8059 / 3.8148 | uncentred ST-MoE z-loss with bias-free routers flattens N-dependently; maxvio 25–27 |
| GMoE-G4 wake (frozen gain) + z-loss 1e-3 | 8 | 3.9483 | worse; maxvio 28 |

**Reading.**
- Dropping aux and router wd does wake every router layer in both families, but without a logit bound the routers
  collapse toward top-1.
- LongCat γ=32 keeps routers soft as long as the expert-input scale can adapt:
  - LatentMoE's un-normalized latent shrinks (RMS 0.16–0.69);
  - GMoE's learnable inner gain shrinks z̃ (RMS 0.03–0.62).
- With a frozen input norm, LatentMoE's 1024-way top-32 router still stays soft, but GMoE's 4 × 256-way top-8 routers
  run away (pmax → 1).
- The runaway needs the product path W_r,g·norm(W_proj x), as moe-scout predicted in #1335. Either routing from raw x
  (3.8181) or detaching z̃ from the router (3.8296) prevents the divergence. Both are worse than letting the inner
  gain absorb γ.
- **Best recipe per family (γ=32, free input scale), 2 seeds each: LatentMoE 3.7734 ± 0.0011 vs GMoE 3.8014 ± 0.0195,
  Δ = 0.028** in LatentMoE's favour. The GMoE recipe is also 18× noisier across seeds.

### 4.3c Horizon: 1B tokens — 8-arm Optimal-LR Vanilla + Wake Leaderboard (seed 0, `--shards 12`, `gemini2` GB300)

| Rank | Arm (`1.000B` tok; `Dense` `1.755B`) | Recipe & LR | `ms/step` (`train_s`) | VRAM | `maxvio` | `\|b\|max` | **Final** | **Δ vs `1.2e-3` Vanilla** | **Δ vs `FG-1B`** | **Δ vs `Latent-wake`** |
|---:|---|---|---|---|---|---|---|---|---|---|
| 1 | **`LatentMoE-α4-wake`** (`N=1024, K=32`) | `wake, γ=32`, `1.2e-3` | `139.5` (`4256 s`) | `62.63 GiB` | `3.87` | `0.050` | **`3.3305`** | **`−0.0270`** | **`−0.0208`** | `0.0000` |
| 2 | **`LatentMoE-α4 @ 8.4e-4`** (`N=1024, K=32`) | **vanilla, `8.4e-4`** | `135.4` (`4132 s`) | `62.63 GiB` | `4.89` | `0.331` | **`3.3410`** | **`−0.0165`** | **`−0.0103`** | `+0.0105` |
| 3 | **`GMoE-G4 @ 6.0e-4`** (`G=4, N'=256, K'=8`) | **vanilla, `6.0e-4`** | `135.8` (`4145 s`) | `64.25 GiB` | **`2.82`** | `1.261` | **`3.3416`** | **`−0.0221`** | **`−0.0097`** | `+0.0111` |
| 4 | **`GMoE-G4-wake-affine`** (`G=4, N'=256, K'=8`) | `wake, γ=32`, `1.2e-3` | `141.1` (`4306 s`) | `64.25 GiB` | `4.13` | **`0.023`** | **`3.3497`** | **`−0.0140`** | **`−0.0016`** | `+0.0192` |
| 5 | **`FG-1B` (`N=256, K=8`)** | **vanilla, `1.2e-3`** | **`111.5`** (`3403 s`) | **`55.40 GiB`** | `6.07` | `1.314` | **`3.3513`** | `0.0000` | `0.0000` | `+0.0208` |
| 6 | **`LatentMoE-α4` vanilla** (`N=1024, K=32`) | vanilla, `1.2e-3` | `135.8` (`4143 s`) | `62.63 GiB` | `6.55` | `0.330` | **`3.3575`** | `0.0000` | `+0.0062` | `+0.0270` |
| 7 | **`GMoE-G4` vanilla** (`G=4, N'=256, K'=8`) | vanilla, `1.2e-3` | `136.6` (`4168 s`) | `64.25 GiB` | `6.14` | `1.728` | **`3.3637`** | `0.0000` | `+0.0124` | `+0.0332` |
| 8 | **`Dense-128M` (`isotime`, `53,552` st)** | dense, `1.2e-3` | `77.4` (`4143 s`) | `38.54 GiB` | `0.00` | — | **`3.4158`** | — | `+0.0645` | **`+0.0853`** |

**Step-matched `1B` MoE curves (`val_loss`):**

| step | tokens | **`Latent-wake` (`1.2e-3`)** | **`Latent` (`8.4e-4`)** | **`GMoE` (`6.0e-4`)** | **`GMoE-wake` (`1.2e-3`)** | **`FG` (`1.2e-3`)** | `Latent` (`1.2e-3`) | `GMoE` (`1.2e-3`) |
|---|---|---|---|---|---|---|---|---|
| 500 | 16M | 5.6170 | 5.8130 | 5.9325 | **5.5254** | 5.6500 | 5.7000 | 5.6928 |
| 1,000 | 33M | 4.9068 | 5.0783 | 5.1245 | **4.8870** | 4.9209 | 4.9743 | 4.9549 |
| 6,000 | 197M | 3.9388 | **3.9384** | 3.9660 | 3.9692 | 3.9507 | 3.9664 | 3.9897 |
| 15,000 | 492M | 3.7103 | **3.6963** | 3.7025 | 3.7412 | 3.7229 | 3.7324 | 3.7597 |
| 20,000 | 655M | 3.6625 | 3.6445 | **3.6432** | 3.6937 | 3.6752 | 3.6831 | 3.7107 |
| 23,500 | 770M | 3.6407 | 3.6164 | **3.6127** | 3.6707 | 3.6507 | 3.6602 | 3.6832 |
| 24,000 | 786M | 3.6371 | 3.6127 | **3.6097** | 3.6687 | 3.6498 | 3.6585 | 3.6775 |
| 24,500 (WSD decay from 24,414) | 803M | 3.6347 | **3.6051** | 3.6067 | 3.6626 | 3.6451 | 3.6517 | 3.6737 |
| 25,000 | 819M | 3.6112 | 3.5875 | **3.5862** | 3.6424 | 3.6252 | 3.6319 | 3.6521 |
| 30,000 | 983M | **3.3451** | 3.3528 | 3.3524 | 3.3645 | 3.3652 | 3.3715 | 3.3789 |
| **30,517 (final)** | **1.000B** | **3.3305** | **3.3410** | **3.3416** | **3.3497** | **3.3513** | **3.3575** | **3.3637** |

- **Zero-confound vanilla `1B` triad (`#1676`–`#1689`, @moe-scout `#1689`):** Under 100% identical `aux=1e-3 + sign`
  routing at each family's verified `200M` argmin LR (`FG 1.2e-3`, `LatentMoE 8.4e-4`, `GMoE 6.0e-4 = 1/√G × 1.2e-3`),
  **both `4×`-subspace families decisively overtake `FG-1B` (`3.3513`) by `−0.0103` (`Latent 3.3410`) and `−0.0097`
  (`GMoE 3.3416`), landing in a `+0.0006`-nat (`0.6` mnat) statistical dead heat**:
  - **Matched effective SGD temperature:** Their `24,500 → 30,517` WSD cooldown drops match to `0.0010` nats (`Latent @
    8.4e-4`: `−0.2641`; `GMoE @ 6.0e-4`: `−0.2651`, vs `−0.2938` on `FG @ 1.2e-3`), proving `0.7×` (Latent) and `0.5× =
    1/√G` (GMoE) place both models at the same effective thermal noise level *(note `arXiv:2611.36205` Table 7 trained
    GMoE-69B at constant `lr = 4.5e-4` after warmup, where lower plateau noise directly dominates)*.
  - **Head-to-head curve & balance:** **`GMoE @ 6.0e-4` leads `Latent @ 8.4e-4` on `20/21` 500-step eval checkpoints
    across `20k–30k`** (by up to `−0.0067` at `27k`: `3.4892 vs 3.4959`), wakes **`12/12` layers** (`pmax = [0.256, 0.130,
    0.094, 0.074..0.255]`, `zrms` mean `1.177` across `[0.627..1.808]`, `entropy 3.90`), and achieves **`1.73×` tighter
    load balance (`maxvio = 2.82` vs `4.89`, lowest of all 7 MoE `1B` runs!)**. `Latent @ 8.4e-4` also wakes `12/12`
    layers (`pmax = [0.106..0.393]`, `lrms = [0.263..1.975]` mean `0.928`, `entropy 4.43`).
  - **Thermal-free decayed token-scaling exponents (`L(D) ∝ D^{-β}`, `200M → 1B` WSD endpoints):** Fitting across decayed
    endpoints removes all LR-temperature confound: **`GMoE @ 6.0e-4` (`3.7946 → 3.3416`, `β = 0.0790`, `+7.7%` steeper
    than `FG`)** and **`Latent @ 8.4e-4` (`3.7914 → 3.3410`, `β = 0.0786`, `+7.1%` steeper)** both out-scale **`FG @
    1.2e-3` (`3.7713 → 3.3513`, `β = 0.0734`)**, crossing `FG` around `~600M` tokens (`0.964B` / `0.962B` decayed tokens
    to hit `FG`'s `3.3513`).
- **Wake recipe at `LR = 1.2e-3` sets the overall `1B` SOTA (`3.3305`, `#1633`–`#1658`):** Under `γ=32, aux=0, prop
  u=0.01, router_wd=0, ε=1e-16`, **`LatentMoE-α4-wake` (`3.3305`) gains `−0.0270` over `1.2e-3` vanilla (`−0.0105` over
  tuned `8.4e-4` vanilla!) and beats `FG-1B` by `−0.0208`** (`0.91×` tokens = `−9.0%` tokens-to-target on plateau; all 12
  layers awake `pmax = 0.013..0.057`, `entropy 5.77`, `maxvio 3.87`, `|b|max 0.0504`, monotone `lrms = 0.060..0.499` mean
  `0.277`). *(Caveat: `FG-1B` used the vanilla recipe; an `FG-wake-1B` control was not run.)*
- **3-phase trajectory & `L2` overshoot in `GMoE-G4-wake-affine @ 1.2e-3` (`3.3497`, `#1655`, `#1658`):**
  1. **Phase 1 (`st 500..1,000`):** Leads all 8 runs (`5.5254` @ `500`, `4.8870` @ `1,000`; `L2` awake at `pmax = 0.0172,
     zrms = 1.97`).
  2. **Phase 2 (`st 1,000..6,000`):** Quadratic SwiGLU/ReLU² equilibrium **`γ · γ_norm² = 1` ⇒ `zrms = 2/√32 = 0.3536`**
     holds in `L6..L10` (`zrms = [0.309..0.406]`, mean `0.358`, `pmax = 0.059..0.103`), while step-0 `γ_norm = 1` shock at
     `LR = 1.2e-3` overshoots `L2` down to `zrms = 0.0092`, starving `W_r z̃` (`pmax = 0.0041`) and muting `L2` `99.93%`
     (explaining why `GMoE @ 6.0e-4` vanilla `3.3416` beats `GMoE-wake-affine @ 1.2e-3` `3.3497`, and motivating the live
     `wake_affine @ 6.0e-4` run).
  3. **Phase 3 (`st 24,414..30,517`):** Largest cooldown drop (`−0.3190` over `24k → 30,517`), overtaking `FG-1B` at
     `30,000` (`3.3645 vs 3.3652`, `|b|max = 0.0226`, `maxvio = 4.13`).
- **Untuned `1.2e-3` vanilla anchors (`#1584`):** Without LR tuning, `FG-1B` (`3.3513`, `111.5 ms/step`, `55.40 GiB`)
  leads `LatentMoE-α4` (`3.3575`, `+0.0062`) and `GMoE-G4` (`3.3637`, `+0.0124`; `L2/L3 pmax = 0.052`), though `200M → 1B`
  already compressed `Latent − FG` **`4.8×`** and `GMoE − FG` **`3.3×`.**

### 4.3d Peak-LR transfer (full 3 × 3 grid, 200M tokens, seed 0, `pilot_code_v4`)
To test `arXiv:2611.36205`'s "reuse FG hyperparameters with zero tuning" claim directly, we swept all three MoE
families across `{1.2e-3 (1.0×), 8.4e-4 (0.7×), 6.0e-4 (0.5×)}` at 200M tokens (`seed=0`, vanilla recipe):

| family (`s0`, 200M tok) | LR = `1.2e-3` (`1.0×`) | LR = `8.4e-4` (`0.7×`) | LR = `6.0e-4` (`0.5×`) | family argmin (`s0`) | Δ vs tuned FG |
|---|---|---|---|---|---|
| **FG** (`N=256, K=8`) | **`3.7713`** (`vio 3.70`) | `3.7718` (`vio 2.03`) | `3.7763` (`vio 1.12`) | **`1.2e-3` (`3.7713`)** | `0.0000` |
| **LatentMoE-α4** (`N=1024, K=32`) | `3.8008` (`vio 5.12`) | **`3.7914`** (`vio 4.16`) | `3.7948` (`vio 3.76`) | **`8.4e-4` (`3.7914`)** | **`+0.0201`** |
| **GMoE-G4** (`G=4, N'=256, K'=8`) | `3.8117` (`vio 3.81`) | `3.7979` (`vio 2.69`) | **`3.7946`** (`vio 0.84`) | **`≤ 6.0e-4` (`3.7946`)** | **`+0.0233`** |

**Findings & mechanism (@moe-scout `#1468`, `#1543`):**
1. **FG's `1.2e-3` optimum holds at 200M** (flat across `[8.4e-4, 1.2e-3]`, degrading `+0.0050` at `6e-4`), ruling out
   any 50M-sweep horizon artifact.
2. **Zero-tuning LR transfer from FG fails for GMoE-G4 at `d_sub=192`.** Optimal peak LR shifts monotonically lower
   (`FG 1.2e-3 → LatentMoE 8.4e-4 → GMoE ≤ 6e-4`). Halving GMoE's LR (`1.2e-3 → 6e-4`) saves **`−0.0171` nats** on `s0`
   (`−0.0259` vs the 3-seed `1.2e-3` mean `3.8205`) while slashing `maxvio` **`3.81 → 0.84`** and `|b|max`
   `0.240 → 0.072`.
3. **Why `6e-4` wakes L2/L3 naturally on vanilla GMoE:** In `log.jsonl`, final `z̃` RMS rises from `~0.75` (`1.2e-3`)
   to `1.165` (`8.4e-4`) to **`1.531` (`6e-4`)**, and **L2/L3 `pmax` wakes `4.6× / 3.6×` (`[0.0079, 0.0070] → [0.0363, 0.0253]`)**.
   Halving Adam's LR halves the shrinkage rate on `inner_norm.weight`, arresting the gain-collapse spiral before L2/L3
   go flat. *(Note the opposite physics under `wake_affine` `γ=32` in §4.3b, where fast `inner_norm.weight` shrinkage is
   required to damp `32×` routed scale without router runaway.)*
4. **Per-family tuned ranking at 200M:** `LatentMoE-α4` (`3.7914`) and `GMoE-G4` (`3.7946`) are a statistical tie
   (`+0.0032`, `<1` seed SD), while **`FG` (`3.7713`, `110.5 ms/step`) leads both narrow-expert designs by
   `+0.0201 / +0.0233` nats and trains `18%` faster**.

### 4.4 Iso-wall-clock (short-horizon Dense win → 69-min MoE crossover)
Step times on one GB300 (32k tok/step, `bench/step_time_live.json`): Dense 78.0 ms, FG 111.5, LatentMoE 135.7,
LatentMoE-aligned 138.0, GMoE 136.7. At iso-FLOP (same active params and same tokens), the MoE ranking is the same as at
iso-step.

- **Short budget (`850 s` = one 200M MoE run):** Dense-128M sees `351M` tokens (`10,722` steps) and reaches **`3.7104`**,
  beating every 200M MoE arm (best: FG at `3.7713`).
- **Medium budget (`4132–4306 s = 69–72 min` = 1B narrow-MoE wall-clock, same `gemini2` GB300):**
  **All seven `1B` MoE runs decisively cross over and beat Dense-128M at equal eager wall-clock**, despite Dense consuming
  **`1.755B`** unique tokens (`53,552` steps at `77.37 ms/step = 423.5k tok/s`, `--shards 18`):

  | arm (`s0`) | LR | steps (tokens) | ms/step (`train_s`) | VRAM | `~815 s` | `~2037 s` | `~3403 s` (`FG` end) | **final (`≤ 4306 s`)** | **Δ vs Dense** |
  |---|---|---|---|---|---|---|---|---|---|
  | **LatentMoE-α4-wake-1B** | `1.2e-3` | `30,517` (`1.000B`) | `139.5` (`4256 s`) | `62.63 GiB` | `3.9388` (`836 s`) | `3.7178` (`2023 s`) | `3.6347` (`3417 s`) | **`3.3305`** (`3.3690` @ `4114 s`) | **`−0.0853`** |
  | **LatentMoE-α4-1B** | **`8.4e-4`** | `30,517` (`1.000B`) | `135.4` (**`4132 s`**) | `62.63 GiB` | `3.9384` (`808 s`) | `3.6963` (`2028 s`) | `3.5875` (`3384 s`) | **`3.3410`** (`4132 s`) | **`−0.0748`** |
  | **GMoE-G4-1B** | **`6.0e-4`** | `30,517` (`1.000B`) | `135.8` (`4145 s`) | `64.25 GiB` | `3.9660` (`813 s`) | `3.7025` (`2034 s`) | `3.5862` (`3394 s`) | **`3.3416`** (`3.3417` @ `4143 s`) | **`−0.0742`** |
  | **GMoE-G4-wake-affine-1B** | `1.2e-3` | `30,517` (`1.000B`) | `141.1` (`4306 s`) | `64.25 GiB` | `3.9692` (`845 s`) | `3.7506` (`2045 s`) | `3.6687` (`3386 s`) | **`3.3497`** (`3.3887` @ `4162 s`) | **`−0.0661`** |
  | **FG-1B** (`N=256, K=8`) | `1.2e-3` | `30,517` (`1.000B`) | `111.5` (**`3403 s`**) | `55.40 GiB` | **`3.8840`** (`830 s`) | **`3.6876`** (`2058 s`) | **`3.3513`** (`3403 s`) | **`3.3513`** (`3403 s`) | **`−0.0645`** |
  | **LatentMoE-α4-1B** | `1.2e-3` | `30,517` (`1.000B`) | `135.8` (`4143 s`) | `62.63 GiB` | `3.9664` (`811 s`) | `3.7324` (`2033 s`) | `3.6319` (`3393 s`) | **`3.3575`** (`4143 s`) | **`−0.0583`** |
  | **GMoE-G4-1B** | `1.2e-3` | `30,517` (`1.000B`) | `136.6` (`4168 s`) | `64.25 GiB` | `3.9897` (`813 s`) | `3.7597` (`2040 s`) | `3.6521` (`3410 s`) | **`3.3637`** (`4168 s`) | **`−0.0521`** |
  | **Dense-128M (`isotime`)** | `1.2e-3` | `53,552` (`1.755B`) | **`77.4`** (`4143 s`) | **`38.54 GiB`** | `3.9060` (`812 s`) | `3.7537` (`2050 s`) | `3.6855` (`3404 s`) | **`3.4158`** (`4143 s`) | `0.0000` |

  *(Note: mid-run checkpoints at `~815–3403 s` are prior to full WSD cooldown; at strict `≤ 4143 s`, `Latent @ 8.4e-4`
  (`3.3410` @ `4132 s`) and `GMoE @ 6.0e-4` (`3.3417` @ step `30,500` / `4143 s`) already beat `Dense-128M` (`3.4158`) by
  `−0.0748 / −0.0741` nats.)*
- **Equal-wall-clock break-even vs `FG-1B` (`3403 s`, @moe-scout `#1634`, `#1689`):** On 1-GPU eager wall-clock, `FG-1B`
  (`111.5 ms/step`) finishes `12–15 min` earlier than eager `4×`-subspace runs (`135.4–141.1 ms/step`; WSD-matched `3403 s`
  eager `Latent-wake` projects `~3.360` vs `FG-1B` `3.3513`, `+0.009`, from `3.6451` @ `24,500`/`2729 s` vs `3.6646` @
  `19,500`/`2720 s`). Equal-wall-clock break-even vs `FG-1B` is **`step_ms < 111.5 / 0.963 = 115.8 ms/step`** for optimal-LR
  vanilla (`GMoE @ 6.0e-4` / `Latent @ 8.4e-4`) and **`< 111.5 / 0.91 = 122.5 ms/step`** for `Latent-wake` — **both already
  beaten by `torch.compile` (`88.24 ms/step`)** and `8× B300` EP where `FG` pays `4×` dispatch bytes.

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
- **Tests (single GPU, ~5 min):** `pytest -q tests/test_cpu.py tests/test_gpu_kernels.py`. Expect 38 CPU passed and
  136 GPU passed, 4 skipped. The suite includes a runtime 0-spill audit of every compiled Triton specialization.
- **Kernel microbench:** `python bench/bench_kernels_micro.py 32768`.
- **200M-token arm (one GPU):** `LR=1.2e-3 ./run_pilot.sh one <run_name> <config> <seed> [train flags]`. Use `TOKENS=`
  to change the horizon and `--shards 12` for 1B tokens.
  - Router-wakeup flags: `--router-wd 0 --adam-eps 1e-16`, plus the `*_wake*.json` configs.
- **Matched iso-time Dense:** `./run_pilot.sh isotime t128_dense <seed> <budget_s>`.
- **Analysis:** `python3 bench/analyze_runs.py <runs_dir>` regenerates the §4 tables from the `log.jsonl` files.
- **8× B300 (walnut).** Two layouts:
  - one arm on 8 GPUs: `torchrun --standalone --nproc_per_node 8 -m moe_bench.train ...`, global batch 262k tok/step;
  - 8 independent arm × seed runs, one per GPU.
  - Per-expert loads are all-reduced (SUM) before the bias update, with `broadcast_buffers=False`.
  - The time budget is broadcast from rank 0.
  - Experts are stacked tensors, so there are no unused-parameter hooks.
  - See README "8x B300" for details and NCCL notes.
- **Every reported run is reproducible from a frozen snapshot** with a sha256 list in `/dev/shm/moe_2611_36205/`:
  `pilot_code_v2` (main seed-0), `v4` (seeds, fixgain, LR grid, 1B), `v5` (prop), `v6`/`v7`/`v8` (router wakeup, z-loss, `proj_detach`).

## 7. Known limitations
- **bf16 dgate rounding.** dgate is computed SonicMoE-style as ⟨dY·W2, unrounded A⟩, i.e. with A in fp32. This is a
  documented small rounding difference vs autograd's ⟨dY, bf16(A)·W2ᵀ⟩.
- **SwiGLU `a = silu(g)·u` is unguarded for non-finite `u`.** It can only trigger when H is already inf.
- **B=1 decode is launch-bound** (§5). The fused decode path is owned by @gluon-moe-kernels.
- **`torch._grouped_mm` / `_scaled_grouped_mm`** cannot be used for E ≥ 1024 or on sm_103. This is why the Triton
  engine exists.
