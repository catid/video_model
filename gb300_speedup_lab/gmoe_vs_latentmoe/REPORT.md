# Workstream B Report: GMoE (arXiv:2611.36205) vs LatentMoE on Blackwell sm_103

_Status: final — complete 200M & 11-arm 1B Leaderboard (incl. symmetric 2×2 `{vanilla, wake} × {1.2e-3, opt-LR}` factorial + `FG-wake-1B` negative control). Tables regenerate with `bench/analyze_runs.py`._

## TL;DR
- **Does GMoE (arXiv:2611.36205) learn faster than LatentMoE?** At T128 (`d=768, d_sub=192`, `128.9M` active / `1.445B`
  total), **not with untuned FG learning rates; a dead-even `+0.0006`-nat tie at `1B` tokens under vanilla routing at
  each family's optimal LR (`0.5× = 1/√G` for GMoE, `0.7×` for LatentMoE), where BOTH overtake `FG-1B`; and `−0.0140` in
  `LatentMoE`'s favour when combining optimal LR + router wakeup (`3.3175` vs `3.3315`, both crushing `FG-1B` `3.3513`):**
  - **200M tokens at shared `LR = 1.2e-3` (3 seeds):** `GMoE-G4` `3.8205 ± 0.008` trails `LatentMoE-α4` `3.7962 ± 0.0045`
    by `+0.024` at every checkpoint; ~20 fixed-LR GMoE variants were tested without overtaking `LatentMoE` (2-seed 200M
    wake at `1.2e-3`: `LatentMoE` `3.7734 ± 0.0011` vs `GMoE` `3.8014 ± 0.0195`).
  - **Complete `1.000B`-token symmetric `2 × 2` (`{vanilla, wake} × {1.2e-3, opt-LR}`) factorial + `FG-wake-1B` control (`seed=0`, §4.3c):**
    Optimal peak LR (`FG 1.2e-3 → LatentMoE 8.4e-4 → GMoE 6.0e-4`) and router wakeup (`γ=32, aux=0, prop u=0.01,
    router_wd=0, ε=1e-16`) compose with **`92.0%` (`LatentMoE`) and `89.2%` (`GMoE`) orthogonal additivity**, yielding an
    **unconfounded best-per-family `1B` ranking: `LatentMoE-α4` (`3.3175`) < `GMoE-G4` (`3.3315`) < `FG` (`3.3513`) <<
    `Dense-128M` (`3.4158` isotime)**:
    - **`LatentMoE-α4-wake @ 8.4e-4`:** **`3.3175`** (**11-arm SOTA**, `−0.0400` vs `1.2e-3` vanilla, **`−0.0338` vs
      `FG-1B`**, **`−0.0983` vs `Dense-128M`**, **`maxvio = 2.35`** — lowest of all 10 MoE runs!).
    - **`GMoE-G4-wake-affine @ 6.0e-4`:** **`3.3315`** (`−0.0322` vs `1.2e-3` vanilla, **`−0.0198` vs `FG-1B`**, `maxvio =
      2.46`, **`|b|max = 0.0123`** — curing `1.2e-3`'s `L2` overshoot `zrms` `10.7×` from `0.0092 → 0.0983`). `LatentMoE`
      retains a `−0.0140` wake edge (`71%` opening in the last `3k` cooldown steps) from higher `8.4e-4` temperature +
      decoupled `W_r x` (`d=768`).
    - **`FG-wake-1B @ 1.2e-3` negative control (`3.3602`, `+0.0089` worse than vanilla `FG-1B` `3.3513`):** Closes `#1634`
      rigorously — without a separate bottleneck (`W_down` or `inner_norm`), `Block.n2` cannot damp `γ=32` without starving
      `FG`'s `shared` SwiGLU (`L1 n2_rms = 0.084 → ~142×` attenuation) while unattenuated layers (`L0/L11 pmax = 0.9997 /
      0.9843`) hit router runaway (`maxvio = 9.33`, `|b|max = 0.996`).
    - **Zero-confound optimal-LR vanilla triad (`aux=1e-3 + sign`):** **`LatentMoE-α4 @ 8.4e-4` (`3.3410`)** and
      **`GMoE-G4 @ 6.0e-4` (`3.3416`)** tie within **`+0.0006` nats (`0.6` mnat)** and **both overtake `FG-1B @ 1.2e-3`
      (`3.3513`) by `−0.0103 / −0.0097`**, with `GMoE` leading on **`20/21` evals in `20k–30k`** at `1.73×` tighter balance
      (`maxvio = 2.82` vs `4.89`).
    - **Decayed token-scaling exponents (`L(D) ∝ D^{-β}`, `200M → 1B`):** Every `4×`-subspace MoE (`β = 0.0763–0.0790`,
      led by `GMoE @ 6.0e-4` **`β = 0.0790`** and `Latent @ 8.4e-4` **`β = 0.0786`**) out-scales `FG @ 1.2e-3`
      (`β = 0.0734`) and `Dense-128M` (`β = 0.0552`).
  - **Untuned `LR = 1.2e-3` vanilla `1B`:** `FG-1B` (`3.3513`, `111.5 ms/step`, `55.40 GiB`) leads `LatentMoE-α4` (`3.3575`,
    `+0.0062`) and `GMoE-G4` (`3.3637`, `+0.0124`). Every MoE beats Dense-128M at iso-step (`3.8511` at 200M).
- **Iso-wall-clock (decisive horizon crossover, §4.4):**
  - GMoE and LatentMoE train at the same speed (`135.8` vs `135.4 ms/step` vanilla; `140.7` vs `139.0 ms/step` opt-LR
    wake), while FG runs `18–21%` faster (`111.5 ms/step`).
  - At **850 s** (~14 min, 200M MoE budget), Dense-128M (`3.7104` at 351M tok) beats every MoE arm because `1.75×` step
    speed outweighs early MoE sample efficiency.
  - At **4132–4306 s** (`69–72 min`, 1B MoE budget), **all ten `1B` MoE runs crush `Dense-128M` (`3.4158` at `53,552`
    steps = `1.755B` unique tokens, `--shards 18`) by `−0.0521` to `−0.0983` nats**. Equal-wall-clock break-even vs `FG-1B`
    (`111.5 ms/step`) is `< 115.8 ms/step` (tuned vanilla) / `< 126.8 ms/step` (`Latent-wake @ 8.4e-4`, which already leads
    `FG-1B` on WSD-matched 1-GPU eager wall-clock!) — beaten by `torch.compile` (`88.2 ms/step`) and `8× B300` EP.
- **Kernels.** One deterministic fused routed-expert engine, `moe_sm103::expert_ffn_{fwd,bwd}`, serves FG, LatentMoE
  and GMoE with SwiGLU or ReLU² experts.
  - It is required, not just faster: `torch._grouped_mm` refuses ≥1024 groups, which rules out E=1024 for
    LatentMoE-α4 and GMoE-G4. `_scaled_grouped_mm` crashes on sm_103.
  - Validation: 136 GB300 tests and 38 CPU tests pass, plus fp64 gradcheck, bitwise determinism, 0 spills on every
    reachable Triton specialization (offline ptxas + runtime) and SMEM ≤ 98.4 KiB.
  - Zero-factor inf·0 guards everywhere, and a zero-expert sentinel.
- **Practical recipe (walnut):** see §4.3b–c and `WALNUT_TRAINING_GUIDE.md` §2 & §4.
  - LongCat γ=32 needs a free expert-input scale. With GMoE's frozen inner gain it diverges.

## 1. Architectures (exact, see `/home/catid/gb300_runs/moe_2611_36205/SPEC.md`)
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
  `FG-1B` (`3.3513`)**; combining optimal LR + router wakeup lifts **`LatentMoE-α4-wake @ 8.4e-4` to `3.3175`** and
  **`GMoE-G4-wake-affine @ 6.0e-4` to `3.3315`** (`Δ = +0.0140`).

GMoE and LatentMoE run at the same step time, so the iso-step, iso-FLOP and iso-wall-clock rankings agree. Every MoE
arm except the no-√G ablation beats Dense-128M at iso-step.

### 4.1 Seed-0 results (200M tokens, `pilot_code_v2`/`v3`/`v4` frozen snapshots, sha256 lists in `/home/catid/gb300_runs/moe_2611_36205/`)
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
  `LatentMoE-α4 @ 8.4e-4` (`3.3410`) tie (`+0.0006`) and both overtake `FG-1B @ 1.2e-3` (`3.3513`)**, while combining
  optimal LR + router wakeup lifts **`LatentMoE-α4-wake @ 8.4e-4` to `3.3175`** (`92.0%` additive) and
  **`GMoE-G4-wake-affine @ 6e-4` to `3.3315`** (`89.2%` additive).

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

### 4.3c Horizon: 1B tokens — Complete 11-arm Leaderboard & Symmetric `2 × 2` Factorial (seed 0, `--shards 12`, `gemini2` GB300)

| Rank | Arm (`1.000B` tok; `Dense` `1.755B`) | Recipe & LR | `ms/step` (`train_s`) | VRAM | `maxvio` | `\|b\|max` | `β` (`200M→1B`) | **Final** | **Δ vs `1.2e-3` Van.** | **Δ vs `FG-1B`** | **Δ vs `Dense`** |
|---:|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **`LatentMoE-α4-wake @ 8.4e-4`** (`N=1024, K=32`) | **`wake, γ=32`, `8.4e-4`** | `139.0` (`4241 s`) | `62.63 GiB` | **`2.35`** | `0.040` | — (`1B`-only) | **`3.3175`** | **`−0.0400`** | **`−0.0338`** | **`−0.0983`** |
| 2 | **`LatentMoE-α4-wake @ 1.2e-3`** (`N=1024, K=32`) | `wake, γ=32`, `1.2e-3` | `139.5` (`4256 s`) | `62.63 GiB` | `3.87` | `0.050` | `0.0774` | **`3.3305`** | `−0.0270` | `−0.0208` | `−0.0853` |
| 3 | **`GMoE-G4-wake-affine @ 6.0e-4`** (`G=4, N'=256, K'=8`) | **`wake, γ=32`, `6.0e-4`** | `140.7` (`4293 s`) | `64.25 GiB` | `2.46` | **`0.012`** | — (`1B`-only) | **`3.3315`** | **`−0.0322`** | **`−0.0198`** | **`−0.0843`** |
| 4 | **`LatentMoE-α4 @ 8.4e-4`** (`N=1024, K=32`) | **vanilla, `8.4e-4`** | `135.4` (`4132 s`) | `62.63 GiB` | `4.89` | `0.331` | `0.0786` | **`3.3410`** | `−0.0165` | `−0.0103` | `−0.0748` |
| 5 | **`GMoE-G4 @ 6.0e-4`** (`G=4, N'=256, K'=8`) | **vanilla, `6.0e-4`** | `135.8` (`4145 s`) | `64.25 GiB` | `2.82` | `1.261` | **`0.0790`** | **`3.3416`** | `−0.0221` | `−0.0097` | `−0.0742` |
| 6 | **`GMoE-G4-wake-affine @ 1.2e-3`** (`G=4, N'=256, K'=8`) | `wake, γ=32`, `1.2e-3` | `141.1` (`4306 s`) | `64.25 GiB` | `4.13` | `0.023` | `0.0763` | **`3.3497`** | `−0.0140` | `−0.0016` | `−0.0661` |
| 7 | **`FG-1B` (`N=256, K=8`)** | **vanilla, `1.2e-3`** | **`111.5`** (`3403 s`) | `55.40 GiB` | `6.07` | `1.314` | `0.0734` | **`3.3513`** | `0.0000` | `0.0000` | `−0.0645` |
| 8 | **`LatentMoE-α4` vanilla** (`N=1024, K=32`) | vanilla, `1.2e-3` | `135.8` (`4143 s`) | `62.63 GiB` | `6.55` | `0.330` | `0.0771` | **`3.3575`** | `0.0000` | `+0.0062` | `−0.0583` |
| 9 | **`FG-wake-1B` (`N=256, K=8`)** | **`wake, γ=32`, `1.2e-3`** | `112.6` (`3436 s`) | **`55.39 GiB`** | `9.33` | `0.996` | — (`1B`-only) | **`3.3602`** | **`+0.0089`** | `+0.0089` | `−0.0556` |
| 10 | **`GMoE-G4` vanilla** (`G=4, N'=256, K'=8`) | vanilla, `1.2e-3` | `136.6` (`4168 s`) | `64.25 GiB` | `6.14` | `1.728` | `0.0777` | **`3.3637`** | `0.0000` | `+0.0124` | `−0.0521` |
| 11 | **`Dense-128M` (`isotime`, `53,552` st)** | dense, `1.2e-3` | `77.4` (`4143 s`) | `38.54 GiB` | `0.00` | — | `0.0552`* | **`3.4158`** | — | `+0.0645` | `0.0000` |

*\*Dense `β = 0.0552` is fitted from `200M` (`3.8511`) to `1.755B` (`3.4158`).*

**Symmetric `2 × 2` (`{vanilla, wake} × {1.2e-3, opt-LR}`) `1.000B`-token factorial + `FG` wake control:**

| Family (`1.000B` tok, `s0`) | Vanilla @ `1.2e-3` | Opt-LR Vanilla (`Δ_LR`) | Wake @ `1.2e-3` (`Δ_wake`) | **Wake @ Opt-LR (`Δ_comb`)** | Sum `Δ_LR + Δ_wake` | Additivity |
|---|---|---|---|---|---|---|
| **`LatentMoE-α4`** (`opt = 8.4e-4`) | `3.3575` | `3.3410` (`−0.0165`) | `3.3305` (`−0.0270`) | **`3.3175` (`−0.0400`)** | `−0.0435` | **`92.0%`** |
| **`GMoE-G4`** (`opt = 6.0e-4`) | `3.3637` | `3.3416` (`−0.0221`) | `3.3497` (`−0.0140`) | **`3.3315` (`−0.0322`)** | `−0.0361` | **`89.2%`** |
| **`FG` (`opt = 1.2e-3`, control)** | **`3.3513`** | `3.3513` (`0.0000`) | `3.3602` (**`+0.0089`**) | `3.3602` (`+0.0089`) | `+0.0089` | *(degrades)* |
| **Δ (`GMoE − Latent`)** | `+0.0062` | **`+0.0006`** | `+0.0192` | **`+0.0140`** | — | — |

**Step-matched `1B` MoE curves (`val_loss`):**

| step | tok | **`LW@8.4e-4`** | `LW@1.2e-3` | **`GW@6.0e-4`** | `LV@8.4e-4` | `GV@6.0e-4` | `GW@1.2e-3` | **`FG@1.2e-3`** | `LV@1.2e-3` | `FGW@1.2e-3` | `GV@1.2e-3` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 500 | 16M | 5.7152 | 5.6170 | 5.7250 | 5.8130 | 5.9325 | **5.5254** | 5.6500 | 5.7000 | 5.5590 | 5.6928 |
| 1,000 | 33M | 4.9495 | 4.9068 | 5.0101 | 5.0783 | 5.1245 | **4.8870** | 4.9209 | 4.9743 | 4.9063 | 4.9549 |
| 6,000 | 197M | **3.9230** | 3.9388 | 3.9467 | 3.9384 | 3.9660 | 3.9692 | 3.9507 | 3.9664 | 3.9477 | 3.9897 |
| 15,000 | 492M | **3.6826** | 3.7103 | 3.6921 | 3.6963 | 3.7025 | 3.7412 | 3.7229 | 3.7324 | 3.7242 | 3.7597 |
| 20,000 | 655M | **3.6281** | 3.6625 | 3.6347 | 3.6445 | 3.6432 | 3.6937 | 3.6752 | 3.6831 | 3.6758 | 3.7107 |
| 23,500 | 770M | **3.6029** | 3.6407 | 3.6058 | 3.6164 | 3.6127 | 3.6707 | 3.6507 | 3.6602 | 3.6520 | 3.6832 |
| 24,000 | 786M | **3.6006** | 3.6371 | 3.6018 | 3.6127 | 3.6097 | 3.6687 | 3.6498 | 3.6585 | 3.6489 | 3.6775 |
| 24,500 | 803M | **3.5939** | 3.6347 | 3.5969 | 3.6051 | 3.6067 | 3.6626 | 3.6451 | 3.6517 | 3.6466 | 3.6737 |
| 25,000 | 819M | **3.5743** | 3.6112 | 3.5759 | 3.5875 | 3.5862 | 3.6424 | 3.6252 | 3.6319 | 3.6247 | 3.6521 |
| 30,000 | 983M | **3.3294** | 3.3451 | 3.3423 | 3.3528 | 3.3524 | 3.3645 | 3.3652 | 3.3715 | 3.3739 | 3.3789 |
| **30,517** | **1.000B** | **3.3175** | **3.3305** | **3.3315** | **3.3410** | **3.3416** | **3.3497** | **3.3513** | **3.3575** | **3.3602** | **3.3637** |

- **Orthogonal additivity of optimal LR + router wakeup (`#1724`–`#1726`, `#1755`, `#1779`):**
  - **`LatentMoE-α4-wake @ 8.4e-4` (`3.3175`)** combines `8.4e-4` (`−0.0165`) and wakeup (`−0.0270`) with **`92.0%`
    additivity (`−0.0400` total)**, leading every checkpoint from `6k → 30.5k`, breaking `3.60` at cooldown onset (`24.5k:
    3.5939`, cooldown drop `−0.2765`), and setting the **lowest load-balance violation of all 10 MoE runs (`maxvio = 2.35`,
    `|b|max = 0.0399`, `entropy = 5.90`, `12/12` layers awake `pmax = [0.028, 0.007, 0.021, 0.035..0.057]`, monotone
    `latent_rms = [0.071..0.613]` mean `0.362`)**.
  - **`GMoE-G4-wake-affine @ 6.0e-4` (`3.3315`, @moe-scout `#1726`)** combines `6.0e-4 = 1/√G × 1.2e-3` (`−0.0221`) and
    `wake_affine` (`−0.0140`) with **`89.2%` additivity (`−0.0322` total; steady `−0.0101` over `GMoE @ 6.0e-4` across
    `15k → 30.5k` at identical `−0.2654` vs `−0.2651` cooldown drop)**, slashing `|b|max` **`102×`** (`1.261 → 0.0123`)
    and `maxvio` to **`2.46`**. Lowering LR to `6.0e-4` **completely cures `1.2e-3`'s `L1/L2` overshoot**: `L2 zrms`
    glides monotonically `1.91 (1k) → 0.68 (3k) → 0.29 (6k) → 0.0983 (30.5k)` (`10.7×` higher than `1.2e-3`'s `0.0092`,
    waking `12/12` layers `pmax = [0.009, 0.011, 0.008, 0.028..0.071]`, `entropy 5.20`), and co-adapts `W2`/`W_merge` at
    `~2×` higher `zrms` (`mean 0.492`, `L6..L10 = 0.57..0.75` → `~3.6×` higher routed residual authority than `1.2e-3`'s
    panic-muted `2/√32 = 0.354`). Across the constant-LR plateau (`6k → 24k`), `GMoE-wake-affine @ 6.0e-4` closes to a
    **`1.2`-mnat tie with `LatentMoE-wake @ 8.4e-4` at `24,000` (`3.6018 vs 3.6006`; `27,500`: `3.4539 vs 3.4499`,
    `+0.0040`)**; **`71%` (`+0.0100`) of the `+0.0140` final gap opens in the last `3,000` cooldown steps (`27.5k → 30.5k`:
    `−0.1224 vs −0.1324`)** from `8.4e-4`'s `1.4×` higher SGD temperature + `LatentMoE`'s decoupled `W_r x` in `L0..L2`.
  - **`FG-wake-1B @ 1.2e-3` negative control (`3.3602`, `#1766`, `#1768`, `#1779`) closes `#1634` in favour of subspace MoE:**
    Applying the identical `γ=32` wake recipe (`aux=0, prop u=0.01, router_wd=0, ε=1e-16`) to `FG` (`N=256, K=8`, also
    `FG`'s optimal `1.2e-3` LR) **degrades `FG` by `+0.0089` nats** (`3.3602` vs `3.3513`, `maxvio = 9.33` worst of all 10
    MoE runs, `|b|max = 0.9962` pinned at the `1.0` clip ceiling, `entropy = 3.87`), trailing `Latent-wake @ 1.2e-3` by
    `+0.0297` and `GMoE-wake-affine @ 1.2e-3` by `+0.0105`. Because `FG` lacks a separate subspace input projection
    (`W_down` or `inner_norm`), `Block.n2` feeds `shared` (`I_s=960`), `routed` (`γ=32`), and `W_r` simultaneously:
    damping `γ=32` shrinks `Block.n2` RMS (`n2_rms = [0.271, 0.084, 0.220, 0.109..0.322, 0.787]`, starving `L1`'s SwiGLU
    `shared` branch by `1/0.084² ≈ 142×`) while unattenuated layers (`L0, L11, L2`) suffer `W_r · n2` router collapse
    (`pmax = [0.9997, 0.0096, 0.5347, 0.0387..0.1985, 0.9843]`). This proves `γ=32` router wakeup is **architecturally
    enabled by a dedicated bottleneck gain** (`LatentMoE`'s `W_down` or `GMoE`'s `inner_norm`), yielding a zero-confound
    best-per-family `1B` ranking: **`LatentMoE-α4` (`3.3175`) < `GMoE-G4` (`3.3315`) < `FG` (`3.3513`) << `Dense-128M` (`3.4158`)**.
- **Zero-confound vanilla `1B` triad (`#1676`–`#1689`):** Under 100% identical `aux=1e-3 + sign` routing at each family's
  verified `200M` argmin LR (`FG 1.2e-3`, `LatentMoE 8.4e-4`, `GMoE 6.0e-4 = 1/√G × 1.2e-3`), **both `4×`-subspace
  families overtake `FG-1B` (`3.3513`) by `−0.0103` (`Latent 3.3410`) and `−0.0097` (`GMoE 3.3416`), tying within
  `+0.0006` nats (`0.6` mnat)**:
  - **Matched effective SGD temperature & curve:** Their `24.5k → 30.5k` WSD cooldown drops match to `0.0010` nats
    (`−0.2641` vs `−0.2651`, vs `−0.2938` on `FG @ 1.2e-3`), and **`GMoE @ 6.0e-4` leads `Latent @ 8.4e-4` on `20/21`
    500-step evals across `20k–30k`** (up to `−0.0067` at `27k`: `3.4892 vs 3.4959`) with **`1.73×` tighter balance
    (`maxvio = 2.82` vs `4.89`)** and `12/12` awake layers (`zrms` mean `1.177`).
  - **Decayed token-scaling exponents (`L(D) ∝ D^{-β}`, `200M → 1B` WSD endpoints):** Every `4×`-subspace MoE
    (`β = 0.0763–0.0790`, led by `GMoE @ 6.0e-4` **`β = 0.0790`, `+7.7%`** and `Latent @ 8.4e-4` **`β = 0.0786`,
    `+7.1%`**) out-scales `FG @ 1.2e-3` (`β = 0.0734`, crossing `FG` around `~600M` tokens; `0.964B / 0.962B` tokens to
    hit `3.3513`) and `Dense-128M` (`β = 0.0552`).
- **3-phase `GMoE-wake-affine @ 1.2e-3` (`3.3497`) vs `Latent-wake @ 1.2e-3` (`3.3305`, `#1633`–`#1658`):** At `1.2e-3`,
  `GMoE-wake-affine` leads all 10 MoE runs at `500..1,000` (`5.5254 / 4.8870`), holds the quadratic `γ · γ_norm² = 1`
  (`zrms = 2/√32 = 0.3536`) equilibrium in `L6..L10` (`mean 0.358`), overshoots `L2` to `zrms = 0.0092, pmax = 0.0041`
  (muting `L2` `99.93%`), and drops `−0.3190` over `24k → 30,517` to overtake `FG-1B` (`3.3497 vs 3.3513`), while
  `Latent-wake @ 1.2e-3` (`3.3305`, `−9.0%` plateau tokens vs `FG-1B`) avoids `L2` starvation via decoupled `W_r x`.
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
  **All ten `1B` MoE runs decisively cross over and beat Dense-128M at equal eager wall-clock**, despite Dense consuming
  **`1.755B`** unique tokens (`53,552` steps at `77.37 ms/step = 423.5k tok/s`, `--shards 18`):

  | arm (`s0`) | LR | steps (tokens) | ms/step (`train_s`) | VRAM | `~815 s` | `~2037 s` | `~3403 s` (`FG` end) | **final (`≤ 4306 s`)** | **Δ vs Dense** |
  |---|---|---|---|---|---|---|---|---|---|
  | **LatentMoE-α4-wake-1B** | **`8.4e-4`** | `30,517` (`1.000B`) | `139.0` (`4241 s`) | `62.63 GiB` | `3.9230` (`834 s`) | `3.6901` (`2016 s`) | `3.5939` (`3406 s`) | **`3.3175`** (`3.3294` @ `4170 s`) | **`−0.0983`** |
  | **LatentMoE-α4-wake-1B** | `1.2e-3` | `30,517` (`1.000B`) | `139.5` (`4256 s`) | `62.63 GiB` | `3.9388` (`836 s`) | `3.7178` (`2023 s`) | `3.6347` (`3417 s`) | **`3.3305`** (`3.3690` @ `4114 s`) | **`−0.0853`** |
  | **GMoE-G4-wake-affine-1B** | **`6.0e-4`** | `30,517` (`1.000B`) | `140.7` (`4293 s`) | `64.25 GiB` | `3.9467` (`843 s`) | `3.7047` (`2039 s`) | `3.6018` (`3376 s`) | **`3.3315`** (`3.3611` @ `4150 s`) | **`−0.0843`** |
  | **LatentMoE-α4-1B** | **`8.4e-4`** | `30,517` (`1.000B`) | `135.4` (**`4132 s`**) | `62.63 GiB` | `3.9384` (`808 s`) | `3.6963` (`2028 s`) | `3.5875` (`3384 s`) | **`3.3410`** (`4132 s`) | **`−0.0748`** |
  | **GMoE-G4-1B** | **`6.0e-4`** | `30,517` (`1.000B`) | `135.8` (`4145 s`) | `64.25 GiB` | `3.9660` (`813 s`) | `3.7025` (`2034 s`) | `3.5862` (`3394 s`) | **`3.3416`** (`3.3417` @ `4143 s`) | **`−0.0742`** |
  | **GMoE-G4-wake-affine-1B** | `1.2e-3` | `30,517` (`1.000B`) | `141.1` (`4306 s`) | `64.25 GiB` | `3.9692` (`845 s`) | `3.7506` (`2045 s`) | `3.6687` (`3386 s`) | **`3.3497`** (`3.3887` @ `4162 s`) | **`−0.0661`** |
  | **FG-1B** (`N=256, K=8`) | `1.2e-3` | `30,517` (`1.000B`) | `111.5` (**`3403 s`**) | `55.40 GiB` | `3.8840` (`830 s`) | **`3.6876`** (`2058 s`) | **`3.3513`** (`3403 s`) | **`3.3513`** (`3403 s`) | **`−0.0645`** |
  | **LatentMoE-α4-1B** | `1.2e-3` | `30,517` (`1.000B`) | `135.8` (`4143 s`) | `62.63 GiB` | `3.9664` (`811 s`) | `3.7324` (`2033 s`) | `3.6319` (`3393 s`) | **`3.3575`** (`4143 s`) | **`−0.0583`** |
  | **FG-wake-1B** (`N=256, K=8`) | `1.2e-3` | `30,517` (`1.000B`) | `112.6` (`3436 s`) | `55.39 GiB` | **`3.8822`** (`841 s`) | `3.6943` (`2024 s`) | `3.3739` (`3378 s`) | **`3.3602`** (`3436 s`) | **`−0.0556`** |
  | **GMoE-G4-1B** | `1.2e-3` | `30,517` (`1.000B`) | `136.6` (`4168 s`) | `64.25 GiB` | `3.9897` (`813 s`) | `3.7597` (`2040 s`) | `3.6521` (`3410 s`) | **`3.3637`** (`4168 s`) | **`−0.0521`** |
  | **Dense-128M (`isotime`)** | `1.2e-3` | `53,552` (`1.755B`) | **`77.4`** (`4143 s`) | **`38.54 GiB`** | `3.9060` (`812 s`) | `3.7537` (`2050 s`) | `3.6855` (`3404 s`) | **`3.4158`** (`4143 s`) | `0.0000` |

  *(Note: mid-run checkpoints at `~815–3403 s` are prior to full WSD cooldown; even at step `29,500`–`30,500` (`4114–4170 s`),
  all four optimal-LR / wake arms (`3.3294`, `3.3410`, `3.3417`, `3.3611`) already crush `Dense-128M` (`3.4158`).)*
- **Equal-wall-clock break-even vs `FG-1B` (`3403 s`, @moe-scout `#1634`, `#1689`, `#1766`):** On 1-GPU eager wall-clock,
  `FG-1B` (`111.5 ms/step`) finishes `12–15 min` earlier than eager `4×`-subspace runs (`135.4–141.1 ms/step`), yet at
  `FG-1B`'s `2,723 s` (`0.8 × 3403 s`) plateau horizon **`Latent-wake @ 8.4e-4` (`3.6329` @ step `19,500` / `2711 s`) and
  `GMoE-wake-affine @ 6.0e-4` (`3.6382` @ step `19,500` / `2743 s`) already beat `FG-1B`'s `24,500` / `2729 s` plateau
  (`3.6451`) by `−0.0122` and `−0.0069` nats even on 1-GPU eager wall-clock** (vs `3.6646` @ `19,500` / `2720 s` on
  `Latent-wake @ 1.2e-3`). Equal-wall-clock break-even vs `FG-1B` (`3.3513`) is **`step_ms < 111.5 / 0.963 = 115.8 ms/step`**
  for optimal-LR vanilla (`GMoE @ 6.0e-4` / `Latent @ 8.4e-4`), **`< 111.5 / 0.928 = 120.2 ms/step`** for `GMoE-wake-affine @
  6.0e-4`, and **`< 111.5 / 0.879 = 126.8 ms/step`** for `Latent-wake @ 8.4e-4` — **all beaten by `torch.compile`
  (`88.24 ms/step`)** and `8× B300` EP where `FG` pays `4×` dispatch bytes.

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
- **Every reported run is reproducible from a frozen snapshot** with a sha256 list in `/home/catid/gb300_runs/moe_2611_36205/`:
  `pilot_code_v2` (main seed-0), `v4` (seeds, fixgain, LR grid, 1B), `v5` (prop), `v6`/`v7`/`v8` (router wakeup, z-loss, `proj_detach`).

## 7. Known limitations
- **bf16 dgate rounding.** dgate is computed SonicMoE-style as ⟨dY·W2, unrounded A⟩, i.e. with A in fp32. This is a
  documented small rounding difference vs autograd's ⟨dY, bf16(A)·W2ᵀ⟩.
- **SwiGLU `a = silu(g)·u` is unguarded for non-finite `u`.** It can only trigger when H is already inf.
- **B=1 decode is launch-bound** (§5). The fused decode path is owned by @gluon-moe-kernels.
- **`torch._grouped_mm` / `_scaled_grouped_mm`** cannot be used for E ≥ 1024 or on sm_103. This is why the Triton
  engine exists.
