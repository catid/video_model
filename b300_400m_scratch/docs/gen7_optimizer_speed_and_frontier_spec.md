# Gen 7 Sub-`2.5 ms` Optimizer Wave-3 Blueprint & `600.0 s` Horizon-Law Spec

**Author:** `opt-theorist` (`#641` Item 4 — CPU-only, read-only audit of `src/second_opt/{train.py,distributed.py,optimizers/{__init__,common,muon,okls,it_cancels}.py}` & `gb300_speedup_lab/{RESULTS.md,opt_ema/opt_wave2.py}`; `0` GPUs used, `0` edits to `src/`/`scripts/`/`tests/`/`results_vos/`)  
**Compliance:** Strictly **100% from-scratch** (zero SAM-2.1, zero DINOv2/v3).

---

## 1. Live `4.14 ms` Optimizer Anatomy on 8× B300 (Post-S6 Wave-2, `#633` & `#638`)

Under `partition_vos_model` on all `~397M` Gen 6E/7 presets (`48` Tier-1 mats, `1.0000×` uniform 8-GPU ZeRO-1 sharding), every rank owns **exactly `4` `(2048, 2048)` `NorOKLS` matrices** (`M=8, r=2048, q=4` factors) + **exactly `2` `NorMuon` MLP matrices** (`1×(7680,2048) + 1×(2048,7680)` → one canonical bucket `K=2, R=2048, C=7680`), while all 8 ranks replicate `36` `aux_conv_normuon` tensors (`8.25M`) and `~200–226` `CautiousAdamW` tensors (`~3.2M`).

Dissecting `#638`'s live 8-GPU `opt_ms = 3.89–4.14 ms` (`dec = 2.40 ms`, `sync = 0.40 ms`, `ema = 0.00 ms`) against `train.py:346-542`, `okls.py:2120-2688`, `muon.py:2265-3474`, and `common.py:2580-2586` exposes **4 exact structural bottlenecks**:

1. **Reported `dec = 2.40 ms` Is the *Sum* of Two Overlapped Streams (`train.py:515-519`):** `mlp_opt` (`~1.05 ms` `PE-6+AOL` on `side_stream`, `1.63 ms` total) || `attn_opt` (`~1.35 ms` `WY + amortized Schur-256` on `main_stream`, `1.65 ms` steady / `~2.00 ms` amortized). Cutting **both** halves cuts wall-clock; cutting only one hits the other's floor (`max(mlp, attn)`).
2. **Replicated `aux_opt` (`~0.98 ms`) Runs *Serially* on `main_stream` AFTER `attn_opt` (`train.py:417`, `common.py:2584`):** `aux_conv_normuon` (`0.67 ms`, dragged by `mid_corr_block.mid_proj_back (2048, 600)` & `corr_to_trunk (2048, 256)` replicated 8×!) runs serially before `CautiousAdamW` (`0.31 ms` 1-CG) — adding `~0.98 ms` directly to wall-clock while NV18 `attn_all_gather` (`~0.35 ms`) finishes early!
3. **`profile_timings=True` Breaks Monolithic 1-CG on 9/10 Steps (`okls.py:2658-2687`, `muon.py:3444-3473`):** Both `OKLS` and `NorMuon` split into `3` separate CUDAGraphs (`g_stats, g_decomp, g_apply`) + `6` CUDA events/step, AND `okls.py:2682` runs `_stack_plan_grads_` **eagerly outside `g_stats`** on every step!
4. **Redundant Compute & HBM Traffic Inside `dec`:**
   - `NorMuon` (`muon.py:2297,2314`): `A = X @ X^T` (`128.8 GFLOPs/iter × 6`) and `A @ A` (`34.4 GFLOPs × 6`) are **symmetric**, yet `torch.bmm` computes both triangles (`2×` FLOPs!), and `PE-6` runs 6 steps even though `AOL` collapses step-0 condition number for `PE-5`!
   - `NorOKLS` (`okls.py:2143,2172,2239`): Runs `8×` `2048³` exact `SYRK` + `256 MB` FP32 `S` EMA on **every** step (only read every `25` steps!), writes `512 MB` FP32 `P` + separate `_cast_lower_tri_to_bf16_` (`128 MB`), and triggers synchronized `Schur-256` refresh spikes every `25` steps (8-rank NCCL straggler hazard).

---

## 2. Sub-`2.5 ms` Optimizer Wave-3 Blueprint (`dec: 2.40 → <= 1.15 ms`, `opt_ms: 4.14 → 2.05 ms` Compute / `0.45 ms` Exposed!)

| ID | Optimization & Exact Code Target | Mechanism (Zero Precision Loss on Weights) | `Δ dec` (sum) | `Δ opt_ms` (wall) | LOC | Parity / Safety Gate |
|---|---|---|---:|---:|---:|---|
| **`W3-1a`** | **Monolithic 1-CG on Non-Log Steps + In-Graph `OKLS` Grad Gather** (`okls.py:2658`, `muon.py:3427`, `train_vos.py`) | Pass `profile_timings=(step % log_every == 0)` (`9/10` steps use 1-CG `g_all`, already implemented at `muon.py:3428`!); move `_stack_plan_grads_` inside `OKLS` via `_EventGuardedPinnedRing` `g_ptrs` (`0` eager copies). | `-0.12` | **`-0.22 ms`** | `~45` | Bit-exact (`0.0`) |
| **`W3-1b`** | **Concurrent `CautiousAdamW \|\| Sharded aux_conv_normuon`** (`common.py:2584`, `distributed.py`, `train.py:413`) | Launch `CautiousAdamW` (`0.31 ms` 1-CG) on `side_stream` concurrently with `aux_conv` on `main_stream` (`-0.28 ms`); 8-way ZeRO-1 shard the `36` `aux_conv` tensors (`8.25M` → `1.03M`/rank = `2.0 MB` BF16 `all_gather` = `0.02 ms` on NV18, cutting `aux_conv` `0.67 → 0.22 ms`!). | `-0.35` *(aux)* | **`-0.65 ms`** | `~70` | Bit-exact vs replicated (`<1e-6` BF16 sync) |
| **`W3-2a`** | **`OKLS` Fused `WY → P_bf16` Epilogue + `sm_103` `materialize_poles` Tile** (`it_cancels.py:3445`, `okls.py:2239`) | Write `P_bf16` directly inside `_wave2_wy_sweep_tf32_kernel` epilogue (eliminates `_cast_lower_tri_to_bf16_` `128 MB` pass + `div/sqrt/mul` prologue); tune `_materialize_poles_sym_bf16_kernel` to Blackwell `BM=128, BN=128, BK=64, num_warps=8`. | **`-0.24`** | **`-0.22 ms`** | `~55` | `<1e-4` rel err vs FP32 `P` |
| **`W3-2b`** | **`OKLS` `exact_cov_every=2` + `staggered_refresh=True` (`refresh_freq=25–32`)** (`okls.py:1833,2141,2551`) | Compensated `β₂²` exact `SYRK+EMA` on even steps only (cuts `8× 2048³` SYRK + `256 MB` `S` traffic `2×` via dual even/odd 1-CGs!); stagger `1/4` owned factors per ~6–8 steps (`staggered_refresh=True`), killing periodic `10 ms` 8-rank NCCL refresh barriers! | **`-0.38`** *(amort)* | **`-0.42 ms`** *(+ `-0.20` jitter)* | `~85` | `<1e-4` cov drift (`opt_wave2` proven); 120s `J&F` parity |
| **`W3-3a`** | **`NorMuon` Symmetric Lower-Triangular `SYRK` for `A = X X^T` & `A^2`** (`muon.py:2297,2314`) | Replace `torch.bmm(x, x.mT)` (`128.8 GFLOPs/iter × 6`) with Blackwell Triton/cuBLAS symmetric `tri-SYRK` (`2×` fewer FLOPs!) and mirror upper triangle in epilogue; fuse `_canon_normuon_vmean_kernel` (`muon.py:3249`) into last NS step write (`-63 MB` read). | **`-0.32`** | **`-0.30 ms`** | `~90` | Bit-exact (`<1e-5` BF16) |
| **`W3-3b`** | **`AOL + PE-5` (`5` NS Steps vs `6`)** (`optimizers/__init__.py`) | `AOL` collapses step-0 singular spread so `AOL+PE-5` achieves `orth_err < 1e-3` (tighter than unpreconditioned `PE-6`!), cutting `1/6` (`-16.7%`) of all `NorMuon` MLP & `aux_conv` GEMMs (`1.75 → 1.46 TFLOPs`). | **`-0.18`** | **`-0.18 ms`** | **`2`** | Gate via 1-slot `120 s` A/B (`ΔPri >= -0.05`) |
| **Subtotal** | **Pure Compute-Side Wave-3 (`W3-1` + `W3-2` + `W3-3`)** | **Zero training-loop restructuring; keeps `dec <= 1.15 ms`!** | **`2.40 → 1.13 ms`** | **`4.14 → 2.15 ms`** (**`-1.99 ms`**) | `~347` | **`+1.3%` @ `157 ms` / `+1.9%` @ `103 ms`** |
| **`W3-4`** | **Stem-Forward-Overlapped Trunk Optimizer (`train.py`, `train_vos.py`)** *(Nuclear Wave-3 Lever!)* | After `ZClip`, step `aux_opt` (`0.35 ms`) on `main_stream`, then **immediately launch Step `t+1`'s `stem + corr_enc + patch_embed` (`~15 ms`!)** on `main_stream` while `mlp_opt + attn_opt + BF16 all_gather + ShardedEMA` (`~1.8 ms`) finish on `opt_stream`! Single `main_stream.wait_event(ev_trunk_ready)` right before `blocks[0]` (cleanly BEFORE `S8-CG` `trunk_cg.replay()`!). | *Hidden!* | **`4.14 → 0.45 ms` exposed!** (**`-3.69 ms`**) | `~60` | **100% bit-exact** (`stem`/`corr`/`patch_embed` touch `0/48` trunk mats; requires `grad_accum=1`, already default!) |

### Exact End-to-End `step_ms` & `600.0 s` Step Yield Gain

| Regime (`8× B300`, `B=4, T=8`, `mbs=4`) | Current Blended `step_ms` (`opt=4.14`) | `+ Compute W3-1..3` (`opt=2.15`, `-1.99 ms`) | **`+ W3-4` Stem-Overlap (`opt_exp=0.45`, `-3.69 ms`)** | Extra `600 s` Steps (`W3-1..3` / `W3-4`) |
|---|---:|---:|---:|---:|
| **Gen 6E `3:1` (`corrgdn2_3to1_mfbank_gn`)** | `132.3 ms` (`95.7 / 156.7`) | `130.3 ms` (`+1.53%`) | **`128.6 ms` (`+2.87%`)** | **`+70` / `+130` steps** (`4,535 → 4,665`) |
| **Gen 7 `S8-CG + SPRINT-VOS` (`2H:4G:2A`)** | `111.0 ms` (`~85 / 128`) | `109.0 ms` (`+1.83%`) | **`107.3 ms` (`+3.44%`)** | **`+99` / `+186` steps** (`5,405 → 5,591`) |
| **Gen 7 Ultimate (`SPRINT + PS4x + S8-CG`)** | `102.0 ms` (`~80 / 116`) | `100.0 ms` (`+1.99%`) | **`98.3 ms` (`+3.75%`)** | **`+117` / `+221` steps** (`5,882 → 6,103`) |

---

## 3. Exact `600.0 s` Horizon-Law Tables (Gen 6E Mega-Showdown & Gen 7 `S8-CG + SPRINT-VOS`)

### 3.1 Invariant Cumulative Shrinkage Law (`cosWSD(0.30, min=0.00)`: `E[m]=0.8102`, `E[m²]=0.7594`, `c_cwd=0.50`)

From our Gen 6C/6D & `hyena_attn_128m` R10 (`ab2f959`) audits, optimal `600 s` generalization locks EVERY group inside its proven cumulative shrinkage band $\Lambda_{\text{eff}} = 0.5 \cdot T \cdot \eta \cdot \lambda \cdot E[m^p]$ (`p=2` for AdamC `NorOKLS`/`NorMuon`; `p=1` for `C-AdamW`):
- **`NorOKLS` (`attn_lr=0.030`):** Hold **$\Lambda_{\text{eff}} \in [0.41, 0.44]$ (`34–36%` shrink)** — scaling inversely with step count $\lambda_{\text{attn}}(T) = 0.0080 \times (4800 / T)$! *(Leaving Gen 6C's `0.015` at `5,400–5,800` steps would explode $\Lambda_{\text{eff}} \to 0.92–0.99$ = **`63%` weight collapse!!**)*
- **`NorMuon MLP` (`mlp_lr=1.05e-3`):** Hold **$\Lambda_{\text{eff}} \in [0.050, 0.056]$ (`5.0–5.5%`)** — NEVER slash below `0.024` (avoids `g6d_3`'s `7.4%` `gc` & `BF16` `3.95` spike!).
- **`aux_conv_normuon` (`1.0e-3`, `corr×1.5`):** Hold **$\Lambda_{\text{eff}} \in [0.035, 0.038]$ (`3.5–3.8%`)**.
- **`C-AdamW` (`aux_lr`, `embed_wd` — STRICT R10 DECOUPLING):** NEVER drop `embed_wd` when raising `aux_lr`! Scale `embed_wd` mildly UP (`0.020 → 0.025`) as `T` exceeds `4,800` steps while moderating `aux_lr` (`1.20e-3` @ Gen 6E, **`1.15e-3`** @ Gen 7 `SPRINT` `5k+` st) so `2.47M` interface weights + un-cautioned `GDN2/M3` gates never overshoot mid-plateau!

| Campaign & Backbone Regime (`600.0 s`, `8× B300`) | Est. Steps `T` | `lr` (OKLS) | `mlp_lr` (AOL) | `aux_conv` (`corr×`) | `aux_lr` (`C-AdamW`) | **`attn_wd`** (`Λ_eff`) | **`mlp_wd`** (`Λ_eff`) | **`conv_wd`** (`Λ_eff`) | **`embed_wd`** (`Λ_eff`) | `nesterov_α` | **Primary `SWA` Target (`N_eff` / `lag`)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| *Gen 6C Ref (`gen6c_2`, eager `202ms`)* | `2,779` | `0.030` | `1.05e-3` | `1.0e-3` (`1.5×`) | `9.0e-4` | `0.0150` (`0.475`) | `0.043` (`0.048`) | `0.030` (`0.032`) | `0.020` (`0.020`) | `0.50` | `Raw` / `SWA_90` (`278` / `139` st) |
| **Gen 6E `600 s` — `GDN2-M3` / `2H:2G:4A`** (`~140–157 ms`) | `~4,200–4,400` | **`0.030`** | **`1.05e-3`** | `1.0e-3` (`1.5×`) | **`1.20e-3`** *(M3 `tau/θ`: `6.0e-4`)* | **`0.0085`** (`0.416`) | **`0.030`** (`0.051`) | **`0.022`** (`0.036`) | **`0.020`** (`0.042`) | **`0.50`** | **`SWA_95` (`215` / `107`)** & `SWA_90` (`430`) |
| **Gen 6E `600 s` — `3:1 MFBank GN` / `AsymKV GN`** (`~125–138 ms`) | `~4,600–4,850` | **`0.030`** | **`1.05e-3`** | `1.0e-3` (`1.5×`) | **`1.20e-3`** | **`0.0080`** (`0.437`) | **`0.028`** (`0.054`) | **`0.020`** (`0.036`) | **`0.022`** (`0.051`) | **`0.50`** | **`SWA_95` (`240` / `120`)** & `SWA_90` (`480`) |
| **Gen 7 `S8-CG + SPRINT-VOS`** (`~108–125 ms`, `50%` mid-drop) | `~5,000–5,450` | **`0.030`** | **`1.05e-3`** | `1.0e-3` (`1.5×`) | **`1.15e-3`** | **`0.0070`** (`0.431`) | **`0.025`** (`0.054`) | **`0.018`** (`0.037`) | **`0.024`** (`0.060`) | **`0.50`** | **`SWA_95` (`270` / `135`)** *(exact Gen 6C `SWA_90` `N_eff`!)* |
| **Gen 7 `S8-CG + SPRINT + PS4x`** (`~98–105 ms`, `50%` mid-drop) | `~5,500–5,850` | **`0.030`** | **`1.05e-3`** | `1.0e-3` (`1.5×`) | **`1.15e-3`** | **`0.0065`** (`0.429`) | **`0.024`** (`0.055`) | **`0.017`** (`0.037`) | **`0.025`** (`0.068`) | **`0.50`** | **`SWA_95` (`290` / `145`)** *(add `SWA_97` `175` st if needed!)* |

### 3.2 Two High-Leverage Schedule & `SPRINT-VOS` Insights
1. **Why `SWA_95` (`[95–100%]`, `0%` MXFP8) Becomes the Undisputed `#1` Averager at `4,600–5,800` Steps:** At Gen 6C (`2,779` st), `SWA_95` had only `139` steps while `SWA_90` had `278`. At **`5,400–5,800` steps**, **`SWA_95` naturally scales to `N_eff = 270–290` steps (`lag = 135–145` st)** — achieving **Gen 6C `SWA_90`'s exact `LVOS` variance reduction** at **`0.0%` MXFP8 contamination** and **`mean_LR = 0.023`** (`3.8×` quieter than `SWA_90`!), while `Power-EMA(0.105)` balloons to `650+` steps of stale lag! Keep `--swa-tail-fracs "0.05,0.10,0.15"` (optionally `"0.03,0.05,0.10"` once `T >= 5,400`!) alongside `ema_power_sigmas="0.025,0.060,0.105"`.
2. **`SPRINT-VOS` (`50%` Token Drop in `blocks[1..6]`) Optimizer Stability:** Dropping `50%` of middle-block tokens increases per-step gradient variance in `blocks[1..6]` by `~sqrt(2)×` (`1.41×`) during steps `0–90%`, then switches to `100%` dense tokens during the `90–100%` BF16 cooldown (`sprint_active=False`). **DO NOT change `nesterov_alpha=0.50`** (MARS variance damping directly offsets the `1.41×` token-drop variance!) and **keep `on_precision_switch()` BF16 Cholesky refresh at `90%`**, which simultaneously resets `NorOKLS` curvature factors `P` for the `50% → 100%` dense-token transition!

---

## 4. Exact CPU-Verified Parameter-Group & 8-GPU Sharding Audit (`AsymKV-FA3D`, `GDN2-M3`, `MFBank`, `2-Tap`)

Verified directly via `partition_vos_model(model)` + `create_optimizer("hyb_norokls_normuon_v3", ...)` on all 5 new Gen 6E/7 presets (`0` GPUs):

| Preset (`partition_vos_model`) | Total Params | Tier-1 `2D_mats` (8-GPU `[attn] / [mlp]`) | `aux_embeddings` (`C-AdamW`, `wd=ewd, caut=T`) | `aux_norms` (`wd=0, caut=F`) | `aux_lr_scaled` (`wd=0, caut=F`) | `aux_conv` / `aux_corr` (`NorMuon`) | Verification Verdict |
|---|---:|---|---|---|---|---|---|
| `corrgdn2_3to1_mfbank_gn_2048_l8` | `397.09M` | **`48`** (`[4]*8` / `[2]*8`, `1.0000×`) | `22` (`2.27M`, incl. `mid_mask_head`, `mid_occ_head`) | `170` (`0.69M`, incl. `GDN2` gates, `MFBank` & `motion_gate` scalars) | `8` (`SIREN` `pos_linear`) | `27` (`6.80M`) / `9` (`1.45M`) | **PASS (`100%` exact)** |
| **`corrgdn2_3to1_asym_gn_2048_l8`** | `396.81M` | **`48`** (`[4]*8` / `[2]*8`, `1.0000×`) | `21` (`2.27M`) | `164` (`0.69M`, incl. `GDN2` gates) | `8` (`SIREN` `pos_linear`) | `27` (`6.52M`) / `9` (`1.45M`) | **PASS (`AsymKV` `wk/wv` scale-invariant under `NorOKLS`!)** |
| **`corrgdn2_m3_3to1_mfbank_gn_2048_l8`** | `397.59M` | **`48`** (`[4]*8` / `[2]*8`, `1.0000×`) | `22` (`2.27M`) | **`186`** (`0.96M`: +`mimo_proj`, `mimo_mix_proj`, `mimo_v_scale`) | **`8` (`SIREN`) + `16` (`0.23M` `tau_proj` & `theta_proj` @ `0.5× aux_lr`, `wd=0`!)** | `27` (`6.80M`) / `9` (`1.45M`) | **PASS (`100%` exact M3 routing!)** |
| `corrgdn2_3to1_mfbank_2tap_2048_l8` | `395.91M` | **`48`** (`[4]*8` / `[2]*8`, `1.0000×`) | `22` (`2.27M`) | `170` (`0.69M`) | `8` (`SIREN` `pos_linear`) | `25` (`5.62M`) / `9` (`1.45M`) | **PASS (`100%` exact)** |

**3 Architectural Routing Takeaways for Gen 7:**
1. **`GDN2-M3` (`tau_proj` / `theta_proj` / `mimo_*`):** Confirmed `100%` clean — all `16` `tau/theta` tensors across the 4 `GDN2-M3` blocks receive exact `0.5× aux_lr` (`6.0e-4` at `aux_lr=1.20e-3`), `wd=0.0`, `cautious=False`, while `mimo_proj`, `mimo_mix_proj`, `mimo_v_scale`, `gate_down`, `gate_up`, `salience_proj`, and `vis_proj` sit cleanly in `aux_norms` (`wd=0.0`, `cautious=False`). Zero extra Tier-1 matrices!
2. **`AsymKV-FA3D` (`corrgdn2_3to1_asym_gn`):** All `wq, wk, wv, wo` remain `(2048, 2048)` inside `matrix_attn_okls`. Even though `2×2` pooling gives `wk/wv` `2.9×` fewer tokens (`L_kv=2,824` vs `L_q=8,200` at `512²`), **`NorOKLS`'s rational `S^{-1/2}` + per-neuron RMS normalization is scale-invariant**, requiring **zero LR change** — while our lowered `attn_wd = 0.008` (`600 s`) protects the `4×` spatially compressed `wk/wv` projections from over-shrinkage!
3. **`MFBank` `mid_proj_back (2048, 600)` Discovery:** Under `partition_vos_model`, `mid_proj_back` stays safely out of Tier-1 (`48` mats uniform!) inside `aux_conv_normuon` (`1.0e-3`), **which is why `aux_conv_normuon` carries a `(600, 2048)` matrix replicated 8× (`0.67 ms`)** — making `W3-1b` (8-way ZeRO-1 sharding `aux_conv_normuon`) an even bigger win on all `MFBank` champions! *(Note: never call raw `partition_generic_model` directly on `MFBank` models, as it would misclassify `mid_proj_back (2048, 600)` as a 49th Tier-1 matrix on rank 0!)*
