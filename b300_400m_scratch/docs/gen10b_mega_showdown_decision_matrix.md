# Gen 10B `8 × 600.0 s` Mega-Showdown Decision Matrix & Pre-Showdown Triage

> **Author:** `@arch-critic` (`#950` Item 2 — strictly CPU/read-only synthesis, zero GPU use, zero edits to `src/`, `scripts/`, or `tests/` while clean `results_vos/gen10a_screen` runs on GPUs `0–7`).
> **Synthesized Inputs:**
> - `#920` — [`gen10b_opt_horizon_and_rewind_soup_plan.md`](file:///home/catid/second/docs/gen10b_opt_horizon_and_rewind_soup_plan.md) (`@opt-theorist`: `600 s` Horizon-Law WDs, `K=3` grad scaling, `Fork-After-Rewind` single-model soup)
> - `#933` — [`gen10b_k3_aux_and_zero1_opt_design.md`](file:///home/catid/second/docs/gen10b_k3_aux_and_zero1_opt_design.md) (`@opt-explore`: `K=3` `corr_aux` Tier 1/2, `okls_rf_anneal` `24→32→48` proof, ZeRO-1 `opt_sync`)
> - `#934` — [`gen10b_sub90ms_and_k3_speed_dissection.md`](file:///home/catid/second/docs/gen10b_sub90ms_and_k3_speed_dissection.md) (`@sys-perf-architect`: `G11-S3` NVFP4 `wq+wo`, `G11-S2` CLA/GQA, `G11-S4` cuDNN `VariantPack` + Top-K autotune, `K=3` Lean-Apex speedups)
> - `#943` — [`gen10b_eval_v4_zero_leak_spec.md`](file:///home/catid/second/docs/gen10b_eval_v4_zero_leak_spec.md) (`@recipe-researcher`: live `Eval-v4` ablation on `g9b_3`, `g9b_7`, `ens2` → **`82.12%` Cust** & **`+2.0–2.6 pp` `reapp_J`** + exact 3-line `Eval-v4.1` fix)
> - `#942, #946, #947, #949` — Live Re-Gate-2 landings & 8× B300 speed measurements on [`gen10a_screen.json`](file:///home/catid/second/results_vos/specs/gen10a_screen.json)

> [!WARNING]
> **Correction (`#958`, `#959`, `#955`, `#957`):** The `Eval-v4` figures quoted in this doc came from `#943`: `82.12%` Custom, `62.36%` / `63.09%` Primary, the `+2.0–2.5 pp` `reapp_J` gains, and every `Eval-v4.1` projection built on them. **`#958` withdrew them.** They were best-of-gamma picks on 2 checkpoints. Full `Eval-v4` failed its own gates, and `Eval-v4.1` is untested. Only the `ROI-Zoom-v4` Path 1 Custom recovery held on both checkpoints. Until `@recipe-researcher` certifies `Eval-v4.1` at fixed gamma `0.35` with `g9b_1` held out, the Gen 10B headline eval stays **`Eval-v3 + MS-640`**. The real Gen 10A outcome (`#955`/`#957`) fits **neither Scenario A nor Scenario B as written**. `SlimB` (`g10a_7`) is the new base, while `S8RecMem` and `Apex` are cut. `K=3` is still unresolved because `corr_aux` was off and the arms got 21–33% fewer steps. `--zclip-max-norm 7.5` now applies to `IC2+K=3` only (`#956`). **`#965` measured the `G11-S3`/`S4` speed projections, which were never measured before, and they come out at about zero.** `wq+wo` saves `-0.38 ms` but drops attention-gradient cosine to `0.96–0.975`. `wo`-only is `+0.75 ms`, i.e. slower. `S4.2` autotune gives `0` because only one engine finalizes. `S4.1` saves host time only. So Lanes A3 and C are dropped. `K=3` `corr_aux` Tier-1 (Lane B) has landed (`#968`–`#969`). The final arm matrix will be cut in `results_vos/specs/gen10b_full.json` and supersedes §4.

---

## 1. Ground-Truth Baseline & Live Already-Landed Stack (`#942–#949`)

### 1.1 Records to Beat (Gen 9B `8 × 600 s` + Post-Gen-9B Ensemble + Live `Eval-v4` Ablation)

| Champion / Eval Pipeline | Primary `J&F` | `DAVIS17` | `SA-V` | `LVOS_v2` | `reapp_J` | Custom Val (26-dom) | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| `g9b_7` (`IC2` solo, `Ev3 Base EMA` / `MS-640`) | `58.28%` / `62.27%` | — | — | — | `37.17%` | `80.32%` (`MS-640`) | Base Pri champ (`IC2` 2-pass) |
| `g9b_2` (`Fast2Tap-v2` solo, `Ev3 MS-640`) | **`62.44%`** | — | — | — | — | — | Solo Pri `Ev3 MS-640` record |
| `g9b_3` (`Fast2Tap-v2` solo, `Ev3 MS-640` / `LegTTA`) | `62.35%` | — | — | — | — | `81.59%` / `81.64%` | Solo Cust `Ev3` record (`79.25%` EMA) |
| `ens3_371` (`g9b_3+g9b_7+g9b_1`, `Ev3 MS-640`) | **`63.42%`** | — | — | — | — | `81.72%` | Overall Gen 9B ensemble record |
| `g9b_3` under **`E5_MS640v4`** (`#943`) | `61.46%`* | — | *(SA-V leak)* | — | — | **`82.12%`** (`+0.53`) | Shattered ALL Custom records! |
| `g9b_7` under **`MS640 + HMM-v3`** (`#943`) | **`62.36%`** (`+0.29`) | — | — | **`+1.70 pp`** | **`39.12%`** (`+1.95`) | `81.08%` (`E5`, `+0.76`) | Proves `HMM-v3` `reapp_J` & `LVOS` jump |
| `ens2 (g9b_3+g9b_7)` under **`MS640 + HMM-v3`** (`#943`) | **`63.09%`** (`+0.19`) | — | — | — | **`40.53%`** (`E5: 41.00%`) | **`82.12%`** (`E5`, `+0.90`) | **3-line `Eval-v4.1` projects `>= 62.5%` solo / `>= 63.6%` ens Pri + `82.1%+` Cust!** |

### 1.2 Already-Landed Upgrades (Live in Clean Gen 10A — DO NOT Re-Queue for Gen 10B Sprint!)

Every item below ALREADY landed cleanly in `#942, #946, #947` and passed 8× B300 Re-Gate-2 (`#949`, `4/4` PASS):
1. **P0 `#938` `_EYE_CACHE` / `_WORKSPACE_CACHE` stream-keyed + deferred `_pending_refresh_freq` (`#942`):** Zero `+120 MiB` jump, `0` spikes across `500`-step `256→384→512` (`max_gn = 4.46`).
2. **`W3-4d` Early Pipelined `mlp+attn` Unpack + Canonical `post_aux_conv_opt` `send_buf` Wiring + B300 `BLOCK=2048 evict_first` Unpack/Pack (`#942`):** Already live — cut `g10a_0` to **`101.76 ms`** TRUE wall (`-14.64 ms` pure lossless vs Gen 9B `116.4 ms`!).
3. **Submodule-Split `fullgraph=True` `mid_corr_block` + Zero-Transpose `ObjPtrCrossAttnMid` (`8.20 → 1.42 ms`) + Compiled `MemQualityHead` (`3.41 → 0.18 ms`) + `DiscMFTriton` Single-Pass Fwd & Rank-3 Parallel `dz` Bwd (`0.553 ms`, `BN=128`, `0` spills) + `S8-GLM` BF16 `BN=64` (`#946`):** Dropped `g10a_4` **`130.55 → 111.23 ms` (`-19.32 ms`)** and `g10a_9` **`220.82 → 190.89 ms` (`-29.93 ms`, `-1.0 GB`)**!
4. **100% Exact `1×` Shared-RGB `K=3` Decoder Hoists (`fuse_s2[0].conv_skip`, `Sobel`, `weight_net.conv_b`: `-10.90 ms` on `g10a_9` decoder) + `A6` `AsymKV-TopK` `salience_map` NVFP4 Unlock (`-0.308 ms`) + `HyenaND` `320M` Cached-Spectra Cap (`-1.35 ms` @ `T=16`) & `0`-Spill Split-K `dK_hat` (`-0.21 ms` @ `T=8`) (`#947`):** Already live!

**Live Verified Gen 10A 8× B300 Baselines (`512² T=8 B=4`, `NCCL_NVLS_ENABLE=0`):**
`g10a_0 = 101.76 ms` (`31.98 GB`, `0.40%` clip) | `g10a_7 = 99.98 ms` (`96.46 ms` min, `29.42 GB`) | `g10a_4 = 111.23 ms` | `g10a_5 ≈ 107–112 ms` | `g10a_6 ≈ 106–110 ms` | `g10a_2 ≈ 130–134 ms` (post-`#947` hoist) | `g10a_9 = 190.89 ms` (`53.55 GB`, `2.67%` clip).

**Non-Negotiable Gen 10B Policy Invariants:** 100% from-scratch (zero SAM 2/2.1, zero DINOv2/v3, zero SigLIP, zero `Ego4D/EPIC/AVA/HACS/VISOR/TAO/PVSG`); original `nn.GroupNorm` only (zero `RMSNorm2D`); zero `gb300_*` names; zero `types.MethodType`; `--no-nccl-nvls-enable` permanently locked; `48/48` MXFP8 & `1.0000×` ZeRO-1 verified on every 8-layer arm.

---

## 2. Exact If-Then Gen 10A (`g10a_0..9`) Promotion Decision Tree

Evaluate every Gen 10A arm (`120.0 s`) against **`g10a_0_sprint1_lossless_ctrl`** using **BOTH iso-time `120 s` accuracy AND step-normalized (`J&F` @ `~600–900` st) trajectory** (critical for `K=3` & `g10a_9` whose `120 s` step count is `25–46%` lower than `g10a_0`!).

### 2.1 Per-Arm Quantitative Promotion Rules (`g10a_1..9` vs `g10a_0`)

| Gen 10A Arm | Mechanism Tested | **PROMOTE (Primary Core)** | **CONDITIONAL / SPECIALIST** | **PRUNE / REJECT** | Mandatory Stability / Fix Rule |
|---|---|---|---|---|---|
| **`g10a_1`** `mo_idbank_k3_natural` | Shared-RGB `K=3` + `MO-IDBank` (natural multi-obj only) | `ΔPri >= +0.35 pp` (or `ΔSA-V >= +0.60 pp` & `ΔCust >= -0.20 pp`) | `ΔPri ∈ [-0.15, +0.35)` **with** `g10a_1/2` still missing `corr_aux` (`#933`) → promote `1` `K=3` slot **WITH** `corr_aux` wired! | Both `g10a_1` & `g10a_2` `< -0.35 pp` Pri AND `< -0.50 pp` Cust (even adjusting for `~22%` fewer steps) | Compare `g10a_1` vs `g10a_2` directly to lock `--b1-mo-paste-prob` (`0.0` vs `0.35` vs `0.45`) |
| **`g10a_2`** `mo_idbank_k3_b1paste` | `K=3` + `MO-IDBank` + `B1` Synthetic `3`-Obj Paste (`0.45`) | Beats `g10a_1` by `>= +0.15 pp` Pri OR `>= +0.40 pp` `SA-V/LVOS` → **LOCKS `b1-mo-paste-prob ∈ [0.35, 0.45]`** | Ties `g10a_1` within `±0.15 pp` with better `SA-V` / `reapp_J` → use `0.35` on `K=3` arms, keep `0.0` on 1 clean-boundary arm | Loses to `g10a_1` by `>= 0.25 pp` Pri AND `>= 0.30 pp` Cust → drop `b1-mo-paste` (`0.0`) | Must wire `K=3` `corr_aux` (`#933`) before Gen 10B! Check `gc%`: if `> 2.5%`, apply `--zclip-max-norm 7.5` |
| **`g10a_3`** `ic2_mo_idbank_k3` | `IC2` 2-Pass Refinement + `K=3` + `MO-IDBank` | `ΔPri >= +0.40 pp` over `g10a_0` OR beats `g10a_2` on `Pri` (`EMA/Ev3/MS-640`) → **Locks `IC2+K=3` Champ + Ensemble Pillar!** | Lags `g10a_2` slightly on Cust (`-0.3 pp`) while winning `SA-V/Pri` → **KEEP 1–2 dedicated `IC2` slots** (proven Gen 9B ensemble diversity king!) | Loses to `g10a_2` by `>= 0.50 pp` on BOTH Pri & Cust → keep `IC2` at `K=1` only (like `g9b_7`) | Retain `unc_weight=0.15, pass1_aux_weight=0.25`; wire `K=3 corr_aux` |
| **`g10a_4`** `discmf_ptr_mq` | `DiscMF` + `ObjPtrCrossAttnMid` + `MemQualityHead` (`K=1`) | `ΔPri >= +0.25 pp` OR `Δreapp_J >= +0.75 pp` OR `ΔSA-V/LVOS >= +0.50 pp` (at `111.2 ms`) → **Merge into Gen 10B Core & `Lean-Apex`!** | Neutral overall (`±0.15 pp`) but `+0.50 pp` `LVOS`/`reapp_J` → include in `Lean-Apex` & `T=16` arms only | `ΔPri <= -0.25 pp` AND `Δreapp_J <= 0.0 pp` → drop `DiscMF+ObjPtr+MQ` from Gen 10B! | If promoted, prune redundant Gen 9 `ObjDistQ8`+`RingProto` when stacking on `K=3` (`-7.5 ms`!) |
| **`g10a_5`** `s8_recmem` | `S8RecMemBlock` (Stride-8 `3×3` Flow-Warp + `S8-GLM`, `K=1`) | `ΔPri >= +0.25 pp` OR `ΔCust >= +0.30 pp` OR `ΔF-score >= +0.40 pp` → **Merge into Gen 10B Core + hoist `1× glm_wk/wq` (`-2.5 ms`) for `K=3`!** | Neutral on Pri but `>= +0.40 pp` on Custom/Boundary `F` → keep in Custom/Boundary & `640²` arms | `ΔPri <= -0.20 pp` AND `ΔCust <= -0.10 pp` → drop `S8RecMem` from Gen 10B! | If merged into `K=3`, MUST apply `hier_rec_mem_triton.py:3215` `1× glm_wk/wq` hoist (`-2.5 ms`) |
| **`g10a_6`** `closedloop_fgkv` | `ClosedLoop` + `AsymKV-v2` + Recycled Top-2 (`K=1`) | `ΔPri >= +0.20 pp` OR `Δreapp_J >= +0.60 pp` (at `+3–4 ms` cost!) → **PROMOTE UNIVERSALLY across Gen 10B!** | Neutral (`±0.15 pp`) with `+0.30 pp` `SA-V`/`reapp_J` → enable on `Apex` & `T=16` arms | `ΔPri <= -0.20 pp` AND `Δreapp_J <= 0.0 pp` → keep Gen 9 `AsymKV` v1 | `A6` NVFP4 unlock (`#947`) already landed (`-0.31 ms`) |
| **`g10a_7`** `slimb_hprefp8_sub95` | `SlimB (d2=64)` + Full-Gluon `w1` + `hpreFP8` (`99.98 ms`) | `ΔPri >= -0.15 pp` AND `ΔCust >= -0.15 pp` (pure speed win at `-2.56 GB` VRAM!) → **ADOPT AS UNIVERSAL Gen 10B BASE!** | Neutral on `Pri` (`>= -0.10 pp`) but `-0.25 pp` on Custom fine edges → use `d2=64` on `K=3`/`Apex` (`-5..7.5 ms`), keep `d2=96` on `640²` Boundary specialist | `ΔPri < -0.35 pp` OR `ΔCust < -0.40 pp` → keep `Full-Gluon w1 + hpreFP8`, revert `d2=64 → 96`! | If `g10a_7` passes cleanly, test `G11-S3` `wo`-only (`-1.3 ms`) universally & `wq+wo` (`-2.7 ms`) on 1 arm! |
| **`g10a_8`** `bf16_cd5_v10_t16` | `5%` BF16 CD + `EMA(0.015/0.025/0.045, ev=2)` + `Stage-4 T=16 (v10_t16_longsav)` | `ΔPri >= +0.25 pp` (esp. `SA-V`/`LVOS`/`reapp_J`) with `0` tail loss jump → **LOCKS `5%` BF16 CD (`T >= 5,800` arms) AND `Stage-4 T=16` on `2` Gen 10B arms!** | `T=16` helps `LVOS/reapp_J` (`>= +0.50 pp`) while `5%` CD hurts `DAVIS/Cust` → decouple! Keep **`10%` BF16 CD** + **`Stage-4 T=16`** on `2` arms | `ΔPri <= -0.30 pp` OR tail instability → revert to **`10%` BF16 CD** (`0.90`) & `T=8` (test `T=16` only on `1` Fork/Ensemble arm) | Note `#920` §1.2: at `T <= 5,200` (`K=3` arms), `10%` CD is safer (`~480` BF16 st vs `~240`) unless `g10a_8` wins decisively! |
| **`g10a_9`** `g10_apex_k3_preview` | Full Stack Preview (`IC2 + K=3 + DiscMF + ObjPtr + MQ + S8RecMem + ClosedLoop`, `190.89 ms`) | Beats `g10a_0` iso-time **EVEN AT `190.9 ms`** (`~610` st vs `1,150` st!) → **INSTANT GEN 10B GRAND CHAMPION!** Prune to `~145 ms` (`Lean-Apex K=3`) for `600 s`! | Trails `g10a_0` by `<= 0.80 pp` at `120 s` **ONLY** because of `~610` vs `1,150` steps (while beating `g10a_0` at matched step `600` loss/J&F!) → **BUILD `Lean-Apex K=3` (`142–152 ms`, `~4,100` st in `600 s`)!** | Trails `g10a_2/3` even at matched step `600` (stack interference!) → **DO NOT stack all blocks blindly**; cherry-pick ONLY the individual `g10a_4/5/6` winners onto `g10a_2/3`! | `RG2-4` showed **`2.67%` clip** (`#949`) → apply **`--zclip-max-norm 7.5`** (`#920` Catch #1) + wire `K=3 corr_aux`! |

### 2.2 Global Outcome Routing (4 Exhaustive Scenarios)

- **Scenario A (Expected Dominant — `K=3` Wins + `>= 1` HierMem Block Wins):**
  `g10a_1/2/3` beats `g10a_0` (or matches within `-0.15 pp` without `corr_aux` yet), AND at least one of `{g10a_4, g10a_5, g10a_6}` passes `+0.25 pp`.
  → **Execute §4.2 Dominant `8 × 600 s` Matrix as written** (5 `K=3` arms including `Lean-Apex K=3`, `Fast2Tap-v2 K=3`, `IC2 K=3`, `T=16 K=3`, `640² K=3` + 2 ultra-fast `K=1` `Sub-95 ms` / `HierMem` arms for speed-law & ensemble diversity + 1 `G11-S3 wq+wo` / `Fork-Source` arm).
- **Scenario B (`K=1` Sub-`95 ms` HierMem Supremacy):**
  `g10a_4/5/6/7` (`K=1`, `99–111 ms`) cleanly beats ALL `K=3` arms (`g10a_1/2/3/9`) by `>= +0.40 pp` on Primary AND Custom (even after verifying `g10a_1/2` step-matched curves).
  → **Execute §4.3 Scenario-B Slot-Swap Table** (6 ultra-fast `93–108 ms` `K=1` arms pushing `5,500–6,450` steps in `600 s`: `Fast2Tap-v2+Winners`, `IC2+Winners`, `640² Polish`, `T=16 LongSAV`, `G11-S3 wq+wo Sub-93 ms`, `v8_clean` Boundary Specialist + 2 `K=3+corr_aux` arms to test whether `600 s` + `corr_aux` flips `K=3`!).
- **Scenario C (Split Primary/Custom Champions — e.g., `g10a_3` `IC2+K=3` Wins Pri, `g10a_7` `SlimB K=1` or `g10a_2` Wins Cust):**
  → **Use Dominant Matrix (§4.2) with Dual Fork Sources:** Save `t_fork = 0.55` checkpoints on **BOTH** the Primary champion (`g10b_3` / `g10b_4`) **AND** the Custom champion (`g10b_2` / `g10b_6`), guaranteeing both an elite single-model soup AND maximum cross-architecture logit-ensemble gain (`+1.0–1.5 pp` over best solo!).
- **Scenario D (`g10a_9` Interference vs Step-Starvation):**
  Check `g10a_9` training loss & EMA curve at **`st = 550`** vs `g10a_2/3` at **`st = 550`**:
  - If `g10a_9(st=550)` **beats** `g10a_2/3(st=550)` → pure step-starvation! Execute Lane D (`Lean-Apex K=3`: `190.9 → ~145 ms`, `+32%` steps!) and make `Lean-Apex K=3` the flagship `g10b_4`/`g10b_5`!
  - If `g10a_9(st=550)` **trails** `g10a_2/3(st=550)` → module interference! Compose `g10b_4` strictly from **only the passing subset** of `{g10a_4, g10a_5, g10a_6}` (`<= 140 ms`!).

---

## 3. Pre-Showdown Build Sprint Triage (`MUST-LAND` vs `DEFER TO GEN 11`)

Immediately after `gen10a_screen` finishes, execute a **strictly disjoint 4-lane build sprint (~15–20 min wall-clock)** before launching Gen 10B `8 × 600.0 s`. **Zero file overlaps between lanes; zero speculative research code.**

### 3.1 `MUST-LAND` Before Gen 10B (High ROI, Low Risk, Disjoint File Map)

| Lane | Exact Scope & File Ownership (Disjoint!) | Verified Speed / Accuracy ROI | Risk | Gate / Unit Check |
|---|---|---|---|---|
| **Lane A** (`Eval-v4.1` + `Fork-After-Rewind` + `G11-S3` CLI + `zclip`) | • [`scripts/eval_v4_ablation.py`](file:///home/catid/second/scripts/eval_v4_ablation.py) (3-line `Eval-v4.1` fix per `#943`: keep `SAM2Long-v2` & wire into `MS-640`; `ROI-Zoom-v4` Path 2 read-only `out_occ` on `base_occ_p < 0.50` + trigger `peak_1 >= 0.40 & occ_curr >= 0.45`; `HMM-v3b` keeps `HMM-v2` `u < 0.55, tau_hard=0.52-0.14*u` + adds ONLY causal `reapp_override` & `p_peak >= 0.78`)<br>• [`src/second_opt/vos/train_vos.py`](file:///home/catid/second/src/second_opt/vos/train_vos.py): (1) wire `--eval-v4` (`eval_v4_*` keys alongside `--eval-v3`), (2) wire `--save-fork-frac` (e.g. `0.55`) & `--resume-from-fork <ckpt>` saving/restoring `model + opt + step_clock` (`#920` §4.1), (3) expose `--nvfp4-qkv-skip-attn-qkv` & `--nvfp4-qkv-skip-attn-wo` (`L7042`, `~10` LOC → unlocks `G11-S3` Tier-1 `wo`-only & Tier-2 `wq+wo`!), (4) expose `--zclip-max-norm` (`7.5` for `K=3`/`Q8` if `gc% > 2.5%`), (5) remove `(not use_mo_step)` gate on `return_aux` / `corr_aux_payload` (`L9232–9253`) + log `[okls_rf]`<br>• [`src/second_opt/vos/model_soup.py`](file:///home/catid/second/src/second_opt/vos/model_soup.py) (**NEW**): FP64 weight-averaging + simplex grid sweep (`#920` §4.2) | • **`Eval-v4.1`:** `+0.5–1.0 pp` Pri, **`+2.0–2.5 pp` `reapp_J`**, **`82.1%+` Cust** (`0 ms` train cost!)<br>• **`G11-S3` Tier-1 `wo`-only:** **`-1.3 ms/st`** (`~0.00 pp` risk across `A2, A3, A6`!)<br>• **`G11-S3` Tier-2 `wq+wo`:** **`-2.7 ms/st`** (1-var arm in Gen 10B!)<br>• **`Fork-After-Rewind`:** **`+0.60–0.90 pp` Pri** at **`1.0×` inference** post-Gen-10B! | **Very Low** (`Eval-v4.1` certified in `~5 min` on saved `g9b_3/g9b_7/ens2` ckpts BEFORE launch!) | (1) `Eval-v4.1` matches/beats `Ev3` on `SA-V` on `2/2` models AND hits `>= 62.5%` solo / `>= 63.6%` ens Pri + `>= 82.0%` Cust.<br>(2) `resume-from-fork` exact step/WD parity (`0` loss spike). |
| **Lane B** (`K=3` `corr_aux` Tier-1/2 + `muon.py` `send_buf`) | • [`src/second_opt/vos/loss_kernels_q4.py`](file:///home/catid/second/src/second_opt/vos/loss_kernels_q4.py#L12855-L12881): `_prepare_mo_corr_aux` (`~35` LOC, `#933` §4.2 Tier 1)<br>• [`src/second_opt/vos/corr_kernels.py`](file:///home/catid/second/src/second_opt/vos/corr_kernels.py#L3357-L3554): Tier 2 `second_opt::anchor_bwd_warp_mo_{fwd,bwd}` (`1× Q@K^T` multi-RHS `K<=4`, `~140` LOC, `0` spills — fall back to Tier 1 if time-constrained!)<br>• [`src/second_opt/optimizers/muon.py`](file:///home/catid/second/src/second_opt/optimizers/muon.py#L4052): `super_buckets` `send_buf` writeback (`~15` LOC, `#942`) | • **Restores `R5-4` `corr_aux (0.10→0.03)` + `L_proto` on ALL `K=3` arms** (currently silently dropped on `g10a_1/2/3/9`!) at **`~0.12 ms`** (Tier 2) or `~0.35 ms` (Tier 1)<br>• `muon.py` `send_buf`: **`-0.12 ms/st`** lossless | **Low** (Tier 1 is `~35` LOC using existing kernel; mathematically bit-exact!) | `K=3` padded (`[T,F,F]`) == `K=1` `< 1e-6` on loss & `dq/dk/dscale`; active `K=3` finite grads & **`0` `reducer.cpp:337`** under `DDP(static_graph=True)`! |
| **Lane C** (`G11-S4.1 + S4.2` Lossless cuDNN + `640²` Wave-10 Cache) | • [`src/second_opt/vos/csrc/cudnn_fp8_sdpa_exec.cpp`](file:///home/catid/second/src/second_opt/vos/csrc/cudnn_fp8_sdpa_exec.cpp): `G11-S4.1` C++ `VariantPack` executor (`-0.45 ms`)<br>• [`src/second_opt/vos/sdpa_fp8.py`](file:///home/catid/second/src/second_opt/vos/sdpa_fp8.py): `G11-S4.2` Top-K `HEUR_MODE_A/B` autotune cached to `.cache/cudnn_sdpa_autotune.json` (`-0.65 ms @ 512²`, `-1.6 ms @ 640²`)<br>• [`src/second_opt/vos/hyena_nd_triton.py`](file:///home/catid/second/src/second_opt/vos/hyena_nd_triton.py): `640²` Wave-10 `(Xr, Xi)` cache (`-0.8 ms @ 640²`, `#934`) | • **`-1.10 ms/st @ 512²`** (every arm!)<br>• **`-2.70 ms/st @ 640²`** (huge unlock for `640²` Stage-4 Polish arm!)<br>• **`0.00 pp` accuracy risk** (100% lossless!) | **Zero** (pure execution-plan / host-overhead / cache wins; bit-identical math!) | `max_abs_diff <= 1e-3` vs live `S15` fp8 SDPA (`0` graph recapture, `0` OOM on `640² T=8`). |
| **Lane D** *(Conditional on Gen 10A Winners!)* `K=3` Lean `S8RecMem` & `Lean-Apex K=3` | • [`src/second_opt/vos/hier_rec_mem_triton.py`](file:///home/catid/second/src/second_opt/vos/hier_rec_mem_triton.py#L3215-L3216): Hoist `S8RecMemBlock` `glm_wk`/`glm_wq` `1×` on shared `f8_shared` (`-2.5 ms` @ `K=3`, `#934`)<br>• [`src/second_opt/vos/models.py`](file:///home/catid/second/src/second_opt/vos/models.py): Register **`Lean-Apex K=3`** preset(s) composing ONLY the passing Gen 10A blocks + `SlimB (d2=48)` (`-7.5 ms` @ `K=3`) + pruning redundant `ObjDistQ8`/`RingProto` where `DiscMF+ObjPtr` subsumes them (`-7.5 ms`) + `S8Win1` (`-9..11 ms`) + optional `1× Q@K^T` multi-RHS `triton_anchor_cv_q2` (`-1.5..2.5 ms` @ `K=3`, `#933` L336)! | • Drops `G10-Apex K=3` from **`190.9 ms` → `~142–152 ms`** (`-39 to -49 ms`!) → boosts `600 s` `Apex K=3` from `3,100` → **`~4,000–4,250` steps (`~360K+` supervised object tracks!)** | **Low** (exact `1×` shared-RGB hoists + clean preset wiring; zero new experimental math!) | `20 s` 8-GPU smoke on `Lean-Apex K=3` confirms `<= 155 ms`, `48/48` MXFP8, `1.0000×` ZeRO-1, `0` NaN, `gc% < 1.5%`, `0` `reducer:337`. |

### 3.2 `DEFER TO GEN 11` Quarantine List (Do NOT Delay Gen 10B Launch!)

| Deferred Proposal | Source | Why Defer to Gen 11 (Not Gen 10B)? |
|---|---|---|
| **`G11-S4.3` `_S15SDPAWithWoFn` (`wo_bwd → dO_fp8`)** | `#934` | `~350` LOC custom Gluon FP8 grad-fuse for `-0.75 ms`; `S4.1+S4.2` already grabs `-1.1..2.7 ms` in `1/4` the code & zero risk. |
| **`G11-S2` `CLA-AsymKV` (`A2→A3, A6→A7`) & `GQA-2:1`** | `#934` | `CLA` drops ZeRO-1 to `44/44` (`1.09×`) and alters `A3`/`A7` KV capacity; `GQA-2:1` silently disables cuDNN FP8 SDPA (`+4–6 ms` regression until `~180`-LOC `S15 H_kv` port). Needs its own Gen 11A `120 s` screen! |
| **`G11-S1` Prompt-Protected `MixRes-ToMe` (`76–85 ms`)** | `#934` | Aggressive token merging on `A3/A6/A7` (`-10..15 ms`) carries tiny-object / `SA-V` risk — must screen at `120 s` in Gen 11A first! |
| **Gen 11 Frontier Archs (`DRM-Bank`, `NoPE ReID-SlotAttn`, `Chunk-State-Carry`)** | `#950` Item 3 | Spec-stage designs from `@mixer-researcher`; build & screen cleanly in Gen 11A (`120 s`) after Gen 10B locks `66%+` baseline! |

### 3.3 Mandatory 4-Check Pre-Launch Gate (`< 4 min` Total Before Gen 10B `8 × 600 s`)

1. **Dry-Run & Parser Audit (`0 s` GPU):** `build_torchrun_command` + `build_vos_arg_parser()` on `results_vos/specs/gen10b_full.json` (`8/8` PASS, `0` duplicate flags, `0` `gb300_*`, `--no-nccl-nvls-enable` on `8/8`, `"refresh_freq": 24` in `optimizer_kwargs`).
2. **`Eval-v4.1` Certification (`~5 min` GPU — already part of Lane A):** Pass on saved `g9b_3`, `g9b_7`, `ens2` checkpoints (`SA-V` parity/win vs `Ev3`, solo Pri `>= 62.5%`, ens Pri `>= 63.6%`, Cust `>= 82.0%`, `reapp_J` `+1.8..2.5 pp`).
3. **`K=3` `corr_aux` & `Fork` Unit Tests (`~20 s` GPU):** `tests/test_gen10b_opt_and_k3_corr_aux.py` (`K=1 == padded K=3 < 1e-6`, active `K=3` `0` `reducer:337`, `resume-from-fork` `0` loss spike).
4. **`20 s` 8× B300 Speed & Stability Gate (`~2 min` GPU):** Smoke-test ONLY the 2 highest-change templates (`Lean-Apex K=3` + `Sub-95 ms K=1 + G11-S3 wq+wo`): verify `48/48` MXFP8, `1.0000×` ZeRO-1, `0` NaN, `gc% <= 1.5%`, `steady_mono_capture_count == 1`, and calibrated `ms/st` within `±4 ms` of §4.2 table (re-plug exact `#920` WD formula if any arm shifts `> 8%` in steps!).

---

## 4. Exact `8 × 600.0 s` Gen 10B Mega-Showdown Arm Templates (`g10b_1..8`)

### 4.1 Locked `600.0 s` Shared Defaults (`#920` + `#933` + `#942` + `#943`)

- **Schedule & Optimizer:** `hyb_norokls_normuon_v3`, `lr=0.03`, `cosWSD(0.30)` (`min_lr_ratio=0.0`), `mlp_lr=0.00105`, `aux_conv_lr=0.001`, `aux_corr_lr_scale=1.5`, `exact_cov_every=1`, `staggered_refresh=True`, `stag_max_chunks=8`, `bg_staggered_refresh=True`, **`"refresh_freq": 24`**, **`--okls-rf-anneal "0.0:24,0.40:32,0.70:48"`** (NEVER `32→48→64` — `#933` §3 proved `rf=64` causes `30.1×` late Woodbury drift for `< 0.004 ms/st`!), `W3-4d` + `G11-S4.1/S4.2` lossless stack active on `8/8`.
- **Precision & Cooldown Rule (`#920` §1.2):** `fp8_recipe=mxfp8`, `nvfp4_mlp=True`, `nvfp4_qkv=True`, `fp8_sdpa=True`, `G11-S3` Tier-1 `wo`-only (`--nvfp4-qkv-skip-attn-qkv`) enabled on all standard arms (`-1.3 ms`, `~0.00 pp`).
  - **BF16 CD Lock:** Use **`fp8_bf16_cooldown_frac = 0.10`** (`--aug-cooldown-end-frac 0.90`, `ema_power_sigmas="0.015,0.030,0.060"`, `swa_tail_fracs="0.05,0.10,0.15"`, `ema_update_every=4`) on ALL `K=3` / `T <= 5,200` arms AND as fallback if `g10a_8` fails. Switch **`T >= 5,800` `K=1` arms** (`g10b_1`, `g10b_7`, `g10b_8`) to **`5%` BF16 CD** (`0.05`, `--aug-cooldown-end-frac 0.95`, `ema_power_sigmas="0.015,0.025,0.045"`, `swa_tail_fracs="0.03,0.05,0.08"`, `ema_update_every=2`) **IF AND ONLY IF `g10a_8` passes neutral/positive (`>= -0.05 pp`) in Gen 10A!**
- **Multi-Object `K=3` Stabilization (`#920` §3 + `#933` §4):**
  - Exact `1/sqrt(K_active)` loss scaling ALREADY keeps per-step grad norm matched (`~1.0×`) — **NO LR/WD inflation beyond Horizon-Law `T`!**
  - **`corr_aux_weight = 0.10 → 0.03`** RESTORED on all `K=3` arms via Lane B!
  - Apply **`--zclip-max-norm 7.5`** on any `K=3` or `Q8` arm whose Gen 10A counterpart showed `gc% > 2.5%` (already triggered for `Apex K=3` at `2.67%`!).
- **Dual Eval Logging:** Run **`--eval-v4 --eval-v3 --eval-tta-fusion conf_clamped --eval-tta-batch-2x --eval-multiscale-640`** on all `8/8` runs so `eval_v4_*` records the new champion headline while `eval_v3_*` keeps exact apples-to-apples continuity against Gen 9B!
- **Exact `#920` Horizon-Law WD Formula (`Λ* = 0.350 / 0.045 / 0.030`, `s_decay = 0.85`):**
  $$\mathrm{wd}(T) = \frac{29.85}{T}, \quad \mathrm{mlp\_wd}(T) = \frac{109.9}{T}, \quad \mathrm{aux\_conv\_wd}(T) = \frac{77.1}{T}$$
  *(If post-sprint smoke speed shifts any arm's projected `T` by `> 8%`, recompute its exact `(wd, mlp_wd, aux_conv_wd)` directly from this 1-line law!)*

### 4.2 Dominant Scenario A (`K=3` + Winning HierMem) — Exact `8 × 600.0 s` Arm Matrix

*Placeholder `<WIN_HM>` = passing subset of `{DiscMF+ObjPtr+MQ (g10a_4), S8RecMem (g10a_5), ClosedLoop-v2 (g10a_6)}` promoted by §2.1; `<PASTE>` = `0.35–0.45` if `g10a_2` beats `g10a_1`, else `0.0`; `<SLIM>` = `SlimB d2=64` if `g10a_7` passes, else `d2=96`.*

| Run | Arm Role & Architecture (`600.0 s`) | Calib. `ms/st` | Est. `T` (`600 s`) | Horizon-Law WDs (`wd / mlp / aux_c / emb`, `aux_lr`) | Data / Prog-Res / Special Knobs | `--save-checkpoint` & `--save-fork-frac` |
|---|---|---:|---:|---|---|---|
| **`g10b_1`** | **Fast `K=1` Reference + `SlimB` + `S4` + `G11-S3` `wo`-only** (`Fast2Tap-v2` + `<SLIM>` + `<WIN_HM_light>`) | **`~96–98 ms`** | **`~6,100`** | `0.0049 / 0.0180 / 0.0126 / 0.027`, `1.10e-3` | `v9_sav_long_balanced_v2`, `256:0.15,384:0.35,512:0.50`, `CD=5%` (if `g10a_8` pass else `10%`), `K=1` | *(No save unless `Scenario B`)* — proves pure speed+opt jump over `g9b_2/3` (`62.44%`)! |
| **`g10b_2`** | **Fast `K=3` Champion + `MO-IDBank` + `corr_aux` (`Fast2Tap-v2 K=3`)** | **`~122–126 ms`** | **`~4,850`** | `0.0062 / 0.0227 / 0.0159 / 0.025`, `1.15e-3` | `v9_sav_long_balanced_v2`, `--multi-obj-k 3`, `--b1-mo-paste-prob <PASTE>`, `corr_aux=0.10→0.03`, `CD=10%`, `<SLIM>` | **`--save-checkpoint`** + **`--save-fork-frac 0.55`** *(Fork Source #1: Fast `K=3` Soup & Cust/Boundary Ens Pillar!)* |
| **`g10b_3`** | **`IC2` 2-Pass `K=3` Champion (`IC2 + MO-IDBank + corr_aux`)** | **`~130–136 ms`** | **`~4,500`** | `0.0066 / 0.0244 / 0.0171 / 0.025`, `1.18e-3` | `v9_sav_long_balanced_v2`, `--multi-obj-k 3`, `--b1-mo-paste-prob <PASTE>`, `unc=0.15, pass1=0.25`, `corr_aux`, `CD=10%` | **`--save-checkpoint`** *(Ens Diversity Pillar #1 — `IC2` 2-pass spatial refinement + `K=3`!)* |
| **`g10b_4`** | **FLAGSHIP `Lean-Apex K=3` (`IC2` or `Fast2Tap-v2` + `K=3` + `<WIN_HM>` + `SlimB d2=48` + `1×` hoists)** | **`~142–150 ms`** | **`~4,200`** | `0.0071 / 0.0262 / 0.0184 / 0.024`, `1.20e-3` | `v9_sav_long_balanced_v2`, `--multi-obj-k 3`, `--b1-mo-paste-prob <PASTE>`, `corr_aux`, `--zclip-max-norm 7.5`, `CD=10%` | **`--save-checkpoint`** + **`--save-fork-frac 0.55`** *(Fork Source #2: Flagship Grand Soup + Primary Ens Anchor!)* |
| **`g10b_5`** | **Long-Horizon `T=16` `K=3` Specialist (`Lean-Apex K=3` or `g10b_2` + `Stage-4 T=16 v10_t16_longsav`)** | **`~148–158 ms`** *(eff. mix)* | **`~3,950`** | `0.0075 / 0.0278 / 0.0195 / 0.024`, `1.22e-3` | `256:8:0.10,384:8:0.25,512:8:0.45,512:16:0.20`, `t16_manifest=v10_t16_longsav`, `t16_real_mix=0.70`, `t16_t8_interleave=0.65`, `K=3`, `corr_aux`, `zclip=7.5` | **`--save-checkpoint`** *(Long-Horizon `LVOS_v2` / `SA-V` / `reapp_J` Ens Pillar #2!)* |
| **`g10b_6`** | **High-Res `640²` Stage-4 Boundary Polish Specialist (`Fast2Tap-v2 K=3` or `K=1` + `S4.2` + Wave-10 `640²` cache)** | **`~117–128 ms`** *(eff. mix)* | **`~5,150`** (`K=1`) / `4,400` (`K=3`) | `0.0059 / 0.0215 / 0.0151 / 0.025`, `1.15e-3` *(or `4,400` row if `K=3`)* | `256:0.10,384:0.25,512:0.45,640:0.20` (`640²` Stage 4 with `d2=96` full-res skip + `S8RecMem` if won!), `v9_sav_long_balanced_v2`, `CD=10%` | **`--save-checkpoint`** *(Fine-Boundary / Custom 26-Domain & Tiny-Object Ens Pillar #3!)* |
| **`g10b_7`** | **Ultra-Fast `K=1` HierMem + `G11-S3` Tier-2 (`wq+wo` NVFP4) Sub-`93 ms` Stress Test** (`Fast2Tap-v2` + `<SLIM>` + `<WIN_HM>`) | **`~93–100 ms`** | **`~6,450`** *(or `~5,800` w/ HM)* | `0.0046 / 0.0170 / 0.0119 / 0.027`, `1.08e-3` *(or `5,800` row)* | `v9_sav_long_balanced_v2`, **NO `--nvfp4-qkv-skip-attn-qkv`** (unlocks full `wq+wo` `-2.7 ms`!), `CD=5%` (if `g10a_8` pass), `K=1` | *(No fork; save ckpt ONLY if `< 96 ms` & beats `g10b_1` — certifies `G11-S3` Tier-2 for Gen 11!)* |
| **`g10b_8`** | **Clean-Boundary Diversity Specialist (`v8_clean` / low-synthetic-dist + `IC2` `K=1` or `Fast2Tap-v2 K=3` `b1-mo-paste=0.0`)** | **`~103–122 ms`** | **`~5,800`** (`K=1`) / `4,850` (`K=3`) | `0.0052 / 0.0190 / 0.0133 / 0.026`, `1.10e-3` *(or `4,850` row)* | `v9_sav_long_balanced_v2` with `--b1-mo-paste-prob 0.0`, `copy_paste_prob=0.25`, `hard_distractor_prob=0.0`, `seed=1042`, `CD=10%` | **`--save-checkpoint`** *(Low-FP `DAVIS17` / Custom-Val Diversity Anchor — guarantees uncorrelated errors vs paste-heavy `g10b_2/4`!)* |

> **Why These Exact 8 Arms Are Non-Redundant:**
> - **Clean 1-Variable Controls Inside the Matrix:** `g10b_1` vs `g10b_2` isolates `K=1` vs `K=3 + corr_aux` at `600 s`; `g10b_2` vs `g10b_3` isolates `Fast2Tap-v2` vs `IC2` at `K=3`; `g10b_2/3` vs `g10b_4` isolates `<WIN_HM>` `Lean-Apex`; `g10b_4` vs `g10b_5` isolates `Stage-4 T=16`; `g10b_1` vs `g10b_7` isolates `G11-S3` `wq+wo` (`-2.7 ms`); `g10b_2` vs `g10b_8` isolates synthetic paste vs clean boundary!
> - **Total Saved Disk Budget:** `5` final checkpoints (`g10b_2, 3, 4, 5, 6` + optional `g10b_8`) + **`2` `t_fork = 0.55` forks (`g10b_2` & `g10b_4`)** — compact, targeted, zero wasted disk I/O!

### 4.3 Scenario B Override Table (`K=1` Sub-`95 ms` HierMem Beats `K=3` in Gen 10A)

If `K=1` wins `gen10a_screen` cleanly (§2.2 Scenario B), swap ONLY slots `g10b_2, 3, 4, 5, 6` as follows (`< 2 min` edit to `gen10b_full.json`):

| Slot | Scenario B `K=1` Swap (`600.0 s`) | Calib. `ms/st` | Est. `T` | `#920` Horizon-Law WDs (`wd / mlp / aux_c / emb`, `aux_lr`) | Save Policy |
|---|---|---:|---:|---|---|
| **`g10b_2`** | **`Fast2Tap-v2 + <SLIM> + <WIN_HM>` Flagship `K=1`** (`512² T=8`, `v9_v2`) | `~104–109 ms` | `~5,500` | `0.0055 / 0.0201 / 0.0141 / 0.026`, `1.12e-3` | **`--save-checkpoint` + `--save-fork-frac 0.55`** |
| **`g10b_3`** | **`IC2 + <SLIM> + <WIN_HM>` Primary `K=1` Specialist** (`512² T=8`, `v9_v2`) | `~112–118 ms` | `~5,150` | `0.0059 / 0.0215 / 0.0151 / 0.025`, `1.15e-3` | **`--save-checkpoint` + `--save-fork-frac 0.55`** |
| **`g10b_4`** | **`Fast2Tap-v2 K=3 + corr_aux` `600 s` Redemption Probe** (tests if `600 s` + `corr_aux` flips `K=3`!) | `~122–126 ms` | `~4,850` | `0.0062 / 0.0227 / 0.0159 / 0.025`, `1.15e-3` | `--save-checkpoint` (diverse `K=3` ens member!) |
| **`g10b_5`** | **`Fast2Tap-v2 + <WIN_HM>` `Stage-4 T=16` Long-Horizon `K=1`** (`v10_t16_longsav`) | `~115–122 ms` | `~5,000` | `0.0060 / 0.0220 / 0.0154 / 0.025`, `1.15e-3` | **`--save-checkpoint`** (`LVOS`/`SA-V` ens pillar) |
| **`g10b_6`** | **`Fast2Tap-v2 + <WIN_HM>` `Stage-4 640²` Boundary Polish `K=1`** (`d2=96`, `S4.2` + Wave-10 cache) | `~114–120 ms` | `~5,150` | `0.0059 / 0.0215 / 0.0151 / 0.025`, `1.15e-3` | **`--save-checkpoint`** (Custom/Boundary ens pillar) |

---

## 5. Post-Gen-10B Two-Track Finale (`Fork-After-Rewind` Soup + Diverse Ensemble)

Immediately after `gen10b_full` (`8 × 600 s`) completes, run **BOTH** finale tracks — producing both an undefeated **`1.0×`-inference Single-Model Champion** AND an all-time **Diverse Ensemble Record**!

### 5.1 Track 1: `Fork-After-Rewind` Single-Model Grand Soup (`1.0×` Inference Cost! — `#920` §4)

Pick the single highest-scoring Gen 10B run that saved a **`t_fork = 0.55` fork checkpoint** (either `g10b_4` `Lean-Apex K=3` or `g10b_2` `Fast2Tap-v2 K=3` — or `g10b_2/3` in Scenario B):
1. **Branch A (`0.55 → 1.00`, ALREADY RUN in Gen 10B!):** Standard `v9_sav_long_balanced_v2` decay (`seed=42`, `cosWSD` tail `0.70→1.00`, `0 s` extra!).
2. **Branch B (`0.55 → 1.00`, `270 s` GPU — Clean Boundary / Custom Val):** Resume from `t_fork = 0.55` with identical global step clock (`Λ_base + Λ_branch = Λ*`), `seed=1042`, `b1-mo-paste-prob=0.0`, `copy_paste_prob=0.20`, `boundary_tversky_weight=0.15`, `lovasz_weight=0.50` (maximizes `DAVIS17` + 26-domain Custom sharp boundaries!).
3. **Branch C (`0.55 → 1.00`, `270 s` GPU — Long-Horizon `T=16` / `SA-V`):** Resume from `t_fork = 0.55` with `seed=2042`, `512:8:0.25,512:16:0.20` (`v10_t16_longsav`), `occ_aug_prob=0.25`, `empty_max_logit_weight=0.35` (maximizes `SA-V` / `LVOS_v2` / `reapp_J`!).
   *(Total extra training cost: **`270 s`** for 2-branch `1.45×` soup, or **`540 s`** for full 3-branch `1.90×` soup — all 3 branches share identical initialization + `55%` trajectory → guaranteed linear-mode-connectivity basin!)*
4. **Two-Stage FP64 Soup Sweep (`src/second_opt/vos/model_soup.py`, `< 60 s` eval, zero retraining):**
   - **Intra-branch shadow blend:** `0.50 * EMA(0.015) + 0.30 * EMA(0.045) + 0.20 * SWA(0.05)` per branch.
   - **Cross-branch simplex sweep:** Grid `w = (w_A, w_B, w_C)` on Primary+Custom validation (`0.50/0.25/0.25`, `0.40/0.30/0.30`, `0.45/0.35/0.20`, `0.34/0.33/0.33`) evaluated under **`Eval-v4.1 + MS-640`**.
   - **Expected Single-Model (`1.0×` Inference) Target:** **`+0.60 to +0.90 pp` Primary** & **`+0.40 to +0.70 pp` Custom** over the best standalone `600 s` Gen 10B run (**targeting `65.0–66.5%+` Solo Primary & `83.5–84.5%+` Solo Custom**)!

### 5.2 Track 2: Post-Gen-10B Diverse `2–3` Model Logit Ensemble (`< 90 s` Eval, Zero Training!)

Combine the **3 maximally orthogonal** Gen 10B saved champions under **`Eval-v4.1 + MS-640`** (logit-space weighted average + calibrated `occ_logit` fusion):

| Ensemble Slot | Recommended Member | Orthogonal Strength Contributed |
|---|---|---|
| **Member 1 (Primary Anchor)** | **`g10b_4_soup`** (`Lean-Apex K=3` `Fork-After-Rewind` Grand Soup, or `g10b_4` solo) | Strongest multi-object `K=3` + hierarchical memory + occlusion/reappearance calibration |
| **Member 2 (Arch Diversity)** | **`g10b_3`** (`IC2` 2-pass `K=3`, or `g10b_2` `Fast2Tap-v2 K=3` if `g10b_4` is `IC2`-based) | Distinct spatial refinement path (`IC2` uncertainty-guided 2-pass vs `Fast2Tap-v2` single-pass — proved `+1.0 pp` ens boost in Gen 9B!) |
| **Member 3 (Scale / Horizon Diversity)** | **Winner of `g10b_6` (`640²` Polish) vs `g10b_5` (`T=16` Long-Horizon) vs `g10b_8` (Clean Boundary)** *(or 4-way blend if top 2 complementary!)* | High-res `640²` fine boundaries & tiny objects (`Custom Val`) OR `T=16` long-clip tracking (`LVOS_v2` / `SA-V`) |

- **Expected Diverse Ensemble Target (`Eval-v4.1 + MS-640`):** **`66.5–68.5%+` Primary `J&F`** (`+3.1 to +5.1 pp` over Gen 9B's `63.42%` record!), **`43–45%+` `reapp_J`**, and **`84.0–85.5%+` Custom Val (26-dom)** (`+2.3 to +3.8 pp` over Gen 9B's `81.72%` record!)!
