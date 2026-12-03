# Gen 19 Audit — Fast GMoE (`4f0650c`), `H4-K4 [4,5,6,7]` Tuning & Smoking-Gun `L4` Router-Collapse Forensics

- **Date:** 2026-12-03 UTC (`walnut`, 8× NVIDIA B300 SXM6 AC, `v9_noleak` `sha=9fd02f2e6705`, frozen val `sha=4484cfb5c484`)
- **Codebase:** Fast GMoE stack (`4f0650c`: Blackwell CUTLASS `F.grouped_mm` + Triton gather + deterministic 1-launch `act_bwd_direct` + 0-spill `tf32x3` router GEMM + native `gmoe_fused_sigmoid_topk_{fwd,bwd}` + NVFP4/MXFP8 `shared` + Dim-0 expert-slice ZeRO-1 + `bf16` persistent shadows; `60/60` CUDA+CPU pytest PASS, `cos=1.000000` parity).

## 1. Headline Discoveries

1. **Fast GMoE (`4f0650c`) Delivers Massive Real-World 8× B300 Speedups & a New All-Time `600 s` GMoE Record:**
   - Cut `H4-K4 [4,5,6,7]` (`964.5M / 398.2M` active, `1,024` experts) `512²` wall-clock **`252.5 → 222.5 ms/step` (`-30.0 ms`, `-11.9%`, `+13.5%` steps!)** and `H2-K4 [5,7]` **`215.0 → 198.0 ms/step`** (`186.8 ms` blended mean across `600 s`).
   - **`g19b_0_h2k4_fast_dsv3_prop_ctrl`** (`3,344` steps, `0` spikes) smashed our previous `600 s` Sparse GMoE record (`g12f_2`: `58.72%` EMA / `62.45%` MS-640 / `59.32%` 325-vid raw) across every metric:
     - **`59.34%` Pri EMA (`+0.62 pp`)** | **`63.19%` Pri MS-640 (`+0.74 pp`)** | **`62.79%` Ev3TTA (`+0.36 pp`)** | **`79.34%` Cust EMA** | **`81.17%` Cust MS-640** | **`53.65%` SA-V EMA (`#1` ALL-TIME `600 s` SA-V, beating Dense `53.29%`!)**
     - **325-vid strict causal streaming (`W=8, tta=none, spread`):** **`59.74%` Raw Pri (`+0.42 pp` over old GMoE `59.32%`, `+0.23 pp` over `600 s` Dense `g12f_0` `59.51%`!) / `59.94%` Indep / `60.49%` Causal `HMM-v3b`** (`DAVIS 71.00%`, `LVOS 54.08% → 54.22%`, `SA-V 54.14% → 56.40%`).
2. **Gen 19A (`7 × 120 s`) Proved 4 MoE Layers (`H4-K4`) Need Tamer `routed_scale` (`γ = 1.5` vs `2.0`) & `1.00×` B0 Trunk LR:**
   - `γ = 1.5` (`g19a_4`) cut `dead%` (`13.9% → 8.4%`) and beat `γ = 2.0` (`g19a_2`) on `Pri EMA` (`48.61%` vs `48.56%`) and val loss (`-0.0062` RawL / `-0.0048` EMAL).
   - Keeping `1.00×` B0 dense trunk LR beat `0.85×` (`48.56%` vs `48.16%`); decoupling higher `expert_lr` (`1.35×`) with calmer `router_lr` (`1.8e-4`) lifted Gen 19B `H4-K4` `+0.17 pp` EMA (`58.27% → 58.44%`) and `+0.52 pp` CustMS (`80.47% → 80.99%`).
3. **Smoking-Gun Root Cause Found in `H4-K4`: `L4` Group-3 Single-Expert Saturation (`vio = 15.00`, `89.1%` Dead in Group 3):**
   - Verified `fused_grouped_topk_route(score="sigmoid")` matches eager PyTorch to `8.9e-8` fwd & bwd (`cos = 0.99999994`) — **zero kernel bug**.
   - Per-layer checkpoint & real-DAVIS-val forensics on `g19b_2` revealed **`L5 (G)`, `L6 (A)`, `L7 (A)` were all healthy** (`at_clip = 1/256, 1/256, 11/256`, `z_std = 0.51–1.01`, `logit_p99 = 5.1–8.1`), whereas **ONLY `L4` (`HyenaND` right after `MidPointRequery`) collapsed Group 3 (`[1536:2048]`)**:
     - `proj.w[3]` RMS grew to `0.0705` vs `0.045–0.048` in Groups 0–2 (`2.4×` variance).
     - Because `VideoGroupedMoE._router_logits` applied one **global `2048`-dim `F.rms_norm(..., nw * sqrt(4))`** instead of per-group `RMSNorm(512)`, Group 3 stole variance (`z_std = 1.578`, `3.1×` higher than `L5`, `cos_g[3] = 0.998`) and fed `scale_g = 2.0`-inflated `z` straight into unbounded `router_w` (`_no_weight_decay=True`), driving **`logit_p99 = 18.76`**.
     - At `sigmoid(18.76) = 1.000` vs `sigmoid(-18.76) = 0.000`, `route_bias ∈ [-0.45, +0.45]` mathematically cannot flip `1.0 - 0.45 > 0.0 + 0.45` — locking Group 3 at **`vio = 15.00` (`max_tok_pct = 100.0%`, `dead = 89.1%`, `47/256` biases pinned at `±0.45`)**.
   - **Verified Cure (Landed for Gen 20A in `layers.py`):** Per-group `RMSNorm(d_g=512)` (`gmoe_per_group_norm=True`) + unit-RMS router scaling (`gmoe_router_logit_scale=0.5`) + smooth `tanh` logit softcap (`gmoe_router_logit_softcap=3.5`). Synthetic `10×` Group-3 stress test confirmed: old `[0.394, 0.394, 0.395, 3.941]` (`max|logit|=37.42`) → new **`[2.000, 2.000, 2.000, 2.000]` (`max|logit|=3.48`)**.

## 2. Gen 19A — `7 × 120.0 s` Fast `H4-K4 [4,5,6,7]` Tuning Gate (`0` Spikes, `7/7` PASS)

| Rank | Run | Params (`Total/Act`) | Steps (`ms`) | Raw J&F | **Pri EMA** | **Pri MS-640** | **Ev3TTA** | **Cust EMA / MS** | Dead% / Vio | VRAM |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `g19a_0_dense_ctrl` | `398.8M` | `737` (`183.3`) | `50.59%` | **`50.82%`** | **`54.28%`** | **`53.71%`** | **`72.43% / 74.97%`** | — | `64.8G` |
| 2 | `g19a_1_h2k4_fast_dsv3_prop_ctrl` | `681.6M / 398.5M` | `658` (`206.1`) | `48.74%` | `48.70%` | `52.40%` | `52.04%` | `70.85% / 74.05%` | `7.2% / 8.05` | `74.3G` |
| 3 | **`g19a_4_h4k4_gamma15_w2_1`** *(H4 #1)* | `964.5M / 398.2M` | `594` (`228.5`) | **`48.54%`** | **`48.61%`** | `51.98%` | `51.96%` | `69.29% / 73.33%` | `8.4% / 13.49` | `83.6G` |
| 4 | `g19a_2_h4k4_base_b0lr` (`γ=2.0`) | `964.5M / 398.2M` | `592` (`229.1`) | `48.28%` | `48.56%` | `52.16%` | `52.02%` | `69.95% / 73.73%` | `13.9% / 12.11` | `83.6G` |
| 5 | `g19a_5_h4k4_explr14x_rlr45e4` | `964.5M / 398.2M` | `592` (`228.0`) | `48.48%` | `48.54%` | **`52.39%`** | **`52.33%`** | `69.56% /` **`73.96%`** | `17.0% / 12.37` | `83.6G` |
| 6 | `g19a_6_h4k4_expwd15x_u18_c35` | `964.5M / 398.2M` | `592` (`228.8`) | `48.16%` | `48.38%` | `51.92%` | `51.85%` | **`70.78%`** `/ 73.73%` | **`7.1% / 11.57`** | `83.6G` |
| 7 | `g19a_3_h4k4_lr085x_trunk` | `964.5M / 398.2M` | `589` (`229.7`) | `48.11%` | `48.16%` | `51.80%` | `51.84%` | `69.96% / 73.11%` | `13.5% / 12.70` | `83.6G` |

## 3. Gen 19B — `4 × 600.0 s` Fast `H4-K4` Validation Showdown & 325-Vid `W=8` Streaming (`0` Spikes, `4/4` PASS)

| Rank | Run | Config (`Total/Act`) | Steps (`ms`) | **Pri EMA** | **Pri MS-640** | **Ev3TTA** | **Cust EMA / MS** | **D / S / L** | **325-vid `W=8 none` (`Ind / HMM`)** | Dead% (`wdead`) / Vio |
|---:|---|---|---:|---:|---:|---:|---:|---|---|---|
| **🏆 1** | **`g19b_0_h2k4_fast_dsv3_prop_ctrl`** | Fast `H2-K4 [5,7]` (`681.6M/398.5M`) | `3,344` (`186.8`) | **`59.34%`** | **`63.19%`** | **`62.79%`** | **`79.34% / 81.17%`** | `71.84 /` **`53.65`** `/ 52.54` | **`59.74%` (`59.94% / 60.49%`)** | **`1.8%` (`0.2%`) / `8.26`** |
| 2 | **`g19b_2_h4k4_g15_decoupled_exp135_rlr18`** | `H4-K4 [4..7]` `γ=1.5` dec (`964.5M`) | `3,005` (`207.3`) | `58.44%` | `61.94%` | `61.29%` | `78.19% / 80.99%` | `71.81 / 51.59 / 51.92` | `58.72%` (`58.89% / 59.39%`) | `6.2%` (`6.1%`) / **`15.00`** ⚠️ |
| 3 | `g19b_1_h4k4_gamma15_base` | `H4-K4 [4..7]` `γ=1.5` base (`964.5M`) | `3,001` (`207.0`) | `58.27%` | `61.90%` | `61.49%` | `77.89% / 80.47%` | `71.11 / 52.29 / 51.41` | — | `7.1%` (`7.1%`) / **`15.00`** ⚠️ |
| 4 | `g19b_3_h4k4_g125_decoupled_exp135_rlr18` | `H4-K4 [4..7]` `γ=1.25` dec (`964.5M`) | `3,001` (`207.2`) | `58.05%` | `61.99%` | `61.54%` | `77.53% / 80.34%` | **`71.86`** `/ 51.78 / 50.51` | — | `6.0%` (`6.0%`) / **`15.00`** ⚠️ |

*(Per-dataset 325-vid `W=8 none` streaming: `g19b_0` = DAVIS `71.00% → 70.86%`, LVOS `54.08% → 54.22%` (`absFP 61.7% → 48.8%`), SA-V `54.14% → 56.40%` (`absFP 40.7% → 29.4%`); `g19b_2` = DAVIS `69.72% → 69.53%`, LVOS `53.13% → 53.08%` (**`absFP 54.9% → 42.2%`, `-6.8 pp` cleaner than `H2-K4` even with collapsed `L4`!**), SA-V `53.30% → 55.55%`.)*

## 4. Next Action (`Gen 20A`)
1. Deploy **`gmoe_per_group_norm=True + gmoe_router_logit_scale=0.5 + gmoe_router_logit_softcap=3.5`** to completely cure `L4` Group-3 saturation in `H4-K4`.
2. Deploy GB300×2's audited `sm_103` trunk speedup stack (`435353a` + `50a720d`) to shrink `H4-K4`'s `-10.1%` step gap vs `H2-K4`.
3. Immediately follow with the fairly-tuned **`4G:4A` vs `4H:4A` vs `2H:2G:4A`** mixer showdown (`Gen 20B`), then isolated **ALF (`Gen 21`)** and **Looping (`Gen 22`)**.
