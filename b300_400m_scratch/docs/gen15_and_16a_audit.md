# Gen 15 (`T=16` Long-Clip & Sparse GMoE Soup) + Gen 16A/16A-v2 (Router-Wakeup Gates) Audit

**Date:** `2026-12-01` | **Hardware:** `8× NVIDIA B300 SXM6 AC` (`walnut`, `NCCL_NVLS_ENABLE=0`)  
**Data:** 100% from-scratch, zero-leak `train_manifest_v9_noleak.json` (`91,314` `T=8` clips, `sha=9fd02f2e6705`) + `train_manifest_v10_t16_noleak.json` (`21,564` real `T=16` clips) | Frozen Val `val_videos.json` (`4484cfb5c484`) + `custom_val_videos.json` (`239345defbce`)

---

## 1. Executive Headline — First `>70.0%` From-Scratch Full 325-Video Strict Causal Streaming + Router Wake Solved!

1. **🏆 FIRST `>70.0%` 100%-FROM-SCRATCH FULL 325-VIDEO STRICT CAUSAL STREAMING (`g15_dense_t16_w16_hflip_ms640`, `398.8M`, `N=1`, `window=16`):**
   - **RAW `hflip_ms640`:** **`70.30%` Protocol Primary / `70.53%` Independent J&F** (`+1.34 / +1.40 pp` over Gen 14 `soup_2way_v9` `68.96% / 69.13%`!) — **3/3 Dataset All-Time Sweep:** **`79.94% / 80.48%` DAVIS-17 (`flk=6.56%`)**, **`65.51% / 65.63%` LVOS v2 (`+2.96 pp`!!, Reapp `55.45% / 55.66%`)**, **`65.46%` SA-V (`Reapp 46.51%`, `AbsFP 21.96%`)**.
   - **Causal Online `HMM-v3b` (`hflip_ms640`):** **`70.46%` Protocol Primary** (`SA-V = 66.29%` **`+1.82 pp`**, **`AbsFP = 13.63%`** slashed `-9.39 pp`!).
   - **Single-Pass `tta=none` (`512²`, `window=16`):** **`67.84%` Raw / `68.47%` Causal `HMM-v3b`** (`+1.18 / +1.81 pp` over Gen 14 `soup_2way_v9` `66.66%`!) — beating Gen 14's `2×`-TTA `ms640` (`68.26%`) in a single `512²` forward pass!
   - **Same-Checkpoint `W=16` vs `W=8` Lift:** **`+1.66 pp` Protocol Pri** (`+1.70` LVOS, `+2.42` SA-V, `+0.86` DAVIS, `-6.92` AbsFP) — achieved with **`B=4, T=16, 512²` running at `180.0 ms/step` / `937 TF/G` / `56.0 GB` NVFP4 VRAM** (essentially iso-speed with `B=8, T=8` at `64` frames/GPU!).
2. **🔥 FIRST-EVER SPARSE `H2-K4` GMoE OUTRIGHT WIN OVER DENSE SOUP (`gmoe_h2_k4_soup_2way_v9`, `681.6M / 398.5M` active, `1.0×` FLOPs, even with asleep routers & `-15.8%` clips!):**
   - `g15_1hr_gmoe_h2_k4_fork_b1_v9` (`0` spikes) shattered the **ALL-TIME Raw / EMA Val Loss records (`1.0131 / 1.0187`)** (`-0.0095 / -0.0147` below Dense `B1`).
   - FP64 2-way co-basin soup (`0.50 GMoE-B0 + 0.50 GMoE-B1`, `EXPERTS cos=0.750`, `DENSE cos=0.465`) beat Gen 14 Dense `soup_2way_v9` outright at matched `W=8, tta=none`: **`66.79%` Raw / `67.69%` `HMM-v3b`** vs `66.66%` (`DAVIS 78.65/79.00% +0.77/+1.01`, `LVOS Reapp 51.37% +2.00`), showing **`4.6×` larger co-basin soup lift on GMoE (`+0.46 pp`)** than Dense (`+0.10 pp`).
3. **⚡ GMoE ROUTER WAKE-UP SOLVED ACROSS 9-ARM GEN 16A / 16A-v2 GATES (`0` spikes across 9/9 runs!):**
   - Confirmed **50/50 orthogonal additivity** at `120 s`: restoring **`1.00× B0` Dense Trunk LR** dropped `EMAL` **`-0.0100`** (`1.4398 → 1.4298`), and waking the router added another **`-0.0085` to `-0.0095`** (`1.4298 → 1.4203 / 1.4213`).
   - Independently converged with GB300×2 `51da454` (`probeD`) that under `NorOKLS`/`NorMuon`, `router_lr=2.5e-3 + eps=1e-16 + z=0` blows up `d_g=512` logits by step 50 (`43–60%` dead), whereas **DeepSeek-V3 Normalized Sigmoid+L1 (`g16av2_3`: `γ=2/w2=1, rlr=3e-4, sign u=0.005, z=0, aux=0`)** achieved **`0.0–0.2%` window-dead through step 600 (`0.6%` final)**, `#1` GMoE `CustMS = 74.04%`, and `EMAL = 1.4213`, while **Goldilocks Softmax Wake (`g16av2_1`: `rlr=5e-4, z=2e-4, aux=0, prop u=0.05`)** achieved `#1` `EMAL = 1.4203` (`pmax=0.357, H=0.664`).

---

## 2. Gen 15 Training Summary (`2` 1-Hr Fork Branches, `0` Spikes)

| Run (`sm_103` 5-Pack, `v9_noleak` + `v10_t16_noleak` on Arm 2) | Steps | Spk | **Raw Loss** | **EMA Loss** | **Pri EMA** | **Ev3TTA** | **Pri MS-640** | **Cust MS-640** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `G13 Dense B0` *(ref, `T=8`)* | `22,537` | `0` | `1.0366` | `1.0415` | `66.70%` | `70.27%` | `71.15%` | `85.14%` |
| `G14 Dense B1` *(ref, `T=8`)* | `22,537` | `1` | `1.0226` | `1.0334` | `65.71%` | `70.50%` | `71.18%` | `85.04%` |
| **`G15 Dense T16` (`Stage-4 512:16:0.20`, `mbs=4`)** | `22,537` | **`0`** | **`1.0196`** *(Dense #1!)* | **`1.0294`** *(Dense #1!)* | `65.91%` | `70.04%` | `70.51%` | `84.91%` |
| `G13 GMoE B0` *(ref, `H2-K4`)* | `18,884` | `0` | `1.0283` | `1.0341` | `65.85%` | `70.52%` | `71.13%` | `84.77%` |
| **`G15 GMoE B1` (`H2-K4`, `v9_noleak`, `1.06×` LR)** | `18,884` | **`0`** | **`1.0131`** (**ALL-TIME #1!**) | **`1.0187`** (**ALL-TIME #1!**) | **`66.15%`** | `70.45%` | `70.99%` | `84.79%` |

---

## 3. Gen 15 Full 325-Video Strict Causal Streaming (`N=1`, `spread`, Frozen `val_videos.json` `4484cfb5c484`)

| Model | Win | TTA | **Raw Pri** | **HMM-v3b Pri** | **Indep J&F** | **DAVIS-17** (`Mrg/Ind`) | **LVOS v2** (`Reapp`) | **SA-V** (`Raw → HMM`) | **SA-V AbsFP** (`Raw → HMM`) |
|---|---:|---|---:|---:|---:|---|---:|---:|---:|
| `G14 Dense Soup 2-way` *(prev `none` #1)* | `8` | `none` | `66.66%` | — | `66.78%` | `77.88 / 77.99%` | `60.67%` (`49.37%`) | `61.45%` | `31.91%` |
| **`G15 GMoE H2-K4 Soup 2-way`** (`1.0×` FLOPs) | `8` | `none` | **`66.79%`** | **`67.69%`** | **`66.93%`** | **`78.65 / 79.00%`** | `61.12%` (`51.37%`) | `60.60% → 63.22%` | `36.23% → 21.95%` |
| `G15 Dense T16` | `8` | `none` | `66.18%` | `67.06%` | `66.38%` | `77.12 / 77.57%` | `61.35%` (`51.99%`) | `60.07% → 62.72%` | `36.83% → 22.32%` |
| **`G15 Dense T16`** | **`16`** | `none` | **`67.84%`** | **`68.47%`** | **`67.98%`** | `77.98 / 78.28%` | **`63.05%`** (`52.61%`) | **`62.49% → 64.66%`** | `29.91% → 16.47%` |
| `G15 Dense 3-way Soup (B0+B1+T16)` | `16` | `none` | `67.56%` | `68.23%` | `67.66%` | **`78.65 / 78.91%`** | `61.57%` (`49.89%`) | `62.47% → 64.61%` | `28.66% → `**`16.03%`** |
| `G14 Dense Soup 2-way` *(prev overall #1)* | `8` | `hflip_ms640` | `68.96%` | — | `69.13%` | `79.86 / 80.18%` | `62.55%` (`51.57%`) | `64.47%` (`46.37%` r) | `23.02%` |
| **🏆 `G15 Dense T16`** (**ALL-TIME #1!**) | **`16`** | **`hflip_ms640`** | **`70.30%`** | **`70.46%`** | **`70.53%`** | **`79.94 / 80.48%`** | **`65.51%`** (**`55.45%`**) | **`65.46% → 66.29%`** (`46.51%` r) | `21.96% → `**`13.63%`** |

---

## 4. Gen 16A & 16A-v2 (`9 × 120.0 s`) GMoE Router-Wakeup Gate Leaderboard (`0` Spikes Across `9/9` Runs)

| Run (`120.0 s`, `sm_103` 5-Pack, `v9_noleak`) | Steps | **RawL** | **EMAL** | **PriEMA** | **Ev3TTA** | **MS640** | **CustMS** | Final Router (`pmax / H / vio / d% / wd% / b`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `g16a_0_dense_ctrl_sm103` (`398.8M`, `1.00×` B0) | `739` | `1.4066` | `1.4025` | `50.54%` | `53.93%` | `53.83%` | `74.96%` | — |
| `g16a_1_h2k4_asleep_ctrl` (`0.70×` LR, `rlr=5e-4, z=1e-3, aux=5e-4`) | `613` | `1.4387` | `1.4398` | `48.46%` | `51.57%` | `51.55%` | `73.69%` | `0.073 / 0.932 / 3.62 / 0.8% / 0.0% / 0.316` |
| `g16a_2_h2k4_wake_gb300_b0lr` (`1.00×` B0, `rlr=2.5e-3, z=0, aux=0`) | `615` | `1.4268` | `1.4262` | `48.64%` | `52.55%` | **`52.78%`** | `73.93%` | `0.949 / 0.036 / 15.00 / 67.4% / 60.2% / 0.984` *(collapsed @ s50)* |
| `g16a_3_h2k4_sigmoid_dsv3_b0lr` (`1.00×` B0, `rlr=2.5e-3, z=0, aux=0`) | `607` | `1.4301` | `1.4281` | `48.39%` | `51.76%` | `52.03%` | `73.35%` | `1.000 / 1.007 / 13.47 / 50.2% / 43.8% / 0.513` *(collapsed @ s50)* |
| `g16a_4_h2k4_softmax_normtopk_b0lr` (`1.00×` B0, `rlr=2.5e-3, z=0, aux=0`) | `618` | `1.4315` | `1.4307` | `48.02%` | `51.85%` | `52.41%` | `73.86%` | `0.959 / 0.024 / 15.00 / 60.0% / 43.0% / 0.984` *(collapsed @ s50)* |
| `g16av2_0_h2k4_b0lr_safe_ctrl` (`1.00×` B0, `rlr=5e-4, z=1e-3, aux=5e-4`) | `613` | `1.4354` | `1.4298` | `47.92%` | `52.18%` | `52.27%` | `73.67%` | `0.076 / 0.930 / 3.49 / 0.2% / 0.0% / 0.292` |
| **🔥 `g16av2_1_h2k4_gold_g16_rlr5e4_z2e4`** (`γ=16/w2=2, rlr=5e-4, z=2e-4, aux=0, u=0.05`) | `610` | **`1.4253`** | **`1.4203`** | `48.02%` | `51.49%` | `51.73%` | `73.22%` | **`0.357 / 0.664`** `/ 13.90 / 11.7% / 10.0% / 0.832` |
| `g16av2_2_h2k4_gold_g16_rlr3e4_z0` (`γ=16/w2=2, rlr=3e-4, z=0, aux=0, u=0.05`) | `614` | `1.4275` | `1.4239` | `48.23%` | `51.96%` | `52.67%` | `73.59%` | `0.580 / 0.438 / 11.22 / 10.7% / 6.6% / 0.965` |
| **🏆 `g16av2_3_h2k4_gold_sig_rlr3e4_u5e3`** (`sigmoid+L1, γ=2/w2=1, rlr=3e-4, sign u=0.005`) | `606` | `1.4259` | **`1.4213`** | `48.38%` | `52.04%` | `52.47%` | **`74.04%`** | **`0.983` / `vio 13.5→9.6` / `1.0%` / `0.6%`** *(0.0–0.2% to s600!)* |

---

## 5. Active Next Campaign — Gen 16B (`2 × 1-Hr` Wake `H2-K4` GMoE + Stage-4 Real `T=16`)

Launched (`results_vos/specs/gen16b_1hr_wake_gmoe_t16.json`, `--save-fork-frac 0.55`):
1. **`g16b_1hr_h2k4_dsv3_sigmoid_t16`:** DeepSeek-V3 Sigmoid+L1 Wake (`γ=2/w2=1, rlr=3e-4, sign u=0.005, z=0, aux=0`) + `1.00× B0` LR + Stage-4 Real `T=16` (`v10_t16_noleak`).
2. **`g16b_1hr_h2k4_gold_softmax_t16`:** Goldilocks Softmax Wake (`51da454` `probeD` × `g16av2_1`: `rs=8/w2=4, rlr=6e-4, z=1.5e-4, aux=0, prop u=0.035`) + `1.00× B0` LR + Stage-4 Real `T=16` (`v10_t16_noleak`).
