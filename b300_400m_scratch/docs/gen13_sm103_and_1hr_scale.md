# Gen 13 `sm_103` Lossless 5-Pack & 1-Hour Scaled Teacher Campaign

**Date:** `2026-12-01` | **Hardware:** `8× NVIDIA B300 SXM6 AC` (`walnut`, `NCCL_NVLS_ENABLE=0`)  
**Dataset:** Zero-leak `train_manifest_v9_noleak.json` (`91,314` clips, `sha=9fd02f2e6705`) | Frozen Val `val_videos.json` (`sha=4484cfb5c484`) + `custom_val_videos.json` (`sha=239345defbce`)

---

## 1. Audited `sm_103` Lossless `loss_corr` 5-Pack (`src/second_opt/vos/sm103_speedups/`)

Ported from `video_model` (`8186dce`, `gb300_speedup_lab/loss_corr/`) and wired behind `--sm103-loss-corr-pack` (`train_vos.py`, `scripts/run_vos_study.py`):

1. `stem_tma_dw3x3_gn_sm103.py` (`e72177e` + `3cacd53`) — cuDNN `DW3×3+GN` + wide-C NHWC `beta=1 addmm` PW-MLP (`7` `ConvNeXtBlock2D` modules patched)
2. `convnext_pw_mlp_resid_sm103.py` (`fcce0d2`) — persistent `tcgen05` (`BM=64`) ConvNeXt PW-MLP + residual (`C <= 64`)
3. `hyena_tc_fft64_shortconv_sm103.py` (`fdb0f49`) — frame-batched Toeplitz-GEMM HyenaND 2D spatial conv (`0 MiB` extra bwd cache, `-2.07 GiB` across 2 Hyena blocks, `200×` better `dk` accuracy)
4. `ic2_fused_proto_margin_sm103.py` (`6b20189`) — fused `DecoderIterCorr2Pass` (`fast_v2=True`) prototype pool + cosine margin
5. `acv_q2_sm103.py` (`8186dce`) — `sm_103a` `tcgen05-bmm` `AllPairsAnchorCostVolumeV2` (`0/0 B` spills)

### Verification Gates
- **Official B300 Kernel Suites:** **`296 / 296` PASS** (`0` failures across all 5 suites on B300 GPU 1).
- **Wiring & Study Runner CPU Suite:** **`42 / 42` PASS** (`test_sm103_loss_corr_pack.py`, `test_gen12_gmoe_train_wiring.py`, `test_vos_scripts.py`).
- **Component-by-Component `1× B300` Compiled BF16 Ablation (`mbs=8, 512²`):**
  - `stem_dw3x3`: **`-4.59 ms`** (`+1.50 GiB`) | `convnext_pw`: **`-0.47 ms`** | `hyena_toep`: **`-0.63 ms` (`-5.04 ms` isolated, `-1.98 GiB`)** | `ic2_proto`: **`-1.74 ms`** | `acv_q2`: **`-2.17 ms`** → **5/5 individually faster**, net **`-0.45 GiB` VRAM**.

---

## 2. Gen 13 `3 × 120.0 s` 8× B300 Speedup & Convergence Gate (`gen13_sm103_gate`)

| Arm (`120.0 s` active, `v9_noleak`) | `sm_103` 5-Pack | `384²` ms | **`512² NV4` ms** (`TF/G`) | `512² BF16` ms | Steps (`Clips`) | VRAM | Spk | **PriEMA** | **Ev3TTA** | **PriMS640** | **RawLoss** | **CustEMA** | **CustMS640** |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `g13g_0_dense_ctrl` | Off | `115.7` | `183.4` (`918`) | `240.9` | `733` (`52,096`) | `65.35G` | `0` | `50.44%` | `53.77%` | `54.04%` | `1.4015` | `71.28%` | `75.29%` |
| **`g13g_1_dense_sm103_pack`** | **ON** | **`111.5`** | **`174.6` (`966`, `-8.5 ms`!)** | **`232.4`** | **`754` (`53,248`, `+2.9%`)** | **`64.81G` (`-0.54G`)** | **`0`** | **`50.80%`** (**`+0.36`**) | **`53.84%`** (**`+0.07`**) | **`54.22%`** (**`+0.18`**) | **`1.3817`** (**`-0.0198`**) | **`72.28%`** (**`+1.00`**) | `75.26%` |
| **`g13g_2_h2_k4_sm103_pack`** | **ON** | `142.6` | **`214.0` (`-6.5 ms`!)** | **`270.0`** | **`639` (`45,568`, `+4.1%`)** | **`76.74G` (`-0.55G`)** | **`0`** | `48.85%` | `51.56%` | `51.83%` | `1.4133` | `70.69%` | `74.10%` |

- **Verdict — CLEAN PROMOTION:** On real 8× B300 NVFP4+MXFP8 training, the `sm_103` 5-pack delivers **`-8.5 ms/step` at `512²` (`918 → 966 TF/G` per B300!)**, **`-0.54 GiB` VRAM**, **`0` spikes**, and beats control on PriEMA (`+0.36 pp`), PriMS640 (`+0.18 pp`), RawLoss (`-0.0198`), and CustEMA (`+1.00 pp`). On `H2-K4 GMoE`, it cuts `512²` step time from `220.5 → 214.0 ms` (`+4.1%` steps in 120s, `-0.55 GiB` VRAM, `dead=0.4%`, `vio=3.99`, `0` spikes).

---

## 3. Gen 13 `2 × 3,600.0 s` 1-Hour Scaled Teacher Head-to-Head (`gen13_1hr_teacher_scale` — COMPLETE, `0` Spikes!)

Spec: `results_vos/specs/gen13_1hr_teacher_scale.json` (100% from-scratch on zero-leak `v9_noleak`, both accelerated with `--sm103-loss-corr-pack` and saving full EMA/SWA `checkpoint.pt` + 55% fork checkpoints for 128M distillation):

| Metric (`3,630 s` Iso-Time) | **`g13_1hr_dense_slimb_ic2_sm103`** (`398.8M` Dense) | **`g13_1hr_gmoe_h2_k4_lr07x_sm103`** (`681.6M / 398.5M` Active) | Δ (`GMoE − Dense`) |
|---|---:|---:|---:|
| **Steps (`Clips Seen`)** | `22,537` (`1,567,296`) | `18,884` (`1,318,976`, `-15.8%`) | `-15.8%` clips |
| **Active Time / JIT / VRAM** | `3,637.1 s` / `55.3 s` / **`64.82 GiB`** | `3,629.2 s` / `66.0 s` / `76.75 GiB` | `+11.9 GiB` |
| **Loss Spikes / Clip%** | **`0`** / `0.19%` | **`0`** / `0.35%` | `0` spikes both |
| **Primary Raw / EMA Val Loss** | `1.0366` / `1.0415` | **`1.0283`** / **`1.0341`** | **`-0.0083` / `-0.0074` (GMoE WINS!)** |
| **Primary Raw / Best EMA J&F** | **`66.15%`** / **`66.71%`** (`swa_85`) | `65.67%` / `65.85%` (`0.06`) | `-0.48` / `-0.86 pp` |
| **Primary Occ@50 J&F** | **`68.03%`** | `67.78%` | `-0.25 pp` |
| **Primary Eval-v3 TTA+Comp** | `70.27%` | **`70.52%`** | **`+0.25 pp` (GMoE ALL-TIME RECORD!)** |
| **Primary MS-640 (`hmm_v2`)** | **`71.15%`** | **`71.13%`** | **`-0.02 pp` (DEAD-HEAT TIE!)** |
| **DAVIS-17 / LVOS v2 / SA-V (EMA)** | **`79.52%`** / **`61.90%`** / **`58.67%`** | `77.87%` / `61.70%` / `57.98%` | `-1.65 / -0.20 / -0.69 pp` |
| **SA-V Reapp J / Macro Reapp J** | `43.80%` / **`47.78%`** | **`44.02%`** / `47.76%` | **`+0.22 pp` SA-V Reapp (GMoE RECORD!)** |
| **Custom Val EMA (`M23`)** | **`83.50%`** (**`83.68%`**) | `83.23%` (`83.45%`) | `-0.27` / `-0.23 pp` |
| **Custom Ev3TTA / MS-640** | **`84.81%`** / **`85.14%`** | `84.56%` / `84.77%` | `-0.25` / `-0.37 pp` |
| **Router Health (Final Step)** | — | **`pmax=0.031, H=0.977, vio=0.38, dead=0.0%, bmax=0.076, z=0.0000`** | **Textbook stability!** |
| **Saved Artifacts** | `checkpoint.pt` (`2.97 GiB`) + `fork_step12396` | `checkpoint.pt` (`5.08 GiB`) + `fork_step10386` | Ready for 128M KD! |

### Scientific Verdict on `1-Hour` Dense vs `H2-K4 GMoE` Crossover
- **Massive `10 min → 1 hr` Scaling Surge:** Scaling from `600 s` (`~264k` clips) to `3,600 s` (`~1.57M` clips) with the `sm_103` 5-pack propelled our 100% from-scratch 400M model by **`+6.72 pp` PriEMA (`59.99% → 66.71%`)**, **`+7.57 pp` PriMS640 (`63.58% → 71.15%`)**, **`+8.68 pp` Macro Reappear J (`39.10% → 47.78%`)**, **`+6.95 pp` DAVIS-17 (`72.57% → 79.52%`)**, and **`+3.38 pp` Custom MS-640 (`81.76% → 85.14%`)**.
- **First Sparse `GMoE-G4` Iso-Time Crossover on VOS:** At `3,600 s`, **`H2-K4` (`681.6M / 398.5M` active, `0.70×` LR)** crossed over Dense on **Primary Raw Loss (`1.0283` vs `1.0366`)**, **EMA Val Loss (`1.0341` vs `1.0415`)**, **Primary Eval-v3 TTA+Comp (`70.52%` vs `70.27%`)**, and **SA-V Reappear J (`44.02%` vs `43.80%`)**, and tied Dense on **Primary MS-640 (`71.13%` vs `71.15%`)** despite seeing `15.8%` fewer clips (`1.319M` vs `1.567M`), with `0` spikes and `0.0%` dead experts (`vio=0.38, H=0.977`). Dense retains a slight edge on base DAVIS-17 (`79.52%` vs `77.87%`) and Custom MS-640 (`85.14%` vs `84.77%`).
- **Full 325-Video Strict Causal Streaming Eval (`DAVIS-17` 30v + `LVOS v2` 140v + `SA-V` 155v, `N=1`, `window=8`, `spread`, frozen `val_videos.json` `sha=4484cfb5c484` — COMPLETE, 6/6 PASS!):**

| Run (`100%` From-Scratch) | TTA | **Protocol Pri** | **Indep J&F** | **DAVIS-17** (`Mrg / Ind`) | **LVOS v2** (`Mrg`) | **LVOS Reapp J** | **SA-V** (`Ind`) | **SA-V Reapp J** | **SA-V AbsFP** | **SA-V Flk** |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `g11f_4` 10m Dense (`263.7k` clips) *(ref)* | `none` | `60.55%` | `60.84%` | `71.57 / 72.41%` | `54.96%` | `44.53%` | `55.11%` | `37.21%` | `36.27%` | `14.58%` |
| `g11f_4` 10m Dense (`263.7k` clips) *(ref)* | `ms640` | `62.12%` | `62.34%` | `73.50 / 74.15%` | `56.17%` | `46.08%` | `56.71%` | `38.53%` | `34.23%` | `12.86%` |
| **`g13_1hr_dense` (`1.567M` clips)** | `none` | **`66.56%`** (`+6.01`) | **`66.80%`** | **`77.88 / 78.36%`** | `61.07%` | `50.78%` | **`60.73%`** | `44.37%` | **`34.72%`** | **`12.03%`** |
| **`g13_1hr_gmoe_h2_k4` (`1.319M` `-15.8%`)** | `none` | `66.33%` (`-0.23`) | `66.69%` (`-0.11`) | `77.66 / 78.34%` | **`61.09%`** | **`52.32%`** (**`+1.54`**) | `60.25%` | **`44.46%`** (**`+0.09`**) | `35.58%` | `15.36%` |
| **`g13_1hr_dense` (`1.567M` clips)** | `hflip` | **`67.85%`** (`+6.08`) | **`68.13%`** | **`78.45`**` / 79.06%` | **`62.30%`** | `51.68%` | **`62.79%`** | `44.90%` | **`26.72%`** | **`10.61%`** |
| **`g13_1hr_gmoe_h2_k4` (`1.319M` `-15.8%`)** | `hflip` | `67.50%` | `67.88%` | `78.42 / `**`79.13%`** | `61.74%` | **`53.30%`** (**`+1.62`**) | `62.36%` | **`45.28%`** (**`+0.38`**) | `28.49%` | `13.52%` |
| **`g13_1hr_dense` (`1.567M` clips)** | `ms640` | **`68.17%`** (**`+6.05`**) | **`68.43%`** | **`79.35 / 79.99%`** | **`62.73%`** | `52.92%` | `62.45%` | `45.35%` | **`30.18%`** | **`10.67%`** |
| **`g13_1hr_gmoe_h2_k4` (`1.319M` `-15.8%`)** | `ms640` | `67.99%` (`-0.18`) | **`68.39%`** (**`-0.04` TIE!**) | `78.81 / 79.53%` | `62.68%` | **`54.38%`** (**ALL-TIME RECORD!**) | **`62.47%`** | **`45.71%`** (**ALL-TIME RECORD!**) | `30.71%` | `12.93%` |

- **325-Video Streaming Takeaway & Distillation Recommendation:**
  - **1-Hour Dense (`398.8M`)** sets new all-time from-scratch strict streaming records of **`66.56%` raw / `67.85%` H-Flip / `68.17%` MS-640 (`68.43%` Indep, `79.99%` DAVIS-17 Indep, `10.61%` SA-V flicker)** — a **`+6.05 pp`** leap over our best 10-minute checkpoint!
  - **1-Hour `H2-K4` GMoE (`681.6M / 398.5M` active)** matches Dense within **`-0.04 pp` Indep (`68.39%` vs `68.43%`)** on MS-640 despite `15.8%` fewer training clips, and **beats Dense across ALL 3 TTA modes on both LVOS v2 Reappear J (`+1.46..+1.62 pp`, `54.38%` record!) and SA-V Reappear J (`+0.09..+0.38 pp`, `45.71%` record!)**.
  - **For 128M student distillation:** Both `checkpoint.pt` files are saved and complementary — **co-distilling / ensembling `g13_1hr_dense` (ultra-low flicker + crisp boundaries) with `g13_1hr_gmoe_h2_k4` (lower val loss + `+1.5 pp` stronger long-term reappearance)** is our strongest teacher recipe.
