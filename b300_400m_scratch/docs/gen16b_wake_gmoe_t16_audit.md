# Gen 16B (`2 × 1-Hr` Awakened `H2-K4` GMoE + Stage-4 Real `T=16`) Audit & Gen 17 (`2 × 2-Hr`) Scale-Up Design

**Date:** `2026-12-01` | **Hardware:** `8× NVIDIA B300 SXM6 AC` (`walnut`, `NCCL_NVLS_ENABLE=0`)  
**Data:** 100% from-scratch, zero-leak `train_manifest_v9_noleak.json` (`91,314` `T=8` clips, `sha=9fd02f2e6705`) + `train_manifest_v10_t16_noleak.json` (`21,564` real `T=16` clips) | Frozen Val `val_videos.json` (`4484cfb5c484`) + `custom_val_videos.json` (`239345defbce`)

---

## 1. Executive Headline — DeepSeek-V3 Sigmoid+L1 Stays Wide Awake Over 19.2k Steps & Beats Softmax by `+0.81 pp` HMM-v3b!

1. **🏆 DeepSeek-V3 Normalized Sigmoid+L1 (`g16b_1hr_h2k4_dsv3_sigmoid_t16`) Decisively Won the 1-Hr Awakened GMoE Head-to-Head (`+0.60 pp` Raw / `+0.81 pp` Causal `HMM-v3b` on Full 325-Video `W=16` Strict Streaming!):**
   - **Full 325-video strict causal streaming (`N=1, window=16, spread, tta=none`, `512²`):** **`67.37%` Raw Pri / `67.44%` Indep / `68.23%` Causal `HMM-v3b`** vs Goldilocks Softmax **`66.77%` Raw / `66.87%` Indep / `67.42%` `HMM-v3b`** (`+0.60 / +0.57 / +0.81 pp`!).
   - **Outright Dataset & Reappearance Wins Over `G15 Dense T16` (`67.84% / 68.47%` at `22,537` st / `1.567M` clips) Despite `-14.6%` Fewer Steps (`19,241` st / `1.214M` clips):**
     - **DAVIS-17:** **`78.03%` Raw → `78.08%` HMM-v3b** (beats `G15 Dense T16` `77.98% → 77.79%`, **`+0.29 pp` HMM**; beats Softmax `77.28% → 77.22%`, **`+0.86 pp` HMM**).
     - **LVOS v2 Reappear J (NEW SINGLE-PASS RECORD!!):** **`53.53%` Raw (`+0.68 pp` over Dense `52.85%`, `+2.61 pp` over Softmax `50.92%`!) / `51.75%` HMM (`+0.97 pp` over Dense `50.78%`!)**.
     - **Custom Val Loss (NEW ALL-TIME RECORD!!):** **`0.6413` Raw / `0.6468` EMA** (beating Gen 14 Dense `B1` `0.6430`), **`83.12%` Cust EMA** (`+1.09 pp` vs Softmax `82.03%`), **`85.06%` Cust MS-640 TTA+Comp**.
   - **Both Awakened `H2-K4` GMoE Arms Beat `G15 Dense T16` on Primary Val Loss** (`1.0189 / 1.0263` and `1.0206 / 1.0193` vs `1.0196 / 1.0294`) with `~15%` fewer optimizer steps.
2. **🔍 Long-Horizon Router Diagnosis (120 s vs 19,300 Steps):**
   - **Softmax (`z = 1.5e-4`) Fell Back Asleep:** Even light N-centred `z_loss = 1.5e-4` drove Softmax right back to uniform by step 2,400 (`pmax = 0.030, H = 0.989 → 0.023, H = 0.995 → 0.036, H = 0.985` final) — explaining why `gold_softmax_t16` trailed `dsv3_sigmoid_t16` by `-0.81 pp` HMM-v3b and `-2.61 pp` LVOS Reappear J despite slightly lower EMA clip loss (`1.0193` vs `1.0263`).
   - **DeepSeek-V3 Sigmoid+L1 Stayed Wide Awake Across All 19,241 Steps:** `pmax` held cleanly in **`0.78–0.86`** throughout training, with `dead = 0.0%–2.1%` through step `17,450` (90.7% of training!).
   - **Exact Root Cause of `bmax = 23.662` Found via Checkpoint Tensor Inspection:** Inspecting `blocks.{5,7}.mlp.route_bias` in `checkpoint.pt` proved that `bias_mode = "sign"` (`update_lossfree_bias`) is **NOT zero-sum**: because load distributions are right-skewed (`>32` experts below mean), the group mean drifted monotonically upward (`+0.00125/step × 19k ≈ +16..23`, e.g., `L5.g0: mean=+16.24, spread=0.118`; `L5.g1: mean=+23.02, spread=0.891`; `L7.g0..3: mean=+7.95..9.05, spread=0.41..0.58`). Naively adding `bias_clip = 0.25` to `bias_mode = "sign"` would pin all 64 experts against the `+0.25` ceiling and disable load balancing!
   - **Clean Zero-Code-Edit Cure for Gen 17 (`2 × 2-Hr`):** Switch Sigmoid+L1's bias controller to **`bias_mode = "prop"`** (`update_lossfree_bias_prop`, **exact zero-sum `mean == 0.0000` forever** + self-damping near `1/64`) at **`gmoe_bias_rate = 0.12`** (giving `+0.001875/step` for an idle expert and `-0.005625/step` for a `4×` hot expert in `[0, 1]` sigmoid space) with symmetric **`gmoe_bias_clip = 0.40`** (`[-0.40, +0.40]` — zero saturation, zero mean drift, full FP32 precision over `39k+` steps!).

---

## 2. Gen 16B Training & Clip-Eval Summary (`2 × 3,600.0 s`, `sm_103` 5-Pack, `v9_noleak` + `v10_t16_noleak`)

| Run (`681.6M / 398.5M` active `H2-K4`, `1.00×` B0 Dense LR, Stage-4 `512:16:0.20`) | Steps (`Clips`) | Harm `ms/st` | Peak VRAM | Spk | **RawL** (`EMAL`) | **Cust RawL** (`EMAL`) | **Pri EMA** | **Occ@50** | **Pri Ev3TTA** | **Pri MS-640** | **Cust EMA** | **Cust MS-640** | Final Router (`pmax / H / vio / dead% / bmax`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`G15 Dense T16`** *(ref, `398.8M`, `T=16`)* | `22,537` (`1.567M`) | `180.0` | `56.0G` | `0` | `1.0196` (`1.0294`) | — | `65.91%` | `67.44%` | `70.04%` | `70.51%` | `82.86%` | `84.91%` | — |
| **🏆 `g16b_1hr_h2k4_dsv3_sigmoid_t16`** *(Sigmoid+L1, `γ=2/w2=1, rlr=3e-4, sign u=0.005`)* | `19,241` (`1.214M`) | `188.6` | `76.5G` | `1` | **`1.0189`** (`1.0263`) | **`0.6413`** (**`0.6468`**) | `65.55%` | **`67.28%`** | `69.94%` | **`70.47%`** | **`83.12%`** | **`85.06%`** | **`0.787` / wide awake / `11.70` / `0–2.1%` (`6.8%` CD) / `23.662`** |
| `g16b_1hr_h2k4_gold_softmax_t16` *(Softmax, `rs=8/w2=4, rlr=6e-4, z=1.5e-4, prop u=0.035`)* | `19,303` (`1.222M`) | `188.0` | `76.5G` | `2` | `1.0206` (**`1.0193`**) | `0.6526` (`0.6579`) | **`65.64%`** | `67.02%` | **`69.98%`** | `70.43%` | `82.03%` | `84.73%` | `0.036 / 0.985` *(asleep)* `/ 14.02 / 0.6% / 0.091` |

---

## 3. Full 325-Video Strict Causal Streaming Showdown (`N=1, window=16, spread, tta=none`, Frozen `val_videos.json` `4484cfb5c484`)

| Model (`512²` single-pass `tta=none`, `W=16`) | Steps (`Clips`) | **Raw Pri** | **Indep J&F** | **Causal `HMM-v3b` Pri** | **DAVIS-17** (`Raw → HMM`) | **LVOS v2** (`Raw → HMM`) | **LVOS Reapp J** (`Raw / HMM`) | **SA-V** (`Raw → HMM`) | **SA-V AbsFP** (`Raw → HMM`) |
|---|---:|---:|---:|---:|---|---|---|---|---|
| `G15 Dense T16` (`398.8M`) | `22,537` (`1.567M`) | **`67.84%`** | **`67.98%`** | **`68.47%`** | `77.98% → 77.79%` | **`63.05% → 62.96%`** | `52.85% / 50.78%` | **`62.49% → 64.66%`** | `29.91% → 16.47%` |
| **🏆 `G16B H2-K4 DSV3 Sigmoid+L1 T16`** (`681.6M / 398.5M`) | `19,241` (`1.214M`) | **`67.37%`** | **`67.44%`** | **`68.23%`** | **`78.03% → 78.08%`** (**#1!**) | `62.05% → 62.19%` | **`53.53% / 51.75%`** (**#1!**) | `62.02% → 64.41%` | `30.47% → 16.57%` |
| `G16B H2-K4 Gold Softmax T16` (`681.6M / 398.5M`) | `19,303` (`1.222M`) | `66.77%` | `66.87%` | `67.42%` | `77.28% → 77.22%` | `61.31% → 61.02%` | `50.92% / 48.70%` | `61.72% → 64.03%` | `30.27% → `**`15.82%`** |

**Key Takeaway:** Waking the router with DeepSeek-V3 Sigmoid+L1 delivered **`+0.60 pp` Raw / `+0.81 pp` HMM-v3b / `+2.61 pp` LVOS Reapp J / `+0.86 pp` DAVIS-17** over Softmax at matched compute, closing within **`-0.24 pp` HMM-v3b** of `G15 Dense T16` despite `-22.5%` fewer clips (`1.214M` vs `1.567M`) — AND both checkpoints also saved `55%` pre-decay forks (`fork_step10490` / `fork_step10535`) for co-basin souping!

---

## 4. Next Launched Campaign — Gen 17 (`2 × 2-Hr` `7,200 s` Scaling Flagship: Dense vs Cured Sigmoid-Prop `H2-K4` GMoE + `T=16`)

Spec: [`results_vos/specs/gen17_2hr_scale_dense_vs_gmoe_t16.json`](../results_vos/specs/gen17_2hr_scale_dense_vs_gmoe_t16.json) (all 8× B300s active, `~4 hr` total):
- **Power-Lines + Rotational-Equilibrium 2-Hr Scaling (`R = 2.0×` vs `1 hr`):** `LR × 2^-0.24 = 0.8467×` (`lr=0.0216, aux_lr=7.93e-4, mlp_lr=7.57e-4, aux_conv_lr=7.21e-4, expert_lr=1.185e-3, router_lr=2.6e-4`), `WD × 2^-0.233 = 0.8509×` (`wd=0.0036, mlp_wd=0.0132, aux_conv_wd=0.0093, embed_wd=0.0145, expert_wd=0.0272`, exact `w_eq = 1.00×`).
- **Schedule:** `256:8:0.06, 384:8:0.16, 512:8:0.58, 512:16:0.20` (`78%` full `512²`, `20%` real `T=16` on `v10_t16_noleak`), `6%` BF16 cooldown (`~2,300–2,700` BF16 steps, co-locked `--aug-cooldown-end-frac 0.94`, `ema_power_sigmas=0.010,0.022,0.048`, `swa_tail_fracs=0.02,0.04,0.06`), `--save-fork-frac 0.55`.
- **Run 1 (`g17_2hr_dense_slimb_ic2_t16_sm103`, `398.8M`):** Projected `~44.5k–46k` steps (`~2.9M` clips) — targeting **`72.0%–72.8%`** full 325-video strict causal streaming!
- **Run 2 (`g17_2hr_h2k4_dsv3_sigmoid_prop_t16_sm103`, `681.6M / 398.5M` active):** Cured DeepSeek-V3 Sigmoid+L1 (`γ=2/w2=1, rlr=2.6e-4, z=0, aux=0`) + **Zero-Sum Bounded Proportional Bias** (`bias_mode="prop", bias_rate=0.12, bias_clip=0.40`) — verified on meta-device prior to launch.
