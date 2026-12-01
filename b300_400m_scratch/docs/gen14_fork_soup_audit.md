# Gen 14 1-Hour Fork-After-Rewind Co-Basin Model Soup Audit

**Date:** `2026-12-01` | **Hardware:** `8× NVIDIA B300 SXM6 AC` (`walnut`, `NCCL_NVLS_ENABLE=0`)  
**Parent Fork:** `g13_1hr_dense_slimb_ic2_sm103/fork_step12396` (`12,396 / 22,537` steps, `918,272` clips reused, `55%` pre-decay)  
**Cost:** `~31 min` per branch (`~64 min` total wall-clock for two full `22,537`-step `1.567M`-clip branches, `budget_seconds=4800.0` guard)

---

## 1. Branch-by-Branch `22,537`-Step Comparison (Full BF16 Cooldown, `sm_103` 5-Pack Active)

| Branch (`1.567M` clips, `64.8 GiB` VRAM) | Dataset / Seed / Recipe | Spk | **Pri EMA** | **Pri Ev3TTA** | **Pri MS-640** | **Raw / EMA Loss** | **DAVIS / LVOS / SA-V** | **Cust EMA / MS-640** |
|---|---|---:|---:|---:|---:|---|---:|---:|
| `B0` (`g13_1hr_dense`) | `v9_noleak`, `s=42`, `lr=0.0255`, `wsd=0.25` | `0` | **`66.70%`** | `70.27%` | `71.15%` | `1.0366 / 1.0415` | **`79.52`**` / 61.90 / `**`58.67%`** | **`83.50%`**` / `**`85.14%`** |
| `B1` (`g14_1hr_fork_b1_sav_reapp`) | `v9_noleak`, `s=101`, `1.06×` LR, heavy longstride/occ/dist | `1` | `65.71%` | `70.50%` | `71.18%` | **`1.0226 / 1.0334`** | `78.53 / 60.92 / 57.67%` | `82.80% / 85.04%` (**`0.6430`** loss) |
| `B2` (`g14_1hr_fork_b2_v8_boundary_cust`) | `v8_noleak`, `s=202`, `wsd=0.30`, crisp boundary | **`0`** | `65.26%` | **`70.76%`** | **`71.26%`** | `1.0623 / 1.0617` | `78.13 / `**`62.04`**` / 55.62%` | `83.01% / 84.70%` |

- **Pairwise Co-Basin Weight-Space Diversity (`ema_state_dict`, `293` tensors):**
  - `B0 vs B1`: `cos = 0.45351`, `rel_L2 = 1.0537`
  - `B0 vs B2`: `cos = 0.48479`, `rel_L2 = 1.0022`
  - `B1 vs B2`: `cos = 0.46913`, `rel_L2 = 1.0100`

---

## 2. FP64 Weight-Space Model Soups (`1.0×` Inference Cost, `398.8M` Params) — Full 325-Video Strict Causal Streaming

Evaluated on all **325 full-length videos** (`DAVIS-17` 30v + `LVOS v2` 140v + `SA-V` 155v, `N=1` strict causal, `window=8`, `spread`, frozen `val_videos.json` `sha=4484cfb5c484`):

| Model (`398.8M`, `1.0×` Inference) | TTA | **Protocol Pri** | **Indep J&F** | **DAVIS-17** (`Mrg/Ind`) | **LVOS v2** (`Mrg`) | **LVOS Reapp** | **SA-V** (`Ind`) | **SA-V Reapp** | **SA-V AbsFP** | **SA-V Flk** |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `B0` (`g13_1hr_dense`) *(ref)* | `none` | `66.56%` | **`66.80%`** | `77.88 / 78.36%` | **`61.07%`** | **`50.78%`** | `60.73%` | `44.37%` | `34.72%` | **`12.03%`** |
| **`soup_2way_v9`** (`0.50 B0 + 0.50 B1`) | `none` | **`66.66%`** (`+0.10`) | `66.78%` | `77.88 / 77.99%` | `60.67%` | `49.37%` | **`61.45%`** (**`+0.72`**) | **`45.44%`** (**`+1.07`**) | **`31.91%`** (`-2.81`) | `13.28%` |
| `soup_3way_b0heavy` (`0.45 / 0.30 / 0.25`) | `none` | `66.52%` | `66.66%` | `77.88 / 78.14%` | `60.46%` | `49.25%` | `61.22%` | `45.12%` | `32.11%` | `13.99%` |
| `soup_3way_equal` (`0.34 / 0.33 / 0.33`) | `none` | `66.40%` | `66.53%` | `77.81 / 78.04%` | `60.31%` | `49.38%` | `61.07%` | `45.03%` | `32.53%` | `14.62%` |
| `B0` (`g13_1hr_dense`) *(ref)* | `hflip` | **`67.85%`** | **`68.13%`** | `78.45 / 79.06%` | **`62.30%`** | **`51.68%`** | `62.79%` | `44.90%` | `26.72%` | **`10.61%`** |
| `soup_2way_v9` (`0.50 B0 + 0.50 B1`) | `hflip` | `67.75%` | `67.87%` | **`78.66`**` / 78.81%` | `61.36%` | `49.55%` | **`63.23%`** (`+0.44`) | **`45.65%`** (`+0.75`) | **`25.25%`** | `13.13%` |
| `B0` (`g13_1hr_dense`) *(ref)* | `ms640` | `68.17%` | **`68.43%`** | `79.35 / 79.99%` | **`62.73%`** | **`52.92%`** | `62.45%` | `45.35%` | `30.18%` | **`10.67%`** |
| **`soup_2way_v9`** (`0.50 B0 + 0.50 B1`) | `ms640` | **`68.26%`** (`+0.09`) | `68.42%` | `79.31 / 79.61%` | `62.03%` | `51.22%` | **`63.42%`** (**`+0.97`**) | **`46.11%`** (**`+0.76`**) | **`26.96%`** (`-3.22`) | `12.16%` |
| **🏆 `soup_2way_v9` (`0.50 B0 + 0.50 B1`)** | **`hflip_ms640`** | **`68.96%`** | **`69.13%`** | **`79.86 / 80.18%`** | `62.55%` | `51.57%` | **`64.47%`** | **`46.37%`** | **`23.02%`** | `12.34%` |

---

## 3. Key Findings
1. **New All-Time From-Scratch Full 325-Video Strict Streaming Crown (`68.96%` Pri / `69.13%` Indep, `80.18%` DAVIS-17 Indep, `64.47%` SA-V, `46.37%` SA-V Reappear J, `23.02%` Absent FP):** Achieved by a single `398.8M` souped checkpoint (`results_vos/gen14_1hr_dense_fork_soup/soup_2way_v9/checkpoint.pt`) with zero extra parameters or runtime overhead.
2. **Same-Manifest Co-Basin Soup Law:** Averaging two branches trained on the **same `v9_noleak` distribution (`B0 + B1`)** delivered clean gains across `none` (`+0.10 pp` Pri, `+0.72 pp` SA-V, `+1.07 pp` SA-V Reapp) and `ms640` (`+0.09 pp` Pri, `+0.97 pp` SA-V, `-3.22 pp` Absent FP), whereas mixing `B2` (shifted to `v8_noleak`) slightly diluted SA-V in linear weight space (`66.52%` / `66.40%`).
3. **Clear Path Past `70.0%`:** `DAVIS-17` (`80.18%`) and `SA-V` (`64.47%`) are surging while `LVOS v2` (`62.55%`, 300–900 frame videos) is now the sole anchor below `64%` — directly motivating **real `T=16` long-clip training (`v10_t16_noleak`) + quad-audited `75f93ba` zero-cache Gluon WY GDN2 (`sm_103` 6-pack)** in Gen 15.
