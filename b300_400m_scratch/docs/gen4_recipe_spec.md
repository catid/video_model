# Gen 4 Training Recipe Specification (`R4`) — Pushing `0.51+` Primary & `0.73+` Custom Val

> **Scope & Compliance:** CPU-only forensic analysis of Gen 3A (`R0–R4`) and Gen 3C (`600 s` 7-way optimizer + shape showdown, `gen3c_1..9`) vs Wave 1 (`600 s`, `R0 v1`) on `train_manifest_v4.json`, `val_videos.json`, and `custom_val_videos.json`.
> **Strict Compliance (`external/autolabel_video/AGENTS.md`):** **100% from-scratch** — strictly **NO SAM 2.1 weights/teacher, NO DINOv3 weights, NO pretrained external models, and NO Ego4D/EPIC/AVA/HACS data**. Zero cache rebuild required.

---

## 1. Forensics: Why `R3_v21` Skyrocketed Primary (`0.4306 → 0.4863`) While Custom Val Macro Dipped (`0.7172 → 0.7058`)

### 1.1 The Headline Paradox — **Custom Val Actually IMPROVED `+1.06` Micro Pts & Won `19 / 26` Domains!**

Comparing matched `600 s` runs on `iso_mid_1792_l12_1to3` (Wave 1 `R0 v1` vs Gen 3C `G3-0 R3_v21`):

| Optimizer | Primary EMA J&F (`Δ`) | `DAVIS17` (`Δ`) | `SA-V` (`Δ`) | `LVOS_v2` (`Δ`) | Custom **Micro** J&F (`Δ`) | Custom **Macro** J&F (`Δ`) | Custom `ΔJ` / `ΔF` | Custom `occ_acc` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`normuon`** | `0.4306 →` **`0.4863`** (**`+5.57`**) | `0.5879 →` **`0.6335`** (`+4.56`) | `0.2917 →` **`0.3964`** (**`+10.47`**) | `0.4122 →` **`0.4276`** (`+1.54`) | `0.7482 →` **`0.7588`** (**`+1.06`**) | `0.7172 → 0.7058` (`-1.14`) | `+0.04` / `-2.32` | `1.000 → 0.9939` |
| **`normuon_v2`** *(vs W1 `normuon`)* | `0.4306 →` **`0.4835`** (**`+5.29`**) | `0.5879 →` **`0.6334`** (`+4.55`) | `0.2917 →` **`0.3903`** (**`+9.86`**) | `0.4122 →` **`0.4266`** (`+1.44`) | `0.7482 →` **`0.7584`** (**`+1.02`**) | `0.7172 → 0.7124` (`-0.48`) | **`+0.49`** / `-1.45` | `1.000 → 0.9961` |
| **`adamw`** | `0.4006 →` **`0.4483`** (**`+4.77`**) | `0.5565 →` **`0.5907`** (`+3.42`) | `0.2657 →` **`0.3549`** (**`+8.92`**) | `0.3797 →` **`0.3972`** (`+1.75`) | `0.7141 →` **`0.7261`** (**`+1.20`**) | `0.6773 →` **`0.6854`** (**`+0.81`**) | **`+0.95` / `+0.68`** | `1.000 → 0.9948` |
| `okls_fast` | `0.4366 →` **`0.4572`** (`+2.06`) | `0.5861 → 0.5918` (`+0.57`) | `0.3074 →` **`0.3760`** (`+6.86`) | `0.4163 → 0.4030` (`-1.33`) | `0.7555 → 0.7433` (`-1.22`) | `0.7122 → 0.6958` (`-1.64`) | `-1.29` / `-2.00` | `1.000 → 0.9952` |

### 1.2 Exact 26-Domain Culprits (Three `N=1` Clips Account for **`-2.10` Macro Pts!**)

Extracting every single custom domain delta (`gen3c_6_normuon` minus `wave1_normuon`):

| Domain | `N` Clips | `W1_nm` | `G3_nm` | `ΔJF_nm` (`ΔJ` / `ΔF`) | `ΔJF_nv2` | `G3 occ_acc` | `train_v4` Share | Root Cause |
|---|---:|---:|---:|---|---:|---:|---:|---|
| **`ua_detrac`** | **1** | `0.7284` | `0.5247` | **`-20.37`** (`-15.7` / `-25.0`) | `-10.93` | **`0.7143`** | `0.16%` (`76`) | **False-empty on 2/7 visible frames** (`Δdrift = -39.8`)! |
| **`fred`** (`19 px`!) | **1** | `0.4856` | `0.2889` | **`-19.68`** (`+6.8` / **`-46.2`**) | `-15.32` | `1.0000` | `0.04%` (`18`) | Tiny target dropped / over-dilated by `prompt_jitter r=3`! |
| **`aot`** (`21 px`!) | **1** | `0.3348` | `0.1890` | **`-14.58`** (`-9.5` / `-19.7`) | `-7.70` | `1.0000` | `0.04%` (`21`) | Tiny target suppressed to empty by cooldown `occ_aug`! |
| **`xsvid_v2`** (`450 px`) | 28 | `0.7510` | `0.7197` | **`-3.13`** (`-3.0` / `-3.2`) | `-2.91` | `0.9897` | `1.93%` (`911`) | Small-object false-empty + `prompt_jitter r=3` blur |
| `dancetrack` | 15 | `0.5430` | `0.5307` | `-1.23` (`-1.6` / `-0.8`) | `-1.59` | `1.0000` | `0.55%` (`260`) | Crowded lookalikes starved under `natural` sampling |
| *Remaining **19 winning domains*** | *1,229* | — | — | **`+0.17` to `+7.94`** | mostly `+` | `0.996` | — | **`sav +1.44`, `vidor +1.15`, `lvvis +1.17`, `mosev2 +1.21`, `ugc_4k +1.60`, `personpath22 +2.15`, `burst +2.37`, `bop +4.89`, `synth_proto +7.94`!** |

**Exact Arithmetic Proof:**
- Just **3 single-clip (`N=1`) domains** (`ua_detrac`, `fred`, `aot` = `0.23%` of clips, `11.5%` of Macro weight!) contribute `(-20.37 - 19.68 - 14.58) / 26 =` **`-2.10` Macro Custom Val points**!
- Across the other **23 domains (`1,282 / 1,285` clips = `99.8%` of Custom Val)**, `R3_v21` **GAINED `+0.96` Macro pts / `+1.06` Micro pts**!

**Three Pinpointed Causes of False-Empty / Tiny-Object Regression in `R3_v21`:**
1. **No Cooldown Annealing of Destructive Augmentations (`occ_aug=0.35`, `copy_paste=0.35`, `tiny_zoom=0.20`, `prompt_jitter=0.25 @ r=3`):** All five augmentations stay at 100% strength through the final `22%` WSD `1-sqrt` cooldown (`steps 2,070..2,655`), shifting final logit calibration slightly negative on dense visible clips (`custom_val` `occ_acc` dropped `1.0000 → 0.9939`, with `ua_detrac` dropping to `0.7143`!).
2. **Unbounded Tiny-Object Dilation Bug in `_apply_prompt_morph_jitter` ([`data.py:419-421`](file:///home/catid/second/src/second_opt/vos/data.py#L419-L421)):** Erosion guards `eroded.sum() >= 8`, **but dilation has zero area-ratio guard**! A `radius=3` (`7×7`) dilation on a `19–21 px` `fred`/`aot` object blows it up **`~6×`** into a `~110 px` blob, corrupting tiny-object prompt conditioning.
3. **`natural` Dataset Sampling Starves Tail Small/Crowded Domains:** Every Gen 3C run used `--dataset-weights natural` (`ua_detrac=0.16%`, `aot=0.04%`, `fred=0.04%`, `dancetrack=0.55%`, `mosev2=3.9%`, `lvos_v2=1.2%`).

*(Secondary telemetry note: `train_vos.py:1662` still compares `grad_norm > args.grad_clip (1.0)` when `zclip=True`, making reported `grad_clip_frac = 0.98–1.00` misleading even though `GPUZClip` [`max_norm=5.0`] works cleanly with `gn p50=1.89, p90=3.40`!)*

---

## 2. Diagnostic Audit of `ProgRes` (`256²` vs `384² → 512²`) & Power-EMA `σ_rel`

### 2.1 Why `R4_v21_progres` (`256² → 512²`) Beat `R3_v21` Everywhere *Except* `SA-V` (`-4.14 pts`)

Live Gen 3A `120 s` comparison (`okls_fast`, `iso_mid_1792`):
- **`R3_v21` (`479 st` @ `512²`):** `Prim = 0.3621` (`DAVIS=0.4544`, **`SA-V=0.3284`**, `LVOS=0.3034`, `reapp=0.1624`) | `Cust = 0.5644` (`micro = 0.6043`)
- **`R4_prog` (`640 st`: `40%` steps @ `256²` → `60%` @ `512²`):** **`DAVIS = 0.4732` (`+1.88`)**, **`LVOS = 0.3096` (`+0.62`)**, **`reapp = 0.1855` (`+2.31`)**, **`Cust = 0.5711` (`+0.67` Macro / `+2.02` Micro!! `mosev2 +4.18`, `ugc_4k +5.51`, `4k_drones +9.04`, `aot +10.20`)**, **ONLY dropping `SA-V` (`0.2870`, `-4.14`) & `fred`/`synth`!**

**Three Exact Fixes Turning `ProgRes` Into a Clean Win on BOTH Primary & Custom Val:**
1. **Use `384×384 → 512×512` Instead of `256×256 → 512×512`:** At `256²` (`16×16` patches = `32 px/token` equiv), median `SA-V` (`35×35` at `512²`) collapses to `~1` patch token! At **`384×384`** (`24×24` patches = **`2.25×` more spatial tokens**), median `SA-V` spans `~3` patches (zero aliasing!). On `G3-0` (`206.3 ms/st` @ `512²`), `384²` runs at **`~116 ms/st` (`1.78×` faster!)**:

| `575 s` Budget Schedule on `G3-0` (`normuon`, `mbs=4`) | Stage 1 (`st1` / wall) | Stage 2 `512²` (`st2` / wall) | Total Steps (`×`) | Total `v4` Epochs | `512²` Epochs | Tiny-Object Aliasing |
|---|---|---|---:|---:|---:|---|
| Baseline `100% @ 512²` | — | `2,787` (`575 s`) | `2,787` (`1.00×`) | `1.89 ep` | `1.89 ep` | None |
| `256² → 512²` (`prog_res_frac=0.40` by steps) | `1,630` (`109 s`) | `2,445` (`466 s`) | `4,075` (`1.46×`) | `2.76 ep` | `1.65 ep` | **HIGH** (`SA-V` `-4.1` in 120s) |
| **`384² → 512²` (`prog_res_frac=0.45` by steps) — RECOMMENDED** | **`1,695` (`196 s`)** | **`1,835` (`379 s`)** | **`3,530` (`1.27×`)** | **`2.39 ep`** | **`1.24 ep`** | **LOW (`2.25×` area vs `256²`)** |

2. **Suppress `tiny_zoom_prob` During Low-Res Stage (`progress < prog_res_frac`):** In `R4_prog`, `tiny_zoom (0.35×)` ran *before* `resize_vos_batch_gpu(256)` (`0.5×`), **double-shrinking** objects to `0.175×` linear (`3%` pixel area → sub-pixel dust!). Setting `tiny_zoom_prob = 0.0` during Stage 1 and enabling `0.20` strictly at `512²` eliminates this completely.
3. **FOV-Normalized Spatial 3D-RoPE (`pos_h = linspace(0, 31, H)`):** `G3-0` keeps `3D-RoPE` (`+0.52 pts` over `2D+tNoPE`), which currently uses integer `torch.arange(H)` ([`attention_3d.py:95`](file:///home/catid/second/src/second_opt/vos/attention_3d.py#L95)) causing OOD indices `24..31` on `384² → 512²` switch. Passing `ref_hw=(32, 32)` aligns exact FOV coordinates across `384² → 512²` with zero OOD shock (4 LOC!).

### 2.2 Power-EMA `σ_rel` Audit Across All 9 Completed Gen 3C `600 s` Runs

Exact winning `σ_rel` from `ema_val_by_decay` across `gen3c_1..9` (`2,516–2,691` steps, WSD `1-sqrt` `22%` cooldown):

| Run | Primary `σ=0.015` | Primary `σ=0.025` | Primary `σ=0.045` | **Prim Winner** | Custom `σ=0.015 / 0.025 / 0.045` | **Cust Winner** |
|---|---:|---:|---:|---|---|---|
| **`gen3c_6_normuon` (#1)** | `0.4839` | `0.4853` | **`0.4858`** | **`0.045` ↑ (climbing!)** | **`0.7058`** / `0.7053` / `0.7046` | `0.015` |
| **`gen3c_3_normuon_v2` (#2)** | **`0.4834`** | `0.4831` | `0.4833` | `0.015` *(tie `0.045`)* | `0.7107` / `0.7112` / **`0.7124`** | **`0.045` ↑ (climbing!)** |
| **`gen3c_1_hyb` (#3)** | `0.4771` | `0.4788` | **`0.4804`** | **`0.045` ↑ (climbing!)** | `0.6994` / `0.6994` / **`0.6996`** | **`0.045` ↑** |
| `gen3c_8_g3_2_normuon` | `0.4783` | `0.4792` | **`0.4807`** | **`0.045` ↑ (climbing!)** | **`0.7038`** / `0.7037` / `0.7031` | `0.015` |
| `gen3c_7_adamw` | `0.4467` | `0.4472` | **`0.4476`** | **`0.045` ↑ (climbing!)** | `0.6847` / **`0.6854`** / `0.6834` | `0.025` |
| `gen3c_2_nor_okls` | `0.4670` | **`0.4682`** | `0.4677` | `0.025` | **`0.7032`** / `0.7016` / `0.7000` | `0.015` |
| `gen3c_5_okls_fast` | **`0.4570`** | `0.4543` | `0.4561` | `0.015` | `0.6957` / **`0.6958`** / `0.6948` | `0.025` |
| `gen3c_9_g3_3_normuon` | **`0.4700`** | `0.4687` | `0.4688` | `0.015` | **`0.7107`** / `0.7096` / `0.7103` | `0.015` |
| `gen3c_4_nor_sqrt_kfac` | `0.1829`* | **`0.3611`** | `0.3582` | `0.025` | `0.1828`* / **`0.5558`** / `0.5496` | `0.025` |

**Key Takeaway:** Under WSD `1-sqrt`, **`σ = 0.045` is STILL monotonically climbing at the right boundary** on `#1 normuon`, `#3 hyb`, `g3_2`, `adamw` Primary AND `#2 normuon_v2` Custom Val! Shifting the 3-shadow grid to **`0.020,0.045,0.075`** keeps `_triple_ema_kernel` (`0.0 ms` overhead!) while opening `σ = 0.075` (half-life `162` steps at `2,650` st — cleanly inside the `580`-step WSD cooldown valley!).

---

## 3. Ranked Gen 4 (`R4`) Recipe Upgrades (All Zero-Risk, Strictly `<=50 LOC`)

| Rank | Upgrade | Exact Mechanism & Code Footprint | Expected Primary $\Delta\text{J\&F}$ (`600 s`) | Expected Custom $\Delta\text{J\&F}$ (`600 s`) | Exact CLI Flags & Defaults |
|---:|---|---|---:|---:|---|
| **#1** | **WSD Cooldown Aug Annealing + Tiny-Prompt Dilation Guard** *(Highest ROI, Fixes Custom Dip!)* | In `data.py`: add 3-line tiny-object dilation cap in `_apply_prompt_morph_jitter` (`dil_area <= 2.0 * src_area \| src_area >= 512`) + 8-line thread-safe `prefetcher.set_aug_probs(...)`. In `train_vos.py` (`~14 LOC`): during final `25%` WSD cooldown (`progress >= 1 - aug_cooldown_frac`), linearly anneal `copy_paste`, `tiny_zoom`, `anchor_swap`, `temporal_stride`, `prompt_jitter` `1.0× → 0.0×`, taper **`occ_aug_prob` `0.35 → 0.15`** (preserves `SA-V` empty-frame recall — ablate floor `0.15` vs `0.0`!), and taper `empty_max_logit_weight` `0.25 → 0.10`. **Total: `~25 LOC`.** | **`+0.6` to `+1.4`** (`DAVIS`/`LVOS` sharper; `SA-V` intact!) | **`+1.5` to `+2.8`** (fixes `ua_detrac`/`fred`/`aot`/`xsvid_v2`!) | `--aug-cooldown-frac 0.25 --occ-cooldown-floor 0.15` |
| **#2** | **WSD Power-EMA Grid Shift (`0.020,0.045,0.075`)** | Zero code changes — shifts right boundary past `0.045` where `#1 normuon`, `#3 hyb`, and `#2 normuon_v2` Custom Val were still climbing! Preserves 3-shadow `_triple_ema_kernel` (`0.0 ms`). **Total: `0 LOC`.** | **`+0.3` to `+0.7`** | **`+0.3` to `+0.6`** | `--ema-mode power --ema-power-sigmas 0.020,0.045,0.075` |
| **#3** | **Higher-Res `384² → 512²` Progressive Curriculum (`tiny_zoom` gated to `512²` + FOV-Norm RoPE)** | In `train_vos.py` (`~8 LOC`): use `--prog-res-size 384 --prog-res-frac 0.45` (`~3,530` st / `2.39 ep` in `575 s` on `G3-0` w/ `1.24 ep` at `512²`) and hold `tiny_zoom_prob = 0.0` while `progress < prog_res_frac`. In `attention_3d.py` (`~6 LOC`): add `fov_norm_rope=True` (`torch.linspace(0, H_ref-1, H)`) so `3D-RoPE` transfers `384² → 512²` with zero OOD shock. **Total: `~14 LOC`.** | **`+0.8` to `+1.8`** (`DAVIS +1.5`, `reapp +2.0`, zero `SA-V` aliasing!) | **`+1.2` to `+2.5`** (`mosev2`/`4K`/tracking boost!) | `--prog-res-size 384 --prog-res-frac 0.45` |
| **#4** | **`sav`-Anchored `v4_balanced_hard` Sampling + `VOSLoss v2.2` OHEM Anneal (`0.35→0.15`) & `lovasz=0.45`** | In `train_vos.py:116` (`~18 LOC`): add `--dataset-weights v4_balanced_hard` (`temp:0.75` + `2.0×` boost on `{mosev2, lvos_v2, dancetrack, synth_prototype_100, youtube_ugc_4k, xsvid_v2, davis2017, ua_detrac, imageomics_4k_drones, aot, fred}` + `sav >= 0.28` floor + `≤ 5.0×` repeat cap over `100k` clips). In `train_vos.py` (`~5 LOC`): wire `criterion.set_ohem_top_frac(0.35 → 0.15)` linearly across steps + `--loss-kwargs '{"lovasz_weight": 0.45}'`. **Total: `~23 LOC`.** | **`+0.5` to `+1.2`** (closes `J-F` gap further) | **`+1.2` to `+2.5`** (lifts starved tail domains!) | `--dataset-weights v4_balanced_hard --ohem-top-start 0.35 --ohem-top-end 0.15 --loss-kwargs '{"lovasz_weight":0.45}'` |

*(Note: Fix 1-line `grad_clip_frac` logging in `train_vos.py:1660` so `zclip` logs true clipping against `zclip_max_norm` instead of static `1.0`.)*

---

## 4. Clean `120 s → 600 s` Gen 4 Recipe Verification Ladder (Anchor: `G3-0` + `normuon`)

| Run | Change vs Gen 3C `#1` (`R3_v21`, `0.4863` / `0.7058`) | Budget | Pass / Promote Gate |
|---|---|---:|---|
| **`R4-a`** | **Upgrade #1 + #2:** `aug_cooldown_frac=0.25`, `occ_cooldown_floor=0.15`, tiny dilation guard, `sigmas=0.020,0.045,0.075` | `120 s` | Custom Val **`≥ +1.5 pts`** vs `R3_v21` AND Primary **`≥ +0.3 pts`** (zero `SA-V` drop!) |
| **`R4-a0`** | *Pareto check:* `R4-a` with `occ_cooldown_floor=0.0` (vs `0.15`) | `120 s` | Keep `0.0` ONLY if `SA-V` drops `< 0.5 pts` vs `R4-a`; else lock `0.15`! |
| **`R4-b`** | `R4-a*` + **Upgrade #4:** `v4_balanced_hard` + OHEM anneal `0.35→0.15` + `lovasz=0.45` | `120 s` | Both Primary & Custom **`≥ R4-a*`** (`+0.5`+ Custom tail lift) |
| **`R4-c`** | `R4-b*` + **Upgrade #3:** `384² → 512²` (`prog_res_size=384, prog_res_frac=0.45`, `tiny_zoom` gated to `512²`, FOV-norm RoPE) | `120 s` & `600 s` | Confirm zero `SA-V` dip vs `256²` & target **`0.51+` Primary / `0.73+` Custom** in `600 s`! |
